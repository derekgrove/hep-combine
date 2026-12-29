//! Branch and bound over the discrete combinations: those whose bound from [`Shares`] is above the best fit are left
//! out (*beyond Combine*).

use std::collections::{BTreeMap, BTreeSet};

use rayon::prelude::*;
use serde::Serialize;
use serde_json::{json, Value};

use super::fit::{best_of, ComboFit, DiscreteFitResult, EnvelopeStrategy, Fitter, Starts};
use super::model::combinations;
use super::relaxation::{Relaxation, Shares};
use super::{splitmix64, DiscreteModel};
use crate::parametric::ParametricFitOptions;

/// The largest number of combinations of the slots of one channel that is worth a fit for each.
const MAX_CHANNEL_COMBINATIONS: usize = 64;

/// The smallest margin of [`bnb_prune_margin`].
const BNB_PRUNE_SAFETY_FLOOR: f64 = 1e-4;

/// Safety tolerance by which a lower bound may exceed a fitted NLL without indicating a sound
/// bound violation (`EXT-02`): accounts for `50 * n_fits * tolerance` across constituent fits plus
/// floating-point round-off at large |NLL|.
fn bnb_prune_margin(tolerance: f64, n_fits: usize, bound: f64, nll: f64) -> f64 {
    let tolerance = if tolerance.is_finite() && tolerance > 0.0 {
        tolerance
    } else {
        1e-6
    };
    let size = |value: f64| if value.is_finite() { value.abs() } else { 1.0 };
    let scale = size(bound).max(size(nll)).max(1.0);
    let of_fits = 50.0 * n_fits.max(1) as f64 * tolerance;
    let of_scale = (1e-3 * tolerance).max(1e-9) * scale;
    of_fits.max(BNB_PRUNE_SAFETY_FLOOR).max(of_scale)
}

/// Options controlling discrete-profiled optimization and optional Branch-and-Bound pruned-leaf
/// certification (`PAR-10`).
#[derive(Debug, Clone)]
pub struct DiscreteFitOptions {
    /// Continuous optimizer options forwarded to each candidate fit.
    pub fit_opts: ParametricFitOptions,
    /// Discrete envelope solver strategy (`Auto`, `Exhaustive`, `CoordDescent`, `BranchAndBound`).
    /// [`fit_discrete_bnb_audited`] always uses `BranchAndBound`.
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
#[derive(Debug, Clone, PartialEq, Serialize)]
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
    /// The report of a search that has left out nothing yet.
    fn new(total_leaves: usize, evaluated_leaves: usize) -> Self {
        Self {
            total_leaves,
            evaluated_leaves,
            pruned_leaves: 0,
            fell_back_to_exhaustive: false,
            min_prune_gap: f64::INFINITY,
            audited_pruned_leaves: 0,
            false_prune_count: 0,
            bound_violation_count: 0,
            worst_bound_slack: f64::NAN,
            worst_winner_gap: f64::NAN,
            certified: true,
        }
    }

    /// Serialize this Branch-and-Bound audit certificate to RFC 8259 compliant JSON [`Value`].
    pub fn to_json(&self) -> Value {
        json!(self)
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

/// Fit a [`DiscreteModel`] with branch and bound, returning both the [`DiscreteFitResult`] and a
/// concrete [`BnbAuditReport`] (`PAR-10`).
pub fn fit_discrete_bnb_audited(
    model: &DiscreteModel,
    fixed: &[(String, f64)],
    start_hint: Option<&[f64]>,
    opts: &DiscreteFitOptions,
    log: &dyn Fn(&str),
) -> Result<AuditedBnbFitResult, String> {
    let fitter = Fitter {
        model,
        fixed,
        start: start_hint,
        options: opts.fit_opts,
    };
    let search = Fitter {
        options: ParametricFitOptions {
            compute_covariance: false,
            ..opts.fit_opts
        },
        ..fitter
    };
    let audit = Audit {
        max_leaves: opts.max_audit_leaves,
        seed: opts.audit_seed,
    };
    let outcome = solve(&search, opts.audit_pruned_leaves.then_some(audit))?;
    let used = outcome.strategy();
    let (fit, _) = fitter.conclude(outcome.fits, false, used, outcome.warnings, log)?;
    Ok(AuditedBnbFitResult {
        fit,
        audit: outcome.audit,
    })
}

/// Which of the combinations that a search left out are fitted after it, to check it.
#[derive(Clone, Copy)]
pub(super) struct Audit {
    max_leaves: Option<usize>,
    seed: u64,
}

impl Audit {
    /// Positions of combinations among the `n` that were left out: all, or a random sample.
    fn positions(&self, n: usize) -> Vec<usize> {
        let n_audited = self.max_leaves.unwrap_or(n).min(n);
        if n_audited == n {
            return (0..n).collect();
        }
        let mut positions = BTreeSet::new();
        let mut step = 0;
        while positions.len() < n_audited {
            positions.insert(seed_of(self.seed, step, 0) as usize % n);
            step += 1;
        }
        positions.into_iter().collect()
    }
}

/// An independent seed for every pair of `i` and `j`.
fn seed_of(seed: u64, i: usize, j: usize) -> u64 {
    let i = (i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    let j = (j as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    splitmix64(seed ^ i ^ j)
}

pub(super) struct Outcome {
    /// Of all combinations that were not left out.
    pub fits: Vec<ComboFit>,
    pub warnings: Vec<String>,
    pub audit: BnbAuditReport,
}

impl Outcome {
    /// The strategy that the fits are the result of.
    pub fn strategy(&self) -> EnvelopeStrategy {
        if self.audit.fell_back_to_exhaustive {
            EnvelopeStrategy::Exhaustive
        } else {
            EnvelopeStrategy::BranchAndBound
        }
    }
}

/// Why a search ended early.
enum Stop {
    /// Its bounds are useless or wrong: every combination has to be fitted. The text is the warning about it.
    Exhaustive(String),
    Error(String),
}

impl From<String> for Stop {
    fn from(error: String) -> Self {
        Self::Error(error)
    }
}

/// Fit the combinations that can be the best, or all of them if the bounds cannot tell.
pub(super) fn solve(fitter: &Fitter, audit: Option<Audit>) -> Result<Outcome, String> {
    match search(fitter, audit) {
        Ok(outcome) => Ok(outcome),
        Err(Stop::Error(error)) => Err(error),
        Err(Stop::Exhaustive(warning)) => {
            let fits = fitter.exhaustive(&Starts::new())?;
            let total = fitter.model.total_combinations();
            Ok(Outcome {
                audit: BnbAuditReport {
                    fell_back_to_exhaustive: true,
                    ..BnbAuditReport::new(total, fits.len())
                },
                fits,
                warnings: vec![warning],
            })
        }
    }
}

fn search(fitter: &Fitter, audit: Option<Audit>) -> Result<Outcome, Stop> {
    let model = fitter.model;
    let total = model.total_combinations();
    if model.slots.len() < 2 || total < 2 {
        return Err(Stop::Exhaustive(format!(
            "BranchAndBound requires >= 2 discrete slots and > 1 active combinations (found {} slot(s), {total} active combination(s)); falling back to Exhaustive evaluation",
            model.slots.len()
        )));
    }
    let default = fitter.fit_from(&model.default_combo(), fitter.start)?;
    let tree = Tree::new(fitter, &default)?;
    let bound = |group: &Group| group.options[group.position(&default.combo)].1;
    let bound = tree
        .groups
        .iter()
        .fold(tree.constant, |sum, g| sum + bound(g));
    tree.check(
        &format!("default combo {:?}", default.combo),
        bound,
        &default,
    )?;

    let mut combo = default.combo.clone();
    let mut walk = Walk {
        fitter,
        tree: &tree,
        fits: vec![default],
        best: 0,
        pruned: Vec::new(),
    };
    walk.visit(0, 0.0, tree.constant + tree.lowest_from[0], &mut combo)?;
    let Walk { fits, pruned, .. } = walk;
    let pruned = Pruned::new(&tree, pruned, &fits[0].combo);
    let report = BnbAuditReport {
        pruned_leaves: pruned.n_leaves(),
        min_prune_gap: pruned.smallest_gap,
        certified: pruned.n_leaves() == 0,
        ..BnbAuditReport::new(total, fits.len())
    };
    match audit.filter(|_| pruned.n_leaves() > 0) {
        Some(audit) => Ok(pruned.audited(fitter, audit, fits, report)?),
        None => Ok(Outcome {
            fits,
            warnings: Vec::new(),
            audit: report,
        }),
    }
}

/// The slots of one channel.
struct Group {
    slots: Vec<usize>,
    /// The candidates in them, with the bound of the NLL of the channel, lowest first.
    options: Vec<(Vec<usize>, f64)>,
}

impl Group {
    /// The option that a combination has: the number of those before it.
    fn position(&self, combo: &[usize]) -> usize {
        let is_other = |(candidates, _): &&(Vec<usize>, f64)| {
            let mut slots = self.slots.iter().zip(candidates);
            slots.any(|(&s, &candidate)| combo[s] != candidate)
        };
        self.options.iter().take_while(is_other).count()
    }

    fn lowest(&self) -> f64 {
        self.options[0].1
    }

    /// Give a combination the candidates of an option.
    fn put(&self, option: usize, combo: &mut [usize]) {
        for (&s, &candidate) in self.slots.iter().zip(&self.options[option].0) {
            combo[s] = candidate;
        }
    }
}

/// The bounds of all combinations: the sum of a constant and of one option of every group.
struct Tree {
    constant: f64,
    /// The groups with the largest differences between their options come first: they leave out most.
    groups: Vec<Group>,
    /// The sum of the lowest options of the groups from a position on.
    lowest_from: Vec<f64>,
    /// The number of combinations of the groups from a position on.
    n_leaves_from: Vec<usize>,
    /// Number of independent sub-fits contributing to the lower bound.
    n_fits: usize,
    tolerance: f64,
}

impl Tree {
    fn new(fitter: &Fitter, default: &ComboFit) -> Result<Self, Stop> {
        let Fitter { model, fixed, .. } = *fitter;
        let base = &model.base;
        let shares = Shares::new(model);
        let incumbent = default.is_usable().then_some(&default.fit.point[..]);
        let minimum = |part: &Relaxation, seed: u64| -> Result<Option<f64>, String> {
            part.minimum(fitter, incumbent, &shares.shared_params, seed)
        };
        let mut slots_of: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
        for (s, slot) in model.slots.iter().enumerate() {
            slots_of.entry(slot.channel_idx).or_default().push(s);
        }

        let mut constant = 0.0;
        let mut n_fits = 0;
        for (i, channel) in base.channels.iter().enumerate() {
            if slots_of.contains_key(&i) || shares.is_empty(base, i) {
                continue;
            }
            let part = shares.relaxation(base, i, channel.clone(), fixed);
            let Some(nll) = minimum(&part, seed_of(0xF1ED_0001, i, 0))? else {
                return Err(Stop::Exhaustive(format!(
                    "BranchAndBound non-discrete channel {i} ('{}') relaxation failed to converge; falling back to Exhaustive",
                    channel.name()
                )));
            };
            constant += nll + part.offset;
            n_fits += 1;
        }
        constant += shares.remaining_constraints(base, fixed);
        for (i, constraint) in shares.remaining_count_constraints(base) {
            let part = Relaxation::of_count_constraint(base, constraint);
            let Some(nll) = minimum(&part, seed_of(0xCC01_0001, i, 0))? else {
                return Err(Stop::Exhaustive(format!(
                    "BranchAndBound orphan count constraint {i} ('{}') relaxation failed to converge; falling back to Exhaustive",
                    constraint.name
                )));
            };
            constant += nll;
            n_fits += 1;
        }

        let mask = model.constant_mask();
        let mut groups = Vec::with_capacity(slots_of.len());
        for (i, slots) in slots_of {
            let choices = combinations(slots.iter().map(|&s| &model.slots[s]));
            if choices.len() > MAX_CHANNEL_COMBINATIONS {
                return Err(Stop::Exhaustive(format!(
                    "BranchAndBound channel {i} has {} local slot combinations (> {MAX_CHANNEL_COMBINATIONS}); falling back to Exhaustive",
                    choices.len()
                )));
            }
            let is_masked = base.channels[i].is_masked();
            n_fits += usize::from(!is_masked);
            let bound = |(c, candidates): (usize, &Vec<usize>)| -> Result<f64, String> {
                let mut penalty = 0.0;
                let mut channel = base.channels[i].clone();
                for (&s, &candidate) in slots.iter().zip(candidates) {
                    let slot = &model.slots[s];
                    penalty += slot.penalty_for(candidate, &mask);
                    slot.install(candidate, &mut channel);
                }
                if is_masked {
                    return Ok(penalty);
                }
                let part = shares.relaxation(base, i, channel, fixed);
                let nll = minimum(&part, seed_of(0xD15C_0001, i, c))?;
                Ok(nll.map_or(f64::NEG_INFINITY, |nll| nll + penalty + part.offset))
            };
            let bounds = choices.par_iter().enumerate().map(bound);
            let bounds: Vec<f64> = bounds.collect::<Result<_, String>>()?;
            let mut options: Vec<(Vec<usize>, f64)> = choices.into_iter().zip(bounds).collect();
            options.sort_by(|a, b| a.1.total_cmp(&b.1).then_with(|| a.0.cmp(&b.0)));
            groups.push(Group { slots, options });
        }
        let spread = |group: &Group| {
            let (lowest, highest) = (group.lowest(), group.options[group.options.len() - 1].1);
            if lowest.is_finite() {
                highest - lowest
            } else {
                0.0
            }
        };
        groups.sort_by(|a, b| spread(b).total_cmp(&spread(a)));

        let mut lowest_from = vec![0.0; groups.len() + 1];
        let mut n_leaves_from = vec![1usize; groups.len() + 1];
        for (d, group) in groups.iter().enumerate().rev() {
            lowest_from[d] = lowest_from[d + 1] + group.lowest();
            n_leaves_from[d] = n_leaves_from[d + 1].saturating_mul(group.options.len());
        }
        Ok(Self {
            constant,
            groups,
            lowest_from,
            n_leaves_from,
            n_fits,
            tolerance: fitter.options.tolerance,
        })
    }

    fn margin(&self, bound: f64, nll: f64) -> f64 {
        bnb_prune_margin(self.tolerance, self.n_fits, bound, nll)
    }

    /// Whether a fit is below its bound, which happens if a fit for the bound has missed the lowest minimum.
    fn is_violated(&self, bound: f64, fit: &ComboFit) -> bool {
        bound > fit.penalized_nll + self.margin(bound, fit.penalized_nll)
    }

    fn check(&self, combo: &str, bound: f64, fit: &ComboFit) -> Result<(), Stop> {
        if !self.is_violated(bound, fit) {
            return Ok(());
        }
        let nll = fit.penalized_nll;
        Err(Stop::Exhaustive(format!(
            "BranchAndBound detected lower-bound violation on {combo} (lower_bound={bound:.6} > achieved={nll:.6} + margin={:.3e}); falling back to Exhaustive",
            self.margin(bound, nll)
        )))
    }
}

/// The combinations with the same candidates in the first `depth` groups.
struct Subtree {
    depth: usize,
    /// These candidates; the others do not matter.
    combo: Vec<usize>,
    /// The sum of their bounds.
    sum: f64,
    /// How far the bound is above the best NLL.
    gap: f64,
}

/// A search from group to group.
struct Walk<'a> {
    fitter: &'a Fitter<'a>,
    tree: &'a Tree,
    /// All fits so far; the first is the default combination.
    fits: Vec<ComboFit>,
    best: usize,
    pruned: Vec<Subtree>,
}

impl Walk<'_> {
    /// Visit the combinations with the candidates of `combo` in the first `depth` groups, with `sum` the sum of their
    /// bounds and `bound` that of the NLL.
    fn visit(
        &mut self,
        depth: usize,
        sum: f64,
        bound: f64,
        combo: &mut [usize],
    ) -> Result<(), Stop> {
        let tree = self.tree;
        let best = self.fits[self.best].penalized_nll;
        if bound - tree.margin(bound, best) > best {
            self.pruned.push(Subtree {
                depth,
                combo: combo.to_vec(),
                sum,
                gap: bound - best,
            });
            return Ok(());
        }
        let Some(group) = tree.groups.get(depth) else {
            return self.fit(bound, combo);
        };
        for (i, (_, option)) in group.options.iter().enumerate() {
            group.put(i, combo);
            let below = tree.constant + sum + option + tree.lowest_from[depth + 1];
            self.visit(depth + 1, sum + option, below, combo)?;
        }
        Ok(())
    }

    /// Fit a combination, from the start of the caller and from the best point so far: the minimum near the latter
    /// need not be the lowest one of another combination (`EXT-33`).
    fn fit(&mut self, bound: f64, combo: &[usize]) -> Result<(), Stop> {
        if combo == self.fits[0].combo {
            return Ok(());
        }
        let mut fit = self.fitter.fit_from(combo, self.fitter.start)?;
        let best = &self.fits[self.best];
        if best.penalized_nll.is_finite() {
            let other = self.fitter.fit_from(combo, Some(&best.fit.point))?;
            let difference = other.penalized_nll - fit.penalized_nll;
            let is_converged_instead = other.fit.converged && !fit.fit.converged;
            if difference < -1e-9 || (difference.abs() <= 1e-9 && is_converged_instead) {
                fit = other;
            }
        }
        self.tree.check(&format!("combo {combo:?}"), bound, &fit)?;
        if fit.penalized_nll < best.penalized_nll {
            self.best = self.fits.len();
        }
        self.fits.push(fit);
        Ok(())
    }
}

/// The combinations that a search left out, numbered from one subtree to the next without the default combination,
/// which is always fitted.
struct Pruned<'a> {
    tree: &'a Tree,
    subtrees: Vec<Subtree>,
    /// The number of combinations, with the default, in the subtrees before each and in all.
    n_before: Vec<usize>,
    /// The place of the default combination in this count, if it is there.
    default: Option<usize>,
    smallest_gap: f64,
}

impl<'a> Pruned<'a> {
    fn new(tree: &'a Tree, subtrees: Vec<Subtree>, default_combo: &[usize]) -> Self {
        let options = tree
            .groups
            .iter()
            .map(|group| group.position(default_combo));
        let options: Vec<usize> = options.collect();
        let mut n_before = vec![0];
        let mut n = 0usize;
        let mut default = None;
        let mut smallest_gap = f64::INFINITY;
        for subtree in &subtrees {
            let (above, below) = options.split_at(subtree.depth);
            let mut groups = tree.groups.iter().zip(above);
            let holds_default = groups.all(|(group, i)| group.position(&subtree.combo) == *i);
            if holds_default {
                let strides = &tree.n_leaves_from[subtree.depth + 1..];
                default = Some(
                    below
                        .iter()
                        .zip(strides)
                        .fold(n, |at, (i, stride)| at + i * stride),
                );
            }
            let n_leaves = tree.n_leaves_from[subtree.depth];
            if n_leaves > usize::from(holds_default) {
                smallest_gap = subtree.gap.min(smallest_gap);
            }
            n = n.saturating_add(n_leaves);
            n_before.push(n);
        }
        Self {
            tree,
            subtrees,
            n_before,
            default,
            smallest_gap,
        }
    }

    fn n_leaves(&self) -> usize {
        self.n_before[self.subtrees.len()] - usize::from(self.default.is_some())
    }

    /// The combination at `position`, and its bound.
    fn leaf(&self, position: usize) -> (Vec<usize>, f64) {
        let is_after_default = self.default.is_some_and(|default| position >= default);
        let position = position + usize::from(is_after_default);
        let i = self.n_before.partition_point(|&n| n <= position) - 1;
        let Subtree {
            depth, combo, sum, ..
        } = &self.subtrees[i];
        let mut combo = combo.clone();
        let mut bound = self.tree.constant + sum;
        let mut rest = position - self.n_before[i];
        let groups = self.tree.groups.iter().zip(&self.tree.n_leaves_from[1..]);
        for (group, stride) in groups.skip(*depth) {
            let option = rest / stride;
            rest %= stride;
            group.put(option, &mut combo);
            bound += group.options[option].1;
        }
        (combo, bound)
    }

    /// Fit some of the combinations after all. If one is better than the best fit or below its bound, the bounds were
    /// wrong, and every other combination is fitted as well (`REV-24`, `DISC-04`).
    fn audited(
        &self,
        fitter: &Fitter,
        audit: Audit,
        mut fits: Vec<ComboFit>,
        mut report: BnbAuditReport,
    ) -> Result<Outcome, String> {
        let best = &fits[best_of(&fits).unwrap_or(0)];
        let fit = |position| -> Result<(f64, ComboFit), String> {
            let (combo, bound) = self.leaf(position);
            let fit = fitter.fit_from(&combo, fitter.start)?;
            let other = fitter.fit_from(&combo, Some(&best.fit.point))?;
            let is_lower = other.penalized_nll < fit.penalized_nll;
            Ok((bound, if is_lower { other } else { fit }))
        };
        let positions = audit.positions(self.n_leaves()).into_par_iter();
        let audited: Vec<(f64, ComboFit)> = positions.map(fit).collect::<Result<_, String>>()?;

        let lowest = |values: &mut dyn Iterator<Item = f64>| {
            let lowest = values.filter(|v| v.is_finite()).reduce(f64::min);
            lowest.unwrap_or(f64::NAN)
        };
        report.audited_pruned_leaves = audited.len();
        report.worst_bound_slack =
            lowest(&mut audited.iter().map(|(bound, fit)| fit.penalized_nll - bound));
        report.worst_winner_gap =
            lowest(&mut (audited.iter()).map(|(_, fit)| fit.penalized_nll - best.penalized_nll));
        let is_better = |(_, fit): &&(f64, ComboFit)| fit.is_better_than(best);
        let is_violated = |(bound, fit): &&(f64, ComboFit)| self.tree.is_violated(*bound, fit);
        report.false_prune_count = audited.iter().filter(is_better).count();
        report.bound_violation_count = audited.iter().filter(is_violated).count();
        let is_wrong = report.false_prune_count > 0 || report.bound_violation_count > 0;
        report.certified = !is_wrong && audited.len() == self.n_leaves();

        let mut warnings = Vec::new();
        if report.false_prune_count > 0 {
            warnings.push(format!(
                "BranchAndBound pruned-leaf audit detected {} false prune(s) out of {} audited pruned leaves (worst_winner_gap = {:.6}); merged audited leaves and fell back to Exhaustive",
                report.false_prune_count, report.audited_pruned_leaves, report.worst_winner_gap
            ));
        }
        if report.bound_violation_count > 0 {
            warnings.push(format!(
                "BranchAndBound pruned-leaf audit detected {} relaxation lower-bound violation(s) (worst_bound_slack = {:.6}); merged audited leaves and fell back to Exhaustive",
                report.bound_violation_count, report.worst_bound_slack
            ));
        }
        if is_wrong {
            fits.extend(audited.into_iter().map(|(_, fit)| fit));
            fits = with_all_others(fitter, fits)?;
            report.fell_back_to_exhaustive = true;
            report.evaluated_leaves = fits.len();
        }
        Ok(Outcome {
            fits,
            warnings,
            audit: report,
        })
    }
}

/// `fits` and those of all other combinations, in the order of the combinations.
fn with_all_others(fitter: &Fitter, mut fits: Vec<ComboFit>) -> Result<Vec<ComboFit>, String> {
    let fitted: BTreeSet<&Vec<usize>> = fits.iter().map(|fit| &fit.combo).collect();
    let mut others = fitter.model.enumerate_combinations();
    others.retain(|combo| !fitted.contains(combo));
    fits.extend(fitter.fit_all(&others, &Starts::new())?);
    fits.sort_by(|a, b| a.combo.cmp(&b.combo));
    Ok(fits)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::discrete::{fit_discrete, fit_discrete_with, DiscreteCandidate, DiscreteSlot};
    use crate::fit::Rng;
    use crate::parametric::{
        BinnedParametricData, ParamComponent, ParametricChannel, ParametricModel,
    };
    use crate::pdfs::{Exponential, Gaussian, ParamRef, Pdf, PowerLaw};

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
            let shares = Shares::new(dm);
            let mut channel_slots: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
            for (s, slot) in dm.slots.iter().enumerate() {
                channel_slots.entry(slot.channel_idx).or_default().push(s);
            }
            let fitter = Fitter {
                model: dm,
                fixed: &[],
                start: None,
                options: opts,
            };
            let default_eval = fitter.fit_from(&dm.default_combo(), None).unwrap();
            let inc = Some(default_eval.fit.point.as_slice());

            let mut fixed_lb = 0.0_f64;
            let mut n_sub = 0usize;
            for (ci, ch) in dm.base.channels.iter().enumerate() {
                if channel_slots.contains_key(&ci) || shares.is_empty(&dm.base, ci) {
                    continue;
                }
                let relaxed = shares.relaxation(&dm.base, ci, ch.clone(), &[]);
                let seed =
                    splitmix64(0xF1ED_0001 ^ (ci as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
                let nll = relaxed
                    .minimum(&fitter, inc, &shares.shared_params, seed)
                    .unwrap()
                    .expect("converged with a finite NLL");
                fixed_lb += nll + relaxed.offset;
                n_sub += 1;
            }
            fixed_lb += shares.remaining_constraints(&dm.base, &[]);

            let mask = dm.constant_mask();
            let mut per_slot_lbs: Vec<Vec<f64>> = Vec::with_capacity(dm.slots.len());
            for (s_idx, slot) in dm.slots.iter().enumerate() {
                let ci = slot.channel_idx;
                n_sub += 1;
                let mut lbs = Vec::with_capacity(slot.candidates.len());
                for (c_idx, cand) in slot.candidates.iter().enumerate() {
                    let pen = slot.penalty_for(c_idx, &mask);
                    let mut swapped = dm.base.channels[ci].clone();
                    if let ParametricChannel::BinnedParametric { components, .. } = &mut swapped {
                        components[slot.component_idx].pdf = cand.pdf.clone();
                    }
                    let relaxed = shares.relaxation(&dm.base, ci, swapped, &[]);
                    let seed = splitmix64(
                        0xD15C_0001
                            ^ (ci as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)
                            ^ (c_idx as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9),
                    );
                    let nll = relaxed
                        .minimum(&fitter, inc, &shares.shared_params, seed)
                        .unwrap()
                        .expect("converged with a finite NLL");
                    lbs.push(nll + pen + relaxed.offset);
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
    fn rev24_audit_fallback_merges_audited_and_completes_exhaustive() {
        // Build a 2-slot x 2-candidate (4-combo) model and simulate a partial BnB run (1 leaf)
        // plus 1 audited leaf; verify `with_all_others` keeps both, evaluates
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
        let fitter = Fitter {
            model: &dm,
            fixed: &fixed,
            start: None,
            options: opts,
        };
        let bnb_partial = fitter.fit_from(&[1, 1], None).unwrap();
        let audited_partial = fitter.fit_from(&[0, 1], None).unwrap();
        let merged = with_all_others(&fitter, vec![bnb_partial, audited_partial]).unwrap();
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
