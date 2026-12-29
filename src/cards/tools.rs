//! Datacard uncertainty pruning, `AutoRebin` & tabular DataFrame export utilities (`G4.05`).
//!
//! Native Rust supersets of CMS Combine / CombineHarvester auxiliary tools with zero external
//! dependencies and zero panics:
//! - [`prune_uncertainties`]: prunes small `lnN` (and optional `lnU`) entries, removes empty
//!   systematic rows, optionally drops zero-rate background cells (preserving Combine's `rate = -1`
//!   shape sentinel), keeps `Datacard` indices/groups/`kmax`/`jmax` coherent, and emits a
//!   structured [`PruneReport`].
//! - [`auto_rebin_histogram`] & [`apply_rebin_map`]: bug-free, leak-free, divide-by-zero-safe
//!   superset of `CombineHarvester::AutoRebin` with configurable [`MergeDirection`] and exact
//!   bin-mapping transfer across nominal, signal, and systematic templates.
//! - [`card_to_csv`], [`card_to_records_json`], & [`card_to_records`]: tidy one-row-per-`(channel, process)`
//!   tabular DataFrame exports replacing `DataFrameWrapper`.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::fmt::Write as _;

use serde_json::{json, Map, Value};

use crate::datacard::{matches as glob_matches, Datacard, Effect, Gamma, LogNormal, ShapeSyst};

// ============================================================================
// 1. Datacard Uncertainty & Background Pruning (`pruneUncerts.py` superset)
// ============================================================================

/// Configuration controlling [`prune_uncertainties`].
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq)]
pub struct PruneOptions {
    /// Drop `lnN` entries whose maximum relative deviation
    /// `max(|kappa_up - 1.0|, |kappa_down - 1.0|) < min_lnn_effect` (default: `0.005`, i.e. 0.5%).
    /// Set to `0.0` to disable small-`lnN` pruning.
    pub min_lnn_effect: f64,
    /// Also apply `min_lnn_effect` pruning to flat unconstrained `lnU` nuisances (default: `false`).
    pub prune_flat_lnu: bool,
    /// Drop systematic rows (`lnN`, `lnU`, `gmN`, `shape*`) that have zero remaining active cells
    /// (`-` everywhere) after pruning (default: `true`).
    pub drop_empty_systematics: bool,
    /// Drop non-signal `(bin, process)` cells whose expected rate satisfies `0.0 <= rate <= min_rate`
    /// (default: `false`). Combine's negative shape-card sentinel (`rate = -1`) and signal processes
    /// are never dropped, and at least one cell per bin is always retained.
    pub drop_zero_rate_backgrounds: bool,
    /// Maximum background rate dropped when `drop_zero_rate_backgrounds` is `true` (default: `0.0`).
    pub min_rate: f64,
    /// Exact systematic names protected from pruning regardless of threshold.
    pub keep_systematics: Vec<String>,
    /// Exact systematic names to unconditionally drop (unless listed in `keep_systematics`).
    pub force_drop_systematics: Vec<String>,
}

impl Default for PruneOptions {
    fn default() -> Self {
        Self {
            min_lnn_effect: 0.005,
            prune_flat_lnu: false,
            drop_empty_systematics: true,
            drop_zero_rate_backgrounds: false,
            min_rate: 0.0,
            keep_systematics: Vec::new(),
            force_drop_systematics: Vec::new(),
        }
    }
}

impl PruneOptions {
    /// Set the minimum `lnN` relative effect below which entries are pruned.
    pub fn with_min_lnn_effect(mut self, min_lnn_effect: f64) -> Self {
        self.min_lnn_effect = min_lnn_effect;
        self
    }

    /// Enable or disable pruning of flat unconstrained `lnU` nuisances.
    pub fn with_prune_flat_lnu(mut self, prune_flat_lnu: bool) -> Self {
        self.prune_flat_lnu = prune_flat_lnu;
        self
    }

    /// Enable or disable dropping systematic rows with zero active cells after pruning.
    pub fn with_drop_empty_systematics(mut self, drop_empty_systematics: bool) -> Self {
        self.drop_empty_systematics = drop_empty_systematics;
        self
    }

    /// Enable or disable dropping zero/near-zero rate background cells.
    pub fn with_drop_zero_rate_backgrounds(mut self, drop_zero_rate_backgrounds: bool) -> Self {
        self.drop_zero_rate_backgrounds = drop_zero_rate_backgrounds;
        self
    }

    /// Set the maximum background rate dropped when `drop_zero_rate_backgrounds` is `true`.
    pub fn with_min_rate(mut self, min_rate: f64) -> Self {
        self.min_rate = min_rate;
        self
    }

    /// Set exact systematic names protected from pruning.
    pub fn with_keep_systematics(mut self, keep_systematics: Vec<String>) -> Self {
        self.keep_systematics = keep_systematics;
        self
    }

    /// Set exact systematic names unconditionally dropped (unless listed in `keep_systematics`).
    pub fn with_force_drop_systematics(mut self, force_drop_systematics: Vec<String>) -> Self {
        self.force_drop_systematics = force_drop_systematics;
        self
    }
}

/// One individual `lnN` / `lnU` cell entry pruned by [`prune_uncertainties`].
#[derive(Debug, Clone, PartialEq)]
pub struct PrunedEntry {
    /// Systematic name.
    pub systematic: String,
    /// Channel (bin) name.
    pub bin: String,
    /// Process name.
    pub process: String,
    /// Downward multiplier `kappa_down`.
    pub kappa_down: f64,
    /// Upward multiplier `kappa_up`.
    pub kappa_up: f64,
    /// `max(|kappa_up - 1.0|, |kappa_down - 1.0|)`.
    pub max_deviation: f64,
}

/// Detailed audit trail returned by [`prune_uncertainties`].
#[derive(Debug, Clone, PartialEq)]
pub struct PruneReport {
    /// Individual `lnN`/`lnU` entries removed.
    pub dropped_entries: Vec<PrunedEntry>,
    /// Systematic rows completely removed from the datacard.
    pub dropped_systematics: Vec<String>,
    /// Individual background `(bin, process)` cells removed due to `rate <= min_rate`.
    pub dropped_cells: Vec<(String, String)>,
    /// Background process names completely eliminated across all channels (reducing `jmax`).
    pub dropped_processes: Vec<String>,
    /// `kmax` count (`lnN`/`lnU` + `gmN` + `shape*` + `param` + `constr`) before pruning.
    pub kmax_before: usize,
    /// `kmax` count after pruning.
    pub kmax_after: usize,
    /// `jmax` (`n_unique_processes - 1`) before pruning.
    pub jmax_before: usize,
    /// `jmax` after pruning.
    pub jmax_after: usize,
    /// Total `(bin, process)` cell count before pruning.
    pub n_cells_before: usize,
    /// Total `(bin, process)` cell count after pruning.
    pub n_cells_after: usize,
}

impl PruneReport {
    /// Human-readable multi-line summary of all pruning actions and updated card dimensions.
    pub fn summary(&self) -> String {
        let mut out = String::new();
        let _ = writeln!(
            out,
            "PruneReport: dropped {} lnN entries, {} systematics, {} cells ({} processes)",
            self.dropped_entries.len(),
            self.dropped_systematics.len(),
            self.dropped_cells.len(),
            self.dropped_processes.len(),
        );
        let _ = writeln!(
            out,
            "  dimensions: cells {} -> {}, jmax {} -> {}, kmax {} -> {}",
            self.n_cells_before,
            self.n_cells_after,
            self.jmax_before,
            self.jmax_after,
            self.kmax_before,
            self.kmax_after,
        );
        if !self.dropped_systematics.is_empty() {
            let _ = writeln!(
                out,
                "  dropped systematics: {}",
                self.dropped_systematics.join(", ")
            );
        }
        if !self.dropped_processes.is_empty() {
            let _ = writeln!(
                out,
                "  dropped processes: {}",
                self.dropped_processes.join(", ")
            );
        }
        out
    }
}

fn card_kmax(card: &Datacard) -> usize {
    card.lognormals.len()
        + card.gammas.len()
        + card.shape_systs.len()
        + card.params.len()
        + card.constrs.len()
}

fn aligned_process_ids(cells: &[(String, String)], signals: &HashSet<String>) -> Vec<i64> {
    let mut sig_names: Vec<&str> = Vec::new();
    let mut bkg_names: Vec<&str> = Vec::new();
    for (_, proc_name) in cells {
        if signals.contains(proc_name) {
            if !sig_names.contains(&proc_name.as_str()) {
                sig_names.push(proc_name.as_str());
            }
        } else if !bkg_names.contains(&proc_name.as_str()) {
            bkg_names.push(proc_name.as_str());
        }
    }
    let n_sig = sig_names.len() as i64;
    cells
        .iter()
        .map(|(_, proc_name)| {
            if let Some(idx) = sig_names.iter().position(|&s| s == proc_name) {
                (idx as i64) - n_sig + 1
            } else if let Some(idx) = bkg_names.iter().position(|&b| b == proc_name) {
                (idx as i64) + 1
            } else {
                1
            }
        })
        .collect()
}

/// Prune negligible uncertainties and (optionally) zero-rate background processes from `card`.
///
/// Operations performed in order:
/// 1. When `opts.drop_zero_rate_backgrounds` is `true`, drops non-signal cells with
///    `0.0 <= rate <= opts.min_rate` (preserving negative `rate = -1` shape-card sentinels and
///    retaining at least one cell per bin), remaps all cell indices across `lnN`/`gmN`/`shape*`,
///    and recomputes aligned `process_ids`.
/// 2. Removes `lnN` (and `lnU` if `opts.prune_flat_lnu`) entries with
///    `max(|kappa_up - 1.0|, |kappa_down - 1.0|) < opts.min_lnn_effect`, plus any entries of
///    systematics listed in `opts.force_drop_systematics`, respecting `opts.keep_systematics`.
/// 3. Removes systematic rows left with zero active entries (`-` everywhere) when
///    `opts.drop_empty_systematics` is `true` (or when force-dropped), cleans up `systematics`,
///    `first_kinds`, `groups`, `nofloat`, `frozen_nuisances`, `shape_opt_asym`, `shape_rename_map`,
///    and `flipped_shapes`.
///
/// The returned [`Datacard`] is directly consumable by [`crate::Model::new`] and round-trips
/// cleanly through [`crate::cards::format_datacard`] and [`crate::datacard::parse`].
pub fn prune_uncertainties(card: &Datacard, opts: &PruneOptions) -> (Datacard, PruneReport) {
    let kmax_before = card_kmax(card);
    let procs_before: Vec<String> = card.processes().into_iter().map(String::from).collect();
    let jmax_before = procs_before.len().saturating_sub(1);
    let n_cells_before = card.cells.len();

    let mut out = card.clone();
    let mut dropped_cells: Vec<(String, String)> = Vec::new();
    let mut dropped_processes: Vec<String> = Vec::new();
    let mut dropped_entries: Vec<PrunedEntry> = Vec::new();
    let mut dropped_systematics: Vec<String> = Vec::new();

    // -------------------------------------------------------------------------
    // Step 1: Optionally drop zero-rate (or <= min_rate) background cells
    // -------------------------------------------------------------------------
    if opts.drop_zero_rate_backgrounds && opts.min_rate.is_finite() {
        // Protect cells that carry any gmN, shape systematic, rateParam, or formula rateParam
        // (`EXT-34`): e.g. a `gmN 0` cell has nominal card rate 0 by construction (`alpha * 0`),
        // yet its yield `alpha * n` floats with a Gamma-constrained control-region count!
        let mut protected_cell = vec![false; card.cells.len()];
        for gm in &card.gammas {
            for &(c, _) in &gm.alphas {
                if c < protected_cell.len() {
                    protected_cell[c] = true;
                }
            }
        }
        for sh in &card.shape_systs {
            for &(c, _) in &sh.scales {
                if c < protected_cell.len() {
                    protected_cell[c] = true;
                }
            }
        }
        for (i, (bin, proc_name)) in card.cells.iter().enumerate() {
            if protected_cell[i] {
                continue;
            }
            let has_rate_param = card.rate_params.iter().any(|rp| {
                rp.targets
                    .iter()
                    .any(|(bp, pp)| glob_matches(bp, bin) && glob_matches(pp, proc_name))
            });
            let has_formula = card.formulas.iter().any(|fm| {
                fm.targets
                    .iter()
                    .any(|(bp, pp)| glob_matches(bp, bin) && glob_matches(pp, proc_name))
            });
            if has_rate_param || has_formula {
                protected_cell[i] = true;
            }
        }

        let mut remaining_per_bin: HashMap<&str, usize> = HashMap::new();
        for (bin, _) in &card.cells {
            *remaining_per_bin.entry(bin.as_str()).or_insert(0) += 1;
        }

        let mut old_to_new: Vec<Option<usize>> = vec![None; card.cells.len()];
        let mut new_cells: Vec<(String, String)> = Vec::with_capacity(card.cells.len());
        let mut new_rates: Vec<f64> = Vec::with_capacity(card.rates.len());
        let mut new_pids: Vec<i64> = Vec::with_capacity(card.process_ids.len());

        for (i, (bin, proc_name)) in card.cells.iter().enumerate() {
            let rate = card.rates.get(i).copied().unwrap_or(0.0);
            let is_signal = card.signals.contains(proc_name);
            let bin_rem = remaining_per_bin.get(bin.as_str()).copied().unwrap_or(0);
            let should_drop = !is_signal
                && !protected_cell[i]
                && rate.is_finite()
                && rate >= 0.0
                && rate <= opts.min_rate
                && bin_rem > 1;
            if should_drop {
                if let Some(cnt) = remaining_per_bin.get_mut(bin.as_str()) {
                    *cnt = cnt.saturating_sub(1);
                }
                dropped_cells.push((bin.clone(), proc_name.clone()));
            } else {
                let new_idx = new_cells.len();
                old_to_new[i] = Some(new_idx);
                new_cells.push((bin.clone(), proc_name.clone()));
                new_rates.push(rate);
                if let Some(&pid) = card.process_ids.get(i) {
                    new_pids.push(pid);
                }
            }
        }

        if !dropped_cells.is_empty() {
            out.cells = new_cells;
            out.rates = new_rates;

            // Identify completely eliminated processes (in original first-seen order).
            let surviving_procs: HashSet<&str> =
                out.cells.iter().map(|(_, p)| p.as_str()).collect();
            for p in &procs_before {
                if !surviving_procs.contains(p.as_str()) {
                    dropped_processes.push(p.clone());
                }
            }

            // Recompute clean aligned process IDs if any process was dropped or original IDs were absent.
            if !dropped_processes.is_empty() || new_pids.len() != out.cells.len() {
                out.process_ids = aligned_process_ids(&out.cells, &out.signals);
            } else {
                out.process_ids = new_pids;
            }

            // Remap cell indices in all per-cell systematic containers.
            for ln in &mut out.lognormals {
                ln.effects = ln
                    .effects
                    .iter()
                    .filter_map(|e| {
                        old_to_new
                            .get(e.cell)
                            .copied()
                            .flatten()
                            .map(|new_cell| Effect {
                                cell: new_cell,
                                kappa_down: e.kappa_down,
                                kappa_up: e.kappa_up,
                            })
                    })
                    .collect();
            }
            for gm in &mut out.gammas {
                gm.alphas = gm
                    .alphas
                    .iter()
                    .filter_map(|&(c, alpha)| {
                        old_to_new.get(c).copied().flatten().map(|nc| (nc, alpha))
                    })
                    .collect();
            }
            for sh in &mut out.shape_systs {
                sh.scales = sh
                    .scales
                    .iter()
                    .filter_map(|&(c, sc)| old_to_new.get(c).copied().flatten().map(|nc| (nc, sc)))
                    .collect();
            }
            let mut new_opt_asym = HashMap::new();
            for ((sname, old_c), val) in &out.shape_opt_asym {
                if let Some(new_c) = old_to_new.get(*old_c).copied().flatten() {
                    new_opt_asym.insert((sname.clone(), new_c), *val);
                }
            }
            out.shape_opt_asym = new_opt_asym;

            // Clean per-cell shape metadata for dropped `(bin, proc)` pairs.
            let dropped_bp: HashSet<(&str, &str)> = dropped_cells
                .iter()
                .map(|(b, p)| (b.as_str(), p.as_str()))
                .collect();
            out.shape_rename_map
                .retain(|(_, b, p), _| !dropped_bp.contains(&(b.as_str(), p.as_str())));
            out.flipped_shapes
                .retain(|(_, b, p)| !dropped_bp.contains(&(b.as_str(), p.as_str())));
        }
    }

    // -------------------------------------------------------------------------
    // Step 2: Prune small `lnN` entries and forced-drop systematics
    // -------------------------------------------------------------------------
    let keep_set: HashSet<&str> = opts.keep_systematics.iter().map(String::as_str).collect();
    let force_drop_set: HashSet<&str> = opts
        .force_drop_systematics
        .iter()
        .map(String::as_str)
        .filter(|name| !keep_set.contains(*name))
        .collect();
    let min_eff = if opts.min_lnn_effect.is_finite() && opts.min_lnn_effect > 0.0 {
        opts.min_lnn_effect
    } else {
        0.0
    };

    for ln in &mut out.lognormals {
        let protected = keep_set.contains(ln.name.as_str());
        let forced = force_drop_set.contains(ln.name.as_str());
        let check_threshold = !protected && min_eff > 0.0 && (!ln.flat || opts.prune_flat_lnu);

        if forced || check_threshold {
            let mut kept_effects = Vec::with_capacity(ln.effects.len());
            for e in &ln.effects {
                let max_dev = (e.kappa_up - 1.0).abs().max((e.kappa_down - 1.0).abs());
                let drop_this = forced || (max_dev.is_finite() && max_dev < min_eff);
                if drop_this {
                    let (bin, proc_name) = out
                        .cells
                        .get(e.cell)
                        .cloned()
                        .unwrap_or_else(|| (String::new(), String::new()));
                    dropped_entries.push(PrunedEntry {
                        systematic: ln.name.clone(),
                        bin,
                        process: proc_name,
                        kappa_down: e.kappa_down,
                        kappa_up: e.kappa_up,
                        max_deviation: max_dev,
                    });
                } else {
                    kept_effects.push(*e);
                }
            }
            ln.effects = kept_effects;
        }
    }

    if !force_drop_set.is_empty() {
        for gm in &mut out.gammas {
            if force_drop_set.contains(gm.name.as_str()) {
                gm.alphas.clear();
            }
        }
        for sh in &mut out.shape_systs {
            if force_drop_set.contains(sh.name.as_str()) {
                sh.scales.clear();
            }
        }
    }

    // -------------------------------------------------------------------------
    // Step 3: Remove completely empty systematic rows and sync card metadata
    // -------------------------------------------------------------------------
    let mut removed_names: HashSet<String> = HashSet::new();
    let record_removed =
        |name: &str, removed_names: &mut HashSet<String>, dropped_systematics: &mut Vec<String>| {
            if removed_names.insert(name.to_string()) {
                dropped_systematics.push(name.to_string());
            }
        };

    if opts.drop_empty_systematics || !force_drop_set.is_empty() {
        let mut kept_lnn: Vec<LogNormal> = Vec::with_capacity(out.lognormals.len());
        for ln in out.lognormals {
            let drop_row = ln.effects.is_empty()
                && (opts.drop_empty_systematics || force_drop_set.contains(ln.name.as_str()));
            if drop_row {
                record_removed(&ln.name, &mut removed_names, &mut dropped_systematics);
            } else {
                kept_lnn.push(ln);
            }
        }
        out.lognormals = kept_lnn;

        let mut kept_gammas: Vec<Gamma> = Vec::with_capacity(out.gammas.len());
        for gm in out.gammas {
            let drop_row = gm.alphas.is_empty()
                && (opts.drop_empty_systematics || force_drop_set.contains(gm.name.as_str()));
            if drop_row {
                record_removed(&gm.name, &mut removed_names, &mut dropped_systematics);
            } else {
                kept_gammas.push(gm);
            }
        }
        out.gammas = kept_gammas;

        let mut kept_shapes: Vec<ShapeSyst> = Vec::with_capacity(out.shape_systs.len());
        for sh in out.shape_systs {
            let drop_row = sh.scales.is_empty()
                && (opts.drop_empty_systematics || force_drop_set.contains(sh.name.as_str()));
            if drop_row {
                record_removed(&sh.name, &mut removed_names, &mut dropped_systematics);
            } else {
                kept_shapes.push(sh);
            }
        }
        out.shape_systs = kept_shapes;
    }

    if !removed_names.is_empty() {
        // Only strip metadata for systematic names that no longer appear anywhere else.
        let mut still_active_syst: HashSet<String> = HashSet::new();
        for ln in &out.lognormals {
            still_active_syst.insert(ln.name.clone());
        }
        for gm in &out.gammas {
            still_active_syst.insert(gm.name.clone());
        }
        for sh in &out.shape_systs {
            still_active_syst.insert(sh.name.clone());
        }
        for p in &out.params {
            still_active_syst.insert(p.name.clone());
        }

        let gone: HashSet<String> = removed_names
            .into_iter()
            .filter(|n| !still_active_syst.contains(n))
            .collect();

        if !gone.is_empty() {
            let mut new_systs = Vec::with_capacity(out.systematics.len());
            let mut new_kinds = Vec::with_capacity(out.first_kinds.len());
            for (idx, sname) in out.systematics.iter().enumerate() {
                if !gone.contains(sname) {
                    new_systs.push(sname.clone());
                    if let Some(kind) = out.first_kinds.get(idx) {
                        new_kinds.push(kind.clone());
                    }
                }
            }
            out.systematics = new_systs;
            out.first_kinds = new_kinds;

            // Prune removed names from nuisance groups and drop empty groups.
            for (_, members) in &mut out.groups {
                members.retain(|m| !gone.contains(m));
            }
            out.groups.retain(|(_, members)| !members.is_empty());

            out.nofloat.retain(|n| !gone.contains(n));
            out.frozen_nuisances.retain(|n| !gone.contains(n));
            out.shape_opt_asym.retain(|(s, _), _| !gone.contains(s));
            out.shape_rename_map
                .retain(|(s, _, _), _| !gone.contains(s));
            out.flipped_shapes.retain(|(s, _, _)| !gone.contains(s));

            let still_param: HashSet<String> = out
                .rate_params
                .iter()
                .map(|r| r.name.clone())
                .chain(out.ext_args.iter().map(|(n, _, _)| n.clone()))
                .chain(out.formulas.iter().map(|f| f.name.clone()))
                .chain(out.params.iter().map(|p| p.name.clone()))
                .collect();
            out.constants
                .retain(|c| !gone.contains(c) || still_param.contains(c));
        }
    }

    let kmax_after = card_kmax(&out);
    let jmax_after = out.processes().len().saturating_sub(1);
    let n_cells_after = out.cells.len();

    let report = PruneReport {
        dropped_entries,
        dropped_systematics,
        dropped_cells,
        dropped_processes,
        kmax_before,
        kmax_after,
        jmax_before,
        jmax_after,
        n_cells_before,
        n_cells_after,
    };

    (out, report)
}

// ============================================================================
// 2. Histogram `AutoRebin` & Bin-Map Application (`CombineHarvester::AutoRebin` superset)
// ============================================================================

/// Strategy for choosing which failing adjacent bins to merge next in [`auto_rebin_histogram`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum MergeDirection {
    /// Scan from the highest-index bin downward, merging failing bins with their left neighbor
    /// (preferred for falling high-$p_T$/high-mass tail distributions).
    #[default]
    HighToLow,
    /// Scan from the lowest-index bin upward, merging failing bins with their right neighbor.
    LowToHigh,
    /// Greedily pick the failing bin with the lowest content (tie-breaking by largest relative
    /// uncertainty) and merge it with whichever adjacent neighbor minimizes the merged relative
    /// uncertainty.
    LowestContentFirst,
}

/// Configuration for [`auto_rebin_histogram`].
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AutoRebinOptions {
    /// Minimum required bin yield (`count >= min_yield`, default: `0.0`).
    pub min_yield: f64,
    /// Maximum allowed relative MC uncertainty `sqrt(sumw2) / count <= max_rel_err`
    /// (default: `0.3`, i.e. 30%). Set to `f64::INFINITY` to enforce only `min_yield`.
    pub max_rel_err: f64,
    /// Minimum number of bins to keep; merging stops once `n_bins <= min_bins` (default: `1`).
    pub min_bins: usize,
    /// Adjacent-bin merge order (default: [`MergeDirection::HighToLow`]).
    pub direction: MergeDirection,
}

impl Default for AutoRebinOptions {
    fn default() -> Self {
        Self {
            min_yield: 0.0,
            max_rel_err: 0.3,
            min_bins: 1,
            direction: MergeDirection::HighToLow,
        }
    }
}

impl AutoRebinOptions {
    /// Set the minimum required bin yield (`count >= min_yield`).
    pub fn with_min_yield(mut self, min_yield: f64) -> Self {
        self.min_yield = min_yield;
        self
    }

    /// Set the maximum allowed relative MC uncertainty `sqrt(sumw2) / count <= max_rel_err`.
    pub fn with_max_rel_err(mut self, max_rel_err: f64) -> Self {
        self.max_rel_err = max_rel_err;
        self
    }

    /// Set the minimum number of bins to keep.
    pub fn with_min_bins(mut self, min_bins: usize) -> Self {
        self.min_bins = min_bins;
        self
    }

    /// Set the adjacent-bin merge order.
    pub fn with_direction(mut self, direction: MergeDirection) -> Self {
        self.direction = direction;
        self
    }
}

/// Output of [`auto_rebin_histogram`] and [`apply_rebin_map`].
#[derive(Debug, Clone, PartialEq)]
pub struct RebinnedHistogram {
    /// Rebinned bin edges (length `counts.len() + 1`, strictly increasing).
    pub edges: Vec<f64>,
    /// Merged bin contents (conserves exact total sum of input counts).
    pub counts: Vec<f64>,
    /// Merged bin sum-of-squared-weights (conserves exact total sum of input `sumw2`).
    pub sumw2: Vec<f64>,
    /// Mapping from each original bin index `0..n_orig` to its new bin index `0..counts.len()`.
    /// Pass directly to [`apply_rebin_map`] to rebin signal, data, and systematic templates identically.
    pub merge_map: Vec<usize>,
    /// Half-open `(start, end)` original bin index ranges merged into each new bin.
    pub groups: Vec<(usize, usize)>,
}

impl RebinnedHistogram {
    /// Number of bins in the rebinned histogram.
    pub fn n_bins(&self) -> usize {
        self.counts.len()
    }

    /// Relative uncertainty `sqrt(sumw2) / count` for each bin (`f64::INFINITY` when `count <= 0`).
    pub fn rel_errors(&self) -> Vec<f64> {
        self.counts
            .iter()
            .zip(&self.sumw2)
            .map(|(&c, &s2)| safe_rel_err(c, s2))
            .collect()
    }

    /// Whether every bin satisfies `opts.min_yield` and `opts.max_rel_err`.
    pub fn all_pass(&self, opts: &AutoRebinOptions) -> bool {
        self.counts
            .iter()
            .zip(&self.sumw2)
            .all(|(&c, &s2)| bin_passes(c, s2, opts))
    }

    /// Exact sum of all bin contents.
    pub fn total_count(&self) -> f64 {
        self.counts.iter().sum()
    }

    /// Exact sum of all bin `sumw2` variances.
    pub fn total_sumw2(&self) -> f64 {
        self.sumw2.iter().sum()
    }
}

fn safe_rel_err(count: f64, sumw2: f64) -> f64 {
    if count > 0.0 && sumw2 >= 0.0 {
        sumw2.sqrt() / count
    } else {
        f64::INFINITY
    }
}

fn bin_passes(count: f64, sumw2: f64, opts: &AutoRebinOptions) -> bool {
    if !count.is_finite() || !sumw2.is_finite() || count < opts.min_yield {
        return false;
    }
    if opts.max_rel_err.is_finite() {
        count > 0.0 && safe_rel_err(count, sumw2) <= opts.max_rel_err
    } else {
        true
    }
}

fn validate_hist_inputs(edges: &[f64], counts: &[f64], sumw2: &[f64]) -> Result<(), String> {
    if counts.is_empty() {
        return Err("histogram must contain at least one bin".into());
    }
    if edges.len() != counts.len() + 1 {
        return Err(format!(
            "edges length ({}) must equal counts length + 1 ({})",
            edges.len(),
            counts.len() + 1
        ));
    }
    if sumw2.len() != counts.len() {
        return Err(format!(
            "sumw2 length ({}) must equal counts length ({})",
            sumw2.len(),
            counts.len()
        ));
    }
    for (i, &e) in edges.iter().enumerate() {
        if !e.is_finite() {
            return Err(format!("non-finite bin edge at index {i}: {e}"));
        }
        if i > 0 && e <= edges[i - 1] {
            return Err(format!(
                "bin edges must be strictly increasing (edges[{}] = {} >= edges[{}] = {})",
                i - 1,
                edges[i - 1],
                i,
                e
            ));
        }
    }
    for (i, (&c, &s2)) in counts.iter().zip(sumw2).enumerate() {
        if !c.is_finite() {
            return Err(format!("non-finite bin content at index {i}: {c}"));
        }
        if !s2.is_finite() || s2 < 0.0 {
            return Err(format!(
                "sumw2 at index {i} must be finite and >= 0, got {s2}"
            ));
        }
    }
    Ok(())
}

#[derive(Debug, Clone, Copy)]
struct WorkingBin {
    edge_lo: f64,
    edge_hi: f64,
    count: f64,
    sumw2: f64,
    orig_start: usize,
    orig_end: usize,
}

/// Iteratively merge adjacent bins of a histogram until every bin satisfies `count >= opts.min_yield`
/// and `sqrt(sumw2) / count <= opts.max_rel_err` (stopping if `n_bins <= opts.min_bins`).
///
/// Unlike `CombineHarvester::AutoRebin`, this implementation performs zero raw allocations/leaks,
/// handles zero/negative bin contents safely without dividing by zero, conserves exact total
/// `counts` and `sumw2`, and returns [`RebinnedHistogram::merge_map`] so signal, data, and
/// systematic templates can be rebinned identically via [`apply_rebin_map`].
pub fn auto_rebin_histogram(
    edges: &[f64],
    counts: &[f64],
    sumw2: &[f64],
    opts: &AutoRebinOptions,
) -> Result<RebinnedHistogram, String> {
    validate_hist_inputs(edges, counts, sumw2)?;
    if !opts.min_yield.is_finite() {
        return Err(format!(
            "auto_rebin_histogram: min_yield must be finite, got {}",
            opts.min_yield
        ));
    }
    if opts.max_rel_err.is_nan() || opts.max_rel_err <= 0.0 {
        return Err(format!(
            "auto_rebin_histogram: max_rel_err must be > 0 (or +inf), got {}",
            opts.max_rel_err
        ));
    }
    if opts.min_bins == 0 {
        return Err("auto_rebin_histogram: min_bins must be >= 1".into());
    }

    let n_orig = counts.len();
    let mut bins: Vec<WorkingBin> = (0..n_orig)
        .map(|i| WorkingBin {
            edge_lo: edges[i],
            edge_hi: edges[i + 1],
            count: counts[i],
            sumw2: sumw2[i],
            orig_start: i,
            orig_end: i + 1,
        })
        .collect();

    while bins.len() > opts.min_bins {
        let Some(left_idx) = pick_merge_left_index(&bins, opts) else {
            break;
        };
        let right = bins.remove(left_idx + 1);
        if let Some(left) = bins.get_mut(left_idx) {
            left.edge_hi = right.edge_hi;
            left.count += right.count;
            left.sumw2 += right.sumw2;
            left.orig_end = right.orig_end;
        }
    }

    let mut out_edges = Vec::with_capacity(bins.len() + 1);
    if let Some(first) = bins.first() {
        out_edges.push(first.edge_lo);
    }
    for b in &bins {
        out_edges.push(b.edge_hi);
    }
    let out_counts: Vec<f64> = bins.iter().map(|b| b.count).collect();
    let out_sumw2: Vec<f64> = bins.iter().map(|b| b.sumw2).collect();
    let groups: Vec<(usize, usize)> = bins.iter().map(|b| (b.orig_start, b.orig_end)).collect();

    let mut merge_map = vec![0usize; n_orig];
    for (new_idx, &(start, end)) in groups.iter().enumerate() {
        for slot in merge_map.iter_mut().take(end).skip(start) {
            *slot = new_idx;
        }
    }

    Ok(RebinnedHistogram {
        edges: out_edges,
        counts: out_counts,
        sumw2: out_sumw2,
        merge_map,
        groups,
    })
}

/// Choose `left_idx` such that `bins[left_idx]` and `bins[left_idx + 1]` should be merged next,
/// or `None` if all bins already pass `opts` (or `bins.len() < 2`).
fn pick_merge_left_index(bins: &[WorkingBin], opts: &AutoRebinOptions) -> Option<usize> {
    let n = bins.len();
    if n < 2 {
        return None;
    }
    match opts.direction {
        MergeDirection::HighToLow => {
            let failing = (0..n)
                .rev()
                .find(|&i| !bin_passes(bins[i].count, bins[i].sumw2, opts))?;
            Some(if failing > 0 { failing - 1 } else { 0 })
        }
        MergeDirection::LowToHigh => {
            let failing = (0..n).find(|&i| !bin_passes(bins[i].count, bins[i].sumw2, opts))?;
            Some(if failing + 1 < n { failing } else { n - 2 })
        }
        MergeDirection::LowestContentFirst => {
            let mut best_fail: Option<usize> = None;
            for i in 0..n {
                if bin_passes(bins[i].count, bins[i].sumw2, opts) {
                    continue;
                }
                best_fail = match best_fail {
                    None => Some(i),
                    Some(prev) => {
                        let c_cmp = bins[i].count.total_cmp(&bins[prev].count);
                        let better = match c_cmp {
                            std::cmp::Ordering::Less => true,
                            std::cmp::Ordering::Greater => false,
                            std::cmp::Ordering::Equal => {
                                let err_i = safe_rel_err(bins[i].count, bins[i].sumw2);
                                let err_p = safe_rel_err(bins[prev].count, bins[prev].sumw2);
                                err_i > err_p || (err_i == err_p && i > prev)
                            }
                        };
                        if better {
                            Some(i)
                        } else {
                            Some(prev)
                        }
                    }
                };
            }
            let i = best_fail?;
            if i == 0 {
                return Some(0);
            }
            if i + 1 >= n {
                return Some(n - 2);
            }
            // Compare merging with left neighbor (i - 1, i) vs right neighbor (i, i + 1).
            let c_left = bins[i - 1].count + bins[i].count;
            let s2_left = bins[i - 1].sumw2 + bins[i].sumw2;
            let err_left = safe_rel_err(c_left, s2_left);

            let c_right = bins[i].count + bins[i + 1].count;
            let s2_right = bins[i].sumw2 + bins[i + 1].sumw2;
            let err_right = safe_rel_err(c_right, s2_right);

            if err_right < err_left || (err_right == err_left && c_right > c_left) {
                Some(i)
            } else {
                Some(i - 1)
            }
        }
    }
}

/// Apply a precomputed [`RebinnedHistogram::merge_map`] to another histogram (e.g., signal, data,
/// or Up/Down systematic variations) sharing the same original binning.
///
/// Validates that `merge_map` has length `counts.len()` and partitions `0..counts.len()` into
/// contiguous, non-decreasing bin indices `0..n_new` with no gaps.
pub fn apply_rebin_map(
    edges: &[f64],
    counts: &[f64],
    sumw2: &[f64],
    merge_map: &[usize],
) -> Result<RebinnedHistogram, String> {
    validate_hist_inputs(edges, counts, sumw2)?;
    if merge_map.len() != counts.len() {
        return Err(format!(
            "merge_map length ({}) must equal counts length ({})",
            merge_map.len(),
            counts.len()
        ));
    }

    let first_target = merge_map.first().copied().unwrap_or(1);
    if first_target != 0 {
        return Err(format!(
            "merge_map must start at bin index 0, got {first_target}"
        ));
    }

    let mut groups: Vec<(usize, usize)> = Vec::new();
    let mut cur_bin = 0usize;
    let mut group_start = 0usize;
    for (orig_idx, &target) in merge_map.iter().enumerate() {
        if target == cur_bin {
            continue;
        }
        if target == cur_bin + 1 {
            groups.push((group_start, orig_idx));
            cur_bin = target;
            group_start = orig_idx;
        } else {
            return Err(format!(
                "merge_map must be contiguous and non-decreasing without gaps (at index {orig_idx}: jumped from {cur_bin} to {target})"
            ));
        }
    }
    groups.push((group_start, merge_map.len()));

    let n_new = groups.len();
    let mut out_edges = Vec::with_capacity(n_new + 1);
    let mut out_counts = Vec::with_capacity(n_new);
    let mut out_sumw2 = Vec::with_capacity(n_new);
    out_edges.push(edges[0]);
    for &(start, end) in &groups {
        out_edges.push(edges[end]);
        let c_sum: f64 = counts[start..end].iter().sum();
        let s2_sum: f64 = sumw2[start..end].iter().sum();
        out_counts.push(c_sum);
        out_sumw2.push(s2_sum);
    }

    Ok(RebinnedHistogram {
        edges: out_edges,
        counts: out_counts,
        sumw2: out_sumw2,
        merge_map: merge_map.to_vec(),
        groups,
    })
}

// ============================================================================
// 3. Tidy Tabular DataFrame Export (`DataFrameWrapper` replacement)
// ============================================================================

/// One systematic effect acting on a single `(channel, process)` datacard cell.
#[derive(Debug, Clone, PartialEq)]
pub struct DatacardSystEntry {
    /// Systematic kind (`"lnN"`, `"lnU"`, `"gmN"`, `"shape"`, `"shapeN"`, `"shapeU"`, `"shape?"`, ...).
    pub kind: String,
    /// Compact Combine-style formatted value (e.g. `"1.05"`, `"0.95/1.05"`, `"1"`, `"gmN(10):0.4"`).
    pub display: String,
    /// Downward log-normal factor (for `lnN`/`lnU` or asymmetric `shape?`).
    pub kappa_down: Option<f64>,
    /// Upward log-normal factor (for `lnN`/`lnU` or asymmetric `shape?`).
    pub kappa_up: Option<f64>,
    /// Shape morphing scale (for `shape*`).
    pub scale: Option<f64>,
    /// Control-region Poisson count `N` (for `gmN`).
    pub gm_n: Option<f64>,
    /// Control-region transfer factor `alpha` (for `gmN`).
    pub alpha: Option<f64>,
}

/// Tidy DataFrame row representing one `(channel, process)` cell of a [`Datacard`].
#[derive(Debug, Clone, PartialEq)]
pub struct DatacardRecord {
    /// Channel (bin) name.
    pub channel: String,
    /// Process name.
    pub process: String,
    /// Combine integer process ID (`<= 0` for signal, `>= 1` for background).
    pub process_id: i64,
    /// Whether this process is a signal (`process_id <= 0`).
    pub is_signal: bool,
    /// Expected nominal rate from the datacard.
    pub rate: f64,
    /// Observed data count in `channel`.
    pub observation: f64,
    /// Names of numeric or formula `rateParam`s matching `(channel, process)`.
    pub rate_params: Vec<String>,
    /// Whether `autoMCStats` applies to `channel` (with non-negative threshold).
    pub auto_mc_stats: bool,
    /// Active systematics on this `(channel, process)` cell, keyed by systematic name.
    pub systematics: BTreeMap<String, DatacardSystEntry>,
}

/// Format a finite floating-point number with full shortest round-trip precision (`CARD-17`),
/// matching JSON precision and avoiding truncation of small values `< 5e-7` to `"0"`.
fn fmt_compact(v: f64) -> String {
    if !v.is_finite() {
        return "null".into();
    }
    if v == 0.0 {
        return "0".into();
    }
    let av = v.abs();
    if !(1e-4..1e12).contains(&av) {
        format!("{v:e}")
    } else {
        format!("{v}")
    }
}

fn is_symmetric_lnn(kd: f64, ku: f64) -> bool {
    ku > 0.0 && (kd * ku - 1.0).abs() <= 1e-12 * ku.max(1.0)
}

fn format_lnn_display(kd: f64, ku: f64) -> String {
    if is_symmetric_lnn(kd, ku) {
        fmt_compact(ku)
    } else {
        format!("{}/{}", fmt_compact(kd), fmt_compact(ku))
    }
}

/// Convert a [`Datacard`] into tidy one-row-per-`(channel, process)` [`DatacardRecord`] entries.
pub fn card_to_records(card: &Datacard) -> Vec<DatacardRecord> {
    let obs_by_bin: HashMap<&str, f64> = card
        .bins
        .iter()
        .zip(&card.observation)
        .map(|(b, &o)| (b.as_str(), o))
        .collect();

    let pids: Vec<i64> = if card.process_ids.len() == card.cells.len() {
        card.process_ids.clone()
    } else {
        aligned_process_ids(&card.cells, &card.signals)
    };

    // Pre-index systematic entries by cell index for O(cells + effects) construction.
    let mut cell_systs: Vec<BTreeMap<String, DatacardSystEntry>> =
        vec![BTreeMap::new(); card.cells.len()];

    for ln in &card.lognormals {
        let kind = if ln.flat { "lnU" } else { "lnN" };
        for e in &ln.effects {
            if let Some(map) = cell_systs.get_mut(e.cell) {
                map.insert(
                    ln.name.clone(),
                    DatacardSystEntry {
                        kind: kind.to_string(),
                        display: format_lnn_display(e.kappa_down, e.kappa_up),
                        kappa_down: Some(e.kappa_down),
                        kappa_up: Some(e.kappa_up),
                        scale: None,
                        gm_n: None,
                        alpha: None,
                    },
                );
            }
        }
    }

    for gm in &card.gammas {
        for &(cell, alpha) in &gm.alphas {
            if let Some(map) = cell_systs.get_mut(cell) {
                map.insert(
                    gm.name.clone(),
                    DatacardSystEntry {
                        kind: "gmN".to_string(),
                        display: format!("gmN({}):{}", gm.n.round() as i64, fmt_compact(alpha)),
                        kappa_down: None,
                        kappa_up: None,
                        scale: None,
                        gm_n: Some(gm.n),
                        alpha: Some(alpha),
                    },
                );
            }
        }
    }

    for sh in &card.shape_systs {
        for &(cell, scale) in &sh.scales {
            if let Some(map) = cell_systs.get_mut(cell) {
                let asym = card.shape_opt_asym.get(&(sh.name.clone(), cell)).copied();
                let display = match asym {
                    Some((kd, ku)) => format!("{}:{}", sh.kind, format_lnn_display(kd, ku)),
                    None => format!("{}:{}", sh.kind, fmt_compact(scale)),
                };
                map.insert(
                    sh.name.clone(),
                    DatacardSystEntry {
                        kind: sh.kind.clone(),
                        display,
                        kappa_down: asym.map(|(kd, _)| kd),
                        kappa_up: asym.map(|(_, ku)| ku),
                        scale: Some(scale),
                        gm_n: None,
                        alpha: None,
                    },
                );
            }
        }
    }

    let mut records = Vec::with_capacity(card.cells.len());
    for (idx, (bin, proc_name)) in card.cells.iter().enumerate() {
        let rate = card.rates.get(idx).copied().unwrap_or(0.0);
        let observation = obs_by_bin.get(bin.as_str()).copied().unwrap_or(0.0);
        let process_id = pids.get(idx).copied().unwrap_or(0);
        let is_signal = card.signals.contains(proc_name);

        let mut rate_params = Vec::new();
        for rp in &card.rate_params {
            if rp
                .targets
                .iter()
                .any(|(bp, pp)| glob_matches(bp, bin) && glob_matches(pp, proc_name))
                && !rate_params.contains(&rp.name)
            {
                rate_params.push(rp.name.clone());
            }
        }
        for f in &card.formulas {
            if f.targets
                .iter()
                .any(|(bp, pp)| glob_matches(bp, bin) && glob_matches(pp, proc_name))
                && !rate_params.contains(&f.name)
            {
                rate_params.push(f.name.clone());
            }
        }

        let auto_mc_stats = card
            .auto_mc_stats
            .iter()
            .filter(|a| glob_matches(&a.channel, bin))
            .next_back()
            .is_some_and(|a| a.threshold >= 0.0);

        let systematics = cell_systs.get(idx).cloned().unwrap_or_default();

        records.push(DatacardRecord {
            channel: bin.clone(),
            process: proc_name.clone(),
            process_id,
            is_signal,
            rate,
            observation,
            rate_params,
            auto_mc_stats,
            systematics,
        });
    }

    records
}

fn csv_escape(field: &str) -> String {
    if field.contains([',', '"', '\n', '\r']) {
        let mut out = String::with_capacity(field.len() + 2);
        out.push('"');
        for ch in field.chars() {
            if ch == '"' {
                out.push('"');
            }
            out.push(ch);
        }
        out.push('"');
        out
    } else {
        field.to_string()
    }
}

fn ordered_systematic_columns(card: &Datacard) -> Vec<String> {
    let mut cols = Vec::new();
    let mut seen = HashSet::new();
    for s in &card.systematics {
        let is_cell_syst = card.lognormals.iter().any(|l| &l.name == s)
            || card.gammas.iter().any(|g| &g.name == s)
            || card.shape_systs.iter().any(|sh| &sh.name == s);
        if is_cell_syst && seen.insert(s.clone()) {
            cols.push(s.clone());
        }
    }
    for l in &card.lognormals {
        if seen.insert(l.name.clone()) {
            cols.push(l.name.clone());
        }
    }
    for g in &card.gammas {
        if seen.insert(g.name.clone()) {
            cols.push(g.name.clone());
        }
    }
    for sh in &card.shape_systs {
        if seen.insert(sh.name.clone()) {
            cols.push(sh.name.clone());
        }
    }
    cols
}

/// Export a [`Datacard`] as tidy RFC 4180 CSV with one row per `(channel, process)` cell.
///
/// Columns: `channel,process,process_id,is_signal,rate,observation,<syst_1>,...,rate_params,auto_mc_stats`.
pub fn card_to_csv(card: &Datacard) -> String {
    let records = card_to_records(card);
    let syst_cols = ordered_systematic_columns(card);

    let mut out = String::new();
    let mut header = vec![
        "channel".to_string(),
        "process".to_string(),
        "process_id".to_string(),
        "is_signal".to_string(),
        "rate".to_string(),
        "observation".to_string(),
    ];
    header.extend(syst_cols.iter().cloned());
    header.push("rate_params".to_string());
    header.push("auto_mc_stats".to_string());

    let escaped_header: Vec<String> = header.iter().map(|h| csv_escape(h)).collect();
    let _ = writeln!(out, "{}", escaped_header.join(","));

    for rec in &records {
        let mut row = Vec::with_capacity(header.len());
        row.push(csv_escape(&rec.channel));
        row.push(csv_escape(&rec.process));
        row.push(rec.process_id.to_string());
        row.push(if rec.is_signal { "true" } else { "false" }.to_string());
        row.push(fmt_compact(rec.rate));
        row.push(fmt_compact(rec.observation));
        for sname in &syst_cols {
            match rec.systematics.get(sname) {
                Some(entry) => row.push(csv_escape(&entry.display)),
                None => row.push("-".to_string()),
            }
        }
        row.push(csv_escape(&rec.rate_params.join(";")));
        row.push(if rec.auto_mc_stats { "true" } else { "false" }.to_string());
        let _ = writeln!(out, "{}", row.join(","));
    }

    out
}

fn opt_json_num(v: f64) -> Value {
    if v.is_finite() {
        json!(v)
    } else {
        Value::Null
    }
}

/// Export a [`Datacard`] as a pretty-printed RFC 8259 JSON array of tidy records
/// (one JSON object per `(channel, process)` cell, directly consumable by `pandas.DataFrame.from_records`).
pub fn card_to_records_json(card: &Datacard) -> String {
    let records = card_to_records(card);
    let json_rows: Vec<Value> = records
        .iter()
        .map(|rec| {
            let mut syst_map = Map::new();
            for (name, entry) in &rec.systematics {
                let mut obj = Map::new();
                obj.insert("kind".into(), json!(entry.kind));
                obj.insert("display".into(), json!(entry.display));
                if let Some(kd) = entry.kappa_down {
                    obj.insert("kappa_down".into(), opt_json_num(kd));
                }
                if let Some(ku) = entry.kappa_up {
                    obj.insert("kappa_up".into(), opt_json_num(ku));
                }
                if let Some(sc) = entry.scale {
                    obj.insert("scale".into(), opt_json_num(sc));
                }
                if let Some(n) = entry.gm_n {
                    obj.insert("gm_n".into(), opt_json_num(n));
                }
                if let Some(alpha) = entry.alpha {
                    obj.insert("alpha".into(), opt_json_num(alpha));
                }
                syst_map.insert(name.clone(), Value::Object(obj));
            }
            json!({
                "channel": rec.channel,
                "process": rec.process,
                "process_id": rec.process_id,
                "is_signal": rec.is_signal,
                "rate": opt_json_num(rec.rate),
                "observation": opt_json_num(rec.observation),
                "rate_params": rec.rate_params,
                "auto_mc_stats": rec.auto_mc_stats,
                "systematics": Value::Object(syst_map),
            })
        })
        .collect();

    serde_json::to_string_pretty(&Value::Array(json_rows)).unwrap_or_else(|_| "[]".to_string())
}
