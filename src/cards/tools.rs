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

use serde_json::{json, Value};

use super::nuisance_edit::extend_new;
use super::table::{
    fmt_kappas, fmt_num, has, kmax, process_ids, renumber, standard_process_ids, Row,
};
use crate::datacard::{matches, Datacard, Effect};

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

    fn is_forced_out(&self, name: &str) -> bool {
        self.force_drop_systematics.iter().any(|n| n == name)
            && !self.keep_systematics.iter().any(|n| n == name)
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
        let mut out = format!(
            "PruneReport: dropped {} lnN entries, {} systematics, {} cells ({} processes)\n",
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
        for (what, names) in [
            ("systematics", &self.dropped_systematics),
            ("processes", &self.dropped_processes),
        ] {
            if !names.is_empty() {
                let _ = writeln!(out, "  dropped {what}: {}", names.join(", "));
            }
        }
        out
    }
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
    let jmax = |card: &Datacard| card.processes().len().saturating_sub(1);
    let mut out = card.clone();

    let dropped_cells = if opts.drop_zero_rate_backgrounds && opts.min_rate.is_finite() {
        drop_small_backgrounds(&mut out, opts.min_rate)
    } else {
        Vec::new()
    };
    let left: HashSet<&str> = out.processes().into_iter().collect();
    let dropped_processes = card
        .processes()
        .into_iter()
        .filter(|process| !left.contains(process))
        .map(String::from)
        .collect();
    let dropped_entries = drop_small_effects(&mut out, opts);

    let mut dropped_systematics: Vec<String> = Vec::new();
    let is_dropped = |name: &str| opts.drop_empty_systematics || opts.is_forced_out(name);
    drop_empty_rows(&mut out.lognormals, is_dropped, &mut dropped_systematics);
    drop_empty_rows(&mut out.gammas, is_dropped, &mut dropped_systematics);
    drop_empty_rows(&mut out.shape_systs, is_dropped, &mut dropped_systematics);
    forget_systematics(&mut out, &dropped_systematics);

    let report = PruneReport {
        dropped_entries,
        dropped_systematics,
        dropped_cells,
        dropped_processes,
        kmax_before: kmax(card),
        kmax_after: kmax(&out),
        jmax_before: jmax(card),
        jmax_after: jmax(&out),
        n_cells_before: card.cells.len(),
        n_cells_after: out.cells.len(),
    };
    (out, report)
}

/// Drop the background cells with a rate from 0 to `max_rate`, but never the last cell of a channel.
fn drop_small_backgrounds(card: &mut Datacard, max_rate: f64) -> Vec<(String, String)> {
    // The rate of these cells says nothing about their yield: a `gmN 0` cell has rate 0, yet its yield floats with
    // the Gamma-constrained count of the control region (`EXT-34`).
    let gamma_cells = card.gammas.iter().flat_map(|row| &row.alphas);
    let shape_cells = card.shape_systs.iter().flat_map(|row| &row.scales);
    let floating: HashSet<usize> = gamma_cells.chain(shape_cells).map(|(c, _)| *c).collect();

    let mut cells_left: HashMap<&str, usize> = HashMap::new();
    for (bin, _) in &card.cells {
        *cells_left.entry(bin).or_default() += 1;
    }
    let rate = |i: usize| card.rates.get(i).copied().unwrap_or(0.0);
    let mut dropped = Vec::new();
    let mut kept: Vec<usize> = Vec::new();
    let mut new_cells: Vec<Option<usize>> = Vec::with_capacity(card.cells.len());
    for (i, cell) in card.cells.iter().enumerate() {
        let left = cells_left.entry(&cell.0).or_default();
        if (0.0..=max_rate).contains(&rate(i))
            && *left > 1
            && !card.signals.contains(&cell.1)
            && !floating.contains(&i)
            && rate_params_of(card, cell).next().is_none()
        {
            *left -= 1;
            dropped.push(cell.clone());
            new_cells.push(None);
        } else {
            new_cells.push(Some(kept.len()));
            kept.push(i);
        }
    }
    if dropped.is_empty() {
        return dropped;
    }

    let processes_before = card.processes().len();
    card.rates = kept.iter().map(|&i| rate(i)).collect();
    let old_ids = kept
        .iter()
        .filter_map(|&i| card.process_ids.get(i).copied());
    card.process_ids = old_ids.collect();
    card.cells = kept.iter().map(|&i| card.cells[i].clone()).collect();
    if card.processes().len() < processes_before || card.process_ids.len() != card.cells.len() {
        card.process_ids = standard_process_ids(&card.cells, &card.signals);
    }

    let new_cell = |cell: usize| new_cells.get(cell).copied().flatten();
    for row in &mut card.lognormals {
        row.effects = renumber(&row.effects, new_cell);
    }
    for row in &mut card.gammas {
        row.alphas = renumber(&row.alphas, new_cell);
    }
    for row in &mut card.shape_systs {
        row.scales = renumber(&row.scales, new_cell);
    }
    card.shape_opt_asym = std::mem::take(&mut card.shape_opt_asym)
        .into_iter()
        .filter_map(|((name, cell), kappas)| Some(((name, new_cell(cell)?), kappas)))
        .collect();
    let is_kept =
        |bin: &String, process: &String| !dropped.iter().any(|(b, p)| b == bin && p == process);
    card.shape_rename_map.retain(|(_, b, p), _| is_kept(b, p));
    card.flipped_shapes.retain(|(_, b, p)| is_kept(b, p));
    dropped
}

/// Names of the `rateParam`s, numeric and formula, that act on a cell.
fn rate_params_of<'a>(
    card: &'a Datacard,
    (bin, process): &'a (String, String),
) -> impl Iterator<Item = &'a String> {
    let numeric = card.rate_params.iter().map(|rp| (&rp.name, &rp.targets));
    let formulas = card.formulas.iter().map(|f| (&f.name, &f.targets));
    numeric
        .chain(formulas)
        .filter(move |(_, targets)| {
            let mut targets = targets.iter();
            targets.any(|(b, p)| matches(b, bin) && matches(p, process))
        })
        .map(|(name, _)| name)
}

/// Remove the `lnN` effects below the threshold and every entry of the systematics to drop.
fn drop_small_effects(card: &mut Datacard, opts: &PruneOptions) -> Vec<PrunedEntry> {
    let mut dropped = Vec::new();
    for row in &mut card.lognormals {
        let is_forced = opts.is_forced_out(&row.name);
        let has_threshold = opts.min_lnn_effect.is_finite()
            && (!row.flat || opts.prune_flat_lnu)
            && !opts.keep_systematics.contains(&row.name);
        let size = |e: &Effect| (e.kappa_up - 1.0).abs().max((e.kappa_down - 1.0).abs());
        for e in row.effects.extract_if(.., |e| {
            is_forced || (has_threshold && size(e) < opts.min_lnn_effect)
        }) {
            let (bin, process) = card.cells.get(e.cell).cloned().unwrap_or_default();
            dropped.push(PrunedEntry {
                systematic: row.name.clone(),
                bin,
                process,
                kappa_down: e.kappa_down,
                kappa_up: e.kappa_up,
                max_deviation: size(&e),
            });
        }
    }
    for row in &mut card.gammas {
        if opts.is_forced_out(&row.name) {
            row.alphas.clear();
        }
    }
    for row in &mut card.shape_systs {
        if opts.is_forced_out(&row.name) {
            row.scales.clear();
        }
    }
    dropped
}

/// Remove the rows without entries that `is_dropped` by name, and add their names to `dropped`.
fn drop_empty_rows<R: Row>(
    rows: &mut Vec<R>,
    is_dropped: impl Fn(&str) -> bool,
    dropped: &mut Vec<String>,
) {
    for row in rows.extract_if(.., |row| row.entries().is_empty() && is_dropped(row.name())) {
        extend_new(dropped, [row.name().to_string()]);
    }
}

/// Remove dropped systematics from every list of names, unless another line still defines them.
fn forget_systematics(card: &mut Datacard, dropped: &[String]) {
    let is_active = |name: &str| {
        has(&card.lognormals, name)
            || has(&card.gammas, name)
            || has(&card.shape_systs, name)
            || card.params.iter().any(|p| p.name == name)
    };
    let gone: HashSet<&String> = dropped.iter().filter(|name| !is_active(name)).collect();
    if gone.is_empty() {
        return;
    }
    let mut names = card.systematics.iter();
    card.first_kinds
        .retain(|_| names.next().is_none_or(|name| !gone.contains(name)));
    card.systematics.retain(|name| !gone.contains(name));
    for (_, members) in &mut card.groups {
        members.retain(|m| !gone.contains(m));
    }
    card.groups.retain(|(_, members)| !members.is_empty());
    card.nofloat.retain(|n| !gone.contains(n));
    card.frozen_nuisances.retain(|n| !gone.contains(n));
    card.shape_opt_asym
        .retain(|(name, _), _| !gone.contains(name));
    card.shape_rename_map
        .retain(|(name, ..), _| !gone.contains(name));
    card.flipped_shapes
        .retain(|(name, ..)| !gone.contains(name));

    let is_parameter = |name: &String| {
        card.rate_params.iter().any(|r| r.name == *name)
            || card.formulas.iter().any(|f| f.name == *name)
            || card.ext_args.iter().any(|(n, ..)| n == name)
    };
    card.constants
        .retain(|name| !gone.contains(name) || is_parameter(name));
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

/// A run of original bins, `start` to `end` (excluded), merged into one.
#[derive(Debug, Clone, Copy)]
struct MergedBin {
    count: f64,
    sumw2: f64,
    start: usize,
    end: usize,
}

impl MergedBin {
    fn with(&self, next: &MergedBin) -> MergedBin {
        MergedBin {
            count: self.count + next.count,
            sumw2: self.sumw2 + next.sumw2,
            start: self.start,
            end: next.end,
        }
    }

    fn rel_err(&self) -> f64 {
        safe_rel_err(self.count, self.sumw2)
    }
}

fn rebinned(edges: &[f64], bins: &[MergedBin]) -> RebinnedHistogram {
    let mut new_edges = vec![edges[0]];
    new_edges.extend(bins.iter().map(|b| edges[b.end]));
    let numbered = bins.iter().enumerate();
    RebinnedHistogram {
        edges: new_edges,
        counts: bins.iter().map(|b| b.count).collect(),
        sumw2: bins.iter().map(|b| b.sumw2).collect(),
        merge_map: numbered
            .flat_map(|(i, b)| std::iter::repeat_n(i, b.end - b.start))
            .collect(),
        groups: bins.iter().map(|b| (b.start, b.end)).collect(),
    }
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

    let mut bins: Vec<MergedBin> = (0..counts.len())
        .map(|i| MergedBin {
            count: counts[i],
            sumw2: sumw2[i],
            start: i,
            end: i + 1,
        })
        .collect();
    while bins.len() > opts.min_bins {
        let Some(left) = pick_merge_left_index(&bins, opts) else {
            break;
        };
        let right = bins.remove(left + 1);
        bins[left] = bins[left].with(&right);
    }
    Ok(rebinned(edges, &bins))
}

/// Choose `left_idx` such that `bins[left_idx]` and `bins[left_idx + 1]` should be merged next,
/// or `None` if all bins already pass `opts` (or `bins.len() < 2`).
fn pick_merge_left_index(bins: &[MergedBin], opts: &AutoRebinOptions) -> Option<usize> {
    let last_left = bins.len().checked_sub(2)?;
    let mut failing = (0..bins.len()).filter(|&i| !bin_passes(bins[i].count, bins[i].sumw2, opts));
    match opts.direction {
        MergeDirection::HighToLow => failing.next_back().map(|i| i.saturating_sub(1)),
        MergeDirection::LowToHigh => failing.next().map(|i| i.min(last_left)),
        MergeDirection::LowestContentFirst => {
            // The lowest content first; of equal ones the largest error, then the last bin.
            let i = failing.min_by(|&a, &b| {
                let by_content = bins[a].count.total_cmp(&bins[b].count);
                let by_error = bins[b].rel_err().total_cmp(&bins[a].rel_err());
                by_content.then(by_error).then(b.cmp(&a))
            })?;
            if i == 0 || i > last_left {
                return Some(i.min(last_left));
            }
            let with_left = bins[i - 1].with(&bins[i]);
            let with_right = bins[i].with(&bins[i + 1]);
            let (left_err, right_err) = (with_left.rel_err(), with_right.rel_err());
            let right_is_better = right_err < left_err
                || (right_err == left_err && with_right.count > with_left.count);
            Some(if right_is_better { i } else { i - 1 })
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

    if merge_map[0] != 0 {
        return Err(format!(
            "merge_map must start at bin index 0, got {}",
            merge_map[0]
        ));
    }

    let mut starts = vec![0];
    for i in 1..merge_map.len() {
        let (before, target) = (merge_map[i - 1], merge_map[i]);
        if target == before + 1 {
            starts.push(i);
        } else if target != before {
            return Err(format!(
                "merge_map must be contiguous and non-decreasing without gaps (at index {i}: jumped from {before} to {target})"
            ));
        }
    }
    let ends = starts.iter().skip(1).copied().chain([merge_map.len()]);
    let bins: Vec<MergedBin> = starts
        .iter()
        .zip(ends)
        .map(|(&start, end)| MergedBin {
            count: counts[start..end].iter().sum(),
            sumw2: sumw2[start..end].iter().sum(),
            start,
            end,
        })
        .collect();
    Ok(rebinned(edges, &bins))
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

/// A number with full shortest round-trip precision (`CARD-17`), or `null` as JSON writes one that is not finite.
fn fmt_compact(x: f64) -> String {
    if x.is_finite() {
        fmt_num(x)
    } else {
        "null".into()
    }
}

/// Convert a [`Datacard`] into tidy one-row-per-`(channel, process)` [`DatacardRecord`] entries.
pub fn card_to_records(card: &Datacard) -> Vec<DatacardRecord> {
    let observations: HashMap<&String, f64> = card
        .bins
        .iter()
        .zip(card.observation.iter().copied())
        .collect();
    let mut records: Vec<DatacardRecord> = card
        .cells
        .iter()
        .zip(process_ids(card))
        .enumerate()
        .map(|(i, (cell, process_id))| {
            let (channel, process) = cell;
            let mut rate_params = Vec::new();
            extend_new(&mut rate_params, rate_params_of(card, cell).cloned());
            // The last matching line counts, and a negative threshold turns `autoMCStats` off.
            let mut auto_mc_stats = card.auto_mc_stats.iter().rev();
            let auto_mc_stats = auto_mc_stats.find(|a| matches(&a.channel, channel));
            DatacardRecord {
                channel: channel.clone(),
                process: process.clone(),
                process_id,
                is_signal: card.signals.contains(process),
                rate: card.rates.get(i).copied().unwrap_or(0.0),
                observation: observations.get(channel).copied().unwrap_or(0.0),
                rate_params,
                auto_mc_stats: auto_mc_stats.is_some_and(|a| a.threshold >= 0.0),
                systematics: BTreeMap::new(),
            }
        })
        .collect();

    let mut add = |cell: usize, name: &str, entry: DatacardSystEntry| {
        if let Some(record) = records.get_mut(cell) {
            record.systematics.insert(name.to_string(), entry);
        }
    };
    let entry = |kind: &str, display: String| DatacardSystEntry {
        kind: kind.to_string(),
        display,
        kappa_down: None,
        kappa_up: None,
        scale: None,
        gm_n: None,
        alpha: None,
    };
    for row in &card.lognormals {
        let kind = if row.flat { "lnU" } else { "lnN" };
        for e in &row.effects {
            let lognormal = DatacardSystEntry {
                kappa_down: Some(e.kappa_down),
                kappa_up: Some(e.kappa_up),
                ..entry(kind, fmt_kappas(e.kappa_down, e.kappa_up))
            };
            add(e.cell, &row.name, lognormal);
        }
    }
    for row in &card.gammas {
        for &(cell, alpha) in &row.alphas {
            let display = format!("gmN({}):{}", row.n.round() as i64, fmt_compact(alpha));
            let gamma = DatacardSystEntry {
                gm_n: Some(row.n),
                alpha: Some(alpha),
                ..entry("gmN", display)
            };
            add(cell, &row.name, gamma);
        }
    }
    for row in &card.shape_systs {
        for &(cell, scale) in &row.scales {
            let kappas = card.shape_opt_asym.get(&(row.name.clone(), cell));
            let value = match kappas {
                Some(&(down, up)) => fmt_kappas(down, up),
                None => fmt_compact(scale),
            };
            let shape = DatacardSystEntry {
                kappa_down: kappas.map(|(down, _)| *down),
                kappa_up: kappas.map(|(_, up)| *up),
                scale: Some(scale),
                ..entry(&row.kind, format!("{}:{value}", row.kind))
            };
            add(cell, &row.name, shape);
        }
    }
    records
}

fn csv_escape(field: &str) -> String {
    if field.contains([',', '"', '\n', '\r']) {
        format!("\"{}\"", field.replace('"', "\"\""))
    } else {
        field.to_string()
    }
}

/// The names of all rows of the systematics table, in the order of `card.systematics`.
fn systematic_columns(card: &Datacard) -> Vec<&String> {
    let lognormals = card.lognormals.iter().map(|row| &row.name);
    let gammas = card.gammas.iter().map(|row| &row.name);
    let shapes = card.shape_systs.iter().map(|row| &row.name);
    let mut seen = HashSet::new();
    let mut names: Vec<&String> = lognormals.chain(gammas).chain(shapes).collect();
    names.retain(|name| seen.insert(*name));
    let mut places: HashMap<&String, usize> = HashMap::new();
    for (i, name) in card.systematics.iter().enumerate() {
        places.entry(name).or_insert(i);
    }
    names.sort_by_key(|name| places.get(name).copied().unwrap_or(usize::MAX));
    names
}

/// Export a [`Datacard`] as tidy RFC 4180 CSV with one row per `(channel, process)` cell.
///
/// Columns: `channel,process,process_id,is_signal,rate,observation,<syst_1>,...,rate_params,auto_mc_stats`.
pub fn card_to_csv(card: &Datacard) -> String {
    let systematics = systematic_columns(card);
    let mut header = vec!["channel,process,process_id,is_signal,rate,observation".to_string()];
    header.extend(systematics.iter().map(|name| csv_escape(name)));
    header.push("rate_params,auto_mc_stats\n".to_string());
    let mut out = header.join(",");
    for record in card_to_records(card) {
        let mut row = vec![
            csv_escape(&record.channel),
            csv_escape(&record.process),
            record.process_id.to_string(),
            record.is_signal.to_string(),
            fmt_compact(record.rate),
            fmt_compact(record.observation),
        ];
        row.extend(systematics.iter().map(|name| {
            let entry = record.systematics.get(*name);
            entry.map_or("-".to_string(), |entry| csv_escape(&entry.display))
        }));
        row.push(csv_escape(&record.rate_params.join(";")));
        row.push(record.auto_mc_stats.to_string());
        out += &row.join(",");
        out.push('\n');
    }
    out
}

/// Export a [`Datacard`] as a pretty-printed RFC 8259 JSON array of tidy records
/// (one JSON object per `(channel, process)` cell, directly consumable by `pandas.DataFrame.from_records`).
pub fn card_to_records_json(card: &Datacard) -> String {
    let entry_json = |entry: &DatacardSystEntry| {
        let mut object = json!({"kind": entry.kind, "display": entry.display});
        for (key, value) in [
            ("kappa_down", entry.kappa_down),
            ("kappa_up", entry.kappa_up),
            ("scale", entry.scale),
            ("gm_n", entry.gm_n),
            ("alpha", entry.alpha),
        ] {
            if let Some(value) = value {
                object[key] = json!(value);
            }
        }
        object
    };
    let rows: Vec<Value> = card_to_records(card)
        .iter()
        .map(|record| {
            let systematics = record.systematics.iter();
            let systematics: serde_json::Map<String, Value> = systematics
                .map(|(name, entry)| (name.clone(), entry_json(entry)))
                .collect();
            json!({
                "channel": record.channel,
                "process": record.process,
                "process_id": record.process_id,
                "is_signal": record.is_signal,
                "rate": record.rate,
                "observation": record.observation,
                "rate_params": record.rate_params,
                "auto_mc_stats": record.auto_mc_stats,
                "systematics": systematics,
            })
        })
        .collect();
    serde_json::to_string_pretty(&rows).unwrap_or_else(|_| "[]".to_string())
}
