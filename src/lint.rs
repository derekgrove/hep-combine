//! Checks on a model that predict fit trouble before any fit runs. Each finding is a readable sentence.
//!
//! What each check catches, and why it matters (all seen on a real analysis card):
//! - large kappa: an lnN factor beyond `max_kappa` (either side). Usually a ratio of two tiny yields, e.g. a
//!   JES variation where one event migrates into a cell whose nominal yield nearly cancels. It lets the fit
//!   scale a near-empty cell up by a large factor.
//! - same-sided kappa: kappa_down and kappa_up on the same side of 1. The yield then rises (or falls) for both
//!   signs of the nuisance, which makes the likelihood non-convex in it; with several such entries the
//!   likelihood has several minima and a single fit can stop in the wrong one.
//! - MC error above yield: a cell whose MC statistical error exceeds its yield (cancelling positive and negative
//!   weights, or a handful of events). With autoMCStats its error scales with its normalisation, so a large
//!   kappa on it lets the fit buy MC uncertainty.
//! - empty bin with MC-stat freedom: a bin observing 0 events whose MC error could pin its expectation at 0, a
//!   kink where Hessian-based errors are meaningless.

use crate::model::Model;
use crate::pyfmt::g;

/// Counts by name, most common first, ties in the order the names were first counted (Python's
/// `Counter.most_common`).
pub(crate) fn most_common<'a>(names: impl Iterator<Item = &'a String>) -> Vec<(&'a String, usize)> {
    let mut counts: Vec<(&String, usize)> = Vec::new();
    for name in names {
        match counts.iter_mut().find(|(n, _)| *n == name) {
            Some(entry) => entry.1 += 1,
            None => counts.push((name, 1)),
        }
    }
    counts.sort_by_key(|&(_, count)| std::cmp::Reverse(count)); // stable: ties keep their order
    counts
}

/// One lnN entry, as lint looks at it.
struct Entry {
    cell: usize,
    nuisance: usize,
    /// log kappa_up.
    log_hi: f64,
    /// -log kappa_down.
    log_lo: f64,
    /// The larger of |log kappa_up| and |log kappa_down|.
    size: f64,
}

/// The findings for `model`: lnN factors beyond `max_kappa`, same-sided factors, cells with MC error above their
/// yield, and empty bins whose MC-stat parameter can pin them at zero. Lists show the `show` most common names.
pub fn lint(model: &Model, max_kappa: f64, show: usize) -> Vec<String> {
    lint_coded(model, max_kappa, show)
        .into_iter()
        .map(|(_, text)| text)
        .collect()
}

/// `lint`'s findings, each with the code of its check: `lintLargeKappa`, `lintSameSidedKappa`,
/// `lintMcErrorAboveYield` or `lintEmptyBinMcStat` (the rule codes of `validate`).
pub fn lint_coded(model: &Model, max_kappa: f64, show: usize) -> Vec<(&'static str, String)> {
    let mut findings = Vec::new();
    let top = |names: &mut dyn Iterator<Item = &String>| {
        let counts = most_common(names).into_iter().take(show);
        let counts: Vec<String> = counts.map(|(n, c)| format!("{n} {c}")).collect();
        counts.join(", ")
    };
    let nuisance = |e: &&Entry| &model.lnn_names[e.nuisance];
    let limit = max_kappa.ln();
    let mut entries = Vec::new();
    for (nuisance, column) in model.lnn.iter().enumerate() {
        for (i, &cell) in column.cells.iter().enumerate() {
            let (log_hi, log_lo) = (column.log_hi[i], column.log_lo[i]);
            entries.push(Entry {
                cell: cell as usize,
                nuisance,
                log_hi,
                log_lo,
                size: log_hi.abs().max(log_lo.abs()),
            });
        }
    }

    let big: Vec<&Entry> = entries.iter().filter(|e| e.size > limit).collect();
    if !big.is_empty() {
        // the largest, ties going to the first by (cell, nuisance): the one NumPy's argmax finds in the
        // (cells x nuisances) matrix
        let largest = big.iter().fold(big[0], |best, e| {
            if e.size > best.size
                || (e.size == best.size && (e.cell, e.nuisance) < (best.cell, best.nuisance))
            {
                e
            } else {
                best
            }
        });
        let (b, p) = &model.cells[largest.cell];
        findings.push(("lintLargeKappa", format!(
            "{} lnN entries beyond x{}: {}. Largest: {} on ('{b}', '{p}'), kappa down/up {}/{}, cell yield {}",
            big.len(),
            g(max_kappa, 6),
            top(&mut big.iter().copied().map(|e| nuisance(&e))),
            nuisance(&largest),
            g((-largest.log_lo).exp(), 3),
            g(largest.log_hi.exp(), 3),
            g(model.rate[largest.cell], 3),
        )));
    }

    // kappa_down and kappa_up on the same side of 1: log kappa_up and -log kappa_down of opposite signs
    let same: Vec<&Entry> = entries
        .iter()
        .filter(|e| e.log_hi != 0.0 && e.log_lo != 0.0 && e.log_hi.signum() == -e.log_lo.signum())
        .collect();
    if !same.is_empty() {
        findings.push(("lintSameSidedKappa", format!(
            "{} same-sided lnN entries (both kappas on one side of 1), which make the likelihood non-convex: {}",
            same.len(),
            top(&mut same.iter().copied().map(|e| nuisance(&e))),
        )));
    }

    if model.bb.iter().any(|&b| b) || model.rel_err.iter().any(|&r| r != 0.0) {
        let over: Vec<usize> = (0..model.cells.len())
            .filter(|&i| model.rel_err[i] > 1.0)
            .collect();
        if !over.is_empty() {
            findings.push((
                "lintMcErrorAboveYield",
                format!(
                    "{} cells with MC error above their yield: {}",
                    over.len(),
                    top(&mut over.iter().map(|&i| &model.cells[i].1)),
                ),
            ));
        }
        let nu = model.cell_yields(&model.initial);
        // yield reachable at |theta| = 1 on every lnN: exp(sum of the largest |log kappa| on the cell)
        let mut grow_log = vec![0.0; model.cells.len()];
        for e in &entries {
            grow_log[e.cell] += e.size;
        }
        for j in 0..model.bins.len() {
            if !(model.bb[j] && model.n_obs[j] == 0.0) {
                continue;
            }
            let cells: Vec<usize> = (0..model.cells.len())
                .filter(|&i| model.cell_bin[i] == j)
                .collect();
            let t_max = cells
                .iter()
                .map(|&i| (model.rel_err[i] * nu[i] * grow_log[i].exp()).powi(2))
                .sum::<f64>()
                .sqrt();
            let yield_ = cells.iter().map(|&i| nu[i]).sum::<f64>();
            findings.push(("lintEmptyBinMcStat", format!(
                "bin {} observes 0; its MC error can reach {} against a pre-fit yield of {}: the fit may pin its expectation at 0",
                model.bins[j],
                g(t_max, 3),
                g(yield_, 3),
            )));
        }
    }
    findings
}
