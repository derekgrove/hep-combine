//! What `lnN`, `gmN` and `shape*` lines have in common: each is a row of the systematics table, a name with one
//! entry per cell it acts on.

use std::collections::HashSet;

use crate::datacard::{Datacard, Effect, Gamma, LogNormal, ShapeSyst};

/// One entry of a row, which belongs to a cell of the card.
pub(super) trait Entry: Copy {
    fn cell(&self) -> usize;
    fn with_cell(self, cell: usize) -> Self;
}

impl Entry for Effect {
    fn cell(&self) -> usize {
        self.cell
    }
    fn with_cell(self, cell: usize) -> Self {
        Effect { cell, ..self }
    }
}

impl Entry for (usize, f64) {
    fn cell(&self) -> usize {
        self.0
    }
    fn with_cell(self, cell: usize) -> Self {
        (cell, self.1)
    }
}

/// A row of the systematics table.
pub(super) trait Row {
    type Entry: Entry;
    fn name(&self) -> &str;
    fn entries(&self) -> &[Self::Entry];
    fn entries_mut(&mut self) -> &mut Vec<Self::Entry>;
}

impl Row for LogNormal {
    type Entry = Effect;
    fn name(&self) -> &str {
        &self.name
    }
    fn entries(&self) -> &[Effect] {
        &self.effects
    }
    fn entries_mut(&mut self) -> &mut Vec<Effect> {
        &mut self.effects
    }
}

impl Row for Gamma {
    type Entry = (usize, f64);
    fn name(&self) -> &str {
        &self.name
    }
    fn entries(&self) -> &[(usize, f64)] {
        &self.alphas
    }
    fn entries_mut(&mut self) -> &mut Vec<(usize, f64)> {
        &mut self.alphas
    }
}

impl Row for ShapeSyst {
    type Entry = (usize, f64);
    fn name(&self) -> &str {
        &self.name
    }
    fn entries(&self) -> &[(usize, f64)] {
        &self.scales
    }
    fn entries_mut(&mut self) -> &mut Vec<(usize, f64)> {
        &mut self.scales
    }
}

pub(super) fn find<'a, R: Row>(rows: &'a [R], name: &str) -> Option<&'a R> {
    rows.iter().find(|row| row.name() == name)
}

pub(super) fn position<R: Row>(rows: &[R], name: &str) -> Option<usize> {
    rows.iter().position(|row| row.name() == name)
}

pub(super) fn has<R: Row>(rows: &[R], name: &str) -> bool {
    position(rows, name).is_some()
}

/// Put `new` entries into a row's `entries`, replacing those of the same cell, in cell order.
pub(super) fn put<E: Entry>(entries: &mut Vec<E>, new: impl IntoIterator<Item = E>) {
    for entry in new {
        match entries.iter_mut().find(|old| old.cell() == entry.cell()) {
            Some(old) => *old = entry,
            None => entries.push(entry),
        }
    }
    entries.sort_by_key(Entry::cell);
}

/// The entries whose cells survive a renumbering, with their new cells.
pub(super) fn renumber<E: Entry>(
    entries: &[E],
    new_cell: impl Fn(usize) -> Option<usize>,
) -> Vec<E> {
    entries
        .iter()
        .filter_map(|entry| Some(entry.with_cell(new_cell(entry.cell())?)))
        .collect()
}

/// The number of nuisance parameters that `kmax` counts.
pub(super) fn kmax(card: &Datacard) -> usize {
    card.lognormals.len()
        + card.gammas.len()
        + card.shape_systs.len()
        + card.params.len()
        + card.constrs.len()
}

/// The card's process ids, or Combine's standard ones when the card does not have one per cell.
pub(super) fn process_ids(card: &Datacard) -> Vec<i64> {
    if card.process_ids.len() == card.cells.len() {
        card.process_ids.clone()
    } else {
        standard_process_ids(&card.cells, &card.signals)
    }
}

/// Combine's standard process ids: signals end at 0, backgrounds start at 1, both in order of appearance.
pub(super) fn standard_process_ids(
    cells: &[(String, String)],
    signals: &HashSet<String>,
) -> Vec<i64> {
    let mut signal_names: Vec<&String> = Vec::new();
    let mut background_names: Vec<&String> = Vec::new();
    let places: Vec<(bool, usize)> = cells
        .iter()
        .map(|(_, process)| {
            let is_signal = signals.contains(process);
            let names = if is_signal {
                &mut signal_names
            } else {
                &mut background_names
            };
            let place = names.iter().position(|name| *name == process);
            let place = place.unwrap_or_else(|| {
                names.push(process);
                names.len() - 1
            });
            (is_signal, place)
        })
        .collect();
    places
        .into_iter()
        .map(|(is_signal, place)| {
            let first = if is_signal {
                1 - signal_names.len() as i64
            } else {
                1
            };
            first + place as i64
        })
        .collect()
}

/// Whether two `lnN` factors are one number `k`, stored as `1/k` and `k`.
pub(super) fn is_symmetric(kappa_down: f64, kappa_up: f64) -> bool {
    (kappa_down * kappa_up - 1.0).abs() <= 1e-12 * kappa_up.max(1.0)
}

/// The shortest text that reads back as `x`, in exponent form when very small or very large.
pub(super) fn fmt_num(x: f64) -> String {
    if x == 0.0 {
        "0".into()
    } else if (1e-4..1e12).contains(&x.abs()) {
        format!("{x}")
    } else {
        format!("{x:e}")
    }
}

/// An `lnN` entry as a card writes it: one number if the factors are symmetric, `down/up` if not.
pub(super) fn fmt_kappas(kappa_down: f64, kappa_up: f64) -> String {
    if is_symmetric(kappa_down, kappa_up) {
        fmt_num(kappa_up)
    } else {
        format!("{}/{}", fmt_num(kappa_down), fmt_num(kappa_up))
    }
}
