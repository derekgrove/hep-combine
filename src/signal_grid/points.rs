//! What a signal point says about the signal cells of a model, and the model with it.

use std::collections::HashMap;

use super::{refused, signal_cell_indices, SignalPointSpec, SignalRates};
use crate::error::EngineResult;
use crate::model::{LnNColumn, Model, ModelStructure, Template, TemplateMode};

/// The kappas `(down, up)` of an lnN nuisance per signal cell, `None` where the model's own ones stay.
type SignalKappas<'s> = &'s [Option<(f64, f64)>];

/// A signal point checked against a model. Every list has one element per signal cell, in the order of
/// [`signal_cell_indices`].
pub(super) struct SignalYields<'s> {
    /// The expected yields at r = 1.
    pub rates: Vec<f64>,
    /// Their relative MC errors, if the point has any of its own.
    errors: Option<&'s [f64]>,
    /// The kappas of some lnN nuisances, by their position.
    kappas: Vec<(usize, SignalKappas<'s>)>,
}

impl<'s> SignalYields<'s> {
    pub fn new(
        model: &Model,
        signal_cells: &[usize],
        spec: &'s SignalPointSpec,
    ) -> EngineResult<Self> {
        let refuse = |what: String| refused(format!("point '{}': {what}", spec.label));
        if signal_cells.is_empty() {
            return Err(refused("base model has no signal cells"));
        }
        let check_length = |what: &str, length: usize| {
            if length == signal_cells.len() {
                return Ok(());
            }
            Err(refuse(format!(
                "{what} length ({length}) does not match base model signal cell count ({})",
                signal_cells.len()
            )))
        };
        let check_all = |what: &str, values: &[f64]| {
            check_length(what, values.len())?;
            match values.iter().position(|v| !v.is_finite() || *v < 0.0) {
                Some(i) => Err(refuse(format!(
                    "{what}[{i}] must be finite and >= 0, got {}",
                    values[i]
                ))),
                None => Ok(()),
            }
        };

        if let Some((key, value)) = spec.metadata.iter().find(|(_, v)| !v.is_finite()) {
            return Err(refuse(format!(
                "metadata '{key}' must be finite, got {value}"
            )));
        }
        let rates = match &spec.signal_rates {
            SignalRates::ByCell(rates) => {
                check_all("signal_rates", rates)?;
                rates.clone()
            }
            SignalRates::ByKey(by_key) => {
                let mut in_bin: HashMap<&str, Vec<usize>> = HashMap::new();
                for (position, &cell) in signal_cells.iter().enumerate() {
                    let bin = model.cells[cell].0.as_str();
                    in_bin.entry(bin).or_default().push(position);
                }
                let mut rates = vec![None; signal_cells.len()];
                for (key, &rate) in by_key {
                    if !rate.is_finite() || rate < 0.0 {
                        return Err(refuse(format!(
                            "signal rate for '{key}' must be finite and >= 0, got {rate}"
                        )));
                    }
                    let (bin, process) = match key.split_once('/') {
                        Some((bin, process)) => (bin, Some(process)),
                        None => (key.as_str(), None),
                    };
                    let mut matching = in_bin.get(bin).cloned().unwrap_or_default();
                    if let Some(process) = process {
                        matching.retain(|&at| model.cells[signal_cells[at]].1 == process);
                    }
                    let position = match matching[..] {
                        [position] => position,
                        [] => {
                            return Err(refuse(format!(
                                "unknown signal cell '{key}' (no signal process of that name)"
                            )))
                        }
                        _ => {
                            return Err(refuse(format!(
                                "ambiguous bin key '{key}' has {} signal processes; qualify as 'bin/process'",
                                matching.len()
                            )))
                        }
                    };
                    if rates[position].replace(rate).is_some() {
                        let (bin, process) = &model.cells[signal_cells[position]];
                        return Err(refuse(format!(
                            "duplicate signal rate specified for '{bin}/{process}'"
                        )));
                    }
                }
                rates.into_iter().map(|r| r.unwrap_or(0.0)).collect()
            }
        };
        if let Some(errors) = &spec.signal_rel_errs {
            check_all("signal_rel_errs", errors)?;
        }

        let mut kappas = Vec::with_capacity(spec.signal_lnn_overrides.len());
        for (name, overrides) in &spec.signal_lnn_overrides {
            let Some(column) = model.lnn_names.iter().position(|n| n == name) else {
                return Err(refuse(format!(
                    "signal_lnn_overrides references unknown lnN systematic '{name}'"
                )));
            };
            check_length(&format!("signal_lnn_overrides['{name}']"), overrides.len())?;
            let is_kappa = |k: f64| k.is_finite() && k > 0.0;
            for (i, pair) in overrides.iter().enumerate() {
                if let Some((down, up)) =
                    pair.filter(|&(down, up)| !is_kappa(down) || !is_kappa(up))
                {
                    return Err(refuse(format!(
                        "signal_lnn_overrides['{name}'][{i}] must have finite positive (kappa_down, kappa_up), got ({down}, {up})"
                    )));
                }
            }
            kappas.push((column, overrides.as_slice()));
        }
        Ok(Self {
            rates,
            errors: spec.signal_rel_errs.as_deref(),
            kappas,
        })
    }

    /// `base` with these signal yields; its background stays as it is.
    pub fn applied_to(&self, base: &Model, signal_cells: &[usize]) -> Model {
        let mut model = base.clone();
        let structure = model.structure_mut();
        let mut position = vec![None; structure.cells.len()];
        for (at, &cell) in signal_cells.iter().enumerate() {
            position[cell] = Some(at);
        }

        let mut templates = std::mem::take(&mut structure.templates);
        for template in &mut templates {
            // (a template is one process in one channel: all of its cells are signal or none is)
            let bins: Option<Vec<usize>> = template.cells.iter().map(|&c| position[c]).collect();
            if let Some(bins) = bins {
                self.fill(template, &bins, structure);
                for &cell in &template.cells {
                    position[cell] = None;
                }
            }
        }
        structure.templates = templates;
        for (cell, at) in position.iter().enumerate() {
            let Some(at) = *at else { continue };
            structure.rate[cell] = self.rates[at];
            if let Some(errors) = self.errors {
                structure.rel_err[cell] = errors[at];
            }
        }

        for &(column, overrides) in &self.kappas {
            for (&cell, kappas) in signal_cells.iter().zip(overrides) {
                if let Some(kappas) = *kappas {
                    set_kappas(&mut structure.lnn[column], cell as u32, kappas);
                }
            }
        }
        model.rebuild_lnn_groups();
        model
    }

    /// Give `template` the yields `self.rates[bins]`, with its relative morphs, and where the point has no MC errors
    /// also with the relative ones that it had.
    fn fill(&self, template: &mut Template, bins: &[usize], structure: &mut ModelStructure) {
        let yields: Vec<f64> = bins.iter().map(|&at| self.rates[at]).collect();
        let integral: f64 = yields.iter().sum();
        if integral <= 0.0 {
            for (b, &cell) in template.cells.iter().enumerate() {
                structure.rate[cell] = 0.0;
                if self.errors.is_some() {
                    structure.rel_err[cell] = 0.0;
                    if let Some(error) = template.err.get_mut(b) {
                        *error = 0.0;
                    }
                }
            }
            return;
        }
        let old_integral = std::mem::replace(&mut template.integral, integral);
        // What the heights of the template are fractions of.
        let whole = |integral: f64| match template.mode {
            TemplateMode::Density => integral,
            TemplateMode::Events | TemplateMode::Unnormalized => 1.0,
        };
        let (old_whole, whole) = (whole(old_integral), whole(integral));
        for (b, &cell) in template.cells.iter().enumerate() {
            let old_height = template.h0[b];
            let old_yield = old_height * old_whole;
            let height = yields[b] / whole;
            structure.rate[cell] = integral;
            template.h0[b] = height;

            // relative errors are relative to the integral of the template
            let relative = match self.errors {
                Some(errors) => errors[bins[b]],
                None if old_yield > 0.0 && old_integral > 0.0 => {
                    structure.rel_err[cell] * old_integral / old_yield
                }
                None => 0.0,
            };
            let error = relative * (yields[b] / integral);
            structure.rel_err[cell] = error;
            if let Some(stored) = template.err.get_mut(b) {
                *stored = error;
            }

            if !template.log {
                let scale = if old_height > 0.0 {
                    height / old_height
                } else {
                    0.0
                };
                for morph in &mut template.morphs {
                    morph.diff[b] *= scale;
                    morph.sum[b] *= scale;
                }
            }
        }
    }
}

/// Set the kappas `(down, up)` of `cell`; with (1, 1) it no longer is among the cells of the column.
fn set_kappas(column: &mut LnNColumn, cell: u32, (down, up): (f64, f64)) {
    let (log_hi, log_lo) = (up.ln(), -down.ln());
    let has_effect = log_hi != 0.0 || log_lo != 0.0;
    let place = column.cells.binary_search(&cell);
    let quantities = [
        (&mut column.log_hi, log_hi),
        (&mut column.log_lo, log_lo),
        (&mut column.avg, 0.5 * (log_hi + log_lo)),
        (&mut column.halfdiff, 0.5 * (log_hi - log_lo)),
    ];
    match place {
        Ok(at) if has_effect => {
            for (values, value) in quantities {
                values[at] = value;
            }
        }
        Ok(at) => {
            column.cells.remove(at);
            for (values, _) in quantities {
                values.remove(at);
            }
        }
        Err(at) if has_effect => {
            column.cells.insert(at, cell);
            for (values, value) in quantities {
                values.insert(at, value);
            }
        }
        Err(_) => {}
    }
}

/// `base_model` with the signal yields (and MC errors and kappas) of `spec`, in memory. The background and the
/// nuisances stay as they are.
pub fn apply_signal_point(base_model: &Model, spec: &SignalPointSpec) -> EngineResult<Model> {
    let signal_cells = signal_cell_indices(base_model);
    let signal = SignalYields::new(base_model, &signal_cells, spec)?;
    Ok(signal.applied_to(base_model, &signal_cells))
}
