//! Signal points from JSON files and from one datacard per point.

use std::collections::BTreeMap;
use std::path::Path;

use serde::Deserialize;

use super::structure::check_structure;
use super::{
    refused, signal_cell_indices, validate_card_auto_mc_stats_for_signal_grid, SignalPointSpec,
    SignalRates,
};
use crate::error::{EngineError, EngineResult};
use crate::model::{LnNColumn, Model, TemplateMode};
use crate::pyfmt::g;

#[derive(Deserialize)]
#[serde(untagged)]
enum GridJson {
    List(Vec<SignalPointSpec>),
    Wrapper { points: Vec<SignalPointSpec> },
}

/// Parse a signal-grid JSON specification (either a bare JSON array `[...]` of
/// [`SignalPointSpec`] objects or a wrapper object `{"points": [...]}`).
pub fn parse_signal_grid_json(text: &str) -> EngineResult<Vec<SignalPointSpec>> {
    match serde_json::from_str(text) {
        Ok(GridJson::List(points) | GridJson::Wrapper { points }) => Ok(points),
        Err(error) => Err(EngineError::invalid_argument(
            "signal_grid_json",
            format!("failed to parse signal grid JSON: {error}"),
        )),
    }
}

/// Load a signal-grid JSON specification from disk.
pub fn load_signal_grid_json(path: impl AsRef<Path>) -> EngineResult<Vec<SignalPointSpec>> {
    let path = path.as_ref();
    let text = std::fs::read_to_string(path)
        .map_err(|e| EngineError::io_with_path(path.display().to_string(), e))?;
    parse_signal_grid_json(&text)
}

/// The yield of every cell before any lnN, rateParam or signal strength.
fn nominal_yields(model: &Model) -> Vec<f64> {
    let mut yields = model.rate.clone();
    for template in &model.templates {
        let height = |h: f64| if h.is_finite() && h > 0.0 { h } else { 0.0 };
        let whole = match template.mode {
            TemplateMode::Density => template.h0.iter().map(|&h| height(h)).sum(),
            TemplateMode::Events | TemplateMode::Unnormalized => template.integral,
        };
        for (&cell, &h) in template.cells.iter().zip(&template.h0) {
            yields[cell] = if whole > 0.0 {
                model.rate[cell] * (height(h) / whole)
            } else {
                0.0
            };
        }
    }
    yields
}

/// Whether two numbers differ by no more than `relative` of the larger one, or 1e-12.
fn is_close(a: f64, b: f64, relative: f64) -> bool {
    let difference = (a - b).abs();
    a == b
        || (a.is_finite()
            && b.is_finite()
            && (difference <= 1e-12 || difference <= relative * a.abs().max(b.abs())))
}

fn lnn_column<'m>(model: &'m Model, name: &str) -> Option<&'m LnNColumn> {
    let position = model.lnn_names.iter().position(|n| n == name)?;
    model.lnn.get(position)
}

/// -log kappa_down and log kappa_up of `cell`, if the nuisance has an effect there.
fn log_kappas(column: Option<&LnNColumn>, cell: usize) -> Option<(f64, f64)> {
    let column = column?;
    let at = column.cells.binary_search(&(cell as u32)).ok()?;
    Some((column.log_lo[at], column.log_hi[at]))
}

/// Refuse a `point` that differs from `base` in anything but the yields, MC errors and lnN effects of its signal
/// (`REV-10`, `REV-11`).
fn check_same_background(label: &str, base: &Model, point: &Model) -> EngineResult<()> {
    let refuse = |what: String| Err(refused(format!("point '{label}': {what}")));
    let unlike_mc = |what: String| {
        Err(EngineError::unsupported(
            "signal_grid_mc_stat_mismatch",
            format!("point '{label}': {what}"),
        ))
    };
    check_structure(base)?;
    check_structure(point)?;

    if base.poi != point.poi {
        return refuse(format!(
            "primary POI '{}' does not match base model '{}'",
            point.poi, base.poi
        ));
    }
    if base.bins != point.bins {
        return refuse(format!(
            "bin layout ({} bins) does not match base model ({} bins)",
            point.bins.len(),
            base.bins.len()
        ));
    }
    if base.channel_mask != point.channel_mask {
        return refuse("channel_mask differs from base model".into());
    }
    for ((bin, &expected), &found) in base.bins.iter().zip(&base.n_obs).zip(&point.n_obs) {
        if !is_close(expected, found, 1e-12) {
            return refuse(format!(
                "observation in bin '{bin}' ({}) differs from base model ({})",
                g(found, 8),
                g(expected, 8)
            ));
        }
    }
    if base.cells != point.cells || base.is_signal != point.is_signal {
        return refuse("cell/process layout differs from base model".into());
    }
    if base.bb != point.bb || base.mc_stat_model != point.mc_stat_model {
        return unlike_mc(
            "Barlow-Beeston-lite bin activation or MC-stat model differs from base model".into(),
        );
    }
    if base.cell_stats.len() != point.cell_stats.len() {
        return unlike_mc(format!(
            "per-process CellStat count ({}) differs from base model ({})",
            point.cell_stats.len(),
            base.cell_stats.len()
        ));
    }

    // The nuisance parameters: only an lnN of the signal alone may be missing from the point.
    let only_signal = |column: &LnNColumn| column.cells.iter().all(|&c| base.is_signal[c as usize]);
    for (name, column) in point.lnn_names.iter().zip(&point.lnn) {
        if !base.lnn_names.contains(name) {
            let kind = if column.cells.iter().any(|&c| base.is_signal[c as usize]) {
                "signal-affecting"
            } else {
                "background"
            };
            return refuse(format!(
                "introduces {kind} lnN systematic '{name}' absent from base model; declare it in the base card (or run independent per-card fits)"
            ));
        }
    }
    if let Some(name) = point.names.iter().find(|name| !base.names.contains(name)) {
        return refuse(format!(
            "introduces parameter '{name}' absent from base model"
        ));
    }
    for (k, name) in base.names.iter().enumerate() {
        let is_dispensable = k < base.n_lnn && only_signal(&base.lnn[k]);
        if !is_dispensable && !point.names.contains(name) {
            return refuse(format!(
                "missing non-signal parameter '{name}' present in base model"
            ));
        }
    }

    let background: Vec<usize> = (0..base.cells.len())
        .filter(|&c| !base.is_signal[c])
        .collect();
    let (base_yields, point_yields) = (nominal_yields(base), nominal_yields(point));
    for &c in &background {
        let mc_error = |model: &Model| model.rel_err[c] * model.rate[c];
        for (what, expected, found) in [
            ("rate", base_yields[c], point_yields[c]),
            ("MC uncertainty", mc_error(base), mc_error(point)),
        ] {
            if !is_close(expected, found, 1e-9) {
                return refuse(format!(
                    "background {what} for cell {:?} ({}) differs from base model ({})",
                    base.cells[c],
                    g(found, 8),
                    g(expected, 8)
                ));
            }
        }
    }
    for (name, expected) in base.lnn_names.iter().zip(&base.lnn) {
        let found = lnn_column(point, name);
        let differs = |c: &&usize| match (log_kappas(Some(expected), **c), log_kappas(found, **c)) {
            (Some(a), Some(b)) => !is_close(a.0, b.0, 1e-9) || !is_close(a.1, b.1, 1e-9),
            (a, b) => a != b,
        };
        if let Some(&c) = background.iter().find(differs) {
            return refuse(format!(
                "background lnN systematic '{name}' on cell {:?} differs from base model",
                base.cells[c]
            ));
        }
    }

    if base.rp_names != point.rp_names || base.cell_rate_params != point.cell_rate_params {
        return refuse("rateParam definitions or cell assignments differ from base model".into());
    }
    let start_and_range = |model: &Model, name: &str| {
        let k = model.index(name)?;
        Some([model.initial[k], model.bounds[k].0, model.bounds[k].1])
    };
    for name in &base.rp_names {
        let (expected, found) = (start_and_range(base, name), start_and_range(point, name));
        let is_same = match (expected, found) {
            (Some(a), Some(b)) => a.iter().zip(&b).all(|(a, b)| is_close(*a, *b, 1e-12)),
            (a, b) => a.is_none() && b.is_none(),
        };
        if !is_same {
            return refuse(format!(
                "rateParam '{name}' initial value or bounds differ from base model"
            ));
        }
    }
    Ok(())
}

/// Extract a [`SignalPointSpec`] from a per-point [`Model`] sharing the same cell layout and
/// background structure as `base_model` (capturing pre-scale signal yields, relative MC errors,
/// and any signal `lnN` differences, `REV-10`, `REV-11`).
pub fn signal_point_from_model(
    label: impl Into<String>,
    base_model: &Model,
    point_model: &Model,
    metadata: BTreeMap<String, f64>,
) -> EngineResult<SignalPointSpec> {
    let label = label.into();
    check_same_background(&label, base_model, point_model)?;
    let signal_cells = signal_cell_indices(base_model);

    // (not the yields at the nominal parameters, which have the rateParams of the signal in them, `REV-11`)
    let yields = nominal_yields(point_model);
    let mut rates = Vec::with_capacity(signal_cells.len());
    let mut errors = Vec::with_capacity(signal_cells.len());
    for &cell in &signal_cells {
        let rate = yields[cell];
        if !rate.is_finite() {
            return Err(EngineError::non_finite(
                "signal_grid",
                format!(
                    "point '{label}': non-finite pre-scale rate for signal cell {:?}",
                    point_model.cells[cell]
                ),
            ));
        }
        let error = point_model.rel_err[cell] * point_model.rate[cell];
        let has_error = rate > 0.0 && error.is_finite() && error > 0.0;
        rates.push(rate.max(0.0));
        errors.push(if has_error { error / rate } else { 0.0 });
    }

    let mut signal_lnn_overrides = BTreeMap::new();
    for (name, base) in base_model.lnn_names.iter().zip(&base_model.lnn) {
        let column = lnn_column(point_model, name);
        let kappas = |&cell: &usize| {
            let own = log_kappas(column, cell);
            let as_factors = |(lo, hi): (f64, f64)| ((-lo).exp(), hi.exp());
            (own != log_kappas(Some(base), cell)).then(|| own.map_or((1.0, 1.0), as_factors))
        };
        let overrides: Vec<Option<(f64, f64)>> = signal_cells.iter().map(kappas).collect();
        if overrides.iter().any(Option::is_some) {
            signal_lnn_overrides.insert(name.clone(), overrides);
        }
    }
    Ok(SignalPointSpec {
        label,
        signal_rates: SignalRates::ByCell(rates),
        signal_rel_errs: errors.iter().any(|error| *error > 0.0).then_some(errors),
        signal_lnn_overrides,
        metadata,
    })
}

/// Load a list of per-mass datacards and extract [`SignalPointSpec`] entries relative to
/// `base_model`.
pub fn load_signal_grid_from_cards(
    base_model: &Model,
    card_paths: &[impl AsRef<Path>],
    mass: &str,
) -> EngineResult<Vec<SignalPointSpec>> {
    check_structure(base_model)?;
    let load = |path: &Path| {
        let label = path.file_stem().and_then(|stem| stem.to_str());
        let label = label.unwrap_or("point");
        let (card, model) = crate::load(&path.display().to_string(), mass, &crate::quiet)?;
        validate_card_auto_mc_stats_for_signal_grid(&card, base_model, Some(label))?;
        let mut metadata = BTreeMap::new();
        if let Ok((parent, lsp)) = crate::names::masses(label) {
            metadata.insert("m_parent".into(), parent);
            metadata.insert("m_lsp".into(), lsp);
        }
        signal_point_from_model(label, base_model, &model, metadata)
    };
    card_paths.iter().map(|path| load(path.as_ref())).collect()
}
