//! Which models a signal grid can share the background of (`REV-10`): those whose parameters do not depend on the
//! signal yields.

use crate::datacard::{matches, Datacard};
use crate::error::{EngineError, EngineResult};
use crate::model::Model;
use crate::pyfmt::g;

/// Refuse models with per-process MC statistics parameters in a bin with signal, or with shape morphs of a signal
/// template.
pub(super) fn check_structure(model: &Model) -> EngineResult<()> {
    let mut has_signal = vec![false; model.bins.len()];
    for (&bin, &is_signal) in model.cell_bin.iter().zip(&model.is_signal) {
        has_signal[bin] |= is_signal;
    }
    // (in the whole bin: another point can have signal where this one has none, and would need a parameter for it)
    let statistics: Vec<&str> = model
        .cell_stats
        .iter()
        .filter(|stat| has_signal[model.cell_bin[stat.cell]])
        .map(|stat| model.names[stat.param].as_str())
        .collect();
    if !statistics.is_empty() {
        return Err(EngineError::unsupported(
            "signal_grid_per_process_mc_stats",
            format!(
                "signal-grid does not support base models with per-process signal autoMCStats (CellStat) parameters in signal bins (found {}, e.g. {}); per-process Gaussian/Poisson stat kinds and counts depend on the base signal hypothesis. Switch to merged `autoMCStats 0` (BB-lite) or run each per-signal datacard independently.",
                statistics.len(),
                statistics[..statistics.len().min(4)].join(", ")
            ),
        ));
    }

    let mut morphs: Vec<&str> = Vec::new();
    for template in &model.templates {
        if template.cells.iter().any(|&c| model.is_signal[c]) {
            for morph in &template.morphs {
                if !morphs.contains(&morph.name.as_str()) {
                    morphs.push(&morph.name);
                }
            }
        }
    }
    if !morphs.is_empty() {
        let mut names = morphs[..morphs.len().min(6)].join(", ");
        if morphs.len() > 6 {
            names += ", ...";
        }
        return Err(EngineError::unsupported(
            "signal_grid_signal_shape_morphs",
            format!(
                "signal-grid does not support signal shape systematics (vertical morphs on signal templates: {names}); per-point overlays cannot vary signal shape morphs independently of the base card. Use merged `autoMCStats 0` with `signal_lnn_overrides` or run each per-signal datacard independently."
            ),
        ));
    }
    Ok(())
}

/// Refuse a card with `autoMCStats <threshold> 1` (the signal counts, and the threshold is above 0) in a channel
/// with signal: bins would change between one parameter and one per process with the signal yields (`REV-10`).
pub(crate) fn validate_card_auto_mc_stats_for_signal_grid(
    card: &Datacard,
    base_model: &Model,
    point_label: Option<&str>,
) -> EngineResult<()> {
    if card.shapes.is_empty() {
        return Ok(());
    }
    let has_signal = |pattern: &str| {
        let mut cells = base_model.is_signal.iter().zip(&base_model.cell_bin);
        cells.any(|(&is_signal, &bin)| is_signal && matches(pattern, &base_model.channel_of[bin]))
    };
    let changing = card
        .auto_mc_stats
        .iter()
        .find(|line| line.include_signal && line.threshold > 0.0 && has_signal(&line.channel));
    let Some(line) = changing else {
        return Ok(());
    };
    let point = point_label.map_or_else(String::new, |label| format!("point '{label}': "));
    Err(EngineError::unsupported(
        "signal_grid_auto_mc_stats_include_signal",
        format!(
            "{point}signal-grid does not support `autoMCStats {} 1` (include-signal=1 with threshold > 0 on channel '{}') because signal yields can switch bins between merged BB-lite and per-process MC-stat parameters across points. Use merged `autoMCStats 0` or run each per-signal datacard independently.",
            g(line.threshold, 6),
            line.channel
        ),
    ))
}
