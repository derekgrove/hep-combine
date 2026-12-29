//! The observed data of the channels.

use std::collections::HashMap;

use super::context::ChannelObservables;
use super::selection::SelectedData;
use crate::parametric::{
    BinnedParametricData, ParamComponent, ParametricChannel, ParametricModel, UnbinnedDataset,
};
use crate::workspace::graph::{RooDataHistDef, RooDataSetDef, RooVarDef, RooWorkspaceGraph};

pub(super) enum ChannelData {
    Unbinned(UnbinnedDataset),
    Binned(BinnedParametricData),
}

impl ChannelData {
    pub(super) fn new(data: SelectedData<'_>) -> Result<Self, String> {
        match data {
            SelectedData::Unbinned(ds) => all_events(ds).map(Self::Unbinned),
            SelectedData::Binned(dh) => binned_counts(dh).map(Self::Binned),
        }
    }

    pub(super) fn find(graph: &RooWorkspaceGraph, name: &str) -> Result<Option<Self>, String> {
        SelectedData::find(graph, name).map(Self::new).transpose()
    }

    /// The observables with their ranges, which have to end below `limit`.
    pub(super) fn observables(
        &self,
        vars: &HashMap<String, RooVarDef>,
        workspace: &str,
        limit: f64,
    ) -> Result<ChannelObservables, String> {
        let data = match self {
            Self::Unbinned(data) => data,
            Self::Binned(data) => {
                let edges = &data.bin_edges;
                return Ok(ChannelObservables {
                    names: vec![data.observable_name.clone()],
                    bounds: vec![(edges[0], edges[edges.len() - 1])],
                    n_bins: vec![0],
                });
            }
        };
        let mut obs = ChannelObservables::default();
        for name in &data.observable_names {
            let var = vars.get(name).ok_or_else(|| {
                format!("observable '{name}' not found in workspace '{workspace}'")
            })?;
            let is_limit = |v: f64| v.is_finite() && v.abs() < limit;
            if !is_limit(var.min) || !is_limit(var.max) || var.max <= var.min {
                return Err(format!(
                    "observable '{name}' requires finite domain bounds [min, max] with min < max, got [{}, {}]",
                    var.min, var.max
                ));
            }
            obs.names.push(name.clone());
            obs.bounds.push((var.min, var.max));
            obs.n_bins.push(var.bins.as_ref().map_or(0, |b| b.nbins()));
        }
        Ok(obs)
    }

    /// Add the channel `name` with this data to `model`.
    pub(super) fn into_channel(
        self,
        name: &str,
        components: Vec<ParamComponent>,
        extended: bool,
        obs: ChannelObservables,
        model: &mut ParametricModel,
    ) -> Result<(), String> {
        let name = name.to_string();
        match self {
            Self::Binned(data) => model
                .add_channel(ParametricChannel::BinnedParametric {
                    name,
                    observable: data.observable_name.clone(),
                    bin_edges: data.bin_edges.clone(),
                    components,
                    data,
                    masked: false,
                })
                .map(drop),
            Self::Unbinned(data) => {
                model.add_channel(ParametricChannel::Unbinned {
                    name: name.clone(),
                    observables: obs.names.clone(),
                    domain: obs.bounds,
                    components,
                    data,
                    masked: false,
                    extended,
                })?;
                // Use the workspace's declared observable binning when generating Asimov data (`EXT-39`).
                for (observable, n_bins) in obs.names.iter().zip(obs.n_bins) {
                    if n_bins > 0 {
                        model.set_observable_nbins(&name, observable, n_bins);
                    }
                }
                Ok(())
            }
        }
    }
}

/// `Err` unless something of the dataset has one value per entry.
fn check_length(ds: &RooDataSetDef, what: &str, length: usize) -> Result<(), String> {
    if length != ds.num_entries {
        return Err(format!(
            "dataset '{}'{what} length ({length}) != num_entries ({})",
            ds.name, ds.num_entries
        ));
    }
    Ok(())
}

/// The states of `category` in every entry, if it is in the dataset.
pub(super) fn category_column<'d>(
    ds: &'d RooDataSetDef,
    category: &str,
) -> Result<Option<&'d [i32]>, String> {
    let Some((_, states)) = ds.cat_columns.iter().find(|(name, _)| name == category) else {
        return Ok(None);
    };
    check_length(ds, &format!(" category column '{category}'"), states.len())?;
    Ok(Some(states))
}

/// The entries whose category is in `state`, with the columns for which `is_used` holds (or all
/// columns if there are none).
pub(super) fn events_in_state(
    ds: &RooDataSetDef,
    states: &[i32],
    state: i32,
    is_used: impl Fn(&str) -> bool,
) -> Result<UnbinnedDataset, String> {
    if let Some(weights) = &ds.weights {
        check_length(ds, " weights", weights.len())?;
    }
    let all = 0..ds.observables.len();
    let mut columns: Vec<usize> = all
        .clone()
        .filter(|c| is_used(&ds.observables[*c]))
        .collect();
    if columns.is_empty() {
        columns = all.collect();
    }
    for &column in &columns {
        let values = ds.columns.get(column).ok_or_else(|| {
            format!(
                "dataset '{}': column index {column} out of bounds (has {} columns)",
                ds.name,
                ds.columns.len()
            )
        })?;
        let what = format!(" column '{}'", ds.observables[column]);
        check_length(ds, &what, values.len())?;
    }
    select_events(ds, &columns, |row| states[row] == state)
}

fn all_events(ds: &RooDataSetDef) -> Result<UnbinnedDataset, String> {
    if ds.observables.len() != ds.columns.len() {
        return Err(format!(
            "dataset '{}': observables length ({}) != columns length ({})",
            ds.name,
            ds.observables.len(),
            ds.columns.len()
        ));
    }
    for (name, column) in ds.observables.iter().zip(&ds.columns) {
        check_length(ds, &format!(": column '{name}'"), column.len())?;
    }
    for (name, column) in &ds.cat_columns {
        check_length(ds, &format!(": category column '{name}'"), column.len())?;
    }
    if let Some(weights) = &ds.weights {
        check_length(ds, ": weights", weights.len())?;
    }
    let columns: Vec<usize> = (0..ds.columns.len()).collect();
    select_events(ds, &columns, |_| true)
}

/// Entries of weight 0 are left out: `text2workspace.py` pads datasets with bins that are not
/// active, where the density is 0 and `0 * ln(0)` would spoil the likelihood.
fn select_events(
    ds: &RooDataSetDef,
    columns: &[usize],
    keep: impl Fn(usize) -> bool,
) -> Result<UnbinnedDataset, String> {
    let has_weight = |row: usize| ds.weights.as_ref().is_none_or(|w| w[row] != 0.0);
    let rows: Vec<usize> = (0..ds.num_entries)
        .filter(|&row| keep(row) && has_weight(row))
        .collect();
    let pick = |values: &[f64]| -> Vec<f64> { rows.iter().map(|&row| values[row]).collect() };
    let names = columns.iter().map(|&c| ds.observables[c].clone());
    let values = columns.iter().map(|&c| pick(&ds.columns[c]));
    let events = UnbinnedDataset::from_columns(names.collect(), values.collect())?;
    match &ds.weights {
        Some(weights) => events.with_weights(pick(weights)),
        None => Ok(events),
    }
}

fn binned_counts(dh: &RooDataHistDef) -> Result<BinnedParametricData, String> {
    let ([observable], [edges]) = (dh.observables.as_slice(), dh.bin_edges.as_slice()) else {
        return Err(format!(
            "RooDataHist '{}' has {} dimensions; BinnedParametric channels require 1D histograms",
            dh.name,
            dh.observables.len()
        ));
    };
    let data = BinnedParametricData::new(observable.clone(), edges.clone(), dh.weights.clone())?;
    let is_poisson = |(&sumw2, &w): (&f64, &f64)| (sumw2 - w).abs() <= 1e-9 * (1.0 + w.abs());
    if dh.sumw2.len() == dh.weights.len() && !dh.sumw2.iter().zip(&dh.weights).all(is_poisson) {
        return data.with_sumw2(dh.sumw2.clone());
    }
    Ok(data)
}
