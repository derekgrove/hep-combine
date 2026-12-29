//! What to compile: variables and categories after a snapshot, the top-level PDF and its data.

use std::collections::{BTreeSet, HashMap, HashSet};

use super::references::{child_pdf_names, density_observables};
use super::CompileOptions;
use crate::workspace::graph::{
    RooCatDef, RooDataHistDef, RooDataSetDef, RooFuncDef, RooModelConfigDef, RooPdfDef, RooVarDef,
    RooWorkspaceGraph,
};

/// Set the value of `var`, widening its range if needed.
fn set_value(var: &mut RooVarDef, value: f64) {
    var.value = value;
    if value < var.min {
        var.min = value;
    }
    if value > var.max {
        var.max = value;
    }
}

/// The variables of the workspace with the snapshot and the mass of `opts` applied.
pub(super) fn build_working_vars(
    graph: &RooWorkspaceGraph,
    opts: &CompileOptions,
) -> Result<HashMap<String, RooVarDef>, String> {
    let mut vars: HashMap<String, RooVarDef> = graph.variables.clone().into_iter().collect();

    if let Some(snap_name) = &opts.apply_snapshot {
        let snapshot = graph.snapshot(snap_name);
        if snapshot.is_none() && graph.snapshot_cats(snap_name).is_none() {
            let categories = graph.snapshot_categories.keys();
            let available: BTreeSet<&String> = graph.snapshots.keys().chain(categories).collect();
            return Err(format!(
                "snapshot '{snap_name}' not found in workspace '{}' (available: {available:?})",
                graph.name
            ));
        }
        for saved in snapshot.unwrap_or_default() {
            if let Some(var) = vars.get_mut(&saved.name) {
                var.error = saved.error;
                var.constant = saved.constant;
                set_value(var, saved.value);
            } else {
                vars.insert(saved.name.clone(), saved.clone());
            }
        }
    }

    if let Some(mass) = opts.mass {
        if !mass.is_finite() {
            return Err(format!("CompileOptions::mass must be finite, got {mass}"));
        }
        if let Some(mh) = vars.get_mut("MH") {
            set_value(mh, mass);
        }
    }
    Ok(vars)
}

/// The categories of the workspace with the states of the snapshot of `opts` applied (`WS-06`).
pub(super) fn build_working_cats(
    graph: &RooWorkspaceGraph,
    opts: &CompileOptions,
) -> Result<HashMap<String, RooCatDef>, String> {
    let mut cats: HashMap<String, RooCatDef> = graph.categories.clone().into_iter().collect();
    let Some(snap_name) = &opts.apply_snapshot else {
        return Ok(cats);
    };
    for saved in graph.snapshot_cats(snap_name).unwrap_or_default() {
        let Some(cat) = cats.get_mut(&saved.name) else {
            cats.insert(saved.name.clone(), saved.clone());
            continue;
        };
        if cat.states.is_empty() {
            cat.states = saved.states.clone();
        } else if !cat.states.iter().any(|(_, index)| *index == saved.index) {
            return Err(format!(
                "snapshot '{snap_name}': category '{}' state index {} is not in live category states {:?}",
                saved.name, saved.index, cat.states
            ));
        }
        cat.index = saved.index;
    }
    Ok(cats)
}

pub(super) fn select_top_pdf<'a>(
    graph: &'a RooWorkspaceGraph,
    mc: Option<&'a RooModelConfigDef>,
    opts: &'a CompileOptions,
) -> Result<&'a str, String> {
    if let Some(name) = &opts.pdf_name {
        if graph.pdfs.contains_key(name) {
            return Ok(name);
        }
        return Err(format!(
            "requested pdf_name '{name}' not found in workspace '{}' (available PDFs: {:?})",
            graph.name,
            graph.pdfs.keys().collect::<Vec<_>>()
        ));
    }
    for name in [mc.and_then(|m| m.pdf.as_deref()), Some("model_s")] {
        if let Some(name) = name.filter(|name| graph.pdfs.contains_key(*name)) {
            return Ok(name);
        }
    }

    // Prefer PDFs that are not part of another one, then Simultaneous > non-empty ProdPdf >
    // extended AddPdf/RealSumPdf > AddPdf/RealSumPdf > ExtendPdf > any supported, then by name.
    let parts: HashSet<&str> = graph.pdfs.values().flat_map(child_pdf_names).collect();
    let rank = |name: &str, def: &RooPdfDef| {
        let kind = match def {
            RooPdfDef::Simultaneous { .. } => 0,
            RooPdfDef::ProdPdf { pdfs, .. } if !pdfs.is_empty() => 1,
            RooPdfDef::AddPdf { extended, .. } | RooPdfDef::RealSumPdf { extended, .. } => {
                3 - u8::from(*extended)
            }
            RooPdfDef::ExtendPdf { .. } => 4,
            RooPdfDef::Unsupported { .. } => 9,
            _ => 5,
        };
        (parts.contains(name), kind)
    };
    graph
        .pdfs
        .iter()
        .min_by_key(|(name, def)| rank(name, def))
        .map(|(name, _)| name.as_str())
        .ok_or_else(|| format!("workspace '{}' contains no PDFs", graph.name))
}

#[derive(Debug, Clone, Copy)]
pub(super) enum SelectedData<'a> {
    Unbinned(&'a RooDataSetDef),
    Binned(&'a RooDataHistDef),
}

impl<'a> SelectedData<'a> {
    pub(super) fn find(graph: &'a RooWorkspaceGraph, name: &str) -> Option<Self> {
        let dataset = graph.dataset(name).map(Self::Unbinned);
        dataset.or_else(|| graph.datahist(name).map(Self::Binned))
    }

    pub(super) fn name(self) -> &'a str {
        match self {
            Self::Unbinned(ds) => &ds.name,
            Self::Binned(dh) => &dh.name,
        }
    }

    pub(super) fn observables(self) -> &'a [String] {
        match self {
            Self::Unbinned(ds) => &ds.observables,
            Self::Binned(dh) => &dh.observables,
        }
    }
}

pub(super) fn select_dataset<'a>(
    graph: &'a RooWorkspaceGraph,
    mc: Option<&RooModelConfigDef>,
    top_pdf_name: &str,
    opts: &CompileOptions,
) -> Result<SelectedData<'a>, String> {
    if let Some(name) = &opts.data_name {
        return SelectedData::find(graph, name).ok_or_else(|| {
            format!(
                "requested data_name '{name}' not found in workspace '{}' (datasets: {:?}, data_hists: {:?})",
                graph.name,
                graph.datasets.keys().collect::<Vec<_>>(),
                graph.data_hists.keys().collect::<Vec<_>>()
            )
        });
    }
    for preferred in ["data_obs", "data"] {
        if let Some(data) = SelectedData::find(graph, preferred) {
            return Ok(data);
        }
    }

    // The data that cover most of what the PDF needs.
    let (mut needed, category) = density_observables(graph, top_pdf_name);
    if let Some(m) = mc {
        let declared = m.observables.iter();
        needed.extend(
            declared
                .filter(|o| graph.variables.contains_key(*o) && !m.global_observables.contains(o))
                .map(String::as_str),
        );
    }
    // Histograms that are templates of a PDF or function should not beat observed data.
    let templates_of_pdfs = graph.pdfs.values().filter_map(|pdf| match pdf {
        RooPdfDef::HistPdf { data_hist, .. } => Some(data_hist),
        _ => None,
    });
    let templates_of_functions = graph.functions.values().filter_map(|func| match func {
        RooFuncDef::HistFunc { data_hist, .. } => Some(data_hist),
        _ => None,
    });
    let templates: HashSet<&String> = templates_of_pdfs.chain(templates_of_functions).collect();

    let score = |name: &String, data: SelectedData<'_>| {
        let kind = match data {
            SelectedData::Unbinned(ds) => {
                let has_category = ds
                    .cat_columns
                    .iter()
                    .any(|(c, _)| Some(c.as_str()) == category);
                100 + 200 * i32::from(has_category) + 10 * i32::from(ds.weights.is_none())
            }
            SelectedData::Binned(_) => 50 * i32::from(!templates.contains(name)),
        };
        let is_covered = |o: &&&str| data.observables().iter().any(|name| name == **o);
        let covered = needed.iter().filter(is_covered).count() as i32;
        kind + 40 * covered + 5 * i32::from(name.starts_with("data"))
    };
    let unbinned = graph.datasets.iter();
    let binned = graph.data_hists.iter();
    let mut best: Option<(i32, &String, SelectedData<'a>)> = None;
    for (name, data) in unbinned
        .map(|(name, ds)| (name, SelectedData::Unbinned(ds)))
        .chain(binned.map(|(name, dh)| (name, SelectedData::Binned(dh))))
    {
        let score = score(name, data);
        let is_better = |&(other_score, other_name, _): &(i32, &String, SelectedData)| {
            score > other_score || (score == other_score && name < other_name)
        };
        if best.as_ref().is_none_or(is_better) {
            best = Some((score, name, data));
        }
    }
    best.map(|(_, _, data)| data).ok_or_else(|| {
        format!(
            "workspace '{}' contains no datasets or data_hists (specify CompileOptions::data_name)",
            graph.name
        )
    })
}
