//! Unified compiler from [`crate::workspace::RooWorkspaceGraph`] (binary `.root`, declarative
//! TOML/JSON, or HS3 `v0.2`) and parametric/hybrid CMS Combine datacards into runnable
//! [`crate::parametric::ParametricModel`] instances plus [`CompiledDiscreteSlot`] metadata
//! (`G2.04`–`G2.06`).
//!
//! Internal `context::LowerCtx` lowers workspace nodes into PDFs and parameter expressions,
//! collecting parameters, constraints, and `RooMultiPdf` slots into `context::Build`.

mod card;
mod channels;
mod constraints;
mod context;
mod data;
mod expr;
mod multipdf;
mod pdfs;
mod references;
mod selection;
mod templates;
mod vertical;

use std::collections::HashSet;
use std::fs::File;
use std::io::Read;
use std::path::Path;

pub use card::compile_parametric_datacard;
use context::{Build, ChannelObservables, DeclaredNames, LowerCtx};
use data::ChannelData;
use selection::{build_working_cats, build_working_vars, select_dataset, select_top_pdf};

use crate::parametric::{ParametricChannel, ParametricModel};
use crate::pdfs::{ParamRef, Pdf};
use crate::workspace::declarative::load_workspace_any;
use crate::workspace::graph::{RooPdfDef, RooWorkspaceGraph};

/// One compiled candidate PDF inside a [`CompiledDiscreteSlot`] (`RooMultiPdf` branch).
#[derive(Debug, Clone, PartialEq)]
pub struct CompiledCandidate {
    /// Candidate PDF name in the source workspace (e.g. `"bkg_exp"`).
    pub name: String,
    /// Lowered differentiable shape PDF.
    pub pdf: Pdf,
    /// Optional candidate-specific expected yield (when a `MultiPdf` branch wraps a `RooExtendPdf`).
    pub yield_ref: Option<ParamRef>,
    /// Effective parameter count from `RooMultiPdf::corr` when recorded in the workspace.
    pub n_params: Option<f64>,
    /// Global parameter indices in [`CompiledWorkspace::model`] belonging exclusively to this
    /// candidate (excluding parameters that were already constant in the source workspace).
    pub own_params: Vec<usize>,
}

/// Compiled discrete-profiling metadata for one `RooMultiPdf` slot.
#[derive(Debug, Clone, PartialEq)]
pub struct CompiledDiscreteSlot {
    /// Discrete category parameter name (e.g. `"pdfindex_ch1"`).
    pub index_name: String,
    /// Index of the owning channel in [`CompiledWorkspace::model`]`::channels`.
    pub channel_idx: usize,
    /// Index of the owning component in that channel's `components`.
    pub component_idx: usize,
    /// Penalty multiplier (`RooMultiPdf::cFactor`, default `0.5`).
    pub correction: f64,
    /// All lowered candidate PDFs in category-index order.
    pub candidates: Vec<CompiledCandidate>,
    /// Active default candidate index (from `RooCatDef::index`).
    pub default_index: usize,
}

/// Result of compiling a [`RooWorkspaceGraph`] or parametric/hybrid CMS Combine datacard.
#[derive(Debug, Clone)]
pub struct CompiledWorkspace {
    /// Runnable parametric, binned-parametric, or hybrid simultaneous statistical model.
    ///
    /// When `discrete_slots` is non-empty, each slot's default candidate is installed on its
    /// channel component and exclusive parameters of inactive candidates are marked constant so
    /// direct calls to `fit_parametric`, `significance_parametric`, and
    /// `asymptotic_limits_parametric` run cleanly with a non-singular Hessian.
    pub model: ParametricModel,
    /// Compiled `RooMultiPdf` discrete-profiling slots (empty if the model has no `RooMultiPdf`).
    pub discrete_slots: Vec<CompiledDiscreteSlot>,
    /// Non-fatal diagnostic warnings collected during compilation.
    pub warnings: Vec<String>,
}

impl CompiledWorkspace {
    /// Returns `true` if this compiled workspace contains at least one `RooMultiPdf` discrete slot.
    pub fn has_multipdf(&self) -> bool {
        !self.discrete_slots.is_empty()
    }

    /// Return a clone of [`Self::model`] with exclusive parameters of all `MultiPdf` candidates
    /// removed from `model.constant`, ready for discrete-profiling engines that dynamically freeze
    /// inactive candidate parameters per combination.
    pub fn model_with_unfrozen_discrete_params(&self) -> ParametricModel {
        let mut model = self.model.clone();
        let candidates = self.discrete_slots.iter().flat_map(|slot| &slot.candidates);
        let owned: HashSet<usize> = candidates.flat_map(|c| &c.own_params).copied().collect();
        model.constant.retain(|param| !owned.contains(param));
        model
    }

    /// Return a clone of [`Self::model`] with every discrete slot switched to `indices[slot_idx]`,
    /// swapping active candidate PDFs/yields, updating `discrete_indices`, and keeping exclusive
    /// parameters of inactive candidates constant (while unfreezing active candidates' `own_params`).
    pub fn with_discrete_indices(&self, indices: &[usize]) -> Result<ParametricModel, String> {
        if indices.len() != self.discrete_slots.len() {
            return Err(format!(
                "expected {} discrete indices, got {}",
                self.discrete_slots.len(),
                indices.len()
            ));
        }
        let mut model = self.model_with_unfrozen_discrete_params();
        model.discrete_indices.clear();

        for (slot, &chosen) in self.discrete_slots.iter().zip(indices) {
            let candidate = slot.candidates.get(chosen).ok_or_else(|| {
                format!(
                    "discrete index {chosen} out of range for '{}' (has {} candidates)",
                    slot.index_name,
                    slot.candidates.len()
                )
            })?;
            let channel = model.channels.get_mut(slot.channel_idx).ok_or_else(|| {
                format!(
                    "discrete slot '{}' channel_idx {} out of range",
                    slot.index_name, slot.channel_idx
                )
            })?;
            let components = match channel {
                ParametricChannel::Unbinned { components, .. }
                | ParametricChannel::BinnedParametric { components, .. } => components,
                ParametricChannel::BinnedTemplate { .. } => {
                    return Err(format!(
                        "discrete slot '{}' points to a BinnedTemplate channel",
                        slot.index_name
                    ));
                }
            };
            let component = components.get_mut(slot.component_idx).ok_or_else(|| {
                format!(
                    "discrete slot '{}' component_idx {} out of range",
                    slot.index_name, slot.component_idx
                )
            })?;
            component.pdf = candidate.pdf.clone();
            if let Some(yield_ref) = &candidate.yield_ref {
                component.yield_ref = yield_ref.clone();
            }
            model
                .discrete_indices
                .push((slot.index_name.clone(), chosen));
            slot.freeze_all_but(chosen, &mut model.constant);
        }
        Ok(model)
    }
}

impl CompiledDiscreteSlot {
    /// Add the parameters of all candidates but `chosen` to the `constant` ones.
    fn freeze_all_but(&self, chosen: usize, constant: &mut Vec<usize>) {
        for (k, candidate) in self.candidates.iter().enumerate() {
            for param in &candidate.own_params {
                if k != chosen && !constant.contains(param) {
                    constant.push(*param);
                }
            }
        }
    }
}

/// Options controlling [`compile_workspace`], [`compile_parametric_datacard`], and [`load_and_compile`].
#[derive(Debug, Clone, Default, PartialEq)]
pub struct CompileOptions {
    /// Override `ModelConfig::pdf`; when `None`, auto-detects `ModelConfig`, `"model_s"`,
    /// or a top-level `RooSimultaneous` / `RooAddPdf` / `RooProdPdf`.
    pub pdf_name: Option<String>,
    /// Override dataset name; when `None`, auto-detects `"data_obs"`, `"data"`, or a matching
    /// dataset/data_hist in the workspace.
    pub data_name: Option<String>,
    /// Override `ModelConfig::pois`; when `None`, uses `ModelConfig::pois` or auto-detects `"r"`.
    pub pois: Option<Vec<String>>,
    /// Optional mass value applied to `"MH"` if present in the workspace.
    pub mass: Option<f64>,
    /// Optional snapshot name from `graph.snapshots` whose variable values override live values.
    pub apply_snapshot: Option<String>,
}

/// Compile any [`RooWorkspaceGraph`] (decoded from binary `.root`, declarative TOML/JSON, or
/// HS3 `v0.2`) into a runnable [`CompiledWorkspace`].
///
/// When the workspace has no `ModelConfig` and `opts.pdf_name` / `opts.data_name` are not
/// explicitly specified, a PDF and dataset are heuristically chosen and a diagnostic warning is
/// recorded in [`CompiledWorkspace::warnings`] (and written to `stderr`). Use
/// [`compile_workspace_strict`] to require either a `ModelConfig` or explicit `pdf_name` +
/// `data_name` selection (`EXT-19`).
pub fn compile_workspace(
    graph: &RooWorkspaceGraph,
    opts: &CompileOptions,
) -> Result<CompiledWorkspace, String> {
    compile_workspace_inner(graph, opts, false)
}

/// Strict variant of [`compile_workspace`] (`EXT-19`): refuses to guess a PDF/dataset pair when
/// the workspace has no `ModelConfig` and explicit `opts.pdf_name` / `opts.data_name` were not
/// provided.
pub fn compile_workspace_strict(
    graph: &RooWorkspaceGraph,
    opts: &CompileOptions,
) -> Result<CompiledWorkspace, String> {
    compile_workspace_inner(graph, opts, true)
}

fn compile_workspace_inner(
    graph: &RooWorkspaceGraph,
    opts: &CompileOptions,
    require_model_config: bool,
) -> Result<CompiledWorkspace, String> {
    // Deep PDF/function graphs (up to 1000 levels) can exceed a 2 MiB worker thread stack during
    // recursive lowering; dispatch large graphs onto a dedicated 16 MiB scoped stack.
    let node_count = graph.pdfs.len() + graph.functions.len() + graph.formulas.len();
    if node_count >= 128 {
        return std::thread::scope(|scope| {
            let handle = std::thread::Builder::new()
                .name("hep-combine-workspace-compile".into())
                .stack_size(16 << 20)
                .spawn_scoped(scope, || {
                    compile_workspace_body(graph, opts, require_model_config)
                })
                .map_err(|e| format!("failed to spawn workspace compiler thread: {e}"))?;
            match handle.join() {
                Ok(res) => res,
                Err(_) => Err("workspace compiler thread panicked unexpectedly".into()),
            }
        });
    }
    compile_workspace_body(graph, opts, require_model_config)
}

fn compile_workspace_body(
    graph: &RooWorkspaceGraph,
    opts: &CompileOptions,
    require_model_config: bool,
) -> Result<CompiledWorkspace, String> {
    let vars = build_working_vars(graph, opts)?;
    let cats = build_working_cats(graph, opts)?;
    let mc = graph.default_model_config();

    let declared_pdf = mc.and_then(|m| m.pdf.as_ref());
    let has_pdf = declared_pdf.is_some_and(|name| graph.pdfs.contains_key(name));
    let is_explicit =
        (opts.pdf_name.is_some() || has_pdf) && (opts.data_name.is_some() || mc.is_some());
    if require_model_config && !is_explicit {
        let pdfs: Vec<&String> = graph.pdfs.keys().collect();
        let data: Vec<&String> = graph
            .datasets
            .keys()
            .chain(graph.data_hists.keys())
            .collect();
        return Err(format!(
            "workspace '{}' has no ModelConfig and explicit pdf_name/data_name were not provided \
             (available PDFs: {pdfs:?}; available datasets/data_hists: {data:?}); \
             specify CompileOptions::pdf_name and CompileOptions::data_name or compile through a datacard",
            graph.name
        ));
    }

    let pdf_name = select_top_pdf(graph, mc, opts)?;
    let data = select_dataset(graph, mc, pdf_name, opts)?;
    let mut build = Build::default();
    if mc.is_none() && (opts.pdf_name.is_none() || opts.data_name.is_none()) {
        build.warnings.push(format!(
            "workspace '{}' has no ModelConfig; heuristically selected PDF '{pdf_name}' and dataset '{}' \
             (specify CompileOptions::pdf_name/data_name or use compile_workspace_strict to disable heuristic selection)",
            graph.name,
            data.name()
        ));
    }

    for (set, members) in &graph.named_sets {
        if let Some(group) = set.strip_prefix("group_").filter(|group| !group.is_empty()) {
            build
                .model
                .groups
                .push((group.to_string(), members.clone()));
        }
    }

    let declared = DeclaredNames::new(graph, &vars, mc, opts);
    let pois = declared.pois.clone();
    let outside = ChannelObservables::default();
    let mut ctx = LowerCtx::new(graph, &vars, &cats, &mut build, declared, outside);
    let factors = ctx.strip_top_constraints(pdf_name, data.observables())?;
    let first = factors.first().and_then(|name| graph.pdf(name));
    match (factors.len(), first) {
        (0, _) => {
            return Err(format!(
                "top-level PDF '{pdf_name}' contains only constraint factors and no physics PDF"
            ));
        }
        (
            1,
            Some(RooPdfDef::Simultaneous {
                index_cat,
                channel_pdfs,
            }),
        ) => ctx.compile_simultaneous(index_cat, channel_pdfs, data)?,
        _ => ctx.compile_channel(pdf_name, &factors, ChannelData::new(data)?)?,
    }
    for poi in pois {
        if ctx.build.model.index(&poi).is_none() && !vars.contains_key(&poi) {
            return Err(format!(
                "requested POI '{poi}' not found in workspace '{}'",
                graph.name
            ));
        }
        let index = ctx.ensure_param(&poi)?;
        let known = &mut ctx.build.model.pois;
        if !known.contains(&index) {
            known.push(index);
        }
    }

    for ((variable, range), (lo, hi)) in graph.all_named_ranges() {
        build.model.add_named_range(variable, range, lo, hi)?;
    }
    let fit_range_names = graph.fit_range_names();
    let fit_ranges = graph.fit_ranges();
    if !fit_range_names.is_empty() {
        let names: Vec<&str> = fit_range_names.iter().map(String::as_str).collect();
        build.model.set_all_channels_fit_range_names(&names)?;
    } else if !fit_ranges.is_empty() {
        build.model.set_all_channels_fit_ranges(&fit_ranges)?;
    }
    let source = format!(
        "compiled workspace '{}' (PDF '{pdf_name}', dataset '{}')",
        graph.name,
        data.name()
    );
    let advice = "; verify PDF/dataset selection, observable bounds, or initial parameter values";
    build.finish(&source, advice)
}

impl Build {
    fn into_compiled(self) -> CompiledWorkspace {
        CompiledWorkspace {
            model: self.model,
            discrete_slots: self.discrete_slots,
            warnings: self.warnings,
        }
    }

    /// Check the model. If its likelihood is not finite, a warning names its `source` and gives
    /// `advice`.
    fn finish(mut self, source: &str, advice: &str) -> Result<CompiledWorkspace, String> {
        self.freeze_inactive_candidates();
        self.model.validate()?;
        let nll = self.model.nll(&self.model.initial);
        if !nll.is_finite() {
            self.warnings.push(format!(
                "{source} evaluates to non-finite initial NLL ({nll}){advice}"
            ));
        }
        Ok(self.into_compiled())
    }
}

/// Auto-detect and compile a `.root` `RooWorkspace`, declarative `.toml`/`.json`/`.hs3` workspace,
/// or parametric/hybrid CMS Combine `.txt` datacard through one unified entry point.
pub fn load_and_compile(
    path: &Path,
    ws_name: Option<&str>,
    opts: &CompileOptions,
    log: &dyn Fn(&str),
) -> Result<CompiledWorkspace, String> {
    let extension = path.extension().and_then(|e| e.to_str());
    let is_card = match extension.map(str::to_ascii_lowercase).as_deref() {
        Some("root" | "toml" | "json" | "hs3") => false,
        Some("txt" | "card" | "datacard") => true,
        _ => is_datacard(path)?,
    };
    let compiled = if is_card {
        compile_parametric_datacard(path, &format_mass_opt(opts.mass), opts, log)?
    } else {
        compile_workspace(&load_workspace_any(path, ws_name)?, opts)?
    };
    for warning in &compiled.warnings {
        log(&format!("warning: {warning}"));
    }
    Ok(compiled)
}

/// Whether the file, whose name does not tell, is a datacard.
fn is_datacard(path: &Path) -> Result<bool, String> {
    let unreadable = |e: std::io::Error| format!("failed to read {}: {e}", path.display());
    let mut file =
        File::open(path).map_err(|e| format!("failed to open {}: {e}", path.display()))?;
    let mut content = Vec::new();
    // ROOT files can be large, and start with "root".
    file.by_ref()
        .take(4)
        .read_to_end(&mut content)
        .map_err(unreadable)?;
    if content == b"root" {
        return Ok(false);
    }
    file.read_to_end(&mut content).map_err(unreadable)?;
    Ok(std::str::from_utf8(&content).is_ok_and(looks_like_combine_datacard))
}

fn format_mass_opt(mass: Option<f64>) -> String {
    match mass.filter(|m| m.is_finite()) {
        Some(m) if (m - m.round()).abs() < 1e-12 => format!("{}", m.round() as i64),
        Some(m) => m.to_string(),
        None => "125".to_string(),
    }
}

fn looks_like_combine_datacard(text: &str) -> bool {
    if text.trim_start().starts_with(['{', '[']) {
        return false;
    }
    let mut has_bin = false;
    let mut has_counts = false;
    for line in text.lines() {
        let line = line.split('#').next().unwrap_or("");
        match line.split_whitespace().next() {
            Some("imax" | "jmax" | "kmax") => return true,
            Some("bin") => has_bin = true,
            Some("observation" | "Observation" | "rate") => has_counts = true,
            _ => {}
        }
    }
    has_bin && has_counts
}
