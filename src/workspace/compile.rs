//! Unified compiler from [`crate::workspace::RooWorkspaceGraph`] (binary `.root`, declarative
//! TOML/JSON, or HS3 `v0.2`) and parametric/hybrid CMS Combine datacards into runnable
//! [`crate::parametric::ParametricModel`] instances plus [`CompiledDiscreteSlot`] metadata
//! (`G2.04`–`G2.06`).

use std::collections::{BTreeSet, HashMap, HashSet};
use std::io::Read;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use crate::datacard::{matches as glob_matches, Datacard, ShapesLine};
use crate::formula::{CmpOp, Expr, LogicOp};
use crate::model::Model;
use crate::parametric::{
    BinnedParametricData, CountConstraint, MultiVarGaussianConstraint, ParamComponent,
    ParametricChannel, ParametricModel, UnbinnedDataset,
};
use crate::pdfs::{
    normalize_fft_bins, AddMode, AddPdf, Argus, Bernstein, BifurGauss, BreitWigner, BufferStrategy,
    Chebychev, CrystalBall, Dijet, DoubleCrystalBall, ExpPdf, Exponential,
    FastVerticalInterpHist2DPdf, FftConvPdf, Gamma, Gaussian, GenericArg, GenericPdf,
    HistInterpolation, HistPdf, HorizontalMorphTable, Johnson, Landau, Laurent, Lognormal, ModZPdf,
    Novosibirsk, ParamRef, ParametricHistPdf, ParametricShapeBinPdf, Pdf, Poisson, PowerLaw,
    PowerLawPdf, ProdFactor, ProdPdf, Spline1DCurve, SumExp, SumTwoExpPdf, Uniform, VarBinding,
    VerticalInterpPdf, VerticalMorphBin, Voigtian, DEFAULT_FFT_BINS,
};
use crate::workspace::declarative::load_workspace_any;
use crate::workspace::graph::{
    RooCatDef, RooDataHistDef, RooDataSetDef, RooFuncDef, RooModelConfigDef, RooPdfDef, RooVarDef,
    RooWorkspaceGraph, MAX_2D_TEMPLATE_BINS,
};
use crate::workspace::read_rooworkspace;

/// Sentinel threshold matching [`crate::workspace::graph`] / [`crate::workspace::declarative`]
/// unbounded RooRealVar range (`±1e30`).
const UNBOUNDED_SENTINEL: f64 = 1e29;

// =============================================================================
// 1. Public Output & Option Structs
// =============================================================================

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
        let mut m = self.model.clone();
        let mut owned = HashSet::new();
        for slot in &self.discrete_slots {
            for cand in &slot.candidates {
                for &p in &cand.own_params {
                    owned.insert(p);
                }
            }
        }
        m.constant.retain(|p| !owned.contains(p));
        m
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
        let mut m = self.model_with_unfrozen_discrete_params();
        m.discrete_indices.clear();

        for (slot, &chosen) in self.discrete_slots.iter().zip(indices.iter()) {
            let cand = slot.candidates.get(chosen).ok_or_else(|| {
                format!(
                    "discrete index {chosen} out of range for '{}' (has {} candidates)",
                    slot.index_name,
                    slot.candidates.len()
                )
            })?;
            let ch = m.channels.get_mut(slot.channel_idx).ok_or_else(|| {
                format!(
                    "discrete slot '{}' channel_idx {} out of range",
                    slot.index_name, slot.channel_idx
                )
            })?;
            let comps = match ch {
                ParametricChannel::Unbinned { components, .. }
                | ParametricChannel::BinnedParametric { components, .. } => components,
                ParametricChannel::BinnedTemplate { .. } => {
                    return Err(format!(
                        "discrete slot '{}' points to a BinnedTemplate channel",
                        slot.index_name
                    ));
                }
            };
            let comp = comps.get_mut(slot.component_idx).ok_or_else(|| {
                format!(
                    "discrete slot '{}' component_idx {} out of range",
                    slot.index_name, slot.component_idx
                )
            })?;
            comp.pdf = cand.pdf.clone();
            if let Some(yr) = &cand.yield_ref {
                comp.yield_ref = yr.clone();
            }
            m.discrete_indices.push((slot.index_name.clone(), chosen));

            for (k, other) in slot.candidates.iter().enumerate() {
                if k != chosen {
                    for &p in &other.own_params {
                        if !m.constant.contains(&p) {
                            m.constant.push(p);
                        }
                    }
                }
            }
        }
        Ok(m)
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

// =============================================================================
// 2. Top-Level Entry Points
// =============================================================================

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
    let vars = build_working_vars(graph, opts)?;
    let cats = build_working_cats(graph, opts)?;
    let mc = graph.default_model_config();

    let mc_has_valid_pdf = mc
        .and_then(|m| m.pdf.as_deref())
        .is_some_and(|p| graph.pdfs.contains_key(p));

    if require_model_config {
        let has_explicit_pdf = opts.pdf_name.is_some() || mc_has_valid_pdf;
        let has_explicit_data = opts.data_name.is_some() || mc.is_some();
        if !has_explicit_pdf || !has_explicit_data {
            let pdfs: Vec<&str> = graph.pdfs.keys().map(String::as_str).collect();
            let dsets: Vec<&str> = graph
                .datasets
                .keys()
                .chain(graph.data_hists.keys())
                .map(String::as_str)
                .collect();
            return Err(format!(
                "workspace '{}' has no ModelConfig and explicit pdf_name/data_name were not provided \
                 (available PDFs: {pdfs:?}; available datasets/data_hists: {dsets:?}); \
                 specify CompileOptions::pdf_name and CompileOptions::data_name or compile through a datacard",
                graph.name
            ));
        }
    }

    let top_pdf_name = select_top_pdf(graph, mc, opts)?;
    let selected_data = select_dataset(graph, mc, &top_pdf_name, opts)?;
    let selected_data_name = match &selected_data {
        SelectedData::Unbinned(ds) => ds.name.clone(),
        SelectedData::Binned(dh) => dh.name.clone(),
    };

    let mut ctx = LowerCtx::new(graph, &vars, &cats, mc, opts)?;

    // Record an explicit warning whenever heuristic PDF/dataset selection is used without ModelConfig (`EXT-19`).
    if mc.is_none() && (opts.pdf_name.is_none() || opts.data_name.is_none()) {
        let warn = format!(
            "workspace '{}' has no ModelConfig; heuristically selected PDF '{}' and dataset '{}' \
             (specify CompileOptions::pdf_name/data_name or use compile_workspace_strict to disable heuristic selection)",
            graph.name, top_pdf_name, selected_data_name
        );
        ctx.warnings.push(warn);
    }

    let top_obs_names: HashSet<String> = match &selected_data {
        SelectedData::Unbinned(ds) => ds.observables.iter().cloned().collect(),
        SelectedData::Binned(dh) => dh.observables.iter().cloned().collect(),
    };

    // Strip any top-level constraint factors (e.g. ProdPdf([sim_pdf, constr_1, ...])).
    let top_physics = ctx.strip_top_constraints(&top_pdf_name, &top_obs_names)?;

    match top_physics.as_slice() {
        [] => {
            return Err(format!(
                "top-level PDF '{top_pdf_name}' contains only constraint factors and no physics PDF"
            ));
        }
        [single] if matches!(graph.pdf(single), Some(RooPdfDef::Simultaneous { .. })) => {
            let Some(RooPdfDef::Simultaneous {
                index_cat,
                channel_pdfs,
            }) = graph.pdf(single)
            else {
                return Err(format!("internal error resolving Simultaneous '{single}'"));
            };
            ctx.compile_simultaneous(index_cat, channel_pdfs, &selected_data, &top_obs_names)?;
        }
        _ => {
            let ch_name = graph
                .pdfs
                .get(&top_pdf_name)
                .map(|_| top_pdf_name.clone())
                .unwrap_or_else(|| "ch0".to_string());
            ctx.compile_single_channel_factors(
                &ch_name,
                &top_physics,
                &selected_data,
                &top_obs_names,
            )?;
        }
    }

    ctx.finalize_pois()?;
    let (model, discrete_slots, mut warnings) = ctx.finish()?;
    let init_nll = model.nll(&model.initial);
    if !init_nll.is_finite() {
        let warn = format!(
            "compiled workspace '{}' (PDF '{}', dataset '{}') evaluates to non-finite initial NLL ({init_nll}); \
             verify PDF/dataset selection, observable bounds, or initial parameter values",
            graph.name, top_pdf_name, selected_data_name
        );
        warnings.push(warn);
    }
    Ok(CompiledWorkspace {
        model,
        discrete_slots,
        warnings,
    })
}

/// Auto-detect and compile a `.root` `RooWorkspace`, declarative `.toml`/`.json`/`.hs3` workspace,
/// or parametric/hybrid CMS Combine `.txt` datacard through one unified entry point.
pub fn load_and_compile(
    path: &Path,
    ws_name: Option<&str>,
    opts: &CompileOptions,
    log: &dyn Fn(&str),
) -> Result<CompiledWorkspace, String> {
    let ext = path
        .extension()
        .and_then(|s| s.to_str())
        .map(|s| s.to_ascii_lowercase());

    let compiled = match ext.as_deref() {
        Some("root") => {
            let graph = read_rooworkspace(path, ws_name)?;
            compile_workspace(&graph, opts)?
        }
        Some("toml") | Some("json") | Some("hs3") => {
            let graph = load_workspace_any(path, ws_name)?;
            compile_workspace(&graph, opts)?
        }
        Some("txt") | Some("card") | Some("datacard") => {
            let mass_str = format_mass_opt(opts.mass);
            compile_parametric_datacard(path, &mass_str, opts, log)?
        }
        _ => {
            // Inspect only the first 4 magic bytes before dispatching ROOT vs text (`WS-20`).
            let mut f = std::fs::File::open(path)
                .map_err(|e| format!("failed to open {}: {e}", path.display()))?;
            let mut magic = [0u8; 4];
            let mut got = 0usize;
            while got < 4 {
                match f.read(&mut magic[got..]) {
                    Ok(0) => break,
                    Ok(n) => got += n,
                    Err(e) => return Err(format!("failed to read {}: {e}", path.display())),
                }
            }
            drop(f);
            if got == 4 && &magic == b"root" {
                let graph = read_rooworkspace(path, ws_name)?;
                compile_workspace(&graph, opts)?
            } else {
                let raw = std::fs::read(path)
                    .map_err(|e| format!("failed to read {}: {e}", path.display()))?;
                let text = String::from_utf8(raw).map_err(|e| {
                    format!(
                        "{} is neither a ROOT file nor valid UTF-8 text: {e}",
                        path.display()
                    )
                })?;
                if looks_like_combine_datacard(&text) {
                    let mass_str = format_mass_opt(opts.mass);
                    compile_parametric_datacard(path, &mass_str, opts, log)?
                } else {
                    let graph = load_workspace_any(path, ws_name)?;
                    compile_workspace(&graph, opts)?
                }
            }
        }
    };

    // Surface all remaining non-fatal compile warnings through the caller's log callback (`WS-10`).
    for w in &compiled.warnings {
        log(&format!("warning: {w}"));
    }
    Ok(compiled)
}

fn format_mass_opt(mass: Option<f64>) -> String {
    match mass {
        Some(m) if m.is_finite() => {
            if (m - m.round()).abs() < 1e-12 {
                format!("{}", m.round() as i64)
            } else {
                format!("{m}")
            }
        }
        _ => "125".to_string(),
    }
}

fn looks_like_combine_datacard(text: &str) -> bool {
    let trimmed = text.trim_start();
    if trimmed.starts_with('{') || trimmed.starts_with('[') {
        return false;
    }
    let mut has_bin = false;
    let mut has_obs_or_rate = false;
    for raw in text.lines() {
        let line = raw.split('#').next().unwrap_or("").trim();
        let first = line.split_whitespace().next().unwrap_or("");
        if first == "imax" || first == "jmax" || first == "kmax" {
            return true;
        }
        if first == "bin" {
            has_bin = true;
        }
        if first == "observation" || first == "Observation" || first == "rate" {
            has_obs_or_rate = true;
        }
    }
    has_bin && has_obs_or_rate
}

// =============================================================================
// 3. Expression Lowering, Formula Rewriting & Asymmetric Log-Normal
// =============================================================================

/// A single binding slot inside a [`LoweredExpr`].
#[derive(Debug, Clone, PartialEq)]
enum LoweredBinding {
    Param(usize),
    Obs(usize),
    SubRef(ParamRef),
}

impl LoweredBinding {
    fn into_param_ref(self) -> ParamRef {
        match self {
            Self::Param(i) => ParamRef::Param(i),
            Self::Obs(oi) => ParamRef::Obs(oi),
            Self::SubRef(pr) => pr,
        }
    }
}

/// Intermediate lowered expression AST with deduplicated parameter/observable/sub-ref bindings.
#[derive(Debug, Clone)]
struct LoweredExpr {
    expr: Expr,
    bindings: Vec<LoweredBinding>,
}

impl LoweredExpr {
    fn constant(v: f64) -> Self {
        Self {
            expr: Expr::Number(v),
            bindings: Vec::new(),
        }
    }

    fn param(idx: usize) -> Self {
        Self {
            expr: Expr::Arg(0),
            bindings: vec![LoweredBinding::Param(idx)],
        }
    }

    fn obs(oi: usize) -> Self {
        Self {
            expr: Expr::Arg(0),
            bindings: vec![LoweredBinding::Obs(oi)],
        }
    }

    fn from_param_ref(pr: ParamRef) -> Self {
        match pr {
            ParamRef::Const(v) => Self::constant(v),
            ParamRef::Param(i) => Self::param(i),
            ParamRef::Obs(oi) => Self::obs(oi),
            ParamRef::Expr(e, idx) => Self {
                expr: e,
                bindings: idx.into_iter().map(LoweredBinding::Param).collect(),
            },
            ParamRef::MixedExpr(e, vb) => Self {
                expr: e,
                bindings: vb
                    .into_iter()
                    .map(|b| match b {
                        VarBinding::Param(i) => LoweredBinding::Param(i),
                        VarBinding::Obs(oi) => LoweredBinding::Obs(oi),
                    })
                    .collect(),
            },
            other => Self {
                expr: Expr::Arg(0),
                bindings: vec![LoweredBinding::SubRef(other)],
            },
        }
    }

    fn into_param_ref(self) -> ParamRef {
        let folded = fold_expr(self.expr);
        if let Expr::Number(v) = folded {
            return ParamRef::Const(v);
        }
        if let Expr::Arg(k) = folded {
            if let Some(b) = self.bindings.get(k) {
                return b.clone().into_param_ref();
            }
        }
        // Compact unused bindings so ParamRef only carries referenced slots.
        let mut used = Vec::new();
        collect_expr_args(&folded, &mut used);
        used.sort_unstable();
        used.dedup();
        if used.is_empty() {
            let val = folded.eval_value(&[]);
            return ParamRef::Const(val);
        }
        let mut remap = HashMap::with_capacity(used.len());
        let mut compact_bindings = Vec::with_capacity(used.len());
        for old_k in used {
            if let Some(b) = self.bindings.get(old_k) {
                let new_k = compact_bindings.len();
                remap.insert(old_k, new_k);
                compact_bindings.push(b.clone());
            }
        }
        let remapped = remap_expr_args(folded, &remap);
        if let Expr::Arg(0) = remapped {
            if compact_bindings.len() == 1 {
                return compact_bindings.remove(0).into_param_ref();
            }
        }
        if compact_bindings
            .iter()
            .all(|b| matches!(b, LoweredBinding::Param(_)))
        {
            let indices = compact_bindings
                .into_iter()
                .filter_map(|b| match b {
                    LoweredBinding::Param(i) => Some(i),
                    _ => None,
                })
                .collect();
            ParamRef::Expr(remapped, indices)
        } else if compact_bindings
            .iter()
            .all(|b| matches!(b, LoweredBinding::Param(_) | LoweredBinding::Obs(_)))
        {
            let vbs = compact_bindings
                .into_iter()
                .filter_map(|b| match b {
                    LoweredBinding::Param(i) => Some(VarBinding::Param(i)),
                    LoweredBinding::Obs(oi) => Some(VarBinding::Obs(oi)),
                    LoweredBinding::SubRef(_) => None,
                })
                .collect();
            ParamRef::MixedExpr(remapped, vbs)
        } else {
            let refs = compact_bindings
                .into_iter()
                .map(LoweredBinding::into_param_ref)
                .collect();
            ParamRef::CompositeExpr(remapped, refs)
        }
    }
}

fn collect_expr_args(e: &Expr, out: &mut Vec<usize>) {
    match e {
        Expr::Number(_) => {}
        Expr::Arg(i) => out.push(*i),
        Expr::Neg(a) | Expr::Not(a) => collect_expr_args(a, out),
        Expr::Binary(_, a, b) | Expr::Compare(_, a, b) | Expr::Logic(_, a, b) => {
            collect_expr_args(a, out);
            collect_expr_args(b, out);
        }
        Expr::Ternary(c, t, f) => {
            collect_expr_args(c, out);
            collect_expr_args(t, out);
            collect_expr_args(f, out);
        }
        Expr::Call(_, list) => {
            for item in list {
                collect_expr_args(item, out);
            }
        }
    }
}

fn remap_expr_args(e: Expr, remap: &HashMap<usize, usize>) -> Expr {
    match e {
        Expr::Number(v) => Expr::Number(v),
        Expr::Arg(i) => Expr::Arg(remap.get(&i).copied().unwrap_or(i)),
        Expr::Neg(a) => Expr::Neg(Box::new(remap_expr_args(*a, remap))),
        Expr::Not(a) => Expr::Not(Box::new(remap_expr_args(*a, remap))),
        Expr::Binary(op, a, b) => Expr::Binary(
            op,
            Box::new(remap_expr_args(*a, remap)),
            Box::new(remap_expr_args(*b, remap)),
        ),
        Expr::Compare(op, a, b) => Expr::Compare(
            op,
            Box::new(remap_expr_args(*a, remap)),
            Box::new(remap_expr_args(*b, remap)),
        ),
        Expr::Logic(op, a, b) => Expr::Logic(
            op,
            Box::new(remap_expr_args(*a, remap)),
            Box::new(remap_expr_args(*b, remap)),
        ),
        Expr::Ternary(c, t, f) => Expr::Ternary(
            Box::new(remap_expr_args(*c, remap)),
            Box::new(remap_expr_args(*t, remap)),
            Box::new(remap_expr_args(*f, remap)),
        ),
        Expr::Call(name, list) => Expr::Call(
            name,
            list.into_iter()
                .map(|x| remap_expr_args(x, remap))
                .collect(),
        ),
    }
}

/// Compose an outer [`Expr`] referencing `@0..@m` with lowered child expressions,
/// deduplicating shared bindings cleanly.
fn compose_expr(outer: Expr, children: Vec<LoweredExpr>) -> LoweredExpr {
    let mut bindings: Vec<LoweredBinding> = Vec::new();
    let mut remapped_children: Vec<Expr> = Vec::with_capacity(children.len());

    for child in children {
        let mut child_map = HashMap::with_capacity(child.bindings.len());
        for (old_k, b) in child.bindings.into_iter().enumerate() {
            let new_k = match bindings.iter().position(|existing| *existing == b) {
                Some(pos) => pos,
                None => {
                    let pos = bindings.len();
                    bindings.push(b);
                    pos
                }
            };
            child_map.insert(old_k, new_k);
        }
        remapped_children.push(remap_expr_args(child.expr, &child_map));
    }

    let expr = substitute_expr(outer, &remapped_children);
    LoweredExpr {
        expr: fold_expr(expr),
        bindings,
    }
}

fn substitute_expr(e: Expr, subs: &[Expr]) -> Expr {
    match e {
        Expr::Number(v) => Expr::Number(v),
        Expr::Arg(i) => subs.get(i).cloned().unwrap_or(Expr::Arg(i)),
        Expr::Neg(a) => Expr::Neg(Box::new(substitute_expr(*a, subs))),
        Expr::Not(a) => Expr::Not(Box::new(substitute_expr(*a, subs))),
        Expr::Binary(op, a, b) => Expr::Binary(
            op,
            Box::new(substitute_expr(*a, subs)),
            Box::new(substitute_expr(*b, subs)),
        ),
        Expr::Compare(op, a, b) => Expr::Compare(
            op,
            Box::new(substitute_expr(*a, subs)),
            Box::new(substitute_expr(*b, subs)),
        ),
        Expr::Logic(op, a, b) => Expr::Logic(
            op,
            Box::new(substitute_expr(*a, subs)),
            Box::new(substitute_expr(*b, subs)),
        ),
        Expr::Ternary(c, t, f) => Expr::Ternary(
            Box::new(substitute_expr(*c, subs)),
            Box::new(substitute_expr(*t, subs)),
            Box::new(substitute_expr(*f, subs)),
        ),
        Expr::Call(name, list) => Expr::Call(
            name,
            list.into_iter().map(|x| substitute_expr(x, subs)).collect(),
        ),
    }
}

/// Safe algebraic constant-folding (`1 * x -> x`, `0 + x -> x`, pure constant subtrees).
fn fold_expr(e: Expr) -> Expr {
    match e {
        Expr::Number(_) | Expr::Arg(_) => e,
        Expr::Neg(a) => match fold_expr(*a) {
            Expr::Number(v) => Expr::Number(-v),
            Expr::Neg(inner) => *inner,
            other => Expr::Neg(Box::new(other)),
        },
        Expr::Not(a) => match fold_expr(*a) {
            Expr::Number(v) => Expr::Number(if v == 0.0 { 1.0 } else { 0.0 }),
            other => Expr::Not(Box::new(other)),
        },
        Expr::Binary(op, a, b) => {
            let fa = fold_expr(*a);
            let fb = fold_expr(*b);
            if let (Expr::Number(x), Expr::Number(y)) = (&fa, &fb) {
                let val = match op {
                    '+' => x + y,
                    '-' => x - y,
                    '*' => x * y,
                    '/' => x / y,
                    '^' => x.powf(*y),
                    _ => f64::NAN,
                };
                if val.is_finite() {
                    return Expr::Number(val);
                }
            }
            match (op, &fa, &fb) {
                ('+', Expr::Number(x), _) if *x == 0.0 => fb,
                ('+', _, Expr::Number(y)) if *y == 0.0 => fa,
                ('-', _, Expr::Number(y)) if *y == 0.0 => fa,
                ('*', Expr::Number(x), _) if *x == 1.0 => fb,
                ('*', _, Expr::Number(y)) if *y == 1.0 => fa,
                ('/', _, Expr::Number(y)) if *y == 1.0 => fa,
                ('^', _, Expr::Number(y)) if *y == 1.0 => fa,
                _ => Expr::Binary(op, Box::new(fa), Box::new(fb)),
            }
        }
        Expr::Compare(op, a, b) => {
            let fa = fold_expr(*a);
            let fb = fold_expr(*b);
            if let (Expr::Number(x), Expr::Number(y)) = (&fa, &fb) {
                let cond = match op {
                    CmpOp::Lt => x < y,
                    CmpOp::Le => x <= y,
                    CmpOp::Gt => x > y,
                    CmpOp::Ge => x >= y,
                    CmpOp::Eq => x == y,
                    CmpOp::Ne => x != y,
                };
                return Expr::Number(if cond { 1.0 } else { 0.0 });
            }
            Expr::Compare(op, Box::new(fa), Box::new(fb))
        }
        Expr::Logic(op, a, b) => {
            let fa = fold_expr(*a);
            let fb = fold_expr(*b);
            if let (Expr::Number(x), Expr::Number(y)) = (&fa, &fb) {
                let cond = match op {
                    LogicOp::And => *x != 0.0 && *y != 0.0,
                    LogicOp::Or => *x != 0.0 || *y != 0.0,
                };
                return Expr::Number(if cond { 1.0 } else { 0.0 });
            }
            Expr::Logic(op, Box::new(fa), Box::new(fb))
        }
        Expr::Ternary(c, t, f) => {
            let fc = fold_expr(*c);
            let ft = fold_expr(*t);
            let ff = fold_expr(*f);
            if let Expr::Number(v) = fc {
                return if v != 0.0 { ft } else { ff };
            }
            Expr::Ternary(Box::new(fc), Box::new(ft), Box::new(ff))
        }
        Expr::Call(name, args) => {
            let folded: Vec<Expr> = args.into_iter().map(fold_expr).collect();
            if folded.iter().all(|a| matches!(a, Expr::Number(_))) {
                let test = Expr::Call(name.clone(), folded.clone());
                let val = test.eval_value(&[]);
                if val.is_finite() {
                    return Expr::Number(val);
                }
            }
            Expr::Call(name, folded)
        }
    }
}

fn lower_product(items: Vec<LoweredExpr>) -> LoweredExpr {
    let mut iter = items.into_iter();
    let Some(first) = iter.next() else {
        return LoweredExpr::constant(1.0);
    };
    let mut acc = first;
    for next in iter {
        acc = compose_expr(
            Expr::Binary('*', Box::new(Expr::Arg(0)), Box::new(Expr::Arg(1))),
            vec![acc, next],
        );
    }
    acc
}

fn lower_addition(items: Vec<LoweredExpr>) -> LoweredExpr {
    let mut iter = items.into_iter();
    let Some(first) = iter.next() else {
        return LoweredExpr::constant(0.0);
    };
    let mut acc = first;
    for next in iter {
        acc = compose_expr(
            Expr::Binary('+', Box::new(Expr::Arg(0)), Box::new(Expr::Arg(1))),
            vec![acc, next],
        );
    }
    acc
}

fn negate_param_ref(pr: ParamRef) -> ParamRef {
    match pr {
        ParamRef::Const(v) => ParamRef::Const(-v),
        ParamRef::Param(i) => ParamRef::Expr(Expr::Neg(Box::new(Expr::Arg(0))), vec![i]),
        ParamRef::Expr(e, idx) => ParamRef::Expr(fold_expr(Expr::Neg(Box::new(e))), idx),
        ParamRef::Obs(oi) => {
            ParamRef::MixedExpr(Expr::Neg(Box::new(Expr::Arg(0))), vec![VarBinding::Obs(oi)])
        }
        ParamRef::MixedExpr(e, b) => ParamRef::MixedExpr(fold_expr(Expr::Neg(Box::new(e))), b),
        other => ParamRef::CompositeExpr(Expr::Neg(Box::new(Expr::Arg(0))), vec![other]),
    }
}

/// Build the exact CMS Combine asymmetric log-normal exponent $f(\theta; \log\kappa_{\text{lo}}, \log\kappa_{\text{hi}})$
/// matching [`crate::model::LnNColumn::log_kappa`] (`CombineMathFuncs.h::logKappaForX`):
///
/// - `log_lo = -ln(kappa_down)` (so at `theta = -1`, `f = -log_lo = ln(kappa_down)`)
/// - `log_hi = +ln(kappa_up)` (so at `theta = +1`, `f = +log_hi = ln(kappa_up)`)
/// - For `|theta| >= 0.5`: `theta * log_hi` (`theta >= 0`) or `theta * log_lo` (`theta < 0`)
/// - For `|theta| < 0.5`: `theta * (avg + halfdiff * (3*(2*theta)^5 - 10*(2*theta)^3 + 15*(2*theta))/8)`
///
/// Returns an [`Expr`] in `@0 = theta`, `@1 = log_lo`, `@2 = log_hi`.
fn asym_log_kappa_template_expr() -> Expr {
    // Check symmetric simplification at call sites when log_lo == log_hi; here build general C^2 template.
    let theta = Expr::Arg(0);
    let log_lo = Expr::Arg(1);
    let log_hi = Expr::Arg(2);

    let avg = Expr::Binary(
        '*',
        Box::new(Expr::Number(0.5)),
        Box::new(Expr::Binary(
            '+',
            Box::new(log_hi.clone()),
            Box::new(log_lo.clone()),
        )),
    );
    let halfdiff = Expr::Binary(
        '*',
        Box::new(Expr::Number(0.5)),
        Box::new(Expr::Binary(
            '-',
            Box::new(log_hi.clone()),
            Box::new(log_lo.clone()),
        )),
    );

    // x = 2 * theta; h(x) = 0.125 * x * (x^2 * (3*x^2 - 10) + 15)
    let x = Expr::Binary('*', Box::new(Expr::Number(2.0)), Box::new(theta.clone()));
    let x2 = Expr::Binary('*', Box::new(x.clone()), Box::new(x.clone()));
    let inner_poly = Expr::Binary(
        '+',
        Box::new(Expr::Binary(
            '*',
            Box::new(x2.clone()),
            Box::new(Expr::Binary(
                '-',
                Box::new(Expr::Binary('*', Box::new(Expr::Number(3.0)), Box::new(x2))),
                Box::new(Expr::Number(10.0)),
            )),
        )),
        Box::new(Expr::Number(15.0)),
    );
    let h_x = Expr::Binary(
        '*',
        Box::new(Expr::Number(0.125)),
        Box::new(Expr::Binary('*', Box::new(x), Box::new(inner_poly))),
    );
    let smooth_branch = Expr::Binary(
        '*',
        Box::new(theta.clone()),
        Box::new(Expr::Binary(
            '+',
            Box::new(avg),
            Box::new(Expr::Binary('*', Box::new(halfdiff), Box::new(h_x))),
        )),
    );
    let hi_branch = Expr::Binary('*', Box::new(theta.clone()), Box::new(log_hi));
    let lo_branch = Expr::Binary('*', Box::new(theta.clone()), Box::new(log_lo));

    // theta >= 0.5 ? hi_branch : (theta <= -0.5 ? lo_branch : smooth_branch)
    let inner_tern = Expr::Ternary(
        Box::new(Expr::Compare(
            CmpOp::Le,
            Box::new(theta.clone()),
            Box::new(Expr::Number(-0.5)),
        )),
        Box::new(lo_branch),
        Box::new(smooth_branch),
    );
    Expr::Ternary(
        Box::new(Expr::Compare(
            CmpOp::Ge,
            Box::new(theta),
            Box::new(Expr::Number(0.5)),
        )),
        Box::new(hi_branch),
        Box::new(inner_tern),
    )
}

/// Build a [`LoweredExpr`] for `f(theta; log_lo, log_hi)` where `log_lo = -ln(kappa_down)` and
/// `log_hi = ln(kappa_up)`. Collapses to linear `theta * log_hi` when `log_lo == log_hi`.
fn lower_asym_log_kappa(
    theta: LoweredExpr,
    log_lo: LoweredExpr,
    log_hi: LoweredExpr,
) -> LoweredExpr {
    if let (Expr::Number(lo), Expr::Number(hi)) = (&log_lo.expr, &log_hi.expr) {
        if (lo - hi).abs() <= 1e-14 * lo.abs().max(hi.abs()).max(1.0) {
            return compose_expr(
                Expr::Binary('*', Box::new(Expr::Arg(0)), Box::new(Expr::Number(*hi))),
                vec![theta],
            );
        }
    }
    compose_expr(asym_log_kappa_template_expr(), vec![theta, log_lo, log_hi])
}

/// Rewrite a RooFit / `TFormula` expression string (`x[0]`, `@0`, named dependents, `TMath::Pi`,
/// `std::exp`, `fabs`, ...) into `crate::formula` positional `@k` syntax.
///
/// Any unknown standalone identifier that is not a known function name and exists in
/// `extra_known_names` is automatically appended to `dependents` so named formulas without explicit
/// `_actualVars` also resolve cleanly.
fn rewrite_roofit_formula(
    raw: &str,
    dependents: &mut Vec<String>,
    extra_known: &HashSet<String>,
) -> Result<String, String> {
    let bytes = raw.as_bytes();
    let n = bytes.len();
    let mut out = String::with_capacity(raw.len() + 16);
    let mut i = 0usize;

    while i < n {
        let c = bytes[i];

        // Numeric literal (including scientific notation like 1.5e-3 so `e` is not parsed as ident).
        if c.is_ascii_digit() || (c == b'.' && i + 1 < n && bytes[i + 1].is_ascii_digit()) {
            let start = i;
            while i < n && (bytes[i].is_ascii_digit() || bytes[i] == b'.') {
                i += 1;
            }
            if i < n && matches!(bytes[i], b'e' | b'E') {
                let mut j = i + 1;
                if j < n && matches!(bytes[j], b'+' | b'-') {
                    j += 1;
                }
                if j < n && bytes[j].is_ascii_digit() {
                    i = j;
                    while i < n && bytes[i].is_ascii_digit() {
                        i += 1;
                    }
                }
            }
            out.push_str(&raw[start..i]);
            continue;
        }

        // Positional `@k` token.
        if c == b'@' {
            let start = i;
            i += 1;
            while i < n && bytes[i].is_ascii_digit() {
                i += 1;
            }
            out.push_str(&raw[start..i]);
            continue;
        }

        // Identifier or namespace-qualified function (`TMath::Power`, `std::exp`, `x[0]`, named var).
        if c.is_ascii_alphabetic() || c == b'_' {
            let start = i;
            while i < n
                && (bytes[i].is_ascii_alphanumeric()
                    || bytes[i] == b'_'
                    || (bytes[i] == b':' && i + 1 < n && bytes[i + 1] == b':')
                    || (bytes[i] == b':' && i > start && bytes[i - 1] == b':'))
            {
                i += 1;
            }
            let ident = &raw[start..i];

            // Look ahead past spaces.
            let mut look = i;
            while look < n && bytes[look].is_ascii_whitespace() {
                look += 1;
            }

            // `x[k]` RooFit TFormula positional syntax.
            if ident == "x" && look < n && bytes[look] == b'[' {
                let mut j = look + 1;
                while j < n && bytes[j].is_ascii_whitespace() {
                    j += 1;
                }
                let d_start = j;
                while j < n && bytes[j].is_ascii_digit() {
                    j += 1;
                }
                let d_end = j;
                while j < n && bytes[j].is_ascii_whitespace() {
                    j += 1;
                }
                if d_end > d_start && j < n && bytes[j] == b']' {
                    out.push('@');
                    out.push_str(&raw[d_start..d_end]);
                    i = j + 1;
                    continue;
                }
            }

            let next_is_call = look < n && bytes[look] == b'(';
            if next_is_call {
                // Function call: normalize `std::` / `fabs` / `TMath::*`.
                let lowered = ident.to_ascii_lowercase();
                let stripped = lowered
                    .strip_prefix("std::")
                    .or_else(|| lowered.strip_prefix("tmath::"))
                    .unwrap_or(&lowered);
                match stripped {
                    "fabs" => out.push_str("abs"),
                    _ => out.push_str(stripped),
                }
                continue;
            }

            // Standalone identifier: check dependents first (so a variable literally named `pi` works).
            if let Some(pos) = dependents.iter().position(|d| d == ident) {
                out.push('@');
                out.push_str(&pos.to_string());
                continue;
            }

            // Built-in constants `TMath::Pi`, `M_PI`, `pi`.
            let lowered = ident.to_ascii_lowercase();
            if matches!(lowered.as_str(), "tmath::pi" | "m_pi" | "pi") {
                out.push_str("pi()");
                continue;
            }

            // Fallback: known workspace variable/function referenced by name without listing in dependents.
            if extra_known.contains(ident) {
                let pos = dependents.len();
                dependents.push(ident.to_string());
                out.push('@');
                out.push_str(&pos.to_string());
                continue;
            }

            return Err(format!(
                "formula '{raw}' references unknown identifier '{ident}' (not in dependents {:?})",
                dependents
            ));
        }

        // Everything else (operators, parentheses, commas, whitespace).
        let Some(ch) = raw[i..].chars().next() else {
            break;
        };
        out.push(ch);
        i += ch.len_utf8();
    }

    Ok(out)
}

// =============================================================================
// 4. Working Variables, Top-Level PDF & Dataset Selection
// =============================================================================

fn build_working_vars(
    graph: &RooWorkspaceGraph,
    opts: &CompileOptions,
) -> Result<HashMap<String, RooVarDef>, String> {
    let mut vars: HashMap<String, RooVarDef> = graph
        .variables
        .iter()
        .map(|(k, v)| (k.clone(), v.clone()))
        .collect();

    if let Some(snap_name) = &opts.apply_snapshot {
        let has_var_snap = graph.snapshots.contains_key(snap_name);
        let has_cat_snap = graph.snapshot_categories.contains_key(snap_name);
        if !has_var_snap && !has_cat_snap {
            let mut avail: BTreeSet<&str> = graph.snapshots.keys().map(String::as_str).collect();
            avail.extend(graph.snapshot_categories.keys().map(String::as_str));
            return Err(format!(
                "snapshot '{snap_name}' not found in workspace '{}' (available: {:?})",
                graph.name, avail
            ));
        }
        if let Some(snap) = graph.snapshot(snap_name) {
            for sv in snap {
                if let Some(entry) = vars.get_mut(&sv.name) {
                    entry.value = sv.value;
                    entry.error = sv.error;
                    entry.constant = sv.constant;
                    if sv.value < entry.min {
                        entry.min = sv.value;
                    }
                    if sv.value > entry.max {
                        entry.max = sv.value;
                    }
                } else {
                    vars.insert(sv.name.clone(), sv.clone());
                }
            }
        }
    }

    if let Some(mass) = opts.mass {
        if !mass.is_finite() {
            return Err(format!("CompileOptions::mass must be finite, got {mass}"));
        }
        if let Some(mh) = vars.get_mut("MH") {
            mh.value = mass;
            if mass < mh.min {
                mh.min = mass;
            }
            if mass > mh.max {
                mh.max = mass;
            }
        }
    }

    Ok(vars)
}

/// Build the working category map, applying any `RooCategory` states stored in `opts.apply_snapshot` (`WS-06`).
fn build_working_cats(
    graph: &RooWorkspaceGraph,
    opts: &CompileOptions,
) -> Result<HashMap<String, RooCatDef>, String> {
    let mut cats: HashMap<String, RooCatDef> = graph
        .categories
        .iter()
        .map(|(k, v)| (k.clone(), v.clone()))
        .collect();

    if let Some(snap_name) = &opts.apply_snapshot {
        if let Some(snap_cats) = graph.snapshot_cats(snap_name) {
            for sc in snap_cats {
                if let Some(entry) = cats.get_mut(&sc.name) {
                    if !entry.states.is_empty()
                        && !entry.states.iter().any(|(_, idx)| *idx == sc.index)
                    {
                        return Err(format!(
                            "snapshot '{snap_name}': category '{}' state index {} is not in live category states {:?}",
                            sc.name, sc.index, entry.states
                        ));
                    }
                    entry.index = sc.index;
                    if entry.states.is_empty() && !sc.states.is_empty() {
                        entry.states = sc.states.clone();
                    }
                } else {
                    cats.insert(sc.name.clone(), sc.clone());
                }
            }
        }
    }

    Ok(cats)
}

fn select_top_pdf(
    graph: &RooWorkspaceGraph,
    mc: Option<&RooModelConfigDef>,
    opts: &CompileOptions,
) -> Result<String, String> {
    if let Some(name) = &opts.pdf_name {
        if graph.pdfs.contains_key(name) {
            return Ok(name.clone());
        }
        let avail: Vec<&str> = graph.pdfs.keys().map(String::as_str).collect();
        return Err(format!(
            "requested pdf_name '{name}' not found in workspace '{}' (available PDFs: {:?})",
            graph.name, avail
        ));
    }

    if let Some(mc_pdf) = mc.and_then(|m| m.pdf.as_deref()) {
        if graph.pdfs.contains_key(mc_pdf) {
            return Ok(mc_pdf.to_string());
        }
    }

    if graph.pdfs.contains_key("model_s") {
        return Ok("model_s".to_string());
    }

    if graph.pdfs.is_empty() {
        return Err(format!("workspace '{}' contains no PDFs", graph.name));
    }
    if graph.pdfs.len() == 1 {
        if let Some(only) = graph.pdfs.keys().next() {
            return Ok(only.clone());
        }
    }

    // Identify root PDFs not referenced by any other PDF in the workspace.
    let mut referenced = HashSet::new();
    for def in graph.pdfs.values() {
        collect_child_pdf_names(def, &mut referenced);
    }
    let roots: Vec<&String> = graph
        .pdfs
        .keys()
        .filter(|name| !referenced.contains(name.as_str()))
        .collect();
    let pool: Vec<&String> = if roots.is_empty() {
        graph.pdfs.keys().collect()
    } else {
        roots
    };

    // Prefer Simultaneous > non-empty ProdPdf > extended AddPdf/RealSumPdf > AddPdf/RealSumPdf > ExtendPdf > any supported.
    let priority = |name: &str| -> u8 {
        match graph.pdfs.get(name) {
            Some(RooPdfDef::Simultaneous { .. }) => 0,
            Some(RooPdfDef::ProdPdf { pdfs, .. }) if !pdfs.is_empty() => 1,
            Some(
                RooPdfDef::AddPdf { extended: true, .. }
                | RooPdfDef::RealSumPdf { extended: true, .. },
            ) => 2,
            Some(RooPdfDef::AddPdf { .. } | RooPdfDef::RealSumPdf { .. }) => 3,
            Some(RooPdfDef::ExtendPdf { .. }) => 4,
            Some(RooPdfDef::Unsupported { .. }) => 9,
            Some(_) => 5,
            None => 10,
        }
    };

    let mut ranked: Vec<(u8, &String)> = pool.into_iter().map(|n| (priority(n), n)).collect();
    ranked.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(b.1)));
    ranked.first().map(|(_, n)| (*n).clone()).ok_or_else(|| {
        format!(
            "unable to select a top-level PDF in workspace '{}'",
            graph.name
        )
    })
}

fn collect_child_pdf_names(def: &RooPdfDef, out: &mut HashSet<String>) {
    match def {
        RooPdfDef::ParametricShapeBinPdf { pdf, .. } | RooPdfDef::ExtendPdf { pdf, .. } => {
            out.insert(pdf.clone());
        }
        RooPdfDef::AddPdf { pdfs, .. }
        | RooPdfDef::ProdPdf { pdfs, .. }
        | RooPdfDef::MultiPdf { pdfs, .. } => {
            for p in pdfs {
                out.insert(p.clone());
            }
        }
        RooPdfDef::RealSumPdf { funcs, .. } => {
            for f in funcs {
                out.insert(f.clone());
            }
        }
        RooPdfDef::Simultaneous { channel_pdfs, .. } => {
            for (_, p) in channel_pdfs {
                out.insert(p.clone());
            }
        }
        RooPdfDef::FftConv { pdf1, pdf2, .. } => {
            out.insert(pdf1.clone());
            out.insert(pdf2.clone());
        }
        RooPdfDef::FastVerticalInterpHistPdf2D { funcs, .. }
        | RooPdfDef::FastVerticalInterpHistPdf { funcs, .. }
        | RooPdfDef::VerticalInterpPdf { funcs, .. } => {
            for f in funcs {
                out.insert(f.clone());
            }
        }
        _ => {}
    }
}

#[derive(Debug, Clone, Copy)]
enum SelectedData<'a> {
    Unbinned(&'a RooDataSetDef),
    Binned(&'a RooDataHistDef),
}

fn select_dataset<'a>(
    graph: &'a RooWorkspaceGraph,
    mc: Option<&RooModelConfigDef>,
    top_pdf_name: &str,
    opts: &CompileOptions,
) -> Result<SelectedData<'a>, String> {
    if let Some(name) = &opts.data_name {
        if let Some(ds) = graph.dataset(name) {
            return Ok(SelectedData::Unbinned(ds));
        }
        if let Some(dh) = graph.datahist(name) {
            return Ok(SelectedData::Binned(dh));
        }
        let ds_names: Vec<&str> = graph.datasets.keys().map(String::as_str).collect();
        let dh_names: Vec<&str> = graph.data_hists.keys().map(String::as_str).collect();
        return Err(format!(
            "requested data_name '{name}' not found in workspace '{}' (datasets: {:?}, data_hists: {:?})",
            graph.name, ds_names, dh_names
        ));
    }

    for preferred in ["data_obs", "data"] {
        if let Some(ds) = graph.dataset(preferred) {
            return Ok(SelectedData::Unbinned(ds));
        }
        if let Some(dh) = graph.datahist(preferred) {
            return Ok(SelectedData::Binned(dh));
        }
    }

    if graph.datasets.len() == 1 && graph.data_hists.is_empty() {
        if let Some(ds) = graph.datasets.values().next() {
            return Ok(SelectedData::Unbinned(ds));
        }
    }
    if graph.datasets.is_empty() && graph.data_hists.len() == 1 {
        if let Some(dh) = graph.data_hists.values().next() {
            return Ok(SelectedData::Binned(dh));
        }
    }

    // Collect observables and index category needed by top_pdf_name to score candidates.
    let mut needed_obs = HashSet::new();
    let mut sim_cat: Option<String> = None;
    let mut visited = HashSet::new();
    collect_pdf_obs_candidates(
        graph,
        top_pdf_name,
        &mut needed_obs,
        &mut sim_cat,
        &mut visited,
    );
    if let Some(m) = mc {
        for o in &m.observables {
            if graph.variables.contains_key(o) && !m.global_observables.contains(o) {
                needed_obs.insert(o.clone());
            }
        }
    }

    // Embedded HistPdf / HistFunc data_hists should not beat real observed datasets.
    let mut embedded_hists = HashSet::new();
    for pdf in graph.pdfs.values() {
        if let RooPdfDef::HistPdf { data_hist, .. } = pdf {
            embedded_hists.insert(data_hist.as_str());
        }
    }
    for func in graph.functions.values() {
        if let RooFuncDef::HistFunc { data_hist, .. } = func {
            embedded_hists.insert(data_hist.as_str());
        }
    }

    let mut best_score: i32 = i32::MIN;
    let mut best: Option<(SelectedData<'a>, &str)> = None;

    for (name, ds) in &graph.datasets {
        let mut score = 100i32;
        if let Some(cat) = &sim_cat {
            if ds.cat_columns.iter().any(|(c, _)| c == cat) {
                score += 200;
            }
        }
        let ds_obs: HashSet<&str> = ds.observables.iter().map(String::as_str).collect();
        let covered = needed_obs
            .iter()
            .filter(|o| ds_obs.contains(o.as_str()))
            .count() as i32;
        score += covered * 40;
        if ds.weights.is_none() {
            score += 10;
        }
        if name.starts_with("data") {
            score += 5;
        }
        if score > best_score
            || (score == best_score && best.is_none_or(|(_, bn)| name.as_str() < bn))
        {
            best_score = score;
            best = Some((SelectedData::Unbinned(ds), name.as_str()));
        }
    }

    for (name, dh) in &graph.data_hists {
        let mut score = if embedded_hists.contains(name.as_str()) {
            0i32
        } else {
            50i32
        };
        let dh_obs: HashSet<&str> = dh.observables.iter().map(String::as_str).collect();
        let covered = needed_obs
            .iter()
            .filter(|o| dh_obs.contains(o.as_str()))
            .count() as i32;
        score += covered * 40;
        if name.starts_with("data") {
            score += 5;
        }
        if score > best_score
            || (score == best_score && best.is_none_or(|(_, bn)| name.as_str() < bn))
        {
            best_score = score;
            best = Some((SelectedData::Binned(dh), name.as_str()));
        }
    }

    best.map(|(d, _)| d).ok_or_else(|| {
        format!(
            "workspace '{}' contains no datasets or data_hists (specify CompileOptions::data_name)",
            graph.name
        )
    })
}

fn collect_pdf_obs_candidates(
    graph: &RooWorkspaceGraph,
    pdf_name: &str,
    obs: &mut HashSet<String>,
    sim_cat: &mut Option<String>,
    visited: &mut HashSet<String>,
) {
    if !visited.insert(pdf_name.to_string()) {
        return;
    }
    let Some(def) = graph.pdf(pdf_name) else {
        return;
    };
    match def {
        RooPdfDef::Gaussian { x, .. }
        | RooPdfDef::CrystalBall { x, .. }
        | RooPdfDef::DoubleCrystalBall { x, .. }
        | RooPdfDef::Voigtian { x, .. }
        | RooPdfDef::BreitWigner { x, .. }
        | RooPdfDef::Landau { x, .. }
        | RooPdfDef::Argus { x, .. }
        | RooPdfDef::Exponential { x, .. }
        | RooPdfDef::SumExp { x, .. }
        | RooPdfDef::PowerLaw { x, .. }
        | RooPdfDef::Laurent { x, .. }
        | RooPdfDef::Dijet { x, .. }
        | RooPdfDef::Bernstein { x, .. }
        | RooPdfDef::Chebychev { x, .. }
        | RooPdfDef::Polynomial { x, .. }
        | RooPdfDef::BifurGauss { x, .. }
        | RooPdfDef::Gamma { x, .. }
        | RooPdfDef::Poisson { x, .. }
        | RooPdfDef::ParametricHist { x, .. }
        | RooPdfDef::ModZ { x, .. }
        | RooPdfDef::SumTwoExp { x, .. }
        | RooPdfDef::Lognormal { x, .. }
        | RooPdfDef::Novosibirsk { x, .. }
        | RooPdfDef::Johnson { x, .. }
        | RooPdfDef::ExpPdf { x, .. }
        | RooPdfDef::PowerLawPdf { x, .. }
        | RooPdfDef::FastVerticalInterpHistPdf { x, .. } => {
            obs.insert(x.clone());
        }
        RooPdfDef::VerticalInterpPdf { funcs, .. } => {
            for f in funcs {
                collect_pdf_obs_candidates(graph, f, obs, sim_cat, visited);
            }
        }
        RooPdfDef::MultiVarGaussian { x, .. } => {
            for xi in x {
                obs.insert(xi.clone());
            }
        }
        RooPdfDef::FftConv {
            x,
            pdf1,
            pdf2,
            cache_obs,
            ..
        } => {
            obs.insert(x.clone());
            for c in cache_obs {
                obs.insert(c.clone());
            }
            collect_pdf_obs_candidates(graph, pdf1, obs, sim_cat, visited);
            collect_pdf_obs_candidates(graph, pdf2, obs, sim_cat, visited);
        }
        RooPdfDef::FastVerticalInterpHistPdf2D { x, y, .. } => {
            obs.insert(x.clone());
            obs.insert(y.clone());
        }
        RooPdfDef::GenericPdf { dependents, .. } => {
            for d in dependents {
                if graph.variables.contains_key(d) {
                    obs.insert(d.clone());
                }
            }
        }
        RooPdfDef::HistPdf { observables, .. } | RooPdfDef::Uniform { observables } => {
            for o in observables {
                obs.insert(o.clone());
            }
        }
        RooPdfDef::ParametricShapeBinPdf {
            pdf, observable, ..
        } => {
            obs.insert(observable.clone());
            collect_pdf_obs_candidates(graph, pdf, obs, sim_cat, visited);
        }
        RooPdfDef::ExtendPdf { pdf, .. } => {
            collect_pdf_obs_candidates(graph, pdf, obs, sim_cat, visited);
        }
        RooPdfDef::AddPdf { pdfs, .. }
        | RooPdfDef::ProdPdf { pdfs, .. }
        | RooPdfDef::MultiPdf { pdfs, .. } => {
            for p in pdfs {
                collect_pdf_obs_candidates(graph, p, obs, sim_cat, visited);
            }
        }
        RooPdfDef::RealSumPdf { funcs, .. } => {
            for f in funcs {
                if graph.pdfs.contains_key(f) {
                    collect_pdf_obs_candidates(graph, f, obs, sim_cat, visited);
                } else {
                    let all_vars: HashSet<String> = graph.variables.keys().cloned().collect();
                    let mut vf = HashSet::new();
                    collect_used_obs_in_real(graph, f, &all_vars, obs, &mut vf);
                }
            }
        }
        RooPdfDef::Simultaneous {
            index_cat,
            channel_pdfs,
        } => {
            if sim_cat.is_none() {
                *sim_cat = Some(index_cat.clone());
            }
            for (_, p) in channel_pdfs {
                collect_pdf_obs_candidates(graph, p, obs, sim_cat, visited);
            }
        }
        RooPdfDef::Unsupported { .. } => {}
    }
}

/// Collect all variable names from `candidate_obs` that are transitively referenced by `pdf_name`
/// (including inside PDF shape parameters, formulas, and conditional observables).
fn collect_used_observables(
    graph: &RooWorkspaceGraph,
    pdf_name: &str,
    candidate_obs: &HashSet<String>,
    out: &mut HashSet<String>,
    visited_pdfs: &mut HashSet<String>,
    visited_funcs: &mut HashSet<String>,
) {
    if !visited_pdfs.insert(pdf_name.to_string()) {
        return;
    }
    let Some(def) = graph.pdf(pdf_name) else {
        return;
    };
    let check_real = |name: &str, out: &mut HashSet<String>, vf: &mut HashSet<String>| {
        collect_used_obs_in_real(graph, name, candidate_obs, out, vf);
    };
    match def {
        RooPdfDef::Gaussian { x, mean, sigma } => {
            check_real(x, out, visited_funcs);
            check_real(mean, out, visited_funcs);
            check_real(sigma, out, visited_funcs);
        }
        RooPdfDef::CrystalBall {
            x,
            mean,
            sigma,
            alpha,
            n,
        } => {
            for s in [x, mean, sigma, alpha, n] {
                check_real(s, out, visited_funcs);
            }
        }
        RooPdfDef::DoubleCrystalBall {
            x,
            mean,
            sigma,
            sigma_r,
            alpha_l,
            n_l,
            alpha_r,
            n_r,
        } => {
            for s in [x, mean, sigma, alpha_l, n_l, alpha_r, n_r] {
                check_real(s, out, visited_funcs);
            }
            if let Some(sr) = sigma_r {
                check_real(sr, out, visited_funcs);
            }
        }
        RooPdfDef::Voigtian {
            x,
            mean,
            width,
            sigma,
        } => {
            for s in [x, mean, width, sigma] {
                check_real(s, out, visited_funcs);
            }
        }
        RooPdfDef::BreitWigner { x, mean, width } => {
            for s in [x, mean, width] {
                check_real(s, out, visited_funcs);
            }
        }
        RooPdfDef::Landau { x, mean, sigma } => {
            for s in [x, mean, sigma] {
                check_real(s, out, visited_funcs);
            }
        }
        RooPdfDef::Argus { x, m0, c, p } => {
            for s in [x, m0, c, p] {
                check_real(s, out, visited_funcs);
            }
        }
        RooPdfDef::Exponential { x, lambda, .. } => {
            check_real(x, out, visited_funcs);
            check_real(lambda, out, visited_funcs);
        }
        RooPdfDef::SumExp { x, terms } => {
            check_real(x, out, visited_funcs);
            for (c, l) in terms {
                check_real(c, out, visited_funcs);
                check_real(l, out, visited_funcs);
            }
        }
        RooPdfDef::PowerLaw { x, exponent } => {
            check_real(x, out, visited_funcs);
            check_real(exponent, out, visited_funcs);
        }
        RooPdfDef::Laurent { x, terms } => {
            check_real(x, out, visited_funcs);
            for (c, _) in terms {
                check_real(c, out, visited_funcs);
            }
        }
        RooPdfDef::Dijet { x, params, .. } => {
            check_real(x, out, visited_funcs);
            for p in params {
                check_real(p, out, visited_funcs);
            }
        }
        RooPdfDef::Bernstein { x, coeffs, .. }
        | RooPdfDef::Chebychev { x, coeffs }
        | RooPdfDef::Polynomial { x, coeffs, .. } => {
            check_real(x, out, visited_funcs);
            for c in coeffs {
                check_real(c, out, visited_funcs);
            }
        }
        RooPdfDef::GenericPdf { dependents, .. } => {
            for d in dependents {
                check_real(d, out, visited_funcs);
            }
        }
        RooPdfDef::HistPdf { observables, .. } => {
            for o in observables {
                if candidate_obs.contains(o) {
                    out.insert(o.clone());
                }
            }
        }
        RooPdfDef::ParametricShapeBinPdf {
            pdf, observable, ..
        } => {
            if candidate_obs.contains(observable) {
                out.insert(observable.clone());
            }
            collect_used_observables(graph, pdf, candidate_obs, out, visited_pdfs, visited_funcs);
        }
        RooPdfDef::ExtendPdf { pdf, norm, .. } => {
            check_real(norm, out, visited_funcs);
            collect_used_observables(graph, pdf, candidate_obs, out, visited_pdfs, visited_funcs);
        }
        RooPdfDef::AddPdf { pdfs, coeffs, .. } => {
            for c in coeffs {
                check_real(c, out, visited_funcs);
            }
            for p in pdfs {
                collect_used_observables(graph, p, candidate_obs, out, visited_pdfs, visited_funcs);
            }
        }
        RooPdfDef::ProdPdf {
            pdfs,
            conditional_obs,
        } => {
            for (_, cobs) in conditional_obs {
                for o in cobs {
                    if candidate_obs.contains(o) {
                        out.insert(o.clone());
                    }
                }
            }
            for p in pdfs {
                collect_used_observables(graph, p, candidate_obs, out, visited_pdfs, visited_funcs);
            }
        }
        RooPdfDef::Simultaneous { channel_pdfs, .. } => {
            for (_, p) in channel_pdfs {
                collect_used_observables(graph, p, candidate_obs, out, visited_pdfs, visited_funcs);
            }
        }
        RooPdfDef::MultiPdf { pdfs, .. } => {
            for p in pdfs {
                collect_used_observables(graph, p, candidate_obs, out, visited_pdfs, visited_funcs);
            }
        }
        RooPdfDef::BifurGauss {
            x,
            mean,
            sigma_l,
            sigma_r,
        } => {
            for s in [x, mean, sigma_l, sigma_r] {
                check_real(s, out, visited_funcs);
            }
        }
        RooPdfDef::Uniform { observables } => {
            for o in observables {
                check_real(o, out, visited_funcs);
            }
        }
        RooPdfDef::Gamma { x, gamma, beta, mu } => {
            for s in [x, gamma, beta, mu] {
                check_real(s, out, visited_funcs);
            }
        }
        RooPdfDef::Poisson { x, mean, .. } => {
            check_real(x, out, visited_funcs);
            check_real(mean, out, visited_funcs);
        }
        RooPdfDef::ParametricHist {
            x,
            pars,
            morph_coeffs,
            ..
        } => {
            check_real(x, out, visited_funcs);
            for p in pars {
                check_real(p, out, visited_funcs);
            }
            for m in morph_coeffs {
                check_real(m, out, visited_funcs);
            }
        }
        RooPdfDef::RealSumPdf { funcs, coeffs, .. } => {
            for c in coeffs {
                check_real(c, out, visited_funcs);
            }
            for f in funcs {
                if graph.pdfs.contains_key(f) {
                    collect_used_observables(
                        graph,
                        f,
                        candidate_obs,
                        out,
                        visited_pdfs,
                        visited_funcs,
                    );
                } else {
                    check_real(f, out, visited_funcs);
                }
            }
        }
        RooPdfDef::FftConv {
            x,
            pdf1,
            pdf2,
            cache_obs,
            ..
        } => {
            check_real(x, out, visited_funcs);
            for c in cache_obs {
                check_real(c, out, visited_funcs);
            }
            collect_used_observables(graph, pdf1, candidate_obs, out, visited_pdfs, visited_funcs);
            collect_used_observables(graph, pdf2, candidate_obs, out, visited_pdfs, visited_funcs);
        }
        RooPdfDef::FastVerticalInterpHistPdf2D {
            x, y, coefs, funcs, ..
        } => {
            check_real(x, out, visited_funcs);
            check_real(y, out, visited_funcs);
            for c in coefs {
                check_real(c, out, visited_funcs);
            }
            for f in funcs {
                collect_used_observables(graph, f, candidate_obs, out, visited_pdfs, visited_funcs);
            }
        }
        RooPdfDef::ModZ {
            x,
            a,
            b,
            c,
            m,
            w,
            bern_coeffs,
            ..
        } => {
            check_real(x, out, visited_funcs);
            check_real(a, out, visited_funcs);
            for opt in [b, c, m, w].into_iter().flatten() {
                check_real(opt, out, visited_funcs);
            }
            for bc in bern_coeffs {
                check_real(bc, out, visited_funcs);
            }
        }
        RooPdfDef::SumTwoExp {
            x, a1, a2, f, m, ..
        } => {
            for s in [x, a1, a2, f] {
                check_real(s, out, visited_funcs);
            }
            if let Some(mv) = m {
                check_real(mv, out, visited_funcs);
            }
        }
        RooPdfDef::Lognormal { x, m0, k, .. } => {
            for s in [x, m0, k] {
                check_real(s, out, visited_funcs);
            }
        }
        RooPdfDef::Novosibirsk {
            x,
            peak,
            width,
            tail,
        } => {
            for s in [x, peak, width, tail] {
                check_real(s, out, visited_funcs);
            }
        }
        RooPdfDef::Johnson {
            x,
            mu,
            lambda,
            gamma,
            delta,
            ..
        } => {
            for s in [x, mu, lambda, gamma, delta] {
                check_real(s, out, visited_funcs);
            }
        }
        RooPdfDef::ExpPdf { x, a1, m, .. } => {
            check_real(x, out, visited_funcs);
            check_real(a1, out, visited_funcs);
            if let Some(mv) = m {
                check_real(mv, out, visited_funcs);
            }
        }
        RooPdfDef::PowerLawPdf { x, exponent, m, .. } => {
            check_real(x, out, visited_funcs);
            check_real(exponent, out, visited_funcs);
            if let Some(mv) = m {
                check_real(mv, out, visited_funcs);
            }
        }
        RooPdfDef::FastVerticalInterpHistPdf {
            x, coefs, funcs, ..
        } => {
            check_real(x, out, visited_funcs);
            for c in coefs {
                check_real(c, out, visited_funcs);
            }
            for f in funcs {
                collect_used_observables(graph, f, candidate_obs, out, visited_pdfs, visited_funcs);
            }
        }
        RooPdfDef::VerticalInterpPdf { funcs, coefs, .. } => {
            for c in coefs {
                check_real(c, out, visited_funcs);
            }
            for f in funcs {
                collect_used_observables(graph, f, candidate_obs, out, visited_pdfs, visited_funcs);
            }
        }
        RooPdfDef::MultiVarGaussian { x, mu, .. } => {
            for s in x.iter().chain(mu.iter()) {
                check_real(s, out, visited_funcs);
            }
        }
        RooPdfDef::Unsupported { servers, .. } => {
            for s in servers {
                if candidate_obs.contains(s) {
                    out.insert(s.clone());
                }
            }
        }
    }
}

fn collect_used_obs_in_real(
    graph: &RooWorkspaceGraph,
    name: &str,
    candidate_obs: &HashSet<String>,
    out: &mut HashSet<String>,
    visited: &mut HashSet<String>,
) {
    if candidate_obs.contains(name) {
        out.insert(name.to_string());
        return;
    }
    if !visited.insert(name.to_string()) {
        return;
    }
    if let Some(func) = graph.func(name) {
        match func {
            RooFuncDef::Const(_) => {}
            RooFuncDef::Formula { dependents, .. } => {
                for d in dependents {
                    collect_used_obs_in_real(graph, d, candidate_obs, out, visited);
                }
            }
            RooFuncDef::Product(items)
            | RooFuncDef::Addition(items)
            | RooFuncDef::RecursiveFraction(items) => {
                for d in items {
                    collect_used_obs_in_real(graph, d, candidate_obs, out, visited);
                }
            }
            RooFuncDef::LinearVar { var, slope, offset } => {
                for d in [var, slope, offset] {
                    collect_used_obs_in_real(graph, d, candidate_obs, out, visited);
                }
            }
            RooFuncDef::ProcessNormalization {
                sym_log_kappas,
                asym_log_kappas,
                other_factors,
                ..
            } => {
                for (t, _) in sym_log_kappas {
                    collect_used_obs_in_real(graph, t, candidate_obs, out, visited);
                }
                for (t, _, _) in asym_log_kappas {
                    collect_used_obs_in_real(graph, t, candidate_obs, out, visited);
                }
                for o in other_factors {
                    collect_used_obs_in_real(graph, o, candidate_obs, out, visited);
                }
            }
            RooFuncDef::AsymPow {
                kappa_low,
                kappa_high,
                theta,
            } => {
                for d in [kappa_low, kappa_high, theta] {
                    collect_used_obs_in_real(graph, d, candidate_obs, out, visited);
                }
            }
            RooFuncDef::Spline1D { x, .. } => {
                collect_used_obs_in_real(graph, x, candidate_obs, out, visited);
            }
            RooFuncDef::HistFunc { observables, .. } => {
                for o in observables {
                    collect_used_obs_in_real(graph, o, candidate_obs, out, visited);
                }
            }
            RooFuncDef::CmsHistFunc { x, vmorphs, .. } => {
                collect_used_obs_in_real(graph, x, candidate_obs, out, visited);
                for m in vmorphs {
                    collect_used_obs_in_real(graph, m, candidate_obs, out, visited);
                }
            }
            RooFuncDef::CmsHistFuncWrapper { x, func, err, .. } => {
                for d in [x, func, err] {
                    collect_used_obs_in_real(graph, d, candidate_obs, out, visited);
                }
            }
            RooFuncDef::CmsHistErrorPropagator {
                x,
                funcs,
                coeffs,
                binpars,
                ..
            } => {
                collect_used_obs_in_real(graph, x, candidate_obs, out, visited);
                for d in funcs.iter().chain(coeffs.iter()).chain(binpars.iter()) {
                    collect_used_obs_in_real(graph, d, candidate_obs, out, visited);
                }
            }
            RooFuncDef::CmsHistSum {
                x,
                morphpars,
                coeffpars,
                binpars,
                ..
            } => {
                collect_used_obs_in_real(graph, x, candidate_obs, out, visited);
                for d in morphpars
                    .iter()
                    .chain(coeffpars.iter())
                    .chain(binpars.iter())
                {
                    collect_used_obs_in_real(graph, d, candidate_obs, out, visited);
                }
            }
            RooFuncDef::CmsHistHorizontalMorph {
                x, hmorph, vmorphs, ..
            } => {
                collect_used_obs_in_real(graph, x, candidate_obs, out, visited);
                collect_used_obs_in_real(graph, hmorph, candidate_obs, out, visited);
                for m in vmorphs {
                    collect_used_obs_in_real(graph, m, candidate_obs, out, visited);
                }
            }
            RooFuncDef::Unsupported { servers, .. } => {
                for s in servers {
                    if candidate_obs.contains(s) {
                        out.insert(s.clone());
                    }
                }
            }
        }
    } else if let Some(f) = graph.formula(name) {
        for d in &f.dependents {
            collect_used_obs_in_real(graph, d, candidate_obs, out, visited);
        }
    }
}

// =============================================================================
// 5. Core Graph Lowering Context
// =============================================================================

#[derive(Debug, Clone)]
struct ChannelObsContext {
    obs_map: HashMap<String, usize>,
    obs_bounds: Vec<(f64, f64)>,
}

#[derive(Debug, Clone)]
struct ExpandedMultiPdfBranch {
    name: String,
    pdf: Pdf,
    yield_ref: Option<ParamRef>,
    exact_penalty: f64,
    is_default: bool,
}

struct LowerCtx<'a> {
    graph: &'a RooWorkspaceGraph,
    vars: &'a HashMap<String, RooVarDef>,
    cats: &'a HashMap<String, RooCatDef>,
    model: ParametricModel,
    discrete_slots: Vec<CompiledDiscreteSlot>,
    warnings: Vec<String>,
    global_obs: HashSet<String>,
    declared_nuisances: HashSet<String>,
    requested_pois: Vec<String>,
    /// Names of all known symbols (variables + functions + formulas) for formula rewriting.
    known_symbols: HashSet<String>,
    /// Names of any symbol declared as an observable in the workspace (guarded out of cross-channel memoization).
    potential_obs: HashSet<String>,
    /// Node-name memoization cache for observable-independent `RooFuncDef`/`RooFormulaDef` nodes (`WS-20`).
    param_expr_cache: HashMap<String, LoweredExpr>,
    /// Tracks constraint PDF names already extracted so shared constraints are never duplicated.
    extracted_constraints: HashSet<String>,
    /// Tracks parameter indices that were explicitly `constant: true` in the source graph.
    originally_constant: HashSet<usize>,
}

impl<'a> LowerCtx<'a> {
    fn new(
        graph: &'a RooWorkspaceGraph,
        vars: &'a HashMap<String, RooVarDef>,
        cats: &'a HashMap<String, RooCatDef>,
        mc: Option<&RooModelConfigDef>,
        opts: &CompileOptions,
    ) -> Result<Self, String> {
        let mut global_obs = HashSet::new();
        let mut declared_nuisances = HashSet::new();

        if let Some(m) = mc {
            for g in &m.global_observables {
                global_obs.insert(g.clone());
            }
            for n in &m.nuisances {
                declared_nuisances.insert(n.clone());
            }
        }
        for set_name in ["globalObservables", "ModelConfig_GlobalObservables"] {
            if let Some(items) = graph.named_set(set_name) {
                for g in items {
                    global_obs.insert(g.clone());
                }
            }
        }
        for set_name in ["nuisances", "ModelConfig_NuisParams"] {
            if let Some(items) = graph.named_set(set_name) {
                for n in items {
                    declared_nuisances.insert(n.clone());
                }
            }
        }
        // Standard CMS Combine convention: `<nuis>_In` constant RooRealVar paired with `<nuis>`.
        for (name, var) in vars {
            if var.constant {
                if let Some(base) = name.strip_suffix("_In") {
                    if vars.contains_key(base) {
                        global_obs.insert(name.clone());
                        declared_nuisances.insert(base.to_string());
                    }
                }
            }
        }

        let requested_pois: Vec<String> = if let Some(pois) = &opts.pois {
            pois.clone()
        } else if let Some(m) = mc {
            if !m.pois.is_empty() {
                m.pois.clone()
            } else if vars.contains_key("r") {
                vec!["r".to_string()]
            } else {
                Vec::new()
            }
        } else if vars.contains_key("r") {
            vec!["r".to_string()]
        } else {
            Vec::new()
        };

        let mut known_symbols = HashSet::new();
        for k in vars.keys() {
            known_symbols.insert(k.clone());
        }
        for k in graph.functions.keys() {
            known_symbols.insert(k.clone());
        }
        for k in graph.formulas.keys() {
            known_symbols.insert(k.clone());
        }

        let mut potential_obs = HashSet::new();
        if let Some(m) = mc {
            for o in &m.observables {
                potential_obs.insert(o.clone());
            }
        }
        for set_name in ["observables", "ModelConfig_Observables"] {
            if let Some(items) = graph.named_set(set_name) {
                for o in items {
                    potential_obs.insert(o.clone());
                }
            }
        }
        for ds in graph.datasets.values() {
            for o in &ds.observables {
                potential_obs.insert(o.clone());
            }
        }
        for dh in graph.data_hists.values() {
            for o in &dh.observables {
                potential_obs.insert(o.clone());
            }
        }

        let mut model = ParametricModel::new();
        for (set_name, members) in &graph.named_sets {
            if let Some(grp) = set_name.strip_prefix("group_") {
                if !grp.is_empty() {
                    model.groups.push((grp.to_string(), members.clone()));
                }
            }
        }

        Ok(Self {
            graph,
            vars,
            cats,
            model,
            discrete_slots: Vec::new(),
            warnings: Vec::new(),
            global_obs,
            declared_nuisances,
            requested_pois,
            known_symbols,
            potential_obs,
            param_expr_cache: HashMap::new(),
            extracted_constraints: HashSet::new(),
            originally_constant: HashSet::new(),
        })
    }

    fn is_poi_name(&self, name: &str) -> bool {
        self.requested_pois.iter().any(|p| p == name)
    }

    /// Normalize RooFit's `±1e30` sentinel bounds to `±INFINITY` and validate/clamp initial value.
    fn var_initial_and_bounds(&mut self, var: &RooVarDef) -> (f64, (f64, f64)) {
        let lo = if !var.min.is_finite() || var.min <= -UNBOUNDED_SENTINEL {
            f64::NEG_INFINITY
        } else {
            var.min
        };
        let hi = if !var.max.is_finite() || var.max >= UNBOUNDED_SENTINEL {
            f64::INFINITY
        } else {
            var.max
        };
        let (lo, hi) = if lo <= hi { (lo, hi) } else { (hi, lo) };
        let val = if var.value.is_finite() {
            let clamped = var.value.clamp(lo, hi);
            if (clamped - var.value).abs() > 1e-12 {
                self.warnings.push(format!(
                    "variable '{}' initial value {} clamped to bounds [{lo}, {hi}] -> {clamped}",
                    var.name, var.value
                ));
            }
            clamped
        } else {
            0.0_f64.clamp(lo, hi)
        };
        (val, (lo, hi))
    }

    /// Ensure variable `name` exists as a parameter in `self.model` and return its global index.
    fn ensure_param(&mut self, name: &str) -> Result<usize, String> {
        if let Some(idx) = self.model.index(name) {
            return Ok(idx);
        }
        let var = self.vars.get(name).ok_or_else(|| {
            format!(
                "parameter '{name}' not found in workspace '{}'",
                self.graph.name
            )
        })?;
        let (val, bounds) = self.var_initial_and_bounds(var);
        let idx = self.model.add_param(name, val, bounds)?;
        if var.constant && !self.is_poi_name(name) {
            self.originally_constant.insert(idx);
            if !self.model.constant.contains(&idx) {
                self.model.constant.push(idx);
            }
        }
        Ok(idx)
    }

    /// Evaluate a constant numeric reference (constant `RooRealVar`, `RooFuncDef::Const`,
    /// constant expression, or literal number string).
    fn eval_const_ref(&self, name: &str, visiting: &mut Vec<String>) -> Result<f64, String> {
        if visiting.iter().any(|v| v == name) {
            let chain = visiting
                .iter()
                .cloned()
                .chain(std::iter::once(name.to_string()))
                .collect::<Vec<_>>()
                .join(" -> ");
            return Err(format!("cyclic constant reference detected: {chain}"));
        }
        if let Some(v) = self.vars.get(name) {
            return Ok(v.value);
        }
        if let Some(func) = self.graph.func(name) {
            visiting.push(name.to_string());
            let res = match func {
                RooFuncDef::Const(c) => Ok(*c),
                RooFuncDef::Product(items) => {
                    let mut prod = 1.0;
                    for item in items {
                        prod *= self.eval_const_ref(item, visiting)?;
                    }
                    Ok(prod)
                }
                RooFuncDef::Addition(items) => {
                    let mut sum = 0.0;
                    for item in items {
                        sum += self.eval_const_ref(item, visiting)?;
                    }
                    Ok(sum)
                }
                RooFuncDef::LinearVar { var, slope, offset } => {
                    let x = self.eval_const_ref(var, visiting)?;
                    let s = self.eval_const_ref(slope, visiting)?;
                    let o = self.eval_const_ref(offset, visiting)?;
                    Ok(s * x + o)
                }
                RooFuncDef::Formula {
                    expression,
                    dependents,
                } => {
                    let mut deps = dependents.clone();
                    let rewritten =
                        rewrite_roofit_formula(expression, &mut deps, &self.known_symbols)?;
                    let expr = crate::formula::parse(&rewritten)?;
                    expr.check()?;
                    let mut vals = Vec::with_capacity(deps.len());
                    for d in &deps {
                        vals.push(self.eval_const_ref(d, visiting)?);
                    }
                    Ok(expr.eval_value(&vals))
                }
                RooFuncDef::Spline1D {
                    x,
                    xs,
                    ys,
                    interp_type,
                } => {
                    let xv = self.eval_const_ref(x, visiting)?;
                    let curve = Spline1DCurve::new(xs, ys, interp_type)?;
                    Ok(curve.eval(xv))
                }
                RooFuncDef::Unsupported { class_name, .. } => Err(format!(
                    "unsupported RooFit function '{name}' of C++ class '{class_name}'"
                )),
                _ => Err(format!(
                    "expected constant value for '{name}', got non-constant function"
                )),
            };
            visiting.pop();
            return res;
        }
        if let Ok(num) = name.trim().parse::<f64>() {
            return Ok(num);
        }
        Err(format!(
            "cannot resolve constant '{name}' in workspace '{}'",
            self.graph.name
        ))
    }

    /// Recursively lower any `RooVarDef`, `RooFuncDef`, `RooFormulaDef`, or observable reference
    /// into a [`LoweredExpr`], detecting cyclic references cleanly and memoizing shared
    /// observable-independent nodes across channels (`WS-20`).
    fn resolve_to_expr(
        &mut self,
        name: &str,
        obs_ctx: &ChannelObsContext,
        visiting: &mut Vec<String>,
    ) -> Result<LoweredExpr, String> {
        let (expr, _) = self.resolve_to_expr_tracked(name, obs_ctx, visiting)?;
        Ok(expr)
    }

    fn resolve_to_expr_tracked(
        &mut self,
        name: &str,
        obs_ctx: &ChannelObsContext,
        visiting: &mut Vec<String>,
    ) -> Result<(LoweredExpr, bool), String> {
        if let Some(&oi) = obs_ctx.obs_map.get(name) {
            return Ok((LoweredExpr::obs(oi), true));
        }

        if visiting.iter().any(|v| v == name) {
            let chain = visiting
                .iter()
                .cloned()
                .chain(std::iter::once(name.to_string()))
                .collect::<Vec<_>>()
                .join(" -> ");
            return Err(format!(
                "cyclic function/formula reference detected: {chain}"
            ));
        }

        if let Some(var) = self.vars.get(name) {
            let is_pot_obs = self.potential_obs.contains(name);
            if var.constant && !self.is_poi_name(name) {
                return Ok((LoweredExpr::constant(var.value), is_pot_obs));
            }
            let idx = self.ensure_param(name)?;
            return Ok((LoweredExpr::param(idx), is_pot_obs));
        }

        if let Some(cached) = self.param_expr_cache.get(name) {
            return Ok((cached.clone(), false));
        }

        if let Some(func) = self.graph.func(name) {
            visiting.push(name.to_string());
            let res = self.lower_func_def(name, func, obs_ctx, visiting);
            visiting.pop();
            let (expr, used_obs) = res?;
            if !used_obs {
                self.param_expr_cache.insert(name.to_string(), expr.clone());
            }
            return Ok((expr, used_obs));
        }

        if let Some(fdef) = self.graph.formula(name) {
            visiting.push(name.to_string());
            let res = self.lower_formula_expr(
                name,
                &fdef.expression,
                &fdef.dependents,
                obs_ctx,
                visiting,
            );
            visiting.pop();
            let (expr, used_obs) = res?;
            if !used_obs {
                self.param_expr_cache.insert(name.to_string(), expr.clone());
            }
            return Ok((expr, used_obs));
        }

        if let Ok(num) = name.trim().parse::<f64>() {
            return Ok((LoweredExpr::constant(num), false));
        }

        Err(format!(
            "unresolved variable or function '{name}' in workspace '{}'",
            self.graph.name
        ))
    }

    fn resolve_param_ref(
        &mut self,
        name: &str,
        obs_ctx: &ChannelObsContext,
        visiting: &mut Vec<String>,
    ) -> Result<ParamRef, String> {
        Ok(self
            .resolve_to_expr(name, obs_ctx, visiting)?
            .into_param_ref())
    }

    fn lower_func_def(
        &mut self,
        name: &str,
        func: &RooFuncDef,
        obs_ctx: &ChannelObsContext,
        visiting: &mut Vec<String>,
    ) -> Result<(LoweredExpr, bool), String> {
        match func {
            RooFuncDef::Const(v) => Ok((LoweredExpr::constant(*v), false)),
            RooFuncDef::Formula {
                expression,
                dependents,
            } => self.lower_formula_expr(name, expression, dependents, obs_ctx, visiting),
            RooFuncDef::Product(factors) => {
                let mut lowered = Vec::with_capacity(factors.len());
                let mut used_obs = false;
                for f in factors {
                    let (e, u) = self.resolve_to_expr_tracked(f, obs_ctx, visiting)?;
                    used_obs |= u;
                    lowered.push(e);
                }
                Ok((lower_product(lowered), used_obs))
            }
            RooFuncDef::Addition(terms) => {
                let mut lowered = Vec::with_capacity(terms.len());
                let mut used_obs = false;
                for t in terms {
                    let (e, u) = self.resolve_to_expr_tracked(t, obs_ctx, visiting)?;
                    used_obs |= u;
                    lowered.push(e);
                }
                Ok((lower_addition(lowered), used_obs))
            }
            RooFuncDef::LinearVar { var, slope, offset } => {
                let (v, u1) = self.resolve_to_expr_tracked(var, obs_ctx, visiting)?;
                let (s, u2) = self.resolve_to_expr_tracked(slope, obs_ctx, visiting)?;
                let (o, u3) = self.resolve_to_expr_tracked(offset, obs_ctx, visiting)?;
                Ok((
                    compose_expr(
                        Expr::Binary(
                            '+',
                            Box::new(Expr::Binary(
                                '*',
                                Box::new(Expr::Arg(0)),
                                Box::new(Expr::Arg(1)),
                            )),
                            Box::new(Expr::Arg(2)),
                        ),
                        vec![s, v, o],
                    ),
                    u1 || u2 || u3,
                ))
            }
            RooFuncDef::RecursiveFraction(items) => {
                // RooRecursiveFraction::evaluate() = items[0] * prod_{j >= 1} (1 - items[j]).
                let Some((first, rest)) = items.split_first() else {
                    return Ok((LoweredExpr::constant(1.0), false));
                };
                let mut factors = Vec::with_capacity(items.len());
                let (first_e, mut used_obs) =
                    self.resolve_to_expr_tracked(first, obs_ctx, visiting)?;
                factors.push(first_e);
                for item in rest {
                    let (sub, u) = self.resolve_to_expr_tracked(item, obs_ctx, visiting)?;
                    used_obs |= u;
                    let one_minus = compose_expr(
                        Expr::Binary('-', Box::new(Expr::Number(1.0)), Box::new(Expr::Arg(0))),
                        vec![sub],
                    );
                    factors.push(one_minus);
                }
                Ok((lower_product(factors), used_obs))
            }
            RooFuncDef::ProcessNormalization {
                nominal,
                sym_log_kappas,
                asym_log_kappas,
                other_factors,
            } => {
                let mut exp_terms: Vec<LoweredExpr> = Vec::new();
                let mut used_obs = false;
                for (theta_name, log_k) in sym_log_kappas {
                    if *log_k == 0.0 {
                        continue;
                    }
                    let (theta, u) = self.resolve_to_expr_tracked(theta_name, obs_ctx, visiting)?;
                    used_obs |= u;
                    exp_terms.push(compose_expr(
                        Expr::Binary('*', Box::new(Expr::Number(*log_k)), Box::new(Expr::Arg(0))),
                        vec![theta],
                    ));
                }
                for (theta_name, raw_log_lo, raw_log_hi) in asym_log_kappas {
                    // ProcessNormalization stores raw_log_lo = ln(kappa_down) (negative for kappa_down < 1)
                    // and raw_log_hi = ln(kappa_up); Combine's logKappaForX uses log_lo = -ln(kappa_down).
                    let (theta, u) = self.resolve_to_expr_tracked(theta_name, obs_ctx, visiting)?;
                    used_obs |= u;
                    let log_lo = LoweredExpr::constant(-*raw_log_lo);
                    let log_hi = LoweredExpr::constant(*raw_log_hi);
                    exp_terms.push(lower_asym_log_kappa(theta, log_lo, log_hi));
                }

                let mut prod_factors = Vec::new();
                if (*nominal - 1.0).abs() > 0.0
                    || (exp_terms.is_empty() && other_factors.is_empty())
                {
                    prod_factors.push(LoweredExpr::constant(*nominal));
                }
                if !exp_terms.is_empty() {
                    let sum_exp = lower_addition(exp_terms);
                    let exp_node = compose_expr(
                        Expr::Call("exp".to_string(), vec![Expr::Arg(0)]),
                        vec![sum_exp],
                    );
                    prod_factors.push(exp_node);
                }
                for other in other_factors {
                    let (e, u) = self.resolve_to_expr_tracked(other, obs_ctx, visiting)?;
                    used_obs |= u;
                    prod_factors.push(e);
                }
                Ok((lower_product(prod_factors), used_obs))
            }
            RooFuncDef::AsymPow {
                kappa_low,
                kappa_high,
                theta,
            } => {
                let (th, u1) = self.resolve_to_expr_tracked(theta, obs_ctx, visiting)?;
                let (kl, u2) = self.resolve_to_expr_tracked(kappa_low, obs_ctx, visiting)?;
                let (kh, u3) = self.resolve_to_expr_tracked(kappa_high, obs_ctx, visiting)?;
                let log_lo = compose_expr(
                    Expr::Neg(Box::new(Expr::Call("log".to_string(), vec![Expr::Arg(0)]))),
                    vec![kl],
                );
                let log_hi =
                    compose_expr(Expr::Call("log".to_string(), vec![Expr::Arg(0)]), vec![kh]);
                let exponent = lower_asym_log_kappa(th, log_lo, log_hi);
                Ok((
                    compose_expr(
                        Expr::Call("exp".to_string(), vec![Expr::Arg(0)]),
                        vec![exponent],
                    ),
                    u1 || u2 || u3,
                ))
            }
            RooFuncDef::Spline1D {
                x,
                xs,
                ys,
                interp_type,
            } => {
                let curve = Spline1DCurve::new(xs, ys, interp_type)
                    .map_err(|e| format!("RooSpline1D '{name}': {e}"))?;
                let (x_expr, used_obs) = self.resolve_to_expr_tracked(x, obs_ctx, visiting)?;
                let arg = x_expr.into_param_ref();
                if let ParamRef::Const(xv) = arg {
                    Ok((LoweredExpr::constant(curve.eval(xv)), used_obs))
                } else {
                    Ok((
                        LoweredExpr::from_param_ref(ParamRef::Spline1D(
                            Box::new(curve),
                            Box::new(arg),
                        )),
                        used_obs,
                    ))
                }
            }
            RooFuncDef::HistFunc {
                observables,
                data_hist,
                interpolation_order,
                ..
            } => {
                if *interpolation_order < 0 {
                    return Err(format!(
                        "RooHistFunc '{name}' has invalid negative interpolation_order={interpolation_order}"
                    ));
                }
                if observables.len() != 1 {
                    return Err(format!(
                        "RooHistFunc '{name}' has {} observables; only 1D scalar HistFunc is supported",
                        observables.len()
                    ));
                }
                let dh = self.graph.datahist(data_hist).ok_or_else(|| {
                    format!("RooHistFunc '{name}' references missing RooDataHist '{data_hist}'")
                })?;
                let edges = dh.bin_edges.first().ok_or_else(|| {
                    format!("RooHistFunc '{name}' RooDataHist '{data_hist}' has no bin edges")
                })?;
                if dh.weights.is_empty() || edges.len() != dh.weights.len() + 1 {
                    return Err(format!(
                        "RooHistFunc '{name}' has inconsistent bin_edges ({}) / weights ({})",
                        edges.len(),
                        dh.weights.len()
                    ));
                }
                let (x_expr, used_obs) =
                    self.resolve_to_expr_tracked(&observables[0], obs_ctx, visiting)?;
                if let Expr::Number(xv) = x_expr.expr {
                    let val = if *interpolation_order == 0 {
                        lookup_hist_bin_value(edges, &dh.weights, xv)
                    } else {
                        let contents: Vec<f64> = dh
                            .weights
                            .iter()
                            .zip(edges.windows(2))
                            .map(|(&w, ab)| w * (ab[1] - ab[0]))
                            .collect();
                        let interp = if *interpolation_order == 1 {
                            HistInterpolation::Linear
                        } else {
                            HistInterpolation::Polynomial(*interpolation_order as usize)
                        };
                        let hp = HistPdf {
                            obs_idx: 0,
                            bin_edges: edges.clone(),
                            bin_contents: contents,
                            interpolation: interp,
                        };
                        hp.eval_unnorm_scalar(xv)
                    };
                    return Ok((LoweredExpr::constant(val), used_obs));
                }
                if *interpolation_order >= 1 {
                    let centers: Vec<f64> = edges.windows(2).map(|w| 0.5 * (w[0] + w[1])).collect();
                    let curve_algo = if *interpolation_order == 1 {
                        "LINEAR"
                    } else {
                        "CSPLINE"
                    };
                    let curve = Spline1DCurve::new(&centers, &dh.weights, curve_algo)
                        .map_err(|e| format!("RooHistFunc '{name}': {e}"))?;
                    let arg = x_expr.into_param_ref();
                    return Ok((
                        LoweredExpr::from_param_ref(ParamRef::Spline1D(
                            Box::new(curve),
                            Box::new(arg),
                        )),
                        used_obs,
                    ));
                }
                if dh.weights.len() > 128 {
                    return Err(format!(
                        "scalar RooHistFunc '{name}' has {} bins (> 128); wrap large histograms inside RooRealSumPdf or RooHistPdf",
                        dh.weights.len()
                    ));
                }
                let tree = build_piecewise_const_expr(edges, &dh.weights);
                Ok((compose_expr(tree, vec![x_expr]), used_obs))
            }
            RooFuncDef::CmsHistFunc { .. }
            | RooFuncDef::CmsHistFuncWrapper { .. }
            | RooFuncDef::CmsHistErrorPropagator { .. }
            | RooFuncDef::CmsHistSum { .. }
            | RooFuncDef::CmsHistHorizontalMorph { .. } => Err(format!(
                "binned template function '{name}' must be used inside a RooRealSumPdf"
            )),
            RooFuncDef::Unsupported {
                class_name,
                servers,
            } => Err(format!(
                "unsupported RooFit function '{name}' of C++ class '{class_name}' (servers: {:?})",
                servers
            )),
        }
    }

    fn lower_formula_expr(
        &mut self,
        name: &str,
        expression: &str,
        dependents: &[String],
        obs_ctx: &ChannelObsContext,
        visiting: &mut Vec<String>,
    ) -> Result<(LoweredExpr, bool), String> {
        let mut eff_deps = dependents.to_vec();
        let mut known = self.known_symbols.clone();
        for o in obs_ctx.obs_map.keys() {
            known.insert(o.clone());
        }
        let rewritten = rewrite_roofit_formula(expression, &mut eff_deps, &known)
            .map_err(|e| format!("formula '{name}': {e}"))?;
        let parsed = crate::formula::parse(&rewritten)
            .map_err(|e| format!("formula '{name}' ('{expression}' -> '{rewritten}'): {e}"))?;
        parsed
            .check()
            .map_err(|e| format!("formula '{name}' ('{expression}'): {e}"))?;
        if let Some(max_a) = parsed.max_arg() {
            if max_a >= eff_deps.len() {
                return Err(format!(
                    "formula '{name}' references @{max_a} but only {} dependents exist ({:?})",
                    eff_deps.len(),
                    eff_deps
                ));
            }
        }
        let mut child_exprs = Vec::with_capacity(eff_deps.len());
        let mut used_obs = false;
        for dep in &eff_deps {
            let (e, u) = self.resolve_to_expr_tracked(dep, obs_ctx, visiting)?;
            used_obs |= u;
            child_exprs.push(e);
        }
        Ok((compose_expr(parsed, child_exprs), used_obs))
    }

    // -------------------------------------------------------------------------
    // Constraint Detection & Extraction
    // -------------------------------------------------------------------------

    /// Walk a top-level PDF (which may be a `RooProdPdf`), stripping out constraint factors and
    /// empty `ProdPdf`s, returning the remaining physics PDF names.
    fn strip_top_constraints(
        &mut self,
        pdf_name: &str,
        physics_obs: &HashSet<String>,
    ) -> Result<Vec<String>, String> {
        let mut remaining = Vec::new();
        let mut visiting = Vec::new();
        self.collect_non_constraint_factors(pdf_name, physics_obs, &mut remaining, &mut visiting)?;
        Ok(remaining)
    }

    fn collect_non_constraint_factors(
        &mut self,
        pdf_name: &str,
        physics_obs: &HashSet<String>,
        remaining: &mut Vec<String>,
        visiting: &mut Vec<String>,
    ) -> Result<(), String> {
        if visiting.iter().any(|v| v == pdf_name) {
            return Err(format!("cyclic PDF reference detected at '{pdf_name}'"));
        }
        let Some(def) = self.graph.pdf(pdf_name) else {
            return Err(format!(
                "PDF '{pdf_name}' not found in workspace '{}'",
                self.graph.name
            ));
        };

        if let RooPdfDef::ProdPdf {
            pdfs,
            conditional_obs,
        } = def
        {
            if pdfs.is_empty() {
                // Combine's empty `pdfbins_bin<ch>` ProdPdf is an identity factor (1.0).
                return Ok(());
            }
            if conditional_obs.is_empty() {
                visiting.push(pdf_name.to_string());
                for child in pdfs {
                    self.collect_non_constraint_factors(child, physics_obs, remaining, visiting)?;
                }
                visiting.pop();
                return Ok(());
            }
            // Conditional ProdPdf: check if any non-conditional child is a constraint.
            let cond_names: HashSet<&str> =
                conditional_obs.iter().map(|(n, _)| n.as_str()).collect();
            let mut has_constraint = false;
            for child in pdfs {
                if !cond_names.contains(child.as_str())
                    && self.is_constraint_pdf(child, physics_obs)
                {
                    has_constraint = true;
                    break;
                }
            }
            if !has_constraint {
                remaining.push(pdf_name.to_string());
                return Ok(());
            }
            // Otherwise leave the ProdPdf intact and strip non-conditional constraints when lowering ProdPdf.
            remaining.push(pdf_name.to_string());
            return Ok(());
        }

        if self.is_constraint_pdf(pdf_name, physics_obs) {
            self.extract_constraint_pdf(pdf_name)?;
            return Ok(());
        }

        remaining.push(pdf_name.to_string());
        Ok(())
    }

    fn pdf_touches_physics_obs(&self, pdf_name: &str, physics_obs: &HashSet<String>) -> bool {
        let mut used = HashSet::new();
        let mut vp = HashSet::new();
        let mut vf = HashSet::new();
        collect_used_observables(
            self.graph,
            pdf_name,
            physics_obs,
            &mut used,
            &mut vp,
            &mut vf,
        );
        !used.is_empty()
    }

    fn is_constraint_pdf(&self, pdf_name: &str, physics_obs: &HashSet<String>) -> bool {
        let Some(def) = self.graph.pdf(pdf_name) else {
            return false;
        };
        if self.pdf_touches_physics_obs(pdf_name, physics_obs) {
            return false;
        }
        match def {
            RooPdfDef::ProdPdf { pdfs, .. } => {
                pdfs.is_empty() || pdfs.iter().all(|p| self.is_constraint_pdf(p, physics_obs))
            }
            RooPdfDef::Gaussian { x, mean, .. } | RooPdfDef::BifurGauss { x, mean, .. } => {
                let x_is_gobs = self.global_obs.contains(x) || self.is_constant_symbol(x);
                let m_is_gobs = self.global_obs.contains(mean) || self.is_constant_symbol(mean);
                let x_is_nuis = self.declared_nuisances.contains(x);
                let m_is_nuis = self.declared_nuisances.contains(mean);
                x_is_gobs || m_is_gobs || x_is_nuis || m_is_nuis
            }
            RooPdfDef::Poisson { x, mean, .. } => {
                let x_is_gobs = self.global_obs.contains(x) || self.is_constant_symbol(x);
                let m_is_gobs = self.global_obs.contains(mean) || self.is_constant_symbol(mean);
                let x_is_nuis = self.declared_nuisances.contains(x);
                let m_is_nuis = self.declared_nuisances.contains(mean);
                x_is_gobs || m_is_gobs || x_is_nuis || m_is_nuis
            }
            RooPdfDef::Gamma { x, gamma, beta, mu } => [x, gamma, beta, mu].iter().any(|s| {
                self.global_obs.contains(s.as_str())
                    || self.declared_nuisances.contains(s.as_str())
                    || self.is_constant_symbol(s)
            }),
            RooPdfDef::Uniform { observables } => {
                !observables.is_empty() && observables.iter().all(|o| self.vars.contains_key(o))
            }
            RooPdfDef::MultiVarGaussian { x, mu, .. } => {
                !x.is_empty()
                    && x.len() == mu.len()
                    && x.iter().chain(mu.iter()).any(|s| {
                        self.global_obs.contains(s.as_str())
                            || self.declared_nuisances.contains(s.as_str())
                            || self.is_constant_symbol(s)
                            || self.vars.contains_key(s)
                    })
            }
            RooPdfDef::Unsupported {
                class_name,
                servers,
            } if class_name == "RooPoisson" && servers.len() == 2 => {
                servers.iter().any(|s| self.global_obs.contains(s))
            }
            _ => false,
        }
    }

    fn is_constant_symbol(&self, name: &str) -> bool {
        if let Some(v) = self.vars.get(name) {
            return v.constant;
        }
        matches!(self.graph.func(name), Some(RooFuncDef::Const(_)))
    }

    fn extract_constraint_pdf(&mut self, pdf_name: &str) -> Result<(), String> {
        if !self.extracted_constraints.insert(pdf_name.to_string()) {
            return Ok(());
        }
        let Some(def) = self.graph.pdf(pdf_name) else {
            return Ok(());
        };
        match def {
            RooPdfDef::ProdPdf { pdfs, .. } => {
                for p in pdfs {
                    self.extract_constraint_pdf(p)?;
                }
                Ok(())
            }
            RooPdfDef::Gaussian { x, mean, sigma } => {
                let mut v = Vec::new();
                let sigma_val = self.eval_const_ref(sigma, &mut v)?;
                if !sigma_val.is_finite() || sigma_val <= 0.0 {
                    return Err(format!(
                        "Gaussian constraint '{pdf_name}' has invalid sigma {sigma_val}"
                    ));
                }
                // Identify which side is the global observable / constant center and which is the constrained parameter.
                let x_is_gobs = self.global_obs.contains(x)
                    || (self.is_constant_symbol(x) && !self.is_constant_symbol(mean));
                let (param_side, center_side) = if x_is_gobs {
                    (mean.as_str(), x.as_str())
                } else {
                    (x.as_str(), mean.as_str())
                };
                let mut vc = Vec::new();
                let center_val = self.eval_const_ref(center_side, &mut vc)?;

                if let Some(pvar) = self.vars.get(param_side) {
                    if pvar.constant && !self.is_poi_name(param_side) {
                        // Constant parameter under a Gaussian constraint contributes a constant NLL offset.
                        return Ok(());
                    }
                    let idx = self.ensure_param(param_side)?;
                    self.model
                        .add_gaussian_constraint(idx, center_val, sigma_val)?;
                    Ok(())
                } else {
                    // Formula-based Gaussian constraint (e.g., Combine `constr`): 0.5 * ((f(args) - center) / sigma)^2.
                    let empty_obs = ChannelObsContext {
                        obs_map: HashMap::new(),
                        obs_bounds: Vec::new(),
                    };
                    let mut vf = Vec::new();
                    let lowered = self.resolve_to_expr(param_side, &empty_obs, &mut vf)?;
                    let diff = compose_expr(
                        Expr::Binary(
                            '-',
                            Box::new(Expr::Arg(0)),
                            Box::new(Expr::Number(center_val)),
                        ),
                        vec![lowered],
                    );
                    match diff.into_param_ref() {
                        ParamRef::Const(_) => Ok(()),
                        ParamRef::Param(idx) => {
                            self.model.add_gaussian_constraint(idx, 0.0, sigma_val)
                        }
                        ParamRef::Expr(expr, args) => {
                            self.model
                                .add_formula_constraint(pdf_name, expr, args, sigma_val)?;
                            Ok(())
                        }
                        ParamRef::Obs(_) | ParamRef::MixedExpr(_, _) => Err(format!(
                            "constraint '{pdf_name}' unexpectedly references an observable"
                        )),
                        _ => Err(format!(
                            "Gaussian constraint '{pdf_name}' with composite non-formula expression is not supported"
                        )),
                    }
                }
            }
            RooPdfDef::BifurGauss {
                x,
                mean,
                sigma_l,
                sigma_r,
            } => {
                let mut v = Vec::new();
                let sl = self.eval_const_ref(sigma_l, &mut v)?;
                let sr = self.eval_const_ref(sigma_r, &mut v)?;
                if !sl.is_finite() || sl <= 0.0 || !sr.is_finite() || sr <= 0.0 {
                    return Err(format!(
                        "BifurGauss constraint '{pdf_name}' has invalid widths ({sl}, {sr})"
                    ));
                }
                let x_is_gobs = self.global_obs.contains(x)
                    || (self.is_constant_symbol(x) && !self.is_constant_symbol(mean));
                let (param_side, center_side, sigma_down, sigma_up) = if x_is_gobs {
                    // x = gobs, mean = theta => (theta < gobs) <=> (x > mean) => sigmaR applies on downward excursion!
                    (mean.as_str(), x.as_str(), sr, sl)
                } else {
                    // x = theta, mean = gobs => (theta < gobs) <=> (x < mean) => sigmaL applies on downward excursion!
                    (x.as_str(), mean.as_str(), sl, sr)
                };
                let mut vc = Vec::new();
                let center_val = self.eval_const_ref(center_side, &mut vc)?;
                if let Some(pvar) = self.vars.get(param_side) {
                    if pvar.constant && !self.is_poi_name(param_side) {
                        return Ok(());
                    }
                    let idx = self.ensure_param(param_side)?;
                    self.model
                        .add_asym_gaussian_constraint(idx, center_val, sigma_down, sigma_up)?;
                    Ok(())
                } else {
                    Err(format!(
                        "BifurGauss constraint '{pdf_name}' expects parameter variable '{param_side}'"
                    ))
                }
            }
            RooPdfDef::Uniform { observables } => {
                // Flat prior over parameters: register each free variable with its workspace bounds.
                for name in observables {
                    if let Some(v) = self.vars.get(name) {
                        if !v.constant || self.is_poi_name(name) {
                            let _ = self.ensure_param(name)?;
                        }
                    }
                }
                Ok(())
            }
            RooPdfDef::Poisson { x, mean, .. } => {
                let x_is_const = self.global_obs.contains(x) || self.is_constant_symbol(x);
                let (obs_side, mean_side) = if x_is_const {
                    (x.as_str(), mean.as_str())
                } else if self.global_obs.contains(mean) || self.is_constant_symbol(mean) {
                    (mean.as_str(), x.as_str())
                } else {
                    (x.as_str(), mean.as_str())
                };
                let mut v = Vec::new();
                let obs_n = self.eval_const_ref(obs_side, &mut v)?;
                if !obs_n.is_finite() || obs_n < 0.0 {
                    return Err(format!(
                        "Poisson constraint '{pdf_name}' has invalid observed count {obs_n}"
                    ));
                }
                let empty_obs = ChannelObsContext {
                    obs_map: HashMap::new(),
                    obs_bounds: Vec::new(),
                };
                let yield_ref = self.resolve_param_ref(mean_side, &empty_obs, &mut v)?;
                if matches!(yield_ref, ParamRef::Const(_)) {
                    // Constant mean contributes a constant NLL offset only.
                    return Ok(());
                }
                self.model
                    .add_count_constraint(CountConstraint::poisson(pdf_name, yield_ref, obs_n))?;
                Ok(())
            }
            RooPdfDef::Gamma { x, gamma, beta, mu } => {
                let empty_obs = ChannelObsContext {
                    obs_map: HashMap::new(),
                    obs_bounds: Vec::new(),
                };
                let mut v = Vec::new();
                let x_expr = self.resolve_to_expr(x, &empty_obs, &mut v)?;
                let g_expr = self.resolve_to_expr(gamma, &empty_obs, &mut v)?;
                let b_expr = self.resolve_to_expr(beta, &empty_obs, &mut v)?;
                let m_expr = self.resolve_to_expr(mu, &empty_obs, &mut v)?;

                let x_c = match &x_expr.expr {
                    Expr::Number(val) => Some(*val),
                    _ => None,
                };
                let g_c = match &g_expr.expr {
                    Expr::Number(val) => Some(*val),
                    _ => None,
                };
                let b_c = match &b_expr.expr {
                    Expr::Number(val) => Some(*val),
                    _ => None,
                };
                let m_c = match &m_expr.expr {
                    Expr::Number(val) => Some(*val),
                    _ => None,
                };

                // All constant -> constant NLL offset.
                if x_c.is_some() && g_c.is_some() && b_c.is_some() && m_c.is_some() {
                    return Ok(());
                }

                // Pattern 1 (Combine gmN / Gamma(theta; gamma >= 1, beta_const, mu_const)):
                // -ln f(theta) = (x(theta) - mu)/beta - (gamma - 1)*ln((x(theta) - mu)/beta) + const.
                if let (None, Some(gv), Some(bv), Some(mv)) = (x_c, g_c, b_c, m_c) {
                    if gv >= 1.0 && bv > 0.0 {
                        let shifted = compose_expr(
                            Expr::Binary(
                                '/',
                                Box::new(Expr::Binary(
                                    '-',
                                    Box::new(Expr::Arg(0)),
                                    Box::new(Expr::Number(mv)),
                                )),
                                Box::new(Expr::Number(bv)),
                            ),
                            vec![x_expr],
                        );
                        self.model.add_count_constraint(CountConstraint::poisson(
                            pdf_name,
                            shifted.into_param_ref(),
                            gv - 1.0,
                        ))?;
                        return Ok(());
                    }
                }

                // Pattern 2 (Gamma(x_gobs; gamma_const, beta(theta), mu_const)):
                // -ln f(theta) = (x0 - mu)/beta(theta) - gamma*ln((x0 - mu)/beta(theta)) + const.
                if let (Some(xv), Some(gv), None, Some(mv)) = (x_c, g_c, b_c, m_c) {
                    if xv > mv && gv > 0.0 {
                        let ratio = compose_expr(
                            Expr::Binary(
                                '/',
                                Box::new(Expr::Number(xv - mv)),
                                Box::new(Expr::Arg(0)),
                            ),
                            vec![b_expr],
                        );
                        self.model.add_count_constraint(CountConstraint::poisson(
                            pdf_name,
                            ratio.into_param_ref(),
                            gv,
                        ))?;
                        return Ok(());
                    }
                }

                // Pattern 3 (general RooGamma with constant x_gobs and variable gamma/beta/mu):
                if let Some(xv) = x_c {
                    let g_ref = g_expr.into_param_ref();
                    let b_ref = b_expr.into_param_ref();
                    let m_ref = m_expr.into_param_ref();
                    self.model.add_count_constraint(CountConstraint::gamma(
                        pdf_name, xv, g_ref, b_ref, m_ref,
                    ))?;
                    return Ok(());
                }

                Err(format!(
                    "Gamma constraint '{pdf_name}' with variable x and gamma < 1 or non-constant shape is unsupported"
                ))
            }
            RooPdfDef::MultiVarGaussian {
                x,
                mu,
                cov,
                precision,
            } => {
                let d = x.len();
                if d == 0 || mu.len() != d {
                    return Err(format!(
                        "MultiVarGaussian constraint '{pdf_name}' has invalid dimensions ({d} vs {})",
                        mu.len()
                    ));
                }
                let empty_obs = ChannelObsContext {
                    obs_map: HashMap::new(),
                    obs_bounds: Vec::new(),
                };
                let x_all_const = x
                    .iter()
                    .all(|s| self.global_obs.contains(s) || self.is_constant_symbol(s));
                let mu_all_const = mu
                    .iter()
                    .all(|s| self.global_obs.contains(s) || self.is_constant_symbol(s));
                if x_all_const && mu_all_const {
                    // All constant -> constant NLL offset only.
                    return Ok(());
                }
                let mut vars_ref = Vec::with_capacity(d);
                let mut gobs_vec = Vec::with_capacity(d);
                let mut v = Vec::new();
                if x_all_const {
                    for (xi, mi) in x.iter().zip(mu.iter()) {
                        gobs_vec.push(self.eval_const_ref(xi, &mut v)?);
                        vars_ref.push(self.resolve_param_ref(mi, &empty_obs, &mut v)?);
                    }
                } else if mu_all_const {
                    for (xi, mi) in x.iter().zip(mu.iter()) {
                        vars_ref.push(self.resolve_param_ref(xi, &empty_obs, &mut v)?);
                        gobs_vec.push(self.eval_const_ref(mi, &mut v)?);
                    }
                } else {
                    for (xi, mi) in x.iter().zip(mu.iter()) {
                        let xe = self.resolve_to_expr(xi, &empty_obs, &mut v)?;
                        let me = self.resolve_to_expr(mi, &empty_obs, &mut v)?;
                        let diff = compose_expr(
                            Expr::Binary('-', Box::new(Expr::Arg(0)), Box::new(Expr::Arg(1))),
                            vec![xe, me],
                        );
                        vars_ref.push(diff.into_param_ref());
                        gobs_vec.push(0.0);
                    }
                }
                let mvg = if !precision.is_empty() {
                    MultiVarGaussianConstraint::from_precision(
                        pdf_name, vars_ref, gobs_vec, precision,
                    )?
                } else {
                    MultiVarGaussianConstraint::from_covariance(pdf_name, vars_ref, gobs_vec, cov)?
                };
                self.model.add_multivar_gaussian_constraint(mvg)?;
                Ok(())
            }
            RooPdfDef::Unsupported {
                class_name,
                servers,
            } if class_name == "RooPoisson" && servers.len() == 2 => {
                let (gobs_name, mean_name) = if self.global_obs.contains(&servers[0]) {
                    (&servers[0], &servers[1])
                } else {
                    (&servers[1], &servers[0])
                };
                let mut v = Vec::new();
                let obs_n = self.eval_const_ref(gobs_name, &mut v)?;
                let empty_obs = ChannelObsContext {
                    obs_map: HashMap::new(),
                    obs_bounds: Vec::new(),
                };
                let yield_ref = self.resolve_param_ref(mean_name, &empty_obs, &mut v)?;
                self.model
                    .add_count_constraint(CountConstraint::poisson(pdf_name, yield_ref, obs_n))?;
                Ok(())
            }
            _ => Err(format!(
                "cannot extract auxiliary constraint from PDF '{pdf_name}'"
            )),
        }
    }

    // -------------------------------------------------------------------------
    // Simultaneous & Single-Channel Compilation
    // -------------------------------------------------------------------------

    fn compile_simultaneous(
        &mut self,
        index_cat: &str,
        channel_pdfs: &[(String, String)],
        selected_data: &SelectedData<'a>,
        top_obs_names: &HashSet<String>,
    ) -> Result<(), String> {
        if channel_pdfs.is_empty() {
            return Err(format!(
                "RooSimultaneous with index category '{index_cat}' has no channels"
            ));
        }

        // Fail closed if the RooSimultaneous index category is absent (`WS-10`).
        let cat_def = self.cats.get(index_cat).ok_or_else(|| {
            format!(
                "RooSimultaneous index category '{index_cat}' not found in workspace '{}'",
                self.graph.name
            )
        })?;

        let mut channel_states: Vec<i32> = Vec::with_capacity(channel_pdfs.len());
        for (ch_label, _) in channel_pdfs {
            let state_idx = cat_def
                .states
                .iter()
                .find(|(lbl, _)| lbl == ch_label)
                .map(|(_, idx)| *idx)
                .ok_or_else(|| {
                    format!(
                        "RooSimultaneous channel label '{ch_label}' not found in index category '{index_cat}' (states: {:?})",
                        cat_def.states
                    )
                })?;
            channel_states.push(state_idx);
        }

        // Reject any dataset rows with unmatched category indices instead of silently dropping events (`PAR-01`).
        if let SelectedData::Unbinned(ds) = selected_data {
            if let Some((_, cat_col)) = ds.cat_columns.iter().find(|(c, _)| c == index_cat) {
                if cat_col.len() != ds.num_entries {
                    return Err(format!(
                        "dataset '{}' category column '{}' length ({}) != num_entries ({})",
                        ds.name,
                        index_cat,
                        cat_col.len(),
                        ds.num_entries
                    ));
                }
                let valid_states: HashSet<i32> = channel_states.iter().copied().collect();
                for (row, &val) in cat_col.iter().enumerate() {
                    if !valid_states.contains(&val) {
                        return Err(format!(
                            "dataset '{}' row {row}: category '{index_cat}' has unmatched state index {val} (valid channel indices: {:?})",
                            ds.name, channel_states
                        ));
                    }
                }
            }
        }

        for ((ch_label, ch_pdf_name), state_idx) in
            channel_pdfs.iter().zip(channel_states.into_iter())
        {
            // Strip per-channel nuisance constraints (e.g. Combine's `pdf_binch1`).
            let physics_factors = self.strip_top_constraints(ch_pdf_name, top_obs_names)?;
            if physics_factors.is_empty() {
                return Err(format!(
                    "simultaneous channel '{ch_label}' PDF '{ch_pdf_name}' has no physics factors"
                ));
            }

            let ch_data = self.resolve_channel_data(
                ch_label,
                index_cat,
                state_idx,
                channel_pdfs.len(),
                &physics_factors,
                selected_data,
            )?;

            match ch_data {
                OwnedChannelData::Unbinned(ds) => {
                    self.compile_unbinned_channel(ch_label, &physics_factors, ds)?;
                }
                OwnedChannelData::Binned(dh) => {
                    self.compile_binned_channel(ch_label, &physics_factors, dh)?;
                }
            }
        }
        Ok(())
    }

    fn resolve_channel_data(
        &mut self,
        ch_label: &str,
        index_cat: &str,
        state_idx: i32,
        n_channels: usize,
        physics_factors: &[String],
        selected_data: &SelectedData<'a>,
    ) -> Result<OwnedChannelData, String> {
        match selected_data {
            SelectedData::Unbinned(ds) => {
                if let Some((_, cat_col)) = ds.cat_columns.iter().find(|(c, _)| c == index_cat) {
                    if cat_col.len() != ds.num_entries {
                        return Err(format!(
                            "dataset '{}' category column '{}' length ({}) != num_entries ({})",
                            ds.name,
                            index_cat,
                            cat_col.len(),
                            ds.num_entries
                        ));
                    }
                    if let Some(ws) = &ds.weights {
                        if ws.len() != ds.num_entries {
                            return Err(format!(
                                "dataset '{}' weights length ({}) != num_entries ({})",
                                ds.name,
                                ws.len(),
                                ds.num_entries
                            ));
                        }
                    }
                    let kept_rows: Vec<usize> = cat_col
                        .iter()
                        .enumerate()
                        .filter_map(|(row, &val)| {
                            if val != state_idx {
                                return None;
                            }
                            // Drop exact zero-weight padded bins (e.g. `text2workspace.py`
                            // `CombDataSetFactory` trailing bins beyond `setActiveBins(n)`)
                            // so exact-zero inactive bin densities never trigger `0 * ln(0)`.
                            if let Some(ws) = &ds.weights {
                                if ws[row] == 0.0 {
                                    return None;
                                }
                            }
                            Some(row)
                        })
                        .collect();
                    let ds_obs_set: HashSet<String> = ds.observables.iter().cloned().collect();
                    let mut used_obs = HashSet::new();
                    for f in physics_factors {
                        let mut vp = HashSet::new();
                        let mut vf = HashSet::new();
                        collect_used_observables(
                            self.graph,
                            f,
                            &ds_obs_set,
                            &mut used_obs,
                            &mut vp,
                            &mut vf,
                        );
                    }
                    let keep_col_indices: Vec<usize> = if used_obs.is_empty() {
                        (0..ds.observables.len()).collect()
                    } else {
                        ds.observables
                            .iter()
                            .enumerate()
                            .filter_map(|(ci, o)| used_obs.contains(o).then_some(ci))
                            .collect()
                    };
                    let obs_names: Vec<String> = keep_col_indices
                        .iter()
                        .map(|&ci| ds.observables[ci].clone())
                        .collect();
                    let mut cols = Vec::with_capacity(keep_col_indices.len());
                    for &ci in &keep_col_indices {
                        let src = ds.columns.get(ci).ok_or_else(|| {
                            format!(
                                "dataset '{}': column index {ci} out of bounds (has {} columns)",
                                ds.name,
                                ds.columns.len()
                            )
                        })?;
                        if src.len() != ds.num_entries {
                            return Err(format!(
                                "dataset '{}' column '{}' length ({}) != num_entries ({})",
                                ds.name,
                                ds.observables[ci],
                                src.len(),
                                ds.num_entries
                            ));
                        }
                        let mut col = Vec::with_capacity(kept_rows.len());
                        for &r in &kept_rows {
                            col.push(src[r]);
                        }
                        cols.push(col);
                    }
                    let mut sub = UnbinnedDataset::from_columns(obs_names, cols)?;
                    if let Some(ws) = &ds.weights {
                        if ws.len() != ds.num_entries {
                            return Err(format!(
                                "dataset '{}' weights length ({}) != num_entries ({})",
                                ds.name,
                                ws.len(),
                                ds.num_entries
                            ));
                        }
                        let sub_w: Vec<f64> = kept_rows.iter().map(|&r| ws[r]).collect();
                        sub = sub.with_weights(sub_w)?;
                    }
                    return Ok(OwnedChannelData::Unbinned(sub));
                }

                // Fallback: look for per-channel dataset/data_hist matching channel label.
                if let Some(found) = self.find_per_channel_dataset(&ds.name, ch_label)? {
                    return Ok(found);
                }
                if n_channels == 1 {
                    return Ok(OwnedChannelData::Unbinned(dataset_def_to_unbinned(ds)?));
                }
                Err(format!(
                    "simultaneous dataset '{}' does not contain index category column '{}' and no per-channel dataset found for '{}'",
                    ds.name, index_cat, ch_label
                ))
            }
            SelectedData::Binned(dh) => {
                if let Some(found) = self.find_per_channel_dataset(&dh.name, ch_label)? {
                    return Ok(found);
                }
                if n_channels == 1 {
                    return Ok(OwnedChannelData::Binned(datahist_def_to_binned(dh)?));
                }
                Err(format!(
                    "cannot split single RooDataHist '{}' across {n_channels} simultaneous channels (missing per-channel data for '{ch_label}')",
                    dh.name
                ))
            }
        }
    }

    fn find_per_channel_dataset(
        &self,
        base_name: &str,
        ch_label: &str,
    ) -> Result<Option<OwnedChannelData>, String> {
        let candidates = [
            format!("{base_name}_{ch_label}"),
            format!("data_obs_{ch_label}"),
            format!("data_{ch_label}"),
            ch_label.to_string(),
        ];
        for cand in &candidates {
            if let Some(ds) = self.graph.dataset(cand) {
                return Ok(Some(OwnedChannelData::Unbinned(dataset_def_to_unbinned(
                    ds,
                )?)));
            }
            if let Some(dh) = self.graph.datahist(cand) {
                return Ok(Some(OwnedChannelData::Binned(datahist_def_to_binned(dh)?)));
            }
        }
        Ok(None)
    }

    fn compile_single_channel_factors(
        &mut self,
        ch_name: &str,
        physics_factors: &[String],
        selected_data: &SelectedData<'a>,
        _top_obs_names: &HashSet<String>,
    ) -> Result<(), String> {
        match selected_data {
            SelectedData::Unbinned(ds) => {
                let unb = dataset_def_to_unbinned(ds)?;
                self.compile_unbinned_channel(ch_name, physics_factors, unb)
            }
            SelectedData::Binned(dh) => {
                let bin = datahist_def_to_binned(dh)?;
                self.compile_binned_channel(ch_name, physics_factors, bin)
            }
        }
    }

    fn build_obs_ctx(&self, obs_names: &[String]) -> Result<ChannelObsContext, String> {
        let mut obs_map = HashMap::with_capacity(obs_names.len());
        let mut obs_bounds = Vec::with_capacity(obs_names.len());
        for (idx, oname) in obs_names.iter().enumerate() {
            obs_map.insert(oname.clone(), idx);
            let bounds = if let Some(var) = self.vars.get(oname) {
                if !var.min.is_finite()
                    || !var.max.is_finite()
                    || var.min <= -UNBOUNDED_SENTINEL
                    || var.max >= UNBOUNDED_SENTINEL
                    || var.max <= var.min
                {
                    return Err(format!(
                        "observable '{oname}' requires finite domain bounds [min, max] with min < max, got [{}, {}]",
                        var.min, var.max
                    ));
                }
                (var.min, var.max)
            } else {
                return Err(format!(
                    "observable '{oname}' not found in workspace '{}'",
                    self.graph.name
                ));
            };
            obs_bounds.push(bounds);
        }
        Ok(ChannelObsContext {
            obs_map,
            obs_bounds,
        })
    }

    fn compile_unbinned_channel(
        &mut self,
        ch_name: &str,
        physics_factors: &[String],
        data: UnbinnedDataset,
    ) -> Result<(), String> {
        // Counting-channel RooPoisson fast path: single-event observation n_obs with mean
        // independent of x lowers directly to an exact untruncated 1-bin Poisson channel ONLY when
        // the observable domain [min, max] does not materially truncate the Poisson sum Z(mu) (`PDF-12`).
        if physics_factors.len() == 1
            && data.num_events() == 1
            && data
                .weights
                .as_ref()
                .is_none_or(|w| (w[0] - 1.0).abs() <= 1e-12)
        {
            if let Some(RooPdfDef::Poisson {
                x,
                mean,
                no_rounding,
                ..
            }) = self.graph.pdf(&physics_factors[0])
            {
                if let Some(x_col) = data.observable_names.iter().position(|n| n == x) {
                    let mut x_set = HashSet::new();
                    x_set.insert(x.clone());
                    let mut used = HashSet::new();
                    let mut vf = HashSet::new();
                    collect_used_obs_in_real(self.graph, mean, &x_set, &mut used, &mut vf);
                    let raw_obs = data.columns[x_col][0];
                    if used.is_empty() && raw_obs.is_finite() && raw_obs >= 0.0 {
                        let obs_count = if *no_rounding {
                            raw_obs
                        } else {
                            raw_obs.floor()
                        };
                        let x_var = self.vars.get(x);
                        let lower_ok = x_var.is_none_or(|v| v.min <= 0.0);
                        let upper_unbounded =
                            x_var.is_none_or(|v| !v.max.is_finite() || v.max >= UNBOUNDED_SENTINEL);
                        // Estimate the initial mean without mutating `self.model` when checking
                        // whether a finite upper bound materially truncates Z(mu).
                        let mu_est = self
                            .eval_const_ref(mean, &mut Vec::new())
                            .ok()
                            .filter(|v| v.is_finite() && *v > 0.0)
                            .unwrap_or(obs_count);
                        let mu_ref = mu_est.max(obs_count).max(1.0);
                        let upper_ok = upper_unbounded
                            || x_var
                                .is_some_and(|v| poisson_upper_tail_prob(mu_ref, v.max) < 1e-10);
                        if lower_ok && upper_ok {
                            let empty_obs = ChannelObsContext {
                                obs_map: HashMap::new(),
                                obs_bounds: Vec::new(),
                            };
                            let mut vis = Vec::new();
                            let yield_ref = self.resolve_param_ref(mean, &empty_obs, &mut vis)?;
                            let is_signal = self.infer_is_signal(&physics_factors[0], &yield_ref);
                            let bdata = BinnedParametricData::new(
                                x.clone(),
                                vec![0.0, 1.0],
                                vec![obs_count],
                            )?;
                            let unit_pdf = Pdf::Exponential(Exponential {
                                obs_idx: 0,
                                lambda: ParamRef::Const(0.0),
                            });
                            let comp = ParamComponent {
                                name: physics_factors[0].clone(),
                                pdf: unit_pdf,
                                yield_ref,
                                is_signal,
                            };
                            self.model
                                .add_channel(ParametricChannel::BinnedParametric {
                                    name: ch_name.to_string(),
                                    observable: x.clone(),
                                    bin_edges: vec![0.0, 1.0],
                                    components: vec![comp],
                                    data: bdata,
                                    masked: false,
                                })?;
                            return Ok(());
                        }
                    }
                }
            }
        }

        let obs_names = data.observable_names.clone();
        let obs_ctx = self.build_obs_ctx(&obs_names)?;
        let domain = obs_ctx.obs_bounds.clone();
        let channel_idx = self.model.channels.len();

        let (components, extended) =
            self.lower_channel_components(channel_idx, physics_factors, &obs_ctx, false, None)?;

        self.model.add_channel(ParametricChannel::Unbinned {
            name: ch_name.to_string(),
            observables: obs_names.clone(),
            domain,
            components,
            data,
            masked: false,
            extended,
        })?;
        // Propagate declared RooFit observable binning (`nbins`) so `asimov_binning_warnings`
        // reflects the workspace's actual binning rather than assuming 100 default bins (`EXT-39`).
        for obs_name in &obs_names {
            if let Some(nbins) = self
                .vars
                .get(obs_name)
                .and_then(|v| v.bins.as_ref())
                .map(|b| b.nbins())
                .filter(|&n| n > 0)
            {
                self.model.set_observable_nbins(ch_name, obs_name, nbins);
            }
        }
        Ok(())
    }

    fn compile_binned_channel(
        &mut self,
        ch_name: &str,
        physics_factors: &[String],
        data: BinnedParametricData,
    ) -> Result<(), String> {
        let obs_name = data.observable_name.clone();
        let bin_edges = data.bin_edges.clone();
        let lo = bin_edges
            .first()
            .copied()
            .ok_or_else(|| format!("channel '{ch_name}': empty bin_edges"))?;
        let hi = bin_edges
            .last()
            .copied()
            .ok_or_else(|| format!("channel '{ch_name}': empty bin_edges"))?;
        let mut obs_map = HashMap::new();
        obs_map.insert(obs_name.clone(), 0);
        let obs_ctx = ChannelObsContext {
            obs_map,
            obs_bounds: vec![(lo, hi)],
        };
        let channel_idx = self.model.channels.len();

        let (mut components, extended) = self.lower_channel_components(
            channel_idx,
            physics_factors,
            &obs_ctx,
            true,
            Some(&bin_edges),
        )?;

        // For non-extended binned shape fits, scale single component by observed total count.
        if !extended && components.len() == 1 {
            components[0].yield_ref = ParamRef::Const(data.total_count().max(1.0));
        }

        self.model
            .add_channel(ParametricChannel::BinnedParametric {
                name: ch_name.to_string(),
                observable: obs_name,
                bin_edges,
                components,
                data,
                masked: false,
            })?;
        Ok(())
    }

    /// Resolve a comma-separated list of named ranges (e.g. `"sig_win"` or `"low,high"`) on the
    /// channel's primary observable against `self.graph`'s `RooRealVar` named ranges (`WS-08`).
    /// Fails closed with the undefined range name if any requested range is missing.
    fn resolve_pdf_named_ranges(
        &self,
        pdf_name: &str,
        range_spec: &str,
        obs_ctx: &ChannelObsContext,
    ) -> Result<Vec<Vec<(f64, f64)>>, String> {
        let primary_obs = obs_ctx
            .obs_map
            .iter()
            .find_map(|(name, &idx)| if idx == 0 { Some(name.as_str()) } else { None })
            .ok_or_else(|| {
                format!(
                    "PDF '{pdf_name}' specifies named range '{range_spec}' but channel has no primary observable"
                )
            })?;
        let Some(&(d_lo, d_hi)) = obs_ctx.obs_bounds.first() else {
            return Err(format!(
                "PDF '{pdf_name}' specifies named range '{range_spec}' but observable bounds are empty"
            ));
        };
        let parts: Vec<&str> = range_spec
            .split(',')
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .collect();
        if parts.is_empty() {
            return Err(format!("PDF '{pdf_name}' specifies an empty range name"));
        }
        let mut domains = Vec::with_capacity(parts.len());
        for rn in parts {
            let (r_lo, r_hi) = self.graph.named_range(primary_obs, rn).ok_or_else(|| {
                format!(
                    "PDF '{pdf_name}' references undefined named range '{rn}' on observable '{primary_obs}'"
                )
            })?;
            let lo = r_lo.max(d_lo);
            let hi = r_hi.min(d_hi);
            if !lo.is_finite() || !hi.is_finite() || hi <= lo {
                return Err(format!(
                    "PDF '{pdf_name}' named range '{rn}' ([{r_lo}, {r_hi}]) does not overlap observable '{primary_obs}' domain [{d_lo}, {d_hi}]"
                ));
            }
            let mut dom = obs_ctx.obs_bounds.clone();
            dom[0] = (lo, hi);
            domains.push(dom);
        }
        Ok(domains)
    }

    /// Scale a `RooExtendPdf` yield `base_norm` defined on named range `range_name` into the
    /// equivalent full-domain expected yield via `base_norm * (int_D p / int_R p)` (`WS-08`).
    fn apply_extend_range_scaling(
        &self,
        pdf_name: &str,
        inner_pdf: &Pdf,
        base_norm: ParamRef,
        range_name: Option<&str>,
        obs_ctx: &ChannelObsContext,
    ) -> Result<ParamRef, String> {
        let Some(rng) = range_name.filter(|s| !s.is_empty()) else {
            return Ok(base_norm);
        };
        let ref_domains = self.resolve_pdf_named_ranges(pdf_name, rng, obs_ctx)?;
        let ratio = ParamRef::PdfIntegralRatio {
            pdf: Box::new(inner_pdf.clone()),
            num_ranges: vec![obs_ctx.obs_bounds.clone()],
            den_ranges: ref_domains,
        };
        Ok(mul_param_refs_scaled(&base_norm, &ratio, 1.0))
    }

    /// Resolve the total expected yield of an extendable PDF (if extendable), propagating through
    /// `ExtendPdf`, extended `AddPdf`, extended `RealSumPdf`, and `ProdPdf` with a single extendable
    /// factor (matching RooFit `RooProdPdf::expectedEvents`, `WS-09`), including `WS-08` named ranges.
    fn extract_extended_yield(
        &mut self,
        pdf_name: &str,
        obs_ctx: &ChannelObsContext,
        visiting: &mut Vec<String>,
    ) -> Result<Option<ParamRef>, String> {
        if visiting.iter().any(|v| v == pdf_name) {
            return Err(format!("cyclic PDF reference detected at '{pdf_name}'"));
        }
        let Some(def) = self.graph.pdf(pdf_name) else {
            return Err(format!("PDF '{pdf_name}' not found in workspace"));
        };
        visiting.push(pdf_name.to_string());
        let res = match def {
            RooPdfDef::ExtendPdf {
                pdf: inner,
                norm,
                range_name,
            } => {
                let mut vf = Vec::new();
                let base_norm = self.resolve_param_ref(norm, obs_ctx, &mut vf)?;
                if let Some(rng) = range_name.as_deref().filter(|s| !s.is_empty()) {
                    let mut vp = Vec::new();
                    let inner_pdf = self.lower_pdf_node(inner, obs_ctx, &mut vp)?;
                    Ok(Some(self.apply_extend_range_scaling(
                        pdf_name,
                        &inner_pdf,
                        base_norm,
                        Some(rng),
                        obs_ctx,
                    )?))
                } else {
                    Ok(Some(base_norm))
                }
            }
            RooPdfDef::AddPdf {
                pdfs,
                coeffs,
                extended: true,
                ref_coef_range_name,
                ..
            } => {
                let ref_rng = ref_coef_range_name.as_deref().filter(|s| !s.is_empty());
                if let Some(rng) = ref_rng {
                    let _ = self.resolve_pdf_named_ranges(pdf_name, rng, obs_ctx)?;
                }
                if pdfs.is_empty() {
                    Err(format!("extended RooAddPdf '{pdf_name}' has no components"))
                } else if coeffs.is_empty() {
                    let mut terms = Vec::with_capacity(pdfs.len());
                    for child in pdfs {
                        let Some(y) = self.extract_extended_yield(child, obs_ctx, visiting)? else {
                            return Err(format!(
                                "extended RooAddPdf '{pdf_name}' component '{child}' is not extendable and has no explicit yield"
                            ));
                        };
                        terms.push(LoweredExpr::from_param_ref(y));
                    }
                    Ok(Some(lower_addition(terms).into_param_ref()))
                } else if coeffs.len() == pdfs.len() {
                    let mut terms = Vec::with_capacity(coeffs.len());
                    for (child, c) in pdfs.iter().zip(coeffs.iter()) {
                        let mut vf = Vec::new();
                        let base_y = self.resolve_param_ref(c, obs_ctx, &mut vf)?;
                        let eff_y = if let Some(rng) = ref_rng {
                            let mut vp = Vec::new();
                            let child_pdf = self.lower_pdf_node(child, obs_ctx, &mut vp)?;
                            self.apply_extend_range_scaling(
                                pdf_name,
                                &child_pdf,
                                base_y,
                                Some(rng),
                                obs_ctx,
                            )?
                        } else {
                            base_y
                        };
                        terms.push(LoweredExpr::from_param_ref(eff_y));
                    }
                    Ok(Some(lower_addition(terms).into_param_ref()))
                } else {
                    Err(format!(
                        "extended RooAddPdf '{pdf_name}' has {} PDFs and {} coefficients",
                        pdfs.len(),
                        coeffs.len()
                    ))
                }
            }
            RooPdfDef::RealSumPdf {
                funcs,
                coeffs,
                extended: true,
                do_floor,
            } => {
                let (_, opt_yield) =
                    self.lower_real_sum_pdf(pdf_name, funcs, coeffs, true, *do_floor, obs_ctx)?;
                Ok(opt_yield)
            }
            RooPdfDef::ProdPdf {
                pdfs,
                conditional_obs,
            } => {
                let physics_obs: HashSet<String> = obs_ctx.obs_map.keys().cloned().collect();
                let cond_names: HashSet<&str> =
                    conditional_obs.iter().map(|(n, _)| n.as_str()).collect();
                let mut found: Option<(String, ParamRef)> = None;
                for child in pdfs {
                    if !cond_names.contains(child.as_str())
                        && self.is_constraint_pdf(child, &physics_obs)
                    {
                        continue;
                    }
                    if let Some(y) = self.extract_extended_yield(child, obs_ctx, visiting)? {
                        if let Some((prev, _)) = &found {
                            return Err(format!(
                                "RooProdPdf '{pdf_name}' has multiple extendable factors ('{prev}' and '{child}'); at most one extendable factor is supported"
                            ));
                        }
                        found = Some((child.clone(), y));
                    }
                }
                Ok(found.map(|(_, y)| y))
            }
            _ => Ok(None),
        };
        visiting.pop();
        res
    }

    /// Lower a channel's physics PDF(s) into `(components, extended)`, registering any
    /// `RooMultiPdf` discrete slots at `(channel_idx, component_idx)`.
    fn lower_channel_components(
        &mut self,
        channel_idx: usize,
        physics_factors: &[String],
        obs_ctx: &ChannelObsContext,
        unwrap_shape_bin: bool,
        expected_edges: Option<&[f64]>,
    ) -> Result<(Vec<ParamComponent>, bool), String> {
        if physics_factors.len() > 1 {
            // Multiple physics factors at channel top level -> combine via factorized ProdPdf,
            // propagating the extended yield if exactly one factor is extendable (`WS-09`), and
            // expanding any nested `RooMultiPdf` factors (`WS-05`).
            let has_mp = physics_factors
                .iter()
                .any(|f| self.pdf_contains_multipdf(f));
            let mut ext_yield: Option<(String, ParamRef)> = None;
            for f in physics_factors {
                let mut vy = Vec::new();
                if let Some(y) = self.extract_extended_yield(f, obs_ctx, &mut vy)? {
                    if let Some((prev, _)) = &ext_yield {
                        return Err(format!(
                            "channel RooProdPdf ({}) has multiple extendable factors ('{prev}' and '{f}'); at most one extendable factor is supported",
                            physics_factors.join(" * ")
                        ));
                    }
                    ext_yield = Some((f.clone(), y));
                }
            }
            let (yield_ref, extended) = match ext_yield {
                Some((_, y)) => (y, true),
                None => (ParamRef::Const(1.0), false),
            };
            if has_mp {
                let comp = self.lower_nested_prod_factors_multipdf(
                    channel_idx,
                    0,
                    physics_factors,
                    yield_ref,
                    obs_ctx,
                    unwrap_shape_bin,
                )?;
                return Ok((vec![comp], extended));
            }
            let mut factors = Vec::with_capacity(physics_factors.len());
            for f in physics_factors {
                let mut vp = Vec::new();
                let pdf = self.lower_pdf_node(f, obs_ctx, &mut vp)?;
                factors.push(ProdFactor {
                    pdf,
                    conditional_obs: None,
                });
            }
            let prod = Pdf::Prod(ProdPdf::new(factors));
            let comp_name = physics_factors.join("_x_");
            let is_signal = self.infer_is_signal(&comp_name, &yield_ref);
            let comp = ParamComponent {
                name: comp_name,
                pdf: maybe_unwrap_psb(prod, unwrap_shape_bin),
                yield_ref,
                is_signal,
            };
            return Ok((vec![comp], extended));
        }

        let root_name = &physics_factors[0];
        let Some(root_def) = self.graph.pdf(root_name) else {
            return Err(format!("channel PDF '{root_name}' not found in workspace"));
        };

        match root_def {
            RooPdfDef::AddPdf {
                pdfs,
                coeffs,
                extended: true,
                ref_coef_range_name,
                ..
            } => {
                let ref_rng = ref_coef_range_name.as_deref().filter(|s| !s.is_empty());
                if let Some(rng) = ref_rng {
                    let _ = self.resolve_pdf_named_ranges(root_name, rng, obs_ctx)?;
                }
                if pdfs.is_empty() {
                    return Err(format!(
                        "extended RooAddPdf '{root_name}' has no components"
                    ));
                }
                let mut components = Vec::with_capacity(pdfs.len());
                if coeffs.is_empty() {
                    // All children must be extendable (ExtendPdf).
                    for child_name in pdfs {
                        let comp_idx = components.len();
                        let comp = self.lower_extendable_component(
                            channel_idx,
                            comp_idx,
                            child_name,
                            None,
                            ref_rng,
                            obs_ctx,
                            unwrap_shape_bin,
                            expected_edges,
                        )?;
                        components.push(comp);
                    }
                } else if coeffs.len() == pdfs.len() {
                    for (child_name, coeff_name) in pdfs.iter().zip(coeffs.iter()) {
                        let comp_idx = components.len();
                        let comp = self.lower_extendable_component(
                            channel_idx,
                            comp_idx,
                            child_name,
                            Some(coeff_name.as_str()),
                            ref_rng,
                            obs_ctx,
                            unwrap_shape_bin,
                            expected_edges,
                        )?;
                        components.push(comp);
                    }
                } else {
                    return Err(format!(
                        "extended RooAddPdf '{root_name}' has {} PDFs and {} coefficients",
                        pdfs.len(),
                        coeffs.len()
                    ));
                }
                Ok((components, true))
            }
            RooPdfDef::ExtendPdf {
                pdf,
                norm,
                range_name,
            } => {
                let rng = range_name.as_deref().filter(|s| !s.is_empty());
                if let Some(r) = rng {
                    let _ = self.resolve_pdf_named_ranges(root_name, r, obs_ctx)?;
                }
                let comp = self.lower_extendable_component(
                    channel_idx,
                    0,
                    pdf,
                    Some(norm.as_str()),
                    rng,
                    obs_ctx,
                    unwrap_shape_bin,
                    expected_edges,
                )?;
                Ok((vec![comp], true))
            }
            RooPdfDef::MultiPdf { .. } => {
                let comp = self.lower_multipdf_component(
                    channel_idx,
                    0,
                    root_name,
                    ParamRef::Const(1.0),
                    None,
                    obs_ctx,
                    unwrap_shape_bin,
                )?;
                Ok((vec![comp], false))
            }
            RooPdfDef::RealSumPdf {
                funcs,
                coeffs,
                extended,
                do_floor,
            } => {
                let (pdf, opt_yield) = self
                    .lower_real_sum_pdf(root_name, funcs, coeffs, *extended, *do_floor, obs_ctx)?;
                let (yield_ref, is_ext) = match opt_yield {
                    Some(y) if *extended => (y, true),
                    _ => (ParamRef::Const(1.0), false),
                };
                let is_sig = self.infer_is_signal(root_name, &yield_ref);
                Ok((
                    vec![ParamComponent {
                        name: root_name.clone(),
                        pdf,
                        yield_ref,
                        is_signal: is_sig,
                    }],
                    is_ext,
                ))
            }
            _ => {
                // Propagate an extended yield through non-flattened ProdPdf (e.g. conditional ProdPdf, `WS-09`).
                let mut vy = Vec::new();
                let ext_yield = self.extract_extended_yield(root_name, obs_ctx, &mut vy)?;
                let (yield_ref, is_ext) = match ext_yield {
                    Some(y) => (y, true),
                    None => (ParamRef::Const(1.0), false),
                };
                if self.pdf_contains_multipdf(root_name) {
                    let comp = self.lower_multipdf_component(
                        channel_idx,
                        0,
                        root_name,
                        yield_ref,
                        None,
                        obs_ctx,
                        unwrap_shape_bin,
                    )?;
                    return Ok((vec![comp], is_ext));
                }
                let mut vp = Vec::new();
                let pdf = self.lower_pdf_node(root_name, obs_ctx, &mut vp)?;
                let pdf = maybe_unwrap_psb(pdf, unwrap_shape_bin);
                let is_sig = self.infer_is_signal(root_name, &yield_ref);
                Ok((
                    vec![ParamComponent {
                        name: root_name.clone(),
                        pdf,
                        yield_ref,
                        is_signal: is_sig,
                    }],
                    is_ext,
                ))
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn lower_extendable_component(
        &mut self,
        channel_idx: usize,
        component_idx: usize,
        pdf_name: &str,
        explicit_norm: Option<&str>,
        outer_range_name: Option<&str>,
        obs_ctx: &ChannelObsContext,
        unwrap_shape_bin: bool,
        _expected_edges: Option<&[f64]>,
    ) -> Result<ParamComponent, String> {
        let Some(def) = self.graph.pdf(pdf_name) else {
            return Err(format!("component PDF '{pdf_name}' not found in workspace"));
        };

        match def {
            RooPdfDef::ExtendPdf {
                pdf: inner,
                norm,
                range_name,
            } => {
                let inner_rng = range_name.as_deref().filter(|s| !s.is_empty());
                if let Some(r) = inner_rng {
                    let _ = self.resolve_pdf_named_ranges(pdf_name, r, obs_ctx)?;
                }
                let mut vf = Vec::new();
                // Per RooFit / PyROOT semantics (`WS-03`), an outer explicit coefficient overrides
                // (discards) the inner RooExtendPdf's own norm rather than multiplying them.
                let (base_yield, eff_rng) = match explicit_norm {
                    Some(outer_norm) => (
                        self.resolve_param_ref(outer_norm, obs_ctx, &mut vf)?,
                        outer_range_name,
                    ),
                    None => (
                        self.resolve_param_ref(norm, obs_ctx, &mut vf)?,
                        inner_rng.or(outer_range_name),
                    ),
                };
                if self.pdf_contains_multipdf(inner) {
                    return self.lower_multipdf_component(
                        channel_idx,
                        component_idx,
                        inner,
                        base_yield,
                        eff_rng,
                        obs_ctx,
                        unwrap_shape_bin,
                    );
                }
                let mut vp = Vec::new();
                let pdf = maybe_unwrap_psb(
                    self.lower_pdf_node(inner, obs_ctx, &mut vp)?,
                    unwrap_shape_bin,
                );
                let yield_ref =
                    self.apply_extend_range_scaling(pdf_name, &pdf, base_yield, eff_rng, obs_ctx)?;
                let is_signal = self.infer_is_signal(pdf_name, &yield_ref)
                    || self.infer_is_signal(inner, &yield_ref);
                Ok(ParamComponent {
                    name: pdf_name.to_string(),
                    pdf,
                    yield_ref,
                    is_signal,
                })
            }
            _ if self.pdf_contains_multipdf(pdf_name) => {
                let base_yield = match explicit_norm {
                    Some(n) => {
                        let mut vf = Vec::new();
                        self.resolve_param_ref(n, obs_ctx, &mut vf)?
                    }
                    None => {
                        return Err(format!(
                            "RooMultiPdf '{pdf_name}' used inside extended AddPdf without yield"
                        ));
                    }
                };
                self.lower_multipdf_component(
                    channel_idx,
                    component_idx,
                    pdf_name,
                    base_yield,
                    outer_range_name,
                    obs_ctx,
                    unwrap_shape_bin,
                )
            }
            _ => {
                let base_yield = match explicit_norm {
                    Some(n) => {
                        let mut vf = Vec::new();
                        self.resolve_param_ref(n, obs_ctx, &mut vf)?
                    }
                    None => {
                        return Err(format!(
                            "PDF '{pdf_name}' inside extended AddPdf is not a RooExtendPdf and has no explicit yield"
                        ));
                    }
                };
                let mut vp = Vec::new();
                let pdf = maybe_unwrap_psb(
                    self.lower_pdf_node(pdf_name, obs_ctx, &mut vp)?,
                    unwrap_shape_bin,
                );
                let yield_ref = self.apply_extend_range_scaling(
                    pdf_name,
                    &pdf,
                    base_yield,
                    outer_range_name,
                    obs_ctx,
                )?;
                let is_signal = self.infer_is_signal(pdf_name, &yield_ref);
                Ok(ParamComponent {
                    name: pdf_name.to_string(),
                    pdf,
                    yield_ref,
                    is_signal,
                })
            }
        }
    }

    fn pdf_contains_multipdf(&self, pdf_name: &str) -> bool {
        let mut stack = vec![pdf_name.to_string()];
        let mut seen = HashSet::new();
        while let Some(cur) = stack.pop() {
            if !seen.insert(cur.clone()) {
                continue;
            }
            if let Some(def) = self.graph.pdf(&cur) {
                if matches!(def, RooPdfDef::MultiPdf { .. }) {
                    return true;
                }
                let mut kids = HashSet::new();
                collect_child_pdf_names(def, &mut kids);
                for k in kids {
                    stack.push(k);
                }
            }
        }
        false
    }

    fn current_const_mask(&self) -> Vec<bool> {
        let mut mask = vec![false; self.model.names.len()];
        for &idx in &self.model.constant {
            if let Some(flag) = mask.get_mut(idx) {
                *flag = true;
            }
        }
        mask
    }

    /// Recursively expand any PDF subtree containing one or more nested `RooMultiPdf` nodes into
    /// flat concrete candidate branches with exact summed discrete profiling penalties (`WS-05`).
    #[allow(clippy::type_complexity)]
    fn expand_multipdf_node(
        &mut self,
        pdf_name: &str,
        obs_ctx: &ChannelObsContext,
        unwrap_shape_bin: bool,
        visiting: &mut Vec<String>,
    ) -> Result<(Vec<ExpandedMultiPdfBranch>, Vec<String>), String> {
        const MAX_EXPANDED_BRANCHES: usize = 4096;
        if visiting.iter().any(|v| v == pdf_name) {
            return Err(format!(
                "cyclic nested RooMultiPdf reference at '{pdf_name}'"
            ));
        }
        let Some(def) = self.graph.pdf(pdf_name) else {
            return Err(format!("PDF '{pdf_name}' not found in workspace"));
        };
        if !self.pdf_contains_multipdf(pdf_name) {
            let mut vp = Vec::new();
            let pdf = maybe_unwrap_psb(
                self.lower_pdf_node(pdf_name, obs_ctx, &mut vp)?,
                unwrap_shape_bin,
            );
            return Ok((
                vec![ExpandedMultiPdfBranch {
                    name: pdf_name.to_string(),
                    pdf,
                    yield_ref: None,
                    exact_penalty: 0.0,
                    is_default: true,
                }],
                Vec::new(),
            ));
        }

        visiting.push(pdf_name.to_string());
        let res = match def {
            RooPdfDef::MultiPdf {
                cat,
                pdfs,
                correction,
                per_pdf_corrections,
            } => {
                if pdfs.is_empty() {
                    Err(format!("RooMultiPdf '{pdf_name}' has no candidate PDFs"))
                } else {
                    let default_pos = match self.cats.get(cat) {
                        Some(cdef) => {
                            let pos = cdef
                                .states
                                .iter()
                                .position(|(_, idx)| *idx == cdef.index)
                                .or_else(|| usize::try_from(cdef.index).ok());
                            match pos {
                                Some(p) if p < pdfs.len() => p,
                                _ => {
                                    return Err(format!(
                                        "RooMultiPdf '{pdf_name}' category '{cat}' active index {} is out of range for {} candidates",
                                        cdef.index,
                                        pdfs.len()
                                    ));
                                }
                            }
                        }
                        None => 0,
                    };
                    let mut out_branches = Vec::new();
                    let mut cats_seen = vec![cat.clone()];
                    for (k, child_name) in pdfs.iter().enumerate() {
                        let child_has_mp = self.pdf_contains_multipdf(child_name);
                        let (mut child_branches, child_cats) = if !child_has_mp {
                            let (p, y_opt) = match self.graph.pdf(child_name) {
                                Some(RooPdfDef::ExtendPdf {
                                    pdf: inner,
                                    norm,
                                    range_name,
                                }) => {
                                    let mut vp = Vec::new();
                                    let p = maybe_unwrap_psb(
                                        self.lower_pdf_node(inner, obs_ctx, &mut vp)?,
                                        unwrap_shape_bin,
                                    );
                                    let mut vf = Vec::new();
                                    let base_y = self.resolve_param_ref(norm, obs_ctx, &mut vf)?;
                                    let eff_y = self.apply_extend_range_scaling(
                                        child_name,
                                        &p,
                                        base_y,
                                        range_name.as_deref(),
                                        obs_ctx,
                                    )?;
                                    (p, Some(eff_y))
                                }
                                _ => {
                                    let mut vp = Vec::new();
                                    let p = maybe_unwrap_psb(
                                        self.lower_pdf_node(child_name, obs_ctx, &mut vp)?,
                                        unwrap_shape_bin,
                                    );
                                    (p, None)
                                }
                            };
                            let const_mask = self.current_const_mask();
                            let n_par = per_pdf_corrections
                                .get(k)
                                .copied()
                                .unwrap_or_else(|| p.n_free_shape_params(Some(&const_mask)) as f64);
                            (
                                vec![ExpandedMultiPdfBranch {
                                    name: child_name.clone(),
                                    pdf: p,
                                    yield_ref: y_opt,
                                    exact_penalty: *correction * n_par,
                                    is_default: true,
                                }],
                                Vec::new(),
                            )
                        } else {
                            self.expand_multipdf_node(
                                child_name,
                                obs_ctx,
                                unwrap_shape_bin,
                                visiting,
                            )?
                        };
                        for c in child_cats {
                            if !cats_seen.contains(&c) {
                                cats_seen.push(c);
                            }
                        }
                        for b in &mut child_branches {
                            b.is_default = b.is_default && (k == default_pos);
                            if child_has_mp {
                                b.name = format!("{child_name}/{}", b.name);
                            }
                        }
                        out_branches.extend(child_branches);
                        if out_branches.len() > MAX_EXPANDED_BRANCHES {
                            return Err(format!(
                                "nested RooMultiPdf '{pdf_name}' exceeds {MAX_EXPANDED_BRANCHES} expanded candidate combinations"
                            ));
                        }
                    }
                    Ok((out_branches, cats_seen))
                }
            }
            RooPdfDef::ExtendPdf {
                pdf: inner,
                norm,
                range_name,
            } => {
                let mut vf = Vec::new();
                let base_y = self.resolve_param_ref(norm, obs_ctx, &mut vf)?;
                let rng = range_name.as_deref().filter(|s| !s.is_empty());
                let (mut branches, cats_seen) =
                    self.expand_multipdf_node(inner, obs_ctx, unwrap_shape_bin, visiting)?;
                for b in &mut branches {
                    let eff_y = self.apply_extend_range_scaling(
                        pdf_name,
                        &b.pdf,
                        base_y.clone(),
                        rng,
                        obs_ctx,
                    )?;
                    b.yield_ref = Some(eff_y);
                }
                Ok((branches, cats_seen))
            }
            RooPdfDef::ParametricShapeBinPdf {
                pdf: inner,
                observable,
                bin_edges,
            } => {
                let edges = if bin_edges.len() >= 2 {
                    bin_edges.clone()
                } else if let Some(var) = self.vars.get(observable) {
                    var.bins
                        .as_ref()
                        .map(|b| b.checked_edges())
                        .transpose()?
                        .unwrap_or_default()
                } else {
                    Vec::new()
                };
                let (mut branches, cats_seen) =
                    self.expand_multipdf_node(inner, obs_ctx, false, visiting)?;
                for b in &mut branches {
                    let psb = ParametricShapeBinPdf {
                        pdf: Box::new(b.pdf.clone()),
                        bin_edges: edges.clone(),
                    };
                    psb.validate()?;
                    b.pdf = maybe_unwrap_psb(Pdf::ParametricShapeBin(psb), unwrap_shape_bin);
                }
                Ok((branches, cats_seen))
            }
            RooPdfDef::FftConv {
                x,
                pdf1,
                pdf2,
                buffer_fraction,
                buffer_strategy,
                n_bins,
                shift1,
                shift2,
                ..
            } => {
                let obs_idx = self.obs_idx_of(x, obs_ctx, pdf_name)?;
                let resolved_bins = match n_bins {
                    Some(req) => normalize_fft_bins(*req)?,
                    None => DEFAULT_FFT_BINS,
                };
                let (b1, mut cats1) = self.expand_multipdf_node(pdf1, obs_ctx, false, visiting)?;
                let (b2, cats2) = self.expand_multipdf_node(pdf2, obs_ctx, false, visiting)?;
                for c in cats2 {
                    if !cats1.contains(&c) {
                        cats1.push(c);
                    }
                }
                if b1.len().saturating_mul(b2.len()) > MAX_EXPANDED_BRANCHES {
                    return Err(format!(
                        "nested RooFFTConvPdf '{pdf_name}' exceeds {MAX_EXPANDED_BRANCHES} expanded combinations"
                    ));
                }
                let mut out = Vec::with_capacity(b1.len() * b2.len());
                for left in &b1 {
                    for right in &b2 {
                        let mut fc = FftConvPdf::new(obs_idx, left.pdf.clone(), right.pdf.clone())
                            .with_buffer_fraction(*buffer_fraction)
                            .with_n_bins(resolved_bins)
                            .with_buffer_strategy(BufferStrategy::from_i32(*buffer_strategy))
                            .with_shifts(*shift1, *shift2);
                        if let Some(&(lo, hi)) = obs_ctx.obs_bounds.get(obs_idx) {
                            fc = fc.with_norm_domain(lo, hi);
                        }
                        fc.validate()?;
                        out.push(ExpandedMultiPdfBranch {
                            name: format!("{}*{}", left.name, right.name),
                            pdf: Pdf::FftConv(Box::new(fc)),
                            yield_ref: None,
                            exact_penalty: left.exact_penalty + right.exact_penalty,
                            is_default: left.is_default && right.is_default,
                        });
                    }
                }
                Ok((out, cats1))
            }
            RooPdfDef::AddPdf {
                pdfs,
                coeffs,
                recursive,
                extended,
                ref_coef_range_name,
            } => {
                let ref_rng = ref_coef_range_name.as_deref().filter(|s| !s.is_empty());
                let ref_domains = match ref_rng {
                    Some(rng) => Some(self.resolve_pdf_named_ranges(pdf_name, rng, obs_ctx)?),
                    None => None,
                };
                let mut child_lists = Vec::with_capacity(pdfs.len());
                let mut cats_seen = Vec::new();
                for child_name in pdfs {
                    let (branches, c_cats) =
                        self.expand_multipdf_node(child_name, obs_ctx, false, visiting)?;
                    for c in c_cats {
                        if !cats_seen.contains(&c) {
                            cats_seen.push(c);
                        }
                    }
                    child_lists.push(branches);
                }
                let mut vf = Vec::new();
                let mut resolved_coeffs = Vec::with_capacity(coeffs.len());
                for c in coeffs {
                    resolved_coeffs.push(self.resolve_param_ref(c, obs_ctx, &mut vf)?);
                }
                let has_rec_func = coeffs
                    .iter()
                    .any(|c| matches!(self.graph.func(c), Some(RooFuncDef::RecursiveFraction(_))));
                let mut combos: Vec<Vec<usize>> = vec![Vec::new()];
                for blist in &child_lists {
                    if combos.len().saturating_mul(blist.len()) > MAX_EXPANDED_BRANCHES {
                        return Err(format!(
                            "nested RooAddPdf '{pdf_name}' exceeds {MAX_EXPANDED_BRANCHES} expanded combinations"
                        ));
                    }
                    let mut next = Vec::with_capacity(combos.len() * blist.len());
                    for prefix in &combos {
                        for idx in 0..blist.len() {
                            let mut row = prefix.clone();
                            row.push(idx);
                            next.push(row);
                        }
                    }
                    combos = next;
                }
                let mut out = Vec::with_capacity(combos.len());
                for combo in combos {
                    let mut lowered_pdfs = Vec::with_capacity(pdfs.len());
                    let mut ext_yields = Vec::with_capacity(pdfs.len());
                    let mut names = Vec::with_capacity(pdfs.len());
                    let mut pen = 0.0_f64;
                    let mut is_def = true;
                    for (slot_i, &b_idx) in combo.iter().enumerate() {
                        let b = &child_lists[slot_i][b_idx];
                        lowered_pdfs.push(b.pdf.clone());
                        ext_yields.push(b.yield_ref.clone());
                        if child_lists[slot_i].len() > 1 {
                            names.push(b.name.clone());
                        }
                        pen += b.exact_penalty;
                        is_def &= b.is_default;
                    }
                    let combined_pdf = build_add_pdf_from_parts(
                        pdf_name,
                        lowered_pdfs,
                        ext_yields,
                        &resolved_coeffs,
                        *recursive,
                        *extended,
                        has_rec_func,
                        ref_domains.as_deref(),
                        &obs_ctx.obs_bounds,
                    )?;
                    let label = if names.is_empty() {
                        pdf_name.to_string()
                    } else {
                        format!("{pdf_name}[{}]", names.join("+"))
                    };
                    out.push(ExpandedMultiPdfBranch {
                        name: label,
                        pdf: maybe_unwrap_psb(combined_pdf, unwrap_shape_bin),
                        yield_ref: None,
                        exact_penalty: pen,
                        is_default: is_def,
                    });
                }
                Ok((out, cats_seen))
            }
            RooPdfDef::ProdPdf {
                pdfs,
                conditional_obs,
            } => {
                let physics_obs: HashSet<String> = obs_ctx.obs_map.keys().cloned().collect();
                let cond_map: HashMap<&str, &[String]> = conditional_obs
                    .iter()
                    .map(|(p, obs)| (p.as_str(), obs.as_slice()))
                    .collect();
                let mut factor_lists: Vec<(Vec<ExpandedMultiPdfBranch>, Option<Vec<usize>>)> =
                    Vec::new();
                let mut cats_seen = Vec::new();
                for child_name in pdfs {
                    if !cond_map.contains_key(child_name.as_str())
                        && self.is_constraint_pdf(child_name, &physics_obs)
                    {
                        self.extract_constraint_pdf(child_name)?;
                        continue;
                    }
                    if let Some(RooPdfDef::ProdPdf { pdfs: inner, .. }) = self.graph.pdf(child_name)
                    {
                        if inner.is_empty() {
                            continue;
                        }
                    }
                    let cobs = if let Some(obs_list) = cond_map.get(child_name.as_str()) {
                        let mut idxs = Vec::with_capacity(obs_list.len());
                        for o in *obs_list {
                            idxs.push(self.obs_idx_of(o, obs_ctx, pdf_name)?);
                        }
                        Some(idxs)
                    } else {
                        None
                    };
                    let (branches, c_cats) =
                        self.expand_multipdf_node(child_name, obs_ctx, false, visiting)?;
                    for c in c_cats {
                        if !cats_seen.contains(&c) {
                            cats_seen.push(c);
                        }
                    }
                    factor_lists.push((branches, cobs));
                }
                if factor_lists.is_empty() {
                    return Err(format!(
                        "nested ProdPdf '{pdf_name}' has no physics PDF factors"
                    ));
                }
                let mut combos: Vec<Vec<usize>> = vec![Vec::new()];
                for (blist, _) in &factor_lists {
                    if combos.len().saturating_mul(blist.len()) > MAX_EXPANDED_BRANCHES {
                        return Err(format!(
                            "nested RooProdPdf '{pdf_name}' exceeds {MAX_EXPANDED_BRANCHES} expanded combinations"
                        ));
                    }
                    let mut next = Vec::with_capacity(combos.len() * blist.len());
                    for prefix in &combos {
                        for idx in 0..blist.len() {
                            let mut row = prefix.clone();
                            row.push(idx);
                            next.push(row);
                        }
                    }
                    combos = next;
                }
                let mut out = Vec::with_capacity(combos.len());
                for combo in combos {
                    let mut factors = Vec::with_capacity(factor_lists.len());
                    let mut names = Vec::new();
                    let mut pen = 0.0_f64;
                    let mut is_def = true;
                    for (fi, &b_idx) in combo.iter().enumerate() {
                        let b = &factor_lists[fi].0[b_idx];
                        factors.push(ProdFactor {
                            pdf: b.pdf.clone(),
                            conditional_obs: factor_lists[fi].1.clone(),
                        });
                        if factor_lists[fi].0.len() > 1 {
                            names.push(b.name.clone());
                        }
                        pen += b.exact_penalty;
                        is_def &= b.is_default;
                    }
                    let pdf = if factors.len() == 1 && factors[0].conditional_obs.is_none() {
                        factors.remove(0).pdf
                    } else {
                        Pdf::Prod(ProdPdf::new(factors))
                    };
                    let label = if names.is_empty() {
                        pdf_name.to_string()
                    } else {
                        format!("{pdf_name}[{}]", names.join("*"))
                    };
                    out.push(ExpandedMultiPdfBranch {
                        name: label,
                        pdf: maybe_unwrap_psb(pdf, unwrap_shape_bin),
                        yield_ref: None,
                        exact_penalty: pen,
                        is_default: is_def,
                    });
                }
                Ok((out, cats_seen))
            }
            _ => Err(format!(
                "nested RooMultiPdf inside '{}' is not supported by this node type",
                pdf_name
            )),
        };
        visiting.pop();
        res
    }

    #[allow(clippy::too_many_arguments)]
    fn lower_nested_prod_factors_multipdf(
        &mut self,
        channel_idx: usize,
        component_idx: usize,
        physics_factors: &[String],
        yield_ref: ParamRef,
        obs_ctx: &ChannelObsContext,
        unwrap_shape_bin: bool,
    ) -> Result<ParamComponent, String> {
        const MAX_EXPANDED_BRANCHES: usize = 4096;
        let mut factor_lists = Vec::with_capacity(physics_factors.len());
        let mut cats_seen = Vec::new();
        for f in physics_factors {
            let mut vis = Vec::new();
            let (branches, c_cats) = self.expand_multipdf_node(f, obs_ctx, false, &mut vis)?;
            for c in c_cats {
                if !cats_seen.contains(&c) {
                    cats_seen.push(c);
                }
            }
            factor_lists.push(branches);
        }
        let mut combos: Vec<Vec<usize>> = vec![Vec::new()];
        for blist in &factor_lists {
            if combos.len().saturating_mul(blist.len()) > MAX_EXPANDED_BRANCHES {
                return Err(format!(
                    "nested channel RooProdPdf exceeds {MAX_EXPANDED_BRANCHES} expanded combinations"
                ));
            }
            let mut next = Vec::with_capacity(combos.len() * blist.len());
            for prefix in &combos {
                for idx in 0..blist.len() {
                    let mut row = prefix.clone();
                    row.push(idx);
                    next.push(row);
                }
            }
            combos = next;
        }
        let mut candidates = Vec::with_capacity(combos.len());
        let mut default_index = 0usize;
        for (ci, combo) in combos.into_iter().enumerate() {
            let mut factors = Vec::with_capacity(factor_lists.len());
            let mut names = Vec::new();
            let mut pen = 0.0_f64;
            let mut is_def = true;
            for (fi, b_idx) in combo.into_iter().enumerate() {
                let b = &factor_lists[fi][b_idx];
                factors.push(ProdFactor {
                    pdf: b.pdf.clone(),
                    conditional_obs: None,
                });
                if factor_lists[fi].len() > 1 {
                    names.push(b.name.clone());
                }
                pen += b.exact_penalty;
                is_def &= b.is_default;
            }
            if is_def {
                default_index = ci;
            }
            let pdf = maybe_unwrap_psb(Pdf::Prod(ProdPdf::new(factors)), unwrap_shape_bin);
            candidates.push(CompiledCandidate {
                name: names.join("*"),
                pdf,
                yield_ref: None,
                n_params: Some(pen),
                own_params: Vec::new(),
            });
        }
        let comp_name = physics_factors.join("_x_");
        let index_name = if cats_seen.is_empty() {
            format!("{comp_name}_cat")
        } else {
            cats_seen.join("__")
        };
        let active_pdf = candidates[default_index].pdf.clone();
        self.discrete_slots.push(CompiledDiscreteSlot {
            index_name: index_name.clone(),
            channel_idx,
            component_idx,
            correction: 1.0,
            candidates,
            default_index,
        });
        self.model
            .discrete_indices
            .push((index_name, default_index));
        let is_signal = self.infer_is_signal(&comp_name, &yield_ref);
        Ok(ParamComponent {
            name: comp_name,
            pdf: active_pdf,
            yield_ref,
            is_signal,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn lower_multipdf_component(
        &mut self,
        channel_idx: usize,
        component_idx: usize,
        pdf_name: &str,
        yield_ref: ParamRef,
        outer_range_name: Option<&str>,
        obs_ctx: &ChannelObsContext,
        unwrap_shape_bin: bool,
    ) -> Result<ParamComponent, String> {
        // Fast path: flat (non-nested) RooMultiPdf keeps exact legacy `correction` & `n_params`.
        let is_flat_multipdf = match self.graph.pdf(pdf_name) {
            Some(RooPdfDef::MultiPdf { pdfs, .. }) => {
                !pdfs.iter().any(|c| match self.graph.pdf(c) {
                    Some(RooPdfDef::ExtendPdf { pdf: inner, .. }) => {
                        self.pdf_contains_multipdf(inner)
                    }
                    _ => self.pdf_contains_multipdf(c),
                })
            }
            _ => false,
        };

        if !is_flat_multipdf {
            let mut vis = Vec::new();
            let (branches, cats_seen) =
                self.expand_multipdf_node(pdf_name, obs_ctx, unwrap_shape_bin, &mut vis)?;
            if branches.is_empty() {
                return Err(format!(
                    "nested RooMultiPdf '{pdf_name}' produced 0 branches"
                ));
            }
            let default_index = branches.iter().position(|b| b.is_default).unwrap_or(0);
            let mut candidates = Vec::with_capacity(branches.len());
            for b in branches {
                let eff_yield = if let Some(by) = b.yield_ref {
                    Some(by)
                } else if let Some(rng) = outer_range_name {
                    Some(self.apply_extend_range_scaling(
                        pdf_name,
                        &b.pdf,
                        yield_ref.clone(),
                        Some(rng),
                        obs_ctx,
                    )?)
                } else {
                    None
                };
                candidates.push(CompiledCandidate {
                    name: b.name,
                    pdf: b.pdf,
                    yield_ref: eff_yield,
                    n_params: Some(b.exact_penalty),
                    own_params: Vec::new(),
                });
            }
            let index_name = if cats_seen.is_empty() {
                format!("{pdf_name}_cat")
            } else {
                cats_seen.join("__")
            };
            let active_pdf = candidates[default_index].pdf.clone();
            let active_yield = candidates[default_index]
                .yield_ref
                .clone()
                .unwrap_or(yield_ref);
            self.discrete_slots.push(CompiledDiscreteSlot {
                index_name: index_name.clone(),
                channel_idx,
                component_idx,
                correction: 1.0,
                candidates,
                default_index,
            });
            self.model
                .discrete_indices
                .push((index_name, default_index));
            let is_signal = self.infer_is_signal(pdf_name, &active_yield);
            return Ok(ParamComponent {
                name: pdf_name.to_string(),
                pdf: active_pdf,
                yield_ref: active_yield,
                is_signal,
            });
        }

        let Some(RooPdfDef::MultiPdf {
            cat,
            pdfs,
            correction,
            per_pdf_corrections,
        }) = self.graph.pdf(pdf_name)
        else {
            return Err(format!("expected RooMultiPdf at '{pdf_name}'"));
        };
        if pdfs.is_empty() {
            return Err(format!("RooMultiPdf '{pdf_name}' has no candidate PDFs"));
        }

        let default_index = match self.cats.get(cat) {
            Some(cdef) => {
                let pos = cdef
                    .states
                    .iter()
                    .position(|(_, idx)| *idx == cdef.index)
                    .or_else(|| usize::try_from(cdef.index).ok());
                match pos {
                    Some(p) if p < pdfs.len() => p,
                    _ => {
                        return Err(format!(
                            "RooMultiPdf '{pdf_name}' category '{cat}' active index {} is out of range for {} candidates",
                            cdef.index,
                            pdfs.len()
                        ));
                    }
                }
            }
            None => 0,
        };

        let mut candidates = Vec::with_capacity(pdfs.len());
        for (k, cand_name) in pdfs.iter().enumerate() {
            let (cand_pdf, cand_yield) = match self.graph.pdf(cand_name) {
                Some(RooPdfDef::ExtendPdf {
                    pdf: inner,
                    norm,
                    range_name,
                }) => {
                    let mut vp = Vec::new();
                    let p = maybe_unwrap_psb(
                        self.lower_pdf_node(inner, obs_ctx, &mut vp)?,
                        unwrap_shape_bin,
                    );
                    let mut vf = Vec::new();
                    let base_y = self.resolve_param_ref(norm, obs_ctx, &mut vf)?;
                    let y = self.apply_extend_range_scaling(
                        cand_name,
                        &p,
                        base_y,
                        range_name.as_deref(),
                        obs_ctx,
                    )?;
                    (p, Some(y))
                }
                _ => {
                    let mut vp = Vec::new();
                    let p = maybe_unwrap_psb(
                        self.lower_pdf_node(cand_name, obs_ctx, &mut vp)?,
                        unwrap_shape_bin,
                    );
                    let y = if let Some(rng) = outer_range_name {
                        Some(self.apply_extend_range_scaling(
                            pdf_name,
                            &p,
                            yield_ref.clone(),
                            Some(rng),
                            obs_ctx,
                        )?)
                    } else {
                        None
                    };
                    (p, y)
                }
            };
            candidates.push(CompiledCandidate {
                name: cand_name.clone(),
                pdf: cand_pdf,
                yield_ref: cand_yield,
                n_params: per_pdf_corrections.get(k).copied(),
                own_params: Vec::new(), // populated after all channels are compiled
            });
        }

        let active_pdf = candidates[default_index].pdf.clone();
        let active_yield = candidates[default_index]
            .yield_ref
            .clone()
            .unwrap_or(yield_ref);

        self.discrete_slots.push(CompiledDiscreteSlot {
            index_name: cat.clone(),
            channel_idx,
            component_idx,
            correction: *correction,
            candidates,
            default_index,
        });
        self.model
            .discrete_indices
            .push((cat.clone(), default_index));

        let is_signal = self.infer_is_signal(pdf_name, &active_yield);
        Ok(ParamComponent {
            name: pdf_name.to_string(),
            pdf: active_pdf,
            yield_ref: active_yield,
            is_signal,
        })
    }

    fn infer_is_signal(&self, name: &str, yield_ref: &ParamRef) -> bool {
        let mut p_indices = Vec::new();
        yield_ref.collect_params(&mut p_indices);
        for idx in p_indices {
            if let Some(pname) = self.model.names.get(idx) {
                if self.is_poi_name(pname) {
                    return true;
                }
            }
        }
        let lower = name.to_ascii_lowercase();
        lower.starts_with("shapesig_")
            || lower.starts_with("sig_")
            || lower == "sig"
            || lower == "signal"
    }

    // -------------------------------------------------------------------------
    // All 23 RooPdfDef Variants Lowering
    // -------------------------------------------------------------------------

    fn obs_idx_of(
        &self,
        name: &str,
        obs_ctx: &ChannelObsContext,
        pdf_name: &str,
    ) -> Result<usize, String> {
        obs_ctx.obs_map.get(name).copied().ok_or_else(|| {
            format!(
                "PDF '{pdf_name}' observable '{name}' is not present in channel observables {:?}",
                obs_ctx.obs_map.keys().collect::<Vec<_>>()
            )
        })
    }

    fn lower_pdf_node(
        &mut self,
        pdf_name: &str,
        obs_ctx: &ChannelObsContext,
        visiting_pdfs: &mut Vec<String>,
    ) -> Result<Pdf, String> {
        if visiting_pdfs.iter().any(|v| v == pdf_name) {
            let chain = visiting_pdfs
                .iter()
                .cloned()
                .chain(std::iter::once(pdf_name.to_string()))
                .collect::<Vec<_>>()
                .join(" -> ");
            return Err(format!("cyclic PDF reference detected: {chain}"));
        }
        let Some(def) = self.graph.pdf(pdf_name) else {
            return Err(format!(
                "PDF '{pdf_name}' not found in workspace '{}'",
                self.graph.name
            ));
        };

        visiting_pdfs.push(pdf_name.to_string());
        let res = self.lower_pdf_def(pdf_name, def, obs_ctx, visiting_pdfs);
        visiting_pdfs.pop();
        res
    }

    fn lower_pdf_def(
        &mut self,
        pdf_name: &str,
        def: &RooPdfDef,
        obs_ctx: &ChannelObsContext,
        visiting_pdfs: &mut Vec<String>,
    ) -> Result<Pdf, String> {
        let mut vf = Vec::new();
        match def {
            RooPdfDef::Gaussian { x, mean, sigma } => {
                let obs_idx = self.obs_idx_of(x, obs_ctx, pdf_name)?;
                let mean = self.resolve_param_ref(mean, obs_ctx, &mut vf)?;
                let sigma = self.resolve_param_ref(sigma, obs_ctx, &mut vf)?;
                Ok(Pdf::Gaussian(Gaussian {
                    obs_idx,
                    mean,
                    sigma,
                }))
            }
            RooPdfDef::CrystalBall {
                x,
                mean,
                sigma,
                alpha,
                n,
            } => {
                let obs_idx = self.obs_idx_of(x, obs_ctx, pdf_name)?;
                let mean = self.resolve_param_ref(mean, obs_ctx, &mut vf)?;
                let sigma = self.resolve_param_ref(sigma, obs_ctx, &mut vf)?;
                let alpha = self.resolve_param_ref(alpha, obs_ctx, &mut vf)?;
                let n = self.resolve_param_ref(n, obs_ctx, &mut vf)?;
                Ok(Pdf::CrystalBall(CrystalBall {
                    obs_idx,
                    mean,
                    sigma,
                    alpha,
                    n,
                }))
            }
            RooPdfDef::DoubleCrystalBall {
                x,
                mean,
                sigma,
                sigma_r,
                alpha_l,
                n_l,
                alpha_r,
                n_r,
            } => {
                let obs_idx = self.obs_idx_of(x, obs_ctx, pdf_name)?;
                let mean_r = self.resolve_param_ref(mean, obs_ctx, &mut vf)?;
                let sigma_l_r = self.resolve_param_ref(sigma, obs_ctx, &mut vf)?;
                let al_r = self.resolve_param_ref(alpha_l, obs_ctx, &mut vf)?;
                let nl_r = self.resolve_param_ref(n_l, obs_ctx, &mut vf)?;
                let ar_r = self.resolve_param_ref(alpha_r, obs_ctx, &mut vf)?;
                let nr_r = self.resolve_param_ref(n_r, obs_ctx, &mut vf)?;
                let asym_sigma_r = match sigma_r {
                    Some(sr) if sr != sigma => Some(self.resolve_param_ref(sr, obs_ctx, &mut vf)?),
                    _ => None,
                };
                if let Some(sr_r) = asym_sigma_r {
                    if sr_r != sigma_l_r {
                        return build_asymmetric_dcb_pdf(
                            obs_idx, mean_r, sigma_l_r, sr_r, al_r, nl_r, ar_r, nr_r,
                        );
                    }
                }
                Ok(Pdf::DoubleCrystalBall(DoubleCrystalBall {
                    obs_idx,
                    mean: mean_r,
                    sigma: sigma_l_r,
                    alpha_l: al_r,
                    n_l: nl_r,
                    alpha_r: ar_r,
                    n_r: nr_r,
                }))
            }
            RooPdfDef::Voigtian {
                x,
                mean,
                width,
                sigma,
            } => {
                let obs_idx = self.obs_idx_of(x, obs_ctx, pdf_name)?;
                let mean = self.resolve_param_ref(mean, obs_ctx, &mut vf)?;
                let width = self.resolve_param_ref(width, obs_ctx, &mut vf)?;
                let sigma = self.resolve_param_ref(sigma, obs_ctx, &mut vf)?;
                Ok(Pdf::Voigtian(Voigtian {
                    obs_idx,
                    mean,
                    width,
                    sigma,
                }))
            }
            RooPdfDef::BreitWigner { x, mean, width } => {
                let obs_idx = self.obs_idx_of(x, obs_ctx, pdf_name)?;
                let mean = self.resolve_param_ref(mean, obs_ctx, &mut vf)?;
                let width = self.resolve_param_ref(width, obs_ctx, &mut vf)?;
                Ok(Pdf::BreitWigner(BreitWigner {
                    obs_idx,
                    mean,
                    width,
                }))
            }
            RooPdfDef::Landau { x, mean, sigma } => {
                let obs_idx = self.obs_idx_of(x, obs_ctx, pdf_name)?;
                let mpv = self.resolve_param_ref(mean, obs_ctx, &mut vf)?;
                let sigma = self.resolve_param_ref(sigma, obs_ctx, &mut vf)?;
                Ok(Pdf::Landau(Landau {
                    obs_idx,
                    mpv,
                    sigma,
                }))
            }
            RooPdfDef::Argus { x, m0, c, p } => {
                let obs_idx = self.obs_idx_of(x, obs_ctx, pdf_name)?;
                let m0 = self.resolve_param_ref(m0, obs_ctx, &mut vf)?;
                let c = self.resolve_param_ref(c, obs_ctx, &mut vf)?;
                let p = self.resolve_param_ref(p, obs_ctx, &mut vf)?;
                Ok(Pdf::Argus(Argus { obs_idx, m0, c, p }))
            }
            RooPdfDef::Exponential { x, lambda, negate } => {
                let obs_idx = self.obs_idx_of(x, obs_ctx, pdf_name)?;
                let lam = self.resolve_param_ref(lambda, obs_ctx, &mut vf)?;
                let lam = if *negate { negate_param_ref(lam) } else { lam };
                Ok(Pdf::Exponential(Exponential {
                    obs_idx,
                    lambda: lam,
                }))
            }
            RooPdfDef::SumExp { x, terms } => {
                let obs_idx = self.obs_idx_of(x, obs_ctx, pdf_name)?;
                let mut lowered = Vec::with_capacity(terms.len());
                for (c, l) in terms {
                    let cr = self.resolve_param_ref(c, obs_ctx, &mut vf)?;
                    let lr = self.resolve_param_ref(l, obs_ctx, &mut vf)?;
                    lowered.push((cr, lr));
                }
                Ok(Pdf::SumExp(SumExp {
                    obs_idx,
                    terms: lowered,
                }))
            }
            RooPdfDef::PowerLaw { x, exponent } => {
                let obs_idx = self.obs_idx_of(x, obs_ctx, pdf_name)?;
                let alpha = self.resolve_param_ref(exponent, obs_ctx, &mut vf)?;
                Ok(Pdf::PowerLaw(PowerLaw { obs_idx, alpha }))
            }
            RooPdfDef::Laurent { x, terms } => {
                let obs_idx = self.obs_idx_of(x, obs_ctx, pdf_name)?;
                let mut coeffs = Vec::with_capacity(terms.len());
                let mut powers = Vec::with_capacity(terms.len());
                for (c, p) in terms {
                    coeffs.push(self.resolve_param_ref(c, obs_ctx, &mut vf)?);
                    powers.push(*p);
                }
                Ok(Pdf::Laurent(Laurent {
                    obs_idx,
                    coeffs,
                    powers,
                }))
            }
            RooPdfDef::Dijet { x, sqrt_s, params } => {
                let obs_idx = self.obs_idx_of(x, obs_ctx, pdf_name)?;
                let mut p_refs = Vec::with_capacity(params.len());
                for p in params {
                    p_refs.push(self.resolve_param_ref(p, obs_ctx, &mut vf)?);
                }
                Ok(Pdf::Dijet(Dijet {
                    obs_idx,
                    sqrt_s: *sqrt_s,
                    params: p_refs,
                }))
            }
            RooPdfDef::Bernstein {
                x,
                coeffs,
                xmin,
                xmax,
                squared,
                implicit_c0,
            } => {
                let obs_idx = self.obs_idx_of(x, obs_ctx, pdf_name)?;
                let (def_min, def_max) = obs_ctx
                    .obs_bounds
                    .get(obs_idx)
                    .copied()
                    .ok_or_else(|| format!("Bernstein '{pdf_name}' missing observable bounds"))?;
                let x_min = xmin.unwrap_or(def_min);
                let x_max = xmax.unwrap_or(def_max);
                let mut c_refs = Vec::with_capacity(coeffs.len() + usize::from(*implicit_c0));
                if *implicit_c0 {
                    c_refs.push(ParamRef::Const(1.0));
                }
                for c in coeffs {
                    c_refs.push(self.resolve_param_ref(c, obs_ctx, &mut vf)?);
                }
                Ok(Pdf::Bernstein(Bernstein {
                    obs_idx,
                    x_min,
                    x_max,
                    coeffs: c_refs,
                    squared_coeffs: *squared,
                }))
            }
            RooPdfDef::Chebychev { x, coeffs } => {
                let obs_idx = self.obs_idx_of(x, obs_ctx, pdf_name)?;
                let (x_min, x_max) = obs_ctx
                    .obs_bounds
                    .get(obs_idx)
                    .copied()
                    .ok_or_else(|| format!("Chebychev '{pdf_name}' missing observable bounds"))?;
                let mut c_refs = Vec::with_capacity(coeffs.len());
                for c in coeffs {
                    c_refs.push(self.resolve_param_ref(c, obs_ctx, &mut vf)?);
                }
                Ok(Pdf::Chebychev(Chebychev {
                    obs_idx,
                    x_min,
                    x_max,
                    coeffs: c_refs,
                }))
            }
            RooPdfDef::Polynomial {
                x,
                coeffs,
                lowest_order,
            } => {
                let obs_idx = self.obs_idx_of(x, obs_ctx, pdf_name)?;
                let mut c_refs = Vec::with_capacity(coeffs.len());
                for c in coeffs {
                    c_refs.push(self.resolve_param_ref(c, obs_ctx, &mut vf)?);
                }
                build_polynomial_pdf(obs_idx, c_refs, *lowest_order)
            }
            RooPdfDef::GenericPdf {
                formula,
                dependents,
            } => {
                let mut eff_deps = dependents.clone();
                let mut known = self.known_symbols.clone();
                for o in obs_ctx.obs_map.keys() {
                    known.insert(o.clone());
                }
                let rewritten = rewrite_roofit_formula(formula, &mut eff_deps, &known)
                    .map_err(|e| format!("GenericPdf '{pdf_name}': {e}"))?;
                let mut bindings = Vec::with_capacity(eff_deps.len());
                for dep in &eff_deps {
                    if let Some(&oi) = obs_ctx.obs_map.get(dep) {
                        bindings.push(GenericArg::Obs(oi));
                    } else {
                        let pr = self.resolve_param_ref(dep, obs_ctx, &mut vf)?;
                        bindings.push(GenericArg::Param(pr));
                    }
                }
                let gp = GenericPdf::from_str(&rewritten, bindings).map_err(|e| {
                    format!("GenericPdf '{pdf_name}' ('{formula}' -> '{rewritten}'): {e}")
                })?;
                Ok(Pdf::Generic(gp))
            }
            RooPdfDef::HistPdf {
                observables,
                data_hist,
                interpolation_order,
            } => {
                if observables.len() != 1 {
                    return Err(format!(
                        "HistPdf '{pdf_name}' has {} observables; only 1D HistPdf is supported",
                        observables.len()
                    ));
                }
                let obs_idx = self.obs_idx_of(&observables[0], obs_ctx, pdf_name)?;
                let dh = self.graph.datahist(data_hist).ok_or_else(|| {
                    format!(
                        "HistPdf '{pdf_name}' references missing RooDataHist '{data_hist}'"
                    )
                })?;
                if dh.bin_edges.is_empty() {
                    return Err(format!(
                        "HistPdf '{pdf_name}' RooDataHist '{data_hist}' has no bin edges"
                    ));
                }
                let interpolation = match *interpolation_order {
                    0 => HistInterpolation::PiecewiseConstant,
                    1 => HistInterpolation::Linear,
                    order if order >= 2 => HistInterpolation::Polynomial(order as usize),
                    order => {
                        return Err(format!(
                            "HistPdf '{pdf_name}' has invalid negative interpolation_order={order}"
                        ));
                    }
                };
                let hp = HistPdf {
                    obs_idx,
                    bin_edges: dh.bin_edges[0].clone(),
                    bin_contents: dh.weights.clone(),
                    interpolation,
                };
                hp.validate()?;
                Ok(Pdf::Hist(hp))
            }
            RooPdfDef::ParametricShapeBinPdf {
                pdf: inner_name,
                observable,
                bin_edges,
            } => {
                let inner_pdf = self.lower_pdf_node(inner_name, obs_ctx, visiting_pdfs)?;
                let edges = if bin_edges.len() >= 2 {
                    bin_edges.clone()
                } else if let Some(var) = self.vars.get(observable) {
                    var.bins
                        .as_ref()
                        .map(|b| b.checked_edges())
                        .transpose()?
                        .unwrap_or_default()
                } else {
                    Vec::new()
                };
                let psb = ParametricShapeBinPdf {
                    pdf: Box::new(inner_pdf),
                    bin_edges: edges,
                };
                psb.validate()?;
                Ok(Pdf::ParametricShapeBin(psb))
            }
            RooPdfDef::ExtendPdf {
                pdf: inner_name,
                range_name,
                ..
            } => {
                if let Some(rng) = range_name.as_deref().filter(|s| !s.is_empty()) {
                    let _ = self.resolve_pdf_named_ranges(pdf_name, rng, obs_ctx)?;
                }
                self.lower_pdf_node(inner_name, obs_ctx, visiting_pdfs)
            }
            RooPdfDef::AddPdf {
                pdfs,
                coeffs,
                recursive,
                extended,
                ref_coef_range_name,
            } => {
                let ref_domains = match ref_coef_range_name.as_deref().filter(|s| !s.is_empty()) {
                    Some(rng) => Some(self.resolve_pdf_named_ranges(pdf_name, rng, obs_ctx)?),
                    None => None,
                };
                if pdfs.is_empty() {
                    return Err(format!("RooAddPdf '{pdf_name}' has no component PDFs"));
                }
                let mut lowered_pdfs = Vec::with_capacity(pdfs.len());
                let mut extracted_ext_yields: Vec<Option<ParamRef>> = Vec::with_capacity(pdfs.len());
                for child_name in pdfs {
                    if let Some(RooPdfDef::ExtendPdf {
                        pdf: inner,
                        norm,
                        range_name,
                    }) = self.graph.pdf(child_name)
                    {
                        let child_pdf = self.lower_pdf_node(inner, obs_ctx, visiting_pdfs)?;
                        let base_y = self.resolve_param_ref(norm, obs_ctx, &mut vf)?;
                        let eff_y = self.apply_extend_range_scaling(
                            child_name,
                            &child_pdf,
                            base_y,
                            range_name.as_deref(),
                            obs_ctx,
                        )?;
                        lowered_pdfs.push(child_pdf);
                        extracted_ext_yields.push(Some(eff_y));
                    } else {
                        lowered_pdfs.push(self.lower_pdf_node(child_name, obs_ctx, visiting_pdfs)?);
                        extracted_ext_yields.push(None);
                    }
                }

                let mut resolved_coeffs = Vec::with_capacity(coeffs.len());
                for c in coeffs {
                    resolved_coeffs.push(self.resolve_param_ref(c, obs_ctx, &mut vf)?);
                }
                let has_rec_func = coeffs
                    .iter()
                    .any(|c| matches!(self.graph.func(c), Some(RooFuncDef::RecursiveFraction(_))));
                build_add_pdf_from_parts(
                    pdf_name,
                    lowered_pdfs,
                    extracted_ext_yields,
                    &resolved_coeffs,
                    *recursive,
                    *extended,
                    has_rec_func,
                    ref_domains.as_deref(),
                    &obs_ctx.obs_bounds,
                )
            }
            RooPdfDef::ProdPdf {
                pdfs,
                conditional_obs,
            } => {
                let physics_obs: HashSet<String> = obs_ctx.obs_map.keys().cloned().collect();
                let cond_map: HashMap<&str, &[String]> = conditional_obs
                    .iter()
                    .map(|(p, obs)| (p.as_str(), obs.as_slice()))
                    .collect();
                let mut factors = Vec::new();
                for child_name in pdfs {
                    if !cond_map.contains_key(child_name.as_str())
                        && self.is_constraint_pdf(child_name, &physics_obs)
                    {
                        self.extract_constraint_pdf(child_name)?;
                        continue;
                    }
                    if let Some(RooPdfDef::ProdPdf { pdfs: inner, .. }) = self.graph.pdf(child_name)
                    {
                        if inner.is_empty() {
                            continue;
                        }
                    }
                    let child_pdf = self.lower_pdf_node(child_name, obs_ctx, visiting_pdfs)?;
                    let cobs = if let Some(obs_list) = cond_map.get(child_name.as_str()) {
                        let mut idxs = Vec::with_capacity(obs_list.len());
                        for o in *obs_list {
                            idxs.push(self.obs_idx_of(o, obs_ctx, pdf_name)?);
                        }
                        Some(idxs)
                    } else {
                        None
                    };
                    factors.push(ProdFactor {
                        pdf: child_pdf,
                        conditional_obs: cobs,
                    });
                }
                if factors.is_empty() {
                    return Err(format!(
                        "ProdPdf '{pdf_name}' has no physics PDF factors after constraint extraction"
                    ));
                }
                if factors.len() == 1 && factors[0].conditional_obs.is_none() {
                    return Ok(factors.remove(0).pdf);
                }
                Ok(Pdf::Prod(ProdPdf::new(factors)))
            }
            RooPdfDef::MultiPdf { cat, .. } => Err(format!(
                "nested RooMultiPdf '{pdf_name}' (category '{cat}') below channel component level is not supported (discrete profiling cannot be preserved inside a shape combinator)"
            )),
            RooPdfDef::BifurGauss {
                x,
                mean,
                sigma_l,
                sigma_r,
            } => {
                let obs_idx = self.obs_idx_of(x, obs_ctx, pdf_name)?;
                let mean = self.resolve_param_ref(mean, obs_ctx, &mut vf)?;
                let sigma_l = self.resolve_param_ref(sigma_l, obs_ctx, &mut vf)?;
                let sigma_r = self.resolve_param_ref(sigma_r, obs_ctx, &mut vf)?;
                Ok(Pdf::BifurGauss(BifurGauss {
                    obs_idx,
                    mean,
                    sigma_l,
                    sigma_r,
                }))
            }
            RooPdfDef::Uniform { observables } => {
                if observables.is_empty() {
                    return Err(format!("RooUniform '{pdf_name}' has no observables"));
                }
                let mut obs_indices = Vec::with_capacity(observables.len());
                for o in observables {
                    obs_indices.push(self.obs_idx_of(o, obs_ctx, pdf_name)?);
                }
                Ok(Pdf::Uniform(Uniform { obs_indices }))
            }
            RooPdfDef::Gamma { x, gamma, beta, mu } => {
                let obs_idx = self.obs_idx_of(x, obs_ctx, pdf_name)?;
                let gamma = self.resolve_param_ref(gamma, obs_ctx, &mut vf)?;
                let beta = self.resolve_param_ref(beta, obs_ctx, &mut vf)?;
                let mu = self.resolve_param_ref(mu, obs_ctx, &mut vf)?;
                Ok(Pdf::Gamma(Gamma {
                    obs_idx,
                    gamma,
                    beta,
                    mu,
                }))
            }
            RooPdfDef::Poisson {
                x,
                mean,
                no_rounding,
                protect_negative,
            } => {
                let obs_idx = self.obs_idx_of(x, obs_ctx, pdf_name)?;
                let mean = self.resolve_param_ref(mean, obs_ctx, &mut vf)?;
                Ok(Pdf::Poisson(Poisson {
                    obs_idx,
                    mean,
                    no_rounding: *no_rounding,
                    protect_negative: *protect_negative,
                }))
            }
            RooPdfDef::ParametricHist {
                x,
                pars,
                bin_edges,
                morph_coeffs,
                smooth_region,
                morph_diffs,
                morph_sums,
            } => {
                let tpl = self.lower_parametric_hist_template(
                    pdf_name,
                    x,
                    pars,
                    bin_edges,
                    morph_coeffs,
                    *smooth_region,
                    morph_diffs,
                    morph_sums,
                    obs_ctx,
                )?;
                let ph = ParametricHistPdf {
                    obs_idx: tpl.obs_idx,
                    bin_edges: tpl.bin_edges,
                    bin_yields: tpl.bin_yields,
                    min_bin_yield: tpl.min_bin_yield,
                };
                ph.validate()?;
                Ok(Pdf::ParametricHist(ph))
            }
            RooPdfDef::RealSumPdf {
                funcs,
                coeffs,
                extended,
                do_floor,
            } => {
                let (pdf, _) =
                    self.lower_real_sum_pdf(pdf_name, funcs, coeffs, *extended, *do_floor, obs_ctx)?;
                Ok(pdf)
            }
            RooPdfDef::FftConv {
                x,
                pdf1,
                pdf2,
                buffer_fraction,
                buffer_strategy,
                n_bins,
                shift1,
                shift2,
                ..
            } => {
                let obs_idx = self.obs_idx_of(x, obs_ctx, pdf_name)?;
                let phys = self.lower_pdf_node(pdf1, obs_ctx, visiting_pdfs)?;
                let res = self.lower_pdf_node(pdf2, obs_ctx, visiting_pdfs)?;
                let resolved_bins = match n_bins {
                    Some(req) => normalize_fft_bins(*req)?,
                    None => DEFAULT_FFT_BINS,
                };
                let mut fc = FftConvPdf::new(obs_idx, phys, res)
                    .with_buffer_fraction(*buffer_fraction)
                    .with_n_bins(resolved_bins)
                    .with_buffer_strategy(BufferStrategy::from_i32(*buffer_strategy))
                    .with_shifts(*shift1, *shift2);
                if let Some(&(lo, hi)) = obs_ctx.obs_bounds.get(obs_idx) {
                    fc = fc.with_norm_domain(lo, hi);
                }
                fc.validate()?;
                Ok(Pdf::FftConv(Box::new(fc)))
            }
            RooPdfDef::FastVerticalInterpHistPdf2D {
                x,
                y,
                coefs,
                funcs,
                smooth_region,
                smooth_algo,
                conditional,
                inline_x_edges,
                inline_y_edges,
                inline_nominal,
                inline_morph_diffs,
                inline_morph_sums,
            } => self.lower_fast_vertical_interp_2d(
                pdf_name,
                x,
                y,
                coefs,
                funcs,
                *smooth_region,
                *smooth_algo,
                *conditional,
                inline_x_edges,
                inline_y_edges,
                inline_nominal,
                inline_morph_diffs,
                inline_morph_sums,
                obs_ctx,
                visiting_pdfs,
            ),
            RooPdfDef::ModZ {
                x,
                a,
                b,
                c,
                m,
                w,
                bern_coeffs,
                xmin,
                xmax,
            } => {
                let obs_idx = self.obs_idx_of(x, obs_ctx, pdf_name)?;
                let a_ref = self.resolve_param_ref(a, obs_ctx, &mut vf)?;
                let b_ref = match b {
                    Some(s) => self.resolve_param_ref(s, obs_ctx, &mut vf)?,
                    None => ParamRef::Const(0.0),
                };
                let c_ref = match c {
                    Some(s) => self.resolve_param_ref(s, obs_ctx, &mut vf)?,
                    None => ParamRef::Const(2.0),
                };
                let m_ref = match m {
                    Some(s) => self.resolve_param_ref(s, obs_ctx, &mut vf)?,
                    None => ParamRef::Const(91.2),
                };
                let w_ref = match w {
                    Some(s) => self.resolve_param_ref(s, obs_ctx, &mut vf)?,
                    None => ParamRef::Const(2.5),
                };
                let mut bc_refs = Vec::with_capacity(bern_coeffs.len());
                for bc in bern_coeffs {
                    bc_refs.push(self.resolve_param_ref(bc, obs_ctx, &mut vf)?);
                }
                let dom_bounds = obs_ctx.obs_bounds.get(obs_idx).copied();
                let lo = xmin.or_else(|| dom_bounds.map(|d| d.0));
                let hi = xmax.or_else(|| dom_bounds.map(|d| d.1));
                Ok(Pdf::ModZ(ModZPdf {
                    obs_idx,
                    a: a_ref,
                    b: b_ref,
                    c: c_ref,
                    m: m_ref,
                    w: w_ref,
                    bern_coeffs: bc_refs,
                    xmin: lo,
                    xmax: hi,
                }))
            }
            RooPdfDef::SumTwoExp { x, a1, a2, f, .. } => {
                let obs_idx = self.obs_idx_of(x, obs_ctx, pdf_name)?;
                let a1_ref = self.resolve_param_ref(a1, obs_ctx, &mut vf)?;
                let a2_ref = self.resolve_param_ref(a2, obs_ctx, &mut vf)?;
                let f_ref = self.resolve_param_ref(f, obs_ctx, &mut vf)?;
                let norm_domain = obs_ctx.obs_bounds.get(obs_idx).copied();
                Ok(Pdf::SumTwoExp(SumTwoExpPdf {
                    obs_idx,
                    a1: a1_ref,
                    a2: a2_ref,
                    f: f_ref,
                    norm_domain,
                }))
            }
            RooPdfDef::Lognormal {
                x,
                m0,
                k,
                use_standard_parametrization,
            } => {
                let obs_idx = self.obs_idx_of(x, obs_ctx, pdf_name)?;
                let m0_ref = self.resolve_param_ref(m0, obs_ctx, &mut vf)?;
                let k_ref = self.resolve_param_ref(k, obs_ctx, &mut vf)?;
                Ok(Pdf::Lognormal(Lognormal {
                    obs_idx,
                    m0: m0_ref,
                    k: k_ref,
                    use_standard_parametrization: *use_standard_parametrization,
                }))
            }
            RooPdfDef::Novosibirsk {
                x,
                peak,
                width,
                tail,
            } => {
                let obs_idx = self.obs_idx_of(x, obs_ctx, pdf_name)?;
                let peak_ref = self.resolve_param_ref(peak, obs_ctx, &mut vf)?;
                let width_ref = self.resolve_param_ref(width, obs_ctx, &mut vf)?;
                let tail_ref = self.resolve_param_ref(tail, obs_ctx, &mut vf)?;
                Ok(Pdf::Novosibirsk(Novosibirsk {
                    obs_idx,
                    peak: peak_ref,
                    width: width_ref,
                    tail: tail_ref,
                }))
            }
            RooPdfDef::Johnson {
                x,
                mu,
                lambda,
                gamma,
                delta,
                mass_threshold,
            } => {
                let obs_idx = self.obs_idx_of(x, obs_ctx, pdf_name)?;
                let mu_ref = self.resolve_param_ref(mu, obs_ctx, &mut vf)?;
                let lambda_ref = self.resolve_param_ref(lambda, obs_ctx, &mut vf)?;
                let gamma_ref = self.resolve_param_ref(gamma, obs_ctx, &mut vf)?;
                let delta_ref = self.resolve_param_ref(delta, obs_ctx, &mut vf)?;
                Ok(Pdf::Johnson(Johnson {
                    obs_idx,
                    mu: mu_ref,
                    lambda: lambda_ref,
                    gamma: gamma_ref,
                    delta: delta_ref,
                    mass_threshold: mass_threshold.unwrap_or(f64::NEG_INFINITY),
                }))
            }
            RooPdfDef::ExpPdf { x, a1, m, offset } => {
                let obs_idx = self.obs_idx_of(x, obs_ctx, pdf_name)?;
                let a1_ref = self.resolve_param_ref(a1, obs_ctx, &mut vf)?;
                let offset_ref = match m {
                    Some(mv) => self.resolve_param_ref(mv, obs_ctx, &mut vf)?,
                    None => ParamRef::Const(if *offset { 91.2 } else { 0.0 }),
                };
                Ok(Pdf::ExpPdf(ExpPdf {
                    obs_idx,
                    a1: a1_ref,
                    offset: offset_ref,
                }))
            }
            RooPdfDef::PowerLawPdf {
                x,
                exponent,
                m,
                offset,
            } => {
                let obs_idx = self.obs_idx_of(x, obs_ctx, pdf_name)?;
                let exp_ref = self.resolve_param_ref(exponent, obs_ctx, &mut vf)?;
                let offset_ref = match m {
                    Some(mv) => self.resolve_param_ref(mv, obs_ctx, &mut vf)?,
                    None => ParamRef::Const(if *offset { 91.2 } else { 0.0 }),
                };
                Ok(Pdf::PowerLawPdf(PowerLawPdf {
                    obs_idx,
                    exponent: exp_ref,
                    offset: offset_ref,
                }))
            }
            RooPdfDef::FastVerticalInterpHistPdf {
                x,
                coefs,
                funcs,
                smooth_region,
                smooth_algo,
                inline_edges,
                inline_nominal,
                inline_morph_diffs,
                inline_morph_sums,
            } => self.lower_fast_vertical_interp_1d(
                pdf_name,
                x,
                coefs,
                funcs,
                *smooth_region,
                *smooth_algo,
                inline_edges,
                inline_nominal,
                inline_morph_diffs,
                inline_morph_sums,
                obs_ctx,
                visiting_pdfs,
            ),
            RooPdfDef::VerticalInterpPdf {
                funcs,
                coefs,
                quadratic_region,
                quadratic_algo,
                pdf_floor,
                ..
            } => {
                let expected = 1 + 2 * coefs.len();
                if funcs.len() != expected {
                    return Err(format!(
                        "VerticalInterpPdf '{pdf_name}': funcs length ({}) != 1 + 2 * coefs ({expected})",
                        funcs.len()
                    ));
                }
                let nominal = self.lower_pdf_node(&funcs[0], obs_ctx, visiting_pdfs)?;
                let obs_list = nominal.observables();
                if obs_list.len() != 1 {
                    return Err(format!(
                        "VerticalInterpPdf '{pdf_name}': nominal PDF '{}' must be 1D (got {} observables)",
                        funcs[0],
                        obs_list.len()
                    ));
                }
                let obs_idx = obs_list[0];
                let mut morphs = Vec::with_capacity(coefs.len());
                for (k, c_name) in coefs.iter().enumerate() {
                    let theta = self.resolve_param_ref(c_name, obs_ctx, &mut vf)?;
                    let up = self.lower_pdf_node(&funcs[2 * k + 1], obs_ctx, visiting_pdfs)?;
                    let dn = self.lower_pdf_node(&funcs[2 * k + 2], obs_ctx, visiting_pdfs)?;
                    morphs.push((theta, up, dn));
                }
                let vip = VerticalInterpPdf {
                    obs_idx,
                    nominal: Box::new(nominal),
                    morphs,
                    quadratic_region: *quadratic_region,
                    quadratic_algo: *quadratic_algo,
                    pdf_floor: *pdf_floor,
                };
                vip.validate()?;
                Ok(Pdf::VerticalInterp(vip))
            }
            RooPdfDef::MultiVarGaussian { .. } => Err(format!(
                "RooMultiVarGaussian '{pdf_name}' is supported as an auxiliary constraint PDF; non-constraint multivariate density over channel observables is not supported"
            )),
            RooPdfDef::Simultaneous { .. } => Err(format!(
                "nested RooSimultaneous '{pdf_name}' inside a channel PDF is not supported"
            )),
            RooPdfDef::Unsupported {
                class_name,
                servers,
            } => Err(format!(
                "unsupported RooFit PDF '{pdf_name}' of C++ class '{class_name}' (servers: {:?})",
                servers
            )),
        }
    }

    // -------------------------------------------------------------------------
    // Binned Template & CMS autoMCStats Lowering Helpers
    // -------------------------------------------------------------------------

    #[allow(clippy::too_many_arguments)]
    fn lower_fast_vertical_interp_1d(
        &mut self,
        pdf_name: &str,
        x: &str,
        coefs: &[String],
        funcs: &[String],
        smooth_region: f64,
        smooth_algo: i32,
        inline_edges: &[f64],
        inline_nominal: &[f64],
        inline_morph_diffs: &[Vec<f64>],
        inline_morph_sums: &[Vec<f64>],
        obs_ctx: &ChannelObsContext,
        visiting_pdfs: &mut Vec<String>,
    ) -> Result<Pdf, String> {
        let obs_idx = self.obs_idx_of(x, obs_ctx, pdf_name)?;
        let mut vf = Vec::new();
        let mut theta_refs = Vec::with_capacity(coefs.len());
        for c in coefs {
            theta_refs.push(self.resolve_param_ref(c, obs_ctx, &mut vf)?);
        }

        let (edges, nominal, morph_diffs, morph_sums) = if !inline_nominal.is_empty() {
            if inline_edges.len() != inline_nominal.len() + 1 {
                return Err(format!(
                    "FastVerticalInterpHistPdf '{pdf_name}': edges length ({}) != nominal.len() + 1 ({})",
                    inline_edges.len(),
                    inline_nominal.len() + 1
                ));
            }
            if inline_morph_diffs.len() != coefs.len() || inline_morph_sums.len() != coefs.len() {
                return Err(format!(
                    "FastVerticalInterpHistPdf '{pdf_name}': morph arrays ({}, {}) do not match coefs ({})",
                    inline_morph_diffs.len(),
                    inline_morph_sums.len(),
                    coefs.len()
                ));
            }
            (
                inline_edges.to_vec(),
                inline_nominal.to_vec(),
                inline_morph_diffs.to_vec(),
                inline_morph_sums.to_vec(),
            )
        } else {
            let expected_funcs = 1 + 2 * coefs.len();
            if funcs.len() != expected_funcs {
                return Err(format!(
                    "FastVerticalInterpHistPdf '{pdf_name}': _funcList length ({}) != 1 + 2 * _coefList ({expected_funcs})",
                    funcs.len()
                ));
            }
            let (nom_edges, nom_dens) =
                self.extract_1d_template_densities(pdf_name, &funcs[0], x, obs_ctx, visiting_pdfs)?;
            let n_bins = nom_dens.len();
            let mut diffs = Vec::with_capacity(coefs.len());
            let mut sums = Vec::with_capacity(coefs.len());
            for k in 0..coefs.len() {
                let (ue, up_dens) = self.extract_1d_template_densities(
                    pdf_name,
                    &funcs[2 * k + 1],
                    x,
                    obs_ctx,
                    visiting_pdfs,
                )?;
                let (de, dn_dens) = self.extract_1d_template_densities(
                    pdf_name,
                    &funcs[2 * k + 2],
                    x,
                    obs_ctx,
                    visiting_pdfs,
                )?;
                if ue.len() != nom_edges.len() || de.len() != nom_edges.len() {
                    return Err(format!(
                        "FastVerticalInterpHistPdf '{pdf_name}' morph {k} template bin count ({} / {}) != nominal ({n_bins})",
                        ue.len().saturating_sub(1),
                        de.len().saturating_sub(1),
                    ));
                }
                let mut dk = vec![0.0_f64; n_bins];
                let mut sk = vec![0.0_f64; n_bins];
                for b in 0..n_bins {
                    let n0 = nom_dens[b];
                    let u0 = up_dens[b];
                    let d0 = dn_dens[b];
                    if smooth_algo < 0 {
                        let hi = if u0 > 0.0 && n0 > 0.0 {
                            (u0 / n0).ln()
                        } else {
                            0.0
                        };
                        let lo = if d0 > 0.0 && n0 > 0.0 {
                            (d0 / n0).ln()
                        } else {
                            0.0
                        };
                        dk[b] = hi - lo;
                        sk[b] = hi + lo;
                    } else {
                        let hi = u0 - n0;
                        let lo = d0 - n0;
                        dk[b] = hi - lo;
                        sk[b] = hi + lo;
                    }
                }
                diffs.push(dk);
                sums.push(sk);
            }
            (nom_edges, nom_dens, diffs, sums)
        };

        let n_bins = nominal.len();
        if n_bins == 0 {
            return Err(format!("FastVerticalInterpHistPdf '{pdf_name}' has 0 bins"));
        }
        let active_bins = self
            .graph
            .active_bins(pdf_name)
            .unwrap_or(n_bins)
            .min(n_bins);
        let widths: Vec<f64> = edges.windows(2).map(|w| w[1] - w[0]).collect();

        let mut bin_yields = Vec::with_capacity(n_bins);
        for b in 0..n_bins {
            if b >= active_bins {
                bin_yields.push(ParamRef::Const(0.0));
                continue;
            }
            let nom = nominal[b];
            let wb = widths[b];
            let mut terms = Vec::new();
            for (k, theta) in theta_refs.iter().enumerate() {
                let d_val = morph_diffs[k].get(b).copied().unwrap_or(0.0);
                let s_val = morph_sums[k].get(b).copied().unwrap_or(0.0);
                if d_val != 0.0 || s_val != 0.0 {
                    terms.push((theta.clone(), d_val, s_val));
                }
            }
            if smooth_algo < 0 {
                if nom <= 0.0 {
                    bin_yields.push(ParamRef::Const(0.0));
                } else if terms.is_empty() {
                    bin_yields.push(ParamRef::Const(nom * wb));
                } else {
                    let log_v = ParamRef::VerticalMorph(Box::new(VerticalMorphBin {
                        nominal: nom.ln(),
                        morphs: terms,
                        smooth_region,
                        floor: -700.0,
                        scale: 1.0,
                    }));
                    let exp_v = compose_expr(
                        Expr::Binary(
                            '*',
                            Box::new(Expr::Number(wb)),
                            Box::new(Expr::Call("exp".to_string(), vec![Expr::Arg(0)])),
                        ),
                        vec![LoweredExpr::from_param_ref(log_v)],
                    );
                    bin_yields.push(exp_v.into_param_ref());
                }
            } else if terms.is_empty() {
                bin_yields.push(ParamRef::Const(nom.max(0.0) * wb));
            } else {
                let floor = if nom > 0.0 { 1e-9 } else { 0.0 };
                bin_yields.push(ParamRef::VerticalMorph(Box::new(VerticalMorphBin {
                    nominal: nom,
                    morphs: terms,
                    smooth_region,
                    floor,
                    scale: wb,
                })));
            }
        }

        let ph = ParametricHistPdf {
            obs_idx,
            bin_edges: edges,
            bin_yields,
            min_bin_yield: 0.0,
        };
        ph.validate()?;
        Ok(Pdf::ParametricHist(ph))
    }

    fn extract_1d_template_densities(
        &mut self,
        parent_name: &str,
        func_name: &str,
        x: &str,
        obs_ctx: &ChannelObsContext,
        visiting_pdfs: &mut Vec<String>,
    ) -> Result<(Vec<f64>, Vec<f64>), String> {
        if let Some(RooPdfDef::HistPdf { data_hist, .. }) = self.graph.pdf(func_name) {
            let dh = self.graph.datahist(data_hist).ok_or_else(|| {
                format!(
                    "FastVerticalInterpHistPdf '{parent_name}': template '{func_name}' references missing RooDataHist '{data_hist}'"
                )
            })?;
            let edges = dh.bin_edges.first().ok_or_else(|| {
                format!(
                    "FastVerticalInterpHistPdf '{parent_name}': RooDataHist '{data_hist}' has no bin edges"
                )
            })?;
            let n_bins = edges.len().saturating_sub(1);
            if n_bins == 0 || dh.weights.len() != n_bins {
                return Err(format!(
                    "FastVerticalInterpHistPdf '{parent_name}': RooDataHist '{data_hist}' weights ({}) != n_bins ({n_bins})",
                    dh.weights.len()
                ));
            }
            let total: f64 = dh.weights.iter().map(|&w| w.max(0.0)).sum();
            let norm = if total > 0.0 { total } else { 1.0 };
            let densities: Vec<f64> = dh
                .weights
                .iter()
                .zip(edges.windows(2))
                .map(|(&w, ab)| w.max(0.0) / (norm * (ab[1] - ab[0])))
                .collect();
            return Ok((edges.clone(), densities));
        }

        let edges = self
            .vars
            .get(x)
            .and_then(|v| v.bins.as_ref())
            .map(|b| b.checked_edges())
            .transpose()?
            .unwrap_or_default();
        if edges.len() < 2 {
            return Err(format!(
                "FastVerticalInterpHistPdf '{parent_name}': template '{func_name}' requires valid 1D binning on '{x}'"
            ));
        }
        let child_pdf = self.lower_pdf_node(func_name, obs_ctx, visiting_pdfs)?;
        let (probs, _) = child_pdf.bin_integrals_opt_grad(&edges, &self.model.initial, false)?;
        let densities: Vec<f64> = probs
            .iter()
            .zip(edges.windows(2))
            .map(|(&p, ab)| p.max(0.0) / (ab[1] - ab[0]))
            .collect();
        Ok((edges, densities))
    }

    #[allow(clippy::too_many_arguments)]
    fn lower_fast_vertical_interp_2d(
        &mut self,
        pdf_name: &str,
        x: &str,
        y: &str,
        coefs: &[String],
        funcs: &[String],
        smooth_region: f64,
        smooth_algo: i32,
        conditional: bool,
        inline_x_edges: &[f64],
        inline_y_edges: &[f64],
        inline_nominal: &[f64],
        inline_morph_diffs: &[Vec<f64>],
        inline_morph_sums: &[Vec<f64>],
        obs_ctx: &ChannelObsContext,
        visiting_pdfs: &mut Vec<String>,
    ) -> Result<Pdf, String> {
        let obs_x = self.obs_idx_of(x, obs_ctx, pdf_name)?;
        let obs_y = self.obs_idx_of(y, obs_ctx, pdf_name)?;
        let mut vf = Vec::new();
        let mut morph_params = Vec::with_capacity(coefs.len());
        for c in coefs {
            morph_params.push(self.resolve_param_ref(c, obs_ctx, &mut vf)?);
        }

        // Case A: Inline serialized 2D template (`FastVerticalInterpHistPdf2D2` or declarative).
        if !inline_nominal.is_empty() {
            if inline_x_edges.len() < 2 || inline_y_edges.len() < 2 {
                return Err(format!(
                    "FastVerticalInterpHistPdf2D '{pdf_name}' inline template requires >= 2 x_edges and y_edges"
                ));
            }
            let nx = inline_x_edges.len() - 1;
            let ny = inline_y_edges.len() - 1;
            let n_bins = nx.checked_mul(ny).ok_or_else(|| {
                format!("FastVerticalInterpHistPdf2D '{pdf_name}' bin count overflow")
            })?;
            if n_bins > MAX_2D_TEMPLATE_BINS {
                return Err(format!(
                    "FastVerticalInterpHistPdf2D '{pdf_name}' 2D bin count {n_bins} exceeds limit {MAX_2D_TEMPLATE_BINS}"
                ));
            }
            let pdf = FastVerticalInterpHist2DPdf {
                obs_x,
                obs_y,
                x_edges: inline_x_edges.to_vec(),
                y_edges: inline_y_edges.to_vec(),
                nominal: inline_nominal.to_vec(),
                morph_params,
                morph_diffs: inline_morph_diffs.to_vec(),
                morph_sums: inline_morph_sums.to_vec(),
                smooth_region,
                smooth_algo,
                conditional,
                min_bin_density: 1e-9,
            };
            pdf.validate()?;
            return Ok(Pdf::FastVerticalInterpHist2D(pdf));
        }

        // Case B: Component PDFs in `_funcList` (`[nom, up_0, dn_0, ...]`).
        let expected_funcs = coefs
            .len()
            .checked_mul(2)
            .and_then(|v| v.checked_add(1))
            .ok_or_else(|| {
                format!("FastVerticalInterpHistPdf2D '{pdf_name}' func count overflow")
            })?;
        if funcs.len() != expected_funcs {
            return Err(format!(
                "FastVerticalInterpHistPdf2D '{pdf_name}': _funcList length ({}) != 1 + 2 * _coefList length ({expected_funcs})",
                funcs.len()
            ));
        }

        let (x_edges, y_edges, nom_dens) =
            self.extract_2d_template_densities(pdf_name, &funcs[0], x, y, obs_ctx, visiting_pdfs)?;
        let nx = x_edges.len() - 1;
        let ny = y_edges.len() - 1;
        let mut morph_up_dn = Vec::with_capacity(coefs.len());
        for k in 0..coefs.len() {
            let (ux, uy, up_dens) = self.extract_2d_template_densities(
                pdf_name,
                &funcs[2 * k + 1],
                x,
                y,
                obs_ctx,
                visiting_pdfs,
            )?;
            let (dx_e, dy_e, dn_dens) = self.extract_2d_template_densities(
                pdf_name,
                &funcs[2 * k + 2],
                x,
                y,
                obs_ctx,
                visiting_pdfs,
            )?;
            if ux.len() != nx + 1
                || uy.len() != ny + 1
                || dx_e.len() != nx + 1
                || dy_e.len() != ny + 1
            {
                return Err(format!(
                    "FastVerticalInterpHistPdf2D '{pdf_name}' morph {k} template binning ({}x{} / {}x{}) does not match nominal ({nx}x{ny})",
                    ux.len().saturating_sub(1),
                    uy.len().saturating_sub(1),
                    dx_e.len().saturating_sub(1),
                    dy_e.len().saturating_sub(1),
                ));
            }
            morph_up_dn.push((up_dens, dn_dens));
        }

        let pdf = FastVerticalInterpHist2DPdf::from_densities(
            obs_x,
            obs_y,
            x_edges,
            y_edges,
            nom_dens,
            morph_params,
            morph_up_dn,
            smooth_region,
            smooth_algo,
            conditional,
        )?;
        Ok(Pdf::FastVerticalInterpHist2D(pdf))
    }

    #[allow(clippy::type_complexity)]
    fn extract_2d_template_densities(
        &mut self,
        parent_name: &str,
        func_name: &str,
        x: &str,
        y: &str,
        obs_ctx: &ChannelObsContext,
        visiting_pdfs: &mut Vec<String>,
    ) -> Result<(Vec<f64>, Vec<f64>, Vec<f64>), String> {
        // Fast path: 2D RooHistPdf backed by a 2D RooDataHist.
        if let Some(RooPdfDef::HistPdf { data_hist, .. }) = self.graph.pdf(func_name) {
            let dh = self.graph.datahist(data_hist).ok_or_else(|| {
                format!(
                    "FastVerticalInterpHistPdf2D '{parent_name}': template '{func_name}' references missing RooDataHist '{data_hist}'"
                )
            })?;
            if dh.observables.len() != 2 || dh.bin_edges.len() != 2 {
                return Err(format!(
                    "FastVerticalInterpHistPdf2D '{parent_name}': template '{func_name}' RooDataHist '{data_hist}' has {} observables (expected 2)",
                    dh.observables.len()
                ));
            }
            let (x_edges, y_edges, transposed) = if dh.observables[0] == x && dh.observables[1] == y
            {
                (dh.bin_edges[0].clone(), dh.bin_edges[1].clone(), false)
            } else if dh.observables[0] == y && dh.observables[1] == x {
                (dh.bin_edges[1].clone(), dh.bin_edges[0].clone(), true)
            } else {
                return Err(format!(
                    "FastVerticalInterpHistPdf2D '{parent_name}': template '{func_name}' RooDataHist '{data_hist}' observables {:?} do not match ({x}, {y})",
                    dh.observables
                ));
            };
            let nx = x_edges.len().saturating_sub(1);
            let ny = y_edges.len().saturating_sub(1);
            let n_bins = nx.checked_mul(ny).ok_or_else(|| {
                format!("FastVerticalInterpHistPdf2D '{parent_name}' bin count overflow")
            })?;
            if n_bins == 0 || n_bins > MAX_2D_TEMPLATE_BINS {
                return Err(format!(
                    "FastVerticalInterpHistPdf2D '{parent_name}': invalid 2D template bin count {n_bins}"
                ));
            }
            if dh.weights.len() != n_bins {
                return Err(format!(
                    "FastVerticalInterpHistPdf2D '{parent_name}': RooDataHist '{data_hist}' weight length {} != {nx}*{ny}",
                    dh.weights.len()
                ));
            }
            let mut densities = vec![0.0_f64; n_bins];
            for ix in 0..nx {
                let dx = x_edges[ix + 1] - x_edges[ix];
                for iy in 0..ny {
                    let dy = y_edges[iy + 1] - y_edges[iy];
                    let src = if transposed {
                        iy * nx + ix
                    } else {
                        ix * ny + iy
                    };
                    densities[ix * ny + iy] = dh.weights[src].max(0.0) / (dx * dy);
                }
            }
            return Ok((x_edges, y_edges, densities));
        }

        // General fallback: sample an arbitrary 2D PDF at bin centers on `(x, y)` binning.
        let x_edges = self
            .vars
            .get(x)
            .and_then(|v| v.bins.as_ref())
            .map(|b| b.checked_edges())
            .transpose()?
            .unwrap_or_default();
        let y_edges = self
            .vars
            .get(y)
            .and_then(|v| v.bins.as_ref())
            .map(|b| b.checked_edges())
            .transpose()?
            .unwrap_or_default();
        let nx = x_edges.len().saturating_sub(1);
        let ny = y_edges.len().saturating_sub(1);
        let n_bins = nx.checked_mul(ny).ok_or_else(|| {
            format!("FastVerticalInterpHistPdf2D '{parent_name}' bin count overflow")
        })?;
        if n_bins == 0 || n_bins > MAX_2D_TEMPLATE_BINS {
            return Err(format!(
                "FastVerticalInterpHistPdf2D '{parent_name}': template '{func_name}' requires valid 2D binning on ({x}, {y}) (got {nx}x{ny})"
            ));
        }
        let child_pdf = self.lower_pdf_node(func_name, obs_ctx, visiting_pdfs)?;
        let obs_x = self.obs_idx_of(x, obs_ctx, parent_name)?;
        let obs_y = self.obs_idx_of(y, obs_ctx, parent_name)?;
        let mut x_buf = vec![0.0_f64; obs_ctx.obs_bounds.len().max(obs_x.max(obs_y) + 1)];
        let mut densities = vec![0.0_f64; n_bins];
        for ix in 0..nx {
            x_buf[obs_x] = 0.5 * (x_edges[ix] + x_edges[ix + 1]);
            for iy in 0..ny {
                x_buf[obs_y] = 0.5 * (y_edges[iy] + y_edges[iy + 1]);
                let v = child_pdf
                    .eval_norm(&x_buf, &obs_ctx.obs_bounds, &self.model.initial)
                    .unwrap_or(0.0);
                densities[ix * ny + iy] = if v.is_finite() && v > 0.0 { v } else { 0.0 };
            }
        }
        Ok((x_edges, y_edges, densities))
    }

    #[allow(clippy::too_many_arguments)]
    fn lower_parametric_hist_template(
        &mut self,
        pdf_name: &str,
        x: &str,
        pars: &[String],
        bin_edges: &[f64],
        morph_coeffs: &[String],
        smooth_region: f64,
        morph_diffs: &[Vec<f64>],
        morph_sums: &[Vec<f64>],
        obs_ctx: &ChannelObsContext,
    ) -> Result<BinnedFuncTemplate, String> {
        let obs_idx = self.obs_idx_of(x, obs_ctx, pdf_name)?;
        if pars.is_empty() {
            return Err(format!(
                "RooParametricHist '{pdf_name}' has no bin parameters"
            ));
        }
        let n_bins = pars.len();
        let edges = if !bin_edges.is_empty() {
            if bin_edges.len() != n_bins + 1 {
                return Err(format!(
                    "RooParametricHist '{pdf_name}': decoded bin_edges length ({}) != pars.len() + 1 ({})",
                    bin_edges.len(),
                    n_bins + 1
                ));
            }
            bin_edges.to_vec()
        } else if let Some(var) = self.vars.get(x) {
            let from_var = var
                .bins
                .as_ref()
                .map(|b| b.checked_edges())
                .transpose()?
                .unwrap_or_default();
            if from_var.len() == n_bins + 1 {
                from_var
            } else {
                let (lo, hi) = obs_ctx.obs_bounds[obs_idx];
                uniform_edges(n_bins, lo, hi)
            }
        } else {
            let (lo, hi) = obs_ctx.obs_bounds[obs_idx];
            uniform_edges(n_bins, lo, hi)
        };

        let mut vf = Vec::new();
        let mut base_yields = Vec::with_capacity(n_bins);
        for p in pars {
            base_yields.push(self.resolve_to_expr(p, obs_ctx, &mut vf)?);
        }

        let has_morphs =
            !morph_coeffs.is_empty() && morph_diffs.len() == n_bins && morph_sums.len() == n_bins;

        let bin_yields: Vec<ParamRef> = if !has_morphs {
            base_yields
                .into_iter()
                .map(LoweredExpr::into_param_ref)
                .collect()
        } else {
            let mut m_refs = Vec::with_capacity(morph_coeffs.len());
            for mc in morph_coeffs {
                m_refs.push(self.resolve_param_ref(mc, obs_ctx, &mut vf)?);
            }
            let mut out = Vec::with_capacity(n_bins);
            for (b, f0_expr) in base_yields.into_iter().enumerate() {
                let diffs = &morph_diffs[b];
                let sums = &morph_sums[b];
                let active: Vec<(ParamRef, f64, f64)> = m_refs
                    .iter()
                    .enumerate()
                    .filter_map(|(m, theta)| {
                        let d = diffs.get(m).copied().unwrap_or(0.0);
                        let s = sums.get(m).copied().unwrap_or(0.0);
                        if d == 0.0 && s == 0.0 {
                            None
                        } else {
                            Some((theta.clone(), d, s))
                        }
                    })
                    .collect();
                if active.is_empty() {
                    out.push(f0_expr.into_param_ref());
                } else if active.len() == 1 {
                    // Exact algebra for M = 1: f0 * (1 + delta / f0) = f0 + delta.
                    let (theta, d, s) = active.into_iter().next().unwrap();
                    let delta = ParamRef::VerticalMorph(Box::new(VerticalMorphBin {
                        nominal: 0.0,
                        morphs: vec![(theta, d, s)],
                        smooth_region,
                        floor: f64::NEG_INFINITY,
                        scale: 1.0,
                    }));
                    let sum = compose_expr(
                        Expr::Binary('+', Box::new(Expr::Arg(0)), Box::new(Expr::Arg(1))),
                        vec![f0_expr, LoweredExpr::from_param_ref(delta)],
                    );
                    out.push(sum.into_param_ref());
                } else {
                    // Combine RooParametricHist::evaluateMorphFunction: f0 * prod_m (1 + delta_m / f0).
                    let mut factors = Vec::with_capacity(active.len() + 1);
                    factors.push(f0_expr.clone());
                    for (theta, d, s) in active {
                        let delta = ParamRef::VerticalMorph(Box::new(VerticalMorphBin {
                            nominal: 0.0,
                            morphs: vec![(theta, d, s)],
                            smooth_region,
                            floor: f64::NEG_INFINITY,
                            scale: 1.0,
                        }));
                        let scale_m = compose_expr(
                            Expr::Binary(
                                '+',
                                Box::new(Expr::Number(1.0)),
                                Box::new(Expr::Binary(
                                    '/',
                                    Box::new(Expr::Arg(0)),
                                    Box::new(Expr::Arg(1)),
                                )),
                            ),
                            vec![LoweredExpr::from_param_ref(delta), f0_expr.clone()],
                        );
                        factors.push(scale_m);
                    }
                    out.push(lower_product(factors).into_param_ref());
                }
            }
            out
        };

        Ok(BinnedFuncTemplate {
            obs_idx,
            bin_edges: edges,
            bin_yields,
            min_bin_yield: 0.0,
        })
    }

    /// Lower a `CMSHistFunc` into native `CMSHistFunc::cache_` density units plus `bin_errors`.
    fn lower_cms_hist_func_densities(
        &mut self,
        func_name: &str,
        obs_ctx: &ChannelObsContext,
    ) -> Result<CmsHistFuncDensities, String> {
        if let Some(RooFuncDef::CmsHistHorizontalMorph {
            x,
            bin_edges,
            bin_widths,
            bin_errors,
            hmorph,
            hpoints,
            templates,
            vmorphs,
            vmorph_templates,
            htype,
            mtype,
            vtype,
            vsmooth_par,
            divide_by_width,
        }) = self.graph.func(func_name)
        {
            let obs_idx = self.obs_idx_of(x, obs_ctx, func_name)?;
            let n_bins = templates.first().map(Vec::len).unwrap_or(0);
            if n_bins == 0 {
                return Err(format!("CMSHistHorizontalMorph '{func_name}' has 0 bins"));
            }
            let active_bins = self
                .graph
                .active_bins(func_name)
                .unwrap_or(n_bins)
                .min(n_bins);
            let edges = if !bin_edges.is_empty() {
                if bin_edges.len() != n_bins + 1 {
                    return Err(format!(
                        "CMSHistHorizontalMorph '{func_name}': decoded bin_edges length ({}) != template bin count + 1 ({})",
                        bin_edges.len(),
                        n_bins + 1
                    ));
                }
                bin_edges.clone()
            } else {
                let (lo, hi) = obs_ctx.obs_bounds[obs_idx];
                uniform_edges(n_bins, lo, hi)
            };
            let widths = if bin_widths.len() == n_bins {
                bin_widths.clone()
            } else {
                edges.windows(2).map(|w| w[1] - w[0]).collect()
            };
            let mut vf = Vec::new();
            let hmorph_ref = self.resolve_param_ref(hmorph, obs_ctx, &mut vf)?;
            let mut vmorph_refs = Vec::with_capacity(vmorphs.len());
            for m in vmorphs {
                vmorph_refs.push(self.resolve_param_ref(m, obs_ctx, &mut vf)?);
            }
            // Convert stored templates to count units for integral-conserving horizontal morphing.
            let count_templates: Vec<Vec<f64>> = if *divide_by_width {
                templates
                    .iter()
                    .map(|row| row.iter().zip(&widths).map(|(&v, &w)| v * w).collect())
                    .collect()
            } else {
                templates.clone()
            };
            let count_vmorph_templates: Vec<Vec<(Vec<f64>, Vec<f64>)>> = if *divide_by_width {
                vmorph_templates
                    .iter()
                    .map(|hp| {
                        hp.iter()
                            .map(|(dn, up)| {
                                (
                                    dn.iter().zip(&widths).map(|(&v, &w)| v * w).collect(),
                                    up.iter().zip(&widths).map(|(&v, &w)| v * w).collect(),
                                )
                            })
                            .collect()
                    })
                    .collect()
            } else {
                vmorph_templates.clone()
            };
            let bin_scales: Vec<f64> = if *divide_by_width {
                widths
                    .iter()
                    .map(|&w| if w > 0.0 { 1.0 / w } else { 1.0 })
                    .collect()
            } else {
                vec![1.0; n_bins]
            };
            let tbl = Arc::new(HorizontalMorphTable {
                bin_edges: edges.clone(),
                hmorph: hmorph_ref,
                hpoints: hpoints.clone(),
                templates: count_templates,
                vmorphs: vmorph_refs,
                vmorph_templates: count_vmorph_templates,
                htype: *htype,
                mtype: *mtype,
                vtype: *vtype,
                vsmooth_par: *vsmooth_par,
                floor: 1e-9,
                bin_scales,
            });
            let densities: Vec<ParamRef> = (0..n_bins)
                .map(|b| {
                    if b < active_bins {
                        ParamRef::HorizontalMorph(Arc::clone(&tbl), b)
                    } else {
                        ParamRef::Const(0.0)
                    }
                })
                .collect();
            let errors: Vec<f64> = (0..n_bins)
                .map(|b| {
                    if b < active_bins {
                        bin_errors.get(b).copied().unwrap_or(0.0).max(0.0)
                    } else {
                        0.0
                    }
                })
                .collect();
            return Ok(CmsHistFuncDensities {
                obs_idx,
                bin_edges: edges,
                bin_widths: widths,
                densities,
                errors,
                active_bins,
            });
        }

        let Some(RooFuncDef::CmsHistFunc {
            x,
            bin_edges,
            bin_widths,
            nominal,
            bin_errors,
            vmorphs,
            vmorph_templates,
            vtype,
            vsmooth_par,
            ..
        }) = self.graph.func(func_name)
        else {
            return Err(format!("expected CMSHistFunc at '{func_name}'"));
        };
        let obs_idx = self.obs_idx_of(x, obs_ctx, func_name)?;
        let n_bins = nominal.len();
        if n_bins == 0 {
            return Err(format!("CMSHistFunc '{func_name}' has 0 bins"));
        }
        let active_bins = self
            .graph
            .active_bins(func_name)
            .unwrap_or(n_bins)
            .min(n_bins);
        let edges = if !bin_edges.is_empty() {
            if bin_edges.len() != n_bins + 1 {
                return Err(format!(
                    "CMSHistFunc '{func_name}': decoded bin_edges length ({}) != nominal.len() + 1 ({})",
                    bin_edges.len(),
                    n_bins + 1
                ));
            }
            bin_edges.clone()
        } else {
            let (lo, hi) = obs_ctx.obs_bounds[obs_idx];
            uniform_edges(n_bins, lo, hi)
        };
        let widths = if bin_widths.len() == n_bins {
            bin_widths.clone()
        } else {
            edges.windows(2).map(|w| w[1] - w[0]).collect()
        };

        let mut vf = Vec::new();
        if vmorph_templates.len() != vmorphs.len() {
            return Err(format!(
                "CMSHistFunc '{func_name}': vmorph_templates length ({}) != vmorphs length ({})",
                vmorph_templates.len(),
                vmorphs.len()
            ));
        }
        for (k, (dn, up)) in vmorph_templates.iter().enumerate() {
            if dn.len() != n_bins || up.len() != n_bins {
                return Err(format!(
                    "CMSHistFunc '{func_name}': vmorph '{}' template lengths ({}, {}) != nominal n_bins ({n_bins})",
                    vmorphs[k],
                    dn.len(),
                    up.len()
                ));
            }
        }
        let mut theta_refs = Vec::with_capacity(vmorphs.len());
        for m in vmorphs {
            theta_refs.push(self.resolve_param_ref(m, obs_ctx, &mut vf)?);
        }

        let densities: Vec<ParamRef> = if *vtype == 1 && !theta_refs.is_empty() {
            // LogQuadLinear vertical morphing with integral conservation (CMSHistFunc::updateCache).
            // Only active bins (`0..active_bins`) participate in normalization and CropUnderflows(1e-9).
            let nom_sum: f64 = nominal.iter().take(active_bins).copied().sum();
            let mut raw_exp_bins = Vec::with_capacity(active_bins);
            for (b, &nom) in nominal.iter().take(active_bins).enumerate() {
                if nom <= 0.0 {
                    raw_exp_bins.push(ParamRef::Const(0.0));
                    continue;
                }
                let log_nom = nom.ln();
                let mut terms = Vec::new();
                for (k, theta) in theta_refs.iter().enumerate() {
                    let (dn, up) = &vmorph_templates[k];
                    let d_val = dn[b];
                    let u_val = up[b];
                    let hi = if u_val > 0.0 { (u_val / nom).ln() } else { 0.0 };
                    let lo = if d_val > 0.0 { (d_val / nom).ln() } else { 0.0 };
                    let diff = hi - lo;
                    let sum = hi + lo;
                    if diff != 0.0 || sum != 0.0 {
                        terms.push((theta.clone(), diff, sum));
                    }
                }
                if terms.is_empty() {
                    raw_exp_bins.push(ParamRef::Const(nom));
                } else {
                    let vm = ParamRef::VerticalMorph(Box::new(VerticalMorphBin {
                        nominal: log_nom,
                        morphs: terms,
                        smooth_region: *vsmooth_par,
                        floor: -700.0,
                        scale: 1.0,
                    }));
                    let exp_b = compose_expr(
                        Expr::Call("exp".to_string(), vec![Expr::Arg(0)]),
                        vec![LoweredExpr::from_param_ref(vm)],
                    );
                    raw_exp_bins.push(exp_b.into_param_ref());
                }
            }
            let total_raw = ParamRef::SumClamped {
                terms: raw_exp_bins.clone(),
                min_val: 1e-300,
            };
            let mut out = Vec::with_capacity(n_bins);
            for raw_b in raw_exp_bins {
                let scaled = compose_expr(
                    Expr::Call(
                        "max".to_string(),
                        vec![
                            Expr::Number(1e-9),
                            Expr::Binary(
                                '*',
                                Box::new(Expr::Arg(0)),
                                Box::new(Expr::Binary(
                                    '/',
                                    Box::new(Expr::Number(nom_sum)),
                                    Box::new(Expr::Arg(1)),
                                )),
                            ),
                        ],
                    ),
                    vec![
                        LoweredExpr::from_param_ref(raw_b),
                        LoweredExpr::from_param_ref(total_raw.clone()),
                    ],
                );
                out.push(scaled.into_param_ref());
            }
            out.resize(n_bins, ParamRef::Const(0.0));
            out
        } else {
            // QuadLinear vertical morphing (default CMSHistFunc vtype == 0) + CropUnderflows(1e-9, activebinsonly=true).
            let mut out = Vec::with_capacity(n_bins);
            for (b, &nom) in nominal.iter().enumerate() {
                if b >= active_bins {
                    out.push(ParamRef::Const(0.0));
                    continue;
                }
                let mut terms = Vec::new();
                for (k, theta) in theta_refs.iter().enumerate() {
                    let (dn, up) = &vmorph_templates[k];
                    let d_val = dn[b];
                    let u_val = up[b];
                    let hi = u_val - nom;
                    let lo = d_val - nom;
                    let diff = hi - lo;
                    let sum = hi + lo;
                    if diff != 0.0 || sum != 0.0 {
                        terms.push((theta.clone(), diff, sum));
                    }
                }
                if terms.is_empty() {
                    out.push(ParamRef::Const(nom.max(1e-9)));
                } else {
                    out.push(ParamRef::VerticalMorph(Box::new(VerticalMorphBin {
                        nominal: nom,
                        morphs: terms,
                        smooth_region: *vsmooth_par,
                        floor: 1e-9,
                        scale: 1.0,
                    })));
                }
            }
            out
        };

        let errors: Vec<f64> = (0..n_bins)
            .map(|b| {
                if b < active_bins {
                    bin_errors.get(b).copied().unwrap_or(0.0).max(0.0)
                } else {
                    0.0
                }
            })
            .collect();
        Ok(CmsHistFuncDensities {
            obs_idx,
            bin_edges: edges,
            bin_widths: widths,
            densities,
            errors,
            active_bins,
        })
    }

    fn lower_cms_hist_error_propagator(
        &mut self,
        prop_name: &str,
        obs_ctx: &ChannelObsContext,
        visiting: &mut Vec<String>,
    ) -> Result<BinnedFuncTemplate, String> {
        let Some(RooFuncDef::CmsHistErrorPropagator {
            x,
            funcs,
            coeffs,
            binpars,
            bintypes,
        }) = self.graph.func(prop_name)
        else {
            return Err(format!("expected CMSHistErrorPropagator at '{prop_name}'"));
        };
        let obs_idx = self.obs_idx_of(x, obs_ctx, prop_name)?;
        if funcs.is_empty() || funcs.len() != coeffs.len() {
            return Err(format!(
                "CMSHistErrorPropagator '{prop_name}' has {} funcs and {} coeffs",
                funcs.len(),
                coeffs.len()
            ));
        }

        let mut proc_densities: Vec<Vec<ParamRef>> = Vec::with_capacity(funcs.len());
        let mut proc_errors: Vec<Vec<f64>> = Vec::with_capacity(funcs.len());
        let mut edges_opt: Option<Vec<f64>> = None;
        let mut widths_opt: Option<Vec<f64>> = None;
        let mut active_bins_opt: Option<usize> = None;

        for fname in funcs {
            if matches!(
                self.graph.func(fname),
                Some(RooFuncDef::CmsHistFunc { .. } | RooFuncDef::CmsHistHorizontalMorph { .. })
            ) {
                let d = self.lower_cms_hist_func_densities(fname, obs_ctx)?;
                if edges_opt.is_none() {
                    edges_opt = Some(d.bin_edges);
                    widths_opt = Some(d.bin_widths);
                }
                active_bins_opt =
                    Some(active_bins_opt.map_or(d.active_bins, |cur| cur.max(d.active_bins)));
                proc_densities.push(d.densities);
                proc_errors.push(d.errors);
            } else if let Some(tpl) = self.lower_binned_func_template(fname, obs_ctx, visiting)? {
                let w: Vec<f64> = tpl.bin_edges.windows(2).map(|ab| ab[1] - ab[0]).collect();
                let d: Vec<ParamRef> = tpl
                    .bin_yields
                    .into_iter()
                    .zip(&w)
                    .map(|(y, &wi)| scale_param_ref(y, if wi > 0.0 { 1.0 / wi } else { 1.0 }))
                    .collect();
                let n = d.len();
                if edges_opt.is_none() {
                    edges_opt = Some(tpl.bin_edges);
                    widths_opt = Some(w);
                }
                active_bins_opt = Some(active_bins_opt.map_or(n, |cur| cur.max(n)));
                proc_densities.push(d);
                proc_errors.push(vec![0.0; n]);
            } else {
                return Err(format!(
                    "CMSHistErrorPropagator '{prop_name}': component '{fname}' is not a binned template"
                ));
            }
        }

        let edges = edges_opt.unwrap_or_default();
        let widths = widths_opt.unwrap_or_default();
        let n_bins = widths.len();
        let active_bins = active_bins_opt.unwrap_or(n_bins).min(n_bins);
        if n_bins == 0 {
            return Err(format!(
                "CMSHistErrorPropagator '{prop_name}': resolved 0 bins"
            ));
        }
        // Validate every process density & error vector matches `n_bins` before indexing (`WS-14`).
        for (p, fname) in funcs.iter().enumerate() {
            if proc_densities[p].len() != n_bins || proc_errors[p].len() != n_bins {
                return Err(format!(
                    "CMSHistErrorPropagator '{prop_name}': component '{fname}' has {} densities / {} errors, expected {n_bins} bins",
                    proc_densities[p].len(),
                    proc_errors[p].len()
                ));
            }
        }
        let mut vf = Vec::new();
        let mut coeff_refs = Vec::with_capacity(coeffs.len());
        for c in coeffs {
            coeff_refs.push(self.resolve_param_ref(c, obs_ctx, &mut vf)?);
        }
        let mut bp_refs = Vec::with_capacity(binpars.len());
        for bp in binpars {
            bp_refs.push(self.resolve_param_ref(bp, obs_ctx, &mut vf)?);
        }

        let mut bin_yields = Vec::with_capacity(n_bins);
        let mut bp_cursor = 0usize;
        for (j, &w) in widths.iter().enumerate() {
            if j >= active_bins {
                bin_yields.push(ParamRef::Const(0.0));
                continue;
            }
            let bt_row = bintypes.get(j).map(Vec::as_slice).unwrap_or(&[]);
            let mut row_bps: Vec<Option<ParamRef>> = Vec::with_capacity(bt_row.len());
            for &code in bt_row {
                if (1..4).contains(&code) {
                    let bp = bp_refs.get(bp_cursor).cloned().ok_or_else(|| {
                        format!(
                            "CMSHistErrorPropagator '{prop_name}': bintypes references binpar #{bp_cursor} but only {} exist",
                            bp_refs.len()
                        )
                    })?;
                    bp_cursor += 1;
                    row_bps.push(Some(bp));
                } else {
                    row_bps.push(None);
                }
            }

            let mut terms: Vec<ParamRef> = Vec::with_capacity(funcs.len() + 1);
            let first_code = bt_row.first().copied().unwrap_or(0);
            if bt_row.is_empty() || first_code == 0 {
                for p in 0..funcs.len() {
                    let term = mul_param_refs_scaled(&coeff_refs[p], &proc_densities[p][j], w);
                    if !is_exact_zero(&term) {
                        terms.push(term);
                    }
                }
            } else if first_code == 1 {
                // Barlow-Beeston-lite Gaussian: valsum_j + sqrt(sum_p (c_p * e_{p,j})^2) * x_j.
                for p in 0..funcs.len() {
                    let term = mul_param_refs_scaled(&coeff_refs[p], &proc_densities[p][j], w);
                    if !is_exact_zero(&term) {
                        terms.push(term);
                    }
                }
                let err_pairs: Vec<(ParamRef, f64)> = (0..funcs.len())
                    .filter_map(|p| {
                        let ep = proc_errors[p][j];
                        if ep > 0.0 {
                            Some((coeff_refs[p].clone(), ep * w))
                        } else {
                            None
                        }
                    })
                    .collect();
                if !err_pairs.is_empty() {
                    if let Some(Some(xj)) = row_bps.first() {
                        let toterr_w = ParamRef::QuadSum(err_pairs);
                        let shift = compose_expr(
                            Expr::Binary('*', Box::new(Expr::Arg(0)), Box::new(Expr::Arg(1))),
                            vec![
                                LoweredExpr::from_param_ref(toterr_w),
                                LoweredExpr::from_param_ref(xj.clone()),
                            ],
                        )
                        .into_param_ref();
                        if !is_exact_zero(&shift) {
                            terms.push(shift);
                        }
                    }
                }
            } else {
                // Per-process MC-stat modes (2 = Poisson multiplier, 3 = Gaussian additive, 4 = skip).
                for p in 0..funcs.len() {
                    let code = bt_row.get(p).copied().unwrap_or(4);
                    match code {
                        2 => {
                            if let Some(Some(gp)) = row_bps.get(p) {
                                let prod = lower_product(vec![
                                    LoweredExpr::from_param_ref(gp.clone()),
                                    LoweredExpr::from_param_ref(coeff_refs[p].clone()),
                                    LoweredExpr::from_param_ref(proc_densities[p][j].clone()),
                                    LoweredExpr::constant(w),
                                ])
                                .into_param_ref();
                                if !is_exact_zero(&prod) {
                                    terms.push(prod);
                                }
                            } else {
                                let term =
                                    mul_param_refs_scaled(&coeff_refs[p], &proc_densities[p][j], w);
                                if !is_exact_zero(&term) {
                                    terms.push(term);
                                }
                            }
                        }
                        3 => {
                            let base =
                                mul_param_refs_scaled(&coeff_refs[p], &proc_densities[p][j], w);
                            if !is_exact_zero(&base) {
                                terms.push(base);
                            }
                            let ep = proc_errors[p][j];
                            if ep > 0.0 {
                                if let Some(Some(xp)) = row_bps.get(p) {
                                    let shift = lower_product(vec![
                                        LoweredExpr::from_param_ref(xp.clone()),
                                        LoweredExpr::from_param_ref(coeff_refs[p].clone()),
                                        LoweredExpr::constant(ep * w),
                                    ])
                                    .into_param_ref();
                                    if !is_exact_zero(&shift) {
                                        terms.push(shift);
                                    }
                                }
                            }
                        }
                        _ => {
                            let term =
                                mul_param_refs_scaled(&coeff_refs[p], &proc_densities[p][j], w);
                            if !is_exact_zero(&term) {
                                terms.push(term);
                            }
                        }
                    }
                }
            }

            let min_val = 1e-9 * w;
            let bin_y = if terms.is_empty() {
                ParamRef::Const(min_val)
            } else {
                ParamRef::SumClamped { terms, min_val }
            };
            bin_yields.push(bin_y);
        }

        Ok(BinnedFuncTemplate {
            obs_idx,
            bin_edges: edges,
            bin_yields,
            min_bin_yield: 0.0,
        })
    }

    fn lower_cms_hist_func_wrapper(
        &mut self,
        wrapper_name: &str,
        obs_ctx: &ChannelObsContext,
        visiting: &mut Vec<String>,
    ) -> Result<BinnedFuncTemplate, String> {
        let Some(RooFuncDef::CmsHistFuncWrapper { x, func, err, idx }) =
            self.graph.func(wrapper_name)
        else {
            return Err(format!("expected CMSHistFuncWrapper at '{wrapper_name}'"));
        };
        let obs_idx = self.obs_idx_of(x, obs_ctx, wrapper_name)?;
        let Some(RooFuncDef::CmsHistErrorPropagator {
            funcs,
            coeffs,
            binpars,
            bintypes,
            ..
        }) = self.graph.func(err)
        else {
            return self
                .lower_binned_func_template(func, obs_ctx, visiting)?
                .ok_or_else(|| {
                    format!(
                        "CMSHistFuncWrapper '{wrapper_name}': inner func '{func}' is not a binned template"
                    )
                });
        };
        if bintypes.is_empty() || *idx >= funcs.len() {
            return self
                .lower_binned_func_template(func, obs_ctx, visiting)?
                .ok_or_else(|| {
                    format!(
                        "CMSHistFuncWrapper '{wrapper_name}': inner func '{func}' is not a binned template"
                    )
                });
        }
        if funcs.len() != coeffs.len() {
            return Err(format!(
                "CMSHistFuncWrapper '{wrapper_name}': referenced CMSHistErrorPropagator '{err}' has {} funcs and {} coeffs",
                funcs.len(),
                coeffs.len()
            ));
        }

        let own = self.lower_cms_hist_func_densities(func, obs_ctx)?;
        let edges = own.bin_edges;
        let widths = own.bin_widths;
        let own_densities = own.densities;
        let own_errors = own.errors;
        let active_bins = own.active_bins;
        let n_bins = widths.len();
        if n_bins == 0 || own_densities.len() != n_bins || own_errors.len() != n_bins {
            return Err(format!(
                "CMSHistFuncWrapper '{wrapper_name}': inner func '{func}' has inconsistent bin counts (widths={n_bins}, densities={}, errors={})",
                own_densities.len(),
                own_errors.len()
            ));
        }
        let mut all_errors: Vec<Vec<f64>> = Vec::with_capacity(funcs.len());
        for fname in funcs {
            if matches!(
                self.graph.func(fname),
                Some(RooFuncDef::CmsHistFunc { .. } | RooFuncDef::CmsHistHorizontalMorph { .. })
            ) {
                let d = self.lower_cms_hist_func_densities(fname, obs_ctx)?;
                if d.errors.len() != n_bins {
                    return Err(format!(
                        "CMSHistFuncWrapper '{wrapper_name}': sibling func '{fname}' has {} bins, expected {n_bins}",
                        d.errors.len()
                    ));
                }
                all_errors.push(d.errors);
            } else {
                all_errors.push(vec![0.0; n_bins]);
            }
        }
        let mut vf = Vec::new();
        let mut coeff_refs = Vec::with_capacity(coeffs.len());
        for c in coeffs {
            coeff_refs.push(self.resolve_param_ref(c, obs_ctx, &mut vf)?);
        }
        let mut bp_refs = Vec::with_capacity(binpars.len());
        for bp in binpars {
            bp_refs.push(self.resolve_param_ref(bp, obs_ctx, &mut vf)?);
        }

        let mut bin_yields = Vec::with_capacity(n_bins);
        let mut bp_cursor = 0usize;
        for (j, &w) in widths.iter().enumerate() {
            if j >= active_bins {
                bin_yields.push(ParamRef::Const(0.0));
                continue;
            }
            let bt_row = bintypes.get(j).map(Vec::as_slice).unwrap_or(&[]);
            let mut row_bps: Vec<Option<ParamRef>> = Vec::with_capacity(bt_row.len());
            for &code in bt_row {
                if (1..4).contains(&code) {
                    let bp = bp_refs.get(bp_cursor).cloned();
                    bp_cursor += 1;
                    row_bps.push(bp);
                } else {
                    row_bps.push(None);
                }
            }
            let min_val = 1e-9 * w;
            let first_code = bt_row.first().copied().unwrap_or(0);
            let f_j = own_densities[j].clone();
            let e_j = own_errors[j];

            let y_j = if first_code == 1 && e_j > 0.0 {
                if let Some(Some(xj)) = row_bps.first() {
                    let err_pairs: Vec<(ParamRef, f64)> = (0..funcs.len())
                        .filter_map(|p| {
                            let ep = all_errors[p][j];
                            if ep > 0.0 {
                                Some((coeff_refs[p].clone(), ep))
                            } else {
                                None
                            }
                        })
                        .collect();
                    let toterr = ParamRef::QuadSum(err_pairs);
                    // scaledbinmod = (e_i^2 * c_i / toterr) * x_j
                    let shift = compose_expr(
                        Expr::Binary(
                            '/',
                            Box::new(Expr::Binary(
                                '*',
                                Box::new(Expr::Number(e_j * e_j * w)),
                                Box::new(Expr::Binary(
                                    '*',
                                    Box::new(Expr::Arg(0)),
                                    Box::new(Expr::Arg(1)),
                                )),
                            )),
                            Box::new(Expr::Call(
                                "max".to_string(),
                                vec![Expr::Number(1e-300), Expr::Arg(2)],
                            )),
                        ),
                        vec![
                            LoweredExpr::from_param_ref(coeff_refs[*idx].clone()),
                            LoweredExpr::from_param_ref(xj.clone()),
                            LoweredExpr::from_param_ref(toterr),
                        ],
                    )
                    .into_param_ref();
                    ParamRef::SumClamped {
                        terms: vec![scale_param_ref(f_j, w), shift],
                        min_val,
                    }
                } else {
                    ParamRef::SumClamped {
                        terms: vec![scale_param_ref(f_j, w)],
                        min_val,
                    }
                }
            } else if first_code != 0 && first_code != 1 {
                let code = bt_row.get(*idx).copied().unwrap_or(4);
                match code {
                    2 => {
                        if let Some(Some(gp)) = row_bps.get(*idx) {
                            let prod = lower_product(vec![
                                LoweredExpr::from_param_ref(gp.clone()),
                                LoweredExpr::from_param_ref(f_j),
                                LoweredExpr::constant(w),
                            ])
                            .into_param_ref();
                            ParamRef::SumClamped {
                                terms: vec![prod],
                                min_val,
                            }
                        } else {
                            ParamRef::SumClamped {
                                terms: vec![scale_param_ref(f_j, w)],
                                min_val,
                            }
                        }
                    }
                    3 if e_j > 0.0 => {
                        if let Some(Some(xp)) = row_bps.get(*idx) {
                            let shift = scale_param_ref(xp.clone(), e_j * w);
                            ParamRef::SumClamped {
                                terms: vec![scale_param_ref(f_j, w), shift],
                                min_val,
                            }
                        } else {
                            ParamRef::SumClamped {
                                terms: vec![scale_param_ref(f_j, w)],
                                min_val,
                            }
                        }
                    }
                    _ => ParamRef::SumClamped {
                        terms: vec![scale_param_ref(f_j, w)],
                        min_val,
                    },
                }
            } else {
                ParamRef::SumClamped {
                    terms: vec![scale_param_ref(f_j, w)],
                    min_val,
                }
            };
            bin_yields.push(y_j);
        }

        Ok(BinnedFuncTemplate {
            obs_idx,
            bin_edges: edges,
            bin_yields,
            min_bin_yield: 0.0,
        })
    }

    fn lower_cms_hist_sum(
        &mut self,
        sum_name: &str,
        obs_ctx: &ChannelObsContext,
    ) -> Result<BinnedFuncTemplate, String> {
        let Some(RooFuncDef::CmsHistSum {
            x,
            bin_edges,
            bin_widths,
            morphpars,
            coeffpars,
            binpars,
            n_procs,
            n_morphs,
            storage,
            process_fields,
            vmorph_fields,
            bin_errors,
            vtype,
            vsmooth_par,
            bintypes,
        }) = self.graph.func(sum_name)
        else {
            return Err(format!("expected CMSHistSum at '{sum_name}'"));
        };
        let obs_idx = self.obs_idx_of(x, obs_ctx, sum_name)?;
        let n_bins = storage
            .first()
            .map(Vec::len)
            .unwrap_or_else(|| bin_edges.len().saturating_sub(1));
        if n_bins == 0 || *n_procs == 0 {
            return Err(format!("CMSHistSum '{sum_name}' has 0 bins or 0 processes"));
        }
        let active_bins = self
            .graph
            .active_bins(sum_name)
            .unwrap_or(n_bins)
            .min(n_bins);
        let edges = if !bin_edges.is_empty() {
            if bin_edges.len() != n_bins + 1 {
                return Err(format!(
                    "CMSHistSum '{sum_name}': decoded bin_edges length ({}) != storage bin count + 1 ({})",
                    bin_edges.len(),
                    n_bins + 1
                ));
            }
            bin_edges.clone()
        } else {
            let (lo, hi) = obs_ctx.obs_bounds[obs_idx];
            uniform_edges(n_bins, lo, hi)
        };
        let widths = if bin_widths.len() == n_bins {
            bin_widths.clone()
        } else {
            edges.windows(2).map(|w| w[1] - w[0]).collect()
        };

        let mut vf = Vec::new();
        let mut morph_refs = Vec::with_capacity(morphpars.len());
        for mp in morphpars {
            morph_refs.push(self.resolve_param_ref(mp, obs_ctx, &mut vf)?);
        }
        let mut coeff_refs = Vec::with_capacity(coeffpars.len());
        for cp in coeffpars {
            coeff_refs.push(self.resolve_param_ref(cp, obs_ctx, &mut vf)?);
        }
        let mut bp_refs = Vec::with_capacity(binpars.len());
        for bp in binpars {
            bp_refs.push(self.resolve_param_ref(bp, obs_ctx, &mut vf)?);
        }

        // Build per-process morphed bin densities matching CMSHistSum::updateCache.
        let mut proc_densities: Vec<Vec<ParamRef>> = Vec::with_capacity(*n_procs);
        for p in 0..*n_procs {
            let pf = process_fields.get(p).copied().unwrap_or(p as i32);
            if pf < 0 || (pf as usize) >= storage.len() {
                return Err(format!(
                    "CMSHistSum '{sum_name}': process {p} storage index {pf} out of range ({})",
                    storage.len()
                ));
            }
            let nom_vec = &storage[pf as usize];
            if nom_vec.len() != n_bins {
                return Err(format!(
                    "CMSHistSum '{sum_name}': process {p} nominal len {} != {n_bins}",
                    nom_vec.len()
                ));
            }
            let vt = vtype.get(p).copied().unwrap_or(0);
            let vs = vsmooth_par.get(p).copied().unwrap_or(1.0);
            let mut active_morphs: Vec<(usize, usize)> = Vec::new();
            for m in 0..(*n_morphs).min(morph_refs.len()) {
                let idx = vmorph_fields
                    .get(p * (*n_morphs) + m)
                    .copied()
                    .unwrap_or(-1);
                if idx >= 0 && ((idx as usize) + 1) < storage.len() {
                    active_morphs.push((m, idx as usize));
                }
            }

            let dens_p: Vec<ParamRef> = if vt == 1 && !active_morphs.is_empty() {
                let nom_sum: f64 = nom_vec.iter().take(active_bins).copied().sum();
                let mut raw_exp = Vec::with_capacity(active_bins);
                for (b, &nom) in nom_vec.iter().take(active_bins).enumerate() {
                    if nom <= 0.0 {
                        raw_exp.push(ParamRef::Const(0.0));
                        continue;
                    }
                    let mut terms = Vec::new();
                    for &(m, sidx) in &active_morphs {
                        // Verified against live Combine CMSHistSum: storage[sidx] = sum, storage[sidx+1] = diff.
                        let sum_v = storage[sidx].get(b).copied().unwrap_or(0.0);
                        let diff_v = storage[sidx + 1].get(b).copied().unwrap_or(0.0);
                        if diff_v != 0.0 || sum_v != 0.0 {
                            terms.push((morph_refs[m].clone(), diff_v, sum_v));
                        }
                    }
                    if terms.is_empty() {
                        raw_exp.push(ParamRef::Const(nom));
                    } else {
                        let vm = ParamRef::VerticalMorph(Box::new(VerticalMorphBin {
                            nominal: nom.ln(),
                            morphs: terms,
                            smooth_region: vs,
                            floor: -700.0,
                            scale: 1.0,
                        }));
                        let exp_b = compose_expr(
                            Expr::Call("exp".to_string(), vec![Expr::Arg(0)]),
                            vec![LoweredExpr::from_param_ref(vm)],
                        );
                        raw_exp.push(exp_b.into_param_ref());
                    }
                }
                let tot_raw = ParamRef::SumClamped {
                    terms: raw_exp.clone(),
                    min_val: 1e-300,
                };
                let mut out: Vec<ParamRef> = raw_exp
                    .into_iter()
                    .map(|rb| {
                        compose_expr(
                            Expr::Call(
                                "max".to_string(),
                                vec![
                                    Expr::Number(1e-9),
                                    Expr::Binary(
                                        '*',
                                        Box::new(Expr::Arg(0)),
                                        Box::new(Expr::Binary(
                                            '/',
                                            Box::new(Expr::Number(nom_sum)),
                                            Box::new(Expr::Arg(1)),
                                        )),
                                    ),
                                ],
                            ),
                            vec![
                                LoweredExpr::from_param_ref(rb),
                                LoweredExpr::from_param_ref(tot_raw.clone()),
                            ],
                        )
                        .into_param_ref()
                    })
                    .collect();
                out.resize(n_bins, ParamRef::Const(0.0));
                out
            } else {
                let mut out = Vec::with_capacity(n_bins);
                for (b, &nom) in nom_vec.iter().enumerate() {
                    if b >= active_bins {
                        out.push(ParamRef::Const(0.0));
                        continue;
                    }
                    let mut terms = Vec::new();
                    for &(m, sidx) in &active_morphs {
                        // storage[sidx] = sum, storage[sidx+1] = diff.
                        let sum_v = storage[sidx].get(b).copied().unwrap_or(0.0);
                        let diff_v = storage[sidx + 1].get(b).copied().unwrap_or(0.0);
                        if diff_v != 0.0 || sum_v != 0.0 {
                            terms.push((morph_refs[m].clone(), diff_v, sum_v));
                        }
                    }
                    if terms.is_empty() {
                        out.push(ParamRef::Const(nom.max(1e-9)));
                    } else {
                        out.push(ParamRef::VerticalMorph(Box::new(VerticalMorphBin {
                            nominal: nom,
                            morphs: terms,
                            smooth_region: vs,
                            floor: 1e-9,
                            scale: 1.0,
                        })));
                    }
                }
                out
            };
            proc_densities.push(dens_p);
        }

        let mut bin_yields = Vec::with_capacity(n_bins);
        let mut bp_cursor = 0usize;
        for (j, &w) in widths.iter().enumerate() {
            if j >= active_bins {
                bin_yields.push(ParamRef::Const(0.0));
                continue;
            }
            let bt_row = bintypes.get(j).map(Vec::as_slice).unwrap_or(&[]);
            let mut row_bps: Vec<Option<ParamRef>> = Vec::with_capacity(bt_row.len());
            for &code in bt_row {
                if (1..4).contains(&code) {
                    let bp = bp_refs.get(bp_cursor).cloned().ok_or_else(|| {
                        format!(
                            "CMSHistSum '{sum_name}': bintypes references binpar #{bp_cursor} but only {} exist",
                            bp_refs.len()
                        )
                    })?;
                    bp_cursor += 1;
                    row_bps.push(Some(bp));
                } else {
                    row_bps.push(None);
                }
            }
            let first_code = bt_row.first().copied().unwrap_or(0);
            let mut terms = Vec::with_capacity(*n_procs + 1);
            if bt_row.is_empty() || first_code == 0 {
                for (p, p_dens) in proc_densities.iter().enumerate().take(*n_procs) {
                    let c_ref = coeff_refs.get(p).cloned().unwrap_or(ParamRef::Const(1.0));
                    let term = mul_param_refs_scaled(&c_ref, &p_dens[j], w);
                    if !is_exact_zero(&term) {
                        terms.push(term);
                    }
                }
            } else if first_code == 1 {
                // Barlow-Beeston-lite Gaussian: sum_p c_p * d_{p,j} * w + bp * sqrt(sum_p (c_p * err_{p,j} * w)^2).
                let mut quad_terms = Vec::new();
                for (p, p_dens) in proc_densities.iter().enumerate().take(*n_procs) {
                    let c_ref = coeff_refs.get(p).cloned().unwrap_or(ParamRef::Const(1.0));
                    let term = mul_param_refs_scaled(&c_ref, &p_dens[j], w);
                    if !is_exact_zero(&term) {
                        terms.push(term);
                    }
                    let err_pj = bin_errors
                        .get(p)
                        .and_then(|v| v.get(j).copied())
                        .unwrap_or(0.0)
                        .max(0.0);
                    if err_pj > 0.0 {
                        quad_terms.push((c_ref, err_pj * w));
                    }
                }
                if let Some(Some(bp)) = row_bps.first() {
                    if !quad_terms.is_empty() {
                        let sigma = ParamRef::QuadSum(quad_terms);
                        terms.push(mul_param_refs_scaled(bp, &sigma, 1.0));
                    }
                }
            } else {
                for (p, p_dens) in proc_densities.iter().enumerate().take(*n_procs) {
                    let c_ref = coeff_refs.get(p).cloned().unwrap_or(ParamRef::Const(1.0));
                    let base = mul_param_refs_scaled(&c_ref, &p_dens[j], w);
                    let code = bt_row.get(p).copied().unwrap_or(0);
                    if code == 2 {
                        if let Some(Some(bp)) = row_bps.get(p) {
                            terms.push(mul_param_refs_scaled(bp, &base, 1.0));
                        } else if !is_exact_zero(&base) {
                            terms.push(base);
                        }
                    } else if code == 3 {
                        if !is_exact_zero(&base) {
                            terms.push(base);
                        }
                        let err_pj = bin_errors
                            .get(p)
                            .and_then(|v| v.get(j).copied())
                            .unwrap_or(0.0)
                            .max(0.0);
                        if err_pj > 0.0 {
                            if let Some(Some(bp)) = row_bps.get(p) {
                                terms.push(mul_param_refs_scaled(bp, &c_ref, err_pj * w));
                            }
                        }
                    } else if !is_exact_zero(&base) {
                        terms.push(base);
                    }
                }
            }
            let min_val = 1e-9 * w;
            let y_j = if terms.is_empty() {
                ParamRef::Const(min_val)
            } else {
                ParamRef::SumClamped { terms, min_val }
            };
            bin_yields.push(y_j);
        }

        Ok(BinnedFuncTemplate {
            obs_idx,
            bin_edges: edges,
            bin_yields,
            min_bin_yield: 0.0,
        })
    }

    fn lower_binned_func_template(
        &mut self,
        name: &str,
        obs_ctx: &ChannelObsContext,
        visiting: &mut Vec<String>,
    ) -> Result<Option<BinnedFuncTemplate>, String> {
        if visiting.iter().any(|v| v == name) {
            return Err(format!("cyclic binned template reference at '{name}'"));
        }
        if let Some(RooPdfDef::ParametricHist {
            x,
            pars,
            bin_edges,
            morph_coeffs,
            smooth_region,
            morph_diffs,
            morph_sums,
        }) = self.graph.pdf(name)
        {
            return Ok(Some(self.lower_parametric_hist_template(
                name,
                x,
                pars,
                bin_edges,
                morph_coeffs,
                *smooth_region,
                morph_diffs,
                morph_sums,
                obs_ctx,
            )?));
        }

        let Some(func) = self.graph.func(name) else {
            return Ok(None);
        };
        visiting.push(name.to_string());
        let res = match func {
            RooFuncDef::CmsHistErrorPropagator { .. } => self
                .lower_cms_hist_error_propagator(name, obs_ctx, visiting)
                .map(Some),
            RooFuncDef::CmsHistFuncWrapper { .. } => self
                .lower_cms_hist_func_wrapper(name, obs_ctx, visiting)
                .map(Some),
            RooFuncDef::CmsHistFunc { .. } | RooFuncDef::CmsHistHorizontalMorph { .. } => {
                let d = self.lower_cms_hist_func_densities(name, obs_ctx)?;
                let bin_yields = d
                    .densities
                    .into_iter()
                    .zip(d.bin_widths)
                    .map(|(den, w)| scale_param_ref(den, w))
                    .collect();
                Ok(Some(BinnedFuncTemplate {
                    obs_idx: d.obs_idx,
                    bin_edges: d.bin_edges,
                    bin_yields,
                    min_bin_yield: 0.0,
                }))
            }
            RooFuncDef::CmsHistSum { .. } => self.lower_cms_hist_sum(name, obs_ctx).map(Some),
            RooFuncDef::HistFunc {
                observables,
                data_hist,
                interpolation_order,
                ..
            } => {
                if *interpolation_order < 0 {
                    return Err(format!(
                        "RooHistFunc '{name}' has invalid negative interpolation_order={interpolation_order}"
                    ));
                }
                if observables.len() != 1 {
                    return Err(format!(
                        "RooHistFunc '{name}' has {} observables; only 1D binned HistFunc is supported",
                        observables.len()
                    ));
                }
                let obs_idx = self.obs_idx_of(&observables[0], obs_ctx, name)?;
                let dh = self.graph.datahist(data_hist).ok_or_else(|| {
                    format!("RooHistFunc '{name}' references missing RooDataHist '{data_hist}'")
                })?;
                let edges = dh.bin_edges.first().ok_or_else(|| {
                    format!("RooHistFunc '{name}' RooDataHist '{data_hist}' has no bin edges")
                })?;
                if edges.len() != dh.weights.len() + 1 {
                    return Err(format!(
                        "RooHistFunc '{name}' bin_edges ({}) / weights ({}) length mismatch",
                        edges.len(),
                        dh.weights.len()
                    ));
                }
                let bin_yields: Vec<ParamRef> = if *interpolation_order == 0 {
                    // ROOT RooHistFunc::evaluate() returns raw bin weight w_b, so bin integral is w_b * width_b.
                    dh.weights
                        .iter()
                        .zip(edges.windows(2))
                        .map(|(&val, ab)| ParamRef::Const(val * (ab[1] - ab[0])))
                        .collect()
                } else {
                    // Higher-order interpolated RooHistFunc (`WS-11`): integrate the exact order-k
                    // interpolated curve over each bin.
                    let contents: Vec<f64> = dh
                        .weights
                        .iter()
                        .zip(edges.windows(2))
                        .map(|(&val, ab)| val * (ab[1] - ab[0]))
                        .collect();
                    let interp = if *interpolation_order == 1 {
                        HistInterpolation::Linear
                    } else {
                        HistInterpolation::Polynomial(*interpolation_order as usize)
                    };
                    let hp = HistPdf {
                        obs_idx,
                        bin_edges: edges.clone(),
                        bin_contents: contents,
                        interpolation: interp,
                    };
                    hp.validate()?;
                    let mut out = Vec::with_capacity(dh.weights.len());
                    for ab in edges.windows(2) {
                        let dom = [(ab[0], ab[1])];
                        let iv = hp.integral(&dom)?;
                        out.push(ParamRef::Const(iv.max(0.0)));
                    }
                    out
                };
                Ok(Some(BinnedFuncTemplate {
                    obs_idx,
                    bin_edges: edges.clone(),
                    bin_yields,
                    min_bin_yield: 0.0,
                }))
            }
            RooFuncDef::Product(factors) => {
                // Support RooProduct(scalar_1, ..., binned_template, ...) cleanly.
                let mut binned_tpl: Option<BinnedFuncTemplate> = None;
                let mut scalar_names: Vec<&String> = Vec::new();
                for f in factors {
                    if binned_tpl.is_none() {
                        if let Some(tpl) = self.lower_binned_func_template(f, obs_ctx, visiting)? {
                            binned_tpl = Some(tpl);
                            continue;
                        }
                    }
                    scalar_names.push(f);
                }
                if let Some(mut tpl) = binned_tpl {
                    if !scalar_names.is_empty() {
                        let mut vf = Vec::new();
                        let mut s_exprs = Vec::with_capacity(scalar_names.len());
                        for sn in scalar_names {
                            s_exprs.push(self.resolve_to_expr(sn, obs_ctx, &mut vf)?);
                        }
                        let scale = lower_product(s_exprs).into_param_ref();
                        tpl.bin_yields = tpl
                            .bin_yields
                            .into_iter()
                            .map(|y| mul_param_refs_scaled(&scale, &y, 1.0))
                            .collect();
                    }
                    Ok(Some(tpl))
                } else {
                    Ok(None)
                }
            }
            _ => Ok(None),
        };
        visiting.pop();
        res
    }

    fn lower_real_sum_pdf(
        &mut self,
        pdf_name: &str,
        funcs: &[String],
        coeffs: &[String],
        extended: bool,
        do_floor: bool,
        obs_ctx: &ChannelObsContext,
    ) -> Result<(Pdf, Option<ParamRef>), String> {
        if funcs.is_empty() {
            return Err(format!("RooRealSumPdf '{pdf_name}' has no functions"));
        }

        // Build per-term coefficient LoweredExprs (matching RooRealSumPdf's N, N-1, or 0-coeff rules).
        let mut vf = Vec::new();
        let coeff_exprs: Vec<LoweredExpr> = if coeffs.len() == funcs.len() {
            let mut out = Vec::with_capacity(coeffs.len());
            for c in coeffs {
                out.push(self.resolve_to_expr(c, obs_ctx, &mut vf)?);
            }
            out
        } else if coeffs.len() + 1 == funcs.len() {
            let mut out = Vec::with_capacity(funcs.len());
            for c in coeffs {
                out.push(self.resolve_to_expr(c, obs_ctx, &mut vf)?);
            }
            let sum_prev = lower_addition(out.clone());
            let last = compose_expr(
                Expr::Binary('-', Box::new(Expr::Number(1.0)), Box::new(Expr::Arg(0))),
                vec![sum_prev],
            );
            out.push(last);
            out
        } else if coeffs.is_empty() && funcs.len() == 1 {
            vec![LoweredExpr::constant(1.0)]
        } else {
            return Err(format!(
                "RooRealSumPdf '{pdf_name}' has {} funcs and {} coeffs",
                funcs.len(),
                coeffs.len()
            ));
        };

        // Check if every summand lowers as a binned template over the same observable & binning.
        let mut templates: Vec<BinnedFuncTemplate> = Vec::with_capacity(funcs.len());
        let mut all_binned = true;
        for f in funcs {
            let mut vis = Vec::new();
            match self.lower_binned_func_template(f, obs_ctx, &mut vis)? {
                Some(tpl) => templates.push(tpl),
                None => {
                    all_binned = false;
                    break;
                }
            }
        }

        if all_binned && !templates.is_empty() {
            let obs_idx = templates[0].obs_idx;
            let bin_edges = templates[0].bin_edges.clone();
            let n_bins = templates[0].bin_yields.len();
            for (k, tpl) in templates.iter().enumerate().skip(1) {
                if tpl.obs_idx != obs_idx || tpl.bin_yields.len() != n_bins {
                    return Err(format!(
                        "RooRealSumPdf '{pdf_name}' component '{}' has incompatible binning ({} bins vs {})",
                        funcs[k],
                        tpl.bin_yields.len(),
                        n_bins
                    ));
                }
            }

            let coeff_refs: Vec<ParamRef> = coeff_exprs
                .into_iter()
                .map(LoweredExpr::into_param_ref)
                .collect();

            let bin_yields: Vec<ParamRef> = if templates.len() == 1
                && matches!(coeff_refs[0], ParamRef::Const(v) if (v - 1.0).abs() == 0.0)
            {
                // Fast path for Combine's canonical RooRealSumPdf([prop_bin<ch>], [ONE], extended=true).
                templates.remove(0).bin_yields
            } else {
                let mut combined = Vec::with_capacity(n_bins);
                for b in 0..n_bins {
                    let mut terms = Vec::with_capacity(templates.len());
                    for (k, tpl) in templates.iter().enumerate() {
                        let term = mul_param_refs_scaled(&coeff_refs[k], &tpl.bin_yields[b], 1.0);
                        if !is_exact_zero(&term) {
                            terms.push(term);
                        }
                    }
                    let y_b = match terms.len() {
                        0 => ParamRef::Const(0.0),
                        1 => terms.remove(0),
                        _ => ParamRef::SumClamped {
                            terms,
                            min_val: 0.0,
                        },
                    };
                    combined.push(y_b);
                }
                combined
            };

            let total_yield = if extended {
                Some(ParamRef::SumClamped {
                    terms: bin_yields.clone(),
                    min_val: 1e-300,
                })
            } else {
                None
            };
            let ph = ParametricHistPdf {
                obs_idx,
                bin_edges,
                bin_yields,
                min_bin_yield: 0.0,
            };
            ph.validate()?;
            return Ok((Pdf::ParametricHist(ph), total_yield));
        }

        // Analytic fallback: lower sum_k c_k * f_k(x) into a differentiable GenericPdf.
        let mut sum_terms = Vec::with_capacity(funcs.len());
        for (f, c_expr) in funcs.iter().zip(coeff_exprs) {
            let mut vis = Vec::new();
            let f_expr = self.resolve_to_expr(f, obs_ctx, &mut vis)?;
            sum_terms.push(lower_product(vec![c_expr, f_expr]));
        }
        let mut combined = lower_addition(sum_terms);
        if do_floor {
            combined = compose_expr(
                Expr::Call("max".to_string(), vec![Expr::Number(0.0), Expr::Arg(0)]),
                vec![combined],
            );
        }
        let bindings: Vec<GenericArg> = combined
            .bindings
            .into_iter()
            .map(|b| match b {
                LoweredBinding::Obs(oi) => GenericArg::Obs(oi),
                LoweredBinding::Param(pi) => GenericArg::Param(ParamRef::Param(pi)),
                LoweredBinding::SubRef(pr) => GenericArg::Param(pr),
            })
            .collect();
        combined.expr.check()?;
        if extended {
            return Err(format!(
                "analytic RooRealSumPdf '{pdf_name}' with extended=true is not supported (only binned template RooRealSumPdf supports extended normalization)"
            ));
        }
        Ok((
            Pdf::Generic(GenericPdf {
                expr: combined.expr,
                bindings,
            }),
            None,
        ))
    }

    // -------------------------------------------------------------------------
    // Finalization: POIs, Discrete Slot `own_params`, Inactive Freezing
    // -------------------------------------------------------------------------

    fn finalize_pois(&mut self) -> Result<(), String> {
        let req = self.requested_pois.clone();
        for pname in req {
            if let Some(idx) = self.model.index(&pname) {
                if !self.model.pois.contains(&idx) {
                    self.model.pois.push(idx);
                }
            } else if self.vars.contains_key(&pname) {
                let idx = self.ensure_param(&pname)?;
                if !self.model.pois.contains(&idx) {
                    self.model.pois.push(idx);
                }
            } else {
                return Err(format!(
                    "requested POI '{pname}' not found in workspace '{}'",
                    self.graph.name
                ));
            }
        }
        Ok(())
    }

    fn finish(
        mut self,
    ) -> Result<(ParametricModel, Vec<CompiledDiscreteSlot>, Vec<String>), String> {
        // Propagate declared variable named ranges and active workspace fit ranges onto ParametricModel.
        for ((vname, rname), (lo, hi)) in self.graph.all_named_ranges() {
            self.model.add_named_range(vname, rname, lo, hi)?;
        }
        let fit_range_names = self.graph.fit_range_names();
        if !fit_range_names.is_empty() {
            let name_refs: Vec<&str> = fit_range_names.iter().map(String::as_str).collect();
            self.model.set_all_channels_fit_range_names(&name_refs)?;
        } else {
            let fit_ranges = self.graph.fit_ranges();
            if !fit_ranges.is_empty() {
                self.model.set_all_channels_fit_ranges(&fit_ranges)?;
            }
        }
        finalize_discrete_slots(
            &mut self.model,
            &mut self.discrete_slots,
            &self.originally_constant,
        );
        self.model.validate()?;
        Ok((self.model, self.discrete_slots, self.warnings))
    }
}

/// Shared `RooAddPdf` builder handling both standard and `ref_coef_range_name` (`WS-08`) modes.
#[allow(clippy::too_many_arguments)]
fn build_add_pdf_from_parts(
    pdf_name: &str,
    lowered_pdfs: Vec<Pdf>,
    extracted_ext_yields: Vec<Option<ParamRef>>,
    coeffs: &[ParamRef],
    recursive: bool,
    extended: bool,
    has_rec_func: bool,
    ref_domains: Option<&[Vec<(f64, f64)>]>,
    full_domain: &[(f64, f64)],
) -> Result<Pdf, String> {
    let n_pdfs = lowered_pdfs.len();
    if n_pdfs == 0 {
        return Err(format!("RooAddPdf '{pdf_name}' has no component PDFs"));
    }

    let scale_for_ref_range = |weights: Vec<ParamRef>, pdfs: &[Pdf]| -> Vec<ParamRef> {
        let Some(ref_doms) = ref_domains else {
            return weights;
        };
        weights
            .into_iter()
            .zip(pdfs.iter())
            .map(|(w, p)| {
                let ratio = ParamRef::PdfIntegralRatio {
                    pdf: Box::new(p.clone()),
                    num_ranges: vec![full_domain.to_vec()],
                    den_ranges: ref_doms.to_vec(),
                };
                mul_param_refs_scaled(&w, &ratio, 1.0)
            })
            .collect()
    };

    if extended {
        let yield_refs: Vec<ParamRef> = if coeffs.is_empty() {
            extracted_ext_yields
                .into_iter()
                .enumerate()
                .map(|(k, opt)| {
                    opt.ok_or_else(|| {
                        format!("extended AddPdf '{pdf_name}' component #{k} has no yield")
                    })
                })
                .collect::<Result<_, _>>()?
        } else if coeffs.len() == n_pdfs {
            scale_for_ref_range(coeffs.to_vec(), &lowered_pdfs)
        } else {
            return Err(format!(
                "extended AddPdf '{pdf_name}' has {n_pdfs} PDFs and {} coefficients",
                coeffs.len()
            ));
        };
        return Ok(Pdf::Add(AddPdf {
            pdfs: lowered_pdfs,
            coeffs: yield_refs,
            mode: AddMode::Extended,
        }));
    }

    // Non-extended AddPdf (fraction mixture).
    if let Some(_ref_doms) = ref_domains {
        // Expand reference-range weights w_k^(R) explicitly, then scale each by Z_k(D) / Z_k(R)
        // and combine in AddMode::Extended (which normalizes by sum_k W_k).
        let ref_weights: Vec<ParamRef> = if coeffs.len() + 1 == n_pdfs && !recursive {
            let mut out = coeffs.to_vec();
            let sum_prev = lower_addition(
                coeffs
                    .iter()
                    .cloned()
                    .map(LoweredExpr::from_param_ref)
                    .collect(),
            );
            let last = compose_expr(
                Expr::Binary('-', Box::new(Expr::Number(1.0)), Box::new(Expr::Arg(0))),
                vec![sum_prev],
            )
            .into_param_ref();
            out.push(last);
            out
        } else if (coeffs.len() + 1 == n_pdfs && recursive)
            || (coeffs.len() == n_pdfs && recursive && !has_rec_func)
        {
            let mut out = Vec::with_capacity(n_pdfs);
            let mut rem = LoweredExpr::constant(1.0);
            for c in coeffs.iter().take(n_pdfs - 1) {
                let c_expr = LoweredExpr::from_param_ref(c.clone());
                let wk = lower_product(vec![rem.clone(), c_expr.clone()]).into_param_ref();
                out.push(wk);
                let one_minus_c = compose_expr(
                    Expr::Binary('-', Box::new(Expr::Number(1.0)), Box::new(Expr::Arg(0))),
                    vec![c_expr],
                );
                rem = lower_product(vec![rem, one_minus_c]);
            }
            out.push(rem.into_param_ref());
            out
        } else if coeffs.len() == n_pdfs {
            coeffs.to_vec()
        } else {
            return Err(format!(
                "AddPdf '{pdf_name}' has {n_pdfs} PDFs and {} coefficients",
                coeffs.len()
            ));
        };
        let scaled = scale_for_ref_range(ref_weights, &lowered_pdfs);
        return Ok(Pdf::Add(AddPdf {
            pdfs: lowered_pdfs,
            coeffs: scaled,
            mode: AddMode::Extended,
        }));
    }

    if coeffs.len() + 1 == n_pdfs {
        Ok(Pdf::Add(AddPdf {
            pdfs: lowered_pdfs,
            coeffs: coeffs.to_vec(),
            mode: AddMode::Fractions { recursive },
        }))
    } else if coeffs.len() == n_pdfs && recursive {
        Ok(Pdf::Add(AddPdf {
            pdfs: lowered_pdfs,
            coeffs: coeffs.iter().take(n_pdfs - 1).cloned().collect(),
            mode: AddMode::Fractions {
                recursive: !has_rec_func,
            },
        }))
    } else if coeffs.len() == n_pdfs {
        Ok(Pdf::Add(AddPdf {
            pdfs: lowered_pdfs,
            coeffs: coeffs.to_vec(),
            mode: AddMode::Extended,
        }))
    } else {
        Err(format!(
            "AddPdf '{pdf_name}' has {n_pdfs} PDFs and {} coefficients",
            coeffs.len()
        ))
    }
}

/// Compute `own_params` for every candidate in `discrete_slots` and mark exclusive parameters of
/// inactive candidates as constant on `model` so direct fits have strictly positive-definite Hessians.
fn finalize_discrete_slots(
    model: &mut ParametricModel,
    discrete_slots: &mut [CompiledDiscreteSlot],
    originally_constant: &HashSet<usize>,
) {
    if discrete_slots.is_empty() {
        return;
    }

    // 1. Collect parameters used anywhere OUTSIDE MultiPdf candidate PDFs (shared params).
    let slot_locs: HashSet<(usize, usize)> = discrete_slots
        .iter()
        .map(|s| (s.channel_idx, s.component_idx))
        .collect();

    let mut shared = HashSet::new();
    for &p in &model.pois {
        shared.insert(p);
    }
    for c in &model.constraints {
        shared.insert(c.index);
    }
    for fc in &model.formula_constraints {
        for &a in &fc.args {
            shared.insert(a);
        }
    }
    for cc in &model.count_constraints {
        let mut tmp = Vec::new();
        cc.collect_params(&mut tmp);
        for p in tmp {
            shared.insert(p);
        }
    }
    for mvg in &model.multivar_constraints {
        let mut tmp = Vec::new();
        mvg.collect_params(&mut tmp);
        for p in tmp {
            shared.insert(p);
        }
    }
    for (ci, ch) in model.channels.iter().enumerate() {
        match ch {
            ParametricChannel::Unbinned { components, .. }
            | ParametricChannel::BinnedParametric { components, .. } => {
                for (ki, comp) in components.iter().enumerate() {
                    let mut tmp = Vec::new();
                    comp.yield_ref.collect_params(&mut tmp);
                    if !slot_locs.contains(&(ci, ki)) {
                        comp.pdf.collect_params(&mut tmp);
                    }
                    for p in tmp {
                        shared.insert(p);
                    }
                }
            }
            ParametricChannel::BinnedTemplate { param_map, .. } => {
                for &p in param_map {
                    shared.insert(p);
                }
            }
        }
    }

    // 2. Count how many (slot, candidate) branches reference each parameter.
    let mut cand_param_sets: Vec<Vec<BTreeSet<usize>>> = Vec::with_capacity(discrete_slots.len());
    let mut usage_count: HashMap<usize, usize> = HashMap::new();
    for slot in discrete_slots.iter() {
        let mut slot_sets = Vec::with_capacity(slot.candidates.len());
        for cand in &slot.candidates {
            let mut tmp = Vec::new();
            cand.pdf.collect_params(&mut tmp);
            if let Some(yr) = &cand.yield_ref {
                yr.collect_params(&mut tmp);
            }
            let set: BTreeSet<usize> = tmp.into_iter().collect();
            for &p in &set {
                *usage_count.entry(p).or_insert(0) += 1;
            }
            slot_sets.push(set);
        }
        cand_param_sets.push(slot_sets);
    }

    // 3. Assign exclusive non-originally-constant `own_params` and freeze inactive ones on `model`.
    for (si, slot) in discrete_slots.iter_mut().enumerate() {
        for (ki, cand) in slot.candidates.iter_mut().enumerate() {
            let own: Vec<usize> = cand_param_sets[si][ki]
                .iter()
                .copied()
                .filter(|p| {
                    !shared.contains(p)
                        && !originally_constant.contains(p)
                        && usage_count.get(p).copied().unwrap_or(0) == 1
                })
                .collect();
            if ki != slot.default_index {
                for &p in &own {
                    if !model.constant.contains(&p) {
                        model.constant.push(p);
                    }
                }
            }
            cand.own_params = own;
        }
    }
}

// =============================================================================
// 6. Helper Builders for Special PDFs & Constraint Recognition
// =============================================================================

struct CmsHistFuncDensities {
    obs_idx: usize,
    bin_edges: Vec<f64>,
    bin_widths: Vec<f64>,
    densities: Vec<ParamRef>,
    errors: Vec<f64>,
    active_bins: usize,
}

struct BinnedFuncTemplate {
    obs_idx: usize,
    bin_edges: Vec<f64>,
    bin_yields: Vec<ParamRef>,
    min_bin_yield: f64,
}

fn uniform_edges(n_bins: usize, lo: f64, hi: f64) -> Vec<f64> {
    let mut edges = Vec::with_capacity(n_bins + 1);
    let step = (hi - lo) / (n_bins as f64);
    for i in 0..n_bins {
        edges.push(lo + (i as f64) * step);
    }
    edges.push(hi);
    edges
}

fn is_exact_zero(pr: &ParamRef) -> bool {
    matches!(pr, ParamRef::Const(v) if *v == 0.0)
}

fn scale_param_ref(pr: ParamRef, scale: f64) -> ParamRef {
    if scale == 1.0 {
        return pr;
    }
    if scale == 0.0 {
        return ParamRef::Const(0.0);
    }
    match pr {
        ParamRef::Const(v) => ParamRef::Const(v * scale),
        ParamRef::VerticalMorph(mut vm) => {
            vm.scale *= scale;
            ParamRef::VerticalMorph(vm)
        }
        other => compose_expr(
            Expr::Binary('*', Box::new(Expr::Number(scale)), Box::new(Expr::Arg(0))),
            vec![LoweredExpr::from_param_ref(other)],
        )
        .into_param_ref(),
    }
}

fn mul_param_refs_scaled(a: &ParamRef, b: &ParamRef, scale: f64) -> ParamRef {
    if scale == 0.0 || is_exact_zero(a) || is_exact_zero(b) {
        return ParamRef::Const(0.0);
    }
    if let ParamRef::Const(av) = a {
        return scale_param_ref(b.clone(), av * scale);
    }
    if let ParamRef::Const(bv) = b {
        return scale_param_ref(a.clone(), bv * scale);
    }
    let mut factors = vec![
        LoweredExpr::from_param_ref(a.clone()),
        LoweredExpr::from_param_ref(b.clone()),
    ];
    if scale != 1.0 {
        factors.push(LoweredExpr::constant(scale));
    }
    lower_product(factors).into_param_ref()
}

fn lookup_hist_bin_value(edges: &[f64], weights: &[f64], x: f64) -> f64 {
    let n = weights.len();
    if n == 0 || edges.len() != n + 1 || x < edges[0] || x > edges[n] {
        return 0.0;
    }
    let idx = if x == edges[n] {
        n - 1
    } else {
        edges
            .partition_point(|&e| e <= x)
            .saturating_sub(1)
            .min(n - 1)
    };
    weights[idx]
}

fn build_piecewise_const_expr(edges: &[f64], weights: &[f64]) -> Expr {
    fn build_range(edges: &[f64], weights: &[f64], lo: usize, hi: usize) -> Expr {
        if lo + 1 >= hi {
            return Expr::Number(weights[lo]);
        }
        let mid = lo + (hi - lo) / 2;
        Expr::Ternary(
            Box::new(Expr::Compare(
                CmpOp::Lt,
                Box::new(Expr::Arg(0)),
                Box::new(Expr::Number(edges[mid])),
            )),
            Box::new(build_range(edges, weights, lo, mid)),
            Box::new(build_range(edges, weights, mid, hi)),
        )
    }
    let inner = build_range(edges, weights, 0, weights.len());
    let in_bounds = Expr::Logic(
        LogicOp::And,
        Box::new(Expr::Compare(
            CmpOp::Ge,
            Box::new(Expr::Arg(0)),
            Box::new(Expr::Number(edges[0])),
        )),
        Box::new(Expr::Compare(
            CmpOp::Le,
            Box::new(Expr::Arg(0)),
            Box::new(Expr::Number(edges[weights.len()])),
        )),
    );
    Expr::Ternary(
        Box::new(in_bounds),
        Box::new(inner),
        Box::new(Expr::Number(0.0)),
    )
}

fn maybe_unwrap_psb(pdf: Pdf, unwrap: bool) -> Pdf {
    if unwrap {
        if let Pdf::ParametricShapeBin(psb) = pdf {
            return *psb.pdf;
        }
    }
    pdf
}

/// Exact asymmetric two-sided Crystal Ball (`RooCrystalBall` with `sigmaL != sigmaR`) lowered as a
/// differentiable [`GenericPdf`].
#[allow(clippy::too_many_arguments)]
fn build_asymmetric_dcb_pdf(
    obs_idx: usize,
    mean: ParamRef,
    sigma_l: ParamRef,
    sigma_r: ParamRef,
    alpha_l: ParamRef,
    n_l: ParamRef,
    alpha_r: ParamRef,
    n_r: ParamRef,
) -> Result<Pdf, String> {
    let formula = "@0 < @1 ? \
        (((@0 - @1) / @2) >= -abs(@4) ? \
            exp(-0.5 * ((@0 - @1) / @2)^2) : \
            exp(-0.5 * abs(@4)^2) * (1.0 - (abs(@4) / @5) * (abs(@4) + (@0 - @1) / @2))^(-@5)) : \
        (((@0 - @1) / @3) <= abs(@6) ? \
            exp(-0.5 * ((@0 - @1) / @3)^2) : \
            exp(-0.5 * abs(@6)^2) * (1.0 - (abs(@6) / @7) * (abs(@6) - (@0 - @1) / @3))^(-@7))";
    let bindings = vec![
        GenericArg::Obs(obs_idx),
        GenericArg::Param(mean),
        GenericArg::Param(sigma_l),
        GenericArg::Param(sigma_r),
        GenericArg::Param(alpha_l),
        GenericArg::Param(n_l),
        GenericArg::Param(alpha_r),
        GenericArg::Param(n_r),
    ];
    Ok(Pdf::Generic(GenericPdf::from_str(formula, bindings)?))
}

/// Exact `RooPolynomial` lowered as a differentiable [`GenericPdf`]:
/// - `lowest_order == 0`: $\sum_{k=0}^{m-1} c_k x^k$ (or `1.0` if empty)
/// - `lowest_order > 0`: $1 + \sum_{k=0}^{m-1} c_k x^{\text{lowest\_order} + k}$
fn build_polynomial_pdf(
    obs_idx: usize,
    coeffs: Vec<ParamRef>,
    lowest_order: i32,
) -> Result<Pdf, String> {
    let mut bindings = Vec::with_capacity(coeffs.len() + 1);
    bindings.push(GenericArg::Obs(obs_idx));
    for c in coeffs {
        bindings.push(GenericArg::Param(c));
    }

    let n_c = bindings.len() - 1;
    let base_order = lowest_order.max(0) as usize;
    let mut terms: Vec<Expr> = Vec::with_capacity(n_c + 1);
    if base_order > 0 || n_c == 0 {
        terms.push(Expr::Number(1.0));
    }
    for k in 0..n_c {
        let p = base_order + k;
        let coeff = Expr::Arg(k + 1);
        let term = if p == 0 {
            coeff
        } else if p == 1 {
            Expr::Binary('*', Box::new(coeff), Box::new(Expr::Arg(0)))
        } else {
            Expr::Binary(
                '*',
                Box::new(coeff),
                Box::new(Expr::Binary(
                    '^',
                    Box::new(Expr::Arg(0)),
                    Box::new(Expr::Number(p as f64)),
                )),
            )
        };
        terms.push(term);
    }

    let mut iter = terms.into_iter();
    let first = iter.next().unwrap_or(Expr::Number(1.0));
    let expr = iter.fold(first, |acc, t| {
        Expr::Binary('+', Box::new(acc), Box::new(t))
    });
    expr.check()?;
    Ok(Pdf::Generic(GenericPdf { expr, bindings }))
}

/// Upper-tail survival probability $P(X > \lfloor x_{\max} \rfloor \mid \mu)$ of a Poisson
/// distribution, used to guard the untruncated 1-bin counting fast path (`PDF-12`).
fn poisson_upper_tail_prob(mu: f64, x_max: f64) -> f64 {
    if !mu.is_finite() || mu <= 0.0 {
        return 0.0;
    }
    if !x_max.is_finite() {
        return if x_max > 0.0 { 0.0 } else { 1.0 };
    }
    if x_max < 0.0 {
        return 1.0;
    }
    if x_max > mu + 12.0 * mu.sqrt() + 40.0 {
        return 0.0;
    }
    let k_max = x_max.floor().min(100_000.0) as usize;
    let log_mu = mu.ln();
    let mut log_fact = 0.0_f64;
    let mut cdf = 0.0_f64;
    for k in 0..=k_max {
        if k > 0 {
            log_fact += (k as f64).ln();
        }
        cdf += (-mu + (k as f64) * log_mu - log_fact).exp();
    }
    (1.0 - cdf).max(0.0)
}

enum OwnedChannelData {
    Unbinned(UnbinnedDataset),
    Binned(BinnedParametricData),
}

fn dataset_def_to_unbinned(ds: &RooDataSetDef) -> Result<UnbinnedDataset, String> {
    if ds.observables.len() != ds.columns.len() {
        return Err(format!(
            "dataset '{}': observables length ({}) != columns length ({})",
            ds.name,
            ds.observables.len(),
            ds.columns.len()
        ));
    }
    for (obs, col) in ds.observables.iter().zip(ds.columns.iter()) {
        if col.len() != ds.num_entries {
            return Err(format!(
                "dataset '{}': column '{obs}' length ({}) != num_entries ({})",
                ds.name,
                col.len(),
                ds.num_entries
            ));
        }
    }
    for (cat, col) in &ds.cat_columns {
        if col.len() != ds.num_entries {
            return Err(format!(
                "dataset '{}': category column '{cat}' length ({}) != num_entries ({})",
                ds.name,
                col.len(),
                ds.num_entries
            ));
        }
    }
    if let Some(ws) = &ds.weights {
        if ws.len() != ds.num_entries {
            return Err(format!(
                "dataset '{}': weights length ({}) != num_entries ({})",
                ds.name,
                ws.len(),
                ds.num_entries
            ));
        }
        if ws.contains(&0.0) {
            let kept: Vec<usize> = ws
                .iter()
                .enumerate()
                .filter_map(|(r, &w)| (w != 0.0).then_some(r))
                .collect();
            let cols: Vec<Vec<f64>> = ds
                .columns
                .iter()
                .map(|c| kept.iter().map(|&r| c[r]).collect())
                .collect();
            let sub_w: Vec<f64> = kept.iter().map(|&r| ws[r]).collect();
            let out = UnbinnedDataset::from_columns(ds.observables.clone(), cols)?;
            return out.with_weights(sub_w);
        }
    }
    let mut out = UnbinnedDataset::from_columns(ds.observables.clone(), ds.columns.clone())?;
    if let Some(ws) = &ds.weights {
        out = out.with_weights(ws.clone())?;
    }
    Ok(out)
}

fn datahist_def_to_binned(dh: &RooDataHistDef) -> Result<BinnedParametricData, String> {
    if dh.observables.len() != 1 || dh.bin_edges.len() != 1 {
        return Err(format!(
            "RooDataHist '{}' has {} dimensions; BinnedParametric channels require 1D histograms",
            dh.name,
            dh.observables.len()
        ));
    }
    let mut out = BinnedParametricData::new(
        dh.observables[0].clone(),
        dh.bin_edges[0].clone(),
        dh.weights.clone(),
    )?;
    let has_non_poisson_sumw2 = dh.sumw2.len() == dh.weights.len()
        && dh
            .sumw2
            .iter()
            .zip(&dh.weights)
            .any(|(&s2, &w)| (s2 - w).abs() > 1e-9 * (1.0 + w.abs()));
    if has_non_poisson_sumw2 {
        out = out.with_sumw2(dh.sumw2.clone())?;
    }
    Ok(out)
}

// =============================================================================
// 7. Parametric & Hybrid CMS Combine Datacard Compiler
// =============================================================================

/// Compile a parametric or hybrid CMS Combine `.txt` datacard (`shapes * ch ws.root w:$PROCESS`,
/// or `.toml`/`.json`/`.hs3` workspace references, optionally mixed with `TH1`/`TH2` binned
/// template or counting channels!) into a unified runnable [`CompiledWorkspace`].
///
/// Matches CMS Combine `ShapeTools.py` + `ModelTools.py` semantics:
/// - Multiplies datacard `rate` by `<pdf>_norm` (when present in the workspace) and by `r` for
///   signal processes;
/// - Wires `lnN` (symmetric & asymmetric via Combine's exact 6th-order smoothstep), `lnU`,
///   `param` (symmetric & asymmetric bifurcated Gaussian), `rateParam` (scalar & formula),
///   `extArg`, `flatParam`, `gmN`, `constr`, and `discrete` (`RooMultiPdf` slots);
/// - Compiles any non-parametric (`TH1`/`TH2` or counting/`FAKE`) channels into a
///   [`crate::model::Model`] embedded as [`ParametricChannel::BinnedTemplate`] sharing `r` and all
///   common systematics without double-counting constraints.
pub fn compile_parametric_datacard(
    card_path: &Path,
    mass: &str,
    opts: &CompileOptions,
    log: &dyn Fn(&str),
) -> Result<CompiledWorkspace, String> {
    let card_path_str = card_path
        .to_str()
        .ok_or_else(|| format!("datacard path '{}' is not valid UTF-8", card_path.display()))?;
    let card = crate::datacard::read(card_path_str).map_err(|e| e.0)?;
    let base_dir = card_path.parent().unwrap_or_else(|| Path::new(""));
    let mass_val: Option<f64> = opts.mass.or_else(|| mass.parse::<f64>().ok());

    // 1. Classify channels into parametric (workspace-backed) vs binned/counting.
    let mut is_param_bin: Vec<bool> = Vec::with_capacity(card.bins.len());
    for ch in &card.bins {
        let data_ws =
            crate::shapes::rule(&card, "data_obs", ch).is_some_and(is_workspace_shapes_line);
        let proc_ws =
            card.cells.iter().filter(|(b, _)| b == ch).any(|(_, p)| {
                crate::shapes::rule(&card, p, ch).is_some_and(is_workspace_shapes_line)
            });
        is_param_bin.push(data_ws || proc_ws);
    }

    let param_bins: Vec<usize> = is_param_bin
        .iter()
        .enumerate()
        .filter_map(|(i, &p)| p.then_some(i))
        .collect();
    let binned_bins: Vec<usize> = is_param_bin
        .iter()
        .enumerate()
        .filter_map(|(i, &p)| (!p).then_some(i))
        .collect();

    // Pure binned/counting datacard: wrap directly in a BinnedTemplate channel!
    if param_bins.is_empty() {
        let binned_model = build_binned_model_from_card(&card, mass, log)?;
        let mut model = ParametricModel::new();
        let name = card
            .bins
            .first()
            .cloned()
            .unwrap_or_else(|| "binned".to_string());
        model.add_binned_template(name, binned_model)?;
        model.validate()?;
        return Ok(CompiledWorkspace {
            model,
            discrete_slots: Vec::new(),
            warnings: Vec::new(),
        });
    }

    // 2. Build shared ParametricModel + parameter registry across all parametric channels.
    let mut model = ParametricModel::new();
    let mut discrete_slots: Vec<CompiledDiscreteSlot> = Vec::new();
    let mut warnings: Vec<String> = Vec::new();
    let mut originally_constant: HashSet<usize> = HashSet::new();

    // Register primary POI `r` (or custom POIs if requested).
    let r_param = card.params.iter().find(|p| p.name == "r");
    let (r_init, r_bounds) = match r_param {
        Some(p) => (p.mean, p.bounds()),
        None => (1.0, (0.0, f64::INFINITY)),
    };
    let r_idx = model.add_poi("r", r_init, r_bounds)?;
    if let Some(p) = r_param {
        model.add_asym_gaussian_constraint(r_idx, p.mean, p.sigma_down, p.sigma_up)?;
    }

    // Register datacard lnN / lnU nuisances touching any parametric cell.
    let param_bin_names: HashSet<&str> = param_bins
        .iter()
        .map(|&bi| card.bins[bi].as_str())
        .collect();
    let is_param_cell = |cell_idx: usize| -> bool {
        card.cells
            .get(cell_idx)
            .is_some_and(|(b, _)| param_bin_names.contains(b.as_str()))
    };

    // WS-01: Reject datacard `shape*` systematics affecting workspace-bound/parametric cells
    // rather than silently dropping them.
    for ss in &card.shape_systs {
        if let Some(&(cell_idx, _)) = ss
            .scales
            .iter()
            .find(|&&(c, sc)| sc != 0.0 && is_param_cell(c))
        {
            let (b, p) = &card.cells[cell_idx];
            return Err(format!(
                "shape systematic '{}' ({}) on workspace-bound process '{p}' in channel '{b}' is not supported yet",
                ss.name, ss.kind
            ));
        }
    }
    for (sname, cell_idx) in card.shape_opt_asym.keys() {
        if is_param_cell(*cell_idx) {
            let (b, p) = &card.cells[*cell_idx];
            return Err(format!(
                "shape systematic '{sname}' on workspace-bound process '{p}' in channel '{b}' is not supported yet"
            ));
        }
    }

    for ln in &card.lognormals {
        if !ln.effects.iter().any(|e| is_param_cell(e.cell)) {
            continue;
        }
        let bounds = if ln.flat {
            (-1.0, 1.0)
        } else {
            (f64::NEG_INFINITY, f64::INFINITY)
        };
        let idx = if let Some(existing) = model.index(&ln.name) {
            existing
        } else {
            model.add_param(&ln.name, 0.0, bounds)?
        };
        if !ln.flat {
            model.add_gaussian_constraint(idx, 0.0, 1.0)?;
        }
    }

    // Register datacard gmN nuisances touching parametric cells as dedicated count constraints (`WS-18`).
    for g in &card.gammas {
        if !g.alphas.iter().any(|(c, _)| is_param_cell(*c)) {
            continue;
        }
        let bounds = crate::root_math::gamma_parameter_range(g.n);
        let idx = if let Some(existing) = model.index(&g.name) {
            existing
        } else {
            model.add_param(&g.name, g.n + 1.0, bounds)?
        };
        model.add_count_constraint(CountConstraint::poisson(
            g.name.clone(),
            ParamRef::Param(idx),
            g.n,
        ))?;
    }
    model.groups = card.groups.clone();

    // Register extArgs & rateParams targeting parametric channels (or referenced by formulas/constrs).
    for (name, val, range) in &card.ext_args {
        let bounds = range.unwrap_or((f64::NEG_INFINITY, f64::INFINITY));
        let init = val.clamp(bounds.0, bounds.1);
        if model.index(name).is_none() {
            let idx = model.add_param(name, init, bounds)?;
            if card.constants.iter().any(|c| c == name)
                && !card.params.iter().any(|p| p.name == *name)
            {
                originally_constant.insert(idx);
                model.constant.push(idx);
            }
        }
    }
    for rp in &card.rate_params {
        let touches_param = rp.targets.iter().any(|(bpat, _)| {
            param_bins
                .iter()
                .any(|&bi| glob_matches(bpat, &card.bins[bi]))
        });
        if !touches_param {
            continue;
        }
        let bounds = rp.bounds.unwrap_or((f64::NEG_INFINITY, f64::INFINITY));
        if model.index(&rp.name).is_none() {
            model.add_param(&rp.name, rp.initial, bounds)?;
        }
    }

    // Cache loaded workspaces by `(joined path, ws_name)`.
    let mut ws_cache = WorkspaceCache::new(base_dir, mass_val, opts.apply_snapshot.as_deref());

    // 3. Compile each parametric channel.
    for &bin_idx in &param_bins {
        let ch_name = &card.bins[bin_idx];
        let data_line = crate::shapes::rule(&card, "data_obs", ch_name).ok_or_else(|| {
            format!("parametric channel '{ch_name}' has no shapes line covering data_obs")
        })?;
        let (data_ws_name, data_obj_name) =
            split_workspace_target(data_line, "data_obs", ch_name, mass)?;
        let data_file = data_line
            .file
            .replace("$PROCESS", "data_obs")
            .replace("$CHANNEL", ch_name)
            .replace("$MASS", mass);
        let (data_graph, data_vars, _data_cats) =
            ws_cache.load(&data_file, data_ws_name.as_deref(), log)?;

        // Resolve channel dataset (RooDataSet or RooDataHist) and observable domain.
        enum CardChData {
            Unbinned {
                data: UnbinnedDataset,
                obs_names: Vec<String>,
                obs_ctx: ChannelObsContext,
                obs_nbins: Vec<(String, usize)>,
            },
            Binned {
                data: BinnedParametricData,
                obs_name: String,
                bin_edges: Vec<f64>,
                obs_ctx: ChannelObsContext,
            },
        }

        let ch_data = if let Some(ds) = data_graph.dataset(&data_obj_name) {
            let unb = dataset_def_to_unbinned(ds)?;
            if card.observation[bin_idx] >= 0.0
                && (card.observation[bin_idx] - unb.sum_weights).abs()
                    > 1e-3 * card.observation[bin_idx].max(1.0)
            {
                return Err(format!(
                    "channel '{ch_name}': datacard observation {} differs from dataset '{}' sum_weights {} (use observation -1 to inherit from dataset)",
                    card.observation[bin_idx], data_obj_name, unb.sum_weights
                ));
            }
            let obs_names = unb.observable_names.clone();
            let mut obs_map = HashMap::with_capacity(obs_names.len());
            let mut obs_bounds = Vec::with_capacity(obs_names.len());
            let mut obs_nbins = Vec::new();
            for (oi, oname) in obs_names.iter().enumerate() {
                obs_map.insert(oname.clone(), oi);
                let var = data_vars.get(oname).ok_or_else(|| {
                    format!(
                        "channel '{ch_name}': observable '{oname}' missing from workspace '{}'",
                        data_graph.name
                    )
                })?;
                if !var.min.is_finite() || !var.max.is_finite() || var.max <= var.min {
                    return Err(format!(
                        "channel '{ch_name}': observable '{oname}' has invalid range [{}, {}]",
                        var.min, var.max
                    ));
                }
                obs_bounds.push((var.min, var.max));
                if let Some(nbins) = var.bins.as_ref().map(|b| b.nbins()).filter(|&n| n > 0) {
                    obs_nbins.push((oname.clone(), nbins));
                }
            }
            CardChData::Unbinned {
                data: unb,
                obs_names,
                obs_ctx: ChannelObsContext {
                    obs_map,
                    obs_bounds,
                },
                obs_nbins,
            }
        } else if let Some(dh) = data_graph.datahist(&data_obj_name) {
            let binned = datahist_def_to_binned(dh)?;
            if card.observation[bin_idx] >= 0.0
                && (card.observation[bin_idx] - binned.total_count()).abs()
                    > 1e-3 * card.observation[bin_idx].max(1.0)
            {
                return Err(format!(
                    "channel '{ch_name}': datacard observation {} differs from data_hist '{}' sum_entries {} (use observation -1 to inherit from data_hist)",
                    card.observation[bin_idx],
                    data_obj_name,
                    binned.total_count()
                ));
            }
            let obs_name = binned.observable_name.clone();
            let bin_edges = binned.bin_edges.clone();
            let lo = bin_edges.first().copied().unwrap_or(0.0);
            let hi = bin_edges.last().copied().unwrap_or(1.0);
            let mut obs_map = HashMap::new();
            obs_map.insert(obs_name.clone(), 0);
            CardChData::Binned {
                data: binned,
                obs_name,
                bin_edges,
                obs_ctx: ChannelObsContext {
                    obs_map,
                    obs_bounds: vec![(lo, hi)],
                },
            }
        } else {
            return Err(format!(
                "channel '{ch_name}': data_obs '{data_obj_name}' not found in workspace '{}' ({})",
                data_graph.name, data_line.file
            ));
        };

        let (obs_ctx, unwrap_shape_bin) = match &ch_data {
            CardChData::Unbinned { obs_ctx, .. } => (obs_ctx.clone(), false),
            CardChData::Binned { obs_ctx, .. } => (obs_ctx.clone(), true),
        };

        let channel_idx = model.channels.len();
        let mut components: Vec<ParamComponent> = Vec::new();

        // Lower every process cell in this channel.
        for (cell_idx, (cell_bin, proc_name)) in card.cells.iter().enumerate() {
            if cell_bin != ch_name {
                continue;
            }
            let proc_line = crate::shapes::rule(&card, proc_name, ch_name).ok_or_else(|| {
                format!(
                    "parametric channel '{ch_name}' process '{proc_name}' has no matching shapes line"
                )
            })?;
            let (ws_opt, pdf_obj_name) =
                split_workspace_target(proc_line, proc_name, ch_name, mass)?;
            let proc_file = proc_line
                .file
                .replace("$PROCESS", proc_name)
                .replace("$CHANNEL", ch_name)
                .replace("$MASS", mass);
            let (ws_graph, ws_vars, ws_cats) = ws_cache.load(&proc_file, ws_opt.as_deref(), log)?;
            let is_pdf_target = ws_graph.pdfs.contains_key(&pdf_obj_name);
            let is_dh_target = !is_pdf_target && ws_graph.data_hists.contains_key(&pdf_obj_name);
            if !is_pdf_target && !is_dh_target {
                return Err(format!(
                    "channel '{ch_name}' process '{proc_name}': neither PDF nor RooDataHist '{pdf_obj_name}' found in workspace '{}'",
                    ws_graph.name
                ));
            }
            // WS-03 (audit correction): match Combine ShapeTools.py:1286-1287 by rejecting
            // RooExtendPdf targets bound directly on a datacard `shapes` line.
            if matches!(
                ws_graph.pdf(&pdf_obj_name),
                Some(RooPdfDef::ExtendPdf { .. })
            ) {
                return Err(format!(
                    "channel '{ch_name}' process '{proc_name}': pdf '{pdf_obj_name}' is a RooExtendPdf, this is not supported"
                ));
            }

            let mut sub_potential_obs: HashSet<String> = obs_ctx.obs_map.keys().cloned().collect();
            for ds in ws_graph.datasets.values() {
                for o in &ds.observables {
                    sub_potential_obs.insert(o.clone());
                }
            }
            for dh in ws_graph.data_hists.values() {
                for o in &dh.observables {
                    sub_potential_obs.insert(o.clone());
                }
            }
            // Build a temporary lowering context attached to the shared `model`!
            let mut sub_ctx = LowerCtx {
                graph: ws_graph,
                vars: ws_vars,
                cats: ws_cats,
                model: std::mem::take(&mut model),
                discrete_slots: std::mem::take(&mut discrete_slots),
                warnings: std::mem::take(&mut warnings),
                global_obs: HashSet::new(),
                declared_nuisances: HashSet::new(),
                requested_pois: vec!["r".to_string()],
                known_symbols: ws_vars
                    .keys()
                    .chain(ws_graph.functions.keys())
                    .chain(ws_graph.formulas.keys())
                    .cloned()
                    .collect(),
                potential_obs: sub_potential_obs,
                param_expr_cache: HashMap::new(),
                extracted_constraints: HashSet::new(),
                originally_constant: std::mem::take(&mut originally_constant),
            };

            // Determine yield expression: base rate * optional <pdf>_norm * r * lnN * rateParams.
            let mut yield_factors: Vec<LoweredExpr> = Vec::new();

            // Check gmN override on this cell first.
            let gmn_hit = card.gammas.iter().find_map(|g| {
                g.alphas
                    .iter()
                    .find(|(c, _)| *c == cell_idx)
                    .map(|&(_, alpha)| (g.name.as_str(), alpha))
            });
            if let Some((gmn_name, alpha)) = gmn_hit {
                let g_idx = sub_ctx
                    .model
                    .index(gmn_name)
                    .ok_or_else(|| format!("missing gmN parameter '{gmn_name}'"))?;
                yield_factors.push(LoweredExpr::constant(alpha));
                yield_factors.push(LoweredExpr::param(g_idx));
            } else if is_dh_target {
                // WS-16: RooDataHist targets inherit `sum_entries` for rate == -1.
                let raw_rate = card.rates[cell_idx];
                let base_rate = if (raw_rate + 1.0).abs() <= 1e-12 {
                    ws_graph.data_hists[&pdf_obj_name].sum_entries
                } else if !raw_rate.is_finite() || raw_rate < 0.0 {
                    return Err(format!(
                        "channel '{ch_name}' process '{proc_name}': invalid negative rate {raw_rate} for RooDataHist target '{pdf_obj_name}' (use -1 or >= 0)"
                    ));
                } else {
                    raw_rate
                };
                yield_factors.push(LoweredExpr::constant(base_rate));
            } else {
                // WS-16: Reject negative rates (including -1) on non-DataHist PDF targets.
                let raw_rate = card.rates[cell_idx];
                if !raw_rate.is_finite() || raw_rate < 0.0 {
                    return Err(format!(
                        "channel '{ch_name}' process '{proc_name}': negative rate {raw_rate} is not allowed for PDF target '{pdf_obj_name}' (specify rate >= 0 or bind a RooDataHist for rate -1)"
                    ));
                }
                yield_factors.push(LoweredExpr::constant(raw_rate));
            }

            // Combine ShapeTools.py convention: multiply by `<pdf_obj_name>_norm` when present!
            let norm_name = format!("{pdf_obj_name}_norm");
            if ws_vars.contains_key(&norm_name)
                || ws_graph.functions.contains_key(&norm_name)
                || ws_graph.formulas.contains_key(&norm_name)
            {
                let mut vf = Vec::new();
                yield_factors.push(sub_ctx.resolve_to_expr(&norm_name, &obs_ctx, &mut vf)?);
            }

            let effective_pdf_name = pdf_obj_name.clone();

            let is_signal = card.signals.contains(proc_name);
            if is_signal {
                yield_factors.push(LoweredExpr::param(r_idx));
            }

            // Multiply by all lnN / lnU effects touching this cell.
            let mut log_sum_terms: Vec<LoweredExpr> = Vec::new();
            for ln in &card.lognormals {
                if let Some((kappa_down, kappa_up)) = ln.effect(cell_idx) {
                    let ln_idx = sub_ctx
                        .model
                        .index(&ln.name)
                        .ok_or_else(|| format!("missing lnN parameter '{}'", ln.name))?;
                    let log_lo = LoweredExpr::constant(-kappa_down.ln());
                    let log_hi = LoweredExpr::constant(kappa_up.ln());
                    log_sum_terms.push(lower_asym_log_kappa(
                        LoweredExpr::param(ln_idx),
                        log_lo,
                        log_hi,
                    ));
                }
            }
            if !log_sum_terms.is_empty() {
                let sum_e = lower_addition(log_sum_terms);
                yield_factors.push(compose_expr(
                    Expr::Call("exp".to_string(), vec![Expr::Arg(0)]),
                    vec![sum_e],
                ));
            }

            // Multiply by matching scalar rateParams.
            for rp in &card.rate_params {
                if rp
                    .targets
                    .iter()
                    .any(|(bp, pp)| glob_matches(bp, ch_name) && glob_matches(pp, proc_name))
                {
                    let rp_idx = sub_ctx
                        .model
                        .index(&rp.name)
                        .ok_or_else(|| format!("missing rateParam '{}'", rp.name))?;
                    yield_factors.push(LoweredExpr::param(rp_idx));
                }
            }

            // Multiply by matching rateParam formulas.
            for rf in &card.formulas {
                if rf
                    .targets
                    .iter()
                    .any(|(bp, pp)| glob_matches(bp, ch_name) && glob_matches(pp, proc_name))
                {
                    let mut child_exprs = Vec::with_capacity(rf.args.len());
                    for arg_name in &rf.args {
                        if let Some(idx) = sub_ctx.model.index(arg_name) {
                            child_exprs.push(LoweredExpr::param(idx));
                        } else {
                            let mut vf = Vec::new();
                            child_exprs.push(sub_ctx.resolve_to_expr(arg_name, &obs_ctx, &mut vf)?);
                        }
                    }
                    yield_factors.push(compose_expr(rf.expr.clone(), child_exprs));
                }
            }

            let yield_ref = lower_product(yield_factors).into_param_ref();
            let comp_idx = components.len();

            let comp = if is_dh_target {
                let dh = &ws_graph.data_hists[&effective_pdf_name];
                if dh.observables.len() != 1 || dh.bin_edges.len() != 1 {
                    return Err(format!(
                        "channel '{ch_name}' process '{proc_name}': RooDataHist '{effective_pdf_name}' has {} observables; only 1D RooDataHist targets are supported",
                        dh.observables.len()
                    ));
                }
                let obs_idx =
                    sub_ctx.obs_idx_of(&dh.observables[0], &obs_ctx, &effective_pdf_name)?;
                let hp = HistPdf {
                    obs_idx,
                    bin_edges: dh.bin_edges[0].clone(),
                    bin_contents: dh.weights.clone(),
                    interpolation: HistInterpolation::PiecewiseConstant,
                };
                hp.validate()?;
                ParamComponent {
                    name: proc_name.clone(),
                    pdf: Pdf::Hist(hp),
                    yield_ref,
                    is_signal,
                }
            } else if matches!(
                ws_graph.pdf(&effective_pdf_name),
                Some(RooPdfDef::MultiPdf { .. })
            ) {
                let mut c = sub_ctx.lower_multipdf_component(
                    channel_idx,
                    comp_idx,
                    &effective_pdf_name,
                    yield_ref,
                    None,
                    &obs_ctx,
                    unwrap_shape_bin,
                )?;
                c.name = proc_name.clone();
                c.is_signal = is_signal;
                c
            } else {
                let mut vp = Vec::new();
                let pdf = maybe_unwrap_psb(
                    sub_ctx.lower_pdf_node(&effective_pdf_name, &obs_ctx, &mut vp)?,
                    unwrap_shape_bin,
                );
                ParamComponent {
                    name: proc_name.clone(),
                    pdf,
                    yield_ref,
                    is_signal,
                }
            };

            // Move shared state back out of sub_ctx.
            model = sub_ctx.model;
            discrete_slots = sub_ctx.discrete_slots;
            warnings = sub_ctx.warnings;
            originally_constant = sub_ctx.originally_constant;
            components.push(comp);
        }

        match ch_data {
            CardChData::Unbinned {
                data,
                obs_names,
                obs_ctx,
                obs_nbins,
            } => {
                model.add_channel(ParametricChannel::Unbinned {
                    name: ch_name.clone(),
                    observables: obs_names,
                    domain: obs_ctx.obs_bounds,
                    components,
                    data,
                    masked: false,
                    extended: true,
                })?;
                // Propagate declared RooFit observable binning (`nbins`) from the workspace (`EXT-39`).
                for (obs_name, nbins) in obs_nbins {
                    model.set_observable_nbins(ch_name, obs_name, nbins);
                }
            }
            CardChData::Binned {
                data,
                obs_name,
                bin_edges,
                ..
            } => {
                model.add_channel(ParametricChannel::BinnedParametric {
                    name: ch_name.clone(),
                    observable: obs_name,
                    bin_edges,
                    components,
                    data,
                    masked: false,
                })?;
            }
        }
    }

    // 4. Wire datacard `param` constraints onto existing workspace/datacard parameters.
    for p in &card.params {
        if p.name == "r" {
            continue;
        }
        let idx = if let Some(existing) = model.index(&p.name) {
            if let Some(range) = p.range {
                model.bounds[existing] = range;
                model.initial[existing] = model.initial[existing].clamp(range.0, range.1);
            }
            existing
        } else {
            // Parameter may belong to a binned channel or a formula constraint; register it cleanly.
            model.add_param(&p.name, p.mean, p.bounds())?
        };
        model.add_asym_gaussian_constraint(idx, p.mean, p.sigma_down, p.sigma_up)?;
    }

    // 5. Compile any binned / counting channels (hybrid datacards!) and embed via add_binned_template.
    if !binned_bins.is_empty() {
        let sub_card = slice_binned_datacard(&card, &binned_bins);
        let binned_model = build_binned_model_from_card(&sub_card, mass, log)?;
        let ch_label = if binned_bins.len() == 1 {
            card.bins[binned_bins[0]].clone()
        } else {
            format!("binned_{}_channels", binned_bins.len())
        };
        model.add_binned_template(ch_label, binned_model)?;
    }

    // 6. Wire datacard `constr` formula constraints once all parametric & binned parameters exist.
    for c in &card.constrs {
        let mut eff_args = c.args.clone();
        let known: HashSet<String> = model.names.iter().cloned().collect();
        let rewritten = rewrite_roofit_formula(&c.formula, &mut eff_args, &known)
            .map_err(|e| format!("constr '{}': {e}", c.name))?;
        let expr =
            crate::formula::parse(&rewritten).map_err(|e| format!("constr '{}': {e}", c.name))?;
        expr.check()
            .map_err(|e| format!("constr '{}': {e}", c.name))?;
        let mut arg_indices = Vec::with_capacity(eff_args.len());
        for a in &eff_args {
            let idx = model
                .index(a)
                .ok_or_else(|| format!("constr '{}' references unknown parameter '{a}'", c.name))?;
            arg_indices.push(idx);
        }
        model.add_formula_constraint(&c.name, expr, arg_indices, c.delta)?;
    }

    // 7. Apply datacard frozen / constant directives and flatParam unfreezing.
    // Note (`REV-PHYS-04`): `[nofloat]` nuisances are intentionally NOT frozen here, matching
    // Combine (`ModelTools.py:798-799`) and the binned `Model::new` path where `[nofloat]`
    // only sets `globalConstrained` for HybridNew `--testStat LHC` and still floats in fits.
    for fp in &card.flat_params {
        if let Some(idx) = model.index(fp) {
            originally_constant.remove(&idx);
            model.constant.retain(|&c| c != idx);
        }
    }
    for frozen in card.constants.iter().chain(card.frozen_nuisances.iter()) {
        if let Some(idx) = model.index(frozen) {
            originally_constant.insert(idx);
            if !model.constant.contains(&idx) {
                model.constant.push(idx);
            }
        }
    }

    // Check `discrete` lines against compiled MultiPdf slots.
    for d in &card.discretes {
        if !discrete_slots.iter().any(|s| s.index_name == d.name) {
            warnings.push(format!(
                "datacard declares 'discrete' parameter '{}' which does not match any loaded RooMultiPdf category",
                d.name
            ));
        }
    }

    // Apply optional POI override from `opts.pois`.
    if let Some(custom_pois) = &opts.pois {
        model.pois.clear();
        for pname in custom_pois {
            let idx = model
                .index(pname)
                .ok_or_else(|| format!("requested POI '{pname}' not found in compiled datacard"))?;
            model.pois.push(idx);
        }
    }

    finalize_discrete_slots(&mut model, &mut discrete_slots, &originally_constant);
    model.validate()?;

    let init_nll = model.nll(&model.initial);
    if !init_nll.is_finite() {
        let warn = format!(
            "compiled parametric datacard '{}' evaluates to non-finite initial NLL ({init_nll})",
            card.path
        );
        warnings.push(warn);
    }

    Ok(CompiledWorkspace {
        model,
        discrete_slots,
        warnings,
    })
}

type WsCacheKey = (PathBuf, Option<String>);
type CachedWorkspace = (
    RooWorkspaceGraph,
    HashMap<String, RooVarDef>,
    HashMap<String, RooCatDef>,
);

type LoadedWorkspaceEntry<'a> = (
    &'a RooWorkspaceGraph,
    &'a HashMap<String, RooVarDef>,
    &'a HashMap<String, RooCatDef>,
);

struct WorkspaceCache<'a> {
    base_dir: &'a Path,
    mass_val: Option<f64>,
    apply_snapshot: Option<&'a str>,
    entries: HashMap<WsCacheKey, CachedWorkspace>,
}

impl<'a> WorkspaceCache<'a> {
    fn new(base_dir: &'a Path, mass_val: Option<f64>, apply_snapshot: Option<&'a str>) -> Self {
        Self {
            base_dir,
            mass_val,
            apply_snapshot,
            entries: HashMap::new(),
        }
    }

    fn load(
        &mut self,
        file_str: &str,
        ws_name: Option<&str>,
        log: &dyn Fn(&str),
    ) -> Result<LoadedWorkspaceEntry<'_>, String> {
        let full_path = self.base_dir.join(file_str);
        let key = (full_path.clone(), ws_name.map(String::from));
        if !self.entries.contains_key(&key) {
            log(&format!(
                "  reading workspace {} ({})",
                full_path.display(),
                ws_name.unwrap_or("auto")
            ));
            let graph = load_workspace_any(&full_path, ws_name)?;
            let ws_opts = CompileOptions {
                mass: self.mass_val,
                apply_snapshot: self.apply_snapshot.map(String::from),
                ..CompileOptions::default()
            };
            let vars = build_working_vars(&graph, &ws_opts)?;
            let cats = build_working_cats(&graph, &ws_opts)?;
            self.entries.insert(key.clone(), (graph, vars, cats));
        }
        self.entries
            .get(&key)
            .map(|(g, v, c)| (g, v, c))
            .ok_or_else(|| format!("internal cache error for {}", full_path.display()))
    }
}

fn is_workspace_shapes_line(line: &ShapesLine) -> bool {
    if line.file == "FAKE" {
        return false;
    }
    if line.histogram.contains(':') {
        return true;
    }
    let lower = line.file.to_ascii_lowercase();
    lower.ends_with(".toml") || lower.ends_with(".json") || lower.ends_with(".hs3")
}

fn split_workspace_target(
    line: &ShapesLine,
    process: &str,
    channel: &str,
    mass: &str,
) -> Result<(Option<String>, String), String> {
    let sub = crate::shapes::name(&line.histogram, process, channel, mass);
    if let Some((ws, obj)) = sub.split_once(':') {
        let ws = ws.trim();
        let obj = obj.trim();
        if obj.is_empty() {
            return Err(format!(
                "empty workspace object name in shapes target '{sub}' for {process}/{channel}"
            ));
        }
        let ws_opt = if ws.is_empty() {
            None
        } else {
            Some(ws.to_string())
        };
        Ok((ws_opt, obj.to_string()))
    } else if !sub.trim().is_empty() {
        Ok((None, sub.trim().to_string()))
    } else {
        Ok((None, process.to_string()))
    }
}

fn build_binned_model_from_card(
    card: &Datacard,
    mass: &str,
    log: &dyn Fn(&str),
) -> Result<Model, String> {
    if let Some((exp_card, mc, expanded)) = crate::shapes::expand(card, mass, log)? {
        Model::build(&exp_card, Some(&mc), Some(expanded)).map_err(String::from)
    } else if !card.auto_mc_stats.is_empty() {
        let mc = crate::shapes::read_cells(card, mass, log)?;
        Model::new(card, Some(&mc)).map_err(String::from)
    } else {
        Model::new(card, None).map_err(String::from)
    }
}

/// Extract a self-consistent sub-[`Datacard`] containing only the binned/counting bins in
/// `keep_bins`, remapping cell indices on all `lnN`, `gmN`, `shape*`, `rateParam`, and `param`
/// entries so `shapes::expand` + `Model::build` compile them cleanly.
fn slice_binned_datacard(card: &Datacard, keep_bins: &[usize]) -> Datacard {
    let keep_names: HashSet<&str> = keep_bins.iter().map(|&i| card.bins[i].as_str()).collect();
    let bins: Vec<String> = keep_bins.iter().map(|&i| card.bins[i].clone()).collect();
    let observation: Vec<f64> = keep_bins.iter().map(|&i| card.observation[i]).collect();

    let mut old_to_new_cell: HashMap<usize, usize> = HashMap::new();
    let mut cells = Vec::new();
    let mut rates = Vec::new();
    let mut process_ids = Vec::new();
    for (old_c, (b, p)) in card.cells.iter().enumerate() {
        if keep_names.contains(b.as_str()) {
            let new_c = cells.len();
            old_to_new_cell.insert(old_c, new_c);
            cells.push((b.clone(), p.clone()));
            rates.push(card.rates[old_c]);
            if let Some(&pid) = card.process_ids.get(old_c) {
                process_ids.push(pid);
            }
        }
    }

    let signals: HashSet<String> = cells
        .iter()
        .filter(|(_, p)| card.signals.contains(p))
        .map(|(_, p)| p.clone())
        .collect();

    // Keep only non-workspace shapes lines relevant to binned channels.
    let shapes: Vec<ShapesLine> = card
        .shapes
        .iter()
        .filter(|l| {
            !is_workspace_shapes_line(l)
                && (l.channel == "*" || keep_names.contains(l.channel.as_str()))
        })
        .cloned()
        .collect();

    let lognormals = card
        .lognormals
        .iter()
        .filter_map(|ln| {
            let effects: Vec<_> = ln
                .effects
                .iter()
                .filter_map(|e| {
                    old_to_new_cell
                        .get(&e.cell)
                        .map(|&nc| crate::datacard::Effect { cell: nc, ..*e })
                })
                .collect();
            if effects.is_empty() {
                None
            } else {
                Some(crate::datacard::LogNormal {
                    name: ln.name.clone(),
                    effects,
                    flat: ln.flat,
                })
            }
        })
        .collect::<Vec<_>>();

    let gammas = card
        .gammas
        .iter()
        .filter_map(|g| {
            let alphas: Vec<_> = g
                .alphas
                .iter()
                .filter_map(|&(c, a)| old_to_new_cell.get(&c).map(|&nc| (nc, a)))
                .collect();
            if alphas.is_empty() {
                None
            } else {
                Some(crate::datacard::Gamma {
                    name: g.name.clone(),
                    n: g.n,
                    alphas,
                })
            }
        })
        .collect::<Vec<_>>();

    let shape_systs = card
        .shape_systs
        .iter()
        .filter_map(|s| {
            let scales: Vec<_> = s
                .scales
                .iter()
                .filter_map(|&(c, sc)| old_to_new_cell.get(&c).map(|&nc| (nc, sc)))
                .collect();
            if scales.is_empty() {
                None
            } else {
                Some(crate::datacard::ShapeSyst {
                    name: s.name.clone(),
                    kind: s.kind.clone(),
                    scales,
                })
            }
        })
        .collect::<Vec<_>>();

    let mut shape_opt_asym = HashMap::new();
    for ((sname, old_c), pair) in &card.shape_opt_asym {
        if let Some(&nc) = old_to_new_cell.get(old_c) {
            shape_opt_asym.insert((sname.clone(), nc), *pair);
        }
    }

    let rate_params = card
        .rate_params
        .iter()
        .filter_map(|rp| {
            let targets: Vec<_> = rp
                .targets
                .iter()
                .filter(|(bp, _)| bins.iter().any(|b| glob_matches(bp, b)))
                .cloned()
                .collect();
            if targets.is_empty() {
                None
            } else {
                Some(crate::datacard::RateParam {
                    targets,
                    ..rp.clone()
                })
            }
        })
        .collect::<Vec<_>>();

    let formulas = card
        .formulas
        .iter()
        .filter_map(|rf| {
            let targets: Vec<_> = rf
                .targets
                .iter()
                .filter(|(bp, _)| bins.iter().any(|b| glob_matches(bp, b)))
                .cloned()
                .collect();
            if targets.is_empty() {
                None
            } else {
                Some(crate::datacard::RateFormula {
                    targets,
                    ..rf.clone()
                })
            }
        })
        .collect::<Vec<_>>();

    let auto_mc_stats = card
        .auto_mc_stats
        .iter()
        .filter(|a| bins.iter().any(|b| glob_matches(&a.channel, b)))
        .cloned()
        .collect::<Vec<_>>();

    // Keep extArgs & params referenced by binned rateParams / formulas / r.
    let mut binned_param_names: HashSet<&str> = HashSet::new();
    binned_param_names.insert("r");
    for rp in &rate_params {
        binned_param_names.insert(rp.name.as_str());
    }
    for rf in &formulas {
        for a in &rf.args {
            binned_param_names.insert(a.as_str());
        }
    }
    let ext_args = card
        .ext_args
        .iter()
        .filter(|(n, ..)| binned_param_names.contains(n.as_str()))
        .cloned()
        .collect();
    let params = card
        .params
        .iter()
        .filter(|p| binned_param_names.contains(p.name.as_str()))
        .cloned()
        .collect();

    Datacard {
        path: card.path.clone(),
        bins,
        observation,
        cells,
        rates,
        signals,
        shapes,
        lognormals,
        rate_params,
        params,
        auto_mc_stats,
        gammas,
        shape_systs,
        formulas,
        ext_args,
        constants: card.constants.clone(),
        groups: card.groups.clone(),
        systematics: card.systematics.clone(),
        first_kinds: card.first_kinds.clone(),
        constrs: Vec::new(), // formula constraints are owned directly by ParametricModel
        discretes: Vec::new(),
        nuisance_edits: Vec::new(),
        frozen_nuisances: card.frozen_nuisances.clone(),
        shape_rename_map: card.shape_rename_map.clone(),
        param_rename_map: card.param_rename_map.clone(),
        flipped_shapes: card.flipped_shapes.clone(),
        shape_opt_asym,
        process_ids,
        flat_params: card.flat_params.clone(),
        nofloat: card.nofloat.clone(),
        edits_applied: true,
    }
}
