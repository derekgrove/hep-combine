//! Datacards whose `shapes` lines point into workspaces, also mixed with histogram and counting
//! channels.

use std::collections::hash_map::Entry;
use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};

use super::context::{Build, ChannelObservables, DeclaredNames, LowerCtx};
use super::data::ChannelData;
use super::expr::{rewrite_roofit_formula, LoweredExpr};
use super::selection::{build_working_cats, build_working_vars};
use super::{CompileOptions, CompiledWorkspace};
use crate::datacard::{matches as glob_matches, Datacard, ShapesLine};
use crate::formula;
use crate::model::Model;
use crate::parametric::{CountConstraint, ParamComponent};
use crate::pdfs::{HistInterpolation, HistPdf, ParamRef, Pdf};
use crate::shapes;
use crate::workspace::declarative::load_workspace_any;
use crate::workspace::graph::{RooCatDef, RooPdfDef, RooVarDef, RooWorkspaceGraph};

const UNBOUNDED: (f64, f64) = (f64::NEG_INFINITY, f64::INFINITY);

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
///   [`crate::model::Model`] embedded as
///   [`crate::parametric::ParametricChannel::BinnedTemplate`] sharing `r` and all
///   common systematics without double-counting constraints.
pub fn compile_parametric_datacard(
    card_path: &Path,
    mass: &str,
    opts: &CompileOptions,
    log: &dyn Fn(&str),
) -> Result<CompiledWorkspace, String> {
    let path = card_path
        .to_str()
        .ok_or_else(|| format!("datacard path '{}' is not valid UTF-8", card_path.display()))?;
    let card = crate::datacard::read(path).map_err(|e| e.0)?;
    let (channels, binned): (Vec<usize>, Vec<usize>) =
        (0..card.bins.len()).partition(|&bin| uses_workspace(&card, &card.bins[bin]));

    let mut build = Build::default();
    if channels.is_empty() {
        let name = card.bins.first().map_or("binned", String::as_str);
        let model = build_binned_model(&card, mass, log)?;
        build.model.add_binned_template(name, model)?;
        build.model.validate()?;
        return Ok(build.into_compiled());
    }

    let mut compiler = CardCompiler {
        card: &card,
        channels: &channels,
        build,
        workspaces: WorkspaceCache {
            base_dir: card_path.parent().unwrap_or(Path::new("")),
            mass,
            options: CompileOptions {
                mass: opts.mass.or_else(|| mass.parse().ok()),
                apply_snapshot: opts.apply_snapshot.clone(),
                ..CompileOptions::default()
            },
            log,
            loaded: HashMap::new(),
        },
    };
    compiler.reject_shape_systematics()?;
    compiler.add_card_params()?;
    for &bin in &channels {
        compiler.compile_channel(bin)?;
    }
    compiler.constrain_params()?;
    if !binned.is_empty() {
        let name = match binned.as_slice() {
            [bin] => card.bins[*bin].clone(),
            bins => format!("binned_{}_channels", bins.len()),
        };
        let model = build_binned_model(&binned_part(&card, &binned), mass, log)?;
        compiler.build.model.add_binned_template(name, model)?;
    }
    compiler.add_formula_constraints()?;
    compiler.freeze_and_float();

    let Build {
        model,
        discrete_slots,
        warnings,
        ..
    } = &mut compiler.build;
    for discrete in &card.discretes {
        if !discrete_slots
            .iter()
            .any(|slot| slot.index_name == discrete.name)
        {
            warnings.push(format!(
                "datacard declares 'discrete' parameter '{}' which does not match any loaded RooMultiPdf category",
                discrete.name
            ));
        }
    }
    if let Some(pois) = &opts.pois {
        model.pois.clear();
        for poi in pois {
            let index = model
                .index(poi)
                .ok_or_else(|| format!("requested POI '{poi}' not found in compiled datacard"))?;
            model.pois.push(index);
        }
    }
    let source = format!("compiled parametric datacard '{}'", card.path);
    compiler.build.finish(&source, "")
}

fn uses_workspace(card: &Datacard, channel: &str) -> bool {
    let cells = card.cells.iter().filter(|(bin, _)| bin == channel);
    let processes = cells.map(|(_, process)| process.as_str());
    ["data_obs"]
        .into_iter()
        .chain(processes)
        .any(|process| shapes::rule(card, process, channel).is_some_and(is_workspace_shapes_line))
}

fn is_workspace_shapes_line(line: &ShapesLine) -> bool {
    let file = line.file.to_ascii_lowercase();
    let is_text_workspace = [".toml", ".json", ".hs3"]
        .iter()
        .any(|ext| file.ends_with(ext));
    line.file != "FAKE" && (line.histogram.contains(':') || is_text_workspace)
}

/// Whether one of the `targets` of a rateParam is the cell (`channel`, `process`).
fn applies_to(targets: &[(String, String)], channel: &str, process: &str) -> bool {
    let is_target =
        |(bin, name): &(String, String)| glob_matches(bin, channel) && glob_matches(name, process);
    targets.iter().any(is_target)
}

struct LoadedWorkspace {
    graph: RooWorkspaceGraph,
    vars: HashMap<String, RooVarDef>,
    cats: HashMap<String, RooCatDef>,
}

/// The workspaces of a card, each read once.
struct WorkspaceCache<'c> {
    base_dir: &'c Path,
    mass: &'c str,
    options: CompileOptions,
    log: &'c dyn Fn(&str),
    loaded: HashMap<(PathBuf, Option<String>), LoadedWorkspace>,
}

impl WorkspaceCache<'_> {
    /// The workspace that `line` points to and the name of its object for `process`.
    fn open(
        &mut self,
        line: &ShapesLine,
        process: &str,
        channel: &str,
    ) -> Result<(&LoadedWorkspace, String), String> {
        let fill = |template: &str| shapes::name(template, process, channel, self.mass);
        let target = fill(&line.histogram);
        let (workspace, object) = match target.split_once(':') {
            Some((_, object)) if object.trim().is_empty() => {
                return Err(format!(
                    "empty workspace object name in shapes target '{target}' for {process}/{channel}"
                ));
            }
            Some((workspace, object)) => (workspace.trim(), object.trim()),
            None if target.trim().is_empty() => ("", process),
            None => ("", target.trim()),
        };
        let workspace = (!workspace.is_empty()).then(|| workspace.to_string());
        let path = self.base_dir.join(fill(&line.file));
        let loaded = match self.loaded.entry((path, workspace)) {
            Entry::Occupied(entry) => entry.into_mut(),
            Entry::Vacant(entry) => {
                let (path, workspace) = entry.key();
                let workspace = workspace.as_deref();
                (self.log)(&format!(
                    "  reading workspace {} ({})",
                    path.display(),
                    workspace.unwrap_or("auto")
                ));
                let graph = load_workspace_any(path, workspace)?;
                let vars = build_working_vars(&graph, &self.options)?;
                let cats = build_working_cats(&graph, &self.options)?;
                entry.insert(LoadedWorkspace { graph, vars, cats })
            }
        };
        Ok((loaded, object.to_string()))
    }
}

struct CardCompiler<'c> {
    card: &'c Datacard,
    /// The channels that use workspaces.
    channels: &'c [usize],
    build: Build,
    workspaces: WorkspaceCache<'c>,
}

impl CardCompiler<'_> {
    /// Whether `cell` is in a channel that uses workspaces.
    fn is_parametric(&self, cell: usize) -> bool {
        self.card.cells.get(cell).is_some_and(|(channel, _)| {
            let mut channels = self.channels.iter();
            channels.any(|&bin| self.card.bins[bin] == *channel)
        })
    }

    /// Shape systematics of a PDF are an error, not dropped (`WS-01`).
    fn reject_shape_systematics(&self) -> Result<(), String> {
        let refuse = |systematic: String, cell: usize| {
            let (channel, process) = &self.card.cells[cell];
            Err(format!(
                "shape systematic {systematic} on workspace-bound process '{process}' in channel '{channel}' is not supported yet"
            ))
        };
        for syst in &self.card.shape_systs {
            for &(cell, scale) in &syst.scales {
                if scale != 0.0 && self.is_parametric(cell) {
                    return refuse(format!("'{}' ({})", syst.name, syst.kind), cell);
                }
            }
        }
        let asymmetric = self.card.shape_opt_asym.keys();
        match asymmetric
            .filter(|(_, cell)| self.is_parametric(*cell))
            .min()
        {
            Some((name, cell)) => refuse(format!("'{name}'"), *cell),
            None => Ok(()),
        }
    }

    /// The parameter `name`, added with these values if it is new.
    fn param(&mut self, name: &str, initial: f64, bounds: (f64, f64)) -> Result<usize, String> {
        match self.build.model.index(name) {
            Some(index) => Ok(index),
            None => self.build.model.add_param(name, initial, bounds),
        }
    }

    /// Add `r` and the parameters that the card declares for the channels that use workspaces.
    fn add_card_params(&mut self) -> Result<(), String> {
        let card = self.card;
        if let Some(p) = card.params.iter().find(|p| p.name == "r") {
            let model = &mut self.build.model;
            let r = model.add_poi("r", p.mean, p.bounds())?;
            model.add_asym_gaussian_constraint(r, p.mean, p.sigma_down, p.sigma_up)?;
        } else {
            self.build.model.add_poi("r", 1.0, (0.0, f64::INFINITY))?;
        }
        for l in &card.lognormals {
            if l.effects.iter().any(|e| self.is_parametric(e.cell)) {
                let bounds = if l.flat { (-1.0, 1.0) } else { UNBOUNDED };
                let index = self.param(&l.name, 0.0, bounds)?;
                if !l.flat {
                    self.build.model.add_gaussian_constraint(index, 0.0, 1.0)?;
                }
            }
        }
        for g in &card.gammas {
            if g.alphas.iter().any(|(cell, _)| self.is_parametric(*cell)) {
                let bounds = crate::root_math::gamma_parameter_range(g.n);
                let mean = ParamRef::Param(self.param(&g.name, g.n + 1.0, bounds)?);
                let constraint = CountConstraint::poisson(g.name.clone(), mean, g.n);
                self.build.model.add_count_constraint(constraint)?;
            }
        }
        self.build.model.groups = card.groups.clone();

        for (name, value, range) in &card.ext_args {
            if self.build.model.index(name).is_some() {
                continue;
            }
            let (lo, hi) = range.unwrap_or(UNBOUNDED);
            let index = self.param(name, value.clamp(lo, hi), (lo, hi))?;
            if card.constants.contains(name) && !card.params.iter().any(|p| p.name == *name) {
                self.build.originally_constant.insert(index);
                self.build.model.constant.push(index);
            }
        }
        for rate_param in &card.rate_params {
            let is_target = |channel: &String| {
                let mut targets = rate_param.targets.iter();
                targets.any(|(bin, _)| glob_matches(bin, channel))
            };
            if self.channels.iter().any(|&bin| is_target(&card.bins[bin])) {
                let bounds = rate_param.bounds.unwrap_or(UNBOUNDED);
                self.param(&rate_param.name, rate_param.initial, bounds)?;
            }
        }
        Ok(())
    }

    fn compile_channel(&mut self, bin: usize) -> Result<(), String> {
        let card = self.card;
        let channel = &card.bins[bin];
        let line = shapes::rule(card, "data_obs", channel).ok_or_else(|| {
            format!("parametric channel '{channel}' has no shapes line covering data_obs")
        })?;
        let (LoadedWorkspace { graph, vars, .. }, object) =
            self.workspaces.open(line, "data_obs", channel)?;
        let data = ChannelData::find(graph, &object)?.ok_or_else(|| {
            format!(
                "channel '{channel}': data_obs '{object}' not found in workspace '{}' ({})",
                graph.name, line.file
            )
        })?;
        let (kind, sum_name, sum) = match &data {
            ChannelData::Unbinned(events) => ("dataset", "sum_weights", events.sum_weights),
            ChannelData::Binned(counts) => ("data_hist", "sum_entries", counts.total_count()),
        };
        let observed = card.observation[bin];
        if observed >= 0.0 && (observed - sum).abs() > 1e-3 * observed.max(1.0) {
            return Err(format!(
                "channel '{channel}': datacard observation {observed} differs from {kind} '{object}' {sum_name} {sum} (use observation -1 to inherit from {kind})"
            ));
        }
        let obs = data
            .observables(vars, &graph.name, f64::INFINITY)
            .map_err(|e| format!("channel '{channel}': {e}"))?;

        let is_binned = matches!(data, ChannelData::Binned(_));
        let mut components = Vec::new();
        for cell in 0..card.cells.len() {
            if card.cells[cell].0 == *channel {
                let component = self.compile_process(cell, components.len(), &obs, is_binned)?;
                components.push(component);
            }
        }
        data.into_channel(channel, components, true, obs, &mut self.build.model)
    }

    fn compile_process(
        &mut self,
        cell: usize,
        component_idx: usize,
        obs: &ChannelObservables,
        is_binned: bool,
    ) -> Result<ParamComponent, String> {
        let card = self.card;
        let (channel, process) = &card.cells[cell];
        let owner = format!("channel '{channel}' process '{process}'");
        let line = shapes::rule(card, process, channel)
            .ok_or_else(|| format!("parametric {owner} has no matching shapes line"))?;
        let (LoadedWorkspace { graph, vars, cats }, object) =
            self.workspaces.open(line, process, channel)?;
        let hist = match (graph.pdf(&object), graph.datahist(&object)) {
            // refused by ShapeTools.py too (`WS-03`)
            (Some(RooPdfDef::ExtendPdf { .. }), _) => {
                return Err(format!(
                    "{owner}: pdf '{object}' is a RooExtendPdf, this is not supported"
                ));
            }
            (Some(_), _) => None,
            (None, Some(hist)) => Some(hist),
            (None, None) => {
                return Err(format!(
                    "{owner}: neither PDF nor RooDataHist '{object}' found in workspace '{}'",
                    graph.name
                ));
            }
        };

        let mut declared = DeclaredNames {
            pois: vec!["r".to_string()],
            observables: obs.names.iter().cloned().collect(),
            ..DeclaredNames::default()
        };
        declared.add_data_observables(graph);
        let mut ctx = LowerCtx::new(graph, vars, cats, &mut self.build, declared, obs.clone());
        ctx.is_binned = is_binned;

        let mut factors = Vec::new();
        let gamma = card.gammas.iter().find_map(|gamma| {
            let (_, alpha) = gamma.alphas.iter().find(|(c, _)| *c == cell)?;
            Some((&gamma.name, *alpha))
        });
        if let Some((name, alpha)) = gamma {
            factors.push(LoweredExpr::constant(alpha));
            factors.push(ctx.card_param(name, "gmN parameter")?);
        } else {
            let rate = card.rates[cell];
            factors.push(LoweredExpr::constant(match hist {
                // `WS-16`
                Some(hist) if (rate + 1.0).abs() <= 1e-12 => hist.sum_entries,
                _ if rate.is_finite() && rate >= 0.0 => rate,
                Some(_) => {
                    return Err(format!(
                        "{owner}: invalid negative rate {rate} for RooDataHist target '{object}' (use -1 or >= 0)"
                    ));
                }
                None => {
                    return Err(format!(
                        "{owner}: negative rate {rate} is not allowed for PDF target '{object}' (specify rate >= 0 or bind a RooDataHist for rate -1)"
                    ));
                }
            }));
        }
        // ShapeTools.py multiplies the rate by `<pdf>_norm` where the workspace has it.
        let norm = format!("{object}_norm");
        if ctx.is_known_symbol(&norm) {
            factors.push(ctx.expr(&norm)?);
        }
        let is_signal = card.signals.contains(process);
        if is_signal {
            factors.push(ctx.card_param("r", "POI")?);
        }
        let mut log_kappas = Vec::new();
        for l in &card.lognormals {
            if let Some((kappa_down, kappa_up)) = l.effect(cell) {
                let log_lo = LoweredExpr::constant(-kappa_down.ln());
                let log_hi = LoweredExpr::constant(kappa_up.ln());
                let theta = ctx.card_param(&l.name, "lnN parameter")?;
                log_kappas.push(LoweredExpr::asym_log_kappa(theta, log_lo, log_hi));
            }
        }
        if !log_kappas.is_empty() {
            factors.push(LoweredExpr::sum(log_kappas).exp());
        }
        for rate_param in &card.rate_params {
            if applies_to(&rate_param.targets, channel, process) {
                factors.push(ctx.card_param(&rate_param.name, "rateParam")?);
            }
        }
        for formula in &card.formulas {
            if applies_to(&formula.targets, channel, process) {
                let mut args = Vec::with_capacity(formula.args.len());
                for name in &formula.args {
                    args.push(match ctx.build.model.index(name) {
                        Some(index) => LoweredExpr::param(index),
                        None => ctx.expr(name)?,
                    });
                }
                factors.push(LoweredExpr::compose(formula.expr.clone(), args));
            }
        }
        let yield_ref = LoweredExpr::product(factors).into_param_ref();

        let (pdf, yield_ref) = if let Some(hist) = hist {
            let ([x], [bin_edges]) = (hist.observables.as_slice(), hist.bin_edges.as_slice())
            else {
                return Err(format!(
                    "{owner}: RooDataHist '{object}' has {} observables; only 1D RooDataHist targets are supported",
                    hist.observables.len()
                ));
            };
            let pdf = HistPdf {
                obs_idx: ctx.observable(&object, x)?,
                bin_edges: bin_edges.clone(),
                bin_contents: hist.weights.clone(),
                interpolation: HistInterpolation::PiecewiseConstant,
            };
            pdf.validate()?;
            (Pdf::Hist(pdf), yield_ref)
        } else if matches!(graph.pdf(&object), Some(RooPdfDef::MultiPdf { .. })) {
            let component =
                ctx.lower_multipdf_component(component_idx, &object, yield_ref, None)?;
            (component.pdf, component.yield_ref)
        } else {
            (ctx.lower_shape(&object)?, yield_ref)
        };
        Ok(ParamComponent {
            name: process.clone(),
            pdf,
            yield_ref,
            is_signal,
        })
    }

    /// The `param` lines, also for parameters of the workspaces.
    fn constrain_params(&mut self) -> Result<(), String> {
        for p in self.card.params.iter().filter(|p| p.name != "r") {
            let model = &mut self.build.model;
            let index = if let Some(index) = model.index(&p.name) {
                if let Some((lo, hi)) = p.range {
                    model.bounds[index] = (lo, hi);
                    model.initial[index] = model.initial[index].clamp(lo, hi);
                }
                index
            } else {
                model.add_param(&p.name, p.mean, p.bounds())?
            };
            model.add_asym_gaussian_constraint(index, p.mean, p.sigma_down, p.sigma_up)?;
        }
        Ok(())
    }

    /// The `constr` lines, which can use every parameter.
    fn add_formula_constraints(&mut self) -> Result<(), String> {
        let model = &mut self.build.model;
        for c in &self.card.constrs {
            let in_constr = |e: String| format!("constr '{}': {e}", c.name);
            let mut args = c.args.clone();
            let is_known = |name: &str| model.index(name).is_some();
            let rewritten = rewrite_roofit_formula(&c.formula, &mut args, is_known);
            let expr = formula::parse(&rewritten.map_err(in_constr)?).map_err(in_constr)?;
            expr.check().map_err(in_constr)?;
            let mut indices = Vec::with_capacity(args.len());
            for arg in &args {
                indices.push(model.index(arg).ok_or_else(|| {
                    format!("constr '{}' references unknown parameter '{arg}'", c.name)
                })?);
            }
            model.add_formula_constraint(&c.name, expr, indices, c.delta)?;
        }
        Ok(())
    }

    /// Apply `flatParam` and what is constant or frozen in the card.
    ///
    /// `[nofloat]` nuisances are not frozen (`REV-PHYS-04`): as in Combine
    /// (`ModelTools.py:798-799`) and in the binned `Model::new` that only sets
    /// `globalConstrained` for HybridNew `--testStat LHC`; fits still float them.
    fn freeze_and_float(&mut self) {
        let Build {
            model,
            originally_constant,
            ..
        } = &mut self.build;
        let card = self.card;
        for name in &card.flat_params {
            if let Some(index) = model.index(name) {
                originally_constant.remove(&index);
                model.constant.retain(|&c| c != index);
            }
        }
        for name in card.constants.iter().chain(&card.frozen_nuisances) {
            if let Some(index) = model.index(name) {
                originally_constant.insert(index);
                if !model.constant.contains(&index) {
                    model.constant.push(index);
                }
            }
        }
    }
}

impl LowerCtx<'_> {
    /// A parameter that the card has added to the model.
    fn card_param(&self, name: &str, what: &str) -> Result<LoweredExpr, String> {
        let index = self.build.model.index(name);
        let index = index.ok_or_else(|| format!("missing {what} '{name}'"))?;
        Ok(LoweredExpr::param(index))
    }
}

/// The model of a card with histograms or counts only.
fn build_binned_model(card: &Datacard, mass: &str, log: &dyn Fn(&str)) -> Result<Model, String> {
    let model = if let Some((card, mc, templates)) = shapes::expand(card, mass, log)? {
        Model::build(&card, Some(&mc), Some(templates))
    } else if card.auto_mc_stats.is_empty() {
        Model::new(card, None)
    } else {
        Model::new(card, Some(&shapes::read_cells(card, mass, log)?))
    };
    model.map_err(String::from)
}

/// The card with only the channels `bins`, which use no workspaces.
fn binned_part(card: &Datacard, bins: &[usize]) -> Datacard {
    let mut out = card.clone();
    out.edits_applied = true;
    out.nuisance_edits.clear();
    // these belong to the whole model
    out.constrs.clear();
    out.discretes.clear();

    out.bins = bins.iter().map(|&bin| card.bins[bin].clone()).collect();
    out.observation = bins.iter().map(|&bin| card.observation[bin]).collect();
    let channels = out.bins.clone();
    let any_channel = |pattern: &str| {
        channels
            .iter()
            .any(|channel| glob_matches(pattern, channel))
    };

    let cells = card.cells.iter().enumerate();
    let kept: Vec<usize> = cells
        .filter(|(_, (channel, _))| channels.contains(channel))
        .map(|(cell, _)| cell)
        .collect();
    out.cells = kept.iter().map(|&cell| card.cells[cell].clone()).collect();
    out.rates = kept.iter().map(|&cell| card.rates[cell]).collect();
    let process_ids = kept.iter().filter_map(|&cell| card.process_ids.get(cell));
    out.process_ids = process_ids.copied().collect();
    let cells = &out.cells;
    out.signals
        .retain(|signal| cells.iter().any(|(_, process)| process == signal));
    out.shapes.retain(|line| {
        !is_workspace_shapes_line(line) && (line.channel == "*" || channels.contains(&line.channel))
    });

    let renumber = |cell: &mut usize| match kept.binary_search(cell) {
        Ok(new_cell) => {
            *cell = new_cell;
            true
        }
        Err(_) => false,
    };
    for l in &mut out.lognormals {
        l.effects.retain_mut(|effect| renumber(&mut effect.cell));
    }
    out.lognormals.retain(|l| !l.effects.is_empty());
    for g in &mut out.gammas {
        g.alphas.retain_mut(|(cell, _)| renumber(cell));
    }
    out.gammas.retain(|g| !g.alphas.is_empty());
    for s in &mut out.shape_systs {
        s.scales.retain_mut(|(cell, _)| renumber(cell));
    }
    out.shape_systs.retain(|s| !s.scales.is_empty());
    let asymmetric = card.shape_opt_asym.iter();
    out.shape_opt_asym = asymmetric
        .filter_map(|((name, cell), kappas)| {
            let new_cell = kept.binary_search(cell).ok()?;
            Some(((name.clone(), new_cell), *kappas))
        })
        .collect();

    for r in &mut out.rate_params {
        r.targets.retain(|(channel, _)| any_channel(channel));
    }
    out.rate_params.retain(|r| !r.targets.is_empty());
    for f in &mut out.formulas {
        f.targets.retain(|(channel, _)| any_channel(channel));
    }
    out.formulas.retain(|f| !f.targets.is_empty());
    out.auto_mc_stats.retain(|line| any_channel(&line.channel));

    let mut used: HashSet<&str> = HashSet::from(["r"]);
    used.extend(out.rate_params.iter().map(|r| r.name.as_str()));
    used.extend(
        out.formulas
            .iter()
            .flat_map(|f| f.args.iter().map(String::as_str)),
    );
    out.ext_args
        .retain(|(name, ..)| used.contains(name.as_str()));
    out.params.retain(|p| used.contains(p.name.as_str()));
    out
}
