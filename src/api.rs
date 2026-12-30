//! Narrow, stable, `Serialize`-enabled top-level API facade over binned and parametric/workspace
//! models (`REV-ARCH-07`, `REV-ARCH-08`).
//!
//! All twelve entry points return structured [`CombineError`] values and typed
//! `#[derive(Serialize, Deserialize)]` summary structs stamped with deterministic
//! [`RunProvenance`] metadata (zero hand-assembled JSON):
//!
//! 1. [`load_binned`] — load a CMS Combine text datacard (expanding ROOT shapes when needed)
//! 2. [`load_workspace`] — load and compile a `.root` `RooWorkspace`, declarative `.toml`/`.json`, or HS3 `.hs3`
//! 3. [`fit`] — maximum-likelihood fit (binned or workspace model)
//! 4. [`asymptotic_limits`] — asymptotic CLs/Pmu upper limits (binned or workspace model)
//! 5. [`significance`] — profile-likelihood discovery significance (binned or workspace model)
//! 6. [`diagnostics`] — `FitDiagnostics` pre/post-fit yields, pulls, intervals, and saturated $\chi^2$
//! 7. [`impacts`] — profile-likelihood nuisance impacts on a POI
//! 8. [`profile_scan`] — 1D profiled $2\Delta\mathrm{NLL}$ scan (binned or workspace model)
//! 9. [`envelope_scan`] — 1D `RooMultiPdf` discrete-profiling envelope scan with Laplace-BMA
//! 10. [`goodness_of_fit`] — toy-calibrated saturated, Kolmogorov–Smirnov (`KS`), or Anderson–Darling (`AD`) GoF
//! 11. [`hybrid_limits`] — parallel toy-based `HybridNew` upper limits and expected bands
//! 12. [`export_pyhf`] — export a binned model to schema-valid ATLAS/HEPData `pyhf` `v1.0.0` JSON
//! 13. [`signal_grid`] — shared-background multi-signal hypothesis grid scan (limits + significance)

use std::collections::{BTreeMap, HashMap, HashSet};
use std::path::Path;

use serde::{Deserialize, Serialize};

use crate::backend::EnsembleMonitor;
pub use crate::backend::{Backend, EnsembleStats};
use crate::cards::format_datacard;
use crate::cards::tools::{prune_uncertainties, PruneOptions, PruneReport};
use crate::datacard::{self, Datacard};
use crate::diagnostics::{
    fit_diagnostics_options, BinYields, Diagnostics, FitDiagnosticsOptions, FitEntry,
};
use crate::discrete::{fit_discrete, profile_envelope_1d, DiscreteModel, EnvelopeStrategy};
use crate::error::CombineError;
use crate::fit::{find_minima, fit as kernel_fit, FitResult};
use crate::gof_extra::{run_gof_extra, GofAlgorithm, GofExtraOptions};
use crate::hs3::{
    export_model_to_hs3_json_with_profile_typed, import_model_from_hs3_json_typed,
    model_to_hs3_typed, model_to_pyhf_typed,
};
pub use crate::hs3::{Hs3Export, Hs3ExportProfile};
use crate::impacts::impacts as rust_impacts;
use crate::likelihood::{
    assess_asymptotic_validity_typed, asymptotic_limits_generic_typed, significance_generic_typed,
    DiscreteLikelihood,
};
use crate::model::{McErrors, Model};
use crate::multidim::{multi_dim_fit_typed, MultiDimAlgo, MultiDimOptions};
use crate::parametric::{fit_parametric, profile_nll_1d_parametric, ParametricModel};
use crate::provenance::{sha256_file, sha256_hex, InputDigest, RunProvenance};
use crate::shapes;
pub use crate::signal_grid::{
    SharedBackgroundCache, SignalGridOptions, SignalGridPointResult, SignalGridResult,
    SignalPointSpec, SignalRates,
};
use crate::stats::{LimitRule, LimitsOptions, SignificanceOptions};

use crate::toys::{hybrid_new_limit_typed, HybridNewOptions, HybridRule, TestStatKind, ToyMode};
use crate::workspace::{
    compile_workspace_typed, parse_declarative_toml_typed, read_workspace_typed,
    summarize_workspace, CompileOptions, CompiledWorkspace, RooWorkspaceGraph,
};
use crate::zscore;

/// Convenience result alias for top-level [`crate::api`] entry points returning [`CombineError`].
pub type CombineResult<T> = Result<T, CombineError>;

/// The builder methods of the options `$options`: `with_x(field: type) => value` sets the field to the value.
macro_rules! setters {
    ($options:ident { $($(#[$doc:meta])* $method:ident($field:ident: $type:ty) => $value:expr;)+ }) => {
        impl $options {
            $(
                $(#[$doc])*
                pub fn $method(mut self, $field: $type) -> Self {
                    self.$field = $value;
                    self
                }
            )+
        }
    };
}

// ============================================================================
// Opaque Model Wrappers & Shared ModelRef
// ============================================================================

/// Opaque wrapper around a loaded CMS Combine binned datacard and compiled [`Model`].
#[derive(Debug, Clone)]
pub struct BinnedModel {
    card: Datacard,
    /// Original unexpanded datacard when `shapes::expand_with_files` expanded ROOT shapes (`CLI-08`).
    raw_card: Option<Datacard>,
    /// Preserved `(McErrors, Expanded)` payload from shape expansion so `prune()` can rebuild
    /// shape templates and `autoMCStats` cleanly (`CLI-08`).
    shape_payload: Option<(McErrors, shapes::Expanded)>,
    /// Sorted, deduplicated SHA-256 digests of all external ROOT shape files opened (`CLI-15`).
    shape_files: Vec<InputDigest>,
    model: Model,
    source_path: Option<String>,
    source_sha256: Option<String>,
    mass: String,
}

impl BinnedModel {
    /// Load a CMS Combine binned datacard from `path`, expanding ROOT shapes with `$MASS = mass`
    /// when needed, hashing all opened ROOT shape files (`CLI-15`), and retaining unexpanded card
    /// metadata so [`Self::prune`] preserves templates and `autoMCStats` (`CLI-08`).
    pub fn from_file(path: impl AsRef<Path>, mass: &str) -> Result<Self, CombineError> {
        let path_ref = path.as_ref();
        let path_str = path_ref.display().to_string();
        let text = std::fs::read_to_string(path_ref)
            .map_err(|e| CombineError::io_with_path(&path_str, e))?;
        let sha = sha256_hex(text.as_bytes());
        let card = datacard::parse_typed(&path_str, &text)?;

        let (expanded, opened_files) = shapes::expand_with_files_typed(&card, mass, &crate::quiet)?;
        let shape_files = InputDigest::of_files(&opened_files)?;
        let Some((expanded, mc, extra)) = expanded else {
            let model = Model::new(&card, None)?;
            return Ok(Self {
                shape_files,
                ..Self::from_parts(card, model, Some(path_str), Some(sha), mass)
            });
        };
        let model = Model::build(&expanded, Some(&mc), Some(extra.clone()))?;
        Ok(Self {
            raw_card: Some(card),
            shape_payload: Some((mc, extra)),
            shape_files,
            ..Self::from_parts(expanded, model, Some(path_str), Some(sha), mass)
        })
    }

    /// Alias for [`Self::from_file`]: load a CMS Combine binned datacard from `path`, expanding
    /// ROOT shapes with `$MASS = mass` via typed [`crate::error::EngineError`] propagation.
    pub fn from_datacard(path: impl AsRef<Path>, mass: &str) -> Result<Self, CombineError> {
        Self::from_file(path, mass)
    }

    /// Parse an in-memory CMS Combine datacard text into a counting [`BinnedModel`].
    pub fn from_text(name: &str, text: &str) -> Result<Self, CombineError> {
        let sha = sha256_hex(text.as_bytes());
        let card = datacard::parse_typed(name, text)?;
        let model = Model::new(&card, None)?;
        let path = Some(name.to_string());
        Ok(Self::from_parts(card, model, path, Some(sha), "120"))
    }

    /// Wrap an already-constructed `(Datacard, Model)` pair with optional provenance metadata.
    pub fn from_parts(
        card: Datacard,
        model: Model,
        source_path: Option<String>,
        source_sha256: Option<String>,
        mass: impl Into<String>,
    ) -> Self {
        Self {
            card,
            raw_card: None,
            shape_payload: None,
            shape_files: Vec::new(),
            model,
            source_path,
            source_sha256,
            mass: mass.into(),
        }
    }

    /// Prune small `lnN` uncertainties and optional zero-rate backgrounds while preserving all
    /// shape templates, `autoMCStats` MC errors, and shape-file digests (`CLI-08`).
    ///
    /// Whenever pruning drops any cell, entry, or systematic, `source_sha256` on the returned
    /// [`BinnedModel`] is recomputed deterministically from the canonical pruned datacard text so
    /// provenance never carries the stale unpruned card digest.
    pub fn prune(&self, opts: &PruneOptions) -> Result<(Self, PruneReport), CombineError> {
        let Some(raw) = &self.raw_card else {
            let (card, report) = prune_uncertainties(&self.card, opts);
            let source_sha256 = self.sha256_of_pruned(&card, &report);
            let model = Model::new(&card, None)?;
            let shape_files = self.shape_files.clone();
            let pruned = Self {
                shape_files,
                ..self.pruned(card, model, source_sha256)
            };
            return Ok((pruned, report));
        };
        let (raw, report) = prune_uncertainties(raw, opts);
        let source_sha256 = self.sha256_of_pruned(&raw, &report);
        match shapes::expand_with_files_typed(&raw, &self.mass, &crate::quiet) {
            Ok((Some((expanded, mc, extra)), opened_files)) => {
                let shape_files = InputDigest::of_files(&opened_files)?;
                let model = Model::build(&expanded, Some(&mc), Some(extra.clone()))?;
                let pruned = Self {
                    raw_card: Some(raw),
                    shape_payload: Some((mc, extra)),
                    shape_files,
                    ..self.pruned(expanded, model, source_sha256)
                };
                Ok((pruned, report))
            }
            Ok((None, _)) => {
                let model = Model::new(&raw, None)?;
                Ok((self.pruned(raw, model, source_sha256), report))
            }
            Err(e) => self.prune_expanded(raw, opts).unwrap_or(Err(e.into())),
        }
    }

    /// [`Self::prune`] where the ROOT shape files are no longer on disk (e.g. an in-memory test that removed its
    /// scratch directory after `load_binned`): prune the expanded card and reuse the cached `(McErrors, Expanded)`
    /// payload. `None` where that payload does not fit the pruned card: its cells and the templates' morphing
    /// parameters have to stay.
    fn prune_expanded(
        &self,
        raw: Datacard,
        opts: &PruneOptions,
    ) -> Option<Result<(Self, PruneReport), CombineError>> {
        let (mc, extra) = self.shape_payload.as_ref()?;
        let morphs = extra.templates.iter().flat_map(|t| &t.morphs);
        let morph_names: HashSet<&String> = morphs.map(|morph| &morph.name).collect();
        let mut dropped = opts.force_drop_systematics.iter();
        if opts.drop_zero_rate_backgrounds || dropped.any(|name| morph_names.contains(name)) {
            return None;
        }
        let mut opts = opts.clone();
        for name in morph_names {
            if !opts.keep_systematics.contains(name) {
                opts.keep_systematics.push(name.clone());
            }
        }
        let (expanded, report) = prune_uncertainties(&self.card, &opts);
        let source_sha256 = self.sha256_of_pruned(&expanded, &report);
        let model = match Model::build(&expanded, Some(mc), Some(extra.clone())) {
            Ok(model) => model,
            Err(e) => return Some(Err(e.into())),
        };
        let pruned = Self {
            raw_card: Some(raw),
            shape_payload: Some((mc.clone(), extra.clone())),
            shape_files: self.shape_files.clone(),
            ..self.pruned(expanded, model, source_sha256)
        };
        Some(Ok((pruned, report)))
    }

    /// This model with another card, without shapes.
    fn pruned(&self, card: Datacard, model: Model, source_sha256: Option<String>) -> Self {
        let path = self.source_path.clone();
        Self::from_parts(card, model, path, source_sha256, self.mass.clone())
    }

    /// SHA-256 digest of the pruned `card`, or the original source digest when nothing was pruned.
    fn sha256_of_pruned(&self, card: &Datacard, report: &PruneReport) -> Option<String> {
        let unchanged = report.dropped_cells.is_empty()
            && report.dropped_entries.is_empty()
            && report.dropped_systematics.is_empty();
        if unchanged {
            return self.source_sha256.clone();
        }
        Some(sha256_hex(format_datacard(card).as_bytes()))
    }

    /// Digests of all external ROOT shape files opened when loading this model (`CLI-15`).
    pub fn shape_files(&self) -> &[InputDigest] {
        &self.shape_files
    }

    /// Source file path (or logical name) recorded when this model was loaded.
    pub fn source_path(&self) -> Option<&str> {
        self.source_path.as_deref()
    }

    /// Lowercase SHA-256 digest of the input datacard bytes, when available.
    pub fn source_sha256(&self) -> Option<&str> {
        self.source_sha256.as_deref()
    }

    /// Mass value (`$MASS`) used when expanding shapes.
    pub fn mass(&self) -> &str {
        &self.mass
    }

    /// Primary parameter of interest (POI) name.
    pub fn poi(&self) -> &str {
        &self.model.poi
    }

    /// All active POI names in model order.
    pub fn pois(&self) -> Vec<String> {
        self.model
            .pois
            .iter()
            .filter_map(|&idx| self.model.names.get(idx).cloned())
            .collect()
    }

    /// All parameter names in model order.
    pub fn parameter_names(&self) -> &[String] {
        &self.model.names
    }

    /// All channel/bin names in model order.
    pub fn bins(&self) -> &[String] {
        &self.model.bins
    }

    /// Number of bins in the compiled model.
    pub fn n_bins(&self) -> usize {
        self.model.bins.len()
    }

    /// Number of parameters in the compiled model.
    pub fn n_parameters(&self) -> usize {
        self.model.names.len()
    }

    /// Human-readable one-block summary of the underlying datacard and model.
    pub fn summary(&self) -> String {
        format!(
            "{}\n  model: {} parameters ({} POIs: {}), {} bins",
            self.card.summary(),
            self.model.names.len(),
            self.model.pois.len(),
            self.pois().join(", "),
            self.model.bins.len(),
        )
    }

    /// Read-only access to the underlying binned [`Model`] kernel.
    #[doc(hidden)]
    pub fn inner(&self) -> &Model {
        &self.model
    }

    /// Read-only access to the underlying parsed [`Datacard`].
    #[doc(hidden)]
    pub fn card(&self) -> &Datacard {
        &self.card
    }

    fn provenance(&self, command: &str) -> RunProvenance {
        RunProvenance::new(command)
            .with_input(self.source_path.clone(), self.source_sha256.clone())
            .with_shape_file_digests(self.shape_files.clone())
            .with_extra("mass", &self.mass)
            .with_extra("model_family", "binned")
    }

    /// Build a provenance record for an external operation on this model (used by bindings).
    pub fn provenance_for(&self, command: &str) -> RunProvenance {
        self.provenance(command)
    }

    /// Clone the model with the requested POI bounds applied.
    fn with_poi_bounds(
        &self,
        r_min: Option<f64>,
        r_max: Option<f64>,
    ) -> Result<Model, CombineError> {
        let mut model = self.model.clone();
        if r_min.is_some() || r_max.is_some() {
            let poi = model.primary_poi();
            set_poi_bounds(
                &mut model.bounds[poi],
                &mut model.initial[poi],
                r_min,
                r_max,
            )?;
        }
        Ok(model)
    }
}

/// Opaque wrapper around a loaded and compiled parametric / `RooMultiPdf` [`CompiledWorkspace`].
#[derive(Debug, Clone)]
pub struct WorkspaceModel {
    graph: RooWorkspaceGraph,
    compiled: CompiledWorkspace,
    source_path: Option<String>,
    source_sha256: Option<String>,
}

impl WorkspaceModel {
    /// Load and compile a parametric / `RooMultiPdf` workspace from `path` (`.root`, `.toml`,
    /// `.json`, or HS3 `.hs3`), storing its SHA-256 provenance digest.
    pub fn from_file(
        path: impl AsRef<Path>,
        opts: &WorkspaceLoadOptions,
    ) -> Result<Self, CombineError> {
        let path_ref = path.as_ref();
        let path_str = path_ref.display().to_string();
        let sha = sha256_file(path_ref)?;
        let graph = read_workspace_typed(path_ref, opts.workspace_name.as_deref())?;
        Self::compile(graph, opts, Some(path_str), Some(sha))
    }

    fn compile(
        graph: RooWorkspaceGraph,
        opts: &WorkspaceLoadOptions,
        source_path: Option<String>,
        source_sha256: Option<String>,
    ) -> Result<Self, CombineError> {
        let compiled = compile_workspace_typed(&graph, &opts.to_compile_options(), opts.strict)?;
        Ok(Self {
            graph,
            compiled,
            source_path,
            source_sha256,
        })
    }

    /// Alias for [`Self::from_file`]: load and compile a parametric / `RooMultiPdf` workspace
    /// from `path` (`.root`, `.toml`, `.json`, or HS3 `.hs3`) via typed
    /// [`crate::error::EngineError`] propagation.
    pub fn from_path(
        path: impl AsRef<Path>,
        opts: &WorkspaceLoadOptions,
    ) -> Result<Self, CombineError> {
        Self::from_file(path, opts)
    }

    /// Parse and compile an in-memory declarative TOML workspace string.
    pub fn from_toml(text: &str, opts: &WorkspaceLoadOptions) -> Result<Self, CombineError> {
        let sha = sha256_hex(text.as_bytes());
        let graph = parse_declarative_toml_typed(text, None)?;
        Self::compile(graph, opts, Some("<inline.toml>".to_string()), Some(sha))
    }

    /// Recompile the already-loaded workspace graph with overridden [`WorkspaceLoadOptions`]
    /// (for example a different `pdf_name`, `data_name`, `pois`, `mass`, or `apply_snapshot`)
    /// without re-reading or re-parsing from disk, preserving `source_path` and `source_sha256`.
    pub fn recompile(&self, opts: &WorkspaceLoadOptions) -> Result<Self, CombineError> {
        let (path, sha) = (self.source_path.clone(), self.source_sha256.clone());
        Self::compile(self.graph.clone(), opts, path, sha)
    }

    /// Workspace name decoded from the input file.
    pub fn name(&self) -> &str {
        &self.graph.name
    }

    /// Source file path recorded when this workspace was loaded.
    pub fn source_path(&self) -> Option<&str> {
        self.source_path.as_deref()
    }

    /// Lowercase SHA-256 digest of the input workspace bytes, when available.
    pub fn source_sha256(&self) -> Option<&str> {
        self.source_sha256.as_deref()
    }

    /// All compiled parameter names.
    pub fn parameter_names(&self) -> &[String] {
        &self.compiled.model.names
    }

    /// Active POI names in the compiled workspace.
    pub fn pois(&self) -> Vec<String> {
        self.compiled
            .model
            .pois
            .iter()
            .filter_map(|&idx| self.compiled.model.names.get(idx).cloned())
            .collect()
    }

    /// Whether this workspace contains one or more `RooMultiPdf` discrete slots.
    pub fn has_multipdf(&self) -> bool {
        self.compiled.has_multipdf()
    }

    /// Number of `RooMultiPdf` discrete slots in this workspace.
    pub fn n_discrete_slots(&self) -> usize {
        self.compiled.discrete_slots.len()
    }

    /// Non-fatal compilation warnings recorded when compiling this workspace.
    pub fn warnings(&self) -> &[String] {
        &self.compiled.warnings
    }

    /// Human-readable structural summary of variables, PDFs, datasets, and `ModelConfig`s.
    pub fn summarize(&self) -> String {
        summarize_workspace(&self.graph)
    }

    /// Read-only access to the underlying [`CompiledWorkspace`].
    #[doc(hidden)]
    pub fn compiled(&self) -> &CompiledWorkspace {
        &self.compiled
    }

    /// Read-only access to the decoded [`RooWorkspaceGraph`].
    #[doc(hidden)]
    pub fn graph(&self) -> &RooWorkspaceGraph {
        &self.graph
    }

    fn provenance(&self, command: &str) -> RunProvenance {
        RunProvenance::new(command)
            .with_input(self.source_path.clone(), self.source_sha256.clone())
            .with_extra("model_family", "workspace")
            .with_extra("workspace_name", &self.graph.name)
    }

    /// Build a provenance record for an external operation on this workspace (used by bindings).
    pub fn provenance_for(&self, command: &str) -> RunProvenance {
        self.provenance(command)
    }

    /// Clone the compiled workspace with the requested POI bounds applied. Applying the bounds
    /// before building `DiscreteModel` ensures `RooMultiPdf` profiling uses the same POI range
    /// as non-envelope fits (`CLI-07`).
    fn with_poi_bounds(
        &self,
        r_min: Option<f64>,
        r_max: Option<f64>,
    ) -> Result<CompiledWorkspace, CombineError> {
        let mut compiled = self.compiled.clone();
        if r_min.is_some() || r_max.is_some() {
            let model = &mut compiled.model;
            let poi = model.primary_poi().map_err(CombineError::classify)?;
            set_poi_bounds(
                &mut model.bounds[poi],
                &mut model.initial[poi],
                r_min,
                r_max,
            )?;
        }
        Ok(compiled)
    }
}

/// Borrowed reference to either supported model family ([`BinnedModel`] or [`WorkspaceModel`]).
#[non_exhaustive]
#[derive(Debug, Clone, Copy)]
pub enum ModelRef<'a> {
    /// A CMS Combine binned datacard model.
    Binned(&'a BinnedModel),
    /// A compiled parametric / `RooMultiPdf` workspace model.
    Workspace(&'a WorkspaceModel),
}

impl<'a> From<&'a BinnedModel> for ModelRef<'a> {
    fn from(model: &'a BinnedModel) -> Self {
        ModelRef::Binned(model)
    }
}

impl<'a> From<&'a WorkspaceModel> for ModelRef<'a> {
    fn from(ws: &'a WorkspaceModel) -> Self {
        ModelRef::Workspace(ws)
    }
}

/// A model as the asymptotic formulas take it.
enum Likelihood {
    Binned(Model),
    Parametric(ParametricModel),
    Discrete(DiscreteLikelihood),
}

impl ModelRef<'_> {
    /// The primary POI and the likelihood with `r_min` for the lower end of its range, and the provenance of
    /// `command`.
    fn likelihood(
        self,
        command: &str,
        r_min: Option<f64>,
    ) -> Result<(String, Likelihood, RunProvenance), CombineError> {
        match self {
            ModelRef::Binned(bm) => {
                let model = bm.with_poi_bounds(r_min, None)?;
                let poi = model.poi.clone();
                Ok((poi, Likelihood::Binned(model), bm.provenance(command)))
            }
            ModelRef::Workspace(ws) => {
                let compiled = ws.with_poi_bounds(r_min, None)?;
                let poi = compiled.model.primary_poi();
                let poi = compiled.model.names[poi.map_err(CombineError::classify)?].clone();
                let likelihood = if compiled.has_multipdf() {
                    let model = DiscreteModel::from_compiled_typed(&compiled)?;
                    Likelihood::Discrete(model.with_strategy(EnvelopeStrategy::Auto))
                } else {
                    Likelihood::Parametric(compiled.model)
                };
                Ok((poi, likelihood, ws.provenance(command)))
            }
        }
    }
}

// ============================================================================
// Shared Config Enums & Serialization Helpers
// ============================================================================

fn unknown_choice(what: &str, given: &str, expected: &str) -> CombineError {
    CombineError::Schema(format!("unknown {what} '{given}' (expected {expected})"))
}

/// Exclusion rule for asymptotic and hybrid upper limits.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ApiLimitRule {
    /// Modified frequentist `CLs = p_mu / (1 - p_b)` (LHC default).
    #[default]
    Cls,
    /// Pure frequentist signal-plus-background p-value `p_mu`.
    Pmu,
}

impl ApiLimitRule {
    /// Parse a case-insensitive rule string (`"CLs"` or `"Pmu"`).
    pub fn parse(raw: &str) -> Result<Self, CombineError> {
        Ok(match raw.trim().to_ascii_lowercase().as_str() {
            "cls" => Self::Cls,
            "pmu" => Self::Pmu,
            other => return Err(unknown_choice("limit rule", other, "'CLs' or 'Pmu'")),
        })
    }

    fn to_stats_rule(self) -> LimitRule {
        match self {
            Self::Cls => LimitRule::Cls,
            Self::Pmu => LimitRule::Pmu,
        }
    }

    fn to_hybrid_rule(self) -> HybridRule {
        match self {
            Self::Cls => HybridRule::Cls,
            Self::Pmu => HybridRule::Pmu,
        }
    }
}

/// Discrete-profiling envelope optimization strategy.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ApiEnvelopeStrategy {
    /// Automatic selection (`Exhaustive` up to 2,048 combinations, else `CoordDescent`).
    #[default]
    Auto,
    /// Exact full enumeration across all discrete candidate combinations.
    Exhaustive,
    /// Combine-compatible cyclic coordinate descent.
    CoordDescent,
    /// Exact depth-first branch-and-bound pruning.
    BranchAndBound,
}

impl ApiEnvelopeStrategy {
    /// Parse a case-insensitive strategy string (`auto`, `exhaustive`, `coord_descent`, `branch_and_bound`).
    pub fn parse(raw: &str) -> Result<Self, CombineError> {
        Ok(match raw.trim().to_ascii_lowercase().as_str() {
            "auto" => Self::Auto,
            "exhaustive" => Self::Exhaustive,
            "coord" | "coord_descent" | "coordinate_descent" | "cascade" => Self::CoordDescent,
            "bnb" | "branch_and_bound" | "branch-and-bound" => Self::BranchAndBound,
            other => {
                return Err(unknown_choice(
                    "envelope strategy",
                    other,
                    "'auto', 'exhaustive', 'coord_descent', or 'branch_and_bound'",
                ))
            }
        })
    }

    fn to_engine(self) -> EnvelopeStrategy {
        match self {
            Self::Auto => EnvelopeStrategy::Auto,
            Self::Exhaustive => EnvelopeStrategy::Exhaustive,
            Self::CoordDescent => EnvelopeStrategy::CoordDescent,
            Self::BranchAndBound => EnvelopeStrategy::BranchAndBound,
        }
    }
}

fn strategy_name(s: EnvelopeStrategy) -> String {
    match s {
        EnvelopeStrategy::Auto => "auto",
        EnvelopeStrategy::Exhaustive => "exhaustive",
        EnvelopeStrategy::CoordDescent => "coord_descent",
        EnvelopeStrategy::BranchAndBound => "branch_and_bound",
    }
    .to_string()
}

/// Goodness-of-Fit test statistic algorithm.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ApiGofAlgorithm {
    /// Baker–Cousins saturated likelihood-ratio test statistic (`--algo saturated`).
    #[default]
    Saturated,
    /// Discrete-bin Kolmogorov–Smirnov statistic (`--algo KS`).
    Ks,
    /// Discrete-bin Anderson–Darling statistic (`--algo AD`).
    Ad,
}

impl ApiGofAlgorithm {
    /// Parse a case-insensitive algorithm string (`saturated`, `ks`, or `ad`).
    pub fn parse(raw: &str) -> Result<Self, CombineError> {
        Ok(match raw.trim().to_ascii_lowercase().as_str() {
            "saturated" => Self::Saturated,
            "ks" | "kolmogorov_smirnov" | "kolmogorov-smirnov" => Self::Ks,
            "ad" | "anderson_darling" | "anderson-darling" => Self::Ad,
            other => {
                return Err(unknown_choice(
                    "GoF algorithm",
                    other,
                    "'saturated', 'KS', or 'AD'",
                ))
            }
        })
    }
}

/// Toy generation prescription for GoF and `HybridNew`.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ApiToyMode {
    /// Frequentist parametric bootstrap (`--toysFrequentist`).
    #[default]
    Frequentist,
    /// Prior-predictive / Cousins–Highland toy generation.
    PriorPredictive,
    /// Statistics-only toys with nuisances held at nominal.
    NoSystematics,
}

impl ApiToyMode {
    /// Parse a case-insensitive toy generation mode (`frequentist`, `prior_predictive`, `no_systematics`).
    pub fn parse(raw: &str) -> Result<Self, CombineError> {
        Ok(match raw.trim().to_ascii_lowercase().as_str() {
            "frequentist" => Self::Frequentist,
            "prior_predictive" | "prior-predictive" | "prior" => Self::PriorPredictive,
            "no_systematics" | "no-systematics" | "nosyst" => Self::NoSystematics,
            other => {
                return Err(unknown_choice(
                    "toy mode",
                    other,
                    "'frequentist', 'prior_predictive', or 'no_systematics'",
                ))
            }
        })
    }

    fn to_engine(self) -> ToyMode {
        match self {
            Self::Frequentist => ToyMode::Frequentist,
            Self::PriorPredictive => ToyMode::PriorPredictive,
            Self::NoSystematics => ToyMode::NoSystematics,
        }
    }
}

/// Test statistic selector for `HybridNew`.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ApiTestStat {
    /// One-sided LHC upper-limit test statistic $\tilde{q}_\mu$.
    #[default]
    Lhc,
    /// Unified two-sided Feldman–Cousins statistic with $\hat\mu \ge 0$.
    LhcFc,
    /// Unbounded two-sided profile likelihood ratio $t_\mu$.
    Profile,
    /// LEP simple likelihood ratio.
    Lep,
    /// Tevatron profiled likelihood ratio.
    Tev,
    /// One-sided discovery test statistic $q_0$.
    Mlz,
}

impl ApiTestStat {
    /// Parse a case-insensitive test statistic selector (`lhc`, `lhc_fc`, `profile`, `lep`, `tev`, `mlz`).
    pub fn parse(raw: &str) -> Result<Self, CombineError> {
        Ok(match raw.trim().to_ascii_lowercase().as_str() {
            "lhc" | "lhc-limits" => Self::Lhc,
            "lhc_fc" | "lhc-fc" | "lhc-feldman-cousins" | "fc" => Self::LhcFc,
            "profile" => Self::Profile,
            "lep" => Self::Lep,
            "tev" | "tevatron" => Self::Tev,
            "mlz" | "lhc-significance" => Self::Mlz,
            other => {
                return Err(unknown_choice(
                    "test statistic",
                    other,
                    "'lhc', 'lhc_fc', 'profile', 'lep', 'tev', or 'mlz'",
                ))
            }
        })
    }

    fn to_engine(self) -> TestStatKind {
        match self {
            Self::Lhc => TestStatKind::Lhc,
            Self::LhcFc => TestStatKind::LhcFc,
            Self::Profile => TestStatKind::Profile,
            Self::Lep => TestStatKind::Lep,
            Self::Tev => TestStatKind::Tev,
            Self::Mlz => TestStatKind::Mlz,
        }
    }
}

/// Serialize any facade summary or config struct to pretty-printed RFC 8259 JSON.
pub fn to_json_pretty<T: Serialize>(value: &T) -> Result<String, CombineError> {
    serde_json::to_string_pretty(value)
        .map_err(|e| CombineError::Schema(format!("JSON serialization failed: {e}")))
}

fn finite_opt(v: f64) -> Option<f64> {
    v.is_finite().then_some(v)
}

fn require_finite(label: &str, v: f64) -> Result<f64, CombineError> {
    if v.is_finite() {
        Ok(v)
    } else {
        Err(CombineError::Numerical(format!(
            "{label} is non-finite ({v})"
        )))
    }
}

fn finite_pair(arr: [f64; 2]) -> [Option<f64>; 2] {
    arr.map(finite_opt)
}

fn finite_triple(arr: [f64; 3]) -> [Option<f64>; 3] {
    arr.map(finite_opt)
}

/// An interval both ends of which are finite.
fn finite_interval((lo, hi): (f64, f64)) -> Option<[f64; 2]> {
    Some([finite_opt(lo)?, finite_opt(hi)?])
}

fn extract_parameters(res: &FitResult) -> Result<Vec<ParameterEstimate>, CombineError> {
    let mut out = Vec::with_capacity(res.names.len());
    for (i, name) in res.names.iter().enumerate() {
        let raw_val = res.values.get(i).copied().ok_or_else(|| {
            CombineError::Numerical(format!(
                "fit result missing parameter value for '{name}' at index {i}"
            ))
        })?;
        let value = require_finite(&format!("parameter '{name}' value"), raw_val)?;
        out.push(ParameterEstimate {
            name: name.clone(),
            value,
            error: res.errors.get(i).copied().and_then(finite_opt),
            at_bound: res.at_bound.iter().any(|b| b == name),
        });
    }
    Ok(out)
}

fn extract_covariance(res: &FitResult, include: bool) -> Option<Vec<Vec<f64>>> {
    if !include {
        return None;
    }
    let nrows = res.covariance.nrows();
    let ncols = res.covariance.ncols();
    if nrows == 0 || ncols == 0 {
        return Some(Vec::new());
    }
    if res.covariance.iter().any(|v| !v.is_finite()) {
        return None;
    }
    Some(
        (0..nrows)
            .map(|r| (0..ncols).map(|c| res.covariance[(r, c)]).collect())
            .collect(),
    )
}

/// Give a POI the ends of its range that are asked for.
fn set_poi_bounds(
    bounds: &mut (f64, f64),
    initial: &mut f64,
    r_min: Option<f64>,
    r_max: Option<f64>,
) -> Result<(), CombineError> {
    let (lo, hi) = (r_min.unwrap_or(bounds.0), r_max.unwrap_or(bounds.1));
    if lo.is_nan() || hi.is_nan() || lo > hi {
        return Err(CombineError::Schema(format!(
            "invalid POI bounds [{lo}, {hi}]"
        )));
    }
    *bounds = (lo, hi);
    *initial = initial.clamp(lo, hi);
    Ok(())
}

/// The parameters to hold, each of which has a finite value and is `known` to the model.
fn checked_fixed(
    fixed: &BTreeMap<String, f64>,
    known: impl Fn(&str) -> bool,
) -> Result<Vec<(String, f64)>, CombineError> {
    for (name, value) in fixed {
        if !value.is_finite() {
            return Err(CombineError::Schema(format!(
                "fixed parameter '{name}' value must be finite"
            )));
        }
        if !known(name) {
            return Err(CombineError::unknown_name("parameter", name));
        }
    }
    Ok(fixed.clone().into_iter().collect())
}

/// The index of the POI `name`, or of the primary one.
fn parametric_poi(model: &ParametricModel, name: Option<&String>) -> Result<usize, CombineError> {
    match name {
        Some(name) => {
            let index = model.index(name);
            index.ok_or_else(|| CombineError::unknown_name("poi", name))
        }
        None => model.primary_poi().map_err(CombineError::classify),
    }
}

// ============================================================================
// Config & Summary Structs (100% #[derive(Serialize, Deserialize)])
// ============================================================================

/// Options for [`load_workspace`].
#[non_exhaustive]
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct WorkspaceLoadOptions {
    /// Explicit `RooWorkspace` key inside a binary `.root` file (`None` = auto-detect unique key).
    pub workspace_name: Option<String>,
    /// Override `ModelConfig::pdf`.
    pub pdf_name: Option<String>,
    /// Override dataset name (`"data_obs"`, `"data"`, etc.).
    pub data_name: Option<String>,
    /// Override signal POI list.
    pub pois: Option<Vec<String>>,
    /// Optional Higgs mass value (`MH`).
    pub mass: Option<f64>,
    /// Optional snapshot name to apply before compiling.
    pub apply_snapshot: Option<String>,
    /// When `true`, refuse heuristic PDF/dataset guessing when `ModelConfig` is absent (`EXT-19`).
    pub strict: bool,
}

setters! { WorkspaceLoadOptions {
    /// Set an explicit `RooWorkspace` key inside a binary `.root` file.
    with_workspace_name(workspace_name: impl Into<String>) => Some(workspace_name.into());
    /// Override `ModelConfig::pdf`.
    with_pdf_name(pdf_name: impl Into<String>) => Some(pdf_name.into());
    /// Override dataset name.
    with_data_name(data_name: impl Into<String>) => Some(data_name.into());
    /// Override signal POI list.
    with_pois(pois: Vec<String>) => Some(pois);
    /// Set the Higgs mass value (`MH`).
    with_mass(mass: f64) => Some(mass);
    /// Apply a named snapshot before compiling.
    with_apply_snapshot(apply_snapshot: impl Into<String>) => Some(apply_snapshot.into());
    /// Toggle strict `ModelConfig` validation.
    with_strict(strict: bool) => strict;
}}

impl WorkspaceLoadOptions {
    fn to_compile_options(&self) -> CompileOptions {
        CompileOptions {
            pdf_name: self.pdf_name.clone(),
            data_name: self.data_name.clone(),
            pois: self.pois.clone(),
            mass: self.mass,
            apply_snapshot: self.apply_snapshot.clone(),
        }
    }
}

/// Options for [`fit`].
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct FitOptions {
    /// Parameters held fixed at specified values during the fit.
    pub fixed: BTreeMap<String, f64>,
    /// Optional lower bound override on the primary POI.
    pub r_min: Option<f64>,
    /// Optional upper bound override on the primary POI.
    pub r_max: Option<f64>,
    /// Number of random multi-start trials (`0` = single nominal start).
    pub starts: usize,
    /// Deterministic RNG seed used when `starts > 0` (default `1`).
    pub seed: u64,
    /// Include the post-fit covariance matrix in [`FitSummary`] (default `true`).
    pub include_covariance: bool,
}

impl Default for FitOptions {
    fn default() -> Self {
        Self {
            fixed: BTreeMap::new(),
            r_min: None,
            r_max: None,
            starts: 0,
            seed: 1,
            include_covariance: true,
        }
    }
}

setters! { FitOptions {
    /// Replace the fixed-parameter map.
    with_fixed_map(fixed: BTreeMap<String, f64>) => fixed;
    /// Override the primary POI lower bound.
    with_r_min(r_min: f64) => Some(r_min);
    /// Override the primary POI upper bound.
    with_r_max(r_max: f64) => Some(r_max);
    /// Set the number of random multi-start trials (`0` = nominal start only).
    with_starts(starts: usize) => starts;
    /// Set the RNG seed for multi-start fits.
    with_seed(seed: u64) => seed;
    /// Control whether the post-fit covariance matrix is included in [`FitSummary`].
    with_include_covariance(include_covariance: bool) => include_covariance;
}}

impl FitOptions {
    /// Hold parameter `name` fixed at `value`.
    pub fn with_fixed(mut self, name: impl Into<String>, value: f64) -> Self {
        self.fixed.insert(name.into(), value);
        self
    }
}

/// Best-fit value and Hesse uncertainty for one free parameter.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ParameterEstimate {
    /// Parameter name.
    pub name: String,
    /// Best-fit value (guaranteed finite).
    pub value: f64,
    /// Symmetric Hesse error (`None` if singular or unavailable).
    pub error: Option<f64>,
    /// Whether this parameter ended held on a boundary.
    pub at_bound: bool,
}

/// Serializable result of [`fit`].
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FitSummary {
    /// Whether the fit converged with a positive-definite Hessian.
    pub converged: bool,
    /// Convergence or diagnostic message.
    pub message: String,
    /// Minimum negative log-likelihood (NLL).
    pub nll: f64,
    /// Estimated distance to the minimum (`0.5 * g^T H^-1 g`), `None` if Hessian is singular or non-finite.
    pub edm: Option<f64>,
    /// Wall-clock fit duration in seconds.
    pub seconds: f64,
    /// Free parameter estimates in fit order.
    pub parameters: Vec<ParameterEstimate>,
    /// Post-fit covariance matrix (`None` when omitted or singular).
    pub covariance: Option<Vec<Vec<f64>>>,
    /// Diagnostic warnings emitted at the minimum.
    pub warnings: Vec<String>,
    /// Deterministic run provenance metadata.
    pub provenance: RunProvenance,
    /// Method used to compute the reported Hessian and covariance matrix (`PROP-03`).
    #[serde(default)]
    pub hessian_method: crate::fit::HessianMethod,
    /// Non-smooth likelihood kink sites detected within `1e-5` of the optimum (`PROP-03`).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub kink_sites: Vec<crate::model::KinkSite>,
}

impl FitSummary {
    /// Format a human-readable parameter table (optionally limited to the `top` largest shifts).
    pub fn table(&self, top: Option<usize>) -> String {
        let mut order: Vec<usize> = (0..self.parameters.len()).collect();
        if top.is_some() {
            order.sort_by(|&a, &b| {
                self.parameters[b]
                    .value
                    .abs()
                    .total_cmp(&self.parameters[a].value.abs())
            });
        }
        let limit = top.unwrap_or(order.len()).min(order.len());
        let rows: Vec<String> = order[..limit]
            .iter()
            .map(|&i| {
                let p = &self.parameters[i];
                match p.error {
                    Some(e) => format!("{:40} {:+10.4} ± {:.4}", p.name, p.value, e),
                    None => format!("{:40} {:+10.4} ± N/A", p.name, p.value),
                }
            })
            .collect();
        rows.join("\n")
    }

    /// Render a standalone, zero-CDN offline HTML5 correlation & covariance heatmap viewer.
    pub fn covariance_html(&self, title: &str) -> String {
        let names: Vec<String> = self.parameters.iter().map(|p| p.name.clone()).collect();
        let rows = self.covariance.as_deref().unwrap_or_default();
        let is_square = rows.iter().all(|row| row.len() == rows.len());
        let n = if is_square { rows.len() } else { 0 };
        let cov = nalgebra::DMatrix::from_fn(n, n, |r, c| rows[r][c]);
        crate::html_viewer::render_covariance_viewer_html(&names, &cov, title)
    }
}

/// Options for [`asymptotic_limits`].
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct LimitsConfig {
    /// Confidence level in `(0, 1)` (default `0.95`).
    pub cl: f64,
    /// Compute expected-only limits from the pre-fit Asimov dataset (`--run blind`).
    pub blind: bool,
    /// Use bounded LHC `q_tilde_mu` (`true`, default) or unbounded `q_mu` (`false`).
    pub qtilde: bool,
    /// Exclusion criterion (`Cls` default, or `Pmu`).
    pub rule: ApiLimitRule,
    /// Signal strength for generating the expected-limit Asimov dataset (default `0.0`).
    pub signal_for_expected: f64,
    /// Omit the observed limit (default `false`).
    pub expected_only: bool,
    /// Compute only the observed limit (default `false`).
    pub observed_only: bool,
    /// Optional lower bound override on the primary POI.
    pub r_min: Option<f64>,
}

impl Default for LimitsConfig {
    fn default() -> Self {
        Self {
            cl: 0.95,
            blind: false,
            qtilde: true,
            rule: ApiLimitRule::Cls,
            signal_for_expected: 0.0,
            expected_only: false,
            observed_only: false,
            r_min: None,
        }
    }
}

setters! { LimitsConfig {
    /// Set the confidence level in `(0, 1)`.
    with_cl(cl: f64) => cl;
    /// Enable or disable blind pre-fit Asimov mode.
    with_blind(blind: bool) => blind;
    /// Select bounded `q_tilde_mu` (`true`) or unbounded `q_mu` (`false`).
    with_qtilde(qtilde: bool) => qtilde;
    /// Select the exclusion rule (`Cls` or `Pmu`).
    with_rule(rule: ApiLimitRule) => rule;
    /// Set signal strength used to generate the expected-limit Asimov dataset.
    with_signal_for_expected(signal_for_expected: f64) => signal_for_expected;
    /// Compute only expected limits.
    with_expected_only(expected_only: bool) => expected_only;
    /// Compute only the observed limit.
    with_observed_only(observed_only: bool) => observed_only;
    /// Override the primary POI lower bound.
    with_r_min(r_min: f64) => Some(r_min);
}}

/// Five expected asymptotic upper-limit quantiles (`-2sigma`, `-1sigma`, median, `+1sigma`, `+2sigma`).
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ExpectedLimits {
    /// 2.5% quantile (`-2 sigma`).
    pub minus_2sigma: Option<f64>,
    /// 16% quantile (`-1 sigma`).
    pub minus_1sigma: Option<f64>,
    /// 50% quantile (median expected limit).
    pub median: Option<f64>,
    /// 84% quantile (`+1 sigma`).
    pub plus_1sigma: Option<f64>,
    /// 97.5% quantile (`+2 sigma`).
    pub plus_2sigma: Option<f64>,
}

impl ExpectedLimits {
    fn from_array(arr: [f64; 5]) -> Self {
        let [minus_2sigma, minus_1sigma, median, plus_1sigma, plus_2sigma] = arr.map(finite_opt);
        Self {
            minus_2sigma,
            minus_1sigma,
            median,
            plus_1sigma,
            plus_2sigma,
        }
    }
}

/// Serializable result of [`asymptotic_limits`].
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LimitsSummary {
    /// Primary POI name.
    pub poi: String,
    /// Confidence level.
    pub cl: f64,
    /// Whether bounded LHC `q_tilde_mu` was used.
    pub qtilde: bool,
    /// Active exclusion rule (`cls` or `pmu`).
    pub rule: ApiLimitRule,
    /// Whether blind mode was used.
    pub blind: bool,
    /// Observed upper limit (`None` when blind, `expected_only`, or non-finite).
    pub observed: Option<f64>,
    /// Expected quantile band limits.
    pub expected: ExpectedLimits,
    /// Deterministic run provenance metadata.
    pub provenance: RunProvenance,
}

/// Options for [`significance`].
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct SignificanceConfig {
    /// Evaluate expected significance on a pre-fit Asimov dataset at `expect_signal`.
    pub expected: bool,
    /// Signal strength for the expected Asimov dataset (default `1.0`).
    pub expect_signal: f64,
    /// Allow signed negative significance for deficits below `null_signal` (default `false`).
    pub uncapped: bool,
    /// Null-hypothesis signal strength $\mu_0$ (default `0.0`).
    pub null_signal: f64,
    /// Optional lower bound override on the primary POI.
    pub r_min: Option<f64>,
}

impl Default for SignificanceConfig {
    fn default() -> Self {
        Self {
            expected: false,
            expect_signal: 1.0,
            uncapped: false,
            null_signal: 0.0,
            r_min: None,
        }
    }
}

setters! { SignificanceConfig {
    /// Evaluate expected significance on an Asimov dataset.
    with_expected(expected: bool) => expected;
    /// Set signal strength for expected significance Asimov generation.
    with_expect_signal(expect_signal: f64) => expect_signal;
    /// Allow signed negative significance for deficits below `null_signal`.
    with_uncapped(uncapped: bool) => uncapped;
    /// Set the null-hypothesis signal strength $\mu_0$.
    with_null_signal(null_signal: f64) => null_signal;
    /// Override the primary POI lower bound.
    with_r_min(r_min: f64) => Some(r_min);
}}

/// Serializable result of [`significance`].
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SignificanceSummary {
    /// Primary POI name.
    pub poi: String,
    /// Discovery significance $Z$ (signed when `uncapped` is `true`).
    pub significance: f64,
    /// Test statistic $q_0 = 2[\mathrm{NLL}(\mu_0) - \mathrm{NLL}(\hat\mu)]$.
    pub q0: f64,
    /// Best-fit POI value $\hat\mu$.
    pub best_r: f64,
    /// One-sided $p$-value $p_0 = \Phi(-Z)$.
    pub pvalue: f64,
    /// Whether uncapped signed significance was computed.
    pub uncapped: bool,
    /// Whether this significance was evaluated on an Asimov dataset.
    pub expected: bool,
    /// Null-hypothesis signal strength $\mu_0$.
    pub null_signal: f64,
    /// Deterministic run provenance metadata.
    pub provenance: RunProvenance,
}

/// Options for [`diagnostics`].
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct DiagnosticsConfig {
    /// Number of parameter draws for yield uncertainties (`0` = deterministic linear propagation).
    pub toys: usize,
    /// RNG seed for toy draws (default `1`).
    pub seed: u64,
    /// Skip the signal-plus-background fit (`--skip-sb`).
    pub skip_sb: bool,
    /// Apply RobustHesse covariance repair (`--robust-hesse`).
    pub robust_hesse: bool,
    /// Compute 68% and 95% CL profile-likelihood intervals on the POI (`--do95`).
    pub do95: bool,
    /// Initialize S+B fit from B-only nuisance MLEs (`--init-from-bonly`).
    pub init_from_bonly: bool,
    /// Optional lower bound override on the primary POI.
    pub r_min: Option<f64>,
}

impl Default for DiagnosticsConfig {
    fn default() -> Self {
        Self {
            toys: 0,
            seed: 1,
            skip_sb: false,
            robust_hesse: false,
            do95: false,
            init_from_bonly: false,
            r_min: None,
        }
    }
}

setters! { DiagnosticsConfig {
    /// Set the number of parameter draws for yield uncertainties.
    with_toys(toys: usize) => toys;
    /// Set the RNG seed for toy draws.
    with_seed(seed: u64) => seed;
    /// Skip the signal-plus-background fit.
    with_skip_sb(skip_sb: bool) => skip_sb;
    /// Enable RobustHesse covariance repair.
    with_robust_hesse(robust_hesse: bool) => robust_hesse;
    /// Enable 68% and 95% CL profile-likelihood POI intervals.
    with_do95(do95: bool) => do95;
    /// Initialize S+B fit from B-only nuisance MLEs.
    with_init_from_bonly(init_from_bonly: bool) => init_from_bonly;
    /// Override the primary POI lower bound.
    with_r_min(r_min: f64) => Some(r_min);
}}

/// Pre- or post-fit yields `[value, error]` for one bin (`None` where non-finite, e.g. singular covariance).
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BinYieldSummary {
    /// Bin name.
    pub bin: String,
    /// Whether this bin is masked out of the likelihood.
    pub masked: bool,
    /// Observed count (`None` when masked).
    pub data: Option<f64>,
    /// Total expected yield and uncertainty `[value, error]`.
    pub total: [Option<f64>; 2],
    /// Total signal yield and uncertainty `[value, error]`.
    pub total_signal: [Option<f64>; 2],
    /// Total background yield and uncertainty `[value, error]`.
    pub total_background: [Option<f64>; 2],
    /// Per-process yields and uncertainties `[value, error]`, sorted by process name.
    pub processes: BTreeMap<String, [Option<f64>; 2]>,
}

/// Post-fit summary for one `FitDiagnostics` branch (`fit_b` or `fit_s`).
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FitDiagEntry {
    /// Whether the fit converged.
    pub converged: bool,
    /// Minimum NLL.
    pub nll: f64,
    /// Estimated distance to the minimum (`None` if Hessian is singular or non-finite).
    pub edm: Option<f64>,
    /// Best-fit parameter estimates.
    pub parameters: Vec<ParameterEstimate>,
    /// Post-fit per-bin yields.
    pub bins: Vec<BinYieldSummary>,
    /// Diagnostic warnings emitted at the minimum.
    pub warnings: Vec<String>,
}

/// Serializable result of [`diagnostics`].
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DiagnosticsSummary {
    /// Primary POI name.
    pub poi: String,
    /// Pre-fit per-bin yields.
    pub prefit_bins: Vec<BinYieldSummary>,
    /// Background-only fit (`r = 0`).
    pub fit_b: FitDiagEntry,
    /// Signal-plus-background fit (`None` when `skip_sb` is true).
    pub fit_s: Option<FitDiagEntry>,
    /// 68% CL profile-likelihood POI uncertainties `[err_lo, err_hi]` when `do95` is enabled.
    pub r_err_68: Option<[f64; 2]>,
    /// 95% CL profile-likelihood POI uncertainties `[err_lo, err_hi]` when `do95` is enabled.
    pub r_err_95: Option<[f64; 2]>,
    /// Saturated Baker–Cousins $\chi^2$ over all unmasked bins (against `fit_b`), `None` if non-finite.
    pub saturated_chi2: Option<f64>,
    /// Number of unmasked bins included in `saturated_chi2`.
    pub n_unmasked_bins: usize,
    /// Number of masked bins excluded from `saturated_chi2`.
    pub n_masked_bins: usize,
    /// Deterministic run provenance metadata.
    pub provenance: RunProvenance,
}

/// Options for [`impacts`].
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct ImpactsConfig {
    /// Target POI name (`None` = model's primary POI).
    pub poi: Option<String>,
    /// Lower bound on the POI (default `0.0`).
    pub r_min: f64,
    /// Subset of nuisances to evaluate (empty = all floating nuisances).
    pub nuisances: Vec<String>,
    /// Optional signal strength for expected impacts on an Asimov dataset (`None` = observed data).
    pub expect_signal: Option<f64>,
}

impl Default for ImpactsConfig {
    fn default() -> Self {
        Self {
            poi: None,
            r_min: 0.0,
            nuisances: Vec::new(),
            expect_signal: None,
        }
    }
}

setters! { ImpactsConfig {
    /// Set target POI name.
    with_poi(poi: impl Into<String>) => Some(poi.into());
    /// Set lower bound on the POI.
    with_r_min(r_min: f64) => r_min;
    /// Restrict impact evaluation to a specific subset of nuisances.
    with_nuisances(nuisances: Vec<String>) => nuisances;
    /// Evaluate expected impacts on an Asimov dataset injected with `expect_signal`.
    with_expect_signal(expect_signal: f64) => Some(expect_signal);
}}

/// One nuisance parameter's pull and POI impact entry (`None` for any unbracketed / non-finite entry).
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ImpactItem {
    /// Nuisance parameter name.
    pub name: String,
    /// Post-fit 68% interval and best fit `[lo, best, hi]`.
    pub fit: [Option<f64>; 3],
    /// Pre-fit interval `[lo, centre, hi]`.
    pub prefit: [Option<f64>; 3],
    /// Whether this nuisance has a Gaussian constraint.
    pub constrained: bool,
    /// Nuisance groups this parameter belongs to.
    pub groups: Vec<String>,
    /// POI refitted at nuisance `lo`, nominal best fit `r_hat`, and nuisance `hi`.
    pub poi_shifts: [Option<f64>; 3],
    /// Maximum absolute shift of the POI: `max(|r(hi) - r_hat|, |r(lo) - r_hat|)`, `None` if non-finite.
    pub impact: Option<f64>,
}

/// Serializable result of [`impacts`].
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ImpactsSummary {
    /// Target POI name.
    pub poi: String,
    /// POI 68% interval and best fit `[lo, r_hat, hi]`.
    pub poi_fit: [Option<f64>; 3],
    /// Nuisance impacts sorted largest impact first.
    pub params: Vec<ImpactItem>,
    /// Deterministic run provenance metadata.
    pub provenance: RunProvenance,
}

/// Options for [`profile_scan`].
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct ScanConfig {
    /// POI name to scan (`None` = primary POI).
    pub poi: Option<String>,
    /// Number of scan points (default `25`).
    pub points: usize,
    /// Lower scan bound (`None` = inferred from best fit / model bounds).
    pub r_min: Option<f64>,
    /// Upper scan bound (`None` = inferred from best fit / model bounds).
    pub r_max: Option<f64>,
    /// Place grid points on exact `[r_min, r_max]` endpoints (default `true`).
    pub align_edges: bool,
    /// Hold nuisances fixed at global best fit instead of profiling (`--fast-scan`, default `false`).
    pub fast_scan: bool,
}

impl Default for ScanConfig {
    fn default() -> Self {
        Self {
            poi: None,
            points: 25,
            r_min: None,
            r_max: None,
            align_edges: true,
            fast_scan: false,
        }
    }
}

setters! { ScanConfig {
    /// Select the POI name to scan.
    with_poi(poi: impl Into<String>) => Some(poi.into());
    /// Set the number of grid points to evaluate.
    with_points(points: usize) => points;
    /// Set the lower scan bound.
    with_r_min(r_min: f64) => Some(r_min);
    /// Set the upper scan bound.
    with_r_max(r_max: f64) => Some(r_max);
    /// Toggle whether grid endpoints align exactly with `[r_min, r_max]`.
    with_align_edges(align_edges: bool) => align_edges;
    /// Toggle fast scan (holding nuisances fixed at the global best fit).
    with_fast_scan(fast_scan: bool) => fast_scan;
}}

/// One point along a 1D profiled $2\Delta\mathrm{NLL}$ scan.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ScanPointSummary {
    /// Scanned POI value.
    pub poi_val: f64,
    /// Absolute profiled NLL at this coordinate (`None` if unavailable or non-finite).
    pub nll: Option<f64>,
    /// Profiled $2\Delta\mathrm{NLL} \ge 0$ (`None` if the point failed or was non-finite).
    pub two_delta_nll: Option<f64>,
    /// Whether the conditional fit at this coordinate converged.
    pub converged: bool,
}

/// Serializable result of [`profile_scan`].
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ScanSummary {
    /// Scanned POI name.
    pub poi: String,
    /// Best-fit POI value.
    pub best_fit: f64,
    /// Minimum NLL.
    pub best_nll: f64,
    /// Evaluated scan points sorted ascending by `poi_val`.
    pub points: Vec<ScanPointSummary>,
    /// Diagnostic warnings collected during the scan.
    pub warnings: Vec<String>,
    /// Deterministic run provenance metadata.
    pub provenance: RunProvenance,
}

/// Options for [`envelope_scan`].
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct EnvelopeConfig {
    /// POI name to scan (`None` = primary POI).
    pub poi: Option<String>,
    /// Explicit POI coordinates to scan (`None` = uniform grid of `n_points` over `[min_val, max_val]`).
    pub points: Option<Vec<f64>>,
    /// Number of uniform grid points when `points` is `None` (default `21`).
    pub n_points: usize,
    /// Lower scan bound when `points` is `None`.
    pub min_val: Option<f64>,
    /// Upper scan bound when `points` is `None`.
    pub max_val: Option<f64>,
    /// Additional parameters held fixed during the scan.
    pub fixed: BTreeMap<String, f64>,
    /// Discrete optimization strategy (default [`ApiEnvelopeStrategy::Auto`]).
    pub strategy: ApiEnvelopeStrategy,
}

impl Default for EnvelopeConfig {
    fn default() -> Self {
        Self {
            poi: None,
            points: None,
            n_points: 21,
            min_val: None,
            max_val: None,
            fixed: BTreeMap::new(),
            strategy: ApiEnvelopeStrategy::Auto,
        }
    }
}

setters! { EnvelopeConfig {
    /// Select the POI name to scan.
    with_poi(poi: impl Into<String>) => Some(poi.into());
    /// Provide explicit POI coordinates to scan.
    with_points(points: Vec<f64>) => Some(points);
    /// Set the number of uniform grid points when `points` is `None`.
    with_n_points(n_points: usize) => n_points;
    /// Set the lower scan bound.
    with_min_val(min_val: f64) => Some(min_val);
    /// Set the upper scan bound.
    with_max_val(max_val: f64) => Some(max_val);
    /// Replace the fixed-parameter map.
    with_fixed_map(fixed: BTreeMap<String, f64>) => fixed;
    /// Select the discrete optimization strategy.
    with_strategy(strategy: ApiEnvelopeStrategy) => strategy;
}}

impl EnvelopeConfig {
    /// Hold parameter `name` fixed at `value`.
    pub fn with_fixed(mut self, name: impl Into<String>, value: f64) -> Self {
        self.fixed.insert(name.into(), value);
        self
    }
}

/// One evaluated point along a 1D discrete-profiling envelope scan.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EnvelopePointSummary {
    /// Scanned POI coordinate.
    pub poi_val: f64,
    /// Lower-envelope $2\Delta\mathrm{NLL}_{\mathrm{env}} \ge 0$ (`None` if non-finite / failed).
    pub delta_2nll: Option<f64>,
    /// Smooth Laplace-BMA $2\Delta\mathrm{NLL}_{\mathrm{BMA}} \ge 0$.
    pub bma_delta_2nll: Option<f64>,
    /// Winning discrete index combination.
    pub winning_combo: Vec<usize>,
    /// Human-readable label of the winning candidate combination.
    pub winning_label: String,
}

/// Serializable result of [`envelope_scan`].
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EnvelopeSummary {
    /// Scanned POI name.
    pub poi: String,
    /// Global best-fit POI value.
    pub best_poi: Option<f64>,
    /// Winning discrete index combination at the global minimum.
    pub best_combo: Vec<usize>,
    /// Candidate names for `best_combo`.
    pub best_labels: Vec<String>,
    /// Penalized NLL at the global minimum (`raw_nll + penalty`).
    pub penalized_nll: f64,
    /// Unpenalized NLL at the global minimum.
    pub raw_nll: f64,
    /// Discrete-profiling penalty at the global minimum.
    pub penalty: f64,
    /// 68% CL envelope interval `[lo, hi]`, if bracketed.
    pub interval_68: Option<[f64; 2]>,
    /// 95% CL envelope interval `[lo, hi]`, if bracketed.
    pub interval_95: Option<[f64; 2]>,
    /// Concrete strategy executed (`"exhaustive"`, `"coord_descent"`, or `"branch_and_bound"`).
    pub resolved_strategy: String,
    /// `true` iff every scan point used exact exhaustive enumeration (`EXT-10`).
    pub bma_is_exact: bool,
    /// Labels of all active discrete combinations.
    pub combo_labels: Vec<String>,
    /// Evaluated scan points.
    pub points: Vec<EnvelopePointSummary>,
    /// Diagnostic warnings collected during the scan.
    pub warnings: Vec<String>,
    /// Deterministic run provenance metadata.
    pub provenance: RunProvenance,
}

/// Options for [`goodness_of_fit`].
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct GofConfig {
    /// Test statistic algorithm (`Saturated`, `Ks`, or `Ad`; default `Saturated`).
    pub algorithm: ApiGofAlgorithm,
    /// Number of Monte Carlo toys for $p$-value calibration (default `100`).
    pub toys: usize,
    /// Deterministic RNG seed (default `1`).
    pub seed: u64,
    /// Toy generation mode for `Ks` / `Ad` (default `Frequentist`).
    pub toy_mode: ApiToyMode,
    /// Optional fixed primary POI value for `Ks` / `Ad`.
    pub fixed_r: Option<f64>,
    /// Mass label recorded in the summary (default `120.0`).
    pub mass: f64,
    /// Where the fits of the toys run (default [`Backend::Cpu`]).
    #[serde(skip_serializing_if = "Backend::is_cpu")]
    pub backend: Backend,
}

impl Default for GofConfig {
    fn default() -> Self {
        Self {
            algorithm: ApiGofAlgorithm::Saturated,
            toys: 100,
            seed: 1,
            toy_mode: ApiToyMode::Frequentist,
            fixed_r: None,
            mass: 120.0,
            backend: Backend::Cpu,
        }
    }
}

setters! { GofConfig {
    /// Select the GoF test statistic algorithm.
    with_algorithm(algorithm: ApiGofAlgorithm) => algorithm;
    /// Set the number of Monte Carlo toys.
    with_toys(toys: usize) => toys;
    /// Set the RNG seed.
    with_seed(seed: u64) => seed;
    /// Set the toy generation prescription.
    with_toy_mode(toy_mode: ApiToyMode) => toy_mode;
    /// Fix the primary POI for `KS` / `AD` GoF.
    with_fixed_r(fixed_r: f64) => Some(fixed_r);
    /// Set the mass label recorded in the summary.
    with_mass(mass: f64) => mass;
    /// Select where the fits of the toys run.
    with_backend(backend: Backend) => backend;
}}

/// Empirical quantiles of the Goodness-of-Fit toy distribution.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct GofQuantilesSummary {
    /// 2.5% quantile (`-2 sigma`).
    pub q025: f64,
    /// 16% quantile (`-1 sigma`).
    pub q16: f64,
    /// 50% quantile (median).
    pub q50: f64,
    /// 84% quantile (`+1 sigma`).
    pub q84: f64,
    /// 97.5% quantile (`+2 sigma`).
    pub q975: f64,
}

/// Serializable result of [`goodness_of_fit`].
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GofSummaryApi {
    /// Algorithm name (`"saturated"`, `"KS"`, or `"AD"`).
    pub algorithm: String,
    /// Mass hypothesis label.
    pub mass: f64,
    /// Observed Goodness-of-Fit test statistic.
    pub observed: f64,
    /// Number of valid toys retained.
    pub n_toys: usize,
    /// Number of failed/non-finite toys dropped.
    pub n_dropped: usize,
    /// Empirical toy-calibrated $p$-value (`None` when `n_toys == 0`).
    pub p_value: Option<f64>,
    /// Binomial standard error on `p_value`.
    pub p_value_err: Option<f64>,
    /// Empirical toy distribution quantiles.
    pub quantiles: Option<GofQuantilesSummary>,
    /// Retained toy test-statistic values.
    pub toys: Vec<f64>,
    /// What the backend did with the toys (`None` with [`Backend::Cpu`]).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ensemble: Option<EnsembleStats>,
    /// Deterministic run provenance metadata.
    pub provenance: RunProvenance,
}

/// Options for [`hybrid_limits`].
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct HybridConfig {
    /// Test statistic (default [`ApiTestStat::Lhc`]).
    pub test_stat: ApiTestStat,
    /// Toy generation prescription (default [`ApiToyMode::Frequentist`]).
    pub toy_mode: ApiToyMode,
    /// Exclusion criterion (default [`ApiLimitRule::Cls`]).
    pub rule: ApiLimitRule,
    /// Confidence level in `(0, 1)` (default `0.95`).
    pub cl: f64,
    /// Number of S+B toys thrown per hypothesis-test point (default `200`).
    pub toys_per_point: usize,
    /// Master deterministic RNG seed (default `123456`).
    pub seed: u64,
    /// Absolute accuracy target on `r` (`0.0` disables; default `0.0`).
    pub r_abs_acc: f64,
    /// Relative accuracy target on `r` (default `0.05`).
    pub r_rel_acc: f64,
    /// Target statistical error on CLs/Pmu near the crossing (default `0.005`).
    pub cls_acc: f64,
    /// Optional background-only expected limit quantiles (e.g. `[0.025, 0.16, 0.5, 0.84, 0.975]`).
    pub expected_quantiles: Vec<f64>,
    /// Lower bound of POI search domain (default `0.0`).
    pub r_min: f64,
    /// Upper bound of POI search domain (default `20.0`).
    pub r_max: f64,
    /// Maximum adaptive root-finding iterations (default `30`).
    pub max_iters: usize,
    /// Where the fits of the toys run (default [`Backend::Cpu`]).
    #[serde(skip_serializing_if = "Backend::is_cpu")]
    pub backend: Backend,
}

impl Default for HybridConfig {
    fn default() -> Self {
        Self {
            test_stat: ApiTestStat::Lhc,
            toy_mode: ApiToyMode::Frequentist,
            rule: ApiLimitRule::Cls,
            cl: 0.95,
            toys_per_point: 200,
            seed: 123_456,
            r_abs_acc: 0.0,
            r_rel_acc: 0.05,
            cls_acc: 0.005,
            expected_quantiles: Vec::new(),
            r_min: 0.0,
            r_max: 20.0,
            max_iters: 30,
            backend: Backend::Cpu,
        }
    }
}

setters! { HybridConfig {
    /// Select the test statistic.
    with_test_stat(test_stat: ApiTestStat) => test_stat;
    /// Select the toy generation mode.
    with_toy_mode(toy_mode: ApiToyMode) => toy_mode;
    /// Select the exclusion criterion (`Cls` or `Pmu`).
    with_rule(rule: ApiLimitRule) => rule;
    /// Set the confidence level in `(0, 1)`.
    with_cl(cl: f64) => cl;
    /// Set the number of S+B toys thrown per hypothesis-test point.
    with_toys_per_point(toys_per_point: usize) => toys_per_point;
    /// Set the master RNG seed.
    with_seed(seed: u64) => seed;
    /// Set the absolute accuracy target on `r`.
    with_r_abs_acc(r_abs_acc: f64) => r_abs_acc;
    /// Set the relative accuracy target on `r`.
    with_r_rel_acc(r_rel_acc: f64) => r_rel_acc;
    /// Set the target statistical error on CLs/Pmu near the crossing.
    with_cls_acc(cls_acc: f64) => cls_acc;
    /// Set background-only expected limit quantiles to compute.
    with_expected_quantiles(expected_quantiles: Vec<f64>) => expected_quantiles;
    /// Set the lower bound of the POI search domain.
    with_r_min(r_min: f64) => r_min;
    /// Set the upper bound of the POI search domain.
    with_r_max(r_max: f64) => r_max;
    /// Set the maximum adaptive root-finding iterations.
    with_max_iters(max_iters: usize) => max_iters;
    /// Select where the fits of the toys run.
    with_backend(backend: Backend) => backend;
}}

/// One expected-limit quantile entry from [`hybrid_limits`].
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HybridExpectedBand {
    /// Background-only quantile in `[0, 1]` (e.g. `0.5` for median).
    pub quantile: f64,
    /// Expected upper limit on the POI (`None` if unbracketed or non-finite).
    pub limit: Option<f64>,
    /// Estimated uncertainty on `limit` (`None` if non-finite).
    pub error: Option<f64>,
}

/// Summary of one evaluated point in the `HybridNew` grid.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HybridPointSummary {
    /// Tested signal strength `r`.
    pub r: f64,
    /// Observed test statistic $q_{\mathrm{obs}}$ (`None` if non-finite).
    pub q_obs: Option<f64>,
    /// Modified frequentist $\mathrm{CL}_s$ (`None` when $\mathrm{CL}_b = 0$ or non-finite).
    pub cls: Option<f64>,
    /// Propagated uncertainty on $\mathrm{CL}_s$ (`None` when undefined or non-finite).
    pub cls_err: Option<f64>,
    /// Signal-plus-background p-value $\mathrm{CL}_{s+b}$ (`None` if non-finite).
    pub clsb: Option<f64>,
    /// Background-only tail probability $\mathrm{CL}_b$ (`None` if non-finite).
    pub clb: Option<f64>,
    /// Number of S+B toys evaluated at this point.
    pub n_sb_toys: usize,
    /// Number of B-only toys evaluated at this point.
    pub n_b_toys: usize,
}

/// Serializable result of [`hybrid_limits`].
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HybridSummary {
    /// Primary POI name.
    pub poi: String,
    /// Confidence level.
    pub cl: f64,
    /// Test statistic name.
    pub test_stat: String,
    /// Toy generation mode name.
    pub toy_mode: String,
    /// Exclusion criterion (`cls` or `pmu`).
    pub rule: ApiLimitRule,
    /// Observed upper limit on the POI (`None` if unbracketed or non-finite).
    pub observed: Option<f64>,
    /// Estimated uncertainty on `observed` (`None` if non-finite).
    pub observed_err: Option<f64>,
    /// Requested expected-limit quantile bands.
    pub expected: Vec<HybridExpectedBand>,
    /// Adaptive root-finding iterations performed.
    pub iterations: usize,
    /// Whether Combine AND-convergence criteria were satisfied.
    pub converged: bool,
    /// Total S+B + B-only toys evaluated across the grid.
    pub total_toys: usize,
    /// Summary of every evaluated grid point, sorted ascending by `r`.
    pub grid_points: Vec<HybridPointSummary>,
    /// What the backend did with the toys (`None` with [`Backend::Cpu`]).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ensemble: Option<EnsembleStats>,
    /// Deterministic run provenance metadata.
    pub provenance: RunProvenance,
}

// ============================================================================
// The 12 Public Facade Functions
// ============================================================================

/// Load a CMS Combine binned datacard from `path`, expanding ROOT shapes with `$MASS = mass`
/// when needed, hashing all opened shape files (`CLI-15`), and recording its SHA-256 provenance
/// digest.
pub fn load_binned(path: impl AsRef<Path>, mass: &str) -> Result<BinnedModel, CombineError> {
    BinnedModel::from_file(path, mass)
}

/// Load and compile a parametric / `RooMultiPdf` workspace (`.root`, `.toml`, `.json`, or
/// HS3 `.hs3`) and record its SHA-256 provenance digest.
pub fn load_workspace(
    path: impl AsRef<Path>,
    opts: &WorkspaceLoadOptions,
) -> Result<WorkspaceModel, CombineError> {
    WorkspaceModel::from_file(path, opts)
}

/// 3. Run a maximum-likelihood fit on a [`BinnedModel`] or [`WorkspaceModel`].
pub fn fit<'a>(
    model: impl Into<ModelRef<'a>>,
    opts: &FitOptions,
) -> Result<FitSummary, CombineError> {
    let (res, provenance) = match model.into() {
        ModelRef::Binned(bm) => {
            let m = bm.with_poi_bounds(opts.r_min, opts.r_max)?;
            let fixed = checked_fixed(&opts.fixed, |name| m.index(name).is_some())?;
            let provenance = bm.provenance("fit");
            if opts.starts > 0 {
                let minima = find_minima(&m, &fixed, opts.starts, opts.seed, 1.0, &crate::quiet)?;
                let deepest = minima.into_iter().next();
                let none = || CombineError::Numerical("find_minima returned no minimum".into());
                let provenance = provenance
                    .with_seed(opts.seed)
                    .with_extra("starts", opts.starts.to_string());
                (deepest.ok_or_else(none)?.result, provenance)
            } else {
                (kernel_fit(&m, &fixed, None, &crate::quiet)?, provenance)
            }
        }
        ModelRef::Workspace(ws) => {
            let compiled = ws.with_poi_bounds(opts.r_min, opts.r_max)?;
            let fixed = checked_fixed(&opts.fixed, |name| compiled.model.index(name).is_some())?;
            let res = if compiled.has_multipdf() {
                let dm = DiscreteModel::from_compiled_typed(&compiled)?;
                fit_discrete(&dm, &fixed, EnvelopeStrategy::Auto, &crate::quiet)
                    .map(|res| res.best_fit)
            } else {
                fit_parametric(&compiled.model, &fixed, None, &crate::quiet)
            };
            (res.map_err(CombineError::classify)?, ws.provenance("fit"))
        }
    };
    Ok(FitSummary {
        converged: res.converged,
        nll: require_finite("fit NLL", res.nll)?,
        edm: finite_opt(res.edm),
        seconds: require_finite("fit seconds", res.seconds)?,
        parameters: extract_parameters(&res)?,
        covariance: extract_covariance(&res, opts.include_covariance),
        message: res.message,
        warnings: res.warnings,
        provenance,
        hessian_method: res.hessian_method,
        kink_sites: res.kink_sites,
    })
}

/// 4. Compute asymptotic CLs or Pmu upper limits on a [`BinnedModel`] or [`WorkspaceModel`].
pub fn asymptotic_limits<'a>(
    model: impl Into<ModelRef<'a>>,
    opts: &LimitsConfig,
) -> Result<LimitsSummary, CombineError> {
    if !opts.cl.is_finite() || opts.cl <= 0.0 || opts.cl >= 1.0 {
        return Err(CombineError::Schema(format!(
            "asymptotic_limits: cl must be in (0, 1), got {}",
            opts.cl
        )));
    }
    if !opts.signal_for_expected.is_finite() {
        return Err(CombineError::Schema(
            "asymptotic_limits: signal_for_expected must be finite".into(),
        ));
    }

    let engine_opts = LimitsOptions {
        cl: opts.cl,
        blind: opts.blind,
        qtilde: opts.qtilde,
        rule: opts.rule.to_stats_rule(),
        signal_for_expected: opts.signal_for_expected,
        expected_only: opts.expected_only,
        observed_only: opts.observed_only,
        ..LimitsOptions::default()
    };

    let (poi, likelihood, provenance) = model.into().likelihood("asymptotic_limits", opts.r_min)?;
    let lim = match &likelihood {
        Likelihood::Binned(m) => asymptotic_limits_generic_typed(m, &engine_opts, &crate::quiet),
        Likelihood::Parametric(m) => {
            asymptotic_limits_generic_typed(m, &engine_opts, &crate::quiet)
        }
        Likelihood::Discrete(m) => asymptotic_limits_generic_typed(m, &engine_opts, &crate::quiet),
    }?;

    Ok(LimitsSummary {
        poi,
        cl: opts.cl,
        qtilde: opts.qtilde,
        rule: opts.rule,
        blind: opts.blind,
        observed: lim.observed.and_then(finite_opt),
        expected: ExpectedLimits::from_array(lim.expected),
        provenance,
    })
}

/// 5. Compute profile-likelihood discovery significance on a [`BinnedModel`] or [`WorkspaceModel`].
pub fn significance<'a>(
    model: impl Into<ModelRef<'a>>,
    opts: &SignificanceConfig,
) -> Result<SignificanceSummary, CombineError> {
    if !opts.expect_signal.is_finite() || !opts.null_signal.is_finite() {
        return Err(CombineError::Schema(
            "significance: expect_signal and null_signal must be finite".into(),
        ));
    }

    let engine_opts = SignificanceOptions {
        expected: opts.expected,
        expect_signal: opts.expect_signal,
        uncapped: opts.uncapped,
        signal_for_significance: opts.null_signal,
        ..SignificanceOptions::default()
    };

    let (poi, likelihood, provenance) = model.into().likelihood("significance", opts.r_min)?;
    let sig = match &likelihood {
        Likelihood::Binned(m) => significance_generic_typed(m, &engine_opts, &crate::quiet),
        Likelihood::Parametric(m) => significance_generic_typed(m, &engine_opts, &crate::quiet),
        Likelihood::Discrete(m) => significance_generic_typed(m, &engine_opts, &crate::quiet),
    }?;

    Ok(SignificanceSummary {
        poi,
        significance: require_finite("significance", sig.significance)?,
        q0: require_finite("significance q0", sig.q0)?,
        best_r: require_finite("significance best_r", sig.best_r)?,
        pvalue: require_finite("significance pvalue", sig.pvalue)?,
        uncapped: sig.uncapped,
        expected: opts.expected,
        null_signal: sig.null_signal,
        provenance,
    })
}

fn convert_bin_yields(diag: &Diagnostics, bins: &[BinYields]) -> Vec<BinYieldSummary> {
    diag.bins
        .iter()
        .enumerate()
        .map(|(i, name)| {
            let masked = diag.masked_bins.get(i).copied().unwrap_or(false);
            let y = &bins[i];
            let processes = y.processes.iter();
            let processes = processes.map(|(p, yields)| (p.clone(), finite_pair(*yields)));
            BinYieldSummary {
                bin: name.clone(),
                masked,
                data: if masked {
                    None
                } else {
                    diag.data.get(i).copied().and_then(finite_opt)
                },
                total: finite_pair(y.total),
                total_signal: finite_pair(y.total_signal),
                total_background: finite_pair(y.total_background),
                processes: processes.collect(),
            }
        })
        .collect()
}

/// 6. Run `FitDiagnostics` (pre-fit, background-only, optional S+B, yields, and saturated $\chi^2$).
pub fn diagnostics(
    model: &BinnedModel,
    opts: &DiagnosticsConfig,
) -> Result<DiagnosticsSummary, CombineError> {
    let m = model.with_poi_bounds(opts.r_min, None)?;
    let engine_opts = FitDiagnosticsOptions {
        toys: opts.toys,
        seed: opts.seed,
        skip_sb: opts.skip_sb,
        robust_hesse: opts.robust_hesse,
        do95: opts.do95,
        init_from_bonly: opts.init_from_bonly,
        ..FitDiagnosticsOptions::default()
    };
    let diag =
        fit_diagnostics_options(&m, &engine_opts, &crate::quiet).map_err(CombineError::classify)?;

    let masked = diag.masked_bins.iter().zip(&diag.bins);
    let masked: HashSet<&String> = masked
        .filter(|(masked, _)| **masked)
        .map(|(_, b)| b)
        .collect();
    let saturated_chi2 = zscore::zscores(&diag, "fit_b").ok().and_then(|z| {
        let unmasked = z.rows.iter().filter(|r| !masked.contains(&r.bin));
        finite_opt(unmasked.map(|r| r.sat_chi2).sum())
    });

    let entry = |label: &str, fit: &FitEntry| -> Result<FitDiagEntry, CombineError> {
        Ok(FitDiagEntry {
            converged: fit.result.converged,
            nll: require_finite(&format!("diagnostics {label} NLL"), fit.result.nll)?,
            edm: finite_opt(fit.result.edm),
            parameters: extract_parameters(&fit.result)?,
            bins: convert_bin_yields(&diag, &fit.yields.bins),
            warnings: fit.result.warnings.clone(),
        })
    };
    let fit_b = entry("fit_b", &diag.fit_b)?;
    let fit_s = diag.fit_s.as_ref().map(|fit| entry("fit_s", fit));

    let mut prov = model.provenance("diagnostics");
    if opts.toys > 0 {
        prov = prov
            .with_seed(opts.seed)
            .with_extra("toys", opts.toys.to_string());
    }

    Ok(DiagnosticsSummary {
        poi: m.poi,
        prefit_bins: convert_bin_yields(&diag, &diag.prefit.bins),
        fit_b,
        fit_s: fit_s.transpose()?,
        r_err_68: diag
            .r_err_68_lo
            .zip(diag.r_err_68_hi)
            .and_then(finite_interval),
        r_err_95: diag
            .r_err_95_lo
            .zip(diag.r_err_95_hi)
            .and_then(finite_interval),
        saturated_chi2,
        n_unmasked_bins: diag.bins.len().saturating_sub(masked.len()),
        n_masked_bins: masked.len(),
        provenance: prov,
    })
}

/// 7. Compute profile-likelihood nuisance impacts on the target POI.
pub fn impacts(model: &BinnedModel, opts: &ImpactsConfig) -> Result<ImpactsSummary, CombineError> {
    if !opts.r_min.is_finite() {
        return Err(CombineError::Schema("impacts: r_min must be finite".into()));
    }
    if opts.expect_signal.is_some_and(|signal| !signal.is_finite()) {
        return Err(CombineError::Schema(
            "impacts: expect_signal must be finite".into(),
        ));
    }

    let mut m = model.model.clone();
    if let Some(poi_name) = &opts.poi {
        let idx = m.index(poi_name);
        let idx = idx.ok_or_else(|| CombineError::unknown_name("poi", poi_name))?;
        m.poi = poi_name.clone();
        m.pois.retain(|&p| p != idx);
        m.pois.insert(0, idx);
    }
    for nuis in &opts.nuisances {
        if m.index(nuis).is_none() {
            return Err(CombineError::unknown_name("nuisance", nuis));
        }
    }

    let imp = rust_impacts(
        &m,
        opts.r_min,
        &opts.nuisances,
        opts.expect_signal,
        &crate::quiet,
    )
    .map_err(CombineError::classify)?;

    let params = imp
        .params
        .into_iter()
        .map(|p| ImpactItem {
            name: p.name,
            fit: finite_triple(p.fit),
            prefit: finite_triple(p.prefit),
            constrained: p.constrained,
            groups: p.groups,
            poi_shifts: finite_triple(p.r),
            impact: finite_opt(p.impact),
        })
        .collect();

    Ok(ImpactsSummary {
        poi: imp.poi,
        poi_fit: finite_triple(imp.poi_fit),
        params,
        provenance: model.provenance("impacts"),
    })
}

fn uniform_scan_grid(lo: f64, hi: f64, points: usize, align_edges: bool) -> Vec<f64> {
    if align_edges {
        (0..points)
            .map(|i| lo + (hi - lo) * (i as f64) / ((points - 1) as f64))
            .collect()
    } else {
        (0..points)
            .map(|i| lo + (hi - lo) * (i as f64 + 0.5) / (points as f64))
            .collect()
    }
}

/// 8. Compute a 1D profiled $2\Delta\mathrm{NLL}$ scan on a [`BinnedModel`] or [`WorkspaceModel`].
pub fn profile_scan<'a>(
    model: impl Into<ModelRef<'a>>,
    opts: &ScanConfig,
) -> Result<ScanSummary, CombineError> {
    if opts.points < 2 {
        return Err(CombineError::Schema(format!(
            "profile_scan: points must be >= 2, got {}",
            opts.points
        )));
    }
    if let (Some(lo), Some(hi)) = (opts.r_min, opts.r_max) {
        if !lo.is_finite() || !hi.is_finite() || lo >= hi {
            return Err(CombineError::Schema(format!(
                "profile_scan: invalid scan range [{lo}, {hi}]"
            )));
        }
    }

    match model.into() {
        ModelRef::Binned(bm) => scan_binned(bm, opts),
        ModelRef::Workspace(_) if opts.fast_scan => Err(CombineError::Unsupported(
            "profile_scan: fast_scan is not supported for workspace models".into(),
        )),
        // `CLI-07`: a RooMultiPdf workspace is profiled over its discrete indices rather than silently scanned with
        // them frozen
        ModelRef::Workspace(ws) if ws.has_multipdf() => scan_envelope(ws, opts),
        ModelRef::Workspace(ws) => scan_parametric(ws, opts),
    }
}

/// The range of a scan with the ends `lo` and `hi`.
fn scan_range(lo: f64, hi: f64) -> Result<(f64, f64), CombineError> {
    if !lo.is_finite() || !hi.is_finite() || lo >= hi {
        return Err(CombineError::Schema(format!(
            "profile_scan: scan bounds [{lo}, {hi}] must be finite with r_min < r_max"
        )));
    }
    Ok((lo, hi))
}

/// The range to scan a workspace's POI in: the ends asked for, or those of its `bounds`, or 3 from the best fit.
fn workspace_scan_range(
    opts: &ScanConfig,
    bounds: (f64, f64),
    best: f64,
) -> Result<(f64, f64), CombineError> {
    let lo = Some(bounds.0).filter(|lo| lo.is_finite());
    let hi = Some(bounds.1).filter(|hi| hi.is_finite());
    scan_range(
        opts.r_min.or(lo).unwrap_or(best - 3.0),
        opts.r_max.or(hi).unwrap_or(best + 3.0),
    )
}

/// Whether an end of the range to scan has to come from a fit: it is neither asked for nor an end of `bounds`.
fn scan_range_needs_fit(opts: &ScanConfig, bounds: (f64, f64)) -> bool {
    opts.r_min.is_none() && !bounds.0.is_finite() || opts.r_max.is_none() && !bounds.1.is_finite()
}

fn scan_binned(bm: &BinnedModel, opts: &ScanConfig) -> Result<ScanSummary, CombineError> {
    let mut m = bm.model.clone();
    let poi_idx = match &opts.poi {
        Some(name) => {
            let index = m.index(name);
            index.ok_or_else(|| CombineError::unknown_name("poi", name))?
        }
        None => m.primary_poi(),
    };
    let poi = m.names[poi_idx].clone();

    // Establish finite scan bounds matching `hep-combine scan`.
    let (mut lo, mut hi) = m.bounds[poi_idx];
    if scan_range_needs_fit(opts, (lo, hi)) {
        let best = kernel_fit(&m, &[], None, &crate::quiet)?;
        let best_val = require_finite("profile_scan best_fit", best.point[poi_idx])?;
        let err = best
            .error_of(&poi)
            .filter(|e| e.is_finite() && *e > 0.0)
            .unwrap_or(1.0);
        lo = if lo.is_finite() {
            lo.max(best_val - 3.0 * err)
        } else {
            best_val - 3.0 * err
        };
        hi = if hi.is_finite() {
            hi.min(best_val + 3.0 * err)
        } else {
            (best_val + 3.0 * err).max(lo + 1.0)
        };
    }
    let (lo, hi) = scan_range(opts.r_min.unwrap_or(lo), opts.r_max.unwrap_or(hi))?;
    m.bounds[poi_idx] = (lo, hi);
    m.initial[poi_idx] = m.initial[poi_idx].clamp(lo, hi);

    let grid = MultiDimOptions {
        algo: MultiDimAlgo::Grid,
        parameters: vec![poi.clone()],
        points: opts.points,
        align_edges: opts.align_edges,
        fast_scan: opts.fast_scan,
        ..MultiDimOptions::default()
    };
    let res = multi_dim_fit_typed(&m, &grid, &crate::quiet)?;
    // (the first point is the best fit)
    let scanned = res.points.iter().skip(1).filter_map(|p| {
        Some(ScanPointSummary {
            poi_val: p.poi_values.first().copied()?,
            nll: finite_opt(p.nll),
            two_delta_nll: finite_opt(2.0 * p.delta_nll),
            converged: p.converged,
        })
    });
    let mut points: Vec<ScanPointSummary> = scanned.collect();
    points.sort_by(|a, b| a.poi_val.total_cmp(&b.poi_val));

    let best_fit = res.best_poi_values.first().copied().ok_or_else(|| {
        CombineError::Numerical("profile_scan: missing best-fit POI value".into())
    })?;
    Ok(ScanSummary {
        poi,
        best_fit: require_finite("profile_scan best_fit", best_fit)?,
        best_nll: require_finite("profile_scan best_nll", res.best_nll)?,
        points,
        warnings: res.warnings,
        provenance: bm.provenance("profile_scan"),
    })
}

/// A point of a workspace scan, `two_delta_nll` above the best fit.
fn workspace_scan_point(
    best_nll: f64,
    poi_val: f64,
    two_delta_nll: Option<f64>,
    converged: bool,
) -> ScanPointSummary {
    ScanPointSummary {
        poi_val,
        nll: two_delta_nll.and_then(|d| finite_opt(best_nll + 0.5 * d)),
        two_delta_nll,
        converged,
    }
}

fn scan_envelope(ws: &WorkspaceModel, opts: &ScanConfig) -> Result<ScanSummary, CombineError> {
    let strategy = EnvelopeStrategy::Auto;
    let dm = DiscreteModel::from_compiled_typed(&ws.compiled)?;
    let poi_idx = parametric_poi(&dm.base, opts.poi.as_ref())?;
    let poi = dm.base.names[poi_idx].clone();
    let bounds = dm.base.bounds[poi_idx];
    let mut centre = 0.0;
    if scan_range_needs_fit(opts, bounds) {
        let best = fit_discrete(&dm, &[], strategy, &crate::quiet);
        let best = best.map_err(CombineError::classify)?.best_fit;
        centre = require_finite("profile_scan best_fit", best.point[poi_idx])?;
    }
    let (lo, hi) = workspace_scan_range(opts, bounds, centre)?;
    let grid = uniform_scan_grid(lo, hi, opts.points, opts.align_edges);
    let env = profile_envelope_1d(&dm, &poi, &grid, &[], strategy, &crate::quiet)
        .map_err(CombineError::classify)?;
    let best_nll = require_finite("profile_scan best_nll", env.best_fit.penalized_nll)?;
    let best_fit = env.best_fit.best_fit.point[poi_idx];
    let best_fit = require_finite("profile_scan best_fit", best_fit)?;
    let scanned = env.points.iter().map(|p| {
        let two_delta_nll = finite_opt(p.delta_2nll);
        workspace_scan_point(best_nll, p.poi_val, two_delta_nll, two_delta_nll.is_some())
    });
    let mut points: Vec<ScanPointSummary> = scanned.collect();
    points.sort_by(|a, b| a.poi_val.total_cmp(&b.poi_val));
    Ok(ScanSummary {
        poi,
        best_fit,
        best_nll,
        points,
        warnings: env.warnings,
        provenance: ws
            .provenance("profile_scan")
            .with_extra("discrete_profiling", "envelope"),
    })
}

fn scan_parametric(ws: &WorkspaceModel, opts: &ScanConfig) -> Result<ScanSummary, CombineError> {
    let pm = &ws.compiled.model;
    let poi_idx = parametric_poi(pm, opts.poi.as_ref())?;
    let poi = pm.names[poi_idx].clone();
    let best = fit_parametric(pm, &[], None, &crate::quiet).map_err(CombineError::classify)?;
    let best_fit = require_finite("profile_scan best_fit", best.point[poi_idx])?;
    let best_nll = require_finite("profile_scan best_nll", best.nll)?;
    let (lo, hi) = workspace_scan_range(opts, pm.bounds[poi_idx], best_fit)?;
    let grid = uniform_scan_grid(lo, hi, opts.points, opts.align_edges);
    let scanned = profile_nll_1d_parametric(pm, &poi, &grid, &[], &crate::quiet)
        .map_err(CombineError::classify)?;
    let points = scanned.into_iter().map(|(x, two_delta_nll, converged)| {
        workspace_scan_point(best_nll, x, finite_opt(two_delta_nll), converged)
    });
    Ok(ScanSummary {
        poi,
        best_fit,
        best_nll,
        points: points.collect(),
        warnings: best.warnings,
        provenance: ws.provenance("profile_scan"),
    })
}

/// 9. Compute a 1D `RooMultiPdf` discrete-profiling envelope scan on a [`WorkspaceModel`].
pub fn envelope_scan(
    ws: &WorkspaceModel,
    opts: &EnvelopeConfig,
) -> Result<EnvelopeSummary, CombineError> {
    if !ws.has_multipdf() {
        return Err(CombineError::Unsupported(
            "workspace has no RooMultiPdf discrete slots for envelope_scan".into(),
        ));
    }
    let dm = DiscreteModel::from_compiled_typed(&ws.compiled)?;
    let poi_idx = parametric_poi(&dm.base, opts.poi.as_ref())?;
    let poi_name = dm.base.names[poi_idx].clone();
    let fixed = checked_fixed(&opts.fixed, |name| dm.base.index(name).is_some())?;

    let scan_pts = match &opts.points {
        Some(pts) if !pts.is_empty() => {
            if pts.iter().any(|v| !v.is_finite()) {
                return Err(CombineError::Schema(
                    "envelope_scan: scan points must all be finite".into(),
                ));
            }
            pts.clone()
        }
        _ => {
            let (lo, hi) = dm.base.bounds.get(poi_idx).copied().unwrap_or((0.0, 5.0));
            let lo = opts.min_val.or(finite_opt(lo)).unwrap_or(-2.0);
            let hi = opts.max_val.or(finite_opt(hi)).unwrap_or(5.0);
            if !lo.is_finite() || !hi.is_finite() || lo >= hi {
                return Err(CombineError::Schema(format!(
                    "envelope_scan: invalid scan range [{lo}, {hi}]"
                )));
            }
            uniform_scan_grid(lo, hi, opts.n_points.max(2), true)
        }
    };

    let env = profile_envelope_1d(
        &dm,
        &poi_name,
        &scan_pts,
        &fixed,
        opts.strategy.to_engine(),
        &crate::quiet,
    )
    .map_err(CombineError::classify)?;

    let best_poi = env
        .best_fit
        .best_fit
        .names
        .iter()
        .position(|n| n == &env.poi)
        .and_then(|i| env.best_fit.best_fit.values.get(i).copied())
        .and_then(finite_opt);

    let points = env
        .points
        .into_iter()
        .map(|p| EnvelopePointSummary {
            poi_val: p.poi_val,
            delta_2nll: finite_opt(p.delta_2nll),
            bma_delta_2nll: finite_opt(p.bma_delta_2nll),
            winning_combo: p.winning_combo,
            winning_label: p.winning_label,
        })
        .collect();

    let resolved = strategy_name(env.resolved_strategy);
    let prov = ws
        .provenance("envelope_scan")
        .with_extra("strategy", &resolved);

    Ok(EnvelopeSummary {
        poi: env.poi,
        best_poi,
        best_combo: env.best_fit.best_combo,
        best_labels: env.best_fit.best_labels,
        penalized_nll: require_finite("envelope_scan penalized_nll", env.best_fit.penalized_nll)?,
        raw_nll: require_finite("envelope_scan raw_nll", env.best_fit.raw_nll)?,
        penalty: require_finite("envelope_scan penalty", env.best_fit.penalty)?,
        interval_68: env.interval_68.and_then(finite_interval),
        interval_95: env.interval_95.and_then(finite_interval),
        resolved_strategy: resolved,
        bma_is_exact: env.bma_is_exact,
        combo_labels: env.combo_labels,
        points,
        warnings: env.warnings,
        provenance: prov,
    })
}

/// What a summary says about the backend: nothing for the CPU, whose output is the same as ever.
fn ensemble_stats(backend: Backend, monitor: &EnsembleMonitor) -> Option<EnsembleStats> {
    (!backend.is_cpu()).then(|| monitor.stats())
}

/// 10. Compute toy-calibrated Goodness-of-Fit (`saturated`, `KS`, or `AD`) on a [`BinnedModel`].
pub fn goodness_of_fit(
    model: &BinnedModel,
    opts: &GofConfig,
) -> Result<GofSummaryApi, CombineError> {
    if !opts.mass.is_finite() {
        return Err(CombineError::Schema(
            "goodness_of_fit: mass must be finite".into(),
        ));
    }

    let monitor = EnsembleMonitor::default();
    let extra = |algorithm: GofAlgorithm| {
        let options = GofExtraOptions {
            n_toys: opts.toys,
            seed: opts.seed,
            toy_mode: opts.toy_mode.to_engine(),
            fixed_r: opts.fixed_r,
            fit_toys: true,
            mass: opts.mass,
            backend: opts.backend,
            monitor: monitor.clone(),
        };
        run_gof_extra(&model.model, algorithm, &options, &crate::quiet).map(|r| r.to_gof_summary())
    };
    let summary = match opts.algorithm {
        ApiGofAlgorithm::Saturated => crate::combine_cli::saturated_gof_with_backend(
            &model.model,
            opts.toys,
            opts.seed,
            opts.mass,
            opts.backend,
            &monitor,
        ),
        ApiGofAlgorithm::Ks => extra(GofAlgorithm::KolmogorovSmirnov),
        ApiGofAlgorithm::Ad => extra(GofAlgorithm::AndersonDarling),
    }
    .map_err(CombineError::classify)?;

    let quantiles = summary.quantiles.and_then(|q| {
        Some(GofQuantilesSummary {
            q025: finite_opt(q.q025)?,
            q16: finite_opt(q.q16)?,
            q50: finite_opt(q.q50)?,
            q84: finite_opt(q.q84)?,
            q975: finite_opt(q.q975)?,
        })
    });

    let prov = model
        .provenance("goodness_of_fit")
        .with_seed(opts.seed)
        .with_extra("algorithm", &summary.algo);

    Ok(GofSummaryApi {
        algorithm: summary.algo,
        mass: summary.mass,
        observed: require_finite("goodness_of_fit observed", summary.obs)?,
        n_toys: summary.toys.len(),
        n_dropped: summary.n_dropped,
        p_value: summary.p_value.and_then(finite_opt),
        p_value_err: summary.p_value_err.and_then(finite_opt),
        quantiles,
        toys: summary.toys,
        ensemble: ensemble_stats(opts.backend, &monitor),
        provenance: prov,
    })
}

/// 11. Compute toy-based `HybridNew` upper limits (and optional expected bands) on a [`BinnedModel`].
pub fn hybrid_limits(
    model: &BinnedModel,
    opts: &HybridConfig,
) -> Result<HybridSummary, CombineError> {
    if !opts.cl.is_finite() || opts.cl <= 0.0 || opts.cl >= 1.0 {
        return Err(CombineError::Schema(format!(
            "hybrid_limits: cl must be in (0, 1), got {}",
            opts.cl
        )));
    }
    if opts.toys_per_point == 0 {
        return Err(CombineError::Schema(
            "hybrid_limits: toys_per_point must be >= 1".into(),
        ));
    }

    let monitor = EnsembleMonitor::default();
    let engine_opts = HybridNewOptions {
        test_stat: opts.test_stat.to_engine(),
        toy_mode: opts.toy_mode.to_engine(),
        rule: opts.rule.to_hybrid_rule(),
        cl: opts.cl,
        toys_per_point: opts.toys_per_point,
        seed: opts.seed,
        r_abs_acc: opts.r_abs_acc,
        r_rel_acc: opts.r_rel_acc,
        cls_acc: opts.cls_acc,
        expected_quantiles: opts.expected_quantiles.clone(),
        r_min: opts.r_min,
        r_max: opts.r_max,
        max_iters: opts.max_iters,
        backend: opts.backend,
        monitor: monitor.clone(),
        ..HybridNewOptions::default()
    };

    let res = hybrid_new_limit_typed(&model.model, &engine_opts, &crate::quiet)?;

    let expected = res
        .expected
        .into_iter()
        .map(|(quantile, limit, error)| HybridExpectedBand {
            quantile,
            limit: finite_opt(limit),
            error: finite_opt(error),
        })
        .collect();

    let grid_points = res
        .grid
        .points
        .into_iter()
        .map(|pt| HybridPointSummary {
            r: pt.r,
            q_obs: finite_opt(pt.q_obs),
            cls: finite_opt(pt.cls),
            cls_err: finite_opt(pt.cls_err),
            clsb: finite_opt(pt.clsb),
            clb: finite_opt(pt.clb),
            n_sb_toys: pt.q_sb.len(),
            n_b_toys: pt.q_b.len(),
        })
        .collect();

    let test_stat = engine_opts.test_stat.as_str().to_string();
    let toy_mode = engine_opts.toy_mode.as_str().to_string();
    let prov = model
        .provenance("hybrid_limits")
        .with_seed(opts.seed)
        .with_extra("test_stat", &test_stat)
        .with_extra("toy_mode", &toy_mode);

    Ok(HybridSummary {
        poi: model.model.poi.clone(),
        cl: opts.cl,
        test_stat,
        toy_mode,
        rule: opts.rule,
        observed: finite_opt(res.observed),
        observed_err: finite_opt(res.observed_err),
        expected,
        iterations: res.iterations,
        converged: res.converged,
        total_toys: res.total_toys,
        grid_points,
        ensemble: ensemble_stats(opts.backend, &monitor),
        provenance: prov,
    })
}

/// 12. Export a [`BinnedModel`] to schema-valid ATLAS/HEPData `pyhf` `v1.0.0` JSON.
pub fn export_pyhf(model: &BinnedModel) -> Result<String, CombineError> {
    Ok(model_to_pyhf_typed(&model.model)?)
}

/// Export a [`BinnedModel`] to portable, numerically exact HS3 `v0.2` JSON
/// ([`Hs3ExportProfile::PortableExact`], `pyhs3` + ROOT compatible).
pub fn export_hs3(model: &BinnedModel, name: &str) -> Result<String, CombineError> {
    Ok(model_to_hs3_typed(&model.model, name)?)
}

/// Export a [`BinnedModel`] to HS3 `v0.2` JSON using an explicit [`Hs3ExportProfile`],
/// returning both the JSON payload and any diagnostic/approximation warnings.
pub fn export_hs3_with_profile(
    model: &BinnedModel,
    name: &str,
    profile: Hs3ExportProfile,
) -> Result<Hs3Export, CombineError> {
    Ok(export_model_to_hs3_json_with_profile_typed(
        &model.model,
        name,
        profile,
    )?)
}

fn synthetic_datacard_for_hs3(path: &str, model: &Model) -> Datacard {
    let cells = model.cells.iter().zip(&model.is_signal);
    let signals: HashSet<String> = cells
        .filter(|(_, is_signal)| **is_signal)
        .map(|((_, process), _)| process.clone())
        .collect();
    let mut ids: HashMap<&String, i64> = HashMap::new();
    let (mut next_signal, mut next_background) = (0, 1);
    let mut process_ids = Vec::with_capacity(model.cells.len());
    for (_, process) in &model.cells {
        let id = *ids.entry(process).or_insert_with(|| {
            if signals.contains(process) {
                let id = next_signal;
                next_signal -= 1;
                id
            } else {
                let id = next_background;
                next_background += 1;
                id
            }
        });
        process_ids.push(id);
    }
    Datacard {
        path: path.to_string(),
        bins: model.structure.bins.clone(),
        observation: model.n_obs.clone(),
        cells: model.structure.cells.clone(),
        rates: model.structure.rate.clone(),
        signals,
        shapes: Vec::new(),
        lognormals: Vec::new(),
        rate_params: Vec::new(),
        params: Vec::new(),
        auto_mc_stats: Vec::new(),
        gammas: Vec::new(),
        shape_systs: Vec::new(),
        formulas: Vec::new(),
        ext_args: Vec::new(),
        constants: Vec::new(),
        groups: model.structure.groups.clone(),
        systematics: Vec::new(),
        first_kinds: Vec::new(),
        constrs: Vec::new(),
        discretes: Vec::new(),
        nuisance_edits: Vec::new(),
        frozen_nuisances: Vec::new(),
        shape_rename_map: HashMap::new(),
        param_rename_map: HashMap::new(),
        flipped_shapes: HashSet::new(),
        shape_opt_asym: HashMap::new(),
        process_ids,
        flat_params: Vec::new(),
        nofloat: HashSet::new(),
        edits_applied: false,
    }
}

fn binned_from_hs3(source: String, json: &str) -> Result<BinnedModel, CombineError> {
    let sha = sha256_hex(json.as_bytes());
    let model = import_model_from_hs3_json_typed(json)?;
    let card = synthetic_datacard_for_hs3(&source, &model);
    Ok(BinnedModel::from_parts(
        card,
        model,
        Some(source),
        Some(sha),
        "125",
    ))
}

/// Load a binned HistFactory HS3 `v0.2` JSON string into a [`BinnedModel`] with SHA-256 provenance.
pub fn load_binned_hs3_json(json_str: &str) -> Result<BinnedModel, CombineError> {
    binned_from_hs3("<inline.hs3.json>".to_string(), json_str)
}

/// Load a binned HistFactory HS3 `v0.2` JSON file from `path` into a [`BinnedModel`] with SHA-256
/// provenance.
pub fn load_binned_hs3(path: impl AsRef<Path>) -> Result<BinnedModel, CombineError> {
    let path = path.as_ref();
    let source = path.display().to_string();
    let text = std::fs::read_to_string(path).map_err(|e| CombineError::io_with_path(&source, e))?;
    binned_from_hs3(source, &text)
}

/// 13. Run a shared-background multi-signal hypothesis grid scan on a [`BinnedModel`].
///
/// Fits and factors the shared background-only ($r = 0$) model once, then scans all `points` in
/// parallel with warm-started, Hessian-preconditioned profile inference.
pub fn signal_grid(
    base_model: &BinnedModel,
    points: &[SignalPointSpec],
    opts: &SignalGridOptions,
) -> CombineResult<SignalGridResult> {
    for card in base_model.raw_card.iter().chain([&base_model.card]) {
        crate::signal_grid::validate_card_auto_mc_stats_for_signal_grid(
            card,
            base_model.inner(),
            None,
        )?;
    }
    let mut res = crate::signal_grid::run_signal_grid_typed(base_model.inner(), points, opts)?;
    res.provenance = Some(
        base_model
            .provenance("signal_grid")
            .with_extra("n_points", res.n_points.to_string())
            .with_extra("blind", opts.blind.to_string()),
    );
    Ok(res)
}

/// Compute exact implicit-differentiation gradients `dZ_0/d(yield)` and `dq_0/d(yield)` of the
/// expected discovery significance on the Asimov dataset at `r = expect_signal` (`Wave 5 R&D`).
pub fn expected_significance_gradient(
    model: &BinnedModel,
    expect_signal: f64,
) -> CombineResult<crate::differentiable::ExpectedSignificanceSensitivity> {
    if !expect_signal.is_finite() || expect_signal <= 0.0 {
        return Err(CombineError::Schema(format!(
            "expected_significance_gradient: expect_signal must be finite and > 0, got {expect_signal}"
        )));
    }
    crate::differentiable::expected_significance_gradient(model.inner(), expect_signal)
        .map_err(CombineError::classify)
}

/// Compute exact implicit-differentiation gradients `dr_hat/d(n_obs)` and `dr_hat/d(rate)` of a
/// fitted POI via a single adjoint solve with the exact Hessian (`Wave 5 R&D`).
pub fn fit_poi_gradient(
    model: &BinnedModel,
    poi_name: Option<&str>,
) -> CombineResult<crate::differentiable::FitSensitivity> {
    if let Some(name) = poi_name {
        if model.inner().index(name).is_none() {
            return Err(CombineError::unknown_name("poi", name));
        }
    }
    crate::differentiable::fit_poi_gradient(model.inner(), poi_name).map_err(CombineError::classify)
}

/// Assess whether asymptotic Wilks/Wald formulas are reliable for `model` (checking sensitive-bin
/// expected counts, Asimov quadratic deviation, active nuisance bounds, and optional adaptive toy
/// calibration, `Wave 5 R&D`).
pub fn assess_asymptotic_validity(
    model: &BinnedModel,
    opts: &crate::likelihood::AsymptoticValidityOptions,
) -> CombineResult<crate::likelihood::AsymptoticValidityScore> {
    Ok(assess_asymptotic_validity_typed(model.inner(), opts)?)
}

#[cfg(test)]
mod tests {
    use super::*;
    use nalgebra::DMatrix;

    #[test]
    fn non_finite_helpers_never_fabricate_zero() {
        assert_eq!(finite_opt(f64::NAN), None);
        assert_eq!(finite_opt(f64::INFINITY), None);
        assert_eq!(finite_opt(f64::NEG_INFINITY), None);
        assert_eq!(finite_opt(0.0), Some(0.0));
        assert_eq!(finite_opt(-2.5), Some(-2.5));

        assert!(matches!(
            require_finite("test", f64::NAN),
            Err(CombineError::Numerical(_))
        ));
        assert!(matches!(
            require_finite("test", f64::INFINITY),
            Err(CombineError::Numerical(_))
        ));
        assert_eq!(require_finite("test", 1.25).unwrap(), 1.25);

        assert_eq!(finite_pair([12.0, f64::NAN]), [Some(12.0), None]);
        assert_eq!(
            finite_triple([f64::NAN, 1.0, f64::INFINITY]),
            [None, Some(1.0), None]
        );
    }

    #[test]
    fn extract_parameters_rejects_non_finite_value_and_preserves_none_error() {
        let mut fr = FitResult {
            point: vec![1.0],
            nll: 2.0,
            edm: f64::NAN,
            converged: false,
            message: "singular Hessian".into(),
            names: vec!["r".into()],
            values: vec![1.0],
            errors: vec![f64::NAN],
            covariance: DMatrix::from_element(1, 1, f64::NAN),
            eigenvalues: Vec::new(),
            eigenvectors: DMatrix::zeros(0, 0),
            at_bound: Vec::new(),
            seconds: 0.01,
            warnings: Vec::new(),
            hessian_method: crate::fit::HessianMethod::FdStraddle,
            kink_sites: Vec::new(),
        };
        let params = extract_parameters(&fr).expect("finite value with NaN error is valid");
        assert_eq!(params.len(), 1);
        assert_eq!(params[0].value, 1.0);
        assert_eq!(params[0].error, None);
        assert_eq!(extract_covariance(&fr, true), None);

        fr.values[0] = f64::NAN;
        let err = extract_parameters(&fr).expect_err("NaN parameter value must error");
        assert!(matches!(err, CombineError::Numerical(_)));
    }

    #[test]
    fn config_structs_deserialize_from_empty_json_with_defaults() {
        let ws: WorkspaceLoadOptions = serde_json::from_str("{}").unwrap();
        assert_eq!(ws, WorkspaceLoadOptions::default());
        let fo: FitOptions = serde_json::from_str("{}").unwrap();
        assert_eq!(fo, FitOptions::default());
        let lc: LimitsConfig = serde_json::from_str("{}").unwrap();
        assert_eq!(lc, LimitsConfig::default());
        let sc: SignificanceConfig = serde_json::from_str("{}").unwrap();
        assert_eq!(sc, SignificanceConfig::default());
        let dc: DiagnosticsConfig = serde_json::from_str("{}").unwrap();
        assert_eq!(dc, DiagnosticsConfig::default());
        let ic: ImpactsConfig = serde_json::from_str("{}").unwrap();
        assert_eq!(ic, ImpactsConfig::default());
        let scan: ScanConfig = serde_json::from_str("{}").unwrap();
        assert_eq!(scan, ScanConfig::default());
        let env: EnvelopeConfig = serde_json::from_str("{}").unwrap();
        assert_eq!(env, EnvelopeConfig::default());
        let gof: GofConfig = serde_json::from_str("{}").unwrap();
        assert_eq!(gof, GofConfig::default());
        let hyb: HybridConfig = serde_json::from_str("{}").unwrap();
        assert_eq!(hyb, HybridConfig::default());
    }
}
