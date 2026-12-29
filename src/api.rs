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

use std::collections::BTreeMap;
use std::path::Path;

use serde::{Deserialize, Serialize};

use crate::cards::format_datacard;
use crate::cards::tools::{prune_uncertainties, PruneOptions, PruneReport};
use crate::datacard::{self, Datacard};
use crate::diagnostics::{fit_diagnostics_options, BinYields, Diagnostics, FitDiagnosticsOptions};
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
use crate::stats::{LimitRule, Limits, LimitsOptions, Significance, SignificanceOptions};

/// Convenience result alias for top-level [`crate::api`] entry points returning [`CombineError`].
pub type CombineResult<T> = Result<T, CombineError>;
use crate::toys::{hybrid_new_limit_typed, HybridNewOptions, HybridRule, TestStatKind, ToyMode};
use crate::workspace::{
    compile_workspace_typed, parse_declarative_toml_typed, read_workspace_typed,
    summarize_workspace, CompileOptions, CompiledWorkspace, RooWorkspaceGraph,
};
use crate::zscore;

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

fn hash_shape_paths(paths: &[std::path::PathBuf]) -> Result<Vec<InputDigest>, CombineError> {
    let mut digests = Vec::with_capacity(paths.len());
    for p in paths {
        let digest = sha256_file(p)?;
        digests.push(InputDigest {
            path: p.display().to_string(),
            sha256: digest,
        });
    }
    digests.sort_by(|a, b| a.path.cmp(&b.path).then_with(|| a.sha256.cmp(&b.sha256)));
    digests.dedup_by(|a, b| a.path == b.path);
    Ok(digests)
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

        let (expanded_opt, opened_files) =
            shapes::expand_with_files_typed(&card, mass, &crate::quiet)?;
        let shape_files = hash_shape_paths(&opened_files)?;

        let (final_card, raw_card, shape_payload, model) =
            if let Some((expanded, mc, extra)) = expanded_opt {
                let m = Model::build(&expanded, Some(&mc), Some(extra.clone()))?;
                (expanded, Some(card), Some((mc, extra)), m)
            } else {
                let m = Model::new(&card, None)?;
                (card, None, None, m)
            };

        Ok(Self {
            card: final_card,
            raw_card,
            shape_payload,
            shape_files,
            model,
            source_path: Some(path_str),
            source_sha256: Some(sha),
            mass: mass.to_string(),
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
        Ok(Self {
            card,
            raw_card: None,
            shape_payload: None,
            shape_files: Vec::new(),
            model,
            source_path: Some(name.to_string()),
            source_sha256: Some(sha),
            mass: "120".to_string(),
        })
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
        if let Some(raw) = &self.raw_card {
            let (pruned_raw, report) = prune_uncertainties(raw, opts);
            let changed = !report.dropped_cells.is_empty()
                || !report.dropped_entries.is_empty()
                || !report.dropped_systematics.is_empty();
            let new_sha = if changed {
                Some(sha256_hex(format_datacard(&pruned_raw).as_bytes()))
            } else {
                self.source_sha256.clone()
            };

            match shapes::expand_with_files_typed(&pruned_raw, &self.mass, &crate::quiet) {
                Ok((Some((expanded, mc, extra)), opened_files)) => {
                    let shape_files = hash_shape_paths(&opened_files)?;
                    let model = Model::build(&expanded, Some(&mc), Some(extra.clone()))?;
                    return Ok((
                        Self {
                            card: expanded,
                            raw_card: Some(pruned_raw),
                            shape_payload: Some((mc, extra)),
                            shape_files,
                            model,
                            source_path: self.source_path.clone(),
                            source_sha256: new_sha,
                            mass: self.mass.clone(),
                        },
                        report,
                    ));
                }
                Ok((None, _)) => {
                    let model = Model::new(&pruned_raw, None)?;
                    return Ok((
                        Self {
                            card: pruned_raw,
                            raw_card: None,
                            shape_payload: None,
                            shape_files: Vec::new(),
                            model,
                            source_path: self.source_path.clone(),
                            source_sha256: new_sha,
                            mass: self.mass.clone(),
                        },
                        report,
                    ));
                }
                Err(expand_err) => {
                    // Fallback when original ROOT shape files are no longer on disk (e.g. an
                    // in-memory test that removed its scratch directory after `load_binned`):
                    // reuse the cached `(McErrors, Expanded)` payload if cell layout and template
                    // morph parameters are preserved.
                    if let Some((mc, extra)) = &self.shape_payload {
                        let morph_names: std::collections::HashSet<&str> = extra
                            .templates
                            .iter()
                            .flat_map(|t| t.morphs.iter().map(|m| m.name.as_str()))
                            .collect();
                        let drops_morph = opts
                            .force_drop_systematics
                            .iter()
                            .any(|s| morph_names.contains(s.as_str()));
                        if !opts.drop_zero_rate_backgrounds && !drops_morph {
                            let mut safe_opts = opts.clone();
                            for &mname in &morph_names {
                                if !safe_opts.keep_systematics.iter().any(|k| k == mname) {
                                    safe_opts.keep_systematics.push(mname.to_string());
                                }
                            }
                            let (pruned_expanded, fallback_report) =
                                prune_uncertainties(&self.card, &safe_opts);
                            let fallback_changed = !fallback_report.dropped_cells.is_empty()
                                || !fallback_report.dropped_entries.is_empty()
                                || !fallback_report.dropped_systematics.is_empty();
                            let fallback_sha = if fallback_changed {
                                Some(sha256_hex(format_datacard(&pruned_expanded).as_bytes()))
                            } else {
                                self.source_sha256.clone()
                            };
                            let model =
                                Model::build(&pruned_expanded, Some(mc), Some(extra.clone()))?;
                            return Ok((
                                Self {
                                    card: pruned_expanded,
                                    raw_card: Some(pruned_raw),
                                    shape_payload: Some((mc.clone(), extra.clone())),
                                    shape_files: self.shape_files.clone(),
                                    model,
                                    source_path: self.source_path.clone(),
                                    source_sha256: fallback_sha,
                                    mass: self.mass.clone(),
                                },
                                fallback_report,
                            ));
                        }
                    }
                    return Err(expand_err.into());
                }
            }
        }

        let (pruned_card, report) = prune_uncertainties(&self.card, opts);
        let changed = !report.dropped_cells.is_empty()
            || !report.dropped_entries.is_empty()
            || !report.dropped_systematics.is_empty();
        let new_sha = if changed {
            Some(sha256_hex(format_datacard(&pruned_card).as_bytes()))
        } else {
            self.source_sha256.clone()
        };
        let model = Model::new(&pruned_card, None)?;
        Ok((
            Self {
                card: pruned_card,
                raw_card: None,
                shape_payload: None,
                shape_files: self.shape_files.clone(),
                model,
                source_path: self.source_path.clone(),
                source_sha256: new_sha,
                mass: self.mass.clone(),
            },
            report,
        ))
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
        let compile_opts = opts.to_compile_options();
        let compiled = compile_workspace_typed(&graph, &compile_opts, opts.strict)?;

        Ok(Self {
            graph,
            compiled,
            source_path: Some(path_str),
            source_sha256: Some(sha),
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
        let compile_opts = opts.to_compile_options();
        let compiled = compile_workspace_typed(&graph, &compile_opts, opts.strict)?;
        Ok(Self {
            graph,
            compiled,
            source_path: Some("<inline.toml>".to_string()),
            source_sha256: Some(sha),
        })
    }

    /// Recompile the already-loaded workspace graph with overridden [`WorkspaceLoadOptions`]
    /// (for example a different `pdf_name`, `data_name`, `pois`, `mass`, or `apply_snapshot`)
    /// without re-reading or re-parsing from disk, preserving `source_path` and `source_sha256`.
    pub fn recompile(&self, opts: &WorkspaceLoadOptions) -> Result<Self, CombineError> {
        let compile_opts = opts.to_compile_options();
        let compiled = compile_workspace_typed(&self.graph, &compile_opts, opts.strict)?;
        Ok(Self {
            graph: self.graph.clone(),
            compiled,
            source_path: self.source_path.clone(),
            source_sha256: self.source_sha256.clone(),
        })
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

// ============================================================================
// Shared Config Enums & Serialization Helpers
// ============================================================================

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
        match raw.trim().to_ascii_lowercase().as_str() {
            "cls" => Ok(ApiLimitRule::Cls),
            "pmu" => Ok(ApiLimitRule::Pmu),
            other => Err(CombineError::Schema(format!(
                "unknown limit rule '{other}' (expected 'CLs' or 'Pmu')"
            ))),
        }
    }

    fn to_stats_rule(self) -> LimitRule {
        match self {
            ApiLimitRule::Cls => LimitRule::Cls,
            ApiLimitRule::Pmu => LimitRule::Pmu,
        }
    }

    fn to_hybrid_rule(self) -> HybridRule {
        match self {
            ApiLimitRule::Cls => HybridRule::Cls,
            ApiLimitRule::Pmu => HybridRule::Pmu,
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
        match raw.trim().to_ascii_lowercase().as_str() {
            "auto" => Ok(ApiEnvelopeStrategy::Auto),
            "exhaustive" => Ok(ApiEnvelopeStrategy::Exhaustive),
            "coord" | "coord_descent" | "coordinate_descent" | "cascade" => {
                Ok(ApiEnvelopeStrategy::CoordDescent)
            }
            "bnb" | "branch_and_bound" | "branch-and-bound" => {
                Ok(ApiEnvelopeStrategy::BranchAndBound)
            }
            other => Err(CombineError::Schema(format!(
                "unknown envelope strategy '{other}' (expected 'auto', 'exhaustive', 'coord_descent', or 'branch_and_bound')"
            ))),
        }
    }

    fn to_engine(self) -> EnvelopeStrategy {
        match self {
            ApiEnvelopeStrategy::Auto => EnvelopeStrategy::Auto,
            ApiEnvelopeStrategy::Exhaustive => EnvelopeStrategy::Exhaustive,
            ApiEnvelopeStrategy::CoordDescent => EnvelopeStrategy::CoordDescent,
            ApiEnvelopeStrategy::BranchAndBound => EnvelopeStrategy::BranchAndBound,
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
        match raw.trim().to_ascii_lowercase().as_str() {
            "saturated" => Ok(ApiGofAlgorithm::Saturated),
            "ks" | "kolmogorov_smirnov" | "kolmogorov-smirnov" => Ok(ApiGofAlgorithm::Ks),
            "ad" | "anderson_darling" | "anderson-darling" => Ok(ApiGofAlgorithm::Ad),
            other => Err(CombineError::Schema(format!(
                "unknown GoF algorithm '{other}' (expected 'saturated', 'KS', or 'AD')"
            ))),
        }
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
        match raw.trim().to_ascii_lowercase().as_str() {
            "frequentist" => Ok(ApiToyMode::Frequentist),
            "prior_predictive" | "prior-predictive" | "prior" => Ok(ApiToyMode::PriorPredictive),
            "no_systematics" | "no-systematics" | "nosyst" => Ok(ApiToyMode::NoSystematics),
            other => Err(CombineError::Schema(format!(
                "unknown toy mode '{other}' (expected 'frequentist', 'prior_predictive', or 'no_systematics')"
            ))),
        }
    }

    fn to_engine(self) -> ToyMode {
        match self {
            ApiToyMode::Frequentist => ToyMode::Frequentist,
            ApiToyMode::PriorPredictive => ToyMode::PriorPredictive,
            ApiToyMode::NoSystematics => ToyMode::NoSystematics,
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
        match raw.trim().to_ascii_lowercase().as_str() {
            "lhc" | "lhc-limits" => Ok(ApiTestStat::Lhc),
            "lhc_fc" | "lhc-fc" | "lhc-feldman-cousins" | "fc" => Ok(ApiTestStat::LhcFc),
            "profile" => Ok(ApiTestStat::Profile),
            "lep" => Ok(ApiTestStat::Lep),
            "tev" | "tevatron" => Ok(ApiTestStat::Tev),
            "mlz" | "lhc-significance" => Ok(ApiTestStat::Mlz),
            other => Err(CombineError::Schema(format!(
                "unknown test statistic '{other}' (expected 'lhc', 'lhc_fc', 'profile', 'lep', 'tev', or 'mlz')"
            ))),
        }
    }

    fn to_engine(self) -> TestStatKind {
        match self {
            ApiTestStat::Lhc => TestStatKind::Lhc,
            ApiTestStat::LhcFc => TestStatKind::LhcFc,
            ApiTestStat::Profile => TestStatKind::Profile,
            ApiTestStat::Lep => TestStatKind::Lep,
            ApiTestStat::Tev => TestStatKind::Tev,
            ApiTestStat::Mlz => TestStatKind::Mlz,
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
    [finite_opt(arr[0]), finite_opt(arr[1])]
}

fn finite_triple(arr: [f64; 3]) -> [Option<f64>; 3] {
    [finite_opt(arr[0]), finite_opt(arr[1]), finite_opt(arr[2])]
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

fn validate_and_apply_poi_bounds(
    model: &mut Model,
    r_min: Option<f64>,
    r_max: Option<f64>,
) -> Result<(), CombineError> {
    if r_min.is_none() && r_max.is_none() {
        return Ok(());
    }
    let poi_idx = model.primary_poi();
    let lo = r_min.unwrap_or(model.bounds[poi_idx].0);
    let hi = r_max.unwrap_or(model.bounds[poi_idx].1);
    if lo.is_nan() || hi.is_nan() || lo > hi {
        return Err(CombineError::Schema(format!(
            "invalid POI bounds [{lo}, {hi}]"
        )));
    }
    model.bounds[poi_idx] = (lo, hi);
    model.initial[poi_idx] = model.initial[poi_idx].clamp(lo, hi);
    Ok(())
}

fn validate_and_apply_parametric_poi_bounds(
    model: &mut ParametricModel,
    r_min: Option<f64>,
    r_max: Option<f64>,
) -> Result<(), CombineError> {
    if r_min.is_none() && r_max.is_none() {
        return Ok(());
    }
    let poi_idx = model.primary_poi().map_err(CombineError::classify)?;
    let lo = r_min.unwrap_or(model.bounds[poi_idx].0);
    let hi = r_max.unwrap_or(model.bounds[poi_idx].1);
    if lo.is_nan() || hi.is_nan() || lo > hi {
        return Err(CombineError::Schema(format!(
            "invalid POI bounds [{lo}, {hi}]"
        )));
    }
    model.bounds[poi_idx] = (lo, hi);
    model.initial[poi_idx] = model.initial[poi_idx].clamp(lo, hi);
    Ok(())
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

impl WorkspaceLoadOptions {
    /// Set an explicit `RooWorkspace` key inside a binary `.root` file.
    pub fn with_workspace_name(mut self, name: impl Into<String>) -> Self {
        self.workspace_name = Some(name.into());
        self
    }

    /// Override `ModelConfig::pdf`.
    pub fn with_pdf_name(mut self, name: impl Into<String>) -> Self {
        self.pdf_name = Some(name.into());
        self
    }

    /// Override dataset name.
    pub fn with_data_name(mut self, name: impl Into<String>) -> Self {
        self.data_name = Some(name.into());
        self
    }

    /// Override signal POI list.
    pub fn with_pois(mut self, pois: Vec<String>) -> Self {
        self.pois = Some(pois);
        self
    }

    /// Set the Higgs mass value (`MH`).
    pub fn with_mass(mut self, mass: f64) -> Self {
        self.mass = Some(mass);
        self
    }

    /// Apply a named snapshot before compiling.
    pub fn with_apply_snapshot(mut self, snapshot: impl Into<String>) -> Self {
        self.apply_snapshot = Some(snapshot.into());
        self
    }

    /// Toggle strict `ModelConfig` validation.
    pub fn with_strict(mut self, strict: bool) -> Self {
        self.strict = strict;
        self
    }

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

impl FitOptions {
    /// Hold parameter `name` fixed at `value`.
    pub fn with_fixed(mut self, name: impl Into<String>, value: f64) -> Self {
        self.fixed.insert(name.into(), value);
        self
    }

    /// Replace the fixed-parameter map.
    pub fn with_fixed_map(mut self, fixed: BTreeMap<String, f64>) -> Self {
        self.fixed = fixed;
        self
    }

    /// Override the primary POI lower bound.
    pub fn with_r_min(mut self, r_min: f64) -> Self {
        self.r_min = Some(r_min);
        self
    }

    /// Override the primary POI upper bound.
    pub fn with_r_max(mut self, r_max: f64) -> Self {
        self.r_max = Some(r_max);
        self
    }

    /// Set the number of random multi-start trials (`0` = nominal start only).
    pub fn with_starts(mut self, starts: usize) -> Self {
        self.starts = starts;
        self
    }

    /// Set the RNG seed for multi-start fits.
    pub fn with_seed(mut self, seed: u64) -> Self {
        self.seed = seed;
        self
    }

    /// Control whether the post-fit covariance matrix is included in [`FitSummary`].
    pub fn with_include_covariance(mut self, include: bool) -> Self {
        self.include_covariance = include;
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
        let cov = match &self.covariance {
            Some(rows) if !rows.is_empty() => {
                let n = rows.len();
                let m = rows[0].len();
                if n == m && rows.iter().all(|r| r.len() == n) {
                    nalgebra::DMatrix::from_fn(n, n, |r, c| rows[r][c])
                } else {
                    nalgebra::DMatrix::zeros(0, 0)
                }
            }
            _ => nalgebra::DMatrix::zeros(0, 0),
        };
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

impl LimitsConfig {
    /// Set the confidence level in `(0, 1)`.
    pub fn with_cl(mut self, cl: f64) -> Self {
        self.cl = cl;
        self
    }

    /// Enable or disable blind pre-fit Asimov mode.
    pub fn with_blind(mut self, blind: bool) -> Self {
        self.blind = blind;
        self
    }

    /// Select bounded `q_tilde_mu` (`true`) or unbounded `q_mu` (`false`).
    pub fn with_qtilde(mut self, qtilde: bool) -> Self {
        self.qtilde = qtilde;
        self
    }

    /// Select the exclusion rule (`Cls` or `Pmu`).
    pub fn with_rule(mut self, rule: ApiLimitRule) -> Self {
        self.rule = rule;
        self
    }

    /// Set signal strength used to generate the expected-limit Asimov dataset.
    pub fn with_signal_for_expected(mut self, signal: f64) -> Self {
        self.signal_for_expected = signal;
        self
    }

    /// Compute only expected limits.
    pub fn with_expected_only(mut self, expected_only: bool) -> Self {
        self.expected_only = expected_only;
        self
    }

    /// Compute only the observed limit.
    pub fn with_observed_only(mut self, observed_only: bool) -> Self {
        self.observed_only = observed_only;
        self
    }

    /// Override the primary POI lower bound.
    pub fn with_r_min(mut self, r_min: f64) -> Self {
        self.r_min = Some(r_min);
        self
    }
}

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
        Self {
            minus_2sigma: finite_opt(arr[0]),
            minus_1sigma: finite_opt(arr[1]),
            median: finite_opt(arr[2]),
            plus_1sigma: finite_opt(arr[3]),
            plus_2sigma: finite_opt(arr[4]),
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

impl SignificanceConfig {
    /// Evaluate expected significance on an Asimov dataset.
    pub fn with_expected(mut self, expected: bool) -> Self {
        self.expected = expected;
        self
    }

    /// Set signal strength for expected significance Asimov generation.
    pub fn with_expect_signal(mut self, signal: f64) -> Self {
        self.expect_signal = signal;
        self
    }

    /// Allow signed negative significance for deficits below `null_signal`.
    pub fn with_uncapped(mut self, uncapped: bool) -> Self {
        self.uncapped = uncapped;
        self
    }

    /// Set the null-hypothesis signal strength $\mu_0$.
    pub fn with_null_signal(mut self, null_signal: f64) -> Self {
        self.null_signal = null_signal;
        self
    }

    /// Override the primary POI lower bound.
    pub fn with_r_min(mut self, r_min: f64) -> Self {
        self.r_min = Some(r_min);
        self
    }
}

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

impl DiagnosticsConfig {
    /// Set the number of parameter draws for yield uncertainties.
    pub fn with_toys(mut self, toys: usize) -> Self {
        self.toys = toys;
        self
    }

    /// Set the RNG seed for toy draws.
    pub fn with_seed(mut self, seed: u64) -> Self {
        self.seed = seed;
        self
    }

    /// Skip the signal-plus-background fit.
    pub fn with_skip_sb(mut self, skip_sb: bool) -> Self {
        self.skip_sb = skip_sb;
        self
    }

    /// Enable RobustHesse covariance repair.
    pub fn with_robust_hesse(mut self, robust_hesse: bool) -> Self {
        self.robust_hesse = robust_hesse;
        self
    }

    /// Enable 68% and 95% CL profile-likelihood POI intervals.
    pub fn with_do95(mut self, do95: bool) -> Self {
        self.do95 = do95;
        self
    }

    /// Initialize S+B fit from B-only nuisance MLEs.
    pub fn with_init_from_bonly(mut self, init: bool) -> Self {
        self.init_from_bonly = init;
        self
    }

    /// Override the primary POI lower bound.
    pub fn with_r_min(mut self, r_min: f64) -> Self {
        self.r_min = Some(r_min);
        self
    }
}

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

impl ImpactsConfig {
    /// Set target POI name.
    pub fn with_poi(mut self, poi: impl Into<String>) -> Self {
        self.poi = Some(poi.into());
        self
    }

    /// Set lower bound on the POI.
    pub fn with_r_min(mut self, r_min: f64) -> Self {
        self.r_min = r_min;
        self
    }

    /// Restrict impact evaluation to a specific subset of nuisances.
    pub fn with_nuisances(mut self, nuisances: Vec<String>) -> Self {
        self.nuisances = nuisances;
        self
    }

    /// Evaluate expected impacts on an Asimov dataset injected with `expect_signal`.
    pub fn with_expect_signal(mut self, signal: f64) -> Self {
        self.expect_signal = Some(signal);
        self
    }
}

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

impl ScanConfig {
    /// Select the POI name to scan.
    pub fn with_poi(mut self, poi: impl Into<String>) -> Self {
        self.poi = Some(poi.into());
        self
    }

    /// Set the number of grid points to evaluate.
    pub fn with_points(mut self, points: usize) -> Self {
        self.points = points;
        self
    }

    /// Set the lower scan bound.
    pub fn with_r_min(mut self, r_min: f64) -> Self {
        self.r_min = Some(r_min);
        self
    }

    /// Set the upper scan bound.
    pub fn with_r_max(mut self, r_max: f64) -> Self {
        self.r_max = Some(r_max);
        self
    }

    /// Toggle whether grid endpoints align exactly with `[r_min, r_max]`.
    pub fn with_align_edges(mut self, align_edges: bool) -> Self {
        self.align_edges = align_edges;
        self
    }

    /// Toggle fast scan (holding nuisances fixed at the global best fit).
    pub fn with_fast_scan(mut self, fast_scan: bool) -> Self {
        self.fast_scan = fast_scan;
        self
    }
}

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

impl EnvelopeConfig {
    /// Select the POI name to scan.
    pub fn with_poi(mut self, poi: impl Into<String>) -> Self {
        self.poi = Some(poi.into());
        self
    }

    /// Provide explicit POI coordinates to scan.
    pub fn with_points(mut self, points: Vec<f64>) -> Self {
        self.points = Some(points);
        self
    }

    /// Set the number of uniform grid points when `points` is `None`.
    pub fn with_n_points(mut self, n_points: usize) -> Self {
        self.n_points = n_points;
        self
    }

    /// Set the lower scan bound.
    pub fn with_min_val(mut self, min_val: f64) -> Self {
        self.min_val = Some(min_val);
        self
    }

    /// Set the upper scan bound.
    pub fn with_max_val(mut self, max_val: f64) -> Self {
        self.max_val = Some(max_val);
        self
    }

    /// Hold parameter `name` fixed at `value`.
    pub fn with_fixed(mut self, name: impl Into<String>, value: f64) -> Self {
        self.fixed.insert(name.into(), value);
        self
    }

    /// Replace the fixed-parameter map.
    pub fn with_fixed_map(mut self, fixed: BTreeMap<String, f64>) -> Self {
        self.fixed = fixed;
        self
    }

    /// Select the discrete optimization strategy.
    pub fn with_strategy(mut self, strategy: ApiEnvelopeStrategy) -> Self {
        self.strategy = strategy;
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
        }
    }
}

impl GofConfig {
    /// Select the GoF test statistic algorithm.
    pub fn with_algorithm(mut self, algorithm: ApiGofAlgorithm) -> Self {
        self.algorithm = algorithm;
        self
    }

    /// Set the number of Monte Carlo toys.
    pub fn with_toys(mut self, toys: usize) -> Self {
        self.toys = toys;
        self
    }

    /// Set the RNG seed.
    pub fn with_seed(mut self, seed: u64) -> Self {
        self.seed = seed;
        self
    }

    /// Set the toy generation prescription.
    pub fn with_toy_mode(mut self, toy_mode: ApiToyMode) -> Self {
        self.toy_mode = toy_mode;
        self
    }

    /// Fix the primary POI for `KS` / `AD` GoF.
    pub fn with_fixed_r(mut self, fixed_r: f64) -> Self {
        self.fixed_r = Some(fixed_r);
        self
    }

    /// Set the mass label recorded in the summary.
    pub fn with_mass(mut self, mass: f64) -> Self {
        self.mass = mass;
        self
    }
}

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
        }
    }
}

impl HybridConfig {
    /// Select the test statistic.
    pub fn with_test_stat(mut self, test_stat: ApiTestStat) -> Self {
        self.test_stat = test_stat;
        self
    }

    /// Select the toy generation mode.
    pub fn with_toy_mode(mut self, toy_mode: ApiToyMode) -> Self {
        self.toy_mode = toy_mode;
        self
    }

    /// Select the exclusion criterion (`Cls` or `Pmu`).
    pub fn with_rule(mut self, rule: ApiLimitRule) -> Self {
        self.rule = rule;
        self
    }

    /// Set the confidence level in `(0, 1)`.
    pub fn with_cl(mut self, cl: f64) -> Self {
        self.cl = cl;
        self
    }

    /// Set the number of S+B toys thrown per hypothesis-test point.
    pub fn with_toys_per_point(mut self, toys: usize) -> Self {
        self.toys_per_point = toys;
        self
    }

    /// Set the master RNG seed.
    pub fn with_seed(mut self, seed: u64) -> Self {
        self.seed = seed;
        self
    }

    /// Set the absolute accuracy target on `r`.
    pub fn with_r_abs_acc(mut self, acc: f64) -> Self {
        self.r_abs_acc = acc;
        self
    }

    /// Set the relative accuracy target on `r`.
    pub fn with_r_rel_acc(mut self, acc: f64) -> Self {
        self.r_rel_acc = acc;
        self
    }

    /// Set the target statistical error on CLs/Pmu near the crossing.
    pub fn with_cls_acc(mut self, acc: f64) -> Self {
        self.cls_acc = acc;
        self
    }

    /// Set background-only expected limit quantiles to compute.
    pub fn with_expected_quantiles(mut self, quantiles: Vec<f64>) -> Self {
        self.expected_quantiles = quantiles;
        self
    }

    /// Set the lower bound of the POI search domain.
    pub fn with_r_min(mut self, r_min: f64) -> Self {
        self.r_min = r_min;
        self
    }

    /// Set the upper bound of the POI search domain.
    pub fn with_r_max(mut self, r_max: f64) -> Self {
        self.r_max = r_max;
        self
    }

    /// Set the maximum adaptive root-finding iterations.
    pub fn with_max_iters(mut self, max_iters: usize) -> Self {
        self.max_iters = max_iters;
        self
    }
}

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
    match model.into() {
        ModelRef::Binned(bm) => {
            let mut m = bm.model.clone();
            validate_and_apply_poi_bounds(&mut m, opts.r_min, opts.r_max)?;
            let mut fixed = Vec::with_capacity(opts.fixed.len());
            for (name, &val) in &opts.fixed {
                if !val.is_finite() {
                    return Err(CombineError::Schema(format!(
                        "fixed parameter '{name}' value must be finite"
                    )));
                }
                if !m.names.iter().any(|n| n == name) {
                    return Err(CombineError::unknown_name("parameter", name));
                }
                fixed.push((name.clone(), val));
            }
            let res = if opts.starts > 0 {
                let minima = find_minima(&m, &fixed, opts.starts, opts.seed, 1.0, &crate::quiet)?;
                minima
                    .into_iter()
                    .next()
                    .ok_or_else(|| {
                        CombineError::Numerical("find_minima returned no minimum".into())
                    })?
                    .result
            } else {
                kernel_fit(&m, &fixed, None, &crate::quiet)?
            };

            let mut prov = bm.provenance("fit");
            if opts.starts > 0 {
                prov = prov
                    .with_seed(opts.seed)
                    .with_extra("starts", opts.starts.to_string());
            }

            Ok(FitSummary {
                converged: res.converged,
                message: res.message.clone(),
                nll: require_finite("fit NLL", res.nll)?,
                edm: finite_opt(res.edm),
                seconds: require_finite("fit seconds", res.seconds)?,
                parameters: extract_parameters(&res)?,
                covariance: extract_covariance(&res, opts.include_covariance),
                warnings: res.warnings.clone(),
                provenance: prov,
                hessian_method: res.hessian_method,
                kink_sites: res.kink_sites.clone(),
            })
        }
        ModelRef::Workspace(ws) => {
            // `CLI-07`: apply POI bounds to `compiled.model` BEFORE building `DiscreteModel`,
            // so `RooMultiPdf` workspaces ALWAYS run discrete profiling even when `r_min`/`r_max`
            // are set!
            let mut compiled = ws.compiled.clone();
            validate_and_apply_parametric_poi_bounds(&mut compiled.model, opts.r_min, opts.r_max)?;
            let mut fixed = Vec::with_capacity(opts.fixed.len());
            for (name, &val) in &opts.fixed {
                if !val.is_finite() {
                    return Err(CombineError::Schema(format!(
                        "fixed parameter '{name}' value must be finite"
                    )));
                }
                if compiled.model.index(name).is_none() {
                    return Err(CombineError::unknown_name("parameter", name));
                }
                fixed.push((name.clone(), val));
            }
            let res = if compiled.has_multipdf() {
                let dm = DiscreteModel::from_compiled_typed(&compiled)?;
                fit_discrete(&dm, &fixed, EnvelopeStrategy::Auto, &crate::quiet)
                    .map_err(CombineError::classify)?
                    .best_fit
            } else {
                fit_parametric(&compiled.model, &fixed, None, &crate::quiet)
                    .map_err(CombineError::classify)?
            };
            let prov = ws.provenance("fit");
            Ok(FitSummary {
                converged: res.converged,
                message: res.message.clone(),
                nll: require_finite("fit NLL", res.nll)?,
                edm: finite_opt(res.edm),
                seconds: require_finite("fit seconds", res.seconds)?,
                parameters: extract_parameters(&res)?,
                covariance: extract_covariance(&res, opts.include_covariance),
                warnings: res.warnings.clone(),
                provenance: prov,
                hessian_method: res.hessian_method,
                kink_sites: res.kink_sites.clone(),
            })
        }
    }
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

    let (poi, lim, prov): (String, Limits, RunProvenance) = match model.into() {
        ModelRef::Binned(bm) => {
            let mut m = bm.model.clone();
            validate_and_apply_poi_bounds(&mut m, opts.r_min, None)?;
            let poi = m.poi.clone();
            let lim = asymptotic_limits_generic_typed(&m, &engine_opts, &crate::quiet)?;
            (poi, lim, bm.provenance("asymptotic_limits"))
        }
        ModelRef::Workspace(ws) => {
            let mut compiled = ws.compiled.clone();
            validate_and_apply_parametric_poi_bounds(&mut compiled.model, opts.r_min, None)?;
            let poi_idx = compiled
                .model
                .primary_poi()
                .map_err(CombineError::classify)?;
            let poi = compiled.model.names[poi_idx].clone();
            let lim = if compiled.has_multipdf() {
                let dm = DiscreteModel::from_compiled_typed(&compiled)?;
                asymptotic_limits_generic_typed(
                    &dm.with_strategy(EnvelopeStrategy::Auto),
                    &engine_opts,
                    &crate::quiet,
                )?
            } else {
                asymptotic_limits_generic_typed(&compiled.model, &engine_opts, &crate::quiet)?
            };
            (poi, lim, ws.provenance("asymptotic_limits"))
        }
    };

    Ok(LimitsSummary {
        poi,
        cl: opts.cl,
        qtilde: opts.qtilde,
        rule: opts.rule,
        blind: opts.blind,
        observed: lim.observed.and_then(finite_opt),
        expected: ExpectedLimits::from_array(lim.expected),
        provenance: prov,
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

    let (poi, sig, prov): (String, Significance, RunProvenance) = match model.into() {
        ModelRef::Binned(bm) => {
            let mut m = bm.model.clone();
            validate_and_apply_poi_bounds(&mut m, opts.r_min, None)?;
            let poi = m.poi.clone();
            let sig = significance_generic_typed(&m, &engine_opts, &crate::quiet)?;
            (poi, sig, bm.provenance("significance"))
        }
        ModelRef::Workspace(ws) => {
            let mut compiled = ws.compiled.clone();
            validate_and_apply_parametric_poi_bounds(&mut compiled.model, opts.r_min, None)?;
            let poi_idx = compiled
                .model
                .primary_poi()
                .map_err(CombineError::classify)?;
            let poi = compiled.model.names[poi_idx].clone();
            let sig = if compiled.has_multipdf() {
                let dm = DiscreteModel::from_compiled_typed(&compiled)?;
                significance_generic_typed(
                    &dm.with_strategy(EnvelopeStrategy::Auto),
                    &engine_opts,
                    &crate::quiet,
                )?
            } else {
                significance_generic_typed(&compiled.model, &engine_opts, &crate::quiet)?
            };
            (poi, sig, ws.provenance("significance"))
        }
    };

    Ok(SignificanceSummary {
        poi,
        significance: require_finite("significance", sig.significance)?,
        q0: require_finite("significance q0", sig.q0)?,
        best_r: require_finite("significance best_r", sig.best_r)?,
        pvalue: require_finite("significance pvalue", sig.pvalue)?,
        uncapped: sig.uncapped,
        expected: opts.expected,
        null_signal: sig.null_signal,
        provenance: prov,
    })
}

fn convert_bin_yields(diag: &Diagnostics, bins: &[BinYields]) -> Vec<BinYieldSummary> {
    diag.bins
        .iter()
        .enumerate()
        .map(|(i, name)| {
            let masked = diag.masked_bins.get(i).copied().unwrap_or(false);
            let y = &bins[i];
            let processes: BTreeMap<String, [Option<f64>; 2]> = y
                .processes
                .iter()
                .map(|(p, [v, e])| (p.clone(), finite_pair([*v, *e])))
                .collect();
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
                processes,
            }
        })
        .collect()
}

/// 6. Run `FitDiagnostics` (pre-fit, background-only, optional S+B, yields, and saturated $\chi^2$).
pub fn diagnostics(
    model: &BinnedModel,
    opts: &DiagnosticsConfig,
) -> Result<DiagnosticsSummary, CombineError> {
    let mut m = model.model.clone();
    validate_and_apply_poi_bounds(&mut m, opts.r_min, None)?;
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

    let masked_set: std::collections::HashSet<&str> = diag
        .bins
        .iter()
        .enumerate()
        .filter(|(i, _)| diag.masked_bins.get(*i).copied().unwrap_or(false))
        .map(|(_, b)| b.as_str())
        .collect();
    let n_masked_bins = masked_set.len();
    let n_unmasked_bins = diag.bins.len().saturating_sub(n_masked_bins);
    let saturated_chi2: Option<f64> = match zscore::zscores(&diag, "fit_b") {
        Ok(z) => {
            let sum: f64 = z
                .rows
                .iter()
                .filter(|r| !masked_set.contains(r.bin.as_str()))
                .map(|r| r.sat_chi2)
                .sum();
            finite_opt(sum)
        }
        Err(_) => None,
    };

    let prefit_bins = convert_bin_yields(&diag, &diag.prefit.bins);
    let fit_b = FitDiagEntry {
        converged: diag.fit_b.result.converged,
        nll: require_finite("diagnostics fit_b NLL", diag.fit_b.result.nll)?,
        edm: finite_opt(diag.fit_b.result.edm),
        parameters: extract_parameters(&diag.fit_b.result)?,
        bins: convert_bin_yields(&diag, &diag.fit_b.yields.bins),
        warnings: diag.fit_b.result.warnings.clone(),
    };
    let fit_s = match diag.fit_s.as_ref() {
        Some(fs) => Some(FitDiagEntry {
            converged: fs.result.converged,
            nll: require_finite("diagnostics fit_s NLL", fs.result.nll)?,
            edm: finite_opt(fs.result.edm),
            parameters: extract_parameters(&fs.result)?,
            bins: convert_bin_yields(&diag, &fs.yields.bins),
            warnings: fs.result.warnings.clone(),
        }),
        None => None,
    };

    let r_err_68 = match (diag.r_err_68_lo, diag.r_err_68_hi) {
        (Some(lo), Some(hi)) if lo.is_finite() && hi.is_finite() => Some([lo, hi]),
        _ => None,
    };
    let r_err_95 = match (diag.r_err_95_lo, diag.r_err_95_hi) {
        (Some(lo), Some(hi)) if lo.is_finite() && hi.is_finite() => Some([lo, hi]),
        _ => None,
    };

    let mut prov = model.provenance("diagnostics");
    if opts.toys > 0 {
        prov = prov
            .with_seed(opts.seed)
            .with_extra("toys", opts.toys.to_string());
    }

    Ok(DiagnosticsSummary {
        poi: m.poi,
        prefit_bins,
        fit_b,
        fit_s,
        r_err_68,
        r_err_95,
        saturated_chi2,
        n_unmasked_bins,
        n_masked_bins,
        provenance: prov,
    })
}

/// 7. Compute profile-likelihood nuisance impacts on the target POI.
pub fn impacts(model: &BinnedModel, opts: &ImpactsConfig) -> Result<ImpactsSummary, CombineError> {
    if !opts.r_min.is_finite() {
        return Err(CombineError::Schema("impacts: r_min must be finite".into()));
    }
    if let Some(es) = opts.expect_signal {
        if !es.is_finite() {
            return Err(CombineError::Schema(
                "impacts: expect_signal must be finite".into(),
            ));
        }
    }

    let mut m = model.model.clone();
    if let Some(poi_name) = &opts.poi {
        let Some(idx) = m.names.iter().position(|n| n == poi_name) else {
            return Err(CombineError::unknown_name("poi", poi_name));
        };
        m.poi = poi_name.clone();
        if let Some(pos) = m.pois.iter().position(|&p| p == idx) {
            m.pois.remove(pos);
        }
        m.pois.insert(0, idx);
    }
    for nuis in &opts.nuisances {
        if !m.names.iter().any(|n| n == nuis) {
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
        ModelRef::Binned(bm) => {
            let mut m = bm.model.clone();
            let poi_idx = match &opts.poi {
                Some(name) => m
                    .names
                    .iter()
                    .position(|n| n == name)
                    .ok_or_else(|| CombineError::unknown_name("poi", name))?,
                None => m.primary_poi(),
            };
            let poi_name = m.names[poi_idx].clone();

            // Establish finite scan bounds matching `hep-combine scan`.
            let (cur_lo, cur_hi) = m.bounds[poi_idx];
            let need_auto = opts.r_min.is_none() && !cur_lo.is_finite()
                || opts.r_max.is_none() && !cur_hi.is_finite();
            let (lo, hi) = if need_auto {
                let best = kernel_fit(&m, &[], None, &crate::quiet)?;
                let best_val = require_finite("profile_scan best_fit", best.point[poi_idx])?;
                let err = best
                    .names
                    .iter()
                    .position(|n| n == &poi_name)
                    .and_then(|i| best.errors.get(i).copied())
                    .filter(|e| e.is_finite() && *e > 0.0)
                    .unwrap_or(1.0);
                let auto_lo = if cur_lo.is_finite() {
                    cur_lo.max(best_val - 3.0 * err)
                } else {
                    best_val - 3.0 * err
                };
                let auto_hi = if cur_hi.is_finite() {
                    cur_hi.min(best_val + 3.0 * err)
                } else {
                    (best_val + 3.0 * err).max(auto_lo + 1.0)
                };
                (opts.r_min.unwrap_or(auto_lo), opts.r_max.unwrap_or(auto_hi))
            } else {
                (opts.r_min.unwrap_or(cur_lo), opts.r_max.unwrap_or(cur_hi))
            };
            if !lo.is_finite() || !hi.is_finite() || lo >= hi {
                return Err(CombineError::Schema(format!(
                    "profile_scan: scan bounds [{lo}, {hi}] must be finite with r_min < r_max"
                )));
            }
            m.bounds[poi_idx] = (lo, hi);
            m.initial[poi_idx] = m.initial[poi_idx].clamp(lo, hi);

            let md_opts = MultiDimOptions {
                algo: MultiDimAlgo::Grid,
                parameters: vec![poi_name.clone()],
                points: opts.points,
                align_edges: opts.align_edges,
                fast_scan: opts.fast_scan,
                ..MultiDimOptions::default()
            };
            let res = multi_dim_fit_typed(&m, &md_opts, &crate::quiet)?;

            let mut points: Vec<ScanPointSummary> = res
                .points
                .iter()
                .skip(1)
                .filter_map(|p| {
                    let x = p.poi_values.first().copied()?;
                    Some(ScanPointSummary {
                        poi_val: x,
                        nll: finite_opt(p.nll),
                        two_delta_nll: finite_opt(2.0 * p.delta_nll),
                        converged: p.converged,
                    })
                })
                .collect();
            points.sort_by(|a, b| a.poi_val.total_cmp(&b.poi_val));

            let raw_best_fit = res.best_poi_values.first().copied().ok_or_else(|| {
                CombineError::Numerical("profile_scan: missing best-fit POI value".into())
            })?;
            Ok(ScanSummary {
                poi: poi_name,
                best_fit: require_finite("profile_scan best_fit", raw_best_fit)?,
                best_nll: require_finite("profile_scan best_nll", res.best_nll)?,
                points,
                warnings: res.warnings,
                provenance: bm.provenance("profile_scan"),
            })
        }
        ModelRef::Workspace(ws) => {
            if opts.fast_scan {
                return Err(CombineError::Unsupported(
                    "profile_scan: fast_scan is not supported for workspace models".into(),
                ));
            }
            // `CLI-07`: dispatch RooMultiPdf workspaces through discrete profiling
            // (`profile_envelope_1d`) rather than silently freezing discrete PDF indices.
            if ws.has_multipdf() {
                let dm = DiscreteModel::from_compiled_typed(&ws.compiled)?;
                let poi_idx = match &opts.poi {
                    Some(name) => dm
                        .base
                        .index(name)
                        .ok_or_else(|| CombineError::unknown_name("poi", name))?,
                    None => dm.base.primary_poi().map_err(CombineError::classify)?,
                };
                let poi_name = dm.base.names[poi_idx].clone();
                let (b_lo, b_hi) = dm.base.bounds[poi_idx];
                let need_auto = opts.r_min.is_none() && !b_lo.is_finite()
                    || opts.r_max.is_none() && !b_hi.is_finite();
                let (lo, hi) = if need_auto {
                    let best = fit_discrete(&dm, &[], EnvelopeStrategy::Auto, &crate::quiet)
                        .map_err(CombineError::classify)?;
                    let best_val =
                        require_finite("profile_scan best_fit", best.best_fit.point[poi_idx])?;
                    (
                        opts.r_min.unwrap_or_else(|| {
                            if b_lo.is_finite() {
                                b_lo
                            } else {
                                best_val - 3.0
                            }
                        }),
                        opts.r_max.unwrap_or_else(|| {
                            if b_hi.is_finite() {
                                b_hi
                            } else {
                                best_val + 3.0
                            }
                        }),
                    )
                } else {
                    (opts.r_min.unwrap_or(b_lo), opts.r_max.unwrap_or(b_hi))
                };
                if !lo.is_finite() || !hi.is_finite() || lo >= hi {
                    return Err(CombineError::Schema(format!(
                        "profile_scan: scan bounds [{lo}, {hi}] must be finite with r_min < r_max"
                    )));
                }
                let grid = uniform_scan_grid(lo, hi, opts.points, opts.align_edges);
                let env = profile_envelope_1d(
                    &dm,
                    &poi_name,
                    &grid,
                    &[],
                    EnvelopeStrategy::Auto,
                    &crate::quiet,
                )
                .map_err(CombineError::classify)?;
                let best_nll = require_finite("profile_scan best_nll", env.best_fit.penalized_nll)?;
                let best_val = require_finite(
                    "profile_scan best_fit",
                    env.best_fit.best_fit.point[poi_idx],
                )?;
                let mut points: Vec<ScanPointSummary> = env
                    .points
                    .into_iter()
                    .map(|p| {
                        let td = finite_opt(p.delta_2nll);
                        ScanPointSummary {
                            poi_val: p.poi_val,
                            nll: td.and_then(|d| finite_opt(best_nll + 0.5 * d)),
                            two_delta_nll: td,
                            converged: td.is_some(),
                        }
                    })
                    .collect();
                points.sort_by(|a, b| a.poi_val.total_cmp(&b.poi_val));

                return Ok(ScanSummary {
                    poi: poi_name,
                    best_fit: best_val,
                    best_nll,
                    points,
                    warnings: env.warnings,
                    provenance: ws
                        .provenance("profile_scan")
                        .with_extra("discrete_profiling", "envelope"),
                });
            }

            let pm = &ws.compiled.model;
            let poi_idx = match &opts.poi {
                Some(name) => pm
                    .index(name)
                    .ok_or_else(|| CombineError::unknown_name("poi", name))?,
                None => pm.primary_poi().map_err(CombineError::classify)?,
            };
            let poi_name = pm.names[poi_idx].clone();
            let best =
                fit_parametric(pm, &[], None, &crate::quiet).map_err(CombineError::classify)?;
            let best_val = require_finite("profile_scan best_fit", best.point[poi_idx])?;
            let best_nll = require_finite("profile_scan best_nll", best.nll)?;
            let (b_lo, b_hi) = pm.bounds[poi_idx];
            let lo = opts.r_min.unwrap_or_else(|| {
                if b_lo.is_finite() {
                    b_lo
                } else {
                    best_val - 3.0
                }
            });
            let hi = opts.r_max.unwrap_or_else(|| {
                if b_hi.is_finite() {
                    b_hi
                } else {
                    best_val + 3.0
                }
            });
            if !lo.is_finite() || !hi.is_finite() || lo >= hi {
                return Err(CombineError::Schema(format!(
                    "profile_scan: scan bounds [{lo}, {hi}] must be finite with r_min < r_max"
                )));
            }
            let grid = uniform_scan_grid(lo, hi, opts.points, opts.align_edges);
            let raw = profile_nll_1d_parametric(pm, &poi_name, &grid, &[], &crate::quiet)
                .map_err(CombineError::classify)?;
            let points = raw
                .into_iter()
                .map(|(x, td, conv)| {
                    let td_opt = finite_opt(td);
                    ScanPointSummary {
                        poi_val: x,
                        nll: td_opt.and_then(|d| finite_opt(best_nll + 0.5 * d)),
                        two_delta_nll: td_opt,
                        converged: conv,
                    }
                })
                .collect();

            Ok(ScanSummary {
                poi: poi_name,
                best_fit: best_val,
                best_nll,
                points,
                warnings: best.warnings,
                provenance: ws.provenance("profile_scan"),
            })
        }
    }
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
    let poi_idx = match &opts.poi {
        Some(name) => dm
            .base
            .index(name)
            .ok_or_else(|| CombineError::unknown_name("poi", name))?,
        None => dm.base.primary_poi().map_err(CombineError::classify)?,
    };
    let poi_name = dm.base.names[poi_idx].clone();

    let mut fixed = Vec::with_capacity(opts.fixed.len());
    for (name, &val) in &opts.fixed {
        if !val.is_finite() {
            return Err(CombineError::Schema(format!(
                "fixed parameter '{name}' value must be finite"
            )));
        }
        if dm.base.index(name).is_none() {
            return Err(CombineError::unknown_name("parameter", name));
        }
        fixed.push((name.clone(), val));
    }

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
            let (lo_b, hi_b) = dm.base.bounds.get(poi_idx).copied().unwrap_or((0.0, 5.0));
            let lo = opts
                .min_val
                .unwrap_or_else(|| if lo_b.is_finite() { lo_b } else { -2.0 });
            let hi = opts
                .max_val
                .unwrap_or_else(|| if hi_b.is_finite() { hi_b } else { 5.0 });
            if !lo.is_finite() || !hi.is_finite() || lo >= hi {
                return Err(CombineError::Schema(format!(
                    "envelope_scan: invalid scan range [{lo}, {hi}]"
                )));
            }
            let k = opts.n_points.max(2);
            (0..k)
                .map(|i| lo + (hi - lo) * (i as f64) / ((k - 1) as f64))
                .collect()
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
        interval_68: env
            .interval_68
            .and_then(|(a, b)| (a.is_finite() && b.is_finite()).then_some([a, b])),
        interval_95: env
            .interval_95
            .and_then(|(a, b)| (a.is_finite() && b.is_finite()).then_some([a, b])),
        resolved_strategy: resolved,
        bma_is_exact: env.bma_is_exact,
        combo_labels: env.combo_labels,
        points,
        warnings: env.warnings,
        provenance: prov,
    })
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

    let summary = match opts.algorithm {
        ApiGofAlgorithm::Saturated => {
            crate::combine_cli::saturated_gof(&model.model, opts.toys, opts.seed, opts.mass)
                .map_err(CombineError::classify)?
        }
        ApiGofAlgorithm::Ks | ApiGofAlgorithm::Ad => {
            let algo = match opts.algorithm {
                ApiGofAlgorithm::Ks => GofAlgorithm::KolmogorovSmirnov,
                ApiGofAlgorithm::Ad => GofAlgorithm::AndersonDarling,
                ApiGofAlgorithm::Saturated => unreachable!(),
            };
            let extra_opts = GofExtraOptions {
                n_toys: opts.toys,
                seed: opts.seed,
                toy_mode: opts.toy_mode.to_engine(),
                fixed_r: opts.fixed_r,
                fit_toys: true,
                mass: opts.mass,
            };
            let extra = run_gof_extra(&model.model, algo, &extra_opts, &crate::quiet)
                .map_err(CombineError::classify)?;
            extra.to_gof_summary()
        }
    };

    let quantiles = summary.quantiles.and_then(|q| {
        if q.q025.is_finite()
            && q.q16.is_finite()
            && q.q50.is_finite()
            && q.q84.is_finite()
            && q.q975.is_finite()
        {
            Some(GofQuantilesSummary {
                q025: q.q025,
                q16: q.q16,
                q50: q.q50,
                q84: q.q84,
                q975: q.q975,
            })
        } else {
            None
        }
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
    let mut signals = std::collections::HashSet::new();
    for (c, (_, proc_name)) in model.cells.iter().enumerate() {
        if model.is_signal.get(c).copied().unwrap_or(false) {
            signals.insert(proc_name.clone());
        }
    }
    let mut proc_id_map: std::collections::HashMap<String, i64> = std::collections::HashMap::new();
    let mut next_sig: i64 = 0;
    let mut next_bkg: i64 = 1;
    let mut process_ids = Vec::with_capacity(model.cells.len());
    for (_, proc_name) in &model.cells {
        let id = *proc_id_map.entry(proc_name.clone()).or_insert_with(|| {
            if signals.contains(proc_name) {
                let v = next_sig;
                next_sig -= 1;
                v
            } else {
                let v = next_bkg;
                next_bkg += 1;
                v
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
        shape_rename_map: std::collections::HashMap::new(),
        param_rename_map: std::collections::HashMap::new(),
        flipped_shapes: std::collections::HashSet::new(),
        shape_opt_asym: std::collections::HashMap::new(),
        process_ids,
        flat_params: Vec::new(),
        nofloat: std::collections::HashSet::new(),
        edits_applied: false,
    }
}

/// Load a binned HistFactory HS3 `v0.2` JSON string into a [`BinnedModel`] with SHA-256 provenance.
pub fn load_binned_hs3_json(json_str: &str) -> Result<BinnedModel, CombineError> {
    let sha = sha256_hex(json_str.as_bytes());
    let model = import_model_from_hs3_json_typed(json_str)?;
    let card = synthetic_datacard_for_hs3("<inline.hs3.json>", &model);
    Ok(BinnedModel::from_parts(
        card,
        model,
        Some("<inline.hs3.json>".to_string()),
        Some(sha),
        "125",
    ))
}

/// Load a binned HistFactory HS3 `v0.2` JSON file from `path` into a [`BinnedModel`] with SHA-256
/// provenance.
pub fn load_binned_hs3(path: impl AsRef<Path>) -> Result<BinnedModel, CombineError> {
    let path_ref = path.as_ref();
    let path_str = path_ref.display().to_string();
    let text =
        std::fs::read_to_string(path_ref).map_err(|e| CombineError::io_with_path(&path_str, e))?;
    let sha = sha256_hex(text.as_bytes());
    let model = import_model_from_hs3_json_typed(&text)?;
    let card = synthetic_datacard_for_hs3(&path_str, &model);
    Ok(BinnedModel::from_parts(
        card,
        model,
        Some(path_str),
        Some(sha),
        "125",
    ))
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
    if let Some(raw) = &base_model.raw_card {
        crate::signal_grid::validate_card_auto_mc_stats_for_signal_grid(
            raw,
            base_model.inner(),
            None,
        )?;
    }
    crate::signal_grid::validate_card_auto_mc_stats_for_signal_grid(
        &base_model.card,
        base_model.inner(),
        None,
    )?;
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
        if !model.inner().names.iter().any(|n| n == name) {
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
