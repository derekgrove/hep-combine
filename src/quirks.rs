//! Centralized CMS Combine quirk registry (`--quirks strict|safe|list`) and Boost-compatible
//! table-driven option parser with unambiguous long-option prefix matching (`EXT-11`, `EXT-18`).

use std::collections::HashSet;
use std::fmt;
use std::sync::Mutex;

// ============================================================================
// 1. Combine Quirk Registry (`EXT-11`, `--quirks strict|safe|list`)
// ============================================================================

/// Controls whether `hep-combine combine` reproduces documented CMS Combine statistical quirks
/// (`Strict`, the default for drop-in parity) or uses statistically exact native behavior (`Safe`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum QuirkMode {
    /// Reproduce documented CMS Combine quirks (default in `hep-combine combine`), emitting a
    /// standardized single-line `[quirk Qxxx]` notice to `stderr` whenever a quirk triggers.
    #[default]
    Strict,
    /// Use statistically exact / native `hep-combine` behavior instead of reproducing Combine quirks.
    Safe,
}

impl QuirkMode {
    /// Canonical lowercase label for this mode.
    pub fn as_str(self) -> &'static str {
        match self {
            QuirkMode::Strict => "strict",
            QuirkMode::Safe => "safe",
        }
    }
}

/// Parsed argument to `--quirks <strict|safe|list>`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum QuirkCliAction {
    /// Run with the requested quirk compatibility mode.
    Mode(QuirkMode),
    /// Print the full quirk registry table and exit 0.
    List,
}

impl QuirkCliAction {
    /// Parse `--quirks` value (`strict`, `safe`, or `list`, case-insensitive).
    pub fn parse(raw: &str) -> Result<Self, String> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "strict" => Ok(QuirkCliAction::Mode(QuirkMode::Strict)),
            "safe" => Ok(QuirkCliAction::Mode(QuirkMode::Safe)),
            "list" => Ok(QuirkCliAction::List),
            _ => Err(format!("--quirks {raw}: expected strict, safe, or list")),
        }
    }
}

/// Metadata describing one documented CMS Combine statistical or workflow quirk.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct QuirkDef {
    /// Stable quirk identifier (e.g. `"Q003"`, `"Q012"`).
    pub id: &'static str,
    /// Concise human-readable title.
    pub title: &'static str,
    /// CMS Combine version(s) and source site checked against.
    pub combine_version: &'static str,
    /// Behavior reproduced under `--quirks strict` (default in `hep-combine combine`).
    pub strict_behavior: &'static str,
    /// Statistically exact / native behavior under `--quirks safe`.
    pub safe_behavior: &'static str,
}

/// Centralized registry of all 7 documented CMS Combine quirks (`06_EXTERNAL_META_REVIEW.md` §7.6).
pub const REGISTRY: &[QuirkDef] = &[
    QuirkDef {
        id: "Q003",
        title: "AsymptoticLimits --rule Pmu negative quantile branch",
        combine_version: "v10.3.1 / v11.1.0 (AsymptoticLimits.cc:467)",
        strict_behavior: "squares negative s_q, yielding a positive -2sigma expected limit at 95% CL",
        safe_behavior: "returns exact 0.0 (or left-side crossing when mu0 != 0) whenever s_q <= 0",
    },
    QuirkDef {
        id: "Q004",
        title: "[nofloat] nuisance attribute in fits",
        combine_version: "v10.3.1 / v11.1.0 (ModelTools.py / HybridNew.cc)",
        strict_behavior: "floats [nofloat] nuisances in fits (pinned only in LHC HybridNew)",
        safe_behavior: "freezes [nofloat] nuisances in fits and explicitly reports [nofloat] status",
    },
    QuirkDef {
        id: "Q005",
        title: "lnU / shapeU membership in allConstrainedNuisances",
        combine_version: "v10.3.1 / v11.1.0 (Combine.cc)",
        strict_behavior: "includes flat lnU/shapeU nuisances in allConstrainedNuisances",
        safe_behavior: "excludes flat unconstrained lnU/shapeU nuisances from allConstrainedNuisances",
    },
    QuirkDef {
        id: "Q006",
        title: "Disjoint 68% interval lower crossing in MultiDimFit --algo singles",
        combine_version: "v10.3.1 / v11.1.0 (MultiDimFit.cc)",
        strict_behavior: "reports nearest lower crossing when 68% confidence set is disjoint",
        safe_behavior: "reports outermost lower crossing with explicit disjoint-interval notice",
    },
    QuirkDef {
        id: "Q007",
        title: "Discrete-profiling RooMultiPdf penalty parameter count",
        combine_version: "v10.3.1 / v11.1.0 (CachingMultiPdf.cc:31-35)",
        strict_behavior: "counts construction-time non-constant parameters (fit-time frozen params still carry 0.5 penalty)",
        safe_behavior: "counts fit-time active free parameters (frozen params carry 0 penalty) and reports discrepancy",
    },
    QuirkDef {
        id: "Q008",
        title: "GoodnessOfFit -t N default toy signal strength r = 0",
        combine_version: "v10.3.1 / v11.1.0 (GoodnessOfFit.cc)",
        strict_behavior: "generates toys at r = 0 when --expectSignal is omitted",
        safe_behavior: "explicitly documents r = 0 default and honors --expectSignal",
    },
    QuirkDef {
        id: "Q012",
        title: "MultiDimFit --floatOtherPOIs 1 degrees of freedom",
        combine_version: "v10.3.1 / v11.1.0 (MultiDimFit.cc:1130)",
        strict_behavior: "uses dof = K + nOtherFloatingPOI in chi2 p-values and contours",
        safe_behavior: "uses statistically exact profile-likelihood dof = K",
    },
];

/// Look up a quirk definition in [`REGISTRY`] by its stable ID (e.g. `"Q003"`).
pub fn find_quirk(id: &str) -> Option<&'static QuirkDef> {
    REGISTRY.iter().find(|q| q.id == id)
}

/// Format the standardized single-line quirk notice for `id` in `mode`.
pub fn format_quirk_notice(id: &str, mode: QuirkMode) -> Option<String> {
    let q = find_quirk(id)?;
    Some(match mode {
        QuirkMode::Strict => format!(
            "[quirk {}] {}: {} (Combine {}; pass --quirks safe for exact behavior: {})",
            q.id, q.title, q.strict_behavior, q.combine_version, q.safe_behavior
        ),
        QuirkMode::Safe => format!("[quirk {} (safe)] {}: {}", q.id, q.title, q.safe_behavior),
    })
}

/// Render the full quirk registry table printed by `--quirks list` and `hep-combine quirks`.
pub fn format_registry_table() -> String {
    let mut out = String::new();
    out.push_str("CMS Combine Quirk Registry (`hep-combine combine --quirks strict|safe|list`)\n");
    out.push_str("Default in `hep-combine combine`: strict (reproduces Combine and emits `[quirk Qxxx]` notices).\n");
    out.push_str(
        "Native `hep-combine <command>` subcommands always use statistically exact behavior.\n\n",
    );
    out.push_str(&format!(
        "{:<6} {:<44} {}\n",
        "ID", "Combine Version Checked", "Title"
    ));
    out.push_str(&"-".repeat(100));
    out.push('\n');
    for q in REGISTRY {
        out.push_str(&format!(
            "{:<6} {:<44} {}\n",
            q.id, q.combine_version, q.title
        ));
        out.push_str(&format!("       strict: {}\n", q.strict_behavior));
        out.push_str(&format!("       safe:   {}\n", q.safe_behavior));
    }
    out
}

/// Per-invocation quirk tracker that prints standardized, deduplicated `[quirk Qxxx]` lines to
/// `stderr` so logs stay crisp even when a quirk site executes inside a loop or multiple branches.
#[derive(Debug)]
pub struct QuirkTracker {
    mode: QuirkMode,
    emitted: Mutex<HashSet<String>>,
}

impl Default for QuirkTracker {
    fn default() -> Self {
        Self::new(QuirkMode::Strict)
    }
}

impl QuirkTracker {
    /// Create a new tracker configured for `mode`.
    pub fn new(mode: QuirkMode) -> Self {
        Self {
            mode,
            emitted: Mutex::new(HashSet::new()),
        }
    }

    /// Active quirk compatibility mode.
    pub fn mode(&self) -> QuirkMode {
        self.mode
    }

    /// Returns `true` when reproducing Combine quirks (`--quirks strict`, the default).
    pub fn is_strict(&self) -> bool {
        self.mode == QuirkMode::Strict
    }

    /// Returns `true` when using statistically exact behavior (`--quirks safe`).
    pub fn is_safe(&self) -> bool {
        self.mode == QuirkMode::Safe
    }

    /// Emit the standardized single-line `[quirk Qxxx]` notice for `id` to `stderr`, deduplicated
    /// per invocation. Returns `true` if the notice was printed on this call.
    pub fn emit(&self, id: &str) -> bool {
        let Some(line) = format_quirk_notice(id, self.mode) else {
            return false;
        };
        if !self.mark_emitted(id) {
            return false;
        }
        eprintln!("{line}");
        true
    }

    /// Emit a standardized single-line quirk notice with an invocation-specific detail suffix
    /// (deduplicated per `id` per invocation). Returns `true` if printed on this call.
    pub fn emit_with_detail(&self, id: &str, detail: &str) -> bool {
        let Some(q) = find_quirk(id) else {
            return false;
        };
        if !self.mark_emitted(id) {
            return false;
        }
        match self.mode {
            QuirkMode::Strict => {
                eprintln!(
                    "[quirk {}] {}: {detail} (pass --quirks safe for exact behavior)",
                    q.id, q.title
                );
            }
            QuirkMode::Safe => {
                eprintln!("[quirk {} (safe)] {}: {detail}", q.id, q.title);
            }
        }
        true
    }

    /// Return all quirk IDs emitted so far in sorted order (useful for unit tests and telemetry).
    pub fn emitted_ids(&self) -> Vec<String> {
        let mut ids: Vec<String> = self
            .emitted
            .lock()
            .map(|g| g.iter().cloned().collect())
            .unwrap_or_default();
        ids.sort();
        ids
    }

    fn mark_emitted(&self, id: &str) -> bool {
        match self.emitted.lock() {
            Ok(mut guard) => guard.insert(id.to_string()),
            Err(_) => false,
        }
    }
}

// ============================================================================
// 2. Boost `program_options` Table-Driven Option Parser & Prefix Matcher (`EXT-18`)
// ============================================================================

/// Arity and parsing semantics of a CMS Combine front-end option.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OptionKind {
    /// Zero-token boolean switch (e.g. `--saveToys`, `--pvalue`, `--useMinos`, `--initFromBonly`).
    Flag,
    /// Boolean value option (`value<bool>` in Combine: `0|1|true|false|yes|no|on|off`).
    BoolArg,
    /// Single-valued option (`--name`, `--mass`, `--rMin`, `--cl`, ...).
    Value,
    /// Repeatable valued option (`--X-rtd`, `--PO`, `--grid`, `--cminFallbackAlgo`, ...).
    MultiValue,
}

/// Specification of a single CMS Combine command-line option in the table-driven front end.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CombineOptionSpec {
    /// Canonical long flag WITH leading `--` (e.g. `"--name"`, `"--rMin"`).
    pub long: &'static str,
    /// Optional short flag WITH leading `-` (e.g. `Some("-n")`).
    pub short: Option<&'static str>,
    /// Option arity / Boost kind.
    pub kind: OptionKind,
    /// Placeholder argument name for `-h` help formatting (empty for `Flag`).
    pub value_name: &'static str,
    /// Method scope: empty `&[]` means global (available in all methods); non-empty lists the
    /// canonical Combine method names where this option applies.
    pub methods: &'static [&'static str],
    /// Short one-line help description for dynamic `-h` / `--help`.
    pub help: &'static str,
    /// Exact-only aliases (checked only on exact match so they never cause prefix ambiguity).
    pub aliases: &'static [&'static str],
}

impl CombineOptionSpec {
    /// Whether this option applies to `method` (`None` = global options only).
    pub fn applies_to(&self, method: Option<&str>) -> bool {
        if self.methods.is_empty() {
            return true;
        }
        match method {
            Some(m) => self.methods.contains(&m),
            None => false,
        }
    }

    /// Whether this option takes a separate/inline value token in the command line.
    pub fn takes_value(&self) -> bool {
        !matches!(self.kind, OptionKind::Flag)
    }

    /// Whether this option may be repeated on the same command line.
    pub fn is_repeatable(&self) -> bool {
        matches!(self.kind, OptionKind::MultiValue)
    }
}

/// Errors produced by Boost-compatible long-option prefix resolution.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PrefixError {
    /// Option did not match any known entry in the option table.
    Unknown(String),
    /// Prefix matched two or more distinct options in the table.
    Ambiguous {
        prefix: String,
        candidates: Vec<&'static str>,
    },
}

impl fmt::Display for PrefixError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            PrefixError::Unknown(opt) => {
                write!(f, "{opt}: not supported; stopping rather than ignoring it")
            }
            PrefixError::Ambiguous { prefix, candidates } => {
                write!(
                    f,
                    "option '{prefix}' is ambiguous; possible matches: {}",
                    candidates.join(", ")
                )
            }
        }
    }
}

/// Canonical CMS Combine statistical method names supported by `hep-combine combine`.
pub const CANONICAL_METHODS: &[&str] = &[
    "AsymptoticLimits",
    "Significance",
    "FitDiagnostics",
    "MultiDimFit",
    "GoodnessOfFit",
    "HybridNew",
    "FeldmanCousins",
    "GenerateOnly",
    "BayesianSimple",
    "BayesianToyMC",
    "MarkovChainMC",
    "ChannelCompatibilityCheck",
];

/// Map a method name (including legacy aliases `ProfileLikelihood` and `MaxLikelihoodFit`)
/// to its canonical Combine method name. Returns `None` for unknown methods.
pub fn canonical_method_name(method: &str) -> Option<&'static str> {
    match method {
        "ProfileLikelihood" => Some("Significance"),
        "MaxLikelihoodFit" => Some("FitDiagnostics"),
        other => CANONICAL_METHODS.iter().copied().find(|&m| m == other),
    }
}

/// Complete table of CMS Combine front-end options supported by `hep-combine combine`.
///
/// Drives Boost-compatible prefix resolution (`resolve_long_option`), repeatability checks,
/// short-flag mapping, and method-filtered `-h` / `--help` rendering.
pub const COMBINE_OPTIONS: &[CombineOptionSpec] = &[
    // --- Core / Global Options ---
    CombineOptionSpec {
        long: "--help",
        short: Some("-h"),
        kind: OptionKind::Flag,
        value_name: "",
        methods: &[],
        help: "Print option help (filtered by -M <method> when given) and exit",
        aliases: &[],
    },
    CombineOptionSpec {
        long: "--method",
        short: Some("-M"),
        kind: OptionKind::Value,
        value_name: "METHOD",
        methods: &[],
        help: "Statistical method (default: AsymptoticLimits)",
        aliases: &[],
    },
    CombineOptionSpec {
        long: "--datacard",
        short: Some("-d"),
        kind: OptionKind::Value,
        value_name: "FILE",
        methods: &[],
        help: "Datacard (.txt), pyhf/binned HS3 (.json), or workspace (.root/.toml/.json/.hs3)",
        aliases: &[],
    },
    CombineOptionSpec {
        long: "--workspaceName",
        short: Some("-w"),
        kind: OptionKind::Value,
        value_name: "NAME",
        methods: &[],
        help: "RooWorkspace key override for workspace inputs",
        aliases: &[],
    },
    CombineOptionSpec {
        long: "--dataset",
        short: Some("-D"),
        kind: OptionKind::Value,
        value_name: "NAME",
        methods: &[],
        help: "Dataset name override for workspace inputs",
        aliases: &[],
    },
    CombineOptionSpec {
        long: "--name",
        short: Some("-n"),
        kind: OptionKind::Value,
        value_name: "NAME",
        methods: &[],
        help: "Name tag embedded in output ROOT filenames (default: Test)",
        aliases: &[],
    },
    CombineOptionSpec {
        long: "--mass",
        short: Some("-m"),
        kind: OptionKind::Value,
        value_name: "MASS",
        methods: &[],
        help: "Mass value for $MASS substitution, filename mH tag, and mh branch (default: 120)",
        aliases: &[],
    },
    CombineOptionSpec {
        long: "--seed",
        short: Some("-s"),
        kind: OptionKind::Value,
        value_name: "SEED",
        methods: &[],
        help: "RNG seed (default: 123456; -1 draws a random system seed)",
        aliases: &[],
    },
    CombineOptionSpec {
        long: "--toys",
        short: Some("-t"),
        kind: OptionKind::Value,
        value_name: "N",
        methods: &[],
        help: "Number of toys (N > 0) or Asimov dataset (-1)",
        aliases: &[],
    },
    CombineOptionSpec {
        long: "--expectSignal",
        short: None,
        kind: OptionKind::Value,
        value_name: "R",
        methods: &[],
        help: "Signal strength for toy or Asimov dataset generation",
        aliases: &[],
    },
    CombineOptionSpec {
        long: "--toysFrequentist",
        short: None,
        kind: OptionKind::Flag,
        value_name: "",
        methods: &[],
        help: "Generate toys/Asimov from post-fit nuisances (frequentist mode; prefix --toysFreq)",
        aliases: &[],
    },
    CombineOptionSpec {
        long: "--toysNoSystematics",
        short: None,
        kind: OptionKind::Flag,
        value_name: "",
        methods: &[],
        help: "Generate toys without fluctuating constrained nuisance parameters",
        aliases: &[],
    },
    CombineOptionSpec {
        long: "--toysPriorPredictive",
        short: None,
        kind: OptionKind::Flag,
        value_name: "",
        methods: &[],
        help: "Generate toys by sampling nuisances from their priors",
        aliases: &[],
    },
    CombineOptionSpec {
        long: "--bypassFrequentistFit",
        short: None,
        kind: OptionKind::Flag,
        value_name: "",
        methods: &[],
        help: "Skip conditional nuisance fit when generating frequentist toys/Asimov",
        aliases: &[],
    },
    CombineOptionSpec {
        long: "--saveToys",
        short: None,
        kind: OptionKind::Flag,
        value_name: "",
        methods: &[],
        help: "Save generated toys in output ROOT (toys/toy_N) + sidecar JSON and include seed in filename",
        aliases: &[],
    },
    CombineOptionSpec {
        long: "--toysFile",
        short: None,
        kind: OptionKind::Value,
        value_name: "FILE",
        methods: &[],
        help: "Replay saved toy(s) from .toys.json or GenerateOnly .root file",
        aliases: &[],
    },
    CombineOptionSpec {
        long: "--pickToy",
        short: None,
        kind: OptionKind::Value,
        value_name: "K",
        methods: &[],
        help: "Select 1-based toy index K from --toysFile",
        aliases: &[],
    },
    CombineOptionSpec {
        long: "--cl",
        short: Some("-C"),
        kind: OptionKind::Value,
        value_name: "CL",
        methods: &[],
        help: "Confidence level in (0, 1) (default: 0.95)",
        aliases: &[],
    },
    CombineOptionSpec {
        long: "--rMin",
        short: None,
        kind: OptionKind::Value,
        value_name: "R",
        methods: &[],
        help: "Lower bound of primary POI r (negative values supported)",
        aliases: &[],
    },
    CombineOptionSpec {
        long: "--rMax",
        short: None,
        kind: OptionKind::Value,
        value_name: "R",
        methods: &[],
        help: "Upper bound of primary POI r",
        aliases: &[],
    },
    CombineOptionSpec {
        long: "--setParameters",
        short: None,
        kind: OptionKind::Value,
        value_name: "SPEC",
        methods: &[],
        help: "Set parameter values: a=1,rgx{b.*}=2 (strict bounds per Combine v10.5.1+)",
        aliases: &[],
    },
    CombineOptionSpec {
        long: "--setParameterRanges",
        short: None,
        kind: OptionKind::Value,
        value_name: "SPEC",
        methods: &[],
        help: "Set parameter ranges: a=0,2:rgx{b.*}=-1,1 (supports prop_bin*)",
        aliases: &[],
    },
    CombineOptionSpec {
        long: "--freezeParameters",
        short: None,
        kind: OptionKind::Value,
        value_name: "SPEC",
        methods: &[],
        help: "Freeze parameters (allConstrainedNuisances, rgx{}, var{}, prop_bin*, discrete indices)",
        aliases: &[],
    },
    CombineOptionSpec {
        long: "--floatParameters",
        short: None,
        kind: OptionKind::Value,
        value_name: "SPEC",
        methods: &[],
        help: "Float parameters (all, rgx{}, var{}, literal names)",
        aliases: &[],
    },
    CombineOptionSpec {
        long: "--freezeNuisanceGroups",
        short: None,
        kind: OptionKind::Value,
        value_name: "GROUPS",
        methods: &[],
        help: "Freeze named nuisance groups (supports ^grp complement and autoMCStats)",
        aliases: &[],
    },
    CombineOptionSpec {
        long: "--freezeWithAttributes",
        short: None,
        kind: OptionKind::Value,
        value_name: "ATTRS",
        methods: &[],
        help: "Freeze nuisances carrying specified datacard attributes",
        aliases: &[],
    },
    CombineOptionSpec {
        long: "--floatAllNuisances",
        short: None,
        kind: OptionKind::BoolArg,
        value_name: "0|1",
        methods: &[],
        help: "Float all constrained nuisances (0|1)",
        aliases: &[],
    },
    CombineOptionSpec {
        long: "--redefineSignalPOIs",
        short: None,
        kind: OptionKind::Value,
        value_name: "POIS",
        methods: &[],
        help: "Promote comma-separated parameter(s) to signal POIs",
        aliases: &[],
    },
    CombineOptionSpec {
        long: "--physicsModel",
        short: None,
        kind: OptionKind::Value,
        value_name: "MODEL",
        methods: &[],
        help: "Built-in Combine PhysicsModel (also via -P <model>)",
        aliases: &[],
    },
    CombineOptionSpec {
        long: "--physics-model-file",
        short: None,
        kind: OptionKind::Value,
        value_name: "FILE",
        methods: &[],
        help: "Declarative TOML/JSON PhysicsModel specification file",
        aliases: &[],
    },
    CombineOptionSpec {
        long: "--PO",
        short: None,
        kind: OptionKind::MultiValue,
        value_name: "OPT",
        methods: &[],
        help: "PhysicsModel option (repeatable, as text2workspace --PO)",
        aliases: &[],
    },
    CombineOptionSpec {
        long: "--channel-masks",
        short: None,
        kind: OptionKind::Flag,
        value_name: "",
        methods: &[],
        help: "Honor mask_<channel>=0|1 (and globs) in --setParameters",
        aliases: &["--channelMasks"],
    },
    CombineOptionSpec {
        long: "--saveWorkspace",
        short: None,
        kind: OptionKind::Flag,
        value_name: "",
        methods: &[],
        help: "Save companion workspace snapshot (.snapshot.json)",
        aliases: &[],
    },
    CombineOptionSpec {
        long: "--snapshotName",
        short: None,
        kind: OptionKind::Value,
        value_name: "NAME",
        methods: &[],
        help: "Workspace snapshot name to load or label",
        aliases: &[],
    },
    CombineOptionSpec {
        long: "--snapshotFile",
        short: None,
        kind: OptionKind::Value,
        value_name: "FILE",
        methods: &[],
        help: "Explicit path to a saved .snapshot.json file",
        aliases: &[],
    },
    CombineOptionSpec {
        long: "--overrideSnapshotMass",
        short: None,
        kind: OptionKind::Flag,
        value_name: "",
        methods: &[],
        help: "Keep CLI -m mass instead of the mass stored in the loaded snapshot",
        aliases: &[],
    },
    CombineOptionSpec {
        long: "--trackParameters",
        short: None,
        kind: OptionKind::Value,
        value_name: "SPEC",
        methods: &[],
        help: "Store trackedParam_* branches in the output limit TTree",
        aliases: &[],
    },
    CombineOptionSpec {
        long: "--trackErrors",
        short: None,
        kind: OptionKind::Value,
        value_name: "SPEC",
        methods: &[],
        help: "Store trackedError_* branches in the output limit TTree",
        aliases: &[],
    },
    CombineOptionSpec {
        long: "--keyword-value",
        short: None,
        kind: OptionKind::MultiValue,
        value_name: "KEY=VAL",
        methods: &[],
        help: "Substitute $KEY macros in datacard and append KEYVAL to output filename",
        aliases: &[],
    },
    CombineOptionSpec {
        long: "--X-rtd",
        short: None,
        kind: OptionKind::MultiValue,
        value_name: "NAME[=VAL]",
        methods: &[],
        help: "Runtime define (OPTIMIZE_BOUNDS, UNBOUND_GAUSSIANS, REMOVE_CONSTANT_ZERO_POINT, GENTLE_LEE, longName, ...)",
        aliases: &[],
    },
    CombineOptionSpec {
        long: "--X-assign-flatParam-prior",
        short: None,
        kind: OptionKind::Flag,
        value_name: "",
        methods: &[],
        help: "Assign uniform prior to bounded flatParam parameters",
        aliases: &[],
    },
    CombineOptionSpec {
        long: "--quirks",
        short: None,
        kind: OptionKind::Value,
        value_name: "MODE",
        methods: &[],
        help: "Combine quirk policy: strict (default), safe (statistically exact), or list",
        aliases: &[],
    },
    CombineOptionSpec {
        long: "--systematics",
        short: Some("-S"),
        kind: OptionKind::BoolArg,
        value_name: "0|1",
        methods: &[],
        help: "Include systematic uncertainties (0 freezes all constrained nuisances; default: 1)",
        aliases: &[],
    },
    CombineOptionSpec {
        long: "--combine-filenames",
        short: None,
        kind: OptionKind::Flag,
        value_name: "",
        methods: &[],
        help: "Write CMS Combine filenames (higgsCombine*.root / fitDiagnostics*.root) instead of hepCombine* / hepFitDiagnostics*",
        aliases: &["--combineFilenames", "--higgsCombineName"],
    },
    CombineOptionSpec {
        long: "--verbose",
        short: Some("-v"),
        kind: OptionKind::Value,
        value_name: "LEVEL",
        methods: &[],
        help: "Verbosity level (parsed for Combine parity)",
        aliases: &[],
    },
    // --- CascadeMinimizer / Ignored-with-validation Global Options ---
    CombineOptionSpec {
        long: "--cminDefaultMinimizerType",
        short: None,
        kind: OptionKind::Value,
        value_name: "TYPE",
        methods: &[],
        help: "Default minimizer type (Minuit, Minuit2, GSLMultiMin; validated for Combine parity)",
        aliases: &[],
    },
    CombineOptionSpec {
        long: "--cminDefaultMinimizerAlgo",
        short: None,
        kind: OptionKind::Value,
        value_name: "ALGO",
        methods: &[],
        help: "Default minimizer algorithm (validated for Combine parity)",
        aliases: &[],
    },
    CombineOptionSpec {
        long: "--cminDefaultMinimizerStrategy",
        short: None,
        kind: OptionKind::Value,
        value_name: "N",
        methods: &[],
        help: "Minimizer strategy integer (parsed for Combine parity)",
        aliases: &[],
    },
    CombineOptionSpec {
        long: "--cminDefaultMinimizerTolerance",
        short: None,
        kind: OptionKind::Value,
        value_name: "TOL",
        methods: &[],
        help: "Minimizer tolerance (default: 0.1)",
        aliases: &[],
    },
    CombineOptionSpec {
        long: "--cminFallbackAlgo",
        short: None,
        kind: OptionKind::MultiValue,
        value_name: "SPEC",
        methods: &[],
        help: "Fallback minimizer Type[,Algo],strategy[:tol] (repeatable; validated for parity)",
        aliases: &[],
    },
    CombineOptionSpec {
        long: "--cminDiscreteMinTol",
        short: None,
        kind: OptionKind::Value,
        value_name: "TOL",
        methods: &[],
        help: "Discrete-profiling minimization tolerance",
        aliases: &[],
    },
    CombineOptionSpec {
        long: "--cminPreScan",
        short: None,
        kind: OptionKind::Flag,
        value_name: "",
        methods: &[],
        help: "Minimizer pre-scan flag (accepted for Combine parity)",
        aliases: &[],
    },
    CombineOptionSpec {
        long: "--keepFailures",
        short: None,
        kind: OptionKind::Flag,
        value_name: "",
        methods: &[],
        help: "Keep failed fit points flag (accepted for Combine parity)",
        aliases: &[],
    },
    CombineOptionSpec {
        long: "--stepSize",
        short: None,
        kind: OptionKind::Value,
        value_name: "VAL",
        methods: &[],
        help: "Crossing search initial step size hint (fraction of error/range)",
        aliases: &[],
    },
    CombineOptionSpec {
        long: "--setRobustFitTolerance",
        short: None,
        kind: OptionKind::Value,
        value_name: "TOL",
        methods: &[],
        help: "Robust-fit crossing solver tolerance",
        aliases: &[],
    },
    CombineOptionSpec {
        long: "--setCrossingTolerance",
        short: None,
        kind: OptionKind::Value,
        value_name: "TOL",
        methods: &[],
        help: "Profile-likelihood interval crossing tolerance",
        aliases: &[],
    },
    CombineOptionSpec {
        long: "--minos",
        short: None,
        kind: OptionKind::Value,
        value_name: "MODE",
        methods: &["FitDiagnostics", "MultiDimFit"],
        help: "Profile-likelihood interval mode: none|poi|all (default: poi)",
        aliases: &[],
    },
    CombineOptionSpec {
        long: "--startFromPreFit",
        short: None,
        kind: OptionKind::BoolArg,
        value_name: "0|1",
        methods: &["FitDiagnostics", "MultiDimFit"],
        help: "Start fits/scans from pre-fit parameter defaults (0|1)",
        aliases: &[],
    },
    // --- AsymptoticLimits Options ---
    CombineOptionSpec {
        long: "--run",
        short: None,
        kind: OptionKind::Value,
        value_name: "MODE",
        methods: &["AsymptoticLimits"],
        help: "Which limits to compute: both|observed|expected|blind (default: both)",
        aliases: &[],
    },
    CombineOptionSpec {
        long: "--noFitAsimov",
        short: None,
        kind: OptionKind::Flag,
        value_name: "",
        methods: &["AsymptoticLimits"],
        help: "Generate expected-limit Asimov dataset at pre-fit nuisances",
        aliases: &[],
    },
    CombineOptionSpec {
        long: "--rAbsAcc",
        short: None,
        kind: OptionKind::Value,
        value_name: "ACC",
        methods: &["AsymptoticLimits", "HybridNew", "FeldmanCousins"],
        help: "Absolute accuracy on r (AsymptoticLimits: 0.0005, HybridNew/FC: 0.0)",
        aliases: &[],
    },
    CombineOptionSpec {
        long: "--rRelAcc",
        short: None,
        kind: OptionKind::Value,
        value_name: "ACC",
        methods: &["AsymptoticLimits", "HybridNew", "FeldmanCousins"],
        help: "Relative accuracy on r (AsymptoticLimits: 0.005, HybridNew: 0.05, FC: 0.01)",
        aliases: &[],
    },
    CombineOptionSpec {
        long: "--qtilde",
        short: None,
        kind: OptionKind::BoolArg,
        value_name: "0|1",
        methods: &["AsymptoticLimits"],
        help: "Use bounded LHC q_tilde_mu (1, default) or unbounded ATLAS q_mu (0)",
        aliases: &[],
    },
    CombineOptionSpec {
        long: "--rule",
        short: None,
        kind: OptionKind::Value,
        value_name: "RULE",
        methods: &["AsymptoticLimits", "HybridNew"],
        help: "Exclusion rule: CLs (default) or Pmu (CLsplusb refused; see quirk Q003)",
        aliases: &[],
    },
    CombineOptionSpec {
        long: "--signalStrengthForExpected",
        short: None,
        kind: OptionKind::Value,
        value_name: "R",
        methods: &["AsymptoticLimits"],
        help: "Signal strength injected in the expected-limit Asimov dataset (default: 0)",
        aliases: &[],
    },
    CombineOptionSpec {
        long: "--singlePoint",
        short: None,
        kind: OptionKind::Value,
        value_name: "R",
        methods: &["AsymptoticLimits", "HybridNew", "FeldmanCousins"],
        help: "Evaluate hypothesis test / CLs at a single signal strength R",
        aliases: &[],
    },
    CombineOptionSpec {
        long: "--getLimitFromGrid",
        short: None,
        kind: OptionKind::MultiValue,
        value_name: "FILE",
        methods: &["AsymptoticLimits"],
        help: "Interpolate asymptotic limits from saved single-point grid JSON file(s)",
        aliases: &[],
    },
    // --- Significance Options ---
    CombineOptionSpec {
        long: "--uncapped",
        short: None,
        kind: OptionKind::BoolArg,
        value_name: "0|1",
        methods: &["Significance"],
        help: "Signed significance allowing negative Z on deficits (0|1)",
        aliases: &[],
    },
    CombineOptionSpec {
        long: "--pvalue",
        short: None,
        kind: OptionKind::Flag,
        value_name: "",
        methods: &["Significance", "HybridNew"],
        help: "Report and store one-sided background p-value in the limit tree",
        aliases: &[],
    },
    CombineOptionSpec {
        long: "--signalForSignificance",
        short: None,
        kind: OptionKind::Value,
        value_name: "R",
        methods: &["Significance"],
        help: "Null-hypothesis signal strength mu0 tested against (default: 0)",
        aliases: &[],
    },
    CombineOptionSpec {
        long: "--useMinos",
        short: None,
        kind: OptionKind::Flag,
        value_name: "",
        methods: &["Significance"],
        help: "Zero-token switch matching Combine Significance.cc:67",
        aliases: &[],
    },
    // --- FitDiagnostics Options ---
    CombineOptionSpec {
        long: "--saveShapes",
        short: None,
        kind: OptionKind::Flag,
        value_name: "",
        methods: &["FitDiagnostics"],
        help: "Write pre-fit and post-fit shape histograms into hepFitDiagnostics*.root",
        aliases: &[],
    },
    CombineOptionSpec {
        long: "--saveWithUncertainties",
        short: None,
        kind: OptionKind::Flag,
        value_name: "",
        methods: &["FitDiagnostics"],
        help: "Propagate correlated nuisance uncertainties to saved shape histograms",
        aliases: &[],
    },
    CombineOptionSpec {
        long: "--numToysForShapes",
        short: None,
        kind: OptionKind::Value,
        value_name: "N",
        methods: &["FitDiagnostics"],
        help: "Number of toys for shape uncertainty propagation (default: 2000)",
        aliases: &[],
    },
    CombineOptionSpec {
        long: "--skipSBFit",
        short: None,
        kind: OptionKind::Flag,
        value_name: "",
        methods: &["FitDiagnostics"],
        help: "Skip the signal+background fit",
        aliases: &[],
    },
    CombineOptionSpec {
        long: "--skipBOnlyFit",
        short: None,
        kind: OptionKind::Flag,
        value_name: "",
        methods: &["FitDiagnostics"],
        help: "Skip the background-only fit",
        aliases: &[],
    },
    CombineOptionSpec {
        long: "--robustFit",
        short: None,
        kind: OptionKind::BoolArg,
        value_name: "0|1",
        methods: &["FitDiagnostics", "MultiDimFit"],
        help: "Search profile-likelihood crossings directly for POI uncertainties (0|1)",
        aliases: &[],
    },
    CombineOptionSpec {
        long: "--robustHesse",
        short: None,
        kind: OptionKind::BoolArg,
        value_name: "0|1",
        methods: &["FitDiagnostics"],
        help: "Compute robust Hessian covariance matrix (0|1)",
        aliases: &[],
    },
    CombineOptionSpec {
        long: "--robustHesseSave",
        short: None,
        kind: OptionKind::Value,
        value_name: "FILE",
        methods: &["FitDiagnostics"],
        help: "Save robust Hessian result JSON to FILE",
        aliases: &[],
    },
    CombineOptionSpec {
        long: "--robustHesseLoad",
        short: None,
        kind: OptionKind::Value,
        value_name: "FILE",
        methods: &["FitDiagnostics"],
        help: "Load robust Hessian covariance JSON from FILE instead of recomputing",
        aliases: &[],
    },
    CombineOptionSpec {
        long: "--do95",
        short: None,
        kind: OptionKind::BoolArg,
        value_name: "0|1",
        methods: &["FitDiagnostics", "MultiDimFit"],
        help: "Also compute 95% CL profile-likelihood intervals (0|1)",
        aliases: &[],
    },
    CombineOptionSpec {
        long: "--saveNormalizations",
        short: None,
        kind: OptionKind::Flag,
        value_name: "",
        methods: &["FitDiagnostics"],
        help: "Accept Combine --saveNormalizations (notes RooArgSet omission on stderr)",
        aliases: &[],
    },
    CombineOptionSpec {
        long: "--savePredictionsPerToy",
        short: None,
        kind: OptionKind::Flag,
        value_name: "",
        methods: &["FitDiagnostics"],
        help: "Save per-toy yield predictions",
        aliases: &[],
    },
    CombineOptionSpec {
        long: "--initFromBonly",
        short: None,
        kind: OptionKind::Flag,
        value_name: "",
        methods: &["FitDiagnostics"],
        help: "Initialize the S+B fit from the B-only fit minimum",
        aliases: &[],
    },
    CombineOptionSpec {
        long: "--deepest",
        short: None,
        kind: OptionKind::Flag,
        value_name: "",
        methods: &["FitDiagnostics"],
        help: "hep-combine extension: multi-start search for deepest global minimum",
        aliases: &[],
    },
    CombineOptionSpec {
        long: "--runawayScan",
        short: None,
        kind: OptionKind::Flag,
        value_name: "",
        methods: &["FitDiagnostics"],
        help: "hep-combine extension: opt-in scan for deeper autoMCStats runaway background-only minima",
        aliases: &[],
    },
    CombineOptionSpec {
        long: "--noRunawayScan",
        short: None,
        kind: OptionKind::Flag,
        value_name: "",
        methods: &["FitDiagnostics"],
        help: "hep-combine extension: disable runaway-minimum diagnostic scan (already off by default)",
        aliases: &[],
    },
    // --- MultiDimFit Options ---
    CombineOptionSpec {
        long: "--algo",
        short: None,
        kind: OptionKind::Value,
        value_name: "ALGO",
        methods: &["MultiDimFit"],
        help: "Algorithm: none|singles|grid|cross|contour2d|random|fixed|fromfile|impact|mus",
        aliases: &[],
    },
    CombineOptionSpec {
        long: "--parameters",
        short: Some("-P"),
        kind: OptionKind::MultiValue,
        value_name: "POI",
        methods: &["MultiDimFit"],
        help: "POI(s) to scan or fit (repeatable or comma-separated)",
        aliases: &[],
    },
    CombineOptionSpec {
        long: "--points",
        short: None,
        kind: OptionKind::Value,
        value_name: "N",
        methods: &["MultiDimFit", "FeldmanCousins"],
        help: "Number of scan points (MultiDimFit default: 50; FeldmanCousins default: 21)",
        aliases: &[],
    },
    CombineOptionSpec {
        long: "--gridPoints",
        short: None,
        kind: OptionKind::Value,
        value_name: "N1,N2",
        methods: &["MultiDimFit"],
        help: "Explicit per-axis point counts for multi-D grid scans",
        aliases: &[],
    },
    CombineOptionSpec {
        long: "--alignEdges",
        short: None,
        kind: OptionKind::BoolArg,
        value_name: "0|1",
        methods: &["MultiDimFit"],
        help: "Place grid points directly on [min, max] edges (0|1)",
        aliases: &[],
    },
    CombineOptionSpec {
        long: "--squareDistPoiStep",
        short: None,
        kind: OptionKind::Flag,
        value_name: "",
        methods: &["MultiDimFit"],
        help: "Use quadratic point spacing denser near the best fit",
        aliases: &[],
    },
    CombineOptionSpec {
        long: "--firstPoint",
        short: None,
        kind: OptionKind::Value,
        value_name: "N",
        methods: &["MultiDimFit"],
        help: "0-based inclusive start index for sliced grid evaluation",
        aliases: &[],
    },
    CombineOptionSpec {
        long: "--lastPoint",
        short: None,
        kind: OptionKind::Value,
        value_name: "M",
        methods: &["MultiDimFit"],
        help: "0-based inclusive end index for sliced grid evaluation",
        aliases: &[],
    },
    CombineOptionSpec {
        long: "--floatOtherPOIs",
        short: None,
        kind: OptionKind::BoolArg,
        value_name: "0|1",
        methods: &["MultiDimFit"],
        help: "Float unselected model POIs during scan (0|1; see quirk Q012)",
        aliases: &[],
    },
    CombineOptionSpec {
        long: "--fastScan",
        short: None,
        kind: OptionKind::Flag,
        value_name: "",
        methods: &["MultiDimFit"],
        help: "Hold nuisances fixed at global best fit without re-profiling at each point",
        aliases: &[],
    },
    CombineOptionSpec {
        long: "--skipInitialFit",
        short: None,
        kind: OptionKind::Flag,
        value_name: "",
        methods: &["MultiDimFit"],
        help: "Skip initial global fit and reference deltaNLL to model initial values",
        aliases: &[],
    },
    CombineOptionSpec {
        long: "--fixedPointPOIs",
        short: None,
        kind: OptionKind::Value,
        value_name: "SPEC",
        methods: &["MultiDimFit"],
        help: "POI coordinates for --algo fixed (p1=v1,p2=v2)",
        aliases: &[],
    },
    CombineOptionSpec {
        long: "--fromfile",
        short: None,
        kind: OptionKind::Value,
        value_name: "FILE",
        methods: &["MultiDimFit"],
        help: "CSV coordinate file for --algo fromfile",
        aliases: &["--fromFile"],
    },
    CombineOptionSpec {
        long: "--autoBoundsPOIs",
        short: None,
        kind: OptionKind::Value,
        value_name: "POIS",
        methods: &["MultiDimFit"],
        help: "Auto-expand lower/upper bounds for POIs fitted near a boundary",
        aliases: &[],
    },
    CombineOptionSpec {
        long: "--autoMaxPOIs",
        short: None,
        kind: OptionKind::Value,
        value_name: "POIS",
        methods: &["MultiDimFit"],
        help: "Auto-expand upper bound for POIs fitted near the upper boundary",
        aliases: &[],
    },
    CombineOptionSpec {
        long: "--saveNLL",
        short: None,
        kind: OptionKind::Flag,
        value_name: "",
        methods: &["MultiDimFit", "FitDiagnostics"],
        help: "Store nll and nll0 branches in output limit TTree",
        aliases: &[],
    },
    CombineOptionSpec {
        long: "--saveInactivePOI",
        short: None,
        kind: OptionKind::BoolArg,
        value_name: "0|1",
        methods: &["MultiDimFit"],
        help: "Save inactive model POI branches into the output limit TTree (0|1)",
        aliases: &[],
    },
    CombineOptionSpec {
        long: "--saveSpecifiedNuis",
        short: None,
        kind: OptionKind::MultiValue,
        value_name: "LIST",
        methods: &["MultiDimFit"],
        help: "Save specified nuisance parameter branch(es) directly into the limit TTree",
        aliases: &[],
    },
    CombineOptionSpec {
        long: "--saveSpecifiedFunc",
        short: None,
        kind: OptionKind::MultiValue,
        value_name: "LIST",
        methods: &["MultiDimFit"],
        help: "Save specified formula/function branch(es) directly into the limit TTree",
        aliases: &[],
    },
    CombineOptionSpec {
        long: "--saveSpecifiedIndex",
        short: None,
        kind: OptionKind::MultiValue,
        value_name: "LIST",
        methods: &["MultiDimFit"],
        help: "Save specified discrete index branch(es) directly into the limit TTree",
        aliases: &[],
    },
    // --- GoodnessOfFit Options ---
    CombineOptionSpec {
        long: "--algorithm",
        short: None,
        kind: OptionKind::Value,
        value_name: "ALGO",
        methods: &["GoodnessOfFit"],
        help: "GoF test statistic: saturated|KS|AD (prefix --algo accepted)",
        aliases: &[],
    },
    CombineOptionSpec {
        long: "--fixedSignalStrength",
        short: None,
        kind: OptionKind::Value,
        value_name: "R",
        methods: &["GoodnessOfFit", "ChannelCompatibilityCheck"],
        help: "Hold signal strength r fixed during GoF / CCC fits",
        aliases: &[],
    },
    // --- HybridNew / FeldmanCousins Options ---
    CombineOptionSpec {
        long: "--LHCmode",
        short: None,
        kind: OptionKind::Value,
        value_name: "MODE",
        methods: &["HybridNew"],
        help: "Preset mode: LHC-limits|LHC-significance|LHC-feldman-cousins",
        aliases: &[],
    },
    CombineOptionSpec {
        long: "--testStat",
        short: None,
        kind: OptionKind::Value,
        value_name: "STAT",
        methods: &["HybridNew"],
        help: "Test statistic: LHC|LHCFC|Profile|LEP|TEV|MLZ",
        aliases: &[],
    },
    CombineOptionSpec {
        long: "--frequentist",
        short: None,
        kind: OptionKind::Flag,
        value_name: "",
        methods: &["HybridNew"],
        help: "Use frequentist post-fit toy generation (equivalent to --toysFrequentist)",
        aliases: &[],
    },
    CombineOptionSpec {
        long: "--generateNuisances",
        short: None,
        kind: OptionKind::BoolArg,
        value_name: "0|1",
        methods: &["HybridNew"],
        help: "Fluctuate nuisances/global observables in HybridNew toys (0|1)",
        aliases: &[],
    },
    CombineOptionSpec {
        long: "--fitNuisances",
        short: None,
        kind: OptionKind::BoolArg,
        value_name: "0|1",
        methods: &["HybridNew"],
        help: "Profile nuisances when evaluating HybridNew test statistics (0|1)",
        aliases: &[],
    },
    CombineOptionSpec {
        long: "--fork",
        short: None,
        kind: OptionKind::Value,
        value_name: "N",
        methods: &["HybridNew", "FeldmanCousins"],
        help: "Number of parallel worker threads for toy evaluation (0 = default pool)",
        aliases: &[],
    },
    CombineOptionSpec {
        long: "--toysH",
        short: Some("-T"),
        kind: OptionKind::Value,
        value_name: "N",
        methods: &["HybridNew", "FeldmanCousins"],
        help: "Number of toys per hypothesis test point (default: 500)",
        aliases: &[],
    },
    CombineOptionSpec {
        long: "--clsAcc",
        short: None,
        kind: OptionKind::Value,
        value_name: "ACC",
        methods: &["HybridNew"],
        help: "Target absolute accuracy on CLs during adaptive search (default: 0.005)",
        aliases: &[],
    },
    CombineOptionSpec {
        long: "--fullBToys",
        short: None,
        kind: OptionKind::Flag,
        value_name: "",
        methods: &["HybridNew"],
        help: "Generate full B-only toy distribution at each tested point",
        aliases: &[],
    },
    CombineOptionSpec {
        long: "--saveHybridResult",
        short: None,
        kind: OptionKind::Flag,
        value_name: "",
        methods: &["HybridNew"],
        help: "Save hypothesis-test grid points alongside output ROOT file",
        aliases: &[],
    },
    CombineOptionSpec {
        long: "--saveGrid",
        short: None,
        kind: OptionKind::Value,
        value_name: "FILE",
        methods: &["HybridNew"],
        help: "Write merged HybridNew grid JSON to FILE",
        aliases: &[],
    },
    CombineOptionSpec {
        long: "--readHybridResults",
        short: None,
        kind: OptionKind::Flag,
        value_name: "",
        methods: &["HybridNew"],
        help: "Compute limit from merged --grid files without running new toys",
        aliases: &[],
    },
    CombineOptionSpec {
        long: "--grid",
        short: None,
        kind: OptionKind::MultiValue,
        value_name: "FILE",
        methods: &["HybridNew"],
        help: "Input HybridNew grid JSON / ROOT file (repeatable or comma-separated)",
        aliases: &[],
    },
    CombineOptionSpec {
        long: "--expectedFromGrid",
        short: None,
        kind: OptionKind::Value,
        value_name: "Q",
        methods: &["HybridNew"],
        help: "Compute blinded expected quantile Q in (0,1) (adds quantQ. to filename)",
        aliases: &[],
    },
    CombineOptionSpec {
        long: "--significance",
        short: None,
        kind: OptionKind::Flag,
        value_name: "",
        methods: &["HybridNew"],
        help: "Compute toy-based discovery significance",
        aliases: &[],
    },
    CombineOptionSpec {
        long: "--lowerLimit",
        short: None,
        kind: OptionKind::Flag,
        value_name: "",
        methods: &["FeldmanCousins"],
        help: "Report lower limit instead of upper limit in FeldmanCousins",
        aliases: &[],
    },
    // --- Bayesian / MCMC Options ---
    CombineOptionSpec {
        long: "--prior",
        short: None,
        kind: OptionKind::Value,
        value_name: "PRIOR",
        methods: &["BayesianSimple", "BayesianToyMC", "MarkovChainMC"],
        help: "POI prior: flat|jeffreys|log-uniform",
        aliases: &[],
    },
    CombineOptionSpec {
        long: "--tries",
        short: None,
        kind: OptionKind::Value,
        value_name: "N",
        methods: &["BayesianToyMC", "MarkovChainMC"],
        help: "Number of Monte Carlo integration tries or independent chains",
        aliases: &[],
    },
    CombineOptionSpec {
        long: "--iterations",
        short: Some("-i"),
        kind: OptionKind::Value,
        value_name: "N",
        methods: &["MarkovChainMC"],
        help: "Number of MCMC iterations per chain",
        aliases: &[],
    },
    CombineOptionSpec {
        long: "--burnInSteps",
        short: None,
        kind: OptionKind::Value,
        value_name: "N",
        methods: &["MarkovChainMC"],
        help: "Number of initial MCMC burn-in steps to discard",
        aliases: &[],
    },
    CombineOptionSpec {
        long: "--proposal",
        short: None,
        kind: OptionKind::Value,
        value_name: "PROP",
        methods: &["MarkovChainMC"],
        help: "MCMC proposal kernel: ortho|mh|hmc",
        aliases: &[],
    },
    CombineOptionSpec {
        long: "--saveChain",
        short: None,
        kind: OptionKind::Flag,
        value_name: "",
        methods: &["MarkovChainMC"],
        help: "Write MCMC chain diagnostics sidecar JSON",
        aliases: &[],
    },
    // --- ChannelCompatibilityCheck Options ---
    CombineOptionSpec {
        long: "--group",
        short: None,
        kind: OptionKind::MultiValue,
        value_name: "NAME=PAT",
        methods: &["ChannelCompatibilityCheck"],
        help: "Channel group specification NAME=PATTERN (repeatable)",
        aliases: &[],
    },
];

/// Resolve a long option (exact name or unambiguous Boost `allow_guessing` prefix) against `table`.
///
/// Rules (matching `boost::program_options` `default_style`):
/// 1. Case-sensitive matching (`--MASS` and `--rmin` are rejected).
/// 2. Exact match on `spec.long` or `spec.aliases` ALWAYS wins (e.g. `--cl` resolves to `--cl`,
///    not ambiguous with `--clsAcc`; `--toys` resolves to `--toys`).
/// 3. Unique prefix match on `spec.long` resolves cleanly to that option (e.g. `--nam` -> `--name`).
/// 4. Multiple prefix matches return [`PrefixError::Ambiguous`] listing all matching canonical flags.
/// 5. Zero matches return [`PrefixError::Unknown`].
pub fn resolve_long_option<'a>(
    prefix: &str,
    table: &'a [CombineOptionSpec],
) -> Result<&'a CombineOptionSpec, PrefixError> {
    resolve_long_option_for_method(prefix, None, table)
}

/// Method-aware variant of [`resolve_long_option`].
///
/// Exact matches are always checked across the full table first so downstream method-option checks
/// (such as rejecting `--algorithm` on `MultiDimFit`) produce their exact Combine diagnostic.
/// When resolving a non-exact prefix and `method` is a known Combine method, candidates in scope
/// for that method are checked first (matching Boost's per-method `options_description`), falling
/// back to the full table if no method-scoped option shares the prefix.
pub fn resolve_long_option_for_method<'a>(
    prefix: &str,
    method: Option<&str>,
    table: &'a [CombineOptionSpec],
) -> Result<&'a CombineOptionSpec, PrefixError> {
    let normalized = if prefix.starts_with("--") {
        prefix.to_string()
    } else {
        format!("--{prefix}")
    };

    // Guard against bare "--" or empty names.
    if normalized.len() <= 2 {
        return Err(PrefixError::Unknown(prefix.to_string()));
    }

    // 1. Exact match on canonical long name or exact-only alias always wins.
    for spec in table {
        if spec.long == normalized || spec.aliases.contains(&normalized.as_str()) {
            return Ok(spec);
        }
    }

    // 2. If a known method is active, check unambiguous prefix among options in scope for that method.
    if let Some(canon_method) = method.and_then(canonical_method_name) {
        let scoped: Vec<&'a CombineOptionSpec> = table
            .iter()
            .filter(|spec| {
                spec.applies_to(Some(canon_method)) && spec.long.starts_with(&normalized)
            })
            .collect();
        match scoped.len() {
            1 => return Ok(scoped[0]),
            n if n > 1 => {
                return Err(PrefixError::Ambiguous {
                    prefix: prefix.to_string(),
                    candidates: scoped.into_iter().map(|s| s.long).collect(),
                });
            }
            _ => {}
        }
    }

    // 3. Fall back to prefix matching across the full option table.
    let matches: Vec<&'a CombineOptionSpec> = table
        .iter()
        .filter(|spec| spec.long.starts_with(&normalized))
        .collect();
    match matches.len() {
        0 => Err(PrefixError::Unknown(prefix.to_string())),
        1 => Ok(matches[0]),
        _ => Err(PrefixError::Ambiguous {
            prefix: prefix.to_string(),
            candidates: matches.into_iter().map(|s| s.long).collect(),
        }),
    }
}

/// Resolve a short option flag (e.g. `"-n"`, `"-m"`, `"-C"`) in `table`.
pub fn resolve_short_option<'a>(
    short: &str,
    table: &'a [CombineOptionSpec],
) -> Option<&'a CombineOptionSpec> {
    table.iter().find(|spec| spec.short == Some(short))
}

fn format_option_line(spec: &CombineOptionSpec) -> String {
    let flag_col = match (spec.short, spec.value_name.is_empty()) {
        (Some(s), true) => format!("{s}, {}", spec.long),
        (Some(s), false) => format!("{s}, {} {}", spec.long, spec.value_name),
        (None, true) => spec.long.to_string(),
        (None, false) => format!("{} {}", spec.long, spec.value_name),
    };
    format!("  {flag_col:<38} {}\n", spec.help)
}

/// Format a compact one-line summary of the options scoped to `method`.
fn format_method_summary_line(method: &str, table: &[CombineOptionSpec]) -> String {
    let mut parts: Vec<String> = Vec::new();
    for spec in table {
        if !spec.methods.contains(&method) {
            continue;
        }
        let token = match (spec.short, spec.value_name.is_empty()) {
            (Some(s), true) => format!("[{s}|{}]", spec.long),
            (Some(s), false) => format!("[{s}|{} {}]", spec.long, spec.value_name),
            (None, true) => format!("[{}]", spec.long),
            (None, false) => format!("[{} {}]", spec.long, spec.value_name),
        };
        parts.push(token);
    }
    if parts.is_empty() {
        format!("  -M {method:<24} (uses common options below)\n")
    } else {
        format!("  -M {method:<24} {}\n", parts.join(" "))
    }
}

/// Dynamically render table-driven `-h` / `--help` output for `hep-combine combine`.
///
/// - When `method` resolves to a known Combine method (e.g. `Some("AsymptoticLimits")`,
///   `Some("MultiDimFit")`, `Some("HybridNew")`), prints a focused header, ONLY that method's
///   options from `table`, and the common options shared by every method.
/// - When `method` is `None` or an unknown method name, prints the full overview across all 12
///   methods plus the common options table.
pub fn format_combine_help(method: Option<&str>, table: &[CombineOptionSpec]) -> String {
    let mut out = String::new();
    if let Some(canon) = method.and_then(canonical_method_name) {
        out.push_str(&format!(
            "usage: combine -M {canon} <datacard> [options]      (hep-combine combine ..., or a link to hep-combine named combine)\n\n"
        ));
        let method_opts: Vec<&CombineOptionSpec> = table
            .iter()
            .filter(|s| s.methods.contains(&canon))
            .collect();
        out.push_str(&format!("{canon} options:\n"));
        if method_opts.is_empty() {
            out.push_str("  (no method-specific options; uses common options below)\n");
        } else {
            for spec in method_opts {
                out.push_str(&format_option_line(spec));
            }
        }
        out.push_str("\nCommon options (available with every method):\n");
        for spec in table.iter().filter(|s| s.methods.is_empty()) {
            out.push_str(&format_option_line(spec));
        }
        out.push_str(
            "\nUnambiguous prefixes of long options are accepted (Boost program_options rules).\n\
             Pass `--quirks list` to inspect CMS Combine compatibility quirks or `--quirks safe` for statistically exact defaults.\n",
        );
        return out;
    }

    out.push_str(
        "usage: combine -M <method> <datacard> [options]      (hep-combine combine ..., or a link to hep-combine named combine)\n\n",
    );
    out.push_str("Combine v11.1.0 (+ main PR #1209 & 684754e) command line, for twelve methods:\n");
    out.push_str("(Pass `-M <method> -h` for method-filtered option details.)\n\n");
    for &m in CANONICAL_METHODS {
        out.push_str(&format_method_summary_line(m, table));
    }
    out.push_str("\nCommon options (available with every method):\n");
    for spec in table.iter().filter(|s| s.methods.is_empty()) {
        out.push_str(&format_option_line(spec));
    }
    out.push_str(
        "\nUnambiguous prefixes of long options are accepted (Boost program_options rules).\n\
         Pass `--quirks list` to inspect CMS Combine compatibility quirks or `--quirks safe` for statistically exact defaults.\n\
         What is not supported stops the run and says so.\n",
    );
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn registry_contains_all_seven_documented_quirks() {
        let ids: Vec<&str> = REGISTRY.iter().map(|q| q.id).collect();
        assert_eq!(
            ids,
            vec!["Q003", "Q004", "Q005", "Q006", "Q007", "Q008", "Q012"]
        );
        for id in ids {
            let q = find_quirk(id).unwrap();
            assert!(!q.title.is_empty());
            assert!(!q.combine_version.is_empty());
            assert!(!q.strict_behavior.is_empty());
            assert!(!q.safe_behavior.is_empty());
        }
        let table = format_registry_table();
        for id in ["Q003", "Q004", "Q005", "Q006", "Q007", "Q008", "Q012"] {
            assert!(table.contains(id), "registry table missing {id}:\n{table}");
        }
    }

    #[test]
    fn tracker_deduplicates_emitted_quirks() {
        let tracker = QuirkTracker::new(QuirkMode::Strict);
        assert!(tracker.is_strict());
        assert!(!tracker.is_safe());
        assert!(tracker.emit("Q003"));
        assert!(!tracker.emit("Q003"));
        assert!(tracker.emit("Q012"));
        assert!(!tracker.emit("Q999"));
        assert_eq!(
            tracker.emitted_ids(),
            vec!["Q003".to_string(), "Q012".to_string()]
        );
    }

    #[test]
    fn prefix_resolution_exact_unique_ambiguous_and_unknown() {
        // Exact match wins over longer options sharing the prefix
        assert_eq!(
            resolve_long_option("--cl", COMBINE_OPTIONS).unwrap().long,
            "--cl"
        );
        assert_eq!(
            resolve_long_option("--toys", COMBINE_OPTIONS).unwrap().long,
            "--toys"
        );
        assert_eq!(
            resolve_long_option("--grid", COMBINE_OPTIONS).unwrap().long,
            "--grid"
        );
        assert_eq!(
            resolve_long_option("--algo", COMBINE_OPTIONS).unwrap().long,
            "--algo"
        );

        // Unique prefixes resolve cleanly
        assert_eq!(
            resolve_long_option("--nam", COMBINE_OPTIONS).unwrap().long,
            "--name"
        );
        assert_eq!(
            resolve_long_option("--meth", COMBINE_OPTIONS).unwrap().long,
            "--method"
        );
        assert_eq!(
            resolve_long_option("--rMi", COMBINE_OPTIONS).unwrap().long,
            "--rMin"
        );
        assert_eq!(
            resolve_long_option("--rMa", COMBINE_OPTIONS).unwrap().long,
            "--rMax"
        );
        assert_eq!(
            resolve_long_option("--freezePar", COMBINE_OPTIONS)
                .unwrap()
                .long,
            "--freezeParameters"
        );
        assert_eq!(
            resolve_long_option("--toysFreq", COMBINE_OPTIONS)
                .unwrap()
                .long,
            "--toysFrequentist"
        );
        assert_eq!(
            resolve_long_option("--expected", COMBINE_OPTIONS)
                .unwrap()
                .long,
            "--expectedFromGrid"
        );
        assert_eq!(
            resolve_long_option("--quirk", COMBINE_OPTIONS)
                .unwrap()
                .long,
            "--quirks"
        );

        // Ambiguous prefixes report all matching candidates
        match resolve_long_option("--rM", COMBINE_OPTIONS) {
            Err(PrefixError::Ambiguous { prefix, candidates }) => {
                assert_eq!(prefix, "--rM");
                assert_eq!(candidates, vec!["--rMin", "--rMax"]);
            }
            other => panic!("expected Ambiguous for --rM, got {other:?}"),
        }
        let ambig_msg = resolve_long_option("--rM", COMBINE_OPTIONS)
            .unwrap_err()
            .to_string();
        assert_eq!(
            ambig_msg,
            "option '--rM' is ambiguous; possible matches: --rMin, --rMax"
        );

        match resolve_long_option("--set", COMBINE_OPTIONS) {
            Err(PrefixError::Ambiguous { candidates, .. }) => {
                assert!(candidates.contains(&"--setParameters"));
                assert!(candidates.contains(&"--setParameterRanges"));
            }
            other => panic!("expected Ambiguous for --set, got {other:?}"),
        }

        // Case-sensitive and unknown rejections
        assert!(matches!(
            resolve_long_option("--MASS", COMBINE_OPTIONS),
            Err(PrefixError::Unknown(_))
        ));
        assert!(matches!(
            resolve_long_option("--rmin", COMBINE_OPTIONS),
            Err(PrefixError::Unknown(_))
        ));
        assert!(matches!(
            resolve_long_option("--frobnicate", COMBINE_OPTIONS),
            Err(PrefixError::Unknown(_))
        ));
    }

    #[test]
    fn method_filtered_help_distinguishes_methods() {
        let asym = format_combine_help(Some("AsymptoticLimits"), COMBINE_OPTIONS);
        let mdf = format_combine_help(Some("MultiDimFit"), COMBINE_OPTIONS);
        let hn = format_combine_help(Some("HybridNew"), COMBINE_OPTIONS);
        assert!(asym.contains("--noFitAsimov") && asym.contains("--qtilde"));
        assert!(!asym.contains("--floatOtherPOIs") && !asym.contains("--expectedFromGrid"));
        assert!(mdf.contains("--floatOtherPOIs") && mdf.contains("--alignEdges"));
        assert!(!mdf.contains("--noFitAsimov") && !mdf.contains("--expectedFromGrid"));
        assert!(hn.contains("--expectedFromGrid") && hn.contains("--LHCmode"));
        assert!(!hn.contains("--alignEdges") && !hn.contains("--noFitAsimov"));
    }

    #[test]
    fn option_table_has_no_duplicate_long_or_short_flags() {
        let mut longs = HashSet::new();
        let mut shorts = HashSet::new();
        for spec in COMBINE_OPTIONS {
            assert!(spec.long.starts_with("--"), "bad long flag {}", spec.long);
            assert!(longs.insert(spec.long), "duplicate long flag {}", spec.long);
            if let Some(s) = spec.short {
                assert!(s.starts_with('-') && s.len() == 2, "bad short flag {s}");
                assert!(shorts.insert(s), "duplicate short flag {s}");
            }
        }
    }
}
