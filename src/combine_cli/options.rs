//! Boost-compatible Combine command-line option parsing, typed selector error mapping,
//! workspace snapshot resolution, datacard loading, and model preparation.

use std::collections::HashSet;
use std::fmt;
use std::path::{Path, PathBuf};

use crate::datacard::Datacard;
use crate::discrete::DiscreteModel;
use crate::exotic_pdfs::SemanticRtdConfig;
use crate::fit::FitResult;
use crate::model::Model;
use crate::physics_model::{self, declarative::DeclarativeModel, PhysicsModelSpec};
use crate::pyfmt::g;
use crate::quirks::{self, QuirkCliAction, QuirkTracker, COMBINE_OPTIONS};
use crate::selector::{
    self, apply_combine_v11_config, split_top_level, ParamConfig, ParamRef, SelectorScope,
};
use crate::snapshot::Snapshot;
use crate::stats::LimitRule;
use crate::toys::{HybridRule, TestStatKind};
use crate::transfer;

use super::root_out::{file_name, mh, snapshot_companion_path};
use super::toys_gof::is_valid_gof_algo;
use super::wave4::{
    is_semantic_rtd_key, parse_ccc_group_spec, parse_prior_kind, parse_proposal_kind,
    parse_semantic_rtd_int, runtime_define,
};

/// What boost reads an option's value as.
#[derive(Clone, Copy)]
enum Reads {
    Whole,
}

/// Flags that take a value and change nothing here: this tool has no such knob. The value is still read as
/// Combine reads it, and one that boost cannot read stops the run (`-vv` is `-v v`).
const IGNORED_WITH_VALUE: [(&str, Reads); 2] = [
    ("--cminDefaultMinimizerStrategy", Reads::Whole),
    ("--verbose", Reads::Whole),
];

/// The short options Combine has with every method. A word that is one of them is not the value of the option
/// before it: boost stops there ("the required argument for option '--name' is missing"), where it takes any
/// other word, `--rMax` and `-m125` included. `-P` is one more in MultiDimFit.
const SHORT_OPTIONS: [&str; 17] = [
    "-d", "-M", "-v", "-h", "-t", "-s", "-H", "-n", "-m", "-D", "-L", "-C", "-U", "-w", "-V", "-i",
    "-S",
];

/// The options with a number for a value that Combine has with every method. It reads those before it knows its
/// method's own, `-P` among them, so a `-P` after one of these is its value, and no number; after any other
/// option of MultiDimFit it is the option, and the value is missing.
const NUMBERS_OF_EVERY_METHOD: [&str; 11] = [
    "--mass",
    "--toys",
    "--seed",
    "--verbose",
    "--cl",
    "--rMin",
    "--rMax",
    "--expectSignal",
    "--cminDefaultMinimizerStrategy",
    "--cminDefaultMinimizerTolerance",
    "--cminDiscreteMinTol",
];

/// Combine's minimisers, a type and the algorithms it has (`CascadeMinimizer::minimizerAlgoMap_`). Which of them
/// minimises changes nothing here; a pair that is not in the table stops Combine before it fits, and this tool.
const MINIMIZERS: [(&str, &[&str]); 3] = [
    ("Minuit", &["Migrad", "Simplex", "Combined", "Scan"]),
    ("Minuit2", &["Migrad", "Simplex", "Combined", "Scan"]),
    (
        "GSLMultiMin",
        &[
            "ConjugateFR",
            "ConjugatePR",
            "BFGS",
            "BFGS2",
            "SteepestDescent",
        ],
    ),
];

/// Flags without a value that change nothing here.
const IGNORED_FLAGS: [&str; 2] = ["--keepFailures", "--cminPreScan"];

/// Originating Combine CLI flag for structured parameter-selector validation errors (`REV-ARCH-06`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SelectorFlag {
    SetParameterRanges,
    SetParameters,
    RedefineSignalPois,
    FloatParameters,
    FreezeParameters,
    TrackParameters,
    TrackErrors,
    SaveSpecifiedNuis,
    SaveSpecifiedFunc,
    SaveSpecifiedIndex,
}

impl SelectorFlag {
    /// Canonical Combine CLI flag spelling.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::SetParameterRanges => "--setParameterRanges",
            Self::SetParameters => "--setParameters",
            Self::RedefineSignalPois => "--redefineSignalPOIs",
            Self::FloatParameters => "--floatParameters",
            Self::FreezeParameters => "--freezeParameters",
            Self::TrackParameters => "--trackParameters",
            Self::TrackErrors => "--trackErrors",
            Self::SaveSpecifiedNuis => "--saveSpecifiedNuis",
            Self::SaveSpecifiedFunc => "--saveSpecifiedFunc",
            Self::SaveSpecifiedIndex => "--saveSpecifiedIndex",
        }
    }
}

/// Typed parameter-selector error replacing brittle substring matching on internal error prose.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SelectorFlagError {
    /// A literal parameter name referenced by `flag` does not exist in the model.
    UnknownParameter { flag: SelectorFlag, name: String },
    /// A syntax or malformed-selector error under `flag`.
    Syntax { flag: SelectorFlag, detail: String },
}

impl fmt::Display for SelectorFlagError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnknownParameter { flag, name } => {
                write!(f, "{}: no parameter {name}", flag.as_str())
            }
            Self::Syntax { flag, detail } => write!(f, "{}: {detail}", flag.as_str()),
        }
    }
}

impl std::error::Error for SelectorFlagError {}

/// Parsed Combine CLI options across all 14 supported methods.
#[derive(Default)]
pub(super) struct Options {
    /// `-h`: print what is taken, and stop.
    pub(super) help: bool,
    /// Whether `-M` / `--method` was explicitly specified on the command line (for `-h` filtering).
    pub(super) method_given: bool,
    /// `--quirks list`: print the centralized Combine quirk registry and exit 0.
    pub(super) list_quirks: bool,
    /// Quirk policy (`--quirks strict|safe`, default `Strict`) and deduplicated notice tracker.
    pub(super) quirks: QuirkTracker,
    pub(super) method: String,
    pub(super) card: String,
    pub(super) name: String,
    /// `-m`, a `float` in Combine: the file names, the `mh` column and `$MASS` are made from the float.
    pub(super) mass: f32,
    /// Whether `-m`/`--mass` was explicitly passed on the command line (workspaces preserve their `MH` unless set).
    pub(super) mass_given: bool,
    /// Full `f64` value of `-m`/`--mass` when explicitly passed (for SM Higgs coupling tables, `PHYS-08`).
    pub(super) mass_exact: Option<f64>,
    /// Opt-in `--combine-filenames`: write `higgsCombine*.root` / `fitDiagnostics*.root` (`TEST-07`).
    pub(super) combine_filenames: bool,
    /// `-S <0|1>` / `--systematics <0|1>`: include constrained systematic uncertainties (default `true`).
    pub(super) systematics: bool,
    /// `--minos <none|poi|all>`: profile-likelihood interval mode (default `"poi"`).
    pub(super) minos: String,
    /// `--startFromPreFit <0|1>`: start fits/scans from pre-fit parameter defaults (default `false`).
    pub(super) start_from_prefit: bool,
    /// Crossing search initial step-size fraction (`--stepSize`).
    pub(super) step_size: Option<f64>,
    /// Robust-fit crossing solver tolerance (`--setRobustFitTolerance`).
    pub(super) robust_fit_tolerance: Option<f64>,
    /// Profile-likelihood interval crossing tolerance (`--setCrossingTolerance`).
    pub(super) crossing_tolerance: Option<f64>,
    pub(super) toys: i64,
    pub(super) seed: i32,
    pub(super) expect_signal: Option<f64>,
    pub(super) run: String,
    pub(super) no_fit_asimov: bool,
    pub(super) bypass_frequentist_fit: bool,
    pub(super) set: Vec<(String, f64)>,
    pub(super) set_parameters_raw: Vec<String>,
    pub(super) freeze: Vec<String>,
    pub(super) freeze_parameters_raw: Vec<String>,
    pub(super) float_parameters: Vec<String>,
    pub(super) freeze_nuisance_groups: Vec<String>,
    pub(super) freeze_with_attributes: Vec<String>,
    pub(super) float_all_nuisances: bool,
    pub(super) redefine_signal_pois: Vec<String>,
    pub(super) assign_flat_param_prior: bool,
    pub(super) ranges: Vec<(String, f64, f64)>,
    pub(super) set_parameter_ranges_raw: Vec<String>,
    pub(super) r_min: Option<f64>,
    pub(super) r_max: Option<f64>,
    pub(super) save_workspace: bool,
    pub(super) snapshot_name: String,
    pub(super) snapshot_file: Option<String>,
    pub(super) override_snapshot_mass: bool,
    pub(super) workspace_name: String,
    pub(super) dataset_name: Option<String>,
    pub(super) cmin_discrete_min_tol: Option<f64>,
    pub(super) snapshot_loaded: bool,
    pub(super) algo: String,
    /// Whether an algorithm was given: MultiDimFit has one without (`none`), and none that is an empty word.
    pub(super) algo_given: bool,
    /// Whether the algorithm was given as `--algorithm`, which is GoodnessOfFit's spelling alone.
    pub(super) algo_long: bool,
    pub(super) points: usize,
    pub(super) points_given: bool,
    pub(super) align_edges: bool,
    pub(super) square_dist_poi_step: bool,
    pub(super) first_point: Option<usize>,
    pub(super) last_point: Option<usize>,
    pub(super) save_nll: bool,
    pub(super) save_inactive_poi: bool,
    pub(super) save_specified_nuis: Vec<String>,
    pub(super) save_specified_func: Vec<String>,
    pub(super) save_specified_index: Vec<String>,
    pub(super) skip_sb: bool,
    pub(super) skip_b: bool,
    pub(super) save_shapes: bool,
    pub(super) with_uncertainties: bool,
    pub(super) shape_toys: usize,
    pub(super) shape_toys_given: bool,
    pub(super) do95: bool,
    pub(super) save_normalizations: bool,
    pub(super) save_predictions_per_toy: bool,
    pub(super) init_from_bonly: bool,
    pub(super) robust_hesse: bool,
    pub(super) robust_hesse_save: Option<PathBuf>,
    pub(super) robust_hesse_load: Option<PathBuf>,
    /// `--robustFit 1`: Combine looks for the ends of r's interval itself, and at another rise of the likelihood
    /// than Minos (`r_interval`).
    pub(super) robust_fit: bool,
    pub(super) fixed_signal: Option<f64>,
    pub(super) cl: f64,
    pub(super) cl_given: bool,
    /// `--rAbsAcc`, `--rRelAcc` and `--cminDefaultMinimizerTolerance`:
    /// - AsymptoticLimits defaults to `0.0005` / `0.005`
    /// - HybridNew defaults to `0.0` / `0.05` (Combine `main` `684754e`).
    pub(super) r_abs_acc: Option<f64>,
    pub(super) r_rel_acc: Option<f64>,
    pub(super) tolerance: f64,
    pub(super) toys_frequentist: bool,
    pub(super) toys_no_systematics: bool,
    pub(super) toys_prior_predictive: bool,
    pub(super) deepest: bool,
    pub(super) runaway_scan: bool,
    pub(super) no_scan: bool,
    /// `--X-rtd MINIMIZER_no_analytic`: Combine's minimiser has the bins' MC-statistics parameters.
    pub(super) no_analytic: bool,
    pub(super) keyword_values: Vec<(String, String)>,
    pub(super) track_parameters: Vec<String>,
    pub(super) track_errors: Vec<String>,
    /// Physics models & channel masks (`-P`, `--physicsModel`, `--physics-model-file`, `--PO`, `--channel-masks`).
    pub(super) p_flags: Vec<String>,
    pub(super) physics_model: Option<String>,
    pub(super) physics_model_file: Option<String>,
    pub(super) physics_options: Vec<String>,
    pub(super) channel_masks: bool,
    /// Significance Wave 2 flags (`--uncapped`, `--pvalue`, `--signalForSignificance`, `--useMinos`).
    pub(super) uncapped: bool,
    pub(super) pvalue: bool,
    pub(super) signal_for_significance: f64,
    pub(super) signal_for_significance_given: bool,
    pub(super) use_minos: bool,
    /// AsymptoticLimits & HybridNew Wave 2 flags (`--qtilde`, `--rule`, `--signalStrengthForExpected`, `--singlePoint`, `--getLimitFromGrid`).
    pub(super) qtilde: bool,
    pub(super) rule: String,
    pub(super) signal_for_expected: f64,
    pub(super) single_point: Option<f64>,
    pub(super) get_limit_from_grid: Vec<String>,
    pub(super) get_limit_from_grid_flag: bool,
    /// MultiDimFit Wave 2 flags.
    pub(super) mdf_parameters: Vec<String>,
    pub(super) float_other_pois: bool,
    pub(super) fast_scan: bool,
    pub(super) skip_initial_fit: bool,
    pub(super) fixed_point_pois: Vec<(String, f64)>,
    pub(super) from_file: Option<String>,
    pub(super) auto_bounds_pois: Vec<String>,
    pub(super) auto_max_pois: Vec<String>,
    pub(super) grid_points: Vec<usize>,
    /// Parallel two-phase continuation sweeps for 1D/2D `MultiDimFit --algo grid` (`TOY-11`; default `true`).
    pub(super) continuation: bool,
    /// HybridNew, FeldmanCousins & GenerateOnly Wave 2 / Wave 4 flags.
    pub(super) lhc_mode: String,
    pub(super) test_stat: String,
    pub(super) frequentist: bool,
    pub(super) generate_nuisances: Option<bool>,
    pub(super) fit_nuisances: Option<bool>,
    pub(super) fork: Option<usize>,
    pub(super) toys_h: Option<usize>,
    pub(super) cls_acc: f64,
    pub(super) full_b_toys: bool,
    pub(super) save_hybrid_result: bool,
    pub(super) save_grid: Option<String>,
    pub(super) read_hybrid_results: bool,
    pub(super) grid_files: Vec<String>,
    pub(super) expected_from_grid: Option<f64>,
    pub(super) significance_flag: bool,
    pub(super) lower_limit: bool,
    pub(super) save_toys: bool,
    pub(super) toys_file: Option<String>,
    pub(super) pick_toy: Option<usize>,
    /// Wave 4 Bayesian & ChannelCompatibilityCheck flags.
    pub(super) prior: String,
    pub(super) tries: Option<usize>,
    pub(super) iterations: Option<usize>,
    pub(super) burn_in_steps: Option<usize>,
    pub(super) proposal: String,
    pub(super) save_chain: bool,
    pub(super) ccc_groups: Vec<String>,
    /// Wave 4 semantic `--X-rtd` runtime configuration (`G3.07`).
    pub(super) rtd: SemanticRtdConfig,
    /// Semantic `--X-rtd` keys explicitly passed on the command line (used by workspace option guards, `CLI-02`).
    pub(super) rtd_explicit_keys: Vec<String>,
    /// Non-fatal `--X-rtd` warnings (e.g. `FITTER_*` no-ops) emitted to `stderr` when run starts.
    pub(super) rtd_warnings: Vec<String>,
    /// Deduplicated list of explicitly passed Combine tuning/minimizer/`--X-rtd` options that have no effect (`CLI-13`).
    pub(super) ignored_tuning_options: Vec<String>,
    /// What Combine says of the names of its minimisers, where it does not know one.
    pub(super) unknown_minimizer: Option<String>,
    /// The first thing on the line that Combine reads and this tool refuses (`Refused`).
    pub(super) refused: Option<String>,
}

/// Push `item` into `list` only if it is not already present (preserving first-seen order).
fn push_unique_str(list: &mut Vec<String>, item: &str) {
    if !list.iter().any(|existing| existing == item) {
        list.push(item.to_string());
    }
}

/// A number that Combine reads itself, inside the value of `--setParameters` or `--setParameterRanges`, which
/// `nan` and `inf` are not here.
fn number(flag: &str, text: &str) -> Result<f64, String> {
    match text.parse::<f64>() {
        Ok(v) if v.is_finite() => Ok(v),
        _ => Err(format!("{flag} {text}: not a number")),
    }
}

/// A value of the command line. `Err` is what stops Combine where it reads the line, in boost's words. The inner `Err`
/// is what Combine reads and this tool has no use for (`nan` for a confidence level): the run stops on it too, but
/// only where Combine is through its own checks of the line (`Refused`).
type Read<T> = Result<Result<T, String>, String>;

/// What Combine reads on the command line and this tool refuses: a number that is `nan`, a negative `--rMin`, a
/// define that changes Combine's numbers. Combine goes on from these to its method and the names of its minimisers,
/// and stops on those where it does not know one. So the first refusal is kept, and stops the run after them (`main`).
#[derive(Default)]
struct Refused {
    /// The refusal that stands first on the line, and where.
    first: Option<(usize, String)>,
    /// Where the option that is being read stands.
    at: usize,
}

impl Refused {
    fn say(&mut self, what: String) {
        self.say_at(self.at, what);
    }

    /// A refusal of the option that stands at `at`, which may be said once the whole line is read.
    fn say_at(&mut self, at: usize, what: String) {
        if self.first.as_ref().is_none_or(|(first, _)| at < *first) {
            self.first = Some((at, what));
        }
    }

    /// The value read; or the refusal kept, with a value in its place that nothing gets to use.
    fn keep<T: Default>(&mut self, read: Result<T, String>) -> T {
        read.unwrap_or_else(|what| {
            self.say(what);
            T::default()
        })
    }
}

/// boost's words for a value it cannot read; an empty one is left out of them.
fn invalid(name: &str, text: &str) -> String {
    let shown = if text.is_empty() {
        String::new()
    } else {
        format!(" ('{text}')")
    };
    format!("the argument{shown} for option '{name}' is invalid")
}

/// What boost reads into a `float` (`single`) or a `double`: a number that the type holds (`1e39` is too large
/// for a float, `1e400` for a double), or `inf`, `infinity`, `nan` or `nan(...)` spelled out, in either case,
/// with a sign or without. A float is read straight from the text, as boost reads it: by way of a double, a text
/// that the double puts halfway between two floats ends on the wrong one of them. Where boost reads a text one way
/// on Linux (libstdc++) and another on macOS (libc++), this is the one on Linux: a number below the smallest normal
/// float is the float nearest to it (`1e-40` is 9.99995e-41 and `1e-46` is 0; libc++ fails), and a hexadecimal
/// float is not read (libc++ reads `0x1p3`).
fn read_by_boost(text: &str, single: bool) -> Option<f64> {
    let unsigned = text
        .strip_prefix(['+', '-'])
        .unwrap_or(text)
        .to_ascii_lowercase();
    if unsigned == "nan" || (unsigned.starts_with("nan(") && unsigned.ends_with(')')) {
        return Some(f64::NAN);
    }
    if matches!(unsigned.as_str(), "inf" | "infinity") {
        return Some(if text.starts_with('-') {
            f64::NEG_INFINITY
        } else {
            f64::INFINITY
        });
    }
    if single {
        text.parse::<f32>()
            .ok()
            .filter(|v| v.is_finite())
            .map(f64::from)
    } else {
        text.parse::<f64>().ok().filter(|v| v.is_finite())
    }
}

/// The value of an option that Combine reads into a `float` (`single`) or a `double`; `flag` is the option as this
/// tool names it in its own messages, `name` as boost does. What boost cannot read stops the run under boost's
/// words, as it stops Combine: `--cl x`, `--cl 1e39`, an empty word. `inf` and `nan` boost reads, and nothing here
/// has a use for them: this tool's refusal. A float is the double of its value here.
fn real(flag: &str, name: &str, text: &str, single: bool) -> Read<f64> {
    match read_by_boost(text, single) {
        Some(v) if v.is_finite() => Ok(Ok(v)),
        Some(_) => Ok(Err(format!("{flag} {text}: not a number"))),
        None => Err(invalid(name, text)),
    }
}

/// A number Combine keeps as a `float`: the mass, an end of r's range, a confidence level, a signal strength.
/// `--rMax 0.3` is 0.30000001192092896, which counts where a search steps by a fraction of the range and compares
/// r with its top, and `--cl 0.9999999` is 0.99999988, which leaves another tail than 1e-7; `--cl 0.99999998` is 1.
fn float(flag: &str, name: &str, text: &str) -> Read<f64> {
    real(flag, name, text, true)
}

fn single(flag: &str, text: &str) -> Read<f64> {
    float(flag, flag, text)
}

/// A whole number of the command line, of the type Combine reads it into: what is no whole number, or one
/// beyond the type, stops boost, and the run under boost's words (`-t x`, `-t 1.5`, `-t 3000000000`).
fn whole<T: std::str::FromStr>(name: &str, text: &str) -> Result<T, String> {
    text.parse().map_err(|_| invalid(name, text))
}

/// A `bool` of boost's: these spellings, in any case, and an empty word, which is true.
fn truth(name: &str, text: &str) -> Result<bool, String> {
    match text.to_ascii_lowercase().as_str() {
        "" | "1" | "on" | "yes" | "true" => Ok(true),
        "0" | "off" | "no" | "false" => Ok(false),
        _ => Err(format!(
            "the argument ('{text}') for option '{name}' is invalid. Valid choices are 'on|off', 'yes|no', '1|0' and 'true|false'"
        )),
    }
}

/// The value of an option that changes nothing here, read as boost reads it for Combine: a whole number is an
/// `int`.
fn inert(name: &str, reads: Reads, text: &str) -> Result<(), String> {
    let read = match reads {
        Reads::Whole => text.parse::<i32>().is_ok(),
    };
    if read {
        Ok(())
    } else {
        Err(invalid(name, text))
    }
}

/// boost's words for a long option that ends in its `=`: `--name=`.
fn nothing_after_equals(name: &str) -> String {
    let named = if name == "--" {
        String::new()
    } else {
        format!(" '{name}'")
    };
    format!("the argument for option{named} should follow immediately after the equal sign")
}

/// A range bound inside `--setParameterRanges`: finite number or `±inf`/`±infinity`.
fn range_end(flag: &str, text: &str) -> Result<f64, String> {
    let t = text.trim();
    match t.to_ascii_lowercase().as_str() {
        "-inf" | "-infinity" => Ok(f64::NEG_INFINITY),
        "inf" | "+inf" | "infinity" | "+infinity" => Ok(f64::INFINITY),
        _ => number(flag, t),
    }
}

/// Optional boolean flag value: accepts explicit `--flag 1`/`--flag=1`/`--flag 0` as well as bare `--flag`.
fn optional_truth(
    args: &[String],
    i: &mut usize,
    name: &str,
    inline: &Option<String>,
) -> Result<bool, String> {
    if let Some(v) = inline {
        return truth(name, v);
    }
    if let Some(next) = args.get(*i + 1) {
        if matches!(
            next.to_ascii_lowercase().as_str(),
            "1" | "0" | "on" | "off" | "yes" | "no" | "true" | "false"
        ) {
            *i += 1;
            return truth(name, next);
        }
    }
    Ok(true)
}

/// `--setParameters`: `selector=value` pairs separated by top-level commas (preserving braces in `rgx{...}` / `var{...}`).
fn pairs(text: &str) -> Result<Vec<(String, f64)>, String> {
    // (a comma at the end names nothing, to Combine either)
    split_top_level(text, ',')?
        .into_iter()
        .filter(|p| !p.trim().is_empty())
        .map(|p| {
            let (k, v) = p.split_once('=').ok_or(format!(
                "--setParameters {text}: expected name=value[,name=value...]"
            ))?;
            let k = k.trim();
            Ok((
                k.to_string(),
                number(&format!("--setParameters {k}="), v.trim()).map_err(|_| {
                    format!("--setParameters {p}: not a number (the pairs are separated by commas)")
                })?,
            ))
        })
        .collect()
}

/// Pre-scan `args` to identify the active `-M` / `--method` (including unambiguous prefixes such as
/// `--meth`) before full option parsing, skipping option values so e.g. `-n -MMultiDimFit` is not
/// mistaken for `-M MultiDimFit`.
fn prescan_method(args: &[String]) -> Option<String> {
    let mut k = 0;
    while k < args.len() {
        let word = args[k].as_str();
        if word == "--" {
            break;
        }
        if let Some(rest) = word.strip_prefix("-M") {
            if !rest.is_empty() {
                return Some(rest.to_string());
            }
            return args.get(k + 1).cloned();
        }
        if word.starts_with("--") {
            let (flag, has_eq) = match word.split_once('=') {
                Some((f, v)) => (f, Some(v)),
                None => (word, None),
            };
            if let Ok(spec) = quirks::resolve_long_option(flag, COMBINE_OPTIONS) {
                if spec.long == "--method" {
                    return match has_eq {
                        Some(v) => Some(v.to_string()),
                        None => args.get(k + 1).cloned(),
                    };
                }
                if has_eq.is_none() && spec.takes_value() {
                    if spec.long == "--do95" || spec.long == "--startFromPreFit" {
                        if args.get(k + 1).is_some_and(|next| {
                            matches!(
                                next.to_ascii_lowercase().as_str(),
                                "1" | "0" | "on" | "off" | "yes" | "no" | "true" | "false"
                            )
                        }) {
                            k += 2;
                            continue;
                        }
                    } else if spec.long == "--getLimitFromGrid" {
                        if args.get(k + 1).is_some_and(|next| {
                            !next.starts_with('-')
                                && (next.contains(',')
                                    || next.contains(' ')
                                    || next.ends_with(".json")
                                    || next.ends_with(".root"))
                        }) {
                            k += 2;
                            continue;
                        }
                    } else {
                        k += 2;
                        continue;
                    }
                }
            }
        } else if word.starts_with('-') && word.len() == 2 {
            if word == "-P" || word == "-g" {
                k += 2;
                continue;
            }
            if quirks::resolve_short_option(word, COMBINE_OPTIONS).is_some_and(|s| s.takes_value())
            {
                k += 2;
                continue;
            }
        }
        k += 1;
    }
    None
}

/// Whether a `-P <arg>` value names a Combine/declarative `PhysicsModel` (as opposed to a `MultiDimFit` POI name).
fn is_physics_model_arg(arg: &str) -> bool {
    let trimmed = arg.trim();
    if trimmed.contains(':') {
        return true;
    }
    if Path::new(trimmed)
        .extension()
        .is_some_and(|e| e.eq_ignore_ascii_case("toml") || e.eq_ignore_ascii_case("json"))
    {
        return true;
    }
    matches!(
        trimmed.to_ascii_lowercase().as_str(),
        "default"
            | "defaultmodel"
            | "physicsmodel"
            | "strictsmlikehiggs"
            | "multisignalmodel"
            | "multisignal"
            | "multi_signal"
            | "interferencemodel"
            | "interference"
            | "hh_interference"
            | "higgswidth"
            | "cvcf"
            | "kvkf"
            | "k3"
            | "kappavkappaf"
            | "cvcfinv"
            | "kvkfinv"
            | "k3inv"
            | "c5"
            | "k1"
            | "c7"
            | "k2"
            | "c7inv"
            | "k2inv"
            | "k2undet"
            | "floatingxshiggs"
            | "floating_xs_higgs"
            | "rvrf"
            | "rvrfxshiggs"
            | "rv_rf"
            | "rwzrz"
            | "rwz"
            | "rwzhiggs"
            | "stxs_eft"
            | "stxstoeftmodel"
            | "stxstoeft"
            | "stage0toeft"
            | "stage1toeft"
            | "stage1_1toeft"
            | "allstagestoeft"
            | "stxstosmeftmodel"
            | "stxstosmeft"
            | "smeft"
            | "twohiggs"
            | "twohdm"
            | "2hdm"
            | "higgsplusbsm"
            | "bsm_higgs"
            | "bsmhiggs"
            | "twohiggsunconstrained"
            | "singletmixing"
    )
}

/// Parse Combine's `--rule` option for `AsymptoticLimits`, enforcing `IR-06` (`CLsplusb` refused).
pub(super) fn parse_limit_rule(rule: &str) -> Result<LimitRule, String> {
    if rule.is_empty() {
        return Ok(LimitRule::Cls);
    }
    match HybridRule::parse(rule)? {
        HybridRule::Cls => Ok(LimitRule::Cls),
        HybridRule::Pmu => Ok(LimitRule::Pmu),
    }
}

/// Parse Combine's `--rule` option for `HybridNew`, enforcing `IR-06` (`CLsplusb` refused).
pub(super) fn parse_hybrid_rule(rule: &str) -> Result<HybridRule, String> {
    if rule.is_empty() {
        Ok(HybridRule::Cls)
    } else {
        HybridRule::parse(rule)
    }
}

fn known_minimizer(kind: &str, algo: &str) -> bool {
    MINIMIZERS
        .iter()
        .any(|(k, algos)| *k == kind && algos.contains(&algo))
}

/// One `--cminFallbackAlgo`, read as `CascadeMinimizer::applyOptions` reads it, `Type[,Algo],strategy[:tolerance]`:
/// what follows a `:` or `;` is a tolerance, and the type is then the default one unless one is given; a comma
/// before a digit ends the type, whose first algorithm is taken; any other comma wants the three parts. A
/// fallback is used for nothing here, and Combine stops on one it cannot read.
fn fallback(text: &str, default_kind: &str, default_algo: &str) -> Result<(), String> {
    let (mut kind, mut algo) = ("", text);
    if let Some(at) = algo.find([';', ':']) {
        (kind, algo) = (default_kind, &algo[..at]);
    }
    if let Some(at) = algo.find(',') {
        if algo[at + 1..].starts_with(|c: char| c.is_ascii_digit()) {
            kind = &algo[..at];
            algo = MINIMIZERS
                .iter()
                .find(|(k, _)| *k == kind)
                .map_or(default_algo, |(_, algos)| algos[0]);
        } else {
            let parts: Vec<&str> = algo.split(',').collect();
            if parts.len() != 3 {
                return Err(format!(
                    "The fallback command from --cminFallbackAlgo {text} is malformed. It should be formatted as Type[,Algo],strategy[:tolerance]"
                ));
            }
            (kind, algo) = (parts[0], parts[1]);
        }
    }
    if known_minimizer(kind, algo) {
        Ok(())
    } else {
        Err(format!(
            "The fallback combination of minimizer type/algo {kind}/{algo}, is not recognized. Please check --cminFallbackAlgo again"
        ))
    }
}

/// C's `atoi`, with which Combine reads the value of a define: the digits the text starts with, after any white
/// space and one sign. What follows them is not read (`1.5` and `1x` are 1), a text without a digit there is 0, and
/// a number beyond a `long` is the `long`'s nearest end, of which an `int` keeps the low 32 bits like of any other
/// (`4294967296` is 0).
pub(super) fn atoi(text: &str) -> i32 {
    let text = text.trim_start_matches(|c: char| c == ' ' || ('\t'..='\r').contains(&c));
    let (negative, digits) = match text.strip_prefix('-') {
        Some(digits) => (true, digits),
        None => (false, text.strip_prefix('+').unwrap_or(text)),
    };
    let mut value = 0i64;
    for digit in digits.bytes().take_while(u8::is_ascii_digit) {
        let digit = i64::from(digit - b'0');
        value = if negative {
            value.saturating_mul(10).saturating_sub(digit)
        } else {
            value.saturating_mul(10).saturating_add(digit)
        };
    }
    value as i32
}

/// Parse Combine's CLI arguments using Boost `program_options` semantics.
pub(super) fn parse(args: &[String]) -> Result<Options, String> {
    let mut o = Options {
        name: "Test".into(),
        mass: 120.0,
        seed: 123456,
        systematics: true,
        minos: "poi".into(),
        run: "both".into(),
        points: 50,
        shape_toys: 2000,
        cl: f64::from(0.95f32),
        tolerance: 0.1,
        qtilde: true,
        use_minos: true,
        cls_acc: 0.005,
        continuation: true,
        ..Default::default()
    };
    let mut seen: Vec<String> = Vec::new();
    let mut i = 0;
    let mut options_over = false;
    let mut refused = Refused::default();
    // The runtime defines: a name, its value, where it stands and how it was given
    let mut defines: Vec<(String, i32, usize, String)> = Vec::new();
    let (mut minimizer, mut algorithm, mut fallbacks) =
        (String::from("Minuit2"), String::from("Migrad"), Vec::new());
    let mut tolerance_set = false;
    // MultiDimFit has an option `-P` of its own. Combine knows its method before it reads that method's options,
    // from a first reading of the command line with the options every method has.
    let detected_method = prescan_method(args);
    let multi = detected_method.as_deref() == Some("MultiDimFit");
    let missing = |name: &str| format!("the required argument for option '{name}' is missing");
    // The word after an option that takes a value. boost tries it as an option first: a long one that ends in its
    // `=` stops it there, under the name of the option before; one of the short options is no value; any other
    // word is
    let value = |i: &mut usize, name: &str| -> Result<String, String> {
        *i += 1;
        match args.get(*i) {
            Some(next)
                if next.len() > 2
                    && next.starts_with("--")
                    && next.find('=') == Some(next.len() - 1) =>
            {
                Err(nothing_after_equals(name))
            }
            Some(next) if SHORT_OPTIONS.contains(&next.as_str()) => Err(missing(name)),
            Some(next) if multi && next == "-P" && !NUMBERS_OF_EVERY_METHOD.contains(&name) => {
                Err(missing(name))
            }
            Some(next) => Ok(next.clone()),
            None => Err(missing(name)),
        }
    };
    while i < args.len() {
        let word = &args[i];
        refused.at = i;
        // boost's rules. After a bare `--` every word is the datacard's, and so is a word that is no option. A
        // long option has its value after `=` or in the next word; a short one takes the rest of its own word, an
        // `=` included: `-m125` is the mass 125, `-n=x` the name "=x", and `-m=125` no number
        if word == "--" && !options_over {
            options_over = true;
            i += 1;
            continue;
        }
        let (flag, inline) = if options_over || !word.starts_with('-') || word == "-" {
            ("--datacard".to_string(), Some(word.clone()))
        } else if word.starts_with("--") {
            match word.split_once('=') {
                Some((f, "")) => return Err(nothing_after_equals(f)),
                Some((f, v)) => (f.to_string(), Some(v.to_string())),
                None => (word.clone(), None),
            }
        } else {
            let mut letters = word.chars().skip(1);
            let short = format!("-{}", letters.next().unwrap_or('-'));
            let rest: String = letters.collect();
            (short, (!rest.is_empty()).then_some(rest))
        };
        let (name, repeatable): (&str, bool) = if flag == "-P" {
            ("-P", true)
        } else if flag == "-g" && detected_method.as_deref() == Some("ChannelCompatibilityCheck") {
            ("--group", true)
        } else if flag == "--no-continuation" {
            ("--no-continuation", false)
        } else if flag == "--continuation" {
            ("--continuation", false)
        } else if flag.starts_with("--") {
            let spec = quirks::resolve_long_option_for_method(
                &flag,
                detected_method.as_deref(),
                COMBINE_OPTIONS,
            )
            .map_err(|e| e.to_string())?;
            (spec.long, spec.is_repeatable())
        } else {
            match quirks::resolve_short_option(&flag, COMBINE_OPTIONS) {
                Some(spec) => (spec.long, spec.is_repeatable()),
                None => {
                    return Err(format!(
                        "{flag}: not supported; stopping rather than ignoring it"
                    ))
                }
            }
        };
        if seen.iter().any(|s| s == name) && !repeatable {
            return Err(format!(
                "option '{name}' cannot be specified more than once"
            ));
        }
        seen.push(name.to_string());
        let val = |i: &mut usize| inline.clone().map(Ok).unwrap_or_else(|| value(i, name));
        // an option without a value takes none: `--toysFrequentist=0` stops Combine too
        let bare = || {
            if inline.is_some() {
                Err(format!("option '{name}' does not take any arguments"))
            } else {
                Ok(true)
            }
        };
        match name {
            "--help" => o.help = bare()?,
            "--method" => {
                o.method = val(&mut i)?;
                o.method_given = true;
            }
            "--quirks" => {
                let text = val(&mut i)?;
                match QuirkCliAction::parse(&text)? {
                    QuirkCliAction::Mode(mode) => o.quirks = QuirkTracker::new(mode),
                    QuirkCliAction::List => o.list_quirks = true,
                }
            }
            "--combine-filenames" => o.combine_filenames = bare()?,
            "--systematics" => o.systematics = truth(name, &val(&mut i)?)?,
            "--minos" => o.minos = val(&mut i)?,
            "--startFromPreFit" => {
                o.start_from_prefit = optional_truth(args, &mut i, name, &inline)?;
            }
            "--stepSize" | "--setRobustFitTolerance" | "--setCrossingTolerance" => {
                // Boost parses these as `float`, accepting spelled-out `inf`/`nan` and subnormal
                // floats; Combine falls back to its default when non-finite or non-positive.
                let text = val(&mut i)?;
                let v = read_by_boost(&text, true).ok_or_else(|| invalid(name, &text))?;
                if v.is_finite() && v > 0.0 {
                    match name {
                        "--stepSize" => o.step_size = Some(v),
                        "--setRobustFitTolerance" => o.robust_fit_tolerance = Some(v),
                        _ => o.crossing_tolerance = Some(v),
                    }
                }
            }
            "--datacard" => o.card = val(&mut i)?,
            "--dataset" => o.dataset_name = Some(val(&mut i)?),
            "--name" => o.name = val(&mut i)?,
            "--mass" => {
                let text = val(&mut i)?;
                let parsed = refused.keep(float("-m", name, &text)?);
                o.mass = parsed as f32;
                o.mass_given = true;
                o.mass_exact = text
                    .parse::<f64>()
                    .ok()
                    .filter(|v| v.is_finite())
                    .or(Some(parsed));
            }
            "--toys" => o.toys = i64::from(whole::<i32>(name, &val(&mut i)?)?),
            "--toysH" => {
                let text = val(&mut i)?;
                let n = whole::<i32>(name, &text)?;
                o.toys_h = Some(
                    refused.keep(
                        usize::try_from(n)
                            .ok()
                            .filter(|&k| k > 0)
                            .ok_or_else(|| format!("--toysH {text}: out of range")),
                    ),
                );
            }
            "--seed" => o.seed = whole(name, &val(&mut i)?)?,
            "--cl" => {
                o.cl = refused.keep(single(name, &val(&mut i)?)?);
                o.cl_given = true;
            }
            "--expectSignal" => o.expect_signal = Some(refused.keep(single(name, &val(&mut i)?)?)),
            "--run" => o.run = val(&mut i)?,
            "--noFitAsimov" => o.no_fit_asimov = bare()?,
            "--bypassFrequentistFit" => o.bypass_frequentist_fit = bare()?,
            "-P" => o.p_flags.push(val(&mut i)?),
            "--physicsModel" => o.physics_model = Some(val(&mut i)?),
            "--physics-model-file" => o.physics_model_file = Some(val(&mut i)?),
            "--PO" => o.physics_options.push(val(&mut i)?),
            "--parameters" => {
                let text = val(&mut i)?;
                for part in text.split(',').map(str::trim).filter(|s| !s.is_empty()) {
                    o.mdf_parameters.push(part.to_string());
                }
            }
            "--channel-masks" => o.channel_masks = bare()?,
            "--uncapped" => o.uncapped = truth(name, &val(&mut i)?)?,
            "--pvalue" => o.pvalue = bare()?,
            "--signalForSignificance" => {
                o.signal_for_significance = refused.keep(single(name, &val(&mut i)?)?);
                o.signal_for_significance_given = true;
            }
            "--useMinos" => o.use_minos = bare()?,
            "--qtilde" => o.qtilde = truth(name, &val(&mut i)?)?,
            "--rule" => o.rule = val(&mut i)?,
            "--signalStrengthForExpected" => {
                o.signal_for_expected = refused.keep(single(name, &val(&mut i)?)?);
            }
            "--singlePoint" => o.single_point = Some(refused.keep(single(name, &val(&mut i)?)?)),
            "--getLimitFromGrid" => {
                o.get_limit_from_grid_flag = true;
                if let Some(v) = inline {
                    o.get_limit_from_grid.push(v);
                } else if let Some(next) = args.get(i + 1) {
                    let looks_like_grid = !next.starts_with('-')
                        && (next.contains(',')
                            || next.contains(' ')
                            || next.ends_with(".json")
                            || next.ends_with(".root"));
                    if looks_like_grid {
                        i += 1;
                        o.get_limit_from_grid.push(next.clone());
                    }
                }
            }
            "--floatOtherPOIs" => o.float_other_pois = truth(name, &val(&mut i)?)?,
            "--fastScan" => o.fast_scan = bare()?,
            "--skipInitialFit" => o.skip_initial_fit = bare()?,
            "--fixedPointPOIs" => {
                let text = val(&mut i)?;
                o.fixed_point_pois = refused.keep(pairs(&text));
            }
            "--fromfile" => o.from_file = Some(val(&mut i)?),
            "--autoBoundsPOIs" => {
                let text = val(&mut i)?;
                for part in text.split(',').map(str::trim).filter(|s| !s.is_empty()) {
                    o.auto_bounds_pois.push(part.to_string());
                }
            }
            "--autoMaxPOIs" => {
                let text = val(&mut i)?;
                for part in text.split(',').map(str::trim).filter(|s| !s.is_empty()) {
                    o.auto_max_pois.push(part.to_string());
                }
            }
            "--gridPoints" => {
                let text = val(&mut i)?;
                let parsed: Result<Vec<usize>, String> = text
                    .split(',')
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .map(|p| {
                        p.parse::<usize>().ok().filter(|&n| n > 0).ok_or_else(|| {
                            format!(
                                "--gridPoints {text}: expected comma-separated positive integers"
                            )
                        })
                    })
                    .collect();
                o.grid_points = refused.keep(parsed);
            }
            "--LHCmode" => o.lhc_mode = val(&mut i)?,
            "--testStat" => o.test_stat = val(&mut i)?,
            "--frequentist" => o.frequentist = bare()?,
            "--generateNuisances" => o.generate_nuisances = Some(truth(name, &val(&mut i)?)?),
            "--fitNuisances" => o.fit_nuisances = Some(truth(name, &val(&mut i)?)?),
            "--fork" => {
                let text = val(&mut i)?;
                let n = whole::<i32>(name, &text)?;
                o.fork = Some(refused.keep(
                    usize::try_from(n).map_err(|_| format!("--fork {text}: must be non-negative")),
                ));
            }
            "--toysFrequentist" => o.toys_frequentist = bare()?,
            "--toysNoSystematics" => o.toys_no_systematics = bare()?,
            "--toysPriorPredictive" => o.toys_prior_predictive = bare()?,
            "--clsAcc" => o.cls_acc = refused.keep(real(name, name, &val(&mut i)?, false)?),
            "--fullBToys" => o.full_b_toys = bare()?,
            "--saveHybridResult" => o.save_hybrid_result = bare()?,
            "--saveGrid" => o.save_grid = Some(val(&mut i)?),
            "--readHybridResults" => o.read_hybrid_results = bare()?,
            "--grid" => o.grid_files.push(val(&mut i)?),
            "--expectedFromGrid" => {
                o.expected_from_grid = Some(refused.keep(single(name, &val(&mut i)?)?));
            }
            "--significance" => o.significance_flag = bare()?,
            "--lowerLimit" => o.lower_limit = bare()?,
            "--saveToys" => o.save_toys = bare()?,
            "--toysFile" => o.toys_file = Some(val(&mut i)?),
            "--pickToy" => {
                let text = val(&mut i)?;
                o.pick_toy = Some(whole::<usize>(name, &text)?);
            }
            "--setParameters" => {
                let text = val(&mut i)?;
                o.set = refused.keep(pairs(&text));
                o.set_parameters_raw.push(text);
            }
            "--freezeParameters" => {
                let text = val(&mut i)?;
                o.freeze = refused.keep(split_top_level(&text, ',').map(|parts| {
                    parts
                        .into_iter()
                        .map(str::trim)
                        .filter(|k| !k.is_empty())
                        .map(String::from)
                        .collect()
                }));
                o.freeze_parameters_raw.push(text);
            }
            "--floatParameters" => o.float_parameters.push(val(&mut i)?),
            "--freezeNuisanceGroups" => o.freeze_nuisance_groups.push(val(&mut i)?),
            "--freezeWithAttributes" => o.freeze_with_attributes.push(val(&mut i)?),
            "--floatAllNuisances" => o.float_all_nuisances = truth(name, &val(&mut i)?)?,
            "--redefineSignalPOIs" => o.redefine_signal_pois.push(val(&mut i)?),
            "--X-assign-flatParam-prior" => o.assign_flat_param_prior = bare()?,
            "--setParameterRanges" => {
                let text = val(&mut i)?;
                let parse_ranges = || -> Result<Vec<(String, f64, f64)>, String> {
                    let mut ranges = Vec::new();
                    for part in split_top_level(&text, ':')? {
                        let wrong = || {
                            format!(
                                "--setParameterRanges {text}: expected name=lo,hi[:name=lo,hi...]"
                            )
                        };
                        let (k, r) = part.split_once('=').ok_or_else(wrong)?;
                        let (a, b) = r.split_once(',').ok_or_else(wrong)?;
                        let k = k.trim();
                        let (a, b) = (
                            range_end(&format!("--setParameterRanges {k}="), a)?,
                            range_end(&format!("--setParameterRanges {k}="), b)?,
                        );
                        if a > b {
                            return Err(format!("--setParameterRanges {k}={a},{b}: not a range"));
                        }
                        ranges.push((k.into(), a, b));
                    }
                    Ok(ranges)
                };
                o.ranges.extend(refused.keep(parse_ranges()));
                o.set_parameter_ranges_raw.push(text);
            }
            "--rMin" => {
                let v = refused.keep(single("--rMin", &val(&mut i)?)?);
                o.r_min = Some(v);
            }
            "--rMax" => o.r_max = Some(refused.keep(single("--rMax", &val(&mut i)?)?)),
            "--saveWorkspace" => o.save_workspace = bare()?,
            "--snapshotName" => o.snapshot_name = val(&mut i)?,
            "--snapshotFile" => o.snapshot_file = Some(val(&mut i)?),
            "--overrideSnapshotMass" => o.override_snapshot_mass = bare()?,
            "--workspaceName" => o.workspace_name = val(&mut i)?,
            "--algo" => {
                o.algo = val(&mut i)?;
                o.algo_given = true;
                o.algo_long = false;
            }
            "--algorithm" => {
                o.algo = val(&mut i)?;
                o.algo_given = true;
                o.algo_long = true;
            }
            "--points" => {
                // (an `unsigned int`, into which boost reads `-1` as 4294967295, and `-0` as 0)
                let text = val(&mut i)?;
                o.points_given = true;
                match text
                    .strip_prefix('-')
                    .filter(|m| m.starts_with(|c: char| c.is_ascii_digit()))
                    .map(str::parse::<u32>)
                {
                    Some(Ok(0)) => o.points = 0,
                    Some(Ok(_)) => refused.say(format!("--points {text}: out of range")),
                    _ => o.points = whole::<u32>(name, &text)? as usize,
                }
            }
            "--alignEdges" => o.align_edges = truth(name, &val(&mut i)?)?,
            "--squareDistPoiStep" => o.square_dist_poi_step = bare()?,
            "--firstPoint" => {
                let text = val(&mut i)?;
                match text
                    .strip_prefix('-')
                    .filter(|m| m.starts_with(|c: char| c.is_ascii_digit()))
                    .map(str::parse::<u32>)
                {
                    Some(Ok(0)) => o.first_point = Some(0),
                    Some(Ok(_)) => refused.say(format!("--firstPoint {text}: out of range")),
                    _ => o.first_point = Some(whole::<u32>(name, &text)? as usize),
                }
            }
            "--lastPoint" => {
                let text = val(&mut i)?;
                match text
                    .strip_prefix('-')
                    .filter(|m| m.starts_with(|c: char| c.is_ascii_digit()))
                    .map(str::parse::<u32>)
                {
                    Some(Ok(0)) => o.last_point = Some(0),
                    Some(Ok(_)) => refused.say(format!("--lastPoint {text}: out of range")),
                    _ => o.last_point = Some(whole::<u32>(name, &text)? as usize),
                }
            }
            "--saveNLL" => o.save_nll = bare()?,
            "--saveInactivePOI" => o.save_inactive_poi = truth(name, &val(&mut i)?)?,
            "--saveSpecifiedNuis" => o.save_specified_nuis.push(val(&mut i)?),
            "--saveSpecifiedFunc" => o.save_specified_func.push(val(&mut i)?),
            "--saveSpecifiedIndex" => o.save_specified_index.push(val(&mut i)?),
            "--no-continuation" => o.continuation = !bare()?,
            "--continuation" => o.continuation = truth(name, &val(&mut i)?)?,
            "--fixedSignalStrength" => {
                o.fixed_signal = Some(refused.keep(single(name, &val(&mut i)?)?))
            }
            "--skipSBFit" => o.skip_sb = bare()?,
            "--skipBOnlyFit" => o.skip_b = bare()?,
            "--saveShapes" => o.save_shapes = bare()?,
            "--saveWithUncertainties" => o.with_uncertainties = bare()?,
            // Keep `--do95` accepting both bare and `0|1` for backward compatibility with existing Wave 3 CLI invocations.
            "--do95" => o.do95 = optional_truth(args, &mut i, name, &inline)?,
            "--saveNormalizations" => o.save_normalizations = bare()?,
            "--savePredictionsPerToy" => o.save_predictions_per_toy = bare()?,
            "--initFromBonly" => o.init_from_bonly = bare()?,
            "--numToysForShapes" => {
                // (an `int` in Combine, which makes no toy at all for a negative one)
                let text = val(&mut i)?;
                o.shape_toys_given = true;
                o.shape_toys = refused.keep(
                    usize::try_from(whole::<i32>(name, &text)?)
                        .map_err(|_| format!("--numToysForShapes {text}: out of range")),
                );
            }
            "--robustHesse" => o.robust_hesse = truth(name, &val(&mut i)?)?,
            "--robustHesseSave" => {
                o.robust_hesse = true;
                o.robust_hesse_save = Some(PathBuf::from(val(&mut i)?));
            }
            "--robustHesseLoad" => {
                o.robust_hesse = true;
                o.robust_hesse_load = Some(PathBuf::from(val(&mut i)?));
            }
            "--robustFit" => o.robust_fit = truth(name, &val(&mut i)?)?,
            "--cminDefaultMinimizerType" => {
                minimizer = val(&mut i)?;
                push_unique_str(&mut o.ignored_tuning_options, name);
            }
            "--cminDefaultMinimizerAlgo" => {
                algorithm = val(&mut i)?;
                push_unique_str(&mut o.ignored_tuning_options, name);
            }
            "--cminFallbackAlgo" => {
                fallbacks.push(val(&mut i)?);
                push_unique_str(&mut o.ignored_tuning_options, name);
            }
            "--deepest" => o.deepest = bare()?,
            "--runawayScan" => o.runaway_scan = bare()?,
            "--noRunawayScan" => o.no_scan = bare()?,
            "--X-rtd" => {
                // (a value is what C's `atoi` reads of it, and of a define given again the last one counts)
                let text = val(&mut i)?;
                let (name, value) = text.split_once('=').unwrap_or((text.as_str(), "1"));
                let parsed_val = if is_semantic_rtd_key(name) {
                    parse_semantic_rtd_int(value)
                } else {
                    atoi(value)
                };
                defines.retain(|(given, ..)| {
                    if is_semantic_rtd_key(name) && is_semantic_rtd_key(given) {
                        !given.eq_ignore_ascii_case(name)
                    } else {
                        given != name
                    }
                });
                defines.push((name.to_string(), parsed_val, refused.at, text.clone()));
            }
            "--prior" => o.prior = val(&mut i)?,
            "--tries" => {
                let text = val(&mut i)?;
                let n = whole::<i32>(name, &text)?;
                o.tries = Some(
                    refused.keep(
                        usize::try_from(n)
                            .ok()
                            .filter(|&k| k > 0)
                            .ok_or_else(|| format!("--tries {text}: out of range")),
                    ),
                );
            }
            "--iterations" => {
                let text = val(&mut i)?;
                let n = whole::<i32>(name, &text)?;
                o.iterations = Some(
                    refused.keep(
                        usize::try_from(n)
                            .ok()
                            .filter(|&k| k > 0)
                            .ok_or_else(|| format!("--iterations {text}: out of range")),
                    ),
                );
            }
            "--burnInSteps" => {
                let text = val(&mut i)?;
                let n = whole::<i32>(name, &text)?;
                o.burn_in_steps = Some(
                    refused.keep(
                        usize::try_from(n)
                            .ok()
                            .ok_or_else(|| format!("--burnInSteps {text}: out of range")),
                    ),
                );
            }
            "--proposal" => o.proposal = val(&mut i)?,
            "--saveChain" => o.save_chain = bare()?,
            "--group" => o.ccc_groups.push(val(&mut i)?),
            "--keyword-value" => {
                let text = val(&mut i)?;
                match text.split_once('=') {
                    Some((k, v)) if !k.is_empty() => {
                        if matches!(k, "PROCESS" | "CHANNEL" | "SYSTEMATIC" | "MASS") {
                            refused.say(format!(
                                "--keyword-value {text}: '{k}' is a protected keyword (PROCESS, CHANNEL, SYSTEMATIC, MASS cannot be overridden)"
                            ));
                        } else if let Some(existing) =
                            o.keyword_values.iter_mut().find(|(ek, _)| ek == k)
                        {
                            existing.1 = v.to_string();
                        } else {
                            o.keyword_values.push((k.to_string(), v.to_string()));
                        }
                    }
                    _ => refused.say(format!("--keyword-value {text}: expected KEY=VAL")),
                }
            }
            "--trackParameters" => o.track_parameters.push(val(&mut i)?),
            "--trackErrors" => o.track_errors.push(val(&mut i)?),
            "--rAbsAcc"
            | "--rRelAcc"
            | "--cminDefaultMinimizerTolerance"
            | "--cminDiscreteMinTol" => {
                // (doubles in Combine)
                let v = refused.keep(real(name, name, &val(&mut i)?, false)?);
                match name {
                    "--rAbsAcc" => o.r_abs_acc = Some(v),
                    "--rRelAcc" => o.r_rel_acc = Some(v),
                    "--cminDiscreteMinTol" => {
                        if v < 0.0 {
                            refused.say(format!(
                                "--cminDiscreteMinTol {}: must be non-negative",
                                g(v, 6)
                            ));
                        } else {
                            o.cmin_discrete_min_tol = Some(v);
                        }
                    }
                    _ => {
                        o.tolerance = v;
                        tolerance_set = true;
                    }
                }
            }
            f if IGNORED_FLAGS.contains(&f) => {
                bare()?;
                push_unique_str(&mut o.ignored_tuning_options, f);
            }
            f => match IGNORED_WITH_VALUE.iter().find(|(known, _)| *known == f) {
                Some((_, reads)) => {
                    inert(f, *reads, &val(&mut i)?)?;
                    if f != "--verbose" {
                        push_unique_str(&mut o.ignored_tuning_options, f);
                    }
                }
                None => {
                    return Err(format!(
                        "{f}: not supported; stopping rather than ignoring it"
                    ))
                }
            },
        }
        i += 1;
    }
    // (Combine checks its minimisers once the line is read and it has its method: `main` stops the run there)
    o.unknown_minimizer = if known_minimizer(&minimizer, &algorithm) {
        fallbacks
            .iter()
            .find_map(|text| fallback(text, &minimizer, &algorithm).err())
    } else {
        Some(format!(
            "The combination of minimizer type/algo {minimizer}/{algorithm}, is not recognized. Please set these with --cminDefaultMinimizerType and --cminDefaultMinimizerAlgo"
        ))
    };
    // (a line without a datacard: `main`, which looks for the method first, as Combine does)
    if o.method.is_empty() {
        o.method = "AsymptoticLimits".into();
    }
    if !matches!(
        o.method.as_str(),
        "AsymptoticLimits" | "HybridNew" | "FeldmanCousins"
    ) {
        if o.r_abs_acc.is_some() {
            push_unique_str(&mut o.ignored_tuning_options, "--rAbsAcc");
        }
        if o.r_rel_acc.is_some() {
            push_unique_str(&mut o.ignored_tuning_options, "--rRelAcc");
        }
    }
    let uses_robust_crossing = (matches!(o.method.as_str(), "FitDiagnostics" | "MaxLikelihoodFit")
        && o.robust_fit)
        || o.method == "MultiDimFit";
    if o.step_size.is_some() && !uses_robust_crossing {
        push_unique_str(&mut o.ignored_tuning_options, "--stepSize");
    }
    if o.robust_fit_tolerance.is_some() && !uses_robust_crossing {
        push_unique_str(&mut o.ignored_tuning_options, "--setRobustFitTolerance");
    }
    if o.crossing_tolerance.is_some()
        && !matches!(
            o.method.as_str(),
            "FitDiagnostics" | "MaxLikelihoodFit" | "MultiDimFit"
        )
    {
        push_unique_str(&mut o.ignored_tuning_options, "--setCrossingTolerance");
    }
    if tolerance_set && o.method != "AsymptoticLimits" {
        push_unique_str(
            &mut o.ignored_tuning_options,
            "--cminDefaultMinimizerTolerance",
        );
    }
    // Disambiguate `-P`: on MultiDimFit a PhysicsModel name/path selects the physics model while any other `-P`
    // selects a scanned parameter (`--parameters`). On all other methods `-P` selects `--physicsModel`.
    let raw_p = std::mem::take(&mut o.p_flags);
    if o.method == "MultiDimFit" {
        for p in raw_p {
            if o.physics_model.is_none()
                && o.physics_model_file.is_none()
                && is_physics_model_arg(&p)
            {
                o.physics_model = Some(p);
            } else {
                for part in p.split(',').map(str::trim).filter(|s| !s.is_empty()) {
                    o.mdf_parameters.push(part.to_string());
                }
            }
        }
    } else {
        if raw_p.len() > 1 {
            return Err("option '-P' cannot be specified more than once".into());
        }
        if let Some(p) = raw_p.into_iter().next() {
            if o.physics_model.is_some() {
                return Err("option '--physicsModel' cannot be specified more than once".into());
            }
            o.physics_model = Some(p);
        }
    }
    if o.physics_model.is_some() && o.physics_model_file.is_some() {
        refused.say("cannot specify both -P/--physicsModel and --physics-model-file".into());
    }
    if o.toys_frequentist && o.toys_no_systematics {
        refused.say("cannot combine --toysFrequentist and --toysNoSystematics".into());
    }
    if o.algo_long && o.method != "GoodnessOfFit" {
        return Err(format!(
            "unrecognised option '--algorithm' (-M {} takes --algo)",
            o.method
        ));
    }
    if o.r_max.is_some_and(|top| top <= o.r_min.unwrap_or(0.0)) {
        refused.say(format!(
            "--rMax {}: not above the lower end of r's range, {}",
            g(o.r_max.unwrap_or(0.0), 6),
            g(o.r_min.unwrap_or(0.0), 6)
        ));
    }
    let mut semantic_rtd_flags: Vec<String> = Vec::new();
    for (name, value, at, text) in &defines {
        if is_semantic_rtd_key(name) {
            if name.eq_ignore_ascii_case("GENTLE_LEE") && *value != 0 {
                refused.say_at(
                    *at,
                    format!(
                        "--X-rtd {text}: GENTLE_LEE is not yet wired into the likelihood; stopping rather than silently ignoring it"
                    ),
                );
                continue;
            }
            push_unique_str(&mut o.rtd_explicit_keys, name);
            semantic_rtd_flags.push(format!("{name}={}", if *value != 0 { "1" } else { "0" }));
            continue;
        }
        match runtime_define(name, *value) {
            // One of the defines that choose how Combine minimises decides what its minimiser has: without the
            // analytic minimisation the bins' MC-statistics parameters are Minuit's
            Some(on) => {
                o.no_analytic |= on && name == "MINIMIZER_no_analytic";
                if on && name.starts_with("FITTER_") {
                    o.rtd_warnings.push(format!(
                        "combine: warning: --X-rtd {text}: Combine fitter-tuning flag has no effect in hep-combine (intervals use exact profile crossings)"
                    ));
                } else {
                    let silent_rtd = name == "MINIMIZER_no_analytic"
                        || name.starts_with("DEBUG_")
                        || name.starts_with("DBG_")
                        || (!on
                            && matches!(
                                name.as_str(),
                                "NO_INITIAL_SNAP"
                                    | "SETPARAMETERS_AFTER_NLL"
                                    | "PLTSO_FULL_RESCAN"
                                    | "ADD_DISCRETE_FALLBACK"
                            ));
                    if !silent_rtd {
                        push_unique_str(&mut o.ignored_tuning_options, &format!("--X-rtd {text}"));
                    }
                }
            }
            None => refused.say_at(
                *at,
                format!(
                    "--X-rtd {text}: not supported; it may change what Combine computes, and is not ignored"
                ),
            ),
        }
    }
    if !semantic_rtd_flags.is_empty() {
        o.rtd = SemanticRtdConfig::parse_rtd_flags(&semantic_rtd_flags).unwrap_or_default();
    }
    o.refused = refused.first.map(|(_, what)| what);
    if o.seed == -1 {
        // Combine asks OpenSSL for a seed; the keys of the standard library's hasher are the system's random numbers
        use std::hash::{BuildHasher, Hasher};
        o.seed = std::collections::hash_map::RandomState::new()
            .build_hasher()
            .finish() as i32;
    }
    Ok(o)
}

/// What stops Combine where its method reads its own options, once the names of the minimisers are checked ("Error
/// when configuring the algorithm"): a `--run` that AsymptoticLimits does not have, an `--algo` that MultiDimFit or
/// GoodnessOfFit does not have (GoodnessOfFit has none of its own, and stops without one). An algorithm that Combine
/// has and this tool does not (`--algo grid3x3`) is refused where the method runs.
pub(super) fn unknown_to_the_method(o: &Options) -> Option<String> {
    if !matches!(
        o.minos.to_ascii_lowercase().as_str(),
        "none" | "poi" | "all"
    ) {
        return Some(format!("--minos {}: expected none, poi, or all", o.minos));
    }
    let algo = o.algo.as_str();
    match o.method.as_str() {
        "AsymptoticLimits" => {
            if !matches!(o.run.as_str(), "both" | "observed" | "blind" | "expected") {
                return Some(format!(
                    "--run {}: expected both, observed, expected or blind",
                    o.run
                ));
            }
            if !o.rule.is_empty() {
                if let Err(e) = parse_limit_rule(&o.rule) {
                    return Some(e);
                }
            }
            None
        }
        "MultiDimFit"
            if o.algo_given
                && !matches!(
                    algo,
                    "none"
                        | "singles"
                        | "cross"
                        | "grid"
                        | "grid3x3"
                        | "fixed"
                        | "random"
                        | "contour2d"
                        | "stitch2d"
                        | "impact"
                        | "fromfile"
                        | "mus"
                ) =>
        {
            Some(format!(
                "MultiDimFit --algo {algo}: no algorithm of Combine's (none, singles, grid, cross, contour2d, random, fixed, fromfile, impact, mus are supported here)"
            ))
        }
        "GoodnessOfFit" if !is_valid_gof_algo(algo) => Some(format!(
            "GoodnessOfFit --algo {algo:?}: Combine has saturated, KS and AD"
        )),
        "BayesianSimple" | "BayesianToyMC" => {
            if !o.prior.is_empty() {
                if let Err(e) = parse_prior_kind(&o.prior) {
                    return Some(e);
                }
            }
            None
        }
        "MarkovChainMC" => {
            if !o.prior.is_empty() {
                if let Err(e) = parse_prior_kind(&o.prior) {
                    return Some(e);
                }
            }
            if !o.proposal.is_empty() {
                if let Err(e) = parse_proposal_kind(&o.proposal) {
                    return Some(e);
                }
            }
            None
        }
        "ChannelCompatibilityCheck" => {
            for grp in &o.ccc_groups {
                if let Err(e) = parse_ccc_group_spec(grp) {
                    return Some(e);
                }
            }
            None
        }
        "HybridNew" => {
            if !o.rule.is_empty() {
                if let Err(e) = parse_hybrid_rule(&o.rule) {
                    return Some(e);
                }
            }
            if !o.test_stat.is_empty() {
                if let Err(e) = TestStatKind::parse(&o.test_stat) {
                    return Some(e);
                }
            }
            if !o.lhc_mode.is_empty()
                && !matches!(
                    o.lhc_mode.as_str(),
                    "LHC-limits" | "LHC-significance" | "LHC-feldman-cousins"
                )
            {
                return Some(format!(
                    "HybridNew --LHCmode {}: expected LHC-limits, LHC-significance, or LHC-feldman-cousins",
                    o.lhc_mode
                ));
            }
            None
        }
        _ => None,
    }
}

/// Read a `hep_combine_snapshot_v1` JSON file together with its optional `"datacard"` metadata field.
fn read_snapshot_with_datacard(path: &Path) -> Result<(Snapshot, Option<String>), String> {
    let text = std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let val: serde_json::Value =
        serde_json::from_str(&text).map_err(|e| format!("{}: {e}", path.display()))?;
    let snap = Snapshot::from_json(&val).map_err(|e| format!("{}: {e}", path.display()))?;
    let datacard = val
        .get("datacard")
        .and_then(|v| v.as_str())
        .map(String::from);
    Ok((snap, datacard))
}

/// Locate and load any requested snapshot (`--snapshotName` / `--snapshotFile` / `-d *.snapshot.json` /
/// `-d hepCombine*.root` with companion `.snapshot.json`), returning `(datacard_path, Option<Snapshot>)`.
pub(super) fn resolve_snapshot_and_card(o: &Options) -> Result<(String, Option<Snapshot>), String> {
    let want_snapshot = o.snapshot_file.is_some()
        || !o.snapshot_name.is_empty()
        || o.card.ends_with(".snapshot.json")
        || o.card.ends_with(".root");
    if !want_snapshot {
        return Ok((o.card.clone(), None));
    }
    let snap_path = if let Some(file) = &o.snapshot_file {
        PathBuf::from(file)
    } else if o.card.ends_with(".snapshot.json") {
        PathBuf::from(&o.card)
    } else if o.card.ends_with(".root") {
        snapshot_companion_path(Path::new(&o.card))
    } else {
        let mut candidates = vec![
            snapshot_companion_path(Path::new(&o.card)),
            PathBuf::from(&o.snapshot_name),
            PathBuf::from(format!("{}.snapshot.json", o.snapshot_name)),
            snapshot_companion_path(&file_name(o, &o.snapshot_name)),
        ];
        if o.name != "Test" {
            let mut test_o = Options {
                name: "Test".into(),
                mass: o.mass,
                toys: o.toys,
                seed: o.seed,
                combine_filenames: o.combine_filenames,
                keyword_values: o.keyword_values.clone(),
                ..Default::default()
            };
            candidates.push(snapshot_companion_path(&file_name(
                &test_o,
                &o.snapshot_name,
            )));
            test_o.toys = 0;
            test_o.seed = 123456;
            candidates.push(snapshot_companion_path(&file_name(
                &test_o,
                &o.snapshot_name,
            )));
        }
        let mut found = candidates.into_iter().find(|p| p.is_file());
        if found.is_none() {
            if let Ok(entries) = std::fs::read_dir(".") {
                let mut paths: Vec<PathBuf> = entries
                    .flatten()
                    .map(|e| e.path())
                    .filter(|p| {
                        p.file_name()
                            .and_then(|n| n.to_str())
                            .is_some_and(|n| n.ends_with(".snapshot.json"))
                    })
                    .collect();
                paths.sort();
                for p in paths {
                    if let Ok((s, _)) = read_snapshot_with_datacard(&p) {
                        if s.label == o.snapshot_name {
                            found = Some(p);
                            break;
                        }
                    }
                }
            }
        }
        found.ok_or_else(|| {
            format!(
                "--snapshotName '{}': no matching .snapshot.json found (pass -d <file>.root, -d <file>.snapshot.json, or --snapshotFile <path>)",
                o.snapshot_name
            )
        })?
    };
    let (snap, embedded_card) = read_snapshot_with_datacard(&snap_path)?;
    if !o.snapshot_name.is_empty()
        && !snap.label.is_empty()
        && snap.label != o.snapshot_name
        && Path::new(&o.snapshot_name) != snap_path
    {
        return Err(format!(
            "--snapshotName '{}': snapshot {} has label '{}'",
            o.snapshot_name,
            snap_path.display(),
            snap.label
        ));
    }
    let card_path = if o.card.ends_with(".snapshot.json") || o.card.ends_with(".root") {
        embedded_card.ok_or_else(|| {
            format!(
                "{}: snapshot does not record its source datacard; pass -d <card.txt> --snapshotFile {}",
                snap_path.display(),
                snap_path.display()
            )
        })?
    } else {
        o.card.clone()
    };
    Ok((card_path, Some(snap)))
}

/// Substitute `$KEY` (word-boundary terminated) and `${KEY}` macros in datacard text.
pub(super) fn substitute_keywords(text: &str, kvs: &[(String, String)]) -> String {
    let mut out = text.to_string();
    for (k, v) in kvs {
        out = out.replace(&format!("${{{k}}}"), v);
        let needle = format!("${k}");
        let mut replaced = String::with_capacity(out.len());
        let mut rest = out.as_str();
        while let Some(pos) = rest.find(&needle) {
            replaced.push_str(&rest[..pos]);
            let after = &rest[pos + needle.len()..];
            let boundary = after
                .chars()
                .next()
                .is_none_or(|c| !(c.is_ascii_alphanumeric() || c == '_'));
            if boundary {
                replaced.push_str(v);
            } else {
                replaced.push_str(&needle);
            }
            rest = after;
        }
        replaced.push_str(rest);
        out = replaced;
    }
    out
}

/// Read a datacard (applying any `--keyword-value` substitutions) and expand shapes into `(raw_card, expanded_card, model)`.
pub(super) fn load_card_with_keywords(
    path: &str,
    mass: &str,
    kvs: &[(String, String)],
) -> Result<(Datacard, Datacard, Model), String> {
    let raw = if kvs.is_empty() {
        crate::read(path).map_err(|e| e.to_string())?
    } else {
        let text = std::fs::read_to_string(path).map_err(|e| format!("{path}: {e}"))?;
        let substituted = substitute_keywords(&text, kvs);
        crate::datacard::parse(path, &substituted).map_err(|e| e.to_string())?
    };
    if let Some((expanded, mc, extra)) = crate::shapes::expand(&raw, mass, &crate::quiet)? {
        let model = Model::build(&expanded, Some(&mc), Some(extra))?;
        return Ok((raw, expanded, model));
    }
    let model = Model::new(&raw, None)?;
    Ok((raw.clone(), raw, model))
}

/// Unified parameter handle across binned [`Model`] and workspace [`DiscreteModel`] targets (`ARCH-03`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum TargetParam {
    /// Continuous model parameter (`Model::names` / `DiscreteModel::base.names`).
    Param(usize),
    /// Binned Barlow–Beeston-lite bin parameter (`Model` only).
    BbBin(usize),
    /// Discrete `RooMultiPdf` category index (`DiscreteModel` only).
    DiscreteSlot(usize),
}

/// Shared option-application target implemented by BOTH binned [`Model`] and workspace
/// [`DiscreteModel`] so `--rMin`/`--rMax`, `--setParameterRanges`, `--setParameters`, `mask_*=1`,
/// `--redefineSignalPOIs`, `--floatParameters`, `--freezeParameters`, `--freezeNuisanceGroups`,
/// `--freezeWithAttributes`, and `--floatAllNuisances` execute through ONE canonical precedence path
/// (`ARCH-03`).
trait CombineOptionTarget {
    fn primary_poi(&self) -> Result<(usize, String), String>;
    fn poi_indices(&self) -> Vec<usize>;
    fn channel_names(&self) -> Vec<String>;
    fn apply_channel_mask(
        &mut self,
        pattern: &str,
        masked: bool,
        raw_part: &str,
    ) -> Result<(), String>;
    fn has_literal_param(&self, name: &str) -> bool;
    fn all_nuisances(&self) -> Vec<TargetParam>;
    fn is_constant_param(&self, idx: usize) -> bool;
    fn has_flat_nuisance(&self) -> bool {
        false
    }
    fn apply_r_min_max(&mut self, r_min: Option<f64>, r_max: Option<f64>) -> Result<(), String>;
    fn set_bounds(&mut self, p: TargetParam, lo: f64, hi: f64);
    fn set_initial(&mut self, p: TargetParam, val: f64, raw_sel: &str) -> Result<(), String>;
    fn redefine_pois(&mut self, names: &[String]) -> Result<(), String>;
    fn resolve_selector(
        &self,
        token: &str,
        active_nuis: Option<&[TargetParam]>,
        scope_nuisances: bool,
        safe_exclude_flat: bool,
    ) -> Result<(Vec<TargetParam>, bool), String>;
    fn freeze_param(&mut self, p: TargetParam) -> Result<(), String>;
    fn float_param(&mut self, p: TargetParam) -> Result<(), String>;
    fn resolve_nuisance_group(
        &self,
        token: &str,
        active_nuis: &[TargetParam],
    ) -> Result<Vec<TargetParam>, String>;
    fn resolve_with_attributes(
        &self,
        expr: &str,
        active_nuis: &[TargetParam],
    ) -> Result<Vec<TargetParam>, String>;
    fn before_freeze_hook(&mut self, _o: &Options) {}
    fn after_freeze_hook(&mut self, _o: &Options) {}
    fn validate_target_bounds(&self) -> Result<(), String> {
        Ok(())
    }
}

fn parse_bound_end(s: &str, context: &str) -> Result<f64, String> {
    let t = s.trim();
    match t.to_ascii_lowercase().as_str() {
        "-inf" | "-infinity" => Ok(f64::NEG_INFINITY),
        "inf" | "+inf" | "infinity" | "+infinity" => Ok(f64::INFINITY),
        _ => match t.parse::<f64>() {
            Ok(v) if !v.is_nan() => Ok(v),
            _ => Err(format!("{context}: invalid bound '{t}'")),
        },
    }
}

fn parse_finite_param_val(s: &str, context: &str) -> Result<f64, String> {
    let t = s.trim();
    match t.parse::<f64>() {
        Ok(v) if v.is_finite() => Ok(v),
        _ => Err(format!("{context}: invalid number '{t}'")),
    }
}

fn is_selector_pattern(token: &str) -> bool {
    token == "all"
        || token == "allConstrainedNuisances"
        || token.starts_with("rgx{")
        || token.starts_with("var{")
        || token.contains('*')
        || token.contains('?')
}

/// Apply all common Combine `v11.1.0` (+ PR `#1209`) options in exact canonical precedence order
/// onto any [`CombineOptionTarget`] (shared across binned [`Model`] and workspace [`DiscreteModel`],
/// `ARCH-03`).
fn apply_common_combine_options<T: CombineOptionTarget>(
    target: &mut T,
    o: &Options,
    after_r_bounds: impl FnOnce(&mut T) -> Result<(), String>,
) -> Result<(), String> {
    // Step 1: `--rMin` / `--rMax` on primary POI.
    if o.r_min.is_some() || o.r_max.is_some() {
        target.apply_r_min_max(o.r_min, o.r_max)?;
    }

    // Step 2: Optional backend-specific snapshot reload (binned Model only).
    after_r_bounds(target)?;

    // Step 3: `--setParameterRanges` (colon-separated `selector=lo,hi` in exact left-to-right order).
    for expr in &o.set_parameter_ranges_raw {
        for part in split_top_level(expr, ':')? {
            let trimmed = part.trim();
            if trimmed.is_empty() {
                continue;
            }
            let (sel_expr, rhs) = trimmed.split_once('=').ok_or_else(|| {
                format!("--setParameterRanges '{trimmed}': expected selector=lo,hi")
            })?;
            let (lo_s, hi_s) = rhs.split_once(',').ok_or_else(|| {
                format!("--setParameterRanges '{trimmed}': expected selector=lo,hi")
            })?;
            let lo = parse_bound_end(lo_s, "--setParameterRanges")?;
            let hi = parse_bound_end(hi_s, "--setParameterRanges")?;
            if lo > hi {
                return Err(format!(
                    "--setParameterRanges '{trimmed}': lower bound {lo} exceeds upper bound {hi}"
                ));
            }
            for raw_tok in split_top_level(sel_expr, ',')? {
                let tok = raw_tok.trim();
                if tok.is_empty() {
                    continue;
                }
                let (hits, is_pat) = target.resolve_selector(tok, None, false, false)?;
                if !is_pat && hits.is_empty() {
                    return Err(SelectorFlagError::UnknownParameter {
                        flag: SelectorFlag::SetParameterRanges,
                        name: tok.to_string(),
                    }
                    .to_string());
                }
                for p in hits {
                    target.set_bounds(p, lo, hi);
                }
            }
        }
    }

    // Step 4: `--setParameters` (comma-separated `selector=value`, including `mask_<ch>=0|1`,
    // glob `mask_CR_*=1`, regex `rgx{mask_...}=0|1`, discrete indices, and PR #1209 strict range checks).
    let channel_names = target.channel_names();
    for expr in &o.set_parameters_raw {
        for part in split_top_level(expr, ',')? {
            let trimmed = part.trim();
            if trimmed.is_empty() {
                continue;
            }
            let (sel, val_s) = trimmed
                .split_once('=')
                .ok_or_else(|| format!("--setParameters '{trimmed}': expected selector=value"))?;
            let sel = sel.trim();
            let val = parse_finite_param_val(val_s, "--setParameters")?;

            let is_regex = sel.starts_with("rgx{") || sel.starts_with("var{");
            if !is_regex && sel.starts_with("mask_") && !target.has_literal_param(sel) {
                let pat = sel.strip_prefix("mask_").unwrap_or(sel);
                target.apply_channel_mask(pat, val != 0.0, trimmed)?;
                continue;
            }

            if let Some(pat) =
                unwrap_selector_braced(sel, "rgx")?.or(unwrap_selector_braced(sel, "var")?)
            {
                let anchored = format!("^(?:{pat})$");
                let re = regex::Regex::new(&anchored)
                    .map_err(|e| format!("--setParameters invalid regex '{pat}': {e}"))?;
                for ch in &channel_names {
                    let mask_name = format!("mask_{ch}");
                    if re.is_match(&mask_name) {
                        target.apply_channel_mask(ch, val != 0.0, trimmed)?;
                    }
                }
            }

            let (hits, is_pat) = target.resolve_selector(sel, None, false, false)?;
            if !is_pat && hits.is_empty() {
                return Err(SelectorFlagError::UnknownParameter {
                    flag: SelectorFlag::SetParameters,
                    name: sel.to_string(),
                }
                .to_string());
            }
            for p in hits {
                target.set_initial(p, val, sel)?;
            }
        }
    }

    // Step 5: `--redefineSignalPOIs` + ensure all active POIs are floating (`Combine.cc:602-625`).
    let mut redefined = Vec::new();
    for item in &o.redefine_signal_pois {
        for raw in item.split(',') {
            let name = raw.trim();
            if !name.is_empty() && !redefined.iter().any(|p| p == name) {
                redefined.push(name.to_string());
            }
        }
    }
    if !redefined.is_empty() {
        target.redefine_pois(&redefined)?;
    }
    for poi_idx in target.poi_indices() {
        target.float_param(TargetParam::Param(poi_idx))?;
    }

    // Step 6: `--floatParameters` -> `--freezeParameters` -> `--freezeNuisanceGroups`
    // -> `--freezeWithAttributes` -> `--floatAllNuisances`.
    let mut active_nuis = target.all_nuisances();

    // Step 6a: `--floatParameters` (does not alter `active_nuis` for subsequent Steps 6b..6e).
    for expr in &o.float_parameters {
        for raw in split_top_level(expr, ',')? {
            let tok = raw.trim();
            if tok.is_empty() {
                continue;
            }
            let (hits, is_pat) = target.resolve_selector(tok, Some(&active_nuis), true, false)?;
            if !is_pat && hits.is_empty() {
                return Err(SelectorFlagError::UnknownParameter {
                    flag: SelectorFlag::FloatParameters,
                    name: tok.to_string(),
                }
                .to_string());
            }
            for p in hits {
                target.float_param(p)?;
            }
        }
    }

    // Quirk Q005: `lnU`/`shapeU` membership in `allConstrainedNuisances`.
    let has_all_constrained_freeze = o.freeze_parameters_raw.iter().any(|raw| {
        split_top_level(raw, ',')
            .map(|parts| parts.iter().any(|t| t.trim() == "allConstrainedNuisances"))
            .unwrap_or(false)
    });
    let safe_exclude_flat = if has_all_constrained_freeze && target.has_flat_nuisance() {
        if o.quirks.is_strict() {
            o.quirks.emit("Q005");
            false
        } else {
            true
        }
    } else {
        false
    };

    // Hook before Step 6b (used by `DiscreteModel` to snapshot Q007 pre-freeze counts).
    target.before_freeze_hook(o);

    // Step 6b-0: `-S 0` / `--systematics 0` freezes all constrained nuisances (and BB-lite bins).
    if !o.systematics {
        let (hits, _) = target.resolve_selector(
            "allConstrainedNuisances",
            Some(&active_nuis),
            true,
            !o.quirks.is_strict(),
        )?;
        for &p in &hits {
            target.freeze_param(p)?;
        }
        let frozen_set: HashSet<TargetParam> = hits.into_iter().collect();
        active_nuis.retain(|p| !frozen_set.contains(p));
    }

    // Step 6b: `--freezeParameters` (sets constant AND removes from `active_nuis`).
    for expr in &o.freeze_parameters_raw {
        for raw in split_top_level(expr, ',')? {
            let tok = raw.trim();
            if tok.is_empty() {
                continue;
            }
            let (hits, is_pat) =
                target.resolve_selector(tok, Some(&active_nuis), true, safe_exclude_flat)?;
            if !is_pat && hits.is_empty() {
                return Err(SelectorFlagError::UnknownParameter {
                    flag: SelectorFlag::FreezeParameters,
                    name: tok.to_string(),
                }
                .to_string());
            }
            for &p in &hits {
                target.freeze_param(p)?;
            }
            let frozen_set: HashSet<TargetParam> = hits.into_iter().collect();
            active_nuis.retain(|p| !frozen_set.contains(p));
        }
    }

    // Step 6c: `--freezeNuisanceGroups` (sets constant AND removes from `active_nuis`).
    for expr in &o.freeze_nuisance_groups {
        for raw in split_top_level(expr, ',')? {
            let tok = raw.trim();
            if tok.is_empty() {
                continue;
            }
            let hits = target.resolve_nuisance_group(tok, &active_nuis)?;
            for &p in &hits {
                target.freeze_param(p)?;
            }
            let frozen_set: HashSet<TargetParam> = hits.into_iter().collect();
            active_nuis.retain(|p| !frozen_set.contains(p));
        }
    }

    // Step 6d: `--freezeWithAttributes` (sets constant AND removes from `active_nuis`).
    for expr in &o.freeze_with_attributes {
        let hits = target.resolve_with_attributes(expr, &active_nuis)?;
        for &p in &hits {
            target.freeze_param(p)?;
        }
        let frozen_set: HashSet<TargetParam> = hits.into_iter().collect();
        active_nuis.retain(|p| !frozen_set.contains(p));
    }

    // Step 6e: `--floatAllNuisances` (floats only remaining `active_nuis`; cannot undo earlier freezes).
    if o.float_all_nuisances {
        for &p in &active_nuis {
            target.float_param(p)?;
        }
    }

    // Hook after Step 6e (used by `DiscreteModel` to emit/adjust Q007).
    target.after_freeze_hook(o);

    // Step 7: Primary POI freeze rule matching Combine.
    let (poi_idx, poi_name) = target.primary_poi()?;
    if target.is_constant_param(poi_idx) {
        if matches!(o.method.as_str(), "MultiDimFit" | "GoodnessOfFit") {
            let instead = if o.method == "GoodnessOfFit" {
                " (--fixedSignalStrength holds r in the fits of the test)"
            } else {
                ""
            };
            return Err(format!(
                "{} with --freezeParameters {poi_name}: not supported yet{instead}",
                o.method
            ));
        }
        target.float_param(TargetParam::Param(poi_idx))?;
    }

    target.validate_target_bounds()?;
    Ok(())
}

fn to_target_param(p: ParamRef) -> TargetParam {
    match p {
        ParamRef::Param(k) => TargetParam::Param(k),
        ParamRef::BbBin(b) => TargetParam::BbBin(b),
    }
}

fn to_model_param_refs(items: &[TargetParam]) -> Vec<ParamRef> {
    items
        .iter()
        .filter_map(|p| match *p {
            TargetParam::Param(k) => Some(ParamRef::Param(k)),
            TargetParam::BbBin(b) => Some(ParamRef::BbBin(b)),
            TargetParam::DiscreteSlot(_) => None,
        })
        .collect()
}

impl CombineOptionTarget for Model {
    fn primary_poi(&self) -> Result<(usize, String), String> {
        let idx = Model::primary_poi(self);
        Ok((idx, self.poi.clone()))
    }

    fn poi_indices(&self) -> Vec<usize> {
        self.pois.clone()
    }

    fn channel_names(&self) -> Vec<String> {
        let mut out = Vec::new();
        for ch in &self.channel_of {
            if !out.contains(ch) {
                out.push(ch.clone());
            }
        }
        out
    }

    fn apply_channel_mask(
        &mut self,
        pattern: &str,
        masked: bool,
        raw_part: &str,
    ) -> Result<(), String> {
        let has_glob = pattern.contains('*') || pattern.contains('?') || pattern.contains('[');
        if has_glob {
            transfer::apply_channel_masks(self, &[(pattern.to_string(), masked)])?;
            Ok(())
        } else {
            let exists = self.channel_of.iter().any(|c| c == pattern)
                || self.bins.iter().any(|b| b == pattern);
            if !exists {
                return Err(format!(
                    "--setParameters '{raw_part}': unknown channel '{pattern}' for channel mask"
                ));
            }
            self.set_channel_masked(pattern, masked);
            Ok(())
        }
    }

    fn has_literal_param(&self, name: &str) -> bool {
        selector::lookup_literal(self, name).is_some()
    }

    fn all_nuisances(&self) -> Vec<TargetParam> {
        selector::all_nuisances(self)
            .into_iter()
            .map(to_target_param)
            .collect()
    }

    fn is_constant_param(&self, idx: usize) -> bool {
        self.constant.contains(&idx)
    }

    fn has_flat_nuisance(&self) -> bool {
        (0..self.names.len()).any(|k| self.is_flat(k))
    }

    fn apply_r_min_max(&mut self, r_min: Option<f64>, r_max: Option<f64>) -> Result<(), String> {
        let r_idx = Model::primary_poi(self);
        let lo = r_min.unwrap_or(self.bounds[r_idx].0);
        let hi = r_max.unwrap_or(self.bounds[r_idx].1);
        if lo.is_nan() || hi.is_nan() || lo > hi {
            return Err(format!(
                "--rMin/--rMax: invalid range [{lo}, {hi}] for primary POI '{}'",
                self.names[r_idx]
            ));
        }
        self.bounds[r_idx] = (lo, hi);
        if lo.is_finite() && hi.is_finite() {
            self.initial[r_idx] = 0.5 * (lo + hi);
        } else if lo.is_finite() && self.initial[r_idx] < lo {
            self.initial[r_idx] = lo;
        } else if hi.is_finite() && self.initial[r_idx] > hi {
            self.initial[r_idx] = hi;
        }
        Ok(())
    }

    fn set_bounds(&mut self, p: TargetParam, lo: f64, hi: f64) {
        match p {
            TargetParam::Param(k) => self.bounds[k] = (lo, hi),
            TargetParam::BbBin(b) => self.bb_bounds[b] = Some((lo, hi)),
            TargetParam::DiscreteSlot(_) => {}
        }
    }

    fn set_initial(&mut self, p: TargetParam, val: f64, _raw_sel: &str) -> Result<(), String> {
        let pr = match p {
            TargetParam::Param(k) => ParamRef::Param(k),
            TargetParam::BbBin(b) => ParamRef::BbBin(b),
            TargetParam::DiscreteSlot(_) => return Ok(()),
        };
        let (lo, hi) = pr.bounds(self);
        if val < lo || val > hi {
            return Err(format!(
                "--setParameters: value {val} for parameter '{}' is outside its range [{lo}, {hi}]",
                pr.name(self)
            ));
        }
        match pr {
            ParamRef::Param(k) => self.initial[k] = val,
            ParamRef::BbBin(b) => {
                self.bb_initial[b] = val;
                if self.bb_frozen[b].is_some() {
                    self.bb_frozen[b] = Some(val);
                }
            }
        }
        Ok(())
    }

    fn redefine_pois(&mut self, names: &[String]) -> Result<(), String> {
        let mut new_pois = Vec::with_capacity(names.len());
        for name in names {
            let Some(idx) = self.names.iter().position(|n| n == name) else {
                return Err(SelectorFlagError::UnknownParameter {
                    flag: SelectorFlag::RedefineSignalPois,
                    name: name.clone(),
                }
                .to_string());
            };
            if !new_pois.contains(&idx) {
                new_pois.push(idx);
            }
        }
        if !new_pois.is_empty() {
            Model::redefine_pois(self, new_pois)?;
        }
        Ok(())
    }

    fn resolve_selector(
        &self,
        token: &str,
        active_nuis: Option<&[TargetParam]>,
        scope_nuisances: bool,
        safe_exclude_flat: bool,
    ) -> Result<(Vec<TargetParam>, bool), String> {
        let is_pat = is_selector_pattern(token);
        if !is_pat {
            return Ok((
                selector::lookup_literal(self, token)
                    .map(|p| vec![to_target_param(p)])
                    .unwrap_or_default(),
                false,
            ));
        }
        let scope = if scope_nuisances {
            SelectorScope::Nuisances
        } else {
            SelectorScope::AllParams
        };
        let matched = match active_nuis {
            Some(active) => {
                let refs = to_model_param_refs(active);
                selector::resolve_selector_against(self, token, &refs, scope, true)?
            }
            None => selector::resolve_selector(self, token, scope)?,
        };
        let filtered: Vec<TargetParam> = matched
            .into_iter()
            .filter(|p| {
                if safe_exclude_flat && token == "allConstrainedNuisances" {
                    !matches!(p, ParamRef::Param(k) if self.is_flat(*k))
                } else {
                    true
                }
            })
            .map(to_target_param)
            .collect();
        Ok((filtered, true))
    }

    fn freeze_param(&mut self, p: TargetParam) -> Result<(), String> {
        match p {
            TargetParam::Param(k) => {
                if !self.constant.contains(&k) {
                    self.constant.push(k);
                }
            }
            TargetParam::BbBin(b) => {
                let val = self.bb_frozen[b].unwrap_or(self.bb_initial[b]);
                self.bb_frozen[b] = Some(val);
            }
            TargetParam::DiscreteSlot(_) => {}
        }
        Ok(())
    }

    fn float_param(&mut self, p: TargetParam) -> Result<(), String> {
        match p {
            TargetParam::Param(k) => self.constant.retain(|&c| c != k),
            TargetParam::BbBin(b) => self.bb_frozen[b] = None,
            TargetParam::DiscreteSlot(_) => {}
        }
        Ok(())
    }

    fn resolve_nuisance_group(
        &self,
        token: &str,
        active_nuis: &[TargetParam],
    ) -> Result<Vec<TargetParam>, String> {
        let refs = to_model_param_refs(active_nuis);
        let hits = selector::resolve_group(self, token, &refs).map_err(|e| {
            if e.starts_with("--freezeNuisanceGroups") {
                e
            } else {
                format!("--freezeNuisanceGroups: {e}")
            }
        })?;
        Ok(hits.into_iter().map(to_target_param).collect())
    }

    fn resolve_with_attributes(
        &self,
        expr: &str,
        active_nuis: &[TargetParam],
    ) -> Result<Vec<TargetParam>, String> {
        let refs = to_model_param_refs(active_nuis);
        Ok(selector::resolve_attributes(self, expr, &refs)
            .into_iter()
            .map(to_target_param)
            .collect())
    }
}

/// Apply fit-time bound optimizations (`OPTIMIZE_BOUNDS=1`) and single-value constrained nuisance
/// checks for `FitDiagnostics` and `MultiDimFit` (`CLI-24`: avoids calling [`prepared`] twice).
pub(super) fn apply_fit_bounds(m: &mut Model, o: &Options) -> Result<(), String> {
    if !o.rtd.unbound_gaussians && o.rtd.optimize_bounds {
        // FitDiagnostics and MultiDimFit (`OPTIMIZE_BOUNDS=1`, default): strip bounds on unfrozen
        // non-POI Gaussian nuisances and unfrozen merged Barlow-Beeston-lite bin parameters.
        for k in 0..m.names.len() {
            if !m.constant.contains(&k)
                && !m.pois.contains(&k)
                && !m.is_constraint_ignored(k)
                && m.is_gaussian_nuisance(k)
            {
                m.bounds[k] = (f64::NEG_INFINITY, f64::INFINITY);
            }
        }
        m.bb_range = None;
        for b in 0..m.bins.len() {
            if m.bb[b] && m.bb_frozen[b].is_none() {
                m.bb_bounds[b] = None;
            }
        }
    }

    // A range of one value is left to a parameter that keeps its range. Minuit holds one it has no error estimate
    // for, as a frozen one is held. One with an estimate (a constraint gives it) it takes for a parameter it can
    // move, finds no second derivative for, and gives the fit up: "Fit failed." and "MultiDimFit failed" in Combine.
    for k in 0..m.names.len() {
        if m.pois.contains(&k) || m.constant.contains(&k) || m.is_constraint_ignored(k) {
            continue;
        }
        let (lo, hi) = m.bounds[k];
        if lo == hi && m.constraints.iter().any(|c| c.index == k) {
            let name = &m.names[k];
            return Err(format!(
                "{name} has a constraint and a range of one value, {lo}: the fit of Combine's {} fails with it. Hold the parameter instead: --setParameters {name}={lo} --freezeParameters {name}",
                o.method
            ));
        }
    }
    Ok(())
}

/// The model of the run: with Combine `v11.1.0` (+ PR `#1209`) parameter configuration applied in exact
/// precedence order through [`apply_common_combine_options`], optional Wave 2 PhysicsModel &
/// `--channel-masks` applied, and semantic `--X-rtd` bound controls (`OPTIMIZE_BOUNDS`,
/// `UNBOUND_GAUSSIANS`) honored cleanly.
pub(super) fn prepared(
    card: Option<&Datacard>,
    model: &Model,
    o: &Options,
    snapshot: Option<&Snapshot>,
    fits: bool,
) -> Result<Model, String> {
    let mut m = match card {
        Some(c) => model.with_combine_ranges(c),
        None => model.clone(),
    };
    // Combine's workspace gives the default POI `r` creation range `[0, 20]` (or `[0, r_max]` from `param`).
    // Imported pyhf / binned HS3 models preserve their own finite POI bounds unless overridden by CLI flags.
    let default_poi = m.primary_poi();
    if card.is_some()
        || (!m.bounds[default_poi].0.is_finite() && !m.bounds[default_poi].1.is_finite())
    {
        m.bounds[default_poi] = (0.0, m.r_max.unwrap_or(20.0));
    }

    // Apply optional PhysicsModel (`-P` / `--physicsModel` / `--physics-model-file` / `--PO`) before CLI overrides,
    // matching Combine's `text2workspace.py` -> `combine` pipeline (`PHYS-08`: propagate explicit `-m`).
    if let Some(file) = &o.physics_model_file {
        let decl = DeclarativeModel::load(Path::new(file))?;
        decl.apply(&mut m)?;
    } else if let Some(spec_name) = &o.physics_model {
        let mut spec = PhysicsModelSpec::new(spec_name.clone(), o.physics_options.clone());
        if let Some(mass_val) = o.mass_exact {
            spec = spec.with_mass(mass_val);
        }
        physics_model::apply_physics_model(&mut m, &spec)?;
    } else if !o.physics_options.is_empty() {
        let mut spec = PhysicsModelSpec::new("default", o.physics_options.clone());
        if let Some(mass_val) = o.mass_exact {
            spec = spec.with_mass(mass_val);
        }
        physics_model::apply_physics_model(&mut m, &spec)?;
    }

    // Apply all shared Combine parameter/range/mask/POI/freeze/float options through the unified seam (`ARCH-03`).
    apply_common_combine_options(&mut m, o, |m| {
        if let Some(snap) = snapshot {
            apply_combine_v11_config(
                m,
                &ParamConfig {
                    mass: Some(mh(o)),
                    snapshot: Some(snap.clone()),
                    override_snapshot_mass: o.override_snapshot_mass,
                    ..ParamConfig::default()
                },
            )?;
        }
        Ok(())
    })?;

    // Quirk Q004: `[nofloat]` nuisance attribute in fits.
    // In `strict` mode, `[nofloat]` nuisances float in fits (pinned only in LHC HybridNew, matching
    // Combine v10.3.1) and emit `[quirk Q004]`. In `safe` mode, we freeze `[nofloat]` nuisances
    // (unless explicitly floated) and report their status explicitly.
    if let Some(c) = card {
        if !c.nofloat.is_empty() {
            if o.quirks.is_strict() {
                o.quirks.emit("Q004");
            } else {
                let mut frozen_names = Vec::new();
                for k in 0..m.names.len() {
                    if m.pois.contains(&k) || !c.nofloat.contains(&m.names[k]) {
                        continue;
                    }
                    let explicitly_floated = o.float_all_nuisances
                        || o.float_parameters
                            .iter()
                            .any(|expr| expr.split(',').any(|t| t.trim() == m.names[k]));
                    if !explicitly_floated {
                        if !m.constant.contains(&k) {
                            m.constant.push(k);
                        }
                        frozen_names.push(m.names[k].as_str());
                    }
                }
                if !frozen_names.is_empty() {
                    o.quirks.emit_with_detail(
                        "Q004",
                        &format!("froze [nofloat] nuisance(s): {}", frozen_names.join(", ")),
                    );
                }
            }
        }
    }

    if o.assign_flat_param_prior {
        m.flat_param_prior = true;
        m.validate_flat_param_prior()?;
    }

    if o.rtd.unbound_gaussians {
        // `--X-rtd UNBOUND_GAUSSIANS=1`: strip bounds from ALL active Gaussian-constrained
        // parameters (including `param` lines) and BB-lite bins via `SemanticRtdConfig`.
        o.rtd.apply_to_model(&mut m);
    }

    if fits {
        apply_fit_bounds(&mut m, o)?;
    }
    Ok(m)
}

/// A parameter Combine would not fit: one that floats in `m` and that `--setParameterRanges` has left outside its
/// range. Combine's variable stays there, and Minuit, which starts every parameter from its error estimate, gets a
/// step of the wrong sign for one without an estimate: it holds the parameter at the middle of the range through
/// the first fit and frees it in the next. A nuisance with a Gaussian constraint has an estimate (text2workspace
/// gives it its width), and Minuit fits it in the range, as it is fitted here. POIs are handled separately.
pub(super) fn stranded(m: &Model) -> Result<(), String> {
    for k in 0..m.names.len() {
        if m.pois.contains(&k) {
            continue;
        }
        let ((lo, hi), v) = (m.bounds[k], m.initial[k]);
        if m.constant.contains(&k) || (v >= lo && v <= hi) {
            continue;
        }
        let constrained = !m.is_constraint_ignored(k) && m.constraints.iter().any(|c| c.index == k);
        let name = &m.names[k];
        if lo < hi && !constrained {
            return Err(format!(
                "{name} starts at {v}, outside the range given for it ({lo} to {hi}): Combine leaves it there, and its first fit then holds it at the middle of the range, {}, instead of fitting it. Give it a value in the range: --setParameters {name}=<value>",
                0.5 * (lo + hi)
            ));
        }
        if lo == hi && constrained {
            return Err(format!(
                "{name} is at {v}, and the range given for it holds {lo} alone: Combine then neither holds it there nor fits it. Set it to that value, which holds it: --setParameters {name}={lo}"
            ));
        }
    }
    Ok(())
}

/// r's value where the command line leaves it outside its range for a method that fits it from where it is
/// (MultiDimFit, GoodnessOfFit): Combine starts r at 1, or in the middle of its range once `--rMin` or `--rMax` is
/// given, and a range of `--setParameterRanges`, which comes after, does not move it. `--setParameters r=` does, and
/// so does a dataset's signal strength (`-t`); a param line on r gives it an error estimate, with which it is fitted.
pub(super) fn r_stranded(model: &Model, o: &Options) -> Result<(), String> {
    if o.toys != 0
        || o.snapshot_loaded
        || !o.redefine_signal_pois.is_empty()
        || model.pois.len() > 1
        || o.physics_model.is_some()
        || o.physics_model_file.is_some()
    {
        return Ok(());
    }
    let poi_idx = model.primary_poi();
    if !model.is_constraint_ignored(poi_idx) && model.constraints.iter().any(|c| c.index == poi_idx)
    {
        return Ok(());
    }
    let (lo, hi) = model.bounds[poi_idx];
    let v = model.initial[poi_idx];
    if v >= lo && v <= hi {
        return Ok(());
    }
    let middle = o.r_min.is_some() || o.r_max.is_some();
    let why = if middle {
        " (the middle of the range --rMin and --rMax give)"
    } else {
        ""
    };
    Err(format!(
        "{poi} starts at {v}{why}, outside the range of --setParameterRanges ({lo} to {hi}): Combine leaves it there, and its first fit then holds {poi} at the middle of that range, {}, instead of fitting it. Give {poi} a value in the range: --setParameters {poi}=<value>",
        0.5 * (lo + hi),
        poi = model.poi,
        v = g(v, 6)
    ))
}

/// The selectors of the comma-separated lists `exprs`; an unbalanced brace is an error where its list comes up.
pub(super) fn selector_tokens(exprs: &[String]) -> impl Iterator<Item = Result<&str, String>> {
    exprs
        .iter()
        .flat_map(|expr| match split_top_level(expr, ',') {
            Ok(tokens) => tokens
                .into_iter()
                .map(str::trim)
                .filter(|token| !token.is_empty())
                .map(Ok)
                .collect(),
            Err(e) => vec![Err(e)],
        })
}

/// The indices of the `names` that the selectors `exprs` of `flag` pick, each once, in the order picked.
pub(super) fn select_names(
    names: &[String],
    exprs: &[String],
    flag: SelectorFlag,
) -> Result<Vec<usize>, String> {
    let mut picked = Vec::new();
    for token in selector_tokens(exprs) {
        let token = token?;
        let (hits, is_pattern) = match_wave3_names(names, token)
            .map_err(|e| format!("{} {token}: {e}", flag.as_str()))?;
        if !is_pattern && hits.is_empty() {
            return Err(SelectorFlagError::UnknownParameter {
                flag,
                name: token.to_string(),
            }
            .to_string());
        }
        for hit in hits {
            if !picked.contains(&hit) {
                picked.push(hit);
            }
        }
    }
    Ok(picked)
}

/// Resolve `--trackParameters` / `--trackErrors` expressions via `selector`.
/// Per Combine (`Combine.cc`), pattern selectors (`rgx{...}`, `var{...}`, `all`, `allConstrainedNuisances`)
/// skip constant/frozen parameters, while explicit literal names are always retained.
pub(super) fn resolve_tracked(
    model: &Model,
    exprs: &[String],
    flag: SelectorFlag,
) -> Result<Vec<ParamRef>, String> {
    let mut out = Vec::new();
    for expr in exprs {
        for raw in split_top_level(expr, ',')? {
            let token = raw.trim();
            if token.is_empty() {
                continue;
            }
            let is_pattern = token.starts_with("rgx{")
                || token.starts_with("var{")
                || token == "all"
                || token == "allConstrainedNuisances";
            let matched = if is_pattern {
                selector::resolve_selector(model, token, SelectorScope::AllParams)
                    .map_err(|e| format!("{} {token}: {e}", flag.as_str()))?
            } else {
                let p = selector::lookup_literal(model, token).ok_or_else(|| {
                    SelectorFlagError::UnknownParameter {
                        flag,
                        name: token.to_string(),
                    }
                    .to_string()
                })?;
                vec![p]
            };
            for p in matched {
                if is_pattern && p.is_frozen(model) {
                    continue;
                }
                if !out.contains(&p) {
                    out.push(p);
                }
            }
        }
    }
    Ok(out)
}

/// Evaluate tracked parameter values and errors at a fitted point.
pub(super) fn eval_tracked(
    model: &Model,
    fit_res: &FitResult,
    targets: &[ParamRef],
) -> Vec<(f32, f32)> {
    let need_bb = targets.iter().any(|p| matches!(p, ParamRef::BbBin(_)));
    let (bb_x, bb_t, nu_b) = if need_bb {
        let nu_c = model.cell_coeffs(&fit_res.point);
        let nu_b = model.sum_by_bin(model.cell_yields(&fit_res.point).into_iter());
        let (x, t) = model.bb_profile(&nu_c, &nu_b);
        (x, t, nu_b)
    } else {
        (Vec::new(), Vec::new(), Vec::new())
    };
    targets
        .iter()
        .map(|&p| match p {
            ParamRef::Param(k) => {
                let val = fit_res.point[k] as f32;
                let err = fit_res
                    .names
                    .iter()
                    .position(|n| n == &model.names[k])
                    .map_or(0.0, |pos| fit_res.errors[pos]) as f32;
                (val, err)
            }
            ParamRef::BbBin(b) => {
                let val = bb_x[b] as f32;
                let err = if model.bb_frozen[b].is_some() {
                    0.0
                } else {
                    let mu = (nu_b[b] + bb_t[b] * bb_x[b]).max(1e-12);
                    (1.0 / (1.0 + model.n_obs[b] * bb_t[b] * bb_t[b] / (mu * mu)).sqrt()) as f32
                };
                (val, err)
            }
        })
        .collect()
}

fn unwrap_selector_braced<'a>(token: &'a str, prefix: &str) -> Result<Option<&'a str>, String> {
    if let Some(rest) = token.strip_prefix(prefix) {
        if let Some(inner) = rest.strip_prefix('{').and_then(|s| s.strip_suffix('}')) {
            return Ok(Some(inner));
        }
        if rest.starts_with('{') {
            return Err(format!("unclosed '{prefix}{{...}}' selector in '{token}'"));
        }
    }
    Ok(None)
}

pub(super) fn match_wave3_names(
    names: &[String],
    token: &str,
) -> Result<(Vec<usize>, bool), String> {
    if token == "all" {
        return Ok(((0..names.len()).collect(), true));
    }
    if let Some(pat) =
        unwrap_selector_braced(token, "rgx")?.or(unwrap_selector_braced(token, "var")?)
    {
        let anchored = format!("^(?:{pat})$");
        let re = regex::Regex::new(&anchored).map_err(|e| format!("invalid regex '{pat}': {e}"))?;
        let matched = names
            .iter()
            .enumerate()
            .filter_map(|(i, n)| re.is_match(n).then_some(i))
            .collect();
        return Ok((matched, true));
    }
    if token.contains('*') || token.contains('?') {
        let matched = names
            .iter()
            .enumerate()
            .filter_map(|(i, n)| crate::datacard::matches(token, n).then_some(i))
            .collect();
        return Ok((matched, true));
    }
    let matched = names
        .iter()
        .position(|n| n == token)
        .map(|i| vec![i])
        .unwrap_or_default();
    Ok((matched, false))
}

/// Refuse any Combine CLI options that the workspace / parametric path does not consume (`CLI-02`, `WS-02`, `CLI-22`).
pub(super) fn validate_wave3_options(o: &Options) -> Result<(), String> {
    if o.physics_model.is_some() {
        return Err(
            "--physicsModel / -P is not supported on workspace or parametric datacard inputs; stopping rather than ignoring it"
                .into(),
        );
    }
    if o.physics_model_file.is_some() {
        return Err(
            "--physics-model-file is not supported on workspace or parametric datacard inputs; stopping rather than ignoring it"
                .into(),
        );
    }
    if !o.physics_options.is_empty() {
        return Err(
            "--PO is not supported on workspace or parametric datacard inputs; stopping rather than ignoring it"
                .into(),
        );
    }
    if !o.freeze_with_attributes.is_empty() {
        return Err(
            "--freezeWithAttributes is not supported on workspace or parametric datacard inputs; stopping rather than ignoring it"
                .into(),
        );
    }
    if o.save_workspace {
        return Err(
            "--saveWorkspace is not supported on workspace or parametric datacard inputs; stopping rather than ignoring it"
                .into(),
        );
    }
    if o.snapshot_file.is_some() {
        return Err(
            "--snapshotFile is not supported on workspace or parametric datacard inputs (use --snapshotName to load a RooWorkspace snapshot)"
                .into(),
        );
    }
    if o.override_snapshot_mass {
        return Err(
            "--overrideSnapshotMass is not supported on workspace or parametric datacard inputs; stopping rather than ignoring it"
                .into(),
        );
    }
    if o.toys_file.is_some() {
        return Err(
            "--toysFile is not supported on workspace or parametric datacard inputs; stopping rather than ignoring it"
                .into(),
        );
    }
    if o.pick_toy.is_some() {
        return Err(
            "--pickToy is not supported on workspace or parametric datacard inputs; stopping rather than ignoring it"
                .into(),
        );
    }
    if o.assign_flat_param_prior {
        return Err(
            "--X-assign-flatParam-prior is not supported on workspace or parametric datacard inputs; stopping rather than ignoring it"
                .into(),
        );
    }
    if o.no_analytic {
        return Err(
            "--X-rtd MINIMIZER_no_analytic is not supported on workspace or parametric datacard inputs; stopping rather than ignoring it"
                .into(),
        );
    }
    for key in &o.rtd_explicit_keys {
        if key == "OPTIMIZE_BOUNDS" || key == "UNBOUND_GAUSSIANS" {
            return Err(format!(
                "--X-rtd {key} is not supported on workspace or parametric datacard inputs; stopping rather than ignoring it"
            ));
        }
    }
    if o.fast_scan {
        return Err(
            "--fastScan is not supported on workspace or parametric datacard inputs; stopping rather than ignoring it"
                .into(),
        );
    }
    if o.robust_fit {
        return Err(
            "--robustFit is not supported on workspace or parametric datacard inputs; stopping rather than ignoring it"
                .into(),
        );
    }
    if o.robust_hesse {
        return Err(
            "--robustHesse is not supported on workspace or parametric datacard inputs; stopping rather than ignoring it"
                .into(),
        );
    }
    match o.method.as_str() {
        "MultiDimFit" => {
            if o.skip_initial_fit {
                return Err(
                    "MultiDimFit --skipInitialFit is not supported on workspace or parametric datacard inputs; stopping rather than ignoring it"
                        .into(),
                );
            }
            if !o.auto_bounds_pois.is_empty() {
                return Err(
                    "MultiDimFit --autoBoundsPOIs is not supported on workspace or parametric datacard inputs; stopping rather than ignoring it"
                        .into(),
                );
            }
            if !o.auto_max_pois.is_empty() {
                return Err(
                    "MultiDimFit --autoMaxPOIs is not supported on workspace or parametric datacard inputs; stopping rather than ignoring it"
                        .into(),
                );
            }
            if o.from_file.is_some() {
                return Err(
                    "MultiDimFit --fromfile is not supported on workspace or parametric datacard inputs; stopping rather than ignoring it"
                        .into(),
                );
            }
        }
        "FitDiagnostics" | "MaxLikelihoodFit" => {
            if o.save_shapes {
                return Err(
                    "FitDiagnostics --saveShapes is not supported on workspace or parametric datacard inputs; stopping rather than ignoring it"
                        .into(),
                );
            }
            if o.with_uncertainties {
                return Err(
                    "FitDiagnostics --saveWithUncertainties is not supported on workspace or parametric datacard inputs; stopping rather than ignoring it"
                        .into(),
                );
            }
            if o.save_normalizations {
                return Err(
                    "FitDiagnostics --saveNormalizations is not supported on workspace or parametric datacard inputs; stopping rather than ignoring it"
                        .into(),
                );
            }
            if o.save_predictions_per_toy {
                return Err(
                    "FitDiagnostics --savePredictionsPerToy is not supported on workspace or parametric datacard inputs; stopping rather than ignoring it"
                        .into(),
                );
            }
            if o.shape_toys_given {
                return Err(
                    "FitDiagnostics --numToysForShapes is not supported on workspace or parametric datacard inputs; stopping rather than ignoring it"
                        .into(),
                );
            }
            if o.init_from_bonly {
                return Err(
                    "FitDiagnostics --initFromBonly is not supported on workspace or parametric datacard inputs; stopping rather than ignoring it"
                        .into(),
                );
            }
            if o.deepest {
                return Err(
                    "FitDiagnostics --deepest is not supported on workspace or parametric datacard inputs; stopping rather than ignoring it"
                        .into(),
                );
            }
            if o.runaway_scan {
                return Err(
                    "FitDiagnostics --runawayScan is not supported on workspace or parametric datacard inputs; stopping rather than ignoring it"
                        .into(),
                );
            }
        }
        "GenerateOnly" => {
            if o.save_toys {
                return Err(
                    "GenerateOnly --saveToys is not supported on workspace or parametric datacard inputs (replayable event-level toys cannot be written to .toys.json yet); stopping rather than writing summary-only output"
                        .into(),
                );
            }
        }
        _ => {}
    }
    Ok(())
}

struct DiscreteOptionTarget<'a> {
    dm: &'a mut DiscreteModel,
    q007_pre_freeze_counts: Vec<Vec<(f64, usize)>>,
}

impl DiscreteOptionTarget<'_> {
    fn slot_names(&self) -> Vec<String> {
        self.dm.slots.iter().map(|s| s.index_name.clone()).collect()
    }
}

impl CombineOptionTarget for DiscreteOptionTarget<'_> {
    fn primary_poi(&self) -> Result<(usize, String), String> {
        let idx = self.dm.base.primary_poi()?;
        Ok((idx, self.dm.base.names[idx].clone()))
    }

    fn poi_indices(&self) -> Vec<usize> {
        self.dm.base.pois.clone()
    }

    fn channel_names(&self) -> Vec<String> {
        self.dm
            .base
            .channels
            .iter()
            .map(|c| c.name().to_string())
            .collect()
    }

    fn apply_channel_mask(
        &mut self,
        pattern: &str,
        masked: bool,
        raw_part: &str,
    ) -> Result<(), String> {
        let mut matched = false;
        for ch in &mut self.dm.base.channels {
            if ch.name() == pattern || crate::datacard::matches(pattern, ch.name()) {
                ch.set_masked(masked);
                matched = true;
            }
        }
        if !matched {
            return Err(format!(
                "--setParameters '{raw_part}': unknown channel '{pattern}' for channel mask"
            ));
        }
        Ok(())
    }

    fn has_literal_param(&self, name: &str) -> bool {
        self.dm.base.index(name).is_some() || self.dm.slots.iter().any(|s| s.index_name == name)
    }

    fn all_nuisances(&self) -> Vec<TargetParam> {
        let mut out = Vec::new();
        for idx in 0..self.dm.base.names.len() {
            if !self.dm.base.pois.contains(&idx) {
                out.push(TargetParam::Param(idx));
            }
        }
        for s_idx in 0..self.dm.slots.len() {
            out.push(TargetParam::DiscreteSlot(s_idx));
        }
        out
    }

    fn is_constant_param(&self, idx: usize) -> bool {
        self.dm.base.constant.contains(&idx)
    }

    fn apply_r_min_max(&mut self, r_min: Option<f64>, r_max: Option<f64>) -> Result<(), String> {
        let (poi_idx, poi_name) = self.primary_poi()?;
        let lo = r_min.unwrap_or(self.dm.base.bounds[poi_idx].0);
        let hi = r_max.unwrap_or(self.dm.base.bounds[poi_idx].1);
        if lo.is_nan() || hi.is_nan() || lo > hi {
            return Err(format!(
                "invalid POI range [{}, {}] for '{poi_name}'",
                g(lo, 6),
                g(hi, 6)
            ));
        }
        self.dm.base.bounds[poi_idx] = (lo, hi);
        self.dm.base.initial[poi_idx] = self.dm.base.initial[poi_idx].clamp(lo, hi);
        Ok(())
    }

    fn set_bounds(&mut self, p: TargetParam, lo: f64, hi: f64) {
        if let TargetParam::Param(idx) = p {
            self.dm.base.bounds[idx] = (lo, hi);
            self.dm.base.initial[idx] = self.dm.base.initial[idx].clamp(lo, hi);
        }
    }

    fn set_initial(&mut self, p: TargetParam, val: f64, raw_sel: &str) -> Result<(), String> {
        match p {
            TargetParam::DiscreteSlot(s_idx) => {
                if val < -1e-9 || (val - val.round()).abs() > 1e-6 {
                    return Err(format!(
                        "--setParameters {raw_sel}={}: discrete index must be a non-negative integer",
                        g(val, 6)
                    ));
                }
                let cand_idx = val.round() as usize;
                let n_cand = self.dm.slots[s_idx].candidates.len();
                if cand_idx >= n_cand {
                    return Err(format!(
                        "--setParameters {}={cand_idx}: out of range (has {n_cand} candidates)",
                        self.dm.slots[s_idx].index_name
                    ));
                }
                self.dm.slots[s_idx].default_index = cand_idx;
                if let Some(entry) = self.dm.base.discrete_indices.get_mut(s_idx) {
                    entry.1 = cand_idx;
                }
                Ok(())
            }
            TargetParam::Param(idx) => {
                let (lo, hi) = self.dm.base.bounds[idx];
                if val < lo - 1e-12 || val > hi + 1e-12 {
                    return Err(format!(
                        "--setParameters {}={}: value is outside range [{}, {}]",
                        self.dm.base.names[idx],
                        g(val, 6),
                        g(lo, 6),
                        g(hi, 6)
                    ));
                }
                self.dm.base.initial[idx] = val.clamp(lo, hi);
                Ok(())
            }
            TargetParam::BbBin(_) => Ok(()),
        }
    }

    fn redefine_pois(&mut self, names: &[String]) -> Result<(), String> {
        let mut new_pois = Vec::with_capacity(names.len());
        for name in names {
            let Some(idx) = self.dm.base.index(name) else {
                return Err(SelectorFlagError::UnknownParameter {
                    flag: SelectorFlag::RedefineSignalPois,
                    name: name.clone(),
                }
                .to_string());
            };
            if !new_pois.contains(&idx) {
                new_pois.push(idx);
            }
        }
        if !new_pois.is_empty() {
            self.dm.base.pois = new_pois;
        }
        Ok(())
    }

    fn resolve_selector(
        &self,
        token: &str,
        active_nuis: Option<&[TargetParam]>,
        scope_nuisances: bool,
        _safe_exclude_flat: bool,
    ) -> Result<(Vec<TargetParam>, bool), String> {
        if token == "allConstrainedNuisances" {
            let constrained = self.dm.freeze_constrained_nuisances_keeping_discrete();
            let mut out = Vec::new();
            for (name, _) in constrained {
                if let Some(idx) = self.dm.base.index(&name) {
                    let tp = TargetParam::Param(idx);
                    if active_nuis.is_none_or(|a| a.contains(&tp)) && !out.contains(&tp) {
                        out.push(tp);
                    }
                }
            }
            return Ok((out, true));
        }
        if token == "all" {
            let out: Vec<TargetParam> = if scope_nuisances {
                match active_nuis {
                    Some(active) => active
                        .iter()
                        .copied()
                        .filter(|p| matches!(p, TargetParam::Param(_)))
                        .collect(),
                    None => (0..self.dm.base.names.len())
                        .filter(|i| !self.dm.base.pois.contains(i))
                        .map(TargetParam::Param)
                        .collect(),
                }
            } else {
                (0..self.dm.base.names.len())
                    .map(TargetParam::Param)
                    .collect()
            };
            return Ok((out, true));
        }
        let slot_names = self.slot_names();
        let (slot_hits, is_slot_pat) = match_wave3_names(&slot_names, token)?;
        let (cont_hits, is_cont_pat) = match_wave3_names(&self.dm.base.names, token)?;
        let is_pat = is_slot_pat || is_cont_pat;
        let mut out = Vec::with_capacity(slot_hits.len() + cont_hits.len());
        for s_idx in slot_hits {
            let tp = TargetParam::DiscreteSlot(s_idx);
            if !is_pat || active_nuis.is_none_or(|a| a.contains(&tp)) {
                out.push(tp);
            }
        }
        for idx in cont_hits {
            let tp = TargetParam::Param(idx);
            if !is_pat || active_nuis.is_none_or(|a| a.contains(&tp)) {
                out.push(tp);
            }
        }
        Ok((out, is_pat))
    }

    fn freeze_param(&mut self, p: TargetParam) -> Result<(), String> {
        match p {
            TargetParam::DiscreteSlot(s_idx) => {
                let sname = self.dm.slots[s_idx].index_name.clone();
                let chosen = self.dm.slots[s_idx].default_index;
                self.dm.lock_index(&sname, chosen)?;
            }
            TargetParam::Param(idx) => {
                if !self.dm.base.constant.contains(&idx) {
                    self.dm.base.constant.push(idx);
                }
            }
            TargetParam::BbBin(_) => {}
        }
        Ok(())
    }

    fn float_param(&mut self, p: TargetParam) -> Result<(), String> {
        match p {
            TargetParam::DiscreteSlot(s_idx) => {
                let sname = self.dm.slots[s_idx].index_name.clone();
                self.dm.unlock_index(&sname)?;
            }
            TargetParam::Param(idx) => {
                self.dm.base.constant.retain(|&k| k != idx);
            }
            TargetParam::BbBin(_) => {}
        }
        Ok(())
    }

    fn resolve_nuisance_group(
        &self,
        token: &str,
        active_nuis: &[TargetParam],
    ) -> Result<Vec<TargetParam>, String> {
        let (complement, group_name) = match token.strip_prefix('^') {
            Some(rest) => (true, rest.trim()),
            None => (false, token.trim()),
        };
        if group_name.is_empty() {
            return Err("--freezeNuisanceGroups: empty nuisance group name".into());
        }
        if group_name == "POI" {
            let pois: Vec<TargetParam> = self
                .dm
                .base
                .pois
                .iter()
                .copied()
                .map(TargetParam::Param)
                .collect();
            return if complement {
                Ok(active_nuis
                    .iter()
                    .copied()
                    .filter(|p| !pois.contains(p))
                    .collect())
            } else {
                Ok(pois)
            };
        }
        let member_names: Vec<String> = if group_name == "autoMCStats" {
            let props: Vec<String> = self
                .dm
                .base
                .names
                .iter()
                .filter(|n| n.starts_with("prop_bin"))
                .cloned()
                .collect();
            if props.is_empty() {
                return Err(format!(
                    "--freezeNuisanceGroups: unknown nuisance group '{group_name}'"
                ));
            }
            props
        } else if let Some((_, members)) = self
            .dm
            .base
            .groups
            .iter()
            .find(|(gname, _)| gname == group_name)
        {
            members.clone()
        } else {
            return Err(format!(
                "--freezeNuisanceGroups: unknown nuisance group '{group_name}'"
            ));
        };

        let mut group_set: HashSet<TargetParam> = HashSet::new();
        let slot_names = self.slot_names();
        for m in &member_names {
            if let Some(idx) = self.dm.base.index(m) {
                group_set.insert(TargetParam::Param(idx));
            }
            if let Some(s_idx) = slot_names.iter().position(|s| s == m) {
                group_set.insert(TargetParam::DiscreteSlot(s_idx));
            }
        }
        if complement {
            Ok(active_nuis
                .iter()
                .copied()
                .filter(|p| !group_set.contains(p))
                .collect())
        } else {
            Ok(active_nuis
                .iter()
                .copied()
                .filter(|p| group_set.contains(p))
                .collect())
        }
    }

    fn resolve_with_attributes(
        &self,
        _expr: &str,
        _active_nuis: &[TargetParam],
    ) -> Result<Vec<TargetParam>, String> {
        Err("--freezeWithAttributes is not supported on workspace or parametric datacard inputs; stopping rather than ignoring it".into())
    }

    fn before_freeze_hook(&mut self, o: &Options) {
        if !self.dm.slots.is_empty()
            && (!o.systematics
                || !o.freeze_parameters_raw.is_empty()
                || !o.freeze_nuisance_groups.is_empty())
        {
            let mut const_before = vec![false; self.dm.base.names.len()];
            for &c in &self.dm.base.constant {
                if c < const_before.len() {
                    const_before[c] = true;
                }
            }
            self.q007_pre_freeze_counts = self
                .dm
                .slots
                .iter()
                .map(|slot| {
                    slot.candidates
                        .iter()
                        .enumerate()
                        .map(|(ci, cand)| {
                            (
                                slot.effective_n_params(ci, &const_before),
                                cand.pdf.n_free_shape_params(Some(&const_before)),
                            )
                        })
                        .collect()
                })
                .collect();
        }
    }

    fn after_freeze_hook(&mut self, o: &Options) {
        if self.q007_pre_freeze_counts.is_empty() {
            return;
        }
        let mut const_after = vec![false; self.dm.base.names.len()];
        for &c in &self.dm.base.constant {
            if c < const_after.len() {
                const_after[c] = true;
            }
        }
        let mut affected = false;
        let mut reduced_total = 0usize;
        for (s_idx, slot) in self.dm.slots.iter_mut().enumerate() {
            for (c_idx, cand) in slot.candidates.iter_mut().enumerate() {
                let (eff_before, free_before) = self.q007_pre_freeze_counts[s_idx][c_idx];
                let free_after = cand.pdf.n_free_shape_params(Some(&const_after));
                let delta_frozen = free_before.saturating_sub(free_after);
                if delta_frozen > 0 {
                    affected = true;
                    reduced_total += delta_frozen;
                    if o.quirks.is_strict() {
                        cand.n_params = Some(eff_before);
                    } else {
                        cand.n_params = Some((eff_before - delta_frozen as f64).max(0.0));
                    }
                }
            }
        }
        if affected {
            if o.quirks.is_strict() {
                o.quirks.emit("Q007");
            } else {
                o.quirks.emit_with_detail(
                    "Q007",
                    &format!(
                        "excluded {reduced_total} fit-time frozen candidate parameter(s) from RooMultiPdf 0.5 penalty (Combine retains construction-time count)"
                    ),
                );
            }
        }
    }

    fn validate_target_bounds(&self) -> Result<(), String> {
        let (poi_idx, poi_name) = self.primary_poi()?;
        let (lo, hi) = self.dm.base.bounds[poi_idx];
        if lo.is_nan() || hi.is_nan() || lo > hi {
            return Err(format!(
                "{poi_name}'s range [{}, {}] is inverted (min > max)",
                g(lo, 6),
                g(hi, 6)
            ));
        }
        if lo == hi {
            return Err(format!(
                "{poi_name}'s range holds one value, {}: there is nothing to fit or to scan",
                g(lo, 6)
            ));
        }
        for (idx, &(blo, bhi)) in self.dm.base.bounds.iter().enumerate() {
            if blo.is_nan() || bhi.is_nan() || blo > bhi {
                return Err(format!(
                    "parameter '{}' has invalid/inverted bounds [{}, {}]",
                    self.dm.base.names[idx],
                    g(blo, 6),
                    g(bhi, 6)
                ));
            }
        }
        Ok(())
    }
}

/// Apply Combine parameter/range/mask/POI/freeze/float options to a Wave 3 [`DiscreteModel`]
/// through the shared [`apply_common_combine_options`] seam (`ARCH-03`).
pub(super) fn apply_wave3_combine_options(
    dm: &mut DiscreteModel,
    o: &Options,
    _unique_redefined: &[String],
) -> Result<(), String> {
    validate_wave3_options(o)?;
    let mut target = DiscreteOptionTarget {
        dm,
        q007_pre_freeze_counts: Vec::new(),
    };
    apply_common_combine_options(&mut target, o, |_| Ok(()))
}

/// Resolve Wave 3 `--trackParameters` / `--trackErrors` expressions against `dm`.
pub(super) fn resolve_wave3_tracked(
    dm: &DiscreteModel,
    exprs: &[String],
    flag: SelectorFlag,
) -> Result<Vec<usize>, String> {
    let mut out = Vec::new();
    for expr in exprs {
        for raw in split_top_level(expr, ',')? {
            let token = raw.trim();
            if token.is_empty() {
                continue;
            }
            if token == "allConstrainedNuisances" {
                for (name, _) in dm.freeze_constrained_nuisances_keeping_discrete() {
                    if let Some(idx) = dm.base.index(&name) {
                        if !dm.base.constant.contains(&idx) && !out.contains(&idx) {
                            out.push(idx);
                        }
                    }
                }
                continue;
            }
            let (hits, is_pat) = match_wave3_names(&dm.base.names, token)?;
            if !is_pat && hits.is_empty() {
                return Err(SelectorFlagError::UnknownParameter {
                    flag,
                    name: token.to_string(),
                }
                .to_string());
            }
            for idx in hits {
                if is_pat && dm.base.constant.contains(&idx) {
                    continue;
                }
                if !out.contains(&idx) {
                    out.push(idx);
                }
            }
        }
    }
    Ok(out)
}

/// Evaluate Wave 3 tracked parameter values and Hesse errors at one fitted point (`CLI-04`).
pub(super) fn eval_wave3_tracked(
    dm: &DiscreteModel,
    fit_res: &FitResult,
    tracked_params: &[usize],
    tracked_errors: &[usize],
) -> (Vec<f32>, Vec<f32>) {
    let vals = tracked_params
        .iter()
        .map(|&idx| {
            fit_res
                .point
                .get(idx)
                .copied()
                .unwrap_or(dm.base.initial[idx]) as f32
        })
        .collect();
    let errs = tracked_errors
        .iter()
        .map(|&idx| {
            let name = &dm.base.names[idx];
            fit_res
                .names
                .iter()
                .position(|n| n == name)
                .map(|pos| fit_res.errors[pos])
                .unwrap_or(0.0) as f32
        })
        .collect();
    (vals, errs)
}
