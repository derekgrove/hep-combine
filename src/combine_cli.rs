//! `combine`'s command line on combine-fit's machinery: the same flags, file names, trees and printed lines for the binned
//! methods. Run it as `combine-fit combine ...`, or through a link named `combine`. A flag it does not know stops the run:
//! silently ignoring one could change the answer. The output files are written uncompressed with hep-root's writer
//! ([`hep_root::write`]), without ROOT.

use std::path::{Path, PathBuf};

use hep_root::write::{Axis, Column, Directory, Graph, Histogram, HistogramClass, Tree, WriteError};
use rayon::prelude::*;

use crate::bayesian::{self, BayesianOptions, IntervalKind, McmcOptions, PriorKind, ProposalKind};
use crate::ccc::{self, CccOptions};
use crate::datacard::Datacard;
use crate::diagnostics::{self, FitDiagnosticsOptions};
use crate::discrete::{self, DiscreteFitResult, DiscreteModel, EnvelopeStrategy};
use crate::exotic_pdfs::SemanticRtdConfig;
use crate::fit::{fit, FitResult, Rng};
use crate::gof_extra::{self, GofAlgorithm, GofExtraOptions};
use crate::hs3;
use crate::model::Model;
use crate::multidim::{self, MultiDimAlgo, MultiDimOptions, MultiDimResult, DELTA_NLL_1SIGMA, DELTA_NLL_95_1D};
use crate::parametric::{
    self, ParametricChannel, ParametricFitOptions, ParametricModel, ParametricPoiSpec,
};
use crate::physics_model::{self, declarative::DeclarativeModel, PhysicsModelSpec};
use crate::pyfmt::g;
use crate::quirks::{self, QuirkCliAction, QuirkTracker, COMBINE_OPTIONS};
use crate::roots::brentq;
use crate::selector::{
    self, apply_combine_v11_config, split_top_level, ParamConfig, ParamRef, SelectorScope,
};
use crate::snapshot::Snapshot;
use crate::stats::{
    self, norm_sf, LimitRule, Limits, LimitsOptions, SignificanceOptions, SinglePointResult,
    QUANTILES,
};
use crate::toys::{
    self, FeldmanCousinsOptions, HybridNewGrid, HybridNewOptions, HybridRule, TestStatKind,
    ToyDataset, ToyMode,
};
use crate::transfer;
use crate::workspace::{self, CompileOptions, CompiledWorkspace};
use crate::zscore::GofSummary;

/// What boost reads an option's value as.
#[derive(Clone, Copy)]
enum Reads {
    Whole,
    Number,
}

/// Flags that take a value and change nothing here: this tool has no such knob. Its fits run to full precision, and
/// r's interval is where the profiled likelihood crosses, however Combine is told to look for the crossing. The
/// value is still read as Combine reads it, and one that boost cannot read stops the run (`-vv` is `-v v`).
const IGNORED_WITH_VALUE: [(&str, Reads); 5] = [
    ("--cminDefaultMinimizerStrategy", Reads::Whole),
    ("--stepSize", Reads::Number),
    ("--setRobustFitTolerance", Reads::Number),
    ("--setCrossingTolerance", Reads::Number),
    ("--verbose", Reads::Whole),
];
/// The short options Combine has with every method. A word that is one of them is not the value of the option
/// before it: boost stops there ("the required argument for option '--name' is missing"), where it takes any
/// other word, `--rMax` and `-m125` included. `-P` is one more in MultiDimFit.
const SHORT_OPTIONS: [&str; 16] = ["-d", "-M", "-v", "-h", "-t", "-s", "-H", "-n", "-m", "-D", "-L", "-C", "-U", "-w", "-V", "-i"];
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
const MINIMIZERS: [(&str, &[&str]); 3] =
    [("Minuit", &["Migrad", "Simplex", "Combined", "Scan"]), ("Minuit2", &["Migrad", "Simplex", "Combined", "Scan"]), ("GSLMultiMin", &["ConjugateFR", "ConjugatePR", "BFGS", "BFGS2", "SteepestDescent"])];
/// Flags without a value that change nothing here.
const IGNORED_FLAGS: [&str; 2] = ["--keepFailures", "--cminPreScan"];
/// Combine's runtime defines (`--X-rtd NAME[=value]`) that change nothing this tool computes, on or off: how Combine
/// evaluates, caches and minimises its likelihood, how it looks for a crossing, and what it prints. A name ending in
/// `_` stands for every define that starts with it. (Combine's own numbers follow some of them, as they follow the
/// options of its minimiser: `MINIMIZER_MaxCalls` ends its fits at that many calls, and `FITTER_NEW_CROSSING_ALGO`
/// looks for the ends of the robust fit's interval to within the minimiser's tolerance.)
const HARMLESS_DEFINES: [&str; 11] = [
    "ADDNLL_", "CACHINGPDF_", "SIMNLL_", "MINIMIZER_", "FITTER_", "CMIN_", "DEBUG_", "DBG_", "FAST_VERTICAL_MORPH", "REMOVE_CONSTANT_ZERO_POINT", "NO_ADDNLL_FASTEXIT",
];

#[derive(Default)]
struct Options {
    /// `-h`: print what is taken, and stop.
    help: bool,
    /// Whether `-M` / `--method` was explicitly specified on the command line (for `-h` filtering).
    method_given: bool,
    /// `--quirks list`: print the centralized Combine quirk registry and exit 0.
    list_quirks: bool,
    /// Quirk policy (`--quirks strict|safe`, default `Strict`) and deduplicated notice tracker.
    quirks: QuirkTracker,
    method: String,
    card: String,
    name: String,
    /// `-m`, a `float` in Combine: the file names, the `mh` column and `$MASS` are made from the float.
    mass: f32,
    /// Whether `-m`/`--mass` was explicitly passed on the command line (workspaces preserve their `MH` unless set).
    mass_given: bool,
    toys: i64,
    seed: i32,
    expect_signal: Option<f64>,
    run: String,
    no_fit_asimov: bool,
    bypass_frequentist_fit: bool,
    set: Vec<(String, f64)>,
    set_parameters_raw: Vec<String>,
    freeze: Vec<String>,
    freeze_parameters_raw: Vec<String>,
    float_parameters: Vec<String>,
    freeze_nuisance_groups: Vec<String>,
    freeze_with_attributes: Vec<String>,
    float_all_nuisances: bool,
    redefine_signal_pois: Vec<String>,
    assign_flat_param_prior: bool,
    ranges: Vec<(String, f64, f64)>,
    set_parameter_ranges_raw: Vec<String>,
    r_min: Option<f64>,
    r_max: Option<f64>,
    save_workspace: bool,
    snapshot_name: String,
    snapshot_file: Option<String>,
    override_snapshot_mass: bool,
    workspace_name: String,
    dataset_name: Option<String>,
    cmin_discrete_min_tol: Option<f64>,
    snapshot_loaded: bool,
    algo: String,
    /// Whether an algorithm was given: MultiDimFit has one without (`none`), and none that is an empty word.
    algo_given: bool,
    /// Whether the algorithm was given as `--algorithm`, which is GoodnessOfFit's spelling alone.
    algo_long: bool,
    points: usize,
    points_given: bool,
    align_edges: bool,
    square_dist_poi_step: bool,
    first_point: Option<usize>,
    last_point: Option<usize>,
    save_nll: bool,
    skip_sb: bool,
    skip_b: bool,
    save_shapes: bool,
    with_uncertainties: bool,
    shape_toys: usize,
    do95: bool,
    save_normalizations: bool,
    save_predictions_per_toy: bool,
    init_from_bonly: bool,
    robust_hesse: bool,
    /// `--robustFit 1`: Combine looks for the ends of r's interval itself, and at another rise of the likelihood
    /// than Minos (`r_interval`).
    robust_fit: bool,
    fixed_signal: Option<f64>,
    cl: f64,
    cl_given: bool,
    /// `--rAbsAcc`, `--rRelAcc` and `--cminDefaultMinimizerTolerance`:
    /// - AsymptoticLimits defaults to `0.0005` / `0.005`
    /// - HybridNew defaults to `0.0` / `0.05` (Combine `main` `684754e`).
    r_abs_acc: Option<f64>,
    r_rel_acc: Option<f64>,
    tolerance: f64,
    toys_frequentist: bool,
    toys_no_systematics: bool,
    toys_prior_predictive: bool,
    deepest: bool,
    no_scan: bool,
    /// `--X-rtd MINIMIZER_no_analytic`: Combine's minimiser has the bins' MC-statistics parameters.
    no_analytic: bool,
    keyword_values: Vec<(String, String)>,
    track_parameters: Vec<String>,
    track_errors: Vec<String>,
    /// Physics models & channel masks (`-P`, `--physicsModel`, `--physics-model-file`, `--PO`, `--channel-masks`).
    p_flags: Vec<String>,
    physics_model: Option<String>,
    physics_model_file: Option<String>,
    physics_options: Vec<String>,
    channel_masks: bool,
    /// Significance Wave 2 flags (`--uncapped`, `--pvalue`, `--signalForSignificance`, `--useMinos`).
    uncapped: bool,
    pvalue: bool,
    signal_for_significance: f64,
    signal_for_significance_given: bool,
    use_minos: bool,
    /// AsymptoticLimits & HybridNew Wave 2 flags (`--qtilde`, `--rule`, `--signalStrengthForExpected`, `--singlePoint`, `--getLimitFromGrid`).
    qtilde: bool,
    rule: String,
    signal_for_expected: f64,
    single_point: Option<f64>,
    get_limit_from_grid: Vec<String>,
    get_limit_from_grid_flag: bool,
    /// MultiDimFit Wave 2 flags.
    mdf_parameters: Vec<String>,
    float_other_pois: bool,
    fast_scan: bool,
    skip_initial_fit: bool,
    fixed_point_pois: Vec<(String, f64)>,
    from_file: Option<String>,
    auto_bounds_pois: Vec<String>,
    auto_max_pois: Vec<String>,
    grid_points: Vec<usize>,
    /// HybridNew, FeldmanCousins & GenerateOnly Wave 2 flags.
    lhc_mode: String,
    test_stat: String,
    toys_h: Option<usize>,
    cls_acc: f64,
    full_b_toys: bool,
    save_hybrid_result: bool,
    save_grid: Option<String>,
    read_hybrid_results: bool,
    grid_files: Vec<String>,
    expected_from_grid: Option<f64>,
    significance_flag: bool,
    save_toys: bool,
    toys_file: Option<String>,
    pick_toy: Option<usize>,
    /// Wave 4 Bayesian & ChannelCompatibilityCheck flags.
    prior: String,
    tries: Option<usize>,
    iterations: Option<usize>,
    burn_in_steps: Option<usize>,
    proposal: String,
    save_chain: bool,
    ccc_groups: Vec<String>,
    /// Wave 4 semantic `--X-rtd` runtime configuration (`G3.07`).
    rtd: SemanticRtdConfig,
    /// What Combine says of the names of its minimisers, where it does not know one.
    unknown_minimizer: Option<String>,
    /// The first thing on the line that Combine reads and this tool refuses (`Refused`).
    refused: Option<String>,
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
    let shown = if text.is_empty() { String::new() } else { format!(" ('{text}')") };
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
    let unsigned = text.strip_prefix(['+', '-']).unwrap_or(text).to_ascii_lowercase();
    if unsigned == "nan" || (unsigned.starts_with("nan(") && unsigned.ends_with(')')) {
        return Some(f64::NAN);
    }
    if matches!(unsigned.as_str(), "inf" | "infinity") {
        return Some(if text.starts_with('-') { f64::NEG_INFINITY } else { f64::INFINITY });
    }
    if single {
        text.parse::<f32>().ok().filter(|v| v.is_finite()).map(f64::from)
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
        _ => Err(format!("the argument ('{text}') for option '{name}' is invalid. Valid choices are 'on|off', 'yes|no', '1|0' and 'true|false'")),
    }
}

/// The value of an option that changes nothing here, read as boost reads it for Combine: a whole number is an
/// `int`, and a number a `float`, for which `inf` and `nan` are spelled out and `1e39` is too large.
fn inert(name: &str, reads: Reads, text: &str) -> Result<(), String> {
    let read = match reads {
        Reads::Whole => text.parse::<i32>().is_ok(),
        Reads::Number => read_by_boost(text, true).is_some(),
    };
    if read {
        Ok(())
    } else {
        Err(invalid(name, text))
    }
}

/// boost's words for a long option that ends in its `=`: `--name=`.
fn nothing_after_equals(name: &str) -> String {
    let named = if name == "--" { String::new() } else { format!(" '{name}'") };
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
fn optional_truth(args: &[String], i: &mut usize, name: &str, inline: &Option<String>) -> Result<bool, String> {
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
            let (k, v) = p.split_once('=').ok_or(format!("--setParameters {text}: expected name=value[,name=value...]"))?;
            let k = k.trim();
            Ok((k.to_string(), number(&format!("--setParameters {k}="), v.trim()).map_err(|_| format!("--setParameters {p}: not a number (the pairs are separated by commas)"))?))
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
                    if spec.long == "--do95" {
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
            if word == "-P" {
                k += 2;
                continue;
            }
            if quirks::resolve_short_option(word, COMBINE_OPTIONS).is_some_and(|s| s.takes_value()) {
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
fn parse_limit_rule(rule: &str) -> Result<LimitRule, String> {
    if rule.is_empty() {
        return Ok(LimitRule::Cls);
    }
    match HybridRule::parse(rule)? {
        HybridRule::Cls => Ok(LimitRule::Cls),
        HybridRule::Pmu => Ok(LimitRule::Pmu),
    }
}

/// Parse Combine's `--rule` option for `HybridNew`, enforcing `IR-06` (`CLsplusb` refused).
fn parse_hybrid_rule(rule: &str) -> Result<HybridRule, String> {
    if rule.is_empty() {
        Ok(HybridRule::Cls)
    } else {
        HybridRule::parse(rule)
    }
}

fn known_minimizer(kind: &str, algo: &str) -> bool {
    MINIMIZERS.iter().any(|(k, algos)| *k == kind && algos.contains(&algo))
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
            algo = MINIMIZERS.iter().find(|(k, _)| *k == kind).map_or(default_algo, |(_, algos)| algos[0]);
        } else {
            let parts: Vec<&str> = algo.split(',').collect();
            if parts.len() != 3 {
                return Err(format!("The fallback command from --cminFallbackAlgo {text} is malformed. It should be formatted as Type[,Algo],strategy[:tolerance]"));
            }
            (kind, algo) = (parts[0], parts[1]);
        }
    }
    if known_minimizer(kind, algo) {
        Ok(())
    } else {
        Err(format!("The fallback combination of minimizer type/algo {kind}/{algo}, is not recognized. Please check --cminFallbackAlgo again"))
    }
}

/// C's `atoi`, with which Combine reads the value of a define: the digits the text starts with, after any white
/// space and one sign. What follows them is not read (`1.5` and `1x` are 1), a text without a digit there is 0, and
/// a number beyond a `long` is the `long`'s nearest end, of which an `int` keeps the low 32 bits like of any other
/// (`4294967296` is 0).
fn atoi(text: &str) -> i32 {
    let text = text.trim_start_matches(|c: char| c == ' ' || ('\t'..='\r').contains(&c));
    let (negative, digits) = match text.strip_prefix('-') {
        Some(digits) => (true, digits),
        None => (false, text.strip_prefix('+').unwrap_or(text)),
    };
    let mut value = 0i64;
    for digit in digits.bytes().take_while(u8::is_ascii_digit) {
        let digit = i64::from(digit - b'0');
        value = if negative { value.saturating_mul(10).saturating_sub(digit) } else { value.saturating_mul(10).saturating_add(digit) };
    }
    value as i32
}

/// Whether `name` is one of the five documented Wave 4 semantic `--X-rtd` runtime defines (`G3.07`).
fn is_semantic_rtd_key(name: &str) -> bool {
    matches!(
        name,
        "OPTIMIZE_BOUNDS"
            | "UNBOUND_GAUSSIANS"
            | "REMOVE_CONSTANT_ZERO_POINT"
            | "GENTLE_LEE"
            | "longName"
    ) || name.eq_ignore_ascii_case("longName")
}

/// Parse a boolean value for a semantic `--X-rtd` define, honoring both C `atoi` semantics
/// (`1.5` -> on, `0x1` -> off) and human-readable `true`/`false`/`yes`/`no`/`on`/`off`.
fn parse_semantic_rtd_int(raw: &str) -> i32 {
    let trimmed = raw.trim();
    if trimmed.eq_ignore_ascii_case("true")
        || trimmed.eq_ignore_ascii_case("yes")
        || trimmed.eq_ignore_ascii_case("on")
    {
        1
    } else if trimmed.eq_ignore_ascii_case("false")
        || trimmed.eq_ignore_ascii_case("no")
        || trimmed.eq_ignore_ascii_case("off")
    {
        0
    } else {
        atoi(trimmed)
    }
}

/// Whether a non-semantic runtime define is on, where it changes nothing this tool computes; `None` where it may
/// change what Combine computes, and the run stops. A define that is 0 is the same to Combine as one that was not
/// given (`runtimedef::get`), so one that is off without the option is taken off, whatever it is.
fn runtime_define(name: &str, value: i32) -> Option<bool> {
    let on = value != 0;
    let taken = match name {
        "ADDNLL_ROOREALSUM_KEEPZEROS" => on,
        "ADDNLL_ROOREALSUM_BASICINT" => value > 0,
        // (on in Combine, and a number that the toys of methods this tool does not have are made by)
        "TMCSO_AdaptivePseudoAsimov" => false,
        _ => !on || HARMLESS_DEFINES.iter().any(|h| if h.ends_with('_') { name.starts_with(h) } else { name == *h }),
    };
    taken.then_some(on)
}

fn parse(args: &[String]) -> Result<Options, String> {
    let mut o = Options {
        name: "Test".into(),
        mass: 120.0,
        seed: 123456,
        run: "both".into(),
        points: 50,
        shape_toys: 2000,
        cl: f64::from(0.95f32),
        tolerance: 0.1,
        qtilde: true,
        use_minos: true,
        cls_acc: 0.005,
        ..Default::default()
    };
    let mut seen: Vec<String> = Vec::new();
    let mut i = 0;
    let mut options_over = false;
    let mut refused = Refused::default();
    // The runtime defines: a name, its value, where it stands and how it was given
    let mut defines: Vec<(String, i32, usize, String)> = Vec::new();
    let (mut minimizer, mut algorithm, mut fallbacks) = (String::from("Minuit2"), String::from("Migrad"), Vec::new());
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
            Some(next) if next.len() > 2 && next.starts_with("--") && next.find('=') == Some(next.len() - 1) => Err(nothing_after_equals(name)),
            Some(next) if SHORT_OPTIONS.contains(&next.as_str()) => Err(missing(name)),
            Some(next) if multi && next == "-P" && !NUMBERS_OF_EVERY_METHOD.contains(&name) => Err(missing(name)),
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
                None => return Err(format!("{flag}: not supported; stopping rather than ignoring it")),
            }
        };
        if seen.iter().any(|s| s == name) && !repeatable {
            return Err(format!("option '{name}' cannot be specified more than once"));
        }
        seen.push(name.to_string());
        let val = |i: &mut usize| inline.clone().map(Ok).unwrap_or_else(|| value(i, name));
        // an option without a value takes none: `--toysFrequentist=0` stops Combine too
        let bare = || if inline.is_some() { Err(format!("option '{name}' does not take any arguments")) } else { Ok(true) };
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
            "--datacard" => o.card = val(&mut i)?,
            "--dataset" => o.dataset_name = Some(val(&mut i)?),
            "--name" => o.name = val(&mut i)?,
            "--mass" => {
                o.mass = refused.keep(float("-m", name, &val(&mut i)?)?) as f32;
                o.mass_given = true;
            }
            "--toys" => o.toys = i64::from(whole::<i32>(name, &val(&mut i)?)?),
            "--toysH" => {
                let text = val(&mut i)?;
                let n = whole::<i32>(name, &text)?;
                o.toys_h = Some(refused.keep(
                    usize::try_from(n)
                        .ok()
                        .filter(|&k| k > 0)
                        .ok_or_else(|| format!("--toysH {text}: out of range")),
                ));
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
                        p.parse::<usize>()
                            .ok()
                            .filter(|&n| n > 0)
                            .ok_or_else(|| format!("--gridPoints {text}: expected comma-separated positive integers"))
                    })
                    .collect();
                o.grid_points = refused.keep(parsed);
            }
            "--LHCmode" => o.lhc_mode = val(&mut i)?,
            "--testStat" => o.test_stat = val(&mut i)?,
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
                    parts.into_iter().map(str::trim).filter(|k| !k.is_empty()).map(String::from).collect()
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
                        let wrong = || format!("--setParameterRanges {text}: expected name=lo,hi[:name=lo,hi...]");
                        let (k, r) = part.split_once('=').ok_or_else(wrong)?;
                        let (a, b) = r.split_once(',').ok_or_else(wrong)?;
                        let k = k.trim();
                        let (a, b) = (range_end(&format!("--setParameterRanges {k}="), a)?, range_end(&format!("--setParameterRanges {k}="), b)?);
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
                match text.strip_prefix('-').filter(|m| m.starts_with(|c: char| c.is_ascii_digit())).map(str::parse::<u32>) {
                    Some(Ok(0)) => o.points = 0,
                    Some(Ok(_)) => refused.say(format!("--points {text}: out of range")),
                    _ => o.points = whole::<u32>(name, &text)? as usize,
                }
            }
            "--alignEdges" => o.align_edges = truth(name, &val(&mut i)?)?,
            "--squareDistPoiStep" => o.square_dist_poi_step = bare()?,
            "--firstPoint" => {
                let text = val(&mut i)?;
                match text.strip_prefix('-').filter(|m| m.starts_with(|c: char| c.is_ascii_digit())).map(str::parse::<u32>) {
                    Some(Ok(0)) => o.first_point = Some(0),
                    Some(Ok(_)) => refused.say(format!("--firstPoint {text}: out of range")),
                    _ => o.first_point = Some(whole::<u32>(name, &text)? as usize),
                }
            }
            "--lastPoint" => {
                let text = val(&mut i)?;
                match text.strip_prefix('-').filter(|m| m.starts_with(|c: char| c.is_ascii_digit())).map(str::parse::<u32>) {
                    Some(Ok(0)) => o.last_point = Some(0),
                    Some(Ok(_)) => refused.say(format!("--lastPoint {text}: out of range")),
                    _ => o.last_point = Some(whole::<u32>(name, &text)? as usize),
                }
            }
            "--saveNLL" => o.save_nll = bare()?,
            "--fixedSignalStrength" => o.fixed_signal = Some(refused.keep(single(name, &val(&mut i)?)?)),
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
                o.shape_toys = refused.keep(usize::try_from(whole::<i32>(name, &text)?).map_err(|_| format!("--numToysForShapes {text}: out of range")));
            }
            "--robustHesse" => o.robust_hesse = truth(name, &val(&mut i)?)?,
            "--robustFit" => o.robust_fit = truth(name, &val(&mut i)?)?,
            "--cminDefaultMinimizerType" => minimizer = val(&mut i)?,
            "--cminDefaultMinimizerAlgo" => algorithm = val(&mut i)?,
            "--cminFallbackAlgo" => fallbacks.push(val(&mut i)?),
            "--deepest" => o.deepest = bare()?,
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
                o.tries = Some(refused.keep(
                    usize::try_from(n)
                        .ok()
                        .filter(|&k| k > 0)
                        .ok_or_else(|| format!("--tries {text}: out of range")),
                ));
            }
            "--iterations" => {
                let text = val(&mut i)?;
                let n = whole::<i32>(name, &text)?;
                o.iterations = Some(refused.keep(
                    usize::try_from(n)
                        .ok()
                        .filter(|&k| k > 0)
                        .ok_or_else(|| format!("--iterations {text}: out of range")),
                ));
            }
            "--burnInSteps" => {
                let text = val(&mut i)?;
                let n = whole::<i32>(name, &text)?;
                o.burn_in_steps = Some(refused.keep(
                    usize::try_from(n)
                        .ok()
                        .ok_or_else(|| format!("--burnInSteps {text}: out of range")),
                ));
            }
            "--proposal" => o.proposal = val(&mut i)?,
            "--saveChain" => o.save_chain = bare()?,
            "--group" => o.ccc_groups.push(val(&mut i)?),
            "--keyword-value" => {
                let text = val(&mut i)?;
                match text.split_once('=') {
                    Some((k, v)) if !k.is_empty() => {
                        if matches!(k, "PROCESS" | "CHANNEL" | "SYSTEMATIC" | "MASS") {
                            refused.say(format!("--keyword-value {text}: '{k}' is a protected keyword (PROCESS, CHANNEL, SYSTEMATIC, MASS cannot be overridden)"));
                        } else if let Some(existing) = o.keyword_values.iter_mut().find(|(ek, _)| ek == k) {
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
            "--rAbsAcc" | "--rRelAcc" | "--cminDefaultMinimizerTolerance" | "--cminDiscreteMinTol" => {
                // (doubles in Combine)
                let v = refused.keep(real(name, name, &val(&mut i)?, false)?);
                match name {
                    "--rAbsAcc" => o.r_abs_acc = Some(v),
                    "--rRelAcc" => o.r_rel_acc = Some(v),
                    "--cminDiscreteMinTol" => {
                        if v < 0.0 {
                            refused.say(format!("--cminDiscreteMinTol {}: must be non-negative", g(v, 6)));
                        } else {
                            o.cmin_discrete_min_tol = Some(v);
                        }
                    }
                    _ => o.tolerance = v,
                }
            }
            f if IGNORED_FLAGS.contains(&f) => {
                bare()?;
            }
            f => match IGNORED_WITH_VALUE.iter().find(|(known, _)| *known == f) {
                Some((_, reads)) => inert(f, *reads, &val(&mut i)?)?,
                None => return Err(format!("{f}: not supported; stopping rather than ignoring it")),
            },
        }
        i += 1;
    }
    // (Combine checks its minimisers once the line is read and it has its method: `main` stops the run there)
    o.unknown_minimizer = if known_minimizer(&minimizer, &algorithm) {
        fallbacks.iter().find_map(|text| fallback(text, &minimizer, &algorithm).err())
    } else {
        Some(format!("The combination of minimizer type/algo {minimizer}/{algorithm}, is not recognized. Please set these with --cminDefaultMinimizerType and --cminDefaultMinimizerAlgo"))
    };
    // (a line without a datacard: `main`, which looks for the method first, as Combine does)
    if o.method.is_empty() {
        o.method = "AsymptoticLimits".into();
    }
    // Disambiguate `-P`: on MultiDimFit a PhysicsModel name/path selects the physics model while any other `-P`
    // selects a scanned parameter (`--parameters`). On all other methods `-P` selects `--physicsModel`.
    let raw_p = std::mem::take(&mut o.p_flags);
    if o.method == "MultiDimFit" {
        for p in raw_p {
            if o.physics_model.is_none() && o.physics_model_file.is_none() && is_physics_model_arg(&p) {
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
        return Err(format!("unrecognised option '--algorithm' (-M {} takes --algo)", o.method));
    }
    if o.r_max.is_some_and(|top| top <= o.r_min.unwrap_or(0.0)) {
        refused.say(format!("--rMax {}: not above the lower end of r's range, {}", g(o.r_max.unwrap_or(0.0), 6), g(o.r_min.unwrap_or(0.0), 6)));
    }
    let mut semantic_rtd_flags: Vec<String> = Vec::new();
    for (name, value, at, text) in &defines {
        if is_semantic_rtd_key(name) {
            semantic_rtd_flags.push(format!("{name}={}", if *value != 0 { "1" } else { "0" }));
            continue;
        }
        match runtime_define(name, *value) {
            // One of the defines that choose how Combine minimises decides what its minimiser has: without the
            // analytic minimisation the bins' MC-statistics parameters are Minuit's
            Some(on) => o.no_analytic |= on && name == "MINIMIZER_no_analytic",
            None => refused.say_at(*at, format!("--X-rtd {text}: not supported; it may change what Combine computes, and is not ignored")),
        }
    }
    if !semantic_rtd_flags.is_empty() {
        o.rtd = SemanticRtdConfig::parse_rtd_flags(&semantic_rtd_flags)
            .unwrap_or_else(|_| SemanticRtdConfig::default());
    }
    o.refused = refused.first.map(|(_, what)| what);
    if o.seed == -1 {
        // Combine asks OpenSSL for a seed; the keys of the standard library's hasher are the system's random numbers
        use std::hash::{BuildHasher, Hasher};
        o.seed = std::collections::hash_map::RandomState::new().build_hasher().finish() as i32;
    }
    Ok(o)
}

/// Companion workspace snapshot path for a `higgsCombine*.root` output file.
fn snapshot_companion_path(root_path: &Path) -> PathBuf {
    PathBuf::from(format!("{}.snapshot.json", root_path.display()))
}

/// Save a companion `combine_fit_snapshot_v1` JSON snapshot alongside `root_path` (`--saveWorkspace`).
fn save_workspace_snapshot(
    root_path: &Path,
    card_path: &str,
    model: &Model,
    fit_result: Option<&FitResult>,
    label: &str,
    mass: f64,
) -> Result<PathBuf, String> {
    let snap = match fit_result {
        Some(fr) => Snapshot::capture_with_mass(model, fr, label, Some(mass)),
        None => Snapshot::capture_state(model, label, Some(mass)),
    };
    let mut val = snap.to_json();
    if let Some(obj) = val.as_object_mut() {
        let resolved_card = std::fs::canonicalize(card_path)
            .map(|p| p.to_string_lossy().into_owned())
            .unwrap_or_else(|_| card_path.to_string());
        obj.insert("datacard".into(), serde_json::Value::String(resolved_card));
    }
    let snap_path = snapshot_companion_path(root_path);
    let text = serde_json::to_string_pretty(&val).map_err(|e| format!("{}: {e}", snap_path.display()))?;
    std::fs::write(&snap_path, text + "\n").map_err(|e| format!("{}: {e}", snap_path.display()))?;
    println!("Saved workspace snapshot '{}' to {}", snap.label, snap_path.display());
    Ok(snap_path)
}

/// Read a `combine_fit_snapshot_v1` JSON file together with its optional `"datacard"` metadata field.
fn read_snapshot_with_datacard(path: &Path) -> Result<(Snapshot, Option<String>), String> {
    let text = std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let val: serde_json::Value = serde_json::from_str(&text).map_err(|e| format!("{}: {e}", path.display()))?;
    let snap = Snapshot::from_json(&val).map_err(|e| format!("{}: {e}", path.display()))?;
    let datacard = val.get("datacard").and_then(|v| v.as_str()).map(String::from);
    Ok((snap, datacard))
}

/// Locate and load any requested snapshot (`--snapshotName` / `--snapshotFile` / `-d *.snapshot.json` /
/// `-d higgsCombine*.root` with companion `.snapshot.json`), returning `(datacard_path, Option<Snapshot>)`.
fn resolve_snapshot_and_card(o: &Options) -> Result<(String, Option<Snapshot>), String> {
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
                keyword_values: o.keyword_values.clone(),
                ..Default::default()
            };
            candidates.push(snapshot_companion_path(&file_name(&test_o, &o.snapshot_name)));
            test_o.toys = 0;
            test_o.seed = 123456;
            candidates.push(snapshot_companion_path(&file_name(&test_o, &o.snapshot_name)));
        }
        let mut found = candidates.into_iter().find(|p| p.is_file());
        if found.is_none() {
            if let Ok(entries) = std::fs::read_dir(".") {
                let mut paths: Vec<PathBuf> = entries
                    .flatten()
                    .map(|e| e.path())
                    .filter(|p| p.file_name().and_then(|n| n.to_str()).is_some_and(|n| n.ends_with(".snapshot.json")))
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
fn substitute_keywords(text: &str, kvs: &[(String, String)]) -> String {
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
fn load_card_with_keywords(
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

/// Map generic selector unknown-parameter errors back to the originating Combine CLI flag name.
fn map_selector_err(err: String, o: &Options) -> String {
    if let Some(name) = err.strip_prefix("unknown parameter '").and_then(|s| s.strip_suffix('\'')) {
        if o.ranges.iter().any(|(k, _, _)| k == name) {
            return format!("--setParameterRanges: no parameter {name}");
        }
        if o.set.iter().any(|(k, _)| k == name) {
            return format!("--setParameters: no parameter {name}");
        }
        if o.float_parameters.iter().any(|expr| expr.split(',').any(|t| t.trim() == name)) {
            return format!("--floatParameters: no parameter {name}");
        }
        if o.freeze.iter().any(|k| k == name) {
            return format!("--freezeParameters: no parameter {name}");
        }
    }
    err
}

/// The model of the run: with Combine `v11.1.0` (+ PR `#1209`) parameter configuration applied in exact
/// precedence order, optional Wave 2 PhysicsModel & `--channel-masks` applied, and semantic `--X-rtd`
/// bound controls (`OPTIMIZE_BOUNDS`, `UNBOUND_GAUSSIANS`) honored cleanly.
fn prepared(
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
    // matching Combine's `text2workspace.py` -> `combine` pipeline.
    if let Some(file) = &o.physics_model_file {
        let decl = DeclarativeModel::load(Path::new(file))?;
        decl.apply(&mut m)?;
    } else if let Some(spec_name) = &o.physics_model {
        let spec = PhysicsModelSpec::new(spec_name.clone(), o.physics_options.clone());
        physics_model::apply_physics_model(&mut m, &spec)?;
    } else if !o.physics_options.is_empty() {
        let spec = PhysicsModelSpec::new("default", o.physics_options.clone());
        physics_model::apply_physics_model(&mut m, &spec)?;
    }

    // Separate channel-mask `--setParameters` entries (`mask_<ch>=0|1` or glob `mask_CR_*=1`) so
    // `transfer::apply_channel_masks` handles exact channel/bin names AND shell globs cleanly.
    let mut deferred_channel_masks: Vec<(String, bool)> = Vec::new();
    let mut filtered_set_params: Vec<String> = Vec::new();
    for raw_expr in &o.set_parameters_raw {
        let mut kept_parts = Vec::new();
        for part in split_top_level(raw_expr, ',')? {
            let trimmed = part.trim();
            if trimmed.is_empty() {
                continue;
            }
            let mut handled_as_mask = false;
            if let Some((lhs, _)) = trimmed.split_once('=') {
                let lhs = lhs.trim();
                let is_regex = lhs.starts_with("rgx{") || lhs.starts_with("var{");
                let has_glob = lhs.contains('*') || lhs.contains('?') || lhs.contains('[');
                if !is_regex
                    && lhs.starts_with("mask_")
                    && !m.names.iter().any(|n| n == lhs)
                    && (o.channel_masks || has_glob)
                {
                    let parsed = transfer::parse_channel_masks(trimmed)?;
                    deferred_channel_masks.extend(parsed);
                    handled_as_mask = true;
                }
            }
            if !handled_as_mask {
                kept_parts.push(trimmed.to_string());
            }
        }
        if !kept_parts.is_empty() {
            filtered_set_params.push(kept_parts.join(","));
        }
    }

    // Quirk Q005: `lnU`/`shapeU` membership in `allConstrainedNuisances`.
    // In `strict` mode, Combine includes flat `lnU`/`shapeU` nuisances in `allConstrainedNuisances`
    // (we reproduce it and emit `[quirk Q005]`). In `safe` mode, we exclude flat unconstrained
    // nuisances from `allConstrainedNuisances` while preserving explicit literal/regex freezes.
    let has_flat_nuisance = (0..m.names.len()).any(|k| m.is_flat(k));
    let has_all_constrained_freeze = o.freeze.iter().any(|t| t == "allConstrainedNuisances");
    let freeze_params_effective = if has_all_constrained_freeze && has_flat_nuisance {
        if o.quirks.is_strict() {
            o.quirks.emit("Q005");
            o.freeze_parameters_raw.clone()
        } else {
            let safe_constrained: Vec<String> =
                selector::resolve_selector(&m, "allConstrainedNuisances", SelectorScope::Nuisances)
                    .unwrap_or_default()
                    .into_iter()
                    .filter(|p| match p {
                        ParamRef::Param(k) => !m.is_flat(*k),
                        ParamRef::BbBin(_) => true,
                    })
                    .map(|p| p.name(&m).to_string())
                    .collect();
            let expanded_safe = safe_constrained.join(",");
            o.freeze_parameters_raw
                .iter()
                .map(|raw| {
                    split_top_level(raw, ',')
                        .map(|parts| {
                            parts
                                .into_iter()
                                .map(|tok| {
                                    let t = tok.trim();
                                    if t == "allConstrainedNuisances" {
                                        expanded_safe.as_str()
                                    } else {
                                        t
                                    }
                                })
                                .filter(|s| !s.is_empty())
                                .collect::<Vec<_>>()
                                .join(",")
                        })
                        .unwrap_or_else(|_| raw.clone())
                })
                .filter(|s| !s.is_empty())
                .collect()
        }
    } else {
        o.freeze_parameters_raw.clone()
    };

    let cfg = ParamConfig {
        r_min: o.r_min,
        r_max: o.r_max,
        mass: Some(mh(o)),
        snapshot: snapshot.cloned(),
        override_snapshot_mass: o.override_snapshot_mass,
        set_parameter_ranges: o.set_parameter_ranges_raw.clone(),
        set_parameters: filtered_set_params,
        clamp_v10_3: false, // Combine v10.5.1+ PR #1209: strict error on out-of-range --setParameters
        redefine_signal_pois: o.redefine_signal_pois.clone(),
        float_parameters: o.float_parameters.clone(),
        freeze_parameters: freeze_params_effective,
        freeze_nuisance_groups: o.freeze_nuisance_groups.clone(),
        freeze_with_attributes: o.freeze_with_attributes.clone(),
        float_all_nuisances: o.float_all_nuisances,
    };
    apply_combine_v11_config(&mut m, &cfg).map_err(|e| map_selector_err(e, o))?;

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

    if !deferred_channel_masks.is_empty() {
        transfer::apply_channel_masks(&mut m, &deferred_channel_masks)?;
    }

    if o.assign_flat_param_prior {
        m.flat_param_prior = true;
        m.validate_flat_param_prior()?;
    }

    // Primary POI freeze rules: Significance, AsymptoticLimits and FitDiagnostics release the POI even if
    // `--freezeParameters <poi>` was passed (matching Combine); MultiDimFit and GoodnessOfFit stop with a clear message.
    let poi_idx = m.primary_poi();
    if m.constant.contains(&poi_idx) {
        if matches!(o.method.as_str(), "MultiDimFit" | "GoodnessOfFit") {
            let instead = if o.method == "GoodnessOfFit" {
                " (--fixedSignalStrength holds r in the fits of the test)"
            } else {
                ""
            };
            return Err(format!("{} with --freezeParameters {}: not supported yet{instead}", o.method, m.poi));
        }
        m.constant.retain(|&c| c != poi_idx);
    }

    if o.rtd.unbound_gaussians {
        // `--X-rtd UNBOUND_GAUSSIANS=1`: strip bounds from ALL active Gaussian-constrained
        // parameters (including `param` lines) and BB-lite bins via `SemanticRtdConfig`.
        o.rtd.apply_to_model(&mut m);
    }

    if !fits {
        return Ok(m);
    }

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
    Ok(m)
}

/// A parameter Combine would not fit: one that floats in `m` and that `--setParameterRanges` has left outside its
/// range. Combine's variable stays there, and Minuit, which starts every parameter from its error estimate, gets a
/// step of the wrong sign for one without an estimate: it holds the parameter at the middle of the range through
/// the first fit and frees it in the next. A nuisance with a Gaussian constraint has an estimate (text2workspace
/// gives it its width), and Minuit fits it in the range, as it is fitted here. POIs are handled separately.
fn stranded(m: &Model) -> Result<(), String> {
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
fn r_stranded(model: &Model, o: &Options) -> Result<(), String> {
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
    if !model.is_constraint_ignored(poi_idx) && model.constraints.iter().any(|c| c.index == poi_idx) {
        return Ok(());
    }
    let (lo, hi) = model.bounds[poi_idx];
    let v = model.initial[poi_idx];
    if v >= lo && v <= hi {
        return Ok(());
    }
    let middle = o.r_min.is_some() || o.r_max.is_some();
    let why = if middle { " (the middle of the range --rMin and --rMax give)" } else { "" };
    Err(format!(
        "{poi} starts at {v}{why}, outside the range of --setParameterRanges ({lo} to {hi}): Combine leaves it there, and its first fit then holds {poi} at the middle of that range, {}, instead of fitting it. Give {poi} a value in the range: --setParameters {poi}=<value>",
        0.5 * (lo + hi),
        poi = model.poi,
        v = g(v, 6)
    ))
}

/// Combine's result file: `mH` with the mass as C's `%g` writes the float, any `--keyword-value` pairs, the
/// seed when the run has toys, a non-default seed, or `--saveToys` (`bin/combine.cpp:211`), and `quant%.3f.`
/// when `--expectedFromGrid` is set (`bin/combine.cpp:219-220`). When `--X-rtd longName=1` is active, formats
/// extra method/bound tags via [`SemanticRtdConfig::format_output_tag`].
fn file_name(o: &Options, method: &str) -> PathBuf {
    let include_seed = o.toys > 0 || o.seed != 123456 || o.save_toys;
    let quant = o
        .expected_from_grid
        .map(|q| format!("quant{q:.3}."))
        .unwrap_or_default();
    if o.rtd.long_name {
        let mut extras_owned: Vec<(String, String)> = Vec::new();
        if !o.algo.is_empty() {
            extras_owned.push(("algo".into(), o.algo.clone()));
        }
        if !o.prior.is_empty() {
            extras_owned.push(("prior".into(), o.prior.clone()));
        }
        if !o.proposal.is_empty() {
            extras_owned.push(("proposal".into(), o.proposal.clone()));
        }
        if let Some(lo) = o.r_min {
            extras_owned.push(("rMin".into(), g(lo, 6)));
        }
        if let Some(hi) = o.r_max {
            extras_owned.push(("rMax".into(), g(hi, 6)));
        }
        if o.cl_given {
            extras_owned.push(("cl".into(), g(o.cl, 4)));
        }
        for (k, v) in &o.keyword_values {
            extras_owned.push((k.clone(), v.clone()));
        }
        let extras_ref: Vec<(&str, &str)> = extras_owned
            .iter()
            .map(|(k, v)| (k.as_str(), v.as_str()))
            .collect();
        let mass_val: f64 = g(o.mass as f64, 6).parse().unwrap_or(o.mass as f64);
        let tag = o.rtd.format_output_tag(method, &o.name, mass_val, &extras_ref);
        let seed = if include_seed {
            format!(".{}", o.seed)
        } else {
            String::new()
        };
        let quant_dot = o
            .expected_from_grid
            .map(|q| format!(".quant{q:.3}"))
            .unwrap_or_default();
        return PathBuf::from(format!("{tag}{seed}{quant_dot}.root"));
    }
    let mut kws = String::new();
    for (k, v) in &o.keyword_values {
        kws.push_str(&format!("{k}{v}."));
    }
    let seed = if include_seed { format!("{}.", o.seed) } else { String::new() };
    PathBuf::from(format!("higgsCombine{}.{method}.mH{}.{kws}{seed}{quant}root", o.name, g(o.mass as f64, 6)))
}

/// Resolve `--trackParameters` / `--trackErrors` expressions via `selector`.
/// Per Combine (`Combine.cc`), pattern selectors (`rgx{...}`, `var{...}`, `all`, `allConstrainedNuisances`)
/// skip constant/frozen parameters, while explicit literal names are always retained.
fn resolve_tracked(model: &Model, exprs: &[String], flag: &str) -> Result<Vec<ParamRef>, String> {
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
            let matched = selector::resolve_selector(model, token, SelectorScope::AllParams).map_err(|e| {
                if let Some(name) = e.strip_prefix("unknown parameter '").and_then(|s| s.strip_suffix('\'')) {
                    format!("{flag}: no parameter {name}")
                } else {
                    format!("{flag} {token}: {e}")
                }
            })?;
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
fn eval_tracked(model: &Model, fit_res: &FitResult, targets: &[ParamRef]) -> Vec<(f32, f32)> {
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

/// Append numeric `--keyword-value` branches and `trackedParam_*`/`trackedError_*` branches to a `limit` tree.
fn append_extra_limit_branches(
    tree: &mut Tree,
    o: &Options,
    model: &Model,
    tracked_params: &[ParamRef],
    tracked_errors: &[ParamRef],
    param_rows: &[Vec<f32>],
    error_rows: &[Vec<f32>],
) {
    let n_rows = tree.columns.first().map_or(0, |(_, c)| match c {
        Column::F64(v) => v.len(),
        Column::F32(v) => v.len(),
        Column::I32(v) => v.len(),
        _ => 0,
    });
    for (k, v) in &o.keyword_values {
        if let Ok(num) = v.parse::<f32>() {
            if num.is_finite() && !tree.columns.iter().any(|(name, _)| name == k) {
                tree.columns.push((k.clone(), Column::F32(vec![num; n_rows])));
            }
        }
    }
    for (idx, p) in tracked_params.iter().enumerate() {
        let col_name = format!("trackedParam_{}", p.name(model));
        if !tree.columns.iter().any(|(name, _)| name == &col_name) {
            let vals: Vec<f32> = param_rows.iter().map(|r| r[idx]).collect();
            tree.columns.push((col_name, Column::F32(vals)));
        }
    }
    for (idx, p) in tracked_errors.iter().enumerate() {
        let col_name = format!("trackedError_{}", p.name(model));
        if !tree.columns.iter().any(|(name, _)| name == &col_name) {
            let vals: Vec<f32> = error_rows.iter().map(|r| r[idx]).collect();
            tree.columns.push((col_name, Column::F32(vals)));
        }
    }
}

/// Helper to attach static (per-run) tracked parameter/error and keyword-value branches to a `limit` tree.
fn finalize_limit_tree(
    mut tree: Tree,
    model: &Model,
    o: &Options,
    fit_result: Option<&FitResult>,
) -> Result<Tree, String> {
    let tracked_params = resolve_tracked(model, &o.track_parameters, "--trackParameters")?;
    let tracked_errors = resolve_tracked(model, &o.track_errors, "--trackErrors")?;
    let n_rows = tree.columns.first().map_or(0, |(_, c)| match c {
        Column::F64(v) => v.len(),
        Column::F32(v) => v.len(),
        Column::I32(v) => v.len(),
        _ => 0,
    });
    let mut param_rows = Vec::new();
    let mut error_rows = Vec::new();
    if !tracked_params.is_empty() || !tracked_errors.is_empty() {
        let owned;
        let fr = match fit_result {
            Some(r) => r,
            None => {
                owned = fit(model, &[], None, &crate::quiet)?;
                &owned
            }
        };
        let pv: Vec<f32> = eval_tracked(model, fr, &tracked_params).into_iter().map(|(v, _)| v).collect();
        let ev: Vec<f32> = eval_tracked(model, fr, &tracked_errors).into_iter().map(|(_, e)| e).collect();
        param_rows = vec![pv; n_rows];
        error_rows = vec![ev; n_rows];
    }
    append_extra_limit_branches(&mut tree, o, model, &tracked_params, &tracked_errors, &param_rows, &error_rows);
    Ok(tree)
}

/// What `$MASS` stands for in the card's shapes lines: Combine hands the float to text2workspace.py as `%f`, which
/// writes a whole number without a point and anything else as Python writes the number it read back.
fn mass_text(o: &Options) -> String {
    let m: f64 = format!("{:.6}", o.mass as f64).parse().unwrap_or(120.0);
    if m.fract() == 0.0 { format!("{m:.0}") } else { format!("{m}") }
}

fn preamble(o: &Options) {
    println!(" <<< Combine >>> ");
    println!(" <<< combine-fit {}, Combine v11.1.0 command line >>>", env!("CARGO_PKG_VERSION"));
    println!(">>> Random number generator seed is {}", o.seed);
    println!(">>> Method used is {}", o.method);
}

fn mh(o: &Options) -> f64 {
    o.mass as f64
}

/// Combine's `limit` tree from its rows: (limit, limitErr, iToy, quantileExpected).
fn limit_tree(rows: &[(f64, f64, i32, f32)], mh: f64, seed: i32) -> Tree {
    let n = rows.len();
    Tree::new(
        "limit",
        vec![
            ("limit".into(), Column::F64(rows.iter().map(|r| r.0).collect())),
            ("limitErr".into(), Column::F64(rows.iter().map(|r| r.1).collect())),
            ("mh".into(), Column::F64(vec![mh; n])),
            ("syst".into(), Column::I32(vec![1; n])),
            ("iToy".into(), Column::I32(rows.iter().map(|r| r.2).collect())),
            ("iSeed".into(), Column::I32(vec![seed; n])),
            ("iChannel".into(), Column::I32(vec![0; n])),
            ("t_cpu".into(), Column::F32(vec![0.0; n])),
            ("t_real".into(), Column::F32(vec![0.0; n])),
            ("quantileExpected".into(), Column::F32(rows.iter().map(|r| r.3).collect())),
        ],
    )
}

/// A TH1F with the bins `values` and errors `errors` on [0, n] (`CMS_th1x`, as Combine's shapes directories), its
/// entries the number of bins and its statistics summed from the values as given; titled as Combine titles it, with
/// its x axis named after the observable.
fn th1f(name: &str, title: &str, x_title: &str, values: &[f64], errors: &[f64]) -> Histogram {
    let n = values.len();
    let err2: Vec<f64> = errors.iter().map(|e| e * e).collect();
    let mut h = Histogram::new(HistogramClass::TH1F, name, title, Axis::Fixed { bins: n, min: 0.0, max: n as f64 })
        .with_values(values)
        .with_variances(&err2);
    h.x_title = x_title.into();
    h.y_title = "Events / ( 1 )".into();
    let (mut sx, mut sx2) = (0.0, 0.0);
    for (k, v) in values.iter().enumerate() {
        let c = k as f64 + 0.5;
        sx += v * c;
        sx2 += v * c * c;
    }
    h.entries = Some(n as f64);
    h.stats = Some(vec![values.iter().sum(), err2.iter().sum(), sx, sx2]);
    h
}

/// Named directories to write.
type Dirs<'a> = Vec<(&'a str, Result<Directory, WriteError>)>;

/// Write a file of the directories `dirs` and then the `trees`, in that order, uncompressed, with hep-root's writer.
fn write(path: &Path, dirs: Dirs, trees: Vec<Tree>) -> Result<(), String> {
    let fail = |e: WriteError| match e {
        WriteError::Io(e) => e.to_string(), // already names the file
        e => format!("{}: {e}", path.display()),
    };
    let mut top = Directory::new();
    for (name, d) in dirs {
        top.add_directory(name, d.map_err(fail)?).map_err(fail)?;
    }
    for t in trees {
        top.add_tree(t).map_err(fail)?;
    }
    top.write_file(path, &hep_root::write::Options::default()).map_err(fail)
}

/// A result file, laid out as Combine's: the `toys` directory (empty: combine-fit saves no toys, and stops on
/// `--saveToys`), then the `limit` tree.
fn write_result(path: &Path, limit: Tree) -> Result<(), String> {
    write(path, vec![("toys", Ok(Directory::new()))], vec![limit])
}

/// Toy index written to the `iToy` branch of the `limit` TTree.
fn active_i_toy(o: &Options) -> i32 {
    if let Some(k) = o.pick_toy {
        k as i32
    } else if o.toys == -1 && o.toys_file.is_none() {
        -1
    } else if o.toys_file.is_some() {
        1
    } else {
        0
    }
}

/// Companion grid JSON path for `--singlePoint` / `HybridNew` output ROOT files.
fn grid_companion_path(root_path: &Path) -> PathBuf {
    PathBuf::from(format!("{}.grid.json", root_path.display()))
}

/// Companion toys JSON path for `GenerateOnly` output ROOT files.
fn toys_companion_path(root_path: &Path) -> PathBuf {
    PathBuf::from(format!("{}.toys.json", root_path.display()))
}

/// Parse one or more `SinglePointResult` objects from a JSON value (single object, array, or `{"points": [...]}`).
fn parse_single_point_json(val: &serde_json::Value, ctx: &str) -> Result<Vec<SinglePointResult>, String> {
    let parse_one = |obj: &serde_json::Map<String, serde_json::Value>| -> Result<SinglePointResult, String> {
        let r = obj
            .get("r")
            .and_then(serde_json::Value::as_f64)
            .ok_or_else(|| format!("{ctx}: grid entry missing finite 'r'"))?;
        let cls = obj.get("cls").and_then(serde_json::Value::as_f64).unwrap_or(f64::NAN);
        let clsb = obj.get("clsb").and_then(serde_json::Value::as_f64).unwrap_or(f64::NAN);
        let clb = obj.get("clb").and_then(serde_json::Value::as_f64).unwrap_or(f64::NAN);
        let cls_obs = obj
            .get("cls_obs")
            .and_then(serde_json::Value::as_f64)
            .unwrap_or(cls);
        let mut expected = [f64::NAN; 5];
        if let Some(exp) = obj.get("expected") {
            if let Some(map) = exp.as_object() {
                for (idx, (key, _)) in QUANTILES.iter().enumerate() {
                    if let Some(v) = map.get(*key).and_then(serde_json::Value::as_f64) {
                        expected[idx] = v;
                    }
                }
            } else if let Some(arr) = exp.as_array() {
                for (idx, item) in arr.iter().take(5).enumerate() {
                    if let Some(v) = item.as_f64() {
                        expected[idx] = v;
                    }
                }
            }
        }
        Ok(SinglePointResult {
            r,
            cls,
            cls_obs,
            clsb,
            clb,
            expected,
        })
    };

    if let Some(arr) = val.as_array() {
        arr.iter()
            .enumerate()
            .map(|(i, v)| {
                v.as_object()
                    .ok_or_else(|| format!("{ctx}[{i}]: expected JSON object"))
                    .and_then(parse_one)
            })
            .collect()
    } else if let Some(obj) = val.as_object() {
        if let Some(arr) = obj.get("points").and_then(serde_json::Value::as_array) {
            arr.iter()
                .enumerate()
                .map(|(i, v)| {
                    v.as_object()
                        .ok_or_else(|| format!("{ctx}.points[{i}]: expected JSON object"))
                        .and_then(parse_one)
                })
                .collect()
        } else {
            Ok(vec![parse_one(obj)?])
        }
    } else {
        Err(format!("{ctx}: expected JSON object or array"))
    }
}

/// Split comma- or whitespace-separated path specs into individual paths.
fn split_path_list(items: &[String]) -> Vec<String> {
    let mut out = Vec::new();
    for item in items {
        for part in item.split(|c: char| c == ',' || c.is_ascii_whitespace()) {
            let trimmed = part.trim();
            if !trimmed.is_empty() {
                out.push(trimmed.to_string());
            }
        }
    }
    out
}

/// Whether a log message emitted by the optimizer/fitter carries a fit-quality warning (`EXT-15`).
fn is_fit_quality_warning(msg: &str) -> bool {
    msg.contains("LINE SEARCH FAILED")
        || msg.contains("ABNORMAL:")
        || msg.contains("EDM above tolerance")
        || msg.contains("Hessian not positive definite")
        || msg.contains("singular Hessian")
        || msg.contains("NLL is not finite")
        || msg.contains("did not converge")
        || msg.contains("deeper minimum")
        || msg.contains("WARNING:")
}

thread_local! {
    /// Holds a transient L-BFGS-B line-search message until the subsequent Newton polish stage
    /// finishes: dropped if Newton rescues the fit (`converged; NLL ...`), flushed to `stderr` if
    /// the fit finishes unconverged or emits another warning.
    static PENDING_LBFGS_WARN: std::cell::RefCell<Option<String>> = const { std::cell::RefCell::new(None) };
}

/// Forward optimizer / fit-quality warnings emitted via `log` to `stderr`, staying completely
/// silent for normal converged fits (`EXT-15`).
fn combine_warn_log(msg: &str) {
    let trimmed = msg.trim();
    if trimmed.starts_with("fit:") {
        PENDING_LBFGS_WARN.with(|slot| *slot.borrow_mut() = None);
        return;
    }
    if trimmed.contains("LINE SEARCH FAILED") || trimmed.contains("ABNORMAL:") {
        PENDING_LBFGS_WARN.with(|slot| *slot.borrow_mut() = Some(trimmed.to_string()));
        return;
    }
    if trimmed.starts_with("converged") && trimmed.contains("; NLL ") {
        PENDING_LBFGS_WARN.with(|slot| *slot.borrow_mut() = None);
        return;
    }
    if is_fit_quality_warning(trimmed) {
        PENDING_LBFGS_WARN.with(|slot| {
            if let Some(prev) = slot.borrow_mut().take() {
                eprintln!("combine: warning: {prev}");
            }
        });
        eprintln!("combine: warning: {trimmed}");
    }
}

/// Returns true only when `!res.converged` is caused solely by an exact rank-deficient flat
/// direction at a stationary KKT minimum (finite NLL, zero projected gradient, positive
/// semidefinite Hessian with no negative curvature, and no model warnings — e.g. two collinear
/// unconstrained scale parameters in a 1-bin card, matching Minuit2 status 2).
fn is_stationary_flat_valley(model: &Model, res: &FitResult) -> bool {
    if !res.nll.is_finite() || !res.warnings.is_empty() {
        return false;
    }
    if res.edm.is_finite() && res.edm >= 1e-5 {
        return false;
    }
    if res.eigenvalues.iter().any(|v| !v.is_finite()) {
        return false;
    }
    let max_eig = res
        .eigenvalues
        .iter()
        .copied()
        .fold(1.0_f64, |a, b| a.max(b.abs()));
    if let Some(&min_eig) = res.eigenvalues.first() {
        if min_eig < -1e-6 * max_eig {
            return false;
        }
    }
    let (nll_eval, grad) = model.nll_and_grad(&res.point);
    if !nll_eval.is_finite() {
        return false;
    }
    for (k, name) in res.names.iter().enumerate() {
        let Some(idx) = model.names.iter().position(|n| n == name) else {
            continue;
        };
        let g_i = grad[idx];
        if !g_i.is_finite() {
            return false;
        }
        let (lo, hi) = model.bounds[idx];
        let x_i = res.values[k];
        let held_lo = x_i <= lo + 1e-9 && g_i >= 0.0;
        let held_hi = x_i >= hi - 1e-9 && g_i <= 0.0;
        if !held_lo && !held_hi && g_i.abs() > 1e-4 {
            return false;
        }
    }
    true
}

/// Emit fit-quality warnings from `res` to `stderr` and return `Err` if `res` did not converge
/// (unless `allow_unconverged` is true, or `res` reached an exact stationary flat valley).
fn check_fit_quality(
    context: &str,
    res: &FitResult,
    model: Option<&Model>,
    allow_unconverged: bool,
) -> Result<(), String> {
    for w in &res.warnings {
        eprintln!("combine: warning ({context}): {w}");
    }
    if !res.converged {
        if model.is_some_and(|m| is_stationary_flat_valley(m, res)) {
            eprintln!(
                "combine: warning ({context}): flat/singular Hessian at stationary minimum ({}; EDM = {}, NLL = {})",
                res.message,
                g(res.edm, 4),
                g(res.nll, 6)
            );
            return Ok(());
        }
        eprintln!(
            "combine: warning ({context}): fit did not converge ({}; EDM = {}, NLL = {})",
            res.message,
            g(res.edm, 4),
            g(res.nll, 6)
        );
        if !allow_unconverged {
            return Err(format!(
                "{context}: fit did not converge ({}; EDM = {})",
                res.message,
                g(res.edm, 4)
            ));
        }
    }
    Ok(())
}

/// Run `fit` capturing any optimizer warning lines so callers can flush warnings only when the
/// winning start fails to converge or emits post-fit warnings.
fn fit_capturing_warnings(
    model: &Model,
    fixed: &[(String, f64)],
    start: Option<&[f64]>,
) -> Result<(FitResult, Vec<String>), String> {
    let warnings = std::sync::Mutex::new(Vec::<String>::new());
    let res = fit(model, fixed, start, &|msg| {
        if is_fit_quality_warning(msg) {
            if let Ok(mut guard) = warnings.lock() {
                guard.push(msg.trim().to_string());
            }
        }
    })?;
    let captured = warnings.into_inner().unwrap_or_default();
    Ok((res, captured))
}

/// Check convergence and optimizer warnings for the best unconstrained fit of `model` (mirroring
/// `stats::Profile::new_with_hint`), flushing optimizer warnings to `stderr` only when the winning
/// fit did not converge or carries model warnings.
fn check_profile_best_fit(
    context: &str,
    model: &Model,
    hint_r: Option<f64>,
) -> Result<FitResult, String> {
    let poi_idx = model.primary_poi();
    let (lo, hi) = model.bounds[poi_idx];
    let (mut best, mut best_logs) = fit_capturing_warnings(model, &[], None)?;
    let start0 = model.with_value(&model.initial, &model.poi, 0.0_f64.clamp(lo, hi));
    let (alt0, alt0_logs) = fit_capturing_warnings(model, &[], Some(&start0))?;
    if alt0.nll.is_finite() && (!best.nll.is_finite() || alt0.nll < best.nll) {
        best = alt0;
        best_logs = alt0_logs;
    }
    if let Some(hr) = hint_r {
        let start_h = model.with_value(&model.initial, &model.poi, hr.clamp(lo, hi));
        let (alt_h, alt_h_logs) = fit_capturing_warnings(model, &[], Some(&start_h))?;
        if alt_h.nll.is_finite() && (!best.nll.is_finite() || alt_h.nll < best.nll) {
            best = alt_h;
            best_logs = alt_h_logs;
        }
    }
    if !best.converged || !best.warnings.is_empty() {
        for line in &best_logs {
            // Avoid duplicating `res.warnings` lines already emitted by `check_fit_quality`.
            if !line.starts_with("WARNING:") {
                eprintln!("combine: warning ({context}): {line}");
            }
        }
    }
    check_fit_quality(context, &best, Some(model), false)?;
    Ok(best)
}

/// Safe parameter index lookup returning `Err` instead of panicking (`REV-ARCH-05(iii)`).
fn param_index(model: &Model, name: &str) -> Result<usize, String> {
    model
        .names
        .iter()
        .position(|n| n == name)
        .ok_or_else(|| format!("unknown parameter '{name}'"))
}

/// Interpolate AsymptoticLimits from `--getLimitFromGrid` JSON files (with or without a datacard).
fn asymptotic_from_grid(o: &Options, model: Option<&Model>) -> Result<(), String> {
    let rule = parse_limit_rule(&o.rule)?;
    if !(o.cl > 0.0 && o.cl < 1.0) {
        return Err(format!("--cl {}: a limit has a confidence level above 0 and below 1", g(o.cl, 6)));
    }
    if 1.0 - o.cl >= 1.0 {
        return Err(format!("--cl {}: too near 0 for a limit (one minus the level is 1)", g(o.cl, 6)));
    }
    let mut raw_paths = split_path_list(&o.get_limit_from_grid);
    if raw_paths.is_empty() {
        raw_paths = split_path_list(&o.grid_files);
    }
    if raw_paths.is_empty() {
        return Err("AsymptoticLimits --getLimitFromGrid requires at least one grid JSON file".into());
    }
    let mut points = Vec::new();
    for raw in &raw_paths {
        let mut path = PathBuf::from(raw);
        if raw.ends_with(".root") && grid_companion_path(&path).is_file() {
            path = grid_companion_path(&path);
        }
        let text = std::fs::read_to_string(&path)
            .map_err(|e| format!("--getLimitFromGrid {}: {e}", path.display()))?;
        let val: serde_json::Value = serde_json::from_str(&text)
            .map_err(|e| format!("--getLimitFromGrid {}: {e}", path.display()))?;
        points.extend(parse_single_point_json(&val, &path.display().to_string())?);
    }
    let lim = stats::limit_from_grid(&points, o.cl, rule)?;
    let rule_label = match rule {
        LimitRule::Cls => "CLs",
        LimitRule::Pmu => "Pmu",
    };
    let show_observed = matches!(o.run.as_str(), "both" | "observed");
    let show_expected = matches!(o.run.as_str(), "both" | "blind" | "expected");
    let poi_name = model.map_or("r", |m| m.poi.as_str());
    println!("\n -- AsymptoticLimits ( {rule_label} ) --");
    let mut rows = Vec::new();
    if show_observed {
        if let Some(v) = lim.observed {
            println!("Observed Limit: {poi_name} < {v:6.4}");
        }
    }
    if show_expected {
        for (q, v) in [0.025f32, 0.16, 0.5, 0.84, 0.975].iter().zip(&lim.expected) {
            if v.is_finite() {
                println!("Expected {:4.1}%: {poi_name} < {v:6.4}", q * 100.0);
                rows.push((*v, 0.0, 0, *q));
            }
        }
    }
    if show_observed {
        if let Some(v) = lim.observed {
            rows.push((v, 0.0, 0, -1.0));
        }
    }
    let root_path = file_name(o, "AsymptoticLimits");
    let mut tree = limit_tree(&rows, mh(o), o.seed);
    if let Some(m) = model {
        tree = finalize_limit_tree(tree, m, o, None)?;
    }
    write_result(&root_path, tree)
}

fn asymptotic(model: &Model, o: &Options, card_path: &str) -> Result<(), String> {
    if o.get_limit_from_grid_flag || !o.get_limit_from_grid.is_empty() {
        return asymptotic_from_grid(o, Some(model));
    }
    let rule = parse_limit_rule(&o.rule)?;
    let rule_label = match rule {
        LimitRule::Cls => "CLs",
        LimitRule::Pmu => "Pmu",
    };
    let observed = matches!(o.run.as_str(), "both" | "observed");
    let expected = matches!(o.run.as_str(), "both" | "blind" | "expected");
    // (Combine prints a number at any level: the end of a search that has found nothing. The level is a float:
    // 0.99999998 is 1. And below 1.1e-16 one minus the level is 1, and Combine's searches find nothing either)
    if !(o.cl > 0.0 && o.cl < 1.0) {
        return Err(format!("--cl {}: a limit has a confidence level above 0 and below 1", g(o.cl, 6)));
    }
    if 1.0 - o.cl >= 1.0 {
        return Err(format!("--cl {}: too near 0 for a limit (one minus the level is 1)", g(o.cl, 6)));
    }
    // with -t -1 the data are an Asimov dataset, and the limit is "observed" on it. The fits of r on the data and on
    // the Asimov dataset stay in r's range, as Combine's do: where the data's best r is beyond it, the limit is
    // further out than with a range that holds it
    let mut m = model.clone();
    with_r_range(&mut m, o);
    let model = &m;
    // --bypassFrequentistFit counts as --noFitAsimov here, as in Combine
    let prefit = o.run == "blind" || o.no_fit_asimov || o.bypass_frequentist_fit;
    if prefit {
        // the expected limits are then on a dataset made at the parameters' values as they stand, which here is the
        // card's: not after a fit has moved them, nor with a nuisance set by hand
        if o.toys == -1 && o.toys_frequentist && !o.bypass_frequentist_fit {
            return Err("AsymptoticLimits --run blind or --noFitAsimov with -t -1 --toysFrequentist: not supported yet".into());
        }
        if let Some((k, _)) = o.set.iter().find(|(k, _)| model.names.iter().position(|n| n == k).is_some_and(|at| at < model.n_lnn)) {
            return Err(format!("AsymptoticLimits --run blind or --noFitAsimov with --setParameters {k}: not supported yet"));
        }
    }
    let observed = observed && o.run != "blind";
    let toy = active_i_toy(o);
    let legacy_pmu_compat = rule == LimitRule::Pmu && o.quirks.is_strict();
    if legacy_pmu_compat {
        o.quirks.emit("Q003");
    }

    // Check primary fit quality honestly (`EXT-15`) without ever touching observed data when blinded.
    if !prefit {
        let (b_fit, b_logs) = fit_capturing_warnings(model, &[(model.poi.clone(), 0.0)], None)?;
        if !b_fit.converged || !b_fit.warnings.is_empty() {
            for line in &b_logs {
                if !line.starts_with("WARNING:") {
                    eprintln!("combine: warning (AsymptoticLimits B-only fit): {line}");
                }
            }
        }
        check_fit_quality("AsymptoticLimits (B-only fit)", &b_fit, Some(model), false)?;
    }
    if observed {
        let mut data_check = model.clone();
        let poi_idx = data_check.primary_poi();
        if o.qtilde {
            data_check.bounds[poi_idx].0 = 0.0;
        } else if data_check.bounds[poi_idx].0 >= 0.0 {
            data_check.bounds[poi_idx].0 = f64::NEG_INFINITY;
        }
        let _ = check_profile_best_fit("AsymptoticLimits (data fit)", &data_check, None)?;
    }

    // Single-point CLs / Pmu evaluation (`--singlePoint <r>`)
    if let Some(r_pt) = o.single_point {
        let sp_opts = LimitsOptions {
            cl: o.cl,
            blind: o.run == "blind",
            qtilde: o.qtilde,
            rule,
            signal_for_expected: o.signal_for_expected,
            expected_only: o.run == "expected",
            observed_only: o.run == "observed",
            legacy_pmu_compat,
        };
        let sp = stats::single_point(model, r_pt, &sp_opts, &combine_warn_log)?;
        println!("\n -- AsymptoticLimits ( {rule_label} ) --");
        if observed && sp.cls_obs.is_finite() {
            println!(
                "Single point {} = {}: {rule_label} = {:.4}  (CLs = {:.4}, CLs+b = {:.4}, CLb = {:.4})",
                model.poi,
                g(sp.r, 6),
                sp.cls_obs,
                sp.cls,
                sp.clsb,
                sp.clb
            );
        }
        let mut rows = Vec::new();
        if expected {
            for (q, v) in [0.025f32, 0.16, 0.5, 0.84, 0.975].iter().zip(&sp.expected) {
                if v.is_finite() {
                    println!("Expected {:4.1}% ({rule_label} at {} = {}): {:.4}", q * 100.0, model.poi, g(sp.r, 6), v);
                    rows.push((*v, 0.0, toy, *q));
                }
            }
        }
        if observed && sp.cls_obs.is_finite() {
            rows.push((sp.cls_obs, 0.0, toy, -1.0));
        }
        let root_path = file_name(o, "AsymptoticLimits");
        let tree = finalize_limit_tree(limit_tree(&rows, mh(o), o.seed), model, o, None)?;
        write_result(&root_path, tree)?;
        let grid_path = grid_companion_path(&root_path);
        let text = serde_json::to_string_pretty(&sp.to_json())
            .map_err(|e| format!("{}: {e}", grid_path.display()))?;
        std::fs::write(&grid_path, text + "\n")
            .map_err(|e| format!("{}: {e}", grid_path.display()))?;
        if o.save_workspace {
            let best_fit = if observed {
                fit(model, &[], None, &crate::quiet).ok()
            } else {
                None
            };
            save_workspace_snapshot(&root_path, card_path, model, best_fit.as_ref(), "AsymptoticLimits", mh(o))?;
        }
        return Ok(());
    }

    let is_standard_cls = o.qtilde && rule == LimitRule::Cls && o.signal_for_expected == 0.0;
    let mut l = if is_standard_cls {
        stats::limits(model, o.cl, prefit, observed, &combine_warn_log)?
    } else if prefit && observed {
        // Compute pre-fit expected limits via blind mode, and observed limit with the requested qtilde/rule.
        let exp_lim = if expected {
            let exp_opts = LimitsOptions {
                cl: o.cl,
                blind: true,
                qtilde: o.qtilde,
                rule,
                signal_for_expected: o.signal_for_expected,
                legacy_pmu_compat,
                ..LimitsOptions::default()
            };
            stats::limits_with(model, &exp_opts, &combine_warn_log)?.expected
        } else {
            [f64::NAN; 5]
        };
        let obs_opts = LimitsOptions {
            cl: o.cl,
            blind: false,
            qtilde: o.qtilde,
            rule,
            signal_for_expected: 0.0,
            observed_only: true,
            legacy_pmu_compat,
            ..LimitsOptions::default()
        };
        let obs_lim = stats::limits_with(model, &obs_opts, &combine_warn_log)?;
        stats::Limits {
            expected: exp_lim,
            observed: obs_lim.observed,
        }
    } else {
        let lim_opts = LimitsOptions {
            cl: o.cl,
            blind: prefit,
            qtilde: o.qtilde,
            rule,
            signal_for_expected: o.signal_for_expected,
            expected_only: !observed && !prefit,
            observed_only: !expected,
            legacy_pmu_compat,
        };
        stats::limits_with(model, &lim_opts, &combine_warn_log)?
    };

    if is_standard_cls {
        if let Some(mut limit) = l.observed {
            let poi_idx = model.primary_poi();
            let best = |m: &Model| -> Result<f64, String> { Ok(fit(m, &[], None, &crate::quiet)?.point[poi_idx]) };
            let at = |r: f64, top: f64| r >= top * (1.0 - 1e-6);
            let (lo, top) = model.bounds[poi_idx];
            let mut r = best(model)?;
            // Where Combine's own search for the observed limit ends (`AsymptoticLimits::runLimit`): it looks from the
            // best r to three of the errors its fit has for r beyond it, takes that end five times to its double, and
            // where the limit is further still it prints the end, which is no limit. The error is Minuit's, and at
            // the least a fiftieth of r's range. At an end of a range that the fit would leave it is no measure of
            // anything: at most the range, and half of it or more where the likelihood is flat across the range
            // (0.65 to 1 of it in every run of Combine looked at); only at a top that the likelihood falls steeply
            // towards is it small (b100's 0.036 of the range)
            let search_ends = |r: f64, top: f64, errors: f64| 32.0 * (r.max(0.0) + 3.0 * errors * (top - lo));
            // The top of r's range is the one Combine fits the data in: after its search for the expected limits,
            // where that runs first. It counts where the best r is at the top, and the limit is measured from there,
            // and where the limit is far above the range
            let mut reached = top;
            if o.run == "both" && (at(r, top) || limit > search_ends(r, top, 0.5)) {
                reached = top_after_expected_search(&stats::asimov_background(model, prefit, &crate::quiet), o)?;
            }
            if at(r, top) && reached > top {
                let mut wide = model.clone();
                wide.bounds[poi_idx].1 = reached;
                l.observed = stats::limits(&wide, o.cl, prefit, true, &crate::quiet)?.observed;
                limit = l.observed.unwrap_or(limit);
                r = best(&wide)?;
            }
            let stuck = at(r, reached);
            let (nearest, furthest) = (search_ends(r, reached, 0.02), search_ends(r, reached, 1.0));
            let ends = format!("between {} and {} (32 times the sum of the best r and three of the errors its fit has for r)", g(nearest, 6), g(furthest, 6));
            let search = if limit > furthest {
                format!(". Combine's own search for the limit ends before it, {ends}, and Combine prints where it ends")
            } else if limit > search_ends(r, reached, if stuck { 0.02 } else { 0.5 }) {
                format!(". Combine's own search for the limit ends {ends}, and where that is before the limit Combine prints where it ends")
            } else {
                String::new()
            };
            let widened = if reached > top { format!(", where Combine's search for the expected limits has taken it from {}", g(top, 6)) } else { String::new() };
            if stuck && search.is_empty() {
                eprintln!("combine: the best fit of r is at the top of its range, {}{widened}: the observed limit is measured from there, as Combine's is, and is further out than with a range that holds the best fit (--rMax)", g(reached, 6));
            } else if stuck {
                eprintln!(
                    "combine: the best fit of r is at the top of its range, {}{widened}: the observed limit, {}, is measured from there and is further out than with a range that holds the best fit (--rMax){search}",
                    g(reached, 6),
                    g(limit, 6)
                );
            } else if !search.is_empty() {
                eprintln!("combine: the observed limit, {}, is far above r's range, {} to {}{widened} (--rMax){search}", g(limit, 6), g(lo, 6), g(reached, 6));
            }
        }
    }
    println!("\n -- AsymptoticLimits ( {rule_label} ) --");
    let mut rows = Vec::new();
    if observed {
        if let Some(v) = l.observed {
            println!("Observed Limit: {} < {v:6.4}", model.poi);
        }
    }
    if expected {
        for (q, v) in [0.025f32, 0.16, 0.5, 0.84, 0.975].iter().zip(&l.expected) {
            println!("Expected {:4.1}%: {} < {v:6.4}", q * 100.0, model.poi);
            rows.push((*v, 0.0, toy, *q));
        }
    }
    if observed {
        if let Some(v) = l.observed {
            rows.push((v, 0.0, toy, -1.0));
        }
    }
    let root_path = file_name(o, "AsymptoticLimits");
    let tree = finalize_limit_tree(limit_tree(&rows, mh(o), o.seed), model, o, None)?;
    write_result(&root_path, tree)?;
    if o.save_workspace {
        let best_fit = if observed {
            fit(model, &[], None, &crate::quiet).ok()
        } else {
            None
        };
        save_workspace_snapshot(&root_path, card_path, model, best_fit.as_ref(), "AsymptoticLimits", mh(o))?;
    }
    Ok(())
}

/// The top of r's range when Combine's AsymptoticLimits comes to fit the data. Its search for the expected limits
/// runs first, takes the top to 1.1 times every r it tries at or beyond it, and the range stays that way
/// (`AsymptoticLimits::findExpectedLimitFromCrossing`). This is that search on the Asimov dataset `asimov`, step for
/// step. The median: by steps of a twentieth of the range from 0, halved when a step has come more than halfway to
/// the level and each time one is past it. The other limits: by bisection, the 2.5% and 16% ones below the median
/// (from the bottom of the range, and from the limit before), the 84% and 97.5% ones between the limit before and
/// the median plus two and four of its standard deviations. A search stops within `--rRelAcc` or `--rAbsAcc` of the
/// crossing, or where the NLL is within a twentieth of the minimiser's tolerance of the level, and one that is
/// that near before its first step gives Combine no number: the limits end there, and so does the widening. (The
/// searches below the median try nothing beyond the range. They count where the steps have stopped short of the
/// median, which they do from a top far below it, `--rMax 0.001`: the relative accuracy is met by the distance
/// alone, the 2.5% limit is found at that "median", the 16% one has nowhere to go, and the range stays where the
/// steps left it.)
fn top_after_expected_search(asimov: &Model, o: &Options) -> Result<f64, String> {
    let poi_idx = asimov.primary_poi();
    let top = asimov.bounds[poi_idx].1;
    let mut reached = top;
    let mut p = stats::Profile::new(asimov);
    let nll0 = p.min_nll;
    let alpha = 1.0 - o.cl;
    // the NLL above the best fit where the limit of a quantile is
    let level = |quantile: f64| 0.5 * (stats::norm_ppf(quantile) + stats::norm_isf(quantile * alpha)).powi(2);
    let r_abs_acc = o.r_abs_acc.unwrap_or(0.0005);
    let r_rel_acc = o.r_rel_acc.unwrap_or(0.005);
    let accurate = |r: f64, err: f64| err <= (r_rel_acc * r).max(r_abs_acc);
    let close = 0.05 * o.tolerance;

    // the first step is compared with the NLL in the middle of the range, where Combine has put r before it starts,
    // the nuisances at the best fit
    let wanted = level(0.5);
    let mut there = asimov.nll(&asimov.with_value(&p.best.point, &asimov.poi, 0.5 * top)) - nll0;
    let (mut r, mut err, mut overstepped) = (0.05 * top, top, false);
    let mut stride = r;
    let mut stepped = false;
    // (Combine's loops end by the accuracies alone; these also end where a step no longer moves r, as none does once
    // the accuracies are 0. The dataset has a median limit, so the steps reach the level)
    for step in 0.. {
        if accurate(r, err) {
            break;
        }
        if step == 100_000_000 {
            return Err(format!("the search for the expected limits has not reached the median in {step} steps of {} from the top of r's range, {}", g(0.05 * top, 6), g(top, 6)));
        }
        if r >= reached {
            reached = 1.1 * r;
        }
        let here = p.nll(r) - nll0;
        stepped = true;
        if (here - wanted).abs() < close {
            break;
        }
        let from = r;
        if here < wanted {
            if wanted - here < 0.5 * (wanted - there).abs() {
                stride *= 0.5;
            }
            r += stride;
        } else {
            stride *= 0.5;
            overstepped = true;
            r -= stride;
        }
        if overstepped {
            err = stride;
        }
        there = here;
        if r == from {
            break;
        }
    }
    if !stepped {
        return Ok(reached);
    }
    let median = r;
    let sigma = median / stats::norm_isf(0.5 * alpha);
    {
        // a limit, or none where the search has made no step
        let mut bisect = |quantile: f64, mut lo: f64, mut hi: f64| {
            let wanted = level(quantile);
            let (mut r, mut err) = (0.5 * (lo + hi), 0.5 * (hi - lo));
            let mut stepped = false;
            while !accurate(r, err) {
                if r >= reached {
                    reached = 1.1 * r;
                }
                let here = p.nll(r) - nll0;
                stepped = true;
                if (here - wanted).abs() < close {
                    break;
                }
                if here < wanted {
                    lo = r;
                } else {
                    hi = r;
                }
                let from = r;
                (r, err) = (0.5 * (lo + hi), 0.5 * (hi - lo));
                if r == from {
                    break;
                }
            }
            stepped.then_some(r)
        };
        let bottom = asimov.bounds[poi_idx].0.max(0.0);
        let mut the_rest = || {
            let lowest = bisect(0.025, bottom, median)?;
            bisect(0.16, lowest, median)?;
            let above = bisect(0.84, median, median + 2.0 * sigma)?;
            bisect(0.975, above, median + 4.0 * sigma)
        };
        the_rest();
    }
    Ok(reached)
}

fn significance(model: &Model, o: &Options, card_path: &str) -> Result<(), String> {
    if o.toys > 0 && o.toys_file.is_none() {
        return Err("Significance with -t N (N > 0) is not supported yet".into());
    }
    let mut m = model.clone();
    if o.redefine_signal_pois.is_empty()
        && o.physics_model.is_none()
        && o.physics_model_file.is_none()
        && !o.snapshot_loaded
    {
        let poi_idx = m.primary_poi();
        m.bounds[poi_idx].1 = m.r_max.unwrap_or(f64::INFINITY);
    }
    let asimov = o.toys == -1 && o.toys_file.is_none();
    let opts = SignificanceOptions {
        expected: false, // `dataset()` already applied `-t -1` or `--toysFile`
        expect_signal: 0.0,
        uncapped: o.uncapped,
        signal_for_significance: o.signal_for_significance,
        use_minos: o.use_minos,
    };
    // Verify primary free and null fits converged honestly (`EXT-15`).
    {
        let mut m_check = m.clone();
        let poi_idx = m_check.primary_poi();
        let mu0 = opts.signal_for_significance;
        if opts.uncapped {
            if m_check.bounds[poi_idx].0 >= mu0 || m_check.bounds[poi_idx].0 == 0.0 {
                m_check.bounds[poi_idx].0 = f64::NEG_INFINITY;
            }
        } else {
            m_check.bounds[poi_idx].0 = mu0;
        }
        let hint = (mu0 != 0.0).then_some(mu0);
        let best_fit = check_profile_best_fit("Significance (free fit)", &m_check, hint)?;
        let (null_fit, null_logs) =
            fit_capturing_warnings(&m_check, &[(m_check.poi.clone(), mu0)], Some(&best_fit.point))?;
        if !null_fit.converged || !null_fit.warnings.is_empty() {
            for line in &null_logs {
                if !line.starts_with("WARNING:") {
                    eprintln!("combine: warning (Significance null fit): {line}");
                }
            }
        }
        check_fit_quality("Significance (null fit)", &null_fit, Some(&m_check), false)?;
    }
    let s = stats::significance_with(&m, &opts, &combine_warn_log)?;
    println!("\n -- Significance -- ");
    let stored = if o.pvalue {
        println!("p-value of background: {}", g(s.pvalue, 6));
        println!("       (Significance = {})", g(s.significance, 6));
        s.pvalue
    } else {
        println!("Significance: {}", g(s.significance, 6));
        s.significance
    };
    let i_toy = if let Some(k) = o.pick_toy {
        k as i32
    } else if asimov {
        -1
    } else if o.toys_file.is_some() {
        1
    } else {
        0
    };
    let row = (stored, 0.0, i_toy, -1.0);
    let root_path = file_name(o, "Significance");
    let tree = finalize_limit_tree(limit_tree(&[row], mh(o), o.seed), &m, o, None)?;
    write_result(&root_path, tree)?;
    if o.save_workspace {
        let best_fit = fit(&m, &[], None, &crate::quiet).ok();
        save_workspace_snapshot(&root_path, card_path, &m, best_fit.as_ref(), "Significance", mh(o))?;
    }
    Ok(())
}

/// The signal strength a dataset is generated at (`-t`): `--expectSignal`, without it the POI of `--setParameters`,
/// and 0 with neither. A value outside the POI's range is moved to the range's nearer end, as RooFit moves the value
/// Combine gives its variable: the dataset is then not the one asked for, and a line says so.
fn generated_signal(model: &Model, o: &Options) -> f64 {
    let set = o.set.iter().rev().find(|(k, _)| *k == model.poi).map(|(_, v)| *v);
    let asked = o.expect_signal.or(set).unwrap_or(0.0);
    let (lo, top) = model.bounds[model.primary_poi()];
    let r = asked.clamp(lo, top);
    // (an end of the range is a float, and `--expectSignal 0.7` is at the top of `--rMax 0.7`, as it is in Combine,
    // which keeps both as floats)
    if r as f32 != asked as f32 {
        eprintln!(
            "combine: a signal strength of {} is outside {}'s range, {} to {}: the dataset is generated at {} = {}, as Combine's is (--rMax and --setParameterRanges r=lo,hi set the range)",
            // (the float Combine has, as short as it reads back: 20.000002 is outside a range that ends at 20)
            if (asked as f32).abs() < 1e9 { (asked as f32).to_string() } else { format!("{:e}", asked as f32) },
            model.poi,
            g(lo, 6),
            g(top, 6),
            model.poi,
            g(r, 6)
        );
    }
    r
}

/// Load a saved toy from `--toysFile` (accepting either a `.toys.json` / `.json` file or a
/// `GenerateOnly` `.root` path whose companion `.toys.json` exists) and select 1-based `--pickToy`.
fn load_replayed_toy(model: &Model, o: &Options, raw_path: &str) -> Result<Model, String> {
    let mut path = PathBuf::from(raw_path);
    if raw_path.ends_with(".root") && toys_companion_path(&path).is_file() {
        path = toys_companion_path(&path);
    }
    let ensemble = toys::load_toys(&path)?;
    let one_based = match o.pick_toy {
        Some(k) => k,
        None if o.toys <= 1 => 1,
        None => {
            return Err(format!(
                "--toysFile {}: pass --pickToy <1..={}> (or -t 1) to select a toy for single-dataset replay",
                path.display(),
                ensemble.len()
            ));
        }
    };
    let toy = toys::pick_toy_1based(&ensemble, one_based)?;
    if toy.n_obs.len() != model.bins.len() {
        return Err(format!(
            "--toysFile {}: toy #{one_based} has {} bins, model expects {}",
            path.display(),
            toy.n_obs.len(),
            model.bins.len()
        ));
    }
    if toy.gobs.len() != model.names.len() {
        return Err(format!(
            "--toysFile {}: toy #{one_based} has {} parameters, model expects {}",
            path.display(),
            toy.gobs.len(),
            model.names.len()
        ));
    }
    if toy.bb_gobs.len() != model.bins.len() {
        return Err(format!(
            "--toysFile {}: toy #{one_based} has {} BB-lite entries, model expects {}",
            path.display(),
            toy.bb_gobs.len(),
            model.bins.len()
        ));
    }
    Ok(toy.to_model(model))
}

/// The model holding the dataset of the run: the data, a replayed toy (`--toysFile` + `--pickToy`), or with `-t -1`
/// an Asimov dataset at `generated_signal`, made at the parameters' values as they stand, or with `--toysFrequentist`
/// at a fit of the nuisances to the data, whose values the global observables then take and the run starts from
/// (Combine's snapshot holds them); `--bypassFrequentistFit` leaves that fit out, and the observables take the values
/// the nuisances have.
fn dataset(model: &Model, o: &Options) -> Result<Model, String> {
    if let Some(toys_file) = &o.toys_file {
        return load_replayed_toy(model, o, toys_file);
    }
    match o.toys {
        0 => Ok(model.clone()),
        -1 => {
            let r = generated_signal(model, o);
            if !o.toys_frequentist || o.bypass_frequentist_fit {
                let at = model.with_value(&model.initial, &model.poi, r);
                // --toysFrequentist without its fit: the global observables still move to the nuisances' values,
                // which are the card's (a gmN parameter starts at N + 1, and its observable goes there from N)
                let gobs = o.toys_frequentist.then(|| {
                    let mut gobs = model.gobs.clone();
                    for k in model.constraints.iter().map(|c| c.index).chain(model.poisson.iter().copied()) {
                        if !model.is_constraint_ignored(k) {
                            gobs[k] = model.initial[k].clamp(model.gobs_bounds[k].0, model.gobs_bounds[k].1);
                        }
                    }
                    gobs
                });
                return Ok(model.with_data(Some(model.bin_yields(&at, true)), gobs, None));
            }
            let (mut asimov, fitted) = stats::asimov_fitted(model, r)?;
            for k in 0..asimov.names.len() {
                if !asimov.pois.contains(&k) {
                    asimov.initial[k] = fitted.point[k];
                }
            }
            Ok(asimov)
        }
        _ => Err(format!("{} with -t {}: not supported yet", o.method, o.toys)),
    }
}

/// Whether Combine's minimiser has nothing but the POI in a fit: there is no nuisance, or every one is held. The bins'
/// MC-statistics parameters are not the minimiser's, which Combine minimises analytically, unless that is switched
/// off (`--X-rtd MINIMIZER_no_analytic`). `fitted` are the names of the fit's free parameters.
fn only_r_floats(model: &Model, o: &Options, fitted: &[String]) -> Result<bool, String> {
    let bins = o.no_analytic && (0..model.bins.len()).any(|b| model.bb[b] && model.bb_frozen[b].is_none());
    if bins {
        return Ok(false);
    }
    for n in fitted {
        if *n != model.poi {
            let idx = param_index(model, n)?;
            if model.bounds[idx].0 < model.bounds[idx].1 {
                return Ok(false);
            }
        }
    }
    Ok(true)
}

/// What `--robustFit 1` leaves of r's interval where nothing but r is fitted. Combine's search for each end starts
/// with a minimisation at the best fit with r held, and its minimiser fails where it has nothing to minimise
/// ("Minimization failed at r = 2"): no end is found, and FitDiagnostics and MultiDimFit then give the distance to
/// each end of r's range, as they do for any interval that was not found.
const ROBUST_FIT_UNFOUND: &str = "combine: --robustFit: nothing but r is fitted, and Combine's search for the ends of r's interval fails then (its minimiser has nothing to minimise with r held): r's interval is the distance to each end of its range, as Combine's is; run without --robustFit for the 68% interval";

/// The error level `FitterAlgoBase::doFit` asks its minimiser for: half the quantile of a chi-square that leaves 0.32
/// above it, 0.494473. Its 68% is 0.68, where a rise of 0.5 has one standard deviation, 0.6827.
fn level_68() -> f64 {
    0.5 * stats::norm_isf(0.16).powi(2)
}

/// Minuit's error level in the fits of FitDiagnostics and MultiDimFit: the rise of the NLL its errors stand for,
/// and the one Minos looks for. Combine asks for `level_68`, as a float, and makes its minimiser anew for every
/// step it takes with it (the fit, Hesse, Minos), so that the level is RooFit's own for a likelihood, 0.5, after
/// all. The minimiser is only made anew to switch the analytic minimisation of the bins' MC-statistics parameters
/// on and off (`CascadeMinimizer::improve`, `hesse`, `minos`): with `--X-rtd MINIMIZER_no_analytic` it stays, and
/// the level with it, whether the card has such parameters or not.
fn minuit_level(o: &Options) -> f64 {
    if o.no_analytic {
        f64::from(level_68() as f32)
    } else {
        0.5
    }
}

/// The rise of the NLL at the ends of r's 68% interval: Minuit's level where Minos looks for them, and `level_68`
/// where Combine looks itself (`--robustFit 1`; `FitterAlgoBase::doFit` adds it to the NLL of the best fit). At
/// 0.494473 the interval is 0.55% narrower for a parabola than at 0.5.
fn interval_rise(o: &Options) -> f64 {
    if o.robust_fit {
        level_68()
    } else {
        minuit_level(o)
    }
}

/// Where the profile likelihood in the primary POI rises by `rise` on either side of its minimum, as distances from
/// `r_hat`, the best fit they are quoted with. Supports both default `r >= 0` and arbitrary bounded/unbounded single
/// redefined POIs (`--redefineSignalPOIs`).
fn r_interval(model: &Model, r_hat: f64, rise: f64) -> Result<(f64, f64), String> {
    let mut p = stats::Profile::new(model);
    let best = p.best_r;
    let below = |x: f64| (r_hat - x).max(0.0);
    let above = |x: f64| (x - r_hat).max(0.0);
    let mut f = |r: f64| p.q(r) - 2.0 * rise;
    let (bottom, top) = model.bounds[model.primary_poi()];
    let lo = if best <= bottom {
        bottom
    } else if bottom.is_finite() {
        if f(bottom) > 0.0 {
            brentq(&mut f, bottom, best, 1e-6, 1e-6, 100)?
        } else {
            bottom
        }
    } else {
        let mut step = 0.5_f64.max(best.abs() * 0.5);
        let mut low = best - step;
        for _ in 0..60 {
            if f(low) > 0.0 {
                break;
            }
            step *= 2.0;
            low = best - step;
        }
        if f(low) <= 0.0 {
            low
        } else {
            brentq(&mut f, low, best, 1e-6, 1e-6, 100)?
        }
    };
    if best >= top {
        return Ok((below(lo), 0.0)); // at the range's end: nothing above it
    }
    let mut hi = if top.is_finite() {
        ((best * 1.5).max(best + 0.5)).min(top)
    } else {
        (best * 1.5).max(best + 0.5)
    };
    for _ in 0..60 {
        if f(hi) > 0.0 || hi >= top {
            break;
        }
        hi = (best + (hi - best) * 2.0).min(top);
    }
    if f(hi) <= 0.0 {
        return Ok((below(lo), above(if top.is_finite() { top } else { hi })));
    }
    let up = brentq(&mut f, best, hi, 1e-6, 1e-6, 100)?;
    Ok((below(lo), above(up)))
}

/// Like [`r_interval`], with explicit `Q006` disjoint-68%-interval detection on the lower side for
/// `MultiDimFit --algo singles`:
/// - `Strict`: reports the nearest lower crossing to `best` (matching Combine) and emits `[quirk Q006]`.
/// - `Safe`: reports the outermost lower crossing with an explicit `[quirk Q006 (safe)]` notice.
fn r_interval_singles(
    model: &Model,
    r_hat: f64,
    rise: f64,
    quirks: &QuirkTracker,
) -> Result<(f64, f64), String> {
    let (lo_dist, hi_dist) = r_interval(model, r_hat, rise)?;
    let (bottom, _) = model.bounds[model.primary_poi()];
    let mut p = stats::Profile::new(model);
    let best = p.best_r;
    let target = 2.0 * rise;
    let search_lo = if bottom.is_finite() {
        bottom
    } else {
        (r_hat - lo_dist).min(best - 1.0)
    };
    if best - search_lo <= 1e-4 {
        return Ok((lo_dist, hi_dist));
    }
    // Sample a 32-segment grid on [search_lo, best] to detect any disjoint lower island where
    // `q(r) - target` crosses downward (> 0 -> <= 0) more than once.
    const N_GRID: usize = 32;
    let mut xs = Vec::with_capacity(N_GRID + 1);
    let mut fs = Vec::with_capacity(N_GRID + 1);
    for k in 0..=N_GRID {
        let x = search_lo + (k as f64 / N_GRID as f64) * (best - search_lo);
        xs.push(x);
        fs.push(p.q(x) - target);
    }
    let mut downward_brackets: Vec<(f64, f64)> = Vec::new();
    for k in 0..N_GRID {
        if fs[k] > 1e-4 && fs[k + 1] <= 0.0 {
            downward_brackets.push((xs[k], xs[k + 1]));
        }
    }
    if downward_brackets.len() >= 2 {
        let (outer_a, outer_b) = downward_brackets[0];
        let (near_a, near_b) = *downward_brackets.last().unwrap();
        let mut f_root = |r: f64| p.q(r) - target;
        let lo_outer = brentq(&mut f_root, outer_a, outer_b, 1e-6, 1e-6, 100).unwrap_or(r_hat - lo_dist);
        let lo_nearest = brentq(&mut f_root, near_a, near_b, 1e-6, 1e-6, 100).unwrap_or(r_hat - lo_dist);
        if (lo_nearest - lo_outer).abs() > 1e-4 {
            if quirks.is_strict() {
                quirks.emit("Q006");
                return Ok(((r_hat - lo_nearest).max(0.0), hi_dist));
            } else {
                quirks.emit_with_detail(
                    "Q006",
                    &format!(
                        "disjoint 68% set on {} (nearest lower crossing {}, outermost {}); reporting outermost",
                        model.poi,
                        g(lo_nearest, 5),
                        g(lo_outer, 5)
                    ),
                );
                return Ok(((r_hat - lo_outer).max(0.0), hi_dist));
            }
        }
    }
    Ok((lo_dist, hi_dist))
}

/// A nuisance parameter of Combine's trees: the model's parameter, or the Barlow-Beeston-lite parameter of a bin.
#[derive(Debug, Clone, Copy)]
enum Param {
    Model(usize),
    Bin(usize),
}

/// One nuisance of Combine's trees: its name, where its value is, whether it has a global observable, and whether
/// the command line holds it (`--freezeParameters`): Combine's trees then have its observable and not its value.
struct Nuisance {
    name: String,
    param: Param,
    constrained: bool,
    frozen: bool,
}

/// Whether Combine keeps the card's cell `c`: its rate is not 0 (a gmN factor on it makes it 1e-6, so it stays).
fn live(card: &Datacard, c: usize) -> bool {
    card.rates[c] != 0.0 || card.gammas.iter().any(|g| g.alphas.iter().any(|&(k, a)| k == c && a != 0.0))
}

/// The nuisance parameters of Combine's trees, in its order: the card's systematic lines in the card's order, without
/// those that act on no process of non-zero rate (`DatacardParser.py` drops them), rateParams not among them; then
/// the autoMCStats parameters bin by bin, the per-process ones of a bin in the order of its processes. `card` is the
/// card as written, `m` the model of the run.
fn tree_nuisances(card: &Datacard, m: &Model) -> Vec<Nuisance> {
    let mut out = Vec::new();
    for name in &card.systematics {
        let param_line = card.params.iter().any(|p| p.name == *name);
        let ln = card.lognormals.iter().find(|l| l.name == *name);
        let shape = card.shape_systs.iter().find(|s| s.name == *name);
        let effect = param_line
            || ln.is_some_and(|l| l.effects.iter().any(|e| live(card, e.cell)))
            || shape.is_some_and(|s| s.scales.iter().any(|&(c, _)| live(card, c)))
            || card.gammas.iter().any(|g| g.name == *name && !g.alphas.is_empty());
        let Some(k) = m.names.iter().position(|n| n == name) else { continue };
        if !effect {
            continue;
        }
        let flat = ln.is_some_and(|l| l.flat) || shape.is_some_and(|s| s.kind == "shapeU");
        out.push(Nuisance { name: name.clone(), param: Param::Model(k), constrained: param_line || !flat, frozen: false });
    }
    for j in 0..m.bins.len() {
        if m.bb[j] {
            let (bin, ch) = (&m.bins[j], &m.channel_of[j]);
            let i = if bin == ch { 0 } else { bin.rsplit("__b").next().and_then(|s| s.parse::<usize>().ok()).unwrap_or(1) - 1 };
            out.push(Nuisance { name: format!("prop_bin{ch}_bin{i}"), param: Param::Bin(j), constrained: true, frozen: false });
        }
        for st in m.cell_stats.iter().filter(|st| m.cell_bin[st.cell] == j) {
            out.push(Nuisance { name: m.names[st.param].clone(), param: Param::Model(st.param), constrained: true, frozen: false });
        }
    }
    out
}

/// The nuisance branches of a tree, as Combine lays them out: every global observable (`<name>_In`), then every
/// nuisance that is not frozen, from the parameter values `point` and the Barlow-Beeston-lite values `x`; `None`: a
/// fit that did not run, whose branches Combine leaves at -999.
fn nuisance_columns(nuisances: &[Nuisance], m: &Model, values: Option<(&[f64], &[f64])>) -> Vec<(String, Column)> {
    let mut b: Vec<(String, Column)> = Vec::new();
    for n in nuisances.iter().filter(|n| n.constrained) {
        let g = match (values, n.param) {
            (None, _) => -999.0,
            (_, Param::Model(k)) => m.gobs[k],
            (_, Param::Bin(j)) => m.bb_gobs[j],
        };
        b.push((format!("{}_In", n.name), Column::F64(vec![g])));
    }
    for n in nuisances.iter().filter(|n| !n.frozen) {
        let v = match (values, n.param) {
            (None, _) => -999.0,
            (Some((point, _)), Param::Model(k)) => point[k],
            (Some((_, x)), Param::Bin(j)) => x[j],
        };
        b.push((n.name.clone(), Column::F64(vec![v])));
    }
    b
}

/// The header of a fit tree: fit_status, `<poi>`, `<poi>Err`, `<poi>LoErr`, `<poi>HiErr`, numbadnll, nll_min and (s+b) nll_nll0.
fn fit_header(poi_name: &str, status: i32, poi: (f64, f64, f64, f64), numbadnll: i32, nll_min: f64, nll_ratio: Option<f64>) -> Vec<(String, Column)> {
    let mut b: Vec<(String, Column)> = vec![
        ("fit_status".into(), Column::I32(vec![status])),
        (poi_name.into(), Column::F64(vec![poi.0])),
        (format!("{poi_name}Err"), Column::F64(vec![poi.1])),
        (format!("{poi_name}LoErr"), Column::F64(vec![poi.2])),
        (format!("{poi_name}HiErr"), Column::F64(vec![poi.3])),
        ("numbadnll".into(), Column::I32(vec![numbadnll])),
        ("nll_min".into(), Column::F64(vec![nll_min])),
    ];
    if let Some(v) = nll_ratio {
        b.push(("nll_nll0".into(), Column::F64(vec![v])));
    }
    b
}

/// The error Minuit gives a parameter it keeps in `[lo, hi]`, which Combine writes as `rErr` (the `RooRealVar`'s error
/// after the fit). Minuit fits an angle, `value = lo + (hi - lo) (sin(angle) + 1) / 2`, and gives half the distance
/// between the values one standard deviation of the angle either side, the upper side counting as the whole range
/// above one radian (`MnUserTransformation::Int2extError`). Off the limits the angle's standard deviation is the
/// parameter's, `sigma`, over the slope of the transformation. On a limit that slope is 0, and the angle's variance
/// comes from the slope of the NLL in the parameter, `slope`: 2 / (|slope| (hi - lo)). A standard deviation is that
/// of a rise of 0.5; Minuit's error is the one of its error level, `level` (`minuit_level`), the square root of
/// twice the level times as large, in the angle.
fn minuit_error(value: f64, (lo, hi): (f64, f64), sigma: f64, slope: Option<f64>, level: f64) -> f64 {
    let range = hi - lo;
    let scale = (2.0 * level).sqrt();
    if !range.is_finite() {
        return sigma * scale;
    }
    let angle = (2.0 * (value - lo) / range - 1.0).clamp(-1.0, 1.0).asin();
    let at = |a: f64| lo + 0.5 * range * (a.sin() + 1.0);
    let step = scale
        * match slope {
            Some(g) => (2.0 / (g.abs() * range)).sqrt(),
            None => sigma / (0.5 * range * angle.cos()),
        };
    if !step.is_finite() {
        return range;
    }
    let up = if step > 1.0 { range } else { (at(angle + step) - value).abs() };
    0.5 * (up + (at(angle - step) - value).abs())
}

/// A fit tree's columns: its header, then the nuisances'. A nuisance of the name of a header column is left to the
/// header: with a `param` line on r Combine writes a second branch `r` of the same value, which a tree cannot be
/// asked for by name; `r_In` is written.
fn with_header(mut header: Vec<(String, Column)>, nuisances: Vec<(String, Column)>) -> Vec<(String, Column)> {
    for column in nuisances {
        if !header.iter().any(|(name, _)| *name == column.0) {
            header.push(column);
        }
    }
    header
}

/// One fit tree: the fit's status and every nuisance with its global observable.
fn fit_tree(name: &str, model: &Model, nuisances: &[Nuisance], r: &FitResult, nll0: f64, poi: (f64, f64, f64, f64), nll_ratio: Option<f64>) -> Tree {
    let header = fit_header(&model.poi, if r.converged { 0 } else { -1 }, poi, 0, r.nll - nll0, nll_ratio);
    // the Barlow-Beeston parameters, at their best values for this fit
    let (_, x) = model.expected(&r.point);
    Tree::new(name, with_header(header, nuisance_columns(nuisances, model, Some((&r.point, &x)))))
}

/// The tree of a fit that gave no result, filled as Combine fills it: status and numbadnll -1, r at its value for
/// that fit, its errors 0, every nuisance and global observable -999. `nll_min` is -1 for a fit skipped
/// (`--skipBOnlyFit`, `--skipSBFit`), and where the NLL ended for a fit in which nothing floats.
fn unfitted_tree(name: &str, model: &Model, nuisances: &[Nuisance], r: f64, nll_min: f64, nll_ratio: Option<f64>) -> Tree {
    let header = fit_header(&model.poi, -1, (r, 0.0, 0.0, 0.0), -1, nll_min, nll_ratio);
    Tree::new(name, with_header(header, nuisance_columns(nuisances, model, None)))
}

/// A channel of the shapes directories, as Combine lays it out.
struct ShapeChannel {
    name: String,
    /// The model's bins of this channel, in order.
    bins: Vec<usize>,
    /// Its processes of non-zero rate, in the order of their normalisations' names (`n_exp_bin<ch>_proc_<p>`, or
    /// `n_exp_final_bin<ch>_proc_<p>` when a shape systematic changes the process's normalisation), each with whether
    /// it is a signal.
    processes: Vec<(String, bool)>,
    /// Bins written: a channel of histograms has as many as the widest (Combine pads the others with empty bins), a
    /// counting channel one.
    width: usize,
    /// The observable: `CMS_th1x`, or `CMS_fakeObs` for a counting channel.
    observable: &'static str,
    /// Whether the bins it is padded with hold 1e-9 of each process's rate: a channel of histograms without
    /// autoMCStats, whose processes are `FastVerticalInterpHistPdf2`s; their `setActiveBins` raises the bins beyond the
    /// channel's own to 1e-9 of the normalised template (`CropUnderflows(1e-9, false)`). With autoMCStats
    /// (`CMSHistFunc`) they are 0.
    floor: bool,
    /// The smallest name of its processes' normalisations: Combine makes the directories in that order.
    first: String,
}

/// The channels of the shapes directories: what Combine's `getShapesAndNorms` finds in the workspace text2workspace
/// makes of the card as written (`card`), on the model `m`. A process whose rate is 0 is not in it (`ShapeTools.py`
/// leaves it out of the channel's pdf), nor a channel's `total_signal` when no signal is left.
fn shape_channels(card: &Datacard, m: &Model) -> Vec<ShapeChannel> {
    let mut channels = Vec::new();
    // A card without a shapes line is a counting experiment, whose channel pdfs depend on no observable: Combine
    // leaves the directories empty (a card with `shapes * * FAKE` has one-bin channels, written below).
    if card.shapes.is_empty() {
        return channels;
    }
    for ch in &card.bins {
        let bins: Vec<usize> = (0..m.bins.len()).filter(|&j| m.channel_of[j] == *ch).collect();
        let mut named: Vec<(String, String, bool)> = Vec::new();
        let mut histograms = false;
        for (c, (b, p)) in card.cells.iter().enumerate() {
            if b != ch || !live(card, c) {
                continue;
            }
            histograms |= crate::shapes::rule(card, p, ch).is_some_and(|l| l.file != "FAKE");
            // the model's cells of this process in this channel
            let cells: Vec<usize> = (0..m.cells.len()).filter(|&i| m.cells[i].1 == *p && m.channel_of[m.cell_bin[i]] == *ch).collect();
            // a shape systematic that changes the normalisation adds a factor, and the coefficient becomes n_exp_final_
            let extra_norm = m.templates.iter().any(|t| {
                t.cells.iter().any(|c| cells.contains(c))
                    && t.morphs.iter().any(|mo| {
                        m.lnn_names.iter().position(|n| *n == mo.name).is_some_and(|k| m.lnn[k].cells.iter().any(|&c| cells.contains(&(c as usize))))
                    })
            });
            let coefficient = format!("n_exp_{}bin{ch}_proc_{p}", if extra_norm { "final_" } else { "" });
            named.push((coefficient, p.clone(), card.signals.contains(p)));
        }
        if named.is_empty() {
            continue;
        }
        named.sort();
        channels.push(ShapeChannel {
            name: ch.clone(),
            first: named[0].0.clone(),
            processes: named.into_iter().map(|(_, p, s)| (p, s)).collect(),
            width: bins.len(),
            bins,
            observable: if histograms { "CMS_th1x" } else { "CMS_fakeObs" },
            floor: histograms && !card.auto_mc_stats.iter().any(|a| crate::datacard::matches(&a.channel, ch)),
        });
    }
    let widest = channels.iter().filter(|c| c.observable == "CMS_th1x").map(|c| c.width).max().unwrap_or(1);
    for c in &mut channels {
        if c.observable == "CMS_th1x" {
            c.width = widest;
        }
    }
    channels.sort_by(|a, b| a.first.cmp(&b.first));
    channels
}

/// Combine's data graph of a channel (`utils::makeDataGraph`): the observed counts (held in a TH1F, so rounded to
/// float) at the bin centres, x errors of half a bin, and ROOT's Poisson errors of the rounded counts.
fn data_graph(title: &str, counts: &[f64]) -> Graph {
    let y: Vec<f64> = counts.iter().map(|&v| v as f32 as f64).collect();
    let (lo, hi): (Vec<f64>, Vec<f64>) = crate::root_math::poisson_errors(&y).into_iter().unzip();
    let x: Vec<f64> = (0..y.len()).map(|k| k as f64 + 0.5).collect();
    let half = vec![0.5; y.len()];
    Graph::with_asymmetric_errors("data", title, x, y, half.clone(), half, lo, hi)
}

/// `shapes_*`: one directory per channel, each with the data graph, its processes and totals as histograms, and the
/// covariance of the total's bins, as Combine writes them (the errors and the covariance 0 without uncertainties, as
/// Combine's).
fn shapes_dir(model: &Model, channels: &[ShapeChannel], y: &crate::diagnostics::Yields, errors: bool) -> Result<Directory, WriteError> {
    let mut top = Directory::new();
    for ch in channels {
        let (name, w) = (&ch.name, ch.width);
        let padded = |v: Vec<f64>, fill: f64| -> Vec<f64> { (0..w).map(|k| v.get(k).copied().unwrap_or(fill)).collect() };
        let per = &y.bins;
        let value = |p: &str, j: usize| per[j].processes.iter().find(|x| x.0 == p).map(|x| x.1);
        // what a padded bin holds: 1e-9 of the process's rate in the channel (the errors there, about 1e-9 of the
        // rate's, are not written), and the sums of those in the totals'
        let fill = |p: &str| if ch.floor { 1e-9 * ch.bins.iter().map(|&j| value(p, j).map_or(0.0, |v| v[0])).sum::<f64>() } else { 0.0 };
        let fills = |signal: Option<bool>| ch.processes.iter().filter(|q| signal.is_none_or(|s| q.1 == s)).map(|q| fill(&q.0)).sum::<f64>();
        let hist = |h: &str, title: String, fill: f64, pick: &dyn Fn(usize) -> Option<[f64; 2]>| {
            let v: Vec<[f64; 2]> = ch.bins.iter().map(|&j| pick(j).unwrap_or([0.0, 0.0])).collect();
            let values = padded(v.iter().map(|a| a[0]).collect(), fill);
            let errs = padded(v.iter().map(|a| if errors { a[1] } else { 0.0 }).collect(), 0.0);
            th1f(h, &title, ch.observable, &values, &errs)
        };
        let dir = top.add_directory(name, Directory::new())?;
        let counts = padded(ch.bins.iter().map(|&j| model.n_obs[j]).collect(), 0.0);
        // titled after the channel's first process, as Combine's is
        dir.add_graph(data_graph(&format!("{} in {name}", ch.processes[0].0), &counts))?;
        for (p, _) in &ch.processes {
            dir.add_histogram(hist(p, format!("{p} in {name}"), fill(p), &|j| value(p, j)))?;
        }
        // a total is the sum of its processes' histograms (`TH1::Add`), so it has the entries of them all
        let total = |h: &str, title: String, signal: Option<bool>, pick: &dyn Fn(usize) -> Option<[f64; 2]>| {
            let mut sum = hist(h, title, fills(signal), pick);
            sum.entries = Some((w * ch.processes.iter().filter(|q| signal.is_none_or(|s| q.1 == s)).count()) as f64);
            sum
        };
        dir.add_histogram(total("total", format!("Total signal+background in {name}"), None, &|j| Some(per[j].total)))?;
        if ch.processes.iter().any(|p| p.1) {
            dir.add_histogram(total("total_signal", format!("Total signal in {name}"), Some(true), &|j| Some(per[j].total_signal)))?;
        }
        if ch.processes.iter().any(|p| !p.1) {
            dir.add_histogram(total("total_background", format!("Total background in {name}"), Some(false), &|j| Some(per[j].total_background)))?;
        }
        // cell (a, b): the covariance of bins a and b, x fastest as the writer takes the cells (the matrix is symmetric)
        let mut cov = vec![0.0; w * w];
        if errors {
            for (a, &j) in ch.bins.iter().enumerate() {
                for (b, v) in y.total_covariance[j].iter().enumerate() {
                    cov[b * w + a] = *v;
                }
            }
        }
        let axis = Axis::Fixed { bins: w, min: 0.0, max: w as f64 };
        let mut h = Histogram::new_2d(HistogramClass::TH2F, "total_covar", "Covariance signal+background", axis.clone(), axis).with_values(&cov);
        h.x_title = "Bin number".into();
        h.y_title = "Bin number".into();
        h.z_title = "covar (Events / ( 1 ))".into();
        h.entries = Some(if errors { (w * w) as f64 } else { 0.0 });
        h.stats = Some(vec![0.0; 7]);
        dir.add_histogram(h)?;
    }
    Ok(top)
}

/// Look for a deeper minimum far along each nuisance: with autoMCStats a bin's MC error grows with its process's rate, so
/// inflating a process can let the MC-stat parameters absorb the data, a second well no local fit reaches from the
/// start (or falls into, depending on its path). Returns the deepest point found below `best`, as (nuisance, value,
/// NLL gain, point). Only with autoMCStats, where it arises.
pub fn runaway_scan(model: &Model, fixed: &[(String, f64)], best: &FitResult) -> Option<(String, f64, f64, Vec<f64>)> {
    if !model.bb.iter().any(|&b| b) {
        return None;
    }
    let grid: Vec<f64> = [4.0, 6.0, 8.0, 10.0, 12.0, 14.0, 16.0, 18.0, 20.0].iter().flat_map(|v: &f64| [*v, -*v]).collect();
    let jobs: Vec<(usize, f64)> = (0..model.n_lnn).flat_map(|k| grid.iter().map(move |&v| (k, v))).collect();
    let found: Vec<(usize, f64, f64, Vec<f64>)> = jobs
        .par_iter()
        .filter_map(|&(k, v)| {
            let mut all = fixed.to_vec();
            all.push((model.names[k].clone(), v));
            let f = fit(model, &all, Some(&best.point), &crate::quiet).ok()?;
            (f.nll.is_finite() && f.nll < best.nll - 1e-3).then_some((k, v, best.nll - f.nll, f.point))
        })
        .collect();
    found.into_iter().max_by(|a, b| a.2.total_cmp(&b.2)).map(|f| (model.names[f.0].clone(), f.1, f.2, f.3))
}

/// Ensure every active POI starts inside its effective range (`prepared` has already set `bounds`).
fn with_r_range(model: &mut Model, _o: &Options) {
    let pois = model.pois.clone();
    for poi_idx in pois {
        let (lo, hi) = model.bounds[poi_idx];
        model.initial[poi_idx] = model.initial[poi_idx].clamp(lo, hi);
    }
}

/// Build `tree_nuisances` from either a `Datacard` (exact Combine order) or directly from a `Model`
/// (for imported `pyhf` / binned HS3 JSON workspaces that have no text datacard).
fn tree_nuisances_opt(card: Option<&Datacard>, m: &Model) -> Vec<Nuisance> {
    if let Some(c) = card {
        return tree_nuisances(c, m);
    }
    let mut out = Vec::new();
    for k in 0..m.names.len() {
        if m.pois.contains(&k) {
            continue;
        }
        let constrained = m.is_constrained(k);
        out.push(Nuisance {
            name: m.names[k].clone(),
            param: Param::Model(k),
            constrained,
            frozen: false,
        });
    }
    for j in 0..m.bins.len() {
        if m.bb[j] {
            let (bin, ch) = (&m.bins[j], &m.channel_of[j]);
            let i = if bin == ch {
                0
            } else {
                bin.rsplit("__b")
                    .next()
                    .and_then(|s| s.parse::<usize>().ok())
                    .unwrap_or(1)
                    - 1
            };
            out.push(Nuisance {
                name: format!("prop_bin{ch}_bin{i}"),
                param: Param::Bin(j),
                constrained: true,
                frozen: false,
            });
        }
    }
    out
}

fn fit_diagnostics(model: &Model, raw_card: Option<&Datacard>, o: &Options, card_path: &str) -> Result<(), String> {
    let mut m = model.clone();
    with_r_range(&mut m, o);
    let toys = if (o.save_shapes && o.with_uncertainties) || o.save_predictions_per_toy { o.shape_toys } else { 0 };
    // the second well autoMCStats can open: always looked for and reported; --deepest fits from it
    let b_only = [(m.poi.clone(), 0.0)];
    let local = fit(&m, &b_only, None, &crate::quiet)?;
    let mut deep_start = None;
    let scan = if o.no_scan { None } else { runaway_scan(&m, &b_only, &local) };
    if let Some((name, value, gain, point)) = scan {
        println!("WARNING: a deeper background-only minimum exists: NLL lower by {} with {name} near {}.", g(gain, 5), g(value, 3));
        println!("         With autoMCStats a process's MC error grows with its rate, so an inflated process can absorb the data.");
        println!("         This fit stays in the minimum it reaches from the start; Combine's fit may reach either. See --deepest.");
        if o.deepest {
            deep_start = Some(point);
        }
    }
    let nominal_model = m.clone();
    if let Some(p) = deep_start {
        m.initial = p;
    }
    // (Minuit's covariance, from which Combine draws the uncertainties of the yields, is the fit's times twice
    // Minuit's error level; the covariance of the robust Hesse is its own)
    let drawn = if o.robust_hesse { 1.0 } else { 2.0 * minuit_level(o) };
    let fd_opts = FitDiagnosticsOptions {
        toys,
        seed: o.seed as u64,
        skip_sb: o.skip_sb,
        robust_hesse: o.robust_hesse,
        cov_scale: drawn,
        do95: o.do95,
        save_normalizations: o.save_normalizations,
        save_predictions_per_toy: o.save_predictions_per_toy,
        init_from_bonly: o.init_from_bonly,
    };
    let mut diag = diagnostics::fit_diagnostics_options(&m, &fd_opts, &combine_warn_log)?;
    if o.deepest {
        // pre-fit means the card's nominal point, wherever the fit started
        let mut pre_opts = fd_opts.clone();
        pre_opts.skip_sb = true;
        pre_opts.robust_hesse = false;
        pre_opts.do95 = false;
        let pre = diagnostics::fit_diagnostics_options(&nominal_model, &pre_opts, &crate::quiet)?;
        diag.prefit = pre.prefit;
        if o.save_normalizations {
            diag.norm_prefit = pre.norm_prefit;
        }
    }
    let m = nominal_model;
    let mut nuisances = tree_nuisances_opt(raw_card, &m);
    // Combine makes its pre-fit shapes when the card has a constrained nuisance, held or not
    let has_prefit = nuisances.iter().any(|n| n.constrained);
    for n in &mut nuisances {
        n.frozen = match n.param {
            Param::Model(k) => m.constant.contains(&k),
            Param::Bin(j) => m.bb_frozen[j].is_some(),
        };
    }
    // nll_min is measured from where the run starts: the values of --setParameters, r = 0
    // (or 0.0 when `--X-rtd REMOVE_CONSTANT_ZERO_POINT=1` is set).
    let nll0 = if o.rtd.remove_constant_zero_point {
        0.0
    } else {
        m.nll_prefit(&m.with_value(&m.initial, &m.poi, 0.0))
    };
    let fb = &diag.fit_b.result;
    // A background-only fit in which nothing floats (no nuisance, or every one frozen; the bins' MC-statistics
    // parameters are not the minimiser's, unless Combine is told to minimise them itself) is no fit to Combine's
    // minimiser: its tree is that of a failed fit, with the NLL where it is, and the file has no shapes_fit_b
    let b_unfitted = !o.skip_b && only_r_floats(&m, o, &fb.names)?;
    if !o.skip_b && !b_unfitted {
        check_fit_quality("FitDiagnostics (fit_b)", fb, Some(&m), false)?;
    }
    if let Some(fs) = &diag.fit_s {
        check_fit_quality("FitDiagnostics (fit_s)", &fs.result, Some(&m), false)?;
    }
    let mut trees = vec![if o.skip_b {
        unfitted_tree("tree_fit_b", &m, &nuisances, 0.0, -1.0, None)
    } else if b_unfitted {
        unfitted_tree("tree_fit_b", &m, &nuisances, 0.0, fb.nll - nll0, None)
    } else {
        fit_tree("tree_fit_b", &m, &nuisances, fb, nll0, (0.0, 0.0, 0.0, 0.0), None)
    }];
    println!("\n --- FitDiagnostics ---");
    if diag.masked_bins.iter().any(|&masked| masked) {
        let masked_list: Vec<String> = diag
            .bins
            .iter()
            .enumerate()
            .filter(|(i, _)| diag.masked_bins.get(*i).copied().unwrap_or(false))
            .map(|(_, name)| format!("[MASKED] {name}"))
            .collect();
        println!(
            "Masked bins (excluded from fit and chi2): {}",
            masked_list.join(", ")
        );
    }
    let toy = active_i_toy(o);
    let mut rows = Vec::new();
    let poi_idx = m.primary_poi();
    if let Some(fs) = &diag.fit_s {
        let r_hat = fs.result.point[poi_idx];
        // rErr: the error Minuit gives r in its range, from r's variance with what the fit holds at a bound held
        // there, or on a bound itself from the slope of the NLL
        let sigma = crate::diagnostics::full_covariance(&m, &fs.result)[(poi_idx, poi_idx)].sqrt();
        let slope = if fs.result.at_bound.contains(&m.poi) { Some(m.nll_and_grad(&fs.result.point).1[poi_idx]) } else { None };
        // (--robustHesse gives r the error of its own covariance, on a bound too, without Minuit's transformation)
        let r_err = match fs.result.names.iter().position(|n| *n == m.poi) {
            None => 0.0,
            Some(at) if o.robust_hesse => fs.result.errors[at],
            Some(_) => minuit_error(r_hat, m.bounds[poi_idx], sigma, slope, minuit_level(o)),
        };
        // Combine's robust Hesse puts a fit result of its own in the place of the fit's, and that one has no
        // interval of r: FitDiagnostics then reports the distances to the ends of r's range. So it does where the
        // robust fit finds no end (`ROBUST_FIT_UNFOUND`)
        let unfound = o.robust_fit && only_r_floats(&m, o, &fs.result.names)?;
        let (lo, hi) = if o.robust_hesse {
            eprintln!("combine: --robustHesse: r's interval is the distance to each end of its range, as Combine's is then (its robust Hesse result has no interval); run without --robustHesse for the 68% interval");
            (r_hat - m.bounds[poi_idx].0, m.bounds[poi_idx].1 - r_hat)
        } else if unfound {
            eprintln!("{ROBUST_FIT_UNFOUND}");
            (r_hat - m.bounds[poi_idx].0, m.bounds[poi_idx].1 - r_hat)
        } else {
            r_interval(&m, r_hat, interval_rise(o))?
        };
        println!("Best fit {}: {}  {}/+{}  (68% CL)", m.poi, g(r_hat, 6), g(-lo, 6), g(hi, 6));
        let bounds_95 = if o.do95 {
            let (lo95, hi95) = if o.robust_hesse || unfound {
                (r_hat - m.bounds[poi_idx].0, m.bounds[poi_idx].1 - r_hat)
            } else if let (Some(a), Some(b)) = (diag.r_err_95_lo, diag.r_err_95_hi) {
                (a, b)
            } else {
                r_interval(&m, r_hat, diagnostics::delta_nll_95())?
            };
            println!("Best fit {}: {}  {}/+{}  (95% CL)", m.poi, g(r_hat, 6), g(-lo95, 6), g(hi95, 6));
            Some((lo95, hi95))
        } else {
            None
        };
        // with the background-only fit skipped, Combine subtracts its unset NLL, -1
        let ratio = if o.skip_b { fs.result.nll - nll0 + 1.0 } else { fs.result.nll - fb.nll };
        trees.push(fit_tree("tree_fit_sb", &m, &nuisances, &fs.result, nll0, (r_hat, r_err, lo, hi), Some(ratio)));
        rows.push((r_hat, 0.0, toy, 0.5f32));
        rows.push((r_hat - lo, 0.0, toy, 0.16));
        rows.push((r_hat + hi, 0.0, toy, 0.84));
        if let Some((lo95, hi95)) = bounds_95 {
            rows.push((r_hat - lo95, 0.0, toy, 0.025));
            rows.push((r_hat + hi95, 0.0, toy, 0.975));
        }
        rows.push((r_hat, if o.robust_hesse || unfound { r_err } else { hi.max(lo).max(r_err) }, toy, -1.0));
    } else {
        println!("Done with the background-only fit ({} = 0)", m.poi);
        trees.push(unfitted_tree("tree_fit_sb", &m, &nuisances, 1.0, -1.0, Some(-1.0)));
    }
    if o.save_normalizations {
        let norms_path = PathBuf::from(format!("fitDiagnostics{}.norms.json", o.name));
        let to_obj = |entries: &[diagnostics::NormEntry]| {
            let mut map = serde_json::Map::new();
            for e in entries {
                map.insert(format!("{}/{}", e.channel, e.process), e.to_json());
            }
            serde_json::Value::Object(map)
        };
        let mut root_obj = serde_json::Map::new();
        if let Some(np) = &diag.norm_prefit {
            root_obj.insert("norm_prefit".into(), to_obj(np));
        }
        if let Some(nb) = &diag.norm_fit_b {
            root_obj.insert("norm_fit_b".into(), to_obj(nb));
        }
        if let Some(ns) = &diag.norm_fit_s {
            root_obj.insert("norm_fit_s".into(), to_obj(ns));
        }
        let text = serde_json::to_string_pretty(&serde_json::Value::Object(root_obj))
            .map_err(|e| format!("{}: {e}", norms_path.display()))?;
        std::fs::write(&norms_path, text + "\n").map_err(|e| format!("{}: {e}", norms_path.display()))?;
        eprintln!(
            "combine: --saveNormalizations: the norm_prefit, norm_fit_b and norm_fit_s sets are RooFit objects and are not written (--saveShapes writes each process's histogram, whose integral is its normalisation); wrote JSON summary to {}",
            norms_path.display()
        );
    }
    if o.save_predictions_per_toy {
        if let Some(preds) = &diag.predictions_per_toy {
            let preds_path = PathBuf::from(format!("fitDiagnostics{}.predictions_per_toy.json", o.name));
            let text = serde_json::to_string_pretty(&preds.to_json())
                .map_err(|e| format!("{}: {e}", preds_path.display()))?;
            std::fs::write(&preds_path, text + "\n").map_err(|e| format!("{}: {e}", preds_path.display()))?;
            println!("Saved per-toy predictions ({} toys) to {}", preds.fit_b.len(), preds_path.display());
        }
    }
    // the pre-fit tree: every nuisance at its starting value. Without a nuisance Combine's has no branch, which
    // cannot be written: the file is then without the tree
    let zeros = vec![0.0; m.bins.len()];
    let prefit = nuisance_columns(&nuisances, &m, Some((&m.initial, &zeros)));
    if prefit.is_empty() {
        eprintln!("{}: no nuisance parameter: Combine's tree_prefit has no branch then, and is not written", o.card);
    } else {
        trees.push(Tree::new("tree_prefit", prefit));
    }
    let mut dirs = Vec::new();
    if o.save_shapes {
        let channels = raw_card.map(|c| shape_channels(c, &m)).unwrap_or_default();
        if raw_card.is_none_or(|c| c.shapes.is_empty()) {
            eprintln!("{}: a counting card (no shapes line): the shapes directories are empty, as Combine's. With a line `shapes * * FAKE` each channel is a shape of one bin.", o.card);
        }
        if has_prefit {
            dirs.push(("shapes_prefit", shapes_dir(&m, &channels, &diag.prefit, o.with_uncertainties)));
        }
        if !o.skip_b && !b_unfitted {
            dirs.push(("shapes_fit_b", shapes_dir(&m, &channels, &diag.fit_b.yields, o.with_uncertainties)));
        }
        if let Some(fs) = &diag.fit_s {
            dirs.push(("shapes_fit_s", shapes_dir(&m, &channels, &fs.yields, o.with_uncertainties)));
        }
    }
    // Combine's order: the directories, then the trees, the s+b fit's first
    trees.swap(0, 1);
    write(&PathBuf::from(format!("fitDiagnostics{}.root", o.name)), dirs, trees)?;
    let best_fit_ref = diag.fit_s.as_ref().map(|f| &f.result).unwrap_or(fb);
    let mut lim_tree = limit_tree(&rows, mh(o), o.seed);
    if o.save_nll {
        let n_rows = rows.len();
        lim_tree.columns.push(("nll".into(), Column::F32(vec![(best_fit_ref.nll - nll0) as f32; n_rows])));
        lim_tree.columns.push(("nll0".into(), Column::F32(vec![nll0 as f32; n_rows])));
    }
    lim_tree = finalize_limit_tree(lim_tree, &m, o, Some(best_fit_ref))?;
    let root_path = file_name(o, "FitDiagnostics");
    write_result(&root_path, lim_tree)?;
    if o.save_workspace {
        save_workspace_snapshot(&root_path, card_path, &m, Some(best_fit_ref), &o.method, mh(o))?;
    }
    Ok(())
}

fn mdf_tree(
    rows: &[(f32, f32, f32)],
    poi_name: &str,
    o: &Options,
    toy: i32,
    save_nll: Option<(f32, f32)>,
) -> Tree {
    let base: Vec<(f64, f64, i32, f32)> = rows.iter().map(|r| (0.0, 0.0, toy, r.2)).collect();
    let mut t = limit_tree(&base, mh(o), o.seed);
    t.columns.push((poi_name.into(), Column::F32(rows.iter().map(|r| r.0).collect())));
    t.columns.push(("deltaNLL".into(), Column::F32(rows.iter().map(|r| r.1).collect())));
    if let Some((nll, nll0)) = save_nll {
        t.columns.push(("nll".into(), Column::F32(vec![nll; rows.len()])));
        t.columns.push(("nll0".into(), Column::F32(vec![nll0; rows.len()])));
    }
    t
}

/// Build a `MultiDimFit` `limit` tree from a general (1D or multi-POI) [`MultiDimResult`], emitting one
/// `TLeafF` branch per active POI plus `deltaNLL` and optional `nll`/`nll0`.
fn mdf_tree_multi(res: &MultiDimResult, o: &Options, toy: i32) -> Tree {
    let base: Vec<(f64, f64, i32, f32)> = res
        .points
        .iter()
        .map(|pt| (0.0, 0.0, toy, pt.quantile_expected as f32))
        .collect();
    let mut t = limit_tree(&base, mh(o), o.seed);
    for (k, name) in res.poi_names.iter().enumerate() {
        t.columns.push((
            name.clone(),
            Column::F32(res.points.iter().map(|pt| pt.poi_values[k] as f32).collect()),
        ));
    }
    t.columns.push((
        "deltaNLL".into(),
        Column::F32(res.points.iter().map(|pt| pt.delta_nll as f32).collect()),
    ));
    if o.save_nll {
        let nll0 = if o.rtd.remove_constant_zero_point { 0.0 } else { res.nll0 };
        t.columns.push((
            "nll".into(),
            Column::F32(res.points.iter().map(|pt| (pt.nll - nll0) as f32).collect()),
        ));
        t.columns.push(("nll0".into(), Column::F32(vec![nll0 as f32; res.points.len()])));
    }
    t
}

fn multidimfit(model: &Model, o: &Options, card_path: &str) -> Result<(), String> {
    if o.float_other_pois && o.quirks.is_strict() {
        o.quirks.emit("Q012");
    }
    r_stranded(model, o)?;
    let mut m = model.clone();
    with_r_range(&mut m, o);
    let tracked_params = resolve_tracked(&m, &o.track_parameters, "--trackParameters")?;
    let tracked_errors = resolve_tracked(&m, &o.track_errors, "--trackErrors")?;
    let need_track = !tracked_params.is_empty() || !tracked_errors.is_empty();
    let toy = if let Some(k) = o.pick_toy {
        k as i32
    } else if o.toys == -1 && o.toys_file.is_none() {
        -1
    } else if o.toys_file.is_some() {
        1
    } else {
        0
    };
    let algo_str = if o.algo.is_empty() {
        if o.from_file.is_some() {
            "fromfile"
        } else {
            "none"
        }
    } else {
        o.algo.as_str()
    };

    // Preserve exact Combine 1D `none`/`singles`/`grid` edge-case behavior (`--points 0`, `ROBUST_FIT_UNFOUND`,
    // `MINIMIZER_no_analytic` level split, `squareDistPoiStep` around `best`) on single-POI cards without Wave 2 flags.
    let use_legacy_1d = m.pois.len() == 1
        && o.mdf_parameters.is_empty()
        && !o.fast_scan
        && !o.float_other_pois
        && !o.skip_initial_fit
        && !o.do95
        && o.auto_bounds_pois.is_empty()
        && o.auto_max_pois.is_empty()
        && o.grid_points.is_empty()
        && matches!(algo_str, "none" | "singles" | "grid");

    if use_legacy_1d {
        let nll0 = o.rtd.nll_zero_point(&m);
        println!("Doing initial fit: ");
        let mut p = stats::Profile::new(&m);
        if !p.best.converged || !p.best.warnings.is_empty() {
            let _ = check_profile_best_fit("MultiDimFit", &m, None)?;
        }
        check_fit_quality("MultiDimFit", &p.best, Some(&m), false)?;
        let best = p.best_r;
        let nll_best = p.min_nll - nll0;
        let mut rows = vec![(best as f32, 0.0f32, -1.0f32)];
        let mut param_rows: Vec<Vec<f32>> = Vec::new();
        let mut error_rows: Vec<Vec<f32>> = Vec::new();
        if need_track {
            param_rows.push(eval_tracked(&m, &p.best, &tracked_params).into_iter().map(|(v, _)| v).collect());
            error_rows.push(eval_tracked(&m, &p.best, &tracked_errors).into_iter().map(|(_, e)| e).collect());
        }
        let poi_name = m.poi.clone();
        match algo_str {
            "none" => {
                println!("\n --- MultiDimFit ---\nbest fit parameter values: ");
                println!("   {poi_name} :  {best:+8.3}");
            }
            "singles" => {
                let (lo, hi) = if o.robust_fit && only_r_floats(&m, o, &p.best.names)? {
                    eprintln!("{ROBUST_FIT_UNFOUND}");
                    let (bottom, top) = m.bounds[m.primary_poi()];
                    (best - bottom, top - best)
                } else {
                    r_interval_singles(&m, best, interval_rise(o), &o.quirks)?
                };
                println!("\n --- MultiDimFit ---\nbest fit parameter values and profile-likelihood uncertainties: ");
                println!("   {poi_name} :  {:+8.3}   {:+6.3}/{:+6.3} (68%)", best, -lo, hi);
                rows.push(((best - lo) as f32, 0.0, -0.32));
                rows.push(((best + hi) as f32, 0.0, 0.32));
                if need_track {
                    for &x in &[best - lo, best + hi] {
                        let res = fit(&m, &[(poi_name.clone(), x)], Some(&p.best.point), &crate::quiet)?;
                        param_rows.push(eval_tracked(&m, &res, &tracked_params).into_iter().map(|(v, _)| v).collect());
                        error_rows.push(eval_tracked(&m, &res, &tracked_errors).into_iter().map(|(_, e)| e).collect());
                    }
                }
            }
            "grid" => {
                // the points are in the POI's range, and so is the best fit they are measured from
                let (a, b) = m.bounds[m.primary_poi()];
                if !a.is_finite() || !b.is_finite() {
                    return Err(format!(
                        "MultiDimFit --algo grid requires finite bounds on POI '{poi_name}' (use --setParameterRanges {poi_name}=lo,hi)"
                    ));
                }
                let start = o.first_point.unwrap_or(0);
                let end = o.last_point.map_or(o.points.saturating_sub(1), |last| last.min(o.points.saturating_sub(1)));
                if o.points > 0 && start <= end {
                    let c = best.clamp(a, b);
                    let s_lo = (c - a).sqrt();
                    let s_hi = (b - c).sqrt();
                    let s_total = s_lo + s_hi;
                    let mut prev_pt = p.best.point.clone();
                    for i in start..=end {
                        let u = if o.align_edges {
                            if o.points <= 1 { 0.0 } else { i as f64 / (o.points - 1) as f64 }
                        } else {
                            (i as f64 + 0.5) / o.points as f64
                        };
                        let x = if o.square_dist_poi_step {
                            let s = -s_lo + u * s_total;
                            if s < 0.0 { c - s * s } else { c + s * s }
                        } else {
                            a + u * (b - a)
                        };
                        let d = if need_track {
                            let fixed = [(poi_name.clone(), x)];
                            let mut res = fit(&m, &fixed, Some(&prev_pt), &crate::quiet)?;
                            let alt = fit(&m, &fixed, Some(&p.best.point), &crate::quiet)?;
                            if alt.nll < res.nll {
                                res = alt;
                            }
                            let d = (res.nll - p.min_nll).max(0.0);
                            param_rows.push(eval_tracked(&m, &res, &tracked_params).into_iter().map(|(v, _)| v).collect());
                            error_rows.push(eval_tracked(&m, &res, &tracked_errors).into_iter().map(|(_, e)| e).collect());
                            prev_pt = res.point;
                            d
                        } else {
                            0.5 * p.q(x)
                        };
                        rows.push((x as f32, d as f32, (2.0 * norm_sf((2.0 * d).max(0.0).sqrt())) as f32));
                    }
                }
            }
            _ => unreachable!(),
        }
        if o.save_nll {
            println!("   nll0 = {}, nll = {}", g(nll0, 6), g(nll_best, 6));
        }
        let mut tree = mdf_tree(&rows, &poi_name, o, toy, o.save_nll.then_some((nll_best as f32, nll0 as f32)));
        append_extra_limit_branches(&mut tree, o, &m, &tracked_params, &tracked_errors, &param_rows, &error_rows);
        let root_path = file_name(o, "MultiDimFit");
        write_result(&root_path, tree)?;
        if o.save_workspace {
            save_workspace_snapshot(&root_path, card_path, &m, Some(&p.best), "MultiDimFit", mh(o))?;
        }
        return Ok(());
    }

    // Full Wave 2 MultiDimFit engine across all 10 algorithms & arbitrary multi-POI dimensions.
    let mut parameters = o.mdf_parameters.clone();
    let algo = match algo_str {
        "none" => MultiDimAlgo::None,
        "singles" => MultiDimAlgo::Singles,
        "grid" => MultiDimAlgo::Grid,
        "cross" => MultiDimAlgo::Cross,
        "contour2d" => MultiDimAlgo::Contour2D,
        "random" => MultiDimAlgo::Random,
        "fixed" => MultiDimAlgo::Fixed,
        "fromfile" => {
            let path = o.from_file.as_deref().ok_or_else(|| {
                "MultiDimFit --algo fromfile requires --fromfile <points.csv>".to_string()
            })?;
            let text = std::fs::read_to_string(path).map_err(|e| format!("--fromfile {path}: {e}"))?;
            let pts = multidim::parse_points_csv(&text)?;
            MultiDimAlgo::FromFile(pts)
        }
        "impact" => {
            if parameters.len() != 1 {
                return Err(format!(
                    "MultiDimFit --algo impact requires a single nuisance parameter via -P/--parameters <nuisance> (got {})",
                    parameters.len()
                ));
            }
            let nuis = parameters.remove(0);
            MultiDimAlgo::Impact(nuis)
        }
        "mus" => MultiDimAlgo::Mus,
        other => {
            return Err(format!(
                "MultiDimFit --algo {other}: not supported yet (none, singles, grid, cross, contour2d, random, fixed, fromfile, impact, mus)"
            ));
        }
    };

    let mut opts = MultiDimOptions {
        algo,
        parameters,
        float_other_pois: o.float_other_pois,
        cl: if o.cl_given { o.cl } else { multidim::CL_1SIGMA },
        combine_exact_68: o.no_analytic,
        robust_fit: o.robust_fit,
        do_95: o.do95,
        points: o.points,
        grid_points: o.grid_points.clone(),
        align_edges: o.align_edges,
        square_dist_poi_step: o.square_dist_poi_step,
        first_point: o.first_point,
        last_point: o.last_point,
        fast_scan: o.fast_scan,
        skip_initial_fit: o.skip_initial_fit,
        auto_bounds_pois: o.auto_bounds_pois.clone(),
        auto_max_pois: o.auto_max_pois.clone(),
        fixed_point: o.fixed_point_pois.clone(),
        seed: o.seed as u64,
        track_parameters: tracked_params.iter().map(|p| p.name(&m).to_string()).collect(),
        track_errors: tracked_errors.iter().map(|p| p.name(&m).to_string()).collect(),
        ..MultiDimOptions::default()
    };
    if o.cl_given && matches!(opts.algo, MultiDimAlgo::Contour2D) {
        opts.contour_cls = vec![o.cl];
    }

    // Quirk Q012 (`--quirks safe`): when `--floatOtherPOIs 1` is active with other floating POIs,
    // use statistically exact profile-likelihood degrees of freedom `K` instead of Combine's
    // `K + nOtherFloatingPOI` for `chi2_quantile` contour/cross levels and `chi2_pvalue` branches.
    let safe_exact_dof_ctx = if o.float_other_pois && o.quirks.is_safe() {
        let active_names: Vec<String> = if opts.parameters.is_empty() {
            m.pois.iter().map(|&idx| m.names[idx].clone()).collect()
        } else {
            opts.parameters.clone()
        };
        let k_dim = active_names.len();
        let n_other = m
            .pois
            .iter()
            .filter(|&&idx| {
                !m.constant.contains(&idx) && !active_names.iter().any(|n| n == &m.names[idx])
            })
            .count();
        if k_dim > 0 && n_other > 0 {
            let orig_cl = opts.cl;
            let orig_contour_cls = opts.contour_cls.clone();
            let map_cl = |cl: f64| -> f64 {
                multidim::chi2_quantile(cl, k_dim)
                    .map(|q_k| (1.0 - multidim::chi2_pvalue(q_k, k_dim + n_other)).clamp(1e-12, 1.0 - 1e-12))
                    .unwrap_or(cl)
            };
            if matches!(opts.algo, MultiDimAlgo::Cross) {
                opts.cl = map_cl(orig_cl);
            } else if matches!(opts.algo, MultiDimAlgo::Contour2D) {
                opts.contour_cls = orig_contour_cls.iter().map(|&c| map_cl(c)).collect();
            }
            Some((k_dim, orig_contour_cls))
        } else {
            None
        }
    } else {
        None
    };

    println!("Doing initial fit: ");
    let mut res = multidim::multi_dim_fit(&m, &opts, &combine_warn_log)?;
    if let Some((k_dim, orig_contour_cls)) = safe_exact_dof_ctx {
        res.n_other_floating_pois = 0;
        let is_chi2_p_algo = matches!(
            res.algo,
            MultiDimAlgo::Grid
                | MultiDimAlgo::Random
                | MultiDimAlgo::Fixed
                | MultiDimAlgo::FromFile(_)
                | MultiDimAlgo::Contour2D
                | MultiDimAlgo::Cross
        );
        if is_chi2_p_algo {
            for pt in res.points.iter_mut().skip(1) {
                if pt.converged && pt.delta_nll.is_finite() {
                    pt.quantile_expected = multidim::chi2_pvalue(2.0 * pt.delta_nll.max(0.0), k_dim);
                }
            }
        }
        for (contour, orig_cl) in res.contours.iter_mut().zip(orig_contour_cls.iter()) {
            contour.cl = *orig_cl;
            let pct = orig_cl * 100.0;
            contour.label = if (orig_cl - multidim::CL_1SIGMA).abs() < 5e-3 || (orig_cl - 0.68).abs() < 1e-4 {
                "68% CL".to_string()
            } else if (orig_cl - 0.95).abs() < 1e-4 {
                "95% CL".to_string()
            } else if (pct - pct.round()).abs() < 1e-2 {
                format!("{:.0}% CL", pct.round())
            } else {
                format!("{pct:.1}% CL")
            };
        }
    }
    for w in &res.warnings {
        eprintln!("combine: warning (MultiDimFit): {w}");
    }
    if !o.skip_initial_fit {
        check_fit_quality("MultiDimFit", &res.best_fit, Some(&m), false)?;
    }
    println!("\n --- MultiDimFit ---");
    match &res.algo {
        MultiDimAlgo::None => {
            println!("best fit parameter values: ");
            for (name, &val) in res.poi_names.iter().zip(&res.best_poi_values) {
                println!("   {name} :  {val:+8.3}");
            }
        }
        MultiDimAlgo::Singles | MultiDimAlgo::Mus => {
            println!("best fit parameter values and profile-likelihood uncertainties: ");
            for iv in &res.singles_intervals {
                println!(
                    "   {} :  {:+8.3}   {:+6.3}/{:+6.3} (68%)",
                    iv.name, iv.best, -iv.err_lo_68, iv.err_hi_68
                );
                if let Some((lo95, hi95)) = iv.interval_95 {
                    println!(
                        "   {} :  {:+8.3}   {:+6.3}/{:+6.3} (95%)",
                        iv.name,
                        iv.best,
                        -(iv.best - lo95).max(0.0),
                        (hi95 - iv.best).max(0.0)
                    );
                }
            }
        }
        _ => {
            print!("{}", res.table());
        }
    }
    if o.save_nll {
        let nll0 = if o.rtd.remove_constant_zero_point { 0.0 } else { res.nll0 };
        println!("   nll0 = {}, nll = {}", g(nll0, 6), g(res.best_nll - nll0, 6));
    }

    let mut tree = mdf_tree_multi(&res, o, toy);
    let param_rows: Vec<Vec<f32>> = if need_track {
        res.points
            .iter()
            .map(|pt| pt.tracked_params.iter().map(|(_, v)| *v as f32).collect())
            .collect()
    } else {
        Vec::new()
    };
    let error_rows: Vec<Vec<f32>> = if need_track {
        res.points
            .iter()
            .map(|pt| pt.tracked_errors.iter().map(|(_, e)| *e as f32).collect())
            .collect()
    } else {
        Vec::new()
    };
    append_extra_limit_branches(&mut tree, o, &m, &tracked_params, &tracked_errors, &param_rows, &error_rows);
    let root_path = file_name(o, "MultiDimFit");
    write_result(&root_path, tree)?;
    if o.save_workspace {
        save_workspace_snapshot(&root_path, card_path, &m, Some(&res.best_fit), "MultiDimFit", mh(o))?;
    }
    Ok(())
}

/// Evaluate the minimum constraint NLL of the saturated model (where bin expectations match `n_obs`
/// exactly so the data Poisson term is constant, while all constraint terms — Poisson `gmN`/MC-stat,
/// Gaussian/asymmetric `param`, Barlow-Beeston-lite, and `constr` formula constraints — remain active).
fn saturated_constraints_nll(m: &Model, fixed: &[(String, f64)], best_point: &[f64]) -> f64 {
    let nearest = |k: usize| {
        if let Some((_, v)) = fixed.iter().find(|(name, _)| *name == m.names[k]) {
            return *v;
        }
        if m.constant.contains(&k) {
            return m.initial[k];
        }
        m.gobs[k].clamp(m.bounds[k].0, m.bounds[k].1)
    };
    if m.formula_constraints.is_empty() {
        let mut constraints = 0.0;
        for &k in &m.poisson {
            if m.is_constraint_ignored(k) {
                continue;
            }
            let (g, v) = (m.gobs[k], nearest(k));
            constraints += if v > 0.0 { v - g * v.ln() } else { v };
        }
        for c in &m.constraints {
            if m.is_constraint_ignored(c.index) {
                continue;
            }
            let d = nearest(c.index) - m.gobs[c.index];
            let sigma = if d >= 0.0 { c.sigma_up } else { c.sigma_down };
            constraints += 0.5 * (d / sigma).powi(2);
        }
        for j in 0..m.bins.len() {
            if m.bb[j] {
                let x_sat = match m.bb_frozen[j] {
                    Some(v) => v,
                    None => {
                        let (lo, hi) = m.bb_effective_bounds(j);
                        m.bb_gobs[j].clamp(lo, hi)
                    }
                };
                constraints += 0.5 * (x_sat - m.bb_gobs[j]).powi(2);
            }
        }
        return constraints;
    }

    // With `constr` formula constraints (`REV-STAT-06.2a`), mask all data channels so `m_sat.nll`
    // equals the exact sum of all active constraint terms (`poisson`, `constraints`, `bb`, and
    // `formula_constraints`), freeze parameters outside `formula_constraints` at their analytic
    // saturated optimum, and minimize over any free formula-constrained parameters.
    let mut m_sat = m.clone();
    m_sat.channel_mask.fill(true);

    let mut in_formula = vec![false; m.names.len()];
    for fc in &m.formula_constraints {
        for &k in &fc.args {
            in_formula[k] = true;
        }
    }
    let has_individual_constraint = |k: usize| {
        !m.is_constraint_ignored(k)
            && (m.poisson.contains(&k) || m.constraints.iter().any(|c| c.index == k))
    };

    let mut sat_fixed: Vec<(String, f64)> = fixed.to_vec();
    let mut sat_guess = best_point.to_vec();
    for k in 0..m.names.len() {
        let already_fixed = fixed.iter().any(|(name, _)| *name == m.names[k]);
        if already_fixed {
            if let Some((_, v)) = fixed.iter().find(|(name, _)| *name == m.names[k]) {
                sat_guess[k] = *v;
            }
            continue;
        }
        if m.constant.contains(&k) {
            sat_guess[k] = m.initial[k];
            continue;
        }
        if has_individual_constraint(k) {
            sat_guess[k] = nearest(k);
        } else {
            sat_guess[k] = best_point[k].clamp(m.bounds[k].0, m.bounds[k].1);
        }
        if !in_formula[k] {
            sat_fixed.push((m.names[k].clone(), sat_guess[k]));
        }
    }

    let mut min_c = m_sat.nll(best_point);
    let nll_guess = m_sat.nll(&sat_guess);
    if nll_guess.is_finite() && (!min_c.is_finite() || nll_guess < min_c) {
        min_c = nll_guess;
    }
    if let Ok(r1) = fit(&m_sat, &sat_fixed, Some(best_point), &crate::quiet) {
        if r1.nll.is_finite() && (!min_c.is_finite() || r1.nll < min_c) {
            min_c = r1.nll;
        }
    }
    if let Ok(r2) = fit(&m_sat, &sat_fixed, Some(&sat_guess), &crate::quiet) {
        if r2.nll.is_finite() && (!min_c.is_finite() || r2.nll < min_c) {
            min_c = r2.nll;
        }
    }
    min_c
}

/// The saturated test statistic of a dataset together with the underlying fit result.
fn saturated_with_fit(m: &Model, fixed: &[(String, f64)], log: &dyn Fn(&str)) -> Result<(f64, FitResult), String> {
    let f = fit(m, fixed, None, log)?;
    let sat: f64 = m
        .n_obs
        .iter()
        .enumerate()
        .filter(|&(j, _)| !m.channel_mask[j])
        .map(|(_, &n)| if n > 0.0 { n - n * n.ln() } else { 0.0 })
        .sum();
    let constraints = saturated_constraints_nll(m, fixed, &f.point);
    Ok((2.0 * (f.nll - sat - constraints), f))
}

/// The saturated test statistic of a dataset: twice the NLL of the best fit above that of the saturated model, whose
/// bins expect what they hold. Combine keeps the constraints in the saturated model and minimises it too
/// (`GoodnessOfFit::runSaturatedModel`): each constraint is there as near to its observable as its parameter can
/// come, which is at it unless the parameter is held (frozen, constant, the signal strength of
/// `--fixedSignalStrength`) or its range ends before it. What a held parameter's constraint adds, it adds to both.
fn saturated(m: &Model, fixed: &[(String, f64)]) -> Result<f64, String> {
    saturated_with_fit(m, fixed, &crate::quiet).map(|(t, _)| t)
}

/// Run the saturated Goodness-of-Fit test (observed + `toys` frequentist toys) and return a [`GofSummary`].
pub fn saturated_gof(model: &Model, toys: usize, seed: u64, mass: f64) -> Result<GofSummary, String> {
    let obs = saturated(model, &[])?;
    let mut values = Vec::new();
    if toys > 0 {
        let held: Vec<bool> = (0..model.names.len()).map(|k| model.constant.contains(&k)).collect();
        // Fix ALL POIs (primary at 0.0 clamped to bounds, remaining POIs at their default/initial values, `STAT-06.2c`).
        let primary_poi = model.primary_poi();
        let mut base_fixed: Vec<(String, f64)> = Vec::with_capacity(model.pois.len());
        for &poi_idx in &model.pois {
            let (lo, hi) = model.bounds[poi_idx];
            let val = if poi_idx == primary_poi {
                0.0_f64.clamp(lo, hi)
            } else {
                model.initial[poi_idx].clamp(lo, hi)
            };
            base_fixed.push((model.names[poi_idx].clone(), val));
        }
        let base = fit(model, &base_fixed, None, &crate::quiet)?;
        let (mu, x) = model.expected(&base.point);
        let point = base.point;
        let toy_vals: Vec<Option<f64>> = (0..toys)
            .into_par_iter()
            .map(|i| {
                let mut rng = Rng::new((seed << 20) ^ (i as u64 + 1));
                let n: Vec<f64> = mu.iter().map(|&v| poisson(&mut rng, v)).collect();
                let mut gobs = model.gobs.clone();
                for c in model.constraints.iter().filter(|c| !held[c.index] && !model.is_constraint_ignored(c.index)) {
                    let (lo, hi) = model.gobs_bounds[c.index];
                    gobs[c.index] = within(lo, hi, false, || c.sample_gobs(point[c.index], &mut rng));
                }
                for &k in model.poisson.iter().filter(|&&k| !held[k] && !model.is_constraint_ignored(k)) {
                    let (lo, hi) = model.gobs_bounds[k];
                    gobs[k] = within(lo, hi, true, || poisson(&mut rng, point[k]));
                }
                let bb: Vec<f64> = (0..model.bins.len())
                    .map(|j| {
                        if !model.bb[j] {
                            0.0
                        } else if model.bb_frozen[j].is_some() {
                            model.bb_gobs[j]
                        } else {
                            let (lo, hi) = model.bb_effective_bounds(j);
                            within(lo, hi, false, || rng.normal(x[j], 1.0))
                        }
                    })
                    .collect();
                let toy = model.with_data(Some(n), Some(gobs), Some(bb));
                saturated(&toy, &[]).ok()
            })
            .collect();
        values = toy_vals.into_iter().flatten().collect();
    }
    Ok(GofSummary::new(mass, "saturated", obs, &values))
}

/// A draw inside lo..hi (the ends count with `closed`): drawn again while it is outside, and after 100,000 draws
/// moved to the nearer end.
fn within(lo: f64, hi: f64, closed: bool, mut draw: impl FnMut() -> f64) -> f64 {
    let inside = |v: f64| if closed { v >= lo && v <= hi } else { v > lo && v < hi };
    let mut v = draw();
    for _ in 0..100_000 {
        if inside(v) {
            return v;
        }
        v = draw();
    }
    v.clamp(lo, hi)
}

/// A Poisson draw (inversion below 30, the normal approximation with continuity above is not exact: PTRS there).
fn poisson(rng: &mut Rng, mu: f64) -> f64 {
    if mu <= 0.0 {
        return 0.0;
    }
    if mu < 30.0 {
        let limit = (-mu).exp();
        let (mut k, mut p) = (0.0, rng.uniform());
        while p > limit {
            k += 1.0;
            p *= rng.uniform();
        }
        return k;
    }
    // Hörmann's PTRS
    let b = 0.931 + 2.53 * mu.sqrt();
    let a = -0.059 + 0.02483 * b;
    let inv = 1.1239 + 1.1328 / (b - 3.4);
    let v_r = 0.9277 - 3.6224 / (b - 2.0);
    loop {
        let u = rng.uniform() - 0.5;
        let v = rng.uniform();
        let us = 0.5 - u.abs();
        let k = ((2.0 * a / us + b) * u + mu + 0.43).floor();
        if us >= 0.07 && v <= v_r {
            return k;
        }
        if k < 0.0 || (us < 0.013 && v > us) {
            continue;
        }
        let lhs = v.ln() + inv.ln() - (a / (us * us) + b).ln();
        if lhs <= -mu + k * mu.ln() - statrs::function::gamma::ln_gamma(k + 1.0) {
            return k;
        }
    }
}

/// Parse a Wave 4 non-saturated GoodnessOfFit algorithm (`KS` / `AD` / `KolmogorovSmirnov` / `AndersonDarling`, case-insensitive).
fn parse_gof_extra_algo(raw: &str) -> Result<GofAlgorithm, String> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "ks" | "kolmogorov" | "kolmogorovsmirnov" | "kolmogorov-smirnov" | "kolmogorov_smirnov" => {
            Ok(GofAlgorithm::KolmogorovSmirnov)
        }
        "ad" | "anderson" | "andersondarling" | "anderson-darling" | "anderson_darling" => {
            Ok(GofAlgorithm::AndersonDarling)
        }
        other => GofAlgorithm::parse(other),
    }
}

fn is_valid_gof_algo(raw: &str) -> bool {
    raw.eq_ignore_ascii_case("saturated") || parse_gof_extra_algo(raw).is_ok()
}

fn goodness_of_fit(model: &Model, o: &Options, card_path: &str) -> Result<(), String> {
    if !o.algo.eq_ignore_ascii_case("saturated") {
        let algo = parse_gof_extra_algo(&o.algo)?;
        if o.toys < 0 {
            return Err(format!(
                "GoodnessOfFit with -t {}: not supported (the toys of the test are -t N, N above 0)",
                o.toys
            ));
        }
        let fixed: Vec<(String, f64)> = o
            .fixed_signal
            .map(|r| vec![(model.poi.clone(), r)])
            .unwrap_or_default();
        if fixed.is_empty() {
            r_stranded(model, o)?;
        }
        let mut m = model.clone();
        with_r_range(&mut m, o);
        let toy_mode = resolve_toy_mode(o, ToyMode::PriorPredictive);
        let opts = GofExtraOptions {
            n_toys: o.toys as usize,
            seed: o.seed as u64,
            toy_mode,
            fixed_r: o.fixed_signal,
            fit_toys: true,
            mass: mh(o),
        };
        let res = gof_extra::run_gof_extra(&m, algo, &opts, &crate::quiet)?;
        println!("\n --- GoodnessOfFit ({}) --- ", algo.as_str());
        println!("Best fit test statistic: {}", g(res.observed.combined, 6));
        for ch in &res.observed.channels {
            if ch.empty {
                println!("  channel {:20}: empty (0 events)", ch.channel);
            } else {
                println!(
                    "  channel {:20}: {} = {} (n_obs = {}, n_exp = {})",
                    ch.channel,
                    algo.as_str(),
                    g(ch.statistic, 6),
                    g(ch.n_obs_total, 6),
                    g(ch.n_exp_total, 6)
                );
            }
        }
        let rows: Vec<(f64, f64, i32, f32)> = if o.toys == 0 {
            vec![(res.observed.combined, 0.0, 0, -1.0f32)]
        } else {
            let mean = res.toy_values.iter().sum::<f64>() / res.toy_values.len().max(1) as f64;
            if let Some(p) = res.p_value {
                println!(
                    "{} toys; mean test statistic {} (p-value = {})",
                    res.toy_values.len(),
                    g(mean, 6),
                    g(p, 5)
                );
            } else {
                println!(
                    "{} toys; mean test statistic {}",
                    res.toy_values.len(),
                    g(mean, 6)
                );
            }
            res.toy_values
                .iter()
                .enumerate()
                .map(|(i, &t)| (t, 0.0, i as i32 + 1, -1.0f32))
                .collect()
        };
        let root_path = file_name(o, "GoodnessOfFit");
        let tree = finalize_limit_tree(limit_tree(&rows, mh(o), o.seed), &m, o, None)?;
        write_result(&root_path, tree)?;
        if o.save_workspace {
            let best_fit = fit(&m, &fixed, None, &crate::quiet).ok();
            save_workspace_snapshot(&root_path, card_path, &m, best_fit.as_ref(), "GoodnessOfFit", mh(o))?;
        }
        return Ok(());
    }
    let fixed: Vec<(String, f64)> = o.fixed_signal.map(|r| vec![(model.poi.clone(), r)]).unwrap_or_default();
    if fixed.is_empty() {
        r_stranded(model, o)?;
    }
    // r stays in its range in these fits too
    let mut m = model.clone();
    with_r_range(&mut m, o);
    let model = &m;
    if o.toys == 0 {
        let (t, f) = saturated_with_fit(model, &fixed, &combine_warn_log)?;
        check_fit_quality("GoodnessOfFit", &f, Some(model), false)?;
        println!("\n --- GoodnessOfFit --- ");
        println!("Best fit test statistic: {}", g(t, 6));
        let root_path = file_name(o, "GoodnessOfFit");
        let tree = finalize_limit_tree(limit_tree(&[(t, 0.0, 0, -1.0)], mh(o), o.seed), model, o, None)?;
        write_result(&root_path, tree)?;
        if o.save_workspace {
            save_workspace_snapshot(&root_path, card_path, model, Some(&f), "GoodnessOfFit", mh(o))?;
        }
        return Ok(());
    }
    if o.toys < 0 {
        return Err(format!("GoodnessOfFit with -t {}: not supported (the toys of the test are -t N, N above 0)", o.toys));
    }
    if !o.toys_frequentist {
        return Err("GoodnessOfFit toys: use --toysFrequentist, as Combine's documentation requires for the saturated test".into());
    }
    // Combine's frequentist toys: the nuisances are fitted to the data with all POIs held at their
    // expected/default values (primary POI at `--expectSignal` / `--setParameters` / 0, other POIs at
    // `--setParameters` / `--expectSignal` / default `initial`, `STAT-06.2c`), a toy's counts are drawn
    // at that point and its global observables around the nuisances' values there. --fixedSignalStrength
    // is for the fits of the test statistic alone. A parameter the command line or the card holds is no
    // nuisance of Combine's then, and its observable is not drawn. Every toy has its own stream, so the
    // result does not depend on threads
    let held: Vec<bool> = (0..model.names.len()).map(|k| model.constant.contains(&k)).collect();
    let explicit_r = o.expect_signal.is_some()
        || o.set.iter().any(|(k, _)| k == &model.poi);
    if !explicit_r {
        if o.quirks.is_strict() {
            o.quirks.emit("Q008");
        } else {
            o.quirks.emit_with_detail(
                "Q008",
                &format!(
                    "no --expectSignal given; generating toys at {} = 0 (pass --expectSignal R to override)",
                    model.poi
                ),
            );
        }
    }
    let signal = generated_signal(model, o);
    let primary_poi = model.primary_poi();
    let mut base_fixed: Vec<(String, f64)> = Vec::with_capacity(model.pois.len());
    for &poi_idx in &model.pois {
        let (lo, hi) = model.bounds[poi_idx];
        let val = if poi_idx == primary_poi {
            signal
        } else {
            let name = &model.names[poi_idx];
            let explicit = o.set.iter().rev().find(|(k, _)| k == name).map(|(_, v)| *v);
            explicit
                .or(o.expect_signal)
                .unwrap_or(model.initial[poi_idx])
                .clamp(lo, hi)
        };
        base_fixed.push((model.names[poi_idx].clone(), val));
    }
    let (point, mu, x) = if o.bypass_frequentist_fit {
        let mut at = model.initial.clone();
        for (name, val) in &base_fixed {
            let idx = param_index(model, name)?;
            at[idx] = *val;
        }
        let mu = model.bin_yields(&at, true);
        (at, mu, model.bb_gobs.clone())
    } else {
        let base = fit(model, &base_fixed, None, &combine_warn_log)?;
        check_fit_quality("GoodnessOfFit (base fit)", &base, Some(model), false)?;
        let (mu, x) = model.expected(&base.point);
        (base.point, mu, x)
    };
    let rows: Vec<Option<(f64, f64, i32, f32)>> = (0..o.toys)
        .into_par_iter()
        .map(|i| {
            let mut rng = Rng::new((o.seed as u64) << 20 ^ (i as u64 + 1));
            let n: Vec<f64> = mu.iter().map(|&v| poisson(&mut rng, v)).collect();
            // an observable is drawn within its range, as RooFit draws it: again until it is inside
            let mut gobs = model.gobs.clone();
            for c in model.constraints.iter().filter(|c| !held[c.index] && !model.is_constraint_ignored(c.index)) {
                let (lo, hi) = model.gobs_bounds[c.index];
                gobs[c.index] = within(lo, hi, false, || c.sample_gobs(point[c.index], &mut rng));
            }
            for &k in model.poisson.iter().filter(|&&k| !held[k] && !model.is_constraint_ignored(k)) {
                let (lo, hi) = model.gobs_bounds[k];
                gobs[k] = within(lo, hi, true, || poisson(&mut rng, point[k]));
            }
            let bb: Vec<f64> = (0..model.bins.len())
                .map(|j| {
                    if !model.bb[j] {
                        0.0
                    } else if model.bb_frozen[j].is_some() {
                        model.bb_gobs[j]
                    } else {
                        let (lo, hi) = model.bb_effective_bounds(j);
                        within(lo, hi, false, || rng.normal(x[j], 1.0))
                    }
                })
                .collect();
            let toy = model.with_data(Some(n), Some(gobs), Some(bb));
            saturated(&toy, &fixed).ok().map(|t| (t, 0.0, i as i32 + 1, -1.0f32))
        })
        .collect();
    let rows: Vec<_> = rows.into_iter().flatten().collect();
    let values: Vec<f64> = rows.iter().map(|r| r.0).collect();
    println!("\n --- GoodnessOfFit --- ");
    println!("{} toys; mean test statistic {}", values.len(), g(values.iter().sum::<f64>() / values.len().max(1) as f64, 6));
    let root_path = file_name(o, "GoodnessOfFit");
    let tree = finalize_limit_tree(limit_tree(&rows, mh(o), o.seed), model, o, None)?;
    write_result(&root_path, tree)?;
    if o.save_workspace {
        let best_fit = fit(model, &fixed, None, &crate::quiet).ok();
        save_workspace_snapshot(&root_path, card_path, model, best_fit.as_ref(), "GoodnessOfFit", mh(o))?;
    }
    Ok(())
}

/// Resolve `HybridNew` / `FeldmanCousins` toy mode from CLI flags (defaulting to `default_mode`).
fn resolve_toy_mode(o: &Options, default_mode: ToyMode) -> ToyMode {
    if o.toys_frequentist {
        ToyMode::Frequentist
    } else if o.toys_no_systematics {
        ToyMode::NoSystematics
    } else if o.toys_prior_predictive {
        ToyMode::PriorPredictive
    } else {
        default_mode
    }
}

/// Evaluate `HybridNew` from one or more saved JSON grid files (`--readHybridResults` / `--grid`).
fn hybrid_new_from_grid(o: &Options, model: Option<&Model>) -> Result<(), String> {
    let rule = parse_hybrid_rule(&o.rule)?;
    if !(o.cl > 0.0 && o.cl < 1.0) {
        return Err(format!("--cl {}: a limit has a confidence level above 0 and below 1", g(o.cl, 6)));
    }
    let paths = split_path_list(&o.grid_files);
    if paths.is_empty() {
        return Err("HybridNew --readHybridResults requires --grid <file.grid.json>".into());
    }
    let mut grids = Vec::with_capacity(paths.len());
    for raw in &paths {
        let mut path = PathBuf::from(raw);
        if raw.ends_with(".root") && grid_companion_path(&path).is_file() {
            path = grid_companion_path(&path);
        }
        grids.push(toys::load_grid(&path)?);
    }
    let merged = toys::merge_grids(&grids);
    let (lim, lim_err) = toys::limit_from_grid(&merged, o.cl, rule, o.expected_from_grid)?;
    let poi_name = model.map_or("r", |m| m.poi.as_str());
    println!("\n -- HybridNew -- ");
    let q_exp = match o.expected_from_grid {
        Some(q) => {
            println!(
                "Expected {:4.1}%: {poi_name} < {} +/- {} @ {:.1}% CL",
                q * 100.0,
                g(lim, 6),
                g(lim_err, 5),
                100.0 * o.cl
            );
            q as f32
        }
        None => {
            println!(
                "Limit: {poi_name} < {} +/- {} @ {:.1}% CL",
                g(lim, 6),
                g(lim_err, 5),
                100.0 * o.cl
            );
            -1.0f32
        }
    };
    let root_path = file_name(o, "HybridNew");
    let mut tree = limit_tree(&[(lim, lim_err, 0, q_exp)], mh(o), o.seed);
    if let Some(m) = model {
        tree = finalize_limit_tree(tree, m, o, None)?;
    }
    write_result(&root_path, tree)?;
    if o.save_hybrid_result {
        toys::save_grid(&merged, &grid_companion_path(&root_path))?;
    }
    if let Some(out_grid) = &o.save_grid {
        toys::save_grid(&merged, Path::new(out_grid))?;
    }
    Ok(())
}

/// Output of a strictly blinded expected-only `HybridNew` search (`REV-UX-04`):
/// never computes, logs, prints, or returns an observed limit.
#[derive(Debug, Clone)]
pub struct HybridExpectedResult {
    /// Expected upper limits `(quantile, limit, limit_err)` for each requested quantile.
    pub expected: Vec<(f64, f64, f64)>,
    /// Populated hypothesis-test grid (`q_obs` blinded to `0.0`).
    pub grid: HybridNewGrid,
    /// Total adaptive search iterations performed across requested quantiles.
    pub iterations: usize,
    /// Whether all requested quantiles satisfied accuracy criteria within `max_iters`.
    pub converged: bool,
    /// Total S+B + B-only toys evaluated across the grid.
    pub total_toys: usize,
}

/// Interpolate a bracket crossing between `(r0, v0, e0)` and `(r1, v1, e1)` at target `alpha`.
fn hybrid_interp_crossing(
    r0: f64,
    v0: f64,
    e0: f64,
    r1: f64,
    v1: f64,
    e1: f64,
    alpha: f64,
) -> (f64, f64) {
    let dr = (r1 - r0).abs();
    if (v0 - alpha).abs() <= 1e-12 {
        return (r0, 0.5 * dr);
    }
    if (v1 - alpha).abs() <= 1e-12 {
        return (r1, 0.5 * dr);
    }
    if v0 > 0.0 && v1 > 0.0 && v0 > v1 {
        let log0 = v0.ln();
        let log1 = v1.ln();
        let log_t = alpha.ln();
        let dlog = log1 - log0;
        let frac = ((log_t - log0) / dlog).clamp(0.0, 1.0);
        let r_est = r0 + (r1 - r0) * frac;
        let err = if e0 > 0.0 || e1 > 0.0 {
            let t0 = ((log_t - log1) * (e0 / v0)).abs();
            let t1 = ((log_t - log0) * (e1 / v1)).abs();
            let prop = t0.hypot(t1) * dr / (dlog * dlog);
            prop.max(0.1 * dr).min(0.5 * dr)
        } else {
            0.5 * dr
        };
        (r_est, err)
    } else {
        let dv = v1 - v0;
        let frac = if dv.abs() > 1e-15 {
            ((alpha - v0) / dv).clamp(0.0, 1.0)
        } else {
            0.5
        };
        let r_est = r0 + (r1 - r0) * frac;
        let err = if dv.abs() > 1e-15 && (e0 > 0.0 || e1 > 0.0) {
            let prop = ((1.0 - frac) * e0).hypot(frac * e1) * dr / dv.abs();
            prop.max(0.1 * dr).min(0.5 * dr)
        } else {
            0.5 * dr
        };
        (r_est, err)
    }
}

/// Blinded expected-only `HybridNew` adaptive search (`REV-UX-04`): searches directly for the
/// requested background-only quantile crossing(s) without ever computing, logging, printing, or
/// emitting an observed limit.
pub fn hybrid_new_expected_search(
    model: &Model,
    opts: &HybridNewOptions,
    quantiles: &[f64],
    log: &dyn Fn(&str),
) -> Result<HybridExpectedResult, String> {
    if !(opts.cl > 0.0 && opts.cl < 1.0) {
        return Err(format!("HybridNew: cl must be in (0, 1), got {}", opts.cl));
    }
    if opts.toys_per_point == 0 {
        return Err("HybridNew: toys_per_point must be >= 1".into());
    }
    if !(opts.r_min.is_finite() && opts.r_max.is_finite() && opts.r_min < opts.r_max) {
        return Err(format!(
            "HybridNew: invalid search range [{}, {}]",
            opts.r_min, opts.r_max
        ));
    }
    if opts.max_iters == 0 {
        return Err("HybridNew: max_iters must be >= 1".into());
    }
    if quantiles.is_empty() {
        return Err("HybridNew expected search: quantiles list must not be empty".into());
    }
    for &q in quantiles {
        if !(0.0..=1.0).contains(&q) || !q.is_finite() {
            return Err(format!(
                "HybridNew expected search: quantile must be in [0, 1], got {q}"
            ));
        }
    }
    toys::limit_accuracy(1.0, opts.r_abs_acc, opts.r_rel_acc)?;

    let alpha = 1.0 - opts.cl;
    let tail = opts.test_stat.tail_direction();
    let mut eval_opts = opts.clone();
    eval_opts.full_b_toys = true;
    eval_opts.expected_quantiles = quantiles.to_vec();

    // For non-frequentist toy modes, replace `n_obs` with pre-fit B-only Asimov so real observed
    // counts are never even touched during toy point evaluation.
    let eval_model = if opts.toy_mode == ToyMode::Frequentist {
        model.clone()
    } else {
        let b_asimov = model.bin_yields(&model.nominal(0.0), true);
        model.with_data(Some(b_asimov), None, None)
    };

    // Strictly blind asymptotic hint (never touches observed data).
    let asym_opts = LimitsOptions {
        cl: opts.cl,
        blind: true,
        qtilde: true,
        rule: match opts.rule {
            HybridRule::Cls => LimitRule::Cls,
            HybridRule::Pmu => LimitRule::Pmu,
        },
        signal_for_expected: 0.0,
        expected_only: true,
        observed_only: false,
        legacy_pmu_compat: false,
    };
    let asym = stats::limits_with(model, &asym_opts, &crate::quiet).ok();
    let eps_r = 1e-9 * (opts.r_max - opts.r_min).max(1.0);
    let hint_for_quantile = |q: f64| -> f64 {
        let qs = [0.025, 0.16, 0.5, 0.84, 0.975];
        let raw = if let Some(a) = &asym {
            let ex = a.expected;
            if ex.iter().all(|v| v.is_finite() && *v > 0.0) {
                if q <= qs[0] {
                    ex[0]
                } else if q >= qs[4] {
                    ex[4]
                } else {
                    let mut val = ex[2];
                    for k in 0..4 {
                        if q >= qs[k] && q <= qs[k + 1] {
                            let frac = (q - qs[k]) / (qs[k + 1] - qs[k]);
                            val = ex[k] + frac * (ex[k + 1] - ex[k]);
                            break;
                        }
                    }
                    val
                }
            } else {
                1.0
            }
        } else {
            1.0
        };
        raw.clamp(opts.r_min + eps_r, opts.r_max)
    };

    let mut grid = HybridNewGrid::new(opts.test_stat, opts.toy_mode);
    let eval_blind_at = |r: f64, grid: &mut HybridNewGrid| -> Result<toys::HypoTestPoint, String> {
        let tol = 1e-9 * r.abs().max(1.0);
        if let Some(existing) = grid.points.iter().find(|p| (p.r - r).abs() <= tol) {
            return Ok(existing.clone());
        }
        let mut pt = toys::eval_hypo_test(&eval_model, r, &eval_opts)?;
        // Blind observed fields on the point so even saved grids cannot leak `q_obs`.
        pt.q_obs = 0.0;
        pt.clsb = 0.0;
        pt.clsb_err = 0.0;
        pt.clb = 0.0;
        pt.clb_err = 0.0;
        pt.cls = 0.0;
        pt.cls_err = 0.0;
        grid.insert(pt.clone());
        Ok(pt)
    };

    let mut expected = Vec::with_capacity(quantiles.len());
    let mut total_iters = 0usize;
    let mut all_converged = true;

    for &q in quantiles {
        let r_hint = hint_for_quantile(q);
        // Ensure anchor at `r_min` (or analytic CLs(0) = 1) and evaluate `r_hint`.
        let (mut r_lo, mut val_lo, mut err_lo) =
            if opts.rule == HybridRule::Cls && opts.r_min == 0.0 {
                (0.0, 1.0, 0.0)
            } else {
                let pt0 = eval_blind_at(opts.r_min, &mut grid)?;
                let (v0, e0) = pt0.expected_metric(q, opts.rule, tail)?;
                (opts.r_min, v0, e0)
            };
        if val_lo < alpha {
            return Err(format!(
                "HybridNew expected ({:.1}%): {} = {} at r_min = {} is already below target {}",
                q * 100.0,
                opts.rule.as_str(),
                g(val_lo, 4),
                g(opts.r_min, 5),
                g(alpha, 4)
            ));
        }

        // Reuse any existing grid points to form the tightest starting bracket around `alpha`.
        let mut best_hi: Option<(f64, f64, f64)> = None;
        for pt in &grid.points {
            let (v, e) = pt.expected_metric(q, opts.rule, tail)?;
            if v > alpha {
                if pt.r > r_lo {
                    r_lo = pt.r;
                    val_lo = v;
                    err_lo = e;
                }
            } else if best_hi.is_none_or(|(rh, _, _)| pt.r < rh) {
                best_hi = Some((pt.r, v, e));
            }
        }

        if best_hi.is_none() || best_hi.is_some_and(|(rh, _, _)| rh <= r_lo) {
            let pt_h = eval_blind_at(r_hint, &mut grid)?;
            let (vh, eh) = pt_h.expected_metric(q, opts.rule, tail)?;
            if vh > alpha {
                if r_hint > r_lo {
                    r_lo = r_hint;
                    val_lo = vh;
                    err_lo = eh;
                }
                let mut r_try = (r_lo * 1.5).max(r_lo + 0.1).min(opts.r_max);
                for _ in 0..20 {
                    if r_try <= r_lo {
                        break;
                    }
                    let pt = eval_blind_at(r_try, &mut grid)?;
                    let (v, e) = pt.expected_metric(q, opts.rule, tail)?;
                    if v <= alpha {
                        best_hi = Some((r_try, v, e));
                        break;
                    }
                    r_lo = r_try;
                    val_lo = v;
                    err_lo = e;
                    if (r_try - opts.r_max).abs() <= 1e-12 * opts.r_max.abs().max(1.0) {
                        break;
                    }
                    r_try = (r_try * 2.0).min(opts.r_max);
                }
            } else {
                best_hi = Some((r_hint, vh, eh));
            }
        }

        let Some((mut r_hi, mut val_hi, mut err_hi)) = best_hi else {
            return Err(format!(
                "HybridNew expected ({:.1}%): could not bracket upper limit below r_max = {} ({} = {})",
                q * 100.0,
                g(opts.r_max, 5),
                opts.rule.as_str(),
                g(val_lo, 4)
            ));
        };

        // Tighten lower end if `r_lo` is still far below `r_hi`.
        if r_lo == opts.r_min && r_hi > r_lo + eps_r {
            let mut r_try = 0.5 * (r_lo + r_hi);
            for _ in 0..12 {
                if r_try <= r_lo + 1e-12 * r_hi.abs().max(1.0) {
                    break;
                }
                let pt = eval_blind_at(r_try, &mut grid)?;
                let (v, e) = pt.expected_metric(q, opts.rule, tail)?;
                if v > alpha {
                    r_lo = r_try;
                    val_lo = v;
                    err_lo = e;
                    break;
                }
                r_hi = r_try;
                val_hi = v;
                err_hi = e;
                r_try = 0.5 * (r_lo + r_hi);
            }
        }

        // Safeguarded log-secant / bisection refinement directly on `expected_metric(q)`.
        let mut q_conv = false;
        let mut last_err = err_lo.max(err_hi);
        for _ in 1..=opts.max_iters {
            let (r_est, _) =
                hybrid_interp_crossing(r_lo, val_lo, err_lo, r_hi, val_hi, err_hi, alpha);
            let half_bracket = 0.5 * (r_hi - r_lo);
            let dr_req = toys::limit_accuracy(r_est, opts.r_abs_acc, opts.r_rel_acc)?;
            if toys::is_converged(r_est, half_bracket, last_err, opts)? || half_bracket <= 0.25 * dr_req {
                q_conv = half_bracket <= dr_req;
                break;
            }
            total_iters += 1;
            let dr = r_hi - r_lo;
            let r_mid = if val_lo > 0.0 && val_hi > 0.0 && val_lo > val_hi {
                let log_lo = val_lo.ln();
                let log_hi = val_hi.ln();
                let frac = ((alpha.ln() - log_lo) / (log_hi - log_lo)).clamp(0.15, 0.85);
                r_lo + dr * frac
            } else {
                0.5 * (r_lo + r_hi)
            };
            let pt = eval_blind_at(r_mid, &mut grid)?;
            let (v_mid, e_mid) = pt.expected_metric(q, opts.rule, tail)?;
            last_err = e_mid;
            if v_mid > alpha {
                r_lo = r_mid;
                val_lo = v_mid;
                err_lo = e_mid;
            } else {
                r_hi = r_mid;
                val_hi = v_mid;
                err_hi = e_mid;
            }
        }
        all_converged &= q_conv;

        let (lim, lim_err) = match toys::limit_from_grid(&grid, opts.cl, opts.rule, Some(q)) {
            Ok(pair) => pair,
            Err(_) => {
                let (r_est, err) =
                    hybrid_interp_crossing(r_lo, val_lo, err_lo, r_hi, val_hi, err_hi, alpha);
                (r_est, err.min(0.5 * (r_hi - r_lo)).max(1e-12))
            }
        };
        log(&format!(
            "  HybridNew expected {:4.1}%: r < {} +/- {} @ {:.1}% CL ({})",
            q * 100.0,
            g(lim, 5),
            g(lim_err, 4),
            100.0 * opts.cl,
            if q_conv { "converged" } else { "max_iters" }
        ));
        expected.push((q, lim, lim_err));
    }

    let total_toys = grid.total_toys();
    Ok(HybridExpectedResult {
        expected,
        grid,
        iterations: total_iters,
        converged: all_converged,
        total_toys,
    })
}

fn hybrid_new(model: &Model, o: &Options, card_path: &str) -> Result<(), String> {
    if o.read_hybrid_results || !o.grid_files.is_empty() {
        return hybrid_new_from_grid(o, Some(model));
    }
    let rule = parse_hybrid_rule(&o.rule)?;
    if !(o.cl > 0.0 && o.cl < 1.0) {
        return Err(format!("--cl {}: a limit has a confidence level above 0 and below 1", g(o.cl, 6)));
    }
    let mut m = model.clone();
    with_r_range(&mut m, o);

    let (default_ts, default_mode, is_sig_mode) = match o.lhc_mode.as_str() {
        "" => (TestStatKind::Lhc, ToyMode::Frequentist, o.significance_flag),
        "LHC-limits" => (TestStatKind::Lhc, ToyMode::Frequentist, o.significance_flag),
        "LHC-significance" => (TestStatKind::Mlz, ToyMode::Frequentist, true),
        "LHC-feldman-cousins" => (TestStatKind::LhcFc, ToyMode::Frequentist, false),
        other => {
            return Err(format!(
                "HybridNew --LHCmode {other}: expected LHC-limits, LHC-significance, or LHC-feldman-cousins"
            ));
        }
    };
    let test_stat = if o.test_stat.is_empty() {
        default_ts
    } else {
        TestStatKind::parse(&o.test_stat)?
    };
    let toy_mode = resolve_toy_mode(o, default_mode);
    let toys_per_point = o
        .toys_h
        .or_else(|| (o.toys > 0 && o.toys_file.is_none()).then_some(o.toys as usize))
        .unwrap_or(500);
    let (r_min, r_max) = m.bounds[m.primary_poi()];
    let r_min = if r_min.is_finite() { r_min } else { 0.0 };
    let r_max = if r_max.is_finite() { r_max } else { 20.0 };

    let mut opts = HybridNewOptions {
        test_stat,
        toy_mode,
        rule,
        cl: o.cl,
        toys_per_point,
        seed: o.seed as u64,
        r_abs_acc: o.r_abs_acc.unwrap_or(0.0),
        r_rel_acc: o.r_rel_acc.unwrap_or(0.05),
        cls_acc: o.cls_acc,
        full_b_toys: o.full_b_toys,
        expected_quantiles: o.expected_from_grid.into_iter().collect(),
        r_min,
        r_max,
        ..HybridNewOptions::default()
    };

    let root_path = file_name(o, "HybridNew");
    let i_toy = if let Some(k) = o.pick_toy {
        k as i32
    } else if o.toys == -1 && o.toys_file.is_none() {
        -1
    } else if o.toys_file.is_some() {
        1
    } else {
        0
    };

    // 1. Discovery significance (`--LHCmode LHC-significance` / `--significance`)
    if is_sig_mode || (test_stat == TestStatKind::Mlz && o.single_point.is_none()) {
        let sig = toys::hybrid_new_significance(&m, &opts)?;
        println!("\n -- HybridNew -- ");
        let (val, err) = if o.pvalue {
            println!(
                "p-value of background: {} +/- {}",
                g(sig.p_value, 6),
                g(sig.p_value_err, 5)
            );
            println!(
                "       (Significance = {} +/- {}, q0_obs = {})",
                g(sig.significance, 6),
                g(sig.significance_err, 5),
                g(sig.q0_obs, 6)
            );
            (sig.p_value, sig.p_value_err)
        } else {
            println!(
                "Significance: {} +/- {}",
                g(sig.significance, 6),
                g(sig.significance_err, 5)
            );
            println!(
                "       (p-value = {} +/- {}, q0_obs = {})",
                g(sig.p_value, 6),
                g(sig.p_value_err, 5),
                g(sig.q0_obs, 6)
            );
            (sig.significance, sig.significance_err)
        };
        let tree = finalize_limit_tree(limit_tree(&[(val, err, i_toy, -1.0)], mh(o), o.seed), &m, o, None)?;
        write_result(&root_path, tree)?;
        if o.save_workspace {
            let best_fit = fit(&m, &[], None, &crate::quiet).ok();
            save_workspace_snapshot(&root_path, card_path, &m, best_fit.as_ref(), "HybridNew", mh(o))?;
        }
        return Ok(());
    }

    // 2. Single hypothesis-test point (`--singlePoint <r>`)
    if let Some(r_pt) = o.single_point {
        if let Some(q) = o.expected_from_grid {
            opts.full_b_toys = true;
            let eval_model = if opts.toy_mode == ToyMode::Frequentist {
                m.clone()
            } else {
                let b_asimov = m.bin_yields(&m.nominal(0.0), true);
                m.with_data(Some(b_asimov), None, None)
            };
            let mut pt = toys::eval_hypo_test(&eval_model, r_pt, &opts)?;
            pt.q_obs = 0.0;
            pt.clsb = 0.0;
            pt.clsb_err = 0.0;
            pt.clb = 0.0;
            pt.clb_err = 0.0;
            pt.cls = 0.0;
            pt.cls_err = 0.0;
            let (exp_metric, exp_err) = pt.expected_metric(q, rule, test_stat.tail_direction())?;
            println!("\n -- HybridNew -- ");
            println!(
                "Expected {:4.1}% ({} = {}): {} = {} +/- {}",
                q * 100.0,
                m.poi,
                g(r_pt, 6),
                rule.as_str(),
                g(exp_metric, 5),
                g(exp_err, 4),
            );
            let mut grid = HybridNewGrid::new(test_stat, toy_mode);
            grid.insert(pt);
            let tree = finalize_limit_tree(limit_tree(&[(exp_metric, exp_err, i_toy, q as f32)], mh(o), o.seed), &m, o, None)?;
            write_result(&root_path, tree)?;
            toys::save_grid(&grid, &grid_companion_path(&root_path))?;
            if let Some(out_grid) = &o.save_grid {
                toys::save_grid(&grid, Path::new(out_grid))?;
            }
            if o.save_workspace {
                save_workspace_snapshot(&root_path, card_path, &m, None, "HybridNew", mh(o))?;
            }
            return Ok(());
        }
        let pt = toys::eval_hypo_test(&m, r_pt, &opts)?;
        let (metric, metric_err) = pt.metric(rule);
        println!("\n -- HybridNew -- ");
        println!(
            "{} = {}: {} = {} +/- {}  (CLs = {} +/- {}, CLs+b = {} +/- {}, CLb = {} +/- {})",
            m.poi,
            g(r_pt, 6),
            rule.as_str(),
            g(metric, 5),
            g(metric_err, 4),
            g(pt.cls, 5),
            g(pt.cls_err, 4),
            g(pt.clsb, 5),
            g(pt.clsb_err, 4),
            g(pt.clb, 5),
            g(pt.clb_err, 4)
        );
        let mut grid = HybridNewGrid::new(test_stat, toy_mode);
        grid.insert(pt);
        let tree = finalize_limit_tree(limit_tree(&[(metric, metric_err, i_toy, -1.0)], mh(o), o.seed), &m, o, None)?;
        write_result(&root_path, tree)?;
        toys::save_grid(&grid, &grid_companion_path(&root_path))?;
        if let Some(out_grid) = &o.save_grid {
            toys::save_grid(&grid, Path::new(out_grid))?;
        }
        if o.save_workspace {
            let best_fit = fit(&m, &[], None, &crate::quiet).ok();
            save_workspace_snapshot(&root_path, card_path, &m, best_fit.as_ref(), "HybridNew", mh(o))?;
        }
        return Ok(());
    }

    // 3. Adaptive upper-limit search: strictly blinded when `--expectedFromGrid` is set (`REV-UX-04`).
    if let Some(q) = o.expected_from_grid {
        let res = hybrid_new_expected_search(&m, &opts, &[q], &combine_warn_log)?;
        println!("\n -- HybridNew -- ");
        let mut rows = Vec::new();
        for &(qf, lim, err) in &res.expected {
            println!(
                "Expected {:4.1}%: {} < {} +/- {} @ {:.1}% CL",
                qf * 100.0,
                m.poi,
                g(lim, 6),
                g(err, 5),
                100.0 * o.cl
            );
            rows.push((lim, err, i_toy, qf as f32));
        }
        let tree = finalize_limit_tree(limit_tree(&rows, mh(o), o.seed), &m, o, None)?;
        write_result(&root_path, tree)?;
        toys::save_grid(&res.grid, &grid_companion_path(&root_path))?;
        if let Some(out_grid) = &o.save_grid {
            toys::save_grid(&res.grid, Path::new(out_grid))?;
        }
        if o.save_workspace {
            save_workspace_snapshot(&root_path, card_path, &m, None, "HybridNew", mh(o))?;
        }
        return Ok(());
    }

    let res = toys::hybrid_new_limit(&m, &opts, &combine_warn_log)?;
    println!("\n -- HybridNew -- ");
    println!(
        "Limit: {} < {} +/- {} @ {:.1}% CL",
        m.poi,
        g(res.observed, 6),
        g(res.observed_err, 5),
        100.0 * o.cl
    );
    let rows = vec![(res.observed, res.observed_err, i_toy, -1.0)];
    let tree = finalize_limit_tree(limit_tree(&rows, mh(o), o.seed), &m, o, None)?;
    write_result(&root_path, tree)?;
    toys::save_grid(&res.grid, &grid_companion_path(&root_path))?;
    if let Some(out_grid) = &o.save_grid {
        toys::save_grid(&res.grid, Path::new(out_grid))?;
    }
    if o.save_workspace {
        let best_fit = fit(&m, &[], None, &crate::quiet).ok();
        save_workspace_snapshot(&root_path, card_path, &m, best_fit.as_ref(), "HybridNew", mh(o))?;
    }
    Ok(())
}

fn feldman_cousins(model: &Model, o: &Options, card_path: &str) -> Result<(), String> {
    if !(o.cl > 0.0 && o.cl < 1.0) {
        return Err(format!("--cl {}: a confidence interval requires a confidence level above 0 and below 1", g(o.cl, 6)));
    }
    let mut m = model.clone();
    with_r_range(&mut m, o);
    let toy_mode = resolve_toy_mode(o, ToyMode::Frequentist);
    let toys_per_point = o
        .toys_h
        .or_else(|| (o.toys > 0 && o.toys_file.is_none()).then_some(o.toys as usize))
        .unwrap_or(500);
    let (r_min, r_max) = m.bounds[m.primary_poi()];
    let r_min = if r_min.is_finite() { r_min } else { 0.0 };
    let r_max = if r_max.is_finite() { r_max } else { 5.0 };
    let points = if o.points_given { o.points } else { 21 };

    let opts = FeldmanCousinsOptions {
        cl: o.cl,
        toys_per_point,
        toy_mode,
        seed: o.seed as u64,
        points,
        r_min,
        r_max,
    };

    let root_path = file_name(o, "FeldmanCousins");
    let i_toy = if let Some(k) = o.pick_toy {
        k as i32
    } else if o.toys == -1 && o.toys_file.is_none() {
        -1
    } else if o.toys_file.is_some() {
        1
    } else {
        0
    };

    if let Some(r_pt) = o.single_point {
        let pt = toys::feldman_cousins_point(&m, &[(m.poi.clone(), r_pt)], &opts)?;
        println!("\n -- FeldmanCousins -- ");
        println!(
            "{} = {}: q_obs = {}, q_crit = {}, p-value = {} +/- {} ({})",
            m.poi,
            g(r_pt, 6),
            g(pt.q_obs, 5),
            g(pt.q_crit, 5),
            g(pt.p_value, 5),
            g(pt.p_value_err, 4),
            if pt.in_belt { "accepted" } else { "excluded" }
        );
        let mut tree = limit_tree(&[(pt.p_value, pt.p_value_err, i_toy, -1.0)], mh(o), o.seed);
        tree.columns.push((m.poi.clone(), Column::F32(vec![r_pt as f32])));
        tree = finalize_limit_tree(tree, &m, o, None)?;
        write_result(&root_path, tree)?;
        if o.save_workspace {
            let best_fit = fit(&m, &[], None, &crate::quiet).ok();
            save_workspace_snapshot(&root_path, card_path, &m, best_fit.as_ref(), "FeldmanCousins", mh(o))?;
        }
        return Ok(());
    }

    let res = toys::feldman_cousins_1d(&m, &opts, &crate::quiet)?;
    println!("\n -- FeldmanCousins -- ");
    println!(
        "{} < {} < {} @ {:.1}% CL  (+/- {}, +/- {})",
        g(res.lower, 6),
        m.poi,
        g(res.upper, 6),
        100.0 * res.cl,
        g(res.lower_err, 5),
        g(res.upper_err, 5)
    );
    let rows = vec![
        (res.lower, res.lower_err, i_toy, -1.0f32),
        (res.upper, res.upper_err, i_toy, -1.0f32),
    ];
    let tree = finalize_limit_tree(limit_tree(&rows, mh(o), o.seed), &m, o, None)?;
    write_result(&root_path, tree)?;
    if o.save_workspace {
        let best_fit = fit(&m, &[], None, &crate::quiet).ok();
        save_workspace_snapshot(&root_path, card_path, &m, best_fit.as_ref(), "FeldmanCousins", mh(o))?;
    }
    Ok(())
}

fn generate_only(model: &Model, o: &Options, card_path: &str) -> Result<(), String> {
    let mut m = model.clone();
    with_r_range(&mut m, o);
    let r = generated_signal(&m, o);
    let root_path = file_name(o, "GenerateOnly");
    let toys_path = toys_companion_path(&root_path);

    let (generated, rows) = if o.toys == -1 {
        // `dataset()` already replaced `m` with the requested Asimov dataset.
        let toy = ToyDataset {
            seed: o.seed as u64,
            index: 0,
            n_obs: m.n_obs.clone(),
            gobs: m.gobs.clone(),
            bb_gobs: m.bb_gobs.clone(),
            signal_strength: r,
        };
        (vec![toy], vec![(r, 0.0, -1, -1.0f32)])
    } else if o.toys > 0 {
        let mode = resolve_toy_mode(o, ToyMode::PriorPredictive);
        let generated = toys::generate_toys(&m, o.toys as usize, r, mode, o.seed as u64)?;
        let rows: Vec<(f64, f64, i32, f32)> = (0..generated.len())
            .map(|i| (r, 0.0, i as i32 + 1, -1.0f32))
            .collect();
        (generated, rows)
    } else {
        return Err("GenerateOnly requires -t N (N > 0, or -t -1 for Asimov)".into());
    };

    println!("\n --- GenerateOnly --- ");
    println!(
        "Generated {} toy(s) at {} = {} (seed = {})",
        generated.len(),
        m.poi,
        g(r, 6),
        o.seed
    );
    let tree = finalize_limit_tree(limit_tree(&rows, mh(o), o.seed), &m, o, None)?;
    write_result(&root_path, tree)?;
    toys::save_toys(&generated, &toys_path)?;
    println!("Saved toys to {}", toys_path.display());
    if o.save_workspace {
        save_workspace_snapshot(&root_path, card_path, &m, None, "GenerateOnly", mh(o))?;
    }
    Ok(())
}

fn parse_prior_kind(raw: &str) -> Result<PriorKind, String> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "" | "flat" | "uniform" => Ok(PriorKind::Flat),
        "jeffreys" => Ok(PriorKind::Jeffreys),
        "log-uniform" | "log_uniform" | "loguniform" | "1/r" => Ok(PriorKind::LogUniform),
        other => Err(format!(
            "--prior {other}: expected flat, jeffreys, or log-uniform"
        )),
    }
}

fn parse_proposal_kind(raw: &str) -> Result<ProposalKind, String> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "" | "hmc" | "preconditioned-hmc" | "preconditioned_hmc" => {
            Ok(ProposalKind::PreconditionedHmc)
        }
        "ortho" | "mh" | "metropolis" | "metropolis-hastings" | "metropolis_hastings" => {
            Ok(ProposalKind::MetropolisHastings)
        }
        other => Err(format!(
            "--proposal {other}: expected ortho, mh, or hmc"
        )),
    }
}

fn parse_ccc_group_spec(raw: &str) -> Result<(String, String), String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err("--group: group specification must not be empty".into());
    }
    if let Some((name, pat)) = trimmed.split_once('=') {
        let name = name.trim();
        let pat = pat.trim();
        if name.is_empty() || pat.is_empty() {
            return Err(format!("--group {raw}: expected NAME=PATTERN or PATTERN"));
        }
        Ok((name.to_string(), pat.to_string()))
    } else {
        Ok((trimmed.to_string(), trimmed.to_string()))
    }
}

fn effective_poi_bounds(model: &Model, default_lo: f64, default_hi: f64) -> (f64, f64) {
    let (lo, hi) = model.bounds[model.primary_poi()];
    let r_min = if lo.is_finite() { lo } else { default_lo };
    let r_max = if hi.is_finite() { hi } else { default_hi };
    (r_min, r_max)
}

/// Companion chain diagnostics JSON path for `MarkovChainMC --saveChain`.
fn chains_companion_path(root_path: &Path) -> PathBuf {
    PathBuf::from(format!("{}.chains.json", root_path.display()))
}

fn bayesian_simple_method(model: &Model, o: &Options, card_path: &str) -> Result<(), String> {
    if !(o.cl > 0.0 && o.cl < 1.0) {
        return Err(format!(
            "--cl {}: a credible limit requires a confidence level above 0 and below 1",
            g(o.cl, 6)
        ));
    }
    let prior = parse_prior_kind(&o.prior)?;
    let (r_min, r_max) = effective_poi_bounds(model, 0.0, 20.0);
    let opts = BayesianOptions {
        cl: o.cl,
        r_min,
        r_max,
        prior,
        interval: IntervalKind::UpperLimit,
        ..BayesianOptions::default()
    };
    let res = bayesian::bayesian_simple(model, &opts, &crate::quiet)?;
    println!("\n -- BayesianSimple ( {} ) --", res.prior.as_str());
    println!(
        "Limit: {} < {} @ {:.1}% CL",
        res.poi,
        g(res.upper, 6),
        100.0 * res.cl
    );
    println!(
        "Posterior summary: mean = {}, median = {}, mode = {}, std = {}",
        g(res.posterior_mean, 6),
        g(res.posterior_median, 6),
        g(res.posterior_mode, 6),
        g(res.posterior_std, 6)
    );
    let toy = active_i_toy(o);
    let root_path = file_name(o, "BayesianSimple");
    let tree = finalize_limit_tree(limit_tree(&[(res.upper, 0.0, toy, -1.0)], mh(o), o.seed), model, o, None)?;
    write_result(&root_path, tree)?;
    if o.save_workspace {
        let best_fit = fit(model, &[], None, &crate::quiet).ok();
        save_workspace_snapshot(&root_path, card_path, model, best_fit.as_ref(), "BayesianSimple", mh(o))?;
    }
    Ok(())
}

fn bayesian_toy_mc_method(model: &Model, o: &Options, card_path: &str) -> Result<(), String> {
    if !(o.cl > 0.0 && o.cl < 1.0) {
        return Err(format!(
            "--cl {}: a credible limit requires a confidence level above 0 and below 1",
            g(o.cl, 6)
        ));
    }
    let prior = parse_prior_kind(&o.prior)?;
    let (r_min, r_max) = effective_poi_bounds(model, 0.0, 20.0);
    let defaults = BayesianOptions::default();
    let n_toys = if o.toys > 0 && o.toys_file.is_none() {
        o.toys as usize
    } else {
        defaults.n_toys
    };
    let n_tries = o.tries.unwrap_or(defaults.n_tries);
    let opts = BayesianOptions {
        cl: o.cl,
        r_min,
        r_max,
        prior,
        interval: IntervalKind::UpperLimit,
        n_toys,
        n_tries,
        seed: o.seed as u64,
        ..defaults
    };
    let res = bayesian::bayesian_toy_mc(model, &opts, &crate::quiet)?;
    println!("\n -- BayesianToyMC ( {} ) --", res.prior.as_str());
    println!(
        "Limit: {} < {} +/- {} @ {:.1}% CL",
        res.poi,
        g(res.upper, 6),
        g(res.limit_err, 5),
        100.0 * res.cl
    );
    println!(
        "Posterior summary: mean = {}, median = {}, std = {} ({} toys, {} tries)",
        g(res.posterior_mean, 6),
        g(res.posterior_median, 6),
        g(res.posterior_std, 6),
        opts.n_toys,
        opts.n_tries
    );
    let toy = active_i_toy(o);
    let root_path = file_name(o, "BayesianToyMC");
    let tree = finalize_limit_tree(
        limit_tree(&[(res.upper, res.limit_err, toy, -1.0)], mh(o), o.seed),
        model,
        o,
        None,
    )?;
    write_result(&root_path, tree)?;
    if o.save_workspace {
        let best_fit = fit(model, &[], None, &crate::quiet).ok();
        save_workspace_snapshot(&root_path, card_path, model, best_fit.as_ref(), "BayesianToyMC", mh(o))?;
    }
    Ok(())
}

fn markov_chain_mc_method(model: &Model, o: &Options, card_path: &str) -> Result<(), String> {
    if !(o.cl > 0.0 && o.cl < 1.0) {
        return Err(format!(
            "--cl {}: a credible limit requires a confidence level above 0 and below 1",
            g(o.cl, 6)
        ));
    }
    let prior = parse_prior_kind(&o.prior)?;
    let proposal = parse_proposal_kind(&o.proposal)?;
    let (r_min, r_max) = effective_poi_bounds(model, 0.0, 20.0);
    let defaults = McmcOptions::default();
    let opts = McmcOptions {
        cl: o.cl,
        r_min,
        r_max,
        prior,
        interval: IntervalKind::UpperLimit,
        proposal,
        n_chains: o.tries.unwrap_or(defaults.n_chains),
        n_samples: o.iterations.unwrap_or(defaults.n_samples),
        burn_in: o.burn_in_steps.unwrap_or(defaults.burn_in),
        seed: o.seed as u64,
        ..defaults
    };
    let res = bayesian::markov_chain_mc(model, &opts, &crate::quiet)?;
    println!(
        "\n -- MarkovChainMC ( {}, {} ) --",
        res.proposal.as_str(),
        res.prior.as_str()
    );
    println!(
        "Limit: {} < {} @ {:.1}% CL",
        res.poi,
        g(res.upper, 6),
        100.0 * res.cl
    );
    println!(
        "Posterior summary: mean = {}, median = {}, std = {} (split-Rhat = {}, ESS = {}, accept = {:.3})",
        g(res.posterior_mean, 6),
        g(res.posterior_median, 6),
        g(res.posterior_std, 6),
        g(res.split_rhat, 5),
        g(res.ess, 5),
        res.acceptance_rate
    );
    let toy = active_i_toy(o);
    let root_path = file_name(o, "MarkovChainMC");
    let tree = finalize_limit_tree(
        limit_tree(&[(res.upper, 0.0, toy, -1.0)], mh(o), o.seed),
        model,
        o,
        None,
    )?;
    write_result(&root_path, tree)?;
    if o.save_chain {
        let chains_path = chains_companion_path(&root_path);
        let text = serde_json::to_string_pretty(&res.debug_chains_json())
            .map_err(|e| format!("{}: {e}", chains_path.display()))?;
        std::fs::write(&chains_path, text + "\n")
            .map_err(|e| format!("{}: {e}", chains_path.display()))?;
        println!("Saved MCMC chains to {}", chains_path.display());
    }
    if o.save_workspace {
        let best_fit = fit(model, &[], None, &crate::quiet).ok();
        save_workspace_snapshot(&root_path, card_path, model, best_fit.as_ref(), "MarkovChainMC", mh(o))?;
    }
    Ok(())
}

fn channel_compatibility_check_method(model: &Model, o: &Options, card_path: &str) -> Result<(), String> {
    let groups: Vec<(String, String)> = o
        .ccc_groups
        .iter()
        .map(|s| parse_ccc_group_spec(s))
        .collect::<Result<Vec<_>, _>>()?;
    let poi_idx = model.primary_poi();
    let poi_range_explicit = o.r_min.is_some()
        || o.ranges
            .iter()
            .any(|(k, _, _)| k == &model.poi || k.contains('*') || k.starts_with("rgx{"));
    let (lo, hi) = model.bounds[poi_idx];
    let r_min = if poi_range_explicit && lo.is_finite() {
        lo
    } else {
        -20.0
    };
    let r_max = if hi.is_finite() { hi } else { 20.0 };
    let opts = CccOptions {
        groups,
        r_min,
        r_max,
        fixed_signal_strength: o.fixed_signal,
        ..CccOptions::default()
    };
    let res = ccc::channel_compatibility_check(model, &opts, &combine_warn_log)?;
    check_fit_quality("ChannelCompatibilityCheck", &res.nominal_fit, Some(model), false)?;
    println!("\n{}", res.summary_table());
    let toy = active_i_toy(o);
    let root_path = file_name(o, "ChannelCompatibilityCheck");
    let tree = finalize_limit_tree(
        limit_tree(&[(res.chi2, 0.0, toy, -1.0)], mh(o), o.seed),
        model,
        o,
        Some(&res.nominal_fit),
    )?;
    write_result(&root_path, tree)?;
    if o.save_workspace {
        save_workspace_snapshot(
            &root_path,
            card_path,
            model,
            Some(&res.nominal_fit),
            "ChannelCompatibilityCheck",
            mh(o),
        )?;
    }
    Ok(())
}

/// What stops Combine where its method reads its own options, once the names of the minimisers are checked ("Error
/// when configuring the algorithm"): a `--run` that AsymptoticLimits does not have, an `--algo` that MultiDimFit or
/// GoodnessOfFit does not have (GoodnessOfFit has none of its own, and stops without one). An algorithm that Combine
/// has and this tool does not (`--algo grid3x3`) is refused where the method runs.
fn unknown_to_the_method(o: &Options) -> Option<String> {
    let algo = o.algo.as_str();
    match o.method.as_str() {
        "AsymptoticLimits" => {
            if !matches!(o.run.as_str(), "both" | "observed" | "blind" | "expected") {
                return Some(format!("--run {}: expected both, observed, expected or blind", o.run));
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
        "GoodnessOfFit" if !is_valid_gof_algo(algo) => {
            Some(format!("GoodnessOfFit --algo {algo:?}: Combine has saturated, KS and AD"))
        }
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

// ============================================================================
// Wave 3 Parametric / Unbinned / RooMultiPdf & Wave 4 Binned JSON Detection
// ============================================================================

/// Classification of a binned JSON workspace file (`pyhf` v1.0.0 or binned HS3 v0.2).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BinnedJsonKind {
    Pyhf,
    BinnedHs3,
}

/// Detect whether `path` is a binned `pyhf` JSON workspace (top-level `"channels"` + `"observations"`)
/// or a binned HS3 `v0.2` JSON workspace (`"histfactory_dist"` without parametric PDFs).
pub fn detect_binned_json(path: &Path) -> Option<BinnedJsonKind> {
    let s = path.to_string_lossy();
    if s.ends_with(".snapshot.json") {
        return None;
    }
    let ext_ok = path
        .extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| matches!(e.to_ascii_lowercase().as_str(), "json" | "hs3"));
    if !ext_ok {
        return None;
    }
    let text = std::fs::read_to_string(path).ok()?;
    let val: serde_json::Value = serde_json::from_str(&text).ok()?;
    let obj = val.as_object()?;
    if obj.get("channels").and_then(serde_json::Value::as_array).is_some()
        && obj.get("observations").and_then(serde_json::Value::as_array).is_some()
    {
        return Some(BinnedJsonKind::Pyhf);
    }
    if let Some(dists) = obj.get("distributions").and_then(serde_json::Value::as_array) {
        let has_histfactory = dists
            .iter()
            .any(|d| d.get("type").and_then(serde_json::Value::as_str) == Some("histfactory_dist"));
        if has_histfactory {
            let has_parametric = dists.iter().any(|d| {
                let t = d.get("type").and_then(serde_json::Value::as_str).unwrap_or("");
                !matches!(
                    t,
                    "histfactory_dist"
                        | "gaussian_dist"
                        | "normal_dist"
                        | "poisson_dist"
                        | "lognormal_dist"
                        | "gamma_dist"
                        | "uniform_dist"
                        | "bifurcated_gaussian_dist"
                )
            });
            if !has_parametric {
                return Some(BinnedJsonKind::BinnedHs3);
            }
        }
    }
    None
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum InputKind {
    Binned,
    BinnedJson(BinnedJsonKind),
    Workspace,
    ParametricDatacard,
}

fn is_workspace_shapes_line_cli(line: &crate::datacard::ShapesLine) -> bool {
    if line.file == "FAKE" {
        return false;
    }
    if line.histogram.contains(':') {
        return true;
    }
    let lower = line.file.to_ascii_lowercase();
    lower.ends_with(".toml") || lower.ends_with(".json") || lower.ends_with(".hs3")
}

/// Returns `true` when `path` is a Wave 3 parametric workspace (`.root`, `.toml`, parametric `.json`/`.hs3`,
/// or ROOT magic bytes) or a parametric/hybrid CMS Combine datacard referencing workspace shapes or
/// `discrete` parameters. Standard binned `.txt` datacards and binned `pyhf`/HS3 JSON workspaces return `false`.
pub fn is_workspace_or_parametric_path(path: &Path) -> bool {
    let s = path.to_string_lossy();
    if s.ends_with(".snapshot.json") {
        return false;
    }
    if detect_binned_json(path).is_some() {
        return false;
    }
    if let Some(ext) = path.extension().and_then(|e| e.to_str()) {
        if matches!(
            ext.to_ascii_lowercase().as_str(),
            "root" | "toml" | "json" | "hs3"
        ) {
            return true;
        }
    }
    let Ok(raw) = std::fs::read(path) else {
        return false;
    };
    if raw.starts_with(b"root") {
        return true;
    }
    let Ok(text) = String::from_utf8(raw) else {
        return false;
    };
    let Ok(card) = crate::datacard::parse(&s, &text) else {
        return false;
    };
    !card.discretes.is_empty() || card.shapes.iter().any(is_workspace_shapes_line_cli)
}

fn classify_input(o: &Options) -> InputKind {
    let path = Path::new(&o.card);
    if o.card.ends_with(".snapshot.json") {
        return InputKind::Binned;
    }
    if o.card.ends_with(".root") {
        if snapshot_companion_path(path).exists() {
            return InputKind::Binned;
        }
        return InputKind::Workspace;
    }
    if let Some(kind) = detect_binned_json(path) {
        return InputKind::BinnedJson(kind);
    }
    if let Some(ext) = path.extension().and_then(|e| e.to_str()) {
        if matches!(ext.to_ascii_lowercase().as_str(), "toml" | "json" | "hs3") {
            return InputKind::Workspace;
        }
    }
    let Ok(raw) = std::fs::read(path) else {
        return InputKind::Binned;
    };
    if raw.starts_with(b"root") {
        return InputKind::Workspace;
    }
    let Ok(text) = String::from_utf8(raw) else {
        return InputKind::Binned;
    };
    let substituted = if o.keyword_values.is_empty() {
        text
    } else {
        substitute_keywords(&text, &o.keyword_values)
    };
    let Ok(card) = crate::datacard::parse(&o.card, &substituted) else {
        return InputKind::Binned;
    };
    if !card.discretes.is_empty() || card.shapes.iter().any(is_workspace_shapes_line_cli) {
        InputKind::ParametricDatacard
    } else {
        InputKind::Binned
    }
}

/// Ensure a compiled [`ParametricModel`] has at least one POI defined when a standalone workspace
/// (such as a bare RooFit workspace without `ModelConfig` or `"r"`) leaves `model.pois` empty.
pub fn ensure_primary_poi(model: &mut ParametricModel) {
    if !model.pois.is_empty() {
        return;
    }
    for cand in ["r", "mu", "nsig", "n_sig", "N_sig"] {
        if let Some(idx) = model.index(cand) {
            if !model.constant.contains(&idx) {
                model.pois.push(idx);
                return;
            }
        }
    }
    for ch in &model.channels {
        let comps = match ch {
            ParametricChannel::Unbinned { components, .. }
            | ParametricChannel::BinnedParametric { components, .. } => components.as_slice(),
            ParametricChannel::BinnedTemplate { .. } => &[],
        };
        for comp in comps {
            if comp.is_signal {
                let mut refs = Vec::new();
                comp.yield_ref.collect_params(&mut refs);
                for idx in refs {
                    if !model.constant.contains(&idx) {
                        model.pois.push(idx);
                        return;
                    }
                }
            }
        }
    }
    if let Some(idx) = (0..model.names.len()).find(|k| !model.constant.contains(k)) {
        model.pois.push(idx);
    } else if !model.names.is_empty() {
        model.pois.push(0);
    }
}

/// Returns `true` when `dm` has at least one floating `RooMultiPdf` slot with multiple candidates.
pub fn has_floating_discrete(dm: &DiscreteModel) -> bool {
    dm.slots
        .iter()
        .any(|s| s.frozen_index.is_none() && s.candidates.len() > 1)
}

/// Materialize a single locked (or slot-free) [`ParametricModel`] with all inactive candidate
/// parameters added to `model.constant`.
pub fn materialize_locked(dm: &DiscreteModel) -> Result<ParametricModel, String> {
    if dm.slots.is_empty() {
        return Ok(dm.base.clone());
    }
    let combo = dm.default_combo();
    let (mut mat, inactive_fixed, _) = dm.materialize(&combo)?;
    for (name, val) in inactive_fixed {
        if let Some(idx) = mat.index(&name) {
            mat.initial[idx] = val;
            if !mat.constant.contains(&idx) {
                mat.constant.push(idx);
            }
        }
    }
    Ok(mat)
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

fn match_wave3_names(names: &[String], token: &str) -> Result<(Vec<usize>, bool), String> {
    if token == "all" {
        return Ok(((0..names.len()).collect(), true));
    }
    if let Some(pat) = unwrap_selector_braced(token, "rgx")?
        .or(unwrap_selector_braced(token, "var")?)
    {
        let anchored = format!("^(?:{pat})$");
        let re = regex::Regex::new(&anchored)
            .map_err(|e| format!("invalid regex '{pat}': {e}"))?;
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

fn apply_wave3_combine_options(
    dm: &mut DiscreteModel,
    o: &Options,
    unique_redefined: &[String],
) -> Result<(), String> {
    // 1. Ensure redefined POIs are active & unfrozen.
    if !unique_redefined.is_empty() {
        for &p_idx in &dm.base.pois {
            dm.base.constant.retain(|&c| c != p_idx);
        }
    }

    let poi_idx = dm.base.primary_poi()?;
    let poi_name = dm.base.names[poi_idx].clone();

    // 2. Apply `--rMin` / `--rMax` to primary POI.
    if o.r_min.is_some() || o.r_max.is_some() {
        let lo = o.r_min.unwrap_or(dm.base.bounds[poi_idx].0);
        let hi = o.r_max.unwrap_or(dm.base.bounds[poi_idx].1);
        if lo > hi {
            return Err(format!(
                "invalid POI range [{}, {}] for '{poi_name}'",
                g(lo, 6),
                g(hi, 6)
            ));
        }
        dm.base.bounds[poi_idx] = (lo, hi);
        dm.base.initial[poi_idx] = dm.base.initial[poi_idx].clamp(lo, hi);
    }

    let slot_names: Vec<String> = dm.slots.iter().map(|s| s.index_name.clone()).collect();

    // 3. Apply `--setParameterRanges`.
    for (sel, lo, hi) in &o.ranges {
        let (cont_hits, is_pat) = match_wave3_names(&dm.base.names, sel)?;
        let (slot_hits, _) = match_wave3_names(&slot_names, sel)?;
        if !is_pat && cont_hits.is_empty() && slot_hits.is_empty() {
            return Err(format!("--setParameterRanges: no parameter {sel}"));
        }
        for idx in cont_hits {
            dm.base.bounds[idx] = (*lo, *hi);
            dm.base.initial[idx] = dm.base.initial[idx].clamp(*lo, *hi);
        }
    }

    // 4. Apply `--setParameters` (channel masks, discrete indices, and continuous params with PR #1209 bounds check).
    for (sel, val) in &o.set {
        let is_regex = sel.starts_with("rgx{") || sel.starts_with("var{");
        if !is_regex
            && sel.starts_with("mask_")
            && dm.base.index(sel).is_none()
            && !slot_names.iter().any(|s| s == sel)
        {
            let target = sel.strip_prefix("mask_").unwrap_or(sel);
            let mask_val = *val != 0.0;
            let mut matched_ch = false;
            for ch in &mut dm.base.channels {
                if ch.name() == target || crate::datacard::matches(target, ch.name()) {
                    ch.set_masked(mask_val);
                    matched_ch = true;
                }
            }
            if matched_ch || o.channel_masks {
                continue;
            }
        }

        let (slot_hits, is_slot_pat) = match_wave3_names(&slot_names, sel)?;
        for s_idx in &slot_hits {
            if *val < -1e-9 || (*val - val.round()).abs() > 1e-6 {
                return Err(format!(
                    "--setParameters {sel}={}: discrete index must be a non-negative integer",
                    g(*val, 6)
                ));
            }
            let cand_idx = val.round() as usize;
            let n_cand = dm.slots[*s_idx].candidates.len();
            if cand_idx >= n_cand {
                return Err(format!(
                    "--setParameters {}={cand_idx}: out of range (has {n_cand} candidates)",
                    dm.slots[*s_idx].index_name
                ));
            }
            dm.slots[*s_idx].default_index = cand_idx;
            if let Some(entry) = dm.base.discrete_indices.get_mut(*s_idx) {
                entry.1 = cand_idx;
            }
        }

        let (cont_hits, is_pat) = match_wave3_names(&dm.base.names, sel)?;
        if !is_pat && !is_slot_pat && cont_hits.is_empty() && slot_hits.is_empty() {
            return Err(format!("--setParameters: no parameter {sel}"));
        }
        for idx in cont_hits {
            let (lo, hi) = dm.base.bounds[idx];
            if *val < lo - 1e-12 || *val > hi + 1e-12 {
                return Err(format!(
                    "--setParameters {}={}: value is outside range [{}, {}]",
                    dm.base.names[idx],
                    g(*val, 6),
                    g(lo, 6),
                    g(hi, 6)
                ));
            }
            dm.base.initial[idx] = val.clamp(lo, hi);
        }
    }

    // 5. Apply `--floatAllNuisances` and `--floatParameters`.
    if o.float_all_nuisances {
        for c in &dm.base.constraints {
            dm.base.constant.retain(|&k| k != c.index);
        }
        for slot in &mut dm.slots {
            slot.frozen_index = None;
        }
    }
    for expr in &o.float_parameters {
        for raw in split_top_level(expr, ',')? {
            let token = raw.trim();
            if token.is_empty() {
                continue;
            }
            let (slot_hits, is_slot_pat) = match_wave3_names(&slot_names, token)?;
            for s_idx in &slot_hits {
                let sname = dm.slots[*s_idx].index_name.clone();
                dm.unlock_index(&sname)?;
            }
            let (cont_hits, is_pat) = match_wave3_names(&dm.base.names, token)?;
            if !is_pat && !is_slot_pat && cont_hits.is_empty() && slot_hits.is_empty() {
                return Err(format!("--floatParameters: no parameter {token}"));
            }
            for idx in cont_hits {
                dm.base.constant.retain(|&k| k != idx);
            }
        }
    }

    // Snapshot construction-time effective and free-shape candidate parameter counts before
    // `--freezeParameters` for Quirk Q007 (`RooMultiPdf` discrete-profiling penalty count).
    let q007_pre_freeze_counts: Vec<Vec<(f64, usize)>> = if !dm.slots.is_empty() && !o.freeze.is_empty() {
        let mut const_before = vec![false; dm.base.names.len()];
        for &c in &dm.base.constant {
            if c < const_before.len() {
                const_before[c] = true;
            }
        }
        dm.slots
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
            .collect()
    } else {
        Vec::new()
    };

    // 6. Apply `--freezeParameters` (supporting discrete index locking AND `allConstrainedNuisances`
    //    keeping discrete indices floating!).
    for token in &o.freeze {
        if token == "allConstrainedNuisances" {
            let constrained = dm.freeze_constrained_nuisances_keeping_discrete();
            for (name, _default_val) in constrained {
                if let Some(idx) = dm.base.index(&name) {
                    if !dm.base.constant.contains(&idx) {
                        dm.base.constant.push(idx);
                    }
                }
            }
            continue;
        }
        if token == "all" {
            for idx in 0..dm.base.names.len() {
                if !dm.base.pois.contains(&idx) && !dm.base.constant.contains(&idx) {
                    dm.base.constant.push(idx);
                }
            }
            continue;
        }
        let (slot_hits, is_slot_pat) = match_wave3_names(&slot_names, token)?;
        for s_idx in &slot_hits {
            let sname = dm.slots[*s_idx].index_name.clone();
            let chosen = dm.slots[*s_idx].default_index;
            dm.lock_index(&sname, chosen)?;
        }
        let (cont_hits, is_pat) = match_wave3_names(&dm.base.names, token)?;
        if !is_pat && !is_slot_pat && cont_hits.is_empty() && slot_hits.is_empty() {
            return Err(format!("--freezeParameters: no parameter {token}"));
        }
        for idx in cont_hits {
            if !dm.base.constant.contains(&idx) {
                dm.base.constant.push(idx);
            }
        }
    }

    // Quirk Q007: check if fit-time `--freezeParameters` froze shape parameter(s) inside any
    // `RooMultiPdf` candidate. Combine (`CachingMultiPdf.cc:31-35`) retains construction-time
    // parameter counts in the 0.5*N penalty (`strict`), whereas `--quirks safe` uses fit-time
    // active free counts and reports the discrepancy.
    if !q007_pre_freeze_counts.is_empty() {
        let mut const_after = vec![false; dm.base.names.len()];
        for &c in &dm.base.constant {
            if c < const_after.len() {
                const_after[c] = true;
            }
        }
        let mut affected = false;
        let mut reduced_total = 0usize;
        for (s_idx, slot) in dm.slots.iter_mut().enumerate() {
            for (c_idx, cand) in slot.candidates.iter_mut().enumerate() {
                let (eff_before, free_before) = q007_pre_freeze_counts[s_idx][c_idx];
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

    // 7. Primary POI freeze rule matching Combine.
    if dm.base.constant.contains(&poi_idx) {
        if o.method == "MultiDimFit" {
            return Err(format!(
                "MultiDimFit with --freezeParameters {poi_name}: not supported yet"
            ));
        }
        dm.base.constant.retain(|&c| c != poi_idx);
    }

    let (lo, hi) = dm.base.bounds[poi_idx];
    if lo == hi {
        return Err(format!(
            "{poi_name}'s range holds one value, {}: there is nothing to fit or to scan",
            g(lo, 6)
        ));
    }
    Ok(())
}

fn wave3_generated_signal(dm: &DiscreteModel, o: &Options) -> Result<f64, String> {
    let poi_idx = dm.base.primary_poi()?;
    let poi_name = &dm.base.names[poi_idx];
    let set = o
        .set
        .iter()
        .rev()
        .find(|(k, _)| k == poi_name)
        .map(|(_, v)| *v);
    let asked = o.expect_signal.or(set).unwrap_or(0.0);
    let (lo, hi) = dm.base.bounds[poi_idx];
    let r = asked.clamp(lo, hi);
    if r as f32 != asked as f32 {
        eprintln!(
            "combine: a signal strength of {} is outside {poi_name}'s range, {} to {}: the dataset is generated at {poi_name} = {}",
            g(asked, 6),
            g(lo, 6),
            g(hi, 6),
            g(r, 6)
        );
    }
    Ok(r)
}

fn prepare_wave3_dataset(dm: &DiscreteModel, o: &Options) -> Result<DiscreteModel, String> {
    if o.toys == 0 || o.method == "GenerateOnly" {
        return Ok(dm.clone());
    }
    if o.toys == -1 {
        let r_gen = wave3_generated_signal(dm, o)?;
        let poi_name = dm.base.primary_poi_name()?.to_string();
        if o.toys_frequentist && !o.bypass_frequentist_fit {
            let fast_opts = ParametricFitOptions {
                compute_covariance: false,
                ..ParametricFitOptions::default()
            };
            if has_floating_discrete(dm) {
                let cond = discrete::fit_discrete_with(
                    dm,
                    &[(poi_name, r_gen)],
                    None,
                    &fast_opts,
                    EnvelopeStrategy::Auto,
                    &crate::quiet,
                )?;
                return dm.with_asimov_from(&cond.best_combo, &cond.best_fit.point);
            }
            let mat = materialize_locked(dm)?;
            let cond = parametric::fit_parametric_with(
                &mat,
                &[(poi_name, r_gen)],
                None,
                &fast_opts,
                &crate::quiet,
            )?;
            let def = dm.default_combo();
            return dm.with_asimov_from(&def, &cond.point);
        }
        let nom = dm.base.nominal(r_gen);
        let def = dm.default_combo();
        return dm.with_asimov_from(&def, &nom);
    }
    Err(format!("{} with -t {}: not supported yet", o.method, o.toys))
}

/// Endpoints `(value, winning_combo)` for a 1D discrete-profiled likelihood interval.
type DiscreteInterval = ((f64, Vec<usize>), (f64, Vec<usize>));

/// Find exact 1D discrete-profiled crossings (`penalized_nll(x) - best_pen_nll = target_dnll`)
/// on both sides of `best`, returning `((lo_x, lo_combo), (hi_x, hi_combo))`.
fn discrete_poi_interval(
    dm: &DiscreteModel,
    poi_name: &str,
    best: &DiscreteFitResult,
    target_dnll: f64,
    strategy: EnvelopeStrategy,
) -> Result<DiscreteInterval, String> {
    let poi_idx = dm
        .base
        .index(poi_name)
        .ok_or_else(|| format!("discrete_poi_interval: unknown parameter '{poi_name}'"))?;
    let best_val = best.best_fit.point[poi_idx];
    let best_nll = best.penalized_nll;
    let (lo_b, hi_b) = dm.base.bounds[poi_idx];
    let hesse_err = best
        .best_fit
        .names
        .iter()
        .position(|n| n == poi_name)
        .map(|i| best.best_fit.errors[i])
        .filter(|e| e.is_finite() && *e > 1e-5)
        .unwrap_or_else(|| best_val.abs().max(1.0) * 0.25);
    let step_hint = hesse_err * (2.0 * target_dnll).sqrt().max(0.5);
    let fast_opts = ParametricFitOptions {
        compute_covariance: false,
        ..ParametricFitOptions::default()
    };

    let find_side = |dir: f64, bound: f64| -> (f64, Vec<usize>) {
        let eval_at = |x: f64| -> (f64, Vec<usize>) {
            match discrete::fit_discrete_with(
                dm,
                &[(poi_name.to_string(), x)],
                Some(&best.best_fit.point),
                &fast_opts,
                strategy,
                &crate::quiet,
            ) {
                Ok(res) if res.penalized_nll.is_finite() => (
                    (res.penalized_nll - best_nll).max(0.0) - target_dnll,
                    res.best_combo,
                ),
                _ => (f64::INFINITY, best.best_combo.clone()),
            }
        };

        if (dir < 0.0 && best_val <= bound) || (dir > 0.0 && best_val >= bound) {
            return (bound, best.best_combo.clone());
        }
        let mut step = step_hint.abs().max(1e-3);
        let mut prev_x = best_val;
        for _ in 0..28 {
            let raw = best_val + dir * step;
            let cand = if dir < 0.0 { raw.max(bound) } else { raw.min(bound) };
            let (val, combo) = eval_at(cand);
            if val >= 0.0 && val.is_finite() {
                let (a, b) = if dir < 0.0 { (cand, prev_x) } else { (prev_x, cand) };
                let mut f_root = |x: f64| eval_at(x).0;
                if let Ok(root) = brentq(&mut f_root, a, b, 1e-5, 1e-5, 40) {
                    let (_, root_combo) = eval_at(root);
                    return (root, root_combo);
                }
                return (cand, combo);
            }
            if (dir < 0.0 && cand <= bound) || (dir > 0.0 && cand >= bound) {
                return (bound, combo);
            }
            prev_x = cand;
            step *= 2.0;
        }
        (prev_x, best.best_combo.clone())
    };

    let lo = find_side(-1.0, lo_b);
    let hi = find_side(1.0, hi_b);
    Ok((lo, hi))
}

fn resolve_wave3_tracked(
    dm: &DiscreteModel,
    exprs: &[String],
    flag: &str,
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
                return Err(format!("{flag}: no parameter {token}"));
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

fn append_wave3_extra_branches(
    tree: &mut Tree,
    o: &Options,
    dm: &DiscreteModel,
    discrete_rows: Option<&[Vec<usize>]>,
    fit_result: Option<&FitResult>,
) -> Result<(), String> {
    let n_rows = tree.columns.first().map_or(0, |(_, c)| match c {
        Column::F64(v) => v.len(),
        Column::F32(v) => v.len(),
        Column::I32(v) => v.len(),
        _ => 0,
    });
    if let Some(drows) = discrete_rows {
        for (s_idx, slot) in dm.slots.iter().enumerate() {
            if !tree.columns.iter().any(|(n, _)| n == &slot.index_name) {
                let col: Vec<i32> = drows
                    .iter()
                    .map(|row| row.get(s_idx).copied().unwrap_or(slot.default_index) as i32)
                    .collect();
                tree.columns.push((slot.index_name.clone(), Column::I32(col)));
            }
        }
    }
    for (k, v) in &o.keyword_values {
        if let Ok(num) = v.parse::<f32>() {
            if num.is_finite() && !tree.columns.iter().any(|(name, _)| name == k) {
                tree.columns.push((k.clone(), Column::F32(vec![num; n_rows])));
            }
        }
    }
    let tracked_params = resolve_wave3_tracked(dm, &o.track_parameters, "--trackParameters")?;
    let tracked_errors = resolve_wave3_tracked(dm, &o.track_errors, "--trackErrors")?;
    if !tracked_params.is_empty() || !tracked_errors.is_empty() {
        let fallback_pt;
        let fr = match fit_result {
            Some(r) => Some(r),
            None => {
                fallback_pt = if has_floating_discrete(dm) {
                    discrete::fit_discrete(dm, &[], EnvelopeStrategy::Auto, &crate::quiet)
                        .ok()
                        .map(|d| d.best_fit)
                } else {
                    materialize_locked(dm)
                        .ok()
                        .and_then(|m| parametric::fit_parametric(&m, &[], None, &crate::quiet).ok())
                };
                fallback_pt.as_ref()
            }
        };
        for &idx in &tracked_params {
            let name = &dm.base.names[idx];
            let col_name = format!("trackedParam_{name}");
            let val = fr
                .and_then(|r| r.point.get(idx).copied())
                .unwrap_or(dm.base.initial[idx]) as f32;
            if !tree.columns.iter().any(|(n, _)| n == &col_name) {
                tree.columns.push((col_name, Column::F32(vec![val; n_rows])));
            }
        }
        for &idx in &tracked_errors {
            let name = &dm.base.names[idx];
            let col_name = format!("trackedError_{name}");
            let err = fr
                .and_then(|r| {
                    r.names
                        .iter()
                        .position(|n| n == name)
                        .map(|pos| r.errors[pos])
                })
                .unwrap_or(0.0) as f32;
            if !tree.columns.iter().any(|(n, _)| n == &col_name) {
                tree.columns.push((col_name, Column::F32(vec![err; n_rows])));
            }
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn wave3_fit_tree(
    tree_name: &str,
    dm: &DiscreteModel,
    poi_name: &str,
    res: Option<&FitResult>,
    combo: Option<&[usize]>,
    nll0: f64,
    poi_summary: (f64, f64, f64, f64),
    nll_ratio: Option<f64>,
) -> Tree {
    let (status, numbadnll, nll_min) = match res {
        Some(r) => (if r.converged { 0 } else { -1 }, 0, r.nll - nll0),
        None => (-1, -1, -1.0),
    };
    let mut cols = fit_header(poi_name, status, poi_summary, numbadnll, nll_min, nll_ratio);
    let mut seen_gobs = std::collections::HashSet::new();
    for c in &dm.base.constraints {
        if seen_gobs.insert(c.index) {
            let gname = format!("{}_In", dm.base.names[c.index]);
            let val = if res.is_some() { dm.base.gobs[c.index] } else { -999.0 };
            if !cols.iter().any(|(n, _)| n == &gname) {
                cols.push((gname, Column::F64(vec![val])));
            }
        }
    }
    for (idx, pname) in dm.base.names.iter().enumerate() {
        if dm.base.constant.contains(&idx) || cols.iter().any(|(n, _)| n == pname) {
            continue;
        }
        let val = match res {
            Some(r) => r.point.get(idx).copied().unwrap_or(dm.base.initial[idx]),
            None => -999.0,
        };
        cols.push((pname.clone(), Column::F64(vec![val])));
    }
    for (s_idx, slot) in dm.slots.iter().enumerate() {
        if !cols.iter().any(|(n, _)| n == &slot.index_name) {
            let v = combo
                .and_then(|c| c.get(s_idx).copied())
                .unwrap_or(slot.default_index) as i32;
            cols.push((slot.index_name.clone(), Column::I32(vec![v])));
        }
    }
    Tree::new(tree_name, cols)
}

fn wave3_fit_diagnostics(dm: &DiscreteModel, o: &Options) -> Result<(), String> {
    let poi_idx = dm.base.primary_poi()?;
    let poi_name = dm.base.names[poi_idx].clone();
    let floating_discrete = has_floating_discrete(dm);
    let mat_default = materialize_locked(dm)?;
    let nll0 = mat_default.nll(&mat_default.nominal(0.0));
    let toy = active_i_toy(o);

    // 1. Background-only fit (POI = 0)
    let (fit_b, combo_b, pen_nll_b) = if o.skip_b {
        (None, None, f64::NAN)
    } else if floating_discrete {
        let fb = discrete::fit_discrete(
            dm,
            &[(poi_name.clone(), 0.0)],
            EnvelopeStrategy::Auto,
            &combine_warn_log,
        )?;
        check_fit_quality("FitDiagnostics (fit_b)", &fb.best_fit, None, false)?;
        let pen = fb.penalized_nll;
        (Some(fb.best_fit), Some(fb.best_combo), pen)
    } else {
        let fb = parametric::fit_parametric(
            &mat_default,
            &[(poi_name.clone(), 0.0)],
            None,
            &combine_warn_log,
        )?;
        check_fit_quality("FitDiagnostics (fit_b)", &fb, None, false)?;
        let nll = fb.nll;
        (Some(fb), Some(dm.default_combo()), nll)
    };

    // 2. Signal + Background fit
    println!("\n --- FitDiagnostics ---");
    let mut rows = Vec::new();
    let mut row_combos: Vec<Vec<usize>> = Vec::new();
    let mut best_fit_for_track: Option<FitResult> = None;

    let tree_sb = if o.skip_sb {
        println!("Done with the background-only fit ({poi_name} = 0)");
        wave3_fit_tree(
            "tree_fit_sb",
            dm,
            &poi_name,
            None,
            None,
            nll0,
            (1.0, 0.0, 0.0, 0.0),
            Some(-1.0),
        )
    } else if floating_discrete {
        let fs = discrete::fit_discrete(dm, &[], EnvelopeStrategy::Auto, &combine_warn_log)?;
        check_fit_quality("FitDiagnostics (fit_s)", &fs.best_fit, None, false)?;
        let r_hat = fs.best_fit.point[poi_idx];
        let r_err = fs
            .best_fit
            .names
            .iter()
            .position(|n| n == &poi_name)
            .map_or(0.0, |p| fs.best_fit.errors[p]);
        let ((lo68_x, lo68_c), (hi68_x, hi68_c)) =
            discrete_poi_interval(dm, &poi_name, &fs, DELTA_NLL_1SIGMA, EnvelopeStrategy::Auto)?;
        let lo = (r_hat - lo68_x).max(0.0);
        let hi = (hi68_x - r_hat).max(0.0);
        println!(
            "Best fit {poi_name}: {}  {}/+{}  (68% CL)",
            g(r_hat, 6),
            g(-lo, 6),
            g(hi, 6)
        );
        if !dm.slots.is_empty() {
            let desc: Vec<String> = dm
                .slots
                .iter()
                .zip(&fs.best_combo)
                .zip(&fs.best_labels)
                .map(|((slot, &idx), lbl)| format!("{} = {idx} ({lbl})", slot.index_name))
                .collect();
            println!(
                "Best discrete PDF: {}  (penalized NLL = {}, penalty = {})",
                desc.join(", "),
                g(fs.penalized_nll, 6),
                g(fs.penalty, 4)
            );
        }
        let bounds_95 = if o.do95 {
            let ((lo95_x, lo95_c), (hi95_x, hi95_c)) = discrete_poi_interval(
                dm,
                &poi_name,
                &fs,
                DELTA_NLL_95_1D,
                EnvelopeStrategy::Auto,
            )?;
            let lo95 = (r_hat - lo95_x).max(0.0);
            let hi95 = (hi95_x - r_hat).max(0.0);
            println!(
                "Best fit {poi_name}: {}  {}/+{}  (95% CL)",
                g(r_hat, 6),
                g(-lo95, 6),
                g(hi95, 6)
            );
            Some((lo95, hi95, lo95_c, hi95_c))
        } else {
            None
        };
        rows.push((r_hat, 0.0, toy, 0.5f32));
        row_combos.push(fs.best_combo.clone());
        rows.push((r_hat - lo, 0.0, toy, 0.16f32));
        row_combos.push(lo68_c);
        rows.push((r_hat + hi, 0.0, toy, 0.84f32));
        row_combos.push(hi68_c);
        if let Some((lo95, hi95, lo95_c, hi95_c)) = bounds_95 {
            rows.push((r_hat - lo95, 0.0, toy, 0.025f32));
            row_combos.push(lo95_c);
            rows.push((r_hat + hi95, 0.0, toy, 0.975f32));
            row_combos.push(hi95_c);
        }
        rows.push((r_hat, hi.max(lo).max(r_err), toy, -1.0f32));
        row_combos.push(fs.best_combo.clone());
        let ratio = if o.skip_b {
            fs.penalized_nll - nll0 + 1.0
        } else {
            fs.penalized_nll - pen_nll_b
        };
        let tree = wave3_fit_tree(
            "tree_fit_sb",
            dm,
            &poi_name,
            Some(&fs.best_fit),
            Some(&fs.best_combo),
            nll0,
            (r_hat, r_err, lo, hi),
            Some(ratio),
        );
        best_fit_for_track = Some(fs.best_fit);
        tree
    } else {
        let fs = parametric::fit_parametric(&mat_default, &[], None, &combine_warn_log)?;
        check_fit_quality("FitDiagnostics (fit_s)", &fs, None, false)?;
        let singles = parametric::singles_parametric(
            &mat_default,
            std::slice::from_ref(&poi_name),
            &[],
            &crate::quiet,
        )?;
        let iv = &singles[0];
        let r_hat = iv.best;
        let r_err = if iv.hesse_err.is_finite() {
            iv.hesse_err
        } else {
            0.0
        };
        let lo = iv.err_lo_68;
        let hi = iv.err_hi_68;
        println!(
            "Best fit {poi_name}: {}  {}/+{}  (68% CL)",
            g(r_hat, 6),
            g(-lo, 6),
            g(hi, 6)
        );
        let bounds_95 = if o.do95 {
            let lo95 = (r_hat - iv.lo_95).max(0.0);
            let hi95 = (iv.hi_95 - r_hat).max(0.0);
            println!(
                "Best fit {poi_name}: {}  {}/+{}  (95% CL)",
                g(r_hat, 6),
                g(-lo95, 6),
                g(hi95, 6)
            );
            Some((lo95, hi95))
        } else {
            None
        };
        let def_c = dm.default_combo();
        rows.push((r_hat, 0.0, toy, 0.5f32));
        row_combos.push(def_c.clone());
        rows.push((r_hat - lo, 0.0, toy, 0.16f32));
        row_combos.push(def_c.clone());
        rows.push((r_hat + hi, 0.0, toy, 0.84f32));
        row_combos.push(def_c.clone());
        if let Some((lo95, hi95)) = bounds_95 {
            rows.push((r_hat - lo95, 0.0, toy, 0.025f32));
            row_combos.push(def_c.clone());
            rows.push((r_hat + hi95, 0.0, toy, 0.975f32));
            row_combos.push(def_c.clone());
        }
        rows.push((r_hat, hi.max(lo).max(r_err), toy, -1.0f32));
        row_combos.push(def_c.clone());
        let ratio = if o.skip_b {
            fs.nll - nll0 + 1.0
        } else {
            fs.nll - pen_nll_b
        };
        let tree = wave3_fit_tree(
            "tree_fit_sb",
            dm,
            &poi_name,
            Some(&fs),
            Some(&def_c),
            nll0,
            (r_hat, r_err, lo, hi),
            Some(ratio),
        );
        best_fit_for_track = Some(fs);
        tree
    };

    let tree_b = wave3_fit_tree(
        "tree_fit_b",
        dm,
        &poi_name,
        fit_b.as_ref(),
        combo_b.as_deref(),
        nll0,
        (0.0, 0.0, 0.0, 0.0),
        None,
    );

    let mut prefit_cols: Vec<(String, Column)> = Vec::new();
    let mut seen_gobs = std::collections::HashSet::new();
    for c in &dm.base.constraints {
        if seen_gobs.insert(c.index) {
            prefit_cols.push((
                format!("{}_In", dm.base.names[c.index]),
                Column::F64(vec![dm.base.gobs[c.index]]),
            ));
        }
    }
    for (idx, pname) in dm.base.names.iter().enumerate() {
        if !dm.base.constant.contains(&idx)
            && !dm.base.pois.contains(&idx)
            && !prefit_cols.iter().any(|(n, _)| n == pname)
        {
            prefit_cols.push((pname.clone(), Column::F64(vec![dm.base.initial[idx]])));
        }
    }
    let mut trees = vec![tree_sb, tree_b];
    if !prefit_cols.is_empty() {
        trees.push(Tree::new("tree_prefit", prefit_cols));
    }

    write(&PathBuf::from(format!("fitDiagnostics{}.root", o.name)), Vec::new(), trees)?;

    let mut lim_tree = limit_tree(&rows, mh(o), o.seed);
    if o.save_nll {
        let best_nll = best_fit_for_track
            .as_ref()
            .or(fit_b.as_ref())
            .map_or(nll0, |f| f.nll);
        let n_rows = rows.len();
        lim_tree
            .columns
            .push(("nll".into(), Column::F32(vec![(best_nll - nll0) as f32; n_rows])));
        lim_tree
            .columns
            .push(("nll0".into(), Column::F32(vec![nll0 as f32; n_rows])));
    }
    append_wave3_extra_branches(
        &mut lim_tree,
        o,
        dm,
        (!dm.slots.is_empty()).then_some(&row_combos),
        best_fit_for_track.as_ref().or(fit_b.as_ref()),
    )?;
    let root_path = file_name(o, "FitDiagnostics");
    write_result(&root_path, lim_tree)
}

fn wave3_multidimfit(dm: &DiscreteModel, o: &Options) -> Result<(), String> {
    if o.float_other_pois && o.quirks.is_strict() {
        o.quirks.emit("Q012");
    }
    let algo_str = if o.algo.is_empty() {
        "none"
    } else {
        o.algo.as_str()
    };
    if !matches!(algo_str, "none" | "singles" | "grid" | "fixed") {
        return Err(format!(
            "MultiDimFit --algo {algo_str} on parametric/RooWorkspace inputs: supported algorithms are none, singles, grid, fixed"
        ));
    }

    let active_pois: Vec<String> = if !o.mdf_parameters.is_empty() {
        for p in &o.mdf_parameters {
            if dm.base.index(p).is_none() {
                return Err(format!("MultiDimFit -P/--parameters: unknown parameter '{p}'"));
            }
        }
        o.mdf_parameters.clone()
    } else {
        dm.base
            .pois
            .iter()
            .map(|&idx| dm.base.names[idx].clone())
            .collect()
    };
    if active_pois.is_empty() {
        return Err("MultiDimFit: no active POIs found in workspace".into());
    }
    let poi_indices: Vec<usize> = active_pois
        .iter()
        .map(|p| {
            dm.base
                .index(p)
                .ok_or_else(|| format!("MultiDimFit: unknown POI '{p}'"))
        })
        .collect::<Result<Vec<_>, _>>()?;

    let floating_discrete = has_floating_discrete(dm);
    let mat_default = materialize_locked(dm)?;
    let nll0 = mat_default.nll(&mat_default.initial);
    let toy = active_i_toy(o);

    println!("Doing initial fit: ");
    let (best_fit, best_nll, best_combo) = if floating_discrete {
        let df = discrete::fit_discrete(dm, &[], EnvelopeStrategy::Auto, &combine_warn_log)?;
        (df.best_fit, df.penalized_nll, df.best_combo)
    } else {
        let f = parametric::fit_parametric(&mat_default, &[], None, &combine_warn_log)?;
        let nll = f.nll;
        (f, nll, dm.default_combo())
    };
    check_fit_quality("MultiDimFit", &best_fit, None, false)?;
    let best_poi_vals: Vec<f64> = poi_indices.iter().map(|&idx| best_fit.point[idx]).collect();

    let mut poi_rows: Vec<Vec<f32>> = vec![best_poi_vals.iter().map(|&v| v as f32).collect()];
    let mut dnll_rows: Vec<f32> = vec![0.0];
    let mut q_rows: Vec<f32> = vec![-1.0];
    let mut combo_rows: Vec<Vec<usize>> = vec![best_combo.clone()];
    let mut nll_rows: Vec<f32> = vec![(best_nll - nll0) as f32];

    println!("\n --- MultiDimFit ---");
    match algo_str {
        "none" => {
            println!("best fit parameter values: ");
            for (name, &val) in active_pois.iter().zip(&best_poi_vals) {
                println!("   {name} :  {val:+8.3}");
            }
        }
        "fixed" => {
            let fixed_spec: Vec<(String, f64)> = if !o.fixed_point_pois.is_empty() {
                o.fixed_point_pois.clone()
            } else {
                active_pois.iter().map(|p| (p.clone(), 0.0)).collect()
            };
            let (pt_nll, pt_vals, pt_combo) = if floating_discrete {
                let res = discrete::fit_discrete(dm, &fixed_spec, EnvelopeStrategy::Auto, &crate::quiet)?;
                let vals: Vec<f32> = poi_indices.iter().map(|&idx| res.best_fit.point[idx] as f32).collect();
                (res.penalized_nll, vals, res.best_combo)
            } else {
                let res = parametric::fit_parametric(&mat_default, &fixed_spec, Some(&best_fit.point), &crate::quiet)?;
                let vals: Vec<f32> = poi_indices.iter().map(|&idx| res.point[idx] as f32).collect();
                (res.nll, vals, dm.default_combo())
            };
            let dnll = (pt_nll - best_nll).max(0.0);
            let q = 2.0 * norm_sf((2.0 * dnll).sqrt());
            println!("fixed point deltaNLL = {} (2*deltaNLL = {})", g(dnll, 6), g(2.0 * dnll, 6));
            poi_rows.push(pt_vals);
            dnll_rows.push(dnll as f32);
            q_rows.push(q as f32);
            combo_rows.push(pt_combo);
            nll_rows.push((pt_nll - nll0) as f32);
        }
        "singles" => {
            println!("best fit parameter values and profile-likelihood uncertainties: ");
            if floating_discrete {
                let df_best = discrete::fit_discrete(dm, &[], EnvelopeStrategy::Auto, &crate::quiet)?;
                for (k, pname) in active_pois.iter().enumerate() {
                    let best_v = best_poi_vals[k];
                    let ((lo68_x, lo68_c), (hi68_x, hi68_c)) = discrete_poi_interval(
                        dm,
                        pname,
                        &df_best,
                        DELTA_NLL_1SIGMA,
                        EnvelopeStrategy::Auto,
                    )?;
                    let err_lo = (best_v - lo68_x).max(0.0);
                    let err_hi = (hi68_x - best_v).max(0.0);
                    println!("   {pname} :  {best_v:+8.3}   {:+6.3}/{:+6.3} (68%)", -err_lo, err_hi);
                    let mut lo_row: Vec<f32> = best_poi_vals.iter().map(|&v| v as f32).collect();
                    lo_row[k] = lo68_x as f32;
                    poi_rows.push(lo_row);
                    dnll_rows.push(0.0);
                    q_rows.push(-0.32);
                    combo_rows.push(lo68_c);
                    nll_rows.push((best_nll + DELTA_NLL_1SIGMA - nll0) as f32);

                    let mut hi_row: Vec<f32> = best_poi_vals.iter().map(|&v| v as f32).collect();
                    hi_row[k] = hi68_x as f32;
                    poi_rows.push(hi_row);
                    dnll_rows.push(0.0);
                    q_rows.push(0.32);
                    combo_rows.push(hi68_c);
                    nll_rows.push((best_nll + DELTA_NLL_1SIGMA - nll0) as f32);

                    if o.do95 {
                        let ((lo95_x, lo95_c), (hi95_x, hi95_c)) = discrete_poi_interval(
                            dm,
                            pname,
                            &df_best,
                            DELTA_NLL_95_1D,
                            EnvelopeStrategy::Auto,
                        )?;
                        let err_lo95 = (best_v - lo95_x).max(0.0);
                        let err_hi95 = (hi95_x - best_v).max(0.0);
                        println!("   {pname} :  {best_v:+8.3}   {:+6.3}/{:+6.3} (95%)", -err_lo95, err_hi95);
                        let mut lo_r: Vec<f32> = best_poi_vals.iter().map(|&v| v as f32).collect();
                        lo_r[k] = lo95_x as f32;
                        poi_rows.push(lo_r);
                        dnll_rows.push(0.0);
                        q_rows.push(-0.05);
                        combo_rows.push(lo95_c);
                        nll_rows.push((best_nll + DELTA_NLL_95_1D - nll0) as f32);

                        let mut hi_r: Vec<f32> = best_poi_vals.iter().map(|&v| v as f32).collect();
                        hi_r[k] = hi95_x as f32;
                        poi_rows.push(hi_r);
                        dnll_rows.push(0.0);
                        q_rows.push(0.05);
                        combo_rows.push(hi95_c);
                        nll_rows.push((best_nll + DELTA_NLL_95_1D - nll0) as f32);
                    }
                }
            } else {
                let singles = parametric::singles_parametric(&mat_default, &active_pois, &[], &crate::quiet)?;
                let def_c = dm.default_combo();
                for (k, iv) in singles.iter().enumerate() {
                    println!(
                        "   {} :  {:+8.3}   {:+6.3}/{:+6.3} (68%)",
                        iv.name, iv.best, -iv.err_lo_68, iv.err_hi_68
                    );
                    let mut lo_row: Vec<f32> = best_poi_vals.iter().map(|&v| v as f32).collect();
                    lo_row[k] = iv.lo_68 as f32;
                    poi_rows.push(lo_row);
                    dnll_rows.push(0.0);
                    q_rows.push(-0.32);
                    combo_rows.push(def_c.clone());
                    nll_rows.push((best_nll + DELTA_NLL_1SIGMA - nll0) as f32);

                    let mut hi_row: Vec<f32> = best_poi_vals.iter().map(|&v| v as f32).collect();
                    hi_row[k] = iv.hi_68 as f32;
                    poi_rows.push(hi_row);
                    dnll_rows.push(0.0);
                    q_rows.push(0.32);
                    combo_rows.push(def_c.clone());
                    nll_rows.push((best_nll + DELTA_NLL_1SIGMA - nll0) as f32);

                    if o.do95 {
                        println!(
                            "   {} :  {:+8.3}   {:+6.3}/{:+6.3} (95%)",
                            iv.name,
                            iv.best,
                            -(iv.best - iv.lo_95).max(0.0),
                            (iv.hi_95 - iv.best).max(0.0)
                        );
                        let mut lo_r: Vec<f32> = best_poi_vals.iter().map(|&v| v as f32).collect();
                        lo_r[k] = iv.lo_95 as f32;
                        poi_rows.push(lo_r);
                        dnll_rows.push(0.0);
                        q_rows.push(-0.05);
                        combo_rows.push(def_c.clone());
                        nll_rows.push((best_nll + DELTA_NLL_95_1D - nll0) as f32);

                        let mut hi_r: Vec<f32> = best_poi_vals.iter().map(|&v| v as f32).collect();
                        hi_r[k] = iv.hi_95 as f32;
                        poi_rows.push(hi_r);
                        dnll_rows.push(0.0);
                        q_rows.push(0.05);
                        combo_rows.push(def_c.clone());
                        nll_rows.push((best_nll + DELTA_NLL_95_1D - nll0) as f32);
                    }
                }
            }
        }
        "grid" => {
            if active_pois.len() == 1 {
                let pname = &active_pois[0];
                let idx = poi_indices[0];
                let (a, b) = dm.base.bounds[idx];
                if !a.is_finite() || !b.is_finite() {
                    return Err(format!(
                        "MultiDimFit --algo grid requires finite bounds on POI '{pname}' (use --rMin/--rMax or --setParameterRanges {pname}=lo,hi)"
                    ));
                }
                let n_pts = o.grid_points.first().copied().unwrap_or(o.points);
                let start = o.first_point.unwrap_or(0);
                let end = o
                    .last_point
                    .map_or(n_pts.saturating_sub(1), |last| last.min(n_pts.saturating_sub(1)));
                let mut xs = Vec::new();
                if n_pts > 0 && start <= end {
                    let c = best_poi_vals[0].clamp(a, b);
                    let s_lo = (c - a).sqrt();
                    let s_hi = (b - c).sqrt();
                    let s_total = s_lo + s_hi;
                    for i in start..=end {
                        let u = if o.align_edges {
                            if n_pts <= 1 {
                                0.0
                            } else {
                                i as f64 / (n_pts - 1) as f64
                            }
                        } else {
                            (i as f64 + 0.5) / n_pts as f64
                        };
                        let x = if o.square_dist_poi_step {
                            let s = -s_lo + u * s_total;
                            if s < 0.0 { c - s * s } else { c + s * s }
                        } else {
                            a + u * (b - a)
                        };
                        xs.push(x);
                    }
                }
                if floating_discrete {
                    let scan = discrete::profile_envelope_1d(
                        dm,
                        pname,
                        &xs,
                        &[],
                        EnvelopeStrategy::Auto,
                        &crate::quiet,
                    )?;
                    let updated_best_val = scan.best_fit.best_fit.point[idx];
                    poi_rows[0] = vec![updated_best_val as f32];
                    combo_rows[0] = scan.best_fit.best_combo.clone();
                    nll_rows[0] = (scan.best_fit.penalized_nll - nll0) as f32;
                    for pt in &scan.points {
                        let dnll = 0.5 * pt.delta_2nll;
                        let q = 2.0 * norm_sf(pt.delta_2nll.max(0.0).sqrt());
                        poi_rows.push(vec![pt.poi_val as f32]);
                        dnll_rows.push(dnll as f32);
                        q_rows.push(q as f32);
                        combo_rows.push(pt.winning_combo.clone());
                        nll_rows.push((scan.best_fit.penalized_nll + dnll - nll0) as f32);
                    }
                    println!(
                        "1D discrete envelope grid on {pname}: {} points, best = {} (winner: {})",
                        scan.points.len(),
                        g(updated_best_val, 6),
                        scan.best_fit.best_labels.join(" / ")
                    );
                } else {
                    let pts = parametric::profile_nll_1d_parametric(
                        &mat_default,
                        pname,
                        &xs,
                        &[],
                        &crate::quiet,
                    )?;
                    let def_c = dm.default_combo();
                    for (x, two_dnll, _) in pts {
                        let dnll = 0.5 * two_dnll;
                        let q = 2.0 * norm_sf(two_dnll.max(0.0).sqrt());
                        poi_rows.push(vec![x as f32]);
                        dnll_rows.push(dnll as f32);
                        q_rows.push(q as f32);
                        combo_rows.push(def_c.clone());
                        nll_rows.push((best_nll + dnll - nll0) as f32);
                    }
                    println!(
                        "1D parametric grid on {pname}: {} points, best = {}",
                        xs.len(),
                        g(best_poi_vals[0], 6)
                    );
                }
            } else {
                // Multi-dimensional Cartesian grid
                let per_axis = if !o.grid_points.is_empty() {
                    if o.grid_points.len() == active_pois.len() {
                        o.grid_points.clone()
                    } else {
                        vec![o.grid_points[0]; active_pois.len()]
                    }
                } else {
                    let side = ((o.points as f64).powf(1.0 / active_pois.len() as f64).round() as usize).max(2);
                    vec![side; active_pois.len()]
                };
                let mut specs = Vec::with_capacity(active_pois.len());
                for (k, pname) in active_pois.iter().enumerate() {
                    let (a, b) = dm.base.bounds[poi_indices[k]];
                    if !a.is_finite() || !b.is_finite() {
                        return Err(format!(
                            "MultiDimFit --algo grid requires finite bounds on POI '{pname}' (use --setParameterRanges {pname}=lo,hi)"
                        ));
                    }
                    specs.push(ParametricPoiSpec {
                        name: pname.clone(),
                        min: a,
                        max: b,
                        n_points: per_axis[k],
                    });
                }
                if !floating_discrete {
                    let grid = parametric::multidim_grid_parametric(
                        &mat_default,
                        &specs,
                        &[],
                        &crate::quiet,
                    )?;
                    let def_c = dm.default_combo();
                    for pt in &grid.points {
                        poi_rows.push(pt.poi_values.iter().map(|&v| v as f32).collect());
                        dnll_rows.push(pt.delta_nll as f32);
                        q_rows.push(pt.quantile_expected as f32);
                        combo_rows.push(def_c.clone());
                        nll_rows.push((pt.nll - nll0) as f32);
                    }
                    println!("Multi-POI parametric grid: {} points", grid.points.len());
                } else {
                    let mut coords: Vec<Vec<f64>> = vec![Vec::new()];
                    for spec in &specs {
                        let axis: Vec<f64> = if spec.n_points <= 1 {
                            vec![0.5 * (spec.min + spec.max)]
                        } else {
                            (0..spec.n_points)
                                .map(|i| {
                                    spec.min
                                        + (spec.max - spec.min) * (i as f64 / (spec.n_points - 1) as f64)
                                })
                                .collect()
                        };
                        let mut next = Vec::with_capacity(coords.len() * axis.len());
                        for prefix in &coords {
                            for &v in &axis {
                                let mut row = prefix.clone();
                                row.push(v);
                                next.push(row);
                            }
                        }
                        coords = next;
                    }
                    let fast_opts = ParametricFitOptions {
                        compute_covariance: false,
                        ..ParametricFitOptions::default()
                    };
                    let evals: Vec<(Vec<f64>, f64, Vec<usize>)> = coords
                        .par_iter()
                        .map(|coord| -> Result<(Vec<f64>, f64, Vec<usize>), String> {
                            let fixed: Vec<(String, f64)> = active_pois
                                .iter()
                                .zip(coord)
                                .map(|(n, &v)| (n.clone(), v))
                                .collect();
                            let r = discrete::fit_discrete_with(
                                dm,
                                &fixed,
                                Some(&best_fit.point),
                                &fast_opts,
                                EnvelopeStrategy::Auto,
                                &crate::quiet,
                            )?;
                            Ok((coord.clone(), r.penalized_nll, r.best_combo))
                        })
                        .collect::<Result<Vec<_>, _>>()?;
                    let min_nll = evals
                        .iter()
                        .map(|(_, n, _)| *n)
                        .filter(|v| v.is_finite())
                        .fold(best_nll, f64::min);
                    for (coord, nll, combo) in evals {
                        let dnll = (nll - min_nll).max(0.0);
                        let q = 2.0 * norm_sf((2.0 * dnll).sqrt());
                        poi_rows.push(coord.iter().map(|&v| v as f32).collect());
                        dnll_rows.push(dnll as f32);
                        q_rows.push(q as f32);
                        combo_rows.push(combo);
                        nll_rows.push((nll - nll0) as f32);
                    }
                    println!("Multi-POI discrete envelope grid: {} points", coords.len());
                }
            }
        }
        _ => unreachable!(),
    }

    if o.save_nll {
        println!("   nll0 = {}, nll = {}", g(nll0, 6), g(best_nll - nll0, 6));
    }
    let base: Vec<(f64, f64, i32, f32)> = q_rows.iter().map(|&q| (0.0, 0.0, toy, q)).collect();
    let mut tree = limit_tree(&base, mh(o), o.seed);
    for (k, pname) in active_pois.iter().enumerate() {
        tree.columns.push((
            pname.clone(),
            Column::F32(poi_rows.iter().map(|r| r[k]).collect()),
        ));
    }
    tree.columns.push(("deltaNLL".into(), Column::F32(dnll_rows)));
    if o.save_nll {
        tree.columns.push(("nll".into(), Column::F32(nll_rows)));
        tree.columns
            .push(("nll0".into(), Column::F32(vec![nll0 as f32; base.len()])));
    }
    append_wave3_extra_branches(
        &mut tree,
        o,
        dm,
        (!dm.slots.is_empty()).then_some(&combo_rows),
        Some(&best_fit),
    )?;
    let root_path = file_name(o, "MultiDimFit");
    write_result(&root_path, tree)
}

fn wave3_significance(dm: &DiscreteModel, o: &Options) -> Result<(), String> {
    if o.toys > 0 && o.toys_file.is_none() {
        return Err("Significance with -t N (N > 0) is not supported yet".into());
    }
    let opts = SignificanceOptions {
        expected: false, // `prepare_wave3_dataset` already applied `-t -1 --expectSignal`
        expect_signal: 0.0,
        uncapped: o.uncapped,
        signal_for_significance: o.signal_for_significance,
        use_minos: o.use_minos,
    };
    let s = if has_floating_discrete(dm) {
        discrete::envelope_significance(dm, &opts, EnvelopeStrategy::Auto, &combine_warn_log)?
    } else {
        let mat = materialize_locked(dm)?;
        parametric::significance_parametric(&mat, &opts, &combine_warn_log)?
    };
    println!("\n -- Significance -- ");
    let stored = if o.pvalue {
        println!("p-value of background: {}", g(s.pvalue, 6));
        println!("       (Significance = {})", g(s.significance, 6));
        s.pvalue
    } else {
        println!("Significance: {}", g(s.significance, 6));
        s.significance
    };
    let i_toy = active_i_toy(o);
    let mut tree = limit_tree(&[(stored, 0.0, i_toy, -1.0)], mh(o), o.seed);
    let def_rows = vec![dm.default_combo()];
    append_wave3_extra_branches(
        &mut tree,
        o,
        dm,
        (!dm.slots.is_empty()).then_some(&def_rows),
        None,
    )?;
    let root_path = file_name(o, "Significance");
    write_result(&root_path, tree)
}

fn wave3_asymptotic_limits(dm: &DiscreteModel, o: &Options) -> Result<(), String> {
    if o.get_limit_from_grid_flag || !o.get_limit_from_grid.is_empty() {
        return asymptotic_from_grid(o, None);
    }
    if o.single_point.is_some() {
        return Err("AsymptoticLimits --singlePoint on parametric/workspace inputs is not supported yet".into());
    }
    let rule = parse_limit_rule(&o.rule)?;
    let rule_label = match rule {
        LimitRule::Cls => "CLs",
        LimitRule::Pmu => "Pmu",
    };
    if !(o.cl > 0.0 && o.cl < 1.0) {
        return Err(format!(
            "--cl {}: a limit has a confidence level above 0 and below 1",
            g(o.cl, 6)
        ));
    }
    if 1.0 - o.cl >= 1.0 {
        return Err(format!(
            "--cl {}: too near 0 for a limit (one minus the level is 1)",
            g(o.cl, 6)
        ));
    }

    let poi_name = dm.base.primary_poi_name()?.to_string();
    let prefit = o.run == "blind" || o.no_fit_asimov || o.bypass_frequentist_fit;
    let observed = matches!(o.run.as_str(), "both" | "observed") && o.run != "blind";
    let expected = matches!(o.run.as_str(), "both" | "blind" | "expected");
    let floating_discrete = has_floating_discrete(dm);
    let legacy_pmu_compat = rule == LimitRule::Pmu && o.quirks.is_strict();
    if legacy_pmu_compat {
        o.quirks.emit("Q003");
    }

    let run_limits = |opts: &LimitsOptions| -> Result<Limits, String> {
        if floating_discrete {
            discrete::envelope_limits(dm, opts, EnvelopeStrategy::Auto, &combine_warn_log)
        } else {
            let mat = materialize_locked(dm)?;
            parametric::asymptotic_limits_parametric(&mat, opts, &combine_warn_log)
        }
    };

    let l = if prefit && observed {
        let exp_lim = if expected {
            run_limits(&LimitsOptions {
                cl: o.cl,
                blind: true,
                qtilde: o.qtilde,
                rule,
                signal_for_expected: o.signal_for_expected,
                legacy_pmu_compat,
                ..LimitsOptions::default()
            })?
            .expected
        } else {
            [f64::NAN; 5]
        };
        let obs_lim = run_limits(&LimitsOptions {
            cl: o.cl,
            blind: false,
            qtilde: o.qtilde,
            rule,
            signal_for_expected: 0.0,
            observed_only: true,
            legacy_pmu_compat,
            ..LimitsOptions::default()
        })?;
        Limits {
            expected: exp_lim,
            observed: obs_lim.observed,
        }
    } else {
        run_limits(&LimitsOptions {
            cl: o.cl,
            blind: prefit,
            qtilde: o.qtilde,
            rule,
            signal_for_expected: o.signal_for_expected,
            expected_only: !observed && !prefit,
            observed_only: !expected,
            legacy_pmu_compat,
        })?
    };

    println!("\n -- AsymptoticLimits ( {rule_label} ) --");
    let toy = active_i_toy(o);
    let mut rows = Vec::new();
    if observed {
        if let Some(v) = l.observed {
            println!("Observed Limit: {poi_name} < {v:6.4}");
        }
    }
    if expected {
        for (q, v) in [0.025f32, 0.16, 0.5, 0.84, 0.975].iter().zip(&l.expected) {
            println!("Expected {:4.1}%: {poi_name} < {v:6.4}", q * 100.0);
            rows.push((*v, 0.0, toy, *q));
        }
    }
    if observed {
        if let Some(v) = l.observed {
            rows.push((v, 0.0, toy, -1.0));
        }
    }
    let mut tree = limit_tree(&rows, mh(o), o.seed);
    let def_rows = vec![dm.default_combo(); rows.len()];
    append_wave3_extra_branches(
        &mut tree,
        o,
        dm,
        (!dm.slots.is_empty()).then_some(&def_rows),
        None,
    )?;
    let root_path = file_name(o, "AsymptoticLimits");
    write_result(&root_path, tree)
}

fn summarize_parametric_toy_json(model: &ParametricModel, index: usize, seed: u64, signal_strength: f64) -> serde_json::Value {
    let channels: Vec<serde_json::Value> = model
        .channels
        .iter()
        .map(|ch| match ch {
            ParametricChannel::Unbinned { name, data, .. } => serde_json::json!({
                "channel": name,
                "kind": "unbinned",
                "num_events": data.num_events(),
                "sum_weights": data.sum_weights,
                "observables": data.observable_names,
            }),
            ParametricChannel::BinnedParametric { name, data, .. } => serde_json::json!({
                "channel": name,
                "kind": "binned_parametric",
                "num_bins": data.num_bins(),
                "total_count": data.total_count(),
                "counts": data.counts,
            }),
            ParametricChannel::BinnedTemplate { name, model: bm, .. } => serde_json::json!({
                "channel": name,
                "kind": "binned_template",
                "num_bins": bm.bins.len(),
                "total_count": bm.n_obs.iter().sum::<f64>(),
                "n_obs": bm.n_obs,
            }),
        })
        .collect();
    serde_json::json!({
        "index": index,
        "seed": seed,
        "signal_strength": signal_strength,
        "gobs": model.gobs,
        "channels": channels,
    })
}

fn wave3_generate_only(dm: &DiscreteModel, o: &Options) -> Result<(), String> {
    let poi_name = dm.base.primary_poi_name()?.to_string();
    let r = wave3_generated_signal(dm, o)?;
    let root_path = file_name(o, "GenerateOnly");
    let toys_path = toys_companion_path(&root_path);

    let (gen_combo, gen_params) = if o.toys_frequentist && !o.bypass_frequentist_fit {
        let fast_opts = ParametricFitOptions {
            compute_covariance: false,
            ..ParametricFitOptions::default()
        };
        if has_floating_discrete(dm) {
            let cond = discrete::fit_discrete_with(
                dm,
                &[(poi_name.clone(), r)],
                None,
                &fast_opts,
                EnvelopeStrategy::Auto,
                &crate::quiet,
            )?;
            (cond.best_combo, cond.best_fit.point)
        } else {
            let mat = materialize_locked(dm)?;
            let cond = parametric::fit_parametric_with(
                &mat,
                &[(poi_name.clone(), r)],
                None,
                &fast_opts,
                &crate::quiet,
            )?;
            (dm.default_combo(), cond.point)
        }
    } else {
        (dm.default_combo(), dm.base.nominal(r))
    };
    let (gen_model, _, _) = dm.materialize(&gen_combo)?;

    let (toy_summaries, rows) = if o.toys == -1 {
        let asimov = parametric::generate_asimov_parametric_at(&gen_model, &gen_params)?;
        let summary = summarize_parametric_toy_json(&asimov, 0, o.seed as u64, r);
        (vec![summary], vec![(r, 0.0, -1, -1.0f32)])
    } else if o.toys > 0 {
        let n = o.toys as usize;
        let mut summaries = Vec::with_capacity(n);
        let mut rows = Vec::with_capacity(n);
        let base_seed = o.seed as u64;
        for i in 0..n {
            let toy_seed = base_seed.wrapping_mul(6364136223846793005).wrapping_add(i as u64 + 1);
            let mut rng = Rng::new(toy_seed);
            let toy_model = parametric::generate_toy_parametric(&gen_model, &gen_params, &mut rng)?;
            summaries.push(summarize_parametric_toy_json(&toy_model, i + 1, toy_seed, r));
            rows.push((r, 0.0, i as i32 + 1, -1.0f32));
        }
        (summaries, rows)
    } else {
        return Err("GenerateOnly requires -t N (N > 0, or -t -1 for Asimov)".into());
    };

    println!("\n --- GenerateOnly --- ");
    println!(
        "Generated {} parametric toy(s) at {poi_name} = {} (seed = {})",
        toy_summaries.len(),
        g(r, 6),
        o.seed
    );
    let mut tree = limit_tree(&rows, mh(o), o.seed);
    let combo_rows = vec![gen_combo.clone(); rows.len()];
    append_wave3_extra_branches(
        &mut tree,
        o,
        dm,
        (!dm.slots.is_empty()).then_some(&combo_rows),
        None,
    )?;
    write_result(&root_path, tree)?;
    if o.save_toys || o.toys != 0 {
        let payload = serde_json::json!({
            "format": "combine_fit_parametric_toys_v1",
            "poi": poi_name,
            "signal_strength": r,
            "seed": o.seed,
            "discrete_combo": gen_combo,
            "n_toys": toy_summaries.len(),
            "toys": toy_summaries,
        });
        let text = serde_json::to_string_pretty(&payload)
            .map_err(|e| format!("{}: {e}", toys_path.display()))?;
        std::fs::write(&toys_path, text + "\n")
            .map_err(|e| format!("{}: {e}", toys_path.display()))?;
        println!("Saved toys to {}", toys_path.display());
    }
    Ok(())
}

fn compile_wave3_input(
    o: &Options,
    kind: InputKind,
    unique_redefined: &[String],
) -> Result<CompiledWorkspace, String> {
    let compile_opts = CompileOptions {
        pdf_name: None,
        data_name: o.dataset_name.clone(),
        pois: (!unique_redefined.is_empty()).then(|| unique_redefined.to_vec()),
        mass: o.mass_given.then(|| mh(o)),
        apply_snapshot: (!o.snapshot_name.is_empty() && o.snapshot_file.is_none())
            .then(|| o.snapshot_name.clone()),
    };
    let path = Path::new(&o.card);
    let ws_name = (!o.workspace_name.is_empty()).then_some(o.workspace_name.as_str());
    let mut compiled = match kind {
        InputKind::Workspace => {
            workspace::load_and_compile(path, ws_name, &compile_opts, &crate::quiet)?
        }
        InputKind::ParametricDatacard => {
            workspace::compile_parametric_datacard(path, &mass_text(o), &compile_opts, &crate::quiet)?
        }
        InputKind::Binned | InputKind::BinnedJson(_) => unreachable!(),
    };
    ensure_primary_poi(&mut compiled.model);
    Ok(compiled)
}

fn run_wave3_combine(o: &Options, kind: InputKind, unique_redefined: &[String]) -> Result<(), String> {
    if !matches!(
        o.method.as_str(),
        "FitDiagnostics"
            | "MaxLikelihoodFit"
            | "MultiDimFit"
            | "Significance"
            | "ProfileLikelihood"
            | "AsymptoticLimits"
            | "GenerateOnly"
    ) {
        return Err(format!(
            "-M {} on parametric/workspace inputs: supported methods are FitDiagnostics, MultiDimFit, Significance, AsymptoticLimits, GenerateOnly",
            o.method
        ));
    }
    let compiled = compile_wave3_input(o, kind, unique_redefined)?;
    let mut dm = DiscreteModel::from_compiled(&compiled)?;
    apply_wave3_combine_options(&mut dm, o, unique_redefined)?;
    let dm = prepare_wave3_dataset(&dm, o)?;
    match o.method.as_str() {
        "FitDiagnostics" | "MaxLikelihoodFit" => wave3_fit_diagnostics(&dm, o),
        "MultiDimFit" => wave3_multidimfit(&dm, o),
        "Significance" | "ProfileLikelihood" => wave3_significance(&dm, o),
        "AsymptoticLimits" => wave3_asymptotic_limits(&dm, o),
        "GenerateOnly" => wave3_generate_only(&dm, o),
        _ => unreachable!(),
    }
}

/// Run a `combine` command line; returns the exit code.
pub fn main(args: &[String]) -> Result<u8, String> {
    let mut o = parse(args)?;
    if o.list_quirks {
        print!("{}", quirks::format_registry_table());
        return Ok(0);
    }
    if o.help {
        let method_opt = o.method_given.then_some(o.method.as_str());
        print!("{}", quirks::format_combine_help(method_opt, COMBINE_OPTIONS));
        return Ok(0);
    }
    preamble(&o);
    const METHODS: [&str; 14] = [
        "AsymptoticLimits",
        "Significance",
        "ProfileLikelihood",
        "FitDiagnostics",
        "MaxLikelihoodFit",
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
    if !METHODS.contains(&o.method.as_str()) {
        return Err(format!("-M {}: not supported yet", o.method));
    }
    let grid_only_ok = (o.method == "AsymptoticLimits"
        && (o.get_limit_from_grid_flag || !o.get_limit_from_grid.is_empty()))
        || (o.method == "HybridNew" && (o.read_hybrid_results || !o.grid_files.is_empty()));
    // Combine's stops, in its order: a line without a datacard, the names of its minimisers, what its method does
    // not have. Then what Combine reads and this tool refuses
    if o.card.is_empty() && !grid_only_ok {
        return Err("no datacard: combine -M <method> card.txt".into());
    }
    if let Some(said) = &o.unknown_minimizer {
        return Err(said.clone());
    }
    if let Some(said) = unknown_to_the_method(&o) {
        return Err(said);
    }
    if let Some(what) = &o.refused {
        return Err(what.clone());
    }

    // Pure grid interpolation runs (no datacard required)
    if o.card.is_empty() && grid_only_ok {
        match o.method.as_str() {
            "AsymptoticLimits" => asymptotic_from_grid(&o, None)?,
            "HybridNew" => hybrid_new_from_grid(&o, None)?,
            _ => unreachable!(),
        }
        return Ok(0);
    }

    let mut unique_redefined = Vec::new();
    for item in &o.redefine_signal_pois {
        for raw in item.split(',') {
            let name = raw.trim();
            if !name.is_empty() && !unique_redefined.iter().any(|p| p == name) {
                unique_redefined.push(name.to_string());
            }
        }
    }

    let input_kind = classify_input(&o);
    if matches!(input_kind, InputKind::Workspace | InputKind::ParametricDatacard) {
        run_wave3_combine(&o, input_kind, &unique_redefined)?;
        return Ok(0);
    }

    let (card_path, snapshot, raw_card, card, model) = match input_kind {
        InputKind::BinnedJson(json_kind) => {
            let (resolved_path, snap) = if o.snapshot_file.is_some() || !o.snapshot_name.is_empty() {
                resolve_snapshot_and_card(&o)?
            } else {
                (o.card.clone(), None)
            };
            if let Some(s) = &snap {
                o.snapshot_loaded = true;
                if !o.override_snapshot_mass {
                    if let Some(sm) = s.mass {
                        o.mass = sm as f32;
                    }
                }
            }
            let text = std::fs::read_to_string(&resolved_path)
                .map_err(|e| format!("{resolved_path}: {e}"))?;
            let model = match json_kind {
                BinnedJsonKind::Pyhf => hs3::import_pyhf_json(&text)?,
                BinnedJsonKind::BinnedHs3 => hs3::import_model_from_hs3_json(&text)?,
            };
            (resolved_path, snap, None, None, model)
        }
        InputKind::Binned => {
            let (card_path, snapshot) = resolve_snapshot_and_card(&o)?;
            if let Some(snap) = &snapshot {
                o.snapshot_loaded = true;
                if !o.override_snapshot_mass {
                    if let Some(sm) = snap.mass {
                        o.mass = sm as f32;
                    }
                }
            }
            let (raw_card, card, model) =
                load_card_with_keywords(&card_path, &mass_text(&o), &o.keyword_values)?;
            (card_path, snapshot, Some(raw_card), Some(card), model)
        }
        InputKind::Workspace | InputKind::ParametricDatacard => unreachable!(),
    };

    let fits = matches!(o.method.as_str(), "FitDiagnostics" | "MaxLikelihoodFit" | "MultiDimFit");
    let fitted_asimov = o.toys == -1 && o.toys_frequentist && !o.bypass_frequentist_fit && o.toys_file.is_none();
    if fitted_asimov && matches!(o.method.as_str(), "FitDiagnostics" | "MaxLikelihoodFit") {
        return Err(format!("{} with -t -1 --toysFrequentist: not supported yet", o.method));
    }
    let has_custom_model = o.physics_model.is_some()
        || o.physics_model_file.is_some()
        || !o.physics_options.is_empty()
        || card.is_none();
    // Combine sets --rMin before --rMax, and RooFit takes a lower end above the upper end of the time for that upper
    // end: `--rMin 30 --rMax 40` is the range 20 to 40 (and `--rMin 20 --rMax 30` the one asked for)
    if unique_redefined.is_empty() && !has_custom_model && !o.snapshot_loaded {
        let made = model.r_max.unwrap_or(20.0);
        if let Some(low) = o.r_min.filter(|low| *low > made) {
            return Err(format!(
                "--rMin {low}: above the top of r's range when Combine sets it, {made} (--rMax comes after): Combine's range then starts at {made}. --setParameterRanges r={low},<top> gives the range, and --setParameters r=<value> a start in it",
                low = g(low, 6)
            ));
        }
    }
    // Combine makes the dataset before the method runs, with the nuisances in the ranges they are made with; the
    // fits of FitDiagnostics and MultiDimFit then take the ranges away. The goodness of fit draws its own toys
    let ranged = prepared(card.as_ref(), &model, &o, snapshot.as_ref(), false)?;
    let (lo, hi) = ranged.bounds[ranged.primary_poi()];
    if lo == hi {
        return Err(format!("{}'s range holds one value, {}: there is nothing to fit or to scan", ranged.poi, g(lo, 6)));
    }
    // r from above 0: where a scan starts. A fit of r, and a dataset, with its range away from 0 are not Combine's
    // anywhere else yet (except Wave 2/4 methods that naturally take arbitrary positive rMin).
    let allow_pos_rmin = matches!(
        o.method.as_str(),
        "HybridNew"
            | "FeldmanCousins"
            | "GenerateOnly"
            | "BayesianSimple"
            | "BayesianToyMC"
            | "MarkovChainMC"
            | "ChannelCompatibilityCheck"
    ) || o.signal_for_significance_given
        || (o.method == "MultiDimFit"
            && matches!(
                o.algo.as_str(),
                "grid" | "cross" | "contour2d" | "random" | "fixed" | "fromfile"
            ));
    if unique_redefined.is_empty() && !has_custom_model && !o.snapshot_loaded && lo > 0.0 && !allow_pos_rmin {
        return Err(format!("a range of r from above 0 ({} to {}): not supported yet, but for the grid of MultiDimFit", g(lo, 6), g(hi, 6)));
    }
    if !fits || fitted_asimov {
        stranded(&ranged)?;
    }
    let data = if matches!(
        o.method.as_str(),
        "GoodnessOfFit" | "GenerateOnly" | "HybridNew" | "FeldmanCousins" | "BayesianToyMC"
    ) && o.toys_file.is_none()
        && o.toys != -1
    {
        ranged
    } else {
        dataset(&ranged, &o)?
    };
    let model = if fits {
        let mut m = prepared(card.as_ref(), &model, &o, snapshot.as_ref(), true)?;
        stranded(&m)?;
        (m.n_obs, m.gobs, m.bb_gobs, m.initial) = (data.n_obs, data.gobs, data.bb_gobs, data.initial);
        m
    } else {
        data
    };
    match o.method.as_str() {
        "AsymptoticLimits" => asymptotic(&model, &o, &card_path)?,
        "Significance" | "ProfileLikelihood" => significance(&model, &o, &card_path)?,
        "FitDiagnostics" | "MaxLikelihoodFit" => fit_diagnostics(&model, raw_card.as_ref(), &o, &card_path)?,
        "MultiDimFit" => multidimfit(&model, &o, &card_path)?,
        "HybridNew" => hybrid_new(&model, &o, &card_path)?,
        "FeldmanCousins" => feldman_cousins(&model, &o, &card_path)?,
        "GenerateOnly" => generate_only(&model, &o, &card_path)?,
        "BayesianSimple" => bayesian_simple_method(&model, &o, &card_path)?,
        "BayesianToyMC" => bayesian_toy_mc_method(&model, &o, &card_path)?,
        "MarkovChainMC" => markov_chain_mc_method(&model, &o, &card_path)?,
        "ChannelCompatibilityCheck" => channel_compatibility_check_method(&model, &o, &card_path)?,
        _ => goodness_of_fit(&model, &o, &card_path)?,
    }
    Ok(0)
}
