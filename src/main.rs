//! `hep-combine` command-line binary.
//!
//! Subcommands, option schemas, required flags, positional arities, usage synopses, and dispatch
//! handlers are defined in one single source of truth ([`COMMANDS`]) and rendered dynamically by
//! [`render_usage`] (`ARCH-08`, `CLI-24`). CMS Combine drop-in CLI invocations (`hep-combine combine ...`
//! or symlink `combine ...`) dispatch directly to [`hep_combine::combine_cli::main`].

// Without the plots feature a command stops where it would draw, and what it read for the plot goes unused.
#![cfg_attr(not(feature = "plots"), allow(dead_code, unused_variables))]

use std::path::{Path, PathBuf};
use std::process::ExitCode;

use serde_json::{json, Map, Value};

use hep_combine::backend::{Backend, EnsembleMonitor};
use hep_combine::combine_cli::{self, BinnedJsonKind};
use hep_combine::diagnostics::{self, FitDiagnosticsOptions, ProfileDiagnosticsOptions};
use hep_combine::discrete::{self, DiscreteModel, EnvelopeStrategy};
use hep_combine::impacts::{self, ImpactApprox};
use hep_combine::multidim::{self, MultiDimAlgo};
use hep_combine::parametric::{self, ParametricChannel, ParametricFitOptions};
#[cfg(feature = "plots")]
use hep_combine::plots::{self, Group};
use hep_combine::pyfmt::g;
use hep_combine::selector::{self, ParamRef};
use hep_combine::stats::{self, LimitRule, LimitsOptions, SignificanceOptions};
use hep_combine::toys::{self, HybridRule, TestStatKind, ToyMode};
use hep_combine::unfolding::{self, UnfoldConfig, UnfoldResult};
use hep_combine::workspace::{self, CompileOptions};
use hep_combine::{
    bayesian, cards, ccc, datacard, fast_scan, global_impacts, gof_extra, hs3, html_viewer, krylov,
    lint, names, physics_model, postfit_shapes, print, provenance, pulls, quiet, quirks, shapes,
    signal_grid, simplified, snapshot, transfer, validate, zscore, Datacard, FitResult, Model,
};

/// Distinct exit code for fit / numerical / interval non-convergence (CLI usage errors use exit 2; runtime/IO errors use exit 1).
const EXIT_FIT_FAILED: u8 = 3;

/// Positional argument count rules for a native subcommand in [`COMMANDS`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PositionalArity {
    /// Exactly one positional argument (`<card>` / `<file>`).
    One,
    /// One or more positional arguments (`<card> [<card> ...]`).
    Many,
    /// Zero or one positional arguments.
    ZeroOrOne,
    /// Exactly one positional argument, or zero when `flag` is provided (e.g. `hybrid-limits --from-grid`).
    OneOrZeroIfOption(&'static str),
}

/// Single source of truth describing one native `hep-combine` subcommand (`ARCH-08`, `CLI-24`).
struct CommandSpec {
    name: &'static str,
    handler: fn(&Args) -> Result<u8, String>,
    /// What follows the name in the usage text.
    synopsis: &'static str,
    /// The options allowed, in groups separated by spaces: `--name=` takes a value, `--name` is a flag.
    options: &'static [&'static str],
    required_options: &'static [&'static str],
    arity: PositionalArity,
}

impl CommandSpec {
    /// Every option allowed, and whether it takes a value.
    fn options(&self) -> impl Iterator<Item = (&'static str, bool)> {
        self.options
            .iter()
            .flat_map(|group| group.split(' '))
            .map(|option| match option.strip_suffix('=') {
                Some(name) => (name, true),
                None => (option, false),
            })
    }
}

const OPTION_DOCS: &str = "\
options:
  -V, --version       print hep-combine version and exit
  --quirks list       list all documented CMS Combine quirks and exit
  --provenance        fit, limits, significance: attach SHA-256 run provenance metadata to output/JSON
  --mass M            value of $MASS in shapes lines (default 120; also mass key for plot-gof)
  --model SPEC        built-in Combine PhysicsModel name (e.g. multiSignalModel, cVcF, interferenceModel, stxs_eft)
  --po OPT            physics option passed to --model (repeatable, as text2workspace --PO)
  --model-file FILE   declarative TOML/JSON physics model file
  --abcd-spec FILE    wire 4-region ABCD or CR->SR transfer-factor TOML/JSON spec into any binned model command
  --unfold-pois LIST  wire comma-separated unfolding truth POIs into any binned model command
  --mask SPEC         mask channels via mask_<ch>=1 or ch1,ch2 (repeatable)
  --max-kappa K       lint, validate: report lnN factors beyond xK (default 3)
  --fix name=value    fit, fast-scan: hold/set a parameter, e.g. r=0 (repeatable)
  --freeze SEL        fit, diagnostics, postfit-shapes: freeze parameters (supports rgx{}, allConstrainedNuisances, prop_bin*)
  --freeze-groups G   fit, diagnostics: freeze nuisance groups (supports ^grp complement, autoMCStats)
  --starts N          fit: also fit from N random starting points and list every distinct minimum
  --json FILE         write structured JSON output here
  --official-json F   validate: write ValidateDatacards.py's validation.json (its eleven checks) here
  --print-level N     validate: 0 nothing, 1 counts (default), 2 and 3 more detail, as ValidateDatacards.py
  --check-uncert-over X    validate: largeNormEff above this fraction (default 0.1, as --checkUncertOver)
  --report-sig-under X     validate: smallSignalProc below this fraction (default 0.001, as --reportSigUnder)
  --report-bin-err-over X  validate: largeBinError above this relative error (default 2, as --reportBinErrOver)
  --cl CL             limits, hybrid-limits, feldman-cousins, contour: confidence level
  --blind             limits: expected only, from the pre-fit Asimov (Combine's --run blind)
  --qtilde 0|1        limits: bounded LHC q_tilde_mu (1, default) or unbounded ATLAS q_mu (0)
  --rule CLs|Pmu      limits, hybrid-limits: exclusion rule (CLs default, or Pmu; CLsplusb refused per IR-06)
  --signal-for-expected R  limits: signal strength of expected-limit Asimov dataset (default 0)
  --single-point R    limits: evaluate CLs/Pmu at a single signal strength R
  --uncapped          significance: signed significance allowing negative Z for deficits
  --pvalue            significance, hybrid-limits: highlight one-sided p-value alongside Z
  --null-signal R     significance: null-hypothesis signal strength mu0 (default 0)
  --expected          significance, impacts, hybrid-limits: compute expected sensitivity / quantile bands
  --expect-signal R   the r of that Asimov dataset (default 1)
  --out DIR|FILE      output directory (diagnostics, impacts, batch-script) or file (combine-cards, postfit-shapes, scan, contour, toys, plot-*)
  --toys N            diagnostics (default 0), postfit-shapes (default 0), gof (200), hybrid-limits (500), feldman-cousins (500), toys: number of toys/draws
                      diagnostics: 0 propagates yield uncertainties linearly (J C J^T); N > 0 takes them from N parameter draws,
                      as Combine's --saveWithUncertainties does (use 2000 to compare uncertainties or Z-scores with Combine)
  --no-linearity-check  diagnostics: with --toys 0, do not check the linear yield uncertainties against 1000 parameter draws
  --seed S            diagnostics (default 1), gof, hybrid-limits, feldman-cousins, contour, toys, batch-script: RNG seed
  --groups SPEC       diagnostics: TOML file; breakdown: comma-separated nuisance group list
  --skip-sb           diagnostics: background-only fit only
  --do95              diagnostics: compute 95% CL POI profile-likelihood interval in addition to 68%
  --init-from-bonly   diagnostics: initialize S+B fit from B-only nuisance parameters
  --save-norms        diagnostics: include correlated per-(channel, process) normalizations in diagnostics.json
  --no-plots          diagnostics: no stack or pull plots
  --format F          diagnostics, impacts: pdf (default), png, svg; pulls: text (default), markdown, latex, json
  --r-min R           fit, limits, significance, diagnostics, impacts, scan, hybrid-limits, feldman-cousins, contour, abcd: lower bound of POI
  --r-max R           fit, scan, hybrid-limits, feldman-cousins, contour: upper bound of POI
  --points N          scan (50), fast-scan (51), feldman-cousins (25), contour (50): number of scan points
  --n-sigma S         fast-scan: scan half-width in prior standard deviations (default 3)
  --match PAT         fast-scan: regex filter of parameters to scan (repeatable)
  --exclude PAT       fast-scan: regex filter of parameters to exclude (repeatable)
  --covariance        postfit-shapes: write bin-by-bin and process-by-process covariance/correlation matrices
  --pull-def DEF      pulls: relDiffAsymErrs (default), diffPullAsym, unconstPullAsym, compatAsym
  --sort KEY          pulls: abs_pull (default), constraint, impact, name
  --top N             impacts (default 30), pulls: number of parameters to show
  --no-prune          combine-cards: keep zero-effect systematics instead of pruning them
  --xc REGEX          combine-cards: exclude channels matching regex (repeatable)
  --ic REGEX          combine-cards: include only channels matching regex (repeatable)
  --breakdown SPEC    scan: comma-separated nuisance groups; plot-scan: label=file.json overlay (repeatable)
  --plot FILE         gof, hybrid-limits: render distribution plot (.pdf, .svg, .png)
  --title TEXT        plot-scan, plot-gof, contour: optional plot title/subtitle
  --xsec FILE         plot-limits: CSV of mass,xsec [fb] for the parent (exponential interpolation, as XsecTool)
  --br B              plot-limits: branching fraction applied to the cross-section (default 1)
  --process P         plot-limits: axis labels and ranges: generic (default), TChiWZ, TSlepSlep
  --bands             plot-limits: 1D plot of the bands against dM instead of the 2D map
  --expected-only     plot-limits: no observed limit
  --lumi TEXT         plot-limits: e.g. \"138 fb$^{-1}$ (13 TeV)\"
  --note TEXT         plot-limits: small red note in the corner (e.g. 'demonstration')
  --pois p1,p2,...    unfold, contour: comma-separated POI names
  --order 0|1|2       unfold: Tikhonov derivative order (default 2)
  --delta D           unfold: Tikhonov Gaussian regularization width delta (tau = 1/delta^2)
  --scan-deltas LIST  unfold: comma-separated delta grid for parallel regularization & L-curve scan
  --widths LIST       unfold: comma-separated physical truth bin widths
  --bias-truth LIST   unfold: comma-separated injected truth POI values for Asimov bias closure test
  --no-negative       unfold: constrain truth POIs >= 0 (default allows negative POIs, matching library)
  --allow-negative    unfold: allow truth POIs to float negative (default; kept for compatibility)
  --test-stat STAT    hybrid-limits, batch-script: LHC (default), LEP, TEV, LHCFC, Profile, MLZ
  --mode MODE         hybrid-limits, feldman-cousins, toys, batch-script: frequentist (default), prior, no-syst
  --grid-out FILE     hybrid-limits: save HybridNewGrid JSON here
  --from-grid FILE    hybrid-limits: load and merge saved HybridNewGrid JSON file(s) (repeatable)
  --c0 VAL            lee: Gross-Vitells reference upcrossing threshold c0 (default 1.0)
  --z-max Z           lee: override peak local significance Z_max
  --algo ALGO         contour: contour2d (default), grid, cross, fixed, random, none, singles, mus
  --sm X,Y            contour: reference Standard Model (or fixed-point) coordinates
  --float-other-pois  contour: float non-scanned model POIs
  --fast-scan         contour: hold nuisances fixed at global best fit during scan
  --r R               toys: signal strength at which to generate toys (default 1.0)
  --spec FILE         abcd: TOML/JSON ABCD or transfer-factor specification file
  --backend B         gof, hybrid-limits, feldman-cousins: where the fits of toys run: cpu (default), gpu, metal, cuda, reference
                      (all but cpu need a build with --features gpu); batch-script: condor or slurm
  --command CMD       batch-script: worker command template
  --grid-points LIST  batch-script: comma-separated signal-strength grid points
  --name NAME         batch-script: campaign / job name (default hybrid_grid)
  --ws NAME           inspect-workspace, parametric-fit, envelope-scan, bias-study, limits, significance: RooWorkspace key
  --export-hs3 FILE   inspect-workspace: write HS3 v0.2 JSON representation of workspace
  --data NAME         parametric-fit, envelope-scan, bias-study, limits, significance: dataset override in workspace
  --snapshot NAME     parametric-fit: apply named snapshot stored in workspace before fitting
  --sumw2             parametric-fit: compute RooFit-compatible SumW2Error(true) sandwich covariance
  --asymptotic-error  parametric-fit: compute exact Huber-White / Langenbruch sandwich covariance H^-1 J H^-1 (RooFit AsymptoticError)
  --strategy STRAT    parametric-fit, envelope-scan, bias-study: auto (default), exhaustive, coord, bnb
  --channel CH        parametric-fit --plot: channel name or 0-based index to plot
  --bins N            parametric-fit --plot: histogram bin count for unbinned channels (default 40)
  --log-y             parametric-fit --plot: use logarithmic y-axis on upper fit panel
  --poi NAME          envelope-scan, bias-study: target parameter of interest
  --min LO  --max HI  envelope-scan: explicit scan window bounds
  --stat-only         envelope-scan: freeze constrained nuisances while keeping discrete indices floating
  --inject LIST       bias-study: comma-separated injected signal strengths (default 0,1)
  --truth LIST        bias-study: comma-separated truth PDF indices or names (default: all active combos)
  --fit-fixed         bias-study: also fit every fixed candidate combo alongside the discrete envelope
  --threshold VAL     bias-study: |median pull| pass threshold (default 0.14)
  --tol T             krylov-fit: stopping EDM tolerance (default 1e-6)
  --max-iter N        krylov-fit: maximum outer trust-region Newton-CG iterations (default 100)
  --krylov            global-impacts: use matrix-free Krylov fit & single PCG adjoint solve
  --to-hs3 FILE       hs3: export model to binned HS3 v0.2 JSON
  --to-pyhf FILE      hs3: export model to ATLAS/HEPData pyhf v1.0.0 JSON
  --patch FILE        hs3: apply RFC 6902 JSON patch or patchset to a pyhf workspace
  --fit               hs3, simplified: run maximum-likelihood fit
  --limits            hs3, simplified: compute asymptotic CLs upper limits
  --significance      simplified, hybrid-limits: compute discovery significance (toy-based q0 for hybrid-limits)
  --allow-clamp       simplified: opt into SLv2 clamping of unrepresentable skewness/correlations (emits warnings)
  --method M          bayesian: simple, toymc, mcmc (MH), or hmc (preconditioned HMC, default)
  --prior P           bayesian: flat (default), jeffreys, or log-uniform
  --interval I        bayesian: upper (default), central, or hpd
  --chains N          bayesian: number of parallel MCMC/HMC chains (default 4)
  --samples N         bayesian: retained samples per chain (default 2000)
  --burn-in N         bayesian: warmup/burn-in steps per chain (default 500)
  --chains-json FILE  bayesian: write per-chain diagnostic JSON (debugChains.py replacement)
  --group SPEC        ccc: channel grouping NAME=PATTERN or PATTERN (repeatable)
  --fixed-r X         ccc: hold nominal common signal strength fixed at X
  --min-lnn X         prune-card: drop lnN entries with max(|kappa - 1|) < X (default 0.005)
  --drop-zero-bkg     prune-card: drop zero-rate background cells
  --csv FILE          prune-card: write tidy per-(channel, process) CSV table
  --grid FILE         signal-grid: JSON specification of signal points to scan
  --no-limits         signal-grid: skip asymptotic upper limits
  --no-significance   signal-grid: skip observed and expected discovery significances
  --serial            signal-grid: evaluate signal points sequentially instead of in parallel";

/// The options that change a binned model once it is loaded ([`apply_model_options`]).
const MODEL_OPTIONS: &str = "--model= --po= --model-file= --abcd-spec= --unfold-pois= --mask=";

/// The default of a command: exactly one positional argument and no required option.
const ONE_CARD: CommandSpec = CommandSpec {
    name: "",
    handler: |_| Ok(0),
    synopsis: "",
    options: &[],
    required_options: &[],
    arity: PositionalArity::One,
};

/// Every native subcommand (`ARCH-08`, `CLI-24`).
const COMMANDS: &[CommandSpec] = &[
    CommandSpec {
        name: "summary",
        handler: summary_cmd,
        synopsis: "<card>",
        options: &["--mass="],
        ..ONE_CARD
    },
    CommandSpec {
        name: "lint",
        handler: lint_cmd,
        synopsis: "<card> [--max-kappa 3]",
        options: &["--mass= --max-kappa="],
        ..ONE_CARD
    },
    CommandSpec {
        name: "validate",
        handler: validate_cmd,
        synopsis: "<card> [--json FILE] [--official-json FILE] [--print-level 1] [--check-uncert-over 0.1]\n                              [--report-sig-under 0.001] [--report-bin-err-over 2] [--max-kappa 3]",
        options: &[
            "--mass= --json= --official-json= --print-level= --check-uncert-over=",
            "--report-sig-under= --report-bin-err-over= --max-kappa=",
        ],
        ..ONE_CARD
    },
    CommandSpec {
        name: "fit",
        handler: fit_cmd,
        synopsis: "<card> [--model SPEC] [--po OPT] [--model-file FILE] [--abcd-spec FILE] [--unfold-pois LIST] [--mask SPEC] [--r-min R] [--r-max R]\n                              [--fix r=0] [--freeze SEL] [--freeze-groups GRP] [--starts N] [--json out.json] [--provenance]",
        options: &[
            MODEL_OPTIONS,
            "--mass= --r-min= --r-max= --fix= --freeze= --freeze-groups= --starts= --json=",
            "--provenance",
        ],
        ..ONE_CARD
    },
    CommandSpec {
        name: "limits",
        handler: limits_or_significance_cmd,
        synopsis: "<card> [<card> ...] [--model SPEC] [--po OPT] [--model-file FILE] [--abcd-spec FILE] [--unfold-pois LIST] [--mask SPEC] [--r-min R]\n                              [--qtilde 0|1] [--rule CLs|Pmu] [--signal-for-expected R] [--single-point R]\n                              [--json limits.json] [--provenance] [--blind] [--cl 0.95]",
        options: &[
            MODEL_OPTIONS,
            "--mass= --ws= --data= --r-min= --cl= --blind --qtilde= --rule=",
            "--signal-for-expected= --single-point= --json= --provenance",
        ],
        arity: PositionalArity::Many,
        ..ONE_CARD
    },
    CommandSpec {
        name: "significance",
        handler: limits_or_significance_cmd,
        synopsis: "<card> [<card> ...] [--model SPEC] [--po OPT] [--model-file FILE] [--abcd-spec FILE] [--unfold-pois LIST] [--mask SPEC] [--r-min R]\n                              [--uncapped] [--pvalue] [--null-signal R] [--expected [--expect-signal 1]] [--json out.json] [--provenance]",
        options: &[
            MODEL_OPTIONS,
            "--mass= --ws= --data= --r-min= --uncapped --pvalue --null-signal= --expected",
            "--expect-signal= --json= --provenance",
        ],
        arity: PositionalArity::Many,
        ..ONE_CARD
    },
    CommandSpec {
        name: "diagnostics",
        handler: diagnostics_cmd,
        synopsis: "<card> --out DIR [--model SPEC] [--po OPT] [--model-file FILE] [--abcd-spec FILE] [--unfold-pois LIST] [--mask SPEC] [--r-min R]\n                              [--toys N] [--seed S] [--groups groups.toml] [--skip-sb] [--robust-hesse] [--profile-nuisances]\n                              [--freeze SEL] [--freeze-groups GRP] [--do95] [--init-from-bonly] [--save-norms] [--no-plots] [--no-linearity-check]",
        options: &[
            MODEL_OPTIONS,
            "--mass= --r-min= --out= --toys= --seed= --groups= --skip-sb --robust-hesse",
            "--profile-nuisances --freeze= --freeze-groups= --do95 --init-from-bonly --save-norms",
            "--no-plots --no-linearity-check --format=",
        ],
        required_options: &["--out"],
        ..ONE_CARD
    },
    CommandSpec {
        name: "impacts",
        handler: impacts_cmd,
        synopsis: "<card> --out DIR [--model SPEC] [--po OPT] [--model-file FILE] [--abcd-spec FILE] [--unfold-pois LIST] [--mask SPEC]\n                              [--poi P1[,P2,...]] [--approx profile|hesse|robust|linear-exact|linear-newton] [--r-min 0] [--expected [--expect-signal 1]] [--top 30]",
        options: &[
            MODEL_OPTIONS,
            "--mass= --out= --poi= --approx= --r-min= --expected --expect-signal= --top=",
            "--format=",
        ],
        required_options: &["--out"],
        ..ONE_CARD
    },
    CommandSpec {
        name: "combine-cards",
        handler: combine_cards_cmd,
        synopsis: "[label=]card1.txt [label=]card2.txt ... [--out FILE] [--no-prune] [--xc REGEX] [--ic REGEX]",
        options: &["--out= --no-prune --xc= --ic="],
        arity: PositionalArity::Many,
        ..ONE_CARD
    },
    CommandSpec {
        name: "breakdown",
        handler: breakdown_cmd,
        synopsis: "<card> [--groups g1,g2,...] [--mass M] [--json FILE]",
        options: &["--groups= --abcd-spec= --unfold-pois= --mass= --json="],
        ..ONE_CARD
    },
    CommandSpec {
        name: "fast-scan",
        handler: fast_scan_cmd,
        synopsis: "<card> [--points 51] [--n-sigma 3] [--match PAT] [--exclude PAT] [--fix p=v] [--mass M] [--json FILE]",
        options: &[
            "--points= --n-sigma= --match= --exclude= --fix= --abcd-spec= --unfold-pois= --mass=",
            "--json=",
        ],
        ..ONE_CARD
    },
    CommandSpec {
        name: "postfit-shapes",
        handler: postfit_shapes_cmd,
        synopsis: "<card> --out shapes.root [--toys N] [--covariance] [--freeze p1,p2] [--json summary.json] [--mass M]",
        options: &[
            "--out= --toys= --covariance --freeze= --abcd-spec= --unfold-pois= --json= --mass=",
        ],
        required_options: &["--out"],
        ..ONE_CARD
    },
    CommandSpec {
        name: "pulls",
        handler: pulls_cmd,
        synopsis: "<card> [--pull-def relDiffAsymErrs|diffPullAsym|unconstPullAsym|compatAsym] [--combine-bug-compat] [--profile-nuisances]\n                              [--sort abs_pull|constraint|impact|name] [--format text|markdown|latex|json] [--top N] [--mass M]",
        options: &[
            "--pull-def= --combine-bug-compat --profile-nuisances --sort= --format= --top=",
            "--abcd-spec= --unfold-pois= --mass=",
        ],
        ..ONE_CARD
    },
    CommandSpec {
        name: "scan",
        handler: scan_cmd,
        synopsis: "<card> [--model SPEC] [--po OPT] [--model-file FILE] [--mask SPEC]\n                              [--points 50] [--r-min X] [--r-max Y] [--breakdown grp1,grp2,...]\n                              [--out scan.pdf] [--json scan.json] [--mass M]",
        options: &[
            MODEL_OPTIONS,
            "--points= --r-min= --r-max= --breakdown= --out= --json= --mass=",
        ],
        ..ONE_CARD
    },
    CommandSpec {
        name: "plot-scan",
        handler: plot_scan_cmd,
        synopsis: "<scan.json> --out FILE [--breakdown label=file.json] [--title TEXT]",
        options: &["--out= --breakdown= --title="],
        required_options: &["--out"],
        ..ONE_CARD
    },
    CommandSpec {
        name: "gof",
        handler: gof_cmd,
        synopsis: "<card> [--algo saturated|ks|ad] [--toys 200] [--seed 1] [--mass M] [--backend cpu|gpu] [--json gof.json] [--plot gof.pdf]",
        options: &[
            "--algo= --toys= --seed= --abcd-spec= --unfold-pois= --mask= --mass= --backend= --json= --plot=",
        ],
        ..ONE_CARD
    },
    CommandSpec {
        name: "plot-gof",
        handler: plot_gof_cmd,
        synopsis: "<gof.json> --out FILE [--mass M] [--title TEXT]",
        options: &["--out= --mass= --title="],
        required_options: &["--out"],
        ..ONE_CARD
    },
    CommandSpec {
        name: "plot-limits",
        handler: plot_limits_cmd,
        synopsis: "<limits.json> --out FILE [--xsec xsec.csv] [--br 1] [--process generic] [--bands]\n                              [--expected-only] [--lumi TEXT] [--note TEXT]",
        options: &["--out= --xsec= --br= --process= --bands --expected-only --lumi= --note="],
        required_options: &["--out"],
        ..ONE_CARD
    },
    CommandSpec {
        name: "unfold",
        handler: unfold_cmd,
        synopsis: "<card> --pois p1,p2,... [--order 0|1|2] [--delta D] [--scan-deltas d1,d2,...]\n                              [--widths w1,w2,...] [--bias-truth v1,v2,...] [--no-negative] [--allow-negative] [--mass M] [--json FILE]",
        options: &[
            "--pois= --order= --delta= --scan-deltas= --widths= --bias-truth= --no-negative",
            "--allow-negative --model= --po= --model-file= --abcd-spec= --mask= --mass= --json=",
        ],
        required_options: &["--pois"],
        ..ONE_CARD
    },
    CommandSpec {
        name: "hybrid-limits",
        handler: hybrid_limits_cmd,
        synopsis: "<card> [--test-stat LHC|LEP|TEV|LHCFC|Profile|MLZ] [--mode frequentist|prior|no-syst]\n                              [--rule CLs|Pmu] [--toys 500] [--cl 0.95] [--expected] [--significance] [--pvalue] [--r-min X] [--r-max Y] [--seed S]\n                              [--grid-out FILE] [--from-grid FILE] [--plot FILE] [--mass M] [--backend cpu|gpu] [--json FILE]",
        options: &[
            MODEL_OPTIONS,
            "--test-stat= --mode= --rule= --toys= --cl= --expected --significance --pvalue",
            "--r-min= --r-max= --seed= --grid-out= --from-grid= --plot= --mass= --backend= --json=",
        ],
        arity: PositionalArity::OneOrZeroIfOption("--from-grid"),
        ..ONE_CARD
    },
    CommandSpec {
        name: "feldman-cousins",
        handler: feldman_cousins_cmd,
        synopsis: "<card> [--cl 0.90] [--toys 500] [--points 25] [--r-min X] [--r-max Y]\n                              [--mode frequentist|prior|no-syst] [--seed S] [--mass M] [--backend cpu|gpu] [--json FILE]",
        options: &[
            MODEL_OPTIONS,
            "--cl= --toys= --points= --r-min= --r-max= --mode= --seed= --mass= --backend= --json=",
        ],
        ..ONE_CARD
    },
    CommandSpec {
        name: "lee",
        handler: lee_cmd,
        synopsis: "<scan.json> [--c0 1.0] [--z-max Z] [--json FILE]",
        options: &["--c0= --z-max= --json="],
        ..ONE_CARD
    },
    CommandSpec {
        name: "contour",
        handler: contour_cmd,
        synopsis: "<card> [--pois p1,p2] [--model SPEC] [--po OPT] [--model-file FILE]\n                              [--algo contour2d|grid|cross|fixed|random] [--points N] [--sm X,Y]\n                              [--float-other-pois] [--fast-scan] [--out FILE] [--mass M] [--json FILE]",
        options: &[
            MODEL_OPTIONS,
            "--pois= --algo= --points= --sm= --float-other-pois --fast-scan --r-min= --r-max=",
            "--cl= --seed= --title= --out= --mass= --json=",
        ],
        ..ONE_CARD
    },
    CommandSpec {
        name: "toys",
        handler: toys_cmd,
        synopsis: "<card> --toys N [--r 1.0] [--mode frequentist|prior|no-syst] [--seed S] [--mass M] --out FILE",
        options: &[MODEL_OPTIONS, "--toys= --r= --mode= --seed= --mass= --out="],
        required_options: &["--out", "--toys"],
        ..ONE_CARD
    },
    CommandSpec {
        name: "abcd",
        handler: abcd_cmd,
        synopsis: "<card> --spec FILE [--mass M] [--json FILE]",
        options: &[
            "--spec= --model= --po= --model-file= --unfold-pois= --mask= --r-min= --mass= --json=",
        ],
        required_options: &["--spec"],
        ..ONE_CARD
    },
    CommandSpec {
        name: "batch-script",
        handler: batch_script_cmd,
        synopsis: "--backend condor|slurm --command CMD --grid-points r1,r2,... --out DIR [--name NAME]",
        options: &[
            "--backend= --command= --grid-points= --out= --name= --toys= --jobs-per-point=",
            "--seed= --test-stat= --mode= --rule= --cl= --threads= --walltime= --partition=",
            "--memory-mb=",
        ],
        required_options: &["--out", "--backend", "--grid-points"],
        arity: PositionalArity::ZeroOrOne,
    },
    CommandSpec {
        name: "inspect-workspace",
        handler: inspect_workspace_cmd,
        synopsis: "<file> [--ws NAME] [--export-hs3 OUT.json] [--json]",
        options: &["--ws= --export-hs3= --json"],
        ..ONE_CARD
    },
    CommandSpec {
        name: "parametric-fit",
        handler: parametric_fit_cmd,
        synopsis: "<file> [--ws NAME] [--data NAME] [--pois LIST] [--fix p=v] [--r-min X] [--r-max X]\n                              [--mass M] [--snapshot NAME] [--sumw2] [--asymptotic-error] [--strategy auto|exhaustive|coord|bnb]\n                              [--json OUT] [--plot OUT] [--channel CH] [--bins N] [--log-y]",
        options: &[
            "--ws= --data= --pois= --fix= --r-min= --r-max= --mass= --snapshot= --sumw2",
            "--asymptotic-error --strategy= --json= --plot= --channel= --bins= --log-y",
        ],
        ..ONE_CARD
    },
    CommandSpec {
        name: "envelope-scan",
        handler: envelope_scan_cmd,
        synopsis: "<file> [--ws NAME] [--data NAME] [--poi NAME] [--min LO] [--max HI] [--points N]\n                              [--strategy auto|exhaustive|coord|bnb] [--fix p=v] [--stat-only] [--mass M]\n                              [--json OUT] [--plot OUT]",
        options: &[
            "--ws= --data= --poi= --min= --max= --points= --strategy= --fix= --stat-only --mass=",
            "--json= --plot=",
        ],
        ..ONE_CARD
    },
    CommandSpec {
        name: "bias-study",
        handler: bias_study_cmd,
        synopsis: "<file> [--ws NAME] [--data NAME] [--poi NAME] [--toys N] [--inject 0,1]\n                              [--truth LIST] [--fit-fixed] [--fix p=v] [--strategy auto|exhaustive|coord|bnb]\n                              [--seed S] [--threshold 0.14] [--mass M] [--json OUT] [--plot OUT]",
        options: &[
            "--ws= --data= --poi= --toys= --inject= --truth= --fit-fixed --fix= --strategy=",
            "--seed= --threshold= --mass= --json= --plot=",
        ],
        ..ONE_CARD
    },
    CommandSpec {
        name: "krylov-fit",
        handler: krylov_fit_cmd,
        synopsis: "<card> [--fix p=v] [--tol T] [--max-iter N] [--r-min X] [--r-max X] [--mass M] [--json OUT]",
        options: &[
            "--fix= --tol= --max-iter= --r-min= --r-max= --abcd-spec= --unfold-pois= --mass=",
            "--json=",
        ],
        ..ONE_CARD
    },
    CommandSpec {
        name: "global-impacts",
        handler: global_impacts_cmd,
        synopsis: "<card> [--poi NAME] [--groups groups.toml] [--r-min X] [--r-max X] [--mask SPEC] [--krylov] [--mass M] [--json OUT]",
        options: &[
            "--poi= --groups= --r-min= --r-max= --abcd-spec= --unfold-pois= --mask= --krylov",
            "--mass= --json=",
        ],
        ..ONE_CARD
    },
    CommandSpec {
        name: "hs3",
        handler: hs3_cmd,
        synopsis: "<input> [--to-hs3 OUT] [--to-pyhf OUT] [--patch FILE] [--name NAME] [--fit] [--limits] [--mass M] [--json OUT]",
        options: &["--to-hs3= --to-pyhf= --patch= --name= --fit --limits --mass= --json="],
        ..ONE_CARD
    },
    CommandSpec {
        name: "simplified",
        handler: simplified_cmd,
        synopsis: "<input> [--toys N] [--seed S] [--mask SPEC] [--allow-clamp] [--json OUT] [--mode sl1|sl2] [--fit] [--limits] [--significance] [--mass M]",
        options: &[
            "--toys= --seed= --mask= --allow-clamp --json= --mode= --fit --limits --significance",
            "--mass=",
        ],
        ..ONE_CARD
    },
    CommandSpec {
        name: "bayesian",
        handler: bayesian_cmd,
        synopsis: "<card> [--method simple|toymc|mcmc|hmc] [--prior flat|jeffreys|log-uniform]\n                              [--interval upper|central|hpd] [--cl 0.95] [--chains N] [--samples N] [--burn-in N]\n                              [--toys N] [--seed S] [--r-min X] [--r-max X] [--mass M] [--json OUT] [--chains-json OUT]",
        options: &[
            "--method= --prior= --interval= --cl= --chains= --samples= --burn-in= --toys= --seed=",
            "--r-min= --r-max= --abcd-spec= --unfold-pois= --mass= --json= --chains-json=",
        ],
        ..ONE_CARD
    },
    CommandSpec {
        name: "ccc",
        handler: ccc_cmd,
        synopsis: "<card> [--group NAME=PAT] [--r-min X] [--r-max X] [--fixed-r X] [--mass M] [--json OUT]",
        options: &[
            "--group= --r-min= --r-max= --fixed-r= --abcd-spec= --unfold-pois= --mass= --json=",
        ],
        ..ONE_CARD
    },
    CommandSpec {
        name: "html-report",
        handler: html_report_cmd,
        synopsis: "<card> --out report.html [--mode report|datacard|covariance] [--blind] [--mask SPEC] [--title T] [--mass M]",
        options: &["--out= --mode= --blind --mask= --title= --mass="],
        required_options: &["--out"],
        ..ONE_CARD
    },
    CommandSpec {
        name: "prune-card",
        handler: prune_card_cmd,
        synopsis: "<card> [--out pruned.txt] [--min-lnn 0.005] [--drop-zero-bkg] [--csv OUT] [--json OUT]",
        options: &["--out= --min-lnn= --drop-zero-bkg --csv= --json="],
        ..ONE_CARD
    },
    CommandSpec {
        name: "quirks",
        handler: quirks_cmd,
        synopsis: "[--json]   list all documented CMS Combine compatibility quirks (`combine --quirks strict|safe|list`)",
        options: &["--json"],
        arity: PositionalArity::ZeroOrOne,
        ..ONE_CARD
    },
    CommandSpec {
        name: "migrate",
        handler: migrate_cmd,
        synopsis: "[--json]   print a CMS Combine -> hep-combine migration cheat-sheet (flags, quirks, native commands)",
        options: &["--json"],
        arity: PositionalArity::ZeroOrOne,
        ..ONE_CARD
    },
    CommandSpec {
        name: "signal-grid",
        handler: signal_grid_cmd,
        synopsis: "<base-card> --grid <grid.json> [--out <results.json>] [--blind] [--r-min X] [--r-max Y]\n                              [--no-limits] [--no-significance] [--cl 0.95] [--qtilde 0|1] [--rule CLs|Pmu]\n                              [--expect-signal R] [--uncapped] [--serial] [--mass M]",
        options: &[
            "--grid= --out= --json= --blind --r-min= --r-max= --no-limits --no-significance --cl=",
            "--qtilde= --rule= --expect-signal= --uncapped --serial --mass=",
        ],
        required_options: &["--grid"],
        ..ONE_CARD
    },
];

/// Generate the top-level CLI usage text directly from [`COMMANDS`] so command registration,
/// validation, dispatch, and help output can never drift (`ARCH-08`, `CLI-24`).
fn render_usage() -> String {
    let mut out = String::from("usage: hep-combine <command> <card> [options]\n\n");
    for spec in COMMANDS {
        out.push_str(&format!(
            "  hep-combine {:<15} {}\n",
            spec.name, spec.synopsis
        ));
    }
    out.push_str(
        "  hep-combine combine         -M <method> <card> [combine's flags]   (also: a link to hep-combine named combine)\n\n",
    );
    out.push_str(OPTION_DOCS);
    out
}

fn find_command_spec(name: &str) -> Option<&'static CommandSpec> {
    COMMANDS.iter().find(|spec| spec.name == name)
}

/// The command line, read: the command, its positional arguments, its options (in order) and its flags.
struct Args {
    command: String,
    positional: Vec<String>,
    options: Vec<(String, String)>,
    flags: Vec<String>,
}

impl Args {
    /// The last value given for `name`.
    fn get(&self, name: &str) -> Option<&str> {
        self.options
            .iter()
            .rev()
            .find(|(n, _)| n == name)
            .map(|(_, v)| v.as_str())
    }

    /// Every value given for `name`, in order.
    fn all(&self, name: &str) -> Vec<&str> {
        self.options
            .iter()
            .filter(|(n, _)| n == name)
            .map(|(_, v)| v.as_str())
            .collect()
    }

    fn strings(&self, name: &str) -> Vec<String> {
        self.all(name).into_iter().map(String::from).collect()
    }

    /// Every item of the comma-separated lists given for `name`, brace groups kept whole (`rgx{a{1,2}}`).
    fn list(&self, name: &str) -> Result<Vec<String>, String> {
        let mut items = Vec::new();
        for raw in self.all(name) {
            for part in selector::split_top_level(raw, ',')? {
                let trimmed = part.trim();
                if !trimmed.is_empty() {
                    items.push(trimmed.to_string());
                }
            }
        }
        Ok(items)
    }

    fn flag(&self, name: &str) -> bool {
        self.flags.iter().any(|f| f == name)
    }

    /// The value of `name` read as a number, if one is given.
    fn optional_number<T: std::str::FromStr>(&self, name: &str) -> Result<Option<T>, String> {
        self.get(name)
            .map(|v| {
                v.parse()
                    .map_err(|_| format!("{name}: not a valid value: {v}"))
            })
            .transpose()
    }

    /// The value of `name` read as a number, or `default`.
    fn number<T: std::str::FromStr>(&self, name: &str, default: T) -> Result<T, String> {
        Ok(self.optional_number(name)?.unwrap_or(default))
    }

    /// The comma-separated finite numbers of `name`, if it is given.
    fn numbers(&self, name: &str) -> Result<Option<Vec<f64>>, String> {
        self.get(name)
            .map(|raw| parse_csv_f64(name, raw))
            .transpose()
    }

    /// The value of `name`, or `default`, trimmed and in lower case.
    fn word(&self, name: &str, default: &str) -> String {
        self.get(name)
            .unwrap_or(default)
            .trim()
            .to_ascii_lowercase()
    }

    fn toy_mode(&self) -> Result<ToyMode, String> {
        match self.word("--mode", "frequentist").as_str() {
            "no-syst" | "nosyst" | "no-systematics" => Ok(ToyMode::NoSystematics),
            other => ToyMode::parse(other),
        }
    }

    fn mass(&self) -> &str {
        self.get("--mass").unwrap_or("120")
    }

    fn card(&self) -> &str {
        &self.positional[0]
    }

    /// `--out`, for the commands that require it.
    fn out(&self) -> &str {
        self.get("--out").expect("checked in parse_args")
    }

    /// Write `value` to the `--json` file, if one is asked for.
    fn save_json(&self, value: impl FnOnce() -> Value) -> Result<(), String> {
        if let Some(path) = self.get("--json") {
            write_json(Path::new(path), &value())?;
            println!("wrote {path}");
        }
        Ok(())
    }

    /// [`Args::save_json`], making the file's directory first.
    fn save_json_with_dirs(&self, value: impl FnOnce() -> Value) -> Result<(), String> {
        if let Some(path) = self.get("--json") {
            create_parent_dirs(Path::new(path))?;
        }
        self.save_json(value)
    }
}

fn parse_args(argv: &[String]) -> Result<Args, String> {
    let command = argv[0].clone();
    let Some(spec) = find_command_spec(&command) else {
        return Err(format!("unknown command {command}"));
    };
    let mut args = Args {
        command: command.clone(),
        positional: Vec::new(),
        options: Vec::new(),
        flags: Vec::new(),
    };
    let mut i = 1;
    while i < argv.len() {
        let word = &argv[i];
        i += 1;
        if !word.starts_with("--") {
            args.positional.push(word.clone());
            continue;
        }
        // --name value, --name=value, or --flag
        let (name, inline) = match word.split_once('=') {
            Some((n, v)) => (n.to_string(), Some(v.to_string())),
            None => (word.clone(), None),
        };
        let Some((_, takes_value)) = spec.options().find(|(n, _)| *n == name) else {
            return Err(format!("{command}: unknown option {name}"));
        };
        if !takes_value {
            if inline.is_some() {
                return Err(format!("{name} takes no value"));
            }
            args.flags.push(name);
            continue;
        }
        let value = match inline {
            Some(v) => v,
            None => {
                let v = argv.get(i).ok_or_else(|| format!("{word} needs a value"))?;
                i += 1;
                v.clone()
            }
        };
        args.options.push((name, value));
    }
    let zero_ok = match spec.arity {
        PositionalArity::ZeroOrOne => true,
        PositionalArity::OneOrZeroIfOption(opt) => args.get(opt).is_some(),
        PositionalArity::One | PositionalArity::Many => false,
    };
    if args.positional.is_empty() && !zero_ok {
        return Err(format!("{command}: expected a card"));
    }
    if args.positional.len() > 1 && spec.arity != PositionalArity::Many {
        return Err(format!("{command}: expected one card"));
    }
    for &req in spec.required_options {
        if args.get(req).is_none() {
            return Err(format!("{command}: {req} is required"));
        }
    }
    Ok(args)
}

fn print_warnings(warnings: &[String]) {
    for w in warnings {
        eprintln!("warning: {w}");
    }
}

/// Print the warnings that `shown` does not have yet, and add them to it.
fn print_new_warnings(shown: &mut Vec<String>, warnings: &[String]) {
    for w in warnings {
        if !shown.contains(w) {
            eprintln!("warning: {w}");
            shown.push(w.clone());
        }
    }
}

/// What a command says where it would draw, in a build without the plots feature.
#[cfg(not(feature = "plots"))]
fn no_plots(what: &str) -> Result<u8, String> {
    Err(format!(
        "{what}: hep-combine was built without the plots feature"
    ))
}

#[cfg(not(feature = "plots"))]
fn plot_cmd_without_plots(args: &Args) -> Result<u8, String> {
    no_plots(&args.command)
}

#[cfg(not(feature = "plots"))]
use self::{
    plot_cmd_without_plots as plot_scan_cmd, plot_cmd_without_plots as plot_gof_cmd,
    plot_cmd_without_plots as plot_limits_cmd,
};

fn read_text(path: &str) -> Result<String, String> {
    std::fs::read_to_string(path).map_err(|e| format!("{path}: {e}"))
}

fn read_json(path: &str) -> Result<Value, String> {
    serde_json::from_str(&read_text(path)?).map_err(|e| format!("{path}: {e}"))
}

/// Make the directory that `path` is in, if it names one.
fn create_parent_dirs(path: &Path) -> Result<(), String> {
    match path.parent() {
        Some(parent) if !parent.as_os_str().is_empty() => create_dirs(parent),
        _ => Ok(()),
    }
}

fn create_dirs(dir: &Path) -> Result<(), String> {
    std::fs::create_dir_all(dir).map_err(|e| format!("{}: {e}", dir.display()))
}

fn write_text(path: &Path, text: impl AsRef<[u8]>) -> Result<(), String> {
    std::fs::write(path, text).map_err(|e| format!("{}: {e}", path.display()))
}

/// Write `text` to the file `out`, making its directory first, and say so.
fn save_text_with_dirs(out: &str, text: &str) -> Result<(), String> {
    create_parent_dirs(Path::new(out))?;
    write_text(Path::new(out), text)?;
    println!("wrote {out}");
    Ok(())
}

/// JSON with one space of indentation, as the Python reference writes it.
fn write_json(path: &Path, value: &Value) -> Result<(), String> {
    use serde::Serialize;
    let mut buffer = Vec::new();
    let formatter = serde_json::ser::PrettyFormatter::with_indent(b" ");
    let mut serializer = serde_json::Serializer::with_formatter(&mut buffer, formatter);
    value
        .serialize(&mut serializer)
        .map_err(|e| e.to_string())?;
    write_text(path, buffer)
}

fn print_json(value: &Value) -> Result<(), String> {
    let text = serde_json::to_string_pretty(value).map_err(|e| e.to_string())?;
    println!("{text}");
    Ok(())
}

/// The file's name without its extension.
fn file_stem(path: &str) -> String {
    Path::new(path)
        .file_stem()
        .map_or_else(|| path.to_string(), |s| s.to_string_lossy().into_owned())
}

/// The signal process's name when it carries its masses (`..._<m1>_<m2>`), else the card's file name.
fn signal_key(card: &Datacard, model: &Model, path: &str) -> String {
    let mut signals: Vec<&str> = model
        .cells
        .iter()
        .map(|(_, p)| p.as_str())
        .filter(|p| card.signals.contains(*p))
        .collect();
    signals.sort();
    signals.dedup();
    match signals[..] {
        [name] if name.contains('_') && names::masses(name).is_ok() => name.to_string(),
        _ => file_stem(path),
    }
}

/// Parse a TOML array into strings, returning an empty vector if missing or not an array.
fn toml_strings(value: Option<&toml::Value>) -> Vec<String> {
    value
        .and_then(|v| v.as_array())
        .map(|items| {
            items
                .iter()
                .filter_map(|item| item.as_str().map(String::from))
                .collect()
        })
        .unwrap_or_default()
}

/// The `[[key]]` tables of a plot-group file; a name and the included globs may stand under older keys.
fn read_plot_groups(
    path: &str,
    table: &toml::Table,
    key: &str,
    name_keys: &[&str],
    glob_keys: &[&str],
) -> Result<Vec<Group>, String> {
    let Some(list) = table.get(key) else {
        return Ok(Vec::new());
    };
    let list = list
        .as_array()
        .ok_or_else(|| format!("{path}: [[{key}]] must be an array of tables"))?;
    list.iter()
        .map(|entry| {
            let first_of = |keys: &[&str]| keys.iter().find_map(|k| entry.get(*k));
            let name = first_of(name_keys)
                .and_then(|v| v.as_str())
                .ok_or_else(|| format!("{path}: a [[{key}]] without {}", name_keys[0]))?;
            Ok(Group {
                name: name.to_string(),
                include: toml_strings(first_of(glob_keys)),
                exclude: toml_strings(entry.get("exclude")),
            })
        })
        .collect()
}

/// The plot groups and process merges for the stack plots: from a TOML file (`[[group]] name, include, exclude`
/// with bin globs; `[[merge]] name, include, exclude` with process globs; the older keys `bins`, `label` and
/// `processes` are read too), or by default one group for a card of up to 60 bins, else one per region (the first
/// four name tokens after `Bin_`).
fn groups(path: Option<&str>, bins: &[String]) -> Result<(Vec<Group>, Vec<Group>), String> {
    if let Some(path) = path {
        let table: toml::Table = read_text(path)?
            .parse()
            .map_err(|e| format!("{path}: {e}"))?;
        return Ok((
            read_plot_groups(path, &table, "group", &["name"], &["include", "bins"])?,
            read_plot_groups(
                path,
                &table,
                "merge",
                &["name", "label"],
                &["include", "processes"],
            )?,
        ));
    }
    Ok((default_plot_groups(bins), Vec::new()))
}

fn default_plot_groups(bins: &[String]) -> Vec<Group> {
    const MAX_PER_GROUP: usize = 60;
    if bins.len() <= MAX_PER_GROUP {
        return vec![Group::new("all", vec!["*".into()])];
    }
    // Preserve CMS `Bin_*` 4-token region grouping when all bins follow that convention.
    if bins.iter().all(|b| b.starts_with("Bin_")) {
        let mut regions: Vec<String> = Vec::new();
        for b in bins {
            let tokens: Vec<&str> = b["Bin_".len()..].split('_').take(4).collect();
            let region = tokens.join("_");
            if !regions.contains(&region) {
                regions.push(region);
            }
        }
        return regions
            .iter()
            .map(|k| Group::new(k, vec![format!("Bin_{k}_*"), format!("Bin_{k}")]))
            .collect();
    }

    // For arbitrary >60-bin cards (`REV-UX-10.1`), group by channel prefix when present
    // (`<ch>__b<k>` multi-bin shapes or shared `<prefix>_*` channel groups), sub-chunking any
    // group above 60 bins; otherwise chunk directly into readable groups of <= 60 bins.
    let chunked = |base: &str, members: &[String]| -> Vec<Group> {
        members
            .chunks(MAX_PER_GROUP)
            .enumerate()
            .map(|(i, chunk)| Group::new(&format!("{base}part_{}", i + 1), chunk.to_vec()))
            .collect()
    };
    let by_prefix = |separator: &str| -> Option<Vec<(String, Vec<String>)>> {
        let mut grouped: Vec<(String, Vec<String>)> = Vec::new();
        let mut place: std::collections::HashMap<&str, usize> = std::collections::HashMap::new();
        for b in bins {
            let (prefix, _) = b.split_once(separator).filter(|(p, _)| !p.is_empty())?;
            let at = *place.entry(prefix).or_insert_with(|| {
                grouped.push((prefix.to_string(), Vec::new()));
                grouped.len() - 1
            });
            grouped[at].1.push(b.clone());
        }
        // Only accept a prefix grouping if it genuinely groups multiple bins (fewer groups than bins).
        (grouped.len() < bins.len() && grouped.len() <= MAX_PER_GROUP).then_some(grouped)
    };
    match by_prefix("__b").or_else(|| by_prefix("_")) {
        Some(grouped) => grouped
            .iter()
            .flat_map(|(name, members)| {
                if members.len() <= MAX_PER_GROUP {
                    vec![Group::new(name, members.clone())]
                } else {
                    chunked(&format!("{name}_"), members)
                }
            })
            .collect(),
        None => chunked("", bins),
    }
}

/// A plot group without the plots feature (only its shape is needed to read the configuration).
#[cfg(not(feature = "plots"))]
struct Group {
    name: String,
    include: Vec<String>,
    exclude: Vec<String>,
}

#[cfg(not(feature = "plots"))]
impl Group {
    fn new(name: &str, include: Vec<String>) -> Self {
        Group {
            name: name.into(),
            include,
            exclude: Vec::new(),
        }
    }

    fn contains(&self, name: &str) -> bool {
        let any = |globs: &[String]| globs.iter().any(|p| datacard::matches(p, name));
        any(&self.include) && !any(&self.exclude)
    }
}

fn summary_cmd(args: &Args) -> Result<u8, String> {
    println!("{}", datacard::read_typed(args.card())?.summary());
    Ok(0)
}

fn lint_cmd(args: &Args) -> Result<u8, String> {
    let (card, model) = hep_combine::load(args.card(), args.mass(), &print)?;
    let findings = lint::lint(&model, args.number("--max-kappa", 3.0)?, 5);
    println!("{}", card.summary());
    if findings.is_empty() {
        println!("no findings");
        return Ok(0);
    }
    for f in &findings {
        println!("- {f}");
    }
    Ok(1)
}

/// `hep-combine quirks [--json]`: print the centralized CMS Combine quirk registry.
fn quirks_cmd(args: &Args) -> Result<u8, String> {
    if args.flag("--json") {
        let items: Vec<Value> = quirks::REGISTRY
            .iter()
            .map(|q| {
                json!({
                    "id": q.id,
                    "title": q.title,
                    "combine_version": q.combine_version,
                    "strict_behavior": q.strict_behavior,
                    "safe_behavior": q.safe_behavior,
                })
            })
            .collect();
        print_json(&json!(items))?;
    } else {
        print!("{}", quirks::format_registry_table());
    }
    Ok(0)
}

/// `hep-combine migrate [--json]`: print a CMS Combine -> `hep-combine` migration cheat-sheet.
fn migrate_cmd(args: &Args) -> Result<u8, String> {
    const COMMAND_MAP: &[(&str, &str, &str)] = &[
        (
            "combine -M AsymptoticLimits card.txt [--run blind]",
            "hep-combine limits card.txt [--blind] [--json limits.json] [--provenance]",
            "Asymptotic CLs/Pmu limits (single or multi-card batch)",
        ),
        (
            "combine -M Significance card.txt [-t -1 --expectSignal 1]",
            "hep-combine significance card.txt [--expected --expect-signal 1] [--provenance]",
            "Observed or expected profile-likelihood significance",
        ),
        (
            "combine -M FitDiagnostics card.txt --saveShapes --saveWithUncertainties",
            "hep-combine diagnostics card.txt --out diag/ [--toys 200] [--do95]",
            "Pre/post-fit yields, pulls, z-scores, CSV, and stack plots in one command",
        ),
        (
            "combineTool.py -M Impacts ... && plotImpacts.py ...",
            "hep-combine impacts card.txt --out impacts/ [--expected]",
            "Single-command impacts.json + impacts.pdf (no 3-step loop)",
        ),
        (
            "combine -M MultiDimFit --algo grid --points 50 card.txt",
            "hep-combine scan card.txt --points 50 [--breakdown syst] --json scan.json",
            "1D 2*DeltaNLL profile scan + nuisance breakdown",
        ),
        (
            "combine -M MultiDimFit --algo contour2d card.txt",
            "hep-combine contour card.txt --pois r1,r2 --out c2d.pdf",
            "2D 68%/95% CL contour + heatmap",
        ),
        (
            "combine -M GoodnessOfFit --algo saturated|KS|AD -t 500 card.txt",
            "hep-combine gof card.txt --algo saturated|ks|ad --toys 500 --json gof.json",
            "Parallel GoF + CollectGoodnessOfFit JSON + plot",
        ),
        (
            "combine -M HybridNew --LHCmode LHC-limits -T 2000 card.txt",
            "hep-combine hybrid-limits card.txt --test-stat LHC --toys 2000 --json hl.json",
            "Parallel deterministic HybridNew with grid merge",
        ),
        (
            "combineCards.py ch1=a.txt ch2=b.txt > comb.txt",
            "hep-combine combine-cards ch1=a.txt ch2=b.txt --out comb.txt",
            "Combine datacards with PR #1238 unused-systematic pruning",
        ),
        (
            "ValidateDatacards.py card.txt --jsonFile v.json",
            "hep-combine validate card.txt --official-json v.json",
            "All 11 ValidateDatacards checks + model diagnostics",
        ),
        (
            "PostFitShapesFromWorkspace -w ws.root -f fitDiagnostics.root:fit_s -o out.root",
            "hep-combine postfit-shapes card.txt --out out.root --covariance",
            "Physical-edge TH1/TH2 shapes + exact Schur freeze",
        ),
        (
            "text2workspace.py card.txt -P ... --PO ... -o ws.root",
            "Not required: pass --model SPEC --po OPT directly to any command",
            "Zero ROOT/CMSSW workspace build step",
        ),
    ];

    const FLAG_MAP: &[(&str, &str)] = &[
        (
            "--rMin / --rMax",
            "--r-min / --r-max (negative rMin supported)",
        ),
        ("-t -1 --expectSignal R", "--expected --expect-signal R"),
        ("--run blind", "--blind"),
        (
            "--freezeParameters SPEC",
            "--freeze SPEC (rgx{}, var{}, allConstrainedNuisances, prop_bin*)",
        ),
        (
            "--freezeNuisanceGroups G",
            "--freeze-groups G (supports ^grp complement & autoMCStats)",
        ),
        (
            "--physicsModel M --PO OPT",
            "--model M --po OPT (or --model-file spec.toml)",
        ),
        (
            "--channel-masks --setParameters mask_SR=1",
            "--mask SR (or --mask mask_SR=1)",
        ),
        ("-m MASS", "--mass MASS (default 120)"),
        (
            "(new) --provenance",
            "Stamp SHA-256 input hash + version into fit/limits/significance JSON",
        ),
        (
            "(new) --quirks strict|safe|list",
            "Control Combine quirk reproduction in `hep-combine combine`",
        ),
    ];

    if args.flag("--json") {
        print_json(&json!({
            "version": env!("CARGO_PKG_VERSION"),
            "drop_in_symlink": "ln -s \"$(which hep-combine)\" combine",
            "quirk_modes": {
                "strict": "Default in `hep-combine combine`: reproduces documented CMS Combine quirks and logs `[quirk Qxxx]` notices.",
                "safe": "Statistically exact behavior in `hep-combine combine` (matches native `hep-combine <cmd>`).",
                "list": "Print all 7 documented CMS Combine quirks (`hep-combine quirks` or `hep-combine --quirks list`)."
            },
            "commands": COMMAND_MAP.iter().map(|(c, n, d)| json!({
                "combine": c,
                "hep_combine": n,
                "notes": d,
            })).collect::<Vec<_>>(),
            "flags": FLAG_MAP.iter().map(|(c, n)| json!({
                "combine_flag": c,
                "native_flag": n,
            })).collect::<Vec<_>>(),
            "performance_tips": [
                "No CMSSW/ROOT startup or text2workspace.py step needed: pass text cards directly.",
                "Multi-core rayon parallelism is automatic for impacts, scans, GoF, HybridNew, and discrete envelopes.",
                "For >500 nuisances, use `hep-combine krylov-fit` and `hep-combine global-impacts --krylov`.",
                "Use `hep-combine lint` and `hep-combine validate` before launching large toy or scan campaigns.",
                "Pass `--provenance` on `fit`, `limits`, and `significance` to record SHA-256 input digests."
            ],
            "doc_path": "docs/MIGRATION_FROM_COMBINE.md",
        }))?;
        return Ok(0);
    }

    println!(
        "CMS Combine -> hep-combine Migration Cheat-Sheet (v{})

1. Drop-In Mode (zero script changes):
   ln -s \"$(which hep-combine)\" combine
   ./combine -M AsymptoticLimits card.txt -m 125
   (or run `hep-combine combine -M <Method> ...` directly)

2. Quirk Policy (`--quirks strict|safe|list`):
   - `hep-combine combine` defaults to `--quirks strict` (exact Combine parity + `[quirk Qxxx]` stderr notices).
   - Pass `--quirks safe` for statistically exact behavior (e.g., exact Pmu -2sigma=0, exact profile dof).
   - Native `hep-combine <subcommand>` commands always use statistically exact behavior.
   - Inspect all 7 documented quirks: `hep-combine quirks` (or `hep-combine --quirks list`).

3. Native Subcommand Equivalents:",
        env!("CARGO_PKG_VERSION")
    );
    for (comb, native, notes) in COMMAND_MAP {
        println!("   Combine:     {comb}");
        println!("   hep-combine: {native}");
        println!("                -> {notes}");
    }
    println!("\n4. Flag Mapping (Combine -> Native hep-combine):");
    for (cflag, nflag) in FLAG_MAP {
        println!("   {:<42} -> {}", cflag, nflag);
    }
    println!(
        "
5. Performance & Reproducibility Tips:
   - Skip text2workspace.py: pass datacards, --model/--po, or binary .root workspaces directly.
   - Check cards early with `hep-combine lint <card>` and `hep-combine validate <card>`.
   - Use `hep-combine krylov-fit` and `hep-combine global-impacts --krylov` on 1,000+ nuisance cards.
   - Stamp SHA-256 run provenance into JSON outputs with `--provenance` on `fit`, `limits`, `significance`.
   - Full side-by-side guide: docs/MIGRATION_FROM_COMBINE.md"
    );
    Ok(0)
}

/// Collect any ROOT files referenced on `shapes` lines of a workspace-bound text datacard for provenance hashing (`CLI-15`).
fn workspace_datacard_shape_files(path: &str) -> Vec<PathBuf> {
    if has_extension(Path::new(path), &["root", "toml", "json", "hs3"]) {
        return Vec::new();
    }
    let Ok(card) = datacard::read_typed(path) else {
        return Vec::new();
    };
    let base = Path::new(path).parent().unwrap_or(Path::new(""));
    let mut files: Vec<PathBuf> = card
        .shapes
        .iter()
        .filter(|s| s.file != "FAKE" && !s.file.is_empty())
        .map(|s| base.join(&s.file))
        .filter(|file| file.is_file())
        .map(|file| std::fs::canonicalize(&file).unwrap_or(file))
        .collect();
    files.sort();
    files.dedup();
    files
}

/// Whether the path's extension is one of `extensions` (given in lower case), in any case.
fn has_extension(path: &Path, extensions: &[&str]) -> bool {
    path.extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| extensions.contains(&e.to_ascii_lowercase().as_str()))
}

/// Detect binned JSON (`pyhf` or HS3 `v0.2`) and refuse invalid `.json`/`.hs3` files directly
/// rather than letting them fall through to the text datacard parser (`EXT-37`).
fn detect_or_error_binned_json(path: &str) -> Result<Option<BinnedJsonKind>, String> {
    let p = Path::new(path);
    if let Some(kind) = combine_cli::detect_binned_json(p) {
        return Ok(Some(kind));
    }
    if path.ends_with(".snapshot.json") || !has_extension(p, &["json", "hs3"]) {
        return Ok(None);
    }
    let value: Value = serde_json::from_str(&read_text(path)?)
        .map_err(|e| format!("{path}: invalid JSON: {e}"))?;
    Err(if value.is_object() {
        format!("{path}: unrecognized JSON workspace (expected pyhf v1.0.0 with 'channels'+'observations' or binned HS3 v0.2 with 'distributions')")
    } else {
        format!("{path}: expected top-level JSON object for pyhf or HS3 v0.2 workspace")
    })
}

/// A binned pyhf or HS3 JSON as a model, and the import's warnings, which are printed.
fn import_binned_json(kind: BinnedJsonKind, text: &str) -> Result<(Model, Vec<String>), String> {
    match kind {
        BinnedJsonKind::Pyhf => {
            let (model, warnings) = hs3::import_pyhf_json_with_warnings(text)?;
            print_warnings(&warnings);
            Ok((model, warnings))
        }
        BinnedJsonKind::BinnedHs3 => Ok((hs3::import_model_from_hs3_json(text)?, Vec::new())),
    }
}

/// A binned input file: a datacard, a pyhf JSON or a binned HS3 `v0.2` JSON (`CLI-15`, `PHYS-13`).
struct BinnedInput {
    model: Model,
    /// The datacard, its shapes expanded; `None` for a JSON.
    card: Option<Datacard>,
    /// The ROOT files opened for the card's shapes.
    shape_files: Vec<PathBuf>,
}

impl BinnedInput {
    fn load(path: &str, mass: &str) -> Result<Self, String> {
        if let Some(kind) = detect_or_error_binned_json(path)? {
            let (model, _) = import_binned_json(kind, &read_text(path)?)?;
            return Ok(BinnedInput {
                model,
                card: None,
                shape_files: Vec::new(),
            });
        }
        let card = datacard::read_typed(path)?;
        let (expanded, shape_files) = shapes::expand_with_files_typed(&card, mass, &print)?;
        let (model, card) = match expanded {
            Some((expanded, errors, extra)) => (
                Model::build(&expanded, Some(&errors), Some(extra))?,
                expanded,
            ),
            None => (Model::new(&card, None)?, card),
        };
        Ok(BinnedInput {
            model,
            card: Some(card),
            shape_files,
        })
    }
}

/// The command's datacard as a model, with the options of [`apply_model_options`] applied.
fn load_card_model(args: &Args) -> Result<Model, String> {
    let (_, mut model) = hep_combine::load(args.card(), args.mass(), &print)?;
    apply_model_options(&mut model, args, &print)?;
    Ok(model)
}

/// [`load_card_model`] for the commands that also take a binned pyhf or HS3 JSON.
fn load_binned_model(args: &Args) -> Result<Model, String> {
    let mut model = BinnedInput::load(args.card(), args.mass())?.model;
    apply_model_options(&mut model, args, &print)?;
    Ok(model)
}

/// Parse and apply an ABCD or CR->SR transfer-factor TOML/JSON spec onto `model`,
/// surfacing BOTH parse errors when neither schema matches (`VAL-05`).
fn apply_abcd_or_transfer_spec(
    model: &mut Model,
    path: &str,
    log: &dyn Fn(&str),
) -> Result<(&'static str, transfer::TransferSummary), String> {
    let spec_path = Path::new(path);
    let (kind, summary) = match transfer::AbcdSpec::load(spec_path) {
        Ok(spec) => ("abcd", transfer::apply_abcd(model, &spec)?),
        Err(abcd_err) => match transfer::TransferRegionSpec::load(spec_path) {
            Ok(spec) => ("transfer", transfer::apply_transfer_factors(model, &spec)?),
            Err(tf_err) => {
                return Err(format!(
                    "failed to parse '{path}' as either ABCD spec or transfer-factor spec:\n  - AbcdSpec error: {abcd_err}\n  - TransferRegionSpec error: {tf_err}"
                ))
            }
        },
    };
    log(&format!(
        "{kind} wiring applied: {} bins, {} floating CR bin params, {} linked target/SR cells",
        summary.n_bins,
        summary.bin_params.len(),
        summary.linked_cells
    ));
    Ok((kind, summary))
}

/// Apply the physics model of `--model`, `--po` or `--model-file`, if one is asked for.
fn apply_physics_model(
    model: &mut Model,
    args: &Args,
) -> Result<Option<physics_model::PhysicsModelSummary>, String> {
    let name = args.get("--model");
    let options = args.strings("--po");
    if let Some(file) = args.get("--model-file") {
        if name.is_some() {
            return Err("cannot specify both --model and --model-file".into());
        }
        let declared = physics_model::declarative::DeclarativeModel::load(Path::new(file))?;
        return Ok(Some(declared.apply(model)?));
    }
    if name.is_none() && options.is_empty() {
        return Ok(None);
    }
    let mut spec = physics_model::PhysicsModelSpec::new(name.unwrap_or("default"), options);
    if let Some(mass) = args.optional_number::<f64>("--mass")? {
        if !mass.is_finite() {
            return Err(format!("--mass: must be finite, got {mass}"));
        }
        spec = spec.with_mass(mass);
    }
    Ok(Some(physics_model::apply_physics_model(model, &spec)?))
}

/// Apply `--model`, `--po`, `--model-file`, `--unfold-pois`, `--abcd-spec`, and `--mask` onto `model`,
/// logging summaries through `log`.
fn apply_model_options(model: &mut Model, args: &Args, log: &dyn Fn(&str)) -> Result<(), String> {
    if let Some(summary) = apply_physics_model(model, args)? {
        log(&format!(
            "physics model '{}': POIs = [{}]",
            summary.model_name,
            summary.pois.join(", ")
        ));
    }
    if args.get("--unfold-pois").is_some() {
        let truth_pois = args.list("--unfold-pois")?;
        if truth_pois.is_empty() {
            return Err("--unfold-pois must list at least one POI".into());
        }
        let config = UnfoldConfig::new(truth_pois, unfolding::RegOrder::Second, None);
        *model = unfolding::build_unfolding_model(model, &config)?;
        let names: Vec<&str> = model
            .pois
            .iter()
            .map(|&i| model.names[i].as_str())
            .collect();
        log(&format!("unfolding POIs applied: [{}]", names.join(", ")));
    }
    if let Some(path) = args.get("--abcd-spec") {
        apply_abcd_or_transfer_spec(model, path, log)?;
    }
    apply_masks(model, args)
}

/// Apply every `--mask`.
fn apply_masks(model: &mut Model, args: &Args) -> Result<(), String> {
    for spec in args.all("--mask") {
        transfer::apply_channel_masks(model, &transfer::parse_channel_masks(spec)?)?;
    }
    Ok(())
}

/// The range `bounds` with the ends that `--r-min` and `--r-max` give. `context` opens the message for a range that
/// is none.
fn asked_poi_bounds(args: &Args, context: &str, bounds: (f64, f64)) -> Result<(f64, f64), String> {
    let lo: f64 = args.optional_number("--r-min")?.unwrap_or(bounds.0);
    let hi: f64 = args.optional_number("--r-max")?.unwrap_or(bounds.1);
    if lo.is_nan() || hi.is_nan() || lo > hi {
        return Err(format!("{context}invalid POI bounds [{lo}, {hi}]"));
    }
    Ok((lo, hi))
}

/// Apply `--r-min` and `--r-max` to parameter `poi` when provided, using `context` as the error
/// message prefix for invalid bounds.
fn apply_poi_bounds(
    args: &Args,
    context: &str,
    bounds: &mut [(f64, f64)],
    initial: &mut [f64],
    poi: usize,
) -> Result<(), String> {
    if args.get("--r-min").is_none() && args.get("--r-max").is_none() {
        return Ok(());
    }
    let (lo, hi) = asked_poi_bounds(args, context, bounds[poi])?;
    bounds[poi] = (lo, hi);
    initial[poi] = initial[poi].clamp(lo, hi);
    Ok(())
}

/// [`apply_poi_bounds`] for the model's primary POI.
fn apply_primary_poi_bounds(model: &mut Model, args: &Args) -> Result<(), String> {
    let poi = model.primary_poi();
    apply_poi_bounds(args, "", &mut model.bounds, &mut model.initial, poi)
}

/// Move the ends of `bounds` out to `lo` and `hi`, never in.
fn widen_bounds(bounds: &mut (f64, f64), lo: Option<f64>, hi: Option<f64>) {
    if let Some(lo) = lo.filter(|lo| *lo < bounds.0) {
        bounds.0 = lo;
    }
    if let Some(hi) = hi.filter(|hi| *hi > bounds.1) {
        bounds.1 = hi;
    }
}

/// Apply native `--freeze` and `--freeze-groups` selectors onto `model` using the Combine v11 selector engine.
fn apply_native_freezes(model: &mut Model, args: &Args) -> Result<(), String> {
    let config = selector::ParamConfig {
        freeze_parameters: args.strings("--freeze"),
        freeze_nuisance_groups: args.strings("--freeze-groups"),
        ..Default::default()
    };
    if !config.freeze_parameters.is_empty() || !config.freeze_nuisance_groups.is_empty() {
        selector::apply_combine_v11_config(model, &config)?;
    }
    Ok(())
}

/// Fail closed when binned-only physics-model/ABCD/unfolding options are passed for workspace/parametric inputs (`CLI-03`).
fn reject_unsupported_workspace_options(args: &Args) -> Result<(), String> {
    for option in [
        "--model",
        "--model-file",
        "--po",
        "--abcd-spec",
        "--unfold-pois",
    ] {
        if args.get(option).is_some() {
            return Err(format!(
                "{}: {option} is not supported on workspace/parametric inputs; stopping rather than ignoring it",
                args.command
            ));
        }
    }
    Ok(())
}

/// The workspace at `path`, compiled with `--ws`, `--data`, `--mass` and `--snapshot`, and the
/// deduplicated warnings of the compilation, which are printed (`WS-10`).
fn load_workspace(
    path: &str,
    args: &Args,
    pois: Option<Vec<String>>,
) -> Result<(DiscreteModel, Vec<String>), String> {
    let options = CompileOptions {
        data_name: args.get("--data").map(String::from),
        pois,
        mass: args.optional_number("--mass")?,
        apply_snapshot: args.get("--snapshot").map(String::from),
        ..CompileOptions::default()
    };
    let mut compiled =
        workspace::load_and_compile(Path::new(path), args.get("--ws"), &options, &print)?;
    // `load_and_compile` has printed `compiled.warnings`, not the model's own.
    let mut warnings = compiled.warnings.clone();
    print_new_warnings(&mut warnings, &compiled.model.warnings);
    combine_cli::ensure_primary_poi(&mut compiled.model);
    Ok((DiscreteModel::from_compiled(&compiled)?, warnings))
}

/// [`apply_poi_bounds`] for the workspace's primary POI, which it has to have only if a bound is given.
fn apply_workspace_poi_bounds(dm: &mut DiscreteModel, args: &Args) -> Result<(), String> {
    if args.get("--r-min").is_none() && args.get("--r-max").is_none() {
        return Ok(());
    }
    let poi = dm.base.primary_poi()?;
    apply_poi_bounds(args, "", &mut dm.base.bounds, &mut dm.base.initial, poi)
}

/// Apply `--mask` specifications directly to a workspace [`DiscreteModel`],
/// rejecting unknown channel names so blinding is never silently bypassed (`CLI-03`).
fn apply_parametric_channel_masks(dm: &mut DiscreteModel, args: &Args) -> Result<(), String> {
    fn set_masked(channels: &mut [ParametricChannel], pattern: &str, masked: bool) -> bool {
        let is_glob = pattern.contains(['*', '?', '[']);
        let mut matched = false;
        for ch in channels {
            let matches = if is_glob {
                datacard::matches(pattern, ch.name())
            } else {
                ch.name() == pattern
            };
            if matches {
                ch.set_masked(masked);
                matched = true;
            }
        }
        matched
    }
    let channels = &mut dm.base.channels;
    for spec in args.all("--mask") {
        for (raw_name, masked) in transfer::parse_channel_masks(spec)? {
            let name = raw_name.trim();
            if name.is_empty() {
                return Err("channel mask name must not be empty".into());
            }
            let matched = set_masked(channels, name, masked)
                || name
                    .strip_prefix("mask_")
                    .is_some_and(|stripped| set_masked(channels, stripped, masked));
            if !matched {
                let available: Vec<&str> = channels.iter().map(|c| c.name()).collect();
                return Err(format!(
                    "channel mask '{raw_name}' matched no channel in workspace (available channels: {})",
                    available.join(", ")
                ));
            }
        }
    }
    Ok(())
}

/// Merge additional workspace compile warnings into a JSON object's `"warnings"` array (`WS-10`).
fn merge_json_warnings(raw_json: String, extra_warnings: &[String]) -> Result<String, String> {
    if extra_warnings.is_empty() {
        return Ok(raw_json);
    }
    let mut value: Value = serde_json::from_str(&raw_json).map_err(|e| e.to_string())?;
    if let Some(obj) = value.as_object_mut() {
        let mut combined: Vec<&str> = extra_warnings.iter().map(String::as_str).collect();
        let existing = obj.get("warnings").and_then(Value::as_array);
        for w in existing.into_iter().flatten().filter_map(Value::as_str) {
            if !combined.contains(&w) {
                combined.push(w);
            }
        }
        let combined = json!(combined);
        obj.insert("warnings".into(), combined);
    }
    serde_json::to_string_pretty(&value).map_err(|e| e.to_string())
}

/// Write a workspace command's `--json` file: its result, with the compile warnings merged in.
fn save_workspace_json(args: &Args, result: String, warnings: &[String]) -> Result<(), String> {
    match args.get("--json") {
        Some(out) => save_text_with_dirs(out, &(merge_json_warnings(result, warnings)? + "\n")),
        None => Ok(()),
    }
}

/// Parse comma-separated finite `f64` values from an option string.
fn parse_csv_f64(flag: &str, raw: &str) -> Result<Vec<f64>, String> {
    let mut out = Vec::new();
    for part in raw.split(',').map(str::trim).filter(|s| !s.is_empty()) {
        let v: f64 = part
            .parse()
            .map_err(|_| format!("{flag}: not a valid number: '{part}'"))?;
        if !v.is_finite() {
            return Err(format!("{flag}: value must be finite: '{part}'"));
        }
        out.push(v);
    }
    if out.is_empty() {
        return Err(format!("{flag}: expected at least one number"));
    }
    Ok(out)
}

/// The two sides of a `--fix name=value`.
fn split_fix(item: &str) -> Result<(&str, &str), String> {
    item.split_once('=')
        .ok_or_else(|| format!("--fix wants name=value, got {item}"))
}

/// The number of a `--fix name=value`.
fn fix_value(name: &str, raw: &str) -> Result<f64, String> {
    raw.parse()
        .map_err(|_| format!("--fix {name}: not a number: {raw}"))
}

/// The name and value of every `--fix` of a fit.
fn fixed_parameters(args: &Args) -> Result<Vec<(String, f64)>, String> {
    let mut fixed = Vec::new();
    for item in args.all("--fix") {
        let (name, raw) = split_fix(item)?;
        let value = fix_value(name, raw)?;
        if !value.is_finite() {
            return Err(format!("--fix {name}: value must be finite, got {value}"));
        }
        fixed.push((name.to_string(), value));
    }
    Ok(fixed)
}

/// `points` values from `lo` to `hi`, both included, evenly spaced.
fn evenly_spaced(lo: f64, hi: f64, points: usize) -> Vec<f64> {
    (0..points)
        .map(|i| lo + (hi - lo) * (i as f64) / ((points - 1) as f64))
        .collect()
}

/// The fit's error on `name`, if it is a free parameter.
fn fitted_error(fit: &FitResult, name: &str) -> Option<f64> {
    fit.names
        .iter()
        .position(|n| n == name)
        .map(|i| fit.errors[i])
}

/// The fit's error on `name`, if it is good for the size of a scan range: finite and above `floor`.
fn usable_error(fit: &FitResult, name: &str, floor: f64) -> Option<f64> {
    fitted_error(fit, name).filter(|e| e.is_finite() && *e > floor)
}

fn all_finite<'a>(values: impl IntoIterator<Item = &'a f64>) -> bool {
    values.into_iter().all(|v| v.is_finite())
}

/// Whether the fit converged to finite values and errors.
fn fit_is_sound(fit: &FitResult) -> bool {
    fit.converged && fit.nll.is_finite() && all_finite(&fit.values) && all_finite(&fit.errors)
}

/// `{"name": {"value": v, "error": e}, ...}` for the fit's free parameters.
fn parameters_json(fit: &FitResult) -> Map<String, Value> {
    fit.names
        .iter()
        .zip(fit.values.iter().zip(&fit.errors))
        .map(|(name, (value, error))| (name.clone(), json!({"value": value, "error": error})))
        .collect()
}

fn covariance_json(fit: &FitResult) -> Value {
    let n = fit.names.len();
    let rows: Vec<Vec<f64>> = (0..n)
        .map(|r| (0..n).map(|c| fit.covariance[(r, c)]).collect())
        .collect();
    json!(rows)
}

fn fixed_json(fixed: &[(String, f64)]) -> Map<String, Value> {
    fixed.iter().map(|(n, v)| (n.clone(), json!(v))).collect()
}

/// `hep-combine validate`: the summary at `--print-level`, the reports asked for, and 1 if there is an error.
fn validate_cmd(args: &Args) -> Result<u8, String> {
    let defaults = validate::Options::default();
    let options = validate::Options {
        check_uncert_over: args.number("--check-uncert-over", defaults.check_uncert_over)?,
        report_sig_under: args.number("--report-sig-under", defaults.report_sig_under)?,
        report_bin_err_over: args.number("--report-bin-err-over", defaults.report_bin_err_over)?,
        mass: args.mass().to_string(),
        max_kappa: args.number("--max-kappa", defaults.max_kappa)?,
    };
    let level: u8 = args.number("--print-level", 1)?;
    if level > 3 {
        return Err(format!("--print-level: 0 to 3, not {level}"));
    }
    let report = validate::validate(args.card(), &options);
    let text = report.summary(level);
    if !text.is_empty() {
        println!("{text}");
    }
    if let Some(path) = args.get("--json") {
        write_json(Path::new(path), &report.to_json())?;
    }
    if let Some(path) = args.get("--official-json") {
        write_text(Path::new(path), report.to_official_json())?;
    }
    Ok(if report.has_errors() { 1 } else { 0 })
}

/// Parsed `limits` or `significance` mode shared identically across binned and workspace inputs (`ARCH-03`).
enum LimitsSigMode {
    Limits {
        opts: LimitsOptions,
        single_point: Option<f64>,
    },
    Significance {
        opts: SignificanceOptions,
        print_pvalue: bool,
    },
}

impl LimitsSigMode {
    fn parse(args: &Args) -> Result<Self, String> {
        if args.command != "limits" {
            return Ok(LimitsSigMode::Significance {
                opts: SignificanceOptions::default()
                    .with_expected(args.flag("--expected"))
                    .with_expect_signal(args.number("--expect-signal", 1.0)?)
                    .with_uncapped(args.flag("--uncapped"))
                    .with_signal_for_significance(args.number("--null-signal", 0.0)?)
                    .with_use_minos(true),
                print_pvalue: args.flag("--pvalue"),
            });
        }
        let cl = args.number("--cl", 0.95)?;
        let qtilde = match args.word("--qtilde", "1").as_str() {
            "1" | "true" | "yes" | "on" => true,
            "0" | "false" | "no" | "off" => false,
            _ => {
                return Err(format!(
                    "--qtilde: expected 0/1/true/false, got '{}'",
                    args.get("--qtilde").unwrap_or_default()
                ))
            }
        };
        let rule = match HybridRule::parse(args.get("--rule").unwrap_or("CLs"))? {
            HybridRule::Cls => LimitRule::Cls,
            HybridRule::Pmu => LimitRule::Pmu,
        };
        Ok(LimitsSigMode::Limits {
            opts: LimitsOptions::default()
                .with_cl(cl)
                .with_blind(args.flag("--blind"))
                .with_qtilde(qtilde)
                .with_rule(rule)
                .with_signal_for_expected(args.number("--signal-for-expected", 0.0)?),
            single_point: args.optional_number("--single-point")?,
        })
    }
}

/// The significance as JSON, its p-value printed if `--pvalue` asks for it.
fn significance_json(sig: &stats::Significance, print_pvalue: bool) -> Value {
    if print_pvalue {
        println!(
            "  p-value = {} (Z = {})",
            g(sig.pvalue, 6),
            g(sig.significance, 6)
        );
    }
    sig.to_json()
}

/// `limits` or `significance` of one workspace: its key in the JSON, the result, and the files it was read from.
fn workspace_limits_or_significance(
    path: &str,
    args: &Args,
    mode: &LimitsSigMode,
) -> Result<(String, Value, Vec<PathBuf>), String> {
    reject_unsupported_workspace_options(args)?;
    if let LimitsSigMode::Limits {
        single_point: Some(_),
        ..
    } = mode
    {
        return Err(
            "limits --single-point on workspace/parametric inputs is not supported yet".into(),
        );
    }
    let (mut dm, warnings) = load_workspace(path, args, None)?;
    apply_parametric_channel_masks(&mut dm, args)?;
    apply_workspace_poi_bounds(&mut dm, args)?;
    let key = file_stem(path);
    let shape_files = workspace_datacard_shape_files(path);
    println!("{key} ({path})");
    let locked = if combine_cli::has_floating_discrete(&dm) {
        None
    } else {
        Some(combine_cli::materialize_locked(&dm)?)
    };
    let mut value = match mode {
        LimitsSigMode::Limits { opts, .. } => match &locked {
            Some(model) => parametric::asymptotic_limits_parametric(model, opts, &print)?,
            None => discrete::envelope_limits(&dm, opts, EnvelopeStrategy::Auto, &print)?,
        }
        .to_json(),
        LimitsSigMode::Significance { opts, print_pvalue } => {
            let sig = match &locked {
                Some(model) => parametric::significance_parametric(model, opts, &print)?,
                None => discrete::envelope_significance(&dm, opts, EnvelopeStrategy::Auto, &print)?,
            };
            significance_json(&sig, *print_pvalue)
        }
    };
    value["warnings"] = json!(warnings);
    Ok((key, value, shape_files))
}

/// [`workspace_limits_or_significance`] of a binned input.
fn binned_limits_or_significance(
    path: &str,
    args: &Args,
    mode: &LimitsSigMode,
) -> Result<(String, Value, Vec<PathBuf>), String> {
    let input = BinnedInput::load(path, args.mass())?;
    let mut model = input.model;
    let key = match &input.card {
        Some(card) => signal_key(card, &model, path),
        None => file_stem(path),
    };
    apply_model_options(&mut model, args, &print)?;
    apply_primary_poi_bounds(&mut model, args)?;
    println!("{key} ({path})");
    let value = match mode {
        LimitsSigMode::Limits { opts, single_point } => match single_point {
            Some(r) => stats::single_point(&model, *r, opts, &print)?.to_json(),
            None => stats::limits_with(&model, opts, &print)?.to_json(),
        },
        LimitsSigMode::Significance { opts, print_pvalue } => {
            let sig = stats::significance_with(&model, opts, &print)?;
            significance_json(&sig, *print_pvalue)
        }
    };
    Ok((key, value, input.shape_files))
}

/// `--provenance`: a deterministic stamp of the run, with the SHA-256 of the input and of every shape file
/// opened (`CLI-15`). Its hashes are printed, each line after `indent`. `starts` is `fit --starts`.
fn provenance_stamp(
    args: &Args,
    path: &str,
    shape_files: &[PathBuf],
    starts: usize,
    indent: &str,
) -> Result<Option<Value>, String> {
    if !args.flag("--provenance") {
        return Ok(None);
    }
    let mut stamp = provenance::RunProvenance::for_file(&args.command, path)
        .map_err(|e| e.to_string())?
        .with_quirk_mode("native")
        .with_extra("mass", args.mass());
    if starts > 0 {
        stamp = stamp.with_seed(1).with_extra("starts", starts.to_string());
    }
    if !shape_files.is_empty() {
        stamp = stamp
            .with_shape_files(shape_files)
            .map_err(|e| e.to_string())?;
        let mut hashes: Vec<String> = stamp
            .shape_files
            .iter()
            .map(|d| format!("{}={}", d.path, d.sha256))
            .collect();
        hashes.sort();
        hashes.dedup();
        stamp = stamp.with_extra("shape_files", hashes.join(";"));
    }
    if let Some(sha) = &stamp.input_sha256 {
        println!(
            "{indent}provenance: {} {} sha256={sha}",
            stamp.crate_name, stamp.crate_version
        );
    }
    if let Some(hashes) = stamp.extra.get("shape_files") {
        println!("{indent}provenance shape_files: {hashes}");
    }
    let value = serde_json::to_value(&stamp).map_err(|e| e.to_string())?;
    Ok(Some(value))
}

fn limits_or_significance_cmd(args: &Args) -> Result<u8, String> {
    let mode = LimitsSigMode::parse(args)?;
    let mut results = Map::new();
    for path in &args.positional {
        let (key, mut value, shape_files) =
            if combine_cli::is_workspace_or_parametric_path(Path::new(path)) {
                workspace_limits_or_significance(path, args, &mode)?
            } else {
                binned_limits_or_significance(path, args, &mode)?
            };
        if let Some(stamp) = provenance_stamp(args, path, &shape_files, 0, "  ")? {
            value["provenance"] = stamp;
        }
        results.insert(key, value);
    }
    args.save_json(|| Value::Object(results))?;
    Ok(0)
}

/// The plots' file extension, from `--format`.
fn plot_format(args: &Args) -> Result<&str, String> {
    match args.get("--format").unwrap_or("pdf") {
        f @ ("pdf" | "png" | "svg") => Ok(f),
        f => Err(format!("--format: pdf, png or svg, not {f}")),
    }
}

/// Format the z-scores table with masked bins (`diag.masked_bins`) clearly tagged `[MASKED]` and
/// excluded from observed counts, z-scores, and the saturated chi-square total (`REV-UX-04`).
fn format_zscores_table(
    diag: &diagnostics::Diagnostics,
    z: &zscore::ZScores,
    top: Option<usize>,
) -> String {
    let masked: Vec<(usize, &str)> = diag
        .bins
        .iter()
        .enumerate()
        .filter(|(i, _)| diag.masked_bins.get(*i).copied().unwrap_or(false))
        .map(|(i, name)| (i, name.as_str()))
        .collect();
    if masked.is_empty() {
        return zscore::table(z, top);
    }
    let masked_names: std::collections::HashSet<&str> = masked.iter().map(|m| m.1).collect();
    let unmasked: Vec<&zscore::ZRow> = z
        .rows
        .iter()
        .filter(|r| !masked_names.contains(r.bin.as_str()))
        .collect();
    let mut rows: Vec<String> = Vec::with_capacity(unmasked.len() + masked.len());
    for r in &unmasked {
        rows.push(format!(
            "{:55} {:7.0} {:10.3} {:9.3} {:+7.2} {:9.3}",
            r.bin, r.n, r.b, r.b_err, r.z, r.sat_chi2
        ));
    }
    for &(i, name) in &masked {
        let [b, b_err] = diag.fit_b.yields.bins[i].total_background;
        let label = format!("{name} [MASKED]");
        rows.push(format!(
            "{label:55} {:>7} {b:10.3} {b_err:9.3} {:>7} {:>9}",
            "-", "-", "-"
        ));
    }
    let mut lines = vec![format!(
        "{:>4} {:55} {:>7} {:>10} {:>9} {:>7} {:>9}",
        "rank", "bin", "n", "b", "b err", "z", "sat chi2"
    )];
    let shown = rows.iter().take(top.unwrap_or(rows.len())).enumerate();
    lines.extend(shown.map(|(i, row)| format!("{:4} {row}", i + 1)));
    lines.push(format!(
        "saturated chi-square total {:.2} over {} unmasked bins ({} masked bin(s) excluded)",
        unmasked.iter().map(|r| r.sat_chi2).sum::<f64>(),
        unmasked.len(),
        masked.len()
    ));
    lines.join("\n")
}

fn diagnostics_cmd(args: &Args) -> Result<u8, String> {
    let ext = plot_format(args)?;
    let mut model = load_card_model(args)?;
    apply_primary_poi_bounds(&mut model, args)?;
    apply_native_freezes(&mut model, args)?;
    let out = PathBuf::from(args.out());
    create_dirs(&out)?;
    let opts = ProfileDiagnosticsOptions {
        base: FitDiagnosticsOptions {
            toys: args.number("--toys", 0)?,
            seed: args.number("--seed", 1)?,
            skip_sb: args.flag("--skip-sb"),
            robust_hesse: args.flag("--robust-hesse"),
            cov_scale: 1.0,
            do95: args.flag("--do95"),
            save_normalizations: args.flag("--save-norms"),
            save_predictions_per_toy: false,
            init_from_bonly: args.flag("--init-from-bonly"),
        },
        profile_nuisances: args.flag("--profile-nuisances"),
        linearity_check: !args.flag("--no-linearity-check"),
        ..ProfileDiagnosticsOptions::default()
    };
    let diag = diagnostics::fit_diagnostics_profiled(&model, &opts, &print)?;
    if diag.uncertainty_toys > 0 {
        println!(
            "yield uncertainties: {} parameter draws (seed {}), the spread about each fitted yield as Combine's --saveWithUncertainties",
            diag.uncertainty_toys, diag.uncertainty_seed
        );
    } else {
        println!("yield uncertainties: linear propagation (J C J^T); --toys N for Combine's draw-based ones");
        for (which, entry) in [("fit_b", Some(&diag.fit_b)), ("fit_s", diag.fit_s.as_ref())] {
            for w in entry.iter().flat_map(|entry| &entry.result.warnings) {
                if w.starts_with("yield uncertainties are linear") {
                    eprintln!("hep-combine: warning: {which}: {w}");
                }
            }
        }
    }
    if let (Some(fs), Some(lo68), Some(hi68)) = (&diag.fit_s, diag.r_err_68_lo, diag.r_err_68_hi) {
        let at_95 = match (diag.r_err_95_lo, diag.r_err_95_hi) {
            (Some(lo95), Some(hi95)) => format!(",  -{}/+{} (95% CL)", g(lo95, 6), g(hi95, 6)),
            _ => String::new(),
        };
        println!(
            "{} = {}  -{}/+{} (68% CL){at_95}",
            model.poi,
            g(fs.result.point[model.primary_poi()], 6),
            g(lo68, 6),
            g(hi68, 6),
        );
    }
    let json_path = out.join("diagnostics.json");
    write_json(&json_path, &diag.to_json())?;
    let csv_path = out.join("fitDiagnosticsCSV.csv");
    let zpath = diagnostics::prepost_csv(&diag, &csv_path, "fit_b")?;
    let z = zscore::zscores(&diag, "fit_b")?;
    let ztable = out.join("zscores.txt");
    write_text(&ztable, format_zscores_table(&diag, &z, None) + "\n")?;
    println!("{}", format_zscores_table(&diag, &z, Some(15)));
    #[cfg_attr(not(feature = "plots"), allow(unused_mut, clippy::useless_vec))]
    let mut written = vec![json_path, csv_path, zpath, ztable];
    if !args.flag("--no-plots") {
        let (groups, merge) = groups(args.get("--groups"), &diag.bins)?;
        for g in &groups {
            if !diag.bins.iter().any(|b| g.contains(b)) {
                eprintln!(
                    "hep-combine: warning: stack plot group '{}' matched 0 bins (patterns: {:?})",
                    g.name, g.include
                );
            }
        }
        #[cfg(feature = "plots")]
        {
            let stacks = out.join("stacks");
            for which in ["prefit", "fit_b"] {
                written.extend(plots::stack(&diag, &stacks, which, &groups, &merge, ext)?);
            }
            let pulls = out.join(format!("pulls_fit_b.{ext}"));
            plots::pulls_plot(&diag, &pulls, "fit_b")?;
            written.push(pulls);
        }
        #[cfg(not(feature = "plots"))]
        println!("(built without the plots feature: no plots)");
    }
    let lines: Vec<String> = written.iter().map(|w| w.display().to_string()).collect();
    println!("wrote:\n  {}", lines.join("\n  "));
    Ok(0)
}

fn impacts_cmd(args: &Args) -> Result<u8, String> {
    let ext = plot_format(args)?;
    let model = load_card_model(args)?;
    let out = PathBuf::from(args.out());
    create_dirs(&out)?;
    let expect_signal = if args.flag("--expected") {
        Some(args.number("--expect-signal", 1.0)?)
    } else {
        None
    };
    let approx = match args.get("--approx") {
        None => ImpactApprox::Profile,
        Some(raw) => ImpactApprox::parse(raw)?,
    };
    let pois: Vec<String> = args
        .get("--poi")
        .unwrap_or_default()
        .split(',')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(String::from)
        .collect();
    let json_path = out.join("impacts.json");
    // One plot per POI: the impacts, and the plot's name
    let (results, separator) = if pois.len() > 1 {
        let multi = impacts::impacts_multi_poi(&model, &pois, &[], expect_signal, approx, &print)?;
        write_json(&json_path, &multi.to_json())?;
        let named = multi
            .pois
            .into_iter()
            .map(|imp| (format!("impacts_{}.{ext}", imp.poi), imp));
        (named.collect::<Vec<_>>(), ", ")
    } else {
        let imp = if pois.is_empty() && approx == ImpactApprox::Profile {
            let r_min = args.number("--r-min", 0.0)?;
            impacts::impacts(&model, r_min, &[], expect_signal, &print)?
        } else {
            let poi = pois.first().unwrap_or(&model.poi);
            // r starts at 0 unless a POI is named
            let r_min = args
                .optional_number("--r-min")?
                .or(pois.is_empty().then_some(0.0));
            impacts::impacts_for_poi(&model, poi, r_min, &[], expect_signal, approx, &print)?
        };
        write_json(&json_path, &imp.to_json_with_method(approx))?;
        (vec![(format!("impacts.{ext}"), imp)], " and ")
    };
    #[cfg(feature = "plots")]
    {
        let top = args.number("--top", 30)?;
        let mut written = vec![json_path.display().to_string()];
        for (name, imp) in &results {
            let plot = out.join(name);
            plots::impacts_plot(imp, &plot, top)?;
            written.push(plot.display().to_string());
        }
        println!("wrote {}", written.join(separator));
    }
    #[cfg(not(feature = "plots"))]
    println!(
        "wrote {} (built without the plots feature: no plot)",
        json_path.display()
    );
    Ok(0)
}

fn combine_cards_cmd(args: &Args) -> Result<u8, String> {
    let mut inputs: Vec<(Option<String>, PathBuf)> = Vec::with_capacity(args.positional.len());
    for raw in &args.positional {
        inputs.push(match raw.split_once('=') {
            None => (None, PathBuf::from(raw)),
            Some((label, path)) if !label.is_empty() && !path.is_empty() => {
                (Some(label.to_string()), PathBuf::from(path))
            }
            Some(_) => {
                return Err(format!(
                    "combine-cards: invalid card specification '{raw}' (expected [label=]path)"
                ))
            }
        });
    }
    let opts = cards::CombineCardsOptions {
        prune_unused_systematics: !args.flag("--no-prune"),
        out_dir: args.get("--out").map(|out| directory_of(out).to_path_buf()),
        xc: args.strings("--xc"),
        ic: args.strings("--ic"),
    };
    let text = cards::format_datacard(&cards::combine_cards(&inputs, &opts)?);
    match args.get("--out") {
        Some(out) => save_text_with_dirs(out, &text)?,
        None => print!("{text}"),
    }
    Ok(0)
}

/// The directory that the file `path` is in, `.` if it names none.
fn directory_of(path: &str) -> &Path {
    Path::new(path)
        .parent()
        .filter(|parent| !parent.as_os_str().is_empty())
        .unwrap_or(Path::new("."))
}

fn breakdown_cmd(args: &Args) -> Result<u8, String> {
    let model = load_card_model(args)?;
    let groups = args.list("--groups")?;
    let bd = snapshot::breakdown(&model, &groups, &print)?;
    println!("\n{}", bd.table());
    args.save_json(|| bd.to_json())?;
    Ok(0)
}

fn fast_scan_cmd(args: &Args) -> Result<u8, String> {
    let model = load_card_model(args)?;
    let mut reference = model.initial.clone();
    for item in args.all("--fix") {
        let (name, raw) = split_fix(item)?;
        let value = fix_value(name, raw)?;
        if !value.is_finite() {
            return Err(format!("--fix {name}: value must be finite"));
        }
        let index = model
            .index(name)
            .ok_or_else(|| format!("--fix: unknown parameter '{name}'"))?;
        reference[index] = value;
    }
    let config = fast_scan::FastScanConfig {
        points: args.number("--points", 51)?,
        n_sigma: args.number("--n-sigma", 3.0)?,
        match_patterns: args.strings("--match"),
        exclude_patterns: args.strings("--exclude"),
        ..Default::default()
    };
    let result = fast_scan::fast_scan(&model, &reference, &config)?;
    println!("{}", result.table());
    args.save_json(|| result.to_json())?;
    Ok(0)
}

fn postfit_shapes_cmd(args: &Args) -> Result<u8, String> {
    let (_, mut model, bin_edges) =
        postfit_shapes::load_with_bin_edges(args.card(), args.mass(), &print)?;
    apply_model_options(&mut model, args, &print)?;
    let out = Path::new(args.out());
    create_parent_dirs(out)?;
    let frozen_params = args.list("--freeze")?;
    let opts = postfit_shapes::PostFitShapesOptions {
        toys: args.number("--toys", 0)?,
        seed: 1,
        covariance: args.flag("--covariance"),
        frozen_params,
        include_prefit: true,
        include_fit_b: true,
        include_fit_s: true,
    };
    let summary =
        postfit_shapes::write_postfit_shapes(&model, Some(&bin_edges), out, &opts, &print)?;
    args.save_json(|| summary.to_json())?;
    println!("wrote {}", args.out());
    Ok(0)
}

fn pulls_cmd(args: &Args) -> Result<u8, String> {
    let pull_def = pulls::PullDef::parse(args.get("--pull-def").unwrap_or("relDiffAsymErrs"))?;
    let sort = pulls::PullSort::parse(args.get("--sort").unwrap_or("abs_pull"))?;
    let fmt = args.get("--format").unwrap_or("text");
    if !matches!(fmt, "text" | "markdown" | "latex" | "json") {
        return Err(format!(
            "--format: expected text, markdown, latex, or json, got '{fmt}'"
        ));
    }
    let top: Option<usize> = args.optional_number("--top")?;
    let convention = if args.flag("--combine-bug-compat") {
        pulls::PullConvention::CombineBugCompat
    } else {
        pulls::PullConvention::Exact
    };
    let (_, mut model) = hep_combine::load(args.card(), args.mass(), &quiet)?;
    apply_model_options(&mut model, args, &quiet)?;
    let opts = ProfileDiagnosticsOptions {
        base: FitDiagnosticsOptions::default(),
        profile_nuisances: args.flag("--profile-nuisances"),
        linearity_check: false,
        ..ProfileDiagnosticsOptions::default()
    };
    let diag = diagnostics::fit_diagnostics_profiled(&model, &opts, &quiet)?;
    let mut table =
        pulls::PullTable::from_diagnostics_with_convention(&model, &diag, pull_def, convention);
    table.sort_by(sort);
    match fmt {
        "text" => println!("{}", table.format_text(top)),
        "markdown" => println!("{}", table.format_markdown(top)),
        "latex" => println!("{}", table.format_latex(top)),
        _ => {
            table.rows.truncate(top.unwrap_or(usize::MAX));
            print_json(&table.to_json())?;
        }
    }
    Ok(0)
}

/// Hold `params` at their present values.
fn freeze_in_place(model: &mut Model, params: &[ParamRef]) {
    for p in params {
        match *p {
            ParamRef::Param(k) => {
                if !model.constant.contains(&k) {
                    model.constant.push(k);
                }
            }
            ParamRef::BbBin(b) => {
                model.bb_frozen[b] = Some(model.bb_frozen[b].unwrap_or(model.bb_initial[b]));
            }
        }
    }
}

/// A labelled curve: 2 DeltaNLL at each scan point.
type Curve = (String, Vec<f64>);

/// The scan's curves with nuisance groups frozen at the best fit, one group more each time and all of them
/// last, and the labels of the breakdown between the curves.
fn breakdown_curves(
    model: &Model,
    best: &FitResult,
    mass: Option<f64>,
    groups: &[String],
    xs: &[f64],
) -> Result<(Vec<Curve>, Vec<String>), String> {
    let snap = snapshot::Snapshot::capture_with_mass(model, best, "scan", mass);
    let mut frozen = model.clone();
    snap.apply(&mut frozen, false)?;
    let scan = |model: &Model| -> Result<Vec<f64>, String> {
        let mut profile = stats::Profile::new(model)?;
        Ok(xs.iter().map(|&x| profile.q(x)).collect())
    };
    let mut curves = Vec::new();
    let mut labels = Vec::new();
    let mut active = selector::all_nuisances(&frozen);
    for group in groups {
        let is_selector = group == "allConstrainedNuisances"
            || group.starts_with("rgx{")
            || group.starts_with("var{");
        let targets = if is_selector {
            let scope = selector::SelectorScope::Nuisances;
            selector::resolve_selector_against(&frozen, group, &active, scope, true)?
        } else {
            selector::resolve_group(&frozen, group, &active)?
        };
        freeze_in_place(&mut frozen, &targets);
        active.retain(|p| !targets.contains(p));
        curves.push((format!("Freeze {group}"), scan(&frozen)?));
        labels.push(group.clone());
    }
    if !active.is_empty() {
        freeze_in_place(&mut frozen, &active);
        curves.push(("Stat. only".to_string(), scan(&frozen)?));
        labels.push("other".to_string());
    }
    labels.push("stat".to_string());
    Ok((curves, labels))
}

fn scan_cmd(args: &Args) -> Result<u8, String> {
    let mut model = load_card_model(args)?;
    let poi_idx = model.primary_poi();
    let r_min = args.optional_number("--r-min")?;
    let r_max = args.optional_number("--r-max")?;
    widen_bounds(&mut model.bounds[poi_idx], r_min, r_max);
    let points: usize = args.number("--points", 50)?;
    if points < 2 {
        return Err(format!("scan: --points must be at least 2, got {points}"));
    }
    let mut prof = stats::Profile::new(&model)?;
    let poi = &model.poi;
    let best_r = prof.best_r;
    let (lo_b, hi_b) = model.bounds[poi_idx];
    let sigma = usable_error(&prof.best, poi, 1e-4).unwrap_or(1.0);
    let auto_lo = (best_r - 3.0 * sigma).max(if lo_b.is_finite() { lo_b } else { 0.0 });
    let auto_hi = (best_r + 3.0 * sigma)
        .max(auto_lo + 1.0)
        .min(if hi_b.is_finite() {
            hi_b
        } else {
            f64::INFINITY
        });
    let r_lo = r_min.unwrap_or(auto_lo);
    let r_hi = r_max.unwrap_or(auto_hi);
    if !(r_lo.is_finite() && r_hi.is_finite() && r_hi > r_lo) {
        return Err(format!("scan: invalid range [{r_lo}, {r_hi}]"));
    }
    let xs = evenly_spaced(r_lo, r_hi, points);
    let mut curves = vec![(
        "Total".to_string(),
        xs.iter().map(|&x| prof.q(x)).collect::<Vec<f64>>(),
    )];
    let mut breakdown_labels: Vec<String> = Vec::new();
    let groups = args.list("--breakdown")?;
    if !groups.is_empty() {
        let mass = args.mass().parse().ok();
        let (frozen, labels) = breakdown_curves(&model, &prof.best, mass, &groups, &xs)?;
        curves.extend(frozen);
        breakdown_labels = labels;
    }

    println!(
        "1D profile scan on {poi}: best fit = {}, range = [{}, {}], {points} points ({} curve{})",
        g(best_r, 6),
        g(r_lo, 6),
        g(r_hi, 6),
        curves.len(),
        if curves.len() == 1 { "" } else { "s" }
    );
    args.save_json(|| {
        let curves_json: Vec<Value> = curves
            .iter()
            .map(|(label, y)| json!({"label": label, "x": xs, "two_delta_nll": y}))
            .collect();
        json!({
            "poi": poi,
            "best_fit": best_r,
            "label": "Total",
            "x": xs,
            "two_delta_nll": curves[0].1,
            "breakdown_labels": breakdown_labels,
            "curves": curves_json,
        })
    })?;

    if let Some(out) = args.get("--out") {
        #[cfg(not(feature = "plots"))]
        return no_plots("scan --out");
        #[cfg(feature = "plots")]
        {
            let curves: Vec<plots::ScanCurve> = curves
                .into_iter()
                .map(|(label, y)| {
                    let points: Vec<(f64, f64)> = xs.iter().copied().zip(y).collect();
                    plots::ScanCurve::from_points(label, &points)
                })
                .collect();
            let opts = plots::ScanPlotOptions {
                poi: poi.clone(),
                breakdown_labels,
                ..Default::default()
            };
            save_scan_plot(&curves, out, &opts)?;
        }
    }
    Ok(0)
}

#[cfg(feature = "plots")]
fn save_scan_plot(
    curves: &[plots::ScanCurve],
    out: &str,
    opts: &plots::ScanPlotOptions,
) -> Result<(), String> {
    let plotted = plots::plot_scan(curves, Path::new(out), opts)?;
    for line in &plotted.annotations {
        println!("  {line}");
    }
    println!("wrote {out}");
    Ok(())
}

#[cfg(feature = "plots")]
fn plot_scan_cmd(args: &Args) -> Result<u8, String> {
    let scan = read_json(args.card())?;
    let mut curves: Vec<plots::ScanCurve> = Vec::new();
    let mut breakdown_labels: Vec<String> = Vec::new();
    if let Some(saved) = scan.get("curves").and_then(Value::as_array) {
        for (i, curve) in saved.iter().enumerate() {
            let default_label = if i == 0 { "Total" } else { "Overlay" };
            curves.push(plots::ScanCurve::from_json(curve, default_label)?);
        }
        let labels = scan.get("breakdown_labels").and_then(Value::as_array);
        let labels = labels.into_iter().flatten().filter_map(Value::as_str);
        breakdown_labels.extend(labels.map(String::from));
    } else {
        curves.push(plots::ScanCurve::from_json(&scan, "Total")?);
    }
    let mut overlays: Vec<String> = Vec::new();
    for spec in args.all("--breakdown") {
        let (label, file) = match spec.split_once('=') {
            Some((l, f)) if !l.is_empty() && !f.is_empty() => (l.to_string(), f),
            _ => (file_stem(spec), spec),
        };
        let mut curve = plots::ScanCurve::from_json(&read_json(file)?, &label)?;
        curve.label = label.clone();
        curves.push(curve);
        overlays.push(label);
    }
    if !overlays.is_empty() && breakdown_labels.is_empty() && curves.len() >= 2 {
        breakdown_labels = overlays;
        if breakdown_labels.len() == 1 {
            breakdown_labels.insert(0, "syst".to_string());
        } else if breakdown_labels.len() < curves.len() {
            breakdown_labels.push("stat".to_string());
        }
    }
    let opts = plots::ScanPlotOptions {
        poi: scan
            .get("poi")
            .and_then(Value::as_str)
            .unwrap_or("r")
            .to_string(),
        breakdown_labels,
        title: args.get("--title").map(String::from),
        ..Default::default()
    };
    save_scan_plot(&curves, args.out(), &opts)?;
    Ok(0)
}

/// Where the toys of a command are fitted, and what became of them there.
#[derive(Default)]
struct ToyFits {
    backend: Backend,
    monitor: EnsembleMonitor,
}

impl ToyFits {
    fn from_args(args: &Args) -> Result<Self, String> {
        let backend: Backend = args.get("--backend").unwrap_or("cpu").parse()?;
        backend.check_available()?;
        let monitor = EnsembleMonitor::default();
        Ok(ToyFits { backend, monitor })
    }

    /// Say on stderr what a device did. The CPU says nothing, here and in the results file.
    fn report(&self) {
        if !self.backend.is_cpu() {
            eprintln!("backend {}: {}", self.backend, self.monitor.stats());
        }
    }

    /// The results `payload`, with what a device did.
    fn add_to(&self, mut payload: Value) -> Value {
        if !self.backend.is_cpu() {
            payload["backend"] = json!(self.backend);
            payload["ensemble"] = json!(self.monitor.stats());
        }
        payload
    }
}

/// Parse a native GoF non-saturated algorithm (`ks` / `ad` and full names).
fn gof_cmd(args: &Args) -> Result<u8, String> {
    let fits = ToyFits::from_args(args)?;
    let model = load_binned_model(args)?;
    let algo = args.get("--algo").unwrap_or("saturated");
    let toys: usize = args.number("--toys", 200)?;
    let seed: u64 = args.number("--seed", 1)?;
    let mass: f64 = args
        .mass()
        .parse()
        .map_err(|_| format!("--mass: not a valid number: {}", args.mass()))?;
    let summary = if algo.eq_ignore_ascii_case("saturated") {
        let summary = combine_cli::saturated_gof_with_backend(
            &model,
            toys,
            seed,
            mass,
            fits.backend,
            &fits.monitor,
        )?;
        fits.report();
        println!("{}", summary.summary_line());
        if fits.backend.is_cpu() {
            if let Some(path) = args.get("--json") {
                summary.write_json(Path::new(path))?;
                println!("wrote {path}");
            }
        } else {
            args.save_json_with_dirs(|| {
                let mut payload = summary.to_json();
                let key = summary.mass_key();
                if let Some(entry) = payload.get_mut(&key) {
                    *entry = fits.add_to(entry.take());
                }
                payload
            })?;
        }
        summary
    } else {
        let algo = combine_cli::parse_gof_extra_algo(algo).map_err(|_| {
            format!(
                "gof --algo '{}': expected saturated, ks, or ad",
                algo.trim().to_ascii_lowercase()
            )
        })?;
        let opts = gof_extra::GofExtraOptions {
            n_toys: toys,
            seed,
            toy_mode: ToyMode::Frequentist,
            fixed_r: None,
            fit_toys: true,
            mass,
            backend: fits.backend,
            monitor: fits.monitor.clone(),
        };
        let result = gof_extra::run_gof_extra(&model, algo, &opts, &print)?;
        fits.report();
        for ch in &result.observed.channels {
            if ch.empty {
                println!("  channel {:20}: empty (0 events)", ch.channel);
            } else {
                println!(
                    "  channel {:20}: {} = {} (n_obs = {}, n_exp = {})",
                    ch.channel,
                    algo.as_str(),
                    g(ch.statistic, 6),
                    g(ch.n_obs_total, 6),
                    g(ch.n_exp_total, 6),
                );
            }
        }
        let summary = result.to_gof_summary();
        println!("{}", summary.summary_line());
        args.save_json_with_dirs(|| fits.add_to(result.to_json()))?;
        summary
    };
    if let Some(out) = args.get("--plot") {
        #[cfg(not(feature = "plots"))]
        return no_plots("gof --plot");
        #[cfg(feature = "plots")]
        print_gof_plot(
            out,
            &plots::plot_gof(&summary, Path::new(out), &Default::default())?,
        );
    }
    Ok(0)
}

#[cfg(feature = "plots")]
fn print_gof_plot(out: &str, plotted: &plots::GofPlotResult) {
    println!(
        "wrote {out} ({} bins, {} toys)",
        plotted.counts.len(),
        plotted.n_toys
    );
}

#[cfg(feature = "plots")]
fn plot_gof_cmd(args: &Args) -> Result<u8, String> {
    let summary = zscore::GofSummary::read_json(Path::new(args.card()), args.get("--mass"))?;
    let opts = plots::GofPlotOptions {
        title: args.get("--title").map(String::from),
        ..Default::default()
    };
    let plotted = plots::plot_gof(&summary, Path::new(args.out()), &opts)?;
    println!("{}", summary.summary_line());
    print_gof_plot(args.out(), &plotted);
    Ok(0)
}

#[cfg(feature = "plots")]
fn plot_limits_cmd(args: &Args) -> Result<u8, String> {
    let path = args.card();
    let mut limits = plots::read_limits(&read_text(path)?).map_err(|e| format!("{path}: {e}"))?;
    let xsec = match args.get("--xsec") {
        Some(p) => Some(plots::XsecTable::read(p, args.number("--br", 1.0)?)?),
        None => None,
    };
    let out = Path::new(args.out());
    let process = args.get("--process");
    let lumi = args.get("--lumi");
    let expected_only = args.flag("--expected-only");
    if args.flag("--bands") {
        if expected_only {
            for (_, values) in &mut limits {
                values.remove("obs");
            }
        }
        plots::limit_bands_with_process(&limits, out, xsec.as_ref(), process, lumi)?;
    } else {
        plots::limit_map(
            &limits,
            out,
            xsec.as_ref(),
            process.unwrap_or("generic"),
            !expected_only,
            lumi,
            args.get("--note"),
        )?;
    }
    println!("wrote {}", out.display());
    Ok(0)
}

/// Whether the unfolding fit converged to finite numbers; `values` and `errors` are the ones reported.
fn unfolding_is_sound(result: &UnfoldResult, values: &[f64], errors: &[f64]) -> bool {
    result.fit.converged
        && result.fit.nll.is_finite()
        && all_finite(values)
        && all_finite(errors)
        && all_finite(&result.covariance)
}

/// `unfold --scan-deltas`: the regularization scan, and with `--bias-truth` a bias test at `--delta` or the
/// scan's optimum. The result as JSON, and whether its fits are sound.
fn unfold_scan(
    model: &Model,
    config: &UnfoldConfig,
    deltas: &[f64],
    bias_truth: Option<&[f64]>,
) -> Result<(Value, bool), String> {
    let scan = unfolding::scan_regularization(model, config, deltas, &print)?;
    print_warnings(&scan.warnings);
    println!("\nregularization scan ({} points):", scan.points.len());
    println!(
        "  {:>10} {:>12} {:>14} {:>14} {:>14}",
        "delta", "tau", "mean_rho_glob", "data_dev", "reg_norm_sq"
    );
    for p in &scan.points {
        println!(
            "  {:>10} {:>12} {:>14.5} {:>14.5} {:>14.5}",
            g(p.delta, 5),
            g(p.tau, 5),
            p.mean_global_corr,
            p.data_deviance,
            p.reg_norm_sq
        );
    }
    println!(
        "optimal delta = {} (min mean_rho_global = {:.5}, unregularized = {:.5})",
        g(scan.optimal_delta, 5),
        scan.min_mean_global_corr,
        scan.unregularized.mean_global_corr
    );
    if let Some(corner) = scan.l_curve_corner_delta {
        println!("L-curve corner delta = {}", g(corner, 5));
    }
    let mut ok = scan
        .points
        .iter()
        .any(|p| p.converged && all_finite(&p.values) && all_finite(&p.errors));
    let mut payload = scan.to_json();
    if let Some(truth) = bias_truth {
        let delta = config.delta.unwrap_or(scan.optimal_delta);
        let config = UnfoldConfig {
            delta: Some(delta),
            ..config.clone()
        };
        let bias = unfolding::bias_test(model, &config, truth, &print)?;
        ok = ok && unfolding_is_sound(&bias.result, &bias.fitted, &bias.errors);
        println!(
            "bias test (delta = {}): max |bias| = {:.5}, rms bias = {:.5}, max |pull| = {:.4}, chi2_bias = {:.4}",
            g(delta, 5),
            bias.max_abs_bias,
            bias.rms_bias,
            bias.max_abs_pull,
            bias.chi2_bias
        );
        payload["bias_test"] = bias.to_json();
    }
    Ok((payload, ok))
}

/// `unfold --bias-truth`: the bias closure test. The result as JSON, and whether its fit is sound.
fn unfold_bias(
    model: &Model,
    config: &UnfoldConfig,
    truth: &[f64],
) -> Result<(Value, bool), String> {
    let bias = unfolding::bias_test(model, config, truth, &print)?;
    println!("\nunfolding bias closure test:");
    println!(
        "  {:20} {:>10} {:>10} {:>10} {:>10} {:>10}",
        "poi", "injected", "fitted", "error", "bias", "pull"
    );
    for i in 0..bias.poi_names.len() {
        println!(
            "  {:20} {:>10.4} {:>10.4} {:>10.4} {:>+10.4} {:>+10.4}",
            bias.poi_names[i],
            bias.injected[i],
            bias.fitted[i],
            bias.errors[i],
            bias.bias[i],
            bias.pull[i]
        );
    }
    println!(
        "summary: max |bias| = {:.5}, rms bias = {:.5}, max |pull| = {:.4}, chi2_bias = {:.4}",
        bias.max_abs_bias, bias.rms_bias, bias.max_abs_pull, bias.chi2_bias
    );
    let ok = unfolding_is_sound(&bias.result, &bias.fitted, &bias.errors);
    Ok((bias.to_json(), ok))
}

/// `unfold`: the spectrum. The result as JSON, and whether its fit is sound.
fn unfold_spectrum(model: &Model, config: &UnfoldConfig) -> Result<(Value, bool), String> {
    let res = unfolding::unfold(model, config, &print)?;
    println!(
        "\nunfolded spectrum ({} bins, tau = {}):",
        res.poi_names.len(),
        g(res.tau, 5)
    );
    println!(
        "  {:20} {:>12} {:>12} {:>12}",
        "poi", "value", "error", "rho_global"
    );
    for i in 0..res.poi_names.len() {
        println!(
            "  {:20} {:>+12.5} {:>12.5} {:>12.5}",
            res.poi_names[i], res.values[i], res.errors[i], res.global_correlations[i]
        );
    }
    println!(
        "mean global correlation = {:.5}, max = {:.5}, data_deviance = {:.4}, reg_penalty = {:.4}",
        res.mean_global_corr, res.max_global_corr, res.data_deviance, res.reg_penalty
    );
    let ok = unfolding_is_sound(&res, &res.values, &res.errors);
    Ok((res.to_json(), ok))
}

fn unfold_cmd(args: &Args) -> Result<u8, String> {
    let model = load_card_model(args)?;
    let truth_pois = args.list("--pois")?;
    if truth_pois.is_empty() {
        return Err("unfold: --pois must list at least one POI".into());
    }
    // Default matches library `UnfoldConfig::new` (`allow_negative = true`, `REV-PHYS-09.4`);
    // `--no-negative` constrains POIs >= 0 while `--allow-negative` remains accepted for compatibility.
    let allow_negative = args
        .flags
        .iter()
        .rev()
        .find(|f| matches!(f.as_str(), "--no-negative" | "--allow-negative"))
        .is_none_or(|f| f == "--allow-negative");
    let config = UnfoldConfig {
        truth_pois,
        reg_order: unfolding::RegOrder::parse(args.get("--order").unwrap_or("2"))?,
        delta: args.optional_number("--delta")?,
        allow_negative,
        bin_widths: args.numbers("--widths")?,
    };
    let scan_deltas = args.numbers("--scan-deltas")?;
    let bias_truth = args.numbers("--bias-truth")?;
    let (payload, ok) = match (&scan_deltas, &bias_truth) {
        (Some(deltas), truth) => unfold_scan(&model, &config, deltas, truth.as_deref())?,
        (None, Some(truth)) => unfold_bias(&model, &config, truth)?,
        (None, None) => unfold_spectrum(&model, &config)?,
    };
    if !ok {
        eprintln!("unfold: fit did not converge or truth-POI covariance/errors are non-finite");
    }
    args.save_json(|| payload)?;
    Ok(if ok { 0 } else { EXIT_FIT_FAILED })
}

/// The model and the options that `hybrid-limits` generates toys with, for a limit or a significance.
fn hybrid_model_and_options(
    args: &Args,
    fits: &ToyFits,
    toy_mode: ToyMode,
    rule: HybridRule,
    cl: f64,
) -> Result<(Model, toys::HybridNewOptions), String> {
    let model = load_card_model(args)?;
    let r_min = args.number("--r-min", 0.0)?;
    let r_max = args.number("--r-max", 20.0)?;
    let opts = toys::HybridNewOptions::default()
        .with_toy_mode(toy_mode)
        .with_rule(rule)
        .with_cl(cl)
        .with_toys_per_point(args.number("--toys", 500)?)
        .with_seed(args.number("--seed", 123456)?)
        .with_r_min(r_min)
        .with_r_max(r_max)
        .with_backend(fits.backend)
        .with_monitor(&fits.monitor);
    Ok((model, opts))
}

fn hybrid_significance(
    args: &Args,
    fits: &ToyFits,
    toy_mode: ToyMode,
    rule: HybridRule,
    cl: f64,
) -> Result<u8, String> {
    let (model, opts) = hybrid_model_and_options(args, fits, toy_mode, rule, cl)?;
    let opts = opts.with_test_stat(TestStatKind::Mlz);
    let sig = toys::hybrid_new_significance(&model, &opts)?;
    fits.report();
    println!("{}", sig.format_summary(args.flag("--pvalue")));
    println!("  q0_obs = {}", g(sig.q0_obs, 6));
    args.save_json(|| {
        let mut payload = sig.to_json();
        payload["test_stat"] = json!(TestStatKind::Mlz.as_str());
        payload["toy_mode"] = json!(toy_mode.as_str());
        payload["seed"] = json!(opts.seed);
        fits.add_to(payload)
    })?;
    Ok(0)
}

fn hybrid_limits_cmd(args: &Args) -> Result<u8, String> {
    let fits = ToyFits::from_args(args)?;
    let mut test_stat = TestStatKind::parse(args.get("--test-stat").unwrap_or("LHC"))?;
    let toy_mode = args.toy_mode()?;
    let rule = HybridRule::parse(args.get("--rule").unwrap_or("CLs"))?;
    let cl: f64 = args.number("--cl", 0.95)?;
    let want_expected = args.flag("--expected");
    let quantiles: Vec<f64> = if want_expected {
        vec![0.025, 0.16, 0.5, 0.84, 0.975]
    } else {
        Vec::new()
    };

    let from_grids = args.list("--from-grid")?;
    if args.flag("--significance") || test_stat == TestStatKind::Mlz {
        if !from_grids.is_empty() {
            return Err(
                "hybrid-limits: --significance / --test-stat MLZ cannot be combined with --from-grid"
                    .into(),
            );
        }
        return hybrid_significance(args, &fits, toy_mode, rule, cl);
    }
    let mut observed: Option<(f64, f64)> = None;
    let combine_cli::HybridExpectedResult {
        expected,
        grid,
        iterations,
        converged,
        total_toys,
    } = if from_grids.is_empty() {
        let (model, opts) = hybrid_model_and_options(args, &fits, toy_mode, rule, cl)?;
        let opts = opts
            .with_test_stat(test_stat)
            .with_full_b_toys(want_expected)
            .with_expected_quantiles(quantiles.clone());
        if want_expected {
            combine_cli::hybrid_new_expected_search(&model, &opts, &quantiles, &print)?
        } else {
            let res = toys::hybrid_new_limit(&model, &opts, &print)?;
            observed = Some((res.observed, res.observed_err));
            combine_cli::HybridExpectedResult {
                expected: res.expected,
                grid: res.grid,
                iterations: res.iterations,
                converged: res.converged,
                total_toys: res.total_toys,
            }
        }
    } else {
        let loaded = from_grids
            .iter()
            .map(|p| toys::load_grid(Path::new(p)))
            .collect::<Result<Vec<_>, _>>()?;
        let grid = toys::merge_grids(&loaded);
        if !want_expected {
            observed = Some(toys::limit_from_grid(&grid, cl, rule, None)?);
        }
        let mut expected = Vec::new();
        for &q in &quantiles {
            if let Ok((limit, error)) = toys::limit_from_grid(&grid, cl, rule, Some(q)) {
                expected.push((q, limit, error));
            }
        }
        test_stat = grid.test_stat;
        combine_cli::HybridExpectedResult {
            expected,
            iterations: 0,
            converged: true,
            total_toys: grid.total_toys(),
            grid,
        }
    };

    if from_grids.is_empty() {
        fits.report();
    }
    if !converged {
        eprintln!("warning: hybrid-limits: limit search did not converge");
    }
    let limits = match observed {
        Some((limit, error)) => format!("observed r < {} +/- {}", g(limit, 6), g(error, 4)),
        None => "expected limits".to_string(),
    };
    println!(
        "HybridNew ({}, {}): {limits} @ {:.1}% CL ({} grid pts, {} toys)",
        test_stat.as_str(),
        rule.as_str(),
        100.0 * cl,
        grid.points.len(),
        total_toys
    );
    for &(q, lim, err) in &expected {
        println!(
            "  Expected {:4.1}%: r < {} +/- {}",
            q * 100.0,
            g(lim, 6),
            g(err, 4)
        );
    }

    if let Some(grid_out) = args.get("--grid-out") {
        toys::save_grid(&grid, Path::new(grid_out))?;
        println!("wrote {grid_out}");
    }

    if let Some(plot_path) = args.get("--plot") {
        // The point nearest the limit: the observed one, else the median expected one
        let median = expected.iter().find(|(q, _, _)| (q - 0.5).abs() < 1e-6);
        let expected_r = median.or(expected.first()).map(|&(_, limit, _)| limit);
        let target_r = observed
            .map(|(limit, _)| limit)
            .or(expected_r)
            .unwrap_or(1.0);
        let nearest = grid
            .points
            .iter()
            .min_by(|a, b| (a.r - target_r).abs().total_cmp(&(b.r - target_r).abs()))
            .ok_or("hybrid-limits --plot: grid has no points to plot")?;
        #[cfg(not(feature = "plots"))]
        return no_plots("hybrid-limits --plot");
        #[cfg(feature = "plots")]
        {
            let opts = plots::ToyPlotOptions {
                test_stat: Some(test_stat),
                ..Default::default()
            };
            plots::plot_hypo_test(nearest, Path::new(plot_path), &opts)?;
            println!("wrote {plot_path} (r = {})", g(nearest.r, 5));
        }
    }

    args.save_json(|| {
        let expected: Vec<Value> = expected
            .iter()
            .map(|(q, lim, err)| json!({"quantile": q, "limit": lim, "limit_err": err}))
            .collect();
        let payload = json!({
            "test_stat": test_stat.as_str(),
            "toy_mode": grid.toy_mode.as_str(),
            "rule": rule.as_str(),
            "cl": cl,
            "observed": observed.map(|(limit, _)| limit),
            "observed_err": observed.map(|(_, error)| error),
            "expected": expected,
            "iterations": iterations,
            "converged": converged,
            "total_toys": total_toys,
            "n_grid_points": grid.points.len(),
        });
        if from_grids.is_empty() {
            fits.add_to(payload)
        } else {
            payload
        }
    })?;
    Ok(0)
}

fn feldman_cousins_cmd(args: &Args) -> Result<u8, String> {
    let fits = ToyFits::from_args(args)?;
    let model = load_card_model(args)?;
    let opts = toys::FeldmanCousinsOptions {
        cl: args.number("--cl", 0.90)?,
        toys_per_point: args.number("--toys", 500)?,
        toy_mode: args.toy_mode()?,
        seed: args.number("--seed", 123456)?,
        points: args.number("--points", 25)?,
        r_min: args.number("--r-min", 0.0)?,
        r_max: args.number("--r-max", 5.0)?,
        backend: fits.backend,
        monitor: fits.monitor.clone(),
    };
    let res = toys::feldman_cousins_1d(&model, &opts, &print)?;
    fits.report();
    print_warnings(&res.warnings);
    let status_tag = match (
        res.converged,
        res.hit_lower_scan_edge,
        res.hit_upper_scan_edge,
    ) {
        (true, _, _) => "",
        (false, true, true) => " [TRUNCATED AT LOWER AND UPPER SCAN EDGES]",
        (false, true, false) => " [TRUNCATED AT LOWER SCAN EDGE]",
        (false, false, _) => " [TRUNCATED AT UPPER SCAN EDGE]",
    };
    println!(
        "Feldman-Cousins {:.1}% CL interval on {}: [{}, {}] (+/- {}, +/- {}){status_tag}",
        100.0 * res.cl,
        model.poi,
        g(res.lower, 6),
        g(res.upper, 6),
        g(res.lower_err, 4),
        g(res.upper_err, 4),
    );
    if res.at_lower_boundary && !res.hit_lower_scan_edge {
        println!("  note: lower endpoint is at physical boundary");
    }
    args.save_json(|| {
        let scan: Vec<Value> = res
            .scan
            .iter()
            .map(|pt| {
                json!({
                    "r": pt.poi_vals.first().map_or(f64::NAN, |(_, v)| *v),
                    "q_obs": pt.q_obs,
                    "q_crit": pt.q_crit,
                    "p_value": pt.p_value,
                    "p_value_err": pt.p_value_err,
                    "in_belt": pt.in_belt,
                })
            })
            .collect();
        fits.add_to(json!({
            "poi": model.poi,
            "cl": res.cl,
            "lower": res.lower,
            "lower_err": res.lower_err,
            "upper": res.upper,
            "upper_err": res.upper_err,
            "at_lower_boundary": res.at_lower_boundary,
            "at_upper_boundary": res.at_upper_boundary,
            "hit_lower_scan_edge": res.hit_lower_scan_edge,
            "hit_upper_scan_edge": res.hit_upper_scan_edge,
            "converged": res.converged,
            "warnings": res.warnings,
            "intervals": res.intervals,
            "scan": scan,
        }))
    })?;
    Ok(if res.converged { 0 } else { EXIT_FIT_FAILED })
}

/// Parse one [`toys::LeeInput`] from a JSON object supporting `(masses, q0|q0_values|z0|z_local|significance)` or `points`.
fn parse_lee_scan_object(val: &Value, ctx: &str) -> Result<toys::LeeInput, String> {
    let obj = val
        .as_object()
        .ok_or_else(|| format!("{ctx}: expected JSON object"))?;
    let read_vec = |key: &str| -> Result<Option<Vec<f64>>, String> {
        let Some(v) = obj.get(key) else {
            return Ok(None);
        };
        let items = v
            .as_array()
            .ok_or_else(|| format!("{ctx}: '{key}' must be a JSON array"))?;
        let mut out = Vec::with_capacity(items.len());
        for (i, item) in items.iter().enumerate() {
            let x = item
                .as_f64()
                .ok_or_else(|| format!("{ctx}: '{key}[{i}]' must be a finite number"))?;
            out.push(x);
        }
        Ok(Some(out))
    };

    if let Some(masses) = read_vec("masses")? {
        if let Some(q0) = read_vec("q0")?.or(read_vec("q0_values")?) {
            return toys::LeeInput::new(masses, q0);
        }
        if let Some(z0) = read_vec("z0")?
            .or(read_vec("z_local")?)
            .or(read_vec("significance")?)
        {
            return toys::LeeInput::from_z0(masses, z0);
        }
        return Err(format!(
            "{ctx}: missing 'q0'/'q0_values' or 'z0'/'significance' array alongside 'masses'"
        ));
    }
    let points = obj
        .get("points")
        .and_then(Value::as_array)
        .ok_or_else(|| format!("{ctx}: expected 'masses' + 'q0'/'z0' arrays or 'points' array"))?;
    let (mut masses, mut q0, mut z0) = (Vec::new(), Vec::new(), Vec::new());
    for (i, point) in points.iter().enumerate() {
        let point = point
            .as_object()
            .ok_or_else(|| format!("{ctx}.points[{i}]: expected object"))?;
        // the first of these keys that is there has to hold a number
        let number = |keys: &[&str]| {
            keys.iter()
                .find_map(|key| point.get(*key))
                .and_then(Value::as_f64)
        };
        masses.push(
            number(&["mass", "m"])
                .ok_or_else(|| format!("{ctx}.points[{i}]: missing numeric 'mass'"))?,
        );
        if let Some(q) = number(&["q0"]) {
            q0.push(q);
        } else if let Some(z) = number(&["z0", "z_local", "significance"]) {
            z0.push(z);
        } else {
            return Err(format!(
                "{ctx}.points[{i}]: missing numeric 'q0' or 'z0'/'significance'"
            ));
        }
    }
    match (q0.is_empty(), z0.is_empty()) {
        (false, true) => toys::LeeInput::new(masses, q0),
        (true, false) => toys::LeeInput::from_z0(masses, z0),
        _ => Err(format!(
            "{ctx}.points: cannot mix 'q0' and 'z0' across points"
        )),
    }
}

fn lee_cmd(args: &Args) -> Result<u8, String> {
    let path = args.card();
    let val = read_json(path)?;
    let c0: f64 = args.number("--c0", 1.0)?;
    let z_max = args
        .optional_number("--z-max")?
        .or_else(|| val.get("z_max").and_then(Value::as_f64));
    let res = if let Some(scans) = val.get("toy_scans").and_then(Value::as_array) {
        let toy_scans = scans
            .iter()
            .enumerate()
            .map(|(i, item)| parse_lee_scan_object(item, &format!("{path}.toy_scans[{i}]")))
            .collect::<Result<Vec<_>, _>>()?;
        let z_max = z_max
            .ok_or_else(|| format!("{path}: toy_scans mode requires --z-max or JSON 'z_max'"))?;
        toys::lee_from_toy_scans(z_max, &toy_scans, c0)?
    } else {
        let scan = parse_lee_scan_object(&val, path)?;
        match z_max {
            Some(z_max) => toys::lee_from_toy_scans(z_max, &[scan], c0)?,
            None => toys::lee_from_observed_scan(&scan, c0)?,
        }
    };

    println!(
        "Look-Elsewhere Effect (Gross-Vitells, c0 = {}):",
        g(res.c0, 5)
    );
    println!(
        "  Z_local       = {}  (p_local  = {})",
        g(res.z_local, 6),
        g(res.p_local, 6)
    );
    println!(
        "  <N(c0)>       = {} +/- {}",
        g(res.n_upcrossings, 5),
        g(res.n_upcrossings_err, 4)
    );
    println!(
        "  Z_global      = {}  -{}/+{}  (p_global = {} +/- {})",
        g(res.z_global, 6),
        g(res.z_global_err_down, 4),
        g(res.z_global_err_up, 4),
        g(res.p_global, 6),
        g(res.p_global_err, 4)
    );
    println!("  trial_factor  = {}", g(res.trial_factor, 5));

    args.save_json(|| {
        json!({
            "z_local": res.z_local,
            "p_local": res.p_local,
            "c0": res.c0,
            "n_upcrossings": res.n_upcrossings,
            "n_upcrossings_err": res.n_upcrossings_err,
            "p_global": res.p_global,
            "p_global_err": res.p_global_err,
            "z_global": res.z_global,
            "z_global_err_down": res.z_global_err_down,
            "z_global_err_up": res.z_global_err_up,
            "trial_factor": res.trial_factor,
        })
    })?;
    Ok(0)
}

/// Give the parameters at `targets` that have an open range a finite one, about the best fit.
fn close_scan_ranges(model: &mut Model, targets: &[usize]) -> Result<(), String> {
    let is_open =
        |&idx: &usize| !model.bounds[idx].0.is_finite() || !model.bounds[idx].1.is_finite();
    if !targets.iter().any(is_open) {
        return Ok(());
    }
    let fit = hep_combine::fit(model, &[], None, &quiet)?;
    for &idx in targets {
        let (mut lo, mut hi) = model.bounds[idx];
        let best = fit.point[idx];
        let sigma = usable_error(&fit, &model.names[idx], 1e-3).unwrap_or(1.0);
        if !lo.is_finite() {
            lo = best - 4.0 * sigma;
        }
        if !hi.is_finite() {
            hi = (best + 4.0 * sigma).max(lo + 1.0);
        }
        model.bounds[idx] = (lo, hi);
        model.initial[idx] = model.initial[idx].clamp(lo, hi);
    }
    Ok(())
}

fn contour_cmd(args: &Args) -> Result<u8, String> {
    let mut model = load_card_model(args)?;
    let pois = args.list("--pois")?;
    let algo_name = args.get("--algo").unwrap_or("contour2d");
    let algo = [
        MultiDimAlgo::Contour2D,
        MultiDimAlgo::Grid,
        MultiDimAlgo::Cross,
        MultiDimAlgo::Fixed,
        MultiDimAlgo::Random,
        MultiDimAlgo::None,
        MultiDimAlgo::Singles,
        MultiDimAlgo::Mus,
    ]
    .into_iter()
    .find(|algo| algo.name() == algo_name)
    .ok_or_else(|| {
        format!(
            "contour: unknown --algo '{algo_name}' (expected contour2d, grid, cross, fixed, random, none, singles, or mus)"
        )
    })?;

    let mut targets: Vec<usize> = Vec::new();
    for poi in &pois {
        let idx = model
            .index(poi)
            .ok_or_else(|| format!("contour: unknown POI '{poi}'"))?;
        if !targets.contains(&idx) {
            targets.push(idx);
        }
    }
    if pois.is_empty() {
        targets.clone_from(&model.pois);
    }

    for &idx in &targets {
        model.bounds[idx] = asked_poi_bounds(args, "contour: ", model.bounds[idx])?;
    }
    if matches!(
        algo,
        MultiDimAlgo::Grid | MultiDimAlgo::Random | MultiDimAlgo::Contour2D
    ) {
        close_scan_ranges(&mut model, &targets)?;
    }

    let sm_point: Option<(f64, f64)> = match args.numbers("--sm")?.as_deref() {
        None => None,
        Some(&[x, y]) => Some((x, y)),
        Some(_) => {
            return Err(format!(
                "--sm: expected X,Y (2 numbers), got '{}'",
                args.get("--sm").unwrap_or_default()
            ))
        }
    };
    let fixed_point: Vec<(String, f64)> = if algo != MultiDimAlgo::Fixed {
        Vec::new()
    } else if let Some((x, y)) = sm_point {
        let at_sm = targets.iter().zip([x, y]);
        at_sm.map(|(&i, v)| (model.names[i].clone(), v)).collect()
    } else {
        let names = targets.iter().map(|&i| model.names[i].clone());
        names.map(|name| (name, 1.0)).collect()
    };

    let is_contour = algo == MultiDimAlgo::Contour2D;
    let mut opts = multidim::MultiDimOptions::default()
        .with_algo(algo)
        .with_parameters(pois)
        .with_float_other_pois(args.flag("--float-other-pois"))
        .with_fast_scan(args.flag("--fast-scan"))
        .with_points(args.number("--points", 50)?)
        .with_fixed_point(fixed_point)
        .with_seed(args.number("--seed", 123456)?);
    if let Some(cl) = args.optional_number("--cl")? {
        opts.cl = cl;
        if is_contour {
            opts.contour_cls = vec![cl];
        }
    }

    let res = multidim::multi_dim_fit(&model, &opts, &print)?;
    print!("{}", res.table());
    args.save_json(|| res.to_json())?;

    if let Some(out) = args.get("--out") {
        #[cfg(not(feature = "plots"))]
        return no_plots("contour --out");
        #[cfg(feature = "plots")]
        {
            let opts = plots::ContourPlotOptions {
                title: args.get("--title").map(String::from),
                sm_point,
                ..Default::default()
            };
            let plotted = plots::plot_contour_2d(&res, Path::new(out), &opts)?;
            println!(
                "wrote {out} ({} vs {}, best fit = ({}, {}))",
                plotted.x_name,
                plotted.y_name,
                g(plotted.best_fit.0, 5),
                g(plotted.best_fit.1, 5)
            );
        }
    }
    Ok(0)
}

fn toys_cmd(args: &Args) -> Result<u8, String> {
    let model = load_card_model(args)?;
    let n_toys: usize = args.number("--toys", 0)?;
    if n_toys == 0 {
        return Err("toys: --toys must be >= 1".into());
    }
    let r: f64 = args.number("--r", 1.0)?;
    let mode = args.toy_mode()?;
    let seed: u64 = args.number("--seed", 123456)?;
    let out = args.out();
    let generated = toys::generate_toys(&model, n_toys, r, mode, seed)?;
    toys::save_toys(&generated, Path::new(out))?;
    println!(
        "generated {} toys ({}, {} = {}, seed = {seed}) -> {out}",
        generated.len(),
        mode.as_str(),
        model.poi,
        g(r, 6),
    );
    Ok(0)
}

fn abcd_cmd(args: &Args) -> Result<u8, String> {
    let mut model = load_card_model(args)?;
    apply_primary_poi_bounds(&mut model, args)?;
    let spec_path = args.get("--spec").expect("checked in parse_args");
    let (kind, summary) = apply_abcd_or_transfer_spec(&mut model, spec_path, &print)?;
    let res = hep_combine::fit(&model, &[], None, &print)?;
    let fit_ok = fit_is_sound(&res);
    if !fit_ok {
        eprintln!(
            "abcd: fit did not converge or parameters/errors are non-finite (converged={}, nll={}, message={})",
            res.converged, res.nll, res.message
        );
    }
    println!("\nparameters:\n{}", res.table(None));
    args.save_json(|| {
        let (postfit_bins, _) = model.expected(&res.point);
        let bin_yields: Map<String, Value> = model
            .bins
            .iter()
            .enumerate()
            .map(|(b, name)| {
                let yields = json!({"observed": model.n_obs[b], "expected": postfit_bins[b]});
                (name.clone(), yields)
            })
            .collect();
        json!({
            "kind": kind,
            "card": args.card(),
            "spec": spec_path,
            "n_bins": summary.n_bins,
            "bin_params": summary.bin_params,
            "extra_params": summary.extra_params,
            "linked_cells": summary.linked_cells,
            "converged": fit_ok,
            "nll": res.nll,
            "edm": res.edm,
            "parameters": parameters_json(&res),
            "bin_yields": bin_yields,
        })
    })?;
    Ok(if fit_ok { 0 } else { EXIT_FIT_FAILED })
}

fn batch_script_cmd(args: &Args) -> Result<u8, String> {
    let required = |name: &str| args.get(name).expect("checked in parse_args");
    let backend = toys::BatchBackend::parse(required("--backend"))?;
    let r_values = parse_csv_f64("--grid-points", required("--grid-points"))?;
    let out_dir = args.out();
    let out_path = Path::new(out_dir);
    let custom_cmd = args.get("--command");

    // Use paths relative to `<out>` inside the generated submit/worker/manifest files so
    // `BatchBundle::write_to_dir(out_path)` creates ONLY `<out>/logs` (never `<out>/<out>/logs`)
    // and every relative path in the submit file resolves consistently from `<out>` (`REV-UX-01` / `EXT-43.5`).
    let mut cfg = toys::BatchConfig {
        job_name: args.get("--name").unwrap_or("hybrid_grid").to_string(),
        output_dir: ".".to_string(),
        r_values,
        toys_per_job: args.number("--toys", 1000)?,
        jobs_per_point: args.number("--jobs-per-point", 5)?,
        base_seed: args.number("--seed", 100001)?,
        test_stat: TestStatKind::parse(args.get("--test-stat").unwrap_or("LHC"))?,
        toy_mode: args.toy_mode()?,
        rule: HybridRule::parse(args.get("--rule").unwrap_or("CLs"))?,
        cl: args.number("--cl", 0.95)?,
        threads_per_job: args.number("--threads", 4)?,
        walltime: args.get("--walltime").map(String::from),
        partition: args.get("--partition").map(String::from),
        memory_mb: Some(args.number("--memory-mb", 2000)?),
        ..toys::BatchConfig::default()
    };
    if let Some(card) = args.positional.first() {
        let card_path = Path::new(card);
        cfg.datacard = if card_path.is_absolute() {
            card.clone()
        } else {
            slashed(&relative_path_to(&normalize_rel_path(card_path), out_path))
        };
    } else if let Some(card) =
        custom_cmd.and_then(|cmd| cmd.split_whitespace().find(|word| word.ends_with(".txt")))
    {
        cfg.datacard = card.to_string();
    }

    let mut bundle = toys::generate_batch_script(backend, &cfg)?;
    // Strip redundant `./` prefixes so submit/manifest paths cleanly reference `logs/...` and `<name>_r*.json`
    // relative to `<out>` (and keep `merge_command` pointing at `out_dir` for the caller's cwd).
    bundle.submit_script = bundle.submit_script.replace("./logs/", "logs/");
    let manifest: Vec<String> = bundle
        .manifest
        .lines()
        .map(|line| line.replace(" ./", " "))
        .collect();
    bundle.manifest = manifest.join("\n") + "\n";
    let clean_out = out_dir.trim_end_matches('/');
    bundle.merge_command = bundle
        .merge_command
        .replace("\"./", &format!("\"{clean_out}/"));
    if let Some(cmd) = custom_cmd.map(str::trim).filter(|cmd| !cmd.is_empty()) {
        bundle.worker_script = format!(
            "#!/usr/bin/env bash\n\
             set -euo pipefail\n\
             R_VAL=\"$1\"\n\
             SEED=\"$2\"\n\
             GRID_OUT=\"$3\"\n\
             mkdir -p \"$(dirname \"$GRID_OUT\")\"\n\
             export RAYON_NUM_THREADS={threads}\n\
             {cmd} --singlePoint \"$R_VAL\" -s \"$SEED\" --saveGrid \"$GRID_OUT\"\n",
            threads = cfg.threads_per_job,
        );
    }
    bundle.write_to_dir(out_path)?;
    // Ensure `<out>/logs/` exists upfront (`REV-UX-01`).
    create_dirs(&out_path.join("logs"))?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let worker_path = out_path.join(&bundle.worker_filename);
        std::fs::set_permissions(&worker_path, std::fs::Permissions::from_mode(0o755))
            .map_err(|e| format!("{}: {e}", worker_path.display()))?;
    }
    println!(
        "generated {} batch bundle ({} jobs) in {}:",
        bundle.backend.as_str(),
        bundle.total_jobs,
        out_path.display()
    );
    for (what, file) in [
        ("submit:  ", &bundle.submit_filename),
        ("worker:  ", &bundle.worker_filename),
        ("manifest:", &bundle.manifest_filename),
    ] {
        println!("  {what} {}", out_path.join(file).display());
    }
    println!("  merge:    {}", bundle.merge_command);
    Ok(0)
}

/// The envelope optimization of `--strategy` (`auto|exhaustive|coord|bnb`).
fn envelope_strategy(args: &Args) -> Result<EnvelopeStrategy, String> {
    match args.word("--strategy", "auto").as_str() {
        "auto" => Ok(EnvelopeStrategy::Auto),
        "exhaustive" => Ok(EnvelopeStrategy::Exhaustive),
        "coord" | "coord-descent" | "coord_descent" => Ok(EnvelopeStrategy::CoordDescent),
        "bnb" | "branch-and-bound" | "branch_and_bound" => Ok(EnvelopeStrategy::BranchAndBound),
        other => Err(format!(
            "--strategy: expected auto, exhaustive, coord, or bnb, got '{other}'"
        )),
    }
}

/// Apply every `--fix name=value` to a [`DiscreteModel`]: a name that matches a `RooMultiPdf` category index
/// locks that slot, and the other, continuous parameters are returned as `(name, value)` pairs.
fn apply_discrete_fixes(dm: &mut DiscreteModel, args: &Args) -> Result<Vec<(String, f64)>, String> {
    let mut fixed: Vec<(String, f64)> = Vec::new();
    for item in args.all("--fix") {
        let (name, raw) = split_fix(item)?;
        let (name, raw) = (name.trim(), raw.trim());
        let value = fix_value(name, raw)?;
        if !value.is_finite() {
            return Err(format!("--fix {name}: value must be finite"));
        }
        if dm.slots.iter().any(|s| s.index_name == name) {
            if value < -1e-9 || (value - value.round()).abs() > 1e-6 {
                return Err(format!(
                    "--fix {name}={raw}: discrete index must be a non-negative integer"
                ));
            }
            dm.lock_index(name, value.round() as usize)?;
        } else if dm.base.index(name).is_none() {
            return Err(format!("--fix: unknown parameter '{name}'"));
        } else if let Some(entry) = fixed.iter_mut().find(|(n, _)| n == name) {
            entry.1 = value;
        } else {
            fixed.push((name.to_string(), value));
        }
    }
    Ok(fixed)
}

fn inspect_workspace_cmd(args: &Args) -> Result<u8, String> {
    let graph = workspace::load_workspace_any(Path::new(args.card()), args.get("--ws"))?;
    let validation = workspace::validate_workspace(&graph);
    let summary_text = workspace::summarize_workspace(&graph);
    let mut warnings: Vec<String> = Vec::new();
    if validation.is_ok() {
        if let Ok(compiled) = workspace::compile_workspace(&graph, &CompileOptions::default()) {
            warnings = compiled.warnings;
            for w in compiled.model.warnings {
                if !warnings.contains(&w) {
                    warnings.push(w);
                }
            }
        }
    }

    let exported_hs3 = args.get("--export-hs3");
    if let Some(out) = exported_hs3 {
        let hs3 = workspace::export_hs3_json(&graph)?;
        create_parent_dirs(Path::new(out))?;
        write_text(Path::new(out), hs3 + "\n")?;
    }

    if !args.flag("--json") {
        print!("{summary_text}");
        if let Err(err) = validation {
            eprintln!("warning: workspace validation note: {err}");
        }
        print_warnings(&warnings);
        if let Some(out) = exported_hs3 {
            println!("wrote HS3 v0.2 JSON to {out}");
        }
        return Ok(0);
    }
    let variables: Vec<Value> = graph
        .variables
        .values()
        .map(|v| {
            json!({
                "name": v.name,
                "value": v.value,
                "min": v.min,
                "max": v.max,
                "error": v.error,
                "constant": v.constant,
            })
        })
        .collect();
    let categories: Vec<Value> = graph
        .categories
        .values()
        .map(|c| json!({"name": c.name, "index": c.index, "states": c.states}))
        .collect();
    let pdfs: Vec<Value> = graph
        .pdfs
        .iter()
        .map(|(name, def)| json!({"name": name, "kind": def.kind_tag()}))
        .collect();
    let datasets: Vec<Value> = graph
        .datasets
        .values()
        .map(|ds| {
            json!({
                "name": ds.name,
                "observables": ds.observables,
                "num_entries": ds.num_entries,
                "sum_weights": ds.sum_weights,
                "weighted": ds.weights.is_some(),
            })
        })
        .collect();
    let data_hists: Vec<Value> = graph
        .data_hists
        .values()
        .map(|dh| {
            json!({
                "name": dh.name,
                "observables": dh.observables,
                "sum_entries": dh.sum_entries,
            })
        })
        .collect();
    let model_configs: Vec<Value> = graph
        .model_configs
        .iter()
        .map(|mc| {
            json!({
                "name": mc.name,
                "pdf": mc.pdf,
                "observables": mc.observables,
                "pois": mc.pois,
                "nuisances": mc.nuisances,
                "global_observables": mc.global_observables,
            })
        })
        .collect();
    let snapshots: Vec<Value> = graph
        .snapshots
        .iter()
        .map(|(name, items)| json!({"name": name, "num_vars": items.len()}))
        .collect();
    print_json(&json!({
        "file": args.card(),
        "name": graph.name,
        "title": graph.title,
        "valid": validation.is_ok(),
        "validation_error": validation.err(),
        "counts": {
            "variables": graph.variables.len(),
            "categories": graph.categories.len(),
            "formulas": graph.formulas.len(),
            "pdfs": graph.pdfs.len(),
            "functions": graph.functions.len(),
            "datasets": graph.datasets.len(),
            "data_hists": graph.data_hists.len(),
            "model_configs": graph.model_configs.len(),
            "snapshots": graph.snapshots.len(),
        },
        "discrete_params": graph.discrete_params,
        "model_configs": model_configs,
        "variables": variables,
        "categories": categories,
        "pdfs": pdfs,
        "functions": graph.functions.keys().collect::<Vec<_>>(),
        "formulas": graph.formulas.keys().collect::<Vec<_>>(),
        "datasets": datasets,
        "data_hists": data_hists,
        "snapshots": snapshots,
        "exported_hs3": exported_hs3,
        "warnings": warnings,
        "summary": summary_text,
    }))?;
    Ok(0)
}

/// The channel `parametric-fit --plot` draws: `--channel`, a name or an index, or else the first one that is
/// no template channel.
#[cfg(feature = "plots")]
fn channel_to_plot(channels: &[ParametricChannel], asked: Option<&str>) -> Result<usize, String> {
    let Some(asked) = asked else {
        let first = channels
            .iter()
            .position(|c| !matches!(c, ParametricChannel::BinnedTemplate { .. }));
        return Ok(first.unwrap_or(0));
    };
    if let Some(index) = channels.iter().position(|c| c.name() == asked) {
        return Ok(index);
    }
    match asked.parse::<usize>() {
        Ok(index) if index < channels.len() => Ok(index),
        Ok(index) => Err(format!(
            "--channel: index {index} out of range ({} channels)",
            channels.len()
        )),
        Err(_) => {
            let available: Vec<&str> = channels.iter().map(|c| c.name()).collect();
            Err(format!(
                "--channel: unknown channel '{asked}' (available: {})",
                available.join(", ")
            ))
        }
    }
}

/// `parametric-fit --plot`: one channel's data, its fit, and the background-only fit where r is free.
#[cfg(feature = "plots")]
fn plot_parametric_channel(
    args: &Args,
    out: &str,
    model: &parametric::ParametricModel,
    fit: &FitResult,
    fixed: &[(String, f64)],
) -> Result<(), String> {
    let index = channel_to_plot(&model.channels, args.get("--channel"))?;
    let channel = &model.channels[index];
    let n_bins: usize = args.number("--bins", 40)?;
    if n_bins == 0 {
        return Err("--bins must be >= 1".into());
    }
    let x_label = match channel {
        ParametricChannel::Unbinned { observables, .. } => {
            observables.first().cloned().unwrap_or_else(|| "x".into())
        }
        ParametricChannel::BinnedParametric { observable, .. } => observable.clone(),
        ParametricChannel::BinnedTemplate { .. } => {
            return Err(format!(
                "parametric-fit --plot: channel '{}' is a BinnedTemplate channel",
                channel.name()
            ));
        }
    };
    // Optional B-only overlay when a POI is present and not already fixed.
    let poi = model.primary_poi_name().ok();
    let free_poi = poi.filter(|poi| !fixed.iter().any(|(n, _)| n == poi));
    let bonly_point = free_poi.and_then(|poi| {
        let mut b_fixed = fixed.to_vec();
        b_fixed.push((poi.to_string(), 0.0));
        let opts = ParametricFitOptions {
            compute_covariance: false,
            ..ParametricFitOptions::default()
        };
        parametric::fit_parametric_with(model, &b_fixed, Some(&fit.point), &opts, &quiet)
            .ok()
            .filter(|r| r.nll.is_finite())
            .map(|r| r.point)
    });
    let opts = plots::ParametricPlotOptions {
        title: Some(format!("Channel: {}", channel.name())),
        x_label,
        n_bins,
        log_y: args.flag("--log-y"),
        ..Default::default()
    };
    plots::plot_parametric_fit(
        model,
        index,
        &fit.point,
        bonly_point.as_deref(),
        Path::new(out),
        &opts,
    )?;
    println!("wrote {out}");
    Ok(())
}

fn parametric_fit_cmd(args: &Args) -> Result<u8, String> {
    let pois = match args.get("--pois") {
        Some(_) => Some(args.list("--pois")?),
        None => None,
    };
    let (mut dm, mut warnings) = load_workspace(args.card(), args, pois)?;
    apply_workspace_poi_bounds(&mut dm, args)?;
    let fixed = apply_discrete_fixes(&mut dm, args)?;
    let strategy = envelope_strategy(args)?;
    let sumw2 = args.flag("--sumw2");
    let asymptotic_error = args.flag("--asymptotic-error");
    let opts = ParametricFitOptions {
        sumw2_error: sumw2,
        asymptotic_error,
        ..ParametricFitOptions::default()
    };

    let mut discrete_info = None;
    let (res, model) = if combine_cli::has_floating_discrete(&dm) {
        let found = discrete::fit_discrete_with(&dm, &fixed, None, &opts, strategy, &print)?;
        let (model, _, _) = dm.materialize(&found.best_combo)?;
        let combo: Vec<String> = dm
            .slots
            .iter()
            .zip(found.best_combo.iter().zip(&found.best_labels))
            .map(|(slot, (index, label))| format!("{} = {index} ({label})", slot.index_name))
            .collect();
        println!(
            "\ndiscrete winner: {}  (penalized NLL = {}, raw NLL = {}, penalty = {}, evaluated = {})",
            combo.join(", "),
            g(found.penalized_nll, 8),
            g(found.raw_nll, 8),
            g(found.penalty, 4),
            found.candidates_evaluated
        );
        let bma_weights: Vec<Value> = found
            .bma_weights
            .iter()
            .map(|(c, w)| json!({"combo": c, "label": dm.combo_label(c), "weight": w}))
            .collect();
        discrete_info = Some(json!({
            "best_combo": found.best_combo,
            "best_labels": found.best_labels,
            "penalized_nll": found.penalized_nll,
            "raw_nll": found.raw_nll,
            "penalty": found.penalty,
            "candidates_evaluated": found.candidates_evaluated,
            "bma_weights": bma_weights,
        }));
        print_new_warnings(&mut warnings, &found.warnings);
        (found.best_fit, model)
    } else {
        let model = combine_cli::materialize_locked(&dm)?;
        let res = parametric::fit_parametric_with(&model, &fixed, None, &opts, &print)?;
        if !dm.slots.is_empty() {
            let combo = dm.default_combo();
            let labels = dm.combo_names(&combo);
            let penalty = dm.penalty(&combo).unwrap_or(0.0);
            println!(
                "\nlocked discrete PDF: {}  (penalty = {})",
                labels.join(" / "),
                g(penalty, 4)
            );
            discrete_info = Some(json!({
                "best_combo": combo,
                "best_labels": labels,
                "penalized_nll": res.nll + penalty,
                "raw_nll": res.nll,
                "penalty": penalty,
                "candidates_evaluated": 1,
                "locked": true,
            }));
        }
        (res, model)
    };
    print_new_warnings(&mut warnings, &res.warnings);

    println!("\nparameters:\n{}", res.table(None));
    if asymptotic_error {
        println!("(covariance: Huber-White / Langenbruch AsymptoticError sandwich H^-1 J H^-1)");
    } else if sumw2 {
        println!("(covariance: RooFit SumW2Error sandwich)");
    }

    args.save_json(|| {
        let mut payload = json!({
            "file": args.card(),
            "converged": res.converged,
            "message": res.message,
            "nll": res.nll,
            "edm": res.edm,
            "sumw2": sumw2,
            "asymptotic_error": asymptotic_error,
            "warnings": warnings,
            "fixed": fixed_json(&fixed),
            "parameters": parameters_json(&res),
            "covariance": covariance_json(&res),
        });
        if let Some(info) = discrete_info {
            payload["discrete"] = info;
        }
        payload
    })?;

    if let Some(out) = args.get("--plot") {
        #[cfg(not(feature = "plots"))]
        return no_plots("parametric-fit --plot");
        #[cfg(feature = "plots")]
        plot_parametric_channel(args, out, &model, &res, &fixed)?;
    }
    Ok(if res.converged { 0 } else { EXIT_FIT_FAILED })
}

fn envelope_scan_cmd(args: &Args) -> Result<u8, String> {
    let pois = args.get("--poi").map(|p| vec![p.to_string()]);
    let (mut dm, warnings) = load_workspace(args.card(), args, pois)?;
    let mut fixed = apply_discrete_fixes(&mut dm, args)?;
    if args.flag("--stat-only") {
        for (name, value) in dm.freeze_constrained_nuisances_keeping_discrete() {
            if !fixed.iter().any(|(n, _)| n == &name) {
                fixed.push((name, value));
            }
        }
    }
    let strategy = envelope_strategy(args)?;
    let poi_name = match args.get("--poi") {
        Some(p) => p.to_string(),
        None => dm.base.primary_poi_name()?.to_string(),
    };
    let poi_idx = dm
        .base
        .index(&poi_name)
        .ok_or_else(|| format!("envelope-scan: unknown POI '{poi_name}'"))?;

    let points: usize = args.number("--points", 41)?;
    if points < 2 {
        return Err(format!(
            "envelope-scan: --points must be at least 2, got {points}"
        ));
    }

    let min = args.optional_number("--min")?;
    let max = args.optional_number("--max")?;
    widen_bounds(&mut dm.base.bounds[poi_idx], min, max);
    let (lo, hi) = match (min, max) {
        (Some(lo), Some(hi)) => (lo, hi),
        _ => {
            let init = discrete::fit_discrete(&dm, &fixed, strategy, &quiet)?.best_fit;
            let best = init.point[poi_idx];
            let sigma =
                usable_error(&init, &poi_name, 1e-4).unwrap_or_else(|| best.abs().max(1.0) * 0.5);
            let (b_lo, b_hi) = dm.base.bounds[poi_idx];
            let lo = min.unwrap_or_else(|| {
                let from_fit = best - 3.0 * sigma;
                if b_lo.is_finite() {
                    from_fit.max(b_lo)
                } else {
                    from_fit
                }
            });
            let hi = max.unwrap_or_else(|| {
                let from_fit = (best + 3.0 * sigma).max(lo + 1.0);
                if b_hi.is_finite() {
                    from_fit.min(b_hi)
                } else {
                    from_fit
                }
            });
            (lo, hi)
        }
    };
    if !(lo.is_finite() && hi.is_finite() && hi > lo) {
        return Err(format!("envelope-scan: invalid range [{lo}, {hi}]"));
    }

    let xs = evenly_spaced(lo, hi, points);
    let scan = discrete::profile_envelope_1d(&dm, &poi_name, &xs, &fixed, strategy, &print)?;
    let best_poi = scan.best_fit.best_fit.point[poi_idx];
    println!(
        "\nEnvelope scan on {poi_name} ({} points in [{}, {}]):",
        scan.points.len(),
        g(lo, 5),
        g(hi, 5)
    );
    println!(
        "  best fit {poi_name} = {}  (winner: [{}], pen_nll = {}, penalty = {})",
        g(best_poi, 6),
        scan.best_fit.best_labels.join(" / "),
        g(scan.best_fit.penalized_nll, 8),
        g(scan.best_fit.penalty, 4)
    );
    for (level, interval) in [(68, scan.interval_68), (95, scan.interval_95)] {
        if let Some((a, b)) = interval {
            println!(
                "  {level}% CL interval : [{}, {}]  (-{}/+{})",
                g(a, 6),
                g(b, 6),
                g((best_poi - a).max(0.0), 5),
                g((b - best_poi).max(0.0), 5),
            );
        }
    }
    if scan.switching_points.is_empty() {
        println!("  switching points: none");
    } else {
        println!("  switching points ({}):", scan.switching_points.len());
        for (x_sw, left, right) in &scan.switching_points {
            println!(
                "    {poi_name} = {}: [{}] -> [{}]",
                g(*x_sw, 6),
                dm.combo_label(left),
                dm.combo_label(right)
            );
        }
    }

    save_workspace_json(args, scan.to_json(), &warnings)?;
    if let Some(out) = args.get("--plot") {
        #[cfg(not(feature = "plots"))]
        return no_plots("envelope-scan --plot");
        #[cfg(feature = "plots")]
        {
            plots::plot_envelope_scan(&scan, Path::new(out), &Default::default())?;
            println!("wrote {out}");
        }
    }
    Ok(0)
}

/// Parse `--truth LIST` entries into discrete combinations (`Vec<Vec<usize>>`).
/// Supports candidate indices (`0,1`), candidate names (`bkg_exp,bkg_pow`), and multi-slot
/// colon/slash-separated tuples (`0:1,1:0` or `bkg_exp/bkg_pow`).
fn parse_truth_combos(dm: &DiscreteModel, args: &Args) -> Result<Vec<Vec<usize>>, String> {
    let tokens = args.list("--truth")?;
    if tokens.is_empty() {
        return Ok(Vec::new());
    }
    let n_slots = dm.slots.len();
    if n_slots == 0 {
        return Err("--truth: workspace contains no RooMultiPdf discrete slots".into());
    }
    let resolve_slot = |slot: &discrete::DiscreteSlot, token: &str| -> Result<usize, String> {
        let candidates = &slot.candidates;
        match token.parse::<usize>() {
            Ok(index) if index < candidates.len() => Ok(index),
            Ok(index) => Err(format!(
                "--truth: index {index} out of range for '{}' (0..{})",
                slot.index_name,
                candidates.len()
            )),
            Err(_) => candidates
                .iter()
                .position(|c| c.name == token)
                .ok_or_else(|| {
                    let numbered = candidates.iter().enumerate();
                    let available: Vec<String> =
                        numbered.map(|(i, c)| format!("{i}:{}", c.name)).collect();
                    format!(
                        "--truth: unknown candidate '{token}' for '{}' (available: {})",
                        slot.index_name,
                        available.join(", ")
                    )
                }),
        }
    };

    let mut combos = Vec::with_capacity(tokens.len());
    for token in &tokens {
        let parts: Vec<&str> = if n_slots == 1 {
            vec![token]
        } else {
            let separator = if token.contains(':') { ':' } else { '/' };
            token.split(separator).map(str::trim).collect()
        };
        if parts.len() != n_slots {
            return Err(format!(
                "--truth '{token}': expected {n_slots} slot entries separated by ':' or '/'"
            ));
        }
        let combo = dm
            .slots
            .iter()
            .zip(parts)
            .map(|(slot, part)| resolve_slot(slot, part))
            .collect::<Result<Vec<_>, _>>()?;
        if !combos.contains(&combo) {
            combos.push(combo);
        }
    }
    Ok(combos)
}

fn bias_study_cmd(args: &Args) -> Result<u8, String> {
    let pois = args.get("--poi").map(|p| vec![p.to_string()]);
    let (mut dm, warnings) = load_workspace(args.card(), args, pois)?;
    for (name, value) in apply_discrete_fixes(&mut dm, args)? {
        if let Some(idx) = dm.base.index(&name) {
            dm.base.initial[idx] = value;
            if !dm.base.constant.contains(&idx) {
                dm.base.constant.push(idx);
            }
        }
    }

    let n_toys: usize = args.number("--toys", 200)?;
    if n_toys == 0 {
        return Err("bias-study: --toys must be >= 1".into());
    }
    let injected_signals = args.numbers("--inject")?.unwrap_or(vec![0.0, 1.0]);
    let config = discrete::BiasStudyConfig::default()
        .with_truth_combos(parse_truth_combos(&dm, args)?)
        .with_fit_fixed_combos(args.flag("--fit-fixed"))
        .with_injected_signals(injected_signals)
        .with_n_toys(n_toys)
        .with_strategy(envelope_strategy(args)?)
        .with_seed(args.number("--seed", 42)?)
        .with_pull_threshold(args.number("--threshold", 0.14)?);
    let result = discrete::run_bias_study(&dm, &config, &print)?;
    println!("\n{}", result.summary_table());

    save_workspace_json(args, result.to_json(), &warnings)?;
    if let Some(out) = args.get("--plot") {
        #[cfg(not(feature = "plots"))]
        return no_plots("bias-study --plot");
        #[cfg(feature = "plots")]
        {
            plots::plot_bias_study(&result, Path::new(out), &Default::default())?;
            println!("wrote {out}");
        }
    }
    Ok(0)
}

// ============================================================================
// Wave 4 Flagship Native Commands (G3.02-G3.07, G4.01-G4.05)
// ============================================================================

/// Lexically normalize a path (removing `.` and collapsing `a/..` segments without touching disk).
fn normalize_rel_path(path: &Path) -> PathBuf {
    use std::path::Component;
    let mut stack: Vec<Component<'_>> = Vec::new();
    for comp in path.components() {
        match comp {
            Component::CurDir => {}
            Component::ParentDir => match stack.last() {
                Some(Component::Normal(_)) => {
                    stack.pop();
                }
                Some(Component::RootDir | Component::Prefix(_)) => {}
                _ => stack.push(comp),
            },
            other => stack.push(other),
        }
    }
    if stack.is_empty() {
        PathBuf::from(".")
    } else {
        stack.into_iter().collect()
    }
}

/// Compute a relative path from `base_dir` to `target` without requiring either path to exist on disk.
fn relative_path_to(target: &Path, base_dir: &Path) -> PathBuf {
    use std::path::Component;
    let (target, base) = if target.is_absolute() == base_dir.is_absolute() {
        (normalize_rel_path(target), normalize_rel_path(base_dir))
    } else {
        // (joining an absolute path gives that path)
        let cwd = std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."));
        (
            normalize_rel_path(&cwd.join(target)),
            normalize_rel_path(&cwd.join(base_dir)),
        )
    };
    let target_parts: Vec<Component<'_>> = target.components().collect();
    let base_parts: Vec<Component<'_>> = base.components().collect();
    let shared = target_parts
        .iter()
        .zip(&base_parts)
        .take_while(|(t, b)| t == b)
        .count();
    let other_root = matches!(
        target_parts.first(),
        Some(Component::RootDir | Component::Prefix(_))
    );
    if shared == 0 && other_root {
        return target;
    }
    let mut relative = PathBuf::new();
    for part in &base_parts[shared..] {
        match part {
            Component::Normal(_) => relative.push(".."),
            Component::ParentDir => return target,
            _ => {}
        }
    }
    relative.extend(&target_parts[shared..]);
    if relative.as_os_str().is_empty() {
        relative.push(".");
    }
    relative
}

/// The path as text, with `/` between its parts.
fn slashed(path: &Path) -> String {
    path.to_string_lossy().replace('\\', "/")
}

/// Rebase relative `shapes` file paths in `card` from `card.path`'s directory to `out_file`'s directory (`EXT-34`).
fn rebase_datacard_shapes_for_out(card: &mut Datacard, out_file: &str) {
    let card_dir = Path::new(&card.path).parent().unwrap_or(Path::new(""));
    for s in &mut card.shapes {
        if s.file != "FAKE" && !Path::new(&s.file).is_absolute() {
            let from_cwd = normalize_rel_path(&card_dir.join(&s.file));
            s.file = slashed(&relative_path_to(&from_cwd, directory_of(out_file)));
        }
    }
}

/// Parse nuisance group definitions from a TOML file (`[[group]]` array, `[groups]` table,
/// or top-level `name = [patterns...]`), expanding glob patterns against `model.names` and
/// Barlow–Beeston-lite `prop_bin*` parameter names, and merge into `model.groups`.
fn load_nuisance_groups_toml(path: &str, model: &mut Model) -> Result<(), String> {
    let table: toml::Table = read_text(path)?
        .parse()
        .map_err(|e| format!("{path}: {e}"))?;

    let mut candidates: Vec<String> = model.names.clone();
    let bb_names = (0..model.bins.len())
        .filter(|&b| model.bb[b])
        .filter_map(|b| model.bb_names.get(b));
    let formula_names = model.formula_constraints.iter().map(|fc| &fc.name);
    for name in bb_names.chain(formula_names) {
        if !name.is_empty() && !candidates.contains(name) {
            candidates.push(name.clone());
        }
    }

    let expand = |group: &str, patterns: &[String], excludes: &[String]| {
        let mut members: Vec<String> = Vec::new();
        for pattern in patterns {
            let mut matched_any = false;
            for name in candidates.iter().filter(|c| datacard::matches(pattern, c)) {
                matched_any = true;
                let excluded = excludes.iter().any(|e| datacard::matches(e, name));
                if !excluded && !members.contains(name) {
                    members.push(name.clone());
                }
            }
            if !matched_any {
                if !pattern.contains(['*', '?']) {
                    return Err(format!(
                        "{path}: group '{group}' references unknown parameter '{pattern}'"
                    ));
                }
                eprintln!(
                    "warning: {path}: group '{group}' pattern '{pattern}' matched 0 parameters"
                );
            }
        }
        if members.is_empty() {
            return Err(format!("{path}: group '{group}' matched 0 parameters"));
        }
        Ok((group.to_string(), members))
    };

    let mut parsed: Vec<(String, Vec<String>)> = Vec::new();
    if let Some(list) = table.get("group").and_then(|v| v.as_array()) {
        for entry in list {
            let name = entry
                .get("name")
                .and_then(|v| v.as_str())
                .ok_or_else(|| format!("{path}: [[group]] entry missing 'name'"))?;
            let members = ["members", "nuisances", "params", "include"]
                .iter()
                .find_map(|key| entry.get(*key));
            let excluded = toml_strings(entry.get("exclude"));
            parsed.push(expand(name, &toml_strings(members), &excluded)?);
        }
    } else if let Some(sub) = table.get("groups").and_then(|v| v.as_table()) {
        for (name, members) in sub {
            if !members.is_array() {
                return Err(format!("{path}: groups.{name} must be an array of strings"));
            }
            parsed.push(expand(name, &toml_strings(Some(members)), &[])?);
        }
    } else {
        for (name, members) in table.iter().filter(|(_, v)| v.is_array()) {
            parsed.push(expand(name, &toml_strings(Some(members)), &[])?);
        }
    }

    let groups = &mut model.structure_mut().groups;
    for (name, members) in parsed {
        match groups.iter_mut().find(|(n, _)| *n == name) {
            Some(existing) => existing.1 = members,
            None => groups.push((name, members)),
        }
    }
    Ok(())
}

fn krylov_fit_cmd(args: &Args) -> Result<u8, String> {
    let mut model = load_binned_model(args)?;
    apply_primary_poi_bounds(&mut model, args)?;
    let fixed = fixed_parameters(args)?;
    let opts = krylov::KrylovOptions {
        tolerance: args.number("--tol", 1e-6)?,
        max_outer_iter: args.number("--max-iter", 100)?,
        ..krylov::KrylovOptions::default()
    };
    let res = krylov::fit_krylov(&model, &fixed, None, &opts, &print)?;
    println!(
        "\nKrylov TRON Newton-CG fit: {} (NLL = {}, EDM = {}, |g_proj| = {}, iters = {}, HVPs = {}, {:.3}s)",
        converged_text(res.converged),
        g(res.nll, 8),
        g(res.edm, 4),
        g(res.grad_norm, 4),
        res.outer_iters,
        res.total_hvps,
        res.seconds,
    );
    let value_of = |name: &str| {
        res.value(name)
            .unwrap_or_else(|| model.index(name).map_or(f64::NAN, |k| res.point[k]))
    };
    if !res.poi_errors.is_empty() {
        println!("POIs (matrix-free PCG errors):");
        for (name, err) in &res.poi_errors {
            println!("  {name:24} {:+12.6} +/- {err:.6}", value_of(name));
        }
    }
    let show = res.names.len().min(30);
    if show > 0 {
        println!("Free parameters (showing {show} of {}):", res.names.len());
        for (name, value) in res.names.iter().zip(&res.values).take(show) {
            println!("  {name:32} {value:+12.6}");
        }
    }
    args.save_json_with_dirs(|| {
        let parameters: Map<String, Value> = res
            .names
            .iter()
            .zip(&res.values)
            .map(|(name, value)| (name.clone(), json!(value)))
            .collect();
        let pois: Map<String, Value> = res
            .poi_errors
            .iter()
            .map(|(name, error)| {
                let fitted = json!({"value": value_of(name), "error": error});
                (name.clone(), fitted)
            })
            .collect();
        json!({
            "card": args.card(),
            "converged": res.converged,
            "message": res.message,
            "nll": res.nll,
            "edm": res.edm,
            "grad_norm": res.grad_norm,
            "outer_iters": res.outer_iters,
            "total_hvps": res.total_hvps,
            "seconds": res.seconds,
            "fixed": fixed_json(&fixed),
            "at_bound": res.at_bound,
            "pois": pois,
            "parameters": parameters,
        })
    })?;
    Ok(if res.converged { 0 } else { EXIT_FIT_FAILED })
}

fn converged_text(converged: bool) -> &'static str {
    if converged {
        "converged"
    } else {
        "not converged"
    }
}

fn global_impacts_cmd(args: &Args) -> Result<u8, String> {
    let mut model = load_binned_model(args)?;
    if let Some(groups_file) = args.get("--groups") {
        load_nuisance_groups_toml(groups_file, &mut model)?;
    }
    let poi = args.get("--poi").unwrap_or(&model.poi).to_string();
    // Apply optional `--r-min` / `--r-max` bounds onto the requested POI (`EXT-24`).
    let r_min: Option<f64> = args.optional_number("--r-min")?;
    let r_max: Option<f64> = args.optional_number("--r-max")?;
    if r_min.is_some() || r_max.is_some() {
        let index = model
            .index(&poi)
            .ok_or_else(|| format!("global-impacts: unknown POI '{poi}'"))?;
        apply_poi_bounds(
            args,
            "global-impacts: ",
            &mut model.bounds,
            &mut model.initial,
            index,
        )?;
    }
    let has_masked = model.channel_mask.iter().any(|&m| m);

    let failed = |fit: &str, message: &str| {
        Err(format!(
            "global-impacts: {fit} did not converge ({message})"
        ))
    };
    let (impacts, free, at_bound, point, covariance) = if args.flag("--krylov") {
        let opts = krylov::KrylovOptions::default();
        let fit = krylov::fit_krylov(&model, &[], None, &opts, &print)?;
        if !fit.converged || !fit.nll.is_finite() {
            return failed("Krylov fit", &fit.message);
        }
        let impacts = global_impacts::global_observable_impacts_from_krylov(&model, &fit, &poi)?;
        (impacts, fit.names, fit.at_bound, fit.point, None)
    } else {
        let fit = hep_combine::fit(&model, &[], None, &print)?;
        if !fit.converged || !fit.nll.is_finite() {
            return failed("fit", &fit.message);
        }
        let impacts = global_impacts::global_observable_impacts_from_fit(&model, &fit, &poi)?;
        let covariance = has_masked
            .then(|| diagnostics::full_covariance(&model, &fit))
            .filter(|covariance| all_finite(covariance));
        (impacts, fit.names, fit.at_bound, fit.point, covariance)
    };
    let masked = if has_masked {
        let held: Vec<usize> = (0..model.names.len())
            .filter(|&k| !free.contains(&model.names[k]) || at_bound.contains(&model.names[k]))
            .collect();
        global_impacts::propagate_all_masked_channels(&model, &point, &held, covariance.as_ref())
            .ok()
    } else {
        None
    };

    if !impacts.poi_error.is_finite() || impacts.poi_error <= 0.0 {
        return Err(format!(
            "global-impacts: requested POI '{poi}' has zero/non-finite variance ({} +/- {}); it was dropped or sits on an active bound — pass --r-min / --r-max to release the bound",
            impacts.poi_value, impacts.poi_error
        ));
    }
    if at_bound.contains(&poi) {
        eprintln!(
            "warning: global-impacts: POI '{poi}' best fit ({}) sits on an active bound; pass --r-min / --r-max for an unconstrained fit",
            g(impacts.poi_value, 6)
        );
    }

    println!("\n{}", impacts.summary_table(Some(30)));
    if let Some(masked) = &masked {
        println!(
            "Propagated {} masked-channel observables.",
            masked.observables.len()
        );
    }
    args.save_json_with_dirs(|| {
        let mut payload = impacts.to_json();
        if let Some(masked) = &masked {
            payload["masked_channels"] = masked.to_json();
        }
        payload
    })?;
    Ok(0)
}

/// A pyhf workspace with `--patch` applied: a JSON patch, or the patch `name` of a patch set.
fn patched_pyhf(workspace: String, args: &Args, name: Option<&str>) -> Result<String, String> {
    let Some(file) = args.get("--patch") else {
        return Ok(workspace);
    };
    let patch = std::fs::read_to_string(file).map_err(|e| format!("--patch {file}: {e}"))?;
    let value: Value =
        serde_json::from_str(&patch).map_err(|e| format!("--patch {file}: invalid JSON: {e}"))?;
    let is_patchset = value.get("patches").is_some_and(Value::is_array);
    Ok(match name {
        Some(name) if is_patchset => hs3::apply_pyhf_patchset(&workspace, &patch, name)?,
        _ => hs3::apply_pyhf_patch(&workspace, &patch)?,
    })
}

fn hs3_cmd(args: &Args) -> Result<u8, String> {
    let input = args.card();
    let name = args.get("--name");
    let kind = detect_or_error_binned_json(input)?;
    if kind != Some(BinnedJsonKind::Pyhf) && args.get("--patch").is_some() {
        return Err("hs3: --patch requires a pyhf JSON workspace input".into());
    }
    let (source_kind, model, mut pyhf_warnings) = match kind {
        Some(kind) => {
            let mut text = read_text(input)?;
            let mut source_kind = "hs3";
            if kind == BinnedJsonKind::Pyhf {
                source_kind = "pyhf";
                text = patched_pyhf(text, args, name)?;
            }
            let (model, warnings) = import_binned_json(kind, &text)?;
            (source_kind, model, warnings)
        }
        None => {
            let (_, model) = hep_combine::load(input, args.mass(), &print)?;
            ("datacard", model, Vec::new())
        }
    };

    let mut channels: Vec<&String> = Vec::new();
    for ch in &model.channel_of {
        if !channels.contains(&ch) {
            channels.push(ch);
        }
    }
    println!(
        "Loaded {source_kind} model '{input}': {} channels, {} bins, {} cells, {} parameters (POI = {})",
        channels.len(),
        model.bins.len(),
        model.cells.len(),
        model.names.len(),
        model.poi
    );

    if let Some(out) = args.get("--to-hs3") {
        let model_name = name.map_or_else(|| file_stem(input), String::from);
        let exported = hs3::export_model_to_hs3_json(&model, &model_name)?;
        save_text_with_dirs(out, &(exported + "\n"))?;
    }
    if let Some(out) = args.get("--to-pyhf") {
        let exported = hs3::export_pyhf_json_with_warnings(&model)?;
        print_warnings(&exported.warnings);
        for w in exported.warnings {
            if !pyhf_warnings.contains(&w) {
                pyhf_warnings.push(w);
            }
        }
        save_text_with_dirs(out, &(exported.json + "\n"))?;
    }

    let mut payload = json!({
        "source_kind": source_kind,
        "input": input,
        "poi": model.poi,
        "n_channels": channels.len(),
        "n_bins": model.bins.len(),
        "n_params": model.names.len(),
    });
    if !pyhf_warnings.is_empty() {
        payload["pyhf_warnings"] = json!(pyhf_warnings);
        payload["warnings"] = json!(pyhf_warnings);
    }
    let mut exit_code: u8 = 0;
    if args.flag("--fit") {
        let res = hep_combine::fit(&model, &[], None, &print)?;
        let fit_ok = res.converged && res.nll.is_finite();
        if !fit_ok {
            exit_code = EXIT_FIT_FAILED;
        }
        let value = res.point[model.primary_poi()];
        let error = fitted_error(&res, &model.poi).unwrap_or(0.0);
        println!(
            "\nFit ({}): {} = {} +/- {}, NLL = {}",
            converged_text(fit_ok),
            model.poi,
            g(value, 6),
            g(error, 5),
            g(res.nll, 8),
        );
        payload["fit"] = json!({
            "converged": fit_ok,
            "nll": res.nll,
            "edm": res.edm,
            "poi": model.poi,
            "poi_value": value,
            "poi_error": error,
        });
    }
    if args.flag("--limits") {
        let limits = stats::limits(&model, 0.95, false, true, &print)?;
        println!("\nAsymptotic CLs limits (95% CL) on {}:", model.poi);
        print_limits(&limits, &model.poi);
        payload["limits"] = limits.to_json();
    }
    args.save_json_with_dirs(|| payload)?;
    Ok(exit_code)
}

/// The observed limit, if there is one, and the expected ones, a line each.
fn print_limits(limits: &stats::Limits, poi: &str) {
    if let Some(observed) = limits.observed {
        println!("  Observed      : {poi} < {observed:.4}");
    }
    for ((label, _), limit) in stats::QUANTILES.iter().zip(&limits.expected) {
        println!("  Expected {label:>5}: {poi} < {limit:.4}");
    }
}

/// The simplified likelihood of a model, and where its moments are from: the control regions' fit if `--mask`
/// takes the signal regions out, else the model before a fit.
fn extract_simplified(args: &Args) -> Result<(simplified::SimplifiedLikelihood, String), String> {
    let mut model = BinnedInput::load(args.card(), args.mass())?.model;
    let toys: usize = args.number("--toys", 2000)?;
    let seed: u64 = args.number("--seed", 12345)?;
    if args.get("--mask").is_none() {
        // Pre-fit moments by default (NEVER double-count observed data — `EXT-22`).
        let sl = simplified::extract_simplified_likelihood_prefit(&model, toys, seed)?;
        return Ok((sl, "pre-fit".to_string()));
    }
    apply_masks(&mut model, args)?;
    let mut masked_channels: Vec<&str> = Vec::new();
    for (channel, &masked) in model.channel_of.iter().zip(&model.channel_mask) {
        if masked && !masked_channels.contains(&channel.as_str()) {
            masked_channels.push(channel);
        }
    }
    if masked_channels.is_empty() {
        return Err(
            "simplified --mask: no signal-region channel was masked (cannot run post-fit extraction without masking signal regions, as it would double-count observed data)"
                .into(),
        );
    }
    if model.channel_mask.iter().all(|&masked| masked) {
        return Err(
            "simplified --mask: all channels are masked (no control regions remain to fit); omit --mask for pre-fit moments"
                .into(),
        );
    }
    let source = format!(
        "control-region fit (masked SRs: {})",
        masked_channels.join(", ")
    );
    let b_fit = hep_combine::fit(&model, &[(model.poi.clone(), 0.0)], None, &print)?;
    let sl = simplified::extract_simplified_likelihood(&model, &b_fit, toys, seed)?;
    Ok((sl, source))
}

/// `simplified --fit`, `--limits` and `--significance` of one likelihood (`SLv1` or `SLv2`): the results asked
/// for, as JSON, and the exit code. `nuisances` is the place of r among the parameters.
fn simplified_results(
    args: &Args,
    version: &str,
    nuisances: usize,
    fit: impl Fn() -> Result<FitResult, String>,
    limits: impl Fn() -> Result<stats::Limits, String>,
    significance: impl Fn() -> Result<stats::Significance, String>,
) -> Result<(Map<String, Value>, u8), String> {
    let mut results = Map::new();
    let mut exit_code = 0;
    if args.flag("--fit") {
        let res = fit()?;
        if !res.converged || !res.nll.is_finite() {
            exit_code = EXIT_FIT_FAILED;
        }
        let r = res.point[nuisances];
        let r_err = fitted_error(&res, "r").unwrap_or(0.0);
        println!(
            "{version} fit ({}): r = {} +/- {}, NLL = {}",
            converged_text(res.converged),
            g(r, 6),
            g(r_err, 5),
            g(res.nll, 8),
        );
        let fit = json!({
            "converged": res.converged,
            "r": r,
            "r_err": r_err,
            "nll": res.nll,
            "edm": res.edm,
        });
        results.insert("fit".into(), fit);
    }
    if args.flag("--limits") {
        let limits = limits()?;
        println!("{version} asymptotic CLs limits (95% CL):");
        print_limits(&limits, "r");
        results.insert("limits".into(), limits.to_json());
    }
    if args.flag("--significance") {
        let s = significance()?;
        println!(
            "{version} discovery significance: Z = {}, q0 = {}, p0 = {}",
            g(s.significance, 6),
            g(s.q0, 6),
            g(s.pvalue, 6),
        );
        let significance = json!({
            "significance": s.significance,
            "q0": s.q0,
            "pvalue": s.pvalue,
            "best_r": s.best_r,
        });
        results.insert("significance".into(), significance);
    }
    Ok((results, exit_code))
}

fn simplified_cmd(args: &Args) -> Result<u8, String> {
    let input = args.card();
    let is_simplified_json = has_extension(Path::new(input), &["json"])
        && combine_cli::detect_binned_json(Path::new(input)).is_none();
    let (sl, moments_source) = if is_simplified_json {
        if args.get("--mask").is_some() {
            return Err(
                "simplified: --mask cannot be used when loading a pre-extracted SL JSON".into(),
            );
        }
        let sl = simplified::SimplifiedLikelihood::from_json(&read_text(input)?)?;
        (sl, "loaded from JSON".to_string())
    } else {
        extract_simplified(args)?
    };

    let has_third_moments = sl.third_moments.is_some();
    let default_mode = if has_third_moments { "sl2" } else { "sl1" };
    let version = match args.word("--mode", default_mode).as_str() {
        "sl1" | "slv1" => "SLv1",
        "sl2" | "slv2" => "SLv2",
        other => {
            return Err(format!("simplified --mode '{other}': expected sl1 or sl2"));
        }
    };
    println!(
        "SimplifiedLikelihood ({version}): {} bins, sum(obs) = {}, sum(bkg) = {}, sum(sig) = {}, M3 = {}",
        sl.n_bins(),
        g(sl.observed.iter().sum(), 6),
        g(sl.background.iter().sum(), 6),
        g(sl.signal_nominal.iter().sum(), 6),
        if has_third_moments { "present" } else { "none" },
    );
    println!("  moments source: {moments_source}");

    let mut warnings: Vec<String> = Vec::new();
    let (results, exit_code) = if version == "SLv1" {
        let lik = sl.to_slv1()?;
        simplified_results(
            args,
            version,
            lik.n_nuisances(),
            || lik.fit(None),
            || lik.limits(0.95, false, true),
            || lik.significance(false, 1.0),
        )?
    } else {
        let lik = if args.flag("--allow-clamp") {
            let (lik, clamped) = sl.to_slv2_clamped()?;
            print_warnings(&clamped);
            warnings = clamped;
            lik
        } else {
            sl.to_slv2()?
        };
        simplified_results(
            args,
            version,
            lik.n_nuisances(),
            || lik.fit(None),
            || lik.limits(0.95, false, true),
            || lik.significance(false, 1.0),
        )?
    };

    args.save_json_with_dirs(|| {
        let mut payload = sl.to_json_value();
        payload["mode"] = json!(version);
        payload["moments_source"] = json!(moments_source);
        if !warnings.is_empty() {
            payload["warnings"] = json!(warnings);
        }
        for (key, value) in results {
            payload[key] = value;
        }
        payload
    })?;
    Ok(exit_code)
}

fn bayesian_cmd(args: &Args) -> Result<u8, String> {
    use bayesian::{BayesianOptions, IntervalKind, McmcOptions, PriorKind, ProposalKind};
    let model = load_binned_model(args)?;
    let method = args.word("--method", "hmc");
    let prior = match args.word("--prior", "flat").as_str() {
        "flat" | "uniform" => PriorKind::Flat,
        "jeffreys" => PriorKind::Jeffreys,
        "log-uniform" | "log_uniform" | "loguniform" => PriorKind::LogUniform,
        other => {
            return Err(format!(
                "bayesian --prior '{other}': expected flat, jeffreys, or log-uniform"
            ));
        }
    };
    let interval = match args.word("--interval", "upper").as_str() {
        "upper" | "upper_limit" | "upper-limit" => IntervalKind::UpperLimit,
        "central" => IntervalKind::Central,
        "hpd" | "shortest_hpd" | "shortest-hpd" => IntervalKind::ShortestHpd,
        other => {
            return Err(format!(
                "bayesian --interval '{other}': expected upper, central, or hpd"
            ));
        }
    };
    let cl: f64 = args.number("--cl", 0.95)?;
    let r_min: f64 = args.number("--r-min", 0.0)?;
    let r_max: f64 = args.number("--r-max", 20.0)?;
    let seed: u64 = args.number("--seed", 12345)?;

    match method.as_str() {
        "simple" | "toymc" => {
            if args.get("--chains-json").is_some() {
                return Err(format!(
                    "bayesian: --chains-json is only available with --method mcmc or hmc (got '{method}')"
                ));
            }
            let opts = BayesianOptions {
                cl,
                r_min,
                r_max,
                prior,
                interval,
                n_toys: args.number("--toys", 4000)?,
                seed,
                ..BayesianOptions::default()
            };
            let res = if method == "simple" {
                bayesian::bayesian_simple(&model, &opts, &print)?
            } else {
                bayesian::bayesian_toy_mc(&model, &opts, &print)?
            };
            let limit_err = if res.limit_err > 0.0 {
                format!(" +/- {}", g(res.limit_err, 5))
            } else {
                String::new()
            };
            println!(
                "{} ({}, {}, {:.1}% CL) on {}: [{}, {}]{limit_err}",
                res.method,
                res.prior.as_str(),
                res.interval_kind.as_str(),
                100.0 * res.cl,
                res.poi,
                g(res.lower, 6),
                g(res.upper, 6),
            );
            println!(
                "  posterior mean = {}, median = {}, mode = {}, std = {}, log Z = {}",
                g(res.posterior_mean, 6),
                g(res.posterior_median, 6),
                g(res.posterior_mode, 6),
                g(res.posterior_std, 6),
                g(res.log_evidence, 6),
            );
            args.save_json_with_dirs(|| res.to_json())?;
        }
        "mcmc" | "mh" | "hmc" => {
            let proposal = if method == "hmc" {
                ProposalKind::PreconditionedHmc
            } else {
                ProposalKind::MetropolisHastings
            };
            let opts = McmcOptions {
                cl,
                r_min,
                r_max,
                prior,
                interval,
                proposal,
                n_chains: args.number("--chains", 4)?,
                n_samples: args.number("--samples", 2000)?,
                burn_in: args.number("--burn-in", 500)?,
                seed,
                ..McmcOptions::default()
            };
            let res = bayesian::markov_chain_mc(&model, &opts, &print)?;
            println!(
                "MarkovChainMC ({}, {}, {}, {:.1}% CL) on {}: [{}, {}]",
                res.proposal.as_str(),
                res.prior.as_str(),
                res.interval_kind.as_str(),
                100.0 * res.cl,
                res.poi,
                g(res.lower, 6),
                g(res.upper, 6),
            );
            println!(
                "  posterior mean = {}, median = {}, std = {}, split-Rhat = {}, ESS = {}, accept = {:.3}, divergences = {}",
                g(res.posterior_mean, 6),
                g(res.posterior_median, 6),
                g(res.posterior_std, 6),
                g(res.split_rhat, 5),
                g(res.ess, 5),
                res.acceptance_rate,
                res.n_divergences,
            );
            args.save_json_with_dirs(|| res.to_json())?;
            if let Some(out) = args.get("--chains-json") {
                create_parent_dirs(Path::new(out))?;
                write_json(Path::new(out), &res.debug_chains_json())?;
                println!("wrote {out}");
            }
        }
        other => {
            return Err(format!(
                "bayesian --method '{other}': expected simple, toymc, mcmc, or hmc"
            ));
        }
    }
    Ok(0)
}

fn ccc_cmd(args: &Args) -> Result<u8, String> {
    let model = load_binned_model(args)?;
    let mut groups: Vec<(String, String)> = Vec::new();
    for raw in args.all("--group") {
        let spec = raw.trim();
        if spec.is_empty() {
            return Err("ccc: --group must not be empty".into());
        }
        let (name, pattern) = spec.split_once('=').unwrap_or((spec, spec));
        let (name, pattern) = (name.trim(), pattern.trim());
        if name.is_empty() || pattern.is_empty() {
            return Err(format!(
                "ccc --group '{raw}': expected NAME=PATTERN or PATTERN"
            ));
        }
        groups.push((name.to_string(), pattern.to_string()));
    }
    let opts = ccc::CccOptions {
        groups,
        r_min: args.number("--r-min", -20.0)?,
        r_max: args.number("--r-max", 20.0)?,
        fixed_signal_strength: args.optional_number("--fixed-r")?,
        ..ccc::CccOptions::default()
    };
    let res = ccc::channel_compatibility_check(&model, &opts, &print)?;
    println!("\n{}", res.summary_table());
    args.save_json_with_dirs(|| res.to_json())?;
    Ok(0)
}

/// The html report's 1D scan of the POI, if the fit gives it a range.
fn report_scan(model: &Model, fit: &FitResult) -> Option<html_viewer::HtmlScanSeries> {
    let poi_idx = model.primary_poi();
    let best_r = fit.point[poi_idx];
    let sigma = usable_error(fit, &model.poi, 1e-4).unwrap_or(1.0);
    let (b_lo, b_hi) = model.bounds[poi_idx];
    let lo = (best_r - 2.5 * sigma).max(if b_lo.is_finite() { b_lo } else { 0.0 });
    let hi = (best_r + 2.5 * sigma)
        .max(lo + 1.0)
        .min(if b_hi.is_finite() {
            b_hi
        } else {
            best_r + 10.0 * sigma
        });
    if !(hi > lo && lo.is_finite() && hi.is_finite()) {
        return None;
    }
    let mut profile = stats::Profile::new(model).ok()?;
    let xs = evenly_spaced(lo, hi, 25);
    Some(html_viewer::HtmlScanSeries {
        label: "Total".into(),
        poi_name: model.poi.clone(),
        points: xs.into_iter().map(|x| (x, profile.q(x))).collect(),
        interval_68: None,
        interval_95: None,
    })
}

/// `html-report --mode report`: every result that the report holds.
fn analysis_report(
    args: &Args,
    card: Datacard,
    model: Model,
    title: &str,
    blind: bool,
) -> html_viewer::HtmlAnalysisReport {
    let mut report = html_viewer::HtmlAnalysisReport {
        title: title.to_string(),
        subtitle: Some(format!("{} · mH = {}", args.card(), args.mass())),
        blind,
        ..Default::default()
    };
    // Blinded report: omit observed fits/pulls/impacts/scans, run expected-only limits &
    // expected significance, and redact all observed counts from embedded JSON (`EXT-43.4`).
    if !blind {
        report.fit = hep_combine::fit(&model, &[], None, &print).ok();
        report.pulls = report.fit.as_ref().map(|fit| {
            let pull_def = pulls::PullDef::RelDiffAsymErrs;
            pulls::PullTable::from_fit(&model, fit, pull_def, Some(&model.poi))
        });
        if model.names.len() <= 100 {
            report.impacts = impacts::impacts(&model, 0.0, &[], None, &quiet).ok();
        }
    }
    report.limits = stats::limits(&model, 0.95, blind, true, &quiet).ok();
    report.significance = Some(stats::significance(&model, blind, 1.0, &quiet));
    if let Some(fit) = &report.fit {
        report.scans.extend(report_scan(&model, fit));
    }
    report.card = Some(card);
    report.model = Some(model);
    report
}

fn html_report_cmd(args: &Args) -> Result<u8, String> {
    let blind = args.flag("--blind");
    let mode = args.word("--mode", "report");
    let (card, mut model) = hep_combine::load(args.card(), args.mass(), &print)?;
    apply_masks(&mut model, args)?;
    let title = args.get("--title").map_or_else(
        || {
            let path = Path::new(args.card());
            let file = path.file_name().unwrap_or(path.as_os_str());
            format!("hep-combine: {}", file.to_string_lossy())
        },
        String::from,
    );

    let html = match mode.as_str() {
        "datacard" => {
            html_viewer::render_datacard_viewer_html_with_blind(&card, Some(&model), &title, blind)
        }
        "covariance" => {
            if blind {
                return Err(
                    "html-report: --mode covariance cannot be used with --blind (post-fit covariance on observed data would unblind observations); use --mode report --blind or --mode datacard --blind"
                        .into(),
                );
            }
            let fit = hep_combine::fit(&model, &[], None, &print)?;
            html_viewer::render_covariance_viewer_html(&fit.names, &fit.covariance, &title)
        }
        "report" => html_viewer::render_analysis_report_html(&analysis_report(
            args, card, model, &title, blind,
        )),
        other => {
            return Err(format!(
                "html-report --mode '{other}': expected report, datacard, or covariance"
            ));
        }
    };

    let out = args.out();
    create_parent_dirs(Path::new(out))?;
    write_text(Path::new(out), &html)?;
    println!(
        "wrote {out} ({} bytes, mode={mode}, blind={blind})",
        html.len()
    );
    Ok(0)
}

fn prune_card_cmd(args: &Args) -> Result<u8, String> {
    let card = datacard::read_typed(args.card())?;
    let min_lnn_effect: f64 = args.number("--min-lnn", 0.005)?;
    if !min_lnn_effect.is_finite() || min_lnn_effect < 0.0 {
        return Err(format!(
            "prune-card --min-lnn must be finite and >= 0, got {min_lnn_effect}"
        ));
    }
    let opts = cards::tools::PruneOptions::default()
        .with_min_lnn_effect(min_lnn_effect)
        .with_drop_zero_rate_backgrounds(args.flag("--drop-zero-bkg"));
    let (mut pruned, report) = cards::tools::prune_uncertainties(&card, &opts);
    print!("{}", report.summary());
    if let Some(out) = args.get("--out") {
        rebase_datacard_shapes_for_out(&mut pruned, out);
        save_text_with_dirs(out, &cards::format_datacard(&pruned))?;
    }
    if let Some(out) = args.get("--csv") {
        save_text_with_dirs(out, &cards::tools::card_to_csv(&pruned))?;
    }
    if let Some(out) = args.get("--json") {
        let records = cards::tools::card_to_records_json(&pruned);
        save_text_with_dirs(out, &(records + "\n"))?;
    }
    Ok(0)
}

fn signal_grid_cmd(args: &Args) -> Result<u8, String> {
    let base_model =
        hep_combine::api::load_binned(args.card(), args.mass()).map_err(|e| e.to_string())?;
    let grid_path = args.get("--grid").expect("checked in parse_args");
    let points = signal_grid::load_signal_grid_json(grid_path).map_err(|e| e.to_string())?;

    let blind = args.flag("--blind");
    let cl: f64 = args.number("--cl", 0.95)?;
    let qtilde = match args.number("--qtilde", 1)? {
        0 => false,
        1 => true,
        other => {
            return Err(format!("signal-grid --qtilde must be 0 or 1, got {other}"));
        }
    };
    let rule = match args.word("--rule", "CLs").as_str() {
        "cls" => LimitRule::Cls,
        "pmu" => LimitRule::Pmu,
        other => {
            return Err(format!("signal-grid --rule '{other}': expected CLs or Pmu"));
        }
    };
    let expect_signal: f64 = args.number("--expect-signal", 1.0)?;
    let opts = signal_grid::SignalGridOptions::default()
        .with_compute_limits(!args.flag("--no-limits"))
        .with_compute_significance(!args.flag("--no-significance"))
        .with_r_min(args.optional_number("--r-min")?)
        .with_r_max(args.optional_number("--r-max")?)
        .with_blind(blind)
        .with_parallel(!args.flag("--serial"))
        .with_limits_options(
            LimitsOptions::default()
                .with_cl(cl)
                .with_blind(blind)
                .with_qtilde(qtilde)
                .with_rule(rule),
        )
        .with_significance_options(
            SignificanceOptions::default()
                .with_expect_signal(expect_signal)
                .with_uncapped(args.flag("--uncapped")),
        );

    let res =
        hep_combine::api::signal_grid(&base_model, &points, &opts).map_err(|e| e.to_string())?;
    let out = args.get("--out").or_else(|| args.get("--json"));
    if out == Some("-") {
        print_json(&res.to_json())?;
        return Ok(0);
    }
    if let Some(out) = out {
        create_parent_dirs(Path::new(out))?;
        write_json(Path::new(out), &res.to_json())?;
    }
    print!("{}", res.summary_table());
    if let Some(out) = out {
        println!("wrote {out}");
    }
    Ok(0)
}

fn fit_cmd(args: &Args) -> Result<u8, String> {
    let BinnedInput {
        mut model,
        shape_files,
        ..
    } = BinnedInput::load(args.card(), args.mass())?;
    apply_model_options(&mut model, args, &print)?;
    apply_primary_poi_bounds(&mut model, args)?;
    apply_native_freezes(&mut model, args)?;
    let fixed = fixed_parameters(args)?;
    let mut res = hep_combine::fit(&model, &fixed, None, &print)?;
    let starts: usize = args.number("--starts", 0)?;
    if starts > 0 {
        let found = hep_combine::find_minima(&model, &fixed, starts, 1, 1.0, &print)?;
        let deepest = found.into_iter().next();
        res = deepest.expect("at least the default start").result;
    }
    let fit_ok = fit_is_sound(&res);
    if !fit_ok {
        eprintln!(
            "fit: did not converge or infeasible starting point (converged={}, nll={}, message={})",
            res.converged, res.nll, res.message
        );
    }
    println!("\nparameters:\n{}", res.table(None));
    println!(
        "\nleast-constrained directions:\n{}",
        res.weakest_directions(3, 4)
    );
    let stamp = provenance_stamp(args, args.card(), &shape_files, starts, "")?;
    if let Some(path) = args.get("--json") {
        let mut payload = json!({
            "card": args.card(),
            "fixed": fixed_json(&fixed),
            "converged": fit_ok,
            "message": res.message,
            "nll": res.nll,
            "edm": res.edm,
            "warnings": res.warnings,
            "parameters": parameters_json(&res),
            "covariance": covariance_json(&res),
        });
        if let Some(stamp) = stamp {
            payload["provenance"] = stamp;
        }
        write_json(Path::new(path), &payload)?;
        println!("\nwrote {path}");
    }
    Ok(if fit_ok { 0 } else { EXIT_FIT_FAILED })
}

/// The exit code of a run, its error printed after the program's name.
fn exit_code(program: &str, outcome: Result<u8, String>) -> ExitCode {
    ExitCode::from(outcome.unwrap_or_else(|e| {
        eprintln!("{program}: {e}");
        1
    }))
}

fn main() -> ExitCode {
    let argv: Vec<String> = std::env::args().skip(1).collect();
    // run through a link named `combine`, or as `hep-combine combine ...`: Combine's own command line
    let called = std::env::args().next().unwrap_or_default();
    let as_combine = Path::new(&called)
        .file_name()
        .is_some_and(|n| n == "combine");
    if as_combine || argv.first().is_some_and(|a| a == "combine") {
        let rest = if as_combine { &argv[..] } else { &argv[1..] };
        return exit_code("combine", combine_cli::main(rest));
    }
    if argv.len() == 1 && matches!(argv[0].as_str(), "--version" | "-V") {
        println!("hep-combine {}", env!("CARGO_PKG_VERSION"));
        return ExitCode::from(0);
    }
    if (argv.len() == 1 && argv[0].eq_ignore_ascii_case("--quirks=list"))
        || (argv.len() == 2 && argv[0] == "--quirks" && argv[1].eq_ignore_ascii_case("list"))
    {
        print!("{}", quirks::format_registry_table());
        return ExitCode::from(0);
    }
    if argv.is_empty() || argv.iter().any(|a| a == "-h" || a == "--help") {
        println!("{}", render_usage());
        return ExitCode::from(if argv.is_empty() { 2 } else { 0 });
    }
    match parse_args(&argv) {
        Ok(args) => {
            let spec = find_command_spec(&args.command).expect("checked in parse_args");
            exit_code("hep-combine", (spec.handler)(&args))
        }
        Err(e) => {
            eprintln!("hep-combine: {e}\n\n{}", render_usage());
            ExitCode::from(2)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn groups_from_toml_and_by_default() {
        let path =
            std::env::temp_dir().join(format!("hep_combine_groups_{}.toml", std::process::id()));
        std::fs::write(
            &path,
            "[[group]]\nname = \"low\"\ninclude = [\"*_R7_*\"]\nexclude = [\"*Btag*\"]\n\n[[group]]\nname = \"old\"\nbins = [\"*\"]\n\n[[merge]]\nlabel = \"Fakes\"\nprocesses = [\"*FAKES*\"]\n",
        )
        .unwrap();
        let (groups, merge) = groups(path.to_str(), &[]).unwrap();
        std::fs::remove_file(path).unwrap();
        assert_eq!(
            (groups[0].name.as_str(), groups[0].exclude.as_slice()),
            ("low", &["*Btag*".to_string()][..])
        );
        assert_eq!(groups[1].include, ["*"]);
        assert_eq!(
            (merge[0].name.as_str(), merge[0].include.as_slice()),
            ("Fakes", &["*FAKES*".to_string()][..])
        );
        let bins: Vec<String> = (0..61)
            .map(|i| format!("Bin_Run2_SR_A_{}J_x", i % 2))
            .collect();
        let (by_region, _) = super::groups(None, &bins).unwrap();
        assert_eq!(by_region.len(), 2);
        assert_eq!(
            by_region[0].include,
            ["Bin_Run2_SR_A_0J_*", "Bin_Run2_SR_A_0J"]
        );
        assert_eq!(super::groups(None, &bins[..3]).unwrap().0[0].name, "all");
        let arbitrary: Vec<String> = (1..=61).map(|i| format!("ch{i}")).collect();
        let (chunked, _) = super::groups(None, &arbitrary).unwrap();
        assert_eq!(chunked.len(), 2);
        assert_eq!(chunked[0].include.len(), 60);
        assert_eq!(chunked[1].include.len(), 1);
    }

    #[test]
    fn signal_key_carries_the_masses() {
        let text = "bin a\nobservation 3\nbin a a\nprocess SMS_TChiWZ_SMS_300_260 bkg\nprocess 0 1\nrate 1 2\n";
        let card = hep_combine::datacard::parse("x/card.txt", text).unwrap();
        let model = hep_combine::Model::new(&card, None).unwrap();
        assert_eq!(
            signal_key(&card, &model, "x/card.txt"),
            "SMS_TChiWZ_SMS_300_260"
        );
        let card = hep_combine::datacard::parse(
            "x/card.txt",
            &text.replace("SMS_TChiWZ_SMS_300_260", "sig"),
        )
        .unwrap();
        let model = hep_combine::Model::new(&card, None).unwrap();
        assert_eq!(signal_key(&card, &model, "x/card.txt"), "card");
        let card = hep_combine::datacard::parse(
            "x/card.txt",
            &text.replace("SMS_TChiWZ_SMS_300_260", "TChiWZ_300_292p5"),
        )
        .unwrap();
        let model = hep_combine::Model::new(&card, None).unwrap();
        assert_eq!(signal_key(&card, &model, "x/card.txt"), "TChiWZ_300_292p5");
    }

    #[test]
    fn options_belong_to_their_command() {
        let argv = |s: &str| s.split(' ').map(String::from).collect::<Vec<_>>();
        assert!(parse_args(&argv("limits a.txt b.txt --blind --json x.json")).is_ok());
        assert!(parse_args(&argv("fit a.txt --blind")).is_err());
        assert!(parse_args(&argv("diagnostics a.txt")).is_err()); // --out is required
        assert!(parse_args(&argv("fit a.txt b.txt")).is_err());
        let a = parse_args(&argv(
            "fit a.txt --fix r=0 --fix=lumi=1 --freeze lumi --freeze-groups theory",
        ))
        .unwrap();
        assert_eq!(a.all("--fix"), ["r=0", "lumi=1"]);
        assert_eq!(a.all("--freeze"), ["lumi"]);
        assert_eq!(a.all("--freeze-groups"), ["theory"]);
        assert!(parse_args(&argv(
            "diagnostics a.txt --out d --do95 --init-from-bonly --save-norms --freeze bk"
        ))
        .is_ok());
        assert!(parse_args(&argv(
            "combine-cards ch1=a.txt ch2=b.txt --out c.txt --no-prune --xc bad"
        ))
        .is_ok());
        assert!(parse_args(&argv("breakdown a.txt --groups theory,exp --json bd.json")).is_ok());
        assert!(parse_args(&argv(
            "fast-scan a.txt --points 21 --n-sigma 2 --match lumi --fix r=1"
        ))
        .is_ok());
        assert!(parse_args(&argv("postfit-shapes a.txt")).is_err()); // --out is required
        assert!(parse_args(&argv(
            "postfit-shapes a.txt --out shapes.root --toys 10 --covariance --freeze lumi"
        ))
        .is_ok());
        assert!(parse_args(&argv(
            "pulls a.txt --pull-def compatAsym --sort impact --format json --top 5"
        ))
        .is_ok());
        assert!(parse_args(&argv(
            "scan a.txt --points 20 --r-min 0 --r-max 5 --breakdown theory --json s.json"
        ))
        .is_ok());
        assert!(parse_args(&argv("plot-scan s.json")).is_err()); // --out is required
        assert!(parse_args(&argv(
            "plot-scan s.json --out s.pdf --breakdown stat=stat.json --title Scan"
        ))
        .is_ok());
        assert!(parse_args(&argv(
            "gof a.txt --toys 50 --seed 7 --json g.json --plot g.pdf"
        ))
        .is_ok());
        assert!(parse_args(&argv("plot-gof g.json")).is_err()); // --out is required
        assert!(parse_args(&argv("plot-gof g.json --out g.pdf --mass 125 --title GoF")).is_ok());
        // Wave 2 enhancements & flagship subcommands
        assert!(parse_args(&argv(
            "fit a.txt --model multiSignalModel --po map=.*/sig:r1 --mask SR --r-min -5"
        ))
        .is_ok());
        assert!(parse_args(&argv("limits a.txt --qtilde 0 --rule Pmu --r-min -5 --signal-for-expected 1 --single-point 1.5")).is_ok());
        assert!(parse_args(&argv(
            "significance a.txt --uncapped --pvalue --null-signal 1.0 --r-min -5"
        ))
        .is_ok());
        assert!(parse_args(&argv("unfold a.txt")).is_err()); // --pois is required
        assert!(parse_args(&argv("unfold a.txt --pois r1,r2,r3 --order 2 --delta 0.5 --scan-deltas 0.1,0.5,1.0 --widths 10,20,30 --bias-truth 1,1.2,0.8 --allow-negative --json u.json")).is_ok());
        assert!(parse_args(&argv(
            "unfold a.txt --pois r1,r2,r3 --no-negative --json u.json"
        ))
        .is_ok());
        assert!(parse_args(&argv("hybrid-limits a.txt --test-stat LHC --mode frequentist --rule CLs --toys 200 --cl 0.95 --expected --r-min 0 --r-max 5 --seed 7 --grid-out g.json --plot h.png --json hl.json")).is_ok());
        assert!(parse_args(&argv(
            "hybrid-limits --from-grid g.json --cl 0.95 --rule Pmu"
        ))
        .is_ok());
        assert!(parse_args(&argv("feldman-cousins a.txt --cl 0.90 --toys 200 --points 11 --r-min 0 --r-max 4 --mode no-syst --seed 3 --json fc.json")).is_ok());
        assert!(parse_args(&argv("lee scan.json --c0 1.0 --z-max 3.5 --json lee.json")).is_ok());
        assert!(parse_args(&argv("contour a.txt --pois r1,r2 --model multiSignalModel --po map=.*/s1:r1 --algo contour2d --points 25 --sm 1,1 --float-other-pois --fast-scan --out c.png --json c.json")).is_ok());
        assert!(parse_args(&argv("toys a.txt --toys 50")).is_err()); // --out is required
        assert!(parse_args(&argv("toys a.txt --out t.json")).is_err()); // --toys is required
        assert!(parse_args(&argv(
            "toys a.txt --toys 50 --r 1.0 --mode prior --seed 9 --out t.json"
        ))
        .is_ok());
        assert!(parse_args(&argv("abcd a.txt")).is_err()); // --spec is required
        assert!(parse_args(&argv("abcd a.txt --spec abcd.toml --json abcd.json")).is_ok());
        assert!(parse_args(&argv("batch-script --backend condor --grid-points 0.5,1.0")).is_err()); // --out required
        assert!(parse_args(&argv("batch-script --backend slurm --command hep-combine --grid-points 0.5,1.0,1.5 --out jobs --name run1")).is_ok());
        // Wave 3 flagship subcommands
        assert!(parse_args(&argv(
            "inspect-workspace ws.root --ws w --export-hs3 out.json --json"
        ))
        .is_ok());
        assert!(parse_args(&argv("inspect-workspace ws.root --json=foo")).is_err()); // --json is a flag on inspect-workspace
        assert!(parse_args(&argv("parametric-fit ws.root --ws w --data data_obs --pois r --fix MH=125 --r-min -2 --r-max 5 --mass 125 --snapshot s0 --sumw2 --strategy bnb --json out.json --plot out.svg --channel ch1 --bins 30 --log-y")).is_ok());
        assert!(parse_args(&argv("envelope-scan ws.root --ws w --data data_obs --poi r --min -1 --max 3 --points 25 --strategy exhaustive --fix MH=125 --stat-only --mass 125 --json env.json --plot env.svg")).is_ok());
        assert!(parse_args(&argv("bias-study ws.root --ws w --data data_obs --poi r --toys 20 --inject 0,1 --truth 0,1 --fit-fixed --fix MH=125 --strategy coord --seed 7 --threshold 0.14 --mass 125 --json bias.json --plot bias.svg")).is_ok());
        assert!(parse_args(&argv(
            "limits ws.root --ws w --data data_obs --cl 0.95 --rule Pmu"
        ))
        .is_ok());
        assert!(parse_args(&argv(
            "significance ws.root --ws w --data data_obs --uncapped --pvalue"
        ))
        .is_ok());
        // Wave 4 flagship subcommands & gof --algo
        assert!(parse_args(&argv(
            "gof a.txt --algo ks --toys 50 --seed 7 --json g.json"
        ))
        .is_ok());
        assert!(parse_args(&argv(
            "gof a.txt --algo ad --toys 50 --seed 7 --json g.json"
        ))
        .is_ok());
        assert!(parse_args(&argv("krylov-fit a.txt --fix r=0 --tol 1e-7 --max-iter 50 --r-min -2 --r-max 5 --mass 125 --json k.json")).is_ok());
        assert!(parse_args(&argv(
            "global-impacts a.txt --poi r --groups g.toml --krylov --mass 125 --json gi.json"
        ))
        .is_ok());
        assert!(parse_args(&argv(
            "hs3 a.txt --to-hs3 out.json --to-pyhf pyhf.json --name m1 --fit --limits --mass 125"
        ))
        .is_ok());
        assert!(parse_args(&argv(
            "hs3 base.json --patch p.json --name sig1 --fit --limits"
        ))
        .is_ok());
        assert!(parse_args(&argv("simplified a.txt --toys 500 --seed 7 --json sl.json --mode sl2 --fit --limits --significance --mass 125")).is_ok());
        assert!(parse_args(&argv("bayesian a.txt --method hmc --prior jeffreys --interval hpd --cl 0.95 --chains 2 --samples 100 --burn-in 50 --seed 7 --r-min 0 --r-max 10 --json b.json --chains-json c.json")).is_ok());
        assert!(parse_args(&argv("ccc a.txt --group chA=A* --r-min -5 --r-max 5 --fixed-r 1.0 --mass 125 --json ccc.json")).is_ok());
        assert!(parse_args(&argv("html-report a.txt")).is_err()); // --out is required
        assert!(parse_args(&argv(
            "html-report a.txt --out rep.html --mode report --title Test --mass 125"
        ))
        .is_ok());
        assert!(parse_args(&argv(
            "prune-card a.txt --out p.txt --min-lnn 0.01 --drop-zero-bkg --csv t.csv --json t.json"
        ))
        .is_ok());
        assert!(parse_args(&argv("quirks")).is_ok());
        assert!(parse_args(&argv("quirks --json")).is_ok());
        assert!(parse_args(&argv("migrate")).is_ok());
        assert!(parse_args(&argv("migrate --json")).is_ok());
        assert!(parse_args(&argv("fit a.txt --provenance --json f.json")).is_ok());
        assert!(parse_args(&argv("limits a.txt --provenance --json l.json")).is_ok());
        assert!(parse_args(&argv("significance a.txt --provenance --json s.json")).is_ok());
        // Wave 1B native CLI options
        assert!(parse_args(&argv("diagnostics a.txt --out d --toys 10 --seed 42")).is_ok());
        assert!(parse_args(&argv(
            "parametric-fit ws.root --asymptotic-error --json out.json"
        ))
        .is_ok());
        assert!(parse_args(&argv(
            "hybrid-limits a.txt --significance --pvalue --toys 100 --seed 7 --json hs.json"
        ))
        .is_ok());
        assert!(parse_args(&argv(
            "limits a.txt --abcd-spec abcd.toml --unfold-pois r0,r1"
        ))
        .is_ok());
        assert!(parse_args(&argv("fit a.txt --abcd-spec abcd.toml --unfold-pois r0,r1")).is_ok());
        assert!(parse_args(&argv("gof a.txt --abcd-spec abcd.toml --mask SR")).is_ok());
        // Wave 5 R&D signal-grid subcommand
        assert!(parse_args(&argv("signal-grid base.txt")).is_err()); // --grid is required
        assert!(parse_args(&argv("signal-grid base.txt --grid g.json --out res.json --blind --r-min -2 --r-max 10 --no-limits --no-significance --mass 125")).is_ok());
    }

    #[test]
    fn command_registry_and_generated_usage_are_consistent() {
        let usage = render_usage();
        let mut seen_cmds = std::collections::HashSet::new();
        for spec in COMMANDS {
            assert!(
                seen_cmds.insert(spec.name),
                "duplicate command '{}' in COMMANDS registry",
                spec.name
            );
            assert!(
                usage.contains(&format!("hep-combine {}", spec.name)),
                "command '{}' missing from generated usage:\n{usage}",
                spec.name
            );
            assert!(
                find_command_spec(spec.name).is_some(),
                "find_command_spec('{}') failed",
                spec.name
            );
            let mut seen_opts = std::collections::HashSet::new();
            for (opt, _) in spec.options() {
                assert!(
                    seen_opts.insert(opt),
                    "command '{}' has duplicate option '{opt}'",
                    spec.name
                );
            }
            for &req in spec.required_options {
                assert!(
                    spec.options().any(|(opt, _)| opt == req),
                    "command '{}' requires undeclared option '{req}'",
                    spec.name
                );
            }
            if let PositionalArity::OneOrZeroIfOption(opt) = spec.arity {
                assert!(
                    spec.options().any(|(o, _)| o == opt),
                    "command '{}' arity references undeclared option '{opt}'",
                    spec.name
                );
            }
        }
        assert!(
            usage.contains("hep-combine combine"),
            "generated usage must list combine drop-in CLI"
        );
    }
}
