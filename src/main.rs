//! `hep-combine` command-line binary.
//!
//! Subcommands, option schemas, required flags, positional arities, usage synopses, and dispatch
//! handlers are defined in one single source of truth ([`COMMANDS`]) and rendered dynamically by
//! [`render_usage`] (`ARCH-08`, `CLI-24`). CMS Combine drop-in CLI invocations (`hep-combine combine ...`
//! or symlink `combine ...`) dispatch directly to [`hep_combine::combine_cli::main`].

use std::path::{Path, PathBuf};
use std::process::ExitCode;

use serde_json::{json, Map, Value};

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

/// Single source of truth describing one native `hep-combine` subcommand: name, usage synopsis,
/// allowed options `(flag, takes_value)`, required options, positional arity, and handler (`ARCH-08`, `CLI-24`).
struct CommandSpec {
    name: &'static str,
    synopsis: &'static str,
    options: &'static [(&'static str, bool)],
    required_options: &'static [&'static str],
    arity: PositionalArity,
    handler: fn(&Args) -> Result<u8, String>,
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
  --backend B         batch-script: condor or slurm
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

/// Authoritative registry of all 40 native `hep-combine` subcommands (`ARCH-08`, `CLI-24`).
const COMMANDS: &[CommandSpec] = &[
    CommandSpec {
        name: "summary",
        synopsis: "<card>",
        options: &[("--mass", true)],
        required_options: &[],
        arity: PositionalArity::One,
        handler: summary_cmd,
    },
    CommandSpec {
        name: "lint",
        synopsis: "<card> [--max-kappa 3]",
        options: &[("--mass", true), ("--max-kappa", true)],
        required_options: &[],
        arity: PositionalArity::One,
        handler: lint_cmd,
    },
    CommandSpec {
        name: "validate",
        synopsis: "<card> [--json FILE] [--official-json FILE] [--print-level 1] [--check-uncert-over 0.1]\n                              [--report-sig-under 0.001] [--report-bin-err-over 2] [--max-kappa 3]",
        options: &[
            ("--mass", true),
            ("--json", true),
            ("--official-json", true),
            ("--print-level", true),
            ("--check-uncert-over", true),
            ("--report-sig-under", true),
            ("--report-bin-err-over", true),
            ("--max-kappa", true),
        ],
        required_options: &[],
        arity: PositionalArity::One,
        handler: validate,
    },
    CommandSpec {
        name: "fit",
        synopsis: "<card> [--model SPEC] [--po OPT] [--model-file FILE] [--abcd-spec FILE] [--unfold-pois LIST] [--mask SPEC] [--r-min R] [--r-max R]\n                              [--fix r=0] [--freeze SEL] [--freeze-groups GRP] [--starts N] [--json out.json] [--provenance]",
        options: &[
            ("--mass", true),
            ("--model", true),
            ("--po", true),
            ("--model-file", true),
            ("--abcd-spec", true),
            ("--unfold-pois", true),
            ("--mask", true),
            ("--r-min", true),
            ("--r-max", true),
            ("--fix", true),
            ("--freeze", true),
            ("--freeze-groups", true),
            ("--starts", true),
            ("--json", true),
            ("--provenance", false),
        ],
        required_options: &[],
        arity: PositionalArity::One,
        handler: fit,
    },
    CommandSpec {
        name: "limits",
        synopsis: "<card> [<card> ...] [--model SPEC] [--po OPT] [--model-file FILE] [--abcd-spec FILE] [--unfold-pois LIST] [--mask SPEC] [--r-min R]\n                              [--qtilde 0|1] [--rule CLs|Pmu] [--signal-for-expected R] [--single-point R]\n                              [--json limits.json] [--provenance] [--blind] [--cl 0.95]",
        options: &[
            ("--mass", true),
            ("--ws", true),
            ("--data", true),
            ("--model", true),
            ("--po", true),
            ("--model-file", true),
            ("--abcd-spec", true),
            ("--unfold-pois", true),
            ("--mask", true),
            ("--r-min", true),
            ("--cl", true),
            ("--blind", false),
            ("--qtilde", true),
            ("--rule", true),
            ("--signal-for-expected", true),
            ("--single-point", true),
            ("--json", true),
            ("--provenance", false),
        ],
        required_options: &[],
        arity: PositionalArity::Many,
        handler: limits_or_significance,
    },
    CommandSpec {
        name: "significance",
        synopsis: "<card> [<card> ...] [--model SPEC] [--po OPT] [--model-file FILE] [--abcd-spec FILE] [--unfold-pois LIST] [--mask SPEC] [--r-min R]\n                              [--uncapped] [--pvalue] [--null-signal R] [--expected [--expect-signal 1]] [--json out.json] [--provenance]",
        options: &[
            ("--mass", true),
            ("--ws", true),
            ("--data", true),
            ("--model", true),
            ("--po", true),
            ("--model-file", true),
            ("--abcd-spec", true),
            ("--unfold-pois", true),
            ("--mask", true),
            ("--r-min", true),
            ("--uncapped", false),
            ("--pvalue", false),
            ("--null-signal", true),
            ("--expected", false),
            ("--expect-signal", true),
            ("--json", true),
            ("--provenance", false),
        ],
        required_options: &[],
        arity: PositionalArity::Many,
        handler: limits_or_significance,
    },
    CommandSpec {
        name: "diagnostics",
        synopsis: "<card> --out DIR [--model SPEC] [--po OPT] [--model-file FILE] [--abcd-spec FILE] [--unfold-pois LIST] [--mask SPEC] [--r-min R]\n                              [--toys N] [--seed S] [--groups groups.toml] [--skip-sb] [--robust-hesse] [--profile-nuisances]\n                              [--freeze SEL] [--freeze-groups GRP] [--do95] [--init-from-bonly] [--save-norms] [--no-plots] [--no-linearity-check]",
        options: &[
            ("--mass", true),
            ("--model", true),
            ("--po", true),
            ("--model-file", true),
            ("--abcd-spec", true),
            ("--unfold-pois", true),
            ("--mask", true),
            ("--r-min", true),
            ("--out", true),
            ("--toys", true),
            ("--seed", true),
            ("--groups", true),
            ("--skip-sb", false),
            ("--robust-hesse", false),
            ("--profile-nuisances", false),
            ("--freeze", true),
            ("--freeze-groups", true),
            ("--do95", false),
            ("--init-from-bonly", false),
            ("--save-norms", false),
            ("--no-plots", false),
            ("--no-linearity-check", false),
            ("--format", true),
        ],
        required_options: &["--out"],
        arity: PositionalArity::One,
        handler: diagnostics,
    },
    CommandSpec {
        name: "impacts",
        synopsis: "<card> --out DIR [--model SPEC] [--po OPT] [--model-file FILE] [--abcd-spec FILE] [--unfold-pois LIST] [--mask SPEC]\n                              [--poi P1[,P2,...]] [--approx profile|hesse|robust|linear-exact|linear-newton] [--r-min 0] [--expected [--expect-signal 1]] [--top 30]",
        options: &[
            ("--mass", true),
            ("--model", true),
            ("--po", true),
            ("--model-file", true),
            ("--abcd-spec", true),
            ("--unfold-pois", true),
            ("--mask", true),
            ("--out", true),
            ("--poi", true),
            ("--approx", true),
            ("--r-min", true),
            ("--expected", false),
            ("--expect-signal", true),
            ("--top", true),
            ("--format", true),
        ],
        required_options: &["--out"],
        arity: PositionalArity::One,
        handler: impacts,
    },
    CommandSpec {
        name: "combine-cards",
        synopsis: "[label=]card1.txt [label=]card2.txt ... [--out FILE] [--no-prune] [--xc REGEX] [--ic REGEX]",
        options: &[
            ("--out", true),
            ("--no-prune", false),
            ("--xc", true),
            ("--ic", true),
        ],
        required_options: &[],
        arity: PositionalArity::Many,
        handler: combine_cards_cmd,
    },
    CommandSpec {
        name: "breakdown",
        synopsis: "<card> [--groups g1,g2,...] [--mass M] [--json FILE]",
        options: &[
            ("--groups", true),
            ("--abcd-spec", true),
            ("--unfold-pois", true),
            ("--mass", true),
            ("--json", true),
        ],
        required_options: &[],
        arity: PositionalArity::One,
        handler: breakdown_cmd,
    },
    CommandSpec {
        name: "fast-scan",
        synopsis: "<card> [--points 51] [--n-sigma 3] [--match PAT] [--exclude PAT] [--fix p=v] [--mass M] [--json FILE]",
        options: &[
            ("--points", true),
            ("--n-sigma", true),
            ("--match", true),
            ("--exclude", true),
            ("--fix", true),
            ("--abcd-spec", true),
            ("--unfold-pois", true),
            ("--mass", true),
            ("--json", true),
        ],
        required_options: &[],
        arity: PositionalArity::One,
        handler: fast_scan_cmd,
    },
    CommandSpec {
        name: "postfit-shapes",
        synopsis: "<card> --out shapes.root [--toys N] [--covariance] [--freeze p1,p2] [--json summary.json] [--mass M]",
        options: &[
            ("--out", true),
            ("--toys", true),
            ("--covariance", false),
            ("--freeze", true),
            ("--abcd-spec", true),
            ("--unfold-pois", true),
            ("--json", true),
            ("--mass", true),
        ],
        required_options: &["--out"],
        arity: PositionalArity::One,
        handler: postfit_shapes_cmd,
    },
    CommandSpec {
        name: "pulls",
        synopsis: "<card> [--pull-def relDiffAsymErrs|diffPullAsym|unconstPullAsym|compatAsym] [--combine-bug-compat] [--profile-nuisances]\n                              [--sort abs_pull|constraint|impact|name] [--format text|markdown|latex|json] [--top N] [--mass M]",
        options: &[
            ("--pull-def", true),
            ("--combine-bug-compat", false),
            ("--profile-nuisances", false),
            ("--sort", true),
            ("--format", true),
            ("--top", true),
            ("--abcd-spec", true),
            ("--unfold-pois", true),
            ("--mass", true),
        ],
        required_options: &[],
        arity: PositionalArity::One,
        handler: pulls_cmd,
    },
    CommandSpec {
        name: "scan",
        synopsis: "<card> [--model SPEC] [--po OPT] [--model-file FILE] [--mask SPEC]\n                              [--points 50] [--r-min X] [--r-max Y] [--breakdown grp1,grp2,...]\n                              [--out scan.pdf] [--json scan.json] [--mass M]",
        options: &[
            ("--model", true),
            ("--po", true),
            ("--model-file", true),
            ("--abcd-spec", true),
            ("--unfold-pois", true),
            ("--mask", true),
            ("--points", true),
            ("--r-min", true),
            ("--r-max", true),
            ("--breakdown", true),
            ("--out", true),
            ("--json", true),
            ("--mass", true),
        ],
        required_options: &[],
        arity: PositionalArity::One,
        handler: scan_cmd,
    },
    CommandSpec {
        name: "plot-scan",
        synopsis: "<scan.json> --out FILE [--breakdown label=file.json] [--title TEXT]",
        options: &[("--out", true), ("--breakdown", true), ("--title", true)],
        required_options: &["--out"],
        arity: PositionalArity::One,
        handler: plot_scan_cmd,
    },
    CommandSpec {
        name: "gof",
        synopsis: "<card> [--algo saturated|ks|ad] [--toys 200] [--seed 1] [--mass M] [--json gof.json] [--plot gof.pdf]",
        options: &[
            ("--algo", true),
            ("--toys", true),
            ("--seed", true),
            ("--abcd-spec", true),
            ("--unfold-pois", true),
            ("--mask", true),
            ("--mass", true),
            ("--json", true),
            ("--plot", true),
        ],
        required_options: &[],
        arity: PositionalArity::One,
        handler: gof_cmd,
    },
    CommandSpec {
        name: "plot-gof",
        synopsis: "<gof.json> --out FILE [--mass M] [--title TEXT]",
        options: &[("--out", true), ("--mass", true), ("--title", true)],
        required_options: &["--out"],
        arity: PositionalArity::One,
        handler: plot_gof_cmd,
    },
    CommandSpec {
        name: "plot-limits",
        synopsis: "<limits.json> --out FILE [--xsec xsec.csv] [--br 1] [--process generic] [--bands]\n                              [--expected-only] [--lumi TEXT] [--note TEXT]",
        options: &[
            ("--out", true),
            ("--xsec", true),
            ("--br", true),
            ("--process", true),
            ("--bands", false),
            ("--expected-only", false),
            ("--lumi", true),
            ("--note", true),
        ],
        required_options: &["--out"],
        arity: PositionalArity::One,
        handler: plot_limits,
    },
    CommandSpec {
        name: "unfold",
        synopsis: "<card> --pois p1,p2,... [--order 0|1|2] [--delta D] [--scan-deltas d1,d2,...]\n                              [--widths w1,w2,...] [--bias-truth v1,v2,...] [--no-negative] [--allow-negative] [--mass M] [--json FILE]",
        options: &[
            ("--pois", true),
            ("--order", true),
            ("--delta", true),
            ("--scan-deltas", true),
            ("--widths", true),
            ("--bias-truth", true),
            ("--no-negative", false),
            ("--allow-negative", false),
            ("--model", true),
            ("--po", true),
            ("--model-file", true),
            ("--abcd-spec", true),
            ("--mask", true),
            ("--mass", true),
            ("--json", true),
        ],
        required_options: &["--pois"],
        arity: PositionalArity::One,
        handler: unfold_cmd,
    },
    CommandSpec {
        name: "hybrid-limits",
        synopsis: "<card> [--test-stat LHC|LEP|TEV|LHCFC|Profile|MLZ] [--mode frequentist|prior|no-syst]\n                              [--rule CLs|Pmu] [--toys 500] [--cl 0.95] [--expected] [--significance] [--pvalue] [--r-min X] [--r-max Y] [--seed S]\n                              [--grid-out FILE] [--from-grid FILE] [--plot FILE] [--mass M] [--json FILE]",
        options: &[
            ("--test-stat", true),
            ("--mode", true),
            ("--rule", true),
            ("--toys", true),
            ("--cl", true),
            ("--expected", false),
            ("--significance", false),
            ("--pvalue", false),
            ("--r-min", true),
            ("--r-max", true),
            ("--seed", true),
            ("--grid-out", true),
            ("--from-grid", true),
            ("--plot", true),
            ("--model", true),
            ("--po", true),
            ("--model-file", true),
            ("--abcd-spec", true),
            ("--unfold-pois", true),
            ("--mask", true),
            ("--mass", true),
            ("--json", true),
        ],
        required_options: &[],
        arity: PositionalArity::OneOrZeroIfOption("--from-grid"),
        handler: hybrid_limits_cmd,
    },
    CommandSpec {
        name: "feldman-cousins",
        synopsis: "<card> [--cl 0.90] [--toys 500] [--points 25] [--r-min X] [--r-max Y]\n                              [--mode frequentist|prior|no-syst] [--seed S] [--mass M] [--json FILE]",
        options: &[
            ("--cl", true),
            ("--toys", true),
            ("--points", true),
            ("--r-min", true),
            ("--r-max", true),
            ("--mode", true),
            ("--seed", true),
            ("--model", true),
            ("--po", true),
            ("--model-file", true),
            ("--abcd-spec", true),
            ("--unfold-pois", true),
            ("--mask", true),
            ("--mass", true),
            ("--json", true),
        ],
        required_options: &[],
        arity: PositionalArity::One,
        handler: feldman_cousins_cmd,
    },
    CommandSpec {
        name: "lee",
        synopsis: "<scan.json> [--c0 1.0] [--z-max Z] [--json FILE]",
        options: &[("--c0", true), ("--z-max", true), ("--json", true)],
        required_options: &[],
        arity: PositionalArity::One,
        handler: lee_cmd,
    },
    CommandSpec {
        name: "contour",
        synopsis: "<card> [--pois p1,p2] [--model SPEC] [--po OPT] [--model-file FILE]\n                              [--algo contour2d|grid|cross|fixed|random] [--points N] [--sm X,Y]\n                              [--float-other-pois] [--fast-scan] [--out FILE] [--mass M] [--json FILE]",
        options: &[
            ("--pois", true),
            ("--model", true),
            ("--po", true),
            ("--model-file", true),
            ("--abcd-spec", true),
            ("--unfold-pois", true),
            ("--mask", true),
            ("--algo", true),
            ("--points", true),
            ("--sm", true),
            ("--float-other-pois", false),
            ("--fast-scan", false),
            ("--r-min", true),
            ("--r-max", true),
            ("--cl", true),
            ("--seed", true),
            ("--title", true),
            ("--out", true),
            ("--mass", true),
            ("--json", true),
        ],
        required_options: &[],
        arity: PositionalArity::One,
        handler: contour_cmd,
    },
    CommandSpec {
        name: "toys",
        synopsis: "<card> --toys N [--r 1.0] [--mode frequentist|prior|no-syst] [--seed S] [--mass M] --out FILE",
        options: &[
            ("--toys", true),
            ("--r", true),
            ("--mode", true),
            ("--seed", true),
            ("--model", true),
            ("--po", true),
            ("--model-file", true),
            ("--abcd-spec", true),
            ("--unfold-pois", true),
            ("--mask", true),
            ("--mass", true),
            ("--out", true),
        ],
        required_options: &["--out", "--toys"],
        arity: PositionalArity::One,
        handler: toys_cmd,
    },
    CommandSpec {
        name: "abcd",
        synopsis: "<card> --spec FILE [--mass M] [--json FILE]",
        options: &[
            ("--spec", true),
            ("--model", true),
            ("--po", true),
            ("--model-file", true),
            ("--unfold-pois", true),
            ("--mask", true),
            ("--r-min", true),
            ("--mass", true),
            ("--json", true),
        ],
        required_options: &["--spec"],
        arity: PositionalArity::One,
        handler: abcd_cmd,
    },
    CommandSpec {
        name: "batch-script",
        synopsis: "--backend condor|slurm --command CMD --grid-points r1,r2,... --out DIR [--name NAME]",
        options: &[
            ("--backend", true),
            ("--command", true),
            ("--grid-points", true),
            ("--out", true),
            ("--name", true),
            ("--toys", true),
            ("--jobs-per-point", true),
            ("--seed", true),
            ("--test-stat", true),
            ("--mode", true),
            ("--rule", true),
            ("--cl", true),
            ("--threads", true),
            ("--walltime", true),
            ("--partition", true),
            ("--memory-mb", true),
        ],
        required_options: &["--out", "--backend", "--grid-points"],
        arity: PositionalArity::ZeroOrOne,
        handler: batch_script_cmd,
    },
    CommandSpec {
        name: "inspect-workspace",
        synopsis: "<file> [--ws NAME] [--export-hs3 OUT.json] [--json]",
        options: &[("--ws", true), ("--export-hs3", true), ("--json", false)],
        required_options: &[],
        arity: PositionalArity::One,
        handler: inspect_workspace_cmd,
    },
    CommandSpec {
        name: "parametric-fit",
        synopsis: "<file> [--ws NAME] [--data NAME] [--pois LIST] [--fix p=v] [--r-min X] [--r-max X]\n                              [--mass M] [--snapshot NAME] [--sumw2] [--asymptotic-error] [--strategy auto|exhaustive|coord|bnb]\n                              [--json OUT] [--plot OUT] [--channel CH] [--bins N] [--log-y]",
        options: &[
            ("--ws", true),
            ("--data", true),
            ("--pois", true),
            ("--fix", true),
            ("--r-min", true),
            ("--r-max", true),
            ("--mass", true),
            ("--snapshot", true),
            ("--sumw2", false),
            ("--asymptotic-error", false),
            ("--strategy", true),
            ("--json", true),
            ("--plot", true),
            ("--channel", true),
            ("--bins", true),
            ("--log-y", false),
        ],
        required_options: &[],
        arity: PositionalArity::One,
        handler: parametric_fit_cmd,
    },
    CommandSpec {
        name: "envelope-scan",
        synopsis: "<file> [--ws NAME] [--data NAME] [--poi NAME] [--min LO] [--max HI] [--points N]\n                              [--strategy auto|exhaustive|coord|bnb] [--fix p=v] [--stat-only] [--mass M]\n                              [--json OUT] [--plot OUT]",
        options: &[
            ("--ws", true),
            ("--data", true),
            ("--poi", true),
            ("--min", true),
            ("--max", true),
            ("--points", true),
            ("--strategy", true),
            ("--fix", true),
            ("--stat-only", false),
            ("--mass", true),
            ("--json", true),
            ("--plot", true),
        ],
        required_options: &[],
        arity: PositionalArity::One,
        handler: envelope_scan_cmd,
    },
    CommandSpec {
        name: "bias-study",
        synopsis: "<file> [--ws NAME] [--data NAME] [--poi NAME] [--toys N] [--inject 0,1]\n                              [--truth LIST] [--fit-fixed] [--fix p=v] [--strategy auto|exhaustive|coord|bnb]\n                              [--seed S] [--threshold 0.14] [--mass M] [--json OUT] [--plot OUT]",
        options: &[
            ("--ws", true),
            ("--data", true),
            ("--poi", true),
            ("--toys", true),
            ("--inject", true),
            ("--truth", true),
            ("--fit-fixed", false),
            ("--fix", true),
            ("--strategy", true),
            ("--seed", true),
            ("--threshold", true),
            ("--mass", true),
            ("--json", true),
            ("--plot", true),
        ],
        required_options: &[],
        arity: PositionalArity::One,
        handler: bias_study_cmd,
    },
    CommandSpec {
        name: "krylov-fit",
        synopsis: "<card> [--fix p=v] [--tol T] [--max-iter N] [--r-min X] [--r-max X] [--mass M] [--json OUT]",
        options: &[
            ("--fix", true),
            ("--tol", true),
            ("--max-iter", true),
            ("--r-min", true),
            ("--r-max", true),
            ("--abcd-spec", true),
            ("--unfold-pois", true),
            ("--mass", true),
            ("--json", true),
        ],
        required_options: &[],
        arity: PositionalArity::One,
        handler: krylov_fit_cmd,
    },
    CommandSpec {
        name: "global-impacts",
        synopsis: "<card> [--poi NAME] [--groups groups.toml] [--r-min X] [--r-max X] [--mask SPEC] [--krylov] [--mass M] [--json OUT]",
        options: &[
            ("--poi", true),
            ("--groups", true),
            ("--r-min", true),
            ("--r-max", true),
            ("--abcd-spec", true),
            ("--unfold-pois", true),
            ("--mask", true),
            ("--krylov", false),
            ("--mass", true),
            ("--json", true),
        ],
        required_options: &[],
        arity: PositionalArity::One,
        handler: global_impacts_cmd,
    },
    CommandSpec {
        name: "hs3",
        synopsis: "<input> [--to-hs3 OUT] [--to-pyhf OUT] [--patch FILE] [--name NAME] [--fit] [--limits] [--mass M] [--json OUT]",
        options: &[
            ("--to-hs3", true),
            ("--to-pyhf", true),
            ("--patch", true),
            ("--name", true),
            ("--fit", false),
            ("--limits", false),
            ("--mass", true),
            ("--json", true),
        ],
        required_options: &[],
        arity: PositionalArity::One,
        handler: hs3_cmd,
    },
    CommandSpec {
        name: "simplified",
        synopsis: "<input> [--toys N] [--seed S] [--mask SPEC] [--allow-clamp] [--json OUT] [--mode sl1|sl2] [--fit] [--limits] [--significance] [--mass M]",
        options: &[
            ("--toys", true),
            ("--seed", true),
            ("--mask", true),
            ("--allow-clamp", false),
            ("--json", true),
            ("--mode", true),
            ("--fit", false),
            ("--limits", false),
            ("--significance", false),
            ("--mass", true),
        ],
        required_options: &[],
        arity: PositionalArity::One,
        handler: simplified_cmd,
    },
    CommandSpec {
        name: "bayesian",
        synopsis: "<card> [--method simple|toymc|mcmc|hmc] [--prior flat|jeffreys|log-uniform]\n                              [--interval upper|central|hpd] [--cl 0.95] [--chains N] [--samples N] [--burn-in N]\n                              [--toys N] [--seed S] [--r-min X] [--r-max X] [--mass M] [--json OUT] [--chains-json OUT]",
        options: &[
            ("--method", true),
            ("--prior", true),
            ("--interval", true),
            ("--cl", true),
            ("--chains", true),
            ("--samples", true),
            ("--burn-in", true),
            ("--toys", true),
            ("--seed", true),
            ("--r-min", true),
            ("--r-max", true),
            ("--abcd-spec", true),
            ("--unfold-pois", true),
            ("--mass", true),
            ("--json", true),
            ("--chains-json", true),
        ],
        required_options: &[],
        arity: PositionalArity::One,
        handler: bayesian_cmd,
    },
    CommandSpec {
        name: "ccc",
        synopsis: "<card> [--group NAME=PAT] [--r-min X] [--r-max X] [--fixed-r X] [--mass M] [--json OUT]",
        options: &[
            ("--group", true),
            ("--r-min", true),
            ("--r-max", true),
            ("--fixed-r", true),
            ("--abcd-spec", true),
            ("--unfold-pois", true),
            ("--mass", true),
            ("--json", true),
        ],
        required_options: &[],
        arity: PositionalArity::One,
        handler: ccc_cmd,
    },
    CommandSpec {
        name: "html-report",
        synopsis: "<card> --out report.html [--mode report|datacard|covariance] [--blind] [--mask SPEC] [--title T] [--mass M]",
        options: &[
            ("--out", true),
            ("--mode", true),
            ("--blind", false),
            ("--mask", true),
            ("--title", true),
            ("--mass", true),
        ],
        required_options: &["--out"],
        arity: PositionalArity::One,
        handler: html_report_cmd,
    },
    CommandSpec {
        name: "prune-card",
        synopsis: "<card> [--out pruned.txt] [--min-lnn 0.005] [--drop-zero-bkg] [--csv OUT] [--json OUT]",
        options: &[
            ("--out", true),
            ("--min-lnn", true),
            ("--drop-zero-bkg", false),
            ("--csv", true),
            ("--json", true),
        ],
        required_options: &[],
        arity: PositionalArity::One,
        handler: prune_card_cmd,
    },
    CommandSpec {
        name: "quirks",
        synopsis: "[--json]   list all documented CMS Combine compatibility quirks (`combine --quirks strict|safe|list`)",
        options: &[("--json", false)],
        required_options: &[],
        arity: PositionalArity::ZeroOrOne,
        handler: quirks_cmd,
    },
    CommandSpec {
        name: "migrate",
        synopsis: "[--json]   print a CMS Combine -> hep-combine migration cheat-sheet (flags, quirks, native commands)",
        options: &[("--json", false)],
        required_options: &[],
        arity: PositionalArity::ZeroOrOne,
        handler: migrate_cmd,
    },
    CommandSpec {
        name: "signal-grid",
        synopsis: "<base-card> --grid <grid.json> [--out <results.json>] [--blind] [--r-min X] [--r-max Y]\n                              [--no-limits] [--no-significance] [--cl 0.95] [--qtilde 0|1] [--rule CLs|Pmu]\n                              [--expect-signal R] [--uncapped] [--serial] [--mass M]",
        options: &[
            ("--grid", true),
            ("--out", true),
            ("--json", true),
            ("--blind", false),
            ("--r-min", true),
            ("--r-max", true),
            ("--no-limits", false),
            ("--no-significance", false),
            ("--cl", true),
            ("--qtilde", true),
            ("--rule", true),
            ("--expect-signal", true),
            ("--uncapped", false),
            ("--serial", false),
            ("--mass", true),
        ],
        required_options: &["--grid"],
        arity: PositionalArity::One,
        handler: signal_grid_cmd,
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

    fn flag(&self, name: &str) -> bool {
        self.flags.iter().any(|f| f == name)
    }

    /// The value of `name` read as a number, or `default`.
    fn number<T: std::str::FromStr>(&self, name: &str, default: T) -> Result<T, String> {
        match self.get(name) {
            None => Ok(default),
            Some(v) => v
                .parse()
                .map_err(|_| format!("{name}: not a valid value: {v}")),
        }
    }

    fn mass(&self) -> &str {
        self.get("--mass").unwrap_or("120")
    }

    fn card(&self) -> &str {
        &self.positional[0]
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
        let Some(&(_, takes_value)) = spec.options.iter().find(|(n, _)| *n == name) else {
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
    let many = matches!(spec.arity, PositionalArity::Many);
    let zero_ok = match spec.arity {
        PositionalArity::ZeroOrOne => true,
        PositionalArity::OneOrZeroIfOption(opt) => !args.all(opt).is_empty(),
        PositionalArity::One | PositionalArity::Many => false,
    };
    match (args.positional.len(), many, zero_ok) {
        (0, _, true) => {}
        (0, _, false) => return Err(format!("{command}: expected a card")),
        (1, _, _) | (_, true, _) => {}
        _ => return Err(format!("{command}: expected one card")),
    }
    for &req in spec.required_options {
        if args.get(req).is_none() {
            return Err(format!("{command}: {req} is required"));
        }
    }
    Ok(args)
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
    std::fs::write(path, buffer).map_err(|e| format!("{}: {e}", path.display()))
}

/// The signal process's name when it carries its masses (`..._<m1>_<m2>`), else the card's file name.
fn signal_key(card: &hep_combine::Datacard, model: &hep_combine::Model, path: &str) -> String {
    let mut signals: Vec<&str> = model
        .cells
        .iter()
        .map(|(_, p)| p.as_str())
        .filter(|p| card.signals.contains(*p))
        .collect();
    signals.sort();
    signals.dedup();
    let carries_masses =
        |name: &str| name.contains('_') && hep_combine::names::masses(name).is_ok();
    if signals.len() == 1 && carries_masses(signals[0]) {
        signals[0].to_string()
    } else {
        Path::new(path)
            .file_stem()
            .map(|s| s.to_string_lossy().into_owned())
            .unwrap_or_else(|| path.to_string())
    }
}

/// The plot groups and process merges for the stack plots: from a TOML file (`[[group]] name, include, exclude`
/// with bin globs; `[[merge]] name, include, exclude` with process globs; the older keys `bins`, `label` and
/// `processes` are read too), or by default one group for a card of up to 60 bins, else one per region (the first
/// four name tokens after `Bin_`).
#[cfg_attr(not(feature = "plots"), allow(dead_code))]
fn groups(path: Option<&str>, bins: &[String]) -> Result<(Vec<Group>, Vec<Group>), String> {
    if let Some(path) = path {
        let text = std::fs::read_to_string(path).map_err(|e| format!("{path}: {e}"))?;
        let table: toml::Table = text.parse().map_err(|e| format!("{path}: {e}"))?;
        let read =
            |key: &str, name_keys: &[&str], glob_keys: &[&str]| -> Result<Vec<Group>, String> {
                let Some(list) = table.get(key) else {
                    return Ok(Vec::new());
                };
                let list = list
                    .as_array()
                    .ok_or_else(|| format!("{path}: [[{key}]] must be an array of tables"))?;
                let mut out = Vec::new();
                for entry in list {
                    let text_of = |keys: &[&str]| keys.iter().find_map(|k| entry.get(*k));
                    let name = text_of(name_keys)
                        .and_then(|v| v.as_str())
                        .ok_or_else(|| format!("{path}: a [[{key}]] without {}", name_keys[0]))?;
                    let globs = |keys: &[&str]| -> Vec<String> {
                        text_of(keys)
                            .and_then(|v| v.as_array())
                            .map(|a| {
                                a.iter()
                                    .filter_map(|g| g.as_str().map(String::from))
                                    .collect()
                            })
                            .unwrap_or_default()
                    };
                    out.push(Group {
                        name: name.to_string(),
                        include: globs(glob_keys),
                        exclude: globs(&["exclude"]),
                    });
                }
                Ok(out)
            };
        return Ok((
            read("group", &["name"], &["include", "bins"])?,
            read("merge", &["name", "label"], &["include", "processes"])?,
        ));
    }
    if bins.len() <= 60 {
        return Ok((vec![Group::new("all", vec!["*".into()])], Vec::new()));
    }
    // Preserve CMS `Bin_*` 4-token region grouping when all bins follow that convention.
    if bins.iter().all(|b| b.starts_with("Bin_")) {
        let mut keys: Vec<String> = Vec::new();
        for b in bins {
            let stripped = b.strip_prefix("Bin_").unwrap_or(b);
            let k = stripped.split('_').take(4).collect::<Vec<_>>().join("_");
            if !keys.contains(&k) {
                keys.push(k);
            }
        }
        return Ok((
            keys.iter()
                .map(|k| Group::new(k, vec![format!("Bin_{k}_*"), format!("Bin_{k}")]))
                .collect(),
            Vec::new(),
        ));
    }

    // For arbitrary >60-bin cards (`REV-UX-10.1`), group by channel prefix when present
    // (`<ch>__b<k>` multi-bin shapes or shared `<prefix>_*` channel groups), sub-chunking any
    // group above 60 bins; otherwise chunk directly into readable groups of <= 60 bins.
    const MAX_PER_GROUP: usize = 60;
    let push_chunked = |out: &mut Vec<Group>, base_name: &str, members: &[String]| {
        if members.len() <= MAX_PER_GROUP {
            out.push(Group::new(base_name, members.to_vec()));
        } else {
            for (idx, chunk) in members.chunks(MAX_PER_GROUP).enumerate() {
                out.push(Group::new(
                    &format!("{base_name}_part_{}", idx + 1),
                    chunk.to_vec(),
                ));
            }
        }
    };

    let prefix_groups =
        |extract: &dyn Fn(&str) -> Option<&str>| -> Option<Vec<(String, Vec<String>)>> {
            let mut order: Vec<String> = Vec::new();
            let mut map: std::collections::HashMap<String, Vec<String>> =
                std::collections::HashMap::new();
            for b in bins {
                let p = extract(b)?;
                if p.is_empty() {
                    return None;
                }
                if !map.contains_key(p) {
                    order.push(p.to_string());
                }
                map.entry(p.to_string()).or_default().push(b.clone());
            }
            // Only accept a prefix grouping if it genuinely groups multiple bins (fewer groups than bins).
            if order.len() < bins.len() && order.len() <= 60 {
                Some(
                    order
                        .into_iter()
                        .map(|k| {
                            let members = map.remove(&k).unwrap_or_default();
                            (k, members)
                        })
                        .collect(),
                )
            } else {
                None
            }
        };

    if let Some(grouped) = prefix_groups(&|b| b.split_once("__b").map(|(ch, _)| ch))
        .or_else(|| prefix_groups(&|b| b.split_once('_').map(|(p, _)| p)))
    {
        let mut out = Vec::new();
        for (name, members) in grouped {
            push_chunked(&mut out, &name, &members);
        }
        return Ok((out, Vec::new()));
    }

    let mut out = Vec::new();
    for (idx, chunk) in bins.chunks(MAX_PER_GROUP).enumerate() {
        out.push(Group::new(&format!("part_{}", idx + 1), chunk.to_vec()));
    }
    Ok((out, Vec::new()))
}

#[cfg(feature = "plots")]
use hep_combine::plots::Group;

/// A plot group without the plots feature (only its shape is needed to read the configuration).
#[cfg(not(feature = "plots"))]
#[allow(dead_code)]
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
        self.include
            .iter()
            .any(|p| hep_combine::datacard::matches(p, name))
            && !self
                .exclude
                .iter()
                .any(|p| hep_combine::datacard::matches(p, name))
    }
}

fn summary_cmd(args: &Args) -> Result<u8, String> {
    println!(
        "{}",
        hep_combine::read(args.card())
            .map_err(|e| e.to_string())?
            .summary()
    );
    Ok(0)
}

fn lint_cmd(args: &Args) -> Result<u8, String> {
    let (card, model) = hep_combine::load(args.card(), args.mass(), &hep_combine::print)?;
    let findings = hep_combine::lint::lint(&model, args.number("--max-kappa", 3.0)?, 5);
    println!("{}", card.summary());
    if findings.is_empty() {
        println!("no findings");
    } else {
        let lines: Vec<String> = findings.iter().map(|f| format!("- {f}")).collect();
        println!("{}", lines.join("\n"));
    }
    Ok(if findings.is_empty() { 0 } else { 1 })
}

fn run(args: &Args) -> Result<u8, String> {
    let Some(spec) = find_command_spec(&args.command) else {
        return Err(format!("unknown command {}", args.command));
    };
    (spec.handler)(args)
}

/// `hep-combine quirks [--json]`: print the centralized CMS Combine quirk registry.
fn quirks_cmd(args: &Args) -> Result<u8, String> {
    if args.flag("--json") {
        let items: Vec<Value> = hep_combine::quirks::REGISTRY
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
        let text = serde_json::to_string_pretty(&items).map_err(|e| e.to_string())?;
        println!("{text}");
    } else {
        print!("{}", hep_combine::quirks::format_registry_table());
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
        let payload = json!({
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
        });
        let text = serde_json::to_string_pretty(&payload).map_err(|e| e.to_string())?;
        println!("{text}");
        return Ok(0);
    }

    println!(
        "CMS Combine -> hep-combine Migration Cheat-Sheet (v{})\n",
        env!("CARGO_PKG_VERSION")
    );
    println!("1. Drop-In Mode (zero script changes):");
    println!("   ln -s \"$(which hep-combine)\" combine");
    println!("   ./combine -M AsymptoticLimits card.txt -m 125");
    println!("   (or run `hep-combine combine -M <Method> ...` directly)\n");

    println!("2. Quirk Policy (`--quirks strict|safe|list`):");
    println!("   - `hep-combine combine` defaults to `--quirks strict` (exact Combine parity + `[quirk Qxxx]` stderr notices).");
    println!("   - Pass `--quirks safe` for statistically exact behavior (e.g., exact Pmu -2sigma=0, exact profile dof).");
    println!(
        "   - Native `hep-combine <subcommand>` commands always use statistically exact behavior."
    );
    println!("   - Inspect all 7 documented quirks: `hep-combine quirks` (or `hep-combine --quirks list`).\n");

    println!("3. Native Subcommand Equivalents:");
    for (comb, native, notes) in COMMAND_MAP {
        println!("   Combine:     {comb}");
        println!("   hep-combine: {native}");
        println!("                -> {notes}");
    }
    println!();

    println!("4. Flag Mapping (Combine -> Native hep-combine):");
    for (cflag, nflag) in FLAG_MAP {
        println!("   {:<42} -> {}", cflag, nflag);
    }
    println!();

    println!("5. Performance & Reproducibility Tips:");
    println!("   - Skip text2workspace.py: pass datacards, --model/--po, or binary .root workspaces directly.");
    println!(
        "   - Check cards early with `hep-combine lint <card>` and `hep-combine validate <card>`."
    );
    println!("   - Use `hep-combine krylov-fit` and `hep-combine global-impacts --krylov` on 1,000+ nuisance cards.");
    println!("   - Stamp SHA-256 run provenance into JSON outputs with `--provenance` on `fit`, `limits`, `significance`.");
    println!("   - Full side-by-side guide: docs/MIGRATION_FROM_COMBINE.md");
    Ok(0)
}

/// Build a deterministic [`hep_combine::provenance::RunProvenance`] stamp for a native CLI command,
/// including SHA-256 hashes of every opened shape ROOT file (`CLI-15`).
fn build_cli_provenance(
    command: &str,
    input_path: &str,
    mass: &str,
    seed: Option<u64>,
    shape_files: &[PathBuf],
) -> Result<hep_combine::provenance::RunProvenance, String> {
    let mut prov = hep_combine::provenance::RunProvenance::for_file(command, input_path)
        .map_err(|e| e.to_string())?
        .with_quirk_mode("native")
        .with_extra("mass", mass);
    if let Some(s) = seed {
        prov = prov.with_seed(s);
    }
    if !shape_files.is_empty() {
        prov = prov
            .with_shape_files(shape_files)
            .map_err(|e| e.to_string())?;
        let mut entries: Vec<String> = prov
            .shape_files
            .iter()
            .map(|d| format!("{}={}", d.path, d.sha256))
            .collect();
        entries.sort();
        entries.dedup();
        prov = prov.with_extra("shape_files", entries.join(";"));
    }
    Ok(prov)
}

/// Load a text datacard and return `(card, model, opened_shape_files)` via `shapes::expand_with_files` (`CLI-15`).
fn load_datacard_with_shape_files(
    path: &str,
    mass: &str,
    log: &dyn Fn(&str),
) -> Result<(hep_combine::Datacard, hep_combine::Model, Vec<PathBuf>), String> {
    let card = hep_combine::read(path).map_err(|e| e.to_string())?;
    let (expanded_opt, shape_files) = hep_combine::shapes::expand_with_files(&card, mass, log)?;
    if let Some((expanded, mc, extra)) = expanded_opt {
        let model = hep_combine::Model::build(&expanded, Some(&mc), Some(extra))?;
        return Ok((expanded, model, shape_files));
    }
    let model = hep_combine::Model::new(&card, None)?;
    Ok((card, model, shape_files))
}

/// Collect any ROOT files referenced on `shapes` lines of a workspace-bound text datacard for provenance hashing (`CLI-15`).
fn workspace_datacard_shape_files(path: &Path) -> Vec<PathBuf> {
    let is_direct_ws_ext = path.extension().and_then(|e| e.to_str()).is_some_and(|e| {
        matches!(
            e.to_ascii_lowercase().as_str(),
            "root" | "toml" | "json" | "hs3"
        )
    });
    if is_direct_ws_ext {
        return Vec::new();
    }
    let Some(path_str) = path.to_str() else {
        return Vec::new();
    };
    let Ok(card) = hep_combine::read(path_str) else {
        return Vec::new();
    };
    let base = path.parent().unwrap_or_else(|| Path::new(""));
    let mut files: Vec<PathBuf> = Vec::new();
    for s in &card.shapes {
        if s.file == "FAKE" || s.file.is_empty() {
            continue;
        }
        let p = Path::new(&s.file);
        let resolved = if p.is_absolute() {
            p.to_path_buf()
        } else {
            base.join(p)
        };
        if resolved.is_file() {
            let canon = std::fs::canonicalize(&resolved).unwrap_or(resolved);
            files.push(canon);
        }
    }
    files.sort();
    files.dedup();
    files
}

/// Parse and apply an ABCD or CR->SR transfer-factor TOML/JSON spec onto `model`,
/// surfacing BOTH parse errors when neither schema matches (`VAL-05`).
fn apply_abcd_or_transfer_spec(
    model: &mut hep_combine::Model,
    spec_path: &Path,
) -> Result<(&'static str, hep_combine::transfer::TransferSummary), String> {
    match hep_combine::transfer::AbcdSpec::load(spec_path) {
        Ok(spec) => Ok(("abcd", hep_combine::transfer::apply_abcd(model, &spec)?)),
        Err(abcd_err) => match hep_combine::transfer::TransferRegionSpec::load(spec_path) {
            Ok(tf_spec) => Ok((
                "transfer",
                hep_combine::transfer::apply_transfer_factors(model, &tf_spec)?,
            )),
            Err(tf_err) => Err(format!(
                "failed to parse '{}' as either ABCD spec or transfer-factor spec:\n  - AbcdSpec error: {abcd_err}\n  - TransferRegionSpec error: {tf_err}",
                spec_path.display()
            )),
        },
    }
}

/// Apply native `--model`, `--po`, `--model-file`, `--unfold-pois`, `--abcd-spec`, and `--mask`
/// options onto `model`, logging summaries through `log`.
fn apply_native_physics_and_masks_with_log(
    model: &mut hep_combine::Model,
    args: &Args,
    log: &dyn Fn(&str),
) -> Result<(), String> {
    let model_name = args.get("--model");
    let model_file = args.get("--model-file");
    let pos: Vec<String> = args.all("--po").into_iter().map(String::from).collect();
    if model_name.is_some() && model_file.is_some() {
        return Err("cannot specify both --model and --model-file".into());
    }
    if let Some(file) = model_file {
        let decl =
            hep_combine::physics_model::declarative::DeclarativeModel::load(Path::new(file))?;
        let summary = decl.apply(model)?;
        log(&format!(
            "physics model '{}': POIs = [{}]",
            summary.model_name,
            summary.pois.join(", ")
        ));
    } else if let Some(name) = model_name {
        let mut spec = hep_combine::physics_model::PhysicsModelSpec::new(name, pos);
        if args.get("--mass").is_some() {
            let m: f64 = args.number("--mass", 125.0f64)?;
            if !m.is_finite() {
                return Err(format!("--mass: must be finite, got {m}"));
            }
            spec = spec.with_mass(m);
        }
        let summary = hep_combine::physics_model::apply_physics_model(model, &spec)?;
        log(&format!(
            "physics model '{}': POIs = [{}]",
            summary.model_name,
            summary.pois.join(", ")
        ));
    } else if !pos.is_empty() {
        let mut spec = hep_combine::physics_model::PhysicsModelSpec::new("default", pos);
        if args.get("--mass").is_some() {
            let m: f64 = args.number("--mass", 125.0f64)?;
            if !m.is_finite() {
                return Err(format!("--mass: must be finite, got {m}"));
            }
            spec = spec.with_mass(m);
        }
        let summary = hep_combine::physics_model::apply_physics_model(model, &spec)?;
        log(&format!(
            "physics model '{}': POIs = [{}]",
            summary.model_name,
            summary.pois.join(", ")
        ));
    }
    if !args.all("--unfold-pois").is_empty() {
        let truth_pois = split_csv_options(&args.all("--unfold-pois"))?;
        if truth_pois.is_empty() {
            return Err("--unfold-pois must list at least one POI".into());
        }
        let cfg = hep_combine::unfolding::UnfoldConfig::new(
            truth_pois,
            hep_combine::unfolding::RegOrder::Second,
            None,
        );
        let unfolded = hep_combine::unfolding::build_unfolding_model(model, &cfg)?;
        *model = unfolded;
        let poi_names: Vec<&str> = model
            .pois
            .iter()
            .map(|&i| model.names[i].as_str())
            .collect();
        log(&format!(
            "unfolding POIs applied: [{}]",
            poi_names.join(", ")
        ));
    }
    if let Some(spec_path) = args.get("--abcd-spec") {
        let (mode_kind, summary) = apply_abcd_or_transfer_spec(model, Path::new(spec_path))?;
        log(&format!(
            "{mode_kind} wiring applied: {} bins, {} floating CR bin params, {} linked target/SR cells",
            summary.n_bins,
            summary.bin_params.len(),
            summary.linked_cells
        ));
    }
    for mask_spec in args.all("--mask") {
        let pairs = hep_combine::transfer::parse_channel_masks(mask_spec)?;
        hep_combine::transfer::apply_channel_masks(model, &pairs)?;
    }
    Ok(())
}

/// Apply native `--model`, `--po`, `--model-file`, `--unfold-pois`, `--abcd-spec`, and `--mask` options onto `model`.
fn apply_native_physics_and_masks(
    model: &mut hep_combine::Model,
    args: &Args,
) -> Result<(), String> {
    apply_native_physics_and_masks_with_log(model, args, &hep_combine::print)
}

/// Fail closed when binned-only physics-model/ABCD/unfolding options are passed for workspace/parametric inputs (`CLI-03`).
fn reject_unsupported_workspace_options(args: &Args) -> Result<(), String> {
    let cmd = &args.command;
    if args.get("--model").is_some() {
        return Err(format!(
            "{cmd}: --model is not supported on workspace/parametric inputs; stopping rather than ignoring it"
        ));
    }
    if args.get("--model-file").is_some() {
        return Err(format!(
            "{cmd}: --model-file is not supported on workspace/parametric inputs; stopping rather than ignoring it"
        ));
    }
    if !args.all("--po").is_empty() {
        return Err(format!(
            "{cmd}: --po is not supported on workspace/parametric inputs; stopping rather than ignoring it"
        ));
    }
    if args.get("--abcd-spec").is_some() {
        return Err(format!(
            "{cmd}: --abcd-spec is not supported on workspace/parametric inputs; stopping rather than ignoring it"
        ));
    }
    if !args.all("--unfold-pois").is_empty() {
        return Err(format!(
            "{cmd}: --unfold-pois is not supported on workspace/parametric inputs; stopping rather than ignoring it"
        ));
    }
    Ok(())
}

/// Apply `--mask` specifications directly to a workspace [`hep_combine::discrete::DiscreteModel`],
/// rejecting unknown channel names so blinding is never silently bypassed (`CLI-03`).
fn apply_parametric_channel_masks(
    dm: &mut hep_combine::discrete::DiscreteModel,
    mask_specs: &[&str],
) -> Result<(), String> {
    let matches_ch = |ch_name: &str, pat: &str| -> bool {
        let is_glob = pat.contains('*') || pat.contains('?') || pat.contains('[');
        if is_glob {
            hep_combine::datacard::matches(pat, ch_name)
        } else {
            ch_name == pat
        }
    };
    for raw_spec in mask_specs {
        let pairs = hep_combine::transfer::parse_channel_masks(raw_spec)?;
        for (raw_name, masked) in pairs {
            let name = raw_name.trim();
            if name.is_empty() {
                return Err("channel mask name must not be empty".into());
            }
            let mut matched = false;
            for ch in &mut dm.base.channels {
                if matches_ch(ch.name(), name) {
                    ch.set_masked(masked);
                    matched = true;
                }
            }
            if !matched {
                if let Some(stripped) = name.strip_prefix("mask_") {
                    for ch in &mut dm.base.channels {
                        if matches_ch(ch.name(), stripped) {
                            ch.set_masked(masked);
                            matched = true;
                        }
                    }
                }
            }
            if !matched {
                let avail: Vec<&str> = dm.base.channels.iter().map(|c| c.name()).collect();
                return Err(format!(
                    "channel mask '{raw_name}' matched no channel in workspace (available channels: {})",
                    avail.join(", ")
                ));
            }
        }
    }
    Ok(())
}

/// Collect deduplicated compile + model warnings from a `CompiledWorkspace`, surfacing any
/// `compiled.model.warnings` not already logged by `load_and_compile` (`WS-10`).
fn collect_and_surface_compile_warnings(
    compiled: &hep_combine::workspace::CompiledWorkspace,
) -> Vec<String> {
    let mut all = compiled.warnings.clone();
    for w in &compiled.model.warnings {
        if !all.contains(w) {
            eprintln!("warning: {w}");
            all.push(w.clone());
        }
    }
    all
}

/// Merge additional workspace compile warnings into a JSON object's `"warnings"` array (`WS-10`).
fn merge_json_warnings(raw_json: String, extra_warnings: &[String]) -> Result<String, String> {
    if extra_warnings.is_empty() {
        return Ok(raw_json);
    }
    let mut val: Value = serde_json::from_str(&raw_json).map_err(|e| e.to_string())?;
    if let Some(obj) = val.as_object_mut() {
        let mut combined: Vec<String> = extra_warnings.to_vec();
        if let Some(existing) = obj.get("warnings").and_then(Value::as_array) {
            for item in existing {
                if let Some(s) = item.as_str() {
                    if !combined.iter().any(|w| w == s) {
                        combined.push(s.to_string());
                    }
                }
            }
        }
        obj.insert("warnings".into(), json!(combined));
    }
    serde_json::to_string_pretty(&val).map_err(|e| e.to_string())
}

/// Apply optional `--r-min` and `--r-max` bounds onto `model`'s primary POI.
fn apply_native_poi_bounds(model: &mut hep_combine::Model, args: &Args) -> Result<(), String> {
    let r_min = match args.get("--r-min") {
        Some(_) => Some(args.number("--r-min", 0.0f64)?),
        None => None,
    };
    let r_max = match args.get("--r-max") {
        Some(_) => Some(args.number("--r-max", f64::INFINITY)?),
        None => None,
    };
    if r_min.is_some() || r_max.is_some() {
        let poi_idx = model.primary_poi();
        let lo = r_min.unwrap_or(model.bounds[poi_idx].0);
        let hi = r_max.unwrap_or(model.bounds[poi_idx].1);
        if lo.is_nan() || hi.is_nan() || lo > hi {
            return Err(format!("invalid POI bounds [{lo}, {hi}]"));
        }
        model.bounds[poi_idx] = (lo, hi);
        model.initial[poi_idx] = model.initial[poi_idx].clamp(lo, hi);
    }
    Ok(())
}

/// Parse a boolean flag value (`0|1|true|false|on|off|yes|no`).
fn parse_bool_opt(name: &str, raw: &str) -> Result<bool, String> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "1" | "true" | "yes" | "on" => Ok(true),
        "0" | "false" | "no" | "off" => Ok(false),
        _ => Err(format!("{name}: expected 0/1/true/false, got '{raw}'")),
    }
}

/// Parse a toy generation mode (`frequentist|prior|no-syst` and aliases).
fn parse_native_toy_mode(raw: &str) -> Result<hep_combine::toys::ToyMode, String> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "no-syst" | "nosyst" | "no-systematics" => Ok(hep_combine::toys::ToyMode::NoSystematics),
        other => hep_combine::toys::ToyMode::parse(other),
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

/// Apply native `--freeze` and `--freeze-groups` selectors onto `model` using the Combine v11 selector engine.
fn apply_native_freezes(model: &mut hep_combine::Model, args: &Args) -> Result<(), String> {
    let freeze_parameters: Vec<String> =
        args.all("--freeze").into_iter().map(String::from).collect();
    let freeze_nuisance_groups: Vec<String> = args
        .all("--freeze-groups")
        .into_iter()
        .map(String::from)
        .collect();
    if freeze_parameters.is_empty() && freeze_nuisance_groups.is_empty() {
        return Ok(());
    }
    let cfg = hep_combine::selector::ParamConfig {
        freeze_parameters,
        freeze_nuisance_groups,
        ..Default::default()
    };
    hep_combine::selector::apply_combine_v11_config(model, &cfg)?;
    Ok(())
}

/// Split comma-separated / repeatable option values preserving brace groups (`rgx{a{1,2}}`).
fn split_csv_options(values: &[&str]) -> Result<Vec<String>, String> {
    let mut out = Vec::new();
    for raw in values {
        for part in hep_combine::selector::split_top_level(raw, ',')? {
            let trimmed = part.trim();
            if !trimmed.is_empty() {
                out.push(trimmed.to_string());
            }
        }
    }
    Ok(out)
}

/// `hep-combine validate`: the summary at `--print-level`, the reports asked for, and 1 if there is an error.
fn validate(args: &Args) -> Result<u8, String> {
    let defaults = hep_combine::validate::Options::default();
    let options = hep_combine::validate::Options {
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
    let report = hep_combine::validate::validate(args.card(), &options);
    let text = report.summary(level);
    if !text.is_empty() {
        println!("{text}");
    }
    if let Some(path) = args.get("--json") {
        write_json(Path::new(path), &report.to_json())?;
    }
    if let Some(path) = args.get("--official-json") {
        std::fs::write(path, report.to_official_json()).map_err(|e| format!("{path}: {e}"))?;
    }
    Ok(if report.has_errors() { 1 } else { 0 })
}

/// Parsed `limits` or `significance` mode shared identically across binned and workspace inputs (`ARCH-03`).
enum LimitsSigMode {
    Limits {
        opts: hep_combine::stats::LimitsOptions,
        single_point: Option<f64>,
    },
    Significance {
        opts: hep_combine::stats::SignificanceOptions,
        print_pvalue: bool,
    },
}

/// Prepared model backend for `limits` / `significance` after unified option validation, masking,
/// and POI bound application (`ARCH-03`, `CLI-03`).
enum PreparedLimitsSigTarget {
    Workspace {
        dm: Box<hep_combine::discrete::DiscreteModel>,
        compile_warnings: Vec<String>,
        shape_files: Vec<PathBuf>,
    },
    Binned {
        model: Box<hep_combine::Model>,
        shape_files: Vec<PathBuf>,
    },
}

fn parse_limits_or_significance_mode(args: &Args) -> Result<LimitsSigMode, String> {
    if args.command == "limits" {
        let blind = args.flag("--blind");
        let cl = args.number("--cl", 0.95)?;
        let qtilde = match args.get("--qtilde") {
            Some(raw) => parse_bool_opt("--qtilde", raw)?,
            None => true,
        };
        let rule = match args.get("--rule") {
            None => hep_combine::stats::LimitRule::Cls,
            Some(raw) => match hep_combine::toys::HybridRule::parse(raw)? {
                hep_combine::toys::HybridRule::Cls => hep_combine::stats::LimitRule::Cls,
                hep_combine::toys::HybridRule::Pmu => hep_combine::stats::LimitRule::Pmu,
            },
        };
        let signal_for_expected = args.number("--signal-for-expected", 0.0)?;
        let single_point = match args.get("--single-point") {
            Some(_) => Some(args.number("--single-point", 1.0)?),
            None => None,
        };
        Ok(LimitsSigMode::Limits {
            opts: hep_combine::stats::LimitsOptions::default()
                .with_cl(cl)
                .with_blind(blind)
                .with_qtilde(qtilde)
                .with_rule(rule)
                .with_signal_for_expected(signal_for_expected),
            single_point,
        })
    } else {
        Ok(LimitsSigMode::Significance {
            opts: hep_combine::stats::SignificanceOptions::default()
                .with_expected(args.flag("--expected"))
                .with_expect_signal(args.number("--expect-signal", 1.0)?)
                .with_uncapped(args.flag("--uncapped"))
                .with_signal_for_significance(args.number("--null-signal", 0.0)?)
                .with_use_minos(true),
            print_pvalue: args.flag("--pvalue"),
        })
    }
}

fn prepare_limits_or_significance_input(
    path: &str,
    args: &Args,
    mode: &LimitsSigMode,
) -> Result<(String, PreparedLimitsSigTarget), String> {
    let p = Path::new(path);
    if hep_combine::combine_cli::is_workspace_or_parametric_path(p) {
        reject_unsupported_workspace_options(args)?;
        if matches!(
            mode,
            LimitsSigMode::Limits {
                single_point: Some(_),
                ..
            }
        ) {
            return Err(
                "limits --single-point on workspace/parametric inputs is not supported yet".into(),
            );
        }
        let mass_opt = match args.get("--mass") {
            Some(_) => Some(args.number("--mass", 125.0f64)?),
            None => None,
        };
        let compile_opts = hep_combine::workspace::CompileOptions {
            data_name: args.get("--data").map(String::from),
            mass: mass_opt,
            ..hep_combine::workspace::CompileOptions::default()
        };
        let mut compiled = hep_combine::workspace::load_and_compile(
            p,
            args.get("--ws"),
            &compile_opts,
            &hep_combine::print,
        )?;
        let compile_warnings = collect_and_surface_compile_warnings(&compiled);
        hep_combine::combine_cli::ensure_primary_poi(&mut compiled.model);
        let mut dm = hep_combine::discrete::DiscreteModel::from_compiled(&compiled)?;
        apply_parametric_channel_masks(&mut dm, &args.all("--mask"))?;
        if args.get("--r-min").is_some() {
            let lo = args.number("--r-min", 0.0f64)?;
            let poi_idx = dm.base.primary_poi()?;
            let hi = dm.base.bounds[poi_idx].1;
            if lo.is_nan() || lo > hi {
                return Err(format!("invalid POI bounds [{lo}, {hi}]"));
            }
            dm.base.bounds[poi_idx].0 = lo;
            dm.base.initial[poi_idx] = dm.base.initial[poi_idx].clamp(lo, hi);
        }
        let key = p
            .file_stem()
            .map(|s| s.to_string_lossy().into_owned())
            .unwrap_or_else(|| path.to_string());
        let shape_files = workspace_datacard_shape_files(p);
        return Ok((
            key,
            PreparedLimitsSigTarget::Workspace {
                dm: Box::new(dm),
                compile_warnings,
                shape_files,
            },
        ));
    }

    let (key, mut model, shape_files) = match detect_or_error_binned_json(p)? {
        Some(hep_combine::combine_cli::BinnedJsonKind::Pyhf) => {
            let text = std::fs::read_to_string(p).map_err(|e| format!("{path}: {e}"))?;
            let (m, warns) = hep_combine::hs3::import_pyhf_json_with_warnings(&text)?;
            for w in &warns {
                eprintln!("warning: {w}");
            }
            let k = p
                .file_stem()
                .map(|s| s.to_string_lossy().into_owned())
                .unwrap_or_else(|| path.to_string());
            (k, m, Vec::new())
        }
        Some(hep_combine::combine_cli::BinnedJsonKind::BinnedHs3) => {
            let text = std::fs::read_to_string(p).map_err(|e| format!("{path}: {e}"))?;
            let m = hep_combine::hs3::import_model_from_hs3_json(&text)?;
            let k = p
                .file_stem()
                .map(|s| s.to_string_lossy().into_owned())
                .unwrap_or_else(|| path.to_string());
            (k, m, Vec::new())
        }
        None => {
            let (card, m, shape_files) =
                load_datacard_with_shape_files(path, args.mass(), &hep_combine::print)?;
            let k = signal_key(&card, &m, path);
            (k, m, shape_files)
        }
    };
    apply_native_physics_and_masks(&mut model, args)?;
    apply_native_poi_bounds(&mut model, args)?;
    Ok((
        key,
        PreparedLimitsSigTarget::Binned {
            model: Box::new(model),
            shape_files,
        },
    ))
}

fn attach_cli_provenance(
    value: &mut Value,
    args: &Args,
    path: &str,
    shape_files: &[PathBuf],
) -> Result<(), String> {
    if !args.flag("--provenance") {
        return Ok(());
    }
    let prov = build_cli_provenance(&args.command, path, args.mass(), None, shape_files)?;
    if let Some(sha) = &prov.input_sha256 {
        println!(
            "  provenance: {} {} sha256={sha}",
            prov.crate_name, prov.crate_version
        );
    }
    if let Some(sf) = prov.extra.get("shape_files") {
        println!("  provenance shape_files: {sf}");
    }
    if let Some(obj) = value.as_object_mut() {
        obj.insert(
            "provenance".into(),
            serde_json::to_value(&prov).map_err(|e| e.to_string())?,
        );
    }
    Ok(())
}

fn limits_or_significance(args: &Args) -> Result<u8, String> {
    let mode = parse_limits_or_significance_mode(args)?;
    let mut results = Map::new();
    for path in &args.positional {
        let (key, target) = prepare_limits_or_significance_input(path, args, &mode)?;
        println!("{key} ({path})");
        let (mut value, shape_files) = match target {
            PreparedLimitsSigTarget::Workspace {
                dm,
                compile_warnings,
                shape_files,
            } => {
                let floating_discrete = hep_combine::combine_cli::has_floating_discrete(&dm);
                let mut val = match &mode {
                    LimitsSigMode::Limits { opts, .. } => {
                        let lim = if floating_discrete {
                            hep_combine::discrete::envelope_limits(
                                &dm,
                                opts,
                                hep_combine::discrete::EnvelopeStrategy::Auto,
                                &hep_combine::print,
                            )?
                        } else {
                            let mat = hep_combine::combine_cli::materialize_locked(&dm)?;
                            hep_combine::parametric::asymptotic_limits_parametric(
                                &mat,
                                opts,
                                &hep_combine::print,
                            )?
                        };
                        lim.to_json()
                    }
                    LimitsSigMode::Significance { opts, print_pvalue } => {
                        let sig = if floating_discrete {
                            hep_combine::discrete::envelope_significance(
                                &dm,
                                opts,
                                hep_combine::discrete::EnvelopeStrategy::Auto,
                                &hep_combine::print,
                            )?
                        } else {
                            let mat = hep_combine::combine_cli::materialize_locked(&dm)?;
                            hep_combine::parametric::significance_parametric(
                                &mat,
                                opts,
                                &hep_combine::print,
                            )?
                        };
                        if *print_pvalue {
                            println!(
                                "  p-value = {} (Z = {})",
                                hep_combine::pyfmt::g(sig.pvalue, 6),
                                hep_combine::pyfmt::g(sig.significance, 6)
                            );
                        }
                        sig.to_json()
                    }
                };
                if let Some(obj) = val.as_object_mut() {
                    obj.insert("warnings".into(), json!(compile_warnings));
                }
                (val, shape_files)
            }
            PreparedLimitsSigTarget::Binned { model, shape_files } => {
                let val = match &mode {
                    LimitsSigMode::Limits {
                        opts,
                        single_point: Some(r_pt),
                    } => {
                        hep_combine::stats::single_point(&model, *r_pt, opts, &hep_combine::print)?
                            .to_json()
                    }
                    LimitsSigMode::Limits {
                        opts,
                        single_point: None,
                    } => hep_combine::stats::limits_with(&model, opts, &hep_combine::print)?
                        .to_json(),
                    LimitsSigMode::Significance { opts, print_pvalue } => {
                        let sig = hep_combine::stats::significance_with(
                            &model,
                            opts,
                            &hep_combine::print,
                        )?;
                        if *print_pvalue {
                            println!(
                                "  p-value = {} (Z = {})",
                                hep_combine::pyfmt::g(sig.pvalue, 6),
                                hep_combine::pyfmt::g(sig.significance, 6)
                            );
                        }
                        sig.to_json()
                    }
                };
                (val, shape_files)
            }
        };
        attach_cli_provenance(&mut value, args, path, &shape_files)?;
        results.insert(key, value);
    }
    if let Some(path) = args.get("--json") {
        write_json(Path::new(path), &Value::Object(results))?;
        println!("wrote {path}");
    }
    Ok(0)
}

/// The plots' file extension, from `--format`.
fn format(args: &Args) -> Result<String, String> {
    let f = args.get("--format").unwrap_or("pdf");
    if !matches!(f, "pdf" | "png" | "svg") {
        return Err(format!("--format: pdf, png or svg, not {f}"));
    }
    Ok(f.to_string())
}

/// Format the z-scores table with masked bins (`diag.masked_bins`) clearly tagged `[MASKED]` and
/// excluded from observed counts, z-scores, and the saturated chi-square total (`REV-UX-04`).
fn format_zscores_table(
    diag: &hep_combine::diagnostics::Diagnostics,
    z: &hep_combine::zscore::ZScores,
    top: Option<usize>,
) -> String {
    if !diag.masked_bins.iter().any(|&m| m) {
        return hep_combine::zscore::table(z, top);
    }
    let masked_set: std::collections::HashSet<&str> = diag
        .bins
        .iter()
        .enumerate()
        .filter(|(i, _)| diag.masked_bins.get(*i).copied().unwrap_or(false))
        .map(|(_, name)| name.as_str())
        .collect();
    let unmasked_rows: Vec<&hep_combine::zscore::ZRow> = z
        .rows
        .iter()
        .filter(|r| !masked_set.contains(r.bin.as_str()))
        .collect();
    let masked_entries: Vec<(&str, f64, f64)> = diag
        .bins
        .iter()
        .enumerate()
        .filter(|(i, _)| diag.masked_bins.get(*i).copied().unwrap_or(false))
        .map(|(i, name)| {
            let [b, b_err] = diag.fit_b.yields.bins[i].total_background;
            (name.as_str(), b, b_err)
        })
        .collect();
    let unmasked_chi2: f64 = unmasked_rows.iter().map(|r| r.sat_chi2).sum();
    let unmasked_count = unmasked_rows.len();
    let masked_count = masked_entries.len();

    let total_rows = unmasked_count + masked_count;
    let shown = top.unwrap_or(total_rows).min(total_rows);
    let mut lines = vec![format!(
        "{:>4} {:55} {:>7} {:>10} {:>9} {:>7} {:>9}",
        "rank", "bin", "n", "b", "b err", "z", "sat chi2"
    )];
    let mut rank = 0usize;
    for r in &unmasked_rows {
        if rank >= shown {
            break;
        }
        rank += 1;
        lines.push(format!(
            "{:4} {:55} {:7.0} {:10.3} {:9.3} {:+7.2} {:9.3}",
            rank, r.bin, r.n, r.b, r.b_err, r.z, r.sat_chi2
        ));
    }
    for (bin_name, b, b_err) in &masked_entries {
        if rank >= shown {
            break;
        }
        rank += 1;
        let label = format!("{bin_name} [MASKED]");
        lines.push(format!(
            "{:4} {:55} {:>7} {:10.3} {:9.3} {:>7} {:>9}",
            rank, label, "-", b, b_err, "-", "-"
        ));
    }
    lines.push(format!(
        "saturated chi-square total {:.2} over {} unmasked bins ({} masked bin(s) excluded)",
        unmasked_chi2, unmasked_count, masked_count
    ));
    lines.join("\n")
}

fn diagnostics(args: &Args) -> Result<u8, String> {
    let ext = format(args)?;
    let (_, mut model) = hep_combine::load(args.card(), args.mass(), &hep_combine::print)?;
    apply_native_physics_and_masks(&mut model, args)?;
    apply_native_poi_bounds(&mut model, args)?;
    apply_native_freezes(&mut model, args)?;
    let out = PathBuf::from(args.get("--out").expect("checked"));
    std::fs::create_dir_all(&out).map_err(|e| format!("{}: {e}", out.display()))?;
    let opts = hep_combine::diagnostics::FitDiagnosticsOptions {
        toys: args.number("--toys", 0)?,
        seed: args.number("--seed", 1u64)?,
        skip_sb: args.flag("--skip-sb"),
        robust_hesse: args.flag("--robust-hesse"),
        cov_scale: 1.0,
        do95: args.flag("--do95"),
        save_normalizations: args.flag("--save-norms"),
        save_predictions_per_toy: false,
        init_from_bonly: args.flag("--init-from-bonly"),
    };
    let profile_opts = hep_combine::diagnostics::ProfileDiagnosticsOptions {
        base: opts,
        profile_nuisances: args.flag("--profile-nuisances"),
        linearity_check: !args.flag("--no-linearity-check"),
        ..hep_combine::diagnostics::ProfileDiagnosticsOptions::default()
    };
    let diag = hep_combine::diagnostics::fit_diagnostics_profiled(
        &model,
        &profile_opts,
        &hep_combine::print,
    )?;
    if diag.uncertainty_toys > 0 {
        println!(
            "yield uncertainties: {} parameter draws (seed {}), the spread about each fitted yield as Combine's --saveWithUncertainties",
            diag.uncertainty_toys, diag.uncertainty_seed
        );
    } else {
        println!("yield uncertainties: linear propagation (J C J^T); --toys N for Combine's draw-based ones");
        for (which, entry) in [("fit_b", Some(&diag.fit_b)), ("fit_s", diag.fit_s.as_ref())] {
            if let Some(entry) = entry {
                for w in entry
                    .result
                    .warnings
                    .iter()
                    .filter(|w| w.starts_with("yield uncertainties are linear"))
                {
                    eprintln!("hep-combine: warning: {which}: {w}");
                }
            }
        }
    }
    if let (Some(fs), Some(lo68), Some(hi68)) = (&diag.fit_s, diag.r_err_68_lo, diag.r_err_68_hi) {
        let r_hat = fs.result.point[model.primary_poi()];
        if let (Some(lo95), Some(hi95)) = (diag.r_err_95_lo, diag.r_err_95_hi) {
            println!(
                "{} = {}  -{}/+{} (68% CL),  -{}/+{} (95% CL)",
                model.poi,
                hep_combine::pyfmt::g(r_hat, 6),
                hep_combine::pyfmt::g(lo68, 6),
                hep_combine::pyfmt::g(hi68, 6),
                hep_combine::pyfmt::g(lo95, 6),
                hep_combine::pyfmt::g(hi95, 6),
            );
        } else {
            println!(
                "{} = {}  -{}/+{} (68% CL)",
                model.poi,
                hep_combine::pyfmt::g(r_hat, 6),
                hep_combine::pyfmt::g(lo68, 6),
                hep_combine::pyfmt::g(hi68, 6),
            );
        }
    }
    write_json(&out.join("diagnostics.json"), &diag.to_json())?;
    let zpath =
        hep_combine::diagnostics::prepost_csv(&diag, &out.join("fitDiagnosticsCSV.csv"), "fit_b")?;
    let z = hep_combine::zscore::zscores(&diag, "fit_b")?;
    let ztable = out.join("zscores.txt");
    std::fs::write(&ztable, format_zscores_table(&diag, &z, None) + "\n")
        .map_err(|e| format!("{}: {e}", ztable.display()))?;
    println!("{}", format_zscores_table(&diag, &z, Some(15)));
    #[cfg_attr(not(feature = "plots"), allow(unused_mut, clippy::useless_vec))]
    let mut written = vec![
        out.join("diagnostics.json"),
        out.join("fitDiagnosticsCSV.csv"),
        zpath,
        ztable,
    ];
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
            for which in ["prefit", "fit_b"] {
                written.extend(hep_combine::plots::stack(
                    &diag,
                    &out.join("stacks"),
                    which,
                    &groups,
                    &merge,
                    &ext,
                )?);
            }
            let pulls = out.join(format!("pulls_fit_b.{ext}"));
            hep_combine::plots::pulls_plot(&diag, &pulls, "fit_b")?;
            written.push(pulls);
        }
        #[cfg(not(feature = "plots"))]
        {
            let _ = (groups, merge, &ext);
            println!("(built without the plots feature: no plots)");
        }
    }
    let lines: Vec<String> = written.iter().map(|w| w.display().to_string()).collect();
    println!("wrote:\n  {}", lines.join("\n  "));
    Ok(0)
}

fn impacts(args: &Args) -> Result<u8, String> {
    let ext = format(args)?;
    let (_, mut model) = hep_combine::load(args.card(), args.mass(), &hep_combine::print)?;
    apply_native_physics_and_masks(&mut model, args)?;
    let out = PathBuf::from(args.get("--out").expect("checked"));
    std::fs::create_dir_all(&out).map_err(|e| format!("{}: {e}", out.display()))?;
    let expect_signal = if args.flag("--expected") {
        Some(args.number("--expect-signal", 1.0)?)
    } else {
        None
    };
    let approx = match args.get("--approx") {
        None => hep_combine::impacts::ImpactApprox::Profile,
        Some(raw) => hep_combine::impacts::ImpactApprox::parse(raw)?,
    };
    let poi_list: Vec<String> = match args.get("--poi") {
        None => Vec::new(),
        Some(raw) => raw
            .split(',')
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(String::from)
            .collect(),
    };
    let json_path = out.join("impacts.json");
    if poi_list.len() > 1 {
        let multi = hep_combine::impacts::impacts_multi_poi(
            &model,
            &poi_list,
            &[],
            expect_signal,
            approx,
            &hep_combine::print,
        )?;
        write_json(&json_path, &multi.to_json())?;
        #[cfg(feature = "plots")]
        {
            let top = args.number("--top", 30)?;
            let mut written = vec![json_path.display().to_string()];
            for imp in &multi.pois {
                let plot = out.join(format!("impacts_{}.{ext}", imp.poi));
                hep_combine::plots::impacts_plot(imp, &plot, top)?;
                written.push(plot.display().to_string());
            }
            println!("wrote {}", written.join(", "));
        }
        #[cfg(not(feature = "plots"))]
        {
            println!(
                "wrote {} (built without the plots feature: no plot)",
                json_path.display()
            );
        }
        return Ok(0);
    }
    let imp = if poi_list.is_empty() && approx == hep_combine::impacts::ImpactApprox::Profile {
        hep_combine::impacts::impacts(
            &model,
            args.number("--r-min", 0.0)?,
            &[],
            expect_signal,
            &hep_combine::print,
        )?
    } else {
        let poi_name = poi_list
            .first()
            .map(String::as_str)
            .unwrap_or(model.poi.as_str());
        let r_min_override = if args.get("--r-min").is_some() {
            Some(args.number("--r-min", 0.0)?)
        } else if poi_list.is_empty() {
            Some(0.0)
        } else {
            None
        };
        hep_combine::impacts::impacts_for_poi(
            &model,
            poi_name,
            r_min_override,
            &[],
            expect_signal,
            approx,
            &hep_combine::print,
        )?
    };
    write_json(&json_path, &imp.to_json_with_method(approx))?;
    let plot = out.join(format!("impacts.{ext}"));
    #[cfg(feature = "plots")]
    {
        hep_combine::plots::impacts_plot(&imp, &plot, args.number("--top", 30)?)?;
        println!("wrote {} and {}", json_path.display(), plot.display());
    }
    #[cfg(not(feature = "plots"))]
    {
        let _ = plot;
        println!(
            "wrote {} (built without the plots feature: no plot)",
            json_path.display()
        );
    }
    Ok(0)
}

/// `hep-combine combine-cards [label=]card1.txt [label=]card2.txt ... [--out FILE] [--no-prune] [--xc REGEX] [--ic REGEX]`
fn combine_cards_cmd(args: &Args) -> Result<u8, String> {
    let mut inputs: Vec<(Option<String>, PathBuf)> = Vec::with_capacity(args.positional.len());
    for raw in &args.positional {
        if let Some((lbl, path)) = raw.split_once('=') {
            if lbl.is_empty() || path.is_empty() {
                return Err(format!(
                    "combine-cards: invalid card specification '{raw}' (expected [label=]path)"
                ));
            }
            inputs.push((Some(lbl.to_string()), PathBuf::from(path)));
        } else {
            inputs.push((None, PathBuf::from(raw)));
        }
    }
    let out_dir = args.get("--out").map(|p| {
        let path = Path::new(p);
        path.parent()
            .filter(|parent| !parent.as_os_str().is_empty())
            .unwrap_or(Path::new("."))
            .to_path_buf()
    });
    let opts = hep_combine::cards::CombineCardsOptions {
        prune_unused_systematics: !args.flag("--no-prune"),
        out_dir,
        xc: args.all("--xc").into_iter().map(String::from).collect(),
        ic: args.all("--ic").into_iter().map(String::from).collect(),
    };
    let merged = hep_combine::cards::combine_cards(&inputs, &opts)?;
    let text = hep_combine::cards::format_datacard(&merged);
    if let Some(out) = args.get("--out") {
        let out_path = Path::new(out);
        if let Some(parent) = out_path.parent().filter(|p| !p.as_os_str().is_empty()) {
            std::fs::create_dir_all(parent).map_err(|e| format!("{}: {e}", parent.display()))?;
        }
        std::fs::write(out_path, text).map_err(|e| format!("{out}: {e}"))?;
        println!("wrote {out}");
    } else {
        print!("{text}");
    }
    Ok(0)
}

/// `hep-combine breakdown <card> [--groups g1,g2,...] [--abcd-spec FILE] [--unfold-pois LIST] [--mass M] [--json FILE]`
fn breakdown_cmd(args: &Args) -> Result<u8, String> {
    let (_, mut model) = hep_combine::load(args.card(), args.mass(), &hep_combine::print)?;
    apply_native_physics_and_masks(&mut model, args)?;
    let groups = split_csv_options(&args.all("--groups"))?;
    let bd = hep_combine::snapshot::breakdown(&model, &groups, &hep_combine::print)?;
    println!("\n{}", bd.table());
    if let Some(path) = args.get("--json") {
        write_json(Path::new(path), &bd.to_json())?;
        println!("wrote {path}");
    }
    Ok(0)
}

/// `hep-combine fast-scan <card> [--points 51] [--n-sigma 3] [--match PAT] [--exclude PAT] [--fix p=v] [--abcd-spec FILE] [--unfold-pois LIST] [--mass M] [--json FILE]`
fn fast_scan_cmd(args: &Args) -> Result<u8, String> {
    let (_, mut model) = hep_combine::load(args.card(), args.mass(), &hep_combine::print)?;
    apply_native_physics_and_masks(&mut model, args)?;
    let mut reference = model.initial.clone();
    for item in args.all("--fix") {
        let (n, v) = item
            .split_once('=')
            .ok_or_else(|| format!("--fix wants name=value, got {item}"))?;
        let v: f64 = v
            .parse()
            .map_err(|_| format!("--fix {n}: not a number: {v}"))?;
        if !v.is_finite() {
            return Err(format!("--fix {n}: value must be finite"));
        }
        let Some(idx) = model.names.iter().position(|name| name == n) else {
            return Err(format!("--fix: unknown parameter '{n}'"));
        };
        reference[idx] = v;
    }
    let config = hep_combine::fast_scan::FastScanConfig {
        points: args.number("--points", 51usize)?,
        n_sigma: args.number("--n-sigma", 3.0f64)?,
        match_patterns: args.all("--match").into_iter().map(String::from).collect(),
        exclude_patterns: args
            .all("--exclude")
            .into_iter()
            .map(String::from)
            .collect(),
        ..Default::default()
    };
    let result = hep_combine::fast_scan::fast_scan(&model, &reference, &config)?;
    println!("{}", result.table());
    if let Some(path) = args.get("--json") {
        write_json(Path::new(path), &result.to_json())?;
        println!("wrote {path}");
    }
    Ok(0)
}

/// `hep-combine postfit-shapes <card> --out shapes.root [--toys N] [--covariance] [--freeze p1,p2] [--abcd-spec FILE] [--unfold-pois LIST] [--json summary.json] [--mass M]`
fn postfit_shapes_cmd(args: &Args) -> Result<u8, String> {
    let (_, mut model, bin_edges) = hep_combine::postfit_shapes::load_with_bin_edges(
        args.card(),
        args.mass(),
        &hep_combine::print,
    )?;
    apply_native_physics_and_masks(&mut model, args)?;
    let out = args.get("--out").expect("checked");
    let out_path = Path::new(out);
    if let Some(parent) = out_path.parent().filter(|p| !p.as_os_str().is_empty()) {
        std::fs::create_dir_all(parent).map_err(|e| format!("{}: {e}", parent.display()))?;
    }
    let frozen_params = split_csv_options(&args.all("--freeze"))?;
    let opts = hep_combine::postfit_shapes::PostFitShapesOptions {
        toys: args.number("--toys", 0usize)?,
        seed: 1,
        covariance: args.flag("--covariance"),
        frozen_params,
        include_prefit: true,
        include_fit_b: true,
        include_fit_s: true,
    };
    let summary = hep_combine::postfit_shapes::write_postfit_shapes(
        &model,
        Some(&bin_edges),
        out_path,
        &opts,
        &hep_combine::print,
    )?;
    if let Some(path) = args.get("--json") {
        write_json(Path::new(path), &summary.to_json())?;
        println!("wrote {path}");
    }
    println!("wrote {out}");
    Ok(0)
}

/// `hep-combine pulls <card> [--pull-def ...] [--sort ...] [--format text|markdown|latex|json] [--top N] [--mass M]`
fn pulls_cmd(args: &Args) -> Result<u8, String> {
    let pull_def =
        hep_combine::pulls::PullDef::parse(args.get("--pull-def").unwrap_or("relDiffAsymErrs"))?;
    let sort = hep_combine::pulls::PullSort::parse(args.get("--sort").unwrap_or("abs_pull"))?;
    let fmt = args.get("--format").unwrap_or("text");
    if !matches!(fmt, "text" | "markdown" | "latex" | "json") {
        return Err(format!(
            "--format: expected text, markdown, latex, or json, got '{fmt}'"
        ));
    }
    let top: Option<usize> = match args.get("--top") {
        None => None,
        Some(v) => Some(
            v.parse()
                .map_err(|_| format!("--top: not a valid value: {v}"))?,
        ),
    };
    let convention = if args.flag("--combine-bug-compat") {
        hep_combine::pulls::PullConvention::CombineBugCompat
    } else {
        hep_combine::pulls::PullConvention::Exact
    };
    let (_, mut model) = hep_combine::load(args.card(), args.mass(), &hep_combine::quiet)?;
    apply_native_physics_and_masks_with_log(&mut model, args, &hep_combine::quiet)?;
    let profile_opts = hep_combine::diagnostics::ProfileDiagnosticsOptions {
        base: hep_combine::diagnostics::FitDiagnosticsOptions::default(),
        profile_nuisances: args.flag("--profile-nuisances"),
        linearity_check: false,
        ..hep_combine::diagnostics::ProfileDiagnosticsOptions::default()
    };
    let diag = hep_combine::diagnostics::fit_diagnostics_profiled(
        &model,
        &profile_opts,
        &hep_combine::quiet,
    )?;
    let mut table = hep_combine::pulls::PullTable::from_diagnostics_with_convention(
        &model, &diag, pull_def, convention,
    );
    table.sort_by(sort);
    match fmt {
        "text" => println!("{}", table.format_text(top)),
        "markdown" => println!("{}", table.format_markdown(top)),
        "latex" => println!("{}", table.format_latex(top)),
        "json" => {
            if let Some(n) = top {
                table.rows.truncate(n);
            }
            let text = serde_json::to_string_pretty(&table.to_json()).map_err(|e| e.to_string())?;
            println!("{text}");
        }
        _ => unreachable!(),
    }
    Ok(0)
}

/// `hep-combine scan <card> [--model SPEC] [--po OPT] [--model-file FILE] [--mask SPEC] [--points 50] [--r-min X] [--r-max Y] [--breakdown grp1,grp2,...] [--out scan.pdf] [--json scan.json] [--mass M]`
fn scan_cmd(args: &Args) -> Result<u8, String> {
    let (_, mut model) = hep_combine::load(args.card(), args.mass(), &hep_combine::print)?;
    apply_native_physics_and_masks(&mut model, args)?;
    let poi_idx = model.primary_poi();
    if args.get("--r-min").is_some() {
        let req_lo = args.number("--r-min", 0.0f64)?;
        if req_lo < model.bounds[poi_idx].0 {
            model.bounds[poi_idx].0 = req_lo;
        }
    }
    if args.get("--r-max").is_some() {
        let req_hi = args.number("--r-max", f64::INFINITY)?;
        if req_hi > model.bounds[poi_idx].1 {
            model.bounds[poi_idx].1 = req_hi;
        }
    }
    let points: usize = args.number("--points", 50usize)?;
    if points < 2 {
        return Err(format!("scan: --points must be at least 2, got {points}"));
    }
    let mut prof = hep_combine::stats::Profile::new(&model)?;
    let poi = model.poi.clone();
    let best_r = prof.best_r;
    let (lo_b, hi_b) = model.bounds[poi_idx];
    let sigma = prof
        .best
        .names
        .iter()
        .position(|n| n == &poi)
        .map(|i| prof.best.errors[i])
        .filter(|e| e.is_finite() && *e > 1e-4)
        .unwrap_or(1.0);
    let auto_lo = (best_r - 3.0 * sigma).max(if lo_b.is_finite() { lo_b } else { 0.0 });
    let auto_hi = (best_r + 3.0 * sigma)
        .max(auto_lo + 1.0)
        .min(if hi_b.is_finite() {
            hi_b
        } else {
            f64::INFINITY
        });
    let r_lo = match args.get("--r-min") {
        Some(_) => args.number("--r-min", auto_lo)?,
        None => auto_lo,
    };
    let r_hi = match args.get("--r-max") {
        Some(_) => args.number("--r-max", auto_hi)?,
        None => auto_hi,
    };
    if !(r_lo.is_finite() && r_hi.is_finite() && r_hi > r_lo) {
        return Err(format!("scan: invalid range [{r_lo}, {r_hi}]"));
    }
    let xs: Vec<f64> = (0..points)
        .map(|i| r_lo + (r_hi - r_lo) * (i as f64) / ((points - 1) as f64))
        .collect();
    let total_y: Vec<f64> = xs.iter().map(|&x| prof.q(x)).collect();
    let mut curves_data: Vec<(String, Vec<f64>, Vec<f64>)> =
        vec![("Total".to_string(), xs.clone(), total_y.clone())];
    let mut breakdown_labels: Vec<String> = Vec::new();

    let groups = split_csv_options(&args.all("--breakdown"))?;
    if !groups.is_empty() {
        let mass_val: Option<f64> = args.mass().parse().ok();
        let snap = hep_combine::snapshot::Snapshot::capture_with_mass(
            &model, &prof.best, "scan", mass_val,
        );
        let mut frozen_model = model.clone();
        snap.apply(&mut frozen_model, false)?;
        let mut active_nuis = hep_combine::selector::all_nuisances(&frozen_model);
        for grp in &groups {
            let targets = if grp == "allConstrainedNuisances"
                || grp.starts_with("rgx{")
                || grp.starts_with("var{")
            {
                hep_combine::selector::resolve_selector_against(
                    &frozen_model,
                    grp,
                    &active_nuis,
                    hep_combine::selector::SelectorScope::Nuisances,
                    true,
                )?
            } else {
                hep_combine::selector::resolve_group(&frozen_model, grp, &active_nuis)?
            };
            for p in &targets {
                match *p {
                    hep_combine::selector::ParamRef::Param(k) => {
                        if !frozen_model.constant.contains(&k) {
                            frozen_model.constant.push(k);
                        }
                    }
                    hep_combine::selector::ParamRef::BbBin(b) => {
                        let val = frozen_model.bb_frozen[b].unwrap_or(frozen_model.bb_initial[b]);
                        frozen_model.bb_frozen[b] = Some(val);
                    }
                }
            }
            active_nuis.retain(|p| !targets.contains(p));
            let mut pf = hep_combine::stats::Profile::new(&frozen_model)?;
            let ys: Vec<f64> = xs.iter().map(|&x| pf.q(x)).collect();
            curves_data.push((format!("Freeze {grp}"), xs.clone(), ys));
            breakdown_labels.push(grp.clone());
        }
        if !active_nuis.is_empty() {
            for p in &active_nuis {
                match *p {
                    hep_combine::selector::ParamRef::Param(k) => {
                        if !frozen_model.constant.contains(&k) {
                            frozen_model.constant.push(k);
                        }
                    }
                    hep_combine::selector::ParamRef::BbBin(b) => {
                        let val = frozen_model.bb_frozen[b].unwrap_or(frozen_model.bb_initial[b]);
                        frozen_model.bb_frozen[b] = Some(val);
                    }
                }
            }
            let mut pf = hep_combine::stats::Profile::new(&frozen_model)?;
            let ys: Vec<f64> = xs.iter().map(|&x| pf.q(x)).collect();
            curves_data.push(("Stat. only".to_string(), xs.clone(), ys));
            breakdown_labels.push("other".to_string());
        }
        breakdown_labels.push("stat".to_string());
    }

    println!(
        "1D profile scan on {poi}: best fit = {}, range = [{}, {}], {} points ({} curve{})",
        hep_combine::pyfmt::g(best_r, 6),
        hep_combine::pyfmt::g(r_lo, 6),
        hep_combine::pyfmt::g(r_hi, 6),
        points,
        curves_data.len(),
        if curves_data.len() == 1 { "" } else { "s" }
    );

    if let Some(path) = args.get("--json") {
        let curves_json: Vec<Value> = curves_data
            .iter()
            .map(|(label, x, y)| {
                json!({
                    "label": label,
                    "x": x,
                    "two_delta_nll": y,
                })
            })
            .collect();
        let out = json!({
            "poi": poi,
            "best_fit": best_r,
            "label": "Total",
            "x": xs,
            "two_delta_nll": total_y,
            "breakdown_labels": breakdown_labels,
            "curves": curves_json,
        });
        write_json(Path::new(path), &out)?;
        println!("wrote {path}");
    }

    if let Some(out) = args.get("--out") {
        #[cfg(feature = "plots")]
        {
            use hep_combine::plots::{plot_scan, ScanCurve, ScanPlotOptions};
            let plot_curves: Vec<ScanCurve> = curves_data
                .iter()
                .map(|(label, x, y)| {
                    let pts: Vec<(f64, f64)> = x.iter().copied().zip(y.iter().copied()).collect();
                    ScanCurve::from_points(label.clone(), &pts)
                })
                .collect();
            let opts = ScanPlotOptions {
                poi: poi.clone(),
                breakdown_labels: breakdown_labels.clone(),
                ..Default::default()
            };
            let res = plot_scan(&plot_curves, Path::new(out), &opts)?;
            for line in &res.annotations {
                println!("  {line}");
            }
            println!("wrote {out}");
        }
        #[cfg(not(feature = "plots"))]
        {
            let _ = out;
            return Err("scan --out: hep-combine was built without the plots feature".into());
        }
    }
    Ok(0)
}

/// `hep-combine plot-scan <scan.json> --out FILE [--breakdown label=file.json] [--title TEXT]`
#[cfg(feature = "plots")]
fn plot_scan_cmd(args: &Args) -> Result<u8, String> {
    use hep_combine::plots::{plot_scan, ScanCurve, ScanPlotOptions};
    let path = args.card();
    let text = std::fs::read_to_string(path).map_err(|e| format!("{path}: {e}"))?;
    let val: Value = serde_json::from_str(&text).map_err(|e| format!("{path}: {e}"))?;
    let poi = val
        .get("poi")
        .and_then(Value::as_str)
        .unwrap_or("r")
        .to_string();
    let mut curves: Vec<ScanCurve> = Vec::new();
    let mut breakdown_labels: Vec<String> = Vec::new();
    if let Some(arr) = val.get("curves").and_then(Value::as_array) {
        for (idx, item) in arr.iter().enumerate() {
            let default_lbl = if idx == 0 { "Total" } else { "Overlay" };
            curves.push(ScanCurve::from_json(item, default_lbl)?);
        }
        if let Some(lbls) = val.get("breakdown_labels").and_then(Value::as_array) {
            breakdown_labels = lbls
                .iter()
                .filter_map(Value::as_str)
                .map(String::from)
                .collect();
        }
    } else {
        curves.push(ScanCurve::from_json(&val, "Total")?);
    }
    let extra_breakdowns = args.all("--breakdown");
    if !extra_breakdowns.is_empty() {
        let mut extra_labels = Vec::new();
        for spec in extra_breakdowns {
            let (label, file) = match spec.split_once('=') {
                Some((l, f)) if !l.is_empty() && !f.is_empty() => (l.to_string(), f),
                _ => {
                    let stem = Path::new(spec)
                        .file_stem()
                        .map(|s| s.to_string_lossy().into_owned())
                        .unwrap_or_else(|| spec.to_string());
                    (stem, spec)
                }
            };
            let t = std::fs::read_to_string(file).map_err(|e| format!("{file}: {e}"))?;
            let v: Value = serde_json::from_str(&t).map_err(|e| format!("{file}: {e}"))?;
            let mut curve = ScanCurve::from_json(&v, &label)?;
            curve.label = label.clone();
            curves.push(curve);
            extra_labels.push(label);
        }
        if breakdown_labels.is_empty() && curves.len() >= 2 {
            if extra_labels.len() == 1 {
                breakdown_labels = vec!["syst".to_string(), extra_labels[0].clone()];
            } else {
                breakdown_labels = extra_labels;
                if breakdown_labels.len() < curves.len() {
                    breakdown_labels.push("stat".to_string());
                }
            }
        }
    }
    let out = args.get("--out").expect("checked");
    let opts = ScanPlotOptions {
        poi,
        breakdown_labels,
        title: args.get("--title").map(String::from),
        ..Default::default()
    };
    let res = plot_scan(&curves, Path::new(out), &opts)?;
    for line in &res.annotations {
        println!("  {line}");
    }
    println!("wrote {out}");
    Ok(0)
}

#[cfg(not(feature = "plots"))]
fn plot_scan_cmd(_: &Args) -> Result<u8, String> {
    Err("plot-scan: hep-combine was built without the plots feature".into())
}

/// `hep-combine gof <card> [--algo saturated|ks|ad] [--toys 200] [--seed 1] [--abcd-spec FILE] [--unfold-pois LIST] [--mask SPEC] [--mass M] [--json gof.json] [--plot gof.pdf]`
fn gof_cmd(args: &Args) -> Result<u8, String> {
    let mut model = load_binned_model(args.card(), args.mass(), &hep_combine::print)?;
    apply_native_physics_and_masks(&mut model, args)?;
    let algo_raw = args.get("--algo").unwrap_or("saturated");
    let toys: usize = args.number("--toys", 200usize)?;
    let seed: u64 = args.number("--seed", 1u64)?;
    let mass: f64 = args
        .mass()
        .parse()
        .map_err(|_| format!("--mass: not a valid number: {}", args.mass()))?;
    let (summary, extra_json) = if algo_raw.eq_ignore_ascii_case("saturated") {
        let s = hep_combine::combine_cli::saturated_gof(&model, toys, seed, mass)?;
        (s, None)
    } else {
        let algo = parse_native_gof_algo(algo_raw)?;
        let opts = hep_combine::gof_extra::GofExtraOptions {
            n_toys: toys,
            seed,
            toy_mode: hep_combine::toys::ToyMode::Frequentist,
            fixed_r: None,
            fit_toys: true,
            mass,
        };
        let extra =
            hep_combine::gof_extra::run_gof_extra(&model, algo, &opts, &hep_combine::print)?;
        let s = extra.to_gof_summary();
        for ch in &extra.observed.channels {
            if ch.empty {
                println!("  channel {:20}: empty (0 events)", ch.channel);
            } else {
                println!(
                    "  channel {:20}: {} = {} (n_obs = {}, n_exp = {})",
                    ch.channel,
                    algo.as_str(),
                    hep_combine::pyfmt::g(ch.statistic, 6),
                    hep_combine::pyfmt::g(ch.n_obs_total, 6),
                    hep_combine::pyfmt::g(ch.n_exp_total, 6),
                );
            }
        }
        (s, Some(extra.to_json()))
    };
    println!("{}", summary.summary_line());
    if let Some(path) = args.get("--json") {
        if let Some(val) = extra_json {
            write_json_with_dirs(Path::new(path), &val)?;
        } else {
            summary.write_json(Path::new(path))?;
        }
        println!("wrote {path}");
    }
    if let Some(plot_path) = args.get("--plot") {
        #[cfg(feature = "plots")]
        {
            let res = hep_combine::plots::plot_gof(
                &summary,
                Path::new(plot_path),
                &hep_combine::plots::GofPlotOptions::default(),
            )?;
            println!(
                "wrote {plot_path} ({} bins, {} toys)",
                res.counts.len(),
                res.n_toys
            );
        }
        #[cfg(not(feature = "plots"))]
        {
            let _ = plot_path;
            return Err("gof --plot: hep-combine was built without the plots feature".into());
        }
    }
    Ok(0)
}

/// `hep-combine plot-gof <gof.json> --out FILE [--mass M] [--title TEXT]`
#[cfg(feature = "plots")]
fn plot_gof_cmd(args: &Args) -> Result<u8, String> {
    let summary =
        hep_combine::zscore::GofSummary::read_json(Path::new(args.card()), args.get("--mass"))?;
    let out = args.get("--out").expect("checked");
    let opts = hep_combine::plots::GofPlotOptions {
        title: args.get("--title").map(String::from),
        ..Default::default()
    };
    let res = hep_combine::plots::plot_gof(&summary, Path::new(out), &opts)?;
    println!("{}", summary.summary_line());
    println!(
        "wrote {out} ({} bins, {} toys)",
        res.counts.len(),
        res.n_toys
    );
    Ok(0)
}

#[cfg(not(feature = "plots"))]
fn plot_gof_cmd(_: &Args) -> Result<u8, String> {
    Err("plot-gof: hep-combine was built without the plots feature".into())
}

#[cfg(feature = "plots")]
fn plot_limits(args: &Args) -> Result<u8, String> {
    use hep_combine::plots;
    let path = args.card();
    let text = std::fs::read_to_string(path).map_err(|e| format!("{path}: {e}"))?;
    let limits = plots::read_limits(&text).map_err(|e| format!("{path}: {e}"))?;
    let xsec = match args.get("--xsec") {
        Some(p) => Some(plots::XsecTable::read(p, args.number("--br", 1.0)?)?),
        None => None,
    };
    let out = Path::new(args.get("--out").expect("checked"));
    if args.flag("--bands") {
        let mut limits = limits;
        if args.flag("--expected-only") {
            for (_, vals) in &mut limits {
                vals.remove("obs");
            }
        }
        plots::limit_bands_with_process(
            &limits,
            out,
            xsec.as_ref(),
            args.get("--process"),
            args.get("--lumi"),
        )?;
    } else {
        plots::limit_map(
            &limits,
            out,
            xsec.as_ref(),
            args.get("--process").unwrap_or("generic"),
            !args.flag("--expected-only"),
            args.get("--lumi"),
            args.get("--note"),
        )?;
    }
    println!("wrote {}", out.display());
    Ok(0)
}

#[cfg(not(feature = "plots"))]
fn plot_limits(_: &Args) -> Result<u8, String> {
    Err("plot-limits: hep-combine was built without the plots feature".into())
}

/// `hep-combine unfold <card> --pois p1,p2,... [--order 0|1|2] [--delta D] [--scan-deltas d1,d2,...] [--widths w1,w2,...] [--bias-truth v1,v2,...] [--no-negative] [--allow-negative] [--mass M] [--json FILE]`
fn unfold_cmd(args: &Args) -> Result<u8, String> {
    let (_, mut model) = hep_combine::load(args.card(), args.mass(), &hep_combine::print)?;
    apply_native_physics_and_masks(&mut model, args)?;
    let truth_pois = split_csv_options(&args.all("--pois"))?;
    if truth_pois.is_empty() {
        return Err("unfold: --pois must list at least one POI".into());
    }
    let reg_order = hep_combine::unfolding::RegOrder::parse(args.get("--order").unwrap_or("2"))?;
    let delta = match args.get("--delta") {
        Some(_) => Some(args.number("--delta", 1.0f64)?),
        None => None,
    };
    let bin_widths = match args.get("--widths") {
        Some(raw) => Some(parse_csv_f64("--widths", raw)?),
        None => None,
    };
    // Default matches library `UnfoldConfig::new` (`allow_negative = true`, `REV-PHYS-09.4`);
    // `--no-negative` constrains POIs >= 0 while `--allow-negative` remains accepted for compatibility.
    let allow_negative = args
        .flags
        .iter()
        .rev()
        .find(|f| f.as_str() == "--no-negative" || f.as_str() == "--allow-negative")
        .is_none_or(|f| f == "--allow-negative");
    let cfg = hep_combine::unfolding::UnfoldConfig {
        truth_pois: truth_pois.clone(),
        reg_order,
        delta,
        allow_negative,
        bin_widths,
    };
    let scan_deltas = match args.get("--scan-deltas") {
        Some(raw) => Some(parse_csv_f64("--scan-deltas", raw)?),
        None => None,
    };
    let bias_truth = match args.get("--bias-truth") {
        Some(raw) => Some(parse_csv_f64("--bias-truth", raw)?),
        None => None,
    };

    let (json_payload, unfold_ok) = if let Some(deltas) = scan_deltas {
        let scan = hep_combine::unfolding::scan_regularization(
            &model,
            &cfg,
            &deltas,
            &hep_combine::print,
        )?;
        for w in &scan.warnings {
            eprintln!("warning: {w}");
        }
        println!("\nregularization scan ({} points):", scan.points.len());
        println!(
            "  {:>10} {:>12} {:>14} {:>14} {:>14}",
            "delta", "tau", "mean_rho_glob", "data_dev", "reg_norm_sq"
        );
        for p in &scan.points {
            println!(
                "  {:>10} {:>12} {:>14.5} {:>14.5} {:>14.5}",
                hep_combine::pyfmt::g(p.delta, 5),
                hep_combine::pyfmt::g(p.tau, 5),
                p.mean_global_corr,
                p.data_deviance,
                p.reg_norm_sq
            );
        }
        println!(
            "optimal delta = {} (min mean_rho_global = {:.5}, unregularized = {:.5})",
            hep_combine::pyfmt::g(scan.optimal_delta, 5),
            scan.min_mean_global_corr,
            scan.unregularized.mean_global_corr
        );
        if let Some(corner) = scan.l_curve_corner_delta {
            println!(
                "L-curve corner delta = {}",
                hep_combine::pyfmt::g(corner, 5)
            );
        }
        let mut ok = scan.points.iter().any(|p| {
            p.converged
                && p.values.iter().all(|v| v.is_finite())
                && p.errors.iter().all(|e| e.is_finite())
        });
        let mut obj = scan.to_json();
        if let Some(truth) = &bias_truth {
            let mut bcfg = cfg.clone();
            if bcfg.delta.is_none() {
                bcfg.delta = Some(scan.optimal_delta);
            }
            let bias =
                hep_combine::unfolding::bias_test(&model, &bcfg, truth, &hep_combine::print)?;
            let bias_ok = bias.result.fit.converged
                && bias.result.fit.nll.is_finite()
                && bias.fitted.iter().all(|v| v.is_finite())
                && bias.errors.iter().all(|e| e.is_finite())
                && bias.result.covariance.iter().all(|c| c.is_finite());
            ok = ok && bias_ok;
            println!(
                "bias test (delta = {}): max |bias| = {:.5}, rms bias = {:.5}, max |pull| = {:.4}, chi2_bias = {:.4}",
                bcfg.delta.map(|d| hep_combine::pyfmt::g(d, 5)).unwrap_or_else(|| "none".into()),
                bias.max_abs_bias,
                bias.rms_bias,
                bias.max_abs_pull,
                bias.chi2_bias
            );
            if let Some(map) = obj.as_object_mut() {
                map.insert("bias_test".into(), bias.to_json());
            }
        }
        (obj, ok)
    } else if let Some(truth) = &bias_truth {
        let bias = hep_combine::unfolding::bias_test(&model, &cfg, truth, &hep_combine::print)?;
        let ok = bias.result.fit.converged
            && bias.result.fit.nll.is_finite()
            && bias.fitted.iter().all(|v| v.is_finite())
            && bias.errors.iter().all(|e| e.is_finite())
            && bias.result.covariance.iter().all(|c| c.is_finite());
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
        (bias.to_json(), ok)
    } else {
        let res = hep_combine::unfolding::unfold(&model, &cfg, &hep_combine::print)?;
        let ok = res.fit.converged
            && res.fit.nll.is_finite()
            && res.values.iter().all(|v| v.is_finite())
            && res.errors.iter().all(|e| e.is_finite())
            && res.covariance.iter().all(|c| c.is_finite());
        println!(
            "\nunfolded spectrum ({} bins, tau = {}):",
            res.poi_names.len(),
            hep_combine::pyfmt::g(res.tau, 5)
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
        (res.to_json(), ok)
    };

    if !unfold_ok {
        eprintln!("unfold: fit did not converge or truth-POI covariance/errors are non-finite");
    }
    if let Some(path) = args.get("--json") {
        write_json(Path::new(path), &json_payload)?;
        println!("wrote {path}");
    }
    Ok(if unfold_ok { 0 } else { EXIT_FIT_FAILED })
}

/// `hep-combine hybrid-limits <card> [--test-stat ...] [--mode ...] [--rule CLs|Pmu] [--toys 500] [--cl 0.95] [--expected] [--significance] [--pvalue] [--r-min X] [--r-max Y] [--seed S] [--grid-out FILE] [--from-grid FILE] [--plot FILE] [--mass M] [--json FILE]`
fn hybrid_limits_cmd(args: &Args) -> Result<u8, String> {
    let test_stat =
        hep_combine::toys::TestStatKind::parse(args.get("--test-stat").unwrap_or("LHC"))?;
    let toy_mode = parse_native_toy_mode(args.get("--mode").unwrap_or("frequentist"))?;
    let rule = hep_combine::toys::HybridRule::parse(args.get("--rule").unwrap_or("CLs"))?;
    let cl: f64 = args.number("--cl", 0.95)?;
    let want_expected = args.flag("--expected");
    let want_significance =
        args.flag("--significance") || matches!(test_stat, hep_combine::toys::TestStatKind::Mlz);
    let pvalue_mode = args.flag("--pvalue");
    let quantiles: Vec<f64> = if want_expected {
        vec![0.025, 0.16, 0.5, 0.84, 0.975]
    } else {
        Vec::new()
    };

    let from_grids = split_csv_options(&args.all("--from-grid"))?;
    if want_significance {
        if !from_grids.is_empty() {
            return Err(
                "hybrid-limits: --significance / --test-stat MLZ cannot be combined with --from-grid"
                    .into(),
            );
        }
        let (_, mut model) = hep_combine::load(args.card(), args.mass(), &hep_combine::print)?;
        apply_native_physics_and_masks(&mut model, args)?;
        let r_min: f64 = args.number("--r-min", 0.0)?;
        let r_max: f64 = args.number("--r-max", 20.0)?;
        let toys_per_point: usize = args.number("--toys", 500)?;
        let seed: u64 = args.number("--seed", 123456)?;
        let opts = hep_combine::toys::HybridNewOptions::default()
            .with_test_stat(hep_combine::toys::TestStatKind::Mlz)
            .with_toy_mode(toy_mode)
            .with_rule(rule)
            .with_cl(cl)
            .with_toys_per_point(toys_per_point)
            .with_seed(seed)
            .with_r_min(r_min)
            .with_r_max(r_max);
        let sig = hep_combine::toys::hybrid_new_significance(&model, &opts)?;
        println!("{}", sig.format_summary(pvalue_mode));
        println!("  q0_obs = {}", hep_combine::pyfmt::g(sig.q0_obs, 6));
        if let Some(path) = args.get("--json") {
            let mut payload = sig.to_json();
            if let Some(obj) = payload.as_object_mut() {
                obj.insert(
                    "test_stat".into(),
                    json!(hep_combine::toys::TestStatKind::Mlz.as_str()),
                );
                obj.insert("toy_mode".into(), json!(toy_mode.as_str()));
                obj.insert("seed".into(), json!(seed));
            }
            write_json(Path::new(path), &payload)?;
            println!("wrote {path}");
        }
        return Ok(0);
    }
    let (observed_opt, expected, grid, iterations, converged, total_toys, eff_ts) = if !from_grids
        .is_empty()
    {
        let mut loaded = Vec::with_capacity(from_grids.len());
        for p in &from_grids {
            loaded.push(hep_combine::toys::load_grid(Path::new(p))?);
        }
        let merged = hep_combine::toys::merge_grids(&loaded);
        let obs_opt = if want_expected {
            None
        } else {
            Some(hep_combine::toys::limit_from_grid(&merged, cl, rule, None)?)
        };
        let mut exp_out = Vec::new();
        for &q in &quantiles {
            if let Ok((lim, err)) = hep_combine::toys::limit_from_grid(&merged, cl, rule, Some(q)) {
                exp_out.push((q, lim, err));
            }
        }
        let total = merged.total_toys();
        let ts = merged.test_stat;
        (obs_opt, exp_out, merged, 0usize, true, total, ts)
    } else {
        let (_, mut model) = hep_combine::load(args.card(), args.mass(), &hep_combine::print)?;
        apply_native_physics_and_masks(&mut model, args)?;
        let r_min: f64 = args.number("--r-min", 0.0)?;
        let r_max: f64 = args.number("--r-max", 20.0)?;
        let toys_per_point: usize = args.number("--toys", 500)?;
        let seed: u64 = args.number("--seed", 123456)?;
        let opts = hep_combine::toys::HybridNewOptions::default()
            .with_test_stat(test_stat)
            .with_toy_mode(toy_mode)
            .with_rule(rule)
            .with_cl(cl)
            .with_toys_per_point(toys_per_point)
            .with_seed(seed)
            .with_full_b_toys(want_expected)
            .with_expected_quantiles(quantiles.clone())
            .with_r_min(r_min)
            .with_r_max(r_max);
        if want_expected {
            let res = hep_combine::combine_cli::hybrid_new_expected_search(
                &model,
                &opts,
                &quantiles,
                &hep_combine::print,
            )?;
            (
                None,
                res.expected,
                res.grid,
                res.iterations,
                res.converged,
                res.total_toys,
                test_stat,
            )
        } else {
            let res = hep_combine::toys::hybrid_new_limit(&model, &opts, &hep_combine::print)?;
            (
                Some((res.observed, res.observed_err)),
                res.expected,
                res.grid,
                res.iterations,
                res.converged,
                res.total_toys,
                test_stat,
            )
        }
    };

    if !converged {
        eprintln!("warning: hybrid-limits: limit search did not converge");
    }
    if let Some((observed, observed_err)) = observed_opt {
        println!(
            "HybridNew ({}, {}): observed r < {} +/- {} @ {:.1}% CL ({} grid pts, {} toys)",
            eff_ts.as_str(),
            rule.as_str(),
            hep_combine::pyfmt::g(observed, 6),
            hep_combine::pyfmt::g(observed_err, 4),
            100.0 * cl,
            grid.points.len(),
            total_toys
        );
    } else {
        println!(
            "HybridNew ({}, {}): expected limits @ {:.1}% CL ({} grid pts, {} toys)",
            eff_ts.as_str(),
            rule.as_str(),
            100.0 * cl,
            grid.points.len(),
            total_toys
        );
    }
    for &(q, lim, err) in &expected {
        println!(
            "  Expected {:4.1}%: r < {} +/- {}",
            q * 100.0,
            hep_combine::pyfmt::g(lim, 6),
            hep_combine::pyfmt::g(err, 4)
        );
    }

    if let Some(grid_out) = args.get("--grid-out") {
        hep_combine::toys::save_grid(&grid, Path::new(grid_out))?;
        println!("wrote {grid_out}");
    }

    if let Some(plot_path) = args.get("--plot") {
        let target_r = observed_opt
            .map(|(obs, _)| obs)
            .or_else(|| {
                expected
                    .iter()
                    .find(|&&(q, _, _)| (q - 0.5).abs() < 1e-6)
                    .or_else(|| expected.first())
                    .map(|&(_, lim, _)| lim)
            })
            .unwrap_or(1.0);
        let best_pt = grid
            .points
            .iter()
            .min_by(|a, b| (a.r - target_r).abs().total_cmp(&(b.r - target_r).abs()))
            .ok_or_else(|| "hybrid-limits --plot: grid has no points to plot".to_string())?;
        #[cfg(feature = "plots")]
        {
            let popts = hep_combine::plots::ToyPlotOptions {
                test_stat: Some(eff_ts),
                ..Default::default()
            };
            hep_combine::plots::plot_hypo_test(best_pt, Path::new(plot_path), &popts)?;
            println!(
                "wrote {plot_path} (r = {})",
                hep_combine::pyfmt::g(best_pt.r, 5)
            );
        }
        #[cfg(not(feature = "plots"))]
        {
            let _ = (best_pt, plot_path);
            return Err(
                "hybrid-limits --plot: hep-combine was built without the plots feature".into(),
            );
        }
    }

    if let Some(path) = args.get("--json") {
        let exp_json: Vec<Value> = expected
            .iter()
            .map(|&(q, lim, err)| json!({"quantile": q, "limit": lim, "limit_err": err}))
            .collect();
        let (obs_json, obs_err_json) = match observed_opt {
            Some((obs, obs_err)) => (json!(obs), json!(obs_err)),
            None => (Value::Null, Value::Null),
        };
        let payload = json!({
            "test_stat": eff_ts.as_str(),
            "toy_mode": grid.toy_mode.as_str(),
            "rule": rule.as_str(),
            "cl": cl,
            "observed": obs_json,
            "observed_err": obs_err_json,
            "expected": exp_json,
            "iterations": iterations,
            "converged": converged,
            "total_toys": total_toys,
            "n_grid_points": grid.points.len(),
        });
        write_json(Path::new(path), &payload)?;
        println!("wrote {path}");
    }
    Ok(0)
}

/// `hep-combine feldman-cousins <card> [--cl 0.90] [--toys 500] [--points 25] [--r-min X] [--r-max Y] [--mode frequentist|prior|no-syst] [--seed S] [--mass M] [--json FILE]`
fn feldman_cousins_cmd(args: &Args) -> Result<u8, String> {
    let (_, mut model) = hep_combine::load(args.card(), args.mass(), &hep_combine::print)?;
    apply_native_physics_and_masks(&mut model, args)?;
    let opts = hep_combine::toys::FeldmanCousinsOptions {
        cl: args.number("--cl", 0.90)?,
        toys_per_point: args.number("--toys", 500)?,
        toy_mode: parse_native_toy_mode(args.get("--mode").unwrap_or("frequentist"))?,
        seed: args.number("--seed", 123456)?,
        points: args.number("--points", 25)?,
        r_min: args.number("--r-min", 0.0)?,
        r_max: args.number("--r-max", 5.0)?,
    };
    let res = hep_combine::toys::feldman_cousins_1d(&model, &opts, &hep_combine::print)?;
    for w in &res.warnings {
        eprintln!("warning: {w}");
    }
    let status_tag = if res.converged {
        ""
    } else if res.hit_lower_scan_edge && res.hit_upper_scan_edge {
        " [TRUNCATED AT LOWER AND UPPER SCAN EDGES]"
    } else if res.hit_lower_scan_edge {
        " [TRUNCATED AT LOWER SCAN EDGE]"
    } else {
        " [TRUNCATED AT UPPER SCAN EDGE]"
    };
    println!(
        "Feldman-Cousins {:.1}% CL interval on {}: [{}, {}] (+/- {}, +/- {}){status_tag}",
        100.0 * res.cl,
        model.poi,
        hep_combine::pyfmt::g(res.lower, 6),
        hep_combine::pyfmt::g(res.upper, 6),
        hep_combine::pyfmt::g(res.lower_err, 4),
        hep_combine::pyfmt::g(res.upper_err, 4),
    );
    if res.at_lower_boundary && !res.hit_lower_scan_edge {
        println!("  note: lower endpoint is at physical boundary");
    }
    if let Some(path) = args.get("--json") {
        let scan_json: Vec<Value> = res
            .scan
            .iter()
            .map(|pt| {
                json!({
                    "r": pt.poi_vals.first().map(|(_, v)| *v).unwrap_or(f64::NAN),
                    "q_obs": pt.q_obs,
                    "q_crit": pt.q_crit,
                    "p_value": pt.p_value,
                    "p_value_err": pt.p_value_err,
                    "in_belt": pt.in_belt,
                })
            })
            .collect();
        let intervals_json: Vec<Value> = res
            .intervals
            .iter()
            .map(|&(lo, hi)| json!([lo, hi]))
            .collect();
        let payload = json!({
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
            "intervals": intervals_json,
            "scan": scan_json,
        });
        write_json(Path::new(path), &payload)?;
        println!("wrote {path}");
    }
    Ok(if res.converged { 0 } else { EXIT_FIT_FAILED })
}

/// Parse one [`hep_combine::toys::LeeInput`] from a JSON object supporting `(masses, q0|q0_values|z0|z_local|significance)` or `points`.
fn parse_lee_scan_object(val: &Value, ctx: &str) -> Result<hep_combine::toys::LeeInput, String> {
    let obj = val
        .as_object()
        .ok_or_else(|| format!("{ctx}: expected JSON object"))?;
    let read_vec = |key: &str| -> Result<Option<Vec<f64>>, String> {
        let Some(v) = obj.get(key) else {
            return Ok(None);
        };
        let arr = v
            .as_array()
            .ok_or_else(|| format!("{ctx}: '{key}' must be a JSON array"))?;
        let mut out = Vec::with_capacity(arr.len());
        for (i, item) in arr.iter().enumerate() {
            let x = item
                .as_f64()
                .ok_or_else(|| format!("{ctx}: '{key}[{i}]' must be a finite number"))?;
            out.push(x);
        }
        Ok(Some(out))
    };

    if let Some(masses) = read_vec("masses")? {
        if let Some(q0) = read_vec("q0")?.or(read_vec("q0_values")?) {
            return hep_combine::toys::LeeInput::new(masses, q0);
        }
        if let Some(z0) = read_vec("z0")?
            .or(read_vec("z_local")?)
            .or(read_vec("significance")?)
        {
            return hep_combine::toys::LeeInput::from_z0(masses, z0);
        }
        return Err(format!(
            "{ctx}: missing 'q0'/'q0_values' or 'z0'/'significance' array alongside 'masses'"
        ));
    }
    if let Some(pts) = obj.get("points").and_then(Value::as_array) {
        let mut masses = Vec::with_capacity(pts.len());
        let mut q0 = Vec::with_capacity(pts.len());
        let mut z0 = Vec::with_capacity(pts.len());
        let mut has_q0 = false;
        let mut has_z0 = false;
        for (i, p) in pts.iter().enumerate() {
            let po = p
                .as_object()
                .ok_or_else(|| format!("{ctx}.points[{i}]: expected object"))?;
            let m = po
                .get("mass")
                .or_else(|| po.get("m"))
                .and_then(Value::as_f64)
                .ok_or_else(|| format!("{ctx}.points[{i}]: missing numeric 'mass'"))?;
            masses.push(m);
            if let Some(q) = po.get("q0").and_then(Value::as_f64) {
                has_q0 = true;
                q0.push(q);
            } else if let Some(z) = po
                .get("z0")
                .or_else(|| po.get("z_local"))
                .or_else(|| po.get("significance"))
                .and_then(Value::as_f64)
            {
                has_z0 = true;
                z0.push(z);
            } else {
                return Err(format!(
                    "{ctx}.points[{i}]: missing numeric 'q0' or 'z0'/'significance'"
                ));
            }
        }
        if has_q0 && !has_z0 {
            return hep_combine::toys::LeeInput::new(masses, q0);
        }
        if has_z0 && !has_q0 {
            return hep_combine::toys::LeeInput::from_z0(masses, z0);
        }
        return Err(format!(
            "{ctx}.points: cannot mix 'q0' and 'z0' across points"
        ));
    }
    Err(format!(
        "{ctx}: expected 'masses' + 'q0'/'z0' arrays or 'points' array"
    ))
}

/// `hep-combine lee <scan.json> [--c0 1.0] [--z-max Z] [--json FILE]`
fn lee_cmd(args: &Args) -> Result<u8, String> {
    let path = args.card();
    let text = std::fs::read_to_string(path).map_err(|e| format!("{path}: {e}"))?;
    let val: Value = serde_json::from_str(&text).map_err(|e| format!("{path}: {e}"))?;
    let c0: f64 = args.number("--c0", 1.0)?;
    let cli_z_max = match args.get("--z-max") {
        Some(_) => Some(args.number("--z-max", 0.0f64)?),
        None => None,
    };

    let res = if let Some(toy_arr) = val.get("toy_scans").and_then(Value::as_array) {
        let mut toy_scans = Vec::with_capacity(toy_arr.len());
        for (i, item) in toy_arr.iter().enumerate() {
            toy_scans.push(parse_lee_scan_object(
                item,
                &format!("{path}.toy_scans[{i}]"),
            )?);
        }
        let z_max = cli_z_max
            .or_else(|| val.get("z_max").and_then(Value::as_f64))
            .ok_or_else(|| format!("{path}: toy_scans mode requires --z-max or JSON 'z_max'"))?;
        hep_combine::toys::lee_from_toy_scans(z_max, &toy_scans, c0)?
    } else {
        let scan = parse_lee_scan_object(&val, path)?;
        let z_override = cli_z_max.or_else(|| val.get("z_max").and_then(Value::as_f64));
        match z_override {
            Some(z_max) => hep_combine::toys::lee_from_toy_scans(z_max, &[scan], c0)?,
            None => hep_combine::toys::lee_from_observed_scan(&scan, c0)?,
        }
    };

    println!(
        "Look-Elsewhere Effect (Gross-Vitells, c0 = {}):",
        hep_combine::pyfmt::g(res.c0, 5)
    );
    println!(
        "  Z_local       = {}  (p_local  = {})",
        hep_combine::pyfmt::g(res.z_local, 6),
        hep_combine::pyfmt::g(res.p_local, 6)
    );
    println!(
        "  <N(c0)>       = {} +/- {}",
        hep_combine::pyfmt::g(res.n_upcrossings, 5),
        hep_combine::pyfmt::g(res.n_upcrossings_err, 4)
    );
    println!(
        "  Z_global      = {}  -{}/+{}  (p_global = {} +/- {})",
        hep_combine::pyfmt::g(res.z_global, 6),
        hep_combine::pyfmt::g(res.z_global_err_down, 4),
        hep_combine::pyfmt::g(res.z_global_err_up, 4),
        hep_combine::pyfmt::g(res.p_global, 6),
        hep_combine::pyfmt::g(res.p_global_err, 4)
    );
    println!(
        "  trial_factor  = {}",
        hep_combine::pyfmt::g(res.trial_factor, 5)
    );

    if let Some(out) = args.get("--json") {
        let payload = json!({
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
        });
        write_json(Path::new(out), &payload)?;
        println!("wrote {out}");
    }
    Ok(0)
}

/// `hep-combine contour <card> [--pois p1,p2] [--model SPEC] [--po OPT] [--model-file FILE] [--algo contour2d|grid|cross|fixed|random] [--points N] [--sm X,Y] [--float-other-pois] [--fast-scan] [--out FILE] [--mass M] [--json FILE]`
fn contour_cmd(args: &Args) -> Result<u8, String> {
    let (_, mut model) = hep_combine::load(args.card(), args.mass(), &hep_combine::print)?;
    apply_native_physics_and_masks(&mut model, args)?;
    let pois = split_csv_options(&args.all("--pois"))?;
    let algo_name = args.get("--algo").unwrap_or("contour2d");
    let algo = match algo_name {
        "contour2d" => hep_combine::multidim::MultiDimAlgo::Contour2D,
        "grid" => hep_combine::multidim::MultiDimAlgo::Grid,
        "cross" => hep_combine::multidim::MultiDimAlgo::Cross,
        "fixed" => hep_combine::multidim::MultiDimAlgo::Fixed,
        "random" => hep_combine::multidim::MultiDimAlgo::Random,
        "none" => hep_combine::multidim::MultiDimAlgo::None,
        "singles" => hep_combine::multidim::MultiDimAlgo::Singles,
        "mus" => hep_combine::multidim::MultiDimAlgo::Mus,
        other => {
            return Err(format!(
                "contour: unknown --algo '{other}' (expected contour2d, grid, cross, fixed, random, none, singles, or mus)"
            ));
        }
    };

    // Determine target POI indices and ensure finite scan windows when needed for grid/random/contour2d.
    let target_indices: Vec<usize> = if pois.is_empty() {
        model.pois.clone()
    } else {
        let mut idxs = Vec::with_capacity(pois.len());
        for p in &pois {
            let idx = model
                .names
                .iter()
                .position(|n| n == p)
                .ok_or_else(|| format!("contour: unknown POI '{p}'"))?;
            if !idxs.contains(&idx) {
                idxs.push(idx);
            }
        }
        idxs
    };

    let req_min = match args.get("--r-min") {
        Some(_) => Some(args.number("--r-min", 0.0f64)?),
        None => None,
    };
    let req_max = match args.get("--r-max") {
        Some(_) => Some(args.number("--r-max", f64::INFINITY)?),
        None => None,
    };
    for &idx in &target_indices {
        if let Some(lo) = req_min {
            model.bounds[idx].0 = lo;
        }
        if let Some(hi) = req_max {
            model.bounds[idx].1 = hi;
        }
    }
    let needs_finite = matches!(
        algo,
        hep_combine::multidim::MultiDimAlgo::Grid
            | hep_combine::multidim::MultiDimAlgo::Random
            | hep_combine::multidim::MultiDimAlgo::Contour2D
    );
    if needs_finite
        && target_indices
            .iter()
            .any(|&idx| !model.bounds[idx].0.is_finite() || !model.bounds[idx].1.is_finite())
    {
        let init_fit = hep_combine::fit(&model, &[], None, &hep_combine::quiet)?;
        for &idx in &target_indices {
            let (mut lo, mut hi) = model.bounds[idx];
            let best = init_fit.point[idx];
            let sigma = init_fit
                .names
                .iter()
                .position(|n| n == &model.names[idx])
                .map(|p| init_fit.errors[p])
                .filter(|e| e.is_finite() && *e > 1e-3)
                .unwrap_or(1.0);
            if !lo.is_finite() {
                lo = best - 4.0 * sigma;
            }
            if !hi.is_finite() {
                hi = (best + 4.0 * sigma).max(lo + 1.0);
            }
            model.bounds[idx] = (lo, hi);
            model.initial[idx] = model.initial[idx].clamp(lo, hi);
        }
    }

    let sm_point: Option<(f64, f64)> = match args.get("--sm") {
        Some(raw) => {
            let vals = parse_csv_f64("--sm", raw)?;
            if vals.len() != 2 {
                return Err(format!("--sm: expected X,Y (2 numbers), got '{raw}'"));
            }
            Some((vals[0], vals[1]))
        }
        None => None,
    };
    let fixed_point: Vec<(String, f64)> =
        if matches!(algo, hep_combine::multidim::MultiDimAlgo::Fixed) {
            if let Some((sx, sy)) = sm_point {
                if target_indices.len() >= 2 {
                    vec![
                        (model.names[target_indices[0]].clone(), sx),
                        (model.names[target_indices[1]].clone(), sy),
                    ]
                } else if target_indices.len() == 1 {
                    vec![(model.names[target_indices[0]].clone(), sx)]
                } else {
                    Vec::new()
                }
            } else {
                target_indices
                    .iter()
                    .map(|&idx| (model.names[idx].clone(), 1.0))
                    .collect()
            }
        } else {
            Vec::new()
        };

    let mut opts = hep_combine::multidim::MultiDimOptions::default()
        .with_algo(algo)
        .with_parameters(pois)
        .with_float_other_pois(args.flag("--float-other-pois"))
        .with_fast_scan(args.flag("--fast-scan"))
        .with_points(args.number("--points", 50usize)?)
        .with_fixed_point(fixed_point)
        .with_seed(args.number("--seed", 123456u64)?);
    if args.get("--cl").is_some() {
        let cl: f64 = args.number("--cl", hep_combine::multidim::CL_1SIGMA)?;
        opts.cl = cl;
        if matches!(opts.algo, hep_combine::multidim::MultiDimAlgo::Contour2D) {
            opts.contour_cls = vec![cl];
        }
    }

    let res = hep_combine::multidim::multi_dim_fit(&model, &opts, &hep_combine::print)?;
    print!("{}", res.table());

    if let Some(path) = args.get("--json") {
        write_json(Path::new(path), &res.to_json())?;
        println!("wrote {path}");
    }

    if let Some(out) = args.get("--out") {
        #[cfg(feature = "plots")]
        {
            let popts = hep_combine::plots::ContourPlotOptions {
                title: args.get("--title").map(String::from),
                sm_point,
                ..Default::default()
            };
            let plotted = hep_combine::plots::plot_contour_2d(&res, Path::new(out), &popts)?;
            println!(
                "wrote {out} ({} vs {}, best fit = ({}, {}))",
                plotted.x_name,
                plotted.y_name,
                hep_combine::pyfmt::g(plotted.best_fit.0, 5),
                hep_combine::pyfmt::g(plotted.best_fit.1, 5)
            );
        }
        #[cfg(not(feature = "plots"))]
        {
            let _ = (out, sm_point);
            return Err("contour --out: hep-combine was built without the plots feature".into());
        }
    }
    Ok(0)
}

/// `hep-combine toys <card> --toys N [--r 1.0] [--mode frequentist|prior|no-syst] [--seed S] [--mass M] --out FILE`
fn toys_cmd(args: &Args) -> Result<u8, String> {
    let (_, mut model) = hep_combine::load(args.card(), args.mass(), &hep_combine::print)?;
    apply_native_physics_and_masks(&mut model, args)?;
    let n_toys: usize = args.number("--toys", 0)?;
    if n_toys == 0 {
        return Err("toys: --toys must be >= 1".into());
    }
    let r: f64 = args.number("--r", 1.0)?;
    let mode = parse_native_toy_mode(args.get("--mode").unwrap_or("frequentist"))?;
    let seed: u64 = args.number("--seed", 123456)?;
    let out = args.get("--out").expect("checked");
    let generated = hep_combine::toys::generate_toys(&model, n_toys, r, mode, seed)?;
    hep_combine::toys::save_toys(&generated, Path::new(out))?;
    println!(
        "generated {} toys ({}, {} = {}, seed = {}) -> {out}",
        generated.len(),
        mode.as_str(),
        model.poi,
        hep_combine::pyfmt::g(r, 6),
        seed
    );
    Ok(0)
}

/// `hep-combine abcd <card> --spec FILE [--mass M] [--json FILE]`
fn abcd_cmd(args: &Args) -> Result<u8, String> {
    let (_, mut model) = hep_combine::load(args.card(), args.mass(), &hep_combine::print)?;
    apply_native_physics_and_masks(&mut model, args)?;
    apply_native_poi_bounds(&mut model, args)?;
    let spec_path = Path::new(args.get("--spec").expect("checked"));
    let (mode_kind, summary) = apply_abcd_or_transfer_spec(&mut model, spec_path)?;
    println!(
        "{mode_kind} wiring applied: {} bins, {} floating CR bin params, {} linked target/SR cells",
        summary.n_bins,
        summary.bin_params.len(),
        summary.linked_cells
    );
    let res = hep_combine::fit(&model, &[], None, &hep_combine::print)?;
    let fit_ok = res.converged
        && res.nll.is_finite()
        && res.values.iter().all(|v| v.is_finite())
        && res.errors.iter().all(|e| e.is_finite());
    if !fit_ok {
        eprintln!(
            "abcd: fit did not converge or parameters/errors are non-finite (converged={}, nll={}, message={})",
            res.converged, res.nll, res.message
        );
    }
    println!("\nparameters:\n{}", res.table(None));
    let (postfit_bins, _) = model.expected(&res.point);
    if let Some(path) = args.get("--json") {
        let mut parameters = Map::new();
        for (i, name) in res.names.iter().enumerate() {
            parameters.insert(
                name.clone(),
                json!({"value": res.values[i], "error": res.errors[i]}),
            );
        }
        let mut bin_yields = Map::new();
        for (b, name) in model.bins.iter().enumerate() {
            bin_yields.insert(
                name.clone(),
                json!({"observed": model.n_obs[b], "expected": postfit_bins[b]}),
            );
        }
        let payload = json!({
            "kind": mode_kind,
            "card": args.card(),
            "spec": spec_path.display().to_string(),
            "n_bins": summary.n_bins,
            "bin_params": summary.bin_params,
            "extra_params": summary.extra_params,
            "linked_cells": summary.linked_cells,
            "converged": fit_ok,
            "nll": res.nll,
            "edm": res.edm,
            "parameters": parameters,
            "bin_yields": bin_yields,
        });
        write_json(Path::new(path), &payload)?;
        println!("wrote {path}");
    }
    Ok(if fit_ok { 0 } else { EXIT_FIT_FAILED })
}

/// `hep-combine batch-script --backend condor|slurm --command CMD --grid-points r1,r2,... --out DIR [--name NAME]`
fn batch_script_cmd(args: &Args) -> Result<u8, String> {
    let backend = hep_combine::toys::BatchBackend::parse(args.get("--backend").expect("checked"))?;
    let r_values = parse_csv_f64("--grid-points", args.get("--grid-points").expect("checked"))?;
    let out_dir = args.get("--out").expect("checked");
    let out_path = Path::new(out_dir);
    let custom_cmd = args.get("--command");

    // Use paths relative to `<out>` inside the generated submit/worker/manifest files so
    // `BatchBundle::write_to_dir(out_path)` creates ONLY `<out>/logs` (never `<out>/<out>/logs`)
    // and every relative path in the submit file resolves consistently from `<out>` (`REV-UX-01` / `EXT-43.5`).
    let mut cfg = hep_combine::toys::BatchConfig {
        job_name: args.get("--name").unwrap_or("hybrid_grid").to_string(),
        output_dir: ".".to_string(),
        r_values,
        toys_per_job: args.number("--toys", 1000)?,
        jobs_per_point: args.number("--jobs-per-point", 5)?,
        base_seed: args.number("--seed", 100001)?,
        test_stat: hep_combine::toys::TestStatKind::parse(
            args.get("--test-stat").unwrap_or("LHC"),
        )?,
        toy_mode: parse_native_toy_mode(args.get("--mode").unwrap_or("frequentist"))?,
        rule: hep_combine::toys::HybridRule::parse(args.get("--rule").unwrap_or("CLs"))?,
        cl: args.number("--cl", 0.95)?,
        threads_per_job: args.number("--threads", 4)?,
        walltime: args.get("--walltime").map(String::from),
        partition: args.get("--partition").map(String::from),
        memory_mb: Some(args.number("--memory-mb", 2000usize)?),
        ..hep_combine::toys::BatchConfig::default()
    };
    if let Some(card) = args.positional.first() {
        let card_p = Path::new(card);
        cfg.datacard = if card_p.is_absolute() {
            card.clone()
        } else {
            relative_path_to(&normalize_rel_path(card_p), out_path)
                .to_string_lossy()
                .replace('\\', "/")
        };
    } else if let Some(cmd) = custom_cmd {
        if let Some(tok) = cmd.split_whitespace().find(|t| t.ends_with(".txt")) {
            cfg.datacard = tok.to_string();
        }
    }

    let mut bundle = hep_combine::toys::generate_batch_script(backend, &cfg)?;
    // Strip redundant `./` prefixes so submit/manifest paths cleanly reference `logs/...` and `<name>_r*.json`
    // relative to `<out>` (and keep `merge_command` pointing at `out_dir` for the caller's cwd).
    bundle.submit_script = bundle.submit_script.replace("./logs/", "logs/");
    bundle.manifest = bundle
        .manifest
        .lines()
        .map(|line| line.replace(" ./", " "))
        .collect::<Vec<_>>()
        .join("\n")
        + "\n";
    let clean_out = out_dir.trim_end_matches('/');
    bundle.merge_command = bundle
        .merge_command
        .replace("\"./", &format!("\"{clean_out}/"));
    if let Some(cmd) = custom_cmd {
        let trimmed = cmd.trim();
        if !trimmed.is_empty() {
            bundle.worker_script = format!(
                "#!/usr/bin/env bash\n\
                 set -euo pipefail\n\
                 R_VAL=\"$1\"\n\
                 SEED=\"$2\"\n\
                 GRID_OUT=\"$3\"\n\
                 mkdir -p \"$(dirname \"$GRID_OUT\")\"\n\
                 export RAYON_NUM_THREADS={threads}\n\
                 {trimmed} --singlePoint \"$R_VAL\" -s \"$SEED\" --saveGrid \"$GRID_OUT\"\n",
                threads = cfg.threads_per_job,
            );
        }
    }
    bundle.write_to_dir(out_path)?;
    // Ensure `<out>/logs/` exists upfront (`REV-UX-01`).
    let logs_dir = out_path.join("logs");
    std::fs::create_dir_all(&logs_dir).map_err(|e| format!("{}: {e}", logs_dir.display()))?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let worker_path = out_path.join(&bundle.worker_filename);
        let mut perms = std::fs::metadata(&worker_path)
            .map_err(|e| format!("{}: {e}", worker_path.display()))?
            .permissions();
        perms.set_mode(0o755);
        std::fs::set_permissions(&worker_path, perms)
            .map_err(|e| format!("{}: {e}", worker_path.display()))?;
    }
    println!(
        "generated {} batch bundle ({} jobs) in {}:",
        bundle.backend.as_str(),
        bundle.total_jobs,
        out_path.display()
    );
    println!(
        "  submit:   {}",
        out_path.join(&bundle.submit_filename).display()
    );
    println!(
        "  worker:   {}",
        out_path.join(&bundle.worker_filename).display()
    );
    println!(
        "  manifest: {}",
        out_path.join(&bundle.manifest_filename).display()
    );
    println!("  merge:    {}", bundle.merge_command);
    Ok(0)
}

/// Parse an envelope optimization strategy (`auto|exhaustive|coord|bnb`).
fn parse_envelope_strategy(raw: &str) -> Result<hep_combine::discrete::EnvelopeStrategy, String> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "auto" => Ok(hep_combine::discrete::EnvelopeStrategy::Auto),
        "exhaustive" => Ok(hep_combine::discrete::EnvelopeStrategy::Exhaustive),
        "coord" | "coord-descent" | "coord_descent" => {
            Ok(hep_combine::discrete::EnvelopeStrategy::CoordDescent)
        }
        "bnb" | "branch-and-bound" | "branch_and_bound" => {
            Ok(hep_combine::discrete::EnvelopeStrategy::BranchAndBound)
        }
        other => Err(format!(
            "--strategy: expected auto, exhaustive, coord, or bnb, got '{other}'"
        )),
    }
}

/// Parse repeatable `--fix name=value` options onto a [`hep_combine::discrete::DiscreteModel`],
/// locking discrete slots when `name` matches a `RooMultiPdf` category index and returning the
/// remaining continuous fixed `(name, value)` pairs.
fn parse_wave3_fixes(
    dm: &mut hep_combine::discrete::DiscreteModel,
    items: &[&str],
) -> Result<Vec<(String, f64)>, String> {
    let mut fixed = Vec::new();
    for item in items {
        let (name, raw_v) = item
            .split_once('=')
            .ok_or_else(|| format!("--fix wants name=value, got {item}"))?;
        let name = name.trim();
        let raw_v = raw_v.trim();
        let val: f64 = raw_v
            .parse()
            .map_err(|_| format!("--fix {name}: not a number: {raw_v}"))?;
        if !val.is_finite() {
            return Err(format!("--fix {name}: value must be finite"));
        }
        if dm.slots.iter().any(|s| s.index_name == name) {
            if val < -1e-9 || (val - val.round()).abs() > 1e-6 {
                return Err(format!(
                    "--fix {name}={raw_v}: discrete index must be a non-negative integer"
                ));
            }
            let idx = val.round() as usize;
            dm.lock_index(name, idx)?;
        } else if dm.base.index(name).is_some() {
            if let Some(entry) = fixed.iter_mut().find(|(n, _)| n == name) {
                entry.1 = val;
            } else {
                fixed.push((name.to_string(), val));
            }
        } else {
            return Err(format!("--fix: unknown parameter '{name}'"));
        }
    }
    Ok(fixed)
}

/// Human-readable PDF variant tag for `inspect-workspace --json`.
fn pdf_kind_tag(pdf: &hep_combine::workspace::RooPdfDef) -> &str {
    pdf.kind_tag()
}

/// `hep-combine inspect-workspace <FILE> [--ws NAME] [--export-hs3 OUT.json] [--json]`
fn inspect_workspace_cmd(args: &Args) -> Result<u8, String> {
    let path = Path::new(args.card());
    let graph = hep_combine::workspace::load_workspace_any(path, args.get("--ws"))?;
    let validation = hep_combine::workspace::validate_workspace(&graph);
    let summary_text = hep_combine::workspace::summarize_workspace(&graph);
    let compile_warnings: Vec<String> = if validation.is_ok() {
        match hep_combine::workspace::compile_workspace(
            &graph,
            &hep_combine::workspace::CompileOptions::default(),
        ) {
            Ok(compiled) => {
                let mut ws = compiled.warnings;
                for w in compiled.model.warnings {
                    if !ws.contains(&w) {
                        ws.push(w);
                    }
                }
                ws
            }
            Err(_) => Vec::new(),
        }
    } else {
        Vec::new()
    };

    let exported_hs3 = if let Some(out) = args.get("--export-hs3") {
        let hs3 = hep_combine::workspace::export_hs3_json(&graph)?;
        let out_path = Path::new(out);
        if let Some(parent) = out_path.parent().filter(|p| !p.as_os_str().is_empty()) {
            std::fs::create_dir_all(parent).map_err(|e| format!("{}: {e}", parent.display()))?;
        }
        std::fs::write(out_path, hs3 + "\n").map_err(|e| format!("{out}: {e}"))?;
        Some(out.to_string())
    } else {
        None
    };

    if args.flag("--json") {
        let vars: Vec<Value> = graph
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
        let cats: Vec<Value> = graph
            .categories
            .values()
            .map(|c| {
                json!({
                    "name": c.name,
                    "index": c.index,
                    "states": c.states,
                })
            })
            .collect();
        let pdfs: Vec<Value> = graph
            .pdfs
            .iter()
            .map(|(name, def)| json!({ "name": name, "kind": pdf_kind_tag(def) }))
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
            .map(|(name, items)| json!({ "name": name, "num_vars": items.len() }))
            .collect();
        let payload = json!({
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
            "variables": vars,
            "categories": cats,
            "pdfs": pdfs,
            "functions": graph.functions.keys().collect::<Vec<_>>(),
            "formulas": graph.formulas.keys().collect::<Vec<_>>(),
            "datasets": datasets,
            "data_hists": data_hists,
            "snapshots": snapshots,
            "exported_hs3": exported_hs3,
            "warnings": compile_warnings,
            "summary": summary_text,
        });
        let text = serde_json::to_string_pretty(&payload).map_err(|e| e.to_string())?;
        println!("{text}");
    } else {
        print!("{summary_text}");
        if let Err(err) = validation {
            eprintln!("warning: workspace validation note: {err}");
        }
        for w in &compile_warnings {
            eprintln!("warning: {w}");
        }
        if let Some(out) = exported_hs3 {
            println!("wrote HS3 v0.2 JSON to {out}");
        }
    }
    Ok(0)
}

/// `hep-combine parametric-fit <FILE> [--ws NAME] [--data NAME] [--pois LIST] [--fix p=v] [--r-min X] [--r-max X] [--mass M] [--snapshot NAME] [--sumw2] [--asymptotic-error] [--strategy auto|exhaustive|coord|bnb] [--json OUT] [--plot OUT] [--channel CH] [--bins N] [--log-y]`
fn parametric_fit_cmd(args: &Args) -> Result<u8, String> {
    let path = Path::new(args.card());
    let pois_opt = if !args.all("--pois").is_empty() {
        Some(split_csv_options(&args.all("--pois"))?)
    } else {
        None
    };
    let mass_opt = match args.get("--mass") {
        Some(_) => Some(args.number("--mass", 125.0f64)?),
        None => None,
    };
    let compile_opts = hep_combine::workspace::CompileOptions {
        pdf_name: None,
        data_name: args.get("--data").map(String::from),
        pois: pois_opt,
        mass: mass_opt,
        apply_snapshot: args.get("--snapshot").map(String::from),
    };
    let mut compiled = hep_combine::workspace::load_and_compile(
        path,
        args.get("--ws"),
        &compile_opts,
        &hep_combine::print,
    )?;
    let mut all_warnings = collect_and_surface_compile_warnings(&compiled);
    hep_combine::combine_cli::ensure_primary_poi(&mut compiled.model);
    let mut dm = hep_combine::discrete::DiscreteModel::from_compiled(&compiled)?;

    if args.get("--r-min").is_some() || args.get("--r-max").is_some() {
        let poi_idx = dm.base.primary_poi()?;
        let lo = match args.get("--r-min") {
            Some(_) => args.number("--r-min", 0.0f64)?,
            None => dm.base.bounds[poi_idx].0,
        };
        let hi = match args.get("--r-max") {
            Some(_) => args.number("--r-max", f64::INFINITY)?,
            None => dm.base.bounds[poi_idx].1,
        };
        if lo.is_nan() || hi.is_nan() || lo > hi {
            return Err(format!("invalid POI bounds [{lo}, {hi}]"));
        }
        dm.base.bounds[poi_idx] = (lo, hi);
        dm.base.initial[poi_idx] = dm.base.initial[poi_idx].clamp(lo, hi);
    }

    let fixed_cont = parse_wave3_fixes(&mut dm, &args.all("--fix"))?;
    let strategy = parse_envelope_strategy(args.get("--strategy").unwrap_or("auto"))?;
    let sumw2 = args.flag("--sumw2");
    let asymptotic_error = args.flag("--asymptotic-error");
    let fit_opts = hep_combine::parametric::ParametricFitOptions {
        sumw2_error: sumw2,
        asymptotic_error,
        ..hep_combine::parametric::ParametricFitOptions::default()
    };

    let floating_discrete = hep_combine::combine_cli::has_floating_discrete(&dm);
    let (res, discrete_info, plot_model, discrete_warnings) = if floating_discrete {
        let dres = hep_combine::discrete::fit_discrete_with(
            &dm,
            &fixed_cont,
            None,
            &fit_opts,
            strategy,
            &hep_combine::print,
        )?;
        let (mat, _, _) = dm.materialize(&dres.best_combo)?;
        let combo_desc: Vec<String> = dm
            .slots
            .iter()
            .zip(&dres.best_combo)
            .zip(&dres.best_labels)
            .map(|((slot, &idx), lbl)| format!("{} = {idx} ({lbl})", slot.index_name))
            .collect();
        println!(
            "\ndiscrete winner: {}  (penalized NLL = {}, raw NLL = {}, penalty = {}, evaluated = {})",
            combo_desc.join(", "),
            hep_combine::pyfmt::g(dres.penalized_nll, 8),
            hep_combine::pyfmt::g(dres.raw_nll, 8),
            hep_combine::pyfmt::g(dres.penalty, 4),
            dres.candidates_evaluated
        );
        let bma_json: Vec<Value> = dres
            .bma_weights
            .iter()
            .map(|(c, w)| json!({ "combo": c, "label": dm.combo_label(c), "weight": w }))
            .collect();
        let info = json!({
            "best_combo": dres.best_combo,
            "best_labels": dres.best_labels,
            "penalized_nll": dres.penalized_nll,
            "raw_nll": dres.raw_nll,
            "penalty": dres.penalty,
            "candidates_evaluated": dres.candidates_evaluated,
            "bma_weights": bma_json,
        });
        (dres.best_fit, Some(info), mat, dres.warnings)
    } else {
        let mat = hep_combine::combine_cli::materialize_locked(&dm)?;
        let fres = hep_combine::parametric::fit_parametric_with(
            &mat,
            &fixed_cont,
            None,
            &fit_opts,
            &hep_combine::print,
        )?;
        let info = if !dm.slots.is_empty() {
            let combo = dm.default_combo();
            let labels = dm.combo_names(&combo);
            let penalty = dm.penalty(&combo).unwrap_or(0.0);
            println!(
                "\nlocked discrete PDF: {}  (penalty = {})",
                labels.join(" / "),
                hep_combine::pyfmt::g(penalty, 4)
            );
            Some(json!({
                "best_combo": combo,
                "best_labels": labels,
                "penalized_nll": fres.nll + penalty,
                "raw_nll": fres.nll,
                "penalty": penalty,
                "candidates_evaluated": 1,
                "locked": true,
            }))
        } else {
            None
        };
        (fres, info, mat, Vec::new())
    };

    for w in discrete_warnings.iter().chain(res.warnings.iter()) {
        if !all_warnings.contains(w) {
            eprintln!("warning: {w}");
            all_warnings.push(w.clone());
        }
    }

    println!("\nparameters:\n{}", res.table(None));
    if asymptotic_error {
        println!("(covariance: Huber-White / Langenbruch AsymptoticError sandwich H^-1 J H^-1)");
    } else if sumw2 {
        println!("(covariance: RooFit SumW2Error sandwich)");
    }

    if let Some(json_out) = args.get("--json") {
        let mut parameters = Map::new();
        for (i, name) in res.names.iter().enumerate() {
            parameters.insert(
                name.clone(),
                json!({ "value": res.values[i], "error": res.errors[i] }),
            );
        }
        let n = res.names.len();
        let covariance: Vec<Vec<f64>> = (0..n)
            .map(|r| (0..n).map(|c| res.covariance[(r, c)]).collect())
            .collect();
        let fixed_map: Map<String, Value> = fixed_cont
            .iter()
            .map(|(k, v)| (k.clone(), json!(v)))
            .collect();
        let mut payload = json!({
            "file": args.card(),
            "converged": res.converged,
            "message": res.message,
            "nll": res.nll,
            "edm": res.edm,
            "sumw2": sumw2,
            "asymptotic_error": asymptotic_error,
            "warnings": all_warnings,
            "fixed": fixed_map,
            "parameters": parameters,
            "covariance": covariance,
        });
        if let (Some(obj), Some(d_info)) = (payload.as_object_mut(), discrete_info) {
            obj.insert("discrete".into(), d_info);
        }
        write_json(Path::new(json_out), &payload)?;
        println!("wrote {json_out}");
    }

    if let Some(plot_out) = args.get("--plot") {
        #[cfg(feature = "plots")]
        {
            let ch_idx = if let Some(ch_spec) = args.get("--channel") {
                if let Some(pos) = plot_model.channels.iter().position(|c| c.name() == ch_spec) {
                    pos
                } else if let Ok(idx) = ch_spec.parse::<usize>() {
                    if idx < plot_model.channels.len() {
                        idx
                    } else {
                        return Err(format!(
                            "--channel: index {idx} out of range ({} channels)",
                            plot_model.channels.len()
                        ));
                    }
                } else {
                    let avail: Vec<&str> = plot_model.channels.iter().map(|c| c.name()).collect();
                    return Err(format!(
                        "--channel: unknown channel '{ch_spec}' (available: {})",
                        avail.join(", ")
                    ));
                }
            } else {
                plot_model
                    .channels
                    .iter()
                    .position(|c| {
                        !matches!(
                            c,
                            hep_combine::parametric::ParametricChannel::BinnedTemplate { .. }
                        )
                    })
                    .unwrap_or(0)
            };
            let n_bins: usize = args.number("--bins", 40usize)?;
            if n_bins == 0 {
                return Err("--bins must be >= 1".into());
            }
            let x_label = match &plot_model.channels[ch_idx] {
                hep_combine::parametric::ParametricChannel::Unbinned { observables, .. } => {
                    observables.first().cloned().unwrap_or_else(|| "x".into())
                }
                hep_combine::parametric::ParametricChannel::BinnedParametric {
                    observable, ..
                } => observable.clone(),
                hep_combine::parametric::ParametricChannel::BinnedTemplate { .. } => {
                    return Err(format!(
                        "parametric-fit --plot: channel '{}' is a BinnedTemplate channel",
                        plot_model.channels[ch_idx].name()
                    ));
                }
            };
            // Optional B-only overlay when a POI is present and not already fixed.
            let bonly_point = plot_model.primary_poi_name().ok().and_then(|poi_name| {
                if fixed_cont.iter().any(|(n, _)| n == poi_name) {
                    return None;
                }
                let mut b_fixed = fixed_cont.clone();
                b_fixed.push((poi_name.to_string(), 0.0));
                let fast = hep_combine::parametric::ParametricFitOptions {
                    compute_covariance: false,
                    ..hep_combine::parametric::ParametricFitOptions::default()
                };
                hep_combine::parametric::fit_parametric_with(
                    &plot_model,
                    &b_fixed,
                    Some(&res.point),
                    &fast,
                    &hep_combine::quiet,
                )
                .ok()
                .filter(|r| r.nll.is_finite())
                .map(|r| r.point)
            });
            let plot_opts = hep_combine::plots::ParametricPlotOptions {
                title: Some(format!("Channel: {}", plot_model.channels[ch_idx].name())),
                x_label,
                n_bins,
                log_y: args.flag("--log-y"),
                ..hep_combine::plots::ParametricPlotOptions::default()
            };
            hep_combine::plots::plot_parametric_fit(
                &plot_model,
                ch_idx,
                &res.point,
                bonly_point.as_deref(),
                Path::new(plot_out),
                &plot_opts,
            )?;
            println!("wrote {plot_out}");
        }
        #[cfg(not(feature = "plots"))]
        {
            let _ = (&plot_model, plot_out);
            return Err(
                "parametric-fit --plot: hep-combine was built without the plots feature".into(),
            );
        }
    }

    Ok(if res.converged { 0 } else { EXIT_FIT_FAILED })
}

/// `hep-combine envelope-scan <FILE> [--ws NAME] [--data NAME] [--poi NAME] [--min LO] [--max HI] [--points N] [--strategy auto|exhaustive|coord|bnb] [--fix p=v] [--stat-only] [--mass M] [--json OUT] [--plot OUT]`
fn envelope_scan_cmd(args: &Args) -> Result<u8, String> {
    let path = Path::new(args.card());
    let mass_opt = match args.get("--mass") {
        Some(_) => Some(args.number("--mass", 125.0f64)?),
        None => None,
    };
    let compile_opts = hep_combine::workspace::CompileOptions {
        pdf_name: None,
        data_name: args.get("--data").map(String::from),
        pois: args.get("--poi").map(|p| vec![p.to_string()]),
        mass: mass_opt,
        apply_snapshot: None,
    };
    let mut compiled = hep_combine::workspace::load_and_compile(
        path,
        args.get("--ws"),
        &compile_opts,
        &hep_combine::print,
    )?;
    let compile_warnings = collect_and_surface_compile_warnings(&compiled);
    hep_combine::combine_cli::ensure_primary_poi(&mut compiled.model);
    let mut dm = hep_combine::discrete::DiscreteModel::from_compiled(&compiled)?;

    let mut fixed_cont = parse_wave3_fixes(&mut dm, &args.all("--fix"))?;
    if args.flag("--stat-only") {
        for (name, val) in dm.freeze_constrained_nuisances_keeping_discrete() {
            if !fixed_cont.iter().any(|(n, _)| n == &name) {
                fixed_cont.push((name, val));
            }
        }
    }
    let strategy = parse_envelope_strategy(args.get("--strategy").unwrap_or("auto"))?;
    let poi_name = match args.get("--poi") {
        Some(p) => p.to_string(),
        None => dm.base.primary_poi_name()?.to_string(),
    };
    let poi_idx = dm
        .base
        .index(&poi_name)
        .ok_or_else(|| format!("envelope-scan: unknown POI '{poi_name}'"))?;

    let points: usize = args.number("--points", 41usize)?;
    if points < 2 {
        return Err(format!(
            "envelope-scan: --points must be at least 2, got {points}"
        ));
    }

    let req_min = match args.get("--min") {
        Some(_) => Some(args.number("--min", 0.0f64)?),
        None => None,
    };
    let req_max = match args.get("--max") {
        Some(_) => Some(args.number("--max", 1.0f64)?),
        None => None,
    };
    if let Some(lo) = req_min {
        if lo < dm.base.bounds[poi_idx].0 {
            dm.base.bounds[poi_idx].0 = lo;
        }
    }
    if let Some(hi) = req_max {
        if hi > dm.base.bounds[poi_idx].1 {
            dm.base.bounds[poi_idx].1 = hi;
        }
    }

    let (lo, hi) = match (req_min, req_max) {
        (Some(a), Some(b)) => (a, b),
        (opt_a, opt_b) => {
            let init = hep_combine::discrete::fit_discrete(
                &dm,
                &fixed_cont,
                strategy,
                &hep_combine::quiet,
            )?;
            let best_val = init.best_fit.point[poi_idx];
            let sigma = init
                .best_fit
                .names
                .iter()
                .position(|n| n == &poi_name)
                .map(|i| init.best_fit.errors[i])
                .filter(|e| e.is_finite() && *e > 1e-4)
                .unwrap_or_else(|| best_val.abs().max(1.0) * 0.5);
            let (b_lo, b_hi) = dm.base.bounds[poi_idx];
            let a = opt_a.unwrap_or_else(|| {
                let est = best_val - 3.0 * sigma;
                if b_lo.is_finite() {
                    est.max(b_lo)
                } else {
                    est
                }
            });
            let b = opt_b.unwrap_or_else(|| {
                let est = (best_val + 3.0 * sigma).max(a + 1.0);
                if b_hi.is_finite() {
                    est.min(b_hi)
                } else {
                    est
                }
            });
            (a, b)
        }
    };
    if !(lo.is_finite() && hi.is_finite() && hi > lo) {
        return Err(format!("envelope-scan: invalid range [{lo}, {hi}]"));
    }

    let xs: Vec<f64> = (0..points)
        .map(|i| lo + (hi - lo) * (i as f64) / ((points - 1) as f64))
        .collect();
    let scan = hep_combine::discrete::profile_envelope_1d(
        &dm,
        &poi_name,
        &xs,
        &fixed_cont,
        strategy,
        &hep_combine::print,
    )?;

    let best_poi = scan.best_fit.best_fit.point[poi_idx];
    println!(
        "\nEnvelope scan on {poi_name} ({} points in [{}, {}]):",
        scan.points.len(),
        hep_combine::pyfmt::g(lo, 5),
        hep_combine::pyfmt::g(hi, 5)
    );
    println!(
        "  best fit {poi_name} = {}  (winner: [{}], pen_nll = {}, penalty = {})",
        hep_combine::pyfmt::g(best_poi, 6),
        scan.best_fit.best_labels.join(" / "),
        hep_combine::pyfmt::g(scan.best_fit.penalized_nll, 8),
        hep_combine::pyfmt::g(scan.best_fit.penalty, 4)
    );
    if let Some((a68, b68)) = scan.interval_68 {
        println!(
            "  68% CL interval : [{}, {}]  (-{}/+{})",
            hep_combine::pyfmt::g(a68, 6),
            hep_combine::pyfmt::g(b68, 6),
            hep_combine::pyfmt::g((best_poi - a68).max(0.0), 5),
            hep_combine::pyfmt::g((b68 - best_poi).max(0.0), 5),
        );
    }
    if let Some((a95, b95)) = scan.interval_95 {
        println!(
            "  95% CL interval : [{}, {}]  (-{}/+{})",
            hep_combine::pyfmt::g(a95, 6),
            hep_combine::pyfmt::g(b95, 6),
            hep_combine::pyfmt::g((best_poi - a95).max(0.0), 5),
            hep_combine::pyfmt::g((b95 - best_poi).max(0.0), 5),
        );
    }
    if scan.switching_points.is_empty() {
        println!("  switching points: none");
    } else {
        println!("  switching points ({}):", scan.switching_points.len());
        for (x_sw, left, right) in &scan.switching_points {
            println!(
                "    {poi_name} = {}: [{}] -> [{}]",
                hep_combine::pyfmt::g(*x_sw, 6),
                dm.combo_label(left),
                dm.combo_label(right)
            );
        }
    }

    if let Some(json_out) = args.get("--json") {
        let out_path = Path::new(json_out);
        if let Some(parent) = out_path.parent().filter(|p| !p.as_os_str().is_empty()) {
            std::fs::create_dir_all(parent).map_err(|e| format!("{}: {e}", parent.display()))?;
        }
        let merged = merge_json_warnings(scan.to_json(), &compile_warnings)?;
        std::fs::write(out_path, merged + "\n").map_err(|e| format!("{json_out}: {e}"))?;
        println!("wrote {json_out}");
    }

    if let Some(plot_out) = args.get("--plot") {
        #[cfg(feature = "plots")]
        {
            let popts = hep_combine::plots::EnvelopePlotOptions::default();
            hep_combine::plots::plot_envelope_scan(&scan, Path::new(plot_out), &popts)?;
            println!("wrote {plot_out}");
        }
        #[cfg(not(feature = "plots"))]
        {
            let _ = plot_out;
            return Err(
                "envelope-scan --plot: hep-combine was built without the plots feature".into(),
            );
        }
    }
    Ok(0)
}

/// Parse `--truth LIST` entries into discrete combinations (`Vec<Vec<usize>>`).
/// Supports candidate indices (`0,1`), candidate names (`bkg_exp,bkg_pow`), and multi-slot
/// colon/slash-separated tuples (`0:1,1:0` or `bkg_exp/bkg_pow`).
fn parse_truth_combos(
    dm: &hep_combine::discrete::DiscreteModel,
    raw_items: &[&str],
) -> Result<Vec<Vec<usize>>, String> {
    let tokens = split_csv_options(raw_items)?;
    if tokens.is_empty() {
        return Ok(Vec::new());
    }
    let n_slots = dm.slots.len();
    if n_slots == 0 {
        return Err("--truth: workspace contains no RooMultiPdf discrete slots".into());
    }
    let resolve_slot = |s_idx: usize, tok: &str| -> Result<usize, String> {
        let slot = &dm.slots[s_idx];
        if let Ok(idx) = tok.parse::<usize>() {
            if idx < slot.candidates.len() {
                return Ok(idx);
            }
            return Err(format!(
                "--truth: index {idx} out of range for '{}' (0..{})",
                slot.index_name,
                slot.candidates.len()
            ));
        }
        slot.candidates
            .iter()
            .position(|c| c.name == tok)
            .ok_or_else(|| {
                let avail: Vec<String> = slot
                    .candidates
                    .iter()
                    .enumerate()
                    .map(|(i, c)| format!("{i}:{}", c.name))
                    .collect();
                format!(
                    "--truth: unknown candidate '{tok}' for '{}' (available: {})",
                    slot.index_name,
                    avail.join(", ")
                )
            })
    };

    let mut out = Vec::with_capacity(tokens.len());
    for tok in tokens {
        let combo = if n_slots == 1 {
            vec![resolve_slot(0, &tok)?]
        } else {
            let sep = if tok.contains(':') { ':' } else { '/' };
            let parts: Vec<&str> = tok.split(sep).map(str::trim).collect();
            if parts.len() != n_slots {
                return Err(format!(
                    "--truth '{tok}': expected {n_slots} slot entries separated by ':' or '/'"
                ));
            }
            parts
                .iter()
                .enumerate()
                .map(|(s, p)| resolve_slot(s, p))
                .collect::<Result<Vec<_>, _>>()?
        };
        if !out.contains(&combo) {
            out.push(combo);
        }
    }
    Ok(out)
}

/// `hep-combine bias-study <FILE> [--ws NAME] [--data NAME] [--poi NAME] [--toys N] [--inject 0,1] [--truth LIST] [--fit-fixed] [--fix p=v] [--strategy auto|exhaustive|coord|bnb] [--seed S] [--threshold 0.14] [--mass M] [--json OUT] [--plot OUT]`
fn bias_study_cmd(args: &Args) -> Result<u8, String> {
    let path = Path::new(args.card());
    let mass_opt = match args.get("--mass") {
        Some(_) => Some(args.number("--mass", 125.0f64)?),
        None => None,
    };
    let compile_opts = hep_combine::workspace::CompileOptions {
        pdf_name: None,
        data_name: args.get("--data").map(String::from),
        pois: args.get("--poi").map(|p| vec![p.to_string()]),
        mass: mass_opt,
        apply_snapshot: None,
    };
    let mut compiled = hep_combine::workspace::load_and_compile(
        path,
        args.get("--ws"),
        &compile_opts,
        &hep_combine::print,
    )?;
    let compile_warnings = collect_and_surface_compile_warnings(&compiled);
    hep_combine::combine_cli::ensure_primary_poi(&mut compiled.model);
    let mut dm = hep_combine::discrete::DiscreteModel::from_compiled(&compiled)?;

    // Apply optional `--fix` (locking discrete indices or marking continuous params constant).
    let fixed_cont = parse_wave3_fixes(&mut dm, &args.all("--fix"))?;
    for (name, val) in fixed_cont {
        if let Some(idx) = dm.base.index(&name) {
            dm.base.initial[idx] = val;
            if !dm.base.constant.contains(&idx) {
                dm.base.constant.push(idx);
            }
        }
    }

    let n_toys: usize = args.number("--toys", 200usize)?;
    if n_toys == 0 {
        return Err("bias-study: --toys must be >= 1".into());
    }
    let injected_signals = match args.get("--inject") {
        Some(raw) => parse_csv_f64("--inject", raw)?,
        None => vec![0.0, 1.0],
    };
    let truth_combos = parse_truth_combos(&dm, &args.all("--truth"))?;
    let strategy = parse_envelope_strategy(args.get("--strategy").unwrap_or("auto"))?;
    let seed: u64 = args.number("--seed", 42u64)?;
    let pull_threshold: f64 = args.number("--threshold", 0.14f64)?;

    let cfg = hep_combine::discrete::BiasStudyConfig::default()
        .with_truth_combos(truth_combos)
        .with_fit_fixed_combos(args.flag("--fit-fixed"))
        .with_injected_signals(injected_signals)
        .with_n_toys(n_toys)
        .with_seed(seed)
        .with_strategy(strategy)
        .with_pull_threshold(pull_threshold);
    let result = hep_combine::discrete::run_bias_study(&dm, &cfg, &hep_combine::print)?;
    println!("\n{}", result.summary_table());

    if let Some(json_out) = args.get("--json") {
        let out_path = Path::new(json_out);
        if let Some(parent) = out_path.parent().filter(|p| !p.as_os_str().is_empty()) {
            std::fs::create_dir_all(parent).map_err(|e| format!("{}: {e}", parent.display()))?;
        }
        let merged = merge_json_warnings(result.to_json(), &compile_warnings)?;
        std::fs::write(out_path, merged + "\n").map_err(|e| format!("{json_out}: {e}"))?;
        println!("wrote {json_out}");
    }

    if let Some(plot_out) = args.get("--plot") {
        #[cfg(feature = "plots")]
        {
            let popts = hep_combine::plots::BiasPlotOptions::default();
            hep_combine::plots::plot_bias_study(&result, Path::new(plot_out), &popts)?;
            println!("wrote {plot_out}");
        }
        #[cfg(not(feature = "plots"))]
        {
            let _ = plot_out;
            return Err(
                "bias-study --plot: hep-combine was built without the plots feature".into(),
            );
        }
    }

    Ok(0)
}

// ============================================================================
// Wave 4 Flagship Native Commands (G3.02-G3.07, G4.01-G4.05)
// ============================================================================

/// Ensure parent directories exist and write a pretty JSON payload.
fn write_json_with_dirs(path: &Path, value: &Value) -> Result<(), String> {
    if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
        std::fs::create_dir_all(parent).map_err(|e| format!("{}: {e}", parent.display()))?;
    }
    write_json(path, value)
}

/// Ensure parent directories exist and write raw UTF-8 text.
fn write_text_with_dirs(path: &Path, text: &str) -> Result<(), String> {
    if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
        std::fs::create_dir_all(parent).map_err(|e| format!("{}: {e}", parent.display()))?;
    }
    std::fs::write(path, text).map_err(|e| format!("{}: {e}", path.display()))
}

/// Lexically normalize a path (removing `.` and collapsing `a/..` segments without touching disk).
fn normalize_rel_path(path: &Path) -> std::path::PathBuf {
    use std::path::{Component, PathBuf};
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
fn relative_path_to(target: &Path, base_dir: &Path) -> std::path::PathBuf {
    use std::path::{Component, PathBuf};
    let (t_abs, b_abs) = match (target.is_absolute(), base_dir.is_absolute()) {
        (true, true) | (false, false) => (normalize_rel_path(target), normalize_rel_path(base_dir)),
        (true, false) => {
            let cwd = std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."));
            (
                normalize_rel_path(target),
                normalize_rel_path(&cwd.join(base_dir)),
            )
        }
        (false, true) => {
            let cwd = std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."));
            (
                normalize_rel_path(&cwd.join(target)),
                normalize_rel_path(base_dir),
            )
        }
    };
    let t_comps: Vec<Component<'_>> = t_abs.components().collect();
    let b_comps: Vec<Component<'_>> = b_abs.components().collect();
    if t_comps.first() != b_comps.first()
        && matches!(
            t_comps.first(),
            Some(Component::RootDir | Component::Prefix(_))
        )
    {
        return t_abs;
    }
    let mut common = 0;
    while common < t_comps.len() && common < b_comps.len() && t_comps[common] == b_comps[common] {
        common += 1;
    }
    let mut rel = PathBuf::new();
    for comp in &b_comps[common..] {
        if matches!(comp, Component::Normal(_)) {
            rel.push("..");
        } else if matches!(comp, Component::ParentDir) {
            return t_abs;
        }
    }
    for comp in &t_comps[common..] {
        rel.push(comp.as_os_str());
    }
    if rel.as_os_str().is_empty() {
        PathBuf::from(".")
    } else {
        rel
    }
}

/// Rebase relative `shapes` file paths in `card` from `card.path`'s directory to `out_file`'s directory (`EXT-34`).
fn rebase_datacard_shapes_for_out(card: &mut hep_combine::Datacard, out_file: &Path) {
    let out_dir = out_file
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    let card_dir = Path::new(&card.path)
        .parent()
        .unwrap_or_else(|| Path::new(""));
    for s in &mut card.shapes {
        if s.file == "FAKE" || Path::new(&s.file).is_absolute() {
            continue;
        }
        let joined = if card_dir.as_os_str().is_empty() || card_dir == Path::new(".") {
            normalize_rel_path(Path::new(&s.file))
        } else {
            normalize_rel_path(&card_dir.join(&s.file))
        };
        s.file = relative_path_to(&joined, out_dir)
            .to_string_lossy()
            .replace('\\', "/");
    }
}

/// Detect binned JSON (`pyhf` or HS3 `v0.2`) and refuse invalid `.json`/`.hs3` files directly
/// rather than letting them fall through to the text datacard parser (`EXT-37`).
fn detect_or_error_binned_json(
    p: &Path,
) -> Result<Option<hep_combine::combine_cli::BinnedJsonKind>, String> {
    if let Some(kind) = hep_combine::combine_cli::detect_binned_json(p) {
        return Ok(Some(kind));
    }
    let s = p.to_string_lossy();
    let is_json_ext = !s.ends_with(".snapshot.json")
        && p.extension()
            .and_then(|e| e.to_str())
            .is_some_and(|e| matches!(e.to_ascii_lowercase().as_str(), "json" | "hs3"));
    if !is_json_ext {
        return Ok(None);
    }
    let text = std::fs::read_to_string(p).map_err(|e| format!("{}: {e}", p.display()))?;
    let val: Value =
        serde_json::from_str(&text).map_err(|e| format!("{}: invalid JSON: {e}", p.display()))?;
    if !val.is_object() {
        return Err(format!(
            "{}: expected top-level JSON object for pyhf or HS3 v0.2 workspace",
            p.display()
        ));
    }
    Err(format!(
        "{}: unrecognized JSON workspace (expected pyhf v1.0.0 with 'channels'+'observations' or binned HS3 v0.2 with 'distributions')",
        p.display()
    ))
}

/// Load a binned [`hep_combine::Model`] and any opened ROOT shape files from a datacard `.txt`,
/// `pyhf` JSON (printing pyhf import warnings to stderr), or binned HS3 `v0.2` JSON (`CLI-15`, `PHYS-13`).
fn load_binned_model_with_shape_files(
    path: &str,
    mass: &str,
    log: &dyn Fn(&str),
) -> Result<(hep_combine::Model, Vec<PathBuf>), String> {
    let p = Path::new(path);
    match detect_or_error_binned_json(p)? {
        Some(hep_combine::combine_cli::BinnedJsonKind::Pyhf) => {
            let text = std::fs::read_to_string(p).map_err(|e| format!("{path}: {e}"))?;
            let (m, warns) = hep_combine::hs3::import_pyhf_json_with_warnings(&text)?;
            for w in &warns {
                eprintln!("warning: {w}");
            }
            Ok((m, Vec::new()))
        }
        Some(hep_combine::combine_cli::BinnedJsonKind::BinnedHs3) => {
            let text = std::fs::read_to_string(p).map_err(|e| format!("{path}: {e}"))?;
            Ok((
                hep_combine::hs3::import_model_from_hs3_json(&text)?,
                Vec::new(),
            ))
        }
        None => {
            let (_, m, shape_files) = load_datacard_with_shape_files(path, mass, log)?;
            Ok((m, shape_files))
        }
    }
}

/// Load a binned [`hep_combine::Model`] from a datacard `.txt`, `pyhf` JSON, or binned HS3 `v0.2` JSON.
fn load_binned_model(
    path: &str,
    mass: &str,
    log: &dyn Fn(&str),
) -> Result<hep_combine::Model, String> {
    load_binned_model_with_shape_files(path, mass, log).map(|(m, _)| m)
}

/// Parse a native GoF non-saturated algorithm (`ks` / `ad` and full names).
fn parse_native_gof_algo(raw: &str) -> Result<hep_combine::gof_extra::GofAlgorithm, String> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "ks" | "kolmogorov" | "kolmogorovsmirnov" | "kolmogorov-smirnov" | "kolmogorov_smirnov" => {
            Ok(hep_combine::gof_extra::GofAlgorithm::KolmogorovSmirnov)
        }
        "ad" | "anderson" | "andersondarling" | "anderson-darling" | "anderson_darling" => {
            Ok(hep_combine::gof_extra::GofAlgorithm::AndersonDarling)
        }
        other => Err(format!(
            "gof --algo '{other}': expected saturated, ks, or ad"
        )),
    }
}

/// Parse nuisance group definitions from a TOML file (`[[group]]` array, `[groups]` table,
/// or top-level `name = [patterns...]`), expanding glob patterns against `model.names` and
/// Barlow–Beeston-lite `prop_bin*` parameter names, and merge into `model.groups`.
fn load_nuisance_groups_toml(path: &str, model: &mut hep_combine::Model) -> Result<(), String> {
    let text = std::fs::read_to_string(path).map_err(|e| format!("{path}: {e}"))?;
    let table: toml::Table = text.parse().map_err(|e| format!("{path}: {e}"))?;

    let mut all_candidates: Vec<String> = model.names.clone();
    for b in 0..model.bins.len() {
        if model.bb[b] {
            if let Some(bb_name) = model.bb_names.get(b) {
                if !bb_name.is_empty() && !all_candidates.contains(bb_name) {
                    all_candidates.push(bb_name.clone());
                }
            }
        }
    }
    for fc in &model.formula_constraints {
        if !fc.name.is_empty() && !all_candidates.contains(&fc.name) {
            all_candidates.push(fc.name.clone());
        }
    }

    let expand = |gname: &str,
                  patterns: &[String],
                  excludes: &[String]|
     -> Result<Vec<String>, String> {
        let mut out = Vec::new();
        for p in patterns {
            let is_glob = p.contains('*') || p.contains('?');
            let mut matched_any = false;
            for cand in &all_candidates {
                if hep_combine::datacard::matches(p, cand) {
                    matched_any = true;
                    let exc = excludes
                        .iter()
                        .any(|e| hep_combine::datacard::matches(e, cand));
                    if !exc && !out.contains(cand) {
                        out.push(cand.clone());
                    }
                }
            }
            if !matched_any {
                if !is_glob {
                    return Err(format!(
                        "{path}: group '{gname}' references unknown parameter '{p}'"
                    ));
                }
                eprintln!("warning: {path}: group '{gname}' pattern '{p}' matched 0 parameters");
            }
        }
        if out.is_empty() {
            return Err(format!("{path}: group '{gname}' matched 0 parameters"));
        }
        Ok(out)
    };

    let mut parsed: Vec<(String, Vec<String>)> = Vec::new();
    if let Some(list) = table.get("group").and_then(|v| v.as_array()) {
        for entry in list {
            let name = entry
                .get("name")
                .and_then(|v| v.as_str())
                .ok_or_else(|| format!("{path}: [[group]] entry missing 'name'"))?;
            let read_arr = |keys: &[&str]| -> Vec<String> {
                keys.iter()
                    .find_map(|k| entry.get(*k))
                    .and_then(|v| v.as_array())
                    .map(|a| {
                        a.iter()
                            .filter_map(|x| x.as_str().map(String::from))
                            .collect()
                    })
                    .unwrap_or_default()
            };
            let include = read_arr(&["members", "nuisances", "params", "include"]);
            let exclude = read_arr(&["exclude"]);
            parsed.push((name.to_string(), expand(name, &include, &exclude)?));
        }
    } else if let Some(sub) = table.get("groups").and_then(|v| v.as_table()) {
        for (gname, val) in sub {
            let arr = val
                .as_array()
                .ok_or_else(|| format!("{path}: groups.{gname} must be an array of strings"))?;
            let patterns: Vec<String> = arr
                .iter()
                .filter_map(|x| x.as_str().map(String::from))
                .collect();
            parsed.push((gname.clone(), expand(gname, &patterns, &[])?));
        }
    } else {
        for (gname, val) in &table {
            if let Some(arr) = val.as_array() {
                let patterns: Vec<String> = arr
                    .iter()
                    .filter_map(|x| x.as_str().map(String::from))
                    .collect();
                parsed.push((gname.clone(), expand(gname, &patterns, &[])?));
            }
        }
    }

    for (gname, members) in parsed {
        let groups = &mut model.structure_mut().groups;
        if let Some(existing) = groups.iter_mut().find(|(n, _)| *n == gname) {
            existing.1 = members;
        } else {
            groups.push((gname, members));
        }
    }
    Ok(())
}

/// `hep-combine krylov-fit <card> [--fix p=v] [--tol T] [--max-iter N] [--r-min X] [--r-max X] [--abcd-spec FILE] [--unfold-pois LIST] [--mass M] [--json OUT]`
fn krylov_fit_cmd(args: &Args) -> Result<u8, String> {
    let mut model = load_binned_model(args.card(), args.mass(), &hep_combine::print)?;
    apply_native_physics_and_masks(&mut model, args)?;
    apply_native_poi_bounds(&mut model, args)?;
    let mut fixed = Vec::new();
    for item in args.all("--fix") {
        let (n, v) = item
            .split_once('=')
            .ok_or_else(|| format!("--fix wants name=value, got {item}"))?;
        let v: f64 = v
            .parse()
            .map_err(|_| format!("--fix {n}: not a number: {v}"))?;
        fixed.push((n.to_string(), v));
    }
    let tol: f64 = args.number("--tol", 1e-6f64)?;
    let max_outer_iter: usize = args.number("--max-iter", 100usize)?;
    let opts = hep_combine::krylov::KrylovOptions {
        tolerance: tol,
        max_outer_iter,
        ..hep_combine::krylov::KrylovOptions::default()
    };
    let res = hep_combine::krylov::fit_krylov(&model, &fixed, None, &opts, &hep_combine::print)?;
    println!(
        "\nKrylov TRON Newton-CG fit: {} (NLL = {}, EDM = {}, |g_proj| = {}, iters = {}, HVPs = {}, {:.3}s)",
        if res.converged { "converged" } else { "not converged" },
        hep_combine::pyfmt::g(res.nll, 8),
        hep_combine::pyfmt::g(res.edm, 4),
        hep_combine::pyfmt::g(res.grad_norm, 4),
        res.outer_iters,
        res.total_hvps,
        res.seconds,
    );
    if !res.poi_errors.is_empty() {
        println!("POIs (matrix-free PCG errors):");
        for (pname, err) in &res.poi_errors {
            let val = res.value(pname).unwrap_or_else(|| {
                model
                    .names
                    .iter()
                    .position(|n| n == pname)
                    .map_or(f64::NAN, |k| res.point[k])
            });
            println!("  {:24} {:+12.6} +/- {:.6}", pname, val, err);
        }
    }
    let show = res.names.len().min(30);
    if show > 0 {
        println!("Free parameters (showing {show} of {}):", res.names.len());
        for i in 0..show {
            println!("  {:32} {:+12.6}", res.names[i], res.values[i]);
        }
    }
    if let Some(json_out) = args.get("--json") {
        let mut params_map = Map::new();
        for (name, &val) in res.names.iter().zip(&res.values) {
            params_map.insert(name.clone(), json!(val));
        }
        let mut poi_errs = Map::new();
        for (name, err) in &res.poi_errors {
            let val = res.value(name).unwrap_or_else(|| {
                model
                    .names
                    .iter()
                    .position(|n| n == name)
                    .map_or(f64::NAN, |k| res.point[k])
            });
            poi_errs.insert(name.clone(), json!({"value": val, "error": *err}));
        }
        let fixed_map: Map<String, Value> =
            fixed.iter().map(|(n, v)| (n.clone(), json!(v))).collect();
        let payload = json!({
            "card": args.card(),
            "converged": res.converged,
            "message": res.message,
            "nll": res.nll,
            "edm": res.edm,
            "grad_norm": res.grad_norm,
            "outer_iters": res.outer_iters,
            "total_hvps": res.total_hvps,
            "seconds": res.seconds,
            "fixed": fixed_map,
            "at_bound": res.at_bound,
            "pois": poi_errs,
            "parameters": params_map,
        });
        write_json_with_dirs(Path::new(json_out), &payload)?;
        println!("wrote {json_out}");
    }
    Ok(if res.converged { 0 } else { EXIT_FIT_FAILED })
}

/// `hep-combine global-impacts <card> [--poi NAME] [--groups groups.toml] [--r-min X] [--r-max X] [--abcd-spec FILE] [--unfold-pois LIST] [--mask SPEC] [--krylov] [--mass M] [--json OUT]`
fn global_impacts_cmd(args: &Args) -> Result<u8, String> {
    let mut model = load_binned_model(args.card(), args.mass(), &hep_combine::print)?;
    apply_native_physics_and_masks(&mut model, args)?;
    if let Some(groups_file) = args.get("--groups") {
        load_nuisance_groups_toml(groups_file, &mut model)?;
    }
    let poi = args
        .get("--poi")
        .map(String::from)
        .unwrap_or_else(|| model.poi.clone());
    // Apply optional `--r-min` / `--r-max` bounds onto the requested POI (`EXT-24`).
    let r_min = match args.get("--r-min") {
        Some(_) => Some(args.number("--r-min", 0.0f64)?),
        None => None,
    };
    let r_max = match args.get("--r-max") {
        Some(_) => Some(args.number("--r-max", f64::INFINITY)?),
        None => None,
    };
    if r_min.is_some() || r_max.is_some() {
        let poi_idx = model
            .names
            .iter()
            .position(|n| n == &poi)
            .ok_or_else(|| format!("global-impacts: unknown POI '{poi}'"))?;
        let lo = r_min.unwrap_or(model.bounds[poi_idx].0);
        let hi = r_max.unwrap_or(model.bounds[poi_idx].1);
        if lo.is_nan() || hi.is_nan() || lo > hi {
            return Err(format!("global-impacts: invalid POI bounds [{lo}, {hi}]"));
        }
        model.bounds[poi_idx] = (lo, hi);
        model.initial[poi_idx] = model.initial[poi_idx].clamp(lo, hi);
    }
    let has_masked = model.channel_mask.iter().any(|&m| m);

    let (impacts, masked_prop, poi_at_bound) = if args.flag("--krylov") {
        let kfit = hep_combine::krylov::fit_krylov(
            &model,
            &[],
            None,
            &hep_combine::krylov::KrylovOptions::default(),
            &hep_combine::print,
        )?;
        if !kfit.converged || !kfit.nll.is_finite() {
            return Err(format!(
                "global-impacts: Krylov fit did not converge ({})",
                kfit.message
            ));
        }
        let imp = hep_combine::global_impacts::global_observable_impacts_from_krylov(
            &model, &kfit, &poi,
        )?;
        let mp = if has_masked {
            let fixed: Vec<usize> = (0..model.names.len())
                .filter(|&k| {
                    !kfit.names.contains(&model.names[k]) || kfit.at_bound.contains(&model.names[k])
                })
                .collect();
            hep_combine::global_impacts::propagate_all_masked_channels(
                &model,
                &kfit.point,
                &fixed,
                None,
            )
            .ok()
        } else {
            None
        };
        let at_b = kfit.at_bound.contains(&poi);
        (imp, mp, at_b)
    } else {
        let fres = hep_combine::fit(&model, &[], None, &hep_combine::print)?;
        if !fres.converged || !fres.nll.is_finite() {
            return Err(format!(
                "global-impacts: fit did not converge ({})",
                fres.message
            ));
        }
        let imp =
            hep_combine::global_impacts::global_observable_impacts_from_fit(&model, &fres, &poi)?;
        let mp = if has_masked {
            let fixed: Vec<usize> = (0..model.names.len())
                .filter(|&k| {
                    !fres.names.contains(&model.names[k]) || fres.at_bound.contains(&model.names[k])
                })
                .collect();
            let cov = hep_combine::diagnostics::full_covariance(&model, &fres);
            let cov_opt = cov.iter().all(|v| v.is_finite()).then_some(&cov);
            hep_combine::global_impacts::propagate_all_masked_channels(
                &model,
                &fres.point,
                &fixed,
                cov_opt,
            )
            .ok()
        } else {
            None
        };
        let at_b = fres.at_bound.contains(&poi);
        (imp, mp, at_b)
    };

    if !impacts.poi_error.is_finite() || impacts.poi_error <= 0.0 {
        return Err(format!(
            "global-impacts: requested POI '{poi}' has zero/non-finite variance ({} +/- {}); it was dropped or sits on an active bound — pass --r-min / --r-max to release the bound",
            impacts.poi_value, impacts.poi_error
        ));
    }
    if poi_at_bound {
        eprintln!(
            "warning: global-impacts: POI '{poi}' best fit ({}) sits on an active bound; pass --r-min / --r-max for an unconstrained fit",
            hep_combine::pyfmt::g(impacts.poi_value, 6)
        );
    }

    println!("\n{}", impacts.summary_table(Some(30)));
    if let Some(mp) = &masked_prop {
        println!(
            "Propagated {} masked-channel observables.",
            mp.observables.len()
        );
    }
    if let Some(json_out) = args.get("--json") {
        let mut payload = impacts.to_json();
        if let (Some(obj), Some(mp)) = (payload.as_object_mut(), &masked_prop) {
            obj.insert("masked_channels".into(), mp.to_json());
        }
        write_json_with_dirs(Path::new(json_out), &payload)?;
        println!("wrote {json_out}");
    }
    Ok(0)
}

/// `hep-combine hs3 <input> [--to-hs3 OUT] [--to-pyhf OUT] [--patch FILE] [--name NAME] [--fit] [--limits] [--mass M] [--json OUT]`
fn hs3_cmd(args: &Args) -> Result<u8, String> {
    let input = args.card();
    let input_path = Path::new(input);
    let detected = detect_or_error_binned_json(input_path)?;
    let patch_file = args.get("--patch");
    let explicit_name = args.get("--name");

    let (source_kind, model, pyhf_import_warnings) = match detected {
        Some(hep_combine::combine_cli::BinnedJsonKind::Pyhf) => {
            let base_json =
                std::fs::read_to_string(input_path).map_err(|e| format!("{input}: {e}"))?;
            let effective_json = if let Some(pf) = patch_file {
                let patch_text =
                    std::fs::read_to_string(pf).map_err(|e| format!("--patch {pf}: {e}"))?;
                let patch_val: Value = serde_json::from_str(&patch_text)
                    .map_err(|e| format!("--patch {pf}: invalid JSON: {e}"))?;
                let is_patchset = patch_val.get("patches").and_then(Value::as_array).is_some();
                if is_patchset {
                    if let Some(patch_name) = explicit_name {
                        hep_combine::hs3::apply_pyhf_patchset(&base_json, &patch_text, patch_name)?
                    } else {
                        hep_combine::hs3::apply_pyhf_patch(&base_json, &patch_text)?
                    }
                } else {
                    hep_combine::hs3::apply_pyhf_patch(&base_json, &patch_text)?
                }
            } else {
                base_json
            };
            let (m, warns) = hep_combine::hs3::import_pyhf_json_with_warnings(&effective_json)?;
            for w in &warns {
                eprintln!("warning: {w}");
            }
            ("pyhf", m, warns)
        }
        Some(hep_combine::combine_cli::BinnedJsonKind::BinnedHs3) => {
            if patch_file.is_some() {
                return Err("hs3: --patch requires a pyhf JSON workspace input".into());
            }
            let text = std::fs::read_to_string(input_path).map_err(|e| format!("{input}: {e}"))?;
            (
                "hs3",
                hep_combine::hs3::import_model_from_hs3_json(&text)?,
                Vec::new(),
            )
        }
        None => {
            if patch_file.is_some() {
                return Err("hs3: --patch requires a pyhf JSON workspace input".into());
            }
            let (_, m) = hep_combine::load(input, args.mass(), &hep_combine::print)?;
            ("datacard", m, Vec::new())
        }
    };

    let mut channels: Vec<&str> = Vec::new();
    for ch in &model.channel_of {
        if !channels.contains(&ch.as_str()) {
            channels.push(ch.as_str());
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

    if let Some(hs3_out) = args.get("--to-hs3") {
        let model_name = explicit_name.map(String::from).unwrap_or_else(|| {
            input_path
                .file_stem()
                .map(|s| s.to_string_lossy().into_owned())
                .unwrap_or_else(|| "model".into())
        });
        let hs3_json = hep_combine::hs3::export_model_to_hs3_json(&model, &model_name)?;
        write_text_with_dirs(Path::new(hs3_out), &(hs3_json + "\n"))?;
        println!("wrote {hs3_out}");
    }
    let mut pyhf_warnings: Vec<String> = pyhf_import_warnings;
    if let Some(pyhf_out) = args.get("--to-pyhf") {
        let exported = hep_combine::hs3::export_pyhf_json_with_warnings(&model)?;
        for w in &exported.warnings {
            eprintln!("warning: {w}");
            if !pyhf_warnings.contains(w) {
                pyhf_warnings.push(w.clone());
            }
        }
        write_text_with_dirs(Path::new(pyhf_out), &(exported.json + "\n"))?;
        println!("wrote {pyhf_out}");
    }

    let mut exit_code: u8 = 0;
    let mut fit_json = None;
    if args.flag("--fit") {
        let res = hep_combine::fit(&model, &[], None, &hep_combine::print)?;
        let fit_ok = res.converged && res.nll.is_finite();
        if !fit_ok {
            exit_code = EXIT_FIT_FAILED;
        }
        let poi_idx = model.primary_poi();
        let poi_val = res.point[poi_idx];
        let poi_err = res
            .names
            .iter()
            .position(|n| n == &model.poi)
            .map(|i| res.errors[i])
            .unwrap_or(0.0);
        println!(
            "\nFit ({}): {} = {} +/- {}, NLL = {}",
            if fit_ok { "converged" } else { "not converged" },
            model.poi,
            hep_combine::pyfmt::g(poi_val, 6),
            hep_combine::pyfmt::g(poi_err, 5),
            hep_combine::pyfmt::g(res.nll, 8),
        );
        fit_json = Some(json!({
            "converged": fit_ok,
            "nll": res.nll,
            "edm": res.edm,
            "poi": model.poi,
            "poi_value": poi_val,
            "poi_error": poi_err,
        }));
    }

    let mut limits_json = None;
    if args.flag("--limits") {
        let lim = hep_combine::stats::limits(&model, 0.95, false, true, &hep_combine::print)?;
        println!("\nAsymptotic CLs limits (95% CL) on {}:", model.poi);
        if let Some(obs) = lim.observed {
            println!("  Observed      : {} < {:.4}", model.poi, obs);
        }
        for ((label, _), val) in hep_combine::stats::QUANTILES.iter().zip(&lim.expected) {
            println!("  Expected {label:>5}: {} < {:.4}", model.poi, val);
        }
        limits_json = Some(lim.to_json());
    }

    if let Some(json_out) = args.get("--json") {
        let mut payload = Map::new();
        payload.insert("source_kind".into(), json!(source_kind));
        payload.insert("input".into(), json!(input));
        payload.insert("poi".into(), json!(model.poi));
        payload.insert("n_channels".into(), json!(channels.len()));
        payload.insert("n_bins".into(), json!(model.bins.len()));
        payload.insert("n_params".into(), json!(model.names.len()));
        if !pyhf_warnings.is_empty() {
            payload.insert("pyhf_warnings".into(), json!(pyhf_warnings));
            payload.insert("warnings".into(), json!(pyhf_warnings));
        }
        if let Some(fj) = fit_json {
            payload.insert("fit".into(), fj);
        }
        if let Some(lj) = limits_json {
            payload.insert("limits".into(), lj);
        }
        write_json_with_dirs(Path::new(json_out), &Value::Object(payload))?;
        println!("wrote {json_out}");
    }
    Ok(exit_code)
}

/// `hep-combine simplified <input> [--toys N] [--seed S] [--mask SPEC] [--allow-clamp] [--json OUT] [--mode sl1|sl2] [--fit] [--limits] [--significance] [--mass M]`
fn simplified_cmd(args: &Args) -> Result<u8, String> {
    let input = args.card();
    let input_path = Path::new(input);
    let is_existing_sl = input_path
        .extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("json"))
        && hep_combine::combine_cli::detect_binned_json(input_path).is_none();

    let (sl, moments_source) = if is_existing_sl {
        if !args.all("--mask").is_empty() {
            return Err(
                "simplified: --mask cannot be used when loading a pre-extracted SL JSON".into(),
            );
        }
        let text = std::fs::read_to_string(input_path).map_err(|e| format!("{input}: {e}"))?;
        let sl = hep_combine::simplified::SimplifiedLikelihood::from_json(&text)?;
        (sl, "loaded from JSON".to_string())
    } else {
        let mut model = load_binned_model(input, args.mass(), &hep_combine::print)?;
        let toys: usize = args.number("--toys", 2000usize)?;
        let seed: u64 = args.number("--seed", 12345u64)?;
        let mask_specs = args.all("--mask");
        if mask_specs.is_empty() {
            // Pre-fit moments by default (NEVER double-count observed data — `EXT-22`).
            let sl =
                hep_combine::simplified::extract_simplified_likelihood_prefit(&model, toys, seed)?;
            (sl, "pre-fit".to_string())
        } else {
            for spec in mask_specs {
                let pairs = hep_combine::transfer::parse_channel_masks(spec)?;
                hep_combine::transfer::apply_channel_masks(&mut model, &pairs)?;
            }
            let mut masked_chs: Vec<String> = Vec::new();
            let mut n_masked_bins = 0usize;
            for (b, &is_m) in model.channel_mask.iter().enumerate() {
                if is_m {
                    n_masked_bins += 1;
                    let ch = &model.channel_of[b];
                    if !masked_chs.contains(ch) {
                        masked_chs.push(ch.clone());
                    }
                }
            }
            if n_masked_bins == 0 {
                return Err(
                    "simplified --mask: no signal-region channel was masked (cannot run post-fit extraction without masking signal regions, as it would double-count observed data)"
                        .into(),
                );
            }
            if n_masked_bins == model.bins.len() {
                return Err(
                    "simplified --mask: all channels are masked (no control regions remain to fit); omit --mask for pre-fit moments"
                        .into(),
                );
            }
            let b_fit = hep_combine::fit(
                &model,
                &[(model.poi.clone(), 0.0)],
                None,
                &hep_combine::print,
            )?;
            let sl =
                hep_combine::simplified::extract_simplified_likelihood(&model, &b_fit, toys, seed)?;
            (
                sl,
                format!("control-region fit (masked SRs: {})", masked_chs.join(", ")),
            )
        }
    };

    let mode_raw = args.get("--mode").unwrap_or_else(|| {
        if sl.third_moments.is_some() {
            "sl2"
        } else {
            "sl1"
        }
    });
    let use_sl2 = match mode_raw.trim().to_ascii_lowercase().as_str() {
        "sl1" | "slv1" => false,
        "sl2" | "slv2" => true,
        other => {
            return Err(format!("simplified --mode '{other}': expected sl1 or sl2"));
        }
    };
    let mode_str = if use_sl2 { "SLv2" } else { "SLv1" };
    let obs_sum: f64 = sl.observed.iter().sum();
    let bkg_sum: f64 = sl.background.iter().sum();
    let sig_sum: f64 = sl.signal_nominal.iter().sum();
    println!(
        "SimplifiedLikelihood ({mode_str}): {} bins, sum(obs) = {}, sum(bkg) = {}, sum(sig) = {}, M3 = {}",
        sl.n_bins(),
        hep_combine::pyfmt::g(obs_sum, 6),
        hep_combine::pyfmt::g(bkg_sum, 6),
        hep_combine::pyfmt::g(sig_sum, 6),
        if sl.third_moments.is_some() { "present" } else { "none" },
    );
    println!("  moments source: {moments_source}");

    let mut fit_json = None;
    let mut limits_json = None;
    let mut sig_json = None;
    let mut sl_warnings: Vec<String> = Vec::new();
    let mut exit_code: u8 = 0;

    if use_sl2 {
        let lik = if args.flag("--allow-clamp") {
            let (l, ws) = sl.to_slv2_clamped()?;
            for w in &ws {
                eprintln!("warning: {w}");
            }
            sl_warnings = ws;
            l
        } else {
            sl.to_slv2()?
        };
        if args.flag("--fit") {
            let res = lik.fit(None)?;
            if !res.converged || !res.nll.is_finite() {
                exit_code = EXIT_FIT_FAILED;
            }
            let r_val = res.point[lik.n_nuisances()];
            let r_err = res
                .names
                .iter()
                .position(|n| n == "r")
                .map(|i| res.errors[i])
                .unwrap_or(0.0);
            println!(
                "SLv2 fit ({}): r = {} +/- {}, NLL = {}",
                if res.converged {
                    "converged"
                } else {
                    "not converged"
                },
                hep_combine::pyfmt::g(r_val, 6),
                hep_combine::pyfmt::g(r_err, 5),
                hep_combine::pyfmt::g(res.nll, 8),
            );
            fit_json = Some(json!({
                "converged": res.converged,
                "r": r_val,
                "r_err": r_err,
                "nll": res.nll,
                "edm": res.edm,
            }));
        }
        if args.flag("--limits") {
            let lim = lik.limits(0.95, false, true)?;
            println!("SLv2 asymptotic CLs limits (95% CL):");
            if let Some(obs) = lim.observed {
                println!("  Observed      : r < {obs:.4}");
            }
            for ((label, _), val) in hep_combine::stats::QUANTILES.iter().zip(&lim.expected) {
                println!("  Expected {label:>5}: r < {val:.4}");
            }
            limits_json = Some(lim.to_json());
        }
        if args.flag("--significance") {
            let s = lik.significance(false, 1.0)?;
            println!(
                "SLv2 discovery significance: Z = {}, q0 = {}, p0 = {}",
                hep_combine::pyfmt::g(s.significance, 6),
                hep_combine::pyfmt::g(s.q0, 6),
                hep_combine::pyfmt::g(s.pvalue, 6),
            );
            sig_json = Some(json!({
                "significance": s.significance,
                "q0": s.q0,
                "pvalue": s.pvalue,
                "best_r": s.best_r,
            }));
        }
    } else {
        let lik = sl.to_slv1()?;
        if args.flag("--fit") {
            let res = lik.fit(None)?;
            if !res.converged || !res.nll.is_finite() {
                exit_code = EXIT_FIT_FAILED;
            }
            let r_val = res.point[lik.n_nuisances()];
            let r_err = res
                .names
                .iter()
                .position(|n| n == "r")
                .map(|i| res.errors[i])
                .unwrap_or(0.0);
            println!(
                "SLv1 fit ({}): r = {} +/- {}, NLL = {}",
                if res.converged {
                    "converged"
                } else {
                    "not converged"
                },
                hep_combine::pyfmt::g(r_val, 6),
                hep_combine::pyfmt::g(r_err, 5),
                hep_combine::pyfmt::g(res.nll, 8),
            );
            fit_json = Some(json!({
                "converged": res.converged,
                "r": r_val,
                "r_err": r_err,
                "nll": res.nll,
                "edm": res.edm,
            }));
        }
        if args.flag("--limits") {
            let lim = lik.limits(0.95, false, true)?;
            println!("SLv1 asymptotic CLs limits (95% CL):");
            if let Some(obs) = lim.observed {
                println!("  Observed      : r < {obs:.4}");
            }
            for ((label, _), val) in hep_combine::stats::QUANTILES.iter().zip(&lim.expected) {
                println!("  Expected {label:>5}: r < {val:.4}");
            }
            limits_json = Some(lim.to_json());
        }
        if args.flag("--significance") {
            let s = lik.significance(false, 1.0)?;
            println!(
                "SLv1 discovery significance: Z = {}, q0 = {}, p0 = {}",
                hep_combine::pyfmt::g(s.significance, 6),
                hep_combine::pyfmt::g(s.q0, 6),
                hep_combine::pyfmt::g(s.pvalue, 6),
            );
            sig_json = Some(json!({
                "significance": s.significance,
                "q0": s.q0,
                "pvalue": s.pvalue,
                "best_r": s.best_r,
            }));
        }
    }

    if let Some(json_out) = args.get("--json") {
        let mut payload = sl.to_json_value();
        if let Some(obj) = payload.as_object_mut() {
            obj.insert("mode".into(), json!(mode_str));
            obj.insert("moments_source".into(), json!(moments_source));
            if !sl_warnings.is_empty() {
                obj.insert("warnings".into(), json!(sl_warnings));
            }
            if let Some(fj) = fit_json {
                obj.insert("fit".into(), fj);
            }
            if let Some(lj) = limits_json {
                obj.insert("limits".into(), lj);
            }
            if let Some(sj) = sig_json {
                obj.insert("significance".into(), sj);
            }
        }
        write_json_with_dirs(Path::new(json_out), &payload)?;
        println!("wrote {json_out}");
    }
    Ok(exit_code)
}

/// `hep-combine bayesian <card> [--method simple|toymc|mcmc|hmc] [--prior flat|jeffreys|log-uniform] [--interval upper|central|hpd] [--cl 0.95] [--chains N] [--samples N] [--burn-in N] [--toys N] [--seed S] [--r-min X] [--r-max X] [--mass M] [--json OUT] [--chains-json OUT]`
fn bayesian_cmd(args: &Args) -> Result<u8, String> {
    use hep_combine::bayesian::{
        bayesian_simple, bayesian_toy_mc, markov_chain_mc, BayesianOptions, IntervalKind,
        McmcOptions, PriorKind, ProposalKind,
    };
    let mut model = load_binned_model(args.card(), args.mass(), &hep_combine::print)?;
    apply_native_physics_and_masks(&mut model, args)?;
    let method = args
        .get("--method")
        .unwrap_or("hmc")
        .trim()
        .to_ascii_lowercase();
    let prior = match args
        .get("--prior")
        .unwrap_or("flat")
        .trim()
        .to_ascii_lowercase()
        .as_str()
    {
        "flat" | "uniform" => PriorKind::Flat,
        "jeffreys" => PriorKind::Jeffreys,
        "log-uniform" | "log_uniform" | "loguniform" => PriorKind::LogUniform,
        other => {
            return Err(format!(
                "bayesian --prior '{other}': expected flat, jeffreys, or log-uniform"
            ));
        }
    };
    let interval = match args
        .get("--interval")
        .unwrap_or("upper")
        .trim()
        .to_ascii_lowercase()
        .as_str()
    {
        "upper" | "upper_limit" | "upper-limit" => IntervalKind::UpperLimit,
        "central" => IntervalKind::Central,
        "hpd" | "shortest_hpd" | "shortest-hpd" => IntervalKind::ShortestHpd,
        other => {
            return Err(format!(
                "bayesian --interval '{other}': expected upper, central, or hpd"
            ));
        }
    };
    let cl: f64 = args.number("--cl", 0.95f64)?;
    let r_min: f64 = args.number("--r-min", 0.0f64)?;
    let r_max: f64 = args.number("--r-max", 20.0f64)?;
    let seed: u64 = args.number("--seed", 12345u64)?;

    match method.as_str() {
        "simple" | "toymc" => {
            if args.get("--chains-json").is_some() {
                return Err(format!(
                    "bayesian: --chains-json is only available with --method mcmc or hmc (got '{method}')"
                ));
            }
            let n_toys: usize = args.number("--toys", 4000usize)?;
            let opts = BayesianOptions {
                cl,
                r_min,
                r_max,
                prior,
                interval,
                n_toys,
                seed,
                ..BayesianOptions::default()
            };
            let res = if method == "simple" {
                bayesian_simple(&model, &opts, &hep_combine::print)?
            } else {
                bayesian_toy_mc(&model, &opts, &hep_combine::print)?
            };
            println!(
                "{} ({}, {}, {:.1}% CL) on {}: [{}, {}]{}",
                res.method,
                res.prior.as_str(),
                res.interval_kind.as_str(),
                100.0 * res.cl,
                res.poi,
                hep_combine::pyfmt::g(res.lower, 6),
                hep_combine::pyfmt::g(res.upper, 6),
                if res.limit_err > 0.0 {
                    format!(" +/- {}", hep_combine::pyfmt::g(res.limit_err, 5))
                } else {
                    String::new()
                },
            );
            println!(
                "  posterior mean = {}, median = {}, mode = {}, std = {}, log Z = {}",
                hep_combine::pyfmt::g(res.posterior_mean, 6),
                hep_combine::pyfmt::g(res.posterior_median, 6),
                hep_combine::pyfmt::g(res.posterior_mode, 6),
                hep_combine::pyfmt::g(res.posterior_std, 6),
                hep_combine::pyfmt::g(res.log_evidence, 6),
            );
            if let Some(json_out) = args.get("--json") {
                write_json_with_dirs(Path::new(json_out), &res.to_json())?;
                println!("wrote {json_out}");
            }
        }
        "mcmc" | "mh" | "hmc" => {
            let proposal = if method == "hmc" {
                ProposalKind::PreconditionedHmc
            } else {
                ProposalKind::MetropolisHastings
            };
            let n_chains: usize = args.number("--chains", 4usize)?;
            let n_samples: usize = args.number("--samples", 2000usize)?;
            let burn_in: usize = args.number("--burn-in", 500usize)?;
            let opts = McmcOptions {
                cl,
                r_min,
                r_max,
                prior,
                interval,
                proposal,
                n_chains,
                n_samples,
                burn_in,
                seed,
                ..McmcOptions::default()
            };
            let res = markov_chain_mc(&model, &opts, &hep_combine::print)?;
            println!(
                "MarkovChainMC ({}, {}, {}, {:.1}% CL) on {}: [{}, {}]",
                res.proposal.as_str(),
                res.prior.as_str(),
                res.interval_kind.as_str(),
                100.0 * res.cl,
                res.poi,
                hep_combine::pyfmt::g(res.lower, 6),
                hep_combine::pyfmt::g(res.upper, 6),
            );
            println!(
                "  posterior mean = {}, median = {}, std = {}, split-Rhat = {}, ESS = {}, accept = {:.3}, divergences = {}",
                hep_combine::pyfmt::g(res.posterior_mean, 6),
                hep_combine::pyfmt::g(res.posterior_median, 6),
                hep_combine::pyfmt::g(res.posterior_std, 6),
                hep_combine::pyfmt::g(res.split_rhat, 5),
                hep_combine::pyfmt::g(res.ess, 5),
                res.acceptance_rate,
                res.n_divergences,
            );
            if let Some(json_out) = args.get("--json") {
                write_json_with_dirs(Path::new(json_out), &res.to_json())?;
                println!("wrote {json_out}");
            }
            if let Some(chains_out) = args.get("--chains-json") {
                write_json_with_dirs(Path::new(chains_out), &res.debug_chains_json())?;
                println!("wrote {chains_out}");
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

/// `hep-combine ccc <card> [--group NAME=PAT] [--r-min X] [--r-max X] [--fixed-r X] [--abcd-spec FILE] [--unfold-pois LIST] [--mass M] [--json OUT]`
fn ccc_cmd(args: &Args) -> Result<u8, String> {
    let mut model = load_binned_model(args.card(), args.mass(), &hep_combine::print)?;
    apply_native_physics_and_masks(&mut model, args)?;
    let mut groups: Vec<(String, String)> = Vec::new();
    for raw in args.all("--group") {
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            return Err("ccc: --group must not be empty".into());
        }
        if let Some((name, pat)) = trimmed.split_once('=') {
            let name = name.trim();
            let pat = pat.trim();
            if name.is_empty() || pat.is_empty() {
                return Err(format!(
                    "ccc --group '{raw}': expected NAME=PATTERN or PATTERN"
                ));
            }
            groups.push((name.to_string(), pat.to_string()));
        } else {
            groups.push((trimmed.to_string(), trimmed.to_string()));
        }
    }
    let r_min: f64 = args.number("--r-min", -20.0f64)?;
    let r_max: f64 = args.number("--r-max", 20.0f64)?;
    let fixed_signal_strength = match args.get("--fixed-r") {
        Some(_) => Some(args.number("--fixed-r", 1.0f64)?),
        None => None,
    };
    let opts = hep_combine::ccc::CccOptions {
        groups,
        r_min,
        r_max,
        fixed_signal_strength,
        ..hep_combine::ccc::CccOptions::default()
    };
    let res = hep_combine::ccc::channel_compatibility_check(&model, &opts, &hep_combine::print)?;
    println!("\n{}", res.summary_table());
    if let Some(json_out) = args.get("--json") {
        write_json_with_dirs(Path::new(json_out), &res.to_json())?;
        println!("wrote {json_out}");
    }
    Ok(0)
}

/// `hep-combine html-report <card> --out report.html [--mode report|datacard|covariance] [--blind] [--mask SPEC] [--title T] [--mass M]`
fn html_report_cmd(args: &Args) -> Result<u8, String> {
    let out = args.get("--out").expect("checked in parse_args");
    let blind = args.flag("--blind");
    let mode = args
        .get("--mode")
        .unwrap_or("report")
        .trim()
        .to_ascii_lowercase();
    let (card, mut model) = hep_combine::load(args.card(), args.mass(), &hep_combine::print)?;
    for mask_spec in args.all("--mask") {
        let pairs = hep_combine::transfer::parse_channel_masks(mask_spec)?;
        hep_combine::transfer::apply_channel_masks(&mut model, &pairs)?;
    }
    let default_title = format!(
        "hep-combine: {}",
        Path::new(args.card())
            .file_name()
            .map(|s| s.to_string_lossy().into_owned())
            .unwrap_or_else(|| args.card().to_string())
    );
    let title = args.get("--title").unwrap_or(&default_title);

    let html = match mode.as_str() {
        "datacard" => hep_combine::html_viewer::render_datacard_viewer_html_with_blind(
            &card,
            Some(&model),
            title,
            blind,
        ),
        "covariance" => {
            if blind {
                return Err(
                    "html-report: --mode covariance cannot be used with --blind (post-fit covariance on observed data would unblind observations); use --mode report --blind or --mode datacard --blind"
                        .into(),
                );
            }
            let fres = hep_combine::fit(&model, &[], None, &hep_combine::print)?;
            hep_combine::html_viewer::render_covariance_viewer_html(
                &fres.names,
                &fres.covariance,
                title,
            )
        }
        "report" => {
            let (fres, pulls, impacts, limits, significance, scans) = if blind {
                // Blinded report: omit observed fits/pulls/impacts/scans, run expected-only limits &
                // expected significance, and redact all observed counts from embedded JSON (`EXT-43.4`).
                let lim =
                    hep_combine::stats::limits(&model, 0.95, true, true, &hep_combine::quiet).ok();
                let sig = Some(hep_combine::stats::significance(
                    &model,
                    true,
                    1.0,
                    &hep_combine::quiet,
                ));
                (None, None, None, lim, sig, Vec::new())
            } else {
                let fres = hep_combine::fit(&model, &[], None, &hep_combine::print).ok();
                let pulls = fres.as_ref().map(|f| {
                    hep_combine::pulls::PullTable::from_fit(
                        &model,
                        f,
                        hep_combine::pulls::PullDef::RelDiffAsymErrs,
                        Some(&model.poi),
                    )
                });
                let impacts = if model.names.len() <= 100 {
                    hep_combine::impacts::impacts(&model, 0.0, &[], None, &hep_combine::quiet).ok()
                } else {
                    None
                };
                let limits =
                    hep_combine::stats::limits(&model, 0.95, false, true, &hep_combine::quiet).ok();
                let significance = Some(hep_combine::stats::significance(
                    &model,
                    false,
                    1.0,
                    &hep_combine::quiet,
                ));
                let mut scans = Vec::new();
                if let Some(f) = &fres {
                    let poi_idx = model.primary_poi();
                    let best_r = f.point[poi_idx];
                    let sigma = f
                        .names
                        .iter()
                        .position(|n| n == &model.poi)
                        .map(|i| f.errors[i])
                        .filter(|e| e.is_finite() && *e > 1e-4)
                        .unwrap_or(1.0);
                    let (b_lo, b_hi) = model.bounds[poi_idx];
                    let lo = (best_r - 2.5 * sigma).max(if b_lo.is_finite() { b_lo } else { 0.0 });
                    let hi = (best_r + 2.5 * sigma)
                        .max(lo + 1.0)
                        .min(if b_hi.is_finite() {
                            b_hi
                        } else {
                            best_r + 10.0 * sigma
                        });
                    if hi > lo && lo.is_finite() && hi.is_finite() {
                        if let Ok(mut prof) = hep_combine::stats::Profile::new(&model) {
                            let n_pts = 25usize;
                            let pts: Vec<(f64, f64)> = (0..n_pts)
                                .map(|i| {
                                    let x = lo + (hi - lo) * (i as f64) / ((n_pts - 1) as f64);
                                    (x, prof.q(x))
                                })
                                .collect();
                            scans.push(hep_combine::html_viewer::HtmlScanSeries {
                                label: "Total".into(),
                                poi_name: model.poi.clone(),
                                points: pts,
                                interval_68: None,
                                interval_95: None,
                            });
                        }
                    }
                }
                (fres, pulls, impacts, limits, significance, scans)
            };
            let report = hep_combine::html_viewer::HtmlAnalysisReport {
                title: title.to_string(),
                subtitle: Some(format!("{} · mH = {}", args.card(), args.mass())),
                blind,
                card: Some(card),
                model: Some(model),
                fit: fres,
                pulls,
                impacts,
                limits,
                significance,
                scans,
                ..hep_combine::html_viewer::HtmlAnalysisReport::default()
            };
            hep_combine::html_viewer::render_analysis_report_html(&report)
        }
        other => {
            return Err(format!(
                "html-report --mode '{other}': expected report, datacard, or covariance"
            ));
        }
    };

    write_text_with_dirs(Path::new(out), &html)?;
    println!(
        "wrote {out} ({} bytes, mode={mode}, blind={blind})",
        html.len()
    );
    Ok(0)
}

/// `hep-combine prune-card <card> [--out pruned.txt] [--min-lnn 0.005] [--drop-zero-bkg] [--csv OUT] [--json OUT]`
fn prune_card_cmd(args: &Args) -> Result<u8, String> {
    let card = hep_combine::read(args.card()).map_err(|e| e.to_string())?;
    let min_lnn_effect: f64 = args.number("--min-lnn", 0.005f64)?;
    if !min_lnn_effect.is_finite() || min_lnn_effect < 0.0 {
        return Err(format!(
            "prune-card --min-lnn must be finite and >= 0, got {min_lnn_effect}"
        ));
    }
    let opts = hep_combine::cards::tools::PruneOptions::default()
        .with_min_lnn_effect(min_lnn_effect)
        .with_drop_zero_rate_backgrounds(args.flag("--drop-zero-bkg"));
    let (mut pruned, report) = hep_combine::cards::tools::prune_uncertainties(&card, &opts);
    print!("{}", report.summary());
    if let Some(out) = args.get("--out") {
        let out_path = Path::new(out);
        rebase_datacard_shapes_for_out(&mut pruned, out_path);
        let formatted = hep_combine::cards::format_datacard(&pruned);
        write_text_with_dirs(out_path, &formatted)?;
        println!("wrote {out}");
    }
    if let Some(csv_out) = args.get("--csv") {
        let csv = hep_combine::cards::tools::card_to_csv(&pruned);
        write_text_with_dirs(Path::new(csv_out), &csv)?;
        println!("wrote {csv_out}");
    }
    if let Some(json_out) = args.get("--json") {
        let records_json = hep_combine::cards::tools::card_to_records_json(&pruned);
        write_text_with_dirs(Path::new(json_out), &(records_json + "\n"))?;
        println!("wrote {json_out}");
    }
    Ok(0)
}

/// `hep-combine signal-grid <base-card> --grid <grid.json> [--out <results.json>] [--blind] [--r-min X] [--r-max Y] [--no-limits] [--no-significance] [--mass M]`
fn signal_grid_cmd(args: &Args) -> Result<u8, String> {
    let grid_path = args
        .get("--grid")
        .ok_or_else(|| "signal-grid: missing required --grid <grid.json>".to_string())?;
    let base_model =
        hep_combine::api::load_binned(args.card(), args.mass()).map_err(|e| e.to_string())?;
    let points =
        hep_combine::signal_grid::load_signal_grid_json(grid_path).map_err(|e| e.to_string())?;

    let blind = args.flag("--blind");
    let compute_limits = !args.flag("--no-limits");
    let compute_significance = !args.flag("--no-significance");
    let parallel = !args.flag("--serial");
    let cl: f64 = args.number("--cl", 0.95_f64)?;
    let qtilde_raw: i32 = args.number("--qtilde", 1_i32)?;
    let qtilde = match qtilde_raw {
        0 => false,
        1 => true,
        other => {
            return Err(format!("signal-grid --qtilde must be 0 or 1, got {other}"));
        }
    };
    let rule = match args
        .get("--rule")
        .unwrap_or("CLs")
        .trim()
        .to_ascii_lowercase()
        .as_str()
    {
        "cls" => hep_combine::stats::LimitRule::Cls,
        "pmu" => hep_combine::stats::LimitRule::Pmu,
        other => {
            return Err(format!("signal-grid --rule '{other}': expected CLs or Pmu"));
        }
    };
    let expect_signal: f64 = args.number("--expect-signal", 1.0_f64)?;
    let uncapped = args.flag("--uncapped");
    let r_min = match args.get("--r-min") {
        Some(_) => Some(args.number("--r-min", 0.0_f64)?),
        None => None,
    };
    let r_max = match args.get("--r-max") {
        Some(_) => Some(args.number("--r-max", 20.0_f64)?),
        None => None,
    };

    let opts = hep_combine::signal_grid::SignalGridOptions::default()
        .with_compute_limits(compute_limits)
        .with_compute_significance(compute_significance)
        .with_r_min(r_min)
        .with_r_max(r_max)
        .with_blind(blind)
        .with_parallel(parallel)
        .with_limits_options(
            hep_combine::stats::LimitsOptions::default()
                .with_cl(cl)
                .with_blind(blind)
                .with_qtilde(qtilde)
                .with_rule(rule),
        )
        .with_significance_options(
            hep_combine::stats::SignificanceOptions::default()
                .with_expect_signal(expect_signal)
                .with_uncapped(uncapped),
        );

    let res =
        hep_combine::api::signal_grid(&base_model, &points, &opts).map_err(|e| e.to_string())?;
    let out_path = args.get("--out").or_else(|| args.get("--json"));
    if let Some(path) = out_path {
        if path == "-" {
            let pretty = serde_json::to_string_pretty(&res.to_json())
                .map_err(|e| format!("failed to serialize signal-grid JSON: {e}"))?;
            println!("{pretty}");
        } else {
            write_json_with_dirs(Path::new(path), &res.to_json())?;
            print!("{}", res.summary_table());
            println!("wrote {path}");
        }
    } else {
        print!("{}", res.summary_table());
    }
    Ok(0)
}

fn fit(args: &Args) -> Result<u8, String> {
    let (mut model, shape_files) =
        load_binned_model_with_shape_files(args.card(), args.mass(), &hep_combine::print)?;
    apply_native_physics_and_masks(&mut model, args)?;
    apply_native_poi_bounds(&mut model, args)?;
    apply_native_freezes(&mut model, args)?;
    let mut fixed = Vec::new();
    for item in args.all("--fix") {
        let (n, v) = item
            .split_once('=')
            .ok_or_else(|| format!("--fix wants name=value, got {item}"))?;
        let v: f64 = v
            .parse()
            .map_err(|_| format!("--fix {n}: not a number: {v}"))?;
        if !v.is_finite() {
            return Err(format!("--fix {n}: value must be finite, got {v}"));
        }
        fixed.push((n.to_string(), v));
    }
    let mut res = hep_combine::fit(&model, &fixed, None, &hep_combine::print)?;
    let starts: usize = args.number("--starts", 0)?;
    if starts > 0 {
        let found = hep_combine::find_minima(&model, &fixed, starts, 1, 1.0, &hep_combine::print)?;
        res = found
            .into_iter()
            .next()
            .expect("at least the default start")
            .result;
    }
    let fit_ok = res.converged
        && res.nll.is_finite()
        && res.values.iter().all(|v| v.is_finite())
        && res.errors.iter().all(|e| e.is_finite());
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
    let provenance = if args.flag("--provenance") {
        let seed = (starts > 0).then_some(1u64);
        let mut prov = build_cli_provenance("fit", args.card(), args.mass(), seed, &shape_files)?;
        if starts > 0 {
            prov = prov.with_extra("starts", starts.to_string());
        }
        if let Some(sha) = &prov.input_sha256 {
            println!(
                "provenance: {} {} sha256={sha}",
                prov.crate_name, prov.crate_version
            );
        }
        if let Some(sf) = prov.extra.get("shape_files") {
            println!("provenance shape_files: {sf}");
        }
        Some(prov)
    } else {
        None
    };
    if let Some(path) = args.get("--json") {
        let mut parameters = Map::new();
        for (i, name) in res.names.iter().enumerate() {
            parameters.insert(
                name.clone(),
                json!({"value": res.values[i], "error": res.errors[i]}),
            );
        }
        let fixed: Map<String, Value> = fixed.iter().map(|(n, v)| (n.clone(), json!(v))).collect();
        let n = res.names.len();
        let covariance: Vec<Vec<f64>> = (0..n)
            .map(|r| (0..n).map(|c| res.covariance[(r, c)]).collect())
            .collect();
        let mut out_map = Map::new();
        out_map.insert("card".into(), json!(args.card()));
        out_map.insert("fixed".into(), Value::Object(fixed));
        out_map.insert("converged".into(), json!(fit_ok));
        out_map.insert("message".into(), json!(res.message));
        out_map.insert("nll".into(), json!(res.nll));
        out_map.insert("edm".into(), json!(res.edm));
        out_map.insert("warnings".into(), json!(res.warnings));
        out_map.insert("parameters".into(), Value::Object(parameters));
        out_map.insert("covariance".into(), json!(covariance));
        if let Some(prov) = &provenance {
            out_map.insert(
                "provenance".into(),
                serde_json::to_value(prov).map_err(|e| e.to_string())?,
            );
        }
        write_json(Path::new(path), &Value::Object(out_map))?;
        println!("\nwrote {path}");
    }
    Ok(if fit_ok { 0 } else { EXIT_FIT_FAILED })
}

fn main() -> ExitCode {
    let argv: Vec<String> = std::env::args().skip(1).collect();
    // run through a link named `combine`, or as `hep-combine combine ...`: Combine's own command line
    let called = std::env::args().next().unwrap_or_default();
    let as_combine = std::path::Path::new(&called)
        .file_name()
        .is_some_and(|n| n == "combine");
    if as_combine || argv.first().is_some_and(|a| a == "combine") {
        let rest = if as_combine { &argv[..] } else { &argv[1..] };
        return match hep_combine::combine_cli::main(rest) {
            Ok(code) => ExitCode::from(code),
            Err(e) => {
                eprintln!("combine: {e}");
                ExitCode::from(1)
            }
        };
    }
    if argv.len() == 1 && matches!(argv[0].as_str(), "--version" | "-V") {
        println!("hep-combine {}", env!("CARGO_PKG_VERSION"));
        return ExitCode::from(0);
    }
    if (argv.len() == 1 && argv[0].eq_ignore_ascii_case("--quirks=list"))
        || (argv.len() == 2 && argv[0] == "--quirks" && argv[1].eq_ignore_ascii_case("list"))
    {
        print!("{}", hep_combine::quirks::format_registry_table());
        return ExitCode::from(0);
    }
    if argv.is_empty() || argv.iter().any(|a| a == "-h" || a == "--help") {
        println!("{}", render_usage());
        return ExitCode::from(if argv.is_empty() { 2 } else { 0 });
    }
    let args = match parse_args(&argv) {
        Ok(args) => args,
        Err(e) => {
            eprintln!("hep-combine: {e}\n\n{}", render_usage());
            return ExitCode::from(2);
        }
    };
    match run(&args) {
        Ok(code) => ExitCode::from(code),
        Err(e) => {
            eprintln!("hep-combine: {e}");
            ExitCode::from(1)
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
            for &(opt, _) in spec.options {
                assert!(
                    seen_opts.insert(opt),
                    "command '{}' has duplicate option '{opt}'",
                    spec.name
                );
            }
            for &req in spec.required_options {
                assert!(
                    spec.options.iter().any(|&(opt, _)| opt == req),
                    "command '{}' requires undeclared option '{req}'",
                    spec.name
                );
            }
            if let PositionalArity::OneOrZeroIfOption(opt) = spec.arity {
                assert!(
                    spec.options.iter().any(|&(o, _)| o == opt),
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
