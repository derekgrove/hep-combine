//! combine-fit command line.
//!
//! ```text
//! combine-fit summary        <card>
//! combine-fit lint           <card> [--max-kappa 3]
//! combine-fit validate       <card> [--json FILE] [--official-json FILE] [--print-level 1] [thresholds]
//! combine-fit fit            <card> [--fix r=0] [--freeze SEL] [--freeze-groups GRP] [--starts N] [--json out.json]
//! combine-fit limits         <card> [<card> ...] [--json limits.json] [--blind] [--cl 0.95]
//! combine-fit significance   <card> [<card> ...] [--expected [--expect-signal 1]] [--json out.json]
//! combine-fit diagnostics    <card> --out DIR [--toys 200] [--groups groups.toml] [--skip-sb] [--robust-hesse]
//!                            [--freeze SEL] [--freeze-groups GRP] [--do95] [--init-from-bonly] [--save-norms] [--no-plots]
//! combine-fit impacts        <card> --out DIR [--r-min 0] [--expected [--expect-signal 1]] [--top 30]
//! combine-fit combine-cards  [label=]card1.txt [label=]card2.txt ... [--out FILE] [--no-prune] [--xc REGEX] [--ic REGEX]
//! combine-fit breakdown      <card> [--groups g1,g2,...] [--mass M] [--json FILE]
//! combine-fit fast-scan      <card> [--points 51] [--n-sigma 3] [--match PAT] [--exclude PAT] [--fix p=v] [--mass M] [--json FILE]
//! combine-fit postfit-shapes <card> --out shapes.root [--toys N] [--covariance] [--freeze p1,p2] [--json summary.json] [--mass M]
//! combine-fit pulls          <card> [--pull-def relDiffAsymErrs|diffPullAsym|unconstPullAsym|compatAsym]
//!                            [--sort abs_pull|constraint|impact|name] [--format text|markdown|latex|json] [--top N] [--mass M]
//! combine-fit scan           <card> [--points 50] [--r-min X] [--r-max Y] [--breakdown grp1,grp2,...] [--out scan.pdf] [--json scan.json] [--mass M]
//! combine-fit plot-scan      <scan.json> --out FILE [--breakdown label=file.json] [--title TEXT]
//! combine-fit gof            <card> [--toys 200] [--seed 1] [--mass M] [--json gof.json] [--plot gof.pdf]
//! combine-fit plot-gof       <gof.json> --out FILE [--mass M] [--title TEXT]
//! combine-fit plot-limits    <limits.json> --out FILE [--xsec xsec.csv] [--process TChiWZ] [--bands] [--expected-only]
//! combine-fit combine        -M <method> <card> [combine's flags]
//! ```

use std::path::{Path, PathBuf};
use std::process::ExitCode;

use serde_json::{json, Map, Value};

const USAGE: &str = "\
usage: combine-fit <command> <card> [options]

  combine-fit summary        <card>
  combine-fit lint           <card> [--max-kappa 3]
  combine-fit validate       <card> [--json FILE] [--official-json FILE] [--print-level 1] [--check-uncert-over 0.1]
                             [--report-sig-under 0.001] [--report-bin-err-over 2] [--max-kappa 3]
  combine-fit fit            <card> [--fix r=0] [--freeze SEL] [--freeze-groups GRP] [--starts N] [--json out.json]
  combine-fit limits         <card> [<card> ...] [--json limits.json] [--blind] [--cl 0.95]
  combine-fit significance   <card> [<card> ...] [--expected [--expect-signal 1]] [--json out.json]
  combine-fit combine        -M <method> <card> [combine's flags]   (also: a link to combine-fit named combine)
  combine-fit diagnostics    <card> --out DIR [--toys 200] [--groups groups.toml] [--skip-sb] [--robust-hesse]
                             [--freeze SEL] [--freeze-groups GRP] [--do95] [--init-from-bonly] [--save-norms] [--no-plots]
  combine-fit impacts        <card> --out DIR [--r-min 0] [--expected [--expect-signal 1]] [--top 30]
  combine-fit combine-cards  [label=]card1.txt [label=]card2.txt ... [--out FILE] [--no-prune] [--xc REGEX] [--ic REGEX]
  combine-fit breakdown      <card> [--groups g1,g2,...] [--mass M] [--json FILE]
  combine-fit fast-scan      <card> [--points 51] [--n-sigma 3] [--match PAT] [--exclude PAT] [--fix p=v] [--mass M] [--json FILE]
  combine-fit postfit-shapes <card> --out shapes.root [--toys N] [--covariance] [--freeze p1,p2] [--json summary.json] [--mass M]
  combine-fit pulls          <card> [--pull-def relDiffAsymErrs|diffPullAsym|unconstPullAsym|compatAsym]
                             [--sort abs_pull|constraint|impact|name] [--format text|markdown|latex|json] [--top N] [--mass M]
  combine-fit scan           <card> [--points 50] [--r-min X] [--r-max Y] [--breakdown grp1,grp2,...]
                             [--out scan.pdf] [--json scan.json] [--mass M]
  combine-fit plot-scan      <scan.json> --out FILE [--breakdown label=file.json] [--title TEXT]
  combine-fit gof            <card> [--toys 200] [--seed 1] [--mass M] [--json gof.json] [--plot gof.pdf]
  combine-fit plot-gof       <gof.json> --out FILE [--mass M] [--title TEXT]
  combine-fit plot-limits    <limits.json> --out FILE [--xsec xsec.csv] [--br 1] [--process TChiWZ] [--bands]
                             [--expected-only] [--lumi TEXT] [--note TEXT]

options:
  --mass M            value of $MASS in shapes lines (default 120; also mass key for plot-gof)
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
  --cl CL             limits: confidence level (default 0.95)
  --blind             limits: expected only, from the pre-fit Asimov (Combine's --run blind)
  --expected          significance, impacts: on the Asimov dataset with r = --expect-signal (Combine's -t -1)
  --expect-signal R   the r of that Asimov dataset (default 1)
  --out DIR|FILE      output directory (diagnostics, impacts) or file (combine-cards, postfit-shapes, scan, plot-*)
  --toys N            diagnostics, postfit-shapes, gof: number of toys/draws (gof default 200)
  --seed S            gof: RNG seed (default 1)
  --groups SPEC       diagnostics: TOML file; breakdown: comma-separated nuisance group list
  --skip-sb           diagnostics: background-only fit only
  --do95              diagnostics: compute 95% CL POI profile-likelihood interval in addition to 68%
  --init-from-bonly   diagnostics: initialize S+B fit from B-only nuisance parameters
  --save-norms        diagnostics: include correlated per-(channel, process) normalizations in diagnostics.json
  --no-plots          diagnostics: no stack or pull plots
  --format F          diagnostics, impacts: pdf (default), png, svg; pulls: text (default), markdown, latex, json
  --r-min R           impacts, scan: lower bound of POI
  --r-max R           scan: upper bound of POI
  --points N          scan (default 50), fast-scan (default 51): number of grid points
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
  --plot FILE         gof: render GoF toy distribution plot (.pdf, .svg, .png)
  --title TEXT        plot-scan, plot-gof: optional plot title/subtitle
  --xsec FILE         plot-limits: CSV of mass,xsec [fb] for the parent (exponential interpolation, as XsecTool)
  --br B              plot-limits: branching fraction applied to the cross-section (default 1)
  --process P         plot-limits: axis labels and ranges: TChiWZ (default), TSlepSlep, generic
  --bands             plot-limits: 1D plot of the bands against dM instead of the 2D map
  --expected-only     plot-limits: no observed limit
  --lumi TEXT         plot-limits: e.g. \"138 fb$^{-1}$ (13 TeV)\"
  --note TEXT         plot-limits: small red note in the corner (e.g. 'demonstration')";

/// The commands, and the options each takes: (name, takes a value).
const COMMANDS: [(&str, &[(&str, bool)]); 18] = [
    ("summary", &[("--mass", true)]),
    ("lint", &[("--mass", true), ("--max-kappa", true)]),
    (
        "validate",
        &[
            ("--mass", true),
            ("--json", true),
            ("--official-json", true),
            ("--print-level", true),
            ("--check-uncert-over", true),
            ("--report-sig-under", true),
            ("--report-bin-err-over", true),
            ("--max-kappa", true),
        ],
    ),
    (
        "fit",
        &[
            ("--mass", true),
            ("--fix", true),
            ("--freeze", true),
            ("--freeze-groups", true),
            ("--starts", true),
            ("--json", true),
        ],
    ),
    (
        "limits",
        &[
            ("--mass", true),
            ("--cl", true),
            ("--blind", false),
            ("--json", true),
        ],
    ),
    (
        "significance",
        &[
            ("--mass", true),
            ("--expected", false),
            ("--expect-signal", true),
            ("--json", true),
        ],
    ),
    (
        "diagnostics",
        &[
            ("--mass", true),
            ("--out", true),
            ("--toys", true),
            ("--groups", true),
            ("--skip-sb", false),
            ("--robust-hesse", false),
            ("--freeze", true),
            ("--freeze-groups", true),
            ("--do95", false),
            ("--init-from-bonly", false),
            ("--save-norms", false),
            ("--no-plots", false),
            ("--format", true),
        ],
    ),
    (
        "impacts",
        &[
            ("--mass", true),
            ("--out", true),
            ("--r-min", true),
            ("--expected", false),
            ("--expect-signal", true),
            ("--top", true),
            ("--format", true),
        ],
    ),
    (
        "plot-limits",
        &[
            ("--out", true),
            ("--xsec", true),
            ("--br", true),
            ("--process", true),
            ("--bands", false),
            ("--expected-only", false),
            ("--lumi", true),
            ("--note", true),
        ],
    ),
    (
        "combine-cards",
        &[
            ("--out", true),
            ("--no-prune", false),
            ("--xc", true),
            ("--ic", true),
        ],
    ),
    (
        "breakdown",
        &[("--groups", true), ("--mass", true), ("--json", true)],
    ),
    (
        "fast-scan",
        &[
            ("--points", true),
            ("--n-sigma", true),
            ("--match", true),
            ("--exclude", true),
            ("--fix", true),
            ("--mass", true),
            ("--json", true),
        ],
    ),
    (
        "postfit-shapes",
        &[
            ("--out", true),
            ("--toys", true),
            ("--covariance", false),
            ("--freeze", true),
            ("--json", true),
            ("--mass", true),
        ],
    ),
    (
        "pulls",
        &[
            ("--pull-def", true),
            ("--sort", true),
            ("--format", true),
            ("--top", true),
            ("--mass", true),
        ],
    ),
    (
        "scan",
        &[
            ("--points", true),
            ("--r-min", true),
            ("--r-max", true),
            ("--breakdown", true),
            ("--out", true),
            ("--json", true),
            ("--mass", true),
        ],
    ),
    (
        "plot-scan",
        &[("--out", true), ("--breakdown", true), ("--title", true)],
    ),
    (
        "gof",
        &[
            ("--toys", true),
            ("--seed", true),
            ("--mass", true),
            ("--json", true),
            ("--plot", true),
        ],
    ),
    (
        "plot-gof",
        &[("--out", true), ("--mass", true), ("--title", true)],
    ),
];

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
    let Some((_, allowed)) = COMMANDS.iter().find(|(c, _)| *c == command) else {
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
        let Some(&(_, takes_value)) = allowed.iter().find(|(n, _)| *n == name) else {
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
    let many = matches!(command.as_str(), "limits" | "significance" | "combine-cards");
    match (args.positional.len(), many) {
        (0, _) => return Err(format!("{command}: expected a card")),
        (1, _) | (_, true) => {}
        _ => return Err(format!("{command}: expected one card")),
    }
    for required in [
        "diagnostics",
        "impacts",
        "plot-limits",
        "postfit-shapes",
        "plot-scan",
        "plot-gof",
    ] {
        if command == required && args.get("--out").is_none() {
            return Err(format!("{command}: --out is required"));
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
fn signal_key(card: &combine_fit::Datacard, model: &combine_fit::Model, path: &str) -> String {
    let mut signals: Vec<&str> = model
        .cells
        .iter()
        .map(|(_, p)| p.as_str())
        .filter(|p| card.signals.contains(*p))
        .collect();
    signals.sort();
    signals.dedup();
    let carries_masses = |name: &str| name.contains('_') && combine_fit::names::masses(name).is_ok();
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
    let mut keys: Vec<String> = Vec::new();
    for b in bins {
        let stripped = b.replace("Bin_", "");
        let k = stripped.split('_').take(4).collect::<Vec<_>>().join("_");
        if !keys.contains(&k) {
            keys.push(k);
        }
    }
    Ok((
        keys.iter()
            .map(|k| Group::new(k, vec![format!("Bin_{k}_*"), format!("Bin_{k}")]))
            .collect(),
        Vec::new(),
    ))
}

#[cfg(feature = "plots")]
use combine_fit::plots::Group;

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
}

fn run(args: &Args) -> Result<u8, String> {
    match args.command.as_str() {
        "summary" => {
            println!(
                "{}",
                combine_fit::read(args.card())
                    .map_err(|e| e.to_string())?
                    .summary()
            );
            Ok(0)
        }
        "plot-limits" => plot_limits(args),
        "limits" | "significance" => limits_or_significance(args),
        "lint" => {
            let (card, model) = combine_fit::load(args.card(), args.mass(), &combine_fit::print)?;
            let findings = combine_fit::lint::lint(&model, args.number("--max-kappa", 3.0)?, 5);
            println!("{}", card.summary());
            if findings.is_empty() {
                println!("no findings");
            } else {
                let lines: Vec<String> = findings.iter().map(|f| format!("- {f}")).collect();
                println!("{}", lines.join("\n"));
            }
            Ok(if findings.is_empty() { 0 } else { 1 })
        }
        "validate" => validate(args),
        "diagnostics" => diagnostics(args),
        "impacts" => impacts(args),
        "combine-cards" => combine_cards_cmd(args),
        "breakdown" => breakdown_cmd(args),
        "fast-scan" => fast_scan_cmd(args),
        "postfit-shapes" => postfit_shapes_cmd(args),
        "pulls" => pulls_cmd(args),
        "scan" => scan_cmd(args),
        "plot-scan" => plot_scan_cmd(args),
        "gof" => gof_cmd(args),
        "plot-gof" => plot_gof_cmd(args),
        _ => fit(args),
    }
}

/// Apply native `--freeze` and `--freeze-groups` selectors onto `model` using the Combine v11 selector engine.
fn apply_native_freezes(model: &mut combine_fit::Model, args: &Args) -> Result<(), String> {
    let freeze_parameters: Vec<String> = args.all("--freeze").into_iter().map(String::from).collect();
    let freeze_nuisance_groups: Vec<String> = args
        .all("--freeze-groups")
        .into_iter()
        .map(String::from)
        .collect();
    if freeze_parameters.is_empty() && freeze_nuisance_groups.is_empty() {
        return Ok(());
    }
    let cfg = combine_fit::selector::ParamConfig {
        freeze_parameters,
        freeze_nuisance_groups,
        ..Default::default()
    };
    combine_fit::selector::apply_combine_v11_config(model, &cfg)?;
    Ok(())
}

/// Split comma-separated / repeatable option values preserving brace groups (`rgx{a{1,2}}`).
fn split_csv_options(values: &[&str]) -> Result<Vec<String>, String> {
    let mut out = Vec::new();
    for raw in values {
        for part in combine_fit::selector::split_top_level(raw, ',')? {
            let trimmed = part.trim();
            if !trimmed.is_empty() {
                out.push(trimmed.to_string());
            }
        }
    }
    Ok(out)
}

/// `combine-fit validate`: the summary at `--print-level`, the reports asked for, and 1 if there is an error.
fn validate(args: &Args) -> Result<u8, String> {
    let defaults = combine_fit::validate::Options::default();
    let options = combine_fit::validate::Options {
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
    let report = combine_fit::validate::validate(args.card(), &options);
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

fn limits_or_significance(args: &Args) -> Result<u8, String> {
    let mut results = Map::new();
    for path in &args.positional {
        let (card, model) = combine_fit::load(path, args.mass(), &combine_fit::print)?;
        let key = signal_key(&card, &model, path);
        println!("{key} ({path})");
        let value = if args.command == "limits" {
            let blind = args.flag("--blind");
            combine_fit::stats::limits(
                &model,
                args.number("--cl", 0.95)?,
                blind,
                !blind,
                &combine_fit::print,
            )?
            .to_json()
        } else {
            combine_fit::stats::significance(
                &model,
                args.flag("--expected"),
                args.number("--expect-signal", 1.0)?,
                &combine_fit::print,
            )
            .to_json()
        };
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

fn diagnostics(args: &Args) -> Result<u8, String> {
    let ext = format(args)?;
    let (_, mut model) = combine_fit::load(args.card(), args.mass(), &combine_fit::print)?;
    apply_native_freezes(&mut model, args)?;
    let out = PathBuf::from(args.get("--out").expect("checked"));
    std::fs::create_dir_all(&out).map_err(|e| format!("{}: {e}", out.display()))?;
    let opts = combine_fit::diagnostics::FitDiagnosticsOptions {
        toys: args.number("--toys", 0)?,
        seed: 1,
        skip_sb: args.flag("--skip-sb"),
        robust_hesse: args.flag("--robust-hesse"),
        cov_scale: 1.0,
        do95: args.flag("--do95"),
        save_normalizations: args.flag("--save-norms"),
        save_predictions_per_toy: false,
        init_from_bonly: args.flag("--init-from-bonly"),
    };
    let diag = combine_fit::diagnostics::fit_diagnostics_options(&model, &opts, &combine_fit::print)?;
    if let (Some(fs), Some(lo95), Some(hi95)) = (&diag.fit_s, diag.r_err_95_lo, diag.r_err_95_hi) {
        let r_hat = fs.result.point[model.primary_poi()];
        if let (Some(lo68), Some(hi68)) = (diag.r_err_68_lo, diag.r_err_68_hi) {
            println!(
                "{} = {}  -{}/+{} (68% CL),  -{}/+{} (95% CL)",
                model.poi,
                combine_fit::pyfmt::g(r_hat, 6),
                combine_fit::pyfmt::g(lo68, 6),
                combine_fit::pyfmt::g(hi68, 6),
                combine_fit::pyfmt::g(lo95, 6),
                combine_fit::pyfmt::g(hi95, 6),
            );
        }
    }
    write_json(&out.join("diagnostics.json"), &diag.to_json())?;
    let zpath =
        combine_fit::diagnostics::prepost_csv(&diag, &out.join("fitDiagnosticsCSV.csv"), "fit_b")?;
    let z = combine_fit::zscore::zscores(&diag, "fit_b")?;
    let ztable = out.join("zscores.txt");
    std::fs::write(&ztable, combine_fit::zscore::table(&z, None) + "\n")
        .map_err(|e| format!("{}: {e}", ztable.display()))?;
    println!("{}", combine_fit::zscore::table(&z, Some(15)));
    #[cfg_attr(not(feature = "plots"), allow(unused_mut, clippy::useless_vec))]
    let mut written = vec![
        out.join("diagnostics.json"),
        out.join("fitDiagnosticsCSV.csv"),
        zpath,
        ztable,
    ];
    if !args.flag("--no-plots") {
        let (groups, merge) = groups(args.get("--groups"), &diag.bins)?;
        #[cfg(feature = "plots")]
        {
            for which in ["prefit", "fit_b"] {
                written.extend(combine_fit::plots::stack(
                    &diag,
                    &out.join("stacks"),
                    which,
                    &groups,
                    &merge,
                    &ext,
                )?);
            }
            let pulls = out.join(format!("pulls_fit_b.{ext}"));
            combine_fit::plots::pulls_plot(&diag, &pulls, "fit_b")?;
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
    let (_, model) = combine_fit::load(args.card(), args.mass(), &combine_fit::print)?;
    let out = PathBuf::from(args.get("--out").expect("checked"));
    std::fs::create_dir_all(&out).map_err(|e| format!("{}: {e}", out.display()))?;
    let expect_signal = if args.flag("--expected") {
        Some(args.number("--expect-signal", 1.0)?)
    } else {
        None
    };
    let imp = combine_fit::impacts::impacts(
        &model,
        args.number("--r-min", 0.0)?,
        &[],
        expect_signal,
        &combine_fit::print,
    )?;
    let json_path = out.join("impacts.json");
    write_json(&json_path, &imp.to_json())?;
    let plot = out.join(format!("impacts.{ext}"));
    #[cfg(feature = "plots")]
    {
        combine_fit::plots::impacts_plot(&imp, &plot, args.number("--top", 30)?)?;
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

/// `combine-fit combine-cards [label=]card1.txt [label=]card2.txt ... [--out FILE] [--no-prune] [--xc REGEX] [--ic REGEX]`
fn combine_cards_cmd(args: &Args) -> Result<u8, String> {
    let mut inputs: Vec<(Option<String>, PathBuf)> = Vec::with_capacity(args.positional.len());
    for raw in &args.positional {
        if let Some((lbl, path)) = raw.split_once('=') {
            if lbl.is_empty() || path.is_empty() {
                return Err(format!("combine-cards: invalid card specification '{raw}' (expected [label=]path)"));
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
    let opts = combine_fit::cards::CombineCardsOptions {
        prune_unused_systematics: !args.flag("--no-prune"),
        out_dir,
        xc: args.all("--xc").into_iter().map(String::from).collect(),
        ic: args.all("--ic").into_iter().map(String::from).collect(),
    };
    let merged = combine_fit::cards::combine_cards(&inputs, &opts)?;
    let text = combine_fit::cards::format_datacard(&merged);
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

/// `combine-fit breakdown <card> [--groups g1,g2,...] [--mass M] [--json FILE]`
fn breakdown_cmd(args: &Args) -> Result<u8, String> {
    let (_, model) = combine_fit::load(args.card(), args.mass(), &combine_fit::print)?;
    let groups = split_csv_options(&args.all("--groups"))?;
    let bd = combine_fit::snapshot::breakdown(&model, &groups, &combine_fit::print)?;
    println!("\n{}", bd.table());
    if let Some(path) = args.get("--json") {
        write_json(Path::new(path), &bd.to_json())?;
        println!("wrote {path}");
    }
    Ok(0)
}

/// `combine-fit fast-scan <card> [--points 51] [--n-sigma 3] [--match PAT] [--exclude PAT] [--fix p=v] [--mass M] [--json FILE]`
fn fast_scan_cmd(args: &Args) -> Result<u8, String> {
    let (_, model) = combine_fit::load(args.card(), args.mass(), &combine_fit::print)?;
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
    let config = combine_fit::fast_scan::FastScanConfig {
        points: args.number("--points", 51usize)?,
        n_sigma: args.number("--n-sigma", 3.0f64)?,
        match_patterns: args.all("--match").into_iter().map(String::from).collect(),
        exclude_patterns: args.all("--exclude").into_iter().map(String::from).collect(),
        ..Default::default()
    };
    let result = combine_fit::fast_scan::fast_scan(&model, &reference, &config)?;
    println!("{}", result.table());
    if let Some(path) = args.get("--json") {
        write_json(Path::new(path), &result.to_json())?;
        println!("wrote {path}");
    }
    Ok(0)
}

/// `combine-fit postfit-shapes <card> --out shapes.root [--toys N] [--covariance] [--freeze p1,p2] [--json summary.json] [--mass M]`
fn postfit_shapes_cmd(args: &Args) -> Result<u8, String> {
    let (_, model, bin_edges) =
        combine_fit::postfit_shapes::load_with_bin_edges(args.card(), args.mass(), &combine_fit::print)?;
    let out = args.get("--out").expect("checked");
    let out_path = Path::new(out);
    if let Some(parent) = out_path.parent().filter(|p| !p.as_os_str().is_empty()) {
        std::fs::create_dir_all(parent).map_err(|e| format!("{}: {e}", parent.display()))?;
    }
    let frozen_params = split_csv_options(&args.all("--freeze"))?;
    let opts = combine_fit::postfit_shapes::PostFitShapesOptions {
        toys: args.number("--toys", 0usize)?,
        seed: 1,
        covariance: args.flag("--covariance"),
        frozen_params,
        include_prefit: true,
        include_fit_b: true,
        include_fit_s: true,
    };
    let summary = combine_fit::postfit_shapes::write_postfit_shapes(
        &model,
        Some(&bin_edges),
        out_path,
        &opts,
        &combine_fit::print,
    )?;
    if let Some(path) = args.get("--json") {
        write_json(Path::new(path), &summary.to_json())?;
        println!("wrote {path}");
    }
    println!("wrote {out}");
    Ok(0)
}

/// `combine-fit pulls <card> [--pull-def ...] [--sort ...] [--format text|markdown|latex|json] [--top N] [--mass M]`
fn pulls_cmd(args: &Args) -> Result<u8, String> {
    let pull_def = combine_fit::pulls::PullDef::parse(args.get("--pull-def").unwrap_or("relDiffAsymErrs"))?;
    let sort = combine_fit::pulls::PullSort::parse(args.get("--sort").unwrap_or("abs_pull"))?;
    let fmt = args.get("--format").unwrap_or("text");
    if !matches!(fmt, "text" | "markdown" | "latex" | "json") {
        return Err(format!("--format: expected text, markdown, latex, or json, got '{fmt}'"));
    }
    let top: Option<usize> = match args.get("--top") {
        None => None,
        Some(v) => Some(v.parse().map_err(|_| format!("--top: not a valid value: {v}"))?),
    };
    let (_, model) = combine_fit::load(args.card(), args.mass(), &combine_fit::quiet)?;
    let diag = combine_fit::diagnostics::fit_diagnostics(&model, 0, 1, false, &combine_fit::quiet)?;
    let mut table = combine_fit::pulls::PullTable::from_diagnostics(&model, &diag, pull_def);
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

/// `combine-fit scan <card> [--points 50] [--r-min X] [--r-max Y] [--breakdown grp1,grp2,...] [--out scan.pdf] [--json scan.json] [--mass M]`
fn scan_cmd(args: &Args) -> Result<u8, String> {
    let (_, model) = combine_fit::load(args.card(), args.mass(), &combine_fit::print)?;
    let points: usize = args.number("--points", 50usize)?;
    if points < 2 {
        return Err(format!("scan: --points must be at least 2, got {points}"));
    }
    let mut prof = combine_fit::stats::Profile::new(&model);
    let poi = model.poi.clone();
    let best_r = prof.best_r;
    let poi_idx = model.primary_poi();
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
        .min(if hi_b.is_finite() { hi_b } else { f64::INFINITY });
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
        let snap = combine_fit::snapshot::Snapshot::capture_with_mass(&model, &prof.best, "scan", mass_val);
        let mut frozen_model = model.clone();
        snap.apply(&mut frozen_model, false)?;
        let mut active_nuis = combine_fit::selector::all_nuisances(&frozen_model);
        for grp in &groups {
            let targets = if grp == "allConstrainedNuisances"
                || grp.starts_with("rgx{")
                || grp.starts_with("var{")
            {
                combine_fit::selector::resolve_selector_against(
                    &frozen_model,
                    grp,
                    &active_nuis,
                    combine_fit::selector::SelectorScope::Nuisances,
                    true,
                )?
            } else {
                combine_fit::selector::resolve_group(&frozen_model, grp, &active_nuis)?
            };
            for p in &targets {
                match *p {
                    combine_fit::selector::ParamRef::Param(k) => {
                        if !frozen_model.constant.contains(&k) {
                            frozen_model.constant.push(k);
                        }
                    }
                    combine_fit::selector::ParamRef::BbBin(b) => {
                        let val = frozen_model.bb_frozen[b].unwrap_or(frozen_model.bb_initial[b]);
                        frozen_model.bb_frozen[b] = Some(val);
                    }
                }
            }
            active_nuis.retain(|p| !targets.contains(p));
            let mut pf = combine_fit::stats::Profile::new(&frozen_model);
            let ys: Vec<f64> = xs.iter().map(|&x| pf.q(x)).collect();
            curves_data.push((format!("Freeze {grp}"), xs.clone(), ys));
            breakdown_labels.push(grp.clone());
        }
        if !active_nuis.is_empty() {
            for p in &active_nuis {
                match *p {
                    combine_fit::selector::ParamRef::Param(k) => {
                        if !frozen_model.constant.contains(&k) {
                            frozen_model.constant.push(k);
                        }
                    }
                    combine_fit::selector::ParamRef::BbBin(b) => {
                        let val = frozen_model.bb_frozen[b].unwrap_or(frozen_model.bb_initial[b]);
                        frozen_model.bb_frozen[b] = Some(val);
                    }
                }
            }
            let mut pf = combine_fit::stats::Profile::new(&frozen_model);
            let ys: Vec<f64> = xs.iter().map(|&x| pf.q(x)).collect();
            curves_data.push(("Stat. only".to_string(), xs.clone(), ys));
            breakdown_labels.push("other".to_string());
        }
        breakdown_labels.push("stat".to_string());
    }

    println!(
        "1D profile scan on {poi}: best fit = {}, range = [{}, {}], {} points ({} curve{})",
        combine_fit::pyfmt::g(best_r, 6),
        combine_fit::pyfmt::g(r_lo, 6),
        combine_fit::pyfmt::g(r_hi, 6),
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
            use combine_fit::plots::{plot_scan, ScanCurve, ScanPlotOptions};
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
            return Err("scan --out: combine-fit was built without the plots feature".into());
        }
    }
    Ok(0)
}

/// `combine-fit plot-scan <scan.json> --out FILE [--breakdown label=file.json] [--title TEXT]`
#[cfg(feature = "plots")]
fn plot_scan_cmd(args: &Args) -> Result<u8, String> {
    use combine_fit::plots::{plot_scan, ScanCurve, ScanPlotOptions};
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
    Err("plot-scan: combine-fit was built without the plots feature".into())
}

/// `combine-fit gof <card> [--toys 200] [--seed 1] [--mass M] [--json gof.json] [--plot gof.pdf]`
fn gof_cmd(args: &Args) -> Result<u8, String> {
    let (_, model) = combine_fit::load(args.card(), args.mass(), &combine_fit::print)?;
    let toys: usize = args.number("--toys", 200usize)?;
    let seed: u64 = args.number("--seed", 1u64)?;
    let mass: f64 = args
        .mass()
        .parse()
        .map_err(|_| format!("--mass: not a valid number: {}", args.mass()))?;
    let summary = combine_fit::combine_cli::saturated_gof(&model, toys, seed, mass)?;
    println!("{}", summary.summary_line());
    if let Some(path) = args.get("--json") {
        summary.write_json(Path::new(path))?;
        println!("wrote {path}");
    }
    if let Some(plot_path) = args.get("--plot") {
        #[cfg(feature = "plots")]
        {
            let res = combine_fit::plots::plot_gof(
                &summary,
                Path::new(plot_path),
                &combine_fit::plots::GofPlotOptions::default(),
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
            return Err("gof --plot: combine-fit was built without the plots feature".into());
        }
    }
    Ok(0)
}

/// `combine-fit plot-gof <gof.json> --out FILE [--mass M] [--title TEXT]`
#[cfg(feature = "plots")]
fn plot_gof_cmd(args: &Args) -> Result<u8, String> {
    let summary = combine_fit::zscore::GofSummary::read_json(Path::new(args.card()), args.get("--mass"))?;
    let out = args.get("--out").expect("checked");
    let opts = combine_fit::plots::GofPlotOptions {
        title: args.get("--title").map(String::from),
        ..Default::default()
    };
    let res = combine_fit::plots::plot_gof(&summary, Path::new(out), &opts)?;
    println!("{}", summary.summary_line());
    println!("wrote {out} ({} bins, {} toys)", res.counts.len(), res.n_toys);
    Ok(0)
}

#[cfg(not(feature = "plots"))]
fn plot_gof_cmd(_: &Args) -> Result<u8, String> {
    Err("plot-gof: combine-fit was built without the plots feature".into())
}

#[cfg(feature = "plots")]
fn plot_limits(args: &Args) -> Result<u8, String> {
    use combine_fit::plots;
    let path = args.card();
    let text = std::fs::read_to_string(path).map_err(|e| format!("{path}: {e}"))?;
    let limits = plots::read_limits(&text).map_err(|e| format!("{path}: {e}"))?;
    let xsec = match args.get("--xsec") {
        Some(p) => Some(plots::XsecTable::read(p, args.number("--br", 1.0)?)?),
        None => None,
    };
    let out = Path::new(args.get("--out").expect("checked"));
    if args.flag("--bands") {
        plots::limit_bands(&limits, out, xsec.as_ref(), args.get("--lumi"))?;
    } else {
        plots::limit_map(
            &limits,
            out,
            xsec.as_ref(),
            args.get("--process").unwrap_or("TChiWZ"),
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
    Err("plot-limits: combine-fit was built without the plots feature".into())
}

fn fit(args: &Args) -> Result<u8, String> {
    let (_, mut model) = combine_fit::load(args.card(), args.mass(), &combine_fit::print)?;
    apply_native_freezes(&mut model, args)?;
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
    let mut res = combine_fit::fit(&model, &fixed, None, &combine_fit::print)?;
    let starts: usize = args.number("--starts", 0)?;
    if starts > 0 {
        let found = combine_fit::find_minima(&model, &fixed, starts, 1, 1.0, &combine_fit::print)?;
        res = found
            .into_iter()
            .next()
            .expect("at least the default start")
            .result;
    }
    println!("\nparameters:\n{}", res.table(None));
    println!(
        "\nleast-constrained directions:\n{}",
        res.weakest_directions(3, 4)
    );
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
        let out = json!({
            "card": args.card(), "fixed": fixed, "converged": res.converged, "message": res.message,
            "nll": res.nll, "edm": res.edm, "warnings": res.warnings, "parameters": parameters, "covariance": covariance,
        });
        write_json(Path::new(path), &out)?;
        println!("\nwrote {path}");
    }
    Ok(if res.converged { 0 } else { 2 })
}

fn main() -> ExitCode {
    let argv: Vec<String> = std::env::args().skip(1).collect();
    // run through a link named `combine`, or as `combine-fit combine ...`: Combine's own command line
    let called = std::env::args().next().unwrap_or_default();
    let as_combine = std::path::Path::new(&called).file_name().is_some_and(|n| n == "combine");
    if as_combine || argv.first().is_some_and(|a| a == "combine") {
        let rest = if as_combine { &argv[..] } else { &argv[1..] };
        return match combine_fit::combine_cli::main(rest) {
            Ok(code) => ExitCode::from(code),
            Err(e) => {
                eprintln!("combine: {e}");
                ExitCode::from(1)
            }
        };
    }
    if argv.is_empty() || argv.iter().any(|a| a == "-h" || a == "--help") {
        println!("{USAGE}");
        return ExitCode::from(if argv.is_empty() { 2 } else { 0 });
    }
    let args = match parse_args(&argv) {
        Ok(args) => args,
        Err(e) => {
            eprintln!("combine-fit: {e}\n\n{USAGE}");
            return ExitCode::from(2);
        }
    };
    match run(&args) {
        Ok(code) => ExitCode::from(code),
        Err(e) => {
            eprintln!("combine-fit: {e}");
            ExitCode::from(1)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn groups_from_toml_and_by_default() {
        let path = std::env::temp_dir().join(format!("combine_fit_groups_{}.toml", std::process::id()));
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
    }

    #[test]
    fn signal_key_carries_the_masses() {
        let text = "bin a\nobservation 3\nbin a a\nprocess SMS_TChiWZ_SMS_300_260 bkg\nprocess 0 1\nrate 1 2\n";
        let card = combine_fit::datacard::parse("x/card.txt", text).unwrap();
        let model = combine_fit::Model::new(&card, None).unwrap();
        assert_eq!(
            signal_key(&card, &model, "x/card.txt"),
            "SMS_TChiWZ_SMS_300_260"
        );
        let card =
            combine_fit::datacard::parse("x/card.txt", &text.replace("SMS_TChiWZ_SMS_300_260", "sig"))
                .unwrap();
        let model = combine_fit::Model::new(&card, None).unwrap();
        assert_eq!(signal_key(&card, &model, "x/card.txt"), "card");
        let card = combine_fit::datacard::parse(
            "x/card.txt",
            &text.replace("SMS_TChiWZ_SMS_300_260", "TChiWZ_300_292p5"),
        )
        .unwrap();
        let model = combine_fit::Model::new(&card, None).unwrap();
        assert_eq!(signal_key(&card, &model, "x/card.txt"), "TChiWZ_300_292p5");
    }

    #[test]
    fn options_belong_to_their_command() {
        let argv = |s: &str| s.split(' ').map(String::from).collect::<Vec<_>>();
        assert!(parse_args(&argv("limits a.txt b.txt --blind --json x.json")).is_ok());
        assert!(parse_args(&argv("fit a.txt --blind")).is_err());
        assert!(parse_args(&argv("diagnostics a.txt")).is_err()); // --out is required
        assert!(parse_args(&argv("fit a.txt b.txt")).is_err());
        let a = parse_args(&argv("fit a.txt --fix r=0 --fix=lumi=1 --freeze lumi --freeze-groups theory")).unwrap();
        assert_eq!(a.all("--fix"), ["r=0", "lumi=1"]);
        assert_eq!(a.all("--freeze"), ["lumi"]);
        assert_eq!(a.all("--freeze-groups"), ["theory"]);
        assert!(parse_args(&argv("diagnostics a.txt --out d --do95 --init-from-bonly --save-norms --freeze bk")).is_ok());
        assert!(parse_args(&argv("combine-cards ch1=a.txt ch2=b.txt --out c.txt --no-prune --xc bad")).is_ok());
        assert!(parse_args(&argv("breakdown a.txt --groups theory,exp --json bd.json")).is_ok());
        assert!(parse_args(&argv("fast-scan a.txt --points 21 --n-sigma 2 --match lumi --fix r=1")).is_ok());
        assert!(parse_args(&argv("postfit-shapes a.txt")).is_err()); // --out is required
        assert!(parse_args(&argv("postfit-shapes a.txt --out shapes.root --toys 10 --covariance --freeze lumi")).is_ok());
        assert!(parse_args(&argv("pulls a.txt --pull-def compatAsym --sort impact --format json --top 5")).is_ok());
        assert!(parse_args(&argv("scan a.txt --points 20 --r-min 0 --r-max 5 --breakdown theory --json s.json")).is_ok());
        assert!(parse_args(&argv("plot-scan s.json")).is_err()); // --out is required
        assert!(parse_args(&argv("plot-scan s.json --out s.pdf --breakdown stat=stat.json --title Scan")).is_ok());
        assert!(parse_args(&argv("gof a.txt --toys 50 --seed 7 --json g.json --plot g.pdf")).is_ok());
        assert!(parse_args(&argv("plot-gof g.json")).is_err()); // --out is required
        assert!(parse_args(&argv("plot-gof g.json --out g.pdf --mass 125 --title GoF")).is_ok());
    }
}
