//! combine-fit command line.
//!
//! ```text
//! combine-fit summary      <card>
//! combine-fit lint         <card> [--max-kappa 3]
//! combine-fit validate     <card> [--json FILE] [--official-json FILE] [--print-level 1] [thresholds]
//! combine-fit fit          <card> [--fix r=0] [--starts N] [--json out.json]
//! combine-fit limits       <card> [<card> ...] [--json limits.json] [--blind] [--cl 0.95]
//! combine-fit significance <card> [<card> ...] [--expected [--expect-signal 1]] [--json out.json]
//! combine-fit diagnostics  <card> --out DIR [--toys 200] [--groups groups.toml] [--skip-sb] [--no-plots]
//! combine-fit impacts      <card> --out DIR [--r-min 0] [--expected [--expect-signal 1]] [--top 30]
//! combine-fit plot-limits  <limits.json> --out FILE [--xsec xsec.csv] [--process TChiWZ] [--bands] [--expected-only]
//! ```
//!
//! `validate` makes CombineHarvester's ValidateDatacards checks (and writes its `validation.json`), lists every error
//! Combine would stop on, and checks the model (flat directions, data without background, autoMCStats).
//!
//! `fit` prints every step (minimiser, Newton refinement, Hessian), the parameters, the least-constrained
//! directions, and any warnings. With `--starts N` it also fits from N random starting points and lists every
//! distinct minimum, best first: more than one means a single fit can stop in the wrong place.
//!
//! `limits` and `significance` follow Combine's AsymptoticLimits and Significance; `diagnostics` its FitDiagnostics
//! (+ the framework's pre/post-fit CSV, z-scores, pulls and stack plots); `impacts` combineTool's Impacts.
//! Every JSON written is keyed by the card's signal process (several cards make one file, as CollectLimits does).

use std::path::{Path, PathBuf};
use std::process::ExitCode;

use serde_json::{json, Map, Value};

const USAGE: &str = "\
usage: combine-fit <command> <card> [options]

  combine-fit summary      <card>
  combine-fit lint         <card> [--max-kappa 3]
  combine-fit validate     <card> [--json FILE] [--official-json FILE] [--print-level 1] [--check-uncert-over 0.1]
                           [--report-sig-under 0.001] [--report-bin-err-over 2] [--max-kappa 3]
  combine-fit fit          <card> [--fix r=0] [--starts N] [--json out.json]
  combine-fit limits       <card> [<card> ...] [--json limits.json] [--blind] [--cl 0.95]
  combine-fit significance <card> [<card> ...] [--expected [--expect-signal 1]] [--json out.json]
  combine-fit combine      -M <method> <card> [combine's flags]   (also: a link to combine-fit named combine)
  combine-fit diagnostics  <card> --out DIR [--toys 200] [--groups groups.toml] [--skip-sb] [--robust-hesse] [--no-plots]
  combine-fit impacts      <card> --out DIR [--r-min 0] [--expected [--expect-signal 1]] [--top 30]
  combine-fit plot-limits  <limits.json> --out FILE [--xsec xsec.csv] [--br 1] [--process TChiWZ] [--bands]
                           [--expected-only] [--lumi TEXT] [--note TEXT]

options:
  --mass M            value of $MASS in shapes lines (default 120; every command but plot-limits)
  --max-kappa K       lint, validate: report lnN factors beyond xK (default 3)
  --fix name=value    fit: hold a parameter, e.g. r=0 for a background-only fit (repeatable)
  --starts N          fit: also fit from N random starting points and list every distinct minimum
  --json FILE         fit, limits, significance, validate: write the result here
  --official-json F   validate: write ValidateDatacards.py's validation.json (its eleven checks) here
  --print-level N     validate: 0 nothing, 1 counts (default), 2 and 3 more detail, as ValidateDatacards.py
  --check-uncert-over X    validate: largeNormEff above this fraction (default 0.1, as --checkUncertOver)
  --report-sig-under X     validate: smallSignalProc below this fraction (default 0.001, as --reportSigUnder)
  --report-bin-err-over X  validate: largeBinError above this relative error (default 2, as --reportBinErrOver)
  --cl CL             limits: confidence level (default 0.95)
  --blind             limits: expected only, from the pre-fit Asimov (Combine's --run blind)
  --expected          significance, impacts: on the Asimov dataset with r = --expect-signal (Combine's -t -1)
  --expect-signal R   the r of that Asimov dataset (default 1)
  --out DIR|FILE      diagnostics, impacts: output directory; plot-limits: the plot (.png, .svg or .pdf)
  --toys N            diagnostics: yield uncertainties from N parameter draws (Combine uses 200)
  --groups FILE       diagnostics: TOML, [[group]] name, include, exclude (bin globs);
                      [[merge]] name, include, exclude (process globs)
  --skip-sb           diagnostics: background-only fit only
  --no-plots          diagnostics: no stack or pull plots
  --format F          diagnostics, impacts: the plots' format, pdf (default), png or svg
  --r-min R           impacts: lower bound of r (default 0)
  --top N             impacts: parameters in the plot (default 30)
  --xsec FILE         plot-limits: CSV of mass,xsec [fb] for the parent (exponential interpolation, as XsecTool)
  --br B              plot-limits: branching fraction applied to the cross-section (default 1)
  --process P         plot-limits: axis labels and ranges: TChiWZ (default), TSlepSlep, generic
  --bands             plot-limits: 1D plot of the bands against dM instead of the 2D map
  --expected-only     plot-limits: no observed limit
  --lumi TEXT         plot-limits: e.g. \"138 fb$^{-1}$ (13 TeV)\"
  --note TEXT         plot-limits: small red note in the corner (e.g. 'demonstration')

`validate` makes the eleven checks of CombineHarvester's ValidateDatacards.py on the numbers CombineHarvester holds,
lists every error text2workspace.py would stop on (with line numbers), and checks the model itself; it exits with 1
when there is an error.
`fit` prints every step (minimiser, Newton refinement, Hessian), the parameters, the least-constrained
directions, and any warnings. More than one minimum means a single fit can stop in the wrong place.
`limits` and `significance` follow Combine's AsymptoticLimits and Significance; `diagnostics` its FitDiagnostics
(+ the framework's pre/post-fit CSV, z-scores, pulls and stack plots); `impacts` combineTool's Impacts.
Every JSON written is keyed by the card's signal process (several cards make one file, as CollectLimits does).";

/// The commands, and the options each takes: (name, takes a value).
const COMMANDS: [(&str, &[(&str, bool)]); 9] = [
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
    let many = matches!(command.as_str(), "limits" | "significance");
    match (args.positional.len(), many) {
        (0, _) => return Err(format!("{command}: expected a card")),
        (1, _) | (_, true) => {}
        _ => return Err(format!("{command}: expected one card")),
    }
    for required in ["diagnostics", "impacts", "plot-limits"] {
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
        _ => fit(args),
    }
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
    let (_, model) = combine_fit::load(args.card(), args.mass(), &combine_fit::print)?;
    let out = PathBuf::from(args.get("--out").expect("checked"));
    std::fs::create_dir_all(&out).map_err(|e| format!("{}: {e}", out.display()))?;
    let diag = combine_fit::diagnostics::fit_diagnostics_with(
        &model,
        args.number("--toys", 0)?,
        1,
        args.flag("--skip-sb"),
        args.flag("--robust-hesse"),
        &combine_fit::print,
    )?;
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
    let (_, model) = combine_fit::load(args.card(), args.mass(), &combine_fit::print)?;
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
            .map(|i| format!("Bin_Run2_2L_Gold_{}J_x", i % 2))
            .collect();
        let (by_region, _) = super::groups(None, &bins).unwrap();
        assert_eq!(by_region.len(), 2);
        assert_eq!(
            by_region[0].include,
            ["Bin_Run2_2L_Gold_0J_*", "Bin_Run2_2L_Gold_0J"]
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
        let a = parse_args(&argv("fit a.txt --fix r=0 --fix=lumi=1")).unwrap();
        assert_eq!(a.all("--fix"), ["r=0", "lumi=1"]);
    }
}
