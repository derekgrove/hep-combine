//! cardfit command line.
//!
//! ```text
//! cardfit summary <card>
//! cardfit lint    <card> [--max-kappa 3]
//! cardfit fit     <card> [--fix r=0] [--starts N] [--json out.json]
//! ```
//!
//! `fit` prints every step (minimiser, Newton refinement, Hessian), the parameters, the least-constrained
//! directions, and any warnings. With `--starts N` it also fits from N random starting points and lists every
//! distinct minimum, best first: more than one means a single fit can stop in the wrong place.

use std::process::ExitCode;

use serde_json::{json, Map, Value};

const USAGE: &str = "\
usage: cardfit <summary|lint|fit> <card> [options]

  cardfit summary <card>
  cardfit lint    <card> [--max-kappa 3]
  cardfit fit     <card> [--fix r=0] [--starts N] [--json out.json]

options:
  --mass M          value of $MASS in shapes lines (default 120)
  --max-kappa K     lint: report lnN factors beyond xK (default 3)
  --fix name=value  fit: hold a parameter, e.g. r=0 for a background-only fit (repeatable)
  --starts N        fit: also fit from N random starting points and list every distinct minimum
  --json FILE       fit: write the result here

`fit` prints every step (minimiser, Newton refinement, Hessian), the parameters, the least-constrained
directions, and any warnings. More than one minimum means a single fit can stop in the wrong place.";

/// The command line, read.
struct Args {
    command: String,
    card: String,
    mass: String,
    max_kappa: f64,
    fix: Vec<(String, f64)>,
    starts: usize,
    json: Option<String>,
}

fn parse_args(argv: &[String]) -> Result<Args, String> {
    let mut positional = Vec::new();
    let mut args = Args {
        command: String::new(),
        card: String::new(),
        mass: "120".into(),
        max_kappa: 3.0,
        fix: Vec::new(),
        starts: 0,
        json: None,
    };
    let mut i = 0;
    while i < argv.len() {
        let word = &argv[i];
        if !word.starts_with("--") {
            positional.push(word.clone());
            i += 1;
            continue;
        }
        // --name value, or --name=value
        let (name, value) = match word.split_once('=') {
            Some((n, v)) => (n.to_string(), v.to_string()),
            None => {
                i += 1;
                let value = argv.get(i).ok_or_else(|| format!("{word} needs a value"))?;
                (word.clone(), value.clone())
            }
        };
        i += 1;
        match name.as_str() {
            "--mass" => args.mass = value,
            "--max-kappa" => {
                args.max_kappa = value
                    .parse()
                    .map_err(|_| format!("--max-kappa: not a number: {value}"))?
            }
            "--fix" => {
                let (n, v) = value
                    .split_once('=')
                    .ok_or_else(|| format!("--fix wants name=value, got {value}"))?;
                args.fix.push((
                    n.to_string(),
                    v.parse()
                        .map_err(|_| format!("--fix {n}: not a number: {v}"))?,
                ));
            }
            "--starts" => {
                args.starts = value
                    .parse()
                    .map_err(|_| format!("--starts: not a count: {value}"))?
            }
            "--json" => args.json = Some(value),
            _ => return Err(format!("unknown option {name}")),
        }
    }
    let [command, card] = positional.as_slice() else {
        return Err("expected a command and a card".into());
    };
    if !matches!(command.as_str(), "summary" | "lint" | "fit") {
        return Err(format!("unknown command {command}"));
    }
    if command != "fit" && (!args.fix.is_empty() || args.starts > 0 || args.json.is_some()) {
        return Err("--fix, --starts and --json are options of fit".into());
    }
    args.command = command.clone();
    args.card = card.clone();
    Ok(args)
}

fn run(args: &Args) -> Result<u8, String> {
    if args.command == "summary" {
        println!(
            "{}",
            cardfit::read(&args.card)
                .map_err(|e| e.to_string())?
                .summary()
        );
        return Ok(0);
    }
    let (card, model) = cardfit::load(&args.card, &args.mass, &cardfit::print)?;
    if args.command == "lint" {
        let findings = cardfit::lint::lint(&model, args.max_kappa, 5);
        println!("{}", card.summary());
        if findings.is_empty() {
            println!("no findings");
        } else {
            println!(
                "{}",
                findings
                    .iter()
                    .map(|f| format!("- {f}"))
                    .collect::<Vec<_>>()
                    .join("\n")
            );
        }
        return Ok(if findings.is_empty() { 0 } else { 1 });
    }

    let mut res = cardfit::fit(&model, &args.fix, None, &cardfit::print)?;
    if args.starts > 0 {
        let found = cardfit::find_minima(&model, &args.fix, args.starts, 1, 1.0, &cardfit::print)?;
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
    if let Some(path) = &args.json {
        let mut parameters = Map::new();
        for (i, name) in res.names.iter().enumerate() {
            parameters.insert(
                name.clone(),
                json!({"value": res.values[i], "error": res.errors[i]}),
            );
        }
        let fixed: Map<String, Value> = args
            .fix
            .iter()
            .map(|(n, v)| (n.clone(), json!(v)))
            .collect();
        let n = res.names.len();
        let covariance: Vec<Vec<f64>> = (0..n)
            .map(|r| (0..n).map(|c| res.covariance[(r, c)]).collect())
            .collect();
        let out = json!({
            "card": args.card, "fixed": fixed, "converged": res.converged, "message": res.message,
            "nll": res.nll, "edm": res.edm, "warnings": res.warnings, "parameters": parameters, "covariance": covariance,
        });
        let text = serde_json::to_string_pretty(&out).map_err(|e| e.to_string())?;
        std::fs::write(path, text + "\n").map_err(|e| format!("{path}: {e}"))?;
        println!("\nwrote {path}");
    }
    Ok(if res.converged { 0 } else { 2 })
}

fn main() -> ExitCode {
    let argv: Vec<String> = std::env::args().skip(1).collect();
    if argv.is_empty() || argv.iter().any(|a| a == "-h" || a == "--help") {
        println!("{USAGE}");
        return ExitCode::from(if argv.is_empty() { 2 } else { 0 });
    }
    let args = match parse_args(&argv) {
        Ok(args) => args,
        Err(e) => {
            eprintln!("cardfit: {e}\n\n{USAGE}");
            return ExitCode::from(2);
        }
    };
    match run(&args) {
        Ok(code) => ExitCode::from(code),
        Err(e) => {
            eprintln!("cardfit: {e}");
            ExitCode::from(1)
        }
    }
}
