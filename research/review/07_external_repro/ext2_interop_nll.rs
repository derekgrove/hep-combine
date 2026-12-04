// T5 interop harness: evaluate a combine-fit model (datacard, pyhf JSON or HS3 JSON) at queried points.
// Usage: interop_nll <input> [--mass M]   then queries on stdin, one per line:
//   names                       -> parameter names, bounds, initial, constant
//   nll  p=v q=w ...            -> Model::nll at initial values with overrides (BB-lite analytically profiled)
//   prof p=v q=w ...            -> conditional fit (others profiled); nll and point
//   fit                         -> global fit
//   cls r                       -> single_point(r): observed CLs and expected CLs band (qtilde, CLs)
//   limits                      -> asymptotic observed + expected limits (a-posteriori Asimov)
// Output: one JSON object per line.
use combine_fit::hs3;
use combine_fit::stats::{self, LimitsOptions};
use combine_fit::Model;
use serde_json::json;
use std::io::BufRead;

fn load(path: &str, mass: &str) -> Model {
    let lower = path.to_ascii_lowercase();
    if lower.ends_with(".json") {
        let txt = std::fs::read_to_string(path).unwrap();
        let v: serde_json::Value = serde_json::from_str(&txt).unwrap();
        if v.get("channels").is_some() {
            return hs3::import_pyhf_json(&txt).unwrap_or_else(|e| panic!("import_pyhf_json: {e}"));
        }
        return hs3::import_model_from_hs3_json(&txt).unwrap_or_else(|e| panic!("import_hs3: {e}"));
    }
    combine_fit::load(path, mass, &combine_fit::quiet).unwrap().1
}

fn parse_kv(toks: &[&str]) -> Vec<(String, f64)> {
    toks.iter()
        .map(|t| {
            let (k, v) = t.split_once('=').unwrap();
            (k.to_string(), v.parse::<f64>().unwrap())
        })
        .collect()
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let path = &args[1];
    let mass = if args.len() > 3 && args[2] == "--mass" { args[3].clone() } else { "120".to_string() };
    let model = load(path, &mass);
    let stdin = std::io::stdin();
    for line in stdin.lock().lines() {
        let line = line.unwrap();
        let toks: Vec<&str> = line.split_whitespace().collect();
        if toks.is_empty() {
            continue;
        }
        let out = match toks[0] {
            "names" => json!({
                "q": "names", "names": model.names, "initial": model.initial,
                "bounds": model.bounds.iter().map(|b| vec![b.0, b.1]).collect::<Vec<_>>(),
                "constant": model.constant, "poi": model.poi, "n_bins": model.bins.len(),
                "bb": model.bb.iter().filter(|&&b| b).count(),
                "constraints": model.constraints.iter().map(|c| json!([model.names[c.index], c.mean, c.sigma_down, c.sigma_up])).collect::<Vec<_>>(),
                "poisson": model.poisson.iter().map(|&k| model.names[k].clone()).collect::<Vec<_>>(),
            }),
            "nll" => {
                let mut p = model.initial.clone();
                for (k, v) in parse_kv(&toks[1..]) {
                    p[model.index(&k)] = v;
                }
                json!({"q": line, "nll": model.nll(&p)})
            }
            "prof" => {
                let fixed = parse_kv(&toks[1..]);
                match combine_fit::fit(&model, &fixed, None, &combine_fit::quiet) {
                    Ok(r) => json!({"q": line, "nll": r.nll, "point": r.point, "converged": r.converged}),
                    Err(e) => json!({"q": line, "err": e}),
                }
            }
            "fit" => match combine_fit::fit(&model, &[], None, &combine_fit::quiet) {
                Ok(r) => json!({"q": "fit", "nll": r.nll, "point": r.point, "names": model.names,
                    "errors": r.errors, "free": r.names, "converged": r.converged}),
                Err(e) => json!({"q": "fit", "err": e}),
            },
            "cls" => {
                let r: f64 = toks[1].parse().unwrap();
                match stats::single_point(&model, r, &LimitsOptions::default(), &combine_fit::quiet) {
                    Ok(s) => json!({"q": line, "cls": s.cls, "clsb": s.clsb, "clb": s.clb, "expected": s.expected}),
                    Err(e) => json!({"q": line, "err": e}),
                }
            }
            "limits" => match stats::limits(&model, 0.95, false, true, &combine_fit::quiet) {
                Ok(l) => json!({"q": "limits", "obs": l.observed, "exp": l.expected}),
                Err(e) => json!({"q": "limits", "err": e}),
            },
            other => json!({"q": other, "err": "unknown query"}),
        };
        println!("{out}");
    }
}
