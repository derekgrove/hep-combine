// T5 interop: simplified-likelihood probe.
//   interop_sl extract <card> <ntoys> <seed> [--limits]   fit r=0 like the CLI, extract, print SL + fit + optional limits
//   interop_sl json <sl.json> [--limits]                   build SLv1/SLv2 from a JSON payload, print coefficients
// Output: JSON lines.
use combine_fit::simplified::{extract_simplified_likelihood, SimplifiedLikelihood, Slv2Likelihood};
use serde_json::json;

fn coeffs(sl: &SimplifiedLikelihood) -> serde_json::Value {
    match Slv2Likelihood::new(sl) {
        Ok(s2) => {
            let (m1, m2, m3) = s2.reproduced_moments();
            let rho: Vec<Vec<f64>> = (0..s2.rho.nrows()).map(|i| (0..s2.rho.ncols()).map(|j| s2.rho[(i, j)]).collect()).collect();
            let m2v: Vec<Vec<f64>> = (0..m2.nrows()).map(|i| (0..m2.ncols()).map(|j| m2[(i, j)]).collect()).collect();
            json!({"a": s2.a, "b": s2.b, "c": s2.c, "rho": rho, "rep_m1": m1, "rep_m2": m2v, "rep_m3": m3})
        }
        Err(e) => json!({"slv2_err": e}),
    }
}

fn limits(sl: &SimplifiedLikelihood) -> serde_json::Value {
    let l1 = sl.to_slv1().and_then(|s| s.limits(0.95, false, true));
    let l2 = sl.to_slv2().and_then(|s| s.limits(0.95, false, true));
    let f1 = sl.to_slv1().and_then(|s| s.fit(None)).map(|f| f.point.last().copied());
    let f2 = sl.to_slv2().and_then(|s| s.fit(None)).map(|f| f.point.last().copied());
    json!({
        "slv1": l1.as_ref().map(|l| json!({"obs": l.observed, "exp": l.expected})).unwrap_or_else(|e| json!({"err": e})),
        "slv2": l2.as_ref().map(|l| json!({"obs": l.observed, "exp": l.expected})).unwrap_or_else(|e| json!({"err": e})),
        "slv1_rhat": f1.unwrap_or(None), "slv2_rhat": f2.unwrap_or(None),
    })
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let want_limits = a.iter().any(|x| x == "--limits");
    match a[1].as_str() {
        "extract" => {
            let (_, model) = combine_fit::load(&a[2], "120", &combine_fit::quiet).unwrap();
            let ntoys: usize = a[3].parse().unwrap();
            let seed: u64 = a[4].parse().unwrap();
            let bfit = combine_fit::fit(&model, &[(model.poi.clone(), 0.0)], None, &combine_fit::quiet).unwrap();
            let cov = combine_fit::diagnostics::full_covariance(&model, &bfit);
            let covd: Vec<Vec<f64>> = (0..cov.nrows()).map(|i| (0..cov.ncols()).map(|j| cov[(i, j)]).collect()).collect();
            let t0 = std::time::Instant::now();
            let sl = extract_simplified_likelihood(&model, &bfit, ntoys, seed);
            let secs = t0.elapsed().as_secs_f64();
            match sl {
                Ok(sl) => {
                    let mut out = json!({"names": model.names, "point": bfit.point, "cov": covd, "secs": secs,
                        "sl": sl.to_json_value(), "coeffs": coeffs(&sl)});
                    if want_limits {
                        out["limits"] = limits(&sl);
                        let full = combine_fit::stats::limits(&model, 0.95, false, true, &combine_fit::quiet)
                            .map(|l| json!({"obs": l.observed, "exp": l.expected})).unwrap_or_else(|e| json!({"err": e}));
                        out["full"] = full;
                        let ff = combine_fit::fit(&model, &[], None, &combine_fit::quiet).map(|f| f.point[model.primary_poi()]);
                        out["full_rhat"] = json!(ff.ok());
                    }
                    println!("{out}");
                }
                Err(e) => println!("{}", json!({"extract_err": e})),
            }
        }
        "json" => {
            let txt = std::fs::read_to_string(&a[2]).unwrap();
            match SimplifiedLikelihood::from_json(&txt) {
                Ok(sl) => {
                    let mut out = json!({"coeffs": coeffs(&sl)});
                    if want_limits {
                        out["limits"] = limits(&sl);
                    }
                    println!("{out}");
                }
                Err(e) => println!("{}", json!({"from_json_err": e})),
            }
        }
        _ => panic!("mode"),
    }
}
