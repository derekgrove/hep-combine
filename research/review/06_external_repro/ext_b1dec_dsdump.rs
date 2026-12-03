//! External review (b1dec): dump every variable, dataset column and RooDataHist bin of one workspace as JSON,
//! for an exact cross-check against an independent reading (uproot / pyscan).
//! Usage: ext_b1dec_dsdump <file.root> [ws]
use combine_fit::workspace::{read_rooworkspace, RooBinning};
use serde_json::{json, Map, Value as J};
use std::path::Path;

fn f(x: f64) -> J {
    if x.is_finite() { json!(x) } else { json!(format!("{x}")) }
}
fn fv(v: &[f64]) -> J {
    J::Array(v.iter().map(|x| f(*x)).collect())
}

fn main() {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let g = match read_rooworkspace(Path::new(&a[0]), a.get(1).map(String::as_str)) {
        Ok(g) => g,
        Err(e) => {
            println!("{}", json!({ "error": e }));
            return;
        }
    };
    let mut vars = Map::new();
    for (n, v) in &g.variables {
        let bins = match &v.bins {
            Some(RooBinning::Uniform { nbins, lo, hi }) => json!({"uniform": [nbins, f(*lo), f(*hi)]}),
            Some(RooBinning::Variable { edges }) => json!({"edges": fv(edges)}),
            None => J::Null,
        };
        vars.insert(n.clone(), json!({"value": f(v.value), "min": f(v.min), "max": f(v.max), "error": f(v.error), "constant": v.constant, "bins": bins}));
    }
    let mut ds = Map::new();
    for (n, d) in &g.datasets {
        let cols: Map<String, J> = d.observables.iter().cloned().zip(d.columns.iter().map(|c| fv(c))).collect();
        let cats: Map<String, J> = d.cat_columns.iter().map(|(n, c)| (n.clone(), json!(c))).collect();
        ds.insert(n.clone(), json!({"num_entries": d.num_entries, "sum_weights": f(d.sum_weights), "columns": cols, "cats": cats, "weights": d.weights.as_ref().map(|w| fv(w))}));
    }
    let mut dh = Map::new();
    for (n, h) in &g.data_hists {
        dh.insert(n.clone(), json!({"observables": h.observables, "edges": h.bin_edges.iter().map(|e| fv(e)).collect::<Vec<_>>(), "weights": fv(&h.weights), "sumw2": fv(&h.sumw2), "sum_entries": f(h.sum_entries)}));
    }
    println!("{}", json!({"variables": vars, "datasets": ds, "data_hists": dh}));
}
