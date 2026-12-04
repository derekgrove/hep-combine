//! bnb track: property checks of auto_rebin_histogram / apply_rebin_map (src/cards/tools.rs:683-890).
use combine_fit::cards::tools::{apply_rebin_map, auto_rebin_histogram, AutoRebinOptions, MergeDirection};
use combine_fit::fit::Rng;
use std::cell::RefCell;
thread_local!(static ROUND: RefCell<usize> = RefCell::new(0));
fn unsafe_rounding_only(_x: &mut i32) {}
fn main() {
    let mut rng = Rng::new(20261203);
    let (mut n_ok, mut bad) = (0usize, Vec::<String>::new());
    let dirs = [MergeDirection::HighToLow, MergeDirection::LowToHigh, MergeDirection::LowestContentFirst];
    for it in 0..20000 {
        let n = 1 + (rng.uniform() * 40.0) as usize;
        let mut edges = vec![0.0];
        for _ in 0..n { let w = 0.1 + rng.uniform() * 5.0; edges.push(edges.last().unwrap() + w); }
        let mut c = Vec::new(); let mut s2 = Vec::new();
        for _ in 0..n {
            let u = rng.uniform();
            let v = if u < 0.1 { 0.0 } else if u < 0.2 { -rng.uniform() * 3.0 } else { rng.uniform().powi(3) * 200.0 };
            c.push(v);
            s2.push(if v == 0.0 && rng.uniform() < 0.5 { 0.0 } else { v.abs() * (0.05 + rng.uniform() * 3.0) });
        }
        let opts = AutoRebinOptions {
            min_yield: if rng.uniform() < 0.5 { 0.0 } else { rng.uniform() * 20.0 },
            max_rel_err: if rng.uniform() < 0.2 { f64::INFINITY } else { 0.05 + rng.uniform() * 0.5 },
            min_bins: 1 + (rng.uniform() * 3.0) as usize,
            direction: dirs[it % 3],
        };
        let r = match auto_rebin_histogram(&edges, &c, &s2, &opts) { Ok(r) => r, Err(e) => { bad.push(format!("it{it} err {e}")); continue; } };
        let tc: f64 = c.iter().sum(); let ts: f64 = s2.iter().sum();
        let scale = c.iter().map(|x| x.abs()).sum::<f64>().max(1.0);
        let mut msgs = Vec::new();
        if (r.total_count() - tc).abs() > 1e-12 * scale { msgs.push(format!("count {} vs {}", r.total_count(), tc)); }
        if (r.total_sumw2() - ts).abs() > 1e-12 * ts.max(1.0) { msgs.push("sumw2".into()); }
        if r.edges.first() != edges.first() || r.edges.last() != edges.last() || r.edges.len() != r.counts.len() + 1 { msgs.push("edges".into()); }
        if !(r.all_pass(&opts) || r.n_bins() <= opts.min_bins) { msgs.push(format!("stopped with failing bins n={} min_bins={}", r.n_bins(), opts.min_bins)); }
        if n >= opts.min_bins && r.n_bins() < opts.min_bins { msgs.push("below min_bins".into()); }
        // map applied to the same histogram reproduces the result exactly
        match apply_rebin_map(&edges, &c, &s2, &r.merge_map) {
            Ok(a) => {
                let dc = a.counts.iter().zip(&r.counts).map(|(x, y)| (x - y).abs()).fold(0.0, f64::max);
                let ds = a.sumw2.iter().zip(&r.sumw2).map(|(x, y)| (x - y).abs()).fold(0.0, f64::max);
                if a.edges != r.edges || a.counts.len() != r.counts.len() { msgs.push("apply_rebin_map structure mismatch".into()); }
                else if dc > 1e-12 * scale || ds > 1e-12 * ts.max(1.0) { msgs.push(format!("apply_rebin_map value mismatch {dc:e} {ds:e}")); }
                else if dc > 0.0 || ds > 0.0 { unsafe_rounding_only(&mut 0); ROUND.with(|r| *r.borrow_mut() += 1); }
            }
            Err(e) => msgs.push(format!("apply err {e}")),
        }
        // variance of merged bin = sum of variances (quadrature for errors)
        for (k, &(a, b)) in r.groups.iter().enumerate() {
            let sv: f64 = s2[a..b].iter().sum();
            if (r.sumw2[k] - sv).abs() > 1e-12 * sv.max(1.0) { msgs.push("group sumw2".into()); break; }
        }
        if msgs.is_empty() { n_ok += 1 } else { bad.push(format!("it{it} n={n} {:?}: {}", opts, msgs.join("; "))); }
    }
    println!("checked 20000 random histograms: ok {n_ok}, failures {}", bad.len());
    ROUND.with(|r| println!("  (of the ok ones, {} differ from apply_rebin_map only by floating-point rounding <= 1e-12 relative)", r.borrow()));
    for b in bad.iter().take(10) { println!("  {b}"); }
    // apply_rebin_map does not check that the template's edges match the map's source edges:
    let src = [0.0, 1.0, 2.0, 3.0];
    let other = [0.0, 5.0, 6.0, 100.0];
    let r = auto_rebin_histogram(&src, &[1.0, 1.0, 100.0], &[1.0, 1.0, 100.0], &AutoRebinOptions { max_rel_err: 0.5, ..Default::default() }).unwrap();
    let a = apply_rebin_map(&other, &[1.0, 2.0, 3.0], &[1.0, 2.0, 3.0], &r.merge_map);
    println!("map {:?} applied to a template with DIFFERENT edges {:?}: {:?}", r.merge_map, other, a.map(|x| (x.edges, x.counts)));
}
