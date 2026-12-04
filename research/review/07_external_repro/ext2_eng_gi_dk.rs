//! T1/eng: global impacts dense (`fit`) vs matrix-free (`fit_krylov`) with a widened POI range.
//! usage: eng_gi_dk <card> <mass> <r_lo> <r_hi> [top=20]
use combine_fit::global_impacts::*;
use std::time::Instant;
fn main() {
    let a: Vec<String> = std::env::args().collect();
    let (_c, mut model) = combine_fit::load(&a[1], &a[2], &combine_fit::quiet).expect("load");
    let poi = model.primary_poi();
    model.bounds[poi] = (a[3].parse().unwrap(), a[4].parse().unwrap());
    let top: usize = a.get(5).map(|s| s.parse().unwrap()).unwrap_or(20);
    let rn = model.names[poi].clone();
    let t = Instant::now();
    let f = combine_fit::fit(&model, &[], None, &combine_fit::quiet).expect("fit");
    let gd = global_observable_impacts_from_fit(&model, &f, &rn).expect("gd");
    let td = t.elapsed().as_secs_f64();
    let t = Instant::now();
    let k = combine_fit::krylov::fit_krylov(&model, &[], None, &combine_fit::krylov::KrylovOptions::default(), &combine_fit::quiet).expect("k");
    let gk = global_observable_impacts_from_krylov(&model, &k, &rn).expect("gk");
    let tk = t.elapsed().as_secs_f64();
    println!("dense : r {:+.6} ± {:.6} stat {:.6} nuis {:.6} BB {:.6} closure {:.2e} | fit conv {} at_bound {:?} | {td:.1}s (under load)", gd.poi_value, gd.poi_error, gd.data_stat, gd.total_nuisance_syst, gd.total_bb_mc_stat, gd.closure_residual, f.converged, f.at_bound);
    println!("krylov: r {:+.6} ± {:.6} stat {:.6} nuis {:.6} BB {:.6} closure {:.2e} | kfit conv {} at_bound {:?} | {tk:.1}s (under load)", gk.poi_value, gk.poi_error, gk.data_stat, gk.total_nuisance_syst, gk.total_bb_mc_stat, gk.closure_residual, k.converged, k.at_bound);
    let all = |g: &GlobalObservableImpacts| {
        let mut v: Vec<(String, f64)> = g.nuisances.iter().chain(&g.bb_impacts).map(|e| (e.name.clone(), e.impact)).collect();
        v.sort_by(|x, y| y.1.abs().total_cmp(&x.1.abs()));
        v
    };
    let (vd, vk) = (all(&gd), all(&gk));
    let mut maxrel: f64 = 0.0;
    for (n, x) in &vd {
        if let Some((_, y)) = vk.iter().find(|(m, _)| m == n) {
            if x.abs() > 1e-3 * gd.poi_error { maxrel = maxrel.max((x - y).abs() / x.abs()); }
        }
    }
    let same_rank = (0..top.min(vd.len())).filter(|&i| vd[i].0 == vk[i].0).count();
    println!("entries {} / {}; max rel diff (entries > 1e-3 sigma) {:.3e}; top-{top} same rank {same_rank}/{top}", vd.len(), vk.len(), maxrel);
    for i in 0..top.min(vd.len()) {
        println!("{:2} {:<34} {:+.6} | {:<34} {:+.6}", i + 1, vd[i].0, vd[i].1, vk[i].0, vk[i].1);
    }
}
