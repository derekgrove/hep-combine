//! External review repro for REV-STAT-04(a): MultiDimFit outputs after a deeper minimum is found.
//! usage: ext_p0stat_dw <card> <r_start>
use combine_fit::multidim::{multi_dim_fit, MultiDimAlgo, MultiDimOptions};
fn main() {
    let a: Vec<String> = std::env::args().collect();
    let (_c, mut model) = combine_fit::load(&a[1], "125", &combine_fit::quiet).expect("load");
    let r0: f64 = a[2].parse().unwrap();
    let ri = model.names.iter().position(|n| n == "r").unwrap();
    model.bounds[ri] = (-1.0, 5.0);
    model.initial[ri] = r0;
    if let Some(mi) = model.names.iter().position(|n| n == "m") { if !model.pois.contains(&mi) { model.pois.push(mi); } }
    println!("pois: {:?}", model.pois.iter().map(|&k| model.names[k].clone()).collect::<Vec<_>>());
    // truth: profile NLL in r (other params profiled)
    let mut prof = Vec::new();
    let n = 1201;
    for i in 0..n {
        let r = -1.0 + 6.0 * i as f64 / (n - 1) as f64;
        let mut st = model.initial.clone(); st[ri] = r;
        let f = combine_fit::fit::fit_with(&model, &[("r".into(), r)], Some(&st), 1e-8, 50, &combine_fit::quiet).unwrap();
        prof.push((r, f.nll));
    }
    let (rg, ng) = prof.iter().cloned().fold((0.0, f64::INFINITY), |b, x| if x.1 < b.1 { x } else { b });
    // 68% crossings around global min (dNLL = 0.5), contiguous region
    let gi = prof.iter().position(|x| x.0 == rg).unwrap();
    let mut lo = gi; while lo > 0 && prof[lo].1 - ng < 0.5 { lo -= 1; }
    let mut hi = gi; while hi + 1 < n && prof[hi].1 - ng < 0.5 { hi += 1; }
    println!("TRUTH profile scan (step 0.005): global min r={rg:.4} nll={ng:.6}; 68% interval [{:.4}, {:.4}]", prof[lo].0, prof[hi].0);
    for lvl in [1.0_f64, 2.2957, 5.9915] { let inr: Vec<f64> = prof.iter().filter(|x| 2.0*(x.1-ng) < lvl).map(|x| x.0).collect(); println!("TRUTH set 2dNLL<{lvl}: r in [{:.4}, {:.4}] (profiled over all other params incl. m)", inr[0], inr[inr.len()-1]); }
    // local min near start
    let li = prof.iter().enumerate().filter(|(_, x)| (x.0 - r0).abs() < 0.6).min_by(|a, b| a.1 .1.partial_cmp(&b.1 .1).unwrap()).unwrap().0;
    println!("TRUTH local min near start: r={:.4} nll={:.6} (dNLL vs global {:.4})", prof[li].0, prof[li].1, prof[li].1 - ng);
    let f0 = combine_fit::fit::fit_with(&model, &[], None, 1e-6, 50, &combine_fit::quiet).unwrap();
    println!("plain fit from start: r={:.4} nll={:.6}", f0.point[ri], f0.nll);
    let algos: Vec<(MultiDimAlgo, Vec<String>)> = vec![
        (MultiDimAlgo::Singles, vec!["r".into()]),
        (MultiDimAlgo::Impact("bkgsys".into()), vec!["r".into()]),
        (MultiDimAlgo::Contour2D, vec!["r".into(), "m".into()]),
    ];
    for (algo, pars) in algos {
        let opts = MultiDimOptions { algo: algo.clone(), parameters: pars, points: 20, ..Default::default() };
        println!("\n===== {:?} =====", algo);
        match multi_dim_fit(&model, &opts, &combine_fit::quiet) {
            Err(e) => println!("ERR {e}"),
            Ok(res) => {
                println!("best_poi_values={:?} best_nll={:.6} ndof={}", res.best_poi_values, res.best_nll, res.ndof());
                for w in &res.warnings { println!("warning: {w}"); }
                for s in &res.singles_intervals { println!("singles: {} best={:.4} lo68={:.4} hi68={:.4}", s.name, s.best, s.lo_68, s.hi_68); }
                if let Some(im) = &res.impact { println!("impact: nuis_fit={:?}", im.nuisance_fit); for p in &im.poi_impacts { println!("  {} best={:.4} at_lo={:.4} at_hi={:.4} impact={:.4}", p.poi, p.best, p.at_lo, p.at_hi, p.impact); } }
                for c in &res.contours {
                    let (mut xmin, mut xmax) = (f64::INFINITY, f64::NEG_INFINITY);
                    for l in &c.loops { for &(x, _) in l { xmin = xmin.min(x); xmax = xmax.max(x); } }
                    let (mut rxmin, mut rxmax) = (f64::INFINITY, f64::NEG_INFINITY);
                    for &(x, _) in &c.radial_points { rxmin = rxmin.min(x); rxmax = rxmax.max(x); }
                    println!("contour {} level={:.4}: {} loops, r-extent of loops [{:.4},{:.4}], radial r-extent [{:.4},{:.4}] ({} radial pts)", c.label, c.level, c.loops.len(), xmin, xmax, rxmin, rxmax, c.radial_points.len());
                }
                let mn = res.points.iter().map(|p| p.delta_nll).fold(f64::INFINITY, f64::min);
                println!("points: {} ; min delta_nll over points = {:.4}; row0 poi={:?}", res.points.len(), mn, res.points[0].poi_values);
            }
        }
    }
}
