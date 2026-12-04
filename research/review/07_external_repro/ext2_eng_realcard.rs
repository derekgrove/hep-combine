//! T1/eng: `fit` vs `fit_krylov` on a (large) card: observed data and background-only Poisson toys.
//! usage: eng_realcard <card> <mass> <n_repeat_timing> <n_toys> <seed> <r_lo> <r_hi>
//! Observed: r_hat, sigma_r, max |dtheta|/sigma over all free parameters, NLL difference, EDM, flags, wall time
//! (median of n_repeat), q(r=1) and q0 from both minimisers.
//! Toys (generated from the nominal background-only expectation, BB-lite gobs left at 0 = data-like toys):
//! both minimisers from the default start; NLL of each at its own solution; who is lower; flags; pinned bins.
use combine_fit::krylov::{fit_krylov, KrylovOptions};
use combine_fit::Model;
use std::time::Instant;

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> f64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        ((self.0.wrapping_mul(0x2545F4914F6CDD1D)) >> 11) as f64 / (1u64 << 53) as f64
    }
    fn normal(&mut self) -> f64 {
        let (u, v) = (self.next().max(1e-300), self.next());
        (-2.0 * u.ln()).sqrt() * (2.0 * std::f64::consts::PI * v).cos()
    }
    fn poisson(&mut self, mean: f64) -> f64 {
        if mean <= 0.0 { return 0.0; }
        if mean < 50.0 {
            let l = (-mean).exp();
            let (mut k, mut p) = (0.0, 1.0);
            loop { p *= self.next(); if p <= l { return k; } k += 1.0; }
        }
        (mean + mean.sqrt() * self.normal()).round().max(0.0)
    }
}

fn median(v: &mut [f64]) -> f64 {
    v.sort_by(|a, b| a.total_cmp(b));
    v[v.len() / 2]
}

fn both(model: &Model, fixed: &[(String, f64)], tag: &str) -> (combine_fit::FitResult, combine_fit::krylov::KrylovFitResult, f64, f64) {
    let t = Instant::now();
    let f = combine_fit::fit(model, fixed, None, &combine_fit::quiet).expect("fit");
    let tf = t.elapsed().as_secs_f64();
    let t = Instant::now();
    let k = fit_krylov(model, fixed, None, &KrylovOptions::default(), &combine_fit::quiet).expect("kfit");
    let tk = t.elapsed().as_secs_f64();
    let _ = tag;
    (f, k, tf, tk)
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let (_c, mut model) = combine_fit::load(&a[1], &a[2], &combine_fit::quiet).expect("load");
    let nrep: usize = a[3].parse().unwrap();
    let ntoys: usize = a[4].parse().unwrap();
    let mut rng = Rng(a[5].parse::<u64>().unwrap() | 1);
    let poi = model.primary_poi();
    model.bounds[poi] = (a[6].parse().unwrap(), a[7].parse().unwrap());
    let rname = model.names[poi].clone();
    println!("card {}: {} bins, {} parameters, r range {:?}", a[1], model.bins.len(), model.names.len(), model.bounds[poi]);

    // observed
    let (mut tfs, mut tks) = (Vec::new(), Vec::new());
    let mut last = None;
    for _ in 0..nrep {
        let (f, k, tf, tk) = both(&model, &[], "obs");
        tfs.push(tf);
        tks.push(tk);
        last = Some((f, k));
    }
    let (f, k) = last.unwrap();
    let nll_f = model.nll(&f.point);
    let nll_k = model.nll(&k.point);
    let mut maxpull: f64 = 0.0;
    let mut maxname = String::new();
    for (i, nm) in f.names.iter().enumerate() {
        let j = model.names.iter().position(|m| m == nm).unwrap();
        let d = (f.point[j] - k.point[j]).abs() / f.errors[i].max(1e-300);
        if d > maxpull { maxpull = d; maxname = nm.clone(); }
    }
    let fi = f.names.iter().position(|n| *n == rname).unwrap();
    println!(
        "OBS fit:    r = {:+.8} +- {:.6}  conv={} msg={:?} edm={:.2e} nll={:.9} median wall {:.2}s (n={nrep}) at_bound={:?}",
        f.point[poi], f.errors[fi], f.converged, f.message, f.edm, nll_f, median(&mut tfs), f.at_bound
    );
    println!(
        "OBS krylov: r = {:+.8} +- {:.6}  conv={} msg={:?} edm={:.2e} nll={:.9} median wall {:.2}s outer={} hvps={} at_bound={:?}",
        k.point[poi], k.poi_error(&rname).unwrap_or(f64::NAN), k.converged, k.message, k.edm, nll_k, median(&mut tks), k.outer_iters, k.total_hvps, k.at_bound
    );
    println!("OBS nll(krylov) - nll(fit) = {:+.3e}; max |dtheta|/sigma_fit = {:.3e} ({maxname})", nll_k - nll_f, maxpull);
    for rv in [0.0, 1.0] {
        let fx = vec![(rname.clone(), rv)];
        let (ff, kk, _, _) = both(&model, &fx, "fixed");
        println!(
            "OBS r={rv} fixed: fit nll {:.9} conv={} | krylov nll {:.9} conv={} | q(fit) = {:.6}  q(krylov) = {:.6}  [q with min over both: {:.6}]",
            ff.nll, ff.converged, kk.nll, kk.converged, 2.0 * (ff.nll - nll_f), 2.0 * (kk.nll - nll_k), 2.0 * (ff.nll.min(kk.nll) - nll_f.min(nll_k))
        );
    }

    // toys
    let mut p_b = model.initial.clone();
    p_b[poi] = 0.0;
    let mu_b = model.bin_yields(&p_b, true);
    let n_data = model.n_obs.clone();
    println!("toy | zeros | pinned(fit) | r_fit (conv) | r_kry (conv, msg) | nll_kry - nll_fit | worse-with-conv? | t_fit t_kry");
    for it in 0..ntoys {
        let mut m = model.clone();
        for b in 0..m.bins.len() {
            m.n_obs[b] = rng.poisson(mu_b[b]);
        }
        let zeros = m.n_obs.iter().filter(|&&x| x == 0.0).count();
        let (f, k, tf, tk) = both(&m, &[], "toy");
        let (nf, nk) = (m.nll(&f.point), m.nll(&k.point));
        let pinned = m.warnings(&f.point).len();
        let flag = if nk > nf + 1e-4 && k.converged { "KRYLOV WORSE+CONV" } else if nf > nk + 1e-4 && f.converged { "FIT WORSE+CONV" } else { "" };
        println!(
            "{it:3} | {zeros:4} | {pinned:3} | {:+.5} ({}) | {:+.5} ({}, {}) | {:+.3e} | {flag} | {tf:.1} {tk:.1}",
            f.point[poi], f.converged, k.point[poi], k.converged, k.message, nk - nf
        );
    }
    let _ = n_data;
}
