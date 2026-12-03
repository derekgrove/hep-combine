//! External review: how exposed is a real binned datacard to REV-STAT-01 (wrong analytic gradient for a
//! zero-count Barlow-Beeston-lite bin whose MC variance exceeds its yield)?
//!
//! usage: ext_live_card_exposure <card.txt> <mass> [n_toys] [seed] [r_lo] [r_hi]
//!
//! Part 1 (static): at the nominal background-only point, count the bins that WOULD be pinned if they observed
//! zero (T^2 >= V), and the expected number of such zero-count bins in a background-only toy.
//! Part 2 (toys): for each background-only Poisson toy, run the library fit (analytic gradient), then refine
//! from that point with the crate's own L-BFGS-B driven by a central-difference gradient of `Model::nll`.
//! If the library fit were at the minimum of its own NLL, the refinement would not lower the NLL.
use combine_fit::lbfgs;
use combine_fit::Model;
use rayon::prelude::*;

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> f64 {
        // xorshift64*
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
        if mean <= 0.0 {
            return 0.0;
        }
        if mean < 50.0 {
            let l = (-mean).exp();
            let (mut k, mut p) = (0.0, 1.0);
            loop {
                p *= self.next();
                if p <= l {
                    return k;
                }
                k += 1.0;
            }
        }
        (mean + mean.sqrt() * self.normal()).round().max(0.0)
    }
}

/// Full parameter vector from a fit result (free parameters by name, the rest from `base`).
fn full(model: &Model, base: &[f64], names: &[String], values: &[f64]) -> (Vec<f64>, Vec<usize>) {
    let mut p = base.to_vec();
    let mut idx = Vec::new();
    for (n, v) in names.iter().zip(values) {
        let k = model.names.iter().position(|m| m == n).expect("name");
        p[k] = *v;
        idx.push(k);
    }
    (p, idx)
}

/// Refine with L-BFGS-B on a central-difference gradient of `Model::nll`, over the free indices only.
fn refine(model: &Model, p0: &[f64], free: &[usize]) -> (Vec<f64>, f64, usize, String) {
    let bounds: Vec<(f64, f64)> = free.iter().map(|&k| model.bounds[k]).collect();
    let x0: Vec<f64> = free.iter().map(|&k| p0[k]).collect();
    let base = p0.to_vec();
    let mut fg = |x: &[f64]| -> (f64, Vec<f64>) {
        let mut p = base.clone();
        for (i, &k) in free.iter().enumerate() {
            p[k] = x[i];
        }
        let f = model.nll(&p);
        let g: Vec<f64> = (0..free.len())
            .into_par_iter()
            .map(|i| {
                let k = free[i];
                let h = 1e-5 * x[i].abs().max(1.0);
                let (lo, hi) = bounds[i];
                let up = (x[i] + h).min(hi);
                let dn = (x[i] - h).max(lo);
                if up <= dn {
                    return 0.0;
                }
                let (mut pu, mut pd) = (p.clone(), p.clone());
                pu[k] = up;
                pd[k] = dn;
                (model.nll(&pu) - model.nll(&pd)) / (up - dn)
            })
            .collect();
        (f, g)
    };
    let opts = lbfgs::Options { ftol: 1e-14, gtol: 1e-7, max_iterations: 600, max_evaluations: 1500, ..lbfgs::Options::default() };
    let out = lbfgs::minimize(&mut fg, &x0, &bounds, &opts);
    let mut p = base.clone();
    for (i, &k) in free.iter().enumerate() {
        p[k] = out.x[i];
    }
    (p, out.f, out.iterations, out.message)
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let n_toys: usize = a.get(3).map(|s| s.parse().unwrap()).unwrap_or(0);
    let seed: u64 = a.get(4).map(|s| s.parse().unwrap()).unwrap_or(20261203);
    let r_lo: f64 = a.get(5).map(|s| s.parse().unwrap()).unwrap_or(0.0);
    let r_hi: f64 = a.get(6).map(|s| s.parse().unwrap()).unwrap_or(20.0);
    let (_card, mut model) = combine_fit::load(&a[1], &a[2], &combine_fit::quiet).expect("load");
    let ri = model.primary_poi();
    model.bounds[ri] = (r_lo, r_hi);
    let nb = model.bins.len();
    println!("bins = {nb}, cells = {}, parameters = {} ({} lnN, {} rateParam), bins with a BB-lite parameter = {}",
        model.cells.len(), model.names.len(), model.n_lnn, model.n_rp, model.bb.iter().filter(|b| **b).count());
    println!("observation in the card: {} bins are exactly 0; {} are non-integer (Asimov-like pseudo-data)",
        model.n_obs.iter().filter(|n| **n == 0.0).count(),
        model.n_obs.iter().filter(|n| n.fract() != 0.0).count());

    // ---- Part 1: static exposure
    for r in [0.0, 1.0] {
        let p = model.nominal(r);
        let nu_c = model.cell_yields(&p);
        let v = model.sum_by_bin(nu_c.iter().copied());
        let t = model.mc_error(&nu_c);
        let (mut exposed, mut exp_pinned, mut exp_zero, mut lt1, mut exposed_lt1) = (0usize, 0.0, 0.0, 0usize, 0usize);
        for j in 0..nb {
            if !model.bb[j] {
                continue;
            }
            let p0 = (-v[j]).exp();
            exp_zero += p0;
            if v[j] < 1.0 {
                lt1 += 1;
            }
            if t[j] * t[j] >= v[j] {
                exposed += 1;
                exp_pinned += p0;
                if v[j] < 1.0 {
                    exposed_lt1 += 1;
                }
            }
        }
        println!("nominal r = {r}: bins with T^2 >= V (pinned if they observe 0) = {exposed} of {nb} ({exposed_lt1} of them with V < 1); bins with V < 1 = {lt1}; expected zero-count bins per toy = {exp_zero:.2}; expected PINNED zero-count bins per toy = {exp_pinned:.2}");
    }
    if n_toys == 0 {
        return;
    }

    // ---- Part 2: background-only toys
    let p_gen = model.nominal(0.0);
    let v_gen = model.sum_by_bin(model.cell_yields(&p_gen).into_iter());
    let mut rng = Rng(seed);
    println!("\ntoy | pinned bins at lib fit | r_lib +- err (conv, edm) | r_refined | r_lib - r_ref (in sigma) | nll_lib - nll_ref (free) | same at r=1 fixed | q(r=1): lib vs refined | time");
    for toy in 0..n_toys {
        let t0 = std::time::Instant::now();
        let n: Vec<f64> = v_gen.iter().map(|&m| rng.poisson(m)).collect();
        let zeros = n.iter().filter(|x| **x == 0.0).count();
        let m = model.with_data(Some(n), None, None);
        // free fit
        let lib = match combine_fit::fit(&m, &[], None, &combine_fit::quiet) {
            Ok(f) => f,
            Err(e) => { println!("{toy:3} | library fit failed: {e}"); continue; }
        };
        let (p_lib, free) = full(&m, &m.initial, &lib.names, &lib.values);
        let nll_lib = m.nll(&p_lib);
        let pinned = m.warnings(&p_lib).len();
        let rpos = lib.names.iter().position(|s| *s == m.names[ri]).expect("r free");
        let (r_lib, r_err) = (lib.values[rpos], lib.errors[rpos]);
        let (p_ref, nll_ref, it, msg) = refine(&m, &p_lib, &free);
        // conditional fit at r = 1
        let fixed = vec![(m.names[ri].clone(), 1.0)];
        let (d_cond, q_lib, q_ref) = match combine_fit::fit(&m, &fixed, None, &combine_fit::quiet) {
            Ok(c) => {
                let mut base = m.initial.clone();
                base[ri] = 1.0;
                let (pc, free_c) = full(&m, &base, &c.names, &c.values);
                let nll_c = m.nll(&pc);
                let (_pcr, nll_cr, _, _) = refine(&m, &pc, &free_c);
                (nll_c - nll_cr, 2.0 * (nll_c - nll_lib), 2.0 * (nll_cr - nll_ref))
            }
            Err(_) => (f64::NAN, f64::NAN, f64::NAN),
        };
        println!("{toy:3} | zeros {zeros:4} pinned {pinned:4} | {r_lib:+.5} +- {r_err:.5} ({}, {:.1e}) | {:+.5} | {:+.5} ({:+.3} sigma) | {:+.3e} | {:+.3e} | {:.5} vs {:.5} | {:.0}s [{it} it: {}]",
            lib.converged, lib.edm, p_ref[ri], r_lib - p_ref[ri], (r_lib - p_ref[ri]) / r_err, nll_lib - nll_ref, d_cond, q_lib, q_ref,
            t0.elapsed().as_secs_f64(), msg.chars().take(40).collect::<String>());
    }
}
