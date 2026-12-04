//! T4 (pdf) Round 2: Voigtian eval_norm_and_grad vs Richardson central differences across sigma/Gamma
//! in [1e-10, 10] (Round 1: Err for 1e-8 .. 3e-3). Domain [100, 150], mean 125.
use combine_fit::pdfs::{ParamRef as P, Pdf, Voigtian};

fn main() {
    let dom = [(100.0, 150.0)];
    let vo = Pdf::Voigtian(Voigtian { obs_idx: 0, mean: P::Param(0), width: P::Param(1), sigma: P::Param(2) });
    let ratios = [1e-10, 1e-9, 1e-8, 3e-8, 1e-7, 1e-6, 1e-5, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 0.1, 1.0, 10.0];
    let mut worst_all = 0.0_f64;
    for &gam in &[3.0, 0.5] {
        for &rat in &ratios {
            let sig = rat * gam;
            let p = vec![125.0, gam, sig];
            let mut worst = 0.0_f64;
            let mut worst_s = String::new();
            let mut errs = 0;
            for &x in &[101.0, 120.0, 124.9, 125.0, 125.0 + 0.3 * gam, 131.0, 149.0] {
                let mut g = vec![0.0; 3];
                let f0 = match vo.eval_norm_and_grad(&[x], &dom, &p, &mut g) {
                    Ok(v) => v,
                    Err(e) => {
                        errs += 1;
                        println!("GERR gam={gam} rat={rat:e} x={x} {e}");
                        continue;
                    }
                };
                for i in 0..3 {
                    let sc = if i == 2 { sig.max(1e-300) } else { p[i].abs() };
                    // Richardson on f(p_i +- h); for sigma use relative steps (sigma > 0 required)
                    let f = |h: f64| {
                        let mut pp = p.clone();
                        pp[i] += h;
                        vo.eval_norm(&[x], &dom, &pp).unwrap_or(f64::NAN)
                    };
                    let mut best = f64::INFINITY;
                    let mut best_fd = f64::NAN;
                    for &hr in &[1e-1, 3e-2, 1e-2, 1e-3, 1e-4] {
                        let h = hr * sc;
                        let d = |hh: f64| (f(hh) - f(-hh)) / (2.0 * hh);
                        let (d1, d2, d3) = (d(h), d(h / 2.0), d(h / 4.0));
                        let r = (16.0 * ((4.0 * d3 - d2) / 3.0) - (4.0 * d2 - d1) / 3.0) / 15.0;
                        let den = g[i].abs().max(1e-6 * f0 / sc.max(1e-300)).max(1e-300);
                        let e = (r - g[i]).abs() / den;
                        if e < best {
                            best = e;
                            best_fd = r;
                        }
                    }
                    if best > worst {
                        worst = best;
                        worst_s = format!("x={x} i={i} analytic={:.10e} fd={best_fd:.10e} f={f0:.6e}", g[i]);
                    }
                }
            }
            worst_all = worst_all.max(worst);
            println!("VGRAD gam={gam} sigma/Gamma={rat:e} errs={errs} worst_rel={worst:.2e} {worst_s}");
        }
    }
    println!("VGRAD worst over all = {worst_all:.2e}");
}
