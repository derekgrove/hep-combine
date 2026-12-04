//! T1/eng: `krylov::hinv_solve` (PcgResult) at the `fit` minimum, rhs = e_k for every free parameter k.
//! Compares the solution's k-th entry with (H_FD^-1)_kk, H_FD = central differences of the analytic gradient with
//! per-parameter relative steps 1e-6*|x_k| (exact for the linear counting cards used here up to O(h^2)).
//! Reports the PcgResult flags and the true relative residual ||H_FD u - e_k|| / ||e_k||.
//! usage: eng_pcg <card> [tol=1e-8] [r_max]
use combine_fit::krylov;
use nalgebra::{DMatrix, DVector};
fn main() {
    let a: Vec<String> = std::env::args().collect();
    let (_c, mut model) = combine_fit::load(&a[1], "125", &combine_fit::quiet).expect("load");
    let tol: f64 = a.get(2).map(|s| s.parse().unwrap()).unwrap_or(1e-8);
    if let Some(rm) = a.get(3) {
        let k = model.primary_poi();
        model.bounds[k].1 = rm.parse().unwrap();
    }
    let res = combine_fit::fit(&model, &[], None, &combine_fit::quiet).expect("fit");
    let p = res.point.clone();
    let n = model.names.len();
    let free: Vec<usize> = (0..n).filter(|k| !model.constant.contains(k)).collect();
    let nf = free.len();
    let mut h = DMatrix::zeros(nf, nf);
    for (c, &k) in free.iter().enumerate() {
        let hh = 1e-6 * p[k].abs().max(1e-300);
        let (mut u, mut d) = (p.clone(), p.clone());
        u[k] += hh;
        d[k] -= hh;
        let (gu, gd) = (model.nll_and_grad(&u).1, model.nll_and_grad(&d).1);
        for (r, &kk) in free.iter().enumerate() {
            h[(r, c)] = (gu[kk] - gd[kk]) / (u[k] - d[k]);
        }
    }
    let h = (&h + h.transpose()) * 0.5;
    let hinv = h.clone().try_inverse();
    println!("{}: fit conv={} msg={:?}; free = {:?}", a[1], res.converged, res.message, free.iter().map(|&k| model.names[k].clone()).collect::<Vec<_>>());
    let max_iter = (2 * nf).clamp(100, 4000);
    for (c, &k) in free.iter().enumerate() {
        let mut rhs = vec![0.0; n];
        rhs[k] = 1.0;
        let pr = krylov::hinv_solve(&model, &p, &[], &rhs, tol, max_iter).unwrap();
        let u = DVector::from_iterator(nf, free.iter().map(|&q| pr.solution[q]));
        let mut e = DVector::zeros(nf);
        e[c] = 1.0;
        let true_res = (&h * &u - &e).norm();
        let exact = hinv.as_ref().map(|m| m[(c, c)]).unwrap_or(f64::NAN);
        println!(
            "  rhs e_{:<4}: PcgResult converged={} neg_curv={} iters={} reported rel.residual={:.3e} | true rel.residual (H_FD)={:.3e} | u_k={:.6e} exact (H_FD^-1)_kk={:.6e} ratio={:.4} -> sigma ratio {:.4}",
            model.names[k], pr.converged, pr.negative_curvature, pr.iterations, pr.relative_residual, true_res, pr.solution[k], exact, pr.solution[k] / exact, (pr.solution[k] / exact).sqrt()
        );
    }
}
