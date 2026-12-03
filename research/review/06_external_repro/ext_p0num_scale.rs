//! External review repro for REV-NUM-03(e): reported uncertainty of a rateParam R of very large / very small scale
//! (fixed FD step 1e-5 in hessian_fg, src/fit.rs:726) against the exact sigma = R/sqrt(n) and a Richardson
//! extrapolated Hessian of the analytic gradient with a scale-aware step.
fn main() {
    let path = std::env::args().nth(1).expect("card");
    let n_obs: f64 = std::env::args().nth(2).expect("n").parse().unwrap();
    let (_c, model) = combine_fit::load(&path, "125", &combine_fit::quiet).expect("load");
    let res = combine_fit::fit(&model, &[], None, &|s: &str| println!("  log: {s}")).expect("fit");
    let k = res.names.iter().position(|n| n == "R").unwrap();
    let rhat = res.values[k];
    let exact = rhat / n_obs.sqrt();
    // Richardson on central differences of the analytic gradient, step relative to |R|
    let p = res.point.clone();
    let ri = model.names.iter().position(|n| n == "R").unwrap();
    let d = |h: f64| {
        let (mut u, mut l) = (p.clone(), p.clone());
        u[ri] += h;
        l[ri] -= h;
        (model.nll_and_grad(&u).1[ri] - model.nll_and_grad(&l).1[ri]) / ((p[ri] + h) - (p[ri] - h))
    };
    let h0 = 1e-2 * rhat.abs();
    let (d1, d2, d3) = (d(h0), d(h0 / 2.0), d(h0 / 4.0));
    let r1 = (4.0 * d2 - d1) / 3.0;
    let r2 = (4.0 * d3 - d2) / 3.0;
    let rich = (16.0 * r2 - r1) / 15.0;
    // the library's own FD Hessian at the fit point, step 1e-5 (what fit uses) and a scale-aware step
    let free: Vec<usize> = (0..model.names.len()).collect();
    let fg = |x: &[f64]| model.nll_and_grad(x);
    let b: Vec<(f64, f64)> = free.iter().map(|&i| model.bounds[i]).collect();
    let h_lib = combine_fit::fit::hessian_fg(&fg, &p, 1e-5, Some(&b));
    println!(
        "{path}: converged={} msg={:?} R_hat={rhat:.10e} R_exact=n/s err_R={:.6e} exact_sigma={exact:.6e} ratio={:.6} | H_RR: lib(1e-5)={:.6e} richardson={rich:.6e} exact={:.6e} sigma_rich={:.6e} edm={:.2e} min_eig={:.3e}",
        res.converged, res.message, res.errors[k], res.errors[k] / exact,
        h_lib[(ri, ri)], n_obs / (rhat * rhat), 1.0 / rich.sqrt(), res.edm, res.eigenvalues.first().copied().unwrap_or(f64::NAN)
    );
}
