// Build note: the module below is <SNAP>/examples/ext_p0num_lib/lbfgs_v.rs, archived here as ext_p0num_lbfgs_v_lib.rs.
//! External review repro for REV-NUM-04: a toggled copy of src/lbfgs.rs on small problems
//! that scipy's L-BFGS-B (Fortran, v3.0) is run on by p0num_inputs/scipy_lbfgsb_oracle.py with the same settings.
#[path = "ext_p0num_lib/lbfgs_v.rs"]
mod lbfgs_v;
use lbfgs_v::{minimize, Options};
fn pg(x: &[f64], g: &[f64], b: &[(f64, f64)]) -> f64 {
    (0..x.len()).map(|i| ((x[i] - g[i]).clamp(b[i].0, b[i].1) - x[i]).abs()).fold(0.0, f64::max)
}
fn report(name: &str, mut f: impl FnMut(&[f64]) -> (f64, Vec<f64>), x0: &[f64], b: &[(f64, f64)]) {
    let o = minimize(&mut f, x0, b, &Options::default());
    let xs: Vec<String> = o.x.iter().take(6).map(|v| format!("{v:.6e}")).collect();
    println!("{name}: it={} nfev={} f={:.12e} pg={:.3e} msg={:?} x[..6]=[{}]", o.iterations, o.evaluations, o.f, pg(&o.x, &o.gradient, b), o.message, xs.join(", "));
}
fn main() {
    let inf = f64::INFINITY;
    // P1: stiff separable quadratic 0.5 (k x1^2 + x2^2), start (1/sqrt k, 1)
    for k in [1e6_f64, 1e12, 1e15, 1e16, 1e18, 1e20] {
        report(&format!("P1 kappa={k:e}"), |x: &[f64]| (0.5 * (k * x[0] * x[0] + x[1] * x[1]), vec![k * x[0], x[1]]), &[1.0 / k.sqrt(), 1.0], &[(-inf, inf); 2]);
    }
    // P1b: rotated stiff quadratic (not separable), 2 coordinates mixed by 45 degrees: curvatures k and 1
    for k in [1e12_f64, 1e16, 1e18] {
        report(&format!("P1b kappa={k:e}"), |x: &[f64]| {
            let (u, v) = ((x[0] + x[1]) / 2f64.sqrt(), (x[0] - x[1]) / 2f64.sqrt());
            let (gu, gv) = (k * u, v);
            (0.5 * (k * u * u + v * v), vec![(gu + gv) / 2f64.sqrt(), (gu - gv) / 2f64.sqrt()])
        }, &[1.0 + 1.0 / k.sqrt(), -1.0], &[(-inf, inf); 2]);
    }
    // P2: the L1 datacard as a function: r (bound [0,20]) with nu = 1e6 r, n = 1000010; R_k in [0,10] on empty bins
    let p2 = |x: &[f64]| {
        let nu = 1e6 * x[0];
        let mut f = nu - 1000010.0 * nu.ln();
        let mut g = vec![1e6 - 1000010.0 / x[0]];
        for &r in &x[1..] { f += r; g.push(1.0); }
        (f, g)
    };
    let mut b2 = vec![(0.0, 20.0)]; b2.extend([(0.0, 10.0); 5]);
    report("P2 L1", p2, &[1.0, 2e-12, 1e-3, 1e-3, 1e-3, 1e-3], &b2);
    report("P2 L2", p2, &[1.0, 2e-12, 1e-6, 1e-5, 1e-4, 1e-3], &b2);
    // P3: review's test plus 5 free variables: sum_i (x_i+1)^2 on x_i >= 0 from 1e-14 i, + sum_j (y_j-5)^2 from 0, + 1e7
    let p3 = |x: &[f64]| {
        let mut f = 1e7; let mut g = vec![0.0; x.len()];
        for i in 0..100 { f += (x[i] + 1.0).powi(2); g[i] = 2.0 * (x[i] + 1.0); }
        for j in 100..105 { f += (x[j] - 5.0).powi(2); g[j] = 2.0 * (x[j] - 5.0); }
        (f, g)
    };
    let mut x3: Vec<f64> = (1..=100).map(|i| 1e-14 * i as f64).collect(); x3.extend([0.0; 5]);
    let mut b3 = vec![(0.0, inf); 100]; b3.extend([(-inf, inf); 5]);
    report("P3", p3, &x3, &b3);
}
