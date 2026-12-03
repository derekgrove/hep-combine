//! External review, REV-STAT-01 follow-up: does the inconsistent analytic gradient in pinned
//! Barlow-Beeston bins move the best fit?  Compares (1) a value-only minimisation of `Model::nll`
//! (nested golden-section over r and every nuisance, no gradients) with (2) the library's
//! gradient-based `combine_fit::fit`.  Intended for cards with at most three nuisances.
//! usage: ext_live_stat01_min <card.txt> <r_lo> <r_hi>
use combine_fit::Model;
fn golden(f: &dyn Fn(f64) -> f64, mut a: f64, mut b: f64, tol: f64) -> (f64, f64) {
    let gr = (5f64.sqrt() - 1.0) / 2.0;
    let (mut c, mut d) = (b - gr * (b - a), a + gr * (b - a));
    let (mut fc, mut fd) = (f(c), f(d));
    for _ in 0..300 {
        if fc < fd { b = d; d = c; fd = fc; c = b - gr * (b - a); fc = f(c); }
        else { a = c; c = d; fc = fd; d = a + gr * (b - a); fd = f(d); }
        if (b - a).abs() < tol { break; }
    }
    let x = 0.5 * (a + b);
    (x, f(x))
}
/// Minimise over the parameters listed in `free` (nested, coordinate by coordinate); writes the minimiser into `p`.
fn prof(model: &Model, p: &mut Vec<f64>, free: &[usize]) -> f64 {
    if free.is_empty() { return model.nll(p); }
    let k = free[0];
    let base = p.clone();
    let f = |x: f64| { let mut q = base.clone(); q[k] = x; prof(model, &mut q, &free[1..]) };
    let (x, _) = golden(&f, -4.0, 4.0, 1e-9);
    p[k] = x;
    prof(model, p, &free[1..])
}
fn main() {
    let a: Vec<String> = std::env::args().collect();
    let (rlo, rhi): (f64, f64) = (a[2].parse().unwrap(), a[3].parse().unwrap());
    let (_card, mut model) = combine_fit::load(&a[1], "125", &combine_fit::quiet).expect("load");
    println!("parameters: {:?}", model.names);
    let ri = model.names.iter().position(|n| n == "r").unwrap();
    model.bounds[ri] = (rlo, rhi);
    let others: Vec<usize> = (0..model.names.len()).filter(|&k| k != ri).collect();
    assert!(others.len() <= 3, "nested golden section is only practical for <= 3 nuisances");
    let init = model.initial.clone();
    let prof_r = |r: f64| { let mut p = init.clone(); p[ri] = r; let f = prof(&model, &mut p, &others); (f, p) };
    let n = 120;
    let mut best = (rlo, f64::INFINITY);
    for i in 0..=n { let r = rlo + (rhi - rlo) * i as f64 / n as f64; let f = prof_r(r).0; if f < best.1 { best = (r, f); } }
    let h = (rhi - rlo) / n as f64;
    let (rhat, _) = golden(&|r| prof_r(r).0, (best.0 - h).max(rlo), (best.0 + h).min(rhi), 1e-8);
    let (fmin, pmin) = prof_r(rhat);
    println!("value-only minimum : r = {rhat:+.6}  nll = {fmin:.9}  all = {pmin:.5?}");
    let res = combine_fit::fit(&model, &[], None, &combine_fit::quiet).expect("fit");
    let fr = res.values[ri];
    let f_lib = model.nll(&res.values);
    println!("library fit        : r = {fr:+.6}  nll = {f_lib:.9}  all = {:.5?}  (edm {:.3e}, converged {})", res.values, res.edm, res.converged);
    println!("nll(library fit) - nll(value-only minimum) = {:+.6e}", f_lib - fmin);
    let (f0, _) = prof_r(0.0);
    println!("q0 from value-only profile = {:.6}  (Z = {:.5});  q0 using the library's best fit = {:.6}  (Z = {:.5})",
        2.0 * (f0 - fmin), (2.0 * (f0 - fmin)).max(0.0).sqrt(), 2.0 * (f0 - f_lib), (2.0 * (f0 - f_lib)).max(0.0).sqrt());
    for (tag, p) in [("value-only minimum", pmin.clone()), ("library fit", res.values.clone())] {
        let (_, g) = model.nll_and_grad(&p);
        let hstep = 1e-6;
        print!("gradient at {tag:<18}:");
        for k in 0..p.len() {
            let (mut up, mut dn) = (p.clone(), p.clone());
            let lo_edge = k == ri && p[k] - hstep < rlo;
            up[k] += hstep; if !lo_edge { dn[k] -= hstep; }
            let fd = (model.nll(&up) - model.nll(&dn)) / if lo_edge { hstep } else { 2.0 * hstep };
            print!("  d/d{} analytic {:+.5} vs finite-diff {:+.5};", model.names[k], g[k], fd);
        }
        println!();
    }
}
