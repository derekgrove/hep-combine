//! External review repro for REV-NUM-04: does combine_fit::fit report convergence away from the minimum, or fail,
//! on a model with parameters started just above their bounds? Prints the fit log, the result, the projected
//! gradient there, and the NLL at the known optimum (r = 10, every R_k = 0).
fn main() {
    let path = std::env::args().nth(1).expect("card");
    let (_c, model) = combine_fit::load(&path, "125", &combine_fit::quiet).expect("load");
    let res = combine_fit::fit(&model, &[], None, &|s: &str| println!("  log: {s}")).expect("fit");
    let (f, g) = model.nll_and_grad(&res.point);
    let pg = (0..g.len()).map(|i| { let (lo, hi) = model.bounds[i]; ((res.point[i] - g[i]).clamp(lo, hi) - res.point[i]).abs() }).fold(0.0, f64::max);
    let mut opt = model.initial.clone();
    for (i, n) in model.names.iter().enumerate() { if n == "r" { opt[i] = 10.0 } else if n.starts_with('R') { opt[i] = 0.0 } }
    let vals: Vec<String> = res.names.iter().zip(&res.values).zip(&res.errors).map(|((n, v), e)| format!("{n}={v:.6e}+-{e:.2e}")).collect();
    println!("{path}: converged={} msg={:?} edm={:.2e} nll={f:.9} nll_opt={:.9} dNLL={:.3e} proj_grad_inf={pg:.3e}\n    {}",
        res.converged, res.message, res.edm, model.nll(&opt), f - model.nll(&opt), vals.join(" "));
}
