//! External review repro for REV-STAT-01 / REV-NUM-02: analytic gradient vs central differences of
//! `Model::nll` on a zero-count Barlow-Beeston-lite bin whose MC variance exceeds its yield.
fn main() {
    let path = std::env::args().nth(1).expect("card path");
    let (_card, model) = combine_fit::load(&path, "125", &combine_fit::quiet).expect("load");
    for r in [0.0_f64, 0.2, 0.5, 1.0] {
        let mut p = model.initial.clone();
        let ri = model.names.iter().position(|n| n == "r").unwrap();
        p[ri] = r;
        let (f, g) = model.nll_and_grad(&p);
        for w in model.warnings(&p) { println!("  warning: {w}"); }
        println!("r = {r}: nll = {f:.12}");
        for k in 0..model.names.len() {
            let h = 1e-6;
            let (mut up, mut dn) = (p.clone(), p.clone());
            up[k] += h; dn[k] -= h;
            let fd = (model.nll(&up) - model.nll(&dn)) / (2.0 * h);
            println!("    d/d{:<6} analytic = {:+.9}   central-diff = {:+.9}   diff = {:+.3e}", model.names[k], g[k], fd, g[k] - fd);
        }
    }
}
