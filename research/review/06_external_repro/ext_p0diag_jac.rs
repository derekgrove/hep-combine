//! External review repro for REV-STAT-02 item 2 / REV-ARCH-01 (jacobian): compare
//! `diagnostics::jacobian` with central differences of `Model::cell_yields` after a physics model.
use combine_fit::physics_model::{apply_physics_model, PhysicsModelSpec};
fn main() {
    let a: Vec<String> = std::env::args().collect();
    let (_card, mut model) = combine_fit::load(&a[1], "125", &combine_fit::quiet).expect("load");
    if a.len() > 2 && a[2] != "none" {
        let spec = PhysicsModelSpec::new(a[2].clone(), a[3..].to_vec());
        apply_physics_model(&mut model, &spec).expect("physics model");
    }
    println!("templates={} formulas={} cell_stats={} yield_exprs={}  -> analytic branch taken: {}",
        model.templates.len(), model.formulas.len(), model.cell_stats.len(), model.yield_exprs.len(),
        model.templates.is_empty() && model.formulas.is_empty() && model.cell_stats.is_empty());
    println!("names = {:?}", model.names);
    println!("pois  = {:?} (last index = {})", model.pois.iter().map(|&i| &model.names[i]).collect::<Vec<_>>(), model.names.len() - 1);
    let mut p = model.initial.clone();
    for (k, n) in model.names.iter().enumerate() {
        p[k] = match n.as_str() { "lumi" => 0.3, "bnorm" => -0.4, "rA" | "CV" => 1.3, "rB" | "CF" => 0.7, "r" => 1.2, _ => p[k] };
    }
    println!("point = {:?}", p);
    let j = combine_fit::diagnostics::jacobian(&model, &p);
    let mut worst: f64 = 0.0;
    for k in 0..model.names.len() {
        let h = 1e-6;
        let (mut up, mut dn) = (p.clone(), p.clone());
        up[k] += h; dn[k] -= h;
        let (yu, yd) = (model.cell_yields(&up), model.cell_yields(&dn));
        for c in 0..model.cells.len() {
            let fd = (yu[c] - yd[c]) / (2.0 * h);
            let d = (j[(c, k)] - fd).abs();
            worst = worst.max(d);
            if d > 1e-5 {
                println!("  MISMATCH cell {:?} d/d{}: jacobian = {:+.6}  central-diff = {:+.6}", model.cells[c], model.names[k], j[(c, k)], fd);
            }
        }
    }
    println!("max |jacobian - central diff| = {worst:.3e}");
}
