//! External review repro (p0physm): apply a built-in physics model to a counting card and print
//! every signal cell's yield at user-chosen parameter points, plus dNLL/dp for selected params.
//! usage: ext_p0physm_yields <card> <model> <PO1;PO2;...|-> <point1> [<point2> ...]
//!   a point is "name=val,name=val" (empty string or "-" = model initial values).
use combine_fit::physics_model::{apply_physics_model, PhysicsModelSpec};

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let (card, mname, pos) = (&a[1], &a[2], &a[3]);
    let opts: Vec<String> = if pos == "-" { vec![] } else { pos.split(';').map(String::from).collect() };
    let (_dc, mut model) = combine_fit::load(card, "125", &combine_fit::quiet).expect("load");
    let spec = PhysicsModelSpec::new(mname.clone(), opts.clone());
    match apply_physics_model(&mut model, &spec) {
        Ok(s) => {
            println!("model={} PO={:?}", s.model_name, opts);
            println!("POIs={:?}", s.pois);
            println!("added={:?}", s.added_params);
            for n in &s.notes { println!("  note: {n}"); }
        }
        Err(e) => { println!("model={} PO={:?}\nERROR: {e}", mname, opts); return; }
    }
    for pt in &a[4..] {
        let mut p = model.initial.clone();
        let mut label = Vec::new();
        if pt != "-" && !pt.is_empty() {
            for kv in pt.split(',') {
                let (k, v) = kv.split_once('=').unwrap();
                let i = model.names.iter().position(|n| n == k).unwrap_or_else(|| panic!("no param {k}"));
                p[i] = v.parse().unwrap();
                label.push(format!("{k}={v}"));
            }
        }
        println!("--- point [{}]", label.join(", "));
        let y = model.cell_yields(&p);
        for (i, (b, pr)) in model.cells.iter().enumerate() {
            println!("  {:<14} {:<26} yield = {:.10}", b, pr, y[i]);
        }
        let (f, g) = model.nll_and_grad(&p);
        println!("  nll = {f:.10}");
        for &k in &model.pois {
            let h = 1e-5;
            let (mut up, mut dn) = (p.clone(), p.clone());
            up[k] += h; dn[k] -= h;
            let fd = (model.nll(&up) - model.nll(&dn)) / (2.0 * h);
            println!("  dNLL/d{:<10} analytic = {:+.6e}  central-diff = {:+.6e}", model.names[k], g[k], fd);
        }
    }
}
