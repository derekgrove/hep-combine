//! External review probe for REV-PHYS-03/04: parameter classification, a free fit, selector
//! resolution of `allConstrainedNuisances`, and per-bin expected yields with each gmN parameter shifted.
use combine_fit::selector::{self, ParamRef, SelectorScope};
fn main() {
    let path = std::env::args().nth(1).expect("card path");
    let (card, model) = match combine_fit::load(&path, "125", &combine_fit::quiet) {
        Ok(x) => x,
        Err(e) => { println!("LOAD ERROR: {e}"); return; }
    };
    println!("card.nofloat = {:?}  card.flat_params = {:?}", card.nofloat, card.flat_params);
    println!("n_lnn = {}  n_rp = {}  pois = {:?}", model.n_lnn, model.n_rp, model.pois);
    for k in 0..model.names.len() {
        let attrs = selector::param_attributes(&model, ParamRef::Param(k));
        println!("  [{k}] {:<10} init={:<8} bounds=({:?}) constant={} is_flat(lnU)={} constrained={} is_flat_param={} model_nuisance={} attrs={:?}",
            model.names[k], model.initial[k], model.bounds[k], model.constant.contains(&k), model.is_flat(k),
            model.is_constrained(k), model.is_flat_param(k), selector::is_model_nuisance(&model, k), attrs);
    }
    match selector::resolve_selector(&model, "allConstrainedNuisances", SelectorScope::Nuisances) {
        Ok(v) => println!("allConstrainedNuisances -> {:?}", v.iter().map(|p| p.name(&model).to_string()).collect::<Vec<_>>()),
        Err(e) => println!("selector error: {e}"),
    }
    let v = selector::resolve_attributes(&model, "flatParam", &selector::all_nuisances(&model));
    println!("freezeWithAttributes flatParam (nuisance universe) -> {:?}", v.iter().map(|p| p.name(&model).to_string()).collect::<Vec<_>>());
    let v = selector::resolve_attributes(&model, "flatParam", &selector::all_params(&model));
    println!("flatParam attribute over all params -> {:?}", v.iter().map(|p| p.name(&model).to_string()).collect::<Vec<_>>());
    println!("bins = {:?}", model.bins);
    let p0 = model.initial.clone();
    println!("bin_yields(nominal, with signal) = {:?}  sum={}", model.bin_yields(&p0, true), model.bin_yields(&p0, true).iter().sum::<f64>());
    println!("cell_yields(nominal) = {:?}", model.cell_yields(&p0));
    for g in &card.gammas {
        if let Some(k) = model.names.iter().position(|n| *n == g.name) {
            for v in [model.initial[k], model.initial[k] + 1.0, 3.0] {
                let mut p = p0.clone(); p[k] = v;
                let c = model.cell_yields(&p);
                println!("gmN {} (N={}) = {v}: cell_yields = {:?} sum={}", g.name, g.n, c, c.iter().sum::<f64>());
            }
        }
    }
    match combine_fit::fit(&model, &[], None, &combine_fit::quiet) {
        Ok(r) => {
            println!("FIT nll={} converged={}", r.nll, r.converged);
            for (i, n) in r.names.iter().enumerate() { println!("  {n:<10} = {:+.6} +- {:.6}", r.values[i], r.errors[i]); }
        }
        Err(e) => println!("FIT ERROR: {e}"),
    }
}
