use hep_combine::fit::{fit, hesse};
use hep_combine::krylov;
use hep_combine::{load, quiet};
use std::collections::HashMap;
fn main() {
    let args: Vec<String> = std::env::args().collect();
    let (_c, model) = load(&args[1], "125", &quiet).expect("load");
    println!("params: {:?}", model.names);
    // (1) lnN signature redundancy
    let nc = model.cells.len();
    let mut sig: Vec<Vec<(u32, u64, u64, u64, u64)>> = vec![Vec::new(); nc];
    for (k, col) in model.lnn.iter().enumerate() {
        for (j, &c) in col.cells.iter().enumerate() {
            sig[c as usize].push((k as u32, col.avg[j].to_bits(), col.halfdiff[j].to_bits(), col.log_hi[j].to_bits(), col.log_lo[j].to_bits()));
        }
    }
    let mut groups: HashMap<&Vec<(u32, u64, u64, u64, u64)>, usize> = HashMap::new();
    let mut gnnz = 0usize;
    for s in &sig { let e = groups.entry(s).or_insert(0); if *e == 0 { gnnz += s.len(); } *e += 1; }
    let nnz: usize = sig.iter().map(|s| s.len()).sum();
    let sym = model.lnn.iter().map(|c| c.halfdiff.iter().filter(|&&h| h == 0.0).count()).sum::<usize>();
    println!("lnN: cells {nc}, nnz {nnz}, distinct per-cell lnN signatures {}, nnz after grouping {gnnz} ({:.1}x fewer); entries with halfdiff==0 (symmetric): {:.1}%", groups.len(), nnz as f64 / gnnz.max(1) as f64, 100.0 * sym as f64 / nnz.max(1) as f64);
    if args.get(2).map(|s| s == "sig").unwrap_or(false) { return; }
    // (2) FD vs exact Hessian at the fit
    let res = fit(&model, &[], None, &quiet).unwrap();
    println!("fit: converged {} msg '{}' nll {:.12}", res.converged, res.message, res.nll);
    for (n, (v, e)) in res.names.iter().zip(res.values.iter().zip(&res.errors)) { println!("   {n:>10} = {v:+.3e} +- {e:.6}  (fit(): FD Hessian)"); }
    println!("   warnings: {:?}", res.warnings);
    let ex = krylov::exact_hessian(&model, &res.point, &[]);
    let cov = ex.matrix.clone().try_inverse().unwrap();
    for (i, n) in ex.names.iter().enumerate() { println!("   {n:>10} exact-Hessian error {:.6}  H_ii {:.6}", cov[(i, i)].sqrt(), ex.matrix[(i, i)]); }
    let hc = hesse(&model, &res.point, &[]).unwrap();
    for (i, n) in hc.names.iter().enumerate() { println!("   {n:>10} hesse() error {:.6}  H_ii {:.6}", hc.errors[i], hc.hessian[(i, i)]); }
    // nudge every parameter slightly each side and recompute exact
    for eps in [1e-9, -1e-9] {
        let mut p = res.point.clone();
        if let Some(k) = model.names.iter().position(|n| n == "alpha") { p[k] = eps; }
        let ex = krylov::exact_hessian(&model, &p, &[]);
        let cov = ex.matrix.clone().try_inverse().unwrap();
        let i = ex.names.iter().position(|n| n == "alpha").unwrap();
        println!("   alpha := {eps:+.0e}: exact-Hessian alpha error {:.6}  H_aa {:.6}", cov[(i, i)].sqrt(), ex.matrix[(i, i)]);
    }
}
