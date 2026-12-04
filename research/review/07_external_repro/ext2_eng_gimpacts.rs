//! T1/eng: `global_observable_impacts` against brute force.
//! usage: eng_gimpacts <card> [r_lo r_hi] [krylov]
//! For every reported entry (Gaussian / asymmetric / Poisson nuisance, BB-lite bin) shift the corresponding global
//! observable by +-delta*sigma (delta = 0.05; Gaussian gobs[k], Poisson gobs[k] by sqrt(g), BB-lite bb_gobs[b] by 1),
//! refit with tight tolerance from the best fit, and compare (r(+)-r(-))/(2 delta) with the reported signed impact.
//! Data: n_obs[b] +- delta*sqrt(n_b) per bin -> sum_b (dr_b)^2 against data_stat (observed Hessian) and
//! data_stat_fisher (expected).
use combine_fit::fit::fit_with;
use combine_fit::global_impacts::{global_observable_impacts_from_fit, global_observable_impacts_from_krylov};
use combine_fit::krylov;
use combine_fit::Model;

fn refit(m: &Model, start: &[f64], poi: usize) -> f64 {
    match fit_with(m, &[], Some(start), 1e-14, 100, &combine_fit::quiet) {
        Ok(r) => r.point[poi],
        Err(_) => f64::NAN,
    }
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let (_c, mut model) = combine_fit::load(&a[1], "125", &combine_fit::quiet).expect("load");
    let poi = model.primary_poi();
    if a.len() >= 4 {
        model.bounds[poi] = (a[2].parse().unwrap(), a[3].parse().unwrap());
    }
    let use_krylov = a.iter().any(|s| s == "krylov");
    let res = fit_with(&model, &[], None, 1e-14, 100, &combine_fit::quiet).expect("fit");
    let gi = if use_krylov {
        let k = krylov::fit_krylov(&model, &[], Some(&res.point), &krylov::KrylovOptions::default(), &combine_fit::quiet).expect("kfit");
        global_observable_impacts_from_krylov(&model, &k, &model.names[poi])
    } else {
        global_observable_impacts_from_fit(&model, &res, &model.names[poi])
    }
    .expect("gi");
    let p0 = res.point.clone();
    let r0 = p0[poi];
    println!(
        "{}: fit conv={} at_bound={:?} r = {r0:.8} | reported poi_error {:.6} data_stat {:.6} (var {:.6e}) data_stat_fisher {:.6} nuis {:.6} BB {:.6} closure {:.3e} | fit error {:?} | pinned-bin warnings {}",
        a[1], res.converged, res.at_bound, gi.poi_error, gi.data_stat, gi.data_stat_variance, gi.data_stat_fisher, gi.total_nuisance_syst, gi.total_bb_mc_stat, gi.closure_residual,
        res.names.iter().position(|n| *n == model.names[poi]).map(|i| res.errors[i]), model.warnings(&p0).len()
    );
    let delta = 0.05;
    let dd = krylov::directional_decomposition(&model, &p0, &gi.adjoint);
    for b in 0..model.bins.len() {
        if model.bb[b] && !dd.bb_active[b] && dd.bb_dx[b] != 0.0 {
            println!("  BB bin {} not active (pinned/clamped) but u.dx_b/dtheta = {:+.6} (reported impact 0)", model.bb_names[b], dd.bb_dx[b]);
        }
    }
    let mut bf_var_nuis = 0.0;
    println!("{:<26} {:<20} {:>12} {:>12} {:>9}", "entry", "kind", "reported", "brute", "ratio");
    for e in gi.nuisances.iter().chain(&gi.bb_impacts) {
        let (mut mp, mut mm) = (model.clone(), model.clone());
        let (sig, which) = if e.kind == "BarlowBeeston" {
            let b = model.bb_names.iter().position(|n| *n == e.name).unwrap();
            mp.bb_gobs[b] += delta;
            mm.bb_gobs[b] -= delta;
            (1.0, format!("bb{b}"))
        } else {
            let k = model.names.iter().position(|n| *n == e.name).unwrap();
            let s = e.gobs_sigma;
            mp.gobs[k] += delta * s;
            mm.gobs[k] -= delta * s;
            (s, format!("k{k}"))
        };
        let _ = (sig, which);
        let bf = (refit(&mp, &p0, poi) - refit(&mm, &p0, poi)) / (2.0 * delta);
        bf_var_nuis += bf * bf;
        println!("{:<26} {:<20} {:>+12.6} {:>+12.6} {:>9.4}", e.name, e.kind, e.impact, bf, if bf != 0.0 { e.impact / bf } else { f64::NAN });
    }
    // data
    let mut var_n = 0.0;
    let mut var_mu = 0.0;
    let mu = model.bin_yields(&p0, true);
    for b in 0..model.bins.len() {
        let n = model.n_obs[b];
        if model.channel_mask[b] {
            continue;
        }
        let (mut mp, mut mm) = (model.clone(), model.clone());
        let dr_dn = if n > 0.0 {
            let d = delta * n.sqrt();
            mp.n_obs[b] += d;
            mm.n_obs[b] -= d;
            (refit(&mp, &p0, poi) - refit(&mm, &p0, poi)) / (2.0 * d)
        } else {
            // n = 0: forward difference (a zero-count bin cannot be shifted down)
            mp.n_obs[b] += 1e-4;
            (refit(&mp, &p0, poi) - r0) / 1e-4
        };
        var_n += dr_dn * dr_dn * n;
        var_mu += dr_dn * dr_dn * mu[b].max(0.0);
    }
    println!(
        "data: brute sqrt(sum_b (dr/dn_b)^2 n_b) = {:.6}  [with mu_b instead of n_b: {:.6}] | reported data_stat {:.6}, data_stat_fisher {:.6}",
        var_n.sqrt(), var_mu.sqrt(), gi.data_stat, gi.data_stat_fisher
    );
    println!(
        "sum check: brute nuis+BB {:.6} | reported sqrt(nuis^2+BB^2) {:.6} | sqrt(brute data(n)^2 + brute nuis^2) {:.6} vs poi_error {:.6}",
        bf_var_nuis.sqrt(), (gi.total_nuisance_syst.powi(2) + gi.total_bb_mc_stat.powi(2)).sqrt(), (var_n + bf_var_nuis).sqrt(), gi.poi_error
    );
}
