//! T1/eng: probe the BB-lite pinning transition of one zero-count bin along r (all other parameters at `initial`,
//! optionally bb_gobs[bin] = g). Prints nll, dNLL/dr (analytic and FD), and H_rr from `krylov::hvp`, from
//! `hessian_fg`-free FD of the analytic gradient (one-sided), at r* + delta.
//! usage: eng_transprobe <card> <bin_index|-1 for first zero-count BB bin> [g]
use combine_fit::krylov;
fn main() {
    let a: Vec<String> = std::env::args().collect();
    let (_c, mut model) = combine_fit::load(&a[1], "125", &combine_fit::quiet).expect("load");
    let mut j: i64 = a[2].parse().unwrap();
    if j < 0 {
        j = (0..model.bins.len()).find(|&b| model.bb[b] && model.n_obs[b] == 0.0).expect("no zero bin") as i64;
    }
    let j = j as usize;
    if let Some(g) = a.get(3) {
        model.bb_gobs[j] = g.parse().unwrap();
    }
    let poi = model.primary_poi();
    let n = model.names.len();
    let s_at = |r: f64| {
        let mut q = model.initial.clone();
        q[poi] = r;
        let nu_c = model.cell_coeffs(&q);
        let nu_b = model.sum_by_bin(model.cell_yields(&q).into_iter());
        let t = model.mc_error(&nu_c);
        (-nu_b[j] / t[j] - (model.bb_gobs[j] - t[j]), nu_b[j], t[j])
    };
    let (mut lo, mut hi) = (-5.0, 5.0);
    let slo = s_at(lo).0;
    if slo.signum() == s_at(hi).0.signum() {
        println!("no transition in [-5,5] for bin {j}: s(-5) = {slo}, s(5) = {}", s_at(hi).0);
        return;
    }
    for _ in 0..200 {
        let m = 0.5 * (lo + hi);
        if s_at(m).0.signum() == slo.signum() { lo = m } else { hi = m }
    }
    let rs = 0.5 * (lo + hi);
    println!("card {} bin {} ({}) n_obs 0, bb_gobs {}, transition at r* = {rs:.15}  (V, T there: {:?})", a[1], j, model.bins[j], model.bb_gobs[j], s_at(rs));
    let mut e_r = vec![0.0; n];
    e_r[poi] = 1.0;
    for d in [-1e-2, -1e-3, -1e-5, -1e-7, 0.0, 1e-7, 1e-5, 1e-3, 1e-2] {
        let mut q = model.initial.clone();
        q[poi] = rs + d;
        let (f, g) = model.nll_and_grad(&q);
        let h = 1e-6;
        let fe = |dd: f64| { let mut qq = q.clone(); qq[poi] += dd; model.nll_and_grad(&qq) };
        let fd_g = (fe(h).0 - fe(-h).0) / (2.0 * h);
        let e = 1e-8;
        let hr_fwd = (fe(e).1[poi] - g[poi]) / e;
        let hr_bwd = (g[poi] - fe(-e).1[poi]) / e;
        let hv = krylov::hvp(&model, &q, &e_r);
        let st = s_at(rs + d);
        println!(
            "r*{d:+.0e}: pinned={} nll={f:.12} dNLL/dr analytic {:+.10} fd {:+.10} | H_rr hvp {:+.8} fd-fwd {:+.8} fd-bwd {:+.8} | hessian_diag {:+.8}",
            st.0 > 0.0, g[poi], fd_g, hv[poi], hr_fwd, hr_bwd, krylov::hessian_diag(&model, &q)[poi]
        );
    }
}
