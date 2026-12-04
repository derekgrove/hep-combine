//! T1/eng: covariance at the fit minimum by every route the library offers, against an independent Hessian.
//! usage: eng_covcheck <card> [name=value ...fixed]
//! Prints, per free parameter: value; `fit` error (FitResult.errors); `robust_hesse` error; `fit_krylov` POI error;
//! `poi_covariance_matrix_free` (no fixed / held-at-bound fixed); and the error from the inverse of the free block
//! (held-at-bound parameters removed) of a value-only Richardson finite-difference Hessian of `Model::nll`
//! with per-parameter relative steps h_k = 1e-3 * max(|x_k|, 1e-300) (one-sided at a bound).
use combine_fit::krylov;
use nalgebra::DMatrix;

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let (_c, model) = combine_fit::load(&a[1], "125", &combine_fit::quiet).expect("load");
    let fixed: Vec<(String, f64)> = a[2..]
        .iter()
        .map(|s| {
            let (n, v) = s.split_once('=').unwrap();
            (n.to_string(), v.parse().unwrap())
        })
        .collect();
    let res = combine_fit::fit(&model, &fixed, None, &|s: &str| println!("  fit log: {s}")).expect("fit");
    let p = res.point.clone();
    let n = model.names.len();
    let free: Vec<usize> = res.names.iter().map(|nm| model.names.iter().position(|m| m == nm).unwrap()).collect();
    let nf = free.len();
    let (f0, g0) = model.nll_and_grad(&p);
    // value-only FD Hessian on the free parameters
    let hs: Vec<f64> = free.iter().map(|&k| 1e-3 * if p[k] != 0.0 { p[k].abs() } else { 1e-3 }).collect();
    let fe = |d: &[(usize, f64)]| {
        let mut q = p.clone();
        for &(k, v) in d {
            q[k] += v;
        }
        model.nll(&q)
    };
    let at_lo: Vec<bool> = free.iter().map(|&k| p[k] - 2.0 * 1e-3 * p[k].abs().max(1e-3) < model.bounds[k].0).collect();
    let mut h = DMatrix::zeros(nf, nf);
    for i in 0..nf {
        let (ki, hi) = (free[i], hs[i]);
        // second derivative along i: central where possible, otherwise forward 4-point
        let dii = |hh: f64| {
            if at_lo[i] {
                (2.0 * f0 - 5.0 * fe(&[(ki, hh)]) + 4.0 * fe(&[(ki, 2.0 * hh)]) - fe(&[(ki, 3.0 * hh)])) / (hh * hh)
            } else {
                (fe(&[(ki, hh)]) - 2.0 * f0 + fe(&[(ki, -hh)])) / (hh * hh)
            }
        };
        h[(i, i)] = if at_lo[i] { dii(hi) } else { (4.0 * dii(hi / 2.0) - dii(hi)) / 3.0 };
        for j in 0..i {
            let (kj, hj) = (free[j], hs[j]);
            let sgn_i = 1.0;
            let sgn_j = 1.0;
            let dij = |a: f64, b: f64| {
                if at_lo[i] || at_lo[j] {
                    // forward mixed difference
                    (fe(&[(ki, a), (kj, b)]) - fe(&[(ki, a)]) - fe(&[(kj, b)]) + f0) / (a * b)
                } else {
                    (fe(&[(ki, a), (kj, b)]) - fe(&[(ki, a), (kj, -b)]) - fe(&[(ki, -a), (kj, b)]) + fe(&[(ki, -a), (kj, -b)])) / (4.0 * a * b)
                }
            };
            let v = if at_lo[i] || at_lo[j] { 2.0 * dij(sgn_i * hi / 2.0, sgn_j * hj / 2.0) - dij(hi, hj) } else { (4.0 * dij(hi / 2.0, hj / 2.0) - dij(hi, hj)) / 3.0 };
            h[(i, j)] = v;
            h[(j, i)] = v;
        }
    }
    let held: Vec<bool> = free
        .iter()
        .map(|&k| {
            let (lo, hi) = model.bounds[k];
            (p[k] <= lo + 1e-12 * lo.abs().max(1e-300) && g0[k] > 0.0) || (p[k] >= hi - 1e-12 * hi.abs().max(1e-300) && g0[k] < 0.0)
        })
        .collect();
    let fidx: Vec<usize> = (0..nf).filter(|&i| !held[i]).collect();
    let hsub = DMatrix::from_fn(fidx.len(), fidx.len(), |r, c| h[(fidx[r], fidx[c])]);
    let cov_sub = hsub.clone().try_inverse();
    let full_inv = h.clone().try_inverse();
    let eig = h.clone().symmetric_eigen();
    let minev = eig.eigenvalues.iter().cloned().fold(f64::INFINITY, f64::min);
    // robust_hesse
    let bounds: Vec<(f64, f64)> = free.iter().map(|&k| model.bounds[k]).collect();
    let x: Vec<f64> = free.iter().map(|&k| p[k]).collect();
    let start: Vec<f64> = res.errors.clone(); // as robust_hesse::apply (fit errors as first trial steps)
    let pc = p.clone();
    let fr = free.clone();
    let nllf = move |xx: &[f64]| {
        let mut q = pc.clone();
        for (i, &k) in fr.iter().enumerate() {
            q[k] = xx[i];
        }
        model.nll(&q)
    };
    let (_c2, model2) = combine_fit::load(&a[1], "125", &combine_fit::quiet).expect("load");
    let model = model2;
    let rh = combine_fit::robust_hesse::robust_hesse(&nllf, &x, &start, &bounds);
    let kopts = krylov::KrylovOptions::default();
    let kr = krylov::fit_krylov(&model, &fixed, None, &kopts, &combine_fit::quiet);
    let held_idx: Vec<usize> = free.iter().zip(&held).filter(|(_, &h)| h).map(|(&k, _)| k).collect();
    let fixed_idx: Vec<usize> = fixed.iter().filter_map(|(nm, _)| model.names.iter().position(|m| m == nm)).collect();
    println!(
        "{}: fit converged={} msg={:?} edm={:.2e} nll={:.10} | FD-H min eigenvalue {:.4e} | held at bound: {:?} | fit_krylov: {}",
        a[1], res.converged, res.message, res.edm, res.nll, minev,
        free.iter().zip(&held).filter(|(_, &h)| h).map(|(&k, _)| model.names[k].clone()).collect::<Vec<_>>(),
        match &kr { Ok(k) => format!("conv={} msg={:?} nll={:.10} poi_errors={:?}", k.converged, k.message, k.nll, k.poi_errors), Err(e) => e.clone() }
    );
    println!("{:<14} {:>15} {:>13} {:>13} {:>13} {:>13} {:>13} {:>13}", "param", "value", "fit", "robustHesse", "FDfreeBlock", "FDfullInv", "pcmf(none)", "pcmf(held)");
    for (i, &k) in free.iter().enumerate() {
        let sub = fidx.iter().position(|&q| q == i).and_then(|r| cov_sub.as_ref().map(|c| c[(r, r)].sqrt()));
        let full = full_inv.as_ref().map(|c| c[(i, i)].sqrt());
        let pc_none = krylov::poi_covariance_matrix_free(&model, &p, &fixed_idx, &[k], 1e-12).map(|c| c[(0, 0)].sqrt()).unwrap_or(f64::NAN);
        let mut fh = fixed_idx.clone();
        fh.extend(held_idx.iter().copied().filter(|&q| q != k));
        let pc_held = krylov::poi_covariance_matrix_free(&model, &p, &fh, &[k], 1e-12).map(|c| c[(0, 0)].sqrt()).unwrap_or(f64::NAN);
        let _ = n;
        println!(
            "{:<14} {:>15.8e} {:>13.6e} {:>13.6e} {:>13.6e} {:>13.6e} {:>13.6e} {:>13.6e}",
            model.names[k], p[k], res.errors[i], rh.errors[i], sub.unwrap_or(f64::NAN), full.unwrap_or(f64::NAN), pc_none, pc_held
        );
    }
}
