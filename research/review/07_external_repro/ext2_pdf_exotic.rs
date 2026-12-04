//! T4 (pdf) Round 2: ExoticConstraint (gmM, trG, unif, dFD, dFD2) nll/grad dump for an independent mpmath
//! check (ext2_pdf_exotic_ref.py), plus Richardson finite differences of the library nll, and samplers.
use combine_fit::exotic_pdfs::ExoticConstraint as E;
use combine_fit::fit::Rng;

fn rich(c: &E, x: f64) -> f64 {
    // Richardson-extrapolated central difference of nll
    let f = |v: f64| c.nll_and_grad(v).0;
    let h0 = 1e-3 * x.abs().max(1e-3);
    let d = |h: f64| (f(x + h) - f(x - h)) / (2.0 * h);
    let (d1, d2, d3) = (d(h0), d(h0 / 2.0), d(h0 / 4.0));
    let r1 = (4.0 * d2 - d1) / 3.0;
    let r2 = (4.0 * d3 - d2) / 3.0;
    (16.0 * r2 - r1) / 15.0
}

fn dump(c: &E, desc: &str, xs: &[f64]) {
    for &x in xs {
        let (nll, g) = c.nll_and_grad(x);
        println!("PT {} {desc} x={x:.17e} nll={nll:.17e} grad={g:.17e} fd={:.17e}", c.kind_str(), rich(c, x));
    }
    let mut rng = Rng::new(12345);
    let n = 200_000;
    let mut s = 0.0;
    let mut s2 = 0.0;
    let mut nan = 0usize;
    let mut outside = 0usize;
    let (lo, hi) = c.support();
    for _ in 0..n {
        let v = c.sample(&mut rng);
        if !v.is_finite() {
            nan += 1;
            continue;
        }
        if v < lo || v > hi || !c.nll_and_grad(v).0.is_finite() {
            outside += 1;
        }
        s += v;
        s2 += v * v;
    }
    let m = s / n as f64;
    let var = s2 / n as f64 - m * m;
    println!(
        "SAMPLE {} {desc} n={n} mean={m:.8e} var={var:.8e} th_mean={:.8e} th_var={:.8e} nan={nan} outside_support_or_infnll={outside}",
        c.kind_str(),
        c.theoretical_mean(),
        c.theoretical_variance()
    );
}

fn main() {
    let nm = || "t".to_string();
    for &d in &[1e-3, 0.05, 0.3, 1.0, 3.0, 10.0] {
        let c = E::from_gmm_delta(nm(), 0, d).unwrap();
        dump(&c, &format!("delta={d:e}"), &[1e-8, 1e-3, 0.2, 0.5, 0.9, 1.0, 1.0 + d, 1.3, 3.0, 50.0]);
    }
    for &(mean, sigma, lo, hi) in &[
        (0.0, 1.0, -7.0, 7.0),
        (0.0, 1.0, -1.0 / 0.9, 7.0),
        (0.0, 1.0, -0.1, 0.1),
        (0.0, 1.0, 5.0, 6.0),
        (0.0, 1.0, 37.0, 38.0),
        (0.0, 1.0, 39.0, 40.0),
        (0.0, 1.0, -40.0, -39.0),
        (3.0, 0.01, 2.0, 4.0),
        (0.0, 1e-8, -1.0, 1.0),
        (0.0, 1e8, -1.0, 1.0),
    ] {
        let c = E::TruncatedGauss { name: nm(), param_idx: 0, mean, sigma, lo, hi };
        let xs: Vec<f64> = (0..=6).map(|i| lo + (hi - lo) * i as f64 / 6.0).collect();
        dump(&c, &format!("mean={mean:e} sigma={sigma:e} lo={lo:.17e} hi={hi:e}"), &xs);
    }
    for &(lo, hi) in &[(-1.0, 1.0), (0.0, 1e-12), (-1e12, 1e12)] {
        let c = E::Uniform { name: nm(), param_idx: 0, lo, hi };
        dump(&c, &format!("lo={lo:e} hi={hi:e}"), &[lo, 0.5 * (lo + hi), hi]);
    }
    for &(center, width) in &[(1.0, 0.1), (1.0, 1e-3), (0.0, 1.0), (-5.0, 1.0), (-50.0, 1.0), (-800.0, 1.0), (1e3, 1e-3)] {
        let c = E::FermiDirac { name: nm(), param_idx: 0, center, width };
        dump(&c, &format!("center={center:e} width={width:e}"), &[0.0, 1e-6, 0.5 * center.abs(), center.abs(), center.abs() + width, center.abs() + 10.0 * width, center.abs() + 40.0 * width]);
    }
    for &(lo, hi, width) in &[
        (-1.0, 1.0, 2.0),
        (-1.0, 1.0, 0.5),
        (-1.0, 1.0, 0.1),
        (-1.0, 1.0, 1e-3),
        (0.0, 0.0, 1.0),
        (0.0, 1e-9, 1.0),
        (0.0, 1e-7, 1.0),
        (-1.0, 1.0, 1e-6),
    ] {
        let c = E::DoubleFermiDirac { name: nm(), param_idx: 0, lo, hi, width };
        dump(&c, &format!("lo={lo:e} hi={hi:e} width={width:e}"), &[lo - 30.0 * width, lo - width, lo, 0.5 * (lo + hi), hi, hi + width, hi + 30.0 * width]);
    }
}
