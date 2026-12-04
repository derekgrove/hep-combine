//! T4 (pdf) Round 2: src/morph.rs (b58cd41) dump for independent numpy/scipy comparison
//! (ext2_pdf_morph_ref.py). One JSON object per line.
use combine_fit::morph::{
    horizontal_morph_1d, horizontal_morph_grid, moment_morph_1d, Extrapolation, MomentMorphMode,
    RbfKernel, Spline1D, Spline1DKind, SplineND, SplineNDOptions,
};

fn js(v: &[f64]) -> String {
    let s: Vec<String> = v.iter().map(|x| if x.is_finite() { format!("{x:.17e}") } else { "null".into() }).collect();
    format!("[{}]", s.join(","))
}
fn js2(v: &[Vec<f64>]) -> String {
    let s: Vec<String> = v.iter().map(|r| js(r)).collect();
    format!("[{}]", s.join(","))
}
fn erf(x: f64) -> f64 {
    // Abramowitz-Stegun 7.1.26 is too coarse; use erfc continued via libm-free series: rely on statrs-like approx
    // We only need binned Gaussian templates as *inputs*; exactness of the input is irrelevant because the
    // reference is computed from the same input counts. Use a high-accuracy W. J. Cody rational approx substitute:
    let t = 1.0 / (1.0 + 0.5 * x.abs());
    let y = 1.0 - t * (-x * x - 1.26551223 + t * (1.00002368 + t * (0.37409196 + t * (0.09678418 + t * (-0.18628806 + t * (0.27886807 + t * (-1.13520398 + t * (1.48851587 + t * (-0.82215223 + t * 0.17087277))))))))).exp();
    if x >= 0.0 { y } else { -y }
}
fn gauss_hist(edges: &[f64], mu: f64, s: f64, norm: f64) -> Vec<f64> {
    edges.windows(2).map(|w| norm * 0.5 * (erf((w[1] - mu) / (s * 2f64.sqrt())) - erf((w[0] - mu) / (s * 2f64.sqrt())))).collect()
}

fn hm(tag: &str, edges: &[f64], a: &[f64], b: &[f64], plo: f64, phi: f64, ws: &[f64]) {
    for &p in ws {
        match horizontal_morph_1d(edges, a, b, plo, phi, p) {
            Ok((c, d)) => {
                // finite-difference derivative
                let h = 1e-6 * (phi - plo).abs();
                let fd: Vec<f64> = match (horizontal_morph_1d(edges, a, b, plo, phi, p + h), horizontal_morph_1d(edges, a, b, plo, phi, p - h)) {
                    (Ok((cp, _)), Ok((cm, _))) => cp.iter().zip(&cm).map(|(x, y)| (x - y) / (2.0 * h)).collect(),
                    _ => vec![f64::NAN; c.len()],
                };
                println!("{{\"t\":\"hmorph\",\"tag\":\"{tag}\",\"edges\":{},\"a\":{},\"b\":{},\"plo\":{plo},\"phi\":{phi},\"p\":{p},\"c\":{},\"d\":{},\"fd\":{}}}", js(edges), js(a), js(b), js(&c), js(&d), js(&fd));
            }
            Err(e) => println!("{{\"t\":\"hmorph\",\"tag\":\"{tag}\",\"p\":{p},\"err\":\"{e}\"}}"),
        }
    }
}

fn main() {
    // ---------- horizontal morph ----------
    let edges: Vec<f64> = (0..=200).map(|i| i as f64 * 0.05).collect();
    let g1 = gauss_hist(&edges, 3.0, 0.5, 100.0);
    let g2 = gauss_hist(&edges, 6.0, 1.0, 300.0);
    hm("gauss", &edges, &g1, &g2, 0.0, 1.0, &[0.0, 0.3, 0.5, 0.77, 1.0, -0.5, 1.5]);
    hm("gauss_rev", &edges, &g1, &g2, 1.0, 0.0, &[0.3]);
    let mut gap1 = g1.clone();
    for v in gap1.iter_mut().skip(58).take(5) { *v = 0.0; }
    let mut gap2 = g2.clone();
    for v in gap2.iter_mut().skip(110).take(10) { *v = 0.0; }
    hm("gaps", &edges, &gap1, &gap2, 0.0, 1.0, &[0.25, 0.6]);
    let z = vec![0.0; 200];
    hm("zero_lo", &edges, &z, &g2, 0.0, 1.0, &[0.4]);
    hm("zero_both", &edges, &z, &z, 0.0, 1.0, &[0.4]);
    hm("identical", &edges, &g1, &g1, 0.0, 1.0, &[0.4]);
    let edges_v: Vec<f64> = (0..=40).map(|i| 10.0 * (i as f64 / 40.0).powi(2)).collect();
    let v1 = gauss_hist(&edges_v, 3.0, 0.5, 100.0);
    let v2 = gauss_hist(&edges_v, 6.0, 1.0, 50.0);
    hm("varbins", &edges_v, &v1, &v2, 0.0, 1.0, &[0.35]);
    // single-bin spike vs wide
    let mut spike = vec![0.0; 200];
    spike[100] = 10.0;
    hm("spike", &edges, &spike, &g2, 0.0, 1.0, &[0.5]);
    // grid
    let g3 = gauss_hist(&edges, 8.0, 0.3, 200.0);
    for &p in &[-1.0, 0.0, 0.5, 1.0, 1.5, 2.0, 3.0] {
        match horizontal_morph_grid(&edges, &[g1.clone(), g2.clone(), g3.clone()], &[0.0, 1.0, 2.0], p) {
            Ok((c, d)) => println!("{{\"t\":\"hgrid\",\"p\":{p},\"c\":{},\"d\":{}}}", js(&c), js(&d)),
            Err(e) => println!("{{\"t\":\"hgrid\",\"p\":{p},\"err\":\"{e}\"}}"),
        }
    }
    println!("{{\"t\":\"tpl\",\"edges\":{},\"g1\":{},\"g2\":{},\"g3\":{}}}", js(&edges), js(&g1), js(&g2), js(&g3));

    // ---------- moment morph ----------
    let modes = [
        ("Linear", MomentMorphMode::Linear),
        ("NonLinear", MomentMorphMode::NonLinear),
        ("NonLinearPosFractions", MomentMorphMode::NonLinearPosFractions),
        ("NonLinearLinFractions", MomentMorphMode::NonLinearLinFractions),
        ("SineLinear", MomentMorphMode::SineLinear),
    ];
    let tpls = vec![g1.clone(), g2.clone(), g3.clone()];
    for (mn, mode) in modes {
        for &p in &[-0.5, 0.0, 0.25, 0.5, 1.0, 1.4, 2.0, 2.5, 4.0] {
            for (nt, tp, gv) in [(2usize, &tpls[..2], &[0.0, 1.0][..]), (3, &tpls[..], &[0.0, 1.0, 2.0][..])] {
                match moment_morph_1d(&edges, tp, gv, p, mode) {
                    Ok((c, d)) => {
                        let h = 1e-6;
                        let fd: Vec<f64> = match (moment_morph_1d(&edges, tp, gv, p + h, mode), moment_morph_1d(&edges, tp, gv, p - h, mode)) {
                            (Ok((cp, _)), Ok((cm, _))) => cp.iter().zip(&cm).map(|(x, y)| (x - y) / (2.0 * h)).collect(),
                            _ => vec![f64::NAN; c.len()],
                        };
                        println!("{{\"t\":\"mmorph\",\"mode\":\"{mn}\",\"nt\":{nt},\"p\":{p},\"c\":{},\"d\":{},\"fd\":{}}}", js(&c), js(&d), js(&fd));
                    }
                    Err(e) => println!("{{\"t\":\"mmorph\",\"mode\":\"{mn}\",\"nt\":{nt},\"p\":{p},\"err\":\"{e}\"}}"),
                }
            }
        }
    }
    // unsorted / duplicate grid
    println!("{{\"t\":\"mm_unsorted\",\"r\":\"{:?}\"}}", moment_morph_1d(&edges, &tpls[..2], &[1.0, 0.0], 0.5, MomentMorphMode::Linear).err());
    println!("{{\"t\":\"mm_dup\",\"r\":\"{:?}\"}}", moment_morph_1d(&edges, &tpls[..2], &[1.0, 1.0], 0.5, MomentMorphMode::Linear).err());

    // ---------- Spline1D ----------
    let xs_sets: Vec<(&str, Vec<f64>, Vec<f64>)> = vec![
        ("smooth", (0..12).map(|i| (i as f64).powf(1.3) * 0.7).collect(), (0..12).map(|i| ((i as f64).powf(1.3) * 0.7).sin() * 3.0 + 0.1 * i as f64).collect()),
        ("monotone_steps", vec![0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0], vec![0.0, 0.0, 0.1, 5.0, 5.1, 5.1, 9.0, 9.0]),
        ("two", vec![1.0, 2.0], vec![3.0, -1.0]),
        ("three", vec![0.0, 1.0, 3.0], vec![1.0, 2.0, 0.0]),
        ("outlier", vec![0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0], vec![1.0, 1.0, 1.0, 10.0, 1.0, 1.0, 1.0]),
    ];
    let kinds: Vec<(&str, Spline1DKind)> = vec![
        ("natural", Spline1DKind::CubicNatural),
        ("clamped", Spline1DKind::CubicClamped(0.5, -0.25)),
        ("notaknot", Spline1DKind::CubicNotAKnot),
        ("akima", Spline1DKind::Akima),
        ("pchip", Spline1DKind::Pchip),
    ];
    for (sn, xs, ys) in &xs_sets {
        for (kn, k) in &kinds {
            let sp = match Spline1D::new(xs, ys, *k) {
                Ok(s) => s,
                Err(e) => {
                    println!("{{\"t\":\"spline\",\"set\":\"{sn}\",\"kind\":\"{kn}\",\"err\":\"{e}\"}}");
                    continue;
                }
            };
            let (lo, hi) = (xs[0], xs[xs.len() - 1]);
            let mut q: Vec<f64> = (0..=400).map(|i| lo + (hi - lo) * i as f64 / 400.0).collect();
            q.extend_from_slice(xs);
            let vals: Vec<f64> = q.iter().map(|&x| sp.eval(x)).collect();
            let ders: Vec<f64> = q.iter().map(|&x| sp.eval_and_deriv(x).1).collect();
            // left/right one-sided derivative limits at knots
            let dl: Vec<f64> = xs.iter().map(|&x| { let h = 1e-7 * (1.0 + x.abs()); (sp.eval(x) - sp.eval(x - h)) / h }).collect();
            let dr: Vec<f64> = xs.iter().map(|&x| { let h = 1e-7 * (1.0 + x.abs()); (sp.eval(x + h) - sp.eval(x)) / h }).collect();
            let d2l: Vec<f64> = xs.iter().map(|&x| sp.eval_deriv2(x - 1e-9 * (1.0 + x.abs()))).collect();
            let d2r: Vec<f64> = xs.iter().map(|&x| sp.eval_deriv2(x + 1e-9 * (1.0 + x.abs()))).collect();
            let ext_x = [lo - 1.0, lo - 0.1, hi + 0.1, hi + 1.0];
            let mut ext = Vec::new();
            for e in [Extrapolation::Linear, Extrapolation::Clamp, Extrapolation::Polynomial] {
                let s2 = sp.clone().with_extrapolation(e);
                ext.push(ext_x.iter().map(|&x| s2.eval(x)).collect::<Vec<f64>>());
                ext.push(ext_x.iter().map(|&x| s2.eval_and_deriv(x).1).collect::<Vec<f64>>());
            }
            println!("{{\"t\":\"spline\",\"set\":\"{sn}\",\"kind\":\"{kn}\",\"xs\":{},\"ys\":{},\"q\":{},\"v\":{},\"dv\":{},\"dl\":{},\"dr\":{},\"d2l\":{},\"d2r\":{},\"ext_x\":{},\"ext\":{}}}",
                js(xs), js(ys), js(&q), js(&vals), js(&ders), js(&dl), js(&dr), js(&d2l), js(&d2r), js(&ext_x), js2(&ext));
        }
    }
    println!("{{\"t\":\"spline_dup\",\"r\":\"{:?}\"}}", Spline1D::new(&[0.0, 1.0, 1.0, 2.0], &[0.0, 1.0, 2.0, 3.0], Spline1DKind::Akima).err());

    // ---------- SplineND ----------
    let mut seed = 7u64;
    let mut rnd = move || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        (seed >> 11) as f64 / (1u64 << 53) as f64
    };
    let f = |x: &[f64]| -> f64 { x.iter().enumerate().map(|(d, &v)| ((d + 1) as f64 * v).sin()).sum::<f64>() + 0.3 * x[0] };
    let kernels: Vec<(&str, RbfKernel)> = vec![
        ("thin_plate_spline", RbfKernel::ThinPlate),
        ("cubic", RbfKernel::Cubic),
        ("gaussian", RbfKernel::Gaussian(1.5)),
        ("multiquadric", RbfKernel::Multiquadric(0.7)),
    ];
    for ndim in 1..=4usize {
        let m = [8usize, 30, 60, 100][ndim - 1];
        let pts: Vec<Vec<f64>> = (0..m).map(|_| (0..ndim).map(|_| rnd() * 2.0).collect()).collect();
        let vals: Vec<f64> = pts.iter().map(|p| f(p)).collect();
        let qs: Vec<Vec<f64>> = (0..20).map(|_| (0..ndim).map(|_| 0.2 + rnd() * 1.6).collect()).collect();
        for (kn, k) in &kernels {
            for (poly, resc) in [(true, false), (false, false), (true, true)] {
                let opts = SplineNDOptions { rescale: resc, regularization: 0.0, linear_polynomial: poly };
                match SplineND::with_options(&pts, &vals, *k, opts) {
                    Ok(s) => {
                        let at_nodes: Vec<f64> = pts.iter().zip(&vals).map(|(p, v)| s.eval(p) - v).collect();
                        let qv: Vec<f64> = qs.iter().map(|q| s.eval(q)).collect();
                        // gradient vs central differences
                        let mut gerr = 0.0_f64;
                        for q in &qs {
                            let (_, g) = s.eval_and_grad(q);
                            for d in 0..ndim {
                                let h = 1e-6;
                                let mut a = q.clone();
                                let mut b = q.clone();
                                a[d] += h;
                                b[d] -= h;
                                let fd = (s.eval(&a) - s.eval(&b)) / (2.0 * h);
                                gerr = gerr.max((fd - g[d]).abs() / g[d].abs().max(1.0));
                            }
                        }
                        println!("{{\"t\":\"rbf\",\"ndim\":{ndim},\"kernel\":\"{kn}\",\"poly\":{poly},\"rescale\":{resc},\"pts\":{},\"vals\":{},\"qs\":{},\"qv\":{},\"node_resid\":{},\"grad_fd_err\":{gerr:e}}}",
                            js2(&pts), js(&vals), js2(&qs), js(&qv), js(&at_nodes));
                    }
                    Err(e) => println!("{{\"t\":\"rbf\",\"ndim\":{ndim},\"kernel\":\"{kn}\",\"poly\":{poly},\"err\":\"{e}\"}}"),
                }
            }
        }
    }
    // singular / near-singular: duplicate points, near-duplicates
    let base: Vec<Vec<f64>> = (0..10).map(|i| vec![i as f64 * 0.1, (i as f64 * 0.37).sin()]).collect();
    for (tag, dx, dv) in [("dup_same", 0.0, 0.0), ("dup_diff", 0.0, 1.0), ("near1e-8_diff", 1e-8, 1.0), ("near1e-12_diff", 1e-12, 1.0), ("near1e-8_same", 1e-8, 0.0)] {
        let mut pts = base.clone();
        let mut vals: Vec<f64> = pts.iter().map(|p| f(p)).collect();
        pts.push(vec![base[4][0] + dx, base[4][1]]);
        vals.push(vals[4] + dv);
        for (kn, k) in &kernels {
            for poly in [true, false] {
                let opts = SplineNDOptions { rescale: true, regularization: 0.0, linear_polynomial: poly };
                match SplineND::with_options(&pts, &vals, *k, opts) {
                    Ok(s) => {
                        let at_nodes: Vec<f64> = pts.iter().zip(&vals).map(|(p, v)| s.eval(p) - v).collect();
                        let maxw = s.eval(&[0.45, 0.5]);
                        println!("{{\"t\":\"rbf_sing\",\"tag\":\"{tag}\",\"kernel\":\"{kn}\",\"poly\":{poly},\"node_resid\":{},\"f_mid\":{maxw:e}}}", js(&at_nodes));
                    }
                    Err(e) => println!("{{\"t\":\"rbf_sing\",\"tag\":\"{tag}\",\"kernel\":\"{kn}\",\"poly\":{poly},\"err\":\"{e}\"}}"),
                }
            }
        }
    }
    // conditioning growth: Gaussian kernel, many close points in 1D
    for &m in &[10usize, 40, 160, 640] {
        let pts: Vec<Vec<f64>> = (0..m).map(|i| vec![i as f64 / (m - 1) as f64]).collect();
        let vals: Vec<f64> = pts.iter().map(|p| (6.0 * p[0]).sin()).collect();
        for (kn, k) in &kernels {
            let opts = SplineNDOptions { rescale: false, regularization: 0.0, linear_polynomial: true };
            match SplineND::with_options(&pts, &vals, *k, opts) {
                Ok(s) => {
                    let mut worst_node = 0.0_f64;
                    for (p, v) in pts.iter().zip(&vals) {
                        worst_node = worst_node.max((s.eval(p) - v).abs());
                    }
                    let mut worst_mid = 0.0_f64;
                    for i in 0..(m - 1) {
                        let x = (i as f64 + 0.5) / (m - 1) as f64;
                        worst_mid = worst_mid.max((s.eval(&[x]) - (6.0 * x).sin()).abs());
                    }
                    println!("{{\"t\":\"rbf_cond\",\"m\":{m},\"kernel\":\"{kn}\",\"worst_node\":{worst_node:e},\"worst_mid\":{worst_mid:e}}}");
                }
                Err(e) => println!("{{\"t\":\"rbf_cond\",\"m\":{m},\"kernel\":\"{kn}\",\"err\":\"{e}\"}}"),
            }
        }
    }
}
