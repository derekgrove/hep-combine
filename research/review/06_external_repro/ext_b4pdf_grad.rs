//! External review probe b4pdf step 6: analytic gradient of eval_norm_and_grad vs central differences
//! for every Pdf enum variant at three parameter points (and a few x points each).
//! FD: Richardson-extrapolated central difference at 4 step sizes; the best-agreeing step is kept
//! (so FD noise/truncation cannot manufacture a discrepancy, only hide a tiny one).
use combine_fit::formula::parse;
use combine_fit::pdfs::*;

type P = ParamRef;

fn check(name: &str, pdf: &Pdf, dom: &[(f64, f64)], pts: &[Vec<f64>], xs: &[Vec<f64>]) {
    let mut worst = (0.0_f64, String::new());
    let mut n = 0;
    for p in pts {
        for x in xs {
            let mut g = vec![0.0; p.len()];
            let f0 = match pdf.eval_norm_and_grad(x, dom, p, &mut g) {
                Ok(v) => v,
                Err(e) => {
                    println!("GERR\t{name}\t{p:?}\t{x:?}\t{e}");
                    continue;
                }
            };
            for i in 0..p.len() {
                let sc = p[i].abs().max(0.1);
                let mut best = f64::INFINITY;
                let mut best_fd = f64::NAN;
                for &hr in &[1e-2, 1e-3, 1e-4, 1e-5, 1e-6] {
                    let h = hr * sc;
                    let d = |hh: f64| {
                        let mut pp = p.clone();
                        pp[i] = p[i] + hh;
                        let a = pdf.eval_norm(x, dom, &pp).unwrap_or(f64::NAN);
                        pp[i] = p[i] - hh;
                        let b = pdf.eval_norm(x, dom, &pp).unwrap_or(f64::NAN);
                        (a - b) / (2.0 * hh)
                    };
                    let r = (4.0 * d(h / 2.0) - d(h)) / 3.0;
                    let floor = 1e-8 * f0.abs() / sc;
                    let e = (g[i] - r).abs() / r.abs().max(g[i].abs()).max(floor).max(1e-300);
                    if e < best {
                        best = e;
                        best_fd = r;
                    }
                }
                n += 1;
                if !(best <= worst.0) {
                    worst = (best, format!("p={p:?} x={x:?} i={i} analytic={:e} fd={best_fd:e} f={f0:e}", g[i]));
                }
            }
        }
    }
    println!("GRAD\t{name}\t{n}\t{:e}\t{}", worst.0, worst.1);
}

fn main() {
    let d1 = [(100.0, 150.0)];
    let xs1: Vec<Vec<f64>> = vec![vec![101.0], vec![124.3], vec![141.7]];
    let g = |m: P, s: P| Pdf::Gaussian(Gaussian { obs_idx: 0, mean: m, sigma: s });
    check("Gaussian", &g(P::Param(0), P::Param(1)), &d1, &[vec![125.0, 3.0], vec![110.0, 0.7], vec![149.0, 20.0]], &xs1);
    check("CrystalBall", &Pdf::CrystalBall(CrystalBall { obs_idx: 0, mean: P::Param(0), sigma: P::Param(1), alpha: P::Param(2), n: P::Param(3) }), &d1,
        &[vec![125.0, 1.5, 1.2, 3.0], vec![125.0, 1.5, -0.8, 1.0001], vec![120.0, 4.0, 2.5, 40.0]], &xs1);
    check("DoubleCrystalBall", &Pdf::DoubleCrystalBall(DoubleCrystalBall { obs_idx: 0, mean: P::Param(0), sigma: P::Param(1), alpha_l: P::Param(2), n_l: P::Param(3), alpha_r: P::Param(4), n_r: P::Param(5) }), &d1,
        &[vec![125.0, 1.5, 1.2, 3.0, 1.8, 5.0], vec![125.0, 1.5, 0.5, 1.0, 0.5, 1.0], vec![130.0, 2.0, 3.0, 150.0, 0.05, 2.0]], &xs1);
    check("Voigtian", &Pdf::Voigtian(Voigtian { obs_idx: 0, mean: P::Param(0), width: P::Param(1), sigma: P::Param(2) }), &d1,
        &[vec![125.0, 2.0, 1.5], vec![125.0, 0.004, 1.5], vec![125.0, 3.0, 0.01]], &xs1);
    check("BreitWigner", &Pdf::BreitWigner(BreitWigner { obs_idx: 0, mean: P::Param(0), width: P::Param(1) }), &d1,
        &[vec![125.0, 2.0], vec![125.0, 0.01], vec![100.0, 50.0]], &xs1);
    check("Landau", &Pdf::Landau(Landau { obs_idx: 0, mpv: P::Param(0), sigma: P::Param(1) }), &d1,
        &[vec![110.0, 2.0], vec![125.0, 0.5], vec![100.0, 10.0]], &xs1);
    check("Argus", &Pdf::Argus(Argus { obs_idx: 0, m0: P::Param(0), c: P::Param(1), p: P::Param(2) }), &[(5.0, 5.3)],
        &[vec![5.29, -20.0, 0.5], vec![5.29, -60.0, 0.5], vec![5.29, -5.0, 1.5]], &[vec![5.1], vec![5.25], vec![5.285]]);
    let d2 = [(100.0, 180.0)];
    let xs2: Vec<Vec<f64>> = vec![vec![100.5], vec![131.0], vec![177.0]];
    check("Exponential", &Pdf::Exponential(Exponential { obs_idx: 0, lambda: P::Param(0) }), &d2, &[vec![-0.05], vec![1e-9], vec![0.02]], &xs2);
    check("SumExp", &Pdf::SumExp(SumExp { obs_idx: 0, terms: vec![(P::Param(0), P::Param(1)), (P::Param(2), P::Param(3))] }), &d2,
        &[vec![1.0, -0.05, 0.5, -0.01], vec![1.0, -0.1, 2.0, 1e-9], vec![0.3, 0.01, 1.0, -0.2]], &xs2);
    check("PowerLaw", &Pdf::PowerLaw(PowerLaw { obs_idx: 0, alpha: P::Param(0) }), &d2, &[vec![-1.0], vec![-4.5], vec![2.2]], &xs2);
    for sq in [false, true] {
        check(if sq { "Bernstein(squared)" } else { "Bernstein" }, &Pdf::Bernstein(Bernstein { obs_idx: 0, x_min: 100.0, x_max: 180.0, coeffs: (0..5).map(P::Param).collect(), squared_coeffs: sq }), &[(110.0, 170.0)],
            &[vec![1.0, 0.5, 0.8, 0.3, 1.2], vec![0.1, 2.0, 0.01, 1.0, 0.5], vec![1.0, 1.0, 1.0, 1.0, 1.0]], &xs2[1..].to_vec());
    }
    check("Chebychev", &Pdf::Chebychev(Chebychev { obs_idx: 0, x_min: 100.0, x_max: 180.0, coeffs: (0..5).map(P::Param).collect() }), &[(110.0, 170.0)],
        &[vec![0.1, -0.2, 0.05, 0.1, -0.03], vec![0.5, 0.0, 0.0, 0.0, 0.0], vec![-0.3, 0.2, -0.1, 0.05, 0.02]], &xs2[1..].to_vec());
    check("Laurent", &Pdf::Laurent(Laurent::cms_diphoton(0, (0..3).map(P::Param).collect())), &d2,
        &[vec![1.0, 0.1, 0.01], vec![0.5, 2.0, 0.0], vec![1.0, -0.001, 1e-3]], &xs2);
    check("Dijet", &Pdf::Dijet(Dijet { obs_idx: 0, sqrt_s: 13000.0, params: (0..4).map(P::Param).collect() }), &[(1000.0, 8000.0)],
        &[vec![10.0, -5.0, -0.3, 0.02], vec![5.0, -3.0, 0.0, 0.0], vec![20.0, -7.0, -0.5, -0.05]], &[vec![1100.0], vec![3000.0], vec![7500.0]]);
    let gen = GenericPdf::from_str("exp(-0.5*((@0-@1)/@2)^2)+@3", vec![GenericArg::Obs(0), GenericArg::Param(P::Param(0)), GenericArg::Param(P::Param(1)), GenericArg::Param(P::Param(2))]).unwrap();
    check("Generic", &Pdf::Generic(gen), &d1, &[vec![125.0, 3.0, 0.01], vec![120.0, 10.0, 0.5], vec![130.0, 1.0, 1e-4]], &xs1);
    let hist = Pdf::Hist(HistPdf { obs_idx: 0, bin_edges: vec![100.0, 110.0, 130.0, 150.0], bin_contents: vec![1.0, 5.0, 2.0], interpolation: HistInterpolation::Linear });
    check("Hist(no params; checks zero grad)", &hist, &d1, &[vec![0.0]], &xs1);
    let e = |l: P| Pdf::Exponential(Exponential { obs_idx: 0, lambda: l });
    let cheb = Pdf::Chebychev(Chebychev { obs_idx: 0, x_min: 100.0, x_max: 150.0, coeffs: vec![P::Param(5)] });
    let ab = vec![g(P::Param(0), P::Param(1)), e(P::Param(2)), cheb.clone()];
    let pts_add = [vec![125.0, 3.0, -0.05, 0.3, 0.4, 0.2], vec![130.0, 1.0, 0.01, 0.8, 0.1, -0.4], vec![105.0, 6.0, -0.2, 0.05, 0.9, 0.0]];
    check("Add(nonrecursive)", &Pdf::Add(AddPdf { pdfs: ab.clone(), coeffs: vec![P::Param(3), P::Param(4)], mode: AddMode::Fractions { recursive: false } }), &d1, &pts_add, &xs1);
    check("Add(recursive)", &Pdf::Add(AddPdf { pdfs: ab.clone(), coeffs: vec![P::Param(3), P::Param(4)], mode: AddMode::Fractions { recursive: true } }), &d1, &pts_add, &xs1);
    check("Add(extended)", &Pdf::Add(AddPdf { pdfs: ab.clone(), coeffs: vec![P::Param(3), P::Param(4), P::Const(0.2)], mode: AddMode::Extended }), &d1, &pts_add, &xs1);
    // Prod: factorized 2D, overlapping 1D, conditional per-event-error
    let dom2 = [(100.0, 150.0), (0.5, 30.0)];
    let xs2d: Vec<Vec<f64>> = vec![vec![101.0, 3.0], vec![124.3, 0.9], vec![141.7, 25.0]];
    let pts3 = [vec![125.0, 3.0, -0.05, 0.3], vec![130.0, 1.0, 0.01, 1.2], vec![105.0, 6.0, -0.2, 0.05]];
    check("Prod(factorized 2D)", &Pdf::Prod(ProdPdf::factorized(vec![g(P::Param(0), P::Param(1)), Pdf::Exponential(Exponential { obs_idx: 1, lambda: P::Param(2) })])), &dom2, &pts3, &xs2d);
    check("Prod(overlapping 1D)", &Pdf::Prod(ProdPdf::factorized(vec![g(P::Param(0), P::Param(1)), e(P::Param(2))])), &d1, &pts3, &xs1);
    let sig = P::MixedExpr(parse("@0*@1").unwrap(), vec![VarBinding::Param(3), VarBinding::Obs(1)]);
    let condg = Pdf::Gaussian(Gaussian { obs_idx: 0, mean: P::Param(0), sigma: sig });
    check("Prod(conditional)", &Pdf::Prod(ProdPdf::new(vec![
        ProdFactor { pdf: condg.clone(), conditional_obs: Some(vec![0]) },
        ProdFactor { pdf: Pdf::Exponential(Exponential { obs_idx: 1, lambda: P::Param(2) }), conditional_obs: None },
    ])), &dom2, &pts3, &xs2d);
    let addc = Pdf::Add(AddPdf { pdfs: vec![condg, e(P::Param(1))], coeffs: vec![P::Const(0.7)], mode: AddMode::Fractions { recursive: false } });
    check("Prod(conditional AddPdf)", &Pdf::Prod(ProdPdf::new(vec![
        ProdFactor { pdf: addc, conditional_obs: Some(vec![0]) },
        ProdFactor { pdf: Pdf::Exponential(Exponential { obs_idx: 1, lambda: P::Param(2) }), conditional_obs: None },
    ])), &dom2, &[vec![125.0, -0.03, -0.12, 1.1], vec![130.0, 0.01, -0.05, 0.4], vec![105.0, -0.2, -0.2, 2.0]], &xs2d);
    check("ParametricShapeBin", &Pdf::ParametricShapeBin(ParametricShapeBinPdf { pdf: Box::new(g(P::Param(0), P::Param(1))), bin_edges: vec![100.0, 110.0, 120.0, 123.0, 127.0, 135.0, 150.0] }), &d1,
        &[vec![125.0, 3.0], vec![110.0, 0.7], vec![149.0, 20.0]], &xs1);
    // Voigtian with gradient: where does the adaptive quadrature give up?
    let vo = Pdf::Voigtian(Voigtian { obs_idx: 0, mean: P::Param(0), width: P::Param(1), sigma: P::Param(2) });
    for &w in &[3.0, 0.5] {
        for &s in &[1.0, 0.3, 0.1, 0.05, 0.03, 0.01, 3e-3, 1e-3, 1e-4, 1e-6, 1e-8] {
            let mut gg = vec![0.0; 3];
            let r1 = vo.eval_norm_and_grad(&[124.3], &d1, &[125.0, w, s], &mut gg);
            let r0 = vo.eval_norm(&[124.3], &d1, &[125.0, w, s]);
            println!("VOSCAN\t{w:e}\t{s:e}\twithgrad={}\tnograd={}", match r1 { Ok(v) => format!("{v:e}"), Err(e) => e }, match r0 { Ok(v) => format!("{v:e}"), Err(e) => e });
        }
    }
    // erfc spot values for the far-tail Gaussian finding
    for &v in &[20.0, 25.0, 26.0, 26.16295, 26.5, 26.8, 27.0] {
        println!("ERFC\t{v:e}\t{:e}", special::erfc(v));
    }
}
