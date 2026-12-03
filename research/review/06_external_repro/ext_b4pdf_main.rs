//! External review probe b4pdf (steps 1-5): ProdPdf conditional factors, DoubleCrystalBall,
//! numerical-normalisation paths, AddPdf coefficient edge cases, tail/limit cases.
//! Prints TSV rows; arbitrary-precision references live in ext_b4pdf_ref.py.
use combine_fit::formula::parse;
use combine_fit::pdfs::*;

type P = ParamRef;

fn fmt(r: &Result<f64, String>) -> String {
    match r {
        Ok(v) => format!("{v:e}"),
        Err(e) => format!("ERR:{}", e.replace(['\t', '\n'], " ")),
    }
}

/// Richardson-extrapolated central difference of eval_norm vs analytic gradient; returns max rel err.
fn grad_check(pdf: &Pdf, x: &[f64], dom: &[(f64, f64)], p: &[f64], idx: &[usize]) -> (f64, usize) {
    let mut g = vec![0.0; p.len()];
    let f0 = match pdf.eval_norm_and_grad(x, dom, p, &mut g) {
        Ok(v) => v,
        Err(_) => return (f64::NAN, 0),
    };
    let mut worst = (0.0_f64, 0usize);
    for &i in idx {
        let h = 1e-4 * p[i].abs().max(1e-2);
        let d = |hh: f64| {
            let mut pp = p.to_vec();
            pp[i] = p[i] + hh;
            let a = pdf.eval_norm(x, dom, &pp).unwrap_or(f64::NAN);
            pp[i] = p[i] - hh;
            let b = pdf.eval_norm(x, dom, &pp).unwrap_or(f64::NAN);
            (a - b) / (2.0 * hh)
        };
        let r = (4.0 * d(h / 2.0) - d(h)) / 3.0;
        let scale = r.abs().max(g[i].abs()).max(1e-9 * f0.abs() / p[i].abs().max(1e-2));
        let e = (g[i] - r).abs() / scale;
        if !(e <= worst.0) {
            worst = (e, i);
        }
    }
    worst
}

/// Composite 64-pt GL over [a,b] with n panels.
fn quad<F: FnMut(f64) -> f64>(a: f64, b: f64, n: usize, mut f: F) -> f64 {
    let h = (b - a) / n as f64;
    (0..n).map(|k| special::gauss_legendre_64(a + k as f64 * h, a + (k + 1) as f64 * h, &mut f)).sum()
}

fn gauss(obs: usize, m: P, s: P) -> Pdf {
    Pdf::Gaussian(Gaussian { obs_idx: obs, mean: m, sigma: s })
}

fn main() {
    // ---------------- Step 1: ProdPdf with conditional factors ----------------
    let dom = [(100.0, 150.0), (0.5, 30.0)];
    let p = [125.0, 1.1, -0.12, -0.03, 0.7];
    let sig = P::MixedExpr(parse("@0*@1").unwrap(), vec![VarBinding::Param(1), VarBinding::Obs(1)]);
    let cond = gauss(0, P::Param(0), sig.clone());
    let q = Pdf::Exponential(Exponential { obs_idx: 1, lambda: P::Param(2) });
    let expm = Pdf::Exponential(Exponential { obs_idx: 0, lambda: P::Param(3) });
    let bern = Pdf::Bernstein(Bernstein { obs_idx: 0, x_min: 100.0, x_max: 150.0, coeffs: vec![P::Const(1.0), P::Const(0.4), P::Const(2.0)], squared_coeffs: false });
    let fac = |pdf: &Pdf, c: Option<Vec<usize>>| ProdFactor { pdf: pdf.clone(), conditional_obs: c };
    let add_cond = Pdf::Add(AddPdf { pdfs: vec![cond.clone(), expm.clone()], coeffs: vec![P::Param(4)], mode: AddMode::Fractions { recursive: false } });
    let variants: Vec<(&str, Pdf)> = vec![
        ("A_cond_x_q", Pdf::Prod(ProdPdf::new(vec![fac(&cond, Some(vec![0])), fac(&q, None)]))),
        ("B_uncond_marked_x_q", Pdf::Prod(ProdPdf::new(vec![fac(&cond, None), fac(&q, None)]))),
        ("C_addcond_x_q", Pdf::Prod(ProdPdf::new(vec![fac(&add_cond, Some(vec![0])), fac(&q, None)]))),
        ("D_cond_x_expm_x_q", Pdf::Prod(ProdPdf::new(vec![fac(&cond, Some(vec![0])), fac(&expm, None), fac(&q, None)]))),
        ("E_cond_x_expm_x_bern", Pdf::Prod(ProdPdf::new(vec![fac(&cond, Some(vec![0])), fac(&expm, None), fac(&bern, None)]))),
        ("F_cond_only", Pdf::Prod(ProdPdf::new(vec![fac(&cond, Some(vec![0]))]))),
        ("G_bare_leaf", cond.clone()),
    ];
    let events = [(125.0, 1.0), (126.3, 0.5), (101.0, 3.0), (149.9, 2.5), (110.0, 0.7), (140.0, 25.0), (100.5, 29.0), (131.0, 12.0)];
    for (name, pdf) in &variants {
        let mut cols = [vec![], vec![]];
        let mut sum_ll = 0.0;
        let mut sum_g = vec![0.0; p.len()];
        for &(m, sm) in &events {
            let x = [m, sm];
            let mut g = vec![0.0; p.len()];
            let r = pdf.eval_norm_and_grad(&x, &dom, &p, &mut g);
            let (ge, gi) = grad_check(pdf, &x, &dom, &p, &[0, 1, 2, 3, 4]);
            if let Ok(v) = r {
                sum_ll += v.ln();
                for i in 0..p.len() { sum_g[i] += g[i] / v; }
            }
            // normalisation over m at this sm: integral of density / marginal of sm
            let im = quad(100.0, 150.0, 400, |mm| pdf.eval_norm(&[mm, sm], &dom, &p).unwrap_or(f64::NAN));
            let qn = q.eval_norm(&[m, sm], &dom, &p).unwrap_or(f64::NAN);
            println!("P1\t{name}\t{m:e}\t{sm:e}\t{}\t{ge:e}\t{gi}\t{im:e}\t{qn:e}", fmt(&r));
            cols[0].push(m);
            cols[1].push(sm);
        }
        let c: Vec<&[f64]> = vec![&cols[0], &cols[1]];
        let mut bg = vec![0.0; p.len()];
        let b = pdf.eval_log_norm_batch(&c, &dom, &p, None, &mut bg);
        let gd = bg.iter().zip(&sum_g).map(|(a, b)| (a - b).abs() / b.abs().max(1e-12)).fold(0.0, f64::max);
        println!("P1B\t{name}\t{}\t{sum_ll:e}\t{gd:e}", fmt(&b));
    }
    // same-observable product (no conditional), compare with mpmath
    let pp = [125.0, 5.0, -0.05];
    let samep = Pdf::Prod(ProdPdf::factorized(vec![gauss(0, P::Param(0), P::Param(1)), Pdf::Exponential(Exponential { obs_idx: 0, lambda: P::Param(2) })]));
    for &m in &[100.0, 112.0, 125.0, 133.3, 150.0] {
        let r = samep.eval_norm(&[m], &[(100.0, 150.0)], &pp);
        let (ge, _) = grad_check(&samep, &[m], &[(100.0, 150.0)], &pp, &[0, 1, 2]);
        println!("P1S\t{m:e}\t{}\t{ge:e}", fmt(&r));
    }

    // ---------------- Step 2: DoubleCrystalBall ----------------
    let ns = [(1.0, 1.0), (1.0 + 1e-12, 1.0 + 1e-12), (1.0 + 1e-8, 1.0001), (3.0, 150.0), (150.0, 1.0), (0.5, 0.5)];
    let als = [(1e-6, 1e-6), (0.05, 3.0), (1.0, 1.0), (3.0, 0.05), (40.0, 40.0), (8.0, 1e-6)];
    let ranges = [(100.0, 180.0), (100.0, 110.0), (140.0, 180.0), (124.9, 125.1), (124.0, 180.0)];
    for &(nl, nr) in &ns {
        for &(al, ar) in &als {
            for &(lo, hi) in &ranges {
                let pdf = Pdf::DoubleCrystalBall(DoubleCrystalBall { obs_idx: 0, mean: P::Const(125.0), sigma: P::Const(1.5), alpha_l: P::Const(al), n_l: P::Const(nl), alpha_r: P::Const(ar), n_r: P::Const(nr) });
                let i = pdf.integral(&[(lo, hi)], &[]);
                let vals: Vec<String> = [0.001, 0.25, 0.5, 0.75, 0.999].iter().map(|&f| {
                    let xx: f64 = lo + f * (hi - lo);
                    format!("{xx:e}\t{:e}", pdf.eval_unnorm(&[xx], &[]))
                }).collect();
                println!("DCB\t{nl:e}\t{nr:e}\t{al:e}\t{ar:e}\t{lo:e}\t{hi:e}\t{}\t{}", fmt(&i), vals.join("\t"));
            }
        }
    }

    // ---------------- Step 3: numerical-normalisation paths ----------------
    // GK15 nodes on [0,1] are at 0.5 +- 0.5*x_i; 0.5519462 lies between centre and first node.
    let gen = Pdf::Generic(GenericPdf::from_str("@3*exp(-0.5*((@0-@1)/@2)^2)", vec![GenericArg::Obs(0), GenericArg::Param(P::Param(0)), GenericArg::Param(P::Param(1)), GenericArg::Param(P::Param(2))]).unwrap());
    for &s in &[1e-2, 3e-3, 1e-3, 1e-4, 1e-5] {
        for &mu in &[0.5, 0.3, 0.123456789, 0.5519462, 0.9995, 0.77] {
            let pv = [mu, s, 1.0];
            let i = gen.integral(&[(0.0, 1.0)], &pv);
            let d = gen.eval_norm(&[mu], &[(0.0, 1.0)], &pv);
            println!("GEN\t{s:e}\t{mu:e}\t1e0\t{}\t{}", fmt(&i), fmt(&d));
        }
    }
    for &sc in &[1.0, 1e-6, 1e-10, 1e-12, 1e-14, 1e-20] {
        let pv = [0.37, 0.05, sc];
        let i = gen.integral(&[(0.0, 1.0)], &pv);
        let d = gen.eval_norm(&[0.37], &[(0.0, 1.0)], &pv);
        println!("GEN\t5e-2\t3.7e-1\t{sc:e}\t{}\t{}", fmt(&i), fmt(&d));
    }
    // same-obs product with an un-hinted narrow Generic factor
    for &s in &[1e-2, 1e-3, 1e-4] {
        let pv = [0.5519462, s, 1.0, -2.0];
        let pr = Pdf::Prod(ProdPdf::factorized(vec![gen.clone(), Pdf::Exponential(Exponential { obs_idx: 0, lambda: P::Param(3) })]));
        let d = pr.eval_norm(&[0.5519462], &[(0.0, 1.0)], &pv);
        println!("PRODGEN\t{s:e}\t{}", fmt(&d));
        // same with Gaussian (hinted)
        let pr2 = Pdf::Prod(ProdPdf::factorized(vec![gauss(0, P::Param(0), P::Param(1)), Pdf::Exponential(Exponential { obs_idx: 0, lambda: P::Param(3) })]));
        let d2 = pr2.eval_norm(&[0.5519462], &[(0.0, 1.0)], &pv);
        println!("PRODGAU\t{s:e}\t{}", fmt(&d2));
    }
    // 2D Generic: GL32 outer x adaptive inner. Narrow in outer variable.
    let gen2 = Pdf::Generic(GenericPdf::from_str("exp(-0.5*((@0-@2)/@3)^2)*exp(-0.5*((@1-0.5)/0.2)^2)", vec![GenericArg::Obs(0), GenericArg::Obs(1), GenericArg::Param(P::Param(0)), GenericArg::Param(P::Param(1))]).unwrap());
    for &s in &[1e-1, 1e-2, 1e-3] {
        for &mu in &[0.5, 0.5519462] {
            let i = gen2.integral(&[(0.0, 1.0), (0.0, 1.0)], &[mu, s]);
            println!("GEN2\t{s:e}\t{mu:e}\t{}", fmt(&i));
        }
    }
    // Dijet: realistic and small-scale parameter sets; edge of domain
    for &(lo, hi, ref pv) in &[
        (1000.0, 8000.0, vec![10.0, -5.0]),
        (1000.0, 8000.0, vec![10.0, -5.0, -0.3, 0.02, 0.001]),
        (1000.0, 8000.0, vec![10.0, 5.0]),
        (1000.0, 8000.0, vec![30.0, 20.0]),
        (1e-3, 12999.99999, vec![0.5, -0.5]),
        (1e-3, 12999.99999, vec![-0.5, -0.5]),
        (1000.0, 12999.999999, vec![-0.9, -5.0]),
    ] {
        let pdf = Pdf::Dijet(Dijet { obs_idx: 0, sqrt_s: 13000.0, params: pv.iter().map(|&v| P::Const(v)).collect() });
        let i = pdf.integral(&[(lo, hi)], &[]);
        let xs = [lo * 1.001, (lo * hi).sqrt(), 0.5 * (lo + hi)];
        let vals: Vec<String> = xs.iter().map(|&xx| format!("{xx:e}\t{:e}", pdf.eval_unnorm(&[xx], &[]))).collect();
        let pvs: Vec<String> = pv.iter().map(|v| format!("{v:e}")).collect();
        println!("DIJ\t{lo:e}\t{hi:e}\t{}\t{}\t{}", pvs.join(","), fmt(&i), vals.join("\t"));
    }
    // Argus GL32 / adaptive paths
    for &(c, pp) in &[(-50.0, 0.5), (-49.99, 0.5), (49.0, 0.5), (-50.01, 0.5), (-5.0, -0.5), (-5.0, -0.9), (-5.0, -0.99), (-5.0, 0.25), (-5.0, 2.3)] {
        let pdf = Pdf::Argus(Argus { obs_idx: 0, m0: P::Const(5.29), c: P::Const(c), p: P::Const(pp) });
        for &(lo, hi) in &[(5.0, 5.29), (0.0, 5.29), (5.2, 5.3)] {
            let i = pdf.integral(&[(lo, hi)], &[]);
            let xs = [lo + 0.3 * (5.29 - lo), 5.28];
            let vals: Vec<String> = xs.iter().map(|&xx| format!("{xx:e}\t{:e}", pdf.eval_unnorm(&[xx], &[]))).collect();
            println!("ARG\t{c:e}\t{pp:e}\t{lo:e}\t{hi:e}\t{}\t{}", fmt(&i), vals.join("\t"));
        }
    }
    // Hist: exact integrals over partial domains
    let edges: Vec<f64> = (0..=50).map(|k| 100.0 + 1.6 * k as f64 + 0.3 * ((k as f64) * 0.7).sin()).collect();
    let conts: Vec<f64> = (0..50).map(|k| 1.0 + ((k as f64) * 1.3).sin().powi(2) * 40.0).collect();
    for interp in [HistInterpolation::PiecewiseConstant, HistInterpolation::Linear] {
        let h = Pdf::Hist(HistPdf { obs_idx: 0, bin_edges: edges.clone(), bin_contents: conts.clone(), interpolation: interp });
        for &(lo, hi) in &[(edges[0], edges[50]), (103.3, 171.1), (130.0, 130.5)] {
            let i = h.integral(&[(lo, hi)], &[]);
            let num = quad(lo, hi, 20000, |xx| h.eval_unnorm(&[xx], &[]));
            println!("HIST\t{:?}\t{lo:e}\t{hi:e}\t{}\t{num:e}", interp, fmt(&i));
        }
    }

    // ---------------- Step 4: AddPdf ----------------
    let gA = gauss(0, P::Const(125.0), P::Const(2.0));
    let eB = Pdf::Exponential(Exponential { obs_idx: 0, lambda: P::Const(-0.05) });
    let cC = Pdf::Chebychev(Chebychev { obs_idx: 0, x_min: 100.0, x_max: 180.0, coeffs: vec![P::Const(0.3)] });
    let dom1 = [(100.0, 180.0)];
    let cases: Vec<(&str, AddPdf)> = vec![
        ("nonrec_f0.3", AddPdf { pdfs: vec![gA.clone(), eB.clone()], coeffs: vec![P::Const(0.3)], mode: AddMode::Fractions { recursive: false } }),
        ("nonrec_f1.3", AddPdf { pdfs: vec![gA.clone(), eB.clone()], coeffs: vec![P::Const(1.3)], mode: AddMode::Fractions { recursive: false } }),
        ("nonrec_f-0.2", AddPdf { pdfs: vec![gA.clone(), eB.clone()], coeffs: vec![P::Const(-0.2)], mode: AddMode::Fractions { recursive: false } }),
        ("nonrec3_sum1.4", AddPdf { pdfs: vec![gA.clone(), eB.clone(), cC.clone()], coeffs: vec![P::Const(0.6), P::Const(0.8)], mode: AddMode::Fractions { recursive: false } }),
        ("rec3_0.5_0.4", AddPdf { pdfs: vec![gA.clone(), eB.clone(), cC.clone()], coeffs: vec![P::Const(0.5), P::Const(0.4)], mode: AddMode::Fractions { recursive: true } }),
        ("rec3_1.5_0.4", AddPdf { pdfs: vec![gA.clone(), eB.clone(), cC.clone()], coeffs: vec![P::Const(1.5), P::Const(0.4)], mode: AddMode::Fractions { recursive: true } }),
        ("rec3_-0.5_0.4", AddPdf { pdfs: vec![gA.clone(), eB.clone(), cC.clone()], coeffs: vec![P::Const(-0.5), P::Const(0.4)], mode: AddMode::Fractions { recursive: true } }),
        ("ext_10_30", AddPdf { pdfs: vec![gA.clone(), eB.clone()], coeffs: vec![P::Const(10.0), P::Const(30.0)], mode: AddMode::Extended }),
        ("ext_10_-3", AddPdf { pdfs: vec![gA.clone(), eB.clone()], coeffs: vec![P::Const(10.0), P::Const(-3.0)], mode: AddMode::Extended }),
        ("ext_-10_30", AddPdf { pdfs: vec![gA.clone(), eB.clone()], coeffs: vec![P::Const(-10.0), P::Const(30.0)], mode: AddMode::Extended }),
        ("ext_10_-20", AddPdf { pdfs: vec![gA.clone(), eB.clone()], coeffs: vec![P::Const(10.0), P::Const(-20.0)], mode: AddMode::Extended }),
        ("ext_0_0", AddPdf { pdfs: vec![gA.clone(), eB.clone()], coeffs: vec![P::Const(0.0), P::Const(0.0)], mode: AddMode::Extended }),
        ("nonrec_nan", AddPdf { pdfs: vec![gA.clone(), eB.clone()], coeffs: vec![P::Const(f64::NAN)], mode: AddMode::Fractions { recursive: false } }),
    ];
    for (name, a) in &cases {
        let pdf = Pdf::Add(a.clone());
        let xs = [100.0, 115.0, 125.0, 179.0];
        let vals: Vec<String> = xs.iter().map(|&xx| fmt(&pdf.eval_norm(&[xx], &dom1, &[]))).collect();
        let col: Vec<f64> = xs.to_vec();
        let b = pdf.eval_log_norm_batch(&[&col], &dom1, &[], None, &mut []);
        let ub: Vec<String> = xs.iter().map(|&xx| format!("{:e}", pdf.eval_unnorm(&[xx], &[]))).collect();
        let iz = pdf.integral(&dom1, &[]);
        let ev = pdf.expected_events_and_grad(&[], &mut []);
        let (bp, _) = match pdf.bin_integrals_and_grad(&[100.0, 120.0, 130.0, 180.0], &[]) { Ok(v) => v, Err(e) => (vec![f64::NAN], vec![vec![]]).tap(e) };
        println!("ADD\t{name}\t{}\t{}\t{}\t{}\t{:?}\t{:?}", vals.join("\t"), fmt(&b), ub.join(","), fmt(&iz), ev, bp);
    }

    // ---------------- Step 5: tails and limits ----------------
    for &(lo, hi) in &[(8.0, 9.0), (30.0, 31.0), (37.0, 38.0), (38.0, 39.0), (-31.0, -30.0), (8.0, 1000.0)] {
        let g = gauss(0, P::Const(0.0), P::Const(1.0));
        let d = [(lo, hi)];
        let xs = [lo, 0.5 * (lo + hi), hi];
        let vals: Vec<String> = xs.iter().map(|&xx| format!("{xx:e}\t{}", fmt(&g.eval_norm(&[xx], &d, &[])))).collect();
        println!("TG\t{lo:e}\t{hi:e}\t{}", vals.join("\t"));
        for &(a, n) in &[(2.0, 3.0), (-2.0, 3.0), (2.0, 1.0)] {
            let cb = Pdf::CrystalBall(CrystalBall { obs_idx: 0, mean: P::Const(0.0), sigma: P::Const(1.0), alpha: P::Const(a), n: P::Const(n) });
            let vals: Vec<String> = xs.iter().map(|&xx| format!("{xx:e}\t{}", fmt(&cb.eval_norm(&[xx], &d, &[])))).collect();
            println!("TCB\t{a:e}\t{n:e}\t{lo:e}\t{hi:e}\t{}", vals.join("\t"));
        }
    }
    for &(lam, lo, hi) in &[
        (0.0, 100.0, 180.0), (1e-300, 100.0, 180.0), (-1e-12, 100.0, 180.0), (1e-8, 100.0, 180.0), (-1e-3, 100.0, 180.0),
        (0.0125, 100.0, 180.0), (0.0125 * (1.0 + 1e-12), 100.0, 180.0), (-0.0125 * (1.0 - 1e-12), 100.0, 180.0), (-0.05, 100.0, 180.0),
        (-1.0, 700.0, 800.0), (-1.0, 750.0, 760.0), (1.0, 700.0, 800.0), (-0.05, 1e4, 1.1e4), (-30.0, 0.0, 30.0),
    ] {
        let e = Pdf::Exponential(Exponential { obs_idx: 0, lambda: P::Const(lam) });
        let d = [(lo, hi)];
        let xs = [lo, lo + 0.37 * (hi - lo), hi];
        let mut g = [0.0];
        let ep = Pdf::Exponential(Exponential { obs_idx: 0, lambda: P::Param(0) });
        let gi = ep.integral_and_grad(&d, &[lam], &mut g);
        let vals: Vec<String> = xs.iter().map(|&xx| format!("{xx:e}\t{}", fmt(&e.eval_norm(&[xx], &d, &[])))).collect();
        println!("TEXP\t{lam:e}\t{lo:e}\t{hi:e}\t{}\t{:e}\t{}", fmt(&gi), g[0], vals.join("\t"));
    }
    for &a in &[-1.0, -1.0 + 1e-12, -1.0 - 1e-9, -1.0 + 1e-6, -5.0, 3.0, -0.5] {
        for &(lo, hi) in &[(1.0, 1000.0), (100.0, 180.0)] {
            let pl = Pdf::PowerLaw(PowerLaw { obs_idx: 0, alpha: P::Param(0) });
            let d = [(lo, hi)];
            let mut g = [0.0];
            let i = pl.integral_and_grad(&d, &[a], &mut g);
            let xs = [lo, (lo * hi).sqrt(), hi];
            let vals: Vec<String> = xs.iter().map(|&xx| format!("{xx:e}\t{}", fmt(&pl.eval_norm(&[xx], &d, &[a])))).collect();
            println!("TPOW\t{a:e}\t{lo:e}\t{hi:e}\t{}\t{:e}\t{}", fmt(&i), g[0], vals.join("\t"));
        }
    }
    for &ord in &[3usize, 10, 15, 20] {
        let cs: Vec<f64> = (0..ord).map(|k| 0.4 * ((k as f64) * 1.3 + 0.2).sin() / (k as f64 + 1.0)).collect();
        let ch = Pdf::Chebychev(Chebychev { obs_idx: 0, x_min: 100.0, x_max: 180.0, coeffs: cs.iter().map(|&c| P::Const(c)).collect() });
        for &(lo, hi) in &[(100.0, 180.0), (110.0, 150.0), (100.0, 100.5)] {
            let d = [(lo, hi)];
            let i = ch.integral(&d, &[]);
            let xs = [lo, 0.5 * (lo + hi), hi];
            let vals: Vec<String> = xs.iter().map(|&xx| format!("{xx:e}\t{:e}", ch.eval_unnorm(&[xx], &[]))).collect();
            let csx: Vec<String> = cs.iter().map(|c| format!("{c:e}")).collect();
            println!("TCHEB\t{ord}\t{lo:e}\t{hi:e}\t{}\t{}\t{}", csx.join(","), fmt(&i), vals.join("\t"));
        }
    }
    for &(lo, hi) in &[(-3.0, -2.0), (-1.0, 10.0), (100.0, 101.0), (1e4, 1e4 + 1.0), (1e6, 1e6 + 1.0), (-1.0, 1e6)] {
        let l = Pdf::Landau(Landau { obs_idx: 0, mpv: P::Const(0.0), sigma: P::Const(1.0) });
        let d = [(lo, hi)];
        let i = l.integral(&d, &[]);
        let xs = [lo, 0.5 * (lo + hi)];
        let vals: Vec<String> = xs.iter().map(|&xx| format!("{xx:e}\t{:e}", l.eval_unnorm(&[xx], &[]))).collect();
        println!("TLAN\t{lo:e}\t{hi:e}\t{}\t{}", fmt(&i), vals.join("\t"));
    }
    for &(lo, hi) in &[(100.0, 180.0), (113.0, 157.0)] {
        let cs = [0.8, -0.5, 1.3, -0.01, 0.9, 1.1];
        let b = Pdf::Bernstein(Bernstein { obs_idx: 0, x_min: 100.0, x_max: 180.0, coeffs: cs.iter().map(|&c| P::Const(c)).collect(), squared_coeffs: true });
        let d = [(lo, hi)];
        let i = b.integral(&d, &[]);
        let xs = [lo, 131.0, hi];
        let vals: Vec<String> = xs.iter().map(|&xx| format!("{xx:e}\t{:e}", b.eval_unnorm(&[xx], &[]))).collect();
        println!("TBSQ\t{lo:e}\t{hi:e}\t{}\t{}", fmt(&i), vals.join("\t"));
    }
}

trait Tap<T> { fn tap(self, e: String) -> T; }
impl<T> Tap<T> for T { fn tap(self, e: String) -> T { eprintln!("bin_integrals err: {e}"); self } }
