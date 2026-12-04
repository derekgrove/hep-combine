//! T4 (pdf) Round 2: GenericPdf normalisation stress (EXT-14) against b58cd41 library calls.
//! Prints one line per case: `CASE <tag> <params...> Z=<integral or ERR>`; exact values are
//! computed independently in ext2_pdf_generic_ref.py (mpmath).
use combine_fit::pdfs::{GenericArg, GenericPdf, ParamRef, Pdf};
use std::time::Instant;

fn gen(formula: &str, nobs: usize) -> Pdf {
    let b: Vec<GenericArg> = (0..nobs).map(GenericArg::Obs).collect();
    Pdf::Generic(GenericPdf::from_str(formula, b).expect("parse"))
}

fn run(tag: &str, desc: &str, pdf: &Pdf, dom: &[(f64, f64)]) {
    let t = Instant::now();
    let z = pdf.integral(dom, &[]);
    let dt = t.elapsed().as_secs_f64();
    match z {
        Ok(v) => println!("CASE {tag} {desc} Z={v:.17e} t={dt:.3e}"),
        Err(e) => println!("CASE {tag} {desc} Z=ERR t={dt:.3e} msg={}", e.replace('\n', " ")),
    }
}

fn main() {
    let d1 = [(0.0, 1.0)];
    // A/B: Gaussian peak, AST-visible and expanded (AST-hidden) forms, sigma x position grid.
    let sigmas = [1e-2, 3e-3, 1e-3, 1e-4, 1e-5, 1e-6];
    let pos = [0.0005, 0.1234, 0.5, 0.5519462, 0.77, 0.9995, 0.0, 1.0];
    for &s in &sigmas {
        let mut ps: Vec<f64> = pos.to_vec();
        ps.push(1.0 + 5.0 * s); // just outside
        ps.push(-3.0 * s);
        ps.push(0.3 + 0.37 * s); // arbitrary offsets
        for &mu in &ps {
            let f = format!("exp(-0.5*((@0-({mu:.17e}))/{s:.17e})^2)");
            run("gaussA", &format!("mu={mu:.17e} s={s:.17e}"), &gen(&f, 1), &d1);
            let a = -0.5 / (s * s);
            let b = -2.0 * a * mu;
            let c = a * mu * mu;
            let fe = format!("exp(({a:.17e})*@0*@0 + ({b:.17e})*@0 + ({c:.17e}))");
            run("gaussB", &format!("mu={mu:.17e} s={s:.17e}"), &gen(&fe, 1), &d1);
        }
    }
    // C: overall scale
    for &k in &[1e-300, 1e-100, 1e-12, 1.0, 1e12, 1e100, 1e300] {
        let f = format!("{k:.17e}*exp(-0.5*((@0-0.5519462)/3e-3)^2)");
        run("scale", &format!("k={k:.3e} mu=0.5519462 s=3e-3"), &gen(&f, 1), &d1);
    }
    // D: two peaks of very different widths (both AST-visible); amplitude of narrow such that areas are equal
    for &(sw, sn) in &[(0.05, 1e-3), (0.05, 1e-4), (0.05, 1e-5), (0.2, 1e-5)] {
        let an = sw / sn;
        let f = format!("exp(-0.5*((@0-0.3)/{sw:.17e})^2) + {an:.17e}*exp(-0.5*((@0-0.7071)/{sn:.17e})^2)");
        run("twopeakAST", &format!("sw={sw:e} sn={sn:e} an={an:.17e}"), &gen(&f, 1), &d1);
        // narrow one hidden in expanded form
        let a = -0.5 / (sn * sn);
        let mu = 0.7071_f64;
        let b = -2.0 * a * mu;
        let c = a * mu * mu;
        let f2 = format!("exp(-0.5*((@0-0.3)/{sw:.17e})^2) + {an:.17e}*exp(({a:.17e})*@0*@0 + ({b:.17e})*@0 + ({c:.17e}))");
        run("twopeakHid", &format!("sw={sw:e} sn={sn:e} an={an:.17e}"), &gen(&f2, 1), &d1);
    }
    // E: falling exponential background + narrow hidden bump (area fraction 0.5)
    for &sn in &[1e-3, 1e-4, 1e-5] {
        // int_0^1 exp(-10x) = (1-e^-10)/10 = 0.0999955 ; bump area = an*sn*sqrt(2pi) = 0.0999955
        let an = 0.099_995_46 / (sn * (2.0 * std::f64::consts::PI).sqrt());
        let mu = 0.6180339887_f64;
        let a = -0.5 / (sn * sn);
        let b = -2.0 * a * mu;
        let c = a * mu * mu;
        let f = format!("exp(-10*@0) + {an:.17e}*exp(({a:.17e})*@0*@0 + ({b:.17e})*@0 + ({c:.17e}))");
        run("expoHid", &format!("sn={sn:e} an={an:.17e} mu={mu}"), &gen(&f, 1), &d1);
        let f2 = format!("exp(-10*@0) + {an:.17e}*exp(-0.5*((@0-{mu})/{sn:.17e})^2)");
        run("expoAST", &format!("sn={sn:e} an={an:.17e} mu={mu}"), &gen(&f2, 1), &d1);
    }
    // F: discontinuities
    run("step", "(x<0.37)*1+(x>=0.37)*3", &gen("(@0<0.37)*1 + (@0>=0.37)*3", 1), &d1);
    run("stepT", "x<0.37?1:3", &gen("(@0<0.37) ? 1 : 3", 1), &d1);
    run("stepHid", "(x*x<0.1369)*1+(x*x>=0.1369)*3", &gen("(@0*@0<0.1369)*1 + (@0*@0>=0.1369)*3", 1), &d1);
    run("box", "narrow box width 1e-4 at 0.61803 (h=1e4) + 1", &gen("1 + 1e4*(@0>0.61803)*(@0<0.61813)", 1), &d1);
    run("boxHid", "narrow box via x*x", &gen("1 + 1e4*(@0*@0>0.3819610809)*(@0*@0<0.3820846969)", 1), &d1);
    run("kink", "abs(x-0.4)", &gen("abs(@0-0.4)", 1), &d1);
    // G: 2D
    let d2 = [(0.0, 1.0), (0.0, 1.0)];
    for &s in &[1e-2, 3e-3, 1e-3, 1e-4] {
        for &(mx, my) in &[(0.5519, 0.3712), (0.123456, 0.987654), (0.5, 0.5)] {
            let f = format!("exp(-0.5*((@0-{mx})/{s:e})^2 - 0.5*((@1-{my})/{s:e})^2)");
            run("g2d", &format!("mx={mx} my={my} s={s:e}"), &gen(&f, 2), &d2);
        }
        // correlated 2D (x - y narrow ridge)
        let f = format!("exp(-0.5*((@0-@1-0.1)/{s:e})^2)");
        run("ridge2d", &format!("s={s:e}"), &gen(&f, 2), &d2);
    }
}
