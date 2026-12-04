//! T4 (pdf) Round 2: GenericPdf "realistic hidden-feature" formulas, eval_norm behaviour when the
//! normalisation collapses, and whether the Asimov closure check (b58cd41) notices a hidden peak.
use combine_fit::parametric::{
    asymptotic_limits_parametric, generate_asimov_parametric_at, ParamComponent, ParametricChannel,
    ParametricModel, UnbinnedDataset,
};
use combine_fit::pdfs::{Exponential, Gaussian, GenericArg, GenericPdf, ParamRef, Pdf};
use combine_fit::stats::LimitsOptions;

fn gen(formula: &str) -> Pdf {
    Pdf::Generic(GenericPdf::from_str(formula, vec![GenericArg::Obs(0)]).expect("parse"))
}

fn model(sig: Pdf, lo: f64, hi: f64, lam: f64, s: f64, nb: f64) -> ParametricModel {
    let mut m = ParametricModel::new();
    let r = m.add_poi("r", 1.0, (0.0, 1e9)).unwrap();
    let s1 = m.add_constant_param("S", s).unwrap();
    let b1 = m.add_constant_param("NB", nb).unwrap();
    m.add_channel(ParametricChannel::Unbinned {
        name: "ch".into(),
        observables: vec!["x".into()],
        domain: vec![(lo, hi)],
        components: vec![
            ParamComponent {
                name: "sig".into(),
                pdf: sig,
                yield_ref: ParamRef::from_expr_str("@0 * @1", vec![r, s1]).unwrap(),
                is_signal: true,
            },
            ParamComponent {
                name: "bkg".into(),
                pdf: Pdf::Exponential(Exponential { obs_idx: 0, lambda: ParamRef::Const(lam) }),
                yield_ref: ParamRef::Param(b1),
                is_signal: false,
            },
        ],
        data: UnbinnedDataset::from_1d("x", vec![0.5 * (lo + hi)]).unwrap(),
        masked: false,
        extended: true,
    })
    .unwrap();
    m
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let which = args.get(1).map(String::as_str).unwrap_or("all");
    if which == "all" || which == "real" {
        // Realistic formulas whose peak the AST walker cannot see.
        let cases: Vec<(&str, String, (f64, f64))> = vec![
            ("relBW_G1_M1000", "1/((@0*@0-1000*1000)^2 + 1000*1000*1*1)".into(), (200.0, 2000.0)),
            ("relBW_G0.1_M1000", "1/((@0*@0-1000*1000)^2 + 1000*1000*0.1*0.1)".into(), (200.0, 2000.0)),
            ("relBW_G0.01_M1000", "1/((@0*@0-1000*1000)^2 + 1000*1000*0.01*0.01)".into(), (200.0, 2000.0)),
            ("lognorm_s1e-3", "exp(-0.5*((log(@0)-log(0.618))/1e-3)^2)/@0".into(), (0.01, 1.0)),
            ("lognorm_s1e-4", "exp(-0.5*((log(@0)-log(0.618))/1e-4)^2)/@0".into(), (0.01, 1.0)),
            ("lognorm_s1e-5", "exp(-0.5*((log(@0)-log(0.618))/1e-5)^2)/@0".into(), (0.01, 1.0)),
            ("sqrtgauss_s1e-4", "exp(-0.5*((sqrt(@0)-0.7861)/1e-4)^2)".into(), (0.0, 1.0)),
            ("sqrtgauss_s1e-5", "exp(-0.5*((sqrt(@0)-0.7861)/1e-5)^2)".into(), (0.0, 1.0)),
            ("expo+relBW_G1", "exp(-0.004*@0) + 1e6/((@0*@0-1000*1000)^2 + 1000*1000*1*1)".into(), (200.0, 2000.0)),
            ("expo+relBW_G0.1", "exp(-0.004*@0) + 1e5/((@0*@0-1000*1000)^2 + 1000*1000*0.1*0.1)".into(), (200.0, 2000.0)),
            ("expo+relBW_G0.01", "exp(-0.004*@0) + 1e4/((@0*@0-1000*1000)^2 + 1000*1000*0.01*0.01)".into(), (200.0, 2000.0)),
            ("expo10+lognorm1e-4", "exp(-10*@0) + 0.1*exp(-0.5*((log(@0)-log(0.618))/1e-4)^2)/@0/(1e-4*2.5066282746310002)".into(), (0.01, 1.0)),
        ];
        for (tag, f, (lo, hi)) in &cases {
            let p = gen(f);
            let z = p.integral(&[(*lo, *hi)], &[]);
            match z {
                Ok(v) => println!("REAL {tag} lo={lo} hi={hi} Z={v:.17e}"),
                Err(e) => println!("REAL {tag} lo={lo} hi={hi} Z=ERR msg={e}"),
            }
        }
    }
    if which == "all" || which == "norm0" {
        // eval_norm when Z collapses to 0 (expanded sigma = 1e-6 at 0.5519462)
        let s = 1e-6_f64;
        let mu = 0.5519462_f64;
        let a = -0.5 / (s * s);
        let b = -2.0 * a * mu;
        let c = a * mu * mu;
        let p = gen(&format!("exp(({a:.17e})*@0*@0 + ({b:.17e})*@0 + ({c:.17e}))"));
        println!("NORM0 integral = {:?}", p.integral(&[(0.0, 1.0)], &[]));
        println!("NORM0 eval_norm(mu) = {:?}", p.eval_norm(&[mu], &[(0.0, 1.0)], &[]));
        println!("NORM0 eval_norm(0.3) = {:?}", p.eval_norm(&[0.3], &[(0.0, 1.0)], &[]));
    }
    if which == "all" || which == "asimov" {
        // Hidden narrow bump (half the signal area) + AST-visible wide Gaussian as the SIGNAL of an
        // unbinned channel on [100, 1000]; does the b58cd41 closure check notice?
        for &sn in &[1e-1, 1e-2, 5e-3] {
            let mu_n = 612.3456_f64;
            let sw = 20.0_f64;
            let an = sw / sn; // equal areas
            let a = -0.5 / (sn * sn);
            let b = -2.0 * a * mu_n;
            let c = a * mu_n * mu_n;
            let hid = format!(
                "exp(-0.5*((@0-480)/{sw:e})^2) + {an:.17e}*exp(({a:.17e})*@0*@0 + ({b:.17e})*@0 + ({c:.17e}))"
            );
            let vis = format!(
                "exp(-0.5*((@0-480)/{sw:e})^2) + {an:.17e}*exp(-0.5*((@0-{mu_n})/{sn:e})^2)"
            );
            for (tag, f) in [("hidden", hid), ("visible", vis)] {
                let p = gen(&f);
                let z = p.integral(&[(100.0, 1000.0)], &[]);
                let m = model(p, 100.0, 1000.0, -0.004, 100.0, 1e6);
                let a0 = generate_asimov_parametric_at(&m, &m.nominal(0.0));
                let closure = a0.as_ref().map(|am| {
                    let p0 = am.nominal(0.0);
                    let (_, g) = am.nll_and_grad(&p0);
                    g[0] / 100.0
                });
                let lim = asymptotic_limits_parametric(
                    &m,
                    &LimitsOptions { blind: true, ..LimitsOptions::default() },
                    &combine_fit::quiet,
                )
                .map(|l| l.expected[2]);
                println!(
                    "ASIMOV {tag} sn={sn:e} Z={z:?} asimov_ok={} eps_closure={closure:?} median={lim:?}",
                    a0.is_ok()
                );
            }
            // Reference: the same signal built from library Gaussians (exact analytic pieces)
            let exact = Pdf::Add(combine_fit::pdfs::AddPdf {
                pdfs: vec![
                    Pdf::Gaussian(Gaussian { obs_idx: 0, mean: ParamRef::Const(480.0), sigma: ParamRef::Const(sw) }),
                    Pdf::Gaussian(Gaussian { obs_idx: 0, mean: ParamRef::Const(mu_n), sigma: ParamRef::Const(sn) }),
                ],
                coeffs: vec![ParamRef::Const(0.5)],
                mode: combine_fit::pdfs::AddMode::Fractions { recursive: false },
            });
            let m = model(exact, 100.0, 1000.0, -0.004, 100.0, 1e6);
            let lim = asymptotic_limits_parametric(
                &m,
                &LimitsOptions { blind: true, ..LimitsOptions::default() },
                &combine_fit::quiet,
            )
            .map(|l| l.expected[2]);
            println!("ASIMOV analyticAdd sn={sn:e} median={lim:?}");
        }
    }
}
