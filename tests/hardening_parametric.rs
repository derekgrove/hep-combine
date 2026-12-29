//! `v1.0.1` Zero-Feature Hardening Sprint — Parametric Continuous/Conditional Asimov,
//! Closure Checks, Analytic/Generic PDF Numerical Edges, and `REV-STAT-03` Property Suite.
//!
//! Covers:
//! - `EXT-03` & `EXT-04` & `EXT-09`: recursive PDF peak features, graded continuous Asimov mesh,
//!   adaptive panel bisection, mandatory `1e-9` per-component closure check, exact median limits
//!   on narrow peaks (`σ = 0.5 GeV` Gaussian, 2-Gaussian `AddPdf`, 2D `ProdPdf`, 3D budget fail-loud),
//!   and coarse observable binning warnings.
//! - `EXT-05`: permutation-invariant conditional Asimov generation (`n <= 256` exact, `n > 256`
//!   sorted quantile-spaced).
//! - `EXT-14`: `GenericPdf` 1D narrow-peak normalization (`σ/range = 3e-3, 1e-4, 1e-5`), strict
//!   scale invariance (`×1e-12`, `×1e+12`), and 2D adaptive outer+inner normalization.
//! - `EXT-17`: `ProdPdf` overlapping conditional + unconditional factor exact normalization &
//!   gradient audit + same-observable `ProdPdf` tail closure (`σ/range = 1e-4`).
//! - `EXT-12`: ARGUS cancellation-free endpoint accuracy at `1 - 1e-12`, DCB `ln_1p` accuracy at
//!   tiny `α`, and Voigtian analytic gradient across `σ/Γ ∈ [1e-8, 3e-3]`.
//! - `REV-STAT-03`: parametric `asymptotic_limits_parametric` `--rule Pmu` non-positive `s_q`
//!   branch (`legacy_pmu_compat = false` vs `true`).

use hep_combine::fit::Rng;
use hep_combine::parametric::{
    asymptotic_limits_parametric, fit_parametric, generate_asimov_parametric_at, ParamComponent,
    ParametricChannel, ParametricModel, UnbinnedDataset,
};
use hep_combine::pdfs::{
    AddMode, AddPdf, Argus, Bernstein, BreitWigner, CrystalBall, DoubleCrystalBall, Exponential,
    Gaussian, GenericArg, GenericPdf, HistInterpolation, HistPdf, Landau, ParamRef, Pdf,
    ProdFactor, ProdPdf, VarBinding, Voigtian,
};
use hep_combine::stats::{LimitRule, LimitsOptions};

const LO: f64 = 100.0;
const HI: f64 = 1000.0;
const LAM: f64 = -0.004;

fn make_signal_pdf(kind: &str, mean: f64, sigma: f64) -> Pdf {
    let g = |m: f64, s: f64| {
        Pdf::Gaussian(Gaussian {
            obs_idx: 0,
            mean: ParamRef::Const(m),
            sigma: ParamRef::Const(s),
        })
    };
    match kind {
        "gauss" => g(mean, sigma),
        "cb" => Pdf::CrystalBall(CrystalBall {
            obs_idx: 0,
            mean: ParamRef::Const(mean),
            sigma: ParamRef::Const(sigma),
            alpha: ParamRef::Const(1.2),
            n: ParamRef::Const(3.0),
        }),
        "dcb" => Pdf::DoubleCrystalBall(DoubleCrystalBall {
            obs_idx: 0,
            mean: ParamRef::Const(mean),
            sigma: ParamRef::Const(sigma),
            alpha_l: ParamRef::Const(1.5),
            n_l: ParamRef::Const(4.0),
            alpha_r: ParamRef::Const(2.0),
            n_r: ParamRef::Const(6.0),
        }),
        "voigt" => Pdf::Voigtian(Voigtian {
            obs_idx: 0,
            mean: ParamRef::Const(mean),
            width: ParamRef::Const(sigma),
            sigma: ParamRef::Const(sigma),
        }),
        "bw" => Pdf::BreitWigner(BreitWigner {
            obs_idx: 0,
            mean: ParamRef::Const(mean),
            width: ParamRef::Const(sigma),
        }),
        "add2g" => Pdf::Add(AddPdf {
            pdfs: vec![g(mean, sigma), g(mean, 3.0 * sigma)],
            coeffs: vec![ParamRef::Const(0.7)],
            mode: AddMode::Fractions { recursive: false },
        }),
        "prod1d" => Pdf::Prod(ProdPdf::factorized(vec![
            g(mean, sigma),
            Pdf::Exponential(Exponential {
                obs_idx: 0,
                lambda: ParamRef::Const(-0.001),
            }),
        ])),
        "generic" => Pdf::Generic(
            GenericPdf::from_str(
                "exp(-0.5*((@0-@1)/@2)*((@0-@1)/@2))",
                vec![
                    GenericArg::Obs(0),
                    GenericArg::Param(ParamRef::Const(mean)),
                    GenericArg::Param(ParamRef::Const(sigma)),
                ],
            )
            .unwrap(),
        ),
        other => panic!("unknown signal kind: {other}"),
    }
}

fn build_1d_model(sig_pdf: Pdf, s_yield: f64, nb_yield: f64) -> ParametricModel {
    let mut m = ParametricModel::new();
    let r = m.add_poi("r", 1.0, (0.0, 1e9)).unwrap();
    let s1 = m.add_constant_param("S", s_yield).unwrap();
    let b1 = m.add_constant_param("NB", nb_yield).unwrap();
    m.add_channel(ParametricChannel::Unbinned {
        name: "ch".into(),
        observables: vec!["m".into()],
        domain: vec![(LO, HI)],
        components: vec![
            ParamComponent {
                name: "sig".into(),
                pdf: sig_pdf,
                yield_ref: ParamRef::from_expr_str("@0 * @1", vec![r, s1]).unwrap(),
                is_signal: true,
            },
            ParamComponent {
                name: "bkg".into(),
                pdf: Pdf::Exponential(Exponential {
                    obs_idx: 0,
                    lambda: ParamRef::Const(LAM),
                }),
                yield_ref: ParamRef::Param(b1),
                is_signal: false,
            },
        ],
        data: UnbinnedDataset::from_1d("m", vec![500.0]).unwrap(),
        masked: false,
        extended: true,
    })
    .unwrap();
    m
}

/// Exact quadrature closure residual `1 - sum_i w_i * p_sig(x_i)` computed directly from the
/// r = 0 Asimov dataset gradient `dNLL/dr(r = 0) / S`.
fn asimov_signal_closure_err(asimov_r0: &ParametricModel, s_yield: f64) -> f64 {
    let p0 = asimov_r0.nominal(0.0);
    let (_, grad) = asimov_r0.nll_and_grad(&p0);
    grad[0] / s_yield
}

/// Compute `I2 = int s(x)^2 / b(x) dx` for unit yields `(S=1, NB=1)` using the exact Asimov mesh
/// at `r = 0`, where weights are `w_i = quad_w_i * p_bkg(x_i)`.
fn compute_i2_unit(sig_pdf: &Pdf, bkg_pdf: &Pdf) -> f64 {
    let m = build_1d_model(sig_pdf.clone(), 1.0, 1.0);
    let p0 = m.nominal(0.0);
    let am = generate_asimov_parametric_at(&m, &p0).unwrap();
    let ParametricChannel::Unbinned { data, domain, .. } = &am.channels[0] else {
        unreachable!()
    };
    let xs = &data.columns[0];
    let ws = data.weights.as_ref().unwrap();
    let mut i2 = 0.0_f64;
    for (&x, &w) in xs.iter().zip(ws.iter()) {
        // w = quad_w * p_bkg(x), so w * (p_sig / p_bkg)^2 = quad_w * p_sig^2 / p_bkg.
        let ps = sig_pdf.eval_norm(&[x], domain, &p0).unwrap();
        let pb = bkg_pdf.eval_norm(&[x], domain, &p0).unwrap();
        if pb > 0.0 {
            let ratio = ps / pb;
            i2 += w * ratio * ratio;
        }
    }
    i2
}

// ============================================================================
// 1. Recursive PDF peak-feature extraction across all PDF families
// ============================================================================

#[test]
fn recursive_pdf_features_across_all_types() {
    let obs = vec!["m".to_string(), "y".to_string()];

    let g = Pdf::Gaussian(Gaussian {
        obs_idx: 0,
        mean: ParamRef::Const(500.0),
        sigma: ParamRef::Const(0.5),
    });
    assert_eq!(g.features_by_name("m", &obs, &[]), vec![(500.0, 0.5)]);
    assert!(g.features_by_name("y", &obs, &[]).is_empty());

    let cb = make_signal_pdf("cb", 493.89, 0.2);
    assert_eq!(cb.features(0, &[]), vec![(493.89, 0.2)]);

    let dcb = make_signal_pdf("dcb", 505.35, 0.1);
    assert_eq!(dcb.features(0, &[]), vec![(505.35, 0.1)]);

    let bw = make_signal_pdf("bw", 508.16, 0.5);
    assert_eq!(bw.features(0, &[]), vec![(508.16, 0.25)]);

    let voigt = make_signal_pdf("voigt", 500.0, 1.0);
    let vf = voigt.features(0, &[]);
    assert_eq!(vf.len(), 1);
    assert!((vf[0].0 - 500.0).abs() < 1e-12);
    assert!((vf[0].1 - 1.25_f64.sqrt()).abs() < 1e-12);

    let landau = Pdf::Landau(Landau {
        obs_idx: 0,
        mpv: ParamRef::Const(200.0),
        sigma: ParamRef::Const(2.0),
    });
    assert_eq!(landau.features(0, &[]), vec![(200.0, 2.0)]);

    let argus = Pdf::Argus(Argus::standard(
        0,
        ParamRef::Const(5.289),
        ParamRef::Const(-20.0),
    ));
    let af = argus.features(0, &[]);
    assert_eq!(af.len(), 1);
    assert!((af[0].0 - 5.289).abs() < 1e-12);
    assert!(af[0].1 > 0.0 && af[0].1 <= 0.05 * 5.289);

    // AddPdf recurses into ALL children!
    let add2 = Pdf::Add(AddPdf {
        pdfs: vec![
            Pdf::Gaussian(Gaussian {
                obs_idx: 0,
                mean: ParamRef::Const(493.89),
                sigma: ParamRef::Const(0.5),
            }),
            Pdf::Gaussian(Gaussian {
                obs_idx: 0,
                mean: ParamRef::Const(520.0),
                sigma: ParamRef::Const(2.0),
            }),
        ],
        coeffs: vec![ParamRef::Const(0.7)],
        mode: AddMode::Fractions { recursive: false },
    });
    let add_feats = add2.features(0, &[]);
    assert_eq!(add_feats.len(), 2);
    assert!((add_feats[0].0 - 493.89).abs() < 1e-12);
    assert!((add_feats[1].0 - 520.0).abs() < 1e-12);

    // ProdPdf recurses per axis into factors depending on that axis!
    let prod2d = Pdf::Prod(ProdPdf::factorized(vec![
        Pdf::Gaussian(Gaussian {
            obs_idx: 0,
            mean: ParamRef::Const(150.0),
            sigma: ParamRef::Const(1.5),
        }),
        Pdf::Gaussian(Gaussian {
            obs_idx: 1,
            mean: ParamRef::Const(80.0),
            sigma: ParamRef::Const(0.8),
        }),
    ]));
    assert_eq!(prod2d.features_by_name("m", &obs, &[]), vec![(150.0, 1.5)]);
    assert_eq!(prod2d.features_by_name("y", &obs, &[]), vec![(80.0, 0.8)]);

    // HistPdf emits peak features.
    let hist = Pdf::Hist(HistPdf {
        obs_idx: 0,
        bin_edges: vec![0.0, 4.0, 4.5, 5.0, 10.0],
        bin_contents: vec![1.0, 50.0, 1.0, 1.0],
        interpolation: HistInterpolation::PiecewiseConstant,
    });
    let hf = hist.features(0, &[]);
    assert!(!hf.is_empty());
    assert!((hf[0].0 - 4.25).abs() < 1e-12);
    assert!((hf[0].1 - 0.5).abs() < 1e-12);

    // GenericPdf extracts peak features from formula AST (centre exact, scale ~ sigma or sqrt(2)*sigma).
    let gen = make_signal_pdf("generic", 0.5519462, 1e-4);
    let gf = gen.features_at(0, &[], &[(0.0, 1.0)], &[]);
    assert_eq!(gf.len(), 1);
    assert!((gf[0].0 - 0.5519462).abs() < 1e-12);
    assert!(
        gf[0].1 >= 0.5e-4 && gf[0].1 <= 2.0e-4,
        "unexpected GenericPdf scale: {}",
        gf[0].1
    );
}

// ============================================================================
// 2. EXT-03, EXT-04, EXT-09: Asimov closure property test across shapes/widths/positions
// ============================================================================

#[test]
fn ext03_ext04_ext09_asimov_closure_property_all_shapes_and_widths() {
    let shapes = ["gauss", "cb", "dcb", "voigt", "bw", "add2g", "prod1d"];
    let sigmas = [0.1, 0.2, 0.5, 1.0, 2.0, 3.0];
    // Include the exact failing positions from 06_EXTERNAL_META_REVIEW.md §7.2!
    let positions = [493.89, 508.16, 505.35, 504.65];

    let mut worst_err = 0.0_f64;
    for &shape in &shapes {
        for &sigma in &sigmas {
            for &pos in &positions {
                // Keep Voigtian fast across full sweep while testing key narrow widths thoroughly.
                if shape == "voigt" && pos != 493.89 && pos != 505.35 {
                    continue;
                }
                let sig_pdf = make_signal_pdf(shape, pos, sigma);
                let model = build_1d_model(sig_pdf, 10.0, 1e4);
                let p0 = model.nominal(0.0);
                let asimov = generate_asimov_parametric_at(&model, &p0).unwrap_or_else(|e| {
                    panic!("Asimov failed for shape={shape}, sigma={sigma}, pos={pos}: {e}")
                });
                let eps = asimov_signal_closure_err(&asimov, 10.0).abs();
                worst_err = worst_err.max(eps);
                assert!(
                    eps <= 1e-9,
                    "Asimov closure exceeded 1e-9 for shape={shape}, sigma={sigma}, pos={pos}: |eps|={eps:.3e}"
                );
            }
        }
    }
    assert!(
        worst_err <= 1e-9,
        "worst closure across sweep was {worst_err:.3e}"
    );

    // Also verify HistPdf and narrow GenericPdf achieve <= 1e-9 Asimov closure!
    let gen_model = build_1d_model(make_signal_pdf("generic", 493.89, 0.5), 10.0, 1e4);
    let gen_asi = generate_asimov_parametric_at(&gen_model, &gen_model.nominal(0.0)).unwrap();
    let gen_eps = asimov_signal_closure_err(&gen_asi, 10.0).abs();
    assert!(
        gen_eps <= 1e-9,
        "GenericPdf Asimov closure {gen_eps:.3e} > 1e-9"
    );

    let hist_pdf = Pdf::Hist(HistPdf {
        obs_idx: 0,
        bin_edges: vec![100.0, 490.0, 493.5, 494.5, 500.0, 1000.0],
        bin_contents: vec![0.1, 2.0, 100.0, 2.0, 0.1],
        interpolation: HistInterpolation::Linear,
    });
    let hist_model = build_1d_model(hist_pdf, 10.0, 1e4);
    let hist_asi = generate_asimov_parametric_at(&hist_model, &hist_model.nominal(0.0)).unwrap();
    let hist_eps = asimov_signal_closure_err(&hist_asi, 10.0).abs();
    assert!(
        hist_eps <= 1e-9,
        "HistPdf Asimov closure {hist_eps:.3e} > 1e-9"
    );
}

// ============================================================================
// 3. EXT-03 & EXT-04: Exact median expected limits on §7.2 failing benchmark cards
// ============================================================================

#[test]
fn ext03_ext04_median_limits_match_exact_and_combine() {
    let bkg_pdf = Pdf::Exponential(Exponential {
        obs_idx: 0,
        lambda: ParamRef::Const(LAM),
    });

    // Exact analytic targets from 06_EXTERNAL_META_REVIEW.md §7.2:
    // Z = 1 (S = sqrt(B_eff), NB = B_eff * I2_unit):
    //   B_eff = 10^4 -> median = 1.9748 (Combine 1.9766)
    //   B_eff = 10^6 -> median = 1.9614 (Combine 1.9609)
    let cases = [
        ("gauss", 493.89, 0.5, 1e4, 1.9748),
        ("gauss", 493.89, 0.5, 1e6, 1.9614),
        ("add2g", 508.16, 3.0, 1e4, 1.9748),
        ("add2g", 504.65, 3.0, 1e4, 1.9748),
        ("add2g", 505.35, 2.0, 1e4, 1.9748),
    ];

    for (kind, pos, sigma, beff, expected_med) in cases {
        let sig_pdf = make_signal_pdf(kind, pos, sigma);
        let i2_unit = compute_i2_unit(&sig_pdf, &bkg_pdf);
        let nb = beff * i2_unit;
        let s = beff.sqrt();
        let model = build_1d_model(sig_pdf, s, nb);
        let opts = LimitsOptions::default().with_blind(true);
        let lim = asymptotic_limits_parametric(&model, &opts, &hep_combine::quiet).unwrap();
        let med = lim.expected[2];
        let rel_err = (med - expected_med).abs() / expected_med;
        assert!(
            rel_err < 1e-3,
            "{kind} (pos={pos}, sigma={sigma}, Beff={beff:.0e}): median={med:.6}, expected={expected_med:.6}, rel_err={rel_err:.4e}"
        );
    }

    // Verify observable binning warning fires when declared binning is coarser than signal sigma
    // and stays silent when declared binning resolves sigma.
    let mut warn_model = build_1d_model(make_signal_pdf("gauss", 493.89, 0.5), 100.0, 1e6);
    let p0 = warn_model.nominal(0.0);
    warn_model.set_observable_nbins("ch", "m", 100); // width 9 GeV > 0.5 GeV
    let coarse_warns = warn_model.asimov_binning_warnings(&p0);
    assert!(
        !coarse_warns.is_empty() && coarse_warns[0].contains("coarser than narrowest signal"),
        "expected coarse binning warning, got {coarse_warns:?}"
    );
    warn_model.set_observable_nbins("ch", "m", 3600); // width 0.25 GeV < 0.5 GeV
    let fine_warns = warn_model.asimov_binning_warnings(&p0);
    assert!(
        fine_warns.is_empty(),
        "expected no warning with fine 3600-bin declaration, got {fine_warns:?}"
    );
}

// ============================================================================
// 4. EXT-03: 2D factorized ProdPdf exact closure + 3D narrow peak fails loudly
// ============================================================================

#[test]
fn ext03_2d_exact_closure_and_3d_narrow_fails_loudly() {
    // 2D factorized ProdPdf at 5% x 2% resolution: exact closure <= 1e-9!
    let mut m2 = ParametricModel::new();
    let r2 = m2.add_poi("r", 1.0, (0.0, 1e6)).unwrap();
    let s2 = m2.add_constant_param("S", 10.0).unwrap();
    let b2 = m2.add_constant_param("NB", 1e4).unwrap();
    let sig2 = Pdf::Prod(ProdPdf::factorized(vec![
        Pdf::Gaussian(Gaussian {
            obs_idx: 0,
            mean: ParamRef::Const(153.2),
            sigma: ParamRef::Const(5.0),
        }),
        Pdf::Gaussian(Gaussian {
            obs_idx: 1,
            mean: ParamRef::Const(104.7),
            sigma: ParamRef::Const(4.0),
        }),
    ]));
    let bkg2 = Pdf::Prod(ProdPdf::factorized(vec![
        Pdf::Exponential(Exponential {
            obs_idx: 0,
            lambda: ParamRef::Const(-0.02),
        }),
        Pdf::Exponential(Exponential {
            obs_idx: 1,
            lambda: ParamRef::Const(-0.01),
        }),
    ]));
    m2.add_channel(ParametricChannel::Unbinned {
        name: "ch2d".into(),
        observables: vec!["x".into(), "y".into()],
        domain: vec![(100.0, 200.0), (0.0, 200.0)],
        components: vec![
            ParamComponent {
                name: "sig2".into(),
                pdf: sig2,
                yield_ref: ParamRef::from_expr_str("@0 * @1", vec![r2, s2]).unwrap(),
                is_signal: true,
            },
            ParamComponent {
                name: "bkg2".into(),
                pdf: bkg2,
                yield_ref: ParamRef::Param(b2),
                is_signal: false,
            },
        ],
        data: UnbinnedDataset::from_columns(
            vec!["x".into(), "y".into()],
            vec![vec![150.0], vec![100.0]],
        )
        .unwrap(),
        masked: false,
        extended: true,
    })
    .unwrap();
    let a2 = generate_asimov_parametric_at(&m2, &m2.nominal(0.0)).unwrap();
    let eps2 = asimov_signal_closure_err(&a2, 10.0).abs();
    assert!(
        eps2 <= 1e-9,
        "2D factorized ProdPdf Asimov closure {eps2:.3e} > 1e-9"
    );

    // 3D narrow peak (0.5% x 0.5% x 0.5%): tensor product would explode -> MUST fail loudly!
    let mut m3 = ParametricModel::new();
    let r3 = m3.add_poi("r", 1.0, (0.0, 1e6)).unwrap();
    let s3 = m3.add_constant_param("S", 10.0).unwrap();
    let b3 = m3.add_constant_param("NB", 1e4).unwrap();
    let sig3 = Pdf::Prod(ProdPdf::factorized(vec![
        Pdf::Gaussian(Gaussian {
            obs_idx: 0,
            mean: ParamRef::Const(153.2),
            sigma: ParamRef::Const(0.5),
        }),
        Pdf::Gaussian(Gaussian {
            obs_idx: 1,
            mean: ParamRef::Const(104.7),
            sigma: ParamRef::Const(0.5),
        }),
        Pdf::Gaussian(Gaussian {
            obs_idx: 2,
            mean: ParamRef::Const(51.3),
            sigma: ParamRef::Const(0.5),
        }),
    ]));
    let bkg3 = Pdf::Prod(ProdPdf::factorized(vec![
        Pdf::Exponential(Exponential {
            obs_idx: 0,
            lambda: ParamRef::Const(-0.02),
        }),
        Pdf::Exponential(Exponential {
            obs_idx: 1,
            lambda: ParamRef::Const(-0.01),
        }),
        Pdf::Exponential(Exponential {
            obs_idx: 2,
            lambda: ParamRef::Const(-0.015),
        }),
    ]));
    m3.add_channel(ParametricChannel::Unbinned {
        name: "ch3d_narrow".into(),
        observables: vec!["x".into(), "y".into(), "z".into()],
        domain: vec![(100.0, 200.0), (0.0, 200.0), (0.0, 100.0)],
        components: vec![
            ParamComponent {
                name: "sig3".into(),
                pdf: sig3,
                yield_ref: ParamRef::from_expr_str("@0 * @1", vec![r3, s3]).unwrap(),
                is_signal: true,
            },
            ParamComponent {
                name: "bkg3".into(),
                pdf: bkg3,
                yield_ref: ParamRef::Param(b3),
                is_signal: false,
            },
        ],
        data: UnbinnedDataset::from_columns(
            vec!["x".into(), "y".into(), "z".into()],
            vec![vec![150.0], vec![100.0], vec![50.0]],
        )
        .unwrap(),
        masked: false,
        extended: true,
    })
    .unwrap();
    let err3 = generate_asimov_parametric_at(&m3, &m3.nominal(0.0))
        .expect_err("narrow 3D peak exceeding tensor node budget must return Err, not garbage");
    assert!(
        err3.contains("ch3d_narrow"),
        "error message should name the channel, got: {err3}"
    );
}

// ============================================================================
// 5. EXT-05: Conditional Asimov permutation invariance (2,000 events, 5 permutations)
// ============================================================================

#[test]
fn ext05_conditional_asimov_permutation_invariance() {
    let mut rng = Rng::new(20261203);
    let n_ev = 2000usize;
    let mut base_sigma_m = Vec::with_capacity(n_ev);
    let mut base_m = Vec::with_capacity(n_ev);
    for _ in 0..n_ev {
        let sm = (1.5_f64.ln() + 0.35 * rng.normal(0.0, 1.0))
            .exp()
            .clamp(0.4, 6.0);
        let mv = 100.0 + 80.0 * rng.uniform();
        base_m.push(mv);
        base_sigma_m.push(sm);
    }

    let build_cond_model = |m_col: Vec<f64>, sm_col: Vec<f64>| -> ParametricModel {
        let mut model = ParametricModel::new();
        let r = model.add_poi("r", 1.0, (0.0, 1e6)).unwrap();
        let s = model.add_constant_param("S", 30.0).unwrap();
        let nb = model.add_constant_param("NB", 1e4).unwrap();
        model
            .add_channel(ParametricChannel::Unbinned {
                name: "cond_ch".into(),
                observables: vec!["m".into(), "sigma_m".into()],
                domain: vec![(100.0, 180.0)],
                components: vec![
                    ParamComponent {
                        name: "sig".into(),
                        pdf: Pdf::Gaussian(Gaussian {
                            obs_idx: 0,
                            mean: ParamRef::Const(125.0),
                            sigma: ParamRef::Obs(1),
                        }),
                        yield_ref: ParamRef::from_expr_str("@0 * @1", vec![r, s]).unwrap(),
                        is_signal: true,
                    },
                    ParamComponent {
                        name: "bkg".into(),
                        pdf: Pdf::Exponential(Exponential {
                            obs_idx: 0,
                            lambda: ParamRef::Const(-0.02),
                        }),
                        yield_ref: ParamRef::Param(nb),
                        is_signal: false,
                    },
                ],
                data: UnbinnedDataset::from_columns(
                    vec!["m".into(), "sigma_m".into()],
                    vec![m_col, sm_col],
                )
                .unwrap(),
                masked: false,
                extended: true,
            })
            .unwrap();
        model
    };

    let opts = LimitsOptions::default().with_blind(true);
    let ref_model = build_cond_model(base_m.clone(), base_sigma_m.clone());
    let ref_lim = asymptotic_limits_parametric(&ref_model, &opts, &hep_combine::quiet)
        .unwrap()
        .expected;

    // 5 random permutations + ascending + descending orderings.
    let mut orderings: Vec<Vec<usize>> = Vec::new();
    for seed in [11u64, 22, 33, 44, 55] {
        let mut idx: Vec<usize> = (0..n_ev).collect();
        let mut prng = Rng::new(seed * 99991 + 7);
        for i in (1..n_ev).rev() {
            let j = (prng.uniform() * (i + 1) as f64) as usize;
            idx.swap(i, j.min(i));
        }
        orderings.push(idx);
    }
    let mut asc: Vec<usize> = (0..n_ev).collect();
    asc.sort_by(|&a, &b| base_sigma_m[a].total_cmp(&base_sigma_m[b]));
    let mut desc = asc.clone();
    desc.reverse();
    orderings.push(asc);
    orderings.push(desc);

    for (k, ord) in orderings.iter().enumerate() {
        let m_perm: Vec<f64> = ord.iter().map(|&i| base_m[i]).collect();
        let sm_perm: Vec<f64> = ord.iter().map(|&i| base_sigma_m[i]).collect();
        let model = build_cond_model(m_perm, sm_perm);
        let lim = asymptotic_limits_parametric(&model, &opts, &hep_combine::quiet)
            .unwrap()
            .expected;
        for q in 0..5 {
            let diff = (lim[q] - ref_lim[q]).abs();
            assert!(
                diff < 1e-12,
                "EXT-05 permutation {k} quantile {q} differed by {diff:.3e} ({} vs {})",
                lim[q],
                ref_lim[q]
            );
        }
    }

    // Small dataset (n = 80 <= 256): uses all 80 events and is also strictly permutation-invariant.
    let small_m = base_m[..80].to_vec();
    let small_sm = base_sigma_m[..80].to_vec();
    let mut rev_m = small_m.clone();
    let mut rev_sm = small_sm.clone();
    rev_m.reverse();
    rev_sm.reverse();
    let lim_a = asymptotic_limits_parametric(
        &build_cond_model(small_m, small_sm),
        &opts,
        &hep_combine::quiet,
    )
    .unwrap()
    .expected;
    let lim_b =
        asymptotic_limits_parametric(&build_cond_model(rev_m, rev_sm), &opts, &hep_combine::quiet)
            .unwrap()
            .expected;
    for q in 0..5 {
        assert!((lim_a[q] - lim_b[q]).abs() < 1e-12);
    }
}

// ============================================================================
// 6. EXT-14: GenericPdf narrow peaks, scale invariance, and adaptive 2D integral
// ============================================================================

#[test]
fn ext14_generic_pdf_narrow_peaks_scale_invariance_and_2d() {
    let dom1 = [(0.0, 1.0)];
    let positions = [0.0005, 0.1234, 0.5, 0.5519462, 0.77, 0.9995];

    // 1D narrow Gaussian at sigma/range = 3e-3, 1e-4, and 1e-5 across all 6 positions!
    for &sigma in &[3e-3_f64, 1e-4, 1e-5] {
        for &mu in &positions {
            let gen = Pdf::Generic(
                GenericPdf::from_str(
                    "exp(-0.5*((@0-@1)/@2)*((@0-@1)/@2))",
                    vec![
                        GenericArg::Obs(0),
                        GenericArg::Param(ParamRef::Param(0)),
                        GenericArg::Param(ParamRef::Param(1)),
                    ],
                )
                .unwrap(),
            );
            let exact = Pdf::Gaussian(Gaussian {
                obs_idx: 0,
                mean: ParamRef::Param(0),
                sigma: ParamRef::Param(1),
            });
            let params = [mu, sigma];
            for &dx in &[0.0, 0.7 * sigma, -1.3 * sigma] {
                let x = (mu + dx).clamp(1e-12, 1.0 - 1e-12);
                let p_gen = gen.eval_norm(&[x], &dom1, &params).unwrap();
                let p_ref = exact.eval_norm(&[x], &dom1, &params).unwrap();
                let rel = (p_gen - p_ref).abs() / p_ref.max(1e-30);
                assert!(
                    rel < 1e-6,
                    "EXT-14 1D GenericPdf sigma={sigma} mu={mu} x={x}: gen={p_gen:.10e}, ref={p_ref:.10e}, rel={rel:.3e}"
                );
            }
        }
    }

    // Black-box obfuscated formula (expanded quadratic without explicit `@0 - @1`) at sigma=3e-3 & 1e-4!
    for &sigma in &[3e-3_f64, 1e-4] {
        let mu = 0.5519462_f64;
        let a = -0.5 / (sigma * sigma);
        let b = -2.0 * a * mu;
        let c = a * mu * mu;
        let expr_str = format!("exp(({a:.17e})*@0*@0 + ({b:.17e})*@0 + ({c:.17e}))");
        let gen = Pdf::Generic(GenericPdf::from_str(&expr_str, vec![GenericArg::Obs(0)]).unwrap());
        let exact = Pdf::Gaussian(Gaussian {
            obs_idx: 0,
            mean: ParamRef::Const(mu),
            sigma: ParamRef::Const(sigma),
        });
        let p_gen = gen.eval_norm(&[mu], &dom1, &[]).unwrap();
        let p_ref = exact.eval_norm(&[mu], &dom1, &[]).unwrap();
        let rel = (p_gen - p_ref).abs() / p_ref;
        assert!(
            rel < 1e-6,
            "EXT-14 black-box expanded Gaussian sigma={sigma}: gen={p_gen:.10e}, ref={p_ref:.10e}, rel={rel:.3e}"
        );
    }

    // Strict scale invariance: multiplying formula by 1e-12 or 1e+12 leaves normalized density unchanged!
    let gen_scaled = Pdf::Generic(
        GenericPdf::from_str(
            "@3 * exp(-0.5*((@0-@1)/@2)*((@0-@1)/@2))",
            vec![
                GenericArg::Obs(0),
                GenericArg::Param(ParamRef::Param(0)),
                GenericArg::Param(ParamRef::Param(1)),
                GenericArg::Param(ParamRef::Param(2)),
            ],
        )
        .unwrap(),
    );
    let p_unit = gen_scaled
        .eval_norm(&[0.52], &dom1, &[0.5, 0.05, 1.0])
        .unwrap();
    for &scale in &[1e-12_f64, 1e-24, 1e12] {
        let p_s = gen_scaled
            .eval_norm(&[0.52], &dom1, &[0.5, 0.05, scale])
            .unwrap();
        let rel = (p_s - p_unit).abs() / p_unit;
        assert!(
            rel < 1e-10,
            "EXT-14 scale invariance failed at scale={scale:.0e}: rel={rel:.3e}"
        );
    }

    // 2D narrow GenericPdf at sigma/range = 1e-2 matches exact analytic 2D product integral to < 1e-5!
    let dom2 = [(0.0, 1.0), (0.0, 1.0)];
    let gen2 = Pdf::Generic(
        GenericPdf::from_str(
            "exp(-0.5*((@0-@2)/@4)*((@0-@2)/@4) - 0.5*((@1-@3)/@5)*((@1-@3)/@5))",
            vec![
                GenericArg::Obs(0),
                GenericArg::Obs(1),
                GenericArg::Param(ParamRef::Const(0.5519)),
                GenericArg::Param(ParamRef::Const(0.3712)),
                GenericArg::Param(ParamRef::Const(0.01)),
                GenericArg::Param(ParamRef::Const(0.01)),
            ],
        )
        .unwrap(),
    );
    let exact2 = Pdf::Prod(ProdPdf::factorized(vec![
        Pdf::Gaussian(Gaussian {
            obs_idx: 0,
            mean: ParamRef::Const(0.5519),
            sigma: ParamRef::Const(0.01),
        }),
        Pdf::Gaussian(Gaussian {
            obs_idx: 1,
            mean: ParamRef::Const(0.3712),
            sigma: ParamRef::Const(0.01),
        }),
    ]));
    let z_gen2 = gen2.integral(&dom2, &[]).unwrap();
    let z_exact2 = exact2.integral(&dom2, &[]).unwrap();
    let rel2 = (z_gen2 - z_exact2).abs() / z_exact2;
    assert!(
        rel2 < 1e-5,
        "EXT-14 2D narrow GenericPdf (sigma=1e-2): z_gen={z_gen2:.10e}, z_exact={z_exact2:.10e}, rel={rel2:.3e}"
    );
}

// ============================================================================
// 7. EXT-17, same-obs ProdPdf, EXT-12 ARGUS, DCB ln_1p, and Voigtian gradient gap
// ============================================================================

#[test]
fn ext17_prod_pdf_conditional_overlap_and_same_obs_tails() {
    let dom = [(100.0, 150.0), (0.5, 30.0)];
    // params: [mu=125, s=1.1, lam_sigma=-0.12, lam_m=-0.03]
    let params = [125.0, 1.1, -0.12, -0.03];

    let gauss_cond = Pdf::Gaussian(Gaussian {
        obs_idx: 0,
        mean: ParamRef::Param(0),
        sigma: ParamRef::MixedExpr(
            hep_combine::formula::parse("@0 * @1").unwrap(),
            vec![VarBinding::Param(1), VarBinding::Obs(1)],
        ),
    });
    let exp_m = Pdf::Exponential(Exponential {
        obs_idx: 0,
        lambda: ParamRef::Param(3),
    });
    let exp_sigma = Pdf::Exponential(Exponential {
        obs_idx: 1,
        lambda: ParamRef::Param(2),
    });
    let bern_m = Pdf::Bernstein(Bernstein {
        obs_idx: 0,
        coeffs: vec![
            ParamRef::Const(1.0),
            ParamRef::Const(2.0),
            ParamRef::Const(0.5),
        ],
        x_min: 100.0,
        x_max: 150.0,
        squared_coeffs: false,
    });

    // Case D: [Gauss(m|sigma_m) cond on [m], Exp(m), Exp(sigma_m)]
    let prod_d = Pdf::Prod(ProdPdf::new(vec![
        ProdFactor {
            pdf: gauss_cond.clone(),
            conditional_obs: Some(vec![0]),
        },
        ProdFactor {
            pdf: exp_m.clone(),
            conditional_obs: None,
        },
        ProdFactor {
            pdf: exp_sigma.clone(),
            conditional_obs: None,
        },
    ]));
    // Case E: [Gauss(m|sigma_m) cond on [m], Exp(m), Bernstein(m)]
    let prod_e = Pdf::Prod(ProdPdf::new(vec![
        ProdFactor {
            pdf: gauss_cond.clone(),
            conditional_obs: Some(vec![0]),
        },
        ProdFactor {
            pdf: exp_m,
            conditional_obs: None,
        },
        ProdFactor {
            pdf: bern_m,
            conditional_obs: None,
        },
    ]));

    // Verify int dm p_D(m, sigma_m) / q(sigma_m) == 1 and int dm p_E(m | sigma_m) == 1 for every sigma_m!
    for &sm in &[0.5_f64, 1.5, 5.0, 20.0] {
        let q_sm = exp_sigma.eval_norm(&[125.0, sm], &dom, &params).unwrap();
        let int_d =
            hep_combine::pdfs::special::adaptive_integrate(100.0, 150.0, 1e-9, 0.0, 14, |m| {
                prod_d.eval_norm(&[m, sm], &dom, &params).unwrap() / q_sm
            })
            .unwrap();
        assert!(
            (int_d - 1.0).abs() < 1e-6,
            "EXT-17 Case D mis-normalized at sigma_m={sm}: integral={int_d:.12}"
        );

        let int_e =
            hep_combine::pdfs::special::adaptive_integrate(100.0, 150.0, 1e-9, 0.0, 14, |m| {
                prod_e.eval_norm(&[m, sm], &dom, &params).unwrap()
            })
            .unwrap();
        assert!(
            (int_e - 1.0).abs() < 1e-6,
            "EXT-17 Case E mis-normalized at sigma_m={sm}: integral={int_e:.12}"
        );
    }

    // Verify batch LL matches per-event sum and analytic gradient matches central FD!
    let ms = [123.5, 125.1, 128.0, 118.2];
    let sms = [0.8, 1.5, 3.2, 10.0];
    let cols: [&[f64]; 2] = [&ms, &sms];
    let mut grad_batch = vec![0.0; params.len()];
    let ll_batch = prod_d
        .eval_log_norm_batch(&cols, &dom, &params, None, &mut grad_batch)
        .unwrap();
    let ll_sum: f64 = ms
        .iter()
        .zip(&sms)
        .map(|(&m, &sm)| prod_d.eval_norm(&[m, sm], &dom, &params).unwrap().ln())
        .sum();
    assert!((ll_batch - ll_sum).abs() < 1e-12);
    for k in 0..params.len() {
        let h = 1e-5 * params[k].abs().max(1.0);
        let mut pp = params;
        let mut pm = params;
        pp[k] += h;
        pm[k] -= h;
        let lp = prod_d
            .eval_log_norm_batch(&cols, &dom, &pp, None, &mut [])
            .unwrap();
        let lm = prod_d
            .eval_log_norm_batch(&cols, &dom, &pm, None, &mut [])
            .unwrap();
        let fd = (lp - lm) / (2.0 * h);
        let rel = (grad_batch[k] - fd).abs() / fd.abs().max(1.0);
        assert!(
            rel < 1e-6,
            "EXT-17 Case D batch grad[{k}]: analytic={}, fd={fd}, rel={rel:.3e}",
            grad_batch[k]
        );
    }

    // Case B (unconditional 2D overlap): must return explicit Err, never silently mis-normalize!
    let prod_b = Pdf::Prod(ProdPdf::new(vec![
        ProdFactor {
            pdf: gauss_cond,
            conditional_obs: None,
        },
        ProdFactor {
            pdf: exp_sigma,
            conditional_obs: None,
        },
    ]));
    assert!(
        prod_b.eval_norm(&[125.0, 1.5], &dom, &params).is_err(),
        "Case B overlapping 2D unconditional ProdPdf must return Err"
    );

    // Same-observable ProdPdf tail accuracy at sigma/range = 1e-4:
    // Analytic integral of exp(-0.5*((x-mu)/s)^2) * exp(lam*x) = exp(lam*mu + 0.5*lam^2*s^2) * Z_Gauss(mu + lam*s^2, s).
    let mu = 0.53_f64;
    let s = 1e-4_f64;
    let lam = -2.0_f64;
    let prod_narrow = Pdf::Prod(ProdPdf::factorized(vec![
        Pdf::Gaussian(Gaussian {
            obs_idx: 0,
            mean: ParamRef::Const(mu),
            sigma: ParamRef::Const(s),
        }),
        Pdf::Exponential(Exponential {
            obs_idx: 0,
            lambda: ParamRef::Const(lam),
        }),
    ]));
    let z_got = prod_narrow.integral(&[(0.0, 1.0)], &[]).unwrap();
    let shifted_g = Pdf::Gaussian(Gaussian {
        obs_idx: 0,
        mean: ParamRef::Const(mu + lam * s * s),
        sigma: ParamRef::Const(s),
    });
    let z_exact = (lam * mu + 0.5 * lam * lam * s * s).exp()
        * shifted_g.integral(&[(0.0, 1.0)], &[]).unwrap();
    let rel_narrow = (z_got - z_exact).abs() / z_exact;
    assert!(
        rel_narrow < 1e-10,
        "same-obs ProdPdf at sigma=1e-4 lost tail mass: z_got={z_got:.15e}, z_exact={z_exact:.15e}, rel={rel_narrow:.3e}"
    );
}

#[test]
fn ext12_argus_endpoint_dcb_ln1p_and_voigtian_gradient_gap() {
    // 1. EXT-12: ARGUS accuracy near 1 - 1e-12 endpoint is < 1e-10!
    let m0 = 5.289_f64;
    let c = -20.0_f64;
    let p = 0.5_f64;
    let argus = Pdf::Argus(Argus {
        obs_idx: 0,
        m0: ParamRef::Const(m0),
        c: ParamRef::Const(c),
        p: ParamRef::Const(p),
    });
    for &eps in &[1e-9_f64, 1e-12, 1e-14] {
        // Compute x = m0 - delta where delta = m0 * eps so (m0 - x) is exact by Sterbenz's lemma.
        let x = m0 * (1.0 - eps);
        let delta_over_m0 = (m0 - x) / m0;
        // Exact u = (m0 - x)/m0 * (2 - (m0 - x)/m0) with zero cancellation.
        let u_exact = delta_over_m0 * (2.0 - delta_over_m0);
        let val_exact = x * u_exact.powf(p) * (c * u_exact).exp();
        let val_got = argus.eval_unnorm(&[x], &[]);
        let rel = (val_got - val_exact).abs() / val_exact;
        assert!(
            rel < 1e-10,
            "EXT-12 ARGUS at 1 - {eps:.0e}: got={val_got:.15e}, exact={val_exact:.15e}, rel={rel:.3e}"
        );
    }

    // 2. DoubleCrystalBall ln_1p accuracy at tiny alpha = 1e-6, n = (3, 150) on [124.9, 125.1]
    //    and analytic gradient parity.
    let dcb = Pdf::DoubleCrystalBall(DoubleCrystalBall {
        obs_idx: 0,
        mean: ParamRef::Param(0),
        sigma: ParamRef::Param(1),
        alpha_l: ParamRef::Param(2),
        n_l: ParamRef::Param(3),
        alpha_r: ParamRef::Param(4),
        n_r: ParamRef::Param(5),
    });
    let dom_dcb = [(124.9, 125.1)];
    let p_dcb = [125.0, 1.5, 1e-6, 3.0, 1e-6, 150.0];
    let mut g_dcb = vec![0.0; 6];
    let z_dcb = dcb.integral_and_grad(&dom_dcb, &p_dcb, &mut g_dcb).unwrap();
    assert!(z_dcb.is_finite() && z_dcb > 0.0);
    // Cross-check integral against direct numerical quadrature of DCB unnorm density!
    let z_num = hep_combine::pdfs::special::adaptive_integrate(124.9, 125.1, 1e-12, 0.0, 14, |x| {
        dcb.eval_unnorm(&[x], &p_dcb)
    })
    .unwrap();
    let rel_dcb = (z_dcb - z_num).abs() / z_num;
    assert!(
        rel_dcb < 1e-11,
        "DCB tiny-alpha ln_1p integral rel_err={rel_dcb:.3e} (analytic={z_dcb:.15e}, num={z_num:.15e})"
    );

    // 3. Voigtian analytic gradient across the former failure gap sigma/Gamma in [1e-8, 3e-3]
    //    plus Gamma = 0!
    let voigt = Pdf::Voigtian(Voigtian {
        obs_idx: 0,
        mean: ParamRef::Param(0),
        width: ParamRef::Param(1),
        sigma: ParamRef::Param(2),
    });
    let dom_v = [(100.0, 150.0)];
    for &(gamma, sigma) in &[
        (3.0, 1e-6),
        (3.0, 1e-4),
        (3.0, 1e-3),
        (3.0, 1e-2),
        (0.5, 1e-7),
        (0.5, 1e-5),
        (0.5, 1e-3),
        (0.5, 3e-3),
        (0.0, 1.5),
    ] {
        let params = [125.0, gamma, sigma];
        let mut grad = vec![0.0; 3];
        let p_val = voigt
            .eval_norm_and_grad(&[126.2], &dom_v, &params, &mut grad)
            .unwrap_or_else(|e| {
                panic!("Voigtian eval_norm_and_grad failed for Gamma={gamma}, sigma={sigma}: {e}")
            });
        assert!(p_val.is_finite() && p_val > 0.0);
        for k in 0..3 {
            assert!(
                grad[k].is_finite(),
                "Voigtian non-finite grad[{k}] for Gamma={gamma}, sigma={sigma}"
            );
            // Skip two-sided FD when parameter is at 0 boundary (Gamma == 0); check one-sided there.
            let fd = if params[k] == 0.0 {
                let h = 1e-6;
                let mut pp = params;
                pp[k] += h;
                (voigt.eval_norm(&[126.2], &dom_v, &pp).unwrap() - p_val) / h
            } else {
                let h = if k == 2 && gamma > 0.0 && sigma < 0.05 * gamma {
                    (0.1 * sigma).min(1e-3 * gamma)
                } else {
                    (1e-5 * params[k].abs())
                        .min(0.1 * params[k].abs())
                        .max(1e-11)
                };
                let mut pp = params;
                let mut pm = params;
                pp[k] += h;
                pm[k] -= h;
                (voigt.eval_norm(&[126.2], &dom_v, &pp).unwrap()
                    - voigt.eval_norm(&[126.2], &dom_v, &pm).unwrap())
                    / (2.0 * h)
            };
            let scale = fd.abs().max(grad[k].abs()).max(1e-6 * p_val);
            // When sigma << Gamma (e.g. sigma <= 1e-5), dV/dsigma = O(sigma / Gamma^3) ~ 1e-8 so
            // finite differences at step h ~ 1e-11 fall below IEEE-754 double ulp; cross-check
            // directly against the exact heat-equation Cauchy expansion sigma * L''(x) / Z instead!
            if k == 2 && gamma > 0.0 && sigma <= 1e-4 * gamma {
                let h_l = 0.5 * gamma;
                let d = 126.2 - 125.0;
                let denom = d * d + h_l * h_l;
                let l_dd = 2.0 * h_l * (3.0 * d * d - h_l * h_l)
                    / (std::f64::consts::PI * denom * denom * denom);
                let z_l = (((150.0 - 125.0) / h_l).atan() - ((100.0 - 125.0) / h_l).atan())
                    / std::f64::consts::PI;
                // Boundary derivative dZ/dsigma = sigma * (L'(hi) - L'(lo))
                let lp = |x: f64| {
                    let dx = x - 125.0;
                    let dn = dx * dx + h_l * h_l;
                    -2.0 * h_l * dx / (std::f64::consts::PI * dn * dn)
                };
                let dz_ds = sigma * (lp(150.0) - lp(100.0));
                let exact_ds = (sigma * l_dd - p_val * dz_ds) / z_l;
                let rel_exact = (grad[k] - exact_ds).abs() / exact_ds.abs().max(1e-15);
                assert!(
                    rel_exact < 1e-4,
                    "Voigtian small-sigma grad[2] mismatch for Gamma={gamma}, sigma={sigma}: analytic={:.8e}, exact={exact_ds:.8e}, rel={rel_exact:.3e}",
                    grad[k]
                );
            } else {
                let rel = (grad[k] - fd).abs() / scale;
                assert!(
                    rel < 1e-4,
                    "Voigtian grad[{k}] mismatch for Gamma={gamma}, sigma={sigma}: analytic={:.8e}, fd={fd:.8e}, rel={rel:.3e}",
                    grad[k]
                );
            }
        }
    }
}

// ============================================================================
// 8. REV-STAT-03: Parametric `--rule Pmu` non-positive s_q branch
// ============================================================================

#[test]
fn rev_stat_03_parametric_pmu_negative_sq_branch() {
    let model = build_1d_model(make_signal_pdf("gauss", 500.0, 2.0), 100.0, 1e4);

    // 1. Default native mode (legacy_pmu_compat = false) at 95% CL:
    //    exp-2 has s_q = -1.95996 + 1.64485 = -0.3151 < 0 -> MUST return 0.0 (not positive squared!).
    let lim_95 = asymptotic_limits_parametric(
        &model,
        &LimitsOptions::default()
            .with_cl(0.95)
            .with_blind(true)
            .with_rule(LimitRule::Pmu)
            .with_legacy_pmu_compat(false),
        &hep_combine::quiet,
    )
    .unwrap();
    assert_eq!(
        lim_95.expected[0], 0.0,
        "Pmu 95% CL exp-2 must be 0.0 when s_q < 0"
    );
    assert!(
        lim_95.expected.windows(2).all(|w| w[1] >= w[0]),
        "Pmu 95% CL expected bands must be monotonically non-decreasing: {:?}",
        lim_95.expected
    );

    // 2. Default native mode at 90% CL:
    //    Both exp-2 (s_q = -0.678) and exp-1 (s_q = +0.287) must be properly ordered (exp-2 == 0.0 < exp-1)!
    let lim_90 = asymptotic_limits_parametric(
        &model,
        &LimitsOptions::default()
            .with_cl(0.90)
            .with_blind(true)
            .with_rule(LimitRule::Pmu)
            .with_legacy_pmu_compat(false),
        &hep_combine::quiet,
    )
    .unwrap();
    assert_eq!(lim_90.expected[0], 0.0, "Pmu 90% CL exp-2 must be 0.0");
    assert!(
        lim_90.expected[1] > 0.0 && lim_90.expected.windows(2).all(|w| w[1] >= w[0]),
        "Pmu 90% CL bands must be ordered without inversion: {:?}",
        lim_90.expected
    );

    // 3. Legacy compat mode (legacy_pmu_compat = true): reproduces Combine's squared positive branch.
    let lim_95_legacy = asymptotic_limits_parametric(
        &model,
        &LimitsOptions::default()
            .with_cl(0.95)
            .with_blind(true)
            .with_rule(LimitRule::Pmu)
            .with_legacy_pmu_compat(true),
        &hep_combine::quiet,
    )
    .unwrap();
    assert!(
        lim_95_legacy.expected[0] > 0.0,
        "legacy_pmu_compat=true should preserve positive Combine squared branch"
    );

    // 4. Injected signal mu0 > 0 with s_q < 0 and qtilde = true where q(0) < target:
    //    must clamp at left_anchor = 0.0 and NEVER fall through to a value > mu0!
    let lim_mu0 = asymptotic_limits_parametric(
        &model,
        &LimitsOptions::default()
            .with_cl(0.95)
            .with_blind(true)
            .with_qtilde(true)
            .with_rule(LimitRule::Pmu)
            .with_signal_for_expected(0.1)
            .with_legacy_pmu_compat(false),
        &hep_combine::quiet,
    )
    .unwrap();
    assert!(
        lim_mu0.expected[0] <= 0.1,
        "mu0=0.1 Pmu exp-2 with s_q < 0 must NOT fall through above mu0, got {:?}",
        lim_mu0.expected
    );

    // Also verify Asimov refit recovery at r = 1.0 on narrow Gaussian.
    let asi1 = generate_asimov_parametric_at(&model, &model.nominal(1.0)).unwrap();
    let fit1 = fit_parametric(&asi1, &[], None, &hep_combine::quiet).unwrap();
    assert!(fit1.converged);
    assert!(
        (fit1.point[0] - 1.0).abs() < 1e-6,
        "Asimov refit at r=1 failed: got {}",
        fit1.point[0]
    );
}

// ============================================================================
// 9. EXT-42: Mutation-killing tests for BOTH Asimov closure checks (full & conditional)
//    + EXT-23 floating-shape Asimov closure regression
// ============================================================================

#[test]
fn ext42_asimov_closure_checks_reject_unresolvable_peaks_full_and_conditional() {
    // 1. Full-domain closure check (`n_dom == n_obs == 2`):
    //    A narrow diagonal ridge `exp(-0.5 * ((x - y) / 0.005)^2)` on [0, 1]^2 cannot be resolved
    //    by a tensor-product grid refined only along axis-aligned features, yet stays well below
    //    the 250k node budget and integrates cleanly via 2D adaptive GK15. The mandatory closure
    //    check MUST reject it with `Err` naming both channel and component.
    //    (Kills mutations disabling the full-domain `worst_closure` predicate!)
    let mut m_full = ParametricModel::new();
    let r_f = m_full.add_poi("r", 1.0, (0.0, 1e6)).unwrap();
    let s_f = m_full.add_constant_param("S", 10.0).unwrap();
    let b_f = m_full.add_constant_param("NB", 1e4).unwrap();
    let ridge_full = Pdf::Generic(
        GenericPdf::from_str(
            "exp(-0.5 * ((@0 - @1) / 0.005) * ((@0 - @1) / 0.005))",
            vec![GenericArg::Obs(0), GenericArg::Obs(1)],
        )
        .unwrap(),
    );
    let flat_2d = Pdf::Generic(GenericPdf::from_str("1.0", vec![]).unwrap());
    m_full
        .add_channel(ParametricChannel::Unbinned {
            name: "ch_diag_full".into(),
            observables: vec!["x".into(), "y".into()],
            domain: vec![(0.0, 1.0), (0.0, 1.0)],
            components: vec![
                ParamComponent {
                    name: "diag_ridge".into(),
                    pdf: ridge_full,
                    yield_ref: ParamRef::from_expr_str("@0 * @1", vec![r_f, s_f]).unwrap(),
                    is_signal: true,
                },
                ParamComponent {
                    name: "flat_bkg".into(),
                    pdf: flat_2d.clone(),
                    yield_ref: ParamRef::Param(b_f),
                    is_signal: false,
                },
            ],
            data: UnbinnedDataset::from_columns(
                vec!["x".into(), "y".into()],
                vec![vec![0.5], vec![0.5]],
            )
            .unwrap(),
            masked: false,
            extended: true,
        })
        .unwrap();
    let err_full = generate_asimov_parametric_at(&m_full, &m_full.nominal(0.0))
        .expect_err("EXT-42: unresolvable 2D diagonal ridge must fail full-domain Asimov closure");
    assert!(
        err_full.contains("ch_diag_full")
            && err_full.contains("diag_ridge")
            && err_full.contains("quadrature closure"),
        "EXT-42 full-domain closure error must name channel, component, and closure failure; got: {err_full}"
    );

    // 2. Conditional closure check (`n_dom = 2 < n_obs = 3`):
    //    Same narrow 2D diagonal ridge inside a 3-observable channel with `domain.len() == 2 < 3`,
    //    taking the conditional Asimov branch with 2 conditioning events so total points stay well
    //    below `ASIMOV_MAX_COND_POINTS`. The conditional closure check MUST reject it with `Err`
    //    naming channel & component. (Kills mutations disabling conditional `worst_closure`!)
    let mut m_cond = ParametricModel::new();
    let r_c = m_cond.add_poi("r", 1.0, (0.0, 1e6)).unwrap();
    let s_c = m_cond.add_constant_param("S", 10.0).unwrap();
    let b_c = m_cond.add_constant_param("NB", 1e4).unwrap();
    let ridge_cond = Pdf::Generic(
        GenericPdf::from_str(
            "exp(-0.5 * ((@0 - @1) / 0.005) * ((@0 - @1) / 0.005))",
            vec![GenericArg::Obs(0), GenericArg::Obs(1)],
        )
        .unwrap(),
    );
    m_cond
        .add_channel(ParametricChannel::Unbinned {
            name: "ch_diag_cond".into(),
            observables: vec!["x".into(), "y".into(), "z".into()],
            domain: vec![(0.0, 1.0), (0.0, 1.0)],
            components: vec![
                ParamComponent {
                    name: "diag_ridge_cond".into(),
                    pdf: ridge_cond,
                    yield_ref: ParamRef::from_expr_str("@0 * @1", vec![r_c, s_c]).unwrap(),
                    is_signal: true,
                },
                ParamComponent {
                    name: "flat_bkg".into(),
                    pdf: flat_2d,
                    yield_ref: ParamRef::Param(b_c),
                    is_signal: false,
                },
            ],
            data: UnbinnedDataset::from_columns(
                vec!["x".into(), "y".into(), "z".into()],
                vec![vec![0.5, 0.5], vec![0.5, 0.5], vec![1.0, 1.2]],
            )
            .unwrap(),
            masked: false,
            extended: true,
        })
        .unwrap();
    let err_cond = generate_asimov_parametric_at(&m_cond, &m_cond.nominal(0.0)).expect_err(
        "EXT-42: unresolvable conditional 2D ridge must fail conditional Asimov closure",
    );
    assert!(
        err_cond.contains("ch_diag_cond")
            && err_cond.contains("diag_ridge_cond")
            && err_cond.contains("quadrature closure"),
        "EXT-42 conditional closure error must name channel, component, and closure failure; got: {err_cond}"
    );
}

#[test]
fn ext23_floating_shape_asimov_closure_across_entire_mh_corridor() {
    // Narrow Gaussian signal (sigma = 0.5 GeV on [100, 1000]) with floating mean MH in
    // [443.890625, 543.890625] (+/- 50 GeV). Quadrature closure |sum w_i f_sig(x_i; MH) - 1|
    // must remain <= 1e-9 EVERYWHERE across the reachable MH range, and blind expected median
    // limit must match the continuum reference (2.18089), NOT the unrefined-mesh artifact (26.29).
    let mean0 = 493.890625_f64;
    let sigma = 0.5_f64;
    let beff = 1e4_f64;
    let pb = LAM.abs() * (LAM * mean0).exp() / ((LAM * LO).exp() - (LAM * HI).exp());
    let nb = beff / (2.0 * std::f64::consts::PI.sqrt() * sigma * pb);
    let s = beff.sqrt();

    let mut m = ParametricModel::new();
    let r = m.add_poi("r", 1.0, (0.0, 1e9)).unwrap();
    let mh = m
        .add_param("MH", mean0, (mean0 - 50.0, mean0 + 50.0))
        .unwrap();
    let si = m.add_constant_param("S", s).unwrap();
    let bi = m.add_constant_param("NB", nb).unwrap();
    m.add_channel(ParametricChannel::Unbinned {
        name: "ch".into(),
        observables: vec!["m".into()],
        domain: vec![(LO, HI)],
        components: vec![
            ParamComponent {
                name: "sig".into(),
                pdf: Pdf::Gaussian(Gaussian {
                    obs_idx: 0,
                    mean: ParamRef::Param(mh),
                    sigma: ParamRef::Const(sigma),
                }),
                yield_ref: ParamRef::from_expr_str("@0 * @1", vec![r, si]).unwrap(),
                is_signal: true,
            },
            ParamComponent {
                name: "bkg".into(),
                pdf: Pdf::Exponential(Exponential {
                    obs_idx: 0,
                    lambda: ParamRef::Const(LAM),
                }),
                yield_ref: ParamRef::Param(bi),
                is_signal: false,
            },
        ],
        data: UnbinnedDataset::from_1d("m", vec![500.0]).unwrap(),
        masked: false,
        extended: true,
    })
    .unwrap();

    let p0 = m.nominal(0.0);
    let asi = generate_asimov_parametric_at(&m, &p0).unwrap();
    // Verify quadrature closure across 11 MH positions spanning the full +/-50 GeV range!
    for k in 0..=10 {
        let mh_val = (mean0 - 50.0) + 10.0 * (k as f64);
        let mut p = asi.nominal(0.0);
        p[mh] = mh_val;
        let (_, g) = asi.nll_and_grad(&p);
        let eps = (g[r] / s).abs();
        assert!(
            eps <= 1e-9,
            "EXT-23 floating-MH closure exceeded 1e-9 at MH={mh_val:.4}: |eps|={eps:.3e}"
        );
    }

    let lim = asymptotic_limits_parametric(
        &m,
        &LimitsOptions::default().with_blind(true),
        &hep_combine::quiet,
    )
    .unwrap();
    let med = lim.expected[2];
    let rel_err = (med - 2.18089).abs() / 2.18089;
    assert!(
        rel_err < 2e-3,
        "EXT-23 floating MH +/-50 median={med:.6} (want ~2.18089, rel_err={rel_err:.4e})"
    );
}
