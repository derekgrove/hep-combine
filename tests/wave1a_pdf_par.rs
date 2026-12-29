//! Wave 1A regression tests covering all PDF, parametric, and discrete profiling correctness fixes:
//! - PDF-02: FFT buffer padding `0.5 * buffer_fraction * span` matching RooFit `RooFFTConvPdf`
//! - PDF-05: `AddPdf` plain fractions summing > `1.0 + 1e-5` returns `Err`
//! - PDF-06: `RooSpline1D` `"POLYNOMIAL"` interpolation, out-of-range `NaN`/`Err`, periodic rejection
//! - PDF-08: Landau deep left tail (`lam <= -5.0` to `-7.5+`) with exact contour + corrected `+` asymptotic
//! - PDF-12: `Poisson` discrete integral includes upper integer endpoint `hi.floor()`, `protect_negative = 1e-3`
//! - PDF-13: `CrystalBall` (mirrored tail) and `Voigtian` (`|sigma|`) negative-`sigma` parity & exact gradients
//! - PDF-15: `ParametricShapeBinPdf` propagates inner integral `Err` instead of returning `0.0`
//! - PDF-16: `GenericPdf` uses typed `QuadError` and refuses silent relaxation beyond strict `rtol <= 1e-8`
//! - PDF-20: Overlapping `ProdPdf::sample` uses `eval_group_unnorm_and_grad` (respecting `AddPdf` norms)
//! - PAR-01: Out-of-range unbinned events filtered under RooFit `CutRange` semantics with warning
//! - PAR-05 & PAR-06: True envelope interval pull/68% coverage, `median_pull_se`, and 3-state verdict
//! - PAR-07 & PAR-08: `bma_delta_2nll` anchored to `0.0` at scan minimum over `mu`
//! - PAR-10: Single-slot `BranchAndBound` emits explicit fallback warning
//! - PAR-11 & PAR-12: Active-bound Hessian/H2 slicing, no negative-variance clamping, `asymptotic_error` option & weighted warning
//! - PAR-15: Weighted toy generation (unbinned + binned) and `formula_constraint_gobs` fluctuation
//! - PAR-17: Construction-time `n_params` freeze in `DiscreteModel::new`

use hep_combine::discrete::{
    fit_discrete, profile_envelope_1d, run_bias_study, BiasStudyConfig, BiasVerdict,
    DiscreteCandidate, DiscreteModel, DiscreteSlot, EnvelopeStrategy,
};
use hep_combine::fit::Rng;
use hep_combine::parametric::{
    fit_parametric, fit_parametric_with, generate_asimov_parametric_at, generate_toy_parametric,
    BinnedParametricData, ParamComponent, ParametricChannel, ParametricFitOptions, ParametricModel,
    UnbinnedDataset,
};
use hep_combine::pdfs::special::{
    adaptive_integrate_vec, adaptive_integrate_vec_typed, landau_log_pdf_and_deriv, landau_pdf,
    landau_pdf_deriv_cdf, QuadConfig, QuadError,
};
use hep_combine::pdfs::{
    AddMode, AddPdf, Bernstein, CrystalBall, Exponential, FftConvPdf, Gaussian, GenericArg,
    GenericPdf, Landau, ParamRef, ParametricShapeBinPdf, Pdf, Poisson, PowerLaw, ProdFactor,
    ProdPdf, Spline1DCurve, Voigtian,
};
use hep_combine::quiet;

fn assert_rel_close(label: &str, got: f64, expected: f64, rtol: f64, atol: f64) {
    assert!(
        got.is_finite() && expected.is_finite(),
        "{label}: non-finite values got={got}, expected={expected}"
    );
    let diff = (got - expected).abs();
    let tol = atol.max(rtol * expected.abs());
    assert!(
        diff <= tol,
        "{label}: got={got:.12e}, expected={expected:.12e}, diff={diff:.3e} > tol={tol:.3e}"
    );
}

#[test]
fn pdf02_fft_buffer_fraction_half_per_side_matches_roofit() {
    // Exact RooFit 6.34 oracle from 08_findings_pdf.md:
    // Exponential(c = -0.1) convolved with Gaussian(0, 3) on [100, 150], n_bins = 10_000 (16384 pow2).
    let phys = Pdf::Exponential(Exponential {
        obs_idx: 0,
        lambda: ParamRef::Const(-0.1),
    });
    let res = Pdf::Gaussian(Gaussian {
        obs_idx: 0,
        mean: ParamRef::Const(0.0),
        sigma: ParamRef::Const(3.0),
    });
    let dom = [(100.0, 150.0)];

    let fft_01 = Pdf::FftConv(Box::new(
        FftConvPdf::new(0, phys.clone(), res.clone())
            .with_n_bins(16_384)
            .with_buffer_fraction(0.1),
    ));
    let p149_01 = fft_01.eval_norm(&[149.0], &dom, &[]).unwrap();
    let p101_01 = fft_01.eval_norm(&[101.0], &dom, &[]).unwrap();
    // RooFit with _bufFrac = 0.1 (5% per side): p(149) = 0.013952, p(101) = 0.074497
    // (Old buggy 10%-per-side code gave p(149) = 0.003999 and p(101) = 0.087236!)
    assert_rel_close(
        "FFT bufFrac=0.1 p(149)",
        p149_01,
        0.013_952_141_63,
        2e-3,
        1e-5,
    );
    assert_rel_close(
        "FFT bufFrac=0.1 p(101)",
        p101_01,
        0.074_496_957_5,
        2e-3,
        1e-5,
    );

    let fft_02 = Pdf::FftConv(Box::new(
        FftConvPdf::new(0, phys, res)
            .with_n_bins(16_384)
            .with_buffer_fraction(0.2),
    ));
    let p149_02 = fft_02.eval_norm(&[149.0], &dom, &[]).unwrap();
    let p101_02 = fft_02.eval_norm(&[101.0], &dom, &[]).unwrap();
    // RooFit with _bufFrac = 0.2 (10% per side): p(149) = 0.004001, p(101) = 0.087237
    assert_rel_close(
        "FFT bufFrac=0.2 p(149)",
        p149_02,
        0.004_000_687_608,
        2e-3,
        1e-5,
    );
    assert_rel_close(
        "FFT bufFrac=0.2 p(101)",
        p101_02,
        0.087_236_691_02,
        2e-3,
        1e-5,
    );
}

#[test]
fn pdf05_add_pdf_plain_fractions_sum_gt_1_returns_err() {
    let add = AddPdf {
        pdfs: vec![
            Pdf::Gaussian(Gaussian {
                obs_idx: 0,
                mean: ParamRef::Const(125.0),
                sigma: ParamRef::Const(2.0),
            }),
            Pdf::Gaussian(Gaussian {
                obs_idx: 0,
                mean: ParamRef::Const(122.0),
                sigma: ParamRef::Const(6.0),
            }),
            Pdf::Exponential(Exponential {
                obs_idx: 0,
                lambda: ParamRef::Const(-0.03),
            }),
        ],
        coeffs: vec![ParamRef::Param(0), ParamRef::Param(1)],
        mode: AddMode::Fractions { recursive: false },
    };
    let dom = [(100.0, 150.0)];

    // Sum = 1.3 > 1.0 + 1e-5 must fail cleanly (no negative implicit weight!).
    let bad_params = [0.7, 0.6];
    assert!(add.component_weights(&[], &bad_params).is_err());
    assert!(add
        .eval_norm_and_grad(&[125.0], &dom, &bad_params, &mut [])
        .is_err());
    assert!(add
        .integral_and_grad_at(&[], &dom, &bad_params, &mut [])
        .is_err());
    assert!(add
        .eval_log_norm_batch(&[&[120.0, 125.0]], &dom, &bad_params, None, &mut [])
        .is_err());
    assert!(add
        .bin_integrals_and_grad(&[100.0, 125.0, 150.0], &bad_params)
        .is_err());
    assert!(add
        .eval_unnorm_and_grad(&[125.0], &bad_params, &mut [])
        .is_nan());

    // Valid sum <= 1.0 and tiny floating-point overshoot <= 1e-5 still succeed.
    assert!(add
        .eval_norm_and_grad(&[125.0], &dom, &[0.4, 0.3], &mut [])
        .is_ok());
    assert!(add
        .eval_norm_and_grad(&[125.0], &dom, &[0.5, 0.5 + 1e-9], &mut [])
        .is_ok());
}

#[test]
fn pdf06_spline1d_polynomial_out_of_range_and_periodic() {
    let xs = [110.0, 120.0, 122.0, 125.0, 127.0, 130.0, 140.0];
    let ys = [110.3, 119.6, 122.4, 124.7, 127.5, 129.8, 140.9];

    let poly = Spline1DCurve::new(&xs, &ys, "POLYNOMIAL").expect("POLYNOMIAL spline");
    for (&xk, &yk) in xs.iter().zip(&ys) {
        assert_rel_close(
            &format!("POLYNOMIAL knot {xk}"),
            poly.eval(xk),
            yk,
            1e-11,
            1e-11,
        );
    }
    // Exact RooFit 6.34 / GSL POLYNOMIAL oracle at MH = 111.0 from 08_findings_pdf.md:
    assert_rel_close(
        "POLYNOMIAL(111.0)",
        poly.eval(111.0),
        82.209_897_395_7,
        1e-9,
        1e-9,
    );

    // Analytic derivative matches central finite differences across interior points.
    for x in [111.0, 115.5, 123.4, 128.2, 136.7] {
        let (_, d) = poly.eval_and_deriv(x);
        let h = 1e-6;
        let fd = (poly.eval(x + h) - poly.eval(x - h)) / (2.0 * h);
        assert_rel_close(&format!("POLYNOMIAL'({x})"), d, fd, 1e-6, 1e-6);
    }

    // Out-of-range arguments must return NaN (and Err from try_eval_and_deriv), never extrapolate!
    for algo in [
        "CSPLINE",
        "LINEAR",
        "AKIMA",
        "PCHIP",
        "NOTAKNOT",
        "POLYNOMIAL",
    ] {
        let curve = Spline1DCurve::new(&xs, &ys, algo).unwrap();
        assert!(curve.eval(143.0).is_nan(), "{algo}: x=143 should be NaN");
        assert!(curve.eval(105.0).is_nan(), "{algo}: x=105 should be NaN");
        assert!(curve.try_eval_and_deriv(143.0).is_err());
        assert!(curve.try_eval_and_deriv(105.0).is_err());
        assert!(curve.eval(110.0).is_finite());
        assert!(curve.eval(140.0).is_finite());
    }

    // Periodic variants must error explicitly rather than silently mapping to non-periodic splines.
    assert!(Spline1DCurve::new(&xs, &ys, "CSPLINE_PERIODIC").is_err());
    assert!(Spline1DCurve::new(&xs, &ys, "AKIMA_PERIODIC").is_err());
}

#[test]
fn pdf08_landau_deep_left_tail_matches_roofit_and_asymptotic() {
    // Exact RooFit 6.34 oracle from 08_findings_pdf.md:
    // Landau(mpv = 140, sigma = 3) on [100, 150], x = 125 (lambda = -5.0).
    let landau = Pdf::Landau(Landau {
        obs_idx: 0,
        mpv: ParamRef::Param(0),
        sigma: ParamRef::Param(1),
    });
    let dom = [(100.0, 150.0)];
    let params = [140.0, 3.0];

    let mut grad = vec![0.0; 2];
    let p_m5 = landau
        .eval_norm_and_grad(&[125.0], &dom, &params, &mut grad)
        .unwrap();
    // RooFit 6.34: 2.777746548e-24 (with Z ~ 2.0628 on [100, 150])
    assert_rel_close(
        "Landau(140,3) norm at lam=-5",
        p_m5,
        2.777_746_548e-24,
        1e-6,
        0.0,
    );

    // Analytic gradient at lam = -5 matches central FD (use small h because d^3/dlam^3 scales as u0^2).
    for k in 0..2 {
        let h = 1e-6 * params[k].abs().max(1.0);
        let mut pp = params;
        let mut pm = params;
        pp[k] += h;
        pm[k] -= h;
        let vp = landau.eval_norm(&[125.0], &dom, &pp).unwrap();
        let vm = landau.eval_norm(&[125.0], &dom, &pm).unwrap();
        let fd = (vp - vm) / (2.0 * h);
        assert_rel_close(
            &format!("Landau grad[{k}] at lam=-5"),
            grad[k],
            fd,
            1e-6,
            0.0,
        );
    }

    // Deep left-tail values match exact contour integral down to f64 underflow (~lam = -7.5).
    assert_rel_close(
        "landau_pdf(-5.0)",
        landau_pdf(-5.0),
        5.729_968_270_573e-24,
        1e-9,
        0.0,
    );
    assert_rel_close(
        "landau_pdf(-6.0)",
        landau_pdf(-6.0),
        1.705_107_444_785e-64,
        1e-9,
        0.0,
    );
    assert_rel_close(
        "landau_pdf(-7.0)",
        landau_pdf(-7.0),
        4.976_677_012_644e-175,
        1e-9,
        0.0,
    );
    let (p_m75, dp_m75, cdf_m75) = landau_pdf_deriv_cdf(-7.5);
    assert!(
        p_m75 > 0.0 && p_m75.is_finite(),
        "lam=-7.5 must be > 0, got {p_m75}"
    );
    assert!(dp_m75 > 0.0 && cdf_m75 > 0.0);

    // Log-density continuity and derivative accuracy across the -7.0 contour/asymptotic seam.
    let (lp_above, dlp_above) = landau_log_pdf_and_deriv(-6.999);
    let (lp_below, dlp_below) = landau_log_pdf_and_deriv(-7.001);
    assert!(lp_above.is_finite() && lp_below.is_finite());
    let fd_seam = (lp_above - lp_below) / 0.002;
    assert_rel_close(
        "landau log_pdf seam deriv",
        0.5 * (dlp_above + dlp_below),
        fd_seam,
        1e-3,
        1e-3,
    );

    let (lp_deep, dlp_deep) = landau_log_pdf_and_deriv(-10.0);
    assert!(lp_deep.is_finite() && lp_deep < -8000.0);
    let h = 1e-6;
    let fd_deep =
        (landau_log_pdf_and_deriv(-10.0 + h).0 - landau_log_pdf_and_deriv(-10.0 - h).0) / (2.0 * h);
    assert_rel_close("landau log_pdf deriv at -10", dlp_deep, fd_deep, 1e-6, 1e-6);
}

#[test]
fn pdf12_poisson_upper_endpoint_and_protect_negative() {
    // Exact RooFit 6.34 oracle from 08_findings_pdf.md:
    // Poisson(mean = 4.5) on x in [0, 10], events {0, 1, 2.5, 4, 7, 9.5}.
    let pois = Pdf::Poisson(Poisson {
        obs_idx: 0,
        mean: ParamRef::Param(0),
        no_rounding: false,
        protect_negative: false,
    });
    let dom = [(0.0, 10.0)];
    let params = [4.5];

    let mut dz = vec![0.0; 1];
    let z = pois.integral_and_grad(&dom, &params, &mut dz).unwrap();
    assert_rel_close("RooPoisson Z on [0, 10]", z, 0.993_331_327_9, 1e-9, 1e-12);

    // Analytic dZ/dmu vs FD.
    let h = 1e-6;
    let zp = pois.integral_and_grad(&dom, &[4.5 + h], &mut []).unwrap();
    let zm = pois.integral_and_grad(&dom, &[4.5 - h], &mut []).unwrap();
    assert_rel_close(
        "RooPoisson dZ/dmu",
        dz[0],
        (zp - zm) / (2.0 * h),
        1e-7,
        1e-10,
    );

    // Normalized density at k = 4 and NLL across the 6 oracle events.
    let p4 = pois.eval_norm(&[4.0], &dom, &params).unwrap();
    assert_rel_close("RooPoisson p(4)", p4, 0.191_081_883_0, 1e-8, 1e-10);
    let events = [0.0, 1.0, 2.5, 4.0, 7.0, 9.5];
    let nll: f64 = events
        .iter()
        .map(|&xv| -pois.eval_norm(&[xv], &dom, &params).unwrap().ln())
        .sum();
    assert_rel_close("RooPoisson NLL", nll, 17.564_263_684_0, 1e-8, 1e-9);

    // Discrete sum over k = 0..=10 equals 1.0 identically.
    let sum_p: f64 = (0..=10)
        .map(|k| pois.eval_norm(&[k as f64], &dom, &params).unwrap())
        .sum();
    assert_rel_close("RooPoisson sum k=0..=10", sum_p, 1.0, 1e-12, 1e-12);

    // protect_negative aligns with RooFit's 1e-3 value.
    let pois_prot = Pdf::Poisson(Poisson {
        obs_idx: 0,
        mean: ParamRef::Param(0),
        no_rounding: false,
        protect_negative: true,
    });
    assert_rel_close(
        "RooPoisson protect_negative unnorm",
        pois_prot.eval_unnorm(&[3.0], &[-1.0]),
        1e-3,
        1e-12,
        1e-15,
    );
    let p_prot = pois_prot.eval_norm(&[3.0], &dom, &[-1.0]).unwrap();
    assert_rel_close(
        "RooPoisson protect_negative norm",
        p_prot,
        1.0 / 11.0,
        1e-12,
        1e-15,
    );
    assert!(pois.integral_and_grad(&dom, &[-1.0], &mut []).is_err());
}

#[test]
fn pdf13_cbshape_and_voigtian_negative_sigma_parity() {
    let dom = [(100.0, 150.0)];

    // 1. CrystalBall with negative sigma mirrors the tail identically to flipping alpha.
    let cb = Pdf::CrystalBall(CrystalBall {
        obs_idx: 0,
        mean: ParamRef::Param(0),
        sigma: ParamRef::Param(1),
        alpha: ParamRef::Param(2),
        n: ParamRef::Param(3),
    });
    let p_neg_sig = [125.0, -2.0, 1.5, 3.0];
    let p_neg_alp = [125.0, 2.0, -1.5, 3.0];
    for xv in [115.0, 124.0, 126.5, 132.0, 140.0] {
        let mut g = vec![0.0; 4];
        let v1 = cb
            .eval_norm_and_grad(&[xv], &dom, &p_neg_sig, &mut g)
            .unwrap();
        let v2 = cb.eval_norm(&[xv], &dom, &p_neg_alp).unwrap();
        assert_rel_close(
            &format!("CB(-sigma) vs CB(-alpha) x={xv}"),
            v1,
            v2,
            1e-12,
            1e-14,
        );
        for k in 0..4 {
            let h = 1e-6 * p_neg_sig[k].abs().max(1.0);
            let mut pp = p_neg_sig;
            let mut pm = p_neg_sig;
            pp[k] += h;
            pm[k] -= h;
            let fd = (cb.eval_norm(&[xv], &dom, &pp).unwrap()
                - cb.eval_norm(&[xv], &dom, &pm).unwrap())
                / (2.0 * h);
            assert_rel_close(
                &format!("CB(-sigma) grad[{k}] x={xv}"),
                g[k],
                fd,
                1e-5,
                1e-8,
            );
        }
    }

    // 2. Voigtian with negative sigma uses |sigma| with exact flipped chain-rule sign.
    let voigt = Pdf::Voigtian(Voigtian {
        obs_idx: 0,
        mean: ParamRef::Param(0),
        width: ParamRef::Param(1),
        sigma: ParamRef::Param(2),
    });
    let vp_neg = [125.0, 2.5, -1.5];
    let vp_pos = [125.0, 2.5, 1.5];
    for xv in [118.0, 125.0, 131.0] {
        let mut g = vec![0.0; 3];
        let v1 = voigt
            .eval_norm_and_grad(&[xv], &dom, &vp_neg, &mut g)
            .unwrap();
        let v2 = voigt.eval_norm(&[xv], &dom, &vp_pos).unwrap();
        assert_rel_close(
            &format!("Voigt(-sigma) vs Voigt(+sigma) x={xv}"),
            v1,
            v2,
            1e-12,
            1e-14,
        );
        for k in 0..3 {
            let h = 1e-6 * vp_neg[k].abs().max(1.0);
            let mut pp = vp_neg;
            let mut pm = vp_neg;
            pp[k] += h;
            pm[k] -= h;
            let fd = (voigt.eval_norm(&[xv], &dom, &pp).unwrap()
                - voigt.eval_norm(&[xv], &dom, &pm).unwrap())
                / (2.0 * h);
            assert_rel_close(
                &format!("Voigt(-sigma) grad[{k}] x={xv}"),
                g[k],
                fd,
                1e-5,
                1e-8,
            );
        }
    }
}

#[test]
fn pdf15_parametric_shape_bin_propagates_inner_integral_err() {
    let inner = Pdf::Gaussian(Gaussian {
        obs_idx: 0,
        mean: ParamRef::Const(125.0),
        sigma: ParamRef::Param(0),
    });
    let psb = ParametricShapeBinPdf {
        pdf: Box::new(inner),
        bin_edges: vec![100.0, 120.0, 140.0, 160.0],
    };
    let bad_params = [0.0]; // sigma = 0 -> Gaussian integral returns Err
    assert!(psb
        .try_eval_unnorm_and_grad(&[125.0], &bad_params, &mut [])
        .is_err());
    assert!(psb
        .eval_unnorm_and_grad(&[125.0], &bad_params, &mut [])
        .is_nan());
    // Both full-range and sub-range normalized evaluation propagate Err cleanly.
    assert!(psb
        .eval_norm_and_grad(&[125.0], &[(100.0, 160.0)], &bad_params, &mut [])
        .is_err());
    assert!(psb
        .eval_norm_and_grad(&[125.0], &[(110.0, 150.0)], &bad_params, &mut [])
        .is_err());
}

#[test]
fn pdf16_generic_pdf_typed_quad_error_no_loose_relaxation() {
    // High-frequency oscillatory integrand exceeds subinterval limit -> typed QuadError.
    let err = adaptive_integrate_vec_typed(
        0.0,
        1.0,
        0,
        QuadConfig {
            rtol: 1e-10,
            atol: 0.0,
            max_depth: 12,
        },
        &[],
        |x, _| 1.0 + 0.9 * (200_000.0 * x).sin(),
    )
    .expect_err("oscillatory integrand must exceed subinterval limit");
    assert!(
        matches!(err, QuadError::SubintervalLimitExceeded { .. }),
        "expected QuadError::SubintervalLimitExceeded, got {err:?}"
    );

    // GenericPdf must fail cleanly rather than silently accepting rtol = 1e-4.
    let gen =
        GenericPdf::from_str("1.0 + 0.9 * sin(200000.0 * @0)", vec![GenericArg::Obs(0)]).unwrap();
    let res = gen.integral_and_grad_at(&[], &[(0.0, 1.0)], &[], &mut []);
    let msg = res.expect_err("GenericPdf must refuse loose rtol > 1e-8");
    assert!(
        msg.contains("1e-8"),
        "expected strict tolerance error message, got: {msg}"
    );
}

#[test]
fn pdf20_overlapping_prod_pdf_sampling_matches_normalized_likelihood() {
    // Component 0: sharp Gaussian(125, 0.5) has unnormalized integral ~ 1.253.
    // Component 1: nearly flat Exp(-0.001) on [100, 150] has unnormalized integral ~ 44.3!
    // Equal normalized weights (0.5 / 0.5) differ by 35x from raw unnormalized mixing!
    let add = Pdf::Add(AddPdf {
        pdfs: vec![
            Pdf::Gaussian(Gaussian {
                obs_idx: 0,
                mean: ParamRef::Const(125.0),
                sigma: ParamRef::Const(0.5),
            }),
            Pdf::Exponential(Exponential {
                obs_idx: 0,
                lambda: ParamRef::Const(-0.001),
            }),
        ],
        coeffs: vec![ParamRef::Const(0.5)],
        mode: AddMode::Fractions { recursive: false },
    });
    let broad = Pdf::Gaussian(Gaussian {
        obs_idx: 0,
        mean: ParamRef::Const(125.0),
        sigma: ParamRef::Const(20.0),
    });
    let prod = Pdf::Prod(ProdPdf {
        factors: vec![
            ProdFactor {
                pdf: add,
                conditional_obs: None,
            },
            ProdFactor {
                pdf: broad,
                conditional_obs: None,
            },
        ],
    });
    let dom = [(100.0, 150.0)];

    // Compute exact probability mass inside [123.5, 126.5] under the normalized likelihood on [100, 150].
    let (expected_frac, _) =
        adaptive_integrate_vec(123.5, 126.5, 0, QuadConfig::default(), &[125.0], |xv, _| {
            prod.eval_norm(&[xv], &dom, &[]).unwrap()
        })
        .unwrap();
    assert!(
        expected_frac > 0.45 && expected_frac < 0.95,
        "expected normalized peak mass in (0.45, 0.95) (got {expected_frac:.4})"
    );

    let mut rng = Rng::new(20261209);
    let draws = prod.sample(&dom, &[], 8_000, &mut rng).unwrap();
    let in_peak = draws[0]
        .iter()
        .filter(|&&x| (123.5..=126.5).contains(&x))
        .count();
    let emp_frac = in_peak as f64 / 8_000.0;
    let se = (expected_frac * (1.0 - expected_frac) / 8_000.0).sqrt();
    assert!(
        (emp_frac - expected_frac).abs() < 4.0 * se,
        "overlapping ProdPdf sample peak fraction {emp_frac:.4} disagrees with normalized likelihood {expected_frac:.4} (se={se:.4})"
    );
}

#[test]
fn par01_unbinned_out_of_range_events_filtered_with_warning() {
    // Generate 400 clean events on [100, 180] from Exp(-0.025).
    let mut rng = Rng::new(12345);
    let exp_pdf = Pdf::Exponential(Exponential {
        obs_idx: 0,
        lambda: ParamRef::Const(-0.025),
    });
    let in_range = exp_pdf
        .sample(&[(100.0, 180.0)], &[], 400, &mut rng)
        .unwrap()[0]
        .clone();

    let build_model = |events: Vec<f64>| -> ParametricModel {
        let mut m = ParametricModel::new();
        let i_nb = m.add_poi("nbkg", 400.0, (1.0, 5000.0)).unwrap();
        let i_lam = m.add_param("lam", -0.02, (-0.2, -1e-4)).unwrap();
        let pdf = Pdf::Exponential(Exponential {
            obs_idx: 0,
            lambda: ParamRef::Param(i_lam),
        });
        let ds = UnbinnedDataset::from_1d("x", events).unwrap();
        m.add_channel(ParametricChannel::Unbinned {
            name: "sr".into(),
            observables: vec!["x".into()],
            domain: vec![(100.0, 180.0)],
            components: vec![ParamComponent {
                name: "bkg".into(),
                pdf,
                yield_ref: ParamRef::Param(i_nb),
                is_signal: false,
            }],
            data: ds,
            masked: false,
            extended: true,
        })
        .unwrap();
        m
    };

    let m_clean = build_model(in_range.clone());
    let fit_clean = fit_parametric(&m_clean, &[], None, &quiet).unwrap();
    assert!(fit_clean.converged);
    assert!(fit_clean.warnings.is_empty());

    // Add 100 events outside [100, 180]: 60 in [185, 220] and 40 in [60, 95].
    let mut polluted = in_range.clone();
    for k in 0..60 {
        polluted.push(185.0 + 0.5 * k as f64);
    }
    for k in 0..40 {
        polluted.push(60.0 + 0.8 * k as f64);
    }

    // Path 1: via add_channel -> filtered immediately + warning recorded.
    let m_filtered = build_model(polluted.clone());
    assert_eq!(m_filtered.warnings.len(), 1);
    assert!(m_filtered.warnings[0].contains("100"));
    let fit_filtered = fit_parametric(&m_filtered, &[], None, &quiet).unwrap();
    assert!(fit_filtered.converged);
    assert!(!fit_filtered.warnings.is_empty());
    assert_rel_close(
        "PAR-01 add_channel nll",
        fit_filtered.nll,
        fit_clean.nll,
        1e-12,
        1e-12,
    );
    assert_rel_close(
        "PAR-01 add_channel nbkg",
        fit_filtered.values[0],
        fit_clean.values[0],
        1e-12,
        1e-12,
    );
    assert_rel_close(
        "PAR-01 add_channel lam",
        fit_filtered.values[1],
        fit_clean.values[1],
        1e-12,
        1e-12,
    );

    // Path 2: direct mutation bypassing add_channel -> evaluator still ignores out-of-range events!
    let mut m_direct = m_clean.clone();
    if let ParametricChannel::Unbinned { data, .. } = &mut m_direct.channels[0] {
        *data = UnbinnedDataset::from_1d("x", polluted).unwrap();
    }
    let fit_direct = fit_parametric(&m_direct, &[], None, &quiet).unwrap();
    assert!(fit_direct.converged);
    assert!(
        fit_direct.warnings.iter().any(|w| w.contains("100")),
        "expected out-of-range warning on direct channel mutation, got: {:?}",
        fit_direct.warnings
    );
    assert_rel_close(
        "PAR-01 direct nll",
        fit_direct.nll,
        fit_clean.nll,
        1e-12,
        1e-12,
    );
    assert_rel_close(
        "PAR-01 direct lam",
        fit_direct.values[1],
        fit_clean.values[1],
        1e-10,
        1e-10,
    );
}

#[test]
fn par11_par12_bound_sliced_covariance_neg_var_and_asymptotic_error() {
    // 2-parameter Gaussian+Exp model where `lam` is forced onto its upper bound (-0.0001)
    // while `nbkg` floats in the interior (strongly correlated with `lam` if `lam` weren't held!).
    let mut rng = Rng::new(777);
    let flat_pdf = Pdf::Exponential(Exponential {
        obs_idx: 0,
        lambda: ParamRef::Const(0.01), // rising spectrum -> pulls lam up to bound -0.0001!
    });
    let xs = flat_pdf
        .sample(&[(100.0, 180.0)], &[], 400, &mut rng)
        .unwrap()[0]
        .clone();
    let weights: Vec<f64> = (0..400)
        .map(|i| if i % 2 == 0 { 0.5 } else { 2.5 })
        .collect();

    let build = |weighted: bool| -> ParametricModel {
        let mut m = ParametricModel::new();
        let i_nb = m.add_poi("nbkg", 400.0, (1.0, 5000.0)).unwrap();
        let i_lam = m.add_param("lam", -0.01, (-0.2, -0.0001)).unwrap();
        let pdf = Pdf::Exponential(Exponential {
            obs_idx: 0,
            lambda: ParamRef::Param(i_lam),
        });
        let ds = UnbinnedDataset::from_1d("x", xs.clone()).unwrap();
        let ds = if weighted {
            ds.with_weights(weights.clone()).unwrap()
        } else {
            ds
        };
        m.add_channel(ParametricChannel::Unbinned {
            name: "sr".into(),
            observables: vec!["x".into()],
            domain: vec![(100.0, 180.0)],
            components: vec![ParamComponent {
                name: "bkg".into(),
                pdf,
                yield_ref: ParamRef::Param(i_nb),
                is_signal: false,
            }],
            data: ds,
            masked: false,
            extended: true,
        })
        .unwrap();
        m
    };

    // 1. Unweighted bound-sliced covariance matches explicitly fixing `lam` at its bound.
    let m_unw = build(false);
    let fit_bound = fit_parametric(&m_unw, &[], None, &quiet).unwrap();
    assert!(fit_bound.converged);
    assert!(
        fit_bound.at_bound.contains(&"lam".to_string()),
        "expected lam at upper bound, got at_bound={:?}",
        fit_bound.at_bound
    );
    assert_eq!(fit_bound.errors[1], 0.0, "held parameter error must be 0.0");
    assert_eq!(fit_bound.covariance[(1, 1)], 0.0);
    assert_eq!(fit_bound.covariance[(0, 1)], 0.0);
    assert_eq!(fit_bound.covariance[(1, 0)], 0.0);

    let fit_fixed = fit_parametric(&m_unw, &[("lam".into(), -0.0001)], None, &quiet).unwrap();
    assert_rel_close(
        "PAR-11 active-free error matches fixed-bound error",
        fit_bound.errors[0],
        fit_fixed.errors[0],
        1e-8,
        1e-10,
    );

    // 2. Weighted dataset: naive fit emits warning; asymptotic_error and sumw2_error both work
    //    with bound-sliced matrices and emit no uncorrected-weight warning!
    let m_w = build(true);
    let fit_naive = fit_parametric(&m_w, &[], None, &quiet).unwrap();
    assert!(
        fit_naive.warnings.iter().any(|w| w.contains("--sumw2")),
        "expected uncorrected weighted-fit warning, got: {:?}",
        fit_naive.warnings
    );

    let fit_asymp = fit_parametric_with(
        &m_w,
        &[],
        None,
        &ParametricFitOptions {
            asymptotic_error: true,
            ..ParametricFitOptions::default()
        },
        &quiet,
    )
    .unwrap();
    assert!(fit_asymp.converged);
    assert!(
        !fit_asymp.warnings.iter().any(|w| w.contains("--sumw2")),
        "asymptotic_error should not emit uncorrected-weight warning: {:?}",
        fit_asymp.warnings
    );
    assert_eq!(fit_asymp.errors[1], 0.0);
    // Exact compound-Poisson variance for total yield nbkg: Var(nbkg) == sum(w_e^2)!
    let sum_w2: f64 = weights.iter().map(|w| w * w).sum();
    assert_rel_close(
        "PAR-12 asymptotic_error Var(nbkg) == sum(w^2)",
        fit_asymp.covariance[(0, 0)],
        sum_w2,
        1e-6,
        1e-6,
    );

    let fit_sw2 = fit_parametric_with(
        &m_w,
        &[],
        None,
        &ParametricFitOptions {
            sumw2_error: true,
            ..ParametricFitOptions::default()
        },
        &quiet,
    )
    .unwrap();
    assert!(fit_sw2.converged);
    assert_eq!(fit_sw2.errors[1], 0.0);
    assert_rel_close(
        "PAR-11/12 sumw2_error Var(nbkg) == sum(w^2)",
        fit_sw2.covariance[(0, 0)],
        sum_w2,
        1e-6,
        1e-6,
    );

    // 3. Negative diagonal variance (ARCH-05 / PAR-11): symmetric Breit-Wigner at its exact
    //    stationary local maximum mu = 125 for data {115, 135} with width = 2 has gradient = 0
    //    and negative curvature H < 0 -> must report NaN error + warning, NEVER clamp to 0.0!
    let mut m_saddle = ParametricModel::new();
    let i_mu = m_saddle.add_poi("mu", 125.0, (110.0, 140.0)).unwrap();
    let bw = Pdf::BreitWigner(hep_combine::pdfs::BreitWigner {
        obs_idx: 0,
        mean: ParamRef::Param(i_mu),
        width: ParamRef::Const(2.0),
    });
    m_saddle
        .add_channel(ParametricChannel::Unbinned {
            name: "bw".into(),
            observables: vec!["x".into()],
            domain: vec![(100.0, 150.0)],
            components: vec![ParamComponent {
                name: "sig".into(),
                pdf: bw,
                yield_ref: ParamRef::Const(2.0),
                is_signal: true,
            }],
            data: UnbinnedDataset::from_1d("x", vec![115.0, 135.0]).unwrap(),
            masked: false,
            extended: false,
        })
        .unwrap();
    let fit_saddle = fit_parametric_with(
        &m_saddle,
        &[],
        None,
        &ParametricFitOptions {
            max_newton: 0,
            compute_covariance: true,
            ..ParametricFitOptions::default()
        },
        &quiet,
    )
    .unwrap();
    assert!(!fit_saddle.converged);
    assert!(
        fit_saddle.covariance[(0, 0)] < 0.0,
        "expected negative diagonal variance at saddle, got {}",
        fit_saddle.covariance[(0, 0)]
    );
    assert!(
        fit_saddle.errors[0].is_nan(),
        "PAR-11: negative variance must produce NaN error, never 0.0; got {}",
        fit_saddle.errors[0]
    );
    assert!(
        fit_saddle
            .warnings
            .iter()
            .any(|w| w.contains("negative diagonal variance")),
        "expected negative diagonal variance warning, got: {:?}",
        fit_saddle.warnings
    );
}

#[test]
fn par15_weighted_toys_and_formula_constraint_gobs() {
    // 1. Formula constraint global observables fluctuate in frequentist toys & zero-grad in Asimov.
    let mut m = ParametricModel::new();
    let i_nb = m.add_poi("nbkg", 200.0, (1.0, 2000.0)).unwrap();
    let i_a = m.add_param("a", 0.5, (-5.0, 5.0)).unwrap();
    let i_b = m.add_param("b", -0.2, (-5.0, 5.0)).unwrap();
    let fc_expr = hep_combine::formula::parse("@0 + @1").unwrap();
    m.add_formula_constraint("a_plus_b", fc_expr, vec![i_a, i_b], 0.4)
        .unwrap();

    let ds = UnbinnedDataset::from_1d("x", vec![110.0, 120.0, 130.0, 140.0])
        .unwrap()
        .with_weights(vec![0.5, 1.5, 2.0, 0.8])
        .unwrap();
    let pdf = Pdf::Exponential(Exponential {
        obs_idx: 0,
        lambda: ParamRef::Const(-0.02),
    });
    m.add_channel(ParametricChannel::Unbinned {
        name: "sr".into(),
        observables: vec!["x".into()],
        domain: vec![(100.0, 150.0)],
        components: vec![ParamComponent {
            name: "bkg".into(),
            pdf,
            yield_ref: ParamRef::Param(i_nb),
            is_signal: false,
        }],
        data: ds,
        masked: false,
        extended: true,
    })
    .unwrap();

    // Asimov sets formula_constraint_gobs[0] = a + b = 0.3 so gradient at truth is 0.
    let truth = [200.0, 0.5, -0.2];
    let asimov = generate_asimov_parametric_at(&m, &truth).unwrap();
    assert_rel_close(
        "PAR-15 Asimov fc gobs",
        asimov.formula_constraint_gobs[0],
        0.3,
        1e-12,
        1e-12,
    );
    let (_, gr_a) = asimov.nll_and_grad(&truth);
    assert!(gr_a[i_a].abs() < 1e-10 && gr_a[i_b].abs() < 1e-10);

    // Frequentist toys fluctuate formula_constraint_gobs ~ N(0.3, 0.4^2) AND preserve weighted toys!
    let mut rng = Rng::new(2026);
    let n_toys = 200usize;
    let mut gobs_draws = Vec::with_capacity(n_toys);
    let mut sumw_draws = Vec::with_capacity(n_toys);
    for _ in 0..n_toys {
        let toy = generate_toy_parametric(&m, &truth, &mut rng).unwrap();
        gobs_draws.push(toy.formula_constraint_gobs[0]);
        if let ParametricChannel::Unbinned { data, .. } = &toy.channels[0] {
            assert!(
                data.weights.is_some(),
                "weighted prototype channel must produce weighted toys"
            );
            sumw_draws.push(data.sum_weights);
        }
    }
    let g_mean = gobs_draws.iter().sum::<f64>() / n_toys as f64;
    let g_sd =
        (gobs_draws.iter().map(|v| (v - g_mean).powi(2)).sum::<f64>() / (n_toys - 1) as f64).sqrt();
    assert!((g_mean - 0.3).abs() < 0.12, "fc gobs mean {g_mean} vs 0.3");
    assert!((g_sd - 0.4).abs() < 0.10, "fc gobs sd {g_sd} vs 0.4");

    let w_mean = sumw_draws.iter().sum::<f64>() / n_toys as f64;
    assert!(
        (w_mean - 200.0).abs() < 15.0,
        "weighted toy mean sum_w {w_mean} vs 200.0"
    );

    // Non-positive weights must return an explicit Err rather than silently dropping weights.
    let mut m_neg = m.clone();
    if let ParametricChannel::Unbinned { data, .. } = &mut m_neg.channels[0] {
        *data = UnbinnedDataset::from_1d("x", vec![110.0, 120.0])
            .unwrap()
            .with_weights(vec![1.0, -0.5])
            .unwrap();
    }
    assert!(generate_toy_parametric(&m_neg, &truth, &mut rng).is_err());

    // Weighted BinnedParametric toys preserve sumw2 scale.
    let mut mb = ParametricModel::new();
    let i_nb2 = mb.add_poi("nbkg", 100.0, (1.0, 2000.0)).unwrap();
    let edges = vec![100.0, 125.0, 150.0];
    let bdata = BinnedParametricData::new("x", edges.clone(), vec![60.0, 40.0])
        .unwrap()
        .with_sumw2(vec![120.0, 80.0]) // alpha = 2.0 per bin
        .unwrap();
    mb.add_channel(ParametricChannel::BinnedParametric {
        name: "sr".into(),
        observable: "x".into(),
        bin_edges: edges,
        components: vec![ParamComponent {
            name: "bkg".into(),
            pdf: Pdf::Exponential(Exponential {
                obs_idx: 0,
                lambda: ParamRef::Const(-0.02),
            }),
            yield_ref: ParamRef::Param(i_nb2),
            is_signal: false,
        }],
        data: bdata,
        masked: false,
    })
    .unwrap();
    let btoy = generate_toy_parametric(&mb, &[100.0], &mut rng).unwrap();
    if let ParametricChannel::BinnedParametric { data, .. } = &btoy.channels[0] {
        let s2 = data
            .sumw2
            .as_ref()
            .expect("weighted binned toy must carry sumw2");
        for (c, s) in data.counts.iter().zip(s2) {
            if *c > 0.0 {
                assert_rel_close(
                    "binned toy sumw2 / count == alpha (2.0)",
                    s / c,
                    2.0,
                    1e-12,
                    1e-12,
                );
            }
        }
    }
}

fn build_two_cand_discrete_model() -> DiscreteModel {
    let mut rng = Rng::new(4242);
    let sig_pdf = Pdf::Gaussian(Gaussian {
        obs_idx: 0,
        mean: ParamRef::Const(125.0),
        sigma: ParamRef::Const(2.0),
    });
    let true_bkg = Pdf::Exponential(Exponential {
        obs_idx: 0,
        lambda: ParamRef::Const(-0.03),
    });
    let dom = [(100.0, 160.0)];
    let mut xs = sig_pdf.sample(&dom, &[], 30, &mut rng).unwrap()[0].clone();
    xs.extend_from_slice(&true_bkg.sample(&dom, &[], 600, &mut rng).unwrap()[0]);

    let mut base = ParametricModel::new();
    let i_r = base.add_poi("r", 1.0, (-5.0, 10.0)).unwrap();
    let i_nb = base.add_param("nbkg", 600.0, (50.0, 5000.0)).unwrap();
    let i_lam = base.add_param("lam", -0.03, (-0.3, -1e-4)).unwrap();
    let i_alp = base.add_param("alp", -4.0, (-15.0, -0.1)).unwrap();
    let i_b1 = base.add_param("b1", 0.5, (1e-4, 10.0)).unwrap();
    let i_b2 = base.add_param("b2", 0.25, (1e-4, 10.0)).unwrap();

    let exp_pdf = Pdf::Exponential(Exponential {
        obs_idx: 0,
        lambda: ParamRef::Param(i_lam),
    });
    let pow_pdf = Pdf::PowerLaw(PowerLaw {
        obs_idx: 0,
        alpha: ParamRef::Param(i_alp),
    });
    let bern2_pdf = Pdf::Bernstein(Bernstein {
        obs_idx: 0,
        x_min: 100.0,
        x_max: 160.0,
        coeffs: vec![
            ParamRef::Const(1.0),
            ParamRef::Param(i_b1),
            ParamRef::Param(i_b2),
        ],
        squared_coeffs: false,
    });

    base.add_channel(ParametricChannel::Unbinned {
        name: "cat0".into(),
        observables: vec!["m".into()],
        domain: vec![(100.0, 160.0)],
        components: vec![
            ParamComponent {
                name: "sig".into(),
                pdf: sig_pdf,
                yield_ref: ParamRef::from_expr_str("30.0 * @0", vec![i_r]).unwrap(),
                is_signal: true,
            },
            ParamComponent {
                name: "bkg".into(),
                pdf: exp_pdf.clone(),
                yield_ref: ParamRef::Param(i_nb),
                is_signal: false,
            },
        ],
        data: UnbinnedDataset::from_1d("m", xs).unwrap(),
        masked: false,
        extended: true,
    })
    .unwrap();

    let slot = DiscreteSlot::new(
        "pdfindex",
        0,
        1,
        vec![
            DiscreteCandidate::new("bkg_exp", exp_pdf),
            DiscreteCandidate::new("bkg_pow", pow_pdf),
            DiscreteCandidate::new("bkg_bern2", bern2_pdf),
        ],
    );
    DiscreteModel::new(base, vec![slot]).unwrap()
}

#[test]
fn par05_par06_par07_par10_par17_discrete_correctness() {
    let dm = build_two_cand_discrete_model();

    // PAR-17: Construction-time n_params freeze across later constant-mask mutations.
    let pen_bern_before = dm.penalty(&[2]).unwrap();
    assert_rel_close(
        "PAR-17 bern2 initial penalty",
        pen_bern_before,
        1.0,
        1e-12,
        1e-12,
    );
    let mut dm_const = dm.clone();
    let i_b1 = dm_const.base.index("b1").unwrap();
    dm_const.base.constant.push(i_b1);
    let pen_bern_after = dm_const.penalty(&[2]).unwrap();
    assert_rel_close(
        "PAR-17 frozen n_params must not change after constant mutation",
        pen_bern_after,
        pen_bern_before,
        1e-12,
        1e-12,
    );

    // PAR-10: Single-slot BranchAndBound emits explicit fallback warning (never silent).
    let bnb_1slot = fit_discrete(&dm, &[], EnvelopeStrategy::BranchAndBound, &quiet).unwrap();
    assert_eq!(bnb_1slot.resolved_strategy, EnvelopeStrategy::Exhaustive);
    assert!(
        bnb_1slot
            .warnings
            .iter()
            .any(|w| w.contains("BranchAndBound") && w.contains("Exhaustive")),
        "expected explicit single-slot BnB fallback warning, got: {:?}",
        bnb_1slot.warnings
    );

    // PAR-07: bma_delta_2nll anchors to 0.0 at the minimum FE(mu) across the scan!
    let grid: Vec<f64> = (-5..=15).map(|i| 0.2 * i as f64).collect();
    let scan =
        profile_envelope_1d(&dm, "r", &grid, &[], EnvelopeStrategy::Exhaustive, &quiet).unwrap();
    let min_bma = scan
        .points
        .iter()
        .map(|p| p.bma_delta_2nll)
        .fold(f64::INFINITY, f64::min);
    assert!(
        min_bma.abs() <= 1e-12,
        "PAR-07: bma_delta_2nll minimum across scan must reach 0.0, got {min_bma}"
    );

    // PAR-05 & PAR-06: True envelope interval pull/coverage, median_pull_se, 3-state verdict & warnings.
    let cfg = BiasStudyConfig::default()
        .with_truth_combos(vec![vec![0]])
        .with_fit_fixed_combos(true)
        .with_injected_signals(vec![1.0])
        .with_n_toys(16)
        .with_seed(20261209)
        .with_strategy(EnvelopeStrategy::Exhaustive)
        .with_pull_threshold(0.14);
    let study = run_bias_study(&dm, &cfg, &quiet).unwrap();
    let env = study
        .cells
        .iter()
        .find(|c| c.fit_label == "envelope")
        .expect("envelope cell");
    assert!(
        env.n_converged >= 14,
        "low convergence: {}/16",
        env.n_converged
    );
    let expected_se = 1.253_314_137_315_500_1 * env.pull_width / (env.n_converged as f64).sqrt();
    assert_rel_close(
        "PAR-06 median_pull_se",
        env.median_pull_se,
        expected_se,
        1e-12,
        1e-12,
    );
    // True envelope coverage should be well-behaved around 68% (not under-covering from a 0.5 bug)
    // and distinct from the naive symmetric winner-Hesse coverage / median pull.
    assert!(
        (0.45..=0.95).contains(&env.coverage_68),
        "PAR-05: unexpected envelope 68% coverage {:.3}",
        env.coverage_68
    );
    assert!(
        (env.median_pull - env.hesse_median_pull).abs() > 1e-4
            || (env.coverage_68 - env.hesse_coverage_68).abs() > 1e-4,
        "PAR-05: envelope pull/coverage should use true envelope interval rather than identical winner Hesse values (env med={:.5}, hesse med={:.5})",
        env.median_pull,
        env.hesse_median_pull
    );
    // With 16 toys, SE ~ 0.31 >> 0.14 / 3, so study must emit low-statistics warning.
    assert!(
        !study.warnings.is_empty(),
        "PAR-06: expected low-toy-count warning at n_toys=16"
    );
    // Verify verdict matches threshold + 2*SE rule (`REV-27`: Inconclusive -> passed = false).
    if env.median_pull.abs() < 0.14 {
        assert_eq!(env.verdict, BiasVerdict::Pass);
        assert!(!env.statistically_significant_bias);
        assert!(env.passed);
    } else if env.median_pull.abs() <= 0.14 + 2.0 * env.median_pull_se {
        assert_eq!(env.verdict, BiasVerdict::Inconclusive);
        assert!(!env.statistically_significant_bias);
        assert!(!env.passed);
    } else {
        assert_eq!(env.verdict, BiasVerdict::Fail);
        assert!(env.statistically_significant_bias);
        assert!(!env.passed);
    }
    let jv: serde_json::Value = serde_json::from_str(&study.to_json()).unwrap();
    assert!(jv["cells"][0]["median_pull_se"].is_number());
    assert!(jv["cells"][0]["verdict"].is_string());
    assert!(jv["cells"][0]["hesse_coverage_68"].is_number());
    assert!(!jv["warnings"].as_array().unwrap().is_empty());
}
