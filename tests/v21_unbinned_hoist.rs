//! v2.1 PROP-04 regression and verification suite:
//! - Sound `ParamRef::uses_obs()` across all variants (especially conditional `PdfIntegralRatio`)
//! - Compound non-observable `ParamRef` hoisting in `PreparedPdf` (with `!need_grad` skip & non-finite fallback)
//! - Zero-allocation `Expr::eval_grad_into` & `ExprScratch` wiring into `MixedExpr` / `GenericPdf`
//! - Deterministic unbinned parallel chunking bit-reproducibility across Rayon thread counts

use std::sync::Arc;

use hep_combine::formula::{parse as parse_expr, ExprScratch};
use hep_combine::parametric::{
    ParamComponent, ParametricChannel, ParametricModel, UnbinnedDataset,
};
use hep_combine::pdfs::{
    AddMode, AddPdf, Bernstein, CrystalBall, Exponential, FastVerticalInterpHist2DPdf, FftConvPdf,
    Gaussian, GenericArg, GenericPdf, HorizontalMorphTable, ParamRef, Pdf, PreparedScratch,
    ProdFactor, ProdPdf, Spline1DCurve, SumTwoExpPdf, VarBinding, VerticalMorphBin,
};

fn assert_close(label: &str, got: f64, expected: f64, atol: f64, rtol: f64) {
    assert!(
        got.is_finite() && expected.is_finite(),
        "{label}: non-finite values got={got}, expected={expected}"
    );
    let diff = (got - expected).abs();
    let tol = atol.max(rtol * expected.abs());
    assert!(
        diff <= tol,
        "{label}: got={got:.15e}, expected={expected:.15e}, diff={diff:.3e} > tol={tol:.3e}"
    );
}

fn lcg_events(n: usize) -> Vec<f64> {
    let mut s: u64 = 0x9E37_79B9_7F4A_7C15;
    let mut u = || {
        s = s
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        ((s >> 11) as f64 + 0.5) / ((1u64 << 53) as f64)
    };
    let lam = 0.025_f64;
    let (a, b) = ((-lam * 100.0).exp(), (-lam * 180.0).exp());
    let mut xs = Vec::with_capacity(n);
    for i in 0..n {
        let x = if i % 10 == 0 {
            125.0 + 1.5 * (-2.0 * u().ln()).sqrt() * (2.0 * std::f64::consts::PI * u()).cos()
        } else {
            -((a - u() * (a - b)).ln()) / lam
        };
        xs.push(x.clamp(100.001, 179.999));
    }
    xs
}

// ============================================================================
// 1. Expr::eval_grad_into parity vs Expr::eval_grad and central finite differences
// ============================================================================

#[test]
fn expr_eval_grad_into_parity_and_large_arity() {
    let mut scratch = ExprScratch::new();
    let cases: &[(&str, &[f64])] = &[
        ("@0 + @1 * (1.0 + 0.1 * @2)", &[125.0, 1.5, 0.3]),
        ("exp(-0.5 * ((@0 - @1) / @2)^2)", &[126.2, 125.1, 1.8]),
        (
            "sin(@0) * cos(@1) + pow(@2 + 2.0, @3) + atan2(@1, @2 + 1.0)",
            &[0.4, 0.9, 1.2, 1.7],
        ),
        (
            "@0 > 0.5 ? log(@1 + 2.0) + sqrt(@2 + 1.0) : tanh(@0) * @1 - @2",
            &[0.8, 1.5, 0.6],
        ),
        (
            "@0 > 0.5 ? log(@1 + 2.0) + sqrt(@2 + 1.0) : tanh(@0) * @1 - @2",
            &[0.2, 1.5, 0.6],
        ),
        (
            "min(@0 * 2.0, @1 + @2) + max(@0, @2 * 3.0)",
            &[0.7, 0.9, 0.4],
        ),
    ];

    for &(src, args) in cases {
        let e = parse_expr(src).unwrap();
        let (v_ref, g_ref) = e.eval_grad(args);
        let mut out = vec![-1234.5; args.len()];
        let v_into = e.eval_grad_into(args, &mut scratch, &mut out);
        assert_eq!(v_into.to_bits(), v_ref.to_bits(), "{src}: value mismatch");
        for k in 0..args.len() {
            assert_eq!(
                out[k].to_bits(),
                g_ref[k].to_bits(),
                "{src}: arg {k} eval_grad_into vs eval_grad mismatch"
            );
            let h = 1e-6;
            let mut up = args.to_vec();
            let mut dn = args.to_vec();
            up[k] += h;
            dn[k] -= h;
            let fd = (e.eval_value(&up) - e.eval_value(&dn)) / (2.0 * h);
            assert_close(&format!("{src} FD arg {k}"), out[k], fd, 1e-7, 1e-7);
        }
    }

    // >16 arguments to test heap fallback path cleanly.
    let n_big = 20usize;
    let terms: Vec<String> = (0..n_big)
        .map(|k| format!("({:.2} * @{k} + 0.05 * @{k} * @{k})", 1.0 + 0.1 * k as f64))
        .collect();
    let big_src = terms.join(" + ");
    let big_expr = parse_expr(&big_src).unwrap();
    let big_args: Vec<f64> = (0..n_big).map(|k| 0.2 + 0.07 * k as f64).collect();
    let (v_ref, g_ref) = big_expr.eval_grad(&big_args);
    let mut big_out = vec![0.0; n_big];
    let v_into = big_expr.eval_grad_into(&big_args, &mut scratch, &mut big_out);
    assert_eq!(v_into.to_bits(), v_ref.to_bits());
    for k in 0..n_big {
        assert_eq!(big_out[k].to_bits(), g_ref[k].to_bits());
    }
}

// ============================================================================
// 2. Gradient parity (< 1e-12) for hoisted formula-derived ParamRefs
// ============================================================================

#[test]
fn hoisted_formula_derived_paramrefs_gradient_parity() {
    // Parameters: [MH, dm, s0, unc, lam, a_cb, n_cb, c0, c1, nsig, nbkg]
    let params = [
        125.2, 0.35, 1.55, -0.4, -0.028, 1.4, 3.2, 0.6, 0.4, 200.0, 1800.0,
    ];
    let n_params = params.len();
    let domain = [(100.0, 180.0)];

    // Derived Exprs including duplicate param index binding (@0 + 0.5 * @1 with [0, 0]).
    let mean_ref = ParamRef::from_expr_str("@0 + @1", vec![0, 1]).unwrap();
    let sigma_ref = ParamRef::from_expr_str("@0 * (1.0 + 0.1 * @1)", vec![2, 3]).unwrap();
    let dup_mean_ref = ParamRef::from_expr_str("0.5 * @0 + 0.5 * @1 + @2", vec![0, 0, 1]).unwrap();
    let spline = Spline1DCurve::new(&[120.0, 125.0, 130.0], &[1.3, 1.5, 1.9], "CSPLINE").unwrap();
    let spline_sigma = ParamRef::Spline1D(Box::new(spline), Box::new(mean_ref.clone()));
    let comp_lam = ParamRef::CompositeExpr(
        parse_expr("@0 * (1.0 + 0.05 * @1)").unwrap(),
        vec![ParamRef::Param(4), ParamRef::Param(3)],
    );
    let vm_c0 = ParamRef::VerticalMorph(Box::new(VerticalMorphBin {
        nominal: 0.65,
        morphs: vec![(ParamRef::Param(3), 0.12, 0.04)],
        smooth_region: 1.0,
        floor: 1e-6,
        scale: 1.0,
    }));
    let clamped_c1 = ParamRef::SumClamped {
        terms: vec![ParamRef::Param(7), ParamRef::Param(8)],
        min_val: 1e-4,
    };

    let pdfs: Vec<(&str, Pdf)> = vec![
        (
            "Gaussian(formula mean/sigma)",
            Pdf::Gaussian(Gaussian {
                obs_idx: 0,
                mean: mean_ref.clone(),
                sigma: sigma_ref.clone(),
            }),
        ),
        (
            "Gaussian(dup param expr + spline sigma)",
            Pdf::Gaussian(Gaussian {
                obs_idx: 0,
                mean: dup_mean_ref,
                sigma: spline_sigma,
            }),
        ),
        (
            "CrystalBall(formula mean/sigma)",
            Pdf::CrystalBall(CrystalBall {
                obs_idx: 0,
                mean: mean_ref.clone(),
                sigma: sigma_ref.clone(),
                alpha: ParamRef::from_expr_str("@0 * (1.0 + 0.02 * @1)", vec![5, 3]).unwrap(),
                n: ParamRef::Param(6),
            }),
        ),
        (
            "Exponential(CompositeExpr)",
            Pdf::Exponential(Exponential {
                obs_idx: 0,
                lambda: comp_lam.clone(),
            }),
        ),
        (
            "Bernstein(VerticalMorph + SumClamped)",
            Pdf::Bernstein(Bernstein {
                obs_idx: 0,
                coeffs: vec![vm_c0, clamped_c1, ParamRef::Const(0.5)],
                x_min: 100.0,
                x_max: 180.0,
                squared_coeffs: false,
            }),
        ),
        (
            "AddPdf(hoisted Gaussian + hoisted Exponential)",
            Pdf::Add(AddPdf {
                pdfs: vec![
                    Pdf::Gaussian(Gaussian {
                        obs_idx: 0,
                        mean: mean_ref,
                        sigma: sigma_ref,
                    }),
                    Pdf::Exponential(Exponential {
                        obs_idx: 0,
                        lambda: comp_lam,
                    }),
                ],
                coeffs: vec![ParamRef::from_expr_str("0.15 + 0.02 * @0", vec![3]).unwrap()],
                mode: AddMode::Fractions { recursive: false },
            }),
        ),
    ];

    let test_xs = [104.5, 122.0, 125.4, 128.1, 165.3];

    for (label, pdf) in &pdfs {
        let prep_val = pdf.prepare(&domain, &params, false).unwrap();
        let prep_grad = pdf.prepare(&domain, &params, true).unwrap();
        let mut scratch = PreparedScratch::new(n_params);

        for &xv in &test_xs {
            let mut g_ref = vec![0.0; n_params];
            let p_ref = pdf
                .eval_norm_and_grad(&[xv], &domain, &params, &mut g_ref)
                .unwrap();

            // Value-only prepare (!need_grad path)
            let p_val_only = prep_val.eval(&[xv], &mut scratch).unwrap();
            assert_close(
                &format!("{label} val-only x={xv}"),
                p_val_only,
                p_ref,
                1e-13,
                1e-13,
            );

            // Gradient prepare (need_grad path)
            let mut g_prep = vec![0.0; n_params];
            let p_prep = prep_grad
                .eval_scaled_and_accum_grad(&[xv], 1.0, &mut scratch, &mut g_prep)
                .unwrap();
            assert_close(&format!("{label} val x={xv}"), p_prep, p_ref, 1e-13, 1e-13);
            for j in 0..n_params {
                assert_close(
                    &format!("{label} grad[{j}] x={xv}"),
                    g_prep[j],
                    g_ref[j],
                    1e-12,
                    1e-12,
                );
            }
        }

        // Batch log-likelihood path
        let mut g_batch_prep = vec![0.0; n_params];
        let ll_prep = prep_grad
            .eval_log_norm_batch(&[&test_xs], None, &mut g_batch_prep)
            .unwrap();
        let ll_val_only = prep_val
            .eval_log_norm_batch(&[&test_xs], None, &mut [])
            .unwrap();
        assert_close(
            &format!("{label} batch ll val-only"),
            ll_val_only,
            ll_prep,
            1e-12,
            1e-12,
        );

        let mut ll_ref = 0.0;
        let mut g_batch_ref = vec![0.0; n_params];
        for &xv in &test_xs {
            let mut gp = vec![0.0; n_params];
            let p = pdf
                .eval_norm_and_grad(&[xv], &domain, &params, &mut gp)
                .unwrap();
            ll_ref += p.ln();
            for j in 0..n_params {
                g_batch_ref[j] += gp[j] / p;
            }
        }
        assert_close(&format!("{label} batch ll"), ll_prep, ll_ref, 1e-12, 1e-12);
        for j in 0..n_params {
            assert_close(
                &format!("{label} batch grad[{j}]"),
                g_batch_prep[j],
                g_batch_ref[j],
                1e-12,
                1e-12,
            );
        }

        // Cross-check batch gradient against central FD
        for j in pdf.active_params() {
            let h = 1e-6;
            let mut up = params;
            let mut dn = params;
            up[j] += h;
            dn[j] -= h;
            let ll_up = pdf
                .eval_log_norm_batch(&[&test_xs], &domain, &up, None, &mut [])
                .unwrap();
            let ll_dn = pdf
                .eval_log_norm_batch(&[&test_xs], &domain, &dn, None, &mut [])
                .unwrap();
            let fd = (ll_up - ll_dn) / (2.0 * h);
            assert_close(
                &format!("{label} FD batch grad[{j}]"),
                g_batch_prep[j],
                fd,
                1e-6,
                1e-6,
            );
        }
    }
}

// ============================================================================
// 3. Observable-dependent MixedExpr and GenericPdf gradient parity (< 1e-12)
// ============================================================================

#[test]
fn observable_dependent_mixed_expr_and_generic_pdf_parity() {
    // 2 observables: x[0] = mgg in [100, 180], x[1] = per-event resolution dm4l in [0.5, 3.0]
    // params: [MH, dm, s_scale, s_offset, alpha_tail]
    let params = [125.0, 0.25, 1.05, 0.15, 0.02];
    let n_params = params.len();
    let domain = [(100.0, 180.0), (0.5, 3.0)];

    // Mean is compound non-obs (hoisted!), sigma is obs-dependent MixedExpr (uses ExprScratch!).
    let mean_hoisted = ParamRef::from_expr_str("@0 + @1", vec![0, 1]).unwrap();
    let sigma_mixed = ParamRef::MixedExpr(
        parse_expr("@0 * @2 + @1").unwrap(),
        vec![
            VarBinding::Param(2),
            VarBinding::Param(3),
            VarBinding::Obs(1),
        ],
    );
    assert!(!mean_hoisted.uses_obs());
    assert!(sigma_mixed.uses_obs());

    let cond_gauss = Pdf::Gaussian(Gaussian {
        obs_idx: 0,
        mean: mean_hoisted.clone(),
        sigma: sigma_mixed.clone(),
    });
    assert!(!cond_gauss.has_constant_norm(domain.len()));

    // Conditional ProdPdf: P(mgg | dm4l) * P(dm4l)
    let dm4l_pdf = Pdf::Gaussian(Gaussian {
        obs_idx: 1,
        mean: ParamRef::Const(1.4),
        sigma: ParamRef::Const(0.4),
    });
    let prod_cond = Pdf::Prod(ProdPdf::new(vec![
        ProdFactor {
            pdf: cond_gauss.clone(),
            conditional_obs: Some(vec![0]),
        },
        ProdFactor {
            pdf: dm4l_pdf,
            conditional_obs: None,
        },
    ]));

    // Constant-norm GenericPdf with hoisted compound ParamRef + direct Param
    let generic_const = Pdf::Generic(
        GenericPdf::from_str(
            "exp(-0.5 * ((@0 - @1) / @2)^2) + @3 * exp(-0.02 * (@0 - 100.0))",
            vec![
                GenericArg::Obs(0),
                GenericArg::Param(mean_hoisted.clone()),
                GenericArg::Param(ParamRef::from_expr_str("@0 * 1.4 + @1", vec![2, 3]).unwrap()),
                GenericArg::Param(ParamRef::Param(4)),
            ],
        )
        .unwrap(),
    );
    assert!(generic_const.has_constant_norm(1));

    // Dynamic GenericPdf with MixedExpr argument (evaluated over 1D domain [(100, 180)] while x[1] is cond)
    let generic_dyn = Pdf::Generic(
        GenericPdf::from_str(
            "exp(-0.5 * ((@0 - @1) / @2)^2) + 0.05",
            vec![
                GenericArg::Obs(0),
                GenericArg::Param(mean_hoisted),
                GenericArg::Param(sigma_mixed),
            ],
        )
        .unwrap(),
    );
    assert!(!generic_dyn.has_constant_norm(1));

    let events_2d = [(123.5, 1.1), (125.4, 1.8), (127.8, 0.9), (140.0, 2.3)];
    let mut scratch = PreparedScratch::new(n_params);

    // Verify DynamicLeaf (cond_gauss) and conditional ProdPdf
    for (label, pdf) in [
        (
            "DynamicLeaf Gaussian(hoisted mean + MixedExpr sigma)",
            &cond_gauss,
        ),
        ("ProdPdf(conditional DynamicLeaf * dm4l)", &prod_cond),
    ] {
        let prep_val = pdf.prepare(&domain, &params, false).unwrap();
        let prep_grad = pdf.prepare(&domain, &params, true).unwrap();
        for &(x0, x1) in &events_2d {
            let x = [x0, x1];
            let mut g_ref = vec![0.0; n_params];
            let p_ref = pdf
                .eval_norm_and_grad(&x, &domain, &params, &mut g_ref)
                .unwrap();

            let p_val = prep_val.eval(&x, &mut scratch).unwrap();
            assert_close(
                &format!("{label} val-only ({x0},{x1})"),
                p_val,
                p_ref,
                1e-13,
                1e-13,
            );

            let mut g_prep = vec![0.0; n_params];
            let p_prep = prep_grad
                .eval_scaled_and_accum_grad(&x, 2.5, &mut scratch, &mut g_prep)
                .unwrap();
            assert_close(
                &format!("{label} val ({x0},{x1})"),
                p_prep,
                p_ref,
                1e-13,
                1e-13,
            );
            for j in 0..n_params {
                assert_close(
                    &format!("{label} grad[{j}] ({x0},{x1})"),
                    g_prep[j],
                    2.5 * g_ref[j],
                    1e-12,
                    1e-12,
                );
            }
        }
    }

    // Verify constant-norm GenericPdf (eval + batch + FD)
    let dom1 = [(100.0, 180.0)];
    let prep_gc_val = generic_const.prepare(&dom1, &params, false).unwrap();
    let prep_gc_grad = generic_const.prepare(&dom1, &params, true).unwrap();
    let xs_1d: Vec<f64> = events_2d.iter().map(|&(x0, _)| x0).collect();
    for &x0 in &xs_1d {
        let mut g_ref = vec![0.0; n_params];
        let p_ref = generic_const
            .eval_norm_and_grad(&[x0], &dom1, &params, &mut g_ref)
            .unwrap();
        let p_val = prep_gc_val.eval(&[x0], &mut scratch).unwrap();
        assert_close("GenericPdf const val-only", p_val, p_ref, 1e-13, 1e-13);

        let mut g_prep = vec![0.0; n_params];
        let p_prep = prep_gc_grad
            .eval_scaled_and_accum_grad(&[x0], 1.0, &mut scratch, &mut g_prep)
            .unwrap();
        assert_close("GenericPdf const val", p_prep, p_ref, 1e-13, 1e-13);
        for j in 0..n_params {
            assert_close(
                &format!("GenericPdf const grad[{j}]"),
                g_prep[j],
                g_ref[j],
                1e-12,
                1e-12,
            );
        }
    }
    let mut g_gc_batch = vec![0.0; n_params];
    let ll_gc = prep_gc_grad
        .eval_log_norm_batch(&[&xs_1d], None, &mut g_gc_batch)
        .unwrap();
    let ll_gc_val = prep_gc_val
        .eval_log_norm_batch(&[&xs_1d], None, &mut [])
        .unwrap();
    assert_close(
        "GenericPdf const batch val-only",
        ll_gc_val,
        ll_gc,
        1e-12,
        1e-12,
    );
    for j in generic_const.active_params() {
        let h = 1e-6;
        let mut up = params;
        let mut dn = params;
        up[j] += h;
        dn[j] -= h;
        let ll_up = generic_const
            .eval_log_norm_batch(&[&xs_1d], &dom1, &up, None, &mut [])
            .unwrap();
        let ll_dn = generic_const
            .eval_log_norm_batch(&[&xs_1d], &dom1, &dn, None, &mut [])
            .unwrap();
        let fd = (ll_up - ll_dn) / (2.0 * h);
        assert_close(
            &format!("GenericPdf const FD grad[{j}]"),
            g_gc_batch[j],
            fd,
            1e-6,
            1e-6,
        );
    }

    // Verify dynamic GenericPdf (MixedExpr inside GenericPdf over 2D domain)
    let prep_gd_val = generic_dyn.prepare(&domain, &params, false).unwrap();
    let prep_gd_grad = generic_dyn.prepare(&domain, &params, true).unwrap();
    for &(x0, x1) in &events_2d {
        let x = [x0, x1];
        let mut g_ref = vec![0.0; n_params];
        let p_ref = generic_dyn
            .eval_norm_and_grad(&x, &domain, &params, &mut g_ref)
            .unwrap();
        let p_val = prep_gd_val.eval(&x, &mut scratch).unwrap();
        assert_close("GenericPdf dyn val-only", p_val, p_ref, 1e-13, 1e-13);
        let mut g_prep = vec![0.0; n_params];
        let p_prep = prep_gd_grad
            .eval_scaled_and_accum_grad(&x, 1.0, &mut scratch, &mut g_prep)
            .unwrap();
        assert_close("GenericPdf dyn val", p_prep, p_ref, 1e-13, 1e-13);
        for j in 0..n_params {
            assert_close(
                &format!("GenericPdf dyn grad[{j}]"),
                g_prep[j],
                g_ref[j],
                1e-12,
                1e-12,
            );
        }
    }
}

// ============================================================================
// 4. Conditional-PDF regression test: ParamRef::PdfIntegralRatio::uses_obs()
// ============================================================================

#[test]
fn pdf_integral_ratio_conditional_uses_obs_and_not_hoisted() {
    // Inner conditional Gaussian on obs 0 whose sigma depends on conditioning observable obs 1:
    //   inner(x0 | x1; mu) = exp(-0.5 * ((x0 - mu) / x1)^2)
    // Ratio R(x1; mu) = int_[122, 128] inner / int_[100, 180] inner
    // Clearly depends on x1! Narrow x1 => R ~ 1.0; wide x1 => R << 1.0.
    let inner_cond = Pdf::Gaussian(Gaussian {
        obs_idx: 0,
        mean: ParamRef::Param(0),
        sigma: ParamRef::Obs(1),
    });
    let ratio_cond = ParamRef::PdfIntegralRatio {
        pdf: Box::new(inner_cond),
        num_ranges: vec![vec![(122.0, 128.0)]],
        den_ranges: vec![vec![(100.0, 180.0)]],
    };

    // Soundness assertion: uses_obs() MUST be true and collect_obs MUST report obs 1 (not obs 0).
    assert!(
        ratio_cond.uses_obs(),
        "PdfIntegralRatio wrapping a conditional PDF MUST return uses_obs() == true"
    );
    let mut obs = Vec::new();
    ratio_cond.collect_obs(&mut obs);
    assert_eq!(
        obs,
        vec![1],
        "PdfIntegralRatio should report only conditioning obs 1"
    );

    // Unconditional PdfIntegralRatio MUST still report uses_obs() == false and empty collect_obs!
    let inner_uncond = Pdf::Gaussian(Gaussian {
        obs_idx: 0,
        mean: ParamRef::Param(0),
        sigma: ParamRef::Param(1),
    });
    let ratio_uncond = ParamRef::PdfIntegralRatio {
        pdf: Box::new(inner_uncond),
        num_ranges: vec![vec![(122.0, 128.0)]],
        den_ranges: vec![vec![(100.0, 180.0)]],
    };
    assert!(!ratio_uncond.uses_obs());
    let mut uncond_obs = Vec::new();
    ratio_uncond.collect_obs(&mut uncond_obs);
    assert!(uncond_obs.is_empty());

    // Use ratio_cond as the width (scaled by 2.0 + 0.5) of an outer Gaussian on obs 0!
    let sigma_from_ratio = ParamRef::CompositeExpr(
        parse_expr("0.5 + 3.0 * @0").unwrap(),
        vec![ratio_cond.clone()],
    );
    assert!(sigma_from_ratio.uses_obs());
    let outer_pdf = Pdf::Gaussian(Gaussian {
        obs_idx: 0,
        mean: ParamRef::Param(0),
        sigma: sigma_from_ratio,
    });
    assert!(
        !outer_pdf.has_constant_norm(2),
        "PDF parameterized by conditional PdfIntegralRatio MUST NOT have constant norm"
    );

    let params = [125.0, 1.5];
    let domain = [(100.0, 180.0), (0.5, 10.0)];

    // Verify ratio values actually vary strongly with x[1]
    let r_narrow = ratio_cond.eval_at(&[125.0, 0.8], &params);
    let r_wide = ratio_cond.eval_at(&[125.0, 8.0], &params);
    assert!(
        (r_narrow - r_wide).abs() > 0.5,
        "expected strong x[1] dependence: narrow={r_narrow}, wide={r_wide}"
    );

    // Verify PreparedPdf does NOT hoist ratio_cond and matches per-event ground truth to < 1e-12!
    let prep_val = outer_pdf.prepare(&domain, &params, false).unwrap();
    let prep_grad = outer_pdf.prepare(&domain, &params, true).unwrap();
    let mut scratch = PreparedScratch::new(params.len());

    let events = [(124.2, 0.8), (124.2, 8.0), (126.5, 2.5), (121.0, 5.0)];
    let mut p_narrow = 0.0;
    let mut p_wide = 0.0;
    for (idx, &(x0, x1)) in events.iter().enumerate() {
        let x = [x0, x1];
        let mut g_ref = vec![0.0; params.len()];
        let p_ref = outer_pdf
            .eval_norm_and_grad(&x, &domain, &params, &mut g_ref)
            .unwrap();
        let p_v = prep_val.eval(&x, &mut scratch).unwrap();
        assert_close(
            &format!("cond PdfIntegralRatio val-only ev={idx}"),
            p_v,
            p_ref,
            1e-12,
            1e-12,
        );

        let mut g_prep = vec![0.0; params.len()];
        let p_g = prep_grad
            .eval_scaled_and_accum_grad(&x, 1.0, &mut scratch, &mut g_prep)
            .unwrap();
        assert_close(
            &format!("cond PdfIntegralRatio val ev={idx}"),
            p_g,
            p_ref,
            1e-12,
            1e-12,
        );
        for j in 0..params.len() {
            assert_close(
                &format!("cond PdfIntegralRatio grad[{j}] ev={idx}"),
                g_prep[j],
                g_ref[j],
                1e-12,
                1e-12,
            );
        }
        if idx == 0 {
            p_narrow = p_g;
        } else if idx == 1 {
            p_wide = p_g;
        }
    }
    // Same x[0]=124.2, different x[1] => MUST yield distinct densities (proving NOT hoisted!)
    assert!(
        (p_narrow - p_wide).abs() > 1e-2,
        "events with same x0 but different conditioning x1 must differ: {p_narrow} vs {p_wide}"
    );

    // Also test conditional SumTwoExp inside PdfIntegralRatio (ensuring 1D composite fast path
    // does not drop conditioning obs x[1] and return NaN!).
    let cond_s2e = Pdf::SumTwoExp(SumTwoExpPdf {
        obs_idx: 0,
        a1: ParamRef::MixedExpr(
            parse_expr("-0.01 * @0 * @1").unwrap(),
            vec![VarBinding::Param(1), VarBinding::Obs(1)],
        ),
        a2: ParamRef::Const(-0.05),
        f: ParamRef::Const(0.6),
        norm_domain: Some((100.0, 180.0)),
    });
    let ratio_s2e = ParamRef::PdfIntegralRatio {
        pdf: Box::new(cond_s2e),
        num_ranges: vec![vec![(100.0, 130.0)]],
        den_ranges: vec![vec![(100.0, 180.0)]],
    };
    assert!(ratio_s2e.uses_obs());
    let v1 = ratio_s2e.eval_at(&[120.0, 1.0], &params);
    let v2 = ratio_s2e.eval_at(&[120.0, 4.0], &params);
    assert!(v1.is_finite() && v2.is_finite() && (v1 - v2).abs() > 0.05);
}

#[test]
fn param_ref_uses_obs_exhaustive_variants() {
    assert!(!ParamRef::Const(1.0).uses_obs());
    assert!(!ParamRef::Param(0).uses_obs());
    assert!(!ParamRef::from_expr_str("@0 + 1", vec![0])
        .unwrap()
        .uses_obs());
    assert!(ParamRef::Obs(0).uses_obs());
    assert!(
        !ParamRef::MixedExpr(parse_expr("@0 + 1").unwrap(), vec![VarBinding::Param(0)]).uses_obs()
    );
    assert!(ParamRef::MixedExpr(
        parse_expr("@0 + @1").unwrap(),
        vec![VarBinding::Param(0), VarBinding::Obs(1)]
    )
    .uses_obs());

    // Conditional GenericPdf inside PdfIntegralRatio (obs 1 >= domain_len 1)
    let cond_gen = Pdf::Generic(
        GenericPdf::from_str(
            "exp(-@0 * @1)",
            vec![GenericArg::Obs(0), GenericArg::Obs(1)],
        )
        .unwrap(),
    );
    assert!(ParamRef::PdfIntegralRatio {
        pdf: Box::new(cond_gen),
        num_ranges: vec![vec![(0.0, 1.0)]],
        den_ranges: vec![vec![(0.0, 2.0)]],
    }
    .uses_obs());

    // Conditional FastVerticalInterpHist2D inside PdfIntegralRatio
    let h2 = FastVerticalInterpHist2DPdf {
        obs_x: 0,
        obs_y: 1,
        x_edges: vec![0.0, 1.0],
        y_edges: vec![0.0, 1.0],
        nominal: vec![1.0],
        morph_params: vec![],
        morph_diffs: vec![],
        morph_sums: vec![],
        smooth_region: 1.0,
        smooth_algo: 0,
        min_bin_density: 1e-9,
        conditional: true,
    };
    assert!(ParamRef::PdfIntegralRatio {
        pdf: Box::new(Pdf::FastVerticalInterpHist2D(h2)),
        num_ranges: vec![vec![(0.0, 1.0), (0.0, 1.0)]],
        den_ranges: vec![vec![(0.0, 1.0), (0.0, 1.0)]],
    }
    .uses_obs());

    // Conditional FftConv inside PdfIntegralRatio
    let fft_cond = FftConvPdf::new(
        0,
        Pdf::Gaussian(Gaussian {
            obs_idx: 0,
            mean: ParamRef::Param(0),
            sigma: ParamRef::Obs(1),
        }),
        Pdf::Gaussian(Gaussian {
            obs_idx: 0,
            mean: ParamRef::Const(0.0),
            sigma: ParamRef::Const(1.0),
        }),
    );
    assert!(ParamRef::PdfIntegralRatio {
        pdf: Box::new(Pdf::FftConv(Box::new(fft_cond))),
        num_ranges: vec![vec![(110.0, 140.0)]],
        den_ranges: vec![vec![(100.0, 180.0)]],
    }
    .uses_obs());

    // HorizontalMorphTable with obs-dependent hmorph vs param-only hmorph
    let hmorph_obs = ParamRef::HorizontalMorph(
        Arc::new(HorizontalMorphTable {
            bin_edges: vec![0.0, 1.0, 2.0],
            hmorph: ParamRef::Obs(1),
            hpoints: vec![0.0, 1.0],
            templates: vec![vec![1.0, 2.0], vec![2.0, 1.0]],
            vmorphs: vec![],
            vmorph_templates: vec![],
            htype: 1,
            mtype: 0,
            vtype: 0,
            vsmooth_par: 1.0,
            floor: 1e-9,
            bin_scales: vec![1.0, 1.0],
        }),
        0,
    );
    assert!(hmorph_obs.uses_obs());
}

// ============================================================================
// 5. Bit-reproducibility across Rayon thread pools (1 vs 2 vs 4 vs 8 threads)
// ============================================================================

#[test]
fn unbinned_parallel_bit_reproducible_across_thread_counts() {
    let n_events = 20_000usize;
    let xs = lcg_events(n_events);
    let data = UnbinnedDataset::from_1d("mgg", xs).unwrap();

    // Formula-derived unbinned Gaussian + Exponential model
    let mut model = ParametricModel::new();
    let i_mh = model.add_param("MH", 125.0, (120.0, 130.0)).unwrap();
    let i_s0 = model.add_param("s0", 1.5, (0.5, 4.0)).unwrap();
    let i_lam = model.add_param("lam", -0.025, (-0.2, 0.0)).unwrap();
    let i_nsig = model.add_poi("nsig", 2000.0, (0.0, 40_000.0)).unwrap();
    let i_nbkg = model.add_param("nbkg", 18_000.0, (0.0, 40_000.0)).unwrap();
    let i_dm = model.add_param("dm", 0.15, (-2.0, 2.0)).unwrap();
    let i_unc = model.add_param("unc", -0.25, (-5.0, 5.0)).unwrap();
    model.add_gaussian_constraint(i_unc, 0.0, 1.0).unwrap();

    let sig_pdf = Pdf::Gaussian(Gaussian {
        obs_idx: 0,
        mean: ParamRef::from_expr_str("@0 + @1", vec![i_mh, i_dm]).unwrap(),
        sigma: ParamRef::from_expr_str("@0 * (1.0 + 0.1 * @1)", vec![i_s0, i_unc]).unwrap(),
    });
    let bkg_pdf = Pdf::Exponential(Exponential {
        obs_idx: 0,
        lambda: ParamRef::Param(i_lam),
    });

    model
        .add_channel(ParametricChannel::Unbinned {
            name: "ch1".into(),
            observables: vec!["mgg".into()],
            domain: vec![(100.0, 180.0)],
            components: vec![
                ParamComponent {
                    name: "sig".into(),
                    pdf: sig_pdf,
                    yield_ref: ParamRef::Param(i_nsig),
                    is_signal: true,
                },
                ParamComponent {
                    name: "bkg".into(),
                    pdf: bkg_pdf,
                    yield_ref: ParamRef::Param(i_nbkg),
                    is_signal: false,
                },
            ],
            data,
            masked: false,
            extended: true,
        })
        .unwrap();

    let p = model.initial.clone();

    let eval_in_pool = |threads: usize| -> (f64, f64, Vec<f64>) {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap();
        pool.install(|| {
            let nll_only = model.nll(&p);
            let (nll_g, grad) = model.nll_and_grad(&p);
            (nll_only, nll_g, grad)
        })
    };

    let (nll1_only, nll1_g, grad1) = eval_in_pool(1);
    assert!(nll1_only.is_finite() && nll1_g.is_finite());
    assert_close("nll vs nll_and_grad.0", nll1_only, nll1_g, 1e-12, 1e-14);

    for threads in [2usize, 4, 8] {
        let (nll_only, nll_g, grad) = eval_in_pool(threads);
        assert_eq!(
            nll_only.to_bits(),
            nll1_only.to_bits(),
            "nll() must be bitwise identical across 1 vs {threads} threads"
        );
        assert_eq!(
            nll_g.to_bits(),
            nll1_g.to_bits(),
            "nll_and_grad().0 must be bitwise identical across 1 vs {threads} threads"
        );
        assert_eq!(grad.len(), grad1.len());
        for (j, (&gj, &g1j)) in grad.iter().zip(&grad1).enumerate() {
            assert_eq!(
                gj.to_bits(),
                g1j.to_bits(),
                "grad[{j}] must be bitwise identical across 1 vs {threads} threads"
            );
        }
    }
}

// ============================================================================
// 6. Non-finite hoisted fallback test
// ============================================================================

#[test]
fn non_finite_hoisted_paramref_falls_back_cleanly() {
    let domain = [(100.0, 180.0)];

    // Case A: GenericPdf with a compound non-obs ParamRef (@2 = 1.0 / @0) that evaluates to +inf
    // at params[0] = 0.0, sitting inside an untaken ternary branch. Hoisting MUST skip @2
    // (falling back to per-event evaluation) and still match Pdf::eval_norm_and_grad!
    let inf_ref = ParamRef::from_expr_str("1.0 / @0", vec![0]).unwrap();
    let nan_ref = ParamRef::from_expr_str("sqrt(@0)", vec![2]).unwrap();
    let generic_guarded = Pdf::Generic(
        GenericPdf::from_str(
            "@0 > 50.0 ? exp(-0.5 * ((@0 - @1) / 2.0)^2) : (@2 + @3)",
            vec![
                GenericArg::Obs(0),
                GenericArg::Param(ParamRef::from_expr_str("120.0 + @0", vec![1]).unwrap()),
                GenericArg::Param(inf_ref),
                GenericArg::Param(nan_ref),
            ],
        )
        .unwrap(),
    );
    let params_a = [0.0, 5.0, -1.0];
    let prep_a_val = generic_guarded.prepare(&domain, &params_a, false).unwrap();
    let prep_a_grad = generic_guarded.prepare(&domain, &params_a, true).unwrap();
    let mut scratch = PreparedScratch::new(params_a.len());
    for &xv in &[118.0, 125.0, 132.0] {
        let mut g_ref = vec![0.0; params_a.len()];
        let p_ref = generic_guarded
            .eval_norm_and_grad(&[xv], &domain, &params_a, &mut g_ref)
            .unwrap();
        let p_val = prep_a_val.eval(&[xv], &mut scratch).unwrap();
        assert_close(
            "GenericPdf non-finite fallback val-only",
            p_val,
            p_ref,
            1e-13,
            1e-13,
        );

        let mut g_prep = vec![0.0; params_a.len()];
        let p_g = prep_a_grad
            .eval_scaled_and_accum_grad(&[xv], 1.0, &mut scratch, &mut g_prep)
            .unwrap();
        assert_close(
            "GenericPdf non-finite fallback val",
            p_g,
            p_ref,
            1e-13,
            1e-13,
        );
        for j in 0..params_a.len() {
            assert_close(
                &format!("GenericPdf non-finite fallback grad[{j}]"),
                g_prep[j],
                g_ref[j],
                1e-12,
                1e-12,
            );
        }
    }

    // Case B: Gaussian whose mean = Expr("125.0 + asin(@0)") at params[0] = 1.0 has FINITE value
    // (125 + pi/2) but INFINITE derivative (+inf).
    // - need_grad=false hoists the finite value and matches eval_norm.
    // - need_grad=true detects non-finite derivative and falls back to per-event evaluation,
    //   matching eval_norm_and_grad!
    let asin_mean = ParamRef::from_expr_str("125.0 + asin(@0)", vec![0]).unwrap();
    let gauss_inf_deriv = Pdf::Gaussian(Gaussian {
        obs_idx: 0,
        mean: asin_mean,
        sigma: ParamRef::Param(1),
    });
    let params_b = [1.0, 2.0];
    let prep_b_val = gauss_inf_deriv.prepare(&domain, &params_b, false).unwrap();
    let p_b_ref = gauss_inf_deriv
        .eval_norm(&[126.0], &domain, &params_b)
        .unwrap();
    let p_b_val = prep_b_val.eval(&[126.0], &mut scratch).unwrap();
    assert_close(
        "Gaussian finite-val/inf-deriv val-only",
        p_b_val,
        p_b_ref,
        1e-13,
        1e-13,
    );

    let prep_b_grad = gauss_inf_deriv.prepare(&domain, &params_b, true).unwrap();
    let mut g_b_ref = vec![0.0; 2];
    let mut g_b_prep = vec![0.0; 2];
    let p_b_gref = gauss_inf_deriv
        .eval_norm_and_grad(&[126.0], &domain, &params_b, &mut g_b_ref)
        .unwrap();
    let p_b_gprep = prep_b_grad
        .eval_scaled_and_accum_grad(&[126.0], 1.0, &mut scratch, &mut g_b_prep)
        .unwrap();
    assert_close(
        "Gaussian finite-val/inf-deriv val",
        p_b_gprep,
        p_b_gref,
        1e-13,
        1e-13,
    );
    assert_close(
        "Gaussian finite-val/inf-deriv grad[1]",
        g_b_prep[1],
        g_b_ref[1],
        1e-12,
        1e-12,
    );
    assert_eq!(g_b_prep[0].is_finite(), g_b_ref[0].is_finite());

    // Case C: Gaussian with NaN mean from sqrt(-1.0) returns Err consistently.
    let gauss_nan = Pdf::Gaussian(Gaussian {
        obs_idx: 0,
        mean: ParamRef::from_expr_str("125.0 + sqrt(@0)", vec![0]).unwrap(),
        sigma: ParamRef::Const(1.5),
    });
    assert!(gauss_nan.prepare(&domain, &[-1.0], false).is_err());
    assert!(gauss_nan.prepare(&domain, &[-1.0], true).is_err());
}
