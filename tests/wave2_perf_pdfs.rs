//! Wave 2 PDF & Parametric Hot-Path performance and exactness tests:
//! - `PDF-04`: Fast `GenericPdf::bin_integrals_and_grad` (320-bin `exp(c*x)` vs analytic `Exponential`,
//!   narrow peak variable bins, and `PDF-16` strict tolerance refusal).
//! - `PDF-07`, `PDF-15`, `PDF-17`, `PDF-18`: Per-parameter-point `PreparedPdf` evaluator across
//!   nested `AddPdf` (3-Gaussian signal inside `SUM(ns*sig, nb*Bernstein)`), `ParametricShapeBinPdf`,
//!   `SumTwoExpPdf`, `ProdPdf` (disjoint, conditional, overlapping), `ModZPdf`, `eval_log_norm_batch`,
//!   and weighted `sandwich_covariance`.
//! - `PDF-11`: Cached FFT plans, `Clone` cache preservation & builder invalidation, analytic
//!   child-derivative convolutions vs central FD, `norm_domain` requirement on `eval_unnorm_and_grad`,
//!   and `PDF-02` half-side buffer fraction parity.
//! - `PDF-14`: Fast piecewise Chebyshev Landau PDF, derivative, and CDF vs independent high-precision
//!   contour oracle (`< 1e-12` relative across `[-7.5, 1000]` + smooth `PDF-08` left tail) and speed.
//! - `PAR-18`: `compute_covariance: false` L-BFGS-B fast path NLL parity (`< 1e-8`), thread-local
//!   `dmu` binned scratch buffer determinism, and `multidim_grid_parametric` parity.

use std::f64::consts::PI;
use std::time::Instant;

use hep_combine::fit::Rng;
use hep_combine::parametric::{
    fit_parametric, fit_parametric_with, multidim_grid_parametric, profile_nll_1d_parametric,
    singles_parametric, BinnedParametricData, ParamComponent, ParametricChannel,
    ParametricFitOptions, ParametricModel, ParametricPoiSpec, UnbinnedDataset,
};
use hep_combine::pdfs::special::{
    gauss_legendre_64, landau_cdf, landau_log_pdf_and_deriv, landau_pdf, landau_pdf_and_deriv,
    landau_pdf_deriv_cdf,
};
use hep_combine::pdfs::{
    AddMode, AddPdf, Bernstein, BifurGauss, BreitWigner, BufferStrategy, Exponential, FftConvPdf,
    Gaussian, GenericArg, GenericPdf, Landau, ModZPdf, ParamRef, ParametricShapeBinPdf, Pdf,
    PreparedScratch, ProdFactor, ProdPdf, SumTwoExpPdf,
};
use hep_combine::quiet;
use rayon::prelude::*;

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

// ============================================================================
// 1. PDF-04: Fast GenericPdf::bin_integrals_and_grad
// ============================================================================

#[test]
fn pdf04_generic_bin_integrals_exact_and_fast_320_bins() {
    let n_bins = 320usize;
    let lo = 100.0_f64;
    let hi = 150.0_f64;
    let edges: Vec<f64> = (0..=n_bins)
        .map(|i| lo + (hi - lo) * (i as f64 / n_bins as f64))
        .collect();

    let exp_pdf = Pdf::Exponential(Exponential {
        obs_idx: 0,
        lambda: ParamRef::Param(0),
    });
    let gen_pdf = Pdf::Generic(
        GenericPdf::from_str(
            "exp(@1 * @0)",
            vec![GenericArg::Obs(0), GenericArg::Param(ParamRef::Param(0))],
        )
        .expect("parse generic exp"),
    );

    let params = [-0.045_f64];
    let (p_exp, g_exp) = exp_pdf
        .bin_integrals_and_grad(&edges, &params)
        .expect("exp bin integrals");
    let (p_gen, g_gen) = gen_pdf
        .bin_integrals_and_grad(&edges, &params)
        .expect("generic bin integrals");

    assert_eq!(p_exp.len(), n_bins);
    assert_eq!(p_gen.len(), n_bins);
    for b in 0..n_bins {
        assert_rel_close(&format!("bin prob[{b}]"), p_gen[b], p_exp[b], 1e-10, 1e-14);
        assert_rel_close(
            &format!("bin grad[{b}]"),
            g_gen[b][0],
            g_exp[b][0],
            1e-10,
            1e-13,
        );
    }

    // Build 100k-count binned dataset from analytic Exponential(lambda = -0.045) and fit both models.
    let true_yield = 100_000.0_f64;
    let counts: Vec<f64> = p_exp.iter().map(|&pb| true_yield * pb).collect();
    let bdata = BinnedParametricData {
        observable_name: "x".into(),
        bin_edges: edges.clone(),
        counts,
        sumw2: None,
    };

    let build_model = |shape: Pdf| -> ParametricModel {
        let mut m = ParametricModel::new();
        let n_idx = m.add_poi("N", 85_000.0, (1.0, 500_000.0)).expect("add N");
        let c_idx = m.add_param("c", -0.02, (-0.5, 0.5)).expect("add c");
        let shape_rebound = match shape {
            Pdf::Exponential(_) => Pdf::Exponential(Exponential {
                obs_idx: 0,
                lambda: ParamRef::Param(c_idx),
            }),
            _ => Pdf::Generic(
                GenericPdf::from_str(
                    "exp(@1 * @0)",
                    vec![
                        GenericArg::Obs(0),
                        GenericArg::Param(ParamRef::Param(c_idx)),
                    ],
                )
                .expect("parse generic exp"),
            ),
        };
        m.add_channel(ParametricChannel::BinnedParametric {
            name: "ch0".into(),
            observable: "x".into(),
            bin_edges: edges.clone(),
            components: vec![ParamComponent {
                name: "bkg".into(),
                pdf: shape_rebound,
                yield_ref: ParamRef::Param(n_idx),
                is_signal: false,
            }],
            data: bdata.clone(),
            masked: false,
        })
        .expect("add binned channel");
        m
    };

    let m_exp = build_model(exp_pdf);
    let m_gen = build_model(gen_pdf);

    let t_exp = Instant::now();
    let fit_exp = fit_parametric(&m_exp, &[], None, &quiet).expect("fit analytic exp");
    let dt_exp = t_exp.elapsed();

    let t_gen = Instant::now();
    let fit_gen = fit_parametric(&m_gen, &[], None, &quiet).expect("fit generic exp");
    let dt_gen = t_gen.elapsed();

    eprintln!(
        "PDF-04 320-bin fit: Exponential={:.2} ms, GenericPdf={:.2} ms",
        dt_exp.as_secs_f64() * 1e3,
        dt_gen.as_secs_f64() * 1e3
    );

    assert!(fit_exp.converged && fit_gen.converged);
    assert_rel_close("PDF-04 NLL", fit_gen.nll, fit_exp.nll, 1e-8, 1e-8);
    assert_rel_close("PDF-04 N_hat", fit_gen.values[0], true_yield, 1e-7, 1e-5);
    assert_rel_close("PDF-04 c_hat", fit_gen.values[1], -0.045, 1e-7, 1e-8);
    // Previously ~2.48 s; with PDF-04 completes in ~10-20 ms locally (< 500 ms even on busy CI).
    assert!(
        dt_gen.as_secs_f64() < 0.50,
        "PDF-04 320-bin GenericPdf fit took {:.2} ms (expected < 500 ms)",
        dt_gen.as_secs_f64() * 1e3
    );

    // Narrow peak + background over variable bin edges: verify exact < 1e-10 agreement vs per-bin integral_and_grad.
    let peak_gen = Pdf::Generic(
        GenericPdf::from_str(
            "exp(-0.5 * ((@0 - @1) / @2)^2) + 0.05 * exp(@3 * (@0 - 100.0))",
            vec![
                GenericArg::Obs(0),
                GenericArg::Param(ParamRef::Param(0)),
                GenericArg::Param(ParamRef::Param(1)),
                GenericArg::Param(ParamRef::Param(2)),
            ],
        )
        .expect("parse narrow peak generic"),
    );
    let var_edges = [
        100.0, 110.0, 120.0, 124.0, 124.8, 125.2, 126.0, 130.0, 140.0, 150.0,
    ];
    let p_peak = [125.03, 0.08, -0.04];
    let (probs_fast, grads_fast) = peak_gen
        .bin_integrals_and_grad(&var_edges, &p_peak)
        .expect("narrow peak bin_integrals_and_grad");

    // Reference via per-bin integral_and_grad.
    let nb_var = var_edges.len() - 1;
    let mut raw_i = Vec::with_capacity(nb_var);
    let mut raw_g = Vec::with_capacity(nb_var);
    let mut tot_i = 0.0;
    let mut tot_g = [0.0; 3];
    for b in 0..nb_var {
        let mut gb = vec![0.0; 3];
        let ib = peak_gen
            .integral_and_grad(&[(var_edges[b], var_edges[b + 1])], &p_peak, &mut gb)
            .expect("ref per-bin integral");
        tot_i += ib;
        for j in 0..3 {
            tot_g[j] += gb[j];
        }
        raw_i.push(ib);
        raw_g.push(gb);
    }
    for b in 0..nb_var {
        let pb_ref = raw_i[b] / tot_i;
        assert_rel_close(
            &format!("narrow peak prob[{b}]"),
            probs_fast[b],
            pb_ref,
            1e-10,
            1e-13,
        );
        for j in 0..3 {
            let gb_ref = (raw_g[b][j] - pb_ref * tot_g[j]) / tot_i;
            assert_rel_close(
                &format!("narrow peak grad[{b}][{j}]"),
                grads_fast[b][j],
                gb_ref,
                1e-10,
                1e-12,
            );
        }
    }

    // PDF-16 guardrail preserved in bin_integrals_and_grad: refuse loose relaxation beyond 1e-8.
    let osc = Pdf::Generic(
        GenericPdf::from_str("1.0 + 0.9 * sin(200000.0 * @0)", vec![GenericArg::Obs(0)])
            .expect("parse oscillatory"),
    );
    let err = osc
        .bin_integrals_and_grad(&[0.0, 0.5, 1.0], &[])
        .expect_err("oscillatory bin_integrals_and_grad must refuse rtol > 1e-8");
    assert!(
        err.contains("1e-8"),
        "expected PDF-16 strict rtol <= 1e-8 error, got: {err}"
    );
}

// ============================================================================
// 2. PDF-07 / PDF-17 / PDF-18: Nested AddPdf PreparedPdf Parity & Speed
// ============================================================================

#[test]
fn pdf07_pdf17_pdf18_nested_add_pdf_prepared_parity_and_speed() {
    let dom = [(100.0_f64, 150.0_f64)];
    // True parameters: [ns, nb, f1, f2, mu1, s1, b1]
    let true_p = [2500.0, 17500.0, 0.45, 0.35, 125.0, 1.6, 0.35];

    let make_sig_nested = |recursive: bool| -> Pdf {
        Pdf::Add(AddPdf {
            pdfs: vec![
                Pdf::Gaussian(Gaussian {
                    obs_idx: 0,
                    mean: ParamRef::Param(4),
                    sigma: ParamRef::Param(5),
                }),
                Pdf::Gaussian(Gaussian {
                    obs_idx: 0,
                    mean: ParamRef::from_expr_str("@0 + 0.4", vec![4]).expect("mu2 expr"),
                    sigma: ParamRef::from_expr_str("@0 * 1.8", vec![5]).expect("s2 expr"),
                }),
                Pdf::Gaussian(Gaussian {
                    obs_idx: 0,
                    mean: ParamRef::from_expr_str("@0 - 0.6", vec![4]).expect("mu3 expr"),
                    sigma: ParamRef::from_expr_str("@0 * 3.2", vec![5]).expect("s3 expr"),
                }),
            ],
            coeffs: vec![ParamRef::Param(2), ParamRef::Param(3)],
            mode: AddMode::Fractions { recursive },
        })
    };

    let make_bern = || -> Pdf {
        Pdf::Bernstein(Bernstein {
            obs_idx: 0,
            x_min: 100.0,
            x_max: 150.0,
            coeffs: vec![
                ParamRef::Const(1.0),
                ParamRef::Param(6),
                ParamRef::Const(0.15),
            ],
            squared_coeffs: false,
        })
    };

    // Extended nested AddPdf: SUM(ns * sig_nested, nb * Bernstein)
    let full_nested_pdf = Pdf::Add(AddPdf {
        pdfs: vec![make_sig_nested(false), make_bern()],
        coeffs: vec![ParamRef::Param(0), ParamRef::Param(1)],
        mode: AddMode::Extended,
    });

    // Generate 20,000 deterministic events from the true nested mixture.
    let mut rng = Rng::new(2026_1209);
    let sampled_cols = full_nested_pdf
        .sample(&dom, &true_p, 20_000, &mut rng)
        .expect("sample 20k nested events");
    let dataset =
        UnbinnedDataset::from_columns(vec!["x".into()], sampled_cols).expect("build 20k dataset");

    let add_common_params = |m: &mut ParametricModel| {
        let p0 = m.add_poi("ns", 2000.0, (10.0, 50_000.0)).unwrap();
        let p1 = m.add_param("nb", 18000.0, (100.0, 50_000.0)).unwrap();
        let p2 = m.add_param("f1", 0.40, (0.05, 0.60)).unwrap();
        let p3 = m.add_param("f2", 0.30, (0.05, 0.35)).unwrap();
        let p4 = m.add_param("mu1", 124.7, (120.0, 130.0)).unwrap();
        let p5 = m.add_param("s1", 1.8, (0.4, 5.0)).unwrap();
        let p6 = m.add_param("b1", 0.45, (0.01, 5.0)).unwrap();
        assert_eq!([p0, p1, p2, p3, p4, p5, p6], [0, 1, 2, 3, 4, 5, 6]);
    };

    // Model A: Nested (2 components: sig = 3-Gauss AddPdf, bkg = Bernstein)
    let mut m_nested = ParametricModel::new();
    add_common_params(&mut m_nested);
    m_nested
        .add_channel(ParametricChannel::Unbinned {
            name: "ch".into(),
            observables: vec!["x".into()],
            domain: dom.to_vec(),
            components: vec![
                ParamComponent {
                    name: "sig".into(),
                    pdf: make_sig_nested(false),
                    yield_ref: ParamRef::Param(0),
                    is_signal: true,
                },
                ParamComponent {
                    name: "bkg".into(),
                    pdf: make_bern(),
                    yield_ref: ParamRef::Param(1),
                    is_signal: false,
                },
            ],
            data: dataset.clone(),
            masked: false,
            extended: true,
        })
        .expect("add nested channel");

    // Model B: Mathematically equivalent flattened 4-component model
    let mut m_flat = ParametricModel::new();
    add_common_params(&mut m_flat);
    m_flat
        .add_channel(ParametricChannel::Unbinned {
            name: "ch".into(),
            observables: vec!["x".into()],
            domain: dom.to_vec(),
            components: vec![
                ParamComponent {
                    name: "g1".into(),
                    pdf: Pdf::Gaussian(Gaussian {
                        obs_idx: 0,
                        mean: ParamRef::Param(4),
                        sigma: ParamRef::Param(5),
                    }),
                    yield_ref: ParamRef::from_expr_str("@0 * @1", vec![0, 2]).unwrap(),
                    is_signal: true,
                },
                ParamComponent {
                    name: "g2".into(),
                    pdf: Pdf::Gaussian(Gaussian {
                        obs_idx: 0,
                        mean: ParamRef::from_expr_str("@0 + 0.4", vec![4]).unwrap(),
                        sigma: ParamRef::from_expr_str("@0 * 1.8", vec![5]).unwrap(),
                    }),
                    yield_ref: ParamRef::from_expr_str("@0 * @1", vec![0, 3]).unwrap(),
                    is_signal: true,
                },
                ParamComponent {
                    name: "g3".into(),
                    pdf: Pdf::Gaussian(Gaussian {
                        obs_idx: 0,
                        mean: ParamRef::from_expr_str("@0 - 0.6", vec![4]).unwrap(),
                        sigma: ParamRef::from_expr_str("@0 * 3.2", vec![5]).unwrap(),
                    }),
                    yield_ref: ParamRef::from_expr_str("@0 * (1.0 - @1 - @2)", vec![0, 2, 3])
                        .unwrap(),
                    is_signal: true,
                },
                ParamComponent {
                    name: "bkg".into(),
                    pdf: make_bern(),
                    yield_ref: ParamRef::Param(1),
                    is_signal: false,
                },
            ],
            data: dataset.clone(),
            masked: false,
            extended: true,
        })
        .expect("add flat channel");

    // 1. Exact NLL & gradient parity (< 1e-11) between nested PreparedPdf, flat model,
    //    eval_log_norm_batch, and uncached eval_norm_and_grad!
    let eval_p = [2300.0, 17700.0, 0.42, 0.31, 124.85, 1.72, 0.39];
    let (nll_nested, grad_nested) = m_nested.nll_and_grad(&eval_p);
    let (nll_flat, grad_flat) = m_flat.nll_and_grad(&eval_p);
    assert_rel_close("nested vs flat NLL", nll_nested, nll_flat, 1e-12, 1e-11);
    for j in 0..eval_p.len() {
        assert_rel_close(
            &format!("nested vs flat grad[{j}]"),
            grad_nested[j],
            grad_flat[j],
            1e-11,
            1e-10,
        );
    }

    // Check against eval_log_norm_batch on the single extended nested AddPdf (including recursive mode!).
    for recursive in [false, true] {
        let ext_add = Pdf::Add(AddPdf {
            pdfs: vec![make_sig_nested(recursive), make_bern()],
            coeffs: vec![ParamRef::Param(0), ParamRef::Param(1)],
            mode: AddMode::Extended,
        });
        let cols_small: Vec<f64> = dataset.columns[0][..200].to_vec();
        let col_slices = [cols_small.as_slice()];
        let mut g_batch = vec![0.0; eval_p.len()];
        let ll_batch = ext_add
            .eval_log_norm_batch(&col_slices, &dom, &eval_p, None, &mut g_batch)
            .expect("batch nested add");

        let mut ll_ref = 0.0;
        let mut g_ref = vec![0.0; eval_p.len()];
        let mut g_ev = vec![0.0; eval_p.len()];
        for &xv in &cols_small {
            g_ev.fill(0.0);
            let p = ext_add
                .eval_norm_and_grad(&[xv], &dom, &eval_p, &mut g_ev)
                .expect("uncached eval_norm_and_grad");
            ll_ref += p.ln();
            for j in 0..eval_p.len() {
                g_ref[j] += g_ev[j] / p;
            }
        }
        assert_rel_close(
            &format!("batch vs uncached LL (recursive={recursive})"),
            ll_batch,
            ll_ref,
            1e-12,
            1e-11,
        );
        for j in 0..eval_p.len() {
            assert_rel_close(
                &format!("batch vs uncached grad[{j}] (recursive={recursive})"),
                g_batch[j],
                g_ref[j],
                1e-11,
                1e-10,
            );
        }
    }

    // Check central FD on nested ParametricModel.
    for j in 0..eval_p.len() {
        let h = 1e-6 * eval_p[j].abs().max(1.0);
        let mut pp = eval_p;
        let mut pm = eval_p;
        pp[j] += h;
        pm[j] -= h;
        let fd = (m_nested.nll(&pp) - m_nested.nll(&pm)) / (2.0 * h);
        assert_rel_close(
            &format!("nested NLL grad[{j}] vs FD"),
            grad_nested[j],
            fd,
            1e-6,
            1e-6,
        );
    }

    // 2. Speed parity: 20k-event nested AddPdf fit vs flattened 4-component fit!
    let t_flat = Instant::now();
    let fit_flat = fit_parametric(&m_flat, &[], None, &quiet).expect("fit flat 20k");
    let dt_flat = t_flat.elapsed();

    let t_nested = Instant::now();
    let fit_nested = fit_parametric(&m_nested, &[], None, &quiet).expect("fit nested 20k");
    let dt_nested = t_nested.elapsed();

    eprintln!(
        "PDF-07 20k-event 7-param fit: nested={:.2} ms, flat={:.2} ms (ratio={:.2}x)",
        dt_nested.as_secs_f64() * 1e3,
        dt_flat.as_secs_f64() * 1e3,
        dt_nested.as_secs_f64() / dt_flat.as_secs_f64().max(1e-9)
    );

    assert!(fit_flat.converged && fit_nested.converged);
    assert_rel_close(
        "nested vs flat fit NLL",
        fit_nested.nll,
        fit_flat.nll,
        1e-9,
        1e-8,
    );
    for j in 0..eval_p.len() {
        assert_rel_close(
            &format!("nested vs flat fit param[{j}]"),
            fit_nested.values[j],
            fit_flat.values[j],
            1e-5,
            1e-5,
        );
    }
    // Nested AddPdf must no longer suffer the ~4x penalty vs flat!
    assert!(
        dt_nested.as_secs_f64() < dt_flat.as_secs_f64() * 2.5 + 0.05,
        "nested AddPdf fit ({:.2} ms) was too slow vs flat ({:.2} ms)",
        dt_nested.as_secs_f64() * 1e3,
        dt_flat.as_secs_f64() * 1e3
    );

    // 3. Weighted sandwich_covariance on nested AddPdf channel (exercises PreparedPdf in per_event_gradients).
    let n_w = 2000usize;
    let w_vec: Vec<f64> = (0..n_w).map(|i| 0.5 + 0.01 * (i % 10) as f64).collect();
    let w_data = UnbinnedDataset::from_1d("x", dataset.columns[0][..n_w].to_vec())
        .unwrap()
        .with_weights(w_vec)
        .unwrap();
    let mut m_w = ParametricModel::new();
    add_common_params(&mut m_w);
    m_w.add_channel(ParametricChannel::Unbinned {
        name: "wch".into(),
        observables: vec!["x".into()],
        domain: dom.to_vec(),
        components: vec![
            ParamComponent {
                name: "sig".into(),
                pdf: make_sig_nested(false),
                yield_ref: ParamRef::Param(0),
                is_signal: true,
            },
            ParamComponent {
                name: "bkg".into(),
                pdf: make_bern(),
                yield_ref: ParamRef::Param(1),
                is_signal: false,
            },
        ],
        data: w_data.clone(),
        masked: false,
        extended: true,
    })
    .expect("add weighted nested channel");

    let mut m_w_flat = ParametricModel::new();
    add_common_params(&mut m_w_flat);
    m_w_flat
        .add_channel(ParametricChannel::Unbinned {
            name: "wch".into(),
            observables: vec!["x".into()],
            domain: dom.to_vec(),
            components: vec![
                ParamComponent {
                    name: "g1".into(),
                    pdf: Pdf::Gaussian(Gaussian {
                        obs_idx: 0,
                        mean: ParamRef::Param(4),
                        sigma: ParamRef::Param(5),
                    }),
                    yield_ref: ParamRef::from_expr_str("@0 * @1", vec![0, 2]).unwrap(),
                    is_signal: true,
                },
                ParamComponent {
                    name: "g2".into(),
                    pdf: Pdf::Gaussian(Gaussian {
                        obs_idx: 0,
                        mean: ParamRef::from_expr_str("@0 + 0.4", vec![4]).unwrap(),
                        sigma: ParamRef::from_expr_str("@0 * 1.8", vec![5]).unwrap(),
                    }),
                    yield_ref: ParamRef::from_expr_str("@0 * @1", vec![0, 3]).unwrap(),
                    is_signal: true,
                },
                ParamComponent {
                    name: "g3".into(),
                    pdf: Pdf::Gaussian(Gaussian {
                        obs_idx: 0,
                        mean: ParamRef::from_expr_str("@0 - 0.6", vec![4]).unwrap(),
                        sigma: ParamRef::from_expr_str("@0 * 3.2", vec![5]).unwrap(),
                    }),
                    yield_ref: ParamRef::from_expr_str("@0 * (1.0 - @1 - @2)", vec![0, 2, 3])
                        .unwrap(),
                    is_signal: true,
                },
                ParamComponent {
                    name: "bkg".into(),
                    pdf: make_bern(),
                    yield_ref: ParamRef::Param(1),
                    is_signal: false,
                },
            ],
            data: w_data,
            masked: false,
            extended: true,
        })
        .expect("add weighted flat channel");

    // Exact per_event_gradients parity (< 1e-11) between nested PreparedPdf and flat.
    let peg_nested = m_w.channels[0].per_event_gradients(&eval_p).unwrap();
    let peg_flat = m_w_flat.channels[0].per_event_gradients(&eval_p).unwrap();
    assert_eq!(peg_nested.len(), peg_flat.len());
    for (e, ((wn, gn), (wf, gf))) in peg_nested.iter().zip(&peg_flat).enumerate().take(100) {
        assert_eq!(wn, wf);
        for j in 0..eval_p.len() {
            assert_rel_close(
                &format!("per_event_grad[{e}][{j}]"),
                gn[j],
                gf[j],
                1e-11,
                1e-11,
            );
        }
    }

    let asym_opts = ParametricFitOptions {
        asymptotic_error: true,
        ..ParametricFitOptions::default()
    };
    let w_fit = fit_parametric_with(&m_w, &[], None, &asym_opts, &quiet)
        .expect("weighted nested asymptotic_error fit");
    let w_fit_flat = fit_parametric_with(&m_w_flat, &[], None, &asym_opts, &quiet)
        .expect("weighted flat asymptotic_error fit");
    assert!(w_fit.converged && w_fit_flat.converged);
    assert_rel_close(
        "weighted nested vs flat NLL",
        w_fit.nll,
        w_fit_flat.nll,
        1e-9,
        1e-8,
    );
    assert!(w_fit.errors.iter().all(|e| e.is_finite() && *e >= 0.0));
    assert!(w_fit.errors[0] > 0.0 && w_fit.errors[1] > 0.0);
    for j in 0..eval_p.len() {
        assert_rel_close(
            &format!("weighted asymptotic error[{j}]"),
            w_fit.errors[j],
            w_fit_flat.errors[j],
            1e-4,
            1e-4,
        );
    }
}

// ============================================================================
// 3. PDF-15 / PDF-07 / PDF-17 / PDF-18: ParametricShapeBin, SumTwoExp, Prod, ModZ
// ============================================================================

#[test]
fn pdf15_pdf07_parametric_shape_bin_sum_two_exp_prod_modz_prepared() {
    // --- A. ParametricShapeBinPdf (full range, sub-range, and error propagation) ---
    let psb_edges = vec![100.0, 108.0, 118.0, 125.0, 132.0, 142.0, 150.0];
    let psb_pdf = Pdf::ParametricShapeBin(ParametricShapeBinPdf {
        pdf: Box::new(Pdf::Gaussian(Gaussian {
            obs_idx: 0,
            mean: ParamRef::Param(0),
            sigma: ParamRef::Param(1),
        })),
        bin_edges: psb_edges,
    });
    let psb_p = [125.0, 8.0];
    let xs_psb = [103.5, 112.0, 121.5, 127.0, 136.5, 147.0];

    for (label, dom) in [
        ("full-range", [(100.0, 150.0)]),
        ("sub-range", [(110.0, 145.0)]),
    ] {
        let prep = psb_pdf
            .prepare(&dom, &psb_p, true)
            .expect("prepare ParametricShapeBin");
        let mut scratch = PreparedScratch::new(2);
        for &xv in &xs_psb {
            let mut g_prep = vec![0.0; 2];
            let p_prep = prep
                .eval_scaled_and_accum_grad(&[xv], 1.0, &mut scratch, &mut g_prep)
                .expect("eval prepared psb");
            let mut g_ref = vec![0.0; 2];
            let p_ref = psb_pdf
                .eval_norm_and_grad(&[xv], &dom, &psb_p, &mut g_ref)
                .expect("eval ref psb");
            assert_rel_close(
                &format!("PSB({label}) p({xv})"),
                p_prep,
                p_ref,
                1e-12,
                1e-14,
            );
            for j in 0..2 {
                assert_rel_close(
                    &format!("PSB({label}) grad[{j}]({xv})"),
                    g_prep[j],
                    g_ref[j],
                    1e-11,
                    1e-13,
                );
            }
        }
        let mut g_batch = vec![0.0; 2];
        let ll = psb_pdf
            .eval_log_norm_batch(&[&xs_psb], &dom, &psb_p, None, &mut g_batch)
            .expect("psb eval_log_norm_batch");
        for j in 0..2 {
            let h = 1e-6 * psb_p[j];
            let mut pp = psb_p;
            let mut pm = psb_p;
            pp[j] += h;
            pm[j] -= h;
            let fd = (psb_pdf
                .eval_log_norm_batch(&[&xs_psb], &dom, &pp, None, &mut [])
                .unwrap()
                - psb_pdf
                    .eval_log_norm_batch(&[&xs_psb], &dom, &pm, None, &mut [])
                    .unwrap())
                / (2.0 * h);
            assert_rel_close(
                &format!("PSB({label}) batch grad[{j}]"),
                g_batch[j],
                fd,
                1e-6,
                1e-8,
            );
        }
        assert!(ll.is_finite());
    }
    // Inner integral error (sigma = 0) must propagate cleanly, NEVER be swallowed as 0.0.
    assert!(psb_pdf
        .prepare(&[(100.0, 150.0)], &[125.0, 0.0], true)
        .is_err());
    assert!(psb_pdf
        .eval_log_norm_batch(&[&xs_psb], &[(100.0, 150.0)], &[125.0, 0.0], None, &mut [])
        .is_err());

    // --- B. SumTwoExpPdf ---
    let s2e_pdf = Pdf::SumTwoExp(SumTwoExpPdf::new(
        0,
        ParamRef::Param(0),
        ParamRef::Param(1),
        ParamRef::Param(2),
    ));
    assert!(
        !s2e_pdf.has_constant_norm(1),
        "SumTwoExpPdf::has_constant_norm contract must remain false"
    );
    let s2e_dom = [(100.0, 150.0)];
    let s2e_p = [-0.08, -0.02, 0.4];
    let mut g_s2e_batch = vec![0.0; 3];
    let ll_s2e = s2e_pdf
        .eval_log_norm_batch(&[&xs_psb], &s2e_dom, &s2e_p, None, &mut g_s2e_batch)
        .expect("SumTwoExp batch");
    let mut ll_s2e_ref = 0.0;
    let mut g_s2e_ref = [0.0; 3];
    for &xv in &xs_psb {
        let mut g_ev = vec![0.0; 3];
        let p = s2e_pdf
            .eval_norm_and_grad(&[xv], &s2e_dom, &s2e_p, &mut g_ev)
            .unwrap();
        ll_s2e_ref += p.ln();
        for j in 0..3 {
            g_s2e_ref[j] += g_ev[j] / p;
        }
    }
    assert_rel_close("SumTwoExp LL", ll_s2e, ll_s2e_ref, 1e-12, 1e-12);
    for j in 0..3 {
        assert_rel_close(
            &format!("SumTwoExp grad[{j}]"),
            g_s2e_batch[j],
            g_s2e_ref[j],
            1e-11,
            1e-11,
        );
    }

    // --- C. ModZPdf (both plain BWZRedux and BWZRedux x Bernstein with xmin/xmax=None) ---
    let modz_bern = Pdf::ModZ(ModZPdf {
        obs_idx: 0,
        a: ParamRef::Param(0),
        b: ParamRef::Param(1),
        c: ParamRef::Param(2),
        m: ParamRef::Const(91.2),
        w: ParamRef::Const(2.5),
        bern_coeffs: vec![ParamRef::Param(3), ParamRef::Param(4)],
        xmin: None,
        xmax: None,
    });
    let mz_dom = [(110.0, 150.0)];
    let mz_p = [-0.015, -0.0001, 2.0, 0.08, -0.04];
    let xs_mz = [112.0, 118.5, 125.0, 134.0, 146.5];
    let mut g_mz_batch = vec![0.0; 5];
    let ll_mz = modz_bern
        .eval_log_norm_batch(&[&xs_mz], &mz_dom, &mz_p, None, &mut g_mz_batch)
        .expect("ModZ x Bernstein batch");
    let mut ll_mz_ref = 0.0;
    let mut g_mz_ref = [0.0; 5];
    for &xv in &xs_mz {
        let mut g_ev = vec![0.0; 5];
        let p = modz_bern
            .eval_norm_and_grad(&[xv], &mz_dom, &mz_p, &mut g_ev)
            .unwrap();
        ll_mz_ref += p.ln();
        for j in 0..5 {
            g_mz_ref[j] += g_ev[j] / p;
        }
    }
    assert_rel_close("ModZ x Bernstein LL", ll_mz, ll_mz_ref, 1e-12, 1e-12);
    for j in 0..5 {
        assert_rel_close(
            &format!("ModZ x Bernstein grad[{j}]"),
            g_mz_batch[j],
            g_mz_ref[j],
            1e-11,
            1e-11,
        );
    }

    // --- D. ProdPdf (disjoint 2D with nested AddPdf, conditional 2D, and overlapping 1D AddPdf*Gauss) ---
    let add_x = Pdf::Add(AddPdf {
        pdfs: vec![
            Pdf::Gaussian(Gaussian {
                obs_idx: 0,
                mean: ParamRef::Param(0),
                sigma: ParamRef::Param(1),
            }),
            Pdf::Exponential(Exponential {
                obs_idx: 0,
                lambda: ParamRef::Param(2),
            }),
        ],
        coeffs: vec![ParamRef::Param(3)],
        mode: AddMode::Fractions { recursive: false },
    });
    let prod_2d = Pdf::Prod(ProdPdf::factorized(vec![
        add_x.clone(),
        Pdf::Gaussian(Gaussian {
            obs_idx: 1,
            mean: ParamRef::Param(4),
            sigma: ParamRef::Const(0.25),
        }),
    ]));
    let dom_2d = [(100.0, 150.0), (0.0, 1.0)];
    let p_2d = [125.0, 2.0, -0.03, 0.35, 0.5];
    let col_x = [110.0, 123.5, 125.2, 128.0, 142.0];
    let col_y = [0.2, 0.45, 0.55, 0.7, 0.85];
    let mut g_2d = vec![0.0; 5];
    let ll_2d = prod_2d
        .eval_log_norm_batch(&[&col_x, &col_y], &dom_2d, &p_2d, None, &mut g_2d)
        .expect("ProdPdf 2D batch");
    let mut ll_2d_ref = 0.0;
    let mut g_2d_ref = [0.0; 5];
    for e in 0..col_x.len() {
        let mut g_ev = vec![0.0; 5];
        let p = prod_2d
            .eval_norm_and_grad(&[col_x[e], col_y[e]], &dom_2d, &p_2d, &mut g_ev)
            .unwrap();
        ll_2d_ref += p.ln();
        for j in 0..5 {
            g_2d_ref[j] += g_ev[j] / p;
        }
    }
    assert_rel_close("ProdPdf 2D LL", ll_2d, ll_2d_ref, 1e-12, 1e-12);
    for j in 0..5 {
        assert_rel_close(
            &format!("ProdPdf 2D grad[{j}]"),
            g_2d[j],
            g_2d_ref[j],
            1e-11,
            1e-11,
        );
    }

    // Overlapping 1D ProdPdf: AddPdf(x) * Gaussian(x)
    let prod_ov = Pdf::Prod(ProdPdf {
        factors: vec![
            ProdFactor {
                pdf: add_x,
                conditional_obs: None,
            },
            ProdFactor {
                pdf: Pdf::Gaussian(Gaussian {
                    obs_idx: 0,
                    mean: ParamRef::Param(4),
                    sigma: ParamRef::Const(12.0),
                }),
                conditional_obs: None,
            },
        ],
    });
    let dom_ov = [(100.0, 150.0)];
    let p_ov = [125.0, 2.0, -0.03, 0.4, 126.0];
    let mut g_ov = vec![0.0; 5];
    let ll_ov = prod_ov
        .eval_log_norm_batch(&[&col_x], &dom_ov, &p_ov, None, &mut g_ov)
        .expect("overlapping ProdPdf batch");
    let mut ll_ov_ref = 0.0;
    let mut g_ov_ref = [0.0; 5];
    for &xv in &col_x {
        let mut g_ev = vec![0.0; 5];
        let p = prod_ov
            .eval_norm_and_grad(&[xv], &dom_ov, &p_ov, &mut g_ev)
            .unwrap();
        ll_ov_ref += p.ln();
        for j in 0..5 {
            g_ov_ref[j] += g_ev[j] / p;
        }
    }
    assert_rel_close("ProdPdf overlap LL", ll_ov, ll_ov_ref, 1e-12, 1e-12);
    for j in 0..5 {
        assert_rel_close(
            &format!("ProdPdf overlap grad[{j}]"),
            g_ov[j],
            g_ov_ref[j],
            1e-10,
            1e-10,
        );
    }
}

// ============================================================================
// 4. PDF-11: Fast Cached FFT-Conv + Analytic Child-Derivative Convolutions
// ============================================================================

#[test]
fn pdf11_fft_conv_analytic_child_derivs_clone_cache_and_domain_guard() {
    let dom = [(100.0_f64, 150.0_f64)];
    let bw = Pdf::BreitWigner(BreitWigner {
        obs_idx: 0,
        mean: ParamRef::Param(0),
        width: ParamRef::Param(1),
    });
    let gauss = Pdf::Gaussian(Gaussian {
        obs_idx: 0,
        mean: ParamRef::Const(0.0),
        sigma: ParamRef::Param(2),
    });
    let fft_bw = FftConvPdf::new(0, bw, gauss)
        .with_n_bins(2048)
        .with_buffer_fraction(0.15);
    let params = [125.0, 2.5, 1.8];

    // 1. Analytic child-derivative gradients vs central FD (< 1e-6 relative) across all 3 buffer strategies.
    for strat in [
        BufferStrategy::Extend,
        BufferStrategy::Mirror,
        BufferStrategy::Flat,
    ] {
        let fft_s = fft_bw.clone().with_buffer_strategy(strat);
        for &xv in &[118.0_f64, 123.5, 125.0, 127.5, 134.0] {
            let mut g = vec![0.0; 3];
            let p0 = fft_s.density_and_grad(xv, dom[0], &params, &mut g).unwrap();
            assert!(p0 > 0.0 && p0.is_finite());
            for j in 0..3 {
                let h = 1e-5 * params[j].abs().max(1e-2);
                let mut pp = params;
                let mut pm = params;
                pp[j] += h;
                pm[j] -= h;
                let fd = (fft_s.density(xv, dom[0], &pp).unwrap()
                    - fft_s.density(xv, dom[0], &pm).unwrap())
                    / (2.0 * h);
                assert_rel_close(
                    &format!("FftConv({strat:?}) grad[{j}] at x={xv}"),
                    g[j],
                    fd,
                    1e-6,
                    1e-7,
                );
            }
        }
    }

    // 2. Shared parameter affecting BOTH physics and resolution!
    let shared_fft = FftConvPdf::new(
        0,
        Pdf::Gaussian(Gaussian {
            obs_idx: 0,
            mean: ParamRef::Const(125.0),
            sigma: ParamRef::Param(0),
        }),
        Pdf::Gaussian(Gaussian {
            obs_idx: 0,
            mean: ParamRef::Const(0.0),
            sigma: ParamRef::from_expr_str("0.75 * @0", vec![0]).unwrap(),
        }),
    )
    .with_n_bins(2048)
    .with_buffer_fraction(0.2);
    for &xv in &[120.0_f64, 125.0, 129.0] {
        let mut g = vec![0.0; 1];
        let _ = shared_fft
            .density_and_grad(xv, dom[0], &[2.0], &mut g)
            .unwrap();
        let h = 1e-5;
        let fd = (shared_fft.density(xv, dom[0], &[2.0 + h]).unwrap()
            - shared_fft.density(xv, dom[0], &[2.0 - h]).unwrap())
            / (2.0 * h);
        assert_rel_close(
            &format!("FftConv shared-param grad at x={xv}"),
            g[0],
            fd,
            1e-6,
            1e-7,
        );
    }

    // 3. bin_integrals_and_grad analytic gradients vs central FD (< 1e-6 relative).
    let bin_edges = [100.0, 115.0, 122.0, 125.0, 128.0, 135.0, 150.0];
    let (probs, grads) = fft_bw.bin_integrals_and_grad(&bin_edges, &params).unwrap();
    for j in 0..3 {
        let h = 1e-5 * params[j].abs().max(1e-2);
        let mut pp = params;
        let mut pm = params;
        pp[j] += h;
        pm[j] -= h;
        let (p_plus, _) = fft_bw.bin_integrals_and_grad(&bin_edges, &pp).unwrap();
        let (p_minus, _) = fft_bw.bin_integrals_and_grad(&bin_edges, &pm).unwrap();
        for b in 0..probs.len() {
            let fd = (p_plus[b] - p_minus[b]) / (2.0 * h);
            assert_rel_close(
                &format!("FftConv bin_grad[{b}][{j}]"),
                grads[b][j],
                fd,
                1e-6,
                1e-7,
            );
        }
    }

    // 4. Cache preserved across Clone AND properly invalidated by builder mutations + PDF-02 intact.
    let fft_exp_01 = FftConvPdf::new(
        0,
        Pdf::Exponential(Exponential {
            obs_idx: 0,
            lambda: ParamRef::Const(-0.1),
        }),
        Pdf::Gaussian(Gaussian {
            obs_idx: 0,
            mean: ParamRef::Const(0.0),
            sigma: ParamRef::Const(3.0),
        }),
    )
    .with_n_bins(16_384)
    .with_buffer_fraction(0.1);

    // Warm the cache on fft_exp_01
    let p149_orig = fft_exp_01.density(149.0, dom[0], &[]).unwrap();
    assert_rel_close(
        "PDF-02 bufFrac=0.1 p(149)",
        p149_orig,
        0.013_952_141_63,
        2e-3,
        1e-5,
    );

    // Clone preserves warm cache (1000 evals on clone take < 5 ms locally, vs ~5+ s uncached).
    let fft_cloned = fft_exp_01.clone();
    let t_clone_eval = Instant::now();
    for _ in 0..1000 {
        let v = fft_cloned.density(149.0, dom[0], &[]).unwrap();
        assert_eq!(v, p149_orig);
    }
    let dt_clone = t_clone_eval.elapsed();
    assert!(
        dt_clone.as_secs_f64() < 0.20,
        "cloned FftConvPdf did not preserve warm cache (1000 evals took {:.2} ms)",
        dt_clone.as_secs_f64() * 1e3
    );

    // Builder mutation on clone invalidates cache properly and reproduces RooFit bufFrac=0.2 oracle!
    let fft_02 = fft_exp_01.clone().with_buffer_fraction(0.2);
    let p149_02 = fft_02.density(149.0, dom[0], &[]).unwrap();
    assert_rel_close(
        "PDF-02 bufFrac=0.2 p(149)",
        p149_02,
        0.004_000_687_608,
        2e-3,
        1e-5,
    );

    // 5. eval_unnorm_and_grad never returns 0.0 or depends on cache history when norm_domain is None.
    assert!(
        fft_exp_01
            .try_eval_unnorm_and_grad(&[125.0], &[], &mut [])
            .is_err(),
        "try_eval_unnorm_and_grad must error when norm_domain is None even with warm cache"
    );
    assert!(
        fft_exp_01
            .eval_unnorm_and_grad(&[125.0], &[], &mut [])
            .is_nan(),
        "eval_unnorm_and_grad must return NaN (not 0.0) when norm_domain is None"
    );
    let fft_with_dom = fft_exp_01.clone().with_norm_domain(100.0, 150.0);
    let v_unnorm = fft_with_dom
        .try_eval_unnorm_and_grad(&[149.0], &[], &mut [])
        .unwrap();
    assert_rel_close("FftConv with norm_domain", v_unnorm, p149_orig, 1e-13, 0.0);

    // 6. Benchmark 20k-event BW⊗Gauss + Exponential unbinned fit (PDF-11 end-to-end speed).
    let mut rng_fft = Rng::new(11_2026);
    let bw_fit_sig = Pdf::FftConv(Box::new(
        FftConvPdf::new(
            0,
            Pdf::BreitWigner(BreitWigner {
                obs_idx: 0,
                mean: ParamRef::Param(2),
                width: ParamRef::Param(3),
            }),
            Pdf::Gaussian(Gaussian {
                obs_idx: 0,
                mean: ParamRef::Const(0.0),
                sigma: ParamRef::Param(4),
            }),
        )
        .with_n_bins(2048)
        .with_buffer_fraction(0.15),
    ));
    let exp_fit_bkg = Pdf::Exponential(Exponential {
        obs_idx: 0,
        lambda: ParamRef::Param(5),
    });
    let fft_mix = Pdf::Add(AddPdf {
        pdfs: vec![bw_fit_sig.clone(), exp_fit_bkg.clone()],
        coeffs: vec![ParamRef::Param(0), ParamRef::Param(1)],
        mode: AddMode::Extended,
    });
    let fft_true = [4000.0, 16000.0, 125.0, 2.2, 1.5, -0.03];
    let fft_cols = fft_mix
        .sample(&dom, &fft_true, 20_000, &mut rng_fft)
        .unwrap();
    let fft_ds = UnbinnedDataset::from_columns(vec!["x".into()], fft_cols).unwrap();
    let mut m_fft = ParametricModel::new();
    let f_ns = m_fft.add_poi("ns", 3500.0, (10.0, 50_000.0)).unwrap();
    let f_nb = m_fft.add_param("nb", 16500.0, (100.0, 50_000.0)).unwrap();
    let _f_mu = m_fft.add_param("mu", 124.5, (118.0, 132.0)).unwrap();
    let _f_gam = m_fft.add_param("gam", 2.6, (0.3, 10.0)).unwrap();
    let _f_sig = m_fft.add_param("sig", 1.8, (0.3, 10.0)).unwrap();
    let _f_lam = m_fft.add_param("lam", -0.02, (-0.2, 0.1)).unwrap();
    m_fft
        .add_channel(ParametricChannel::Unbinned {
            name: "fft_ch".into(),
            observables: vec!["x".into()],
            domain: dom.to_vec(),
            components: vec![
                ParamComponent {
                    name: "sig".into(),
                    pdf: bw_fit_sig,
                    yield_ref: ParamRef::Param(f_ns),
                    is_signal: true,
                },
                ParamComponent {
                    name: "bkg".into(),
                    pdf: exp_fit_bkg,
                    yield_ref: ParamRef::Param(f_nb),
                    is_signal: false,
                },
            ],
            data: fft_ds,
            masked: false,
            extended: true,
        })
        .unwrap();
    let t_fft = Instant::now();
    let fit_fft = fit_parametric(&m_fft, &[], None, &quiet).expect("fit 20k BW*Gauss + Exp");
    let dt_fft = t_fft.elapsed();
    eprintln!(
        "PDF-11 20k-event BW⊗Gauss + Exp (n_bins=2048) fit: {:.2} ms (converged={})",
        dt_fft.as_secs_f64() * 1e3,
        fit_fft.converged
    );
    assert!(fit_fft.converged);
    assert!((fit_fft.values[2] - 125.0).abs() < 0.25);
}

// ============================================================================
// 5. PDF-14: Fast High-Accuracy Landau PDF vs Independent Contour Oracle
// ============================================================================

/// Independent reference steepest-descent contour integral for standard Landau (used strictly as
/// an independent test oracle for `PDF-14`).
fn oracle_landau_contour(lam: f64) -> (f64, f64, f64) {
    let log_g = |s: f64| -> f64 {
        let t = PI - s;
        if t < 1e-6 {
            let t2 = t * t;
            -1.0 + 0.5 * t2 + (1.0 / 36.0) * t2 * t2
        } else {
            let (sn, cs) = s.sin_cos();
            t * (cs / sn) + (t / sn).ln()
        }
    };
    let find_s = |target: f64| -> f64 {
        if target <= -1.0 {
            return PI;
        }
        let mut lo = 1e-15_f64;
        let mut hi = PI - 1e-15_f64;
        for _ in 0..80 {
            let mid = 0.5 * (lo + hi);
            if log_g(mid) > target {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        0.5 * (lo + hi)
    };
    let s_min = find_s(lam + 6.7);
    let s_steep = find_s(lam + 2.5);
    let s_mid = find_s(lam);
    let s_q1 = find_s(lam - 6.0);
    let s_q2 = find_s(lam - 18.0);
    let s_max = find_s(lam - 42.0);
    let s_tail = if lam < -1.0 {
        (PI - 5.0 * (0.5 * (lam + 1.0)).exp()).clamp(s_min, PI)
    } else {
        s_min
    };
    let mut cands = vec![s_min, s_steep, s_tail, s_mid, s_q1, s_q2, s_max];
    cands.sort_by(f64::total_cmp);
    cands.dedup_by(|a, b| (*a - *b).abs() <= 1e-15);

    let inv_pi = 1.0 / PI;
    let mut pdf = 0.0;
    let mut dpdf = 0.0;
    let mut cdf = (PI - s_max) * inv_pi;
    let mut ccdf = s_min * inv_pi;

    for w in cands.windows(2) {
        let a = w[0];
        let b = w[1];
        if b <= a {
            continue;
        }
        if b > 3.0 * a {
            let la = a.ln();
            let lb = b.ln();
            pdf += gauss_legendre_64(la, lb, |ls| {
                let s = ls.exp();
                let lu = log_g(s) - lam;
                if lu < 7.0 {
                    let u = lu.exp();
                    s * inv_pi * u * (-u).exp()
                } else {
                    0.0
                }
            });
            dpdf += gauss_legendre_64(la, lb, |ls| {
                let s = ls.exp();
                let lu = log_g(s) - lam;
                if lu < 7.0 {
                    let u = lu.exp();
                    s * inv_pi * u * (u - 1.0) * (-u).exp()
                } else {
                    0.0
                }
            });
            cdf += gauss_legendre_64(la, lb, |ls| {
                let s = ls.exp();
                let lu = log_g(s) - lam;
                if lu < 7.0 {
                    s * inv_pi * (-lu.exp()).exp()
                } else {
                    0.0
                }
            });
            ccdf += gauss_legendre_64(la, lb, |ls| {
                let s = ls.exp();
                let lu = log_g(s) - lam;
                if lu < 7.0 {
                    s * inv_pi * (-(-lu.exp()).exp_m1())
                } else {
                    s * inv_pi
                }
            });
        } else {
            pdf += gauss_legendre_64(a, b, |s| {
                let lu = log_g(s) - lam;
                if lu < 7.0 {
                    let u = lu.exp();
                    inv_pi * u * (-u).exp()
                } else {
                    0.0
                }
            });
            dpdf += gauss_legendre_64(a, b, |s| {
                let lu = log_g(s) - lam;
                if lu < 7.0 {
                    let u = lu.exp();
                    inv_pi * u * (u - 1.0) * (-u).exp()
                } else {
                    0.0
                }
            });
            cdf += gauss_legendre_64(a, b, |s| {
                let lu = log_g(s) - lam;
                if lu < 7.0 {
                    inv_pi * (-lu.exp()).exp()
                } else {
                    0.0
                }
            });
            ccdf += gauss_legendre_64(a, b, |s| {
                let lu = log_g(s) - lam;
                if lu < 7.0 {
                    inv_pi * (-(-lu.exp()).exp_m1())
                } else {
                    inv_pi
                }
            });
        }
    }
    let cdf_out = if lam > 0.0 {
        (1.0 - ccdf).clamp(0.0, 1.0)
    } else {
        cdf.clamp(0.0, 1.0)
    };
    (pdf.max(0.0), dpdf, cdf_out)
}

#[test]
fn pdf14_landau_chebyshev_accuracy_left_tail_and_speed() {
    // 1. Verify < 1e-12 relative accuracy across [-7.5, 1000.0] vs independent GL64 contour oracle.
    let mut test_lams = Vec::new();
    for i in 0..=400 {
        test_lams.push(-7.5 + 37.5 * (i as f64 / 400.0));
    }
    for i in 0..=150 {
        let t = (30.0_f64).ln() + ((1000.0_f64).ln() - (30.0_f64).ln()) * (i as f64 / 150.0);
        test_lams.push(t.exp());
    }
    for &lam in &test_lams {
        let (p_ref, dp_ref, c_ref) = oracle_landau_contour(lam);
        let (p_got, dp_got, c_got) = landau_pdf_deriv_cdf(lam);
        assert_eq!(landau_pdf(lam), p_got);
        assert_eq!(landau_pdf_and_deriv(lam), (p_got, dp_got));
        assert_eq!(landau_cdf(lam), c_got);

        let rel_p = (p_got - p_ref).abs() / p_ref.abs().max(1e-300);
        let rel_dp = (dp_got - dp_ref).abs() / dp_ref.abs().max(p_ref).max(1e-300);
        let rel_c = if lam <= 0.0 {
            (c_got - c_ref).abs() / c_ref.abs().max(1e-300)
        } else {
            ((1.0 - c_got) - (1.0 - c_ref)).abs() / (1.0 - c_ref).abs().max(1e-300)
        };
        assert!(rel_p < 1e-12, "PDF-14 pdf rel err {rel_p:.3e} at lam={lam}");
        assert!(
            rel_dp < 1e-12,
            "PDF-14 dpdf rel err {rel_dp:.3e} at lam={lam}"
        );
        assert!(rel_c < 1e-11, "PDF-14 cdf rel err {rel_c:.3e} at lam={lam}");
    }

    // 2. Smooth PDF-08 deep left tail around lam = -5, -6, -7, -7.5, -10.
    assert_rel_close(
        "PDF-08 landau(-5)",
        landau_pdf(-5.0),
        5.729_968_270_573e-24,
        1e-9,
        0.0,
    );
    assert_rel_close(
        "PDF-08 landau(-6)",
        landau_pdf(-6.0),
        1.705_107_444_785e-64,
        1e-9,
        0.0,
    );
    let (lp_m10, dlp_m10) = landau_log_pdf_and_deriv(-10.0);
    assert!(lp_m10.is_finite() && lp_m10 < -8000.0 && dlp_m10 > 0.0);
    let (lp_above, dlp_above) = landau_log_pdf_and_deriv(-7.499);
    let (lp_below, dlp_below) = landau_log_pdf_and_deriv(-7.501);
    let fd_seam = (lp_above - lp_below) / 0.002;
    assert_rel_close(
        "PDF-08 seam deriv at -7.5",
        0.5 * (dlp_above + dlp_below),
        fd_seam,
        1e-3,
        1e-3,
    );

    // 3. Benchmark 20k-event unbinned Landau fit vs BifurGauss fit.
    let dom = [(0.0_f64, 100.0_f64)];
    let landau_pdf_ast = Pdf::Landau(Landau {
        obs_idx: 0,
        mpv: ParamRef::Param(0),
        sigma: ParamRef::Param(1),
    });
    let mut rng = Rng::new(14_2026);
    let cols = landau_pdf_ast
        .sample(&dom, &[20.0, 3.0], 20_000, &mut rng)
        .expect("sample 20k Landau events");
    let data = UnbinnedDataset::from_columns(vec!["x".into()], cols).unwrap();

    let mut m_landau = ParametricModel::new();
    let i_mpv = m_landau.add_poi("mpv", 22.0, (5.0, 50.0)).unwrap();
    let i_sig = m_landau.add_param("sigma", 4.0, (0.2, 20.0)).unwrap();
    m_landau
        .add_channel(ParametricChannel::Unbinned {
            name: "lch".into(),
            observables: vec!["x".into()],
            domain: dom.to_vec(),
            components: vec![ParamComponent {
                name: "landau".into(),
                pdf: Pdf::Landau(Landau {
                    obs_idx: 0,
                    mpv: ParamRef::Param(i_mpv),
                    sigma: ParamRef::Param(i_sig),
                }),
                yield_ref: ParamRef::Const(1.0),
                is_signal: true,
            }],
            data: data.clone(),
            masked: false,
            extended: false,
        })
        .unwrap();

    let mut m_bifur = ParametricModel::new();
    let b_mu = m_bifur.add_poi("mu", 22.0, (5.0, 50.0)).unwrap();
    let b_sl = m_bifur.add_param("sl", 4.0, (0.2, 30.0)).unwrap();
    let b_sr = m_bifur.add_param("sr", 8.0, (0.2, 50.0)).unwrap();
    m_bifur
        .add_channel(ParametricChannel::Unbinned {
            name: "bch".into(),
            observables: vec!["x".into()],
            domain: dom.to_vec(),
            components: vec![ParamComponent {
                name: "bifur".into(),
                pdf: Pdf::BifurGauss(BifurGauss {
                    obs_idx: 0,
                    mean: ParamRef::Param(b_mu),
                    sigma_l: ParamRef::Param(b_sl),
                    sigma_r: ParamRef::Param(b_sr),
                }),
                yield_ref: ParamRef::Const(1.0),
                is_signal: true,
            }],
            data,
            masked: false,
            extended: false,
        })
        .unwrap();

    let t_l = Instant::now();
    let fit_l = fit_parametric(&m_landau, &[], None, &quiet).expect("fit 20k Landau");
    let dt_l = t_l.elapsed();

    let t_b = Instant::now();
    let fit_b = fit_parametric(&m_bifur, &[], None, &quiet).expect("fit 20k BifurGauss");
    let dt_b = t_b.elapsed();

    eprintln!(
        "PDF-14 20k-event fit: Landau={:.2} ms, BifurGauss={:.2} ms",
        dt_l.as_secs_f64() * 1e3,
        dt_b.as_secs_f64() * 1e3
    );

    assert!(fit_l.converged && fit_b.converged);
    assert!((fit_l.values[0] - 20.0).abs() < 0.2);
    assert!((fit_l.values[1] - 3.0).abs() < 0.2);
    // Previously ~700 ms wall / 4.27 s CPU (25x slower than BifurGauss); ~11 ms locally (< 1.0 s on busy CI).
    assert!(
        dt_l.as_secs_f64() < 1.0,
        "PDF-14 20k-event Landau fit took {:.2} ms (expected < 1000 ms)",
        dt_l.as_secs_f64() * 1e3
    );
}

// ============================================================================
// 6. PAR-18: Parametric Fitter Fast Path, Binned Scratch & MultiDim Parity
// ============================================================================

#[test]
fn par18_parametric_profile_fast_path_binned_scratch_and_multidim_parity() {
    let dom = [(100.0_f64, 150.0_f64)];
    let mut rng = Rng::new(18_2026);

    // 2-POI Gaussian signal + Exponential background model (unbinned + binned parametric channels).
    let sig_pdf = Pdf::Gaussian(Gaussian {
        obs_idx: 0,
        mean: ParamRef::Param(2),
        sigma: ParamRef::Const(2.0),
    });
    let bkg_pdf = Pdf::Exponential(Exponential {
        obs_idx: 0,
        lambda: ParamRef::Param(3),
    });
    let mix_pdf = Pdf::Add(AddPdf {
        pdfs: vec![sig_pdf.clone(), bkg_pdf.clone()],
        coeffs: vec![ParamRef::Param(0), ParamRef::Param(1)],
        mode: AddMode::Extended,
    });
    let true_p = [180.0, 1200.0, 125.0, -0.035];
    let unb_cols = mix_pdf.sample(&dom, &true_p, 1380, &mut rng).unwrap();

    let edges: Vec<f64> = (0..=50).map(|i| 100.0 + i as f64).collect();
    let (p_sig_b, _) = sig_pdf.bin_integrals_and_grad(&edges, &true_p).unwrap();
    let (p_bkg_b, _) = bkg_pdf.bin_integrals_and_grad(&edges, &true_p).unwrap();
    let counts: Vec<f64> = (0..50)
        .map(|b| (180.0 * p_sig_b[b] + 1200.0 * p_bkg_b[b]).round().max(1.0))
        .collect();

    let mut model = ParametricModel::new();
    let i_ns = model.add_poi("ns", 150.0, (0.0, 1000.0)).unwrap();
    let i_nb = model.add_param("nb", 1100.0, (50.0, 5000.0)).unwrap();
    let _i_mu = model.add_poi("mu", 124.5, (118.0, 132.0)).unwrap();
    let _i_lam = model.add_param("lam", -0.025, (-0.2, 0.1)).unwrap();
    model
        .add_channel(ParametricChannel::Unbinned {
            name: "unb".into(),
            observables: vec!["x".into()],
            domain: dom.to_vec(),
            components: vec![
                ParamComponent {
                    name: "sig".into(),
                    pdf: sig_pdf.clone(),
                    yield_ref: ParamRef::Param(i_ns),
                    is_signal: true,
                },
                ParamComponent {
                    name: "bkg".into(),
                    pdf: bkg_pdf.clone(),
                    yield_ref: ParamRef::Param(i_nb),
                    is_signal: false,
                },
            ],
            data: UnbinnedDataset::from_columns(vec!["x".into()], unb_cols).unwrap(),
            masked: false,
            extended: true,
        })
        .unwrap();
    model
        .add_channel(ParametricChannel::BinnedParametric {
            name: "bin".into(),
            observable: "x".into(),
            bin_edges: edges,
            components: vec![
                ParamComponent {
                    name: "sig".into(),
                    pdf: sig_pdf,
                    yield_ref: ParamRef::Param(i_ns),
                    is_signal: true,
                },
                ParamComponent {
                    name: "bkg".into(),
                    pdf: bkg_pdf,
                    yield_ref: ParamRef::Param(i_nb),
                    is_signal: false,
                },
            ],
            data: BinnedParametricData {
                observable_name: "x".into(),
                bin_edges: (0..=50).map(|i| 100.0 + i as f64).collect(),
                counts,
                sumw2: None,
            },
            masked: false,
        })
        .unwrap();

    // 1. Verify compute_covariance: false profile fits match compute_covariance: true NLL to < 1e-8!
    let opts_cov = ParametricFitOptions {
        compute_covariance: true,
        ..ParametricFitOptions::default()
    };
    let opts_nocov = ParametricFitOptions {
        compute_covariance: false,
        ..ParametricFitOptions::default()
    };
    let mut dt_cov_total = 0.0_f64;
    let mut dt_nocov_total = 0.0_f64;
    let mut skipped_hessian = 0usize;
    for &ns_fixed in &[40.0_f64, 100.0, 180.0, 260.0] {
        let fixed = vec![("ns".to_string(), ns_fixed)];
        let tc = Instant::now();
        let r_cov = fit_parametric_with(&model, &fixed, None, &opts_cov, &quiet)
            .expect("fit with covariance");
        dt_cov_total += tc.elapsed().as_secs_f64();
        let tnc = Instant::now();
        let r_nocov = fit_parametric_with(&model, &fixed, None, &opts_nocov, &quiet)
            .expect("fit without covariance");
        dt_nocov_total += tnc.elapsed().as_secs_f64();
        assert!(r_cov.converged, "cov fit failed at ns={ns_fixed}");
        assert!(r_nocov.converged, "nocov fit failed at ns={ns_fixed}");
        if r_nocov.eigenvalues.iter().all(|v| v.is_nan()) {
            skipped_hessian += 1;
        }
        assert_rel_close(
            &format!("PAR-18 NLL at ns={ns_fixed}"),
            r_nocov.nll,
            r_cov.nll,
            1e-9,
            1e-8,
        );
    }
    assert!(
        skipped_hessian >= 2,
        "PAR-18 expected compute_covariance: false to skip FD Hessian on clean L-BFGS-B fits (skipped {skipped_hessian}/4)"
    );
    // Also verify boundary fit at ns = 0.0 (with unidentifiable signal mean mu fixed).
    {
        let fixed0 = vec![("ns".to_string(), 0.0), ("mu".to_string(), 125.0)];
        let r_cov0 = fit_parametric_with(&model, &fixed0, None, &opts_cov, &quiet)
            .expect("boundary fit with covariance");
        let r_nocov0 = fit_parametric_with(&model, &fixed0, None, &opts_nocov, &quiet)
            .expect("boundary fit without covariance");
        assert!(r_cov0.converged && r_nocov0.converged);
        assert_rel_close("PAR-18 NLL at ns=0", r_nocov0.nll, r_cov0.nll, 1e-9, 1e-8);
    }
    eprintln!(
        "PAR-18 4x conditional fits: cov={:.2} ms, no-cov={:.2} ms ({:.2}x faster)",
        dt_cov_total * 1e3,
        dt_nocov_total * 1e3,
        dt_cov_total / dt_nocov_total.max(1e-9)
    );

    // 2. Verify multidim_grid_parametric matches profile_nll_1d_parametric and singles_parametric.
    let specs = vec![ParametricPoiSpec {
        name: "ns".into(),
        min: 120.0,
        max: 240.0,
        n_points: 7,
    }];
    let grid =
        multidim_grid_parametric(&model, &specs, &[], &quiet).expect("multidim_grid_parametric 1D");
    let prof = profile_nll_1d_parametric(&model, "ns", &grid.axes[0], &[], &quiet)
        .expect("profile_nll_1d_parametric");
    let singles =
        singles_parametric(&model, &["ns".to_string()], &[], &quiet).expect("singles_parametric");

    assert_eq!(grid.points.len(), prof.len());
    for (gp, &(_, td_prof, conv_prof)) in grid.points.iter().zip(&prof) {
        assert!(gp.converged && conv_prof);
        assert_rel_close(
            "PAR-18 grid vs profile 2dNLL",
            gp.two_delta_nll,
            td_prof,
            1e-7,
            1e-7,
        );
    }
    assert_eq!(grid.singles.len(), 1);
    assert_rel_close(
        "PAR-18 singles lo_68",
        grid.singles[0].lo_68,
        singles[0].lo_68,
        1e-7,
        1e-6,
    );
    assert_rel_close(
        "PAR-18 singles hi_68",
        grid.singles[0].hi_68,
        singles[0].hi_68,
        1e-7,
        1e-6,
    );
    assert_rel_close(
        "PAR-18 singles lo_95",
        grid.singles[0].lo_95,
        singles[0].lo_95,
        1e-7,
        1e-6,
    );
    assert_rel_close(
        "PAR-18 singles hi_95",
        grid.singles[0].hi_95,
        singles[0].hi_95,
        1e-7,
        1e-6,
    );

    // 3. Verify thread-local binned scratch produces identical results under Rayon concurrency.
    let pts: Vec<[f64; 4]> = (0..64)
        .map(|k| {
            [
                100.0 + 3.0 * k as f64,
                1100.0 + 4.0 * k as f64,
                123.0 + 0.06 * k as f64,
                -0.05 + 0.0005 * k as f64,
            ]
        })
        .collect();
    let seq: Vec<(f64, Vec<f64>)> = pts.iter().map(|p| model.nll_and_grad(p)).collect();
    let par: Vec<(f64, Vec<f64>)> = pts.par_iter().map(|p| model.nll_and_grad(p)).collect();
    for (k, ((ns, gs), (np, gp))) in seq.iter().zip(&par).enumerate() {
        assert_eq!(
            ns.to_bits(),
            np.to_bits(),
            "binned scratch NLL mismatch at {k}"
        );
        assert_eq!(gs, gp, "binned scratch grad mismatch at {k}");
    }
}
