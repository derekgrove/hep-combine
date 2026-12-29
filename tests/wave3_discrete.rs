//! Comprehensive verification & live CMS Combine v10.3.1 `RooMultiPdf` oracle suite for
//! Wave 3 Stage 3B-2 (`src/discrete.rs` & `src/plots/discrete.rs`, `G2.06` + `REV-STAT-13`).
//!
//! Offline deterministic assertions embedded from live `cascades-combine` (`ROOT 6.30/07`,
//! `Combine v10.3.1`) runs, plus multi-category 3×3 (`27` combos) solver parity & exact
//! branch-and-bound pruning checks, stat-only discrete floating & index locking, end-to-end
//! `2 × 2` + envelope `bias-study` closure, and SVG/PNG/PDF rendering verification.

#![allow(clippy::excessive_precision, clippy::approx_constant)]

mod common;
use common::assert_close;

use hep_combine::discrete::{
    envelope_limits, envelope_significance, fit_discrete, profile_envelope_1d, run_bias_study,
    BiasStudyConfig, DiscreteCandidate, DiscreteModel, DiscreteSlot, EnvelopeStrategy,
};
use hep_combine::fit::Rng;
use hep_combine::parametric::{
    fit_parametric, ParamComponent, ParametricChannel, ParametricModel, UnbinnedDataset,
};
use hep_combine::pdfs::{Bernstein, Exponential, Gaussian, ParamRef, Pdf, PowerLaw};
use hep_combine::stats::{LimitRule, LimitsOptions, SignificanceOptions};

/// Regenerate the exact deterministic 600-event H->gg dataset (SplitMix64 seed 20260601)
/// matching our live ROOT 6.30 / Combine v10.3.1 `RooMultiPdf` oracle script bit-for-bit.
fn make_hgg_multipdf_events() -> Vec<f64> {
    let mut rng = Rng::new(20260601);
    let (lo, hi) = (105.0_f64, 160.0_f64);
    let mut events = Vec::with_capacity(600);
    for _ in 0..50 {
        loop {
            let v = rng.normal(125.0, 1.8);
            if (lo..=hi).contains(&v) {
                events.push(v);
                break;
            }
        }
    }
    let mut sample_exp = |lam: f64, n: usize| {
        let e_lo = (lam * lo).exp();
        let e_hi = (lam * hi).exp();
        for _ in 0..n {
            let u = rng.uniform();
            events.push((e_lo + u * (e_hi - e_lo)).ln() / lam);
        }
    };
    sample_exp(-0.070, 320);
    sample_exp(-0.012, 230);
    events
}

/// Build the exact H->gg `RooMultiPdf` discrete model (`Gaussian` signal + `[Exp, Bernstein(2), PowerLaw]` bkg).
fn build_hgg_multipdf_model() -> DiscreteModel {
    let events = make_hgg_multipdf_events();
    let checksum: f64 = events.iter().sum();
    assert_close(
        checksum,
        73829.551035046330,
        1e-9,
        1e-12,
        "Hgg MultiPdf dataset checksum",
    );

    let mut base = ParametricModel::new();
    let r_idx = base.add_poi("r", 1.0, (-5.0, 10.0)).unwrap();
    let nbkg_idx = base.add_param("bkg_norm", 550.0, (1.0, 5000.0)).unwrap();
    let lam_idx = base.add_param("lam", -0.035, (-0.5, -0.001)).unwrap();
    let c0_idx = base.add_constant_param("c0", 1.0).unwrap();
    let c1_idx = base.add_param("c1", 0.35, (0.001, 10.0)).unwrap();
    let c2_idx = base.add_param("c2", 0.15, (0.001, 10.0)).unwrap();
    let alpha_idx = base.add_param("alpha", -4.0, (-15.0, -0.1)).unwrap();

    let sig_pdf = Pdf::Gaussian(Gaussian {
        obs_idx: 0,
        mean: ParamRef::Const(125.0),
        sigma: ParamRef::Const(1.8),
    });
    let bkg_exp = Pdf::Exponential(Exponential {
        obs_idx: 0,
        lambda: ParamRef::Param(lam_idx),
    });
    let bkg_bern2 = Pdf::Bernstein(Bernstein {
        obs_idx: 0,
        x_min: 105.0,
        x_max: 160.0,
        coeffs: vec![
            ParamRef::Param(c0_idx),
            ParamRef::Param(c1_idx),
            ParamRef::Param(c2_idx),
        ],
        squared_coeffs: false,
    });
    let bkg_pow = Pdf::PowerLaw(PowerLaw {
        obs_idx: 0,
        alpha: ParamRef::Param(alpha_idx),
    });

    let sig_yield = ParamRef::from_expr_str("40.0 * @0", vec![r_idx]).unwrap();
    let ds = UnbinnedDataset::from_1d("mgg", events).unwrap();

    base.add_channel(ParametricChannel::Unbinned {
        name: "ch1".into(),
        observables: vec!["mgg".into()],
        domain: vec![(105.0, 160.0)],
        components: vec![
            ParamComponent {
                name: "sig".into(),
                pdf: sig_pdf,
                yield_ref: sig_yield,
                is_signal: true,
            },
            ParamComponent {
                name: "bkg".into(),
                pdf: bkg_exp.clone(),
                yield_ref: ParamRef::Param(nbkg_idx),
                is_signal: false,
            },
        ],
        data: ds,
        masked: false,
        extended: true,
    })
    .unwrap();

    let slot = DiscreteSlot::new(
        "pdfindex",
        0,
        1,
        vec![
            DiscreteCandidate::new("bkg_exp", bkg_exp),
            DiscreteCandidate::new("bkg_bern2", bkg_bern2),
            DiscreteCandidate::new("bkg_pow", bkg_pow),
        ],
    );

    DiscreteModel::new(base, vec![slot]).unwrap()
}

// ============================================================================
// 1. Live CMS Combine `RooMultiPdf` Oracle Parity Test
// ============================================================================

#[test]
fn oracle_hgg_multipdf_matches_live_combine() {
    let model = build_hgg_multipdf_model();

    // Verify automatic own_params inference & penalty counting.
    let slot = &model.slots[0];
    let lam_idx = model.base.index("lam").unwrap();
    let c0_idx = model.base.index("c0").unwrap();
    let c1_idx = model.base.index("c1").unwrap();
    let c2_idx = model.base.index("c2").unwrap();
    let alpha_idx = model.base.index("alpha").unwrap();
    assert_eq!(slot.candidates[0].own_params, vec![lam_idx]);
    assert_eq!(slot.candidates[1].own_params, vec![c0_idx, c1_idx, c2_idx]);
    assert_eq!(slot.candidates[2].own_params, vec![alpha_idx]);

    let mask = model.constant_mask();
    assert_close(slot.penalty_for(0, &mask), 0.5, 1e-12, 1e-12, "pen(exp)");
    assert_close(slot.penalty_for(1, &mask), 1.0, 1e-12, 1e-12, "pen(bern2)");
    assert_close(slot.penalty_for(2, &mask), 0.5, 1e-12, 1e-12, "pen(pow)");

    // 1. Global discrete envelope fit vs live Combine MultiDimFit.
    let fit = fit_discrete(
        &model,
        &[],
        EnvelopeStrategy::Exhaustive,
        &hep_combine::quiet,
    )
    .unwrap();
    assert!(
        fit.best_fit.converged,
        "envelope fit failed: {}",
        fit.best_fit.message
    );
    assert_eq!(fit.best_combo, vec![2], "PowerLaw must win globally");
    assert_eq!(fit.best_labels, vec!["bkg_pow".to_string()]);
    assert_eq!(fit.candidates_evaluated, 3);
    assert_close(
        fit.best_fit.point[0],
        0.93725854,
        1e-4,
        1e-3,
        "global best r_hat vs Combine",
    );

    // Exact penalized NLL offsets between candidates vs Combine (--saveNLL oracle):
    // 2*(pen0 - pen2) = 0.29007304, 2*(pen1 - pen2) = 1.43998242
    let pen0 = fit.per_combo_nll[0].1;
    let pen1 = fit.per_combo_nll[1].1;
    let pen2 = fit.per_combo_nll[2].1;
    assert_close(
        2.0 * (pen0 - pen2),
        0.29007304,
        1e-3,
        1e-3,
        "2*(pen0 - pen2) vs Combine",
    );
    assert_close(
        2.0 * (pen1 - pen2),
        1.43998242,
        1e-3,
        1e-3,
        "2*(pen1 - pen2) vs Combine",
    );

    // Laplace-BMA / Akaike weights sanity.
    let w_sum: f64 = fit.bma_weights.iter().map(|(_, w)| *w).sum();
    assert_close(w_sum, 1.0, 1e-12, 1e-12, "BMA weights sum");
    assert!(fit.bma_weights[2].1 > fit.bma_weights[0].1);
    assert!(fit.bma_weights[0].1 > fit.bma_weights[1].1);
    assert!(fit.bma_free_energy() < fit.penalized_nll);

    // 2. 7-point 1D envelope scan vs live Combine MultiDimFit --algo grid!
    let scan_r = [0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0];
    let scan = profile_envelope_1d(
        &model,
        "r",
        &scan_r,
        &[],
        EnvelopeStrategy::Exhaustive,
        &hep_combine::quiet,
    )
    .unwrap();
    assert_eq!(scan.points.len(), 7);
    assert_eq!(scan.combo_labels, vec!["bkg_exp", "bkg_bern2", "bkg_pow"]);

    // Live Combine envelope 2*dNLL and winning pdfindex at the 7 scan points:
    let combine_env_2dnll = [
        11.37707615,
        2.07684064,
        0.04930982,
        3.58365941,
        11.67678738,
        23.27463341,
        37.65304184,
    ];
    let combine_winners = [1usize, 0, 2, 2, 2, 2, 2];

    // Live Combine individual fixed-PDF 2*dNLL curves shifted by their global penalized offsets:
    let combine_c0 = [
        11.67228317 + 0.29007304,
        1.78676760 + 0.29007304,
        0.24589181 + 0.29007304,
        4.59939194 + 0.29007304,
        13.33125496 + 0.29007304,
        25.44449043 + 0.29007304,
        40.24989700 + 0.29007304,
    ];
    let combine_c1 = [
        9.93709373 + 1.43998242,
        1.37787855 + 1.43998242,
        0.35320207 + 1.43998242,
        4.83776140 + 1.43998242,
        13.50691509 + 1.43998242,
        25.45686340 + 1.43998242,
        40.04674530 + 1.43998242,
    ];
    let combine_c2 = [
        14.14408112,
        2.68955469,
        0.04930981,
        3.58365941,
        11.67678738,
        23.27463341,
        37.65304184,
    ];

    for i in 0..7 {
        let pt = &scan.points[i];
        assert_eq!(
            pt.winning_combo,
            vec![combine_winners[i]],
            "winner mismatch at r={}",
            scan_r[i]
        );
        assert_close(
            pt.delta_2nll,
            combine_env_2dnll[i],
            1e-3,
            1e-3,
            &format!("envelope 2dNLL at r={}", scan_r[i]),
        );
        assert_close(
            pt.per_combo_delta_2nll[0],
            combine_c0[i],
            1e-3,
            1e-3,
            &format!("cand 0 (exp) 2dNLL at r={}", scan_r[i]),
        );
        assert_close(
            pt.per_combo_delta_2nll[1],
            combine_c1[i],
            1e-3,
            1e-3,
            &format!("cand 1 (bern2) 2dNLL at r={}", scan_r[i]),
        );
        assert_close(
            pt.per_combo_delta_2nll[2],
            combine_c2[i],
            1e-3,
            1e-3,
            &format!("cand 2 (pow) 2dNLL at r={}", scan_r[i]),
        );
        assert!(pt.bma_delta_2nll.is_finite() && pt.bma_delta_2nll >= 0.0);
    }

    // Verify exact PDF switching points (bern2 -> exp in (0.0, 0.5), exp -> pow in (0.5, 1.0)).
    assert_eq!(
        scan.switching_points.len(),
        2,
        "expected exactly 2 PDF switches across [0.0, 3.0], got {:?}",
        scan.switching_points
    );
    assert_eq!(scan.switching_points[0].1, vec![1]);
    assert_eq!(scan.switching_points[0].2, vec![0]);
    assert!(scan.switching_points[0].0 > 0.0 && scan.switching_points[0].0 < 0.5);
    assert_eq!(scan.switching_points[1].1, vec![0]);
    assert_eq!(scan.switching_points[1].2, vec![2]);
    assert!(scan.switching_points[1].0 > 0.5 && scan.switching_points[1].0 < 1.0);

    // Exact 68% and 95% envelope intervals!
    let (lo68, hi68) = scan.interval_68.expect("68% envelope interval must exist");
    let (lo95, hi95) = scan.interval_95.expect("95% envelope interval must exist");
    assert!(
        lo95 < lo68 && lo68 < fit.best_fit.point[0] && fit.best_fit.point[0] < hi68 && hi68 < hi95
    );
    // Upper 68% bound is on PowerLaw (matches Combine --algo singles 1.22661602 exactly!).
    assert_close(
        hi68,
        1.22661602,
        1e-3,
        1e-3,
        "envelope 68% upper bound vs Combine",
    );
    // Lower 68% bound properly follows the lower envelope across the exp/pow switch!
    // Verify 2*dNLL_env(lo68) == 1.0 and 2*dNLL_env(hi68) == 1.0 directly.
    let check_lo68 = fit_discrete(
        &model,
        &[("r".to_string(), lo68)],
        EnvelopeStrategy::Exhaustive,
        &hep_combine::quiet,
    )
    .unwrap();
    assert_close(
        2.0 * (check_lo68.penalized_nll - fit.penalized_nll),
        1.0,
        1e-4,
        1e-4,
        "2*dNLL_env(lo68) == 1.0",
    );
    let check_hi95 = fit_discrete(
        &model,
        &[("r".to_string(), hi95)],
        EnvelopeStrategy::Exhaustive,
        &hep_combine::quiet,
    )
    .unwrap();
    assert_close(
        2.0 * (check_hi95.penalized_nll - fit.penalized_nll),
        3.841458820694124,
        1e-4,
        1e-4,
        "2*dNLL_env(hi95) == 3.8414588",
    );

    // Validate JSON export.
    let json_text = scan.to_json();
    let parsed: serde_json::Value = serde_json::from_str(&json_text).unwrap();
    assert_eq!(parsed["poi"], "r");
    assert_eq!(parsed["points"].as_array().unwrap().len(), 7);
    assert_eq!(parsed["switching_points"].as_array().unwrap().len(), 2);

    // 3. Discrete-profiled Significance vs live Combine -M Significance!
    let sig_obs = envelope_significance(
        &model,
        &SignificanceOptions::default(),
        EnvelopeStrategy::Exhaustive,
        &hep_combine::quiet,
    )
    .unwrap();
    assert_close(
        sig_obs.significance,
        3.37299,
        1e-3,
        1e-3,
        "obs Z vs Combine",
    );
    assert_close(
        sig_obs.q0,
        sig_obs.significance.powi(2),
        1e-10,
        1e-10,
        "obs q0 vs Z^2",
    );

    let sig_uncapped = envelope_significance(
        &model,
        &SignificanceOptions::default().with_uncapped(true),
        EnvelopeStrategy::Exhaustive,
        &hep_combine::quiet,
    )
    .unwrap();
    assert_close(
        sig_uncapped.significance,
        3.37299,
        1e-3,
        1e-3,
        "uncapped Z vs Combine",
    );

    let sig_exp = envelope_significance(
        &model,
        &SignificanceOptions::default()
            .with_expected(true)
            .with_expect_signal(1.0),
        EnvelopeStrategy::Exhaustive,
        &hep_combine::quiet,
    )
    .unwrap();
    assert_close(
        sig_exp.significance,
        3.78518,
        2e-3,
        2e-3,
        "expected Z (mu=1) vs Combine",
    );

    // 4. Discrete-profiled AsymptoticLimits vs live Combine -M AsymptoticLimits!
    let lim = envelope_limits(
        &model,
        &LimitsOptions::default(),
        EnvelopeStrategy::Exhaustive,
        &hep_combine::quiet,
    )
    .unwrap();
    assert_close(
        lim.observed.unwrap(),
        1.4213,
        2e-3,
        3e-3,
        "CLs obs limit vs Combine",
    );
    let combine_exp = [0.3502, 0.4427, 0.5918, 0.8253, 1.1031];
    for (k, &ora) in combine_exp.iter().enumerate() {
        assert_close(
            lim.expected[k],
            ora,
            2e-3,
            4e-3,
            &format!("CLs exp[{k}] limit vs Combine"),
        );
    }

    // Verify qtilde=0, Pmu (both fixed native REV-STAT-03 and legacy Combine parity), and blind modes.
    let lim_q0 = envelope_limits(
        &model,
        &LimitsOptions::default()
            .with_qtilde(false)
            .with_rule(LimitRule::Pmu),
        EnvelopeStrategy::Exhaustive,
        &hep_combine::quiet,
    )
    .unwrap();
    assert!(lim_q0.observed.unwrap().is_finite() && lim_q0.observed.unwrap() > 0.0);
    // At 95% CL with Pmu, exp-2 has s_q = -0.315 <= 0 -> fixed native branch yields <= 0.0 (0.0 at boundary).
    assert!(
        lim_q0.expected[0] <= 0.0,
        "fixed Pmu exp-2 must not square negative s_q into > 0, got {}",
        lim_q0.expected[0]
    );
    assert!(lim_q0.expected.windows(2).all(|w| w[1] > w[0]));

    let lim_q0_legacy = envelope_limits(
        &model,
        &LimitsOptions::default()
            .with_qtilde(false)
            .with_rule(LimitRule::Pmu)
            .with_legacy_pmu_compat(true),
        EnvelopeStrategy::Exhaustive,
        &hep_combine::quiet,
    )
    .unwrap();
    assert!(lim_q0_legacy
        .expected
        .windows(2)
        .all(|w| w[0] > 0.0 && w[1] > w[0]));

    let lim_blind = envelope_limits(
        &model,
        &LimitsOptions::default().with_blind(true),
        EnvelopeStrategy::Exhaustive,
        &hep_combine::quiet,
    )
    .unwrap();
    assert!(lim_blind.observed.is_none());
    assert!(lim_blind
        .expected
        .windows(2)
        .all(|w| w[0] > 0.0 && w[1] > w[0]));
}

// ============================================================================
// 2. Multi-Category (3 categories x 3 PDFs = 27 combos) Solver Parity & B&B
// ============================================================================

fn build_3cat_3pdf_model() -> DiscreteModel {
    let mut rng = Rng::new(20260707);
    let (lo, hi) = (105.0_f64, 160.0_f64);

    let mut base = ParametricModel::new();
    let r_idx = base.add_poi("r", 1.0, (-3.0, 8.0)).unwrap();
    let lumi_idx = base.add_param("lumi", 0.0, (-5.0, 5.0)).unwrap();
    base.add_gaussian_constraint(lumi_idx, 0.0, 1.0).unwrap();

    let mut slots = Vec::new();
    // Category 0: pure exponential truth (Exp wins!)
    // Category 1: curved two-exp mixture (Bern2 or Pow wins!)
    // Category 2: pure power-law truth x^-5 (Pow wins!)
    for cat in 0..3 {
        let mut ev = Vec::with_capacity(260);
        // Signal events
        for _ in 0..25 {
            loop {
                let v = rng.normal(125.0, 1.8);
                if (lo..=hi).contains(&v) {
                    ev.push(v);
                    break;
                }
            }
        }
        // Distinct category background distributions
        match cat {
            0 => {
                let lam = -0.032_f64;
                let (ea, eb) = ((lam * lo).exp(), (lam * hi).exp());
                for _ in 0..235 {
                    let u = rng.uniform();
                    ev.push((ea + u * (eb - ea)).ln() / lam);
                }
            }
            1 => {
                // Strong upward-curving turn-on near 105 -> Bernstein(2) shines cleanly!
                let mut cnt = 0usize;
                while cnt < 235 {
                    let x = lo + rng.uniform() * (hi - lo);
                    let t = (x - lo) / (hi - lo);
                    // Peak in the middle (non-monotonic!) so Exp and PowerLaw fit poorly while Bern2 fits exactly!
                    let g = 0.2 * (1.0 - t).powi(2) + 2.0 * 2.0 * t * (1.0 - t) + 0.1 * t * t;
                    if rng.uniform() * 1.3 <= g {
                        ev.push(x);
                        cnt += 1;
                    }
                }
            }
            _ => {
                // Pure power law x^-5.5
                let a = -5.5_f64;
                let (pa, pb) = (lo.powf(a + 1.0), hi.powf(a + 1.0));
                for _ in 0..235 {
                    let u = rng.uniform();
                    ev.push((pa + u * (pb - pa)).powf(1.0 / (a + 1.0)));
                }
            }
        }

        let nbkg_idx = base
            .add_param(format!("nbkg_c{cat}"), 235.0, (1.0, 2000.0))
            .unwrap();
        let lam_idx = base
            .add_param(format!("lam_c{cat}"), -0.03, (-0.5, 0.2))
            .unwrap();
        let c0_idx = base.add_constant_param(format!("c0_c{cat}"), 1.0).unwrap();
        let c1_idx = base
            .add_param(format!("c1_c{cat}"), 0.8, (0.001, 20.0))
            .unwrap();
        let c2_idx = base
            .add_param(format!("c2_c{cat}"), 0.3, (0.001, 20.0))
            .unwrap();
        let alpha_idx = base
            .add_param(format!("alpha_c{cat}"), -4.0, (-15.0, 5.0))
            .unwrap();

        let sig_pdf = Pdf::Gaussian(Gaussian {
            obs_idx: 0,
            mean: ParamRef::Const(125.0),
            sigma: ParamRef::Const(1.8),
        });
        let bkg_exp = Pdf::Exponential(Exponential {
            obs_idx: 0,
            lambda: ParamRef::Param(lam_idx),
        });
        let bkg_bern2 = Pdf::Bernstein(Bernstein {
            obs_idx: 0,
            x_min: lo,
            x_max: hi,
            coeffs: vec![
                ParamRef::Param(c0_idx),
                ParamRef::Param(c1_idx),
                ParamRef::Param(c2_idx),
            ],
            squared_coeffs: false,
        });
        let bkg_pow = Pdf::PowerLaw(PowerLaw {
            obs_idx: 0,
            alpha: ParamRef::Param(alpha_idx),
        });

        let sig_yield =
            ParamRef::from_expr_str("22.0 * @0 * exp(0.025 * @1)", vec![r_idx, lumi_idx]).unwrap();
        let ds = UnbinnedDataset::from_1d(format!("mgg_c{cat}"), ev).unwrap();

        base.add_channel(ParametricChannel::Unbinned {
            name: format!("cat{cat}"),
            observables: vec![format!("mgg_c{cat}")],
            domain: vec![(lo, hi)],
            components: vec![
                ParamComponent {
                    name: "sig".into(),
                    pdf: sig_pdf,
                    yield_ref: sig_yield,
                    is_signal: true,
                },
                ParamComponent {
                    name: "bkg".into(),
                    pdf: bkg_exp.clone(),
                    yield_ref: ParamRef::Param(nbkg_idx),
                    is_signal: false,
                },
            ],
            data: ds,
            masked: false,
            extended: true,
        })
        .unwrap();

        slots.push(DiscreteSlot::new(
            format!("pdfindex_c{cat}"),
            cat,
            1,
            vec![
                DiscreteCandidate::new("exp", bkg_exp),
                DiscreteCandidate::new("bern2", bkg_bern2),
                DiscreteCandidate::new("pow", bkg_pow),
            ],
        ));
    }

    DiscreteModel::new(base, slots).unwrap()
}

#[test]
fn multi_category_3x3_solver_parity_and_bnb_pruning() {
    let model = build_3cat_3pdf_model();
    assert_eq!(model.total_combinations(), 27);

    let exh = fit_discrete(
        &model,
        &[],
        EnvelopeStrategy::Exhaustive,
        &hep_combine::quiet,
    )
    .unwrap();
    let bnb = fit_discrete(
        &model,
        &[],
        EnvelopeStrategy::BranchAndBound,
        &hep_combine::quiet,
    )
    .unwrap();
    let cd = fit_discrete(
        &model,
        &[],
        EnvelopeStrategy::CoordDescent,
        &hep_combine::quiet,
    )
    .unwrap();
    let auto = fit_discrete(&model, &[], EnvelopeStrategy::Auto, &hep_combine::quiet).unwrap();

    assert_eq!(exh.candidates_evaluated, 27);
    assert_eq!(
        bnb.best_combo, exh.best_combo,
        "BranchAndBound must match Exhaustive winner"
    );
    assert_eq!(
        cd.best_combo, exh.best_combo,
        "CoordDescent must match Exhaustive winner"
    );
    assert_eq!(
        auto.best_combo, exh.best_combo,
        "Auto must match Exhaustive winner"
    );

    // Category 1 has a humped Bernstein shape -> index 1 must win in cat1!
    assert_eq!(exh.best_combo[1], 1, "Bernstein(2) must win in humped cat1");

    assert_close(
        bnb.penalized_nll,
        exh.penalized_nll,
        1e-6,
        1e-7,
        "BnB vs Exhaustive pen_nll",
    );
    assert_close(
        cd.penalized_nll,
        exh.penalized_nll,
        1e-6,
        1e-7,
        "CD vs Exhaustive pen_nll",
    );
    assert_close(
        bnb.best_fit.point[0],
        exh.best_fit.point[0],
        1e-5,
        1e-5,
        "BnB vs Exhaustive r_hat",
    );
    assert_close(
        cd.best_fit.point[0],
        exh.best_fit.point[0],
        1e-5,
        1e-5,
        "CD vs Exhaustive r_hat",
    );

    // BranchAndBound MUST evaluate strictly fewer full combinations than Exhaustive!
    assert!(
        bnb.candidates_evaluated < exh.candidates_evaluated,
        "BranchAndBound evaluated {} combos (expected < {})",
        bnb.candidates_evaluated,
        exh.candidates_evaluated
    );

    // At fixed r = 1.0, BranchAndBound pruning is even tighter!
    let fixed_r = [("r".to_string(), 1.0)];
    let exh_f = fit_discrete(
        &model,
        &fixed_r,
        EnvelopeStrategy::Exhaustive,
        &hep_combine::quiet,
    )
    .unwrap();
    let bnb_f = fit_discrete(
        &model,
        &fixed_r,
        EnvelopeStrategy::BranchAndBound,
        &hep_combine::quiet,
    )
    .unwrap();
    assert_eq!(bnb_f.best_combo, exh_f.best_combo);
    assert_close(
        bnb_f.penalized_nll,
        exh_f.penalized_nll,
        1e-6,
        1e-7,
        "Fixed-r BnB vs Exh",
    );
    assert!(bnb_f.candidates_evaluated < exh_f.candidates_evaluated);
}

// ============================================================================
// 3. Stat-Only Discrete Floating & Index Locking (`G2.06`)
// ============================================================================

#[test]
fn stat_only_discrete_floating_and_index_locking() {
    let mut model = build_hgg_multipdf_model();
    // Add a strongly correlated Gaussian-constrained lumi nuisance scaling signal yield.
    let lumi_idx = model.base.add_param("lumi", 0.0, (-5.0, 5.0)).unwrap();
    model
        .base
        .add_gaussian_constraint(lumi_idx, 0.0, 1.0)
        .unwrap();
    let r_idx = model.base.index("r").unwrap();
    if let ParametricChannel::Unbinned { components, .. } = &mut model.base.channels[0] {
        components[0].yield_ref =
            ParamRef::from_expr_str("40.0 * @0 * exp(0.15 * @1)", vec![r_idx, lumi_idx]).unwrap();
    }

    // 1. Freeze constrained nuisances keeping discrete indices & background shape params floating.
    let frozen_stat_only = model.freeze_constrained_nuisances_keeping_discrete();
    assert_eq!(frozen_stat_only.len(), 1);
    assert_eq!(frozen_stat_only[0].0, "lumi");
    assert_close(
        frozen_stat_only[0].1,
        0.0,
        1e-12,
        1e-12,
        "frozen lumi value",
    );

    let full_fit = fit_discrete(
        &model,
        &[],
        EnvelopeStrategy::Exhaustive,
        &hep_combine::quiet,
    )
    .unwrap();
    let stat_fit = fit_discrete(
        &model,
        &frozen_stat_only,
        EnvelopeStrategy::Exhaustive,
        &hep_combine::quiet,
    )
    .unwrap();

    // All 3 discrete candidates were still evaluated in stat-only mode!
    assert_eq!(stat_fit.candidates_evaluated, 3);
    // lumi is held fixed at 0 in stat-only fit, and stat-only r uncertainty < total r uncertainty!
    assert_close(
        stat_fit.best_fit.point[lumi_idx],
        0.0,
        1e-12,
        1e-12,
        "stat-only lumi fixed at 0",
    );
    let r_err_full = full_fit.best_fit.errors[full_fit
        .best_fit
        .names
        .iter()
        .position(|n| n == "r")
        .unwrap()];
    let r_err_stat = stat_fit.best_fit.errors[stat_fit
        .best_fit
        .names
        .iter()
        .position(|n| n == "r")
        .unwrap()];
    assert!(
        r_err_stat < r_err_full,
        "stat-only error ({r_err_stat}) must be strictly smaller than total error ({r_err_full})"
    );

    // Also test post-fit freeze helper.
    let frozen_postfit = model
        .freeze_constrained_nuisances_at(&full_fit.best_fit.point)
        .unwrap();
    assert_eq!(frozen_postfit.len(), 1);
    assert_eq!(frozen_postfit[0].0, "lumi");

    // 2. Index locking must reproduce single-PDF parametric fits identically!
    for k in 0..3 {
        let mut locked = model.clone();
        locked.lock_index("pdfindex", k).unwrap();
        assert_eq!(locked.total_combinations(), 1);

        let locked_fit = fit_discrete(
            &locked,
            &[],
            EnvelopeStrategy::Exhaustive,
            &hep_combine::quiet,
        )
        .unwrap();
        assert_eq!(locked_fit.best_combo, vec![k]);
        assert_eq!(locked_fit.candidates_evaluated, 1);

        let (mat, inactive_fixed, pen) = model.materialize(&[k]).unwrap();
        let single_fit = fit_parametric(&mat, &inactive_fixed, None, &hep_combine::quiet).unwrap();

        assert_close(
            locked_fit.raw_nll,
            single_fit.nll,
            1e-10,
            1e-10,
            &format!("lock_index({k}) raw_nll == single_fit.nll"),
        );
        assert_close(
            locked_fit.penalized_nll,
            single_fit.nll + pen,
            1e-10,
            1e-10,
            &format!("lock_index({k}) pen_nll == single_fit.nll + pen"),
        );
        assert_close(
            locked_fit.best_fit.point[r_idx],
            single_fit.point[r_idx],
            1e-9,
            1e-9,
            &format!("lock_index({k}) r_hat == single_fit r_hat"),
        );

        locked.unlock_index("pdfindex").unwrap();
        assert_eq!(locked.total_combinations(), 3);
    }
}

// ============================================================================
// 4. End-to-End `bias-study` Closure & Publication-Grade Plotters
// ============================================================================

/// Build a fast 2-PDF (`Exp` + `Bernstein(2)`) H->gg model where a curved background produces
/// clear bias for a misspecified `Exp` fit while the discrete envelope removes the bias!
fn build_bias_study_model() -> DiscreteModel {
    let mut rng = Rng::new(20260909);
    let (lo, hi) = (105.0_f64, 160.0_f64);
    let mut events = Vec::with_capacity(500);
    // Data anchored with a curved (Bernstein-like) shape so truth=bern2 has strong curvature
    // while truth=exp has pure exponential decay!
    let mut cnt = 0usize;
    while cnt < 500 {
        let x = lo + rng.uniform() * (hi - lo);
        let t = (x - lo) / (hi - lo);
        let b = 0.25 * (1.0 - t).powi(2) + 2.0 * 1.4 * t * (1.0 - t) + 0.05 * t * t;
        if rng.uniform() * 1.0 <= b {
            events.push(x);
            cnt += 1;
        }
    }

    let mut base = ParametricModel::new();
    let r_idx = base.add_poi("r", 0.0, (-6.0, 10.0)).unwrap();
    let nbkg_idx = base.add_param("nbkg", 500.0, (10.0, 3000.0)).unwrap();
    let lam_idx = base.add_param("lam", -0.02, (-0.4, 0.2)).unwrap();
    let c0_idx = base.add_constant_param("c0", 1.0).unwrap();
    let c1_idx = base.add_param("c1", 2.0, (0.01, 40.0)).unwrap();
    let c2_idx = base.add_param("c2", 0.2, (0.01, 40.0)).unwrap();

    let sig_pdf = Pdf::Gaussian(Gaussian {
        obs_idx: 0,
        mean: ParamRef::Const(125.0),
        sigma: ParamRef::Const(2.0),
    });
    let bkg_exp = Pdf::Exponential(Exponential {
        obs_idx: 0,
        lambda: ParamRef::Param(lam_idx),
    });
    let bkg_bern2 = Pdf::Bernstein(Bernstein {
        obs_idx: 0,
        x_min: lo,
        x_max: hi,
        coeffs: vec![
            ParamRef::Param(c0_idx),
            ParamRef::Param(c1_idx),
            ParamRef::Param(c2_idx),
        ],
        squared_coeffs: false,
    });

    let sig_yield = ParamRef::from_expr_str("35.0 * @0", vec![r_idx]).unwrap();
    let ds = UnbinnedDataset::from_1d("mgg", events).unwrap();

    base.add_channel(ParametricChannel::Unbinned {
        name: "ch1".into(),
        observables: vec!["mgg".into()],
        domain: vec![(lo, hi)],
        components: vec![
            ParamComponent {
                name: "sig".into(),
                pdf: sig_pdf,
                yield_ref: sig_yield,
                is_signal: true,
            },
            ParamComponent {
                name: "bkg".into(),
                pdf: bkg_exp.clone(),
                yield_ref: ParamRef::Param(nbkg_idx),
                is_signal: false,
            },
        ],
        data: ds,
        masked: false,
        extended: true,
    })
    .unwrap();

    let slot = DiscreteSlot::new(
        "pdfindex",
        0,
        1,
        vec![
            DiscreteCandidate::new("bkg_exp", bkg_exp),
            DiscreteCandidate::new("bkg_bern2", bkg_bern2),
        ],
    );
    DiscreteModel::new(base, vec![slot]).unwrap()
}

#[test]
fn bias_study_closure_and_publication_plots() {
    let model = build_bias_study_model();
    let cfg = BiasStudyConfig::default()
        .with_truth_combos(Vec::new())
        .with_fit_fixed_combos(true)
        .with_injected_signals(vec![0.0, 1.0])
        .with_n_toys(50)
        .with_seed(42)
        .with_strategy(EnvelopeStrategy::Exhaustive)
        .with_pull_threshold(0.14);

    let study = run_bias_study(&model, &cfg, &hep_combine::quiet).unwrap();
    // 2 truths * 2 mu_inj * (1 envelope + 2 fixed fits) = 12 cells.
    assert_eq!(study.cells.len(), 12);
    assert_eq!(study.poi, "r");

    // 1. Bit-reproducibility across independent runs with the same seed!
    let study_repeat = run_bias_study(&model, &cfg, &hep_combine::quiet).unwrap();
    assert_eq!(study.cells.len(), study_repeat.cells.len());
    for (a, b) in study.cells.iter().zip(&study_repeat.cells) {
        assert_eq!(a.truth_label, b.truth_label);
        assert_eq!(a.fit_label, b.fit_label);
        assert_eq!(
            a.pulls, b.pulls,
            "pulls must be bit-reproducible across rayon runs"
        );
    }

    // 2. Self-closure: same truth and fit PDF has small median pull and reasonable 68% coverage!
    for mu in [0.0, 1.0] {
        for name in ["bkg_exp", "bkg_bern2"] {
            let cell = study
                .cells
                .iter()
                .find(|c| {
                    c.truth_label == name
                        && c.fit_label == name
                        && (c.injected_mu - mu).abs() < 1e-9
                })
                .expect("self-closure cell missing");
            assert!(
                cell.n_converged >= 35,
                "self-closure ({name}, mu={mu}) low convergence: {}/{}",
                cell.n_converged,
                cell.n_toys
            );
            assert!(
                cell.median_pull.abs() < 0.45,
                "self-closure ({name}, mu={mu}) median pull too large: {}",
                cell.median_pull
            );
            assert!(
                (0.45..=0.92).contains(&cell.coverage_68),
                "self-closure ({name}, mu={mu}) unexpected 68% coverage: {}",
                cell.coverage_68
            );
        }

        // 3. Misspecified fixed PDF (truth=bkg_bern2, fit=bkg_exp) exhibits HUGE bias,
        //    while discrete "envelope" slashes the bias dramatically!
        let misspec = study
            .cells
            .iter()
            .find(|c| {
                c.truth_label == "bkg_bern2"
                    && c.fit_label == "bkg_exp"
                    && (c.injected_mu - mu).abs() < 1e-9
            })
            .expect("misspecified cell missing");
        let env = study
            .cells
            .iter()
            .find(|c| {
                c.truth_label == "bkg_bern2"
                    && c.fit_label == "envelope"
                    && (c.injected_mu - mu).abs() < 1e-9
            })
            .expect("envelope cell missing");
        assert!(
            env.median_pull.abs() < misspec.median_pull.abs(),
            "envelope |median_pull| ({:.3}) must be smaller than misspecified Exp ({:.3}) at mu={mu}",
            env.median_pull.abs(),
            misspec.median_pull.abs()
        );
        assert!(
            !misspec.passed,
            "severely misspecified Exp on humped Bern2 truth should fail bias criterion (got med_pull={:.3})",
            misspec.median_pull
        );
    }

    // 4. JSON & summary_table verification.
    let json_str = study.to_json();
    let parsed: serde_json::Value = serde_json::from_str(&json_str).unwrap();
    assert_eq!(parsed["cells"].as_array().unwrap().len(), 12);
    let table = study.summary_table();
    assert!(table.contains("Truth") && table.contains("envelope") && table.contains("bkg_bern2"));

    // 5. Publication-grade SVG / PNG / PDF rendering for BOTH plot_envelope_scan & plot_bias_study!
    #[cfg(feature = "plots")]
    {
        use hep_combine::plots::discrete::{
            plot_bias_study, plot_envelope_scan, BiasPlotMode, BiasPlotOptions, EnvelopePlotOptions,
        };

        let tmp_dir = std::env::temp_dir().join("hep_combine_wave3_discrete_plots");
        std::fs::create_dir_all(&tmp_dir).unwrap();

        // Envelope scan plot from the 3-PDF H->gg oracle model (shows 2 switches + BMA curve!).
        let hgg = build_hgg_multipdf_model();
        let scan_pts: Vec<f64> = (0..=15).map(|i| i as f64 * 0.2).collect();
        let scan = profile_envelope_1d(
            &hgg,
            "r",
            &scan_pts,
            &[],
            EnvelopeStrategy::Exhaustive,
            &hep_combine::quiet,
        )
        .unwrap();
        let env_opts = EnvelopePlotOptions {
            x_label: Some(r"Signal strength $\mu$".to_string()),
            title: Some(r"$H \to \gamma\gamma$ discrete profiling envelope".to_string()),
            lumi_label: Some(r"138 fb$^{-1}$ (13 TeV)".to_string()),
            show_bma: true,
            show_switching_points: true,
            show_points: true,
            ..EnvelopePlotOptions::default()
        };
        for ext in ["svg", "png", "pdf"] {
            let p = tmp_dir.join(format!("envelope_scan.{ext}"));
            plot_envelope_scan(&scan, &p, &env_opts).unwrap();
            let bytes = std::fs::read(&p).unwrap();
            assert!(bytes.len() > 200, "envelope_scan.{ext} too small");
            match ext {
                "svg" => assert!(String::from_utf8_lossy(&bytes).contains("<svg")),
                "png" => assert_eq!(&bytes[0..4], b"\x89PNG"),
                "pdf" => assert_eq!(&bytes[0..5], b"%PDF-"),
                _ => {}
            }
            let _ = std::fs::remove_file(&p);
        }

        // Bias study Heatmap mode (full M x M + envelope matrix).
        let hm_opts = BiasPlotOptions {
            mode: Some(BiasPlotMode::Heatmap),
            title: Some("Discrete Profiling Bias Matrix".to_string()),
            lumi_label: Some(r"138 fb$^{-1}$ (13 TeV)".to_string()),
            ..BiasPlotOptions::default()
        };
        for ext in ["svg", "png", "pdf"] {
            let p = tmp_dir.join(format!("bias_heatmap.{ext}"));
            plot_bias_study(&study, &p, &hm_opts).unwrap();
            let bytes = std::fs::read(&p).unwrap();
            assert!(bytes.len() > 200, "bias_heatmap.{ext} too small");
            match ext {
                "svg" => assert!(String::from_utf8_lossy(&bytes).contains("<svg")),
                "png" => assert_eq!(&bytes[0..4], b"\x89PNG"),
                "pdf" => assert_eq!(&bytes[0..5], b"%PDF-"),
                _ => {}
            }
            let _ = std::fs::remove_file(&p);
        }

        // Bias study Pull Histogram mode (1 truth x envelope with unit-Gaussian overlay).
        let single_cfg = BiasStudyConfig::default()
            .with_truth_combos(vec![vec![0]])
            .with_fit_fixed_combos(false)
            .with_injected_signals(vec![1.0])
            .with_n_toys(30)
            .with_seed(99)
            .with_strategy(EnvelopeStrategy::Exhaustive)
            .with_pull_threshold(0.14);
        let single_study = run_bias_study(&model, &single_cfg, &hep_combine::quiet).unwrap();
        assert_eq!(single_study.cells.len(), 1);
        let hist_opts = BiasPlotOptions {
            title: Some("Envelope Pull Distribution".to_string()),
            lumi_label: Some(r"138 fb$^{-1}$ (13 TeV)".to_string()),
            ..BiasPlotOptions::default()
        };
        for ext in ["svg", "png", "pdf"] {
            let p = tmp_dir.join(format!("bias_pull_hist.{ext}"));
            plot_bias_study(&single_study, &p, &hist_opts).unwrap();
            let bytes = std::fs::read(&p).unwrap();
            assert!(bytes.len() > 200, "bias_pull_hist.{ext} too small");
            match ext {
                "svg" => assert!(String::from_utf8_lossy(&bytes).contains("<svg")),
                "png" => assert_eq!(&bytes[0..4], b"\x89PNG"),
                "pdf" => assert_eq!(&bytes[0..5], b"%PDF-"),
                _ => {}
            }
            let _ = std::fs::remove_file(&p);
        }
        let _ = std::fs::remove_dir(&tmp_dir);
    }
}

// ============================================================================
// 5. Validation & Error-Handling Hygiene
// ============================================================================

#[test]
fn validation_and_error_handling() {
    let mut model = build_hgg_multipdf_model();
    assert!(model.lock_index("nonexistent", 0).is_err());
    assert!(model.lock_index("pdfindex", 99).is_err());
    assert!(model.unlock_index("nonexistent").is_err());
    assert!(model.materialize(&[]).is_err());
    assert!(model.materialize(&[9]).is_err());

    assert!(profile_envelope_1d(
        &model,
        "unknown_poi",
        &[0.0, 1.0],
        &[],
        EnvelopeStrategy::Auto,
        &hep_combine::quiet
    )
    .is_err());

    assert!(run_bias_study(
        &model,
        &BiasStudyConfig::default().with_n_toys(0),
        &hep_combine::quiet
    )
    .is_err());

    // Duplicate slot name rejected.
    let dup = model.slots[0].clone();
    assert!(DiscreteModel::new(model.base.clone(), vec![model.slots[0].clone(), dup]).is_err());
}
