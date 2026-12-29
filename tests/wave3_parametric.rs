//! Comprehensive verification and live ROOT 6.30 / CMS Combine v10.3.1 oracle suite for
//! Wave 3 Stage 3B-1 (`src/parametric.rs` & `src/plots/parametric.rs`, `G2.04`–`G2.05`).
//!
//! Offline deterministic assertions embedded from live `cascades-combine` (`ROOT 6.30/07`,
//! `Combine v10.3.1`) runs, plus exact analytic gradient checks (`< 1e-6`), 2D conditional &
//! 3D factorized `ProdPdf` fits, large-N parallel `rayon` evaluation, Asimov & toy closure,
//! saddle-point guard checks (`REV-NUM-03`), and publication-grade SVG/PNG/PDF plotting.

#![allow(clippy::excessive_precision, clippy::approx_constant)]

mod common;
use common::assert_close;

use hep_combine::datacard;
use hep_combine::fit::Rng;
use hep_combine::model::Model;
use hep_combine::parametric::{
    asymptotic_limits_parametric, fit_parametric, fit_parametric_with, generate_asimov_parametric,
    generate_asimov_parametric_at, generate_toy_parametric, multidim_grid_parametric,
    profile_nll_1d_parametric, significance_parametric, singles_parametric, BinnedParametricData,
    ChannelData, ParamComponent, ParametricChannel, ParametricFitOptions, ParametricModel,
    ParametricPoiSpec, UnbinnedDataset,
};
use hep_combine::pdfs::{
    DoubleCrystalBall, Exponential, Gaussian, Landau, ParamRef, Pdf, ProdFactor, ProdPdf,
    VarBinding,
};
use hep_combine::stats::{LimitRule, LimitsOptions, SignificanceOptions};

/// Audit exact analytic gradient of `model.nll_and_grad` (or `nll_and_grad_weight_squared`)
/// against central finite differences for all free parameters (`< 1e-6` relative error).
fn audit_model_gradient(
    label: &str,
    model: &ParametricModel,
    params: &[f64],
    weight_squared: bool,
) {
    let (v0, grad) = if weight_squared {
        model.nll_and_grad_weight_squared(params)
    } else {
        model.nll_and_grad(params)
    };
    assert!(v0.is_finite(), "{label}: NLL is not finite ({v0})");
    assert_eq!(grad.len(), params.len());

    for j in 0..params.len() {
        if model.constant.contains(&j) {
            continue;
        }
        let step = 1e-6 * params[j].abs().max(1.0);
        let mut p_hi = params.to_vec();
        let mut p_lo = params.to_vec();
        p_hi[j] += step;
        p_lo[j] -= step;
        let v_hi = if weight_squared {
            model.nll_and_grad_weight_squared(&p_hi).0
        } else {
            model.nll(&p_hi)
        };
        let v_lo = if weight_squared {
            model.nll_and_grad_weight_squared(&p_lo).0
        } else {
            model.nll(&p_lo)
        };
        let fd = (v_hi - v_lo) / (2.0 * step);
        assert_close(
            grad[j],
            fd,
            2.5e-7,
            1e-6,
            &format!("{label} grad[{}='{}']", j, model.names[j]),
        );
    }
}

/// Regenerate the exact deterministic 500-event H->gg dataset (SplitMix64 seed 20260401)
/// matching our live ROOT 6.30 / Combine v10.3.1 oracle script bit-for-bit.
fn make_hgg_events() -> Vec<f64> {
    let mut rng = Rng::new(20260401);
    let (lo, hi, lam0) = (105.0_f64, 160.0_f64, -0.035_f64);
    let mut ev = Vec::with_capacity(500);
    for _ in 0..55 {
        loop {
            let v = rng.normal(125.0, 1.6);
            if (lo..=hi).contains(&v) {
                ev.push(v);
                break;
            }
        }
    }
    let e_lo = (lam0 * lo).exp();
    let e_hi = (lam0 * hi).exp();
    for _ in 0..445 {
        let u = rng.uniform();
        ev.push((e_lo + u * (e_hi - e_lo)).ln() / lam0);
    }
    ev
}

/// Build the Oracle 1 H->gg unbinned EML model (`DoubleCrystalBall` + `Exponential`, 500 events).
fn build_oracle1_hgg_model() -> ParametricModel {
    let ev = make_hgg_events();
    let sum: f64 = ev.iter().sum();
    // Exact dataset parity checksum with live Python SplitMix64 script.
    assert_close(
        sum,
        62582.734833609931,
        1e-9,
        1e-12,
        "O1 dataset sum checksum",
    );

    let mut m = ParametricModel::new();
    let r_idx = m.add_poi("r", 1.0, (-5.0, 10.0)).unwrap();
    let nbkg_idx = m.add_param("nbkg", 450.0, (1.0, 2000.0)).unwrap();
    let lam_idx = m.add_param("lam", -0.035, (-0.5, -0.001)).unwrap();

    let sig_pdf = Pdf::DoubleCrystalBall(DoubleCrystalBall {
        obs_idx: 0,
        mean: ParamRef::Const(125.0),
        sigma: ParamRef::Const(1.6),
        alpha_l: ParamRef::Const(1.4),
        n_l: ParamRef::Const(4.0),
        alpha_r: ParamRef::Const(1.6),
        n_r: ParamRef::Const(5.0),
    });
    let bkg_pdf = Pdf::Exponential(Exponential {
        obs_idx: 0,
        lambda: ParamRef::Param(lam_idx),
    });
    let sig_yield = ParamRef::from_expr_str("40.0 * @0", vec![r_idx]).unwrap();

    let ds = UnbinnedDataset::from_1d("mgg", ev).unwrap();
    m.add_channel(ParametricChannel::Unbinned {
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
                pdf: bkg_pdf,
                yield_ref: ParamRef::Param(nbkg_idx),
                is_signal: false,
            },
        ],
        data: ds,
        masked: false,
        extended: true,
    })
    .unwrap();
    m
}

// ============================================================================
// 1. Live RooFit / Combine Oracle 1: 1D Unbinned H->gg EML (DCB + Exp, 500 ev)
// ============================================================================

#[test]
fn oracle1_unbinned_hgg_dcb_exp_matches_live_roofit_and_combine() {
    let m = build_oracle1_hgg_model();

    // 1. Analytic gradient audit against central finite differences.
    audit_model_gradient("O1 H->gg EML", &m, &[1.2, 455.0, -0.032], false);

    // 2. Global MLE & Hesse errors vs live ROOT 6.30 RooFit fitTo(..., Extended=True, Strategy=2).
    let fit = fit_parametric(&m, &[], None, &hep_combine::quiet).unwrap();
    assert!(fit.converged, "O1 fit did not converge: {}", fit.message);
    assert!(fit.edm >= 0.0 && fit.edm < 1e-6);
    let r_hat = fit.point[m.index("r").unwrap()];
    let nbkg_hat = fit.point[m.index("nbkg").unwrap()];
    let lam_hat = fit.point[m.index("lam").unwrap()];
    let r_err = fit.errors[fit.names.iter().position(|n| n == "r").unwrap()];
    let nbkg_err = fit.errors[fit.names.iter().position(|n| n == "nbkg").unwrap()];
    let lam_err = fit.errors[fit.names.iter().position(|n| n == "lam").unwrap()];

    assert_close(r_hat, 1.234034376800, 1e-5, 1e-4, "O1 r_hat vs RooFit");
    assert_close(
        nbkg_hat,
        450.611504363587,
        1e-3,
        1e-4,
        "O1 nbkg_hat vs RooFit",
    );
    assert_close(
        lam_hat,
        -0.030290249304,
        3.5e-6,
        1e-4,
        "O1 lam_hat vs RooFit",
    );
    assert_close(r_err, 0.285114515526, 1e-5, 5e-4, "O1 r_err vs RooFit");
    assert_close(
        nbkg_err,
        23.049147825249,
        1e-3,
        5e-4,
        "O1 nbkg_err vs RooFit",
    );
    assert_close(lam_err, 0.003175940387, 1e-6, 5e-4, "O1 lam_err vs RooFit");

    // 3. Discovery Significance vs live Combine v10.3.1 (-M Significance).
    let sig_obs =
        significance_parametric(&m, &SignificanceOptions::default(), &hep_combine::quiet).unwrap();
    assert_close(
        sig_obs.significance,
        5.12007,
        1e-4,
        1e-3,
        "O1 obs Z (capped) vs Combine",
    );
    assert_close(
        sig_obs.q0,
        sig_obs.significance.powi(2),
        1e-10,
        1e-10,
        "O1 obs q0 vs Z^2",
    );

    let sig_uncapped = significance_parametric(
        &m,
        &SignificanceOptions::default().with_uncapped(true),
        &hep_combine::quiet,
    )
    .unwrap();
    assert_close(
        sig_uncapped.significance,
        5.12008,
        1e-4,
        1e-3,
        "O1 obs Z (uncapped) vs Combine",
    );

    let sig_exp = significance_parametric(
        &m,
        &SignificanceOptions::default()
            .with_expected(true)
            .with_expect_signal(1.0),
        &hep_combine::quiet,
    )
    .unwrap();
    assert_close(
        sig_exp.significance,
        4.20012,
        1e-4,
        1e-3,
        "O1 exp Z (mu=1) vs Combine",
    );

    // 4. AsymptoticLimits vs live Combine v10.3.1 (qtilde=1 CLs, qtilde=1 Pmu, qtilde=0, blind).
    let lim_cls =
        asymptotic_limits_parametric(&m, &LimitsOptions::default(), &hep_combine::quiet).unwrap();
    // Combine uses 0.5% binary-search precision; our brentq solves to 1e-7, matching Combine within < 1e-3.
    assert_close(
        lim_cls.observed.unwrap(),
        1.7263,
        5e-4,
        2e-3,
        "O1 CLs obs vs Combine",
    );
    let exp_cls_oracle = [0.2474, 0.3336, 0.4727, 0.6780, 0.9360];
    for (k, &ora) in exp_cls_oracle.iter().enumerate() {
        assert_close(
            lim_cls.expected[k],
            ora,
            5e-4,
            2.2e-3,
            &format!("O1 CLs exp[{k}] vs Combine"),
        );
    }

    // Native Pmu (legacy_pmu_compat = false): REV-STAT-03 gives exact 0.0 when s_q <= 0 (exp-2 at 95% CL).
    let lim_pmu = asymptotic_limits_parametric(
        &m,
        &LimitsOptions::default().with_rule(LimitRule::Pmu),
        &hep_combine::quiet,
    )
    .unwrap();
    assert_close(
        lim_pmu.observed.unwrap(),
        1.7263,
        5e-4,
        2e-3,
        "O1 Pmu obs vs Combine",
    );
    assert_eq!(
        lim_pmu.expected[0], 0.0,
        "O1 native Pmu exp[0] must be 0.0 (REV-STAT-03)"
    );
    let exp_pmu_oracle = [0.0736, 0.1484, 0.3926, 0.6555, 0.9284];
    for (k, &ora) in exp_pmu_oracle.iter().enumerate().skip(1) {
        assert_close(
            lim_pmu.expected[k],
            ora,
            1e-3,
            2.5e-3,
            &format!("O1 Pmu exp[{k}] vs Combine"),
        );
    }
    // Legacy Combine compat mode (legacy_pmu_compat = true) reproduces Combine's squared exp-2 branch.
    let lim_pmu_legacy = asymptotic_limits_parametric(
        &m,
        &LimitsOptions::default()
            .with_rule(LimitRule::Pmu)
            .with_legacy_pmu_compat(true),
        &hep_combine::quiet,
    )
    .unwrap();
    for (k, &ora) in exp_pmu_oracle.iter().enumerate() {
        let atol = if k == 0 { 3e-3 } else { 1e-3 };
        assert_close(
            lim_pmu_legacy.expected[k],
            ora,
            atol,
            2.5e-3,
            &format!("O1 Pmu legacy exp[{k}] vs Combine"),
        );
    }

    // qtilde=0 CLs: finite monotonic quantiles (cleanly avoiding Combine's -19.9997 negative-branch bug).
    let lim_q0 = asymptotic_limits_parametric(
        &m,
        &LimitsOptions::default().with_qtilde(false),
        &hep_combine::quiet,
    )
    .unwrap();
    assert_close(
        lim_q0.observed.unwrap(),
        1.7263,
        5e-4,
        2e-3,
        "O1 qtilde=0 obs vs Combine",
    );
    assert!(lim_q0
        .expected
        .windows(2)
        .all(|w| w[0] > 0.0 && w[1] > w[0]));

    let lim_blind = asymptotic_limits_parametric(
        &m,
        &LimitsOptions::default().with_blind(true),
        &hep_combine::quiet,
    )
    .unwrap();
    assert!(lim_blind.observed.is_none());
    assert!(lim_blind
        .expected
        .windows(2)
        .all(|w| w[0] > 0.0 && w[1] > w[0]));

    // 5. 1D profile scan & MultiDim grid + singles vs Combine MultiDimFit (--algo singles).
    let scan = profile_nll_1d_parametric(
        &m,
        "r",
        &[0.0, 0.5, 1.0, r_hat, 1.5, 2.0],
        &[],
        &hep_combine::quiet,
    )
    .unwrap();
    assert_eq!(scan.len(), 6);
    assert!(scan
        .iter()
        .all(|&(_, td, conv)| td.is_finite() && td >= 0.0 && conv));
    assert_close(
        scan[0].1,
        sig_obs.q0,
        1e-4,
        1e-4,
        "O1 profile scan at r=0 equals q0",
    );
    assert!(scan[3].1 < 1e-8, "profile scan at MLE must vanish");

    let mdf = multidim_grid_parametric(
        &m,
        &[
            ParametricPoiSpec {
                name: "r".into(),
                min: 0.6,
                max: 1.8,
                n_points: 5,
            },
            ParametricPoiSpec {
                name: "lam".into(),
                min: -0.036,
                max: -0.024,
                n_points: 4,
            },
        ],
        &[],
        &hep_combine::quiet,
    )
    .unwrap();
    assert_eq!(mdf.points.len(), 20);
    assert!(mdf.points.iter().all(|p| p.converged && p.delta_nll >= 0.0));
    let r_single = &mdf.singles[0];
    assert_close(
        r_single.best,
        1.234,
        1e-3,
        1e-3,
        "O1 singles best r vs Combine",
    );
    assert_close(
        r_single.err_lo_68,
        0.276,
        1.5e-3,
        5e-3,
        "O1 singles err_lo vs Combine",
    );
    assert_close(
        r_single.err_hi_68,
        0.294,
        1.5e-3,
        5e-3,
        "O1 singles err_hi vs Combine",
    );
    assert!(r_single.lo_95 < r_single.lo_68 && r_single.hi_95 > r_single.hi_68);
}

// ============================================================================
// 2. Live RooFit Oracle 2: Weighted UnbinnedDataset with SumW2Error(True)
// ============================================================================

#[test]
fn oracle2_weighted_unbinned_sumw2_matches_live_roofit() {
    let mut rng = Rng::new(20260402);
    let (lo, hi, lam0) = (100.0_f64, 160.0_f64, -0.04_f64);
    let mut xs = Vec::with_capacity(400);
    let mut ws = Vec::with_capacity(400);
    for _ in 0..60 {
        let v = loop {
            let x = rng.normal(125.0, 2.0);
            if (lo..=hi).contains(&x) {
                break x;
            }
        };
        let wt = 0.5 + 2.0 * rng.uniform();
        xs.push(v);
        ws.push(wt);
    }
    let e_lo = (lam0 * lo).exp();
    let e_hi = (lam0 * hi).exp();
    for _ in 0..340 {
        let u = rng.uniform();
        let v = (e_lo + u * (e_hi - e_lo)).ln() / lam0;
        let wt = 0.5 + 2.0 * rng.uniform();
        xs.push(v);
        ws.push(wt);
    }

    let ds = UnbinnedDataset::from_1d("x2", xs)
        .unwrap()
        .with_weights(ws)
        .unwrap();
    // Exact checksum parity with live ROOT 6.30 oracle script.
    assert_close(
        ds.columns[0].iter().sum(),
        47720.380478509891,
        1e-9,
        1e-12,
        "O2 sum_x",
    );
    assert_close(ds.sum_weights, 605.301525516193, 1e-9, 1e-12, "O2 sum_w");
    assert_close(
        ds.sum_weights_sq(),
        1053.659139192726,
        1e-9,
        1e-12,
        "O2 sum_w2",
    );

    let mut m = ParametricModel::new();
    let lam_idx = m
        .add_param("lam2", -0.04, (f64::NEG_INFINITY, f64::INFINITY))
        .unwrap();
    let nbkg_idx = m
        .add_param("nbkg2", 425.0, (f64::NEG_INFINITY, f64::INFINITY))
        .unwrap();
    let nsig_idx = m
        .add_poi("nsig2", 75.0, (f64::NEG_INFINITY, f64::INFINITY))
        .unwrap();

    let sig_pdf = Pdf::Gaussian(Gaussian {
        obs_idx: 0,
        mean: ParamRef::Const(125.0),
        sigma: ParamRef::Const(2.0),
    });
    let bkg_pdf = Pdf::Exponential(Exponential {
        obs_idx: 0,
        lambda: ParamRef::Param(lam_idx),
    });
    m.add_channel(ParametricChannel::Unbinned {
        name: "weighted".into(),
        observables: vec!["x2".into()],
        domain: vec![(lo, hi)],
        components: vec![
            ParamComponent {
                name: "sig".into(),
                pdf: sig_pdf,
                yield_ref: ParamRef::Param(nsig_idx),
                is_signal: true,
            },
            ParamComponent {
                name: "bkg".into(),
                pdf: bkg_pdf,
                yield_ref: ParamRef::Param(nbkg_idx),
                is_signal: false,
            },
        ],
        data: ds,
        masked: false,
        extended: true,
    })
    .unwrap();

    // Audit both normal and weight-squared analytic gradients.
    audit_model_gradient("O2 weighted NLL(w)", &m, &[-0.041, 520.0, 85.0], false);
    audit_model_gradient("O2 weighted NLL(w^2)", &m, &[-0.041, 520.0, 85.0], true);

    // 1. Standard Hesse (sumw2_error = false) vs RooFit SumW2Error(False).
    let res_no = fit_parametric(&m, &[], None, &hep_combine::quiet).unwrap();
    assert!(res_no.converged);
    assert_close(res_no.values[0], -0.041021813399, 1e-7, 1e-5, "O2 lam_hat");
    assert_close(
        res_no.values[1],
        521.615352743829,
        1e-4,
        1e-5,
        "O2 nbkg_hat",
    );
    assert_close(res_no.values[2], 83.685880249489, 1e-4, 1e-5, "O2 nsig_hat");
    assert_close(
        res_no.errors[0],
        0.002947665233,
        1e-6,
        1e-3,
        "O2 Hesse err lam",
    );
    assert_close(
        res_no.errors[1],
        24.588945772997,
        1e-3,
        1e-3,
        "O2 Hesse err nbkg",
    );
    assert_close(
        res_no.errors[2],
        12.939394333580,
        1e-3,
        1e-3,
        "O2 Hesse err nsig",
    );

    // 2. RooFit SumW2Error(True) covariance (sumw2_error = true): match ENTIRE 3x3 matrix to < 1e-3!
    let opts_s2 = ParametricFitOptions {
        sumw2_error: true,
        ..ParametricFitOptions::default()
    };
    let res_s2 = fit_parametric_with(&m, &[], None, &opts_s2, &hep_combine::quiet).unwrap();
    assert!(res_s2.converged);
    let oracle_cov_s2 = [
        [
            1.5191904302005373e-05,
            0.007880489917588569,
            -0.007680321156111495,
        ],
        [
            0.007880489917588569,
            1060.3930424165583,
            -145.37164800744512,
        ],
        [
            -0.007680321156111495,
            -145.37164800744512,
            284.0071352757318,
        ],
    ];
    assert_close(
        res_s2.errors[0],
        0.003897679348,
        1e-6,
        1e-3,
        "O2 SumW2 err lam",
    );
    assert_close(
        res_s2.errors[1],
        32.563676733695,
        1e-3,
        1e-3,
        "O2 SumW2 err nbkg",
    );
    assert_close(
        res_s2.errors[2],
        16.852511245382,
        1e-3,
        1e-3,
        "O2 SumW2 err nsig",
    );
    for (r, row) in oracle_cov_s2.iter().enumerate() {
        for (c, &expected) in row.iter().enumerate() {
            assert_close(
                res_s2.covariance[(r, c)],
                expected,
                1e-9,
                1e-3,
                &format!("O2 SumW2 cov[{r},{c}] vs live RooFit"),
            );
        }
    }

    // 3. Exact per_event_gradients & Huber-White / Langenbruch sandwich covariance H^-1 J H^-1.
    let ev_grads = m.channels[0].per_event_gradients(&res_no.point).unwrap();
    assert_eq!(ev_grads.len(), 400);
    // Verify sum_e w_e * grad_theta ln f_e == grad_theta N_tot - grad_theta NLL_ext (== 0 at MLE for lam, == 1 for yields!).
    let mut sum_w_g = [0.0_f64; 3];
    for (we, g_ev) in &ev_grads {
        for k in 0..3 {
            sum_w_g[k] += we * g_ev[k];
        }
    }
    assert_close(sum_w_g[0], 0.0, 1e-6, 1e-6, "O2 score sum lam == 0 at MLE");
    assert_close(sum_w_g[1], 1.0, 1e-6, 1e-6, "O2 score sum nbkg == 1 at MLE");
    assert_close(sum_w_g[2], 1.0, 1e-6, 1e-6, "O2 score sum nsig == 1 at MLE");

    let cov_sand = m
        .sandwich_covariance(&res_no.point, &[0, 1, 2], &res_no.covariance)
        .unwrap();
    // Exact compound-Poisson identity: Var(nsig + nbkg) == sum(w_e^2) identically!
    let var_ntot = cov_sand[(1, 1)] + cov_sand[(2, 2)] + 2.0 * cov_sand[(1, 2)];
    assert_close(
        var_ntot,
        1053.659139192726,
        1e-8,
        1e-8,
        "O2 sandwich Var(nsig+nbkg) == sum(w^2)",
    );
}

// ============================================================================
// 3. Live Combine Oracle 3: BinnedParametric with Variable Bin Edges
// ============================================================================

#[test]
fn oracle3_binned_parametric_variable_edges_matches_live_combine() {
    let edges = vec![
        100.0, 108.0, 114.0, 118.0, 121.0, 123.0, 125.0, 127.0, 129.0, 132.0, 137.0, 145.0, 160.0,
    ];
    let counts = vec![
        139.0, 74.0, 42.0, 31.0, 29.0, 36.0, 39.0, 26.0, 20.0, 27.0, 32.0, 40.0,
    ];

    let mut m = ParametricModel::new();
    let r_idx = m.add_poi("r", 1.0, (-5.0, 10.0)).unwrap();
    let nbkg_idx = m.add_param("nbkg", 500.0, (1.0, 5000.0)).unwrap();
    let lam_idx = m.add_param("lam", -0.038, (-0.5, -0.001)).unwrap();

    let sig_pdf = Pdf::Gaussian(Gaussian {
        obs_idx: 0,
        mean: ParamRef::Const(125.0),
        sigma: ParamRef::Const(2.2),
    });
    let bkg_pdf = Pdf::Exponential(Exponential {
        obs_idx: 0,
        lambda: ParamRef::Param(lam_idx),
    });
    let sig_yield = ParamRef::from_expr_str("35.0 * @0", vec![r_idx]).unwrap();
    let data = BinnedParametricData::new("x3", edges.clone(), counts).unwrap();

    m.add_channel(ParametricChannel::BinnedParametric {
        name: "ch1".into(),
        observable: "x3".into(),
        bin_edges: edges,
        components: vec![
            ParamComponent {
                name: "sig".into(),
                pdf: sig_pdf,
                yield_ref: sig_yield,
                is_signal: true,
            },
            ParamComponent {
                name: "bkg".into(),
                pdf: bkg_pdf,
                yield_ref: ParamRef::Param(nbkg_idx),
                is_signal: false,
            },
        ],
        data,
        masked: false,
    })
    .unwrap();

    // 1. Exact analytic gradient audit.
    audit_model_gradient("O3 BinnedParametric", &m, &[1.8, 470.0, -0.037], false);

    // 2. MLE & Hesse errors vs live RooFit IntegrateBins / Combine RooBinSamplingPdf.
    let fit = fit_parametric(&m, &[], None, &hep_combine::quiet).unwrap();
    assert!(fit.converged);
    assert_close(
        fit.point[0],
        2.106394830080,
        1e-5,
        1e-4,
        "O3 r_hat vs Combine",
    );
    assert_close(
        fit.point[1],
        461.359968946093,
        1e-3,
        3e-4,
        "O3 nbkg_hat vs Combine",
    );
    assert_close(
        fit.point[2],
        -0.038609538335,
        1e-6,
        1e-4,
        "O3 lam_hat vs Combine",
    );
    assert_close(
        fit.errors[0],
        0.358376152606,
        1e-4,
        1e-3,
        "O3 r_err vs Combine",
    );
    assert_close(
        fit.errors[1],
        23.345867321011,
        1e-2,
        1e-3,
        "O3 nbkg_err vs Combine",
    );
    assert_close(
        fit.errors[2],
        0.003115399627,
        1e-6,
        1e-3,
        "O3 lam_err vs Combine",
    );

    // 3. Singles 68% interval vs Combine MultiDimFit.
    let singles = singles_parametric(&m, &["r".into()], &[], &hep_combine::quiet).unwrap();
    assert_close(
        singles[0].err_lo_68,
        0.349,
        2e-3,
        5e-3,
        "O3 singles err_lo vs Combine",
    );
    assert_close(
        singles[0].err_hi_68,
        0.368,
        2e-3,
        5e-3,
        "O3 singles err_hi vs Combine",
    );

    // 4. Discovery Significance vs live Combine.
    let sig =
        significance_parametric(&m, &SignificanceOptions::default(), &hep_combine::quiet).unwrap();
    assert_close(
        sig.significance,
        7.15909,
        1e-4,
        1e-3,
        "O3 Significance Z vs Combine",
    );

    // 5. AsymptoticLimits: observed matches live Combine v10.3.1 (2.7192);
    //    expected quantiles match live ROOT 6.30 RooFit exact variable-bin IntegrateBins(1e-8)
    //    Asimov limits to < 1e-4 (Combine v10.3.1's `RooBinSamplingPdf` Asimov builder has a known
    //    bug on variable-width bins that drops the last bin [145, 160] and yields 11 RooDataSet entries).
    let lim =
        asymptotic_limits_parametric(&m, &LimitsOptions::default(), &hep_combine::quiet).unwrap();
    assert_close(
        lim.observed.unwrap(),
        2.7192,
        1e-3,
        2e-3,
        "O3 obs limit vs Combine",
    );
    let exp_oracle = [0.28998557, 0.39082514, 0.55264522, 0.78944780, 1.08342519];
    for (k, &ora) in exp_oracle.iter().enumerate() {
        assert_close(
            lim.expected[k],
            ora,
            1e-4,
            2e-4,
            &format!("O3 exp[{k}] vs RooFit exact binned Asimov"),
        );
    }
}

// ============================================================================
// 4. Live Combine Oracle 4: Simultaneous Hybrid (Unbinned H->gg + Binned H->bb)
// ============================================================================

#[test]
fn oracle4_simultaneous_hybrid_unbinned_plus_binned_datacard_matches_live_combine() {
    let ev = make_hgg_events();

    // Parse binned H->bb counting datacard into crate::model::Model.
    let hbb_card_text = "\
imax 2
jmax 1
kmax 2
bin            hbb_sr  hbb_cr
observation      148     210
bin            hbb_sr  hbb_sr  hbb_cr  hbb_cr
process        sig_bb  bkg_bb  sig_bb  bkg_bb
process          0       1       0       1
rate           32.0    105.0    2.0    200.0
lumi      lnN  1.05     -      1.05     -
bkg_syst  lnN   -      1.12     -      1.12
";
    let hbb_card = datacard::parse("o4_hbb.txt", hbb_card_text).unwrap();
    let mut hbb_model = Model::new(&hbb_card, None).unwrap();
    let hbb_r_idx = hbb_model.primary_poi();
    hbb_model.bounds[hbb_r_idx] = (-5.0, 10.0);

    // Build combined ParametricModel: Unbinned H->gg + BinnedTemplate H->bb sharing `r` & `lumi`!
    let mut comb = ParametricModel::new();
    let r_idx = comb.add_poi("r", 1.0, (-5.0, 10.0)).unwrap();
    let lumi_idx = comb.add_param("lumi", 0.0, (-7.0, 7.0)).unwrap();
    comb.add_gaussian_constraint(lumi_idx, 0.0, 1.0).unwrap();
    let nbkg_idx = comb.add_param("nbkg", 450.0, (1.0, 2000.0)).unwrap();
    let lam_idx = comb.add_param("lam", -0.035, (-0.5, -0.001)).unwrap();

    // Unbinned H->gg signal scaled by `40.0 * r * exp(ln(1.05) * lumi)` matching `lumi lnN 1.05`.
    let sig_yield =
        ParamRef::from_expr_str("40.0 * @0 * exp(log(1.05) * @1)", vec![r_idx, lumi_idx]).unwrap();
    let ds = UnbinnedDataset::from_1d("mgg", ev).unwrap();
    comb.add_channel(ParametricChannel::Unbinned {
        name: "hgg".into(),
        observables: vec!["mgg".into()],
        domain: vec![(105.0, 160.0)],
        components: vec![
            ParamComponent {
                name: "sig4".into(),
                pdf: Pdf::Gaussian(Gaussian {
                    obs_idx: 0,
                    mean: ParamRef::Const(125.0),
                    sigma: ParamRef::Const(1.6),
                }),
                yield_ref: sig_yield,
                is_signal: true,
            },
            ParamComponent {
                name: "bkg4".into(),
                pdf: Pdf::Exponential(Exponential {
                    obs_idx: 0,
                    lambda: ParamRef::Param(lam_idx),
                }),
                yield_ref: ParamRef::Param(nbkg_idx),
                is_signal: false,
            },
        ],
        data: ds,
        masked: false,
        extended: true,
    })
    .unwrap();

    // Embed binned H->bb datacard model via add_binned_template (auto-maps `r` & `lumi`, sets `skip_constraints`).
    comb.add_binned_template("hbb", hbb_model.clone()).unwrap();
    assert_eq!(comb.channels.len(), 2);
    // Verify `lumi` constraint is NOT double-counted: exactly 2 Gaussian constraints total (`lumi`, `bkg_syst`).
    assert_eq!(comb.constraints.len(), 2);

    // 1. Analytic gradient audit of the full 5-parameter hybrid model (< 1e-6).
    let test_pt = vec![1.1, 0.25, 455.0, -0.031, 0.3];
    audit_model_gradient("O4 Hybrid H->gg + H->bb", &comb, &test_pt, false);

    // 2. Fit combined model vs live Combine v10.3.1 (combineCards.py hgg + hbb).
    let fit_comb = fit_parametric(&comb, &[], None, &hep_combine::quiet).unwrap();
    assert!(
        fit_comb.converged,
        "O4 hybrid fit failed: {}",
        fit_comb.message
    );
    let idx_r = comb.index("r").unwrap();
    let idx_lumi = comb.index("lumi").unwrap();
    let idx_bs = comb.index("bkg_syst").unwrap();
    let idx_lam = comb.index("lam").unwrap();
    let err_of = |name: &str| {
        let pos = fit_comb.names.iter().position(|n| n == name).unwrap();
        fit_comb.errors[pos]
    };

    // Live Combine v10.3.1 tight-tolerance (--cminDefaultMinimizerStrategy 2 --cminDefaultMinimizerTolerance 1e-4) oracle.
    assert_close(
        fit_comb.point[idx_r],
        1.150309919740,
        1e-5,
        1e-4,
        "O4 hybrid r_hat vs Combine",
    );
    assert_close(
        err_of("r"),
        0.232079230425,
        1e-4,
        1e-3,
        "O4 hybrid r_err vs Combine",
    );
    assert_close(
        fit_comb.point[idx_lumi],
        -0.000002125300,
        1e-4,
        1e-3,
        "O4 hybrid lumi_hat vs Combine",
    );
    assert_close(
        fit_comb.point[idx_bs],
        0.300933277412,
        1e-4,
        5e-4,
        "O4 hybrid bkg_syst_hat vs Combine",
    );
    assert_close(
        fit_comb.point[idx_lam],
        -0.030368719603,
        1e-5,
        5e-4,
        "O4 hybrid lam_hat vs Combine",
    );

    // 3. Combined uncertainty on `r` must be strictly tighter than either channel alone!
    let mut hgg_only = comb.clone();
    assert!(hgg_only.set_channel_masked("hbb", true));
    let fit_hgg = fit_parametric(&hgg_only, &[], None, &hep_combine::quiet).unwrap();
    let r_err_hgg = fit_hgg.errors[fit_hgg.names.iter().position(|n| n == "r").unwrap()];

    let fit_hbb = hep_combine::fit(&hbb_model, &[], None, &hep_combine::quiet).unwrap();
    let r_err_hbb = fit_hbb.errors[fit_hbb.names.iter().position(|n| n == "r").unwrap()];

    assert!(
        err_of("r") < r_err_hgg && err_of("r") < r_err_hbb,
        "combined r_err ({}) must be strictly tighter than H->gg ({r_err_hgg}) and H->bb ({r_err_hbb})",
        err_of("r")
    );

    // Verify masking `hgg` recovers H->bb-only MLE exactly!
    let mut hbb_only = comb.clone();
    assert!(hbb_only.set_channel_masked("hgg", true));
    let fit_hbb_masked = fit_parametric(
        &hbb_only,
        &[("nbkg".into(), 450.0), ("lam".into(), -0.035)],
        None,
        &hep_combine::quiet,
    )
    .unwrap();
    assert_close(
        fit_hbb_masked.point[idx_r],
        fit_hbb.point[hbb_r_idx],
        1e-6,
        1e-6,
        "O4 masked hgg recovers H->bb r_hat",
    );

    // 4. Hybrid Significance & AsymptoticLimits vs live Combine.
    let sig_comb =
        significance_parametric(&comb, &SignificanceOptions::default(), &hep_combine::quiet)
            .unwrap();
    assert_close(
        sig_comb.significance,
        5.88448,
        1e-4,
        1e-3,
        "O4 hybrid Z vs Combine",
    );

    let lim_comb =
        asymptotic_limits_parametric(&comb, &LimitsOptions::default(), &hep_combine::quiet)
            .unwrap();
    assert_close(
        lim_comb.observed.unwrap(),
        1.5550,
        1e-3,
        2e-3,
        "O4 hybrid obs limit vs Combine",
    );
    let exp_oracle = [0.1994, 0.2688, 0.3809, 0.5433, 0.7450];
    for (k, &ora) in exp_oracle.iter().enumerate() {
        assert_close(
            lim_comb.expected[k],
            ora,
            1e-3,
            2e-3,
            &format!("O4 hybrid exp[{k}] vs Combine"),
        );
    }
}

// ============================================================================
// 5. 2D Conditional ProdPdf (m4l | sigma_m * p(sigma_m)), Conditional-Only & 3D
// ============================================================================

#[test]
fn conditional_2d_prod_pdf_and_3d_factorized_gradients_and_mle_recovery() {
    // --- Part A: Full 2D conditional ProdPdf: p(m4l | dm4l; mu, s) * q(dm4l) + exp(m4l) * q_bkg(dm4l) ---
    let mut m = ParametricModel::new();
    let r_idx = m.add_poi("r", 1.0, (0.0, 10.0)).unwrap();
    let mu_idx = m.add_param("mu", 125.0, (115.0, 135.0)).unwrap();
    let scale_idx = m.add_param("scale", 1.0, (0.4, 2.5)).unwrap();
    let nbkg_idx = m.add_param("nbkg", 1000.0, (10.0, 5000.0)).unwrap();
    let lam_idx = m.add_param("lam", -0.025, (-0.2, -0.001)).unwrap();

    // Conditional signal width: sigma = scale * dm4l (obs 1)
    let cond_sigma = ParamRef::MixedExpr(
        hep_combine::formula::parse("@0 * @1").unwrap(),
        vec![VarBinding::Param(scale_idx), VarBinding::Obs(1)],
    );
    let sig_m4l_given_dm = Pdf::Gaussian(Gaussian {
        obs_idx: 0,
        mean: ParamRef::Param(mu_idx),
        sigma: cond_sigma,
    });
    let sig_dm = Pdf::Landau(Landau {
        obs_idx: 1,
        mpv: ParamRef::Const(1.6),
        sigma: ParamRef::Const(0.35),
    });
    let sig_2d = Pdf::Prod(ProdPdf::new(vec![
        ProdFactor {
            pdf: sig_m4l_given_dm,
            conditional_obs: Some(vec![0]),
        },
        ProdFactor {
            pdf: sig_dm,
            conditional_obs: None,
        },
    ]));

    let bkg_2d = Pdf::Prod(ProdPdf::factorized(vec![
        Pdf::Exponential(Exponential {
            obs_idx: 0,
            lambda: ParamRef::Param(lam_idx),
        }),
        Pdf::Landau(Landau {
            obs_idx: 1,
            mpv: ParamRef::Const(2.4),
            sigma: ParamRef::Const(0.55),
        }),
    ]));

    let dummy_ds = UnbinnedDataset::from_columns(
        vec!["m4l".into(), "dm4l".into()],
        vec![vec![125.0], vec![1.8]],
    )
    .unwrap();
    m.add_channel(ParametricChannel::Unbinned {
        name: "h4l".into(),
        observables: vec!["m4l".into(), "dm4l".into()],
        domain: vec![(105.0, 145.0), (0.5, 6.0)],
        components: vec![
            ParamComponent {
                name: "sig".into(),
                pdf: sig_2d,
                yield_ref: ParamRef::from_expr_str("250.0 * @0", vec![r_idx]).unwrap(),
                is_signal: true,
            },
            ParamComponent {
                name: "bkg".into(),
                pdf: bkg_2d,
                yield_ref: ParamRef::Param(nbkg_idx),
                is_signal: false,
            },
        ],
        data: dummy_ds,
        masked: false,
        extended: true,
    })
    .unwrap();

    // Generate 2D conditional toy dataset at truth params and audit exact analytic gradient + MLE recovery!
    let truth = vec![1.2, 125.3, 1.05, 1000.0, -0.028];
    let mut rng = Rng::new(777123);
    let toy_2d = generate_toy_parametric(&m, &truth, &mut rng).unwrap();
    audit_model_gradient(
        "2D conditional ProdPdf",
        &toy_2d,
        &[1.1, 124.8, 0.95, 980.0, -0.025],
        false,
    );

    let fit_2d = fit_parametric(&toy_2d, &[], None, &hep_combine::quiet).unwrap();
    assert!(
        fit_2d.converged,
        "2D conditional fit failed: {}",
        fit_2d.message
    );
    for (k, name) in ["r", "mu", "scale", "nbkg", "lam"].iter().enumerate() {
        let pull = (fit_2d.point[k] - truth[k]).abs() / fit_2d.errors[k];
        assert!(
            pull < 3.5,
            "2D conditional MLE '{name}' pull too large: got={} +/- {}, truth={} (pull={pull:.2})",
            fit_2d.point[k],
            fit_2d.errors[k],
            truth[k]
        );
    }

    // --- Part B: Conditional-only observable (domain.len() = 1 < observables.len() = 2) ---
    let mut m_cond_only = ParametricModel::new();
    let mu_c = m_cond_only.add_poi("mu", 124.5, (115.0, 135.0)).unwrap();
    let n_c = m_cond_only
        .add_param("n_sig", 180.0, (10.0, 1000.0))
        .unwrap();
    let mut rng_c = Rng::new(9090);
    let mut m_col = Vec::with_capacity(200);
    let mut dm_col = Vec::with_capacity(200);
    for _ in 0..200 {
        let dm = 0.8 + 2.0 * rng_c.uniform();
        let mv = loop {
            let x = rng_c.normal(125.2, dm);
            if (105.0..=145.0).contains(&x) {
                break x;
            }
        };
        m_col.push(mv);
        dm_col.push(dm);
    }
    let ds_c =
        UnbinnedDataset::from_columns(vec!["m4l".into(), "dm4l".into()], vec![m_col, dm_col])
            .unwrap();
    m_cond_only
        .add_channel(ParametricChannel::Unbinned {
            name: "cond_only".into(),
            observables: vec!["m4l".into(), "dm4l".into()],
            domain: vec![(105.0, 145.0)],
            components: vec![ParamComponent {
                name: "sig".into(),
                pdf: Pdf::Gaussian(Gaussian {
                    obs_idx: 0,
                    mean: ParamRef::Param(mu_c),
                    sigma: ParamRef::Obs(1),
                }),
                yield_ref: ParamRef::Param(n_c),
                is_signal: true,
            }],
            data: ds_c,
            masked: false,
            extended: true,
        })
        .unwrap();
    audit_model_gradient("Conditional-only obs", &m_cond_only, &[125.0, 195.0], false);
    let fit_c = fit_parametric(&m_cond_only, &[], None, &hep_combine::quiet).unwrap();
    assert!(fit_c.converged);
    assert!((fit_c.point[mu_c] - 125.2).abs() < 3.5 * fit_c.errors[0]);
    assert_close(
        fit_c.point[n_c],
        200.0,
        1e-6,
        1e-6,
        "Conditional-only extended N_hat == 200",
    );

    // --- Part C: 3D factorized ProdPdf ---
    let mut m3 = ParametricModel::new();
    let mu0 = m3.add_poi("mu0", 0.0, (-5.0, 5.0)).unwrap();
    let mu1 = m3.add_param("mu1", 0.0, (-5.0, 5.0)).unwrap();
    let lam2 = m3.add_param("lam2", -0.5, (-3.0, -0.05)).unwrap();
    let n3 = m3.add_param("n3", 400.0, (10.0, 2000.0)).unwrap();
    let pdf3 = Pdf::Prod(ProdPdf::factorized(vec![
        Pdf::Gaussian(Gaussian {
            obs_idx: 0,
            mean: ParamRef::Param(mu0),
            sigma: ParamRef::Const(1.0),
        }),
        Pdf::Gaussian(Gaussian {
            obs_idx: 1,
            mean: ParamRef::Param(mu1),
            sigma: ParamRef::Const(1.2),
        }),
        Pdf::Exponential(Exponential {
            obs_idx: 2,
            lambda: ParamRef::Param(lam2),
        }),
    ]));
    let seed_ds3 = UnbinnedDataset::from_columns(
        vec!["x".into(), "y".into(), "z".into()],
        vec![vec![0.0], vec![0.0], vec![1.0]],
    )
    .unwrap();
    m3.add_channel(ParametricChannel::Unbinned {
        name: "ch3d".into(),
        observables: vec!["x".into(), "y".into(), "z".into()],
        domain: vec![(-5.0, 5.0), (-6.0, 6.0), (0.0, 5.0)],
        components: vec![ParamComponent {
            name: "p3d".into(),
            pdf: pdf3,
            yield_ref: ParamRef::Param(n3),
            is_signal: true,
        }],
        data: seed_ds3,
        masked: false,
        extended: true,
    })
    .unwrap();
    let truth3 = vec![0.4, -0.7, -0.65, 500.0];
    let toy3 = generate_toy_parametric(&m3, &truth3, &mut Rng::new(314159)).unwrap();
    audit_model_gradient(
        "3D factorized ProdPdf",
        &toy3,
        &[0.2, -0.5, -0.6, 480.0],
        false,
    );
    let fit3 = fit_parametric(&toy3, &[], None, &hep_combine::quiet).unwrap();
    assert!(fit3.converged);
    for (k, &truth_val) in truth3.iter().enumerate().take(3) {
        let pull = (fit3.point[k] - truth_val).abs() / fit3.errors[k];
        assert!(pull < 3.5, "3D param {k} pull {pull:.2} too large");
    }
}

// ============================================================================
// 6. Large-N Parallel Rayon Path (>= 2048 events) & Non-Extended Likelihood
// ============================================================================

#[test]
fn large_dataset_parallel_rayon_determinism_and_non_extended_mode() {
    let mut rng = Rng::new(555001);
    let (lo, hi, lam_true) = (100.0_f64, 160.0_f64, -0.042_f64);
    let e_lo = (lam_true * lo).exp();
    let e_hi = (lam_true * hi).exp();
    let mut vals = Vec::with_capacity(4096);
    for i in 0..4096 {
        if i < 400 {
            loop {
                let x = rng.normal(125.0, 2.0);
                if (lo..=hi).contains(&x) {
                    vals.push(x);
                    break;
                }
            }
        } else {
            let u = rng.uniform();
            vals.push((e_lo + u * (e_hi - e_lo)).ln() / lam_true);
        }
    }

    let mut m_ext = ParametricModel::new();
    let ns = m_ext.add_poi("ns", 350.0, (0.0, 2000.0)).unwrap();
    let nb = m_ext.add_param("nb", 3700.0, (10.0, 10000.0)).unwrap();
    let lam = m_ext.add_param("lam", -0.04, (-0.3, -0.001)).unwrap();
    let ds = UnbinnedDataset::from_1d("m", vals).unwrap();
    m_ext
        .add_channel(ParametricChannel::Unbinned {
            name: "big".into(),
            observables: vec!["m".into()],
            domain: vec![(lo, hi)],
            components: vec![
                ParamComponent {
                    name: "sig".into(),
                    pdf: Pdf::Gaussian(Gaussian {
                        obs_idx: 0,
                        mean: ParamRef::Const(125.0),
                        sigma: ParamRef::Const(2.0),
                    }),
                    yield_ref: ParamRef::Param(ns),
                    is_signal: true,
                },
                ParamComponent {
                    name: "bkg".into(),
                    pdf: Pdf::Exponential(Exponential {
                        obs_idx: 0,
                        lambda: ParamRef::Param(lam),
                    }),
                    yield_ref: ParamRef::Param(nb),
                    is_signal: false,
                },
            ],
            data: ds,
            masked: false,
            extended: true,
        })
        .unwrap();

    // Exact analytic gradient on the parallel rayon path (>= 2048 events).
    let pt = vec![390.0, 3706.0, -0.041];
    audit_model_gradient("Parallel 4096-event extended", &m_ext, &pt, false);

    // Bit-for-bit deterministic repeatability across repeated parallel evaluations.
    let (v1, g1) = m_ext.nll_and_grad(&pt);
    let (v2, g2) = m_ext.nll_and_grad(&pt);
    assert_eq!(v1, v2);
    assert_eq!(g1, g2);

    let fit = fit_parametric(&m_ext, &[], None, &hep_combine::quiet).unwrap();
    assert!(fit.converged);
    assert_close(
        fit.point[ns] + fit.point[nb],
        4096.0,
        1e-6,
        1e-8,
        "4096-event N_tot == 4096",
    );

    // Non-extended mode: exact analytic gradient + scale invariance when yields are doubled.
    let mut m_nonext = m_ext.clone();
    if let ParametricChannel::Unbinned { extended, .. } = &mut m_nonext.channels[0] {
        *extended = false;
    }
    audit_model_gradient("Parallel 4096-event non-extended", &m_nonext, &pt, false);
    let pt_scaled = vec![2.0 * pt[0], 2.0 * pt[1], pt[2]];
    assert_close(
        m_nonext.nll(&pt),
        m_nonext.nll(&pt_scaled),
        1e-12,
        1e-12,
        "Non-extended scale invariance",
    );
}

// ============================================================================
// 7. Asimov Recovery, Toy Ensemble Closure, Helpers, & Saddle-Point Guard
// ============================================================================

#[test]
fn asimov_recovery_toys_helpers_and_saddle_guard() {
    let m = build_oracle1_hgg_model();

    // 1. Pre-fit Asimov at truth params recovers truth to < 1e-7!
    let truth = vec![1.5, 480.0, -0.033];
    let asimov = generate_asimov_parametric_at(&m, &truth).unwrap();
    let fit_a = fit_parametric(&asimov, &[], None, &hep_combine::quiet).unwrap();
    assert!(fit_a.converged);
    assert_close(fit_a.point[0], truth[0], 1e-7, 1e-7, "Asimov recovery r");
    assert_close(fit_a.point[1], truth[1], 1e-5, 1e-7, "Asimov recovery nbkg");
    assert_close(fit_a.point[2], truth[2], 1e-8, 1e-7, "Asimov recovery lam");

    // 2. Conditional post-fit Asimov at r = 0 recovers r_hat = 0 to < 1e-6!
    let asimov_b =
        generate_asimov_parametric(&m, &[("r".into(), 0.0)], &hep_combine::quiet).unwrap();
    let fit_ab = fit_parametric(&asimov_b, &[], None, &hep_combine::quiet).unwrap();
    assert!(fit_ab.converged);
    assert_close(
        fit_ab.point[0],
        0.0,
        1e-6,
        1e-6,
        "Post-fit B-only Asimov r_hat == 0",
    );

    // 3. Toy generation ensemble: verify unbiased mean recovery across 20 toys.
    let mut rng = Rng::new(202699);
    let mut r_pulls = Vec::new();
    for _ in 0..20 {
        let toy = generate_toy_parametric(&m, &truth, &mut rng).unwrap();
        let f = fit_parametric(&toy, &[], Some(&truth), &hep_combine::quiet).unwrap();
        assert!(f.converged);
        let r_err = f.errors[f.names.iter().position(|n| n == "r").unwrap()];
        r_pulls.push((f.point[0] - truth[0]) / r_err);
    }
    let mean_pull = r_pulls.iter().sum::<f64>() / r_pulls.len() as f64;
    assert!(
        mean_pull.abs() < 0.75,
        "toy ensemble mean r pull {mean_pull:.3} shows unexpected bias"
    );

    // 4. Helper APIs: channel_expected_yields & with_fixed_channel_data.
    let yields = m.channel_expected_yields(0, &truth).unwrap();
    assert_eq!(yields.len(), 2);
    assert_close(yields[0].1, 60.0, 1e-12, 1e-12, "sig expected yield");
    assert_close(yields[1].1, 480.0, 1e-12, 1e-12, "bkg expected yield");

    let new_ds = UnbinnedDataset::from_1d("mgg", vec![124.5, 125.5, 130.0]).unwrap();
    let m_replaced = m
        .with_fixed_channel_data(0, ChannelData::Unbinned(new_ds))
        .unwrap();
    if let ParametricChannel::Unbinned { data, .. } = &m_replaced.channels[0] {
        assert_eq!(data.num_events(), 3);
    } else {
        panic!("expected Unbinned channel");
    }

    // 5. Strict saddle guard (REV-NUM-03): Mexican-hat / double-well potential via formula_constraints
    //    V(x) = 0.5 * ((x^2 - 1)^2) has a stationary saddle/maximum at x = 0 with grad = 0, H = -2 < 0!
    //    Starting exactly at x = 0 with max_newton = 0 (or verifying fit does NOT falsely report
    //    converged at a negative-curvature stationary point!).
    let mut m_saddle = ParametricModel::new();
    let x_idx = m_saddle.add_poi("x", 0.0, (-3.0, 3.0)).unwrap();
    let expr = hep_combine::formula::parse("@0*@0 - 1.0").unwrap();
    m_saddle
        .add_formula_constraint("double_well", expr, vec![x_idx], 1.0)
        .unwrap();
    // At x = 0: grad = 0, H = -2 < 0 (exact stationary maximum / saddle).
    let saddle_res = fit_parametric(&m_saddle, &[], Some(&[0.0]), &hep_combine::quiet).unwrap();
    assert!(
        !saddle_res.converged || (saddle_res.point[0].abs() - 1.0).abs() < 1e-4,
        "strict saddle guard violated: reported converged={} at x={} with eig={:?}",
        saddle_res.converged,
        saddle_res.point[0],
        saddle_res.eigenvalues
    );
    if !saddle_res.converged {
        assert!(saddle_res.eigenvalues[0] < 0.0);
    }
    // Starting slightly off x = 0 (at 0.05) escapes the negative-curvature region and converges to x = +1!
    let escaped = fit_parametric(&m_saddle, &[], Some(&[0.05]), &hep_combine::quiet).unwrap();
    assert!(escaped.converged);
    assert_close(
        escaped.point[0],
        1.0,
        1e-6,
        1e-6,
        "escaped saddle to true min x=+1",
    );
    assert!(escaped.edm >= 0.0 && escaped.eigenvalues[0] > 0.0);
}

// ============================================================================
// 8. Publication-Grade Parametric Plotter (SVG, PNG, PDF)
// ============================================================================

#[cfg(feature = "plots")]
#[test]
fn plot_parametric_fit_renders_valid_svg_png_and_pdf() {
    use hep_combine::plots::parametric::{plot_parametric_fit, ParametricPlotOptions};

    let m = build_oracle1_hgg_model();
    let fit_sb = fit_parametric(&m, &[], None, &hep_combine::quiet).unwrap();
    let fit_b = fit_parametric(&m, &[("r".into(), 0.0)], None, &hep_combine::quiet).unwrap();

    let dir = std::env::temp_dir().join("hep_combine_wave3_parametric_plots");
    std::fs::create_dir_all(&dir).unwrap();

    let opts = ParametricPlotOptions {
        title: Some(r"$H \to \gamma\gamma$ Unbinned EML".into()),
        x_label: r"$m_{\gamma\gamma}$ [GeV]".into(),
        y_label: "Events / 1.83 GeV".into(),
        n_bins: 30,
        lumi_label: Some(r"138 fb$^{-1}$ (13 TeV)".into()),
        show_pull_panel: true,
        log_y: false,
        component_labels: vec![
            r"Signal (DCB, $m_H = 125$ GeV)".into(),
            "Exponential bkg".into(),
        ],
        ..ParametricPlotOptions::default()
    };

    let svg_path = dir.join("hgg_fit.svg");
    let png_path = dir.join("hgg_fit.png");
    let pdf_path = dir.join("hgg_fit.pdf");

    plot_parametric_fit(&m, 0, &fit_sb.point, Some(&fit_b.point), &svg_path, &opts).unwrap();
    plot_parametric_fit(&m, 0, &fit_sb.point, Some(&fit_b.point), &png_path, &opts).unwrap();
    plot_parametric_fit(&m, 0, &fit_sb.point, Some(&fit_b.point), &pdf_path, &opts).unwrap();

    let svg_bytes = std::fs::read(&svg_path).unwrap();
    let png_bytes = std::fs::read(&png_path).unwrap();
    let pdf_bytes = std::fs::read(&pdf_path).unwrap();

    assert!(svg_bytes.len() > 2000);
    assert!(std::str::from_utf8(&svg_bytes).unwrap().contains("<svg"));
    assert!(png_bytes.len() > 2000);
    assert_eq!(&png_bytes[..8], b"\x89PNG\r\n\x1a\n");
    assert!(pdf_bytes.len() > 2000);
    assert_eq!(&pdf_bytes[..5], b"%PDF-");

    // Also test log-y mode without pull panel AND variable-width BinnedParametric plotting.
    let log_opts = ParametricPlotOptions {
        show_pull_panel: false,
        log_y: true,
        ..opts
    };
    let log_svg = dir.join("hgg_fit_logy.svg");
    plot_parametric_fit(&m, 0, &fit_sb.point, None, &log_svg, &log_opts).unwrap();
    assert!(std::fs::read(&log_svg).unwrap().len() > 1500);

    // Variable-width BinnedParametric plot.
    let edges = vec![
        100.0, 108.0, 114.0, 118.0, 121.0, 125.0, 129.0, 137.0, 160.0,
    ];
    let counts = vec![140.0, 75.0, 42.0, 30.0, 62.0, 64.0, 46.0, 70.0];
    let mut mb = ParametricModel::new();
    let r_b = mb.add_poi("r", 1.5, (0.0, 10.0)).unwrap();
    let nb_b = mb.add_param("nbkg", 450.0, (1.0, 2000.0)).unwrap();
    let lam_b = mb.add_param("lam", -0.038, (-0.5, -0.001)).unwrap();
    mb.add_channel(ParametricChannel::BinnedParametric {
        name: "varbin".into(),
        observable: "m".into(),
        bin_edges: edges.clone(),
        components: vec![
            ParamComponent {
                name: "sig".into(),
                pdf: Pdf::Gaussian(Gaussian {
                    obs_idx: 0,
                    mean: ParamRef::Const(125.0),
                    sigma: ParamRef::Const(2.2),
                }),
                yield_ref: ParamRef::from_expr_str("35.0 * @0", vec![r_b]).unwrap(),
                is_signal: true,
            },
            ParamComponent {
                name: "bkg".into(),
                pdf: Pdf::Exponential(Exponential {
                    obs_idx: 0,
                    lambda: ParamRef::Param(lam_b),
                }),
                yield_ref: ParamRef::Param(nb_b),
                is_signal: false,
            },
        ],
        data: BinnedParametricData::new("m", edges, counts).unwrap(),
        masked: false,
    })
    .unwrap();
    let fb = fit_parametric(&mb, &[], None, &hep_combine::quiet).unwrap();
    let varbin_svg = dir.join("varbin_fit.svg");
    plot_parametric_fit(
        &mb,
        0,
        &fb.point,
        None,
        &varbin_svg,
        &ParametricPlotOptions {
            x_label: "m [GeV]".into(),
            y_label: "Events / GeV".into(),
            show_pull_panel: true,
            ..ParametricPlotOptions::default()
        },
    )
    .unwrap();
    assert!(std::fs::read(&varbin_svg).unwrap().len() > 2000);

    let _ = std::fs::remove_dir_all(&dir);
}
