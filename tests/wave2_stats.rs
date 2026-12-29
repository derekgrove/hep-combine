//! Wave 2 (`v0.5.0`) tests for Negative & Unbounded POIs, Safe Negative-Yield Domain Handling,
//! Complete `Significance` Parity (`--uncapped`, `--pvalue`, `--signalForSignificance`), and
//! Complete `AsymptoticLimits` Parity (`--qtilde 0`, `--rule Pmu`, `--signalStrengthForExpected`,
//! `--singlePoint`, `--getLimitFromGrid`).
//!
//! Oracle reference values were obtained directly from live CMS Combine (`v10.3.1`,
//! `CMSSW_14_1_0_pre4`) and verified against exact CCGV (`arXiv:1007.1727`) & Combine `v11.1.0`
//! (`--signalStrengthForExpected` / `IR-03` / `IR-04` / `IR-06` / `IR-08`) equations so all tests
//! run deterministically offline.

mod common;
use common::assert_close;

use hep_combine::datacard;
use hep_combine::fit::{fit, hessian, hessian_fg};
use hep_combine::impacts::{impacts, profile_interval};
use hep_combine::model::{Model, YieldScale};
use hep_combine::quiet;
use hep_combine::stats::{
    cls_with, limit_from_grid, limits, limits_with, norm_cdf, norm_isf, norm_ppf, norm_sf,
    significance, significance_with, single_point, LimitRule, LimitsOptions, Profile,
    SignificanceOptions, SinglePointResult, QUANTILES,
};

fn parse_model(text: &str) -> Model {
    let card = datacard::parse("card.txt", text).expect("valid card");
    Model::new(&card, None).expect("valid model")
}

fn card_deficit() -> Model {
    parse_model(
        "\
imax 1
jmax 1
kmax 1
bin a
observation 12
bin a a
process sig bkg
process 0 1
rate 5 20
unc lnN 1.1 1.1
",
    )
}

fn card_excess() -> Model {
    parse_model(
        "\
imax 1
jmax 1
kmax 1
bin a
observation 25
bin a a
process sig bkg
process 0 1
rate 5 20
unc lnN 1.1 1.1
",
    )
}

fn card_nominal() -> Model {
    parse_model(
        "\
imax 1
jmax 1
kmax 1
bin a
observation 20
bin a a
process sig bkg
process 0 1
rate 5 20
unc lnN 1.1 1.1
",
    )
}

fn card_multibin_deficit() -> Model {
    parse_model(
        "\
imax 2
jmax 1
kmax 2
bin          ch1   ch2
observation  14    18
bin          ch1   ch1   ch2   ch2
process      sig   bkg   sig   bkg
process      0     1     0     1
rate         6.0   20.0  4.0   25.0
lumi   lnN   1.05  1.05  1.05  1.05
jes    lnN   0.92/1.12 0.95/1.06 1.08 0.97/1.04
",
    )
}

// =========================================================================
// 1. Negative & Unbounded POI Helpers + Safe Negative-Yield Domain Protection
// =========================================================================

#[test]
fn poi_bounds_helpers_and_validation() {
    let m = card_deficit();
    let r_idx = m.primary_poi();
    // Default backwards-compatible bounds remain [0, +inf)
    assert_eq!(m.bounds[r_idx], (0.0, f64::INFINITY));

    let bounded = m.try_with_poi_bounds(-5.0, 10.0).unwrap();
    assert_eq!(bounded.bounds[r_idx], (-5.0, 10.0));
    assert_eq!(m.bounds[r_idx], (0.0, f64::INFINITY));

    let neg = bounded.allow_negative_poi();
    assert_eq!(neg.bounds[r_idx], (f64::NEG_INFINITY, 10.0));

    let mut mut_m = m.clone();
    mut_m.set_poi_bounds("r", -3.0, 7.0).unwrap();
    assert_eq!(mut_m.bounds[r_idx], (-3.0, 7.0));
    assert!(mut_m.set_poi_bounds("r", 5.0, 2.0).is_err());
    assert!(mut_m.set_poi_bounds("r", f64::NAN, 2.0).is_err());
    assert!(mut_m.set_poi_bounds("nonexistent", -1.0, 1.0).is_err());
    assert!(mut_m.set_poi_bounds("unc", -1.0, 1.0).is_err());

    // Multi-POI set_poi_bounds
    let k_r2 = mut_m.add_parameter("r2", 1.0, (0.0, 10.0)).unwrap();
    mut_m.redefine_pois(vec![r_idx, k_r2]).unwrap();
    mut_m.set_poi_bounds("r2", -4.0, 8.0).unwrap();
    assert_eq!(mut_m.bounds[k_r2], (-4.0, 8.0));
}

#[test]
fn negative_yield_domain_protection_zero_and_positive_counts() {
    // Bin b1 observes 0 with s=10, b=5 (crosses nu_1 = 0 at r = -0.5).
    // Bin b2 observes 10 with s=5, b=20 (stays positive until r = -4).
    let m = parse_model(
        "\
imax 2
jmax 1
kmax 1
bin b1 b2
observation 0 10
bin b1 b1 b2 b2
process sig bkg sig bkg
process 0 1 0 1
rate 10 5 5 20
unc lnN 1.1 1.1 1.1 1.1
",
    )
    .try_with_poi_bounds(-5.0, 5.0)
    .unwrap();

    // For r = -1.0: bin b1 has nu_1 = 5 - 10 = -5 < 0 with n_1 = 0 -> clamped at 0 with ZERO pull!
    // Analytic gradient must match finite differences smoothly on both sides of r = -0.5.
    for r_val in [-0.2, -1.0, -2.0] {
        let p = [0.1, r_val];
        let (nll0, grad) = m.nll_and_grad(&p);
        assert!(nll0.is_finite(), "NLL finite at r={r_val}");
        let h = 1e-6;
        for k in 0..p.len() {
            let mut up = p;
            let mut dn = p;
            up[k] += h;
            dn[k] -= h;
            let fd = (m.nll(&up) - m.nll(&dn)) / (2.0 * h);
            assert_close(grad[k], fd, 1e-5, 1e-5, &format!("grad[{k}] at r={r_val}"));
        }
    }

    // For r = -4.5: bin b2 (n_2 = 10 > 0) has nu_2 < 0 -> NLL = +infinity
    let (nll_bad, g_bad) = m.nll_and_grad(&[0.0, -4.5]);
    assert!(nll_bad.is_infinite() && nll_bad.is_sign_positive());
    assert_eq!(g_bad, vec![0.0, 0.0]);

    // Fit converges cleanly to r = -2.0 (where nu_2 = 20 + 5*(-2) = 10 == n_2, nu_1 clamped at 0, unc = 0)!
    let res = fit(&m, &[], None, &quiet).unwrap();
    assert!(res.converged, "fit should converge: {}", res.message);
    assert_close(res.point[1], -2.0, 1e-5, 1e-5, "zb best r");
    assert!(res.errors.iter().all(|e| e.is_finite() && *e > 0.0));

    // Now a 2-bin card where bin b1 has n_1 = 5 > 0, s=10, b=5 (hard domain wall at r = -0.5)
    // and bin b2 has n_2 = 2, s=5, b=20 (pulls r negative). Combine FitDiagnostics fails here on --rMin -5!
    let m_wall = parse_model(
        "\
imax 2
jmax 1
kmax 1
bin b1 b2
observation 5 2
bin b1 b1 b2 b2
process sig bkg sig bkg
process 0 1 0 1
rate 10 5 5 20
unc lnN 1.1 1.1 1.1 1.1
",
    )
    .try_with_poi_bounds(-5.0, 5.0)
    .unwrap();
    let res_wall = fit(&m_wall, &[], None, &quiet).unwrap();
    assert!(
        res_wall.converged,
        "wall fit should converge: {}",
        res_wall.message
    );
    let nu_wall = m_wall.bin_yields(&res_wall.point, true);
    assert!(nu_wall[0] > 0.0 && nu_wall[1] > 0.0);
    assert!(res_wall.point[1] < 0.0 && res_wall.point[1] > -0.5);
    assert!(res_wall.errors.iter().all(|e| e.is_finite() && *e > 0.0));

    // Also test infeasible starting point (r = -4.0 where nu_1 < 0): fit_with rescues via feasible POI fallback.
    let res_rescue = fit(&m_wall, &[], Some(&[0.0, -4.0]), &quiet).unwrap();
    assert!(
        res_rescue.converged,
        "rescued fit failed: {}",
        res_rescue.message
    );
    assert_close(
        res_rescue.point[1],
        res_wall.point[1],
        1e-5,
        1e-5,
        "rescued r",
    );
}

#[test]
fn hessian_near_zero_yield_domain_wall_never_produces_nan() {
    // Single-bin card with tiny observed count n = 1e-5, s = 10, b = 5:
    // Exact MLE is r_hat = (1e-5 - 5) / 10 = -0.499999, which sits 1e-6 from the wall r = -0.5
    // (10x closer than the Hessian finite-difference step 1e-5!).
    let m = parse_model(
        "\
imax 1
jmax 1
kmax 0
bin a
observation 0.00001
bin a a
process sig bkg
process 0 1
rate 10 5
",
    )
    .allow_negative_poi();

    let res = fit(&m, &[], None, &quiet).unwrap();
    assert!(res.converged, "near-wall fit failed: {}", res.message);
    assert_close(res.point[0], -0.499999, 1e-8, 1e-8, "near-wall r_hat");
    assert!(res.errors[0].is_finite() && res.errors[0] > 0.0);
    // Analytic second derivative of NLL = (5 + 10r) - n*ln(5 + 10r) at 5 + 10r = n is 100 / n = 1e7 -> sigma = 1/sqrt(1e7) = sqrt(1e-5)/10
    let exact_err = 1e-5_f64.sqrt() / 10.0;
    assert_close(res.errors[0], exact_err, 1e-7, 1e-3, "near-wall sigma");

    // Direct hessian_fg near the wall
    let h = hessian_fg(&|p| m.nll_and_grad(p), &res.point, 1e-5, Some(&m.bounds));
    assert!(h.iter().all(|v| v.is_finite()));
    assert_close(h[(0, 0)], 100.0 / 1e-5, 1.0, 1e-3, "near-wall H_rr");

    // Direct public hessian with a synthetic gradient that returns NaN below x = -0.5
    let synth_grad = |x: &[f64]| -> Vec<f64> {
        if x[0] <= -0.5 {
            vec![f64::NAN, f64::NAN]
        } else {
            vec![4.0 * x[0] + 2.0 * x[1], 2.0 * x[0] + 6.0 * x[1]]
        }
    };
    let h_synth = hessian(&synth_grad, &[-0.499999, 0.3], 1e-5, None);
    assert!(
        h_synth.iter().all(|v| v.is_finite()),
        "synthetic H={h_synth:?}"
    );
    assert_close(h_synth[(0, 0)], 4.0, 1e-4, 1e-4, "H00");
    assert_close(h_synth[(0, 1)], 2.0, 1e-4, 1e-4, "H01");
    assert_close(h_synth[(1, 1)], 6.0, 1e-4, 1e-4, "H11");
}

#[test]
fn bb_profile_negative_r_and_zero_discriminant_edge() {
    // Verify autoMCStats BB-lite model with negative r has finite NLL, exact analytic gradient
    // when raw bin yield V_B < 0 in a zero-count BB bin, and clean converged fit on deficit data.
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/vectors/mcstats.txt");
    let (_, m) = hep_combine::load(path, "120", &quiet).unwrap();
    let m_neg = m.try_with_poi_bounds(-5.0, 20.0).unwrap();
    // At r = -1.0, norm = 1.0: V_B = -1.0 + 0.5 = -0.5 < 0 with n_B = 0; analytic grad matches FD!
    let p_pin = [0.05, -0.1, 1.0, -1.0];
    let (nll_pin, grad_pin) = m_neg.nll_and_grad(&p_pin);
    assert!(nll_pin.is_finite());
    let h = 1e-6;
    for k in 0..p_pin.len() {
        let mut up = p_pin;
        let mut dn = p_pin;
        up[k] += h;
        dn[k] -= h;
        let fd = (m_neg.nll(&up) - m_neg.nll(&dn)) / (2.0 * h);
        assert_close(
            grad_pin[k],
            fd,
            1e-5,
            1e-5,
            &format!("mcstats negative-V_B grad[{k}]"),
        );
    }
    // With positive observations in both bins where bin A is high (pulling norm ~ 2) and bin B is low
    // (0.2 < norm * 0.5), BB-lite negative-r fit converges cleanly to r_hat < 0!
    let m_pos_def = m_neg.with_data(Some(vec![20.0, 0.2]), None, None);
    let res = fit(&m_pos_def, &[], None, &quiet).unwrap();
    assert!(
        res.converged,
        "mcstats negative-r fit failed: {}",
        res.message
    );
    assert!(
        res.point[m_pos_def.primary_poi()] < 0.0,
        "expected r < 0, got {}",
        res.point[m_pos_def.primary_poi()]
    );
    assert!(res.errors.iter().all(|e| e.is_finite() && *e > 0.0));

    // Verify bb_profile handles exact zero root (`b == 0 && c == 0`, i.e., n = 0, v = 0, g = T) without NaN.
    let mut m_edge = m.clone();
    m_edge.n_obs = vec![0.0; m_edge.bins.len()];
    let p_zero = m_edge.with_value(&m_edge.initial, "r", 0.0).unwrap();
    let nu_c = m_edge.cell_coeffs(&p_zero);
    let t = m_edge.mc_error(&nu_c);
    m_edge.bb_gobs = t.clone();
    let (x, _) = m_edge.bb_profile(&nu_c, &vec![0.0; m_edge.bins.len()]);
    assert!(
        x.iter().all(|v| v.is_finite()),
        "bb_profile produced NaN: {x:?}"
    );
}

// =========================================================================
// 2. Negative-r Fits, Profile Intervals & Impacts (Live Combine Oracle)
// =========================================================================

#[test]
fn negative_r_fits_and_impacts_match_combine_oracle() {
    // 1-bin deficit: Combine FitDiagnostics --rMin -5 gives:
    //   Best fit r: -1.60006  -0.652363/+0.814344  (68% CL, UP=0.5)
    let m_def = card_deficit().try_with_poi_bounds(-5.0, 5.0).unwrap();
    let f_def = fit(&m_def, &[], None, &quiet).unwrap();
    assert!(f_def.converged);
    assert_close(f_def.point[1], -1.6, 1e-5, 1e-5, "def r_hat");
    let [lo, best, hi] = profile_interval(&m_def, "r", &f_def, 0.5).unwrap();
    assert_close(best, -1.6, 1e-5, 1e-5, "def best");
    assert_close(best - lo, 0.652363, 2e-3, 2e-3, "def err_lo");
    assert_close(hi - best, 0.814344, 2e-3, 2e-3, "def err_hi");

    // Multi-bin deficit: Combine FitDiagnostics --rMin -5 --cminDefaultMinimizerTolerance 1e-4 gives:
    //   Best fit r: -1.15552  -0.5004/+0.595944  (68% CL)
    let m_mb = card_multibin_deficit()
        .try_with_poi_bounds(-5.0, 5.0)
        .unwrap();
    let f_mb = fit(&m_mb, &[], None, &quiet).unwrap();
    assert!(f_mb.converged);
    assert_close(
        f_mb.point[m_mb.primary_poi()],
        -1.15552,
        2e-4,
        2e-4,
        "mb r_hat",
    );
    let [mb_lo, mb_best, mb_hi] = profile_interval(&m_mb, "r", &f_mb, 0.5).unwrap();
    assert_close(mb_best - mb_lo, 0.5004, 2e-3, 2e-3, "mb err_lo");
    assert_close(mb_hi - mb_best, 0.595944, 2e-3, 2e-3, "mb err_hi");

    // impacts() with explicit r_min = -5.0 AND preserving model's existing negative bound when r_min = 0.0
    let imp_arg = impacts(&card_multibin_deficit(), -5.0, &[], None, &quiet).unwrap();
    let imp_model = impacts(&m_mb, 0.0, &[], None, &quiet).unwrap();
    assert_close(imp_arg.poi_fit[1], -1.15552, 2e-4, 2e-4, "imp r_hat");
    assert_close(imp_arg.poi_fit[0], mb_lo, 1e-4, 1e-4, "imp r_lo");
    assert_close(imp_arg.poi_fit[2], mb_hi, 1e-4, 1e-4, "imp r_hi");
    assert_close(
        imp_model.poi_fit[1],
        imp_arg.poi_fit[1],
        1e-6,
        1e-6,
        "imp model-bound preserves negative r_hat",
    );
    assert!(imp_arg.poi_fit[0] < imp_arg.poi_fit[1] && imp_arg.poi_fit[1] < imp_arg.poi_fit[2]);
    assert!(imp_arg.poi_fit[2] < 0.0);
    assert_eq!(imp_arg.params.len(), 2);
    for p in &imp_arg.params {
        assert!(p.impact.is_finite() && p.impact > 0.0);
        assert!(p.r.iter().all(|v| v.is_finite() && *v < 0.0));
    }

    // Multi-POI profile_interval with negative bounds on both POIs
    let mut m2 = parse_model(
        "\
imax 2
jmax 2
kmax 1
bin c1 c2
observation 8 12
bin c1 c1 c1 c2 c2 c2
process s1 s2 bkg s1 s2 bkg
process -1 0 1 -1 0 1
rate 5 1 15 1 5 20
lumi lnN 1.05 1.05 1.05 1.05 1.05 1.05
",
    );
    let k_r1 = m2.add_parameter("r1", 1.0, (-5.0, 10.0)).unwrap();
    let k_r2 = m2.add_parameter("r2", 1.0, (-5.0, 10.0)).unwrap();
    let k_r = m2.index("r").unwrap();
    m2.constant.push(k_r);
    let st = m2.structure_mut();
    for (i, (_, proc)) in st.cells.iter().enumerate() {
        st.cell_yield_scale[i] = match proc.as_str() {
            "s1" => YieldScale::Param(k_r1),
            "s2" => YieldScale::Param(k_r2),
            _ => YieldScale::One,
        };
    }
    m2.redefine_pois(vec![k_r1, k_r2]).unwrap();
    let f2 = fit(&m2, &[], None, &quiet).unwrap();
    assert!(f2.converged);
    assert!(f2.point[k_r1] < 0.0 && f2.point[k_r2] < 0.0);
    let [lo1, best1, hi1] = profile_interval(&m2, "r1", &f2, 0.5).unwrap();
    let [lo2, best2, hi2] = profile_interval(&m2, "r2", &f2, 0.5).unwrap();
    assert!(lo1 < best1 && best1 < hi1 && best1 < 0.0);
    assert!(lo2 < best2 && best2 < hi2 && best2 < 0.0);
}

// =========================================================================
// 3. Complete Significance Parity (Live Combine Oracle)
// =========================================================================

#[test]
fn significance_capped_uncapped_pvalue_and_null_signal_match_combine_oracle() {
    let def = card_deficit();
    let exc = card_excess();
    let mb = card_multibin_deficit();

    // Legacy API remains backwards-compatible and sets new fields cleanly
    let legacy = significance(&def, false, 1.0, &quiet);
    assert_eq!(legacy.significance, 0.0);
    assert_eq!(legacy.q0, 0.0);
    assert_eq!(legacy.pvalue, 0.5);
    assert!(!legacy.uncapped);
    assert_eq!(legacy.null_signal, 0.0);

    // 1-bin deficit: Combine Significance --uncapped 1 --rMin -5 gives Z = -1.80185, p = 0.964216
    // Automatic lower-bound lifting when default model has r >= 0
    let s_def_auto = significance_with(
        &def,
        &SignificanceOptions::default().with_uncapped(true),
        &quiet,
    )
    .unwrap();
    assert_close(
        s_def_auto.significance,
        -1.80185,
        1e-4,
        1e-4,
        "def uncapped Z",
    );
    assert_close(s_def_auto.pvalue, 0.964216, 1e-4, 1e-4, "def uncapped p");
    assert_close(
        s_def_auto.pvalue,
        norm_sf(s_def_auto.significance),
        1e-12,
        1e-12,
        "def uncapped p == norm_sf(Z)",
    );
    assert_close(
        s_def_auto.q0,
        -s_def_auto.significance.powi(2),
        1e-10,
        1e-10,
        "def uncapped q0",
    );
    assert_close(s_def_auto.best_r, -1.6, 1e-5, 1e-5, "def uncapped best_r");
    assert!(s_def_auto.uncapped);
    assert_eq!(s_def_auto.null_signal, 0.0);
    let js = s_def_auto.to_json();
    assert!(js["pvalue"].as_f64().unwrap() > 0.96);
    assert_eq!(js["uncapped"], true);
    assert_eq!(js["null_signal"], 0.0);

    // Explicit --rMin -5 gives the exact same result, while restrictive --rMin -0.5 is respected!
    let s_def_explicit = significance_with(
        &def.try_with_poi_bounds(-5.0, 5.0).unwrap(),
        &SignificanceOptions::default().with_uncapped(true),
        &quiet,
    )
    .unwrap();
    assert_close(
        s_def_explicit.significance,
        s_def_auto.significance,
        1e-9,
        1e-9,
        "def explicit rMin Z",
    );
    let s_def_clamped = significance_with(
        &def.try_with_poi_bounds(-0.5, 5.0).unwrap(),
        &SignificanceOptions::default().with_uncapped(true),
        &quiet,
    )
    .unwrap();
    assert_close(s_def_clamped.best_r, -0.5, 1e-6, 1e-6, "def clamped best_r");
    assert!(
        s_def_clamped.significance < 0.0 && s_def_clamped.significance > s_def_auto.significance
    );

    // --signalForSignificance on 1-bin deficit (Combine --usePLC oracle):
    //   mu0 = 0.5  -> Z = -2.25348
    //   mu0 = -2.0 -> Z = +0.585169
    let s_def_mu05 = significance_with(
        &def,
        &SignificanceOptions::default()
            .with_uncapped(true)
            .with_signal_for_significance(0.5),
        &quiet,
    )
    .unwrap();
    assert_close(
        s_def_mu05.significance,
        -2.25348,
        1e-4,
        1e-4,
        "def mu0=0.5 Z",
    );
    assert_eq!(s_def_mu05.null_signal, 0.5);

    let s_def_mum2 = significance_with(
        &def,
        &SignificanceOptions::default()
            .with_uncapped(true)
            .with_signal_for_significance(-2.0),
        &quiet,
    )
    .unwrap();
    assert_close(
        s_def_mum2.significance,
        0.585169,
        1e-4,
        1e-4,
        "def mu0=-2.0 Z",
    );
    assert!(s_def_mum2.pvalue < 0.5);

    // --signalForSignificance on 1-bin excess (Combine --usePLC oracle: mu0 = 0.5 -> Z = +0.470038)
    let s_exc_mu05 = significance_with(
        &exc,
        &SignificanceOptions::default()
            .with_uncapped(false)
            .with_signal_for_significance(0.5),
        &quiet,
    )
    .unwrap();
    assert_close(
        s_exc_mu05.significance,
        0.470038,
        1e-4,
        1e-4,
        "exc mu0=0.5 Z",
    );

    // Multi-bin deficit Combine oracle:
    //   capped:                     Z = 0
    //   uncapped --rMin -5:         Z = -1.80716, p = 0.964631
    //   uncapped mu0=0.5 --usePLC:  Z = -2.44658
    //   uncapped mu0=-2.0 --usePLC: Z = +1.80734
    //   expected --expectSignal 1.5: Z = +1.99303
    let mb_cap = significance_with(&mb, &SignificanceOptions::default(), &quiet).unwrap();
    assert_eq!(mb_cap.significance, 0.0);
    assert_eq!(mb_cap.pvalue, 0.5);

    let mb_unc = significance_with(
        &mb,
        &SignificanceOptions::default().with_uncapped(true),
        &quiet,
    )
    .unwrap();
    assert_close(mb_unc.significance, -1.80716, 1e-4, 1e-4, "mb uncapped Z");
    assert_close(mb_unc.pvalue, 0.964631, 1e-4, 1e-4, "mb uncapped p");

    let mb_mu05 = significance_with(
        &mb,
        &SignificanceOptions::default()
            .with_uncapped(true)
            .with_signal_for_significance(0.5),
        &quiet,
    )
    .unwrap();
    assert_close(mb_mu05.significance, -2.44658, 1e-4, 1e-4, "mb mu0=0.5 Z");

    let mb_mum2 = significance_with(
        &mb,
        &SignificanceOptions::default()
            .with_uncapped(true)
            .with_signal_for_significance(-2.0),
        &quiet,
    )
    .unwrap();
    assert_close(mb_mum2.significance, 1.80734, 1e-4, 1e-4, "mb mu0=-2.0 Z");

    let mb_exp = significance_with(
        &mb,
        &SignificanceOptions::default()
            .with_expected(true)
            .with_expect_signal(1.5),
        &quiet,
    )
    .unwrap();
    assert_close(
        mb_exp.significance,
        1.99303,
        1e-4,
        1e-4,
        "mb expected Z(1.5)",
    );

    // Invalid option checks
    assert!(significance_with(
        &def,
        &SignificanceOptions::default().with_signal_for_significance(f64::NAN),
        &quiet
    )
    .is_err());
    assert!(significance_with(
        &def.try_with_poi_bounds(0.0, 0.2).unwrap(),
        &SignificanceOptions::default().with_signal_for_significance(0.5),
        &quiet
    )
    .is_err());
}

// =========================================================================
// 4. Complete AsymptoticLimits Parity: --qtilde 0, --rule Pmu,
//    --signalStrengthForExpected, --singlePoint, --getLimitFromGrid
// =========================================================================

#[test]
fn asymptotic_limits_qtilde0_matches_combine_oracle() {
    // 1-bin deficit: Combine tight-tolerance oracle (`--cminDefaultMinimizerTolerance 1e-4 --rRelAcc 1e-4`):
    //   qtilde=1: obs 1.2960, exp [1.1732, 1.6128, 2.3519, 3.5077, 5.0642]
    //   qtilde=0: obs 1.2558 (tighter because r_hat = -1.6!), same positive exp bands
    let def = card_deficit();
    let l1 = limits_with(&def, &LimitsOptions::default(), &quiet).unwrap();
    let l0 = limits_with(&def, &LimitsOptions::default().with_qtilde(false), &quiet).unwrap();
    assert_close(l1.observed.unwrap(), 1.2960, 5e-4, 5e-4, "def qtilde=1 obs");
    assert_close(l0.observed.unwrap(), 1.2558, 5e-4, 5e-4, "def qtilde=0 obs");
    assert!(l0.observed.unwrap() < l1.observed.unwrap());
    let def_exp_oracle = [1.1732, 1.6128, 2.3519, 3.5077, 5.0642];
    for (i, &want) in def_exp_oracle.iter().enumerate() {
        assert_close(
            l1.expected[i],
            want,
            5e-4,
            5e-4,
            &format!("def qtilde=1 exp[{i}]"),
        );
        assert_close(
            l0.expected[i],
            l1.expected[i],
            1e-7,
            1e-7,
            &format!("def qtilde=0 exp[{i}]"),
        );
    }

    // Multi-bin deficit: Combine high-precision oracle:
    //   qtilde=1: obs 0.8962, exp [0.8312, 1.1373, 1.6466, 2.4324, 3.4762]
    //   qtilde=0: obs 0.8802, same exact positive exp bands (fixing Combine's -20.0000 bug!)
    let mb = card_multibin_deficit();
    let mb1 = limits_with(&mb, &LimitsOptions::default(), &quiet).unwrap();
    let mb0 = limits_with(&mb, &LimitsOptions::default().with_qtilde(false), &quiet).unwrap();
    assert_close(mb1.observed.unwrap(), 0.8962, 5e-4, 5e-4, "mb qtilde=1 obs");
    assert_close(mb0.observed.unwrap(), 0.8802, 5e-4, 5e-4, "mb qtilde=0 obs");
    let mb_exp_oracle = [0.8312, 1.1373, 1.6466, 2.4324, 3.4762];
    for (i, &want) in mb_exp_oracle.iter().enumerate() {
        assert_close(
            mb1.expected[i],
            want,
            5e-4,
            5e-4,
            &format!("mb qtilde=1 exp[{i}]"),
        );
        assert_close(
            mb0.expected[i],
            mb1.expected[i],
            1e-7,
            1e-7,
            &format!("mb qtilde=0 exp[{i}]"),
        );
    }

    // On an excess (r_hat > 0), qtilde=0 and qtilde=1 agree identically!
    let exc = card_excess();
    let e1 = limits_with(&exc, &LimitsOptions::default(), &quiet).unwrap();
    let e0 = limits_with(&exc, &LimitsOptions::default().with_qtilde(false), &quiet).unwrap();
    assert_close(e1.observed.unwrap(), 3.2397, 2e-3, 2e-3, "exc qtilde=1 obs");
    assert_close(
        e0.observed.unwrap(),
        e1.observed.unwrap(),
        1e-7,
        1e-7,
        "exc qtilde=0 vs qtilde=1",
    );
}

#[test]
fn asymptotic_limits_rule_pmu_and_run_modes_match_combine_oracle() {
    // 1-bin excess with --rule Pmu (CL=0.95):
    // - Native mode (legacy_pmu_compat = false): exp-2 has s_q = -0.315 < 0 -> exact 0.0 (REV-STAT-03).
    // - Combine compat mode (legacy_pmu_compat = true): matches Combine oracle
    //   obs 3.1000, exp [0.3103, 0.6603, 1.8282, 3.2108, 4.7863].
    let exc = card_excess();
    let exc_pmu = limits_with(
        &exc,
        &LimitsOptions::default().with_rule(LimitRule::Pmu),
        &quiet,
    )
    .unwrap();
    assert_close(exc_pmu.observed.unwrap(), 3.1000, 5e-4, 5e-4, "exc Pmu obs");
    assert_eq!(
        exc_pmu.expected[0], 0.0,
        "native Pmu exp-2 must be 0.0 when s_q < 0"
    );
    for (i, &w) in [0.6603, 1.8282, 3.2108, 4.7863].iter().enumerate() {
        assert_close(
            exc_pmu.expected[i + 1],
            w,
            5e-4,
            5e-4,
            &format!("exc Pmu exp[{}]", i + 1),
        );
    }
    let exc_pmu_legacy = limits_with(
        &exc,
        &LimitsOptions::default()
            .with_rule(LimitRule::Pmu)
            .with_legacy_pmu_compat(true),
        &quiet,
    )
    .unwrap();
    for (i, &w) in [0.3103, 0.6603, 1.8282, 3.2108, 4.7863].iter().enumerate() {
        assert_close(
            exc_pmu_legacy.expected[i],
            w,
            5e-4,
            5e-4,
            &format!("exc Pmu legacy exp[{i}]"),
        );
    }

    // 1-bin nominal with --rule Pmu (CL=0.95 and CL=0.99, tight-tolerance Combine oracle):
    let nom = card_nominal();
    let nom_pmu95 = limits_with(
        &nom,
        &LimitsOptions::default().with_rule(LimitRule::Pmu),
        &quiet,
    )
    .unwrap();
    assert_close(
        nom_pmu95.observed.unwrap(),
        1.8612,
        5e-4,
        5e-4,
        "nom Pmu95 obs",
    );
    assert_eq!(
        nom_pmu95.expected[0], 0.0,
        "native Pmu95 exp-2 must be 0.0 when s_q < 0"
    );
    for (i, &w) in [0.6715, 1.8612, 3.2720, 4.8818].iter().enumerate() {
        assert_close(
            nom_pmu95.expected[i + 1],
            w,
            5e-4,
            5e-4,
            &format!("nom Pmu95 exp[{}]", i + 1),
        );
    }
    let nom_pmu95_legacy = limits_with(
        &nom,
        &LimitsOptions::default()
            .with_rule(LimitRule::Pmu)
            .with_legacy_pmu_compat(true),
        &quiet,
    )
    .unwrap();
    for (i, &w) in [0.3154, 0.6715, 1.8612, 3.2720, 4.8818].iter().enumerate() {
        assert_close(
            nom_pmu95_legacy.expected[i],
            w,
            5e-4,
            5e-4,
            &format!("nom Pmu95 legacy exp[{i}]"),
        );
    }

    let nom_pmu99 = limits_with(
        &nom,
        &LimitsOptions::default()
            .with_cl(0.99)
            .with_rule(LimitRule::Pmu),
        &quiet,
    )
    .unwrap();
    assert_close(
        nom_pmu99.observed.unwrap(),
        2.8024,
        5e-4,
        5e-4,
        "nom Pmu99 obs",
    );
    for (i, &w) in [0.3685, 1.4643, 2.8025, 4.3816, 6.1774].iter().enumerate() {
        assert_close(
            nom_pmu99.expected[i],
            w,
            5e-4,
            5e-4,
            &format!("nom Pmu99 exp[{i}]"),
        );
    }

    // Multi-bin deficit with --rule Pmu --cl 0.99 (high-precision Combine oracle):
    //   obs 0.4487, exp [0.2709, 1.0638, 2.0131, 3.1148, 4.3508]
    let mb = card_multibin_deficit();
    let mb_pmu99 = limits_with(
        &mb,
        &LimitsOptions::default()
            .with_cl(0.99)
            .with_rule(LimitRule::Pmu),
        &quiet,
    )
    .unwrap();
    assert_close(
        mb_pmu99.observed.unwrap(),
        0.4487,
        5e-4,
        5e-4,
        "mb Pmu99 obs",
    );
    for (i, &w) in [0.2709, 1.0638, 2.0131, 3.1148, 4.3508].iter().enumerate() {
        assert_close(
            mb_pmu99.expected[i],
            w,
            5e-4,
            5e-4,
            &format!("mb Pmu99 exp[{i}]"),
        );
    }

    // Strong deficit (n=12, b=20, Z=-1.80) under Pmu at CL=0.95:
    // - With qtilde=true (r >= 0), p_mu(0+) = 0.0358 < 0.05 so every r > 0 is excluded -> clean Err!
    // - With qtilde=false (ATLAS q_mu), exact negative root r* in (-1.6, 0) satisfies p_mu(r*) = 0.05!
    let def = card_deficit();
    let err_pmu = limits_with(
        &def,
        &LimitsOptions::default()
            .with_rule(LimitRule::Pmu)
            .with_qtilde(true),
        &quiet,
    )
    .unwrap_err();
    assert!(err_pmu.contains("Pmu below 0.05"), "got: {err_pmu}");

    let neg_pmu = limits_with(
        &def,
        &LimitsOptions::default()
            .with_rule(LimitRule::Pmu)
            .with_qtilde(false),
        &quiet,
    )
    .unwrap();
    let r_star = neg_pmu.observed.unwrap();
    assert!(
        r_star < 0.0 && r_star > -1.6,
        "expected negative Pmu crossing, got {r_star}"
    );
    let def_neg = def.allow_negative_poi();
    let mut pd = Profile::new(&def_neg).unwrap();
    let p_at_star = norm_sf(pd.q(r_star).sqrt());
    assert_close(p_at_star, 0.05, 1e-6, 1e-6, "p_mu(r*) == alpha");

    // --run blind, expected_only, observed_only
    let mb_blind = limits_with(&mb, &LimitsOptions::default().with_blind(true), &quiet).unwrap();
    assert!(mb_blind.observed.is_none());
    for (i, &w) in [0.8021, 1.0960, 1.5861, 2.3417, 3.3440].iter().enumerate() {
        assert_close(
            mb_blind.expected[i],
            w,
            5e-4,
            5e-4,
            &format!("mb blind exp[{i}]"),
        );
    }

    let mb_exp_only = limits_with(
        &mb,
        &LimitsOptions::default().with_expected_only(true),
        &quiet,
    )
    .unwrap();
    assert!(mb_exp_only.observed.is_none());
    assert_close(
        mb_exp_only.expected[2],
        1.6466,
        5e-4,
        5e-4,
        "mb exp_only median",
    );

    let mb_obs_only = limits_with(
        &mb,
        &LimitsOptions::default().with_observed_only(true),
        &quiet,
    )
    .unwrap();
    assert!(mb_obs_only.expected.iter().all(|v| v.is_nan()));
    assert_close(
        mb_obs_only.observed.unwrap(),
        0.8962,
        5e-4,
        5e-4,
        "mb obs_only",
    );
    assert_eq!(mb_obs_only.to_json().as_object().unwrap().len(), 1);

    // Invalid option combinations
    assert!(limits_with(
        &mb,
        &LimitsOptions::default()
            .with_expected_only(true)
            .with_observed_only(true),
        &quiet
    )
    .is_err());
    assert!(limits_with(
        &mb,
        &LimitsOptions::default()
            .with_blind(true)
            .with_observed_only(true),
        &quiet
    )
    .is_err());
}

#[test]
fn signal_strength_for_expected_exact_ccgv_v10_5_equations() {
    // Clean single-bin counting model (no systematics): s = 5, b = 20.
    let m = parse_model(
        "\
imax 1
jmax 1
kmax 0
bin a
observation 25
bin a a
process sig bkg
process 0 1
rate 5 20
",
    );

    // mu0 = 0 matches default limits identically
    let l0 = limits_with(
        &m,
        &LimitsOptions::default()
            .with_blind(true)
            .with_signal_for_expected(0.0),
        &quiet,
    )
    .unwrap();
    let l_def = limits(&m, 0.95, true, false, &quiet).unwrap();
    assert_eq!(l0.expected, l_def.expected);

    // mu0 = 1.0 (SM signal injected, blind pre-fit Asimov has n_A = s + b = 25):
    // Verify EVERY expected band satisfies the exact Combine v10.5.1+ equation:
    //   q_A(mu_Q; mu0) = [N_Q + Phi^-1(1 - alpha * Phi(N_Q + sqrt(q_{0,A})))]^2
    let l1 = limits_with(
        &m,
        &LimitsOptions::default()
            .with_blind(true)
            .with_signal_for_expected(1.0),
        &quiet,
    )
    .unwrap();
    assert!(l1.observed.is_none());
    assert!(l1.expected.windows(2).all(|w| w[0] < w[1]));
    // Median expected limit with SM signal injected is substantially higher than background-only median!
    assert!(l1.expected[2] > l0.expected[2] + 0.8);

    // Exact analytic verification on n_A = 25, b = 20, s = 5:
    let n_a = 25.0_f64;
    let q_exact = |r: f64| -> f64 {
        let mu = 20.0 + 5.0 * r;
        2.0 * ((mu - n_a * mu.ln()) - (n_a - n_a * n_a.ln()))
    };
    let z0 = q_exact(0.0).sqrt();
    for (i, &(_, p)) in QUANTILES.iter().enumerate() {
        let n_q = norm_ppf(p);
        let pb_exp = norm_cdf(n_q + z0);
        let target = (n_q + norm_isf(0.05 * pb_exp)).powi(2);
        assert_close(
            q_exact(l1.expected[i]),
            target,
            1e-6,
            1e-6,
            &format!("mu0=1.0 CCGV eq quantile {i}"),
        );
    }
    // Moreover, because data = 25 == Asimov(1.0), the observed 95% CLs limit on n=25 closely tracks l1.expected[2]!
    let obs_on_sb = limits(&m, 0.95, true, true, &quiet)
        .unwrap()
        .observed
        .unwrap();
    assert_close(
        l1.expected[2],
        obs_on_sb,
        0.05,
        0.02,
        "mu0=1.0 median vs obs(n=s+b)",
    );

    // Strong injected signal mu0 = 5.0 (n_A = 45): tests the downward branch where s_Q < 0 at Q = 0.025!
    // Here exp-2 < 5.0 < exp-1 < exp0 < exp+1 < exp+2, and every quantile satisfies the exact CCGV eq.
    let l5 = limits_with(
        &m,
        &LimitsOptions::default()
            .with_blind(true)
            .with_signal_for_expected(5.0),
        &quiet,
    )
    .unwrap();
    assert!(
        l5.expected[0] < 5.0,
        "exp-2 should sit below mu0=5.0, got {}",
        l5.expected[0]
    );
    assert!(l5.expected[1] > 5.0);
    assert!(l5.expected.windows(2).all(|w| w[0] < w[1]));

    let n_a5 = 45.0_f64;
    let q_exact5 = |r: f64| -> f64 {
        let mu = 20.0 + 5.0 * r;
        2.0 * ((mu - n_a5 * mu.ln()) - (n_a5 - n_a5 * n_a5.ln()))
    };
    let z0_5 = q_exact5(0.0).sqrt();
    for (i, &(_, p)) in QUANTILES.iter().enumerate() {
        let n_q = norm_ppf(p);
        let pb_exp = norm_cdf(n_q + z0_5);
        let target = (n_q + norm_isf(0.05 * pb_exp)).powi(2);
        assert_close(
            q_exact5(l5.expected[i]),
            target,
            1e-6,
            1e-6,
            &format!("mu0=5.0 CCGV eq quantile {i}"),
        );
    }

    // Post-fit (non-blind) signal_for_expected on multi-bin card with systematics keeps observed anchored to bkg-only!
    let mb = card_multibin_deficit();
    let mb_default = limits_with(&mb, &LimitsOptions::default(), &quiet).unwrap();
    let mb_s1 = limits_with(
        &mb,
        &LimitsOptions::default().with_signal_for_expected(1.0),
        &quiet,
    )
    .unwrap();
    assert_close(
        mb_s1.observed.unwrap(),
        mb_default.observed.unwrap(),
        1e-9,
        1e-9,
        "observed limit invariant to signal_for_expected",
    );
    assert!(mb_s1.expected[2] > mb_default.expected[2] + 0.5);
    assert!(mb_s1.expected.windows(2).all(|w| w[0] < w[1]));
}

#[test]
fn single_point_and_limit_from_grid_match_combine_oracle() {
    let def = card_deficit();
    let exc = card_excess();
    let mb = card_multibin_deficit();

    // 1-bin deficit --singlePoint 1.0 (CLs qtilde=1): Combine oracle:
    //   Pmu = 0.00508, 1-Pb = 0.04932, CLs = 0.10298
    //   Expected CLs = [0.07981, 0.17406, 0.35813, 0.63107, 0.87289]
    let sp1 = single_point(&def, 1.0, &LimitsOptions::default(), &quiet).unwrap();
    assert_eq!(sp1.r, 1.0);
    assert_close(sp1.clsb, 0.00508, 1e-4, 2e-3, "def sp1 clsb");
    assert_close(sp1.clb, 0.04932, 1e-4, 2e-3, "def sp1 clb");
    assert_close(sp1.cls, 0.10298, 2e-4, 2e-3, "def sp1 cls");
    assert_eq!(sp1.cls_obs, sp1.cls);
    for (i, &w) in [0.07981, 0.17406, 0.35813, 0.63107, 0.87289]
        .iter()
        .enumerate()
    {
        assert_close(sp1.expected[i], w, 2e-4, 2e-3, &format!("def sp1 exp[{i}]"));
    }

    // 1-bin deficit --singlePoint 1.0 --qtilde 0: Combine oracle:
    //   Pmu = 0.00380, 1-Pb = 0.04001, CLs = 0.09494
    let sp0 = single_point(
        &def,
        1.0,
        &LimitsOptions::default().with_qtilde(false),
        &quiet,
    )
    .unwrap();
    assert_close(sp0.clsb, 0.00380, 1e-4, 2e-3, "def sp0 clsb");
    assert_close(sp0.clb, 0.04001, 1e-4, 2e-3, "def sp0 clb");
    assert_close(sp0.cls, 0.09494, 2e-4, 2e-3, "def sp0 cls");

    // 1-bin excess --singlePoint 1.0 --rule Pmu (r == best_r -> q_mu = 0): Combine oracle:
    //   Pmu = 0.50000, 1-Pb = 0.83092, CLs = 0.60174
    //   Expected Pmu = [0.00176, 0.02545, 0.16908, 0.51461, 0.84186]
    let sp_exc = single_point(
        &exc,
        1.0,
        &LimitsOptions::default().with_rule(LimitRule::Pmu),
        &quiet,
    )
    .unwrap();
    assert_close(sp_exc.clsb, 0.50000, 1e-4, 1e-4, "exc sp clsb");
    assert_close(sp_exc.clb, 0.83092, 2e-4, 2e-3, "exc sp clb");
    assert_close(sp_exc.cls, 0.60174, 2e-4, 2e-3, "exc sp cls");
    assert_close(sp_exc.cls_obs, 0.50000, 1e-4, 1e-4, "exc sp cls_obs (Pmu)");
    for (i, &w) in [0.00176, 0.02545, 0.16908, 0.51461, 0.84186]
        .iter()
        .enumerate()
    {
        assert_close(
            sp_exc.expected[i],
            w,
            2e-4,
            2e-3,
            &format!("exc sp exp Pmu[{i}]"),
        );
    }

    // Multi-bin deficit --singlePoint 1.0 (qtilde=1 & qtilde=0): Combine high-precision oracle:
    //   qtilde=1: Pmu = 0.00149, 1-Pb = 0.04367, CLs = 0.03421, exp = [0.02570, 0.07565, 0.20790, 0.47089, 0.77767]
    //   qtilde=0: Pmu = 0.00124, 1-Pb = 0.03863, CLs = 0.03206
    let mb_sp1 = single_point(&mb, 1.0, &LimitsOptions::default(), &quiet).unwrap();
    assert_close(mb_sp1.clsb, 0.00149, 5e-5, 3e-3, "mb sp1 clsb");
    assert_close(mb_sp1.clb, 0.04367, 5e-5, 2e-3, "mb sp1 clb");
    assert_close(mb_sp1.cls, 0.03421, 5e-5, 2e-3, "mb sp1 cls");
    for (i, &w) in [0.02570, 0.07565, 0.20790, 0.47089, 0.77767]
        .iter()
        .enumerate()
    {
        assert_close(
            mb_sp1.expected[i],
            w,
            5e-5,
            2e-3,
            &format!("mb sp1 exp[{i}]"),
        );
    }
    let mb_sp0 = single_point(
        &mb,
        1.0,
        &LimitsOptions::default().with_qtilde(false),
        &quiet,
    )
    .unwrap();
    assert_close(mb_sp0.clsb, 0.00124, 5e-5, 3e-3, "mb sp0 clsb");
    assert_close(mb_sp0.clb, 0.03863, 5e-5, 2e-3, "mb sp0 clb");
    assert_close(mb_sp0.cls, 0.03206, 5e-5, 2e-3, "mb sp0 cls");

    // --getLimitFromGrid on exact 7-point grid [0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0] (intentionally shuffled!):
    // Live Combine --getLimitFromGrid oracle:
    //   Observed: 1.2935, Expected: [1.1707, 1.6100, 2.3357, 3.4882, 4.9937]
    let grid_r = [3.0, 0.5, 6.0, 1.5, 1.0, 4.0, 2.0];
    let points: Vec<SinglePointResult> = grid_r
        .iter()
        .map(|&r| single_point(&def, r, &LimitsOptions::default(), &quiet).unwrap())
        .collect();
    let grid_lim = limit_from_grid(&points, 0.95, LimitRule::Cls).unwrap();
    assert_close(grid_lim.observed.unwrap(), 1.2935, 1e-3, 1e-3, "grid obs");
    for (i, &w) in [1.1707, 1.6100, 2.3357, 3.4882, 4.9937].iter().enumerate() {
        assert_close(
            grid_lim.expected[i],
            w,
            1e-3,
            1e-3,
            &format!("grid exp[{i}]"),
        );
    }

    // Pmu grid on card_nominal at CL = 0.99 (where even exp-2 = 0.025 > alpha = 0.01 crosses cleanly on r > 0!)
    let nom = card_nominal();
    let pmu_opts = LimitsOptions::default()
        .with_cl(0.99)
        .with_rule(LimitRule::Pmu);
    let pmu_points: Vec<SinglePointResult> = [0.1, 0.5, 1.0, 1.5, 2.5, 3.0, 4.5, 6.5]
        .iter()
        .map(|&r| single_point(&nom, r, &pmu_opts, &quiet).unwrap())
        .collect();
    let pmu_grid = limit_from_grid(&pmu_points, 0.99, LimitRule::Pmu).unwrap();
    assert_close(
        pmu_grid.observed.unwrap(),
        2.8024,
        0.02,
        0.01,
        "Pmu99 grid obs",
    );
    assert_close(pmu_grid.expected[0], 0.3685, 0.02, 0.05, "Pmu99 grid exp-2");
    assert_close(pmu_grid.expected[2], 2.8025, 0.02, 0.01, "Pmu99 grid exp0");
    // At CL = 0.95 (alpha = 0.05), Pmu exp-2 starts at 0.025 < 0.05 for all r >= 0 -> cleanly reports unbracketed!
    assert!(limit_from_grid(&pmu_points, 0.95, LimitRule::Pmu).is_err());

    // Blind grid (observed == None)
    let blind_pts: Vec<SinglePointResult> = [0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]
        .iter()
        .map(|&r| {
            single_point(&def, r, &LimitsOptions::default().with_blind(true), &quiet).unwrap()
        })
        .collect();
    let blind_grid = limit_from_grid(&blind_pts, 0.95, LimitRule::Cls).unwrap();
    assert!(blind_grid.observed.is_none());
    assert!(blind_grid.expected.iter().all(|v| v.is_finite()));

    // Error handling on empty / unbracketed grids
    assert!(limit_from_grid(&[], 0.95, LimitRule::Cls).is_err());
    assert!(limit_from_grid(&points[..1], 0.95, LimitRule::Cls).is_err());
    assert!(limit_from_grid(&points, 1.5, LimitRule::Cls).is_err());

    // Direct cls_with check: bounded q_tilde_mu (r >= 0) vs unbounded ATLAS q_mu (r free < 0),
    // plus piecewise q_tilde_mu branch vs standard branch on the same qmu > qA (AM-GM: (qmu+qA)/(2 sqrt(qA)) > sqrt(qmu)).
    let def_neg = def.allow_negative_poi();
    let asimov_def = hep_combine::stats::asimov_background(&def, false, &quiet).unwrap();
    let mut pd_bdd = Profile::new(&def).unwrap();
    let mut pd_unb = Profile::new(&def_neg).unwrap();
    let mut pa = Profile::new(&asimov_def).unwrap();
    let (c_bdd, pmu_bdd, clb_bdd) = cls_with(&mut pd_bdd, &mut pa, 1.0, true);
    let (c_unb, pmu_unb, clb_unb) = cls_with(&mut pd_unb, &mut pa, 1.0, false);
    assert!(pmu_unb < pmu_bdd && clb_unb < clb_bdd && c_unb < c_bdd);
    let (_, pmu_piecewise, clb_piecewise) = cls_with(&mut pd_unb, &mut pa, 1.0, true);
    assert!(pmu_piecewise < pmu_unb && clb_piecewise < clb_unb);
}

#[test]
fn find_minima_explores_multimodal_pois_and_preserves_mirror_minima() {
    use hep_combine::fit::find_minima;
    use hep_combine::physics_model::declarative::DeclarativeModel;

    // 1. Exact mirror-degenerate quadratic model: mu(c) = c^2, bkg = 20, sig = 4, obs = 36
    //    -> exact global minima at c = +2.0 and c = -2.0 with identical NLL!
    let mut m_sym = parse_model(
        "\
imax 1
jmax 1
kmax 0
bin a
observation 36
bin a a
process sig bkg
process 0 1
rate 4 20
",
    );
    let sym_toml = r#"
name = "sym_quad"
[[poi]]
name = "c"
initial = 1.0
bounds = [-5.0, 5.0]
[[scale]]
channel = "*"
process = "sig"
expr = "c^2"
"#;
    DeclarativeModel::from_toml(sym_toml)
        .unwrap()
        .apply(&mut m_sym)
        .unwrap();

    let minima = find_minima(&m_sym, &[], 12, 42, 1.5, &quiet).unwrap();
    assert_eq!(
        minima.len(),
        2,
        "degenerate mirror minima at c=+2 and c=-2 must both be found and kept distinct: {:?}",
        minima
            .iter()
            .map(|m| (&m.result.values, m.result.nll))
            .collect::<Vec<_>>()
    );
    let mut cs: Vec<f64> = minima.iter().map(|m| m.result.values[0]).collect();
    cs.sort_by(|a, b| a.total_cmp(b));
    assert_close(cs[0], -2.0, 1e-4, 1e-4, "mirror min -");
    assert_close(cs[1], 2.0, 1e-4, 1e-4, "mirror min +");
    assert_close(
        minima[0].result.nll,
        minima[1].result.nll,
        1e-8,
        1e-8,
        "mirror NLL equality",
    );

    // 2. Asymmetric double-well POI starting deep in the higher local minimum (initial = 4.5):
    //    bin1 prefers kl^2 - 4.8*kl + 6.0 ~ 3.5 -> kl ~ 0.6 or kl ~ 4.2;
    //    bin2 breaks symmetry slightly so global min is near kl ~ 0.6 while local min is near kl ~ 4.2.
    let mut m_asym = parse_model(
        "\
imax 2
jmax 1
kmax 0
bin b1 b2
observation 55 30
bin b1 b1 b2 b2
process sig bkg sig bkg
process 0 1 0 1
rate 10 20 10 20
",
    );
    let asym_toml = r#"
name = "asym_double_well"
[[poi]]
name = "kl"
initial = 4.5
bounds = [-10.0, 10.0]
[[scale]]
channel = "b1"
process = "sig"
expr = "6.0 - 4.8 * kl + kl^2"
[[scale]]
channel = "b2"
process = "sig"
expr = "1.1 - 0.1 * kl"
"#;
    DeclarativeModel::from_toml(asym_toml)
        .unwrap()
        .apply(&mut m_asym)
        .unwrap();

    let minima2 = find_minima(&m_asym, &[], 16, 123, 3.0, &quiet).unwrap();
    assert!(
        minima2.len() >= 2,
        "must escape initial=4.5 local basin and find both minima, got {:?}",
        minima2
            .iter()
            .map(|m| (&m.result.values, m.result.nll))
            .collect::<Vec<_>>()
    );
    let best_kl = minima2[0].result.values[0];
    let local_kl = minima2[1].result.values[0];
    assert!(
        best_kl < 1.5 && local_kl > 3.5,
        "global min should be near ~0.6 (got {best_kl}) and local near ~4.2 (got {local_kl})"
    );
    assert!(minima2[0].result.nll < minima2[1].result.nll - 1e-2);
}
