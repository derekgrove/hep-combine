//! Regression tests for Wave 1A (`VAL-01..VAL-23`, excluding `VAL-05`, `VAL-13` CLI default,
//! and `VAL-15` docs): unfolding, ABCD/transfer, datacard validation, plots, and HTML SVG hardening.

use std::path::{Path, PathBuf};
#[cfg(feature = "plots")]
use std::time::Instant;

use hep_combine::datacard;
#[cfg(feature = "plots")]
use hep_combine::diagnostics::fit_diagnostics;
#[cfg(feature = "plots")]
use hep_combine::fit::FitResult;
use hep_combine::html_viewer::{render_analysis_report_html, HtmlAnalysisReport, HtmlSvgPlot};
use hep_combine::model::Model;
#[cfg(feature = "plots")]
use hep_combine::multidim::{MultiDimAlgo, MultiDimPoint, MultiDimResult};
#[cfg(feature = "plots")]
use hep_combine::names;
#[cfg(feature = "plots")]
use hep_combine::plots::contour::{plot_contour_2d, ContourPlotOptions};
#[cfg(feature = "plots")]
use hep_combine::plots::scan::{
    analyze_scan, plot_scan, ScanCurve, ScanPlotOptions, LEVEL_2SIGMA, LEVEL_95,
};
#[cfg(feature = "plots")]
use hep_combine::plots::{
    limit_bands_with_options, limit_map_with_options, pulls_plot, read_limits, stack_with_options,
    LimitPlotOptions, StackPlotOptions,
};
use hep_combine::quiet;
use hep_combine::transfer::{
    apply_abcd, apply_transfer_factors, fit_abcd, AbcdSpec, RegionTarget, TransferRegionSpec,
    TransferTargetSpec,
};
use hep_combine::unfolding::{
    bias_test, build_unfolding_model, scan_regularization, toy_bias_test, unfold, RegOrder,
    UnfoldConfig,
};
use hep_combine::validate::{self, hists::Class, Options as ValidateOptions, Severity};
#[cfg(feature = "plots")]
use nalgebra::DMatrix;

fn temp_dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("hep_combine_wave1a_{tag}_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("create temp test dir");
    dir
}

fn model_from_str(card_text: &str) -> Model {
    let card = datacard::parse("inline_card.txt", card_text).expect("parse datacard");
    Model::new(&card, None).expect("build model")
}

// Repro fixture: `card_ooa_fluct.txt` (has extra signal `sig_ooa` with process id 0)
const CARD_OOA_FLUCT: &str = "\
imax 4
jmax *
kmax *
--------------------
bin reco0 reco1 reco2 reco3
observation 160 150 140 90
--------------------
bin reco0 reco0 reco0 reco0 reco0 reco0 reco1 reco1 reco1 reco1 reco1 reco1 reco2 reco2 reco2 reco2 reco2 reco2 reco3 reco3 reco3 reco3 reco3 reco3
process sig_g0 sig_g1 sig_g2 sig_g3 sig_ooa bkg sig_g0 sig_g1 sig_g2 sig_g3 sig_ooa bkg sig_g0 sig_g1 sig_g2 sig_g3 sig_ooa bkg sig_g0 sig_g1 sig_g2 sig_g3 sig_ooa bkg
process -4 -3 -2 -1 0 1 -4 -3 -2 -1 0 1 -4 -3 -2 -1 0 1 -4 -3 -2 -1 0 1
rate 70 16 1e-06 1e-06 5 50 25 48 12 1e-06 4 40 5 16 36 10 3 30 1e-06 1e-06 12 30 2 20
--------------------
lumi lnN 1.02 1.02 1.02 1.02 1.02 1.02 1.02 1.02 1.02 1.02 1.02 1.02 1.02 1.02 1.02 1.02 1.02 1.02 1.02 1.02 1.02 1.02 1.02 1.02
bkgn lnN - - - - - 1.10 - - - - - 1.10 - - - - - 1.10 - - - - - 1.10
";

// Repro fixture: `card_noooa_fluct.txt` (4 reco bins x 4 truth bins)
const CARD_NOOOA_FLUCT: &str = "\
imax 4
jmax *
kmax *
--------------------
bin reco0 reco1 reco2 reco3
observation 150 150 120 75
--------------------
bin reco0 reco0 reco0 reco0 reco0 reco1 reco1 reco1 reco1 reco1 reco2 reco2 reco2 reco2 reco2 reco3 reco3 reco3 reco3 reco3
process sig_g0 sig_g1 sig_g2 sig_g3 bkg sig_g0 sig_g1 sig_g2 sig_g3 bkg sig_g0 sig_g1 sig_g2 sig_g3 bkg sig_g0 sig_g1 sig_g2 sig_g3 bkg
process -3 -2 -1 0 1 -3 -2 -1 0 1 -3 -2 -1 0 1 -3 -2 -1 0 1
rate 70 16 1e-06 1e-06 50 25 48 12 1e-06 40 5 16 36 10 30 1e-06 1e-06 12 30 20
--------------------
lumi lnN 1.02 1.02 1.02 1.02 1.02 1.02 1.02 1.02 1.02 1.02 1.02 1.02 1.02 1.02 1.02 1.02 1.02 1.02 1.02 1.02
bkgn lnN - - - - 1.10 - - - - 1.10 - - - - 1.10 - - - - 1.10
";

// Overdetermined 6 reco x 4 truth unfolding card with fluctuated data (data_deviance > 0)
const CARD_OVERDETERMINED: &str = "\
imax 6
jmax *
kmax *
--------------------
bin r0 r1 r2 r3 r4 r5
observation 128 84 115 72 98 66
--------------------
bin r0 r0 r0 r0 r0 r1 r1 r1 r1 r1 r2 r2 r2 r2 r2 r3 r3 r3 r3 r3 r4 r4 r4 r4 r4 r5 r5 r5 r5 r5
process g0 g1 g2 g3 bkg g0 g1 g2 g3 bkg g0 g1 g2 g3 bkg g0 g1 g2 g3 bkg g0 g1 g2 g3 bkg g0 g1 g2 g3 bkg
process -3 -2 -1 0 1 -3 -2 -1 0 1 -3 -2 -1 0 1 -3 -2 -1 0 1 -3 -2 -1 0 1 -3 -2 -1 0 1
rate 60 15 2 1 30 30 35 8 1 25 8 38 24 4 22 2 14 36 14 20 1 4 24 38 18 1 1 8 34 15
--------------------
lumi lnN 1.02 1.02 1.02 1.02 1.02 1.02 1.02 1.02 1.02 1.02 1.02 1.02 1.02 1.02 1.02 1.02 1.02 1.02 1.02 1.02 1.02 1.02 1.02 1.02 1.02 1.02 1.02 1.02 1.02 1.02
bkgn lnN - - - - 1.08 - - - - 1.08 - - - - 1.08 - - - - 1.08 - - - - 1.08 - - - - 1.08
";

// Repro fixture: `card_zeroA.txt` (ABCD denominator CR A has 0 events)
const CARD_ZERO_A: &str = "\
imax 4
jmax 2
kmax *
----------------
bin          A    B    C    D
observation  0  5  6  2
----------------
bin          A    A    A     B    B    B     C    C    C     D    D    D
process      sig  qcd  ewk   sig  qcd  ewk   sig  qcd  ewk   sig  qcd  ewk
process      0    1    2     0    1    2     0    1    2     0    1    2
rate         0.5  1    0.001    2    1    10    1    1    15    10   1    5
----------------
lumi  lnN    1.02 -    1.02  1.02 -    1.02  1.02 -    1.02  1.02 -    1.02
ewkn  lnN    -    -    1.2   -    -    1.2   -    -    1.2   -    -    1.2
qcdsys lnN   -    -    -     -    -    -     -    -    -     -    1.15 -
";

// Repro fixture: `card_low.txt` (ABCD numerator CR B has 0 events while CR A has 20)
const CARD_LOW: &str = "\
imax 4
jmax 2
kmax *
----------------
bin          A    B    C    D
observation  20  0  3  2
----------------
bin          A    A    A     B    B    B     C    C    C     D    D    D
process      sig  qcd  ewk   sig  qcd  ewk   sig  qcd  ewk   sig  qcd  ewk
process      0    1    2     0    1    2     0    1    2     0    1    2
rate         0.5  1    20    2    1    10    1    1    15    10   1    5
----------------
lumi  lnN    1.02 -    1.02  1.02 -    1.02  1.02 -    1.02  1.02 -    1.02
ewkn  lnN    -    -    1.2   -    -    1.2   -    -    1.2   -    -    1.2
qcdsys lnN   -    -    -     -    -    -     -    -    -     -    1.15 -
";

// Repro fixture: `card_hand_big.txt` (large absolute-yield rateParams)
const CARD_HAND_BIG: &str = "\
imax 4
jmax 2
kmax *
----------------
bin          A    B    C    D
observation  40000  10000  20000  5020
----------------
bin          A    A    A     B    B    B     C    C    C     D    D    D
process      sig  qcd  ewk   sig  qcd  ewk   sig  qcd  ewk   sig  qcd  ewk
process      0    1    2     0    1    2     0    1    2     0    1    2
rate         0.5  1    20    2    1    10    1    1    15    10   1    5
----------------
lumi  lnN    1.02 -    1.02  1.02 -    1.02  1.02 -    1.02  1.02 -    1.02
ewkn  lnN    -    -    1.2   -    -    1.2   -    -    1.2   -    -    1.2
qcdsys lnN   -    -    -     -    -    -     -    -    -     -    1.15 -
nA rateParam A qcd 39980 [0,200000]
nB rateParam B qcd 9990 [0,200000]
nC rateParam C qcd 19985 [0,200000]
nD rateParam D qcd (@0*@1/@2) nB,nC,nA
";

// ============================================================================
// VAL-01: Unfolding freezes old POI `r` even with out-of-acceptance signals
// ============================================================================

#[test]
fn val01_unfolding_freezes_old_poi_with_ooa_signal() {
    let model = model_from_str(CARD_OOA_FLUCT);
    let cfg = UnfoldConfig {
        truth_pois: vec![
            "sig_g0".into(),
            "sig_g1".into(),
            "sig_g2".into(),
            "sig_g3".into(),
        ],
        reg_order: RegOrder::Second,
        delta: None,
        allow_negative: true,
        bin_widths: None,
    };

    // Old POI `r` must be frozen even though `sig_ooa` stays scaled by `r = 1`.
    let unf_model = build_unfolding_model(&model, &cfg).expect("build unfolding model");
    let r_idx = unf_model.index("r").unwrap();
    assert!(
        unf_model.constant.contains(&r_idx),
        "old POI `r` must be frozen when replacing POIs with explicit truth_pois"
    );

    let res = unfold(&model, &cfg, &quiet).expect("unfold with ooa signal");
    assert!(res.fit.converged, "fit should converge cleanly");
    assert_eq!(res.values.len(), 4);
    assert!(
        res.values.iter().all(|v| v.is_finite()),
        "unfolded values must be finite: {:?}",
        res.values
    );
    assert!(
        res.errors.iter().all(|e| e.is_finite() && *e > 0.0),
        "unfolded errors must be finite and positive (not NaN): {:?}",
        res.errors
    );
    assert!(
        res.global_correlations.iter().all(|g| g.is_finite()),
        "global correlations must be finite: {:?}",
        res.global_correlations
    );
    assert!(
        res.sandwich_errors
            .iter()
            .all(|e| e.is_finite() && *e > 0.0),
        "sandwich errors must be finite and positive: {:?}",
        res.sandwich_errors
    );

    // Also verify JSON includes both penalized and sandwich blocks plus migration_matrix (VAL-04/19).
    let j = res.to_json();
    assert!(j.get("sandwich_covariance").is_some());
    assert!(j.get("sandwich_errors").is_some());
    assert!(j.get("migration_matrix").is_some());
}

// ============================================================================
// VAL-03, VAL-04, VAL-06, VAL-19: L-curve positivity, sandwich covariance,
// unbiased pull normalization, and toy bias test
// ============================================================================

#[test]
fn val03_l_curve_requires_positive_curvature_and_finds_overdetermined_corner() {
    // 1. Square saturated card (data_deviance == 0): L-curve has no positive corner -> None + warning.
    let square = model_from_str(CARD_NOOOA_FLUCT);
    let cfg_sq = UnfoldConfig {
        truth_pois: vec![
            "sig_g0".into(),
            "sig_g1".into(),
            "sig_g2".into(),
            "sig_g3".into(),
        ],
        reg_order: RegOrder::Second,
        delta: None,
        allow_negative: true,
        bin_widths: None,
    };
    let deltas = [0.05, 0.1, 0.2, 0.5, 1.0, 2.0, 5.0];
    let scan_sq = scan_regularization(&square, &cfg_sq, &deltas, &quiet).expect("square scan");
    assert!(
        scan_sq.l_curve_corner_delta.is_none(),
        "square saturated card must not invent a negative-curvature L-curve corner: {:?}",
        scan_sq.l_curve_corner_delta
    );
    assert!(
        scan_sq.warnings.iter().any(|w| w.contains("deviance")),
        "expected deviance warning on square card: {:?}",
        scan_sq.warnings
    );

    // 2. Overdetermined 6-reco x 4-truth fluctuated card (data_deviance > 0): positive corner exists.
    let over = model_from_str(CARD_OVERDETERMINED);
    let cfg_over = UnfoldConfig {
        truth_pois: vec!["g0".into(), "g1".into(), "g2".into(), "g3".into()],
        reg_order: RegOrder::Second,
        delta: None,
        allow_negative: true,
        bin_widths: None,
    };
    let wide_deltas = [0.005, 0.01, 0.03, 0.07, 0.15, 0.3, 0.6, 1.2, 2.5, 5.0, 10.0];
    let scan_over =
        scan_regularization(&over, &cfg_over, &wide_deltas, &quiet).expect("overdetermined scan");
    assert!(
        scan_over.unregularized.data_deviance > 0.1,
        "overdetermined fluctuated card should have positive deviance: {}",
        scan_over.unregularized.data_deviance
    );
    assert!(
        scan_over.l_curve_corner_delta.is_some(),
        "overdetermined card should yield a strictly positive-curvature L-curve corner"
    );
}

#[test]
fn val04_val06_val19_sandwich_covariance_bias_pulls_and_toys() {
    let model = model_from_str(CARD_NOOOA_FLUCT);

    // VAL-04: Order-0 scan with sandwich covariance must NOT collapse to delta = 0.001 with ~0 corr.
    let cfg_o0 = UnfoldConfig {
        truth_pois: vec![
            "sig_g0".into(),
            "sig_g1".into(),
            "sig_g2".into(),
            "sig_g3".into(),
        ],
        reg_order: RegOrder::Zeroth,
        delta: None,
        allow_negative: true,
        bin_widths: None,
    };
    let deltas = [0.001, 0.01, 0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 5.0];
    let scan_o0 = scan_regularization(&model, &cfg_o0, &deltas, &quiet).expect("order-0 scan");
    assert!(
        scan_o0.optimal_delta > 0.001,
        "sandwich-based order-0 scan should not degenerate to smallest delta=0.001; got {}",
        scan_o0.optimal_delta
    );
    // At delta = 0.001, penalized mean_global_corr shrinks artificially near 0 while sandwich stays meaningful.
    let p_small = &scan_o0.points[0];
    assert!(
        p_small.penalized_mean_global_corr < 0.05,
        "penalized rho at delta=0.001 should exhibit the diagonal shrinkage degeneracy: {}",
        p_small.penalized_mean_global_corr
    );
    assert!(
        p_small.mean_global_corr > 0.1,
        "sandwich rho at delta=0.001 must remain non-degenerate: {}",
        p_small.mean_global_corr
    );

    // Boundary-optimum warning check: scanning only huge deltas pushes optimum to a boundary.
    let boundary_scan =
        scan_regularization(&model, &cfg_o0, &[10.0, 50.0, 100.0], &quiet).expect("boundary scan");
    if !boundary_scan.optimal_is_interior {
        assert!(
            boundary_scan
                .warnings
                .iter()
                .any(|w| w.contains("boundary")),
            "expected boundary warning when optimum is on scan edge: {:?}",
            boundary_scan.warnings
        );
    }

    // VAL-06: Bias test normalizes pulls by unregularized errors (larger than strongly shrunk penalized errors).
    let cfg_bias = UnfoldConfig {
        truth_pois: vec![
            "sig_g0".into(),
            "sig_g1".into(),
            "sig_g2".into(),
            "sig_g3".into(),
        ],
        reg_order: RegOrder::Second,
        delta: Some(0.1),
        allow_negative: true,
        bin_widths: None,
    };
    let injected = [1.0, 1.5, 0.7, 1.2];
    let bt = bias_test(&model, &cfg_bias, &injected, &quiet).expect("bias test");
    assert_eq!(bt.errors.len(), 4);
    assert_eq!(bt.penalized_errors.len(), 4);
    assert_eq!(bt.sandwich_errors.len(), 4);
    // Unregularized errors strictly exceed heavily-regularized (delta=0.1) penalized errors on at least one bin.
    assert!(
        bt.errors
            .iter()
            .zip(&bt.penalized_errors)
            .any(|(u, p)| *u > *p * 1.1),
        "unregularized reference errors {:?} should exceed shrunk penalized errors {:?}",
        bt.errors,
        bt.penalized_errors
    );
    // Check pull = bias / unregularized_error (NOT bias / penalized_error).
    for i in 0..4 {
        let expected_pull = bt.bias[i] / bt.errors[i];
        assert!(
            (bt.pull[i] - expected_pull).abs() < 1e-10,
            "pull[{i}] mismatch: got {}, expected {}",
            bt.pull[i],
            expected_pull
        );
    }
    assert!(bt.chi2_bias.is_finite() && bt.chi2_bias >= 0.0);

    // VAL-19: Frequentist toy bias test runs in parallel and returns finite summary statistics.
    let toys = toy_bias_test(&model, &cfg_bias, &injected, 12, 42, &quiet).expect("toy bias test");
    assert_eq!(toys.n_toys, 12);
    assert!(
        toys.n_converged >= 10,
        "most toys should converge: {}",
        toys.n_converged
    );
    assert!(toys.mean_fitted.iter().all(|v| v.is_finite()));
    assert!(toys.std_fitted.iter().all(|v| v.is_finite() && *v > 0.0));
    assert!(toys.pull_mean_sandwich.iter().all(|v| v.is_finite()));
    assert!(toys
        .coverage_68_sandwich
        .iter()
        .all(|v| (0.0..=1.0).contains(v)));
    let tj = toys.to_json();
    assert_eq!(tj["n_toys"].as_u64(), Some(12));
}

// ============================================================================
// VAL-02: ValidateDatacards never panics on truncated observation line
// ============================================================================

#[test]
fn val02_validate_short_observation_no_panic() {
    let dir = temp_dir("val02_shortobs");
    let shapes_path = Path::new(env!("CARGO_MANIFEST_DIR")).join("examples/quick_demo/shapes.root");
    assert!(
        shapes_path.exists(),
        "expected examples/quick_demo/shapes.root"
    );

    // Repro fixture `card_shortobs.txt` with shapes pointing to repo's quick_demo/shapes.root.
    let card_text = format!(
        "\
imax 4
jmax 3
kmax *
--------------------------------------------------------------------------------
shapes * * {} $CHANNEL/$PROCESS $CHANNEL/$PROCESS_$SYSTEMATIC
--------------------------------------------------------------------------------
bin          sr_low     sr_high    cr_bkg1    cr_bkg2
observation  645        480        1342
--------------------------------------------------------------------------------
bin            sr_low   sr_low   sr_low   sr_low   sr_high  sr_high  sr_high  sr_high  cr_bkg1  cr_bkg1  cr_bkg1  cr_bkg1  cr_bkg2  cr_bkg2  cr_bkg2  cr_bkg2
process        sig      bkg1     bkg2     bkg3     sig      bkg1     bkg2     bkg3     sig      bkg1     bkg2     bkg3     sig      bkg1     bkg2     bkg3
process        0        1        2        3        0        1        2        3        0        1        2        3        0        1        2        3
rate           29.84    317.75   213.98   82.44    44.50    193.19   191.92   72.52    1.31     967.41   267.47   125.83   1.00     171.06   1183.88  106.79
--------------------------------------------------------------------------------
lumi           lnN    1.018    1.018    1.018    1.018    1.018    1.018    1.018    1.018    1.018    1.018    1.018    1.018    1.018    1.018    1.018    1.018
",
        shapes_path.display()
    );
    let card_path = dir.join("card_shortobs.txt");
    std::fs::write(&card_path, &card_text).expect("write card_shortobs.txt");

    // Previously panicked at `structure.rs:946` (`card.observation[j]`).
    let report = validate::validate(card_path.to_str().unwrap(), &ValidateOptions::default());
    assert!(
        report
            .findings
            .iter()
            .any(|f| f.rule == "columnCount" && f.severity == Severity::Error),
        "expected columnCount Error finding, got: {:?}",
        report.findings
    );
}

// ============================================================================
// VAL-07, VAL-08, VAL-09, VAL-18: ABCD degeneracy diagnostics, disjointness,
// sr_region validation, and multi-bin RegionTarget::Bins expansion
// ============================================================================

#[test]
fn val07_abcd_distinguishes_degenerate_denominator_vs_empty_numerator() {
    let spec: AbcdSpec = AbcdSpec::from_toml(
        r#"
process = "qcd"
sr = "D"
cr_num1 = "B"
cr_num2 = "C"
cr_denom = "A"
"#,
    )
    .expect("parse valid ABCD TOML");

    // 1. card_zeroA.txt: cr_denom (A) hits min_yield floor -> degenerate_denominator = true, converged = false!
    let m_zero_a = model_from_str(CARD_ZERO_A);
    let res_zero_a = fit_abcd(&m_zero_a, &spec, &quiet).expect("fit_abcd on card_zeroA");
    assert!(
        res_zero_a.diagnostics.degenerate_denominator,
        "card_zeroA must flag degenerate_denominator: {:?}",
        res_zero_a.diagnostics
    );
    assert!(
        !res_zero_a.diagnostics.denom_at_floor.is_empty(),
        "denom_at_floor must name the pinned denominator parameter"
    );
    assert!(
        !res_zero_a.fit.converged,
        "degenerate denominator ABCD fit must NOT claim converged = true"
    );
    assert!(
        !res_zero_a.diagnostics.warnings.is_empty(),
        "degenerate denominator ABCD fit must emit diagnostic warnings"
    );

    // 2. card_low.txt: cr_denom (A) has 20 events, numerator CR (B) has 0 events -> empty_numerator_cr = true.
    let m_low = model_from_str(CARD_LOW);
    let res_low = fit_abcd(&m_low, &spec, &quiet).expect("fit_abcd on card_low");
    assert!(
        res_low.diagnostics.empty_numerator_cr || res_low.diagnostics.degenerate_denominator,
        "card_low must diagnose boundary CR yield: {:?}",
        res_low.diagnostics
    );
    assert!(
        !res_low.summary.warnings.is_empty() || !res_low.diagnostics.warnings.is_empty(),
        "card_low must warn about zero/non-positive CR excess"
    );
}

#[test]
fn val08_val09_abcd_and_transfer_validation_rejects_overlap_and_bad_sr_region() {
    // VAL-08a: spec_self.toml (`sr = ["D"], cr_denom = "D"`) rejected by apply_abcd.
    let spec_self = AbcdSpec::from_toml(
        r#"
process = "qcd"
sr = ["D"]
cr_num1 = "B"
cr_num2 = "C"
cr_denom = "D"
"#,
    )
    .expect("parse spec_self.toml");
    let mut m = model_from_str(CARD_LOW);
    let err = apply_abcd(&mut m, &spec_self).expect_err("self-referential ABCD must be rejected");
    assert!(
        err.contains("overlap") || err.contains("disjoint") || err.contains("same"),
        "unexpected error message for self-referential ABCD: {err}"
    );

    // VAL-08b: duplicate bin names inside RegionTarget::Bins rejected.
    let dup_spec = AbcdSpec {
        process: "qcd".into(),
        sr: RegionTarget::Bins(vec!["D".into(), "D".into()]),
        cr_num1: RegionTarget::Bins(vec!["B".into(), "B".into()]),
        cr_num2: RegionTarget::Bins(vec!["C".into(), "C".into()]),
        cr_denom: RegionTarget::Bins(vec!["A".into(), "A".into()]),
        param_prefix: "abcd".into(),
        kappa_exprs: Vec::new(),
        extra_params: Vec::new(),
        min_yield: 1e-6,
        max_yield_factor: None,
    };
    let mut m_dup = model_from_str(CARD_LOW);
    assert!(
        apply_abcd(&mut m_dup, &dup_spec).is_err(),
        "duplicate bins inside RegionTarget::Bins must be rejected"
    );

    // VAL-08c: overlapping base_region and target in apply_transfer_factors rejected.
    let tf_overlap = TransferRegionSpec {
        process: "qcd".into(),
        base_region: RegionTarget::Channel("A".into()),
        targets: vec![TransferTargetSpec {
            region: RegionTarget::Channel("A".into()),
            process: None,
            transfer_exprs: vec!["1.0".into()],
        }],
        param_prefix: "tf".into(),
        extra_params: Vec::new(),
        min_yield: 1e-6,
        max_yield_factor: None,
    };
    let mut m_tf = model_from_str(CARD_LOW);
    assert!(
        apply_transfer_factors(&mut m_tf, &tf_overlap).is_err(),
        "overlapping base_region and target in apply_transfer_factors must be rejected"
    );

    // VAL-09: spec_bad.toml (`sr_region = "B"`) and non-string `sr_region = 1` rejected!
    let err_b = AbcdSpec::from_toml(
        r#"
process = "qcd"
region_a = "A"
region_b = "B"
region_c = "C"
region_d = "D"
sr_region = "B"
"#,
    )
    .expect_err("sr_region = 'B' must fail loudly");
    assert!(
        err_b.contains("sr_region"),
        "error should mention sr_region: {err_b}"
    );

    let err_int = AbcdSpec::from_toml(
        r#"
process = "qcd"
region_a = "A"
region_b = "B"
region_c = "C"
region_d = "D"
sr_region = 1
"#,
    )
    .expect_err("non-string sr_region = 1 must fail loudly");
    assert!(
        err_int.contains("sr_region"),
        "error should mention sr_region: {err_int}"
    );

    // Valid shorthand `sr_region = "A"` and `"D"` still parse cleanly.
    let ok_a = AbcdSpec::from_toml(
        r#"
process = "qcd"
region_a = "A"
region_b = "B"
region_c = "C"
region_d = "D"
sr_region = "A"
"#,
    )
    .expect("sr_region = 'A' should succeed");
    assert_eq!(ok_a.sr, RegionTarget::Channel("A".into()));
    assert_eq!(ok_a.cr_denom, RegionTarget::Channel("D".into()));
}

#[test]
fn val18_region_target_bins_expands_multibin_channel() {
    // Load multi-bin shapes card (`examples/quick_demo/card.txt`: 4 channels x 10 bins each).
    let demo_card = Path::new(env!("CARGO_MANIFEST_DIR")).join("examples/quick_demo/card.txt");
    let (_card, mut model) =
        hep_combine::load(demo_card.to_str().unwrap(), "120", &quiet).expect("load quick_demo");

    // Naming channels inside `RegionTarget::Bins` (e.g. `sr = ["sr_low"]`) must expand ALL 10 bins!
    let spec = AbcdSpec::from_toml(
        r#"
process = "bkg3"
sr = ["sr_low"]
cr_num1 = ["sr_high"]
cr_num2 = ["cr_bkg1"]
cr_denom = ["cr_bkg2"]
"#,
    )
    .expect("parse multi-bin list ABCD spec");

    let summary = apply_abcd(&mut model, &spec).expect("apply multi-bin ABCD");
    assert_eq!(
        summary.n_bins, 10,
        "RegionTarget::Bins naming multi-bin channel must expand all 10 bins, not just bin 0"
    );
    assert_eq!(summary.linked_cells, 10);
    assert_eq!(summary.bin_params.len(), 30);
}

// ============================================================================
// VAL-10 & VAL-16: Scale-invariant weakDirection check & Class::real_1d
// ============================================================================

#[test]
fn val10_validate_rateparam_scaling_no_false_weak_direction() {
    let dir = temp_dir("val10_hand_big");
    let card_path = dir.join("card_hand_big.txt");
    std::fs::write(&card_path, CARD_HAND_BIG).expect("write card_hand_big.txt");

    // On exact `card_hand_big.txt`, large absolute-yield rateParams (`nA=39980`, `nB=9990`, `nC=19985`)
    // must NOT trigger any false `weakDirection` or `flatDirection` warnings!
    let report = validate::validate(card_path.to_str().unwrap(), &ValidateOptions::default());
    let bad_rp_dirs: Vec<_> = report
        .findings
        .iter()
        .filter(|f| {
            (f.rule == "weakDirection" || f.rule == "flatDirection")
                && (f.message.contains("nA")
                    || f.message.contains("nB")
                    || f.message.contains("nC"))
        })
        .collect();
    assert!(
        bad_rp_dirs.is_empty(),
        "large absolute-yield rateParams nA/nB/nC must not trigger false weakDirection/flatDirection: {:?}",
        bad_rp_dirs
    );

    // When signal is also scaled consistently with the 100x larger background (`sig = 1000` in D),
    // there must be ZERO `weakDirection` or `flatDirection` warnings on ANY parameter!
    let scaled_card = CARD_HAND_BIG.replace("10   1    5", "1000 1    5");
    let scaled_path = dir.join("card_hand_big_scaled_sig.txt");
    std::fs::write(&scaled_path, &scaled_card).expect("write scaled card");
    let report_scaled =
        validate::validate(scaled_path.to_str().unwrap(), &ValidateOptions::default());
    let any_bad: Vec<_> = report_scaled
        .findings
        .iter()
        .filter(|f| f.rule == "weakDirection" || f.rule == "flatDirection")
        .collect();
    assert!(
        any_bad.is_empty(),
        "consistent high-yield ABCD card must have zero weakDirection/flatDirection findings: {:?}",
        any_bad
    );
}

#[test]
fn val16_class_real_1d_distinguishes_th1_from_th2() {
    assert!(Class::F.real());
    assert!(Class::D.real());
    assert!(Class::F.real_1d());
    assert!(Class::D.real_1d());

    assert!(Class::F2.real());
    assert!(Class::D2.real());
    assert!(!Class::F2.real_1d());
    assert!(!Class::D2.real_1d());

    assert!(!Class::I.real_1d());
    assert!(!Class::I2.real_1d());
}

// ============================================================================
// VAL-11 & VAL-20: Multi-minimum 1D scan intervals and 95% CL label
// ============================================================================

#[cfg(feature = "plots")]
#[test]
fn val11_val20_double_well_scan_secondary_intervals_and_95cl_label() {
    let dir = temp_dir("val11_scan");
    // Repro fixture `double.json`: primary minimum at x=0.5 (2dNLL=0), secondary at x=2.0 (2dNLL=0.6).
    let xs: Vec<f64> = (0..=35).map(|i| i as f64 * 0.1).collect();
    let ys: Vec<f64> = vec![
        6.25,
        4.0,
        2.25,
        1.0,
        0.25,
        0.0,
        0.25,
        1.0,
        2.25,
        4.0,
        6.25,
        9.0,
        7.711111111111108,
        6.044444444444445,
        4.6,
        3.377777777777778,
        2.377777777777777,
        1.6,
        1.0444444444444443,
        0.7111111111111108,
        0.6,
        0.7111111111111112,
        1.0444444444444452,
        1.6,
        2.3777777777777813,
        3.377777777777778,
        4.6,
        6.044444444444447,
        7.7111111111111175,
        9.6,
        11.711111111111112,
        14.044444444444446,
        16.6,
        19.37777777777779,
        22.37777777777779,
        25.6,
    ];
    let pts: Vec<(f64, f64)> = xs.into_iter().zip(ys).collect();
    let curve = ScanCurve::from_points("Double well", &pts);
    let summary = analyze_scan(&curve, true).expect("analyze double-well scan");

    assert!((summary.best_x - 0.5).abs() < 1e-3);
    assert_eq!(
        summary.secondary_1sigma.len(),
        1,
        "must detect secondary disjoint 68% CL island around x=2.0: {:?}",
        summary.secondary_1sigma
    );
    let sec1 = &summary.secondary_1sigma[0];
    let (s_lo, s_hi) = (sec1.lo.crossed().unwrap(), sec1.hi.crossed().unwrap());
    assert!(
        s_lo > 1.7 && s_lo < 1.9,
        "unexpected secondary 1sigma lo: {s_lo}"
    );
    assert!(
        s_hi > 2.1 && s_hi < 2.3,
        "unexpected secondary 1sigma hi: {s_hi}"
    );
    assert_eq!(summary.all_1sigma_intervals().len(), 2);

    assert_eq!(
        summary.secondary_95.len(),
        1,
        "must detect secondary disjoint 95% CL island: {:?}",
        summary.secondary_95
    );
    assert_eq!(summary.all_95_intervals().len(), 2);

    // VAL-20: SemVer aliases match LEVEL_95 and deprecated ci_2sigma equals ci_95.
    assert_eq!(LEVEL_95, LEVEL_2SIGMA);
    #[allow(deprecated)]
    {
        assert_eq!(summary.ci_95, summary.ci_2sigma);
        assert_eq!(summary.format_95("r"), summary.format_2sigma("r"));
    }

    let svg_path = dir.join("double_scan.svg");
    let plotted = plot_scan(&[curve], &svg_path, &ScanPlotOptions::default()).expect("plot scan");
    assert!(
        plotted
            .annotations
            .iter()
            .any(|a| a.contains("68% CL (other)")),
        "annotations should report secondary 68% CL interval: {:?}",
        plotted.annotations
    );
    assert!(
        plotted
            .annotations
            .iter()
            .any(|a| a.contains("95% CL (other)")),
        "annotations should report secondary 95% CL interval: {:?}",
        plotted.annotations
    );
    let svg = std::fs::read_to_string(&svg_path).expect("read scan svg");
    assert!(
        svg.starts_with("<svg") && svg.contains("</svg>"),
        "plot_scan must write a valid SVG"
    );
    // Reference lines at 1.0 (68% CL) and 3.8415 (95% CL) are drawn as dashed gray horizontal strokes;
    // secondary crossings add extra vertical dropline strokes compared to a single-minimum curve.
    assert!(
        svg.contains("#666666"),
        "reference threshold lines should be rendered"
    );
}

// ============================================================================
// VAL-12, VAL-13, VAL-14, VAL-17: Limit bands segmentation, generic preset/labels,
// explicit JSON x/y/mass & decimal tokens, and fast 400x400 TriGrid rasterization
// ============================================================================

#[cfg(feature = "plots")]
#[test]
fn val12_limit_bands_segments_valid_runs_and_omits_empty_legend() {
    let dir = temp_dir("val12_bands");

    // 1. One missing point and one non-positive point in exp-2 must NOT erase the whole yellow band.
    let partial_json = r#"{
        "M_100": {"exp0": 1.0, "exp-1": 0.7, "exp+1": 1.4, "exp-2": 0.5, "exp+2": 2.0},
        "M_200": {"exp0": 0.9, "exp-1": 0.6, "exp+1": 1.3, "exp-2": 0.4, "exp+2": 1.8},
        "M_300": {"exp0": 0.8, "exp-1": 0.55, "exp+1": 1.2, "exp+2": 1.6},
        "M_400": {"exp0": 0.7, "exp-1": 0.5, "exp+1": 1.1, "exp-2": 0.35, "exp+2": 1.5},
        "M_500": {"exp0": 0.6, "exp-1": 0.45, "exp+1": 1.0, "exp-2": 0.3, "exp+2": 1.4}
    }"#;
    let pts = read_limits(partial_json).expect("read partial limits");
    let svg_partial = dir.join("partial.svg");
    limit_bands_with_options(&pts, &svg_partial, None, &LimitPlotOptions::default())
        .expect("plot partial bands");
    let s1 = std::fs::read_to_string(&svg_partial).expect("read partial svg");
    // usvg normalizes `<polygon>` into `<path fill="#ffcc00" .../>`:
    // expect 2 separate yellow band segment paths ([M_100, M_200] and [M_400, M_500]) + 1 legend swatch = 3!
    let yellow_fills = s1.matches(r##"fill="#ffcc00""##).count();
    assert!(
        yellow_fills >= 3,
        "contiguous finite positive exp±2 runs must draw 2 yellow band segments + legend swatch, got {yellow_fills}"
    );

    // 2. Completely missing exp±2 band must be omitted from the legend too.
    let no2_json = r#"{
        "M_100": {"exp0": 1.0, "exp-1": 0.7, "exp+1": 1.4},
        "M_200": {"exp0": 0.8, "exp-1": 0.6, "exp+1": 1.2},
        "M_300": {"exp0": 0.6, "exp-1": 0.45, "exp+1": 0.9}
    }"#;
    let pts2 = read_limits(no2_json).expect("read no-exp2 limits");
    let svg_no2 = dir.join("no2.svg");
    limit_bands_with_options(&pts2, &svg_no2, None, &LimitPlotOptions::default())
        .expect("plot no-exp2 bands");
    let s2 = std::fs::read_to_string(&svg_no2).expect("read no-exp2 svg");
    assert!(
        !s2.contains("#ffcc00"),
        "empty exp±2 band must be omitted from both canvas and legend"
    );
}

#[cfg(feature = "plots")]
#[test]
fn val13_val14_generic_labels_explicit_coords_decimal_tokens_and_stack_pulls() {
    let dir = temp_dir("val13_val14");

    // VAL-14a: names::masses and parse_mass_token support both `.` and `p` decimals cleanly.
    assert_eq!(names::parse_mass_token("0.5"), Some(0.5));
    assert_eq!(names::parse_mass_token("292p5"), Some(292.5));
    assert_eq!(names::parse_mass_token(".5"), None);
    assert_eq!(names::parse_mass_token("p5"), None);
    assert_eq!(names::masses("S_0.5_0.0").unwrap(), (0.5, 0.0));
    assert_eq!(names::masses("TChiWZ_300_292p5").unwrap(), (300.0, 292.5));

    // VAL-14b: Generic 1D two-number keys (`X_260_125..X_500_125`) do NOT subtract Δm.
    let two_num_json = r#"{
        "X_260_125": {"exp0": 1.5, "exp-1": 1.0, "exp+1": 2.1, "exp-2": 0.7, "exp+2": 2.8},
        "X_350_125": {"exp0": 1.1, "exp-1": 0.8, "exp+1": 1.6, "exp-2": 0.5, "exp+2": 2.1},
        "X_500_125": {"exp0": 0.7, "exp-1": 0.5, "exp+1": 1.0, "exp-2": 0.35, "exp+2": 1.4}
    }"#;
    let pts = read_limits(two_num_json).expect("read generic two-number limits");
    let svg_2num = dir.join("two_num.svg");
    let svg_2num_cms = dir.join("two_num_cms.svg");
    let svg_2num_explicit_mass = dir.join("two_num_mass.svg");
    let opts_no_cms = LimitPlotOptions {
        cms_label: Some(String::new()),
        ..LimitPlotOptions::default()
    };
    let opts_explicit_mass = LimitPlotOptions {
        cms_label: Some(String::new()),
        xlabel: Some("Mass [GeV]".into()),
        ..LimitPlotOptions::default()
    };
    limit_bands_with_options(&pts, &svg_2num, None, &opts_no_cms).expect("plot generic 1D limits");
    limit_bands_with_options(&pts, &svg_2num_cms, None, &LimitPlotOptions::default())
        .expect("plot generic 1D limits with CMS");
    limit_bands_with_options(&pts, &svg_2num_explicit_mass, None, &opts_explicit_mass)
        .expect("plot generic 1D limits with explicit Mass [GeV]");
    let svg_text = std::fs::read_to_string(&svg_2num).expect("read generic 1D svg");
    let svg_cms_text = std::fs::read_to_string(&svg_2num_cms).expect("read generic 1D cms svg");
    let svg_mass_text =
        std::fs::read_to_string(&svg_2num_explicit_mass).expect("read explicit mass svg");
    assert_ne!(
        svg_text, svg_cms_text,
        "empty cms_label must change output by suppressing CMS header"
    );
    assert!(
        svg_text.len() < svg_cms_text.len(),
        "empty cms_label SVG should contain fewer glyph paths than CMS-labeled SVG"
    );
    assert_eq!(
        svg_text, svg_mass_text,
        "generic 1D two-number keys must render identically to xlabel = 'Mass [GeV]' (not SUSY Δm)"
    );

    // VAL-14c: Explicit JSON `mass` field in 1D and `x`/`y` fields in 2D.
    let explicit_1d = r#"{
        "point_alpha": {"mass": 125.5, "exp0": 1.2, "exp-1": 0.9, "exp+1": 1.7},
        "point_beta":  {"mass": 250.0, "exp0": 0.9, "exp-1": 0.65, "exp+1": 1.3},
        "point_gamma": {"mass": 375.5, "exp0": 0.6, "exp-1": 0.4, "exp+1": 0.85}
    }"#;
    let pts_1d = read_limits(explicit_1d).expect("read explicit mass limits");
    let svg_exp1d = dir.join("explicit_1d.svg");
    limit_bands_with_options(&pts_1d, &svg_exp1d, None, &opts_no_cms).expect("plot explicit mass");
    assert!(svg_exp1d.exists());

    // VAL-13: `stack_with_options` preserves `Bin_` prefix and suppresses CMS when empty;
    // `pulls_plot` excludes custom POI `mu_H` instead of hardcoded `"r"`.
    let card_bin = "\
imax 2
jmax 1
kmax *
--------------------
bin Bin_0 Bin_1
observation 120 80
--------------------
bin Bin_0 Bin_0 Bin_1 Bin_1
process sig bkg sig bkg
process 0 1 0 1
rate 20 100 15 65
--------------------
lumi lnN 1.05 1.05 1.05 1.05
bkgn lnN - 1.10 - 1.10
";
    let card = datacard::parse("bin_card.txt", card_bin).expect("parse Bin_ card");
    let model = Model::new(&card, None).expect("build Bin_ model");
    let mut diag = fit_diagnostics(&model, 0, 1, false, &quiet).expect("run diagnostics");
    // Simulate a custom POI named `mu_H` instead of `"r"`.
    if let Some(fs) = diag.fit_s.as_mut() {
        for nm in &mut fs.result.names {
            if nm == "r" {
                *nm = "mu_H".into();
            }
        }
    }

    let stack_dir = dir.join("stack_out");
    let written = stack_with_options(
        &diag,
        &stack_dir,
        "prefit",
        &[],
        &[],
        "svg",
        &StackPlotOptions {
            cms_label: Some(String::new()),
        },
    )
    .expect("plot stack");
    assert_eq!(written.len(), 1);
    let stack_text = std::fs::read_to_string(&written[0]).expect("read stack svg");

    // Compare against an identical card whose bin names are `0` and `1`: if `Bin_` were stripped,
    // both SVGs would be byte-identical!
    let mut diag_stripped = diag.clone();
    diag_stripped.bins = vec!["0".into(), "1".into()];
    let stack_dir2 = dir.join("stack_out_stripped");
    let written2 = stack_with_options(
        &diag_stripped,
        &stack_dir2,
        "prefit",
        &[],
        &[],
        "svg",
        &StackPlotOptions {
            cms_label: Some(String::new()),
        },
    )
    .expect("plot stripped stack");
    let stack_text2 = std::fs::read_to_string(&written2[0]).expect("read stripped stack svg");
    assert_ne!(
        stack_text, stack_text2,
        "stack must preserve Bin_ channel names instead of stripping Bin_"
    );

    // pulls_plot must exclude active POI `mu_H` even when `gaussian_nuisances` is cleared (fallback path):
    // compare against the primary path where `gaussian_nuisances` only lists nuisances.
    let pulls_svg = dir.join("pulls.svg");
    pulls_plot(&diag, &pulls_svg, "fit_s").expect("plot pulls");
    let pulls_text = std::fs::read_to_string(&pulls_svg).expect("read pulls svg");

    let mut diag_fb = diag.clone();
    diag_fb.gaussian_nuisances.clear();
    let pulls_fb_svg = dir.join("pulls_fb.svg");
    pulls_plot(&diag_fb, &pulls_fb_svg, "fit_s").expect("plot pulls fallback");
    let pulls_fb_text = std::fs::read_to_string(&pulls_fb_svg).expect("read pulls fallback svg");
    assert_eq!(
        pulls_text, pulls_fb_text,
        "pulls_plot fallback must exclude active POI `mu_H` identically to primary path"
    );
}

#[cfg(feature = "plots")]
#[test]
fn val17_limit_map_unit_square_and_large_grid_performance() {
    let dir = temp_dir("val17_map");

    // 1. Unit square [0, 1] x [0, 1] with explicit x/y fields (previously collapsed to 2x2 grid!).
    let mut unit_map = serde_json::Map::new();
    for ix in 0..=4 {
        for iy in 0..=4 {
            let x = ix as f64 * 0.25;
            let y = iy as f64 * 0.25;
            let val = 0.5 + 1.5 * (x * x + y * y);
            unit_map.insert(
                format!("pt_{ix}_{iy}"),
                serde_json::json!({
                    "x": x, "y": y,
                    "exp0": val, "exp-1": val * 0.8, "exp+1": val * 1.2, "obs": val * 1.05
                }),
            );
        }
    }
    let unit_pts = read_limits(&serde_json::Value::Object(unit_map).to_string())
        .expect("read unit square limits");
    let unit_svg = dir.join("unit_map.svg");
    limit_map_with_options(&unit_pts, &unit_svg, None, &LimitPlotOptions::default())
        .expect("plot unit square map");
    let unit_svg_str = std::fs::read_to_string(&unit_svg).expect("read unit svg");
    let n_paths = unit_svg_str.matches("<path ").count();
    assert!(
        n_paths > 500,
        "unit square [0,1]x[0,1] must render a high-resolution heatmap (not collapsed 2x2), got {n_paths} paths"
    );

    // 2. Large [500, 3000] x [500, 3000] triangular grid (~465 points): must finish well under 5s!
    let mut big_map = serde_json::Map::new();
    let mut idx = 0usize;
    for ix in 0..30 {
        for iy in 0..=ix {
            let m1 = 500.0 + ix as f64 * (2500.0 / 29.0);
            let m2 = 500.0 + iy as f64 * (2500.0 / 29.0);
            let val = ((m1 - 1200.0).hypot(m2 - 900.0) / 800.0).max(0.1);
            big_map.insert(
                format!("S_{idx}"),
                serde_json::json!({
                    "x": m1, "y": m2,
                    "exp0": val, "exp-1": val * 0.85, "exp+1": val * 1.15
                }),
            );
            idx += 1;
        }
    }
    let big_pts =
        read_limits(&serde_json::Value::Object(big_map).to_string()).expect("read large limits");
    let big_svg = dir.join("big_map.svg");
    let t0 = Instant::now();
    limit_map_with_options(&big_pts, &big_svg, None, &LimitPlotOptions::default())
        .expect("plot large 500..3000 map");
    let elapsed = t0.elapsed();
    assert!(
        elapsed.as_secs_f64() < 5.0,
        "400x400 bbox-rasterized limit_map should run fast, took {:.2}s",
        elapsed.as_secs_f64()
    );
}

// ============================================================================
// VAL-21: 2D Contour incorporates best-fit point & warns on coarse grids
// ============================================================================

#[cfg(feature = "plots")]
#[test]
fn val21_contour_uses_best_fit_and_warns_on_coarse_grid() {
    let dir = temp_dir("val21_contour");
    // Coarse 20x20 grid over [-4, 4] x [-4, 4] with tight quadratic bowl centered inside a cell.
    let bx = 1.13;
    let by = 1.35;
    let mut points = vec![MultiDimPoint {
        poi_values: vec![bx, by],
        nll: 0.0,
        delta_nll: 0.0,
        quantile_expected: -1.0,
        converged: true,
        tracked_params: Vec::new(),
        tracked_errors: Vec::new(),
    }];
    for ix in 0..20 {
        let x = -4.0 + 8.0 * ix as f64 / 19.0;
        for iy in 0..20 {
            let y = -4.0 + 8.0 * iy as f64 / 19.0;
            let q = ((x - bx) / 0.35).powi(2) + ((y - by) / 0.35).powi(2);
            points.push(MultiDimPoint {
                poi_values: vec![x, y],
                nll: 0.5 * q,
                delta_nll: 0.5 * q,
                quantile_expected: 0.5,
                converged: true,
                tracked_params: Vec::new(),
                tracked_errors: Vec::new(),
            });
        }
    }
    let mut best_fit = FitResult::empty();
    best_fit.names = vec!["r0".into(), "r1".into()];
    best_fit.values = vec![bx, by];
    best_fit.errors = vec![0.35, 0.35];
    best_fit.covariance = DMatrix::from_diagonal_element(2, 2, 0.35 * 0.35);
    best_fit.converged = true;
    best_fit.message = "ok".into();
    best_fit.eigenvalues = vec![1.0, 1.0];
    best_fit.eigenvectors = DMatrix::identity(2, 2);
    best_fit.point = vec![bx, by];
    let md = MultiDimResult {
        algo: MultiDimAlgo::Grid,
        best_fit,
        poi_names: vec!["r0".into(), "r1".into()],
        best_poi_values: vec![bx, by],
        nll0: 10.0,
        best_nll: 0.0,
        n_other_floating_pois: 0,
        points,
        singles_intervals: Vec::new(),
        contours: Vec::new(),
        impact: None,
        grid: None,
        contour_nan_cells: 0,
        warnings: Vec::new(),
    };
    let out_svg = dir.join("coarse_contour.svg");
    let res = plot_contour_2d(
        &md,
        &out_svg,
        &ContourPlotOptions {
            cms_label: Some(String::new()),
            ..ContourPlotOptions::default()
        },
    )
    .expect("plot coarse 2D contour");
    assert!(
        res.contours.iter().all(|c| !c.loops.is_empty()),
        "68% and 95% contours should close around best-fit point"
    );
    assert!(
        res.warnings
            .iter()
            .any(|w| w.contains("grid cells") || w.contains("coarse")),
        "tight contour spanning < 5 grid cells should emit a coarse-grid warning: {:?}",
        res.warnings
    );
}

// ============================================================================
// VAL-22: HTML viewer isolates embedded SVGs via base64 <img> (eliminates XSS)
// ============================================================================

#[test]
fn val22_html_viewer_neutralizes_svg_event_handler_xss() {
    let malicious_svg = r#"<svg width="120" height="40" onload="alert('xss')">
        <script>evil_payload()</script>
        <foreignObject width="100" height="30"><body xmlns="http://www.w3.org/1999/xhtml"><img src="x" onerror="alert(2)"/></body></foreignObject>
        <a href="javascript:alert(3)"><rect x="0" y="0" width="100" height="30" onclick="alert(4)"/></a>
        <text x="10" y="20">Safe Plot</text>
    </svg>"#;

    let report = HtmlAnalysisReport {
        title: "XSS Test".into(),
        subtitle: None,
        blind: false,
        card: None,
        model: None,
        fit: None,
        pulls: None,
        impacts: None,
        limits: None,
        significance: None,
        scans: Vec::new(),
        envelope: None,
        gof: None,
        svg_plots: vec![HtmlSvgPlot {
            title: "Malicious".into(),
            caption: None,
            svg: malicious_svg.into(),
        }],
        notes: Vec::new(),
    };

    let html = render_analysis_report_html(&report);
    let prefix = "data:image/svg+xml;base64,";
    let b64_start = html.find(prefix).expect(
        "SVGs must be embedded via non-scripting <img src=\"data:image/svg+xml;base64,...\">",
    ) + prefix.len();
    let b64_end = html[b64_start..]
        .find('"')
        .expect("closing quote on data URI")
        + b64_start;
    let b64 = &html[b64_start..b64_end];
    // Decode base64 and assert active content was stripped inside the payload as well!
    let mut decoded_bytes = Vec::new();
    let mut buf = 0u32;
    let mut bits = 0u8;
    for b in b64.bytes() {
        let val = match b {
            b'A'..=b'Z' => (b - b'A') as u32,
            b'a'..=b'z' => (b - b'a' + 26) as u32,
            b'0'..=b'9' => (b - b'0' + 52) as u32,
            b'+' => 62,
            b'/' => 63,
            b'=' => break,
            _ => continue,
        };
        buf = (buf << 6) | val;
        bits += 6;
        if bits >= 8 {
            bits -= 8;
            decoded_bytes.push(((buf >> bits) & 0xff) as u8);
        }
    }
    let decoded = String::from_utf8(decoded_bytes).expect("decoded SVG is valid UTF-8");
    assert!(
        decoded.contains("Safe Plot"),
        "safe SVG content must survive: {decoded}"
    );
    assert!(
        decoded.contains(r#"xmlns="http://www.w3.org/2000/svg""#),
        "embedded SVG must carry xmlns for <img> rendering"
    );
    for haystack in [&html, &decoded] {
        assert!(
            !haystack.contains("evil_payload"),
            "script must be stripped"
        );
        assert!(
            !haystack.contains("onload="),
            "onload event handler must be stripped"
        );
        assert!(
            !haystack.contains("onclick="),
            "onclick event handler must be stripped"
        );
        assert!(
            !haystack.contains("onerror="),
            "onerror event handler must be stripped"
        );
        assert!(
            !haystack.to_ascii_lowercase().contains("<foreignobject"),
            "foreignObject must be stripped"
        );
        assert!(
            !haystack.to_ascii_lowercase().contains("javascript:"),
            "javascript: URI must be neutralized"
        );
    }
}
