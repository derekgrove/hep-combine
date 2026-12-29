//! Linear yield uncertainties (J C J^T, the default of `diagnostics`) are not what Combine's
//! `--saveWithUncertainties` writes when the yields are not linear in the parameters over their uncertainties.
//! `fit_diagnostics` checks its linear errors against parameter draws and says so; `diagnostics.json` records
//! which mode made its numbers.
//!
//! The pattern is the one of a control-region fit: a fake-rate scale factor (`rateParam`) that the data fix only
//! in its product with a lepton-efficiency lnN nuisance. The two come out almost fully anti-correlated, the
//! first-order terms of the yield cancel, and what is left is second order.

use std::process::Command;

use hep_combine::datacard::parse;
use hep_combine::diagnostics::{
    fit_diagnostics_options, fit_diagnostics_profiled, BinYields, FitDiagnosticsOptions,
    LinearityCheck, ProfileDiagnosticsOptions, Yields, LINEARITY_BIN_TOLERANCE,
    LINEARITY_CHECK_DRAWS,
};
use hep_combine::model::Model;
use hep_combine::quiet;

/// Four bins of one fake-lepton background, 50% above its prediction, with a 30% efficiency nuisance and a free
/// scale factor: the data fix `sf_fake * 1.3^id_eff`, not the two factors.
const NONLINEAR_CARD: &str = "\
imax 4
jmax 1
kmax *
---------------
bin         a     b     c     d
observation 150   225   300   75
---------------
bin         a     a     b     b     c     c     d     d
process     sig   fake  sig   fake  sig   fake  sig   fake
process     0     1     0     1     0     1     0     1
rate        1     100   1     150   1     200   1     50
---------------
id_eff lnN  -     1.3   -     1.3   -     1.3   -     1.3
sf_fake rateParam * fake 1 [0.01,10]
";

/// The same backgrounds with 2% and 5% nuisances, no free scale factor and a signal the data measure to 15%
/// (so that no draw of `r` meets its lower bound): linear to a few parts in a thousand.
const LINEAR_CARD: &str = "\
imax 4
jmax 1
kmax *
---------------
bin         a     b     c     d
observation 183   207   244   68
---------------
bin         a     a     b     b     c     c     d     d
process     sig   fake  sig   fake  sig   fake  sig   fake
process     0     1     0     1     0     1     0     1
rate        80    100   60    150   40    200   20    50
---------------
lumi  lnN   1.02  1.02  1.02  1.02  1.02  1.02  1.02  1.02
norm  lnN   -     1.05  -     1.05  -     1.05  -     1.05
";

fn model_from_text(name: &str, text: &str) -> Model {
    let card = parse(name, text).expect("valid card");
    Model::new(&card, None).expect("valid model")
}

fn b_only(toys: usize) -> FitDiagnosticsOptions {
    FitDiagnosticsOptions {
        toys,
        skip_sb: true,
        ..FitDiagnosticsOptions::default()
    }
}

#[test]
fn linear_errors_of_an_anticorrelated_scale_factor_are_flagged() {
    let model = model_from_text("nonlinear.txt", NONLINEAR_CARD);
    let diag = fit_diagnostics_options(&model, &b_only(0), &quiet).expect("linear diagnostics");

    // the fit itself is the pattern described above
    let res = &diag.fit_b.result;
    let (i_id, i_sf) = (
        res.names
            .iter()
            .position(|n| n == "id_eff")
            .expect("id_eff"),
        res.names
            .iter()
            .position(|n| n == "sf_fake")
            .expect("sf_fake"),
    );
    let corr = res.covariance[(i_id, i_sf)] / (res.errors[i_id] * res.errors[i_sf]);
    assert!(
        corr < -0.95,
        "id_eff and sf_fake must be almost fully anti-correlated: {corr}"
    );
    assert!(
        res.errors[i_sf] / res.values[i_sf] > 0.2,
        "sf_fake is known to tens of percent only"
    );

    let check = diag
        .linearity_b
        .as_ref()
        .expect("linear mode runs the check");
    assert!(!check.adequate, "{}", check.summary());
    assert_eq!(check.draws, LINEARITY_CHECK_DRAWS);
    assert_eq!(check.n_bins, 4);
    assert_eq!(check.n_bins_over, 4, "{}", check.summary());
    // the draws give a wider error than the linear propagation, in every bin
    assert!(check.median_rel_diff > 0.25, "{}", check.summary());
    assert!(check.worst_rel_diff > check.median_rel_diff - 1e-12);
    let warning = res
        .warnings
        .iter()
        .find(|w| w.contains("yield uncertainties are linear"))
        .expect("the fit carries the warning");
    assert!(
        warning.contains("--toys 2000") && warning.contains("--saveWithUncertainties"),
        "{warning}"
    );
    assert!(diag.linearity_s.is_none(), "no S+B fit was made");

    // diagnostics.json says how the numbers were made, and carries the warning with the fit
    let json = diag.to_json();
    assert_eq!(json["yield_uncertainty"]["method"], "linear");
    assert_eq!(json["yield_uncertainty"]["toys"], 0);
    assert_eq!(
        json["yield_uncertainty"]["linearity_check"]["fit_b"]["adequate"],
        false
    );
    assert_eq!(
        json["yield_uncertainty"]["linearity_check"]["fit_b"]["n_bins_over"],
        4
    );
    assert!(json["fit_b"]["warnings"]
        .as_array()
        .expect("warnings")
        .iter()
        .any(|w| w
            .as_str()
            .is_some_and(|s| s.contains("yield uncertainties are linear"))));

    // --toys: the errors are the draws', nothing to check, nothing to warn about; and with the check's own
    // number of draws and seed they are exactly the errors the check compared the linear ones with
    let toys = fit_diagnostics_options(&model, &b_only(LINEARITY_CHECK_DRAWS), &quiet)
        .expect("toy diagnostics");
    assert!(toys.linearity_b.is_none());
    assert!(!toys
        .fit_b
        .result
        .warnings
        .iter()
        .any(|w| w.contains("yield uncertainties are linear")));
    let toys_json = toys.to_json();
    assert_eq!(toys_json["yield_uncertainty"]["method"], "toys");
    assert_eq!(
        toys_json["yield_uncertainty"]["toys"],
        LINEARITY_CHECK_DRAWS
    );
    assert_eq!(toys_json["yield_uncertainty"]["seed"], 1);
    let recomputed = LinearityCheck::compare(
        &diag.bins,
        &diag.fit_b.yields,
        &toys.fit_b.yields,
        LINEARITY_CHECK_DRAWS,
    )
    .expect("comparable bins");
    assert_eq!(&recomputed, check);
    for (lin, toy) in diag.fit_b.yields.bins.iter().zip(&toys.fit_b.yields.bins) {
        assert_eq!(
            lin.total[0], toy.total[0],
            "the central yields do not depend on the mode"
        );
        assert!(toy.total[1] > (1.0 + LINEARITY_BIN_TOLERANCE) * lin.total[1]);
    }

    // the draw-based error is the RMS about the fitted yield, as in FitDiagnostics::getNormalizations
    // (sqrt(sum (y_draw - y_fit)^2 / N), no mean subtracted): for y = 100 sf 1.3^theta with jointly Gaussian
    // (sf, theta) that is exact, 2.2 times the linear error here and 12% above the spread about the mean
    let many = fit_diagnostics_options(&model, &b_only(40_000), &quiet).expect("toy diagnostics");
    let (a, s0, t0) = (1.3_f64.ln(), res.values[i_sf], res.values[i_id]);
    let (var_s, var_t, c) = (
        res.covariance[(i_sf, i_sf)],
        res.covariance[(i_id, i_id)],
        res.covariance[(i_id, i_sf)],
    );
    let m1 = (a * t0 + 0.5 * a * a * var_t).exp() * (s0 + a * c);
    let m2 = (2.0 * a * t0 + 2.0 * a * a * var_t).exp() * ((s0 + 2.0 * a * c).powi(2) + var_s);
    let y0 = s0 * (a * t0).exp();
    let about_central = 100.0 * (m2 - 2.0 * y0 * m1 + y0 * y0).sqrt();
    let about_mean = 100.0 * (m2 - m1 * m1).sqrt();
    assert!(
        about_central > 1.1 * about_mean
            && about_central > 2.0 * diag.fit_b.yields.bins[0].total[1]
    );
    let got = many.fit_b.yields.bins[0].total[1];
    assert!(
        (got / about_central - 1.0).abs() < 0.04,
        "40000 draws give {got}, the RMS about the fitted yield is {about_central} (about the mean: {about_mean})"
    );

    // the check can be switched off: no warning, no record
    let unchecked = fit_diagnostics_profiled(
        &model,
        &ProfileDiagnosticsOptions {
            base: b_only(0),
            linearity_check: false,
            ..ProfileDiagnosticsOptions::default()
        },
        &quiet,
    )
    .expect("unchecked diagnostics");
    assert!(unchecked.linearity_b.is_none());
    assert!(!unchecked
        .fit_b
        .result
        .warnings
        .iter()
        .any(|w| w.contains("yield uncertainties are linear")));
    assert_eq!(
        unchecked.fit_b.yields, diag.fit_b.yields,
        "the check does not change the yields"
    );
}

#[test]
fn linear_errors_of_a_linear_model_pass_with_and_without_mc_statistics() {
    let linear_no_bb = model_from_text("linear.txt", LINEAR_CARD);
    let bb_card = parse(
        "linear_bb.txt",
        &format!("shapes * * hists.root $CHANNEL/$PROCESS\n{LINEAR_CARD}* autoMCStats 0 1 1\n"),
    )
    .expect("valid bb card");
    let mc: Vec<(f64, f64)> = bb_card.rates.iter().map(|&r| (r, r * 0.10)).collect();
    let linear_with_bb = Model::new(&bb_card, Some(&mc)).expect("valid bb model");
    assert!(
        linear_with_bb.bb.iter().all(|&b| b),
        "expected active BB-lite bins"
    );
    for (name, model) in [
        ("linear.txt", linear_no_bb),
        ("linear_bb.txt", linear_with_bb),
    ] {
        let diag = fit_diagnostics_options(&model, &FitDiagnosticsOptions::default(), &quiet)
            .expect("diagnostics");
        for (which, check) in [("fit_b", &diag.linearity_b), ("fit_s", &diag.linearity_s)] {
            let check = check
                .as_ref()
                .unwrap_or_else(|| panic!("{name}: {which} is checked"));
            assert!(check.adequate, "{name} {which}: {}", check.summary());
            assert_eq!(check.n_bins_over, 0);
            assert!(
                check.median_abs_rel_diff < 0.04,
                "{name} {which}: {}",
                check.summary()
            );
        }
        let fit_s = diag.fit_s.as_ref().expect("S+B fit");
        for res in [&diag.fit_b.result, &fit_s.result] {
            assert!(
                !res.warnings
                    .iter()
                    .any(|w| w.contains("yield uncertainties are linear")),
                "{name}: {:?}",
                res.warnings
            );
        }
        assert_eq!(
            diag.to_json()["yield_uncertainty"]["linearity_check"]["fit_s"]["adequate"],
            true
        );
    }
}

#[test]
fn cli_records_the_mode_and_warns() {
    let bin = env!("CARGO_BIN_EXE_hep-combine");
    let dir = std::env::temp_dir().join(format!("hep_combine_linear_guard_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let card = dir.join("nonlinear.txt");
    std::fs::write(&card, NONLINEAR_CARD).unwrap();

    let run = |tag: &str, extra: &[&str]| -> (serde_json::Value, String, String) {
        let out = dir.join(tag);
        let mut args = vec![
            "diagnostics".to_string(),
            card.to_str().unwrap().to_string(),
            "--out".to_string(),
            out.to_str().unwrap().to_string(),
            "--skip-sb".to_string(),
            "--no-plots".to_string(),
        ];
        args.extend(extra.iter().map(|s| s.to_string()));
        let st = Command::new(bin)
            .args(&args)
            .output()
            .expect("run hep-combine");
        assert!(
            st.status.success(),
            "{tag}: {}",
            String::from_utf8_lossy(&st.stderr)
        );
        let text = std::fs::read_to_string(out.join("diagnostics.json")).expect("diagnostics.json");
        (
            serde_json::from_str(&text).expect("valid JSON"),
            String::from_utf8_lossy(&st.stdout).into_owned(),
            String::from_utf8_lossy(&st.stderr).into_owned(),
        )
    };
    let has_warning = |json: &serde_json::Value| {
        json["fit_b"]["warnings"]
            .as_array()
            .expect("warnings")
            .iter()
            .any(|w| {
                w.as_str()
                    .is_some_and(|s| s.contains("yield uncertainties are linear"))
            })
    };

    let (linear, stdout, stderr) = run("linear", &[]);
    assert_eq!(linear["yield_uncertainty"]["method"], "linear");
    assert!(has_warning(&linear));
    assert!(
        stdout.contains("yield uncertainties: linear propagation"),
        "{stdout}"
    );
    assert!(
        stderr.contains("warning: fit_b: yield uncertainties are linear"),
        "{stderr}"
    );

    let (toys, stdout, stderr) = run("toys", &["--toys", "500", "--seed", "7"]);
    assert_eq!(toys["yield_uncertainty"]["method"], "toys");
    assert_eq!(toys["yield_uncertainty"]["toys"], 500);
    assert_eq!(toys["yield_uncertainty"]["seed"], 7);
    assert!(!has_warning(&toys));
    assert!(
        stdout.contains("yield uncertainties: 500 parameter draws (seed 7)"),
        "{stdout}"
    );
    assert!(
        !stderr.contains("yield uncertainties are linear"),
        "{stderr}"
    );
    let err = |json: &serde_json::Value| {
        json["fit_b"]["bins"]["a"]["total_background"][1]
            .as_f64()
            .unwrap()
    };
    assert!(
        err(&toys) > 1.2 * err(&linear),
        "toys {} vs linear {}",
        err(&toys),
        err(&linear)
    );

    let (unchecked, _, stderr) = run("unchecked", &["--no-linearity-check"]);
    assert_eq!(unchecked["yield_uncertainty"]["method"], "linear");
    assert!(!has_warning(&unchecked));
    assert!(
        !stderr.contains("yield uncertainties are linear"),
        "{stderr}"
    );
    assert_eq!(err(&unchecked), err(&linear));

    // Exact ku_susy.diagnostics.parse schema check across all modes (no null/NaN numbers)
    for key in [
        "draws",
        "n_bins",
        "median_rel_diff",
        "median_abs_rel_diff",
        "worst_rel_diff",
        "worst_bin",
        "n_bins_over",
        "adequate",
    ] {
        assert!(
            !linear["yield_uncertainty"]["linearity_check"]["fit_b"][key].is_null(),
            "missing/null key {key}"
        );
    }
    assert_eq!(
        toys["yield_uncertainty"]["linearity_check"]
            .as_object()
            .expect("object")
            .len(),
        0
    );
    assert_eq!(
        unchecked["yield_uncertainty"]["linearity_check"]
            .as_object()
            .expect("object")
            .len(),
        0
    );

    // `combine -M FitDiagnostics` without `--saveWithUncertainties` writes no shape uncertainties
    // and must not emit the native `--toys 2000` linearity warning on stderr.
    let combine_dir = dir.join("combine_cli");
    std::fs::create_dir_all(&combine_dir).unwrap();
    let st = Command::new(bin)
        .current_dir(&combine_dir)
        .args([
            "combine",
            "-M",
            "FitDiagnostics",
            card.to_str().unwrap(),
            "--skipSBFit",
        ])
        .output()
        .expect("run combine -M FitDiagnostics");
    let c_stderr = String::from_utf8_lossy(&st.stderr);
    assert!(
        st.status.success(),
        "combine FitDiagnostics failed: {c_stderr}"
    );
    assert!(
        !c_stderr.contains("yield uncertainties are linear"),
        "combine CLI without --saveWithUncertainties must not emit native linear warning: {c_stderr}"
    );

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn automcstats_active_bb_lite_and_robust_hesse_match_full_toys_bit_for_bit() {
    // Give every bin non-zero MC statistical relative error via `Model::new(&card, Some(&mc))`
    // so per-bin BB-lite parameters are genuinely active (profiling + cond_var + slope propagation).
    for (name, card_src, expect_adequate, robust) in [
        ("linear_real_bb.txt", LINEAR_CARD, true, false),
        ("linear_real_bb_rh.txt", LINEAR_CARD, true, true),
        ("nonlinear_real_bb_rh.txt", NONLINEAR_CARD, false, true),
    ] {
        let card_with_shapes =
            format!("shapes * * hists.root $CHANNEL/$PROCESS\n{card_src}* autoMCStats 0 1 1\n");
        let card = parse(name, &card_with_shapes).expect("valid card");
        let mc: Vec<(f64, f64)> = card.rates.iter().map(|&r| (r, r * 0.15)).collect();
        let model = Model::new(&card, Some(&mc)).expect("valid model");
        assert!(
            model.bb.iter().all(|&b| b),
            "{name}: expected active BB-lite bins"
        );
        let lin_opts = FitDiagnosticsOptions {
            toys: 0,
            skip_sb: true,
            robust_hesse: robust,
            ..FitDiagnosticsOptions::default()
        };
        let toy_opts = FitDiagnosticsOptions {
            toys: LINEARITY_CHECK_DRAWS,
            skip_sb: true,
            robust_hesse: robust,
            ..FitDiagnosticsOptions::default()
        };
        let diag = fit_diagnostics_options(&model, &lin_opts, &quiet).expect("linear diag");
        let toys = fit_diagnostics_options(&model, &toy_opts, &quiet).expect("toy diag");
        let check = diag
            .linearity_b
            .as_ref()
            .unwrap_or_else(|| panic!("{name}: expected linearity check"));
        assert_eq!(
            check.adequate,
            expect_adequate,
            "{name}: {}",
            check.summary()
        );
        assert_eq!(check.n_bins, 4);
        // The internal `bin_totals_only` fast path must match full `yields_detailed` toys bit-for-bit.
        let recomputed = LinearityCheck::compare(
            &diag.bins,
            &diag.fit_b.yields,
            &toys.fit_b.yields,
            LINEARITY_CHECK_DRAWS,
        )
        .expect("recomputed check");
        assert_eq!(
            &recomputed, check,
            "{name}: fast path must match full toys bit-for-bit"
        );
    }
}

#[test]
fn pinned_zero_automcstats_bin_does_not_explode_linearity_check() {
    // Bin `z` has data = 0 with T_j^2 > V_j so GaussianBbLite pins mu_z = V_z + T_z x_z = 0
    // (leaving ~1e-16 roundoff in total yield and linear error). The check must skip `z`
    // cleanly rather than dividing a second-order toy term by ~1e-16.
    let card_src = "\
imax 4
jmax 1
kmax *
shapes * * hists.root $CHANNEL/$PROCESS
---------------
bin         a     b     c     z
observation 100   150   200   0
---------------
bin         a     a     b     b     c     c     z     z
process     sig   fake  sig   fake  sig   fake  sig   fake
process     0     1     0     1     0     1     0     1
rate        1     100   1     150   1     200   0     1.73
---------------
lumi  lnN   1.02  1.02  1.02  1.02  1.02  1.02  -     1.05
norm  lnN   -     1.04  -     1.04  -     1.04  -     1.04
* autoMCStats 0 1 1
";
    let card = parse("pinned_zero.txt", card_src).expect("valid card");
    let mc: Vec<(f64, f64)> = card
        .rates
        .iter()
        .enumerate()
        .map(|(i, &r)| (r, r * if i >= 6 { 0.83 } else { 0.10 }))
        .collect();
    let model = Model::new(&card, Some(&mc)).expect("valid model");
    assert!(
        model.bb.iter().all(|&b| b),
        "all 4 bins must have active BB-lite"
    );
    let diag = fit_diagnostics_options(&model, &b_only(0), &quiet).expect("diagnostics");
    let check = diag
        .linearity_b
        .as_ref()
        .expect("non-zero bins still checked");
    assert_eq!(
        check.n_bins,
        3,
        "pinned-zero bin z must be excluded: {}",
        check.summary()
    );
    assert!(
        check.adequate,
        "pinned-zero bin must not cause false failure: {}",
        check.summary()
    );
    assert_ne!(check.worst_bin, "z");
}

#[test]
fn edge_cases_bound_parameter_singular_covariance_and_empty_fit() {
    // 1. Parameter held at active lower bound (error = 0 / removed from Hessian)
    let bound_card = "\
imax 3
jmax 1
kmax *
---------------
bin         a     b     c
observation 10    15    20
---------------
bin         a     a     b     b     c     c
process     sig   bkg   sig   bkg   sig   bkg
process     0     1     0     1     0     1
rate        1     100   1     150   1     200
---------------
lumi  lnN   1.02  1.02  1.02  1.02  1.02  1.02
sf    rateParam * bkg 1 [0.5,10]
";
    let bound_model = model_from_text("bound.txt", bound_card);
    for robust in [false, true] {
        let diag = fit_diagnostics_options(
            &bound_model,
            &FitDiagnosticsOptions {
                toys: 0,
                skip_sb: true,
                robust_hesse: robust,
                ..FitDiagnosticsOptions::default()
            },
            &quiet,
        )
        .expect("bound-held diagnostics");
        assert!(diag.fit_b.result.at_bound.iter().any(|n| n == "sf"));
        let check = diag
            .linearity_b
            .as_ref()
            .expect("remaining free nuisance still checked");
        assert!(check.adequate, "robust={robust}: {}", check.summary());
    }

    // 2. Singular / collinear covariance (two identical rateParams on the same process)
    let singular_card = "\
imax 2
jmax 1
kmax *
---------------
bin         a     b
observation 100   150
---------------
bin         a     a     b     b
process     sig   bkg   sig   bkg
process     0     1     0     1
rate        1     100   1     150
---------------
sf1 rateParam * bkg 1 [0.1,10]
sf2 rateParam * bkg 1 [0.1,10]
";
    let singular_model = model_from_text("singular.txt", singular_card);
    let sing_diag = fit_diagnostics_options(&singular_model, &b_only(0), &quiet)
        .expect("singular linear diagnostics returns NaN errors");
    assert!(!sing_diag.fit_b.covariance_valid());
    assert!(
        sing_diag.linearity_b.is_none(),
        "linearity check must be skipped when covariance is invalid"
    );
    assert!(
        !sing_diag
            .fit_b
            .result
            .warnings
            .iter()
            .any(|w| w.contains("yield uncertainties are linear")),
        "singular fit must not emit a spurious linear-propagation warning"
    );

    // 3. Empty B-only fit (no nuisances, only r which is fixed to 0 in fit_b)
    let empty_card = "\
imax 2
jmax 1
kmax 0
---------------
bin         a     b
observation 100   150
---------------
bin         a     a     b     b
process     sig   bkg   sig   bkg
process     0     1     0     1
rate        10    100   10    150
";
    let empty_model = model_from_text("empty.txt", empty_card);
    let empty_diag =
        fit_diagnostics_options(&empty_model, &b_only(0), &quiet).expect("empty B-only diag");
    assert!(empty_diag.linearity_b.is_none());
    let ej = empty_diag.to_json();
    assert_eq!(ej["yield_uncertainty"]["method"], "linear");
    assert_eq!(
        ej["yield_uncertainty"]["linearity_check"]
            .as_object()
            .unwrap()
            .len(),
        0
    );
}

#[test]
fn linearity_check_compare_handles_zero_diff_roundoff_and_non_finite_draws() {
    let mk_yields = |totals: &[[f64; 2]]| Yields {
        cells: Vec::new(),
        bins: totals
            .iter()
            .map(|&t| BinYields {
                processes: Vec::new(),
                total_background: t,
                total_signal: [0.0, 0.0],
                total: t,
            })
            .collect(),
        total_covariance: Vec::new(),
    };
    let bins: Vec<String> = ["a", "b", "c"].iter().map(|s| (*s).to_string()).collect();

    // 1. Exact zero difference across all bins: worst_bin must still be a real bin name, not ""
    let y_same = mk_yields(&[[100.0, 5.0], [200.0, 10.0], [50.0, 2.5]]);
    let same = LinearityCheck::compare(&bins, &y_same, &y_same, 1000).expect("comparable");
    assert!(same.adequate);
    assert_eq!(same.worst_rel_diff, 0.0);
    assert_eq!(same.worst_bin, "a");

    // 2. Roundoff-zero pinned bin + exact-zero-error bin skipped cleanly
    let y_lin = mk_yields(&[[100.0, 5.0], [2e-16, 1e-16], [50.0, 1e-15]]);
    let y_toy = mk_yields(&[[100.0, 5.02], [2e-16, 0.05], [50.0, 0.05]]);
    let skipped = LinearityCheck::compare(&bins, &y_lin, &y_toy, 1000).expect("bin a comparable");
    assert_eq!(skipped.n_bins, 1);
    assert!(skipped.adequate);
    assert_eq!(skipped.worst_bin, "a");

    // 3. Non-finite drawn error (e.g. extreme lnN overflow) in one bin must fail `adequate`,
    // count in `n_bins` / `n_bins_over`, and keep all JSON fields finite (never null).
    let y_lin3 = mk_yields(&[[100.0, 5.0], [200.0, 10.0], [50.0, 2.5]]);
    let y_inf1 = mk_yields(&[[100.0, 5.0], [200.0, f64::INFINITY], [50.0, 2.5]]);
    let partial = LinearityCheck::compare(&bins, &y_lin3, &y_inf1, 1000).expect("2 finite + 1 inf");
    assert!(!partial.adequate);
    assert_eq!(partial.n_bins, 3);
    assert_eq!(partial.n_bins_over, 1);
    assert!(partial.median_rel_diff.is_finite());
    assert!(partial.median_abs_rel_diff.is_finite());
    assert!(partial.worst_rel_diff.is_finite());

    // 4. All comparable bins non-finite -> returns None (no non-finite JSON values)
    let y_inf_all = mk_yields(&[
        [100.0, f64::INFINITY],
        [200.0, f64::NAN],
        [50.0, f64::INFINITY],
    ]);
    assert!(LinearityCheck::compare(&bins, &y_lin3, &y_inf_all, 1000).is_none());
}
