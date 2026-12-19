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
    fit_diagnostics_options, fit_diagnostics_profiled, FitDiagnosticsOptions, LinearityCheck,
    ProfileDiagnosticsOptions, LINEARITY_BIN_TOLERANCE, LINEARITY_CHECK_DRAWS,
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
        res.names.iter().position(|n| n == "id_eff").expect("id_eff"),
        res.names.iter().position(|n| n == "sf_fake").expect("sf_fake"),
    );
    let corr = res.covariance[(i_id, i_sf)] / (res.errors[i_id] * res.errors[i_sf]);
    assert!(corr < -0.95, "id_eff and sf_fake must be almost fully anti-correlated: {corr}");
    assert!(res.errors[i_sf] / res.values[i_sf] > 0.2, "sf_fake is known to tens of percent only");

    let check = diag.linearity_b.as_ref().expect("linear mode runs the check");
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
    assert!(warning.contains("--toys 2000") && warning.contains("--saveWithUncertainties"), "{warning}");
    assert!(diag.linearity_s.is_none(), "no S+B fit was made");

    // diagnostics.json says how the numbers were made, and carries the warning with the fit
    let json = diag.to_json();
    assert_eq!(json["yield_uncertainty"]["method"], "linear");
    assert_eq!(json["yield_uncertainty"]["toys"], 0);
    assert_eq!(json["yield_uncertainty"]["linearity_check"]["fit_b"]["adequate"], false);
    assert_eq!(json["yield_uncertainty"]["linearity_check"]["fit_b"]["n_bins_over"], 4);
    assert!(json["fit_b"]["warnings"]
        .as_array()
        .expect("warnings")
        .iter()
        .any(|w| w.as_str().is_some_and(|s| s.contains("yield uncertainties are linear"))));

    // --toys: the errors are the draws', nothing to check, nothing to warn about; and with the check's own
    // number of draws and seed they are exactly the errors the check compared the linear ones with
    let toys = fit_diagnostics_options(&model, &b_only(LINEARITY_CHECK_DRAWS), &quiet).expect("toy diagnostics");
    assert!(toys.linearity_b.is_none());
    assert!(!toys.fit_b.result.warnings.iter().any(|w| w.contains("yield uncertainties are linear")));
    let toys_json = toys.to_json();
    assert_eq!(toys_json["yield_uncertainty"]["method"], "toys");
    assert_eq!(toys_json["yield_uncertainty"]["toys"], LINEARITY_CHECK_DRAWS);
    assert_eq!(toys_json["yield_uncertainty"]["seed"], 1);
    let recomputed = LinearityCheck::compare(&diag.bins, &diag.fit_b.yields, &toys.fit_b.yields, LINEARITY_CHECK_DRAWS)
        .expect("comparable bins");
    assert_eq!(&recomputed, check);
    for (lin, toy) in diag.fit_b.yields.bins.iter().zip(&toys.fit_b.yields.bins) {
        assert_eq!(lin.total[0], toy.total[0], "the central yields do not depend on the mode");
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
    assert!(about_central > 1.1 * about_mean && about_central > 2.0 * diag.fit_b.yields.bins[0].total[1]);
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
    assert!(!unchecked.fit_b.result.warnings.iter().any(|w| w.contains("yield uncertainties are linear")));
    assert_eq!(unchecked.fit_b.yields, diag.fit_b.yields, "the check does not change the yields");
}

#[test]
fn linear_errors_of_a_linear_model_pass_with_and_without_mc_statistics() {
    for (name, card) in [
        ("linear.txt", LINEAR_CARD.to_string()),
        ("linear_bb.txt", format!("{LINEAR_CARD}* autoMCStats 0 0 1\n")),
    ] {
        let model = model_from_text(name, &card);
        let diag = fit_diagnostics_options(
            &model,
            &FitDiagnosticsOptions::default(),
            &quiet,
        )
        .expect("diagnostics");
        for (which, check) in [("fit_b", &diag.linearity_b), ("fit_s", &diag.linearity_s)] {
            let check = check.as_ref().unwrap_or_else(|| panic!("{name}: {which} is checked"));
            assert!(check.adequate, "{name} {which}: {}", check.summary());
            assert_eq!(check.n_bins_over, 0);
            assert!(check.median_abs_rel_diff < 0.04, "{name} {which}: {}", check.summary());
        }
        let fit_s = diag.fit_s.as_ref().expect("S+B fit");
        for res in [&diag.fit_b.result, &fit_s.result] {
            assert!(
                !res.warnings.iter().any(|w| w.contains("yield uncertainties are linear")),
                "{name}: {:?}",
                res.warnings
            );
        }
        assert_eq!(diag.to_json()["yield_uncertainty"]["linearity_check"]["fit_s"]["adequate"], true);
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
        let st = Command::new(bin).args(&args).output().expect("run hep-combine");
        assert!(st.status.success(), "{tag}: {}", String::from_utf8_lossy(&st.stderr));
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
            .any(|w| w.as_str().is_some_and(|s| s.contains("yield uncertainties are linear")))
    };

    let (linear, stdout, stderr) = run("linear", &[]);
    assert_eq!(linear["yield_uncertainty"]["method"], "linear");
    assert!(has_warning(&linear));
    assert!(stdout.contains("yield uncertainties: linear propagation"), "{stdout}");
    assert!(stderr.contains("warning: fit_b: yield uncertainties are linear"), "{stderr}");

    let (toys, stdout, stderr) = run("toys", &["--toys", "500", "--seed", "7"]);
    assert_eq!(toys["yield_uncertainty"]["method"], "toys");
    assert_eq!(toys["yield_uncertainty"]["toys"], 500);
    assert_eq!(toys["yield_uncertainty"]["seed"], 7);
    assert!(!has_warning(&toys));
    assert!(stdout.contains("yield uncertainties: 500 parameter draws (seed 7)"), "{stdout}");
    assert!(!stderr.contains("yield uncertainties are linear"), "{stderr}");
    let err = |json: &serde_json::Value| json["fit_b"]["bins"]["a"]["total_background"][1].as_f64().unwrap();
    assert!(err(&toys) > 1.2 * err(&linear), "toys {} vs linear {}", err(&toys), err(&linear));

    let (unchecked, _, stderr) = run("unchecked", &["--no-linearity-check"]);
    assert_eq!(unchecked["yield_uncertainty"]["method"], "linear");
    assert!(!has_warning(&unchecked));
    assert!(!stderr.contains("yield uncertainties are linear"), "{stderr}");
    assert_eq!(err(&unchecked), err(&linear));

    let _ = std::fs::remove_dir_all(&dir);
}
