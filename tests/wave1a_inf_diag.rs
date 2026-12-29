//! Wave 1A regression tests for Inference Diagnostics, PostFitShapes, and Z-Score fixes:
//! - INF-01 & ARCH-05: non-PD Hessian / non-finite covariance never turns into 0.0 yield errors
//! - INF-02: `garwood` / `try_garwood` / `data_error` / `fit_diagnostics` / `prepost_csv` / `zscores`
//!   guard negative & non-finite observations without panicking
//! - INF-08: exact `McStatModel::GammaBbLite` yield propagation & Schur freeze conditioning
//! - INF-09: unified `background_only_fixed` helper across `diagnostics` and `postfit_shapes`
//! - INF-12: default 68% asymmetric profile-likelihood interval for primary POI without `--do95`
//! - INF-13: `zscores(..., "fit_s")` uses `total` (S+B) for `sat_chi2` and guards `exp <= 0`
//! - INF-16: no `.expect()` / `.unwrap()` panics in `diagnostics`, `postfit_shapes`, `zscore`

use std::process::Command;
use std::sync::Mutex;

use hep_combine::datacard::parse;
use hep_combine::diagnostics::{
    background_only_fixed, data_error, fit_diagnostics, fit_diagnostics_options, full_covariance,
    garwood, prepost_csv, profile_poi_interval, try_data_error, try_garwood, yields,
    FitDiagnosticsOptions, DELTA_NLL_68,
};
use hep_combine::fit::fit;
use hep_combine::model::{McStatModel, Model};
use hep_combine::physics_model::{apply_physics_model, PhysicsModelSpec};
use hep_combine::postfit_shapes::{
    compute_postfit_shapes, compute_postfit_shapes_from_fits, condition_covariance_and_point,
    schur_complement, PostFitShapesOptions,
};
use hep_combine::quiet;
use hep_combine::zscore::{bin_z, zscores, GofSummary};
use nalgebra::DMatrix;
use serde_json::json;

/// Exact reproducer card from `repro/inference-aux/degen.txt` (INF-01).
const DEGEN_CARD: &str = "\
imax 2
jmax 1
kmax *
---------------
bin         a    b
observation 100  210
---------------
bin         a    a    b    b
process     sig  bkg  sig  bkg
process     0    1    0    1
rate        10   90   5    200
---------------
lumi  lnN   1.02 1.02 1.02 1.02
bnorm lnN   -    1.10 -    1.10
k1 rateParam * bkg 1 [0,5]
k2 rateParam * bkg 1 [0,5]
";

/// Exact reproducer card from `repro/inference-aux/negobs.txt` (INF-02).
const NEGOBS_CARD: &str = "\
imax 2
jmax 1
kmax *
---------------
bin         a    b
observation -2   210
---------------
bin         a    a    b    b
process     sig  bkg  sig  bkg
process     0    1    0    1
rate        10   90   5    200
---------------
lumi  lnN   1.02 1.02 1.02 1.02
bnorm lnN   -    1.10 -    1.10
";

fn model_from_text(name: &str, text: &str) -> Model {
    let card = parse(name, text).expect("valid card");
    Model::new(&card, None).expect("valid model")
}

fn build_bb_model(
    n_obs: &[f64],
    sig_rates: &[f64],
    bkg_rates: &[f64],
    sig_rel_err: &[f64],
    bkg_rel_err: &[f64],
    lnn_bkg: f64,
    mode: McStatModel,
) -> Model {
    let nb = n_obs.len();
    let mut card_txt = format!("imax {nb}\njmax 1\nkmax 1\n");
    card_txt.push_str("bin");
    for j in 0..nb {
        card_txt.push_str(&format!(" b{j}"));
    }
    card_txt.push_str("\nobservation");
    for &n in n_obs {
        card_txt.push_str(&format!(" {n}"));
    }
    card_txt.push_str("\nbin");
    for j in 0..nb {
        card_txt.push_str(&format!(" b{j} b{j}"));
    }
    card_txt.push_str("\nprocess");
    for _ in 0..nb {
        card_txt.push_str(" sig bkg");
    }
    card_txt.push_str("\nprocess");
    for _ in 0..nb {
        card_txt.push_str(" 0 1");
    }
    card_txt.push_str("\nrate");
    for j in 0..nb {
        card_txt.push_str(&format!(" {} {}", sig_rates[j], bkg_rates[j]));
    }
    card_txt.push_str("\nbkg_syst lnN");
    for _ in 0..nb {
        card_txt.push_str(&format!(" - {lnn_bkg}"));
    }
    card_txt.push('\n');

    let card = parse("bb_test.txt", &card_txt).expect("valid card");
    let mut model = Model::new(&card, None).expect("valid model");
    model.bb = vec![true; nb];
    model.structure_mut().rel_err = vec![0.0; 2 * nb];
    for j in 0..nb {
        model.structure_mut().rel_err[2 * j] = sig_rel_err[j];
        model.structure_mut().rel_err[2 * j + 1] = bkg_rel_err[j];
    }
    model.with_mc_stat_model(mode)
}

// ============================================================================
// 1. INF-01 & ARCH-05: Non-PD Hessian / non-finite covariance never gives 0.0
// ============================================================================

#[test]
fn inf01_degen_card_refuses_zero_errors_in_diagnostics_and_postfit_shapes() {
    let model = model_from_text("degen.txt", DEGEN_CARD);

    // EXT-16 invariant: fit() must still reject the degenerate non-PD Hessian with NaN covariance.
    let fb = fit(&model, &[("r".into(), 0.0)], None, &quiet).expect("fit returns FitResult");
    assert!(!fb.converged, "degen fit_b must not claim converged=true");
    assert!(
        fb.message.contains("Hessian not positive definite"),
        "expected non-PD Hessian message, got: {}",
        fb.message
    );
    assert!(
        fb.covariance.iter().all(|v| v.is_nan()),
        "expected NaN covariance for degenerate Hessian"
    );
    let full_cov = full_covariance(&model, &fb);
    assert!(
        full_cov.iter().any(|v| v.is_nan()),
        "full_covariance must preserve NaN entries from non-PD Hessian"
    );

    // Linear diagnostics MUST surface converged=false, covariance_valid()=false, explicit non-PD
    // warning (logged and in JSON), and NaN yield uncertainties (NEVER silently clamping NaN to 0.0!),
    // and prepost_csv / zscores MUST reject it.
    let diag_logs = Mutex::new(Vec::<String>::new());
    let lin_diag = fit_diagnostics_options(&model, &FitDiagnosticsOptions::default(), &|s| {
        diag_logs.lock().unwrap().push(s.to_string())
    })
    .expect(
        "linear fit_diagnostics_options returns Diagnostics carrying converged=false + NaN errors",
    );
    assert!(!lin_diag.fit_b.result.converged);
    assert!(!lin_diag.fit_b.covariance_valid());
    assert!(
        diag_logs
            .lock()
            .unwrap()
            .iter()
            .any(|l| l.contains("WARNING:")
                && l.contains("NaN")
                && l.contains("positive definite")),
        "missing non-PD warning in fit_diagnostics log"
    );
    let diag_json = lin_diag.to_json();
    assert_eq!(diag_json["fit_b"]["converged"], json!(false));
    assert!(
        diag_json["fit_b"]["warnings"]
            .as_array()
            .unwrap()
            .iter()
            .any(|w| w
                .as_str()
                .is_some_and(|s| s.contains("NaN") && s.contains("positive definite"))),
        "missing non-PD warning in diagnostics.json: {}",
        diag_json["fit_b"]["warnings"]
    );
    assert!(
        diag_json["fit_b"]["bins"]["a"]["total"][1].is_null(),
        "diagnostics.json must serialize NaN error as null, NEVER 0.0: {}",
        diag_json["fit_b"]["bins"]["a"]["total"]
    );
    for b in &lin_diag.fit_b.yields.bins {
        assert!(
            b.total_background[1].is_nan(),
            "fit_b total_background err must be NaN, never 0.0: {:?}",
            b.total_background
        );
        assert!(
            b.total[1].is_nan(),
            "fit_b total err must be NaN, never 0.0: {:?}",
            b.total
        );
        for (p, y) in &b.processes {
            assert!(
                y[1].is_nan(),
                "fit_b process '{p}' err must be NaN, never 0.0: {:?}",
                y
            );
        }
    }
    assert!(
        lin_diag
            .fit_b
            .yields
            .total_covariance
            .iter()
            .flatten()
            .all(|v| v.is_nan()),
        "fit_b total_covariance must be NaN on non-PD Hessian"
    );
    let tmp_csv = std::env::temp_dir().join(format!(
        "hep_combine_wave1a_degen_csv_{}.csv",
        std::process::id()
    ));
    let csv_err = prepost_csv(&lin_diag, &tmp_csv, "fit_b")
        .expect_err("prepost_csv must refuse non-finite post-fit uncertainties");
    assert!(
        csv_err.contains("positive definite") || csv_err.contains("non-finite"),
        "unexpected prepost_csv error: {csv_err}"
    );
    assert!(
        !tmp_csv.exists(),
        "prepost_csv must not write file on error"
    );
    assert!(
        zscores(&lin_diag, "fit_b").is_err(),
        "zscores must refuse non-finite post-fit uncertainties"
    );

    // Toy diagnostics MUST fail immediately (cannot draw from non-PD covariance, never empty `free`).
    let err_toys = fit_diagnostics_options(
        &model,
        &FitDiagnosticsOptions {
            toys: 100,
            ..FitDiagnosticsOptions::default()
        },
        &quiet,
    )
    .expect_err("toy diagnostics must reject non-PD covariance");
    assert!(
        err_toys.contains("positive definite") || err_toys.contains("non-finite"),
        "unexpected toy diagnostics error: {err_toys}"
    );

    // With `--robust-hesse`, covariance is repaired and diagnostics succeeds with finite positive errors.
    let robust_diag = fit_diagnostics_options(
        &model,
        &FitDiagnosticsOptions {
            robust_hesse: true,
            ..FitDiagnosticsOptions::default()
        },
        &quiet,
    )
    .expect("diagnostics --robust-hesse must succeed on degen.txt");
    for b in &robust_diag.fit_b.yields.bins {
        assert!(
            b.total_background[1].is_finite() && b.total_background[1] > 0.0,
            "robust-hesse fit_b error must be finite and positive: {:?}",
            b.total_background
        );
    }

    // postfit_shapes (both unfrozen and with --freeze, both linear and toys) MUST reject non-PD covariance.
    for opts in [
        PostFitShapesOptions::default(),
        PostFitShapesOptions {
            toys: 50,
            ..PostFitShapesOptions::default()
        },
        PostFitShapesOptions {
            frozen_params: vec!["lumi".into()],
            ..PostFitShapesOptions::default()
        },
    ] {
        let err = compute_postfit_shapes(&model, None, &opts, &quiet)
            .expect_err("postfit_shapes must refuse non-PD covariance");
        assert!(
            err.contains("positive definite") || err.contains("non-finite"),
            "unexpected postfit_shapes error: {err}"
        );
    }
}

#[test]
fn inf01_arch05_direct_nan_and_indefinite_covariance_rejected_even_with_mcstats() {
    // Card with active autoMCStats so mc_var > 0: previously `NaN + mc_var` -> `NaN.max(0.0)` -> `0.0`!
    let model = build_bb_model(
        &[100.0],
        &[10.0],
        &[90.0],
        &[0.10],
        &[0.10],
        1.10,
        McStatModel::GaussianBbLite,
    );
    let n = model.names.len();

    // 1. All-NaN covariance must error in both linear and toys paths.
    let nan_cov = DMatrix::from_element(n, n, f64::NAN);
    assert!(yields(&model, &model.initial, &nan_cov, 0, 1, false).is_err());
    assert!(yields(&model, &model.initial, &nan_cov, 50, 1, false).is_err());

    // 2. Single negative diagonal variance beyond roundoff must error.
    let mut neg_diag = DMatrix::zeros(n, n);
    neg_diag[(0, 0)] = -0.25;
    assert!(yields(&model, &model.initial, &neg_diag, 0, 1, false).is_err());

    // 3. Finite symmetric indefinite covariance yielding negative J C J^T must error (not clamp to 0).
    let simple = model_from_text(
        "indef.txt",
        "\
imax 1
jmax 1
kmax *
bin a
observation 100
bin a a
process sig bkg
process 0 1
rate 10 90
lumi lnN 1.10 1.10
",
    );
    let mut indef_cov = DMatrix::zeros(2, 2);
    indef_cov[(0, 0)] = 1.0;
    indef_cov[(1, 1)] = 1.0;
    // Strong negative off-diagonal (-5) with positive Jacobian on both r and lumi gives J C J^T < 0.
    indef_cov[(0, 1)] = -5.0;
    indef_cov[(1, 0)] = -5.0;
    let err = yields(&simple, &simple.initial, &indef_cov, 0, 1, false)
        .expect_err("indefinite covariance with negative propagated variance must fail");
    assert!(
        err.contains("negative propagated variance") || err.contains("positive semi-definite"),
        "unexpected indefinite covariance error: {err}"
    );

    // 4. schur_complement & condition_covariance_and_point must reject NaN covariances (never zero them).
    assert!(schur_complement(&nan_cov, &[0]).is_err());
    assert!(
        condition_covariance_and_point(&model, &model.initial, &nan_cov, &["bkg_syst".into()])
            .is_err()
    );
}

#[test]
fn inf01_cli_diagnostics_and_postfit_shapes_exit_nonzero_on_degen_card() {
    let bin = env!("CARGO_BIN_EXE_hep-combine");
    let dir = std::env::temp_dir().join(format!("hep_combine_wave1a_degen_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let card_path = dir.join("degen.txt");
    std::fs::write(&card_path, DEGEN_CARD).unwrap();

    let diag_out = dir.join("diag_out");
    let st_diag = Command::new(bin)
        .args([
            "diagnostics",
            card_path.to_str().unwrap(),
            "--out",
            diag_out.to_str().unwrap(),
            "--no-plots",
        ])
        .output()
        .expect("run hep-combine diagnostics");
    assert!(
        !st_diag.status.success(),
        "hep-combine diagnostics degen.txt must exit non-zero, got stdout={} stderr={}",
        String::from_utf8_lossy(&st_diag.stdout),
        String::from_utf8_lossy(&st_diag.stderr),
    );
    assert!(
        !diag_out.join("fitDiagnosticsCSV.csv").exists(),
        "must not write 0-error fitDiagnosticsCSV.csv on non-PD Hessian"
    );

    let shapes_out = dir.join("shapes.root");
    let st_pfs = Command::new(bin)
        .args([
            "postfit-shapes",
            card_path.to_str().unwrap(),
            "--out",
            shapes_out.to_str().unwrap(),
        ])
        .output()
        .expect("run hep-combine postfit-shapes");
    assert!(
        !st_pfs.status.success(),
        "hep-combine postfit-shapes degen.txt must exit non-zero"
    );
    assert!(
        !shapes_out.exists(),
        "must not write 0-error shapes.root on non-PD Hessian"
    );

    let _ = std::fs::remove_dir_all(&dir);
}

// ============================================================================
// 2. INF-02: Garwood & negative observation guards (zero panics)
// ============================================================================

#[test]
fn inf02_garwood_and_negobs_return_errors_without_panicking() {
    // Direct garwood() / data_error() never panic and return NaN for negative / non-finite counts.
    for bad in [
        -10.0,
        -2.0,
        -1.0,
        -0.5,
        -1e-9,
        f64::NAN,
        f64::INFINITY,
        f64::NEG_INFINITY,
    ] {
        let (lo, hi) = garwood(bad);
        assert!(lo.is_nan() && hi.is_nan(), "garwood({bad}) = ({lo}, {hi})");
        assert!(data_error(bad).is_nan(), "data_error({bad}) not NaN");
        assert!(try_garwood(bad).is_err(), "try_garwood({bad}) must error");
        assert!(
            try_data_error(bad).is_err(),
            "try_data_error({bad}) must error"
        );
    }

    // Non-negative counts work identically.
    let (lo0, hi0) = try_garwood(0.0).expect("try_garwood(0)");
    assert_eq!(lo0, 0.0);
    assert!(hi0 > 1.8 && hi0 < 1.9);
    assert_eq!(garwood(0.0), (lo0, hi0));
    let (lo131, hi131) = try_garwood(131.0).expect("try_garwood(131)");
    assert_eq!(garwood(131.0), (lo131, hi131));
    assert!((try_data_error(131.0).unwrap() - 11.9642).abs() < 5e-4);

    // Reproducer card `negobs.txt`: now rejected immediately at datacard::parse (CARD/INF-02),
    // AND fit_diagnostics_options also errors cleanly (no panic) on a model mutated to hold -2.
    assert!(
        parse("negobs.txt", NEGOBS_CARD).is_err(),
        "negobs.txt must be rejected at datacard::parse"
    );
    let mut neg_model = model_from_text("negobs_ok.txt", &NEGOBS_CARD.replace("-2", "100"));
    neg_model.n_obs[0] = -2.0;
    let err = fit_diagnostics_options(&neg_model, &FitDiagnosticsOptions::default(), &quiet)
        .expect_err("negobs.txt must error in fit_diagnostics_options");
    assert!(
        err.contains("bin 'a'") && err.contains("-2"),
        "expected bin name and count in error: {err}"
    );

    // prepost_csv and zscores must also reject a Diagnostics mutated to hold a negative count.
    let ok_model = model_from_text(
        "ok.txt",
        "\
imax 2
jmax 1
kmax *
bin a b
observation 100 210
bin a a b b
process sig bkg sig bkg
process 0 1 0 1
rate 10 90 5 200
lumi lnN 1.02 1.02 1.02 1.02
",
    );
    let mut diag = fit_diagnostics(&ok_model, 0, 1, false, &quiet).unwrap();
    diag.data[0] = -2.0;

    let tmp_csv = std::env::temp_dir().join(format!(
        "hep_combine_wave1a_negobs_{}.csv",
        std::process::id()
    ));
    assert!(
        prepost_csv(&diag, &tmp_csv, "fit_b").is_err(),
        "prepost_csv must return Err on negative observation"
    );
    let _ = std::fs::remove_file(&tmp_csv);

    assert!(
        zscores(&diag, "fit_b").is_err(),
        "zscores must return Err on negative observation"
    );

    // bin_z guards negative observations and NaN uncertainty (never silently treats NaN s as 0).
    let (z_neg, pe_neg, pd_neg) = bin_z(-2.0, 10.0, 1.0);
    assert!(z_neg.is_nan() && pe_neg.is_nan() && pd_neg.is_nan());
    let (z_nan, pe_nan, pd_nan) = bin_z(15.0, 10.0, f64::NAN);
    assert!(z_nan.is_nan() && pe_nan.is_nan() && pd_nan.is_nan());
}

// ============================================================================
// 3. INF-08: Exact McStatModel::GammaBbLite in diagnostics & postfit_shapes
// ============================================================================

#[test]
fn inf08_gamma_bb_lite_matches_exact_joint_hessian_and_toys_and_schur_freeze() {
    // Large 50% MC relative uncertainty so GammaBbLite differs sharply from GaussianBbLite:
    // n_obs = 20, bkg = 10 +- 5 (m = 4), sig = 2, bkg_syst lnN 1.15.
    let gamma_model = build_bb_model(
        &[20.0],
        &[2.0],
        &[10.0],
        &[0.0],
        &[0.50],
        1.15,
        McStatModel::GammaBbLite,
    );
    let gauss_model = gamma_model.with_mc_stat_model(McStatModel::GaussianBbLite);

    let diag_gamma = fit_diagnostics(&gamma_model, 0, 1, true, &quiet).expect("GammaBbLite diag");
    let diag_gauss =
        fit_diagnostics(&gauss_model, 0, 1, true, &quiet).expect("GaussianBbLite diag");

    let fb = &diag_gamma.fit_b.result;
    assert!(fb.converged);
    let theta_hat = fb.point[gamma_model.index("bkg_syst").unwrap()];

    // Independently construct the exact unprofiled Gamma BB-lite NLL L(theta, beta) for fit_b (r = 0):
    // V(theta) = 10 * 1.15^theta, T(theta) = 0.5 * V(theta) => s = V/T = 2, m = 4 (constant for single-process bin).
    // L(theta, beta) = [V*beta - n*ln(V*beta)] + m*(beta - 1 - ln(beta)) + 0.5*theta^2.
    let kappa = 1.15_f64;
    let n = 20.0_f64;
    let m = 4.0_f64;
    let v_of = |th: f64| 10.0 * kappa.powf(th);
    let nll_joint = |th: f64, beta: f64| {
        let v = v_of(th);
        let mu = v * beta;
        (mu - n * mu.ln()) + m * (beta - 1.0 - beta.ln()) + 0.5 * th * th
    };
    let v_hat = v_of(theta_hat);
    let beta_hat = (n + m) / (v_hat + m);
    let mu_exact = v_hat * beta_hat;

    // 2x2 joint Hessian of L(theta, beta) by central finite differences:
    let h = 1e-5;
    let f00 = nll_joint(theta_hat, beta_hat);
    let h_tt = (nll_joint(theta_hat + h, beta_hat) - 2.0 * f00
        + nll_joint(theta_hat - h, beta_hat))
        / (h * h);
    let h_bb = (nll_joint(theta_hat, beta_hat + h) - 2.0 * f00
        + nll_joint(theta_hat, beta_hat - h))
        / (h * h);
    let h_tb = (nll_joint(theta_hat + h, beta_hat + h)
        - nll_joint(theta_hat + h, beta_hat - h)
        - nll_joint(theta_hat - h, beta_hat + h)
        + nll_joint(theta_hat - h, beta_hat - h))
        / (4.0 * h * h);
    let det = h_tt * h_bb - h_tb * h_tb;
    let cov_tt = h_bb / det;
    let cov_bb = h_tt / det;
    let cov_tb = -h_tb / det;

    // Gradient of mu(theta, beta) = V(theta) * beta:
    let dmu_dth = v_hat * kappa.ln() * beta_hat;
    let dmu_dbeta = v_hat;
    let var_mu_exact = dmu_dth * dmu_dth * cov_tt
        + 2.0 * dmu_dth * dmu_dbeta * cov_tb
        + dmu_dbeta * dmu_dbeta * cov_bb;
    let err_mu_exact = var_mu_exact.sqrt();

    let [got_val, got_err] = diag_gamma.fit_b.yields.bins[0].total_background;
    assert!(
        (got_val - mu_exact).abs() < 1e-6,
        "GammaBbLite yield {got_val} vs exact {mu_exact}"
    );
    assert!(
        (got_err - err_mu_exact).abs() / err_mu_exact < 1e-4,
        "GammaBbLite post-fit yield error {got_err} vs exact joint Hessian {err_mu_exact}"
    );

    // Must differ materially from GaussianBbLite at T/V = 50% (verifying GammaBbLite path is active!).
    let gauss_err = diag_gauss.fit_b.yields.bins[0].total_background[1];
    assert!(
        (got_err - gauss_err).abs() / err_mu_exact > 0.05,
        "GammaBbLite err {got_err} unexpectedly too close to GaussianBbLite err {gauss_err}"
    );

    // Toys propagation agrees with linear GammaBbLite within Monte Carlo noise.
    let diag_gamma_toys =
        fit_diagnostics(&gamma_model, 10_000, 42, true, &quiet).expect("GammaBbLite toys diag");
    let toy_err = diag_gamma_toys.fit_b.yields.bins[0].total_background[1];
    assert!(
        (toy_err - got_err).abs() / got_err < 0.04,
        "GammaBbLite toys err {toy_err} vs linear {got_err}"
    );

    // Zero-count bin (n_obs = 0, T = 3 > sqrt(V) = sqrt(2)): smooth finite GammaBbLite error (no kink!).
    let zero_gamma = build_bb_model(
        &[0.0],
        &[0.0],
        &[2.0],
        &[0.0],
        &[1.5],
        1.05,
        McStatModel::GammaBbLite,
    );
    let diag_zero =
        fit_diagnostics(&zero_gamma, 0, 1, true, &quiet).expect("zero-count GammaBbLite");
    let [z_val, z_err] = diag_zero.fit_b.yields.bins[0].total_background;
    assert!(z_val > 0.0 && z_val.is_finite(), "z_val={z_val}");
    assert!(z_err > 0.0 && z_err.is_finite(), "z_err={z_err}");

    // Gaussian limit (T/V = 0.5%, m = 40,000): GammaBbLite converges to GaussianBbLite.
    let small_gamma = build_bb_model(
        &[200.0],
        &[20.0],
        &[180.0],
        &[0.0],
        &[0.005],
        1.10,
        McStatModel::GammaBbLite,
    );
    let small_gauss = small_gamma.with_mc_stat_model(McStatModel::GaussianBbLite);
    let dg = fit_diagnostics(&small_gamma, 0, 1, true, &quiet).unwrap();
    let dn = fit_diagnostics(&small_gauss, 0, 1, true, &quiet).unwrap();
    let eg = dg.fit_b.yields.bins[0].total_background[1];
    let en = dn.fit_b.yields.bins[0].total_background[1];
    assert!(
        (eg - en).abs() / en < 5e-3,
        "small-T/V GammaBbLite err {eg} vs GaussianBbLite {en}"
    );

    // postfit_shapes Schur-complement freeze of `prop_bin*` on GammaBbLite MUST match refitting with bb_frozen!
    let pfs_frozen = compute_postfit_shapes(
        &gamma_model,
        None,
        &PostFitShapesOptions {
            include_prefit: false,
            include_fit_b: true,
            include_fit_s: false,
            frozen_params: vec!["prop_bin*".into()],
            ..PostFitShapesOptions::default()
        },
        &quiet,
    )
    .expect("GammaBbLite postfit_shapes freeze prop_bin*");
    let frozen_err = pfs_frozen.channel("fit_b", "b0").unwrap().total_bkg.errors[0];

    // Exact refit with bb_frozen[0] pinned at the profiled x_hat:
    let x_hat = gamma_model
        .bb_profile(
            &gamma_model.cell_coeffs(&fb.point),
            &gamma_model.bin_yields(&fb.point, true),
        )
        .0[0];
    let mut refit_model = gamma_model.clone();
    refit_model.bb_frozen[0] = Some(x_hat);
    let refit_diag = fit_diagnostics(&refit_model, 0, 1, true, &quiet).unwrap();
    let refit_err = refit_diag.fit_b.yields.bins[0].total_background[1];
    assert!(
        (frozen_err - refit_err).abs() / refit_err < 1e-3,
        "GammaBbLite Schur-frozen prop_bin* err {frozen_err} vs exact refit err {refit_err}"
    );
}

// ============================================================================
// 4. INF-09: Unified background_only_fixed across diagnostics & postfit_shapes
// ============================================================================

#[test]
fn inf09_background_only_fit_is_unified_across_diagnostics_and_postfit_shapes() {
    let card_txt = "\
imax 2
jmax 2
kmax *
bin          A     B
observation  30    25
bin          A     A     A     B     B     B
process      sigA  sigB  bkg   sigA  sigB  bkg
process      -1    0     1     -1    0     1
rate         10    2     18    2     10    13
lumi   lnN   1.04  1.04  1.04  1.04  1.04  1.04
bnorm  lnN   -     -     1.10  -     -     1.10
";
    let mut model = model_from_text("two_poi.txt", card_txt);
    let spec = PhysicsModelSpec::new(
        "multiSignalModel",
        vec![
            "map=.*/sigA:rA[1,0,10]".to_string(),
            "map=.*/sigB:rB[1,0,10]".to_string(),
        ],
    );
    apply_physics_model(&mut model, &spec).expect("apply 2-POI multiSignalModel");

    // Shared helper fixes all POIs (`rA` and `rB`) = 0 so background-only shapes match across engines.
    assert_eq!(
        background_only_fixed(&model),
        vec![("rA".to_string(), 0.0), ("rB".to_string(), 0.0)]
    );

    let diag_logs = Mutex::new(Vec::<String>::new());
    let diag = fit_diagnostics_options(&model, &FitDiagnosticsOptions::default(), &|s| {
        diag_logs.lock().unwrap().push(s.to_string())
    })
    .expect("2-POI diagnostics");

    let pfs_logs = Mutex::new(Vec::<String>::new());
    let pfs = compute_postfit_shapes(
        &model,
        None,
        &PostFitShapesOptions {
            include_prefit: false,
            include_fit_b: true,
            include_fit_s: true,
            ..PostFitShapesOptions::default()
        },
        &|s| pfs_logs.lock().unwrap().push(s.to_string()),
    )
    .expect("2-POI postfit_shapes");

    // Both engines log a note documenting that all POIs are fixed to 0 in fit_b.
    assert!(
        diag_logs
            .lock()
            .unwrap()
            .iter()
            .any(|l| l.contains("rA") && l.contains("rB") && l.contains("all POIs")),
        "diagnostics missing multi-POI fit_b note"
    );
    assert!(
        pfs_logs
            .lock()
            .unwrap()
            .iter()
            .any(|l| l.contains("rA") && l.contains("rB") && l.contains("all POIs")),
        "postfit_shapes missing multi-POI fit_b note"
    );

    // fit_b signal yield is zero in both engines and all yields/uncertainties match identically!
    for (bin_idx, ch_name) in ["A", "B"].iter().enumerate() {
        let dy = &diag.fit_b.yields.bins[bin_idx];
        let py = pfs.channel("fit_b", ch_name).expect("fit_b channel");
        assert!(dy.total_signal[0].abs() < 1e-12);
        assert!(py.total_sig.values[0].abs() < 1e-12);
        assert!(
            (dy.total_background[0] - py.total_bkg.values[0]).abs() < 1e-10,
            "{ch_name} bkg val mismatch: {} vs {}",
            dy.total_background[0],
            py.total_bkg.values[0]
        );
        assert!(
            (dy.total_background[1] - py.total_bkg.errors[0]).abs() < 1e-10,
            "{ch_name} bkg err mismatch: {} vs {}",
            dy.total_background[1],
            py.total_bkg.errors[0]
        );
        assert!(
            (dy.total_signal[0] - py.total_sig.values[0]).abs() < 1e-10,
            "{ch_name} sig val mismatch: {} vs {}",
            dy.total_signal[0],
            py.total_sig.values[0]
        );
        assert!(
            (dy.total[0] - py.total_procs.values[0]).abs() < 1e-10,
            "{ch_name} total val mismatch: {} vs {}",
            dy.total[0],
            py.total_procs.values[0]
        );
        assert!(
            (dy.total[1] - py.total_procs.errors[0]).abs() < 1e-10,
            "{ch_name} total err mismatch: {} vs {}",
            dy.total[1],
            py.total_procs.errors[0]
        );
    }
}

// ============================================================================
// 5. INF-12: Default 68% asymmetric profile-likelihood interval without --do95
// ============================================================================

#[test]
fn inf12_diagnostics_computes_68cl_profile_interval_by_default() {
    // Low-count asymmetric card so lo68 != hi68 cleanly.
    let model = model_from_text(
        "asym.txt",
        "\
imax 1
jmax 1
kmax *
bin sr
observation 12
bin sr sr
process sig bkg
process 0 1
rate 5 6
lumi lnN 1.15 1.15
",
    );

    // Default options (`do95: false`, `robust_hesse: false`) MUST compute 68% profile interval!
    let diag = fit_diagnostics_options(&model, &FitDiagnosticsOptions::default(), &quiet)
        .expect("default diagnostics");
    let lo68 = diag
        .r_err_68_lo
        .expect("r_err_68_lo must be Some by default");
    let hi68 = diag
        .r_err_68_hi
        .expect("r_err_68_hi must be Some by default");
    assert!(
        diag.r_err_95_lo.is_none(),
        "r_err_95_lo stays None without --do95"
    );
    assert!(
        diag.r_err_95_hi.is_none(),
        "r_err_95_hi stays None without --do95"
    );
    assert!(lo68 > 0.0 && hi68 > 0.0);
    assert!(
        (hi68 - lo68).abs() > 0.02,
        "expected asymmetric 68% interval, got -{lo68}/+{hi68}"
    );

    // Verify exact ΔNLL = 0.5 at r_hat - lo68 and r_hat + hi68.
    let fs = diag.fit_s.as_ref().unwrap();
    let r_hat = fs.result.point[model.primary_poi()];
    let at_lo = fit(
        &model,
        &[("r".into(), r_hat - lo68)],
        Some(&fs.result.point),
        &quiet,
    )
    .unwrap();
    let at_hi = fit(
        &model,
        &[("r".into(), r_hat + hi68)],
        Some(&fs.result.point),
        &quiet,
    )
    .unwrap();
    assert!(
        (at_lo.nll - fs.result.nll - DELTA_NLL_68).abs() < 1e-4,
        "lower 68% ΔNLL = {}",
        at_lo.nll - fs.result.nll
    );
    assert!(
        (at_hi.nll - fs.result.nll - DELTA_NLL_68).abs() < 1e-4,
        "upper 68% ΔNLL = {}",
        at_hi.nll - fs.result.nll
    );

    // JSON includes 68% errors by default.
    let j = diag.to_json();
    assert!((j["r_err_68_lo"].as_f64().unwrap() - lo68).abs() < 1e-12);
    assert!((j["r_err_68_hi"].as_f64().unwrap() - hi68).abs() < 1e-12);
    assert!(j.get("r_err_95_lo").is_none());

    // With `robust_hesse: true`, 68% profile interval is skipped (matches Combine convention).
    let diag_rob = fit_diagnostics_options(
        &model,
        &FitDiagnosticsOptions {
            robust_hesse: true,
            ..FitDiagnosticsOptions::default()
        },
        &quiet,
    )
    .unwrap();
    assert!(diag_rob.r_err_68_lo.is_none() && diag_rob.r_err_68_hi.is_none());
}

// ============================================================================
// 6. INF-13: zscore `fit_s` uses total (S+B) for sat_chi2 & guards exp <= 0
// ============================================================================

#[test]
fn inf13_zscore_fit_s_uses_total_and_guards_nonpositive_expected() {
    let model = model_from_text(
        "sig_excess.txt",
        "\
imax 2
jmax 1
kmax *
bin sr cr
observation 40 100
bin sr sr cr cr
process sig bkg sig bkg
process 0 1 0 1
rate 20 20 0 100
lumi lnN 1.05 1.05 1.05 1.05
",
    );
    let diag = fit_diagnostics(&model, 0, 1, false, &quiet).unwrap();
    let zb = zscores(&diag, "fit_b").expect("zscores fit_b");
    let zs = zscores(&diag, "fit_s").expect("zscores fit_s");

    // In fit_b (no signal), sr has obs=40 vs bkg~20 => large deviance.
    // In fit_s (r~1), total~40 in sr and ~100 in cr => saturated chi2 near 0!
    assert!(
        zb.saturated_chi2 > 10.0,
        "expected large fit_b saturated chi2, got {}",
        zb.saturated_chi2
    );
    assert!(
        zs.saturated_chi2 < 1e-3,
        "expected near-zero fit_s saturated chi2 against S+B total, got {}",
        zs.saturated_chi2
    );

    // Exact formula check on every bin of fit_s: 2 * (total - n + n * ln(n / total)).
    let fs_y = &diag.fit_s.as_ref().unwrap().yields;
    for row in &zs.rows {
        let idx = diag.bins.iter().position(|b| b == &row.bin).unwrap();
        let tot = fs_y.bins[idx].total[0];
        let n = diag.data[idx];
        let want = 2.0 * (tot - n + n * (n / tot).ln());
        assert!(
            (row.sat_chi2 - want).abs() < 1e-12,
            "bin {} sat_chi2 = {} vs exact {want}",
            row.bin,
            row.sat_chi2
        );
    }

    // Guard: non-positive background with n > 0 in fit_b returns Err (never inf/NaN).
    let mut bad_b = diag.clone();
    bad_b.fit_b.yields.bins[0].total_background = [0.0, 0.0];
    assert!(
        zscores(&bad_b, "fit_b").is_err(),
        "bkg == 0 with n > 0 must error in zscores fit_b"
    );

    // Guard: non-positive total with n > 0 in fit_s returns Err (never inf/NaN).
    let mut bad_s = diag.clone();
    bad_s.fit_s.as_mut().unwrap().yields.bins[0].total = [0.0, 0.0];
    assert!(
        zscores(&bad_s, "fit_s").is_err(),
        "total == 0 with n > 0 must error in zscores fit_s"
    );

    // Zero background with positive total (signal-only bin) succeeds for fit_s!
    let mut sig_only = diag.clone();
    sig_only.fit_s.as_mut().unwrap().yields.bins[0].total_background = [0.0, 0.0];
    sig_only.fit_s.as_mut().unwrap().yields.bins[0].total = [40.0, 6.0];
    let z_so = zscores(&sig_only, "fit_s").expect("signal-only bin valid for fit_s");
    let sr_row = z_so.rows.iter().find(|r| r.bin == "sr").unwrap();
    assert!(sr_row.sat_chi2.abs() < 1e-12);

    // Zero expected with zero observed count gives exact deviance 0.0.
    let mut zero_both = diag.clone();
    zero_both.data[0] = 0.0;
    zero_both.fit_b.yields.bins[0].total_background = [0.0, 0.0];
    let z_zb = zscores(&zero_both, "fit_b").expect("n=0, b=0 is valid");
    let sr_zb = z_zb.rows.iter().find(|r| r.bin == "sr").unwrap();
    assert_eq!(sr_zb.sat_chi2, 0.0);
}

// ============================================================================
// 7. INF-16: No panics in diagnostics, postfit_shapes, or zscore error paths
// ============================================================================

#[test]
fn inf16_error_paths_return_err_without_panicking() {
    let model = model_from_text(
        "simple.txt",
        "\
imax 1
jmax 1
kmax *
bin a
observation 30
bin a a
process sig bkg
process 0 1
rate 5 20
lumi lnN 1.05 1.05
",
    );
    let fs = fit(&model, &[], None, &quiet).unwrap();

    // Missing POI name in model -> Err (previously panicked in model.index / PoiProfile::at).
    let mut bad_poi_model = model.clone();
    bad_poi_model.poi = "NONEXISTENT_POI".into();
    let mut fake_fs = fs.clone();
    fake_fs.names.push("NONEXISTENT_POI".into());
    assert!(profile_poi_interval(&bad_poi_model, &fake_fs, DELTA_NLL_68).is_err());

    // Mismatched FitResult::point length -> Err (no panic).
    let mut short_fs = fs.clone();
    short_fs.point.pop();
    assert!(profile_poi_interval(&model, &short_fs, DELTA_NLL_68).is_err());

    // Invalid rise -> Err.
    assert!(profile_poi_interval(&model, &fs, 0.0).is_err());
    assert!(profile_poi_interval(&model, &fs, f64::NAN).is_err());

    // Missing FitResult in compute_postfit_shapes_from_fits -> Err (no .expect panic).
    assert!(compute_postfit_shapes_from_fits(
        &model,
        None,
        None,
        None,
        &PostFitShapesOptions {
            include_prefit: false,
            include_fit_b: true,
            include_fit_s: false,
            ..PostFitShapesOptions::default()
        }
    )
    .is_err());

    // Empty JSON object in GofSummary::from_json -> Err (no .unwrap panic).
    assert!(GofSummary::from_json(&json!({}), None).is_err());
}
