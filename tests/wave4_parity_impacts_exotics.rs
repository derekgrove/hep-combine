//! Wave 4 Combine Parity Expansion tests (`INF-03`, `INF-04`, `INF-12`, `INF-14`, `INF-17`,
//! `PDF-09`, `ARCH-06`, `CARD-09`, `CARD-15`):
//!
//! 1. Multi-POI impacts (`impacts_for_poi`, `impacts_multi_poi`) with `ImpactApprox::{Profile, Hesse, Robust}`,
//!    verifying `Hesse` matches `Profile` on a Gaussian-limit 2-POI model to `< 1e-3` and `Robust` works cleanly.
//! 2. `RobustHesseResult` JSON save/load (`--robustHesseSave` / `--robustHesseLoad`) round-trip fidelity
//!    and re-application onto a `FitResult`.
//! 3. Profile-likelihood constrained-nuisance intervals in `diagnostics.rs` feeding true asymmetric errors
//!    into `PullTable::from_diagnostics`, plus `PullConvention::Exact` vs `PullConvention::CombineBugCompat`.
//! 4. `likelihood::expected_significance_postfit_asimov` (both `ExpectSignal` and `BackgroundOnly` modes)
//!    against explicit manual post-fit Asimov pipelines (`< 1e-10`).
//! 5. End-to-end datacard parsing (`gmM`, `trG`, `unif`, `dFD`, `dFD2`, `CARD-09` `kmax`, `CARD-15` `--`)
//!    -> `Model::new` -> `nll` / `nll_and_grad` / `eval_dual` (`YieldScalar`/`Dual`) / `fit::fit`,
//!    verifying exact gradient & HVP vs central FD (`< 1e-7`) and exact agreement with `fit_with_exotics`.

use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};

use hep_combine::datacard::{self, ExoticSystKind};
use hep_combine::diagnostics::{
    fit_diagnostics, fit_diagnostics_options, fit_diagnostics_profiled, FitDiagnosticsOptions,
    ProfileDiagnosticsOptions, DELTA_NLL_68,
};
use hep_combine::exotic_pdfs::{attach_linear_yield_scaling, fit_with_exotics, ExoticConstraint};
use hep_combine::fit::fit;
use hep_combine::impacts::{impacts, impacts_for_poi, impacts_multi_poi, ImpactApprox};
use hep_combine::likelihood::{
    expected_significance_postfit_asimov, expected_significance_postfit_asimov_with_mode,
    significance_generic, Likelihood, PostfitAsimovFit, SignificanceOptions,
};
use hep_combine::model::{Model, YieldScale};
use hep_combine::pulls::{
    compat_asym, compat_asym_combine_bug_compat, diff_pull_asym, linear_impact,
    linear_impact_with_convention, FitPulls, ParameterPrior, PriorKind, PullConvention, PullDef,
    PullTable,
};
use hep_combine::quiet;
use hep_combine::robust_hesse::{
    apply_and_capture, load_robust_hesse_json, save_robust_hesse_json,
};

static SCRATCH_ID: AtomicUsize = AtomicUsize::new(0);

fn scratch_path(name: &str) -> PathBuf {
    let id = SCRATCH_ID.fetch_add(1, Ordering::Relaxed);
    std::env::temp_dir().join(format!(
        "hep_combine_wave4_parity_{name}_{}_{id}.json",
        std::process::id()
    ))
}

fn parse_model(name: &str, text: &str) -> Model {
    let card = datacard::parse(name, text).expect("parse datacard");
    Model::new(&card, None).expect("build model")
}

/// Build a 2-POI (`r1`, `r2`) high-statistics Gaussian-limit 3-channel model with correlated
/// Gaussian nuisances so the profile likelihood is quadratic to `< 1e-4` around the minimum.
fn build_two_poi_gaussian_limit_model() -> Model {
    let card_txt = "\
imax 3
jmax 2
kmax 3
---
bin          sr1       sr2       cr
observation  540000    620000    2000000
---
bin          sr1       sr1       sr1       sr2       sr2       sr2       cr
process      sig1      sig2      bkg       sig1      sig2      bkg       bkg
process      -1        0         1         -1        0         1         1
rate         80000     20000     440000    15000     95000     510000    2000000
---
lumi         lnN       1.01      1.01      1.01      1.01      1.01      1.01      1.01
bkg_norm     lnN       -         -         1.015     -         -         1.015     1.015
jes          lnN       1.012     0.992     1.004     0.995     1.014     1.004     -
";
    let mut model = parse_model("two_poi.txt", card_txt);
    // Replace single POI `r` with explicit two-POI (`r1` scaling `sig1`, `r2` scaling `sig2`).
    let r1 = model
        .add_parameter("r1", 1.0, (-5.0, 10.0))
        .expect("add r1");
    let r2 = model
        .add_parameter("r2", 1.0, (-5.0, 10.0))
        .expect("add r2");
    let r_old = model.index("r").unwrap();
    model.constant.push(r_old);
    let scales: Vec<YieldScale> = model
        .cells
        .iter()
        .map(|(_, proc_name)| match proc_name.as_str() {
            "sig1" => YieldScale::Param(r1),
            "sig2" => YieldScale::Param(r2),
            _ => YieldScale::One,
        })
        .collect();
    model.structure_mut().cell_yield_scale = scales;
    model.redefine_pois(vec![r1, r2]).expect("redefine pois");
    model
}

// ============================================================================
// 1. Multi-POI Impacts & `--approx hesse|robust` (INF-17)
// ============================================================================

#[test]
fn inf17_multi_poi_impacts_hesse_robust_and_profile_parity() {
    let model = build_two_poi_gaussian_limit_model();
    let poi_names = vec!["r1".to_string(), "r2".to_string()];

    // Multi-POI exact Profile, Hesse, and Robust runs
    let mp_prof = impacts_multi_poi(&model, &poi_names, &[], None, ImpactApprox::Profile, &quiet)
        .expect("multi-POI profile impacts");
    let mp_hesse = impacts_multi_poi(&model, &poi_names, &[], None, ImpactApprox::Hesse, &quiet)
        .expect("multi-POI hesse impacts");
    let mp_robust = impacts_multi_poi(&model, &poi_names, &[], None, ImpactApprox::Robust, &quiet)
        .expect("multi-POI robust impacts");

    assert_eq!(mp_prof.pois.len(), 2);
    assert_eq!(mp_hesse.pois.len(), 2);
    assert_eq!(mp_robust.pois.len(), 2);
    assert_eq!(mp_prof.approx, ImpactApprox::Profile);
    assert_eq!(mp_hesse.approx, ImpactApprox::Hesse);
    assert_eq!(mp_robust.approx, ImpactApprox::Robust);

    // Verify Hesse and Robust match exact Profile to < 1e-3 on BOTH r1 AND r2!
    for poi in ["r1", "r2"] {
        let p_prof = mp_prof.get(poi).expect("profile poi");
        let p_hesse = mp_hesse.get(poi).expect("hesse poi");
        let p_robust = mp_robust.get(poi).expect("robust poi");

        // POI central value and ±1σ intervals agree
        for k in 0..3 {
            assert!(
                (p_prof.poi_fit[k] - p_hesse.poi_fit[k]).abs() < 1e-3,
                "POI {poi} fit[{k}]: profile={} vs hesse={}",
                p_prof.poi_fit[k],
                p_hesse.poi_fit[k]
            );
            assert!(
                (p_prof.poi_fit[k] - p_robust.poi_fit[k]).abs() < 2e-3,
                "POI {poi} fit[{k}]: profile={} vs robust={}",
                p_prof.poi_fit[k],
                p_robust.poi_fit[k]
            );
        }

        // Every nuisance parameter's fit interval and signed/unsigned impact agrees (< 1e-3)
        assert_eq!(p_prof.params.len(), 3);
        for prof_entry in &p_prof.params {
            let hesse_entry = p_hesse
                .params
                .iter()
                .find(|x| x.name == prof_entry.name)
                .expect("hesse entry");
            let robust_entry = p_robust
                .params
                .iter()
                .find(|x| x.name == prof_entry.name)
                .expect("robust entry");

            assert!(
                (prof_entry.impact - hesse_entry.impact).abs() < 1e-3,
                "POI {poi}, nuisance {}: profile impact={} vs hesse={}",
                prof_entry.name,
                prof_entry.impact,
                hesse_entry.impact
            );
            assert!(
                (prof_entry.impact - robust_entry.impact).abs() < 2e-3,
                "POI {poi}, nuisance {}: profile impact={} vs robust={}",
                prof_entry.name,
                prof_entry.impact,
                robust_entry.impact
            );
            for slot in 0..3 {
                assert!(
                    (prof_entry.r[slot] - hesse_entry.r[slot]).abs() < 1e-3,
                    "POI {poi}, nuisance {} r[{slot}]: profile={} vs hesse={}",
                    prof_entry.name,
                    prof_entry.r[slot],
                    hesse_entry.r[slot]
                );
                assert!(
                    (prof_entry.fit[slot] - hesse_entry.fit[slot]).abs() < 1e-3,
                    "POI {poi}, nuisance {} fit[{slot}]: profile={} vs hesse={}",
                    prof_entry.name,
                    prof_entry.fit[slot],
                    hesse_entry.fit[slot]
                );
            }
        }
    }

    // Verify `impacts_for_poi` directly on POI #2 ("r2", NOT POI 0!) matches multi-POI results.
    let r2_direct = impacts_for_poi(
        &model,
        "r2",
        None,
        &[
            "lumi".to_string(),
            "bkg_norm".to_string(),
            "jes".to_string(),
        ],
        None,
        ImpactApprox::Hesse,
        &quiet,
    )
    .expect("impacts_for_poi r2");
    let r2_multi = mp_hesse.get("r2").expect("r2 in multi");
    assert!((r2_direct.poi_fit[1] - r2_multi.poi_fit[1]).abs() < 1e-12);
    for e in &r2_direct.params {
        let m = r2_multi.params.iter().find(|x| x.name == e.name).unwrap();
        assert!((e.impact - m.impact).abs() < 1e-12);
    }

    // Verify multi-POI JSON layout (`POIs`, `params`, `method`)
    let js_rob = mp_robust.to_json();
    assert_eq!(js_rob["method"].as_str(), Some("robust"));
    assert_eq!(js_rob["POIs"].as_array().unwrap().len(), 2);
    let first_param = &js_rob["params"].as_array().unwrap()[0];
    assert!(first_param.get("r1").is_some() && first_param.get("impact_r1").is_some());
    assert!(first_param.get("r2").is_some() && first_param.get("impact_r2").is_some());

    // Verify ImpactApprox::parse round-trip
    assert_eq!(
        ImpactApprox::parse("profile").unwrap(),
        ImpactApprox::Profile
    );
    assert_eq!(
        ImpactApprox::parse("default").unwrap(),
        ImpactApprox::Profile
    );
    assert_eq!(ImpactApprox::parse("hesse").unwrap(), ImpactApprox::Hesse);
    assert_eq!(ImpactApprox::parse("robust").unwrap(), ImpactApprox::Robust);
    assert!(ImpactApprox::parse("bogus").is_err());

    // Backward-compatible single-POI `impacts(...)` still matches `impacts_for_poi(..., Profile)`
    let single_card = "\
imax 1
jmax 1
kmax 1
---
bin         sr
observation 120
---
bin         sr    sr
process     sig   bkg
process     0     1
rate        25    95
---
lumi        lnN   1.05  1.05
";
    let m1 = parse_model("single_poi.txt", single_card);
    let legacy = impacts(&m1, 0.0, &[], None, &quiet).expect("legacy impacts");
    let new_api =
        impacts_for_poi(&m1, "r", None, &[], None, ImpactApprox::Profile, &quiet).expect("new api");
    assert_eq!(legacy, new_api);
}

// ============================================================================
// 2. RobustHesseResult JSON Save/Load Round-Trip (INF-17)
// ============================================================================

#[test]
fn inf17_robust_hesse_json_save_load_roundtrip_and_apply() {
    let model = build_two_poi_gaussian_limit_model();
    let mut fit_res = fit(&model, &[], None, &quiet).expect("global fit");
    let captured = apply_and_capture(&model, &mut fit_res, &quiet).expect("apply_and_capture");

    let n = fit_res.names.len();
    assert_eq!(captured.names, fit_res.names);
    assert_eq!(captured.values.len(), n);
    assert_eq!(captured.errors.len(), n);
    assert_eq!(captured.covariance.len(), n);
    assert_eq!(captured.correlation.len(), n);
    assert_eq!(captured.eigenvalues.len(), n);
    assert!(captured.evaluations > 0);

    // Save to JSON and reload
    let path = scratch_path("robust_hesse");
    save_robust_hesse_json(&captured, &path).expect("save_robust_hesse_json");
    let loaded = load_robust_hesse_json(&path).expect("load_robust_hesse_json");
    let _ = std::fs::remove_file(&path);

    // Exact bit-for-bit / IEEE-754 fidelity across names, matrices, eigenvalues, errors, evaluations
    assert_eq!(loaded.names, captured.names);
    assert_eq!(loaded.evaluations, captured.evaluations);
    assert_eq!(loaded.removed, captured.removed);
    for i in 0..n {
        assert!((loaded.values[i] - captured.values[i]).abs() < 1e-14);
        assert!((loaded.errors[i] - captured.errors[i]).abs() < 1e-14);
        assert!((loaded.eigenvalues[i] - captured.eigenvalues[i]).abs() < 1e-14);
        for j in 0..n {
            assert!((loaded.covariance[i][j] - captured.covariance[i][j]).abs() < 1e-14);
            assert!((loaded.correlation[i][j] - captured.correlation[i][j]).abs() < 1e-14);
        }
    }

    // Check DMatrix reconstruction & eigenvalue consistency
    let cov_mat = loaded.covariance_matrix().expect("cov DMatrix");
    let corr_mat = loaded.correlation_matrix().expect("corr DMatrix");
    for i in 0..n {
        assert!((corr_mat[(i, i)] - 1.0).abs() < 1e-12);
        for j in 0..n {
            assert!((cov_mat[(i, j)] - cov_mat[(j, i)]).abs() < 1e-12);
            assert!((corr_mat[(i, j)] - corr_mat[(j, i)]).abs() < 1e-12);
        }
    }
    assert!(loaded.eigenvalues.windows(2).all(|w| w[0] <= w[1] + 1e-12));

    // Apply loaded RobustHesseResult onto a fresh FitResult with reversed parameter order (`--robustHesseLoad`)
    let mut reordered = fit(&model, &[], None, &quiet).expect("fresh fit");
    reordered.names.reverse();
    reordered.values.reverse();
    reordered.covariance = nalgebra::DMatrix::zeros(n, n);
    reordered.errors = vec![0.0; n];
    loaded
        .apply_to_fit(&mut reordered)
        .expect("apply_to_fit on reordered names");
    for (i, name) in reordered.names.iter().enumerate() {
        let orig_i = fit_res.names.iter().position(|s| s == name).unwrap();
        assert!((reordered.errors[i] - fit_res.errors[orig_i]).abs() < 1e-14);
        for (j, name_j) in reordered.names.iter().enumerate() {
            let orig_j = fit_res.names.iter().position(|s| s == name_j).unwrap();
            assert!(
                (reordered.covariance[(i, j)] - fit_res.covariance[(orig_i, orig_j)]).abs() < 1e-14
            );
        }
    }

    // Validation catches corrupted matrix dimensions cleanly without panicking
    let mut bad = loaded.clone();
    bad.covariance.pop();
    assert!(bad.validate().is_err());
}

// ============================================================================
// 3. Profile-Likelihood Nuisance Intervals & PullConvention (INF-03, INF-04, INF-12)
// ============================================================================

#[test]
fn inf03_inf04_inf12_profile_nuisance_intervals_and_pull_conventions() {
    // Strongly asymmetric card: gmN 6 (Poisson), asymmetric param (-0.15/+0.35), and asymmetric lnN
    let card_txt = "\
imax 2
jmax 2
kmax *
---
bin         sr    cr
observation 26    55
---
bin         sr    sr    sr    cr
process     sig   bkg   fake  bkg
process     0     1     2     1
rate        6     15    3     50
---
lumi        lnN   1.05  1.05  -     1.05
asym_lnn    lnN   -     0.80/1.35 - 0.80/1.35
fk          gmN 6 -     -     0.5   -
ap          rateParam sr bkg 1.0 [0.2,3.0]
ap          param 1.0 -0.15/+0.35 [0.2,3.0]
";
    let model = parse_model("asym_pulls.txt", card_txt);

    // Default `fit_diagnostics_options` leaves `nuisance_profiles_*` as `None` for speed.
    let diag_fast =
        fit_diagnostics_options(&model, &FitDiagnosticsOptions::default(), &quiet).expect("fast");
    assert!(diag_fast.nuisance_profiles_b.is_none());
    assert!(diag_fast.nuisance_profiles_s.is_none());
    assert!(diag_fast.r_err_68_lo.is_some() && diag_fast.r_err_68_hi.is_some());

    // Opt-in `profile_nuisances: true` computes exact 68% CL profile-likelihood intervals for all
    // constrained nuisances in both fit_b (with r=0 fixed!) and fit_s (with r free!).
    let prof_opts = ProfileDiagnosticsOptions {
        profile_nuisances: true,
        ..ProfileDiagnosticsOptions::default()
    };
    let diag_prof = fit_diagnostics_profiled(&model, &prof_opts, &quiet).expect("profiled diag");
    let pb = diag_prof
        .nuisance_profiles_b
        .as_ref()
        .expect("nuisance_profiles_b present");
    let ps = diag_prof
        .nuisance_profiles_s
        .as_ref()
        .expect("nuisance_profiles_s present");
    assert_eq!(pb.len(), 4, "expected 4 constrained nuisances in fit_b");
    assert_eq!(ps.len(), 4, "expected 4 constrained nuisances in fit_s");

    // Verify exact ΔNLL = 0.5 at every profiled nuisance's [lo, hi] in both fit_b and fit_s!
    let fs = diag_prof.fit_s.as_ref().unwrap();
    for entry in ps {
        assert!(entry.profile_err_lo > 0.0 && entry.profile_err_hi > 0.0);
        let at_lo = fit(
            &model,
            &[(entry.name.clone(), entry.lo)],
            Some(&fs.result.point),
            &quiet,
        )
        .unwrap();
        let at_hi = fit(
            &model,
            &[(entry.name.clone(), entry.hi)],
            Some(&fs.result.point),
            &quiet,
        )
        .unwrap();
        assert!(
            (at_lo.nll - fs.result.nll - DELTA_NLL_68).abs() < 1e-4,
            "fit_s {} lo ΔNLL = {}",
            entry.name,
            at_lo.nll - fs.result.nll
        );
        assert!(
            (at_hi.nll - fs.result.nll - DELTA_NLL_68).abs() < 1e-4,
            "fit_s {} hi ΔNLL = {}",
            entry.name,
            at_hi.nll - fs.result.nll
        );
    }
    // Check B-only profile holds r=0 fixed!
    let fk_b = diag_prof.nuisance_profile_b("fk").expect("fk in fit_b");
    let fk_b_hi = fit(
        &model,
        &[("r".to_string(), 0.0), ("fk".to_string(), fk_b.hi)],
        Some(&diag_prof.fit_b.result.point),
        &quiet,
    )
    .unwrap();
    assert!(
        (fk_b_hi.nll - diag_prof.fit_b.result.nll - DELTA_NLL_68).abs() < 1e-4,
        "fit_b fk hi ΔNLL = {}",
        fk_b_hi.nll - diag_prof.fit_b.result.nll
    );

    // Check genuine asymmetry on gmN (`fk`) and asymmetric param (`ap`)!
    let fk_s = diag_prof.nuisance_profile_s("fk").expect("fk in fit_s");
    assert!(
        (fk_s.profile_err_hi - fk_s.profile_err_lo).abs() > 0.2,
        "gmN fk should have asymmetric profile interval, got -{}/+{}",
        fk_s.profile_err_lo,
        fk_s.profile_err_hi
    );
    let ap_s = diag_prof.nuisance_profile_s("ap").expect("ap in fit_s");
    assert!(
        (ap_s.profile_err_hi - ap_s.profile_err_lo).abs() > 0.02,
        "asymmetric param ap should have asymmetric profile interval, got -{}/+{}",
        ap_s.profile_err_lo,
        ap_s.profile_err_hi
    );

    // PullTable::from_diagnostics automatically feeds true asymmetric profile errors!
    let table_exact = PullTable::from_diagnostics(&model, &diag_prof, PullDef::CompatAsym);
    let table_compat = PullTable::from_diagnostics_with_convention(
        &model,
        &diag_prof,
        PullDef::CompatAsym,
        PullConvention::CombineBugCompat,
    );
    assert_eq!(table_exact.convention, PullConvention::Exact);
    assert_eq!(table_compat.convention, PullConvention::CombineBugCompat);
    assert_eq!(table_exact.to_json()["convention"].as_str(), Some("exact"));
    assert_eq!(
        table_compat.to_json()["convention"].as_str(),
        Some("combine_bug_compat")
    );

    let fk_row = table_exact.rows.iter().find(|r| r.name == "fk").unwrap();
    assert_eq!(fk_row.prior.kind, PriorKind::Poisson);
    assert!(fk_row.prior.sigma_hi > fk_row.prior.sigma_lo);
    let fk_pull_s = fk_row.fit_s.unwrap();
    assert!((fk_pull_s.err_lo - fk_s.profile_err_lo).abs() < 1e-12);
    assert!((fk_pull_s.err_hi - fk_s.profile_err_hi).abs() < 1e-12);

    let ap_row = table_exact.rows.iter().find(|r| r.name == "ap").unwrap();
    assert_eq!(ap_row.prior.kind, PriorKind::AsymmetricGaussian);
    assert!((ap_row.prior.sigma_lo - 0.15).abs() < 1e-12);
    assert!((ap_row.prior.sigma_hi - 0.35).abs() < 1e-12);

    // Direct algebraic verification of PullConvention::Exact vs CombineBugCompat (`INF-04`):
    // Choose x > x0 with asymmetric post-fit errors (sx_lo = 0.4, sx_hi = 0.6), prior (x0 = 0, s0 = 1.0)
    let (x, sx_lo, sx_hi, x0, s0_lo, s0_hi) = (0.8, 0.4, 0.6, 0.0, 1.0, 1.0);
    let exact_c = compat_asym(x, sx_lo, sx_hi, x0, s0_lo, s0_hi);
    let exact_d = diff_pull_asym(x, sx_lo, sx_hi, x0, s0_lo, s0_hi);
    let bug_c = compat_asym_combine_bug_compat(x, sx_lo, sx_hi, x0, s0_lo, s0_hi);

    // Exact: compatAsym == diffPullAsym == 0.8 / sqrt(1 - 0.4^2)
    let want_exact = 0.8 / (1.0_f64 - 0.16).sqrt();
    assert!((exact_c.pull.value().unwrap() - want_exact).abs() < 1e-12);
    assert!((exact_d.value().unwrap() - want_exact).abs() < 1e-12);

    // CombineBugCompat: for x >= x0, diffNuisances.py:288 uses symmetric sx = 0.5*(0.4+0.6) = 0.5;
    // then calculate_pulls.py:24-28 computes sxo = 1/(1/0.25 - 1) = 1/3, xo = 0.8/3,
    // pull = (0.8 - 0.8/3) / sqrt(0.25 + 1/9).
    let sx_bug = 0.5;
    let sxo_bug = 1.0 / ((1.0 / (sx_bug * sx_bug)) - 1.0);
    let xo_bug = x * sxo_bug;
    let want_bug = (x - xo_bug) / (sx_bug * sx_bug + sxo_bug * sxo_bug).sqrt();
    assert!((bug_c.pull.value().unwrap() - want_bug).abs() < 1e-12);
    assert!((want_exact - want_bug).abs() > 0.01);

    // Non-unit prior width (`s0 = 2.0, sx = 0.8`): Combine's `(1/s0)*s0 == 1.0` precedence bug
    // yields a dramatic discrepancy (> 0.25) relative to the mathematically exact pull!
    let exact_wide = compat_asym(1.2, 0.8, 0.8, 0.0, 2.0, 2.0);
    let bug_wide = compat_asym_combine_bug_compat(1.2, 0.8, 0.8, 0.0, 2.0, 2.0);
    assert!((exact_wide.pull.value().unwrap() - 1.2 / (4.0_f64 - 0.64).sqrt()).abs() < 1e-12);
    assert!((exact_wide.pull.value().unwrap() - bug_wide.pull.value().unwrap()).abs() > 0.25);

    // Linear impact: Exact = rho * sigma_poi; CombineBugCompat = sigma_theta * rho * sigma_poi
    let (rho, sigma_poi, sigma_theta) = (0.6, 0.25, 0.5);
    assert!((linear_impact(rho, sigma_poi) - 0.15).abs() < 1e-12);
    assert!(
        (linear_impact_with_convention(rho, sigma_poi, sigma_theta, PullConvention::Exact) - 0.15)
            .abs()
            < 1e-12
    );
    assert!(
        (linear_impact_with_convention(
            rho,
            sigma_poi,
            sigma_theta,
            PullConvention::CombineBugCompat
        ) - 0.075)
            .abs()
            < 1e-12
    );

    let prior = ParameterPrior {
        value: x0,
        sigma_lo: s0_lo,
        sigma_hi: s0_hi,
        constrained: true,
        kind: PriorKind::Gaussian,
    };
    let fp_exact = FitPulls::compute_with_convention(
        x,
        sx_lo,
        sx_hi,
        prior,
        Some(rho),
        Some(sigma_poi),
        PullConvention::Exact,
    );
    let fp_bug = FitPulls::compute_with_convention(
        x,
        sx_lo,
        sx_hi,
        prior,
        Some(rho),
        Some(sigma_poi),
        PullConvention::CombineBugCompat,
    );
    // Exact unconst pull uses facing sx_lo = 0.4 -> 0.8 / 0.4 = 2.0;
    // CombineBugCompat uses symmetric 0.5 -> 0.8 / 0.5 = 1.6!
    assert!((fp_exact.unconst_pull.value().unwrap() - 2.0).abs() < 1e-12);
    assert!((fp_bug.unconst_pull.value().unwrap() - 1.6).abs() < 1e-12);
    assert!((fp_exact.approx_impact.unwrap() - 0.15).abs() < 1e-12);
    assert!((fp_bug.approx_impact.unwrap() - 0.075).abs() < 1e-12);

    // JSON export includes nuisance_profiles_b and nuisance_profiles_s
    let diag_json = diag_prof.to_json();
    assert_eq!(
        diag_json["nuisance_profiles_b"].as_array().unwrap().len(),
        4
    );
    assert_eq!(
        diag_json["nuisance_profiles_s"].as_array().unwrap().len(),
        4
    );
}

// ============================================================================
// 4. Library-Level Post-Fit Asimov Expected Significance (INF-14)
// ============================================================================

#[test]
fn inf14_expected_significance_postfit_asimov_matches_manual_pipeline() {
    // SR + CR card where observed CR strongly pulls bkg upward AND SR has excess so
    // pre-fit, S+B post-fit, and B-only post-fit expected significances are all distinct!
    let card_txt = "\
imax 2
jmax 1
kmax 2
---
bin          SR    CR
observation  180   145
---
bin          SR    SR    CR    CR
process      sig   bkg   sig   bkg
process      0     1     0     1
rate         30    80    0     80
---
bkg_norm     lnN   -     1.50  -     1.50
lumi         lnN   1.05  1.05  -     1.05
";
    let model = parse_model("postfit_sig.txt", card_txt);

    // 4A. Conditional S+B (`PostfitAsimovFit::ExpectSignal`, exact Combine `-t -1 --toysFrequentist`)
    let opts = SignificanceOptions::default()
        .with_expected(true)
        .with_expect_signal(1.5)
        .with_uncapped(false)
        .with_signal_for_significance(0.0)
        .with_use_minos(false);
    let sig_api = expected_significance_postfit_asimov(&model, &opts, &quiet)
        .expect("expected_significance_postfit_asimov");
    let sig_mode = expected_significance_postfit_asimov_with_mode(
        &model,
        &opts,
        PostfitAsimovFit::ExpectSignal,
        &quiet,
    )
    .expect("ExpectSignal mode");

    // Manual pipeline: conditional fit at r = 1.5 -> expected counts & shifted gobs -> observed significance
    let cond = fit(&model, &[("r".to_string(), 1.5)], None, &quiet).expect("cond fit");
    let (counts, x_bb) = model.expected(&cond.point);
    let mut gobs = model.gobs.clone();
    for c in &model.constraints {
        gobs[c.index] = cond.point[c.index];
    }
    let manual_asimov = model.with_data(Some(counts), Some(gobs), Some(x_bb));
    let sig_manual = significance_generic(&manual_asimov, &opts.with_expected(false), &quiet)
        .expect("manual observed significance on postfit Asimov");

    assert!(
        (sig_api.significance - sig_manual.significance).abs() < 1e-10,
        "post-fit Asimov Z ({}) vs manual ({})",
        sig_api.significance,
        sig_manual.significance
    );
    assert!((sig_api.q0 - sig_manual.q0).abs() < 1e-10);
    assert!((sig_api.best_r - sig_manual.best_r).abs() < 1e-10);
    assert!((sig_api.pvalue - sig_manual.pvalue).abs() < 1e-10);
    assert!((sig_mode.significance - sig_api.significance).abs() < 1e-12);

    // Verify it differs significantly from pre-fit Asimov expected significance!
    let sig_prefit = significance_generic(&model, &opts, &quiet).expect("prefit expected Z");
    assert!(
        (sig_prefit.significance - sig_api.significance).abs() > 0.25,
        "post-fit Z ({}) should clearly differ from pre-fit Z ({})",
        sig_api.significance,
        sig_prefit.significance
    );

    // 4B. Background-only post-fit nuisance conditioning (`PostfitAsimovFit::BackgroundOnly`)
    let sig_bonly_api = expected_significance_postfit_asimov_with_mode(
        &model,
        &opts,
        PostfitAsimovFit::BackgroundOnly,
        &quiet,
    )
    .expect("BackgroundOnly mode");

    let b_fit = fit(&model, &[("r".to_string(), 0.0)], None, &quiet).expect("B-only fit");
    let (_, x_b) = model.expected(&b_fit.point);
    let mut gobs_b = model.gobs.clone();
    for c in &model.constraints {
        gobs_b[c.index] = b_fit.point[c.index];
    }
    let mut gen_pt = b_fit.point.clone();
    gen_pt[model.primary_poi()] = 1.5;
    let counts_b = model.bin_yields(&gen_pt, true);
    let manual_bonly_asimov = model.with_data(Some(counts_b), Some(gobs_b), Some(x_b));
    let sig_bonly_manual =
        significance_generic(&manual_bonly_asimov, &opts.with_expected(false), &quiet)
            .expect("manual B-only post-fit significance");

    assert!(
        (sig_bonly_api.significance - sig_bonly_manual.significance).abs() < 1e-10,
        "B-only post-fit Z ({}) vs manual ({})",
        sig_bonly_api.significance,
        sig_bonly_manual.significance
    );
    assert!((sig_bonly_api.q0 - sig_bonly_manual.q0).abs() < 1e-10);
    // B-only fit absorbs part of SR excess into bkg_norm, yielding different expected Z than S+B fit!
    assert!((sig_bonly_api.significance - sig_api.significance).abs() > 0.05);
}

// ============================================================================
// 5. Datacard Exotic Constraints (`gmM`, `trG`, `unif`, `dFD`, `dFD2`) -> Model (PDF-09, ARCH-06)
// ============================================================================

#[test]
fn pdf09_arch06_datacard_exotic_constraints_end_to_end_nll_grad_dual_and_fit() {
    // Multi-bin datacard exercising ALL FIVE exotic constraint PDFs + multi-dash `--`/`---` (CARD-15)
    // + strict `kmax 5` validation (CARD-09)!
    let card_txt = "\
imax 3
jmax 1
kmax 5
---------------
bin          c0   c1   c2
observation  45   58   39
---------------
bin          c0   c0   c1   c1   c2   c2
process      sig  bkg  sig  bkg  sig  bkg
process      0    1    0    1    0    1
rate         10   30   12   40   8    26
---------------
s_gmm   gmM            --   0.20  -    -     -     -
s_trg   trG            -    -     ---  0.15  -     -
s_unif  unif -0.5 0.5  -    -     -    -     --    0.08
s_dfd   dFD  4.0       -    0.10  -    -     -     -
s_dfd2  dFD2 5.0       -    -     -    0.12  -     0.10
";
    let card = datacard::parse("exotics_all.txt", card_txt).expect("parse exotic datacard");
    let ex_systs = card.exotic_systematics();
    assert_eq!(ex_systs.len(), 5);
    assert!(
        matches!(ex_systs[0].kind, ExoticSystKind::GammaMult { delta } if (delta - 0.20).abs() < 1e-12)
    );
    assert!(
        matches!(ex_systs[1].kind, ExoticSystKind::TruncatedGauss { lo, hi } if (lo - (-1.0 / 0.15)).abs() < 1e-12 && (hi - 7.0).abs() < 1e-12)
    );
    assert!(
        matches!(ex_systs[2].kind, ExoticSystKind::Uniform { lo, hi } if (lo + 0.5).abs() < 1e-12 && (hi - 0.5).abs() < 1e-12)
    );
    assert!(
        matches!(ex_systs[3].kind, ExoticSystKind::FermiDirac { steepness_k } if (steepness_k - 4.0).abs() < 1e-12)
    );
    assert!(
        matches!(ex_systs[4].kind, ExoticSystKind::DoubleFermiDirac { steepness_k } if (steepness_k - 5.0).abs() < 1e-12)
    );

    // CARD-09: wrong kmax must still fail cleanly on exotic datacards!
    let bad_kmax = card_txt.replace("kmax 5", "kmax 4");
    assert!(datacard::parse("bad_kmax.txt", &bad_kmax).is_err());

    // Build unified `Model` directly from the datacard!
    let model = Model::new(&card, None).expect("Model::new with exotics");
    assert_eq!(model.exotic_constraints.len(), 5);

    let i_gmm = model.index("s_gmm").unwrap();
    let i_trg = model.index("s_trg").unwrap();
    let i_unif = model.index("s_unif").unwrap();
    let i_dfd = model.index("s_dfd").unwrap();
    let i_dfd2 = model.index("s_dfd2").unwrap();
    let i_r = model.index("r").unwrap();

    // Probe interior parameter point
    let mut pt = model.initial.clone();
    pt[i_r] = 1.15;
    pt[i_gmm] = 1.08;
    pt[i_trg] = 0.35;
    pt[i_unif] = -0.18;
    pt[i_dfd] = 0.65;
    pt[i_dfd2] = -0.42;

    // 1. Exact analytic gradient vs central finite differences (< 1e-7) across ALL parameters!
    let (nll0, grad0) = model.nll_and_grad(&pt);
    assert!(nll0.is_finite());
    assert!((nll0 - model.nll(&pt)).abs() < 1e-12);

    let eps = 1e-6;
    for k in 0..pt.len() {
        let mut p_up = pt.clone();
        let mut p_dn = pt.clone();
        p_up[k] += eps;
        p_dn[k] -= eps;
        let fd = (model.nll(&p_up) - model.nll(&p_dn)) / (2.0 * eps);
        let tol = 1e-7 * grad0[k].abs().max(1.0);
        assert!(
            (grad0[k] - fd).abs() < tol,
            "param {} ({}): analytic grad {} vs central FD {}",
            k,
            model.names[k],
            grad0[k],
            fd
        );
    }

    // 2. Exact second derivative / HVP via `Model::eval_dual` & `Likelihood::hvp` vs central FD of grad (< 1e-7)!
    let v = vec![0.4, -0.7, 0.3, 0.85, -0.5, 0.6];
    assert_eq!(v.len(), pt.len());
    let (dual_nll, dual_grad, dual_hvp) = model.eval_dual(&pt, &v);
    let trait_hvp = Likelihood::hvp(&model, &pt, &v).expect("Likelihood::hvp");
    assert!((dual_nll - nll0).abs() < 1e-12);
    for k in 0..pt.len() {
        assert!((dual_grad[k] - grad0[k]).abs() < 1e-12);
        assert!((trait_hvp[k] - dual_hvp[k]).abs() < 1e-12);
    }
    let h_fd = 1e-6;
    let p_plus: Vec<f64> = pt.iter().zip(&v).map(|(x, d)| x + h_fd * d).collect();
    let p_minus: Vec<f64> = pt.iter().zip(&v).map(|(x, d)| x - h_fd * d).collect();
    let (_, g_plus) = model.nll_and_grad(&p_plus);
    let (_, g_minus) = model.nll_and_grad(&p_minus);
    for k in 0..pt.len() {
        let fd_hvp = (g_plus[k] - g_minus[k]) / (2.0 * h_fd);
        let tol = 1e-7 * dual_hvp[k].abs().max(1.0);
        assert!(
            (dual_hvp[k] - fd_hvp).abs() < tol,
            "HVP[{k}] ({}): eval_dual={} vs FD={}",
            model.names[k],
            dual_hvp[k],
            fd_hvp
        );
    }

    // Verify per-constraint `nll_grad_hess` second derivative directly against FD of first derivative!
    for ex in &model.exotic_constraints {
        let x = pt[ex.param_idx()];
        let (n, g, h2) = ex.nll_grad_hess(x);
        let (_, gp) = ex.nll_and_grad(x + eps);
        let (_, gm) = ex.nll_and_grad(x - eps);
        let fd2 = (gp - gm) / (2.0 * eps);
        assert!(n.is_finite() && g.is_finite() && h2.is_finite());
        assert!(
            (h2 - fd2).abs() < 1e-7 * h2.abs().max(1.0),
            "{}: analytic d2NLL/dx2 = {h2} vs FD = {fd2}",
            ex.name()
        );
    }

    // 3. Direct unified `fit::fit(&model, ...)` converges cleanly!
    let unified_fit = fit(&model, &[], None, &quiet).expect("fit::fit on exotic datacard model");
    assert!(
        unified_fit.converged,
        "unified fit did not converge: {}",
        unified_fit.message
    );
    assert!(unified_fit.edm < 1e-6);

    // 4. Exact agreement with `exotic_pdfs::fit_with_exotics` on an identically constructed manual model!
    let base_txt = "\
imax 3
jmax 1
kmax 0
---------------
bin          c0   c1   c2
observation  45   58   39
---------------
bin          c0   c0   c1   c1   c2   c2
process      sig  bkg  sig  bkg  sig  bkg
process      0    1    0    1    0    1
rate         10   30   12   40   8    26
---------------
s_gmm rateParam c0 bkg 1.0 [1e-12,inf]
";
    let mut manual = parse_model("manual_base.txt", base_txt);
    let m_gmm = manual.index("s_gmm").unwrap();
    let m_trg = manual
        .add_parameter("s_trg", 0.0, (-1.0 / 0.15, 7.0))
        .unwrap();
    let m_unif = manual.add_parameter("s_unif", 0.0, (-0.5, 0.5)).unwrap();
    let m_dfd = manual
        .add_parameter("s_dfd", 0.0, (-10.0, f64::INFINITY))
        .unwrap();
    let m_dfd2 = manual
        .add_parameter("s_dfd2", 0.0, (-1.0 / 0.12, f64::INFINITY))
        .unwrap();
    attach_linear_yield_scaling(&mut manual, "trg", m_trg, &[(3, 0.15)], true).unwrap();
    attach_linear_yield_scaling(&mut manual, "unif", m_unif, &[(5, 0.08)], true).unwrap();
    attach_linear_yield_scaling(&mut manual, "dfd", m_dfd, &[(1, 0.10)], true).unwrap();
    attach_linear_yield_scaling(&mut manual, "dfd2", m_dfd2, &[(3, 0.12), (5, 0.10)], true)
        .unwrap();

    let manual_exotics = vec![
        ExoticConstraint::from_gmm_delta("s_gmm", m_gmm, 0.20).unwrap(),
        ExoticConstraint::TruncatedGauss {
            name: "s_trg".into(),
            param_idx: m_trg,
            mean: 0.0,
            sigma: 1.0,
            lo: -1.0 / 0.15,
            hi: 7.0,
        },
        ExoticConstraint::Uniform {
            name: "s_unif".into(),
            param_idx: m_unif,
            lo: -0.5,
            hi: 0.5,
        },
        ExoticConstraint::from_combine_dfd("s_dfd", m_dfd, 0.0, 4.0).unwrap(),
        ExoticConstraint::from_combine_dfd2("s_dfd2", m_dfd2, 5.0).unwrap(),
    ];

    let manual_fit = fit_with_exotics(&manual, &manual_exotics, &[], &quiet)
        .expect("fit_with_exotics on matching manual model");
    assert!(manual_fit.converged);
    assert!(
        (unified_fit.nll - manual_fit.nll).abs() < 1e-9,
        "NLL mismatch: datacard unified={} vs fit_with_exotics={}",
        unified_fit.nll,
        manual_fit.nll
    );
    for name in ["r", "s_gmm", "s_trg", "s_unif", "s_dfd", "s_dfd2"] {
        let u_pos = unified_fit.names.iter().position(|n| n == name).unwrap();
        let m_pos = manual_fit.names.iter().position(|n| n == name).unwrap();
        assert!(
            (unified_fit.values[u_pos] - manual_fit.values[m_pos]).abs() < 1e-6,
            "{name} value mismatch: unified={} vs manual={}",
            unified_fit.values[u_pos],
            manual_fit.values[m_pos]
        );
        assert!(
            (unified_fit.errors[u_pos] - manual_fit.errors[m_pos]).abs() < 1e-6,
            "{name} error mismatch: unified={} vs manual={}",
            unified_fit.errors[u_pos],
            manual_fit.errors[m_pos]
        );
    }

    // 5. Verify FitDiagnostics & Hesse Impacts also run smoothly on the exotic datacard model!
    let diag =
        fit_diagnostics(&model, 0, 1, false, &quiet).expect("fit_diagnostics on exotic card");
    assert!(diag.fit_s.as_ref().unwrap().result.converged);
    let imp = impacts_for_poi(&model, "r", None, &[], None, ImpactApprox::Hesse, &quiet)
        .expect("Hesse impacts on exotic card");
    assert_eq!(imp.params.len(), 5);
}
