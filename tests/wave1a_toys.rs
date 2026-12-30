//! Wave 1A regression test suite for Area 05 (Toys, HybridNew, Feldman-Cousins, GoF,
//! MultiDimFit, ChannelCompatibilityCheck, and Bayesian inference):
//! covers TOY-01, 03, 05, 06, 07, 08, 09, 10, 12, 13, 15, 16, 17, 18, 19, 20, 21, 22, 23.

use std::path::PathBuf;
use std::process::Command;

use hep_combine::bayesian::{
    bayesian_simple, bayesian_toy_mc, markov_chain_mc, BayesianOptions, IntervalKind, McmcOptions,
    PriorKind, ProposalKind,
};
use hep_combine::ccc::{channel_compatibility_check, CccOptions};
use hep_combine::datacard::parse;
use hep_combine::formula;
use hep_combine::gof_extra::{
    ad_statistic, run_gof_extra_with_expect_signal, GofAlgorithm, GofExtraOptions,
};
use hep_combine::model::{Model, YieldScale};
use hep_combine::multidim::{count_nan_grid_cells, multi_dim_fit, MultiDimAlgo, MultiDimOptions};
use hep_combine::quiet;
use hep_combine::toys::{
    eval_hypo_test, evaluate_test_stat, feldman_cousins_1d, generate_batch_script,
    generate_toys_at_pois_with_policy, hybrid_new_limit, hybrid_new_significance, load_grid,
    save_grid, BatchBackend, BatchConfig, FeldmanCousinsOptions, HybridNewGrid, HybridNewOptions,
    HybridRule, HypoTestPoint, OtherPoisPolicy, StopReason, TailDirection, TestStatKind, ToyMode,
};

fn model_from_card(text: &str) -> Model {
    let card = parse("wave1a.txt", text).expect("valid datacard");
    Model::new(&card, None).expect("valid model")
}

fn temp_dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("hep_combine_wave1a_{tag}_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("create temp dir");
    dir
}

/// repro/toys-limits/cdef0.txt: n = 2, b = 10, s = 1, no nuisances.
/// Exact 95% CLs limit is r < 3.552; exact CLb = P(Pois(10) <= 2) = 0.002769.
const CARD_CDEF0: &str = "\
imax 1
jmax 1
kmax 0
------------
bin b1
observation 2
------------
bin      b1   b1
process  sig  bkg
process  0    1
rate     1.0  10.0
";

/// repro/toys-limits/c1.txt: n = 3, b = 3, s = 1, no nuisances.
/// Published 90% FC upper limit = 4.42; exact 95% CLs limit = 5.395.
const CARD_C1: &str = "\
imax 1
jmax 1
kmax 0
------------
bin b1
observation 3
------------
bin      b1   b1
process  sig  bkg
process  0    1
rate     1.0  3.0
";

/// repro/toys-limits/c8.txt: n = 8, b = 3, s = 1, no nuisances.
/// Published 90% FC interval = [1.51, 10.99]; r_hat = 5.0.
const CARD_C8: &str = "\
imax 1
jmax 1
kmax 0
------------
bin b1
observation 8
------------
bin      b1   b1
process  sig  bkg
process  0    1
rate     1.0  3.0
";

/// repro/toys-limits/c10.txt: n = 10, b = 3, s = 1, no nuisances.
/// Exact p0 = 0.00110, Z = 3.06.
const CARD_C10: &str = "\
imax 1
jmax 1
kmax 0
------------
bin b1
observation 10
------------
bin      b1   b1
process  sig  bkg
process  0    1
rate     1.0  3.0
";

/// repro/toys-limits/c3.txt: n = 12, s = 2, b = 10, 3 lnN nuisances.
/// 60-node GH reference flat UL95 = 6.3733.
const CARD_C3: &str = "\
imax 1
jmax 1
kmax 3
------------
bin b1
observation 12
------------
bin      b1   b1
process  sig  bkg
process  0    1
rate     2.0  10.0
------------
lumi lnN 1.10 1.10
eff  lnN 1.20 -
bnorm lnN - 1.30
";

/// repro/toys-limits/c3cr.txt: SR + CR constraining bnorm, 3 lnN nuisances.
/// Reference flat UL95 = 4.3841; ref log Z (normalized priors, no factorials) = 17862.55.
const CARD_C3CR: &str = "\
imax 2
jmax 1
kmax 3
------------
bin sr cr
observation 12 2600
------------
bin      sr   sr   cr  cr
process  sig  bkg  sig bkg
process  0    1    0   1
rate     2.0  10.0 0.0 2000.0
------------
lumi lnN 1.02 1.02 - 1.02
eff  lnN 1.20 -  - -
bnorm lnN - 1.50 - 1.50
";

// =========================================================================
// 1. TOY-01 & TOY-20: HybridNew CLb == 0 -> NaN, adaptive B-only toys, StopReason
// =========================================================================

#[test]
fn toy01_zero_clb_returns_nan_and_valid_cls_is_uncapped() {
    // k_b == 0 -> CLs MUST be NaN (never 0.0 = false exclusion).
    let pt_zero_clb = HypoTestPoint::from_samples(
        1.0,
        10.0,
        vec![1.0, 2.0, 3.0],
        vec![0.0, 1.0, 2.0, 3.0],
        TailDirection::Right,
    );
    assert_eq!(pt_zero_clb.clb, 0.0);
    assert!(
        pt_zero_clb.cls.is_nan(),
        "CLs must be NaN when CLb = 0, got {}",
        pt_zero_clb.cls
    );
    assert!(
        pt_zero_clb.cls_err.is_nan(),
        "CLs_err must be NaN when CLb = 0, got {}",
        pt_zero_clb.cls_err
    );

    // Valid CLs > 1.0 is NOT capped at 1.0 (matches RooStats).
    let pt_above_one = HypoTestPoint::from_samples(
        0.5,
        1.0,
        vec![2.0, 3.0, 4.0, 5.0],
        vec![0.0, 0.0, 0.0, 2.0],
        TailDirection::Right,
    );
    assert!((pt_above_one.clsb - 1.0).abs() < 1e-12);
    assert!((pt_above_one.clb - 0.25).abs() < 1e-12);
    assert!(
        (pt_above_one.cls - 4.0).abs() < 1e-12,
        "valid CLs must not be capped at 1.0, got {}",
        pt_above_one.cls
    );
}

#[test]
fn toy01_cdef0_deficit_resolves_instead_of_collapsing_across_seeds() {
    let model = model_from_card(CARD_CDEF0);
    // Exact 95% CLs limit on cdef0.txt (n=2, b=10, s=1) is r < 3.552.
    // Previously seeds 1..6 collapsed to 0.00026..1.89 because CLb = 0 was treated as CLs = 0!
    let mut limits = Vec::new();
    for seed in 1u64..=6 {
        let res = hybrid_new_limit(
            &model,
            &HybridNewOptions::default()
                .with_test_stat(TestStatKind::Lhc)
                .with_toy_mode(ToyMode::NoSystematics)
                .with_rule(HybridRule::Cls)
                .with_cl(0.95)
                .with_toys_per_point(500)
                .with_seed(seed)
                .with_r_min(0.0)
                .with_r_max(20.0),
            &quiet,
        )
        .unwrap_or_else(|e| panic!("cdef0 seed {seed} failed unexpectedly: {e}"));

        assert!(
            res.converged,
            "cdef0 seed {seed}: expected converged=true (stop_reason={:?}), got limit {}",
            res.stop_reason, res.observed
        );
        assert!(
            res.observed > 2.0 && res.observed < 5.5,
            "cdef0 seed {seed}: limit {} collapsed or diverged from exact 3.552 (err={})",
            res.observed,
            res.observed_err
        );
        limits.push(res.observed);
    }
    let mean: f64 = limits.iter().sum::<f64>() / limits.len() as f64;
    assert!(
        (mean - 3.552).abs() < 0.75,
        "cdef0 mean across seeds 1..6 = {mean:.3} (limits={limits:?}), expected ~3.552"
    );
}

#[test]
fn toy01_unresolvable_extreme_deficit_errors_instead_of_false_exclusion() {
    // n = 0, b = 50 -> exact CLb = e^-50 ~ 2e-22: impossible to resolve with finite B-only toys.
    let card = "\
imax 1
jmax 1
kmax 0
bin b1
observation 0
bin b1 b1
process sig bkg
process 0 1
rate 1.0 50.0
";
    let model = model_from_card(card);
    let err = hybrid_new_limit(
        &model,
        &HybridNewOptions::default()
            .with_test_stat(TestStatKind::Lhc)
            .with_toy_mode(ToyMode::NoSystematics)
            .with_rule(HybridRule::Cls)
            .with_toys_per_point(40)
            .with_seed(7)
            .with_r_min(0.0)
            .with_r_max(20.0),
        &quiet,
    )
    .expect_err("unresolvable CLb = 0 must return Err, never silently exclude");
    assert!(
        err.contains("CLb = 0") || err.contains("NaN"),
        "expected clear CLb = 0 message, got: {err}"
    );
}

#[test]
fn toy20_bracket_tight_sets_converged_true_with_explicit_stop_reason() {
    let model = model_from_card(CARD_C1);
    // Request impossibly tiny cls_acc = 1e-6 with small toy budget so the loop terminates on
    // `half_bracket <= 0.25 * dr_req`: MUST set `converged = true` and `StopReason::BracketTight`!
    let res = hybrid_new_limit(
        &model,
        &HybridNewOptions::default()
            .with_test_stat(TestStatKind::Lhc)
            .with_toy_mode(ToyMode::NoSystematics)
            .with_rule(HybridRule::Cls)
            .with_cl(0.95)
            .with_toys_per_point(150)
            .with_cls_acc(1e-6)
            .with_r_abs_acc(0.0)
            .with_r_rel_acc(0.05)
            .with_seed(42)
            .with_r_min(0.0)
            .with_r_max(20.0)
            .with_max_iters(30),
        &quiet,
    )
    .expect("hybrid_new_limit succeeds");
    assert!(
        res.converged,
        "bracket_tight exit must set converged=true, got stop_reason={:?}",
        res.stop_reason
    );
    assert_eq!(res.stop_reason, StopReason::BracketTight);
    assert_eq!(res.stop_reason.as_str(), "bracket_tight");
}

// =========================================================================
// 2. TOY-03: batch-script merge command actually exists and executes
// =========================================================================

#[test]
fn toy03_batch_script_merge_command_executes_successfully() {
    let dir = temp_dir("toy03_batch");
    let out_dir = dir.join("grids");
    std::fs::create_dir_all(&out_dir).unwrap();

    let model = model_from_card(CARD_C1);
    let eval_opts = HybridNewOptions::default()
        .with_test_stat(TestStatKind::Lhc)
        .with_toy_mode(ToyMode::NoSystematics)
        .with_rule(HybridRule::Cls)
        .with_toys_per_point(300)
        .with_full_b_toys(true)
        .with_seed(101);

    // Write two worker grid files matching the batch manifest naming convention.
    for (ri, &r_val) in [2.0_f64, 8.0_f64].iter().enumerate() {
        let mut g = HybridNewGrid::new(TestStatKind::Lhc, ToyMode::NoSystematics);
        g.insert(eval_hypo_test(&model, r_val, &eval_opts).unwrap());
        let p = out_dir.join(format!("camp_r{ri:03}_j000_s1000.json"));
        save_grid(&g, &p).unwrap();
    }

    let bin = env!("CARGO_BIN_EXE_hep-combine").to_string();
    let cfg = BatchConfig {
        datacard: "c1.txt".into(),
        job_name: "camp".into(),
        output_dir: out_dir.to_string_lossy().into_owned(),
        r_values: vec![2.0, 8.0],
        toys_per_job: 300,
        jobs_per_point: 1,
        binary: bin,
        ..BatchConfig::default()
    };
    let bundle = generate_batch_script(BatchBackend::Slurm, &cfg).unwrap();
    assert!(!bundle.merge_command.contains("hybrid-grid"));

    let status = Command::new("sh")
        .arg("-c")
        .arg(&bundle.merge_command)
        .output()
        .expect("execute emitted merge_command");
    assert!(
        status.status.success(),
        "emitted merge_command failed!\ncmd: {}\nstdout: {}\nstderr: {}",
        bundle.merge_command,
        String::from_utf8_lossy(&status.stdout),
        String::from_utf8_lossy(&status.stderr)
    );
    let merged_path = out_dir.join("camp_merged.json");
    assert!(merged_path.is_file(), "merged grid JSON must be created");
    let merged = load_grid(&merged_path).unwrap();
    assert_eq!(merged.points.len(), 2);

    let _ = std::fs::remove_dir_all(&dir);
}

// =========================================================================
// 3. TOY-06 & TOY-10: Feldman-Cousins auto-extension, edge flags, bisection
// =========================================================================

#[test]
fn toy06_and_toy10_feldman_cousins_c8_auto_extends_and_flags_truncated_edges() {
    // (a) c8.txt (n=8, b=3, 90% CL, published [1.51, 10.99]) with default r_max = 5.0
    //     and model domain [0, 20]: auto-extends past 5 and recovers ~[1.51, 10.99]!
    let m8 = model_from_card(CARD_C8);
    let res_ext = feldman_cousins_1d(
        &m8,
        &FeldmanCousinsOptions {
            cl: 0.90,
            toys_per_point: 1200,
            toy_mode: ToyMode::NoSystematics,
            seed: 2026,
            points: 21,
            r_min: 0.0,
            r_max: 5.0,
            ..FeldmanCousinsOptions::default()
        },
        &quiet,
    )
    .expect("FC auto-extension on c8.txt");
    assert!(res_ext.converged, "expected converged after auto-extension");
    assert!(!res_ext.hit_lower_scan_edge);
    assert!(!res_ext.hit_upper_scan_edge);
    assert!(res_ext.warnings.is_empty());
    assert!(
        (res_ext.lower - 1.51).abs() < 0.20,
        "c8 lower = {}, expected ~1.51",
        res_ext.lower
    );
    assert!(
        (res_ext.upper - 10.99).abs() < 0.35,
        "c8 upper = {}, expected ~10.99",
        res_ext.upper
    );

    // (b) Model domain explicitly capped at [0, 5.0] (`--rMax 5`): cannot extend past domain,
    //     MUST mark hit_upper_scan_edge = true, converged = false, upper_err = NaN, non-empty warning!
    let mut m8_capped = model_from_card(CARD_C8);
    let poi = m8_capped.primary_poi();
    m8_capped.bounds[poi] = (0.0, 5.0);
    let res_cap = feldman_cousins_1d(
        &m8_capped,
        &FeldmanCousinsOptions {
            cl: 0.90,
            toys_per_point: 600,
            toy_mode: ToyMode::NoSystematics,
            seed: 2026,
            points: 11,
            r_min: 0.0,
            r_max: 5.0,
            ..FeldmanCousinsOptions::default()
        },
        &quiet,
    )
    .expect("FC capped scan returns truncated result");
    assert!(res_cap.at_upper_boundary);
    assert!(res_cap.hit_upper_scan_edge);
    assert!(!res_cap.converged);
    assert!(
        res_cap.upper_err.is_nan(),
        "truncated upper_err must be NaN, not 0"
    );
    assert!(!res_cap.warnings.is_empty());

    // (c) Artificial lower scan edge r_min = 3.0 > phys_lo = 0.0 on c8.txt -> hit_lower_scan_edge!
    let res_lo_edge = feldman_cousins_1d(
        &m8,
        &FeldmanCousinsOptions {
            cl: 0.90,
            toys_per_point: 600,
            toy_mode: ToyMode::NoSystematics,
            seed: 2026,
            points: 11,
            r_min: 3.0,
            r_max: 15.0,
            ..FeldmanCousinsOptions::default()
        },
        &quiet,
    )
    .expect("FC artificial lower edge");
    assert!(res_lo_edge.at_lower_boundary);
    assert!(res_lo_edge.hit_lower_scan_edge);
    assert!(!res_lo_edge.converged);
    assert!(res_lo_edge.lower_err.is_nan());

    // (d) TOY-10: c1.txt (n=3, b=3, 90% CL, published [0.00, 4.42]) with coarse step 0.25.
    //     Physical boundary r = 0 -> at_lower_boundary = true, hit_lower_scan_edge = false,
    //     lower_err = 0.0; bisection refinement recovers upper ~ 4.42 (previously biased low at 4.255).
    let m1 = model_from_card(CARD_C1);
    let res_c1 = feldman_cousins_1d(
        &m1,
        &FeldmanCousinsOptions {
            cl: 0.90,
            toys_per_point: 2000,
            toy_mode: ToyMode::NoSystematics,
            seed: 11,
            points: 41,
            r_min: 0.0,
            r_max: 10.0,
            ..FeldmanCousinsOptions::default()
        },
        &quiet,
    )
    .expect("FC c1.txt");
    assert!(res_c1.at_lower_boundary);
    assert!(
        !res_c1.hit_lower_scan_edge,
        "r=0 is physical lower boundary, not scan edge"
    );
    assert_eq!(res_c1.lower, 0.0);
    assert_eq!(res_c1.lower_err, 0.0);
    assert!(res_c1.converged);
    assert!(
        (res_c1.upper - 4.42).abs() < 0.15,
        "c1 FC 90% upper = {} +/- {}, expected ~4.42",
        res_c1.upper,
        res_c1.upper_err
    );
}

// =========================================================================
// 4. TOY-07: True LHCFC sign-flip statistic + LHC-feldman-cousins preset
// =========================================================================

#[test]
fn toy07_lhcfc_sign_flip_matches_live_combine_and_lhc_fc_preset_uses_pl_pmu() {
    // Verified live against CMS Combine on c8.txt (n=8, b=3, hat_r = 5.0):
    //   r = 2.0 (hat_r > r): Q_LHC = 0, Q_LHCFC = -1.52006, Q_Profile = +1.52006
    //   r = 8.0 (hat_r < r): Q_LHC = +0.90474, Q_LHCFC = +0.90474, Q_Profile = +0.90474
    let m8 = model_from_card(CARD_C8);
    let q_lhc_2 = evaluate_test_stat(&m8, TestStatKind::Lhc, 2.0).unwrap();
    let q_lhcfc_2 = evaluate_test_stat(&m8, TestStatKind::LhcFc, 2.0).unwrap();
    let q_prof_2 = evaluate_test_stat(&m8, TestStatKind::Profile, 2.0).unwrap();
    assert_eq!(q_lhc_2, 0.0);
    assert!(
        (q_lhcfc_2 - (-1.52006)).abs() < 1e-4,
        "Q_LHCFC(2) = {q_lhcfc_2}"
    );
    assert!(
        (q_prof_2 - 1.52006).abs() < 1e-4,
        "Q_Profile(2) = {q_prof_2}"
    );

    let q_lhc_8 = evaluate_test_stat(&m8, TestStatKind::Lhc, 8.0).unwrap();
    let q_lhcfc_8 = evaluate_test_stat(&m8, TestStatKind::LhcFc, 8.0).unwrap();
    let q_prof_8 = evaluate_test_stat(&m8, TestStatKind::Profile, 8.0).unwrap();
    assert!((q_lhc_8 - 0.90474).abs() < 1e-4);
    assert!((q_lhcfc_8 - 0.90474).abs() < 1e-4);
    assert!((q_prof_8 - 0.90474).abs() < 1e-4);

    // Alias mapping and Combine `--LHCmode LHC-feldman-cousins` preset (`PL` + `Pmu`).
    assert_eq!(TestStatKind::parse("sfpl").unwrap(), TestStatKind::LhcFc);
    assert_eq!(
        TestStatKind::parse("profilefc").unwrap(),
        TestStatKind::Profile
    );
    assert_eq!(TestStatKind::parse("fc").unwrap(), TestStatKind::Profile);
    let fc_preset = HybridNewOptions::lhc_feldman_cousins();
    assert_eq!(fc_preset.test_stat, TestStatKind::Profile);
    assert_eq!(fc_preset.rule, HybridRule::Pmu);
    assert_eq!(fc_preset.toy_mode, ToyMode::Frequentist);
}

// =========================================================================
// 5. TOY-05, TOY-12, TOY-15, TOY-21: GoF expectSignal, AD boundary, OtherPoisPolicy
// =========================================================================

#[test]
fn toy05_and_toy21_gof_extra_honors_expect_signal_for_ks_and_ad() {
    let card = "\
imax 5
jmax 1
kmax 1
bin          b1   b2   b3   b4   b5
observation  30   55   90   45   25
bin          b1   b1   b2   b2   b3   b3   b4   b4   b5   b5
process      sig  bkg  sig  bkg  sig  bkg  sig  bkg  sig  bkg
process      0    1    0    1    0    1    0    1    0    1
rate         1.0  28.0 2.0  52.0 15.0 72.0 2.0  43.0 1.0  24.0
lumi lnN     1.05 1.05 1.05 1.05 1.05 1.05 1.05 1.05 1.05 1.05
";
    let mut model = model_from_card(card);
    model.structure_mut().channel_of = vec!["ch1".into(); 5];
    let opts = GofExtraOptions {
        n_toys: 80,
        seed: 9,
        toy_mode: ToyMode::Frequentist,
        fixed_r: None,
        fit_toys: true,
        mass: 125.0,
        ..GofExtraOptions::default()
    };

    for algo in [
        GofAlgorithm::KolmogorovSmirnov,
        GofAlgorithm::AndersonDarling,
    ] {
        let r0 = run_gof_extra_with_expect_signal(&model, algo, &opts, Some(0.0), &quiet).unwrap();
        let r5 = run_gof_extra_with_expect_signal(&model, algo, &opts, Some(5.0), &quiet).unwrap();
        let mean0: f64 = r0.toy_values.iter().sum::<f64>() / r0.toy_values.len() as f64;
        let mean5: f64 = r5.toy_values.iter().sum::<f64>() / r5.toy_values.len() as f64;
        assert!(
            (mean0 - mean5).abs() > 1e-6,
            "{}: expect_signal=0 (mean={mean0}) and expect_signal=5 (mean={mean5}) must differ!",
            algo.as_str()
        );
    }
}

#[test]
fn toy12_other_pois_policy_distinguishes_fix_all_vs_fix_explicit_only() {
    let card = "\
imax 2
jmax 3
kmax 1
bin          ch1   ch2
observation  15    60
bin          ch1   ch1   ch2   ch2
process      sig1  bkg1  sig2  bkg2
process      0     1     0     1
rate         10.0  10.0  10.0  10.0
lumi lnN     1.05  1.05  1.05  1.05
";
    let mut model = model_from_card(card);
    let r1 = model.primary_poi();
    let r2 = model
        .add_parameter("r2".to_string(), 1.0, (0.0, 20.0))
        .unwrap();
    model.structure_mut().cell_yield_scale[2] = YieldScale::Param(r2);
    model.redefine_pois(vec![r1, r2]).unwrap();

    // ch2 observes 60 vs nominal 20 (r2_hat ~ 5.0):
    // - FixAllPois pins r2 = 1.0 -> ch2 mean toy counts ~ 20!
    // - FixExplicitOnly profiles r2 to ~5.0 -> ch2 mean toy counts ~ 60!
    let toys_all = generate_toys_at_pois_with_policy(
        &model,
        200,
        &[("r".into(), 0.0)],
        ToyMode::Frequentist,
        123,
        OtherPoisPolicy::FixAllPois,
    )
    .unwrap();
    let toys_exp = generate_toys_at_pois_with_policy(
        &model,
        200,
        &[("r".into(), 0.0)],
        ToyMode::Frequentist,
        123,
        OtherPoisPolicy::FixExplicitOnly,
    )
    .unwrap();

    let mean_ch2_all: f64 = toys_all.iter().map(|t| t.n_obs[1]).sum::<f64>() / 200.0;
    let mean_ch2_exp: f64 = toys_exp.iter().map(|t| t.n_obs[1]).sum::<f64>() / 200.0;
    assert!(
        (mean_ch2_all - 20.0).abs() < 6.0,
        "FixAllPois should pin r2=1 -> ch2 mean ~20, got {mean_ch2_all}"
    );
    assert!(
        (mean_ch2_exp - 60.0).abs() < 8.0,
        "FixExplicitOnly should profile r2~5 -> ch2 mean ~60, got {mean_ch2_exp}"
    );
}

#[test]
fn toy15_anderson_darling_skips_singular_boundary_bins_instead_of_returning_infinity() {
    // First bin has expected = 0.0 (so f_exp = 0.0) while n_obs = 2.0 (> 0):
    // previously returned f64::INFINITY and dropped extreme toys!
    let card = "\
imax 4
jmax 1
kmax 0
bin          b1   b2   b3   b4
observation  2    15   20   10
bin          b1   b1   b2   b2   b3   b3   b4   b4
process      sig  bkg  sig  bkg  sig  bkg  sig  bkg
process      0    1    0    1    0    1    0    1
rate         0.0  0.0  1.0  14.0 1.0  19.0 1.0  9.0
";
    let card_parsed = hep_combine::datacard::parse_with_options(
        "wave1a.txt",
        card,
        hep_combine::datacard::ParseOptions {
            allow_no_background: true,
            ..hep_combine::datacard::ParseOptions::default()
        },
    )
    .expect("valid datacard");
    let mut model = Model::new(&card_parsed, None).expect("build model");
    model.structure_mut().channel_of = vec!["ch1".into(); 4];
    let p = model.nominal(1.0);
    let ad = ad_statistic(&model, &p).expect("AD evaluates cleanly");
    assert!(
        ad.combined.is_finite() && ad.combined >= 0.0,
        "AD must skip singular boundary bins and remain finite, got {}",
        ad.combined
    );
}

// =========================================================================
// 6. TOY-08, TOY-16, TOY-22, TOY-23: BayesianSimple, log Z, 1/sqrt(r), MCMC
// =========================================================================

#[test]
fn toy08_bayesian_simple_matches_60node_gh_ref_on_c3_and_c3cr_and_unifies_log_z() {
    // c3.txt: 60-node GH reference flat UL95 = 6.3733
    let m3 = model_from_card(CARD_C3);
    let opts = BayesianOptions {
        cl: 0.95,
        r_min: 0.0,
        r_max: 30.0,
        prior: PriorKind::Flat,
        interval: IntervalKind::UpperLimit,
        n_grid: 200,
        ..BayesianOptions::default()
    };
    let res3 = bayesian_simple(&m3, &opts, &quiet).expect("BayesianSimple c3");
    let rel3 = (res3.upper - 6.3733).abs() / 6.3733;
    assert!(
        rel3 < 1e-3,
        "c3 BayesianSimple UL95 = {:.6} vs ref 6.3733 (rel err {:.4}%)",
        res3.upper,
        rel3 * 100.0
    );

    // c3cr.txt: reference flat UL95 = 4.3841, normalized-prior log Z = 17862.55
    let m3cr = model_from_card(CARD_C3CR);
    let res3cr = bayesian_simple(&m3cr, &opts, &quiet).expect("BayesianSimple c3cr");
    let rel3cr = (res3cr.upper - 4.3841).abs() / 4.3841;
    assert!(
        rel3cr < 1e-3,
        "c3cr BayesianSimple UL95 = {:.6} vs ref 4.3841 (rel err {:.4}%)",
        res3cr.upper,
        rel3cr * 100.0
    );
    // Exact normalized-prior log Z from repro/toys-limits/refz.py = 17859.797173
    // (unified with BayesianToyMC's normalized nuisance priors!).
    assert!(
        (res3cr.log_evidence - 17859.7972).abs() < 1e-2,
        "c3cr BayesianSimple log Z = {:.6}, expected ref 17859.7972",
        res3cr.log_evidence
    );

    // Unified log Z convention: BayesianSimple and BayesianToyMC agree on c3.txt!
    let toy_opts = BayesianOptions {
        n_toys: 8000,
        n_tries: 8,
        seed: 77,
        ..opts
    };
    let toymc3 = bayesian_toy_mc(&m3, &toy_opts, &quiet).expect("BayesianToyMC c3");
    assert!(
        (res3.log_evidence - toymc3.log_evidence).abs() < 0.05,
        "unified log Z mismatch: simple = {:.5} vs toymc = {:.5}",
        res3.log_evidence,
        toymc3.log_evidence
    );
}

#[test]
fn toy16_prior_kind_parses_combine_inv_sqrt_alias() {
    assert_eq!(PriorKind::parse("1/sqrt(r)").unwrap(), PriorKind::Jeffreys);
    assert_eq!(
        PriorKind::parse(" 1 / sqrt(r) ").unwrap(),
        PriorKind::Jeffreys
    );
    assert_eq!(PriorKind::parse("jeffreys").unwrap(), PriorKind::Jeffreys);
    assert_eq!(PriorKind::parse("flat").unwrap(), PriorKind::Flat);
    assert_eq!(PriorKind::parse("1/r").unwrap(), PriorKind::LogUniform);
}

#[test]
fn toy23_bayesian_simple_handles_unconstrained_rateparam_at_extreme_scales() {
    // Control region determines unconstrained rateParam `sf_hi` ~ 1000 (+/- 20) and SR depends on it.
    // Previously a fixed +/- 8 absolute window completely missed the likelihood peak at 1000!
    let card_hi = "\
imax 2
jmax 1
kmax 0
bin          sr   cr
observation  12   2500
bin          sr   sr   cr   cr
process      sig  bkg  sig  bkg
process      0    1    0    1
rate         2.0  0.01 0.0  2.5
sf_hi rateParam * bkg 1000.0 [100.0,3000.0]
";
    let m_hi = model_from_card(card_hi);
    let opts = BayesianOptions {
        cl: 0.95,
        r_min: 0.0,
        r_max: 20.0,
        prior: PriorKind::Flat,
        interval: IntervalKind::UpperLimit,
        n_grid: 150,
        ..BayesianOptions::default()
    };
    let res_hi = bayesian_simple(&m_hi, &opts, &quiet).expect("BayesianSimple scale=1000");
    // Expected SR bkg = 0.01 * 1000 = 10.0 (+/- ~2%), obs = 12, s = 2 -> UL95 ~ 5.0..5.5!
    assert!(
        res_hi.upper > 4.2 && res_hi.upper < 6.0 && res_hi.log_evidence.is_finite(),
        "scale=1000 unconstrained nuisance UL95 = {}, logZ = {}",
        res_hi.upper,
        res_hi.log_evidence
    );

    // Opposite extreme: unconstrained rateParam `sf_lo` ~ 0.001 (+/- 2e-5).
    let card_lo = "\
imax 2
jmax 1
kmax 0
bin          sr   cr
observation  12   2500
bin          sr   sr    cr   cr
process      sig  bkg   sig  bkg
process      0    1     0    1
rate         2.0  10000 0.0  2500000
sf_lo rateParam * bkg 0.001 [0.0001,0.01]
";
    let m_lo = model_from_card(card_lo);
    let res_lo = bayesian_simple(&m_lo, &opts, &quiet).expect("BayesianSimple scale=0.001");
    assert!(
        (res_lo.upper - res_hi.upper).abs() < 0.02,
        "reparameterization scale=0.001 ({}) vs scale=1000 ({}) must agree!",
        res_lo.upper,
        res_hi.upper
    );
}

#[test]
fn toy22_mcmc_diagnostics_rank_rhat_tail_ess_and_monotone_quantile_mcse() {
    // Use 4 x 4000 draws so the 95% tail-quantile MCSE stays well inside the cross-platform
    // tolerance across Apple arm64 and Linux x86_64 libm leapfrog trajectories.
    let m3 = model_from_card(CARD_C3);
    let hmc = markov_chain_mc(
        &m3,
        &McmcOptions {
            cl: 0.95,
            r_min: 0.0,
            r_max: 30.0,
            proposal: ProposalKind::PreconditionedHmc,
            n_chains: 4,
            n_samples: 4000,
            burn_in: 800,
            seed: 42,
            ..McmcOptions::default()
        },
        &quiet,
    )
    .expect("HMC c3");
    let mh = markov_chain_mc(
        &m3,
        &McmcOptions {
            cl: 0.95,
            r_min: 0.0,
            r_max: 30.0,
            proposal: ProposalKind::MetropolisHastings,
            n_chains: 4,
            n_samples: 4000,
            burn_in: 800,
            seed: 42,
            ..McmcOptions::default()
        },
        &quiet,
    )
    .expect("MH c3");

    assert!(
        hmc.max_split_rhat < 1.02,
        "HMC rank split-Rhat = {}",
        hmc.max_split_rhat
    );
    assert!(hmc.ess_tail > 400.0, "HMC tail ESS = {}", hmc.ess_tail);
    assert!(
        hmc.min_ess_tail > 200.0,
        "HMC min tail ESS = {}",
        hmc.min_ess_tail
    );
    let upper_tol = 0.25_f64.max(5.0 * hmc.limit_err);
    assert!(
        (hmc.upper - 6.3733).abs() < upper_tol,
        "HMC upper = {} (mcse = {}, tol = {upper_tol})",
        hmc.upper,
        hmc.limit_err
    );
    assert!(
        hmc.ess > mh.ess,
        "HMC ESS ({}) should exceed MH ESS ({})",
        hmc.ess,
        mh.ess
    );
    assert!(
        hmc.limit_err < mh.limit_err,
        "HMC quantile MCSE ({:.5}) must be smaller than lower-ESS MH MCSE ({:.5})",
        hmc.limit_err,
        mh.limit_err
    );
}

// =========================================================================
// 7. TOY-09: Zero-tail HybridNew significance marks lower bound cleanly
// =========================================================================

#[test]
fn toy09_zero_tail_significance_is_marked_lower_bound_without_symmetric_err() {
    // c10.txt: n = 10, b = 3 (exact p0 = 0.00110, Z = 3.06).
    // With 200 toys and seed 1, expected hits = 0.22 -> k_tail = 0.
    let m10 = model_from_card(CARD_C10);
    let mut found_zero = false;
    for seed in 1u64..=10 {
        let sig = hybrid_new_significance(
            &m10,
            &HybridNewOptions::default()
                .with_test_stat(TestStatKind::Mlz)
                .with_toy_mode(ToyMode::NoSystematics)
                .with_toys_per_point(200)
                .with_seed(seed),
        )
        .unwrap();
        if sig.k_tail == 0 {
            found_zero = true;
            assert!(sig.is_lower_bound);
            assert!(sig.is_lower_bound());
            assert_eq!(sig.p_value, 0.0);
            assert!(sig.p_upper > 0.0 && sig.p_upper < 0.05);
            assert!(sig.p_upper_95 > sig.p_upper);
            assert!(sig.z_lower > 2.0 && sig.z_lower < 3.2);
            assert!(sig.z_symmetric_err.is_none());
            let line = sig.format_summary(false);
            assert!(
                line.contains('>'),
                "expected lower-bound '>' in summary: {line}"
            );
            assert!(
                line.contains("0 of 200"),
                "expected '0 of 200' in summary: {line}"
            );
            assert!(
                !line.contains("+/-"),
                "zero-tail summary must not show '+/-': {line}"
            );
            let j = sig.to_json();
            assert_eq!(j["is_lower_bound"], true);
            assert!(j["significance_err"].is_null());
            break;
        }
    }
    assert!(
        found_zero,
        "expected at least one seed on c10.txt (200 toys) to have k_tail == 0"
    );
}

// =========================================================================
// 8. TOY-13, TOY-18, TOY-19: MultiDimFit deeper-min passes, contour NaNs, Cross rows
// =========================================================================

#[test]
fn toy19_cross_defaults_to_combine_axis_rows_and_opt_in_diagonals() {
    let card = "\
imax 2
jmax 3
kmax 0
bin          ch1   ch2
observation  20    30
bin          ch1   ch1   ch2   ch2
process      sig1  bkg1  sig2  bkg2
process      0     1     0     1
rate         10.0  10.0  10.0  20.0
";
    let mut model = model_from_card(card);
    let r1 = model.primary_poi();
    let r2 = model
        .add_parameter("r2".to_string(), 1.0, (-5.0, 10.0))
        .unwrap();
    model.bounds[r1] = (-5.0, 10.0);
    model.structure_mut().cell_yield_scale[2] = YieldScale::Param(r2);
    model.redefine_pois(vec![r1, r2]).unwrap();

    let res_default = multi_dim_fit(
        &model,
        &MultiDimOptions::default()
            .with_algo(MultiDimAlgo::Cross)
            .with_cl(0.68),
        &quiet,
    )
    .unwrap();
    assert_eq!(
        res_default.points.len(),
        5,
        "default Cross must emit 1 + 2K = 5 rows"
    );

    let res_diag = multi_dim_fit(
        &model,
        &MultiDimOptions::default()
            .with_algo(MultiDimAlgo::Cross)
            .with_cl(0.68)
            .with_include_diagonal_rays(true),
        &quiet,
    )
    .unwrap();
    assert_eq!(
        res_diag.points.len(),
        9,
        "opt-in diagonal Cross must emit 1 + 4 + 4 = 9 rows"
    );
}

#[test]
fn toy18_contour2d_counts_nan_cells_and_reports_zero_on_clean_model() {
    assert_eq!(
        count_nan_grid_cells(&[0.0, f64::NAN, 1.5, f64::INFINITY]),
        2
    );
    let card = "\
imax 2
jmax 3
kmax 0
bin          ch1   ch2
observation  20    30
bin          ch1   ch1   ch2   ch2
process      sig1  bkg1  sig2  bkg2
process      0     1     0     1
rate         10.0  10.0  10.0  20.0
";
    let mut model = model_from_card(card);
    let r1 = model.primary_poi();
    let r2 = model
        .add_parameter("r2".to_string(), 1.0, (-2.0, 6.0))
        .unwrap();
    model.bounds[r1] = (-2.0, 6.0);
    model.structure_mut().cell_yield_scale[2] = YieldScale::Param(r2);
    model.redefine_pois(vec![r1, r2]).unwrap();

    let res = multi_dim_fit(
        &model,
        &MultiDimOptions::default()
            .with_algo(MultiDimAlgo::Contour2D)
            .with_contour_grid_points(Some(11)),
        &quiet,
    )
    .unwrap();
    assert_eq!(res.contour_nan_cells, 0);
    assert!(!res.contours.is_empty());
}

#[test]
fn toy13_multidim_singles_reruns_to_stabilize_on_deeper_minimum() {
    // Bimodal rateParam with barrier at r = 2.0 and two equal global minima at r = 1.0 and r = 3.0.
    // With `skip_initial_fit = true` at the barrier r = 2.0, pass 0 discovers a strictly deeper
    // point and reruns Singles cleanly so `singles_intervals[0].best` ALWAYS matches the updated
    // minimum (never stale!), AND with `skip_initial_fit = false` starting from a shallow local
    // minimum at r = 0.2 of an asymmetric double-well, Singles polishes the deeper global minimum.
    let card = "\
imax 1
jmax 1
kmax 0
bin A
observation 60
bin A A
process sig bkg
process 0 1
rate 1e-6 40
kA rateParam A bkg (1+0.5*(@0-2)*(@0-2)) r
";
    let mut model = model_from_card(card);
    let poi = model.primary_poi();
    model.bounds[poi] = (0.0, 4.0);
    model.initial[poi] = 2.0; // local barrier where NLL is high
    let res = multi_dim_fit(
        &model,
        &MultiDimOptions::default()
            .with_algo(MultiDimAlgo::Singles)
            .with_skip_initial_fit(true),
        &quiet,
    )
    .expect("Singles reruns from discovered deeper minimum and stabilizes");
    let best_r = res.best_poi_values[0];
    assert!(
        (best_r - 2.0).abs() > 0.5,
        "expected Singles rerun to move off the r=2.0 barrier, got {best_r}"
    );
    assert!(!res.warnings.is_empty(), "expected deeper-minimum warning");
    assert!(!res.singles_intervals.is_empty());
    assert!(
        (res.singles_intervals[0].best - best_r).abs() < 1e-4,
        "singles interval best ({}) must match updated global minimum ({best_r}), never stale!",
        res.singles_intervals[0].best
    );

    // Asymmetric double-well where initial fit at r = 0.0 lands in shallow local minimum
    // (expected = 50 vs obs = 60) while deeper global minimum sits at r = 3.0 (expected = 60):
    // bkg(r) = 50 - 6*(r-0.5)^2 + 2.5*(r-0.5)^3? Simpler: 50 + 10*exp(-4*(r-3)^2) - 2*exp(-4*r^2)
    // wait: with polynomial (r^4 - 6*r^3 + 9*r^2) = r^2*(r-3)^2 -> minima at r=0 and r=3!
    // Make r=3 deeper: expected = 56 + 4*(1 - 0.15*r^2*(r-3)^2 + 0.35*r):
    // Even simpler: bkg = 60 - 10 * ((r-3)^2) / (1 + (r-3)^2) -> minimum at r=3, flat plateau near r=0!
    let card_asym = "\
imax 1
jmax 1
kmax 0
bin A
observation 60
bin A A
process sig bkg
process 0 1
rate 1e-6 60
kA rateParam A bkg (0.85+0.15*exp(-3.0*(@0-3.0)*(@0-3.0))+0.05*exp(-3.0*@0*@0)) r
";
    let mut m_asym = model_from_card(card_asym);
    let p2 = m_asym.primary_poi();
    m_asym.bounds[p2] = (-0.5, 4.5);
    m_asym.initial[p2] = 0.0; // trapped in shallow local minimum near r = 0 (bkg = 54)
    let res2 = multi_dim_fit(
        &m_asym,
        &MultiDimOptions::default().with_algo(MultiDimAlgo::Singles),
        &quiet,
    )
    .expect("Singles discovers and polishes deeper minimum at r = 3.0");
    let best2 = res2.best_poi_values[0];
    assert!(
        (best2 - 3.0).abs() < 0.05,
        "expected polished global minimum at r = 3.0, got {best2}"
    );
    assert!(
        (res2.singles_intervals[0].best - best2).abs() < 1e-4,
        "singles interval best ({}) must equal polished global minimum ({best2})",
        res2.singles_intervals[0].best
    );
}

// =========================================================================
// 9. TOY-17: CCC model-structural ndof (data-independent!) + multiplicative scale composition
// =========================================================================

#[test]
fn toy17_ccc_ndof_is_data_independent_and_composes_expr_scales() {
    // (a) Data-independence of ndof: vary chB observation drastically (extreme deficit n=0 vs excess n=80)
    //     on a 3-channel card with structurally insensitive chC (s = 0.01, b = 25).
    //     ndof MUST remain 1 regardless of observed data (preserving EXT-32c without data-dependent df!).
    let make_card = |obs_b: f64| {
        format!(
            "\
imax 3
jmax 1
kmax 2
bin chA chB chC
observation 22 {obs_b} 30
bin chA chA chB chB chC chC
process sig bkg sig bkg sig bkg
process 0 1 0 1 0 1
rate 5 10 6 12 0.01 25
lumi lnN 1.05 1.05 1.05 1.05 1.05 1.05
bkgall lnN - 1.10 - 1.10 - 1.10
"
        )
    };
    let opts = CccOptions {
        r_min: 0.0,
        r_max: 20.0,
        ..CccOptions::default()
    };
    let res_norm =
        channel_compatibility_check(&model_from_card(&make_card(19.0)), &opts, &quiet).unwrap();
    let res_zero =
        channel_compatibility_check(&model_from_card(&make_card(0.0)), &opts, &quiet).unwrap();
    let res_high =
        channel_compatibility_check(&model_from_card(&make_card(80.0)), &opts, &quiet).unwrap();
    assert_eq!(
        res_norm.ndof, 1,
        "EXT-32c: structurally insensitive chC excluded"
    );
    assert_eq!(
        res_zero.ndof, res_norm.ndof,
        "ndof must not depend on observed data!"
    );
    assert_eq!(
        res_high.ndof, res_norm.ndof,
        "ndof must not depend on observed data!"
    );

    // (b) YieldScale::Expr composition: signal cells scaled by `r * 2.0` via Expr.
    //     Previously CCC overwrote YieldScale::Expr with bare YieldScale::Param, breaking nesting!
    let card_expr = "\
imax 2
jmax 1
kmax 1
bin chA chB
observation 30 22
bin chA chA chB chB
process sig bkg sig bkg
process 0 1 0 1
rate 5 10 5 10
lumi lnN 1.05 1.05 1.05 1.05
";
    let mut m_expr = model_from_card(card_expr);
    let r_idx = m_expr.primary_poi();
    let e_idx = m_expr
        .add_yield_expr("scaled_r", formula::parse("2.0 * @0").unwrap(), vec![r_idx])
        .unwrap();
    m_expr.structure_mut().cell_yield_scale[0] = YieldScale::Expr(e_idx);
    m_expr.structure_mut().cell_yield_scale[2] = YieldScale::Expr(e_idx);
    let res_expr = channel_compatibility_check(&m_expr, &opts, &quiet).unwrap();
    assert!(
        res_expr.nll_alternate <= res_expr.nll_nominal + 1e-6,
        "CCC alternate model must nest nominal Expr model: alt={} > nom={}",
        res_expr.nll_alternate,
        res_expr.nll_nominal
    );
    // chA observes 30 = 10 + 2*5*r_A -> r_A ~ 2.0 (NOT 4.0 from overwriting the factor of 2!).
    let ch_a = res_expr.channels.iter().find(|c| c.group == "chA").unwrap();
    assert!(
        (ch_a.r_hat - 2.0).abs() < 0.15,
        "chA r_hat = {}, expected ~2.0 (preserving 2.0 * r Expr scale!)",
        ch_a.r_hat
    );
}
