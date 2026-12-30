//! Comprehensive Wave 2 verification suite for `hep_combine::toys` and `hep_combine::plots::toys`:
//! - Toy generation (`Frequentist`, `PriorPredictive`, `NoSystematics`), JSON persistence, safe OOB
//!   `pick_toy`, and 100% bit-exact parallel determinism across varying `rayon` thread counts.
//! - All 6 CMS Combine test statistics (`LHC`, `LHCFC`, `Profile`, `LEP`, `TEV`, `MLZ`) verified
//!   against live Combine (`cascades-combine` oracle) and exact analytic identities.
//! - Massively parallel `HybridNew` (`CLs` & `Pmu`, `LHC`/`LEP`/`TEV`), Combine `main` (`684754e`)
//!   AND-convergence when $r \ll 1$, race-free grid merging, `--expectedFromGrid` bands, discovery
//!   significance, and HTCondor / Slurm batch campaign generation.
//! - 1D & 2D `FeldmanCousins` confidence belts (classic PRD 57 (1998) Table IV boundary limit at
//!   $n = 0$, interior two-sided transition, and 2-POI belt test).
//! - Gross–Vitells Look-Elsewhere Effect (`arXiv:1005.1891`): analytic formula, unsorted mass
//!   auto-sorting, arbitrary mass range above `999 GeV`, and toy-scan aggregation.
//! - Native zero-ROOT `plot_hypo_test` rendering to PNG, SVG, and PDF (`#[cfg(feature = "plots")]`).

use std::path::PathBuf;

use hep_combine::datacard::parse;
use hep_combine::model::{Model, YieldScale};
use hep_combine::toys::{
    chi2_to_one_sided_upcrossings, combine_half_scale, count_upcrossings, eval_hypo_test,
    evaluate_best_fit_poi, evaluate_test_stat, feldman_cousins_1d, feldman_cousins_2d,
    feldman_cousins_point, generate_batch_script, generate_toys, global_significance,
    hybrid_new_limit, hybrid_new_significance, is_converged, lee_from_observed_scan,
    lee_from_toy_scans, limit_accuracy, limit_from_grid, load_grid, load_toys, merge_grids,
    pick_toy, pick_toy_1based, save_grid, save_toys, BatchBackend, BatchConfig,
    FeldmanCousinsOptions, HybridNewGrid, HybridNewOptions, HybridRule, LeeInput, TailDirection,
    TestStatKind, ToyMode,
};

fn model_from_card(text: &str) -> Model {
    let card = parse("test.txt", text).expect("valid datacard");
    Model::new(&card, None).expect("valid model")
}

/// Exact card matched against live Combine in `cascades-combine` (`n=0, s=5, b=1, lumi lnN 1.10`).
const CARD_N0_LUMI: &str = "\
imax 1
jmax 1
kmax 1
bin          ch1
observation  0
bin          ch1   ch1
process      sig   bkg
process      0     1
rate         5.0   1.0
lumi lnN     1.10  1.10
";

/// Exact card matched against live Combine in `cascades-combine` (`n=2, s=5, b=1, lumi lnN 1.10`).
const CARD_N2_LUMI: &str = "\
imax 1
jmax 1
kmax 1
bin          ch1
observation  2
bin          ch1   ch1
process      sig   bkg
process      0     1
rate         5.0   1.0
lumi lnN     1.10  1.10
";

/// Zero-count pure Poisson card without systematics (`n=0, s=5, b=1`):
/// exact analytic 95% CLs upper limit is r = -ln(0.05)/5 = 0.59914645,
/// exact analytic Feldman-Cousins 90% CL (PRD 57, 1998, Table IV) is [0.0, 1.61/5 = 0.322].
const CARD_N0_STAT_ONLY: &str = "\
imax 1
jmax 1
kmax 0
bin          ch1
observation  0
bin          ch1   ch1
process      sig   bkg
process      0     1
rate         5.0   1.0
";

/// High-sensitivity zero-count card where true 95% CL limit is r ≈ 0.006 << 1
/// (exposes Combine v11.1.0's broken OR-stopping vs main 684754e AND-convergence!).
const CARD_TINY_R: &str = "\
imax 1
jmax 1
kmax 1
bin          ch1
observation  0
bin          ch1    ch1
process      sig    bkg
process      0      1
rate         500.0  1.0
lumi lnN     1.05   1.05
";

fn temp_path(name: &str) -> PathBuf {
    let mut p = std::env::temp_dir();
    p.push(format!(
        "hep_combine_wave2_toys_{}_{name}",
        std::process::id()
    ));
    p
}

// =========================================================================
// 1. Toy Generation, Parallel Reproducibility, Persistence & Safe Replay
// =========================================================================

#[test]
fn toy_generation_is_bit_reproducible_across_thread_counts() {
    let model = model_from_card(CARD_N2_LUMI);
    let pool1 = rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .build()
        .unwrap();
    let pool4 = rayon::ThreadPoolBuilder::new()
        .num_threads(4)
        .build()
        .unwrap();

    for mode in [
        ToyMode::Frequentist,
        ToyMode::PriorPredictive,
        ToyMode::NoSystematics,
    ] {
        let t1 = pool1.install(|| generate_toys(&model, 128, 1.2, mode, 424242).unwrap());
        let t4 = pool4.install(|| generate_toys(&model, 128, 1.2, mode, 424242).unwrap());
        assert_eq!(
            t1, t4,
            "toy ensemble diverged across thread counts for {mode:?}"
        );
        assert_eq!(t1.len(), 128);
        for (idx, toy) in t1.iter().enumerate() {
            assert_eq!(toy.index, idx);
            assert_eq!(toy.signal_strength, 1.2);
        }
    }
}

#[test]
fn toy_modes_obey_expected_frequentist_prior_and_statonly_statistics() {
    let card = "\
imax 1
jmax 1
kmax 1
bin          ch1
observation  50
bin          ch1   ch1
process      sig   bkg
process      0     1
rate         10.0  50.0
lumi lnN     1.30  1.30
";
    let model = model_from_card(card);
    let n = 4000;

    let freq = generate_toys(&model, n, 0.0, ToyMode::Frequentist, 777).unwrap();
    let prior = generate_toys(&model, n, 0.0, ToyMode::PriorPredictive, 777).unwrap();
    let stat = generate_toys(&model, n, 0.0, ToyMode::NoSystematics, 777).unwrap();

    // Frequentist fluctuates gobs around conditional MLE (~0 here) with unit variance (~1.0).
    let freq_gobs_mean: f64 = freq.iter().map(|t| t.gobs[0]).sum::<f64>() / n as f64;
    let freq_gobs_var: f64 = freq
        .iter()
        .map(|t| (t.gobs[0] - freq_gobs_mean).powi(2))
        .sum::<f64>()
        / (n - 1) as f64;
    assert!(
        freq_gobs_mean.abs() < 0.08,
        "frequentist gobs mean should be near 0, got {freq_gobs_mean}"
    );
    assert!(
        (freq_gobs_var - 1.0).abs() < 0.12,
        "frequentist gobs variance should be ~1.0, got {freq_gobs_var}"
    );

    // PriorPredictive keeps gobs fixed at nominal (0.0), while overdispersing n_obs relative to Poisson.
    assert!(prior.iter().all(|t| t.gobs[0] == 0.0));
    assert!(stat.iter().all(|t| t.gobs[0] == 0.0));

    let var_of = |toys: &[hep_combine::toys::ToyDataset]| -> f64 {
        let mean = toys.iter().map(|t| t.n_obs[0]).sum::<f64>() / toys.len() as f64;
        toys.iter()
            .map(|t| (t.n_obs[0] - mean).powi(2))
            .sum::<f64>()
            / (toys.len() - 1) as f64
    };
    let var_prior = var_of(&prior);
    let var_stat = var_of(&stat);
    // Poisson(50) has var ≈ 50; with 30% lnN prior, total var ≈ 50 + (0.3*50)^2 ≈ 275 >> 50!
    assert!(
        (var_stat - 50.0).abs() < 8.0,
        "NoSystematics variance should match Poisson(50), got {var_stat}"
    );
    assert!(
        var_prior > 2.5 * var_stat,
        "PriorPredictive variance ({var_prior}) should be much wider than stat-only ({var_stat})"
    );
}

#[test]
fn toy_json_persistence_and_safe_pick_toy() {
    let model = model_from_card(CARD_N2_LUMI);
    let toys = generate_toys(&model, 10, 0.75, ToyMode::Frequentist, 999).unwrap();

    let path = temp_path("toys_roundtrip.json");
    save_toys(&toys, &path).unwrap();
    let loaded = load_toys(&path).unwrap();
    let _ = std::fs::remove_file(&path);
    assert_eq!(toys.len(), loaded.len());
    for (a, b) in toys.iter().zip(&loaded) {
        assert_eq!(a.seed, b.seed);
        assert_eq!(a.index, b.index);
        assert_eq!(a.n_obs, b.n_obs);
        assert!((a.signal_strength - b.signal_strength).abs() < 1e-14);
        assert_eq!(a.gobs.len(), b.gobs.len());
        for (x, y) in a.gobs.iter().zip(&b.gobs) {
            assert!((x - y).abs() < 1e-14);
        }
        assert_eq!(a.bb_gobs.len(), b.bb_gobs.len());
        for (x, y) in a.bb_gobs.iter().zip(&b.bb_gobs) {
            assert!((x - y).abs() < 1e-14);
        }
    }

    // Safe 0-based pick_toy and 1-based pick_toy_1based (never panics on OOB!).
    assert_eq!(pick_toy(&loaded, 0).unwrap(), &loaded[0]);
    assert_eq!(pick_toy(&loaded, 9).unwrap(), &loaded[9]);
    assert!(pick_toy(&loaded, 10).is_err());
    assert!(pick_toy(&[], 0).is_err());

    assert_eq!(pick_toy_1based(&loaded, 1).unwrap(), &loaded[0]);
    assert_eq!(pick_toy_1based(&loaded, 10).unwrap(), &loaded[9]);
    assert!(pick_toy_1based(&loaded, 0).is_err());
    assert!(pick_toy_1based(&loaded, 11).is_err());

    // to_model transfers both observed counts and fluctuated global observables.
    let toy_model = pick_toy(&loaded, 3).unwrap().to_model(&model);
    assert_eq!(toy_model.n_obs, loaded[3].n_obs);
    assert_eq!(toy_model.gobs, loaded[3].gobs);
    assert_eq!(toy_model.bb_gobs, loaded[3].bb_gobs);
}

// =========================================================================
// 2. All 6 Combine Test Statistics vs Live Combine Oracle (`cascades-combine`)
// =========================================================================

#[test]
fn all_six_test_stats_match_live_combine_oracle() {
    let model = model_from_card(CARD_N2_LUMI);

    // Verified against live Combine `cascades-combine` on CARD_N2_LUMI (n=2, s=5, b=1, lumi=1.10, hat_r=0.2):
    // At r = 1.0 (hat_r < r):
    //   Combine LHC     = +3.46763778
    //   Combine Profile = +3.46763705
    //   Combine LEP     = -2.83296212 (Combine --onlyTestStat prints -2*qvar = +2.83296212; IR-15 q = 2*(NLL(0)-NLL(mu)))
    //   Combine TEV     = -2.70405108 (Combine --onlyTestStat prints -2*qvar = +2.70405108; IR-15 q = 2*(NLL(0)-NLL(mu)))
    //   Combine Sig     = 0.873834 => q_0 = 0.763586
    let q_lhc_1 = evaluate_test_stat(&model, TestStatKind::Lhc, 1.0).unwrap();
    let q_lhcfc_1 = evaluate_test_stat(&model, TestStatKind::LhcFc, 1.0).unwrap();
    let q_prof_1 = evaluate_test_stat(&model, TestStatKind::Profile, 1.0).unwrap();
    let q_lep_1 = evaluate_test_stat(&model, TestStatKind::Lep, 1.0).unwrap();
    let q_tev_1 = evaluate_test_stat(&model, TestStatKind::Tev, 1.0).unwrap();
    let q_mlz_1 = evaluate_test_stat(&model, TestStatKind::Mlz, 1.0).unwrap();

    assert!((q_lhc_1 - 3.467638).abs() < 1e-4, "LHC(1.0) = {q_lhc_1}");
    assert!(
        (q_lhcfc_1 - 3.467638).abs() < 1e-4,
        "LHCFC(1.0) = {q_lhcfc_1}"
    );
    assert!(
        (q_prof_1 - 3.467638).abs() < 1e-4,
        "Profile(1.0) = {q_prof_1}"
    );
    assert!((q_lep_1 - (-2.832962)).abs() < 1e-4, "LEP(1.0) = {q_lep_1}");
    assert!((q_tev_1 - (-2.704051)).abs() < 1e-4, "TEV(1.0) = {q_tev_1}");
    assert!(
        (q_mlz_1.sqrt() - 0.873834).abs() < 1e-4,
        "MLZ Z0 = {}",
        q_mlz_1.sqrt()
    );
    assert!((combine_half_scale(q_lhc_1) - 1.733819).abs() < 1e-4);

    // At r = 0.05 (hat_r = 0.2 > r = 0.05):
    //   Combine LHC     = 0.0
    //   Combine LHCFC   = -0.37496224 (signFlipDef = 2: negative when hat_r > mu, TOY-07)
    //   Combine Profile = +0.37496224 (non-negative two-sided profile LR used by LHC-feldman-cousins)
    //   Combine LEP     = +0.39257421 (positive: data is more signal-like than B-only!)
    //   Combine TEV     = +0.38862446
    let q_lhc_lo = evaluate_test_stat(&model, TestStatKind::Lhc, 0.05).unwrap();
    let q_lhcfc_lo = evaluate_test_stat(&model, TestStatKind::LhcFc, 0.05).unwrap();
    let q_prof_lo = evaluate_test_stat(&model, TestStatKind::Profile, 0.05).unwrap();
    let q_lep_lo = evaluate_test_stat(&model, TestStatKind::Lep, 0.05).unwrap();
    let q_tev_lo = evaluate_test_stat(&model, TestStatKind::Tev, 0.05).unwrap();

    assert_eq!(q_lhc_lo, 0.0, "LHC must zero when hat_r > mu");
    assert!(
        (q_lhcfc_lo - (-0.374962)).abs() < 1e-4,
        "LHCFC(0.05) = {q_lhcfc_lo}"
    );
    assert!(
        (q_prof_lo - 0.374962).abs() < 1e-4,
        "Profile(0.05) = {q_prof_lo}"
    );
    assert!((q_lep_lo - 0.392574).abs() < 1e-4, "LEP(0.05) = {q_lep_lo}");
    assert!((q_tev_lo - 0.388624).abs() < 1e-4, "TEV(0.05) = {q_tev_lo}");

    // BestFitSigmaTestStat helper gives exact hat_r = 0.2.
    let hat_r = evaluate_best_fit_poi(&model).unwrap();
    assert!((hat_r - 0.2).abs() < 1e-5, "hat_r = {hat_r}");

    // Tail directions & aliases.
    assert_eq!(TestStatKind::Lhc.tail_direction(), TailDirection::Right);
    assert_eq!(TestStatKind::LhcFc.tail_direction(), TailDirection::Right);
    assert_eq!(TestStatKind::Profile.tail_direction(), TailDirection::Right);
    assert_eq!(TestStatKind::Mlz.tail_direction(), TailDirection::Right);
    assert_eq!(TestStatKind::Lep.tail_direction(), TailDirection::Left);
    assert_eq!(TestStatKind::Tev.tail_direction(), TailDirection::Left);
    assert_eq!(TestStatKind::parse("SLR").unwrap(), TestStatKind::Lep);
    assert_eq!(TestStatKind::parse("ROPL").unwrap(), TestStatKind::Tev);
    assert_eq!(TestStatKind::parse("Atlas").unwrap(), TestStatKind::Lhc);
}

#[test]
fn test_stats_respect_physical_boundary_vs_unconstrained_profile_on_deficit() {
    let card = "\
imax 1
jmax 1
kmax 0
bin          ch1
observation  5
bin          ch1   ch1
process      sig   bkg
process      0     1
rate         5.0   10.0
";
    let mut model = model_from_card(card);
    let poi = model.primary_poi();
    let exact_nonneg = 2.0 * ((15.0 - 5.0 * 15.0_f64.ln()) - (10.0 - 5.0 * 10.0_f64.ln()));
    let exact_unconstrained = 2.0 * ((15.0 - 5.0 * 15.0_f64.ln()) - (5.0 - 5.0 * 5.0_f64.ln()));

    // With non-negative bounds [0, 20], LhcFc clamps hat_r >= 0 (baseline at r=0, nu=10).
    let q_lhcfc_nonneg = evaluate_test_stat(&model, TestStatKind::LhcFc, 1.0).unwrap();
    assert!((q_lhcfc_nonneg - exact_nonneg).abs() < 1e-6);

    // Allow negative r on the model: unconstrained hat_r = (5 - 10) / 5 = -1.0.
    model.bounds[poi] = (-1.5, 20.0);

    let q_mlz = evaluate_test_stat(&model, TestStatKind::Mlz, 0.0).unwrap();
    assert_eq!(
        q_mlz, 0.0,
        "discovery q0 must be 0 on a deficit (hat_r < 0)"
    );

    // REV-STAT-07.1a: when model.bounds[poi].0 < 0 (e.g. kappa_lambda / Wilson coefficients),
    // LhcFc respects the model's negative physical domain instead of hard-coding hat_r >= 0.
    let q_lhcfc_neg = evaluate_test_stat(&model, TestStatKind::LhcFc, 1.0).unwrap();
    let q_profile = evaluate_test_stat(&model, TestStatKind::Profile, 1.0).unwrap();
    assert!((q_lhcfc_neg - exact_unconstrained).abs() < 1e-6);
    assert!((q_profile - exact_unconstrained).abs() < 1e-6);
    assert!(q_profile > q_lhcfc_nonneg + 1.0);
}

// =========================================================================
// 3. HybridNew Engine: Oracle Parity, AND-Convergence (r << 1), Grid Merge & Batch
// =========================================================================

#[test]
fn hybrid_new_zero_count_stat_only_recovers_exact_rule_of_three() {
    let model = model_from_card(CARD_N0_STAT_ONLY);
    let exact_r95 = -(0.05_f64.ln()) / 5.0; // 0.59914645

    for (ts, mode) in [
        (TestStatKind::Lhc, ToyMode::NoSystematics),
        (TestStatKind::Lep, ToyMode::NoSystematics),
        (TestStatKind::Tev, ToyMode::NoSystematics),
    ] {
        let opts = HybridNewOptions::default()
            .with_test_stat(ts)
            .with_toy_mode(mode)
            .with_rule(HybridRule::Cls)
            .with_cl(0.95)
            .with_toys_per_point(3000)
            .with_seed(202601)
            .with_r_abs_acc(0.0)
            .with_r_rel_acc(0.02)
            .with_cls_acc(0.0)
            .with_full_b_toys(true);
        let res = hybrid_new_limit(&model, &opts, &hep_combine::quiet).unwrap();
        assert!(res.converged, "HybridNew({ts:?}) should converge");
        assert!(
            (res.observed - exact_r95).abs() < 0.035,
            "HybridNew({ts:?}) observed = {}, expected exact {exact_r95}",
            res.observed
        );
    }
}

#[test]
fn hybrid_new_matches_live_combine_oracle_for_lhc_pmu_lep_tev_and_n2() {
    // 1) n=0, b=1, s=5, lumi lnN 1.10:
    //    Live Combine oracle (`cascades-combine`):
    //      LHC-limits CLs  (Freq)  = 0.5771 +/- 0.0055
    //      LHC-limits Pmu  (Freq)  = 0.2423 +/- 0.0045
    //      LEP        CLs  (Prior) = 0.6225 +/- 0.0073
    //      TEV        CLs  (Freq)  = 0.5771 +/- 0.0055
    let m0 = model_from_card(CARD_N0_LUMI);

    let lhc_cls = hybrid_new_limit(
        &m0,
        &HybridNewOptions::default()
            .with_test_stat(TestStatKind::Lhc)
            .with_toy_mode(ToyMode::Frequentist)
            .with_rule(HybridRule::Cls)
            .with_toys_per_point(2500)
            .with_seed(12345)
            .with_r_abs_acc(0.0)
            .with_r_rel_acc(0.02)
            .with_cls_acc(0.0)
            .with_full_b_toys(true),
        &hep_combine::quiet,
    )
    .unwrap();
    assert!(
        (lhc_cls.observed - 0.5771).abs() < 0.04,
        "LHC CLs = {} vs Combine oracle 0.5771",
        lhc_cls.observed
    );

    let lhc_pmu = hybrid_new_limit(
        &m0,
        &HybridNewOptions::default()
            .with_test_stat(TestStatKind::Lhc)
            .with_toy_mode(ToyMode::Frequentist)
            .with_rule(HybridRule::Pmu)
            .with_toys_per_point(2500)
            .with_seed(12345)
            .with_r_abs_acc(0.0)
            .with_r_rel_acc(0.025)
            .with_cls_acc(0.0),
        &hep_combine::quiet,
    )
    .unwrap();
    assert!(
        (lhc_pmu.observed - 0.2423).abs() < 0.04,
        "LHC Pmu = {} vs Combine oracle 0.2423",
        lhc_pmu.observed
    );
    assert!(lhc_pmu.observed < lhc_cls.observed);

    let lep_cls = hybrid_new_limit(
        &m0,
        &HybridNewOptions::default()
            .with_test_stat(TestStatKind::Lep)
            .with_toy_mode(ToyMode::PriorPredictive)
            .with_rule(HybridRule::Cls)
            .with_toys_per_point(3000)
            .with_seed(12345)
            .with_r_abs_acc(0.0)
            .with_r_rel_acc(0.02)
            .with_cls_acc(0.0)
            .with_full_b_toys(true),
        &hep_combine::quiet,
    )
    .unwrap();
    assert!(
        (lep_cls.observed - 0.6225).abs() < 0.04,
        "LEP CLs = {} vs Combine oracle 0.6225",
        lep_cls.observed
    );

    let tev_cls = hybrid_new_limit(
        &m0,
        &HybridNewOptions::default()
            .with_test_stat(TestStatKind::Tev)
            .with_toy_mode(ToyMode::Frequentist)
            .with_rule(HybridRule::Cls)
            .with_toys_per_point(2500)
            .with_seed(12345)
            .with_r_abs_acc(0.0)
            .with_r_rel_acc(0.02)
            .with_cls_acc(0.0)
            .with_full_b_toys(true),
        &hep_combine::quiet,
    )
    .unwrap();
    assert!(
        (tev_cls.observed - 0.5771).abs() < 0.04,
        "TEV CLs = {} vs Combine oracle 0.5771",
        tev_cls.observed
    );

    // 2) n=2, b=1, s=5, lumi lnN 1.10:
    //    Live Combine oracle (`cascades-combine`): LHC-limits CLs = 0.9919 +/- 0.0172.
    let m2 = model_from_card(CARD_N2_LUMI);
    let n2_cls = hybrid_new_limit(
        &m2,
        &HybridNewOptions::default()
            .with_test_stat(TestStatKind::Lhc)
            .with_toy_mode(ToyMode::Frequentist)
            .with_rule(HybridRule::Cls)
            .with_toys_per_point(1500)
            .with_seed(12345)
            .with_r_abs_acc(0.0)
            .with_r_rel_acc(0.03)
            .with_cls_acc(0.0)
            .with_full_b_toys(true),
        &hep_combine::quiet,
    )
    .unwrap();
    assert!(
        (n2_cls.observed - 0.9919).abs() < 0.08,
        "card_n2 LHC CLs = {} vs Combine oracle 0.9919",
        n2_cls.observed
    );

    // 3) HybridNew discovery significance on card_n2 (Combine asymptotic Z = 0.8738).
    let sig = hybrid_new_significance(
        &m2,
        &HybridNewOptions::default()
            .with_test_stat(TestStatKind::Mlz)
            .with_toy_mode(ToyMode::Frequentist)
            .with_toys_per_point(1500)
            .with_seed(54321),
    )
    .unwrap();
    assert!((sig.q0_obs.sqrt() - 0.873834).abs() < 1e-4);
    assert!(
        sig.p_value > 0.05 && sig.p_value < 0.45,
        "p0 = {}",
        sig.p_value
    );
    assert!(
        sig.significance > 0.2 && sig.significance < 1.6,
        "Z0 = {}",
        sig.significance
    );

    // 4) IR-06: HybridRule rejects Combine's broken doc flag "CLsplusb".
    assert_eq!(HybridRule::parse("CLs").unwrap(), HybridRule::Cls);
    assert_eq!(HybridRule::parse("Pmu").unwrap(), HybridRule::Pmu);
    assert!(HybridRule::parse("CLsplusb").is_err());
}

#[test]
fn hybrid_new_and_convergence_handles_tiny_r_without_premature_stop() {
    // Unit-level verification of Combine main 684754e AND-logic (`limit_accuracy` & `is_converged`).
    assert!((limit_accuracy(0.01, 0.0, 0.05).unwrap() - 0.0005).abs() < 1e-12);
    // With BOTH r_abs_acc=0.1 and r_rel_acc=0.05 at r=0.01:
    //   v11.1.0 OR-logic gave max(0.1, 0.0005) = 0.1 (BROKEN: 1000% error!)
    //   main 684754e AND-logic gives min(0.1, 0.0005) = 0.0005!
    assert!((limit_accuracy(0.01, 0.1, 0.05).unwrap() - 0.0005).abs() < 1e-12);
    assert!((limit_accuracy(10.0, 0.1, 0.05).unwrap() - 0.1).abs() < 1e-12);
    assert!(limit_accuracy(1.0, 0.0, 0.0).is_err());
    assert!(limit_accuracy(1.0, -0.01, 0.05).is_err());

    let opts = HybridNewOptions::default()
        .with_r_abs_acc(0.1)
        .with_r_rel_acc(0.05)
        .with_cls_acc(0.005);
    // dr = 0.004 is < r_abs_acc=0.1, yet > 0.05 * 0.01 = 0.0005 -> MUST NOT converge!
    assert!(!is_converged(0.01, 0.004, 0.002, &opts).unwrap());
    // dr = 0.0004 satisfies r_abs & r_rel, but cls_err = 0.01 > 0.005 -> MUST NOT converge!
    assert!(!is_converged(0.01, 0.0004, 0.01, &opts).unwrap());
    // Both dr <= 0.0005 AND cls_err <= 0.005 -> CONVERGED!
    assert!(is_converged(0.01, 0.0004, 0.003, &opts).unwrap());

    // End-to-end tiny-r limit test (true limit r ≈ 0.0059): even with r_abs_acc=0.1,
    // AND-convergence enforces dr / r <= 0.05 instead of stopping at dr ~ 0.08!
    let tiny = model_from_card(CARD_TINY_R);
    let res = hybrid_new_limit(
        &tiny,
        &HybridNewOptions::default()
            .with_test_stat(TestStatKind::Lhc)
            .with_toy_mode(ToyMode::Frequentist)
            .with_rule(HybridRule::Cls)
            .with_toys_per_point(1500)
            .with_seed(7777)
            .with_r_abs_acc(0.1)
            .with_r_rel_acc(0.05)
            .with_cls_acc(0.0)
            .with_full_b_toys(true)
            .with_r_min(0.0)
            .with_r_max(1.0)
            .with_max_iters(25),
        &hep_combine::quiet,
    )
    .unwrap();
    assert!(res.converged);
    assert!(
        (res.observed - 0.0059).abs() < 0.001,
        "tiny-r observed = {}",
        res.observed
    );
    assert!(
        res.observed_err / res.observed <= 0.055,
        "relative error too large: {} / {} = {}",
        res.observed_err,
        res.observed,
        res.observed_err / res.observed
    );
}

#[test]
fn hybrid_new_grid_persistence_merging_and_expected_quantiles() {
    let model = model_from_card(CARD_N0_LUMI);
    let r_points = [0.25, 0.45, 0.60, 0.85, 1.15, 1.55, 2.10];

    let build_grid = |seed: u64| -> HybridNewGrid {
        let mut grid = HybridNewGrid::new(TestStatKind::Lhc, ToyMode::Frequentist);
        let opts = HybridNewOptions::default()
            .with_test_stat(TestStatKind::Lhc)
            .with_toy_mode(ToyMode::Frequentist)
            .with_toys_per_point(500)
            .with_seed(seed)
            .with_full_b_toys(true);
        for &r in &r_points {
            grid.insert(eval_hypo_test(&model, r, &opts).unwrap());
        }
        grid
    };

    let g1 = build_grid(1001);
    let g2 = build_grid(2002);

    let p1 = temp_path("grid_part1.json");
    let p2 = temp_path("grid_part2.json");
    save_grid(&g1, &p1).unwrap();
    save_grid(&g2, &p2).unwrap();
    let l1 = load_grid(&p1).unwrap();
    let l2 = load_grid(&p2).unwrap();
    let _ = std::fs::remove_file(&p1);
    let _ = std::fs::remove_file(&p2);
    let assert_grid_close = |a: &HybridNewGrid, b: &HybridNewGrid| {
        assert_eq!(a.test_stat, b.test_stat);
        assert_eq!(a.toy_mode, b.toy_mode);
        assert_eq!(a.points.len(), b.points.len());
        for (pa, pb) in a.points.iter().zip(&b.points) {
            assert!((pa.r - pb.r).abs() < 1e-14);
            assert!((pa.q_obs - pb.q_obs).abs() < 1e-14);
            assert!((pa.cls - pb.cls).abs() < 1e-14);
            assert!((pa.clsb - pb.clsb).abs() < 1e-14);
            assert!((pa.clb - pb.clb).abs() < 1e-14);
            assert_eq!(pa.q_sb.len(), pb.q_sb.len());
            assert_eq!(pa.q_b.len(), pb.q_b.len());
            for (x, y) in pa.q_sb.iter().zip(&pb.q_sb) {
                assert!((x - y).abs() < 1e-13);
            }
            for (x, y) in pa.q_b.iter().zip(&pb.q_b) {
                assert!((x - y).abs() < 1e-13);
            }
        }
    };
    assert_grid_close(&g1, &l1);
    assert_grid_close(&g2, &l2);

    let merged = merge_grids(&[l1, l2]);
    assert_eq!(merged.points.len(), r_points.len());
    for pt in &merged.points {
        assert_eq!(pt.q_sb.len(), 1000);
        assert_eq!(pt.q_b.len(), 1000);
    }

    // Observed limit from merged grid matches live Combine ~0.577.
    let (obs, obs_err) = limit_from_grid(&merged, 0.95, HybridRule::Cls, None).unwrap();
    assert!((obs - 0.577).abs() < 0.07, "grid obs = {obs} +/- {obs_err}");

    // Expected quantiles 0.025, 0.16, 0.5, 0.84, 0.975 must be monotonically non-decreasing.
    let qs = [0.025, 0.16, 0.50, 0.84, 0.975];
    let mut exp_vals = Vec::new();
    for &q in &qs {
        let (val, _) = limit_from_grid(&merged, 0.95, HybridRule::Cls, Some(q)).unwrap();
        exp_vals.push(val);
    }
    for w in exp_vals.windows(2) {
        assert!(
            w[0] <= w[1] + 1e-6,
            "expected quantiles should be monotonic: {exp_vals:?}"
        );
    }
    // Extreme quantiles 0.0 and 1.0 must never OOB panic (fixes Combine HybridNew.cc:1235).
    let _ = merged.points[2]
        .expected_metric(0.0, HybridRule::Cls, TailDirection::Right)
        .unwrap();
    let _ = merged.points[2]
        .expected_metric(1.0, HybridRule::Cls, TailDirection::Right)
        .unwrap();
}

#[test]
fn cluster_batch_script_generator_produces_valid_condor_and_slurm_bundles() {
    let cfg = BatchConfig {
        datacard: "cards/sr_lowcount.txt".into(),
        job_name: "lowcount_grid".into(),
        output_dir: "out/grids".into(),
        r_values: vec![0.2, 0.5, 0.8],
        toys_per_job: 2000,
        jobs_per_point: 4,
        base_seed: 50000,
        test_stat: TestStatKind::Lhc,
        toy_mode: ToyMode::Frequentist,
        rule: HybridRule::Cls,
        cl: 0.95,
        threads_per_job: 8,
        binary: "hep-combine".into(),
        walltime: Some("01:30:00".into()),
        partition: Some("cms".into()),
        memory_mb: Some(4096),
    };

    let condor = generate_batch_script(BatchBackend::Condor, &cfg).unwrap();
    assert_eq!(condor.total_jobs, 12);
    assert!(condor.submit_filename.ends_with(".sub"));
    assert!(condor.submit_script.contains("request_cpus            = 8"));
    assert!(condor
        .submit_script
        .contains("queue R_VAL,SEED,GRID_OUT from"));
    assert!(condor.worker_script.contains("RAYON_NUM_THREADS=8"));
    assert!(condor.worker_script.contains("--testStat LHC"));
    assert!(condor.worker_script.contains("--toysFrequentist"));
    assert_eq!(condor.manifest.lines().count(), 12);

    let slurm = generate_batch_script(BatchBackend::Slurm, &cfg).unwrap();
    assert_eq!(slurm.total_jobs, 12);
    assert!(slurm.submit_filename.ends_with(".sbatch"));
    assert!(slurm.submit_script.contains("#SBATCH --array=0-11"));
    assert!(slurm.submit_script.contains("#SBATCH --cpus-per-task=8"));
    assert!(slurm.submit_script.contains("#SBATCH --partition=cms"));
    assert!(slurm.merge_command.contains("hybrid-limits --from-grid"));
    assert!(slurm.merge_command.contains("--grid-out"));

    // Verify writing bundle to a directory succeeds cleanly.
    let dir = temp_path("batch_bundle_dir");
    slurm.write_to_dir(&dir).unwrap();
    assert!(dir.join(&slurm.submit_filename).exists());
    assert!(dir.join(&slurm.worker_filename).exists());
    assert!(dir.join(&slurm.manifest_filename).exists());
    let _ = std::fs::remove_dir_all(&dir);
}

// =========================================================================
// 4. Feldman-Cousins 1D & 2D Confidence Belt
// =========================================================================

#[test]
fn feldman_cousins_1d_boundary_n0_matches_prd57_table_iv() {
    // Classic Feldman & Cousins (PRD 57, 1998, Table IV): n=0, b=1.0, 90% CL -> s in [0.00, 1.61].
    // With signal rate s0 = 5.0, exact r interval is [0.00, 0.322]!
    let model = model_from_card(CARD_N0_STAT_ONLY);
    let res = feldman_cousins_1d(
        &model,
        &FeldmanCousinsOptions {
            cl: 0.90,
            toys_per_point: 3000,
            toy_mode: ToyMode::NoSystematics,
            seed: 31415,
            points: 21,
            r_min: 0.0,
            r_max: 0.8,
            ..FeldmanCousinsOptions::default()
        },
        &hep_combine::quiet,
    )
    .unwrap();

    assert!(
        res.at_lower_boundary,
        "n=0 must include physical boundary r=0"
    );
    assert_eq!(res.lower, 0.0);
    assert!(
        (res.upper - 0.322).abs() < 0.045,
        "FC 90% upper bound at n=0, b=1 = {}, expected PRD 57 exact 0.322",
        res.upper
    );
}

#[test]
fn feldman_cousins_1d_interior_transitions_smoothly_to_two_sided_interval() {
    let card = "\
imax 1
jmax 1
kmax 1
bin          ch1
observation  15
bin          ch1   ch1
process      sig   bkg
process      0     1
rate         5.0   3.0
lumi lnN     1.05  1.05
";
    let model = model_from_card(card); // hat_r = (15 - 3) / 5 = 2.4
    let res = feldman_cousins_1d(
        &model,
        &FeldmanCousinsOptions {
            cl: 0.90,
            toys_per_point: 800,
            toy_mode: ToyMode::Frequentist,
            seed: 27182,
            points: 17,
            r_min: 0.0,
            r_max: 5.0,
            ..FeldmanCousinsOptions::default()
        },
        &hep_combine::quiet,
    )
    .unwrap();

    assert!(
        !res.at_lower_boundary,
        "interior observation must produce two-sided interval"
    );
    assert!(!res.at_upper_boundary);
    assert!(res.lower > 0.8 && res.lower < 2.2, "lower = {}", res.lower);
    assert!(res.upper > 2.6 && res.upper < 4.5, "upper = {}", res.upper);
}

#[test]
fn feldman_cousins_2d_multi_poi_point_and_grid_test() {
    // 2 independent channels, 2 independent POIs: r1 scaling ch1/sig1 and r2 scaling ch2/sig2.
    let card = "\
imax 2
jmax 1
kmax 0
bin          ch1   ch2
observation  12    14
bin          ch1   ch1   ch2   ch2
process      sig   bkg   sig   bkg
process      0     1     0     1
rate         10.0  2.0   10.0  4.0
";
    let mut model = model_from_card(card);
    // True MLE is r1 = (12 - 2)/10 = 1.0, r2 = (14 - 4)/10 = 1.0.
    let r1_idx = model.primary_poi();
    let r2_idx = model
        .add_parameter("r2", 1.0, (0.0, f64::INFINITY))
        .unwrap();
    // Cell 2 is (ch2, sig): rebind its yield scale to r2.
    assert_eq!(model.cells[2], ("ch2".into(), "sig".into()));
    model.structure_mut().cell_yield_scale[2] = YieldScale::Param(r2_idx);
    model.redefine_pois(vec![r1_idx, r2_idx]).unwrap();

    let opts = FeldmanCousinsOptions {
        cl: 0.95,
        toys_per_point: 500,
        toy_mode: ToyMode::NoSystematics,
        seed: 8888,
        ..FeldmanCousinsOptions::default()
    };

    // Point at exact MLE (1.0, 1.0) must be solidly inside the 95% belt (q_obs == 0 -> p == 1).
    let at_mle =
        feldman_cousins_point(&model, &[("r".into(), 1.0), ("r2".into(), 1.0)], &opts).unwrap();
    assert!(at_mle.q_obs < 1e-8);
    assert!(at_mle.in_belt && at_mle.p_value > 0.95);

    // Far-away point (3.5, 3.5) must be cleanly excluded (p < 0.05).
    let far =
        feldman_cousins_point(&model, &[("r".into(), 3.5), ("r2".into(), 3.5)], &opts).unwrap();
    assert!(
        !far.in_belt && far.p_value < 0.05,
        "far p = {}",
        far.p_value
    );

    // 2x2 grid helper evaluates all 4 points cleanly.
    let grid = feldman_cousins_2d(&model, ("r", &[1.0, 3.5]), ("r2", &[1.0, 3.5]), &opts).unwrap();
    assert_eq!(grid.len(), 4);
    assert!(grid[0].in_belt);
    assert!(!grid[3].in_belt);
}

// =========================================================================
// 5. Gross–Vitells Look-Elsewhere Effect (arXiv:1005.1891)
// =========================================================================

#[test]
fn gross_vitells_lee_exact_formula_unsorted_and_above_1tev() {
    // Analytic benchmark: Z_max = 4.0 (c = 16.0), c0 = 0.5, <N(c0)>_1-sided = 5.0 +/- 0.5.
    // p_local = 1 - Phi(4.0) = 3.16712418e-5
    // p_global = p_local + 5.0 * exp(-(16.0 - 0.5)/2) = 2.1853853e-3 => Z_global ≈ 2.85003.
    let res = global_significance(4.0, 0.5, 5.0, 0.5);
    let expected_p_global = 3.167_124_18e-5 + 5.0 * (-7.75_f64).exp();
    assert!(
        (res.p_global - expected_p_global).abs() < 1e-8,
        "p_global = {}, expected {expected_p_global}",
        res.p_global
    );
    assert!(
        (res.z_global - 2.85003).abs() < 1e-3,
        "z_global = {}",
        res.z_global
    );
    assert!(res.trial_factor > 60.0 && res.trial_factor < 80.0);
    assert!(res.z_global_err_down > 0.0 && res.z_global_err_up > 0.0);

    // Zero upcrossings -> p_global == p_local, trial_factor == 1.0.
    let no_lee = global_significance(3.0, 0.5, 0.0, 0.0);
    assert!((no_lee.p_global - no_lee.p_local).abs() < 1e-12);
    assert!((no_lee.z_global - 3.0).abs() < 1e-6);
    assert!((no_lee.trial_factor - 1.0).abs() < 1e-12);

    // Helper converts two-sided chi2_1 upcrossings to one-sided rate by 1/2.
    assert_eq!(chi2_to_one_sided_upcrossings(10.0), 5.0);

    // High-mass (> 999 GeV!) unsorted scan: verifies both Sort() fix and no 999 GeV cutoff.
    // Sorted masses: 500, 1200, 1800, 2500, 3200, 4000, 5000 GeV
    // Sorted q0:     0.0,  1.2,  0.2,  0.5,  0.3,  2.4,  0.1
    // Upcrossings of c0 = 0.5: (500->1200: 0.0->1.2) and (3200->4000: 0.3->2.4); touch at 2500 (0.5) is NOT an upcrossing!
    let sorted_m = vec![500.0, 1200.0, 1800.0, 2500.0, 3200.0, 4000.0, 5000.0];
    let sorted_q = vec![0.0, 1.2, 0.2, 0.5, 0.3, 2.4, 0.1];
    let shuffled_m = vec![4000.0, 500.0, 2500.0, 5000.0, 1200.0, 3200.0, 1800.0];
    let shuffled_q = vec![2.4, 0.0, 0.5, 0.1, 1.2, 0.3, 0.2];

    assert_eq!(count_upcrossings(&sorted_m, &sorted_q, 0.5), 2);
    assert_eq!(count_upcrossings(&shuffled_m, &shuffled_q, 0.5), 2);
    // Zero-upcrossings at c0 = 0.0 (from q0=0 at 500 to >0 at 1200, never drops back to 0).
    assert_eq!(count_upcrossings(&sorted_m, &sorted_q, 0.0), 1);

    let input = LeeInput::new(shuffled_m, shuffled_q).unwrap();
    assert_eq!(input.masses, sorted_m);
    assert_eq!(input.q0_values, sorted_q);
    let obs_lee = lee_from_observed_scan(&input, 0.5).unwrap();
    assert!((obs_lee.z_local - 2.4_f64.sqrt()).abs() < 1e-10);
    assert_eq!(obs_lee.n_upcrossings, 2.0);

    // Multi-toy-scan aggregation: 4 toy scans with upcrossing counts [2, 4, 3, 3] -> mean = 3.0, sem = sqrt(2/3)/2.
    let s1 = LeeInput::new(
        vec![100.0, 200.0, 300.0, 400.0, 500.0],
        vec![0.0, 1.0, 0.0, 1.5, 0.0],
    )
    .unwrap(); // 2
    let s2 = LeeInput::new(
        vec![
            100.0, 200.0, 300.0, 400.0, 500.0, 600.0, 700.0, 800.0, 900.0,
        ],
        vec![0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0],
    )
    .unwrap(); // 4
    let s3 = LeeInput::new(
        vec![100.0, 200.0, 300.0, 400.0, 500.0, 600.0, 700.0],
        vec![0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0],
    )
    .unwrap(); // 3
    let agg = lee_from_toy_scans(4.5, &[s1, s2, s3.clone(), s3], 0.5).unwrap();
    assert!((agg.n_upcrossings - 3.0).abs() < 1e-12);
    let expected_sem = ((1.0_f64 + 1.0 + 0.0 + 0.0) / (3.0 * 4.0)).sqrt();
    assert!((agg.n_upcrossings_err - expected_sem).abs() < 1e-12);
    assert!(agg.z_global < agg.z_local && agg.z_global > 3.0);
}

// =========================================================================
// 6. Native Zero-ROOT Test-Statistic CLs Plotter (PNG / SVG / PDF)
// =========================================================================

#[cfg(feature = "plots")]
#[test]
fn plot_hypo_test_renders_png_svg_and_pdf_for_lhc_and_lep() {
    use hep_combine::plots::{plot_hypo_test, ToyPlotOptions};

    let model = model_from_card(CARD_N2_LUMI);

    // Right-tail LHC point.
    let lhc_pt = eval_hypo_test(
        &model,
        1.0,
        &HybridNewOptions::default()
            .with_test_stat(TestStatKind::Lhc)
            .with_toy_mode(ToyMode::Frequentist)
            .with_toys_per_point(300)
            .with_seed(111)
            .with_full_b_toys(true),
    )
    .unwrap();

    // Left-tail LEP point (negative q_obs, reversed tail direction).
    let lep_pt = eval_hypo_test(
        &model,
        1.0,
        &HybridNewOptions::default()
            .with_test_stat(TestStatKind::Lep)
            .with_toy_mode(ToyMode::PriorPredictive)
            .with_toys_per_point(300)
            .with_seed(222)
            .with_full_b_toys(true),
    )
    .unwrap();

    let png_path = temp_path("hypo_lhc.png");
    let svg_path = temp_path("hypo_lep.svg");
    let pdf_path = temp_path("hypo_lhc_log.pdf");

    plot_hypo_test(
        &lhc_pt,
        &png_path,
        &ToyPlotOptions {
            test_stat: Some(TestStatKind::Lhc),
            lumi: Some(r"138 fb$^{-1}$ (13 TeV)".into()),
            ..ToyPlotOptions::default()
        },
    )
    .unwrap();

    // Test auto tail inference (test_stat: None, tail: None) on left-tail LEP point!
    plot_hypo_test(&lep_pt, &svg_path, &ToyPlotOptions::default()).unwrap();

    // Test log_y and explicit x_range on PDF output.
    plot_hypo_test(
        &lhc_pt,
        &pdf_path,
        &ToyPlotOptions {
            test_stat: Some(TestStatKind::Lhc),
            log_y: true,
            x_range: Some((0.0, 8.0)),
            title: Some("Low-count CLs check".into()),
            ..ToyPlotOptions::default()
        },
    )
    .unwrap();

    let png_bytes = std::fs::read(&png_path).unwrap();
    assert!(
        png_bytes.starts_with(&[0x89, b'P', b'N', b'G']),
        "invalid PNG header"
    );
    assert!(png_bytes.len() > 2000);

    let svg_text = std::fs::read_to_string(&svg_path).unwrap();
    assert!(svg_text.contains("<svg"), "invalid SVG output");
    assert!(
        svg_text.contains("<path"),
        "SVG missing rendered vector paths"
    );
    assert!(
        svg_text.len() > 10_000,
        "SVG output unexpectedly small ({} bytes)",
        svg_text.len()
    );

    let pdf_bytes = std::fs::read(&pdf_path).unwrap();
    assert!(pdf_bytes.starts_with(b"%PDF-"), "invalid PDF header");
    assert!(pdf_bytes.len() > 1500);

    let _ = std::fs::remove_file(&png_path);
    let _ = std::fs::remove_file(&svg_path);
    let _ = std::fs::remove_file(&pdf_path);
}
