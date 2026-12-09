//! Verification suite for `v1.2.0` Common-Random-Numbers (CRN) & Importance-Sampled `HybridNew`
//! toy engine (`REV-NUM-15`):
//! - Inverse-CDF CRN coupling monotonicity and marginal exactness across `ToyMode`s.
//! - 12-seed variance-reduction proof comparing standard `HybridNew` vs CRN `HybridNew` at
//!   150–200 toys/point (curve smoothness, zero inversions, paired `delta_cls_err`, and
//!   significantly smaller seed-to-seed upper-limit SD).
//! - Bit-exact parallel determinism across runs and `rayon` thread counts (`REV-ARCH-15`).
//! - CRN support for 1D and 2D `FeldmanCousins` confidence belts.
//! - Exact Importance-Sampled $5\sigma$ & $6\sigma$ discovery significance verified against
//!   closed-form analytic Poisson tails and $3\sigma$ multi-bin `lnN` cards verified against
//!   direct frequentist `HybridNew` toys and asymptotic significance.

use hep_combine::datacard::parse;
use hep_combine::model::{Model, YieldScale};
use hep_combine::stats;
use hep_combine::toys::{
    compare_crn_pair, compare_fc_crn_pair, eval_hypo_test, eval_hypo_test_crn,
    eval_hypo_test_crn_with_sequence, feldman_cousins_1d, feldman_cousins_1d_crn,
    feldman_cousins_2d_crn, generate_toys_crn, hybrid_new_limit, hybrid_new_limit_crn,
    hybrid_new_limit_crn_detailed, hybrid_new_significance, hybrid_new_significance_importance,
    summarize_crn_grid, CrnSequence, FeldmanCousinsOptions, HybridNewGrid, HybridNewOptions,
    HybridRule, ImportanceSamplingConfig, TailDirection, TestStatKind, ToyMode,
};
use statrs::function::gamma::ln_gamma;

fn model_from_card(text: &str) -> Model {
    let card = parse("v120_hybrid_crn.txt", text).expect("valid datacard");
    Model::new(&card, None).expect("valid model")
}

/// Exact analytic upper Poisson tail $P(N \ge n_{\mathrm{obs}} \mid \mu = b)$ via log-gamma sum.
fn exact_poisson_tail(b: f64, n_obs: usize) -> f64 {
    let ln_b = b.ln();
    let mut sum = 0.0;
    let mut k = n_obs;
    loop {
        let log_p = -b + (k as f64) * ln_b - ln_gamma((k as f64) + 1.0);
        let term = log_p.exp();
        sum += term;
        if k > n_obs + 20 && term < 1e-18 * sum {
            break;
        }
        k += 1;
    }
    sum
}

/// Counting card with moderate background and `lnN` nuisance (`b = 10, s = 5, n = 12, lumi 10%`).
const CARD_COUNT_LUMI: &str = "\
imax 1
jmax 1
kmax 1
bin          ch1
observation  12
bin          ch1    ch1
process      sig    bkg
process      0      1
rate         5.0    10.0
lumi lnN     1.10   1.10
";

/// Zero-count pure Poisson card (`n = 0, s = 5, b = 1`): exact 95% CLs limit is
/// `r = -ln(0.05)/5 = 0.59914645`; exact 90% CL Feldman–Cousins interval is `[0.0, 0.322]`.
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

/// Pure Poisson discovery card at `b = 10, s = 1, n_obs = 29`:
/// exact analytic tail $p_0 = 7.6446664 \times 10^{-7}$ ($Z = 4.8074\sigma$).
const CARD_5SIGMA_POISSON: &str = "\
imax 1
jmax 1
kmax 0
bin          ch1
observation  29
bin          ch1    ch1
process      sig    bkg
process      0      1
rate         1.0    10.0
";

/// Pure Poisson discovery card at `b = 10, s = 1, n_obs = 35`:
/// exact analytic tail $p_0 \approx 1.38 \times 10^{-9}$ ($Z \approx 5.95\sigma$).
const CARD_6SIGMA_POISSON: &str = "\
imax 1
jmax 1
kmax 0
bin          ch1
observation  35
bin          ch1    ch1
process      sig    bkg
process      0      1
rate         1.0    10.0
";

/// 3-bin counting card with correlated `lumi` + `bkg_unc` `lnN` systematics (~3 sigma excess).
const CARD_3BIN_3SIGMA_LNN: &str = "\
imax 3
jmax 1
kmax 2
bin          sr1    sr2    cr
observation  24     15     102
bin          sr1    sr1    sr2    sr2    cr     cr
process      sig    bkg    sig    bkg    sig    bkg
process      0      1      0      1      0      1
rate         6.0    12.0   4.0    8.0    0.5    100.0
lumi lnN     1.08   1.08   1.08   1.08   1.08   1.08
bkg_unc lnN  -      1.15   -      1.15   -      1.15
";

fn sample_std(xs: &[f64]) -> f64 {
    let n = xs.len() as f64;
    let mean = xs.iter().sum::<f64>() / n;
    let var = xs.iter().map(|&x| (x - mean).powi(2)).sum::<f64>() / (n - 1.0);
    var.sqrt()
}

// =========================================================================
// 1. Inverse-CDF CRN Toy Coupling & Monotonicity
// =========================================================================

#[test]
fn crn_toys_are_monotone_in_r_and_marginally_exact() {
    let model = model_from_card(CARD_COUNT_LUMI);
    for seq in [CrnSequence::Sobol, CrnSequence::PseudoRandom] {
        for mode in [ToyMode::NoSystematics, ToyMode::Frequentist] {
            let t1 = generate_toys_crn(&model, 512, 1.0, mode, 4242, seq).unwrap();
            let t2 = generate_toys_crn(&model, 512, 2.5, mode, 4242, seq).unwrap();
            assert_eq!(t1.len(), 512);
            assert_eq!(t2.len(), 512);

            if mode == ToyMode::NoSystematics {
                // Exact inverse-CDF coupling guarantees n(r2) >= n(r1) for EVERY toy!
                for (a, b) in t1.iter().zip(&t2) {
                    assert!(
                        b.n_obs[0] >= a.n_obs[0],
                        "CRN monotonicity violated for {seq:?}: n(1.0)={} > n(2.5)={}",
                        a.n_obs[0],
                        b.n_obs[0]
                    );
                }
                let mean1: f64 = t1.iter().map(|t| t.n_obs[0]).sum::<f64>() / 512.0;
                let mean2: f64 = t2.iter().map(|t| t.n_obs[0]).sum::<f64>() / 512.0;
                // Expected means are 10 + 5*1.0 = 15.0 and 10 + 5*2.5 = 22.5
                assert!((mean1 - 15.0).abs() < 0.6, "mean1={mean1}");
                assert!((mean2 - 22.5).abs() < 0.7, "mean2={mean2}");
            } else {
                // Frequentist mode: strongly positive correlation across r1, r2
                let m1 = t1.iter().map(|t| t.n_obs[0]).sum::<f64>() / 512.0;
                let m2 = t2.iter().map(|t| t.n_obs[0]).sum::<f64>() / 512.0;
                let cov: f64 = t1
                    .iter()
                    .zip(&t2)
                    .map(|(a, b)| (a.n_obs[0] - m1) * (b.n_obs[0] - m2))
                    .sum::<f64>()
                    / 511.0;
                let v1 = sample_std(&t1.iter().map(|t| t.n_obs[0]).collect::<Vec<_>>()).powi(2);
                let v2 = sample_std(&t2.iter().map(|t| t.n_obs[0]).collect::<Vec<_>>()).powi(2);
                let corr = cov / (v1 * v2).sqrt();
                assert!(corr > 0.95, "CRN Frequentist count correlation = {corr}");
            }
        }
    }
}

// =========================================================================
// 2. CRN Variance-Reduction Proof (12 Seeds, 150-200 Toys/Point)
// =========================================================================

#[test]
fn crn_reduces_cls_curve_jitter_and_limit_seed_variance() {
    let model = model_from_card(CARD_COUNT_LUMI);

    // Part A: Compare CLs(r) curve smoothness across 10 candidate r values at 160 toys/point.
    let r_vals = [1.0, 1.3, 1.6, 1.9, 2.2, 2.5, 2.8, 3.1, 3.4, 3.7];
    let mut std_inversions_total = 0usize;
    let mut crn_inversions_total = 0usize;
    let mut std_tv_sum = 0.0;
    let mut crn_tv_sum = 0.0;

    for seed in 1001u64..1005 {
        let base_opts = HybridNewOptions {
            test_stat: TestStatKind::Lhc,
            toy_mode: ToyMode::Frequentist,
            rule: HybridRule::Cls,
            cl: 0.95,
            toys_per_point: 160,
            seed,
            cls_acc: 0.0,
            full_b_toys: false,
            ..HybridNewOptions::default()
        };

        let mut std_grid = HybridNewGrid::new(base_opts.test_stat, base_opts.toy_mode);
        let mut crn_grid = HybridNewGrid::new(base_opts.test_stat, base_opts.toy_mode);
        for &r in &r_vals {
            std_grid.insert(eval_hypo_test(&model, r, &base_opts).unwrap());
            crn_grid.insert(eval_hypo_test_crn(&model, r, &base_opts).unwrap());
        }
        let std_sum = summarize_crn_grid(&std_grid, HybridRule::Cls, CrnSequence::PseudoRandom);
        let crn_sum = summarize_crn_grid(&crn_grid, HybridRule::Cls, CrnSequence::Sobol);
        std_inversions_total += std_sum.monotonicity_violations;
        crn_inversions_total += crn_sum.monotonicity_violations;
        std_tv_sum += std_sum.total_variation;
        crn_tv_sum += crn_sum.total_variation;

        // Verify paired uncertainty `delta_cls_err` is much smaller than unpaired error!
        assert!(
            crn_sum.mean_paired_delta_err < 0.6 * crn_sum.mean_unpaired_delta_err,
            "seed {seed}: paired_err={:.4} not < 0.6 * unpaired={:.4}",
            crn_sum.mean_paired_delta_err,
            crn_sum.mean_unpaired_delta_err
        );
        assert!(
            crn_sum.mean_variance_reduction > 2.5,
            "seed {seed}: mean_variance_reduction={:.2}",
            crn_sum.mean_variance_reduction
        );
    }

    assert!(
        crn_inversions_total <= std_inversions_total,
        "CRN inversions ({crn_inversions_total}) should not exceed standard ({std_inversions_total})"
    );
    assert!(
        crn_inversions_total <= 1,
        "CRN should have almost zero monotonicity inversions across 40 grid steps, got {crn_inversions_total}"
    );
    assert!(
        crn_tv_sum < std_tv_sum,
        "CRN curve total variation ({crn_tv_sum:.4}) must be strictly smoother than standard ({std_tv_sum:.4})"
    );

    // Also explicitly verify `compare_crn_pair` on two close points near the crossing.
    let pair_opts = HybridNewOptions {
        toys_per_point: 200,
        seed: 777,
        cls_acc: 0.0,
        full_b_toys: true,
        ..HybridNewOptions::default()
    }
    .with_crn(true);
    let p_lo = eval_hypo_test(&model, 2.20, &pair_opts).unwrap();
    let p_hi = eval_hypo_test(&model, 2.25, &pair_opts).unwrap();
    let pair = compare_crn_pair(&p_lo, &p_hi, HybridRule::Cls, TailDirection::Right);
    assert!(pair.delta_cls <= 1e-12, "CLs(2.25) <= CLs(2.20): {:?}", pair);
    assert!(pair.correlation > 0.75, "expected high CRN correlation, got {}", pair.correlation);
    assert!(
        pair.delta_cls_err < 0.55 * pair.unpaired_delta_err,
        "delta_cls_err={:.4} vs unpaired={:.4}",
        pair.delta_cls_err,
        pair.unpaired_delta_err
    );
    // Serialization check on CrnPairSummary
    let pair_json = serde_json::to_value(&pair).unwrap();
    assert!(pair_json.get("delta_cls_err").is_some());

    // Part B: 12 independent seeds at 160 toys/point comparing seed-to-seed limit SD!
    let asym = stats::limits(&model, 0.95, false, true, &hep_combine::quiet).unwrap();
    let asym_obs = asym.observed.unwrap();

    let mut std_limits = Vec::with_capacity(12);
    let mut crn_limits = Vec::with_capacity(12);
    let mut std_toys_total = 0usize;
    let mut crn_toys_total = 0usize;
    let mut crn_total_inversions = 0usize;

    for i in 0..12u64 {
        let seed = 5000 + i * 137;
        let opts_std = HybridNewOptions {
            test_stat: TestStatKind::Lhc,
            toy_mode: ToyMode::Frequentist,
            rule: HybridRule::Cls,
            cl: 0.95,
            toys_per_point: 160,
            seed,
            r_abs_acc: 0.0,
            r_rel_acc: 0.02,
            cls_acc: 0.0,
            full_b_toys: false,
            r_min: 0.0,
            r_max: 10.0,
            ..HybridNewOptions::default()
        };
        let res_std = hybrid_new_limit(&model, &opts_std, &hep_combine::quiet).unwrap();
        std_limits.push(res_std.observed);
        std_toys_total += res_std.total_toys;

        let res_crn = hybrid_new_limit_crn_detailed(
            &model,
            &opts_std,
            CrnSequence::Sobol,
            &hep_combine::quiet,
        )
        .unwrap();
        crn_limits.push(res_crn.result.observed);
        crn_toys_total += res_crn.result.total_toys;
        crn_total_inversions += res_crn.crn.monotonicity_violations;
    }

    let mean_std = std_limits.iter().sum::<f64>() / 12.0;
    let mean_crn = crn_limits.iter().sum::<f64>() / 12.0;
    let sd_std = sample_std(&std_limits);
    let sd_crn = sample_std(&crn_limits);
    eprintln!(
        "[CRN 12-seed benchmark @ 160 toys/pt] asym={asym_obs:.4} | std: {mean_std:.4} +/- {sd_std:.4} (avg_toys={}) | crn: {mean_crn:.4} +/- {sd_crn:.4} (avg_toys={}) | SD reduction = {:.2}x | crn_inversions = {crn_total_inversions}",
        std_toys_total / 12,
        crn_toys_total / 12,
        sd_std / sd_crn.max(1e-12)
    );

    assert!(
        sd_crn < 0.65 * sd_std,
        "CRN seed-to-seed SD ({sd_crn:.5}) must be significantly smaller than standard ({sd_std:.5})"
    );
    // Unbiased check: CRN mean agrees closely with standard mean and asymptotic limit
    assert!(
        (mean_crn - mean_std).abs() < 0.10,
        "CRN mean ({mean_crn:.4}) drifted from standard mean ({mean_std:.4})"
    );
    assert!(
        (mean_crn - asym_obs).abs() < 0.25,
        "CRN mean ({mean_crn:.4}) drifted from asymptotic ({asym_obs:.4})"
    );
    assert_eq!(
        crn_total_inversions, 0,
        "CRN limit search grids should have 0 monotonicity inversions"
    );
}

#[test]
fn crn_exact_analytic_limit_recovery_and_with_crn_builder() {
    let model = model_from_card(CARD_N0_STAT_ONLY);
    let exact_r95 = -(0.05_f64).ln() / 5.0; // 0.59914645

    let opts = HybridNewOptions {
        test_stat: TestStatKind::Lhc,
        toy_mode: ToyMode::NoSystematics,
        rule: HybridRule::Cls,
        cl: 0.95,
        toys_per_point: 256,
        seed: 2026,
        r_abs_acc: 0.0,
        r_rel_acc: 0.01,
        cls_acc: 0.0,
        full_b_toys: true,
        r_min: 0.0,
        r_max: 2.0,
        ..HybridNewOptions::default()
    }
    .with_crn(true);

    let via_builder = hybrid_new_limit(&model, &opts, &hep_combine::quiet).unwrap();
    let via_direct = hybrid_new_limit_crn(&model, &opts, &hep_combine::quiet).unwrap();
    assert_eq!(via_builder.observed.to_bits(), via_direct.observed.to_bits());
    assert!(
        (via_builder.observed - exact_r95).abs() < 0.025,
        "CRN r95 = {:.5} vs exact = {:.5}",
        via_builder.observed,
        exact_r95
    );
}

// =========================================================================
// 3. Bit-Exact Determinism Across Runs and Rayon Thread Counts
// =========================================================================

#[test]
fn crn_and_is_are_bit_identical_across_thread_counts() {
    let model_lim = model_from_card(CARD_COUNT_LUMI);
    let model_sig = model_from_card(CARD_5SIGMA_POISSON);

    let pool1 = rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .build()
        .unwrap();
    let pool4 = rayon::ThreadPoolBuilder::new()
        .num_threads(4)
        .build()
        .unwrap();

    let crn_opts = HybridNewOptions {
        toys_per_point: 128,
        seed: 98765,
        cls_acc: 0.0,
        r_rel_acc: 0.03,
        ..HybridNewOptions::default()
    }
    .with_crn(true);

    let fc_opts = FeldmanCousinsOptions {
        cl: 0.90,
        toys_per_point: 128,
        toy_mode: ToyMode::Frequentist,
        seed: 98765,
        points: 7,
        r_min: 0.0,
        r_max: 3.0,
    };

    let is_cfg = ImportanceSamplingConfig {
        n_toys: 500,
        toy_mode: ToyMode::NoSystematics,
        seed: 98765,
        ..ImportanceSamplingConfig::default()
    };

    let (lim1, pt1, fc1, is1) = pool1.install(|| {
        let lim = hybrid_new_limit_crn(&model_lim, &crn_opts, &hep_combine::quiet).unwrap();
        let pt =
            eval_hypo_test_crn_with_sequence(&model_lim, 2.0, &crn_opts, CrnSequence::PseudoRandom)
                .unwrap();
        let fc = feldman_cousins_1d_crn(&model_lim, &fc_opts, &hep_combine::quiet).unwrap();
        let is =
            hybrid_new_significance_importance(&model_sig, &is_cfg, &hep_combine::quiet).unwrap();
        (lim, pt, fc, is)
    });

    let (lim4, pt4, fc4, is4) = pool4.install(|| {
        let lim = hybrid_new_limit_crn(&model_lim, &crn_opts, &hep_combine::quiet).unwrap();
        let pt =
            eval_hypo_test_crn_with_sequence(&model_lim, 2.0, &crn_opts, CrnSequence::PseudoRandom)
                .unwrap();
        let fc = feldman_cousins_1d_crn(&model_lim, &fc_opts, &hep_combine::quiet).unwrap();
        let is =
            hybrid_new_significance_importance(&model_sig, &is_cfg, &hep_combine::quiet).unwrap();
        (lim, pt, fc, is)
    });

    assert_eq!(lim1.observed.to_bits(), lim4.observed.to_bits());
    assert_eq!(lim1.observed_err.to_bits(), lim4.observed_err.to_bits());
    assert_eq!(lim1.grid, lim4.grid);
    assert_eq!(pt1, pt4);
    assert_eq!(fc1, fc4);
    assert_eq!(is1.p_value.to_bits(), is4.p_value.to_bits());
    assert_eq!(is1.p_value_err.to_bits(), is4.p_value_err.to_bits());
    assert_eq!(is1.significance.to_bits(), is4.significance.to_bits());
    assert_eq!(is1.ess_tail.to_bits(), is4.ess_tail.to_bits());
    assert_eq!(is1.mean_weight.to_bits(), is4.mean_weight.to_bits());
}

// =========================================================================
// 4. Feldman-Cousins CRN (1D & 2D)
// =========================================================================

#[test]
fn feldman_cousins_crn_recovers_exact_belt_and_smooths_scan() {
    // 1D boundary table check: n=0, b=1, s=5, 90% CL -> exact [0.0, 0.322]
    let m_bdy = model_from_card(CARD_N0_STAT_ONLY);
    let opts_bdy = FeldmanCousinsOptions {
        cl: 0.90,
        toys_per_point: 512,
        toy_mode: ToyMode::NoSystematics,
        seed: 31415,
        points: 17,
        r_min: 0.0,
        r_max: 0.8,
    };
    let fc_bdy = feldman_cousins_1d_crn(&m_bdy, &opts_bdy, &hep_combine::quiet).unwrap();
    assert!(fc_bdy.at_lower_boundary);
    assert_eq!(fc_bdy.lower, 0.0);
    assert!(
        (fc_bdy.upper - 0.322).abs() < 0.025,
        "FC-CRN upper = {:.4} vs exact 0.322",
        fc_bdy.upper
    );

    // Paired error check on adjacent FC-CRN scan points
    let (_dp, paired_err, unpaired_err) = compare_fc_crn_pair(&fc_bdy.scan[6], &fc_bdy.scan[7]);
    assert!(
        paired_err < 0.6 * unpaired_err,
        "FC CRN paired_err={paired_err:.4} vs unpaired_err={unpaired_err:.4}"
    );

    // 1D interior two-sided card: compare standard vs CRN total variation of p(r) across seeds
    let m_int = model_from_card(CARD_COUNT_LUMI);
    let opts_int = FeldmanCousinsOptions {
        cl: 0.90,
        toys_per_point: 160,
        toy_mode: ToyMode::Frequentist,
        seed: 20260,
        points: 15,
        r_min: 0.0,
        r_max: 2.8,
    };
    let std_fc = feldman_cousins_1d(&m_int, &opts_int, &hep_combine::quiet).unwrap();
    let crn_fc = feldman_cousins_1d_crn(&m_int, &opts_int, &hep_combine::quiet).unwrap();
    let tv = |res: &hep_combine::toys::FeldmanCousinsResult| -> f64 {
        res.scan
            .windows(2)
            .map(|w| (w[1].p_value - w[0].p_value).abs())
            .sum()
    };
    assert!(
        tv(&crn_fc) <= tv(&std_fc) + 0.05,
        "FC CRN total variation ({:.4}) vs standard ({:.4})",
        tv(&crn_fc),
        tv(&std_fc)
    );
    assert!((crn_fc.upper - std_fc.upper).abs() < 0.35);

    // 2D Feldman-Cousins CRN smoke + exact MLE acceptance
    let mut m2 = model_from_card(
        "\
imax 2
jmax 1
kmax 0
bin          c1    c2
observation  15    15
bin          c1    c1    c2    c2
process      sig   bkg   sig   bkg
process      0     1     0     1
rate         5.0   10.0  5.0   10.0
",
    );
    let r1_idx = m2.primary_poi();
    let r2_idx = m2.add_parameter("r2", 1.0, (0.0, 10.0)).unwrap();
    m2.cell_yield_scale[2] = YieldScale::Param(r2_idx);
    m2.redefine_pois(vec![r1_idx, r2_idx]).unwrap();

    let opts_2d = FeldmanCousinsOptions {
        cl: 0.95,
        toys_per_point: 128,
        toy_mode: ToyMode::NoSystematics,
        seed: 8888,
        ..FeldmanCousinsOptions::default()
    };
    let pts = feldman_cousins_2d_crn(&m2, ("r", &[0.0, 1.0]), ("r2", &[0.0, 1.0]), &opts_2d)
        .unwrap();
    assert_eq!(pts.len(), 4);
    // Point (1.0, 1.0) is exact MLE (n=15 = 10+5*1), so q_obs == 0 -> p_value == 1.0!
    assert!(pts[3].in_belt);
    assert!((pts[3].p_value - 1.0).abs() < 1e-12);
}

// =========================================================================
// 5. Importance-Sampled 5-Sigma & 6-Sigma Discovery Significance
// =========================================================================

#[test]
fn importance_sampling_exact_5sigma_and_6sigma_poisson() {
    // 5-sigma benchmark: b = 10, n_obs = 29 -> exact p0 = 7.6446664e-7, Z = 4.8074 sigma
    let m5 = model_from_card(CARD_5SIGMA_POISSON);
    let p0_exact = exact_poisson_tail(10.0, 29);
    let z_exact = stats::norm_isf(p0_exact);

    let cfg5 = ImportanceSamplingConfig {
        n_toys: 2000,
        toy_mode: ToyMode::NoSystematics,
        seed: 202605,
        ..ImportanceSamplingConfig::default()
    };
    let res5 = hybrid_new_significance_importance(&m5, &cfg5, &hep_combine::quiet).unwrap();

    eprintln!(
        "[IS 5-sigma @ N=2000] exact p0={p0_exact:.4e} (Z={z_exact:.4}) | IS p0={:.4e} +/- {:.4e} (Z={:.4} +/- {:.4}) | k_tail={} ESS_tail={:.1} mean_w={:.4} +/- {:.4}",
        res5.p_value,
        res5.p_value_err,
        res5.significance,
        res5.significance_err,
        res5.k_tail,
        res5.ess_tail,
        res5.mean_weight,
        res5.mean_weight_err
    );

    assert!(
        (res5.p_value - p0_exact).abs() <= 3.0 * res5.p_value_err,
        "IS p0 = {:.4e} +/- {:.4e} vs exact {:.4e}",
        res5.p_value,
        res5.p_value_err,
        p0_exact
    );
    assert!(
        (res5.significance - z_exact).abs() < 0.15,
        "IS Z = {:.4} vs exact {:.4}",
        res5.significance,
        z_exact
    );
    assert!(
        (res5.mean_weight - 1.0).abs() < 0.10,
        "mean_weight = {:.4} +/- {:.4}",
        res5.mean_weight,
        res5.mean_weight_err
    );
    assert!(res5.k_tail > 100, "k_tail = {}", res5.k_tail);
    assert!(res5.ess_tail > 50.0, "ess_tail = {:.1}", res5.ess_tail);
    assert!(
        !res5.weight_degeneracy_warning,
        "unexpected degeneracy warnings: {:?}",
        res5.warnings
    );

    // Verify clean serde_json serialization of both config & result!
    let cfg_json = serde_json::to_value(&cfg5).unwrap();
    let res_json = serde_json::to_value(&res5).unwrap();
    assert_eq!(cfg_json["n_toys"], 2000);
    assert!(res_json["p_value"].as_f64().unwrap().is_finite());
    assert!(res_json["ess_tail"].as_f64().unwrap() > 50.0);

    // 6-sigma benchmark: b = 10, n_obs = 35 -> exact p0 ~ 1.38e-9, Z ~ 5.95 sigma!
    let m6 = model_from_card(CARD_6SIGMA_POISSON);
    let p6_exact = exact_poisson_tail(10.0, 35);
    let z6_exact = stats::norm_isf(p6_exact);
    let cfg6 = ImportanceSamplingConfig {
        n_toys: 2000,
        toy_mode: ToyMode::Frequentist,
        seed: 202606,
        ..ImportanceSamplingConfig::default()
    };
    let res6 = hybrid_new_significance_importance(&m6, &cfg6, &hep_combine::quiet).unwrap();
    eprintln!(
        "[IS 6-sigma @ N=2000] exact p0={p6_exact:.4e} (Z={z6_exact:.4}) | IS p0={:.4e} +/- {:.4e} (Z={:.4} +/- {:.4}) | k_tail={} ESS_tail={:.1} mean_w={:.4}",
        res6.p_value,
        res6.p_value_err,
        res6.significance,
        res6.significance_err,
        res6.k_tail,
        res6.ess_tail,
        res6.mean_weight
    );
    assert!(
        (res6.p_value - p6_exact).abs() <= 3.0 * res6.p_value_err,
        "6-sigma IS p0 = {:.4e} +/- {:.4e} vs exact {:.4e}",
        res6.p_value,
        res6.p_value_err,
        p6_exact
    );
    assert!(
        (res6.significance - z6_exact).abs() < 0.15,
        "6-sigma IS Z = {:.4} vs exact {:.4}",
        res6.significance,
        z6_exact
    );
    assert!((res6.mean_weight - 1.0).abs() < 0.10);
    assert!(res6.k_tail > 100);
    assert!(res6.ess_tail > 50.0);
    assert!(!res6.weight_degeneracy_warning);
}

#[test]
fn importance_sampling_multibin_lnn_matches_frequentist_and_asymptotic() {
    let model = model_from_card(CARD_3BIN_3SIGMA_LNN);

    // 1. Asymptotic significance
    let asym = stats::try_significance(&model, false, 1.0, &hep_combine::quiet).unwrap();
    assert!(
        asym.significance > 2.5 && asym.significance < 4.5,
        "unexpected asym Z = {}",
        asym.significance
    );

    // 2. Direct frequentist HybridNew toys (12,000 toys -> ~20+ hits at ~3 sigma)
    let direct_opts = HybridNewOptions {
        toy_mode: ToyMode::Frequentist,
        toys_per_point: 12_000,
        seed: 33333,
        ..HybridNewOptions::default()
    };
    let direct = hybrid_new_significance(&model, &direct_opts).unwrap();
    assert!(!direct.is_lower_bound(), "expected >0 hits at 3 sigma with 12k toys");

    // 3. Importance-sampled frequentist significance with just 2,000 toys!
    let is_cfg = ImportanceSamplingConfig {
        n_toys: 2000,
        toy_mode: ToyMode::Frequentist,
        seed: 44444,
        ..ImportanceSamplingConfig::default()
    };
    let is_res = hybrid_new_significance_importance(&model, &is_cfg, &hep_combine::quiet).unwrap();

    eprintln!(
        "[IS 3-bin lnN @ N=2000] asym Z={:.3} | direct(12k) p0={:.4e}+/-{:.4e} Z={:.3}+/-{:.3} | IS(2k) p0={:.4e}+/-{:.4e} Z={:.3}+/-{:.3} k_tail={} ESS_tail={:.1} mean_w={:.4}",
        asym.significance,
        direct.p_value,
        direct.p_value_err,
        direct.significance,
        direct.significance_err,
        is_res.p_value,
        is_res.p_value_err,
        is_res.significance,
        is_res.significance_err,
        is_res.k_tail,
        is_res.ess_tail,
        is_res.mean_weight
    );

    let comb_p_err = direct.p_value_err.hypot(is_res.p_value_err);
    assert!(
        (is_res.p_value - direct.p_value).abs() <= 3.0 * comb_p_err,
        "IS p0 ({:.4e}) disagrees with direct toys ({:.4e}) beyond 3 sigma ({:.4e})",
        is_res.p_value,
        direct.p_value,
        comb_p_err
    );
    assert!(
        (is_res.significance - asym.significance).abs() < 0.30,
        "IS Z ({:.3}) disagrees with asymptotic Z ({:.3})",
        is_res.significance,
        asym.significance
    );
    // IS with 2,000 toys should beat direct 12,000 toys in precision!
    assert!(
        is_res.p_value_err < direct.p_value_err,
        "IS(2k) err ({:.4e}) should be smaller than direct(12k) err ({:.4e})",
        is_res.p_value_err,
        direct.p_value_err
    );
    assert!(is_res.k_tail > 100);
    assert!(is_res.ess_tail > 50.0);
    assert!((is_res.mean_weight - 1.0).abs() < 0.15);
    assert!(!is_res.weight_degeneracy_warning);

    // Also verify PriorPredictive mode runs cleanly with mean_weight ~ 1 and healthy ESS!
    let prior_cfg = ImportanceSamplingConfig {
        n_toys: 1000,
        toy_mode: ToyMode::PriorPredictive,
        seed: 55555,
        ..ImportanceSamplingConfig::default()
    };
    let prior_res =
        hybrid_new_significance_importance(&model, &prior_cfg, &hep_combine::quiet).unwrap();
    assert!(prior_res.k_tail > 50);
    assert!(prior_res.ess_tail > 20.0);
    assert!((prior_res.mean_weight - 1.0).abs() < 0.20);
    assert!(prior_res.significance > 2.0 && prior_res.significance < 4.5);
}

#[test]
fn importance_sampling_guards_degeneracy_and_edge_cases() {
    let m5 = model_from_card(CARD_5SIGMA_POISSON);

    // Deliberately bad proposal mu_is = 0.01 on a 5-sigma excess -> 0 tail hits, degeneracy warning!
    let bad_cfg = ImportanceSamplingConfig {
        n_toys: 200,
        toy_mode: ToyMode::NoSystematics,
        seed: 123,
        mu_is: Some(0.01),
        ..ImportanceSamplingConfig::default()
    };
    let bad_res = hybrid_new_significance_importance(&m5, &bad_cfg, &hep_combine::quiet).unwrap();
    assert_eq!(bad_res.k_tail, 0);
    assert!(bad_res.weight_degeneracy_warning);
    assert!(!bad_res.warnings.is_empty());
    assert!(bad_res.p_value.is_finite() && bad_res.significance.is_finite());

    // Zero excess card (n_obs = 8 < b = 10 -> q0_obs = 0) -> p0 = 1.0, Z = 0.0, mean_weight = 1.0
    let m_down = model_from_card(
        "\
imax 1
jmax 1
kmax 0
bin          ch1
observation  8
bin          ch1    ch1
process      sig    bkg
process      0      1
rate         1.0    10.0
",
    );
    let down_res = hybrid_new_significance_importance(
        &m_down,
        &ImportanceSamplingConfig {
            n_toys: 100,
            toy_mode: ToyMode::NoSystematics,
            seed: 42,
            ..ImportanceSamplingConfig::default()
        },
        &hep_combine::quiet,
    )
    .unwrap();
    assert_eq!(down_res.q0_obs, 0.0);
    assert_eq!(down_res.mu_is, 0.0);
    assert!((down_res.p_value - 1.0).abs() < 1e-12);
    assert_eq!(down_res.significance, 0.0);
    assert!((down_res.mean_weight - 1.0).abs() < 1e-12);

    // Validation error checks
    assert!(hybrid_new_significance_importance(
        &m5,
        &ImportanceSamplingConfig {
            n_toys: 1,
            ..ImportanceSamplingConfig::default()
        },
        &hep_combine::quiet
    )
    .is_err());
    assert!(hybrid_new_significance_importance(
        &m5,
        &ImportanceSamplingConfig {
            mu_is: Some(-1.0),
            ..ImportanceSamplingConfig::default()
        },
        &hep_combine::quiet
    )
    .is_err());
    assert!(hybrid_new_significance_importance(
        &m5,
        &ImportanceSamplingConfig {
            defensive_fraction: 0.99,
            ..ImportanceSamplingConfig::default()
        },
        &hep_combine::quiet
    )
    .is_err());
}

#[test]
fn crn_and_is_handle_gmn_asymmetric_param_and_high_dim_models() {
    // Card with gmN (Poisson constraint) + rateParam with asymmetric param (RooBifurGauss) + lnN
    let card_rich = "\
imax 1
jmax 1
kmax 3
bin          ch1
observation  28
bin          ch1     ch1
process      sig     bkg
process      0       1
rate         4.0     10.0
lumi lnN     1.08    1.08
bg_stat gmN 20 -     0.5
bkg_scale rateParam ch1 bkg 1.0 [0.3,2.5]
bkg_scale param 1.0 -0.10/+0.15
";
    let m_rich = model_from_card(card_rich);

    // CRN in all three ToyModes on gmN + asymmetric param
    for mode in [
        ToyMode::Frequentist,
        ToyMode::PriorPredictive,
        ToyMode::NoSystematics,
    ] {
        let opts = HybridNewOptions {
            toy_mode: mode,
            toys_per_point: 128,
            seed: 7070,
            cls_acc: 0.0,
            ..HybridNewOptions::default()
        };
        let p1 = eval_hypo_test_crn(&m_rich, 4.0, &opts).unwrap();
        let p2 = eval_hypo_test_crn(&m_rich, 6.0, &opts).unwrap();
        assert!(p2.cls <= p1.cls + 1e-9, "mode={mode:?}: cls(6)={} > cls(4)={}", p2.cls, p1.cls);
    }

    // Importance sampling on gmN + asymmetric param: verify unbiased weight normalization!
    let is_rich = hybrid_new_significance_importance(
        &m_rich,
        &ImportanceSamplingConfig {
            n_toys: 1000,
            toy_mode: ToyMode::Frequentist,
            seed: 8080,
            ..ImportanceSamplingConfig::default()
        },
        &hep_combine::quiet,
    )
    .unwrap();
    assert!(
        (is_rich.mean_weight - 1.0).abs() < 0.15,
        "gmN+asym param mean_weight = {:.4} +/- {:.4}",
        is_rich.mean_weight,
        is_rich.mean_weight_err
    );
    assert!(is_rich.k_tail > 100);
    assert!(is_rich.ess_tail > 30.0);
    assert!(is_rich.significance > 2.5 && is_rich.significance < 5.0);

    // High-dimensional 36-bin card (> SOBOL_MAX_DIMS = 32) verifying seamless fallback to SplitMix64
    let mut bins = String::from("imax 36\njmax 1\nkmax 0\nbin");
    let mut obs = String::from("observation");
    let mut b_row = String::from("bin");
    let mut p_row = String::from("process");
    let mut pi_row = String::from("process");
    let mut r_row = String::from("rate");
    for i in 0..36 {
        bins.push_str(&format!(" b{i}"));
        obs.push_str(" 4");
        b_row.push_str(&format!(" b{i} b{i}"));
        p_row.push_str(" sig bkg");
        pi_row.push_str(" 0 1");
        r_row.push_str(" 0.2 4.0");
    }
    let card_36 = format!("{bins}\n{obs}\n{b_row}\n{p_row}\n{pi_row}\n{r_row}\n");
    let m36 = model_from_card(&card_36);
    let t_lo = generate_toys_crn(&m36, 64, 0.5, ToyMode::NoSystematics, 99, CrnSequence::Sobol)
        .unwrap();
    let t_hi = generate_toys_crn(&m36, 64, 2.0, ToyMode::NoSystematics, 99, CrnSequence::Sobol)
        .unwrap();
    for (a, b) in t_lo.iter().zip(&t_hi) {
        for j in 0..36 {
            assert!(
                b.n_obs[j] >= a.n_obs[j],
                "bin {j} violated CRN monotonicity: {} > {}",
                a.n_obs[j],
                b.n_obs[j]
            );
        }
    }
}
