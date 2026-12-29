//! Wave 5 Beyond-Combine R&D Verification Suite: Small-Sample Asymptotic Validity,
//! Brute-Force-Validated CRN & Importance-Sampling Toy Engines (`TOY-04`), and
//! Rigorous Discrete Profiling (`PAR-05`, `PAR-06`, `PAR-07`, `PAR-08`, `PAR-10`).

#![allow(clippy::excessive_precision, clippy::approx_constant)]

use hep_combine::datacard::parse;
use hep_combine::discrete::{
    fit_discrete, fit_discrete_bnb_audited, model_average_discrete, run_bias_study,
    BiasStudyConfig, DiscreteCandidate, DiscreteFitOptions, DiscreteModel, DiscreteSlot,
    EnvelopeStrategy, LaplacePriorSpec, ModelAveragingMethod, ParameterPrior,
};
use hep_combine::fit::Rng;
use hep_combine::likelihood::{
    assess_asymptotic_validity, AsymptoticRegime, AsymptoticValidityOptions,
};
use hep_combine::model::Model;
use hep_combine::parametric::{
    ParamComponent, ParametricChannel, ParametricFitOptions, ParametricModel, UnbinnedDataset,
};
use hep_combine::pdfs::{Bernstein, Exponential, Gaussian, ParamRef, Pdf, PowerLaw, ProdPdf};
use hep_combine::stats;
use hep_combine::toys::{
    eval_hypo_test, eval_hypo_test_importance, hybrid_new_limit, hybrid_new_limit_crn_detailed,
    hybrid_new_significance, hybrid_new_significance_importance, CrnSequence, HybridNewOptions,
    HybridRule, ImportanceSamplingConfig, TestStatKind, ToyMode,
};
use statrs::function::gamma::ln_gamma;

fn model_from_card(text: &str) -> Model {
    let card = parse("wave5_rnd_small_sample.txt", text).expect("valid datacard");
    Model::new(&card, None).expect("valid model")
}

/// Exact analytical upper Poisson tail $P(N \ge n_{\mathrm{obs}} \mid \mu = b)$.
fn exact_poisson_upper_tail(b: f64, n_obs: usize) -> f64 {
    let ln_b = b.ln();
    let mut sum = 0.0;
    let mut k = n_obs;
    loop {
        let log_p = -b + (k as f64) * ln_b - ln_gamma((k as f64) + 1.0);
        let term = log_p.exp();
        sum += term;
        if k > n_obs + 25 && term < 1e-18 * sum {
            break;
        }
        k += 1;
    }
    sum
}

/// Exact analytical lower Poisson tail $P(N \le n_{\mathrm{obs}} \mid \mu = \lambda)$.
fn exact_poisson_lower_tail(lam: f64, n_obs: usize) -> f64 {
    let ln_l = lam.ln();
    let mut sum = 0.0;
    for k in 0..=n_obs {
        let log_p = -lam + (k as f64) * ln_l - ln_gamma((k as f64) + 1.0);
        sum += log_p.exp();
    }
    sum
}

fn sample_std(xs: &[f64]) -> f64 {
    let n = xs.len() as f64;
    let mean = xs.iter().sum::<f64>() / n;
    let var = xs.iter().map(|&x| (x - mean).powi(2)).sum::<f64>() / (n - 1.0);
    var.sqrt()
}

// ============================================================================
// 1. Per-Result Asymptotic Validity Scoring
// ============================================================================

#[test]
fn asymptotic_validity_gaussian_regime_reliable() {
    // Large-count Gaussian-regime counting + multi-bin shape card (B = 500).
    let card_large = "\
imax 2
jmax 1
kmax 1
bin          sr     cr
observation  505    2000
bin          sr     sr     cr     cr
process      sig    bkg    sig    bkg
process      0      1      0      1
rate         25.0   500.0  0.0    2000.0
lumi lnN     1.05   1.05   1.05   1.05
";
    let model = model_from_card(card_large);

    // Default cheap deterministic indicators only.
    let opts = AsymptoticValidityOptions::default();
    let score = assess_asymptotic_validity(&model, &opts).expect("validity score succeeds");

    eprintln!(
        "[Validity Reliable] score={:.4} regime={:?} N_eff={:.1} min_B={:.1} min_SB={:.1} quad_dev={:.4} active_bounds={:?}",
        score.score,
        score.regime,
        score.effective_count_n_eff,
        score.sensitive_bin_min_expected_b,
        score.sensitive_bin_min_expected_sb,
        score.asimov_quadratic_deviation,
        score.active_bound_nuisances
    );

    assert_eq!(score.regime, AsymptoticRegime::Reliable);
    assert!(
        score.score > 0.85 && score.score <= 1.0,
        "expected score > 0.85 in Gaussian regime, got {}",
        score.score
    );
    assert!(!score.recommend_toys);
    assert_eq!(score.sensitive_bin_count, 1);
    assert!(score.sensitive_bin_min_expected_b > 490.0);
    assert!(score.sensitive_bin_min_expected_sb > 490.0);
    assert!(
        (score.effective_count_n_eff - score.sensitive_bin_min_expected_b).abs() < 5.0,
        "control bin (S=0) must not pollute N_eff: got {:.2} vs B={:.2}",
        score.effective_count_n_eff,
        score.sensitive_bin_min_expected_b
    );
    assert_eq!(score.zero_count_sensitive_bins, 0);
    assert!(score.active_bound_nuisances.is_empty());
    assert!(score.asimov_quadratic_deviation < 0.10);
    assert!(score.toy_calibration.is_none());

    let j = score.to_json();
    assert_eq!(j["regime"], "reliable");
    assert_eq!(j["recommend_toys"], false);
    assert!(j["score"].as_f64().unwrap() > 0.85);

    // Forced toy calibration on Gaussian-regime card confirms asymptotic vs toy agreement!
    let opts_always = AsymptoticValidityOptions::default()
        .with_toy_check(160)
        .with_always_run_toy_check(true)
        .with_toy_seed(202611);
    let checked = assess_asymptotic_validity(&model, &opts_always).unwrap();
    let tc = checked
        .toy_calibration
        .as_ref()
        .expect("always_run_toy_check must populate toy_calibration");
    assert!(tc.n_toys >= 160 && tc.n_b_toys >= 160);
    assert!(tc.asymptotic_cls.is_finite() && tc.toy_cls.is_finite() && tc.toy_cls_err > 0.0);
    assert!(
        tc.z_discrepancy < 3.0,
        "Gaussian-regime asymptotic vs toy CLs should agree: asym={:.4} toy={:.4}+/-{:.4} (z={:.2})",
        tc.asymptotic_cls,
        tc.toy_cls,
        tc.toy_cls_err,
        tc.z_discrepancy
    );
}

#[test]
fn asymptotic_validity_rare_count_unreliable_with_toy_calibration() {
    // Textbook rare-count zero-event card: B = 0.2, S = 2.5, n_obs = 0.
    // Exact CLs(r) = exp(-2.5 r) -> r95 = 1.1983; asymptotic CCGV severely under-estimates CLs!
    let card_rare = "\
imax 1
jmax 1
kmax 0
bin          sr
observation  0
bin          sr    sr
process      sig   bkg
process      0     1
rate         2.5   0.2
";
    let model = model_from_card(card_rare);
    let opts = AsymptoticValidityOptions::default()
        .with_toy_check(300)
        .with_toy_seed(202601)
        .with_toy_mode(ToyMode::NoSystematics);

    let score = assess_asymptotic_validity(&model, &opts).expect("rare-count validity succeeds");
    let tc = score
        .toy_calibration
        .as_ref()
        .expect("Unreliable regime with toy_check_count must run adaptive toy check");

    eprintln!(
        "[Validity Rare n=0 B=0.2] score={:.4} regime={:?} N_eff={:.3} quad_dev={:.3} | r_probe={:.4} asym_CLs={:.4} toy_CLs={:.4}+/-{:.4} z_disc={:.2}",
        score.score,
        score.regime,
        score.effective_count_n_eff,
        score.asimov_quadratic_deviation,
        tc.r_probe,
        tc.asymptotic_cls,
        tc.toy_cls,
        tc.toy_cls_err,
        tc.z_discrepancy
    );

    assert_eq!(score.regime, AsymptoticRegime::Unreliable);
    assert!(
        score.score < 0.50,
        "expected score < 0.5, got {}",
        score.score
    );
    assert!(score.recommend_toys);
    assert_eq!(score.zero_count_sensitive_bins, 1);
    assert!(score.sensitive_bin_min_expected_b < 0.5);
    assert!(score.effective_count_n_eff < 1.0);
    assert!(
        score.asimov_quadratic_deviation > 0.35,
        "expected strong Asimov non-quadraticity, got {}",
        score.asimov_quadratic_deviation
    );
    assert!(!score.warnings.is_empty());

    // Toy calibration must reveal the known anti-conservative asymptotic bias at n_obs = 0!
    assert!(tc.toy_cls.is_finite() && tc.asymptotic_cls.is_finite() && tc.toy_cls_err > 0.0);
    assert!(
        tc.toy_cls > tc.asymptotic_cls + 0.04,
        "exact toy CLs ({:.4}) must exceed anti-conservative asymptotic CLs ({:.4})",
        tc.toy_cls,
        tc.asymptotic_cls
    );
    assert!(
        tc.z_discrepancy > 2.0,
        "expected measurable z_discrepancy > 2.0, got {:.2}",
        tc.z_discrepancy
    );

    let j = score.to_json();
    assert_eq!(j["regime"], "unreliable");
    assert_eq!(j["recommend_toys"], true);
    assert!(j["toy_calibration"]["z_discrepancy"].as_f64().unwrap() > 2.0);
}

#[test]
fn asymptotic_validity_detects_boundary_active_nuisance() {
    // High-count card (B = 500) where a bounded `rateParam` on the background is pulled hard
    // against its upper box bound [0.95, 1.02] by a high control-region count (590 vs 500).
    let card_bounded = "\
imax 2
jmax 1
kmax 0
bin          sr     cr
observation  505    590
bin          sr     sr     cr     cr
process      sig    bkg    sig    bkg
process      0      1      0      1
rate         25.0   500.0  0.0    500.0
bkg_scale rateParam * bkg 1.0 [0.95,1.02]
";
    let card_interior = card_bounded.replace("[0.95,1.02]", "[0.50,2.00]");

    let m_bounded = model_from_card(card_bounded);
    let m_interior = model_from_card(&card_interior);

    let opts = AsymptoticValidityOptions::default();
    let s_bounded = assess_asymptotic_validity(&m_bounded, &opts).unwrap();
    let s_interior = assess_asymptotic_validity(&m_interior, &opts).unwrap();

    eprintln!(
        "[Validity Bound] interior: score={:.4} bounds={:?} | bounded: score={:.4} regime={:?} bounds={:?}",
        s_interior.score,
        s_interior.active_bound_nuisances,
        s_bounded.score,
        s_bounded.regime,
        s_bounded.active_bound_nuisances
    );

    assert!(s_interior.active_bound_nuisances.is_empty());
    assert!(
        s_bounded
            .active_bound_nuisances
            .iter()
            .any(|n| n == "bkg_scale"),
        "expected bkg_scale in active_bound_nuisances, got {:?}",
        s_bounded.active_bound_nuisances
    );
    assert!(
        s_bounded.score < s_interior.score - 0.15,
        "boundary-active nuisance must meaningfully lower validity score: bounded={:.4} vs interior={:.4}",
        s_bounded.score,
        s_interior.score
    );
    assert!(!s_bounded.warnings.is_empty());
}

// ============================================================================
// 2. Brute-Force Validation of CRN & Importance Sampling (`TOY-04`)
// ============================================================================

#[test]
fn importance_sampling_5sigma_analytical_and_2p5sigma_brute_force_validation() {
    // Part A: 5-sigma exact analytical Poisson tail (B = 10, S = 1, n_obs = 29).
    // Exact p0 = 7.6446664e-7 (Z = 4.8074 sigma), where unweighted toys would need ~1e8 draws!
    let card_5sig = "\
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
    let m5 = model_from_card(card_5sig);
    let p0_exact = exact_poisson_upper_tail(10.0, 29);
    let z0_exact = stats::norm_isf(p0_exact);

    let is_cfg = ImportanceSamplingConfig::default()
        .with_n_toys(2000)
        .with_toy_mode(ToyMode::NoSystematics)
        .with_seed(55001);
    let is_5 = hybrid_new_significance_importance(&m5, &is_cfg, &hep_combine::quiet).unwrap();
    let z_pull_5 = (is_5.p_value - p0_exact).abs() / is_5.p_value_err;

    eprintln!(
        "[IS 5-sigma] exact p0={p0_exact:.4e} (Z={z0_exact:.4}) | IS p0={:.4e}+/-{:.4e} (Z={:.4}+/-{:.4}) pull={z_pull_5:.2}s ESS={:.1} tail_ESS={:.1} max_w_frac={:.4}",
        is_5.p_value,
        is_5.p_value_err,
        is_5.significance,
        is_5.significance_err,
        is_5.ess(),
        is_5.tail_ess(),
        is_5.max_weight_fraction
    );

    assert!(
        z_pull_5 <= 2.5,
        "5-sigma IS p0 ({:.4e} +/- {:.4e}) deviated from exact ({p0_exact:.4e}) by {z_pull_5:.2} sigma",
        is_5.p_value,
        is_5.p_value_err
    );
    assert!(is_5.ess().is_finite() && is_5.ess() > 50.0);
    assert!(is_5.tail_ess().is_finite() && is_5.tail_ess() > 50.0);
    assert!(is_5.max_weight_fraction > 0.0 && is_5.max_weight_fraction < 0.15);
    assert!(!is_5.weight_degeneracy_warning);

    // Also verify opt-in `HybridNewOptions::with_importance_sampling(true)` invokes IS cleanly!
    let via_opts = hybrid_new_significance(
        &m5,
        &HybridNewOptions::default()
            .with_toys_per_point(2000)
            .with_toy_mode(ToyMode::NoSystematics)
            .with_seed(55001)
            .with_importance_sampling(true),
    )
    .unwrap();
    assert!((via_opts.p_value - is_5.p_value).abs() < 1e-18);
    assert!((via_opts.significance - is_5.significance).abs() < 1e-12);

    // Part B: ~2.5-sigma multi-bin card with lnN + gmN systematics validated against 10,000 brute-force toys!
    let card_2p5 = "\
imax 2
jmax 1
kmax 2
bin          sr     cr
observation  24     98
bin          sr     sr     cr     cr
process      sig    bkg    sig    bkg
process      0      1      0      1
rate         6.0    12.0   0.0    100.0
lumi lnN     1.06   1.06   1.06   1.06
bg_mc gmN 24 -      0.5    -      -
";
    let m_2p5 = model_from_card(card_2p5);

    let brute = hybrid_new_significance(
        &m_2p5,
        &HybridNewOptions::default()
            .with_toys_per_point(10_000)
            .with_toy_mode(ToyMode::Frequentist)
            .with_seed(25001),
    )
    .unwrap();
    assert!(
        !brute.is_lower_bound && brute.k_tail >= 15,
        "expected >= 15 brute-force hits at ~2.5 sigma, got {}",
        brute.k_tail
    );

    let is_2p5 = hybrid_new_significance_importance(
        &m_2p5,
        &ImportanceSamplingConfig::default()
            .with_n_toys(1500)
            .with_toy_mode(ToyMode::Frequentist)
            .with_seed(25002),
        &hep_combine::quiet,
    )
    .unwrap();

    let comb_err = brute.p_value_err.hypot(is_2p5.p_value_err);
    let pull_bf = (is_2p5.p_value - brute.p_value).abs() / comb_err;
    let var_eff_ratio = (brute.p_value_err / is_2p5.p_value_err).powi(2)
        * (brute.q0_toys.len() as f64 / is_2p5.n_toys as f64);

    eprintln!(
        "[IS 2.5-sigma vs 10k Brute-Force] brute: p0={:.4e}+/-{:.4e} (Z={:.3}, k={}) | IS(1.5k): p0={:.4e}+/-{:.4e} (Z={:.3}, tail_ESS={:.1}) | pull={pull_bf:.2}s | eff_gain={var_eff_ratio:.1}x",
        brute.p_value,
        brute.p_value_err,
        brute.significance,
        brute.k_tail,
        is_2p5.p_value,
        is_2p5.p_value_err,
        is_2p5.significance,
        is_2p5.tail_ess()
    );

    assert!(
        pull_bf <= 2.5,
        "IS p0 ({:.4e}) vs brute-force ({:.4e}) pull = {pull_bf:.2} > 2.5",
        is_2p5.p_value,
        brute.p_value
    );
    assert!(is_2p5.tail_ess() > 20.0);
    assert!(
        is_2p5.p_value_err < brute.p_value_err,
        "IS(1.5k) error ({:.4e}) must beat brute-force(10k) error ({:.4e})",
        is_2p5.p_value_err,
        brute.p_value_err
    );
    assert!(
        var_eff_ratio > 10.0,
        "expected > 10x variance-per-toy efficiency gain, got {var_eff_ratio:.1}x"
    );

    // Part C: Weight degeneracy warning & non-fabricated positive error on bad proposal!
    let deg = hybrid_new_significance_importance(
        &m5,
        &ImportanceSamplingConfig::default()
            .with_n_toys(200)
            .with_toy_mode(ToyMode::NoSystematics)
            .with_seed(999)
            .with_mu_is(Some(0.05)),
        &hep_combine::quiet,
    )
    .unwrap();
    assert!(deg.weight_degeneracy_warning);
    assert!(!deg.warnings.is_empty());
    assert!(
        deg.p_value_err.is_finite() && deg.p_value_err > 0.0,
        "degenerate IS must never fabricate zero p_value_err (got {})",
        deg.p_value_err
    );
}

#[test]
fn importance_sampling_cls_clb_deficit_regime_matches_exact_and_brute_force() {
    // Part A: Deep downward-fluctuated counting card: B = 20, S = 5, n_obs = 6, testing r = 1.0.
    // Exact CLb = P(N <= 6 | 20) = 2.548e-4, CLs+b = P(N <= 6 | 25) = 5.143e-6, CLs = 0.02018!
    let card_deficit = "\
imax 1
jmax 1
kmax 0
bin          sr
observation  6
bin          sr    sr
process      sig   bkg
process      0     1
rate         5.0   20.0
";
    let m_def = model_from_card(card_deficit);
    let clb_exact = exact_poisson_lower_tail(20.0, 6);
    let clsb_exact = exact_poisson_lower_tail(25.0, 6);
    let cls_exact = clsb_exact / clb_exact;

    // Standard unweighted toys (400 toys) hit 0 B-only tail counts -> CLb = 0, CLs = NaN!
    let unwt_opts = HybridNewOptions::default()
        .with_test_stat(TestStatKind::Lhc)
        .with_toy_mode(ToyMode::NoSystematics)
        .with_rule(HybridRule::Cls)
        .with_toys_per_point(400)
        .with_full_b_toys(true)
        .with_seed(71001)
        .with_cls_acc(0.0);
    let unwt = eval_hypo_test(&m_def, 1.0, &unwt_opts).unwrap();
    assert_eq!(unwt.clb, 0.0, "expected unweighted toys to hit CLb == 0");
    assert!(
        unwt.cls.is_nan(),
        "TOY-01: unweighted CLs must be NaN when CLb == 0"
    );

    // Importance-sampled CLs/CLb (1000 toys) richly populates BOTH tails with exact unbiased estimates!
    let is_opts = HybridNewOptions::default()
        .with_test_stat(TestStatKind::Lhc)
        .with_toy_mode(ToyMode::NoSystematics)
        .with_rule(HybridRule::Cls)
        .with_toys_per_point(1000)
        .with_full_b_toys(true)
        .with_seed(71002)
        .with_cls_acc(0.0)
        .with_importance_sampling(true);

    let is_pt = eval_hypo_test_importance(&m_def, 1.0, &is_opts).unwrap();
    let z_clb = (is_pt.clb - clb_exact).abs() / is_pt.clb_err;
    let z_clsb = (is_pt.clsb - clsb_exact).abs() / is_pt.clsb_err;
    let z_cls = (is_pt.cls - cls_exact).abs() / is_pt.cls_err;

    eprintln!(
        "[IS CLs Deficit B=20 n=6 r=1] exact: CLb={clb_exact:.4e} CLsb={clsb_exact:.4e} CLs={cls_exact:.5} | IS(1k): CLb={:.4e}+/-{:.4e} ({z_clb:.2}s) CLsb={:.4e}+/-{:.4e} ({z_clsb:.2}s) CLs={:.5}+/-{:.5} ({z_cls:.2}s) | tail_ESS_b={:.1} tail_ESS_sb={:.1}",
        is_pt.clb,
        is_pt.clb_err,
        is_pt.clsb,
        is_pt.clsb_err,
        is_pt.cls,
        is_pt.cls_err,
        is_pt.tail_ess_b,
        is_pt.tail_ess_sb
    );

    assert!(is_pt.clb > 0.0 && is_pt.clb_err > 0.0);
    assert!(is_pt.clsb > 0.0 && is_pt.clsb_err > 0.0);
    assert!(is_pt.cls.is_finite() && is_pt.cls_err > 0.0);
    assert!(z_clb <= 2.5, "IS CLb pull {z_clb:.2} > 2.5");
    assert!(z_clsb <= 2.5, "IS CLs+b pull {z_clsb:.2} > 2.5");
    assert!(z_cls <= 2.5, "IS CLs pull {z_cls:.2} > 2.5");
    assert!(is_pt.tail_ess_b > 20.0 && is_pt.tail_ess_sb > 20.0);
    assert!((is_pt.mean_weight_b - 1.0).abs() < 0.15);
    assert!((is_pt.mean_weight_sb - 1.0).abs() < 0.15);
    assert!(!is_pt.weight_degeneracy_warning);

    // End-to-end `hybrid_new_limit` with `.with_importance_sampling(true)` resolves the 95% CLs limit!
    // Exact 95% CLs limit for B=20, S=5, n=6 solves P(N<=6|20+5r)/P(N<=6|20) = 0.05 -> r ≈ 0.7805.
    let lim_is = hybrid_new_limit(
        &m_def,
        &HybridNewOptions::default()
            .with_test_stat(TestStatKind::Lhc)
            .with_toy_mode(ToyMode::NoSystematics)
            .with_rule(HybridRule::Cls)
            .with_cl(0.95)
            .with_toys_per_point(600)
            .with_full_b_toys(true)
            .with_seed(71003)
            .with_r_rel_acc(0.03)
            .with_cls_acc(0.0)
            .with_r_min(0.0)
            .with_r_max(4.0)
            .with_importance_sampling(true),
        &hep_combine::quiet,
    )
    .unwrap();
    // Solve exact r95 analytically by bisection for verification.
    let (mut lo, mut hi) = (0.0_f64, 3.0_f64);
    for _ in 0..60 {
        let mid = 0.5 * (lo + hi);
        if exact_poisson_lower_tail(20.0 + 5.0 * mid, 6) / clb_exact > 0.05 {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    let exact_r95 = 0.5 * (lo + hi);
    eprintln!(
        "[IS HybridNew Limit Deficit] exact r95={exact_r95:.4} | IS r95={:.4}+/-{:.4}",
        lim_is.observed, lim_is.observed_err
    );
    assert!(
        (lim_is.observed - exact_r95).abs() < 0.06,
        "IS limit {:.4} drifted from exact {exact_r95:.4}",
        lim_is.observed
    );

    // Part B: Multi-bin deficit with correlated lnN nuisance (Frequentist mode) vs brute-force toys!
    let card_mb_def = "\
imax 2
jmax 1
kmax 1
bin          sr     cr
observation  5      102
bin          sr     sr     cr     cr
process      sig    bkg    sig    bkg
process      0      1      0      1
rate         5.0    15.0   0.0    100.0
lumi lnN     1.08   1.08   1.08   1.08
";
    let m_mb = model_from_card(card_mb_def);
    let bf_mb = eval_hypo_test(
        &m_mb,
        0.8,
        &HybridNewOptions::default()
            .with_test_stat(TestStatKind::Lhc)
            .with_toy_mode(ToyMode::Frequentist)
            .with_rule(HybridRule::Cls)
            .with_toys_per_point(8000)
            .with_full_b_toys(true)
            .with_seed(72001)
            .with_cls_acc(0.0),
    )
    .unwrap();
    let is_mb = eval_hypo_test_importance(
        &m_mb,
        0.8,
        &HybridNewOptions::default()
            .with_test_stat(TestStatKind::Lhc)
            .with_toy_mode(ToyMode::Frequentist)
            .with_rule(HybridRule::Cls)
            .with_toys_per_point(1000)
            .with_full_b_toys(true)
            .with_seed(72002)
            .with_cls_acc(0.0)
            .with_importance_sampling(true),
    )
    .unwrap();
    let pull_mb_clb = (is_mb.clb - bf_mb.clb).abs() / is_mb.clb_err.hypot(bf_mb.clb_err);
    let pull_mb_cls = (is_mb.cls - bf_mb.cls).abs() / is_mb.cls_err.hypot(bf_mb.cls_err);
    eprintln!(
        "[IS Multi-Bin Frequentist Deficit] BF(8k): CLb={:.4e}+/-{:.4e} CLs={:.4}+/-{:.4} | IS(1k): CLb={:.4e}+/-{:.4e} CLs={:.4}+/-{:.4} | pulls=({pull_mb_clb:.2}s, {pull_mb_cls:.2}s)",
        bf_mb.clb, bf_mb.clb_err, bf_mb.cls, bf_mb.cls_err,
        is_mb.clb, is_mb.clb_err, is_mb.cls, is_mb.cls_err
    );
    assert!(
        pull_mb_clb <= 2.5,
        "Frequentist IS CLb pull = {pull_mb_clb:.2}"
    );
    assert!(
        pull_mb_cls <= 2.5,
        "Frequentist IS CLs pull = {pull_mb_cls:.2}"
    );
    assert!(is_mb.tail_ess_b > 20.0 && is_mb.tail_ess_sb > 20.0);

    // Guard: mutually exclusive flags (`use_crn && use_importance_sampling`) rejected cleanly!
    let bad_opts = HybridNewOptions::default()
        .with_crn(true)
        .with_importance_sampling(true);
    assert!(eval_hypo_test(&m_def, 1.0, &bad_opts).is_err());
    assert!(hybrid_new_limit(&m_def, &bad_opts, &hep_combine::quiet).is_err());
}

#[test]
fn crn_limit_matches_standard_while_slashing_adjacent_jump_variance() {
    let card = "\
imax 1
jmax 1
kmax 1
bin          sr
observation  14
bin          sr     sr
process      sig    bkg
process      0      1
rate         5.0    12.0
lumi lnN     1.08   1.08
";
    let model = model_from_card(card);
    let mut std_lims = Vec::new();
    let mut crn_lims = Vec::new();
    let mut sum_vr = 0.0;
    let mut total_crn_inversions = 0usize;

    for i in 0..6u64 {
        let seed = 8800 + i * 97;
        let opts = HybridNewOptions::default()
            .with_test_stat(TestStatKind::Lhc)
            .with_toy_mode(ToyMode::Frequentist)
            .with_rule(HybridRule::Cls)
            .with_cl(0.95)
            .with_toys_per_point(180)
            .with_seed(seed)
            .with_r_rel_acc(0.025)
            .with_cls_acc(0.0)
            .with_r_min(0.0)
            .with_r_max(8.0);
        let std_res = hybrid_new_limit(&model, &opts, &hep_combine::quiet).unwrap();
        let crn_res =
            hybrid_new_limit_crn_detailed(&model, &opts, CrnSequence::Sobol, &hep_combine::quiet)
                .unwrap();
        assert!(
            crn_res.crn.mean_paired_delta_err < crn_res.crn.mean_unpaired_delta_err,
            "seed {seed}: paired delta err ({:.4}) must be < unpaired ({:.4})",
            crn_res.crn.mean_paired_delta_err,
            crn_res.crn.mean_unpaired_delta_err
        );
        std_lims.push(std_res.observed);
        crn_lims.push(crn_res.result.observed);
        sum_vr += crn_res.crn.mean_variance_reduction;
        total_crn_inversions += crn_res.crn.monotonicity_violations;
    }

    let mean_std = std_lims.iter().sum::<f64>() / std_lims.len() as f64;
    let mean_crn = crn_lims.iter().sum::<f64>() / crn_lims.len() as f64;
    let sd_std = sample_std(&std_lims);
    let sd_crn = sample_std(&crn_lims);
    let mean_vr = sum_vr / std_lims.len() as f64;

    eprintln!(
        "[CRN Validation] std={mean_std:.4}+/-{sd_std:.4} | crn={mean_crn:.4}+/-{sd_crn:.4} | mean_VR={mean_vr:.2}x | inversions={total_crn_inversions}"
    );

    // Agreement within MC error
    let se_diff = (sd_std.powi(2) + sd_crn.powi(2)).sqrt() / (std_lims.len() as f64).sqrt();
    assert!(
        (mean_crn - mean_std).abs() <= 3.0 * se_diff.max(0.05),
        "CRN mean ({mean_crn:.4}) drifted from standard ({mean_std:.4})"
    );
    assert!(
        mean_vr > 2.0,
        "expected > 2x adjacent-point variance reduction, got {mean_vr:.2}x"
    );
    assert_eq!(total_crn_inversions, 0);
}

// ============================================================================
// 3. Rigorous Discrete Profiling (`PAR-05`, `PAR-06`, `PAR-07`, `PAR-08`, `PAR-10`)
// ============================================================================

/// Build a 2-family `DiscreteModel` (`Exponential` vs `PowerLaw` background + `Gaussian` signal).
fn build_exp_vs_pow_discrete_model() -> DiscreteModel {
    let mut rng = Rng::new(202655);
    let (lo, hi) = (105.0_f64, 160.0_f64);
    let lam = -0.035_f64;
    let e_lo = (lam * lo).exp();
    let e_hi = (lam * hi).exp();
    let mut events = Vec::with_capacity(420);
    for _ in 0..380 {
        let u = rng.uniform();
        events.push((e_lo + u * (e_hi - e_lo)).ln() / lam);
    }
    for _ in 0..40 {
        loop {
            let x = rng.normal(125.0, 2.0);
            if (lo..=hi).contains(&x) {
                events.push(x);
                break;
            }
        }
    }

    let mut base = ParametricModel::new();
    let r_idx = base.add_poi("r", 1.0, (-5.0, 10.0)).unwrap();
    let nbkg_idx = base.add_param("nbkg", 380.0, (10.0, 4000.0)).unwrap();
    let lam_idx = base.add_param("lam", -0.035, (-0.3, -0.002)).unwrap();
    let alpha_idx = base.add_param("alpha", -4.5, (-15.0, -0.2)).unwrap();

    let sig_pdf = Pdf::Gaussian(Gaussian {
        obs_idx: 0,
        mean: ParamRef::Const(125.0),
        sigma: ParamRef::Const(2.0),
    });
    let bkg_exp = Pdf::Exponential(Exponential {
        obs_idx: 0,
        lambda: ParamRef::Param(lam_idx),
    });
    let bkg_pow = Pdf::PowerLaw(PowerLaw {
        obs_idx: 0,
        alpha: ParamRef::Param(alpha_idx),
    });

    let sig_yield = ParamRef::from_expr_str("40.0 * @0", vec![r_idx]).unwrap();
    let ds = UnbinnedDataset::from_1d("mgg", events).unwrap();

    base.add_channel(ParametricChannel::Unbinned {
        name: "ch0".into(),
        observables: vec!["mgg".into()],
        domain: vec![(lo, hi)],
        components: vec![
            ParamComponent {
                name: "sig".into(),
                pdf: sig_pdf,
                yield_ref: sig_yield,
                is_signal: true,
            },
            ParamComponent {
                name: "bkg".into(),
                pdf: bkg_exp.clone(),
                yield_ref: ParamRef::Param(nbkg_idx),
                is_signal: false,
            },
        ],
        data: ds,
        masked: false,
        extended: true,
    })
    .unwrap();

    let slot = DiscreteSlot::new(
        "pdfindex_ch0",
        0,
        1,
        vec![
            DiscreteCandidate::new("bkg_exp", bkg_exp),
            DiscreteCandidate::new("bkg_pow", bkg_pow),
        ],
    );
    DiscreteModel::new(base, vec![slot]).unwrap()
}

#[test]
fn discrete_bias_study_envelope_coverage_and_standard_errors_on_every_summary() {
    let model = build_exp_vs_pow_discrete_model();
    let cfg = BiasStudyConfig::default()
        .with_truth_combos(Vec::new())
        .with_fit_fixed_combos(true)
        .with_injected_signals(vec![0.0, 1.0])
        .with_n_toys(40)
        .with_seed(202605)
        .with_strategy(EnvelopeStrategy::Exhaustive)
        .with_pull_threshold(0.14);

    let study = run_bias_study(&model, &cfg, &hep_combine::quiet).unwrap();
    assert_eq!(study.cells.len(), 12); // 2 truths * 2 mu_inj * (1 envelope + 2 fixed)

    for cell in &study.cells {
        assert!(
            cell.n_converged >= 30,
            "low convergence in ({}, {}, mu={}): {}/{}",
            cell.truth_label,
            cell.fit_label,
            cell.injected_mu,
            cell.n_converged,
            cell.n_toys
        );
        // Every single summary SE must be finite and strictly positive (`PAR-06`)!
        assert!(cell.mean_pull_err.is_finite() && cell.mean_pull_err > 0.0);
        assert!(cell.median_pull_se.is_finite() && cell.median_pull_se > 0.0);
        assert_eq!(cell.median_pull_err, cell.median_pull_se);
        assert!(cell.pull_width_err.is_finite() && cell.pull_width_err > 0.0);
        assert!(cell.bias_err.is_finite() && cell.bias_err > 0.0);
        assert!(cell.coverage_68_err.is_finite() && cell.coverage_68_err > 0.0);
        assert!(cell.coverage_95.is_finite() && (0.0..=1.0).contains(&cell.coverage_95));
        assert!(cell.coverage_95_err.is_finite() && cell.coverage_95_err > 0.0);
        assert!(cell.hesse_coverage_68_err.is_finite() && cell.hesse_coverage_68_err > 0.0);
        assert!(
            cell.coverage_95 >= cell.coverage_68 - 1e-12,
            "95% coverage ({}) must be >= 68% coverage ({})",
            cell.coverage_95,
            cell.coverage_68
        );

        // Exact consistency of envelope_* fields and mean_pull_err formula
        assert_eq!(cell.envelope_coverage_68, cell.coverage_68);
        assert_eq!(cell.envelope_coverage_68_err, cell.coverage_68_err);
        assert_eq!(cell.envelope_median_pull, cell.median_pull);
        assert_eq!(cell.envelope_mean_pull, cell.mean_pull);
        assert_eq!(cell.envelope_mean_pull_err, cell.mean_pull_err);
        let expected_mean_se = cell.pull_width / (cell.n_converged as f64).sqrt();
        assert!((cell.mean_pull_err - expected_mean_se).abs() < 1e-12);

        if cell.fit_label == "envelope" {
            eprintln!(
                "[Envelope Bias] truth={} mu={} | med_pull={:+.3}+/-{:.3} mean_pull={:+.3}+/-{:.3} width={:.3}+/-{:.3} cov68={:.3}+/-{:.3} cov95={:.3}+/-{:.3}",
                cell.truth_label,
                cell.injected_mu,
                cell.envelope_median_pull,
                cell.median_pull_err,
                cell.envelope_mean_pull,
                cell.envelope_mean_pull_err,
                cell.pull_width,
                cell.pull_width_err,
                cell.envelope_coverage_68,
                cell.envelope_coverage_68_err,
                cell.coverage_95,
                cell.coverage_95_err
            );
            assert!(
                (0.45..=0.95).contains(&cell.envelope_coverage_68),
                "envelope 68% coverage out of reasonable range: {:.3}",
                cell.envelope_coverage_68
            );
            assert!(
                cell.coverage_95 >= 0.75,
                "envelope 95% coverage too low: {:.3}",
                cell.coverage_95
            );
            assert!(
                cell.envelope_median_pull.abs() < 0.50,
                "envelope median pull unexpectedly large: {:.3}",
                cell.envelope_median_pull
            );
        }
    }

    // Verify all new SE and coverage fields serialize into RFC 8259 JSON!
    let parsed: serde_json::Value = serde_json::from_str(&study.to_json()).unwrap();
    let c0 = &parsed["cells"][0];
    for key in [
        "mean_pull_err",
        "median_pull_err",
        "pull_width_err",
        "bias_err",
        "coverage_68_err",
        "coverage_95",
        "coverage_95_err",
        "envelope_coverage_68",
        "envelope_coverage_68_err",
        "envelope_median_pull",
        "envelope_mean_pull",
        "envelope_mean_pull_err",
    ] {
        assert!(
            c0[key].as_f64().is_some_and(f64::is_finite),
            "JSON cell missing finite '{key}': {c0}"
        );
    }
}

/// Build an exact 2D quadratic/Gaussian `DiscreteModel` with:
/// - Candidate 0 (`indep_1d`, d=1 free shape param `a0`): `N(x | a0, sx^2) * N(y | 0, sy^2)`
/// - Candidate 1 (`coupled_2d`, d=2 coupled shape params `(a1, a2)` with non-diagonal Hessian!):
///   `N(x | a1 + 0.5*a2, sx^2) * N(y | a2, sy^2)`
///
/// Because `[-30, 30]` is > 50 sigma wide, truncation error is `< 1e-100` (exact 0 in f64), so
/// both NLLs are exact quadratics with closed-form analytic Hessians and closed-form Laplace `log Z`!
fn build_exact_quadratic_discrete_model(
    box_a0: (f64, f64),
    box_a1: (f64, f64),
    box_a2: (f64, f64),
) -> (DiscreteModel, usize, f64, f64, f64, f64) {
    let sx = 0.5_f64;
    let sy = 0.4_f64;
    let mut rng = Rng::new(202607);
    let n = 24usize;
    let mut xs = Vec::with_capacity(n);
    let mut ys = Vec::with_capacity(n);
    for _ in 0..n {
        xs.push(rng.normal(0.6, sx));
        ys.push(rng.normal(0.15, sy));
    }
    let xbar = xs.iter().sum::<f64>() / (n as f64);
    let ybar = ys.iter().sum::<f64>() / (n as f64);

    // Exact NLLs at MLE for Candidate 0 (a0 = xbar) and Candidate 1 (a2 = ybar, a1 = xbar - 0.5*ybar).
    let const_term = 0.5
        * (n as f64)
        * ((2.0 * std::f64::consts::PI * sx * sx).ln()
            + (2.0 * std::f64::consts::PI * sy * sy).ln());
    let ss_x: f64 = xs.iter().map(|&x| (x - xbar).powi(2)).sum();
    let ss_y0: f64 = ys.iter().map(|&y| y * y).sum();
    let ss_y1: f64 = ys.iter().map(|&y| (y - ybar).powi(2)).sum();
    let nll0_exact = const_term + ss_x / (2.0 * sx * sx) + ss_y0 / (2.0 * sy * sy);
    let nll1_exact = const_term + ss_x / (2.0 * sx * sx) + ss_y1 / (2.0 * sy * sy);

    let mut base = ParametricModel::new();
    let _r_idx = base.add_poi("r", 0.0, (-5.0, 5.0)).unwrap();
    let a0_idx = base.add_param("a0", 0.0, box_a0).unwrap();
    let a1_idx = base.add_param("a1", 0.0, box_a1).unwrap();
    let a2_idx = base.add_param("a2", 0.0, box_a2).unwrap();

    let pdf0 = Pdf::Prod(ProdPdf::factorized(vec![
        Pdf::Gaussian(Gaussian {
            obs_idx: 0,
            mean: ParamRef::Param(a0_idx),
            sigma: ParamRef::Const(sx),
        }),
        Pdf::Gaussian(Gaussian {
            obs_idx: 1,
            mean: ParamRef::Const(0.0),
            sigma: ParamRef::Const(sy),
        }),
    ]));
    let mean_x1 = ParamRef::from_expr_str("@0 + 0.5 * @1", vec![a1_idx, a2_idx]).unwrap();
    let pdf1 = Pdf::Prod(ProdPdf::factorized(vec![
        Pdf::Gaussian(Gaussian {
            obs_idx: 0,
            mean: mean_x1,
            sigma: ParamRef::Const(sx),
        }),
        Pdf::Gaussian(Gaussian {
            obs_idx: 1,
            mean: ParamRef::Param(a2_idx),
            sigma: ParamRef::Const(sy),
        }),
    ]));

    let ds = UnbinnedDataset::from_columns(vec!["x".into(), "y".into()], vec![xs, ys]).unwrap();

    base.add_channel(ParametricChannel::Unbinned {
        name: "quad2d".into(),
        observables: vec!["x".into(), "y".into()],
        domain: vec![(-30.0, 30.0), (-30.0, 30.0)],
        components: vec![ParamComponent {
            name: "bkg".into(),
            pdf: pdf0.clone(),
            yield_ref: ParamRef::Const(n as f64),
            is_signal: false,
        }],
        data: ds,
        masked: false,
        extended: false,
    })
    .unwrap();

    let slot = DiscreteSlot::new(
        "pdfindex_quad",
        0,
        0,
        vec![
            DiscreteCandidate::new("indep_1d", pdf0).with_n_params(1.0),
            DiscreteCandidate::new("coupled_2d", pdf1).with_n_params(2.0),
        ],
    );
    let dm = DiscreteModel::new(base, vec![slot]).unwrap();
    (dm, n, sx, sy, nll0_exact, nll1_exact)
}

#[test]
fn laplace_evidence_exact_analytic_match_and_occam_factor_vs_aic() {
    let box_a0 = (-5.0_f64, 5.0_f64);
    let box_a1 = (-5.0_f64, 5.0_f64);
    let box_a2 = (-4.0_f64, 4.0_f64);
    let (dm_tight, n, sx, sy, nll0_exact, nll1_exact) =
        build_exact_quadratic_discrete_model(box_a0, box_a1, box_a2);

    // Fix the dummy POI `r = 0.0` so the integrated free parameters are strictly {a0} (d=1) and
    // {(a1, a2)} (d=2 with non-diagonal Hessian!).
    let fixed_r = [("r".to_string(), 0.0)];
    let fit_opts = ParametricFitOptions {
        tolerance: 1e-12,
        compute_covariance: true,
        ..ParametricFitOptions::default()
    };
    let prior_spec = LaplacePriorSpec::default();

    let res_lap = model_average_discrete(
        &dm_tight,
        &fixed_r,
        ModelAveragingMethod::LaplaceEvidence,
        &prior_spec,
        &fit_opts,
        &hep_combine::quiet,
    )
    .unwrap();
    let res_aic = model_average_discrete(
        &dm_tight,
        &fixed_r,
        ModelAveragingMethod::Aic,
        &prior_spec,
        &fit_opts,
        &hep_combine::quiet,
    )
    .unwrap();

    // Exact closed-form Gaussian integrals:
    //   H_0 = [N / sx^2] => log det H_0 = ln(N / sx^2)
    //   H_1 = N * [[1/sx^2, 0.5/sx^2], [0.5/sx^2, 0.25/sx^2 + 1/sy^2]]
    //       => det H_1 = N^2 / (sx^2 * sy^2) => log det H_1 = ln(N^2 / (sx^2 * sy^2))
    let nf = n as f64;
    let log_det_h0_exact = (nf / (sx * sx)).ln();
    let log_det_h1_exact = ((nf * nf) / (sx * sx * sy * sy)).ln();
    let log_z0_exact = -nll0_exact + 0.5 * (2.0 * std::f64::consts::PI).ln()
        - 0.5 * log_det_h0_exact
        - (box_a0.1 - box_a0.0).ln();
    let log_z1_exact = -nll1_exact + 1.0 * (2.0 * std::f64::consts::PI).ln()
        - 0.5 * log_det_h1_exact
        - (box_a1.1 - box_a1.0).ln()
        - (box_a2.1 - box_a2.0).ln();

    let c0 = &res_lap.candidates[0];
    let c1 = &res_lap.candidates[1];
    eprintln!(
        "[Laplace Exact] c0: logZ={:.12} exact={:.12} diff={:.2e} | c1: logZ={:.12} exact={:.12} diff={:.2e}",
        c0.log_evidence,
        log_z0_exact,
        (c0.log_evidence - log_z0_exact).abs(),
        c1.log_evidence,
        log_z1_exact,
        (c1.log_evidence - log_z1_exact).abs()
    );

    assert!(c0.hessian_positive_definite && c1.hessian_positive_definite);
    assert_eq!(c0.n_free_params, 1);
    assert_eq!(c1.n_free_params, 2);
    assert!(
        (c0.log_det_hessian - log_det_h0_exact).abs() < 1e-10,
        "c0 log_det_H err = {:.2e}",
        (c0.log_det_hessian - log_det_h0_exact).abs()
    );
    assert!(
        (c1.log_det_hessian - log_det_h1_exact).abs() < 1e-10,
        "c1 non-diagonal log_det_H err = {:.2e}",
        (c1.log_det_hessian - log_det_h1_exact).abs()
    );
    assert!(
        (c0.log_evidence - log_z0_exact).abs() < 1e-10,
        "c0 logZ err = {:.2e}",
        (c0.log_evidence - log_z0_exact).abs()
    );
    assert!(
        (c1.log_evidence - log_z1_exact).abs() < 1e-10,
        "c1 logZ err = {:.2e}",
        (c1.log_evidence - log_z1_exact).abs()
    );
    let w_sum: f64 = res_lap.weights.iter().map(|(_, w)| *w).sum();
    assert!((w_sum - 1.0).abs() < 1e-12);

    // Occam factor test: widen Candidate 1's parameter box priors by 10x in BOTH dimensions!
    // AIC must be 100% invariant, while Laplace log Z_1 drops by EXACTLY 2*ln(10) = ln(100)!
    let (dm_wide, _, _, _, _, _) =
        build_exact_quadratic_discrete_model(box_a0, (-50.0, 50.0), (-40.0, 40.0));
    let res_lap_wide = model_average_discrete(
        &dm_wide,
        &fixed_r,
        ModelAveragingMethod::LaplaceEvidence,
        &prior_spec,
        &fit_opts,
        &hep_combine::quiet,
    )
    .unwrap();
    let res_aic_wide = model_average_discrete(
        &dm_wide,
        &fixed_r,
        ModelAveragingMethod::Aic,
        &prior_spec,
        &fit_opts,
        &hep_combine::quiet,
    )
    .unwrap();

    // AIC is completely invariant to widening parameter box bounds!
    assert!(
        (res_aic_wide.weights[0].1 - res_aic.weights[0].1).abs() < 1e-10,
        "AIC must be invariant to prior box width"
    );
    assert!(
        (res_aic_wide.weights[1].1 - res_aic.weights[1].1).abs() < 1e-10,
        "AIC must be invariant to prior box width"
    );

    // Laplace properly penalizes the 100x wider prior volume by EXACTLY -ln(100)!
    let delta_log_z1 = res_lap.candidates[1].log_evidence - res_lap_wide.candidates[1].log_evidence;
    let expected_occam = (100.0_f64).ln();
    assert!(
        (delta_log_z1 - expected_occam).abs() < 1e-10,
        "Occam penalty delta_log_Z1 = {:.12} vs exact ln(100) = {:.12}",
        delta_log_z1,
        expected_occam
    );
    assert!(
        res_lap_wide.weights[0].1 > res_lap.weights[0].1,
        "widening Candidate 1 prior must shift posterior weight toward simpler Candidate 0: wide={:.4} vs tight={:.4}",
        res_lap_wide.weights[0].1,
        res_lap.weights[0].1
    );

    // Honest PenalizedProfile vs true AIC label on DiscreteFitResult (`PAR-08`, `REV-25`) + Law of Total Variance on free POI model!
    let dm_phys = build_exp_vs_pow_discrete_model();
    let std_fit = fit_discrete(
        &dm_phys,
        &[],
        EnvelopeStrategy::Exhaustive,
        &hep_combine::quiet,
    )
    .unwrap();
    assert_eq!(
        std_fit.model_averaging_method(),
        ModelAveragingMethod::PenalizedProfile
    );
    assert_eq!(std_fit.penalized_weights(), std_fit.bma_weights.as_slice());
    assert!((std_fit.penalized_free_energy() - std_fit.bma_free_energy()).abs() < 1e-12);

    let lap_phys = model_average_discrete(
        &dm_phys,
        &[],
        ModelAveragingMethod::LaplaceEvidence,
        &LaplacePriorSpec::default(),
        &ParametricFitOptions::default(),
        &hep_combine::quiet,
    )
    .unwrap();
    assert!(lap_phys.bma_poi_estimate.is_finite());
    assert!(lap_phys.bma_within_variance > 0.0);
    assert!(lap_phys.bma_between_variance >= 0.0);
    assert!(
        (lap_phys.bma_total_variance
            - (lap_phys.bma_within_variance + lap_phys.bma_between_variance))
            .abs()
            < 1e-12
    );
    assert!((lap_phys.bma_poi_err - lap_phys.bma_total_variance.sqrt()).abs() < 1e-12);
    assert!(lap_phys.to_json()["method"] == "laplace_evidence");

    // Transparent prior guard (`PAR-07`): unbounded free parameter without override returns Err!
    let mut dm_unbounded = dm_tight.clone();
    dm_unbounded.base.bounds[1] = (f64::NEG_INFINITY, f64::INFINITY);
    assert!(
        model_average_discrete(
            &dm_unbounded,
            &fixed_r,
            ModelAveragingMethod::LaplaceEvidence,
            &LaplacePriorSpec::default(),
            &fit_opts,
            &hep_combine::quiet,
        )
        .is_err(),
        "unbounded free parameter without explicit prior must fail rather than hide a prior"
    );
    // Supplying an explicit Gaussian prior resolves the unbounded parameter cleanly!
    let explicit_prior = LaplacePriorSpec::default().with_param_prior(
        "a0",
        ParameterPrior::Gaussian {
            mean: 0.0,
            sigma: 2.0,
        },
    );
    assert!(model_average_discrete(
        &dm_unbounded,
        &fixed_r,
        ModelAveragingMethod::LaplaceEvidence,
        &explicit_prior,
        &fit_opts,
        &hep_combine::quiet,
    )
    .is_ok());
}

/// Build a 3-category × 3-candidate (`27` combos) `DiscreteModel` for Branch-and-Bound auditing.
fn build_3cat_3pdf_bnb_model() -> DiscreteModel {
    let mut rng = Rng::new(202633);
    let (lo, hi) = (105.0_f64, 160.0_f64);
    let mut base = ParametricModel::new();
    let r_idx = base.add_poi("r", 1.0, (-5.0, 10.0)).unwrap();
    let lumi_idx = base.add_param("lumi", 0.0, (-5.0, 5.0)).unwrap();
    base.add_gaussian_constraint(lumi_idx, 0.0, 1.0).unwrap();

    let mut slots = Vec::new();
    for cat in 0..3usize {
        let mut ev = Vec::with_capacity(280);
        // Signal events
        for _ in 0..25 {
            loop {
                let x = rng.normal(125.0, 1.8);
                if (lo..=hi).contains(&x) {
                    ev.push(x);
                    break;
                }
            }
        }
        // Background shape differs by category: cat 0 & 2 steep exp, cat 1 humped Bernstein-like!
        if cat == 1 {
            // Hump around 132 GeV so Bernstein(2) strongly outperforms Exponential & PowerLaw!
            for _ in 0..255 {
                loop {
                    let x = rng.normal(132.0, 11.0);
                    if (lo..=hi).contains(&x) {
                        ev.push(x);
                        break;
                    }
                }
            }
        } else {
            let lam = if cat == 0 { -0.055 } else { -0.042 };
            let e_lo = (lam * lo).exp();
            let e_hi = (lam * hi).exp();
            for _ in 0..255 {
                let u = rng.uniform();
                ev.push((e_lo + u * (e_hi - e_lo)).ln() / lam);
            }
        }

        let nbkg_idx = base
            .add_param(format!("nbkg_c{cat}"), 255.0, (10.0, 3000.0))
            .unwrap();
        let lam_idx = base
            .add_param(format!("lam_c{cat}"), -0.04, (-0.4, -0.001))
            .unwrap();
        let c0_idx = base.add_constant_param(format!("c0_c{cat}"), 1.0).unwrap();
        let c1_idx = base
            .add_param(format!("c1_c{cat}"), 0.6, (0.001, 20.0))
            .unwrap();
        let c2_idx = base
            .add_param(format!("c2_c{cat}"), 0.2, (0.001, 20.0))
            .unwrap();
        let alpha_idx = base
            .add_param(format!("alpha_c{cat}"), -4.0, (-15.0, -0.1))
            .unwrap();

        let sig_pdf = Pdf::Gaussian(Gaussian {
            obs_idx: 0,
            mean: ParamRef::Const(125.0),
            sigma: ParamRef::Const(1.8),
        });
        let bkg_exp = Pdf::Exponential(Exponential {
            obs_idx: 0,
            lambda: ParamRef::Param(lam_idx),
        });
        let bkg_bern2 = Pdf::Bernstein(Bernstein {
            obs_idx: 0,
            x_min: lo,
            x_max: hi,
            coeffs: vec![
                ParamRef::Param(c0_idx),
                ParamRef::Param(c1_idx),
                ParamRef::Param(c2_idx),
            ],
            squared_coeffs: false,
        });
        let bkg_pow = Pdf::PowerLaw(PowerLaw {
            obs_idx: 0,
            alpha: ParamRef::Param(alpha_idx),
        });

        let sig_yield =
            ParamRef::from_expr_str("25.0 * @0 * exp(0.03 * @1)", vec![r_idx, lumi_idx]).unwrap();
        let ds = UnbinnedDataset::from_1d(format!("mgg_c{cat}"), ev).unwrap();

        base.add_channel(ParametricChannel::Unbinned {
            name: format!("cat{cat}"),
            observables: vec![format!("mgg_c{cat}")],
            domain: vec![(lo, hi)],
            components: vec![
                ParamComponent {
                    name: "sig".into(),
                    pdf: sig_pdf,
                    yield_ref: sig_yield,
                    is_signal: true,
                },
                ParamComponent {
                    name: "bkg".into(),
                    pdf: bkg_exp.clone(),
                    yield_ref: ParamRef::Param(nbkg_idx),
                    is_signal: false,
                },
            ],
            data: ds,
            masked: false,
            extended: true,
        })
        .unwrap();

        slots.push(DiscreteSlot::new(
            format!("pdfindex_c{cat}"),
            cat,
            1,
            vec![
                DiscreteCandidate::new("exp", bkg_exp),
                DiscreteCandidate::new("bern2", bkg_bern2),
                DiscreteCandidate::new("pow", bkg_pow),
            ],
        ));
    }

    DiscreteModel::new(base, slots).unwrap()
}

#[test]
fn bnb_pruned_leaf_audit_certifies_zero_false_prunes_and_matches_exhaustive() {
    let model = build_3cat_3pdf_bnb_model();
    assert_eq!(model.total_combinations(), 27);

    let exh = fit_discrete(
        &model,
        &[],
        EnvelopeStrategy::Exhaustive,
        &hep_combine::quiet,
    )
    .unwrap();

    let audited = fit_discrete_bnb_audited(
        &model,
        &[],
        None,
        &DiscreteFitOptions::default()
            .with_strategy(EnvelopeStrategy::BranchAndBound)
            .with_audit_pruned_leaves(true),
        &hep_combine::quiet,
    )
    .unwrap();

    let a = &audited.audit;
    eprintln!(
        "[BnB Pruned-Leaf Audit] total={} evaluated={} pruned={} audited={} false_prunes={} bound_viols={} min_gap={:.4} worst_slack={:.4e} worst_winner_gap={:.4} certified={}",
        a.total_leaves,
        a.evaluated_leaves,
        a.pruned_leaves,
        a.audited_pruned_leaves,
        a.false_prune_count,
        a.bound_violation_count,
        a.min_prune_gap,
        a.worst_bound_slack,
        a.worst_winner_gap,
        a.certified
    );

    assert_eq!(a.total_leaves, 27);
    assert!(!a.fell_back_to_exhaustive);
    assert!(
        a.pruned_leaves > 0,
        "expected BranchAndBound to prune > 0 leaves, got 0"
    );
    assert_eq!(a.evaluated_leaves + a.pruned_leaves, a.total_leaves);
    assert_eq!(a.audited_pruned_leaves, a.pruned_leaves);
    assert_eq!(a.false_prune_count, 0);
    assert_eq!(a.bound_violation_count, 0);
    assert!(a.min_prune_gap > 0.0 && a.min_prune_gap.is_finite());
    assert!(a.worst_bound_slack.is_finite() && a.worst_bound_slack >= -1e-4);
    assert!(a.worst_winner_gap.is_finite() && a.worst_winner_gap > 0.0);
    assert!(a.certified);

    // Exact match with Exhaustive!
    assert_eq!(audited.fit.best_combo, exh.best_combo);
    assert!(
        (audited.fit.penalized_nll - exh.penalized_nll).abs() < 1e-6,
        "BnB pen_nll ({:.8}) vs Exhaustive ({:.8})",
        audited.fit.penalized_nll,
        exh.penalized_nll
    );
    assert!((audited.fit.best_fit.point[0] - exh.best_fit.point[0]).abs() < 1e-5);

    // Also verify deterministic sampled audit (`max_audit_leaves = Some(5)`) and JSON output!
    let sampled = fit_discrete_bnb_audited(
        &model,
        &[],
        None,
        &DiscreteFitOptions::default()
            .with_strategy(EnvelopeStrategy::BranchAndBound)
            .with_audit_pruned_leaves(true)
            .with_max_audit_leaves(Some(5)),
        &hep_combine::quiet,
    )
    .unwrap();
    assert_eq!(sampled.audit.pruned_leaves, a.pruned_leaves);
    assert_eq!(sampled.audit.audited_pruned_leaves, 5.min(a.pruned_leaves));
    assert_eq!(sampled.audit.false_prune_count, 0);
    assert_eq!(
        sampled.audit.certified,
        sampled.audit.audited_pruned_leaves == sampled.audit.pruned_leaves
    );

    let j = a.to_json();
    assert_eq!(j["total_leaves"], 27);
    assert_eq!(j["false_prune_count"], 0);
    assert_eq!(j["certified"], true);
}
