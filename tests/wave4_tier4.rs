//! Wave 4 (`v1.0.0`) Tier 4 Statistical Methods & Live-Combine Oracle Certification Suite
//! (`G4.01`, `G4.02`, `G4.03`, `G4.04`, `G3.07`, `REV-STAT-16`).
//!
//! All CMS Combine reference values below were obtained directly from live CMS Combine `v10.3.1`
//! (`CMSSW_14_1_0_pre4` / ROOT `6.30.07`) and embedded as offline deterministic assertions so CI
//! executes with zero Docker/ROOT dependencies.
#![forbid(unsafe_code)]

use hep_combine::bayesian::{
    bayesian_simple, bayesian_toy_mc, jeffreys_fisher_info, markov_chain_mc, BayesianOptions,
    IntervalKind, McmcOptions, PriorKind, ProposalKind,
};
use hep_combine::ccc::{channel_compatibility_check, CccOptions};
use hep_combine::datacard;
use hep_combine::exotic_pdfs::{
    attach_linear_yield_scaling, evaluate_with_exotics, fit_with_exotics, linear_yield_scale,
    ExoticConstraint, SemanticRtdConfig,
};
use hep_combine::fit::Rng;
use hep_combine::formula;
use hep_combine::gof_extra::{
    ad_statistic, ks_statistic, run_gof_extra, GofAlgorithm, GofExtraOptions,
};
use hep_combine::model::YieldScale;
use hep_combine::toys::ToyMode;
use hep_combine::{quiet, Model};
use statrs::distribution::{ContinuousCDF, Gamma};

fn build_model(card_text: &str) -> (datacard::Datacard, Model) {
    let card = datacard::parse("inline.txt", card_text).expect("valid test datacard");
    let model = Model::new(&card, None).expect("valid test model");
    (card, model)
}

// ===========================================================================
// 1. Bayesian Inference (BayesianSimple, BayesianToyMC, MarkovChainMC + HMC)
// ===========================================================================

const CARD_0NUIS: &str = "\
imax 1
jmax 1
kmax 0
bin          ch1
observation  3
bin          ch1   ch1
process      sig   bkg
process      0     1
rate         2.0   1.5
";

const CARD_1NUIS: &str = "\
imax 1
jmax 1
kmax 1
bin          ch1
observation  12
bin          ch1   ch1
process      sig   bkg
process      0     1
rate         5.0   8.0
lumi  lnN    1.15  1.15
";

const CARD_2NUIS: &str = "\
imax 1
jmax 1
kmax 2
bin          ch1
observation  15
bin          ch1   ch1
process      sig   bkg
process      0     1
rate         4.0   10.0
lumi      lnN  1.10  1.10
bkg_norm  lnN  -     1.20
";

const CARD_3NUIS: &str = "\
imax 2
jmax 1
kmax 3
bin          ch1   ch2
observation  14    18
bin          ch1   ch1   ch2   ch2
process      sig   bkg   sig   bkg
process      0     1     0     1
rate         4.0   8.0   5.0   11.0
lumi      lnN  1.10  1.10  1.10  1.10
bkg1      lnN  -     1.15  -     -
bkg2      lnN  -     -     -     1.15
";

#[test]
fn bayesian_simple_0nuis_exact_poisson_gamma_and_combine_oracle() {
    let (_, model) = build_model(CARD_0NUIS);

    // Exact analytic Poisson-Gamma posterior for n = 3, s = 2.0, b = 1.5 on r in [0, 20]:
    // mu = 2*r + 1.5 ~ Gamma(shape = n + 1 = 4, rate = 1) truncated to [1.5, 41.5].
    let gamma4 = Gamma::new(4.0, 1.0).expect("valid Gamma(4,1)");
    let cdf_lo = gamma4.cdf(1.5);
    let cdf_hi = gamma4.cdf(41.5);
    let analytic_upper = |cl: f64| -> f64 {
        let target = cdf_lo + cl * (cdf_hi - cdf_lo);
        (gamma4.inverse_cdf(target) - 1.5) / 2.0
    };

    // 95% CL upper limit: live Combine v10.3.1 `-M BayesianSimple`: 3.17756
    let opts95 = BayesianOptions {
        cl: 0.95,
        r_min: 0.0,
        r_max: 20.0,
        prior: PriorKind::Flat,
        interval: IntervalKind::UpperLimit,
        ..BayesianOptions::default()
    };
    let res95 = bayesian_simple(&model, &opts95, &quiet).expect("bayesian_simple 95%");
    let exact95 = analytic_upper(0.95);
    assert!(
        (res95.upper - exact95).abs() < 1e-6,
        "95% limit {} vs exact Poisson-Gamma {}",
        res95.upper,
        exact95
    );
    assert!(
        (res95.upper - 3.17756).abs() < 1e-4,
        "95% limit {} vs live Combine oracle 3.17756",
        res95.upper
    );
    assert_eq!(res95.lower, 0.0);
    assert_eq!(res95.limit_err, 0.0);

    // Exact truncated Gamma(4, 1) mean: E[mu | mu in [1.5, 41.5]] = 4 * (F_5(41.5)-F_5(1.5)) / (F_4(41.5)-F_4(1.5))
    let gamma5 = Gamma::new(5.0, 1.0).expect("valid Gamma(5,1)");
    let exact_mu_mean = 4.0 * (gamma5.cdf(41.5) - gamma5.cdf(1.5)) / (cdf_hi - cdf_lo);
    let exact_r_mean = (exact_mu_mean - 1.5) / 2.0;
    assert!(
        (res95.posterior_mean - exact_r_mean).abs() < 1e-5,
        "posterior mean {} vs exact {}",
        res95.posterior_mean,
        exact_r_mean
    );

    // 90% CL upper limit: live Combine v10.3.1 `-M BayesianSimple`: 2.64463
    let opts90 = BayesianOptions {
        cl: 0.90,
        ..opts95.clone()
    };
    let res90 = bayesian_simple(&model, &opts90, &quiet).expect("bayesian_simple 90%");
    assert!(
        (res90.upper - 2.64463).abs() < 1e-4,
        "90% limit {} vs live Combine oracle 2.64463",
        res90.upper
    );

    // Central vs ShortestHpd interval: HPD must be strictly shorter than Central on skewed Gamma
    // AND equal-density at interior endpoints (or anchored at r_min = 0).
    let res_central = bayesian_simple(
        &model,
        &BayesianOptions {
            cl: 0.68,
            interval: IntervalKind::Central,
            ..opts95.clone()
        },
        &quiet,
    )
    .expect("central interval");
    let res_hpd = bayesian_simple(
        &model,
        &BayesianOptions {
            cl: 0.68,
            interval: IntervalKind::ShortestHpd,
            ..opts95.clone()
        },
        &quiet,
    )
    .expect("HPD interval");
    let w_central = res_central.upper - res_central.lower;
    let w_hpd = res_hpd.upper - res_hpd.lower;
    assert!(
        w_hpd < w_central,
        "ShortestHpd width {w_hpd} should be strictly < Central width {w_central}"
    );
    assert!(res_hpd.lower >= 0.0 && res_hpd.upper <= 20.0);

    // LogUniform & Gaussian priors run cleanly and shift the posterior in the expected direction.
    let res_log = bayesian_simple(
        &model,
        &BayesianOptions {
            r_min: 0.05,
            r_max: 20.0,
            prior: PriorKind::LogUniform,
            ..opts95.clone()
        },
        &quiet,
    )
    .expect("LogUniform prior");
    assert!(
        res_log.upper < res95.upper,
        "1/r LogUniform prior ({}) should pull upper limit below Flat ({})",
        res_log.upper,
        res95.upper
    );

    let res_gauss = bayesian_simple(
        &model,
        &BayesianOptions {
            prior: PriorKind::Gaussian {
                mean: 1.0,
                sigma: 0.5,
            },
            ..opts95
        },
        &quiet,
    )
    .expect("Gaussian prior");
    assert!(
        (res_gauss.posterior_mean - 1.0).abs() < 0.35,
        "tight N(1, 0.5) prior should pull posterior mean near 1.0, got {}",
        res_gauss.posterior_mean
    );
    assert!(res_gauss.to_json().get("posterior_mean").is_some());
}

#[test]
fn bayesian_jeffreys_prior_exact_reparameterization_invariance() {
    // REV-STAT-16 verification: 1D Fisher Jeffreys prior pi(mu) ~ sqrt(I(mu)) is invariant under
    // the nonlinear reparameterization r = g^2 (cross section vs coupling), whereas Flat prior is not!
    let (_, model_r) = build_model(CARD_0NUIS);

    // Check exact Fisher info I(r) = s^2 / (s*r + b) = 4 / (2*r + 1.5).
    for &r in &[0.2, 1.0, 3.5] {
        let info = jeffreys_fisher_info(&model_r, r);
        let exact = 4.0 / (2.0 * r + 1.5);
        assert!(
            (info - exact).abs() / exact < 1e-6,
            "I({r}) = {info} vs exact {exact}"
        );
    }

    // Build reparameterized model with POI g where yield_sig = s * g^2 (so r = g^2 in [0, 20] <=> g in [0, sqrt(20)]).
    let mut model_g = model_r.clone();
    let r_idx = model_g.primary_poi();
    let g_idx = model_g
        .add_parameter("g", 1.0, (0.0, 20.0_f64.sqrt()))
        .expect("add g");
    let expr = formula::parse("@0 * @0").expect("g^2 expr");
    let ye_idx = model_g
        .add_yield_expr("g_sq", expr, vec![g_idx])
        .expect("add yield expr");
    model_g.structure_mut().cell_yield_scale[0] = YieldScale::Expr(ye_idx);
    model_g.constant.push(r_idx);
    model_g.redefine_pois(vec![g_idx]).expect("redefine POI g");

    let res_r_jeff = bayesian_simple(
        &model_r,
        &BayesianOptions {
            cl: 0.95,
            r_min: 0.0,
            r_max: 20.0,
            prior: PriorKind::Jeffreys,
            interval: IntervalKind::UpperLimit,
            ..BayesianOptions::default()
        },
        &quiet,
    )
    .expect("Jeffreys on r");

    let res_g_jeff = bayesian_simple(
        &model_g,
        &BayesianOptions {
            cl: 0.95,
            r_min: 0.0,
            r_max: 20.0_f64.sqrt(),
            prior: PriorKind::Jeffreys,
            interval: IntervalKind::UpperLimit,
            ..BayesianOptions::default()
        },
        &quiet,
    )
    .expect("Jeffreys on g = sqrt(r)");

    let g_up_sq = res_g_jeff.upper * res_g_jeff.upper;
    let rel_diff = (g_up_sq - res_r_jeff.upper).abs() / res_r_jeff.upper;
    assert!(
        rel_diff < 2e-3,
        "Jeffreys prior must be invariant under r = g^2: r_up = {}, g_up^2 = {} (rel diff = {rel_diff})",
        res_r_jeff.upper,
        g_up_sq
    );

    // Contrast: Flat prior is NOT reparameterization-invariant (differs by > 5%).
    let res_r_flat = bayesian_simple(
        &model_r,
        &BayesianOptions {
            cl: 0.95,
            r_min: 0.0,
            r_max: 20.0,
            prior: PriorKind::Flat,
            ..BayesianOptions::default()
        },
        &quiet,
    )
    .expect("Flat on r");
    let res_g_flat = bayesian_simple(
        &model_g,
        &BayesianOptions {
            cl: 0.95,
            r_min: 0.0,
            r_max: 20.0_f64.sqrt(),
            prior: PriorKind::Flat,
            ..BayesianOptions::default()
        },
        &quiet,
    )
    .expect("Flat on g");
    let flat_diff =
        (res_g_flat.upper * res_g_flat.upper - res_r_flat.upper).abs() / res_r_flat.upper;
    assert!(
        flat_diff > 0.05,
        "Flat prior should be reparameterization-dependent, got rel diff {flat_diff}"
    );
}

#[test]
fn bayesian_1nuis_2nuis_3nuis_and_toymc_combine_oracles() {
    // 1-nuisance card: live Combine v10.3.1 `-M BayesianSimple`: 2.64869
    let (card1, model1_raw) = build_model(CARD_1NUIS);
    let model1 = model1_raw.with_combine_ranges(&card1);

    let opts = BayesianOptions {
        cl: 0.95,
        r_min: 0.0,
        r_max: 20.0,
        prior: PriorKind::Flat,
        interval: IntervalKind::UpperLimit,
        n_toys: 6000,
        n_tries: 10,
        seed: 2026,
        ..BayesianOptions::default()
    };

    let res1 = bayesian_simple(&model1, &opts, &quiet).expect("BayesianSimple 1-nuis");
    assert!(
        (res1.upper - 2.64869).abs() < 2e-3,
        "1-nuis BayesianSimple {} vs live Combine oracle 2.64869",
        res1.upper
    );

    let res1_mc = bayesian_toy_mc(&model1, &opts, &quiet).expect("BayesianToyMC 1-nuis");
    assert!(
        (res1_mc.upper - res1.upper).abs() < 0.03,
        "BayesianToyMC {} vs exact BayesianSimple {}",
        res1_mc.upper,
        res1.upper
    );
    assert!(
        res1_mc.limit_err > 0.0 && res1_mc.limit_err < 0.05,
        "expected finite positive MC uncertainty, got {}",
        res1_mc.limit_err
    );

    // 2-nuisance card: live Combine v10.3.1 `-M BayesianSimple`: 3.65792
    let (card2, model2_raw) = build_model(CARD_2NUIS);
    let model2 = model2_raw.with_combine_ranges(&card2);
    let res2 = bayesian_simple(&model2, &opts, &quiet).expect("BayesianSimple 2-nuis");
    assert!(
        (res2.upper - 3.65792).abs() < 5e-3,
        "2-nuis BayesianSimple {} vs live Combine oracle 3.65792",
        res2.upper
    );

    // 3-nuisance card: BayesianSimple supports up to 3 nuisances and agrees with BayesianToyMC.
    let (card3, model3_raw) = build_model(CARD_3NUIS);
    let model3 = model3_raw.with_combine_ranges(&card3);
    let res3 = bayesian_simple(
        &model3,
        &BayesianOptions {
            n_grid: 80,
            tolerance: 1e-4,
            ..opts.clone()
        },
        &quiet,
    )
    .expect("BayesianSimple 3-nuis");
    let res3_mc = bayesian_toy_mc(&model3, &opts, &quiet).expect("BayesianToyMC 3-nuis");
    assert!(
        (res3.upper - res3_mc.upper).abs() < 0.05,
        "3-nuis BayesianSimple {} vs BayesianToyMC {}",
        res3.upper,
        res3_mc.upper
    );

    // Dimension guard: exceeding max_nuis_dim returns a clear Err.
    let err = bayesian_simple(
        &model3,
        &BayesianOptions {
            max_nuis_dim: 2,
            ..opts
        },
        &quiet,
    );
    assert!(
        err.is_err(),
        "expected error when free nuisances exceed max_nuis_dim"
    );
}

#[test]
fn bayesian_mcmc_mh_and_preconditioned_hmc_agreement_and_diagnostics() {
    let (card1, model1_raw) = build_model(CARD_1NUIS);
    let model1 = model1_raw.with_combine_ranges(&card1);

    // Exact quadrature oracle on card_1nuis (Combine BayesianSimple: 2.64869)
    let exact = bayesian_simple(
        &model1,
        &BayesianOptions {
            cl: 0.95,
            r_min: 0.0,
            r_max: 20.0,
            prior: PriorKind::Flat,
            interval: IntervalKind::UpperLimit,
            ..BayesianOptions::default()
        },
        &quiet,
    )
    .expect("exact oracle");

    // 1. Covariance-tuned Metropolis-Hastings
    let mh = markov_chain_mc(
        &model1,
        &McmcOptions {
            cl: 0.95,
            r_min: 0.0,
            r_max: 20.0,
            prior: PriorKind::Flat,
            interval: IntervalKind::UpperLimit,
            proposal: ProposalKind::MetropolisHastings,
            n_chains: 4,
            n_samples: 5000,
            burn_in: 1000,
            seed: 42,
            ..McmcOptions::default()
        },
        &quiet,
    )
    .expect("MH MCMC");

    // 2. Hessian-preconditioned HMC
    let hmc = markov_chain_mc(
        &model1,
        &McmcOptions {
            cl: 0.95,
            r_min: 0.0,
            r_max: 20.0,
            prior: PriorKind::Flat,
            interval: IntervalKind::UpperLimit,
            proposal: ProposalKind::PreconditionedHmc,
            n_chains: 4,
            n_samples: 5000,
            burn_in: 800,
            seed: 42,
            hmc_leapfrog_steps: 10,
            ..McmcOptions::default()
        },
        &quiet,
    )
    .expect("Preconditioned HMC");

    // Both MH and HMC agree with exact BayesianSimple posterior mean and 95% upper limit!
    assert!(
        (mh.upper - exact.upper).abs() / exact.upper < 0.035,
        "MH 95% limit {} vs exact {}",
        mh.upper,
        exact.upper
    );
    assert!(
        (mh.posterior_mean - exact.posterior_mean).abs() / exact.posterior_mean < 0.03,
        "MH mean {} vs exact {}",
        mh.posterior_mean,
        exact.posterior_mean
    );
    assert!(
        (hmc.upper - exact.upper).abs() / exact.upper < 0.03,
        "HMC 95% limit {} vs exact {}",
        hmc.upper,
        exact.upper
    );
    assert!(
        (hmc.posterior_mean - exact.posterior_mean).abs() / exact.posterior_mean < 0.03,
        "HMC mean {} vs exact {}",
        hmc.posterior_mean,
        exact.posterior_mean
    );
    assert!(
        (mh.upper - hmc.upper).abs() / exact.upper < 0.035,
        "MH {} vs HMC {}",
        mh.upper,
        hmc.upper
    );

    // Publication-grade convergence diagnostics on both
    assert!(
        mh.max_split_rhat < 1.05,
        "MH split-Rhat = {}",
        mh.max_split_rhat
    );
    assert!(
        hmc.max_split_rhat < 1.02,
        "HMC split-Rhat = {}",
        hmc.max_split_rhat
    );
    assert!(mh.ess > 500.0, "MH ESS = {}", mh.ess);
    assert!(hmc.ess > 2000.0, "HMC ESS = {}", hmc.ess);
    assert_eq!(hmc.n_divergences, 0, "expected 0 HMC divergences");
    assert!(
        hmc.acceptance_rate > 0.45 && hmc.acceptance_rate < 0.95,
        "HMC acceptance rate = {}",
        hmc.acceptance_rate
    );

    // debug_chains_json() replacement for debugChains.py
    let dbg = hmc.debug_chains_json();
    assert_eq!(dbg["proposal"], "preconditioned_hmc");
    assert_eq!(dbg["n_chains"], 4);
    assert_eq!(dbg["chains"].as_array().map(|a| a.len()), Some(4));
    assert_eq!(dbg["parameters"].as_array().map(|a| a.len()), Some(2));

    // Higher-dimensional 12-nuisance correlated card: Preconditioned HMC mixes cleanly!
    let mut big_card = String::from(
        "imax 4\njmax 1\nkmax 12\n\
         bin          b1   b2   b3   b4\n\
         observation  25   30   18   22\n\
         bin          b1   b1   b2   b2   b3   b3   b4   b4\n\
         process      sig  bkg  sig  bkg  sig  bkg  sig  bkg\n\
         process      0    1    0    1    0    1    0    1\n\
         rate         6.0  18.0 7.0  22.0 5.0  14.0 6.0  16.0\n",
    );
    for k in 0..12 {
        let k1 = 1.0 + 0.02 * ((k % 4) + 1) as f64;
        let k2 = 1.0 + 0.015 * (((k + 1) % 4) + 1) as f64;
        big_card.push_str(&format!(
            "syst_{k:02} lnN {k1:.3} {k2:.3} {k2:.3} {k1:.3} {k1:.3} {k2:.3} {k2:.3} {k1:.3}\n"
        ));
    }
    let (_, big_model) = build_model(&big_card);
    let big_hmc = markov_chain_mc(
        &big_model,
        &McmcOptions {
            cl: 0.95,
            r_min: 0.0,
            r_max: 10.0,
            prior: PriorKind::Jeffreys,
            interval: IntervalKind::ShortestHpd,
            proposal: ProposalKind::PreconditionedHmc,
            n_chains: 4,
            n_samples: 1500,
            burn_in: 400,
            seed: 777,
            hmc_leapfrog_steps: 8,
            ..McmcOptions::default()
        },
        &quiet,
    )
    .expect("12-nuisance Preconditioned HMC");
    assert!(
        big_hmc.max_split_rhat < 1.05,
        "12-nuis HMC max split-Rhat = {}",
        big_hmc.max_split_rhat
    );
    assert!(big_hmc.ess > 400.0, "12-nuis HMC POI ESS = {}", big_hmc.ess);
    assert_eq!(big_hmc.n_divergences, 0);
}

// ===========================================================================
// 2. Non-Saturated KS & AD Goodness-of-Fit (src/gof_extra.rs)
// ===========================================================================

fn make_5bin_shape_model(obs: [f64; 5], bkg: [f64; 5], sig: [f64; 5]) -> Model {
    let card_txt = format!(
        "imax 5\njmax 1\nkmax 1\n\
         bin          b0  b1  b2  b3  b4\n\
         observation  {}  {}  {}  {}  {}\n\
         bin          b0  b0  b1  b1  b2  b2  b3  b3  b4  b4\n\
         process      sig bkg sig bkg sig bkg sig bkg sig bkg\n\
         process      0   1   0   1   0   1   0   1   0   1\n\
         rate         {}  {}  {}  {}  {}  {}  {}  {}  {}  {}\n\
         norm lnN     1.05 1.05 1.05 1.05 1.05 1.05 1.05 1.05 1.05 1.05\n",
        obs[0],
        obs[1],
        obs[2],
        obs[3],
        obs[4],
        sig[0],
        bkg[0],
        sig[1],
        bkg[1],
        sig[2],
        bkg[2],
        sig[3],
        bkg[3],
        sig[4],
        bkg[4]
    );
    let (_, mut model) = build_model(&card_txt);
    // Group all 5 bins into a single histogram channel `sr_hist` (matching shapes::expand).
    model.structure_mut().channel_of = vec!["sr_hist".to_string(); 5];
    model
}

#[test]
fn gof_extra_exact_analytic_ks_and_ad_with_zero_count_bin() {
    // 5-bin histogram including an exact zero-count bin (bin 1 has obs = 0):
    // obs = [10, 0, 20, 15, 5] (N = 50), exp = [10, 10, 10, 10, 10] (E = 50) at r = 0, norm = 0.
    // F_obs = [0.2, 0.2, 0.6, 0.9, 1.0], F_exp = [0.2, 0.4, 0.6, 0.8, 1.0], dF = 0.2 each.
    // KS = max(|0|, |0.2|, |0|, |0.1|, |0|) = 0.2
    // AD = 50 * [ 0 + (0.04 / 0.24)*0.2 + 0 + (0.01 / 0.16)*0.2 + 0 ] = 5/3 + 5/8 = 55/24 = 2.2916666666666665
    let model = make_5bin_shape_model(
        [10.0, 0.0, 20.0, 15.0, 5.0],
        [10.0, 10.0, 10.0, 10.0, 10.0],
        [1.0, 1.0, 1.0, 1.0, 1.0],
    );
    let params = model.nominal(0.0);

    let ks = ks_statistic(&model, &params).expect("ks_statistic");
    let ad = ad_statistic(&model, &params).expect("ad_statistic");

    assert_eq!(ks.channels.len(), 1);
    assert!(
        (ks.combined - 0.2).abs() < 1e-12,
        "KS = {}, expected 0.2",
        ks.combined
    );
    assert_eq!(ks.channels[0].peak_bin, Some(1));
    assert!(!ks.channels[0].empty);

    let exact_ad = 55.0 / 24.0;
    assert!(
        (ad.combined - exact_ad).abs() < 1e-12,
        "AD = {}, expected {}",
        ad.combined,
        exact_ad
    );
    assert!((ad.max_channel - exact_ad).abs() < 1e-12);

    // Multi-channel bug-fix check: adding an all-zero empty channel must NOT poison combined total with -1!
    let mut two_ch = make_5bin_shape_model(
        [10.0, 0.0, 20.0, 15.0, 5.0],
        [10.0, 10.0, 10.0, 10.0, 10.0],
        [1.0, 1.0, 1.0, 1.0, 1.0],
    );
    // Split into chA (bins 0,2,3,4) and empty chB (bin 1 with obs=0).
    two_ch.structure_mut().channel_of = vec![
        "chA".into(),
        "chB_empty".into(),
        "chA".into(),
        "chA".into(),
        "chA".into(),
    ];
    let ks2 = ks_statistic(&two_ch, &params).expect("ks two-ch");
    let ad2 = ad_statistic(&two_ch, &params).expect("ad two-ch");
    let empty_ch = ks2
        .channels
        .iter()
        .find(|c| c.channel == "chB_empty")
        .expect("empty channel present");
    assert!(empty_ch.empty);
    assert_eq!(empty_ch.statistic, 0.0);
    assert!(ks2.combined >= 0.0 && ks2.combined.is_finite());
    assert!(ad2.combined >= 0.0 && ad2.combined.is_finite());
}

#[test]
fn gof_extra_well_specified_vs_severely_misspecified_pvalues() {
    // 1. Well-specified 5-bin shape: typical ~1-sigma Poisson fluctuation around [40, 60, 80, 50, 30]
    let well_model = make_5bin_shape_model(
        [48.0, 53.0, 87.0, 43.0, 29.0],
        [40.0, 60.0, 80.0, 50.0, 30.0],
        [5.0, 5.0, 5.0, 5.0, 5.0],
    );
    let opts = GofExtraOptions {
        n_toys: 300,
        seed: 101,
        toy_mode: ToyMode::Frequentist,
        fixed_r: Some(0.0),
        fit_toys: true,
        mass: 125.0,
        ..GofExtraOptions::default()
    };

    let ks_good = run_gof_extra(&well_model, GofAlgorithm::KolmogorovSmirnov, &opts, &quiet)
        .expect("KS good");
    let ad_good =
        run_gof_extra(&well_model, GofAlgorithm::AndersonDarling, &opts, &quiet).expect("AD good");

    let p_ks_good = ks_good.p_value.expect("KS p-value");
    let p_ad_good = ad_good.p_value.expect("AD p-value");
    assert!(
        (0.1..=0.9).contains(&p_ks_good),
        "well-specified KS p-value = {p_ks_good}, expected in [0.1, 0.9]"
    );
    assert!(
        (0.1..=0.9).contains(&p_ad_good),
        "well-specified AD p-value = {p_ad_good}, expected in [0.1, 0.9]"
    );
    assert!(ks_good.quantiles.is_some());
    assert!(ad_good.to_json().get("quantiles").is_some());
    let summary = ad_good.to_gof_summary();
    assert_eq!(summary.algo, "AD");
    assert_eq!(summary.toys.len(), 300);

    // 2. Severely misspecified shape (inverted slope vs model): both KS and AD must reject (p < 0.01)
    let bad_model = make_5bin_shape_model(
        [15.0, 25.0, 55.0, 85.0, 95.0],
        [90.0, 75.0, 50.0, 35.0, 25.0],
        [2.0, 2.0, 2.0, 2.0, 2.0],
    );
    let ks_bad =
        run_gof_extra(&bad_model, GofAlgorithm::KolmogorovSmirnov, &opts, &quiet).expect("KS bad");
    let ad_bad =
        run_gof_extra(&bad_model, GofAlgorithm::AndersonDarling, &opts, &quiet).expect("AD bad");

    let p_ks_bad = ks_bad.p_value.expect("KS bad p-value");
    let p_ad_bad = ad_bad.p_value.expect("AD bad p-value");
    assert!(
        p_ks_bad < 0.01,
        "severely misspecified KS p-value = {p_ks_bad}, expected < 0.01"
    );
    assert!(
        p_ad_bad < 0.01,
        "severely misspecified AD p-value = {p_ad_bad}, expected < 0.01"
    );
}

// ===========================================================================
// 3. ChannelCompatibilityCheck (src/ccc.rs) vs Live Combine v10.3.1 Oracle
// ===========================================================================

const CARD_CCC: &str = "\
imax 3
jmax 1
kmax 4
bin          ch1   ch2   ch3
observation  22    10    35
bin          ch1   ch1   ch2   ch2   ch3   ch3
process      sig   bkg   sig   bkg   sig   bkg
process      0     1     0     1     0     1
rate         10.0  10.0  8.0   12.0  12.0  15.0
lumi      lnN  1.10  1.10  1.10  1.10  1.10  1.10
bkg1      lnN  -     1.15  -     -     -     -
bkg2      lnN  -     -     -     1.15  -     -
bkg3      lnN  -     -     -     -     -     1.15
";

#[test]
fn ccc_matches_live_combine_oracle_default_fixed_and_grouped() {
    let (_, model) = build_model(CARD_CCC);

    // 1. Default per-channel split (rMin = -5, rMax = 5)
    // Live Combine v10.3.1 `-M ChannelCompatibilityCheck`:
    //   Nominal: r = 1.0102 (-0.3445/+0.3867)
    //   ch1:     r = 1.2000 (-0.4928/+0.5773)
    //   ch2:     r = -0.2500 (-0.4317/+0.5034)
    //   ch3:     r = 1.6667 (-0.5553/+0.6344)
    //   chi2 = 7.54057 (ndof = 2)
    let opts_default = CccOptions {
        groups: Vec::new(),
        r_min: -5.0,
        r_max: 5.0,
        fixed_signal_strength: None,
        tolerance: 1e-7,
        ..CccOptions::default()
    };
    let res = channel_compatibility_check(&model, &opts_default, &quiet).expect("CCC default");

    assert_eq!(res.ndof, 2);
    assert!(
        (res.chi2 - 7.54057).abs() < 1e-3,
        "CCC chi2 {} vs live Combine oracle 7.54057",
        res.chi2
    );
    assert!(
        (res.r_nominal - 1.0102).abs() < 1e-3,
        "CCC r_nominal {} vs 1.0102",
        res.r_nominal
    );
    assert!(
        (res.r_nominal_err_lo - 0.3445).abs() < 2e-3
            && (res.r_nominal_err_hi - 0.3867).abs() < 2e-3,
        "CCC nominal profile (-{}/+{}) vs (-0.3445/+0.3867)",
        res.r_nominal_err_lo,
        res.r_nominal_err_hi
    );
    assert_eq!(res.channels.len(), 3);

    let expected_ch = [
        ("ch1", 1.2000, 0.4928, 0.5773),
        ("ch2", -0.2500, 0.4317, 0.5034),
        ("ch3", 1.6667, 0.5553, 0.6344),
    ];
    for (name, r_exp, elo_exp, ehi_exp) in expected_ch {
        let c = res
            .channels
            .iter()
            .find(|c| c.group == name)
            .expect("channel present");
        assert!(
            (c.r_hat - r_exp).abs() < 1e-3,
            "channel {name}: r_hat {} vs oracle {r_exp}",
            c.r_hat
        );
        assert!(
            (c.err_lo - elo_exp).abs() < 3e-3 && (c.err_hi - ehi_exp).abs() < 3e-3,
            "channel {name}: profile (-{}/+{}) vs oracle (-{elo_exp}/+{ehi_exp})",
            c.err_lo,
            c.err_hi
        );
        assert!(c.sigma.is_finite() && c.sigma > 0.0);
    }

    // Exact chi2(ndof = 2) p-value: exp(-chi2 / 2)
    let exact_p = (-0.5 * res.chi2).exp();
    assert!((res.p_value - exact_p).abs() < 1e-12);
    let table = res.summary_table();
    assert!(table.contains("ChannelCompatibilityCheck") && table.contains("ch1"));
    assert!(res.to_json()["chi2"].as_f64().is_some());

    // 2. Fixed signal strength r = 1.0
    // Live Combine v10.3.1 `--fixedSignalStrength 1.0`: chi2 = 7.54136, ndof = 3
    let opts_fixed = CccOptions {
        fixed_signal_strength: Some(1.0),
        ..opts_default.clone()
    };
    let res_fixed = channel_compatibility_check(&model, &opts_fixed, &quiet).expect("CCC fixed");
    assert_eq!(res_fixed.ndof, 3);
    assert!(res_fixed.nominal_fixed);
    assert!(
        (res_fixed.chi2 - 7.54136).abs() < 1e-3,
        "CCC fixed chi2 {} vs live Combine oracle 7.54136",
        res_fixed.chi2
    );

    // 3. Explicit channel grouping via regex (`ch1` + `ch2` -> `grpA`, `ch3` solo)
    // Live Combine v10.3.1 `-g grpA`: grpA = 0.6407 (-0.3577/+0.4075), ch3 = 1.6921 (-0.5594/+0.6392), chi2 = 2.95609
    let opts_grp = CccOptions {
        groups: vec![("grpA".to_string(), "rgx{^ch[12]$}".to_string())],
        ..opts_default
    };
    let res_grp = channel_compatibility_check(&model, &opts_grp, &quiet).expect("CCC grouped");
    assert_eq!(res_grp.ndof, 1);
    assert_eq!(res_grp.channels.len(), 2);
    assert!(
        (res_grp.chi2 - 2.95609).abs() < 1e-3,
        "CCC grouped chi2 {} vs live Combine oracle 2.95609",
        res_grp.chi2
    );
    let grp_a = res_grp
        .channels
        .iter()
        .find(|c| c.group == "grpA")
        .expect("grpA present");
    let grp_3 = res_grp
        .channels
        .iter()
        .find(|c| c.group == "ch3")
        .expect("ch3 present");
    assert!((grp_a.r_hat - 0.6407).abs() < 1e-3);
    assert!((grp_3.r_hat - 1.6921).abs() < 1e-3);

    // Also test glob grouping (`grpA_*`) and a background-only CR channel.
    let card_with_cr = "\
imax 4
jmax 1
kmax 4
bin          grpA_1  grpA_2  ch3   cr_bkg
observation  22      10      35    50
bin          grpA_1  grpA_1  grpA_2  grpA_2  ch3   ch3   cr_bkg
process      sig     bkg     sig     bkg     sig   bkg   bkg
process      0       1       0       1       0     1     1
rate         10.0    10.0    8.0     12.0    12.0  15.0  48.0
lumi      lnN  1.10  1.10  1.10  1.10  1.10  1.10  1.10
bkg1      lnN  -     1.15  -     -     -     -     -
bkg2      lnN  -     -     -     1.15  -     -     -
bkg3      lnN  -     -     -     -     -     1.15  -
";
    let (_, model_cr) = build_model(card_with_cr);
    let res_cr = channel_compatibility_check(
        &model_cr,
        &CccOptions {
            groups: vec![("grpA".to_string(), "grpA_*".to_string())],
            r_min: -5.0,
            r_max: 5.0,
            fixed_signal_strength: None,
            tolerance: 1e-7,
            ..CccOptions::default()
        },
        &quiet,
    )
    .expect("CCC with CR");
    assert_eq!(res_cr.ndof, 1);
    assert_eq!(res_cr.background_only_channels, vec!["cr_bkg".to_string()]);
    assert!(res_cr.alternate_fit.converged);
}

// ===========================================================================
// 4. Exotic Constraint PDFs & Semantic --X-rtd Controls (src/exotic_pdfs.rs)
// ===========================================================================

#[test]
fn exotic_pdfs_analytic_gradients_normalization_and_sampler_closure() {
    let constraints: Vec<(ExoticConstraint, Vec<f64>, (f64, f64))> = vec![
        (
            ExoticConstraint::from_gmm_delta("gmm_sys", 0, 0.25).expect("gmM"),
            vec![0.4, 0.8, 1.0, 1.5, 2.2],
            (1e-6, 4.0),
        ),
        (
            ExoticConstraint::TruncatedGauss {
                name: "trg_sys".into(),
                param_idx: 0,
                mean: 0.3,
                sigma: 1.2,
                lo: -1.5,
                hi: 2.5,
            },
            vec![-1.2, -0.3, 0.3, 1.1, 2.2],
            (-1.5, 2.5),
        ),
        (
            ExoticConstraint::Uniform {
                name: "unif_sys".into(),
                param_idx: 0,
                lo: -2.0,
                hi: 3.0,
            },
            vec![-1.5, 0.0, 2.5],
            (-2.0, 3.0),
        ),
        (
            ExoticConstraint::FermiDirac {
                name: "dfd_sys".into(),
                param_idx: 0,
                center: 2.0,
                width: 0.4,
            },
            vec![0.2, 1.0, 2.0, 3.0, 5.0],
            (-8.0, 12.0),
        ),
        (
            ExoticConstraint::DoubleFermiDirac {
                name: "dfd2_sys".into(),
                param_idx: 0,
                lo: -1.5,
                hi: 2.5,
                width: 0.35,
            },
            vec![-3.0, -1.5, 0.5, 2.5, 4.0],
            (-10.0, 11.0),
        ),
    ];

    let eps = 1e-6;
    let mut rng = Rng::new(98765);
    let n_draws = 40_000usize;

    for (ex, test_pts, (int_lo, int_hi)) in &constraints {
        ex.validate().expect("valid constraint");

        // 1. Exact analytic gradient vs central finite differences (< 1e-6)
        for &x in test_pts {
            let (nll, grad) = ex.nll_and_grad(x);
            assert!(nll.is_finite(), "{}: non-finite NLL at {x}", ex.name());
            let (nll_p, _) = ex.nll_and_grad(x + eps);
            let (nll_m, _) = ex.nll_and_grad(x - eps);
            let fd = (nll_p - nll_m) / (2.0 * eps);
            let tol = 1e-6 * grad.abs().max(1.0);
            assert!(
                (grad - fd).abs() < tol,
                "{} at x={x}: analytic grad {grad} vs central FD {fd}",
                ex.name()
            );
        }

        // 2. Exact normalization integral == 1.0 (midpoint quadrature avoids jump-boundary bias)
        let n_steps = 6000usize;
        let h = (int_hi - int_lo) / n_steps as f64;
        let mut area = 0.0;
        for i in 0..n_steps {
            area += ex.pdf(int_lo + (i as f64 + 0.5) * h);
        }
        area *= h;
        assert!(
            (area - 1.0).abs() < 1e-4,
            "{}: PDF integral = {area}, expected 1.0",
            ex.name()
        );

        // 3. Exact sampler mean & variance closure
        let mut sum = 0.0;
        let mut sum2 = 0.0;
        for _ in 0..n_draws {
            let s = ex.sample(&mut rng);
            assert!(s.is_finite(), "{}: sample returned non-finite", ex.name());
            sum += s;
            sum2 += s * s;
        }
        let sample_mean = sum / n_draws as f64;
        let sample_var = sum2 / n_draws as f64 - sample_mean * sample_mean;
        let theo_mean = ex.theoretical_mean();
        let theo_var = ex.theoretical_variance();
        let mean_se = (theo_var / n_draws as f64).sqrt();
        assert!(
            (sample_mean - theo_mean).abs() < 5.0 * mean_se.max(1e-3),
            "{}: sample mean {sample_mean} vs theoretical {theo_mean} (se={mean_se})",
            ex.name()
        );
        assert!(
            (sample_var - theo_var).abs() / theo_var.max(1e-6) < 0.05,
            "{}: sample var {sample_var} vs theoretical {theo_var}",
            ex.name()
        );
    }
}

#[test]
fn exotic_pdfs_linear_yield_eval_and_fit_with_exotics() {
    let (scale, deriv) = linear_yield_scale(0.15, 2.0);
    assert!((scale - 1.30).abs() < 1e-12);
    assert!((deriv - 0.15).abs() < 1e-12);

    // Build a 1-bin counting card and attach a `trG` linear-yield background systematic + `dFD2` nuisance.
    let (_, mut model) = build_model(CARD_0NUIS);
    let p_trg = model
        .add_parameter("theta_trg", 0.0, (-3.0, 3.0))
        .expect("add theta_trg");
    let p_dfd2 = model
        .add_parameter("theta_dfd2", 0.0, (-5.0, 5.0))
        .expect("add theta_dfd2");
    // Scale background cell 1 by (1 + 0.2 * theta_trg) and signal cell 0 by (1 + 0.1 * theta_dfd2).
    attach_linear_yield_scaling(&mut model, "trg", p_trg, &[(1, 0.2)], true)
        .expect("attach trG linear scaling");
    attach_linear_yield_scaling(&mut model, "dfd2", p_dfd2, &[(0, 0.1)], false)
        .expect("attach dFD2 linear scaling");

    let exotics = vec![
        ExoticConstraint::TruncatedGauss {
            name: "theta_trg".into(),
            param_idx: p_trg,
            mean: 0.0,
            sigma: 1.0,
            lo: -3.0,
            hi: 3.0,
        },
        ExoticConstraint::DoubleFermiDirac {
            name: "theta_dfd2".into(),
            param_idx: p_dfd2,
            lo: -1.0,
            hi: 1.0,
            width: 0.25,
        },
    ];

    // Check full model + exotic gradient vs central FD across every parameter!
    let mut pt = model.initial.clone();
    pt[model.primary_poi()] = 1.25;
    pt[p_trg] = 0.4;
    pt[p_dfd2] = -0.35;
    let (_, grad) = evaluate_with_exotics(&model, &exotics, &pt).expect("eval with exotics");
    let eps = 1e-6;
    for k in 0..pt.len() {
        let mut p_up = pt.clone();
        let mut p_dn = pt.clone();
        p_up[k] += eps;
        p_dn[k] -= eps;
        let (f_up, _) = evaluate_with_exotics(&model, &exotics, &p_up).expect("up");
        let (f_dn, _) = evaluate_with_exotics(&model, &exotics, &p_dn).expect("dn");
        let fd = (f_up - f_dn) / (2.0 * eps);
        assert!(
            (grad[k] - fd).abs() < 1e-6 * grad[k].abs().max(1.0),
            "param {} ({}): analytic {} vs FD {}",
            k,
            model.names[k],
            grad[k],
            fd
        );
    }

    // Full ML fit with exotic constraints converges with EDM < 1e-6 and PD Hessian.
    let fit_res = fit_with_exotics(&model, &exotics, &[], &quiet).expect("fit with exotics");
    assert!(
        fit_res.converged,
        "fit_with_exotics did not converge: {}",
        fit_res.message
    );
    assert!(fit_res.edm < 1e-6);
    assert!(fit_res.nll.is_finite());
}

#[test]
fn semantic_rtd_config_flags_and_model_application() {
    let card_txt = "\
imax 1
jmax 1
kmax 2
bin          ch1
observation  12
bin          ch1   ch1
process      sig   bkg
process      0     1
rate         5.0   8.0
lumi   lnN   1.15  1.15
rp_bkg rateParam ch1 bkg 1.0 [0.5,1.5]
rp_bkg param 1.0 0.2 [0.5,1.5]
";
    let (card, base_model) = build_model(card_txt);
    let ranged = base_model.with_combine_ranges(&card);
    let lumi_idx = ranged.index("lumi").unwrap();
    let rp_idx = ranged.index("rp_bkg").unwrap();

    assert_eq!(ranged.bounds[lumi_idx], (-7.0, 7.0));
    assert_eq!(ranged.bounds[rp_idx], (0.5, 1.5));
    assert_eq!(ranged.bb_range, Some(7.0));

    // 1. OPTIMIZE_BOUNDS=0 keeps all bounds intact
    let cfg_keep = SemanticRtdConfig::parse_rtd_flags(&["OPTIMIZE_BOUNDS=0".to_string()])
        .expect("parse OPTIMIZE_BOUNDS=0");
    assert!(!cfg_keep.optimize_bounds);
    assert!(!cfg_keep.unbound_gaussians);
    let mut m_keep = ranged.clone();
    cfg_keep.apply_to_model(&mut m_keep);
    assert_eq!(m_keep.bounds[lumi_idx], (-7.0, 7.0));
    assert_eq!(m_keep.bounds[rp_idx], (0.5, 1.5));
    assert_eq!(m_keep.bb_range, Some(7.0));

    // 2. Default OPTIMIZE_BOUNDS=1 strips lnN optimizeBounds while keeping param bounds intact
    let cfg_opt = SemanticRtdConfig::parse_rtd_flags(&["OPTIMIZE_BOUNDS=1".to_string()])
        .expect("parse OPTIMIZE_BOUNDS=1");
    let mut m_opt = ranged.clone();
    cfg_opt.apply_to_model(&mut m_opt);
    assert_eq!(m_opt.bounds[lumi_idx], (f64::NEG_INFINITY, f64::INFINITY));
    assert_eq!(m_opt.bounds[rp_idx], (0.5, 1.5));
    assert_eq!(m_opt.bb_range, None);

    // 3. UNBOUND_GAUSSIANS=1 strips BOTH lnN AND param Gaussian bounds
    let cfg_unb = SemanticRtdConfig::parse_rtd_flags(&[
        "UNBOUND_GAUSSIANS=1".to_string(),
        "REMOVE_CONSTANT_ZERO_POINT=1".to_string(),
        "GENTLE_LEE=1".to_string(),
        "longName".to_string(),
    ])
    .expect("parse combined RTD flags");
    assert!(cfg_unb.unbound_gaussians);
    assert!(cfg_unb.remove_constant_zero_point);
    assert!(cfg_unb.gentle_lee);
    assert!(cfg_unb.long_name);
    let mut m_unb = ranged.clone();
    cfg_unb.apply_to_model(&mut m_unb);
    assert_eq!(m_unb.bounds[lumi_idx], (f64::NEG_INFINITY, f64::INFINITY));
    assert_eq!(m_unb.bounds[rp_idx], (f64::NEG_INFINITY, f64::INFINITY));
    assert_eq!(m_unb.bb_range, None);

    // 4. REMOVE_CONSTANT_ZERO_POINT=1 zeroes offset vs non-zero prefit offset when false
    assert_eq!(cfg_unb.nll_zero_point(&ranged), 0.0);
    assert!(cfg_keep.nll_zero_point(&ranged).abs() > 1.0);

    // 5. GENTLE_LEE=1 applies POSITIVE +25 penalty on negative-yield zero-obs bin (fixing Combine's -=25 bug!)
    let mut zero_obs_model = ranged.with_data(Some(vec![0.0]), None, None);
    let z_poi = zero_obs_model.primary_poi();
    zero_obs_model.bounds[z_poi] = (-10.0, 10.0);
    let neg_pt = zero_obs_model.nominal(-5.0); // expected = 5*(-5) + 8 = -17 <= 0
    assert_eq!(cfg_unb.gentle_lee_penalty(&zero_obs_model, &neg_pt), 25.0);
    assert_eq!(cfg_keep.gentle_lee_penalty(&zero_obs_model, &neg_pt), 0.0);

    // 6. longName formatting
    let tag_long = cfg_unb.format_output_tag("MultiDimFit", ".scan", 125.0, &[("r", "1.0")]);
    let tag_short = cfg_keep.format_output_tag("MultiDimFit", ".scan", 125.0, &[("r", "1.0")]);
    assert!(tag_long.contains(".r_1.0") && !tag_short.contains(".r_1.0"));
    assert!(cfg_unb.to_json()["unbound_gaussians"] == true);

    // Unknown flag returns clean error
    assert!(SemanticRtdConfig::parse_rtd_flags(&["BOGUS_RTD_FLAG=1".to_string()]).is_err());
}
