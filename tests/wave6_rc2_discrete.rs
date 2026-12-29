//! Wave 6A (`v2.0.0-rc2`) Discrete Profiling Hardening Regression Tests:
//!
//! - `REV-12` (`DISC-01`): `bias-study` symmetric POI bound widening around `mu_inj`, never
//!   dropping toys near a POI bound from coverage, keeping bound toys for pulls, and reporting
//!   `n_at_poi_bound` & `n_no_crossing`.
//! - `REV-27` (`DISC-09`): `BiasVerdict::Inconclusive` sets `passed = false`, three-valued
//!   `overall_verdict` (`Pass` / `Inconclusive` / `Fail`) on `BiasStudyResult`, JSON & table.
//! - `REV-13` (`DISC-02`, `DISC-03`, Q4): Box-integrated Laplace evidence matching quadrature at
//!   box bounds (0, 1, 3, 5σ + extreme 10σ asymptotic regime), weak extra parameter (`σ_post=14`
//!   on box width 10), correlated 2D boundary GHK, explicit Gaussian prior (`DISC-13`), physical
//!   upper bound `ln Z <= -NLL_min`, and rejecting flat/singular directions (`b1 + b2`).
//! - `REV-25` (`DISC-07`): Honest `ModelAveragingMethod::PenalizedProfile` (Combine `PVAL`
//!   `c = 0.5`: `0.622 / 0.378`) vs true `ModelAveragingMethod::Aic` (`c = 1.0`: `0.731 / 0.269`),
//!   and `DiscreteFitResult::{penalized_weights, penalized_free_energy, model_averaging_method}`.
//! - `REV-24` (`DISC-04`, `DISC-10`, `DISC-11`): Branch-and-Bound exact Gamma count-constraint
//!   analytic infimum in relaxations, all 7 adversarial structures matching Exhaustive, audited
//!   fallback guarantee, and truthful `certified` (`audited_pruned_leaves == pruned_leaves`).

use hep_combine::discrete::{
    fit_discrete, fit_discrete_bnb_audited, model_average_discrete, run_bias_study,
    BiasStudyConfig, BiasVerdict, DiscreteCandidate, DiscreteFitOptions, DiscreteModel,
    DiscreteSlot, EnvelopeStrategy, LaplacePriorSpec, ModelAveragingMethod, ParameterPrior,
};
use hep_combine::fit::Rng;
use hep_combine::parametric::{
    CountConstraint, MultiVarGaussianConstraint, ParamComponent, ParametricChannel,
    ParametricFitOptions, ParametricModel, UnbinnedDataset,
};
use hep_combine::pdfs::{Bernstein, Exponential, Gaussian, ParamRef, Pdf, PowerLaw, ProdPdf};

// ============================================================================
// Shared Builders (ported from lab/tests/disc_{bias,laplace,bnb}.rs)
// ============================================================================

fn build_exp_vs_pow_scaled(r_bounds: (f64, f64), sig_scale: f64) -> DiscreteModel {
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
    let r_idx = base.add_poi("r", 1.0, r_bounds).unwrap();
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
    let sig_yield = ParamRef::from_expr_str(&format!("{sig_scale:.1} * @0"), vec![r_idx]).unwrap();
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

// ============================================================================
// 1. REV-12 & REV-27: Bias-Study Bound Widening, Zero Dropped Coverage, 3-State Verdict
// ============================================================================

/// Port of `lab/tests/disc_bias.rs::bias_study_default_injection_with_r_min_zero`:
/// Combine's default `r in [0, 20]` with `--inject 0,1` must widen symmetrically around BOTH
/// `mu_inj = 0.0` and `mu_inj = 1.0`, yielding identical kept counts, coverage, median pull,
/// and verdict as `r in [-20, 20]` (no Pass -> Fail bound flip!).
#[test]
fn rev12_default_injection_r_min_zero_matches_symmetric_bounds() {
    let cfg = BiasStudyConfig::default()
        .with_truth_combos(vec![vec![0]])
        .with_fit_fixed_combos(false)
        .with_injected_signals(vec![0.0, 1.0])
        .with_n_toys(400)
        .with_seed(42)
        .with_strategy(EnvelopeStrategy::Auto)
        .with_pull_threshold(0.14);

    let model_zero = build_exp_vs_pow_scaled((0.0, 20.0), 10.0);
    let model_sym = build_exp_vs_pow_scaled((-20.0, 20.0), 10.0);

    let st_zero = run_bias_study(&model_zero, &cfg, &hep_combine::quiet).unwrap();
    let st_sym = run_bias_study(&model_sym, &cfg, &hep_combine::quiet).unwrap();

    assert_eq!(st_zero.cells.len(), 2);
    assert_eq!(st_sym.cells.len(), 2);
    assert_eq!(
        st_zero.overall_verdict, st_sym.overall_verdict,
        "overall_verdict must not flip with r_min: [0,20]={:?} vs [-20,20]={:?}",
        st_zero.overall_verdict, st_sym.overall_verdict
    );
    assert_eq!(st_zero.all_passed, st_sym.all_passed);
    assert_eq!(st_zero.overall_verdict, BiasVerdict::Pass);
    assert!(st_zero.all_passed);

    for (c0, c1) in st_zero.cells.iter().zip(&st_sym.cells) {
        assert_eq!(
            c0.n_converged, 400,
            "mu={}: dropped toys in [0,20]",
            c0.injected_mu
        );
        assert_eq!(
            c1.n_converged, 400,
            "mu={}: dropped toys in [-20,20]",
            c1.injected_mu
        );
        assert_eq!(c0.n_at_poi_bound, 0);
        assert_eq!(c0.n_no_crossing, 0);
        assert!(
            (c0.coverage_68 - c1.coverage_68).abs() < 1e-12,
            "mu={}: coverage_68 mismatch [0,20]={:.6} vs [-20,20]={:.6}",
            c0.injected_mu,
            c0.coverage_68,
            c1.coverage_68
        );
        assert!(
            (c0.coverage_95 - c1.coverage_95).abs() < 1e-12,
            "mu={}: coverage_95 mismatch [0,20]={:.6} vs [-20,20]={:.6}",
            c0.injected_mu,
            c0.coverage_95,
            c1.coverage_95
        );
        assert!(
            (c0.median_pull - c1.median_pull).abs() < 1e-10,
            "mu={}: median_pull mismatch [0,20]={:+.6} vs [-20,20]={:+.6}",
            c0.injected_mu,
            c0.median_pull,
            c1.median_pull
        );
        assert_eq!(c0.verdict, c1.verdict);
        assert_eq!(c0.passed, c1.passed);
    }
}

/// Port of `lab/tests/disc_bias.rs::bias_study_drops_toys_near_poi_bound`:
/// `r in [0, 10]` at `mu_inj = 0.10, 0.25` keeps all 200 toys for coverage & unbiased pull,
/// matching `r in [-10, 10]` and emitting `n_at_poi_bound`, `n_no_crossing`, `overall_verdict` in JSON.
#[test]
fn rev12_near_zero_injection_keeps_all_toys_and_json_fields() {
    for mu_inj in [0.10_f64, 0.25] {
        let model_zero = build_exp_vs_pow_scaled((0.0, 10.0), 40.0);
        let model_sym = build_exp_vs_pow_scaled((-10.0, 10.0), 40.0);
        let cfg = BiasStudyConfig::default()
            .with_truth_combos(vec![vec![0]])
            .with_fit_fixed_combos(false)
            .with_injected_signals(vec![mu_inj])
            .with_n_toys(150)
            .with_seed(20261209)
            .with_strategy(EnvelopeStrategy::Exhaustive)
            .with_pull_threshold(0.14);
        let st_zero = run_bias_study(&model_zero, &cfg, &hep_combine::quiet).unwrap();
        let st_sym = run_bias_study(&model_sym, &cfg, &hep_combine::quiet).unwrap();
        let c0 = &st_zero.cells[0];
        let c1 = &st_sym.cells[0];

        assert_eq!(c0.n_converged, 150, "mu_inj={mu_inj}: must not drop toys");
        assert_eq!(c1.n_converged, 150);
        assert!((c0.coverage_68 - c1.coverage_68).abs() < 1e-12);
        assert!((c0.median_pull - c1.median_pull).abs() < 1e-10);
        assert!(
            (0.55..=0.80).contains(&c0.coverage_68),
            "mu_inj={mu_inj}: unexpected coverage_68 = {:.4}",
            c0.coverage_68
        );
        assert!(
            c0.median_pull.abs() < 0.20,
            "mu_inj={mu_inj}: biased median_pull = {:+.4}",
            c0.median_pull
        );

        let jv: serde_json::Value = serde_json::from_str(&st_zero.to_json()).unwrap();
        assert_eq!(jv["cells"][0]["n_at_poi_bound"], 0);
        assert_eq!(jv["cells"][0]["n_no_crossing"], 0);
        assert!(jv["overall_verdict"].is_string());
    }
}

/// REV-27: Three-state `overall_verdict` (`Pass`, `Inconclusive`, `Fail`) and `Inconclusive => passed=false`.
#[test]
fn rev27_three_valued_verdict_and_inconclusive_not_passed() {
    let model = build_exp_vs_pow_scaled((-5.0, 10.0), 40.0);
    // Run once with 40 toys to obtain a deterministic non-zero median pull and its SE, then vary
    // `pull_threshold` to deterministically exercise Pass, Inconclusive, and Fail on the same toys!
    let base_cfg = BiasStudyConfig::default()
        .with_truth_combos(vec![vec![0]])
        .with_fit_fixed_combos(false)
        .with_injected_signals(vec![1.0])
        .with_n_toys(40)
        .with_seed(7003)
        .with_strategy(EnvelopeStrategy::Exhaustive)
        .with_pull_threshold(0.14);
    let probe = run_bias_study(&model, &base_cfg, &hep_combine::quiet).unwrap();
    let med = probe.cells[0].median_pull.abs();
    let se = probe.cells[0].median_pull_se;
    assert!(
        med > 1e-3 && se > 0.05,
        "unexpected probe med={med}, se={se}"
    );

    // 1. Pass: threshold strictly above |median_pull|
    let st_pass = run_bias_study(
        &model,
        &base_cfg.clone().with_pull_threshold(med + 0.25),
        &hep_combine::quiet,
    )
    .unwrap();
    assert_eq!(st_pass.cells[0].verdict, BiasVerdict::Pass);
    assert!(st_pass.cells[0].passed);
    assert_eq!(st_pass.overall_verdict, BiasVerdict::Pass);
    assert!(st_pass.all_passed);
    let jp: serde_json::Value = serde_json::from_str(&st_pass.to_json()).unwrap();
    assert_eq!(jp["overall_verdict"], "pass");
    assert_eq!(jp["all_passed"], true);
    assert!(st_pass.summary_table().contains(": PASS"));

    // 2. Inconclusive: |median_pull| >= threshold AND <= threshold + 2*SE
    //    Pick threshold = max(med * 0.5, med - se) so threshold <= med <= threshold + 2*se.
    let thr_inc = (med * 0.5).max(med - se).max(1e-4);
    assert!(med >= thr_inc && med <= thr_inc + 2.0 * se);
    let st_inc = run_bias_study(
        &model,
        &base_cfg.clone().with_pull_threshold(thr_inc),
        &hep_combine::quiet,
    )
    .unwrap();
    assert_eq!(st_inc.cells[0].verdict, BiasVerdict::Inconclusive);
    assert!(!st_inc.cells[0].statistically_significant_bias);
    assert!(
        !st_inc.cells[0].passed,
        "REV-27: Inconclusive cell must have passed = false"
    );
    assert_eq!(st_inc.overall_verdict, BiasVerdict::Inconclusive);
    assert!(
        !st_inc.all_passed,
        "REV-27: Inconclusive study must have all_passed = false"
    );
    let ji: serde_json::Value = serde_json::from_str(&st_inc.to_json()).unwrap();
    assert_eq!(ji["overall_verdict"], "inconclusive");
    assert_eq!(ji["all_passed"], false);
    assert!(st_inc.summary_table().contains(": INCONCLUSIVE"));

    // 3. Fail: lock fit to a genuinely misspecified PDF (humped truth fitted only with exponential)
    //    so |median_pull| >> pull_threshold + 2*SE unconditionally!
    let mut rng_f = Rng::new(202699);
    let (lo, hi) = (105.0_f64, 160.0_f64);
    let mut ev_f = Vec::with_capacity(400);
    for _ in 0..380 {
        loop {
            let x = rng_f.normal(125.0, 10.0);
            if (lo..=hi).contains(&x) {
                ev_f.push(x);
                break;
            }
        }
    }
    for _ in 0..20 {
        loop {
            let x = rng_f.normal(125.0, 2.0);
            if (lo..=hi).contains(&x) {
                ev_f.push(x);
                break;
            }
        }
    }
    let mut base_f = ParametricModel::new();
    let r_f = base_f.add_poi("r", 1.0, (-10.0, 20.0)).unwrap();
    let nb_f = base_f.add_param("nbkg", 380.0, (10.0, 4000.0)).unwrap();
    let lam_f = base_f.add_param("lam", -0.02, (-0.3, -0.001)).unwrap();
    let sig_f = Pdf::Gaussian(Gaussian {
        obs_idx: 0,
        mean: ParamRef::Const(125.0),
        sigma: ParamRef::Const(2.0),
    });
    let bkg_exp_f = Pdf::Exponential(Exponential {
        obs_idx: 0,
        lambda: ParamRef::Param(lam_f),
    });
    let bkg_hump_f = Pdf::Gaussian(Gaussian {
        obs_idx: 0,
        mean: ParamRef::Const(125.0),
        sigma: ParamRef::Const(10.0),
    });
    base_f
        .add_channel(ParametricChannel::Unbinned {
            name: "ch0".into(),
            observables: vec!["mgg".into()],
            domain: vec![(lo, hi)],
            components: vec![
                ParamComponent {
                    name: "sig".into(),
                    pdf: sig_f,
                    yield_ref: ParamRef::from_expr_str("20.0 * @0", vec![r_f]).unwrap(),
                    is_signal: true,
                },
                ParamComponent {
                    name: "bkg".into(),
                    pdf: bkg_exp_f.clone(),
                    yield_ref: ParamRef::Param(nb_f),
                    is_signal: false,
                },
            ],
            data: UnbinnedDataset::from_1d("mgg", ev_f).unwrap(),
            masked: false,
            extended: true,
        })
        .unwrap();
    // Slot has ONLY bkg_exp active (locked) while truth is bkg_hump -> massive positive bias!
    let mut slot_f = DiscreteSlot::new(
        "pdfindex_ch0",
        0,
        1,
        vec![
            DiscreteCandidate::new("bkg_exp", bkg_exp_f),
            DiscreteCandidate::new("bkg_hump", bkg_hump_f),
        ],
    );
    slot_f.frozen_index = Some(0);
    let dm_fail = DiscreteModel::new(base_f, vec![slot_f]).unwrap();
    let st_fail = run_bias_study(
        &dm_fail,
        &BiasStudyConfig::default()
            .with_truth_combos(vec![vec![1]])
            .with_fit_fixed_combos(false)
            .with_injected_signals(vec![1.0])
            .with_n_toys(30)
            .with_seed(42)
            .with_strategy(EnvelopeStrategy::Exhaustive)
            .with_pull_threshold(0.14),
        &hep_combine::quiet,
    )
    .unwrap();
    assert_eq!(st_fail.cells[0].verdict, BiasVerdict::Fail);
    assert!(st_fail.cells[0].statistically_significant_bias);
    assert!(!st_fail.cells[0].passed);
    assert_eq!(st_fail.overall_verdict, BiasVerdict::Fail);
    assert!(!st_fail.all_passed);
    let jf: serde_json::Value = serde_json::from_str(&st_fail.to_json()).unwrap();
    assert_eq!(jf["overall_verdict"], "fail");
    assert_eq!(jf["all_passed"], false);
    assert!(st_fail.summary_table().contains(": FAIL"));
}

// ============================================================================
// 2. REV-13: Box-Integrated Laplace Evidence (All 5 Rows of lab/tests/disc_laplace.rs)
// ============================================================================

const SX: f64 = 0.5;
const N_EV: usize = 24;

fn laplace_events() -> Vec<f64> {
    let mut rng = Rng::new(202607);
    (0..N_EV).map(|_| rng.normal(0.6, SX)).collect()
}

fn gauss_pdf(mean: ParamRef) -> Pdf {
    Pdf::Gaussian(Gaussian {
        obs_idx: 0,
        mean,
        sigma: ParamRef::Const(SX),
    })
}

fn laplace_base() -> ParametricModel {
    let mut base = ParametricModel::new();
    base.add_poi("r", 0.0, (-5.0, 5.0)).unwrap();
    base
}

fn add_laplace_channel(base: &mut ParametricModel, default_pdf: Pdf) {
    let ds = UnbinnedDataset::from_1d("x", laplace_events()).unwrap();
    base.add_channel(ParametricChannel::Unbinned {
        name: "ch".into(),
        observables: vec!["x".into()],
        domain: vec![(-30.0, 30.0)],
        components: vec![ParamComponent {
            name: "bkg".into(),
            pdf: default_pdf,
            yield_ref: ParamRef::Const(N_EV as f64),
            is_signal: false,
        }],
        data: ds,
        masked: false,
        extended: false,
    })
    .unwrap();
}

fn laplace_opts() -> ParametricFitOptions {
    ParametricFitOptions {
        tolerance: 1e-12,
        compute_covariance: true,
        ..ParametricFitOptions::default()
    }
}

fn brute_log_z_1d(dm: &DiscreteModel, combo: &[usize], pname: &str, lo: f64, hi: f64) -> f64 {
    let (mat, inactive_fixed, _) = dm.materialize(combo).unwrap();
    let idx = mat.index(pname).unwrap();
    let mut point = mat.initial.clone();
    for (n, v) in &inactive_fixed {
        point[mat.index(n).unwrap()] = *v;
    }
    let n = 40_000usize;
    let h = (hi - lo) / n as f64;
    let mut vals = Vec::with_capacity(n + 1);
    let mut vmin = f64::INFINITY;
    for i in 0..=n {
        point[idx] = lo + h * i as f64;
        let v = mat.nll(&point);
        vmin = vmin.min(v);
        vals.push(v);
    }
    let mut s = 0.0;
    for (i, v) in vals.iter().enumerate() {
        let w = if i == 0 || i == n {
            1.0
        } else if i % 2 == 1 {
            4.0
        } else {
            2.0
        };
        s += w * (-(v - vmin)).exp();
    }
    -vmin + (s * h / 3.0).ln() - (hi - lo).ln()
}

/// Port of `lab/tests/disc_laplace.rs::laplace_boundary_mle_vs_bruteforce` (rows 1-3 + 5σ + 10σ):
/// Box-integrated Laplace evidence matches exact 1D quadrature to `< 1e-10` at z = 0, 1, 3, 5σ,
/// sets `at_bound = true`, `is_exact = false`, emits explicit named warnings, and handles z = 10σ
/// via the first-order boundary asymptotic form.
#[test]
fn rev13_laplace_boundary_mle_matches_quadrature_exact_1d() {
    let ev = laplace_events();
    let xbar = ev.iter().sum::<f64>() / N_EV as f64;
    let sig_a = SX / (N_EV as f64).sqrt();

    for z in [0.0_f64, 1.0, 3.0, 5.0] {
        let b_hi = xbar - z * sig_a;
        let mut base = laplace_base();
        let a0 = base.add_param("a_int", 0.0, (-5.0, 5.0)).unwrap();
        let a1 = base.add_param("a_bnd", 0.0, (-5.0, b_hi)).unwrap();
        let pdf0 = gauss_pdf(ParamRef::Param(a0));
        let pdf1 = gauss_pdf(ParamRef::Param(a1));
        add_laplace_channel(&mut base, pdf0.clone());
        let slot = DiscreteSlot::new(
            "pdfindex",
            0,
            0,
            vec![
                DiscreteCandidate::new("interior", pdf0),
                DiscreteCandidate::new("bounded", pdf1),
            ],
        );
        let dm = DiscreteModel::new(base, vec![slot]).unwrap();
        let res = model_average_discrete(
            &dm,
            &[("r".to_string(), 0.0)],
            ModelAveragingMethod::LaplaceEvidence,
            &LaplacePriorSpec::default(),
            &laplace_opts(),
            &hep_combine::quiet,
        )
        .unwrap();
        let bz0 = brute_log_z_1d(&dm, &[0], "a_int", -5.0, 5.0);
        let bz1 = brute_log_z_1d(&dm, &[1], "a_bnd", -5.0, b_hi);
        let m = bz0.max(bz1);
        let w1_true = (bz1 - m).exp() / ((bz0 - m).exp() + (bz1 - m).exp());

        let c0 = &res.candidates[0];
        let c1 = &res.candidates[1];
        assert!(!c0.at_bound);
        assert!(
            c1.at_bound,
            "z={z}: bounded candidate must record at_bound=true"
        );
        assert!(
            !res.is_exact,
            "z={z}: boundary truncation must set is_exact=false"
        );
        assert!(
            res.warnings.iter().any(|w| w.contains("a_bnd")),
            "z={z}: expected named warning for a_bnd, got {:?}",
            res.warnings
        );
        assert!(
            (c0.log_evidence - bz0).abs() < 1e-10,
            "z={z}: interior diff = {:.3e}",
            (c0.log_evidence - bz0).abs()
        );
        assert!(
            (c1.log_evidence - bz1).abs() < 1e-10,
            "z={z}: bounded logZ code={:.10} vs brute={:.10} (diff={:.3e})",
            c1.log_evidence,
            bz1,
            (c1.log_evidence - bz1).abs()
        );
        assert!(
            (c1.weight_laplace - w1_true).abs() < 1e-9,
            "z={z}: weight code={:.9} vs true={:.9}",
            c1.weight_laplace,
            w1_true
        );
        assert!(c1.log_evidence <= -c1.raw_nll + 1e-9);
    }

    // Extreme active bound (z = 10 > 8 sigma): switches to first-order boundary asymptotic form.
    let b_hi_10 = xbar - 10.0 * sig_a;
    let mut base = laplace_base();
    let a1 = base.add_param("a_ext", -2.0, (-5.0, b_hi_10)).unwrap();
    let pdf1 = gauss_pdf(ParamRef::Param(a1));
    add_laplace_channel(&mut base, pdf1.clone());
    let slot = DiscreteSlot::new("pdfindex", 0, 0, vec![DiscreteCandidate::new("ext", pdf1)]);
    let dm = DiscreteModel::new(base, vec![slot]).unwrap();
    let res = model_average_discrete(
        &dm,
        &[("r".to_string(), 0.0)],
        ModelAveragingMethod::LaplaceEvidence,
        &LaplacePriorSpec::default(),
        &laplace_opts(),
        &hep_combine::quiet,
    )
    .unwrap();
    let bz10 = brute_log_z_1d(&dm, &[0], "a_ext", -5.0, b_hi_10);
    let c = &res.candidates[0];
    assert!(c.at_bound);
    assert!(!res.is_exact);
    assert!(
        res.warnings
            .iter()
            .any(|w| w.contains("first-order boundary asymptotic")),
        "expected asymptotic boundary warning at z=10, got {:?}",
        res.warnings
    );
    // Asymptotic form agrees with quadrature to O(1/z^2) ~ 0.01 at z=10!
    assert!(
        (c.log_evidence - bz10).abs() < 0.02,
        "z=10 asymptotic logZ={:.6} vs brute={:.6}",
        c.log_evidence,
        bz10
    );
    assert!(c.log_evidence <= -c.raw_nll + 1e-9);
}

/// Port of `lab/tests/disc_laplace.rs::laplace_weak_direction_evidence_exceeds_likelihood_maximum`:
/// Weak extra parameter (`sigma_post ~ 14` on box width 10) must match 2D quadrature, emit a
/// named warning, set `is_exact = false`, and respect `ln Z <= -NLL_min` (Occam factor <= 1).
#[test]
fn rev13_laplace_weak_direction_matches_2d_quadrature_and_occam_le_one() {
    let mut base = laplace_base();
    let a = base.add_param("a_shared", 0.0, (-5.0, 5.0)).unwrap();
    let b = base.add_param("b_weak", 0.0, (-5.0, 5.0)).unwrap();
    let pdf0 = gauss_pdf(ParamRef::Param(a));
    let pdf1 = Pdf::Gaussian(Gaussian {
        obs_idx: 0,
        mean: ParamRef::Param(a),
        sigma: ParamRef::from_expr_str("0.5 * exp(0.01 * @0)", vec![b]).unwrap(),
    });
    add_laplace_channel(&mut base, pdf0.clone());
    let slot = DiscreteSlot::new(
        "pdfindex",
        0,
        0,
        vec![
            DiscreteCandidate::new("plain", pdf0),
            DiscreteCandidate::new("plus_weak_param", pdf1),
        ],
    );
    let dm = DiscreteModel::new(base, vec![slot]).unwrap();
    let res = model_average_discrete(
        &dm,
        &[("r".to_string(), 0.0)],
        ModelAveragingMethod::LaplaceEvidence,
        &LaplacePriorSpec::default(),
        &laplace_opts(),
        &hep_combine::quiet,
    )
    .unwrap();

    // 2D brute-force quadrature over (a, b) in [-5, 5]^2
    let (mat, inactive_fixed, _) = dm.materialize(&[1]).unwrap();
    let ia = mat.index("a_shared").unwrap();
    let ib = mat.index("b_weak").unwrap();
    let mut point = mat.initial.clone();
    for (n, v) in &inactive_fixed {
        point[mat.index(n).unwrap()] = *v;
    }
    let c0 = &res.candidates[0];
    let c1 = &res.candidates[1];
    let nmin = c1.raw_nll;
    let (na, nb) = (2000usize, 200usize);
    let (alo, ahi) = (-1.5_f64, 2.5_f64);
    let mut s = 0.0;
    for i in 0..na {
        point[ia] = alo + (i as f64 + 0.5) * (ahi - alo) / na as f64;
        for j in 0..nb {
            point[ib] = -5.0 + (j as f64 + 0.5) * 10.0 / nb as f64;
            s += (-(mat.nll(&point) - nmin)).exp();
        }
    }
    let integral = s * ((ahi - alo) / na as f64) * (10.0 / nb as f64);
    let brute1 = -nmin + integral.ln() - (10.0_f64).ln() - (10.0_f64).ln();
    let brute0 = brute_log_z_1d(&dm, &[0], "a_shared", -5.0, 5.0);
    let w1_true = 1.0 / (1.0 + (brute0 - brute1).exp());

    assert!(c1.hessian_positive_definite);
    assert!(!res.is_exact);
    assert!(
        res.warnings.iter().any(|w| w.contains("b_weak")),
        "expected named warning for b_weak, got {:?}",
        res.warnings
    );
    assert!(
        (c0.log_evidence - brute0).abs() < 1e-10,
        "plain logZ err = {:.3e}",
        (c0.log_evidence - brute0).abs()
    );
    assert!(
        (c1.log_evidence - brute1).abs() < 1e-4,
        "weak param logZ code={:.6} vs 2D brute={:.6} (diff={:+.4e})",
        c1.log_evidence,
        brute1,
        c1.log_evidence - brute1
    );
    assert!(
        (c1.weight_laplace - w1_true).abs() < 1e-4,
        "weak param weight code={:.6} vs true={:.6}",
        c1.weight_laplace,
        w1_true
    );
    // Physical upper bound & Occam factor <= 1:
    assert!(c1.log_evidence <= -c1.raw_nll + 1e-9);
    let occam_b = ((c1.log_evidence + c1.raw_nll) - (c0.log_evidence + c0.raw_nll)).exp();
    assert!(
        occam_b <= 1.0 + 1e-4,
        "extra Occam factor for b_weak must be <= 1, got {occam_b:.6}"
    );
}

/// Port of `lab/tests/disc_laplace.rs::laplace_singular_hessian_candidate_is_dropped`:
/// Candidate with a flat direction (`b1 + b2`) MUST be rejected (`hessian_positive_definite=false`,
/// `log_evidence=NaN`, `weight_laplace=0.0`, `is_exact=false`, named warning), NEVER awarded 1.0!
#[test]
fn rev13_laplace_flat_direction_b1_plus_b2_rejected() {
    let mut base = laplace_base();
    let a = base.add_param("a", 0.0, (-5.0, 5.0)).unwrap();
    let b1 = base.add_param("b1", 0.0, (-5.0, 5.0)).unwrap();
    let b2 = base.add_param("b2", 0.0, (-5.0, 5.0)).unwrap();
    let pdf0 = gauss_pdf(ParamRef::Param(a));
    let pdf1 = gauss_pdf(ParamRef::from_expr_str("@0 + @1", vec![b1, b2]).unwrap());
    add_laplace_channel(&mut base, pdf0.clone());
    let slot = DiscreteSlot::new(
        "pdfindex",
        0,
        0,
        vec![
            DiscreteCandidate::new("identified", pdf0),
            DiscreteCandidate::new("flat_direction", pdf1),
        ],
    );
    let dm = DiscreteModel::new(base, vec![slot]).unwrap();
    let res = model_average_discrete(
        &dm,
        &[("r".to_string(), 0.0)],
        ModelAveragingMethod::LaplaceEvidence,
        &LaplacePriorSpec::default(),
        &laplace_opts(),
        &hep_combine::quiet,
    )
    .unwrap();

    let c0 = &res.candidates[0];
    let c1 = &res.candidates[1];
    assert!(c0.hessian_positive_definite);
    assert!(
        !c1.hessian_positive_definite,
        "flat_direction must fail box-scaled PD check"
    );
    assert!(c1.log_evidence.is_nan());
    assert!((c0.weight_laplace - 1.0).abs() < 1e-12);
    assert_eq!(c1.weight_laplace, 0.0);
    assert!(!res.is_exact);
    assert!(
        res.warnings.iter().any(|w| w.contains("flat_direction")),
        "expected warning naming flat_direction, got {:?}",
        res.warnings
    );
}

/// Correlated 2D Gaussian model with BOTH parameters cut by box bounds (non-diagonal Hessian):
/// GHK QMC box integration must match 2D quadrature to `< 1e-3`!
#[test]
fn rev13_laplace_correlated_2d_boundary_matches_2d_quadrature() {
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
    let xbar = xs.iter().sum::<f64>() / n as f64;
    let ybar = ys.iter().sum::<f64>() / n as f64;
    let a2_mle = ybar;
    let a1_mle = xbar - 0.5 * ybar;
    // Cut BOTH a1 and a2 ~0.5-1 sigma below their unconstrained MLE!
    let box_a1 = (-3.0, a1_mle - 0.06);
    let box_a2 = (-3.0, a2_mle - 0.05);

    let mut base = ParametricModel::new();
    base.add_poi("r", 0.0, (-5.0, 5.0)).unwrap();
    let a1_idx = base.add_param("a1", 0.0, box_a1).unwrap();
    let a2_idx = base.add_param("a2", 0.0, box_a2).unwrap();
    let mean_x = ParamRef::from_expr_str("@0 + 0.5 * @1", vec![a1_idx, a2_idx]).unwrap();
    let pdf = Pdf::Prod(ProdPdf::factorized(vec![
        Pdf::Gaussian(Gaussian {
            obs_idx: 0,
            mean: mean_x,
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
        name: "q2d".into(),
        observables: vec!["x".into(), "y".into()],
        domain: vec![(-30.0, 30.0), (-30.0, 30.0)],
        components: vec![ParamComponent {
            name: "bkg".into(),
            pdf: pdf.clone(),
            yield_ref: ParamRef::Const(n as f64),
            is_signal: false,
        }],
        data: ds,
        masked: false,
        extended: false,
    })
    .unwrap();
    let slot = DiscreteSlot::new("idx", 0, 0, vec![DiscreteCandidate::new("corr2d", pdf)]);
    let dm = DiscreteModel::new(base, vec![slot]).unwrap();

    let res = model_average_discrete(
        &dm,
        &[("r".to_string(), 0.0)],
        ModelAveragingMethod::LaplaceEvidence,
        &LaplacePriorSpec::default(),
        &laplace_opts(),
        &hep_combine::quiet,
    )
    .unwrap();
    let c = &res.candidates[0];
    assert!(c.at_bound);
    assert!(!res.is_exact);

    // 2D quadrature over the active support (tail is negligible below a1_mle - 1.5, a2_mle - 1.5)
    let (mat, inactive, _) = dm.materialize(&[0]).unwrap();
    let i1 = mat.index("a1").unwrap();
    let i2 = mat.index("a2").unwrap();
    let mut pt = mat.initial.clone();
    for (nm, v) in &inactive {
        pt[mat.index(nm).unwrap()] = *v;
    }
    let lo1 = (a1_mle - 1.5).max(box_a1.0);
    let hi1 = box_a1.1;
    let lo2 = (a2_mle - 1.5).max(box_a2.0);
    let hi2 = box_a2.1;
    let (n1, n2) = (300usize, 300usize);
    let d1 = (hi1 - lo1) / n1 as f64;
    let d2 = (hi2 - lo2) / n2 as f64;
    let nmin = c.raw_nll;
    let mut sum = 0.0;
    for i in 0..n1 {
        pt[i1] = lo1 + (i as f64 + 0.5) * d1;
        for j in 0..n2 {
            pt[i2] = lo2 + (j as f64 + 0.5) * d2;
            sum += (-(mat.nll(&pt) - nmin)).exp();
        }
    }
    let brute =
        -nmin + (sum * d1 * d2).ln() - (box_a1.1 - box_a1.0).ln() - (box_a2.1 - box_a2.0).ln();
    assert!(
        (c.log_evidence - brute).abs() < 1e-3,
        "2D correlated boundary GHK logZ={:.6} vs quadrature={:.6} (diff={:+.3e})",
        c.log_evidence,
        brute,
        c.log_evidence - brute
    );
}

/// Port of `lab/tests/disc_laplace.rs::laplace_gaussian_prior_evaluated_at_mle_not_map`:
/// Explicit Gaussian prior matches exact Gaussian x Gaussian marginal likelihood to `< 1e-10`!
#[test]
fn rev13_laplace_explicit_gaussian_prior_matches_exact() {
    let ev = laplace_events();
    let xbar = ev.iter().sum::<f64>() / N_EV as f64;
    let s = SX / (N_EV as f64).sqrt();
    for sigma_prior in [5.0_f64, 0.5, 0.2, 0.1] {
        let mut base = laplace_base();
        let a = base.add_param("a", 0.0, (-5.0, 5.0)).unwrap();
        let pdf = gauss_pdf(ParamRef::Param(a));
        add_laplace_channel(&mut base, pdf.clone());
        let slot = DiscreteSlot::new("pdfindex", 0, 0, vec![DiscreteCandidate::new("only", pdf)]);
        let dm = DiscreteModel::new(base, vec![slot]).unwrap();
        let spec = LaplacePriorSpec::default().with_param_prior(
            "a",
            ParameterPrior::Gaussian {
                mean: 0.0,
                sigma: sigma_prior,
            },
        );
        let res = model_average_discrete(
            &dm,
            &[("r".to_string(), 0.0)],
            ModelAveragingMethod::LaplaceEvidence,
            &spec,
            &laplace_opts(),
            &hep_combine::quiet,
        )
        .unwrap();
        let c = &res.candidates[0];
        let var = s * s + sigma_prior * sigma_prior;
        let ln_norm = -0.5 * (2.0 * std::f64::consts::PI * var).ln() - 0.5 * xbar * xbar / var;
        let exact = -c.raw_nll + 0.5 * (2.0 * std::f64::consts::PI).ln() + s.ln() + ln_norm;
        assert!(
            (c.log_evidence - exact).abs() < 1e-10,
            "sigma_prior={sigma_prior}: logZ={:.10} vs exact={:.10} (diff={:.3e})",
            c.log_evidence,
            exact,
            (c.log_evidence - exact).abs()
        );
    }
}

// ============================================================================
// 3. REV-25: True AIC (c=1.0: 0.731 / 0.269) vs Combine PVAL PenalizedProfile (c=0.5: 0.622 / 0.378)
// ============================================================================

#[test]
fn rev25_true_aic_vs_penalized_profile_weights_and_methods() {
    let mut base = laplace_base();
    let a = base.add_param("a", 0.0, (-5.0, 5.0)).unwrap();
    let b1 = base.add_param("b1", 0.0, (-5.0, 5.0)).unwrap();
    let b2 = base.add_param("b2", 0.0, (-5.0, 5.0)).unwrap();
    let pdf0 = gauss_pdf(ParamRef::Param(a));
    let pdf1 = gauss_pdf(ParamRef::from_expr_str("@0 + @1", vec![b1, b2]).unwrap());
    add_laplace_channel(&mut base, pdf0.clone());
    let slot = DiscreteSlot::new(
        "pdfindex",
        0,
        0,
        vec![
            DiscreteCandidate::new("one_param", pdf0.clone()),
            DiscreteCandidate::new("two_param", pdf1.clone()),
        ],
    );
    let dm = DiscreteModel::new(base.clone(), vec![slot]).unwrap();
    let fixed = [("r".to_string(), 0.0)];

    // Exact analytic targets for identical raw_nll with delta_k = 1:
    //   PVAL (c = 0.5): exp(0) / (exp(0) + exp(-0.5)) = 0.6224593312018546 / 0.3775406687981454
    //   AIC  (c = 1.0): exp(0) / (exp(0) + exp(-1.0)) = 0.7310585786300049 / 0.2689414213699951
    let w_pval_0 = 1.0 / (1.0 + (-0.5_f64).exp());
    let w_pval_1 = 1.0 - w_pval_0;
    let w_aic_0 = 1.0 / (1.0 + (-1.0_f64).exp());
    let w_aic_1 = 1.0 - w_aic_0;

    // 1. Default DiscreteFitResult (slot.correction = 0.5 -> PenalizedProfile)
    let fit_pval = fit_discrete(
        &dm,
        &fixed,
        EnvelopeStrategy::Exhaustive,
        &hep_combine::quiet,
    )
    .unwrap();
    assert_eq!(
        fit_pval.model_averaging_method(),
        ModelAveragingMethod::PenalizedProfile
    );
    assert!((fit_pval.penalized_weights()[0].1 - w_pval_0).abs() < 1e-9);
    assert!((fit_pval.penalized_weights()[1].1 - w_pval_1).abs() < 1e-9);
    assert!((fit_pval.penalized_free_energy() - fit_pval.bma_free_energy()).abs() < 1e-12);

    // 2. model_average_discrete(PenalizedProfile) vs model_average_discrete(Aic)
    let ma_pval = model_average_discrete(
        &dm,
        &fixed,
        ModelAveragingMethod::PenalizedProfile,
        &LaplacePriorSpec::default(),
        &laplace_opts(),
        &hep_combine::quiet,
    )
    .unwrap();
    assert_eq!(ma_pval.method, ModelAveragingMethod::PenalizedProfile);
    assert_eq!(ma_pval.to_json()["method"], "penalized_profile");
    assert!((ma_pval.weights[0].1 - w_pval_0).abs() < 1e-9);
    assert!((ma_pval.weights[1].1 - w_pval_1).abs() < 1e-9);
    assert!((ma_pval.candidates[0].weight_penalized - w_pval_0).abs() < 1e-9);
    assert!((ma_pval.candidates[0].weight_aic - w_aic_0).abs() < 1e-9);

    let ma_aic = model_average_discrete(
        &dm,
        &fixed,
        ModelAveragingMethod::Aic,
        &LaplacePriorSpec::default(),
        &laplace_opts(),
        &hep_combine::quiet,
    )
    .unwrap();
    assert_eq!(ma_aic.method, ModelAveragingMethod::Aic);
    assert_eq!(ma_aic.to_json()["method"], "aic");
    assert!((ma_aic.weights[0].1 - w_aic_0).abs() < 1e-9);
    assert!((ma_aic.weights[1].1 - w_aic_1).abs() < 1e-9);
    assert!((ma_aic.candidates[0].weight_aic - w_aic_0).abs() < 1e-9);
    assert!((ma_aic.candidates[1].weight_aic - w_aic_1).abs() < 1e-9);
    assert!((ma_aic.candidates[0].weight_penalized - w_pval_0).abs() < 1e-9);

    // 3. Explicit c = 1.0 slot -> DiscreteFitResult::model_averaging_method() returns Aic!
    let mut slot_aic = DiscreteSlot::new(
        "pdfindex",
        0,
        0,
        vec![
            DiscreteCandidate::new("one_param", pdf0),
            DiscreteCandidate::new("two_param", pdf1),
        ],
    );
    slot_aic.correction = 1.0;
    let dm_aic = DiscreteModel::new(base, vec![slot_aic]).unwrap();
    let fit_aic = fit_discrete(
        &dm_aic,
        &fixed,
        EnvelopeStrategy::Exhaustive,
        &hep_combine::quiet,
    )
    .unwrap();
    assert_eq!(fit_aic.model_averaging_method(), ModelAveragingMethod::Aic);
    assert!((fit_aic.penalized_weights()[0].1 - w_aic_0).abs() < 1e-9);
    assert!((fit_aic.penalized_weights()[1].1 - w_aic_1).abs() < 1e-9);
}

// ============================================================================
// 4. REV-24: Branch-and-Bound Gamma Infimum, Audited Fallback & Truthful `certified`
// ============================================================================

#[derive(Clone, Copy, Default)]
struct BnbOpt {
    n_cat: usize,
    mvg: bool,
    mvg_on_winners: bool,
    sideband_cat1: bool,
    nested_cat0: bool,
    tight_lumi: bool,
    gamma_on_pow_c0: bool,
}

fn build_bnb_model(o: BnbOpt) -> DiscreteModel {
    let mut rng = Rng::new(202633);
    let (lo, hi) = (105.0_f64, 160.0_f64);
    let mut base = ParametricModel::new();
    let r_idx = base.add_poi("r", 1.0, (-5.0, 10.0)).unwrap();
    let lumi_b = if o.tight_lumi {
        (-0.2, 0.2)
    } else {
        (-5.0, 5.0)
    };
    let lumi_idx = base.add_param("lumi", 0.0, lumi_b).unwrap();
    base.add_gaussian_constraint(lumi_idx, 0.0, 1.0).unwrap();
    let q_idx = if o.gamma_on_pow_c0 {
        Some(base.add_param("q_gamma", 0.998, (0.5, 0.9999)).unwrap())
    } else {
        None
    };

    let mut slots = Vec::new();
    let mut lam_ids = Vec::new();
    let mut alpha_ids = Vec::new();
    let mut c1_ids = Vec::new();
    let mut c2_ids = Vec::new();
    for cat in 0..o.n_cat {
        let mut ev = Vec::with_capacity(280);
        for _ in 0..25 {
            loop {
                let x = rng.normal(125.0, 1.8);
                if (lo..=hi).contains(&x) {
                    ev.push(x);
                    break;
                }
            }
        }
        if cat == 1 {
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
        lam_ids.push(lam_idx);
        alpha_ids.push(alpha_idx);
        c1_ids.push(c1_idx);
        c2_ids.push(c2_idx);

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
        let alpha_ref = match (cat, q_idx) {
            (0, Some(q)) => ParamRef::from_expr_str("@0 + 0.0 * @1", vec![alpha_idx, q]).unwrap(),
            _ => ParamRef::Param(alpha_idx),
        };
        let bkg_pow = Pdf::PowerLaw(PowerLaw {
            obs_idx: 0,
            alpha: alpha_ref,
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

        if cat == 0 && o.nested_cat0 {
            let mut mask = vec![false; base.names.len()];
            for &k in &base.constant {
                mask[k] = true;
            }
            let slot = DiscreteSlot::from_nested_branches(
                format!("pdfindex_c{cat}"),
                cat,
                1,
                vec![
                    (
                        0.0,
                        vec![
                            (DiscreteCandidate::new("exp", bkg_exp), 0.5),
                            (DiscreteCandidate::new("pow", bkg_pow), 0.5),
                        ],
                    ),
                    (
                        0.25,
                        vec![(DiscreteCandidate::new("bern2", bkg_bern2), 0.5)],
                    ),
                ],
                0,
                &mask,
            )
            .unwrap();
            slots.push(slot);
        } else if o.gamma_on_pow_c0 && cat == 0 {
            let mut slot = DiscreteSlot::new(
                format!("pdfindex_c{cat}"),
                cat,
                1,
                vec![
                    DiscreteCandidate::new("exp", bkg_exp),
                    DiscreteCandidate::new("pow", bkg_pow),
                ],
            );
            slot.default_index = 1;
            slots.push(slot);
        } else {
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
    }

    if o.mvg_on_winners {
        let vars = vec![
            ParamRef::Param(c1_ids[0]),
            ParamRef::Param(c2_ids[1]),
            ParamRef::Param(alpha_ids[2 % o.n_cat]),
        ];
        let gobs = vec![3.0, 3.0, -9.0];
        let s = [0.3_f64, 0.3, 0.7];
        let rho = -0.45;
        let mut cov = vec![0.0; 9];
        for i in 0..3 {
            for j in 0..3 {
                cov[i * 3 + j] = if i == j {
                    s[i] * s[i]
                } else {
                    rho * s[i] * s[j]
                };
            }
        }
        base.add_multivar_gaussian_constraint(
            MultiVarGaussianConstraint::from_covariance("mvg_winners", vars, gobs, &cov).unwrap(),
        )
        .unwrap();
    }
    if o.mvg {
        let vars = vec![
            ParamRef::Param(lam_ids[0]),
            ParamRef::Param(alpha_ids[1]),
            ParamRef::Param(c1_ids[2 % o.n_cat]),
        ];
        let gobs = vec![-0.02, -8.0, 3.0];
        let s = [0.004_f64, 0.8, 0.5];
        let rho = 0.9;
        let mut cov = vec![0.0; 9];
        for i in 0..3 {
            for j in 0..3 {
                cov[i * 3 + j] = if i == j {
                    s[i] * s[i]
                } else {
                    rho * s[i] * s[j]
                };
            }
        }
        base.add_multivar_gaussian_constraint(
            MultiVarGaussianConstraint::from_covariance("mvg_cross_cat", vars, gobs, &cov).unwrap(),
        )
        .unwrap();
    }
    if o.sideband_cat1 {
        base.set_fit_ranges("cat1", &[(105.0, 120.0), (130.0, 160.0)])
            .unwrap();
    }
    if let Some(q) = q_idx {
        base.add_count_constraint(CountConstraint::gamma(
            "gamma_on_q",
            1.0,
            ParamRef::Const(3.0),
            ParamRef::Const(1e-3),
            ParamRef::Param(q),
        ))
        .unwrap();
    }

    DiscreteModel::new(base, slots).unwrap()
}

/// Port of `lab/tests/disc_bnb.rs::bnb_vs_exhaustive_adversarial_structures`:
/// All 7 adversarial structures match Exhaustive with zero false prunes and full certification.
#[test]
fn rev24_bnb_adversarial_structures_match_exhaustive() {
    let base = BnbOpt {
        n_cat: 3,
        ..BnbOpt::default()
    };
    for (tag, o) in [
        ("BNB-baseline", base),
        ("BNB-mvg-cross-category", BnbOpt { mvg: true, ..base }),
        (
            "BNB-mvg-on-winning-candidates",
            BnbOpt {
                mvg_on_winners: true,
                ..base
            },
        ),
        (
            "BNB-sideband-cat1",
            BnbOpt {
                sideband_cat1: true,
                ..base
            },
        ),
        (
            "BNB-nested-cat0",
            BnbOpt {
                nested_cat0: true,
                ..base
            },
        ),
        (
            "BNB-lumi-at-bound",
            BnbOpt {
                tight_lumi: true,
                ..base
            },
        ),
        (
            "BNB-all-combined",
            BnbOpt {
                mvg: true,
                sideband_cat1: true,
                nested_cat0: true,
                tight_lumi: true,
                ..base
            },
        ),
    ] {
        let dm = build_bnb_model(o);
        let exh =
            fit_discrete(&dm, &[], EnvelopeStrategy::Exhaustive, &hep_combine::quiet).unwrap();
        let plain = fit_discrete(
            &dm,
            &[],
            EnvelopeStrategy::BranchAndBound,
            &hep_combine::quiet,
        )
        .unwrap();
        let aud = fit_discrete_bnb_audited(
            &dm,
            &[],
            None,
            &DiscreteFitOptions::default()
                .with_strategy(EnvelopeStrategy::BranchAndBound)
                .with_audit_pruned_leaves(true),
            &hep_combine::quiet,
        )
        .unwrap();

        assert_eq!(
            plain.best_combo, exh.best_combo,
            "{tag}: plain BnB mismatch"
        );
        assert_eq!(
            aud.fit.best_combo, exh.best_combo,
            "{tag}: audited BnB mismatch"
        );
        assert!((aud.fit.penalized_nll - exh.penalized_nll).abs() < 1e-6);
        assert_eq!(
            aud.audit.false_prune_count, 0,
            "{tag}: false prune detected"
        );
        assert_eq!(
            aud.audit.bound_violation_count, 0,
            "{tag}: bound violation detected"
        );
        assert_eq!(aud.audit.audited_pruned_leaves, aud.audit.pruned_leaves);
        assert!(aud.audit.certified, "{tag}: full audit must certify");
    }
}

/// Port of `lab/tests/disc_bnb.rs::bnb_false_prune_from_dropped_gamma_term_and_audit_only_warns`:
/// 1. Dropping a negative-NLL Gamma count constraint now includes its exact analytic infimum,
///    so BOTH plain `BranchAndBound` and audited BnB find the exact Exhaustive winner (`[0, 1]`)
///    with zero bound violations and zero false prunes!
/// 2. Sampled audits (`max_audit_leaves = Some(1)`) NEVER set `certified = true` when
///    `audited_pruned_leaves < pruned_leaves` (0/12 false certifications).
#[test]
fn rev24_bnb_gamma_count_constraint_infimum_and_truthful_certified() {
    // 2-category Gamma reproducer (previously returned wrong [1,1] at -519.27 instead of [0,1] at -521.02)
    let dm2 = build_bnb_model(BnbOpt {
        n_cat: 2,
        gamma_on_pow_c0: true,
        ..BnbOpt::default()
    });
    let exh2 = fit_discrete(&dm2, &[], EnvelopeStrategy::Exhaustive, &hep_combine::quiet).unwrap();
    let plain2 = fit_discrete(
        &dm2,
        &[],
        EnvelopeStrategy::BranchAndBound,
        &hep_combine::quiet,
    )
    .unwrap();
    let aud2 = fit_discrete_bnb_audited(
        &dm2,
        &[],
        None,
        &DiscreteFitOptions::default()
            .with_strategy(EnvelopeStrategy::BranchAndBound)
            .with_audit_pruned_leaves(true),
        &hep_combine::quiet,
    )
    .unwrap();
    assert_eq!(
        plain2.best_combo, exh2.best_combo,
        "DISC-10: plain BnB must match Exhaustive with Gamma count constraint"
    );
    assert_eq!(
        aud2.fit.best_combo, exh2.best_combo,
        "DISC-04: audited BnB must match Exhaustive with Gamma count constraint"
    );
    assert!((plain2.penalized_nll - exh2.penalized_nll).abs() < 1e-6);
    assert!((aud2.fit.penalized_nll - exh2.penalized_nll).abs() < 1e-6);
    assert_eq!(aud2.audit.false_prune_count, 0);
    assert_eq!(aud2.audit.bound_violation_count, 0);
    assert!(aud2.audit.certified);
    if aud2.audit.audited_pruned_leaves > 0 {
        assert!(aud2.audit.worst_bound_slack >= -1e-4);
    }

    // 3-category Gamma reproducer + DISC-11 sampled audit certification check across 12 seeds
    let dm3 = build_bnb_model(BnbOpt {
        n_cat: 3,
        gamma_on_pow_c0: true,
        ..BnbOpt::default()
    });
    let exh3 = fit_discrete(&dm3, &[], EnvelopeStrategy::Exhaustive, &hep_combine::quiet).unwrap();
    let full_aud3 = fit_discrete_bnb_audited(
        &dm3,
        &[],
        None,
        &DiscreteFitOptions::default()
            .with_strategy(EnvelopeStrategy::BranchAndBound)
            .with_audit_pruned_leaves(true),
        &hep_combine::quiet,
    )
    .unwrap();
    assert_eq!(full_aud3.fit.best_combo, exh3.best_combo);
    assert!(
        full_aud3.audit.pruned_leaves > 1,
        "expected >1 pruned leaves in 3-cat model"
    );
    assert_eq!(
        full_aud3.audit.audited_pruned_leaves,
        full_aud3.audit.pruned_leaves
    );
    assert_eq!(full_aud3.audit.false_prune_count, 0);
    assert_eq!(full_aud3.audit.bound_violation_count, 0);
    assert!(full_aud3.audit.certified);

    for seed in 0..12u64 {
        let mut opts = DiscreteFitOptions::default()
            .with_strategy(EnvelopeStrategy::BranchAndBound)
            .with_audit_pruned_leaves(true)
            .with_max_audit_leaves(Some(1));
        opts.audit_seed = seed;
        let sampled =
            fit_discrete_bnb_audited(&dm3, &[], None, &opts, &hep_combine::quiet).unwrap();
        assert_eq!(sampled.fit.best_combo, exh3.best_combo);
        assert_eq!(sampled.audit.audited_pruned_leaves, 1);
        assert!(sampled.audit.pruned_leaves > 1);
        assert!(
            !sampled.audit.certified,
            "DISC-11 seed={seed}: partial audit (1/{}) MUST NOT set certified=true",
            sampled.audit.pruned_leaves
        );
    }
}
