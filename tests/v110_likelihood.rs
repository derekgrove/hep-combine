//! Polymorphic `Likelihood` & `ProfileableLikelihood` trait tests and `< 1e-12` numerical parity
//! checks between the unified `crate::likelihood` engine and the existing `stats`, `parametric`,
//! and `discrete` entry points (`v1.1.0` `REV-ARCH-03` / `EXT-08`; cross-bracket `brentq`
//! comparisons such as native vs sequential-upward legacy Pmu use `brentq`'s `1e-7` tolerance).

use hep_combine::datacard::parse;
use hep_combine::discrete::{
    envelope_limits, envelope_significance, DiscreteCandidate, DiscreteModel, DiscreteSlot,
    EnvelopeStrategy,
};
use hep_combine::likelihood::{
    asymptotic_limits_generic, cls_at_r, limit_from_grid, norm_cdf, norm_isf, norm_ppf, norm_sf,
    pmu_at_r, significance_generic, single_point_generic, DiscreteLikelihood, Likelihood,
    ProfileCache, ProfileableLikelihood,
};
use hep_combine::parametric::{
    asymptotic_limits_parametric, significance_parametric, BinnedParametricData, ParamComponent,
    ParametricChannel, ParametricModel,
};
use hep_combine::pdfs::{Exponential, Gaussian, ParamRef, Pdf, PowerLaw};
use hep_combine::stats::{
    cls_with, limits, limits_with, significance_with, single_point, LimitRule, Limits,
    LimitsOptions, Profile, Significance, SignificanceOptions, SinglePointResult,
};
use hep_combine::{quiet, Model};

// ============================================================================
// Fixtures (Binned Model, ParametricModel, 1-Slot & 2-Slot DiscreteModel)
// ============================================================================

fn build_binned_model(n: f64, s: f64, b: f64, lnn: f64) -> Model {
    let text = format!(
        "\
imax 1
jmax 1
kmax 1
bin ch1
observation {n}
bin ch1 ch1
process sig bkg
process 0 1
rate {s} {b}
bkg_unc lnN - {lnn}
"
    );
    Model::new(&parse("binned_v110.txt", &text).unwrap(), None).unwrap()
}

fn build_parametric_model(signal_injected: f64) -> ParametricModel {
    let edges: Vec<f64> = (0..=25).map(|i| 105.0 + 2.0 * i as f64).collect();
    let mut m = ParametricModel::new();
    let r_idx = m.add_poi("r", 1.0, (0.0, 20.0)).unwrap();
    let nb_idx = m.add_param("nbkg", 600.0, (1.0, 5000.0)).unwrap();
    let lam_idx = m.add_param("lam", -0.03, (-0.5, -1e-4)).unwrap();
    let syst_idx = m.add_param("lumi", 0.0, (-5.0, 5.0)).unwrap();
    m.add_gaussian_constraint(syst_idx, 0.0, 1.0).unwrap();

    let sig_pdf = Pdf::Gaussian(Gaussian {
        obs_idx: 0,
        mean: ParamRef::Const(125.0),
        sigma: ParamRef::Const(2.0),
    });
    let bkg_pdf = Pdf::Exponential(Exponential {
        obs_idx: 0,
        lambda: ParamRef::Param(lam_idx),
    });

    let e_const = Pdf::Exponential(Exponential {
        obs_idx: 0,
        lambda: ParamRef::Const(-0.03),
    });
    let g_const = Pdf::Gaussian(Gaussian {
        obs_idx: 0,
        mean: ParamRef::Const(125.0),
        sigma: ParamRef::Const(2.0),
    });
    let (pe, _) = e_const.bin_integrals_and_grad(&edges, &[]).unwrap();
    let (pg, _) = g_const.bin_integrals_and_grad(&edges, &[]).unwrap();
    let counts: Vec<f64> = (0..25)
        .map(|b| 600.0 * pe[b] + 40.0 * signal_injected * pg[b])
        .collect();

    let data = BinnedParametricData::new("mgg", edges.clone(), counts).unwrap();
    m.add_channel(ParametricChannel::BinnedParametric {
        name: "cat0".into(),
        observable: "mgg".into(),
        bin_edges: edges,
        components: vec![
            ParamComponent {
                name: "sig".into(),
                pdf: sig_pdf,
                yield_ref: ParamRef::from_expr_str("40.0 * @0 * exp(0.05 * @1)", vec![r_idx, syst_idx])
                    .unwrap(),
                is_signal: true,
            },
            ParamComponent {
                name: "bkg".into(),
                pdf: bkg_pdf,
                yield_ref: ParamRef::Param(nb_idx),
                is_signal: false,
            },
        ],
        data,
        masked: false,
    })
    .unwrap();
    m
}

fn build_discrete_model(signal_injected: f64) -> DiscreteModel {
    let edges: Vec<f64> = (0..=25).map(|i| 105.0 + 2.0 * i as f64).collect();
    let mut base = ParametricModel::new();
    let r_idx = base.add_poi("r", 1.0, (0.0, 20.0)).unwrap();
    let nb_idx = base.add_param("nbkg", 600.0, (1.0, 5000.0)).unwrap();
    let lam_idx = base.add_param("lam", -0.03, (-0.5, -1e-4)).unwrap();
    let alp_idx = base.add_param("alp", -4.0, (-20.0, -0.05)).unwrap();

    let sig_pdf = Pdf::Gaussian(Gaussian {
        obs_idx: 0,
        mean: ParamRef::Const(125.0),
        sigma: ParamRef::Const(2.0),
    });
    let exp_pdf = Pdf::Exponential(Exponential {
        obs_idx: 0,
        lambda: ParamRef::Param(lam_idx),
    });
    let pow_pdf = Pdf::PowerLaw(PowerLaw {
        obs_idx: 0,
        alpha: ParamRef::Param(alp_idx),
    });

    let e_const = Pdf::Exponential(Exponential {
        obs_idx: 0,
        lambda: ParamRef::Const(-0.03),
    });
    let g_const = Pdf::Gaussian(Gaussian {
        obs_idx: 0,
        mean: ParamRef::Const(125.0),
        sigma: ParamRef::Const(2.0),
    });
    let (pe, _) = e_const.bin_integrals_and_grad(&edges, &[]).unwrap();
    let (pg, _) = g_const.bin_integrals_and_grad(&edges, &[]).unwrap();
    let counts: Vec<f64> = (0..25)
        .map(|b| 600.0 * pe[b] + 40.0 * signal_injected * pg[b])
        .collect();

    let data = BinnedParametricData::new("mgg", edges.clone(), counts).unwrap();
    base.add_channel(ParametricChannel::BinnedParametric {
        name: "cat0".into(),
        observable: "mgg".into(),
        bin_edges: edges,
        components: vec![
            ParamComponent {
                name: "sig".into(),
                pdf: sig_pdf,
                yield_ref: ParamRef::from_expr_str("40.0 * @0", vec![r_idx]).unwrap(),
                is_signal: true,
            },
            ParamComponent {
                name: "bkg".into(),
                pdf: exp_pdf.clone(),
                yield_ref: ParamRef::Param(nb_idx),
                is_signal: false,
            },
        ],
        data,
        masked: false,
    })
    .unwrap();

    let slot = DiscreteSlot::new(
        "pdfindex_cat0",
        0,
        1,
        vec![
            DiscreteCandidate::new("exp", exp_pdf),
            DiscreteCandidate::new("pow", pow_pdf),
        ],
    );
    DiscreteModel::new(base, vec![slot]).unwrap()
}

fn build_two_category_discrete_model() -> DiscreteModel {
    let edges: Vec<f64> = (0..=20).map(|i| 105.0 + 2.5 * i as f64).collect();
    let mut base = ParametricModel::new();
    let r_idx = base.add_poi("r", 1.0, (0.0, 20.0)).unwrap();
    let nb0 = base.add_param("nbkg0", 500.0, (1.0, 5000.0)).unwrap();
    let lam0 = base.add_param("lam0", -0.025, (-0.5, -1e-4)).unwrap();
    let alp0 = base.add_param("alp0", -3.5, (-20.0, -0.05)).unwrap();
    let nb1 = base.add_param("nbkg1", 400.0, (1.0, 5000.0)).unwrap();
    let lam1 = base.add_param("lam1", -0.035, (-0.5, -1e-4)).unwrap();
    let alp1 = base.add_param("alp1", -4.5, (-20.0, -0.05)).unwrap();

    let sig_pdf = Pdf::Gaussian(Gaussian {
        obs_idx: 0,
        mean: ParamRef::Const(125.0),
        sigma: ParamRef::Const(2.0),
    });
    let exp0 = Pdf::Exponential(Exponential {
        obs_idx: 0,
        lambda: ParamRef::Param(lam0),
    });
    let pow0 = Pdf::PowerLaw(PowerLaw {
        obs_idx: 0,
        alpha: ParamRef::Param(alp0),
    });
    let exp1 = Pdf::Exponential(Exponential {
        obs_idx: 0,
        lambda: ParamRef::Param(lam1),
    });
    let pow1 = Pdf::PowerLaw(PowerLaw {
        obs_idx: 0,
        alpha: ParamRef::Param(alp1),
    });

    let g_const = Pdf::Gaussian(Gaussian {
        obs_idx: 0,
        mean: ParamRef::Const(125.0),
        sigma: ParamRef::Const(2.0),
    });
    let (pg, _) = g_const.bin_integrals_and_grad(&edges, &[]).unwrap();

    for (cat_idx, (nb_val, nb_param, lam_val, exp_pdf, sig_scale)) in [
        (500.0, nb0, -0.025, exp0.clone(), 25.0),
        (400.0, nb1, -0.035, exp1.clone(), 20.0),
    ]
    .into_iter()
    .enumerate()
    {
        let e_const = Pdf::Exponential(Exponential {
            obs_idx: 0,
            lambda: ParamRef::Const(lam_val),
        });
        let (pe, _) = e_const.bin_integrals_and_grad(&edges, &[]).unwrap();
        let counts: Vec<f64> = (0..20)
            .map(|b| nb_val * pe[b] + 0.6 * sig_scale * pg[b])
            .collect();
        let data = BinnedParametricData::new("mgg", edges.clone(), counts).unwrap();
        base.add_channel(ParametricChannel::BinnedParametric {
            name: format!("cat{cat_idx}"),
            observable: "mgg".into(),
            bin_edges: edges.clone(),
            components: vec![
                ParamComponent {
                    name: format!("sig{cat_idx}"),
                    pdf: sig_pdf.clone(),
                    yield_ref: ParamRef::from_expr_str(&format!("{sig_scale} * @0"), vec![r_idx])
                        .unwrap(),
                    is_signal: true,
                },
                ParamComponent {
                    name: format!("bkg{cat_idx}"),
                    pdf: exp_pdf,
                    yield_ref: ParamRef::Param(nb_param),
                    is_signal: false,
                },
            ],
            data,
            masked: false,
        })
        .unwrap();
    }

    let slot0 = DiscreteSlot::new(
        "pdfindex_cat0",
        0,
        1,
        vec![
            DiscreteCandidate::new("exp0", exp0),
            DiscreteCandidate::new("pow0", pow0),
        ],
    );
    let slot1 = DiscreteSlot::new(
        "pdfindex_cat1",
        1,
        1,
        vec![
            DiscreteCandidate::new("exp1", exp1),
            DiscreteCandidate::new("pow1", pow1),
        ],
    );
    DiscreteModel::new(base, vec![slot0, slot1]).unwrap()
}

// ============================================================================
// Comparison Helpers
// ============================================================================

fn assert_exact(label: &str, a: f64, b: f64, tol: f64) {
    if a.is_nan() && b.is_nan() {
        return;
    }
    let diff = (a - b).abs();
    assert!(
        diff <= tol,
        "{label}: expected exact agreement (<= {tol:.2e}), got a = {a:.15e}, b = {b:.15e}, |diff| = {diff:.3e}"
    );
}

fn assert_limits_match(label: &str, a: &Limits, b: &Limits, tol: f64) {
    for i in 0..5 {
        assert_exact(&format!("{label} expected[{i}]"), a.expected[i], b.expected[i], tol);
    }
    match (a.observed, b.observed) {
        (Some(oa), Some(ob)) => assert_exact(&format!("{label} observed"), oa, ob, tol),
        (None, None) => {}
        (oa, ob) => panic!("{label}: observed presence mismatch: {oa:?} vs {ob:?}"),
    }
}

fn assert_sig_match(label: &str, a: &Significance, b: &Significance, tol: f64) {
    assert_exact(&format!("{label} significance"), a.significance, b.significance, tol);
    assert_exact(&format!("{label} q0"), a.q0, b.q0, tol);
    assert_exact(&format!("{label} best_r"), a.best_r, b.best_r, tol);
    assert_exact(&format!("{label} pvalue"), a.pvalue, b.pvalue, tol);
    assert_eq!(a.uncapped, b.uncapped, "{label} uncapped");
    assert_exact(&format!("{label} null_signal"), a.null_signal, b.null_signal, tol);
}

fn assert_sp_match(label: &str, a: &SinglePointResult, b: &SinglePointResult, tol: f64) {
    assert_exact(&format!("{label} r"), a.r, b.r, tol);
    assert_exact(&format!("{label} cls"), a.cls, b.cls, tol);
    assert_exact(&format!("{label} cls_obs"), a.cls_obs, b.cls_obs, tol);
    assert_exact(&format!("{label} clsb"), a.clsb, b.clsb, tol);
    assert_exact(&format!("{label} clb"), a.clb, b.clb, tol);
    for i in 0..5 {
        assert_exact(&format!("{label} expected[{i}]"), a.expected[i], b.expected[i], tol);
    }
}

// ============================================================================
// ONE Polymorphic Helper Running All Inference Procedures Against Any Kernel
// ============================================================================

struct PolymorphicSummary {
    lim_cls_q1: Limits,
    lim_cls_q0: Limits,
    lim_pmu_native: Limits,
    lim_pmu_legacy: Limits,
    lim_injected: Limits,
    lim_blind: Limits,
    sp_at_median: SinglePointResult,
    sig_capped: Significance,
    sig_uncapped: Significance,
    sig_expected: Significance,
}

/// Single generic inference driver exercising metadata, `ProfileCache` memoization,
/// `asymptotic_limits_generic`, `single_point_generic`, `limit_from_grid`, and
/// `significance_generic` polymorphically over ANY `L: ProfileableLikelihood`.
fn run_inference<L: ProfileableLikelihood>(tag: &str, model: &L) -> PolymorphicSummary {
    // 1. Likelihood metadata & core NLL/gradient contract
    model.validate_likelihood().unwrap();
    let n = model.n_params();
    assert_eq!(model.param_names().len(), n);
    assert_eq!(model.param_bounds().len(), n);
    assert_eq!(model.param_initial().len(), n);
    let poi_idx = model.primary_poi_index();
    let poi_name = model.primary_poi_name();
    assert_eq!(model.param_names()[poi_idx], poi_name);
    assert!(model.poi_indices().contains(&poi_idx));
    assert_eq!(model.param_index(poi_name), Some(poi_idx));

    let init = model.param_initial();
    let nll_only = model.nll(init);
    let (nll_grad, grad) = model.nll_and_grad(init);
    assert!(nll_only.is_finite(), "{tag}: initial nll must be finite");
    assert_eq!(grad.len(), n);
    assert_exact(&format!("{tag} nll vs nll_and_grad.0"), nll_only, nll_grad, 1e-12);

    // Finite-difference gradient check on POI coordinate
    let h = 1e-5;
    let p_plus = model.with_param_value(init, poi_name, init[poi_idx] + h).unwrap();
    let p_minus = model.with_param_value(init, poi_name, init[poi_idx] - h).unwrap();
    let fd_poi = (model.nll(&p_plus) - model.nll(&p_minus)) / (2.0 * h);
    let scale = fd_poi.abs().max(grad[poi_idx].abs()).max(1.0);
    assert!(
        (grad[poi_idx] - fd_poi).abs() <= 1e-4 * scale,
        "{tag}: POI analytic grad {} vs FD {}",
        grad[poi_idx],
        fd_poi
    );

    // 2. ProfileCache memoization + monotonic q / one-sided q_tilde contract
    let mut cache = ProfileCache::new(model).unwrap();
    assert!(cache.min_nll().is_finite());
    let r_hat = cache.best_r();
    assert_eq!(cache.cached_len(), 0);
    let r_above = r_hat + 0.5;
    let nll1 = cache.nll(r_above);
    assert_eq!(cache.cached_len(), 1);
    let nll2 = cache.nll(r_above);
    assert_eq!(cache.cached_len(), 1, "{tag}: memo hit must not add duplicate entry");
    assert_exact(&format!("{tag} memoized nll"), nll1, nll2, 0.0);
    assert!(cache.q(r_above) >= 0.0);
    assert_exact(
        &format!("{tag} q_tilde == q above best_r"),
        cache.q_tilde(r_above),
        cache.q(r_above),
        0.0,
    );
    if r_hat > 0.05 {
        assert_exact(
            &format!("{tag} q_tilde == 0 below best_r"),
            cache.q_tilde(r_hat - 0.05),
            0.0,
            0.0,
        );
    }

    // 3. Asymptotic limits across CLs/Pmu, qtilde 1/0, REV-STAT-03, signal_for_expected, blind
    let lim_cls_q1 = asymptotic_limits_generic(model, &LimitsOptions::default(), &quiet).unwrap();
    assert!(lim_cls_q1.observed.unwrap().is_finite());
    assert!(
        lim_cls_q1.expected.windows(2).all(|w| w[1] > w[0]),
        "{tag} CLs qtilde=1 bands must increase: {:?}",
        lim_cls_q1.expected
    );

    let lim_cls_q0 = asymptotic_limits_generic(
        model,
        &LimitsOptions {
            qtilde: false,
            ..LimitsOptions::default()
        },
        &quiet,
    )
    .unwrap();
    assert!(lim_cls_q0.observed.unwrap().is_finite());

    // REV-STAT-03: Pmu native (!legacy_pmu_compat) has exact 0.0 for negative s_q (exp-2 at 95% CL)
    let lim_pmu_native = asymptotic_limits_generic(
        model,
        &LimitsOptions {
            rule: LimitRule::Pmu,
            legacy_pmu_compat: false,
            ..LimitsOptions::default()
        },
        &quiet,
    )
    .unwrap();
    assert_exact(&format!("{tag} Pmu native exp-2 == 0"), lim_pmu_native.expected[0], 0.0, 1e-12);
    assert!(
        lim_pmu_native.expected.windows(2).all(|w| w[1] >= w[0]),
        "{tag} Pmu native bands must be non-decreasing: {:?}",
        lim_pmu_native.expected
    );

    // Legacy compat preserves Combine's positive squared exp-2 while matching exp-1..exp+2
    let lim_pmu_legacy = asymptotic_limits_generic(
        model,
        &LimitsOptions {
            rule: LimitRule::Pmu,
            legacy_pmu_compat: true,
            ..LimitsOptions::default()
        },
        &quiet,
    )
    .unwrap();
    assert!(
        lim_pmu_legacy.expected[0] > 0.0,
        "{tag} Pmu legacy exp-2 must be > 0, got {}",
        lim_pmu_legacy.expected[0]
    );
    // Tolerance rationale (TEST-09): native Pmu brackets each quantile from `lo_search = 0.0`,
    // whereas `legacy_pmu_compat` searches sequentially upward from `expected[i - 1]` to mirror
    // Combine's `AsymptoticLimits.cc:436-437`. Because `brentq` stops at `rtol = 1e-7`
    // (`atol = 1e-9`), different initial brackets converge to the same root within `1e-7`
    // rather than `< 1e-12`.
    for i in 1..5 {
        assert_exact(
            &format!("{tag} Pmu native vs legacy expected[{i}]"),
            lim_pmu_native.expected[i],
            lim_pmu_legacy.expected[i],
            1e-7,
        );
    }

    // Injected signal (--signalStrengthForExpected)
    let lim_injected = asymptotic_limits_generic(
        model,
        &LimitsOptions {
            signal_for_expected: 1.5,
            ..LimitsOptions::default()
        },
        &quiet,
    )
    .unwrap();
    assert!(
        lim_injected.expected[2] > lim_cls_q1.expected[2],
        "{tag} injected mu0=1.5 median ({}) should exceed B-only median ({})",
        lim_injected.expected[2],
        lim_cls_q1.expected[2]
    );

    let lim_blind = asymptotic_limits_generic(
        model,
        &LimitsOptions {
            blind: true,
            ..LimitsOptions::default()
        },
        &quiet,
    )
    .unwrap();
    assert!(lim_blind.observed.is_none());
    assert!(lim_blind.expected.iter().all(|v| v.is_finite()));

    // 4. Single-point evaluation & grid interpolation recovery
    let r_med = lim_cls_q1.expected[2];
    let sp_at_median =
        single_point_generic(model, r_med, &LimitsOptions::default(), &quiet).unwrap();
    assert_exact(
        &format!("{tag} singlePoint at median exp0 == 0.05"),
        sp_at_median.expected[2],
        0.05,
        1e-5,
    );
    assert_exact(
        &format!("{tag} singlePoint cls == clsb/clb"),
        sp_at_median.cls,
        sp_at_median.clsb / sp_at_median.clb,
        1e-12,
    );
    let r_lo = 0.3 * lim_cls_q1.expected[0].min(lim_cls_q1.observed.unwrap());
    let r_hi = 1.5 * lim_cls_q1.expected[4].max(lim_cls_q1.observed.unwrap());
    let sp_lo =
        single_point_generic(model, r_lo, &LimitsOptions::default(), &quiet).unwrap();
    let sp_hi =
        single_point_generic(model, r_hi, &LimitsOptions::default(), &quiet).unwrap();
    let from_grid = limit_from_grid(&[sp_lo, sp_at_median, sp_hi], 0.95, LimitRule::Cls).unwrap();
    assert!(
        (from_grid.expected[2] - r_med).abs() / r_med < 1e-4,
        "{tag} limit_from_grid median {} vs exact {}",
        from_grid.expected[2],
        r_med
    );

    // 5. Significance (capped, uncapped, expected)
    let sig_capped =
        significance_generic(model, &SignificanceOptions::default(), &quiet).unwrap();
    assert!(sig_capped.significance >= 0.0 && sig_capped.pvalue <= 0.5);
    assert_exact(
        &format!("{tag} capped p == norm_sf(Z)"),
        sig_capped.pvalue,
        norm_sf(sig_capped.significance),
        1e-12,
    );

    let sig_uncapped = significance_generic(
        model,
        &SignificanceOptions {
            uncapped: true,
            ..SignificanceOptions::default()
        },
        &quiet,
    )
    .unwrap();
    assert_exact(
        &format!("{tag} uncapped p == norm_sf(Z)"),
        sig_uncapped.pvalue,
        norm_sf(sig_uncapped.significance),
        1e-12,
    );

    let sig_expected = significance_generic(
        model,
        &SignificanceOptions {
            expected: true,
            expect_signal: 1.0,
            ..SignificanceOptions::default()
        },
        &quiet,
    )
    .unwrap();
    assert!(sig_expected.significance > 0.5, "{tag} expected Z must be > 0.5");

    PolymorphicSummary {
        lim_cls_q1,
        lim_cls_q0,
        lim_pmu_native,
        lim_pmu_legacy,
        lim_injected,
        lim_blind,
        sp_at_median,
        sig_capped,
        sig_uncapped,
        sig_expected,
    }
}

// ============================================================================
// Tests
// ============================================================================

#[test]
fn polymorphic_run_inference_across_binned_parametric_and_discrete_kernels() {
    let binned = build_binned_model(28.0, 8.0, 20.0, 1.15);
    let parametric = build_parametric_model(0.7);
    let discrete = build_discrete_model(0.7);

    // ONE generic `run_inference<L: ProfileableLikelihood>` runs unchanged across ALL 3 kernels
    // plus explicit Exhaustive and BranchAndBound discrete strategies!
    let s_binned = run_inference("binned", &binned);
    let s_param = run_inference("parametric", &parametric);
    let s_disc_auto = run_inference("discrete(Auto)", &discrete);
    let s_disc_exh = run_inference(
        "discrete(Exhaustive)",
        &discrete.with_strategy(EnvelopeStrategy::Exhaustive),
    );
    let s_disc_bnb = run_inference(
        "discrete(BranchAndBound)",
        &DiscreteLikelihood::new(discrete.clone(), EnvelopeStrategy::BranchAndBound),
    );

    // Model implements optional analytic HVP matching directional finite difference of gradient.
    let p0 = binned.param_initial();
    let v = vec![0.4, -0.7];
    let hvp_analytic = binned.hvp(p0, &v).expect("binned Model exposes exact HVP");
    let eps = 1e-6;
    let p_p: Vec<f64> = p0.iter().zip(&v).map(|(x, d)| x + eps * d).collect();
    let p_m: Vec<f64> = p0.iter().zip(&v).map(|(x, d)| x - eps * d).collect();
    let (_, gp) = binned.nll_and_grad(&p_p);
    let (_, gm) = binned.nll_and_grad(&p_m);
    for k in 0..p0.len() {
        let fd = (gp[k] - gm[k]) / (2.0 * eps);
        assert!(
            (hvp_analytic[k] - fd).abs() < 1e-5,
            "Model HVP[{k}] mismatch: {} vs FD {}",
            hvp_analytic[k],
            fd
        );
    }
    assert!(parametric.hvp(parametric.param_initial(), &vec![1.0; parametric.n_params()]).is_none());
    assert!(discrete.hvp(discrete.param_initial(), &vec![1.0; discrete.n_params()]).is_none());

    // Sanity: excess datasets yield positive observed significance
    assert!(s_binned.sig_capped.significance > 1.0);
    assert!(s_param.sig_capped.significance > 1.0);
    assert!(s_disc_auto.sig_capped.significance > 1.0);

    // Exhaustive vs Auto (< 2048 combos) must match to < 1e-12
    assert_limits_match("disc Auto vs Exh CLs q1", &s_disc_auto.lim_cls_q1, &s_disc_exh.lim_cls_q1, 1e-12);
    assert_sig_match("disc Auto vs Exh sig", &s_disc_auto.sig_capped, &s_disc_exh.sig_capped, 1e-12);

    // Exhaustive vs BranchAndBound through the trait must agree closely across all outputs
    assert_limits_match("disc Exh vs BnB CLs q1", &s_disc_exh.lim_cls_q1, &s_disc_bnb.lim_cls_q1, 1e-5);
    assert_limits_match("disc Exh vs BnB CLs q0", &s_disc_exh.lim_cls_q0, &s_disc_bnb.lim_cls_q0, 1e-5);
    assert_limits_match("disc Exh vs BnB Pmu native", &s_disc_exh.lim_pmu_native, &s_disc_bnb.lim_pmu_native, 1e-5);
    assert_limits_match("disc Exh vs BnB Pmu legacy", &s_disc_exh.lim_pmu_legacy, &s_disc_bnb.lim_pmu_legacy, 1e-5);
    assert_limits_match("disc Exh vs BnB injected", &s_disc_exh.lim_injected, &s_disc_bnb.lim_injected, 1e-5);
    assert_limits_match("disc Exh vs BnB blind", &s_disc_exh.lim_blind, &s_disc_bnb.lim_blind, 1e-5);
    assert_sp_match("disc Exh vs BnB sp", &s_disc_exh.sp_at_median, &s_disc_bnb.sp_at_median, 1e-5);
    assert_sig_match("disc Exh vs BnB capped", &s_disc_exh.sig_capped, &s_disc_bnb.sig_capped, 1e-5);
    assert_sig_match("disc Exh vs BnB uncapped", &s_disc_exh.sig_uncapped, &s_disc_bnb.sig_uncapped, 1e-5);
    assert_sig_match("disc Exh vs BnB expected", &s_disc_exh.sig_expected, &s_disc_bnb.sig_expected, 1e-5);
}

#[test]
fn exact_parity_binned_stats_vs_generic_likelihood() {
    let m_exc = build_binned_model(28.0, 8.0, 20.0, 1.15);
    let m_def = build_binned_model(12.0, 5.0, 20.0, 1.10);

    let limit_cases = [
        ("CLs qtilde=1", LimitsOptions::default()),
        (
            "CLs qtilde=0",
            LimitsOptions {
                qtilde: false,
                ..LimitsOptions::default()
            },
        ),
        (
            "Pmu qtilde=1 native",
            LimitsOptions {
                rule: LimitRule::Pmu,
                legacy_pmu_compat: false,
                ..LimitsOptions::default()
            },
        ),
        (
            "Pmu qtilde=1 legacy",
            LimitsOptions {
                rule: LimitRule::Pmu,
                legacy_pmu_compat: true,
                ..LimitsOptions::default()
            },
        ),
        (
            "Pmu qtilde=0 native",
            LimitsOptions {
                rule: LimitRule::Pmu,
                qtilde: false,
                legacy_pmu_compat: false,
                ..LimitsOptions::default()
            },
        ),
        (
            "CLs mu0=1.5",
            LimitsOptions {
                signal_for_expected: 1.5,
                ..LimitsOptions::default()
            },
        ),
        (
            "Pmu mu0=0.1 CL=0.90 native",
            LimitsOptions {
                cl: 0.90,
                rule: LimitRule::Pmu,
                signal_for_expected: 0.1,
                legacy_pmu_compat: false,
                ..LimitsOptions::default()
            },
        ),
        (
            "blind",
            LimitsOptions {
                blind: true,
                ..LimitsOptions::default()
            },
        ),
        (
            "expected_only",
            LimitsOptions {
                expected_only: true,
                ..LimitsOptions::default()
            },
        ),
        (
            "observed_only",
            LimitsOptions {
                observed_only: true,
                ..LimitsOptions::default()
            },
        ),
    ];

    for (name, opts) in &limit_cases {
        let a = limits_with(&m_exc, opts, &quiet).unwrap();
        let b = asymptotic_limits_generic(&m_exc, opts, &quiet).unwrap();
        assert_limits_match(&format!("binned exc {name}"), &a, &b, 1e-12);
    }

    // Legacy stats::limits vs limits_with on default postfit both
    let legacy_lim = limits(&m_exc, 0.95, false, true, &quiet).unwrap();
    let gen_lim = asymptotic_limits_generic(&m_exc, &LimitsOptions::default(), &quiet).unwrap();
    assert_limits_match("binned legacy limits vs generic", &legacy_lim, &gen_lim, 1e-12);

    // Single-point parity across CLs, Pmu, qtilde=0/1, signal_for_expected
    for (name, opts) in [
        ("sp CLs q1", LimitsOptions::default()),
        (
            "sp CLs q0",
            LimitsOptions {
                qtilde: false,
                ..LimitsOptions::default()
            },
        ),
        (
            "sp Pmu q1",
            LimitsOptions {
                rule: LimitRule::Pmu,
                ..LimitsOptions::default()
            },
        ),
        (
            "sp CLs mu0=1.0",
            LimitsOptions {
                signal_for_expected: 1.0,
                ..LimitsOptions::default()
            },
        ),
    ] {
        let a = single_point(&m_exc, 2.0, &opts, &quiet).unwrap();
        let b = single_point_generic(&m_exc, 2.0, &opts, &quiet).unwrap();
        assert_sp_match(&format!("binned {name}"), &a, &b, 1e-12);
    }

    // cls_with vs cls_at_r & pmu_at_r parity
    let asimov = hep_combine::stats::asimov_background(&m_def, false, &quiet);
    let m_def_neg = m_def.allow_negative_poi();
    let mut pd_s = Profile::new(&m_def_neg);
    let mut pa_s = Profile::new(&asimov);
    let mut pd_g = ProfileCache::new(&m_def_neg).unwrap();
    let mut pa_g = ProfileCache::new(&asimov).unwrap();
    for qtilde in [true, false] {
        let (c1, p1, b1) = cls_with(&mut pd_s, &mut pa_s, 1.2, qtilde);
        let (c2, p2, b2) = cls_at_r(&mut pd_g, &mut pa_g, 1.2, qtilde);
        assert_exact("cls parity", c1, c2, 1e-12);
        assert_exact("pmu parity", p1, p2, 1e-12);
        assert_exact("clb parity", b1, b2, 1e-12);
        let pmu_direct = pmu_at_r(&mut pd_g, Some(&mut pa_g), 1.2, qtilde);
        assert_exact("pmu_at_r parity", p1, pmu_direct, 1e-12);
    }

    // Significance parity (capped, uncapped excess & deficit, expected, non-zero null)
    for (m_tag, m) in [("exc", &m_exc), ("def", &m_def)] {
        for (name, opts) in [
            ("capped", SignificanceOptions::default()),
            (
                "uncapped",
                SignificanceOptions {
                    uncapped: true,
                    ..SignificanceOptions::default()
                },
            ),
            (
                "expected",
                SignificanceOptions {
                    expected: true,
                    expect_signal: 1.5,
                    ..SignificanceOptions::default()
                },
            ),
            (
                "null=0.5 uncapped",
                SignificanceOptions {
                    uncapped: true,
                    signal_for_significance: 0.5,
                    ..SignificanceOptions::default()
                },
            ),
        ] {
            let a = significance_with(m, &opts, &quiet).unwrap();
            let b = significance_generic(m, &opts, &quiet).unwrap();
            assert_sig_match(&format!("binned {m_tag} {name}"), &a, &b, 1e-12);
        }
    }

    // ULP guard check: deficit capped significance must be exact 0.0 / p = 0.5
    let def_cap = significance_generic(&m_def, &SignificanceOptions::default(), &quiet).unwrap();
    assert_eq!(def_cap.significance, 0.0);
    assert_eq!(def_cap.q0, 0.0);
    assert_eq!(def_cap.pvalue, 0.5);
    let def_unc = significance_generic(
        &m_def,
        &SignificanceOptions {
            uncapped: true,
            ..SignificanceOptions::default()
        },
        &quiet,
    )
    .unwrap();
    assert!(def_unc.significance < -1.0 && def_unc.pvalue > 0.8);
}

#[test]
fn exact_parity_parametric_vs_generic_likelihood() {
    let m_exc = build_parametric_model(0.7);
    let m_def = build_parametric_model(0.0);

    for (name, opts) in [
        ("CLs qtilde=1", LimitsOptions::default()),
        (
            "CLs qtilde=0",
            LimitsOptions {
                qtilde: false,
                ..LimitsOptions::default()
            },
        ),
        (
            "Pmu qtilde=1 native",
            LimitsOptions {
                rule: LimitRule::Pmu,
                legacy_pmu_compat: false,
                ..LimitsOptions::default()
            },
        ),
        (
            "Pmu qtilde=1 legacy",
            LimitsOptions {
                rule: LimitRule::Pmu,
                legacy_pmu_compat: true,
                ..LimitsOptions::default()
            },
        ),
        (
            "CLs mu0=1.5",
            LimitsOptions {
                signal_for_expected: 1.5,
                ..LimitsOptions::default()
            },
        ),
        (
            "Pmu mu0=0.05 CL=0.90 native",
            LimitsOptions {
                cl: 0.90,
                rule: LimitRule::Pmu,
                signal_for_expected: 0.05,
                legacy_pmu_compat: false,
                blind: true,
                ..LimitsOptions::default()
            },
        ),
        (
            "blind",
            LimitsOptions {
                blind: true,
                ..LimitsOptions::default()
            },
        ),
    ] {
        let a = asymptotic_limits_parametric(&m_exc, &opts, &quiet).unwrap();
        let b = asymptotic_limits_generic(&m_exc, &opts, &quiet).unwrap();
        assert_limits_match(&format!("parametric {name}"), &a, &b, 1e-12);
    }

    for (tag, m) in [("exc", &m_exc), ("zero", &m_def)] {
        for (name, opts) in [
            ("capped", SignificanceOptions::default()),
            (
                "uncapped",
                SignificanceOptions {
                    uncapped: true,
                    ..SignificanceOptions::default()
                },
            ),
            (
                "expected",
                SignificanceOptions {
                    expected: true,
                    expect_signal: 1.0,
                    ..SignificanceOptions::default()
                },
            ),
            (
                "null=0.5 uncapped",
                SignificanceOptions {
                    uncapped: true,
                    signal_for_significance: 0.5,
                    ..SignificanceOptions::default()
                },
            ),
        ] {
            let a = significance_parametric(m, &opts, &quiet).unwrap();
            let b = significance_generic(m, &opts, &quiet).unwrap();
            assert_sig_match(&format!("parametric {tag} {name}"), &a, &b, 1e-12);
        }
    }

    // Zero-signal dataset capped significance must hit exact 0.0 / 0.5 via ULP guard
    let s0 = significance_generic(&m_def, &SignificanceOptions::default(), &quiet).unwrap();
    assert_eq!(s0.significance, 0.0);
    assert_eq!(s0.q0, 0.0);
    assert_eq!(s0.pvalue, 0.5);
}

#[test]
fn exact_parity_discrete_exhaustive_and_branch_and_bound_through_trait() {
    let m1 = build_discrete_model(0.7);
    let m2 = build_two_category_discrete_model();

    // 1. Exact < 1e-12 parity between `envelope_limits`/`envelope_significance` and generic
    //    `likelihood::*` for BOTH Exhaustive and BranchAndBound!
    for strategy in [EnvelopeStrategy::Exhaustive, EnvelopeStrategy::BranchAndBound] {
        let wrapped = m1.with_strategy(strategy);
        for (name, opts) in [
            ("CLs qtilde=1", LimitsOptions::default()),
            (
                "CLs qtilde=0",
                LimitsOptions {
                    qtilde: false,
                    ..LimitsOptions::default()
                },
            ),
            (
                "Pmu qtilde=1 native",
                LimitsOptions {
                    rule: LimitRule::Pmu,
                    legacy_pmu_compat: false,
                    ..LimitsOptions::default()
                },
            ),
            (
                "Pmu qtilde=1 legacy",
                LimitsOptions {
                    rule: LimitRule::Pmu,
                    legacy_pmu_compat: true,
                    ..LimitsOptions::default()
                },
            ),
            (
                "CLs mu0=1.2",
                LimitsOptions {
                    signal_for_expected: 1.2,
                    blind: true,
                    ..LimitsOptions::default()
                },
            ),
        ] {
            let a = envelope_limits(&m1, &opts, strategy, &quiet).unwrap();
            let b = asymptotic_limits_generic(&wrapped, &opts, &quiet).unwrap();
            assert_limits_match(&format!("discrete {strategy:?} {name}"), &a, &b, 1e-12);
        }

        for (name, opts) in [
            ("capped", SignificanceOptions::default()),
            (
                "uncapped",
                SignificanceOptions {
                    uncapped: true,
                    ..SignificanceOptions::default()
                },
            ),
            (
                "expected",
                SignificanceOptions {
                    expected: true,
                    expect_signal: 1.0,
                    ..SignificanceOptions::default()
                },
            ),
        ] {
            let a = envelope_significance(&m1, &opts, strategy, &quiet).unwrap();
            let b = significance_generic(&wrapped, &opts, &quiet).unwrap();
            assert_sig_match(&format!("discrete {strategy:?} {name}"), &a, &b, 1e-12);
        }
    }

    // 2. Multi-category 2-slot model (4 combos): Exhaustive vs BranchAndBound through the trait
    let w_exh = m2.with_strategy(EnvelopeStrategy::Exhaustive);
    let w_bnb = m2.with_strategy(EnvelopeStrategy::BranchAndBound);

    let lim_exh = asymptotic_limits_generic(&w_exh, &LimitsOptions::default(), &quiet).unwrap();
    let lim_bnb = asymptotic_limits_generic(&w_bnb, &LimitsOptions::default(), &quiet).unwrap();
    assert_limits_match("2-cat Exh vs BnB limits", &lim_exh, &lim_bnb, 1e-5);

    let sig_exh = significance_generic(&w_exh, &SignificanceOptions::default(), &quiet).unwrap();
    let sig_bnb = significance_generic(&w_bnb, &SignificanceOptions::default(), &quiet).unwrap();
    assert_sig_match("2-cat Exh vs BnB significance", &sig_exh, &sig_bnb, 1e-5);

    let sp_exh =
        single_point_generic(&w_exh, lim_exh.expected[2], &LimitsOptions::default(), &quiet)
            .unwrap();
    let sp_bnb =
        single_point_generic(&w_bnb, lim_exh.expected[2], &LimitsOptions::default(), &quiet)
            .unwrap();
    assert_sp_match("2-cat Exh vs BnB singlePoint", &sp_exh, &sp_bnb, 1e-5);
}

#[test]
fn cross_kernel_binned_vs_embedded_parametric_equivalence_via_trait() {
    // Wrap the exact same binned `Model` inside a `ParametricModel::add_binned_template` and run
    // the exact same generic `run_inference` helper on both distinct concrete types!
    let binned = build_binned_model(30.0, 8.0, 20.0, 1.12);
    let mut embedded = ParametricModel::new();
    embedded.add_binned_template("ch1_tmpl", binned.clone()).unwrap();

    let s_binned = run_inference("raw_binned", &binned);
    let s_embed = run_inference("embedded_binned_template", &embedded);

    assert_limits_match("cross-kernel CLs q1", &s_binned.lim_cls_q1, &s_embed.lim_cls_q1, 1e-5);
    assert_limits_match("cross-kernel CLs q0", &s_binned.lim_cls_q0, &s_embed.lim_cls_q0, 1e-5);
    assert_limits_match("cross-kernel Pmu native", &s_binned.lim_pmu_native, &s_embed.lim_pmu_native, 1e-5);
    assert_limits_match("cross-kernel Pmu legacy", &s_binned.lim_pmu_legacy, &s_embed.lim_pmu_legacy, 1e-5);
    assert_limits_match("cross-kernel injected", &s_binned.lim_injected, &s_embed.lim_injected, 1e-5);
    assert_sp_match("cross-kernel singlePoint", &s_binned.sp_at_median, &s_embed.sp_at_median, 1e-5);
    assert_sig_match("cross-kernel sig capped", &s_binned.sig_capped, &s_embed.sig_capped, 1e-5);
    assert_sig_match("cross-kernel sig uncapped", &s_binned.sig_uncapped, &s_embed.sig_uncapped, 1e-5);
    assert_sig_match("cross-kernel sig expected", &s_binned.sig_expected, &s_embed.sig_expected, 1e-5);

    // Sanity check normal distribution math round-trips exported from `likelihood`
    for p in [0.025, 0.16, 0.5, 0.84, 0.975] {
        let z = norm_ppf(p);
        assert_exact("norm_cdf(norm_ppf(p))", norm_cdf(z), p, 1e-10);
        assert_exact("norm_sf(norm_isf(p))", norm_sf(norm_isf(p)), p, 1e-10);
    }
}
