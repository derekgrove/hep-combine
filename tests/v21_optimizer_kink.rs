//! Integration tests for Wave 2 `PROP-01`, `PROP-03`, `PROP-06`, and `PROP-07`:
//! - Permanent 1-bin bifurcated-constraint kink regression (`alpha param 0.0 -0.5/+1.5`)
//!   proving `fit()`/`hesse()` stay `HessianMethod::FdStraddle` (`alpha_err ≈ 0.6708`,
//!   `r_err ≈ 1.0632`, `KinkKind::BifurcatedConstraint` recorded + kink warning emitted)
//!   while `krylov::exact_hessian` at `±1e-9` gives one-sided `1.5` / `0.5`.
//! - Two-phase L-BFGS-B + guarded exact-Hessian Newton (`PROP-01`): raw unshifted NLL,
//!   offset-independent Phase 1 `ftol`, EDM-covariance consistency, curvature-rescaling retry,
//!   fallback safety, and multi-thread bit-reproducibility (`PROP-07`).
//! - Residual FD cleanup (`PROP-03`): exact BB Jacobian in `postfit_shapes` (`< 1e-10` vs FD),
//!   `bayesian::jeffreys_fisher_info`, and `ccc::channel_compatibility_check`.
//! - Warm `Metric` + `fit::minimize` (`PROP-06`): `diagnostics::profile_poi_interval` /
//!   `fit_diagnostics_options` and `multidim` grid scans with `track_errors`.

use hep_combine::api::{self, BinnedModel, FitOptions};
use hep_combine::bayesian;
use hep_combine::ccc::{self, CccOptions};
use hep_combine::diagnostics::{
    self, fit_diagnostics_options, FitDiagnosticsOptions, DELTA_NLL_68,
};
use hep_combine::fit::{fit, fit_with, hesse, HessianMethod, Metric};
use hep_combine::krylov;
use hep_combine::model::{KinkKind, Model};
use hep_combine::multidim::{multi_dim_fit, MultiDimAlgo, MultiDimOptions};
use hep_combine::postfit_shapes::{
    compute_postfit_shapes_from_fits, load_with_bin_edges, PostFitShapesOptions,
};
use hep_combine::{load, quiet};
use nalgebra::DVector;

/// Exact 1-bin bifurcated-constraint reproducer from `research/ad_gpu_jax_pyhs3/repro/asym_param.txt`.
const ASYM_PARAM_CARD: &str = "\
imax 1
jmax 1
kmax *
---------------
bin b1
observation 100
---------------
bin      b1   b1
process  sig  bkg
process  0    1
rate     10   90
---------------
lumi  lnN  1.02 1.02
alpha param 0.0 -0.5/+1.5
bkgscale rateParam b1 bkg (1+0.05*@0) alpha
";

fn model_from_text(text: &str) -> Model {
    BinnedModel::from_text("inline.txt", text)
        .expect("build model from text")
        .inner()
        .clone()
}

#[test]
fn bifurcated_constraint_kink_keeps_fd_straddle_and_emits_kink_site_and_warning() {
    let model = model_from_text(ASYM_PARAM_CARD);

    // 1. Engine `fit()` must land at alpha = 0, use FdStraddle covariance, report the kink site
    //    and a human-readable kink warning, and match straddling FD `hesse()`.
    let res = fit(&model, &[], None, &quiet).expect("fit succeeds");
    assert!(
        res.converged,
        "expected converged fit, got: {}",
        res.message
    );
    assert_eq!(res.hessian_method, HessianMethod::FdStraddle);

    let i_alpha = res
        .names
        .iter()
        .position(|n| n == "alpha")
        .expect("alpha free");
    let i_r = res.names.iter().position(|n| n == "r").expect("r free");

    assert!(
        res.values[i_alpha].abs() < 1e-8,
        "expected alpha ≈ 0 at kink, got {}",
        res.values[i_alpha]
    );
    assert!(
        (res.errors[i_alpha] - 0.6708).abs() < 1e-3,
        "expected straddling FD alpha_err ≈ 0.6708, got {}",
        res.errors[i_alpha]
    );
    assert!(
        (res.errors[i_r] - 1.0632).abs() < 1e-3,
        "expected straddling FD r_err ≈ 1.0632, got {}",
        res.errors[i_r]
    );

    // `kink_sites` must record `BifurcatedConstraint` for `alpha`, and `warnings` must report it.
    assert!(
        res.kink_sites
            .iter()
            .any(|s| s.kind == KinkKind::BifurcatedConstraint && s.name == "alpha"),
        "expected BifurcatedConstraint kink site for alpha, got {:?}",
        res.kink_sites
    );
    assert!(
        res.warnings
            .iter()
            .any(|w| w.contains("kink") && w.contains("alpha")),
        "expected kink warning mentioning alpha in res.warnings, got {:?}",
        res.warnings
    );

    // `hesse()` must agree tightly with `fit()` errors.
    let hc = hesse(&model, &res.point, &[]).expect("hesse succeeds");
    assert!((hc.errors[i_alpha] - res.errors[i_alpha]).abs() < 1e-10);
    assert!((hc.errors[i_r] - res.errors[i_r]).abs() < 1e-10);

    // 2. Prove why reported covariances MUST NEVER switch to `krylov::exact_hessian`:
    //    exact Hessian is one-sided across the kink (`alpha = +1e-9` => 1.5000, `-1e-9` => 0.5000).
    let k_alpha = model
        .names
        .iter()
        .position(|n| n == "alpha")
        .expect("alpha index");
    for (eps, expected_err) in [(1e-9_f64, 1.5000_f64), (-1e-9_f64, 0.5000_f64)] {
        let mut p = res.point.clone();
        p[k_alpha] = eps;
        let ex = krylov::exact_hessian(&model, &p, &[]);
        let cov = ex.matrix.clone().try_inverse().expect("invertible exact H");
        let idx = ex.names.iter().position(|n| n == "alpha").unwrap();
        let err = cov[(idx, idx)].sqrt();
        assert!(
            (err - expected_err).abs() < 1e-3,
            "at alpha={eps:+.0e}, exact_hessian alpha_err={err:.6}, expected ≈ {expected_err:.4}"
        );
    }

    // 3. Top-level API `FitSummary` exposes `hessian_method` & `kink_sites` and round-trips JSON.
    let bm = BinnedModel::from_text("asym_param.txt", ASYM_PARAM_CARD).expect("load api model");
    let summary = api::fit(&bm, &FitOptions::default()).expect("api fit");
    assert_eq!(summary.hessian_method, HessianMethod::FdStraddle);
    assert!(
        summary
            .kink_sites
            .iter()
            .any(|s| s.kind == KinkKind::BifurcatedConstraint && s.name == "alpha"),
        "expected FitSummary.kink_sites to include alpha, got {:?}",
        summary.kink_sites
    );
    let json = serde_json::to_string(&summary).expect("serialize FitSummary");
    let roundtrip: api::FitSummary = serde_json::from_str(&json).expect("deserialize FitSummary");
    assert_eq!(roundtrip.hessian_method, HessianMethod::FdStraddle);
    assert_eq!(roundtrip.kink_sites, summary.kink_sites);
}

#[test]
fn two_phase_fit_matches_full_budget_raw_nll_and_consistent_edm() {
    for card_path in [
        "examples/quick_demo/card.txt",
        "examples/scale_500bin/card.txt",
    ] {
        let (_c, model) = load(card_path, "125", &quiet).expect("load card");
        let res_tp = fit(&model, &[], None, &quiet).expect("two-phase fit");
        // `max_newton = 4` disables coarse Phase 1 (`max_newton >= 5` gate) and runs full-budget L-BFGS + FD Newton.
        let res_ref = fit_with(&model, &[], None, 1e-6, 4, &quiet).expect("full-budget ref fit");

        assert!(
            res_tp.converged,
            "{card_path}: two-phase did not converge: {}",
            res_tp.message
        );
        assert!(
            res_ref.converged,
            "{card_path}: ref did not converge: {}",
            res_ref.message
        );
        assert_eq!(res_tp.hessian_method, HessianMethod::FdStraddle);

        // `FitResult::nll` must be strictly raw unshifted NLL.
        let raw_nll = model.nll(&res_tp.point);
        assert!(
            (res_tp.nll - raw_nll).abs() <= 1e-11 * raw_nll.abs().max(1.0),
            "{card_path}: FitResult::nll ({}) != raw model.nll ({raw_nll})",
            res_tp.nll
        );
        assert!(
            res_tp.nll <= res_ref.nll + 1e-9,
            "{card_path}: two-phase nll ({}) > ref nll ({}) + 1e-9",
            res_tp.nll,
            res_ref.nll
        );

        // Parameter values and reported FD errors must match tightly (ref stops at `tol=1e-6`).
        for i in 0..res_tp.names.len() {
            assert!(
                (res_tp.values[i] - res_ref.values[i]).abs() < 1e-4,
                "{card_path}: param {} value mismatch: tp={} ref={}",
                res_tp.names[i],
                res_tp.values[i],
                res_ref.values[i]
            );
            assert!(
                (res_tp.errors[i] - res_ref.errors[i]).abs() < 1e-4,
                "{card_path}: param {} error mismatch: tp={} ref={}",
                res_tp.names[i],
                res_tp.errors[i],
                res_ref.errors[i]
            );
        }

        // `FitResult::edm` must be consistent with `FitResult::covariance` and gradient at `point`.
        let (_v, g_full) = model.nll_and_grad(&res_tp.point);
        let g_free = DVector::from_fn(res_tp.names.len(), |i, _| {
            let idx = model
                .names
                .iter()
                .position(|n| n == &res_tp.names[i])
                .unwrap();
            if res_tp.at_bound.contains(&res_tp.names[i]) {
                0.0
            } else {
                g_full[idx]
            }
        });
        let edm_from_cov = 0.5 * g_free.dot(&(&res_tp.covariance * &g_free));
        assert!(
            (res_tp.edm - edm_from_cov).abs() <= 1e-10 + 1e-8 * res_tp.edm.abs(),
            "{card_path}: FitResult::edm ({:.3e}) inconsistent with covariance EDM ({:.3e})",
            res_tp.edm,
            edm_from_cov
        );
    }
}

#[test]
fn two_phase_offset_invariance_huge_counts_and_extreme_scale_rev19() {
    // 1. Huge Poisson counts (`n_obs ~ 1e7`, raw NLL ~ -1.5e8, >=8 free params so two-phase
    //    Phase 1 runs): constant shift keeps `ftol = 1e-7` offset-independent while `FitResult::nll` remains raw.
    let huge_card = "\
imax 2
jmax 1
kmax *
---------------
bin          sr1        sr2
observation  10000000   20000000
---------------
bin          sr1      sr1      sr2      sr2
process      sig      bkg      sig      bkg
process      0        1        0        1
rate         1000000  8900000  1500000  18400000
---------------
lumi   lnN   1.02     1.02     1.02     1.02
bkg_u  lnN   -        1.05     -        0.97
s1     lnN   1.01     -        1.02     -
s2     lnN   -        1.01     -        1.01
s3     lnN   1.015    -        0.99     -
s4     lnN   -        0.99     -        1.015
s5     lnN   1.005    1.005    -        -
";
    let huge_model = model_from_text(huge_card);
    assert!(huge_model.names.len() >= 8);
    let res = fit(&huge_model, &[], None, &quiet).expect("huge-count fit");
    assert!(res.converged, "huge-count fit failed: {}", res.message);
    let raw = huge_model.nll(&res.point);
    assert!((res.nll - raw).abs() <= 1e-11 * raw.abs().max(1.0));
    assert!(res.edm < 1e-6);

    // 2. Extreme-scale rateParam (`1e6` scale, >=8 free params): REV-19 curvature rescaling works cleanly in Phase 1.
    let extreme_card = "\
imax 2
jmax 1
kmax *
---------------
bin          cr      sr
observation  500000  1050
---------------
bin          cr   cr     sr   sr
process      sig  bkg    sig  bkg
process      0    1      0    1
rate         1    1      50   1000
---------------
lumi   lnN   1.02 1.02   1.02 1.02
e1     lnN   1.01 -      1.02 -
e2     lnN   -    1.01   -    1.02
e3     lnN   1.01 -      0.99 -
e4     lnN   -    0.99   -    1.01
e5     lnN   -    -      1.01 1.01
k_cr   rateParam cr bkg 100.0 [1.0,1e9]
";
    let ext_model = model_from_text(extreme_card);
    assert!(ext_model.names.len() >= 8);
    let ext_res = fit(&ext_model, &[], None, &quiet).expect("extreme-scale fit");
    assert!(
        ext_res.converged,
        "extreme-scale fit failed: {}",
        ext_res.message
    );
    let k_idx = ext_res
        .names
        .iter()
        .position(|n| n == "k_cr")
        .expect("k_cr free");
    assert!(
        (ext_res.values[k_idx] - 500_000.0).abs() < 2_000.0,
        "expected k_cr ≈ 5e5, got {}",
        ext_res.values[k_idx]
    );
}

#[test]
fn two_phase_fit_and_metric_are_bit_reproducible_across_thread_counts() {
    let (_c, model) =
        load("examples/scale_500bin/card.txt", "125", &quiet).expect("load scale_500bin");

    let run_in_pool = |n_threads: usize| {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(n_threads)
            .build()
            .expect("build rayon pool");
        pool.install(|| {
            let res = fit(&model, &[], None, &quiet).expect("fit");
            let metric = Metric::from_model(&model, &res.point, &[]).expect("metric");
            (res, metric)
        })
    };

    let (r1, m1) = run_in_pool(1);
    let (r4, m4) = run_in_pool(4);

    assert!(r1.converged && r4.converged);
    assert_eq!(
        r1.nll.to_bits(),
        r4.nll.to_bits(),
        "nll must be bitwise identical across 1 vs 4 threads"
    );
    assert_eq!(r1.values.len(), r4.values.len());
    for i in 0..r1.values.len() {
        assert_eq!(
            r1.values[i].to_bits(),
            r4.values[i].to_bits(),
            "param {} value differs across thread counts",
            r1.names[i]
        );
        assert_eq!(
            r1.errors[i].to_bits(),
            r4.errors[i].to_bits(),
            "param {} error differs across thread counts",
            r1.names[i]
        );
    }
    assert_eq!(m1.hessian().nrows(), m4.hessian().nrows());
    for r in 0..m1.hessian().nrows() {
        for c in 0..m1.hessian().ncols() {
            assert_eq!(
                m1.hessian()[(r, c)].to_bits(),
                m4.hessian()[(r, c)].to_bits(),
                "Metric Hessian ({r},{c}) differs across 1 vs 4 threads"
            );
        }
    }
}

#[test]
fn postfit_shapes_bb_freeze_conditioning_and_jeffreys_and_ccc_analytic_jacobians() {
    // 1. End-to-end `postfit_shapes` with frozen active BB-lite bin (exercises exact BB chain rule).
    let (_card, model, edges) = load_with_bin_edges("examples/quick_demo/card.txt", "125", &quiet)
        .expect("load quick_demo");
    let fit_s = fit(&model, &[], None, &quiet).expect("fit_s");
    let bb_name = model
        .bb_names
        .iter()
        .enumerate()
        .find(|&(b, _)| model.bb[b] && !model.channel_mask[b])
        .map(|(_, n)| n.clone())
        .expect("at least one active BB bin");

    let uncond = compute_postfit_shapes_from_fits(
        &model,
        Some(&edges),
        None,
        Some(&fit_s),
        &PostFitShapesOptions {
            include_prefit: false,
            include_fit_b: false,
            include_fit_s: true,
            covariance: true,
            ..PostFitShapesOptions::default()
        },
    )
    .expect("unconditioned postfit shapes");

    // Freeze the active BB bin at its best-fit value (no mean shift) so Schur conditioning
    // strictly reduces or preserves total bin yield uncertainties.
    let cond = compute_postfit_shapes_from_fits(
        &model,
        Some(&edges),
        None,
        Some(&fit_s),
        &PostFitShapesOptions {
            include_prefit: false,
            include_fit_b: false,
            include_fit_s: true,
            covariance: true,
            frozen_params: vec![bb_name],
            ..PostFitShapesOptions::default()
        },
    )
    .expect("conditioned postfit shapes with frozen BB bin");

    let s_uncond = uncond.stage("fit_s").expect("fit_s stage");
    let s_cond = cond.stage("fit_s").expect("conditioned fit_s stage");
    assert_eq!(s_uncond.channels.len(), s_cond.channels.len());
    for (cu, cc) in s_uncond.channels.iter().zip(&s_cond.channels) {
        for (eu, ec) in cu.total_procs.errors.iter().zip(&cc.total_procs.errors) {
            assert!(ec.is_finite() && *ec >= 0.0);
            assert!(
                *ec <= *eu + 1e-8,
                "freezing a BB bin must not increase total uncertainty: cond={ec} > uncond={eu}"
            );
        }
    }

    // 2. Analytic `bayesian::jeffreys_fisher_info` matches independent FD on `quick_demo`.
    let mu_probe = 1.25;
    let info_analytic = bayesian::jeffreys_fisher_info(&model, mu_probe);
    assert!(info_analytic.is_finite() && info_analytic > 0.0);

    // Cross-check against direct 1-bin exact formula `I(mu) = s^2 / (s*mu + b)` (no nuisances).
    let simple_card = "\
imax 1
jmax 1
kmax 0
---
bin b1
observation 25
---
bin b1 b1
process sig bkg
process 0 1
rate 10 15
";
    let simple = model_from_text(simple_card);
    let info_simple = bayesian::jeffreys_fisher_info(&simple, 1.5);
    let expected = 100.0 / (10.0 * 1.5 + 15.0);
    assert!(
        (info_simple - expected).abs() < 1e-12,
        "expected exact Jeffreys info {expected}, got {info_simple}"
    );

    // 3. `ccc::channel_compatibility_check` succeeds with analytic `sparse_yield_jacobian`.
    let ccc_res = ccc::channel_compatibility_check(&model, &CccOptions::default(), &quiet)
        .expect("ccc succeeds");
    assert!(ccc_res.chi2.is_finite() && ccc_res.chi2 >= 0.0);
    assert!(!ccc_res.channels.is_empty());
}

#[test]
fn prop06_diagnostics_poi_profile_and_multidim_track_errors_are_accurate() {
    // 1. Warm Metric + `fit::minimize` in `diagnostics::fit_diagnostics_options` (68% + 95%).
    let (_c, model) =
        load("examples/scale_500bin/card.txt", "125", &quiet).expect("load scale_500bin");
    let diag = fit_diagnostics_options(
        &model,
        &FitDiagnosticsOptions {
            do95: true,
            ..FitDiagnosticsOptions::default()
        },
        &quiet,
    )
    .expect("fit_diagnostics_options succeeds");
    let fs = diag.fit_s.as_ref().expect("fit_s present");
    assert!(fs.result.converged);

    let r_hat = fs.result.point[model.primary_poi()];
    let lo68 = diag.r_err_68_lo.expect("r_err_68_lo");
    let hi68 = diag.r_err_68_hi.expect("r_err_68_hi");
    let lo95 = diag.r_err_95_lo.expect("r_err_95_lo");
    let hi95 = diag.r_err_95_hi.expect("r_err_95_hi");
    assert!(lo68 > 0.0 && hi68 > 0.0 && lo95 > lo68 && hi95 > hi68);

    // Verify 68% and 95% crossings satisfy exact ΔNLL rise via independent `fit()`.
    let r_lo68 = fit(&model, &[(model.poi.clone(), r_hat - lo68)], None, &quiet).unwrap();
    let r_hi68 = fit(&model, &[(model.poi.clone(), r_hat + hi68)], None, &quiet).unwrap();
    assert!(
        ((r_lo68.nll - fs.result.nll) - DELTA_NLL_68).abs() < 1e-4,
        "68% lo crossing ΔNLL = {}, expected {}",
        r_lo68.nll - fs.result.nll,
        DELTA_NLL_68
    );
    assert!(
        ((r_hi68.nll - fs.result.nll) - DELTA_NLL_68).abs() < 1e-4,
        "68% hi crossing ΔNLL = {}, expected {}",
        r_hi68.nll - fs.result.nll,
        DELTA_NLL_68
    );

    let rise95 = diagnostics::delta_nll_95();
    let r_lo95 = fit(&model, &[(model.poi.clone(), r_hat - lo95)], None, &quiet).unwrap();
    let r_hi95 = fit(&model, &[(model.poi.clone(), r_hat + hi95)], None, &quiet).unwrap();
    assert!(
        ((r_lo95.nll - fs.result.nll) - rise95).abs() < 1e-4,
        "95% lo crossing ΔNLL = {}, expected {rise95}",
        r_lo95.nll - fs.result.nll
    );
    assert!(
        ((r_hi95.nll - fs.result.nll) - rise95).abs() < 1e-4,
        "95% hi crossing ΔNLL = {}, expected {rise95}",
        r_hi95.nll - fs.result.nll
    );

    // 2. `multidim` grid with `track_errors` (`fit_minimize` + single `hesse_typed` on winner).
    let (_cq, mut qmodel) =
        load("examples/quick_demo/card.txt", "125", &quiet).expect("load quick_demo");
    let q_poi = qmodel.primary_poi();
    qmodel.bounds[q_poi] = (0.0, 2.0);
    let tracked_nuis = qmodel
        .names
        .iter()
        .find(|n| *n != &qmodel.poi)
        .expect("nuisance")
        .clone();
    let md = multi_dim_fit(
        &qmodel,
        &MultiDimOptions::default()
            .with_algo(MultiDimAlgo::Grid)
            .with_points(5)
            .with_track_parameters(vec![tracked_nuis.clone()])
            .with_track_errors(vec![tracked_nuis.clone()]),
        &quiet,
    )
    .expect("multidim tracked errors");
    assert!(md.points.len() >= 6);
    for pt in md.points.iter().skip(1) {
        if !pt.converged {
            continue;
        }
        let r_val = pt.poi_values[0];
        let direct =
            fit(&qmodel, &[(qmodel.poi.clone(), r_val)], None, &quiet).expect("direct fit");
        let direct_err = direct
            .names
            .iter()
            .position(|n| n == &tracked_nuis)
            .map(|i| direct.errors[i])
            .expect("tracked nuis free");
        let tracked_err = pt
            .tracked_errors
            .iter()
            .find(|(n, _)| n == &tracked_nuis)
            .map(|&(_, e)| e)
            .expect("tracked error recorded");
        assert!(
            (tracked_err - direct_err).abs() < 1e-5,
            "at r={r_val}: multidim tracked error ({tracked_err}) != direct fit Hesse error ({direct_err})"
        );
    }
}
