//! Comprehensive Wave 5 R&D verification suite (`15_rnd_beyond_combine.md §§2, 6`):
//! 1. Exact full Hessian (`krylov::exact_hessian`, `krylov::exact_hessian_full`) vs central FD
//!    (`< 1e-8` max entrywise error) across `lnN`, `Template` morphing, `rateParam`, and
//!    `autoMCStats` Barlow–Beeston-lite (`GaussianBbLite` & `GammaBbLite`), plus `FactoredHessian`
//!    SPD, indefinite/singular fallback, and exact Schur-complement solves.
//! 2. One-solve `impacts_linear_exact` and exact-Hessian Newton-refined `impacts_linear_newton`
//!    (`ImpactApprox::LinearNewton`) vs exact `ImpactApprox::Profile` (`< 1e-5` closure with
//!    dramatically fewer evaluations, plus bound-hit fallback and multi-POI support).
//! 3. Predictor-corrector tangent continuation 1D and 2D scans (`scan_1d_predictor_corrector`,
//!    `multi_dim_fit_tangent`, `MultiDimOptions::tangent_continuation`) vs standard `MultiDimFit`:
//!    `< 1e-8` deltaNLL match across smooth profiles (`mean_evals_per_point <= 4.0`), across
//!    `|theta| = 1` template morphing kinks, active parameter bounds, and BB-lite bounds.
//! 4. Implicit differentiation (`differentiable::expected_significance_gradient`,
//!    `differentiable::fit_poi_gradient`) verified against central finite differences of full
//!    re-fits to `< 1e-6` relative across correlated `lnN`, `rateParam`, shape templates,
//!    active nuisance bounds, and `autoMCStats` (`GaussianBbLite` & `GammaBbLite`).

use nalgebra::{DMatrix, DVector};

use hep_combine::datacard;
use hep_combine::differentiable::{expected_significance_gradient, fit_poi_gradient};
use hep_combine::fit::{fit, fit_with, Rng};
use hep_combine::impacts::{
    impacts_for_poi, impacts_linear_exact, impacts_linear_newton, impacts_multi_poi, ImpactApprox,
};
use hep_combine::krylov::{exact_hessian, exact_hessian_full, FactoredHessian};
use hep_combine::model::{McStatModel, Model, Morph, Template, TemplateMode, YieldScale};
use hep_combine::multidim::{
    multi_dim_fit, multi_dim_fit_tangent, scan_1d_predictor_corrector, MultiDimAlgo,
    MultiDimOptions,
};
use hep_combine::stats::{significance_with, SignificanceOptions};

fn parse_model(text: &str) -> Model {
    let card = datacard::parse("wave5_rnd_test.txt", text).expect("valid test card");
    Model::new(&card, None).expect("valid test model")
}

/// High-accuracy central finite-difference Hessian of `model.nll_and_grad` using Richardson
/// extrapolation `(4 * D(h/2) - D(h)) / 3` so FD truncation error is $O(h^4) \ll 10^{-12}$.
fn central_fd_hessian(model: &Model, params: &[f64], free: &[usize], step: f64) -> DMatrix<f64> {
    let m = free.len();
    let mut h = DMatrix::zeros(m, m);
    let fd_col = |j: usize, eps: f64| -> Vec<f64> {
        let idx = free[j];
        let mut p_up = params.to_vec();
        let mut p_dn = params.to_vec();
        p_up[idx] += eps;
        p_dn[idx] -= eps;
        let denom = p_up[idx] - p_dn[idx];
        let (_, g_up) = model.nll_and_grad(&p_up);
        let (_, g_dn) = model.nll_and_grad(&p_dn);
        free.iter().map(|&k| (g_up[k] - g_dn[k]) / denom).collect()
    };
    for j in 0..m {
        let c1 = fd_col(j, step);
        let c2 = fd_col(j, 0.5 * step);
        for i in 0..m {
            h[(i, j)] = (4.0 * c2[i] - c1[i]) / 3.0;
        }
    }
    (&h + h.transpose()) * 0.5
}

/// Build a rich 4-bin model with correlated symmetric & asymmetric `lnN`, `Template` morphing,
/// `rateParam` + formula `rateParam`, and `autoMCStats` Barlow–Beeston-lite (`>= 8` free params
/// so rayon parallelism in `exact_hessian` is exercised).
fn rich_physics_model() -> Model {
    let card_txt = "\
imax 4
jmax 2
kmax *
bin          sr1      sr2      sr3      cr1
observation  95       140      72       210
bin          sr1      sr1      sr1      sr2      sr2      sr2      sr3      sr3      sr3      cr1      cr1      cr1
process      sig      bkgA     bkgB     sig      bkgA     bkgB     sig      bkgA     bkgB     sig      bkgA     bkgB
process      0        1        2        0        1        2        0        1        2        0        1        2
rate         18       45       25       26       75       32       12       38       20       2        140      65
lumi   lnN   1.025    1.025    1.025    1.025    1.025    1.025    1.025    1.025    1.025    1.025    1.025    1.025
jes    lnN   0.94/1.07 0.96/1.05 -      0.92/1.09 0.95/1.06 -      0.93/1.08 0.96/1.05 -      -        0.97/1.04 1.03
btag   lnN   1.04     0.97/1.04 0.92/1.09 1.05   0.98/1.03 0.91/1.10 1.03    0.97/1.04 0.93/1.08 -     1.02      0.94/1.07
pdf    lnN   1.03     1.02     -        1.03     1.02     -        1.03     1.02     -        1.03     1.02      -
trig   lnN   1.02     1.02     1.02     1.02     1.02     1.02     1.02     1.02     1.02     1.02     1.02      1.02
sh_nuis lnN  1.01     1.02     -        1.01     1.02     -        1.01     1.02     -        -        1.01      -
alpha  rateParam * bkgA 1.0 [0.3,3.0]
beta   rateParam sr2 bkgB (0.9+0.15*exp(0.25*@0)) alpha
alpha  param 1.0 0.25
";
    let mut model = parse_model(card_txt);

    // Add vertical morphing template across bkgA cells (indices 1, 4, 7, 10)
    let sh_idx = model.index("sh_nuis").unwrap();
    let bkg_a_tmpl = Template {
        cells: vec![1, 4, 7, 10],
        h0: vec![45.0, 75.0, 38.0, 140.0],
        morphs: vec![Morph {
            name: "sh_nuis".into(),
            param: sh_idx,
            scale: 1.0,
            region: 1.0,
            diff: vec![3.5, -2.5, 2.0, -3.0],
            sum: vec![0.6, -0.4, 0.5, -0.7],
        }],
        mode: TemplateMode::Density,
        log: false,
        integral: 298.0,
        err: vec![0.0; 4],
    };
    model.structure_mut().templates = vec![bkg_a_tmpl];
    // For Density template cells, rate holds the total template integral (298.0) so rate * f_b = h0_b
    for &c in &[1usize, 4, 7, 10] {
        model.structure_mut().rate[c] = 298.0;
    }

    // Enable autoMCStats BB-lite on all 4 bins with realistic relative MC errors
    model.bb = vec![true; 4];
    for i in 0..model.cells.len() {
        model.structure_mut().rel_err[i] = if model.is_signal[i] { 0.04 } else { 0.06 };
    }
    model
}

/// Pure counting multi-bin model with correlated asymmetric `lnN`, `rateParam`, and `autoMCStats`
/// (unit shape = 1 on every cell, so `rate[i]` is directly the cell's nominal bin yield).
fn multi_bin_counting_bb_model() -> Model {
    let card_txt = "\
imax 4
jmax 2
kmax *
bin          sr1      sr2      sr3      cr1
observation  62       98       44       155
bin          sr1      sr1      sr1      sr2      sr2      sr2      sr3      sr3      sr3      cr1      cr1      cr1
process      sig      bkgA     bkgB     sig      bkgA     bkgB     sig      bkgA     bkgB     sig      bkgA     bkgB
process      0        1        2        0        1        2        0        1        2        0        1        2
rate         14       30       16       22       48       22       9        22       12       1.5      105      45
lumi   lnN   1.03     1.03     1.03     1.03     1.03     1.03     1.03     1.03     1.03     1.03     1.03     1.03
jes    lnN   0.94/1.08 0.96/1.05 -      0.92/1.10 0.95/1.06 -      0.93/1.09 0.96/1.05 -      -        0.97/1.04 1.03
btag   lnN   1.04     0.97/1.04 0.91/1.10 1.05   0.98/1.03 0.90/1.11 1.03    0.97/1.04 0.92/1.09 -     1.02      0.93/1.08
normB  lnN   -        -        1.12     -        -        1.12     -        -        1.12     -        -        1.12
alpha  rateParam * bkgA 1.0 [0.2,4.0]
";
    let mut model = parse_model(card_txt);
    model.bb = vec![true; 4];
    for i in 0..model.cells.len() {
        model.structure_mut().rel_err[i] = if model.is_signal[i] { 0.05 } else { 0.07 };
    }
    model
}

fn assert_rel_close(got: f64, expected: f64, rel_tol: f64, abs_tol: f64, label: &str) {
    let diff = (got - expected).abs();
    let scale = got.abs().max(expected.abs());
    let limit = abs_tol.max(rel_tol * scale);
    assert!(
        diff <= limit,
        "{label}: got {got:.10e}, expected {expected:.10e}, diff={diff:.3e} > limit={limit:.3e}"
    );
}

// ============================================================================
// 1. Exact Full Hessian & FactoredHessian Tests (§2)
// ============================================================================

#[test]
fn exact_hessian_matches_fd_lnn_shape_rateparam_bblite() {
    for mc_mode in [McStatModel::GaussianBbLite, McStatModel::GammaBbLite] {
        let model = rich_physics_model().with_mc_stat_model(mc_mode);
        let mut p = model.initial.clone();
        // Mix inside asymmetric smoothstep (|theta|<0.5) and outside (|theta|>0.5), plus shape morphing
        p[model.index("lumi").unwrap()] = 0.18;
        p[model.index("jes").unwrap()] = -0.27;
        p[model.index("btag").unwrap()] = 0.72;
        p[model.index("pdf").unwrap()] = -0.35;
        p[model.index("trig").unwrap()] = 0.12;
        p[model.index("sh_nuis").unwrap()] = 0.41;
        p[model.index("alpha").unwrap()] = 1.08;
        p[model.index("r").unwrap()] = 1.15;

        // Free count is 8 (>= 8 -> exercises rayon parallel path!)
        let eh = exact_hessian(&model, &p, &[]);
        assert_eq!(eh.dim(), 8);
        assert_eq!(eh.hvps, 8);
        assert!(eh.is_finite());
        assert!(
            eh.max_asymmetry < 1e-11,
            "{mc_mode:?}: exact Hessian asymmetry too large: {:.3e}",
            eh.max_asymmetry
        );

        let h_fd = central_fd_hessian(&model, &p, &eh.free_indices, 1e-5);
        let mut max_err = 0.0_f64;
        for i in 0..eh.dim() {
            for j in 0..eh.dim() {
                let err = (eh.matrix[(i, j)] - h_fd[(i, j)]).abs();
                if err > max_err {
                    max_err = err;
                }
            }
        }
        eprintln!(
            "[exact_hessian {mc_mode:?}] n_free={}, max_err={max_err:.3e}, max_asym={:.3e}",
            eh.dim(),
            eh.max_asymmetry
        );
        assert!(
            max_err < 1e-8,
            "{mc_mode:?}: exact_hessian max entrywise error vs central FD = {max_err:.3e} >= 1e-8"
        );

        // Also test exact_hessian_full and sequential path (n_free < 8 via fixed subset)
        let h_full = exact_hessian_full(&model, &p);
        assert_eq!(h_full.nrows(), model.names.len());
        let diff_full = (&h_full - &eh.matrix).abs().max();
        assert!(
            diff_full < 1e-13,
            "{mc_mode:?}: exact_hessian_full differs from exact_hessian by {diff_full:.3e}"
        );

        let fixed_subset = vec![
            model.index("pdf").unwrap(),
            model.index("trig").unwrap(),
            model.index("lumi").unwrap(),
        ];
        let eh_seq = exact_hessian(&model, &p, &fixed_subset);
        assert_eq!(eh_seq.dim(), 5);
        for (ri, &ki) in eh_seq.free_indices.iter().enumerate() {
            let pi = eh.position(ki).expect("in full");
            for (ci, &kj) in eh_seq.free_indices.iter().enumerate() {
                let pj = eh.position(kj).expect("in full");
                assert!(
                    (eh_seq.matrix[(ri, ci)] - eh.matrix[(pi, pj)]).abs() < 1e-12,
                    "sub-Hessian mismatch at ({ri},{ci})"
                );
            }
        }
    }
}

#[test]
fn factored_hessian_spd_schur_and_indefinite_fallback() {
    // Part A: Real SPD Hessian at the global best fit
    let model = rich_physics_model();
    let best = fit(&model, &[], None, &hep_combine::quiet).expect("fit succeeds");
    assert!(best.converged);

    let eh = exact_hessian(&model, &best.point, &[]);
    let factored = eh.factor().expect("factor succeeds");
    assert!(factored.is_positive_definite);
    assert!(factored.min_eigenvalue > 0.0);
    assert!(factored.max_eigenvalue >= factored.min_eigenvalue);
    assert!(factored.condition_estimate >= 1.0 && factored.condition_estimate.is_finite());
    assert_eq!(factored.regularization_floor, 0.0);
    assert!(factored.inverse_if_spd().is_some());

    // Fast O(N^2) solve accuracy: H * (H^-1 b) == b
    let mut rng = Rng::new(0x5EED_5001);
    let b: Vec<f64> = (0..eh.dim()).map(|_| rng.normal(0.0, 1.0)).collect();
    let x = factored.solve(&b).expect("solve succeeds");
    let resid = &eh.matrix * DVector::from_column_slice(&x) - DVector::from_column_slice(&b);
    assert!(
        resid.norm() < 1e-11,
        "FactoredHessian::solve residual too large: {:.3e}",
        resid.norm()
    );

    // Covariance extraction: H * C == I
    let cov = factored.covariance();
    let prod = &eh.matrix * &cov;
    let id = DMatrix::identity(eh.dim(), eh.dim());
    let inv_err = (&prod - &id).abs().max();
    assert!(
        inv_err < 1e-11,
        "FactoredHessian::covariance inverse error too large: {inv_err:.3e}"
    );

    // Exact Schur-complement solve: full partition (POI, all nuisances) AND proper sub-block
    let poi_pos = eh.position(model.primary_poi()).expect("poi in free");
    let nuis_pos: Vec<usize> = (0..eh.dim()).filter(|&i| i != poi_pos).collect();
    let schur = factored
        .schur_complement(&[poi_pos], &nuis_pos)
        .expect("full partition Schur succeeds");

    // Direct reference H_NN^{-1} H_Nr and H_rr - H_rN H_NN^{-1} H_Nr
    let m = nuis_pos.len();
    let h_nn = DMatrix::from_fn(m, m, |r, c| eh.matrix[(nuis_pos[r], nuis_pos[c])]);
    let h_nr = DVector::from_fn(m, |r, _| eh.matrix[(nuis_pos[r], poi_pos)]);
    let h_nn_inv = h_nn.cholesky().expect("H_NN SPD").inverse();
    let ref_h_inv_hr = &h_nn_inv * &h_nr;
    let ref_schur = eh.matrix[(poi_pos, poi_pos)] - h_nr.dot(&ref_h_inv_hr);

    assert!(
        (schur.schur[(0, 0)] - ref_schur).abs() < 1e-11,
        "Schur complement mismatch: {} vs {}",
        schur.schur[(0, 0)],
        ref_schur
    );
    let tan_err = (&schur.tangent + &ref_h_inv_hr).abs().max();
    assert!(
        tan_err < 1e-11,
        "Schur tangent error too large: {tan_err:.3e}"
    );

    // Proper subset partition (drop first nuisance to simulate an active bound!)
    let nuis_sub = &nuis_pos[1..];
    let schur_sub = factored
        .schur_complement(&[poi_pos], nuis_sub)
        .expect("subset Schur succeeds");
    let m_sub = nuis_sub.len();
    let h_nn_sub = DMatrix::from_fn(m_sub, m_sub, |r, c| eh.matrix[(nuis_sub[r], nuis_sub[c])]);
    let h_nr_sub = DVector::from_fn(m_sub, |r, _| eh.matrix[(nuis_sub[r], poi_pos)]);
    let ref_sub = h_nn_sub.cholesky().expect("sub SPD").solve(&h_nr_sub);
    assert!(
        (&schur_sub.h_nn_inv_h_np - &ref_sub).abs().max() < 1e-11,
        "subset Schur solve mismatch"
    );

    // Part B: Indefinite Hessian fallback (eigenvalues -3.0, 0.5, 4.0)
    let indef = DMatrix::from_row_slice(3, 3, &[-3.0, 0.0, 0.0, 0.0, 0.5, 0.0, 0.0, 0.0, 4.0]);
    let f_indef = FactoredHessian::new(&indef).expect("indefinite factor succeeds via fallback");
    assert!(!f_indef.is_positive_definite);
    assert!((f_indef.min_eigenvalue - (-3.0)).abs() < 1e-12);
    assert!((f_indef.max_eigenvalue - 4.0).abs() < 1e-12);
    assert!(f_indef.regularization_floor > 0.0);
    assert!(f_indef.inverse_if_spd().is_none());

    let rhs_i = vec![1.0, -2.0, 3.0];
    let sol_i = f_indef
        .solve(&rhs_i)
        .expect("indefinite modified solve succeeds");
    assert!(sol_i.iter().all(|v| v.is_finite()));
    let b_dot_x: f64 = rhs_i.iter().zip(&sol_i).map(|(a, b)| a * b).sum();
    assert!(
        b_dot_x > 0.0,
        "modified-Cholesky solve must define a positive-definite descent metric, got b^T x = {b_dot_x}"
    );
    let cov_i = f_indef.covariance();
    assert!(
        cov_i.cholesky().is_some(),
        "regularized covariance must be SPD"
    );

    // Part C: Singular matrix (eigenvalue 0.0)
    let sing = DMatrix::from_row_slice(2, 2, &[2.0, 2.0, 2.0, 2.0]);
    let f_sing = FactoredHessian::new(&sing).expect("singular factor falls back cleanly");
    assert!(!f_sing.is_positive_definite);
    assert!(f_sing.min_eigenvalue.abs() < 1e-12);
    assert!(f_sing.condition_estimate.is_infinite());
    assert!(f_sing
        .solve(&[1.0, -1.0])
        .expect("singular solve finite")
        .iter()
        .all(|v| v.is_finite()));
}

// ============================================================================
// 2. One-Solve Linear Impacts + Exact Newton Refinement (§2)
// ============================================================================

#[test]
fn impacts_linear_exact_and_linear_newton_vs_profile() {
    // Round-trip ImpactApprox::parse / as_str
    assert_eq!(
        ImpactApprox::parse("linear_exact").unwrap(),
        ImpactApprox::LinearExact
    );
    assert_eq!(
        ImpactApprox::parse("linear").unwrap(),
        ImpactApprox::LinearExact
    );
    assert_eq!(
        ImpactApprox::parse("linear_newton").unwrap(),
        ImpactApprox::LinearNewton
    );
    assert_eq!(
        ImpactApprox::parse("newton").unwrap(),
        ImpactApprox::LinearNewton
    );
    assert_eq!(ImpactApprox::LinearExact.as_str(), "linear_exact");
    assert_eq!(ImpactApprox::LinearNewton.as_str(), "linear_newton");

    let model = rich_physics_model();
    let prof = impacts_for_poi(
        &model,
        "r",
        None,
        &[],
        None,
        ImpactApprox::Profile,
        &hep_combine::quiet,
    )
    .expect("profile impacts");
    let hesse = impacts_for_poi(
        &model,
        "r",
        None,
        &[],
        None,
        ImpactApprox::Hesse,
        &hep_combine::quiet,
    )
    .expect("hesse impacts");
    let lin_exact = impacts_linear_exact(&model, "r", None, &[], None, &hep_combine::quiet)
        .expect("linear_exact impacts");
    let lin_newton = impacts_linear_newton(&model, "r", None, &[], None, &hep_combine::quiet)
        .expect("linear_newton impacts");

    // 1. LinearExact agrees with Hesse (same linearized Gaussian formula, exact Hessian vs FD)
    assert_eq!(lin_exact.params.len(), hesse.params.len());
    for le in &lin_exact.params {
        let he = hesse
            .params
            .iter()
            .find(|p| p.name == le.name)
            .expect("matching param");
        assert!(
            (le.impact - he.impact).abs() < 1e-5,
            "LinearExact vs Hesse mismatch on {}: {} vs {}",
            le.name,
            le.impact,
            he.impact
        );
    }

    // 2. LinearNewton closes to < 1e-5 of exact Profile on POI interval AND every nuisance!
    let mut max_poi_fit_diff = 0.0_f64;
    for k in 0..3 {
        max_poi_fit_diff =
            max_poi_fit_diff.max((lin_newton.impacts.poi_fit[k] - prof.poi_fit[k]).abs());
    }
    assert!(
        max_poi_fit_diff < 1e-5,
        "LinearNewton poi_fit mismatch vs Profile: {:?} vs {:?} (max diff {:.3e})",
        lin_newton.impacts.poi_fit,
        prof.poi_fit,
        max_poi_fit_diff
    );

    let mut max_fit_diff = 0.0_f64;
    let mut max_r_diff = 0.0_f64;
    let mut max_imp_diff = 0.0_f64;
    for np in &lin_newton.impacts.params {
        let pp = prof
            .params
            .iter()
            .find(|p| p.name == np.name)
            .expect("matching nuisance");
        for k in 0..3 {
            max_fit_diff = max_fit_diff.max((np.fit[k] - pp.fit[k]).abs());
            max_r_diff = max_r_diff.max((np.r[k] - pp.r[k]).abs());
        }
        max_imp_diff = max_imp_diff.max((np.impact - pp.impact).abs());
    }
    eprintln!(
        "[impacts LinearNewton] n_nuis={}, hvps={}, newton_evals={}, fallback_fits={}, fallback_evals={}, total_evals={}, max_fit_diff={max_fit_diff:.3e}, max_r_diff={max_r_diff:.3e}, max_imp_diff={max_imp_diff:.3e}",
        lin_newton.impacts.params.len(),
        lin_newton.stats.hessian_hvps,
        lin_newton.stats.newton_evals,
        lin_newton.stats.fallback_fits,
        lin_newton.stats.fallback_evals,
        lin_newton.stats.total_evals
    );
    assert!(
        max_fit_diff < 1e-5 && max_r_diff < 1e-5 && max_imp_diff < 1e-5,
        "LinearNewton vs Profile exceeded 1e-5: fit={max_fit_diff:.3e}, r={max_r_diff:.3e}, impact={max_imp_diff:.3e}"
    );
    // Dramatically fewer evaluations than full Brent+L-BFGS-B profile refits (~150+ evals per nuisance!)
    let evals_per_nuis =
        lin_newton.stats.total_evals as f64 / (lin_newton.impacts.params.len() + 1) as f64;
    assert!(
        evals_per_nuis < 40.0,
        "expected LinearNewton to average well under 40 evals/param, got {evals_per_nuis:.1}"
    );

    // 3. Also test multi-POI LinearNewton vs Profile
    let two_poi_card = "\
imax 2
jmax 2
kmax *
bin          ch1      ch2
observation  120      95
bin          ch1      ch1      ch1      ch2      ch2      ch2
process      ggH      VBF      bkg      ggH      VBF      bkg
process      -1       0        1        -1       0        1
rate         25       10       80       8        24       60
lumi   lnN   1.04     1.04     1.04     1.04     1.04     1.04
jes    lnN   0.95/1.06 0.93/1.08 1.03   0.96/1.05 0.94/1.07 1.04
bkg_s  lnN   -        -        1.10     -        -        1.12
";
    let mut m2 = parse_model(two_poi_card);
    let r_ggh = m2
        .add_parameter("r_ggH", 1.0, (0.0, 5.0))
        .expect("add r_ggH");
    let r_vbf = m2
        .add_parameter("r_VBF", 1.0, (0.0, 5.0))
        .expect("add r_VBF");
    let r_old = m2.index("r").unwrap();
    m2.constant.push(r_old);
    let scales: Vec<YieldScale> = m2
        .cells
        .iter()
        .map(|(_, p)| match p.as_str() {
            "ggH" => YieldScale::Param(r_ggh),
            "VBF" => YieldScale::Param(r_vbf),
            _ => YieldScale::One,
        })
        .collect();
    m2.structure_mut().cell_yield_scale = scales;
    m2.redefine_pois(vec![r_ggh, r_vbf])
        .expect("redefine 2-POI");
    let pois = vec!["r_ggH".to_string(), "r_VBF".to_string()];
    let mp_prof = impacts_multi_poi(
        &m2,
        &pois,
        &[],
        None,
        ImpactApprox::Profile,
        &hep_combine::quiet,
    )
    .expect("multi-POI profile");
    let mp_newt = impacts_multi_poi(
        &m2,
        &pois,
        &[],
        None,
        ImpactApprox::LinearNewton,
        &hep_combine::quiet,
    )
    .expect("multi-POI linear_newton");
    assert_eq!(mp_newt.approx, ImpactApprox::LinearNewton);
    for poi in &pois {
        let p_tab = mp_prof.get(poi).expect("prof poi");
        let n_tab = mp_newt.get(poi).expect("newt poi");
        for np in &n_tab.params {
            let pp = p_tab
                .params
                .iter()
                .find(|x| x.name == np.name)
                .expect("param");
            assert!(
                (np.impact - pp.impact).abs() < 1e-5,
                "multi-POI LinearNewton mismatch on ({poi}, {}): {} vs {}",
                np.name,
                np.impact,
                pp.impact
            );
        }
    }
}

// ============================================================================
// 3. Predictor-Corrector Tangent Continuation Scans (§2)
// ============================================================================

#[test]
fn tangent_continuation_1d_smooth_eval_budget_and_accuracy() {
    let mut model = multi_bin_counting_bb_model();
    let poi_idx = model.primary_poi();
    model.bounds[poi_idx] = (0.2, 2.2);

    let std_opts = MultiDimOptions::default()
        .with_algo(MultiDimAlgo::Grid)
        .with_parameters(vec!["r".into()])
        .with_points(31)
        .with_align_edges(true)
        .with_tangent_continuation(false);
    let std_res = multi_dim_fit(&model, &std_opts, &hep_combine::quiet).expect("std grid");
    let tan_res = scan_1d_predictor_corrector(&model, "r", 0.2, 2.2, 31, true, &hep_combine::quiet)
        .expect("tangent grid");

    assert_eq!(tan_res.result.points.len(), std_res.points.len());
    let mut max_dnll_diff = 0.0_f64;
    for (tp, sp) in tan_res.result.points.iter().zip(&std_res.points) {
        assert!(tp.converged, "point {:?} did not converge", tp.poi_values);
        let d = (tp.delta_nll - sp.delta_nll).abs();
        if d > max_dnll_diff {
            max_dnll_diff = d;
        }
    }
    eprintln!(
        "[tangent 1D smooth] pts={}, mean_evals/pt={:.2}, mean_corr_evals/pt={:.2}, kink_fallbacks={}, hessian_refreshes={}, tangent_hvps={}, max_dnll_diff={max_dnll_diff:.3e}",
        tan_res.stats.points_evaluated,
        tan_res.stats.mean_evals_per_point,
        tan_res.stats.mean_corrector_evals_per_point,
        tan_res.stats.kink_fallbacks,
        tan_res.stats.hessian_refreshes,
        tan_res.stats.tangent_hvps
    );
    assert!(
        max_dnll_diff < 1e-8,
        "tangent 1D smooth max deltaNLL mismatch {max_dnll_diff:.3e} >= 1e-8"
    );
    assert_eq!(tan_res.stats.points_evaluated, 31);
    assert_eq!(tan_res.stats.predictor_steps, 31);
    assert_eq!(
        tan_res.stats.kink_fallbacks, 0,
        "smooth profile should require 0 kink fallbacks"
    );
    assert!(
        tan_res.stats.mean_evals_per_point <= 4.0,
        "expected <= 4.0 NLL/grad evals/point on smooth profile, got {:.2}",
        tan_res.stats.mean_evals_per_point
    );
}

#[test]
fn tangent_continuation_1d_across_morphing_kink_active_bound_and_bb_bound() {
    // Construct a 3-bin model engineered so that scanning r across [0.0, 3.0]:
    // 1) pulls a template morphing nuisance `morph_s` across its `|theta| = 1.0` kink,
    // 2) drives a tightly bounded `rateParam` `bkg_scale` onto its active box bound `[0.85, 1.15]`,
    // 3) drives an `autoMCStats` BB-lite bin onto its finite `bb_range = Some(1.5)` bound!
    let card_txt = "\
imax 3
jmax 1
kmax *
bin          b1      b2      b3
observation  82      110     55
bin          b1      b1      b2      b2      b3      b3
process      sig     bkg     sig     bkg     sig     bkg
process      0       1       0       1       0       1
rate         20      55      30      75      10      45
morph_s lnN  1.02    1.15    1.02    1.15    1.02    1.15
lumi    lnN  1.03    1.03    1.03    1.03    1.03    1.03
bkg_scale rateParam * bkg 1.0 [0.85,1.15]
";
    let mut model = parse_model(card_txt);
    let ms_idx = model.index("morph_s").unwrap();
    let bkg_tmpl = Template {
        cells: vec![1, 3, 5],
        h0: vec![55.0, 75.0, 45.0],
        morphs: vec![Morph {
            name: "morph_s".into(),
            param: ms_idx,
            scale: 1.0,
            region: 1.0,
            diff: vec![12.0, -8.0, -4.0],
            sum: vec![3.0, -2.0, 1.5],
        }],
        mode: TemplateMode::Density,
        log: false,
        integral: 175.0,
        err: vec![0.0; 3],
    };
    model.structure_mut().templates = vec![bkg_tmpl];
    for &c in &[1usize, 3, 5] {
        model.structure_mut().rate[c] = 175.0;
    }
    model.bb = vec![true, true, true];
    model.structure_mut().rel_err = vec![0.04, 0.12, 0.04, 0.12, 0.04, 0.12];
    model.bb_range = Some(1.5);
    let poi_idx = model.primary_poi();
    model.bounds[poi_idx] = (0.0, 4.5);

    let std_opts = MultiDimOptions::default()
        .with_algo(MultiDimAlgo::Grid)
        .with_parameters(vec!["r".into()])
        .with_points(31)
        .with_align_edges(true)
        .with_tangent_continuation(false)
        .with_track_parameters(vec!["morph_s".into(), "bkg_scale".into()]);
    let std_res = multi_dim_fit(&model, &std_opts, &hep_combine::quiet).expect("std kink grid");
    let tan_opts = std_opts.with_tangent_continuation(true);
    let tan_res =
        multi_dim_fit_tangent(&model, &tan_opts, &hep_combine::quiet).expect("tangent kink grid");

    // Confirm the scan genuinely crosses |morph_s| = 1 and hits the bkg_scale bound!
    let mut min_morph = f64::INFINITY;
    let mut max_morph = f64::NEG_INFINITY;
    let mut hit_bkg_bound = false;
    for pt in std_res.points.iter().skip(1) {
        for (name, val) in &pt.tracked_params {
            if name == "morph_s" {
                min_morph = min_morph.min(*val);
                max_morph = max_morph.max(*val);
            } else if name == "bkg_scale"
                && ((*val - 0.85).abs() < 1e-6 || (*val - 1.15).abs() < 1e-6)
            {
                hit_bkg_bound = true;
            }
        }
    }
    assert!(
        min_morph < -1.0 || max_morph > 1.0,
        "test setup must cross |morph_s| = 1 kink, got range [{min_morph:.3}, {max_morph:.3}]"
    );
    assert!(
        hit_bkg_bound,
        "test setup must hit bkg_scale box bound [0.85, 1.15]"
    );

    let mut max_dnll_diff = 0.0_f64;
    for (idx, (tp, sp)) in tan_res
        .result
        .points
        .iter()
        .zip(&std_res.points)
        .enumerate()
    {
        assert!(
            tp.converged,
            "point {idx} ({:?}) did not converge",
            tp.poi_values
        );
        let d = (tp.delta_nll - sp.delta_nll).abs();
        if d > max_dnll_diff {
            max_dnll_diff = d;
        }
    }
    eprintln!(
        "[tangent 1D kink+bounds] morph_s in [{min_morph:.2}, {max_morph:.2}], pts={}, mean_evals/pt={:.2}, kink_fallbacks={}, hessian_refreshes={}, max_dnll_diff={max_dnll_diff:.3e}",
        tan_res.stats.points_evaluated,
        tan_res.stats.mean_evals_per_point,
        tan_res.stats.kink_fallbacks,
        tan_res.stats.hessian_refreshes
    );
    assert!(
        max_dnll_diff < 1e-8,
        "tangent 1D kink+bound max deltaNLL mismatch {max_dnll_diff:.3e} >= 1e-8"
    );
    assert!(
        tan_res.stats.kink_fallbacks >= 1,
        "expected kink/bound detector to trigger fallback at least once"
    );
}

#[test]
fn tangent_continuation_2d_grid_matches_standard() {
    let card_txt = "\
imax 2
jmax 2
kmax *
bin          ch1      ch2
observation  115      92
bin          ch1      ch1      ch1      ch2      ch2      ch2
process      ggH      VBF      bkg      ggH      VBF      bkg
process      -1       0        1        -1       0        1
rate         24       9        78       7        22       58
lumi   lnN   1.04     1.04     1.04     1.04     1.04     1.04
jes    lnN   0.95/1.06 0.93/1.08 1.03   0.96/1.05 0.94/1.07 1.04
";
    let mut model = parse_model(card_txt);
    let r_ggh = model
        .add_parameter("r_ggH", 1.0, (0.2, 2.0))
        .expect("add r_ggH");
    let r_vbf = model
        .add_parameter("r_VBF", 1.0, (0.2, 2.0))
        .expect("add r_VBF");
    let r_old = model.index("r").unwrap();
    model.constant.push(r_old);
    let scales: Vec<YieldScale> = model
        .cells
        .iter()
        .map(|(_, p)| match p.as_str() {
            "ggH" => YieldScale::Param(r_ggh),
            "VBF" => YieldScale::Param(r_vbf),
            _ => YieldScale::One,
        })
        .collect();
    model.structure_mut().cell_yield_scale = scales;
    model
        .redefine_pois(vec![r_ggh, r_vbf])
        .expect("redefine 2-POI");

    let std_opts = MultiDimOptions::default()
        .with_algo(MultiDimAlgo::Grid)
        .with_grid_points(vec![7, 7])
        .with_align_edges(true)
        .with_tangent_continuation(false);
    let std_res = multi_dim_fit(&model, &std_opts, &hep_combine::quiet).expect("std 2D grid");
    let tan_res =
        multi_dim_fit_tangent(&model, &std_opts, &hep_combine::quiet).expect("tan 2D grid");

    assert_eq!(tan_res.result.points.len(), std_res.points.len());
    let mut max_diff = 0.0_f64;
    for (tp, sp) in tan_res.result.points.iter().zip(&std_res.points) {
        assert!(tp.converged);
        max_diff = max_diff.max((tp.delta_nll - sp.delta_nll).abs());
    }
    eprintln!(
        "[tangent 2D grid] pts={}, mean_evals/pt={:.2}, max_diff={max_diff:.3e}",
        tan_res.stats.points_evaluated, tan_res.stats.mean_evals_per_point
    );
    assert!(
        max_diff < 1e-8,
        "2D tangent mismatch {max_diff:.3e} >= 1e-8"
    );
    assert!(tan_res.stats.mean_evals_per_point <= 4.0);
}

// ============================================================================
// 4. Differentiable Results via Implicit Differentiation (§6)
// ============================================================================

#[test]
fn expected_significance_gradient_vs_central_fd_correlated_lnn_rateparam_bblite() {
    for (mc_mode, expect_sig) in [
        (McStatModel::GaussianBbLite, 1.0),
        (McStatModel::GaussianBbLite, 1.5),
        (McStatModel::GammaBbLite, 1.0),
    ] {
        let model = multi_bin_counting_bb_model().with_mc_stat_model(mc_mode);
        let sens = expected_significance_gradient(&model, expect_sig)
            .expect("expected_significance_gradient succeeds");

        // Verify z0 and q0 match `stats::significance_with` directly
        let sig_opts = SignificanceOptions::default()
            .with_expected(true)
            .with_expect_signal(expect_sig);
        let sig_ref =
            significance_with(&model, &sig_opts, &hep_combine::quiet).expect("significance_with");
        assert_rel_close(
            sens.z0,
            sig_ref.significance,
            1e-9,
            1e-10,
            "z0 vs significance_with",
        );
        assert_rel_close(sens.q0, sig_ref.q0, 1e-9, 1e-10, "q0 vs significance_with");

        let eval_z_q = |m: &Model| -> (f64, f64) {
            let s = significance_with(m, &sig_opts, &hep_combine::quiet).expect("fd significance");
            (s.significance, s.q0)
        };

        // 1. Verify EVERY cell's d_z0_d_rate and d_q0_d_rate against central FD!
        let mut max_rel_cell = 0.0_f64;
        for i in 0..model.cells.len() {
            let eps = 1e-4 * model.rate[i].abs().max(1.0);
            let mut m_up = model.clone();
            let mut m_dn = model.clone();
            m_up.structure_mut().rate[i] += eps;
            m_dn.structure_mut().rate[i] -= eps;
            let (z_up, q_up) = eval_z_q(&m_up);
            let (z_dn, q_dn) = eval_z_q(&m_dn);
            let fd_z = (z_up - z_dn) / (2.0 * eps);
            let fd_q = (q_up - q_dn) / (2.0 * eps);
            let rel_z = (sens.d_z0_d_rate[i] - fd_z).abs() / fd_z.abs().max(1e-12);
            max_rel_cell = max_rel_cell.max(rel_z);
            assert_rel_close(
                sens.d_z0_d_rate[i],
                fd_z,
                1e-6,
                1e-9,
                &format!(
                    "{mc_mode:?} r={expect_sig} d_z0_d_rate[{i}] ({:?})",
                    model.cells[i]
                ),
            );
            assert_rel_close(
                sens.d_q0_d_rate[i],
                fd_q,
                1e-6,
                1e-9,
                &format!(
                    "{mc_mode:?} r={expect_sig} d_q0_d_rate[{i}] ({:?})",
                    model.cells[i]
                ),
            );
        }

        // 2. Verify EVERY bin's d_z0_d_signal_bin and d_z0_d_background_bin against central FD!
        let mut max_rel_bin = 0.0_f64;
        for j in 0..model.bins.len() {
            // Signal yield perturbation in bin j
            let s_nom: f64 = (0..model.cells.len())
                .filter(|&i| model.cell_bin[i] == j && model.is_signal[i])
                .map(|i| model.rate[i])
                .sum();
            let eps_s = 1e-4 * s_nom.max(1.0);
            let mut ms_up = model.clone();
            let mut ms_dn = model.clone();
            for i in 0..model.cells.len() {
                if model.cell_bin[i] == j && model.is_signal[i] {
                    ms_up.structure_mut().rate[i] *= 1.0 + eps_s / s_nom;
                    ms_dn.structure_mut().rate[i] *= 1.0 - eps_s / s_nom;
                }
            }
            let fd_zs = (eval_z_q(&ms_up).0 - eval_z_q(&ms_dn).0) / (2.0 * eps_s);
            max_rel_bin =
                max_rel_bin.max((sens.d_z0_d_signal_bin[j] - fd_zs).abs() / fd_zs.abs().max(1e-12));
            assert_rel_close(
                sens.d_z0_d_signal_bin[j],
                fd_zs,
                1e-6,
                1e-9,
                &format!(
                    "{mc_mode:?} r={expect_sig} d_z0_d_signal_bin[{j}] ({})",
                    model.bins[j]
                ),
            );

            // Background yield perturbation in bin j (proportional scaling of bkgA + bkgB!)
            let b_nom: f64 = (0..model.cells.len())
                .filter(|&i| model.cell_bin[i] == j && !model.is_signal[i])
                .map(|i| model.rate[i])
                .sum();
            let eps_b = 1e-4 * b_nom.max(1.0);
            let mut mb_up = model.clone();
            let mut mb_dn = model.clone();
            for i in 0..model.cells.len() {
                if model.cell_bin[i] == j && !model.is_signal[i] {
                    mb_up.structure_mut().rate[i] *= 1.0 + eps_b / b_nom;
                    mb_dn.structure_mut().rate[i] *= 1.0 - eps_b / b_nom;
                }
            }
            let fd_zb = (eval_z_q(&mb_up).0 - eval_z_q(&mb_dn).0) / (2.0 * eps_b);
            max_rel_bin = max_rel_bin
                .max((sens.d_z0_d_background_bin[j] - fd_zb).abs() / fd_zb.abs().max(1e-12));
            assert_rel_close(
                sens.d_z0_d_background_bin[j],
                fd_zb,
                1e-6,
                1e-9,
                &format!(
                    "{mc_mode:?} r={expect_sig} d_z0_d_background_bin[{j}] ({})",
                    model.bins[j]
                ),
            );
        }

        eprintln!(
            "[expected_significance_gradient {mc_mode:?} r={expect_sig}] z0={:.4}, max_rel_cell={max_rel_cell:.3e}, max_rel_bin={max_rel_bin:.3e}",
            sens.z0
        );

        let js = sens.to_json();
        assert_eq!(js["bins"].as_array().unwrap().len(), model.bins.len());
        assert_eq!(
            js["d_z0_d_rate"].as_array().unwrap().len(),
            model.cells.len()
        );
    }
}

#[test]
fn fit_poi_gradient_vs_central_fd_correlated_lnn_shape_rateparam_bblite() {
    for mc_mode in [McStatModel::GaussianBbLite, McStatModel::GammaBbLite] {
        let model = rich_physics_model().with_mc_stat_model(mc_mode);
        let sens = fit_poi_gradient(&model, None).expect("fit_poi_gradient succeeds");
        assert_eq!(sens.poi_name, "r");

        // High-precision MLE oracle: standard `fit::fit` followed by exact-gradient Newton polish
        // to eliminate raw-NLL ULP jitter (~1e-8 on |NLL|~1500) before finite differencing.
        let eval_r_hat = |m: &Model| -> f64 {
            let mut pt = fit_with(m, &[], None, 1e-12, 80, &hep_combine::quiet)
                .expect("fd fit")
                .point;
            for _ in 0..4 {
                let (_, g) = m.nll_and_grad(&pt);
                let g_inf = g.iter().map(|v| v.abs()).fold(0.0_f64, f64::max);
                if g_inf < 1e-13 {
                    break;
                }
                let eh = exact_hessian(m, &pt, &[]);
                let step = eh.factor().unwrap().solve(&eh.grad).unwrap();
                for (i, &k) in eh.free_indices.iter().enumerate() {
                    let (lo, hi) = m.bounds[k];
                    pt[k] = (pt[k] - step[i]).clamp(lo, hi);
                }
            }
            pt[m.primary_poi()]
        };

        // 1. Verify EVERY bin's d_poi_d_n_obs against central FD of full re-fits!
        let mut max_rel_nobs = 0.0_f64;
        for j in 0..model.bins.len() {
            let eps = 1e-4 * model.n_obs[j].abs().max(1.0);
            let mut m_up = model.clone();
            let mut m_dn = model.clone();
            m_up.n_obs[j] += eps;
            m_dn.n_obs[j] -= eps;
            let fd = (eval_r_hat(&m_up) - eval_r_hat(&m_dn)) / (2.0 * eps);
            let rel = (sens.d_poi_d_n_obs[j] - fd).abs() / fd.abs().max(1e-12);
            max_rel_nobs = max_rel_nobs.max(rel);
            assert_rel_close(
                sens.d_poi_d_n_obs[j],
                fd,
                1e-6,
                1e-9,
                &format!("{mc_mode:?} d_poi_d_n_obs[{j}] ({})", model.bins[j]),
            );
        }

        // 2. Verify EVERY cell's d_poi_d_rate against central FD of full re-fits!
        let mut max_rel_rate = 0.0_f64;
        for i in 0..model.cells.len() {
            let eps = 1e-5 * model.rate[i].abs().max(1.0);
            let mut m_up = model.clone();
            let mut m_dn = model.clone();
            m_up.structure_mut().rate[i] += eps;
            m_dn.structure_mut().rate[i] -= eps;
            let fd = (eval_r_hat(&m_up) - eval_r_hat(&m_dn)) / (2.0 * eps);
            let rel = (sens.d_poi_d_rate[i] - fd).abs() / fd.abs().max(1e-12);
            max_rel_rate = max_rel_rate.max(rel);
            assert_rel_close(
                sens.d_poi_d_rate[i],
                fd,
                1e-6,
                1e-9,
                &format!("{mc_mode:?} d_poi_d_rate[{i}] ({:?})", model.cells[i]),
            );
        }

        eprintln!(
            "[fit_poi_gradient {mc_mode:?}] r_hat={:.5}, max_rel_nobs={max_rel_nobs:.3e}, max_rel_rate={max_rel_rate:.3e}",
            sens.poi_value
        );

        let js = sens.to_json();
        assert_eq!(js["poi_name"], "r");
        assert_eq!(
            js["d_poi_d_n_obs"].as_array().unwrap().len(),
            model.bins.len()
        );
        assert_eq!(
            js["d_poi_d_rate"].as_array().unwrap().len(),
            model.cells.len()
        );
    }

    // Also test active-bound handling:
    // (a) An unrelated nuisance pinned at its box bound still gives exact dr_hat/dn_obs!
    let mut m_bound = multi_bin_counting_bb_model();
    let alpha_idx = m_bound.index("alpha").unwrap();
    // Force alpha onto upper bound 0.90 (since observed counts want alpha > 1.0)
    m_bound.bounds[alpha_idx] = (0.2, 0.90);
    let sens_b = fit_poi_gradient(&m_bound, None).expect("fit_poi_gradient with active bound");
    for j in 0..m_bound.bins.len() {
        let eps = 1e-4 * m_bound.n_obs[j].max(1.0);
        let mut m_up = m_bound.clone();
        let mut m_dn = m_bound.clone();
        m_up.n_obs[j] += eps;
        m_dn.n_obs[j] -= eps;
        let r_up = fit_with(&m_up, &[], None, 1e-14, 80, &hep_combine::quiet)
            .unwrap()
            .point[m_up.primary_poi()];
        let r_dn = fit_with(&m_dn, &[], None, 1e-14, 80, &hep_combine::quiet)
            .unwrap()
            .point[m_dn.primary_poi()];
        let fd = (r_up - r_dn) / (2.0 * eps);
        assert_rel_close(
            sens_b.d_poi_d_n_obs[j],
            fd,
            1e-6,
            1e-9,
            &format!("active-bound d_poi_d_n_obs[{j}]"),
        );
    }

    // (b) When POI itself is strictly pinned at r = 0 bound (signal-region deficit with CR intact),
    // local gradient wrt data/rates is identically 0
    let mut m_deficit = multi_bin_counting_bb_model();
    for j in 0..3 {
        m_deficit.n_obs[j] *= 0.5;
    }
    let sens_zero = fit_poi_gradient(&m_deficit, None).expect("deficit fit_poi_gradient");
    assert!(
        sens_zero.poi_value <= 1e-10,
        "expected r pinned at 0 bound on SR deficit, got {}",
        sens_zero.poi_value
    );
    assert!(sens_zero.d_poi_d_n_obs.iter().all(|&v| v == 0.0));
    assert!(sens_zero.d_poi_d_rate.iter().all(|&v| v == 0.0));

    // (c) Explicit named non-primary POI in a 2-POI model (`poi_name = Some("r_VBF")`)
    let two_poi_card = "\
imax 2
jmax 2
kmax *
bin          ch1      ch2
observation  120      95
bin          ch1      ch1      ch1      ch2      ch2      ch2
process      ggH      VBF      bkg      ggH      VBF      bkg
process      -1       0        1        -1       0        1
rate         25       10       80       8        24       60
lumi   lnN   1.04     1.04     1.04     1.04     1.04     1.04
jes    lnN   0.95/1.06 0.93/1.08 1.03   0.96/1.05 0.94/1.07 1.04
";
    let mut m2 = parse_model(two_poi_card);
    let r_ggh = m2
        .add_parameter("r_ggH", 1.0, (0.0, 5.0))
        .expect("add r_ggH");
    let r_vbf = m2
        .add_parameter("r_VBF", 1.0, (0.0, 5.0))
        .expect("add r_VBF");
    let r_old = m2.index("r").unwrap();
    m2.constant.push(r_old);
    let scales: Vec<YieldScale> = m2
        .cells
        .iter()
        .map(|(_, p)| match p.as_str() {
            "ggH" => YieldScale::Param(r_ggh),
            "VBF" => YieldScale::Param(r_vbf),
            _ => YieldScale::One,
        })
        .collect();
    m2.structure_mut().cell_yield_scale = scales;
    m2.redefine_pois(vec![r_ggh, r_vbf])
        .expect("redefine 2-POI");
    let sens_vbf = fit_poi_gradient(&m2, Some("r_VBF")).expect("2-POI fit_poi_gradient");
    assert_eq!(sens_vbf.poi_name, "r_VBF");
    for j in 0..m2.bins.len() {
        let eps = 1e-4 * m2.n_obs[j];
        let mut m_up = m2.clone();
        let mut m_dn = m2.clone();
        m_up.n_obs[j] += eps;
        m_dn.n_obs[j] -= eps;
        let v_up = fit_with(&m_up, &[], None, 1e-14, 80, &hep_combine::quiet)
            .unwrap()
            .point[r_vbf];
        let v_dn = fit_with(&m_dn, &[], None, 1e-14, 80, &hep_combine::quiet)
            .unwrap()
            .point[r_vbf];
        let fd = (v_up - v_dn) / (2.0 * eps);
        assert_rel_close(
            sens_vbf.d_poi_d_n_obs[j],
            fd,
            1e-6,
            1e-9,
            &format!("2-POI r_VBF d_poi_d_n_obs[{j}]"),
        );
    }
}
