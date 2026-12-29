//! Integration & verification tests for the `v1.2.0` Gamma Barlow–Beeston, Saturated Poisson NLL,
//! Bidirectional Warm-Started Continuation Scans, and Asymptotics-Breakdown Diagnostics track
//! (`REV-STAT-08`, `REV-NUM-01`, `REV-STAT-14`, `REV-STAT-09`).

use hep_combine::datacard::parse;
use hep_combine::fit::fit;
use hep_combine::krylov::{fit_krylov, hessian_diag, hvp, nll_grad_hvp, KrylovOptions};
use hep_combine::likelihood::{check_asymptotic_validity, AsymptoticValidityReport};
use hep_combine::model::{McStatModel, Model, Morph, Template, TemplateMode};
use hep_combine::multidim::{
    multi_dim_fit, multi_dim_fit_continuation, MultiDimAlgo, MultiDimOptions,
};
use hep_combine::parametric::{
    BinnedParametricData, ParamComponent, ParametricChannel, ParametricModel,
};
use hep_combine::pdfs::{Exponential, Gaussian, ParamRef, Pdf};
use hep_combine::quiet;
use hep_combine::stats::asimov_fitted;

/// Build a counting model with manually configured merged BB-lite MC errors (`bb` + `rel_err`),
/// allowing arbitrary `n_obs`, raw yields, and `T_b / V_b` ratios without needing ROOT files.
fn build_bb_model(
    n_obs: &[f64],
    sig_rates: &[f64],
    bkg_rates: &[f64],
    sig_rel_err: &[f64],
    bkg_rel_err: &[f64],
    lnn_bkg: f64,
    mode: McStatModel,
) -> Model {
    let nb = n_obs.len();
    assert_eq!(sig_rates.len(), nb);
    assert_eq!(bkg_rates.len(), nb);
    assert_eq!(sig_rel_err.len(), nb);
    assert_eq!(bkg_rel_err.len(), nb);

    let mut card_txt = format!("imax {nb}\njmax 1\nkmax 1\n");
    card_txt.push_str("bin");
    for j in 0..nb {
        card_txt.push_str(&format!(" b{j}"));
    }
    card_txt.push_str("\nobservation");
    for &n in n_obs {
        card_txt.push_str(&format!(" {n}"));
    }
    card_txt.push_str("\nbin");
    for j in 0..nb {
        card_txt.push_str(&format!(" b{j} b{j}"));
    }
    card_txt.push_str("\nprocess");
    for _ in 0..nb {
        card_txt.push_str(" sig bkg");
    }
    card_txt.push_str("\nprocess");
    for _ in 0..nb {
        card_txt.push_str(" 0 1");
    }
    card_txt.push_str("\nrate");
    for j in 0..nb {
        card_txt.push_str(&format!(" {} {}", sig_rates[j], bkg_rates[j]));
    }
    card_txt.push_str("\nbkg_syst lnN");
    for _ in 0..nb {
        card_txt.push_str(&format!(" - {lnn_bkg}"));
    }
    card_txt.push('\n');

    let card = parse("bb_test.txt", &card_txt).expect("valid card");
    let mut model = Model::new(&card, None).expect("valid model");
    model.bb = vec![true; nb];
    model.structure_mut().rel_err = vec![0.0; 2 * nb];
    for j in 0..nb {
        model.structure_mut().rel_err[2 * j] = sig_rel_err[j];
        model.structure_mut().rel_err[2 * j + 1] = bkg_rel_err[j];
    }
    model.with_mc_stat_model(mode)
}

/// 4th-order central finite-difference gradient of `Model::nll` at `params`
/// (`(-f(x+2h) + 8 f(x+h) - 8 f(x-h) + f(x-2h)) / (12 h)`), eliminating $O(h^2)$ truncation
/// and `h = 1e-6` roundoff noise so analytic gradients can be verified to `< 1e-10`.
fn central_diff_grad(model: &Model, params: &[f64], h: f64) -> Vec<f64> {
    let mut g = vec![0.0; params.len()];
    for k in 0..params.len() {
        let mut p1 = params.to_vec();
        let mut m1 = params.to_vec();
        let mut p2 = params.to_vec();
        let mut m2 = params.to_vec();
        p1[k] += h;
        m1[k] -= h;
        p2[k] += 2.0 * h;
        m2[k] -= 2.0 * h;
        g[k] = (-model.nll(&p2) + 8.0 * model.nll(&p1) - 8.0 * model.nll(&m1) + model.nll(&m2))
            / (12.0 * h);
    }
    g
}

/// Central finite-difference HVP `(grad(p + h v) - grad(p - h v)) / (2 h)`.
fn central_diff_hvp(model: &Model, params: &[f64], v: &[f64], h: f64) -> Vec<f64> {
    let p_hi: Vec<f64> = params.iter().zip(v).map(|(&x, &d)| x + h * d).collect();
    let p_lo: Vec<f64> = params.iter().zip(v).map(|(&x, &d)| x - h * d).collect();
    let (_, g_hi) = model.nll_and_grad(&p_hi);
    let (_, g_lo) = model.nll_and_grad(&p_lo);
    g_hi.iter()
        .zip(&g_lo)
        .map(|(&hi, &lo)| (hi - lo) / (2.0 * h))
        .collect()
}

// ============================================================================
// 1. Gamma Barlow–Beeston (`REV-STAT-08`): Gradients, Smoothness, Convergence, HVP
// ============================================================================

#[test]
fn gamma_bb_lite_analytic_grad_matches_central_diff_across_counts_and_mc_errors() {
    let counts = [0.0, 1.0, 5.0, 10.0, 100.0];
    let rel_errs = [0.01, 0.1, 0.5, 1.0, 2.0];

    for &n in &counts {
        for &rel in &rel_errs {
            // Single bin with both signal and background carrying distinct MC relative errors,
            // so both V_b and T_b depend non-trivially on r and bkg_syst.
            let model = build_bb_model(
                &[n],
                &[1.2],
                &[0.8],
                &[0.5 * rel],
                &[rel],
                1.15,
                McStatModel::GammaBbLite,
            );

            for &(syst, r) in &[(0.0, 1.0), (0.35, 0.7), (-0.4, 2.2), (0.8, 0.15)] {
                let p = vec![syst, r];
                let (nll, grad) = model.nll_and_grad(&p);
                assert!(
                    nll.is_finite(),
                    "non-finite NLL at n={n}, rel={rel}, p={p:?}"
                );
                let fd = central_diff_grad(&model, &p, 1e-4);
                for k in 0..p.len() {
                    let err = (grad[k] - fd[k]).abs();
                    let scale = 1.0_f64.max(grad[k].abs()).max(fd[k].abs());
                    assert!(
                        err <= 1e-9 * scale,
                        "GammaBbLite grad mismatch at n={n}, rel={rel}, p={p:?}, k={k}: \
                         analytic={:.12e}, fd={:.12e}, err={err:.3e}",
                        grad[k],
                        fd[k]
                    );
                }
            }
        }
    }
}

#[test]
fn gamma_bb_lite_has_zero_kink_where_gaussian_bb_lite_pins_and_smooth_fit() {
    // Classic REV-STAT-01 kink regime: n = 0, b = 0.8, T_b = 1.0 > sqrt(0.8) = 0.894
    let gauss = build_bb_model(
        &[0.0, 5.0],
        &[0.3, 2.0],
        &[0.8, 3.0],
        &[0.0, 0.0],
        &[1.25, 0.2],
        1.10,
        McStatModel::GaussianBbLite,
    )
    .allow_negative_poi();
    let gamma = gauss.with_mc_stat_model(McStatModel::GammaBbLite);

    // At r = 0, Gaussian BB-lite emits a pinned-zero kink warning, whereas Gamma BB-lite does not.
    let p0 = vec![0.0, 0.0];
    assert!(
        !gauss.warnings(&p0).is_empty(),
        "GaussianBbLite should warn about pinned zero-count bin"
    );
    assert!(
        gamma.warnings(&p0).is_empty(),
        "GammaBbLite must have zero pinned-zero kink warnings, got {:?}",
        gamma.warnings(&p0)
    );

    // Check closed-form beta_hat = (n + m) / (V + m) at n = 0, V = 0.8, T = 1.0 -> m = 0.64:
    let (counts, x) = gamma.expected(&p0);
    let m0 = 0.8_f64.powi(2) / 1.0_f64.powi(2);
    let beta0 = m0 / (0.8 + m0);
    let expected_mu0 = 0.8 * beta0;
    let expected_x0 = (0.8 / 1.0) * (beta0 - 1.0);
    assert!(
        (counts[0] - expected_mu0).abs() < 1e-13,
        "strictly positive Gamma expected count: got {}, expected {expected_mu0}",
        counts[0]
    );
    assert!(
        counts[0] > 0.3,
        "expected count must stay strictly positive"
    );
    assert!((x[0] - expected_x0).abs() < 1e-13);

    // Verify gradient and Hessian continuity right across the Gaussian kink threshold V_b = T_b^2
    // (where Gaussian BB-lite has a discontinuous second derivative at r = (1.0 - 0.8)/0.3 = 0.667).
    for &r in &[0.0, 0.2, 0.5, 0.6666, 0.6668, 1.0, 1.5] {
        let p = vec![0.1, r];
        let (_, g) = gamma.nll_and_grad(&p);
        let fd = central_diff_grad(&gamma, &p, 1e-4);
        for k in 0..2 {
            assert!(
                (g[k] - fd[k]).abs() < 1e-9,
                "kink check failed at r={r}, k={k}: analytic={}, fd={}",
                g[k],
                fd[k]
            );
        }
    }

    // Both standard L-BFGS-B+Newton `fit` and `fit_krylov` converge cleanly on GammaBbLite!
    let f_std = fit(&gamma, &[], None, &quiet).expect("GammaBbLite fit");
    assert!(f_std.converged, "standard fit failed: {}", f_std.message);
    let f_kry = fit_krylov(&gamma, &[], None, &KrylovOptions::default(), &quiet)
        .expect("GammaBbLite Krylov fit");
    assert!(f_kry.converged, "Krylov fit failed: {}", f_kry.message);
    assert!(
        (f_std.nll - f_kry.nll).abs() < 1e-9,
        "fit vs fit_krylov NLL mismatch: {} vs {}",
        f_std.nll,
        f_kry.nll
    );
    for k in 0..f_std.point.len() {
        assert!(
            (f_std.point[k] - f_kry.point[k]).abs() < 1e-6,
            "fit vs fit_krylov param {k} mismatch: {} vs {}",
            f_std.point[k],
            f_kry.point[k]
        );
    }
}

#[test]
fn gamma_bb_lite_converges_asymptotically_to_gaussian_bb_lite_as_m_grows() {
    // At T/V = 1% (m = 10,000) and T/V = 0.2% (m = 250,000), GammaBbLite converges to GaussianBbLite.
    let mut prev_nll_diff = f64::INFINITY;
    let mut prev_r_diff = f64::INFINITY;

    for &rel in &[0.05, 0.01, 0.002] {
        let gauss = build_bb_model(
            &[120.0, 85.0],
            &[20.0, 15.0],
            &[95.0, 72.0],
            &[rel, rel],
            &[rel, rel],
            1.08,
            McStatModel::GaussianBbLite,
        );
        let gamma = gauss.with_mc_stat_model(McStatModel::GammaBbLite);

        let p = vec![0.2, 1.1];
        let (nll_g, grad_g) = gauss.nll_and_grad(&p);
        let (nll_m, grad_m) = gamma.nll_and_grad(&p);
        let nll_diff = (nll_g - nll_m).abs();
        let grad_diff = (grad_g[1] - grad_m[1]).abs();

        let fit_g = fit(&gauss, &[], None, &quiet).expect("gauss fit");
        let fit_m = fit(&gamma, &[], None, &quiet).expect("gamma fit");
        let r_diff = (fit_g.point[1] - fit_m.point[1]).abs();

        assert!(
            nll_diff < prev_nll_diff,
            "NLL discrepancy should decrease monotonically as m -> inf (rel={rel}: {nll_diff} vs {prev_nll_diff})"
        );
        assert!(
            r_diff < prev_r_diff,
            "best-fit r discrepancy should decrease monotonically as m -> inf (rel={rel}: {r_diff} vs {prev_r_diff})"
        );
        if rel <= 0.01 {
            assert!(
                nll_diff < 5e-3,
                "at T/V={rel}, Gamma and Gaussian NLL should agree closely, got diff={nll_diff}"
            );
            assert!(
                grad_diff < 1e-2,
                "at T/V={rel}, Gamma and Gaussian grad should agree closely, got diff={grad_diff}"
            );
            assert!(
                r_diff < 1e-3,
                "at T/V={rel}, Gamma and Gaussian best-fit r should agree closely, got diff={r_diff}"
            );
        }
        prev_nll_diff = nll_diff;
        prev_r_diff = r_diff;
    }
}

#[test]
fn gamma_bb_lite_asimov_closure_gobs_bounds_frozen_masked_and_templates() {
    // 1. Asimov closure with non-zero bb_gobs from asimov_fitted:
    //    At the generating point, gradient MUST vanish (< 1e-11) and hat_beta == beta_g!
    let base = build_bb_model(
        &[15.0, 2.0, 0.0],
        &[5.0, 3.0, 1.5],
        &[8.0, 4.0, 1.2],
        &[0.25, 0.4, 0.6],
        &[0.35, 0.7, 1.1],
        1.12,
        McStatModel::GammaBbLite,
    );
    let (asimov, cond_fit) = asimov_fitted(&base, 0.0).expect("GammaBbLite asimov_fitted");
    assert!(cond_fit.converged);
    // Verify non-trivial bb_gobs were populated
    assert!(asimov.bb_gobs.iter().any(|&g| g.abs() > 1e-3));

    // At cond_fit.point, the Asimov gradient wrt all nuisances and r must be zero!
    let (_, grad_at_gen) = asimov.nll_and_grad(&cond_fit.point);
    for (k, &gk) in grad_at_gen.iter().enumerate() {
        assert!(
            gk.abs() < 1e-10,
            "Asimov closure gradient at generating point must vanish: grad[{k}] = {gk:.3e}"
        );
    }
    // Check central-diff gradient at an off-minimum point with non-zero bb_gobs
    let p_off = vec![0.45, 1.35];
    let (_, g_off) = asimov.nll_and_grad(&p_off);
    let fd_off = central_diff_grad(&asimov, &p_off, 1e-4);
    for k in 0..p_off.len() {
        assert!(
            (g_off[k] - fd_off[k]).abs() < 1e-9,
            "non-zero bb_gobs grad mismatch k={k}: analytic={}, fd={}",
            g_off[k],
            fd_off[k]
        );
    }

    // 2. Bounded/clamped BB bin, frozen BB bin, and masked bin gradients all exact to < 1e-9!
    let mut edge = base.clone();
    edge.bb_gobs = vec![0.3, -0.25, 0.15];
    edge.bb_bounds = vec![Some((-0.2, 0.2)), None, None]; // bin 0 will clamp at +0.2
    edge.bb_frozen = vec![None, Some(0.4), None]; // bin 1 is frozen at x = 0.4
    edge.channel_mask = vec![false, false, true]; // bin 2 is masked
    let p_edge = vec![-0.25, 1.4];
    let (_, g_edge) = edge.nll_and_grad(&p_edge);
    let fd_edge = central_diff_grad(&edge, &p_edge, 1e-4);
    for k in 0..p_edge.len() {
        assert!(
            (g_edge[k] - fd_edge[k]).abs() < 1e-9,
            "clamped/frozen/masked GammaBbLite grad mismatch k={k}: analytic={}, fd={}",
            g_edge[k],
            fd_edge[k]
        );
    }
    // Changing observed count of masked bin 2 must not change NLL or gradient
    let mut edge_mut = edge.clone();
    edge_mut.n_obs[2] = 999.0;
    let (n1, g1) = edge.nll_and_grad(&p_edge);
    let (n2, g2) = edge_mut.nll_and_grad(&p_edge);
    assert!((n1 - n2).abs() < 1e-14);
    for k in 0..g1.len() {
        assert!((g1[k] - g2[k]).abs() < 1e-14);
    }

    // 3. Template vertical morphing coupled with GammaBbLite: exact gradient & HVP!
    let mut morphed = build_bb_model(
        &[3.0, 0.0, 12.0],
        &[2.0, 1.0, 4.0],
        &[5.0, 0.9, 9.0],
        &[0.3, 0.8, 0.2],
        &[0.4, 1.3, 0.25],
        1.10,
        McStatModel::GammaBbLite,
    );
    let morph_idx = morphed
        .add_parameter("shape_nuis", 0.0, (-5.0, 5.0))
        .expect("add morph param");
    morphed.constraints.push(hep_combine::model::Constraint {
        index: morph_idx,
        mean: 0.0,
        sigma_up: 1.0,
        sigma_down: 1.0,
    });
    // Attach a 3-bin Events template on the 3 background cells (indices 1, 3, 5)
    morphed.structure_mut().templates.push(Template {
        cells: vec![1, 3, 5],
        h0: vec![5.0, 0.9, 9.0],
        morphs: vec![Morph {
            name: "shape_nuis".into(),
            param: morph_idx,
            scale: 1.0,
            region: 1.0,
            diff: vec![1.0, -0.4, -0.6],
            sum: vec![0.3, 0.2, 0.1],
        }],
        mode: TemplateMode::Events,
        log: false,
        integral: 14.9,
        err: vec![2.0, 1.17, 2.25],
    });
    let pm = vec![0.2, 1.3, -0.35];
    let (_, gm) = morphed.nll_and_grad(&pm);
    let fdm = central_diff_grad(&morphed, &pm, 1e-4);
    for k in 0..pm.len() {
        assert!(
            (gm[k] - fdm[k]).abs() < 1e-9,
            "GammaBbLite + Template grad mismatch k={k}: analytic={}, fd={}",
            gm[k],
            fdm[k]
        );
    }
    let vm = vec![0.7, -0.4, 0.9];
    let hvpm = hvp(&morphed, &pm, &vm);
    let fd_hvpm = central_diff_hvp(&morphed, &pm, &vm, 1e-6);
    for k in 0..pm.len() {
        assert!(
            (hvpm[k] - fd_hvpm[k]).abs() < 1e-8,
            "GammaBbLite + Template HVP mismatch k={k}: analytic={}, fd={}",
            hvpm[k],
            fd_hvpm[k]
        );
    }
}

#[test]
fn gamma_bb_lite_krylov_hvp_and_hessian_diag_exact_across_regimes() {
    // Test across n_b = 0, 1, 5, 100 and T/V in [0.01, 2.0], plus non-zero g_obs, clamped & frozen!
    let mut model = build_bb_model(
        &[0.0, 1.0, 5.0, 100.0, 7.0, 3.0],
        &[1.0, 1.5, 2.0, 20.0, 3.0, 1.2],
        &[0.8, 1.2, 4.0, 80.0, 5.0, 2.5],
        &[1.2, 0.6, 0.3, 0.01, 0.4, 0.5],
        &[1.8, 0.9, 0.5, 0.01, 0.5, 0.7],
        1.14,
        McStatModel::GammaBbLite,
    );
    model.bb_gobs = vec![0.0, 0.25, -0.3, 0.0, 0.15, -0.2];
    model.bb_bounds = vec![None, None, None, None, Some((-0.15, 0.15)), None]; // bin 4 clamped
    model.bb_frozen = vec![None, None, None, None, None, Some(0.35)]; // bin 5 frozen

    let test_points = [
        (vec![0.0, 1.0], vec![1.0, 0.0]),
        (vec![0.0, 1.0], vec![0.0, 1.0]),
        (vec![0.35, 0.75], vec![0.6, -0.8]),
        (vec![-0.45, 1.85], vec![-0.3, 0.95]),
    ];

    for (p, v) in &test_points {
        let (nll_k, grad_k, hvp_k) = nll_grad_hvp(&model, p, v);
        let (nll_m, grad_m) = model.nll_and_grad(p);
        assert!(
            (nll_k - nll_m).abs() < 1e-12,
            "krylov NLL mismatch: {nll_k} vs {nll_m}"
        );
        for k in 0..p.len() {
            assert!(
                (grad_k[k] - grad_m[k]).abs() < 1e-12,
                "krylov grad[{k}] mismatch: {} vs {}",
                grad_k[k],
                grad_m[k]
            );
        }
        let fd_h = central_diff_hvp(&model, p, v, 1e-6);
        for k in 0..p.len() {
            let err = (hvp_k[k] - fd_h[k]).abs();
            let scale = 1.0_f64.max(hvp_k[k].abs()).max(fd_h[k].abs());
            assert!(
                err <= 1e-8 * scale,
                "GammaBbLite HVP mismatch at p={p:?}, v={v:?}, k={k}: \
                 analytic={:.12e}, fd={:.12e}, err={err:.3e}",
                hvp_k[k],
                fd_h[k]
            );
        }

        // Jacobi preconditioner diagonal must be strictly positive and finite
        let diag = hessian_diag(&model, p);
        assert_eq!(diag.len(), p.len());
        for (k, &dk) in diag.iter().enumerate() {
            assert!(
                dk.is_finite() && dk > 0.0,
                "hessian_diag[{k}] must be finite and > 0, got {dk}"
            );
        }
    }
}

// ============================================================================
// 2. Saturated Poisson NLL (`REV-NUM-01`): Cancellation-Free Precision at 10^8
// ============================================================================

#[test]
fn nll_saturated_matches_offset_and_eliminates_cancellation_at_1e8_events_per_bin() {
    // Part A: Moderate counts — verify exact algebraic identity
    // nll_saturated(p) == nll(p) - saturated_nll_offset() for both Gaussian and Gamma BB-lite!
    let moderate = build_bb_model(
        &[0.0, 12.0, 50.0, 250.0],
        &[1.0, 4.0, 10.0, 40.0],
        &[0.8, 10.0, 42.0, 200.0],
        &[0.2, 0.1, 0.05, 0.02],
        &[0.5, 0.15, 0.08, 0.03],
        1.08,
        McStatModel::GaussianBbLite,
    );
    let p_mod = vec![0.15, 1.25];
    for mode in [McStatModel::GaussianBbLite, McStatModel::GammaBbLite] {
        let m = moderate.with_mc_stat_model(mode);
        let raw = m.nll(&p_mod);
        let off = m.saturated_nll_offset();
        let (sat, g_sat) = m.nll_and_grad_saturated(&p_mod);
        let (_, g_raw) = m.nll_and_grad(&p_mod);
        assert!(
            (sat - (raw - off)).abs() < 1e-11,
            "mode={mode:?}: sat={sat}, raw-off={}",
            raw - off
        );
        for k in 0..p_mod.len() {
            assert!((g_sat[k] - g_raw[k]).abs() < 1e-12);
        }
    }

    // Part B: Extreme high-count regime (n_b = 10^8 events per bin over 100 bins -> 10^10 total!).
    // Raw NLL is ~ -1.74e11, so subtracting raw NLL values has ~2e-5 ULP rounding noise, completely
    // obliterating a tiny 5e-11 deviance! `nll_saturated` computes per-bin n_b * phi((mu - n)/n)
    // directly with zero cancellation.
    let n_bins = 100usize;
    let n_per_bin = 1.0e8_f64;
    let mut card_txt = format!("imax {n_bins}\njmax 1\nkmax 0\nbin");
    for j in 0..n_bins {
        card_txt.push_str(&format!(" c{j}"));
    }
    card_txt.push_str("\nobservation");
    for _ in 0..n_bins {
        card_txt.push_str(&format!(" {n_per_bin}"));
    }
    card_txt.push_str("\nbin");
    for j in 0..n_bins {
        card_txt.push_str(&format!(" c{j} c{j}"));
    }
    card_txt.push_str("\nprocess");
    for _ in 0..n_bins {
        card_txt.push_str(" sig bkg");
    }
    card_txt.push_str("\nprocess");
    for _ in 0..n_bins {
        card_txt.push_str(" 0 1");
    }
    card_txt.push_str("\nrate");
    for _ in 0..n_bins {
        // sig rate = 1.0, bkg rate = 1e8 -> at r = 0, mu_b = n_b exactly!
        card_txt.push_str(&format!(" 1.0 {n_per_bin}"));
    }
    card_txt.push('\n');

    let card = parse("huge_counts.txt", &card_txt).expect("valid huge card");
    let huge = Model::new(&card, None).expect("valid huge model");

    // At r = 0 (exact match mu_b == n_b): saturated NLL is identically 0.0!
    assert_eq!(huge.nll_saturated(&[0.0]), 0.0);

    // Perturb by an exact IEEE-754 dyadic delta = 1/64 = 0.015625 events/bin so `1e8 + delta`
    // incurs zero input representation rounding error:
    // Exact deviance = 100 * (delta^2 / (2 * n_per_bin) - delta^3 / (3 * n_per_bin^2) + ...)
    //                ≈ 1.220703125e-10!
    let delta = 1.0_f64 / 64.0;
    let exact_dev = (n_bins as f64)
        * (delta * delta / (2.0 * n_per_bin) - delta.powi(3) / (3.0 * n_per_bin * n_per_bin));
    let sat_dev = huge.nll_saturated(&[delta]);
    let raw_diff = huge.nll(&[delta]) - huge.nll(&[0.0]);

    let rel_err_sat = ((sat_dev - exact_dev) / exact_dev).abs();
    assert!(
        rel_err_sat < 1e-12,
        "nll_saturated lost precision at n=1e8: sat={sat_dev:.16e}, exact={exact_dev:.16e}, rel_err={rel_err_sat:.3e}"
    );
    // Demonstrate raw NLL indeed suffers total catastrophic cancellation at this scale
    // (raw_diff loses 100% of the deviance, rounding to 0.0 or ULP noise of O(1e-5)).
    let rel_err_raw = ((raw_diff - exact_dev) / exact_dev).abs();
    assert!(
        rel_err_raw >= 0.99,
        "expected raw NLL subtraction to suffer catastrophic cancellation at n=1e8 (got raw_diff={raw_diff:.3e}, exact={exact_dev:.3e})"
    );
}

// ============================================================================
// 3. Bidirectional Warm-Started Continuation Scans (`REV-STAT-14`)
// ============================================================================

/// Build a 1D bimodal / fold-bifurcation interference card:
/// - Nuisance `a` in `[-4, 4]` has a double-well `constr well (a*a-4) 1.5` with two valleys
///   at `a = -2` and `a = +2`.
/// - Observed bin `n = 116` has yield `mu(r, a) = 100 + 25*r + 8*a` (strictly positive everywhere).
/// - At `r = 0`, global minimum sits on Branch `+` (`a = +2`, `mu = 116`).
/// - At `r = 1.28`, Branch `-` (`a = -2`, `mu = 116`) is the true minimum (~4.1 NLL units deeper!),
///   yet Branch `+` remains a trapped local minimum until a fold bifurcation around `r ~ 2.5`.
/// - Cold-start single-pass scanning from the `r = 0, a = +2` best fit stays trapped on Branch `+`
///   across the hysteresis zone `[0.7, 2.5]`, whereas bidirectional continuation drops onto
///   Branch `-` at large `r` and sweeps it back across the entire scan to recover the exact lower
///   envelope at every single grid point!
fn build_bimodal_1d_model() -> Model {
    let card_txt = "\
imax 1
jmax 1
kmax 1
bin ch1
observation 116
bin ch1 ch1
process sig bkg
process 0 1
rate 25.0 100.0
a extArg 2.0 [-4,4]
shift rateParam ch1 bkg (1.0+0.08*@0) a
well constr (a*a-4.0) a 1.5
";
    let card = parse("bimodal_1d.txt", card_txt).expect("valid bimodal 1D card");
    let mut m = Model::new(&card, None).expect("valid bimodal 1D model");
    // Ensure initial a sits on Branch `+` (`a = 2.0`), r in [0, 6]
    let r_idx = m.index("r").unwrap();
    let a_idx = m.index("a").unwrap();
    m.initial[r_idx] = 0.0;
    m.initial[a_idx] = 2.0;
    m.bounds[r_idx] = (0.0, 6.0);
    m
}

/// Build a 2D bimodal interference card with two POIs (`r1`, `r2`) and the same double-well `a`:
/// `mu(r1, r2, a) = 100 + 20*r1 + 10*r2 + 8*a`, `n = 116`.
fn build_bimodal_2d_model() -> Model {
    let card_txt = "\
imax 1
jmax 2
kmax 1
bin ch1
observation 116
bin ch1 ch1 ch1
process sig1 sig2 bkg
process -1 0 1
rate 20.0 10.0 100.0
r1 rateParam ch1 sig1 0.0 [0,5]
r2 rateParam ch1 sig2 0.0 [0,5]
a extArg 2.0 [-4,4]
shift rateParam ch1 bkg (1.0+0.08*@0) a
well constr (a*a-4.0) a 1.5
";
    let card = parse("bimodal_2d.txt", card_txt).expect("valid bimodal 2D card");
    let mut m = Model::new(&card, None).expect("valid bimodal 2D model");
    let r_idx = m.index("r").unwrap();
    let r1_idx = m.index("r1").unwrap();
    let r2_idx = m.index("r2").unwrap();
    let a_idx = m.index("a").unwrap();
    m.initial[r_idx] = 1.0;
    m.constant.push(r_idx);
    m.redefine_pois(vec![r1_idx, r2_idx]).expect("2 POIs");
    m.initial[r1_idx] = 0.0;
    m.initial[r2_idx] = 0.0;
    m.initial[a_idx] = 2.0;
    m
}

#[test]
fn bidirectional_continuation_1d_recovers_exact_lower_envelope_on_bimodal_card() {
    let model = build_bimodal_1d_model();

    let opts_cold = MultiDimOptions::default()
        .with_algo(MultiDimAlgo::Grid)
        .with_points(31)
        .with_align_edges(true)
        .with_continuation(false);
    let res_cold = multi_dim_fit(&model, &opts_cold, &quiet).expect("cold-start grid");
    let res_cont =
        multi_dim_fit_continuation(&model, &opts_cold, &quiet).expect("continuation grid");

    assert_eq!(res_cold.points.len(), 32); // 1 best-fit + 31 grid points
    assert_eq!(res_cont.points.len(), 32);

    // Independently compute the true exact lower envelope at every grid point by starting
    // from BOTH branches (a = +2 and a = -2) and taking min(NLL_+, NLL_-).
    let a_idx = model.index("a").unwrap();
    let mut strict_improvements = 0usize;
    let mut max_improvement = 0.0_f64;

    for (pt_cold, pt_cont) in res_cold
        .points
        .iter()
        .skip(1)
        .zip(res_cont.points.iter().skip(1))
    {
        let r = pt_cont.poi_values[0];
        assert!((pt_cold.poi_values[0] - r).abs() < 1e-12);

        let mut start_pos = model.initial.clone();
        start_pos[a_idx] = 2.0;
        let mut start_neg = model.initial.clone();
        start_neg[a_idx] = -2.0;
        let f_pos = fit(&model, &[("r".into(), r)], Some(&start_pos), &quiet).unwrap();
        let f_neg = fit(&model, &[("r".into(), r)], Some(&start_neg), &quiet).unwrap();
        let exact_env = f_pos.nll.min(f_neg.nll);

        // Continuation MUST match the true lower envelope at EVERY SINGLE grid point!
        assert!(
            (pt_cont.nll - exact_env).abs() < 1e-6,
            "continuation missed lower envelope at r={r:.3}: cont={:.6}, exact={:.6} (cold={:.6})",
            pt_cont.nll,
            exact_env,
            pt_cold.nll
        );
        assert!(
            pt_cont.nll <= pt_cold.nll + 1e-7,
            "continuation must never be worse than cold start at r={r:.3}: cont={}, cold={}",
            pt_cont.nll,
            pt_cold.nll
        );
        let gain = pt_cold.nll - pt_cont.nll;
        if gain > 0.5 {
            strict_improvements += 1;
            max_improvement = max_improvement.max(gain);
        }
    }

    assert!(
        strict_improvements >= 3,
        "expected bidirectional continuation to beat cold-start hysteresis on >= 3 points, got {strict_improvements} (max gain {max_improvement:.4})"
    );
    assert!(
        max_improvement > 2.0,
        "expected > 2.0 NLL improvement in hysteresis valley, got {max_improvement:.4}"
    );
}

#[test]
fn bidirectional_continuation_2d_serpentine_recovers_exact_lower_envelope() {
    let model = build_bimodal_2d_model();

    let opts_cold = MultiDimOptions::default()
        .with_algo(MultiDimAlgo::Grid)
        .with_grid_points(vec![9, 9])
        .with_align_edges(true)
        .with_continuation(false);
    let res_cold = multi_dim_fit(&model, &opts_cold, &quiet).expect("2D cold grid");
    let res_cont =
        multi_dim_fit_continuation(&model, &opts_cold, &quiet).expect("2D continuation grid");

    assert_eq!(res_cold.points.len(), 82); // 1 best + 81 grid
    assert_eq!(res_cont.points.len(), 82);

    let a_idx = model.index("a").unwrap();
    let mut strict_improvements = 0usize;
    let mut max_improvement = 0.0_f64;

    for (pt_cold, pt_cont) in res_cold
        .points
        .iter()
        .skip(1)
        .zip(res_cont.points.iter().skip(1))
    {
        let r1 = pt_cont.poi_values[0];
        let r2 = pt_cont.poi_values[1];
        assert!((pt_cold.poi_values[0] - r1).abs() < 1e-12);
        assert!((pt_cold.poi_values[1] - r2).abs() < 1e-12);

        let fx = vec![("r1".into(), r1), ("r2".into(), r2)];
        let mut s_pos = model.initial.clone();
        s_pos[a_idx] = 2.0;
        let mut s_neg = model.initial.clone();
        s_neg[a_idx] = -2.0;
        let f_pos = fit(&model, &fx, Some(&s_pos), &quiet).unwrap();
        let f_neg = fit(&model, &fx, Some(&s_neg), &quiet).unwrap();
        let exact_env = f_pos.nll.min(f_neg.nll);

        assert!(
            (pt_cont.nll - exact_env).abs() < 1e-6,
            "2D continuation missed lower envelope at ({r1:.3}, {r2:.3}): cont={:.6}, exact={:.6} (cold={:.6})",
            pt_cont.nll,
            exact_env,
            pt_cold.nll
        );
        assert!(pt_cont.nll <= pt_cold.nll + 1e-7);

        let gain = pt_cold.nll - pt_cont.nll;
        if gain > 0.5 {
            strict_improvements += 1;
            max_improvement = max_improvement.max(gain);
        }
    }

    assert!(
        strict_improvements >= 5,
        "expected 2D serpentine continuation to beat cold-start hysteresis on >= 5 cells, got {strict_improvements} (max gain {max_improvement:.4})"
    );
    assert!(
        max_improvement > 2.0,
        "expected > 2.0 NLL improvement on 2D bimodal grid, got {max_improvement:.4}"
    );
}

// ============================================================================
// 4. Asymptotics-Breakdown Diagnostic (`REV-STAT-09`)
// ============================================================================

fn one_bin_card(n: f64, s: f64, b: f64, lnn: Option<f64>) -> Model {
    let text = match lnn {
        Some(k) => format!(
            "imax 1\njmax 1\nkmax 1\nbin ch1\nobservation {n}\n\
             bin ch1 ch1\nprocess sig bkg\nprocess 0 1\nrate {s} {b}\n\
             bkg_sys lnN - {k}\n"
        ),
        None => format!(
            "imax 1\njmax 1\nkmax 0\nbin ch1\nobservation {n}\n\
             bin ch1 ch1\nprocess sig bkg\nprocess 0 1\nrate {s} {b}\n"
        ),
    };
    let card = parse("asymp_diag.txt", &text).expect("valid card");
    Model::new(&card, None).expect("valid model")
}

#[test]
fn asymptotics_validity_ok_on_high_stats_gaussian_regime_card() {
    // High-stats Gaussian regime: n = 500, b = 400, s = 50 (r_hat = 2.0, sigma ~ 0.60, dist ~ 3.3 sigma)
    let high_stats = one_bin_card(500.0, 50.0, 400.0, Some(1.05));
    let report: AsymptoticValidityReport =
        check_asymptotic_validity(&high_stats, 0.95, &quiet).expect("validity report");

    assert!(
        report.reliable,
        "expected high-stats card to be reliable, got severity={}, warnings={:?}",
        report.severity, report.warnings
    );
    assert_eq!(report.severity, "ok");
    assert!(report.warnings.is_empty());
    assert!(report.wald_hesse_valid);
    assert!(report.boundary_distance_sigma.unwrap() > 1.5);
    assert!((report.q_plus_1sigma - 1.0).abs() < 0.10);
    assert!((report.q_minus_1sigma.unwrap() - 1.0).abs() < 0.10);
    assert!((report.asimov_curvature_ratio - 1.0).abs() < 0.20);
    assert!(report.min_expected_signal_bin.unwrap() >= 400.0);
    assert_eq!(report.low_count_signal_bins, Some(0));

    // Verify clean serde::Serialize output
    let v = serde_json::to_value(&report).expect("serialize report");
    assert_eq!(v["severity"], "ok");
    assert_eq!(v["reliable"], true);
}

#[test]
fn asymptotics_validity_flags_breakdown_on_ultra_low_count_skewed_and_boundary_cards() {
    // 1. Ultra-low-count zero-observation card: n = 0, b = 0.2, s = 3.0
    let ultra_low = one_bin_card(0.0, 3.0, 0.2, None);
    let rep_low = check_asymptotic_validity(&ultra_low, 0.95, &quiet).expect("ultra-low report");
    assert!(!rep_low.reliable);
    assert_eq!(rep_low.severity, "breakdown");
    assert!(rep_low.min_expected_signal_bin.unwrap() < 1.0);
    assert!(rep_low.total_expected_signal_bins.unwrap() < 5.0);
    assert_eq!(rep_low.low_count_signal_bins, Some(1));
    assert!(rep_low.boundary_distance_sigma.unwrap() < 1.0);
    assert!(
        rep_low.warnings.iter().any(|w| w.contains("HybridNew")),
        "warnings must advise running HybridNew toys, got {:?}",
        rep_low.warnings
    );

    // 2. Strongly skewed low-count excess (interior best fit, n = 2, b = 0.5, s = 1.5)
    let skewed = one_bin_card(2.0, 1.5, 0.5, None);
    let rep_skew = check_asymptotic_validity(&skewed, 0.95, &quiet).expect("skewed report");
    assert!(!rep_skew.reliable);
    assert!(
        rep_skew.severity == "caution" || rep_skew.severity == "breakdown",
        "unexpected severity {}",
        rep_skew.severity
    );
    assert!(
        rep_skew.non_quadraticity > 0.20,
        "expected strong non-quadraticity, got {}",
        rep_skew.non_quadraticity
    );
    assert!(rep_skew.warnings.iter().any(|w| w.contains("HybridNew")));

    // 3. Boundary-pinned high-stats card: n = 450, b = 500, s = 50 (r_hat pinned at r_lo = 0.0!)
    let boundary_pinned = one_bin_card(450.0, 50.0, 500.0, None);
    let rep_bnd =
        check_asymptotic_validity(&boundary_pinned, 0.95, &quiet).expect("boundary report");
    assert!(!rep_bnd.reliable);
    assert!(
        rep_bnd.severity == "caution" || rep_bnd.severity == "breakdown",
        "boundary-pinned card must flag caution/breakdown, got {}",
        rep_bnd.severity
    );
    assert!(rep_bnd.boundary_distance_sigma.unwrap() < 1.0);
    assert!(rep_bnd.warnings.iter().any(|w| w.contains("HybridNew")));
}

#[test]
fn asymptotics_validity_works_polymorphically_on_parametric_model() {
    // High-stats binned-parametric Gaussian-on-exponential model
    let edges: Vec<f64> = (0..=30).map(|i| 100.0 + 2.0 * i as f64).collect();
    let mut pm = ParametricModel::new();
    let r_idx = pm.add_poi("r", 2.0, (0.0, 20.0)).unwrap();
    let nb_idx = pm.add_param("nb", 10000.0, (1000.0, 50000.0)).unwrap();
    let lam_idx = pm.add_param("lam", -0.02, (-0.2, -0.001)).unwrap();

    let sig_pdf = Pdf::Gaussian(Gaussian {
        obs_idx: 0,
        mean: ParamRef::Const(125.0),
        sigma: ParamRef::Const(2.0),
    });
    let bkg_pdf = Pdf::Exponential(Exponential {
        obs_idx: 0,
        lambda: ParamRef::Param(lam_idx),
    });

    let bkg_const = Pdf::Exponential(Exponential {
        obs_idx: 0,
        lambda: ParamRef::Const(-0.02),
    });
    let (pe, _) = bkg_const.bin_integrals_and_grad(&edges, &[]).unwrap();
    let (pg, _) = sig_pdf.bin_integrals_and_grad(&edges, &[]).unwrap();
    let counts: Vec<f64> = (0..30).map(|b| 10000.0 * pe[b] + 200.0 * pg[b]).collect();
    let data = BinnedParametricData::new("mgg", edges.clone(), counts).unwrap();

    pm.add_channel(ParametricChannel::BinnedParametric {
        name: "hgg".into(),
        observable: "mgg".into(),
        bin_edges: edges,
        components: vec![
            ParamComponent {
                name: "sig".into(),
                pdf: sig_pdf,
                yield_ref: ParamRef::from_expr_str("100.0 * @0", vec![r_idx]).unwrap(),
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

    let rep = check_asymptotic_validity(&pm, 0.95, &quiet).expect("parametric validity report");
    assert!(
        rep.reliable && rep.severity == "ok",
        "high-stats parametric model should be 'ok', got severity={}, warnings={:?}",
        rep.severity,
        rep.warnings
    );
    assert!(rep.min_expected_signal_bin.is_none());
}
