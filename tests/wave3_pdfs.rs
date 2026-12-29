//! Comprehensive verification suite for the Wave 3 pure-Rust differentiable analytic PDF library (`G2.04`).
//!
//! Covers:
//! 1. Special functions (`faddeeva` + derivative, `erfcx`, `exp_integral_and_deriv`, `landau_pdf`/`cdf`,
//!    Gauss–Legendre 32/64-pt & adaptive Gauss–Kronrod quadrature) against live ROOT 6.30.07.
//! 2. Exact offline oracle parity against live ROOT 6.30.07 / RooFit / CMS Combine (`cascades-combine`)
//!    for every PDF family and combinator.
//! 3. Central finite-difference gradient audit (`< 1e-6` relative error) across ALL 19 `Pdf` variants
//!    for `eval_unnorm_and_grad`, `integral_and_grad`, `eval_norm_and_grad`, `eval_log_norm_batch`
//!    (unweighted & weighted), and `bin_integrals_and_grad`.
//! 4. Edge-case stability (`n -> 1`, `lambda -> 0`, `alpha -> -1`, Voigtian `sigma -> 0` / `width -> 0`,
//!    negative `alpha` in `CrystalBall`, 2D factorized & conditional `ProdPdf`, `ParamRef::Expr`).
//! 5. Deterministic sampling & Pearson chi-squared goodness-of-fit against exact analytic bin integrals.

// Verbatim 17-digit oracle literals recorded from live ROOT 6.30.07 / RooFit.
#![allow(clippy::excessive_precision)]

use hep_combine::fit::Rng;
use hep_combine::pdfs::special::{
    adaptive_integrate, adaptive_integrate_vec, erfc, erfcx, exp_integral_and_deriv, faddeeva,
    faddeeva_and_deriv, gauss_legendre_32, gauss_legendre_64, landau_cdf, landau_pdf,
    landau_pdf_and_deriv, QuadConfig,
};
use hep_combine::pdfs::{
    AddMode, AddPdf, Argus, Bernstein, BreitWigner, Chebychev, CrystalBall, Dijet,
    DoubleCrystalBall, Exponential, Gaussian, GenericArg, GenericPdf, HistInterpolation, HistPdf,
    Landau, Laurent, ParamRef, ParametricShapeBinPdf, Pdf, PowerLaw, ProdFactor, ProdPdf, SumExp,
    VarBinding, Voigtian,
};

fn assert_rel_close(label: &str, got: f64, expected: f64, rtol: f64, atol: f64) {
    assert!(
        got.is_finite(),
        "{label}: non-finite value got={got} (expected={expected})"
    );
    let diff = (got - expected).abs();
    let tol = atol + rtol * expected.abs().max(got.abs());
    assert!(
        diff <= tol,
        "{label}: got={got:.15e}, expected={expected:.15e}, diff={diff:.3e} > tol={tol:.3e}"
    );
}

fn central_fd<F: FnMut(&[f64]) -> f64>(params: &[f64], idx: usize, step: f64, mut f: F) -> f64 {
    let mut p_plus = params.to_vec();
    let mut p_minus = params.to_vec();
    p_plus[idx] += step;
    p_minus[idx] -= step;
    (f(&p_plus) - f(&p_minus)) / (2.0 * step)
}

/// Audit analytic gradients against central finite differences (`< 1e-6` rel error) for:
/// `eval_unnorm_and_grad`, `integral_and_grad`, `eval_norm_and_grad`, `eval_log_norm_batch`
/// (unweighted & weighted), and (for 1D PDFs) `bin_integrals_and_grad`.
#[allow(clippy::too_many_arguments)]
fn audit_pdf_gradients(
    name: &str,
    pdf: &Pdf,
    params: &[f64],
    domain: &[(f64, f64)],
    x_point: &[f64],
    batch_cols: &[&[f64]],
    bin_edges: Option<&[f64]>,
    check_unnorm_and_integral: bool,
) {
    let n_p = params.len();
    let rtol = 1e-6;
    let atol = 1e-8;

    // 1. eval_unnorm_and_grad & integral_and_grad
    if check_unnorm_and_integral {
        let mut g_unnorm = vec![0.0; n_p];
        let _ = pdf.eval_unnorm_and_grad(x_point, params, &mut g_unnorm);
        let mut g_int = vec![0.0; n_p];
        let _ = pdf
            .integral_and_grad(domain, params, &mut g_int)
            .unwrap_or_else(|e| panic!("{name} integral_and_grad failed: {e}"));

        for j in 0..n_p {
            let step = 1e-6 * params[j].abs().max(1.0);
            let fd_u = central_fd(params, j, step, |p| pdf.eval_unnorm(x_point, p));
            assert_rel_close(
                &format!("{name} eval_unnorm grad[{j}]"),
                g_unnorm[j],
                fd_u,
                rtol,
                atol,
            );
            let fd_i = central_fd(params, j, step, |p| pdf.integral(domain, p).unwrap());
            assert_rel_close(
                &format!("{name} integral grad[{j}]"),
                g_int[j],
                fd_i,
                rtol,
                atol,
            );
        }
    }

    // 2. eval_norm_and_grad
    let mut g_norm = vec![0.0; n_p];
    let _ = pdf
        .eval_norm_and_grad(x_point, domain, params, &mut g_norm)
        .unwrap_or_else(|e| panic!("{name} eval_norm_and_grad failed: {e}"));
    for j in 0..n_p {
        let step = 1e-6 * params[j].abs().max(1.0);
        let fd_n = central_fd(params, j, step, |p| {
            pdf.eval_norm(x_point, domain, p).unwrap()
        });
        assert_rel_close(
            &format!("{name} eval_norm grad[{j}]"),
            g_norm[j],
            fd_n,
            rtol,
            atol,
        );
    }

    // 3. eval_log_norm_batch (unweighted and weighted)
    let n_ev = batch_cols[0].len();
    let weights: Vec<f64> = (0..n_ev).map(|i| 0.5 + 0.35 * ((i % 5) as f64)).collect();

    for (w_label, w_opt) in [("unweighted", None), ("weighted", Some(weights.as_slice()))] {
        let mut g_batch = vec![0.0; n_p];
        let ll = pdf
            .eval_log_norm_batch(batch_cols, domain, params, w_opt, &mut g_batch)
            .unwrap_or_else(|e| panic!("{name} eval_log_norm_batch({w_label}) failed: {e}"));

        // Cross-check batch value against direct sum of ln(eval_norm)
        let mut manual_ll = 0.0;
        let mut x_ev = vec![0.0; batch_cols.len()];
        for e in 0..n_ev {
            for (c, col) in batch_cols.iter().enumerate() {
                x_ev[c] = col[e];
            }
            let we = w_opt.map_or(1.0, |w| w[e]);
            manual_ll += we * pdf.eval_norm(&x_ev, domain, params).unwrap().ln();
        }
        assert_rel_close(
            &format!("{name} batch({w_label}) ll value"),
            ll,
            manual_ll,
            1e-12,
            1e-12,
        );

        for j in 0..n_p {
            let step = 1e-6 * params[j].abs().max(1.0);
            let fd_b = central_fd(params, j, step, |p| {
                pdf.eval_log_norm_batch(batch_cols, domain, p, w_opt, &mut [])
                    .unwrap()
            });
            assert_rel_close(
                &format!("{name} batch({w_label}) grad[{j}]"),
                g_batch[j],
                fd_b,
                rtol,
                atol,
            );
        }
    }

    // 4. bin_integrals_and_grad (1D)
    if let Some(edges) = bin_edges {
        let (probs, grads) = pdf
            .bin_integrals_and_grad(edges, params)
            .unwrap_or_else(|e| panic!("{name} bin_integrals_and_grad failed: {e}"));
        let prob_sum: f64 = probs.iter().sum();
        assert_rel_close(&format!("{name} bin prob sum"), prob_sum, 1.0, 1e-12, 1e-12);
        for j in 0..n_p {
            let grad_sum: f64 = grads.iter().map(|g| g[j]).sum();
            assert_rel_close(
                &format!("{name} bin grad sum[{j}]"),
                grad_sum,
                0.0,
                1e-10,
                1e-10,
            );
            let step = 1e-6 * params[j].abs().max(1.0);
            let mut p_plus = params.to_vec();
            let mut p_minus = params.to_vec();
            p_plus[j] += step;
            p_minus[j] -= step;
            let (pr_p, _) = pdf.bin_integrals_and_grad(edges, &p_plus).unwrap();
            let (pr_m, _) = pdf.bin_integrals_and_grad(edges, &p_minus).unwrap();
            for b in 0..probs.len() {
                let fd = (pr_p[b] - pr_m[b]) / (2.0 * step);
                assert_rel_close(
                    &format!("{name} bin[{b}] grad[{j}]"),
                    grads[b][j],
                    fd,
                    rtol,
                    atol,
                );
            }
        }
    }
}

// ============================================================================
// 1. Special Functions & Quadrature Tests (vs live ROOT 6.30.07)
// ============================================================================

#[test]
fn special_faddeeva_matches_live_root_and_exact_derivative() {
    // Exact reference values from live ROOT 6.30.07 `RooMath::faddeeva` in `cascades-combine`
    let cases = [
        (0.0, 0.0, 1.0, 0.0),
        (0.0, 0.5, 0.6156903441929258, 0.0),
        (0.0, 5.0, 0.11070463773306863, 0.0),
        (1.0, 0.0, 0.36787944117144245, 0.607157705841394),
        (1.0, 1.0, 0.3047442052569125, 0.20821893820283174),
        (3.5, 0.2, 0.010632925912288656, 0.1681024080666991),
        (0.2, 3.5, 0.15486825226838213, 0.008243380615946271),
        (10.0, 0.1, 0.0005728123649610732, 0.05669957702863536),
        (0.01, 0.01, 0.9887176929549543, 0.011085296057477004),
        (-2.3, 0.7, 0.09058529180617156, -0.2349522774803698),
        (15.0, 12.0, 0.018383366417049577, 0.022916945280206255),
        (0.0, 50.0, 0.011281536265323772, 0.0),
        (50.0, 0.01, 2.2581136546943872e-6, 0.011286049332806187),
        (1.5, 0.001, 0.10572015870331429, 0.4829111338981165),
        (0.5, -0.3, 1.0133165720153525, 0.8067757668882947),
        (-3.0, -2.0, -0.08133907992862738, -0.12108616246299846),
    ];

    for &(re, im, ref_re, ref_im) in &cases {
        let (wr, wi) = faddeeva(re, im);
        assert_rel_close(&format!("faddeeva({re},{im}).re"), wr, ref_re, 1e-13, 1e-15);
        assert_rel_close(&format!("faddeeva({re},{im}).im"), wi, ref_im, 1e-13, 1e-15);

        // Cauchy-Riemann check of exact derivative w'(z) = dw/dx = -i dw/dy
        let (_, (dwr, dwi)) = faddeeva_and_deriv(re, im);
        let h = 1e-6;
        let (wp_r, wp_i) = faddeeva(re + h, im);
        let (wm_r, wm_i) = faddeeva(re - h, im);
        let fd_r = (wp_r - wm_r) / (2.0 * h);
        let fd_i = (wp_i - wm_i) / (2.0 * h);
        assert_rel_close(&format!("w'({re},{im}).re"), dwr, fd_r, 1e-7, 1e-9);
        assert_rel_close(&format!("w'({re},{im}).im"), dwi, fd_i, 1e-7, 1e-9);
    }

    // Real-axis accuracy even at x = 7.6 (where ROOT's RooMath::faddeeva loses sign):
    let (wr_76, _) = faddeeva(7.6, 0.0);
    assert_rel_close(
        "faddeeva(7.6,0).re",
        wr_76,
        (-7.6_f64 * 7.6).exp(),
        1e-14,
        0.0,
    );
}

#[test]
fn special_erfcx_exp_integral_landau_and_quadrature() {
    // erfcx consistency across negative, moderate, and large arguments
    for &x in &[-2.5, -0.5, 0.0, 0.5, 3.5, 4.0, 10.0, 50.0, 500.0] {
        let v = erfcx(x);
        assert!(v.is_finite() && v > 0.0);
        if x < 4.0 {
            assert_rel_close(
                &format!("erfcx({x})"),
                v,
                (x * x).exp() * erfc(x),
                1e-13,
                1e-15,
            );
        } else {
            // Asymptotic check: erfcx(x) ~ 1/(sqrt(pi)*x) * (1 - 1/(2x^2) + ...)
            let (wr, _) = faddeeva(0.0, x);
            assert_rel_close(&format!("erfcx({x}) vs w(ix)"), v, wr, 1e-14, 1e-15);
        }
    }

    // exp_integral_and_deriv smooth through delta = 0
    for &delta in &[-20.0, -1.0, -1e-4, -1e-9, 0.0, 1e-9, 1e-4, 1.0, 20.0] {
        let (f, df) = exp_integral_and_deriv(delta, 1.2, 2.7);
        let h = 1e-6;
        let (fp, _) = exp_integral_and_deriv(delta + h, 1.2, 2.7);
        let (fm, _) = exp_integral_and_deriv(delta - h, 1.2, 2.7);
        assert_rel_close(
            &format!("exp_integral deriv(delta={delta})"),
            df,
            (fp - fm) / (2.0 * h),
            1e-7,
            1e-10,
        );
        if delta == 0.0 {
            assert_rel_close("exp_integral(0)", f, 1.5, 1e-14, 1e-15);
            assert_rel_close(
                "exp_integral_deriv(0)",
                df,
                0.5 * (2.7 * 2.7 - 1.2 * 1.2),
                1e-14,
                1e-15,
            );
        }
    }

    // Exact Landau PDF and CDF vs live ROOT::Math::landau_pdf / landau_cdf
    let landau_refs = [
        (-4.0, 3.3899538569407677e-9, 1.6484019655262756e-10),
        (-2.5, 0.009636924785912496, 0.0019619095322653307),
        (-1.0, 0.1513919113594072, 0.11361461881873715),
        (-0.22278, 0.1806556336344668, 0.24672309890673963),
        (0.0, 0.1788541609, 0.2868328584),
        (0.5, 0.165232275368718, 0.37328058188096785),
        (1.0, 0.145206637130862, 0.45101809166026235),
        (3.0, 0.07424765455676448, 0.6642059976988449),
        (8.0, 0.018090283936233322, 0.8534599564985834),
        (20.0, 0.0030049793941023563, 0.9434626465567623),
        (60.0, 0.0003082734329618656, 0.9822805777986541),
        (200.0, 2.611912443049517e-5, 0.994876062286428),
    ];
    for &(u, ref_pdf, ref_cdf) in &landau_refs {
        let (p, dp) = landau_pdf_and_deriv(u);
        let c = landau_cdf(u);
        assert_rel_close(&format!("landau_pdf({u})"), p, ref_pdf, 1e-6, 1e-12);
        assert_rel_close(&format!("landau_cdf({u})"), c, ref_cdf, 1e-6, 1e-12);

        // Derivative self-consistency d(cdf)/du == pdf and d(pdf)/du == dp
        let h = 1e-5;
        let fd_p = (landau_cdf(u + h) - landau_cdf(u - h)) / (2.0 * h);
        let fd_dp = (landau_pdf(u + h) - landau_pdf(u - h)) / (2.0 * h);
        assert_rel_close(&format!("d(landau_cdf)/du({u})"), p, fd_p, 1e-6, 1e-11);
        assert_rel_close(&format!("d(landau_pdf)/du({u})"), dp, fd_dp, 1e-5, 1e-9);
    }

    // Quadrature rules on analytic benchmark integrals
    let i32 = gauss_legendre_32(0.0, 1.0, |x| x.powi(10) * (-x).exp());
    let i64 = gauss_legendre_64(0.0, 1.0, |x| x.powi(10) * (-x).exp());
    let iad = adaptive_integrate(0.0, 1.0, 1e-13, 1e-15, 12, |x| x.powi(10) * (-x).exp()).unwrap();
    assert_rel_close("GL32 vs GL64", i32, i64, 1e-14, 1e-15);
    assert_rel_close("GL64 vs adaptive", i64, iad, 1e-13, 1e-15);

    // Adaptive vector quadrature on peaked Lorentzian + derivative
    let (v, dv) =
        adaptive_integrate_vec(-50.0, 50.0, 1, QuadConfig::default(), &[0.0], |x, out| {
            let g = 1.0 / (x * x + 0.01);
            out[0] = -g * g;
            g
        })
        .unwrap();
    let exact_v = 20.0 * (500.0_f64).atan();
    assert_rel_close("adaptive_vec peaked Lorentzian", v, exact_v, 1e-11, 1e-12);
    assert!(dv[0] < 0.0 && dv[0].is_finite());
}

// ============================================================================
// 2. Live ROOT 6.30.07 / RooFit / CMS Combine Oracle Tests
// ============================================================================

#[test]
fn roofit_oracle_gaussian_cb_doublecb() {
    let dom = [(100.0, 160.0)];

    // 1. RooGaussian (mu=125.3, sigma=2.4)
    let g = Pdf::Gaussian(Gaussian {
        obs_idx: 0,
        mean: ParamRef::Param(0),
        sigma: ParamRef::Param(1),
    });
    let pg = [125.3, 2.4];
    assert_rel_close(
        "RooGaussian Z",
        g.integral(&dom, &pg).unwrap(),
        6.0159078591144004,
        1e-13,
        0.0,
    );
    for &(xv, ref_u, ref_n) in &[
        (118.0, 0.009795148611162008, 0.0016282078849199576),
        (125.3, 1.0, 0.16622595016726363),
        (128.0, 0.5310959910353446, 0.08828193573987468),
        (140.0, 7.138147842919319e-9, 1.1865454076236671e-9),
    ] {
        assert_rel_close(
            "RooGaussian unnorm",
            g.eval_unnorm(&[xv], &pg),
            ref_u,
            1e-13,
            0.0,
        );
        assert_rel_close(
            "RooGaussian norm",
            g.eval_norm(&[xv], &dom, &pg).unwrap(),
            ref_n,
            1e-13,
            0.0,
        );
    }

    // 2a. RooCBShape (alpha > 0: left tail; note ROOT RooCBShape uses ApproxErf ~1.5e-11)
    let cb = Pdf::CrystalBall(CrystalBall {
        obs_idx: 0,
        mean: ParamRef::Param(0),
        sigma: ParamRef::Param(1),
        alpha: ParamRef::Param(2),
        n: ParamRef::Param(3),
    });
    let pcb_pos = [125.3, 2.4, 1.5, 3.2];
    assert_rel_close(
        "RooCBShape(+) Z",
        cb.integral(&dom, &pcb_pos).unwrap(),
        6.349784725050947,
        1e-10,
        0.0,
    );
    for &(xv, ref_u, ref_n) in &[
        (110.0, 0.007218374502527882, 0.0011367904291385194),
        (120.0, 0.1297097385901103, 0.0204274230082768),
        (125.3, 1.0, 0.1574856539710449),
        (130.0, 0.14696883489131893, 0.023145483076221884),
        (145.0, 2.3406024168967985e-15, 3.686113023112006e-16),
    ] {
        assert_rel_close(
            "RooCBShape(+) unnorm",
            cb.eval_unnorm(&[xv], &pcb_pos),
            ref_u,
            1e-13,
            0.0,
        );
        assert_rel_close(
            "RooCBShape(+) norm",
            cb.eval_norm(&[xv], &dom, &pcb_pos).unwrap(),
            ref_n,
            1e-10,
            0.0,
        );
    }

    // 2b. RooCBShape (alpha < 0: right tail)
    let pcb_neg = [125.3, 2.4, -1.4, 3.2];
    assert_rel_close(
        "RooCBShape(-) Z",
        cb.integral(&dom, &pcb_neg).unwrap(),
        6.451733902523195,
        1e-10,
        0.0,
    );
    for &(xv, ref_u, ref_n) in &[
        (110.0, 1.4962370710439565e-9, 2.319123965200729e-10),
        (122.0, 0.38855812751236474, 0.06022538024396889),
        (125.3, 1.0, 0.15499709304639983),
        (132.0, 0.08194793853456257, 0.01270169225400225),
        (150.0, 0.0023365412607726952, 0.00036215710320273785),
    ] {
        assert_rel_close(
            "RooCBShape(-) unnorm",
            cb.eval_unnorm(&[xv], &pcb_neg),
            ref_u,
            1e-13,
            0.0,
        );
        assert_rel_close(
            "RooCBShape(-) norm",
            cb.eval_norm(&[xv], &dom, &pcb_neg).unwrap(),
            ref_n,
            1e-10,
            0.0,
        );
    }

    // 2c. RooCBShape (n = 1.0 exactly)
    let pcb_n1 = [125.3, 2.4, 1.5, 1.0];
    assert_rel_close(
        "RooCBShape(n=1) Z",
        cb.integral(&dom, &pcb_n1).unwrap(),
        7.005306394216404,
        1e-10,
        0.0,
    );
    for &(xv, ref_u, ref_n) in &[
        (110.0, 0.039055935922808996, 0.005575193107192808),
        (121.0, 0.22584519468406963, 0.03223916014159322),
        (125.3, 1.0, 0.14274893112820905),
    ] {
        assert_rel_close(
            "RooCBShape(n=1) unnorm",
            cb.eval_unnorm(&[xv], &pcb_n1),
            ref_u,
            1e-13,
            0.0,
        );
        assert_rel_close(
            "RooCBShape(n=1) norm",
            cb.eval_norm(&[xv], &dom, &pcb_n1).unwrap(),
            ref_n,
            1e-10,
            0.0,
        );
    }

    // 3. RooDoubleCBFast (exact 15-digit parity with CMS Combine RooDoubleCBFast!)
    let dcb = Pdf::DoubleCrystalBall(DoubleCrystalBall {
        obs_idx: 0,
        mean: ParamRef::Param(0),
        sigma: ParamRef::Param(1),
        alpha_l: ParamRef::Param(2),
        n_l: ParamRef::Param(3),
        alpha_r: ParamRef::Param(4),
        n_r: ParamRef::Param(5),
    });
    let pdcb = [125.3, 2.4, 1.35, 4.5, 1.85, 6.2];
    assert_rel_close(
        "RooDoubleCBFast Z",
        dcb.integral(&dom, &pdcb).unwrap(),
        6.479296315161008,
        1e-13,
        0.0,
    );
    for &(xv, ref_u, ref_n) in &[
        (105.0, 0.0023590616733467633, 0.0003640922653632552),
        (120.0, 0.1433716163999193, 0.02212765236009376),
        (125.3, 1.0, 0.1543377477057322),
        (131.0, 0.07327467364202593, 0.011309048093782864),
        (150.0, 7.397799587506766e-5, 1.141759726314189e-5),
    ] {
        assert_rel_close(
            "RooDoubleCBFast unnorm",
            dcb.eval_unnorm(&[xv], &pdcb),
            ref_u,
            1e-13,
            0.0,
        );
        assert_rel_close(
            "RooDoubleCBFast norm",
            dcb.eval_norm(&[xv], &dom, &pdcb).unwrap(),
            ref_n,
            1e-13,
            0.0,
        );
    }

    // 3b. RooDoubleCBFast with ParamRef::Expr systematic shifts: mean = MH + dm, sigma = s0 * (1 + unc)
    let dcb_sys = Pdf::DoubleCrystalBall(DoubleCrystalBall {
        obs_idx: 0,
        mean: ParamRef::from_expr_str("@0 + @1", vec![0, 1]).unwrap(),
        sigma: ParamRef::from_expr_str("@0 * (1.0 + @1)", vec![2, 3]).unwrap(),
        alpha_l: ParamRef::Param(4),
        n_l: ParamRef::Param(5),
        alpha_r: ParamRef::Param(6),
        n_r: ParamRef::Param(7),
    });
    let psys = [125.0, 0.35, 1.6, 0.08, 1.4, 3.5, 1.9, 5.0];
    assert_rel_close(
        "DCB(Expr) Z",
        dcb_sys.integral(&dom, &psys).unwrap(),
        4.686257212670185,
        1e-11,
        0.0,
    );
    for &(xv, ref_n) in &[
        (115.0, 0.0020853685772037585),
        (125.35, 0.21338990896537013),
        (133.0, 0.0012124640480849617),
    ] {
        assert_rel_close(
            "DCB(Expr) norm",
            dcb_sys.eval_norm(&[xv], &dom, &psys).unwrap(),
            ref_n,
            1e-11,
            0.0,
        );
    }
}

#[test]
fn roofit_oracle_voigtian_bw_landau_argus() {
    // 4. RooVoigtian (Z boson lineshape: mu=91.1876, width=2.4952, sigma=1.8 on [60, 120])
    let dom_z = [(60.0, 120.0)];
    let voigt = Pdf::Voigtian(Voigtian {
        obs_idx: 0,
        mean: ParamRef::Param(0),
        width: ParamRef::Param(1),
        sigma: ParamRef::Param(2),
    });
    let pv = [91.1876, 2.4952, 1.8];
    for &(xv, ref_n) in &[
        (70.0, 0.0009258444787059889),
        (88.0, 0.06089446079501741),
        (91.1876, 0.14135029364645624),
        (94.5, 0.05736206418088182),
        (110.0, 0.0011804302375813666),
    ] {
        // ROOT RooVoigtian integrates numerically with ~1e-8 default tolerance on finite domains
        assert_rel_close(
            &format!("RooVoigtian norm({xv})"),
            voigt.eval_norm(&[xv], &dom_z, &pv).unwrap(),
            ref_n,
            1e-8,
            0.0,
        );
    }
    // Voigtian sigma=0 Cauchy limit & width=0 Gaussian limit vs live RooVoigtian
    let pv_s0 = [91.1876, 2.4952, 0.0];
    for &(xv, ref_n) in &[
        (85.0, 0.010238564656661089),
        (91.1876, 0.2620832593927384),
        (95.0, 0.02535185197927158),
    ] {
        assert_rel_close(
            &format!("RooVoigtian(sigma=0) norm({xv})"),
            voigt.eval_norm(&[xv], &dom_z, &pv_s0).unwrap(),
            ref_n,
            1e-8,
            0.0,
        );
    }
    let pv_w0 = [91.1876, 0.0, 1.8];
    let g_equiv = Pdf::Gaussian(Gaussian {
        obs_idx: 0,
        mean: ParamRef::Const(91.1876),
        sigma: ParamRef::Const(1.8),
    });
    for &(xv, ref_n) in &[
        (85.0, 0.0006020805696637535),
        (91.1876, 0.22163460286317488),
        (95.0, 0.023525103682339985),
    ] {
        let got = voigt.eval_norm(&[xv], &dom_z, &pv_w0).unwrap();
        let exact_g = g_equiv.eval_norm(&[xv], &dom_z, &[]).unwrap();
        assert_rel_close(
            &format!("Voigtian(width=0) vs exact Gaussian({xv})"),
            got,
            exact_g,
            1e-14,
            0.0,
        );
        assert_rel_close(
            &format!("RooVoigtian(width=0) norm({xv})"),
            got,
            ref_n,
            1e-7,
            0.0,
        );
    }

    // 5. RooBreitWigner
    let bw = Pdf::BreitWigner(BreitWigner {
        obs_idx: 0,
        mean: ParamRef::Param(0),
        width: ParamRef::Param(1),
    });
    let pbw = [91.1876, 2.4952];
    assert_rel_close(
        "RooBreitWigner Z",
        bw.integral(&dom_z, &pbw).unwrap(),
        2.4513763419397225,
        1e-12,
        0.0,
    );
    for &(xv, ref_u, ref_n) in &[
        (70.0, 0.002219899223380581, 0.0009055725901409415),
        (88.0, 0.08534389671383924, 0.034814685633421924),
        (91.1876, 0.6424646960509802, 0.2620832570908355),
        (94.5, 0.07981801798400849, 0.03256049127114043),
        (110.0, 0.0028132331147648665, 0.001147613716684079),
    ] {
        assert_rel_close(
            "RooBreitWigner unnorm",
            bw.eval_unnorm(&[xv], &pbw),
            ref_u,
            1e-13,
            0.0,
        );
        assert_rel_close(
            "RooBreitWigner norm",
            bw.eval_norm(&[xv], &dom_z, &pbw).unwrap(),
            ref_n,
            1e-12,
            0.0,
        );
    }

    // 6. RooLandau (mpv=12.5, sigma=2.3 on [0, 80])
    let dom_l = [(0.0, 80.0)];
    let landau = Pdf::Landau(Landau {
        obs_idx: 0,
        mpv: ParamRef::Param(0),
        sigma: ParamRef::Param(1),
    });
    let pl = [12.5, 2.3];
    assert_rel_close(
        "RooLandau Z",
        landau.integral(&dom_l, &pl).unwrap(),
        2.213482419812681,
        1e-6,
        0.0,
    );
    for &(xv, ref_u, ref_n) in &[
        (5.0, 8.475159358375304e-5, 3.8288803572664136e-5),
        (10.0, 0.14408491244815652, 0.06509422038253636),
        (12.5, 0.1788541609, 0.0808021601161557),
        (20.0, 0.06795038240588593, 0.030698406184602234),
        (50.0, 0.004562822400760858, 0.0020613772939506755),
    ] {
        assert_rel_close(
            "RooLandau unnorm",
            landau.eval_unnorm(&[xv], &pl),
            ref_u,
            1e-6,
            0.0,
        );
        assert_rel_close(
            "RooLandau norm",
            landau.eval_norm(&[xv], &dom_l, &pl).unwrap(),
            ref_n,
            1e-6,
            0.0,
        );
    }

    // 7. RooArgusBG (p = 0.5 and p = 0.75 on [5.20, 5.30]; note ROOT falls back to numeric integration
    // across the sqrt(m0 - x) cusp when p is a non-const RooRealVar, incurring ~1e-5 error, whereas our
    // s = sqrt(1 - (x/m0)^2) substitution is exact to 16 digits!)
    let dom_a = [(5.20, 5.30)];
    let argus = Pdf::Argus(Argus {
        obs_idx: 0,
        m0: ParamRef::Param(0),
        c: ParamRef::Param(1),
        p: ParamRef::Param(2),
    });
    let pa1 = [5.289, -20.0, 0.5];
    let exact_z_argus_half = 0.038683107623522665;
    let got_z_argus_half = argus.integral(&dom_a, &pa1).unwrap();
    assert_rel_close(
        "RooArgusBG(p=0.5) Z (exact analytic)",
        got_z_argus_half,
        exact_z_argus_half,
        1e-14,
        0.0,
    );
    assert_rel_close(
        "RooArgusBG(p=0.5) Z (live ROOT)",
        got_z_argus_half,
        0.03868350234479432,
        2e-5,
        0.0,
    );
    for &(xv, ref_u, ref_n) in &[
        (5.21, 0.4958075630523382, 12.817028784857676),
        (5.25, 0.4743447359023794, 12.262197245596933),
        (5.28, 0.28764915991066936, 7.435964751763968),
        (5.288, 0.10205045162417294, 2.6380871802810266),
        (5.295, 0.0, 0.0),
    ] {
        // Note: ROOT's RooArgusBG computes 1 - (x/m0)^2 directly, incurring 1.37e-13 cancellation
        // error at x = 5.288 (exact 50-digit value is 0.10205045162418695; our cancellation-free
        // ((m0 - x)/m0)*(1 + x/m0) formula hits 4e-16 relative error).
        assert_rel_close(
            "RooArgusBG(0.5) unnorm",
            argus.eval_unnorm(&[xv], &pa1),
            ref_u,
            2e-13,
            0.0,
        );
        assert_rel_close(
            "RooArgusBG(0.5) norm",
            argus.eval_norm(&[xv], &dom_a, &pa1).unwrap(),
            ref_n,
            2e-5,
            0.0,
        );
    }
    assert_rel_close(
        "RooArgusBG(0.5) unnorm at x=5.288 (exact 50-digit)",
        argus.eval_unnorm(&[5.288], &pa1),
        0.10205045162418695,
        1e-14,
        0.0,
    );
    let pa2 = [5.289, -20.0, 0.75];
    let exact_z_argus_075 = 0.01381150961218748;
    let got_z_argus_075 = argus.integral(&dom_a, &pa2).unwrap();
    assert_rel_close(
        "RooArgusBG(p=0.75) Z (exact)",
        got_z_argus_075,
        exact_z_argus_075,
        1e-11,
        0.0,
    );
    // ROOT's RooIntegrator1D integrates across the x = m0 = 5.289 cutoff kink inside [5.20, 5.30] (~5.4e-4 err)
    assert_rel_close(
        "RooArgusBG(p=0.75) Z (live ROOT)",
        got_z_argus_075,
        0.013804117064842861,
        1e-3,
        0.0,
    );
    for &(xv, ref_u, ref_n) in &[
        (5.21, 0.20574065610274922, 14.904296677310978),
        (5.25, 0.16514799470746258, 11.963676773509203),
        (5.288, 0.01423045458406598, 1.0308848090189657),
    ] {
        // ROOT's RooArgusBG incurs 2.07e-13 cancellation at x = 5.288 for p = 0.75; our
        // cancellation-free formula achieves 4.9e-16 relative error vs exact 50-digit reference.
        assert_rel_close(
            "RooArgusBG(0.75) unnorm",
            argus.eval_unnorm(&[xv], &pa2),
            ref_u,
            3e-13,
            0.0,
        );
        assert_rel_close(
            "RooArgusBG(0.75) norm",
            argus.eval_norm(&[xv], &dom_a, &pa2).unwrap(),
            ref_n,
            1e-3,
            0.0,
        );
    }
    assert_rel_close(
        "RooArgusBG(0.75) unnorm at x=5.288 (exact 50-digit)",
        argus.eval_unnorm(&[5.288], &pa2),
        0.014230454584068923,
        1e-14,
        0.0,
    );
}

#[test]
fn roofit_oracle_exp_power_bernstein_chebychev_laurent_dijet() {
    let dom = [(100.0, 160.0)];

    // 8. RooExponential
    let exp_pdf = Pdf::Exponential(Exponential {
        obs_idx: 0,
        lambda: ParamRef::Param(0),
    });
    let pe = [-0.045];
    assert_rel_close(
        "RooExponential Z",
        exp_pdf.integral(&dom, &pe).unwrap(),
        0.23027579399701395,
        1e-13,
        0.0,
    );
    for &(xv, ref_u, ref_n) in &[
        (105.0, 0.008870713909928258, 0.0385221292952888),
        (125.0, 0.0036065631360157305, 0.015661929000068926),
        (155.0, 0.0009349663674165822, 0.004060202556195316),
    ] {
        assert_rel_close(
            "RooExponential unnorm",
            exp_pdf.eval_unnorm(&[xv], &pe),
            ref_u,
            1e-13,
            0.0,
        );
        assert_rel_close(
            "RooExponential norm",
            exp_pdf.eval_norm(&[xv], &dom, &pe).unwrap(),
            ref_n,
            1e-13,
            0.0,
        );
    }

    // 9. SumExp (vs exact analytic value to 1e-13 AND live ROOT RooGenericPdf numeric integrator to 1e-9)
    let sumexp = Pdf::SumExp(SumExp {
        obs_idx: 0,
        terms: vec![
            (ParamRef::Param(0), ParamRef::Param(1)),
            (ParamRef::Param(2), ParamRef::Param(3)),
        ],
    });
    let pse = [0.7, -0.05, 0.3, -0.015];
    let exact_z_se = 0.7 * ((-0.05_f64 * 160.0).exp() - (-0.05_f64 * 100.0).exp()) / (-0.05)
        + 0.3 * ((-0.015_f64 * 160.0).exp() - (-0.015_f64 * 100.0).exp()) / (-0.015);
    let got_z_se = sumexp.integral(&dom, &pse).unwrap();
    assert_rel_close("SumExp Z (exact)", got_z_se, exact_z_se, 1e-14, 0.0);
    assert_rel_close(
        "SumExp Z (live ROOT RooGenericPdf)",
        got_z_se,
        2.737878918456637,
        1e-9,
        0.0,
    );
    for &(xv, ref_n) in &[
        (105.0, 0.024024265003235033),
        (125.0, 0.017297261624533013),
        (155.0, 0.010824639758179794),
    ] {
        assert_rel_close(
            "SumExp norm",
            sumexp.eval_norm(&[xv], &dom, &pse).unwrap(),
            ref_n,
            1e-9,
            0.0,
        );
    }

    // 10. PowerLaw (exact analytic to 1e-14 AND live ROOT RooGenericPdf("pow(@0,@1)") to ROOT's 1e-7 integrator tol)
    let pl = Pdf::PowerLaw(PowerLaw {
        obs_idx: 0,
        alpha: ParamRef::Param(0),
    });
    let ppl = [-3.7];
    let exact_z_pl = (160.0_f64.powf(-2.7) - 100.0_f64.powf(-2.7)) / (-2.7);
    let got_z_pl = pl.integral(&dom, &ppl).unwrap();
    assert_rel_close("PowerLaw Z (exact)", got_z_pl, exact_z_pl, 1e-14, 0.0);
    assert_rel_close(
        "PowerLaw Z (live ROOT RooGenericPdf)",
        got_z_pl,
        1.0599827033333052e-6,
        1e-7,
        0.0,
    );
    for &(xv, ref_u, ref_n) in &[
        (105.0, 3.3235299244967585e-8, 0.03135456752308622),
        (125.0, 1.7435441613225654e-8, 0.016448798228873726),
        (155.0, 7.866340057170012e-9, 0.007421196621824959),
    ] {
        assert_rel_close(
            "PowerLaw unnorm",
            pl.eval_unnorm(&[xv], &ppl),
            ref_u,
            1e-12,
            0.0,
        );
        assert_rel_close(
            "PowerLaw norm",
            pl.eval_norm(&[xv], &dom, &ppl).unwrap(),
            ref_n,
            1e-7,
            0.0,
        );
    }

    // 11. RooBernstein (deg 3)
    let bern = Pdf::Bernstein(Bernstein {
        obs_idx: 0,
        x_min: 100.0,
        x_max: 160.0,
        coeffs: vec![
            ParamRef::Param(0),
            ParamRef::Param(1),
            ParamRef::Param(2),
            ParamRef::Param(3),
        ],
        squared_coeffs: false,
    });
    let pb = [1.0, 0.65, 0.32, 0.18];
    assert_rel_close(
        "RooBernstein Z",
        bern.integral(&dom, &pb).unwrap(),
        32.25,
        1e-14,
        0.0,
    );
    for &(xv, ref_u, ref_n) in &[
        (100.0, 1.0, 0.031007751937984496),
        (115.0, 0.74390625, 0.023066860465116284),
        (130.0, 0.51125, 0.015852713178294574),
        (148.0, 0.28544, 0.008850852713178295),
        (160.0, 0.18, 0.005581395348837209),
    ] {
        assert_rel_close(
            "RooBernstein unnorm",
            bern.eval_unnorm(&[xv], &pb),
            ref_u,
            1e-14,
            0.0,
        );
        assert_rel_close(
            "RooBernstein norm",
            bern.eval_norm(&[xv], &dom, &pb).unwrap(),
            ref_n,
            1e-14,
            0.0,
        );
    }

    // 12. RooChebychev (deg 3)
    let cheb = Pdf::Chebychev(Chebychev {
        obs_idx: 0,
        x_min: 100.0,
        x_max: 160.0,
        coeffs: vec![ParamRef::Param(0), ParamRef::Param(1), ParamRef::Param(2)],
    });
    let pc = [-0.42, 0.15, -0.05];
    assert_rel_close(
        "RooChebychev Z",
        cheb.integral(&dom, &pc).unwrap(),
        57.0,
        1e-14,
        0.0,
    );
    for &(xv, ref_u, ref_n) in &[
        (100.0, 1.62, 0.028421052631578944),
        (115.0, 1.085, 0.019035087719298245),
        (130.0, 0.85, 0.014912280701754385),
        (148.0, 0.7528, 0.013207017543859648),
        (160.0, 0.68, 0.011929824561403509),
    ] {
        assert_rel_close(
            "RooChebychev unnorm",
            cheb.eval_unnorm(&[xv], &pc),
            ref_u,
            1e-14,
            0.0,
        );
        assert_rel_close(
            "RooChebychev norm",
            cheb.eval_norm(&[xv], &dom, &pc).unwrap(),
            ref_n,
            1e-14,
            0.0,
        );
    }

    // 13. Laurent (CMS diphoton powers [4, 3, 5] on [100, 180]: exact analytic + live ROOT RooGenericPdf)
    let dom_l = [(100.0, 180.0)];
    let laur = Pdf::Laurent(Laurent::cms_diphoton(
        0,
        vec![ParamRef::Param(0), ParamRef::Param(1), ParamRef::Param(2)],
    ));
    assert_eq!(
        Laurent::cms_default_powers(6),
        vec![4.0, 3.0, 5.0, 2.0, 6.0, 1.0]
    );
    let plaur = [1.0, 0.008, 120.0];
    let exact_z_laur = (100.0_f64.powi(-3) - 180.0_f64.powi(-3)) / 3.0
        + 0.008 * (100.0_f64.powi(-2) - 180.0_f64.powi(-2)) / 2.0
        + 120.0 * (100.0_f64.powi(-4) - 180.0_f64.powi(-4)) / 4.0;
    let got_z_laur = laur.integral(&dom_l, &plaur).unwrap();
    assert_rel_close("Laurent Z (exact)", got_z_laur, exact_z_laur, 1e-14, 0.0);
    assert_rel_close(
        "Laurent Z (live ROOT RooGenericPdf)",
        got_z_laur,
        8.241427865773542e-7,
        1e-6,
        0.0,
    );
    for &(xv, ref_u, ref_n) in &[
        (105.0, 2.454003953379214e-8, 0.029776441574774135),
        (125.0, 1.212416e-8, 0.014711237175722128),
        (160.0, 4.6234130859375e-9, 0.005609966089903458),
    ] {
        assert_rel_close(
            "Laurent unnorm",
            laur.eval_unnorm(&[xv], &plaur),
            ref_u,
            1e-13,
            0.0,
        );
        assert_rel_close(
            "Laurent norm",
            laur.eval_norm(&[xv], &dom_l, &plaur).unwrap(),
            ref_n,
            1e-6,
            0.0,
        );
    }

    // 14. Dijet (4-param CMS EXO on [1000, 7000] GeV, sqrt_s = 13000)
    let dom_jj = [(1000.0, 7000.0)];
    let dijet_inner = Dijet {
        obs_idx: 0,
        sqrt_s: 13000.0,
        params: vec![
            ParamRef::Param(0),
            ParamRef::Param(1),
            ParamRef::Param(2),
            ParamRef::Param(3),
        ],
    };
    let pjj = [7.2, -5.8, -0.35, 0.04];
    let z_gl32 = dijet_inner.integral_gl32(1000.0, 7000.0, &pjj).unwrap();
    let dijet = Pdf::Dijet(dijet_inner);
    let z_jj = dijet.integral(&dom_jj, &pjj).unwrap();
    assert_rel_close(
        "Dijet Z (live ROOT RooGenericPdf)",
        z_jj,
        24507440.97564198,
        1e-6,
        0.0,
    );
    assert_rel_close("Dijet GL32 vs adaptive", z_gl32, z_jj, 1e-11, 0.0);
    for &(xv, ref_u, ref_n) in &[
        (1200.0, 39893.27815460395, 0.0016278026822243088),
        (2000.0, 3515.94261372971, 0.00014346428977322505),
        (3500.0, 105.56537203159559, 4.30748245549249e-6),
        (5500.0, 2.1051620125644992, 8.589889146960819e-8),
    ] {
        assert_rel_close(
            "Dijet unnorm",
            dijet.eval_unnorm(&[xv], &pjj),
            ref_u,
            1e-12,
            0.0,
        );
        assert_rel_close(
            "Dijet norm",
            dijet.eval_norm(&[xv], &dom_jj, &pjj).unwrap(),
            ref_n,
            1e-6,
            0.0,
        );
    }
}

#[test]
fn roofit_oracle_combinators_generic_hist_add_prod_pbin() {
    let dom = [(100.0, 160.0)];

    // 15. RooGenericPdf ("pow(@0,@1)"): exact analytic to 1e-12 AND live ROOT RooGenericPdf to 1e-7
    let gen = Pdf::Generic(
        GenericPdf::from_str(
            "pow(@0, @1)",
            vec![GenericArg::Obs(0), GenericArg::Param(ParamRef::Param(0))],
        )
        .unwrap(),
    );
    let pgen = [-3.7];
    let exact_z_gen = (160.0_f64.powf(-2.7) - 100.0_f64.powf(-2.7)) / (-2.7);
    let got_z_gen = gen.integral(&dom, &pgen).unwrap();
    assert_rel_close(
        "RooGenericPdf Z (exact)",
        got_z_gen,
        exact_z_gen,
        1e-12,
        0.0,
    );
    assert_rel_close(
        "RooGenericPdf Z (live ROOT)",
        got_z_gen,
        1.0599827033333052e-6,
        1e-7,
        0.0,
    );
    assert_rel_close(
        "RooGenericPdf norm(125)",
        gen.eval_norm(&[125.0], &dom, &pgen).unwrap(),
        0.016448798228873726,
        1e-7,
        0.0,
    );

    // 16. RooHistPdf (uniform binning order 0 & order 1 vs live ROOT)
    let dom_h = [(100.0, 150.0)];
    let edges_u = vec![100.0, 110.0, 120.0, 130.0, 140.0, 150.0];
    let contents_u = vec![12.0, 35.0, 48.0, 22.0, 8.0];
    let hp0 = Pdf::Hist(HistPdf {
        obs_idx: 0,
        bin_edges: edges_u.clone(),
        bin_contents: contents_u.clone(),
        interpolation: HistInterpolation::PiecewiseConstant,
    });
    let hp1 = Pdf::Hist(HistPdf {
        obs_idx: 0,
        bin_edges: edges_u,
        bin_contents: contents_u,
        interpolation: HistInterpolation::Linear,
    });
    assert_rel_close(
        "RooHistPdf(0) Z",
        hp0.integral(&dom_h, &[]).unwrap(),
        125.0,
        1e-14,
        0.0,
    );
    assert_rel_close(
        "RooHistPdf(1) Z",
        hp1.integral(&dom_h, &[]).unwrap(),
        125.0,
        1e-14,
        0.0,
    );
    for &(xv, r0, r1) in &[
        (102.0, 0.0096, 0.0096),
        (110.0, 0.028, 0.0188),
        (120.0, 0.0384, 0.0332),
        (132.5, 0.0176, 0.0228),
        (147.0, 0.0064, 0.0064),
    ] {
        assert_rel_close(
            "RooHistPdf(0) norm",
            hp0.eval_norm(&[xv], &dom_h, &[]).unwrap(),
            r0,
            1e-14,
            0.0,
        );
        assert_rel_close(
            "RooHistPdf(1) norm",
            hp1.eval_norm(&[xv], &dom_h, &[]).unwrap(),
            r1,
            1e-14,
            0.0,
        );
    }

    // 17. RooAddPdf (fraction, 3-rec, 3-nonrec, extended vs live ROOT)
    let g = Pdf::Gaussian(Gaussian {
        obs_idx: 0,
        mean: ParamRef::Param(0),
        sigma: ParamRef::Param(1),
    });
    let exp_pdf = Pdf::Exponential(Exponential {
        obs_idx: 0,
        lambda: ParamRef::Param(2),
    });
    let bern = Pdf::Bernstein(Bernstein {
        obs_idx: 0,
        x_min: 100.0,
        x_max: 160.0,
        coeffs: vec![
            ParamRef::Const(1.0),
            ParamRef::Const(0.65),
            ParamRef::Const(0.32),
            ParamRef::Const(0.18),
        ],
        squared_coeffs: false,
    });
    // params: [mu=125.3, sig=2.4, lam=-0.045, f1=0.25, f2=0.35, nsig=45.0, nbkg=320.0]
    let padd = [125.3, 2.4, -0.045, 0.25, 0.35, 45.0, 320.0];

    let add_frac = Pdf::Add(AddPdf {
        pdfs: vec![g.clone(), exp_pdf.clone()],
        coeffs: vec![ParamRef::Param(3)],
        mode: AddMode::Fractions { recursive: false },
    });
    for &(xv, ref_n) in &[
        (110.0, 0.02307040882975372),
        (125.3, 0.053145422855137514),
        (145.0, 0.004775748858329683),
    ] {
        assert_rel_close(
            "RooAddPdf(frac)",
            add_frac.eval_norm(&[xv], &dom, &padd).unwrap(),
            ref_n,
            1e-13,
            0.0,
        );
    }

    let add_rec = Pdf::Add(AddPdf {
        pdfs: vec![g.clone(), exp_pdf.clone(), bern.clone()],
        coeffs: vec![ParamRef::Param(3), ParamRef::Param(4)],
        mode: AddMode::Fractions { recursive: true },
    });
    for &(xv, ref_n) in &[
        (110.0, 0.020582664233327583),
        (125.3, 0.0543900888688019),
        (145.0, 0.006478016460880569),
    ] {
        assert_rel_close(
            "RooAddPdf(3-rec)",
            add_rec.eval_norm(&[xv], &dom, &padd).unwrap(),
            ref_n,
            1e-13,
            0.0,
        );
    }

    let add_nonrec = Pdf::Add(AddPdf {
        pdfs: vec![g.clone(), exp_pdf.clone(), bern],
        coeffs: vec![ParamRef::Param(3), ParamRef::Param(4)],
        mode: AddMode::Fractions { recursive: false },
    });
    for &(xv, ref_n) in &[
        (110.0, 0.021029182494224582),
        (125.3, 0.05416668727660573),
        (145.0, 0.006172481250166307),
    ] {
        assert_rel_close(
            "RooAddPdf(3-nonrec)",
            add_nonrec.eval_norm(&[xv], &dom, &padd).unwrap(),
            ref_n,
            1e-13,
            0.0,
        );
    }

    let add_ext = Pdf::Add(AddPdf {
        pdfs: vec![g.clone(), exp_pdf.clone()],
        coeffs: vec![ParamRef::Param(5), ParamRef::Param(6)],
        mode: AddMode::Extended,
    });
    for &(xv, ref_n) in &[
        (110.0, 0.026968149092303904),
        (125.3, 0.0340404935832258),
        (145.0, 0.0055826105375907965),
    ] {
        assert_rel_close(
            "RooAddPdf(ext)",
            add_ext.eval_norm(&[xv], &dom, &padd).unwrap(),
            ref_n,
            1e-13,
            0.0,
        );
    }
    let mut g_exp = vec![0.0; padd.len()];
    assert_rel_close(
        "RooAddPdf(ext) expected_events",
        add_ext.expected_events_and_grad(&padd, &mut g_exp).unwrap(),
        365.0,
        1e-14,
        0.0,
    );
    assert_eq!(g_exp[5], 1.0);
    assert_eq!(g_exp[6], 1.0);

    // 18a. RooProdPdf 2D factorized: G(x; 125.3, 2.4) * G(y; 2.2, 0.7)
    let dom2d = [(100.0, 160.0), (0.5, 6.0)];
    let gy = Pdf::Gaussian(Gaussian {
        obs_idx: 1,
        mean: ParamRef::Param(3),
        sigma: ParamRef::Param(4),
    });
    let prod2d = Pdf::Prod(ProdPdf::factorized(vec![g, gy.clone()]));
    let p2d = [125.3, 2.4, 0.0, 2.2, 0.7];
    for &(xv, yv, ref_n) in &[
        (125.3, 2.2, 0.09545858948209648),
        (120.0, 1.5, 0.005054730208862037),
        (130.0, 3.4, 0.003227700803208724),
    ] {
        assert_rel_close(
            "RooProdPdf(2D factorized)",
            prod2d.eval_norm(&[xv, yv], &dom2d, &p2d).unwrap(),
            ref_n,
            1e-13,
            0.0,
        );
    }

    // 18b. RooProdPdf 2D conditional: G(x; mu=125.3, sigma=y) * G(y; 2.2, 0.7)
    let gx_cond = Pdf::Gaussian(Gaussian {
        obs_idx: 0,
        mean: ParamRef::Param(0),
        sigma: ParamRef::Obs(1),
    });
    let prod_cond = Pdf::Prod(ProdPdf::new(vec![
        ProdFactor {
            pdf: gy,
            conditional_obs: None,
        },
        ProdFactor {
            pdf: gx_cond,
            conditional_obs: Some(vec![0]),
        },
    ]));
    for &(xv, yv, ref_n) in &[
        (125.3, 2.2, 0.10413664307137797),
        (120.0, 1.5, 0.0001802291724685813),
        (130.0, 3.4, 0.0059628482373672515),
    ] {
        assert_rel_close(
            "RooProdPdf(2D conditional)",
            prod_cond.eval_norm(&[xv, yv], &dom2d, &p2d).unwrap(),
            ref_n,
            1e-13,
            0.0,
        );
    }

    // 19. RooParametricShapeBinPdf (variable bin edges with RooExponential)
    let var_edges = vec![100.0, 110.0, 118.0, 124.0, 128.0, 136.0, 160.0];
    let exp_for_bin = Pdf::Exponential(Exponential {
        obs_idx: 0,
        lambda: ParamRef::Param(0),
    });
    let pbin = Pdf::ParametricShapeBin(ParametricShapeBinPdf {
        pdf: Box::new(exp_for_bin),
        bin_edges: var_edges.clone(),
    });
    let p_lam = [-0.045];
    let (probs, _) = pbin.bin_integrals_and_grad(&var_edges, &p_lam).unwrap();
    let ref_bins = [
        (0.38847983486969823, 0.03884798348696982),
        (0.20665868852315467, 0.025832336065394333),
        (0.11284644368683311, 0.018807740614472185),
        (0.05997194441990839, 0.014992986104977098),
        (0.09193378454457996, 0.011491723068072494),
        (0.14010930395582558, 0.005837887664826066),
    ];
    for (b, &(ref_prob, ref_dens)) in ref_bins.iter().enumerate() {
        assert_rel_close(
            &format!("ParametricShapeBin prob[{b}]"),
            probs[b],
            ref_prob,
            1e-13,
            0.0,
        );
        let xc = 0.5 * (var_edges[b] + var_edges[b + 1]);
        assert_rel_close(
            &format!("ParametricShapeBin norm_density[{b}]"),
            pbin.eval_norm(&[xc], &dom, &p_lam).unwrap(),
            ref_dens,
            1e-13,
            0.0,
        );
    }
}

// ============================================================================
// 3. Complete Central Finite-Difference Gradient Audit (ALL 19 PDFs!)
// ============================================================================

#[test]
fn gradient_audit_all_analytic_pdfs() {
    let dom = [(100.0, 160.0)];
    let edges = [100.0, 112.0, 121.0, 127.0, 138.0, 160.0];
    let xs = [106.0, 117.5, 124.2, 126.8, 133.0, 149.0];
    let xs_col: &[&[f64]] = &[&xs];

    // Gaussian
    audit_pdf_gradients(
        "Gaussian",
        &Pdf::Gaussian(Gaussian {
            obs_idx: 0,
            mean: ParamRef::Param(0),
            sigma: ParamRef::Param(1),
        }),
        &[125.3, 3.2],
        &dom,
        &[122.7],
        xs_col,
        Some(&edges),
        true,
    );

    // CrystalBall (alpha > 0, evaluated in BOTH tail and core)
    let cb = Pdf::CrystalBall(CrystalBall {
        obs_idx: 0,
        mean: ParamRef::Param(0),
        sigma: ParamRef::Param(1),
        alpha: ParamRef::Param(2),
        n: ParamRef::Param(3),
    });
    audit_pdf_gradients(
        "CrystalBall(+,tail)",
        &cb,
        &[125.3, 2.4, 1.5, 3.2],
        &dom,
        &[115.0],
        xs_col,
        Some(&edges),
        true,
    );
    audit_pdf_gradients(
        "CrystalBall(+,core)",
        &cb,
        &[125.3, 2.4, 1.5, 3.2],
        &dom,
        &[127.0],
        xs_col,
        Some(&edges),
        true,
    );
    // CrystalBall (alpha < 0, right tail)
    audit_pdf_gradients(
        "CrystalBall(-,tail)",
        &cb,
        &[125.3, 2.4, -1.4, 2.8],
        &dom,
        &[135.0],
        xs_col,
        Some(&edges),
        true,
    );

    // DoubleCrystalBall (tested in left tail, core, right tail, and with ParamRef::Expr!)
    let dcb = Pdf::DoubleCrystalBall(DoubleCrystalBall {
        obs_idx: 0,
        mean: ParamRef::Param(0),
        sigma: ParamRef::Param(1),
        alpha_l: ParamRef::Param(2),
        n_l: ParamRef::Param(3),
        alpha_r: ParamRef::Param(4),
        n_r: ParamRef::Param(5),
    });
    let pdcb = [125.3, 2.4, 1.35, 4.5, 1.85, 6.2];
    audit_pdf_gradients(
        "DCB(left)",
        &dcb,
        &pdcb,
        &dom,
        &[112.0],
        xs_col,
        Some(&edges),
        true,
    );
    audit_pdf_gradients(
        "DCB(core)",
        &dcb,
        &pdcb,
        &dom,
        &[126.1],
        xs_col,
        Some(&edges),
        true,
    );
    audit_pdf_gradients(
        "DCB(right)",
        &dcb,
        &pdcb,
        &dom,
        &[138.0],
        xs_col,
        Some(&edges),
        true,
    );

    // DCB with ParamRef::Expr systematic shifts
    let dcb_expr = Pdf::DoubleCrystalBall(DoubleCrystalBall {
        obs_idx: 0,
        mean: ParamRef::from_expr_str("@0 + @1", vec![0, 1]).unwrap(),
        sigma: ParamRef::from_expr_str("@2 * (1 + @3)", vec![0, 1, 2, 3]).unwrap(),
        alpha_l: ParamRef::Param(4),
        n_l: ParamRef::Param(5),
        alpha_r: ParamRef::Param(6),
        n_r: ParamRef::Param(7),
    });
    audit_pdf_gradients(
        "DCB(ParamRef::Expr)",
        &dcb_expr,
        &[125.0, 0.35, 2.1, 0.07, 1.3, 3.2, 1.7, 4.8],
        &dom,
        &[118.0],
        xs_col,
        Some(&edges),
        true,
    );

    // Voigtian
    audit_pdf_gradients(
        "Voigtian",
        &Pdf::Voigtian(Voigtian {
            obs_idx: 0,
            mean: ParamRef::Param(0),
            width: ParamRef::Param(1),
            sigma: ParamRef::Param(2),
        }),
        &[91.1876, 2.4952, 1.8],
        &[(60.0, 120.0)],
        &[88.5],
        &[&[72.0, 86.0, 90.5, 92.1, 96.0, 108.0]],
        Some(&[60.0, 80.0, 88.0, 94.0, 104.0, 120.0]),
        true,
    );

    // BreitWigner
    audit_pdf_gradients(
        "BreitWigner",
        &Pdf::BreitWigner(BreitWigner {
            obs_idx: 0,
            mean: ParamRef::Param(0),
            width: ParamRef::Param(1),
        }),
        &[91.1876, 2.4952],
        &[(60.0, 120.0)],
        &[88.5],
        &[&[72.0, 86.0, 90.5, 92.1, 96.0, 108.0]],
        Some(&[60.0, 80.0, 88.0, 94.0, 104.0, 120.0]),
        true,
    );

    // Landau
    audit_pdf_gradients(
        "Landau",
        &Pdf::Landau(Landau {
            obs_idx: 0,
            mpv: ParamRef::Param(0),
            sigma: ParamRef::Param(1),
        }),
        &[12.5, 2.3],
        &[(2.0, 60.0)],
        &[15.2],
        &[&[9.0, 11.5, 13.0, 18.0, 29.0, 48.0]],
        Some(&[2.0, 10.0, 15.0, 25.0, 40.0, 60.0]),
        true,
    );

    // Argus (all 3 params free: m0, c, p; keep interior bin edge well inside m0 for finite-diff curvature)
    audit_pdf_gradients(
        "Argus",
        &Pdf::Argus(Argus {
            obs_idx: 0,
            m0: ParamRef::Param(0),
            c: ParamRef::Param(1),
            p: ParamRef::Param(2),
        }),
        &[5.289, -18.0, 0.65],
        &[(5.20, 5.30)],
        &[5.255],
        &[&[5.21, 5.23, 5.25, 5.27, 5.282, 5.286]],
        Some(&[5.20, 5.22, 5.245, 5.265, 5.28, 5.30]),
        true,
    );

    // Exponential
    audit_pdf_gradients(
        "Exponential",
        &Pdf::Exponential(Exponential {
            obs_idx: 0,
            lambda: ParamRef::Param(0),
        }),
        &[-0.045],
        &dom,
        &[122.0],
        xs_col,
        Some(&edges),
        true,
    );

    // SumExp
    audit_pdf_gradients(
        "SumExp",
        &Pdf::SumExp(SumExp {
            obs_idx: 0,
            terms: vec![
                (ParamRef::Param(0), ParamRef::Param(1)),
                (ParamRef::Param(2), ParamRef::Param(3)),
            ],
        }),
        &[0.7, -0.05, 0.3, -0.015],
        &dom,
        &[122.0],
        xs_col,
        Some(&edges),
        true,
    );

    // PowerLaw
    audit_pdf_gradients(
        "PowerLaw",
        &Pdf::PowerLaw(PowerLaw {
            obs_idx: 0,
            alpha: ParamRef::Param(0),
        }),
        &[-3.7],
        &dom,
        &[122.0],
        xs_col,
        Some(&edges),
        true,
    );

    // Bernstein (both standard and squared_coeffs = true!)
    for squared in [false, true] {
        audit_pdf_gradients(
            if squared {
                "Bernstein(sq)"
            } else {
                "Bernstein"
            },
            &Pdf::Bernstein(Bernstein {
                obs_idx: 0,
                x_min: 100.0,
                x_max: 160.0,
                coeffs: vec![
                    ParamRef::Param(0),
                    ParamRef::Param(1),
                    ParamRef::Param(2),
                    ParamRef::Param(3),
                ],
                squared_coeffs: squared,
            }),
            &[1.1, 0.8, 0.55, 0.42],
            &dom,
            &[127.0],
            xs_col,
            Some(&edges),
            true,
        );
    }

    // Chebychev
    audit_pdf_gradients(
        "Chebychev",
        &Pdf::Chebychev(Chebychev {
            obs_idx: 0,
            x_min: 100.0,
            x_max: 160.0,
            coeffs: vec![ParamRef::Param(0), ParamRef::Param(1), ParamRef::Param(2)],
        }),
        &[-0.35, 0.14, -0.04],
        &dom,
        &[127.0],
        xs_col,
        Some(&edges),
        true,
    );

    // Laurent
    audit_pdf_gradients(
        "Laurent",
        &Pdf::Laurent(Laurent::cms_diphoton(
            0,
            vec![ParamRef::Param(0), ParamRef::Param(1), ParamRef::Param(2)],
        )),
        &[1.0, 0.008, 120.0],
        &[(100.0, 180.0)],
        &[127.0],
        xs_col,
        Some(&edges),
        true,
    );

    // Dijet (2, 3, 4, and 5 parameters!)
    for np in 2..=5 {
        let full_p = [7.2, -5.8, -0.35, 0.04, -0.003];
        let pref: Vec<ParamRef> = (0..np).map(ParamRef::Param).collect();
        audit_pdf_gradients(
            &format!("Dijet({np}p)"),
            &Pdf::Dijet(Dijet {
                obs_idx: 0,
                sqrt_s: 13000.0,
                params: pref,
            }),
            &full_p[..np],
            &[(1000.0, 7000.0)],
            &[2300.0],
            &[&[1200.0, 1800.0, 2500.0, 3600.0, 5200.0]],
            Some(&[1000.0, 1500.0, 2200.0, 3500.0, 5000.0, 7000.0]),
            true,
        );
    }
}

#[test]
fn gradient_audit_all_combinators() {
    let dom = [(100.0, 160.0)];
    let edges = [100.0, 112.0, 121.0, 127.0, 138.0, 160.0];
    let xs = [106.0, 117.5, 124.2, 126.8, 133.0, 149.0];
    let xs_col: &[&[f64]] = &[&xs];

    // 1. GenericPdf 1D
    let gen1d = Pdf::Generic(
        GenericPdf::from_str(
            "exp(@1 * (@0 - 125.0)) * (1.0 + @2 * (@0 - 125.0) / 30.0)",
            vec![
                GenericArg::Obs(0),
                GenericArg::Param(ParamRef::Param(0)),
                GenericArg::Param(ParamRef::Param(1)),
            ],
        )
        .unwrap(),
    );
    audit_pdf_gradients(
        "GenericPdf(1D)",
        &gen1d,
        &[-0.03, -0.25],
        &dom,
        &[121.0],
        xs_col,
        Some(&edges),
        true,
    );

    // 2. GenericPdf 2D
    let gen2d = Pdf::Generic(
        GenericPdf::from_str(
            "exp(-0.5 * ((@0 - @2)/2.0)^2 - 0.5 * ((@1 - @3)/1.0)^2 + @4 * (@0 - @2)*(@1 - @3) * 0.05)",
            vec![
                GenericArg::Obs(0),
                GenericArg::Obs(1),
                GenericArg::Param(ParamRef::Param(0)),
                GenericArg::Param(ParamRef::Param(1)),
                GenericArg::Param(ParamRef::Param(2)),
            ],
        )
        .unwrap(),
    );
    audit_pdf_gradients(
        "GenericPdf(2D)",
        &gen2d,
        &[1.0, 2.0, 0.3],
        &[(-4.0, 6.0), (-2.0, 6.0)],
        &[1.5, 2.3],
        &[&[0.2, 1.1, 2.4, -0.5], &[1.2, 2.1, 2.8, 1.7]],
        None,
        true,
    );

    // 3. AddPdf: non-recursive, recursive, extended, and nested!
    let g = Pdf::Gaussian(Gaussian {
        obs_idx: 0,
        mean: ParamRef::Param(0),
        sigma: ParamRef::Param(1),
    });
    let e = Pdf::Exponential(Exponential {
        obs_idx: 0,
        lambda: ParamRef::Param(2),
    });
    let pl = Pdf::PowerLaw(PowerLaw {
        obs_idx: 0,
        alpha: ParamRef::Param(3),
    });

    let add_nonrec = Pdf::Add(AddPdf {
        pdfs: vec![g.clone(), e.clone(), pl.clone()],
        coeffs: vec![ParamRef::Param(4), ParamRef::Param(5)],
        mode: AddMode::Fractions { recursive: false },
    });
    audit_pdf_gradients(
        "AddPdf(non-recursive)",
        &add_nonrec,
        &[125.3, 2.5, -0.04, -3.2, 0.22, 0.38],
        &dom,
        &[123.0],
        xs_col,
        Some(&edges),
        true,
    );

    let add_rec = Pdf::Add(AddPdf {
        pdfs: vec![g.clone(), e.clone(), pl.clone()],
        coeffs: vec![ParamRef::Param(4), ParamRef::Param(5)],
        mode: AddMode::Fractions { recursive: true },
    });
    audit_pdf_gradients(
        "AddPdf(recursive)",
        &add_rec,
        &[125.3, 2.5, -0.04, -3.2, 0.22, 0.38],
        &dom,
        &[123.0],
        xs_col,
        Some(&edges),
        true,
    );

    let add_ext = Pdf::Add(AddPdf {
        pdfs: vec![g.clone(), e.clone()],
        coeffs: vec![ParamRef::Param(3), ParamRef::Param(4)],
        mode: AddMode::Extended,
    });
    audit_pdf_gradients(
        "AddPdf(extended)",
        &add_ext,
        &[125.3, 2.5, -0.04, 48.0, 310.0],
        &dom,
        &[123.0],
        xs_col,
        Some(&edges),
        true,
    );

    // 4. ProdPdf: 2D factorized, 3D factorized, 2D conditional (with MixedExpr!), and 1D overlapping
    let gy = Pdf::Gaussian(Gaussian {
        obs_idx: 1,
        mean: ParamRef::Param(2),
        sigma: ParamRef::Param(3),
    });
    let gz = Pdf::Exponential(Exponential {
        obs_idx: 2,
        lambda: ParamRef::Param(4),
    });
    let prod2d = Pdf::Prod(ProdPdf::factorized(vec![g.clone(), gy.clone()]));
    audit_pdf_gradients(
        "ProdPdf(2D factorized)",
        &prod2d,
        &[125.3, 2.4, 2.2, 0.7],
        &[(100.0, 160.0), (0.5, 6.0)],
        &[123.5, 2.6],
        &[&[118.0, 124.0, 126.5, 131.0], &[1.5, 2.1, 2.4, 3.2]],
        None,
        true,
    );

    let prod3d = Pdf::Prod(ProdPdf::factorized(vec![g.clone(), gy.clone(), gz]));
    audit_pdf_gradients(
        "ProdPdf(3D factorized)",
        &prod3d,
        &[125.3, 2.4, 2.2, 0.7, -0.3],
        &[(100.0, 160.0), (0.5, 6.0), (0.0, 10.0)],
        &[123.5, 2.6, 3.1],
        &[
            &[118.0, 124.0, 126.5, 131.0],
            &[1.5, 2.1, 2.4, 3.2],
            &[0.8, 2.3, 5.1, 7.9],
        ],
        None,
        true,
    );

    // Conditional 2D: G(x; mu=p0, sigma=p1 * y) * G(y; p2, p3)
    let gx_cond = Pdf::Gaussian(Gaussian {
        obs_idx: 0,
        mean: ParamRef::Param(0),
        sigma: ParamRef::MixedExpr(
            hep_combine::formula::parse("@0 * @1").unwrap(),
            vec![VarBinding::Param(1), VarBinding::Obs(1)],
        ),
    });
    let prod_cond = Pdf::Prod(ProdPdf::new(vec![
        ProdFactor {
            pdf: gy,
            conditional_obs: None,
        },
        ProdFactor {
            pdf: gx_cond,
            conditional_obs: Some(vec![0]),
        },
    ]));
    audit_pdf_gradients(
        "ProdPdf(2D conditional MixedExpr)",
        &prod_cond,
        &[125.3, 1.15, 2.2, 0.7],
        &[(100.0, 160.0), (0.5, 6.0)],
        &[123.5, 2.6],
        &[&[118.0, 124.0, 126.5, 131.0], &[1.5, 2.1, 2.4, 3.2]],
        None,
        false,
    );

    // Overlapping 1D product: G(x) * Exp(x)
    let prod_overlap = Pdf::Prod(ProdPdf::factorized(vec![g, e.clone()]));
    audit_pdf_gradients(
        "ProdPdf(1D overlapping)",
        &prod_overlap,
        &[125.3, 4.0, -0.04],
        &dom,
        &[123.5],
        xs_col,
        Some(&edges),
        true,
    );

    // 5. ParametricShapeBinPdf wrapping analytic DCB AND wrapping AddPdf
    let pbin_exp = Pdf::ParametricShapeBin(ParametricShapeBinPdf {
        pdf: Box::new(Pdf::Exponential(Exponential {
            obs_idx: 0,
            lambda: ParamRef::Param(0),
        })),
        bin_edges: edges.to_vec(),
    });
    audit_pdf_gradients(
        "ParametricShapeBinPdf(Exp)",
        &pbin_exp,
        &[-0.045],
        &dom,
        &[124.0],
        xs_col,
        Some(&edges),
        true,
    );

    let pbin_add = Pdf::ParametricShapeBin(ParametricShapeBinPdf {
        pdf: Box::new(add_ext),
        bin_edges: edges.to_vec(),
    });
    audit_pdf_gradients(
        "ParametricShapeBinPdf(AddPdf)",
        &pbin_add,
        &[125.3, 2.5, -0.04, 48.0, 310.0],
        &dom,
        &[124.0],
        xs_col,
        Some(&edges),
        false,
    );
}

// ============================================================================
// 4. Edge-Case Stability, Limits & Introspection Tests
// ============================================================================

#[test]
fn edge_cases_smooth_limits_and_introspection() {
    let dom = [(100.0, 160.0)];

    // CrystalBall smooth through n = 1
    let cb = Pdf::CrystalBall(CrystalBall {
        obs_idx: 0,
        mean: ParamRef::Param(0),
        sigma: ParamRef::Param(1),
        alpha: ParamRef::Param(2),
        n: ParamRef::Param(3),
    });
    for &n_val in &[1.0 - 1e-8, 1.0, 1.0 + 1e-8, 1.0 + 1e-5] {
        let p = [125.3, 2.4, 1.5, n_val];
        let mut g = vec![0.0; 4];
        let z = cb.integral_and_grad(&dom, &p, &mut g).unwrap();
        assert!(z.is_finite() && z > 0.0);
        for &gi in &g {
            assert!(gi.is_finite(), "CB grad non-finite at n={n_val}: {g:?}");
        }
        // Check dZ/dn vs central FD right at n = 1.0!
        let fd = central_fd(&p, 3, 1e-5, |pp| cb.integral(&dom, pp).unwrap());
        assert_rel_close(&format!("CB dZ/dn at n={n_val}"), g[3], fd, 1e-6, 1e-8);
    }

    // DoubleCrystalBall smooth at n_L = 1 and n_R = 1 simultaneously
    let dcb = Pdf::DoubleCrystalBall(DoubleCrystalBall {
        obs_idx: 0,
        mean: ParamRef::Param(0),
        sigma: ParamRef::Param(1),
        alpha_l: ParamRef::Param(2),
        n_l: ParamRef::Param(3),
        alpha_r: ParamRef::Param(4),
        n_r: ParamRef::Param(5),
    });
    let p_dcb_n1 = [125.3, 2.4, 1.35, 1.0, 1.85, 1.0];
    let mut g_dcb = vec![0.0; 6];
    let z_dcb = dcb.integral_and_grad(&dom, &p_dcb_n1, &mut g_dcb).unwrap();
    assert!(z_dcb.is_finite() && z_dcb > 0.0);
    for (j, &gj) in g_dcb.iter().enumerate() {
        let fd = central_fd(&p_dcb_n1, j, 1e-5, |pp| dcb.integral(&dom, pp).unwrap());
        assert_rel_close(&format!("DCB(n=1) dZ/dp[{j}]"), gj, fd, 1e-6, 1e-8);
    }

    // Exponential smooth through lambda = 0
    let exp_pdf = Pdf::Exponential(Exponential {
        obs_idx: 0,
        lambda: ParamRef::Param(0),
    });
    for &lam in &[-1e-9, 0.0, 1e-9] {
        let p = [lam];
        let mut g = vec![0.0; 1];
        let z = exp_pdf.integral_and_grad(&dom, &p, &mut g).unwrap();
        assert_rel_close("Exp(0) Z", z, 60.0, 1e-6, 1e-6);
        let fd = central_fd(&p, 0, 1e-6, |pp| exp_pdf.integral(&dom, pp).unwrap());
        assert_rel_close(&format!("Exp dZ/dlam({lam})"), g[0], fd, 1e-6, 1e-6);
    }

    // PowerLaw smooth through alpha = -1
    let pl = Pdf::PowerLaw(PowerLaw {
        obs_idx: 0,
        alpha: ParamRef::Param(0),
    });
    for &a in &[-1.0 - 1e-9, -1.0, -1.0 + 1e-9] {
        let p = [a];
        let mut g = vec![0.0; 1];
        let z = pl.integral_and_grad(&dom, &p, &mut g).unwrap();
        assert_rel_close("PowerLaw(-1) Z", z, (160.0_f64 / 100.0).ln(), 1e-6, 1e-9);
        let fd = central_fd(&p, 0, 1e-6, |pp| pl.integral(&dom, pp).unwrap());
        assert_rel_close(&format!("PowerLaw dZ/da({a})"), g[0], fd, 1e-6, 1e-8);
    }

    // Voigtian smooth continuity as sigma -> 0 and width -> 0
    let voigt = Pdf::Voigtian(Voigtian {
        obs_idx: 0,
        mean: ParamRef::Param(0),
        width: ParamRef::Param(1),
        sigma: ParamRef::Param(2),
    });
    let dom_z = [(60.0, 120.0)];
    let p_s_zero = voigt.eval_norm(&[88.0], &dom_z, &[91.2, 2.5, 0.0]).unwrap();
    let p_s_tiny = voigt
        .eval_norm(&[88.0], &dom_z, &[91.2, 2.5, 1e-5])
        .unwrap();
    assert_rel_close(
        "Voigtian sigma->0 continuity",
        p_s_tiny,
        p_s_zero,
        1e-7,
        1e-10,
    );

    let p_w_zero = voigt.eval_norm(&[88.0], &dom_z, &[91.2, 0.0, 2.0]).unwrap();
    let p_w_tiny = voigt
        .eval_norm(&[88.0], &dom_z, &[91.2, 1e-6, 2.0])
        .unwrap();
    assert_rel_close(
        "Voigtian width->0 continuity",
        p_w_tiny,
        p_w_zero,
        1e-5,
        1e-9,
    );

    // active_params & n_free_shape_params (for RooMultiPdf inactive-parameter freezing)
    let mix = Pdf::Add(AddPdf {
        pdfs: vec![
            Pdf::Gaussian(Gaussian {
                obs_idx: 0,
                mean: ParamRef::from_expr_str("@0 + @1", vec![5, 2]).unwrap(),
                sigma: ParamRef::Param(3),
            }),
            Pdf::Exponential(Exponential {
                obs_idx: 0,
                lambda: ParamRef::Param(8),
            }),
        ],
        coeffs: vec![ParamRef::Param(1)],
        mode: AddMode::Fractions { recursive: false },
    });
    assert_eq!(mix.active_params(), vec![1, 2, 3, 5, 8]);
    assert_eq!(mix.n_free_shape_params(None), 5);
    let mut fixed = vec![false; 10];
    fixed[5] = true; // e.g. fixed MH
    fixed[1] = true;
    assert_eq!(mix.n_free_shape_params(Some(&fixed)), 3);

    // ParamRef::eval_grad helper check
    let pref = ParamRef::from_expr_str("@0 * (1 + 2 * @1)", vec![1, 3]).unwrap();
    let (v, sparse) = pref.eval_grad(&[0.0, 4.0, 0.0, 0.5]);
    assert_rel_close("ParamRef::eval_grad val", v, 8.0, 1e-14, 0.0);
    assert_eq!(sparse.len(), 2);
    assert_eq!(sparse[0].0, 1);
    assert_rel_close("ParamRef::eval_grad d/dp1", sparse[0].1, 2.0, 1e-14, 0.0);
    assert_eq!(sparse[1].0, 3);
    assert_rel_close("ParamRef::eval_grad d/dp3", sparse[1].1, 8.0, 1e-14, 0.0);

    // Invalid inputs return clean Err (no panics)
    assert!(cb
        .integral(&[(160.0, 100.0)], &[125.0, 2.0, 1.5, 3.0])
        .is_err());
    // PDF-13: RooCBShape mirrors tail for negative sigma (so sigma = -1.0 is valid, sigma = 0.0 errors).
    assert!(cb.integral(&dom, &[125.0, 0.0, 1.5, 3.0]).is_err());
    assert!(cb.integral(&dom, &[125.0, -1.0, 1.5, 3.0]).is_ok());
    assert!(cb.integral(&dom, &[125.0, 2.0, 0.0, 3.0]).is_err());
    assert!(pl.integral(&[(-5.0, 10.0)], &[-2.0]).is_err());
    assert!(voigt.integral(&dom_z, &[91.2, 0.0, 0.0]).is_err());
    assert!(exp_pdf
        .eval_log_norm_batch(&[], &dom, &[-0.04], None, &mut [])
        .is_err());
}

// ============================================================================
// 5. Sampling Determinism & Pearson Chi-Squared Goodness-of-Fit Tests
// ============================================================================

fn assert_sampling_chi2(
    name: &str,
    pdf: &Pdf,
    domain: &[(f64, f64)],
    params: &[f64],
    edges: &[f64],
    seed: u64,
) {
    let n = 25_000usize;
    let mut rng1 = Rng::new(seed);
    let cols1 = pdf
        .sample(domain, params, n, &mut rng1)
        .unwrap_or_else(|e| panic!("{name} sample failed: {e}"));
    // Determinism check (same seed and sample size reproduces bit-identical draws)
    let mut rng_a = Rng::new(seed.wrapping_add(777));
    let mut rng_b = Rng::new(seed.wrapping_add(777));
    let det_a = pdf.sample(domain, params, 256, &mut rng_a).unwrap();
    let det_b = pdf.sample(domain, params, 256, &mut rng_b).unwrap();
    assert_eq!(det_a, det_b, "{name} sampling not deterministic");

    let (probs, _) = pdf.bin_integrals_and_grad(edges, params).unwrap();
    let n_bins = probs.len();
    let mut counts = vec![0usize; n_bins];
    let lo = edges[0];
    let hi = edges[n_bins];
    for &x in &cols1[0] {
        assert!(x >= lo && x <= hi, "{name} sample {x} out of [{lo}, {hi}]");
        let idx = edges.partition_point(|&e| e <= x);
        let b = if idx == 0 {
            0
        } else {
            (idx - 1).min(n_bins - 1)
        };
        counts[b] += 1;
    }

    let mut chi2 = 0.0_f64;
    let mut ndof = 0usize;
    for b in 0..n_bins {
        let exp = (n as f64) * probs[b];
        if exp >= 5.0 {
            let diff = counts[b] as f64 - exp;
            chi2 += diff * diff / exp;
            ndof += 1;
        }
    }
    let dof = (ndof.saturating_sub(1)).max(1) as f64;
    let chi2_per_dof = chi2 / dof;
    assert!(
        chi2_per_dof < 3.0,
        "{name} sampling chi2/ndof = {chi2_per_dof:.2} (chi2={chi2:.1}, ndof={dof}, counts={counts:?}, expected={:?})",
        probs.iter().map(|p| (p * n as f64).round()).collect::<Vec<_>>()
    );
}

#[test]
fn sampling_chi2_goodness_of_fit_all_families() {
    let dom = [(100.0, 160.0)];
    let edges_10: Vec<f64> = (0..=10).map(|i| 100.0 + 6.0 * i as f64).collect();

    assert_sampling_chi2(
        "Gaussian",
        &Pdf::Gaussian(Gaussian {
            obs_idx: 0,
            mean: ParamRef::Param(0),
            sigma: ParamRef::Param(1),
        }),
        &dom,
        &[125.0, 6.0],
        &edges_10,
        101,
    );

    assert_sampling_chi2(
        "CrystalBall(+)",
        &Pdf::CrystalBall(CrystalBall {
            obs_idx: 0,
            mean: ParamRef::Param(0),
            sigma: ParamRef::Param(1),
            alpha: ParamRef::Param(2),
            n: ParamRef::Param(3),
        }),
        &dom,
        &[128.0, 4.0, 1.3, 2.5],
        &edges_10,
        102,
    );

    assert_sampling_chi2(
        "DoubleCrystalBall",
        &Pdf::DoubleCrystalBall(DoubleCrystalBall {
            obs_idx: 0,
            mean: ParamRef::Param(0),
            sigma: ParamRef::Param(1),
            alpha_l: ParamRef::Param(2),
            n_l: ParamRef::Param(3),
            alpha_r: ParamRef::Param(4),
            n_r: ParamRef::Param(5),
        }),
        &dom,
        &[125.3, 2.4, 1.35, 4.5, 1.85, 6.2],
        &[
            100.0, 114.0, 119.0, 122.0, 124.0, 125.5, 127.0, 129.0, 132.0, 138.0, 160.0,
        ],
        103,
    );

    assert_sampling_chi2(
        "Voigtian",
        &Pdf::Voigtian(Voigtian {
            obs_idx: 0,
            mean: ParamRef::Param(0),
            width: ParamRef::Param(1),
            sigma: ParamRef::Param(2),
        }),
        &[(60.0, 120.0)],
        &[91.2, 2.5, 1.8],
        &[
            60.0, 78.0, 85.0, 88.5, 90.2, 91.2, 92.2, 94.0, 97.5, 105.0, 120.0,
        ],
        104,
    );

    assert_sampling_chi2(
        "BreitWigner",
        &Pdf::BreitWigner(BreitWigner {
            obs_idx: 0,
            mean: ParamRef::Param(0),
            width: ParamRef::Param(1),
        }),
        &[(60.0, 120.0)],
        &[91.2, 3.0],
        &[
            60.0, 78.0, 85.0, 88.5, 90.2, 91.2, 92.2, 94.0, 97.5, 105.0, 120.0,
        ],
        105,
    );

    assert_sampling_chi2(
        "Landau",
        &Pdf::Landau(Landau {
            obs_idx: 0,
            mpv: ParamRef::Param(0),
            sigma: ParamRef::Param(1),
        }),
        &[(0.0, 60.0)],
        &[12.5, 2.3],
        &[0.0, 8.0, 11.0, 13.0, 15.5, 19.0, 24.0, 32.0, 45.0, 60.0],
        106,
    );

    assert_sampling_chi2(
        "Argus",
        &Pdf::Argus(Argus::standard(0, ParamRef::Param(0), ParamRef::Param(1))),
        &[(5.20, 5.30)],
        &[5.289, -20.0],
        &[5.20, 5.215, 5.23, 5.245, 5.26, 5.272, 5.282, 5.289, 5.30],
        107,
    );

    assert_sampling_chi2(
        "Exponential",
        &Pdf::Exponential(Exponential {
            obs_idx: 0,
            lambda: ParamRef::Param(0),
        }),
        &dom,
        &[-0.045],
        &edges_10,
        108,
    );

    assert_sampling_chi2(
        "PowerLaw(alpha=-1)",
        &Pdf::PowerLaw(PowerLaw {
            obs_idx: 0,
            alpha: ParamRef::Param(0),
        }),
        &dom,
        &[-1.0],
        &edges_10,
        109,
    );

    assert_sampling_chi2(
        "Bernstein",
        &Pdf::Bernstein(Bernstein {
            obs_idx: 0,
            x_min: 100.0,
            x_max: 160.0,
            coeffs: vec![
                ParamRef::Const(1.0),
                ParamRef::Const(0.6),
                ParamRef::Const(0.3),
                ParamRef::Const(0.15),
            ],
            squared_coeffs: false,
        }),
        &dom,
        &[],
        &edges_10,
        110,
    );

    assert_sampling_chi2(
        "Dijet",
        &Pdf::Dijet(Dijet {
            obs_idx: 0,
            sqrt_s: 13000.0,
            params: vec![ParamRef::Param(0), ParamRef::Param(1), ParamRef::Param(2)],
        }),
        &[(1000.0, 5000.0)],
        &[6.5, -5.2, -0.25],
        &[
            1000.0, 1150.0, 1350.0, 1600.0, 1950.0, 2400.0, 3100.0, 5000.0,
        ],
        111,
    );

    // HistPdf (both order 0 and order 1 on variable bins!)
    let h_edges = vec![0.0, 1.0, 3.0, 6.0, 10.0];
    let h_contents = vec![15.0, 40.0, 30.0, 25.0];
    let fine_edges = [0.0, 0.5, 1.0, 2.0, 3.0, 4.5, 6.0, 8.0, 10.0];
    for (label, interp) in [
        ("HistPdf(const)", HistInterpolation::PiecewiseConstant),
        ("HistPdf(linear)", HistInterpolation::Linear),
    ] {
        assert_sampling_chi2(
            label,
            &Pdf::Hist(HistPdf {
                obs_idx: 0,
                bin_edges: h_edges.clone(),
                bin_contents: h_contents.clone(),
                interpolation: interp,
            }),
            &[(0.0, 10.0)],
            &[],
            &fine_edges,
            112,
        );
    }

    // AddPdf (extended signal + background)
    let add_ext = Pdf::Add(AddPdf {
        pdfs: vec![
            Pdf::Gaussian(Gaussian {
                obs_idx: 0,
                mean: ParamRef::Param(0),
                sigma: ParamRef::Param(1),
            }),
            Pdf::Exponential(Exponential {
                obs_idx: 0,
                lambda: ParamRef::Param(2),
            }),
        ],
        coeffs: vec![ParamRef::Param(3), ParamRef::Param(4)],
        mode: AddMode::Extended,
    });
    assert_sampling_chi2(
        "AddPdf(extended)",
        &add_ext,
        &dom,
        &[125.0, 2.5, -0.04, 150.0, 850.0],
        &edges_10,
        113,
    );

    // ParametricShapeBinPdf
    let pbin = Pdf::ParametricShapeBin(ParametricShapeBinPdf {
        pdf: Box::new(Pdf::Exponential(Exponential {
            obs_idx: 0,
            lambda: ParamRef::Param(0),
        })),
        bin_edges: vec![100.0, 110.0, 118.0, 124.0, 128.0, 136.0, 160.0],
    });
    assert_sampling_chi2(
        "ParametricShapeBinPdf",
        &pbin,
        &dom,
        &[-0.045],
        &[100.0, 110.0, 118.0, 124.0, 128.0, 136.0, 160.0],
        114,
    );

    // 2D Conditional ProdPdf sampling: G(x; mu=125.0, sigma=y) * G(y; 2.2, 0.5)
    let prod_cond = Pdf::Prod(ProdPdf::new(vec![
        ProdFactor {
            pdf: Pdf::Gaussian(Gaussian {
                obs_idx: 1,
                mean: ParamRef::Param(1),
                sigma: ParamRef::Param(2),
            }),
            conditional_obs: None,
        },
        ProdFactor {
            pdf: Pdf::Gaussian(Gaussian {
                obs_idx: 0,
                mean: ParamRef::Param(0),
                sigma: ParamRef::Obs(1),
            }),
            conditional_obs: Some(vec![0]),
        },
    ]));
    let mut rng = Rng::new(2026);
    let cols = prod_cond
        .sample(
            &[(80.0, 170.0), (0.5, 6.0)],
            &[125.0, 2.2, 0.5],
            30_000,
            &mut rng,
        )
        .unwrap();
    assert_eq!(cols.len(), 2);
    // E[y] ~ 2.2, E[x] ~ 125.0, Var(x) = E[y^2] = 2.2^2 + 0.5^2 = 5.09
    let mean_x = cols[0].iter().sum::<f64>() / cols[0].len() as f64;
    let mean_y = cols[1].iter().sum::<f64>() / cols[1].len() as f64;
    let var_x = cols[0].iter().map(|&x| (x - mean_x).powi(2)).sum::<f64>() / cols[0].len() as f64;
    assert_rel_close("2D conditional E[x]", mean_x, 125.0, 0.005, 0.1);
    assert_rel_close("2D conditional E[y]", mean_y, 2.2, 0.01, 0.02);
    assert_rel_close("2D conditional Var(x)=E[y^2]", var_x, 5.09, 0.05, 0.0);
}
