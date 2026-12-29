//! End-to-end verification and live ROOT 6.30 / CMS Combine v10.3.1 oracle suite for
//! Wave 3 Stage 3B-2 (`src/workspace/compile.rs`, `G2.04`–`G2.06`).
//!
//! Exercises:
//! 1. Direct binary `.root` `RooWorkspace` compilation & live RooFit/Combine parity on all 3
//!    real ROOT 6.30.07 / `text2workspace.py` fixtures in `tests/vectors/wave3/`:
//!    - `hgg_multipdf_ws.root` (16 PDFs, `RooMultiPdf`, `RooDoubleCBFast`, `RooCrystalBall` asym,
//!      `RooBernsteinFast<2>`, `RooPolynomial`, `RooHistPdf`, recursive `RooAddPdf`, `RooGenericPdf`)
//!    - `simul_2d_ws.root` (`RooSimultaneous`, 2D conditional `RooProdPdf`, `RooVoigtian`,
//!      `RooFormulaVar`, weighted events, snapshot loading)
//!    - `t2w_parametric_ws.root` (real `text2workspace.py` output with `ProcessNormalization`,
//!      `SimpleGaussianConstraint`, `RooMultiPdf`, empty `pdfbins_binch1`, live Combine
//!      `FitDiagnostics`, `Significance`, and `AsymptoticLimits` `CLs` + `Pmu`!)
//! 2. Declarative TOML & lossless HS3 `v0.2` round-trip compilation parity (`< 1e-10`).
//! 3. Parametric & hybrid CMS Combine `.txt` datacard compilation (`<pdf>_norm`, `lnN` sym/asym,
//!    `param`, `rateParam`, `discrete`, shared `r`/`lumi` across unbinned + counting channels).
//! 4. All 23 `RooPdfDef` variants, all `RooFuncDef` variants (`AsymPow`, `ProcessNormalization`,
//!    `LinearVar`, `Product`, `Addition`, `RecursiveFraction`, `Formula`), and fast error handling
//!    for `Unsupported` C++ classes (`RooNovosibirsk`) and cyclic formulas/PDFs.

#![allow(clippy::excessive_precision, clippy::approx_constant)]

mod common;
use common::assert_close;

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use hep_combine::parametric::{
    asymptotic_limits_parametric, fit_parametric, significance_parametric, ParametricChannel,
    ParametricModel,
};
use hep_combine::quiet;
use hep_combine::stats::{LimitRule, LimitsOptions, SignificanceOptions};
use hep_combine::workspace::compile::{
    compile_parametric_datacard, compile_workspace, load_and_compile, CompileOptions,
};
use hep_combine::workspace::declarative::{
    export_hs3_json, parse_declarative_toml, parse_hs3_json,
};
use hep_combine::workspace::graph::{
    RooBinning, RooDataHistDef, RooDataSetDef, RooFormulaDef, RooFuncDef, RooModelConfigDef,
    RooPdfDef, RooVarDef, RooWorkspaceGraph,
};
use hep_combine::workspace::read_rooworkspace;

fn fixture_path(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/vectors/wave3")
        .join(name)
}

/// Audit exact analytic gradient of `model.nll_and_grad` against central finite differences
/// across every non-constant parameter (`< 1e-6`).
fn audit_gradient(label: &str, model: &ParametricModel, params: &[f64]) {
    let (v0, grad) = model.nll_and_grad(params);
    assert!(v0.is_finite(), "{label}: NLL is non-finite ({v0})");
    assert_eq!(grad.len(), params.len());

    for j in 0..params.len() {
        if model.constant.contains(&j) {
            continue;
        }
        let mut h = 1e-6 * params[j].abs().max(1e-2);
        let (lo, hi) = model.bounds[j];
        if hi.is_finite() && params[j] + h > hi {
            h = (hi - params[j]) * 0.25;
        }
        if lo.is_finite() && params[j] - h < lo {
            h = h.min((params[j] - lo) * 0.25);
        }
        if h <= 1e-12 {
            continue;
        }
        let mut p_hi = params.to_vec();
        let mut p_lo = params.to_vec();
        p_hi[j] += h;
        p_lo[j] -= h;
        let fd = (model.nll(&p_hi) - model.nll(&p_lo)) / (2.0 * h);
        assert_close(
            grad[j],
            fd,
            2e-7,
            1e-6,
            &format!("{label} grad[{}='{}']", j, model.names[j]),
        );
    }
}

fn fit_val(res: &hep_combine::fit::FitResult, name: &str) -> (f64, f64) {
    let pos = res.names.iter().position(|n| n == name).unwrap_or_else(|| {
        panic!(
            "parameter '{name}' missing from FitResult ({:?})",
            res.names
        )
    });
    (res.values[pos], res.errors[pos])
}

// =============================================================================
// 1. Real Binary .root Fixture 1: hgg_multipdf_ws.root
// =============================================================================

#[test]
fn compile_hgg_multipdf_root_and_match_live_roofit() {
    let path = fixture_path("hgg_multipdf_ws.root");
    let ws = read_rooworkspace(&path, Some("w")).unwrap();

    // Auto-detects `model_ext` and `data_unw`.
    let cw = compile_workspace(&ws, &CompileOptions::default()).unwrap();
    assert!(cw.has_multipdf());
    assert_eq!(cw.discrete_slots.len(), 1);

    let slot = &cw.discrete_slots[0];
    assert_eq!(slot.index_name, "pdf_index");
    assert_eq!(slot.channel_idx, 0);
    assert_eq!(slot.component_idx, 1);
    assert_close(slot.correction, 0.5, 1e-12, 1e-12, "multipdf correction");
    assert_eq!(slot.default_index, 0);
    assert_eq!(slot.candidates.len(), 4);
    assert_eq!(
        slot.candidates
            .iter()
            .map(|c| c.name.as_str())
            .collect::<Vec<_>>(),
        vec!["bkg_exp", "bkg_bern", "bkg_cheb", "bkg_pow"]
    );
    assert_eq!(
        slot.candidates
            .iter()
            .map(|c| c.n_params)
            .collect::<Vec<_>>(),
        vec![Some(2.0), Some(4.0), Some(3.0), Some(2.0)]
    );

    // Check own_params exclusivity for all 4 candidates.
    let own_names = |k: usize| -> Vec<String> {
        slot.candidates[k]
            .own_params
            .iter()
            .map(|&i| cw.model.names[i].clone())
            .collect()
    };
    assert_eq!(own_names(0), vec!["bkg_exp_lam"]);
    let b_own = own_names(1);
    assert_eq!(b_own.len(), 3);
    assert!(b_own.contains(&"bkg_bern_c0".to_string()));
    assert!(b_own.contains(&"bkg_bern_c1".to_string()));
    assert!(b_own.contains(&"bkg_bern_c2".to_string()));
    let c_own = own_names(2);
    assert_eq!(c_own.len(), 2);
    assert_eq!(own_names(3), vec!["bkg_pow_a"]);

    // Exact analytic gradient check on candidate 0 (`bkg_exp`) at interior point.
    let mut probe = cw.model.initial.clone();
    probe[cw.model.index("nsig").unwrap()] = 3.5;
    probe[cw.model.index("nbkg").unwrap()] = 7.0;
    probe[cw.model.index("bkg_exp_lam").unwrap()] = -0.02;
    audit_gradient("hgg_multipdf idx=0", &cw.model, &probe);

    // Live PyROOT MLE parity (idx=0: bkg_exp, fixing signal shape params just like H->gg fits).
    let sig_fixed = vec![
        ("MH".to_string(), 125.0),
        ("sig_sigma".to_string(), 1.5),
        ("sig_a1".to_string(), 1.8),
        ("sig_n1".to_string(), 3.5),
        ("sig_a2".to_string(), 2.1),
        ("sig_n2".to_string(), 4.5),
    ];
    let fit0 = fit_parametric(&cw.model, &sig_fixed, None, &quiet).unwrap();
    assert!(fit0.converged, "hgg idx=0 fit failed: {}", fit0.message);

    // Live PyROOT Minuit2(eps=1e-8) exact MLE parity (idx=0: bkg_exp, fixing signal shape params).
    let (nsig, nsig_err) = fit_val(&fit0, "nsig");
    let (nbkg, nbkg_err) = fit_val(&fit0, "nbkg");
    let (lam, lam_err) = fit_val(&fit0, "bkg_exp_lam");
    assert_close(nsig, 3.0751496532, 1e-4, 1e-4, "hgg idx=0 nsig");
    assert_close(nsig_err, 1.9627610098, 1e-3, 1e-3, "hgg idx=0 nsig_err");
    assert_close(nbkg, 6.9248524880, 1e-4, 1e-4, "hgg idx=0 nbkg");
    assert_close(nbkg_err, 2.7757506702, 1e-3, 1e-3, "hgg idx=0 nbkg_err");
    assert_close(lam, -0.0058190487, 1e-4, 5e-3, "hgg idx=0 bkg_exp_lam");
    assert_close(
        lam_err,
        0.0161727610,
        8e-4,
        3e-2,
        "hgg idx=0 bkg_exp_lam_err",
    );

    // Switch active MultiPdf candidate to index 3 (`bkg_pow` RooGenericPdf) and match live PyROOT MLE!
    let m3 = cw.with_discrete_indices(&[3]).unwrap();
    let mut probe3 = m3.initial.clone();
    probe3[m3.index("nsig").unwrap()] = 3.5;
    probe3[m3.index("nbkg").unwrap()] = 7.0;
    probe3[m3.index("bkg_pow_a").unwrap()] = -2.0;
    audit_gradient("hgg_multipdf idx=3", &m3, &probe3);

    let fit3 = fit_parametric(&m3, &sig_fixed, None, &quiet).unwrap();
    assert!(fit3.converged, "hgg idx=3 fit failed: {}", fit3.message);
    // Live PyROOT Minuit2(eps=1e-8) exact MLE parity (idx=3: bkg_pow RooGenericPdf).
    let (nsig3, nsig3_err) = fit_val(&fit3, "nsig");
    let (nbkg3, nbkg3_err) = fit_val(&fit3, "nbkg");
    let (powa3, _) = fit_val(&fit3, "bkg_pow_a");
    assert_close(nsig3, 3.0787393366, 1e-4, 1e-4, "hgg idx=3 nsig");
    assert_close(nsig3_err, 1.9614016069, 1e-3, 1e-3, "hgg idx=3 nsig_err");
    assert_close(nbkg3, 6.9212538064, 1e-4, 1e-4, "hgg idx=3 nbkg");
    assert_close(nbkg3_err, 2.7734914348, 1e-3, 1e-3, "hgg idx=3 nbkg_err");
    assert_close(powa3, -0.8222492219, 5e-3, 5e-3, "hgg idx=3 bkg_pow_a");

    // Weighted RooDataSet (`data_wgt`) and Binned RooDataHist (`data_hist`) compilation + gradients.
    let cw_wgt = compile_workspace(
        &ws,
        &CompileOptions {
            data_name: Some("data_wgt".into()),
            mass: Some(125.5),
            ..CompileOptions::default()
        },
    )
    .unwrap();
    assert_close(
        cw_wgt.model.initial[cw_wgt.model.index("MH").unwrap()],
        125.5,
        1e-12,
        1e-12,
        "mass override MH",
    );
    assert!(cw_wgt.model.has_weighted_channels());
    audit_gradient(
        "hgg_multipdf data_wgt",
        &cw_wgt.model,
        &cw_wgt.model.initial,
    );

    let cw_hist = compile_workspace(
        &ws,
        &CompileOptions {
            data_name: Some("data_hist".into()),
            ..CompileOptions::default()
        },
    )
    .unwrap();
    assert!(matches!(
        cw_hist.model.channels[0],
        ParametricChannel::BinnedParametric { .. }
    ));
    audit_gradient(
        "hgg_multipdf data_hist",
        &cw_hist.model,
        &cw_hist.model.initial,
    );
}

#[test]
fn compile_all_individual_pdfs_in_hgg_workspace_match_pyroot_values() {
    let ws = read_rooworkspace(&fixture_path("hgg_multipdf_ws.root"), Some("w")).unwrap();

    // Every supported PDF inside hgg_multipdf_ws.root must compile cleanly, pass analytic gradient
    // audit, and match exact PyROOT unnormalized evaluation at CMS_hgg_mass = 177.5 (from w.Print("v")).
    let expected_unnorm_at_177_5: &[(&str, f64)] = &[
        ("sig_gaus", 9.87711e-267),
        ("sig_cb", 9.87711e-267),
        ("sig_dcb", 3.812e-07),
        ("sig_rcb", 8.64948e-07), // asymmetric RooCrystalBall (sigmaL=1.5, sigmaR=1.8)!
        ("pdf_bw", 0.000362622),
        ("pdf_landau", 0.000942813),
        ("pdf_argus", 16.9799),
        ("bkg_exp", 0.0118255),
        ("pdf_pow_native", 6.34695e-08),
        ("bkg_bern", 0.265869),
        ("pdf_bfast2", 0.318848), // RooBernsteinFast<2> with implicit c0 = 1.0!
        ("bkg_cheb", 0.7325),
        ("pdf_poly", 2.37563),  // RooPolynomial lowest_order = 1!
        ("bkg_pow", 0.0951233), // RooGenericPdf "TMath::Power(x[0]/100.0, x[1])"
        ("pdf_hist", 9.7),      // RooHistPdf order-1 linear interpolation!
    ];

    for &(pdf_name, expected_val) in expected_unnorm_at_177_5 {
        let cw = compile_workspace(
            &ws,
            &CompileOptions {
                pdf_name: Some(pdf_name.into()),
                data_name: Some("data_unw".into()),
                ..CompileOptions::default()
            },
        )
        .unwrap_or_else(|e| panic!("failed to compile PDF '{pdf_name}': {e}"));

        let ParametricChannel::Unbinned { components, .. } = &cw.model.channels[0] else {
            panic!("expected Unbinned channel for '{pdf_name}'");
        };
        let got_unnorm = components[0].pdf.eval_unnorm(&[177.5], &cw.model.initial);

        // Note: RooBreitWigner uses 1/((x-m)^2 + (w/2)^2), RooHistPdf density = count / bin_width (48.5 / 5 = 9.7).
        assert_close(
            got_unnorm,
            expected_val,
            1e-300,
            2e-4,
            &format!("unnorm({pdf_name} @ 177.5)"),
        );

        // Also audit analytic NLL gradient on `data_unw` for every PDF with free parameters!
        // Note: RooLandau(mean=125, sigma=1.5) strictly underflows to 0.0 at x=105.2 (-13.2 sigma
        // left of the Landau peak), so test Landau's gradient with mean shifted to 105.0 where all
        // events lie inside the Landau support.
        if !cw.model.names.is_empty() && pdf_name != "pdf_hist" {
            let mut pt = cw.model.initial.clone();
            if pdf_name == "pdf_landau" {
                if let Some(mh_idx) = cw.model.index("MH") {
                    pt[mh_idx] = 105.0;
                }
            }
            audit_gradient(&format!("hgg single PDF '{pdf_name}'"), &cw.model, &pt);
        }
    }

    // Verify recursive fraction RooAddPdf (`model_frac` with ROOT 6 RooRecursiveFraction) compiles & has exact gradient!
    let cw_frac = compile_workspace(
        &ws,
        &CompileOptions {
            pdf_name: Some("model_frac".into()),
            data_name: Some("data_unw".into()),
            ..CompileOptions::default()
        },
    )
    .unwrap();
    audit_gradient("hgg model_frac", &cw_frac.model, &cw_frac.model.initial);
}

// =============================================================================
// 2. Real Binary .root Fixture 2: simul_2d_ws.root
// =============================================================================

#[test]
fn compile_simul_2d_root_with_snapshot_and_match_live_roofit() {
    let path = fixture_path("simul_2d_ws.root");
    let ws = read_rooworkspace(&path, Some("w_simul")).unwrap();

    // 1. Live variable values (mu0 = 126.25, dm = 0.5).
    let cw_live = compile_workspace(&ws, &CompileOptions::default()).unwrap();
    assert!(!cw_live.has_multipdf());
    assert_eq!(cw_live.model.channels.len(), 2);
    assert_eq!(cw_live.model.channels[0].name(), "ch_sr");
    assert_eq!(cw_live.model.channels[1].name(), "ch_cr");
    assert_eq!(cw_live.model.primary_poi_name().unwrap(), "mu0");

    // Verify dataset splitting by `CMS_channel` ([0, 0, 1, 1, 0]).
    match &cw_live.model.channels[0] {
        ParametricChannel::Unbinned {
            observables,
            data,
            extended,
            ..
        } => {
            assert_eq!(observables, &vec!["x".to_string(), "y".to_string()]);
            assert_eq!(data.num_events(), 3);
            assert_close(data.sum_weights, 6.6, 1e-12, 1e-12, "ch_sr sum_weights");
            assert!(!extended);
        }
        other => panic!("expected Unbinned ch_sr, got {other:?}"),
    }
    match &cw_live.model.channels[1] {
        ParametricChannel::Unbinned {
            observables,
            data,
            extended,
            ..
        } => {
            assert_eq!(observables, &vec!["x".to_string(), "y".to_string()]);
            assert_eq!(data.num_events(), 2);
            assert_close(data.sum_weights, 2.0, 1e-12, 1e-12, "ch_cr sum_weights");
            assert!(!extended);
        }
        other => panic!("expected Unbinned ch_cr, got {other:?}"),
    }

    // Non-extended RooSimultaneous adds constant +sum_w * ln(N_channels) = 8.6 * ln(2) to joint NLL.
    let sim_const_offset = 8.6_f64 * 2.0_f64.ln();
    let nll_live = cw_live.model.nll(&cw_live.model.initial);
    assert_close(
        nll_live + sim_const_offset,
        56.7755209352,
        1e-8,
        1e-8,
        "simul_2d NLL live (+sum_w ln 2)",
    );
    audit_gradient("simul_2d live", &cw_live.model, &cw_live.model.initial);

    // 2. Snapshot loading (`prefit_snap`: mu0 = 125.0, dm = 0.5).
    let cw_snap = compile_workspace(
        &ws,
        &CompileOptions {
            apply_snapshot: Some("prefit_snap".into()),
            ..CompileOptions::default()
        },
    )
    .unwrap();
    let mu0_idx = cw_snap.model.index("mu0").unwrap();
    assert_close(
        cw_snap.model.initial[mu0_idx],
        125.0,
        1e-12,
        1e-12,
        "snap mu0",
    );
    let nll_snap = cw_snap.model.nll(&cw_snap.model.initial);
    assert_close(
        nll_snap + sim_const_offset,
        53.6644431773,
        1e-8,
        1e-8,
        "simul_2d NLL prefit_snap (+sum_w ln 2)",
    );
    // ROOT's TMath::Voigt lookup table has ~1e-7 accuracy vs our exact Faddeeva Voigtian.
    assert_close(
        nll_live - nll_snap,
        56.7755209352 - 53.6644431773,
        1e-6,
        1e-6,
        "simul_2d delta NLL (live - snap)",
    );
    audit_gradient(
        "simul_2d prefit_snap",
        &cw_snap.model,
        &cw_snap.model.initial,
    );

    // 3. Live RooFit Minuit2(eps=1e-8) MLE parity (mu0, y_mean, lam_ch2 free; dm/voigt/y_sig fixed).
    let fixed = vec![
        ("dm".to_string(), 0.5),
        ("voigt_width".to_string(), 1.2),
        ("voigt_sigma".to_string(), 1.8),
        ("y_sig".to_string(), 1.5),
    ];
    let fit = fit_parametric(&cw_snap.model, &fixed, None, &quiet).unwrap();
    assert!(fit.converged, "simul_2d fit failed: {}", fit.message);
    assert_close(
        fit.nll + sim_const_offset,
        45.4467168966,
        1e-6,
        1e-6,
        "simul_2d minNll (+sum_w ln 2)",
    );

    let (mu0_hat, _) = fit_val(&fit, "mu0");
    let (y_mean_hat, y_mean_err) = fit_val(&fit, "y_mean");
    let (lam_hat, _) = fit_val(&fit, "lam_ch2");
    assert_close(mu0_hat, 120.0, 1e-4, 1e-4, "simul_2d mu0_hat");
    assert_close(y_mean_hat, 5.1127639114, 1e-4, 1e-4, "simul_2d y_mean_hat");
    assert_close(y_mean_err, 0.5133032355, 1e-3, 2e-3, "simul_2d y_mean_err");
    assert_close(lam_hat, 0.0, 1e-4, 1e-4, "simul_2d lam_ch2_hat");
}

// =============================================================================
// 3. Real Binary .root Fixture 3: t2w_parametric_ws.root + LIVE COMBINE PARITY!
// =============================================================================

#[test]
fn compile_t2w_parametric_root_and_match_live_hep_combine_sig_limits() {
    let path = fixture_path("t2w_parametric_ws.root");
    let cw = load_and_compile(&path, None, &CompileOptions::default(), &quiet).unwrap();

    // Structural verification of text2workspace.py lowering:
    assert!(cw.has_multipdf());
    assert_eq!(cw.discrete_slots.len(), 1);
    assert_eq!(cw.discrete_slots[0].index_name, "pdfindex_ch1");
    assert_eq!(cw.discrete_slots[0].candidates.len(), 2);
    assert_eq!(cw.model.channels.len(), 1);
    assert_eq!(cw.model.channels[0].name(), "ch1");
    assert_eq!(cw.model.primary_poi_name().unwrap(), "r");
    assert_eq!(cw.model.constraints.len(), 2); // lumi + asym_sys extracted from pdf_binch1!

    // Exact analytic gradient audit BOTH inside |asym_sys| < 0.5 (6th-order smoothstep)
    // AND outside |asym_sys| > 0.5 (asymmetric linear branches)!
    for asym_val in [-0.8, -0.25, 0.0, 0.25, 0.8] {
        let mut pt = cw.model.initial.clone();
        pt[cw.model.index("r").unwrap()] = 0.4;
        pt[cw.model.index("lumi").unwrap()] = 0.3;
        pt[cw.model.index("asym_sys").unwrap()] = asym_val;
        pt[cw.model.index("shapeBkg_bkg_ch1__norm").unwrap()] = 12.0;
        pt[cw.model.index("b_lam").unwrap()] = -0.02;
        audit_gradient(
            &format!("t2w_parametric asym_sys={asym_val}"),
            &cw.model,
            &pt,
        );
    }

    // --- 3A. FitDiagnostics parity (live Combine v10.3.1 on t2w_parametric_ws.root) ---
    // Live Combine: r = 0.255861 +/- 0.176675, b_lam = -0.010593 +/- 0.015894,
    //               shapeBkg_bkg_ch1__norm = 7.441381 +/- 2.816944,
    //               lumi = 0.0 +/- 1.000000, asym_sys = 0.0 +/- 1.000004
    let fit = fit_parametric(&cw.model, &[], None, &quiet).unwrap();
    assert!(fit.converged, "t2w fit failed: {}", fit.message);
    let (r_hat, r_err) = fit_val(&fit, "r");
    let (norm_hat, norm_err) = fit_val(&fit, "shapeBkg_bkg_ch1__norm");
    let (lam_hat, lam_err) = fit_val(&fit, "b_lam");
    let (lumi_hat, lumi_err) = fit_val(&fit, "lumi");
    let (asym_hat, asym_err) = fit_val(&fit, "asym_sys");

    assert_close(r_hat, 0.2558612989, 1e-4, 5e-4, "t2w Combine r_hat");
    assert_close(r_err, 0.1766746295, 2e-4, 1e-3, "t2w Combine r_err");
    assert_close(norm_hat, 7.4413809946, 5e-4, 5e-4, "t2w Combine norm_hat");
    assert_close(norm_err, 2.8169438909, 1e-3, 1e-3, "t2w Combine norm_err");
    assert_close(lam_hat, -0.0105926037, 1e-4, 1e-3, "t2w Combine b_lam_hat");
    // b_lam (-0.0106) sits within 1 sigma of upper bound 0.0; Minuit's internal sin() bound
    // transform differs by ~3.5e-4 from the exact unconstrained observed Hessian width.
    assert_close(lam_err, 0.0158940725, 5e-4, 3e-2, "t2w Combine b_lam_err");
    assert_close(lumi_hat, 0.0, 1e-4, 1e-3, "t2w Combine lumi_hat");
    assert_close(lumi_err, 1.0000002999, 1e-3, 1e-3, "t2w Combine lumi_err");
    assert_close(asym_hat, 0.0, 1e-4, 1e-3, "t2w Combine asym_hat");
    assert_close(asym_err, 1.0000035028, 1e-3, 1e-3, "t2w Combine asym_err");

    // --- 3B. Significance parity (live Combine -M Significance: Z = 2.32348) ---
    let sig_obs =
        significance_parametric(&cw.model, &SignificanceOptions::default(), &quiet).unwrap();
    assert_close(
        sig_obs.significance,
        2.32348,
        5e-4,
        5e-4,
        "t2w Combine Significance (capped)",
    );
    let sig_uncapped = significance_parametric(
        &cw.model,
        &SignificanceOptions::default().with_uncapped(true),
        &quiet,
    )
    .unwrap();
    assert_close(
        sig_uncapped.significance,
        2.32348,
        5e-4,
        5e-4,
        "t2w Combine Significance (uncapped)",
    );

    // --- 3C. AsymptoticLimits parity (live Combine -M AsymptoticLimits CLs & Pmu!) ---
    // Note: t2w_parametric_ws.root stores `mgg` with 16 bins (width 5 GeV vs sig_s = 1.6 GeV),
    // which causes Combine's default `generateBinned` Asimov to place zero points at 125 GeV
    // (distorting Combine's 16-bin 2.5% expected limit to 0.1352). Setting `mgg.setBins(1000)` in
    // Combine gives the exact continuous-Asimov Combine limits below, matching our GL8 Asimov to < 1e-3!
    let lim_cls =
        asymptotic_limits_parametric(&cw.model, &LimitsOptions::default(), &quiet).unwrap();
    assert_close(
        lim_cls.observed.unwrap(),
        0.6661,
        1e-3,
        1e-3,
        "t2w Combine CLs obs",
    );
    let exp_cls_oracle = [0.1467, 0.2158, 0.3477, 0.5791, 0.9292];
    for (q, &exp_ref) in exp_cls_oracle.iter().enumerate() {
        assert_close(
            lim_cls.expected[q],
            exp_ref,
            1e-3,
            2e-3,
            &format!("t2w Combine CLs exp[{q}]"),
        );
    }

    // Native Pmu (legacy_pmu_compat = false): REV-STAT-03 gives exact 0.0 when s_q <= 0 (exp-2 at 95% CL).
    let lim_pmu = asymptotic_limits_parametric(
        &cw.model,
        &LimitsOptions::default().with_rule(LimitRule::Pmu),
        &quiet,
    )
    .unwrap();
    assert_close(
        lim_pmu.observed.unwrap(),
        0.6502,
        1e-3,
        1e-3,
        "t2w Combine Pmu obs",
    );
    assert_eq!(
        lim_pmu.expected[0], 0.0,
        "t2w native Pmu exp[0] must be 0.0 (REV-STAT-03)"
    );
    let exp_pmu_oracle = [0.0334, 0.0792, 0.2676, 0.5510, 0.9183];
    for (q, &exp_ref) in exp_pmu_oracle.iter().enumerate().skip(1) {
        let rtol = if q == 4 { 7e-3 } else { 2e-3 };
        assert_close(
            lim_pmu.expected[q],
            exp_ref,
            1e-3,
            rtol,
            &format!("t2w Combine Pmu exp[{q}]"),
        );
    }
    // Legacy Combine compat mode reproduces Combine's squared exp-2 branch.
    let lim_pmu_legacy = asymptotic_limits_parametric(
        &cw.model,
        &LimitsOptions::default()
            .with_rule(LimitRule::Pmu)
            .with_legacy_pmu_compat(true),
        &quiet,
    )
    .unwrap();
    for (q, &exp_ref) in exp_pmu_oracle.iter().enumerate() {
        let rtol = if q == 4 { 7e-3 } else { 2e-3 };
        assert_close(
            lim_pmu_legacy.expected[q],
            exp_ref,
            1e-3,
            rtol,
            &format!("t2w Combine Pmu legacy exp[{q}]"),
        );
    }
    eprintln!(
        "t2w_parametric_ws.root summary:\n  r = {:.6} +/- {:.6}, norm = {:.6} +/- {:.6}, b_lam = {:.6} +/- {:.6}\n  Z_obs = {:.5}, Z_uncapped = {:.5}\n  CLs obs = {:.4}, exp = {:?}\n  Pmu obs = {:.4}, exp = {:?}",
        r_hat, r_err, norm_hat, norm_err, lam_hat, lam_err,
        sig_obs.significance, sig_uncapped.significance,
        lim_cls.observed.unwrap(),
        lim_cls.expected.map(|v| (v * 1e4).round() / 1e4),
        lim_pmu.observed.unwrap(),
        lim_pmu.expected.map(|v| (v * 1e4).round() / 1e4),
    );
}

// =============================================================================
// 4. HS3 v0.2 Lossless Round-Trip Parity (< 1e-10) & Declarative TOML Coverage
// =============================================================================

#[test]
fn hs3_v02_roundtrip_compilation_parity_exact_to_1e_10() {
    let ws_root = read_rooworkspace(&fixture_path("t2w_parametric_ws.root"), Some("w")).unwrap();
    let hs3_json = export_hs3_json(&ws_root).unwrap();
    let ws_hs3 = parse_hs3_json(&hs3_json, None).unwrap();

    let cw_root = compile_workspace(&ws_root, &CompileOptions::default()).unwrap();
    let cw_hs3 = compile_workspace(&ws_hs3, &CompileOptions::default()).unwrap();

    assert_eq!(cw_root.model.channels.len(), cw_hs3.model.channels.len());
    assert_eq!(cw_root.discrete_slots.len(), cw_hs3.discrete_slots.len());
    assert_eq!(
        cw_root.model.constraints.len(),
        cw_hs3.model.constraints.len()
    );

    // Evaluate at identical parameter values mapped by name.
    let mut pt_root = cw_root.model.initial.clone();
    let mut pt_hs3 = cw_hs3.model.initial.clone();
    for (name, val) in [
        ("r", 0.35),
        ("lumi", -0.2),
        ("asym_sys", 0.35),
        ("shapeBkg_bkg_ch1__norm", 9.5),
        ("b_lam", -0.015),
    ] {
        pt_root[cw_root.model.index(name).unwrap()] = val;
        pt_hs3[cw_hs3.model.index(name).unwrap()] = val;
    }

    let (nll_r, grad_r) = cw_root.model.nll_and_grad(&pt_root);
    let (nll_h, grad_h) = cw_hs3.model.nll_and_grad(&pt_hs3);
    assert_close(nll_h, nll_r, 1e-12, 1e-12, "HS3 vs ROOT NLL");

    for name in ["r", "lumi", "asym_sys", "shapeBkg_bkg_ch1__norm", "b_lam"] {
        let gr = grad_r[cw_root.model.index(name).unwrap()];
        let gh = grad_h[cw_hs3.model.index(name).unwrap()];
        assert_close(gh, gr, 1e-12, 1e-12, &format!("HS3 vs ROOT grad[{name}]"));
    }

    // Identical MLE, Significance, and AsymptoticLimits to < 1e-10!
    let fit_r = fit_parametric(&cw_root.model, &[], None, &quiet).unwrap();
    let fit_h = fit_parametric(&cw_hs3.model, &[], None, &quiet).unwrap();
    assert_close(fit_h.nll, fit_r.nll, 1e-11, 1e-11, "HS3 vs ROOT minNll");
    for name in ["r", "lumi", "asym_sys", "shapeBkg_bkg_ch1__norm", "b_lam"] {
        let (vr, er) = fit_val(&fit_r, name);
        let (vh, eh) = fit_val(&fit_h, name);
        assert_close(vh, vr, 1e-10, 1e-10, &format!("HS3 vs ROOT MLE[{name}]"));
        assert_close(eh, er, 1e-10, 1e-10, &format!("HS3 vs ROOT err[{name}]"));
    }

    let sig_r =
        significance_parametric(&cw_root.model, &SignificanceOptions::default(), &quiet).unwrap();
    let sig_h =
        significance_parametric(&cw_hs3.model, &SignificanceOptions::default(), &quiet).unwrap();
    assert_close(
        sig_h.significance,
        sig_r.significance,
        1e-10,
        1e-10,
        "HS3 vs ROOT Significance",
    );

    let lim_r =
        asymptotic_limits_parametric(&cw_root.model, &LimitsOptions::default(), &quiet).unwrap();
    let lim_h =
        asymptotic_limits_parametric(&cw_hs3.model, &LimitsOptions::default(), &quiet).unwrap();
    assert_close(
        lim_h.observed.unwrap(),
        lim_r.observed.unwrap(),
        1e-10,
        1e-10,
        "HS3 vs ROOT CLs obs",
    );
    for q in 0..5 {
        assert_close(
            lim_h.expected[q],
            lim_r.expected[q],
            1e-10,
            1e-10,
            &format!("HS3 vs ROOT CLs exp[{q}]"),
        );
    }
}

#[test]
fn compile_declarative_toml_advanced_pdfs_funcs_and_constraints() {
    // Covers: SumExp, Laurent, Dijet, Bernstein(squared=true), Exponential(negate=true),
    // ParametricShapeBinPdf unwrapped into BinnedParametric, AsymPow, LinearVar, Product,
    // Addition, bifurcated Gaussian constraint, and Poisson auxiliary constraint!
    let toml_src = r#"
[workspace]
name = "w_decl"

[[observable]]
name = "mjj"
edges = [1000.0, 1300.0, 1700.0, 2200.0, 3000.0]

[[parameter]]
name = "r"
initial = 1.0
bounds = [0.0, 10.0]
poi = true

[[parameter]]
name = "nbkg"
initial = 120.0
bounds = [1.0, 1000.0]

[[parameter]]
name = "p1"
initial = 5.0
bounds = [0.1, 20.0]

[[parameter]]
name = "p2"
initial = -4.5
bounds = [-15.0, -0.5]

[[parameter]]
name = "lam_pos"
initial = 0.002
bounds = [0.0001, 0.02]

[[parameter]]
name = "c_se1"
initial = 0.7
bounds = [0.01, 10.0]

[[parameter]]
name = "c_se2"
initial = 0.3
bounds = [0.01, 10.0]

[[parameter]]
name = "l_se1"
initial = -0.0015
bounds = [-0.01, -0.0001]

[[parameter]]
name = "l_se2"
initial = -0.0035
bounds = [-0.02, -0.0002]

[[parameter]]
name = "laur_c0"
initial = 1.0
bounds = [0.01, 10.0]

[[parameter]]
name = "laur_c1"
initial = 0.2
bounds = [0.0, 10.0]

[[parameter]]
name = "bsq_c0"
initial = 1.0
bounds = [-5.0, 5.0]

[[parameter]]
name = "bsq_c1"
initial = 0.5
bounds = [-5.0, 5.0]

[[parameter]]
name = "sig_mean_base"
initial = 1600.0
const = true

[[parameter]]
name = "jes"
initial = 0.0
bounds = [-5.0, 5.0]
constraint = { kind = "bifur_gauss", mean = 0.0, sigma_down = 0.8, sigma_up = 1.2 }

[[parameter]]
name = "jec_slope"
initial = 20.0
const = true

[[parameter]]
name = "sig_width"
initial = 80.0
const = true

[[parameter]]
name = "lumi_asym"
initial = 0.0
bounds = [-5.0, 5.0]
constraint = { kind = "gauss", mean = 0.0, sigma = 1.0 }

[[parameter]]
name = "cr_rate"
initial = 25.0
bounds = [1.0, 200.0]
constraint = { kind = "poisson", n = 25.0 }

[[category]]
name = "bkg_idx"
states = ["dijet", "exp_neg", "sumexp", "laurent", "bern_sq"]
index = 0

[[function]]
name = "sig_mean"
kind = "linear"
var = "jes"
slope = "jec_slope"
offset = "sig_mean_base"

[[function]]
name = "lumi_scale"
kind = "asym_pow"
kappa_low = 0.90
kappa_high = 1.12
theta = "lumi_asym"

[[function]]
name = "nsig_raw"
kind = "product"
factors = [30.0, "r", "lumi_scale"]

[[function]]
name = "nbkg_total"
kind = "addition"
terms = ["nbkg", "cr_rate"]

[[pdf]]
name = "sig_gaus"
kind = "gaussian"
x = "mjj"
mean = "sig_mean"
sigma = "sig_width"

[[pdf]]
name = "bkg_dijet"
kind = "dijet"
x = "mjj"
sqrt_s = 13000.0
params = ["p1", "p2"]

[[pdf]]
name = "bkg_dijet_binned"
kind = "parametric_shape_bin"
pdf = "bkg_dijet"
observable = "mjj"
edges = [1000.0, 1300.0, 1700.0, 2200.0, 3000.0]

[[pdf]]
name = "bkg_exp_neg"
kind = "exponential"
x = "mjj"
lambda = "lam_pos"
negate = true

[[pdf]]
name = "bkg_sumexp"
kind = "sum_exp"
x = "mjj"
terms = [{ coeff = "c_se1", lambda = "l_se1" }, { coeff = "c_se2", lambda = "l_se2" }]

[[pdf]]
name = "bkg_laurent"
kind = "laurent"
x = "mjj"
terms = [{ coeff = "laur_c0", power = 4.0 }, { coeff = "laur_c1", power = 3.0 }]

[[pdf]]
name = "bkg_bern_sq"
kind = "bernstein"
x = "mjj"
coeffs = ["bsq_c0", "bsq_c1"]
squared = true

[[pdf]]
name = "bkg_multi"
kind = "multi_pdf"
cat = "bkg_idx"
pdfs = ["bkg_dijet_binned", "bkg_exp_neg", "bkg_sumexp", "bkg_laurent", "bkg_bern_sq"]
correction = 0.5

[[pdf]]
name = "ch_pdf"
kind = "add"
pdfs = ["sig_gaus", "bkg_multi"]
coeffs = ["nsig_raw", "nbkg_total"]
extended = true

[[data_hist]]
name = "data_obs"
observables = ["mjj"]
edges = [1000.0, 1300.0, 1700.0, 2200.0, 3000.0]
counts = [70.0, 48.0, 22.0, 8.0]

[model]
pdf = "ch_pdf"
data = "data_obs"
"#;

    let graph = parse_declarative_toml(toml_src, None).unwrap();
    let cw = compile_workspace(&graph, &CompileOptions::default()).unwrap();

    // Channel 0 is BinnedParametric (ParametricShapeBinPdf unwrapped!); Poisson constraint
    // lives in `count_constraints` rather than as a pseudo-channel (`WS-18`).
    assert_eq!(cw.model.channels.len(), 1);
    assert_eq!(cw.model.count_constraints.len(), 1);
    assert!(matches!(
        cw.model.channels[0],
        ParametricChannel::BinnedParametric { .. }
    ));
    assert_eq!(cw.discrete_slots.len(), 1);
    assert_eq!(cw.discrete_slots[0].candidates.len(), 5);
    assert_eq!(cw.model.constraints.len(), 2); // bifur_gauss on jes + gauss on lumi_asym

    // Verify bifurcated Gaussian widths on jes.
    let jes_idx = cw.model.index("jes").unwrap();
    let jes_c = cw
        .model
        .constraints
        .iter()
        .find(|c| c.index == jes_idx)
        .expect("jes bifur_gauss constraint");
    assert_close(jes_c.sigma_down, 0.8, 1e-12, 1e-12, "jes sigma_down");
    assert_close(jes_c.sigma_up, 1.2, 1e-12, 1e-12, "jes sigma_up");

    // Audit analytic gradients across ALL 5 MultiPdf candidates (Dijet, neg-Exp, SumExp, Laurent, squared Bernstein)!
    for k in 0..5 {
        let mk = cw.with_discrete_indices(&[k]).unwrap();
        let mut pt = mk.initial.clone();
        pt[mk.index("jes").unwrap()] = -0.3;
        pt[mk.index("lumi_asym").unwrap()] = 0.25;
        audit_gradient(&format!("declarative TOML candidate {k}"), &mk, &pt);
    }

    // Fit candidate 0 (Dijet + Gaussian with AsymPow + LinearVar + bifur_gauss + Poisson constraint).
    let fit = fit_parametric(&cw.model, &[], None, &quiet).unwrap();
    assert!(
        fit.converged,
        "declarative TOML fit failed: {}",
        fit.message
    );
}

// =============================================================================
// 5. Parametric & Hybrid CMS Combine Datacards (`compile_parametric_datacard`)
// =============================================================================

#[test]
fn compile_parametric_and_hybrid_combine_datacards() {
    let ws_abs = fixture_path("hgg_multipdf_ws.root");
    let ws_str = ws_abs.to_str().unwrap();
    let tmp_dir = std::env::temp_dir().join(format!(
        "hep_combine_wave3_compile_test_{}",
        std::process::id()
    ));
    std::fs::create_dir_all(&tmp_dir).unwrap();

    // --- 5A. Pure parametric CMS Combine datacard referencing binary hgg_multipdf_ws.root ---
    let param_card_path = tmp_dir.join("hgg_param.txt");
    let param_card = format!(
        "\
imax 1
jmax 1
kmax *
---------------
shapes data_obs ch1 {ws_str} w:data_unw
shapes sig      ch1 {ws_str} w:sig_dcb
shapes bkg      ch1 {ws_str} w:bkg_multipdf
---------------
bin          ch1
observation  -1
---------------
bin          ch1   ch1
process      sig   bkg
process      0     1
rate         10.0  10.0
---------------
lumi         lnN   1.05       -
asym_sys     lnN   0.92/1.10  -
bkg_scale    rateParam ch1 bkg 1.0 [0.05,50.0]
sig_sigma    param 1.5 0.1
pdf_index    discrete
"
    );
    std::fs::write(&param_card_path, &param_card).unwrap();

    let cw_param =
        compile_parametric_datacard(&param_card_path, "125", &CompileOptions::default(), &quiet)
            .unwrap();
    assert_eq!(cw_param.model.channels.len(), 1);
    assert!(cw_param.has_multipdf());
    assert_eq!(cw_param.discrete_slots.len(), 1);
    assert_eq!(cw_param.discrete_slots[0].index_name, "pdf_index");
    assert_eq!(cw_param.discrete_slots[0].candidates.len(), 4);
    assert_eq!(cw_param.model.primary_poi_name().unwrap(), "r");
    // 3 Gaussian constraints: lumi (lnN), asym_sys (lnN), sig_sigma (param)!
    assert_eq!(cw_param.model.constraints.len(), 3);

    // Also verify `load_and_compile` routes `.txt` datacards identically!
    let cw_auto =
        load_and_compile(&param_card_path, None, &CompileOptions::default(), &quiet).unwrap();
    assert_close(
        cw_auto.model.nll(&cw_auto.model.initial),
        cw_param.model.nll(&cw_param.model.initial),
        1e-12,
        1e-12,
        "load_and_compile vs compile_parametric_datacard NLL",
    );

    // Analytic gradient audit on parametric datacard (fixing unused signal shape vars).
    let mut probe = cw_param.model.initial.clone();
    probe[cw_param.model.index("r").unwrap()] = 0.35;
    probe[cw_param.model.index("lumi").unwrap()] = 0.2;
    probe[cw_param.model.index("asym_sys").unwrap()] = -0.25;
    audit_gradient("parametric datacard", &cw_param.model, &probe);

    let shape_fixed = vec![
        ("MH".to_string(), 125.0),
        ("sig_a1".to_string(), 1.8),
        ("sig_n1".to_string(), 3.5),
        ("sig_a2".to_string(), 2.1),
        ("sig_n2".to_string(), 4.5),
    ];
    let fit_p = fit_parametric(&cw_param.model, &shape_fixed, None, &quiet).unwrap();
    assert!(
        fit_p.converged,
        "parametric datacard fit failed: {}",
        fit_p.message
    );
    let (_, r_err_param_only) = fit_val(&fit_p, "r");

    // --- 5B. Hybrid datacard: unbinned ch_param + counting ch_count sharing `r` and `lumi`! ---
    let hybrid_card_path = tmp_dir.join("hgg_hybrid.txt");
    let hybrid_card = format!(
        "\
imax 2
jmax 1
kmax *
---------------
shapes data_obs ch_param {ws_str} w:data_unw
shapes sig      ch_param {ws_str} w:sig_dcb
shapes bkg      ch_param {ws_str} w:bkg_multipdf
shapes *        ch_count FAKE
---------------
bin          ch_param  ch_count
observation  -1        16
---------------
bin          ch_param  ch_param  ch_count  ch_count
process      sig       bkg       sig       bkg
process      0         1         0         1
rate         10.0      10.0      12.0      12.0
---------------
lumi         lnN   1.05       -     1.05      1.05
asym_sys     lnN   0.92/1.10  -     -         -
bkg_scale    rateParam ch_param bkg 1.0 [0.05,50.0]
sig_sigma    param 1.5 0.1
pdf_index    discrete
"
    );
    std::fs::write(&hybrid_card_path, &hybrid_card).unwrap();

    let cw_hyb =
        compile_parametric_datacard(&hybrid_card_path, "125", &CompileOptions::default(), &quiet)
            .unwrap();
    assert_eq!(cw_hyb.model.channels.len(), 2);
    assert!(matches!(
        cw_hyb.model.channels[0],
        ParametricChannel::Unbinned { .. }
    ));
    assert!(matches!(
        cw_hyb.model.channels[1],
        ParametricChannel::BinnedTemplate { .. }
    ));
    assert_eq!(cw_hyb.discrete_slots.len(), 1);
    // Shared `lumi` must NOT be double-counted!
    let lumi_idx = cw_hyb.model.index("lumi").unwrap();
    let lumi_constr_count = cw_hyb
        .model
        .constraints
        .iter()
        .filter(|c| c.index == lumi_idx)
        .count();
    assert_eq!(
        lumi_constr_count, 1,
        "shared lumi constraint double-counted!"
    );

    let mut probe_h = cw_hyb.model.initial.clone();
    probe_h[cw_hyb.model.index("r").unwrap()] = 0.4;
    probe_h[lumi_idx] = 0.25;
    probe_h[cw_hyb.model.index("asym_sys").unwrap()] = 0.3;
    audit_gradient("hybrid datacard", &cw_hyb.model, &probe_h);

    let fit_h = fit_parametric(&cw_hyb.model, &shape_fixed, None, &quiet).unwrap();
    assert!(
        fit_h.converged,
        "hybrid datacard fit failed: {}",
        fit_h.message
    );
    let (_, r_err_hybrid) = fit_val(&fit_h, "r");
    assert!(
        r_err_hybrid < r_err_param_only,
        "hybrid combination should tighten sigma_r ({r_err_hybrid} vs {r_err_param_only})"
    );

    // --- 5C. `<pdf>_norm` multiplication convention on a declarative TOML workspace ---
    let norm_ws_path = tmp_dir.join("norm_ws.toml");
    let norm_ws = r#"
[workspace]
name = "w"

[[observable]]
name = "x"
min = 100.0
max = 180.0

[[parameter]]
name = "sig_m"
initial = 125.0
const = true

[[parameter]]
name = "sig_s"
initial = 2.0
const = true

[[parameter]]
name = "lam"
initial = -0.025
bounds = [-0.2, -0.001]

[[parameter]]
name = "bkg_pdf_norm"
initial = 20.0
bounds = [0.1, 500.0]

[[pdf]]
name = "sig_pdf"
kind = "gaussian"
x = "x"
mean = "sig_m"
sigma = "sig_s"

[[pdf]]
name = "bkg_pdf"
kind = "exponential"
x = "x"
lambda = "lam"

[[dataset]]
name = "data_obs"
observables = ["x"]
rows = [[105.0], [112.0], [120.0], [124.5], [125.2], [126.0], [134.0], [145.0], [158.0], [171.0]]
"#;
    std::fs::write(&norm_ws_path, norm_ws).unwrap();

    let norm_card_path = tmp_dir.join("norm_card.txt");
    let norm_card = format!(
        "\
imax 1
jmax 1
kmax *
---------------
shapes data_obs ch1 {} data_obs
shapes sig      ch1 {} sig_pdf
shapes bkg      ch1 {} bkg_pdf
---------------
bin          ch1
observation  -1
---------------
bin          ch1   ch1
process      sig   bkg
process      0     1
rate         5.0   1.0
---------------
lumi         lnN   1.04  -
",
        norm_ws_path.display(),
        norm_ws_path.display(),
        norm_ws_path.display(),
    );
    std::fs::write(&norm_card_path, norm_card).unwrap();

    let cw_norm =
        compile_parametric_datacard(&norm_card_path, "125", &CompileOptions::default(), &quiet)
            .unwrap();
    // Verify `bkg_pdf_norm` was multiplied into bkg yield automatically (`1.0 * bkg_pdf_norm = 20.0`).
    let yields = cw_norm
        .model
        .channel_expected_yields(0, &cw_norm.model.initial)
        .unwrap();
    assert_close(yields[0].1, 5.0, 1e-12, 1e-12, "sig yield (r=1)");
    assert_close(
        yields[1].1,
        20.0,
        1e-12,
        1e-12,
        "bkg yield (1 * bkg_pdf_norm)",
    );
    audit_gradient(
        "datacard <pdf>_norm",
        &cw_norm.model,
        &cw_norm.model.initial,
    );

    let fit_norm = fit_parametric(&cw_norm.model, &[], None, &quiet).unwrap();
    assert!(fit_norm.converged);

    let _ = std::fs::remove_dir_all(&tmp_dir);
}

// =============================================================================
// 6. Error Handling: Unsupported C++ Classes & Cyclic Formula / PDF References
// =============================================================================

#[test]
fn unsupported_custom_cpp_pdf_and_func_fail_fast_with_class_name() {
    // 1. RooNovosibirsk inside hgg_multipdf_ws.root is now natively supported (Wave 4).
    let ws = read_rooworkspace(&fixture_path("hgg_multipdf_ws.root"), Some("w")).unwrap();
    let compiled_novo = compile_workspace(
        &ws,
        &CompileOptions {
            pdf_name: Some("pdf_novo".into()),
            data_name: Some("data_unw".into()),
            ..CompileOptions::default()
        },
    )
    .expect("RooNovosibirsk should compile natively in Wave 4");
    assert_eq!(compiled_novo.model.channels.len(), 1);

    // 1b. Synthetic Unsupported custom C++ PDF fails cleanly naming its C++ class.
    let mut g_pdf = make_minimal_graph();
    g_pdf.pdfs.insert(
        "sig".into(),
        RooPdfDef::Unsupported {
            class_name: "MyCustomExoticPdf".into(),
            servers: vec!["x".into(), "mu".into()],
        },
    );
    let err_pdf = compile_workspace(&g_pdf, &CompileOptions::default()).unwrap_err();
    assert!(
        err_pdf.contains("MyCustomExoticPdf") && err_pdf.contains("sig"),
        "expected error naming sig & MyCustomExoticPdf, got: {err_pdf}"
    );

    // 2. Unsupported custom RooAbsReal function fails cleanly naming its C++ class.
    let mut g = make_minimal_graph();
    g.functions.insert(
        "bad_fn".into(),
        RooFuncDef::Unsupported {
            class_name: "MyCustomSplineFunc".into(),
            servers: vec!["mu".into()],
        },
    );
    g.pdfs.insert(
        "sig".into(),
        RooPdfDef::Gaussian {
            x: "x".into(),
            mean: "bad_fn".into(),
            sigma: "sigma".into(),
        },
    );
    let err_fn = compile_workspace(&g, &CompileOptions::default()).unwrap_err();
    assert!(
        err_fn.contains("MyCustomSplineFunc") && err_fn.contains("bad_fn"),
        "expected error naming bad_fn & MyCustomSplineFunc, got: {err_fn}"
    );
}

#[test]
fn cyclic_formula_and_pdf_references_return_error_without_stack_overflow() {
    // 1. Cyclic RooFormulaVar: f_a -> f_b -> f_a.
    let mut g = make_minimal_graph();
    g.functions.insert(
        "f_a".into(),
        RooFuncDef::Formula {
            expression: "@0 + 1.0".into(),
            dependents: vec!["f_b".into()],
        },
    );
    g.functions.insert(
        "f_b".into(),
        RooFuncDef::Formula {
            expression: "2.0 * @0".into(),
            dependents: vec!["f_a".into()],
        },
    );
    g.formulas.insert(
        "f_a".into(),
        RooFormulaDef {
            name: "f_a".into(),
            expression: "@0 + 1.0".into(),
            dependents: vec!["f_b".into()],
        },
    );
    g.pdfs.insert(
        "sig".into(),
        RooPdfDef::Gaussian {
            x: "x".into(),
            mean: "f_a".into(),
            sigma: "sigma".into(),
        },
    );
    let err_cyc = compile_workspace(&g, &CompileOptions::default()).unwrap_err();
    assert!(
        err_cyc.to_ascii_lowercase().contains("cyclic"),
        "expected cyclic error, got: {err_cyc}"
    );

    // 2. Cyclic RooAddPdf: p_a -> p_b -> p_a.
    let mut g2 = make_minimal_graph();
    g2.pdfs.insert(
        "p_a".into(),
        RooPdfDef::ExtendPdf {
            pdf: "p_b".into(),
            norm: "mu".into(),
            range_name: None,
        },
    );
    g2.pdfs.insert(
        "p_b".into(),
        RooPdfDef::ExtendPdf {
            pdf: "p_a".into(),
            norm: "mu".into(),
            range_name: None,
        },
    );
    let err_pdf_cyc = compile_workspace(
        &g2,
        &CompileOptions {
            pdf_name: Some("p_a".into()),
            ..CompileOptions::default()
        },
    )
    .unwrap_err();
    assert!(
        err_pdf_cyc.to_ascii_lowercase().contains("cyclic"),
        "expected cyclic PDF error, got: {err_pdf_cyc}"
    );

    // 3. Missing snapshot returns informative error.
    let err_snap = compile_workspace(
        &make_minimal_graph(),
        &CompileOptions {
            apply_snapshot: Some("no_such_snap".into()),
            ..CompileOptions::default()
        },
    )
    .unwrap_err();
    assert!(
        err_snap.contains("no_such_snap"),
        "expected missing snapshot error, got: {err_snap}"
    );
}

fn make_minimal_graph() -> RooWorkspaceGraph {
    let mut variables = BTreeMap::new();
    variables.insert(
        "x".into(),
        RooVarDef {
            name: "x".into(),
            title: "x".into(),
            value: 125.0,
            min: 100.0,
            max: 150.0,
            error: 0.0,
            constant: false,
            bins: Some(RooBinning::Uniform {
                nbins: 10,
                lo: 100.0,
                hi: 150.0,
            }),
        },
    );
    variables.insert(
        "mu".into(),
        RooVarDef {
            name: "mu".into(),
            title: "mu".into(),
            value: 125.0,
            min: 110.0,
            max: 140.0,
            error: 0.0,
            constant: false,
            bins: None,
        },
    );
    variables.insert(
        "sigma".into(),
        RooVarDef {
            name: "sigma".into(),
            title: "sigma".into(),
            value: 2.0,
            min: 0.5,
            max: 10.0,
            error: 0.0,
            constant: false,
            bins: None,
        },
    );

    let mut pdfs = BTreeMap::new();
    pdfs.insert(
        "sig".into(),
        RooPdfDef::Gaussian {
            x: "x".into(),
            mean: "mu".into(),
            sigma: "sigma".into(),
        },
    );

    let mut datasets = BTreeMap::new();
    datasets.insert(
        "data_obs".into(),
        RooDataSetDef {
            name: "data_obs".into(),
            observables: vec!["x".into()],
            columns: vec![vec![123.5, 124.8, 125.3, 126.1]],
            cat_columns: Vec::new(),
            weights: None,
            sum_weights: 4.0,
            num_entries: 4,
        },
    );

    RooWorkspaceGraph {
        name: "w_min".into(),
        title: "minimal".into(),
        variables,
        categories: BTreeMap::new(),
        formulas: BTreeMap::new(),
        pdfs,
        functions: BTreeMap::new(),
        datasets,
        data_hists: BTreeMap::new(),
        model_configs: vec![RooModelConfigDef {
            name: "ModelConfig".into(),
            pdf: Some("sig".into()),
            observables: vec!["x".into()],
            pois: vec!["mu".into()],
            nuisances: Vec::new(),
            global_observables: Vec::new(),
        }],
        snapshots: BTreeMap::new(),
        snapshot_categories: BTreeMap::new(),
        named_sets: BTreeMap::new(),
        discrete_params: Vec::new(),
    }
}

#[test]
fn compile_binned_datahist_unwraps_parametric_shape_bin_pdf() {
    let mut g = make_minimal_graph();
    g.datasets.clear();
    g.data_hists.insert(
        "data_obs".into(),
        RooDataHistDef {
            name: "data_obs".into(),
            observables: vec!["x".into()],
            bin_edges: vec![vec![100.0, 115.0, 125.0, 135.0, 150.0]],
            weights: vec![1.0, 18.0, 21.0, 2.0],
            sumw2: vec![1.0, 18.0, 21.0, 2.0],
            sum_entries: 42.0,
        },
    );
    g.pdfs.insert(
        "sig_binned".into(),
        RooPdfDef::ParametricShapeBinPdf {
            pdf: "sig".into(),
            observable: "x".into(),
            bin_edges: vec![100.0, 115.0, 125.0, 135.0, 150.0],
        },
    );
    g.model_configs[0].pdf = Some("sig_binned".into());

    let cw = compile_workspace(&g, &CompileOptions::default()).unwrap();
    match &cw.model.channels[0] {
        ParametricChannel::BinnedParametric {
            bin_edges,
            components,
            ..
        } => {
            assert_eq!(bin_edges, &vec![100.0, 115.0, 125.0, 135.0, 150.0]);
            assert!(
                matches!(components[0].pdf, hep_combine::pdfs::Pdf::Gaussian(_)),
                "expected ParametricShapeBinPdf to unwrap to Gaussian inside BinnedParametric"
            );
        }
        other => panic!("expected BinnedParametric, got {other:?}"),
    }
    audit_gradient(
        "unwrapped ParametricShapeBinPdf",
        &cw.model,
        &cw.model.initial,
    );
}
