//! End-to-end verification and live ROOT 6.30 / CMS Combine v10.3.1 oracle suite for
//! `v1.1.0` CMS Public `RooWorkspace` C++ Class Coverage (`EXT-07`).
//!
//! 100% offline and hermetic (no Docker required at test time; real ROOT 6.30.07 /
//! `text2workspace.py` binary workspaces are embedded as base64 fixtures at the bottom).
//!
//! Covers:
//! 1. Leaf PDFs: `RooBifurGauss`, `RooUniform`, `RooGamma`, `RooPoisson`, `ParametricHistPdf`
//!    (exact normalization = 1.0, analytic vs FD gradient `< 1e-7`, `features_at` & Asimov closure).
//! 2. `RooSpline1D` (`CSPLINE`, `LINEAR`, `AKIMA`, `PCHIP`): binary ROOT decoding, exact value
//!    parity vs live ROOT 6.30, analytic derivative vs FD `< 1e-6`, inside `RooProduct`/`RooAddition`.
//! 3. `RooParametricHist`: per-bin parameter derivatives, normalization, transfer-factor CR/SR fits,
//!    vertical morphs (`_hasMorphs = true`), and real ROOT 6.30 decoding + compilation.
//! 4. Binned `autoMCStats` family (`CMSHistFunc`, `CMSHistFuncWrapper`, `CMSHistErrorPropagator`,
//!    `RooRealSumPdf`): real `text2workspace.py` binary decoding (0 `Unsupported` nodes), exact NLL
//!    parity and exact best-fit `r`/`lumi`/`jes` + all 9 BB-lite/Poisson/Gaussian MC-stat pulls vs
//!    live Combine v10.3.1 / Minuit2, plus `LogQuadLinear`, `rebin_`, and `CMSHistFuncWrapper` tests.
//! 5. `RooPoisson` (counting channel + constraint + multi-event PDF), `RooHistFunc` (variable-width
//!    bins inside `RooRealSumPdf` + scalar), `RooBifurGauss` (observable + signed constraint),
//!    `RooUniform` (observable + flat prior), `RooGamma` (observable + Patterns 1/2/3 constraints).
//! 6. `EXT-06` checked-count allocation rejection tests across all newly decoded arrays in `graph.rs`.

#![allow(clippy::excessive_precision, clippy::approx_constant)]

mod common;
use common::assert_close;

use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};

use hep_combine::parametric::{
    fit_parametric, generate_asimov_parametric_at, ParamComponent, ParametricChannel,
    ParametricModel, UnbinnedDataset,
};
use hep_combine::pdfs::{
    BifurGauss, Gamma, ParamRef, ParametricHistPdf, Pdf, Poisson, Spline1DCurve, Uniform,
};
use hep_combine::quiet;
use hep_combine::workspace::compile::{compile_workspace, CompileOptions};
use hep_combine::workspace::declarative::{
    export_hs3_json, summarize_workspace, validate_workspace,
};
use hep_combine::workspace::graph::{
    extract_workspace_objects, RooBinning, RooDataHistDef, RooDataSetDef, RooFuncDef,
    RooModelConfigDef, RooPdfDef, RooVarDef, RooWorkspaceGraph, MAX_BINNING_BINS, MAX_MORPH_PARAMS,
    MAX_SPLINE_KNOTS,
};
use hep_combine::workspace::read_rooworkspace;
use hep_combine::workspace::streamer::{Infos, Object, Reader, Value};

static TMP_COUNTER: AtomicUsize = AtomicUsize::new(0);

/// Pure-Rust base64 decoder (ignores ASCII whitespace) for embedded hermetic ROOT fixtures.
fn decode_b64(input: &str) -> Vec<u8> {
    fn val(b: u8) -> Option<u8> {
        match b {
            b'A'..=b'Z' => Some(b - b'A'),
            b'a'..=b'z' => Some(b - b'a' + 26),
            b'0'..=b'9' => Some(b - b'0' + 52),
            b'+' => Some(62),
            b'/' => Some(63),
            _ => None,
        }
    }
    let clean: Vec<u8> = input.bytes().filter(|b| !b.is_ascii_whitespace()).collect();
    let mut out = Vec::with_capacity(clean.len() * 3 / 4);
    for chunk in clean.chunks(4) {
        if chunk.len() < 2 {
            break;
        }
        let a = val(chunk[0]).expect("valid base64 byte 0") as u32;
        let b = val(chunk[1]).expect("valid base64 byte 1") as u32;
        out.push(((a << 2) | (b >> 4)) as u8);
        if chunk.len() > 2 && chunk[2] != b'=' {
            let c = val(chunk[2]).expect("valid base64 byte 2") as u32;
            out.push((((b & 0xF) << 4) | (c >> 2)) as u8);
            if chunk.len() > 3 && chunk[3] != b'=' {
                let d = val(chunk[3]).expect("valid base64 byte 3") as u32;
                out.push((((c & 0x3) << 6) | d) as u8);
            }
        }
    }
    out
}

fn load_embedded_workspace(tag: &str, b64: &str, ws_name: Option<&str>) -> RooWorkspaceGraph {
    let bytes = decode_b64(b64);
    let n = TMP_COUNTER.fetch_add(1, Ordering::Relaxed);
    let path: PathBuf = std::env::temp_dir().join(format!(
        "hep_combine_v110_{tag}_{}_{n}.root",
        std::process::id()
    ));
    std::fs::write(&path, &bytes).expect("write temp root fixture");
    let res = read_rooworkspace(&path, ws_name);
    let _ = std::fs::remove_file(&path);
    res.expect("decode embedded ROOT workspace")
}

/// Audit exact analytic gradient of `model.nll_and_grad` against central finite differences.
fn audit_model_gradient(label: &str, model: &ParametricModel, params: &[f64], tol: f64) {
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
            tol,
            tol,
            &format!("{label} grad[{}='{}']", j, model.names[j]),
        );
    }
}

/// Audit normalized PDF integral == 1.0 and analytic vs FD gradient of `eval_norm_and_grad` `< tol`.
fn audit_leaf_pdf(
    label: &str,
    pdf: &Pdf,
    domain: &[(f64, f64)],
    xs_eval: &[Vec<f64>],
    params: &[f64],
    tol: f64,
) {
    // 1. Check normalization integral of eval_norm over domain via Simpson / midpoint check
    //    AND direct eval_unnorm / integral == eval_norm consistency.
    let mut grad_z = vec![0.0; params.len()];
    let z = pdf.integral_and_grad(domain, params, &mut grad_z).unwrap();
    assert!(z.is_finite() && z > 0.0, "{label}: invalid integral {z}");

    // Check integral_and_grad derivatives vs FD
    for j in 0..params.len() {
        let h = 1e-6 * params[j].abs().max(1e-2);
        let mut p_hi = params.to_vec();
        let mut p_lo = params.to_vec();
        p_hi[j] += h;
        p_lo[j] -= h;
        let mut gtmp = vec![0.0; params.len()];
        let z_hi = pdf.integral_and_grad(domain, &p_hi, &mut gtmp).unwrap();
        let z_lo = pdf.integral_and_grad(domain, &p_lo, &mut gtmp).unwrap();
        let fd = (z_hi - z_lo) / (2.0 * h);
        assert_close(grad_z[j], fd, tol, tol, &format!("{label} dZ/dp[{j}]"));
    }

    // 2. Numeric quadrature check that int_domain eval_norm(x) dx == 1.0 (for 1D continuous PDFs).
    if domain.len() == 1 && !matches!(pdf, Pdf::Poisson(p) if !p.no_rounding) {
        let (lo, hi) = domain[0];
        let n_pts = 4000usize;
        let dx = (hi - lo) / (n_pts as f64);
        let mut num_int = 0.0;
        let mut gbuf = vec![0.0; params.len()];
        for i in 0..n_pts {
            let x = lo + (i as f64 + 0.5) * dx;
            gbuf.fill(0.0);
            num_int += pdf
                .eval_norm_and_grad(&[x], domain, params, &mut gbuf)
                .unwrap()
                * dx;
        }
        assert_close(
            num_int,
            1.0,
            2e-4,
            0.0,
            &format!("{label} numeric norm == 1.0"),
        );
    }

    // 3. Pointwise eval_norm_and_grad analytic vs FD gradient (< tol).
    for x in xs_eval {
        let mut g = vec![0.0; params.len()];
        let p0 = pdf.eval_norm_and_grad(x, domain, params, &mut g).unwrap();
        assert!(p0.is_finite() && p0 >= 0.0, "{label} at {x:?}: p0={p0}");
        for j in 0..params.len() {
            let h = 1e-6 * params[j].abs().max(1e-2);
            let mut p_hi = params.to_vec();
            let mut p_lo = params.to_vec();
            p_hi[j] += h;
            p_lo[j] -= h;
            let mut gtmp = vec![0.0; params.len()];
            let v_hi = pdf.eval_norm_and_grad(x, domain, &p_hi, &mut gtmp).unwrap();
            let v_lo = pdf.eval_norm_and_grad(x, domain, &p_lo, &mut gtmp).unwrap();
            let fd = (v_hi - v_lo) / (2.0 * h);
            assert_close(g[j], fd, tol, tol, &format!("{label} dp/dp[{j}] at {x:?}"));
        }
    }
}

fn empty_graph(name: &str) -> RooWorkspaceGraph {
    RooWorkspaceGraph {
        name: name.to_string(),
        title: String::new(),
        variables: BTreeMap::new(),
        categories: BTreeMap::new(),
        formulas: BTreeMap::new(),
        pdfs: BTreeMap::new(),
        functions: BTreeMap::new(),
        datasets: BTreeMap::new(),
        data_hists: BTreeMap::new(),
        model_configs: Vec::new(),
        snapshots: BTreeMap::new(),
        snapshot_categories: BTreeMap::new(),
        named_sets: BTreeMap::new(),
        discrete_params: Vec::new(),
    }
}

fn make_var(name: &str, value: f64, min: f64, max: f64, constant: bool) -> RooVarDef {
    RooVarDef {
        name: name.to_string(),
        title: String::new(),
        value,
        min,
        max,
        error: 0.0,
        constant,
        bins: None,
    }
}

// =============================================================================
// 1. Leaf PDFs: Exact Normalization (= 1.0), Analytic vs FD Gradients (< 1e-7),
//    and Asimov Quadrature Closure
// =============================================================================

#[test]
fn leaf_pdfs_bifurgauss_uniform_gamma_poisson_paramhist_norm_grad_and_asimov() {
    // --- RooBifurGauss ---
    let bg = Pdf::BifurGauss(BifurGauss {
        obs_idx: 0,
        mean: ParamRef::Param(0),
        sigma_l: ParamRef::Param(1),
        sigma_r: ParamRef::Param(2),
    });
    audit_leaf_pdf(
        "BifurGauss",
        &bg,
        &[(0.0, 20.0)],
        &[vec![6.0], vec![9.2], vec![11.5], vec![15.0]],
        &[10.0, 1.4, 2.8],
        1e-7,
    );
    // Exact normalization over domain via integral_and_grad:
    let mut g_tmp = vec![0.0; 3];
    let z_bg = bg
        .integral_and_grad(&[(0.0, 20.0)], &[10.0, 1.4, 2.8], &mut g_tmp)
        .unwrap();
    let mut g_ev = vec![0.0; 3];
    let u_bg = bg.eval_unnorm_and_grad(&[8.5], &[10.0, 1.4, 2.8], &mut g_ev);
    g_ev.fill(0.0);
    let n_bg = bg
        .eval_norm_and_grad(&[8.5], &[(0.0, 20.0)], &[10.0, 1.4, 2.8], &mut g_ev)
        .unwrap();
    assert_close(n_bg, u_bg / z_bg, 1e-12, 1e-12, "BifurGauss norm identity");

    // Asimov closure for BifurGauss:
    {
        let mut m = ParametricModel::new();
        let p_n = m.add_poi("n_sig", 100.0, (1.0, 500.0)).unwrap();
        let p_mu = m.add_param("mu", 10.0, (2.0, 18.0)).unwrap();
        let p_sl = m.add_param("sl", 1.2, (0.2, 5.0)).unwrap();
        let p_sr = m.add_param("sr", 2.6, (0.2, 5.0)).unwrap();
        let dummy = UnbinnedDataset::from_columns(vec!["x".into()], vec![vec![10.0]]).unwrap();
        m.add_channel(ParametricChannel::Unbinned {
            name: "ch_bg".into(),
            observables: vec!["x".into()],
            domain: vec![(0.0, 20.0)],
            components: vec![ParamComponent {
                name: "bg".into(),
                pdf: Pdf::BifurGauss(BifurGauss {
                    obs_idx: 0,
                    mean: ParamRef::Param(p_mu),
                    sigma_l: ParamRef::Param(p_sl),
                    sigma_r: ParamRef::Param(p_sr),
                }),
                yield_ref: ParamRef::Param(p_n),
                is_signal: true,
            }],
            data: dummy,
            masked: false,
            extended: true,
        })
        .unwrap();
        let truth = vec![100.0, 10.0, 1.2, 2.6];
        let asimov = generate_asimov_parametric_at(&m, &truth).unwrap();
        let start = vec![120.0, 9.2, 1.6, 2.0];
        let fit = fit_parametric(&asimov, &[], Some(&start), &quiet).unwrap();
        assert!(fit.converged, "BifurGauss Asimov fit did not converge");
        for (i, &t) in truth.iter().enumerate() {
            assert_close(
                fit.values[i],
                t,
                1e-4,
                1e-4,
                &format!("BifurGauss Asimov closure param[{i}]"),
            );
        }
    }

    // --- RooUniform (1D and 2D) ---
    let uni1 = Pdf::Uniform(Uniform::new_1d(0));
    audit_leaf_pdf(
        "Uniform1D",
        &uni1,
        &[(-3.0, 7.0)],
        &[vec![0.0], vec![4.5]],
        &[],
        1e-10,
    );
    let mut g0 = vec![];
    assert_close(
        uni1.eval_norm_and_grad(&[2.0], &[(-3.0, 7.0)], &[], &mut g0)
            .unwrap(),
        0.1,
        1e-12,
        1e-12,
        "Uniform1D density == 1/(hi-lo)",
    );
    let uni2 = Pdf::Uniform(Uniform {
        obs_indices: vec![0, 1],
    });
    assert_close(
        uni2.eval_norm_and_grad(&[1.0, 2.0], &[(0.0, 4.0), (0.0, 5.0)], &[], &mut g0)
            .unwrap(),
        0.05,
        1e-12,
        1e-12,
        "Uniform2D density == 1/area",
    );

    // --- RooGamma ---
    let gam = Pdf::Gamma(Gamma {
        obs_idx: 0,
        gamma: ParamRef::Param(0),
        beta: ParamRef::Param(1),
        mu: ParamRef::Param(2),
    });
    audit_leaf_pdf(
        "Gamma",
        &gam,
        &[(0.0, 25.0)],
        &[vec![2.5], vec![6.0], vec![12.0]],
        &[3.2, 1.8, 0.5],
        1e-7,
    );
    // Exact TMath::GammaDist check at x=6.0, gamma=3.0, beta=2.0, mu=1.0:
    // t = (6-1)/2 = 2.5 => (1/2) * 2.5^2 * exp(-2.5) / Gamma(3) = 0.5 * 6.25 * exp(-2.5) / 2.0
    let mut gg = vec![0.0; 3];
    let u_gam = gam.eval_unnorm_and_grad(&[6.0], &[3.0, 2.0, 1.0], &mut gg);
    let expected_gam = 0.5 * 2.5_f64.powi(2) * (-2.5_f64).exp() / 2.0;
    assert_close(
        u_gam,
        expected_gam,
        1e-12,
        1e-12,
        "Gamma matches TMath::GammaDist",
    );

    // Asimov closure for Gamma:
    {
        let mut m = ParametricModel::new();
        let p_n = m.add_poi("n", 80.0, (1.0, 400.0)).unwrap();
        let p_g = m.add_param("gamma", 3.5, (1.2, 10.0)).unwrap();
        let p_b = m.add_param("beta", 2.0, (0.3, 8.0)).unwrap();
        let dummy = UnbinnedDataset::from_columns(vec!["x".into()], vec![vec![5.0]]).unwrap();
        m.add_channel(ParametricChannel::Unbinned {
            name: "ch_gam".into(),
            observables: vec!["x".into()],
            domain: vec![(0.0, 30.0)],
            components: vec![ParamComponent {
                name: "gam".into(),
                pdf: Pdf::Gamma(Gamma {
                    obs_idx: 0,
                    gamma: ParamRef::Param(p_g),
                    beta: ParamRef::Param(p_b),
                    mu: ParamRef::Const(0.0),
                }),
                yield_ref: ParamRef::Param(p_n),
                is_signal: true,
            }],
            data: dummy,
            masked: false,
            extended: true,
        })
        .unwrap();
        let truth = vec![80.0, 3.5, 2.0];
        let asimov = generate_asimov_parametric_at(&m, &truth).unwrap();
        let start = vec![95.0, 2.8, 2.5];
        let fit = fit_parametric(&asimov, &[], Some(&start), &quiet).unwrap();
        assert!(fit.converged, "Gamma Asimov fit did not converge");
        for (i, &t) in truth.iter().enumerate() {
            assert_close(
                fit.values[i],
                t,
                1e-4,
                1e-4,
                &format!("Gamma Asimov closure param[{i}]"),
            );
        }
    }

    // --- RooPoisson (discrete and continuous no_rounding) ---
    let pois_disc = Pdf::Poisson(Poisson {
        obs_idx: 0,
        mean: ParamRef::Param(0),
        no_rounding: false,
        protect_negative: false,
    });
    audit_leaf_pdf(
        "PoissonDiscrete",
        &pois_disc,
        &[(0.0, 30.0)],
        &[vec![0.0], vec![3.0], vec![7.0], vec![12.0]],
        &[6.5],
        1e-7,
    );
    // Discrete sum over k=0..=30 equals 1.0 (matching RooPoisson::analyticalIntegral inclusive upper bound):
    let mut sum_p = 0.0;
    let mut gp = vec![0.0; 1];
    for k in 0..=30 {
        gp.fill(0.0);
        sum_p += pois_disc
            .eval_norm_and_grad(&[k as f64 + 0.5], &[(0.0, 30.0)], &[6.5], &mut gp)
            .unwrap();
    }
    assert_close(
        sum_p,
        1.0,
        1e-12,
        1e-12,
        "PoissonDiscrete sum over integer bins == 1.0",
    );

    let pois_cont = Pdf::Poisson(Poisson {
        obs_idx: 0,
        mean: ParamRef::Param(0),
        no_rounding: true,
        protect_negative: false,
    });
    audit_leaf_pdf(
        "PoissonNoRounding",
        &pois_cont,
        &[(0.0, 25.0)],
        &[vec![1.3], vec![5.7], vec![10.2]],
        &[6.5],
        1e-7,
    );

    // --- ParametricHistPdf ---
    let ph = Pdf::ParametricHist(ParametricHistPdf {
        obs_idx: 0,
        bin_edges: vec![0.0, 10.0, 30.0, 60.0],
        bin_yields: vec![ParamRef::Param(0), ParamRef::Param(1), ParamRef::Param(2)],
        min_bin_yield: 0.0,
    });
    audit_leaf_pdf(
        "ParametricHistPdf",
        &ph,
        &[(0.0, 60.0)],
        &[vec![5.0], vec![20.0], vec![45.0]],
        &[20.0, 15.0, 10.0],
        1e-7,
    );
}

// =============================================================================
// 2. Real ROOT 6.30 Binary Workspace: text2workspace.py autoMCStats
//    (CMSHistFunc + CMSHistFuncWrapper + CMSHistErrorPropagator + RooRealSumPdf
//     + RooPoisson + ProcessNormalization + AsymPow + SimpleGaussianConstraint)
// =============================================================================

#[test]
fn real_root_t2w_automcstats_decode_compile_nll_grad_and_hep_combine_parity() {
    let graph = load_embedded_workspace("t2w_nonasimov", WS_T2W_NONASIMOV_B64, Some("w"));

    // 1. Verify zero Unsupported PDFs or functions in real text2workspace output!
    for (name, pdef) in &graph.pdfs {
        assert!(
            !matches!(pdef, RooPdfDef::Unsupported { .. }),
            "unexpected Unsupported PDF '{name}': {pdef:?}"
        );
    }
    for (name, fdef) in &graph.functions {
        assert!(
            !matches!(fdef, RooFuncDef::Unsupported { .. }),
            "unexpected Unsupported func '{name}': {fdef:?}"
        );
    }
    assert!(
        graph
            .functions
            .values()
            .any(|f| matches!(f, RooFuncDef::CmsHistFunc { .. })),
        "expected decoded CMSHistFunc"
    );
    assert!(
        graph
            .functions
            .values()
            .any(|f| matches!(f, RooFuncDef::CmsHistFuncWrapper { .. })),
        "expected decoded CMSHistFuncWrapper"
    );
    assert!(
        graph
            .functions
            .values()
            .any(|f| matches!(f, RooFuncDef::CmsHistErrorPropagator { .. })),
        "expected decoded CMSHistErrorPropagator"
    );
    assert!(
        graph
            .pdfs
            .values()
            .any(|p| matches!(p, RooPdfDef::RealSumPdf { .. })),
        "expected decoded RooRealSumPdf"
    );
    assert!(
        graph
            .pdfs
            .values()
            .any(|p| matches!(p, RooPdfDef::Poisson { .. })),
        "expected decoded RooPoisson"
    );

    // Declarative validation & HS3 export + summary must succeed cleanly on new classes!
    validate_workspace(&graph).expect("validate_workspace on t2w autoMCStats");
    let hs3 = export_hs3_json(&graph).expect("export_hs3_json on t2w autoMCStats");
    assert!(hs3.contains("cms_hist_error_propagator"));
    assert!(hs3.contains("real_sum_dist"));
    let summary = summarize_workspace(&graph);
    assert!(summary.contains("RealSumPdf"));

    // 2. Compile workspace and verify finite initial NLL.
    let compiled = compile_workspace(&graph, &CompileOptions::default())
        .expect("compile_workspace on real text2workspace autoMCStats");
    let model = &compiled.model;
    let init_nll = model.nll(&model.initial);
    assert!(init_nll.is_finite(), "initial NLL not finite: {init_nll}");

    let i_r = model.index("r").expect("POI r");
    let i_lumi = model.index("lumi").expect("lumi");
    let i_jes = model.index("jes").expect("jes");

    // 3. Exact NLL difference parity vs live ROOT 6.30 / Combine v10.3.1!
    let eval_at = |rv: f64, lv: f64, jv: f64| -> f64 {
        let mut p = model.initial.clone();
        p[i_r] = rv;
        p[i_lumi] = lv;
        p[i_jes] = jv;
        model.nll(&p)
    };
    let nll_base = eval_at(1.0, 0.0, 0.0);
    assert_close(
        eval_at(0.0, 0.0, 0.0) - nll_base,
        8.162337547421,
        1e-8,
        1e-8,
        "t2w dNLL(0, 0, 0)",
    );
    assert_close(
        eval_at(1.5, 0.5, -0.3) - nll_base,
        -0.673606830771,
        1e-8,
        1e-8,
        "t2w dNLL(1.5, 0.5, -0.3)",
    );
    assert_close(
        eval_at(2.0, -0.7, 0.6) - nll_base,
        -0.658365318354,
        1e-8,
        1e-8,
        "t2w dNLL(2.0, -0.7, 0.6)",
    );

    // 4. Analytic vs finite-difference gradient check (< 1e-6) across ALL 12 free parameters
    //    (r, lumi, jes, 3 BB-lite Gaussian binpars, 3 per-proc Gaussian, 3 per-proc Poisson!).
    let mut probe = model.initial.clone();
    probe[i_r] = 1.4;
    probe[i_lumi] = 0.25;
    probe[i_jes] = -0.35;
    if let Some(i_bb) = model.index("prop_binch1_bin0") {
        probe[i_bb] = 0.2;
    }
    if let Some(i_pg) = model.index("prop_binch2_bin0_sig") {
        probe[i_pg] = -0.15;
    }
    if let Some(i_pp) = model.index("prop_binch2_bin0_bkg") {
        probe[i_pp] = 4.3;
    }
    audit_model_gradient("t2w_autoMCStats", model, &probe, 1e-6);

    // 5. Full joint MLE fit convergence & exact parity vs Combine Minuit2!
    let fit = fit_parametric(model, &[], None, &quiet).expect("fit_parametric on t2w autoMCStats");
    assert!(fit.converged, "t2w autoMCStats fit failed to converge");
    assert_close(fit.values[i_r], 1.5896499356, 1e-5, 1e-5, "t2w best-fit r");
    assert_close(
        fit.values[i_lumi],
        -0.0014332269,
        1e-5,
        1e-5,
        "t2w best-fit lumi",
    );
    assert_close(
        fit.values[i_jes],
        0.3276597415,
        1e-5,
        1e-5,
        "t2w best-fit jes",
    );
    assert_close(
        fit.nll - nll_base,
        -1.178322649034,
        1e-6,
        1e-6,
        "t2w dNLL at MLE",
    );
    let expected_pulls = [
        ("prop_binch1_bin0", 0.1357183096),
        ("prop_binch1_bin1", -0.0053917438),
        ("prop_binch1_bin2", -0.2775453909),
        ("prop_binch2_bin0_sig", 0.0498615879),
        ("prop_binch2_bin0_bkg", 4.3689027784),
        ("prop_binch2_bin1_sig", 0.0295482594),
        ("prop_binch2_bin1_bkg", 4.1238141330),
        ("prop_binch2_bin2_sig", -0.0229256766),
        ("prop_binch2_bin2_bkg", 3.9089404503),
    ];
    for (pname, exp_val) in expected_pulls {
        let idx = model
            .index(pname)
            .unwrap_or_else(|| panic!("missing autoMCStats parameter {pname}"));
        assert_close(
            fit.values[idx],
            exp_val,
            1e-4,
            1e-4,
            &format!("t2w pull {pname}"),
        );
    }
}

// =============================================================================
// 3. Real ROOT 6.30 Binary Workspace: RooSpline1D + RooParametricHist +
//    RooHistFunc + RooRealSumPdf (variable-width bins!)
// =============================================================================

#[test]
fn real_root_spline1d_parametric_hist_histfunc_realsum_parity() {
    let graph = load_embedded_workspace("ws_shapes", WS_SHAPES_B64, Some("w_cms_shapes"));

    // Verify all 3 RooSpline1D variants decoded with exact knots & interpolation types.
    for (sname, expected_type, oracles) in [
        (
            "sp_cspline",
            "CSPLINE",
            [
                (121.0, 1.2924400000),
                (123.7, 1.0657696000),
                (125.0, 1.0000000000),
                (126.3, 0.9518604800),
                (129.0, 0.8934800000),
            ],
        ),
        (
            "sp_linear",
            "LINEAR",
            [
                (121.0, 1.3000000000),
                (123.7, 1.0780000000),
                (125.0, 1.0000000000),
                (126.3, 0.9584000000),
                (129.0, 0.8960000000),
            ],
        ),
        (
            "sp_akima",
            "AKIMA",
            [
                (121.0, 1.2871529412),
                (123.7, 1.0666652235),
                (125.0, 1.0000000000),
                (126.3, 0.9527000436),
                (129.0, 0.8917236364),
            ],
        ),
    ] {
        let Some(RooFuncDef::Spline1D {
            xs,
            ys,
            interp_type,
            ..
        }) = graph.func(sname)
        else {
            panic!("expected RooFuncDef::Spline1D for '{sname}'");
        };
        assert_eq!(interp_type, expected_type);
        let curve = Spline1DCurve::new(xs, ys, interp_type).expect("build Spline1DCurve");
        for (mv, exp_y) in oracles {
            let (val, deriv) = curve.eval_and_deriv(mv);
            assert_close(val, exp_y, 1e-8, 1e-8, &format!("{sname}({mv})"));
            // Analytic derivative vs central FD (< 1e-7); skip exact knot corners for C^0 LINEAR.
            if expected_type == "LINEAR" && xs.iter().any(|&k| (k - mv).abs() < 1e-12) {
                let h = 1e-6;
                let fd_r = (curve.eval(mv + h) - curve.eval(mv)) / h;
                assert_close(deriv, fd_r, 1e-7, 1e-7, &format!("{sname}'+({mv})"));
            } else {
                let h = 1e-6;
                let fd = (curve.eval(mv + h) - curve.eval(mv - h)) / (2.0 * h);
                assert_close(deriv, fd, 1e-7, 1e-7, &format!("{sname}'({mv})"));
            }
        }
    }

    // Also verify PCHIP interpolation variant derivative vs FD.
    let pchip = Spline1DCurve::new(
        &[120.0, 122.5, 125.0, 127.5, 130.0],
        &[1.4, 1.15, 1.0, 0.92, 0.88],
        "PCHIP",
    )
    .expect("build PCHIP");
    for mv in [121.2, 123.8, 126.4, 128.9] {
        let (_, d) = pchip.eval_and_deriv(mv);
        let h = 1e-6;
        let fd = (pchip.eval(mv + h) - pchip.eval(mv - h)) / (2.0 * h);
        assert_close(d, fd, 1e-7, 1e-7, &format!("PCHIP'({mv})"));
    }

    // Verify RooParametricHist and RooHistFunc decoded cleanly!
    assert!(matches!(
        graph.pdf("ph_bkg"),
        Some(RooPdfDef::ParametricHist { .. })
    ));
    assert!(matches!(
        graph.func("hf_sig"),
        Some(RooFuncDef::HistFunc { .. })
    ));
    assert!(matches!(
        graph.pdf("model2"),
        Some(RooPdfDef::RealSumPdf { extended: true, .. })
    ));

    // Compile model2 (RooRealSumPdf combining RooHistFunc * (r * RooSpline1D(MH)) + RooParametricHist!)
    let compiled = compile_workspace(
        &graph,
        &CompileOptions {
            pdf_name: Some("model2".into()),
            data_name: Some("data_obs".into()),
            pois: Some(vec!["r".into()]),
            ..CompileOptions::default()
        },
    )
    .expect("compile ws_shapes");
    let model = &compiled.model;
    let i_r = model.index("r").expect("r");
    let i_mh = model.index("MH").expect("MH");

    // Exact NLL parity vs live ROOT 6.30!
    let eval2 = |rv: f64, mv: f64| -> f64 {
        let mut p = model.initial.clone();
        p[i_r] = rv;
        p[i_mh] = mv;
        model.nll(&p)
    };
    let base = eval2(1.0, 125.0);
    assert_close(
        eval2(0.5, 123.0) - base,
        1.282541471009,
        1e-8,
        1e-8,
        "ws_shapes dNLL(r=0.5, MH=123)",
    );
    assert_close(
        eval2(2.0, 127.0) - base,
        0.142856886336,
        1e-8,
        1e-8,
        "ws_shapes dNLL(r=2.0, MH=127)",
    );

    // Analytic vs FD gradient check (< 1e-6) across r, MH (through RooSpline1D!), b0, b1, b2!
    let mut probe = model.initial.clone();
    probe[i_r] = 1.3;
    probe[i_mh] = 123.7;
    audit_model_gradient("ws_shapes_spline_paramhist_histfunc", model, &probe, 1e-6);

    // Fix b0, b1, b2 and fit r -> exact convergence!
    let mut m_fit = model.clone();
    for bn in ["b0", "b1", "b2", "MH"] {
        let idx = m_fit.index(bn).unwrap();
        m_fit.constant.push(idx);
    }
    let fit = fit_parametric(&m_fit, &[], None, &quiet).expect("fit ws_shapes");
    assert!(fit.converged);
    // Expected signal bin yields at r=1, MH=125: hf_sig * widths = [0.5*10=5, 0.4*20=8, 0.1*30=3]
    // Observed data = [27, 26, 14], bkg = [20, 15, 10] => excess = [7, 11, 4] => r_hat ~ 1.375!
    assert!(
        fit.values[i_r] > 1.2 && fit.values[i_r] < 1.55,
        "unexpected r_hat = {}",
        fit.values[i_r]
    );
}

// =============================================================================
// 4. Real ROOT 6.30 Binary Workspace: RooBifurGauss + RooGamma + RooUniform +
//    RooPoisson (Observable PDFs, Constraints & Counting Channel!)
// =============================================================================

#[test]
fn real_root_bifurgauss_gamma_uniform_poisson_decode_compile_and_fit() {
    let graph = load_embedded_workspace("ws_analytic", WS_ANALYTIC_B64, Some("w_analytic"));

    assert!(matches!(
        graph.pdf("pdf_bg"),
        Some(RooPdfDef::BifurGauss { .. })
    ));
    assert!(matches!(
        graph.pdf("pdf_gam"),
        Some(RooPdfDef::Gamma { .. })
    ));
    assert!(matches!(
        graph.pdf("pdf_uni"),
        Some(RooPdfDef::Uniform { .. })
    ));
    assert!(matches!(
        graph.pdf("pdf_pois"),
        Some(RooPdfDef::Poisson { .. })
    ));
    validate_workspace(&graph).expect("validate ws_analytic");

    // Part A: Mixture of RooBifurGauss + RooGamma + RooUniform with RooBifurGauss constraint!
    let comp_a = compile_workspace(
        &graph,
        &CompileOptions {
            pdf_name: Some("full3".into()),
            data_name: Some("data_obs".into()),
            pois: Some(vec!["mu_bg".into()]),
            ..CompileOptions::default()
        },
    )
    .expect("compile full3");
    let ma = &comp_a.model;
    let i_mu = ma.index("mu_bg").unwrap();
    let i_sl = ma.index("sig_l").unwrap();
    let i_gk = ma.index("gamma_k").unwrap();

    let eval_a = |mu: f64, sl: f64, gk: f64| -> f64 {
        let mut p = ma.initial.clone();
        p[i_mu] = mu;
        p[i_sl] = sl;
        p[i_gk] = gk;
        ma.nll(&p)
    };
    let base_a = eval_a(10.0, 1.5, 3.5);
    assert_close(
        eval_a(9.0, 1.2, 4.0) - base_a,
        0.865658521605,
        1e-6,
        1e-6,
        "ws_analytic dNLL(9.0, 1.2, 4.0)",
    );
    assert_close(
        eval_a(11.5, 2.0, 2.5) - base_a,
        0.852761882903,
        1e-6,
        1e-6,
        "ws_analytic dNLL(11.5, 2.0, 2.5)",
    );

    // Analytic vs FD gradient check (< 1e-6) on full3 (including both sides of BifurGauss constraint!)
    let mut probe_a = ma.initial.clone();
    probe_a[i_mu] = 9.4;
    probe_a[i_sl] = 1.25; // below gobs_sl=1.5 (left sigmaL)
    probe_a[i_gk] = 3.8;
    audit_model_gradient("ws_analytic_full3_left", ma, &probe_a, 1e-6);
    probe_a[i_sl] = 1.85; // above gobs_sl=1.5 (right sigmaR)
    audit_model_gradient("ws_analytic_full3_right", ma, &probe_a, 1e-6);

    // With PDF-05 enforcing `frac_bg + frac_gam <= 1 + 1e-5` (no negative uniform weight),
    // the unconstrained fit stops cleanly on the physical simplex boundary `frac_bg + frac_gam ≈ 1`;
    // fixing the simplex fractions inside the interior converges with a PD Hessian.
    let fit_a = fit_parametric(ma, &[], None, &quiet).expect("fit full3");
    assert!(fit_a.nll <= base_a + 1e-6);
    let f_bg = fit_a.values[fit_a.names.iter().position(|n| n == "frac_bg").unwrap()];
    let f_gam = fit_a.values[fit_a.names.iter().position(|n| n == "frac_gam").unwrap()];
    assert!(
        f_bg + f_gam <= 1.0 + 1e-5 + 1e-12,
        "PDF-05 simplex violated: frac_bg={f_bg} + frac_gam={f_gam}"
    );
    let fit_a_int = fit_parametric(
        ma,
        &[("frac_bg".into(), 0.5), ("frac_gam".into(), 0.3)],
        None,
        &quiet,
    )
    .expect("fit full3 interior");
    assert!(
        fit_a_int.converged,
        "full3 interior fit failed to converge: {}",
        fit_a_int.message
    );
    assert!(fit_a_int.nll <= base_a + 1e-6);

    // Part B: Counting-channel RooPoisson + RooGamma (gmN-style) constraint!
    let comp_b = compile_workspace(
        &graph,
        &CompileOptions {
            pdf_name: Some("cnt_full".into()),
            data_name: Some("data_cnt".into()),
            pois: Some(vec!["lam_cnt".into()]),
            ..CompileOptions::default()
        },
    )
    .expect("compile cnt_full");
    let mb = &comp_b.model;
    let i_lam = mb.index("lam_cnt").unwrap();
    let eval_b = |lv: f64| -> f64 {
        let mut p = mb.initial.clone();
        p[i_lam] = lv;
        mb.nll(&p)
    };
    let base_b = eval_b(12.0);
    assert_close(
        eval_b(10.0) - base_b,
        0.558038919849,
        1e-9,
        1e-9,
        "cnt_full dNLL(10.0)",
    );
    assert_close(
        eval_b(12.5) - base_b,
        -0.020549863006,
        1e-9,
        1e-9,
        "cnt_full dNLL(12.5)",
    );
    assert_close(
        eval_b(15.0) - base_b,
        0.421411217145,
        1e-9,
        1e-9,
        "cnt_full dNLL(15.0)",
    );
    audit_model_gradient("ws_analytic_cnt_full", mb, &[11.0], 1e-7);

    // Analytic MLE of P(15 | lam) * Gamma(lam; 11, 1, 0): 2*lam - 25*ln(lam) => lam_hat = 12.5!
    let fit_b = fit_parametric(mb, &[], None, &quiet).expect("fit cnt_full");
    assert!(fit_b.converged);
    assert_close(fit_b.values[i_lam], 12.5, 1e-7, 1e-7, "cnt_full exact MLE");
}

// =============================================================================
// 5. Additional End-to-End Coverage:
//    - RooSpline1D inside RooAddition + RooProduct yield scaling
//    - RooParametricHist transfer-factor CR/SR fit + vertical morphs (_hasMorphs)
//    - CMSHistFunc LogQuadLinear (vtype=1), rebin_, and CMSHistFuncWrapper in RooRealSumPdf
//    - RooPoisson constraint + multi-event RooPoisson PDF
//    - RooBifurGauss constraint sign flip (x=gobs vs mean=gobs)
//    - RooGamma constraint Pattern 2 (beta(theta)) & Pattern 3 (variable gamma)
//    - RooUniform flat prior constraint + RooHistFunc scalar expression
// =============================================================================

#[test]
fn parametric_hist_transfer_factor_and_vertical_morphs() {
    // Monojet/V+jets transfer-factor simultaneous workspace:
    // CR: bkg_cr = RooParametricHist([b0, b1, b2]) with data [100, 50, 20]
    // SR: bkg_sr = RooParametricHist([tf0*b0, tf1*b1, tf2*b2]) + r * sig_sr (RooHistFunc)
    //     plus 1 vertical morph (jes) on bkg_sr!
    let mut g = empty_graph("w_monojet_tf");
    let mut x = make_var("met", 300.0, 200.0, 800.0, false);
    x.bins = Some(RooBinning::Variable {
        edges: vec![200.0, 350.0, 550.0, 800.0],
    });
    g.variables.insert("met".into(), x);
    g.variables
        .insert("r".into(), make_var("r", 1.0, 0.0, 5.0, false));
    g.variables
        .insert("jes".into(), make_var("jes", 0.0, -5.0, 5.0, false));
    g.variables
        .insert("jes_In".into(), make_var("jes_In", 0.0, -5.0, 5.0, true));
    g.variables
        .insert("b0".into(), make_var("b0", 90.0, 1.0, 500.0, false));
    g.variables
        .insert("b1".into(), make_var("b1", 45.0, 1.0, 500.0, false));
    g.variables
        .insert("b2".into(), make_var("b2", 18.0, 1.0, 500.0, false));
    g.functions.insert("tf0".into(), RooFuncDef::Const(0.5));
    g.functions.insert("tf1".into(), RooFuncDef::Const(0.4));
    g.functions.insert("tf2".into(), RooFuncDef::Const(0.3));
    g.functions.insert("one".into(), RooFuncDef::Const(1.0));
    g.functions.insert(
        "sr_b0".into(),
        RooFuncDef::Product(vec!["tf0".into(), "b0".into()]),
    );
    g.functions.insert(
        "sr_b1".into(),
        RooFuncDef::Product(vec!["tf1".into(), "b1".into()]),
    );
    g.functions.insert(
        "sr_b2".into(),
        RooFuncDef::Product(vec!["tf2".into(), "b2".into()]),
    );

    // CR parametric hist
    g.pdfs.insert(
        "ph_cr".into(),
        RooPdfDef::ParametricHist {
            x: "met".into(),
            pars: vec!["b0".into(), "b1".into(), "b2".into()],
            bin_edges: vec![200.0, 350.0, 550.0, 800.0],
            morph_coeffs: Vec::new(),
            smooth_region: 1.0,
            morph_diffs: Vec::new(),
            morph_sums: Vec::new(),
        },
    );
    g.pdfs.insert(
        "pdf_cr".into(),
        RooPdfDef::RealSumPdf {
            funcs: vec!["ph_cr".into()],
            coeffs: vec!["one".into()],
            extended: true,
            do_floor: false,
        },
    );

    // SR parametric hist with vertical morphs (2 morphs to also exercise M >= 2 path!)
    g.variables
        .insert("jer".into(), make_var("jer", 0.0, -5.0, 5.0, false));
    g.variables
        .insert("jer_In".into(), make_var("jer_In", 0.0, -5.0, 5.0, true));
    g.pdfs.insert(
        "ph_sr".into(),
        RooPdfDef::ParametricHist {
            x: "met".into(),
            pars: vec!["sr_b0".into(), "sr_b1".into(), "sr_b2".into()],
            bin_edges: vec![200.0, 350.0, 550.0, 800.0],
            morph_coeffs: vec!["jes".into(), "jer".into()],
            smooth_region: 1.0,
            morph_diffs: vec![vec![4.0, 1.0], vec![-2.0, 0.5], vec![1.0, -0.5]],
            morph_sums: vec![vec![0.4, 0.1], vec![0.2, 0.1], vec![0.1, 0.05]],
        },
    );
    // Signal HistFunc (weights such that w * width = [10, 15, 8])
    g.data_hists.insert(
        "dh_sig".into(),
        RooDataHistDef {
            name: "dh_sig".into(),
            observables: vec!["met".into()],
            bin_edges: vec![vec![200.0, 350.0, 550.0, 800.0]],
            weights: vec![10.0 / 150.0, 15.0 / 200.0, 8.0 / 250.0],
            sumw2: vec![1.0, 1.0, 1.0],
            sum_entries: 1.0,
        },
    );
    g.functions.insert(
        "hf_sig".into(),
        RooFuncDef::HistFunc {
            observables: vec!["met".into()],
            data_hist: "dh_sig".into(),
            interpolation_order: 0,
            cdf_boundaries: false,
        },
    );
    g.pdfs.insert(
        "pdf_sr".into(),
        RooPdfDef::RealSumPdf {
            funcs: vec!["hf_sig".into(), "ph_sr".into()],
            coeffs: vec!["r".into(), "one".into()],
            extended: true,
            do_floor: false,
        },
    );
    g.pdfs.insert(
        "c_jes".into(),
        RooPdfDef::Gaussian {
            x: "jes".into(),
            mean: "jes_In".into(),
            sigma: "one".into(),
        },
    );
    g.pdfs.insert(
        "c_jer".into(),
        RooPdfDef::Gaussian {
            x: "jer".into(),
            mean: "jer_In".into(),
            sigma: "one".into(),
        },
    );
    g.categories.insert(
        "ch".into(),
        hep_combine::workspace::graph::RooCatDef {
            name: "ch".into(),
            states: vec![("cr".into(), 0), ("sr".into(), 1)],
            index: 0,
        },
    );
    g.pdfs.insert(
        "sim".into(),
        RooPdfDef::Simultaneous {
            index_cat: "ch".into(),
            channel_pdfs: vec![
                ("cr".into(), "pdf_cr".into()),
                ("sr".into(), "pdf_sr".into()),
            ],
        },
    );
    g.pdfs.insert(
        "model_s".into(),
        RooPdfDef::ProdPdf {
            pdfs: vec!["sim".into(), "c_jes".into(), "c_jer".into()],
            conditional_obs: Vec::new(),
        },
    );
    // Data: exact truth b0=100, b1=50, b2=20, r=1.5, jes=0, jer=0 -> CR=[100,50,20], SR=[65, 42.5, 18]
    g.datasets.insert(
        "data_obs".into(),
        RooDataSetDef {
            name: "data_obs".into(),
            observables: vec!["met".into()],
            columns: vec![vec![275.0, 450.0, 675.0, 275.0, 450.0, 675.0]],
            cat_columns: vec![("ch".into(), vec![0, 0, 0, 1, 1, 1])],
            weights: Some(vec![100.0, 50.0, 20.0, 65.0, 42.5, 18.0]),
            sum_weights: 295.5,
            num_entries: 6,
        },
    );
    g.model_configs.push(RooModelConfigDef {
        name: "ModelConfig".into(),
        pdf: Some("model_s".into()),
        observables: vec!["met".into(), "ch".into()],
        pois: vec!["r".into()],
        nuisances: vec![
            "b0".into(),
            "b1".into(),
            "b2".into(),
            "jes".into(),
            "jer".into(),
        ],
        global_observables: vec!["jes_In".into(), "jer_In".into()],
    });

    let comp = compile_workspace(&g, &CompileOptions::default()).expect("compile monojet tf");
    let model = &comp.model;
    let mut probe = model.initial.clone();
    probe[model.index("jes").unwrap()] = 0.4;
    probe[model.index("jer").unwrap()] = -0.3;
    probe[model.index("r").unwrap()] = 1.2;
    audit_model_gradient("monojet_tf_paramhist_morphs", model, &probe, 1e-6);

    let fit = fit_parametric(model, &[], None, &quiet).expect("fit monojet tf");
    assert!(fit.converged);
    assert_close(
        fit.values[model.index("r").unwrap()],
        1.5,
        1e-4,
        1e-4,
        "monojet r_hat",
    );
    assert_close(
        fit.values[model.index("b0").unwrap()],
        100.0,
        1e-4,
        1e-4,
        "monojet b0_hat",
    );
    assert_close(
        fit.values[model.index("b1").unwrap()],
        50.0,
        1e-4,
        1e-4,
        "monojet b1_hat",
    );
    assert_close(
        fit.values[model.index("b2").unwrap()],
        20.0,
        1e-4,
        1e-4,
        "monojet b2_hat",
    );
}

#[test]
fn cms_hist_func_log_quad_linear_and_wrapper_exact_equivalence() {
    // Build a workspace with CMSHistFunc (LogQuadLinear vtype=1) + CMSHistErrorPropagator
    // AND an equivalent RooRealSumPdf over CMSHistFuncWrapper(idx=0, idx=1), proving both
    // compile with exact identical NLLs and analytic vs FD gradients < 1e-6!
    let mut g = empty_graph("w_cms_wrapper");
    let mut x = make_var("x", 1.0, 0.0, 3.0, false);
    x.bins = Some(RooBinning::Uniform {
        nbins: 3,
        lo: 0.0,
        hi: 3.0,
    });
    g.variables.insert("x".into(), x);
    g.variables
        .insert("r".into(), make_var("r", 1.2, 0.0, 5.0, false));
    g.variables
        .insert("shape".into(), make_var("shape", 0.3, -4.0, 4.0, false));
    g.variables.insert(
        "shape_In".into(),
        make_var("shape_In", 0.0, -4.0, 4.0, true),
    );
    g.variables
        .insert("bb0".into(), make_var("bb0", 0.2, -5.0, 5.0, false));
    g.variables
        .insert("bb0_In".into(), make_var("bb0_In", 0.0, -5.0, 5.0, true));
    g.variables
        .insert("g1".into(), make_var("g1", 0.1, -5.0, 5.0, false));
    g.variables
        .insert("g1_In".into(), make_var("g1_In", 0.0, -5.0, 5.0, true));
    g.functions.insert("one".into(), RooFuncDef::Const(1.0));

    // Signal CMSHistFunc with LogQuadLinear (vtype = 1)
    g.functions.insert(
        "f_sig".into(),
        RooFuncDef::CmsHistFunc {
            x: "x".into(),
            bin_edges: vec![0.0, 1.0, 2.0, 3.0],
            bin_widths: vec![1.0, 1.0, 1.0],
            nominal: vec![5.0, 8.0, 3.0],
            bin_errors: vec![0.5, 0.8, 0.3],
            vmorphs: vec!["shape".into()],
            vmorph_templates: vec![(vec![4.2, 7.6, 3.6], vec![5.9, 8.4, 2.5])],
            vtype: 1,
            vsmooth_par: 1.0,
            divide_by_width: true,
        },
    );
    g.functions.insert(
        "f_bkg".into(),
        RooFuncDef::CmsHistFunc {
            x: "x".into(),
            bin_edges: vec![0.0, 1.0, 2.0, 3.0],
            bin_widths: vec![1.0, 1.0, 1.0],
            nominal: vec![10.0, 6.0, 4.0],
            bin_errors: vec![1.0, 0.7, 0.5],
            vmorphs: Vec::new(),
            vmorph_templates: Vec::new(),
            vtype: 0,
            vsmooth_par: 1.0,
            divide_by_width: true,
        },
    );
    // Error propagator: bin0 = BB-lite (1), bin1 = per-proc Gaussian on bkg (4, 3), bin2 = none (0)
    g.functions.insert(
        "prop".into(),
        RooFuncDef::CmsHistErrorPropagator {
            x: "x".into(),
            funcs: vec!["f_sig".into(), "f_bkg".into()],
            coeffs: vec!["r".into(), "one".into()],
            binpars: vec!["bb0".into(), "g1".into()],
            bintypes: vec![vec![1], vec![4, 3], vec![0]],
        },
    );
    g.functions.insert(
        "wrap_sig".into(),
        RooFuncDef::CmsHistFuncWrapper {
            x: "x".into(),
            func: "f_sig".into(),
            err: "prop".into(),
            idx: 0,
        },
    );
    g.functions.insert(
        "wrap_bkg".into(),
        RooFuncDef::CmsHistFuncWrapper {
            x: "x".into(),
            func: "f_bkg".into(),
            err: "prop".into(),
            idx: 1,
        },
    );

    g.pdfs.insert(
        "pdf_prop".into(),
        RooPdfDef::RealSumPdf {
            funcs: vec!["prop".into()],
            coeffs: vec!["one".into()],
            extended: true,
            do_floor: true,
        },
    );
    g.pdfs.insert(
        "pdf_wrap".into(),
        RooPdfDef::RealSumPdf {
            funcs: vec!["wrap_sig".into(), "wrap_bkg".into()],
            coeffs: vec!["r".into(), "one".into()],
            extended: true,
            do_floor: true,
        },
    );
    g.pdfs.insert(
        "c_shape".into(),
        RooPdfDef::Gaussian {
            x: "shape".into(),
            mean: "shape_In".into(),
            sigma: "one".into(),
        },
    );
    g.pdfs.insert(
        "c_bb0".into(),
        RooPdfDef::Gaussian {
            x: "bb0".into(),
            mean: "bb0_In".into(),
            sigma: "one".into(),
        },
    );
    g.pdfs.insert(
        "c_g1".into(),
        RooPdfDef::Gaussian {
            x: "g1".into(),
            mean: "g1_In".into(),
            sigma: "one".into(),
        },
    );
    g.pdfs.insert(
        "m_prop".into(),
        RooPdfDef::ProdPdf {
            pdfs: vec![
                "pdf_prop".into(),
                "c_shape".into(),
                "c_bb0".into(),
                "c_g1".into(),
            ],
            conditional_obs: Vec::new(),
        },
    );
    g.pdfs.insert(
        "m_wrap".into(),
        RooPdfDef::ProdPdf {
            pdfs: vec![
                "pdf_wrap".into(),
                "c_shape".into(),
                "c_bb0".into(),
                "c_g1".into(),
            ],
            conditional_obs: Vec::new(),
        },
    );
    g.data_hists.insert(
        "data_obs".into(),
        RooDataHistDef {
            name: "data_obs".into(),
            observables: vec!["x".into()],
            bin_edges: vec![vec![0.0, 1.0, 2.0, 3.0]],
            weights: vec![16.0, 15.0, 8.0],
            sumw2: vec![16.0, 15.0, 8.0],
            sum_entries: 39.0,
        },
    );

    let c_prop = compile_workspace(
        &g,
        &CompileOptions {
            pdf_name: Some("m_prop".into()),
            data_name: Some("data_obs".into()),
            pois: Some(vec!["r".into()]),
            ..CompileOptions::default()
        },
    )
    .expect("compile m_prop");
    let c_wrap = compile_workspace(
        &g,
        &CompileOptions {
            pdf_name: Some("m_wrap".into()),
            data_name: Some("data_obs".into()),
            pois: Some(vec!["r".into()]),
            ..CompileOptions::default()
        },
    )
    .expect("compile m_wrap");

    audit_model_gradient(
        "cms_logquad_prop",
        &c_prop.model,
        &c_prop.model.initial,
        1e-6,
    );
    audit_model_gradient(
        "cms_logquad_wrap",
        &c_wrap.model,
        &c_wrap.model.initial,
        1e-6,
    );

    // Evaluate both models at the exact same parameter values -> MUST match to 1e-12!
    let mut p_wrap = vec![0.0; c_wrap.model.initial.len()];
    for (i, name) in c_wrap.model.names.iter().enumerate() {
        let j = c_prop.model.index(name).unwrap();
        p_wrap[i] = c_prop.model.initial[j];
    }
    let nll_prop = c_prop.model.nll(&c_prop.model.initial);
    let nll_wrap = c_wrap.model.nll(&p_wrap);
    assert_close(
        nll_wrap,
        nll_prop,
        1e-11,
        1e-11,
        "CMSHistErrorPropagator == sum(CMSHistFuncWrapper)",
    );
}

#[test]
fn constraints_sign_flip_gamma_patterns_poisson_and_uniform_prior() {
    // 1. RooBifurGauss with x=gobs, mean=theta (swapped widths!), RooUniform flat prior,
    //    RooPoisson constraint, and RooGamma Pattern 2 (beta(theta)) + Pattern 3 (variable gamma)!
    let mut g = empty_graph("w_constraints");
    g.variables
        .insert("x".into(), make_var("x", 10.0, 0.0, 20.0, false));
    g.variables
        .insert("mu".into(), make_var("mu", 10.0, 2.0, 18.0, false));
    g.variables
        .insert("sig".into(), make_var("sig", 2.0, 0.5, 5.0, false));
    g.variables
        .insert("gobs_mu".into(), make_var("gobs_mu", 10.0, 0.0, 20.0, true));
    g.variables
        .insert("n_ctrl".into(), make_var("n_ctrl", 20.0, 0.0, 100.0, true));
    g.variables
        .insert("scale".into(), make_var("scale", 2.0, 0.2, 10.0, false));
    g.variables.insert(
        "gobs_gam".into(),
        make_var("gobs_gam", 8.0, 0.0, 100.0, true),
    );
    g.variables
        .insert("gshape".into(), make_var("gshape", 4.0, 1.2, 15.0, false));
    g.variables.insert(
        "gobs_gam3".into(),
        make_var("gobs_gam3", 6.0, 0.0, 100.0, true),
    );
    g.functions.insert("sl".into(), RooFuncDef::Const(0.4));
    g.functions.insert("sr".into(), RooFuncDef::Const(1.2));
    g.functions.insert("c_g2".into(), RooFuncDef::Const(4.0));
    g.functions.insert("c_b3".into(), RooFuncDef::Const(1.5));
    g.functions.insert("c_zero".into(), RooFuncDef::Const(0.0));
    g.functions.insert("c_ten".into(), RooFuncDef::Const(10.0));
    g.functions.insert(
        "pois_mean".into(),
        RooFuncDef::Product(vec!["c_ten".into(), "scale".into()]),
    );

    g.pdfs.insert(
        "phys".into(),
        RooPdfDef::Gaussian {
            x: "x".into(),
            mean: "mu".into(),
            sigma: "sig".into(),
        },
    );
    // Swapped BifurGauss constraint: x = gobs_mu, mean = mu => sigma_down = sr = 1.2, sigma_up = sl = 0.4!
    g.pdfs.insert(
        "c_bg_swapped".into(),
        RooPdfDef::BifurGauss {
            x: "gobs_mu".into(),
            mean: "mu".into(),
            sigma_l: "sl".into(),
            sigma_r: "sr".into(),
        },
    );
    // Flat prior on sig
    g.pdfs.insert(
        "c_uni".into(),
        RooPdfDef::Uniform {
            observables: vec!["sig".into()],
        },
    );
    // RooPoisson constraint: P(n_ctrl=20 | 10*scale)
    g.pdfs.insert(
        "c_pois".into(),
        RooPdfDef::Poisson {
            x: "n_ctrl".into(),
            mean: "pois_mean".into(),
            no_rounding: false,
            protect_negative: false,
        },
    );
    // RooGamma Pattern 2: Gamma(gobs_gam=8.0; gamma=4.0, beta=scale, mu=0)
    g.pdfs.insert(
        "c_gam2".into(),
        RooPdfDef::Gamma {
            x: "gobs_gam".into(),
            gamma: "c_g2".into(),
            beta: "scale".into(),
            mu: "c_zero".into(),
        },
    );
    // RooGamma Pattern 3: Gamma(gobs_gam3=6.0; gamma=gshape [FREE!], beta=1.5, mu=0)
    g.pdfs.insert(
        "c_gam3".into(),
        RooPdfDef::Gamma {
            x: "gobs_gam3".into(),
            gamma: "gshape".into(),
            beta: "c_b3".into(),
            mu: "c_zero".into(),
        },
    );
    g.pdfs.insert(
        "model_s".into(),
        RooPdfDef::ProdPdf {
            pdfs: vec![
                "phys".into(),
                "c_bg_swapped".into(),
                "c_uni".into(),
                "c_pois".into(),
                "c_gam2".into(),
                "c_gam3".into(),
            ],
            conditional_obs: Vec::new(),
        },
    );
    g.datasets.insert(
        "data_obs".into(),
        RooDataSetDef {
            name: "data_obs".into(),
            observables: vec!["x".into()],
            columns: vec![vec![9.0, 10.0, 11.0]],
            cat_columns: Vec::new(),
            weights: None,
            sum_weights: 3.0,
            num_entries: 3,
        },
    );
    g.model_configs.push(RooModelConfigDef {
        name: "ModelConfig".into(),
        pdf: Some("model_s".into()),
        observables: vec!["x".into()],
        pois: vec!["mu".into()],
        nuisances: vec!["sig".into(), "scale".into(), "gshape".into()],
        global_observables: vec![
            "gobs_mu".into(),
            "n_ctrl".into(),
            "gobs_gam".into(),
            "gobs_gam3".into(),
        ],
    });

    let comp = compile_workspace(&g, &CompileOptions::default()).expect("compile w_constraints");
    let m = &comp.model;
    let i_mu = m.index("mu").unwrap();
    let i_scale = m.index("scale").unwrap();
    let i_gshape = m.index("gshape").unwrap();

    // Verify swapped BifurGauss sign: below gobs_mu=10 uses sigma_down=1.2; above uses sigma_up=0.4!
    let c_bg = m
        .constraints
        .iter()
        .find(|c| c.index == i_mu)
        .expect("mu constraint");
    assert_close(
        c_bg.sigma_down,
        1.2,
        1e-12,
        1e-12,
        "swapped BifurGauss sigma_down",
    );
    assert_close(
        c_bg.sigma_up,
        0.4,
        1e-12,
        1e-12,
        "swapped BifurGauss sigma_up",
    );

    // Audit gradients across ALL constraints (BifurGauss + Poisson + Gamma P2 + Gamma P3!)
    let mut probe = m.initial.clone();
    probe[i_mu] = 9.5;
    probe[i_scale] = 1.7;
    probe[i_gshape] = 4.5;
    audit_model_gradient("all_constraints_combo", m, &probe, 1e-6);

    // Multi-event RooPoisson observable PDF fit (MLE == sample mean = 7.0)!
    let mut gp = empty_graph("w_pois_multi");
    gp.variables
        .insert("k".into(), make_var("k", 5.0, 0.0, 50.0, false));
    gp.variables
        .insert("lam".into(), make_var("lam", 4.0, 0.1, 40.0, false));
    gp.pdfs.insert(
        "p_obs".into(),
        RooPdfDef::Poisson {
            x: "k".into(),
            mean: "lam".into(),
            no_rounding: false,
            protect_negative: false,
        },
    );
    gp.datasets.insert(
        "data_obs".into(),
        RooDataSetDef {
            name: "data_obs".into(),
            observables: vec!["k".into()],
            columns: vec![vec![5.0, 6.0, 7.0, 8.0, 9.0]],
            cat_columns: Vec::new(),
            weights: None,
            sum_weights: 5.0,
            num_entries: 5,
        },
    );
    let cp = compile_workspace(
        &gp,
        &CompileOptions {
            pdf_name: Some("p_obs".into()),
            data_name: Some("data_obs".into()),
            pois: Some(vec!["lam".into()]),
            ..CompileOptions::default()
        },
    )
    .expect("compile multi-event RooPoisson");
    audit_model_gradient("multi_event_poisson", &cp.model, &[5.5], 1e-6);
    let fit_p = fit_parametric(&cp.model, &[], None, &quiet).expect("fit multi-event RooPoisson");
    assert!(fit_p.converged);
    assert_close(
        fit_p.values[0],
        7.0,
        1e-4,
        1e-4,
        "multi-event RooPoisson MLE",
    );
}

#[test]
fn spline1d_addition_and_scalar_histfunc_in_realsum_and_formula() {
    // RooSpline1D combined inside RooAddition + RooProduct scaling an extended Gaussian,
    // plus RooHistFunc evaluated as a scalar function inside a RooFormulaVar!
    let mut g = empty_graph("w_spline_add_histfunc");
    g.variables
        .insert("x".into(), make_var("x", 0.0, -5.0, 5.0, false));
    g.variables
        .insert("mh".into(), make_var("mh", 125.0, 120.0, 130.0, false));
    g.variables
        .insert("r".into(), make_var("r", 1.0, 0.1, 5.0, false));
    g.variables
        .insert("bin_x".into(), make_var("bin_x", 1.5, 0.0, 3.0, true));
    g.functions.insert("zero".into(), RooFuncDef::Const(0.0));
    g.functions.insert("one".into(), RooFuncDef::Const(1.0));
    g.functions.insert(
        "sp_xs".into(),
        RooFuncDef::Spline1D {
            x: "mh".into(),
            xs: vec![120.0, 125.0, 130.0],
            ys: vec![50.0, 45.0, 40.5],
            interp_type: "CSPLINE".into(),
        },
    );
    g.functions.insert(
        "sp_br".into(),
        RooFuncDef::Spline1D {
            x: "mh".into(),
            xs: vec![120.0, 125.0, 130.0],
            ys: vec![0.02, 0.025, 0.032],
            interp_type: "AKIMA".into(),
        },
    );
    g.data_hists.insert(
        "dh_eff".into(),
        RooDataHistDef {
            name: "dh_eff".into(),
            observables: vec!["bin_x".into()],
            bin_edges: vec![vec![0.0, 1.0, 2.0, 3.0]],
            weights: vec![0.8, 0.9, 0.7],
            sumw2: vec![0.8, 0.9, 0.7],
            sum_entries: 2.4,
        },
    );
    g.functions.insert(
        "hf_eff".into(),
        RooFuncDef::HistFunc {
            observables: vec!["bin_x".into()],
            data_hist: "dh_eff".into(),
            interpolation_order: 0,
            cdf_boundaries: false,
        },
    );
    g.functions.insert(
        "yield_sig".into(),
        RooFuncDef::Product(vec![
            "r".into(),
            "sp_xs".into(),
            "sp_br".into(),
            "hf_eff".into(),
        ]),
    );
    g.functions.insert(
        "yield_tot".into(),
        RooFuncDef::Addition(vec!["yield_sig".into(), "one".into()]),
    );
    g.pdfs.insert(
        "g_sig".into(),
        RooPdfDef::Gaussian {
            x: "x".into(),
            mean: "zero".into(),
            sigma: "one".into(),
        },
    );
    g.pdfs.insert(
        "model_s".into(),
        RooPdfDef::ExtendPdf {
            pdf: "g_sig".into(),
            norm: "yield_tot".into(),
            range_name: None,
        },
    );
    g.datasets.insert(
        "data_obs".into(),
        RooDataSetDef {
            name: "data_obs".into(),
            observables: vec!["x".into()],
            columns: vec![vec![-0.5, 0.1, 0.4]],
            cat_columns: Vec::new(),
            weights: None,
            sum_weights: 3.0,
            num_entries: 3,
        },
    );

    let comp = compile_workspace(
        &g,
        &CompileOptions {
            pdf_name: Some("model_s".into()),
            data_name: Some("data_obs".into()),
            pois: Some(vec!["r".into()]),
            ..CompileOptions::default()
        },
    )
    .expect("compile spline addition + scalar histfunc");
    let m = &comp.model;
    let i_r = m.index("r").unwrap();
    let i_mh = m.index("mh").unwrap();
    let mut probe = m.initial.clone();
    probe[i_r] = 1.6;
    probe[i_mh] = 123.4;
    audit_model_gradient("spline_prod_add_histfunc", m, &probe, 1e-6);

    // At mh=125: sp_xs=45, sp_br=0.025, hf_eff(1.5)=0.9 => yield_sig = r * 1.0125, yield_tot = 1 + 1.0125*r.
    // With 3 events, MLE with mh fixed at 125 satisfies 1 + 1.0125*r = 3 => r = 2 / 1.0125!
    let mut m_fixed = m.clone();
    m_fixed.constant.push(i_mh);
    let fit = fit_parametric(&m_fixed, &[], None, &quiet).expect("fit spline yield");
    assert!(fit.converged);
    assert_close(
        fit.values[i_r],
        2.0 / 1.0125,
        1e-6,
        1e-6,
        "spline+histfunc r_hat",
    );
}

// =============================================================================
// 6. EXT-06 Checked-Count Allocation Limits & CMSHistFunc Rebinning Decoding
// =============================================================================

fn make_proxy(arg_ptr: usize) -> Value {
    Value::Object(Box::new(
        Object::new("RooRealProxy", 1).with("_arg", Value::Pointer(arg_ptr)),
    ))
}

fn make_list_proxy(arg_ptrs: Vec<usize>) -> Value {
    let list = arg_ptrs.into_iter().map(Value::Pointer).collect();
    Value::Object(Box::new(
        Object::new("RooListProxy", 1).with("_list", Value::Array(list)),
    ))
}

#[test]
fn ext06_checked_counts_and_cms_rebin_decoding_in_graph() {
    let infos = Infos::empty();

    // 1. RooParametricHist with huge N_bins = 0x7FFF_FFFF -> clean Err!
    {
        let mut r = Reader::new(&infos, 0);
        let x_var = Object::new("RooRealVar", 1)
            .with("fName", Value::Str("x".into()))
            .with("_value", Value::Float(1.0));
        let mut ph = Object::new("RooParametricHist", 2)
            .with("fName", Value::Str("ph_bad".into()))
            .with("x", make_proxy(0))
            .with("pars", make_list_proxy(vec![]))
            .with("N_bins", Value::Int(0x7FFF_FFFF));
        ph.bases.push(Object::new("RooAbsPdf", 1));
        r.objects = vec![Some(x_var), Some(ph)];
        let all = Object::new("RooArgSet", 1).with(
            "_list",
            Value::Array(vec![Value::Pointer(0), Value::Pointer(1)]),
        );
        let ws = Object::new("RooWorkspace", 8)
            .with("fName", Value::Str("w_bad_ph".into()))
            .with("_allOwnedNodes", Value::Object(Box::new(all)));
        let err = extract_workspace_objects(&r, &ws, "").unwrap_err();
        assert!(
            err.contains("RooParametricHist::N_bins")
                && err.contains(&MAX_BINNING_BINS.to_string()),
            "expected N_bins cap error, got: {err}"
        );
    }

    // 2. RooSpline1D with mismatched x_/y_ lengths AND oversized knot count -> clean Err!
    {
        let mut r = Reader::new(&infos, 0);
        let x_var = Object::new("RooRealVar", 1)
            .with("fName", Value::Str("mh".into()))
            .with("_value", Value::Float(125.0));
        let mut sp = Object::new("RooSpline1D", 1)
            .with("fName", Value::Str("sp_bad".into()))
            .with("xvar_", make_proxy(0))
            .with("x_", Value::Doubles(vec![1.0, 2.0, 3.0]))
            .with("y_", Value::Doubles(vec![1.0, 2.0]))
            .with("type_", Value::Str("CSPLINE".into()));
        sp.bases.push(Object::new("RooAbsReal", 1));
        r.objects = vec![Some(x_var), Some(sp)];
        let all = Object::new("RooArgSet", 1).with(
            "_list",
            Value::Array(vec![Value::Pointer(0), Value::Pointer(1)]),
        );
        let ws = Object::new("RooWorkspace", 8)
            .with("fName", Value::Str("w_bad_sp".into()))
            .with("_allOwnedNodes", Value::Object(Box::new(all)));
        let err = extract_workspace_objects(&r, &ws, "").unwrap_err();
        assert!(
            err.contains("x_ length") && err.contains("y_ length"),
            "expected spline length mismatch error, got: {err}"
        );

        // Oversized RooSpline1D knot array (> MAX_SPLINE_KNOTS) -> clean Err!
        if let Some(Some(obj)) = r.objects.get_mut(1) {
            obj.members.retain(|(k, _)| k != "x_");
            obj.members
                .push(("x_".into(), Value::Doubles(vec![0.0; MAX_SPLINE_KNOTS + 1])));
        }
        let err_cap = extract_workspace_objects(&r, &ws, "").unwrap_err();
        assert!(
            err_cap.contains("RooSpline1D::x_") && err_cap.contains(&MAX_SPLINE_KNOTS.to_string()),
            "expected spline knot cap error, got: {err_cap}"
        );
    }

    // 3. CMSHistFuncWrapper with negative/huge idx_ -> clean Err!
    {
        let mut r = Reader::new(&infos, 0);
        let x_var = Object::new("RooRealVar", 1)
            .with("fName", Value::Str("x".into()))
            .with("_value", Value::Float(0.5));
        let mut wrap = Object::new("CMSHistFuncWrapper", 1)
            .with("fName", Value::Str("w_bad".into()))
            .with("x_", make_proxy(0))
            .with("func_", make_proxy(0))
            .with("err_", make_proxy(0))
            .with("idx_", Value::Int(0x7FFF_FFFF));
        wrap.bases.push(Object::new("RooAbsReal", 1));
        r.objects = vec![Some(x_var), Some(wrap)];
        let all = Object::new("RooArgSet", 1).with(
            "_list",
            Value::Array(vec![Value::Pointer(0), Value::Pointer(1)]),
        );
        let ws = Object::new("RooWorkspace", 8)
            .with("fName", Value::Str("w_bad_wrap".into()))
            .with("_allOwnedNodes", Value::Object(Box::new(all)));
        let err = extract_workspace_objects(&r, &ws, "").unwrap_err();
        assert!(
            err.contains("CMSHistFuncWrapper::idx_") && err.contains(&MAX_MORPH_PARAMS.to_string()),
            "expected idx_ cap error, got: {err}"
        );
    }

    // 4. CMSHistFunc with rebin_ = true decodes rebinned nominal & vmorph templates accurately,
    //    and rejects out-of-range rebin_scheme_ index!
    {
        let mut r = Reader::new(&infos, 0);
        let x_var = Object::new("RooRealVar", 1)
            .with("fName", Value::Str("x".into()))
            .with("_value", Value::Float(0.5));
        let make_ft = |vals: Vec<f64>| {
            Value::Object(Box::new(
                Object::new("FastTemplate", 1)
                    .with("size_", Value::UInt(vals.len() as u64))
                    .with("values_", Value::Doubles(vals)),
            ))
        };
        let cache = Value::Object(Box::new(
            Object::new("FastHisto", 1)
                .with("size_", Value::UInt(4))
                .with("values_", Value::Doubles(vec![2.0, 4.0, 6.0, 8.0]))
                .with("binEdges_", Value::Doubles(vec![0.0, 1.0, 2.0, 3.0, 4.0]))
                .with("binWidths_", Value::Doubles(vec![1.0, 1.0, 1.0, 1.0])),
        ));
        let rebin_cache = Value::Object(Box::new(
            Object::new("FastHisto", 1)
                .with("size_", Value::UInt(2))
                .with("values_", Value::Doubles(vec![3.0, 7.0]))
                .with("binEdges_", Value::Doubles(vec![0.0, 2.0, 4.0]))
                .with("binWidths_", Value::Doubles(vec![2.0, 2.0])),
        ));
        let mut cms = Object::new("CMSHistFunc", 2)
            .with("fName", Value::Str("cms_rebin".into()))
            .with("x_", make_proxy(0))
            .with("vmorphs_", make_list_proxy(vec![]))
            .with("cache_", cache)
            .with("rebin_cache_", rebin_cache)
            .with("binerrors_", make_ft(vec![0.5, 0.7]))
            .with(
                "storage_",
                Value::Array(vec![make_ft(vec![2.0, 4.0, 6.0, 8.0])]),
            )
            .with("rebin_", Value::Bool(true))
            .with(
                "rebin_scheme_",
                Value::Array(vec![
                    Value::UInt(0),
                    Value::UInt(0),
                    Value::UInt(1),
                    Value::UInt(1),
                ]),
            )
            .with("divide_by_width_", Value::Bool(true));
        cms.bases.push(Object::new("RooAbsReal", 1));
        r.objects = vec![Some(x_var), Some(cms)];
        let all = Object::new("RooArgSet", 1).with(
            "_list",
            Value::Array(vec![Value::Pointer(0), Value::Pointer(1)]),
        );
        let ws = Object::new("RooWorkspace", 8)
            .with("fName", Value::Str("w_rebin".into()))
            .with("_allOwnedNodes", Value::Object(Box::new(all)));
        let g = extract_workspace_objects(&r, &ws, "").expect("decode rebinned CMSHistFunc");
        let Some(RooFuncDef::CmsHistFunc {
            bin_edges,
            bin_widths,
            nominal,
            ..
        }) = g.func("cms_rebin")
        else {
            panic!("expected CmsHistFunc");
        };
        assert_eq!(bin_edges, &[0.0, 2.0, 4.0]);
        assert_eq!(bin_widths, &[2.0, 2.0]);
        // Rebinned density: (2*1 + 4*1)/2 = 3.0, (6*1 + 8*1)/2 = 7.0
        assert_close(nominal[0], 3.0, 1e-12, 1e-12, "rebin nom[0]");
        assert_close(nominal[1], 7.0, 1e-12, 1e-12, "rebin nom[1]");

        // Out-of-bounds rebin_scheme_ index -> clean Err!
        if let Some(Some(obj)) = r.objects.get_mut(1) {
            obj.members.retain(|(k, _)| k != "rebin_scheme_");
            obj.members.push((
                "rebin_scheme_".into(),
                Value::Array(vec![Value::UInt(0), Value::UInt(99)]),
            ));
        }
        let err = extract_workspace_objects(&r, &ws, "").unwrap_err();
        assert!(
            err.contains("rebin_scheme_"),
            "expected rebin_scheme_ bounds error, got: {err}"
        );
    }
}

// =============================================================================
// Embedded Hermetic Real ROOT 6.30.07 / Combine v10.3.1 Binary Workspace Fixtures
// =============================================================================

const WS_T2W_NONASIMOV_B64: &str = "\
cm9vdAAA9h8AAABkAABabQAAWiIAAABLAAAAAQAAAGIEAAAAZQAAK5sAAC3CAAGbZyLc738R8bu/AgARrL7vAAAAAAAAAAAAAAAA\
AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAJ4ABAAAAF1/CBLRAEEAAQAAAGQAAAAABVRGaWxlHy90bXAvdG1wLjNieWVzSW96\
aHcvd3NfdDJ3LnJvb3QAHy90bXAvdG1wLjNieWVzSW96aHcvd3NfdDJ3LnJvb3QAAAV/CBLRfwgS0QAAAMUAAABiAAAAZAAAAAAA\
AFldAAGbZyLc738R8bu/AgARrL7vAAAAAAAAAAAAAAAAAAAAmwAEAAAARn8IEtEAVQABAAABAgAAAGQKVFByb2Nlc3NJRApQcm9j\
ZXNzSUQwJDk5MjViNjY0LWVmN2YtMTFmMS1iYmJmLTAyMDAxMWFjYmVlZkAAAEIAAUAAADwAAQABAAAAAAAAAAAKUHJvY2Vzc0lE\
MCQ5OTI1YjY2NC1lZjdmLTExZjEtYmJiZi0wMjAwMTFhY2JlZWYAACn+AAQAANVofwgS0QArAAEAAAGdAAAAZAxSb29Xb3Jrc3Bh\
Y2UBdwF3WkwIyikAaNUAeAHtfQt0XNV57n9Go5HGD/mBZIRtjG0cYoNsNLKNjWJbx5Zl2WBbQjJgMDAdjUbS2NKMMjPCD0gQOKw8\
CoGm5WXaEOICaQOkCTihDwgBchMKdIVbemm53JDcuFlwAzXhpiuE0tL1/fvsM2f27HPOSJZsEZhlnxmdc/a/X//7//feJv1TN1Wa\
RDPJIIOI/9cSGXuNveLuoa2vzzt23Yxf/+33AzTjwSeOmURVFCDHx6RnBskw6ZndVMbl+ZlJFOC7F1GYiNpNenryBx988EFHOt2R\
iPVfEsuQSU+9S5NMeuoSvPjUBVRm0lMLKGwSzbOaw6Aqm7d1RnN9kX32DwmcZqEMhbgKcv568sd48uQX+MkUk57sQOXN2zo3J7O5\
lkwmnWnPpAdjvbFcGg15cjma8MQ7KPTEs9yE05xNmDyYSQ9Gu5KpeF8E9XDXHv8LvP74fq6jkojuMOnxTkc9m4ZScTLp8SYKmPQ3\
X8XbfzPEwBc5gc/K9sUGE53J3mi8LxLNJnujA+nMYJ9dz3cvQsnvns/1YOjvMOm75wwT3W3Sd8/ECB65Hs0/MoT3jmzlGqqdNZTt\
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\
QyrUEkbUHfY2MllTj7GFazT40I74m7vUj9SnkRnQWst08I0mKiaGvsd27dDGO5HlMFaRjY0r72QDOwj3K3rviiUxmh0eYNJ/88HA\
aXUOA3/VEgaz58eYPZ/W2fOd87Nns7o8lPYD0dok/LrAVzVW2K3ZO9EY6LdAT8kLjNyzOnJPzY9c4i5JygZV750m6C345fYQzP0i\
K9EXdARRib53fiS5b04014Re8QcJ8N364TmjJbUWLdFY6CxIGrfEgk9qkMy1ncINZDivl4Q7ssRqQRsMnSUZY037dI+s1R2zJJUT\
BWEMZFk8zfDJO431H02eLu2VPqbipOeYk57RF+rJ+RepOXNgnW1E62TdFvpuspR7F2D03P3MR6mkOuSj4flRnD8nZi6KC31XQ1ET\
xeYm6QGBaY+3RQCGduDb9H582A5bHzjwZ3t8SY6GmNvwGfaX6x8YuE05+JIjyY1onGqG6bQs0Y6Nv0m8dyUzjA0d2odRycH/ATYO\
Y20AAADFAAQAAACEfwgS0QBBAAEAAFldAAAAZAVURmlsZR8vdG1wL3RtcC4zYnllc0lvemh3L3dzX3Qydy5yb290AAAAAAIAACn+\
AAQAANVofwgS0QArAAEAAAGdAAAAZAxSb29Xb3Jrc3BhY2UBdwF3AAAAmwAEAAAARn8IEtEAVQABAAABAgAAAGQKVFByb2Nlc3NJ\
RApQcm9jZXNzSUQwJDk5MjViNjY0LWVmN2YtMTFmMS1iYmJmLTAyMDAxMWFjYmVlZgAAAEsABAAAAAp/CBLRAEEAAQAAWiIAAABk\
BVRGaWxlHy90bXAvdG1wLjNieWVzSW96aHcvd3NfdDJ3LnJvb3QAAAEAAFptdzWUAA==\
";

const WS_SHAPES_B64: &str = "\
cm9vdAAA9h8AAABkAAAwYQAAMBMAAABOAAAAAQAAAGgEAAAAZQAACjUAACUAAAGIw/pC738R8ZjRAgARrL7vAAAAAAAAAAAAAAAA\
AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAKQABAAAAGB/CBKtAEQAAQAAAGQAAAAABVRGaWxlIi90bXAvdG1wLnRSaW5Fd3Vq\
a0Evd3Nfc2hhcGVzLnJvb3QAIi90bXAvdG1wLnRSaW5Fd3Vqa0Evd3Nfc2hhcGVzLnJvb3QAAAV/CBKtfwgSrgAAAN4AAABoAAAA\
ZAAAAAAAAC81AAGIw/pC738R8ZjRAgARrL7vAAAAAAAAAAAAAAAAAAAAmwAEAAAARn8IEq0AVQABAAABCAAAAGQKVFByb2Nlc3NJ\
RApQcm9jZXNzSUQwJDgzMjQ5MjVlLWVmN2YtMTFmMS05OGQxLTAyMDAxMWFjYmVlZkAAAEIAAUAAADwAAQABAAAAAAAAAAAKUHJv\
Y2Vzc0lEMCQ4MzI0OTI1ZS1lZjdmLTExZjEtOThkMS0wMjAwMTFhY2JlZWYAAAiSAAQAACXWfwgSrgBBAAEAAAGjAAAAZAxSb29X\
b3Jrc3BhY2UMd19jbXNfc2hhcGVzDHdfY21zX3NoYXBlc1pMCEgIANYlAHgB7VppaFxVFP7ubJk3U1ubNjVYmqSrbZXSRJFal7lt\
Wq12JcEKIp2+mXlJxibzxplpLWI1/hMXFMWlKir4S1H/CIpoqxURXBBrwVoQl19SVKpF/aMQOefe++bNdJakJqEuA3n3Lfeed5bv\
LPe8SCz9HFEJLIOAgP7NuD2ZHikmi0N23ilWXEigFeLex7Y/e+ru2b88eTSA2S8fPiWBmQiY1TRKdJ2CkOg6iWCZrgQCfPczWABm\
SnQ9MjY2Ntbnun2OPdy/d2RHZoDW3omwROeXfHwbQYnOR2FJ4EI/l5ERN+MM9+jB0O7g+R3P8BtCEq0x/YZN2WLp2r25NCRm/46A\
RPw+ohy3a1AeGkgWs4MRNRjKsbtofuxWpiwkYrt9vO+0C5CIbUVMwrqThLTyNN26jsmf72dc7Bf7DVHMo1mIMFH4z6IFehK9mZ8E\
ALFYIrpFv3KHXbBHnFIhmyaxIBHtIZEiX5HKIu/SysgTNQTLDyVTewYjajA8hF+m+eEHlMoAcUBCfD0KcY+E+IIkEotIIqF4/Ynp\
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\
7tld7O9jVHzVvxu0bTy7/ujxi307AOAuKsEyoDDFS/MALU2aViuuQkBgUmBB7kZeI9yPUgY8xiVeI4yzYrWnipSoOoy9OmmuyK7R\
jcnq2E5YCWQk11yVn3zKxbB18hevCtZjX+ykV9/3FCH7/g0RMi20KALkZgmMd78Bfb+kSNj3uTwJKcNysRNf7aqWM0Vdl5ucoplG\
kbl2kvM1FTa1KmDRw4bmj1h2XifZ+Q3SXKd1Bhk2sS5aYk17+CjWs9FHqlcJqW6GRNejRFW4Sxy2TkkRtgKZ+R4WXLaatoURVMfD\
2JPfaLYiSUHXkdFYmtYsiLtSkybeOMelcH/Bk/h3NIk/okm8qE/iStPxQhlgxmU2sGVw6mEpm6HAXdkpRGix7lTqwsdHMd5qQqJu\
LUhRltITagRp63OkTIgTdjO3NSMDV7B6SIN9KM3jqLkfZvUwSVydOspFgBualhPENYIZBQPD5u+VOC++iXVEX57BYx2hTmHEJzjm\
5mcUFhg+iDN4GJs5TGRNxQpDEFTVPHSgQWFEdM8pCJKog3YXgzw6FBoAhYYSMKoV02M66b4KY6+hrPie3RucYY0gSAmSCQMKP2B6\
vkX03JZwSREgW3cMu/z9mKAuGlB4nWn47TwNYyVxEXdvPu81auRrqOB3Jog5bNatsD5fD2RYv3HOOSNFRNe+q8wXPsVDLF0EMTnq\
UWGQJwikOm6TciIyghk6Z+TVsTbCD7iNwUh/D2DmeCv/MIE5QPyWVk8RGKykRa7qZcvedx8bhrtpyW/Vl3xzyfePeU7VDxr7HQ+j\
QvDmgR/jASE0r/+Pl/0n+WUfQBwMgJfYvH6MFI/KuR1KxseiK2VeeeydiXUtW6HkowMYBSkr2CJOs8bppBUCFP23H2VKdWODiym/\
D/EqTRP5Jol8W3Rk+s0l18che8jldzNo3elx0KOM6SHCdD9hmp4VQ4k3Pa516BxoZx4t8ZgP0ZhT7Zin7HiLvWCK6vdrrC5+mXgn\
LXgpAtxISSnLPW4Fc+QcHg0we4DhNQj/9y2/rs75dPajv8hM9Aox0ScI80f0dcNUQh7C3oSVKOmfVO6ym4oZC4k5SqfRdGVDehGx\
FO4eVvz9C/O//1/9ZsxT6Fr/I7asv0K4vUK4ZSodhk3LjZi9R2abaGEtV1huJANPhVSU603ZCmbzuP79/TrU/PW7Wx7ZY2mbmuHP\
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\
HVbwfGDEfg/8H1bw/1Nf6jcv7DLv3qkvdCoRQnXe0CRa78d5HjIs4sMNFDUS44kvSLWWu1J5YT6vMJ9nXmSE+uyh1QnAwaJ8D7F4\
EqluW/WL7fVczv9PO4HFI9P2JW4PliVO+oJ3TaGxWsm5yXF3vNRPTiGRo5x+PMHfzakfrM6PdZzyLjn9uGPfCP8CLQaBZ8fpHzOT\
fV1nsi+tTuNJbpkVTz0lavqkPRVVDHsFYyVaXijPd+e+ClVq48tf4v0C8Uhq685HB3JvrJVoJw/aY42+qYyov48w435U95PLmrmN\
TaPiwce3J9+8S/1IPY3dgM5apodvtFExCfRdjudEDjZQkBPVSAbTs7RIQQvfKT2i6H1XIonx7HADk/1bDQZOq3cY+KuOMJg9v8js\
+YrOnh9fnT1XbagVr03Kr2t8VWOFnZq/E4+BcQuM/32Zkfu8jtwLqyOXhkvSfl/cnSweOkVvzS93ieCXGMFXdQSf7xVB7IjQLX7q\
u92gB/8fJgfVagAAAN4ABAAAAJp/CBKuAEQAAQAALzUAAABkBVRGaWxlIi90bXAvdG1wLnRSaW5Fd3Vqa0Evd3Nfc2hhcGVzLnJv\
b3QAAAAAAgAACJIABAAAJdZ/CBKuAEEAAQAAAaMAAABkDFJvb1dvcmtzcGFjZQx3X2Ntc19zaGFwZXMMd19jbXNfc2hhcGVzAAAA\
mwAEAAAARn8IEq0AVQABAAABCAAAAGQKVFByb2Nlc3NJRApQcm9jZXNzSUQwJDgzMjQ5MjVlLWVmN2YtMTFmMS05OGQxLTAyMDAx\
MWFjYmVlZgAAAE4ABAAAAAp/CBKuAEQAAQAAMBMAAABkBVRGaWxlIi90bXAvdG1wLnRSaW5Fd3Vqa0Evd3Nfc2hhcGVzLnJvb3QA\
AAEAADBhdzWUAA==\
";

const WS_ANALYTIC_B64: &str = "\
cm9vdAAA9h8AAABkAAAyQwAAMfMAAABQAAAAAQAAAGwEAAAAZQAADXYAACOhAAGI9+Uy738R8ZjRAgARrL7vAAAAAAAAAAAAAAAA\
AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAKgABAAAAGJ/CBKuAEYAAQAAAGQAAAAABVRGaWxlJC90bXAvdG1wLnRSaW5Fd3Vq\
a0Evd3NfYW5hbHl0aWMucm9vdAAkL3RtcC90bXAudFJpbkV3dWprQS93c19hbmFseXRpYy5yb290AAAFfwgSrn8IEq4AAADcAAAA\
bAAAAGQAAAAAAAAxFwABiPflMu9/EfGY0QIAEay+7wAAAAAAAAAAAAAAAAAAAJsABAAAAEZ/CBKuAFUAAQAAAQwAAABkClRQcm9j\
ZXNzSUQKUHJvY2Vzc0lEMCQ4MzI0OTI1ZS1lZjdmLTExZjEtOThkMS0wMjAwMTFhY2JlZWZAAABCAAFAAAA8AAEAAQAAAAAAAAAA\
ClByb2Nlc3NJRDAkODMyNDkyNWUtZWY3Zi0xMWYxLTk4ZDEtMDIwMDExYWNiZWVmAAALzwAEAAA5En8IEq4APQABAAABpwAAAGQM\
Um9vV29ya3NwYWNlCndfYW5hbHl0aWMKd19hbmFseXRpY1pMCIkLABI5AHgB5Vt7jFRXGf/dee7OvtgVl4Vd9gkLWKC8S8G4pzxE\
q2lxSRH/mszOi7E7M5uZWURsZIkmmBiDCUkDpPyjpdFE1zaghKRaNWqoqaS1sdBE0vqHD/6ixNRVIa75vnPOnTuzd+7MLMOEZm8y\
996Ze7/vPL7f9zxnBB5vRYMABmHAgDoCXwmGUqHxr+YSYcutADpgfOtmb+r28fY7Z95yof1Hv7gtgFa4NCVdBTZ8B4bAhpNw53kK\
wMW/ptAIYJnA4MDs7OzsaDq9P5OO7I/EIDDYCp/AgBdegf5bcAv0/xKNAuiyds8bmxwf3yzPmm3fbXq77zozdwn0va6YPxFRvPsu\
E9feX/H5Ar3d+xzz7rHy9mcnk8GJSExfNf/lp4hi+bPM3yuw9PuK/65EbDKzLzSZzUJgKQ+86zy10XWCKLoOcRvLrG34JiKx4Fhc\
XXQLSxL0/pLPcgsegcA91cJoNDR+MJSBQOAWAgKBfTSPgZ30eqCD2S+ysjeOGkc1U3TSW/AxU1jvGrfSk8al/MQNGEcE/BHV5L5Q\
MhmCgP8ANeVL0nh8XyAC32qbOaPxxENJv7rqxr2PEYV3iRwRYNwQMP4xBePPAsb7NBRjLfE3+rmTMzac49SR4LN+ddWcSw8Lvcwr\
wG0agOtzAjC/wSVwX7TLqb9YYp1uC/QF0C0bXnwgFZo4cDidC+49mhuNxnaPp1NRATSLRuDpd6/vIiqDFc7UOgujiGi2fCOVIuV5\
7QP544i66u8COKgE90wqEUtnkrsSqVQiFSe6T3KPl/HIWwv7LbmO3DlLxzmxwmwyMvKzq5ceP7QoLIDtTFlgHpQhmHl5R5Eh4NE1\
BS+PEicB4x0l62tVyHpMyXps4cjanHe+KSvrPVPwkMkuL9nXbSR7pfPkI67mJ8tIdk8Zye5WeNudTmVz0jgZjxJSjDWkfwZK6nJS\
yTf58Mt3Beuyq4EHGUrl7lepR94vkDSbIvKFHpB6Wz4CxWbM6CwwY2SESlr2CmjXsVFYVWgOZEdkF8n8tIBcO9A2L7NWMFT1JVL0\
I8Pz7NmzIBMtj4BBRmsD9+8TfO5QvaQudQF570bGnZwKBS4MZ5qVTcrcyWiGhtAFeNl9yLOEnaR1TSvabUwlW9WhBg29C/CMRXMh\
PlkpPecUpWyP3RgWq562SUpXctKVnLRS+XJk7AUMHTwoc00/fZe6YHyGPK2xlnXIbaND5GEnUwn2tJOphKlDRV6PPK3F69HEFL9R\
W0AN8AR2FwMq79sW1R9En+I+SdEMq1B0kRSNOW9mZGDcIGRpYTVeZEh1sAFwW1TTWfHWc+xhUhlHJMwaL7LHJFUv5lW3eGLDlFX3\
5Dh1/GATT1TsYzRXsUXfITKi/Y5T9PDhqSNlfMwfVfTwe44eVrN+9PAM/5M1QysqN+xNTgbH4vJsSrdyE3mkQF+qihIpcLboGtHW\
Tar5kI0moXZSFUqYYpNFqr859pd904u/5hw5TF9ylmrDaSnVhm+TVP23SKr+myRV/yUbqWYT8eC4l8/lpeq7Tnx8r0m3LVMa3ytT\
MI4J+H5ILXmvkH31nqf3vDlur99qsxrDFM9kgmPx/J1u13OcqDxB5u4BWqcFjPcURq8zRrcyRh0ioPRYNpgd98flVXOu3JW39c7B\
WsUYt6Eti9OaR0D/NvFUW8DOqpTouLoCiOh7Z8C+cs8ZsMbWKfiOChjrOLxdRSDA/xg6hUl9OJgdD4775GUBivbtzXxoy4HqJi4j\
Jy6zACdu/lkBrhSYA+fgpCgAtKEtmxW0g0qAwMcALK5/QGeXFVCXirKCtl4yzg6RPQ2BIvtkNJTikwQdQJRtzynKHWTMsYXPukRI\
A+8CfNlEPBn6vLpYqduDMsKHHfViK/WopB61UnecUdSt2oXJvNAx2xtmi2RSUNDJpt78xeRR1tzXqHg18qCsvBlY0kzKIzLyg9O5\
V7/89f86W/npv5Wx8tUFmxSQZDgsmYfBsgkYK3biNrT1kqqgMkX+kLitRQpxH1L9u7NU0amDtYetvvJxUAGHKslA18NhSalLRZaU\
bIlZX7GrkdAQbC0pUTbryoydLeSBl7KkRG1acDvqLidLStRL9korXmUJOpYJhYNjcb+6Sow7Wt8ir1rjOl29dHtuZdJ5uaHq8oAu\
MVBcPvLNihLJD5x0Wy7sGDdU+vUmp1/rOf0aZH/4H47Qe63JXQNLNR5KmjcLR77FwXmZ5aQ6yPflQ87y5aLZMrbfXlorK/7MLWna\
RLQV+1Ub2jUc+Q1ZEUTejyp48lhKy9gAuutvv/dy3zbzeZ0qbVJ3unQRKL/Si+aBTDS2Ox2NPZXOJM0Kp0GmW9aMnmQ22/m8STGj\
cVmZ2dQ04R2YiMRo1ZvABBidXDN9ivnItaltilt3ETczNO1eDvTcRctAOB2NxRLhRDSVy1r6qOrHRfEsY8HRKpeWe+knZUvYPXWW\
sxQQS/TTPKkyF1mvJrWn1KSSaNt6i8WDKyyeYzKzEMBOtYT3RCZ+IJojMWrE2+za0DsI4EllozmS0MYpDO6sioja4zER+UoeUZ8a\
i4Yi7xAx25KoojoehSEUUFBYQM4dIOTQ8o9rGvCcA3w5RhIaL+o0DmgPAh1nBFremwJ+LtBynXaXNN+gGmDzq+Qmmk/buIlwKhek\
HSYN+ka7iSamaXpRT2HT82oK96cT2Ww6BYGmbxDbphZqInCH7gNXbZqgZZyJdCLboG90E41cCm38rW7CqC4vSQXDqZyXz5pj5cXF\
oWMF1YSqiuA2tPWKXcR6rSgWFNUiL9FsxZf0HSI6jnHMNv+17SUn3ybg/6uMW/w3uQi+k3TB/yihxe9jtOh6AzfsHw8lSa76Wl6y\
vpXEy9ciUQSQdLyzU3A9LeCdoda87YRQz4f0nucNbrNgi0dAFcLjoaTlVrfs/hPRuX/K/D3AyosCxmOqTlp2G0AwND5xOOSPy6vm\
WTlOh1fNH6c2tGVxWusiuBg28UQ3ovJKaTxIi9E+eVl4E6eVT02fgLFZYe4Rrs0z6nGP0Vy4OBgPJic3ePm88KatAG0cTlRcFhka\
LFA1ctylA6iiVNiGtmyBeTloowLQB6C/zuFWiW0n1KWissjwKjJ5qkys42aaG70gREMose2EaIdPqjKvXUmFhm677YQoV/1aUdpt\
O+mXlIXbTohq9V1FZcbdZkm4tDSLyspDxwA2nnN5lDWgNSori9UFSJaKXAtHP3JF7ZOzOvrbM9fe7Ty51tHRz7zd4OzoMXe2ymtJ\
aZmUp9VhNYHTcuT3Zw8AIKWuXiYWdubtfW3ooq4UaRahbOim0iw77RhU2jFn6YYopU7SyIuQSnPhbLtKz3npJ2UTxqE6z7MWiwDs\
EsYhOXemAzSxKXW7OGEcGuSEcUKnIvPI+OqXJkrgEARI+GRiyVhq02dJaGkvl4DHozK3PaFcSGa/7jv0wH0Jfq4sWRSoIRLKhYLp\
sax5I6dQsjKuEbSMq3aZrPETnjx6fkFVKs9TxI+7DEf+ywJ+x/HKPHbwO7ji0qAt/aSsGc//iaDiXewftV1nBsvyBQWOg9FwLp1h\
iOTSmShF6icYHidYfIXF5RIgKVMhMfcfbrwgTZQ24BbImgqrBEB/HKiKLdkFAZzVYMQp+wHu2MF/NeFRE8FhHuZBJguIBmlehC4c\
9rxBxx/EgHKeZF6ooRVyH4gYVs/XqO9r1XMTEzRk+nDn8uDSd4V72ySxfJfh1/3WF5/XP5oz5FTBKpxq2az75BQ2bhdwH2fl31VK\
+cOpnFT+cCpXoPzvMGDetFX+y3q+jR8r5b/AyxRuntYZSqFxzSZZqa6IU1qh5/PkQRiBj1p9RhqBwSlsfkbAWOas8XORUalqbv3e\
A9F4ZquUapNGIFZPYcs2AfQz9qTnN/KVMyKij70qFuXdWuvIRNynKpqdpXWVgoi1Jj/oDub/koR+uVhhjsEchH7n/zSMTPQAACOh\
AAQAAIUsfwgSrgBAAAEAAA12AAAAZAVUTGlzdAxTdHJlYW1lckluZm8SRG91Ymx5IGxpbmtlZCBsaXN0WkwIWCMALIUAeAHtfQuQ\
HNdxWO/t4Q5fEh/+wc8jSJN3IAESEA1KRx40hzt8TjzgwL0DQBGkhrM7b3cHmJ1ZzMze4cAfKImiaEq0RCmCRNOWHH8kOYptVcpR\
VLHLtvIphymVLZUTV+JUVCk5dCUpK4nLlBOVK0x1v56ZN3N7t7s4EGDZRhWAvdnb1/369f919xrw4hCsggJof3YZUPhn77zzzjuz\
M1EgrYYMJr2qDwYU/iGsMQCugQJ/oAAwMHvEakgbfvCtDz0MAAUDCs/QZ6fLp8aCwFrAz52CYhZEEcEZAK0MmH1WKPGpCUUD4Bj0\
GwB3JcAAYHB2unxKVqJN+6zQqYjS9PSs8OkJAOzTtkAvP7P193boz/r3jc3sVzhClAE8EwWOV0PQT0CfAXCcQN+pg15VxX1uUtCE\
Y0svcqqODABgDABu0AHlXw8iIR2vZgA8dR4KDxkAjxGcEsEROpyB6qwTuXI9A4rwh15gILkPnQc4aeBZ4HFdmyxfSCkITBw8rxvP\
A1wwoLApf0p9uBED4KUMsYj2swtNOiqX9lGlfdyXAAKANdVjnnOmJScnbuCttOjnLOk2AEB/nlz6z+tbXujUPGkLx4sMgMZ56Ksb\
AJLgmgR3SIe7qrrPicJry04kqo50bRFGVtQKxbwf2ABwdU8AcfNTipgw0Y6YzDhQiG4EIJRuUcSEa/PEVLsyYODLasGBC7TgTQny\
RYD1Jd8/4Qenw6ZVkfCTv9z1GgCsNmDgtFp1oJJfdT0f0fPnAb5jAMyT6DSILnuTpSGR0+2zdSnKVuiEouoHwhIeSi8LkRjCn+4V\
xHTDADCuHwW+ZilPHusiNZ/hEiWoYx7Kf0aqMgK9ymy1HHuLYhU8I7V1MTkBAHsBQCSg2rxYNXvs2OSEAZDVVgo0wv0KHcnrRI0P\
69RYbVZcKwxlOF6STT90Ij9YEH5VyEZZ2ra0Bb0tKr4td4rZuhMK24os0cD3A2E2WmFkirIUVScIIwAYBYDfbINh8ug6/WRHRsZ9\
WyJkA+D587AKxXSecD1DuI7quF5lWq47Pe9J+4hvy/D2KSeMEFcfH4mmXQ2F5dmi4jeavie9KGR8zifA27xYU/L9saA2I1GoQkbh\
NKEgCYUdOgprTNw+Ar4uCx0fhzIB2WwDKXm0oeT7U453Wtq4hgHwDxjspwnsSwR2Wge7yYzPY4LB398evIjqViSsQKYH6HhEGqZF\
b4g1GDFdydytIzZgzjlyPtwSY9PwbekKenZRABcY4BmixGmixPt0gGvN0LOaYd2Pwq0x0KYVWA0ZyUAk710U8DkG7hHwOgG/Xwe+\
zqxJTwlVeH0MvSY9GTgV1hwxz/VG53MMOSDILkF+QIe81gyjlr1w2LfDmwmwUxUz9MTyrJoMRMO3W668OOivZfTVzOwUaoxnSX/6\
hErGnq01SVPOyCi8/rDVRAFUqjMRpBCg8FcAcH/C8W1eXNuwmg+H5A3cm3wSFR1awVED4AWmyQLRJCREduk0WW1Kv2JV6nLrOP5L\
alyebUovdOZk7jgOtcEgeXR9yff3xx9Ux0srIhn+iI3eH5CNuj6BXwBINQf8k5v/+CPsT6FRu2AAXMgbKPIsDYDn2EDNEYHVWWfU\
3EYkRzkc911XViLH925LXyK11dtjQU3bY7KX+MVjz1XOxa/x/9g+FcGA4ga1qeIq2tSt+qYWAQdeqWhA379Te+v7bn5vAwjCAKjx\
3i6D33qOQQVERiWsH0h2AsqFOBo4XmSVXXnbpBfJoGpVFJs04+fLkbDQvPCv2pGwYAA8fR7W7EWDQdCVoch6X6brhNG1Y5WoZbkM\
RYSRH1g1yeKxrKe8eU5WIj94ODns7SgbyEMfNAA+ys7fOZKNiGRjv7751aY/7437XnTfAdeqiciPvc0FYQnETBkKf94LhROFouJ7\
EVrMnQCwmQHpe8+87i/7vovODLvws4TFEcLiZh2LVaQq1ky3AlIRuHgvIUKVd/kRWv8xWn9YX38QHYJS6fg1Y66bbIGsX6l0vOud\
IOM+ymI+mXNFCzk+AmYK5IGODi58n1d9k1a9IUG9CLB29mjgV2QYTk7APc+9vcDa4yusPb6Yl7BYe1xp9xbVxwdYfeyibW3Rt6Uc\
Ufj+kV88qXZUXK92VOzP7yjWGS0+5Qadco1OOWN1V1dnnYac8udv2nO/wHAmctA3d/15GYj37cZHaPd6jqCaDLhOgMuL2UsBPuzY\
WxqObbtS7NpDsGOIGHJQZJiRDu2Hq5KYLaz7AXp6n2aYLxLM5wnmgYSAALCJNnvIGfPs4zIIHd+7u+7U6mLX7hS0uEc8INDhF3Pq\
Vy4xQgd1hK6rjrt+5fSMPENIlWQogzlp30FY7REVfJPgi3uEOgsR8O8AwLpOumRDQqJK3QoMgHansl1HaH2C0JQ/v9H158X7NSwu\
CmadT+UpOpXH6VS26TBXVTHiuHqP8HxbCscW5YWInK3bMKDkvyiixNQaB0B2f5iT+KCSnsKDOeNbBGDjW5KWO3XcclsShn/9n16v\
BKkwyKrhnbwgxcmJObaIHtkkm3bx0/ou1ipjgsvfMlYOo8CqRCKQlrtjDoHZYs4KHLSW+gbi13+zv/ZW/Br/TxwKA8BlyDZBVvS7\
R4eM4fxYOVSb2pTAXg5ewXvhe+3gFcCA/jcUDfs/30axppsExrloQP8pRb3+cp56axCIAeDwHizawwmiXsaik7tXDseCWncb+MaR\
zVvbbQBD3FPMcGViuCcIWIZgq82m60eHHe/aw47nNFoNdPzwkQgsDz0IWM1/dRCZ1wO23yq7sgdo1tlrD1tnVwqtndXOCPAa2ts+\
xwu3HGlRGiHeW9nxUJNjTnTZXFhRpcAipqKeessw/IBJjH17Gh9UWkEgvUjQc8odxEnTHujpsN9j0emdpNPL+CWrzJbnRNcd8zD3\
5gexk6mg9ugENRmYbqUy5nHAdK2ydG8+itxBL1cM8zkm7BxtsEkbHMvIs1n1g4o80mpMetHdB/C18FoNjIMtFxOUshZYGLoIpyqq\
6IGGErNDXbuW/zwTkqqY7KiPCwcorG8QYl8gxJ7QEbvWDJuygs4+IuAH475XdWofOKJwSzDzA3QXq06txWjip5yqUyHSRZjmSrLp\
RidBu7rk+4oSChoYMDivFNSgTwoqDRuLHDaSHgFWEWsMGDyg9NPg3rx+QrcGt3ylHT8D4MqGXC+eh/5XKTGBFxPzdPaZxMQ6k1yT\
APMj11GM41eFehRLIOdSH8soytwPt5R8f2Z2qiSr437Li3C1NArDmK8LRCquI9VHE0TUo0uKyDeZIl8nafgloshJXRo2mikiM3Wr\
KUfDVjmUlDRV74QqDgzkmZYMI2mLEH9N2E4QLSjBbQZ+06qRMF8S6vWENDlBnZFW2vxdRPo056IqROknidKZPOhasxn4ZxeQWa6O\
WQ+fOElKDtXIkn/WlXy/JKt0TYjMzdkFn3wRi8Bl3IN1JobgY1EUOOXN+3zflZYnLPqxRY5p5/zbulBGnH/DzAI6rph1e55Bq+sT\
h0Dfq/PUBlMl7RTwTerep0fYm7Xcn1pNT/x9ia3PZ4nYrxAKGSW/Tpn1CWTSccpvIE87VbbqnpR2KAJZsdxKy7Uix6uJsqxYrVAK\
x2u22PqHmDPFm0u8DevaMHWBHInQxSNHH7845J5nyuk3KJns+RrTb8rgsG/LmwlBuhOUQpNxJAq6lx19sC1JZmpkZJoXVdlNupZc\
0nVYZVatMNo55mLkhi+FVcE8CAEWjidqMjpuuUPDdJeTylB3J7RcLoevFZM4BDjE6CqXkwvbUmksAixvMeBr3tfeRIoaAD/hGO4v\
81Y+juEcFj8VhcwQ71+ni99qM0kiqiT7CrKILgNTYZu66k9dFby6NgO2ghiDYkp/WWjXcM4yCekdL4qzlhswccQXvkV14ZuCSr2i\
o3YVnP/0N6cAYJUBRU/Rq1jN02sQVakBcOVi3uMsa0dISx2ik0p3pIhnzasovrdw7Syv3KSVT9HKD+s8sM6UQYC+bcuL7khDKHqI\
iq9hOR4qvcgXlOjuRpw5pOoCNqYNZB42PVwh7E/wvp+jfZ+lfX9I3/ca05M1gvy+dNeeROdkjpRY2So7rhM5coWYfJIxOU+YnCNM\
HtExQVcTL2fG/UZzN/5D981CPcSwh2IeDP2UljxqV0dGMHzH3532ejE4pzn+012PVPsAwFrT84NGCdMCW474QcNynXMq9opTBV3n\
3MGAgW+qyGXg6xS53JLsugiwKNCZ2PF5TIAVDBjA2OCCAQNBXlLjuoy/M1dD7fIfGV9x0JTNcKwcbh4rh77bipB1ZcXBXG9viqI7\
SCXpbi5J9INISC4K0udYIF4hgXiRBOJ4whqYtjZJ0+yfs1wSUBk8GF884dVS4LtKFaFa8qui2vLoZlNIdN0Vt1ZQnVEZWXem3gD4\
BLvlusbYp6O1xmzIqO7buybumSGBDZMUAEqpepNi/l0T8TsuX6IXv7Kku45J5pLvj1uRrPnBQi+Y7O6Iye7LhMmRjpgcWRkm7apa\
HtVPZ0NyOtNN6e3pcEJ+U3pCeliTtMLD6hqx3RM9IrbCs+sasSO9IrbCo3yDBe3zJP+vLpb/dabKp2FVyCgVqPjVfIpNRqrUzvFs\
Z86x8V5czxQqYbyICha8VPkCX6q8SlbrxoTLillJheCef/8d5YsXKspiFU7mLVbsi7/INwKqEkYVoEwkKwPANcq4x2pA3W5sS243\
VHiJ9ynC8Wx5dtnrlamDv/Cyrm/i6xUMTr7Nfvo3KYZQeR5TR2SLSaY+5AzpAT+YnN7LP6AXGNWlCK1GXBQjrFDwJ+4V5VYkPD/C\
xE8gbdKFk/dN72R/H7PiS/65UQvj2fVHj1/s3Q4A91IJlgGFCT6ah+lo0mu14hIEBCYFFuSu5jPCeJRuwGNc4jPCPCtWe6pMiarD\
2KOT5qrsGd2UnI7thJVARnLZU/nxKy6mrZM/8algPfblvvTq+54iZN+/IUKmhRZFgNwugfHuN6Dv5xQJ+z6XJyHdsFzui692VcuZ\
oq4NJl/RTKLIXDfO9zUVNrUqYdFDQPP7LDvfJtn5R6S5zugMss7EumiJNe3hY1jPRj9SvUpIdTMkuh5dVIU7xWHrtBRhK5CZ38OC\
y1bTtjCD6niYe/IbzVYkKek6NBxL07IFcVdr0sSBc1wK9ye8iT+kTfw+beKT+iauNh0vlAHeuEwHtgxOPyJlMxQYlZ1GhObrTqUu\
fHwrxlttSNStOSnKUnpCrSBtfY90E+KE3ext2czAVawe0mQfSvMoau5HWD2ME1enjnIR4Mam5QRxjWBGwcA681slvhdfyzqiL8/g\
sY5QXRhxB8fM7JTCAtMH8Q0e5mYOE1lTscIUBFU1r9nfoDQiuueUBEnUQbsXA7w6FBoAhYYSMKoV03M6aVyFuddQVnzP7g3OOo0g\
SAmSCQMKP2J6vkX03JpwSREgW3cMO/19eEFdNKDwbabhN/M0jJXEZYzefI41auRrqOR3Jom5zqxbYX22HsiwftOMc06KiF77rjJf\
+C42sXSRxOSsR4VBniSQqt0m5URkBDN0zslrYm2EP2AYg5n+HsDMcCj/CIHZT/yWVk8RGKykRa7qJWTve5ANw3105LfpR76p5PvH\
PKfqB419jodZIfjh/rexQQjN6//jY/9x/thXIQ4GwMtsXl8gxaPu3A4l62PRlTKvvPaOxLqWrVBy6wBmQcoKtoivWePrpEUCFP33\
v8qU6sYGF6/8HuVTmiTyjRP5NuvI9JtnXR+X7OEuv5tF606Pix5lTA8RpvsI07RXDCXe9LjWoXOinXm0xGt+iNacaMc8Zceb7wVT\
VL+/wuri54l30oKXIsBNdCllucetYIacw6MB3h5geg3Cv77111SfT2c/+ovMRJ8hJvoEYX5CPze8SshD2JOwEl36J5W77KbijYXE\
O0qn0XRlQ3oRsRRGD4v+/K75P/6v/jDmKXStf5Ut6y8Qbp8h3DKVDutMy42YvYemm2hhLVdYbiQDT6VUlOtNtxXM5nH9+/t1qPnX\
d7Y8ssfSNjXDnxEnKvnF/BkZyiE+KUEndXtCwCJAOwICbxt3+RdKzuG/5uU8NpGXUb1bfGn9YeJjdcNxR7IZUoLYCbWRO6G4Za6X\
NihUXG8qYsF3iFiL40HfC6PjVgB/9l8mfp371S4wkX42TyQKPK7cXQNu54e8nT+l7aTVVEWAm0u+PysbTdeK5FG8g+ZiBazy2wt3\
f2KHqZQ9rLwxAXNeY0GNoNyZyCddfFPcqJi3Q2PC7p96BCsakz+JNGJdn1D77L+h/bHFwIEXKRhQZN4uLuJtCl3fG4UzAWvAU6Rl\
niItk4l6iLLlkCh7Q46yif5LSKa/OHc/yXD8KKGmqqS9/nsGgF45lmlmG8AmARncqGUK6AHVGiIrKSeAzGkMYNH/XFQ6FtS2dwOz\
37SC2lYNIncerADmebaMZ0mjBETdcV2jrFf1AjNYuBwMT1ZFFLRk2i/ghFw4ENcKqY5CbGjuOhPdBQ50r78MDqryZgU4BEyHU0SH\
NvW/g6YTHmh5tohJoEQXT8ByPGyeFC6V0vSy83YRfaY+cRC5bCyobc1CpdaTuO2ka4CoDI+yMjy0hJJgOQJQstHV9X4f3jSfNKCv\
SoumFS9FgFsx1Z80Y6U6NqhhonMvjP7cJOYUCwb0oY2+YECfyNuQ2KHuWEJH4qRWvp1CeWmrfp1uG7+e+fqjr+tCqmuEK6OHTpwH\
0kPTxJeTJJ85b5jUDmLdsdgyq24eZ5Yv0dJTtHQmtL7atGWVLuGV5CGMroW6u9Upx9Pr6rhRzueByudlu4OUpUX+Aj5QZOOVm/BF\
7X2Xurew/3+yCf9zEqRFuzoa+DYWedzx+v7HMRAyoP93lND0/1ZeaOLS/I6lr1yaf9Su3p0Yz6MTB8S8E9UF3o6nd+Jhq9n0g0xS\
N5YWrjuJf0w6HFYZAO3qIjLdhoNmpRVNV6t3jrciv1oVaU8yxr9Bi2JvLLSyWxWE3kOI+jG+fHmamLxFTJ4qKFzLbNpV5JWkJx03\
v6gNftn7zA5KTjWpUxrr0+TEqNalzGXrekTjyIyMEJUh/AeNegaV/GFQw3znwiK9GZJa9TPNkHOsBDyij+oEHdHt/1WmPBvRzSEl\
lW+lfxG3+DEhOeRUheUt4LSHjsVvHJN/jCHrJ5Pp5rrKbIVyQlatlhsdlN72Y6EUtvpR+IGwHUwWlluYNpZz2JdAzeRYuN6Lnnqd\
FexrRIBPEYM8rhNgA9ZxUYUIprk/WJJVGUivIlUzCeW6yYEnV7MZSBVMI4UwL+lw0MvMizF2RzU9qIbhoEvYrkoh0y2xBotpqli6\
snkyxBqa6o5YZnurzYxYUPR+kN06HdahNUBAMzK6kY9lMUtSwA3Q5dQIMKDvI+w8HF9C5/lOGPoe/LL/NeyKxE7qe9lRuDOv82JH\
4T2g82wmpz4J6GqdnIWzqCtx4kc9UZptXiwboaqmcZr7YRL7fpjYN5vXa0gLS2NWDqpd0V6aHMCyDtPzS37Ls1UCuXtf4SSrghna\
hLpLSBvrAWAjVohHshId4YI13FB3rgiyGN5Wo396klgsLQDj8tP2/umMjPbCD/7t7+xh9/RW5rrrluK6JgeqddLxH6GjyPRYpDMP\
bphRfQRdBf08HyFhjr93St+jTmnfMeazw+1VGY6fmZERfGv1E2+rvFnfHcxUW/NMFd8dnWGmcoip1KSqTITIPj2unSY/aMxQJQm7\
EtbRXhzt+xf/WvsxcdgGDYDPMdBXCOgLxMklXXkh0AknmIxkYwTHrWm3FSXfP+BEcatOOlIHr3ukLWYnnICGM6jmDh0D9XroD17V\
H+rM3m7ETG7Qy5wVhEf8E7Xo5uNWEJIP67ciMS+dWh1bF5IWXVS8XRopA+AZdhIiUlAeEeT9OkEGzfka5kTv0JIzOaACfaRQRugj\
dXQBVE8LXR9sx+Lvf6k4q/jb7TlrrBwiAwAf6qABxdcUZxV/Js9ZcfV3RyPJM/nexVlfHQN6bH1+18aQOGx14ntsrEvJ2jPuFqAp\
dd14tjgLh49iZGRGzSvBD6vcHtlpPZ+4U+egVSby7tYJp4EzeHwvRA+SSghImFULaG9ce5a5Vq+Fz+iOQdPGLcqtyDzxgJXcrVA3\
3Iq1zbxv3DXu92f5buglUiELJDEP6vvdSPlTO6n/Dm+k4WQUVgR4TaSHYJ07sq5fdA+Ee6JQJy4EOc/k0FOdmeF2m82a65ctd7qM\
iUSsPQtvneGBWXga6l3hp293Q5zU6qPYTytBhoPtBZmVKoBSg12l3/qxmOqkAf02rZnOgSwCbC75/nHSt0gOOhz4vak/+hROwTSg\
f7dSEv3b80oizh4ssCU4Q8eo5otkFF/+6LcmOQTiKRYCZR90vR6//uyTby1ZuneCfWg995WOocQtkMzM071tb6JxRRW6AfBxFo9n\
iK7KoGSqZ64ycbYEHRglsrppIbqbq1oWn/nICN5oKUbIhP8vMx6qRkGVaeZygIhHtTdE7umAyIGW2w6ZjzIy54goarhXWoODBRNm\
xYp6Q+WuZVAZt6I2JDnBZkHnujQTRz0jYatxgjwK5OIeklFP8NL6zKcctZOlx60gwDukXtZvV4qT3nUDwJa4QFChT7kchLGJ4cRS\
uej/NcemfK+25wEzwnjqN9nP/RopnHQH3OaimwJgAccEPyoTTPCfyWubruP2v+0uyTHWeIfJzzxIVjNX5IReAh5Pb/ruJC+sR9hZ\
X8ekaYA2us29L/9lZuwLhPdnCe+ybu3XmzYGDNEClsEcmpl3okpd2L4YsuWwVYmcOSuKG+dVCaneVTtfl55wfQvzCsJSM1SbOM+i\
pySAz0xbI6ZNc8B8SZWzkrrGhGuemv8zzgIMMw/fnufhOGCzWIl9mJTYI0SKbELGnJMVXK1jS2hc+Klm0cTNoKsNgF9hV+bnid4X\
CIil03udqQpsUO0fmvTCyMKMJVeytgJFw7J0fa+Ghbo8ndbBiQZpUTcWv+LPPJ4VJ9B1FbiMlUOEi/nLLzCirxKinyREM5HkKrJz\
H9RQlIEU81KEdb/l2mI+cJAz0D91vMgXCS8MDQsnFBXLdaV9MZg9xZjpI7RzzcJUAUxNVZ33jbWC43XsI5zFumEZUNjGuc2iym2m\
KS0eV5X5ALz21bewfA/rMu7i4O3WPJfFc9+uXOtuFxcq5LnI9EIFf6ZycCIo664VXqi8xArteWIsFV/kYhv0FWSUDLrlKnjsb418\
UanLyulLg0q7qQ8ZVFYTj5dk9ab08oBKBVRLD5FnZfrgPCuds6R0VNdzJjMyiJ5TSVZva4tBSppu0GhXPG0AdKygWGMS0Y9b7q3j\
SP20iMQKxbx0XZxCgdUlvaj1wq8ptc5fKvBTiRIsAiw5mvbLb/63/80FmDwSvbBoJHr83QKXsbqvXZVqTiV58mx0jOr5ur5na+fi\
5wxSw8KJy52D7D0YZPO3EODc4XZzf0dGck/TGBxLZmf4uB4hK5x694V8OTRwNXOfAQVOvRcWpd7jEsy/27kspOtOputdRNfU0hQA\
NuqdINQcM/I4WTXMLvxYWRr4Ud7SxKRtnofdt2iFcNjtMUt2PFt4St0eG/F7AegVD7lnrlp2/v7ipg+L3Um9zDWV7LTpYxOCU/0f\
Cbzu5AKjmD9nh/AHRLI0xCsAYH6bImYrgG+0TmC6ZK0Bfb/Fzt8/zhMrDmA6dj0uGlJ5V5Iv0Toe0SLEYyWTUWqLYjIeb5k811Pl\
7UrqMqXZA2oMxo6ZhUZDRjiCnSZgCCsM/YpDvVhUAJKZ+ddbNPpZPsWXyUR/bLHvt9a0woXG/iCY8kem/HkROjZ1huDTdwup1xip\
nyGkPk5IzSRGg6J7RuqQ89AhHB57ObB6gp1RPTGQ0/xcHo+n3dEJzzaWYG3wf1S83v994vV01Eo8id2muqInnvlrNASrDOj/umL1\
/l/Ms3rXlcHvfl3RV9kH/DKd5ZfoLDM98uvVCB5VtvBg6vqkGVy8kKHqjYovq1WngpPnqLE6SCo5unEScYjR0rfIBsBrfMA622Xi\
oE0xqkmlyftSfKlLIq00WRbXjsyhVZd04cvni6OSrDyW/WCmAPMQK/TlP8rnqA9kTy/paRoQbhnzoNfElVEaDS4RFh2Hk20wsd9z\
ygqjcV9Wx2hEB7bjV9SUNKcqXJzIhXQRGnpi3goFVs65jmpwxZAax9N37eYuMfr6qK626Otd9lOlFl5cPNAGO8t1qVYrOcJQfddJ\
8qFeEHqZ9egLJHtPk+xN6QitNQNZaQX4dRKLkQlFFecn0zUXtv/iF4Th7XDyERdTn90XeHyUTfm59l7lPqfaCg5arTCE7749/nFO\
5Rxma74/r+Jia97Rq3z3VdzfwjIih6Vdv3bNVjSHTq1hTcVZyBWVR3UJDNuhV1gghR7lWWbDJrFhasALAKtLvn/QajQsOPAbJ9Gf\
xIQ4fsMaJsSNv+dAqDNb6GPks6nvGpFvxQfVVdFcWUbWynkCv2GOt/Uk6Uk1GX2jrif7Gq2VA8II8GHFfIUH2ocz3MgMex6dfECx\
X6Fj8/97QAFWmX7615gsUUe5Ei8EDNgsaWw23bYasPlE+n2WBqzD6qXpaom/JWqTAfAN+u3p8qn0Wx+/pJ/rp6KFphwNpGWL0G8F\
FTmOXxU3uk2VSqTO4jYRWUFNRku+zV9TMbrt5K4nt/Fao9vij41u469x2UZfMze67WnBD0arlhtK8ZB4dptA/lh7HsI9BhT6dCzf\
vvRY7tawzHxXm6Bv9dEQR6KmaD/hCSHIFx9KyyK34wUENkWO0OgNp6JG75gVSx8svX3vEA4kd+VOAjE8LJ6mFzubrbBulq3K6SG1\
zPBDzzI54AeKHPAnOjneXJYcY0Etxj5zWvRcO6YdD2gkmCWPNZ1wHK8wuk1/hl8RiGeH/Q5D/PWkYruIGs3p8ikxIuLtUdMZrjgs\
nhbpAjvHbHtI/fLwQyLeY+FePvLMV5C+A1DYcin2+dP6LuMBzBpSy+9UQ/6gjHASxdCweAhTwMlZJpvdmfzG3vtx4wl/jIyYjr9/\
zkeKnPTk/HT51JNiVISRPTLSsE5L/CqBMy358GyMXsooyeIaweBHzBRv6UzxHy4FsXbt2KORS02spmF/ij1U5yK+1qimP4wZRBvT\
LkaREEtPWx8ZqfjenAyihKDpgrhpUgtXbsvpdHVty/rDZMvpw963nH422XKhj0/5J/op/8VlOOUUGeqqa7tvfqfN5umdlVCAFnhP\
kYHa/9qSgd9pQwZ6ZyVkoAVSMvyQleSf6tyASnJ5YxAProuxz1iE9E3NLGjyjxqe5tULE9kujBcZ3aYN1Lo3N5dqm3C8ittCQ6GK\
rKdkzaos3KeGaWKdqXqws54YVTInFZzXIKxW5G/HsmzNmhBsVKjK9qL9FYJ+U1SsCFcUo8Je8KyGU1EmV62VQkTLWz41/BDmjVHT\
8MeGH8ouqe3qJP/Kjr0HZYQdVUPDqLKTp/EE8/wK2RldmmVPPpmsl4X+LPs/b/E5/+f8OX93WclPj7Kdn8aT1bbFXyY2uu2k7v+Q\
IUor0MYVUbfvvbzHHhO33clfzMlkuIWZpvN/OW7ucIIXAyP2e+D/sIL/X/pR//DSHvOuHfpBpxIh1LwETaL1mXwXIcMirtlTnZej\
iS9IJQQ7U3lhPq8wn2e+zAT12YeWJgDfdeXnCMWbSHXbkr/YXs/l/P90GlC8MoUv8YigLHHSL3nWFBqrlZybHE/ISv3kFBI5yumP\
J/l3c+oHi85iHae8Sx5btH3vEH8CLQaBZ8fpN5jJvqoz2etL03icx+bEW0+Jmr7Tnoqq/msRYyVaXijPd8feChUg4RdAxPEC8Uhi\
6+CLjPNndJw/tjTOS87GWbyJZX5V29UOzQjGa2Awi3dabzByn9eRe2lp5NIYetFYiXhpncbxFwK3+eXuECz8MkvWGzqCKFmvLI0k\
t+wvRih5IwW+Q4+ocqKjdYfHa2EEmfaMJ9xAsoHWXmwXHl5vLRU6czN4wivaYhhB5yy49u5OmphUkSqyRhjDD3XW//Qbmlp/tsuP\
dPw1fU3FSa8zJ72mH9SLSx9Se07CBtCY1p0YSf1uepS7lmR0+P81mkuJAAAA3AAEAAAAln8IEq4ARgABAAAxFwAAAGQFVEZpbGUk\
L3RtcC90bXAudFJpbkV3dWprQS93c19hbmFseXRpYy5yb290AAAAAAIAAAvPAAQAADkSfwgSrgA9AAEAAAGnAAAAZAxSb29Xb3Jr\
c3BhY2UKd19hbmFseXRpYwp3X2FuYWx5dGljAAAAmwAEAAAARn8IEq4AVQABAAABDAAAAGQKVFByb2Nlc3NJRApQcm9jZXNzSUQw\
JDgzMjQ5MjVlLWVmN2YtMTFmMS05OGQxLTAyMDAxMWFjYmVlZgAAAFAABAAAAAp/CBKuAEYAAQAAMfMAAABkBVRGaWxlJC90bXAv\
dG1wLnRSaW5Fd3Vqa0Evd3NfYW5hbHl0aWMucm9vdAAAAQAAMkN3NZQA\
";
