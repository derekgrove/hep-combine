//! Comprehensive verification suite for Wave 4 Combine parity expansion:
//! - `PDF-21`: New analytic PDFs (`RooLognormal`, `RooNovosibirsk`, `RooJohnson`, `RooExpPdf`,
//!   `RooPowerLawPdf`) with live ROOT 6.30.07 oracle checks, smooth limits, exact analytic
//!   gradients (`< 1e-7`), `PreparedPdf` batch parity (`< 1e-12`), and TOML/HS3 round-trip.
//! - `FastVerticalInterpHistPdf2` (+ `FastVerticalInterpHistPdf`, `VerticalInterpPdf`,
//!   `CMSHistSum`): live CMS Combine `text2workspace.py` end-to-end binary `.root` decode,
//!   compile, gradient audit, and fit parity vs binned `Model` (and live `combine`).
//! - `RooMultiVarGaussian`: correlated covariance/precision constraints, exact NLL & gradient,
//!   correlated pull recovery, TOML/HS3 round-trip, and live PyROOT binary `.root` decode.
//! - `WS-04`: `CMSHistFunc` horizontal morphing (`Integral` & `Moment` modes + layered vmorph).
//! - `WS-05`: Nested `RooMultiPdf` (direct nesting + `AddPdf`/`ProdPdf`/`ExtendPdf` wrapping).
//! - `WS-11`: `RooHistPdf` & `RooHistFunc` higher-order polynomial interpolation (`order = 2, 3`)
//!   verified against live ROOT 6.30.07 `RooDataHist::interpolateDim`.
//! - `WS-08` & `PAR-03` / `PAR-19`: Named ranges on `RooExtendPdf` / `RooAddPdf` and multi-range
//!   sideband blinded fits (`[100, 120] U [130, 160]`) across unbinned extended, unbinned
//!   non-extended, and `BinnedParametric` channels with blinding invariance proof.

#![allow(clippy::excessive_precision, clippy::approx_constant)]

mod common;
use common::assert_close;

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

use hep_combine::discrete::{fit_discrete, DiscreteModel, EnvelopeStrategy};
use hep_combine::fit::fit as fit_model;
use hep_combine::parametric::{
    fit_parametric, BinnedParametricData, MultiVarGaussianConstraint, ParamComponent,
    ParametricChannel, ParametricModel, UnbinnedDataset,
};
use hep_combine::pdfs::special::{adaptive_integrate, adaptive_integrate_vec, QuadConfig};
use hep_combine::pdfs::{
    ExpPdf, Gaussian, HistInterpolation, HistPdf, Johnson, Lognormal, Novosibirsk, ParamRef, Pdf,
    PowerLawPdf, PreparedPdf, PreparedScratch, VerticalInterpPdf,
};
use hep_combine::quiet;
use hep_combine::workspace::compile::{compile_workspace, CompileOptions};
use hep_combine::workspace::declarative::{
    export_declarative_toml, export_hs3_json, parse_declarative_toml, parse_hs3_json,
};
use hep_combine::workspace::graph::{
    RooBinning, RooDataHistDef, RooDataSetDef, RooFuncDef, RooModelConfigDef, RooPdfDef, RooVarDef,
    RooWorkspaceGraph,
};
use hep_combine::workspace::read_rooworkspace;

const COMBINE_BIN_DIR: &str = "/Users/derekgrove/Analysis/KU_SUSY_framework/combine/bin";

static TMP_COUNTER: AtomicU64 = AtomicU64::new(0);

struct TempDirGuard {
    path: PathBuf,
}

impl TempDirGuard {
    fn new(tag: &str) -> Self {
        let id = TMP_COUNTER.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!(
            "hep_combine_wave4_{tag}_{}_{id}",
            std::process::id()
        ));
        std::fs::create_dir_all(&path)
            .unwrap_or_else(|e| panic!("failed to create temp dir {}: {e}", path.display()));
        Self { path }
    }

    fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.path);
    }
}

fn central_fd<F: FnMut(&[f64]) -> f64>(params: &[f64], idx: usize, step: f64, mut f: F) -> f64 {
    let mut p_hi = params.to_vec();
    let mut p_lo = params.to_vec();
    p_hi[idx] += step;
    p_lo[idx] -= step;
    (f(&p_hi) - f(&p_lo)) / (2.0 * step)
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

/// Audit normalization (`== 1.0`), exact analytic gradients (`< 1e-7`), and `PreparedPdf`
/// batch parity (`< 1e-12`) for any 1D `Pdf`.
fn audit_1d_pdf_full(
    label: &str,
    pdf: &Pdf,
    params: &[f64],
    domain: &[(f64, f64)],
    xs: &[f64],
    bin_edges: &[f64],
) {
    let (lo, hi) = domain[0];
    let n_p = params.len();

    // 1. Numerical quadrature normalization == 1.0
    let norm_integral = adaptive_integrate(lo, hi, 1e-11, 1e-13, 18, |xv| {
        pdf.eval_norm(&[xv], domain, params).unwrap()
    })
    .unwrap_or_else(|e| panic!("{label}: quadrature normalization check failed: {e}"));
    assert_close(
        norm_integral,
        1.0,
        1e-8,
        1e-8,
        &format!("{label} integral==1"),
    );

    // 2. Analytic gradients vs central FD (< 1e-7)
    let x_pt = &[xs[xs.len() / 2]];
    let mut g_unnorm = vec![0.0; n_p];
    let _ = pdf.eval_unnorm_and_grad(x_pt, params, &mut g_unnorm);

    let mut g_int = vec![0.0; n_p];
    let _ = pdf
        .integral_and_grad(domain, params, &mut g_int)
        .unwrap_or_else(|e| panic!("{label} integral_and_grad failed: {e}"));

    let mut g_norm = vec![0.0; n_p];
    let _ = pdf
        .eval_norm_and_grad(x_pt, domain, params, &mut g_norm)
        .unwrap_or_else(|e| panic!("{label} eval_norm_and_grad failed: {e}"));

    let weights: Vec<f64> = (0..xs.len()).map(|i| 0.7 + 0.3 * (i as f64)).collect();
    let mut g_batch_unw = vec![0.0; n_p];
    let ll_unw = pdf
        .eval_log_norm_batch(&[xs], domain, params, None, &mut g_batch_unw)
        .unwrap_or_else(|e| panic!("{label} batch unw failed: {e}"));
    let mut g_batch_w = vec![0.0; n_p];
    let ll_w = pdf
        .eval_log_norm_batch(&[xs], domain, params, Some(&weights), &mut g_batch_w)
        .unwrap_or_else(|e| panic!("{label} batch w failed: {e}"));

    let (bin_probs, bin_grads) = pdf
        .bin_integrals_and_grad(bin_edges, params)
        .unwrap_or_else(|e| panic!("{label} bin_integrals_and_grad failed: {e}"));
    let prob_sum: f64 = bin_probs.iter().sum();
    assert_close(
        prob_sum,
        1.0,
        1e-10,
        1e-10,
        &format!("{label} sum(bin_probs)==1"),
    );

    for j in 0..n_p {
        let step = 1e-6 * params[j].abs().max(1.0);
        let fd_u = central_fd(params, j, step, |p| pdf.eval_unnorm(x_pt, p));
        assert_close(
            g_unnorm[j],
            fd_u,
            1e-7,
            1e-7,
            &format!("{label} unnorm grad[{j}]"),
        );

        let fd_i = central_fd(params, j, step, |p| pdf.integral(domain, p).unwrap());
        assert_close(
            g_int[j],
            fd_i,
            1e-7,
            1e-7,
            &format!("{label} int grad[{j}]"),
        );

        let fd_n = central_fd(params, j, step, |p| pdf.eval_norm(x_pt, domain, p).unwrap());
        assert_close(
            g_norm[j],
            fd_n,
            1e-7,
            1e-7,
            &format!("{label} norm grad[{j}]"),
        );

        let fd_bu = central_fd(params, j, step, |p| {
            pdf.eval_log_norm_batch(&[xs], domain, p, None, &mut [])
                .unwrap()
        });
        assert_close(
            g_batch_unw[j],
            fd_bu,
            1e-7,
            1e-7,
            &format!("{label} batch_unw grad[{j}]"),
        );

        let fd_bw = central_fd(params, j, step, |p| {
            pdf.eval_log_norm_batch(&[xs], domain, p, Some(&weights), &mut [])
                .unwrap()
        });
        assert_close(
            g_batch_w[j],
            fd_bw,
            1e-7,
            1e-7,
            &format!("{label} batch_w grad[{j}]"),
        );

        let b_mid = bin_probs.len() / 2;
        let fd_bin = central_fd(params, j, step, |p| {
            pdf.bin_integrals_and_grad(bin_edges, p).unwrap().0[b_mid]
        });
        assert_close(
            bin_grads[b_mid][j],
            fd_bin,
            1e-7,
            1e-7,
            &format!("{label} bin[{b_mid}] grad[{j}]"),
        );
    }

    // 3. PreparedPdf batch parity vs scalar eval_norm_and_grad (< 1e-12)
    let prep = PreparedPdf::new(pdf, domain, params, true)
        .unwrap_or_else(|e| panic!("{label} PreparedPdf::new failed: {e}"));
    let mut scratch = PreparedScratch::new(n_p);
    let mut scalar_ll_unw = 0.0;
    let mut scalar_ll_w = 0.0;
    let mut scalar_g_w = vec![0.0; n_p];
    let mut prep_g_w = vec![0.0; n_p];
    for (i, &xv) in xs.iter().enumerate() {
        let mut gs = vec![0.0; n_p];
        let p_scalar = pdf
            .eval_norm_and_grad(&[xv], domain, params, &mut gs)
            .unwrap();
        let mut gp = vec![0.0; n_p];
        let p_prep = prep
            .eval_scaled_and_accum_grad(&[xv], 1.0, &mut scratch, &mut gp)
            .unwrap();
        assert_close(
            p_prep,
            p_scalar,
            1e-12,
            1e-12,
            &format!("{label} PreparedPdf val[{i}]"),
        );
        for j in 0..n_p {
            assert_close(
                gp[j],
                gs[j],
                1e-12,
                1e-12,
                &format!("{label} PreparedPdf grad[{i},{j}]"),
            );
            scalar_g_w[j] += weights[i] * gs[j] / p_scalar;
            prep_g_w[j] += weights[i] * gp[j] / p_prep;
        }
        scalar_ll_unw += p_scalar.ln();
        scalar_ll_w += weights[i] * p_scalar.ln();
    }
    assert_close(
        ll_unw,
        scalar_ll_unw,
        1e-12,
        1e-12,
        &format!("{label} batch unw sum ll"),
    );
    assert_close(
        ll_w,
        scalar_ll_w,
        1e-12,
        1e-12,
        &format!("{label} batch w sum ll"),
    );
    for j in 0..n_p {
        assert_close(
            g_batch_w[j],
            scalar_g_w[j],
            1e-12,
            1e-12,
            &format!("{label} batch vs scalar grad[{j}]"),
        );
        assert_close(
            prep_g_w[j],
            scalar_g_w[j],
            1e-12,
            1e-12,
            &format!("{label} prep vs scalar grad[{j}]"),
        );
    }
}

fn audit_model_gradient(
    label: &str,
    model: &ParametricModel,
    params: &[f64],
    rtol: f64,
    atol: f64,
) {
    let (v0, grad) = model.nll_and_grad(params);
    assert!(v0.is_finite(), "{label}: NLL is non-finite ({v0})");
    assert_eq!(grad.len(), params.len());
    for j in 0..params.len() {
        if model.constant.contains(&j) {
            continue;
        }
        let mut h = 1e-5 * params[j].abs().max(1.0);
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
        let fd = central_fd(params, j, h, |p| model.nll(p));
        assert_close(
            grad[j],
            fd,
            atol,
            rtol,
            &format!("{label} grad[{}='{}']", j, model.names[j]),
        );
    }
}

fn roundtrip_toml_hs3_toml(toml_src: &str) -> RooWorkspaceGraph {
    let g1 = parse_declarative_toml(toml_src, None).expect("parse initial TOML");
    let hs3 = export_hs3_json(&g1).expect("export HS3");
    let g2 = parse_hs3_json(&hs3, None).expect("parse HS3");
    let toml2 = export_declarative_toml(&g2).expect("export TOML");
    parse_declarative_toml(&toml2, None).expect("re-parse exported TOML")
}

// =============================================================================
// 1. PDF-21: RooLognormal, RooNovosibirsk, RooJohnson, RooExpPdf, RooPowerLawPdf
// =============================================================================

#[test]
fn pdf21_new_analytic_pdfs_oracle_normalization_gradients_prepared_and_roundtrip() {
    // 1a. RooLognormal (RooFit (m0, k) and standard (mu, sigma) parameterizations)
    let ln_rf = Pdf::Lognormal(Lognormal {
        obs_idx: 0,
        m0: ParamRef::Param(0),
        k: ParamRef::Param(1),
        use_standard_parametrization: false,
    });
    let ln_std = Pdf::Lognormal(Lognormal {
        obs_idx: 0,
        m0: ParamRef::Param(0),
        k: ParamRef::Param(1),
        use_standard_parametrization: true,
    });
    // Live ROOT 6.30.07 oracle checks at x = 3.5, domain [0.5, 20.0], m0 = 4.0, k = 1.6
    let v_rf = ln_rf
        .eval_norm(&[3.5], &[(0.5, 20.0)], &[4.0, 1.6])
        .unwrap();
    assert_close(
        v_rf,
        2.3299646254626832e-01,
        1e-12,
        1e-12,
        "RooLognormal(rf) ROOT oracle",
    );
    let v_std = ln_std
        .eval_norm(&[3.5], &[(0.5, 20.0)], &[4.0, 1.6])
        .unwrap();
    assert_close(
        v_std,
        6.1924744301523546e-02,
        1e-12,
        1e-12,
        "RooLognormal(std) ROOT oracle",
    );

    audit_1d_pdf_full(
        "Lognormal(rf)",
        &ln_rf,
        &[4.0, 1.6],
        &[(0.5, 20.0)],
        &[1.2, 2.5, 3.5, 4.8, 7.2, 12.0],
        &[0.5, 2.0, 4.0, 8.0, 20.0],
    );
    audit_1d_pdf_full(
        "Lognormal(std)",
        &ln_std,
        &[1.4, 0.5],
        &[(0.5, 20.0)],
        &[1.2, 2.5, 3.5, 4.8, 7.2, 12.0],
        &[0.5, 2.0, 4.0, 8.0, 20.0],
    );

    // 1b. RooNovosibirsk (+ smooth limit tail -> 0 matching Gaussian)
    let novo = Pdf::Novosibirsk(Novosibirsk {
        obs_idx: 0,
        peak: ParamRef::Param(0),
        width: ParamRef::Param(1),
        tail: ParamRef::Param(2),
    });
    // Live ROOT 6.30.07 oracle check at x = 123.5, domain [100, 160], peak=125, width=2.5, tail=-0.25
    let v_novo = novo
        .eval_norm(&[123.5], &[(100.0, 160.0)], &[125.0, 2.5, -0.25])
        .unwrap();
    assert_close(
        v_novo,
        1.2632289231703422e-01,
        1e-11,
        1e-11,
        "RooNovosibirsk ROOT oracle",
    );

    audit_1d_pdf_full(
        "Novosibirsk(neg_tail)",
        &novo,
        &[125.0, 2.5, -0.25],
        &[(100.0, 160.0)],
        &[118.0, 122.0, 124.5, 126.0, 130.0, 136.0],
        &[100.0, 115.0, 123.0, 128.0, 140.0, 160.0],
    );
    audit_1d_pdf_full(
        "Novosibirsk(pos_tail)",
        &novo,
        &[125.0, 2.5, 0.15],
        &[(100.0, 140.0)],
        &[115.0, 120.0, 124.0, 125.5, 128.0, 132.0],
        &[100.0, 115.0, 123.0, 128.0, 134.0, 140.0],
    );
    // Smooth limit tail -> 0 matches Gaussian to < 1e-8!
    let gauss = Pdf::Gaussian(Gaussian {
        obs_idx: 0,
        mean: ParamRef::Param(0),
        sigma: ParamRef::Param(1),
    });
    for &tail in &[0.0_f64, 1e-9, -1e-9, 1e-6, -1e-6] {
        for &xv in &[118.0, 123.5, 125.0, 127.8, 133.0] {
            let vn = novo
                .eval_norm(&[xv], &[(100.0, 160.0)], &[125.0, 2.5, tail])
                .unwrap();
            let vg = gauss
                .eval_norm(&[xv], &[(100.0, 160.0)], &[125.0, 2.5])
                .unwrap();
            let tol = if tail == 0.0 {
                1e-12
            } else if tail.abs() <= 1e-8 {
                1e-7
            } else {
                1e-4
            };
            assert_close(
                vn,
                vg,
                tol,
                tol,
                &format!("Novosibirsk tail={tail} -> Gaussian at x={xv}"),
            );
        }
    }
    // Analytic gradient across tiny tail regime (|tail| <= 1e-4 Maclaurin branch)
    audit_1d_pdf_full(
        "Novosibirsk(tiny_tail)",
        &novo,
        &[125.0, 2.5, 2e-5],
        &[(100.0, 160.0)],
        &[120.0, 123.5, 125.0, 127.2, 131.0],
        &[100.0, 120.0, 125.0, 130.0, 160.0],
    );

    // 1c. RooJohnson (with and without mass_threshold)
    let john = Pdf::Johnson(Johnson {
        obs_idx: 0,
        mu: ParamRef::Param(0),
        lambda: ParamRef::Param(1),
        gamma: ParamRef::Param(2),
        delta: ParamRef::Param(3),
        mass_threshold: 105.0,
    });
    // Exact normalized density on [100, 160] with mass_threshold=105.0 (clamping lower integration
    // bound to mass_threshold = 105.0 so integral == 1.0): raw / (Phi(z_hi) - Phi(z_thresh))
    let v_john = john
        .eval_norm(&[126.2], &[(100.0, 160.0)], &[124.0, 3.2, -0.6, 1.8])
        .unwrap();
    assert_close(
        v_john,
        1.5840849989751518e-01,
        1e-12,
        1e-12,
        "RooJohnson exact threshold-norm",
    );
    // And when mass_threshold <= lo (e.g. domain [105, 160] or thresh <= 100), matches live ROOT 6.30.07 to 1e-12!
    let john_no_cut = Pdf::Johnson(Johnson {
        obs_idx: 0,
        mu: ParamRef::Param(0),
        lambda: ParamRef::Param(1),
        gamma: ParamRef::Param(2),
        delta: ParamRef::Param(3),
        mass_threshold: 0.0,
    });
    let v_john_root = john_no_cut
        .eval_norm(&[126.2], &[(100.0, 160.0)], &[124.0, 3.2, -0.6, 1.8])
        .unwrap();
    assert_close(
        v_john_root,
        1.5840847114614956e-01,
        1e-12,
        1e-12,
        "RooJohnson ROOT oracle",
    );
    assert_eq!(
        john.eval_norm(&[102.0], &[(100.0, 160.0)], &[124.0, 3.2, -0.6, 1.8])
            .unwrap(),
        0.0
    );
    audit_1d_pdf_full(
        "Johnson(thresh=105)",
        &john,
        &[124.0, 3.2, -0.6, 1.8],
        &[(105.0, 160.0)],
        &[115.0, 121.0, 124.5, 126.2, 130.0, 140.0],
        &[105.0, 120.0, 125.0, 132.0, 160.0],
    );

    // 1d. Combine RooExpPdf (shifted exponential exp(a1 * (x - offset)))
    let exp_pdf = Pdf::ExpPdf(ExpPdf {
        obs_idx: 0,
        a1: ParamRef::Param(0),
        offset: ParamRef::Param(1),
    });
    let v_exp = exp_pdf
        .eval_norm(&[120.0], &[(100.0, 160.0)], &[-0.04, 100.0])
        .unwrap();
    let expected_exp = (-0.04 * 20.0_f64).exp() / ((1.0 - (-0.04 * 60.0_f64).exp()) / 0.04);
    assert_close(
        v_exp,
        expected_exp,
        1e-13,
        1e-13,
        "RooExpPdf analytic check",
    );
    audit_1d_pdf_full(
        "ExpPdf",
        &exp_pdf,
        &[-0.04, 95.0],
        &[(100.0, 160.0)],
        &[103.0, 112.0, 124.0, 138.0, 152.0],
        &[100.0, 115.0, 130.0, 145.0, 160.0],
    );

    // 1e. Combine RooPowerLawPdf ((x - offset)^exponent with smooth p -> -1 limit)
    let pl_pdf = Pdf::PowerLawPdf(PowerLawPdf {
        obs_idx: 0,
        exponent: ParamRef::Param(0),
        offset: ParamRef::Param(1),
    });
    audit_1d_pdf_full(
        "PowerLawPdf(p=-2.3)",
        &pl_pdf,
        &[-2.3, 20.0],
        &[(100.0, 160.0)],
        &[104.0, 115.0, 125.0, 138.0, 154.0],
        &[100.0, 115.0, 130.0, 145.0, 160.0],
    );
    // Smooth limit as p -> -1 matches 1 / ((x - off) * ln((hi - off) / (lo - off)))
    let exact_m1 = |xv: f64, off: f64| 1.0 / ((xv - off) * ((160.0 - off) / (100.0 - off)).ln());
    for &p_val in &[-1.0_f64, -1.0 + 1e-8, -1.0 - 1e-8, -1.0 + 1e-6, -1.0 - 1e-6] {
        let vp = pl_pdf
            .eval_norm(&[125.0], &[(100.0, 160.0)], &[p_val, 20.0])
            .unwrap();
        let tol = if (p_val + 1.0).abs() <= 1e-7 {
            1e-8
        } else {
            1e-5
        };
        assert_close(
            vp,
            exact_m1(125.0, 20.0),
            tol,
            tol,
            &format!("PowerLawPdf p={p_val} -> -1"),
        );
    }
    audit_1d_pdf_full(
        "PowerLawPdf(p=-1.0)",
        &pl_pdf,
        &[-1.0, 20.0],
        &[(100.0, 160.0)],
        &[104.0, 115.0, 125.0, 138.0, 154.0],
        &[100.0, 115.0, 130.0, 145.0, 160.0],
    );

    // 1f. Declarative TOML <-> HS3 JSON round-trip + compile + fit for all 5 new analytic PDFs!
    let toml_all5 = r#"
[workspace]
name = "w_pdf21"

[[observable]]
name = "x"
value = 125.0
min = 100.0
max = 160.0

[[parameter]]
name = "m0"
value = 124.0
min = 105.0
max = 150.0
[[parameter]]
name = "k"
value = 1.08
min = 1.01
max = 2.0
[[parameter]]
name = "peak"
value = 125.0
min = 110.0
max = 140.0
[[parameter]]
name = "width"
value = 2.5
min = 0.5
max = 10.0
[[parameter]]
name = "tail"
value = -0.2
min = -1.5
max = 1.5
[[parameter]]
name = "jmu"
value = 124.5
min = 110.0
max = 140.0
[[parameter]]
name = "jlam"
value = 3.0
min = 0.5
max = 15.0
[[parameter]]
name = "jgam"
value = -0.4
min = -3.0
max = 3.0
[[parameter]]
name = "jdel"
value = 1.8
min = 0.3
max = 6.0
[[parameter]]
name = "a1"
value = -0.03
min = -0.2
max = -0.001
[[parameter]]
name = "off"
value = 50.0
constant = true
[[parameter]]
name = "pwr"
value = -2.5
min = -8.0
max = -0.2
[[parameter]]
name = "n1"
value = 20.0
min = 0.0
max = 200.0
[[parameter]]
name = "n2"
value = 20.0
min = 0.0
max = 200.0
[[parameter]]
name = "n3"
value = 20.0
min = 0.0
max = 200.0
[[parameter]]
name = "n4"
value = 20.0
min = 0.0
max = 200.0
[[parameter]]
name = "n5"
value = 20.0
min = 0.0
max = 200.0

[[pdf]]
name = "p_ln"
kind = "lognormal"
x = "x"
m0 = "m0"
k = "k"
use_standard_parametrization = false

[[pdf]]
name = "p_novo"
kind = "novosibirsk"
x = "x"
peak = "peak"
width = "width"
tail = "tail"

[[pdf]]
name = "p_john"
kind = "johnson"
x = "x"
mu = "jmu"
lambda = "jlam"
gamma = "jgam"
delta = "jdel"
mass_threshold = 95.0

[[pdf]]
name = "p_exp"
kind = "exp_pdf"
x = "x"
a1 = "a1"
m = "off"
offset = true

[[pdf]]
name = "p_pow"
kind = "power_law_pdf"
x = "x"
exponent = "pwr"
m = "off"
offset = true

[[pdf]]
name = "tot"
kind = "add"
pdfs = ["p_ln", "p_novo", "p_john", "p_exp", "p_pow"]
coeffs = ["n1", "n2", "n3", "n4", "n5"]
extended = true

[[dataset]]
name = "data_obs"
observables = ["x"]
rows = [[105.0], [112.0], [118.5], [122.0], [124.2], [125.1], [126.4], [129.0], [135.0], [144.0], [153.0]]

[model]
pdf = "tot"
data = "data_obs"
pois = ["n1"]
"#;
    let g_orig = parse_declarative_toml(toml_all5, None).expect("parse toml_all5");
    let g_rt = roundtrip_toml_hs3_toml(toml_all5);
    let c1 = compile_workspace(&g_orig, &CompileOptions::default()).expect("compile orig");
    let c2 = compile_workspace(&g_rt, &CompileOptions::default()).expect("compile rt");
    assert_close(
        c1.model.nll(&c1.model.initial),
        c2.model.nll(&c2.model.initial),
        1e-12,
        1e-12,
        "PDF-21 TOML<->HS3<->TOML round-trip NLL parity",
    );
    audit_model_gradient(
        "PDF-21 combined 5-PDF model",
        &c2.model,
        &c2.model.initial,
        1e-6,
        1e-7,
    );
}

// =============================================================================
// 2. LIVE Combine text2workspace.py FastVerticalInterpHistPdf2 End-to-End Parity
// =============================================================================

#[test]
fn live_combine_text2workspace_fast_vertical_interp_hist_pdf2_end_to_end_parity() {
    let t2w_bin = Path::new(COMBINE_BIN_DIR).join("text2workspace.py");
    let py_bin = Path::new(COMBINE_BIN_DIR).join("python3");
    let combine_bin = Path::new(COMBINE_BIN_DIR).join("combine");
    if !t2w_bin.exists() || !py_bin.exists() {
        eprintln!(
            "skipping live text2workspace.py test: {} or {} not present",
            t2w_bin.display(),
            py_bin.display()
        );
        return;
    }

    let tmp = TempDirGuard::new("t2w_fast_vi");
    let shapes_root = tmp.path().join("shapes.root");
    let card_path = tmp.path().join("card.txt");
    let ws_root = tmp.path().join("ws.root");

    // Step 1: Generate realistic 10-bin shape histograms (data_obs, sig, bkg + jes Up/Down)
    // WITHOUT autoMCStats so text2workspace.py emits FastVerticalInterpHistPdf2!
    let gen_script = format!(
        r#"
import ROOT
f = ROOT.TFile.Open({shapes:?}, "RECREATE")
def mk(name, vals):
    h = ROOT.TH1D(name, name, len(vals), 0.0, float(len(vals)))
    for i, v in enumerate(vals, start=1):
        h.SetBinContent(i, v)
        h.SetBinError(i, v**0.5 * 0.05)
    h.Write()

sig_nom  = [1.0, 2.5, 6.0, 14.0, 22.0, 18.0, 10.0, 4.5, 2.0, 1.0]
sig_up   = [0.8, 2.0, 5.0, 12.0, 21.0, 21.0, 13.0, 6.0, 2.8, 1.4]
sig_dn   = [1.3, 3.2, 7.5, 16.5, 22.5, 15.0,  7.5, 3.3, 1.5, 0.7]
bkg_nom  = [60.0, 54.0, 48.0, 42.0, 36.0, 31.0, 26.0, 22.0, 18.0, 15.0]
bkg_up   = [57.0, 52.5, 48.0, 43.0, 38.0, 33.5, 28.5, 24.5, 20.5, 17.5]
bkg_dn   = [63.0, 55.5, 48.0, 41.0, 34.0, 28.5, 23.5, 19.5, 15.5, 12.5]
# Observed counts corresponding approximately to r ~ 1.35, jes ~ +0.25, lumi ~ -0.1
data_obs = [61.0, 57.0, 56.0, 61.0, 66.0, 56.0, 41.0, 29.0, 22.0, 17.0]

mk("data_obs", data_obs)
mk("sig", sig_nom)
mk("sig_jesUp", sig_up)
mk("sig_jesDown", sig_dn)
mk("bkg", bkg_nom)
mk("bkg_jesUp", bkg_up)
mk("bkg_jesDown", bkg_dn)
f.Close()
"#,
        shapes = shapes_root.to_str().unwrap()
    );
    let out_py = Command::new(&py_bin)
        .args(["-c", &gen_script])
        .output()
        .expect("run Combine python3 to generate shapes.root");
    assert!(
        out_py.status.success(),
        "shape generation failed:\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&out_py.stdout),
        String::from_utf8_lossy(&out_py.stderr)
    );

    // Step 2: Write datacard WITHOUT autoMCStats
    let card_text = format!(
        "imax 1\njmax 1\nkmax *\n\
         shapes * ch1 {shapes} $PROCESS $PROCESS_$SYSTEMATIC\n\
         bin ch1\n\
         observation -1\n\
         bin ch1 ch1\n\
         process sig bkg\n\
         process 0 1\n\
         rate -1 -1\n\
         lumi lnN 1.05 1.05\n\
         jes shape 1.0 1.0\n",
        shapes = shapes_root.display()
    );
    std::fs::write(&card_path, &card_text).expect("write card.txt");

    // Step 3: Run live text2workspace.py (default physics model, no autoMCStats)
    let out_t2w = Command::new(&py_bin)
        .args([
            t2w_bin.to_str().unwrap(),
            card_path.to_str().unwrap(),
            "-o",
            ws_root.to_str().unwrap(),
        ])
        .output()
        .expect("run live text2workspace.py");
    assert!(
        out_t2w.status.success(),
        "text2workspace.py failed:\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&out_t2w.stdout),
        String::from_utf8_lossy(&out_t2w.stderr)
    );
    assert!(
        ws_root.exists(),
        "text2workspace.py did not produce ws.root"
    );

    // Step 4: Decode binary ws.root with hep-combine and assert FastVerticalInterpHistPdf nodes!
    let ws = read_rooworkspace(&ws_root, Some("w")).expect("read_rooworkspace on t2w ws.root");
    let fast_vi_names: Vec<&String> = ws
        .pdfs
        .iter()
        .filter_map(|(k, v)| matches!(v, RooPdfDef::FastVerticalInterpHistPdf { .. }).then_some(k))
        .collect();
    assert!(
        fast_vi_names.len() >= 2,
        "expected >= 2 decoded FastVerticalInterpHistPdf2 nodes (sig & bkg), got {:?} (all pdfs: {:?})",
        fast_vi_names,
        ws.pdfs.keys().collect::<Vec<_>>()
    );

    // Step 5: Compile, audit exact analytic gradient, and fit the decoded workspace!
    let compiled = compile_workspace(&ws, &CompileOptions::default())
        .expect("compile_workspace on live t2w FastVerticalInterpHistPdf2 workspace");
    audit_model_gradient(
        "live t2w FastVerticalInterpHistPdf2 workspace",
        &compiled.model,
        &compiled.model.initial,
        1e-6,
        1e-6,
    );
    let fit_ws = fit_parametric(&compiled.model, &[], None, &quiet)
        .expect("fit_parametric on live t2w workspace");
    assert!(fit_ws.converged, "workspace fit did not converge");
    let (r_ws, r_err_ws) = fit_val(&fit_ws, "r");
    let (lumi_ws, _) = fit_val(&fit_ws, "lumi");
    let (jes_ws, _) = fit_val(&fit_ws, "jes");

    // Step 6: Compare against hep-combine's native binned Model parsed from the exact same datacard!
    let (_dc, binned_model) =
        hep_combine::load(card_path.to_str().unwrap(), "120", &quiet).expect("hep_combine::load");
    let fit_binned = fit_model(&binned_model, &[], None, &quiet).expect("fit_model binned");
    assert!(fit_binned.converged, "binned fit did not converge");
    let (r_bin, r_err_bin) = fit_val(&fit_binned, "r");
    let (lumi_bin, _) = fit_val(&fit_binned, "lumi");
    let (jes_bin, _) = fit_val(&fit_binned, "jes");

    assert_close(
        r_ws,
        r_bin,
        2e-3,
        2e-3,
        "live t2w FastVerticalInterpHistPdf2 r vs binned Model",
    );
    assert_close(
        r_err_ws,
        r_err_bin,
        5e-3,
        5e-3,
        "live t2w r_err vs binned Model",
    );
    assert_close(
        lumi_ws,
        lumi_bin,
        5e-3,
        5e-3,
        "live t2w lumi pull vs binned Model",
    );
    assert_close(
        jes_ws,
        jes_bin,
        5e-3,
        5e-3,
        "live t2w jes pull vs binned Model",
    );

    // Compare profiled 2*DeltaNLL(r = 1.0) vs r_hat
    let fit_ws_r1 = fit_parametric(&compiled.model, &[("r".into(), 1.0)], None, &quiet).unwrap();
    let dnll2_ws = 2.0 * (fit_ws_r1.nll - fit_ws.nll);

    let fit_bin_r1 = fit_model(&binned_model, &[("r".into(), 1.0)], None, &quiet).unwrap();
    let dnll2_bin = 2.0 * (fit_bin_r1.nll - fit_binned.nll);
    assert_close(
        dnll2_ws,
        dnll2_bin,
        2e-3,
        2e-3,
        "live t2w 2*DeltaNLL(r=1) vs binned Model",
    );

    // Step 7: Also cross-check against live CMS Combine CLI when present!
    if combine_bin.exists() {
        let combine_lib_dir = Path::new(COMBINE_BIN_DIR).parent().unwrap().join("lib");
        let out_comb = Command::new(&combine_bin)
            .current_dir(tmp.path())
            .env("DYLD_LIBRARY_PATH", &combine_lib_dir)
            .args([
                "-M",
                "FitDiagnostics",
                ws_root.to_str().unwrap(),
                "--rMin",
                "-5",
                "--rMax",
                "10",
                "--cminDefaultMinimizerStrategy",
                "0",
            ])
            .output()
            .expect("run live combine FitDiagnostics");
        assert!(
            out_comb.status.success(),
            "live combine FitDiagnostics failed:\nstdout: {}\nstderr: {}",
            String::from_utf8_lossy(&out_comb.stdout),
            String::from_utf8_lossy(&out_comb.stderr)
        );
        let stdout = String::from_utf8_lossy(&out_comb.stdout);
        // Parse "Best fit r: <val>  -<lo>/+<hi>"
        let r_line = stdout
            .lines()
            .find(|l| l.contains("Best fit r:"))
            .unwrap_or_else(|| panic!("no 'Best fit r:' line in combine output:\n{stdout}"));
        let r_comb: f64 = r_line
            .split("Best fit r:")
            .nth(1)
            .unwrap()
            .split_whitespace()
            .next()
            .unwrap()
            .parse()
            .unwrap();
        assert_close(
            r_ws,
            r_comb,
            2e-3,
            2e-3,
            "live t2w FastVerticalInterpHistPdf2 r vs LIVE CMS Combine FitDiagnostics",
        );
    }
}

// =============================================================================
// 3. FastVerticalInterpHistPdf (log-morph), VerticalInterpPdf, and CMSHistSum
// =============================================================================

#[test]
fn fast_vertical_interp_log_morph_vertical_interp_pdf_and_cms_hist_sum() {
    // 3a. VerticalInterpPdf over analytic Gaussians: exact live Combine oracle parity!
    // Oracle values recorded from live Combine VerticalInterpPdf at x=7.0, th=0.5, region=1.0:
    //   g0(mu=5, s=1), g1(mu=5, s=2), g2(mu=5, s=0.5) on [0, 10]
    //   algo=0: norm = 0.091875710208
    //   algo=6: norm = 0.096404787510
    let mk_vip = |algo: i32| {
        Pdf::VerticalInterp(VerticalInterpPdf {
            obs_idx: 0,
            nominal: Box::new(Pdf::Gaussian(Gaussian {
                obs_idx: 0,
                mean: ParamRef::Param(0),
                sigma: ParamRef::Const(1.0),
            })),
            morphs: vec![(
                ParamRef::Param(1),
                Pdf::Gaussian(Gaussian {
                    obs_idx: 0,
                    mean: ParamRef::Param(0),
                    sigma: ParamRef::Const(2.0),
                }),
                Pdf::Gaussian(Gaussian {
                    obs_idx: 0,
                    mean: ParamRef::Param(0),
                    sigma: ParamRef::Const(0.5),
                }),
            )],
            quadratic_region: 1.0,
            quadratic_algo: algo,
            pdf_floor: 1e-15,
        })
    };
    let vip0 = mk_vip(0);
    let vip6 = mk_vip(6);
    let vip_log = mk_vip(-1);
    assert_close(
        vip0.eval_norm(&[7.0], &[(0.0, 10.0)], &[5.0, 0.5]).unwrap(),
        0.091875710208,
        1e-9,
        1e-9,
        "VerticalInterpPdf algo=0 live Combine oracle",
    );
    assert_close(
        vip6.eval_norm(&[7.0], &[(0.0, 10.0)], &[5.0, 0.5]).unwrap(),
        0.096404787510,
        1e-9,
        1e-9,
        "VerticalInterpPdf algo=6 live Combine oracle",
    );
    for (name, pdf) in [
        ("VerticalInterpPdf(algo=0)", &vip0),
        ("VerticalInterpPdf(algo=6)", &vip6),
        ("VerticalInterpPdf(algo=-1)", &vip_log),
    ] {
        audit_1d_pdf_full(
            name,
            pdf,
            &[5.0, 0.35],
            &[(0.0, 10.0)],
            &[2.0, 3.8, 5.0, 6.2, 7.8],
            &[0.0, 2.5, 5.0, 7.5, 10.0],
        );
    }

    // 3b. FastVerticalInterpHistPdf (smooth_algo = -1 log-morph) via TOML <-> HS3 round-trip
    let toml_fvi = r#"
[workspace]
name = "w_fvi_log"

[[observable]]
name = "x"
value = 5.0
min = 0.0
max = 10.0
nbins = 4

[[parameter]]
name = "theta"
value = 0.3
min = -4.0
max = 4.0
[[parameter]]
name = "rate"
value = 100.0
min = 1.0
max = 500.0

[[pdf]]
name = "tmpl"
kind = "fast_vertical_interp_hist"
x = "x"
edges = [0.0, 2.5, 5.0, 7.5, 10.0]
nominal = [0.08, 0.14, 0.12, 0.06]
coefs = ["theta"]
morph_diffs = [[0.02, 0.01, -0.01, -0.02]]
morph_sums = [[0.005, 0.004, 0.003, 0.002]]
smooth_region = 1.0
smooth_algo = -1

[[pdf]]
name = "ext"
kind = "extend"
pdf = "tmpl"
norm = "rate"

[[pdf]]
name = "c_theta"
kind = "gaussian"
x = "theta"
mean = 0.0
sigma = 1.0

[[pdf]]
name = "full"
kind = "prod"
pdfs = ["ext", "c_theta"]

[[data_hist]]
name = "data_obs"
observables = ["x"]
bin_edges = [[0.0, 2.5, 5.0, 7.5, 10.0]]
weights = [22.0, 36.0, 29.0, 13.0]

[model]
pdf = "full"
data = "data_obs"
pois = ["rate"]
"#;
    let g_fvi = roundtrip_toml_hs3_toml(toml_fvi);
    let c_fvi = compile_workspace(&g_fvi, &CompileOptions::default()).expect("compile fvi log");
    audit_model_gradient(
        "FastVerticalInterpHistPdf(algo=-1)",
        &c_fvi.model,
        &c_fvi.model.initial,
        1e-6,
        1e-6,
    );
    let fit_fvi = fit_parametric(&c_fvi.model, &[], None, &quiet).expect("fit fvi log");
    assert!(fit_fvi.converged);

    // 3c. CMSHistSum with 2 processes, vertical morphing (sum/diff ordering), and BB-lite binpars!
    let toml_sum = r#"
[workspace]
name = "w_cms_sum"

[[observable]]
name = "x"
value = 5.0
min = 0.0
max = 10.0
nbins = 4

[[parameter]]
name = "r"
value = 1.0
min = 0.0
max = 5.0
[[parameter]]
name = "one"
value = 1.0
constant = true
[[parameter]]
name = "jes"
value = 0.2
min = -4.0
max = 4.0
[[parameter]]
name = "mc_b0"
value = 0.0
min = -5.0
max = 5.0
[[parameter]]
name = "mc_b1"
value = 0.0
min = -5.0
max = 5.0

[[function]]
name = "sum_fn"
kind = "cms_hist_sum"
x = "x"
bin_edges = [0.0, 2.5, 5.0, 7.5, 10.0]
coeffpars = ["r", "one"]
morphpars = ["jes"]
binpars = ["mc_b0", "mc_b1"]
process_fields = [0, 1]
vmorph_fields = [2, 4]
storage = [
  [10.0, 20.0, 15.0, 5.0],
  [50.0, 40.0, 30.0, 20.0],
  [ 0.4,  0.2,  0.2, 0.1],
  [ 2.0,  1.0, -1.5, -0.5],
  [ 0.6,  0.4,  0.3, 0.2],
  [-3.0, -1.0,  2.0, 1.5]
]
bin_errors = [
  [2.0, 2.5, 2.0, 1.0],
  [4.5, 3.2, 2.2, 1.7]
]
vtype = [0, 0]
vsmooth_par = [1.0, 1.0]
bintypes = [[1], [1], [0], [0]]

[[pdf]]
name = "sum_pdf"
kind = "real_sum"
funcs = ["sum_fn"]
coeffs = []
extended = true

[[pdf]]
name = "c_jes"
kind = "gaussian"
x = "jes"
mean = 0.0
sigma = 1.0
[[pdf]]
name = "c_b0"
kind = "gaussian"
x = "mc_b0"
mean = 0.0
sigma = 1.0
[[pdf]]
name = "c_b1"
kind = "gaussian"
x = "mc_b1"
mean = 0.0
sigma = 1.0

[[pdf]]
name = "model_pdf"
kind = "prod"
pdfs = ["sum_pdf", "c_jes", "c_b0", "c_b1"]

[[data_hist]]
name = "data_obs"
observables = ["x"]
bin_edges = [[0.0, 2.5, 5.0, 7.5, 10.0]]
weights = [165.0, 180.0, 135.0, 70.0]

[model]
pdf = "model_pdf"
data = "data_obs"
pois = ["r"]
"#;
    let g_sum = roundtrip_toml_hs3_toml(toml_sum);
    let c_sum = compile_workspace(&g_sum, &CompileOptions::default()).expect("compile CMSHistSum");
    audit_model_gradient(
        "CMSHistSum + BB-lite",
        &c_sum.model,
        &c_sum.model.initial,
        1e-6,
        1e-6,
    );
    let fit_sum = fit_parametric(&c_sum.model, &[], None, &quiet).expect("fit CMSHistSum");
    assert!(fit_sum.converged);
    let (r_hat, _) = fit_val(&fit_sum, "r");
    // CMSHistSum stores densities; with bin_width=2.5, expected counts are 2.5*(r*sig + bkg)
    // so data_obs = [165, 180, 135, 70] corresponds to r = 1.6!
    assert_close(r_hat, 1.6, 5e-2, 5e-2, "CMSHistSum MLE r_hat");
}

// =============================================================================
// 4. RooMultiVarGaussian Correlated Constraint (Covariance, Precision, Live ROOT)
// =============================================================================

#[test]
fn multivar_gaussian_correlated_constraint_nll_grad_fit_and_live_root_decode() {
    // 3x3 correlated covariance matrix:
    // Sigma = [[1.0, 0.6, -0.3], [0.6, 1.5, 0.2], [-0.3, 0.2, 0.8]]
    let cov_flat = vec![1.0, 0.6, -0.3, 0.6, 1.5, 0.2, -0.3, 0.2, 0.8];
    let mvg_cov = MultiVarGaussianConstraint::from_covariance(
        "mvg_cov",
        vec![ParamRef::Param(0), ParamRef::Param(1), ParamRef::Param(2)],
        vec![0.0, 0.0, 0.0],
        &cov_flat,
    )
    .expect("from_covariance");

    // Verify exact inverse -> precision constructor produces identical NLL and gradient
    let mvg_prec = MultiVarGaussianConstraint::from_precision(
        "mvg_prec",
        vec![ParamRef::Param(0), ParamRef::Param(1), ParamRef::Param(2)],
        vec![0.0, 0.0, 0.0],
        &mvg_cov.precision,
    )
    .expect("from_precision");

    let theta = [0.7, -0.4, 0.9];
    let mut g_cov = vec![0.0; 3];
    let nll_cov = mvg_cov.nll_and_grad(&theta, true, &mut g_cov).unwrap();
    let mut g_prec = vec![0.0; 3];
    let nll_prec = mvg_prec.nll_and_grad(&theta, true, &mut g_prec).unwrap();
    assert_close(nll_cov, nll_prec, 1e-13, 1e-13, "MVG cov vs prec NLL");
    for j in 0..3 {
        assert_close(g_cov[j], g_prec[j], 1e-13, 1e-13, &format!("MVG grad[{j}]"));
        let fd = central_fd(&theta, j, 1e-6, |p| {
            mvg_cov.nll_and_grad(p, false, &mut []).unwrap()
        });
        assert_close(g_cov[j], fd, 1e-7, 1e-7, &format!("MVG grad[{j}] vs FD"));
    }

    // Declarative TOML <-> HS3 round-trip + compile + correlated pull recovery!
    // Counting-like Poisson observable coupled to nuis0 only, with strong positive correlation
    // rho = 0.8 between nuis0 and nuis1: pulling nuis0 upward MUST pull nuis1 upward by rho * pull(nuis0)!
    let toml_mvg = r#"
[workspace]
name = "w_mvg"

[[observable]]
name = "x"
value = 5.0
min = 0.0
max = 10.0

[[parameter]]
name = "nuis0"
value = 0.0
min = -5.0
max = 5.0
[[parameter]]
name = "nuis1"
value = 0.0
min = -5.0
max = 5.0

[[function]]
name = "yield_fn"
kind = "formula"
expression = "100.0 * exp(0.2 * @0)"
dependents = ["nuis0"]

[[pdf]]
name = "flat"
kind = "uniform"
observables = ["x"]

[[pdf]]
name = "ext"
kind = "extend"
pdf = "flat"
norm = "yield_fn"

[[pdf]]
name = "mvg"
kind = "multivar_gaussian"
x = ["nuis0", "nuis1"]
mu = ["0.0", "0.0"]
covariance = [[1.0, 0.8], [0.8, 1.0]]

[[pdf]]
name = "model_pdf"
kind = "prod"
pdfs = ["ext", "mvg"]

[[dataset]]
name = "data_obs"
observables = ["x"]
rows = [[1.0], [2.0], [3.0], [4.0], [5.0], [6.0], [7.0], [8.0], [9.0]]
weights = [15.0, 15.0, 15.0, 15.0, 15.0, 15.0, 15.0, 15.0, 20.0]

[model]
pdf = "model_pdf"
data = "data_obs"
pois = ["nuis0"]
"#;
    let g_mvg = roundtrip_toml_hs3_toml(toml_mvg);
    let c_mvg = compile_workspace(&g_mvg, &CompileOptions::default()).expect("compile MVG");
    assert_eq!(c_mvg.model.multivar_constraints.len(), 1);
    audit_model_gradient(
        "MVG correlated constraint model",
        &c_mvg.model,
        &[0.4, -0.2],
        1e-6,
        1e-7,
    );

    let fit_mvg = fit_parametric(&c_mvg.model, &[], None, &quiet).expect("fit MVG");
    assert!(fit_mvg.converged);
    let (n0_hat, _) = fit_val(&fit_mvg, "nuis0");
    let (n1_hat, _) = fit_val(&fit_mvg, "nuis1");
    // Because nuis1 enters ONLY the bivariate Gaussian with cov=[[1, 0.8], [0.8, 1]],
    // conditional MLE MUST satisfy nuis1_hat == 0.8 * nuis0_hat EXACTLY!
    assert!(
        n0_hat > 0.5,
        "expected positive pull on nuis0 from 140 vs 100 events, got {n0_hat}"
    );
    assert_close(
        n1_hat,
        0.8 * n0_hat,
        1e-6,
        1e-6,
        "correlated MVG conditional pull nuis1 == rho * nuis0",
    );

    // Optional live PyROOT RooMultiVarGaussian binary .root decode check!
    let py_bin = Path::new(COMBINE_BIN_DIR).join("python3");
    if py_bin.exists() {
        let tmp = TempDirGuard::new("pyroot_mvg");
        let root_path = tmp.path().join("mvg_ws.root");
        let script = format!(
            r#"
import ROOT
w = ROOT.RooWorkspace("w")
x = ROOT.RooRealVar("x", "x", 5.0, 0.0, 10.0)
a = ROOT.RooRealVar("a", "a", 0.5, -5.0, 5.0)
b = ROOT.RooRealVar("b", "b", -0.3, -5.0, 5.0)
ma = ROOT.RooRealVar("ma", "ma", 0.0)
mb = ROOT.RooRealVar("mb", "mb", 0.0)
cov = ROOT.TMatrixDSym(2)
cov[0][0] = 1.0
cov[0][1] = 0.6
cov[1][0] = 0.6
cov[1][1] = 2.0
mvg = ROOT.RooMultiVarGaussian("mvg", "mvg", ROOT.RooArgList(a, b), ROOT.RooArgList(ma, mb), cov)
u = ROOT.RooUniform("u", "u", ROOT.RooArgSet(x))
prod = ROOT.RooProdPdf("prod", "prod", ROOT.RooArgList(u, mvg))
ds = ROOT.RooDataSet("data_obs", "data_obs", ROOT.RooArgSet(x))
for xv in [2.0, 5.0, 8.0]:
    x.setVal(xv)
    ds.add(ROOT.RooArgSet(x))
getattr(w, "import")(prod)
getattr(w, "import")(ds)
w.writeToFile({out:?})
"#,
            out = root_path.to_str().unwrap()
        );
        let out = Command::new(&py_bin)
            .args(["-c", &script])
            .output()
            .expect("run pyroot mvg");
        assert!(
            out.status.success(),
            "PyROOT RooMultiVarGaussian generation failed:\n{}",
            String::from_utf8_lossy(&out.stderr)
        );
        let ws = read_rooworkspace(&root_path, Some("w")).expect("decode PyROOT MVG ws");
        assert!(
            matches!(ws.pdf("mvg"), Some(RooPdfDef::MultiVarGaussian { .. })),
            "expected decoded MultiVarGaussian, got {:?}",
            ws.pdf("mvg")
        );
        let compiled = compile_workspace(
            &ws,
            &CompileOptions {
                pdf_name: Some("prod".into()),
                data_name: Some("data_obs".into()),
                ..CompileOptions::default()
            },
        )
        .expect("compile decoded PyROOT MVG");
        assert_eq!(compiled.model.multivar_constraints.len(), 1);
        // Check exact quadratic form 0.5 * [0.5, -0.3] * [[1, 0.6], [0.6, 2]]^{-1} * [0.5, -0.3]^T
        // det = 2 - 0.36 = 1.64; inv = (1/1.64) * [[2, -0.6], [-0.6, 1]]
        // quad = 0.5 / 1.64 * (2*0.25 - 2*0.6*(0.5)*(-0.3) + 1*0.09) = 0.5 / 1.64 * (0.5 + 0.18 + 0.09) = 0.77 / 3.28
        let expected_c = 0.77 / 3.28;
        let got_c = compiled.model.multivar_constraints[0]
            .nll_and_grad(&[0.5, -0.3], false, &mut [])
            .unwrap();
        assert_close(
            got_c,
            expected_c,
            1e-12,
            1e-12,
            "live PyROOT RooMultiVarGaussian NLL",
        );
    }
}

// =============================================================================
// 5. WS-04: CMSHistFunc Horizontal Morphing (Integral & Moment + Layered Vmorph)
// =============================================================================

#[test]
fn ws04_cms_hist_func_horizontal_morphing_integral_and_moment_modes() {
    // 10 bins on [110, 140], anchor masses MH in [120.0, 125.0, 130.0].
    // Gaussian-shaped templates centered at each anchor mass, plus a vertical scale shift!
    let edges: Vec<f64> = (0..=10).map(|i| 110.0 + 3.0 * (i as f64)).collect();
    let mk_gauss_hist = |mu: f64, sigma: f64, scale: f64| -> Vec<f64> {
        let mut vals: Vec<f64> = (0..10)
            .map(|i| {
                let c = 0.5 * (edges[i] + edges[i + 1]);
                (-0.5 * ((c - mu) / sigma).powi(2)).exp()
            })
            .collect();
        let s: f64 = vals.iter().sum();
        for v in &mut vals {
            *v = (*v / s) * scale;
        }
        vals
    };

    let t120 = mk_gauss_hist(120.0, 2.8, 100.0);
    let t125 = mk_gauss_hist(125.0, 2.8, 100.0);
    let t130 = mk_gauss_hist(130.0, 2.8, 100.0);
    let t120_up = mk_gauss_hist(120.0, 3.2, 100.0);
    let t120_dn = mk_gauss_hist(120.0, 2.4, 100.0);
    let t125_up = mk_gauss_hist(125.0, 3.2, 100.0);
    let t125_dn = mk_gauss_hist(125.0, 2.4, 100.0);
    let t130_up = mk_gauss_hist(130.0, 3.2, 100.0);
    let t130_dn = mk_gauss_hist(130.0, 2.4, 100.0);
    // Asimov-like binned data peaking at MH = 123.5
    let data_123_5 = mk_gauss_hist(123.5, 2.8, 500.0);

    for (mode_name, htype) in [("Integral (htype=1)", 1_i32), ("Moment (htype=2)", 2_i32)] {
        let mut g = RooWorkspaceGraph {
            name: "w_hmorph".into(),
            title: "w_hmorph".into(),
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
        };
        g.variables.insert(
            "m".into(),
            RooVarDef {
                name: "m".into(),
                title: "m".into(),
                value: 125.0,
                min: 110.0,
                max: 140.0,
                error: 0.0,
                constant: false,
                bins: Some(RooBinning::Uniform {
                    nbins: 10,
                    lo: 110.0,
                    hi: 140.0,
                }),
            },
        );
        g.variables.insert(
            "MH".into(),
            RooVarDef {
                name: "MH".into(),
                title: "MH".into(),
                value: 125.0,
                min: 120.0,
                max: 130.0,
                error: 0.0,
                constant: false,
                bins: None,
            },
        );
        g.variables.insert(
            "res".into(),
            RooVarDef {
                name: "res".into(),
                title: "res".into(),
                value: 0.15,
                min: -3.0,
                max: 3.0,
                error: 0.0,
                constant: false,
                bins: None,
            },
        );
        g.variables.insert(
            "r".into(),
            RooVarDef {
                name: "r".into(),
                title: "r".into(),
                value: 5.0,
                min: 0.1,
                max: 20.0,
                error: 0.0,
                constant: false,
                bins: None,
            },
        );
        let bin_widths: Vec<f64> = edges.windows(2).map(|w| w[1] - w[0]).collect();
        g.functions.insert(
            "sig_hm".into(),
            RooFuncDef::CmsHistHorizontalMorph {
                x: "m".into(),
                bin_edges: edges.clone(),
                bin_widths,
                bin_errors: vec![0.0; 10],
                hmorph: "MH".into(),
                hpoints: vec![120.0, 125.0, 130.0],
                templates: vec![t120.clone(), t125.clone(), t130.clone()],
                vmorphs: vec!["res".into()],
                // Note: vmorph_templates stores (down, up) per grid point per vmorph!
                vmorph_templates: vec![
                    vec![(t120_dn.clone(), t120_up.clone())],
                    vec![(t125_dn.clone(), t125_up.clone())],
                    vec![(t130_dn.clone(), t130_up.clone())],
                ],
                htype,
                mtype: 0,
                vtype: 0,
                vsmooth_par: 1.0,
                divide_by_width: false,
            },
        );
        g.pdfs.insert(
            "sig_pdf".into(),
            RooPdfDef::RealSumPdf {
                funcs: vec!["sig_hm".into()],
                coeffs: vec!["r".into()],
                extended: true,
                do_floor: false,
            },
        );
        g.pdfs.insert(
            "c_res".into(),
            RooPdfDef::Gaussian {
                x: "res".into(),
                mean: "0.0".into(),
                sigma: "1.0".into(),
            },
        );
        g.pdfs.insert(
            "full".into(),
            RooPdfDef::ProdPdf {
                pdfs: vec!["sig_pdf".into(), "c_res".into()],
                conditional_obs: Vec::new(),
            },
        );
        g.data_hists.insert(
            "data_obs".into(),
            RooDataHistDef {
                name: "data_obs".into(),
                observables: vec!["m".into()],
                bin_edges: vec![edges.clone()],
                weights: data_123_5.clone(),
                sumw2: data_123_5.clone(),
                sum_entries: data_123_5.iter().sum(),
            },
        );
        g.model_configs.push(RooModelConfigDef {
            name: "ModelConfig".into(),
            pdf: Some("full".into()),
            observables: vec!["m".into()],
            pois: vec!["MH".into()],
            nuisances: vec!["res".into()],
            global_observables: Vec::new(),
        });

        // Round-trip through TOML & HS3
        let toml_out = export_declarative_toml(&g).expect("export hmorph TOML");
        let g_rt = roundtrip_toml_hs3_toml(&toml_out);
        let compiled = compile_workspace(&g_rt, &CompileOptions::default())
            .unwrap_or_else(|e| panic!("compile {mode_name} failed: {e}"));

        // Audit analytic gradient at an interior mass point MH = 123.2 (away from knots)
        let mut probe = compiled.model.initial.clone();
        let mh_idx = compiled.model.names.iter().position(|n| n == "MH").unwrap();
        probe[mh_idx] = 123.2;
        audit_model_gradient(mode_name, &compiled.model, &probe, 1e-4, 1e-4);

        // Mass-fit recovery of MH ~ 123.5
        let fit = fit_parametric(&compiled.model, &[], None, &quiet).expect("fit hmorph");
        assert!(fit.converged, "{mode_name}: fit did not converge");
        let (mh_hat, _) = fit_val(&fit, "MH");
        assert!(
            (mh_hat - 123.5).abs() < 0.35,
            "{mode_name}: expected MH_hat near 123.5, got {mh_hat}"
        );
    }
}

// =============================================================================
// 6. WS-05: Nested RooMultiPdf (Direct Nesting & AddPdf/ProdPdf Wrapping)
// =============================================================================

#[test]
fn ws05_nested_multipdf_direct_nesting_and_add_prod_wrapping() {
    // 6a. Direct nested RooMultiPdf inside RooMultiPdf MUST match an equivalent flat RooMultiPdf!
    let make_direct_nested_ws = |nested: bool| -> String {
        if nested {
            r#"
[workspace]
name = "w_nested_mp"

[[observable]]
name = "x"
value = 125.0
min = 100.0
max = 160.0

[[parameter]]
name = "r"
value = 1.0
min = -5.0
max = 10.0
[[parameter]]
name = "nbkg"
value = 120.0
min = 1.0
max = 500.0
[[parameter]]
name = "lam"
value = -0.03
min = -0.2
max = -0.001
[[parameter]]
name = "alpha"
value = -3.0
min = -10.0
max = -0.2
[[parameter]]
name = "b1"
value = 0.5
min = 0.01
max = 10.0

[[category]]
name = "inner_cat"
states = ["c0", "c1"]
index = 0
[[category]]
name = "outer_cat"
states = ["o0", "o1"]
index = 0

[[function]]
name = "nsig"
kind = "product"
factors = ["r", "20.0"]

[[pdf]]
name = "sig"
kind = "gaussian"
x = "x"
mean = 125.0
sigma = 2.0
[[pdf]]
name = "bkg_exp"
kind = "exponential"
x = "x"
lambda = "lam"
[[pdf]]
name = "bkg_pow"
kind = "power_law"
x = "x"
alpha = "alpha"
[[pdf]]
name = "bkg_bern"
kind = "bernstein"
x = "x"
coeffs = ["1.0", "b1"]

[[pdf]]
name = "inner_mp"
kind = "multipdf"
category = "inner_cat"
pdfs = ["bkg_exp", "bkg_pow"]
correction = 0.5

[[pdf]]
name = "outer_mp"
kind = "multipdf"
category = "outer_cat"
pdfs = ["inner_mp", "bkg_bern"]
correction = 0.5

[[pdf]]
name = "sig_ext"
kind = "extend"
pdf = "sig"
norm = "nsig"
[[pdf]]
name = "bkg_ext"
kind = "extend"
pdf = "outer_mp"
norm = "nbkg"

[[pdf]]
name = "tot"
kind = "add"
pdfs = ["sig_ext", "bkg_ext"]
coeffs = []
extended = true

[[dataset]]
name = "data_obs"
observables = ["x"]
rows = [
  [102.0], [104.5], [107.0], [109.5], [112.0], [114.5], [117.0], [119.5],
  [122.0], [123.8], [124.5], [125.0], [125.3], [126.1], [127.0], [129.0],
  [132.0], [136.0], [140.0], [145.0], [150.0], [155.0]
]
weights = [8.0, 7.5, 7.0, 6.5, 6.0, 5.5, 5.2, 5.0, 5.5, 8.0, 10.0, 11.0, 10.5, 8.0, 5.5, 4.2, 3.8, 3.3, 2.9, 2.5, 2.1, 1.8]

[model]
pdf = "tot"
data = "data_obs"
pois = ["r"]
"#
            .to_string()
        } else {
            r#"
[workspace]
name = "w_flat_mp"

[[observable]]
name = "x"
value = 125.0
min = 100.0
max = 160.0

[[parameter]]
name = "r"
value = 1.0
min = -5.0
max = 10.0
[[parameter]]
name = "nbkg"
value = 120.0
min = 1.0
max = 500.0
[[parameter]]
name = "lam"
value = -0.03
min = -0.2
max = -0.001
[[parameter]]
name = "alpha"
value = -3.0
min = -10.0
max = -0.2
[[parameter]]
name = "b1"
value = 0.5
min = 0.01
max = 10.0

[[category]]
name = "flat_cat"
states = ["f0", "f1", "f2"]
index = 0

[[function]]
name = "nsig"
kind = "product"
factors = ["r", "20.0"]

[[pdf]]
name = "sig"
kind = "gaussian"
x = "x"
mean = 125.0
sigma = 2.0
[[pdf]]
name = "bkg_exp"
kind = "exponential"
x = "x"
lambda = "lam"
[[pdf]]
name = "bkg_pow"
kind = "power_law"
x = "x"
alpha = "alpha"
[[pdf]]
name = "bkg_bern"
kind = "bernstein"
x = "x"
coeffs = ["1.0", "b1"]

[[pdf]]
name = "flat_mp"
kind = "multipdf"
category = "flat_cat"
pdfs = ["bkg_exp", "bkg_pow", "bkg_bern"]
correction = 0.5

[[pdf]]
name = "sig_ext"
kind = "extend"
pdf = "sig"
norm = "nsig"
[[pdf]]
name = "bkg_ext"
kind = "extend"
pdf = "flat_mp"
norm = "nbkg"

[[pdf]]
name = "tot"
kind = "add"
pdfs = ["sig_ext", "bkg_ext"]
coeffs = []
extended = true

[[dataset]]
name = "data_obs"
observables = ["x"]
rows = [
  [102.0], [104.5], [107.0], [109.5], [112.0], [114.5], [117.0], [119.5],
  [122.0], [123.8], [124.5], [125.0], [125.3], [126.1], [127.0], [129.0],
  [132.0], [136.0], [140.0], [145.0], [150.0], [155.0]
]
weights = [8.0, 7.5, 7.0, 6.5, 6.0, 5.5, 5.2, 5.0, 5.5, 8.0, 10.0, 11.0, 10.5, 8.0, 5.5, 4.2, 3.8, 3.3, 2.9, 2.5, 2.1, 1.8]

[model]
pdf = "tot"
data = "data_obs"
pois = ["r"]
"#
            .to_string()
        }
    };

    let c_nested = compile_workspace(
        &parse_declarative_toml(&make_direct_nested_ws(true), None).unwrap(),
        &CompileOptions::default(),
    )
    .expect("compile direct nested MultiPdf");
    let c_flat = compile_workspace(
        &parse_declarative_toml(&make_direct_nested_ws(false), None).unwrap(),
        &CompileOptions::default(),
    )
    .expect("compile flat MultiPdf");

    assert_eq!(c_nested.discrete_slots.len(), 1);
    assert_eq!(c_nested.discrete_slots[0].candidates.len(), 3);

    let dm_nested = DiscreteModel::from_compiled(&c_nested).expect("DiscreteModel nested");
    let dm_flat = DiscreteModel::from_compiled(&c_flat).expect("DiscreteModel flat");
    let fit_nested = fit_discrete(&dm_nested, &[], EnvelopeStrategy::Exhaustive, &quiet)
        .expect("fit_discrete nested");
    let fit_flat = fit_discrete(&dm_flat, &[], EnvelopeStrategy::Exhaustive, &quiet)
        .expect("fit_discrete flat");

    assert_close(
        fit_nested.penalized_nll,
        fit_flat.penalized_nll,
        1e-8,
        1e-8,
        "direct nested MultiPdf penalized_nll == flat MultiPdf",
    );
    let (r_nested, _) = fit_val(&fit_nested.best_fit, "r");
    let (r_flat, _) = fit_val(&fit_flat.best_fit, "r");
    assert_close(
        r_nested,
        r_flat,
        1e-6,
        1e-6,
        "direct nested MultiPdf best-fit r == flat",
    );

    // 6b. RooAddPdf wrapping a RooMultiPdf (fractional mixture inside ExtendPdf) + ProdPdf wrapping a RooMultiPdf
    let toml_wrapped = r#"
[workspace]
name = "w_add_mp"

[[observable]]
name = "x"
value = 125.0
min = 100.0
max = 160.0

[[parameter]]
name = "f_sig"
value = 0.15
min = 0.0
max = 1.0
[[parameter]]
name = "n_tot"
value = 140.0
min = 10.0
max = 500.0
[[parameter]]
name = "lam"
value = -0.03
min = -0.2
max = -0.001
[[parameter]]
name = "alpha"
value = -3.0
min = -10.0
max = -0.2

[[category]]
name = "bkg_cat"
states = ["e", "p"]
index = 0

[[pdf]]
name = "sig"
kind = "gaussian"
x = "x"
mean = 125.0
sigma = 2.0
[[pdf]]
name = "bkg_exp"
kind = "exponential"
x = "x"
lambda = "lam"
[[pdf]]
name = "bkg_pow"
kind = "power_law"
x = "x"
alpha = "alpha"

[[pdf]]
name = "bkg_mp"
kind = "multipdf"
category = "bkg_cat"
pdfs = ["bkg_exp", "bkg_pow"]
correction = 0.5

[[pdf]]
name = "mix"
kind = "add"
pdfs = ["sig", "bkg_mp"]
coeffs = ["f_sig"]
extended = false

[[pdf]]
name = "mix_ext"
kind = "extend"
pdf = "mix"
norm = "n_tot"

[[dataset]]
name = "data_obs"
observables = ["x"]
rows = [
  [104.0], [110.0], [116.0], [122.0], [124.5], [125.2], [126.0], [131.0], [140.0], [152.0]
]
weights = [15.0, 13.0, 11.0, 12.0, 18.0, 19.0, 15.0, 9.0, 7.0, 5.0]

[model]
pdf = "mix_ext"
data = "data_obs"
pois = ["f_sig"]
"#;
    let c_wrap = compile_workspace(
        &parse_declarative_toml(toml_wrapped, None).unwrap(),
        &CompileOptions::default(),
    )
    .expect("compile AddPdf-wrapped MultiPdf");
    assert_eq!(c_wrap.discrete_slots.len(), 1);
    assert_eq!(c_wrap.discrete_slots[0].candidates.len(), 2);
    let dm_wrap = DiscreteModel::from_compiled(&c_wrap).expect("DiscreteModel wrapped");
    let fit_wrap = fit_discrete(&dm_wrap, &[], EnvelopeStrategy::Exhaustive, &quiet)
        .expect("fit_discrete wrapped");
    assert!(fit_wrap.best_fit.converged);
    let (fsig_hat, _) = fit_val(&fit_wrap.best_fit, "f_sig");
    assert!(
        fsig_hat > 0.1 && fsig_hat < 0.6,
        "unexpected f_sig_hat={fsig_hat}"
    );
}

// =============================================================================
// 7. WS-11: RooHistPdf & RooHistFunc Higher-Order Interpolation (intOrder = 2, 3)
// =============================================================================

#[test]
fn ws11_hist_pdf_and_hist_func_higher_order_interpolation_order_2_3() {
    let edges = vec![0.0, 2.0, 4.0, 6.0, 8.0, 10.0];
    let weights = vec![10.0, 25.0, 40.0, 20.0, 15.0];

    // Live ROOT 6.30.07 exact RooDataHist::interpolateDim raw densities (weight / width)
    let root_o2: &[(f64, f64)] = &[
        (0.5, 4.296875),
        (1.5, 6.171875),
        (2.3, 9.021875),
        (3.7, 15.125),
        (5.0, 20.0),
        (6.4, 14.8375),
        (7.8, 8.1),
        (9.4, 7.3),
    ];
    let root_o3: &[(f64, f64)] = &[
        (0.5, 4.296875),
        (1.5, 6.46484375),
        (2.3, 9.49109375),
        (3.7, 16.02078125),
        (5.0, 20.0),
        (6.4, 13.35),
        (7.8, 8.38),
        (9.4, 7.3),
    ];

    for (order, expected) in [(2_usize, root_o2), (3_usize, root_o3)] {
        let hp = HistPdf {
            obs_idx: 0,
            bin_edges: edges.clone(),
            bin_contents: weights.clone(),
            interpolation: HistInterpolation::Polynomial(order),
        };
        hp.validate().expect("validate HistPdf Polynomial");
        for &(xv, want_raw) in expected {
            let got = hp.eval_unnorm_scalar(xv);
            assert_close(
                got,
                want_raw,
                1e-12,
                1e-12,
                &format!("HistPdf order={order} eval_unnorm({xv}) vs live ROOT"),
            );
        }
        // True integral of normalized PDF == 1.0 to < 1e-10!
        let pdf = Pdf::Hist(hp);
        let (area, _) = adaptive_integrate_vec(
            0.0,
            10.0,
            0,
            QuadConfig {
                rtol: 1e-11,
                atol: 1e-13,
                max_depth: 18,
            },
            &[1.0, 3.0, 5.0, 7.0, 9.0],
            |xv, _| pdf.eval_norm(&[xv], &[(0.0, 10.0)], &[]).unwrap(),
        )
        .expect("integrate HistPdf Polynomial");
        assert_close(
            area,
            1.0,
            1e-10,
            1e-10,
            &format!("HistPdf order={order} integral == 1"),
        );
    }

    // Exact reproduction of a quadratic polynomial f(x) = 2 + 0.5*x + 0.1*x^2 at interior points for order=2!
    let quad_edges: Vec<f64> = (0..=8).map(|i| i as f64).collect();
    let quad_f = |x: f64| 2.0 + 0.5 * x + 0.1 * x * x;
    let quad_weights: Vec<f64> = (0..8).map(|i| quad_f(i as f64 + 0.5)).collect();
    let hp_quad = HistPdf {
        obs_idx: 0,
        bin_edges: quad_edges,
        bin_contents: quad_weights,
        interpolation: HistInterpolation::Polynomial(2),
    };
    for &xv in &[1.7, 2.3, 3.85, 4.4, 5.9, 6.2] {
        assert_close(
            hp_quad.eval_unnorm_scalar(xv),
            quad_f(xv),
            1e-12,
            1e-12,
            &format!("HistPdf order=2 exact quadratic reproduction at x={xv}"),
        );
    }

    // RooHistFunc with interpolation_order = 2 inside RooRealSumPdf via compile_workspace
    let mut g = RooWorkspaceGraph {
        name: "w_hf_o2".into(),
        title: "w_hf_o2".into(),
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
    };
    g.variables.insert(
        "x".into(),
        RooVarDef {
            name: "x".into(),
            title: "x".into(),
            value: 5.0,
            min: 0.0,
            max: 10.0,
            error: 0.0,
            constant: false,
            bins: Some(RooBinning::Uniform {
                nbins: 5,
                lo: 0.0,
                hi: 10.0,
            }),
        },
    );
    g.variables.insert(
        "scale".into(),
        RooVarDef {
            name: "scale".into(),
            title: "scale".into(),
            value: 1.0,
            min: 0.1,
            max: 10.0,
            error: 0.0,
            constant: false,
            bins: None,
        },
    );
    g.data_hists.insert(
        "h_tmpl".into(),
        RooDataHistDef {
            name: "h_tmpl".into(),
            observables: vec!["x".into()],
            bin_edges: vec![edges.clone()],
            weights: weights.clone(),
            sumw2: weights.clone(),
            sum_entries: weights.iter().sum(),
        },
    );
    g.functions.insert(
        "hf2".into(),
        RooFuncDef::HistFunc {
            observables: vec!["x".into()],
            data_hist: "h_tmpl".into(),
            interpolation_order: 2,
            cdf_boundaries: false,
        },
    );
    g.pdfs.insert(
        "rs".into(),
        RooPdfDef::RealSumPdf {
            funcs: vec!["hf2".into()],
            coeffs: vec!["scale".into()],
            extended: true,
            do_floor: false,
        },
    );
    g.datasets.insert(
        "data_obs".into(),
        RooDataSetDef {
            name: "data_obs".into(),
            observables: vec!["x".into()],
            columns: vec![vec![1.2, 2.8, 4.5, 5.3, 6.9, 8.4]],
            cat_columns: Vec::new(),
            weights: Some(vec![20.0, 45.0, 70.0, 50.0, 30.0, 20.0]),
            sum_weights: 235.0,
            num_entries: 6,
        },
    );
    g.model_configs.push(RooModelConfigDef {
        name: "ModelConfig".into(),
        pdf: Some("rs".into()),
        observables: vec!["x".into()],
        pois: vec!["scale".into()],
        nuisances: Vec::new(),
        global_observables: Vec::new(),
    });
    let compiled = compile_workspace(&g, &CompileOptions::default()).expect("compile HistFunc o=2");
    audit_model_gradient(
        "RooHistFunc order=2 in RooRealSumPdf",
        &compiled.model,
        &[1.4],
        1e-6,
        1e-7,
    );
    let fit = fit_parametric(&compiled.model, &[], None, &quiet).expect("fit HistFunc o=2");
    assert!(fit.converged);
}

// =============================================================================
// 8. WS-08 & PAR-03 / PAR-19: Named Ranges & Sideband Blinded Fit Ranges
// =============================================================================

#[test]
fn par03_par19_ws08_named_ranges_and_blinded_sideband_fits() {
    // 8a. WS-08: RooExtendPdf(range_name="sig_win") & RooAddPdf(ref_coef_range_name="sig_win")
    // Verify exact range-scaled yield, gradient vs FD (< 1e-7), and MLE recovery!
    let toml_ws08_ext = r#"
[workspace]
name = "w_ws08_ext"

[[observable]]
name = "x"
value = 125.0
min = 100.0
max = 160.0
ranges = { sig_win = [120.0, 130.0] }

[[parameter]]
name = "n_in_win"
value = 50.0
min = 1.0
max = 500.0
[[parameter]]
name = "lam"
value = -0.025
min = -0.2
max = -0.001

[[pdf]]
name = "bkg"
kind = "exponential"
x = "x"
lambda = "lam"

[[pdf]]
name = "bkg_ext"
kind = "extend"
pdf = "bkg"
norm = "n_in_win"
range_name = "sig_win"

[[dataset]]
name = "data_obs"
observables = ["x"]
rows = [[105.0], [115.0], [125.0], [135.0], [145.0], [155.0]]
weights = [30.0, 24.0, 19.0, 15.0, 12.0, 9.0]

[model]
pdf = "bkg_ext"
data = "data_obs"
pois = ["n_in_win"]
"#;
    let g_ext = roundtrip_toml_hs3_toml(toml_ws08_ext);
    let c_ext =
        compile_workspace(&g_ext, &CompileOptions::default()).expect("compile WS-08 ExtendPdf");
    audit_model_gradient(
        "WS-08 ExtendPdf(range_name)",
        &c_ext.model,
        &[40.0, -0.025],
        1e-6,
        1e-7,
    );

    // At MLE for an extended exponential over [100, 160] with total weight W = 109.0:
    // n_in_win_hat MUST equal W * f_exp([120, 130] | [100, 160]; lam_hat)!
    let fit_ext = fit_parametric(&c_ext.model, &[], None, &quiet).expect("fit WS-08 ExtendPdf");
    assert!(fit_ext.converged);
    let (nwin_hat, _) = fit_val(&fit_ext, "n_in_win");
    let (lam_hat, _) = fit_val(&fit_ext, "lam");
    let exp_frac = ((lam_hat * 130.0).exp() - (lam_hat * 120.0).exp())
        / ((lam_hat * 160.0).exp() - (lam_hat * 100.0).exp());
    assert_close(
        nwin_hat,
        109.0 * exp_frac,
        1e-5,
        1e-5,
        "WS-08 ExtendPdf MLE n_in_win == N_tot * frac(sig_win)",
    );

    // WS-08 fractional RooAddPdf with ref_coef_range_name = "sig_win":
    let toml_ws08_add = r#"
[workspace]
name = "w_ws08_add"

[[observable]]
name = "x"
value = 125.0
min = 100.0
max = 160.0
ranges = { sig_win = [120.0, 130.0] }

[[parameter]]
name = "f_sig_win"
value = 0.5
min = 0.01
max = 0.99
[[parameter]]
name = "lam"
value = -0.02
min = -0.2
max = -0.001

[[pdf]]
name = "sig"
kind = "gaussian"
x = "x"
mean = 125.0
sigma = 2.0
[[pdf]]
name = "bkg"
kind = "exponential"
x = "x"
lambda = "lam"

[[pdf]]
name = "tot"
kind = "add"
pdfs = ["sig", "bkg"]
coeffs = ["f_sig_win"]
extended = false
ref_coef_range_name = "sig_win"

[[dataset]]
name = "data_obs"
observables = ["x"]
rows = [[105.0], [115.0], [123.5], [125.0], [126.5], [138.0], [152.0]]

[model]
pdf = "tot"
data = "data_obs"
pois = ["f_sig_win"]
"#;
    let g_add = roundtrip_toml_hs3_toml(toml_ws08_add);
    let c_add =
        compile_workspace(&g_add, &CompileOptions::default()).expect("compile WS-08 AddPdf");
    audit_model_gradient(
        "WS-08 AddPdf(ref_coef_range_name)",
        &c_add.model,
        &[0.4, -0.025],
        1e-6,
        1e-7,
    );

    // Undefined range name MUST still fail closed!
    let toml_undef =
        toml_ws08_ext.replace("sig_win = [120.0, 130.0]", "other_win = [120.0, 130.0]");
    let err_undef = compile_workspace(
        &parse_declarative_toml(&toml_undef, None).unwrap(),
        &CompileOptions::default(),
    )
    .expect_err("undefined range_name must fail closed");
    assert!(
        err_undef.contains("sig_win"),
        "error should name missing range: {err_undef}"
    );

    // 8b. PAR-03 / PAR-19: Sideband Blinded Fit [100, 120] U [130, 160] via TOML + HS3 round-trip
    // Proof: injecting a HUGE 500-event signal bump inside (120, 130) has ZERO effect (< 1e-12)
    // on NLL, gradient, fitted slope lambda, and fitted background yield nbkg!
    let base_events: Vec<f64> = vec![
        101.2, 103.8, 106.1, 108.9, 111.5, 114.2, 116.8, 119.1, // lo_sb [100, 120]
        131.4, 134.9, 138.7, 142.3, 146.5, 151.0, 155.4, 158.8, // hi_sb [130, 160]
    ];
    let base_weights: Vec<f64> = base_events
        .iter()
        .map(|&x| 25.0 * (-0.03 * (x - 100.0)).exp())
        .collect();

    let mut bumped_events = base_events.clone();
    let mut bumped_weights = base_weights.clone();
    // Inject +500 events right in the middle of the blind window (120, 130)!
    for &(bx, bw) in &[
        (122.0, 60.0),
        (123.5, 100.0),
        (125.0, 180.0),
        (126.5, 100.0),
        (128.0, 60.0),
    ] {
        bumped_events.push(bx);
        bumped_weights.push(bw);
    }

    // Test BOTH extended = true AND extended = false unbinned sideband fits via TOML <-> HS3!
    for &extended in &[true, false] {
        let make_sb_toml = |evts: &[f64], wgts: &[f64]| {
            let rows: Vec<String> = evts.iter().map(|v| format!("[{v:.4}]")).collect();
            let ws: Vec<String> = wgts.iter().map(|v| format!("{v:.6}")).collect();
            let pdf_block = if extended {
                r#"
[[pdf]]
name = "bkg"
kind = "exponential"
x = "x"
lambda = "lam"
[[pdf]]
name = "top"
kind = "extend"
pdf = "bkg"
norm = "nbkg"
"#
            } else {
                r#"
[[pdf]]
name = "top"
kind = "exponential"
x = "x"
lambda = "lam"
"#
            };
            format!(
                r#"
[workspace]
name = "w_sideband"

[[observable]]
name = "x"
value = 125.0
min = 100.0
max = 160.0
ranges = {{ lo_sb = [100.0, 120.0], hi_sb = [130.0, 160.0] }}

[[parameter]]
name = "lam"
value = -0.02
min = -0.2
max = -0.001
[[parameter]]
name = "nbkg"
value = 200.0
min = 1.0
max = 5000.0

{pdf_block}

[[dataset]]
name = "data_obs"
observables = ["x"]
rows = [{rows}]
weights = [{ws}]

[model]
pdf = "top"
data = "data_obs"
pois = ["lam"]
fit_ranges = ["lo_sb", "hi_sb"]
"#,
                rows = rows.join(", "),
                ws = ws.join(", "),
            )
        };

        let c_clean = compile_workspace(
            &roundtrip_toml_hs3_toml(&make_sb_toml(&base_events, &base_weights)),
            &CompileOptions::default(),
        )
        .expect("compile clean sideband");
        let c_bump = compile_workspace(
            &roundtrip_toml_hs3_toml(&make_sb_toml(&bumped_events, &bumped_weights)),
            &CompileOptions::default(),
        )
        .expect("compile bumped sideband");

        // Verify fit_ranges survived TOML -> HS3 -> TOML -> compile!
        let active_ranges = c_bump
            .model
            .fit_ranges_for(c_bump.model.channels[0].name())
            .expect("sideband fit_ranges must be propagated to ParametricModel");
        assert_eq!(active_ranges, &[(100.0, 120.0), (130.0, 160.0)]);

        // Audit exact analytic gradient of multi-range unbinned NLL vs central FD (< 1e-7)
        let probe = c_bump.model.initial.clone();
        audit_model_gradient(
            &format!("unbinned sideband extended={extended}"),
            &c_bump.model,
            &probe,
            1e-7,
            1e-7,
        );

        // NLL & gradient MUST be identical (< 1e-12) with vs without the 500-event bump!
        let (nll_clean, g_clean) = c_clean.model.nll_and_grad(&probe);
        let (nll_bump, g_bump) = c_bump.model.nll_and_grad(&probe);
        assert_close(
            nll_bump,
            nll_clean,
            1e-12,
            1e-12,
            &format!("sideband NLL blind invariance (extended={extended})"),
        );
        for j in 0..g_clean.len() {
            assert_close(
                g_bump[j],
                g_clean[j],
                1e-12,
                1e-12,
                &format!("sideband grad[{j}] blind invariance (extended={extended})"),
            );
        }

        // Fitted parameters MUST be identical (< 1e-10) with vs without the 500-event bump!
        let f_clean = fit_parametric(&c_clean.model, &[], None, &quiet).expect("fit clean sb");
        let f_bump = fit_parametric(&c_bump.model, &[], None, &quiet).expect("fit bump sb");
        assert!(f_clean.converged && f_bump.converged);
        let (lam_clean, _) = fit_val(&f_clean, "lam");
        let (lam_bump, _) = fit_val(&f_bump, "lam");
        assert_close(
            lam_bump,
            lam_clean,
            1e-10,
            1e-10,
            &format!("sideband fitted lam blind invariance (extended={extended})"),
        );
        if extended {
            let (nbkg_clean, _) = fit_val(&f_clean, "nbkg");
            let (nbkg_bump, _) = fit_val(&f_bump, "nbkg");
            assert_close(
                nbkg_bump,
                nbkg_clean,
                1e-8,
                1e-8,
                "sideband fitted nbkg blind invariance (extended=true)",
            );
        }

        // Prove unblinding DOES see the 500-event bump!
        let mut unblinded = c_bump.model.clone();
        unblinded.clear_fit_ranges(c_bump.model.channels[0].name());
        let f_unblind = fit_parametric(&unblinded, &[], None, &quiet).expect("fit unblinded");
        let (lam_unblind, _) = fit_val(&f_unblind, "lam");
        assert!(
            (lam_unblind - lam_bump).abs() > 1e-3,
            "unblinded fit should shift markedly with 500-event bump: blind={lam_bump}, unblind={lam_unblind}"
        );
    }

    // 8c. BinnedParametric sideband blinding invariance + exact analytic gradient audit!
    let bin_edges: Vec<f64> = (0..=12).map(|i| 100.0 + 5.0 * (i as f64)).collect();
    let clean_counts: Vec<f64> = (0..12)
        .map(|i| {
            let c = 102.5 + 5.0 * (i as f64);
            120.0 * (-0.03 * (c - 100.0)).exp()
        })
        .collect();
    let mut bump_counts = clean_counts.clone();
    // Bins 4 ([120, 125]) and 5 ([125, 130]) are inside the blind window!
    bump_counts[4] += 250.0;
    bump_counts[5] += 250.0;

    let make_binned_sb = |counts: Vec<f64>| -> ParametricModel {
        let mut m = ParametricModel::new();
        m.add_poi("lam", -0.02, (-0.2, -0.001)).unwrap();
        m.add_param("nbkg", 500.0, (1.0, 10000.0)).unwrap();
        m.add_channel(ParametricChannel::BinnedParametric {
            name: "ch_sb".into(),
            observable: "x".into(),
            bin_edges: bin_edges.clone(),
            components: vec![ParamComponent {
                name: "bkg".into(),
                pdf: Pdf::Exponential(hep_combine::pdfs::Exponential {
                    obs_idx: 0,
                    lambda: ParamRef::Param(0),
                }),
                yield_ref: ParamRef::Param(1),
                is_signal: false,
            }],
            data: BinnedParametricData::new("x", bin_edges.clone(), counts).unwrap(),
            masked: false,
        })
        .unwrap();
        m.add_named_range("x", "lo_sb", 100.0, 120.0).unwrap();
        m.add_named_range("x", "hi_sb", 130.0, 160.0).unwrap();
        m.set_fit_range_names("ch_sb", &["lo_sb", "hi_sb"]).unwrap();
        m
    };

    let mb_clean = make_binned_sb(clean_counts);
    let mb_bump = make_binned_sb(bump_counts);
    audit_model_gradient(
        "BinnedParametric sideband",
        &mb_bump,
        &[-0.025, 600.0],
        1e-7,
        1e-7,
    );

    let (bn_c, bg_c) = mb_clean.nll_and_grad(&[-0.025, 600.0]);
    let (bn_b, bg_b) = mb_bump.nll_and_grad(&[-0.025, 600.0]);
    assert_close(
        bn_b,
        bn_c,
        1e-12,
        1e-12,
        "BinnedParametric sideband NLL blind invariance",
    );
    for j in 0..2 {
        assert_close(
            bg_b[j],
            bg_c[j],
            1e-12,
            1e-12,
            &format!("BinnedParametric sideband grad[{j}]"),
        );
    }
    let fb_clean = fit_parametric(&mb_clean, &[], None, &quiet).unwrap();
    let fb_bump = fit_parametric(&mb_bump, &[], None, &quiet).unwrap();
    assert_close(
        fit_val(&fb_bump, "lam").0,
        fit_val(&fb_clean, "lam").0,
        1e-10,
        1e-10,
        "BinnedParametric sideband lam blind invariance",
    );
    assert_close(
        fit_val(&fb_bump, "nbkg").0,
        fit_val(&fb_clean, "nbkg").0,
        1e-8,
        1e-8,
        "BinnedParametric sideband nbkg blind invariance",
    );
    // Also check direct UnbinnedDataset constructor compiles and matches with set_fit_ranges
    let ds_check = UnbinnedDataset::from_1d("x", base_events).unwrap();
    assert_eq!(ds_check.num_events(), 16);
}
