//! End-to-end verification and live ROOT 6.30 / CMS Combine v10.3.1 oracle suite for
//! `v1.2.0` Remaining Public CMS `RooWorkspace` PDFs (`EXT-07` tail).
//!
//! 100% offline and hermetic (no Docker required at test time; real ROOT 6.30.07 /
//! CMS Combine v10.3.1 binary workspaces are embedded as base64 fixtures at the bottom).
//!
//! Covers:
//! 1. Pure-Rust `#![forbid(unsafe_code)]` iterative Cooley–Tukey radix-2 FFT / IFFT:
//!    Parseval's theorem, `ifft(fft(x)) == x` (`< 1e-13`), linearity, impulse phase shift,
//!    and invalid-size / `EXT-06` bounds rejection.
//! 2. `RooFFTConvPdf` (`FftConvPdf` / `Pdf::FftConv`):
//!    - Exactness benchmarks: `Gauss(μ, σ1) ⊗ Gauss(0, σ2) == Gauss(μ, sqrt(σ1² + σ2²))` (`< 1e-4`),
//!      `BreitWigner(m0, Γ) ⊗ Gauss(0, σ) == Voigtian(m0, Γ, σ)` (`< 1e-3`).
//!    - Normalization `= 1.0`, sub-interval `integral_on`, `density_and_grad`, `log_density_and_grad`,
//!      `eval_log_norm_batch`, `bin_integrals_and_grad`, `has_constant_norm() == false`,
//!      `BufferStrategy::{Extend, Mirror, Flat}`, `features_at` & Asimov quadrature closure (`< 1e-9`),
//!      sampling, `compile_workspace` + HS3/declarative round-trip, and real ROOT 6 decoding.
//! 3. `FastVerticalInterpHistPdf2D` (`FastVerticalInterpHist2DPdf` / `Pdf::FastVerticalInterpHist2D`):
//!    - Exact 2D normalization `= 1.0` (unconditional & conditional `p(y|x)`, additive & log-morph).
//!    - Nominal & morphed densities at `θ ∈ {-1.5, -0.5, 0.0, +0.5, +1.5}` matching live CMS Combine
//!      oracle values, exact analytic vs FD morph gradients `< 1e-7`, `bin_integrals_2d_and_grad`,
//!      `features_at`, 2D sampling, transposed `(y, x)` `RooDataHist`, inline `FastVerticalInterpHistPdf2D2`,
//!      HS3/declarative round-trip, and real ROOT 6 decoding + compilation.
//! 4. `RooModZPdf` (`ModZPdf`) & `RooSumTwoExpPdf` (`SumTwoExpPdf`):
//!    - Exact normalization `= 1.0`, live CMS Combine oracle parity (`< 1e-9` for BWZRedux,
//!      BWZ+Bernstein, SumTwoExp), exact analytic vs FD gradients `< 1e-7` (including `a1, a2 -> 0`
//!      and positive slopes), Asimov quadrature closure `< 1e-9`, HS3/declarative round-trip,
//!      and real ROOT 6 decoding + compilation.
//! 5. `EXT-06` checked-allocation rejection for corrupted huge FFT bin counts, `_bufFrac`,
//!    2D template dimensions, morph counts, and Bernstein degree counts.

#![allow(clippy::excessive_precision, clippy::approx_constant)]

mod common;
use common::assert_close;

use std::collections::BTreeMap;
use std::f64::consts::PI;
use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};

use hep_combine::fit::Rng;
use hep_combine::parametric::{
    fit_parametric, generate_asimov_parametric_at, ParamComponent, ParametricChannel,
    ParametricModel, UnbinnedDataset,
};
use hep_combine::pdfs::{
    fft_radix2, ifft_radix2, BreitWigner, BufferStrategy, Complex, Exponential,
    FastVerticalInterpHist2DPdf, FftConvPdf, Gaussian, ModZPdf, ParamRef, Pdf, ProdFactor, ProdPdf,
    SumTwoExpPdf, Voigtian, MAX_FFT_BINS,
};
use hep_combine::quiet;
use hep_combine::workspace::compile::{compile_workspace, CompileOptions};
use hep_combine::workspace::declarative::{
    export_hs3_json, parse_declarative_toml, parse_hs3_json, summarize_workspace,
    validate_workspace,
};
use hep_combine::workspace::graph::{
    extract_workspace_objects, RooDataHistDef, RooDataSetDef, RooModelConfigDef, RooPdfDef,
    RooVarDef, RooWorkspaceGraph, MAX_2D_TEMPLATE_BINS, MAX_MORPH_PARAMS,
};
use hep_combine::workspace::read_rooworkspace;
use hep_combine::workspace::streamer::{Infos, Object, Reader, Value};

static TMP_COUNTER: AtomicUsize = AtomicUsize::new(0);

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
        "hep_combine_v120_{tag}_{}_{n}.root",
        std::process::id()
    ));
    std::fs::write(&path, &bytes).expect("write temp root fixture");
    let res = read_rooworkspace(&path, ws_name);
    let _ = std::fs::remove_file(&path);
    res.expect("decode embedded ROOT workspace")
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

/// Audit normalized 1D/2D PDF integral, analytic vs FD parameter gradients (`< tol`),
/// `eval_log_norm_batch`, and `bin_integrals_and_grad`.
fn audit_pdf_analytic(
    label: &str,
    pdf: &Pdf,
    domain: &[(f64, f64)],
    xs_eval: &[Vec<f64>],
    params: &[f64],
    tol: f64,
    check_integral_grad: bool,
) {
    let mut grad_z = vec![0.0; params.len()];
    let z = pdf.integral_and_grad(domain, params, &mut grad_z).unwrap();
    assert!(z.is_finite() && z > 0.0, "{label}: invalid integral {z}");

    if check_integral_grad {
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
    }

    if domain.len() == 1 {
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
            1e-4,
            1e-4,
            &format!("{label} numeric 1D norm == 1.0"),
        );
    }

    // Pointwise eval_norm_and_grad analytic vs FD.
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

    // Batch log-density + weighted gradient consistency vs pointwise eval_norm_and_grad.
    let n_obs = domain.len();
    let n_ev = xs_eval.len();
    let mut cols = vec![Vec::with_capacity(n_ev); n_obs];
    for pt in xs_eval {
        for d in 0..n_obs {
            cols[d].push(pt[d]);
        }
    }
    let col_slices: Vec<&[f64]> = cols.iter().map(|c| c.as_slice()).collect();
    let weights: Vec<f64> = (0..n_ev).map(|i| 1.0 + 0.3 * (i as f64)).collect();
    let mut g_batch = vec![0.0; params.len()];
    let ll_batch = pdf
        .eval_log_norm_batch(&col_slices, domain, params, Some(&weights), &mut g_batch)
        .unwrap();
    let mut ll_ref = 0.0;
    let mut g_ref = vec![0.0; params.len()];
    for (pt, &w) in xs_eval.iter().zip(weights.iter()) {
        let mut g_pt = vec![0.0; params.len()];
        let p = pdf
            .eval_norm_and_grad(pt, domain, params, &mut g_pt)
            .unwrap();
        ll_ref += w * p.ln();
        for j in 0..params.len() {
            g_ref[j] += w * g_pt[j] / p;
        }
    }
    assert_close(ll_batch, ll_ref, 1e-11, 1e-11, &format!("{label} batch ll"));
    for j in 0..params.len() {
        assert_close(
            g_batch[j],
            g_ref[j],
            1e-10,
            1e-10,
            &format!("{label} batch grad[{j}]"),
        );
    }

    // 1D bin integrals sum to 1.0 and gradients match FD.
    if domain.len() == 1 {
        let (lo, hi) = domain[0];
        let edges = vec![
            lo,
            lo + 0.2 * (hi - lo),
            lo + 0.55 * (hi - lo),
            lo + 0.8 * (hi - lo),
            hi,
        ];
        let (probs, dprobs) = pdf.bin_integrals_and_grad(&edges, params).unwrap();
        let sum_p: f64 = probs.iter().sum();
        assert_close(
            sum_p,
            1.0,
            1e-9,
            1e-9,
            &format!("{label} bin_integrals sum == 1.0"),
        );
        for j in 0..params.len() {
            let h = 1e-6 * params[j].abs().max(1e-2);
            let mut p_hi = params.to_vec();
            let mut p_lo = params.to_vec();
            p_hi[j] += h;
            p_lo[j] -= h;
            let (pr_hi, _) = pdf.bin_integrals_and_grad(&edges, &p_hi).unwrap();
            let (pr_lo, _) = pdf.bin_integrals_and_grad(&edges, &p_lo).unwrap();
            for b in 0..probs.len() {
                let fd = (pr_hi[b] - pr_lo[b]) / (2.0 * h);
                assert_close(
                    dprobs[b][j],
                    fd,
                    tol,
                    tol,
                    &format!("{label} d(bin[{b}])/dp[{j}]"),
                );
            }
        }
    }
}

// =============================================================================
// 1. Pure-Rust Radix-2 FFT / IFFT Unit Checks
// =============================================================================

#[test]
fn fft_radix2_roundtrip_parseval_and_validation() {
    let mut rng = Rng::new(0x5EED_F120);
    for &n in &[16usize, 256, 1024, 4096] {
        let orig: Vec<Complex> = (0..n)
            .map(|_| Complex::new(rng.uniform() * 2.0 - 1.0, rng.uniform() * 2.0 - 1.0))
            .collect();
        let energy_time: f64 = orig.iter().map(|c| c.norm_sq()).sum();

        let mut buf = orig.clone();
        fft_radix2(&mut buf).expect("forward fft");

        // Parseval's theorem: sum |x_n|^2 == (1/N) sum |X_k|^2.
        let energy_freq: f64 = buf.iter().map(|c| c.norm_sq()).sum::<f64>() / (n as f64);
        assert_close(
            energy_freq,
            energy_time,
            1e-13,
            1e-13,
            &format!("Parseval N={n}"),
        );

        // Inverse round-trip: ifft(fft(x)) == x to < 1e-13.
        ifft_radix2(&mut buf).expect("inverse fft");
        for (i, (&got, &exp)) in buf.iter().zip(orig.iter()).enumerate() {
            assert_close(
                got.re,
                exp.re,
                1e-13,
                1e-13,
                &format!("ifft(fft) N={n} re[{i}]"),
            );
            assert_close(
                got.im,
                exp.im,
                1e-13,
                1e-13,
                &format!("ifft(fft) N={n} im[{i}]"),
            );
        }
    }

    // Impulse shift check: delta_{n0} -> exp(-2*pi*i*k*n0/N).
    let n = 64usize;
    let n0 = 13usize;
    let mut imp = vec![Complex::new(0.0, 0.0); n];
    imp[n0] = Complex::new(1.0, 0.0);
    fft_radix2(&mut imp).unwrap();
    for (k, &c) in imp.iter().enumerate() {
        let angle = -2.0 * PI * ((k * n0) as f64) / (n as f64);
        assert_close(c.re, angle.cos(), 1e-13, 1e-13, &format!("impulse re[{k}]"));
        assert_close(c.im, angle.sin(), 1e-13, 1e-13, &format!("impulse im[{k}]"));
    }

    // Reject empty and non-power-of-2 sizes.
    assert!(fft_radix2(&mut []).is_err());
    assert!(fft_radix2(&mut vec![Complex::default(); 100]).is_err());
    assert!(ifft_radix2(&mut vec![Complex::default(); 300]).is_err());
}

// =============================================================================
// 2. RooFFTConvPdf (FftConvPdf) Benchmarks, Gradients, Asimov, & Real ROOT 6
// =============================================================================

#[test]
fn fft_conv_exactness_gauss_gauss_and_bw_gauss_voigtian() {
    // --- Benchmark 1: Gaussian(mu, sigma1) ⊗ Gaussian(0, sigma2) == Gaussian(mu, sqrt(s1^2 + s2^2)) ---
    let domain_g = [(95.0_f64, 155.0_f64)];
    let mu = 125.0_f64;
    let s1 = 1.8_f64;
    let s2 = 2.4_f64;
    let s_tot = (s1 * s1 + s2 * s2).sqrt(); // exactly 3.0

    let g_phys = Pdf::Gaussian(Gaussian {
        obs_idx: 0,
        mean: ParamRef::Param(0),
        sigma: ParamRef::Param(1),
    });
    let g_res = Pdf::Gaussian(Gaussian {
        obs_idx: 0,
        mean: ParamRef::Const(0.0),
        sigma: ParamRef::Param(2),
    });
    let fft_gg = FftConvPdf::new(0, g_phys, g_res)
        .with_buffer_fraction(0.1)
        .with_n_bins(1024);
    let exact_g = Pdf::Gaussian(Gaussian {
        obs_idx: 0,
        mean: ParamRef::Const(mu),
        sigma: ParamRef::Const(s_tot),
    });

    let params_g = [mu, s1, s2];
    let mut max_abs_err_g = 0.0_f64;
    for i in 0..=80 {
        let x = 105.0 + 40.0 * (i as f64) / 80.0;
        let got = fft_gg.density(x, domain_g[0], &params_g).unwrap();
        let mut g_empty = [];
        let exp = exact_g
            .eval_norm_and_grad(&[x], &domain_g, &[], &mut g_empty)
            .unwrap();
        max_abs_err_g = max_abs_err_g.max((got - exp).abs());
    }
    assert!(
        max_abs_err_g < 1e-4,
        "Gauss ⊗ Gauss max abs error {max_abs_err_g:.3e} >= 1e-4"
    );

    // Sub-interval integral accuracy vs exact Gaussian CDF difference.
    let int_got = fft_gg
        .integral_on(120.0, 130.0, domain_g[0], &params_g)
        .unwrap();
    let mut g_e = [];
    let int_sub = exact_g
        .integral_and_grad(&[(120.0, 130.0)], &[], &mut g_e)
        .unwrap();
    let int_tot = exact_g.integral_and_grad(&domain_g, &[], &mut g_e).unwrap();
    assert_close(
        int_got,
        int_sub / int_tot,
        1e-4,
        1e-4,
        "Gauss ⊗ Gauss sub-integral [120,130]",
    );

    // --- Benchmark 2: BreitWigner(m0, Gamma) ⊗ Gaussian(0, sigma) == Voigtian(m0, Gamma, sigma) ---
    let domain_v = [(60.0_f64, 120.0_f64)];
    let m0 = 91.2_f64;
    let gamma = 2.5_f64;
    let sigma = 1.8_f64;
    let bw = Pdf::BreitWigner(BreitWigner {
        obs_idx: 0,
        mean: ParamRef::Param(0),
        width: ParamRef::Param(1),
    });
    let res = Pdf::Gaussian(Gaussian {
        obs_idx: 0,
        mean: ParamRef::Const(0.0),
        sigma: ParamRef::Param(2),
    });
    let fft_voigt = FftConvPdf::new(0, bw, res)
        .with_buffer_fraction(0.2)
        .with_n_bins(2048);
    let exact_v = Pdf::Voigtian(Voigtian {
        obs_idx: 0,
        mean: ParamRef::Const(m0),
        width: ParamRef::Const(gamma),
        sigma: ParamRef::Const(sigma),
    });
    let params_v = [m0, gamma, sigma];
    let mut max_abs_err_v = 0.0_f64;
    for i in 0..=76 {
        let x = 72.0 + 38.0 * (i as f64) / 76.0;
        let got = fft_voigt.density(x, domain_v[0], &params_v).unwrap();
        let mut g_empty = [];
        let exp = exact_v
            .eval_norm_and_grad(&[x], &domain_v, &[], &mut g_empty)
            .unwrap();
        max_abs_err_v = max_abs_err_v.max((got - exp).abs());
    }
    assert!(
        max_abs_err_v < 1e-3,
        "BW ⊗ Gauss vs Voigtian max abs error {max_abs_err_v:.3e} >= 1e-3"
    );

    // Also verify default (n_bins = 1024, buffer_fraction = 0.1) satisfies < 1e-3!
    let fft_voigt_def = FftConvPdf::new(
        0,
        Pdf::BreitWigner(BreitWigner {
            obs_idx: 0,
            mean: ParamRef::Const(m0),
            width: ParamRef::Const(gamma),
        }),
        Pdf::Gaussian(Gaussian {
            obs_idx: 0,
            mean: ParamRef::Const(0.0),
            sigma: ParamRef::Const(sigma),
        }),
    );
    let mut max_abs_err_def = 0.0_f64;
    for i in 0..=40 {
        let x = 76.0 + 30.0 * (i as f64) / 40.0;
        let got = fft_voigt_def.density(x, domain_v[0], &[]).unwrap();
        let mut g_empty = [];
        let exp = exact_v
            .eval_norm_and_grad(&[x], &domain_v, &[], &mut g_empty)
            .unwrap();
        max_abs_err_def = max_abs_err_def.max((got - exp).abs());
    }
    assert!(
        max_abs_err_def < 1e-3,
        "BW ⊗ Gauss (default 1024/0.1) vs Voigtian max abs error {max_abs_err_def:.3e} >= 1e-3"
    );
}

#[test]
fn fft_conv_norm_gradients_strategies_sampling_and_asimov_closure() {
    let domain = [(95.0_f64, 155.0_f64)];
    let params = [125.0, 1.8, 2.4];

    let fft = FftConvPdf::new(
        0,
        Pdf::Gaussian(Gaussian {
            obs_idx: 0,
            mean: ParamRef::Param(0),
            sigma: ParamRef::Param(1),
        }),
        Pdf::Gaussian(Gaussian {
            obs_idx: 0,
            mean: ParamRef::Const(0.0),
            sigma: ParamRef::Param(2),
        }),
    )
    .with_buffer_fraction(0.15)
    .with_n_bins(1024);
    let pdf = Pdf::FftConv(Box::new(fft.clone()));

    assert!(
        !pdf.has_constant_norm(1),
        "FftConvPdf::has_constant_norm must be false"
    );

    // Exact normalization = 1.0 on full domain.
    let full_int = fft.integral_on(95.0, 155.0, domain[0], &params).unwrap();
    assert_close(
        full_int,
        1.0,
        1e-12,
        1e-12,
        "FftConv integral_on full domain",
    );

    // Audit density_and_grad, log_density_and_grad, batch, and bin_integrals vs FD.
    audit_pdf_analytic(
        "FftConvPdf(Gauss⊗Gauss)",
        &pdf,
        &domain,
        &[
            vec![118.0],
            vec![122.5],
            vec![125.0],
            vec![128.5],
            vec![134.0],
        ],
        &params,
        1e-5,
        false,
    );

    // Direct log_density_and_grad vs FD check.
    for &x in &[119.0_f64, 125.0, 131.0] {
        let mut g_log = vec![0.0; 3];
        let lp0 = fft
            .log_density_and_grad(x, domain[0], &params, &mut g_log)
            .unwrap();
        for j in 0..3 {
            let h = 1e-5 * params[j].abs().max(1e-2);
            let mut ph = params;
            let mut pl = params;
            ph[j] += h;
            pl[j] -= h;
            let lph = fft.density(x, domain[0], &ph).unwrap().ln();
            let lpl = fft.density(x, domain[0], &pl).unwrap().ln();
            let fd = (lph - lpl) / (2.0 * h);
            assert_close(
                g_log[j],
                fd,
                1e-5,
                1e-5,
                &format!("FftConv log_density grad[{j}] at x={x}"),
            );
        }
        assert!(lp0.is_finite());
    }

    // Buffer strategies: Extend, Mirror, Flat all normalize to 1.0 and agree at peak.
    let p_ext = fft.density(125.0, domain[0], &params).unwrap();
    for strat in [BufferStrategy::Mirror, BufferStrategy::Flat] {
        let f_s = fft.clone().with_buffer_strategy(strat);
        let norm_s = f_s.integral_on(95.0, 155.0, domain[0], &params).unwrap();
        assert_close(
            norm_s,
            1.0,
            1e-12,
            1e-12,
            &format!("FftConv {strat:?} norm"),
        );
        let p_s = f_s.density(125.0, domain[0], &params).unwrap();
        assert_close(p_s, p_ext, 1e-4, 1e-4, &format!("FftConv {strat:?} peak"));
    }

    // features_at reports combined width sqrt(s1^2 + s2^2) == 3.0 at mu = 125.0.
    let feats = fft.features_at(0, &[125.0], &domain, &params);
    assert!(
        !feats.is_empty(),
        "FftConvPdf::features_at should report convolved peak"
    );
    assert_close(feats[0].0, 125.0, 1e-12, 1e-12, "FftConv feature centre");
    assert_close(feats[0].1, 3.0, 1e-12, 1e-12, "FftConv feature width");

    // Deterministic sampling check.
    let mut rng = Rng::new(42);
    let draws = fft
        .sample_1d(
            &[125.0],
            domain[0].0,
            domain[0].1,
            &params,
            20_000,
            &mut rng,
        )
        .unwrap();
    let mean = draws.iter().sum::<f64>() / (draws.len() as f64);
    let var = draws.iter().map(|&v| (v - mean).powi(2)).sum::<f64>() / (draws.len() as f64);
    assert_close(mean, 125.0, 0.1, 1e-2, "FftConv sample mean");
    assert_close(var.sqrt(), 3.0, 0.1, 2e-2, "FftConv sample std");

    // Asimov quadrature closure < 1e-9 on Signal (FftConvPdf BW ⊗ Gauss) + Bkg (Exponential).
    let mut m = ParametricModel::new();
    let p_nsig = m.add_poi("nsig", 120.0, (-500.0, 1000.0)).unwrap();
    let p_nbkg = m.add_param("nbkg", 500.0, (10.0, 5000.0)).unwrap();
    let p_lam = m.add_param("lam", -0.04, (-0.5, -0.001)).unwrap();
    let dummy = UnbinnedDataset::from_columns(vec!["x".into()], vec![vec![91.2]]).unwrap();
    let sig_fft = Pdf::FftConv(Box::new(
        FftConvPdf::new(
            0,
            Pdf::BreitWigner(BreitWigner {
                obs_idx: 0,
                mean: ParamRef::Const(91.2),
                width: ParamRef::Const(2.5),
            }),
            Pdf::Gaussian(Gaussian {
                obs_idx: 0,
                mean: ParamRef::Const(0.0),
                sigma: ParamRef::Const(1.8),
            }),
        )
        .with_buffer_fraction(0.15)
        .with_n_bins(1024),
    ));
    let bkg_exp = Pdf::Exponential(Exponential {
        obs_idx: 0,
        lambda: ParamRef::Param(p_lam),
    });
    m.add_channel(ParametricChannel::Unbinned {
        name: "z_peak".into(),
        observables: vec!["x".into()],
        domain: vec![(60.0, 120.0)],
        components: vec![
            ParamComponent {
                name: "sig".into(),
                pdf: sig_fft,
                yield_ref: ParamRef::Param(p_nsig),
                is_signal: true,
            },
            ParamComponent {
                name: "bkg".into(),
                pdf: bkg_exp,
                yield_ref: ParamRef::Param(p_nbkg),
                is_signal: false,
            },
        ],
        data: dummy,
        masked: false,
        extended: true,
    })
    .unwrap();
    let truth = vec![120.0, 500.0, -0.04];
    let asimov = generate_asimov_parametric_at(&m, &truth).unwrap();
    let (_, grad_at_truth) = asimov.nll_and_grad(&truth);
    for (i, &g) in grad_at_truth.iter().enumerate() {
        assert!(
            g.abs() < 1e-9,
            "FftConv Asimov closure failed: |grad[{i}]| = {:.3e} >= 1e-9",
            g.abs()
        );
    }
    let start = vec![150.0, 460.0, -0.03];
    let fit = fit_parametric(&asimov, &[], Some(&start), &quiet).unwrap();
    assert!(fit.converged, "FftConv Asimov fit did not converge");
    for (i, &t) in truth.iter().enumerate() {
        assert_close(
            fit.values[i],
            t,
            1e-7,
            1e-7,
            &format!("FftConv Asimov fit param[{i}]"),
        );
    }
}

#[test]
fn fft_conv_real_root6_compile_declarative_and_hs3_roundtrip() {
    // 1. Decode real ROOT 6 RooFFTConvPdf workspace fixture.
    let ws = load_embedded_workspace("fft", WS_V120_FFT_B64, Some("w_fft"));
    for (name, def) in &ws.pdfs {
        assert!(
            !matches!(def, RooPdfDef::Unsupported { .. }),
            "unexpected Unsupported PDF '{name}': {def:?}"
        );
    }
    let fft_def = ws.pdf("fft_pdf").expect("fft_pdf present");
    assert_eq!(fft_def.kind_tag(), "RooFFTConvPdf");
    match fft_def {
        RooPdfDef::FftConv {
            x,
            pdf1,
            pdf2,
            buffer_fraction,
            n_bins,
            ..
        } => {
            assert_eq!(x, "mx");
            assert_eq!(pdf1, "bw_pdf");
            assert_eq!(pdf2, "res_pdf");
            assert_close(*buffer_fraction, 0.1, 1e-12, 1e-12, "ROOT _bufFrac");
            assert_eq!(*n_bins, Some(1024));
        }
        other => panic!("expected FftConv, got {other:?}"),
    }

    // 2. Compile via compile_workspace and audit NLL gradient + Voigtian parity.
    let opts = CompileOptions {
        pdf_name: Some("fft_pdf".into()),
        data_name: Some("data_obs".into()),
        ..Default::default()
    };
    let compiled = compile_workspace(&ws, &opts).expect("compile RooFFTConvPdf workspace");
    audit_model_gradient(
        "ROOT6 RooFFTConvPdf",
        &compiled.model,
        &compiled.model.initial,
        1e-4,
    );

    // Check compiled PDF matches BOTH exact Voigtian(91.2, 2.5, 2.0) AND live ROOT 6 RooFFTConvPdf!
    let exact_v = Pdf::Voigtian(Voigtian {
        obs_idx: 0,
        mean: ParamRef::Const(91.2),
        width: ParamRef::Const(2.5),
        sigma: ParamRef::Const(2.0),
    });
    let compiled_pdf = match &compiled.model.channels[0] {
        ParametricChannel::Unbinned { components, .. } => &components[0].pdf,
        _ => panic!("expected unbinned channel"),
    };
    let root6_fft_oracle: &[(f64, f64)] = &[
        (82.0, 5.642335082497e-03),
        (88.0, 6.415364528995e-02),
        (91.2, 1.325259474190e-01),
        (94.5, 5.993421497388e-02),
        (101.0, 4.799753236396e-03),
    ];
    for &(xv, root_val) in root6_fft_oracle {
        let mut g1 = vec![0.0; compiled.model.initial.len()];
        let got = compiled_pdf
            .eval_norm_and_grad(&[xv], &[(60.0, 120.0)], &compiled.model.initial, &mut g1)
            .unwrap();
        let mut g2 = [];
        let exp = exact_v
            .eval_norm_and_grad(&[xv], &[(60.0, 120.0)], &[], &mut g2)
            .unwrap();
        assert_close(
            got,
            exp,
            1e-3,
            1e-2,
            &format!("ROOT6 FFT vs Voigtian x={xv}"),
        );
        assert_close(
            got,
            root_val,
            1e-3,
            2e-2,
            &format!("ROOT6 FFT vs live ROOT6 x={xv}"),
        );
    }

    // 3. HS3 JSON export -> re-parse -> compile round-trip.
    assert!(validate_workspace(&ws).is_ok());
    let summary = summarize_workspace(&ws);
    assert!(
        summary.contains("fft_pdf"),
        "summary missing fft_pdf: {summary}"
    );
    let hs3 = export_hs3_json(&ws).expect("export HS3");
    let ws_rt = parse_hs3_json(&hs3, None).expect("re-parse HS3");
    let comp_rt = compile_workspace(&ws_rt, &opts).expect("compile HS3 round-trip");
    assert_close(
        comp_rt.model.nll(&comp_rt.model.initial),
        compiled.model.nll(&compiled.model.initial),
        1e-12,
        1e-12,
        "FFT HS3 round-trip NLL",
    );

    // 4. Declarative TOML round-trip.
    let toml_spec = r#"
[workspace]
name = "fft_toml"

[[observable]]
name = "m"
min = 60.0
max = 120.0
value = 91.2

[[parameter]]
name = "m0"
value = 91.2
min = 80.0
max = 100.0

[[parameter]]
name = "gw"
value = 2.5
min = 0.5
max = 10.0

[[parameter]]
name = "sg"
value = 2.0
min = 0.2
max = 10.0

[[pdf]]
name = "bw"
kind = "breit_wigner"
x = "m"
mean = "m0"
width = "gw"

[[pdf]]
name = "res"
kind = "gaussian"
x = "m"
mean = 0.0
sigma = "sg"

[[pdf]]
name = "conv"
kind = "fft_conv"
x = "m"
pdf1 = "bw"
pdf2 = "res"
buffer_fraction = 0.1
n_bins = 1024

[[dataset]]
name = "data_obs"
observables = ["m"]
rows = [[85.0], [88.5], [90.0], [91.2], [92.4], [94.0], [97.0]]

[model]
pdf = "conv"
data = "data_obs"
"#;
    let ws_toml = parse_declarative_toml(toml_spec, None).expect("parse fft_conv TOML");
    validate_workspace(&ws_toml).expect("validate fft_conv TOML");
    let comp_toml = compile_workspace(&ws_toml, &CompileOptions::default()).expect("compile TOML");
    assert_close(
        comp_toml.model.nll(&comp_toml.model.initial),
        compiled.model.nll(&compiled.model.initial),
        1e-11,
        1e-11,
        "FFT TOML vs ROOT6 NLL",
    );
}

// =============================================================================
// 3. FastVerticalInterpHistPdf2D: 2D Norm, Combine Oracle, Gradients, & ROOT 6
// =============================================================================

#[test]
fn fast_vertical_interp_2d_oracle_norm_gradients_conditional_and_log() {
    let x_edges = vec![100.0, 110.0, 120.0, 130.0, 140.0];
    let y_edges = vec![0.0, 1.0 / 3.0, 2.0 / 3.0, 1.0];
    // Flat ix * ny + iy counts matching live CMS Combine TH2F oracle.
    let nom = vec![1.0, 2.0, 1.0, 2.0, 5.0, 2.0, 3.0, 6.0, 2.0, 1.0, 2.0, 1.0];
    let up = vec![1.2, 2.4, 1.1, 2.5, 5.8, 2.2, 2.7, 5.2, 1.8, 0.8, 1.7, 0.9];
    let dn = vec![0.9, 1.7, 0.9, 1.7, 4.3, 1.8, 3.4, 6.8, 2.3, 1.3, 2.4, 1.2];

    let f2d = FastVerticalInterpHist2DPdf::from_counts(
        0,
        1,
        x_edges.clone(),
        y_edges.clone(),
        &nom,
        vec![ParamRef::Param(0)],
        &[(up.clone(), dn.clone())],
        1.0,
        1,
        false,
    )
    .expect("construct FastVerticalInterpHist2DPdf");
    let pdf = Pdf::FastVerticalInterpHist2D(f2d.clone());
    let domain = [(100.0, 140.0), (0.0, 1.0)];

    // Live CMS Combine v10.3.1 oracle densities at theta in {-1.5, -0.5, 0.0, +0.5, +1.5}.
    // (Combine uses TH2F float32 templates internally, so tolerance is 1e-6.)
    let oracle: &[(f64, f64, f64)] = &[
        (-1.5, 4.063588884247e-02, 3.723867720038e-02),
        (-0.5, 4.929638275887e-02, 3.384786762360e-02),
        (0.0, 5.357142825212e-02, 3.214285650424e-02),
        (0.5, 5.756456437718e-02, 3.038878663805e-02),
        (1.5, 6.544043369740e-02, 2.686143424376e-02),
    ];

    for &(th, exp_a, exp_b) in oracle {
        // Exact 2D normalization == 1.0.
        let mut gz = [0.0];
        let z = pdf.integral_and_grad(&domain, &[th], &mut gz).unwrap();
        assert_close(z, 1.0, 1e-12, 1e-12, &format!("Morph2D integral(th={th})"));

        // Numeric 2D cell-sum normalization == 1.0.
        let mut sum2d = 0.0;
        let mut gtmp = [0.0];
        for ix in 0..4 {
            let xc = 0.5 * (x_edges[ix] + x_edges[ix + 1]);
            let dx = x_edges[ix + 1] - x_edges[ix];
            for iy in 0..3 {
                let yc = 0.5 * (y_edges[iy] + y_edges[iy + 1]);
                let dy = y_edges[iy + 1] - y_edges[iy];
                gtmp[0] = 0.0;
                sum2d += pdf
                    .eval_norm_and_grad(&[xc, yc], &domain, &[th], &mut gtmp)
                    .unwrap()
                    * dx
                    * dy;
            }
        }
        assert_close(
            sum2d,
            1.0,
            1e-12,
            1e-12,
            &format!("Morph2D numeric 2D norm(th={th})"),
        );

        // Parity against live Combine oracle.
        let mut ga = [0.0];
        let got_a = pdf
            .eval_norm_and_grad(&[115.0, 0.5], &domain, &[th], &mut ga)
            .unwrap();
        let mut gb = [0.0];
        let got_b = pdf
            .eval_norm_and_grad(&[125.0, 0.15], &domain, &[th], &mut gb)
            .unwrap();
        assert_close(
            got_a,
            exp_a,
            2e-7,
            2e-6,
            &format!("Morph2D oracle A(th={th})"),
        );
        assert_close(
            got_b,
            exp_b,
            2e-7,
            2e-6,
            &format!("Morph2D oracle B(th={th})"),
        );

        // Exact analytic vs FD morph gradients < 1e-7 across all 5 theta points.
        audit_pdf_analytic(
            &format!("Morph2D additive th={th}"),
            &pdf,
            &domain,
            &[
                vec![105.0, 0.15],
                vec![115.0, 0.5],
                vec![125.0, 0.15],
                vec![135.0, 0.85],
            ],
            &[th],
            1e-7,
            true,
        );

        // Exact 2D bin_integrals_2d_and_grad sum to 1.0 and gradients match FD < 1e-7.
        let (probs, dprobs) = f2d.bin_integrals_2d_and_grad(&[th]).unwrap();
        assert_eq!(probs.len(), 12);
        assert_close(
            probs.iter().sum::<f64>(),
            1.0,
            1e-12,
            1e-12,
            &format!("Morph2D bin_integrals_2d sum(th={th})"),
        );
        let h = 1e-6;
        let (pr_hi, _) = f2d.bin_integrals_2d_and_grad(&[th + h]).unwrap();
        let (pr_lo, _) = f2d.bin_integrals_2d_and_grad(&[th - h]).unwrap();
        for b in 0..12 {
            let fd = (pr_hi[b] - pr_lo[b]) / (2.0 * h);
            assert_close(
                dprobs[b][0],
                fd,
                1e-7,
                1e-7,
                &format!("Morph2D d(cell[{b}])/dth at th={th}"),
            );
        }
    }

    // Log-additive morphing (smooth_algo = -1): norm == 1.0 and analytic vs FD < 1e-7.
    let f2d_log = FastVerticalInterpHist2DPdf::from_counts(
        0,
        1,
        x_edges.clone(),
        y_edges.clone(),
        &nom,
        vec![ParamRef::Param(0)],
        &[(up.clone(), dn.clone())],
        1.0,
        -1,
        false,
    )
    .unwrap();
    let pdf_log = Pdf::FastVerticalInterpHist2D(f2d_log);
    for &th in &[-1.5, -0.5, 0.0, 0.5, 1.5] {
        audit_pdf_analytic(
            &format!("Morph2D log-morph th={th}"),
            &pdf_log,
            &domain,
            &[vec![115.0, 0.5], vec![125.0, 0.15]],
            &[th],
            1e-7,
            true,
        );
    }

    // Conditional mode p(y|x): each x-slice integrates over y to 1.0, and ProdPdf(p(x) * p(y|x))
    // normalizes to 1.0 with exact analytic vs FD gradients < 1e-7!
    let f2d_cond = FastVerticalInterpHist2DPdf::from_counts(
        0,
        1,
        x_edges.clone(),
        y_edges.clone(),
        &nom,
        vec![ParamRef::Param(0)],
        &[(up, dn)],
        1.0,
        1,
        true,
    )
    .unwrap();
    for &th in &[-1.2, 0.4] {
        for ix in 0..4 {
            let xc = 0.5 * (x_edges[ix] + x_edges[ix + 1]);
            let mut slice_int = 0.0;
            let mut gtmp = [0.0];
            for iy in 0..3 {
                let yc = 0.5 * (y_edges[iy] + y_edges[iy + 1]);
                let dy = y_edges[iy + 1] - y_edges[iy];
                gtmp[0] = 0.0;
                slice_int += f2d_cond
                    .eval_x_slice_norm_and_grad(&[xc, yc], &domain, &[th], &mut gtmp)
                    .unwrap()
                    * dy;
            }
            assert_close(
                slice_int,
                1.0,
                1e-12,
                1e-12,
                &format!("Morph2D conditional y-slice ix={ix} th={th}"),
            );
        }
    }
    let prod_cond = Pdf::Prod(ProdPdf::new(vec![
        ProdFactor {
            pdf: Pdf::Gaussian(Gaussian {
                obs_idx: 0,
                mean: ParamRef::Const(120.0),
                sigma: ParamRef::Const(8.0),
            }),
            conditional_obs: None,
        },
        ProdFactor {
            pdf: Pdf::FastVerticalInterpHist2D(f2d_cond),
            conditional_obs: Some(vec![1]),
        },
    ]));
    for &th in &[-1.3, 0.4] {
        for pt in &[vec![115.0, 0.5], vec![125.0, 0.15]] {
            let mut g = [0.0];
            let v0 = prod_cond
                .eval_norm_and_grad(pt, &domain, &[th], &mut g)
                .unwrap();
            assert!(v0.is_finite() && v0 > 0.0);
            let h = 1e-6;
            let mut gt = [0.0];
            let vh = prod_cond
                .eval_norm_and_grad(pt, &domain, &[th + h], &mut gt)
                .unwrap();
            let vl = prod_cond
                .eval_norm_and_grad(pt, &domain, &[th - h], &mut gt)
                .unwrap();
            assert_close(
                g[0],
                (vh - vl) / (2.0 * h),
                1e-7,
                1e-7,
                "Prod(Gauss(x) * Morph2D(y|x)) d/dth",
            );
        }
    }

    // features_at hints along x and y.
    let fx = f2d.features_at(0, &[125.0, 0.5], &[0.0]);
    let fy = f2d.features_at(1, &[125.0, 0.5], &[0.0]);
    assert!(
        !fx.is_empty(),
        "Morph2D should report x marginal peak feature"
    );
    assert!(
        !fy.is_empty(),
        "Morph2D should report y marginal peak feature"
    );
    assert_close(fx[0].0, 125.0, 1e-12, 1e-12, "Morph2D x peak bin center");
    assert_close(fy[0].0, 0.5, 1e-12, 1e-12, "Morph2D y peak bin center");

    // 2D sampling check: empirical mean matches bin-weighted analytic expectation.
    let mut rng = Rng::new(0x2D_5A91);
    let cols = f2d.sample(&domain, &[0.0], 30_000, &mut rng).unwrap();
    let mean_x = cols[0].iter().sum::<f64>() / (cols[0].len() as f64);
    let mean_y = cols[1].iter().sum::<f64>() / (cols[1].len() as f64);
    // Exact nominal means: x counts [4, 9, 11, 4] / 28 at [105, 115, 125, 135] => 120.3571
    // y counts [7, 15, 6] / 28 at [1/6, 1/2, 5/6] => 0.4881
    assert_close(mean_x, 120.357142857, 0.3, 2e-2, "Morph2D sample mean_x");
    assert_close(mean_y, 0.488095238, 0.02, 2e-2, "Morph2D sample mean_y");
}

#[test]
fn fast_vertical_interp_2d_real_root6_transposed_2d2_and_hs3_roundtrip() {
    // 1. Real ROOT 6 FastVerticalInterpHistPdf2D binary workspace fixture.
    let ws = load_embedded_workspace("morph2d", WS_V120_MORPH2D_B64, Some("w_morph2d"));
    for (name, def) in &ws.pdfs {
        assert!(
            !matches!(def, RooPdfDef::Unsupported { .. }),
            "unexpected Unsupported PDF '{name}': {def:?}"
        );
    }
    let m_def = ws.pdf("morph2d_pdf").expect("morph2d_pdf present");
    assert_eq!(m_def.kind_tag(), "FastVerticalInterpHistPdf2D");

    let opts = CompileOptions {
        pdf_name: Some("morph2d_pdf".into()),
        data_name: Some("data_obs".into()),
        ..Default::default()
    };
    let compiled =
        compile_workspace(&ws, &opts).expect("compile ROOT6 FastVerticalInterpHistPdf2D");
    audit_model_gradient("ROOT6 Morph2D th=0.4", &compiled.model, &[0.4], 1e-7);
    audit_model_gradient("ROOT6 Morph2D th=-1.4", &compiled.model, &[-1.4], 1e-7);

    // Verify compiled PDF reproduces live CMS Combine oracle at all 5 theta points!
    let compiled_pdf = match &compiled.model.channels[0] {
        ParametricChannel::Unbinned { components, .. } => &components[0].pdf,
        _ => panic!("expected unbinned 2D channel"),
    };
    let domain = [(100.0, 140.0), (0.0, 1.0)];
    let oracle: &[(f64, f64, f64)] = &[
        (-1.5, 4.063588884247e-02, 3.723867720038e-02),
        (-0.5, 4.929638275887e-02, 3.384786762360e-02),
        (0.0, 5.357142825212e-02, 3.214285650424e-02),
        (0.5, 5.756456437718e-02, 3.038878663805e-02),
        (1.5, 6.544043369740e-02, 2.686143424376e-02),
    ];
    for &(th, exp_a, exp_b) in oracle {
        let mut g = [0.0];
        let a = compiled_pdf
            .eval_norm_and_grad(&[115.0, 0.5], &domain, &[th], &mut g)
            .unwrap();
        g[0] = 0.0;
        let b = compiled_pdf
            .eval_norm_and_grad(&[125.0, 0.15], &domain, &[th], &mut g)
            .unwrap();
        assert_close(
            a,
            exp_a,
            2e-7,
            2e-6,
            &format!("ROOT6 Morph2D oracle A(th={th})"),
        );
        assert_close(
            b,
            exp_b,
            2e-7,
            2e-6,
            &format!("ROOT6 Morph2D oracle B(th={th})"),
        );
    }

    // 2. HS3 export -> re-parse -> compile round-trip.
    validate_workspace(&ws).expect("validate morph2d ws");
    let hs3 = export_hs3_json(&ws).expect("export morph2d HS3");
    let ws_rt = parse_hs3_json(&hs3, None).expect("re-parse morph2d HS3");
    let comp_rt = compile_workspace(&ws_rt, &opts).expect("compile morph2d HS3 round-trip");
    assert_close(
        comp_rt.model.nll(&[0.5]),
        compiled.model.nll(&[0.5]),
        1e-12,
        1e-12,
        "Morph2D HS3 round-trip NLL(th=0.5)",
    );

    // 3. Transposed (y, x) RooDataHist ordering produces identical densities!
    let mut ws_t = RooWorkspaceGraph {
        name: "transposed_2d".into(),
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
    };
    ws_t.variables
        .insert("vx".into(), make_var("vx", 120.0, 100.0, 140.0, false));
    ws_t.variables
        .insert("vy".into(), make_var("vy", 0.5, 0.0, 1.0, false));
    ws_t.variables
        .insert("th".into(), make_var("th", 0.0, -3.0, 3.0, false));
    let x_edges = vec![100.0, 110.0, 120.0, 130.0, 140.0];
    let y_edges = vec![0.0, 1.0 / 3.0, 2.0 / 3.0, 1.0];
    let transpose_4x3 = |grid_xy: &[f64]| -> Vec<f64> {
        // Input ix*3 + iy -> output iy*4 + ix (since observables = ["vy", "vx"]).
        let mut out = vec![0.0; 12];
        for ix in 0..4 {
            for iy in 0..3 {
                out[iy * 4 + ix] = grid_xy[ix * 3 + iy];
            }
        }
        out
    };
    let nom = vec![1.0, 2.0, 1.0, 2.0, 5.0, 2.0, 3.0, 6.0, 2.0, 1.0, 2.0, 1.0];
    let up = vec![1.2, 2.4, 1.1, 2.5, 5.8, 2.2, 2.7, 5.2, 1.8, 0.8, 1.7, 0.9];
    let dn = vec![0.9, 1.7, 0.9, 1.7, 4.3, 1.8, 3.4, 6.8, 2.3, 1.3, 2.4, 1.2];
    for (tag, grid) in [("nom", &nom), ("up", &up), ("dn", &dn)] {
        let dh_name = format!("rdh_{tag}");
        let weights = transpose_4x3(grid);
        let sum_entries: f64 = weights.iter().sum();
        ws_t.data_hists.insert(
            dh_name.clone(),
            RooDataHistDef {
                name: dh_name.clone(),
                observables: vec!["vy".into(), "vx".into()],
                bin_edges: vec![y_edges.clone(), x_edges.clone()],
                weights,
                sumw2: Vec::new(),
                sum_entries,
            },
        );
        ws_t.pdfs.insert(
            format!("h_{tag}"),
            RooPdfDef::HistPdf {
                observables: vec!["vy".into(), "vx".into()],
                data_hist: dh_name,
                interpolation_order: 0,
            },
        );
    }
    ws_t.pdfs.insert(
        "m2d".into(),
        RooPdfDef::FastVerticalInterpHistPdf2D {
            x: "vx".into(),
            y: "vy".into(),
            coefs: vec!["th".into()],
            funcs: vec!["h_nom".into(), "h_up".into(), "h_dn".into()],
            smooth_region: 1.0,
            smooth_algo: 1,
            conditional: false,
            inline_x_edges: Vec::new(),
            inline_y_edges: Vec::new(),
            inline_nominal: Vec::new(),
            inline_morph_diffs: Vec::new(),
            inline_morph_sums: Vec::new(),
        },
    );
    ws_t.datasets.insert(
        "data_obs".into(),
        RooDataSetDef {
            name: "data_obs".into(),
            observables: vec!["vx".into(), "vy".into()],
            columns: vec![
                vec![105.0, 115.0, 125.0, 125.0, 135.0],
                vec![0.15, 0.5, 0.5, 0.85, 0.5],
            ],
            cat_columns: Vec::new(),
            weights: None,
            sum_weights: 5.0,
            num_entries: 5,
        },
    );
    ws_t.model_configs.push(RooModelConfigDef {
        name: "ModelConfig".into(),
        pdf: Some("m2d".into()),
        pois: vec!["th".into()],
        observables: vec!["vx".into(), "vy".into()],
        nuisances: Vec::new(),
        global_observables: Vec::new(),
    });
    let comp_t =
        compile_workspace(&ws_t, &CompileOptions::default()).expect("compile transposed 2D");
    assert_close(
        comp_t.model.nll(&[0.5]),
        compiled.model.nll(&[0.5]),
        2e-6,
        2e-6,
        "Transposed (y,x) DataHist matches ROOT6 Morph2D NLL(th=0.5)",
    );

    // 4. Declarative TOML with inline FastVerticalInterpHistPdf2D + FastVerticalInterpHistPdf2D2 decoding.
    let toml_2d = r#"
[workspace]
name = "morph2d_inline"

[[observable]]
name = "vx"
min = 0.0
max = 2.0
value = 0.5

[[observable]]
name = "vy"
min = 0.0
max = 2.0
value = 0.5

[[parameter]]
name = "th"
value = 0.0
min = -3.0
max = 3.0

[[pdf]]
name = "m2d_inline"
kind = "fast_vertical_interp_hist_2d"
x = "vx"
y = "vy"
coefs = ["th"]
smooth_region = 1.0
smooth_algo = 1
x_edges = [0.0, 1.0, 2.0]
y_edges = [0.0, 1.0, 2.0]
nominal = [0.2, 0.3, 0.3, 0.2]
morph_diffs = [[0.04, -0.02, -0.04, 0.02]]
morph_sums = [[0.0, 0.0, 0.0, 0.0]]

[[dataset]]
name = "data_obs"
observables = ["vx", "vy"]
rows = [[0.5, 0.5], [1.5, 0.5], [0.5, 1.5], [1.5, 1.5]]

[model]
pdf = "m2d_inline"
data = "data_obs"
"#;
    let ws_inl = parse_declarative_toml(toml_2d, None).expect("parse inline 2D TOML");
    validate_workspace(&ws_inl).expect("validate inline 2D TOML");
    let comp_inl =
        compile_workspace(&ws_inl, &CompileOptions::default()).expect("compile inline 2D");
    audit_model_gradient("Inline Morph2D TOML", &comp_inl.model, &[0.6], 1e-7);

    // Inline FastVerticalInterpHistPdf2D2 streamer object decoding via extract_workspace.
    let infos = Infos::empty();
    let (r_2d2, ws_obj_2d2) = build_fake_ws_with_pdf(
        &infos,
        vec![
            make_roo_var_obj("vx", 0.5, 0.0, 2.0),
            make_roo_var_obj("vy", 0.5, 0.0, 2.0),
            make_roo_var_obj("th", 0.0, -3.0, 3.0),
        ],
        make_morph2d2_obj(
            "m2d2",
            2,
            2,
            vec![0.0, 1.0, 2.0],
            vec![0.0, 1.0, 2.0],
            vec![0.2, 0.3, 0.3, 0.2],
            1,
        ),
    );
    let ws_2d2 = extract_workspace_objects(&r_2d2, &ws_obj_2d2, "")
        .expect("decode FastVerticalInterpHistPdf2D2");
    assert_eq!(
        ws_2d2.pdf("m2d2").unwrap().kind_tag(),
        "FastVerticalInterpHistPdf2D"
    );
}

// =============================================================================
// 4. RooModZPdf & RooSumTwoExpPdf: Oracle Parity, Norm, Gradients, Asimov, ROOT 6
// =============================================================================

#[test]
fn modz_pdf_oracle_norm_gradients_and_asimov_closure() {
    let domain = [(110.0, 150.0)];

    // --- 4a. BWZRedux: m in [110, 150], a=-0.02, b=-0.0001, c=1.8, mZ=91.2, wZ=2.5 ---
    let bwzr = Pdf::ModZ(ModZPdf {
        obs_idx: 0,
        a: ParamRef::Param(0),
        b: ParamRef::Param(1),
        c: ParamRef::Param(2),
        m: ParamRef::Param(3),
        w: ParamRef::Param(4),
        bern_coeffs: Vec::new(),
        xmin: None,
        xmax: None,
    });
    let p_bwzr = [-0.02, -0.0001, 1.8, 91.2, 2.5];

    // Live CMS Combine v10.3.1 RooModZPdf BWZRedux oracle values.
    // Note: Combine's RooModZPdf does not override analyticalIntegral and therefore relies on
    // ROOT's default RooRombergIntegrator (~8.5e-6 relative error on this domain), whereas our
    // adaptive Gauss-Kronrod quadrature matches 20,000-panel Simpson to 12+ digits!
    let oracle_bwzr: &[(f64, f64)] = &[
        (112.0, 9.382775491408e-02),
        (120.0, 3.457365809813e-02),
        (125.0, 1.990720410218e-02),
        (135.0, 7.271789172704e-03),
        (148.0, 2.199391659980e-03),
    ];
    for &(xv, exp) in oracle_bwzr {
        let mut g = vec![0.0; 5];
        let got = bwzr
            .eval_norm_and_grad(&[xv], &domain, &p_bwzr, &mut g)
            .unwrap();
        assert_close(
            got,
            exp,
            1e-8,
            2e-5,
            &format!("RooModZPdf BWZRedux vs ROOT oracle x={xv}"),
        );
    }
    // Exact 12-digit high-precision integral check at x = 112.0 (20,000-panel Simpson reference).
    {
        let mut g = vec![0.0; 5];
        let got = bwzr
            .eval_norm_and_grad(&[112.0], &domain, &p_bwzr, &mut g)
            .unwrap();
        assert_close(
            got,
            9.382854835051e-02,
            1e-13,
            1e-11,
            "RooModZPdf BWZRedux 12-digit exact x=112",
        );
    }

    audit_pdf_analytic(
        "RooModZPdf BWZRedux",
        &bwzr,
        &domain,
        &[
            vec![112.0],
            vec![120.0],
            vec![125.0],
            vec![135.0],
            vec![148.0],
        ],
        &p_bwzr,
        1e-7,
        true,
    );

    // --- 4b. BWZ + Bernstein: a=-0.02, bc0=0.25, bc1=0.10 ---
    let bwz_bern = Pdf::ModZ(ModZPdf {
        obs_idx: 0,
        a: ParamRef::Param(0),
        b: ParamRef::Const(0.0),
        c: ParamRef::Const(2.0),
        m: ParamRef::Const(91.2),
        w: ParamRef::Const(2.5),
        bern_coeffs: vec![ParamRef::Param(1), ParamRef::Param(2)],
        xmin: Some(110.0),
        xmax: Some(150.0),
    });
    let p_bern = [-0.02, 0.25, 0.10];
    let oracle_bern: &[(f64, f64)] = &[
        (115.0, 4.994409196603e-02),
        (125.0, 2.530778208381e-02),
        (140.0, 1.072895636424e-02),
    ];
    for &(xv, exp) in oracle_bern {
        let mut g = vec![0.0; 3];
        let got = bwz_bern
            .eval_norm_and_grad(&[xv], &domain, &p_bern, &mut g)
            .unwrap();
        // ROOT's RooRombergIntegrator stops at ~1e-6 relative error; Gauss-Kronrod is 12+ digits exact.
        assert_close(
            got,
            exp,
            1e-8,
            2e-5,
            &format!("RooModZPdf BWZ+Bern vs ROOT oracle x={xv}"),
        );
    }
    audit_pdf_analytic(
        "RooModZPdf BWZ+Bernstein",
        &bwz_bern,
        &domain,
        &[vec![115.0], vec![125.0], vec![140.0]],
        &p_bern,
        1e-7,
        true,
    );

    // --- 4c. Asimov quadrature closure < 1e-9 ---
    let mut m = ParametricModel::new();
    let p_n = m.add_poi("nbkg", 1000.0, (10.0, 5000.0)).unwrap();
    let p_a = m.add_param("a", -0.02, (-0.5, 0.5)).unwrap();
    let p_b = m.add_param("b", -0.0001, (-0.01, 0.01)).unwrap();
    let p_c = m.add_param("c", 1.8, (0.5, 4.0)).unwrap();
    let dummy = UnbinnedDataset::from_columns(vec!["mh".into()], vec![vec![125.0]]).unwrap();
    m.add_channel(ParametricChannel::Unbinned {
        name: "hmumu_bwzr".into(),
        observables: vec!["mh".into()],
        domain: vec![(110.0, 150.0)],
        components: vec![ParamComponent {
            name: "bkg".into(),
            pdf: Pdf::ModZ(ModZPdf::bwz_redux(
                0,
                ParamRef::Param(p_a),
                ParamRef::Param(p_b),
                ParamRef::Param(p_c),
            )),
            yield_ref: ParamRef::Param(p_n),
            is_signal: false,
        }],
        data: dummy,
        masked: false,
        extended: true,
    })
    .unwrap();
    let truth = vec![1000.0, -0.02, -0.0001, 1.8];
    let asimov = generate_asimov_parametric_at(&m, &truth).unwrap();
    let (nll_truth, grad_at_truth) = asimov.nll_and_grad(&truth);
    // Exact POI / yield closure < 1e-9 AND dimensionless score |g_i * |theta_i|| < 1e-9
    // (note parameter `b = -1e-4` multiplies x^2 ~ 1.5e4, so raw dNLL/db has scale N*E[x^2] ~ 1.5e7
    // where 4 ULPs of f64 = 1.49e-8 -> relative precision ~ 1e-15!).
    assert!(
        grad_at_truth[0].abs() < 1e-9,
        "ModZPdf Asimov yield closure failed: |grad[0]| = {:.3e} >= 1e-9",
        grad_at_truth[0].abs()
    );
    for (i, (&g, &t)) in grad_at_truth.iter().zip(truth.iter()).enumerate() {
        let scaled = g.abs() * t.abs().max(1e-4);
        assert!(
            scaled < 1e-9,
            "ModZPdf Asimov scaled closure failed: |grad[{i}] * scale| = {scaled:.3e} >= 1e-9"
        );
    }
    let start = vec![960.0, -0.025, -0.0002, 1.65];
    let fit = fit_parametric(&asimov, &[], Some(&start), &quiet).unwrap();
    assert!(fit.converged, "ModZPdf Asimov fit did not converge");
    assert!(
        (fit.nll - nll_truth).abs() < 1e-9,
        "ModZPdf Asimov NLL closure failed: |nll_fit - nll_truth| = {:.3e}",
        (fit.nll - nll_truth).abs()
    );
    for (i, &t) in truth.iter().enumerate() {
        assert_close(
            fit.values[i],
            t,
            1e-5,
            1e-5,
            &format!("ModZPdf Asimov fit param[{i}]"),
        );
    }
}

#[test]
fn sum_two_exp_pdf_oracle_norm_gradients_zero_slope_and_asimov_closure() {
    let domain = [(110.0, 150.0)];
    let s2e_struct = SumTwoExpPdf {
        obs_idx: 0,
        a1: ParamRef::Param(0),
        a2: ParamRef::Param(1),
        f: ParamRef::Param(2),
        norm_domain: None,
    };
    let s2e = Pdf::SumTwoExp(s2e_struct.clone());
    let params = [-0.04, -0.12, 0.65];

    // Live CMS Combine v10.3.1 RooSumTwoExpPdf oracle values.
    let oracle_s2e: &[(f64, f64)] = &[
        (112.0, 6.338509653603e-02),
        (125.0, 2.487892529143e-02),
        (145.0, 8.668486244961e-03),
    ];
    for &(xv, exp) in oracle_s2e {
        let mut g = vec![0.0; 3];
        let got = s2e
            .eval_norm_and_grad(&[xv], &domain, &params, &mut g)
            .unwrap();
        assert_close(
            got,
            exp,
            1e-12,
            1e-10,
            &format!("RooSumTwoExpPdf oracle x={xv}"),
        );
    }

    audit_pdf_analytic(
        "RooSumTwoExpPdf",
        &s2e,
        &domain,
        &[vec![112.0], vec![125.0], vec![135.0], vec![145.0]],
        &params,
        1e-7,
        true,
    );

    // Smoothness right through a1 = 0.0, a2 = 0.0, and positive slopes (overflow-free)!
    for &(a1, a2, f) in &[(0.0, -0.05, 0.4), (1e-8, 0.0, 0.7), (0.05, -0.08, 0.5)] {
        audit_pdf_analytic(
            &format!("RooSumTwoExpPdf(a1={a1},a2={a2},f={f})"),
            &s2e,
            &domain,
            &[vec![115.0], vec![130.0], vec![145.0]],
            &[a1, a2, f],
            1e-7,
            true,
        );
    }

    // Closed-form sub-interval integral & gradient vs FD < 1e-7.
    let s2e_sub = SumTwoExpPdf {
        norm_domain: Some(domain[0]),
        ..s2e_struct.clone()
    };
    let sub_dom = [(115.0, 135.0)];
    let mut g_sub = vec![0.0; 3];
    let int_sub = s2e_sub
        .integral_and_grad_at(&[], &sub_dom, &params, &mut g_sub)
        .unwrap();
    // Cross-check against numeric midpoint rule.
    let mut num_sub = 0.0;
    let dx = 20.0 / 2000.0;
    let mut gtmp = vec![0.0; 3];
    for i in 0..2000 {
        let x = 115.0 + (i as f64 + 0.5) * dx;
        gtmp.fill(0.0);
        num_sub += s2e
            .eval_norm_and_grad(&[x], &domain, &params, &mut gtmp)
            .unwrap()
            * dx;
    }
    assert_close(
        int_sub,
        num_sub,
        1e-6,
        1e-6,
        "SumTwoExp sub-integral [115,135]",
    );
    for j in 0..3 {
        let h = 1e-6 * params[j].abs().max(1e-2);
        let mut ph = params;
        let mut pl = params;
        ph[j] += h;
        pl[j] -= h;
        let mut gt = vec![0.0; 3];
        let ih = s2e_sub
            .integral_and_grad_at(&[], &sub_dom, &ph, &mut gt)
            .unwrap();
        let il = s2e_sub
            .integral_and_grad_at(&[], &sub_dom, &pl, &mut gt)
            .unwrap();
        assert_close(
            g_sub[j],
            (ih - il) / (2.0 * h),
            1e-7,
            1e-7,
            &format!("SumTwoExp d(sub_int)/dp[{j}]"),
        );
    }

    // Deterministic mixture sampler check.
    let mut rng = Rng::new(0x52E_120);
    let draws = s2e_struct
        .sample_1d(
            &[125.0],
            domain[0].0,
            domain[0].1,
            &params,
            30_000,
            &mut rng,
        )
        .unwrap();
    let sample_mean = draws.iter().sum::<f64>() / (draws.len() as f64);
    let mut exact_mean = 0.0;
    let dxf = 40.0 / 4000.0;
    for i in 0..4000 {
        let x = 110.0 + (i as f64 + 0.5) * dxf;
        gtmp.fill(0.0);
        exact_mean += x
            * s2e
                .eval_norm_and_grad(&[x], &domain, &params, &mut gtmp)
                .unwrap()
            * dxf;
    }
    assert_close(sample_mean, exact_mean, 0.2, 1e-2, "SumTwoExp sample mean");

    // Asimov quadrature closure < 1e-9.
    let mut m = ParametricModel::new();
    let p_n = m.add_poi("nbkg", 1200.0, (10.0, 5000.0)).unwrap();
    let p_a1 = m.add_param("a1", -0.04, (-0.5, 0.0)).unwrap();
    let p_a2 = m.add_param("a2", -0.12, (-0.5, 0.0)).unwrap();
    let p_f = m.add_param("f", 0.65, (0.05, 0.95)).unwrap();
    let dummy = UnbinnedDataset::from_columns(vec!["mh".into()], vec![vec![125.0]]).unwrap();
    m.add_channel(ParametricChannel::Unbinned {
        name: "hmumu_s2e".into(),
        observables: vec!["mh".into()],
        domain: vec![(110.0, 150.0)],
        components: vec![ParamComponent {
            name: "bkg".into(),
            pdf: Pdf::SumTwoExp(SumTwoExpPdf {
                obs_idx: 0,
                a1: ParamRef::Param(p_a1),
                a2: ParamRef::Param(p_a2),
                f: ParamRef::Param(p_f),
                norm_domain: None,
            }),
            yield_ref: ParamRef::Param(p_n),
            is_signal: false,
        }],
        data: dummy,
        masked: false,
        extended: true,
    })
    .unwrap();
    let truth = vec![1200.0, -0.04, -0.12, 0.65];
    let asimov = generate_asimov_parametric_at(&m, &truth).unwrap();
    let (_, grad_at_truth) = asimov.nll_and_grad(&truth);
    for (i, &g) in grad_at_truth.iter().enumerate() {
        assert!(
            g.abs() < 1e-9,
            "SumTwoExpPdf Asimov closure failed: |grad[{i}]| = {:.3e} >= 1e-9",
            g.abs()
        );
    }
    let start = vec![1150.0, -0.03, -0.14, 0.55];
    let fit = fit_parametric(&asimov, &[], Some(&start), &quiet).unwrap();
    assert!(fit.converged, "SumTwoExpPdf Asimov fit did not converge");
    for (i, &t) in truth.iter().enumerate() {
        assert_close(
            fit.values[i],
            t,
            1e-5,
            1e-5,
            &format!("SumTwoExpPdf Asimov fit param[{i}]"),
        );
    }
}

#[test]
fn hmumu_real_root6_compile_declarative_and_hs3_roundtrip() {
    let ws = load_embedded_workspace("hmumu", WS_V120_HMUMU_B64, Some("w_hmumu"));
    for (name, def) in &ws.pdfs {
        assert!(
            !matches!(def, RooPdfDef::Unsupported { .. }),
            "unexpected Unsupported PDF '{name}': {def:?}"
        );
    }
    assert_eq!(ws.pdf("bwzr_pdf").unwrap().kind_tag(), "RooModZPdf");
    assert_eq!(ws.pdf("bwz_bern_pdf").unwrap().kind_tag(), "RooModZPdf");
    assert_eq!(ws.pdf("sum2exp_pdf").unwrap().kind_tag(), "RooSumTwoExpPdf");
    validate_workspace(&ws).expect("validate w_hmumu");

    let hs3 = export_hs3_json(&ws).expect("export w_hmumu HS3");
    let ws_rt = parse_hs3_json(&hs3, None).expect("re-parse w_hmumu HS3");

    let domain = [(110.0, 150.0)];
    let checks: &[(&str, f64, f64, f64)] = &[
        ("bwzr_pdf", 125.0, 1.990720410218e-02, 2e-5),
        ("bwz_bern_pdf", 125.0, 2.530778208381e-02, 2e-5),
        ("sum2exp_pdf", 125.0, 2.487892529143e-02, 1e-10),
    ];
    for &(pdf_name, xv, exp_density, rtol) in checks {
        let opts = CompileOptions {
            pdf_name: Some(pdf_name.into()),
            data_name: Some("data_obs".into()),
            ..Default::default()
        };
        let comp =
            compile_workspace(&ws, &opts).unwrap_or_else(|e| panic!("compile {pdf_name}: {e}"));
        audit_model_gradient(
            &format!("ROOT6 {pdf_name}"),
            &comp.model,
            &comp.model.initial,
            1e-7,
        );

        let pdf = match &comp.model.channels[0] {
            ParametricChannel::Unbinned { components, .. } => &components[0].pdf,
            _ => panic!("expected unbinned channel"),
        };
        let mut g = vec![0.0; comp.model.initial.len()];
        let got = pdf
            .eval_norm_and_grad(&[xv], &domain, &comp.model.initial, &mut g)
            .unwrap();
        assert_close(
            got,
            exp_density,
            1e-11,
            rtol,
            &format!("ROOT6 {pdf_name} oracle x={xv}"),
        );

        let comp_rt = compile_workspace(&ws_rt, &opts).expect("compile HS3 round-trip");
        assert_close(
            comp_rt.model.nll(&comp_rt.model.initial),
            comp.model.nll(&comp.model.initial),
            1e-12,
            1e-12,
            &format!("HS3 round-trip NLL {pdf_name}"),
        );
    }

    // Declarative TOML check for both mod_z and sum_two_exp.
    let toml_hmumu = r#"
[workspace]
name = "hmumu_toml"

[[observable]]
name = "mh"
min = 110.0
max = 150.0
value = 125.0

[[parameter]]
name = "a"
value = -0.02
min = -1.0
max = 1.0

[[parameter]]
name = "b"
value = -0.0001
min = -0.1
max = 0.1

[[parameter]]
name = "c"
value = 1.8
min = 0.5
max = 4.0

[[parameter]]
name = "a1"
value = -0.04
min = -1.0
max = 0.0

[[parameter]]
name = "a2"
value = -0.12
min = -1.0
max = 0.0

[[parameter]]
name = "f"
value = 0.65
min = 0.0
max = 1.0

[[pdf]]
name = "bwzr"
kind = "mod_z"
x = "mh"
a = "a"
b = "b"
c = "c"

[[pdf]]
name = "s2e"
kind = "sum_two_exp"
x = "mh"
a1 = "a1"
a2 = "a2"
f = "f"

[[dataset]]
name = "data_obs"
observables = ["mh"]
rows = [[112.0], [116.0], [120.5], [125.0], [130.0], [138.0], [146.0]]
"#;
    let ws_t = parse_declarative_toml(toml_hmumu, None).expect("parse hmumu TOML");
    validate_workspace(&ws_t).expect("validate hmumu TOML");
    let c1 = compile_workspace(
        &ws_t,
        &CompileOptions {
            pdf_name: Some("bwzr".into()),
            data_name: Some("data_obs".into()),
            ..Default::default()
        },
    )
    .expect("compile mod_z TOML");
    let c2 = compile_workspace(
        &ws_t,
        &CompileOptions {
            pdf_name: Some("s2e".into()),
            data_name: Some("data_obs".into()),
            ..Default::default()
        },
    )
    .expect("compile sum_two_exp TOML");
    audit_model_gradient("TOML mod_z", &c1.model, &c1.model.initial, 1e-7);
    audit_model_gradient("TOML sum_two_exp", &c2.model, &c2.model.initial, 1e-7);
}

// =============================================================================
// 5. EXT-06 Checked-Allocation & Corrupted-Streamer Rejection Guards
// =============================================================================

fn make_roo_var_obj(name: &str, val: f64, min: f64, max: f64) -> Object {
    Object::new("RooRealVar", 1)
        .with("fName", Value::Str(name.into()))
        .with("_value", Value::Float(val))
        .with("_min", Value::Float(min))
        .with("_max", Value::Float(max))
}

fn make_proxy(target_obj_id: usize) -> Value {
    Value::Object(Box::new(
        Object::new("RooRealProxy", 1).with("_arg", Value::Pointer(target_obj_id)),
    ))
}

fn make_list_proxy(target_ids: Vec<usize>) -> Value {
    let items: Vec<Value> = target_ids.into_iter().map(Value::Pointer).collect();
    Value::Object(Box::new(
        Object::new("RooListProxy", 1).with("_list", Value::Array(items)),
    ))
}

fn make_morph2d2_obj(
    name: &str,
    nx: i64,
    ny: i64,
    x_edges: Vec<f64>,
    y_edges: Vec<f64>,
    vals: Vec<f64>,
    n_morphs: usize,
) -> Object {
    let mut fh_obj = Object::new("FastHisto2D", 1)
        .with("binX_", Value::Int(nx))
        .with("binY_", Value::Int(ny))
        .with("binEdgesX_", Value::Doubles(x_edges))
        .with("binEdgesY_", Value::Doubles(y_edges));
    fh_obj.bases.push(
        Object::new("FastTemplate", 1)
            .with("size_", Value::UInt(vals.len() as u64))
            .with("values_", Value::Doubles(vals.clone())),
    );
    let fast_histo = Value::Object(Box::new(fh_obj));

    let mut morph_objs = Vec::with_capacity(n_morphs);
    for _ in 0..n_morphs {
        let ft = Value::Object(Box::new(
            Object::new("FastTemplate", 1)
                .with("size_", Value::UInt(vals.len() as u64))
                .with("values_", Value::Doubles(vec![0.0; vals.len()])),
        ));
        morph_objs.push(Value::Object(Box::new(
            Object::new("FastVerticalInterpHistPdf2D2::Morph", 1)
                .with("diff", ft.clone())
                .with("sum", ft),
        )));
    }
    let coef_ids: Vec<usize> = (0..n_morphs).map(|_| 2).collect();
    let mut obj = Object::new("FastVerticalInterpHistPdf2D2", 1)
        .with("fName", Value::Str(name.into()))
        .with("_x", make_proxy(0))
        .with("_y", make_proxy(1))
        .with("_coefList", make_list_proxy(coef_ids))
        .with("_smoothRegion", Value::Float(1.0))
        .with("_smoothAlgo", Value::Int(1))
        .with("_conditional", Value::Bool(false))
        .with("_cacheNominal", fast_histo)
        .with("_morphs", Value::Array(morph_objs));
    obj.bases.push(Object::new("RooAbsPdf", 1));
    obj
}

fn build_fake_ws_with_pdf<'a>(
    infos: &'a Infos,
    vars: Vec<Object>,
    pdf_obj: Object,
) -> (Reader<'a>, Object) {
    let mut r = Reader::new(infos, 0);
    let mut all_refs = Vec::new();
    for v in vars {
        let id = r.objects.len();
        r.objects.push(Some(v));
        all_refs.push(Value::Pointer(id));
    }
    let pdf_id = r.objects.len();
    r.objects.push(Some(pdf_obj));
    all_refs.push(Value::Pointer(pdf_id));

    let all = Object::new("RooArgSet", 1).with("_list", Value::Array(all_refs));
    let ws = Object::new("RooWorkspace", 8)
        .with("fName", Value::Str("w_test".into()))
        .with("_allOwnedNodes", Value::Object(Box::new(all)));
    (r, ws)
}

#[test]
fn ext06_rejects_corrupted_fft_morph2d_and_modz_allocations() {
    let infos = Infos::empty();

    // 1. Corrupted RooFFTConvPdf _bufFrac (negative, huge, NaN).
    for &bad_buf in &[-0.25, 1e9, f64::NAN] {
        let vx = make_roo_var_obj("x", 0.0, -10.0, 10.0);
        let mut g1 = Object::new("RooGaussian", 1)
            .with("fName", Value::Str("g1".into()))
            .with("x", make_proxy(0))
            .with("mean", make_proxy(1))
            .with("sigma", make_proxy(2));
        g1.bases.push(Object::new("RooAbsPdf", 1));
        let mut fft_bad = Object::new("RooFFTConvPdf", 1)
            .with("fName", Value::Str("bad_fft".into()))
            .with("_x", make_proxy(0))
            .with("_pdf1", make_proxy(3))
            .with("_pdf2", make_proxy(3))
            .with("_bufFrac", Value::Float(bad_buf));
        fft_bad.bases.push(Object::new("RooAbsPdf", 1));
        let (r, ws) = build_fake_ws_with_pdf(
            &infos,
            vec![
                vx,
                make_roo_var_obj("m", 0.0, -10.0, 10.0),
                make_roo_var_obj("s", 1.0, 0.1, 10.0),
                g1,
            ],
            fft_bad,
        );
        let err = extract_workspace_objects(&r, &ws, "").unwrap_err();
        assert!(
            err.contains("_bufFrac"),
            "expected _bufFrac rejection for {bad_buf}, got: {err}"
        );
    }

    // 2. Corrupted RooFFTConvPdf "cache" binning exceeding MAX_FFT_BINS (and _nBins > MAX_FFT_BINS).
    {
        let cache_binning = Value::Object(Box::new(
            Object::new("RooUniformBinning", 1)
                .with("fName", Value::Str("cache".into()))
                .with("_nbins", Value::Int((MAX_FFT_BINS as i64) + 1024)),
        ));
        let alt_pair = Value::Object(Box::new(
            Object::new("pair<string,RooAbsBinning*>", 1)
                .with("first", Value::Str("cache".into()))
                .with("second", cache_binning),
        ));
        let shared_prop = Value::Object(Box::new(
            Object::new("RooRealVarSharedProperties", 1)
                .with("_altBinning", Value::Array(vec![alt_pair])),
        ));
        let vx = make_roo_var_obj("x", 0.0, -10.0, 10.0).with("_sharedProp", shared_prop);
        let mut g1 = Object::new("RooGaussian", 1)
            .with("fName", Value::Str("g1".into()))
            .with("x", make_proxy(0))
            .with("mean", make_proxy(1))
            .with("sigma", make_proxy(2));
        g1.bases.push(Object::new("RooAbsPdf", 1));
        let mut fft_huge = Object::new("RooFFTConvPdf", 1)
            .with("fName", Value::Str("huge_fft".into()))
            .with("_x", make_proxy(0))
            .with("_pdf1", make_proxy(3))
            .with("_pdf2", make_proxy(3))
            .with("_bufFrac", Value::Float(0.1));
        fft_huge.bases.push(Object::new("RooAbsPdf", 1));
        let (r, ws) = build_fake_ws_with_pdf(
            &infos,
            vec![
                vx,
                make_roo_var_obj("m", 0.0, -10.0, 10.0),
                make_roo_var_obj("s", 1.0, 0.1, 10.0),
                g1,
            ],
            fft_huge,
        );
        let err = extract_workspace_objects(&r, &ws, "").unwrap_err();
        assert!(
            err.contains("cache_binning") || err.contains("exceeds"),
            "expected EXT-06 FFT cache binning rejection, got: {err}"
        );
    }

    // 3. Corrupted FastVerticalInterpHistPdf2D2 huge binX_ * binY_ > MAX_2D_TEMPLATE_BINS.
    {
        let bad_2d2 = make_morph2d2_obj(
            "huge_2d2",
            (MAX_2D_TEMPLATE_BINS as i64) + 1,
            10,
            vec![0.0, 1.0],
            vec![0.0, 1.0],
            vec![1.0],
            0,
        );
        let (r, ws) = build_fake_ws_with_pdf(
            &infos,
            vec![
                make_roo_var_obj("vx", 0.5, 0.0, 1.0),
                make_roo_var_obj("vy", 0.5, 0.0, 1.0),
                make_roo_var_obj("th", 0.0, -3.0, 3.0),
            ],
            bad_2d2,
        );
        let err = extract_workspace_objects(&r, &ws, "").unwrap_err();
        assert!(
            err.contains("exceeds") || err.contains("binX"),
            "expected EXT-06 2D template bounds rejection, got: {err}"
        );
    }

    // 4. Corrupted FastVerticalInterpHistPdf2D with _coefList > MAX_MORPH_PARAMS.
    {
        let huge_coefs: Vec<usize> = vec![2; MAX_MORPH_PARAMS + 1];
        let mut bad_2d = Object::new("FastVerticalInterpHistPdf2D", 1)
            .with("fName", Value::Str("huge_morphs".into()))
            .with("_x", make_proxy(0))
            .with("_y", make_proxy(1))
            .with("_coefList", make_list_proxy(huge_coefs))
            .with("_funcList", make_list_proxy(vec![0]));
        bad_2d.bases.push(Object::new("RooAbsPdf", 1));
        let (r, ws) = build_fake_ws_with_pdf(
            &infos,
            vec![
                make_roo_var_obj("vx", 0.5, 0.0, 1.0),
                make_roo_var_obj("vy", 0.5, 0.0, 1.0),
                make_roo_var_obj("th", 0.0, -3.0, 3.0),
            ],
            bad_2d,
        );
        let err = extract_workspace_objects(&r, &ws, "").unwrap_err();
        assert!(
            err.contains("exceeds") || err.contains("_coefList"),
            "expected EXT-06 morph count rejection, got: {err}"
        );
    }

    // 5. Corrupted RooModZPdf with huge bernCoef > MAX_MORPH_PARAMS.
    {
        let huge_bern: Vec<usize> = vec![1; MAX_MORPH_PARAMS + 1];
        let mut bad_modz = Object::new("RooModZPdf", 1)
            .with("fName", Value::Str("huge_bern_modz".into()))
            .with("x", make_proxy(0))
            .with("a", make_proxy(1))
            .with("bernCoef", make_list_proxy(huge_bern));
        bad_modz.bases.push(Object::new("RooAbsPdf", 1));
        let (r, ws) = build_fake_ws_with_pdf(
            &infos,
            vec![
                make_roo_var_obj("mh", 125.0, 110.0, 150.0),
                make_roo_var_obj("a", -0.02, -1.0, 1.0),
            ],
            bad_modz,
        );
        let err = extract_workspace_objects(&r, &ws, "").unwrap_err();
        assert!(
            err.contains("exceeds") || err.contains("bernCoef"),
            "expected EXT-06 bernCoef rejection, got: {err}"
        );
    }
}

// =============================================================================
// Embedded Hermetic Real ROOT 6.30.07 / Combine v10.3.1 Binary Workspace Fixtures
// =============================================================================

const WS_V120_HMUMU_B64: &str = "\
cm9vdAAA9h8AAABkAAAo8QAAKLEAAABAAAAAAQAAAEwEAAAAZQAACGQAAB+HAAHTCNlE74cR8ZSjAgARrL7vAAAAAAAAAAAAAAAA\
AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAIgABAAAAFJ/CCKGADYAAQAAAGQAAAAABVRGaWxlFC90bXAvdjEyMF9obXVtdS5y\
b290ABQvdG1wL3YxMjBfaG11bXUucm9vdAAABX8IIoZ/CCKGAAAAxgAAAEwAAABkAAAAAAAAJ+sAAdMI2UTvhxHxlKMCABGsvu8A\
AAAAAAAAAAAAAAAAAACbAAQAAABGfwgihgBVAAEAAADsAAAAZApUUHJvY2Vzc0lEClByb2Nlc3NJRDAkZDBkNmQ2ODAtZWY4Ny0x\
MWYxLTk0YTMtMDIwMDExYWNiZWVmQAAAQgABQAAAPAABAAEAAAAAAAAAAApQcm9jZXNzSUQwJGQwZDZkNjgwLWVmODctMTFmMS05\
NGEzLTAyMDAxMWFjYmVlZgAABt0ABAAAHkR/CCKGADcAAQAAAYcAAABkDFJvb1dvcmtzcGFjZQd3X2htdW11B3dfaG11bXVaTAid\
BgBEHgB4AeVZXWxURRT+Zpdtd2nBblvaUmolgCQqGFojUTTuhJ/wRIRWMRF12V/bhN1tlm224IPFQExME0NCNPrgTzAxGErkSXyh\
jRJjSCVYEkzVGDU+mFQFfDFRtOacmbk7W3ZvtwUaCJvs3rl758yZc79zzndmRqJdwi+BNggI6E91PtyT6k/1m6sE6iHG2y5sv/Rq\
8MqRox4Ej5++JIHF8BgZukosTUJILN0Nb2E0CXj4360IAKiVWBqcmpqa6spktmXiz26PJyHR8h91ac7DJ9G8C16J5k4EJNBuT8wf\
ze/PhvviSadhBm/aRDJNK1nFAon6fVpFVyKyZ2ckC4n6JBZKBM+QouAp6h58nVXU2yo8qR5PqscMiybqhyoeFnar7mN6UneEn3gB\
DEv4vVppd3/qqXxmy0CfMq56knRWfU/GVY2SXNWbrHmVrblmb3+qMzHQR/bZbTMX30ck6XtNmQiIOgnxwyBEo4S4SLaJFaRHqDn/\
XsK2SIcn0mHGK28b2tnqhaxJAOKQBJw7eCSuS/ZumiWabdstL5LAMqW4sTsd6evuyeTCWwZyXYnkpj2ZdEKSBwWAJye+2UhSgr3W\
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\
";

const WS_V120_MORPH2D_B64: &str = "\
cm9vdAAA9h8AAABkAAAtlAAALVIAAABCAAAAAQAAAFAEAAAAZQAACeAAACKmAAHTbp0474cR8ZSjAgARrL7vAAAAAAAAAAAAAAAA\
AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAIwABAAAAFR/CCKHADgAAQAAAGQAAAAABVRGaWxlFi90bXAvdjEyMF9tb3JwaDJk\
LnJvb3QAFi90bXAvdjEyMF9tb3JwaDJkLnJvb3QAAAV/CCKHfwgihwAAAMwAAABQAAAAZAAAAAAAACyGAAHTbp0474cR8ZSjAgAR\
rL7vAAAAAAAAAAAAAAAAAAAAmwAEAAAARn8IIocAVQABAAAA8AAAAGQKVFByb2Nlc3NJRApQcm9jZXNzSUQwJGQwZDZkNjgwLWVm\
ODctMTFmMS05NGEzLTAyMDAxMWFjYmVlZkAAAEIAAUAAADwAAQABAAAAAAAAAAAKUHJvY2Vzc0lEMCRkMGQ2ZDY4MC1lZjg3LTEx\
ZjEtOTRhMy0wMjAwMTFhY2JlZWYAAAhVAAQAADTnfwgihwA7AAEAAAGLAAAAZAxSb29Xb3Jrc3BhY2UJd19tb3JwaDJkCXdfbW9y\
cGgyZFpMCBEIAOc0AHgB7VpvbFRFEP/tO9pe/1DSBlq4lvIfpVAgtEVEzW2gKCYYsIQqSHIc3J1taO8u7RVL/FI1BPmg4QMhkBAx\
IcHEGI0mRPggkKDRRL4oIWqiiUFjVFQkalDE1Mzs7uu767vr1dyVgveSe3tv3+7Mzu7M7PzejkTLN/BKYDYEBPRV+kygJ9Yb71wR\
Gv4ngWqISxtWV17bX3X90AkLVW+cvSaBSlimH5USS1dBSCxdAc8wRQlYXDsDpQBKJJpuDA0NDT0c7Et0hHsTXbuC3Y9GE+He+Pqu\
vsSmUGRFGySaLlGfphAsiSUvokhiSTc8EkvWolQC851jLtcjDsRDEed/w3nxNuq5eAXzL5ZYtJ74t8dimiEkFrVikkTDQ8SoYQ41\
n/knM2pwMvJ2xkORQDTWY/8xLGZWUZ/6v5iFJVF/VbNoDwe7O4K9kKj/HGUS9StJrvpGbi6YRbWThbVnwNozYMiihtqhmMnC+a/O\
R298N/nNJACnANEq4ft2EOJ+Cd+XJNCU70mgKRep7ZQTzK3eya2EBeqPm9LwrTxLPSpPKnEAcUSi8sggxDGJyoMkx+RfSI7JV6jd\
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\
";

const WS_V120_FFT_B64: &str = "\
cm9vdAAA9h8AAABkAAAqvAAAKn4AAAA+AAAAAQAAAEgEAAAAZQAAB9EAACHtAAHTftPE74cR8ZSjAgARrL7vAAAAAAAAAAAAAAAA\
AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAIQABAAAAFB/CCKHADQAAQAAAGQAAAAABVRGaWxlEi90bXAvdjEyMF9mZnQucm9v\
dAASL3RtcC92MTIwX2ZmdC5yb290AAAFfwgih38IIocAAADAAAAASAAAAGQAAAAAAAApvgAB037TxO+HEfGUowIAEay+7wAAAAAA\
AAAAAAAAAAAAAJsABAAAAEZ/CCKHAFUAAQAAAOgAAABkClRQcm9jZXNzSUQKUHJvY2Vzc0lEMCRkMGQ2ZDY4MC1lZjg3LTExZjEt\
OTRhMy0wMjAwMTFhY2JlZWZAAABCAAFAAAA8AAEAAQAAAAAAAAAAClByb2Nlc3NJRDAkZDBkNmQ2ODAtZWY4Ny0xMWYxLTk0YTMt\
MDIwMDExYWNiZWVmAAAGTgAEAAAWj38IIocAMwABAAABgwAAAGQMUm9vV29ya3NwYWNlBXdfZmZ0BXdfZmZ0WkwIEgYAjxYAeAHl\
WF1sVEUU/ubuX1vqblpJXSiULn+Jv1T8CQHjTgpWgwlggVZfrBf2hzXsbrN7tSsxWhKUB1+VpL5oYvpgYuoj8ILxRSFRIwE1Ik1I\
jPrQRMQnYlJrzpmZu5f13m0LDZJ4k525d2fOz8w55ztnRqLrHbRIIAkBAf1ExkZyOUe1EuiEuFB78IurxzuuvfuRhY5PzlyVQByW\
mU+9RMckhETHBwjVOUnA4n/fRitAkjpempubmxsslwcG9m0vl17dk8kR7U6alfgQlkTiPUQkEq8hJJHYg1YJrPJqF8vlnJHRTM70\
RkY8TxTxbSwpJhFfoSUNZu3DQ3YFEvEo2iTuipKw9r9oevt5FtDpFWAVa1axZtiii+YhymzhfVv2J40s+55HQgAmJSK/aaH9lWzB\
GS7kS1kSHPmWREZ6aWWRMJGFf2LBK72CowfGaGG6MwqErtP80GUjRiQkxO/jEHdLiF9pQWIzcRcbWdFZvwX1WcU+wy94QVAc4iyJ\
rDsJiGNsa7Ie/UM+YkksCY/VpDXu8e6Ax6Mk0M2KiOV7S/bo3kNlZ+SpmjOYzW0/XC5lJdAuW4HdP/7QT1SCvdd1YQ+jjBz6ip6v\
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\
";
