//! Wave 3 (`v0.6.0`) Stage 3C Cross-Module Verification & Live ROOT 6.30.07 / CMS Combine v10.3.1
//! Independent Adversarial Oracle Suite.
//!
//! Audits the full integrated Wave 3 pipeline end-to-end:
//! `src/pdfs/` → `src/workspace/{streamer,graph,declarative,compile}.rs` → `src/parametric.rs`
//! → `src/discrete.rs` → `src/plots/{parametric,discrete}.rs`.
//!
//! All live ROOT 6.30.07 / CMS Combine v10.3.1 reference numbers are embedded so
//! `cargo test --offline --test wave3_oracle` and
//! `cargo test --offline --no-default-features --test wave3_oracle` run 100% deterministically offline.

#![allow(clippy::excessive_precision, clippy::approx_constant)]

mod common;
use common::assert_close;

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};

use hep_combine::discrete::{
    envelope_limits, envelope_significance, fit_discrete, profile_envelope_1d, run_bias_study,
    BiasStudyConfig, DiscreteModel, EnvelopeStrategy,
};
use hep_combine::fit::Rng;
use hep_combine::parametric::{
    asymptotic_limits_parametric, fit_parametric, fit_parametric_with, significance_parametric,
    ParametricChannel, ParametricFitOptions, ParametricModel,
};
#[cfg(feature = "plots")]
use hep_combine::plots::discrete::{
    plot_bias_study, plot_envelope_scan, BiasPlotMode, BiasPlotOptions, EnvelopePlotOptions,
};
#[cfg(feature = "plots")]
use hep_combine::plots::parametric::{plot_parametric_fit, ParametricPlotOptions};
use hep_combine::quiet;
use hep_combine::stats::{LimitsOptions, SignificanceOptions};
use hep_combine::workspace::compile::{
    compile_parametric_datacard, compile_workspace, CompileOptions,
};
use hep_combine::workspace::declarative::{
    export_hs3_json, parse_declarative_toml, parse_hs3_json,
};
use hep_combine::workspace::read_rooworkspace;

static TMP_COUNTER: AtomicUsize = AtomicUsize::new(0);

fn fixture_path(rel: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/vectors")
        .join(rel)
}

fn unique_temp_dir(tag: &str) -> PathBuf {
    let n = TMP_COUNTER.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!(
        "hep_combine_wave3_oracle_{}_{}_{}",
        tag,
        std::process::id(),
        n
    ));
    std::fs::create_dir_all(&dir).expect("create temp dir");
    dir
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
        let mut p_hi = params.to_vec();
        let mut p_lo = params.to_vec();
        p_hi[j] += h;
        p_lo[j] -= h;
        let fd = (model.nll(&p_hi) - model.nll(&p_lo)) / (2.0 * h);
        assert_close(
            grad[j],
            fd,
            1e-6,
            1e-6,
            &format!("{label} grad[{}='{}']", j, model.names[j]),
        );
    }
}

/// Map a probe vector from `src` parameter ordering onto `dst` parameter ordering by name.
fn map_point_by_name(src: &ParametricModel, dst: &ParametricModel, src_pt: &[f64]) -> Vec<f64> {
    let mut out = dst.initial.clone();
    for (i, name) in src.names.iter().enumerate() {
        let j = dst
            .index(name)
            .unwrap_or_else(|| panic!("parameter '{name}' missing from target model"));
        out[j] = src_pt[i];
    }
    out
}

/// Mark named parameters constant on a `DiscreteModel`'s base model (deduplicated).
fn mark_constants(dm: &mut DiscreteModel, names: &[&str]) {
    for &name in names {
        let idx = dm
            .base
            .index(name)
            .unwrap_or_else(|| panic!("mark_constants: unknown parameter '{name}'"));
        if !dm.base.constant.contains(&idx) {
            dm.base.constant.push(idx);
        }
    }
}

#[cfg(feature = "plots")]
fn assert_valid_plot_file(path: &Path) {
    let bytes = std::fs::read(path)
        .unwrap_or_else(|e| panic!("failed to read rendered plot {}: {e}", path.display()));
    assert!(
        bytes.len() > 128,
        "plot file {} is unexpectedly small ({} bytes)",
        path.display(),
        bytes.len()
    );
    match path.extension().and_then(|s| s.to_str()) {
        Some("png") => {
            assert_eq!(
                &bytes[..8],
                b"\x89PNG\r\n\x1a\n",
                "{}: invalid PNG signature",
                path.display()
            );
        }
        Some("svg") => {
            let text = std::str::from_utf8(&bytes).expect("SVG must be valid UTF-8");
            assert!(
                text.contains("<svg") && text.contains("</svg>"),
                "{}: invalid SVG content",
                path.display()
            );
        }
        Some("pdf") => {
            assert!(
                bytes.starts_with(b"%PDF-"),
                "{}: invalid PDF header",
                path.display()
            );
            let tail = String::from_utf8_lossy(&bytes[bytes.len().saturating_sub(64)..]);
            assert!(
                tail.contains("%%EOF"),
                "{}: missing PDF %%EOF trailer",
                path.display()
            );
        }
        other => panic!("unexpected plot extension: {other:?}"),
    }
}

// =============================================================================
// Suite 2: HS3 v0.2 Lossless Full Discrete Round-Trip Parity (< 1e-9)
// =============================================================================

#[test]
fn oracle_w3_o2_hs3_v02_full_discrete_roundtrip_parity() {
    // Helper verifying bit-tight (< 1e-9) parity across NLL, analytic gradients, fit_discrete,
    // profile_envelope_1d, envelope_significance, and (optionally) envelope_limits.
    let assert_discrete_roundtrip = |tag: &str,
                                     dm_root: &DiscreteModel,
                                     dm_hs3: &DiscreteModel,
                                     poi: &str,
                                     scan_grid: &[f64],
                                     sig_opts: &SignificanceOptions,
                                     run_limits: bool| {
        assert_eq!(
            dm_root.base.channels.len(),
            dm_hs3.base.channels.len(),
            "{tag}: channel count mismatch"
        );
        assert_eq!(
            dm_root.slots.len(),
            dm_hs3.slots.len(),
            "{tag}: discrete slot count mismatch"
        );
        assert_eq!(
            dm_root.base.constraints.len(),
            dm_hs3.base.constraints.len(),
            "{tag}: constraint count mismatch"
        );
        assert_eq!(
            dm_root.total_combinations(),
            dm_hs3.total_combinations(),
            "{tag}: combination count mismatch"
        );

        // 1. NLL & analytic gradients across EVERY discrete combination!
        for combo in dm_root.enumerate_combinations() {
            let (mat_r, _, pen_r) = dm_root.materialize(&combo).unwrap();
            let (mat_h, _, pen_h) = dm_hs3.materialize(&combo).unwrap();
            assert_close(
                pen_h,
                pen_r,
                1e-12,
                1e-12,
                &format!("{tag} combo {combo:?} penalty"),
            );
            let pt_r = mat_r.initial.clone();
            let pt_h = map_point_by_name(&mat_r, &mat_h, &pt_r);
            let (nll_r, grad_r) = mat_r.nll_and_grad(&pt_r);
            let (nll_h, grad_h) = mat_h.nll_and_grad(&pt_h);
            assert_close(
                nll_h,
                nll_r,
                1e-11,
                1e-11,
                &format!("{tag} combo {combo:?} NLL"),
            );
            for (i, name) in mat_r.names.iter().enumerate() {
                let j = mat_h.index(name).unwrap();
                assert_close(
                    grad_h[j],
                    grad_r[i],
                    1e-11,
                    1e-11,
                    &format!("{tag} combo {combo:?} grad[{name}]"),
                );
            }
        }

        // 2. Global fit_discrete parity (< 1e-9).
        let fit_r = fit_discrete(dm_root, &[], EnvelopeStrategy::Exhaustive, &quiet).unwrap();
        let fit_h = fit_discrete(dm_hs3, &[], EnvelopeStrategy::Exhaustive, &quiet).unwrap();
        assert!(fit_r.best_fit.converged, "{tag}: ROOT fit_discrete failed");
        assert!(fit_h.best_fit.converged, "{tag}: HS3 fit_discrete failed");
        assert_eq!(fit_h.best_combo, fit_r.best_combo, "{tag}: best_combo");
        assert_eq!(fit_h.best_labels, fit_r.best_labels, "{tag}: best_labels");
        assert_close(
            fit_h.penalized_nll,
            fit_r.penalized_nll,
            1e-10,
            1e-10,
            &format!("{tag} fit_discrete penalized_nll"),
        );
        assert_close(
            fit_h.raw_nll,
            fit_r.raw_nll,
            1e-10,
            1e-10,
            &format!("{tag} fit_discrete raw_nll"),
        );
        assert_close(
            fit_h.penalty,
            fit_r.penalty,
            1e-12,
            1e-12,
            &format!("{tag} fit_discrete penalty"),
        );
        assert_close(
            fit_h.bma_free_energy(),
            fit_r.bma_free_energy(),
            1e-10,
            1e-10,
            &format!("{tag} fit_discrete bma_free_energy"),
        );
        for name in &fit_r.best_fit.names {
            let (vr, er) = fit_val(&fit_r.best_fit, name);
            let (vh, eh) = fit_val(&fit_h.best_fit, name);
            assert_close(vh, vr, 1e-9, 1e-9, &format!("{tag} MLE[{name}]"));
            if er.is_finite() && eh.is_finite() {
                assert_close(eh, er, 1e-9, 1e-9, &format!("{tag} ERR[{name}]"));
            }
        }

        // 3. Multi-point profile_envelope_1d parity (< 1e-9).
        let env_r = profile_envelope_1d(
            dm_root,
            poi,
            scan_grid,
            &[],
            EnvelopeStrategy::Exhaustive,
            &quiet,
        )
        .unwrap();
        let env_h = profile_envelope_1d(
            dm_hs3,
            poi,
            scan_grid,
            &[],
            EnvelopeStrategy::Exhaustive,
            &quiet,
        )
        .unwrap();
        assert_eq!(env_h.points.len(), env_r.points.len());
        assert_eq!(env_h.combo_labels, env_r.combo_labels);
        assert_eq!(
            env_h.switching_points.len(),
            env_r.switching_points.len(),
            "{tag}: switching_points len"
        );
        for (i, (pr, ph)) in env_r.points.iter().zip(env_h.points.iter()).enumerate() {
            assert_eq!(
                ph.winning_combo, pr.winning_combo,
                "{tag} scan[{i}] winning_combo"
            );
            assert_close(
                ph.delta_2nll,
                pr.delta_2nll,
                1e-9,
                1e-9,
                &format!("{tag} scan[{i}] delta_2nll"),
            );
            assert_close(
                ph.bma_delta_2nll,
                pr.bma_delta_2nll,
                1e-9,
                1e-9,
                &format!("{tag} scan[{i}] bma_delta_2nll"),
            );
            for (c, (&vr, &vh)) in pr
                .per_combo_delta_2nll
                .iter()
                .zip(ph.per_combo_delta_2nll.iter())
                .enumerate()
            {
                assert_close(vh, vr, 1e-9, 1e-9, &format!("{tag} scan[{i}] combo[{c}]"));
            }
        }
        if let (Some((lr, hr)), Some((lh, hh))) = (env_r.interval_68, env_h.interval_68) {
            assert_close(lh, lr, 1e-9, 1e-9, &format!("{tag} interval_68.lo"));
            assert_close(hh, hr, 1e-9, 1e-9, &format!("{tag} interval_68.hi"));
        } else {
            assert_eq!(env_h.interval_68.is_some(), env_r.interval_68.is_some());
        }

        // 4. envelope_significance parity (< 1e-9).
        let sig_r =
            envelope_significance(dm_root, sig_opts, EnvelopeStrategy::Exhaustive, &quiet).unwrap();
        let sig_h =
            envelope_significance(dm_hs3, sig_opts, EnvelopeStrategy::Exhaustive, &quiet).unwrap();
        assert_close(
            sig_h.significance,
            sig_r.significance,
            1e-9,
            1e-9,
            &format!("{tag} envelope_significance Z"),
        );
        assert_close(
            sig_h.q0,
            sig_r.q0,
            1e-9,
            1e-9,
            &format!("{tag} envelope_significance q0"),
        );
        assert_close(
            sig_h.best_r,
            sig_r.best_r,
            1e-9,
            1e-9,
            &format!("{tag} envelope_significance best_r"),
        );

        // 5. envelope_limits parity (< 1e-9) on signal-strength POI models.
        if run_limits {
            let lim_opts = LimitsOptions::default();
            let lim_r =
                envelope_limits(dm_root, &lim_opts, EnvelopeStrategy::Exhaustive, &quiet).unwrap();
            let lim_h =
                envelope_limits(dm_hs3, &lim_opts, EnvelopeStrategy::Exhaustive, &quiet).unwrap();
            assert_close(
                lim_h.observed.unwrap(),
                lim_r.observed.unwrap(),
                1e-9,
                1e-9,
                &format!("{tag} envelope_limits obs"),
            );
            for q in 0..5 {
                assert_close(
                    lim_h.expected[q],
                    lim_r.expected[q],
                    1e-9,
                    1e-9,
                    &format!("{tag} envelope_limits exp[{q}]"),
                );
            }
        }
    };

    // --- 2A. Fixture 1: t2w_parametric_ws.root (text2workspace.py + RooMultiPdf + ProcessNormalization) ---
    {
        let ws_root = read_rooworkspace(&fixture_path("wave3/t2w_parametric_ws.root"), None)
            .expect("read t2w_parametric_ws.root");
        let hs3_json = export_hs3_json(&ws_root).expect("export t2w HS3 v0.2");
        let ws_hs3 = parse_hs3_json(&hs3_json, None).expect("parse t2w HS3 v0.2");

        let cw_root = compile_workspace(&ws_root, &CompileOptions::default()).unwrap();
        let cw_hs3 = compile_workspace(&ws_hs3, &CompileOptions::default()).unwrap();
        let dm_root = DiscreteModel::from_compiled(&cw_root).unwrap();
        let dm_hs3 = DiscreteModel::from_compiled(&cw_hs3).unwrap();
        assert_eq!(dm_root.slots.len(), 1);
        assert_eq!(dm_root.total_combinations(), 2);

        assert_discrete_roundtrip(
            "t2w_parametric_ws",
            &dm_root,
            &dm_hs3,
            "r",
            &[0.0, 0.15, 0.25, 0.4, 0.6, 0.8],
            &SignificanceOptions::default(),
            true,
        );
    }

    // --- 2B. Fixture 2: hgg_multipdf_ws.root (4-PDF RooMultiPdf + RooDoubleCBFast + data_unw) ---
    {
        let ws_root = read_rooworkspace(&fixture_path("wave3/hgg_multipdf_ws.root"), Some("w"))
            .expect("read hgg_multipdf_ws.root");
        let hs3_json = export_hs3_json(&ws_root).expect("export hgg HS3 v0.2");
        let ws_hs3 = parse_hs3_json(&hs3_json, None).expect("parse hgg HS3 v0.2");

        let opts = CompileOptions {
            pois: Some(vec!["nsig".to_string()]),
            ..CompileOptions::default()
        };
        let cw_root = compile_workspace(&ws_root, &opts).unwrap();
        let cw_hs3 = compile_workspace(&ws_hs3, &opts).unwrap();
        let mut dm_root = DiscreteModel::from_compiled(&cw_root).unwrap();
        let mut dm_hs3 = DiscreteModel::from_compiled(&cw_hs3).unwrap();
        assert_eq!(dm_root.slots.len(), 1);
        assert_eq!(dm_root.total_combinations(), 4);

        // Fix signal DCB shape parameters (standard H->gg profiling where signal shape is fixed).
        let sig_shape = ["MH", "sig_sigma", "sig_a1", "sig_n1", "sig_a2", "sig_n2"];
        mark_constants(&mut dm_root, &sig_shape);
        mark_constants(&mut dm_hs3, &sig_shape);

        assert_discrete_roundtrip(
            "hgg_multipdf_ws",
            &dm_root,
            &dm_hs3,
            "nsig",
            &[0.0, 1.5, 3.0, 4.5, 6.0],
            &SignificanceOptions::default(),
            true,
        );
    }

    // --- 2C. Fixture 3: simul_2d_ws.root (RooSimultaneous + 2D conditional ProdPdf + Voigtian + snapshot) ---
    {
        let ws_root = read_rooworkspace(&fixture_path("wave3/simul_2d_ws.root"), Some("w_simul"))
            .expect("read simul_2d_ws.root");
        let hs3_json = export_hs3_json(&ws_root).expect("export simul_2d HS3 v0.2");
        let ws_hs3 = parse_hs3_json(&hs3_json, None).expect("parse simul_2d HS3 v0.2");

        let opts = CompileOptions {
            apply_snapshot: Some("prefit_snap".to_string()),
            ..CompileOptions::default()
        };
        let cw_root = compile_workspace(&ws_root, &opts).unwrap();
        let cw_hs3 = compile_workspace(&ws_hs3, &opts).unwrap();
        let mut dm_root = DiscreteModel::from_compiled(&cw_root).unwrap();
        let mut dm_hs3 = DiscreteModel::from_compiled(&cw_hs3).unwrap();
        assert_eq!(dm_root.slots.len(), 0);
        assert_eq!(dm_root.total_combinations(), 1);

        let fixed_shape = ["dm", "voigt_width", "voigt_sigma", "y_sig"];
        mark_constants(&mut dm_root, &fixed_shape);
        mark_constants(&mut dm_hs3, &fixed_shape);

        // Verify snapshot value preserved identically across HS3 v0.2 roundtrip.
        let mu0_r = dm_root.base.initial[dm_root.base.index("mu0").unwrap()];
        let mu0_h = dm_hs3.base.initial[dm_hs3.base.index("mu0").unwrap()];
        assert_close(mu0_h, 125.0, 1e-12, 1e-12, "simul_2d HS3 snapshot mu0");
        assert_close(mu0_h, mu0_r, 1e-12, 1e-12, "simul_2d HS3 vs ROOT mu0");

        let sig_opts = SignificanceOptions::default()
            .with_uncapped(true)
            .with_signal_for_significance(125.0);
        assert_discrete_roundtrip(
            "simul_2d_ws",
            &dm_root,
            &dm_hs3,
            "mu0",
            &[120.5, 122.0, 124.0, 125.0, 126.5],
            &sig_opts,
            false,
        );
    }
}

// =============================================================================
// Suite 6: Multi-Category 3x3x3 Declarative TOML B&B, Stat-Only, Bias-Study & Plots
// =============================================================================

fn sample_truncated_exp(rng: &mut Rng, lam: f64, lo: f64, hi: f64, n: usize) -> Vec<f64> {
    let e_lo = (lam * lo).exp();
    let e_hi = (lam * hi).exp();
    (0..n)
        .map(|_| {
            let u = rng.uniform();
            (e_lo + u * (e_hi - e_lo)).ln() / lam
        })
        .collect()
}

fn sample_truncated_gauss(
    rng: &mut Rng,
    mean: f64,
    sigma: f64,
    lo: f64,
    hi: f64,
    n: usize,
) -> Vec<f64> {
    let mut out = Vec::with_capacity(n);
    while out.len() < n {
        let v = rng.normal(mean, sigma);
        if (lo..=hi).contains(&v) {
            out.push(v);
        }
    }
    out
}

fn format_toml_rows(vals: &[f64]) -> String {
    let mut s = String::from("[");
    for (i, v) in vals.iter().enumerate() {
        if i > 0 {
            s.push_str(", ");
        }
        s.push_str(&format!("[{v:.6}]"));
    }
    s.push(']');
    s
}

#[test]
fn oracle_w3_o6_multicat_bnb_statonly_bias_study_and_plots() {
    // 1. Build a 3-category x 3-candidate (3^3 = 27 combinations) H->gg MultiPdf workspace
    //    entirely in declarative TOML, with shared POI `r`, shared constrained `lumi` lnN,
    //    and per-category constrained efficiency nuisances!
    let mut rng = Rng::new(20260606);
    let (lo, hi) = (105.0, 160.0);

    // Distinct truth background shapes across the 3 categories so different candidates win:
    //   cat0: pure steep exponential (-0.045) + 35 signal events
    //   cat1: steep+shallow mixture (favors PowerLaw/Exp) + 25 signal events
    //   cat2: shallow exponential (-0.018) + 20 signal events
    let mut ev0 = sample_truncated_gauss(&mut rng, 125.0, 1.8, lo, hi, 35);
    ev0.extend(sample_truncated_exp(&mut rng, -0.045, lo, hi, 300));

    let mut ev1 = sample_truncated_gauss(&mut rng, 125.0, 2.0, lo, hi, 25);
    ev1.extend(sample_truncated_exp(&mut rng, -0.065, lo, hi, 180));
    ev1.extend(sample_truncated_exp(&mut rng, -0.012, lo, hi, 120));

    let mut ev2 = sample_truncated_gauss(&mut rng, 125.0, 2.2, lo, hi, 20);
    ev2.extend(sample_truncated_exp(&mut rng, -0.022, lo, hi, 260));

    let mut all_x = Vec::with_capacity(ev0.len() + ev1.len() + ev2.len());
    let mut all_cat = Vec::with_capacity(ev0.len() + ev1.len() + ev2.len());
    for &x in &ev0 {
        all_x.push(x);
        all_cat.push("\"cat0\"");
    }
    for &x in &ev1 {
        all_x.push(x);
        all_cat.push("\"cat1\"");
    }
    for &x in &ev2 {
        all_x.push(x);
        all_cat.push("\"cat2\"");
    }

    let toml_multicat = format!(
        r#"
[workspace]
name = "hgg_3x3_multicat"

[[observable]]
name = "mgg"
min = 105.0
max = 160.0
bins = 55

[[parameter]]
name = "r"
initial = 1.0
bounds = [-3.0, 8.0]
poi = true

[[parameter]]
name = "lumi"
initial = 0.0
bounds = [-5.0, 5.0]
constraint = {{ kind = "gauss", mean = 0.0, sigma = 1.0 }}

[[parameter]]
name = "eff_cat0"
initial = 0.0
bounds = [-5.0, 5.0]
constraint = {{ kind = "gauss", mean = 0.0, sigma = 1.0 }}

[[parameter]]
name = "eff_cat1"
initial = 0.0
bounds = [-5.0, 5.0]
constraint = {{ kind = "gauss", mean = 0.0, sigma = 1.0 }}

[[parameter]]
name = "eff_cat2"
initial = 0.0
bounds = [-5.0, 5.0]
constraint = {{ kind = "gauss", mean = 0.0, sigma = 1.0 }}

# Category 0 parameters
[[parameter]]
name = "nbkg0"
initial = 300.0
bounds = [1.0, 3000.0]

[[parameter]]
name = "lam0"
initial = -0.040
bounds = [-0.4, -0.001]

[[parameter]]
name = "pow0"
initial = -4.0
bounds = [-15.0, -0.1]

[[parameter]]
name = "b0_c0"
initial = 1.0
const = true

[[parameter]]
name = "b0_c1"
initial = 0.3
bounds = [0.001, 10.0]

[[parameter]]
name = "b0_c2"
initial = 0.1
bounds = [0.001, 10.0]

# Category 1 parameters
[[parameter]]
name = "nbkg1"
initial = 300.0
bounds = [1.0, 3000.0]

[[parameter]]
name = "lam1"
initial = -0.035
bounds = [-0.4, -0.001]

[[parameter]]
name = "pow1"
initial = -4.0
bounds = [-15.0, -0.1]

[[parameter]]
name = "b1_c0"
initial = 1.0
const = true

[[parameter]]
name = "b1_c1"
initial = 0.3
bounds = [0.001, 10.0]

[[parameter]]
name = "b1_c2"
initial = 0.15
bounds = [0.001, 10.0]

# Category 2 parameters
[[parameter]]
name = "nbkg2"
initial = 260.0
bounds = [1.0, 3000.0]

[[parameter]]
name = "lam2"
initial = -0.025
bounds = [-0.4, -0.001]

[[parameter]]
name = "pow2"
initial = -3.0
bounds = [-15.0, -0.1]

[[parameter]]
name = "b2_c0"
initial = 1.0
const = true

[[parameter]]
name = "b2_c1"
initial = 0.5
bounds = [0.001, 10.0]

[[parameter]]
name = "b2_c2"
initial = 0.25
bounds = [0.001, 10.0]

[[category]]
name = "ch_cat"
states = ["cat0", "cat1", "cat2"]
index = 0

[[category]]
name = "pdfindex_cat0"
states = ["exp0", "pow0", "bern0"]
index = 0

[[category]]
name = "pdfindex_cat1"
states = ["exp1", "pow1", "bern1"]
index = 0

[[category]]
name = "pdfindex_cat2"
states = ["exp2", "pow2", "bern2"]
index = 0

[[function]]
name = "nsig0"
kind = "process_norm"
nominal = 35.0
sym_log_kappas = [{{ param = "lumi", kappa = 1.08 }}, {{ param = "eff_cat0", kappa = 1.06 }}]
other_factors = ["r"]

[[function]]
name = "nsig1"
kind = "process_norm"
nominal = 25.0
sym_log_kappas = [{{ param = "lumi", kappa = 1.08 }}, {{ param = "eff_cat1", kappa = 1.06 }}]
other_factors = ["r"]

[[function]]
name = "nsig2"
kind = "process_norm"
nominal = 20.0
sym_log_kappas = [{{ param = "lumi", kappa = 1.08 }}, {{ param = "eff_cat2", kappa = 1.06 }}]
other_factors = ["r"]

# Signal PDFs
[[pdf]]
name = "sig0"
kind = "gaussian"
x = "mgg"
mean = 125.0
sigma = 1.8

[[pdf]]
name = "sig1"
kind = "gaussian"
x = "mgg"
mean = 125.0
sigma = 2.0

[[pdf]]
name = "sig2"
kind = "gaussian"
x = "mgg"
mean = 125.0
sigma = 2.2

# Category 0 candidate backgrounds
[[pdf]]
name = "exp0"
kind = "exponential"
x = "mgg"
lambda = "lam0"

[[pdf]]
name = "pow0_pdf"
kind = "power_law"
x = "mgg"
alpha = "pow0"

[[pdf]]
name = "bern0"
kind = "bernstein"
x = "mgg"
coeffs = ["b0_c0", "b0_c1", "b0_c2"]

[[pdf]]
name = "bkg0_multi"
kind = "multi_pdf"
cat = "pdfindex_cat0"
pdfs = ["exp0", "pow0_pdf", "bern0"]
correction = 0.5

[[pdf]]
name = "model_cat0"
kind = "add"
pdfs = ["sig0", "bkg0_multi"]
coeffs = ["nsig0", "nbkg0"]
extended = true

# Category 1 candidate backgrounds
[[pdf]]
name = "exp1"
kind = "exponential"
x = "mgg"
lambda = "lam1"

[[pdf]]
name = "pow1_pdf"
kind = "power_law"
x = "mgg"
alpha = "pow1"

[[pdf]]
name = "bern1"
kind = "bernstein"
x = "mgg"
coeffs = ["b1_c0", "b1_c1", "b1_c2"]

[[pdf]]
name = "bkg1_multi"
kind = "multi_pdf"
cat = "pdfindex_cat1"
pdfs = ["exp1", "pow1_pdf", "bern1"]
correction = 0.5

[[pdf]]
name = "model_cat1"
kind = "add"
pdfs = ["sig1", "bkg1_multi"]
coeffs = ["nsig1", "nbkg1"]
extended = true

# Category 2 candidate backgrounds
[[pdf]]
name = "exp2"
kind = "exponential"
x = "mgg"
lambda = "lam2"

[[pdf]]
name = "pow2_pdf"
kind = "power_law"
x = "mgg"
alpha = "pow2"

[[pdf]]
name = "bern2"
kind = "bernstein"
x = "mgg"
coeffs = ["b2_c0", "b2_c1", "b2_c2"]

[[pdf]]
name = "bkg2_multi"
kind = "multi_pdf"
cat = "pdfindex_cat2"
pdfs = ["exp2", "pow2_pdf", "bern2"]
correction = 0.5

[[pdf]]
name = "model_cat2"
kind = "add"
pdfs = ["sig2", "bkg2_multi"]
coeffs = ["nsig2", "nbkg2"]
extended = true

[[pdf]]
name = "sim_model"
kind = "simultaneous"
index_cat = "ch_cat"
channels = {{ cat0 = "model_cat0", cat1 = "model_cat1", cat2 = "model_cat2" }}

[[dataset]]
name = "data_obs"
observables = ["mgg"]
rows = {rows}
category_columns = {{ ch_cat = [{cats}] }}

[model]
pdf = "sim_model"
data = "data_obs"
"#,
        rows = format_toml_rows(&all_x),
        cats = all_cat.join(", "),
    );

    let graph = parse_declarative_toml(&toml_multicat, None).expect("parse 3x3x3 TOML");
    let cw = compile_workspace(&graph, &CompileOptions::default()).expect("compile 3x3x3");
    let mut dm = DiscreteModel::from_compiled(&cw).expect("DiscreteModel::from_compiled 3x3x3");
    assert_eq!(dm.base.channels.len(), 3);
    assert_eq!(dm.slots.len(), 3);
    assert_eq!(dm.total_combinations(), 27);

    // Analytic gradient audit on the default combination of the 3x3x3 simultaneous model.
    let (mat0, _, _) = dm.materialize(&[0, 0, 0]).unwrap();
    audit_gradient("multicat 3x3x3 [0,0,0]", &mat0, &mat0.initial);

    // 2. Assert Exhaustive == BranchAndBound == CoordDescent, with BranchAndBound STRICTLY pruning!
    let exh = fit_discrete(&dm, &[], EnvelopeStrategy::Exhaustive, &quiet).unwrap();
    let bnb = fit_discrete(&dm, &[], EnvelopeStrategy::BranchAndBound, &quiet).unwrap();
    let cd = fit_discrete(&dm, &[], EnvelopeStrategy::CoordDescent, &quiet).unwrap();

    assert!(exh.best_fit.converged, "Exhaustive failed");
    assert!(bnb.best_fit.converged, "BranchAndBound failed");
    assert!(cd.best_fit.converged, "CoordDescent failed");
    assert_eq!(exh.candidates_evaluated, 27);
    assert!(
        bnb.candidates_evaluated < exh.candidates_evaluated,
        "BranchAndBound must strictly prune evaluations: got {}/{}",
        bnb.candidates_evaluated,
        exh.candidates_evaluated
    );

    assert_eq!(
        bnb.best_combo, exh.best_combo,
        "B&B vs Exhaustive best_combo"
    );
    assert_eq!(
        cd.best_combo, exh.best_combo,
        "CoordDescent vs Exhaustive best_combo"
    );
    assert_close(
        bnb.penalized_nll,
        exh.penalized_nll,
        1e-8,
        1e-8,
        "B&B vs Exhaustive pen_nll",
    );
    assert_close(
        cd.penalized_nll,
        exh.penalized_nll,
        1e-8,
        1e-8,
        "CD vs Exhaustive pen_nll",
    );
    let (r_exh, r_err_full) = fit_val(&exh.best_fit, "r");
    let (r_bnb, _) = fit_val(&bnb.best_fit, "r");
    let (r_cd, _) = fit_val(&cd.best_fit, "r");
    assert_close(r_bnb, r_exh, 1e-6, 1e-6, "B&B vs Exhaustive r_hat");
    assert_close(r_cd, r_exh, 1e-6, 1e-6, "CD vs Exhaustive r_hat");

    // 3. Stat-only: freeze_constrained_nuisances_keeping_discrete freezes lumi + eff_cat0..2
    //    while keeping ALL 3 discrete slots and unconstrained background shape/yield params floating!
    let stat_fixed = dm.freeze_constrained_nuisances_keeping_discrete();
    let stat_names: Vec<&str> = stat_fixed.iter().map(|(n, _)| n.as_str()).collect();
    assert_eq!(
        stat_names.len(),
        4,
        "expected 4 constrained nuisances: {stat_names:?}"
    );
    for expected_nuis in ["lumi", "eff_cat0", "eff_cat1", "eff_cat2"] {
        assert!(
            stat_names.contains(&expected_nuis),
            "missing constrained nuisance '{expected_nuis}' in {stat_names:?}"
        );
    }
    assert!(!stat_names.contains(&"r"));
    assert!(!stat_names.contains(&"lam0"));
    assert!(!stat_names.contains(&"nbkg0"));

    let stat_fit =
        fit_discrete(&dm, &stat_fixed, EnvelopeStrategy::BranchAndBound, &quiet).unwrap();
    assert!(stat_fit.best_fit.converged);
    // Verify discrete slots are STILL floating (all 3 slots have active_indices.len() == 3)!
    assert!(dm.slots.iter().all(|s| s.frozen_index.is_none()));
    assert_eq!(dm.total_combinations(), 27);
    let (_, r_err_stat) = fit_val(&stat_fit.best_fit, "r");
    assert!(
        r_err_stat < r_err_full,
        "stat-only sigma_r ({r_err_stat}) must be strictly smaller than full-syst sigma_r ({r_err_full})"
    );

    // Verify lock_index / unlock_index updates active combinations cleanly.
    dm.lock_index("pdfindex_cat0", 0).unwrap();
    assert_eq!(dm.total_combinations(), 9);
    dm.unlock_index("pdfindex_cat0").unwrap();
    assert_eq!(dm.total_combinations(), 27);

    // 4. Multi-point 1D envelope scan on a single-category 3-candidate TOML model for fast
    //    M x M bias-study + envelope & fit plots!
    let toml_1cat = format!(
        r#"
[workspace]
name = "hgg_1cat_bias"

[[observable]]
name = "mgg"
min = 105.0
max = 160.0
bins = 55

[[parameter]]
name = "r"
initial = 1.0
bounds = [-3.0, 8.0]
poi = true

[[parameter]]
name = "nbkg"
initial = 300.0
bounds = [1.0, 3000.0]

[[parameter]]
name = "lam"
initial = -0.035
bounds = [-0.4, -0.001]

[[parameter]]
name = "alpha"
initial = -4.0
bounds = [-15.0, -0.1]

[[parameter]]
name = "c0"
initial = 1.0
const = true

[[parameter]]
name = "c1"
initial = 0.3
bounds = [0.001, 10.0]

[[parameter]]
name = "c2"
initial = 0.15
bounds = [0.001, 10.0]

[[category]]
name = "pdfindex"
states = ["bkg_exp", "bkg_pow", "bkg_bern2"]
index = 0

[[function]]
name = "nsig"
kind = "product"
factors = [35.0, "r"]

[[pdf]]
name = "sig_gaus"
kind = "gaussian"
x = "mgg"
mean = 125.0
sigma = 1.8

[[pdf]]
name = "bkg_exp"
kind = "exponential"
x = "mgg"
lambda = "lam"

[[pdf]]
name = "bkg_pow"
kind = "power_law"
x = "mgg"
alpha = "alpha"

[[pdf]]
name = "bkg_bern2"
kind = "bernstein"
x = "mgg"
coeffs = ["c0", "c1", "c2"]

[[pdf]]
name = "bkg_multi"
kind = "multi_pdf"
cat = "pdfindex"
pdfs = ["bkg_exp", "bkg_pow", "bkg_bern2"]
correction = 0.5

[[pdf]]
name = "model_1cat"
kind = "add"
pdfs = ["sig_gaus", "bkg_multi"]
coeffs = ["nsig", "nbkg"]
extended = true

[[dataset]]
name = "data_obs"
observables = ["mgg"]
rows = {rows}

[model]
pdf = "model_1cat"
data = "data_obs"
"#,
        rows = format_toml_rows(&ev1),
    );

    let g1 = parse_declarative_toml(&toml_1cat, None).expect("parse 1cat TOML");
    let cw1 = compile_workspace(&g1, &CompileOptions::default()).expect("compile 1cat TOML");
    let dm1 = DiscreteModel::from_compiled(&cw1).expect("DiscreteModel 1cat");

    let scan_grid: Vec<f64> = (0..=14).map(|i| -0.4 + 0.2 * i as f64).collect();
    let scan = profile_envelope_1d(
        &dm1,
        "r",
        &scan_grid,
        &[],
        EnvelopeStrategy::Exhaustive,
        &quiet,
    )
    .unwrap();
    assert_eq!(scan.points.len(), scan_grid.len());
    assert!(
        scan.interval_68.is_some(),
        "expected finite 68% envelope interval"
    );
    let scan_json: serde_json::Value =
        serde_json::from_str(&scan.to_json()).expect("valid EnvelopeScanResult JSON");
    assert_eq!(scan_json["poi"], "r");
    assert_eq!(
        scan_json["points"].as_array().unwrap().len(),
        scan_grid.len()
    );

    // Deterministic 3x3 (+ envelope = 12 cells) M x M bias study!
    let bias_cfg = BiasStudyConfig::default()
        .with_truth_combos(Vec::new())
        .with_fit_fixed_combos(true)
        .with_injected_signals(vec![1.0])
        .with_n_toys(30)
        .with_seed(20260606)
        .with_strategy(EnvelopeStrategy::Exhaustive)
        .with_pull_threshold(0.35);
    let study = run_bias_study(&dm1, &bias_cfg, &quiet).unwrap();
    assert_eq!(study.poi, "r");
    assert_eq!(
        study.cells.len(),
        12,
        "3 truths x (3 fixed + 1 envelope) = 12 cells"
    );

    // Check convergence, pull closure on diagonal & envelope cells, and JSON output.
    for cell in &study.cells {
        assert_eq!(cell.n_toys, 30);
        assert!(
            cell.n_converged >= 28,
            "low convergence in ({} -> {}): {}/{}",
            cell.truth_label,
            cell.fit_label,
            cell.n_converged,
            cell.n_toys
        );
        assert!(cell.mean_pull.is_finite() && cell.median_pull.is_finite());
        assert!(
            cell.pull_width > 0.5 && cell.pull_width < 1.8,
            "abnormal pull_width {} in ({} -> {})",
            cell.pull_width,
            cell.truth_label,
            cell.fit_label
        );
        if cell.truth_label == cell.fit_label || cell.fit_label == "envelope" {
            assert!(
                cell.median_pull.abs() < 0.45,
                "excessive bias |median_pull|={} in ({} -> {})",
                cell.median_pull.abs(),
                cell.truth_label,
                cell.fit_label
            );
            assert!(
                cell.coverage_68 >= 0.45 && cell.coverage_68 <= 0.90,
                "abnormal coverage_68={} in ({} -> {})",
                cell.coverage_68,
                cell.truth_label,
                cell.fit_label
            );
        }
    }

    let study_json: serde_json::Value =
        serde_json::from_str(&study.to_json()).expect("valid BiasStudyResult JSON");
    assert_eq!(study_json["poi"], "r");
    assert_eq!(study_json["cells"].as_array().unwrap().len(), 12);
    assert!(!study.summary_table().is_empty());

    // Verify deterministic bit-exact repeatability for a 2-toy check.
    let small_cfg = BiasStudyConfig::default()
        .with_truth_combos(vec![vec![0]])
        .with_fit_fixed_combos(false)
        .with_injected_signals(vec![1.0])
        .with_n_toys(3)
        .with_seed(99999)
        .with_strategy(EnvelopeStrategy::Exhaustive)
        .with_pull_threshold(0.5);
    let rep1 = run_bias_study(&dm1, &small_cfg, &quiet).unwrap();
    let rep2 = run_bias_study(&dm1, &small_cfg, &quiet).unwrap();
    assert_eq!(
        rep1.cells[0].pulls, rep2.cells[0].pulls,
        "bias-study must be bit-deterministic"
    );

    // 5. Render PNG / SVG / PDF plots via plot_parametric_fit, plot_envelope_scan, and plot_bias_study!
    #[cfg(feature = "plots")]
    {
        let out_dir = unique_temp_dir("o6_plots");
        let (mat_best, inactive_fixed, _) = dm1.materialize(&scan.best_fit.best_combo).unwrap();
        let mut bonly_fixed = inactive_fixed;
        bonly_fixed.push(("r".into(), 0.0));
        let bonly_fit = fit_parametric(&mat_best, &bonly_fixed, None, &quiet).unwrap();
        assert!(
            bonly_fit.converged,
            "bonly_fit failed: {}",
            bonly_fit.message
        );

        let fit_plot_opts = ParametricPlotOptions {
            title: Some("Wave 3 H->gg MultiPdf Fit".into()),
            x_label: "$m_{\\gamma\\gamma}$ [GeV]".into(),
            y_label: "Events / 1 GeV".into(),
            n_bins: 28,
            lumi_label: Some("138 fb$^{-1}$ (13 TeV)".into()),
            show_pull_panel: true,
            ..ParametricPlotOptions::default()
        };
        let env_plot_opts = EnvelopePlotOptions {
            title: Some("Wave 3 Discrete Envelope".into()),
            lumi_label: Some("138 fb$^{-1}$ (13 TeV)".into()),
            show_bma: true,
            show_switching_points: true,
            show_points: true,
            ..EnvelopePlotOptions::default()
        };
        let heatmap_opts = BiasPlotOptions {
            mode: Some(BiasPlotMode::Heatmap),
            title: Some("3x3 MultiPdf Bias Matrix".into()),
            lumi_label: Some("138 fb$^{-1}$ (13 TeV)".into()),
            ..BiasPlotOptions::default()
        };
        let mut single_study = study.clone();
        single_study.cells = vec![study
            .cells
            .iter()
            .find(|c| c.fit_label == "envelope")
            .cloned()
            .unwrap()];
        let hist_opts = BiasPlotOptions {
            mode: Some(BiasPlotMode::PullHistogram),
            title: Some("Envelope Pull Distribution".into()),
            ..BiasPlotOptions::default()
        };

        for ext in ["png", "svg", "pdf"] {
            let p_fit = out_dir.join(format!("parametric_fit.{ext}"));
            plot_parametric_fit(
                &mat_best,
                0,
                &scan.best_fit.best_fit.point,
                Some(&bonly_fit.point),
                &p_fit,
                &fit_plot_opts,
            )
            .unwrap();
            assert_valid_plot_file(&p_fit);

            let p_env = out_dir.join(format!("envelope_scan.{ext}"));
            plot_envelope_scan(&scan, &p_env, &env_plot_opts).unwrap();
            assert_valid_plot_file(&p_env);

            let p_hm = out_dir.join(format!("bias_heatmap.{ext}"));
            plot_bias_study(&study, &p_hm, &heatmap_opts).unwrap();
            assert_valid_plot_file(&p_hm);

            let p_hist = out_dir.join(format!("bias_pulls.{ext}"));
            plot_bias_study(&single_study, &p_hist, &hist_opts).unwrap();
            assert_valid_plot_file(&p_hist);
        }

        let _ = std::fs::remove_dir_all(&out_dir);
    }
}

// =============================================================================
// Suite 3: 2D Conditional H->4l (simul_2d_ws.root + Declarative TOML) & SumW2
// =============================================================================

#[test]
fn oracle_w3_o3_2d_conditional_h4l_and_sumw2_weighted_eml() {
    // --- 3A. Cross-module binary simul_2d_ws.root with snapshot application (`apply_snapshot`) ---
    {
        let ws = read_rooworkspace(&fixture_path("wave3/simul_2d_ws.root"), Some("w_simul"))
            .expect("read simul_2d_ws.root");
        let cw_live = compile_workspace(&ws, &CompileOptions::default()).unwrap();
        let cw_snap = compile_workspace(
            &ws,
            &CompileOptions {
                apply_snapshot: Some("prefit_snap".into()),
                ..CompileOptions::default()
            },
        )
        .unwrap();

        let mu0_live = cw_live.model.initial[cw_live.model.index("mu0").unwrap()];
        let mu0_snap = cw_snap.model.initial[cw_snap.model.index("mu0").unwrap()];
        assert_close(mu0_live, 126.25, 1e-12, 1e-12, "simul_2d live mu0");
        assert_close(mu0_snap, 125.0, 1e-12, 1e-12, "simul_2d prefit_snap mu0");
        assert!(cw_live.model.has_weighted_channels());

        // Analytic gradient audit (< 1e-6) on BOTH live and snapshot-compiled 2D conditional models.
        audit_gradient("simul_2d live", &cw_live.model, &cw_live.model.initial);
        audit_gradient(
            "simul_2d prefit_snap",
            &cw_snap.model,
            &cw_snap.model.initial,
        );

        let sim_offset = 8.6_f64 * 2.0_f64.ln();
        assert_close(
            cw_live.model.nll(&cw_live.model.initial) + sim_offset,
            56.7755209352,
            1e-6,
            1e-6,
            "simul_2d live NLL vs RooFit",
        );
        assert_close(
            cw_snap.model.nll(&cw_snap.model.initial) + sim_offset,
            53.6644431773,
            1e-6,
            1e-6,
            "simul_2d snap NLL vs RooFit",
        );
    }

    // --- 3B. Declarative TOML 2D Conditional H->4l (m4l | dm4l * p(dm4l) + Voigtian + FormulaVar)
    //         + Weighted UnbinnedDataset exact 3x3 SumW2Error(true) covariance vs live RooFit 6.30 ---
    let mut rng = Rng::new(20260613);
    let (m_lo, m_hi) = (110.0, 140.0);
    let (dm_lo, dm_hi) = (0.5, 4.0);

    let mut rows: Vec<(f64, f64, f64)> = Vec::with_capacity(300);
    for _ in 0..120 {
        let dm = loop {
            let v = rng.normal(1.6, 0.5);
            if (dm_lo..=dm_hi).contains(&v) {
                break v;
            }
        };
        let m = loop {
            let v = rng.normal(125.2, (dm * dm + 0.36).sqrt());
            if (m_lo..=m_hi).contains(&v) {
                break v;
            }
        };
        let w = 0.4 + 2.0 * rng.uniform();
        rows.push((m, dm, w));
    }
    let lam_b = -0.025_f64;
    let e_lo = (lam_b * m_lo).exp();
    let e_hi = (lam_b * m_hi).exp();
    for _ in 0..180 {
        let dm = loop {
            let v = rng.normal(2.1, 0.6);
            if (dm_lo..=dm_hi).contains(&v) {
                break v;
            }
        };
        let u = rng.uniform();
        let m = (e_lo + u * (e_hi - e_lo)).ln() / lam_b;
        let w = 0.3 + 1.8 * rng.uniform();
        rows.push((m, dm, w));
    }

    // Exact dataset checksum parity against live PyROOT run_o3.py!
    let sum_m: f64 = rows.iter().map(|r| r.0).sum();
    let sum_dm: f64 = rows.iter().map(|r| r.1).sum();
    let sum_w: f64 = rows.iter().map(|r| r.2).sum();
    let sum_w2: f64 = rows.iter().map(|r| r.2 * r.2).sum();
    assert_close(sum_m, 37018.780481604699, 1e-9, 1e-12, "O3 sum_m");
    assert_close(sum_dm, 571.137270105846, 1e-9, 1e-12, "O3 sum_dm");
    assert_close(sum_w, 378.348699330704, 1e-9, 1e-12, "O3 sum_w");
    assert_close(sum_w2, 570.080502179896, 1e-9, 1e-12, "O3 sum_w2");

    let mut rows_toml = String::from("[");
    let mut wgts_toml = String::from("[");
    for (i, &(m, dm, w)) in rows.iter().enumerate() {
        if i > 0 {
            rows_toml.push_str(", ");
            wgts_toml.push_str(", ");
        }
        rows_toml.push_str(&format!("[{m:.15}, {dm:.15}]"));
        wgts_toml.push_str(&format!("{w:.15}"));
    }
    rows_toml.push(']');
    wgts_toml.push(']');

    let toml_h4l = format!(
        r#"
[workspace]
name = "h4l_2d_cond"

[[observable]]
name = "m4l"
min = 110.0
max = 140.0

[[observable]]
name = "dm4l"
min = 0.5
max = 4.0

[[parameter]]
name = "m0"
initial = 125.0
bounds = [120.0, 130.0]
poi = true

[[parameter]]
name = "jes"
initial = 0.25
bounds = [-5.0, 5.0]
const = true

[[parameter]]
name = "v_width"
initial = 1.2
const = true

[[parameter]]
name = "nsig"
initial = 160.0
bounds = [1.0, 1000.0]

[[parameter]]
name = "nbkg"
initial = 210.0
bounds = [1.0, 1000.0]

[[formula]]
name = "m_shift"
expr = "m0 + 0.4 * jes"

[[pdf]]
name = "sig_voigt"
kind = "voigtian"
x = "m4l"
mean = "m_shift"
width = "v_width"
sigma = "dm4l"

[[pdf]]
name = "sig_dm"
kind = "gaussian"
x = "dm4l"
mean = 1.6
sigma = 0.5

[[pdf]]
name = "sig_2d"
kind = "prod"
pdfs = ["sig_voigt", "sig_dm"]
conditional_obs = {{ sig_voigt = ["dm4l"] }}

[[pdf]]
name = "bkg_exp"
kind = "exponential"
x = "m4l"
lambda = -0.025

[[pdf]]
name = "bkg_dm"
kind = "gaussian"
x = "dm4l"
mean = 2.1
sigma = 0.6

[[pdf]]
name = "bkg_2d"
kind = "prod"
pdfs = ["bkg_exp", "bkg_dm"]

[[pdf]]
name = "model_2d"
kind = "add"
pdfs = ["sig_2d", "bkg_2d"]
coeffs = ["nsig", "nbkg"]
extended = true

[[dataset]]
name = "data_w"
observables = ["m4l", "dm4l"]
rows = {rows_toml}
weights = {wgts_toml}

[model]
pdf = "model_2d"
data = "data_w"
"#
    );

    let g_h4l = parse_declarative_toml(&toml_h4l, None).expect("parse H->4l 2D conditional TOML");
    let cw_h4l = compile_workspace(&g_h4l, &CompileOptions::default()).expect("compile H->4l 2D");
    assert!(cw_h4l.model.has_weighted_channels());

    // Exact initial NLL & analytic gradient audit (< 1e-6) through Voigtian + FormulaVar + conditional ProdPdf!
    let init_nll = cw_h4l.model.nll(&cw_h4l.model.initial);
    assert_close(
        init_nll,
        -375.959459680888,
        1e-5,
        1e-6,
        "O3 init NLL vs RooFit",
    );
    audit_gradient(
        "O3 H4l 2D conditional",
        &cw_h4l.model,
        &cw_h4l.model.initial,
    );

    // 1. Standard Hesse weighted fit vs live RooFit Minuit2(eps=1e-9) SumW2Error(False).
    let fit_h = fit_parametric(&cw_h4l.model, &[], None, &quiet).unwrap();
    assert!(fit_h.converged, "O3 Hesse fit failed: {}", fit_h.message);
    assert_close(
        fit_h.nll,
        -380.574999293555,
        1e-5,
        1e-6,
        "O3 minNll vs RooFit",
    );
    let (m0_h, m0_eh) = fit_val(&fit_h, "m0");
    let (nsig_h, nsig_eh) = fit_val(&fit_h, "nsig");
    let (nbkg_h, nbkg_eh) = fit_val(&fit_h, "nbkg");
    assert_close(m0_h, 124.6537340767, 1e-5, 1e-6, "O3 Hesse m0");
    assert_close(m0_eh, 0.1775638234, 1e-4, 1e-3, "O3 Hesse m0_err");
    assert_close(nsig_h, 196.5617904190, 1e-3, 1e-5, "O3 Hesse nsig");
    assert_close(nsig_eh, 16.9509940003, 1e-2, 1e-3, "O3 Hesse nsig_err");
    assert_close(nbkg_h, 181.7869149069, 1e-3, 1e-5, "O3 Hesse nbkg");
    assert_close(nbkg_eh, 16.5101264575, 1e-2, 1e-3, "O3 Hesse nbkg_err");
    assert_close(
        nsig_h + nbkg_h,
        sum_w,
        1e-6,
        1e-7,
        "O3 extended MLE nsig+nbkg == sum_w",
    );

    // 2. Exact RooFit SumW2Error(true) 3x3 covariance (`H_1^-1 H_2 H_1^-1`) vs live RooFit 6.30!
    // Note: Because signal events (w ~ [0.4, 2.4]) and background events (w ~ [0.3, 2.1]) have
    // different average weights, grad(NLL2) != 0 at the NLL1 MLE; RooFit's Minuit2::MnHesse takes
    // large ~1-sigma steps on NLL2 and incurs a ~3% finite-difference truncation bias on H2, while
    // exact differentiation of RooFit's own NLL1 & NLL2 (`applyWeightSquared(True)`) matches
    // hep-combine's analytic-gradient H1^-1 H2 H1^-1 across all 9 entries to < 5e-6!
    let sw2_opts = ParametricFitOptions {
        sumw2_error: true,
        ..ParametricFitOptions::default()
    };
    let fit_sw2 = fit_parametric_with(&cw_h4l.model, &[], None, &sw2_opts, &quiet).unwrap();
    assert!(
        fit_sw2.converged,
        "O3 SumW2 fit failed: {}",
        fit_sw2.message
    );
    let (nll2_val, _) = cw_h4l.model.nll_and_grad_weight_squared(&fit_sw2.point);
    assert_close(
        nll2_val,
        -615.5251234125235,
        1e-4,
        1e-6,
        "O3 NLL2 at MLE vs RooFit",
    );

    let (_, m0_esw2) = fit_val(&fit_sw2, "m0");
    let (_, nsig_esw2) = fit_val(&fit_sw2, "nsig");
    let (_, nbkg_esw2) = fit_val(&fit_sw2, "nbkg");
    assert_close(
        m0_esw2,
        0.2323362594,
        1e-5,
        5e-5,
        "O3 SumW2 m0_err vs exact RooFit",
    );
    assert_close(
        nbkg_esw2,
        19.4378777287,
        1e-4,
        5e-5,
        "O3 SumW2 nbkg_err vs exact RooFit",
    );
    assert_close(
        nsig_esw2,
        21.4791678827,
        1e-4,
        5e-5,
        "O3 SumW2 nsig_err vs exact RooFit",
    );

    // Assert ALL 9 entries of the 3x3 SumW2 covariance matrix match exact RooFit V1 * H2 * V1!
    let n_free = fit_sw2.names.len();
    assert_eq!(fit_sw2.covariance.nrows(), n_free);
    assert_eq!(fit_sw2.covariance.ncols(), n_free);
    let idx_of = |name: &str| {
        fit_sw2
            .names
            .iter()
            .position(|n| n == name)
            .expect("param in SumW2 FitResult")
    };
    let order = [idx_of("m0"), idx_of("nbkg"), idx_of("nsig")];
    let roofit_exact_cov = [
        [5.3980137431e-02, 1.5607782832e-01, -1.6885064149e-01],
        [1.5607782832e-01, 3.7783109060e+02, -1.3455264676e+02],
        [-1.6885064149e-01, -1.3455264676e+02, 4.6135465293e+02],
    ];
    let labels = ["m0", "nbkg", "nsig"];
    for (r, &ri) in order.iter().enumerate() {
        for (c, &ci) in order.iter().enumerate() {
            assert_close(
                fit_sw2.covariance[(ri, ci)],
                roofit_exact_cov[r][c],
                1e-5,
                5e-5,
                &format!("O3 SumW2 cov({},{})", labels[r], labels[c]),
            );
        }
    }

    // Also verify compound-Poisson identity directly on the SumW2 matrix: Var(nsig + nbkg) == sum(w^2)!
    let i_s2 = idx_of("nsig");
    let i_b2 = idx_of("nbkg");
    let var_ntot_sw2 = fit_sw2.covariance[(i_s2, i_s2)]
        + fit_sw2.covariance[(i_b2, i_b2)]
        + 2.0 * fit_sw2.covariance[(i_s2, i_b2)];
    assert_close(
        var_ntot_sw2,
        sum_w2,
        1e-3,
        1e-5,
        "O3 SumW2 Var(nsig+nbkg) == sum(w^2)",
    );

    // 3. Also verify empirical score sandwich_covariance (`H^-1 J H^-1`) gives positive-definite
    //    3x3 matrix matching total-yield variance Var(nsig + nbkg) = sum(w^2) to < 5e-4!
    let free_indices: Vec<usize> = fit_h
        .names
        .iter()
        .map(|n| cw_h4l.model.index(n).unwrap())
        .collect();
    let sand = cw_h4l
        .model
        .sandwich_covariance(&fit_h.point, &free_indices, &fit_h.covariance)
        .expect("sandwich_covariance");
    let i_nsig = fit_h.names.iter().position(|n| n == "nsig").unwrap();
    let i_nbkg = fit_h.names.iter().position(|n| n == "nbkg").unwrap();
    let var_ntot = sand[(i_nsig, i_nsig)] + sand[(i_nbkg, i_nbkg)] + 2.0 * sand[(i_nsig, i_nbkg)];
    assert_close(
        var_ntot,
        sum_w2,
        1e-2,
        5e-4,
        "O3 sandwich Var(nsig+nbkg) == sum(w^2)",
    );
}

// =============================================================================
// Suite 1: Realistic H->gg MultiPdf + text2workspace.py Full Pipeline vs Combine
// =============================================================================

#[test]
fn oracle_w3_o1_hgg_multipdf_t2w_full_pipeline() {
    // --- 1A. Real binary text2workspace.py `.root` fixture through FULL Wave 3 pipeline ---
    // `read_rooworkspace` -> `compile_workspace` -> `DiscreteModel::from_compiled`
    {
        let ws = read_rooworkspace(&fixture_path("wave3/t2w_parametric_ws.root"), None)
            .expect("read t2w_parametric_ws.root");
        let cw = compile_workspace(&ws, &CompileOptions::default()).unwrap();
        let dm = DiscreteModel::from_compiled(&cw).unwrap();
        assert_eq!(dm.slots.len(), 1);
        assert_eq!(dm.slots[0].index_name, "pdfindex_ch1");
        assert_eq!(dm.total_combinations(), 2);

        let fit = fit_discrete(&dm, &[], EnvelopeStrategy::Exhaustive, &quiet).unwrap();
        assert!(fit.best_fit.converged, "t2w discrete fit failed");
        let (r_hat, _) = fit_val(&fit.best_fit, "r");
        // Live Combine MultiDimFit on t2w_parametric_ws.root: r = +0.256
        assert_close(
            r_hat,
            0.255861,
            5e-4,
            2e-3,
            "t2w binary discrete r_hat vs Combine",
        );

        let sig = envelope_significance(
            &dm,
            &SignificanceOptions::default(),
            EnvelopeStrategy::Exhaustive,
            &quiet,
        )
        .unwrap();
        // Live Combine -M Significance on t2w_parametric_ws.root: Z = 2.32348
        assert_close(
            sig.significance,
            2.32348,
            1e-3,
            2e-3,
            "t2w binary envelope Z vs Combine",
        );

        let lim = envelope_limits(
            &dm,
            &LimitsOptions::default(),
            EnvelopeStrategy::Exhaustive,
            &quiet,
        )
        .unwrap();
        // Live Combine continuous-Asimov limits on t2w_parametric_ws.root
        assert_close(
            lim.observed.unwrap(),
            0.6661,
            2e-3,
            5e-3,
            "t2w binary envelope CLs obs",
        );
        let exp_ref = [0.1467, 0.2158, 0.3477, 0.5791, 0.9292];
        for (q, &er) in exp_ref.iter().enumerate() {
            assert_close(
                lim.expected[q],
                er,
                3e-3,
                1e-2,
                &format!("t2w binary envelope CLs exp[{q}]"),
            );
        }
    }

    // --- 1B. Fresh 800-event H->gg RooDoubleCBFast + 4-PDF RooMultiPdf + lumi lnN ---
    // Matches live `text2workspace.py` + `combine` (`FitDiagnostics`, `MultiDimFit --algo singles/grid`,
    // `Significance`, `AsymptoticLimits`) on `hgg_o1_t2w.root`!
    let mut rng = Rng::new(20260611);
    let (lo, hi) = (105.0_f64, 160.0_f64);
    let mut events = sample_truncated_gauss(&mut rng, 125.0, 1.6, lo, hi, 55);
    events.extend(sample_truncated_exp(&mut rng, -0.068, lo, hi, 430));
    events.extend(sample_truncated_exp(&mut rng, -0.013, lo, hi, 315));
    assert_eq!(events.len(), 800);
    let checksum: f64 = events.iter().sum();
    assert_close(
        checksum,
        98445.049780557238,
        1e-9,
        1e-12,
        "O1 800-event checksum",
    );

    let mut rows_str = String::from("[");
    for (i, &x) in events.iter().enumerate() {
        if i > 0 {
            rows_str.push_str(", ");
        }
        rows_str.push_str(&format!("[{x:.15}]"));
    }
    rows_str.push(']');

    let toml_o1 = format!(
        r#"
[workspace]
name = "hgg_o1_ws"

[[observable]]
name = "mgg"
min = 105.0
max = 160.0
bins = 550

[[parameter]]
name = "r"
initial = 1.0
bounds = [-1.0, 4.0]
poi = true

[[parameter]]
name = "lumi"
initial = 0.0
bounds = [-5.0, 5.0]
constraint = {{ kind = "gauss", mean = 0.0, sigma = 1.0 }}

[[parameter]]
name = "bkg_multipdf_norm"
initial = 745.0
bounds = [1.0, 5000.0]

[[parameter]]
name = "lam"
initial = -0.035
bounds = [-0.5, -0.001]

[[parameter]]
name = "b_c0"
initial = 1.0
const = true

[[parameter]]
name = "b_c1"
initial = 0.35
bounds = [0.001, 10.0]

[[parameter]]
name = "b_c2"
initial = 0.15
bounds = [0.001, 10.0]

[[parameter]]
name = "ch_c1"
initial = -0.60
bounds = [-0.99, 0.99]

[[parameter]]
name = "ch_c2"
initial = 0.20
bounds = [-0.99, 0.99]

[[parameter]]
name = "pow_a"
initial = -4.0
bounds = [-15.0, -0.1]

[[category]]
name = "pdfindex"
states = ["bkg_exp", "bkg_bern2", "bkg_cheb2", "bkg_pow"]
index = 0

[[function]]
name = "sig_norm"
kind = "process_norm"
nominal = 50.0
sym_log_kappas = [{{ param = "lumi", kappa = 1.05 }}]
other_factors = ["r"]

[[pdf]]
name = "sig_dcb"
kind = "double_crystal_ball"
x = "mgg"
mean = 125.0
sigma = 1.6
alpha_l = 1.5
n_l = 3.0
alpha_r = 1.8
n_r = 4.0

[[pdf]]
name = "bkg_exp"
kind = "exponential"
x = "mgg"
lambda = "lam"

[[pdf]]
name = "bkg_bern2"
kind = "bernstein"
x = "mgg"
coeffs = ["b_c0", "b_c1", "b_c2"]

[[pdf]]
name = "bkg_cheb2"
kind = "chebychev"
x = "mgg"
coeffs = ["ch_c1", "ch_c2"]

[[pdf]]
name = "bkg_pow"
kind = "generic"
formula = "TMath::Power(@0/100.0, @1)"
observables = ["mgg"]
args = ["mgg", "pow_a"]

[[pdf]]
name = "bkg_multipdf"
kind = "multi_pdf"
cat = "pdfindex"
pdfs = ["bkg_exp", "bkg_bern2", "bkg_cheb2", "bkg_pow"]
correction = 0.5
per_pdf_corrections = [2.0, 3.0, 3.0, 2.0]

[[pdf]]
name = "model_ch1"
kind = "add"
pdfs = ["sig_dcb", "bkg_multipdf"]
coeffs = ["sig_norm", "bkg_multipdf_norm"]
extended = true

[[dataset]]
name = "data_obs"
observables = ["mgg"]
rows = {rows_str}

[model]
pdf = "model_ch1"
data = "data_obs"
"#
    );

    let g_o1 = parse_declarative_toml(&toml_o1, None).expect("parse O1 TOML");
    let cw_o1 = compile_workspace(&g_o1, &CompileOptions::default()).expect("compile O1");
    let dm_o1 = DiscreteModel::from_compiled(&cw_o1).expect("DiscreteModel O1");
    assert_eq!(dm_o1.slots.len(), 1);
    assert_eq!(dm_o1.total_combinations(), 4);

    // Analytic gradient audit (< 1e-6) across ALL 4 RooMultiPdf candidates!
    for k in 0..4 {
        let (mat_k, _, _) = dm_o1.materialize(&[k]).unwrap();
        let mut pt = mat_k.initial.clone();
        pt[mat_k.index("r").unwrap()] = 1.1;
        pt[mat_k.index("lumi").unwrap()] = 0.15;
        audit_gradient(&format!("O1 candidate[{k}]"), &mat_k, &pt);
    }

    // 1. Global discrete fit vs live Combine FitDiagnostics / MultiDimFit!
    let fit_o1 = fit_discrete(&dm_o1, &[], EnvelopeStrategy::Exhaustive, &quiet).unwrap();
    assert!(fit_o1.best_fit.converged, "O1 fit_discrete failed");
    assert_eq!(
        fit_o1.best_combo,
        vec![3],
        "bkg_pow (index 3) must win globally"
    );
    assert_eq!(fit_o1.best_labels, vec!["bkg_pow".to_string()]);
    assert_close(
        fit_o1.penalty,
        1.0,
        1e-12,
        1e-12,
        "O1 penalty vs Combine RooMultiPdf::getCorrection",
    );
    assert_close(
        fit_o1.penalized_nll,
        -1500.53794491,
        1e-4,
        1e-6,
        "O1 penalized_nll vs live RooFit",
    );
    assert_close(
        fit_o1.raw_nll,
        -1501.53794491,
        1e-4,
        1e-6,
        "O1 raw_nll vs live RooFit",
    );
    let (r_best, _) = fit_val(&fit_o1.best_fit, "r");
    assert_close(
        r_best,
        1.21094762,
        5e-4,
        1e-3,
        "O1 global best r_hat vs Combine",
    );

    // Per-candidate global 2*(pen_k - pen_best) vs live Combine/RooFit (and exact Bern2 == Cheb2!).
    let ref_global_2dnll = [2.17892237, 6.62531745, 6.62531746, 0.0];
    for (k, &ref_val) in ref_global_2dnll.iter().enumerate() {
        let got_2dnll = 2.0 * (fit_o1.per_combo_nll[k].1 - fit_o1.penalized_nll);
        assert_close(
            got_2dnll,
            ref_val,
            2e-3,
            2e-3,
            &format!("O1 global 2dNLL[{k}] vs Combine"),
        );
    }
    assert_close(
        fit_o1.per_combo_nll[1].1,
        fit_o1.per_combo_nll[2].1,
        1e-8,
        1e-9,
        "O1 Bernstein(2) == Chebychev(2) quadratic subspace",
    );

    // 2. 17-point 1D envelope scan vs live Combine `MultiDimFit --algo grid`!
    let grid_r: Vec<f64> = (0..17).map(|i| 0.15 * i as f64).collect();
    let combine_grid: [(f64, usize); 17] = [
        (25.57142830, 0),
        (19.03759766, 0),
        (13.76199341, 0),
        (9.50051975, 3),
        (5.86787176, 3),
        (3.20263934, 3),
        (1.39850318, 3),
        (0.35985178, 3),
        (0.00159938, 3),
        (0.24850734, 3),
        (1.03427768, 3),
        (2.30058169, 3),
        (3.99611211, 3),
        (6.07570410, 3),
        (8.49954700, 3),
        (11.23248672, 3),
        (14.24341583, 3),
    ];

    let scan = profile_envelope_1d(
        &dm_o1,
        "r",
        &grid_r,
        &[],
        EnvelopeStrategy::Exhaustive,
        &quiet,
    )
    .unwrap();
    assert_eq!(scan.points.len(), 17);
    for (i, (pt, &(ref_2dnll, ref_idx))) in scan.points.iter().zip(combine_grid.iter()).enumerate()
    {
        assert_eq!(
            pt.winning_combo,
            vec![ref_idx],
            "O1 grid[{i}] (r={:.2}) winning_combo mismatch",
            pt.poi_val
        );
        assert_close(
            pt.delta_2nll,
            ref_2dnll,
            3e-3,
            2e-3,
            &format!("O1 grid[{i}] (r={:.2}) 2dNLL_env vs Combine", pt.poi_val),
        );
        assert!(
            pt.bma_delta_2nll.is_finite() && pt.bma_delta_2nll >= -1e-9,
            "O1 grid[{i}] invalid Laplace-BMA 2dNLL = {}",
            pt.bma_delta_2nll
        );
    }

    // Individual candidate curves check at r=0.0 (grid[0]) and r=1.20 (grid[8]) vs live RooFit!
    let cand_r0_ref = [25.571429, 26.089467, 26.089467, 27.400058];
    let cand_r12_ref = [2.24716, 6.842644, 6.842644, 0.0016];
    for k in 0..4 {
        assert_close(
            scan.points[0].per_combo_delta_2nll[k],
            cand_r0_ref[k],
            3e-3,
            2e-3,
            &format!("O1 per_combo r=0.0 [{k}]"),
        );
        assert_close(
            scan.points[8].per_combo_delta_2nll[k],
            cand_r12_ref[k],
            3e-3,
            2e-3,
            &format!("O1 per_combo r=1.20 [{k}]"),
        );
    }

    // Exact switching point between bkg_exp (0) and bkg_pow (3) around r ~ 0.416!
    assert!(
        !scan.switching_points.is_empty(),
        "O1 envelope scan must detect exact bkg_exp -> bkg_pow switching point"
    );
    let (sw_r, ref left_c, ref right_c) = scan.switching_points[0];
    assert_eq!(left_c, &vec![0usize]);
    assert_eq!(right_c, &vec![3usize]);
    assert!(
        sw_r > 0.40 && sw_r < 0.45,
        "O1 switching point r={sw_r} expected in (0.40, 0.45)"
    );

    // Exact 68% envelope interval vs live Combine `MultiDimFit --algo singles`!
    let (lo68, hi68) = scan.interval_68.expect("O1 68% envelope interval");
    assert_close(
        lo68,
        0.94636786,
        1e-3,
        2e-3,
        "O1 68% interval lo vs Combine singles",
    );
    assert_close(
        hi68,
        1.49501526,
        1e-3,
        2e-3,
        "O1 68% interval hi vs Combine singles",
    );
    assert!(scan.best_fit.bma_free_energy() < scan.best_fit.penalized_nll);

    // 3. Discovery significance crossing the switching point (`idx=0` at r=0, `idx=3` at r_hat)!
    let sig_o1 = envelope_significance(
        &dm_o1,
        &SignificanceOptions::default(),
        EnvelopeStrategy::Exhaustive,
        &quiet,
    )
    .unwrap();
    assert_close(
        sig_o1.significance,
        5.05682,
        2e-3,
        1e-3,
        "O1 envelope Significance vs Combine",
    );

    // 4. AsymptoticLimits (observed + all 5 expected quantiles) vs live Combine!
    let lim_o1 = envelope_limits(
        &dm_o1,
        &LimitsOptions::default(),
        EnvelopeStrategy::Exhaustive,
        &quiet,
    )
    .unwrap();
    assert_close(
        lim_o1.observed.unwrap(),
        1.6874,
        2e-3,
        3e-3,
        "O1 envelope CLs obs vs Combine",
    );
    let exp_o1_ref = [0.2450, 0.3490, 0.5059, 0.7196, 0.9786];
    for (q, &er) in exp_o1_ref.iter().enumerate() {
        assert_close(
            lim_o1.expected[q],
            er,
            3e-3,
            6e-3,
            &format!("O1 envelope CLs exp[{q}] vs Combine"),
        );
    }
}

// =============================================================================
// Suite 4: Variable-Width Binned ParametricShapeBinPdf Scouting Fit vs Combine
// =============================================================================

#[test]
fn oracle_w3_o4_binned_parametric_shape_bin_pdf_scouting() {
    let edges_str = "[600.0, 650.0, 710.0, 780.0, 860.0, 950.0, 1060.0, 1190.0, 1340.0, 1520.0, 1740.0, 2000.0]";
    let counts_str = "[312.0, 255.0, 198.0, 148.0, 115.0, 118.0, 76.0, 44.0, 26.0, 15.0, 8.0]";
    let edges_vec = vec![
        600.0, 650.0, 710.0, 780.0, 860.0, 950.0, 1060.0, 1190.0, 1340.0, 1520.0, 1740.0, 2000.0,
    ];

    // --- 4A. Declarative TOML `parametric_shape_bin` wrapping Dijet + Laurent + DoubleCrystalBall ---
    let toml_scouting = format!(
        r#"
[workspace]
name = "scouting_o4"

[[observable]]
name = "mjj"
edges = {edges_str}

[[parameter]]
name = "r"
initial = 1.0
bounds = [-2.0, 6.0]
poi = true

[[parameter]]
name = "lumi"
initial = 0.0
bounds = [-5.0, 5.0]
constraint = {{ kind = "gauss", mean = 0.0, sigma = 1.0 }}

[[parameter]]
name = "nbkg"
initial = 1250.0
bounds = [10.0, 10000.0]

[[parameter]]
name = "p1"
initial = 5.0
bounds = [0.1, 25.0]

[[parameter]]
name = "p2"
initial = -4.5
bounds = [-15.0, -0.5]

[[parameter]]
name = "c0"
initial = 1.0
const = true

[[parameter]]
name = "c1"
initial = 500.0
bounds = [0.0, 50000.0]

[[category]]
name = "bkg_idx"
states = ["dijet", "laurent"]
index = 0

[[function]]
name = "sig_norm"
kind = "process_norm"
nominal = 45.0
sym_log_kappas = [{{ param = "lumi", kappa = 1.04 }}]
other_factors = ["r"]

[[pdf]]
name = "sig_dcb_raw"
kind = "double_crystal_ball"
x = "mjj"
mean = 1000.0
sigma = 45.0
alpha_l = 1.5
n_l = 3.0
alpha_r = 1.8
n_r = 4.0

[[pdf]]
name = "sig_dcb_bin"
kind = "parametric_shape_bin"
pdf = "sig_dcb_raw"
observable = "mjj"
edges = {edges_str}

[[pdf]]
name = "bkg_dijet_raw"
kind = "dijet"
x = "mjj"
sqrt_s = 13000.0
params = ["p1", "p2"]

[[pdf]]
name = "bkg_dijet_bin"
kind = "parametric_shape_bin"
pdf = "bkg_dijet_raw"
observable = "mjj"
edges = {edges_str}

[[pdf]]
name = "bkg_laurent_raw"
kind = "laurent"
x = "mjj"
terms = [{{ coeff = "c0", power = 4.0 }}, {{ coeff = "c1", power = 5.0 }}]

[[pdf]]
name = "bkg_laurent_bin"
kind = "parametric_shape_bin"
pdf = "bkg_laurent_raw"
observable = "mjj"
edges = {edges_str}

[[pdf]]
name = "bkg_multi"
kind = "multi_pdf"
cat = "bkg_idx"
pdfs = ["bkg_dijet_bin", "bkg_laurent_bin"]
correction = 0.5

[[pdf]]
name = "model_scout"
kind = "add"
pdfs = ["sig_dcb_bin", "bkg_multi"]
coeffs = ["sig_norm", "nbkg"]
extended = true

[[data_hist]]
name = "data_obs"
observables = ["mjj"]
edges = {edges_str}
counts = {counts_str}

[model]
pdf = "model_scout"
data = "data_obs"
"#
    );

    let g = parse_declarative_toml(&toml_scouting, None).expect("parse O4 scouting TOML");
    let cw = compile_workspace(&g, &CompileOptions::default()).expect("compile O4 scouting");
    assert!(matches!(
        cw.model.channels[0],
        ParametricChannel::BinnedParametric { .. }
    ));

    // Verify exact bin integral sum == 1.0 (< 1e-12) for DoubleCrystalBall, Dijet, and Laurent!
    let m_dijet = cw.with_discrete_indices(&[0]).unwrap();
    let m_laurent = cw.with_discrete_indices(&[1]).unwrap();
    for (tag, model_k) in [("Dijet+DCB", &m_dijet), ("Laurent+DCB", &m_laurent)] {
        let ParametricChannel::BinnedParametric { components, .. } = &model_k.channels[0] else {
            panic!("expected BinnedParametric channel");
        };
        for comp in components {
            let (probs, _) = comp
                .pdf
                .bin_integrals_and_grad(&edges_vec, &model_k.initial)
                .unwrap();
            assert_eq!(probs.len(), 11);
            assert!(probs.iter().all(|&p| p >= 0.0 && p.is_finite()));
            let psum: f64 = probs.iter().sum();
            assert_close(
                psum,
                1.0,
                1e-12,
                1e-12,
                &format!("O4 {tag} '{}' bin integral sum", comp.name),
            );
        }
        let mut pt = model_k.initial.clone();
        pt[model_k.index("lumi").unwrap()] = 0.2;
        audit_gradient(&format!("O4 {tag}"), model_k, &pt);
    }

    // 1. Dijet + DoubleCrystalBall MLE, Hesse, Significance, AsymptoticLimits vs live Combine!
    let fit_dj = fit_parametric(&m_dijet, &[], None, &quiet).unwrap();
    assert!(fit_dj.converged, "O4 Dijet fit failed: {}", fit_dj.message);
    let (r_dj, er_dj) = fit_val(&fit_dj, "r");
    let (p1_dj, ep1_dj) = fit_val(&fit_dj, "p1");
    let (p2_dj, ep2_dj) = fit_val(&fit_dj, "p2");
    let (nb_dj, enb_dj) = fit_val(&fit_dj, "nbkg");
    let (lumi_dj, elumi_dj) = fit_val(&fit_dj, "lumi");
    assert_close(r_dj, 1.0360929939, 5e-4, 5e-4, "O4 Dijet r_hat vs Combine");
    assert_close(er_dj, 0.4031291987, 1e-3, 3e-3, "O4 Dijet r_err vs Combine");
    assert_close(
        p1_dj,
        12.3825794893,
        3e-2,
        3e-3,
        "O4 Dijet p1_hat vs Combine",
    );
    // Note: p1 = 12.4 +/- 9.3 sits 1.3 sigma from bounds [0.1, 25.0], where Minuit2's internal
    // sin() transform compresses the reported error to 8.49; widening p1 bounds in live RooFit
    // (Strategy 2 Hesse) gives 9.3118, matching hep-combine's exact observed Hessian (9.3437) to 0.3%!
    assert_close(
        ep1_dj,
        9.3117987843,
        5e-2,
        5e-3,
        "O4 Dijet p1_err vs live RooFit exact Hesse",
    );
    assert_close(
        p2_dj,
        -3.5052815995,
        5e-3,
        2e-3,
        "O4 Dijet p2_hat vs Combine",
    );
    assert_close(
        ep2_dj,
        0.7676548610,
        5e-3,
        5e-3,
        "O4 Dijet p2_err vs live RooFit exact Hesse",
    );
    assert_close(
        nb_dj,
        1268.3628437329,
        5e-2,
        5e-4,
        "O4 Dijet nbkg_hat vs Combine",
    );
    assert_close(
        enb_dj,
        39.3526883026,
        5e-2,
        3e-3,
        "O4 Dijet nbkg_err vs Combine",
    );
    assert_close(lumi_dj, 0.0, 1e-3, 1e-3, "O4 Dijet lumi_hat vs Combine");
    assert_close(elumi_dj, 1.0, 2e-3, 2e-3, "O4 Dijet lumi_err vs Combine");

    let sig_dj =
        significance_parametric(&m_dijet, &SignificanceOptions::default(), &quiet).unwrap();
    assert_close(
        sig_dj.significance,
        2.7048,
        2e-3,
        1e-3,
        "O4 Dijet Significance vs Combine",
    );

    let lim_dj = asymptotic_limits_parametric(&m_dijet, &LimitsOptions::default(), &quiet).unwrap();
    // Exact 11-bin RooFit Asimov oracle (avoids Combine RooBinSamplingPdf variable-bin last-bin drop).
    assert_close(
        lim_dj.observed.unwrap(),
        1.727497,
        2e-3,
        2e-3,
        "O4 Dijet CLs obs vs live Combine/RooFit",
    );
    let exp_dj_ref = [0.403937, 0.541303, 0.759209, 1.073561, 1.458392];
    for (q, &er) in exp_dj_ref.iter().enumerate() {
        assert_close(
            lim_dj.expected[q],
            er,
            2e-3,
            2e-3,
            &format!("O4 Dijet CLs exp[{q}] vs exact RooFit Asimov"),
        );
    }

    // 2. Laurent + DoubleCrystalBall MLE, Hesse, and Significance vs live Combine!
    // Note: Unscaled x^-4 ~ 1e-12 triggers RooRombergIntegrator's absolute tolerance (-2.5e-4
    // integral bias) in ROOT 6.30; scaling by 1e12 (cancels identically in normalized PDF) gives
    // the exact live RooFit/Combine oracle below, matching hep-combine's closed-form Laurent
    // integral to < 1e-6 on r_hat!
    let fit_laur = fit_parametric(&m_laurent, &[], None, &quiet).unwrap();
    assert!(
        fit_laur.converged,
        "O4 Laurent fit failed: {}",
        fit_laur.message
    );
    let (r_l, er_l) = fit_val(&fit_laur, "r");
    let (c1_l, ec1_l) = fit_val(&fit_laur, "c1");
    let (nb_l, enb_l) = fit_val(&fit_laur, "nbkg");
    assert_close(r_l, 1.2907937331, 1e-4, 1e-4, "O4 Laurent r_hat vs Combine");
    assert_close(
        er_l,
        0.3754219298,
        1e-3,
        2e-3,
        "O4 Laurent r_err vs Combine",
    );
    assert_close(
        c1_l,
        1000.0296337795,
        0.5,
        1e-3,
        "O4 Laurent c1_hat vs Combine",
    );
    assert_close(
        ec1_l,
        524.0189849535,
        2.0,
        5e-3,
        "O4 Laurent c1_err vs Combine",
    );
    assert_close(
        nb_l,
        1256.9143373869,
        2e-2,
        2e-4,
        "O4 Laurent nbkg_hat vs Combine",
    );
    assert_close(
        enb_l,
        38.4681588989,
        5e-2,
        2e-3,
        "O4 Laurent nbkg_err vs Combine",
    );

    let sig_laur =
        significance_parametric(&m_laurent, &SignificanceOptions::default(), &quiet).unwrap();
    assert_close(
        sig_laur.significance,
        3.7667,
        2e-3,
        1e-3,
        "O4 Laurent Significance vs Combine",
    );

    // --- 4B. Binary `.root` BinnedParametric (`hgg_multipdf_ws.root` `data_hist`) ---
    let ws_bin = read_rooworkspace(&fixture_path("wave3/hgg_multipdf_ws.root"), Some("w")).unwrap();
    let cw_bin = compile_workspace(
        &ws_bin,
        &CompileOptions {
            data_name: Some("data_hist".into()),
            ..CompileOptions::default()
        },
    )
    .unwrap();
    let ParametricChannel::BinnedParametric {
        bin_edges,
        components,
        ..
    } = &cw_bin.model.channels[0]
    else {
        panic!("expected BinnedParametric channel for data_hist");
    };
    for comp in components {
        let (probs, _) = comp
            .pdf
            .bin_integrals_and_grad(bin_edges, &cw_bin.model.initial)
            .unwrap();
        let psum: f64 = probs.iter().sum();
        assert_close(
            psum,
            1.0,
            1e-12,
            1e-12,
            "O4 binary .root data_hist bin integral sum",
        );
    }
    audit_gradient(
        "O4 binary .root data_hist",
        &cw_bin.model,
        &cw_bin.model.initial,
    );
    let sig_fixed = vec![
        ("MH".to_string(), 125.0),
        ("sig_sigma".to_string(), 1.5),
        ("sig_a1".to_string(), 1.8),
        ("sig_n1".to_string(), 3.5),
        ("sig_a2".to_string(), 2.1),
        ("sig_n2".to_string(), 4.5),
    ];
    let fit_bin = fit_parametric(&cw_bin.model, &sig_fixed, None, &quiet).unwrap();
    assert!(
        fit_bin.converged,
        "O4 binary .root data_hist fit failed: {}",
        fit_bin.message
    );
}

// =============================================================================
// Suite 5: Hybrid Simultaneous Unbinned RooWorkspace + Multi-Bin TH1 autoMCStats
// =============================================================================

#[test]
fn oracle_w3_o5_hybrid_simultaneous_unbinned_plus_binned_datacard() {
    let dir = unique_temp_dir("o5_hybrid");
    let hgg_root = fixture_path("wave3/hgg_multipdf_ws.root");
    let shapes_root = fixture_path("inputs/shapes.root");
    let card_path = dir.join("hybrid_o5.txt");

    let card_text = format!(
        "\
imax 2
jmax *
kmax *
---------------
shapes data_obs ch_hgg {} w:data_unw
shapes sig      ch_hgg {} w:sig_dcb
shapes bkg      ch_hgg {} w:bkg_exp
shapes *        A      {} A/$PROCESS A/$PROCESS_$SYSTEMATIC
---------------
bin          ch_hgg  A
observation  -1      -1
---------------
bin          ch_hgg  ch_hgg  A     A     A
process      sig     bkg     sig   bkg   other
process      0       1       0     1     2
rate         5.0     10.0    10.0  131.0 5.62
---------------
lumi         lnN     1.05    -     1.05  1.05  1.05
bnorm        lnN     -       -     -     1.10  -
jes          shape   -       -     1     1     -
bkg_scale    rateParam ch_hgg bkg 1.0 [0.05,50.0]
A autoMCStats 10
",
        hgg_root.display(),
        hgg_root.display(),
        hgg_root.display(),
        shapes_root.display(),
    );
    std::fs::write(&card_path, card_text).expect("write hybrid_o5.txt");

    let cw = compile_parametric_datacard(&card_path, "125", &CompileOptions::default(), &quiet)
        .expect("compile hybrid_o5.txt");
    let mut model = cw.model;
    assert_eq!(model.channels.len(), 2);
    assert!(matches!(
        model.channels[0],
        ParametricChannel::Unbinned { .. }
    ));
    assert!(matches!(
        model.channels[1],
        ParametricChannel::BinnedTemplate { .. }
    ));
    assert_eq!(model.channels[0].name(), "ch_hgg");
    assert_eq!(model.channels[1].name(), "A");

    // Fix the 6 DCB signal shape parameters (matching `--freezeParameters` in live Combine).
    for pname in ["MH", "sig_sigma", "sig_a1", "sig_n1", "sig_a2", "sig_n2"] {
        let idx = model.index(pname).unwrap();
        if !model.constant.contains(&idx) {
            model.constant.push(idx);
        }
    }
    // Match Combine's `--setParameterRanges r=-2,6`.
    let r_idx = model.index("r").unwrap();
    model.bounds[r_idx] = (-2.0, 6.0);

    // 1. Verify ZERO constraint double-counting across unbinned + BinnedTemplate channels!
    for cname in ["lumi", "bnorm", "jes"] {
        let cidx = model.index(cname).unwrap();
        let count = model.constraints.iter().filter(|c| c.index == cidx).count();
        assert_eq!(
            count, 1,
            "constraint '{cname}' must appear exactly once, got {count}"
        );
    }
    assert_eq!(
        model.constraints.len(),
        3,
        "expected exactly 3 canonical Gaussian constraints (lumi, bnorm, jes)"
    );
    if let ParametricChannel::BinnedTemplate {
        model: ref bm,
        ref skip_constraints,
        ..
    } = model.channels[1]
    {
        assert_eq!(
            skip_constraints.len(),
            bm.constraints.len(),
            "all BinnedTemplate Gaussian constraints must be promoted and skipped internally"
        );
    }

    // 2. Exact analytic gradient audit (< 1e-6) through BOTH Unbinned DCB+Exp AND 5-bin TH1 + autoMCStats!
    let mut probe = model.initial.clone();
    probe[r_idx] = 0.8;
    probe[model.index("lumi").unwrap()] = 0.25;
    probe[model.index("bnorm").unwrap()] = 0.35;
    probe[model.index("jes").unwrap()] = -0.3;
    probe[model.index("bkg_scale").unwrap()] = 0.7;
    probe[model.index("bkg_exp_lam").unwrap()] = -0.015;
    audit_gradient("O5 hybrid unbinned + TH1 autoMCStats", &model, &probe);

    // 3. Combined MLE & Hesse errors vs live Combine `FitDiagnostics` (`status=0, covQual=3`)!
    let fit_comb = fit_parametric(&model, &[], None, &quiet).unwrap();
    assert!(
        fit_comb.converged,
        "O5 hybrid fit failed: {}",
        fit_comb.message
    );
    let (r_hat, r_err) = fit_val(&fit_comb, "r");
    let (lumi_hat, lumi_err) = fit_val(&fit_comb, "lumi");
    let (bnorm_hat, bnorm_err) = fit_val(&fit_comb, "bnorm");
    let (jes_hat, jes_err) = fit_val(&fit_comb, "jes");
    let (bscale_hat, bscale_err) = fit_val(&fit_comb, "bkg_scale");
    let (lam_hat, lam_err) = fit_val(&fit_comb, "bkg_exp_lam");

    assert_close(
        r_hat,
        0.7387670960,
        5e-4,
        1e-3,
        "O5 hybrid r_hat vs Combine",
    );
    assert_close(
        r_err,
        0.4346545340,
        2e-3,
        5e-3,
        "O5 hybrid r_err vs Combine",
    );
    assert_close(
        lumi_hat,
        0.2008584558,
        2e-3,
        5e-3,
        "O5 hybrid lumi_hat vs Combine",
    );
    assert_close(
        lumi_err,
        0.9439482126,
        3e-3,
        5e-3,
        "O5 hybrid lumi_err vs Combine",
    );
    assert_close(
        bnorm_hat,
        0.3936215327,
        2e-3,
        5e-3,
        "O5 hybrid bnorm_hat vs Combine",
    );
    assert_close(
        bnorm_err,
        0.7848558811,
        3e-3,
        5e-3,
        "O5 hybrid bnorm_err vs Combine",
    );
    assert_close(
        jes_hat,
        -0.3819333217,
        2e-3,
        5e-3,
        "O5 hybrid jes_hat vs Combine",
    );
    assert_close(
        jes_err,
        0.7341330088,
        3e-3,
        5e-3,
        "O5 hybrid jes_err vs Combine",
    );
    assert_close(
        bscale_hat,
        0.6808973136,
        1e-3,
        2e-3,
        "O5 hybrid bkg_scale_hat vs Combine",
    );
    assert_close(
        bscale_err,
        0.2740851371,
        2e-3,
        5e-3,
        "O5 hybrid bkg_scale_err vs Combine",
    );
    assert_close(
        lam_hat,
        -0.0053685927,
        5e-4,
        5e-3,
        "O5 hybrid bkg_exp_lam_hat vs Combine",
    );
    assert_close(
        lam_err,
        0.0162314946,
        8.5e-4,
        3e-2,
        "O5 hybrid bkg_exp_lam_err vs Combine",
    );

    // 4. Channel masking (`set_channel_masked`) verification:
    //    Masking A isolates ch_hgg; masking ch_hgg isolates A; combined sigma_r is strictly tighter!
    let mut only_hgg = model.clone();
    assert!(only_hgg.set_channel_masked("A", true));
    assert!(!only_hgg.set_channel_masked("nonexistent_channel", true));
    let fit_hgg = fit_parametric(&only_hgg, &[], None, &quiet).unwrap();
    assert!(fit_hgg.converged);
    let (r_hgg, _) = fit_val(&fit_hgg, "r");

    let mut only_a = model.clone();
    assert!(only_a.set_channel_masked("ch_hgg", true));
    // Freeze unreferenced unconstrained parameters private to the masked ch_hgg channel.
    let fit_a = fit_parametric(
        &only_a,
        &[("bkg_scale".into(), 1.0), ("bkg_exp_lam".into(), -0.02)],
        None,
        &quiet,
    )
    .unwrap();
    assert!(fit_a.converged, "only_a fit failed: {}", fit_a.message);
    let (r_a, r_err_a) = fit_val(&fit_a, "r");

    // Exact additivity of masked NLLs: NLL(full) + NLL(both masked) == NLL(only_hgg) + NLL(only_a)!
    let mut both_masked = model.clone();
    assert!(both_masked.set_channel_masked("A", true));
    assert!(both_masked.set_channel_masked("ch_hgg", true));
    assert_close(
        model.nll(&probe) + both_masked.nll(&probe),
        only_hgg.nll(&probe) + only_a.nll(&probe),
        1e-12,
        1e-12,
        "O5 masked NLL additivity",
    );
    // Combined MLE must lie strictly between the two single-channel MLEs (ch_hgg ~ 0.615 < 0.739 < A ~ 2.0)
    // and match standalone ch_hgg MLE (r = 3.07515 / 5.0 = 0.61503)!
    assert_close(
        r_hgg,
        0.61503,
        5e-4,
        5e-4,
        "O5 masked only_hgg r_hat vs standalone",
    );
    assert!(
        r_hgg < r_hat && r_hat < r_a,
        "combined r_hat ({r_hat}) must lie strictly between ch_hgg ({r_hgg}) and A ({r_a})"
    );
    assert!(
        r_err < r_err_a,
        "combined sigma_r ({r_err}) must be strictly tighter than binned channel A ({r_err_a})"
    );

    // 5. Combined Significance & AsymptoticLimits vs live Combine!
    let sig_comb =
        significance_parametric(&model, &SignificanceOptions::default(), &quiet).unwrap();
    assert_close(
        sig_comb.significance,
        2.82794,
        2e-3,
        2e-3,
        "O5 hybrid Significance vs Combine",
    );

    let lim_comb = asymptotic_limits_parametric(&model, &LimitsOptions::default(), &quiet).unwrap();
    // Live Combine with CMS_hgg_mass.setBins(1000) continuous Asimov:
    assert_close(
        lim_comb.observed.unwrap(),
        1.6412,
        3e-3,
        3e-3,
        "O5 hybrid CLs obs vs Combine",
    );
    let exp_o5_ref = [0.2811, 0.4123, 0.6543, 1.0664, 1.6506];
    for (q, &er) in exp_o5_ref.iter().enumerate() {
        assert_close(
            lim_comb.expected[q],
            er,
            4e-3,
            6e-3,
            &format!("O5 hybrid CLs exp[{q}] vs Combine"),
        );
    }

    let _ = std::fs::remove_dir_all(&dir);
}
