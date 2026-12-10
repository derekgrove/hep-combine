//! Wave 5 Beyond-Combine R&D Tests: Shared-Background Signal-Grid Engine (`src/signal_grid.rs`).
//!
//! Covers:
//! 1. Exactness oracle (`< 1e-6` relative) across a 25-point signal mass/shape/MC-err/lnN grid
//!    against independent per-point `stats::limits_with` + `fit::fit` + `stats::significance_with`
//!    + `likelihood::expected_significance_postfit_asimov`.
//! 2. Exactness oracle on alternative statistical modes (`qtilde = false`, `LimitRule::Pmu`,
//!    `uncapped = true`) and on real shape-template cards (`examples/scale_500bin/card.txt`).
//! 3. Speedup verification on a 50-point grid over a realistic 40-bin, 15-nuisance, 3-rateParam,
//!    40-BB-lite card (`shared_bg_fits == 1` and material speedup vs sequential independent runs).
//! 4. Edge cases & CLI/API round-trip: blind mode (verifying observed data is untouched),
//!    zero-signal point (zero panic, zero NaN), mismatched signal cell counts / invalid specs
//!    returning clean `Err`, JSON loaders, `api::signal_grid`, and the native
//!    `hep-combine signal-grid` CLI subcommand.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;

use hep_combine::api::{self, BinnedModel};
use hep_combine::error::{CombineError, EngineError};
use hep_combine::fit;
use hep_combine::likelihood::expected_significance_postfit_asimov;
use hep_combine::model::Model;
use hep_combine::signal_grid::{
    apply_signal_point, load_signal_grid_json, parse_signal_grid_json, run_signal_grid,
    run_signal_grid_typed, signal_cell_indices, SharedBackgroundCache, SignalGridOptions,
    SignalGridResult, SignalPointSpec,
};
use hep_combine::stats::{self, LimitRule, LimitsOptions, SignificanceOptions};

static SCRATCH_COUNTER: AtomicUsize = AtomicUsize::new(0);

fn scratch_dir(tag: &str) -> PathBuf {
    let n = SCRATCH_COUNTER.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!(
        "hep_combine_wave5_siggrid_{tag}_{}_{n}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("create temp scratch dir");
    dir
}

fn assert_close(label: &str, got: f64, want: f64, rtol: f64, atol: f64) -> f64 {
    assert!(
        got.is_finite() && want.is_finite(),
        "{label}: non-finite value (got={got}, want={want})"
    );
    let diff = (got - want).abs();
    let scale = want.abs().max(got.abs());
    let rel = if scale > atol { diff / scale } else { diff };
    assert!(
        diff <= atol || diff <= rtol * scale,
        "{label}: mismatch got={got:.10e}, want={want:.10e}, abs_diff={diff:.3e}, rel_diff={rel:.3e} (rtol={rtol:.1e}, atol={atol:.1e})"
    );
    rel
}

/// Build a realistic multi-channel, multi-bin datacard with correlated symmetric & asymmetric
/// `lnN` systematics, floating `rateParam`s, and `autoMCStats` Barlow–Beeston-lite enabled on
/// every bin.
fn build_realistic_card_and_model(
    n_channels: usize,
    bins_per_ch: usize,
    n_lnn_systs: usize,
    n_rate_params: usize,
) -> (String, Model) {
    let n_bins = n_channels * bins_per_ch;
    let procs = ["sig", "ttbar", "wjets", "qcd"];
    let n_procs = procs.len();

    let mut card = String::new();
    card.push_str(&format!("imax {n_bins}\n"));
    card.push_str(&format!("jmax {}\n", n_procs - 1));
    card.push_str("kmax *\n");
    card.push_str("------------------------------------------------------------\n");

    let mut bin_names = Vec::with_capacity(n_bins);
    let mut obs_vals = Vec::with_capacity(n_bins);
    let mut cell_bins = Vec::with_capacity(n_bins * n_procs);
    let mut cell_procs = Vec::with_capacity(n_bins * n_procs);
    let mut cell_pids = Vec::with_capacity(n_bins * n_procs);
    let mut cell_rates = Vec::with_capacity(n_bins * n_procs);

    for ch in 0..n_channels {
        for b in 0..bins_per_ch {
            let idx = ch * bins_per_ch + b;
            let bname = format!("ch{ch}_b{b}");
            bin_names.push(bname.clone());

            let s0 = 4.0 + 1.5 * ((idx % 5) as f64) + 0.4 * (ch as f64);
            let frac = (b as f64) / (bins_per_ch.max(2) as f64 - 1.0);
            // Distinct channel/bin profiles so each floating background rateParam is well-identified
            let (b_tt, b_wj, b_qcd) = match ch % 3 {
                0 => (
                    55.0 * (0.4 + 0.8 * frac) + 12.0,
                    16.0 * (-0.35 * (b as f64)).exp() + 4.0,
                    10.0 * (-0.50 * (b as f64)).exp() + 2.0,
                ),
                1 => (
                    14.0 * (0.3 + 0.5 * frac) + 5.0,
                    48.0 * (1.2 - 0.5 * frac) + 10.0,
                    12.0 * (-0.45 * (b as f64)).exp() + 3.0,
                ),
                _ => (
                    18.0 * (-0.15 * (b as f64)).exp() + 6.0,
                    15.0 * (0.5 + 0.4 * frac) + 5.0,
                    42.0 * (-0.30 * (b as f64)).exp() + 8.0,
                ),
            };

            // Deterministic realistic data fluctuation (both excesses and deficits across bins)
            let bkg_tot = b_tt + b_wj + b_qcd;
            let pull_wave = ((idx as f64 * 1.37).sin()) * bkg_tot.sqrt() * 0.9;
            let obs = (bkg_tot + 0.35 * s0 + pull_wave).max(1.0).round();
            obs_vals.push(obs);

            let rates = [s0, b_tt, b_wj, b_qcd];
            for (pi, &p) in procs.iter().enumerate() {
                cell_bins.push(bname.clone());
                cell_procs.push(p.to_string());
                cell_pids.push(pi.to_string());
                cell_rates.push(format!("{:.4}", rates[pi]));
            }
        }
    }

    card.push_str("bin         ");
    card.push_str(&bin_names.join(" "));
    card.push('\n');
    card.push_str("observation ");
    card.push_str(
        &obs_vals
            .iter()
            .map(|v| format!("{v:.0}"))
            .collect::<Vec<_>>()
            .join(" "),
    );
    card.push('\n');
    card.push_str("------------------------------------------------------------\n");
    card.push_str("bin         ");
    card.push_str(&cell_bins.join(" "));
    card.push('\n');
    card.push_str("process     ");
    card.push_str(&cell_procs.join(" "));
    card.push('\n');
    card.push_str("process     ");
    card.push_str(&cell_pids.join(" "));
    card.push('\n');
    card.push_str("rate        ");
    card.push_str(&cell_rates.join(" "));
    card.push('\n');
    card.push_str("------------------------------------------------------------\n");

    // Correlated symmetric and asymmetric lnN systematics
    for s in 0..n_lnn_systs {
        let sname = format!("syst_{s:02}");
        let mut entries = Vec::with_capacity(n_bins * n_procs);
        for b in 0..n_bins {
            for p in 0..n_procs {
                let active = match s {
                    0 => true,                                  // global luminosity
                    1 => p == 0 || p == 1,                      // correlated sig + ttbar
                    2 => p == 2 || p == 3,                      // correlated wjets + qcd
                    3 => p == 0,                                // pure signal theory
                    _ => (b + p + s) % 3 != 0,                  // structured detector/theory syst
                };
                if !active {
                    entries.push("-".to_string());
                } else if s % 3 == 1 {
                    // Asymmetric lnN
                    let d = 0.97 - 0.008 * (((b + p + s) % 4) as f64);
                    let u = 1.035 + 0.01 * (((b + s) % 4) as f64);
                    entries.push(format!("{d:.3}/{u:.3}"));
                } else {
                    let k = 1.02 + 0.015 * (((b + p + s) % 5) as f64);
                    entries.push(format!("{k:.3}"));
                }
            }
        }
        card.push_str(&format!("{sname:<12} lnN {}\n", entries.join(" ")));
    }

    // Floating background rateParams
    let rp_procs = ["ttbar", "wjets", "qcd"];
    for proc_name in rp_procs.iter().take(n_rate_params) {
        card.push_str(&format!(
            "sf_{proc_name} rateParam * {proc_name} 1.0 [0.2,4.0]\n"
        ));
    }

    let dc = hep_combine::datacard::parse("realistic_grid.txt", &card).expect("parse card");
    let mut model = Model::new(&dc, None).expect("build model");

    // Enable Barlow–Beeston-lite (`autoMCStats`) on every bin with realistic MC relative errors
    model.bb = vec![true; n_bins];
    model.bb_range = Some(7.0);
    {
        let st = model.structure_mut();
        for i in 0..st.cells.len() {
            let p_mod = i % n_procs;
            let b_idx = st.cell_bin[i];
            st.rel_err[i] = match p_mod {
                0 => 0.06 + 0.01 * ((b_idx % 4) as f64), // signal MC rel err
                1 => 0.03 + 0.005 * ((b_idx % 3) as f64),
                2 => 0.05 + 0.008 * ((b_idx % 3) as f64),
                _ => 0.08 + 0.01 * ((b_idx % 2) as f64),
            };
        }
    }

    (card, model)
}

/// Generate `n_points` diverse signal mass/shape points (varying overall scale, localized bin
/// shapes, signal MC relative errors, and optional per-point `lnN` overrides).
fn build_signal_points(base_model: &Model, n_points: usize, with_overrides: bool) -> Vec<SignalPointSpec> {
    let sig_cells = signal_cell_indices(base_model);
    let n_sig = sig_cells.len();
    let mut points = Vec::with_capacity(n_points);

    for p in 0..n_points {
        let mass = 200.0 + 25.0 * (p as f64);
        let center = (p as f64 / (n_points.max(1) as f64)) * ((n_sig.saturating_sub(1)) as f64);
        let width = 1.2 + 0.35 * ((p % 5) as f64);
        // Span a wide dynamic range of signal cross-sections (small, medium, large)
        let amp = match p % 5 {
            0 => 1.8,
            1 => 5.5,
            2 => 14.0,
            3 => 32.0,
            _ => 0.75,
        };

        let mut rates = Vec::with_capacity(n_sig);
        let mut rel_errs = Vec::with_capacity(n_sig);
        for i in 0..n_sig {
            let d = (i as f64 - center) / width;
            let bump = (-0.5 * d * d).exp();
            let tail = 0.08 * ((i + p) % 3) as f64;
            let y = amp * (bump + tail);
            rates.push((y * 1e4).round() / 1e4);
            rel_errs.push(0.03 + 0.02 * (((i + p) % 6) as f64));
        }

        let mut meta = BTreeMap::new();
        meta.insert("mass".into(), mass);
        meta.insert("xsec_pb".into(), amp * 0.01);

        let mut spec = if p % 4 == 3 {
            // Exercise keyed `ByKey` specification ("bin/proc" and unambiguous "bin")
            let mut map = BTreeMap::new();
            for (idx, &cell) in sig_cells.iter().enumerate() {
                let (ref bin, ref proc_name) = base_model.cells[cell];
                let key = if idx % 2 == 0 {
                    format!("{bin}/{proc_name}")
                } else {
                    bin.clone()
                };
                map.insert(key, rates[idx]);
            }
            SignalPointSpec::from_map(format!("m{mass:.0}"), map)
        } else {
            SignalPointSpec::from_rates(format!("m{mass:.0}"), rates)
        };
        spec = spec.with_rel_errs(rel_errs).with_metadata(meta);

        if with_overrides && p % 3 == 1 && base_model.lnn_names.iter().any(|n| n == "syst_03") {
            let ov: Vec<Option<(f64, f64)>> = (0..n_sig)
                .map(|i| {
                    if i % 3 == 0 {
                        Some((0.92, 1.09))
                    } else if i % 3 == 1 {
                        None
                    } else {
                        Some((1.0, 1.0)) // removes systematic on this signal cell
                    }
                })
                .collect();
            spec = spec.with_lnn_override("syst_03", ov);
        }

        points.push(spec);
    }
    points
}

// ============================================================================
// 1. Exactness Oracle: 25-Point Grid (< 1e-6 relative across ALL metrics!)
// ============================================================================

#[test]
fn exactness_oracle_25_point_grid_matches_independent_to_1e_6() {
    let (_card, base_model) = build_realistic_card_and_model(3, 4, 8, 2);
    let points = build_signal_points(&base_model, 25, true);

    let opts = SignalGridOptions::default();
    let grid_res = run_signal_grid(&base_model, &points, &opts).expect("run 25-point signal grid");

    assert_eq!(grid_res.n_points, 25);
    assert_eq!(grid_res.points.len(), 25);
    assert_eq!(
        grid_res.shared_bg_fits, 1,
        "shared background fit must run exactly ONCE"
    );

    let mut max_rel_obs_lim = 0.0_f64;
    let mut max_rel_exp_lim = 0.0_f64;
    let mut max_rel_r_hat = 0.0_f64;
    let mut max_rel_r_err = 0.0_f64;
    let mut max_rel_z_obs = 0.0_f64;
    let mut max_rel_z_pre = 0.0_f64;
    let mut max_rel_z_post = 0.0_f64;

    let mut n_excess_points = 0usize;
    let mut n_zero_rhat_points = 0usize;

    for (idx, (spec, got)) in points.iter().zip(&grid_res.points).enumerate() {
        assert_eq!(got.label, spec.label);
        assert_eq!(got.metadata, spec.metadata);
        assert!(
            got.converged,
            "point {} ({}) failed to converge: {:?}",
            idx, got.label, got.diagnostic
        );

        let pt_model = apply_signal_point(&base_model, spec).expect("apply signal point");

        // Independent cold asymptotic limits
        let lim_ref = stats::limits_with(&pt_model, &LimitsOptions::default(), &hep_combine::quiet)
            .expect("independent limits");

        // Independent cold global fit (multi-start via Profile::new, polished to EDM < 1e-12 so
        // the reference MLE itself has < 1e-9 coordinate precision rather than 1e-6-EDM jitter)
        let prof_ref = stats::Profile::new(&pt_model);
        let fit_ref = fit::fit_with(
            &pt_model,
            &[],
            Some(&prof_ref.best.point),
            1e-14,
            50,
            &hep_combine::quiet,
        )
        .expect("independent tight MLE");
        let r_hat_ref = fit_ref.point[pt_model.primary_poi()];
        let poi_pos = fit_ref
            .names
            .iter()
            .position(|n| n == &pt_model.poi)
            .expect("poi in fit result");
        let r_err_ref = fit_ref.errors[poi_pos];

        if r_hat_ref > 1e-4 {
            n_excess_points += 1;
        } else {
            n_zero_rhat_points += 1;
        }

        // Independent cold observed significance
        let sig_obs_ref = stats::significance_with(
            &pt_model,
            &SignificanceOptions::default(),
            &hep_combine::quiet,
        )
        .expect("independent obs significance");

        // Independent cold pre-fit expected significance
        let sig_pre_ref = stats::significance_with(
            &pt_model,
            &SignificanceOptions {
                expected: true,
                ..SignificanceOptions::default()
            },
            &hep_combine::quiet,
        )
        .expect("independent pre-fit expected significance");

        // Independent cold post-fit expected significance
        let sig_post_ref = expected_significance_postfit_asimov(
            &pt_model,
            &SignificanceOptions::default(),
            &hep_combine::quiet,
        )
        .expect("independent post-fit expected significance");

        // Compare observed limit
        let obs_got = got.observed_limit.expect("observed_limit present");
        let obs_ref = lim_ref.observed.expect("ref observed_limit present");
        max_rel_obs_lim = max_rel_obs_lim.max(assert_close(
            &format!("pt[{idx}] {} obs_limit", got.label),
            obs_got,
            obs_ref,
            1e-6,
            1e-6,
        ));

        // Compare all 5 expected quantiles (-2sigma..+2sigma)
        let exp_got = got.expected_limits.expect("expected_limits present");
        for (q, (&got_q, &ref_q)) in exp_got.iter().zip(&lim_ref.expected).enumerate() {
            max_rel_exp_lim = max_rel_exp_lim.max(assert_close(
                &format!("pt[{idx}] {} exp_limit[{q}]", got.label),
                got_q,
                ref_q,
                1e-6,
                1e-6,
            ));
        }

        // Compare r_hat and r_err (`REV-50`: r_err is None when r_hat sits on a bound, exact Hesse in interior)
        let r_hat_got = got.r_hat.expect("r_hat present");
        max_rel_r_hat = max_rel_r_hat.max(assert_close(
            &format!("pt[{idx}] {} r_hat", got.label),
            r_hat_got,
            r_hat_ref,
            1e-6,
            1e-6,
        ));
        if fit_ref.at_bound.iter().any(|n| n == &pt_model.poi) || r_hat_ref <= 1e-8 {
            assert_eq!(
                got.r_err, None,
                "pt[{idx}] {} at lower bound must report r_err = None (never Some(0.0), REV-50)",
                got.label
            );
        } else {
            let r_err_got = got.r_err.expect("interior r_err present");
            max_rel_r_err = max_rel_r_err.max(assert_close(
                &format!("pt[{idx}] {} r_err", got.label),
                r_err_got,
                r_err_ref,
                1e-6,
                1e-6,
            ));
        }

        // Compare observed, pre-fit expected, and post-fit expected significance
        let z_obs_got = got
            .observed_significance
            .expect("observed_significance present");
        max_rel_z_obs = max_rel_z_obs.max(assert_close(
            &format!("pt[{idx}] {} Z_obs", got.label),
            z_obs_got,
            sig_obs_ref.significance,
            1e-6,
            1e-6,
        ));

        let z_pre_got = got
            .expected_significance_prefit
            .expect("expected_significance_prefit present");
        max_rel_z_pre = max_rel_z_pre.max(assert_close(
            &format!("pt[{idx}] {} Z_exp_prefit", got.label),
            z_pre_got,
            sig_pre_ref.significance,
            1e-6,
            1e-6,
        ));

        let z_post_got = got
            .expected_significance_postfit
            .expect("expected_significance_postfit present");
        max_rel_z_post = max_rel_z_post.max(assert_close(
            &format!("pt[{idx}] {} Z_exp_postfit", got.label),
            z_post_got,
            sig_post_ref.significance,
            1e-6,
            1e-6,
        ));
    }

    // Verify the test grid genuinely exercised both positive excesses and boundary r_hat == 0
    assert!(
        n_excess_points >= 5 && n_zero_rhat_points >= 1,
        "expected mixed excess/deficit grid: excess={n_excess_points}, zero_rhat={n_zero_rhat_points}"
    );

    eprintln!(
        "[25-pt exactness oracle] max rel diffs: obs_lim={max_rel_obs_lim:.2e}, exp_lim={max_rel_exp_lim:.2e}, r_hat={max_rel_r_hat:.2e}, r_err={max_rel_r_err:.2e}, Z_obs={max_rel_z_obs:.2e}, Z_pre={max_rel_z_pre:.2e}, Z_post={max_rel_z_post:.2e} (excess={n_excess_points}, zero_rhat={n_zero_rhat_points})"
    );
}

// ============================================================================
// 2. Alternative Modes (qtilde=0, Pmu, uncapped) & Shape Template Card Parity
// ============================================================================

#[test]
fn exactness_oracle_qtilde0_pmu_uncapped_and_shape_templates() {
    // 2a. Unbounded q_mu (qtilde=false), Pmu rule, uncapped signed significance
    let (_card, base_model) = build_realistic_card_and_model(2, 3, 5, 1);
    let points = build_signal_points(&base_model, 6, false);
    let opts = SignalGridOptions {
        compute_limits: true,
        compute_significance: true,
        limits_options: LimitsOptions {
            cl: 0.90,
            qtilde: false,
            rule: LimitRule::Pmu,
            ..LimitsOptions::default()
        },
        significance_options: SignificanceOptions {
            uncapped: true,
            expect_signal: 1.5,
            ..SignificanceOptions::default()
        },
        ..SignalGridOptions::default()
    };

    let res = run_signal_grid(&base_model, &points, &opts).expect("run alt-mode grid");
    assert_eq!(res.shared_bg_fits, 1);

    for (spec, got) in points.iter().zip(&res.points) {
        assert!(got.converged, "point {} failed: {:?}", got.label, got.diagnostic);
        let pt_model = apply_signal_point(&base_model, spec).expect("apply point");
        let lim_ref = stats::limits_with(&pt_model, &opts.limits_options, &hep_combine::quiet)
            .expect("ref limits");
        let sig_obs_ref = stats::significance_with(
            &pt_model,
            &opts.significance_options,
            &hep_combine::quiet,
        )
        .expect("ref obs sig");
        let sig_pre_ref = stats::significance_with(
            &pt_model,
            &SignificanceOptions {
                expected: true,
                ..opts.significance_options
            },
            &hep_combine::quiet,
        )
        .expect("ref pre sig");
        let sig_post_ref = expected_significance_postfit_asimov(
            &pt_model,
            &opts.significance_options,
            &hep_combine::quiet,
        )
        .expect("ref post sig");

        assert_close(
            "alt obs_lim",
            got.observed_limit.expect("obs_lim"),
            lim_ref.observed.expect("ref obs_lim"),
            1e-6,
            1e-6,
        );
        let exp_got = got.expected_limits.expect("exp_lim");
        for (&got_q, &ref_q) in exp_got.iter().zip(&lim_ref.expected) {
            assert_close("alt exp_lim", got_q, ref_q, 1e-6, 1e-6);
        }
        assert_close(
            "alt Z_obs",
            got.observed_significance.expect("z_obs"),
            sig_obs_ref.significance,
            1e-6,
            1e-6,
        );
        assert_close(
            "alt Z_pre",
            got.expected_significance_prefit.expect("z_pre"),
            sig_pre_ref.significance,
            1e-6,
            1e-6,
        );
        assert_close(
            "alt Z_post",
            got.expected_significance_postfit.expect("z_post"),
            sig_post_ref.significance,
            1e-6,
            1e-6,
        );
    }

    // 2b. Real LHC shape-template + background morphs + rateParams + merged autoMCStats card (500 bins!)
    let scale_card = Path::new(env!("CARGO_MANIFEST_DIR")).join("examples/scale_500bin/card.txt");
    let (_, raw_shape_model) =
        hep_combine::load(scale_card.to_str().expect("utf8 path"), "125", &hep_combine::quiet)
            .expect("load 500-bin shape card");
    let sig_cells = signal_cell_indices(&raw_shape_model);
    assert_eq!(sig_cells.len(), 500, "scale_500bin has 500 signal cells");

    let nom_yields = raw_shape_model.cell_yields(&raw_shape_model.nominal(1.0));
    let mut shape_points = Vec::new();
    for (p, &scale) in [0.5_f64, 1.0, 2.2].iter().enumerate() {
        let rates: Vec<f64> = sig_cells
            .iter()
            .enumerate()
            .map(|(i, &c)| {
                let tilt = 0.7 + 0.6 * ((i % 50) as f64 / 49.0);
                nom_yields[c] * scale * if p == 1 { 1.0 } else { tilt }
            })
            .collect();
        shape_points.push(SignalPointSpec::from_rates(format!("shape_pt{p}"), rates));
    }

    // REV-10: base card with signal template vertical morphs must fail closed with Unsupported
    let morph_err = run_signal_grid_typed(
        &raw_shape_model,
        &shape_points,
        &SignalGridOptions::default(),
    )
    .expect_err("signal template morphs must fail closed (REV-10)");
    assert!(
        matches!(morph_err, EngineError::Unsupported { .. }),
        "expected EngineError::Unsupported for signal shape morphs, got {morph_err:?}"
    );
    assert!(
        morph_err.to_string().contains("signal shape"),
        "expected descriptive signal-shape error message, got: {morph_err}"
    );

    // Strip vertical shape morphs from signal templates (keeping all 50 background template morphs,
    // 35 correlated lnN, 4 floating rateParams, and 500 merged BB-lite bins!) and verify exact parity.
    let mut shape_model = raw_shape_model;
    {
        let st = shape_model.structure_mut();
        for t in &mut st.templates {
            if t.cells.iter().any(|&c| st.is_signal[c]) {
                t.morphs.clear();
            }
        }
    }

    let shape_res = run_signal_grid(&shape_model, &shape_points, &SignalGridOptions::default())
        .expect("run 500-bin shape signal grid");
    assert_eq!(shape_res.shared_bg_fits, 1);

    for (spec, got) in shape_points.iter().zip(&shape_res.points) {
        assert!(got.converged, "shape point {} failed: {:?}", got.label, got.diagnostic);
        let pt_model = apply_signal_point(&shape_model, spec).expect("apply shape point");
        let lim_ref = stats::limits_with(&pt_model, &LimitsOptions::default(), &hep_combine::quiet)
            .expect("ref shape limits");
        let sig_obs_ref = stats::significance_with(
            &pt_model,
            &SignificanceOptions::default(),
            &hep_combine::quiet,
        )
        .expect("ref shape obs sig");
        let sig_pre_ref = stats::significance_with(
            &pt_model,
            &SignificanceOptions {
                expected: true,
                ..SignificanceOptions::default()
            },
            &hep_combine::quiet,
        )
        .expect("ref shape pre sig");

        assert_close(
            "shape obs_lim",
            got.observed_limit.expect("obs_lim"),
            lim_ref.observed.expect("ref obs_lim"),
            1e-6,
            1e-6,
        );
        let exp_got = got.expected_limits.expect("exp_lim");
        for (&got_q, &ref_q) in exp_got.iter().zip(&lim_ref.expected) {
            assert_close("shape exp_lim", got_q, ref_q, 1e-6, 1e-6);
        }
        assert_close(
            "shape Z_obs",
            got.observed_significance.expect("z_obs"),
            sig_obs_ref.significance,
            1e-6,
            1e-6,
        );
        assert_close(
            "shape Z_pre",
            got.expected_significance_prefit.expect("z_pre"),
            sig_pre_ref.significance,
            1e-6,
            1e-6,
        );
    }
}

// ============================================================================
// 3. Speedup Verification on a 50-Point Grid (40-bin, 15-nuisance, 3-rateParam)
// ============================================================================

#[test]
fn speedup_verification_50_point_grid_and_single_shared_bg_fit() {
    let (_card, base_model) = build_realistic_card_and_model(4, 10, 15, 3);
    let points = build_signal_points(&base_model, 50, false);

    // 1. Run shared-background signal grid (parallel = true)
    let t_grid_par = Instant::now();
    let grid_par = run_signal_grid(&base_model, &points, &SignalGridOptions::default())
        .expect("parallel 50-point signal grid");
    let grid_par_ms = t_grid_par.elapsed().as_secs_f64() * 1e3;

    assert_eq!(grid_par.n_points, 50);
    assert_eq!(
        grid_par.shared_bg_fits, 1,
        "shared background fit must run strictly ONCE across all 50 points"
    );
    assert!(
        grid_par.points.iter().all(|p| p.converged),
        "all 50 points must converge"
    );

    // 2. Also measure sequential shared-background mode (isolating algorithmic speedup)
    let serial_opts = SignalGridOptions {
        parallel: false,
        ..SignalGridOptions::default()
    };
    let t_grid_seq = Instant::now();
    let grid_seq = run_signal_grid(&base_model, &points, &serial_opts)
        .expect("sequential 50-point signal grid");
    let grid_seq_ms = t_grid_seq.elapsed().as_secs_f64() * 1e3;
    assert_eq!(grid_seq.shared_bg_fits, 1);

    // 3. Run sequential independent per-point limits + significance (obs, pre-fit, post-fit)
    let t_indep = Instant::now();
    for (idx, spec) in points.iter().enumerate() {
        let pt_model = apply_signal_point(&base_model, spec).expect("apply point");
        let lim = stats::limits_with(&pt_model, &LimitsOptions::default(), &hep_combine::quiet)
            .expect("indep limits");
        let z_obs = stats::significance_with(
            &pt_model,
            &SignificanceOptions::default(),
            &hep_combine::quiet,
        )
        .expect("indep obs sig");
        let z_pre = stats::significance_with(
            &pt_model,
            &SignificanceOptions {
                expected: true,
                ..SignificanceOptions::default()
            },
            &hep_combine::quiet,
        )
        .expect("indep pre sig");
        let z_post = expected_significance_postfit_asimov(
            &pt_model,
            &SignificanceOptions::default(),
            &hep_combine::quiet,
        )
        .expect("indep post sig");

        // Spot-check exact parity on every 10th point
        if idx % 10 == 0 {
            let got = &grid_par.points[idx];
            assert_close(
                "50pt obs_lim",
                got.observed_limit.expect("obs_lim"),
                lim.observed.expect("ref obs_lim"),
                1e-6,
                1e-6,
            );
            assert_close(
                "50pt exp_med",
                got.expected_limits.expect("exp_lim")[2],
                lim.expected[2],
                1e-6,
                1e-6,
            );
            assert_close(
                "50pt Z_obs",
                got.observed_significance.expect("z_obs"),
                z_obs.significance,
                1e-6,
                1e-6,
            );
            assert_close(
                "50pt Z_pre",
                got.expected_significance_prefit.expect("z_pre"),
                z_pre.significance,
                1e-6,
                1e-6,
            );
            assert_close(
                "50pt Z_post",
                got.expected_significance_postfit.expect("z_post"),
                z_post.significance,
                1e-6,
                1e-6,
            );
        }
    }
    let indep_ms = t_indep.elapsed().as_secs_f64() * 1e3;

    let seq_speedup = indep_ms / grid_seq_ms;
    let par_speedup = indep_ms / grid_par_ms;
    eprintln!(
        "[50-pt benchmark (40 bins, 15 lnN, 3 rateParam, 40 BB-lite)] independent={indep_ms:.1} ms | shared_bg_seq={grid_seq_ms:.1} ms ({seq_speedup:.2}x) | shared_bg_par={grid_par_ms:.1} ms ({par_speedup:.2}x) | shared_bg_setup={:.1} ms",
        grid_par.shared_bg_fit_ms
    );

    assert!(
        seq_speedup > 1.5,
        "even sequential shared-bg engine must be materially faster than independent cold runs (got {seq_speedup:.2}x: {grid_seq_ms:.1} ms vs {indep_ms:.1} ms)"
    );
    assert!(
        par_speedup > 2.5,
        "parallel shared-bg engine must be materially faster than independent cold runs (got {par_speedup:.2}x: {grid_par_ms:.1} ms vs {indep_ms:.1} ms)"
    );
}

// ============================================================================
// 4. Edge Cases: Blind Mode, Zero-Signal Point, Validation Errors, Loaders
// ============================================================================

#[test]
fn edge_cases_blind_zero_signal_validation_and_json_loaders() {
    let (_card, base_model) = build_realistic_card_and_model(2, 3, 5, 1);
    let n_sig = signal_cell_indices(&base_model).len();
    let base_points = build_signal_points(&base_model, 4, false);

    // 4a. Blind mode: observed data is NEVER used and observed outputs are None
    let blind_opts = SignalGridOptions {
        blind: true,
        ..SignalGridOptions::default()
    };
    let blind_res = run_signal_grid(&base_model, &base_points, &blind_opts).expect("blind grid");
    assert_eq!(blind_res.shared_bg_fits, 0, "blind mode must not fit observed data");

    // Perturb observed data wildly and verify blind output is BIT-FOR-BIT identical!
    let mut perturbed = base_model.clone();
    for x in &mut perturbed.n_obs {
        *x = *x * 5.0 + 777.0;
    }
    let blind_perturbed =
        run_signal_grid(&perturbed, &base_points, &blind_opts).expect("blind grid on perturbed data");

    for (spec, (p1, p2)) in base_points
        .iter()
        .zip(blind_res.points.iter().zip(&blind_perturbed.points))
    {
        assert!(p1.converged);
        assert_eq!(p1.observed_limit, None);
        assert_eq!(p1.r_hat, None);
        assert_eq!(p1.r_err, None);
        assert_eq!(p1.observed_significance, None);
        assert_eq!(p1.expected_significance_postfit, None);
        assert_eq!(p1.expected_limits, p2.expected_limits);
        assert_eq!(p1.expected_significance_prefit, p2.expected_significance_prefit);

        let pt_model = apply_signal_point(&base_model, spec).expect("apply point");
        let lim_ref = stats::limits_with(
            &pt_model,
            &LimitsOptions {
                blind: true,
                ..LimitsOptions::default()
            },
            &hep_combine::quiet,
        )
        .expect("ref blind limits");
        let exp_got = p1.expected_limits.expect("blind expected_limits");
        for (&got_q, &ref_q) in exp_got.iter().zip(&lim_ref.expected) {
            assert_close("blind exp_lim", got_q, ref_q, 1e-6, 1e-6);
        }
        let z_ref = stats::significance_with(
            &pt_model,
            &SignificanceOptions {
                expected: true,
                ..SignificanceOptions::default()
            },
            &hep_combine::quiet,
        )
        .expect("ref blind sig");
        assert_close(
            "blind Z_pre",
            p1.expected_significance_prefit.expect("z_pre"),
            z_ref.significance,
            1e-6,
            1e-6,
        );
    }

    // 4b. Zero-signal point mixed with valid points: no panic, no NaN, valid JSON
    let mut mixed_points = vec![base_points[0].clone()];
    mixed_points.push(SignalPointSpec::from_rates("zero_sig", vec![0.0; n_sig]));
    mixed_points.push(base_points[1].clone());

    let mixed_res =
        run_signal_grid(&base_model, &mixed_points, &SignalGridOptions::default()).expect("mixed grid");
    assert_eq!(mixed_res.n_points, 3);
    assert!(mixed_res.points[0].converged);
    assert!(mixed_res.points[2].converged);

    let zero_pt = &mixed_res.points[1];
    assert_eq!(zero_pt.label, "zero_sig");
    assert_eq!(zero_pt.observed_limit, None);
    assert_eq!(zero_pt.expected_limits, None);
    assert_eq!(zero_pt.r_hat, None);
    assert_eq!(zero_pt.r_err, None);
    assert_eq!(zero_pt.observed_significance, Some(0.0));
    assert_eq!(zero_pt.expected_significance_prefit, Some(0.0));
    assert_eq!(zero_pt.expected_significance_postfit, Some(0.0));
    assert!(!zero_pt.converged);
    assert!(zero_pt.diagnostic.is_some());

    // JSON round-trip contains zero NaN / null issues
    let json_val = mixed_res.to_json();
    let json_text = serde_json::to_string_pretty(&json_val).expect("serialize JSON");
    assert!(!json_text.contains("NaN") && !json_text.contains("Infinity"));
    let decoded: SignalGridResult = serde_json::from_str(&json_text).expect("deserialize JSON");
    assert_eq!(decoded.n_points, 3);
    assert_eq!(decoded.points[1].observed_limit, None);

    // 4c. Empty grid succeeds cleanly
    let empty_res = run_signal_grid(&base_model, &[], &SignalGridOptions::default()).expect("empty grid");
    assert_eq!(empty_res.n_points, 0);
    assert_eq!(empty_res.shared_bg_fits, 0);
    assert!(empty_res.points.is_empty());

    // 4d. Validation errors return clean typed `EngineError::InvalidArgument`
    let bad_len = vec![SignalPointSpec::from_rates("bad_len", vec![1.0; n_sig + 2])];
    let err_len = run_signal_grid_typed(&base_model, &bad_len, &SignalGridOptions::default())
        .expect_err("mismatched signal_rates length must fail");
    assert!(matches!(err_len, EngineError::InvalidArgument { .. }));

    let bad_neg = vec![SignalPointSpec::from_rates("bad_neg", vec![-1.0; n_sig])];
    assert!(matches!(
        run_signal_grid_typed(&base_model, &bad_neg, &SignalGridOptions::default()),
        Err(EngineError::InvalidArgument { .. })
    ));

    let bad_nan = vec![SignalPointSpec::from_rates("bad_nan", vec![f64::NAN; n_sig])];
    assert!(matches!(
        run_signal_grid_typed(&base_model, &bad_nan, &SignalGridOptions::default()),
        Err(EngineError::InvalidArgument { .. })
    ));

    let mut bad_map = BTreeMap::new();
    bad_map.insert("nonexistent_bin/sig".to_string(), 5.0);
    let bad_key = vec![SignalPointSpec::from_map("bad_key", bad_map)];
    assert!(matches!(
        run_signal_grid_typed(&base_model, &bad_key, &SignalGridOptions::default()),
        Err(EngineError::InvalidArgument { .. })
    ));

    let bad_err_len = vec![base_points[0].clone().with_rel_errs(vec![0.1])];
    assert!(matches!(
        run_signal_grid_typed(&base_model, &bad_err_len, &SignalGridOptions::default()),
        Err(EngineError::InvalidArgument { .. })
    ));

    let bad_lnn = vec![base_points[0]
        .clone()
        .with_lnn_override("unknown_syst", vec![Some((0.9, 1.1)); n_sig])];
    assert!(matches!(
        run_signal_grid_typed(&base_model, &bad_lnn, &SignalGridOptions::default()),
        Err(EngineError::InvalidArgument { .. })
    ));

    // 4e. SharedBackgroundCache reusable across multiple batches
    let cache = SharedBackgroundCache::build(&base_model, &SignalGridOptions::default())
        .expect("build shared cache");
    assert_eq!(cache.shared_bg_fits(), 1);
    assert!(cache.is_bg_invariant());
    assert!(cache.theta_b_obs().is_some());
    assert!(cache.nll_b_obs().is_some_and(f64::is_finite));
    assert!(cache.metric_b_obs().is_some());

    // 4f. JSON loader supports both bare list and {"points": [...]} wrapper
    let arr_json = serde_json::to_string_pretty(&base_points).expect("serialize specs");
    let parsed_arr = parse_signal_grid_json(&arr_json).expect("parse array json");
    assert_eq!(parsed_arr, base_points);

    let wrapper_json = format!(r#"{{"points": {arr_json}}}"#);
    let parsed_wrap = parse_signal_grid_json(&wrapper_json).expect("parse wrapper json");
    assert_eq!(parsed_wrap, base_points);
}

// ============================================================================
// 5. Rust API (`api::signal_grid`) & Native CLI (`hep-combine signal-grid`)
// ============================================================================

#[test]
fn api_and_cli_signal_grid_round_trip() {
    let dir = scratch_dir("api_cli");
    let (card_text, _model_with_bb) = build_realistic_card_and_model(2, 3, 5, 1);
    let card_path = dir.join("base_card.txt");
    std::fs::write(&card_path, &card_text).expect("write base card");

    let bm = BinnedModel::from_datacard(&card_path, "125").expect("load BinnedModel");
    let n_sig = signal_cell_indices(bm.inner()).len();
    let points = build_signal_points(bm.inner(), 5, true);

    // 5a. `api::signal_grid` success + provenance
    let api_res =
        api::signal_grid(&bm, &points, &SignalGridOptions::default()).expect("api::signal_grid");
    assert_eq!(api_res.n_points, 5);
    assert_eq!(api_res.shared_bg_fits, 1);
    let prov = api_res.provenance.as_ref().expect("provenance stamped");
    assert_eq!(prov.command, "signal_grid");

    // 5b. `api::signal_grid` returns `CombineError::Schema` on mismatched signal cell count
    let bad_pts = vec![SignalPointSpec::from_rates("bad", vec![1.0; n_sig + 1])];
    let api_err = api::signal_grid(&bm, &bad_pts, &SignalGridOptions::default())
        .expect_err("mismatched rates must fail in api::signal_grid");
    assert!(
        matches!(api_err, CombineError::Schema(_)),
        "expected CombineError::Schema, got {api_err:?}"
    );

    // 5c. Write grid JSON to disk & verify `load_signal_grid_json`
    let grid_path = dir.join("grid.json");
    let grid_json = serde_json::to_string_pretty(&serde_json::json!({ "points": points }))
        .expect("serialize grid json");
    std::fs::write(&grid_path, &grid_json).expect("write grid.json");
    let loaded = load_signal_grid_json(&grid_path).expect("load_signal_grid_json");
    assert_eq!(loaded.len(), 5);

    // 5d. Run native CLI: `hep-combine signal-grid <card> --grid <grid.json> --out <results.json> --mass 125`
    let bin = env!("CARGO_BIN_EXE_hep-combine");
    let out_path = dir.join("results.json");
    let output = Command::new(bin)
        .args([
            "signal-grid",
            card_path.to_str().expect("utf8"),
            "--grid",
            grid_path.to_str().expect("utf8"),
            "--out",
            out_path.to_str().expect("utf8"),
            "--mass",
            "125",
        ])
        .output()
        .expect("spawn hep-combine signal-grid");
    assert!(
        output.status.success(),
        "CLI signal-grid failed:\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );

    let out_text = std::fs::read_to_string(&out_path).expect("read results.json");
    let cli_res: SignalGridResult =
        serde_json::from_str(&out_text).expect("parse CLI results.json");
    assert_eq!(cli_res.n_points, 5);
    assert_eq!(cli_res.shared_bg_fits, 1);
    assert!(cli_res.provenance.is_some());

    for (a, c) in api_res.points.iter().zip(&cli_res.points) {
        assert_eq!(a.label, c.label);
        assert_close(
            "cli vs api obs_lim",
            c.observed_limit.expect("cli obs"),
            a.observed_limit.expect("api obs"),
            1e-9,
            1e-9,
        );
        let ae = a.expected_limits.expect("api exp");
        let ce = c.expected_limits.expect("cli exp");
        for q in 0..5 {
            assert_close("cli vs api exp", ce[q], ae[q], 1e-9, 1e-9);
        }
        assert_close(
            "cli vs api Z_obs",
            c.observed_significance.expect("cli z"),
            a.observed_significance.expect("api z"),
            1e-9,
            1e-9,
        );
    }

    // 5e. CLI blind + --no-significance + --r-min / --r-max
    let blind_out_path = dir.join("blind_results.json");
    let blind_out = Command::new(bin)
        .args([
            "signal-grid",
            card_path.to_str().expect("utf8"),
            "--grid",
            grid_path.to_str().expect("utf8"),
            "--out",
            blind_out_path.to_str().expect("utf8"),
            "--blind",
            "--no-significance",
            "--r-min",
            "0",
            "--r-max",
            "50",
        ])
        .output()
        .expect("spawn hep-combine signal-grid --blind");
    assert!(
        blind_out.status.success(),
        "CLI signal-grid --blind failed:\nstderr: {}",
        String::from_utf8_lossy(&blind_out.stderr)
    );
    let blind_res: SignalGridResult = serde_json::from_str(
        &std::fs::read_to_string(&blind_out_path).expect("read blind_results.json"),
    )
    .expect("parse blind_results.json");
    assert_eq!(blind_res.shared_bg_fits, 0);
    for pt in &blind_res.points {
        assert_eq!(pt.observed_limit, None);
        assert_eq!(pt.observed_significance, None);
        assert_eq!(pt.expected_significance_prefit, None);
        assert_eq!(pt.expected_significance_postfit, None);
        assert!(pt.expected_limits.is_some());
    }

    // 5f. Verify `fit::fit` baseline sanity on one overlaid point (no warnings/panics)
    let pt0 = apply_signal_point(bm.inner(), &points[0]).expect("apply pt0");
    let f0 = fit::fit(&pt0, &[], None, &hep_combine::quiet).expect("fit pt0");
    assert!(f0.converged);

    let _ = std::fs::remove_dir_all(&dir);
}
