//! Wave 4 (`v1.0.0`) Stage 4B Independent Cross-Module Verification & Live Combine Oracle Suite.
//!
//! Independently audits all 11 Wave 4 `src/` modules (`krylov`, `global_impacts`, `hs3`,
//! `simplified`, `morph`, `bayesian`, `gof_extra`, `ccc`, `exotic_pdfs`, `html_viewer`,
//! `cards/tools`) plus `bindings/python/` end-to-end against embedded live CMS Combine v10.3.1
//! (`cascades-combine`) oracle outputs and exact analytical cross-checks.

use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;

use hep_combine::bayesian::{
    bayesian_simple, bayesian_toy_mc, markov_chain_mc, BayesianOptions, IntervalKind, McmcOptions,
    PriorKind, ProposalKind,
};
use hep_combine::cards::tools::{
    apply_rebin_map, auto_rebin_histogram, card_to_csv, card_to_records_json, prune_uncertainties,
    AutoRebinOptions, MergeDirection, PruneOptions,
};
use hep_combine::ccc::{channel_compatibility_check, CccOptions};
use hep_combine::datacard::{parse, AutoMcStats, Datacard, Effect, LogNormal, ShapesLine};
use hep_combine::exotic_pdfs::{
    attach_linear_yield_scaling, evaluate_with_exotics, fit_with_exotics, linear_yield_scale,
    ExoticConstraint, SemanticRtdConfig,
};
use hep_combine::fit::{fit, FitResult, Rng};
use hep_combine::formula;
use hep_combine::global_impacts::{
    global_observable_impacts_from_fit, global_observable_impacts_from_krylov,
    propagate_all_masked_channels, propagate_masked_observables_from_fit, DerivedObservableSpec,
    ObservableArg,
};
use hep_combine::gof_extra::{
    ad_statistic, ks_statistic, run_gof_extra, GofAlgorithm, GofExtraOptions,
};
use hep_combine::hs3::{
    apply_pyhf_patch, apply_pyhf_patchset, export_model_to_hs3_json, import_model_from_hs3_json,
    import_pyhf_json,
};
use hep_combine::html_viewer::{
    render_analysis_report_html, render_covariance_viewer_html, render_datacard_viewer_html,
    HtmlAnalysisReport, HtmlScanSeries, HtmlSvgPlot,
};
use hep_combine::impacts::impacts;
use hep_combine::krylov::{fit_krylov, poi_covariance_matrix_free, KrylovOptions};
use hep_combine::model::{McErrors, Model, YieldScale};
use hep_combine::morph::{
    horizontal_morph_grid, moment_morph_1d, Extrapolation, MomentMorphMode, RbfKernel, Spline1D,
    Spline1DKind, SplineND, SplineNDOptions,
};
use hep_combine::pulls::{PullDef, PullTable};
use hep_combine::simplified::{
    extract_simplified_likelihood_prefit, CompositeSlLikelihood, SimplifiedLikelihood,
};
use hep_combine::stats::{limits, significance};
use hep_combine::toys::ToyMode;
use hep_combine::{load, quiet};
use hep_root::write::{Axis, Directory, Histogram, HistogramClass, Options as WriteOptions};
use nalgebra::{DMatrix, DVector};
use serde_json::Value;

static SCRATCH_ID: AtomicUsize = AtomicUsize::new(0);

fn scratch_dir(tag: &str) -> PathBuf {
    let id = SCRATCH_ID.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!(
        "hep_combine_w4_oracle_{tag}_{}_{id}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("create oracle scratch directory");
    dir
}

fn make_th1d(name: &str, edges: &[f64], vals: &[f64], errs: &[f64]) -> Histogram {
    let vars: Vec<f64> = errs.iter().map(|e| e * e).collect();
    Histogram::new(
        HistogramClass::TH1D,
        name,
        name,
        Axis::Variable(edges.to_vec()),
    )
    .with_values(vals)
    .with_variances(&vars)
}

fn empty_datacard(path: &str) -> Datacard {
    Datacard {
        path: path.to_string(),
        bins: Vec::new(),
        observation: Vec::new(),
        cells: Vec::new(),
        rates: Vec::new(),
        signals: HashSet::new(),
        shapes: Vec::new(),
        lognormals: Vec::new(),
        rate_params: Vec::new(),
        params: Vec::new(),
        auto_mc_stats: Vec::new(),
        gammas: Vec::new(),
        shape_systs: Vec::new(),
        formulas: Vec::new(),
        ext_args: Vec::new(),
        constants: Vec::new(),
        groups: Vec::new(),
        systematics: Vec::new(),
        first_kinds: Vec::new(),
        constrs: Vec::new(),
        discretes: Vec::new(),
        nuisance_edits: Vec::new(),
        frozen_nuisances: Vec::new(),
        shape_rename_map: HashMap::new(),
        param_rename_map: HashMap::new(),
        flipped_shapes: HashSet::new(),
        shape_opt_asym: HashMap::new(),
        process_ids: Vec::new(),
        flat_params: Vec::new(),
        nofloat: HashSet::new(),
        edits_applied: false,
    }
}

/// Exact central finite-difference Jacobian of a vector function `g`.
fn fd_jacobian(g: &dyn Fn(&[f64]) -> Vec<f64>, x: &[f64], h: f64) -> DMatrix<f64> {
    let g0 = g(x);
    let m = g0.len();
    let n = x.len();
    let mut jac = DMatrix::zeros(m, n);
    let mut xp = x.to_vec();
    for j in 0..n {
        xp[j] = x[j] + h;
        let gp = g(&xp);
        xp[j] = x[j] - h;
        let gm = g(&xp);
        xp[j] = x[j];
        for i in 0..m {
            jac[(i, j)] = (gp[i] - gm[i]) / (2.0 * h);
        }
    }
    jac
}

// ============================================================================
// Suite 1: Mega-Scale 1,200-Bin x 600-NP Krylov + Global Impacts + Masked SR
// ============================================================================

fn build_megascale_1200x600_model() -> (Model, Vec<String>) {
    let n_bins = 1200usize;
    let n_nuis = 600usize;

    let mut card = empty_datacard("oracle_megascale_1200x600.txt");
    card.signals.insert("sig".to_string());

    let mut mc_errors: McErrors = Vec::with_capacity(2 * n_bins);
    for b in 0..n_bins {
        let bname = format!("sr_bin_{b:04}");
        let phase = (b as f64) * 0.037;
        let sig_rate = 1.8 + 1.2 * (0.5 + 0.5 * phase.sin());
        let bkg_rate = 14.0 + 10.0 * (0.5 + 0.5 * (phase * 1.3).cos());
        // Deterministic non-trivial data around r ~ 1.15 with bin-to-bin modulation
        let obs = (1.15 * sig_rate + bkg_rate * (1.0 + 0.03 * (phase * 2.1).sin()))
            .round()
            .max(1.0);
        card.bins.push(bname.clone());
        card.observation.push(obs);

        card.cells.push((bname.clone(), "sig".to_string()));
        card.rates.push(sig_rate);
        card.process_ids.push(0);
        mc_errors.push((sig_rate, 0.04 * sig_rate));

        card.cells.push((bname.clone(), "bkg".to_string()));
        card.rates.push(bkg_rate);
        card.process_ids.push(1);
        mc_errors.push((bkg_rate, 0.06 * bkg_rate));
    }

    let mut theory_members = Vec::with_capacity(n_nuis / 2);
    let mut exp_members = Vec::with_capacity(n_nuis / 2);

    for k in 0..n_nuis {
        let is_theory = k < n_nuis / 2;
        let name = if is_theory {
            format!("theo_np_{k:03}")
        } else {
            format!("exp_np_{:03}", k - n_nuis / 2)
        };
        if is_theory {
            theory_members.push(name.clone());
        } else {
            exp_members.push(name.clone());
        }

        let mut effects = Vec::new();
        if k == 0 {
            // Global theory normalization across every 4th signal cell
            for b in (0..n_bins).step_by(4) {
                effects.push(Effect {
                    cell: 2 * b,
                    kappa_down: 0.96,
                    kappa_up: 1.05,
                });
            }
        } else if k == n_nuis / 2 {
            // Global experimental luminosity across every 4th bin (sig + bkg)
            for b in (0..n_bins).step_by(4) {
                effects.push(Effect {
                    cell: 2 * b,
                    kappa_down: 1.0 / 1.025,
                    kappa_up: 1.025,
                });
                effects.push(Effect {
                    cell: 2 * b + 1,
                    kappa_down: 1.0 / 1.025,
                    kappa_up: 1.025,
                });
            }
        } else {
            // Localized overlapping support of 6 bins per nuisance (mix of asym & sym lnN)
            let start = (k * 2) % n_bins;
            for offset in 0..6 {
                let b = (start + offset) % n_bins;
                let cell = if is_theory { 2 * b } else { 2 * b + 1 };
                let (kd, ku) = if k % 3 == 0 {
                    // Asymmetric lnN
                    (0.955, 1.062)
                } else {
                    let s = 1.03 + 0.005 * ((k % 5) as f64);
                    (1.0 / s, s)
                };
                effects.push(Effect {
                    cell,
                    kappa_down: kd,
                    kappa_up: ku,
                });
            }
        }
        effects.sort_by_key(|e| e.cell);
        card.systematics.push(name.clone());
        card.first_kinds.push("lnN".to_string());
        card.lognormals.push(LogNormal {
            name,
            effects,
            flat: false,
        });
    }

    card.groups
        .push(("theory".to_string(), theory_members.clone()));
    card.groups.push(("exp".to_string(), exp_members.clone()));
    card.shapes.push(ShapesLine {
        process: "*".to_string(),
        channel: "*".to_string(),
        file: "mc_templates.root".to_string(),
        histogram: "$CHANNEL/$PROCESS".to_string(),
        systematic: None,
    });
    card.auto_mc_stats.push(AutoMcStats {
        channel: "*".to_string(),
        threshold: 0.0,
        include_signal: true,
        hist_mode: 1,
    });

    let model = Model::new(&card, Some(&mc_errors)).expect("build 1200x600 BB-lite model");
    (model, theory_members)
}

#[test]
#[ignore = "wall-clock benchmark; run with --ignored"]
fn oracle_w4_o1_megascale_krylov_wall_clock_budget() {
    let (model, _) = build_megascale_1200x600_model();
    let t0 = Instant::now();
    let kopts = KrylovOptions::default();
    let kfit = fit_krylov(&model, &[], None, &kopts, &quiet).expect("fit_krylov 1200x600");
    let elapsed = t0.elapsed().as_secs_f64();
    assert!(
        kfit.converged,
        "1200x600 fit_krylov did not converge: {}",
        kfit.message
    );
    assert!(
        kfit.seconds < 2.5 && elapsed < 2.5,
        "1200x600 fit_krylov too slow: fit={:.3}s, wall={:.3}s",
        kfit.seconds,
        elapsed
    );
}

#[test]
fn oracle_w4_o1_megascale_krylov_global_impacts_and_masked_sr() {
    // ------------------------------------------------------------------------
    // Part A: 1,200-bin x 600-nuisance autoMCStats BB-lite model with groups
    // ------------------------------------------------------------------------
    let (model, theory_members) = build_megascale_1200x600_model();
    assert_eq!(model.bins.len(), 1200);
    assert_eq!(model.n_lnn, 600);
    assert_eq!(model.bb.iter().filter(|&&b| b).count(), 1200);

    let t0 = Instant::now();
    let kopts = KrylovOptions::default();
    let kfit = fit_krylov(&model, &[], None, &kopts, &quiet).expect("fit_krylov 1200x600");
    let elapsed = t0.elapsed().as_secs_f64();

    assert!(
        kfit.converged,
        "1200x600 fit_krylov did not converge: {}",
        kfit.message
    );
    // Wall-clock budget (< 2.5s) is verified in `oracle_w4_o1_megascale_krylov_wall_clock_budget`
    // (`#[ignore]`) so loaded CI runners do not flake; functional/numerical checks stay active here.
    assert!(
        kfit.edm < 1e-6,
        "1200x600 fit_krylov EDM {:.3e} >= 1e-6",
        kfit.edm
    );
    assert!(
        kfit.grad_norm < 1e-2,
        "1200x600 fit_krylov grad_norm {:.3e} too large",
        kfit.grad_norm
    );

    let r_hat = kfit.value("r").expect("r value");
    assert!((r_hat - 1.15).abs() < 0.15, "unexpected r_hat = {r_hat:.4}");
    let sigma_r_fit = kfit.poi_error("r").expect("r poi error");

    let poi_idx = model.primary_poi();
    let poi_cov = poi_covariance_matrix_free(&model, &kfit.point, &[], &[poi_idx], 1e-11)
        .expect("poi_covariance_matrix_free");
    let sigma_r_pcg = poi_cov[(0, 0)].sqrt();
    assert!(
        (sigma_r_pcg - sigma_r_fit).abs() < 1e-8,
        "poi_covariance_matrix_free ({sigma_r_pcg:.10}) vs fit_krylov ({sigma_r_fit:.10})"
    );

    let gimp = global_observable_impacts_from_krylov(&model, &kfit, "r")
        .expect("global_observable_impacts_from_krylov");
    assert_eq!(gimp.nuisances.len(), 600);
    assert_eq!(gimp.bb_impacts.len(), 1200);
    assert!(
        (gimp.poi_error - sigma_r_pcg).abs() < 1e-8,
        "global impacts poi_error mismatch: {} vs {}",
        gimp.poi_error,
        sigma_r_pcg
    );

    let sum_nuis2: f64 = gimp.nuisances.iter().map(|e| e.impact * e.impact).sum();
    let sum_bb2: f64 = gimp.bb_impacts.iter().map(|e| e.impact * e.impact).sum();
    let sum_fc2: f64 = gimp
        .formula_constraints
        .iter()
        .map(|e| e.impact * e.impact)
        .sum();
    let sigma_r2 = gimp.poi_error * gimp.poi_error;
    let stat2 = gimp.data_stat * gimp.data_stat;
    let closure_diff = ((stat2 + sum_nuis2 + sum_bb2 + sum_fc2) - sigma_r2).abs();
    println!(
        "[W4-O1] 1200x600 BB-lite fit_krylov: {:.3}s (wall {:.3}s), outer={}, hvps={}, edm={:.2e}, r={:.5}+/-{:.5}, closure={:.2e}",
        kfit.seconds, elapsed, kfit.outer_iters, kfit.total_hvps, kfit.edm, r_hat, gimp.poi_error, closure_diff
    );
    assert!(
        closure_diff < 1e-8 && gimp.closure_residual < 1e-8,
        "exact quadrature closure violated: diff={closure_diff:.3e}, reported={:.3e}",
        gimp.closure_residual
    );

    // Exact additive group closure: theory^2 + exp^2 == total_nuisance_syst^2
    let g_theory = gimp.group_impact("theory").expect("theory group");
    let g_exp = gimp.group_impact("exp").expect("exp group");
    let g_bb = gimp.group_impact("autoMCStats").expect("autoMCStats group");
    let g_stat = gimp.group_impact("data_stat").expect("data_stat group");
    assert!(
        ((g_theory * g_theory + g_exp * g_exp) - sum_nuis2).abs() < 1e-12,
        "group quadrature mismatch"
    );
    assert!((g_bb * g_bb - sum_bb2).abs() < 1e-12);
    assert!((g_stat - gimp.data_stat).abs() < 1e-12);

    let sample_members: Vec<&str> = theory_members
        .iter()
        .take(5)
        .map(String::as_str)
        .chain(std::iter::once(gimp.bb_impacts[0].name.as_str()))
        .collect();
    let expected_custom: f64 = gimp
        .nuisances
        .iter()
        .chain(&gimp.bb_impacts)
        .filter(|e| sample_members.contains(&e.name.as_str()))
        .map(|e| e.impact * e.impact)
        .sum::<f64>()
        .sqrt();
    assert!((gimp.custom_group_impact(&sample_members) - expected_custom).abs() < 1e-13);

    // ------------------------------------------------------------------------
    // Part B: 2-channel CR + SR model with mask_SR=1 (blinding + Schur exactness)
    // ------------------------------------------------------------------------
    let cr_sr_card_with_obs = |sr_obs: f64| -> (Model, FitResult) {
        let text = format!(
            r#"
imax 2
jmax 1
kmax *
---------------
shapes * * cr_sr_mc.root $CHANNEL/$PROCESS
---------------
bin          cr      sr
observation  135     {sr_obs}
---------------
bin          cr      sr      sr
process      bkg     sig     bkg
process      1       0       1
rate         120.0   12.0    30.0
---------------
lumi      lnN -      1.04    -
bkg_syst  lnN 0.92/1.10  -   0.90/1.12
tf_bkg    rateParam * bkg 1.0 [0.1,5.0]
* autoMCStats 0 1 1
"#
        );
        let c = parse("cr_sr.txt", &text).expect("parse CR+SR card");
        let mc: McErrors = vec![
            (120.0, 9.6), // 8% MC err on CR bkg
            (12.0, 0.8),  // SR sig MC err
            (30.0, 3.0),  // 10% MC err on SR bkg
        ];
        let mut m = Model::new(&c, Some(&mc)).expect("build CR+SR model");
        m.channel_mask[1] = true; // mask_SR = 1
        let f = fit(&m, &[("r".to_string(), 1.0)], None, &quiet).expect("CR-only fit");
        assert!(f.converged, "CR-only fit must converge: {}", f.message);
        (m, f)
    };

    let (m_zero, f_zero) = cr_sr_card_with_obs(0.0);
    let (m_huge, f_huge) = cr_sr_card_with_obs(999_999.0);
    assert!(
        m_zero.bb[0] && m_zero.bb[1] && m_huge.bb[0] && m_huge.bb[1],
        "both CR and SR bins must have active autoMCStats BB-lite"
    );

    let purity_expr = formula::parse("@0 / (@0 + @1)").expect("parse purity expr");
    let specs = vec![
        DerivedObservableSpec::channel_background("sr_bkg", "sr"),
        DerivedObservableSpec::channel_signal("sr_sig", "sr"),
        DerivedObservableSpec::channel_total("sr_tot", "sr"),
        DerivedObservableSpec::channel_background("cr_bkg", "cr"),
        DerivedObservableSpec::ratio(
            "sr_to_cr_bkg",
            DerivedObservableSpec::channel_background("num", "sr"),
            DerivedObservableSpec::channel_background("den", "cr"),
        ),
        DerivedObservableSpec::expr(
            "sr_sig_purity",
            purity_expr,
            vec![
                ObservableArg::Observable(Box::new(DerivedObservableSpec::channel_signal(
                    "s", "sr",
                ))),
                ObservableArg::Observable(Box::new(DerivedObservableSpec::channel_background(
                    "b", "sr",
                ))),
            ],
        ),
    ];

    let prop_zero =
        propagate_masked_observables_from_fit(&m_zero, &f_zero, &specs).expect("prop zero");
    let prop_huge =
        propagate_masked_observables_from_fit(&m_huge, &f_huge, &specs).expect("prop huge");

    // Bit-identical blinding invariance across n_obs[SR] = 0 vs 999999!
    assert_eq!(prop_zero.observables.len(), prop_huge.observables.len());
    for (oz, oh) in prop_zero.observables.iter().zip(&prop_huge.observables) {
        assert_eq!(oz.name, oh.name);
        assert_eq!(
            oz.value.to_bits(),
            oh.value.to_bits(),
            "blind leakage in value of '{}': {} vs {}",
            oz.name,
            oz.value,
            oh.value
        );
        assert_eq!(
            oz.error.to_bits(),
            oh.error.to_bits(),
            "blind leakage in error of '{}': {} vs {}",
            oz.name,
            oz.error,
            oh.error
        );
        assert_eq!(oz.param_error.to_bits(), oh.param_error.to_bits());
        assert_eq!(oz.mc_stat_error.to_bits(), oh.mc_stat_error.to_bits());
    }
    for r in 0..specs.len() {
        for c in 0..specs.len() {
            assert_eq!(
                prop_zero.covariance[(r, c)].to_bits(),
                prop_huge.covariance[(r, c)].to_bits(),
                "blind leakage in covariance ({r},{c})"
            );
            assert_eq!(
                prop_zero.correlation[(r, c)].to_bits(),
                prop_huge.correlation[(r, c)].to_bits(),
                "blind leakage in correlation ({r},{c})"
            );
        }
    }
    assert!(prop_zero.get("sr_bkg").expect("sr_bkg").from_masked_channel);
    assert!(!prop_zero.get("cr_bkg").expect("cr_bkg").from_masked_channel);

    // Independent exact augmented BB-lite Schur covariance check over (theta_free, x_cr, x_sr)
    let free_indices: Vec<usize> = (0..m_zero.names.len())
        .filter(|&k| f_zero.names.contains(&m_zero.names[k]))
        .collect();
    let nf = free_indices.len();
    let coeffs_hat = m_zero.cell_coeffs(&f_zero.point);
    let nu_b_hat = m_zero.sum_by_bin(m_zero.cell_yields(&f_zero.point).into_iter());
    let (x_bb_hat, _) = m_zero.bb_profile(&coeffs_hat, &nu_b_hat);
    // In masked SR bin (bin 1), x_sr is strictly unpulled (0.0)
    assert_eq!(x_bb_hat[1], 0.0);

    let mut aug_hat = Vec::with_capacity(nf + 2);
    for &k in &free_indices {
        aug_hat.push(f_zero.point[k]);
    }
    aug_hat.push(x_bb_hat[0]); // x_cr
    aug_hat.push(x_bb_hat[1]); // x_sr = 0.0

    let aug_grad = |z: &[f64]| -> Vec<f64> {
        let mut p = f_zero.point.clone();
        for (i, &k) in free_indices.iter().enumerate() {
            p[k] = z[i];
        }
        let x_cr = z[nf];
        let x_sr = z[nf + 1];
        let mut m_fixed_bb = m_zero.clone();
        m_fixed_bb.bb_frozen[0] = Some(x_cr);
        m_fixed_bb.bb_frozen[1] = Some(x_sr);
        let (_, g_p) = m_fixed_bb.nll_and_grad(&p);
        let nu = m_zero.bin_yields(&p, true);
        let t = m_zero.mc_error(&m_zero.cell_coeffs(&p));
        let mu_cr = nu[0] + t[0] * x_cr;
        let g_x_cr = (1.0 - m_zero.n_obs[0] / mu_cr) * t[0] + x_cr;
        let g_x_sr = x_sr;
        let mut out = Vec::with_capacity(nf + 2);
        for &k in &free_indices {
            out.push(g_p[k]);
        }
        out.push(g_x_cr);
        out.push(g_x_sr);
        out
    };

    let aug_obs = |z: &[f64]| -> Vec<f64> {
        let mut p = f_zero.point.clone();
        for (i, &k) in free_indices.iter().enumerate() {
            p[k] = z[i];
        }
        let x_bb = [z[nf], z[nf + 1]];
        let cell_y = m_zero.cell_yields(&p);
        let coeffs = m_zero.cell_coeffs(&p);
        let t = m_zero.mc_error(&coeffs);
        // Bin 0 = cr (cell 0: bkg), Bin 1 = sr (cell 1: sig, cell 2: bkg)
        let cr_bkg = cell_y[0] + t[0] * x_bb[0];
        let share_sr_sig = (m_zero.rel_err[1] * coeffs[1] / t[1]).powi(2);
        let share_sr_bkg = (m_zero.rel_err[2] * coeffs[2] / t[1]).powi(2);
        let sr_sig = cell_y[1] + share_sr_sig * t[1] * x_bb[1];
        let sr_bkg = cell_y[2] + share_sr_bkg * t[1] * x_bb[1];
        let sr_tot = sr_sig + sr_bkg;
        let sr_to_cr = sr_bkg / cr_bkg;
        let purity = sr_sig / (sr_sig + sr_bkg);
        vec![sr_bkg, sr_sig, sr_tot, cr_bkg, sr_to_cr, purity]
    };

    let h_aug_raw = fd_jacobian(&aug_grad, &aug_hat, 1e-6);
    let h_aug = (&h_aug_raw + h_aug_raw.transpose()) * 0.5;
    let cov_aug = h_aug
        .try_inverse()
        .expect("invert augmented CR+SR BB-lite Hessian");
    let j_aug = fd_jacobian(&aug_obs, &aug_hat, 1e-6);
    let expected_cov = &j_aug * &cov_aug * j_aug.transpose();
    let expected_vals = aug_obs(&aug_hat);

    for i in 0..specs.len() {
        assert!(
            (prop_zero.observables[i].value - expected_vals[i]).abs() < 1e-10,
            "observable '{}' value mismatch: {} vs {}",
            specs[i].name(),
            prop_zero.observables[i].value,
            expected_vals[i]
        );
        for j in 0..specs.len() {
            let diff = (prop_zero.covariance[(i, j)] - expected_cov[(i, j)]).abs();
            let scale = expected_cov[(i, j)].abs().max(1.0);
            assert!(
                diff < 1e-7 * scale,
                "augmented Schur covariance mismatch at ({i},{j}): got {:.10}, exact {:.10}, diff={diff:.3e}",
                prop_zero.covariance[(i, j)],
                expected_cov[(i, j)]
            );
        }
    }

    // Verify propagate_all_masked_channels discovers SR and agrees
    let all_masked =
        propagate_all_masked_channels(&m_zero, &f_zero.point, &[m_zero.primary_poi()], None)
            .expect("propagate_all_masked_channels");
    let sr_bkg_auto = all_masked.get("sr/TotalBkg").expect("sr/TotalBkg");
    assert!((sr_bkg_auto.value - prop_zero.get("sr_bkg").expect("sr_bkg").value).abs() < 1e-10);
    assert!((sr_bkg_auto.error - prop_zero.get("sr_bkg").expect("sr_bkg").error).abs() < 1e-7);

    // Adversarial Part C: gmN + asymmetric param + formula constr + bound-clamped fit_krylov
    let mixed_card = parse(
        "mixed_constraints.txt",
        r#"
imax 2
jmax 1
kmax *
---------------
bin          b0    b1
observation  24    35
---------------
bin          b0    b0    b1    b1
process      sig   bkg   sig   bkg
process      0     1     0     1
rate         6.0   16.0  8.0   24.0
---------------
lumi      lnN   1.04  1.04  1.04  1.04
mc_gmn    gmN 40 -    0.4   -     0.6
sf_bkg    rateParam * bkg 1.0 [0.2,3.0]
sf_bkg    param 1.0 -0.10/+0.15
reg_c     constr (@0-1.0) sf_bkg 0.5
"#,
    )
    .expect("parse mixed_constraints");
    let mixed_model = Model::new(&mixed_card, None).expect("build mixed_model");
    let kf_mixed = fit_krylov(&mixed_model, &[], None, &KrylovOptions::default(), &quiet)
        .expect("fit_krylov mixed");
    assert!(kf_mixed.converged && kf_mixed.edm < 1e-6);
    let gi_mixed = global_observable_impacts_from_krylov(&mixed_model, &kf_mixed, "r")
        .expect("global impacts mixed");
    assert!(
        gi_mixed.closure_residual < 1e-8,
        "mixed (gmN + asym param + constr) closure residual {:.3e}",
        gi_mixed.closure_residual
    );
    assert!(!gi_mixed.formula_constraints.is_empty());

    // Bound-clamped edge case (n_obs < bkg pushes r to lower bound 0.0)
    let clamped_card = parse(
        "clamped.txt",
        r#"
imax 1
jmax 1
kmax 1
---------------
bin          b0
observation  5
---------------
bin          b0   b0
process      sig  bkg
process      0    1
rate         10   20
---------------
lumi  lnN 1.05 1.05
"#,
    )
    .expect("parse clamped");
    let clamped_model = Model::new(&clamped_card, None).expect("build clamped");
    let kf_clamped = fit_krylov(&clamped_model, &[], None, &KrylovOptions::default(), &quiet)
        .expect("fit_krylov clamped");
    assert!(kf_clamped.converged && kf_clamped.at_bound.contains(&"r".to_string()));
    assert!(kf_clamped.value("r").expect("r") <= 1e-9);
}

// ============================================================================
// Suite 2: HS3 v0.2 + pyhf + RFC-6902 + SLv1/SLv2 + CompositeSlLikelihood
// ============================================================================

#[test]
fn oracle_w4_o2_hs3_pyhf_slv1_slv2_and_composite_pipeline() {
    // ------------------------------------------------------------------------
    // Part A: Realistic multi-channel ROOT shapes card (asym lnN + shape +
    //         autoMCStats + rateParam) -> HS3 v0.2 round-trip -> fit_krylov +
    //         global_observable_impacts + SLv1/SLv2 extraction & closure
    // ------------------------------------------------------------------------
    let dir = scratch_dir("hs3_sl_pipe");
    let root_path = dir.join("shapes.root");
    let card_path = dir.join("card.txt");

    let edges_sr = [0.0, 1.0, 2.0, 3.0, 4.0];
    let edges_cr = [0.0, 1.0, 2.0];

    let mut ch_sr = Directory::new();
    ch_sr
        .add_histogram(make_th1d(
            "data_obs",
            &edges_sr,
            &[22.0, 46.0, 31.0, 15.0],
            &[4.69, 6.78, 5.57, 3.87],
        ))
        .expect("add sr obs");
    ch_sr
        .add_histogram(make_th1d(
            "sig",
            &edges_sr,
            &[4.0, 12.0, 8.0, 2.0],
            &[0.3, 0.6, 0.5, 0.2],
        ))
        .expect("add sr sig");
    ch_sr
        .add_histogram(make_th1d(
            "bkg",
            &edges_sr,
            &[19.0, 33.0, 24.0, 13.0],
            &[1.2, 1.8, 1.5, 1.0],
        ))
        .expect("add sr bkg");
    ch_sr
        .add_histogram(make_th1d(
            "bkg_jesUp",
            &edges_sr,
            &[17.5, 34.5, 26.0, 15.0],
            &[1.2, 1.8, 1.5, 1.0],
        ))
        .expect("add sr jesUp");
    ch_sr
        .add_histogram(make_th1d(
            "bkg_jesDown",
            &edges_sr,
            &[21.0, 31.0, 22.0, 11.2],
            &[1.2, 1.8, 1.5, 1.0],
        ))
        .expect("add sr jesDown");

    let mut ch_cr = Directory::new();
    ch_cr
        .add_histogram(make_th1d(
            "data_obs",
            &edges_cr,
            &[112.0, 88.0],
            &[10.58, 9.38],
        ))
        .expect("add cr obs");
    ch_cr
        .add_histogram(make_th1d("bkg", &edges_cr, &[105.0, 92.0], &[4.0, 3.6]))
        .expect("add cr bkg");
    ch_cr
        .add_histogram(make_th1d(
            "bkg_jesUp",
            &edges_cr,
            &[102.0, 96.0],
            &[4.0, 3.6],
        ))
        .expect("add cr jesUp");
    ch_cr
        .add_histogram(make_th1d(
            "bkg_jesDown",
            &edges_cr,
            &[108.5, 88.5],
            &[4.0, 3.6],
        ))
        .expect("add cr jesDown");

    let mut root_dir = Directory::new();
    root_dir.add_directory("sr", ch_sr).expect("add sr dir");
    root_dir.add_directory("cr", ch_cr).expect("add cr dir");
    root_dir
        .write_file(&root_path, &WriteOptions::default())
        .expect("write shapes.root");

    let card_text = r#"
imax 2
jmax 1
kmax *
shapes * * shapes.root $CHANNEL/$PROCESS $CHANNEL/$PROCESS_$SYSTEMATIC
bin          sr   cr
observation  -1   -1
bin          sr   sr   cr
process      sig  bkg  bkg
process      0    1    1
rate         -1   -1   -1
lumi         lnN   1.025  1.025  1.025
norm_asym    lnN   0.92/1.11  0.94/1.08  0.96/1.05
jes          shape -      1.0    1.0
sf_bkg       rateParam * bkg 1.0 [0.2,3.0]
sr autoMCStats 0 1 1
cr autoMCStats 0 1 1
"#;
    std::fs::write(&card_path, card_text).expect("write card.txt");

    let (_expanded_card, orig_model) =
        load(card_path.to_str().expect("utf8 path"), "125", &quiet).expect("load shapes card");
    assert_eq!(orig_model.bins.len(), 6);
    assert!(!orig_model.templates.is_empty());
    assert!(orig_model.bb.iter().all(|&b| b));

    let hs3_json =
        export_model_to_hs3_json(&orig_model, "cms_wave4_oracle").expect("export HS3 v0.2");
    let hs3_val: Value = serde_json::from_str(&hs3_json).expect("valid HS3 JSON");
    assert_eq!(hs3_val["metadata"]["hs3_version"], "0.2");

    let rt_model = import_model_from_hs3_json(&hs3_json).expect("import HS3 v0.2");
    assert_eq!(rt_model.bins.len(), orig_model.bins.len());
    assert_eq!(rt_model.names, orig_model.names);

    // < 1e-10 NLL and analytic gradient parity at non-trivial test points
    let mut probe = orig_model.initial.clone();
    for (k, v) in probe.iter_mut().enumerate() {
        *v = if k == orig_model.primary_poi() {
            1.35
        } else if orig_model.names[k] == "sf_bkg" {
            1.06
        } else {
            0.32 * if k % 2 == 0 { 1.0 } else { -1.0 }
        };
    }
    let (nll_orig, grad_orig) = orig_model.nll_and_grad(&probe);
    let (nll_rt, grad_rt) = rt_model.nll_and_grad(&probe);
    assert!(
        (nll_orig - nll_rt).abs() < 1e-10,
        "HS3 round-trip NLL diff: {:.3e}",
        (nll_orig - nll_rt).abs()
    );
    for (k, (&go, &gr)) in grad_orig.iter().zip(&grad_rt).enumerate() {
        assert!(
            (go - gr).abs() < 1e-10,
            "HS3 round-trip grad[{}] ('{}') diff: {:.3e}",
            k,
            orig_model.names[k],
            (go - gr).abs()
        );
    }

    // Cross-module pipeline on BOTH original and HS3-imported models:
    // fit_krylov + global_observable_impacts_from_krylov
    let kopts = KrylovOptions {
        tolerance: 1e-10,
        ..KrylovOptions::default()
    };
    let kf_orig = fit_krylov(&orig_model, &[], None, &kopts, &quiet).expect("fit_krylov orig");
    let kf_rt = fit_krylov(&rt_model, &[], None, &kopts, &quiet).expect("fit_krylov hs3");
    assert!(kf_orig.converged && kf_rt.converged);
    assert!((kf_orig.nll - kf_rt.nll).abs() < 1e-10);
    for (a, b) in kf_orig.point.iter().zip(&kf_rt.point) {
        assert!((a - b).abs() < 1e-9, "HS3 MLE mismatch: {a} vs {b}");
    }

    let gi_orig = global_observable_impacts_from_krylov(&orig_model, &kf_orig, "r")
        .expect("global impacts orig");
    let gi_rt =
        global_observable_impacts_from_krylov(&rt_model, &kf_rt, "r").expect("global impacts hs3");
    assert!(gi_orig.closure_residual < 1e-8 && gi_rt.closure_residual < 1e-8);
    assert!((gi_orig.poi_error - gi_rt.poi_error).abs() < 1e-9);
    assert!((gi_orig.data_stat - gi_rt.data_stat).abs() < 1e-9);
    assert!((gi_orig.total_nuisance_syst - gi_rt.total_nuisance_syst).abs() < 1e-9);
    assert!((gi_orig.total_bb_mc_stat - gi_rt.total_bb_mc_stat).abs() < 1e-9);

    // Simplified Likelihood extraction (SLv1 & SLv2) from HS3-imported model (pre-fit, EXT-22)
    let bonly_fit = fit(&rt_model, &[("r".to_string(), 0.0)], None, &quiet).expect("B-only fit");
    assert!(bonly_fit.converged);
    let sl = extract_simplified_likelihood_prefit(&rt_model, 4000, 2026)
        .expect("extract_simplified_likelihood_prefit");
    assert_eq!(sl.n_bins(), 6);
    assert!(sl.third_moments.is_some());

    let sl_json = sl.to_json().expect("SL to_json");
    let sl_rt = SimplifiedLikelihood::from_json(&sl_json).expect("SL from_json");
    assert_eq!(sl_rt.n_bins(), sl.n_bins());

    let slv1 = sl_rt.to_slv1().expect("SLv1");
    let slv2 = sl_rt.to_slv2().expect("SLv2");

    // Exact SLv2 moment closure (< 1e-12) against (background, covariance, third_moments)!
    let (m1_rep, m2_rep, m3_rep) = slv2.reproduced_moments();
    let m3_in = sl_rt.third_moments.as_ref().expect("third_moments");
    for i in 0..sl_rt.n_bins() {
        assert!(
            (m1_rep[i] - sl_rt.background[i]).abs() < 1e-12,
            "SLv2 m1 closure bin {i}: {} vs {}",
            m1_rep[i],
            sl_rt.background[i]
        );
        assert!(
            (m3_rep[i] - m3_in[i]).abs() < 1e-12 * m3_in[i].abs().max(1.0),
            "SLv2 m3 closure bin {i}: {} vs {}",
            m3_rep[i],
            m3_in[i]
        );
        for j in 0..sl_rt.n_bins() {
            assert!(
                (m2_rep[(i, j)] - sl_rt.covariance[(i, j)]).abs()
                    < 1e-12 * sl_rt.covariance[(i, j)].abs().max(1.0),
                "SLv2 m2 closure ({i},{j}): {} vs {}",
                m2_rep[(i, j)],
                sl_rt.covariance[(i, j)]
            );
        }
    }

    // Verify SLv1 & SLv2 fit / limits / significance run cleanly and agree closely
    let f_sl1 = slv1.fit(None).expect("SLv1 fit");
    let f_sl2 = slv2.fit(None).expect("SLv2 fit");
    assert!(f_sl1.converged && f_sl2.converged);
    let r_sl1 = f_sl1.point[slv1.n_nuisances()];
    let r_sl2 = f_sl2.point[slv2.n_nuisances()];
    assert!(
        (r_sl1 - r_sl2).abs() < 0.05,
        "SLv1 ({r_sl1:.4}) vs SLv2 ({r_sl2:.4}) unexpected divergence"
    );
    let lim_sl1 = slv1.limits(0.95, false, true).expect("SLv1 limits");
    let lim_sl2 = slv2.limits(0.95, false, true).expect("SLv2 limits");
    assert!(lim_sl1.observed.expect("obs") > 0.0 && lim_sl2.observed.expect("obs") > 0.0);
    let sig_sl2 = slv2.significance(false, 1.0).expect("SLv2 sig");
    assert!(sig_sl2.significance.is_finite() && sig_sl2.significance >= 0.0);

    // Adversarial rank-deficient covariance (rank 1 across 3 bins) for SLv1 & SLv2
    let v = DVector::from_vec(vec![2.0, 3.0, 1.5]);
    let rank1_cov = &v * v.transpose();
    let rank1_sl = SimplifiedLikelihood {
        bin_names: vec!["b0".into(), "b1".into(), "b2".into()],
        observed: vec![24.0, 36.0, 18.0],
        background: vec![20.0, 30.0, 15.0],
        covariance: rank1_cov,
        third_moments: Some(vec![1.6, 5.4, 0.675]),
        signal_nominal: vec![5.0, 7.0, 3.0],
    };
    let r1_sl1 = rank1_sl.to_slv1().expect("rank-1 SLv1");
    let r1_sl2 = rank1_sl.to_slv2().expect("rank-1 SLv2");
    assert_eq!(r1_sl1.n_nuisances(), 1);
    assert!(r1_sl1.fit(None).expect("rank-1 SLv1 fit").converged);
    assert!(r1_sl2.fit(None).expect("rank-1 SLv2 fit").converged);

    let _ = std::fs::remove_dir_all(&dir);

    // ------------------------------------------------------------------------
    // Part B: CompositeSlLikelihood (CMS binned Model + correlated 2D Gaussian
    //         AND external SLv2 block) — exact analytical MLE + tightening!
    // ------------------------------------------------------------------------
    let card_2poi = parse(
        "cms_2poi.txt",
        r#"
imax 2
jmax 2
kmax 0
---------------
bin          ch1     ch2
observation  46      61
---------------
bin          ch1     ch1     ch2     ch2
process      sig1    bkg     sig2    bkg
process      -1      1       0       1
rate         20.0    20.0    25.0    30.0
"#,
    )
    .expect("parse 2-POI card");
    let mut model_2poi = Model::new(&card_2poi, None).expect("build 2-POI model");
    let r1_idx = model_2poi
        .add_parameter("r1".to_string(), 1.0, (-5.0, 10.0))
        .expect("add r1");
    let r2_idx = model_2poi
        .add_parameter("r2".to_string(), 1.0, (-5.0, 10.0))
        .expect("add r2");
    model_2poi.structure_mut().cell_yield_scale[0] = YieldScale::Param(r1_idx);
    model_2poi.structure_mut().cell_yield_scale[2] = YieldScale::Param(r2_idx);
    let orig_r = model_2poi.primary_poi();
    model_2poi.constant.push(orig_r);
    model_2poi
        .redefine_pois(vec![r1_idx, r2_idx])
        .expect("redefine pois");

    let standalone_fit = fit(&model_2poi, &[], None, &quiet).expect("standalone 2-POI fit");
    assert!(standalone_fit.converged);
    let i_r1_s = standalone_fit
        .names
        .iter()
        .position(|n| n == "r1")
        .expect("r1");
    let i_r2_s = standalone_fit
        .names
        .iter()
        .position(|n| n == "r2")
        .expect("r2");
    // Exact standalone Poisson MLEs: (46 - 20)/20 = 1.30, (61 - 30)/25 = 1.24
    assert!(
        (standalone_fit.values[i_r1_s] - 1.30).abs() < 1e-5,
        "standalone r1_hat = {}, expected 1.30",
        standalone_fit.values[i_r1_s]
    );
    assert!(
        (standalone_fit.values[i_r2_s] - 1.24).abs() < 1e-5,
        "standalone r2_hat = {}, expected 1.24",
        standalone_fit.values[i_r2_s]
    );

    // Correlated 2D external Gaussian block: p_ext = [0.95, 1.05], rho = 0.65
    let ext_obs = vec![0.95, 1.05];
    let s1 = 0.25_f64;
    let s2 = 0.20_f64;
    let rho = 0.65_f64;
    let ext_cov = DMatrix::from_row_slice(2, 2, &[s1 * s1, rho * s1 * s2, rho * s1 * s2, s2 * s2]);
    let ext_prec = ext_cov.clone().try_inverse().expect("invert ext_cov");

    let mut comp_g = CompositeSlLikelihood::new(model_2poi.clone());
    comp_g
        .add_gaussian_block(
            "ext_smeft_2d",
            vec!["r1".to_string(), "r2".to_string()],
            ext_obs.clone(),
            ext_cov,
        )
        .expect("add 2D gaussian block");

    let joint_g = comp_g.fit(&[], None).expect("joint Gaussian composite fit");
    assert!(joint_g.converged);
    let ir1 = joint_g.names.iter().position(|n| n == "r1").expect("r1");
    let ir2 = joint_g.names.iter().position(|n| n == "r2").expect("r2");
    let r1_hat = joint_g.values[ir1];
    let r2_hat = joint_g.values[ir2];

    // Exact analytical optimality condition:
    // d/dr_i [mu_i - n_i ln(mu_i)] + [Sigma_ext^-1 (r - r_ext)]_i = 0
    // and exact Hessian: H_joint = diag(n1 * s1^2 / mu1^2, n2 * s2^2 / mu2^2) + Sigma_ext^-1
    let mu1 = 20.0 * r1_hat + 20.0;
    let mu2 = 25.0 * r2_hat + 30.0;
    let g_pois = DVector::from_vec(vec![20.0 * (1.0 - 46.0 / mu1), 25.0 * (1.0 - 61.0 / mu2)]);
    let diff_ext = DVector::from_vec(vec![r1_hat - ext_obs[0], r2_hat - ext_obs[1]]);
    let g_total_exact = &g_pois + &ext_prec * &diff_ext;
    assert!(
        g_total_exact.norm() < 1e-9,
        "joint MLE violates exact analytical stationarity: ||g|| = {:.3e}",
        g_total_exact.norm()
    );

    let h_pois = DMatrix::from_row_slice(
        2,
        2,
        &[
            46.0 * 20.0 * 20.0 / (mu1 * mu1),
            0.0,
            0.0,
            61.0 * 25.0 * 25.0 / (mu2 * mu2),
        ],
    );
    let exact_joint_cov = (&h_pois + &ext_prec)
        .try_inverse()
        .expect("exact joint cov");
    for a in 0..2 {
        let ia = [ir1, ir2][a];
        for b in 0..2 {
            let ib = [ir1, ir2][b];
            assert!(
                (joint_g.covariance[(ia, ib)] - exact_joint_cov[(a, b)]).abs() < 1e-7,
                "joint Gaussian cov({a},{b}) mismatch: got {:.10}, exact {:.10}",
                joint_g.covariance[(ia, ib)],
                exact_joint_cov[(a, b)]
            );
        }
    }
    // Strict covariance tightening vs standalone CMS model
    assert!(joint_g.errors[ir1] < standalone_fit.errors[i_r1_s] * 0.75);
    assert!(joint_g.errors[ir2] < standalone_fit.errors[i_r2_s] * 0.75);

    // Also attach a correlated 2D external SLv2 block with non-zero skewness!
    let ext_sl2 = SimplifiedLikelihood {
        bin_names: vec!["ext_b0".to_string(), "ext_b1".to_string()],
        observed: vec![55.0, 42.0],
        background: vec![40.0, 30.0],
        covariance: DMatrix::from_row_slice(2, 2, &[9.0, 3.5, 3.5, 6.25]),
        third_moments: Some(vec![6.0, -3.2]),
        signal_nominal: vec![10.0, 8.0],
    };
    let mut comp_sl2 = CompositeSlLikelihood::new(model_2poi.clone());
    comp_sl2
        .add_slv2_multi_poi_block(
            "ext_slv2",
            vec!["r1".to_string(), "r2".to_string()],
            vec![vec![12.0, 2.0], vec![3.0, 10.0]],
            &ext_sl2,
        )
        .expect("add external SLv2 block");

    let p_test = vec![1.0, 1.15, 1.05, 0.2, -0.15];
    let (cnll, cgrad) = comp_sl2.nll_and_grad(&p_test);
    assert!(cnll.is_finite());
    let fd_cgrad = {
        let h = 1e-6;
        let mut g = vec![0.0; p_test.len()];
        let mut q = p_test.clone();
        for k in 0..p_test.len() {
            q[k] = p_test[k] + h;
            let fp = comp_sl2.nll(&q);
            q[k] = p_test[k] - h;
            let fm = comp_sl2.nll(&q);
            q[k] = p_test[k];
            g[k] = (fp - fm) / (2.0 * h);
        }
        g
    };
    for (k, (&ga, &gf)) in cgrad.iter().zip(&fd_cgrad).enumerate() {
        assert!(
            (ga - gf).abs() < 1e-6 * ga.abs().max(1.0),
            "CompositeSlLikelihood SLv2 grad[{k}] mismatch: analytic={ga}, fd={gf}"
        );
    }
    let joint_sl2 = comp_sl2.fit(&[], None).expect("joint SLv2 fit");
    assert!(joint_sl2.converged);
    let ir1_2 = joint_sl2.names.iter().position(|n| n == "r1").expect("r1");
    let ir2_2 = joint_sl2.names.iter().position(|n| n == "r2").expect("r2");
    assert!(joint_sl2.errors[ir1_2] < standalone_fit.errors[i_r1_s]);
    assert!(joint_sl2.errors[ir2_2] < standalone_fit.errors[i_r2_s]);

    // ------------------------------------------------------------------------
    // Part C: ATLAS-style pyhf JSON workspace + RFC-6902 patchset ->
    //         apply_pyhf_patch -> import_pyhf_json -> fit + limits + sig
    // ------------------------------------------------------------------------
    let pyhf_bkg_only = r#"{
        "version": "1.0.0",
        "channels": [
            {
                "name": "SR",
                "samples": [
                    {
                        "name": "bkg",
                        "data": [20.0, 10.0],
                        "modifiers": [
                            { "name": "bkg_norm", "type": "normsys", "data": { "hi": 1.10, "lo": 0.90 } },
                            { "name": "staterror_SR", "type": "staterror", "data": [1.5, 1.0] }
                        ]
                    }
                ]
            },
            {
                "name": "CR",
                "samples": [
                    {
                        "name": "bkg",
                        "data": [100.0],
                        "modifiers": [
                            { "name": "bkg_norm", "type": "normsys", "data": { "hi": 1.10, "lo": 0.90 } }
                        ]
                    }
                ]
            }
        ],
        "observations": [
            { "name": "SR", "data": [28.0, 15.0] },
            { "name": "CR", "data": [103.0] }
        ],
        "measurements": [
            {
                "name": "Measurement",
                "config": {
                    "poi": "mu",
                    "parameters": [
                        { "name": "mu", "inits": [1.0], "bounds": [[0.0, 10.0]] }
                    ]
                }
            }
        ]
    }"#;

    let raw_patch = r#"[
        {
            "op": "add",
            "path": "/channels/0/samples/0",
            "value": {
                "name": "signal",
                "data": [6.0, 4.0],
                "modifiers": [
                    { "name": "mu", "type": "normfactor", "data": null },
                    { "name": "sig_theo", "type": "normsys", "data": { "hi": 1.05, "lo": 0.95 } }
                ]
            }
        }
    ]"#;
    let patchset = format!(
        r#"{{
            "metadata": {{ "analysis_id": "ATLAS-SUSY-ORACLE" }},
            "patches": [
                {{ "metadata": {{ "name": "M500" }}, "patch": {raw_patch} }}
            ]
        }}"#
    );

    let patched_direct = apply_pyhf_patch(pyhf_bkg_only, raw_patch).expect("apply_pyhf_patch");
    let patched_ps =
        apply_pyhf_patchset(pyhf_bkg_only, &patchset, "M500").expect("apply_pyhf_patchset");
    assert_eq!(patched_direct, patched_ps);

    let pyhf_model = import_pyhf_json(&patched_direct).expect("import_pyhf_json");
    assert_eq!(pyhf_model.bins.len(), 3);
    assert_eq!(pyhf_model.names[pyhf_model.primary_poi()], "mu");

    // Exact analytic likelihood cross-check at an off-zero point (mu=1.2, bkg_norm=0.7, sig_theo=-0.6)
    // Note: for |alpha| >= 0.5, Combine's AsymPow logKappa matches exact exponential hi^alpha / lo^(-alpha)!
    let idx_mu = pyhf_model.primary_poi();
    let idx_bn = pyhf_model
        .names
        .iter()
        .position(|n| n == "bkg_norm")
        .expect("bkg_norm");
    let idx_st = pyhf_model
        .names
        .iter()
        .position(|n| n == "sig_theo")
        .expect("sig_theo");
    let mut pt = pyhf_model.initial.clone();
    pt[idx_mu] = 1.2;
    pt[idx_bn] = 0.7;
    pt[idx_st] = -0.6;
    // Set any staterror parameters to 1.0 (nominal) if represented as explicit cell_stats or BB-lite
    let (nll_pyhf, _) = pyhf_model.nll_and_grad(&pt);

    // Independent analytic evaluation:
    let f_bn = (1.10_f64).powf(0.7);
    let f_st = (0.95_f64).powf(0.6);
    let s0 = 6.0 * 1.2 * f_st;
    let s1 = 4.0 * 1.2 * f_st;
    let b0 = 20.0 * f_bn;
    let b1 = 10.0 * f_bn;
    let b2 = 100.0 * f_bn;
    // Profile BB-lite x_b analytically for SR bin 0 (rel=1.5/20) and SR bin 1 (rel=1.0/10):
    let profile_bin = |nu: f64, t: f64, n_obs: f64| -> f64 {
        let b_coef = t + nu / t;
        let c_coef = nu - n_obs;
        let x = 0.5 * (-b_coef + (b_coef * b_coef - 4.0 * c_coef).sqrt());
        let mu = nu + t * x;
        (mu - n_obs * mu.ln()) + 0.5 * x * x
    };
    let t0_sr = (1.5 / 20.0) * b0;
    let t1_sr = (1.0 / 10.0) * b1;
    let exact_pyhf_nll = profile_bin(s0 + b0, t0_sr, 28.0)
        + profile_bin(s1 + b1, t1_sr, 15.0)
        + (b2 - 103.0 * b2.ln())
        + 0.5 * 0.7 * 0.7
        + 0.5 * 0.6 * 0.6;
    assert!(
        (nll_pyhf - exact_pyhf_nll).abs() < 1e-9,
        "pyhf analytic NLL mismatch: model={nll_pyhf:.12}, exact={exact_pyhf_nll:.12}"
    );

    let f_pyhf = fit(&pyhf_model, &[], None, &quiet).expect("pyhf fit");
    assert!(f_pyhf.converged);
    let lim_pyhf = limits(&pyhf_model, 0.95, false, true, &quiet).expect("pyhf limits");
    let sig_pyhf = significance(&pyhf_model, false, 1.0, &quiet);
    let obs_lim = lim_pyhf.observed.expect("pyhf obs limit");
    assert!(obs_lim > f_pyhf.point[idx_mu]);
    for w in lim_pyhf.expected.windows(2) {
        assert!(
            w[0] < w[1],
            "expected limit quantiles not ordered: {:?}",
            lim_pyhf.expected
        );
    }
    assert!(
        sig_pyhf.significance > 1.0 && (sig_pyhf.significance - sig_pyhf.q0.sqrt()).abs() < 1e-10
    );
}

// ============================================================================
// Suite 3: BayesianSimple / ToyMC / MCMC / Preconditioned HMC & CCC vs Live Combine
// ============================================================================

#[test]
fn oracle_w4_o3_bayesian_hmc_ccc_vs_live_combine() {
    // ------------------------------------------------------------------------
    // Part A: 3-channel, 2-nuisance (symmetric + asymmetric lnN) Bayesian oracle
    //
    // Live CMS Combine v10.3.1 (`cascades-combine`) verbatim outputs on this card
    // with `--rMin 0 --rMax 10 --cl 0.95`:
    //   - `combine -M BayesianSimple`: Limit r < 1.45457 @ 95% credibility
    //   - `combine -M BayesianToyMC`:  Limit r < 1.45644 +/- 0.00022 @ 95% credibility
    //   - `combine -M MarkovChainMC`:  Limit r < 1.45688 +/- 0.00475 @ 95% credibility
    // ------------------------------------------------------------------------
    let bayes_card = parse(
        "bayes_2np.txt",
        r#"
imax 3
jmax 1
kmax 2
---------------
bin          ch_ee   ch_mm   ch_em
observation  14      20      11
---------------
bin          ch_ee   ch_ee   ch_mm   ch_mm   ch_em   ch_em
process      sig     bkg     sig     bkg     sig     bkg
process      0       1       0       1       0       1
rate         6.0     10.0    8.0     14.5    4.5     8.5
---------------
lumi      lnN 1.06    1.04    1.06    1.04    1.06    1.04
bkg_syst  lnN -       0.90/1.12 -     0.90/1.12 -     0.88/1.15
"#,
    )
    .expect("parse bayes_2np.txt");
    let bayes_model = Model::new(&bayes_card, None).expect("build bayes_2np model");

    let combine_bs = 1.45457_f64;
    let combine_toymc = 1.45644_f64;
    let combine_mcmc = 1.45688_f64;

    // 1. Exact adaptive Gauss-Kronrod quadrature (bayesian_simple)
    let bopts = BayesianOptions {
        cl: 0.95,
        r_min: 0.0,
        r_max: 10.0,
        prior: PriorKind::Flat,
        interval: IntervalKind::UpperLimit,
        n_grid: 240,
        n_toys: 12_000,
        n_tries: 12,
        seed: 202604,
        ..BayesianOptions::default()
    };
    let bs = bayesian_simple(&bayes_model, &bopts, &quiet).expect("bayesian_simple");
    assert_eq!(bs.n_free_nuisances, 2);
    assert_eq!(bs.lower, 0.0);
    assert!(
        (bs.upper - combine_bs).abs() < 3e-3,
        "bayesian_simple ({:.5}) vs Combine BayesianSimple ({combine_bs:.5})",
        bs.upper
    );
    assert!(
        (bs.upper - combine_toymc).abs() < 2e-3,
        "bayesian_simple ({:.5}) vs Combine BayesianToyMC ({combine_toymc:.5})",
        bs.upper
    );

    // 2. Parallel Monte Carlo nuisance marginalization (bayesian_toy_mc)
    let btmc = bayesian_toy_mc(&bayes_model, &bopts, &quiet).expect("bayesian_toy_mc");
    assert!(btmc.limit_err > 0.0 && btmc.limit_err < 0.01);
    assert!(
        (btmc.upper - bs.upper).abs() < 5e-3,
        "bayesian_toy_mc ({:.5} +/- {:.5}) vs bayesian_simple ({:.5})",
        btmc.upper,
        btmc.limit_err,
        bs.upper
    );
    assert!(
        (btmc.upper - combine_toymc).abs() < 6e-3,
        "bayesian_toy_mc ({:.5}) vs Combine BayesianToyMC ({combine_toymc:.5})",
        btmc.upper
    );

    // 3. Multi-chain Metropolis-Hastings (markov_chain_mc)
    // Error budget (TEST-09): with 4 x 10,000 random-walk MH draws, autocorrelation keeps
    // the 95% tail-quantile MCSE around ~0.009-0.010; 0.045 is a ~4.5 sigma MCSE envelope
    // so both Apple arm64 and Linux x86_64 libm trajectories (which diverge across chaotic
    // MCMC accept/reject steps) stay reliably inside the band without false failures.
    let mh_opts = McmcOptions {
        cl: 0.95,
        r_min: 0.0,
        r_max: 10.0,
        prior: PriorKind::Flat,
        interval: IntervalKind::UpperLimit,
        proposal: ProposalKind::MetropolisHastings,
        n_chains: 4,
        n_samples: 10000,
        burn_in: 1500,
        seed: 4242,
        ..McmcOptions::default()
    };
    let mh = markov_chain_mc(&bayes_model, &mh_opts, &quiet).expect("MCMC MH");
    assert_eq!(mh.n_divergences, 0);
    assert!(
        mh.split_rhat < 1.03 && mh.max_split_rhat < 1.03,
        "MH split-Rhat too high: poi={:.4}, max={:.4}",
        mh.split_rhat,
        mh.max_split_rhat
    );
    assert!(
        (mh.upper - bs.upper).abs() < 0.045,
        "MH ({:.5}) vs exact quadrature ({:.5})",
        mh.upper,
        bs.upper
    );
    assert!(
        (mh.upper - combine_mcmc).abs() < 0.045,
        "MH ({:.5}) vs Combine MCMC ({combine_mcmc:.5})",
        mh.upper
    );

    // 4. Multi-chain Hessian-Preconditioned HMC (markov_chain_mc)
    // Error budget (TEST-09): 4 x 6,000 HMC draws give a 95% tail-quantile MCSE of ~0.007.
    // The 0.030 bound vs exact quadrature is a ~4.3 sigma MCSE budget (and 0.035 vs Combine
    // MCMC adds Combine's own finite-chain MCMC variance), ensuring deterministic passes
    // across Apple arm64 and Linux x86_64 libm leapfrog trajectories.
    let hmc_opts = McmcOptions {
        cl: 0.95,
        r_min: 0.0,
        r_max: 10.0,
        prior: PriorKind::Flat,
        interval: IntervalKind::UpperLimit,
        proposal: ProposalKind::PreconditionedHmc,
        n_chains: 4,
        n_samples: 6000,
        burn_in: 1000,
        seed: 7777,
        ..McmcOptions::default()
    };
    let hmc = markov_chain_mc(&bayes_model, &hmc_opts, &quiet).expect("MCMC PreconditionedHmc");
    assert_eq!(
        hmc.n_divergences, 0,
        "PreconditionedHmc had {} divergences",
        hmc.n_divergences
    );
    assert!(
        hmc.split_rhat < 1.03 && hmc.max_split_rhat < 1.03,
        "HMC split-Rhat too high: poi={:.4}, max={:.4}",
        hmc.split_rhat,
        hmc.max_split_rhat
    );
    assert!(hmc.ess > 1000.0, "HMC ESS too low: {:.1}", hmc.ess);
    assert!(
        (hmc.upper - bs.upper).abs() < 0.03,
        "HMC ({:.5}) vs exact quadrature ({:.5})",
        hmc.upper,
        bs.upper
    );
    assert!(
        (hmc.upper - combine_mcmc).abs() < 0.035,
        "HMC ({:.5}) vs Combine MCMC ({combine_mcmc:.5})",
        hmc.upper
    );

    let debug_json = hmc.debug_chains_json();
    assert_eq!(debug_json["proposal"], "preconditioned_hmc");
    assert_eq!(debug_json["n_divergences"], 0);
    assert_eq!(
        debug_json["chains"].as_array().expect("chains array").len(),
        4
    );
    println!(
        "[W4-O3] Bayesian 95% UL (Combine BS={combine_bs:.5}, ToyMC={combine_toymc:.5}, MCMC={combine_mcmc:.5}): BS={:.5}, ToyMC={:.5}+/-{:.5}, MH={:.5} (Rhat={:.4}, ESS={:.0}), HMC={:.5} (Rhat={:.4}, maxRhat={:.4}, ESS={:.0}, div={})",
        bs.upper, btmc.upper, btmc.limit_err, mh.upper, mh.split_rhat, mh.ess, hmc.upper, hmc.split_rhat, hmc.max_split_rhat, hmc.ess, hmc.n_divergences
    );

    // Also test LogUniform & Gaussian priors on PreconditionedHmc
    let hmc_gauss = markov_chain_mc(
        &bayes_model,
        &McmcOptions {
            r_min: 0.05,
            r_max: 10.0,
            prior: PriorKind::LogUniform,
            proposal: ProposalKind::PreconditionedHmc,
            n_chains: 2,
            n_samples: 800,
            burn_in: 300,
            seed: 9001,
            ..McmcOptions::default()
        },
        &quiet,
    )
    .expect("HMC LogUniform");
    assert_eq!(hmc_gauss.n_divergences, 0);
    assert!(hmc_gauss.split_rhat < 1.05);

    // Also verify Jeffreys prior + ShortestHpd <= Central width
    let mut hpd_opts = bopts.clone();
    hpd_opts.prior = PriorKind::Jeffreys;
    hpd_opts.interval = IntervalKind::ShortestHpd;
    let hpd = bayesian_simple(&bayes_model, &hpd_opts, &quiet).expect("Jeffreys HPD");
    hpd_opts.interval = IntervalKind::Central;
    let central = bayesian_simple(&bayes_model, &hpd_opts, &quiet).expect("Jeffreys Central");
    assert!(
        (hpd.upper - hpd.lower) <= (central.upper - central.lower) + 1e-6,
        "ShortestHpd width ({:.5}) exceeded Central width ({:.5})",
        hpd.upper - hpd.lower,
        central.upper - central.lower
    );

    // ------------------------------------------------------------------------
    // Part B: ChannelCompatibilityCheck vs Live Combine v10.3.1
    //
    // 4 signal channels (`ee_0j`, `ee_1j`, `mm_0j`, `mm_1j`) + 1 CR (`cr_top`)
    // + 2 shared nuisances (`lumi`, `bkg_norm`).
    // Verbatim live Combine v10.3.1 (`cascades-combine`) oracle values:
    //   Default:        chi2 = 5.671957 (ndof = 3), nom r = 0.895882 (-0.293126/+0.308510)
    //     ee_0j: 1.755145 (-0.607194/+0.676764)
    //     ee_1j: 1.401860 (-0.592797/+0.668139)
    //     mm_0j: 0.240060 (-0.384620/+0.441399)
    //     mm_1j: 0.559542 (-0.479024/+0.542716)
    //   Fixed r = 1.0:  chi2 = 5.790085 (ndof = 4)
    //     ee_0j: 1.754909 (-0.607343/+0.676615)
    //     ee_1j: 1.401866 (-0.592794/+0.668142)
    //     mm_0j: 0.239965 (-0.384703/+0.441316)
    //     mm_1j: 0.559449 (-0.479105/+0.542636)
    //   Grouped (ee,mm): chi2 = 5.247196 (ndof = 1)
    //     ee: 1.580906 (-0.447374/+0.484523)
    //     mm: 0.375338 (-0.321741/+0.350155)
    // ------------------------------------------------------------------------
    let ccc_card = parse(
        "ccc_4ch_cr.txt",
        r#"
imax 5
jmax 1
kmax 2
---------------
bin          ee_0j   ee_1j   mm_0j   mm_1j   cr_top
observation  38      30      19      24      104
---------------
bin          ee_0j   ee_0j   ee_1j   ee_1j   mm_0j   mm_0j   mm_1j   mm_1j   cr_top
process      sig     bkg     sig     bkg     sig     bkg     sig     bkg     bkg
process      0       1       0       1       0       1       0       1       1
rate         10.0    20.0    9.0     17.0    11.0    16.0    10.0    18.0    100.0
---------------
lumi      lnN 1.05    -       1.05    -       1.05    -       1.05    -       -
bkg_norm  lnN -       1.12    -       1.12    -       1.12    -       1.12    1.12
"#,
    )
    .expect("parse ccc_4ch_cr.txt");
    let ccc_model = Model::new(&ccc_card, None).expect("build ccc_4ch_cr model");

    // 1. Default CCC
    let ccc_def = channel_compatibility_check(
        &ccc_model,
        &CccOptions {
            r_min: -5.0,
            r_max: 10.0,
            ..CccOptions::default()
        },
        &quiet,
    )
    .expect("CCC default");
    assert_eq!(ccc_def.ndof, 3);
    assert_eq!(ccc_def.background_only_channels, vec!["cr_top".to_string()]);
    assert!(
        (ccc_def.chi2 - 5.671957).abs() < 1e-3,
        "def chi2: {}",
        ccc_def.chi2
    );
    assert!((ccc_def.r_nominal - 0.895882).abs() < 1e-3);
    assert!((ccc_def.r_nominal_err_lo - 0.293126).abs() < 1e-3);
    assert!((ccc_def.r_nominal_err_hi - 0.308510).abs() < 1e-3);

    let def_expected = [
        ("ee_0j", 1.755145, 0.607194, 0.676764),
        ("ee_1j", 1.401860, 0.592797, 0.668139),
        ("mm_0j", 0.240060, 0.384620, 0.441399),
        ("mm_1j", 0.559542, 0.479024, 0.542716),
    ];
    assert_eq!(ccc_def.channels.len(), 4);
    for (ch, &(name, exp_r, exp_lo, exp_hi)) in ccc_def.channels.iter().zip(&def_expected) {
        assert_eq!(ch.group, name);
        assert!(
            (ch.r_hat - exp_r).abs() < 1e-3,
            "CCC def {name} r_hat: got {}, combine {exp_r}",
            ch.r_hat
        );
        assert!(
            (ch.err_lo - exp_lo).abs() < 1e-3,
            "CCC def {name} err_lo: got {}, combine {exp_lo}",
            ch.err_lo
        );
        assert!(
            (ch.err_hi - exp_hi).abs() < 1e-3,
            "CCC def {name} err_hi: got {}, combine {exp_hi}",
            ch.err_hi
        );
    }

    // 2. Fixed signal strength r = 1.0
    let ccc_fix = channel_compatibility_check(
        &ccc_model,
        &CccOptions {
            r_min: -5.0,
            r_max: 10.0,
            fixed_signal_strength: Some(1.0),
            ..CccOptions::default()
        },
        &quiet,
    )
    .expect("CCC fixed r=1.0");
    assert!(ccc_fix.nominal_fixed);
    assert_eq!(ccc_fix.ndof, 4);
    assert!((ccc_fix.r_nominal - 1.0).abs() < 1e-12);
    assert!(
        (ccc_fix.chi2 - 5.790085).abs() < 1e-3,
        "fix chi2: {}",
        ccc_fix.chi2
    );
    for (ch, &(name, exp_r, exp_lo, exp_hi)) in ccc_fix.channels.iter().zip(&def_expected) {
        assert_eq!(ch.group, name);
        assert!((ch.r_hat - exp_r).abs() < 1e-3);
        assert!((ch.err_lo - exp_lo).abs() < 1e-3);
        assert!((ch.err_hi - exp_hi).abs() < 1e-3);
    }

    // 3. Grouped CCC (`ee` and `mm`)
    let ccc_grp = channel_compatibility_check(
        &ccc_model,
        &CccOptions {
            groups: vec![
                ("ee".to_string(), "ee_*".to_string()),
                ("mm".to_string(), "mm_*".to_string()),
            ],
            r_min: -5.0,
            r_max: 10.0,
            ..CccOptions::default()
        },
        &quiet,
    )
    .expect("CCC grouped");
    assert_eq!(ccc_grp.ndof, 1);
    assert!(
        (ccc_grp.chi2 - 5.247196).abs() < 1e-3,
        "grp chi2: {}",
        ccc_grp.chi2
    );
    assert_eq!(ccc_grp.channels.len(), 2);
    let grp_expected = [
        ("ee", 1.580906, 0.447374, 0.484523),
        ("mm", 0.375338, 0.321741, 0.350155),
    ];
    for (ch, &(name, exp_r, exp_lo, exp_hi)) in ccc_grp.channels.iter().zip(&grp_expected) {
        assert_eq!(ch.group, name);
        assert!(
            (ch.r_hat - exp_r).abs() < 1e-3,
            "CCC grp {name} r_hat: got {}, combine {exp_r}",
            ch.r_hat
        );
        assert!(
            (ch.err_lo - exp_lo).abs() < 1e-3,
            "CCC grp {name} err_lo: got {}, combine {exp_lo}",
            ch.err_lo
        );
        assert!(
            (ch.err_hi - exp_hi).abs() < 1e-3,
            "CCC grp {name} err_hi: got {}, combine {exp_hi}",
            ch.err_hi
        );
    }
    assert!(ccc_grp.summary_table().contains("Chi2 compatibility"));
    assert_eq!(ccc_grp.to_json()["ndof"], 1);
    println!(
        "[W4-O3] CCC vs Combine: def chi2={:.6} (Combine 5.671957), fix chi2={:.6} (Combine 5.790085), grp chi2={:.6} (Combine 5.247196)",
        ccc_def.chi2, ccc_fix.chi2, ccc_grp.chi2
    );
    for ch in &ccc_def.channels {
        println!(
            "  CCC def {}: r={:.6} (-{:.6}/+{:.6})",
            ch.group, ch.r_hat, ch.err_lo, ch.err_hi
        );
    }
    for ch in &ccc_grp.channels {
        println!(
            "  CCC grp {}: r={:.6} (-{:.6}/+{:.6})",
            ch.group, ch.r_hat, ch.err_lo, ch.err_hi
        );
    }
}

// ============================================================================
// Suite 4: KS/AD GoF + All 5 Exotic PDFs + Semantic --X-rtd Controls
// ============================================================================

#[test]
fn oracle_w4_o4_ks_ad_gof_exotic_pdfs_and_semantic_rtd() {
    // ------------------------------------------------------------------------
    // Part A: Multi-channel KS & AD GoF (including zero-count & empty channel)
    // ------------------------------------------------------------------------
    let build_multi_bin_model =
        |obs_ch1: [f64; 5], obs_ch2: [f64; 5], obs_empty: [f64; 3]| -> Model {
            let mut card = empty_datacard("gof_multi.txt");
            card.signals.insert("sig".to_string());
            let ch1_sig = [2.0, 5.0, 4.0, 2.0, 1.0];
            let ch1_bkg = [10.0, 20.0, 15.0, 7.0, 3.0];
            let ch2_sig = [1.0, 3.0, 6.0, 3.0, 1.0];
            let ch2_bkg = [6.0, 12.0, 18.0, 9.0, 2.0];
            let ch3_bkg = [2.0, 3.0, 1.0];

            let mut channel_of = Vec::new();
            for i in 0..5 {
                let b = format!("ch1_b{i}");
                card.bins.push(b.clone());
                card.observation.push(obs_ch1[i]);
                channel_of.push("ch1".to_string());
                card.cells.push((b.clone(), "sig".to_string()));
                card.rates.push(ch1_sig[i]);
                card.process_ids.push(0);
                card.cells.push((b, "bkg".to_string()));
                card.rates.push(ch1_bkg[i]);
                card.process_ids.push(1);
            }
            for i in 0..5 {
                let b = format!("ch2_b{i}");
                card.bins.push(b.clone());
                card.observation.push(obs_ch2[i]);
                channel_of.push("ch2".to_string());
                card.cells.push((b.clone(), "sig".to_string()));
                card.rates.push(ch2_sig[i]);
                card.process_ids.push(0);
                card.cells.push((b, "bkg".to_string()));
                card.rates.push(ch2_bkg[i]);
                card.process_ids.push(1);
            }
            for (i, &o) in obs_empty.iter().enumerate() {
                let b = format!("ch_empty_b{i}");
                card.bins.push(b.clone());
                card.observation.push(o);
                channel_of.push("ch_empty".to_string());
                card.cells.push((b, "bkg".to_string()));
                card.rates.push(ch3_bkg[i]);
                card.process_ids.push(1);
            }
            let effects: Vec<Effect> = (0..card.cells.len())
                .map(|cell| Effect {
                    cell,
                    kappa_down: 1.0 / 1.05,
                    kappa_up: 1.05,
                })
                .collect();
            card.systematics.push("lumi".to_string());
            card.first_kinds.push("lnN".to_string());
            card.lognormals.push(LogNormal {
                name: "lumi".to_string(),
                effects,
                flat: false,
            });
            let mut model = Model::new(&card, None).expect("build GoF model");
            model.structure_mut().channel_of = channel_of;
            model
        };

    // Exact analytic check with zero-count bins in ch2 AND completely empty ch_empty!
    let gof_model = build_multi_bin_model(
        [12.0, 24.0, 18.0, 8.0, 4.0],
        [5.0, 14.0, 22.0, 11.0, 0.0], // zero-count boundary bin (Combine AD segfaulted on this!)
        [0.0, 0.0, 0.0],              // completely empty channel (Combine injected -1.0!)
    );
    let mut nominal_p = gof_model.initial.clone();
    nominal_p[gof_model.primary_poi()] = 1.0;

    let ks_bd = ks_statistic(&gof_model, &nominal_p).expect("ks_statistic");
    let ad_bd = ad_statistic(&gof_model, &nominal_p).expect("ad_statistic");
    assert_eq!(ks_bd.channels.len(), 3);
    assert_eq!(ad_bd.channels.len(), 3);
    assert!(ks_bd.channels[2].empty && ks_bd.channels[2].statistic == 0.0);
    assert!(ad_bd.channels[2].empty && ad_bd.channels[2].statistic == 0.0);
    assert!(ad_bd.combined.is_finite() && ad_bd.combined > 0.0);

    // Independent hand calculation of KS & AD on ch1 & ch2
    let hand_ks_ad = |obs: &[f64], exp: &[f64]| -> (f64, f64) {
        let no: f64 = obs.iter().sum();
        let ne: f64 = exp.iter().sum();
        let (mut co, mut ce, mut prev_fe) = (0.0, 0.0, 0.0);
        let (mut d_max, mut ad_sum) = (0.0_f64, 0.0_f64);
        for (&o, &e) in obs.iter().zip(exp) {
            co += o;
            ce += e;
            let fo = co / no;
            let fe = ce / ne;
            let dfe = fe - prev_fe;
            prev_fe = fe;
            d_max = d_max.max((fo - fe).abs());
            if fe > 1e-15 && fe < 1.0 - 1e-15 && dfe > 0.0 {
                ad_sum += no * (fo - fe).powi(2) / (fe * (1.0 - fe)) * dfe;
            }
        }
        (d_max, ad_sum)
    };
    let (ks1, ad1) = hand_ks_ad(&[12.0, 24.0, 18.0, 8.0, 4.0], &[12.0, 25.0, 19.0, 9.0, 4.0]);
    let (ks2, ad2) = hand_ks_ad(&[5.0, 14.0, 22.0, 11.0, 0.0], &[7.0, 15.0, 24.0, 12.0, 3.0]);
    assert!((ks_bd.combined - (ks1 + ks2)).abs() < 1e-12);
    assert!((ad_bd.combined - (ad1 + ad2)).abs() < 1e-12);
    // Live Combine v10.3.1 (`cascades-combine`) on ch1+ch2 gave KS = 0.0583072 (within 1.5e-4)
    assert!((ks_bd.combined - 0.0583072).abs() < 2e-4);

    // Calibrated p-values: well-specified vs severely shape-misspecified data
    let gof_opts = GofExtraOptions {
        n_toys: 200,
        seed: 5555,
        toy_mode: ToyMode::Frequentist,
        fixed_r: Some(1.0),
        fit_toys: true,
        mass: 125.0,
        ..GofExtraOptions::default()
    };
    let good_ks = run_gof_extra(
        &gof_model,
        GofAlgorithm::KolmogorovSmirnov,
        &gof_opts,
        &quiet,
    )
    .expect("well-specified KS");
    let good_ad = run_gof_extra(&gof_model, GofAlgorithm::AndersonDarling, &gof_opts, &quiet)
        .expect("well-specified AD");
    assert_eq!(good_ks.n_dropped, 0);
    assert_eq!(good_ad.n_dropped, 0);
    assert!(
        good_ks.p_value.expect("good KS p") > 0.15,
        "well-specified KS p too low: {:?}",
        good_ks.p_value
    );
    assert!(
        good_ad.p_value.expect("good AD p") > 0.15,
        "well-specified AD p too low: {:?}",
        good_ad.p_value
    );

    // Strongly shape-misspecified model (inverted bin spectrum, same total yield!)
    let bad_model = build_multi_bin_model(
        [4.0, 6.0, 12.0, 20.0, 24.0],
        [24.0, 18.0, 6.0, 3.0, 1.0],
        [0.0, 0.0, 0.0],
    );
    let bad_ks = run_gof_extra(
        &bad_model,
        GofAlgorithm::KolmogorovSmirnov,
        &gof_opts,
        &quiet,
    )
    .expect("misspecified KS");
    let bad_ad = run_gof_extra(&bad_model, GofAlgorithm::AndersonDarling, &gof_opts, &quiet)
        .expect("misspecified AD");
    assert!(
        bad_ks.p_value.expect("bad KS p") < 0.02,
        "misspecified KS p too high: {:?}",
        bad_ks.p_value
    );
    assert!(
        bad_ad.p_value.expect("bad AD p") < 0.02,
        "misspecified AD p too high: {:?}",
        bad_ad.p_value
    );
    assert_eq!(bad_ad.to_json()["algo"], "AD");

    // ------------------------------------------------------------------------
    // Part B: All 5 ExoticConstraint PDFs (`gmM`, `trG`, `unif`, `dFD`, `dFD2`)
    //         gradients (< 1e-6), exact normalization, sampling, & fit_with_exotics
    // ------------------------------------------------------------------------
    let exotics_spec = vec![
        (
            ExoticConstraint::from_gmm_delta("gmm_c", 0, 0.25).expect("gmM"),
            vec![0.4, 0.9, 1.2, 1.8],
            (1e-4, 4.0),
        ),
        (
            ExoticConstraint::TruncatedGauss {
                name: "trg_c".to_string(),
                param_idx: 1,
                mean: 0.2,
                sigma: 0.8,
                lo: -1.0,
                hi: 1.8,
            },
            vec![-0.7, 0.0, 0.5, 1.4],
            (-1.0, 1.8),
        ),
        (
            ExoticConstraint::Uniform {
                name: "unif_c".to_string(),
                param_idx: 2,
                lo: -0.5,
                hi: 1.5,
            },
            vec![-0.2, 0.3, 1.1],
            (-0.5, 1.5),
        ),
        (
            ExoticConstraint::FermiDirac {
                name: "dfd_c".to_string(),
                param_idx: 3,
                center: 1.2,
                width: 0.25,
            },
            vec![0.1, 0.8, 1.2, 1.9],
            (-5.0, 7.0),
        ),
        (
            ExoticConstraint::DoubleFermiDirac {
                name: "dfd2_c".to_string(),
                param_idx: 4,
                lo: -0.8,
                hi: 1.4,
                width: 0.2,
            },
            vec![-1.2, -0.4, 0.3, 1.2, 1.8],
            (-5.0, 6.0),
        ),
    ];

    let mut rng = Rng::new(98765);
    for (ex, probes, (a, b)) in &exotics_spec {
        ex.validate().expect("exotic validate");
        // Central FD gradient parity < 1e-6
        let h = 1e-6;
        for &x in probes {
            let (nll, grad) = ex.nll_and_grad(x);
            assert!(nll.is_finite() && grad.is_finite());
            let fd = (ex.nll_and_grad(x + h).0 - ex.nll_and_grad(x - h).0) / (2.0 * h);
            assert!(
                (grad - fd).abs() < 1e-6 * grad.abs().max(1.0),
                "{} grad mismatch at x={x}: analytic={grad}, fd={fd}",
                ex.kind_str()
            );
        }
        // Exact normalization integral == 1 via midpoint quadrature (avoids jump-boundary bias)
        let n_int = 6000usize;
        let dx = (b - a) / n_int as f64;
        let mut integral = 0.0;
        for i in 0..n_int {
            integral += ex.pdf(a + (i as f64 + 0.5) * dx);
        }
        integral *= dx;
        assert!(
            (integral - 1.0).abs() < 1e-4,
            "{} PDF normalization failed: integral = {integral:.8}",
            ex.kind_str()
        );
        // Sampler moment closure
        let n_s = 20_000usize;
        let draws: Vec<f64> = (0..n_s).map(|_| ex.sample(&mut rng)).collect();
        let mean_s = draws.iter().sum::<f64>() / n_s as f64;
        let var_s = draws.iter().map(|&v| (v - mean_s).powi(2)).sum::<f64>() / (n_s as f64 - 1.0);
        let t_mean = ex.theoretical_mean();
        let t_var = ex.theoretical_variance();
        let se_mean = (t_var / n_s as f64).sqrt();
        assert!(
            (mean_s - t_mean).abs() < 5.0 * se_mean,
            "{} sample mean {mean_s:.5} vs theoretical {t_mean:.5}",
            ex.kind_str()
        );
        assert!(
            (var_s - t_var).abs() < 0.08 * t_var.max(0.05),
            "{} sample var {var_s:.5} vs theoretical {t_var:.5}",
            ex.kind_str()
        );
    }

    // Degenerate DoubleFermiDirac (lo == hi -> pure logistic limit) + all-empty GoF edge case
    let dfd2_degen = ExoticConstraint::DoubleFermiDirac {
        name: "dfd2_logistic".to_string(),
        param_idx: 0,
        lo: 0.5,
        hi: 0.5,
        width: 0.3,
    };
    dfd2_degen.validate().expect("degen dFD2 valid");
    let (dnll, dgrad) = dfd2_degen.nll_and_grad(0.8);
    let dfd =
        (dfd2_degen.nll_and_grad(0.8 + 1e-6).0 - dfd2_degen.nll_and_grad(0.8 - 1e-6).0) / 2e-6;
    assert!(dnll.is_finite() && (dgrad - dfd).abs() < 1e-6);
    assert!(dfd2_degen.sample(&mut rng).is_finite());

    let all_empty_model = build_multi_bin_model([0.0; 5], [0.0; 5], [0.0; 3]);
    let ks_empty = ks_statistic(&all_empty_model, &nominal_p).expect("all-empty KS");
    let ad_empty = ad_statistic(&all_empty_model, &nominal_p).expect("all-empty AD");
    assert_eq!(ks_empty.combined, 0.0);
    assert_eq!(ad_empty.combined, 0.0);
    assert!(ks_empty.channels.iter().all(|c| c.empty));
    assert!(ad_empty.channels.iter().all(|c| c.empty));

    // Build a multi-channel model and run fit_with_exotics combining all 5 exotic PDFs!
    let base_ex_card = parse(
        "exotic_fit.txt",
        r#"
imax 3
jmax 1
kmax 0
---------------
bin          c0   c1   c2
observation  42   55   36
---------------
bin          c0   c0   c1   c1   c2   c2
process      sig  bkg  sig  bkg  sig  bkg
process      0    1    0    1    0    1
rate         10   30   12   40   8    26
"#,
    )
    .expect("parse exotic base card");
    let mut ex_model = Model::new(&base_ex_card, None).expect("build exotic model");
    let p_gmm = ex_model
        .add_parameter("theta_gmm".to_string(), 1.0, (0.05, 5.0))
        .expect("p_gmm");
    let p_trg = ex_model
        .add_parameter("theta_trg".to_string(), 0.0, (-2.0, 2.0))
        .expect("p_trg");
    let p_unif = ex_model
        .add_parameter("theta_unif".to_string(), 0.0, (-1.0, 1.0))
        .expect("p_unif");
    let p_dfd = ex_model
        .add_parameter("theta_dfd".to_string(), 0.5, (0.0, 4.0))
        .expect("p_dfd");
    let p_dfd2 = ex_model
        .add_parameter("theta_dfd2".to_string(), 0.0, (-3.0, 3.0))
        .expect("p_dfd2");

    // Verify linear_yield_scale helper and attach linear scalings
    assert_eq!(linear_yield_scale(0.15, 2.0), (1.3, 0.15));
    attach_linear_yield_scaling(&mut ex_model, "gmm", p_gmm, &[(1, 0.25)], true).expect("lin gmm");
    attach_linear_yield_scaling(&mut ex_model, "trg", p_trg, &[(3, 0.15)], true).expect("lin trg");
    attach_linear_yield_scaling(&mut ex_model, "unif", p_unif, &[(5, 0.08)], true)
        .expect("lin unif");
    attach_linear_yield_scaling(&mut ex_model, "dfd", p_dfd, &[(1, 0.10)], true).expect("lin dfd");
    attach_linear_yield_scaling(&mut ex_model, "dfd2", p_dfd2, &[(3, 0.12), (5, 0.10)], true)
        .expect("lin dfd2");

    let ex_constraints = vec![
        ExoticConstraint::from_gmm_delta("gmm", p_gmm, 0.20).expect("gmm"),
        ExoticConstraint::TruncatedGauss {
            name: "trg".to_string(),
            param_idx: p_trg,
            mean: 0.0,
            sigma: 1.0,
            lo: -1.5,
            hi: 1.5,
        },
        ExoticConstraint::Uniform {
            name: "unif".to_string(),
            param_idx: p_unif,
            lo: -0.5,
            hi: 0.5,
        },
        ExoticConstraint::FermiDirac {
            name: "dfd".to_string(),
            param_idx: p_dfd,
            center: 1.0,
            width: 0.25,
        },
        ExoticConstraint::DoubleFermiDirac {
            name: "dfd2".to_string(),
            param_idx: p_dfd2,
            lo: -0.8,
            hi: 0.8,
            width: 0.2,
        },
    ];

    let test_pt = vec![1.05, 1.05, 0.1, 0.05, 0.6, 0.15];
    let (enll, egrad) =
        evaluate_with_exotics(&ex_model, &ex_constraints, &test_pt).expect("evaluate_with_exotics");
    assert!(enll.is_finite());
    let h = 1e-6;
    for k in 0..test_pt.len() {
        let mut p_plus = test_pt.clone();
        let mut p_minus = test_pt.clone();
        p_plus[k] += h;
        p_minus[k] -= h;
        let fd = (evaluate_with_exotics(&ex_model, &ex_constraints, &p_plus)
            .expect("+")
            .0
            - evaluate_with_exotics(&ex_model, &ex_constraints, &p_minus)
                .expect("-")
                .0)
            / (2.0 * h);
        assert!(
            (egrad[k] - fd).abs() < 1e-6 * egrad[k].abs().max(1.0),
            "evaluate_with_exotics grad[{k}] mismatch: analytic={}, fd={fd}",
            egrad[k]
        );
    }

    let ex_fit =
        fit_with_exotics(&ex_model, &ex_constraints, &[], &quiet).expect("fit_with_exotics");
    assert!(
        ex_fit.converged,
        "fit_with_exotics failed to converge: {}",
        ex_fit.message
    );
    assert!(ex_fit.edm < 1e-6);

    // ------------------------------------------------------------------------
    // Part C: SemanticRtdConfig (`OPTIMIZE_BOUNDS=0`, `UNBOUND_GAUSSIANS=1`,
    //         `REMOVE_CONSTANT_ZERO_POINT=1`, `GENTLE_LEE=1`, `longName=1`)
    // ------------------------------------------------------------------------
    let flags = vec![
        "OPTIMIZE_BOUNDS=0".to_string(),
        "UNBOUND_GAUSSIANS=1".to_string(),
        "REMOVE_CONSTANT_ZERO_POINT=1".to_string(),
        "GENTLE_LEE=1".to_string(),
        "longName=1".to_string(),
    ];
    let cfg = SemanticRtdConfig::parse_rtd_flags(&flags).expect("parse valid --X-rtd flags");
    assert!(!cfg.optimize_bounds);
    assert!(cfg.unbound_gaussians);
    assert!(cfg.remove_constant_zero_point);
    assert!(cfg.gentle_lee);
    assert!(cfg.long_name);
    assert!(SemanticRtdConfig::parse_rtd_flags(&["UNKNOWN_RTD_FLAG=1".to_string()]).is_err());

    let rtd_card = hep_combine::datacard::parse_with_options(
        "rtd_test.txt",
        r#"
imax 3
jmax 1
kmax *
---------------
bin          b0    b1    b2
observation  10    0     0
---------------
bin          b0    b0    b1    b2
process      sig   bkg   bkg   bkg
process      0     1     1     1
rate         5.0   8.0   0.0   0.0
---------------
sys_lnn  lnN 1.05  1.05  -     -
rp_par   rateParam b0 bkg 1.0
rp_par   param 1.0 0.2 [0.2,1.8]
* autoMCStats 0 1 1
"#,
        hep_combine::datacard::ParseOptions {
            allow_no_background: true,
            ..Default::default()
        },
    )
    .expect("parse rtd card");
    let rtd_mc: McErrors = vec![(5.0, 0.3), (8.0, 0.5), (0.0, 0.0), (0.0, 0.0)];
    let base_rtd = Model::new(&rtd_card, Some(&rtd_mc))
        .expect("build rtd model")
        .with_combine_ranges(&rtd_card);
    let idx_lnn = base_rtd
        .names
        .iter()
        .position(|n| n == "sys_lnn")
        .expect("lnn");
    let idx_par = base_rtd
        .names
        .iter()
        .position(|n| n == "rp_par")
        .expect("par");
    assert_eq!(base_rtd.bounds[idx_lnn], (-7.0, 7.0));
    assert_eq!(base_rtd.bounds[idx_par], (0.2, 1.8));
    assert_eq!(base_rtd.bb_range, Some(7.0));

    // OPTIMIZE_BOUNDS=0 leaves all ranges intact
    let cfg_opt0 =
        SemanticRtdConfig::parse_rtd_flags(&["OPTIMIZE_BOUNDS=0".to_string()]).expect("opt0");
    let mut m_opt0 = base_rtd.clone();
    cfg_opt0.apply_to_model(&mut m_opt0);
    assert_eq!(m_opt0.bounds[idx_lnn], (-7.0, 7.0));
    assert_eq!(m_opt0.bounds[idx_par], (0.2, 1.8));
    assert_eq!(m_opt0.bb_range, Some(7.0));

    // Default (OPTIMIZE_BOUNDS=1, UNBOUND_GAUSSIANS=0) strips lnN & bb_range, keeps param bounds
    let cfg_def = SemanticRtdConfig::default();
    let mut m_def = base_rtd.clone();
    cfg_def.apply_to_model(&mut m_def);
    assert_eq!(m_def.bounds[idx_lnn], (f64::NEG_INFINITY, f64::INFINITY));
    assert_eq!(m_def.bounds[idx_par], (0.2, 1.8));
    assert_eq!(m_def.bb_range, None);

    // UNBOUND_GAUSSIANS=1 strips BOTH lnN AND param bounds + BB ranges
    let mut m_unb = base_rtd.clone();
    cfg.apply_to_model(&mut m_unb);
    assert_eq!(m_unb.bounds[idx_lnn], (f64::NEG_INFINITY, f64::INFINITY));
    assert_eq!(m_unb.bounds[idx_par], (f64::NEG_INFINITY, f64::INFINITY));
    assert_eq!(m_unb.bb_range, None);

    // REMOVE_CONSTANT_ZERO_POINT
    assert_eq!(cfg.nll_zero_point(&base_rtd), 0.0);
    assert!(cfg_def.nll_zero_point(&base_rtd).abs() > 0.0);

    // GENTLE_LEE=1: positive +25 per unmasked empty/underflow bin (ignores masked bin!)
    let mut m_lee = base_rtd.clone();
    m_lee.channel_mask[2] = true; // mask b2 -> only b1 is an unmasked empty/underflow bin
    let pen = cfg.gentle_lee_penalty(&m_lee, &m_lee.initial);
    assert!(
        (pen - 25.0).abs() < 1e-12,
        "expected positive +25.0 GENTLE_LEE penalty for 1 unmasked empty bin, got {pen}"
    );
    assert_eq!(cfg_def.gentle_lee_penalty(&m_lee, &m_lee.initial), 0.0);

    // longName=1 vs 0
    let tag_long = cfg.format_output_tag("FitDiagnostics", "Run3", 125.0, &[("r", "1.0")]);
    let tag_short = cfg_def.format_output_tag("FitDiagnostics", "Run3", 125.0, &[("r", "1.0")]);
    assert!(tag_long.contains(".r_1.0") && !tag_short.contains(".r_1.0"));
}

// ============================================================================
// Suite 5: Horizontal & Moment Morphing + Spline1D (5 kinds) + SplineND (2D/3D)
// ============================================================================

#[test]
fn oracle_w4_o5_horizontal_moment_morph_and_splines_mass_scan() {
    // ------------------------------------------------------------------------
    // Part A: Resonant mass-scan template grid (m = 100, 125, 150 GeV)
    // ------------------------------------------------------------------------
    let n_bins = 70usize;
    let edges: Vec<f64> = (0..=n_bins).map(|i| 60.0 + 2.0 * (i as f64)).collect();
    let grid_masses = [100.0_f64, 125.0, 150.0];
    let true_sigma = |m: f64| 5.0 + 0.08 * (m - 100.0); // 5.0, 7.0, 9.0 GeV
    let true_norm = |m: f64| 100.0 + 0.4 * (m - 100.0); // 100, 110, 120

    let make_gauss_template = |mu: f64, sigma: f64, norm: f64| -> Vec<f64> {
        // Exact bin integrals via 10-point midpoint rule per bin, normalized to `norm`
        let mut h = vec![0.0; n_bins];
        for b in 0..n_bins {
            let lo = edges[b];
            let hi = edges[b + 1];
            let sub = 10usize;
            let dx = (hi - lo) / sub as f64;
            let mut acc = 0.0;
            for s in 0..sub {
                let x = lo + (s as f64 + 0.5) * dx;
                acc += (-0.5 * ((x - mu) / sigma).powi(2)).exp();
            }
            h[b] = acc * dx;
        }
        let sum: f64 = h.iter().sum();
        h.into_iter().map(|v| v * (norm / sum)).collect()
    };

    let templates: Vec<Vec<f64>> = grid_masses
        .iter()
        .map(|&m| make_gauss_template(m, true_sigma(m), true_norm(m)))
        .collect();

    let hist_mean_rms = |counts: &[f64]| -> (f64, f64) {
        let tot: f64 = counts.iter().sum();
        let mean: f64 = (0..n_bins)
            .map(|b| (counts[b] / tot) * 0.5 * (edges[b] + edges[b + 1]))
            .sum();
        let var: f64 = (0..n_bins)
            .map(|b| {
                let c = 0.5 * (edges[b] + edges[b + 1]);
                let w = edges[b + 1] - edges[b];
                (counts[b] / tot) * ((c - mean).powi(2) + w * w / 12.0)
            })
            .sum();
        (mean, var.sqrt())
    };

    let count_local_peaks = |counts: &[f64]| -> usize {
        let max_v = counts.iter().copied().fold(0.0_f64, f64::max);
        let thresh = 0.05 * max_v;
        (1..(counts.len() - 1))
            .filter(|&i| {
                counts[i] > thresh && counts[i] >= counts[i - 1] && counts[i] > counts[i + 1]
            })
            .count()
    };

    for &target_m in &[112.5_f64, 137.5] {
        let exp_norm = true_norm(target_m);
        let exp_sig = true_sigma(target_m);

        // 1. Horizontal CDF-quantile morphing (`horizontal_morph_grid`)
        let (h_cnt, h_der) = horizontal_morph_grid(&edges, &templates, &grid_masses, target_m)
            .expect("horizontal_morph_grid");
        let h_sum: f64 = h_cnt.iter().sum();
        assert!(
            (h_sum - exp_norm).abs() < 1e-12,
            "horizontal_morph_grid norm conservation failed at m={target_m}: {h_sum} vs {exp_norm}"
        );
        assert_eq!(
            count_local_peaks(&h_cnt),
            1,
            "horizontal_morph_grid must produce a single unimodal peak at m={target_m}"
        );
        let (h_mean, h_rms) = hist_mean_rms(&h_cnt);
        assert!(
            (h_mean - target_m).abs() < 0.05,
            "horizontal mean {h_mean:.4} vs {target_m}"
        );
        assert!(
            (h_rms - exp_sig).abs() < 0.15,
            "horizontal RMS {h_rms:.4} vs {exp_sig}"
        );

        // Central FD derivative parity < 1e-6
        let dm = 1e-5;
        let hp = horizontal_morph_grid(&edges, &templates, &grid_masses, target_m + dm)
            .expect("+dm")
            .0;
        let hm = horizontal_morph_grid(&edges, &templates, &grid_masses, target_m - dm)
            .expect("-dm")
            .0;
        for b in 0..n_bins {
            let fd = (hp[b] - hm[b]) / (2.0 * dm);
            assert!(
                (h_der[b] - fd).abs() < 1e-6 * fd.abs().max(1.0),
                "horizontal_morph_grid deriv mismatch at m={target_m} bin {b}: analytic={}, fd={fd}",
                h_der[b]
            );
        }

        // 2. Moment morphing (`moment_morph_1d`) across all 5 MomentMorphMode variants
        let modes = [
            MomentMorphMode::Linear,
            MomentMorphMode::NonLinear,
            MomentMorphMode::NonLinearPosFractions,
            MomentMorphMode::NonLinearLinFractions,
            MomentMorphMode::SineLinear,
        ];
        for mode in modes {
            let (m_cnt, m_der) = moment_morph_1d(&edges, &templates, &grid_masses, target_m, mode)
                .expect("moment_morph_1d");
            let m_sum: f64 = m_cnt.iter().sum();
            let mode_exp_norm = if mode == MomentMorphMode::NonLinearPosFractions {
                // NonLinearPosFractions renormalizes non-negative Lagrange weights for mixture & norm:
                // at m=112.5: L = [3/8, 3/4, -1/8] -> pos = [1/3, 2/3, 0]; at m=137.5: [0, 2/3, 1/3].
                if (target_m - 112.5).abs() < 1e-9 {
                    (1.0 / 3.0) * 100.0 + (2.0 / 3.0) * 110.0
                } else {
                    (2.0 / 3.0) * 110.0 + (1.0 / 3.0) * 120.0
                }
            } else if mode == MomentMorphMode::SineLinear {
                // RooFit SineLinear uses s = sin(pi/2 * t) = sqrt(0.5) at midpoint t = 0.5 (EXT-41).
                let s = std::f64::consts::FRAC_1_SQRT_2;
                if (target_m - 112.5).abs() < 1e-9 {
                    (1.0 - s) * 100.0 + s * 110.0
                } else {
                    (1.0 - s) * 110.0 + s * 120.0
                }
            } else {
                exp_norm
            };
            assert!(
                (m_sum - mode_exp_norm).abs() < 1e-12,
                "moment_morph_1d({mode:?}) norm conservation failed at m={target_m}: {m_sum} vs {mode_exp_norm}"
            );
            // Also verify exact constant-norm conservation (< 1e-12) across ALL 5 modes on unit-integral PDFs
            let unit_templates: Vec<Vec<f64>> = grid_masses
                .iter()
                .map(|&m| make_gauss_template(m, true_sigma(m), 100.0))
                .collect();
            let (u_cnt, _) = moment_morph_1d(&edges, &unit_templates, &grid_masses, target_m, mode)
                .expect("unit-norm moment_morph_1d");
            assert!(
                (u_cnt.iter().sum::<f64>() - 100.0).abs() < 1e-12,
                "moment_morph_1d({mode:?}) constant-norm conservation failed"
            );
            assert_eq!(
                count_local_peaks(&m_cnt),
                1,
                "moment_morph_1d({mode:?}) must be single-peaked at m={target_m}"
            );
            let (m_mean, m_rms) = hist_mean_rms(&m_cnt);
            let (mode_exp_mean, mode_exp_sig) = if mode == MomentMorphMode::SineLinear {
                let s = std::f64::consts::FRAC_1_SQRT_2;
                let (m_lo, m_hi) = if (target_m - 112.5).abs() < 1e-9 {
                    (100.0, 125.0)
                } else {
                    (125.0, 150.0)
                };
                let em = (1.0 - s) * m_lo + s * m_hi;
                let es = (1.0 - s) * true_sigma(m_lo) + s * true_sigma(m_hi);
                (em, es)
            } else {
                (target_m, exp_sig)
            };
            assert!(
                (m_mean - mode_exp_mean).abs() < 0.05,
                "moment_morph_1d({mode:?}) mean {m_mean:.4} vs {mode_exp_mean}"
            );
            assert!(
                (m_rms - mode_exp_sig).abs() < 0.15,
                "moment_morph_1d({mode:?}) RMS {m_rms:.4} vs {mode_exp_sig}"
            );
            let mp = moment_morph_1d(&edges, &templates, &grid_masses, target_m + dm, mode)
                .expect("+dm")
                .0;
            let mm = moment_morph_1d(&edges, &templates, &grid_masses, target_m - dm, mode)
                .expect("-dm")
                .0;
            for b in 0..n_bins {
                let fd = (mp[b] - mm[b]) / (2.0 * dm);
                assert!(
                    (m_der[b] - fd).abs() < 1e-6 * fd.abs().max(1.0),
                    "moment_morph_1d({mode:?}) deriv mismatch at m={target_m} bin {b}: analytic={}, fd={fd}",
                    m_der[b]
                );
            }
        }
    }

    // Verify true RMS scaling (sigma_mid = 8.0 vs Combine's broken variance-ratio sqrt(80) = 8.944)
    let narrow = make_gauss_template(110.0, 4.0, 100.0);
    let wide = make_gauss_template(150.0, 12.0, 100.0);
    let (mid_mom, _) = moment_morph_1d(
        &edges,
        &[&narrow, &wide],
        &[110.0, 150.0],
        130.0,
        MomentMorphMode::Linear,
    )
    .expect("wide-ratio moment morph");
    let (mid_mean, mid_rms) = hist_mean_rms(&mid_mom);
    assert!((mid_mean - 130.0).abs() < 0.05);
    assert!(
        (mid_rms - 8.0).abs() < 0.15,
        "true RMS interpolation expected ~8.0 (NOT Combine's variance-ratio 8.94), got {mid_rms:.4}"
    );

    // Adversarial non-uniform bin widths + interior zero bins in horizontal_morph_grid
    let var_edges = [0.0, 1.0, 3.0, 4.0, 7.0, 10.0, 15.0];
    let var_h0 = [10.0, 30.0, 0.0, 20.0, 5.0, 0.0];
    let var_h1 = [0.0, 5.0, 15.0, 0.0, 35.0, 25.0];
    let (v_cnt, v_der) =
        horizontal_morph_grid(&var_edges, &[&var_h0[..], &var_h1[..]], &[0.0, 1.0], 0.37)
            .expect("variable-width zero-bin horizontal morph");
    let expected_var_norm = (1.0 - 0.37) * 65.0 + 0.37 * 80.0;
    assert!((v_cnt.iter().sum::<f64>() - expected_var_norm).abs() < 1e-12);
    let vp = horizontal_morph_grid(
        &var_edges,
        &[&var_h0[..], &var_h1[..]],
        &[0.0, 1.0],
        0.37 + 1e-6,
    )
    .expect("+")
    .0;
    let vm = horizontal_morph_grid(
        &var_edges,
        &[&var_h0[..], &var_h1[..]],
        &[0.0, 1.0],
        0.37 - 1e-6,
    )
    .expect("-")
    .0;
    for b in 0..6 {
        let fd = (vp[b] - vm[b]) / 2e-6;
        assert!(
            (v_der[b] - fd).abs() < 1e-5 * fd.abs().max(1.0),
            "variable-width horizontal_morph deriv bin {b}: analytic={}, fd={fd}",
            v_der[b]
        );
    }

    // ------------------------------------------------------------------------
    // Part B: Spline1D (all 5 kinds) cubic reproduction, derivs & extrapolation
    // ------------------------------------------------------------------------
    let cubic = |x: f64| 0.25 * x.powi(3) - 1.1 * x.powi(2) + 1.7 * x - 0.5;
    let cubic_d1 = |x: f64| 0.75 * x.powi(2) - 2.2 * x + 1.7;
    let cubic_d2 = |x: f64| 1.5 * x - 2.2;

    let xs = [-2.0_f64, -0.7, 0.3, 1.5, 2.8, 4.0];
    let ys: Vec<f64> = xs.iter().map(|&x| cubic(x)).collect();

    let all_kinds = [
        Spline1DKind::CubicNatural,
        Spline1DKind::CubicClamped(cubic_d1(xs[0]), cubic_d1(xs[xs.len() - 1])),
        Spline1DKind::CubicNotAKnot,
        Spline1DKind::Akima,
        Spline1DKind::Pchip,
    ];

    for kind in all_kinds {
        let sp = Spline1D::new(&xs, &ys, kind).expect("Spline1D::new");
        assert_eq!(sp.domain(), (-2.0, 4.0));
        // Exact knot interpolation
        for (&xk, &yk) in xs.iter().zip(&ys) {
            assert!((sp.eval(xk) - yk).abs() < 1e-12, "{kind:?} knot mismatch");
        }
        // Exact cubic reproduction for Clamped & NotAKnot
        if matches!(
            kind,
            Spline1DKind::CubicClamped(_, _) | Spline1DKind::CubicNotAKnot
        ) {
            for &q in &[-1.4, -0.2, 0.9, 2.1, 3.5] {
                let (v, d1) = sp.eval_and_deriv(q);
                let d2 = sp.eval_deriv2(q);
                assert!(
                    (v - cubic(q)).abs() < 1e-12,
                    "{kind:?} cubic val mismatch at {q}"
                );
                assert!(
                    (d1 - cubic_d1(q)).abs() < 1e-12,
                    "{kind:?} cubic d1 mismatch at {q}"
                );
                assert!(
                    (d2 - cubic_d2(q)).abs() < 1e-11,
                    "{kind:?} cubic d2 mismatch at {q}"
                );
            }
        }
        // Central FD parity for eval_and_deriv & eval_deriv2 across ALL 5 kinds
        let h = 1e-6;
        for &q in &[-1.3, 0.8, 2.2, 3.3] {
            let (_, d1) = sp.eval_and_deriv(q);
            let d2 = sp.eval_deriv2(q);
            let fd1 = (sp.eval(q + h) - sp.eval(q - h)) / (2.0 * h);
            let fd2 = (sp.eval_and_deriv(q + h).1 - sp.eval_and_deriv(q - h).1) / (2.0 * h);
            assert!(
                (d1 - fd1).abs() < 1e-6 * d1.abs().max(1.0),
                "{kind:?} d1 FD mismatch at {q}: {d1} vs {fd1}"
            );
            assert!(
                (d2 - fd2).abs() < 1e-5 * d2.abs().max(1.0),
                "{kind:?} d2 FD mismatch at {q}: {d2} vs {fd2}"
            );
        }
    }

    // PCHIP strict monotonicity on step data + extrapolation modes
    let mono_x = [0.0, 1.0, 2.0, 3.0, 4.0];
    let mono_y = [0.0, 0.0, 1.0, 1.0, 1.0];
    let pchip = Spline1D::new(&mono_x, &mono_y, Spline1DKind::Pchip).expect("pchip");
    let mut prev = -1.0;
    for i in 0..=400 {
        let x = 0.01 * i as f64;
        let v = pchip.eval(x);
        assert!(
            v >= prev - 1e-15 && v <= 1.0 + 1e-15,
            "PCHIP overshoot at x={x}: {v}"
        );
        prev = v;
    }
    let sp_clamp = Spline1D::new(&xs, &ys, Spline1DKind::CubicNotAKnot)
        .expect("clamp")
        .with_extrapolation(Extrapolation::Clamp);
    assert_eq!(sp_clamp.eval_and_deriv(5.5), (ys[ys.len() - 1], 0.0));
    let sp_poly = Spline1D::new(&xs, &ys, Spline1DKind::CubicNotAKnot)
        .expect("poly")
        .with_extrapolation(Extrapolation::Polynomial);
    assert!((sp_poly.eval(5.5) - cubic(5.5)).abs() < 1e-10);

    // ------------------------------------------------------------------------
    // Part C: SplineND 2D & 3D RBF analytic gradient parity (< 1e-7)
    // ------------------------------------------------------------------------
    let kernels = [
        RbfKernel::ThinPlate,
        RbfKernel::Multiquadric(1.2),
        RbfKernel::Gaussian(1.6),
        RbfKernel::Cubic,
    ];

    // 2D grid (16 points)
    let mut pts_2d = Vec::new();
    let mut vals_2d = Vec::new();
    for ix in 0..4 {
        for iy in 0..4 {
            let x = 100.0 + 25.0 * ix as f64;
            let y = 0.2 + 0.3 * iy as f64;
            pts_2d.push(vec![x, y]);
            vals_2d.push((0.01 * x).sin() * y.cos() + 0.002 * x * y);
        }
    }
    // 3D grid (27 points)
    let mut pts_3d = Vec::new();
    let mut vals_3d = Vec::new();
    for ix in 0..3 {
        for iy in 0..3 {
            for iz in 0..3 {
                let x = -1.0 + ix as f64;
                let y = 10.0 + 5.0 * iy as f64;
                let z = 0.5 + 0.4 * iz as f64;
                pts_3d.push(vec![x, y, z]);
                vals_3d.push(x * x + 0.05 * y * z + (x * z).sin());
            }
        }
    }

    for kernel in kernels {
        let sp2 = SplineND::with_options(&pts_2d, &vals_2d, kernel, SplineNDOptions::default())
            .expect("SplineND 2D");
        assert_eq!(sp2.ndim(), 2);
        assert_eq!(sp2.n_points(), 16);
        for (pt, &val) in pts_2d.iter().zip(&vals_2d) {
            assert!(
                (sp2.eval(pt) - val).abs() < 1e-9,
                "SplineND 2D({kernel:?}) node mismatch"
            );
        }
        let q2 = [137.5, 0.62];
        let (_, g2) = sp2.eval_and_grad(&q2);
        let h2 = [1e-5, 1e-6];
        for d in 0..2 {
            let mut qp = q2;
            let mut qm = q2;
            qp[d] += h2[d];
            qm[d] -= h2[d];
            let fd = (sp2.eval(&qp) - sp2.eval(&qm)) / (2.0 * h2[d]);
            assert!(
                (g2[d] - fd).abs() < 1e-7 * g2[d].abs().max(1.0),
                "SplineND 2D({kernel:?}) grad[{d}] mismatch: analytic={}, fd={fd}",
                g2[d]
            );
        }

        let sp3 = SplineND::new(&pts_3d, &vals_3d, kernel).expect("SplineND 3D");
        assert_eq!(sp3.ndim(), 3);
        assert_eq!(sp3.n_points(), 27);
        let q3 = [0.25, 16.2, 0.83];
        let (_, g3) = sp3.eval_and_grad(&q3);
        let h3 = [1e-6, 1e-5, 1e-6];
        for d in 0..3 {
            let mut qp = q3;
            let mut qm = q3;
            qp[d] += h3[d];
            qm[d] -= h3[d];
            let fd = (sp3.eval(&qp) - sp3.eval(&qm)) / (2.0 * h3[d]);
            assert!(
                (g3[d] - fd).abs() < 1e-7 * g3[d].abs().max(1.0),
                "SplineND 3D({kernel:?}) grad[{d}] mismatch: analytic={}, fd={fd}",
                g3[d]
            );
        }
    }
}

// ============================================================================
// Suite 6: HTML Dashboards + Card Tools (Prune/AutoRebin/CSV) + Hygiene Audit
// ============================================================================

#[test]
fn oracle_w4_o6_html_dashboards_card_tools_and_hygiene_audit() {
    // ------------------------------------------------------------------------
    // Part A: prune_uncertainties -> Model::new -> fit -> global_observable_impacts
    //         -> render_analysis_report_html + render_datacard_viewer_html +
    //            render_covariance_viewer_html
    // ------------------------------------------------------------------------
    let raw_card = parse(
        "cms_preapproval.txt",
        r#"
imax 2
jmax 2
kmax *
---------------
bin          sr_cat1   sr_cat2
observation  34        26
---------------
bin          sr_cat1   sr_cat1   sr_cat1   sr_cat2   sr_cat2   sr_cat2
process      sig       bkg       zero_bkg  sig       bkg       zero_bkg
process      0         1         2         0         1         2
rate         8.5       21.0      0.0       6.5       18.0      0.0
---------------
lumi         lnN 1.035  1.035  1.035  1.035  1.035  1.035
jes          lnN 0.93/1.09 0.95/1.06 - 0.92/1.10 0.96/1.05 -
tiny_noise   lnN 1.001  1.002  -      0.999/1.001 1.001 -
"#,
    )
    .expect("parse cms_preapproval.txt");

    let prune_opts = PruneOptions::default()
        .with_min_lnn_effect(0.005)
        .with_drop_empty_systematics(true)
        .with_drop_zero_rate_backgrounds(true)
        .with_min_rate(0.0);
    let (pruned_card, prune_report) = prune_uncertainties(&raw_card, &prune_opts);
    assert!(prune_report
        .dropped_systematics
        .contains(&"tiny_noise".to_string()));
    assert!(prune_report
        .dropped_processes
        .contains(&"zero_bkg".to_string()));
    assert_eq!(prune_report.kmax_before, 3);
    assert_eq!(prune_report.kmax_after, 2);
    assert_eq!(prune_report.jmax_before, 2);
    assert_eq!(prune_report.jmax_after, 1);
    assert_eq!(pruned_card.cells.len(), 4);
    assert!(prune_report.summary().contains("tiny_noise"));

    // Verify rate = -1 shape sentinel is NEVER dropped even with drop_zero_rate_backgrounds = true
    let shape_sentinel_card = parse(
        "shape_sentinel.txt",
        r#"
imax 1
jmax 2
kmax 1
shapes * * h.root $CHANNEL/$PROCESS
bin          sr
observation  -1
bin          sr    sr    sr
process      sig   bkg   dead_bkg
process      0     1     2
rate         -1    -1    0.0
lumi  lnN    1.05  1.05  1.05
"#,
    )
    .expect("parse shape_sentinel");
    let (pruned_sentinel, rep_sentinel) = prune_uncertainties(&shape_sentinel_card, &prune_opts);
    assert_eq!(pruned_sentinel.cells.len(), 2);
    assert!(pruned_sentinel.cells.iter().any(|(_, p)| p == "bkg"));
    assert_eq!(rep_sentinel.dropped_processes, vec!["dead_bkg".to_string()]);

    let model = Model::new(&pruned_card, None).expect("build pruned model");
    let fit_res = fit(&model, &[], None, &quiet).expect("fit pruned model");
    assert!(fit_res.converged);

    let gimp = global_observable_impacts_from_fit(&model, &fit_res, "r")
        .expect("global_observable_impacts_from_fit");
    assert!(gimp.closure_residual < 1e-8);
    let prof_impacts = impacts(&model, -2.0, &[], None, &quiet).expect("profile impacts");
    let pull_table = PullTable::from_fit(&model, &fit_res, PullDef::RelDiffAsymErrs, Some("r"));
    let lim = limits(&model, 0.95, false, true, &quiet).expect("limits");
    let sig = significance(&model, false, 1.0, &quiet);

    let xss_title = r#"CMS Run-3 </script><script>alert("xss")</script> & <img src=x>"#;
    let adversarial_svg = r#"<svg viewBox="0 0 100 50"><script>window.pwned=1;</script><rect width="100" height="50"/></svg>"#;

    let report = HtmlAnalysisReport {
        title: xss_title.to_string(),
        subtitle: Some("Wave 4 Oracle End-to-End Dashboard".to_string()),
        blind: false,
        card: Some(pruned_card.clone()),
        model: Some(model.clone()),
        fit: Some(fit_res.clone()),
        pulls: Some(pull_table),
        impacts: Some(prof_impacts),
        limits: Some(lim),
        significance: Some(sig),
        scans: vec![HtmlScanSeries {
            label: "Total".to_string(),
            poi_name: "r".to_string(),
            points: vec![(0.5, 2.2), (1.0, 0.3), (1.5, 0.0), (2.0, 0.8), (2.5, 3.1)],
            interval_68: Some((1.1, 1.9)),
            interval_95: Some((0.7, 2.3)),
        }],
        envelope: None,
        gof: None,
        svg_plots: vec![HtmlSvgPlot {
            title: "Signal Fit </script><script>bad()</script>".to_string(),
            caption: Some("Sanitized inline SVG".to_string()),
            svg: adversarial_svg.to_string(),
        }],
        notes: vec![
            prune_report.summary(),
            gimp.summary_table(None),
            "Adversarial note </script><script>evilNote()</script>".to_string(),
        ],
    };

    let report_html = render_analysis_report_html(&report);
    let dc_html = render_datacard_viewer_html(&pruned_card, Some(&model), xss_title);
    let cov_html = render_covariance_viewer_html(&fit_res.names, &fit_res.covariance, xss_title);

    for (label, html) in [
        ("analysis_report", &report_html),
        ("datacard_viewer", &dc_html),
        ("covariance_viewer", &cov_html),
    ] {
        let lower = html.to_ascii_lowercase();
        assert!(
            html.starts_with("<!DOCTYPE html>"),
            "{label}: missing HTML5 doctype"
        );
        assert!(
            lower.contains("<html")
                && lower.contains("</html>")
                && lower.contains("<head>")
                && lower.contains("</head>")
                && lower.contains("<body>")
                && lower.contains("</body>"),
            "{label}: invalid HTML5 structure"
        );
        // Zero external http:// or https:// CDN links!
        assert!(
            !lower.contains("http://") && !lower.contains("https://"),
            "{label}: found forbidden external http(s):// URL!"
        );
        // Proper <script>/</script> sanitization: exactly ONE legitimate inline <script> block!
        assert_eq!(
            lower.matches("<script").count(),
            1,
            "{label}: unexpected <script tag count (XSS injection or unsanitized SVG!)"
        );
        assert_eq!(
            lower.matches("</script>").count(),
            1,
            "{label}: unexpected </script> tag count (script breakout!)"
        );
        assert!(
            !html.contains("<script>alert") && !html.contains("window.pwned"),
            "{label}: unsanitized script payload leaked!"
        );
        assert!(
            html.contains("\\u003c/script\\u003e"),
            "{label}: expected escaped JSON script terminator"
        );
    }
    // Verify real data is embedded
    assert!(report_html.contains("sr_cat1") && report_html.contains("sr_cat2"));
    assert!(report_html.contains("Global-Observable Impacts on r"));
    // VAL-22: sanitized SVGs are embedded as non-scripting base64 <img src="data:image/svg+xml;base64,...">
    assert!(report_html.contains("data:image/svg+xml;base64,"));
    assert!(
        !report_html.contains("<rect width=\"100\" height=\"50\"/>"),
        "SVG should be base64-encoded inside <img>, not raw inline SVG"
    );
    assert!(dc_html.contains("sr_cat1") && dc_html.contains("jes"));
    assert!(cov_html.contains("lumi") && cov_html.contains("jes"));

    // ------------------------------------------------------------------------
    // Part B: auto_rebin_histogram + apply_rebin_map exact conservation & CSV/JSON
    // ------------------------------------------------------------------------
    let h_edges: Vec<f64> = (0..=10).map(|i| 100.0 + 20.0 * i as f64).collect();
    let bkg_counts = [120.0, 95.0, 62.0, 38.0, 21.0, 9.0, 4.0, 1.5, 0.0, 0.5];
    let bkg_sumw2 = [144.0, 110.0, 75.0, 48.0, 30.0, 16.0, 8.0, 3.2, 0.0, 1.2];
    let sig_counts = [0.2, 0.8, 2.5, 6.0, 11.0, 9.5, 5.0, 2.1, 0.4, 0.1];
    let sig_sumw2 = [0.04, 0.16, 0.5, 1.2, 2.2, 1.9, 1.0, 0.42, 0.08, 0.02];

    let total_bkg_c: f64 = bkg_counts.iter().sum();
    let total_bkg_s2: f64 = bkg_sumw2.iter().sum();
    let total_sig_c: f64 = sig_counts.iter().sum();
    let total_sig_s2: f64 = sig_sumw2.iter().sum();

    for direction in [
        MergeDirection::HighToLow,
        MergeDirection::LowToHigh,
        MergeDirection::LowestContentFirst,
    ] {
        let ropts = AutoRebinOptions::default()
            .with_min_yield(5.0)
            .with_max_rel_err(0.30)
            .with_min_bins(1)
            .with_direction(direction);
        let reb_bkg = auto_rebin_histogram(&h_edges, &bkg_counts, &bkg_sumw2, &ropts)
            .expect("auto_rebin_histogram");
        assert!(
            reb_bkg.all_pass(&ropts),
            "{direction:?}: rebinned histogram did not pass opts"
        );
        assert!(reb_bkg.n_bins() < bkg_counts.len());
        assert!((reb_bkg.total_count() - total_bkg_c).abs() < 1e-12);
        assert!((reb_bkg.total_sumw2() - total_bkg_s2).abs() < 1e-12);

        let reb_sig = apply_rebin_map(&h_edges, &sig_counts, &sig_sumw2, &reb_bkg.merge_map)
            .expect("apply_rebin_map");
        assert_eq!(reb_sig.edges, reb_bkg.edges);
        assert_eq!(reb_sig.groups, reb_bkg.groups);
        assert!((reb_sig.total_count() - total_sig_c).abs() < 1e-12);
        assert!((reb_sig.total_sumw2() - total_sig_s2).abs() < 1e-12);
    }

    // Tidy CSV & JSON DataFrame exports
    let csv = card_to_csv(&pruned_card);
    let csv_lines: Vec<&str> = csv.lines().collect();
    assert_eq!(csv_lines.len(), 1 + pruned_card.cells.len());
    assert!(csv_lines[0].starts_with("channel,process,"));
    assert!(csv.contains("sr_cat1,sig,"));

    let recs_json = card_to_records_json(&pruned_card);
    let recs: Vec<Value> = serde_json::from_str(&recs_json).expect("valid records JSON");
    assert_eq!(recs.len(), pruned_card.cells.len());
    assert_eq!(recs[0]["channel"], "sr_cat1");
    assert_eq!(recs[0]["process"], "sig");
    assert_eq!(recs[0]["is_signal"], true);

    // ------------------------------------------------------------------------
    // Part C: Static Hygiene Audit across all 11 Wave 4 src/ files + Python bindings
    // ------------------------------------------------------------------------
    let root = Path::new(env!("CARGO_MANIFEST_DIR"));
    assert!(root.join("bindings/python/Cargo.toml").is_file());
    assert!(root.join("bindings/python/pyproject.toml").is_file());

    let wave4_files = [
        "src/krylov.rs",
        "src/global_impacts.rs",
        "src/hs3.rs",
        "src/simplified.rs",
        "src/morph.rs",
        "src/bayesian.rs",
        "src/gof_extra.rs",
        "src/ccc.rs",
        "src/exotic_pdfs.rs",
        "src/html_viewer.rs",
        "src/cards/tools.rs",
        "bindings/python/src/lib.rs",
    ];
    for rel in wave4_files {
        let content =
            std::fs::read_to_string(root.join(rel)).unwrap_or_else(|e| panic!("read {rel}: {e}"));
        let prod_lines = content
            .lines()
            .take_while(|line| !line.trim_start().starts_with("#[cfg(test)]"));
        for (line_no, line) in prod_lines.enumerate() {
            let code = line.split("//").next().unwrap_or("");
            assert!(
                !code.contains("unsafe ") && !code.contains("unsafe{"),
                "hygiene audit: found `unsafe` in {rel}:L{}",
                line_no + 1
            );
            assert!(
                !code.contains(".unwrap("),
                "hygiene audit: found `.unwrap(` in {rel}:L{}",
                line_no + 1
            );
            assert!(
                !code.contains(".expect("),
                "hygiene audit: found `.expect(` in {rel}:L{}",
                line_no + 1
            );
        }
    }
}
