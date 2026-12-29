//! v2.1 Model Kernel & AD Scratch integration tests:
//!
//! - `PROP-02`: `LnnGroups` signature-group compression (bitwise-identical forward NLL &
//!   `cell_coeffs`, `< 1e-13` relative grad/HVP parity, `-0.0` canonicalization, zero-rate
//!   skipping, ratio gate `<= 0.7`, `structure_mut()` cache invalidation, and `signal_grid`
//!   rebuilding).
//! - `PROP-07`: `DualScratch`, `eval_dual_with_scratch`, `eval_dual_with_data`,
//!   `eval_dual_with_data_and_scratch`, parallel `exact_hessian*` bit-reproducibility across
//!   rayon thread counts, and serial scratch reuse in `krylov` and `signal_grid`.
//! - `PROP-03`: `KinkKind`, `KinkSite`, `Model::kink_report`, and `Model::kink_report_with_data`
//!   covering every `KinkKind` variant including the bifurcated `alpha param 0.0 -0.5/+1.5`
//!   kink reproducer.

use std::path::{Path, PathBuf};

use hep_combine::datacard;
use hep_combine::differentiable::expected_significance_gradient;
use hep_combine::exotic_pdfs::ExoticConstraint;
use hep_combine::fit::fit;
use hep_combine::formula;
use hep_combine::krylov::{
    self, exact_hessian, exact_hessian_full, exact_hessian_with_data, fit_krylov, hinv_solve,
    KrylovOptions,
};
use hep_combine::model::{
    KinkKind, KinkSite, McStatModel, Model, Morph, Template, TemplateMode, YieldScale,
};
use hep_combine::signal_grid::{apply_signal_point, SignalPointSpec};
use hep_combine::{load, quiet};

fn repo_path(rel: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join(rel)
}

fn load_example(rel: &str) -> Model {
    let abs = repo_path(rel);
    load(abs.to_str().expect("UTF-8 path"), "125", &quiet)
        .unwrap_or_else(|e| panic!("failed to load {rel}: {e}"))
        .1
}

fn parse_model(text: &str) -> Model {
    let card = datacard::parse("inline.txt", text).expect("parse inline card");
    Model::new(&card, None).expect("build inline model")
}

/// Produce an ungrouped twin of `model` with identical structure by invalidating `lnn_groups`
/// through `structure_mut()` without mutating any field.
fn ungrouped_clone(model: &Model) -> Model {
    let mut m = model.clone();
    let _ = m.structure_mut();
    assert!(m.lnn_groups().is_none());
    m
}

fn assert_vec_rel_close(label: &str, actual: &[f64], expected: &[f64], rel_tol: f64) {
    assert_eq!(actual.len(), expected.len(), "{label}: length mismatch");
    let scale = expected
        .iter()
        .copied()
        .map(f64::abs)
        .fold(1.0_f64, f64::max);
    for (i, (&a, &e)) in actual.iter().zip(expected).enumerate() {
        assert!(
            a.is_finite() && e.is_finite(),
            "{label}[{i}]: non-finite actual={a} expected={e}"
        );
        let diff = (a - e).abs();
        let bound = rel_tol * e.abs().max(scale * 1e-12).max(1.0);
        assert!(
            diff <= bound,
            "{label}[{i}]: actual={a:.16e}, expected={e:.16e}, diff={diff:.3e} > bound={bound:.3e}"
        );
    }
}

fn assert_grouped_vs_ungrouped_parity(label: &str, grouped: &Model, params: &[f64], v: &[f64]) {
    assert!(
        grouped.lnn_groups().is_some(),
        "{label}: expected LnnGroups to be active"
    );
    let ungrouped = ungrouped_clone(grouped);

    // 1. Value-only NLL & saturated NLL: bitwise identical
    assert_eq!(
        grouped.nll(params).to_bits(),
        ungrouped.nll(params).to_bits(),
        "{label}: nll must be bitwise identical"
    );
    assert_eq!(
        grouped.nll_saturated(params).to_bits(),
        ungrouped.nll_saturated(params).to_bits(),
        "{label}: nll_saturated must be bitwise identical"
    );

    // 2. cell_coeffs: bitwise identical per cell
    let cc_g = grouped.cell_coeffs(params);
    let cc_u = ungrouped.cell_coeffs(params);
    assert_eq!(cc_g.len(), cc_u.len());
    for (c, (&a, &b)) in cc_g.iter().zip(&cc_u).enumerate() {
        assert_eq!(
            a.to_bits(),
            b.to_bits(),
            "{label}: cell_coeffs[{c}] mismatch ({a} vs {b})"
        );
    }

    // 3. nll_and_grad: bitwise identical NLL, < 1e-13 relative grad
    let (nll_g, grad_g) = grouped.nll_and_grad(params);
    let (nll_u, grad_u) = ungrouped.nll_and_grad(params);
    assert_eq!(
        nll_g.to_bits(),
        nll_u.to_bits(),
        "{label}: nll_and_grad.0 must be bitwise identical"
    );
    assert_vec_rel_close(&format!("{label} grad"), &grad_g, &grad_u, 1e-13);

    // 4. eval_dual: bitwise identical NLL, < 1e-13 relative grad and hvp
    let (dnll_g, dgrad_g, hvp_g) = grouped.eval_dual(params, v);
    let (dnll_u, dgrad_u, hvp_u) = ungrouped.eval_dual(params, v);
    assert_eq!(
        dnll_g.to_bits(),
        dnll_u.to_bits(),
        "{label}: eval_dual.0 must be bitwise identical"
    );
    assert_vec_rel_close(&format!("{label} dual grad"), &dgrad_g, &dgrad_u, 1e-13);
    assert_vec_rel_close(&format!("{label} hvp"), &hvp_g, &hvp_u, 1e-13);
}

// ============================================================================
// 1. PROP-02: LnnGroups compression, parity, edge cases, and mutation safety
// ============================================================================

#[test]
fn lnn_groups_scale_500bin_bitwise_nll_and_grad_hvp_parity() {
    let model = load_example("examples/scale_500bin/card.txt");
    let groups = model
        .lnn_groups()
        .expect("scale_500bin must enable LnnGroups compression");
    assert!(
        (groups.grouped_entries as f64) <= 0.7 * (groups.raw_entries as f64),
        "ratio check failed: {} / {}",
        groups.grouped_entries,
        groups.raw_entries
    );
    assert!(
        groups.grouped_entries * 10 < groups.raw_entries,
        "expected >10x lnN compression on scale_500bin, got {} / {}",
        groups.grouped_entries,
        groups.raw_entries
    );

    let n = model.names.len();
    let v: Vec<f64> = (0..n)
        .map(|k| ((k % 7) as f64 - 3.0) * 0.25 + 0.1)
        .collect();

    // Test across interior (|theta|<0.5), upper (theta>=0.5), lower (theta<=-0.5), and mixed regimes
    let mut p_interior = model.initial.clone();
    let mut p_upper = model.initial.clone();
    let mut p_lower = model.initial.clone();
    let mut p_mixed = model.initial.clone();
    for k in 0..model.n_lnn {
        p_interior[k] = 0.15 * ((k % 5) as f64 - 2.0);
        p_upper[k] = 0.6 + 0.1 * (k % 4) as f64;
        p_lower[k] = -0.6 - 0.1 * (k % 4) as f64;
        p_mixed[k] = match k % 3 {
            0 => -0.85,
            1 => 0.22,
            _ => 0.95,
        };
    }
    p_mixed[model.primary_poi()] = 1.35;

    assert_grouped_vs_ungrouped_parity("scale_500bin initial", &model, &model.initial, &v);
    assert_grouped_vs_ungrouped_parity("scale_500bin interior", &model, &p_interior, &v);
    assert_grouped_vs_ungrouped_parity("scale_500bin upper", &model, &p_upper, &v);
    assert_grouped_vs_ungrouped_parity("scale_500bin lower", &model, &p_lower, &v);
    assert_grouped_vs_ungrouped_parity("scale_500bin mixed", &model, &p_mixed, &v);
}

#[test]
fn lnn_groups_quick_demo_bitwise_nll_and_grad_hvp_parity() {
    let model = load_example("examples/quick_demo/card.txt");
    let groups = model
        .lnn_groups()
        .expect("quick_demo must enable LnnGroups compression");
    assert!(groups.grouped_entries < groups.raw_entries);

    let n = model.names.len();
    let v: Vec<f64> = (0..n).map(|k| 0.3 * ((k % 5) as f64 - 1.5)).collect();

    let mut p_mixed = model.initial.clone();
    for (k, slot) in p_mixed.iter_mut().enumerate().take(model.n_lnn) {
        *slot = match k % 3 {
            0 => -0.75,
            1 => 0.27,
            _ => 0.85,
        };
    }
    p_mixed[model.primary_poi()] = 1.4;

    assert_grouped_vs_ungrouped_parity("quick_demo initial", &model, &model.initial, &v);
    assert_grouped_vs_ungrouped_parity("quick_demo mixed", &model, &p_mixed, &v);

    // Also verify under GammaBbLite
    let gamma_model = model.with_mc_stat_model(McStatModel::GammaBbLite);
    assert_grouped_vs_ungrouped_parity("quick_demo gamma mixed", &gamma_model, &p_mixed, &v);
}

#[test]
fn lnn_groups_synthetic_asymmetric_zero_rate_and_neg_zero_canonicalization() {
    let card = "\
imax 4
jmax 2
kmax *
bin         b0   b1   b2   b3
observation 50   60   55   45
bin         b0   b0   b0   b1   b1   b1   b2   b2   b2   b3   b3   b3
process     sig  bkg1 bkg2 sig  bkg1 bkg2 sig  bkg1 bkg2 sig  bkg1 bkg2
process     0    1    2    0    1    2    0    1    2    0    1    2
rate        10   30   0    12   35   15   8    32   0    9    28   14
lumi  lnN   1.02 1.02 1.02 1.02 1.02 1.02 1.02 1.02 1.02 1.02 1.02 1.02
asym  lnN   0.85/1.20 0.92/1.05 0.80/1.30 0.85/1.20 0.92/1.05 1.00/1.00 0.85/1.20 0.92/1.05 0.80/1.30 0.85/1.20 0.92/1.05 1.00/1.00
";
    let mut model = parse_model(card);

    // Explicitly inject +0.0 vs -0.0 in log_hi / log_lo on the two 1.00/1.00 cells (cells 5 & 11)
    {
        let st = model.structure_mut();
        let asym_col = &mut st.lnn[1];
        let pos5 = asym_col.cells.iter().position(|&c| c == 5).expect("cell 5");
        let pos11 = asym_col
            .cells
            .iter()
            .position(|&c| c == 11)
            .expect("cell 11");
        asym_col.log_hi[pos5] = 0.0_f64;
        asym_col.log_lo[pos5] = -0.0_f64;
        asym_col.avg[pos5] = 0.0_f64;
        asym_col.halfdiff[pos5] = 0.0_f64;

        asym_col.log_hi[pos11] = -0.0_f64;
        asym_col.log_lo[pos11] = 0.0_f64;
        asym_col.avg[pos11] = 0.0_f64;
        asym_col.halfdiff[pos11] = -0.0_f64;
    }
    model.rebuild_lnn_groups();

    let groups = model
        .lnn_groups()
        .expect("synthetic card must enable LnnGroups");

    // Zero-rate cells (2 and 8) must be skipped (sentinel u32::MAX)
    assert_eq!(
        groups.cell_group[2],
        u32::MAX,
        "zero-rate cell 2 must be skipped"
    );
    assert_eq!(
        groups.cell_group[8],
        u32::MAX,
        "zero-rate cell 8 must be skipped"
    );

    // Cells 5 and 11 differing only in -0.0 vs +0.0 must canonicalize into the EXACT same group
    assert_ne!(groups.cell_group[5], u32::MAX);
    assert_eq!(
        groups.cell_group[5], groups.cell_group[11],
        "-0.0 and +0.0 must canonicalize to the same signature group"
    );

    // Signal cells (0, 3, 6, 9) share one group; bkg1 cells (1, 4, 7, 10) share one group; bkg2 (5, 11) share one group -> 3 groups total
    assert_eq!(groups.num_groups, 3);

    let v = vec![0.7, -0.4, 1.1];
    for p in [
        vec![0.0, 0.0, 1.0],
        vec![-0.25, 0.35, 1.2],
        vec![0.8, 1.1, 0.9],
        vec![-1.3, -0.9, 1.5],
        vec![0.2, -0.8, 0.7],
    ] {
        assert_grouped_vs_ungrouped_parity("synthetic asym+zero-rate+-0.0", &model, &p, &v);
    }

    // Verify `differentiable::expected_significance_gradient` (which reads `fwd.f_log` including
    // zero-rate cells!) matches grouped vs ungrouped!
    let ungrouped = ungrouped_clone(&model);
    let sig_g = expected_significance_gradient(&model, 1.0).expect("grouped sig grad");
    let sig_u = expected_significance_gradient(&ungrouped, 1.0).expect("ungrouped sig grad");
    assert_vec_rel_close(
        "expected_significance_gradient d_z0_d_rate (incl. zero-rate cells)",
        &sig_g.d_z0_d_rate,
        &sig_u.d_z0_d_rate,
        1e-11,
    );
}

#[test]
fn lnn_groups_disabled_when_compression_ratio_above_threshold() {
    // 2 cells, each with a completely unique signature -> grouped_entries == raw_entries (ratio 1.0 > 0.7)
    let card = "\
imax 1
jmax 1
kmax *
bin b0
observation 100
bin b0 b0
process sig bkg
process 0 1
rate 20 80
s1 lnN 1.10 1.05
";
    let model = parse_model(card);
    assert!(
        model.lnn_groups().is_none(),
        "LnnGroups must stay disabled when grouped_entries > 0.7 * raw_entries"
    );
}

#[test]
fn lnn_groups_mutation_safety_structure_mut_and_signal_grid_rebuild() {
    let base = load_example("examples/quick_demo/card.txt");
    assert!(base.lnn_groups().is_some());

    let mut mutated = base.clone();
    assert!(mutated.lnn_groups().is_some());

    let p: Vec<f64> = (0..base.names.len())
        .map(|k| if k == base.primary_poi() { 1.1 } else { 0.3 })
        .collect();
    let nll_before = base.nll(&p);

    // Mutate lnN via structure_mut(): cache MUST be invalidated immediately (no stale cache!)
    {
        let st = mutated.structure_mut();
        for j in 0..st.lnn[0].log_hi.len() {
            st.lnn[0].log_hi[j] *= 3.0;
            st.lnn[0].log_lo[j] *= 3.0;
            st.lnn[0].avg[j] *= 3.0;
            st.lnn[0].halfdiff[j] *= 3.0;
        }
    }
    assert!(
        mutated.lnn_groups().is_none(),
        "structure_mut() must automatically invalidate lnn_groups"
    );
    assert!(
        base.lnn_groups().is_some(),
        "CoW clone must preserve original model's lnn_groups"
    );
    assert_eq!(base.nll(&p).to_bits(), nll_before.to_bits());

    let nll_after_mut_ungrouped = mutated.nll(&p);
    assert!(
        (nll_after_mut_ungrouped - nll_before).abs() > 1e-3,
        "mutation must immediately change NLL (stale cache detected!)"
    );

    // Rebuilding restores LnnGroups and matches the ungrouped post-mutation NLL bitwise
    mutated.rebuild_lnn_groups();
    assert!(mutated.lnn_groups().is_some());
    assert_eq!(
        mutated.nll(&p).to_bits(),
        nll_after_mut_ungrouped.to_bits(),
        "rebuilt LnnGroups must match mutated ungrouped NLL bitwise"
    );

    // Signal grid `apply_signal_point` with `signal_lnn_overrides` must rebuild fresh LnnGroups
    let grid_card = "\
imax 4
jmax 1
kmax *
bin b0 b1 b2 b3
observation 50 50 50 50
bin b0 b0 b1 b1 b2 b2 b3 b3
process sig bkg sig bkg sig bkg sig bkg
process 0 1 0 1 0 1 0 1
rate 10 40 10 40 10 40 10 40
lumi lnN 1.05 1.05 1.05 1.05 1.05 1.05 1.05 1.05
";
    let grid_base = parse_model(grid_card);
    assert!(grid_base.lnn_groups().is_some());
    let mut spec = SignalPointSpec::new("m500", vec![15.0, 12.0, 9.0, 6.0]);
    spec.signal_lnn_overrides.insert(
        "lumi".into(),
        vec![
            Some((0.90, 1.12)),
            Some((0.90, 1.12)),
            Some((0.90, 1.12)),
            Some((0.90, 1.12)),
        ],
    );
    let point_model = apply_signal_point(&grid_base, &spec).expect("apply_signal_point");
    assert!(
        point_model.lnn_groups().is_some(),
        "signal_grid::apply_signal_point must rebuild LnnGroups"
    );
    let p_grid = vec![0.4, 1.2];
    let v_grid = vec![1.0, -0.5];
    assert_grouped_vs_ungrouped_parity("signal_grid point_model", &point_model, &p_grid, &v_grid);
}

// ============================================================================
// 2. PROP-07: DualScratch, eval_dual_with_data*, parallel bit-reproducibility
// ============================================================================

#[test]
fn dual_scratch_and_eval_dual_with_data_bitwise_parity() {
    // Rich model with shapes, autoMCStats, and asymmetric lnN
    let base = load_example("examples/quick_demo/card.txt");
    for mc_mode in [McStatModel::GaussianBbLite, McStatModel::GammaBbLite] {
        let model = base.with_mc_stat_model(mc_mode);
        let n = model.names.len();
        let mut scratch = model.new_dual_scratch();

        // Reuse the SAME DualScratch across 6 diverse (params, v) evaluations
        for step in 0..6 {
            let params: Vec<f64> = (0..n)
                .map(|k| {
                    if k == model.primary_poi() {
                        0.6 + 0.25 * step as f64
                    } else if k < model.n_lnn {
                        -0.8 + 0.35 * step as f64 + 0.05 * (k % 3) as f64
                    } else {
                        0.85 + 0.08 * step as f64
                    }
                })
                .collect();
            let v: Vec<f64> = (0..n)
                .map(|k| ((k + step) % 5) as f64 * 0.3 - 0.5)
                .collect();

            let (nll_ref, g_ref, hv_ref) = model.eval_dual(&params, &v);
            let (nll_sc, g_sc, hv_sc) = model.eval_dual_with_scratch(&params, &v, &mut scratch);
            let (nll_wd, g_wd, hv_wd) =
                model.eval_dual_with_data(&params, &v, &model.n_obs, &model.gobs, &model.bb_gobs);
            let (nll_wds, g_wds, hv_wds) = model.eval_dual_with_data_and_scratch(
                &params,
                &v,
                &model.n_obs,
                &model.gobs,
                &model.bb_gobs,
                &mut scratch,
            );

            assert_eq!(nll_sc.to_bits(), nll_ref.to_bits());
            assert_eq!(nll_wd.to_bits(), nll_ref.to_bits());
            assert_eq!(nll_wds.to_bits(), nll_ref.to_bits());
            for k in 0..n {
                assert_eq!(g_sc[k].to_bits(), g_ref[k].to_bits());
                assert_eq!(g_wd[k].to_bits(), g_ref[k].to_bits());
                assert_eq!(g_wds[k].to_bits(), g_ref[k].to_bits());
                assert_eq!(hv_sc[k].to_bits(), hv_ref[k].to_bits());
                assert_eq!(hv_wd[k].to_bits(), hv_ref[k].to_bits());
                assert_eq!(hv_wds[k].to_bits(), hv_ref[k].to_bits());
            }

            // Shifted toy DataOverlay must match `model.with_data(...).eval_dual(...)` bitwise
            let toy_n_obs: Vec<f64> = model
                .n_obs
                .iter()
                .enumerate()
                .map(|(j, &x)| (x * 0.9 + (j % 4) as f64).max(1.0))
                .collect();
            let toy_gobs: Vec<f64> = model
                .gobs
                .iter()
                .enumerate()
                .map(|(k, &x)| x + 0.05 * ((k % 3) as f64 - 1.0))
                .collect();
            let toy_bb_gobs: Vec<f64> = model
                .bb_gobs
                .iter()
                .enumerate()
                .map(|(j, &x)| x + 0.04 * ((j % 5) as f64 - 2.0))
                .collect();

            let toy_model = model.with_data(
                Some(toy_n_obs.clone()),
                Some(toy_gobs.clone()),
                Some(toy_bb_gobs.clone()),
            );
            let (tnll_ref, tg_ref, thv_ref) = toy_model.eval_dual(&params, &v);
            let (tnll_ov, tg_ov, thv_ov) = model.eval_dual_with_data_and_scratch(
                &params,
                &v,
                &toy_n_obs,
                &toy_gobs,
                &toy_bb_gobs,
                &mut scratch,
            );
            assert_eq!(tnll_ov.to_bits(), tnll_ref.to_bits());
            for k in 0..n {
                assert_eq!(tg_ov[k].to_bits(), tg_ref[k].to_bits());
                assert_eq!(thv_ov[k].to_bits(), thv_ref[k].to_bits());
            }
        }

        // Invalid slice lengths return NaN cleanly
        let (bad_nll, _, _) = model.eval_dual_with_data_and_scratch(
            &model.initial,
            &vec![0.0; n],
            &[],
            &model.gobs,
            &model.bb_gobs,
            &mut scratch,
        );
        assert!(bad_nll.is_nan());
    }
}

#[test]
fn exact_hessian_rayon_thread_count_bit_reproducible() {
    let model = load_example("examples/scale_500bin/card.txt");
    let mut params = model.initial.clone();
    for (k, slot) in params.iter_mut().enumerate().take(model.n_lnn) {
        *slot = 0.2 * ((k % 5) as f64 - 2.0);
    }
    params[model.primary_poi()] = 1.15;

    let pool1 = rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .build()
        .expect("1-thread pool");
    let pool4 = rayon::ThreadPoolBuilder::new()
        .num_threads(4)
        .build()
        .expect("4-thread pool");

    let ex1 = pool1.install(|| exact_hessian(&model, &params, &[]));
    let ex4 = pool4.install(|| exact_hessian(&model, &params, &[]));

    assert!(ex1.is_finite());
    assert_eq!(ex1.nll.to_bits(), ex4.nll.to_bits());
    assert_eq!(ex1.max_asymmetry.to_bits(), ex4.max_asymmetry.to_bits());
    assert_eq!(ex1.grad.len(), ex4.grad.len());
    for (a, b) in ex1.grad.iter().zip(&ex4.grad) {
        assert_eq!(a.to_bits(), b.to_bits());
    }
    assert_eq!(ex1.matrix.nrows(), ex4.matrix.nrows());
    assert_eq!(ex1.matrix.ncols(), ex4.matrix.ncols());
    for (a, b) in ex1.matrix.iter().zip(ex4.matrix.iter()) {
        assert_eq!(a.to_bits(), b.to_bits());
    }

    let full1 = pool1.install(|| exact_hessian_full(&model, &params));
    let full4 = pool4.install(|| exact_hessian_full(&model, &params));
    for (a, b) in full1.iter().zip(full4.iter()) {
        assert_eq!(a.to_bits(), b.to_bits());
    }

    // Verify exact_hessian_with_data matches with_data bitwise
    let toy_n_obs: Vec<f64> = model.n_obs.iter().map(|&x| (x + 2.0).max(1.0)).collect();
    let toy_gobs: Vec<f64> = model.gobs.iter().map(|&x| x + 0.03).collect();
    let toy_bb_gobs: Vec<f64> = model.bb_gobs.iter().map(|&x| x - 0.02).collect();
    let toy_model = model.with_data(
        Some(toy_n_obs.clone()),
        Some(toy_gobs.clone()),
        Some(toy_bb_gobs.clone()),
    );
    let ex_ov = exact_hessian_with_data(&model, &params, &[], &toy_n_obs, &toy_gobs, &toy_bb_gobs);
    let ex_tw = exact_hessian(&toy_model, &params, &[]);
    assert_eq!(ex_ov.nll.to_bits(), ex_tw.nll.to_bits());
    for (a, b) in ex_ov.matrix.iter().zip(ex_tw.matrix.iter()) {
        assert_eq!(a.to_bits(), b.to_bits());
    }
}

#[test]
fn krylov_fit_and_hinv_solve_scratch_reuse_parity() {
    let model = load_example("examples/quick_demo/card.txt");
    let fd_res = fit(&model, &[], None, &quiet).expect("fit quick_demo");
    let kr_res = fit_krylov(&model, &[], None, &KrylovOptions::default(), &quiet)
        .expect("fit_krylov quick_demo");
    assert!(fd_res.converged && kr_res.converged);
    assert!(
        (fd_res.nll - kr_res.nll).abs() < 1e-8,
        "NLL mismatch: {} vs {}",
        fd_res.nll,
        kr_res.nll
    );

    // PCG solve reusing DualScratch matches exact_hessian inverse
    let mut rhs = vec![0.0; model.names.len()];
    rhs[model.primary_poi()] = 1.0;
    let pcg = hinv_solve(&model, &kr_res.point, &[], &rhs, 1e-10, 500).expect("hinv_solve");
    assert!(pcg.converged && !pcg.negative_curvature);
    let ex = exact_hessian(&model, &kr_res.point, &[]);
    let inv = ex.matrix.clone().try_inverse().expect("invert exact H");
    let poi_pos = ex.position(model.primary_poi()).unwrap();
    let rel = (pcg.solution[model.primary_poi()] - inv[(poi_pos, poi_pos)]).abs()
        / inv[(poi_pos, poi_pos)].abs();
    assert!(rel < 1e-8, "PCG vs exact H^-1 rel error = {rel:.3e}");
}

// ============================================================================
// 3. PROP-03: Model::kink_report & kink_report_with_data (all 7 KinkKinds)
// ============================================================================

#[test]
fn kink_report_bifurcated_constraint_reproducer_and_ignored() {
    let card = "\
imax 1
jmax 1
kmax *
bin b1
observation 100
bin      b1   b1
process  sig  bkg
process  0    1
rate     10   90
lumi  lnN  1.02 1.02
alpha param 0.0 -0.5/+1.5
bkgscale rateParam b1 bkg (1+0.05*@0) alpha
";
    let mut model = parse_model(card);
    let res = fit(&model, &[], None, &quiet).expect("fit bifurcated reproducer");
    assert!(res.converged);

    let alpha_idx = model.index("alpha").expect("alpha param");
    assert!(
        res.point[alpha_idx].abs() < 1e-7,
        "expected fit to land at alpha=0.0, got {}",
        res.point[alpha_idx]
    );

    // Verify straddling FD fit() vs one-sided exact_hessian kink behavior documented in spec §A.3
    let alpha_free = res.names.iter().position(|n| n == "alpha").unwrap();
    assert!(
        (res.errors[alpha_free] - 0.67082).abs() < 1e-3,
        "FD alpha_err expected ~0.6708, got {}",
        res.errors[alpha_free]
    );
    for (eps, expected_err) in [(1e-9, 1.5_f64), (-1e-9, 0.5_f64)] {
        let mut p = res.point.clone();
        p[alpha_idx] = eps;
        let ex = exact_hessian(&model, &p, &[]);
        let cov = ex.matrix.clone().try_inverse().expect("invert H");
        let pos = ex.position(alpha_idx).unwrap();
        let err = cov[(pos, pos)].sqrt();
        assert!(
            (err - expected_err).abs() < 1e-3,
            "at alpha={eps:+.0e}, expected exact alpha_err~{expected_err}, got {err}"
        );
    }

    // kink_report at the fit point MUST detect BifurcatedConstraint on `alpha`
    let sites = model.kink_report(&res.point, 1e-5);
    let bifur: Vec<&KinkSite> = sites
        .iter()
        .filter(|s| s.kind == KinkKind::BifurcatedConstraint)
        .collect();
    assert_eq!(
        bifur.len(),
        1,
        "expected 1 BifurcatedConstraint, got {sites:?}"
    );
    assert_eq!(bifur[0].name, "alpha");
    assert_eq!(bifur[0].param_index, Some(alpha_idx));
    assert_eq!(bifur[0].bin_index, None);
    assert!(bifur[0].distance <= 1e-5);

    // Moving alpha away clears the kink; shifting gobs via kink_report_with_data re-triggers it
    let mut p_shifted = res.point.clone();
    p_shifted[alpha_idx] = 0.25;
    assert!(
        model
            .kink_report(&p_shifted, 1e-5)
            .iter()
            .all(|s| s.kind != KinkKind::BifurcatedConstraint),
        "away from g_obs should not report BifurcatedConstraint"
    );
    let mut gobs_shifted = model.gobs.clone();
    gobs_shifted[alpha_idx] = 0.25;
    let sites_ov = model.kink_report_with_data(
        &p_shifted,
        &model.n_obs,
        &gobs_shifted,
        &model.bb_gobs,
        1e-5,
    );
    assert!(
        sites_ov
            .iter()
            .any(|s| s.kind == KinkKind::BifurcatedConstraint && s.param_index == Some(alpha_idx)),
        "kink_report_with_data must use passed gobs"
    );

    // Ignoring the constraint suppresses BifurcatedConstraint
    model.ignored_constraints.push(alpha_idx);
    assert!(
        model
            .kink_report(&res.point, 1e-5)
            .iter()
            .all(|s| s.kind != KinkKind::BifurcatedConstraint),
        "ignored_constraints must suppress BifurcatedConstraint"
    );
}

#[test]
fn kink_report_bb_clamp_and_zero_pin_gaussian_and_gamma() {
    let base = load_example("examples/quick_demo/card.txt");

    // 1. GaussianBbLite: clamp via tight bb_bounds + zero-count pin on bin 0
    let mut m_gauss = base.clone();
    m_gauss.bb_bounds[1] = Some((-0.1, 0.1));
    let mut n_obs_g = m_gauss.n_obs.clone();
    // Drive bin 1 strongly up so x_free >> 0.1 (clamped), and set bin 0 n_obs = 0 with large rel_err
    n_obs_g[1] = 10_000.0;
    n_obs_g[0] = 0.0;
    // Boost bin 0 MC error so t_b > sqrt(nu_b) (x_pin > x_int -> pinned at mu = 0)
    {
        let st = m_gauss.structure_mut();
        for c in 0..st.cells.len() {
            if st.cell_bin[c] == 0 {
                st.rel_err[c] = 1.0;
            }
        }
    }
    let sites_g = m_gauss.kink_report_with_data(
        &m_gauss.initial,
        &n_obs_g,
        &m_gauss.gobs,
        &m_gauss.bb_gobs,
        1e-5,
    );
    assert!(
        sites_g
            .iter()
            .any(|s| s.kind == KinkKind::BbClamp && s.bin_index == Some(1) && s.distance == 0.0),
        "expected Gaussian BbClamp on bin 1, got {sites_g:?}"
    );
    assert!(
        sites_g
            .iter()
            .any(|s| s.kind == KinkKind::BbZeroPin && s.bin_index == Some(0) && s.distance == 0.0),
        "expected Gaussian BbZeroPin on bin 0, got {sites_g:?}"
    );

    // 2. GammaBbLite: clamp on bin 1 + beta_g <= 0 zero-pin boundary on bin 0
    let m_gamma = m_gauss.with_mc_stat_model(McStatModel::GammaBbLite);
    let mut bb_gobs_gamma = m_gamma.bb_gobs.clone();
    // With rel_err = 1.0, s = V/T ~ 1..2; setting g = -10 drives beta_g = 1 + g/s < 0
    bb_gobs_gamma[0] = -10.0;
    let sites_gm = m_gamma.kink_report_with_data(
        &m_gamma.initial,
        &n_obs_g,
        &m_gamma.gobs,
        &bb_gobs_gamma,
        1e-5,
    );
    assert!(
        sites_gm
            .iter()
            .any(|s| s.kind == KinkKind::BbClamp && s.bin_index == Some(1)),
        "expected Gamma BbClamp on bin 1, got {sites_gm:?}"
    );
    assert!(
        sites_gm
            .iter()
            .any(|s| s.kind == KinkKind::BbZeroPin && s.bin_index == Some(0)),
        "expected Gamma BbZeroPin on bin 0, got {sites_gm:?}"
    );
}

#[test]
fn kink_report_sum_clamped_floor_and_template_clamp_floor() {
    // 1. SumClampedFloor via max(expr, floor) in formula rateParam and YieldExpr
    let card = "\
imax 1
jmax 1
kmax *
bin b0
observation 50
bin b0 b0
process sig bkg
process 0 1
rate 10 40
x extArg 0.5 [-5,5]
clamped_rp rateParam b0 bkg max(@0,0.2) x
";
    let mut model = parse_model(card);
    let x_idx = model.index("x").unwrap();
    let ye_idx = model
        .add_yield_expr(
            "sum_floor",
            formula::parse("max(@0+@1,1.0)").unwrap(),
            vec![x_idx, model.primary_poi()],
        )
        .unwrap();
    model.structure_mut().cell_yield_scale[0] = YieldScale::Expr(ye_idx);

    // Well above both floors (x = 1.5, r = 1.0 -> x > 0.2, x+r = 2.5 > 1.0): no SumClampedFloor
    let mut p_safe = model.initial.clone();
    p_safe[x_idx] = 1.5;
    p_safe[model.primary_poi()] = 1.0;
    assert!(
        model
            .kink_report(&p_safe, 1e-5)
            .iter()
            .all(|s| s.kind != KinkKind::SumClampedFloor),
        "above floors should not report SumClampedFloor"
    );

    // At/below both floors (x = 0.1 < 0.2, x+r = 0.6 < 1.0): both SumClampedFloor sites fire!
    let mut p_clamped = model.initial.clone();
    p_clamped[x_idx] = 0.1;
    p_clamped[model.primary_poi()] = 0.5;
    let sites = model.kink_report(&p_clamped, 1e-5);
    let floor_names: Vec<&str> = sites
        .iter()
        .filter(|s| s.kind == KinkKind::SumClampedFloor)
        .map(|s| s.name.as_str())
        .collect();
    assert!(
        floor_names.contains(&"clamped_rp") && floor_names.contains(&"sum_floor"),
        "expected both SumClampedFloor sites, got {sites:?}"
    );

    // 2. TemplateClampFloor on a non-log morphed template bin dropping below 1e-9
    // Plus an unmorphed empty bin (h0=0, diff=0, sum=0) that must NOT false-positive.
    let tcard = "\
imax 2
jmax 1
kmax *
bin b0 b1
observation 10 5
bin b0 b0 b1 b1
process sig bkg sig bkg
process 0 1 0 1
rate 10 5 10 5
morph_nuis lnN 1.01 - 1.01 -
";
    let mut tmodel = parse_model(tcard);
    let m_idx = tmodel.index("morph_nuis").unwrap();
    tmodel.structure_mut().templates.push(Template {
        cells: vec![0, 2],
        h0: vec![1.0, 0.0],
        morphs: vec![Morph {
            name: "morph_nuis".into(),
            param: m_idx,
            scale: 1.0,
            region: 1.0,
            diff: vec![2.0, 0.0], // bin 0 moves linearly by x, bin 1 has zero morph
            sum: vec![0.0, 0.0],
        }],
        mode: TemplateMode::Events,
        log: false,
        integral: 1.0,
        err: vec![0.0, 0.0],
    });

    // At morph_nuis = 0.0: bin 0 h_raw = 1.0 (safe), bin 1 has no active morph (no false positive!)
    assert!(
        tmodel
            .kink_report(&tmodel.initial, 1e-5)
            .iter()
            .all(|s| s.kind != KinkKind::TemplateClampFloor),
        "unclamped template + unmorphed zero bin must not emit TemplateClampFloor"
    );

    // At morph_nuis = -1.5: bin 0 h_raw = 1.0 + 0.5*(-1.5)*2.0 = -0.5 < 1e-9 -> TemplateClampFloor!
    let mut p_neg = tmodel.initial.clone();
    p_neg[m_idx] = -1.5;
    let tsites = tmodel.kink_report(&p_neg, 1e-5);
    let tmpl_kinks: Vec<&KinkSite> = tsites
        .iter()
        .filter(|s| s.kind == KinkKind::TemplateClampFloor)
        .collect();
    assert_eq!(
        tmpl_kinks.len(),
        1,
        "expected 1 TemplateClampFloor, got {tsites:?}"
    );
    assert_eq!(tmpl_kinks[0].bin_index, Some(0));
    assert_eq!(tmpl_kinks[0].distance, 0.0);
}

#[test]
fn kink_report_exotic_boundaries_active_bounds_and_serde_roundtrip() {
    let card = "\
imax 1
jmax 1
kmax *
bin b0
observation 100
bin b0 b0
process sig bkg
process 0 1
rate 20 80
p_trg  extArg 0.0 [-10,10]
p_unif extArg 0.0 [-10,10]
p_dfd  extArg 0.0 [-10,10]
p_dfd2 extArg 0.0 [-10,10]
p_const extArg 0.0 [0,5]
scale_all rateParam b0 bkg (1+0.01*(@0+@1+@2+@3+@4)) p_trg,p_unif,p_dfd,p_dfd2,p_const
";
    let mut model = parse_model(card);
    let i_trg = model.index("p_trg").unwrap();
    let i_unif = model.index("p_unif").unwrap();
    let i_dfd = model.index("p_dfd").unwrap();
    let i_dfd2 = model.index("p_dfd2").unwrap();
    let i_const = model.index("p_const").unwrap();
    model.constant.push(i_const);
    let i_poi = model.primary_poi();

    model
        .add_exotic_constraint(ExoticConstraint::TruncatedGauss {
            name: "p_trg".into(),
            param_idx: i_trg,
            mean: 0.0,
            sigma: 1.0,
            lo: -1.5,
            hi: 1.5,
        })
        .unwrap();
    model
        .add_exotic_constraint(ExoticConstraint::Uniform {
            name: "p_unif".into(),
            param_idx: i_unif,
            lo: -2.0,
            hi: 2.0,
        })
        .unwrap();
    model
        .add_exotic_constraint(
            ExoticConstraint::from_combine_dfd("p_dfd", i_dfd, 0.0, 20.0).unwrap(),
        )
        .unwrap();
    model
        .add_exotic_constraint(ExoticConstraint::from_combine_dfd2("p_dfd2", i_dfd2, 20.0).unwrap())
        .unwrap();

    // Interior point (r = 1.0, all exotics at 0.0): no exotic boundaries, no active bounds
    // Note p_const is at its lower bound 0.0, but it is in `model.constant` so it MUST be skipped!
    assert!(model.constant.contains(&i_const));
    let interior_sites = model.kink_report(&model.initial, 1e-5);
    assert!(
        interior_sites.is_empty(),
        "expected no kinks at interior point (constant param must be skipped), got {interior_sites:?}"
    );

    // Place every exotic constraint on a boundary and POI `r` on its lower bound `0.0`
    let mut p_edge = model.initial.clone();
    p_edge[i_trg] = -1.5; // lower trG wall
    p_edge[i_unif] = 2.0 - 5e-6; // within tol of upper unif wall
    p_edge[i_dfd] = 1.0; // upper dFD window edge gobs + 1
    p_edge[i_dfd2] = -1.0; // lower dFD2 window edge -1
    p_edge[i_poi] = 0.0; // active lower bound on free POI

    let edge_sites = model.kink_report(&p_edge, 1e-5);
    for (idx, label) in [
        (i_trg, "trG"),
        (i_unif, "unif"),
        (i_dfd, "dFD"),
        (i_dfd2, "dFD2"),
    ] {
        assert!(
            edge_sites
                .iter()
                .any(|s| s.kind == KinkKind::ExoticConstraintBoundary && s.param_index == Some(idx)),
            "expected ExoticConstraintBoundary for {label}, got {edge_sites:?}"
        );
    }
    assert!(
        edge_sites.iter().any(|s| s.kind == KinkKind::ActiveBound
            && s.param_index == Some(i_poi)
            && s.distance == 0.0),
        "expected ActiveBound on free POI r, got {edge_sites:?}"
    );
    assert!(
        edge_sites
            .iter()
            .all(|s| !(s.kind == KinkKind::ActiveBound && s.param_index == Some(i_const))),
        "constant parameter must never emit ActiveBound"
    );

    // Ignoring `p_trg` suppresses its ExoticConstraintBoundary
    model.ignored_constraints.push(i_trg);
    let ignored_sites = model.kink_report(&p_edge, 1e-5);
    assert!(
        ignored_sites.iter().all(
            |s| !(s.kind == KinkKind::ExoticConstraintBoundary && s.param_index == Some(i_trg))
        ),
        "ignored_constraints must suppress ExoticConstraintBoundary"
    );

    // JSON Serialize/Deserialize round-trip across ALL 7 KinkKind variants
    let all_kinds = vec![
        KinkSite {
            kind: KinkKind::BifurcatedConstraint,
            name: "alpha".into(),
            param_index: Some(0),
            bin_index: None,
            distance: 0.0,
            detail: "bifur".into(),
        },
        KinkSite {
            kind: KinkKind::BbClamp,
            name: "prop_bin0".into(),
            param_index: None,
            bin_index: Some(0),
            distance: 1e-6,
            detail: "bb clamp".into(),
        },
        KinkSite {
            kind: KinkKind::BbZeroPin,
            name: "prop_bin1".into(),
            param_index: None,
            bin_index: Some(1),
            distance: 0.0,
            detail: "bb zero pin".into(),
        },
        KinkSite {
            kind: KinkKind::SumClampedFloor,
            name: "sum_floor".into(),
            param_index: None,
            bin_index: None,
            distance: 0.0,
            detail: "sum floor".into(),
        },
        KinkSite {
            kind: KinkKind::ExoticConstraintBoundary,
            name: "p_trg".into(),
            param_index: Some(1),
            bin_index: None,
            distance: 0.0,
            detail: "trG".into(),
        },
        KinkSite {
            kind: KinkKind::TemplateClampFloor,
            name: "b0/sig".into(),
            param_index: None,
            bin_index: Some(0),
            distance: 0.0,
            detail: "template 1e-9".into(),
        },
        KinkSite {
            kind: KinkKind::ActiveBound,
            name: "r".into(),
            param_index: Some(2),
            bin_index: None,
            distance: 0.0,
            detail: "bound".into(),
        },
    ];
    let json = serde_json::to_string(&all_kinds).expect("serialize KinkSite");
    let decoded: Vec<KinkSite> = serde_json::from_str(&json).expect("deserialize KinkSite");
    assert_eq!(decoded, all_kinds);
}

#[test]
fn krylov_hvp_matches_eval_dual_bitwise() {
    let model = load_example("examples/quick_demo/card.txt");
    let n = model.names.len();
    let p: Vec<f64> = (0..n)
        .map(|k| if k == model.primary_poi() { 1.1 } else { 0.15 })
        .collect();
    let v: Vec<f64> = (0..n).map(|k| ((k % 3) as f64) - 1.0).collect();

    let (nll1, g1, hv1) = krylov::nll_grad_hvp(&model, &p, &v);
    let (nll2, g2, hv2) = model.eval_dual(&p, &v);
    let hv3 = krylov::hvp(&model, &p, &v);
    assert_eq!(nll1.to_bits(), nll2.to_bits());
    for k in 0..n {
        assert_eq!(g1[k].to_bits(), g2[k].to_bits());
        assert_eq!(hv1[k].to_bits(), hv2[k].to_bits());
        assert_eq!(hv3[k].to_bits(), hv2[k].to_bits());
    }
}
