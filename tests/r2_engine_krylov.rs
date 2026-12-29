//! Round 2 Closure Sprint — Engine Covariance, Krylov Preconditioning, Global Impacts,
//! and Diagnostics/MultiDim Polish regression suite:
//!
//! - `EXT-26` + `EXT-16`: Consistent free-block covariance on active bounds across `fit`,
//!   `diagnostics --robust-hesse`, and `krylov-fit` (`B1`, `B1b`), plus rejecting flat free
//!   directions (`B4_flat`).
//! - `EXT-27`: Scale-invariant preconditioned-norm convergence and convergence propagation in
//!   `krylov::hinv_solve`, `poi_covariance_matrix_free`, and `fit_krylov` (`N6_3_6`).
//! - `EXT-24` + `EXT-43.10`: Global impacts on bound-held POIs (non-zero `sigma_r` + impacts +
//!   warning), loud error on non-converged fits, and strict validation of nuisance group members.
//! - `EXT-25`: Pinned zero-count Barlow–Beeston-lite bins reported with exact tangent impacts
//!   in `BB-MC` (matching brute-force shifted-`bb_gobs` refits within <= 2%) and exact quadrature
//!   closure (`< 1e-10`).
//! - `EXT-43.8`: `Model::warnings` exact `bb_gobs`-aware pinning condition (`x_pin > x_int`).
//! - `EXT-43.3`: `nuisances_prefit_res` excludes all POIs (`model.pois`), not just the first.
//! - `EXT-43.2`: `postfit_shapes --freeze` supports `rgx{...}`, `var{...}`, comma-separated
//!   selectors, `prop_bin*`, and `allConstrainedNuisances` with exact Schur-complement conditioning.
//! - `EXT-43.11`: `MultiDimFit --algo impact` discovers deeper global minima on two-minimum cards
//!   and recomputes impacts from the true global minimum with a warning.

use std::path::PathBuf;

use hep_combine::datacard;
use hep_combine::diagnostics::{fit_diagnostics_with, full_covariance, prefit_nuisance_summary};
use hep_combine::fit::fit_with;
use hep_combine::global_impacts::{
    global_observable_impacts, global_observable_impacts_from_fit,
    global_observable_impacts_from_krylov,
};
use hep_combine::krylov::{
    directional_decomposition, fit_krylov, hinv_solve, poi_covariance_matrix_free, KrylovOptions,
};
use hep_combine::multidim::{multi_dim_fit, MultiDimAlgo, MultiDimOptions};
use hep_combine::physics_model::{apply_physics_model, PhysicsModelSpec};
use hep_combine::postfit_shapes::{
    compute_postfit_shapes, condition_covariance, PostFitShapesOptions,
};
use hep_combine::{fit, quiet, Model};

fn load_or_fallback(rel_path: &str, fallback: &str) -> Model {
    let full = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join(rel_path);
    let text = std::fs::read_to_string(&full).unwrap_or_else(|_| fallback.to_string());
    let card = datacard::parse_with_options(
        rel_path,
        &text,
        datacard::ParseOptions {
            allow_no_background: true,
            ..Default::default()
        },
    )
    .expect("parse card");
    Model::new(&card, None).expect("build model")
}

fn parse_model(text: &str) -> Model {
    let card = datacard::parse("inline.txt", text).expect("parse inline card");
    Model::new(&card, None).expect("build inline model")
}

// ============================================================================
// 1. EXT-26 & EXT-16: Free-block covariance on active bounds & flat directions
// ============================================================================

const B1_CARD: &str = "\
imax 3
jmax 3
kmax 0
bin a b d
observation 100 0 50
bin a a b d d
process sig bkgA bkgB sig bkgD
process 0 1 2 0 3
rate 20 30 50 10 5
R rateParam a bkgA 1 [0,5]
R rateParam b bkgB 1 [0,5]
";

const B1B_CARD: &str = "\
imax 4
jmax 4
kmax 0
bin a b d e
observation 100 0 50 0
bin a a b d d e
process sig bkgA bkgB sig bkgD pE
process 0 1 2 0 3 4
rate 20 30 50 10 5 1
R rateParam a bkgA 1 [0,5]
R rateParam b bkgB 1 [0,5]
RE rateParam e pE 1 [0,5]
";

const B4_FLAT_CARD: &str = "\
imax 2
jmax 1
kmax 0
bin a d
observation 100 40
bin a a d
process sig bkg sig
process 0 1 0
rate 20 50 10
R1 rateParam a bkg 1 [0,5]
R2 rateParam a bkg 1 [0,5]
";

#[test]
fn ext26_free_block_covariance_matches_combine_on_b1_and_b1b_and_rejects_b4_flat() {
    let m_b1 = load_or_fallback(
        "research/review/07_external_repro/eng_inputs/cov/B1_boundcorr.txt",
        B1_CARD,
    );
    let m_b1b = load_or_fallback(
        "research/review/07_external_repro/eng_inputs/cov/B1b_boundcorr_plus_empty.txt",
        B1B_CARD,
    );

    // Exact free-block analytical sigma_r with R=0 (and RE=0): ~0.407826
    // Combine v10.3.1 MultiDimFit Hesse gives 0.40541 on BOTH B1 and B1b.
    let combine_hesse_ref = 0.40541_f64;
    let exact_free_block = 0.407826_f64;

    let f_b1 = fit(&m_b1, &[], None, &quiet).expect("fit B1");
    let f_b1b = fit(&m_b1b, &[], None, &quiet).expect("fit B1b");
    assert!(f_b1.converged, "B1 fit failed: {}", f_b1.message);
    assert!(f_b1b.converged, "B1b fit failed: {}", f_b1b.message);
    assert!(f_b1.at_bound.contains(&"R".to_string()));
    assert!(f_b1b.at_bound.contains(&"R".to_string()));
    assert!(f_b1b.at_bound.contains(&"RE".to_string()));

    let r_err = |res: &hep_combine::fit::FitResult| {
        let i = res.names.iter().position(|n| n == "r").unwrap();
        res.errors[i]
    };
    let s_fit_b1 = r_err(&f_b1);
    let s_fit_b1b = r_err(&f_b1b);

    // Bound-held R/RE rows/cols must be zeroed consistently
    let r_bound_idx = f_b1.names.iter().position(|n| n == "R").unwrap();
    assert_eq!(f_b1.errors[r_bound_idx], 0.0);
    assert_eq!(f_b1.covariance[(r_bound_idx, r_bound_idx)], 0.0);

    // diagnostics --robust-hesse on both B1 and B1b
    let d_b1 = fit_diagnostics_with(&m_b1, 0, 1, false, true, &quiet).expect("diag robust B1");
    let d_b1b = fit_diagnostics_with(&m_b1b, 0, 1, false, true, &quiet).expect("diag robust B1b");
    let s_rob_b1 = r_err(&d_b1.fit_s.as_ref().unwrap().result);
    let s_rob_b1b = r_err(&d_b1b.fit_s.as_ref().unwrap().result);

    // krylov-fit on both B1 and B1b
    let k_b1 = fit_krylov(&m_b1, &[], None, &KrylovOptions::default(), &quiet).expect("krylov B1");
    let k_b1b =
        fit_krylov(&m_b1b, &[], None, &KrylovOptions::default(), &quiet).expect("krylov B1b");
    assert!(k_b1.converged && k_b1b.converged);
    let s_kry_b1 = k_b1.poi_error("r").unwrap();
    let s_kry_b1b = k_b1b.poi_error("r").unwrap();

    // All six paths must match Combine (within 1%) and exact free-block (~0.4078), NEVER 0.7558!
    for (label, val) in [
        ("fit B1", s_fit_b1),
        ("fit B1b", s_fit_b1b),
        ("robust-hesse B1", s_rob_b1),
        ("robust-hesse B1b", s_rob_b1b),
        ("krylov-fit B1", s_kry_b1),
        ("krylov-fit B1b", s_kry_b1b),
    ] {
        assert!(
            (val - exact_free_block).abs() / exact_free_block < 5e-3,
            "{label}: sigma_r={val:.6} vs exact free-block {exact_free_block:.6}"
        );
        assert!(
            (val - combine_hesse_ref).abs() / combine_hesse_ref < 0.01,
            "{label}: sigma_r={val:.6} differs > 1% from Combine Hesse {combine_hesse_ref:.5}"
        );
    }
    // B1 and B1b must agree identically on each solver (adding unrelated empty bin RE changes nothing)
    assert!(
        (s_fit_b1 - s_fit_b1b).abs() < 1e-6,
        "fit B1={s_fit_b1} vs B1b={s_fit_b1b}"
    );
    assert!(
        (s_rob_b1 - s_rob_b1b).abs() < 1e-6,
        "robust-hesse B1={s_rob_b1} vs B1b={s_rob_b1b}"
    );
    assert!(
        (s_kry_b1 - s_kry_b1b).abs() < 1e-6,
        "krylov-fit B1={s_kry_b1} vs B1b={s_kry_b1b}"
    );

    // EXT-16 P2 remnant: an exactly flat free direction (B4_flat: R1 * R2 degenerate) MUST NOT
    // report converged = true with an arbitrary huge finite error like 2.66e4!
    let m_flat = load_or_fallback(
        "research/review/07_external_repro/eng_inputs/cov/B4_flat.txt",
        B4_FLAT_CARD,
    );
    let f_flat = fit(&m_flat, &[], None, &quiet).expect("fit B4_flat");
    assert!(
        !f_flat.converged,
        "B4_flat with exact flat direction R1*R2 must NOT report converged=true (errors={:?})",
        f_flat.errors
    );
    assert!(
        f_flat.message.contains("Hessian not positive definite"),
        "unexpected B4_flat message: {}",
        f_flat.message
    );
    assert!(
        f_flat.errors.iter().all(|e| e.is_nan()),
        "B4_flat singular free block must not fabricate finite errors like 2.66e4: {:?}",
        f_flat.errors
    );
}

// ============================================================================
// 2. EXT-27: Krylov preconditioned norm & convergence on extreme scale ratios
// ============================================================================

const N6_3_6_CARD: &str = "\
imax 3
jmax 1
kmax 0
bin x y z
observation 2000 10 10
bin x x y z
process sig bkg sig bkg
process 0 1 0 1
rate 1e6 0.001 1e4 1e-05
R rateParam x bkg 1e6 [0,1e7]
R rateParam z bkg 1e6 [0,1e7]
";

#[test]
fn ext27_krylov_preconditioned_norm_converges_on_n6_3_6_and_checks_convergence() {
    let m = load_or_fallback(
        "research/review/07_external_repro/eng_inputs/cov/N6_3_6.txt",
        N6_3_6_CARD,
    );
    // Exact closed-form error for r ~ 1e-3 correlated (rho = -0.98) with R ~ 1e6:
    // H = [[5.1e8, 0.5], [0.5, 5.1e-10]], det = 0.0101 => (H^-1)_rr = 5.1e-10 / 0.0101 => sigma_r = 0.0002247110356
    let exact_sigma_r = (5.1e-10_f64 / (5.1e8_f64 * 5.1e-10_f64 - 0.25)).sqrt();
    assert!((exact_sigma_r - 0.000224711).abs() < 1e-8);

    // 1. fit_krylov must converge with exact sigma_r (NOT stop at iter 1 with 0.000044!)
    let kf = fit_krylov(&m, &[], None, &KrylovOptions::default(), &quiet).expect("fit_krylov N6");
    assert!(kf.converged, "fit_krylov N6_3_6 failed: {}", kf.message);
    let r_hat_k = kf.value("r").unwrap();
    let sigma_r_k = kf.poi_error("r").unwrap();
    assert!(
        (r_hat_k - 1e-3).abs() < 1e-7,
        "r_hat={r_hat_k}, expected 1e-3"
    );
    assert!(
        (sigma_r_k - exact_sigma_r).abs() / exact_sigma_r < 1e-3,
        "EXT-27 regression: fit_krylov sigma_r={sigma_r_k:.8} vs exact {exact_sigma_r:.8}"
    );

    // 2. Dense fit also converges with exact sigma_r
    let df = fit(&m, &[], None, &quiet).expect("fit N6");
    assert!(df.converged, "dense fit N6_3_6 failed: {}", df.message);
    let r_pos = df.names.iter().position(|n| n == "r").unwrap();
    let sigma_r_d = df.errors[r_pos];
    assert!(
        (sigma_r_d - exact_sigma_r).abs() / exact_sigma_r < 1e-3,
        "dense fit sigma_r={sigma_r_d:.8} vs exact {exact_sigma_r:.8}"
    );

    // 3. Direct hinv_solve & poi_covariance_matrix_free converge in preconditioned norm
    let r_idx = m.index("r").unwrap();
    let mut e_r = vec![0.0; m.names.len()];
    e_r[r_idx] = 1.0;
    let pcg = hinv_solve(&m, &df.point, &[], &e_r, 1e-8, 50).expect("hinv_solve N6");
    assert!(
        pcg.converged && pcg.iterations >= 2,
        "expected >=2 PCG iters and convergence, got iters={} conv={} rel_res={:.3e}",
        pcg.iterations,
        pcg.converged,
        pcg.relative_residual
    );
    let sigma_pcg = pcg.solution[r_idx].sqrt();
    assert!((sigma_pcg - exact_sigma_r).abs() / exact_sigma_r < 1e-6);

    let cov_mf =
        poi_covariance_matrix_free(&m, &df.point, &[], &[r_idx], 1e-8).expect("poi_cov N6");
    assert!((cov_mf[(0, 0)].sqrt() - exact_sigma_r).abs() / exact_sigma_r < 1e-6);

    // 4. Verify hinv_solve with max_iter=1 does NOT falsely report converged on N6_3_6,
    //    and poi_covariance_matrix_free errors on a flat/singular direction (B4_flat R1).
    let pcg_1 = hinv_solve(&m, &df.point, &[], &e_r, 1e-8, 1).expect("hinv_solve 1 iter");
    assert!(
        !pcg_1.converged,
        "1 PCG iteration on correlated 1e9-scale N6_3_6 must NOT report converged (rel_res={:.3e})",
        pcg_1.relative_residual
    );

    let m_flat = load_or_fallback(
        "research/review/07_external_repro/eng_inputs/cov/B4_flat.txt",
        B4_FLAT_CARD,
    );
    let r1_idx = m_flat.index("R1").unwrap();
    let flat_pt = {
        let mut p = m_flat.initial.clone();
        p[m_flat.index("r").unwrap()] = 4.0;
        p[m_flat.index("R1").unwrap()] = 0.6324555320336759;
        p[m_flat.index("R2").unwrap()] = 0.6324555320336759;
        p
    };
    let err = poi_covariance_matrix_free(&m_flat, &flat_pt, &[], &[r1_idx], 1e-8);
    assert!(
        err.is_err(),
        "poi_covariance_matrix_free must return Err along flat direction R1, got {err:?}"
    );
}

// ============================================================================
// 3. EXT-24 & EXT-43.10: Global impacts on bound-held POI & group validation
// ============================================================================

#[test]
fn ext24_global_impacts_bound_held_poi_keeps_poi_warns_and_validates_groups() {
    // Deficit card: r_hat = 0 sits on default bound [0, 20], with lnN nuisances and BB-lite MC stats.
    let card_txt = "\
imax 2
jmax 1
kmax *
bin          ch1   ch2
observation  16    38
bin          ch1   ch1   ch2   ch2
process      sig   bkg   sig   bkg
process      0     1     0     1
rate         8.0   20.0  6.0   40.0
lumi   lnN   1.04  1.04  1.04  1.04
bnorm  lnN   -     1.12  -     1.10
exp_grp group = lumi bnorm
";
    let mut m = parse_model(card_txt);
    m.bb = vec![true, true];
    m.structure_mut().rel_err = vec![0.05, 0.08, 0.06, 0.07];
    let r_idx = m.index("r").unwrap();
    m.bounds[r_idx] = (0.0, 20.0);

    let fres = fit(&m, &[], None, &quiet).expect("dense fit");
    assert!(fres.converged);
    assert_eq!(fres.at_bound, vec!["r".to_string()]);
    assert_eq!(fres.point[r_idx], 0.0);

    let kfit = fit_krylov(&m, &[], None, &KrylovOptions::default(), &quiet).expect("krylov fit");
    assert!(kfit.converged);
    assert_eq!(kfit.at_bound, vec!["r".to_string()]);

    let gi_dense =
        global_observable_impacts_from_fit(&m, &fres, "r").expect("gi from dense fit at bound");
    let gi_krylov =
        global_observable_impacts_from_krylov(&m, &kfit, "r").expect("gi from krylov fit at bound");

    // Reference: unconstrained tangent directly at the same point r = 0 with nothing fixed
    let gi_ref =
        global_observable_impacts(&m, &fres.point, &[], None, "r").expect("gi unconstrained ref");

    for (tag, gi) in [("dense", &gi_dense), ("krylov", &gi_krylov)] {
        assert!(
            gi.poi_error > 0.1,
            "{tag}: bound-held POI must NOT return poi_error = 0 (got {})",
            gi.poi_error
        );
        assert!(
            (gi.poi_error - gi_ref.poi_error).abs() / gi_ref.poi_error < 1e-5,
            "{tag}: poi_error {} vs ref {}",
            gi.poi_error,
            gi_ref.poi_error
        );
        assert!(gi.data_stat > 0.05, "{tag}: data_stat={}", gi.data_stat);
        assert!(
            gi.total_nuisance_syst > 0.01,
            "{tag}: total_nuisance_syst={}",
            gi.total_nuisance_syst
        );
        assert!(
            gi.total_bb_mc_stat > 0.01,
            "{tag}: total_bb_mc_stat={}",
            gi.total_bb_mc_stat
        );
        assert!(
            gi.closure_residual < 1e-10,
            "{tag}: closure_residual={:.3e}",
            gi.closure_residual
        );
        assert!(
            gi.warnings.iter().any(|w| w.contains("bound")),
            "{tag}: expected bound warning, got {:?}",
            gi.warnings
        );
        assert!(
            gi.summary_table(Some(5)).contains("WARNING:"),
            "{tag}: summary_table should include bound WARNING"
        );
    }

    // Non-converged fits MUST be refused loudly (both dense and Krylov wrappers)
    let mut bad_dense = fres.clone();
    bad_dense.converged = false;
    bad_dense.message = "EDM above tolerance".into();
    assert!(
        global_observable_impacts_from_fit(&m, &bad_dense, "r").is_err(),
        "must refuse non-converged FitResult"
    );

    let mut bad_krylov = kfit.clone();
    bad_krylov.converged = false;
    bad_krylov.message = "EDM above tolerance".into();
    assert!(
        global_observable_impacts_from_krylov(&m, &bad_krylov, "r").is_err(),
        "must refuse non-converged KrylovFitResult"
    );

    // EXT-43.10: misspelt group member or empty group returns a clear Err
    let mut m_typo = m.clone();
    m_typo
        .structure_mut()
        .groups
        .push(("typo".into(), vec!["lumii".into()]));
    let err_typo = global_observable_impacts_from_fit(&m_typo, &fres, "r").unwrap_err();
    assert!(
        err_typo.contains("typo") && err_typo.contains("lumii"),
        "expected error naming group 'typo' and member 'lumii', got: {err_typo}"
    );

    let mut m_empty = m.clone();
    m_empty
        .structure_mut()
        .groups
        .push(("empty_grp".into(), Vec::new()));
    let err_empty = global_observable_impacts_from_fit(&m_empty, &fres, "r").unwrap_err();
    assert!(
        err_empty.contains("empty_grp"),
        "expected error naming empty group, got: {err_empty}"
    );
}

// ============================================================================
// 4. EXT-25: Pinned zero-count BB-lite bins in global impacts vs brute force
// ============================================================================

#[test]
fn ext25_pinned_zero_count_bb_bin_impact_matches_bruteforce_and_preserves_closure() {
    // Multi-bin card where bin `b_pin` has n_obs = 0 and large relative MC error so V < T^2
    // (strictly pinned at mu = 0 at the MLE), alongside populated bins with BB-lite and lnN.
    let card_txt = "\
imax 3
jmax 1
kmax *
bin          b_sig   b_cr    b_pin
observation  24      60      0
bin          b_sig   b_sig   b_cr    b_cr    b_pin   b_pin
process      sig     bkg     sig     bkg     sig     bkg
process      0       1       0       1       0       1
rate         10.0    12.0    2.0     58.0    3.0     1.5
lumi   lnN   1.05    1.05    1.05    1.05    1.05    1.05
bnorm  lnN   -       1.15    -       1.10    -       1.20
";
    let mut m = parse_model(card_txt);
    let r_idx = m.index("r").unwrap();
    m.bounds[r_idx] = (-10.0, 20.0);
    m.bb = vec![true, true, true];
    // b_pin (bin 2): sig rate 3 (rel_err 0.6), bkg rate 1.5 (rel_err 1.2) => V ~ 4.5, T ~ 2.5 => T^2 = 6.25 > V => pinned!
    m.structure_mut().rel_err = vec![0.08, 0.10, 0.05, 0.06, 0.60, 1.20];

    let res = fit_with(&m, &[], None, 1e-13, 100, &quiet).expect("dense fit");
    assert!(res.converged, "pinned-BB card fit failed: {}", res.message);

    // Confirm bin 2 is genuinely pinned at the MLE
    let decomp_probe = directional_decomposition(&m, &res.point, &vec![1.0; m.names.len()]);
    assert!(
        decomp_probe.bb_pinned_zero[2] && !decomp_probe.bb_active[2],
        "expected bin 2 (b_pin) to be pinned zero-count BB-lite (pinned={:?}, active={:?})",
        decomp_probe.bb_pinned_zero,
        decomp_probe.bb_active
    );
    assert!(decomp_probe.bb_active[0] && decomp_probe.bb_active[1]);

    let gi_dense = global_observable_impacts_from_fit(&m, &res, "r").expect("gi dense");
    let kfit = fit_krylov(&m, &[], Some(&res.point), &KrylovOptions::default(), &quiet)
        .expect("krylov fit");
    let gi_krylov = global_observable_impacts_from_krylov(&m, &kfit, "r").expect("gi krylov");

    let pinned_name = &m.bb_names[2];
    let delta = 0.02_f64;
    let refit_r = |mdl: &Model| -> f64 {
        let rf = fit_with(mdl, &[], Some(&res.point), 1e-13, 100, &quiet).expect("refit");
        assert!(rf.converged);
        rf.point[r_idx]
    };

    // Brute-force shifted-bb_gobs central difference for the pinned BB bin
    let mut mp = m.clone();
    let mut mm = m.clone();
    mp.bb_gobs[2] += delta;
    mm.bb_gobs[2] -= delta;
    let bf_pinned = (refit_r(&mp) - refit_r(&mm)) / (2.0 * delta);
    assert!(
        bf_pinned.abs() > 0.05,
        "test card should have a substantial pinned-BB impact, got {bf_pinned}"
    );

    for (tag, gi) in [("dense", &gi_dense), ("krylov", &gi_krylov)] {
        // 1. Exact quadrature closure < 1e-10
        assert!(
            gi.closure_residual < 1e-10,
            "{tag}: closure_residual = {:.3e} (rem={:+.6e})",
            gi.closure_residual,
            gi.bb_pinned_curvature_remainder
        );

        // 2. Pinned BB bin impact matches brute force to <= 2% (NOT 0!)
        let pinned_entry = gi
            .bb_impacts
            .iter()
            .find(|e| e.name == *pinned_name)
            .expect("pinned BB bin entry present");
        let rel_err = (pinned_entry.impact - bf_pinned).abs() / bf_pinned.abs();
        assert!(
            rel_err <= 0.02,
            "{tag}: pinned BB '{pinned_name}' reported={:+.6} vs brute_force={:+.6} (rel={:.4})",
            pinned_entry.impact,
            bf_pinned,
            rel_err
        );

        // 3. Every active BB bin and Gaussian nuisance also matches brute force <= 2%
        for b in [0usize, 1] {
            let mut bp = m.clone();
            let mut bm = m.clone();
            bp.bb_gobs[b] += delta;
            bm.bb_gobs[b] -= delta;
            let bf = (refit_r(&bp) - refit_r(&bm)) / (2.0 * delta);
            let e = gi
                .bb_impacts
                .iter()
                .find(|x| x.name == m.bb_names[b])
                .unwrap();
            assert!(
                (e.impact - bf).abs() <= 0.02 * bf.abs().max(1e-3),
                "{tag}: active BB {} reported={:+.6} vs bf={:+.6}",
                e.name,
                e.impact,
                bf
            );
        }
        for c in &m.constraints {
            let mut np = m.clone();
            let mut nm = m.clone();
            np.gobs[c.index] += delta * c.sigma_up;
            nm.gobs[c.index] -= delta * c.sigma_down;
            let bf = (refit_r(&np) - refit_r(&nm)) / (2.0 * delta);
            let e = gi
                .nuisances
                .iter()
                .find(|x| x.name == m.names[c.index])
                .unwrap();
            assert!(
                (e.impact - bf).abs() <= 0.02 * bf.abs().max(1e-3),
                "{tag}: nuisance {} reported={:+.6} vs bf={:+.6}",
                e.name,
                e.impact,
                bf
            );
        }

        // 4. total_bb_mc_stat includes the pinned bin's variance (not booked into data_stat!)
        let bb_sq_from_entries: f64 = gi.bb_impacts.iter().map(|e| e.impact * e.impact).sum();
        assert!(
            (gi.total_bb_mc_stat * gi.total_bb_mc_stat - bb_sq_from_entries).abs() < 1e-12,
            "{tag}: total_bb_mc_stat^2 must equal sum of all BB entries incl. pinned"
        );
        assert!(
            gi.total_bb_mc_stat >= pinned_entry.abs_impact - 1e-12,
            "{tag}: total_bb_mc_stat={} < pinned impact={}",
            gi.total_bb_mc_stat,
            pinned_entry.abs_impact
        );
    }
}

// ============================================================================
// 5. EXT-43.8: Model::warnings exact g_obs-aware BB pinning condition
// ============================================================================

#[test]
fn ext43_8_model_warnings_uses_exact_gobs_aware_pinning_condition() {
    let card_txt = "\
imax 2
jmax 1
kmax 0
bin          b_highV  b_lowV
observation  0        0
bin          b_highV  b_highV  b_lowV  b_lowV
process      sig      bkg      sig     bkg
process      0        1        0       1
rate         0.0      2.0      0.0     0.5
";
    let mut m = parse_model(card_txt);
    m.bb = vec![true, true];
    // Both bins have T = 1.0:
    //   b_highV: V = 2.0, T = 1.0 (T^2 = 1 < V = 2) -> unpinned at g = 0, PINNED at g = -2 (x_pin = -2 > x_int = -3)
    //   b_lowV:  V = 0.5, T = 1.0 (T^2 = 1 > V = 0.5) -> pinned at g = 0, UNPINNED at g = +2 (x_pin = -0.5 < x_int = +1)
    m.structure_mut().rel_err = vec![0.0, 0.5, 0.0, 2.0];
    let pt = m.nominal(1.0);

    // At g = [0, 0]: only b_lowV is pinned
    let w0 = m.warnings(&pt);
    assert_eq!(w0.len(), 1, "expected 1 warning at g=0, got {w0:?}");
    assert!(w0[0].contains("b_lowV"), "expected b_lowV, got {w0:?}");

    // With toy-like non-zero bb_gobs = [-2.0, +2.0]: roles invert! Only b_highV is pinned!
    m.bb_gobs = vec![-2.0, 2.0];
    let w_toy = m.warnings(&pt);
    assert_eq!(
        w_toy.len(),
        1,
        "expected 1 warning for toy bb_gobs=[-2, +2], got {w_toy:?}"
    );
    assert!(
        w_toy[0].contains("b_highV") && !w_toy[0].contains("b_lowV"),
        "expected only b_highV pinned at g_obs=[-2, +2], got {w_toy:?}"
    );

    // When bb_range clamps x_pin = -2.0 outside [-1.5, 1.5], b_highV is bound-clamped (not pinned)
    m.bb_range = Some(1.5);
    assert!(
        m.warnings(&pt).is_empty(),
        "clamped BB bin outside bb_range should not trigger pinned-at-0 warning"
    );
}

// ============================================================================
// 6. EXT-43.3: nuisances_prefit_res excludes ALL POIs (model.pois)
// ============================================================================

#[test]
fn ext43_3_nuisances_prefit_res_excludes_all_pois_in_multi_poi_model() {
    let card_txt = "\
imax 2
jmax 2
kmax *
bin          A     B
observation  30    25
bin          A     A     A     B     B     B
process      sigA  sigB  bkg   sigA  sigB  bkg
process      -1    0     1     -1    0     1
rate         10    2     18    2     10    13
lumi   lnN   1.04  1.04  1.04  1.04  1.04  1.04
bnorm  lnN   -     -     1.10  -     -     1.10
";
    let card = datacard::parse("two_poi.txt", card_txt).unwrap();
    let mut model = Model::new(&card, None).expect("build base model");
    let spec = PhysicsModelSpec::new(
        "multiSignalModel",
        vec![
            "map=.*/sigA:rA[1,0,10]".to_string(),
            "map=.*/sigB:rB[1,0,10]".to_string(),
        ],
    );
    apply_physics_model(&mut model, &spec).expect("apply 2-POI multiSignalModel");
    assert_eq!(model.pois.len(), 2);

    let pre = prefit_nuisance_summary(&model);
    let names = pre.names();
    assert!(
        !names.contains(&"rA") && !names.contains(&"rB") && !names.contains(&"r"),
        "nuisances_prefit_res must exclude ALL POIs, got {names:?}"
    );
    assert!(names.contains(&"lumi") && names.contains(&"bnorm"));

    let diag = fit_diagnostics_with(&model, 0, 1, false, false, &quiet).expect("2-POI diag");
    let diag_names = diag
        .nuisances_prefit_res
        .as_ref()
        .expect("nuisances_prefit_res present")
        .names();
    assert!(
        !diag_names.contains(&"rA") && !diag_names.contains(&"rB"),
        "diagnostics nuisances_prefit_res leaked a POI: {diag_names:?}"
    );
}

// ============================================================================
// 7. EXT-43.2: postfit_shapes --freeze supports rgx{}, var{}, CSV, and BB-lite
// ============================================================================

#[test]
fn ext43_2_postfit_shapes_supports_regex_var_csv_and_bb_freeze_selectors() {
    // Part A: regex, var, and comma-separated selectors on regular nuisances & POIs
    let card_a = "\
imax 1
jmax 1
kmax *
bin          sr
observation  120
bin          sr    sr
process      sig   bkg
process      0     1
rate         20    100
jes_1  lnN   -     1.10
jes_2  lnN   -     1.10
lumi   lnN   1.05  1.05
";
    let m_a = parse_model(card_a);
    let fs = fit(&m_a, &[], None, &quiet).unwrap();
    let cov = full_covariance(&m_a, &fs);

    let c_rgx = condition_covariance(&m_a, &cov, &["rgx{jes_[0-9]{1,2}}".into()]).unwrap();
    assert_eq!(
        c_rgx[(m_a.index("jes_1").unwrap(), m_a.index("jes_1").unwrap())],
        0.0
    );
    assert_eq!(
        c_rgx[(m_a.index("jes_2").unwrap(), m_a.index("jes_2").unwrap())],
        0.0
    );
    assert!(c_rgx[(m_a.index("lumi").unwrap(), m_a.index("lumi").unwrap())] > 0.0);

    let c_csv = condition_covariance(&m_a, &cov, &["rgx{jes_[0-9]{1,2}},lumi".into()]).unwrap();
    assert_eq!(
        c_csv[(m_a.index("jes_1").unwrap(), m_a.index("jes_1").unwrap())],
        0.0
    );
    assert_eq!(
        c_csv[(m_a.index("jes_2").unwrap(), m_a.index("jes_2").unwrap())],
        0.0
    );
    assert_eq!(
        c_csv[(m_a.index("lumi").unwrap(), m_a.index("lumi").unwrap())],
        0.0
    );

    let c_var = condition_covariance(&m_a, &cov, &["var{r|lumi}".into()]).unwrap();
    assert_eq!(
        c_var[(m_a.index("r").unwrap(), m_a.index("r").unwrap())],
        0.0
    );
    assert_eq!(
        c_var[(m_a.index("lumi").unwrap(), m_a.index("lumi").unwrap())],
        0.0
    );
    assert!(c_var[(m_a.index("jes_1").unwrap(), m_a.index("jes_1").unwrap())] > 0.0);

    // Unknown literal still fails cleanly
    assert!(condition_covariance(&m_a, &cov, &["no_such_nuis".into()]).is_err());

    // Part B: 1-bin BB-lite card (n=100, b=100±10, lnN=1.1 -> unfrozen fit_b err = 8.16497,
    // frozen BB fit_b err = 100 * ln(1.1) * sqrt(1/2) ≈ 6.7393 or with exact linear slope 7.07107
    // when lnN is exp(0.1*theta) = 1.10517). Using κ = exp(0.1) = 1.105170918 gives exact 8.16497 / 7.07107!
    let card_bb = "\
imax 1
jmax 1
kmax *
bin          ch
observation  100
bin          ch    ch
process      sig   bkg
process      0     1
rate         10    100
lnk    lnN   -     1.1051709180756477
";
    let mut m_bb = parse_model(card_bb);
    m_bb.bb = vec![true];
    m_bb.structure_mut().rel_err = vec![0.0, 0.1];

    let base_opts = PostFitShapesOptions {
        include_prefit: false,
        include_fit_b: true,
        include_fit_s: false,
        ..PostFitShapesOptions::default()
    };
    let unfrozen = compute_postfit_shapes(&m_bb, None, &base_opts, &quiet).unwrap();
    let err_unfrozen = unfrozen.channel("fit_b", "ch").unwrap().total_procs.errors[0];
    let exact_unfrozen = (200.0_f64 / 3.0).sqrt(); // 8.1649658...
    assert!(
        (err_unfrozen - exact_unfrozen).abs() < 1e-4,
        "unfrozen BB fit_b err={err_unfrozen} vs {exact_unfrozen}"
    );

    let exact_frozen_bb = 10.0 / 2.0_f64.sqrt(); // 7.0710678...
    for sel in ["prop_binch_bin0", "rgx{prop_bin.*}", "prop_bin*"] {
        let mut opts = base_opts.clone();
        opts.frozen_params = vec![sel.into()];
        let frozen = compute_postfit_shapes(&m_bb, None, &opts, &quiet)
            .unwrap_or_else(|e| panic!("selector '{sel}' failed: {e}"));
        let err_frozen = frozen.channel("fit_b", "ch").unwrap().total_procs.errors[0];
        assert!(
            (err_frozen - exact_frozen_bb).abs() < 1e-4,
            "selector '{sel}': fit_b err={err_frozen} vs exact {exact_frozen_bb}"
        );
    }

    // allConstrainedNuisances freezes both lnk and prop_binch_bin0 -> zero post-fit error in fit_b
    let mut all_opts = base_opts.clone();
    all_opts.frozen_params = vec!["allConstrainedNuisances".into()];
    let all_frozen = compute_postfit_shapes(&m_bb, None, &all_opts, &quiet).unwrap();
    let err_all = all_frozen
        .channel("fit_b", "ch")
        .unwrap()
        .total_procs
        .errors[0];
    assert!(
        err_all < 1e-12,
        "allConstrainedNuisances should freeze both lnk and BB bin (got err={err_all})"
    );
}

// ============================================================================
// 8. EXT-43.11: MultiDimFit Impact discovers deeper global minimum
// ============================================================================

const DW_SINGLES_CARD: &str = "\
imax 2
jmax 1
kmax 1
bin A B
observation 13 14
bin A A B B
process sig bkg sig bkg
process 0 1 0 1
rate 0.001 10 0.001 10
bkgsys lnN - 1.05 - 1.05
kA rateParam A bkg (1+0.3*(@0-2)*(@0-2)) r
kB rateParam B bkg (1+0.1*@0) r
";

#[test]
fn ext43_11_multidim_impact_recomputes_from_deeper_global_minimum_with_warning() {
    let mut m = load_or_fallback(
        "research/review/06_external_repro/p0stat_inputs/dw_singles.txt",
        DW_SINGLES_CARD,
    );
    let r_idx = m.primary_poi();
    m.bounds[r_idx] = (-1.0, 5.0);
    m.initial[r_idx] = 1.0;

    let res = multi_dim_fit(
        &m,
        &MultiDimOptions::default()
            .with_algo(MultiDimAlgo::Impact("bkgsys".into()))
            .with_parameters(vec!["r".into()]),
        &quiet,
    )
    .expect("MultiDimFit Impact on double-well card");

    // Must discover global minimum r ~ 3.0212 (NOT stay at stale local minimum r = 1.1219!)
    assert!(
        (res.best_poi_values[0] - 3.0212).abs() < 0.02,
        "expected global min r ~ 3.0212, got {}",
        res.best_poi_values[0]
    );
    assert!(
        res.warnings.iter().any(|w| w.contains("deeper minimum")),
        "expected deeper-minimum warning, got {:?}",
        res.warnings
    );

    let imp = res.impact.as_ref().expect("impact entry present");
    assert_eq!(imp.nuisance, "bkgsys");
    assert_eq!(imp.poi_impacts.len(), 1);
    let pi = &imp.poi_impacts[0];
    assert!(
        (pi.best - res.best_poi_values[0]).abs() < 1e-6,
        "impact poi.best={} must match refreshed global minimum {}",
        pi.best,
        res.best_poi_values[0]
    );
    assert!(
        pi.impact > 0.0 && pi.at_lo != pi.at_hi,
        "impact at global minimum should be non-trivial: {pi:?}"
    );
    assert!(
        (res.points[0].poi_values[0] - res.best_poi_values[0]).abs() < 1e-6,
        "row 0 POI must match refreshed global minimum"
    );
}
