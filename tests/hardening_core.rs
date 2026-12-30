//! Comprehensive regression & property-test suite for the v1.0.1 core engine hardening sprint:
//!
//! - `REV-STAT-01` / `REV-NUM-02` / `EXT-09`: Pinned zero-count BB-lite analytic gradient,
//!   `krylov::hvp`, `fit_krylov`, `Model::warnings`, and Card A/B/C Combine parity.
//! - `REV-STAT-06.1`: Rejection resampling within parameter/gobs bounds (no Dirac spike).
//! - `REV-NUM-05.1/05.2`: Finite NLL and converged fits when fixed parameters have singular
//!   derivatives (`sqrt(r)` at fixed `r = 0`, `(-2)^fixed_exp`).
//! - `REV-STAT-02` / `REV-ARCH-01` / `EXT-13`: Post-fit linear vs toy BB-lite band parity,
//!   multi-POI counting-card Jacobian, frozen BB width, and masked-channel invariance + chi2 exclusion.
//! - `REV-NUM-03` / `EXT-16` / `REV-STAT-06.3` / `REV-NUM-05.6`: Scale-relative Hessian FD step
//!   (`1e-9`..`1e12`), free-block covariance fallback on zero-curvature bounded parameters,
//!   non-negative saddle convergence guard, and `Rng::poisson`.
//! - `EXT-15` / `REV-STAT-04`: Unclamped signed negative `delta_nll` with warnings and refreshed
//!   `singles` / `contour2d` intervals after discovering a deeper minimum.
//! - `REV-STAT-03` / `EXT-20`: Native `--rule Pmu` `s_q <= 0` handling (`legacy_pmu_compat`),
//!   non-fallthrough for `mu0 > 0`, and fallible `try_significance`.
//! - `REV-STAT-05` / `REV-UX-01` / `REV-STAT-07`: Exact Clopper–Pearson intervals for `HybridNew`
//!   (no `inf +/- 0` at `k = 0`), batch-script `logs/` + `0o755`, Feldman–Cousins negative lower
//!   bound, strict bound validation & multi-island 1D belts, and smooth monotone `zscore::bin_z`.
//! - `REV-NUM-05.4/05.5` / `REV-PHYS-08.3`: `brentq` NaN rejection, `poisson_errors(NaN)` instant
//!   termination, and `postfit_shapes` prefit initial POIs + multi-POI `fit_b`.

use std::path::PathBuf;

use hep_combine::datacard::parse;
use hep_combine::diagnostics::{
    fit_diagnostics, fit_diagnostics_options, jacobian, FitDiagnosticsOptions,
};
use hep_combine::fit::{fit, Rng};
use hep_combine::krylov::{fit_krylov, hvp, KrylovOptions};
use hep_combine::model::Model;
use hep_combine::multidim::{multi_dim_fit, MultiDimAlgo, MultiDimOptions};
use hep_combine::physics_model::{apply_physics_model, PhysicsModelSpec};
use hep_combine::postfit_shapes::{compute_postfit_shapes, PostFitShapesOptions};
use hep_combine::root_math::poisson_errors;
use hep_combine::roots::brentq;
use hep_combine::stats::{limits_with, significance, try_significance, LimitRule, LimitsOptions};
use hep_combine::toys::{
    evaluate_test_stat, evaluate_test_stat_multi_poi, feldman_cousins_1d, generate_batch_script,
    generate_toys, hybrid_new_significance, is_converged, BatchBackend, BatchConfig,
    FeldmanCousinsOptions, HybridNewOptions, HypoTestPoint, TailDirection, TestStatKind, ToyMode,
};
use hep_combine::zscore::{bin_z, table, zscores};
use hep_combine::{load, quiet};

fn repo_path(rel: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join(rel)
}

fn load_model(rel: &str) -> Model {
    let p = repo_path(rel);
    load(p.to_str().unwrap(), "125", &quiet)
        .unwrap_or_else(|e| panic!("failed to load {rel}: {e}"))
        .1
}

fn parse_model(text: &str) -> Model {
    let card = parse("inline.txt", text).expect("valid datacard");
    Model::new(&card, None).expect("valid model")
}

/// Generic property check: analytic gradient (`Model::nll_and_grad`) vs central differences of `Model::nll`,
/// plus exact `krylov::hvp` vs central differences of `Model::nll_and_grad`.
fn assert_grad_and_hvp_match_fd(model: &Model, params: &[f64], label: &str) {
    let (nll0, grad) = model.nll_and_grad(params);
    assert!(nll0.is_finite(), "{label}: non-finite NLL at {params:?}");
    let n = params.len();
    for k in 0..n {
        let h = 1e-6 * params[k].abs().max(1.0);
        let mut up = params.to_vec();
        let mut dn = params.to_vec();
        up[k] += h;
        dn[k] -= h;
        let f_up = model.nll(&up);
        let f_dn = model.nll(&dn);
        if !f_up.is_finite() || !f_dn.is_finite() {
            continue;
        }
        let fd = (f_up - f_dn) / (up[k] - dn[k]);
        let tol = 1e-5 * fd.abs().max(grad[k].abs()).max(1.0);
        assert!(
            (grad[k] - fd).abs() <= tol,
            "{label}: grad[{}] ({}) mismatch: analytic={} vs fd={} (diff={})",
            k,
            model.names[k],
            grad[k],
            fd,
            (grad[k] - fd).abs()
        );
    }

    // Check krylov::hvp along a deterministic non-trivial direction v
    let v: Vec<f64> = (0..n)
        .map(|k| if k % 2 == 0 { 0.7 } else { -0.45 })
        .collect();
    let hv = hvp(model, params, &v);
    let eps = 1e-6;
    let p_up: Vec<f64> = params.iter().zip(&v).map(|(p, vi)| p + eps * vi).collect();
    let p_dn: Vec<f64> = params.iter().zip(&v).map(|(p, vi)| p - eps * vi).collect();
    let (nu_up, g_up) = model.nll_and_grad(&p_up);
    let (nu_dn, g_dn) = model.nll_and_grad(&p_dn);
    if nu_up.is_finite() && nu_dn.is_finite() {
        for k in 0..n {
            let fd_hv = (g_up[k] - g_dn[k]) / (2.0 * eps);
            let tol = 1e-4 * fd_hv.abs().max(hv[k].abs()).max(1.0);
            assert!(
                (hv[k] - fd_hv).abs() <= tol,
                "{label}: hvp[{}] ({}) mismatch: analytic={} vs fd={} (diff={})",
                k,
                model.names[k],
                hv[k],
                fd_hv,
                (hv[k] - fd_hv).abs()
            );
        }
    }
}

// =========================================================================
// 1. REV-STAT-01 / REV-NUM-02 / EXT-09: Pinned zero-count BB-lite gradient & HVP
// =========================================================================

#[test]
fn rev_stat01_pinned_bb_gradient_hvp_and_cards_abc_match_combine() {
    // Card A: two bins, data (0, 5); empty bin has bkg 0.8 +/- 1.0 (pinned for r < 0.67).
    let mut card_a = load_model("research/review/06_external_repro/live/inputs/stat01/card.txt");
    let r_a = card_a.primary_poi();
    card_a.bounds[r_a] = (-2.0, 2.0);
    // Test across pinned V > 0 (r = 0, 0.2, 0.5), unpinned (r = 1.0), and negative r!
    for &rv in &[-1.5, -0.5, 0.0, 0.2, 0.5, 1.0] {
        let mut p = card_a.initial.clone();
        p[r_a] = rv;
        assert_grad_and_hvp_match_fd(&card_a, &p, &format!("Card A r={rv}"));
    }
    // Exact check at r = 0: dNLL/dr = 0.240000000 (was 0.300000000 before fix!)
    let mut p0 = card_a.initial.clone();
    p0[r_a] = 0.0;
    let (_, g0) = card_a.nll_and_grad(&p0);
    assert!(
        (g0[r_a] - 0.24).abs() < 1e-12,
        "Card A r=0 analytic grad = {}, expected 0.24",
        g0[r_a]
    );
    // Model::warnings must print sqrt(yield) (~0.894 for yield 0.8), NOT yield (0.8)!
    let warns = card_a.warnings(&p0);
    assert!(
        !warns.is_empty(),
        "expected pinned-bin warning on Card A at r=0"
    );
    assert!(
        warns[0].contains("sqrt(yield) (0.894)"),
        "warning must print sqrt(0.8)=0.894, got: {}",
        warns[0]
    );

    // Best fit on Card A: r_hat ≈ -1.646 (Combine -1.645; was -2.000 before fix!).
    let fit_a = fit(&card_a, &[], None, &quiet).unwrap();
    assert!(fit_a.converged, "Card A fit failed: {}", fit_a.message);
    assert!(
        (fit_a.point[r_a] - (-1.646)).abs() < 0.01,
        "Card A r_hat = {}, expected ~-1.646 (not -2.000)",
        fit_a.point[r_a]
    );
    let kfit_a = fit_krylov(&card_a, &[], None, &KrylovOptions::default(), &quiet).unwrap();
    assert!(
        kfit_a.converged,
        "Card A krylov fit failed: {}",
        kfit_a.message
    );
    assert!(
        (kfit_a.point[r_a] - fit_a.point[r_a]).abs() < 1e-3,
        "Card A krylov r_hat = {} vs fit = {}",
        kfit_a.point[r_a],
        fit_a.point[r_a]
    );

    // Card B: five empty bins (bkg 0.8 +/- 1.0) + control bin.
    let mut card_b = load_model("research/review/06_external_repro/live/inputs/stat01b/card.txt");
    let r_b = card_b.primary_poi();
    card_b.bounds[r_b] = (-1.0, 3.0);
    for &rv in &[-0.5, 0.0, 0.3, 1.2] {
        let mut p = card_b.initial.clone();
        p[r_b] = rv;
        assert_grad_and_hvp_match_fd(&card_b, &p, &format!("Card B r={rv}"));
    }
    let fit_b = fit(&card_b, &[], None, &quiet).unwrap();
    assert!(fit_b.converged, "Card B fit failed: {}", fit_b.message);
    assert!(
        (fit_b.point[r_b] - (-0.806)).abs() < 0.01,
        "Card B r_hat = {}, expected ~-0.806",
        fit_b.point[r_b]
    );

    // Card C: empty bin bkg 3 +/- 3, sig 2; bin 2 obs 10, bkg 5, sig 4.
    // Real Combine: r_hat = +0.651, Z = 1.011 (was 0.580 and 0.998 before fix!).
    let mut card_c = load_model("research/review/06_external_repro/live/inputs/stat01c/card.txt");
    let r_c = card_c.primary_poi();
    card_c.bounds[r_c] = (0.0, 20.0);
    for &rv in &[0.0, 0.3, 0.65, 1.5, 4.0] {
        let mut p = card_c.initial.clone();
        p[r_c] = rv;
        assert_grad_and_hvp_match_fd(&card_c, &p, &format!("Card C r={rv}"));
    }
    let fit_c = fit(&card_c, &[], None, &quiet).unwrap();
    assert!(fit_c.converged, "Card C fit failed: {}", fit_c.message);
    assert!(
        (fit_c.point[r_c] - 0.651).abs() < 0.005,
        "Card C r_hat = {}, expected ~0.651 (not 0.580)",
        fit_c.point[r_c]
    );
    let sig_c = significance(&card_c, false, 1.0, &quiet);
    assert!(
        (sig_c.significance - 1.012).abs() < 0.005,
        "Card C Z = {}, expected ~1.012 (not 0.998)",
        sig_c.significance
    );
    let kfit_c = fit_krylov(&card_c, &[], None, &KrylovOptions::default(), &quiet).unwrap();
    assert!(
        kfit_c.converged,
        "Card C krylov fit failed: {}",
        kfit_c.message
    );
    assert!(
        (kfit_c.point[r_c] - 0.651).abs() < 0.005,
        "Card C krylov r_hat = {}, expected ~0.651",
        kfit_c.point[r_c]
    );
}

#[test]
fn ext09_property_grad_and_hvp_across_diverse_models() {
    // Shape morph + autoMCStats + negative r + empty bin
    let shape_bb = load_model("tests/vectors/mcstats.txt");
    let mut rng = Rng::new(42);
    for trial in 0..5 {
        let mut p = shape_bb.initial.clone();
        for (k, pk) in p.iter_mut().enumerate() {
            let (lo, hi) = shape_bb.bounds[k];
            let delta = rng.normal(0.0, 0.35);
            *pk = (*pk + delta).clamp(lo.max(-2.0), hi.min(5.0));
            if k == shape_bb.primary_poi() && trial == 0 {
                *pk = 0.05;
            }
        }
        assert_grad_and_hvp_match_fd(&shape_bb, &p, &format!("mcstats trial {trial}"));
    }

    // Counting + formula rateParam + negative r
    let mut formula_m = parse_model(
        "\
imax 2
jmax 1
kmax 1
bin A B
observation 0 15
bin A A B B
process sig bkg sig bkg
process 0 1 0 1
rate 2 4 3 10
lumi lnN 1.1 1.1 1.05 1.05
scale rateParam B bkg (1+0.2*@0*@0) r
",
    );
    let rp = formula_m.primary_poi();
    formula_m.bounds[rp] = (-1.5, 5.0);
    for &rv in &[-0.8, 0.0, 1.3] {
        let mut p = formula_m.initial.clone();
        p[0] = 0.25;
        p[rp] = rv;
        assert_grad_and_hvp_match_fd(&formula_m, &p, &format!("formula r={rv}"));
    }
}

// =========================================================================
// 2. REV-STAT-06.1: Rejection resampling (no Dirac boundary pile-up)
// =========================================================================

#[test]
fn rev_stat06_toy_sampling_resamples_within_bounds_without_dirac_spike() {
    let mut m = parse_model(
        "\
imax 1
jmax 1
kmax 1
bin ch
observation 20
bin ch ch
process sig bkg
process 0 1
rate 5 15
theta lnN 1.1 1.1
",
    );
    // Simulate Combine's [-4, 4] shape nuisance gobs range with theta_hat = 3.5:
    // clamping would put ~30.85% of draws at EXACTLY 4.0; rejection sampling puts 0 at 4.0!
    m.gobs_bounds[0] = (-4.0, 4.0);
    m.bounds[0] = (-4.0, 4.0);
    let params = vec![3.5, 1.0];
    let mut rng = Rng::new(2026);
    let n_draws = 2000;
    let mut at_upper_bound = 0usize;
    for _ in 0..n_draws {
        let (gobs, _) = m.sample_gobs_for_toy(&params, &mut rng);
        assert!(gobs[0] >= -4.0 && gobs[0] <= 4.0);
        if (gobs[0] - 4.0).abs() < 1e-12 {
            at_upper_bound += 1;
        }
    }
    assert_eq!(
        at_upper_bound, 0,
        "Dirac spike detected at upper bound 4.0: {at_upper_bound}/{n_draws} draws clamped"
    );

    // Prior-predictive parameter draw with gobs near upper bound
    m.gobs[0] = 3.5;
    let mut prior_at_bound = 0usize;
    for _ in 0..n_draws {
        let val = m.sample_prior_param(0, &mut rng).unwrap();
        assert!((-4.0..=4.0).contains(&val));
        if (val - 4.0).abs() < 1e-12 {
            prior_at_bound += 1;
        }
    }
    assert_eq!(
        prior_at_bound, 0,
        "Dirac spike in sample_prior_param: {prior_at_bound}/{n_draws}"
    );

    // Prior-predictive BB toy draw with bb_range = Some(4.0) and bb_gobs = 3.5
    let mut m_bb = load_model("research/review/06_external_repro/p0diag_inputs/a/bb.txt");
    m_bb.bb_range = Some(4.0);
    m_bb.bb_gobs[0] = 3.5;
    let toys = generate_toys(&m_bb, 50, 0.0, ToyMode::PriorPredictive, 100).unwrap();
    for toy in &toys {
        assert!(toy.n_obs[0].is_finite() && toy.n_obs[0] >= 0.0);
    }
}

// =========================================================================
// 3. REV-NUM-05.1 / 05.2: sqrt(r) at fixed r = 0 and variable-exponent pow
// =========================================================================

#[test]
fn rev_num05_sqrt_at_fixed_zero_and_pow_fixed_exponent_converge() {
    let m = load_model("research/review/06_external_repro/sweepbugs_inputs/sqrt_card.txt");
    let r_idx = m.primary_poi();
    let mut p0 = m.initial.clone();
    p0[r_idx] = 0.0;
    let nll0 = m.nll(&p0);
    assert!(
        nll0.is_finite(),
        "sqrt(r) card must have finite NLL at r=0, got {nll0}"
    );
    let mut p_eps = p0.clone();
    p_eps[r_idx] = 1e-12;
    assert!(
        (nll0 - m.nll(&p_eps)).abs() < 1e-4,
        "NLL(r=0)={nll0} should match NLL(r=1e-12)={}",
        m.nll(&p_eps)
    );

    let fb = fit(&m, &[("r".into(), 0.0)], None, &quiet).unwrap();
    assert!(
        fb.converged && fb.nll.is_finite(),
        "b-only fit on sqrt(r) card at fixed r=0 must converge: {}",
        fb.message
    );

    let sig = try_significance(&m, false, 1.0, &quiet).unwrap();
    assert!(sig.significance.is_finite());

    // Variable exponent @0^@1 with negative base @0 = -2 and fixed integer @1 = 2
    let mut pow_m = parse_model(
        "\
imax 1
jmax 1
kmax *
bin ch
observation 20
bin ch ch
process sig bkg
process 0 1
rate 1 10
lumi lnN 1.05 1.05
a extArg -2 [-5,5]
e extArg 2 [0,5]
f rateParam ch sig (@0^@1) a,e
",
    );
    let e_idx = pow_m.index("e").unwrap();
    pow_m.constant.push(e_idx);
    let fp = fit(&pow_m, &[("r".into(), 1.0)], None, &quiet).unwrap();
    assert!(
        fp.nll.is_finite() && fp.converged,
        "fit with fixed integer exponent in @0^@1 must converge: {}",
        fp.message
    );
}

// =========================================================================
// 4. REV-STAT-02 + REV-ARCH-01 + EXT-13: Post-fit bands, Jacobian, masked channels
// =========================================================================

#[test]
fn rev_stat02_linear_matches_toy_and_exact_on_bb_card_and_multi_poi_jacobian() {
    // (a) 1-bin card with 100 +/- 10 MC stat + 10% lnN (exact fit_b = 8.1650, fit_s = 10.000).
    let bb_m = load_model("research/review/06_external_repro/p0diag_inputs/a/bb.txt");
    let diag_lin = fit_diagnostics(&bb_m, 0, 1, false, &quiet).unwrap();
    let diag_toy = fit_diagnostics(&bb_m, 4000, 12345, false, &quiet).unwrap();
    let fit_b_lin_err = diag_lin.fit_b.yields.bins[0].total[1];
    let fit_b_toy_err = diag_toy.fit_b.yields.bins[0].total[1];
    let exact_fit_b = (200.0_f64 / 3.0).sqrt(); // 8.1649658...
    assert!(
        (fit_b_lin_err - exact_fit_b).abs() < 0.02,
        "fit_b linear error = {fit_b_lin_err}, expected {exact_fit_b} (not 10.80)"
    );
    assert!(
        (fit_b_lin_err - fit_b_toy_err).abs() < 0.25,
        "linear ({fit_b_lin_err}) and toy ({fit_b_toy_err}) fit_b errors must agree"
    );
    let fit_s_lin_err = diag_lin.fit_s.as_ref().unwrap().yields.bins[0].total[1];
    assert!(
        (fit_s_lin_err - 10.0).abs() < 0.02,
        "fit_s linear error = {fit_s_lin_err}, expected 10.0 (not 15.81)"
    );

    // (e) Frozen BB bin must have s_x = 0 (no MC-stat error added!)
    let mut bb_frozen_m = bb_m.clone();
    bb_frozen_m.bb_frozen[0] = Some(0.0);
    let d_froz_lin = fit_diagnostics(&bb_frozen_m, 0, 1, true, &quiet).unwrap();
    let d_froz_toy = fit_diagnostics(&bb_frozen_m, 4000, 12345, true, &quiet).unwrap();
    // Without BB stat error (fixed x = 0): only 10% lnN constrained by n=100 -> sigma = 10/sqrt(2) = 7.071
    let exact_froz = 10.0 / 2.0_f64.sqrt();
    assert!(
        (d_froz_lin.fit_b.yields.bins[0].total[1] - exact_froz).abs() < 0.02,
        "frozen BB linear err = {}, expected {exact_froz}",
        d_froz_lin.fit_b.yields.bins[0].total[1]
    );
    assert!(
        (d_froz_toy.fit_b.yields.bins[0].total[1] - exact_froz).abs() < 0.25,
        "frozen BB toy err = {}, expected {exact_froz}",
        d_froz_toy.fit_b.yields.bins[0].total[1]
    );

    // (b) 2-POI counting card with multiSignalModel (REV-ARCH-01)
    let card_path = repo_path("research/review/06_external_repro/p0diag_inputs/b/count2poi.txt");
    let text = std::fs::read_to_string(&card_path).unwrap();
    let card = parse("count2poi.txt", &text).unwrap();
    let mut m2 = Model::new(&card, None).unwrap();
    let spec = PhysicsModelSpec::new(
        "multiSignalModel",
        vec![
            "map=.*/sigA:rA[1,0,10]".to_string(),
            "map=.*/sigB:rB[1,0,10]".to_string(),
        ],
    );
    apply_physics_model(&mut m2, &spec).unwrap();

    // Check jacobian() matches central differences of cell_yields for ALL parameters
    let j = jacobian(&m2, &m2.initial);
    for k in 0..m2.names.len() {
        let h = 1e-6;
        let mut up = m2.initial.clone();
        let mut dn = m2.initial.clone();
        up[k] += h;
        dn[k] -= h;
        let yu = m2.cell_yields(&up);
        let yd = m2.cell_yields(&dn);
        for c in 0..m2.cells.len() {
            let fd = (yu[c] - yd[c]) / (2.0 * h);
            assert!(
                (j[(c, k)] - fd).abs() < 1e-7,
                "2-POI jacobian[{c}, {}] = {} vs fd = {fd}",
                m2.names[k],
                j[(c, k)]
            );
        }
    }
    // End-to-end diagnostics: saturated 2-bin totals must be sqrt(30)=5.477 and sqrt(25)=5.000
    let d2 = fit_diagnostics(&m2, 0, 1, false, &quiet).unwrap();
    let fs2 = d2.fit_s.as_ref().unwrap();
    assert!(
        (fs2.yields.bins[0].total[1] - 30.0_f64.sqrt()).abs() < 0.02,
        "2-POI bin A total err = {}, expected sqrt(30)=5.477 (not 11.155)",
        fs2.yields.bins[0].total[1]
    );
    assert!(
        (fs2.yields.bins[1].total[1] - 25.0_f64.sqrt()).abs() < 0.02,
        "2-POI bin B total err = {}, expected 5.000 (not 9.780)",
        fs2.yields.bins[1].total[1]
    );
}

#[test]
fn ext13_masked_channel_invariance_and_chi2_exclusion() {
    // Load p0diag_inputs/c/card.txt against shapes_sr61_37.root (by creating a temp dir with shapes.root)
    let src_dir = repo_path("research/review/06_external_repro/p0diag_inputs/c");
    let tmp = std::env::temp_dir().join(format!("hardening_ext13_{}", std::process::id()));
    std::fs::create_dir_all(&tmp).unwrap();
    std::fs::copy(src_dir.join("card.txt"), tmp.join("card.txt")).unwrap();
    std::fs::copy(src_dir.join("shapes_sr61_37.root"), tmp.join("shapes.root")).unwrap();

    let (_, mut m1) = load(tmp.join("card.txt").to_str().unwrap(), "125", &quiet).unwrap();
    // Mask SR bins
    let sr_bins: Vec<usize> = (0..m1.bins.len())
        .filter(|&b| m1.channel_of[b] == "SR")
        .collect();
    assert_eq!(sr_bins.len(), 2);
    for &b in &sr_bins {
        m1.channel_mask[b] = true;
    }

    // Build m2 identical to m1 except hidden SR counts changed from (61, 37) to (347, 263)
    let mut m2 = m1.clone();
    m2.n_obs[sr_bins[0]] = 347.0;
    m2.n_obs[sr_bins[1]] = 263.0;

    let mut m3 = m1.clone();
    m3.n_obs[sr_bins[0]] = 0.0;
    m3.n_obs[sr_bins[1]] = 5000.0;

    for toys in [0usize, 2000] {
        let opts = FitDiagnosticsOptions {
            toys,
            seed: 777,
            save_normalizations: true,
            ..FitDiagnosticsOptions::default()
        };
        let d1 = fit_diagnostics_options(&m1, &opts, &quiet).unwrap();
        let d2 = fit_diagnostics_options(&m2, &opts, &quiet).unwrap();
        let d3 = fit_diagnostics_options(&m3, &opts, &quiet).unwrap();

        // Property: changing hidden SR counts changes ZERO reported yields, uncertainties, or norms!
        for &b in &sr_bins {
            assert_eq!(
                d1.fit_b.yields.bins[b], d2.fit_b.yields.bins[b],
                "EXT-13 leak in fit_b SR bin {b} (toys={toys})"
            );
            assert_eq!(
                d1.fit_b.yields.bins[b], d3.fit_b.yields.bins[b],
                "EXT-13 leak in fit_b SR bin {b} vs extreme obs (toys={toys})"
            );
            assert_eq!(
                d1.fit_s.as_ref().unwrap().yields.bins[b],
                d2.fit_s.as_ref().unwrap().yields.bins[b],
                "EXT-13 leak in fit_s SR bin {b} (toys={toys})"
            );
        }
        assert_eq!(
            d1.norm_fit_b, d2.norm_fit_b,
            "EXT-13 leak in norm_fit_b (toys={toys})"
        );
        assert_eq!(
            d1.norm_fit_s, d2.norm_fit_s,
            "EXT-13 leak in norm_fit_s (toys={toys})"
        );

        if toys == 0 {
            // Exact masked-bin SR background errors match 8.038 / 5.533 (Combine 8.01 / 5.38)!
            let err0 = d1.fit_b.yields.bins[sr_bins[0]].total_background[1];
            let err1 = d1.fit_b.yields.bins[sr_bins[1]].total_background[1];
            assert!(
                (err0 - 8.038).abs() < 0.05,
                "SR bin 0 fit_b bkg err = {err0}, expected ~8.038 (not 6.17 or 4.69)"
            );
            assert!(
                (err1 - 5.533).abs() < 0.05,
                "SR bin 1 fit_b bkg err = {err1}, expected ~5.533 (not 4.25 or 2.97)"
            );
        }

        // Saturated chi2 / ndof / zscores must exclude masked SR bins and stay invariant!
        let z1 = zscores(&d1, "fit_b").unwrap();
        let z2 = zscores(&d2, "fit_b").unwrap();
        assert_eq!(
            z1.ndof_bins, 2,
            "only the 2 unmasked CR bins belong in ndof_bins"
        );
        assert_eq!(
            z1.masked_bins, 2,
            "2 masked SR bins must be counted as excluded"
        );
        assert_eq!(z1.rows.len(), 2);
        assert_eq!(
            z1, z2,
            "zscores and saturated_chi2 must be invariant to masked SR counts"
        );
        let tbl = table(&z1, None);
        assert!(
            tbl.contains("2 masked bin(s) excluded"),
            "zscores table must note excluded masked bins, got:\n{tbl}"
        );
    }

    let _ = std::fs::remove_dir_all(&tmp);
}

// =========================================================================
// 5. REV-NUM-03 + EXT-16 + REV-STAT-06.3 + REV-NUM-05.6 (`src/fit.rs`)
// =========================================================================

#[test]
fn rev_num03_scale_relative_fd_step_across_21_orders_of_magnitude() {
    // 2-bin counting card where bin b has rate s scaled by rateParam R and n = 1e6 observed events:
    // exact R_hat = n / s and sigma_R = R_hat / sqrt(n) = 1e-3 * R_hat.
    let n_obs = 1e6_f64;
    let cases: &[(f64, &str)] = &[
        (1e-9, "[0,1]"),
        (1e-7, "[0,1]"),
        (1e-5, "[0,1]"),
        (1e-5, "[-1,1]"),
        (1.0, "[0,100]"),
        (1e6, "[0,1e9]"),
        (1e12, "[0,1e15]"),
    ];
    for &(r_true, range) in cases {
        let s = n_obs / r_true;
        let card = format!(
            "\
imax 2
jmax 1
kmax 0
bin a b
observation 20 {n_obs:.0}
bin a a b b
process sig bkg sig bkg
process 0 1 0 1
rate 10 10 0 {s:.6e}
R rateParam b bkg {r_true:.6e} {range}
"
        );
        let m = parse_model(&card);
        let res = fit(&m, &[], None, &quiet).unwrap();
        assert!(
            res.converged,
            "scale test R={r_true:e} ({range}) did not converge: {}",
            res.message
        );
        let pos = res.names.iter().position(|n| n == "R").unwrap();
        let exact_sigma = r_true / n_obs.sqrt();
        let ratio = res.errors[pos] / exact_sigma;
        assert!(
            (ratio - 1.0).abs() < 0.01,
            "scale test R={r_true:e} ({range}): err/exact = {ratio:.6} (err={:e}, exact={:e})",
            res.errors[pos],
            exact_sigma
        );
    }
}

#[test]
fn ext16_zero_curvature_bound_held_param_never_poisons_free_poi_with_nan() {
    // Signal bin pins r around 1.00001; empty bins have unconstrained rateParams R0..R2 in [0, 10]
    // which hit their lower bound 0 with ZERO curvature. Free parameter r MUST still get a finite error!
    let card = "\
imax 4
jmax 1
kmax 0
bin s e0 e1 e2
observation 1000010 0 0 0
bin s s e0 e0 e1 e1 e2 e2
process sig bkg sig bkg sig bkg sig bkg
process 0 1 0 1 0 1 0 1
rate 1000000 0.0001 0 1 0 1 0 1
R0 rateParam e0 bkg 0.1 [0,10]
R1 rateParam e1 bkg 0.1 [0,10]
R2 rateParam e2 bkg 0.1 [0,10]
";
    let m = parse_model(card);
    let res = fit(&m, &[], None, &quiet).unwrap();
    assert!(res.converged, "EXT-16 fit must converge: {}", res.message);
    let r_pos = res.names.iter().position(|n| n == "r").unwrap();
    let r_err = res.errors[r_pos];
    let exact_r_err = 1000010.0_f64.sqrt() / 1_000_000.0; // ~0.001
    assert!(
        r_err.is_finite() && (r_err - exact_r_err).abs() / exact_r_err < 0.02,
        "EXT-16: r error = {r_err}, expected finite ~{exact_r_err}"
    );
    assert!(
        res.covariance.iter().all(|v| v.is_finite()),
        "EXT-16: covariance must contain no NaN"
    );
    for name in ["R0", "R1", "R2"] {
        let p = res.names.iter().position(|n| n == name).unwrap();
        assert_eq!(
            res.errors[p], 0.0,
            "bound-held zero-curvature {name} should have 0 error"
        );
    }
}

#[test]
fn rev_stat06_3_and_num05_6_saddle_escape_and_poisson_rng() {
    // Saddle / double-well test starting right on the barrier r = 2.0 (where dNLL/dr = 0 in bin A!)
    let mut m = load_model("research/review/06_external_repro/p0stat_inputs/dw_singles.txt");
    let r_idx = m.primary_poi();
    m.bounds[r_idx] = (-1.0, 5.0);
    let mut start_barrier = m.initial.clone();
    start_barrier[r_idx] = 2.0;
    let res = fit(&m, &[], Some(&start_barrier), &quiet).unwrap();
    assert!(
        res.converged && res.edm >= 0.0 && res.edm < 1e-6,
        "must escape saddle / converge cleanly with edm >= 0: edm={}, msg={}",
        res.edm,
        res.message
    );
    // Must not sit on the local maximum barrier around r = 2.0
    assert!(
        (res.point[r_idx] - 2.0).abs() > 0.5,
        "fit stayed on barrier r = {}",
        res.point[r_idx]
    );

    // Rng::poisson smoke test across Knuth (<30) and PTRS (>=30)
    let mut rng = Rng::new(999);
    for &lam in &[5.0, 50.0, 500.0, 5000.0] {
        let n = 2000;
        let sum: f64 = (0..n).map(|_| rng.poisson(lam)).sum();
        let mean = sum / n as f64;
        assert!(
            (mean - lam).abs() < 5.0 * (lam / n as f64).sqrt(),
            "poisson({lam}) sample mean = {mean}"
        );
    }
}

// =========================================================================
// 6. EXT-15 + REV-STAT-04 (`src/multidim.rs`)
// =========================================================================

#[test]
fn rev_stat04_and_ext15_multidim_refreshes_singles_and_preserves_signed_negative_dnll() {
    // 1. Double-well Singles starting in local minimum r = 1.0 (local min ~1.122, global min ~3.021).
    let mut m = load_model("research/review/06_external_repro/p0stat_inputs/dw_singles.txt");
    let r_idx = m.primary_poi();
    m.bounds[r_idx] = (-1.0, 5.0);
    m.initial[r_idx] = 1.0;

    let res = multi_dim_fit(
        &m,
        &MultiDimOptions::default()
            .with_algo(MultiDimAlgo::Singles)
            .with_parameters(vec!["r".into()]),
        &quiet,
    )
    .unwrap();
    assert!(
        (res.best_poi_values[0] - 3.021).abs() < 0.02,
        "expected global min ~3.021, got {}",
        res.best_poi_values[0]
    );
    assert!(
        res.warnings.iter().any(|w| w.contains("deeper minimum")),
        "expected deeper-minimum warning, got {:?}",
        res.warnings
    );
    assert_eq!(res.singles_intervals.len(), 1);
    let iv = &res.singles_intervals[0];
    assert!(
        (iv.best - res.best_poi_values[0]).abs() < 1e-6,
        "singles_intervals must be refreshed to deeper min (got iv.best={} vs best_poi={})",
        iv.best,
        res.best_poi_values[0]
    );
    assert!(
        iv.lo_68 < iv.best && iv.hi_68 > iv.best,
        "refreshed 68% interval must bracket global min: [{}, {}] around {}",
        iv.lo_68,
        iv.hi_68,
        iv.best
    );

    // 2. Double-well Contour2D: contours must be re-computed around deeper minimum ~3.006!
    let mut mc = load_model("research/review/06_external_repro/p0stat_inputs/dw_contour.txt");
    let rc_idx = mc.primary_poi();
    let m_idx = mc.index("m").unwrap();
    mc.bounds[rc_idx] = (-1.0, 5.0);
    mc.initial[rc_idx] = 0.17;
    mc.redefine_pois(vec![rc_idx, m_idx]).unwrap();
    let res_c = multi_dim_fit(
        &mc,
        &MultiDimOptions::default()
            .with_algo(MultiDimAlgo::Contour2D)
            .with_parameters(vec!["r".into(), "m".into()])
            .with_grid_points(vec![9, 9])
            .with_contour_cls(vec![0.68]),
        &quiet,
    )
    .unwrap();
    assert!(
        (res_c.best_poi_values[0] - 3.006).abs() < 0.05,
        "Contour2D global min = {}, expected ~3.006",
        res_c.best_poi_values[0]
    );
    assert!(res_c.warnings.iter().any(|w| w.contains("deeper minimum")));
    assert!(!res_c.contours.is_empty());

    // 3. EXT-15: negative delta_nll is NOT silently clamped to 0.0 when a scanned point lies
    //    below best_nll (e.g. a Fixed evaluation with skip_initial_fit where a point is non-converged
    //    or deeper by < DEEPER_MIN_TOL / without re-zeroing).
    let mut m_neg = parse_model(
        "\
imax 1
jmax 1
kmax 0
bin ch
observation 25
bin ch ch
process sig bkg
process 0 1
rate 5 20
",
    );
    let r_neg = m_neg.primary_poi();
    // Initial point at r = 1.0005 (slightly above MLE r = 1.0, NLL difference ~6e-7 < DEEPER_MIN_TOL=1e-5)
    m_neg.initial[r_neg] = 1.0005;
    let res_neg = multi_dim_fit(
        &m_neg,
        &MultiDimOptions::default()
            .with_algo(MultiDimAlgo::Fixed)
            .with_fixed_point(vec![("r".into(), 1.0)])
            .with_skip_initial_fit(true),
        &quiet,
    )
    .unwrap();
    assert!(
        res_neg.points[1].delta_nll < 0.0,
        "negative delta_nll must not be silently clamped to 0.0, got {}",
        res_neg.points[1].delta_nll
    );
}

// =========================================================================
// 7. REV-STAT-03 + EXT-20 (`src/stats.rs`)
// =========================================================================

#[test]
fn rev_stat03_pmu_negative_sq_and_ext20_try_significance() {
    let m = parse_model(
        "\
imax 1
jmax 1
kmax 1
bin ch
observation 20
bin ch ch
process sig bkg
process 0 1
rate 5 20
lumi lnN 1.1 1.1
",
    );

    // Native mode (legacy_pmu_compat = false): at 95% CL, exp-2 has s_q = -0.315 < 0 -> exact 0.0!
    let lim95 = limits_with(
        &m,
        &LimitsOptions::default()
            .with_cl(0.95)
            .with_rule(LimitRule::Pmu)
            .with_blind(true),
        &quiet,
    )
    .unwrap();
    assert_eq!(
        lim95.expected[0], 0.0,
        "native Pmu 95% CL exp-2 must be 0.0"
    );
    assert!(lim95.expected.windows(2).all(|w| w[0] <= w[1]));

    // At 90% CL (where legacy Combine/old code had exp-2 > exp-1 inversion: 0.567 > 0.228!):
    let lim90 = limits_with(
        &m,
        &LimitsOptions::default()
            .with_cl(0.90)
            .with_rule(LimitRule::Pmu)
            .with_blind(true),
        &quiet,
    )
    .unwrap();
    assert_eq!(
        lim90.expected[0], 0.0,
        "native Pmu 90% CL exp-2 must be 0.0"
    );
    assert!(
        lim90.expected.windows(2).all(|w| w[0] <= w[1]),
        "native Pmu 90% CL bands must be monotonically non-decreasing: {:?}",
        lim90.expected
    );

    // Combine compat mode (legacy_pmu_compat = true) preserves the legacy positive squared branch
    let lim95_legacy = limits_with(
        &m,
        &LimitsOptions::default()
            .with_cl(0.95)
            .with_rule(LimitRule::Pmu)
            .with_blind(true)
            .with_legacy_pmu_compat(true),
        &quiet,
    )
    .unwrap();
    assert!(
        lim95_legacy.expected[0] > 0.1,
        "legacy_pmu_compat = true should preserve Combine's squared exp-2, got {}",
        lim95_legacy.expected[0]
    );

    // Non-zero injected signal mu0 = 0.1 with Pmu at 90% CL where s_q < 0 has no crossing down to 0:
    // must clamp at 0.0, NEVER fall through to the right side above mu0!
    let lim_mu0 = limits_with(
        &m,
        &LimitsOptions::default()
            .with_cl(0.90)
            .with_rule(LimitRule::Pmu)
            .with_blind(true)
            .with_signal_for_expected(0.1),
        &quiet,
    )
    .unwrap();
    assert_eq!(
        lim_mu0.expected[0], 0.0,
        "mu0 = 0.1 downward fluctuation with no crossing in [0, 0.1] must clamp at 0.0, got {}",
        lim_mu0.expected[0]
    );

    // EXT-20: try_significance propagates errors instead of returning Z = 0
    assert!(try_significance(&m, true, f64::NAN, &quiet).is_err());
    assert!(
        try_significance(&m, true, 1.0, &quiet)
            .unwrap()
            .significance
            > 0.5
    );
}

// =========================================================================
// 8. REV-STAT-05 + REV-UX-01 + REV-STAT-07 (`src/toys/*`, `src/zscore.rs`)
// =========================================================================

#[test]
fn rev_stat05_clopper_pearson_zero_surviving_toys_never_inf_pm_zero() {
    // 1. HypoTestPoint with k = 0 surviving S+B toys for N = 5, 20, 100
    let opts = HybridNewOptions::default(); // cls_acc = 0.005
    for &(n, want_cp) in &[(5usize, 0.2053), (20, 0.0558), (100, 0.0114)] {
        let pt = HypoTestPoint::from_samples(
            1.0,
            10.0,
            vec![0.0; n],
            vec![10.0; n],
            TailDirection::Right,
        );
        assert_eq!(pt.clsb, 0.0);
        assert!(
            (pt.clsb_err - want_cp).abs() < 1e-3,
            "N={n}: Clopper-Pearson k=0 upper bound = {}, expected ~{want_cp}",
            pt.clsb_err
        );
        assert!(pt.cls_err >= want_cp - 1e-3);
        assert!(
            !is_converged(1.0, 1e-6, pt.cls_err, &opts).unwrap(),
            "k=0 with N={n} must NOT be falsely marked converged!"
        );
    }

    // 2. HybridNew significance on sig13.txt with 100 toys (k = 0 surviving toys)
    let m13 = load_model("research/review/06_external_repro/p0stat_inputs/sig13.txt");
    let sig = hybrid_new_significance(
        &m13,
        &HybridNewOptions::default()
            .with_test_stat(TestStatKind::Mlz)
            .with_toys_per_point(100)
            .with_seed(1),
    )
    .unwrap();
    assert!(
        sig.significance.is_finite() && sig.significance > 1.5,
        "k=0 significance must be finite Clopper-Pearson lower bound, got {} +/- {}",
        sig.significance,
        sig.significance_err
    );
    assert!(
        sig.significance_err.is_finite() && sig.significance_err > 0.0,
        "k=0 significance_err must be finite and > 0, got {}",
        sig.significance_err
    );
    assert!(
        sig.p_value_err.is_finite() && sig.p_value_err > 0.0,
        "k=0 p_value_err must be non-zero upper bound, got {}",
        sig.p_value_err
    );

    // 3. REV-UX-01: generate_batch_script & write_to_dir creates logs/ and marks worker 0o755
    let cfg = BatchConfig {
        output_dir: "grids_out".into(),
        r_values: vec![0.5, 1.0],
        jobs_per_point: 2,
        ..BatchConfig::default()
    };
    let slurm = generate_batch_script(BatchBackend::Slurm, &cfg).unwrap();
    assert!(
        slurm.submit_script.contains("Prerequisite") && slurm.submit_script.contains("mkdir -p"),
        "Slurm script must document pre-submission logs/ creation"
    );
    let tmp = std::env::temp_dir().join(format!("hardening_batch_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp);
    slurm.write_to_dir(&tmp).unwrap();
    assert!(
        tmp.join("grids_out/logs").is_dir(),
        "BatchBundle::write_to_dir must create logs/ directory on disk"
    );
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let mode = std::fs::metadata(tmp.join(&slurm.worker_filename))
            .unwrap()
            .permissions()
            .mode();
        assert_eq!(
            mode & 0o111,
            0o111,
            "worker script must be executable (0o755)"
        );
    }
    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
fn rev_stat07_feldman_cousins_negative_domain_strict_bounds_and_disjoint_islands() {
    // 1. LhcFc respects negative lower bound (e.g. deficit n=10, b=20, s=5 -> hat_r = -2.0).
    let mut m_neg = parse_model(
        "\
imax 1
jmax 1
kmax 0
bin ch
observation 10
bin ch ch
process sig bkg
process 0 1
rate 5 20
",
    );
    let r_idx = m_neg.primary_poi();
    m_neg.bounds[r_idx] = (-3.5, 5.0);
    // At tested mu = -2.0 (exact MLE inside [-3.5, 5.0]), q_FC(-2.0) MUST be 0.0!
    // (Previously LhcFc forced hat_mu >= 0, giving q_FC(-2.0) < 0 or wrong reference at 0!)
    let q_at_mle = evaluate_test_stat(&m_neg, TestStatKind::LhcFc, -2.0).unwrap();
    assert!(
        q_at_mle < 1e-8,
        "LhcFc at negative MLE r=-2.0 within bounds [-3.5, 5.0] must be 0, got {q_at_mle}"
    );
    // At mu = 0.0, q_FC(0.0) = 2 * [(20 - 10*ln 20) - (10 - 10*ln 10)] = 2 * (10 - 10*ln 2) = 6.137056!
    let q_at_zero = evaluate_test_stat(&m_neg, TestStatKind::LhcFc, 0.0).unwrap();
    let want_q0 = 2.0 * (10.0 - 10.0 * 2.0_f64.ln());
    assert!(
        (q_at_zero - want_q0).abs() < 1e-4,
        "LhcFc at r=0 with negative lower bound = {q_at_zero}, expected {want_q0}"
    );

    // 2. Reject tested points outside model bounds instead of widening Ω!
    assert!(
        evaluate_test_stat(&m_neg, TestStatKind::LhcFc, -4.0).is_err(),
        "LhcFc must reject mu outside model.bounds"
    );
    assert!(
        evaluate_test_stat(&m_neg, TestStatKind::LhcFc, 6.0).is_err(),
        "LhcFc must reject mu above model.bounds"
    );
    assert!(
        evaluate_test_stat_multi_poi(&m_neg, &[("r".into(), 6.0)]).is_err(),
        "evaluate_test_stat_multi_poi must reject point outside model.bounds"
    );

    // 3. Disjoint islands in 1D Feldman-Cousins on a strongly bimodal quadratic-rateParam card!
    // Bin A: bkg = 40 * (1 + 0.5 * (r - 2)^2), obs = 60 -> two equal deep minima at r = 1 and r = 3,
    // with a tall barrier at r = 2 (expected 40 vs obs 60 -> 2*dNLL ~ 8.7 >> chi2_68 = 1.0)!
    let mut m_bimodal = parse_model(
        "\
imax 1
jmax 1
kmax 0
bin A
observation 60
bin A A
process sig bkg
process 0 1
rate 1e-6 40
kA rateParam A bkg (1+0.5*(@0-2)*(@0-2)) r
",
    );
    let rb = m_bimodal.primary_poi();
    m_bimodal.bounds[rb] = (0.0, 4.0);
    let fc = feldman_cousins_1d(
        &m_bimodal,
        &FeldmanCousinsOptions {
            cl: 0.68,
            toys_per_point: 300,
            toy_mode: ToyMode::NoSystematics,
            seed: 42,
            points: 17,
            r_min: 0.0,
            r_max: 4.0,
            ..FeldmanCousinsOptions::default()
        },
        &quiet,
    )
    .unwrap();
    assert!(
        fc.intervals.len() >= 2,
        "bimodal FC 68% belt must preserve both disjoint islands, got {:?}",
        fc.intervals
    );
    assert!(
        fc.intervals[0].1 < 2.0 && fc.intervals[1].0 > 2.0,
        "islands must lie on opposite sides of barrier r=2, got {:?}",
        fc.intervals
    );
}

#[test]
fn rev_stat07_6a_bin_z_finite_at_zero_and_strictly_monotone_in_b() {
    // 1. (5, 0, 0) must be completely finite (no NaN, no inf)!
    let (z0, pe0, pd0) = bin_z(5.0, 0.0, 0.0);
    assert!(
        z0.is_finite() && z0 > 0.0 && pe0.is_finite() && pd0.is_finite(),
        "bin_z(5, 0, 0) must be finite positive: ({z0}, {pe0}, {pd0})"
    );
    let (z00, pe00, pd00) = bin_z(0.0, 0.0, 0.0);
    assert_eq!(z00, 0.0);
    assert!(pe00.is_finite() && pd00.is_finite());

    // 2. Monotonicity in b at fixed n = 3, s = 1 (previously jumped 0.972 -> 0.936 -> 0.978!)
    let mut prev_z = f64::INFINITY;
    let mut prev_pe = -1.0_f64;
    for step in 0..=30 {
        let b = 0.50 + 0.05 * step as f64;
        let (z, pe, pd) = bin_z(3.0, b, 1.0);
        assert!(z.is_finite() && pe.is_finite() && pd.is_finite());
        assert!(
            pe > prev_pe,
            "p_excess must strictly increase with b: at b={b:.2}, pe={pe} <= prev={prev_pe}"
        );
        assert!(
            z <= prev_z,
            "bin_z(3, b, 1) must be monotonically non-increasing in b: at b={b:.2}, z={z} > prev={prev_z}"
        );
        prev_pe = pe;
        prev_z = z;
    }
}

// =========================================================================
// 9. REV-NUM-05.4/05.5 + REV-PHYS-08.3 (`roots.rs`, `root_math.rs`, `postfit_shapes.rs`)
// =========================================================================

#[test]
fn rev_num05_brentq_nan_error_and_poisson_errors_nan_no_hang() {
    // brentq must return Err immediately on NaN (was Ok(5.457e-13)!)
    let mut calls = 0usize;
    let res = brentq(
        &mut |x| {
            calls += 1;
            if calls >= 3 {
                f64::NAN
            } else {
                x - 0.3
            }
        },
        0.0,
        1.0,
        1e-12,
        1e-12,
        100,
    );
    assert!(res.is_err(), "brentq must return Err on NaN, got {res:?}");
    assert_eq!(calls, 3, "brentq must stop immediately upon first NaN");

    // NaN at bracket endpoints or infinite endpoint
    assert!(brentq(&mut |_| f64::NAN, 0.0, 1.0, 1e-12, 1e-12, 100).is_err());
    assert!(brentq(&mut |x| x, f64::NAN, 1.0, 1e-12, 1e-12, 100).is_err());
    assert!(brentq(&mut |x| x, f64::NEG_INFINITY, 1.0, 1e-12, 1e-12, 100).is_err());
    // Non-finite (+inf) popping up inside an already-finite bracket must error immediately
    let mut inf_calls = 0usize;
    assert!(brentq(
        &mut |x| {
            inf_calls += 1;
            if inf_calls >= 3 {
                f64::INFINITY
            } else {
                x - 0.3
            }
        },
        0.0,
        1.0,
        1e-12,
        1e-12,
        100
    )
    .is_err());
    // Step discontinuity jumping straight from -0.5 to +inf (no finite crossing) must error
    assert!(brentq(
        &mut |x| if x < 0.4 { f64::INFINITY } else { -0.5 },
        0.0,
        1.0,
        1e-9,
        1e-9,
        100
    )
    .is_err());
    // Continuous vertical asymptote / negative-yield wall at x <= -2 with finite opposite side:
    // bisects smoothly into the finite domain and converges to the exact root x = -1.0
    let asymp = brentq(
        &mut |x| {
            if x <= -2.0 {
                f64::INFINITY
            } else {
                1.0 / (x + 2.0) - 1.0
            }
        },
        -5.0,
        0.0,
        1e-12,
        1e-12,
        100,
    )
    .unwrap();
    assert!((asymp - (-1.0)).abs() < 1e-11, "asymptote root = {asymp}");

    // poisson_errors(&[NaN, inf, -inf]) must terminate immediately (previously infinite loop!)
    let errs = poisson_errors(&[f64::NAN, f64::INFINITY, f64::NEG_INFINITY, 0.0, 5.0]);
    assert!(errs[0].0.is_nan() && errs[0].1.is_nan());
    assert!(errs[1].0.is_nan() && errs[1].1.is_nan());
    assert!(errs[2].0.is_nan() && errs[2].1.is_nan());
    assert_eq!(errs[3].0, 0.0);
    assert!(errs[4].0 > 1.0 && errs[4].1 > 2.0);
}

#[test]
fn rev_phys08_3_postfit_shapes_respects_initial_pois_and_fixes_all_pois_in_fit_b() {
    // 2-POI counting card where initial POIs are (rA = 0.0, rB = 2.0) (SM-like / custom initial).
    let card_text = "\
imax 2
jmax 2
kmax 1
bin A B
observation 30 25
bin A A A B B B
process sigA sigB bkg sigA sigB bkg
process -1 0 1 -1 0 1
rate 5 3 20 2 6 15
bnorm lnN - - 1.2 - - 1.1
";
    let card = parse("two_poi.txt", card_text).unwrap();
    let mut m = Model::new(&card, None).unwrap();
    let spec = PhysicsModelSpec::new(
        "multiSignalModel",
        vec![
            "map=.*/sigA:rA[0,0,10]".to_string(),
            "map=.*/sigB:rB[2,0,10]".to_string(),
        ],
    );
    apply_physics_model(&mut m, &spec).unwrap();
    assert_eq!(m.initial[m.index("rA").unwrap()], 0.0);
    assert_eq!(m.initial[m.index("rB").unwrap()], 2.0);

    let summary = compute_postfit_shapes(
        &m,
        None,
        &PostFitShapesOptions {
            include_prefit: true,
            include_fit_b: true,
            include_fit_s: true,
            ..PostFitShapesOptions::default()
        },
        &quiet,
    )
    .unwrap();

    // Prefit must use initial POI values (rA = 0 -> sigA = 0; rB = 2 -> sigB = 6 in A, 12 in B),
    // NOT hard-coded 1.0!
    let prefit = summary.stage("prefit").unwrap();
    let pre_a = prefit.channels.iter().find(|c| c.channel == "A").unwrap();
    let sig_a_pre = pre_a
        .processes
        .iter()
        .find(|p| p.name == "sigA")
        .unwrap()
        .values[0];
    let sig_b_pre = pre_a
        .processes
        .iter()
        .find(|p| p.name == "sigB")
        .unwrap()
        .values[0];
    assert!(
        sig_a_pre.abs() < 1e-12,
        "prefit sigA must respect initial rA=0.0 (got {sig_a_pre}, not 5.0!)"
    );
    assert!(
        (sig_b_pre - 6.0).abs() < 1e-12,
        "prefit sigB must respect initial rB=2.0 (got {sig_b_pre})"
    );

    // fit_b must fix ALL POIs (both rA = 0 AND rB = 0), so both sigA and sigB yields are 0!
    let fit_b = summary.stage("fit_b").unwrap();
    for ch in &fit_b.channels {
        for proc_name in ["sigA", "sigB"] {
            let val = ch
                .processes
                .iter()
                .find(|p| p.name == proc_name)
                .unwrap()
                .values[0];
            assert!(
                val.abs() < 1e-12,
                "fit_b in {} must fix ALL POIs to 0: {} = {val}",
                ch.channel,
                proc_name
            );
        }
    }
}
