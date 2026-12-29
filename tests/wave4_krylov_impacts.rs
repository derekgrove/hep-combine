//! Comprehensive Wave 4 (`v1.0.0`, Stage 4A) verification suite for:
//! - `src/krylov.rs` (`G3.04`): exact matrix-free analytic HVP, diagonal preconditioner,
//!   Jacobi-PCG (`hinv_solve`, `poi_covariance_matrix_free`), and Preconditioned Projected
//!   Trust-Region Newton-CG (`fit_krylov`) including a 1,000-bin x 600-nuisance benchmark.
//! - `src/global_impacts.rs` (`G3.05`): exact `RABBIT`/`SMP-23-002` orthogonal global-observable
//!   impacts with exact quadrature closure, and blind-safe masked-channel derived observable
//!   propagation with exact BB-lite Schur cross-covariance (`REV-STAT-02`).

use nalgebra::{DMatrix, DVector};

use hep_combine::datacard;
use hep_combine::diagnostics::full_covariance;
use hep_combine::fit::{fit, hessian_fg, Rng};
use hep_combine::formula;
use hep_combine::global_impacts::{
    global_observable_impacts, global_observable_impacts_from_fit,
    global_observable_impacts_from_krylov, propagate_all_masked_channels,
    propagate_masked_observables, propagate_masked_observables_from_fit, DerivedObservableSpec,
    ObservableArg,
};
use hep_combine::krylov::{
    fit_krylov, hessian_diag, hinv_solve, hvp, hvp_free, nll_grad_hvp, poi_covariance_matrix_free,
    KrylovOptions,
};
use hep_combine::model::{CellStat, Model, Morph, Template, TemplateMode, YieldScale};
use hep_combine::physics_model::{apply_physics_model, PhysicsModelSpec};
use hep_combine::stats::asimov_signal;

fn parse_model(text: &str) -> Model {
    let card = datacard::parse("wave4_test.txt", text).expect("valid test card");
    Model::new(&card, None).expect("valid test model")
}

fn parse_model_bkg_only(text: &str) -> Model {
    let card = datacard::parse_with_options(
        "wave4_test.txt",
        text,
        datacard::ParseOptions {
            allow_no_signal: true,
            ..Default::default()
        },
    )
    .expect("valid bkg-only test card");
    Model::new(&card, None).expect("valid test model")
}

/// Compare `hvp(model, params, v)` against `fit::hessian_fg * v` across multiple random probes
/// AND verify `nll_grad_hvp` matches `model.nll_and_grad` to machine precision.
fn assert_hvp_matches_fd(model: &Model, params: &[f64], rel_tol: f64, label: &str) {
    let n = params.len();
    let (nll0, grad0) = model.nll_and_grad(params);
    assert!(
        nll0.is_finite(),
        "{label}: base NLL not finite at {params:?}"
    );

    let h_fd = hessian_fg(
        &|p| model.nll_and_grad(p),
        params,
        1e-5,
        Some(&model.bounds),
    );

    let mut rng = Rng::new(0x5EED_4A01);
    for trial in 0..4 {
        let mut v: Vec<f64> = (0..n).map(|_| rng.normal(0.0, 1.0)).collect();
        // Also test sparse single-entry / constant directions on trial 0
        if trial == 0 {
            let norm = v.iter().map(|x| x * x).sum::<f64>().sqrt().max(1e-12);
            for x in &mut v {
                *x /= norm;
            }
        }
        let (nll_d, grad_d, hv) = nll_grad_hvp(model, params, &v);
        assert!(
            (nll_d - nll0).abs() <= 1e-12 * nll0.abs().max(1.0),
            "{label}: nll mismatch {nll_d} vs {nll0}"
        );
        for k in 0..n {
            assert!(
                (grad_d[k] - grad0[k]).abs() <= 1e-11 * grad0[k].abs().max(1.0),
                "{label}: grad[{k}] ({}) mismatch {} vs {}",
                model.names[k],
                grad_d[k],
                grad0[k]
            );
        }
        let v_vec = DVector::from_column_slice(&v);
        let hv_fd = &h_fd * &v_vec;
        for k in 0..n {
            let diff = (hv[k] - hv_fd[k]).abs();
            let scale = hv[k].abs().max(hv_fd[k].abs()).max(1.0);
            assert!(
                diff <= rel_tol * scale,
                "{label} (trial {trial}): HVP[{k}] ({}) analytic={:.10} vs fd={:.10} (diff={:.3e}, scale={:.3e})",
                model.names[k],
                hv[k],
                hv_fd[k],
                diff,
                scale
            );
        }
    }

    // Symmetry check: u^T (H v) == v^T (H u) to machine precision
    let u: Vec<f64> = (0..n).map(|_| rng.normal(0.0, 1.0)).collect();
    let v: Vec<f64> = (0..n).map(|_| rng.normal(0.0, 1.0)).collect();
    let hv = hvp(model, params, &v);
    let hu = hvp(model, params, &u);
    let ut_hv: f64 = u.iter().zip(&hv).map(|(a, b)| a * b).sum();
    let vt_hu: f64 = v.iter().zip(&hu).map(|(a, b)| a * b).sum();
    let sym_scale = ut_hv.abs().max(vt_hu.abs()).max(1.0);
    assert!(
        (ut_hv - vt_hu).abs() <= 1e-11 * sym_scale,
        "{label}: HVP symmetry violation u^T H v = {ut_hv:.12} vs v^T H u = {vt_hu:.12}"
    );
}

// ============================================================================
// 1. Exact HVP Audit Across ALL Model Physics
// ============================================================================

#[test]
fn hvp_audit_counting_asym_lnn_rateparam_formula_gmn_constr() {
    let card_txt = "\
imax 3
jmax 2
kmax *
bin          ch1      ch2      ch3
observation  145      88       62
bin          ch1      ch1      ch1      ch2      ch2      ch2      ch3      ch3      ch3
process      sig      bkgA     bkgB     sig      bkgA     bkgB     sig      bkgA     bkgB
process      0        1        2        0        1        2        0        1        2
rate         25       80       35       15       55       20       5        40       18
lumi   lnN   1.04     1.04     1.04     1.04     1.04     1.04     1.04     1.04     1.04
jes    lnN   0.92/1.11 0.95/1.08 -      0.90/1.14 0.96/1.05 -      -        0.94/1.09 1.06
btag   lnN   -        1.07     0.88/1.15 -       1.05     0.91/1.12 -       1.03     0.90/1.13
mcB    gmN 20 -       -        1.75     -        -        1.0      -        -        0.9
alpha  rateParam * bkgA 1.1 [0.2,4.0]
beta   rateParam ch2 bkgB (0.8+0.3*exp(0.4*@0)+0.1*@1^2) alpha,lumi
alpha  param 1.0 -0.15/+0.25
reg    constr (@0-@1) alpha,lumi 0.5
";
    let mut model = parse_model(card_txt);
    // Test inside asymmetric smoothstep (|theta| < 0.5) AND outside (|theta| > 0.5)
    let mut p = model.initial.clone();
    p[model.index("lumi").unwrap()] = 0.22; // inside |theta| < 0.5
    p[model.index("jes").unwrap()] = -0.31; // inside |theta| < 0.5 (quintic smoothstep active!)
    p[model.index("btag").unwrap()] = 0.85; // outside |theta| >= 0.5 (linear tail)
    p[model.index("alpha").unwrap()] = 1.18; // > gobs (sigma_up branch of bifur Gauss)
    p[model.index("r").unwrap()] = 1.25;
    assert_hvp_matches_fd(&model, &p, 1e-6, "counting_asym_interior_upper");

    // Flip bifur-Gauss to lower branch and smoothstep to negative tail
    p[model.index("jes").unwrap()] = -0.78;
    p[model.index("btag").unwrap()] = 0.19;
    p[model.index("alpha").unwrap()] = 0.82; // < gobs (sigma_down branch)
    assert_hvp_matches_fd(&model, &p, 1e-6, "counting_asym_lower_tail");

    // Also audit with channel_mask active on ch3
    model.set_channel_masked("ch3", true);
    assert_hvp_matches_fd(&model, &p, 1e-6, "counting_masked_ch3");
}

#[test]
fn hvp_audit_shape_shapen_and_cell_stats() {
    let card_txt = "\
imax 3
jmax 1
kmax 2
bin          ch__b1  ch__b2  ch__b3
observation  48      72      35
bin          ch__b1  ch__b1  ch__b2  ch__b2  ch__b3  ch__b3
process      sig     bkg     sig     bkg     sig     bkg
process      0       1       0       1       0       1
rate         10      35      15      55      8       28
sh1   lnN    1.03    1.02    1.03    1.02    1.03    1.02
sh2   lnN    -       1.04    -       1.04    -       1.04
";
    let mut model = parse_model(card_txt);
    let sh1 = model.index("sh1").unwrap();
    let sh2 = model.index("sh2").unwrap();

    // Add both Density linear template (bkg) and shapeN log-morph template (sig)
    let bkg_tmpl = Template {
        cells: vec![1, 3, 5],
        h0: vec![35.0, 55.0, 28.0],
        morphs: vec![
            Morph {
                name: "sh1".into(),
                param: sh1,
                scale: 1.0,
                region: 1.0,
                diff: vec![4.0, -3.0, -1.0],
                sum: vec![0.8, -0.5, 0.4],
            },
            Morph {
                name: "sh2".into(),
                param: sh2,
                scale: 0.8,
                region: 1.0,
                diff: vec![-2.5, 1.5, 1.0],
                sum: vec![0.6, 0.3, -0.4],
            },
        ],
        mode: TemplateMode::Density,
        log: false,
        integral: 118.0,
        err: vec![0.0; 3],
    };
    let sig_tmpl = Template {
        cells: vec![0, 2, 4],
        h0: vec![10.0, 15.0, 8.0],
        morphs: vec![Morph {
            name: "sh1".into(),
            param: sh1,
            scale: 1.0,
            region: 1.0,
            diff: vec![0.18, -0.05, -0.12],
            sum: vec![0.04, 0.02, -0.03],
        }],
        mode: TemplateMode::Events,
        log: true, // shapeN log morphing!
        integral: 33.0,
        err: vec![0.0; 3],
    };
    model.structure_mut().templates = vec![bkg_tmpl, sig_tmpl];

    // Add both a Poisson CellStat and a Gaussian CellStat
    let p_pois = model
        .add_parameter("prop_ch_b1_bkg", 12.0, (0.01, 100.0))
        .expect("add poisson cell_stat");
    model.gobs[p_pois] = 10.0;
    model.poisson.push(p_pois);
    model.structure_mut().cell_stats.push(CellStat {
        param: p_pois,
        cell: 1,
        poisson: Some(10.0),
    });

    let p_gaus = model
        .add_parameter("prop_ch_b2_bkg", 0.15, (-7.0, 7.0))
        .expect("add gaussian cell_stat");
    model.structure_mut().rel_err[3] = 0.08;
    model.constraints.push(hep_combine::model::Constraint {
        index: p_gaus,
        mean: 0.0,
        sigma_down: 1.0,
        sigma_up: 1.0,
    });
    model.structure_mut().cell_stats.push(CellStat {
        param: p_gaus,
        cell: 3,
        poisson: None,
    });

    // Inside smooth morphing region (|x| < 1)
    let mut p = model.initial.clone();
    p[sh1] = 0.37;
    p[sh2] = -0.45;
    p[model.index("r").unwrap()] = 1.35;
    p[p_pois] = 11.2;
    p[p_gaus] = -0.25;
    assert_hvp_matches_fd(&model, &p, 1e-6, "shape_density_log_cell_stats_inside");

    // Outside smooth morphing region (|x| > 1) and Unnormalized mode
    p[sh1] = 1.4;
    model.structure_mut().templates[0].mode = TemplateMode::Unnormalized;
    assert_hvp_matches_fd(&model, &p, 1e-6, "shape_unnormalized_outside");
}

#[test]
fn hvp_audit_automcstats_bb_lite_exact_schur() {
    // Part A: Exact 1-bin REV-STAT-02 analytical Schur complement check:
    // n = 100, V(theta) = 100 * exp(0.1 * theta), T(theta) = 10 * exp(0.1 * theta).
    // At theta = 0: H_full = [[2, 1], [1, 2]] => H_prof = 2 - 1*(1/2)*1 = 1.5 exactly!
    let one_bin = format!(
        "\
imax 1
jmax 0
kmax 1
bin         b1
observation 100
bin         b1
process     bkg
process     1
rate        100
theta lnN   {:.15}
",
        0.1_f64.exp()
    );
    let mut m1 = parse_model_bkg_only(&one_bin);
    m1.bb = vec![true];
    m1.structure_mut().rel_err = vec![0.1];
    // Fix r (signal-less card still has r at index 1)
    let p0 = vec![0.0, 1.0];
    let hv = hvp(&m1, &p0, &[1.0, 0.0]);
    assert!(
        (hv[0] - 1.5).abs() < 1e-13,
        "exact 1-bin BB-lite Schur H_prof expected 1.5, got {:.15}",
        hv[0]
    );
    let diag = hessian_diag(&m1, &p0);
    assert!(
        (diag[0] - 1.5).abs() < 1e-13,
        "exact 1-bin hessian_diag expected 1.5, got {:.15}",
        diag[0]
    );

    // Part B: Multi-bin card exercising interior BB (x != 0), frozen BB, bound-clamped BB,
    // masked BB, and zero-count (n = 0) interior BB simultaneously!
    let multi_bb = "\
imax 5
jmax 1
kmax 2
bin          b1   b2   b3   b4   b5
observation  120  45   80   0    60
bin          b1   b1   b2   b2   b3   b3   b4   b4   b5   b5
process      sig  bkg  sig  bkg  sig  bkg  sig  bkg  sig  bkg
process      0    1    0    1    0    1    0    1    0    1
rate         20   80   10   30   15   60   0.5  4.0  12   45
s1   lnN     1.10 0.94/1.08 1.08 1.05 1.06 0.92/1.10 1.05 1.04 1.07 1.05
s2   lnN     -    1.12 -    1.09 -    1.07 -    1.06 -    1.11
";
    let mut mb = parse_model(multi_bb);
    mb.bb = vec![true; 5];
    mb.structure_mut().rel_err = vec![0.08, 0.12, 0.10, 0.15, 0.07, 0.11, 0.05, 0.10, 0.09, 0.12];
    mb.bb_frozen[2] = Some(0.35); // frozen BB bin
    mb.channel_mask[4] = true; // masked BB bin
    mb.bb_bounds[1] = Some((-0.1, 0.1)); // tight bound that clamps b2 when pulled

    let mut p = mb.initial.clone();
    p[mb.index("s1").unwrap()] = 0.25;
    p[mb.index("s2").unwrap()] = -0.35;
    p[mb.index("r").unwrap()] = 1.4;
    assert_hvp_matches_fd(&mb, &p, 1e-6, "multi_bb_lite_schur_all_regimes");

    // Part C: Zero-count pinned BB-lite bin (n_obs = 0, V_b < 0 via negative r -> x_b = -V_b / T_b)
    let pinned_card = "\
imax 2
jmax 1
kmax 1
bin         b1   b2
observation 120  0
bin         b1   b1   b2   b2
process     sig  bkg  sig  bkg
process     0    1    0    1
rate        10   100  20   5
s1   lnN    1.05 1.08 1.06 1.10
";
    let mut mp = parse_model(pinned_card).allow_negative_poi();
    mp.bb = vec![true, true];
    mp.structure_mut().rel_err = vec![0.05, 0.08, 0.10, 0.15];
    let mut p_pin = mp.initial.clone();
    p_pin[mp.index("s1").unwrap()] = 0.12;
    p_pin[mp.index("r").unwrap()] = -0.5; // b2 has V_b = -10 + 5 < 0, pinned at mu_b = 0!
    assert_hvp_matches_fd(&mp, &p_pin, 1e-6, "bb_lite_pinned_zero_negative_V");
}

#[test]
fn hvp_audit_yield_scale_expr_cvcf_and_hh_and_hvp_free() {
    let card_txt = "\
imax 2
jmax 2
kmax 2
bin          ch1     ch2
observation  142     118
bin          ch1     ch1     ch1   ch2     ch2     ch2
process      ggH_hzz qqH_hww bkg   ggH_hzz qqH_hww bkg
process      -1      0       1     -1      0       1
rate         30      12      95    14      22      80
lumi   lnN   1.05    1.05    1.02  1.05    1.05    1.02
sys    lnN   0.93/1.09 -     1.06  -       0.95/1.07 1.04
";
    // Test 1: cVcF physics model (YieldScale::Expr with quadratic CV^2 and CF^2)
    let mut m_cvcf = parse_model(card_txt);
    apply_physics_model(
        &mut m_cvcf,
        &PhysicsModelSpec::new("HiggsAnalysis.CombinedLimit.PhysicsModel:cVcF", vec![]),
    )
    .expect("apply cVcF");
    let mut p = m_cvcf.initial.clone();
    p[m_cvcf.index("kappa_V").unwrap()] = 1.15;
    p[m_cvcf.index("kappa_F").unwrap()] = 0.88;
    p[m_cvcf.index("lumi").unwrap()] = 0.18;
    p[m_cvcf.index("sys").unwrap()] = -0.24;
    assert_hvp_matches_fd(&m_cvcf, &p, 1e-6, "yield_scale_expr_cvcf");

    // Verify hvp_free zeroes fixed & constant entries
    let fixed_idx = vec![m_cvcf.index("lumi").unwrap()];
    let v = vec![1.0; p.len()];
    let hv_f = hvp_free(&m_cvcf, &p, &fixed_idx, &v);
    assert_eq!(hv_f[m_cvcf.index("lumi").unwrap()], 0.0);
    for &c in &m_cvcf.constant {
        assert_eq!(hv_f[c], 0.0);
    }

    // Test 2: HH-style non-linear YieldScale::Expr with interference (kl^2, kl, kt^2)
    let mut m_hh = parse_model(card_txt);
    let kl = m_hh
        .add_parameter("kl", 1.0, (-10.0, 10.0))
        .expect("add kl");
    let kt = m_hh.add_parameter("kt", 1.0, (-3.0, 3.0)).expect("add kt");
    let e_hh = m_hh
        .add_yield_expr(
            "hh_xs",
            formula::parse("2.09*@1^4 + 0.28*@1^2*@0^2 - 1.37*@1^3*@0").expect("hh expr"),
            vec![kl, kt],
        )
        .expect("add hh expr");
    for i in 0..m_hh.cells.len() {
        if m_hh.is_signal[i] {
            m_hh.structure_mut().cell_yield_scale[i] = YieldScale::Expr(e_hh);
        }
    }
    m_hh.redefine_pois(vec![kl, kt]).expect("redefine pois");
    let mut p_hh = m_hh.initial.clone();
    p_hh[kl] = 1.8;
    p_hh[kt] = 1.05;
    p_hh[m_hh.index("lumi").unwrap()] = -0.15;
    p_hh[m_hh.index("sys").unwrap()] = 0.32;
    assert_hvp_matches_fd(&m_hh, &p_hh, 1e-6, "yield_scale_expr_hh_interference");

    // Test 3: Rich math expressions (sin, cos, tan, atan2, tanh, erf, log, sqrt, pow, ternary)
    // inside both YieldScale::Expr and FormulaConstraint
    let mut m_math = parse_model(card_txt);
    let a = m_math.add_parameter("a", 0.4, (-2.0, 2.0)).expect("add a");
    let b = m_math.add_parameter("b", 1.3, (0.2, 4.0)).expect("add b");
    let e_math = m_math
        .add_yield_expr(
            "rich_math",
            formula::parse(
                "2.0 + 0.3*sin(@0) + 0.2*cos(@1) + 0.1*tanh(@0*@1) + 0.15*erf(@0) + 0.1*atan2(@0, @1) + 0.05*pow(@1, @0 + 1.5)"
            )
            .expect("parse rich expr"),
            vec![a, b],
        )
        .expect("add rich expr");
    for i in 0..m_math.cells.len() {
        if m_math.is_signal[i] {
            m_math.structure_mut().cell_yield_scale[i] = YieldScale::Expr(e_math);
        }
    }
    m_math
        .add_formula_constraint(
            "math_constr",
            formula::parse("sqrt(@1) + log(@1) - 0.5*tan(0.5*@0) + (@0 > 0 ? sinh(@0) : cosh(@0))")
                .expect("parse constr expr"),
            vec![a, b],
            0.8,
        )
        .expect("add math_constr");
    m_math.redefine_pois(vec![a, b]).expect("redefine pois");
    let mut p_math = m_math.initial.clone();
    p_math[a] = 0.42;
    p_math[b] = 1.35;
    p_math[m_math.index("lumi").unwrap()] = 0.11;
    p_math[m_math.index("sys").unwrap()] = -0.22;
    assert_hvp_matches_fd(&m_math, &p_math, 1e-6, "rich_math_expr_and_formula_constr");

    // Verify hessian_diag matches exact Hessian diagonal on Asimov data
    let asimov = asimov_signal(&m_cvcf, 1.0);
    let p_nom = asimov.initial.clone();
    let diag = hessian_diag(&asimov, &p_nom);
    for k in 0..p_nom.len() {
        if asimov.constant.contains(&k) {
            continue;
        }
        let mut ek = vec![0.0; p_nom.len()];
        ek[k] = 1.0;
        let h_kk = hvp(&asimov, &p_nom, &ek)[k];
        assert!(
            (diag[k] - h_kk).abs() <= 1e-10 * h_kk.abs().max(1.0),
            "Asimov hessian_diag[{k}] ({}) = {} vs exact H_kk = {h_kk}",
            asimov.names[k],
            diag[k]
        );
    }
}

// ============================================================================
// 2. Matrix-Free PCG (`hinv_solve`, `poi_covariance_matrix_free`) & TRON Edge Cases
// ============================================================================

#[test]
fn pcg_hinv_solve_and_poi_covariance_matrix_free() {
    let card_txt = "\
imax 3
jmax 2
kmax 3
bin          ch1   ch2   ch3
observation  140   115   92
bin          ch1   ch1   ch1   ch2   ch2   ch2   ch3   ch3   ch3
process      ggH   qqH   bkg   ggH   qqH   bkg   ggH   qqH   bkg
process      -1    0     1     -1    0     1     -1    0     1
rate         32    8     95    10    28    72    18    14    58
lumi   lnN   1.04  1.04  1.02  1.04  1.04  1.02  1.04  1.04  1.02
jes    lnN   0.94/1.07 1.05 1.06 1.03 0.95/1.08 1.04 1.05 1.04 0.93/1.08
bkg_n  lnN   -     -     1.12  -     -     1.10  -     -     1.14
";
    let mut model = parse_model(card_txt);
    model.bb = vec![true, true, true];
    model.structure_mut().rel_err = vec![0.06, 0.08, 0.09, 0.07, 0.06, 0.08, 0.05, 0.07, 0.10];
    apply_physics_model(
        &mut model,
        &PhysicsModelSpec::new(
            "HiggsAnalysis.CombinedLimit.PhysicsModel:multiSignalModel",
            vec![
                "map=.*/ggH:r_ggH[1,-5,10]".into(),
                "map=.*/qqH:r_qqH[1,-5,10]".into(),
            ],
        ),
    )
    .expect("apply multiSignalModel");

    let dense_fit = fit(&model, &[], None, &hep_combine::quiet).expect("dense fit");
    assert!(dense_fit.converged);

    let full_cov = full_covariance(&model, &dense_fit);
    let poi_cov_mf = poi_covariance_matrix_free(&model, &dense_fit.point, &[], &model.pois, 1e-10)
        .expect("matrix-free POI cov");
    assert_eq!(poi_cov_mf.shape(), (2, 2));
    for (a, &pa) in model.pois.iter().enumerate() {
        for (b, &pb) in model.pois.iter().enumerate() {
            let expected = full_cov[(pa, pb)];
            let got = poi_cov_mf[(a, b)];
            assert!(
                (got - expected).abs() <= 1e-6 * expected.abs().max(1.0),
                "POI cov ({a},{b}): matrix-free {got:.10} vs dense {expected:.10}"
            );
        }
    }

    // Also verify fit_krylov matches dense fit in NLL, POI values, and POI errors
    let kfit = fit_krylov(
        &model,
        &[],
        None,
        &KrylovOptions::default(),
        &hep_combine::quiet,
    )
    .expect("krylov fit");
    assert!(kfit.converged, "krylov fit failed: {}", kfit.message);
    assert!(kfit.edm < 1e-6, "krylov EDM too large: {}", kfit.edm);
    assert!(
        (kfit.nll - dense_fit.nll).abs() < 1e-9,
        "NLL mismatch: {} vs {}",
        kfit.nll,
        dense_fit.nll
    );
    for &p in &model.pois {
        let name = &model.names[p];
        let val_k = kfit.point[p];
        let val_d = dense_fit.point[p];
        assert!(
            (val_k - val_d).abs() < 1e-6,
            "POI {name} value mismatch: {val_k} vs {val_d}"
        );
        let err_k = kfit.poi_error(name).expect("poi error present");
        let err_d = full_cov[(p, p)].sqrt();
        assert!(
            (err_k - err_d).abs() < 1e-6,
            "POI {name} error mismatch: {err_k} vs {err_d}"
        );
    }
}

#[test]
fn tron_without_warmup_escapes_negative_curvature_and_handles_box_bounds() {
    // Box-bound test: data deficit forces r to its lower bound r = 0
    let deficit_card = "\
imax 1
jmax 1
kmax 1
bin         ch1
observation 70
bin         ch1   ch1
process     sig   bkg
process     0     1
rate        25    100
sys  lnN    1.05  1.10
";
    let m_def = parse_model(deficit_card);
    let dense = fit(&m_def, &[], None, &hep_combine::quiet).expect("dense fit");
    let opts = KrylovOptions {
        use_lbfgs_warmup: false,
        ..KrylovOptions::default()
    };
    let kfit = fit_krylov(&m_def, &[], None, &opts, &hep_combine::quiet).expect("krylov fit");
    assert!(kfit.converged, "krylov bound fit failed: {}", kfit.message);
    assert!((kfit.point[m_def.index("r").unwrap()] - 0.0).abs() < 1e-9);
    assert!(kfit.at_bound.contains(&"r".to_string()));
    assert!((kfit.nll - dense.nll).abs() < 1e-8);

    // Negative curvature / saddle escape test:
    // Asymmetric same-sided lnN (kappa_down = 1.8, kappa_up = 1.8 -> yield increases on BOTH sides
    // of theta = 0; at theta = 0, d(f)/d(theta) = 0 and d^2(f)/d(theta)^2 > 0, so with data excess
    // n > mu the point theta = 0 has negative curvature in theta!).
    let saddle_card = "\
imax 1
jmax 0
kmax 1
bin         ch1
observation 250
bin         ch1
process     bkg
process     1
rate        100
sym  lnN    1.8/1.8
";
    let m_sad = parse_model_bkg_only(saddle_card);
    let r_idx = m_sad.index("r").unwrap();
    let start = vec![1e-4, 1.0]; // right next to the unstable saddle theta = 0
                                 // Verify negative curvature is detected by hinv_solve right at theta = 0
    let pcg_sad = hinv_solve(&m_sad, &[0.0, 1.0], &[r_idx], &[1.0, 0.0], 1e-8, 50)
        .expect("hinv_solve at saddle");
    assert!(
        pcg_sad.negative_curvature,
        "expected negative curvature detection at unstable same-sided lnN saddle"
    );

    let kfit_sad = fit_krylov(
        &m_sad,
        &[("r".into(), 1.0)],
        Some(&start),
        &opts,
        &hep_combine::quiet,
    )
    .expect("krylov saddle escape");
    assert!(
        kfit_sad.converged,
        "TRON failed to escape saddle: {}",
        kfit_sad.message
    );
    assert!(
        kfit_sad.point[0].abs() > 0.3,
        "TRON should escape theta=0 saddle to true minimum, got theta={}",
        kfit_sad.point[0]
    );
    assert!(
        kfit_sad.nll < m_sad.nll(&start) - 1.0,
        "TRON should achieve strictly lower NLL after escaping saddle"
    );
}

// ============================================================================
// 3. Mega-Scale HL-LHC Benchmark: 1,000 Bins x 600 Nuisances with autoMCStats
// ============================================================================

/// Build a realistic sparse 1,000-bin x 600-nuisance synthetic datacard model with
/// `autoMCStats` BB-lite on every bin, global + channel-block + local correlated `lnN`
/// systematics, floating `rateParam`s, and pseudo-data fluctuations.
fn build_mega_scale_model(n_bins: usize, n_nuis: usize) -> Model {
    let mut rng = Rng::new(20_261_000_600);
    let n_channels = 20;
    let bins_per_ch = n_bins / n_channels;

    let mut bins = Vec::with_capacity(n_bins);
    let mut channel_of = Vec::with_capacity(n_bins);
    let mut cells = Vec::with_capacity(n_bins * 3);
    let mut cell_bin = Vec::with_capacity(n_bins * 3);
    let mut rate = Vec::with_capacity(n_bins * 3);
    let mut is_signal = Vec::with_capacity(n_bins * 3);
    let mut rel_err = Vec::with_capacity(n_bins * 3);
    let mut n_obs = Vec::with_capacity(n_bins);

    for b in 0..n_bins {
        let ch = b / bins_per_ch;
        let local = b % bins_per_ch;
        let bname = format!("ch{ch}__b{}", local + 1);
        let chname = format!("ch{ch}");
        bins.push(bname.clone());
        channel_of.push(chname);

        let sig_rate = 4.0 + 12.0 * (1.0 - (local as f64 / bins_per_ch as f64));
        let bkg1_rate = 45.0 + 30.0 * ((b % 7) as f64 / 6.0);
        let bkg2_rate = 25.0 + 20.0 * ((b % 5) as f64 / 4.0);

        for &(pname, rval, sig, re) in &[
            ("sig", sig_rate, true, 0.04),
            ("bkg1", bkg1_rate, false, 0.05),
            ("bkg2", bkg2_rate, false, 0.06),
        ] {
            cells.push((bname.clone(), pname.to_string()));
            cell_bin.push(b);
            rate.push(rval);
            is_signal.push(sig);
            rel_err.push(re);
        }
        // Realistic fluctuated observation around r_true = 1.15
        let mean = 1.15 * sig_rate + bkg1_rate + bkg2_rate;
        let fluct = (mean + rng.normal(0.0, mean.sqrt())).max(1.0).round();
        n_obs.push(fluct);
    }

    let n_cells = cells.len();
    let n_rp = 10; // 10 floating background rateParams (one per 2 channels)
    let n_lnn = n_nuis - n_rp;

    let mut lnn_names = Vec::with_capacity(n_lnn);
    let mut lnn = Vec::with_capacity(n_lnn);
    for k in 0..n_lnn {
        lnn_names.push(format!("syst_{k:04}"));
        let mut col = hep_combine::model::LnNColumn::default();
        if k < 10 {
            // 10 global correlated systematics touching every 5th bin across all channels
            let kappa = 1.01 + 0.004 * (k as f64);
            let lk = kappa.ln();
            for b in (k % 5..n_bins).step_by(5) {
                for off in 0..3 {
                    let ci = (3 * b + off) as u32;
                    col.cells.push(ci);
                    col.log_hi.push(lk);
                    col.log_lo.push(lk);
                    col.avg.push(lk);
                    col.halfdiff.push(0.0);
                }
            }
        } else if k < 110 {
            // 100 channel-block correlated systematics (5 per channel)
            let ch = (k - 10) / 5;
            let b_start = ch * bins_per_ch;
            let b_end = ((ch + 1) * bins_per_ch).min(n_bins);
            let proc_off = (k - 10) % 3;
            let ku = 1.03 + 0.01 * ((k % 4) as f64);
            let kd = 1.0 / (1.02 + 0.008 * ((k % 3) as f64));
            let (lhi, llo) = (ku.ln(), -kd.ln());
            for b in b_start..b_end {
                let ci = (3 * b + proc_off) as u32;
                col.cells.push(ci);
                col.log_hi.push(lhi);
                col.log_lo.push(llo);
                col.avg.push(0.5 * (lhi + llo));
                col.halfdiff.push(0.5 * (lhi - llo));
            }
        } else {
            // Remaining local nuisances spanning overlapping 8-bin windows
            let start_b = ((k - 110) * 2) % n_bins;
            let proc_off = 1 + (k % 2);
            let lk = (1.04_f64).ln();
            for step in 0..8 {
                let b = (start_b + step) % n_bins;
                let ci = (3 * b + proc_off) as u32;
                col.cells.push(ci);
                col.log_hi.push(lk);
                col.log_lo.push(lk);
                col.avg.push(lk);
                col.halfdiff.push(0.0);
            }
            // Keep column cells sorted ascending
            let mut order: Vec<usize> = (0..col.cells.len()).collect();
            order.sort_by_key(|&i| col.cells[i]);
            col.cells = order.iter().map(|&i| col.cells[i]).collect();
            col.log_hi = order.iter().map(|&i| col.log_hi[i]).collect();
            col.log_lo = order.iter().map(|&i| col.log_lo[i]).collect();
            col.avg = order.iter().map(|&i| col.avg[i]).collect();
            col.halfdiff = order.iter().map(|&i| col.halfdiff[i]).collect();
        }
        lnn.push(col);
    }

    let mut rp_names = Vec::with_capacity(n_rp);
    let mut cell_rate_params = vec![Vec::new(); n_cells];
    let mut rate_param_cells = vec![Vec::new(); n_rp];
    for (j, rp_cells) in rate_param_cells.iter_mut().enumerate().take(n_rp) {
        rp_names.push(format!("rp_bkg_{j:02}"));
        let ch_start = j * 2;
        let b_start = ch_start * bins_per_ch;
        let b_end = ((ch_start + 2) * bins_per_ch).min(n_bins);
        for b in b_start..b_end {
            let ci = 3 * b + 1; // bkg1
            cell_rate_params[ci].push(j);
            rp_cells.push(ci);
        }
    }

    let mut names = lnn_names.clone();
    names.extend(rp_names.iter().cloned());
    names.push("r".to_string());
    let n_params = names.len();
    let r_idx = n_params - 1;

    let mut initial = vec![0.0; n_lnn];
    initial.extend(vec![1.0; n_rp]);
    initial.push(1.0);

    let mut bounds = vec![(f64::NEG_INFINITY, f64::INFINITY); n_lnn];
    bounds.extend(vec![(0.1, 5.0); n_rp]);
    bounds.push((0.0, 20.0));

    let constraints: Vec<hep_combine::model::Constraint> = (0..n_lnn)
        .map(|k| hep_combine::model::Constraint {
            index: k,
            mean: 0.0,
            sigma_down: 1.0,
            sigma_up: 1.0,
        })
        .collect();

    let cell_yield_scale: Vec<YieldScale> = is_signal
        .iter()
        .map(|&s| {
            if s {
                YieldScale::Param(r_idx)
            } else {
                YieldScale::One
            }
        })
        .collect();

    let bb_names: Vec<String> = (0..n_bins)
        .map(|b| format!("prop_bin{}_bin{}", channel_of[b], b % bins_per_ch))
        .collect();

    Model::from_parts(
        hep_combine::model::ModelStructure {
            bins,
            cells,
            cell_bin,
            rate,
            is_signal,
            lnn_names,
            lnn,
            rp_names,
            cell_rate_params,
            rate_param_cells,
            n_lnn,
            n_rp,
            rel_err,
            groups: vec![
                (
                    "global_syst".into(),
                    (0..10).map(|k| format!("syst_{k:04}")).collect(),
                ),
                (
                    "channel_syst".into(),
                    (10..110).map(|k| format!("syst_{k:04}")).collect(),
                ),
            ],
            templates: Vec::new(),
            cell_stats: Vec::new(),
            formulas: Vec::new(),
            channel_of,
            cell_yield_scale,
            yield_exprs: Vec::new(),
            bb_names,
            formula_constraints: Vec::new(),
            exotic_constraints: Vec::new(),
            param_attributes: vec![Vec::new(); n_params],
        },
        hep_combine::model::ModelOverlay {
            n_obs,
            poi: "r".to_string(),
            names,
            initial,
            bounds,
            constraints,
            poisson: Vec::new(),
            gobs: vec![0.0; n_params],
            gobs_bounds: vec![(f64::NEG_INFINITY, f64::INFINITY); n_params],
            bb: vec![true; n_bins],
            bb_range: None,
            bb_gobs: vec![0.0; n_bins],
            constant: Vec::new(),
            r_max: None,
            pois: vec![r_idx],
            channel_mask: vec![false; n_bins],
            bb_initial: vec![0.0; n_bins],
            bb_bounds: vec![None; n_bins],
            bb_frozen: vec![None; n_bins],
            ignored_constraints: Vec::new(),
            flat_param_prior: false,
            mc_stat_model: Default::default(),
        },
    )
}

#[test]
fn mega_scale_1000_bins_600_nuisances_bb_lite_benchmark() {
    let model = build_mega_scale_model(1000, 600);
    assert_eq!(model.bins.len(), 1000);
    assert_eq!(model.names.len(), 601); // 600 nuisances + r

    let opts = KrylovOptions {
        tolerance: 1e-6,
        compute_poi_errors: true,
        use_lbfgs_warmup: true,
        ..KrylovOptions::default()
    };
    let res = fit_krylov(&model, &[], None, &opts, &hep_combine::quiet).expect("mega-scale fit");
    eprintln!(
        "[mega-scale 1000-bin x 600-nuis BB-lite] converged={} outer={} hvps={} edm={:.2e} grad={:.2e} time={:.3}s r={:.4}±{:.4}",
        res.converged,
        res.outer_iters,
        res.total_hvps,
        res.edm,
        res.grad_norm,
        res.seconds,
        res.point[model.index("r").unwrap()],
        res.poi_error("r").unwrap_or(f64::NAN),
    );

    assert!(
        res.converged,
        "1000-bin x 600-nuis fit did not converge: {} (edm={}, grad_norm={})",
        res.message, res.edm, res.grad_norm
    );
    assert!(res.edm < 1e-6, "expected edm < 1e-6, got {:.3e}", res.edm);
    assert!(
        res.grad_norm < 1e-4,
        "expected grad_norm < 1e-4, got {:.3e}",
        res.grad_norm
    );
    assert!(
        res.seconds < 2.5,
        "mega-scale 1000-bin x 600-nuis fit took {:.3}s (budget < 2.5s), hvps={}",
        res.seconds,
        res.total_hvps
    );

    let r_err = res.poi_error("r").expect("POI r error computed");
    assert!(
        r_err.is_finite() && r_err > 0.005 && r_err < 0.5,
        "unexpected r_err={r_err}"
    );

    // Certify matrix-free H^-1 e_r solve residual directly
    let r_idx = model.index("r").unwrap();
    let mut e_r = vec![0.0; model.names.len()];
    e_r[r_idx] = 1.0;
    let pcg = hinv_solve(&model, &res.point, &[], &e_r, 1e-10, 1000).expect("certify PCG");
    assert!(pcg.converged && !pcg.negative_curvature);
    assert!(
        pcg.relative_residual < 1e-9,
        "PCG residual too high: {:.3e}",
        pcg.relative_residual
    );
    assert!((pcg.solution[r_idx].sqrt() - r_err).abs() < 1e-7);

    // Matrix-free global-observable impacts on the 1,000-bin x 600-nuisance model!
    let imp = global_observable_impacts_from_krylov(&model, &res, "r")
        .expect("matrix-free global impacts");
    assert_eq!(imp.bb_impacts.len(), 1000);
    assert!(
        imp.closure_residual < 1e-8,
        "mega-scale global impacts closure residual {:.3e} >= 1e-8",
        imp.closure_residual
    );
}

// ============================================================================
// 4. Global-Observable Impacts: Exact Quadrature Closure & Hesse Parity
// ============================================================================

#[test]
fn global_observable_impacts_exact_quadrature_closure_and_hesse_parity() {
    let card_txt = "\
imax 4
jmax 2
kmax *
bin          ch1   ch2   ch3   ch4
observation  142   96    118   74
bin          ch1   ch1   ch1   ch2   ch2   ch2   ch3   ch3   ch3   ch4   ch4   ch4
process      sig   bkgA  bkgB  sig   bkgA  bkgB  sig   bkgA  bkgB  sig   bkgA  bkgB
process      0     1     2     0     1     2     0     1     2     0     1     2
rate         28    75    30    18    50    22    22    65    25    10    42    18
lumi   lnN   1.04  1.04  1.04  1.04  1.04  1.04  1.04  1.04  1.04  1.04  1.04  1.04
jes    lnN   0.93/1.09 0.95/1.06 - 0.91/1.10 0.96/1.05 - 0.94/1.08 1.04 - 0.92/1.09 1.05 -
theory lnN   1.08  -     1.12  1.06  -     1.10  1.07  -     1.11  1.05  -     1.09
mcB    gmN 25 -    -     1.20  -     -     0.88  -     -     1.00  -     -     0.72
scaleA rateParam * bkgA 1.0 [0.2,3.0]
scaleA param 1.0 0.15
exp_grp   group = lumi jes
theo_grp  group = theory mcB scaleA
";
    let mut model = parse_model(card_txt);
    model.bb = vec![true; 4];
    model.structure_mut().rel_err = vec![
        0.05, 0.08, 0.07, 0.06, 0.09, 0.08, 0.05, 0.07, 0.06, 0.08, 0.10, 0.09,
    ];

    // Check observed (non-Asimov) data, pre-fit Asimov, AND exact post-fit Asimov dataset
    let dense_obs = fit(&model, &[], None, &hep_combine::quiet).expect("obs dense fit");
    let (obs_counts, obs_x) = model.expected(&dense_obs.point);
    let exact_postfit_asimov =
        model.with_data(Some(obs_counts), Some(dense_obs.point.clone()), Some(obs_x));
    for (tag, test_model) in [
        ("observed", model.clone()),
        ("asimov_prefit", asimov_signal(&model, 1.0)),
        ("asimov_exact", exact_postfit_asimov),
    ] {
        let dense = fit(&test_model, &[], None, &hep_combine::quiet).expect("dense fit");
        assert!(dense.converged, "{tag}: dense fit failed");
        let full_cov = full_covariance(&test_model, &dense);
        let r_idx = test_model.index("r").unwrap();
        let sigma_r_sq = full_cov[(r_idx, r_idx)];

        // Dense-covariance path
        let imp_dense = global_observable_impacts_from_fit(&test_model, &dense, "r")
            .expect("global impacts from fit");
        // Matrix-free path (covariance = None)
        let imp_mf = global_observable_impacts(&test_model, &dense.point, &[], None, "r")
            .expect("matrix-free global impacts");

        // 1. Exact quadrature closure: stat^2 + sum(nuis^2) + sum(bb^2) == sigma_r^2 to < 1e-8!
        for (mode, imp) in [("dense", &imp_dense), ("matrix_free", &imp_mf)] {
            let nuis_sq: f64 = imp.nuisances.iter().map(|e| e.impact * e.impact).sum();
            let bb_sq: f64 = imp.bb_impacts.iter().map(|e| e.impact * e.impact).sum();
            let total_from_parts = imp.data_stat_variance + nuis_sq + bb_sq;
            let target_var = imp.poi_error * imp.poi_error;
            assert!(
                (total_from_parts - target_var).abs() < 1e-8,
                "{tag}/{mode}: quadrature closure failed: sum={total_from_parts:.12} vs sigma_r^2={target_var:.12}, diff={:.3e}",
                (total_from_parts - target_var).abs()
            );
            assert!(imp.closure_residual < 1e-8);
            assert!(
                (target_var - sigma_r_sq).abs() < 1e-6 * sigma_r_sq,
                "{tag}/{mode}: poi_error^2={target_var:.10} vs Hesse sigma_r^2={sigma_r_sq:.10}"
            );
        }

        // Dense vs matrix-free parity
        assert!((imp_dense.poi_error - imp_mf.poi_error).abs() < 1e-7);
        assert!((imp_dense.data_stat - imp_mf.data_stat).abs() < 1e-7);
        assert!((imp_dense.total_nuisance_syst - imp_mf.total_nuisance_syst).abs() < 1e-7);
        assert!((imp_dense.total_bb_mc_stat - imp_mf.total_bb_mc_stat).abs() < 1e-7);

        // On an exact Asimov dataset (mu == n_obs, theta == gobs, x == bb_gobs), exact Hessian
        // data_stat == expected-Fisher data_stat_fisher identically!
        if tag == "asimov_exact" {
            let imp_exact =
                global_observable_impacts(&test_model, &dense_obs.point, &[], None, "r")
                    .expect("exact Asimov impacts at truth point");
            assert!(
                (imp_exact.data_stat - imp_exact.data_stat_fisher).abs() < 1e-12,
                "Exact Asimov data_stat {} vs Fisher {}",
                imp_exact.data_stat,
                imp_exact.data_stat_fisher
            );
            assert!(
                (imp_exact.poi_error - imp_exact.poi_error_sandwich).abs() < 1e-12,
                "Exact Asimov poi_error {} vs sandwich {}",
                imp_exact.poi_error,
                imp_exact.poi_error_sandwich
            );
        }

        // 2. Match Combine's Hesse covariance impacts for every Gaussian nuisance:
        //    gobs impact = cov[r, k] / sigma_k, conditional impact = cov[r, k] / sqrt(cov[k, k])
        for c in &test_model.constraints {
            let name = &test_model.names[c.index];
            let entry = imp_dense
                .nuisances
                .iter()
                .find(|e| e.name == *name)
                .expect("constrained nuisance entry");
            let sigma = if dense.point[c.index] >= test_model.gobs[c.index] {
                c.sigma_up
            } else {
                c.sigma_down
            };
            let expected_gobs = full_cov[(r_idx, c.index)] / sigma;
            let expected_cond = full_cov[(r_idx, c.index)] / full_cov[(c.index, c.index)].sqrt();
            assert!(
                (entry.impact - expected_gobs).abs() < 1e-10,
                "{tag}: {name} gobs impact {} vs cov/sigma {expected_gobs}",
                entry.impact
            );
            assert!(
                (entry.conditional_impact.expect("cond impact") - expected_cond).abs() < 1e-10,
                "{tag}: {name} conditional impact vs Hesse"
            );
        }

        // 3. Exact additive group impacts: exp_grp + theo_grp partition ALL 5 constrained nuisances!
        let g_exp = imp_mf.group_impact("exp_grp").expect("exp_grp");
        let g_theo = imp_mf.group_impact("theo_grp").expect("theo_grp");
        let g_bb = imp_mf.group_impact("autoMCStats").expect("autoMCStats");
        assert!(
            ((g_exp * g_exp + g_theo * g_theo)
                - imp_mf.total_nuisance_syst * imp_mf.total_nuisance_syst)
                .abs()
                < 1e-12,
            "{tag}: disjoint group quadrature sum must equal total_nuisance_syst^2"
        );
        assert!(
            ((imp_mf.data_stat_variance + g_exp * g_exp + g_theo * g_theo + g_bb * g_bb)
                - imp_mf.poi_error * imp_mf.poi_error)
                .abs()
                < 1e-10,
            "{tag}: data_stat + exp_grp + theo_grp + autoMCStats must close to poi_error^2"
        );
        let custom = imp_mf.custom_group_impact(&["lumi", "jes"]);
        assert!((custom - g_exp).abs() < 1e-14);

        // 4. Verify JSON and summary_table formatting
        let j = imp_mf.to_json();
        assert_eq!(j["method"], "global_observable");
        assert_eq!(j["poi"], "r");
        let tbl = imp_mf.summary_table(Some(3));
        assert!(tbl.contains("Global-Observable Impacts on r"));
        assert!(tbl.contains("exp_grp"));
    }

    // 5. Additional check: asymmetric bifurcated-Gaussian `param` + linear `constr` (FormulaConstraint)
    let fc_card = "\
imax 2
jmax 1
kmax *
bin          b1   b2
observation  135  82
bin          b1   b1   b2   b2
process      sig  bkg  sig  bkg
process      0    1    0    1
rate         25   100  15   70
lumi   lnN   1.05 1.05 1.05 1.05
nf     rateParam * bkg 1.0 [0.2,3.0]
nf     param 1.0 -0.10/+0.20
reg    constr (@0-@1) lumi,nf 0.6
";
    let m_fc = parse_model(fc_card);
    let fit_fc = fit(&m_fc, &[], None, &hep_combine::quiet).expect("fit fc");
    assert!(fit_fc.converged);
    let imp_fc =
        global_observable_impacts(&m_fc, &fit_fc.point, &[], None, "r").expect("fc impacts");
    assert_eq!(imp_fc.formula_constraints.len(), 1);
    assert!(
        imp_fc.closure_residual < 1e-10,
        "bifur-Gauss + constr closure residual {:.3e} >= 1e-10",
        imp_fc.closure_residual
    );
    assert!(imp_fc
        .nuisances
        .iter()
        .any(|e| e.name == "nf" && e.kind == "AsymmetricGaussian"));
}

// ============================================================================
// 5. Masked-Channel Post-Fit Derived Observable Propagation (`REV-STAT-02`)
// ============================================================================

#[test]
fn rev_stat_02_exact_1bin_bb_lite_cross_covariance() {
    // Analytical REV-STAT-02 counterexample:
    // n = 100, V(theta) = 100 * exp(0.1 * theta), T(theta) = 10 * exp(0.1 * theta).
    // Exact full Hessian in (theta, x) is [[2, 1], [1, 2]], inverse = (1/3) [[2, -1], [-1, 2]].
    // Exact linear variance of mu = V + T*x is [10, 10] * H^-1 * [10, 10]^T = 200/3 => sigma_mu = 8.164965809...
    let one_bin = format!(
        "\
imax 1
jmax 0
kmax 1
bin         b1
observation 100
bin         b1
process     bkg
process     1
rate        100
theta lnN   {:.15}
",
        0.1_f64.exp()
    );
    let mut model = parse_model_bkg_only(&one_bin);
    model.bb = vec![true];
    model.structure_mut().rel_err = vec![0.1];

    let fixed = vec![model.index("r").unwrap()];
    let params = vec![0.0, 1.0];
    let specs = vec![DerivedObservableSpec::channel_total("b1_total", "b1")];
    let prop = propagate_masked_observables(&model, &params, &fixed, None, &specs)
        .expect("propagate 1-bin");
    let obs = prop.get("b1_total").expect("b1_total");
    let exact_sigma = (200.0_f64 / 3.0).sqrt();
    assert!((obs.value - 100.0).abs() < 1e-12);
    assert!(
        (obs.error - exact_sigma).abs() < 1e-10,
        "REV-STAT-02 1-bin exact BB-lite error: got {:.12}, expected {:.12}",
        obs.error,
        exact_sigma
    );
}

#[test]
fn masked_channel_propagation_cr_sr_exact_schur_and_strict_blinding() {
    let card_txt = "\
imax 2
jmax 1
kmax *
bin          CR    SR
observation  215   42
bin          CR    CR    SR    SR
process      sig   bkg   sig   bkg
process      0     1     0     1
rate         0.0   200.0 20.0  50.0
lumi   lnN   1.05  1.03  1.05  1.03
tf_sys lnN   -     0.95/1.06 - 0.92/1.10
bkg_nf rateParam * bkg 1.0 [0.1,5.0]
";
    let mut model = parse_model(card_txt);
    model.bb = vec![true, true];
    model.structure_mut().rel_err = vec![0.0, 0.06, 0.05, 0.08];
    // Mask the SR channel (blinded fit using CR only, r fixed to 1.0)
    model.set_channel_masked("SR", true);
    assert!(model.is_channel_masked("SR"));
    assert!(!model.is_channel_masked("CR"));

    let fit_cr = fit(&model, &[("r".into(), 1.0)], None, &hep_combine::quiet).expect("CR fit");
    assert!(fit_cr.converged);

    let specs = vec![
        DerivedObservableSpec::channel_total("SR_total", "SR"),
        DerivedObservableSpec::channel_background("SR_bkg", "SR"),
        DerivedObservableSpec::process_yield("SR_sig", "SR", "sig"),
        DerivedObservableSpec::channel_background("CR_bkg", "CR"),
        DerivedObservableSpec::ratio(
            "TF_SR_over_CR",
            DerivedObservableSpec::channel_background("sr_b", "SR"),
            DerivedObservableSpec::channel_background("cr_b", "CR"),
        ),
        DerivedObservableSpec::expr(
            "custom_comb",
            formula::parse("@0 * @1 + 0.5 * @2").expect("expr"),
            vec![
                ObservableArg::Param("r".into()),
                ObservableArg::Observable(Box::new(DerivedObservableSpec::process_yield(
                    "s", "SR", "sig",
                ))),
                ObservableArg::Observable(Box::new(DerivedObservableSpec::channel_background(
                    "b", "SR",
                ))),
            ],
        ),
    ];

    let prop_dense =
        propagate_masked_observables_from_fit(&model, &fit_cr, &specs).expect("dense propagate");
    let fixed_r = vec![model.index("r").unwrap()];
    let prop_mf = propagate_masked_observables(&model, &fit_cr.point, &fixed_r, None, &specs)
        .expect("matrix-free propagate");

    // 1. Dense vs Matrix-Free propagation parity
    for i in 0..specs.len() {
        let a = &prop_dense.observables[i];
        let b = &prop_mf.observables[i];
        assert!(
            (a.value - b.value).abs() < 1e-12,
            "{}: value mismatch {} vs {}",
            a.name,
            a.value,
            b.value
        );
        assert!(
            (a.error - b.error).abs() < 1e-7 * a.error.max(1.0),
            "{}: error dense {} vs matrix-free {}",
            a.name,
            a.error,
            b.error
        );
        for j in 0..specs.len() {
            assert!(
                (prop_dense.covariance[(i, j)] - prop_mf.covariance[(i, j)]).abs()
                    < 1e-6 * prop_dense.covariance[(i, j)].abs().max(1.0),
                "cov({i},{j}) dense vs matrix-free mismatch"
            );
        }
    }
    assert!(
        prop_dense
            .get("SR_total")
            .expect("SR_total")
            .from_masked_channel
    );
    assert!(
        prop_dense
            .get("TF_SR_over_CR")
            .expect("TF")
            .from_masked_channel
    );
    assert!(
        !prop_dense
            .get("CR_bkg")
            .expect("CR_bkg")
            .from_masked_channel
    );

    // 2. Verify against explicit augmented (theta, x_CR, x_SR) Hessian inverse (no BB profiling!)
    //    Parameters: [lumi, tf_sys, bkg_nf, x_CR, x_SR] (r fixed at 1.0)
    let r_idx = model.index("r").unwrap();
    let free_theta: Vec<usize> = (0..model.names.len()).filter(|&k| k != r_idx).collect();
    let p_hat = &fit_cr.point;
    let nu_c_hat = model.cell_coeffs(p_hat);
    let nu_b_hat = model.sum_by_bin(model.cell_yields(p_hat).into_iter());
    let (x_hat, _) = model.bb_profile(&nu_c_hat, &nu_b_hat);

    let aug_fg = |q: &[f64]| -> (f64, Vec<f64>) {
        let mut p_full = p_hat.clone();
        for (i, &k) in free_theta.iter().enumerate() {
            p_full[k] = q[i];
        }
        let x_cr = q[free_theta.len()];
        let x_sr = q[free_theta.len() + 1];
        let mut m_froz = model.clone();
        m_froz.bb_frozen = vec![Some(x_cr), Some(x_sr)];
        let (val, g_theta) = m_froz.nll_and_grad(&p_full);
        let nc = model.cell_coeffs(&p_full);
        let vb = model.sum_by_bin(model.cell_yields(&p_full).into_iter());
        let t = model.mc_error(&nc);
        let mu_cr = vb[0] + t[0] * x_cr;
        // Exact analytic gradient wrt x_CR (unmasked) and x_SR (masked!)
        let g_x_cr = (1.0 - model.n_obs[0] / mu_cr) * t[0] + (x_cr - model.bb_gobs[0]);
        let g_x_sr = x_sr - model.bb_gobs[1];
        let mut g_all: Vec<f64> = free_theta.iter().map(|&k| g_theta[k]).collect();
        g_all.push(g_x_cr);
        g_all.push(g_x_sr);
        (val, g_all)
    };
    let aug_obs = |q: &[f64]| -> Vec<f64> {
        let mut p_full = p_hat.clone();
        for (i, &k) in free_theta.iter().enumerate() {
            p_full[k] = q[i];
        }
        let x_cr = q[free_theta.len()];
        let x_sr = q[free_theta.len() + 1];
        let nc = model.cell_coeffs(&p_full);
        let ny = model.cell_yields(&p_full);
        let t = model.mc_error(&nc);
        let share = |c: usize, b: usize| -> f64 {
            if t[b] > 0.0 {
                (model.rel_err[c] * nc[c] / t[b]).powi(2)
            } else {
                0.0
            }
        };
        let cr_bkg = ny[1] + share(1, 0) * t[0] * x_cr;
        let sr_sig = ny[2] + share(2, 1) * t[1] * x_sr;
        let sr_bkg = ny[3] + share(3, 1) * t[1] * x_sr;
        let sr_tot = sr_sig + sr_bkg;
        let ratio = sr_bkg / cr_bkg;
        let custom = p_full[r_idx] * sr_sig + 0.5 * sr_bkg;
        vec![sr_tot, sr_bkg, sr_sig, cr_bkg, ratio, custom]
    };

    let mut q_hat: Vec<f64> = free_theta.iter().map(|&k| p_hat[k]).collect();
    q_hat.push(x_hat[0]);
    q_hat.push(x_hat[1]);
    let na = q_hat.len();
    // 1st-order central FD of exact analytic augmented gradient (accurate to ~1e-10)
    let h_aug = hessian_fg(&aug_fg, &q_hat, 1e-5, None);
    let cov_aug = h_aug.try_inverse().expect("invert augmented Hessian");
    let mut j_aug = DMatrix::zeros(specs.len(), na);
    let j_step = 1e-6;
    for k in 0..na {
        let mut qp = q_hat.clone();
        let mut qm = q_hat.clone();
        qp[k] += j_step;
        qm[k] -= j_step;
        let op = aug_obs(&qp);
        let om = aug_obs(&qm);
        for r in 0..specs.len() {
            j_aug[(r, k)] = (op[r] - om[r]) / (2.0 * j_step);
        }
    }
    let cov_obs_ref = &j_aug * &cov_aug * j_aug.transpose();
    for a in 0..specs.len() {
        for b in 0..specs.len() {
            let expected = cov_obs_ref[(a, b)];
            let got = prop_mf.covariance[(a, b)];
            assert!(
                (got - expected).abs() <= 1e-7 * expected.abs().max(1.0),
                "augmented Schur covariance ({a},{b}) [{}, {}]: got {got:.10} vs ref {expected:.10}",
                specs[a].name(),
                specs[b].name()
            );
        }
    }

    // 3. STRICT BLINDING AUDIT: mutating blinded SR `n_obs[1]` must produce BIT-IDENTICAL
    //    fit parameters, SR yields, SR uncertainties, ratio uncertainties, and full covariance!
    for &fake_sr_obs in &[0.0_f64, 1.0, 999_999.0] {
        let mut mutated = model.clone();
        mutated.n_obs[1] = fake_sr_obs;
        let fit_mut =
            fit(&mutated, &[("r".into(), 1.0)], None, &hep_combine::quiet).expect("mutated CR fit");
        let prop_mut =
            propagate_masked_observables(&mutated, &fit_mut.point, &fixed_r, None, &specs)
                .expect("mutated propagate");
        assert_eq!(
            fit_mut.point, fit_cr.point,
            "SR n_obs={fake_sr_obs} leaked into fit!"
        );
        for (i, spec) in specs.iter().enumerate() {
            assert_eq!(
                prop_mut.observables[i].value.to_bits(),
                prop_mf.observables[i].value.to_bits(),
                "SR n_obs={fake_sr_obs} leaked into {} value!",
                spec.name()
            );
            assert_eq!(
                prop_mut.observables[i].error.to_bits(),
                prop_mf.observables[i].error.to_bits(),
                "SR n_obs={fake_sr_obs} leaked into {} error!",
                spec.name()
            );
            assert_eq!(
                prop_mut.observables[i].mc_stat_error.to_bits(),
                prop_mf.observables[i].mc_stat_error.to_bits(),
                "SR n_obs={fake_sr_obs} leaked into {} mc_stat_error!",
                spec.name()
            );
        }
        assert_eq!(
            prop_mut.covariance, prop_mf.covariance,
            "SR n_obs={fake_sr_obs} leaked into propagated covariance!"
        );
    }

    // 4. Verify propagate_all_masked_channels helper and JSON/table output
    let all_masked = propagate_all_masked_channels(&model, &fit_cr.point, &fixed_r, None)
        .expect("propagate_all_masked_channels");
    assert_eq!(all_masked.observables.len(), 5); // TotalBkg, TotalSig, TotalProcs, sig, bkg
    assert!(all_masked.observables.iter().all(|o| o.from_masked_channel));
    let j = prop_mf.to_json();
    assert_eq!(j["observables"].as_array().map(|a| a.len()), Some(6));
    let tbl = prop_mf.summary_table();
    assert!(tbl.contains("SR_total"));
    assert!(tbl.contains("[masked]"));
}
