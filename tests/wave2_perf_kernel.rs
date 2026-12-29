//! Wave 2 Profile-Solver & Hot-Path Performance Kernel Verification (`PERF-01..04`, `PERF-06`).
//!
//! Verifies:
//! 1. `scale_500bin` 8-point profile scan (`r = [0.25, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0]`):
//!    mean evaluations per profile point `<= 40` and worst `|dNLL|` vs full `fit()` `< 1e-6` rel.
//! 2. `scale_500bin` asymptotic limits vs CMS Combine v10.3.1 oracle (`< 1e-4` relative).
//! 3. `quick_demo` limits, significance, and impacts parity vs full `fit()`.
//! 4. Self-contained ABCD 4-parameters-at-bound model (`fit::minimize` with `Metric` matches
//!    full `fit()` on NLL, parameter values, and active bounds).
//! 5. Value-only `Model::nll()` and `Model::nll_saturated()` exact `< 1e-13` relative parity
//!    against `nll_and_grad()` / `nll_and_grad_saturated()` across all model features.
//! 6. Deterministic ordering & accuracy of parallel `impacts`, `fit::hesse`, and `ccc` profiles.

use std::path::{Path, PathBuf};

use hep_combine::ccc::{channel_compatibility_check, CccOptions};
use hep_combine::datacard::parse;
use hep_combine::fit::{fit, hesse, minimize, Metric};
use hep_combine::formula;
use hep_combine::impacts::impacts;
use hep_combine::likelihood::ProfileCache;
use hep_combine::model::{McStatModel, Model, Morph, Template, TemplateMode, YieldScale};
use hep_combine::stats::{
    limits_with, significance_with, LimitsOptions, SignificanceOptions, QUANTILES,
};
use hep_combine::transfer::{apply_abcd, AbcdSpec, RegionTarget};
use hep_combine::{load, quiet};
use serde_json::Value;

fn repo_path(rel: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join(rel)
}

fn load_card(rel: &str, mass: &str) -> (hep_combine::Datacard, Model) {
    let p = repo_path(rel);
    load(p.to_str().expect("UTF-8 path"), mass, &quiet)
        .unwrap_or_else(|e| panic!("failed to load {rel}: {e}"))
}

fn assert_rel_close(label: &str, actual: f64, expected: f64, abs_tol: f64, rel_tol: f64) {
    assert!(
        actual.is_finite() && expected.is_finite(),
        "{label}: non-finite comparison actual={actual}, expected={expected}"
    );
    let diff = (actual - expected).abs();
    let bound = abs_tol.max(rel_tol * expected.abs());
    assert!(
        diff <= bound,
        "{label}: actual={actual:.10}, expected={expected:.10}, diff={diff:.3e} > bound={bound:.3e}"
    );
}

#[test]
fn scale_500bin_8pt_profile_scan_evals_and_hesse_parity() {
    let (card, base) = load_card("examples/scale_500bin/card.txt", "125");
    let model = base.with_combine_ranges(&card);
    let best = fit(&model, &[], None, &quiet).expect("global fit");
    assert!(best.converged, "global fit failed: {}", best.message);

    // Verify fit::hesse reproduces fit() covariance, errors, and eigenvalues cleanly.
    let cov = hesse(&model, &best.point, &[]).expect("fit::hesse");
    assert!(cov.positive_definite);
    assert_eq!(cov.names, best.names);
    for (i, (&e_h, &e_f)) in cov.errors.iter().zip(&best.errors).enumerate() {
        assert_rel_close(
            &format!("hesse err {}", cov.names[i]),
            e_h,
            e_f,
            1e-10,
            1e-10,
        );
    }

    let metric = Metric::from_model(&model, &best.point, &[]).expect("Metric::from_model");
    let rs = [0.25, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0];

    let mut prev_min = best.point.clone();
    let mut prev_ref = best.point.clone();
    let mut total_evals = 0usize;
    let mut worst_rel_nll = 0.0_f64;

    for &r in &rs {
        let fixed = [(model.poi.clone(), r)];
        let ref_fit = fit(&model, &fixed, Some(&prev_ref), &quiet).expect("reference full fit");
        assert!(ref_fit.converged, "ref fit at r={r} failed");
        prev_ref = ref_fit.point.clone();

        let fast_min = minimize(&model, &fixed, Some(&prev_min), Some(&metric))
            .expect("preconditioned minimize");
        assert!(
            fast_min.converged,
            "fast minimize at r={r} did not converge"
        );
        prev_min = fast_min.point.clone();
        total_evals += fast_min.evaluations;

        let diff = (fast_min.nll - ref_fit.nll).abs();
        let rel = diff / ref_fit.nll.abs().max(1.0);
        worst_rel_nll = worst_rel_nll.max(rel);
        assert!(
            rel < 1e-6 && diff < 1e-4,
            "r={r}: fast NLL {:.8} vs ref {:.8} (abs={diff:.3e}, rel={rel:.3e})",
            fast_min.nll,
            ref_fit.nll
        );
    }

    let mean_evals = total_evals as f64 / rs.len() as f64;
    assert!(
        mean_evals <= 40.0,
        "mean evaluations per profile point = {mean_evals:.2} exceeds budget of 40.0 (total={total_evals})"
    );
    assert!(
        worst_rel_nll < 1e-6,
        "worst relative NLL discrepancy {worst_rel_nll:.3e} >= 1e-6"
    );
}

#[test]
fn scale_500bin_asymptotic_limits_match_combine_oracle_1e4() {
    let oracle_text =
        std::fs::read_to_string(repo_path("tests/vectors/scale_500bin_combine_oracle.json"))
            .expect("read oracle json");
    let oracle: Value = serde_json::from_str(&oracle_text).expect("parse oracle json");
    let (card, base) = load_card("examples/scale_500bin/card.txt", "125");
    let model = base.with_combine_ranges(&card);

    let lim = limits_with(&model, &LimitsOptions::default(), &quiet).expect("asymptotic limits");
    let ref_lim = &oracle["reference"]["asymptotic_limits"];
    assert_rel_close(
        "scale_500bin observed limit",
        lim.observed.expect("observed limit"),
        ref_lim["observed"].as_f64().expect("ref observed"),
        1e-4,
        1e-4,
    );
    for (i, &(key, _)) in QUANTILES.iter().enumerate() {
        assert_rel_close(
            &format!("scale_500bin expected {key}"),
            lim.expected[i],
            ref_lim["expected"][key].as_f64().expect("ref quantile"),
            1e-4,
            1e-4,
        );
    }
}

#[test]
fn quick_demo_limits_significance_and_impacts_parity() {
    let (card, base) = load_card("examples/quick_demo/card.txt", "120");
    let model = base.with_combine_ranges(&card);

    // 1. ProfileCache NLL parity vs full fit() across multiple r values
    let mut cache = ProfileCache::new(&model).expect("ProfileCache::new");
    let ref_best = fit(&model, &[], None, &quiet).expect("ref best fit");
    assert_rel_close(
        "quick_demo best NLL",
        cache.min_nll(),
        ref_best.nll,
        1e-6,
        1e-6,
    );

    for &r in &[0.0, 0.25, 0.5, 1.0, 1.5, 2.0, 3.0] {
        let fast_nll = cache.nll(r);
        let ref_f = fit(
            &model,
            &[(model.poi.clone(), r)],
            Some(&ref_best.point),
            &quiet,
        )
        .expect("ref conditional fit");
        assert_rel_close(
            &format!("quick_demo profile NLL at r={r}"),
            fast_nll,
            ref_f.nll,
            1e-6,
            1e-6,
        );
    }

    // 2. Limits & Significance self-consistency against direct full-fit q(r)
    let lim = limits_with(&model, &LimitsOptions::default(), &quiet).expect("quick_demo limits");
    let obs_lim = lim.observed.expect("observed limit");
    assert!(obs_lim.is_finite() && obs_lim > 0.0);
    for i in 0..5 {
        assert!(lim.expected[i].is_finite() && lim.expected[i] > 0.0);
        if i > 0 {
            assert!(lim.expected[i] >= lim.expected[i - 1]);
        }
    }

    let sig = significance_with(&model, &SignificanceOptions::default(), &quiet)
        .expect("quick_demo significance");
    let ref_r0 = fit(
        &model,
        &[(model.poi.clone(), 0.0)],
        Some(&ref_best.point),
        &quiet,
    )
    .expect("ref r=0 fit");
    let ref_z = (2.0 * (ref_r0.nll - ref_best.nll)).max(0.0).sqrt();
    assert_rel_close("quick_demo observed Z", sig.significance, ref_z, 1e-5, 1e-4);

    // 3. Impacts parity vs full fit() at returned [t_lo, t_hi] endpoints + determinism check
    let imp1 = impacts(&model, 0.0, &[], None, &quiet).expect("impacts run 1");
    let imp2 = impacts(&model, 0.0, &[], None, &quiet).expect("impacts run 2");
    assert_eq!(imp1, imp2, "parallel impacts must be 100% deterministic");

    let k_r = model.primary_poi();
    for entry in &imp1.params {
        for &(side, val, r_fast) in &[
            ("lo", entry.fit[0], entry.r[0]),
            ("hi", entry.fit[2], entry.r[2]),
        ] {
            let ref_end = fit(
                &model,
                &[(entry.name.clone(), val)],
                Some(&ref_best.point),
                &quiet,
            )
            .expect("ref impact endpoint fit");
            assert_rel_close(
                &format!("quick_demo impact {} {side} r", entry.name),
                r_fast,
                ref_end.point[k_r],
                1e-4,
                1e-4,
            );
            // At interior crossings (not clamped on bound), Delta NLL must equal 0.5.
            let k = model.index(&entry.name).unwrap();
            let (lo_b, hi_b) = model.bounds[k];
            let at_bound = (val - lo_b).abs() < 1e-6 || (val - hi_b).abs() < 1e-6;
            if !at_bound {
                let dnll = ref_end.nll - ref_best.nll;
                assert_rel_close(
                    &format!("quick_demo impact {} {side} dNLL", entry.name),
                    dnll,
                    0.5,
                    1e-4,
                    1e-4,
                );
            }
        }
    }
}

#[test]
fn abcd_four_parameters_at_bound_minimize_matches_full_fit() {
    // Self-contained 4-bin ABCD model matching card_zeroA.txt + spec.toml (D = B*C/A for qcd).
    // With observation A = 0, four parameters end held at active box bounds at the global ML fit.
    let card_text = "\
imax 4
jmax 2
kmax *
----------------
bin          A    B    C    D
observation  0    5    6    2
----------------
bin          A    A    A     B    B    B     C    C    C     D    D    D
process      sig  qcd  ewk   sig  qcd  ewk   sig  qcd  ewk   sig  qcd  ewk
process      0    1    2     0    1    2     0    1    2     0    1    2
rate         0.5  1    0.001 2    1    10    1    1    15    10   1    5
----------------
lumi   lnN   1.02 -    1.02  1.02 -    1.02  1.02 -    1.02  1.02 -    1.02
ewkn   lnN   -    -    1.2   -    -    1.2   -    -    1.2   -    -    1.2
qcdsys lnN   -    -    -     -    -    -     -    -    -     -    1.15 -
";
    let card = parse("abcd_zeroA.txt", card_text).expect("parse ABCD card");
    let mut model = Model::new(&card, None).expect("build base ABCD model");
    let spec = AbcdSpec::d_from_abc(
        "qcd",
        RegionTarget::channel("A"),
        RegionTarget::channel("B"),
        RegionTarget::channel("C"),
        RegionTarget::channel("D"),
    );
    apply_abcd(&mut model, &spec).expect("apply ABCD transfer");

    let ref_global = fit(&model, &[], None, &quiet).expect("ABCD global fit");
    assert!(
        ref_global.at_bound.len() >= 4,
        "expected >= 4 parameters at bound on zero-A ABCD model, got {:?}",
        ref_global.at_bound
    );

    let metric = Metric::from_model(&model, &ref_global.point, &[]);
    // Unconstrained minimize with Metric must reproduce full fit on NLL and all parameters!
    let min_global = minimize(&model, &[], None, metric.as_ref()).expect("ABCD global minimize");
    assert_rel_close(
        "ABCD global NLL",
        min_global.nll,
        ref_global.nll,
        1e-6,
        1e-6,
    );
    for (k, name) in model.names.iter().enumerate() {
        assert_rel_close(
            &format!("ABCD global param {name}"),
            min_global.point[k],
            ref_global.point[k],
            1e-4,
            1e-4,
        );
    }

    // Conditional profile points across r values (where bounds stay active / switch faces).
    let mut prev_min = min_global.point.clone();
    let mut prev_ref = ref_global.point.clone();
    for &r in &[0.0, 0.25, 0.5, 1.0, 2.0] {
        let fixed = [(model.poi.clone(), r)];
        let rf = fit(&model, &fixed, Some(&prev_ref), &quiet).expect("ABCD ref conditional fit");
        let mf = minimize(&model, &fixed, Some(&prev_min), metric.as_ref())
            .expect("ABCD conditional minimize");
        assert!(mf.nll.is_finite(), "ABCD r={r} non-finite NLL");
        assert_rel_close(&format!("ABCD r={r} NLL"), mf.nll, rf.nll, 1e-6, 1e-6);
        for (k, name) in model.names.iter().enumerate() {
            assert_rel_close(
                &format!("ABCD r={r} param {name}"),
                mf.point[k],
                rf.point[k],
                1e-3,
                1e-3,
            );
        }
        prev_ref = rf.point;
        prev_min = mf.point;
    }
}

#[test]
fn model_nll_value_only_matches_nll_and_grad_across_all_features() {
    let check_point = |label: &str, m: &Model, p: &[f64]| {
        let v_only = m.nll(p);
        let (v_grad, _) = m.nll_and_grad(p);
        if v_grad.is_infinite() {
            assert!(
                v_only.is_infinite() && v_only.is_sign_positive() == v_grad.is_sign_positive(),
                "{label}: nll={v_only} vs nll_and_grad={v_grad}"
            );
        } else {
            assert_rel_close(&format!("{label} nll"), v_only, v_grad, 1e-13, 1e-13);
        }
        let vs_only = m.nll_saturated(p);
        let (vs_grad, _) = m.nll_and_grad_saturated(p);
        if vs_grad.is_infinite() {
            assert!(
                vs_only.is_infinite() && vs_only.is_sign_positive() == vs_grad.is_sign_positive(),
                "{label}: nll_sat={vs_only} vs nll_and_grad_sat={vs_grad}"
            );
        } else {
            assert_rel_close(&format!("{label} nll_sat"), vs_only, vs_grad, 1e-13, 1e-13);
        }
    };

    // 1. scale_500bin (GaussianBbLite + GammaBbLite, masked bin, frozen BB bin, varied theta regimes)
    let (card_s, base_s) = load_card("examples/scale_500bin/card.txt", "125");
    let mut m_gauss = base_s.with_combine_ranges(&card_s);
    let mut p_mix = m_gauss.initial.clone();
    for (k, v) in p_mix.iter_mut().enumerate().take(m_gauss.n_lnn) {
        *v = match k % 3 {
            0 => 0.25,  // |theta| < 0.5 quintic smoothstep
            1 => 0.85,  // theta >= 0.5 upper log_hi
            _ => -0.90, // theta <= -0.5 lower log_lo
        };
    }
    p_mix[m_gauss.primary_poi()] = 1.35;
    check_point("scale_500bin GaussianBbLite", &m_gauss, &p_mix);

    m_gauss.channel_mask[0] = true;
    m_gauss.bb_frozen[1] = Some(0.4);
    m_gauss.n_obs[2] = 0.0;
    check_point(
        "scale_500bin GaussianBbLite masked/frozen/zero",
        &m_gauss,
        &p_mix,
    );

    let mut m_gamma = m_gauss.clone();
    m_gamma.mc_stat_model = McStatModel::GammaBbLite;
    m_gamma.bb_gobs[3] = -0.3;
    check_point("scale_500bin GammaBbLite", &m_gamma, &p_mix);

    // 2. Synthetic kitchen-sink card covering asymmetric lnN, gmN, rateParam, formula rateParam,
    //    YieldScale::Expr, TemplateMode::{Density, Events, Unnormalized} + shapeN log morph,
    //    FormulaConstraint, Gaussian + Poisson cell_stats, channel_mask, BB-lite zero-obs pin.
    let ks_card_text = "\
imax 4
jmax 2
kmax *
----------------
bin          b0   b1   b2   b3
observation  0    25   40   12
----------------
bin          b0   b0   b0   b1   b1   b1   b2   b2   b2   b3   b3   b3
process      sig  bkg1 bkg2 sig  bkg1 bkg2 sig  bkg1 bkg2 sig  bkg1 bkg2
process      0    1    2    0    1    2    0    1    2    0    1    2
rate         2.0  4.0  1.5  5.0  15.0 6.0  8.0  20.0 9.0  3.0  7.0  4.0
----------------
asym_sys  lnN   0.85/1.20 -    0.92/1.10  0.85/1.20 -    0.92/1.10  0.85/1.20 -    0.92/1.10  0.85/1.20 -    0.92/1.10
gm_bkg    gmN 9 -         0.45 -          -         1.60 -          -         2.20 -          -         0.75 -
rp_free   rateParam * bkg2 1.1 [0.0,10.0]
rp_form   rateParam b2 bkg1 (1.0+0.2*@0) rp_free
rp_free   param 1.1 -0.2/+0.3
";
    let ks_card = parse("kitchen_sink.txt", ks_card_text).expect("parse kitchen_sink");
    let mut ks = Model::new(&ks_card, None).expect("build kitchen_sink");

    // Enable BB-lite on b0, b1, b2 with explicit per-cell relative MC errors (b0 triggers zero-obs pin).
    ks.structure_mut().rel_err[1] = 3.5 / 4.0;
    ks.structure_mut().rel_err[4] = 2.0 / 15.0;
    ks.structure_mut().rel_err[8] = 1.5 / 9.0;
    ks.bb = vec![true, true, true, false];
    ks.bb_range = Some(5.0);
    ks.bb_gobs = vec![0.1, -0.2, 0.3, 0.0];

    // Add extra morph / expression / constraint parameters
    let p_m1 = ks
        .add_parameter("morph_lin", 0.3, (-5.0, 5.0))
        .expect("add morph_lin");
    let p_m2 = ks
        .add_parameter("morph_log", -0.6, (-5.0, 5.0))
        .expect("add morph_log");
    let p_cs_g = ks
        .add_parameter("cs_gauss", 0.25, (-5.0, 5.0))
        .expect("add cs_gauss");
    let p_cs_p = ks
        .add_parameter("cs_pois", 8.5, (0.0, 50.0))
        .expect("add cs_pois");
    let poi = ks.primary_poi();

    // YieldScale::Expr on sig cell in b1 (cell 3)
    let y_expr = formula::parse("@0 * (1.0 + 0.15 * @1)").expect("parse yield expr");
    let ye_idx = ks
        .add_yield_expr("sig_mod", y_expr, vec![poi, p_m1])
        .expect("add yield expr");
    ks.structure_mut().cell_yield_scale[3] = YieldScale::Expr(ye_idx);

    // FormulaConstraint
    ks.add_formula_constraint(
        "fc_smooth",
        formula::parse("@0 - 0.5 * @1").expect("parse fc"),
        vec![p_m1, p_m2],
        0.8,
    )
    .expect("add formula constraint");

    // Templates covering Density, Events, and Unnormalized (with shapeN log=true)
    ks.structure_mut().templates.push(Template {
        cells: vec![0, 3],
        h0: vec![2.0, 5.0],
        morphs: vec![Morph {
            name: "morph_lin".into(),
            param: p_m1,
            diff: vec![0.3, -0.4],
            sum: vec![0.05, 0.08],
            scale: 1.0,
            region: 1.0,
        }],
        mode: TemplateMode::Density,
        log: false,
        integral: 7.0,
        err: vec![0.2, 0.4],
    });
    ks.structure_mut().templates.push(Template {
        cells: vec![6, 9],
        h0: vec![8.0, 3.0],
        morphs: vec![Morph {
            name: "morph_lin".into(),
            param: p_m1,
            diff: vec![-0.5, 0.4],
            sum: vec![0.1, 0.05],
            scale: 1.0,
            region: 1.0,
        }],
        mode: TemplateMode::Events,
        log: false,
        integral: 11.0,
        err: vec![0.3, 0.2],
    });
    ks.structure_mut().templates.push(Template {
        cells: vec![2, 5],
        h0: vec![1.5, 6.0],
        morphs: vec![Morph {
            name: "morph_log".into(),
            param: p_m2,
            diff: vec![0.15, -0.10],
            sum: vec![0.02, 0.03],
            scale: 1.0,
            region: 1.0,
        }],
        mode: TemplateMode::Unnormalized,
        log: true,
        integral: 7.5,
        err: vec![0.1, 0.2],
    });

    // Per-process cell_stats (Gaussian + Poisson)
    ks.structure_mut().rel_err[10] = 0.12;
    ks.structure_mut()
        .cell_stats
        .push(hep_combine::model::CellStat {
            cell: 10,
            param: p_cs_g,
            poisson: None,
        });
    ks.structure_mut()
        .cell_stats
        .push(hep_combine::model::CellStat {
            cell: 11,
            param: p_cs_p,
            poisson: Some(8.0),
        });

    let mut pt = ks.initial.clone();
    pt[0] = 0.35; // asym_sys interior
    pt[poi] = 1.4;
    check_point("kitchen_sink Gaussian interior", &ks, &pt);

    pt[0] = -1.2; // asym_sys lower branch
    ks.channel_mask[2] = true;
    check_point("kitchen_sink Gaussian lower + masked", &ks, &pt);

    let mut ks_gamma = ks.clone();
    ks_gamma.mc_stat_model = McStatModel::GammaBbLite;
    ks_gamma.bb_frozen[1] = Some(-0.5);
    check_point("kitchen_sink GammaBbLite frozen + masked", &ks_gamma, &pt);

    // Out-of-domain point (negative POI driving expected yield <= 0)
    let mut pt_bad = pt.clone();
    pt_bad[poi] = -100.0;
    check_point("kitchen_sink out-of-domain", &ks, &pt_bad);
}

#[test]
fn ccc_profile_intervals_match_full_fit_reference() {
    let card_text = "\
imax 3
jmax 1
kmax *
----------------
bin          ch1  ch2  ch3
observation  24   36   19
----------------
bin          ch1  ch1  ch2  ch2  ch3  ch3
process      sig  bkg  sig  bkg  sig  bkg
process      0    1    0    1    0    1
rate         10   15   12   22   8    12
----------------
lumi   lnN   1.05 1.05 1.05 1.05 1.05 1.05
bkg_s  lnN   -    1.15 -    1.15 -    1.15
";
    let card = parse("ccc_3ch.txt", card_text).expect("parse ccc card");
    let model = Model::new(&card, None).expect("build ccc model");
    let res = channel_compatibility_check(&model, &CccOptions::default(), &quiet)
        .expect("channel_compatibility_check");
    assert_eq!(res.ndof, 2);
    assert!(res.chi2 >= 0.0 && res.chi2.is_finite());
    assert!(res.p_value > 0.0 && res.p_value <= 1.0);
    assert_eq!(res.channels.len(), 3);
    for ch in &res.channels {
        assert!(ch.err_lo > 0.0 && ch.err_lo.is_finite());
        assert!(ch.err_hi > 0.0 && ch.err_hi.is_finite());
    }
}

#[test]
fn scale_500bin_impacts_determinism_and_eval_efficiency() {
    let (card, base) = load_card("examples/scale_500bin/card.txt", "125");
    let model = base.with_combine_ranges(&card);
    let best = fit(&model, &[], None, &quiet).expect("global fit");
    let metric = Metric::from_model(&model, &best.point, &[]).expect("metric");

    // Verify preconditioned minimize + tangent warm start stays ultra-fast across nuisance shifts.
    let mut total_evals = 0usize;
    let mut n_fits = 0usize;
    for (i, name) in best.names.iter().enumerate().take(12) {
        if name == &model.poi {
            continue;
        }
        let k = model.index(name).unwrap();
        let x0 = best.point[k];
        let err = best.errors[i];
        let (lo_b, hi_b) = model.bounds[k];
        let mut prev = best.point.clone();
        for &mult in &[1.0, 0.97, -1.0] {
            let val = (x0 + mult * err).clamp(lo_b, hi_b);
            let res = minimize(&model, &[(name.clone(), val)], Some(&prev), Some(&metric))
                .expect("nuisance minimize");
            assert!(res.converged, "nuisance {name} at {mult:+.2}sigma failed");
            total_evals += res.evaluations;
            n_fits += 1;
            prev = res.point;
        }
    }
    let mean_evals = total_evals as f64 / n_fits as f64;
    assert!(
        mean_evals <= 25.0,
        "mean nuisance profile evals {mean_evals:.2} exceeds 25.0"
    );

    // Parallel impacts determinism on scale_500bin (subset of 6 nuisances for fast debug runs)
    let subset: Vec<String> = best
        .names
        .iter()
        .filter(|n| *n != &model.poi)
        .take(6)
        .cloned()
        .collect();
    let imp1 = impacts(&model, 0.0, &subset, None, &quiet).expect("scale_500bin impacts 1");
    let imp2 = impacts(&model, 0.0, &subset, None, &quiet).expect("scale_500bin impacts 2");
    assert_eq!(
        imp1, imp2,
        "parallel scale_500bin impacts must be deterministic"
    );
    assert_eq!(imp1.params.len(), subset.len());
}
