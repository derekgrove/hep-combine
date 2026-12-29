//! Comprehensive Wave 1 (`v0.4.0`) tests for:
//! - Differentiable expression engine (`src/formula.rs`)
//! - Generalized Multi-POI, YieldScale, Channel Masking, Named autoMCStats (`bb_names`/`bb_frozen`),
//!   `hist-mode=2` unnormalized morphing, `FormulaConstraint`, `ignored_constraints`,
//!   asymmetric `param` sampling, and `flatParam` uniform prior (`src/model.rs`, `src/fit.rs`, `src/stats.rs`, `src/impacts.rs`)
//! - Parameter Selector DSL & Combine `v11.1.0` Precedence Engine (`src/selector.rs`)
//! - Snapshot Persistence & Single-Command Stat/Syst Breakdown (`src/snapshot.rs`)

use hep_combine::datacard;
use hep_combine::fit::{fit, Rng};
use hep_combine::formula;
use hep_combine::model::{
    sample_bifur_gauss, Constraint, Model, Morph, Template, TemplateMode, YieldScale,
};
use hep_combine::selector::{
    active_nuisances, apply_combine_v11_config, param_attributes, resolve_group, resolve_selector,
    split_top_level, ParamConfig, ParamRef, SelectorScope,
};
use hep_combine::snapshot::{breakdown, breakdown_with, Snapshot, SNAPSHOT_FORMAT};

fn parse_model(text: &str) -> (datacard::Datacard, Model) {
    let card = datacard::parse("test.txt", text).expect("valid card");
    let model = Model::new(&card, None).expect("valid model");
    (card, model)
}

fn parse_model_sig_only(text: &str) -> (datacard::Datacard, Model) {
    let card = datacard::parse_with_options(
        "test.txt",
        text,
        datacard::ParseOptions {
            allow_no_background: true,
            ..Default::default()
        },
    )
    .expect("valid signal-only card");
    let model = Model::new(&card, None).expect("valid model");
    (card, model)
}

fn assert_grad_matches_fd(model: &Model, params: &[f64], tol: f64) {
    let (nll0, grad) = model.nll_and_grad(params);
    assert!(nll0.is_finite(), "NLL should be finite at {params:?}");
    let h = 1e-6;
    for k in 0..params.len() {
        let mut up = params.to_vec();
        let mut dn = params.to_vec();
        up[k] += h;
        dn[k] -= h;
        let fd = (model.nll(&up) - model.nll(&dn)) / (2.0 * h);
        let diff = (grad[k] - fd).abs();
        let scale = grad[k].abs().max(fd.abs()).max(1.0);
        assert!(
            diff <= tol * scale,
            "param {} ({}): analytic grad {} vs fd {} (diff {})",
            k,
            model.names[k],
            grad[k],
            fd,
            diff
        );
    }
}

// =========================================================================
// 1. Differentiable Expression Engine (src/formula.rs)
// =========================================================================

#[test]
fn formula_all_math_functions_and_reverse_mode_grad() {
    let cases = [
        ("sin(@0) + cos(@1) + tan(@0 * 0.4)", [0.6, 1.1]),
        (
            "TMath::ASin(@0) + tmath::ACos(@1) + TMATH::ATan(@0 - @1)",
            [0.3, -0.4],
        ),
        ("TMath::ATan2(@0, @1)", [0.7, -1.2]),
        ("sinh(@0) + cosh(@1) + tanh(@0 * @1)", [0.5, -0.8]),
        ("TMath::Erf(@0) + TMath::Erfc(@1)", [0.45, -0.35]),
        (
            "exp(@0) + log(@1) + ln(@1 + 1.0) + log10(@1 + 2.0)",
            [0.2, 1.7],
        ),
        ("sqrt(@0 + 2.0) + abs(@1 - 0.5)", [0.5, -0.9]),
        (
            "pow(@0 + 2.0, @1) + TMath::Power(@0 + 1.5, 2.5)",
            [0.4, 1.3],
        ),
        ("(@0 + 1.5)^2 + (@1 + 2.0)**(@0 + 0.5)", [0.3, 0.8]),
        (
            "min(@0 * 2.0, @1 + 0.3) + max(@0 - 0.5, @1 * 0.2)",
            [0.65, 1.1],
        ),
        ("TMath::Pi() * @0 + pi() * @1", [0.5, 0.25]),
    ];
    let h = 1e-6;
    for (src, args) in cases {
        let expr = formula::parse(src).unwrap_or_else(|e| panic!("parse '{src}': {e}"));
        expr.check()
            .unwrap_or_else(|e| panic!("check '{src}': {e}"));
        let (val, grad) = expr.eval_grad(&args);
        assert!(val.is_finite(), "{src}: non-finite value {val}");
        for k in 0..args.len() {
            let (ev, ed) = expr.eval(&args, Some(k));
            assert!((ev - val).abs() < 1e-13, "{src}: eval vs eval_grad value");
            assert!(
                (ed - grad[k]).abs() < 1e-12,
                "{src}: eval vs eval_grad deriv[{k}]"
            );
            let mut up = args;
            let mut dn = args;
            up[k] += h;
            dn[k] -= h;
            let fd = (expr.eval_value(&up) - expr.eval_value(&dn)) / (2.0 * h);
            assert!(
                (grad[k] - fd).abs() < 1e-7 * fd.abs().max(1.0),
                "{src}: arg {k} grad {} vs fd {fd}",
                grad[k]
            );
        }
    }
}

#[test]
fn formula_comparisons_ternary_lazy_and_power_edges() {
    // Lazy ternary avoids domain error in inactive branch (`log(@0)` when `@0 < 0`)
    let e = formula::parse("@0 > 0 ? log(@0) + @1 : -(@0^2) + 2*@1").unwrap();
    e.check().unwrap();
    let (v_neg, g_neg) = e.eval_grad(&[-2.0, 3.0]);
    assert!((v_neg - 2.0).abs() < 1e-12); // -4 + 6
    assert!((g_neg[0] - 4.0).abs() < 1e-12); // -2*(-2) = +4
    assert!((g_neg[1] - 2.0).abs() < 1e-12);

    let (v_pos, g_pos) = e.eval_grad(&[2.0, 3.0]);
    assert!((v_pos - (2.0_f64.ln() + 3.0)).abs() < 1e-12);
    assert!((g_pos[0] - 0.5).abs() < 1e-12);
    assert!((g_pos[1] - 1.0).abs() < 1e-12);

    // Chained right-associative ternary + comparisons + logical ops
    let piecewise = formula::parse(
        "@0 < 0 ? -@0 : @0 <= 1 && !(@1 == 0) ? @0 * @1 : @0 >= 2 || @1 != 1 ? @0 + @1 : 0",
    )
    .unwrap();
    piecewise.check().unwrap();
    assert_eq!(piecewise.eval_grad(&[-3.0, 2.0]), (3.0, vec![-1.0, 0.0]));
    assert_eq!(piecewise.eval_grad(&[0.5, 4.0]), (2.0, vec![4.0, 0.5]));
    assert_eq!(piecewise.eval_grad(&[2.5, 1.0]), (3.5, vec![1.0, 1.0]));
    assert_eq!(piecewise.eval_grad(&[1.5, 1.0]), (0.0, vec![0.0, 0.0]));

    // Power edge cases: negative base with integer const exponent, zero base with positive exponent
    let sq = formula::parse("@0^2").unwrap();
    let (v, g) = sq.eval_grad(&[-3.0]);
    assert!((v - 9.0).abs() < 1e-12);
    assert!((g[0] - (-6.0)).abs() < 1e-12);

    let pow_zero = formula::parse("pow(@0, @1)").unwrap();
    let (v0, g0) = pow_zero.eval_grad(&[0.0, 2.0]);
    assert_eq!(v0, 0.0);
    assert_eq!(g0, vec![0.0, 0.0]);
}

// =========================================================================
// 2. Generalized Multi-POI & YieldScale (src/model.rs)
// =========================================================================

#[test]
fn multi_poi_and_yield_scale_expr_fit_and_grad() {
    // 2 channels, 2 signal processes + 1 background, scaled by separate POIs r_ggH and r_VBF
    let card_txt = "\
imax 2
jmax 2
kmax 1
bin ch1 ch2
observation 40 55
bin ch1 ch1 ch1 ch2 ch2 ch2
process ggH VBF bkg ggH VBF bkg
process -1 0 1 -1 0 1
rate 10 2 10 2 15 10
lumi lnN 1.05 1.05 1.05 1.05 1.05 1.05
";
    let (_, mut model) = parse_model(card_txt);
    assert_eq!(model.pois, vec![model.index("r").unwrap()]);
    assert_eq!(model.primary_poi(), model.index("r").unwrap());

    // Add two POIs r_ggH and r_VBF, wire cell_yield_scale, redefine POIs
    let k_ggh = model.add_parameter("r_ggH", 1.0, (-5.0, 20.0)).unwrap();
    let k_vbf = model.add_parameter("r_VBF", 1.0, (-5.0, 20.0)).unwrap();
    let k_r = model.index("r").unwrap();
    model.constant.push(k_r); // unused default r held constant
    {
        let st = model.structure_mut();
        for (i, (_, proc)) in st.cells.iter().enumerate() {
            st.cell_yield_scale[i] = match proc.as_str() {
                "ggH" => YieldScale::Param(k_ggh),
                "VBF" => YieldScale::Param(k_vbf),
                _ => YieldScale::One,
            };
        }
    }
    model.redefine_pois(vec![k_ggh, k_vbf]).unwrap();
    assert_eq!(model.poi, "r_ggH");
    assert_eq!(model.primary_poi(), k_ggh);
    assert_eq!(model.pois, vec![k_ggh, k_vbf]);

    // Check analytic gradient at interior point AND at negative r_ggH (positive total bin yield!)
    assert_grad_matches_fd(&model, &[0.2, 1.0, 2.5, 1.8], 1e-7);
    assert_grad_matches_fd(&model, &[0.0, 1.0, -0.3, 2.0], 1e-7);

    // Exact simultaneous fit recovers expected yields:
    // ch1: 10*r_ggh + 2*r_vbf + 10 = 40  => 10*r_ggh + 2*r_vbf = 30
    // ch2: 2*r_ggh + 15*r_vbf + 10 = 55  => 2*r_ggh + 15*r_vbf = 45
    // Solution: r_ggh = (450 - 90)/146 = 360/146 = 2.4657534..., r_vbf = (450 - 60)/146 = 390/146 = 2.6712328...
    let res = fit(&model, &[], None, &hep_combine::quiet).unwrap();
    assert!(res.converged, "multi-POI fit failed: {}", res.message);
    assert!((res.point[k_ggh] - 360.0 / 146.0).abs() < 1e-5);
    assert!((res.point[k_vbf] - 390.0 / 146.0).abs() < 1e-5);
    assert!(res.point[model.index("lumi").unwrap()].abs() < 1e-5);

    // Now test nonlinear YieldScale::Expr (quadratic coupling scaling like HH / SMEFT!)
    let mut expr_model = model.clone();
    let expr = formula::parse("@0*@0 + 0.5*@0*@1 + 0.25*@1*@1").unwrap();
    let e_idx = expr_model
        .add_yield_expr("quad_scale", expr, vec![k_ggh, k_vbf])
        .unwrap();
    expr_model.structure_mut().cell_yield_scale[0] = YieldScale::Expr(e_idx);
    expr_model.structure_mut().cell_yield_scale[3] = YieldScale::Expr(e_idx);
    assert_grad_matches_fd(&expr_model, &[0.15, 1.0, 1.4, -0.7], 1e-7);
    // Also test at zero expr value
    let expr_zero = formula::parse("@0 - 1.0").unwrap();
    let ez = expr_model
        .add_yield_expr("zero_at_one", expr_zero, vec![k_ggh])
        .unwrap();
    expr_model.structure_mut().cell_yield_scale[0] = YieldScale::Expr(ez);
    assert_grad_matches_fd(&expr_model, &[0.1, 1.0, 1.0, 1.2], 1e-7);
}

// =========================================================================
// 3. Channel Masking (src/model.rs + src/selector.rs)
// =========================================================================

#[test]
fn channel_masking_drops_sr_data_keeps_constraints_and_yields() {
    let full_txt = "\
imax 2
jmax 1
kmax 1
bin cr sr
observation 120 500
bin cr cr sr sr
process sig bkg sig bkg
process 0 1 0 1
rate 0 100 10 50
bkg_norm lnN - 1.15 - 1.15
";
    let cr_only_txt = "\
imax 1
jmax 1
kmax 1
bin cr
observation 120
bin cr cr
process sig bkg
process 0 1
rate 0 100
bkg_norm lnN - 1.15
";
    let (_, mut masked_model) = parse_model(full_txt);
    let (_, cr_model) = parse_model(cr_only_txt);

    // Mask SR via selector `--setParameters mask_sr=1`
    let cfg = ParamConfig {
        set_parameters: vec!["mask_sr=1".into()],
        ..Default::default()
    };
    let applied = apply_combine_v11_config(&mut masked_model, &cfg).unwrap();
    assert_eq!(applied.masked_channels, vec!["sr"]);
    assert!(masked_model.is_channel_masked("sr"));
    assert!(!masked_model.is_channel_masked("cr"));

    let pt = [0.7, 1.0];
    let (nll_m, grad_m) = masked_model.nll_and_grad(&pt);
    let (nll_c, grad_c) = cr_model.nll_and_grad(&pt);
    assert!((nll_m - nll_c).abs() < 1e-12);
    for k in 0..pt.len() {
        assert!((grad_m[k] - grad_c[k]).abs() < 1e-12);
    }
    assert_grad_matches_fd(&masked_model, &pt, 1e-7);

    // Fit masked model with r fixed (CR-only fit) and check SR post-fit yield propagates bkg_norm pull!
    let res_m = fit(
        &masked_model,
        &[("r".into(), 1.0)],
        None,
        &hep_combine::quiet,
    )
    .unwrap();
    let res_c = fit(&cr_model, &[("r".into(), 1.0)], None, &hep_combine::quiet).unwrap();
    assert!((res_m.point[0] - res_c.point[0]).abs() < 1e-10);
    assert!(res_m.point[0] > 0.5); // CR observed 120 vs 100 pulls bkg_norm positive
    let sr_yields = masked_model.bin_yields(&res_m.point, true);
    assert!(sr_yields[1] > 60.0); // masked SR yield reflects post-fit bkg_norm!

    // Regex channel mask `rgx{mask_s.*}=0` unmasks SR
    let uncfg = ParamConfig {
        set_parameters: vec!["rgx{mask_s.*}=0".into()],
        ..Default::default()
    };
    apply_combine_v11_config(&mut masked_model, &uncfg).unwrap();
    assert!(!masked_model.is_channel_masked("sr"));
}

// =========================================================================
// 4. Named autoMCStats (`bb_names`, `bb_frozen`), `hist-mode=2`, and Per-Process Index Shift
// =========================================================================

#[test]
fn named_bb_params_freezing_and_analytic_grad() {
    let card_txt = "\
imax 2
jmax 1
kmax 1
bin ch1 ch2
observation 55 30
bin ch1 ch1 ch2 ch2
process sig bkg sig bkg
process 0 1 0 1
rate 10 40 5 25
lumi lnN 1.05 1.05 1.05 1.05
";
    let (_, mut model) = parse_model(card_txt);
    assert_eq!(model.bb_names, vec!["prop_binch1_bin0", "prop_binch2_bin0"]);

    // Enable BB-lite manually on both bins (simulating autoMCStats merged bins)
    model.bb = vec![true, true];
    model.structure_mut().rel_err = vec![0.1, 0.15, 0.1, 0.2];
    assert_eq!(model.bb_index("prop_binch1_bin0"), Some(0));
    assert_eq!(model.bb_index("prop_binch2_bin0"), Some(1));
    assert_eq!(model.active_bb_params().len(), 2);

    // Analytic gradient with profiled BB
    let pt = [0.3, 1.2];
    assert_grad_matches_fd(&model, &pt, 1e-7);

    // Freeze prop_binch1_bin0 at 0.75 via selector DSL & check bb_profile bypasses quadratic profiling
    let cfg = ParamConfig {
        set_parameter_ranges: vec!["prop_binch1_bin0=-3,3".into()],
        set_parameters: vec!["prop_binch1_bin0=0.75".into()],
        freeze_parameters: vec!["rgx{prop_binch1_.*}".into()],
        ..Default::default()
    };
    let applied = apply_combine_v11_config(&mut model, &cfg).unwrap();
    assert_eq!(applied.frozen_bb_bins, vec![0]);
    assert_eq!(model.bb_frozen, vec![Some(0.75), None]);
    assert_eq!(model.bb_bounds[0], Some((-3.0, 3.0)));

    let nu_c = model.cell_coeffs(&pt);
    let nu_b = model.sum_by_bin(model.cell_yields(&pt).into_iter());
    let (x, _) = model.bb_profile(&nu_c, &nu_b);
    assert_eq!(x[0], 0.75);
    assert!((x[1] - 0.75).abs() > 1e-3); // bin 1 still analytically profiled!

    // Analytic gradient with one frozen BB bin and one profiled BB bin
    assert_grad_matches_fd(&model, &pt, 1e-7);

    // Also test fixing a BB bin directly via `fit(&model, &[("prop_binch2_bin0", -0.2)], ...)`
    let fit_res = fit(
        &model,
        &[("prop_binch2_bin0".into(), -0.2)],
        None,
        &hep_combine::quiet,
    )
    .unwrap();
    assert!(fit_res.converged);

    // Test freezing all BB bins via `--freezeNuisanceGroups autoMCStats`
    let mut m2 = model.clone();
    m2.bb_frozen = vec![None, None];
    let cfg_auto = ParamConfig {
        freeze_nuisance_groups: vec!["autoMCStats".into()],
        ..Default::default()
    };
    let ap2 = apply_combine_v11_config(&mut m2, &cfg_auto).unwrap();
    assert_eq!(ap2.frozen_bb_bins, vec![0, 1]);

    // Test freezing BB bins via `--freezeWithAttributes forBarlowBeeston`
    let mut m3 = model.clone();
    m3.bb_frozen = vec![None, None];
    let cfg_attr = ParamConfig {
        freeze_with_attributes: vec!["forBarlowBeeston".into()],
        ..Default::default()
    };
    let ap3 = apply_combine_v11_config(&mut m3, &cfg_attr).unwrap();
    assert_eq!(ap3.frozen_bb_bins, vec![0, 1]);
}

#[test]
fn hist_mode_2_unnormalized_template_morphing_and_grad() {
    // Direct test of TemplateMode::Unnormalized (hist-mode=2) vs TemplateMode::Events (hist-mode=1)
    let card_txt = "\
imax 2
jmax 0
kmax 1
bin ch1__b1 ch1__b2
observation 25 35
bin ch1__b1 ch1__b2
process sig sig
process 0 0
rate 50 50
jes lnN - -
";
    let (_, mut model) = parse_model_sig_only(card_txt);
    model.structure_mut().channel_of = vec!["ch1".into(), "ch1".into()];
    // Nominal h0 = [20, 30] (integral = 50), Up = [26, 39] (+30% norm!), Down = [16, 24] (-20% norm!)
    // diff = (Up - h0) - (Down - h0) = [6 - (-4), 9 - (-6)] = [10, 15]
    // sum  = (Up - h0) + (Down - h0) = [6 + (-4), 9 + (-6)] = [2, 3]
    let jes_idx = model.index("jes").unwrap();
    model.structure_mut().templates.push(Template {
        cells: vec![0, 1],
        h0: vec![20.0, 30.0],
        morphs: vec![Morph {
            name: "jes".into(),
            param: jes_idx,
            scale: 1.0,
            region: 1.0,
            diff: vec![10.0, 15.0],
            sum: vec![2.0, 3.0],
        }],
        mode: TemplateMode::Unnormalized,
        log: false,
        integral: 50.0,
        err: vec![0.0, 0.0],
    });
    // At theta = +1: yields must be [26, 39] (linear unnormalized!)
    let y_up = model.cell_yields(&[1.0, 1.0]);
    assert!((y_up[0] - 26.0).abs() < 1e-12);
    assert!((y_up[1] - 39.0).abs() < 1e-12);
    // At theta = +2: linear extrapolation => h0 + 2*(Up - h0) = [20+12, 30+18] = [32, 48]
    // (whereas hist-mode=1 AsymPow would extrapolate exponentially: 20 * 1.3^2 = 33.8!)
    let y_2 = model.cell_yields(&[2.0, 1.0]);
    assert!((y_2[0] - 32.0).abs() < 1e-12);
    assert!((y_2[1] - 48.0).abs() < 1e-12);
    // Exact analytic gradient in smooth region (|theta| < 1) and linear region (|theta| > 1)
    assert_grad_matches_fd(&model, &[0.4, 1.1], 1e-7);
    assert_grad_matches_fd(&model, &[1.5, 0.9], 1e-7);

    // Also verify log-space Unnormalized does NOT renormalize
    let mut log_model = model.clone();
    log_model.structure_mut().templates[0].log = true;
    // hi = ln(1.3), lo = ln(0.8) => diff = ln(1.3) - ln(0.8), sum = ln(1.3) + ln(0.8)
    let hi = 1.3_f64.ln();
    let lo = 0.8_f64.ln();
    log_model.structure_mut().templates[0].morphs[0].diff = vec![hi - lo, hi - lo];
    log_model.structure_mut().templates[0].morphs[0].sum = vec![hi + lo, hi + lo];
    let yl_up = log_model.cell_yields(&[1.0, 1.0]);
    assert!((yl_up[0] - 26.0).abs() < 1e-12);
    assert!((yl_up[1] - 39.0).abs() < 1e-12);
    assert_grad_matches_fd(&log_model, &[0.3, 1.2], 1e-7);
}

#[test]
fn setup_mc_stats_per_process_shifts_poi_and_yield_scale_indices() {
    // Card with below-threshold autoMCStats (threshold = 100) + `shapes` (non-FAKE) so setup_mc_stats
    // inserts per-process CellStat parameters before `r`!
    let card_txt = "\
imax 1
jmax 1
kmax 1
shapes * * dummy.root $PROCESS
bin ch1
observation 12
bin ch1 ch1
process sig bkg
process 0 1
rate 4 8
lumi lnN 1.05 1.05
ch1 autoMCStats 100 0 1
";
    let card = datacard::parse("dummy.txt", card_txt).unwrap();
    // content = 8, err = 2 => n_eff = 16 <= 100 => per-process Poisson params for sig (n=4) and bkg (n=16)
    let mc = vec![(4.0, 2.0), (8.0, 2.0)];
    let model = Model::new(&card, Some(&mc)).unwrap();
    let r_idx = model.index("r").unwrap();
    assert_eq!(r_idx, model.names.len() - 1);
    assert_eq!(model.pois, vec![r_idx]);
    assert_eq!(model.primary_poi(), r_idx);
    assert_eq!(model.cell_yield_scale[0], YieldScale::Param(r_idx));
    assert_eq!(model.cell_yield_scale[1], YieldScale::One);
    assert!(model.names.contains(&"prop_binch1_bin0_sig".to_string()));
    assert!(model.names.contains(&"prop_binch1_bin0_bkg".to_string()));
    assert_grad_matches_fd(&model, &model.initial, 1e-7);
}

// =========================================================================
// 5. FormulaConstraint (`constr`) & Ignored Constraints (`--redefineSignalPOIs`)
// =========================================================================

#[test]
fn formula_constraint_tikhonov_regularization_and_grad() {
    let card_txt = "\
imax 3
jmax 2
kmax 0
bin b1 b2 b3
observation 12 20 14
bin b1 b2 b3
process s1 s2 s3
process -2 -1 0
rate 10 10 10
";
    let (_, mut model) = parse_model_sig_only(card_txt);
    let p1 = model.add_parameter("mu1", 1.0, (0.0, 10.0)).unwrap();
    let p2 = model.add_parameter("mu2", 1.0, (0.0, 10.0)).unwrap();
    let p3 = model.add_parameter("mu3", 1.0, (0.0, 10.0)).unwrap();
    model.constant.push(model.index("r").unwrap());
    model.structure_mut().cell_yield_scale = vec![
        YieldScale::Param(p1),
        YieldScale::Param(p2),
        YieldScale::Param(p3),
    ];
    model.redefine_pois(vec![p1, p2, p3]).unwrap();

    // Unregularized MLE is exact [1.2, 2.0, 1.4]
    let unreg = fit(&model, &[], None, &hep_combine::quiet).unwrap();
    assert!((unreg.point[p1] - 1.2).abs() < 1e-6);
    assert!((unreg.point[p2] - 2.0).abs() < 1e-6);
    assert!((unreg.point[p3] - 1.4).abs() < 1e-6);

    // Add Tikhonov second-difference penalty: 0.5 * ((mu1 - 2*mu2 + mu3) / 0.25)^2
    let reg_expr = formula::parse("@0 - 2*@1 + @2").unwrap();
    model
        .add_formula_constraint("tikhonov", reg_expr, vec![p1, p2, p3], 0.25)
        .unwrap();
    assert_grad_matches_fd(&model, &[1.0, 1.3, 1.9, 1.5], 1e-7);

    let reg = fit(&model, &[], None, &hep_combine::quiet).unwrap();
    assert!(reg.converged);
    // Second difference |mu1 - 2*mu2 + mu3| must shrink substantially under regularization!
    let curv_unreg = (unreg.point[p1] - 2.0 * unreg.point[p2] + unreg.point[p3]).abs();
    let curv_reg = (reg.point[p1] - 2.0 * reg.point[p2] + reg.point[p3]).abs();
    assert!(
        curv_reg < 0.5 * curv_unreg,
        "curv_reg={curv_reg} vs curv_unreg={curv_unreg}"
    );
}

#[test]
fn redefine_signal_pois_ignores_gaussian_and_poisson_constraints() {
    let card_txt = "\
imax 1
jmax 1
kmax 2
bin ch1
observation 140
bin ch1 ch1
process sig bkg
process 0 1
rate 10 100
norm_sys lnN - 1.2
mc_ctrl gmN 10 - 10.0
";
    let (_, mut model) = parse_model(card_txt);
    let k_sys = model.index("norm_sys").unwrap();
    let k_ctrl = model.index("mc_ctrl").unwrap();

    // Before redefining: norm_sys has Gaussian constraint 0.5 * theta^2
    let pt_a = [2.0, 11.0, 1.0];
    let nll_with_constraint = model.nll(&pt_a);

    // Promote norm_sys via apply_combine_v11_config `--redefineSignalPOIs norm_sys`
    let cfg = ParamConfig {
        redefine_signal_pois: vec!["norm_sys".into()],
        ..Default::default()
    };
    apply_combine_v11_config(&mut model, &cfg).unwrap();
    assert_eq!(model.poi, "norm_sys");
    assert_eq!(model.pois, vec![k_sys]);
    assert!(model.is_constraint_ignored(k_sys));
    assert!(!model.is_constrained(k_sys));

    // NLL drops by exact Gaussian penalty 0.5 * 2.0^2 = 2.0!
    let nll_without = model.nll(&pt_a);
    assert!((nll_with_constraint - nll_without - 2.0).abs() < 1e-12);
    assert_grad_matches_fd(&model, &pt_a, 1e-7);

    // Also promote gmN `mc_ctrl` and confirm Poisson constraint drops too
    let nll_before_gmn = model.nll(&pt_a);
    model.redefine_pois(vec![k_sys, k_ctrl]).unwrap();
    let nll_after_gmn = model.nll(&pt_a);
    let expected_pois = 11.0 - 10.0 * 11.0_f64.ln();
    assert!((nll_before_gmn - nll_after_gmn - expected_pois).abs() < 1e-12);
    assert_grad_matches_fd(&model, &pt_a, 1e-7);
}

// =========================================================================
// 6. Asymmetric `param` Bifurcated Gaussian & `flatParam` Uniform Prior (G1.12)
// =========================================================================

#[test]
fn asymmetric_param_bifur_gauss_and_flat_param_prior() {
    let c = Constraint {
        index: 0,
        mean: 1.0,
        sigma_down: 0.2,
        sigma_up: 0.8,
    };
    assert!(c.is_asymmetric());

    let mut rng = Rng::new(42);
    let n = 40_000;
    let mut param_left = 0usize;
    let mut param_sum = 0.0;
    let mut gobs_left = 0usize;
    let mut gobs_sum = 0.0;
    for _ in 0..n {
        let p = c.sample_param(1.0, &mut rng);
        if p < 1.0 {
            param_left += 1;
        }
        param_sum += p;

        let g = c.sample_gobs(1.0, &mut rng);
        if g < 1.0 {
            gobs_left += 1;
        }
        gobs_sum += g;
    }
    let frac_p = param_left as f64 / n as f64;
    let mean_p = param_sum / n as f64;
    let expected_mean_p = 1.0 + (2.0 / std::f64::consts::PI).sqrt() * (0.8 - 0.2);
    assert!(
        (frac_p - 0.2).abs() < 0.01,
        "param left fraction {frac_p} != 0.2"
    );
    assert!(
        (mean_p - expected_mean_p).abs() < 0.02,
        "param mean {mean_p} != {expected_mean_p}"
    );

    // Frequentist global observable draw swaps sigma_down <-> sigma_up (`ModelTools.py:688-702`)!
    let frac_g = gobs_left as f64 / n as f64;
    let mean_g = gobs_sum / n as f64;
    let expected_mean_g = 1.0 + (2.0 / std::f64::consts::PI).sqrt() * (0.2 - 0.8);
    assert!(
        (frac_g - 0.8).abs() < 0.01,
        "gobs left fraction {frac_g} != 0.8"
    );
    assert!(
        (mean_g - expected_mean_g).abs() < 0.02,
        "gobs mean {mean_g} != {expected_mean_g}"
    );

    // Symmetric reduces to ordinary normal
    let s = sample_bifur_gauss(0.0, 1.0, 1.0, &mut rng);
    assert!(s.is_finite());

    // Poisson RNG check for both Knuth (lambda < 30) and PTRS (lambda >= 30)
    for &lam in &[4.5, 55.0] {
        let mut s1 = 0.0;
        let mut s2 = 0.0;
        let m = 20_000;
        for _ in 0..m {
            let x = rng.poisson(lam);
            assert_eq!(x, x.floor());
            s1 += x;
            s2 += x * x;
        }
        let mean = s1 / m as f64;
        let var = s2 / m as f64 - mean * mean;
        assert!((mean - lam).abs() < 0.25, "poisson({lam}) mean {mean}");
        assert!(
            (var - lam).abs() < 0.08 * lam + 0.5,
            "poisson({lam}) var {var}"
        );
    }

    // `--X-assign-flatParam-prior` on bounded vs unbounded rateParam
    let card_txt = "\
imax 1
jmax 1
kmax *
bin ch1
observation 100
bin ch1 ch1
process sig bkg
process 0 1
rate 10 80
alpha rateParam ch1 bkg 1.0 [0.5,2.5]
";
    let (_, mut model) = parse_model(card_txt);
    let k_a = model.index("alpha").unwrap();
    assert!(model.is_flat_param(k_a));
    assert!(!model.has_uniform_prior(k_a));
    assert!(model.sample_prior_param(k_a, &mut rng).is_none());

    model.flat_param_prior = true;
    model.validate_flat_param_prior().unwrap();
    assert!(model.has_uniform_prior(k_a));
    let mut sum = 0.0;
    let mut sum2 = 0.0;
    for _ in 0..20_000 {
        let v = model.sample_prior_param(k_a, &mut rng).unwrap();
        assert!((0.5..=2.5).contains(&v));
        sum += v;
        sum2 += v * v;
    }
    let mean = sum / 20_000.0;
    let var = sum2 / 20_000.0 - mean * mean;
    assert!((mean - 1.5).abs() < 0.02);
    assert!((var - 4.0 / 12.0).abs() < 0.02);

    // Unbounded flatParam fails validation when flat_param_prior is enabled
    model.bounds[k_a] = (f64::NEG_INFINITY, f64::INFINITY);
    assert!(model.validate_flat_param_prior().is_err());
}

// =========================================================================
// 7. Parameter Selector DSL & Combine v11.1.0 Precedence Engine (src/selector.rs)
// =========================================================================

#[test]
fn selector_dsl_tokens_groups_complement_and_attributes() {
    let card_txt = "\
imax 1
jmax 1
kmax *
bin ch1
observation 110
bin ch1 ch1
process sig bkg
process 0 1
rate 10 100
jes_1 lnN 1.05 1.05
jes_2 lnN 1.03 1.04
jes_12 lnN 1.02 1.02
lumi lnN 1.025 1.025
norm_bkg rateParam ch1 bkg 1.0 [0.2,5.0]
theory group = lumi
exp group = jes_1 jes_2 jes_12
";
    let (_, mut model) = parse_model(card_txt);
    model.bb = vec![true];
    model.structure_mut().rel_err = vec![0.05, 0.05];
    let lumi_idx = model.index("lumi").unwrap();
    model.structure_mut().param_attributes[lumi_idx].push("myCustomTag".into());

    // Brace-aware splitting preserves regex quantifiers `{1,2}`
    let parts = split_top_level("rgx{jes_[0-9]{1,2}},lumi", ',').unwrap();
    assert_eq!(parts, vec!["rgx{jes_[0-9]{1,2}}", "lumi"]);
    assert!(split_top_level("rgx{unclosed", ',').is_err());

    // Full-string anchoring: `rgx{jes}` does NOT match `jes_1`
    let none = resolve_selector(&model, "rgx{jes}", SelectorScope::Nuisances).unwrap();
    assert!(none.is_empty());
    let jes_all =
        resolve_selector(&model, "rgx{jes_[0-9]{1,2}}", SelectorScope::Nuisances).unwrap();
    assert_eq!(jes_all.len(), 3);

    // `rgx{norm_bkg}` in Nuisances scope does NOT match unconstrained rateParam,
    // whereas `var{norm_bkg}` DOES match it!
    assert!(
        resolve_selector(&model, "rgx{norm_bkg}", SelectorScope::Nuisances)
            .unwrap()
            .is_empty()
    );
    assert_eq!(
        resolve_selector(&model, "var{norm_bkg}", SelectorScope::Nuisances).unwrap(),
        vec![ParamRef::Param(model.index("norm_bkg").unwrap())]
    );

    // `allConstrainedNuisances` includes lnN + active BB-lite `prop_bin*`, excludes `r` and `norm_bkg`
    let constrained =
        resolve_selector(&model, "allConstrainedNuisances", SelectorScope::Nuisances).unwrap();
    assert!(constrained.contains(&ParamRef::Param(model.index("lumi").unwrap())));
    assert!(constrained.contains(&ParamRef::BbBin(0)));
    assert!(!constrained.contains(&ParamRef::Param(model.index("norm_bkg").unwrap())));
    assert!(!constrained.contains(&ParamRef::Param(model.index("r").unwrap())));

    // Group + complement `^theory`
    let nuis = active_nuisances(&model);
    let theory = resolve_group(&model, "theory", &nuis).unwrap();
    assert_eq!(theory, vec![ParamRef::Param(model.index("lumi").unwrap())]);
    let comp = resolve_group(&model, "^theory", &nuis).unwrap();
    assert!(!comp.contains(&ParamRef::Param(model.index("lumi").unwrap())));
    assert!(comp.contains(&ParamRef::Param(model.index("jes_1").unwrap())));
    assert!(comp.contains(&ParamRef::BbBin(0)));
    assert!(resolve_group(&model, "nonexistent", &nuis).is_err());

    // Attributes
    let lumi_attrs = param_attributes(&model, ParamRef::Param(model.index("lumi").unwrap()));
    assert!(lumi_attrs.contains(&"group_theory".to_string()));
    assert!(lumi_attrs.contains(&"optimizeBounds".to_string()));
    assert!(lumi_attrs.contains(&"myCustomTag".to_string()));
    let rp_attrs = param_attributes(&model, ParamRef::Param(model.index("norm_bkg").unwrap()));
    assert!(rp_attrs.contains(&"flatParam".to_string()));
}

#[test]
fn combine_v11_precedence_and_pr1209_strict_range_error() {
    let card_txt = "\
imax 1
jmax 1
kmax *
bin ch1
observation 115
bin ch1 ch1
process sig bkg
process 0 1
rate 10 100
a lnN 1.05 1.05
b lnN 1.08 1.08
c lnN 1.04 1.04
g1 group = a
";
    let (card, base) = parse_model(card_txt);

    // PR #1209: out-of-range `--setParameters` MUST return Err by default!
    let mut m_err = base.with_combine_ranges(&card);
    let cfg_oob = ParamConfig {
        set_parameter_ranges: vec!["a=-1,1".into()],
        set_parameters: vec!["a=2.5".into()],
        ..Default::default()
    };
    assert!(apply_combine_v11_config(&mut m_err, &cfg_oob).is_err());

    // With legacy `clamp_v10_3: true`, out-of-range clamps silently to 1.0
    let mut m_clamp = base.with_combine_ranges(&card);
    let cfg_clamp = ParamConfig {
        clamp_v10_3: true,
        ..cfg_oob
    };
    apply_combine_v11_config(&mut m_clamp, &cfg_clamp).unwrap();
    assert_eq!(m_clamp.initial[m_clamp.index("a").unwrap()], 1.0);

    // Full precedence test:
    // (1) rMin/rMax midpoint -> (2) snapshot -> (3) setParameterRanges (incl. rgx{...}=-inf,inf) ->
    // (4) setParameters (rgx) -> (5) redefineSignalPOIs -> (6) float -> freeze -> freezeGroups -> floatAllNuisances
    let mut m = base.with_combine_ranges(&card);
    let fit0 = fit(&m, &[], None, &hep_combine::quiet).unwrap();
    let mut snap = Snapshot::capture_with_mass(&m, &fit0, "postfit", Some(125.0));
    // Freeze `c` in snapshot so we can test `--floatParameters` & `--floatAllNuisances`
    snap.frozen[m.index("c").unwrap()] = true;

    let cfg = ParamConfig {
        r_min: Some(0.0),
        r_max: Some(10.0),
        snapshot: Some(snap),
        override_snapshot_mass: false,
        mass: Some(120.0),
        set_parameter_ranges: vec!["rgx{a|b}=-inf,inf:r=0,8".into()],
        set_parameters: vec!["rgx{a|b}=0.25".into()],
        freeze_parameters: vec!["b".into()],
        freeze_nuisance_groups: vec!["g1".into()], // freezes `a`
        float_all_nuisances: true, // MUST unfreeze `c`, MUST NOT unfreeze `a` or `b`!
        ..Default::default()
    };
    let applied = apply_combine_v11_config(&mut m, &cfg).unwrap();
    assert_eq!(applied.mass, Some(125.0)); // snapshot mass preserved
    assert_eq!(
        m.bounds[m.index("a").unwrap()],
        (f64::NEG_INFINITY, f64::INFINITY)
    );
    assert_eq!(
        m.bounds[m.index("b").unwrap()],
        (f64::NEG_INFINITY, f64::INFINITY)
    );
    assert_eq!(m.bounds[m.index("r").unwrap()], (0.0, 8.0));
    assert_eq!(m.initial[m.index("a").unwrap()], 0.25);
    assert_eq!(m.initial[m.index("b").unwrap()], 0.25);
    // `a` (via g1) and `b` (via freezeParameters) stay frozen despite float_all_nuisances = true!
    assert!(m.constant.contains(&m.index("a").unwrap()));
    assert!(m.constant.contains(&m.index("b").unwrap()));
    // `c` was frozen in snapshot, NOT removed by Step 6 freezes, so float_all_nuisances floated it!
    assert!(!m.constant.contains(&m.index("c").unwrap()));

    // Verify `--overrideSnapshotMass` keeps CLI mass
    let mut m_ov = base.with_combine_ranges(&card);
    let snap2 = Snapshot::capture_with_mass(&m_ov, &fit0, "postfit", Some(125.0));
    let cfg_ov = ParamConfig {
        snapshot: Some(snap2),
        override_snapshot_mass: true,
        mass: Some(130.0),
        ..Default::default()
    };
    let ap_ov = apply_combine_v11_config(&mut m_ov, &cfg_ov).unwrap();
    assert_eq!(ap_ov.mass, Some(130.0));
}

// =========================================================================
// 8. Snapshot Persistence & Single-Command Stat/Syst Breakdown (src/snapshot.rs)
// =========================================================================

#[test]
fn snapshot_save_load_apply_roundtrip_with_infinite_bounds_and_bb() {
    // 3 bins (cr1, cr2, sr) with shared `norm` so residuals pull BB-lite shifts strictly non-zero at the MLE
    let card_txt = "\
imax 3
jmax 1
kmax *
bin cr1 cr2 sr
observation 120 85 60
bin cr1 cr1 cr2 cr2 sr sr
process sig bkg sig bkg sig bkg
process 0 1 0 1 0 1
rate 0 100 0 100 10 45
lumi lnN 1.05 1.05 1.05 1.05 1.05 1.05
norm rateParam cr* bkg 1.0
";
    let (_, mut model) = parse_model(card_txt);
    model.bb = vec![true, true, true];
    model.structure_mut().rel_err = vec![0.0, 0.08, 0.0, 0.08, 0.05, 0.1];
    model.bb_bounds[0] = Some((-5.0, 5.0));
    model.set_channel_masked("sr", false);

    let res = fit(&model, &[], None, &hep_combine::quiet).unwrap();
    assert!(res.converged);

    let snap = Snapshot::capture_with_mass(&model, &res, "MultiDimFit", Some(125.38));
    assert_eq!(snap.format, SNAPSHOT_FORMAT);
    assert_eq!(snap.label, "MultiDimFit");
    assert_eq!(snap.mass, Some(125.38));
    assert_eq!(snap.pois, vec!["r"]);
    assert!(snap.bb_values[0].abs() > 1e-3 && snap.bb_values[1].abs() > 1e-3);

    // File round-trip (verifying ±inf bounds survive JSON null serialization!)
    let path = std::env::temp_dir().join(format!(
        "hep_combine_wave1_snap_{}.json",
        std::process::id()
    ));
    snap.save(&path).unwrap();
    let loaded = Snapshot::load(&path).unwrap();
    std::fs::remove_file(&path).unwrap();
    let assert_snap_close = |a: &Snapshot, b: &Snapshot| {
        assert_eq!(a.format, b.format);
        assert_eq!(a.label, b.label);
        assert_eq!(a.mass, b.mass);
        assert!((a.nll - b.nll).abs() < 1e-12);
        assert_eq!(a.names, b.names);
        assert_eq!(a.bounds, b.bounds);
        assert_eq!(a.frozen, b.frozen);
        assert_eq!(a.bins, b.bins);
        assert_eq!(a.bb_names, b.bb_names);
        assert_eq!(a.bb_bounds, b.bb_bounds);
        assert_eq!(a.bb_frozen, b.bb_frozen);
        assert_eq!(a.pois, b.pois);
        assert_eq!(a.ignored_constraints, b.ignored_constraints);
        assert_eq!(a.channel_mask, b.channel_mask);
        for (x, y) in a.values.iter().zip(&b.values) {
            assert!((x - y).abs() < 1e-12);
        }
        for (x, y) in a.gobs.iter().zip(&b.gobs) {
            assert!((x - y).abs() < 1e-12);
        }
        for (x, y) in a.bb_values.iter().zip(&b.bb_values) {
            assert!((x - y).abs() < 1e-12);
        }
        for (x, y) in a.bb_gobs.iter().zip(&b.bb_gobs) {
            assert!((x - y).abs() < 1e-12);
        }
    };
    assert_snap_close(&loaded, &snap);

    // Serde Serialize/Deserialize direct round-trip
    let raw = serde_json::to_string(&snap).unwrap();
    let parsed: Snapshot = serde_json::from_str(&raw).unwrap();
    assert_snap_close(&parsed, &snap);

    // Apply onto a fresh model and confirm identical NLL & BB initial values
    let (_, mut fresh) = parse_model(card_txt);
    fresh.bb = vec![true, true, true];
    fresh.structure_mut().rel_err = vec![0.0, 0.08, 0.0, 0.08, 0.05, 0.1];
    let eff_mass = loaded.apply(&mut fresh, false).unwrap();
    assert_eq!(eff_mass, Some(125.38));
    for (x, y) in fresh.initial.iter().zip(&res.point) {
        assert!((x - y).abs() < 1e-12);
    }
    for (x, y) in fresh.bb_initial.iter().zip(&snap.bb_values) {
        assert!((x - y).abs() < 1e-12);
    }
    assert_eq!(fresh.bb_bounds[0], Some((-5.0, 5.0)));
    assert!((fresh.nll(&fresh.initial) - res.nll).abs() < 1e-12);

    // Freezing autoMCStats after loading post-fit snapshot holds BB bins at their exact post-fit values!
    let freeze_bb = ParamConfig {
        freeze_nuisance_groups: vec!["autoMCStats".into()],
        ..Default::default()
    };
    apply_combine_v11_config(&mut fresh, &freeze_bb).unwrap();
    assert!((fresh.bb_frozen[0].unwrap() - snap.bb_values[0]).abs() < 1e-12);
    assert!((fresh.bb_frozen[1].unwrap() - snap.bb_values[1]).abs() < 1e-12);
    assert!((fresh.nll(&fresh.initial) - res.nll).abs() < 1e-12);

    // Reject unknown snapshot format version cleanly
    let mut bad = snap.to_json();
    bad["format"] = serde_json::json!("hep_combine_snapshot_v999");
    assert!(Snapshot::from_json(&bad).is_err());
}

#[test]
fn single_command_stat_syst_group_breakdown_quadrature_exact() {
    // 2 channels (CR + SR):
    // - `theory` group: `th_sig`
    // - `exp` group: `jes`, `lumi`
    // - ungrouped `extra_syst`
    // - unconstrained `bkg_cr` rateParam (MUST stay floating inside "stat"!)
    // - active merged BB-lite `autoMCStats` on both bins
    let card_txt = "\
imax 2
jmax 1
kmax *
bin cr sr
observation 210 155
bin cr cr sr sr
process sig bkg sig bkg
process 0 1 0 1
rate 0 200 50 100
th_sig lnN - - 1.12 -
jes lnN - 1.06 1.05 1.08
lumi lnN 1.03 1.03 1.03 1.03
extra_syst lnN - - 1.06 1.04
bkg_cr rateParam * bkg 1.0 [0.1,5.0]
theory group = th_sig
exp group = jes lumi
";
    let (_, mut model) = parse_model(card_txt);
    model.bb = vec![true, true];
    model.structure_mut().rel_err = vec![0.0, 0.04, 0.03, 0.05];

    // 1) Breakdown with explicit groups ["theory", "exp", "autoMCStats"] -> leaves "extra_syst" in "rest"
    let groups = vec![
        "theory".to_string(),
        "exp".to_string(),
        "autoMCStats".to_string(),
    ];
    let bd = breakdown(&model, &groups, &hep_combine::quiet).unwrap();
    assert_eq!(bd.poi, "r");
    assert_eq!(bd.components.len(), 4); // theory, exp, autoMCStats, rest
    assert_eq!(bd.components[0].name, "theory");
    assert_eq!(bd.components[1].name, "exp");
    assert_eq!(bd.components[2].name, "autoMCStats");
    assert_eq!(bd.components[3].name, "rest");
    assert_eq!(bd.components[2].frozen.len(), 2); // prop_bincr_bin0, prop_binsr_bin0
    assert_eq!(bd.components[3].frozen, vec!["extra_syst"]);

    // Verify every component > 0 and exact Pythagorean sum:
    // stat^2 + sum(comp^2) == total^2  AND  stat^2 + syst^2 == total^2!
    for side in 0..2 {
        assert!(bd.total_err[side] > bd.stat_err[side]);
        assert!(bd.syst_err[side] > 0.0);
        let quad_syst = (bd.stat_err[side].powi(2) + bd.syst_err[side].powi(2)).sqrt();
        assert!(
            (quad_syst - bd.total_err[side]).abs() < 1e-10,
            "side {side}: stat^2 + syst^2 != total^2"
        );
        let comp_sq_sum: f64 = bd
            .components
            .iter()
            .map(|c| {
                if side == 0 {
                    c.down.powi(2)
                } else {
                    c.up.powi(2)
                }
            })
            .sum();
        let quad_all = (bd.stat_err[side].powi(2) + comp_sq_sum).sqrt();
        assert!(
            (quad_all - bd.total_err[side]).abs() < 1e-6,
            "side {side}: stat^2 + sum(comp^2) = {quad_all} vs total = {}",
            bd.total_err[side]
        );
        for c in &bd.components {
            assert!(!c.clamped, "unexpected clamped radicand on {}", c.name);
            let err = if side == 0 { c.down } else { c.up };
            assert!(err > 0.0, "expected positive contribution for {}", c.name);
        }
    }

    // 2) Pure stat-vs-syst breakdown (empty groups) agrees with the stat/syst above!
    let bd_plain = breakdown(&model, &[], &hep_combine::quiet).unwrap();
    assert!(bd_plain.components.is_empty());
    assert!((bd_plain.stat_err[0] - bd.stat_err[0]).abs() < 1e-5);
    assert!((bd_plain.stat_err[1] - bd.stat_err[1]).abs() < 1e-5);
    assert!((bd_plain.syst_err[0] - bd.syst_err[0]).abs() < 1e-5);
    assert!((bd_plain.syst_err[1] - bd.syst_err[1]).abs() < 1e-5);

    // 3) Confirm Combine's 68.00% CL level (0.4944731145) produces slightly narrower intervals than 0.5
    let bd_68 = breakdown_with(&model, &[], 0.4944731145, &hep_combine::quiet).unwrap();
    assert!(bd_68.total_err[0] < bd.total_err[0]);
    assert!(bd_68.total_err[1] < bd.total_err[1]);

    // 4) Table & JSON export sanity
    let tbl = bd.table();
    assert!(tbl.contains("stat") && tbl.contains("theory") && tbl.contains("autoMCStats"));
    let js = bd.to_json();
    assert_eq!(js["poi"], "r");
    assert_eq!(js["components"].as_array().unwrap().len(), 4);
}

#[test]
fn hist_mode_2_model_build_converts_events_template_and_strips_lnn() {
    // Simulate exact output of `shapes::expand` for a 2-bin channel with `autoMCStats 0 0 2`:
    // Nominal h0 = [20, 30] (I=50), raw Up = [26, 39] (I=65, ku=1.3), raw Down = [16, 24] (I=40, kd=0.8).
    // `shapes::expand` produces normalized Events morphs (here diff=sum=0 since pure norm shift!)
    // plus an extracted lnN entry (0.8/1.3). `Model::build` with hist_mode == 2 must fold ku/kd
    // back into unnormalized linear morphing and remove the AsymPow lnN effect!
    let card_txt = "\
imax 2
jmax 0
kmax *
shapes * * dummy.root $PROCESS
bin ch1__b1 ch1__b2
observation 25 35
bin ch1__b1 ch1__b2
process sig sig
process 0 0
rate 50 50
jes lnN 0.8/1.3 0.8/1.3
* autoMCStats 0 0 2
";
    let card = datacard::parse_with_options(
        "hm2.txt",
        card_txt,
        datacard::ParseOptions {
            allow_no_background: true,
            ..Default::default()
        },
    )
    .unwrap();
    let mc = vec![(20.0, 2.0), (30.0, 3.0)];
    let expanded = hep_combine::shapes::Expanded {
        templates: vec![Template {
            cells: vec![0, 1],
            h0: vec![20.0, 30.0],
            morphs: vec![Morph {
                name: "jes".into(),
                param: usize::MAX,
                scale: 1.0,
                region: 1.0,
                diff: vec![0.0, 0.0],
                sum: vec![0.0, 0.0],
            }],
            mode: TemplateMode::Events,
            log: false,
            integral: 50.0,
            err: vec![0.04, 0.06],
        }],
        channel_of: vec!["ch1".into(), "ch1".into()],
        bin_edges: Vec::new(),
        shape_files: Vec::new(),
    };
    let model = Model::build(&card, Some(&mc), Some(expanded)).unwrap();
    assert_eq!(model.templates[0].mode, TemplateMode::Unnormalized);
    assert!(model.lnn[0].cells.is_empty()); // AsymPow extra norm removed!

    // Linear extrapolation at theta = +2: h0 + 2 * (Up - h0) = [32, 48]
    let y2 = model.cell_yields(&[2.0, 1.0]);
    assert!((y2[0] - 32.0).abs() < 1e-10, "y2[0] = {}", y2[0]);
    assert!((y2[1] - 48.0).abs() < 1e-10, "y2[1] = {}", y2[1]);
    assert_grad_matches_fd(&model, &[0.4, 1.1], 1e-7);
    assert_grad_matches_fd(&model, &[1.8, 0.9], 1e-7);
}

#[test]
fn sample_gobs_for_toy_and_zero_nuisance_selectors() {
    // 1. Model with asymmetric param + gmN + BB-lite: draw frequentist toy global observables
    let card_txt = "\
imax 1
jmax 1
kmax *
bin ch1
observation 120
bin ch1 ch1
process sig bkg
process 0 1
rate 10 100
a rateParam ch1 sig 1.0 [0.1,5.0]
a param 1.0 -0.2/+0.6 [0.1,5.0]
ctrl gmN 25 - 4.0
";
    let (_, mut model) = parse_model(card_txt);
    model.bb = vec![true];
    model.structure_mut().rel_err = vec![0.05, 0.05];
    let mut rng = Rng::new(777);
    let params = model.initial.clone();
    let (gobs, bb_gobs) = model.sample_gobs_for_toy(&params, &mut rng);
    assert_eq!(gobs.len(), model.names.len());
    assert_eq!(bb_gobs.len(), 1);
    assert!(gobs[model.index("a").unwrap()].is_finite());
    assert!(gobs[model.index("ctrl").unwrap()] >= 0.0);
    assert!(bb_gobs[0].is_finite());

    // 2. Zero-nuisance card: `all`, `allConstrainedNuisances`, `^POI`, `floatAllNuisances` must not crash!
    let zero_txt = "\
imax 1
jmax 0
kmax 0
bin ch1
observation 12
bin ch1
process sig
process 0
rate 10
";
    let (_, mut zero_model) = parse_model_sig_only(zero_txt);
    let cfg = ParamConfig {
        float_parameters: vec!["all".into()],
        freeze_parameters: vec!["allConstrainedNuisances".into()],
        freeze_nuisance_groups: vec!["^POI".into()],
        float_all_nuisances: true,
        ..Default::default()
    };
    let ap = apply_combine_v11_config(&mut zero_model, &cfg).unwrap();
    assert!(ap.active_nuisances.is_empty());
    assert!(ap.frozen_params.is_empty());
}
