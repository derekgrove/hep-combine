//! Wave 4 Stage 4A verification suite (`G3.02`, `G3.03`, `G3.06`):
//! 1. Bidirectional HS3 `v0.2` & `pyhf` JSON codec + RFC 6902 patchsets (`src/hs3.rs`)
//! 2. Simplified Likelihoods `SLv1` / `SLv2` (`overall_total_M3`) & `CompositeSlLikelihood` (`src/simplified.rs`)
//! 3. Horizontal CDF-quantile morphing (`th1fmorph`), moment morphing, `Spline1D`, & `SplineND` (`src/morph.rs`)

use hep_combine::datacard::parse;
use hep_combine::fit::{fit, fit_with};
use hep_combine::formula;
use hep_combine::hs3::{
    apply_pyhf_patch, apply_pyhf_patchset, export_model_to_hs3_json, export_pyhf_json,
    import_model_from_hs3_json, import_pyhf_json,
};
use hep_combine::model::{Model, Morph, Template, TemplateMode, YieldScale};
use hep_combine::morph::{
    horizontal_morph_1d, horizontal_morph_grid, moment_morph_1d, Extrapolation, MomentMorphMode,
    RbfKernel, Spline1D, Spline1DKind, SplineND, SplineNDOptions,
};
use hep_combine::simplified::{
    extract_simplified_likelihood, extract_simplified_likelihood_prefit, CompositeSlLikelihood,
    SimplifiedLikelihood, Slv1Likelihood, Slv2Likelihood,
};
use hep_combine::stats::{limits, significance};
use nalgebra::DMatrix;
use serde_json::Value;

// ============================================================================
// 1. HS3 v0.2 & pyhf JSON Codec Tests (G3.02)
// ============================================================================

/// Build a rich multi-bin model exercising asymmetric lnN, lnU, rateParam, formula rateParam,
/// gmN, asymmetric param, autoMCStats BB-lite, shape morphing (Template), multi-POI YieldScale,
/// formula constraint (`constr`), and channel_mask.
fn build_rich_test_model() -> Model {
    let card_text = r#"
imax 4
jmax 1
kmax *
------------
bin          sr_b1   sr_b2   sr_b3   cr
observation  24      41      18      115
------------
bin          sr_b1   sr_b1   sr_b2   sr_b2   sr_b3   sr_b3   cr
process      sig     bkg     sig     bkg     sig     bkg     bkg
process      0       1       0       1       0       1       1
rate         6.0     18.0    10.0    32.0    4.0     15.0    110.0
------------
lumi         lnN     1.025   1.025   1.025   1.025   1.025   1.025   1.025
jes          lnN     0.92/1.11 0.95/1.07 0.91/1.10 0.96/1.06 0.90/1.12 0.94/1.08 0.98/1.03
bkg_shape    lnN     -       1.0     -       1.0     -       1.0     -
flat_norm    lnU     -       -       -       -       -       -       1.15
mc_stat_cr   gmN 100 -       -       -       -       -       -       1.1
sf_bkg       rateParam * bkg 1.0 [0.2,3.0]
tf_ratio     rateParam sr_b1 bkg (0.8+0.2*@0) sf_bkg
sf_bkg       param   1.0  -0.12/+0.18
sys_grp      group = lumi jes
"#;
    let card = parse("rich.txt", card_text).unwrap();
    let mut model = Model::new(&card, None).unwrap();

    // Group sr_b1..sr_b3 into one multi-bin channel "sr" and attach a Template with shape morphing
    model.structure_mut().channel_of = vec!["sr".into(), "sr".into(), "sr".into(), "cr".into()];
    // Cells of bkg in sr are indices 1, 3, 5; rates were [18, 32, 15], sum = 65.0
    let bkg_cells = vec![1usize, 3, 5];
    let h0 = vec![18.0, 32.0, 15.0];
    let integral = 65.0;
    for &c in &bkg_cells {
        model.structure_mut().rate[c] = integral;
    }
    let up = [21.0, 30.0, 14.0];
    let dn = [15.5, 33.5, 16.0];
    let mut diff = vec![0.0; 3];
    let mut sum = vec![0.0; 3];
    for b in 0..3 {
        let hd = up[b] - h0[b];
        let ld = dn[b] - h0[b];
        diff[b] = hd - ld;
        sum[b] = hd + ld;
    }
    let shape_idx = model.index("bkg_shape").unwrap();
    model.structure_mut().templates.push(Template {
        cells: bkg_cells,
        h0,
        morphs: vec![Morph {
            name: "bkg_shape".into(),
            param: shape_idx,
            scale: 1.0,
            region: 1.0,
            diff,
            sum,
        }],
        mode: TemplateMode::Events,
        log: false,
        integral,
        err: vec![1.2 / integral, 1.8 / integral, 1.1 / integral],
    });

    // Enable autoMCStats Barlow-Beeston-lite on sr bins (with non-zero bb_gobs on bin 0)
    model.bb = vec![true, true, true, false];
    model.bb_gobs = vec![0.15, 0.0, -0.05, 0.0];
    model.bb_range = Some(7.0);
    model.structure_mut().rel_err[1] = 1.2 / integral;
    model.structure_mut().rel_err[3] = 1.8 / integral;
    model.structure_mut().rel_err[5] = 1.1 / integral;

    // Add a formula constraint (`constr`) tying jes and lumi gently
    let lumi_idx = model.index("lumi").unwrap();
    let jes_idx = model.index("jes").unwrap();
    let c_expr = formula::parse("@0 - 0.5*@1").unwrap();
    model
        .add_formula_constraint("reg_lumi_jes", c_expr, vec![lumi_idx, jes_idx], 2.5)
        .unwrap();

    // Add a second POI + YieldScale::Expr on signal bin 3 (cell index 4)
    let r2_idx = model.add_parameter("r_eft", 1.0, (-5.0, 5.0)).unwrap();
    let r_idx = model.index("r").unwrap();
    model.pois.push(r2_idx);
    let ye_expr = formula::parse("@0 + 0.15*@1*@1").unwrap();
    let ye_idx = model
        .add_yield_expr("sig_eft_scale", ye_expr, vec![r_idx, r2_idx])
        .unwrap();
    model.structure_mut().cell_yield_scale[4] = YieldScale::Expr(ye_idx);

    model
}

#[test]
fn hs3_v02_roundtrip_nll_grad_mle_limits_parity() {
    let model = build_rich_test_model();
    let hs3_json = export_model_to_hs3_json(&model, "wave4_rich_model").unwrap();

    // Verify official HS3 v0.2 schema structure
    let doc: Value = serde_json::from_str(&hs3_json).unwrap();
    assert_eq!(doc["metadata"]["hs3_version"], "0.2");
    assert!(doc["distributions"].as_array().unwrap().len() >= 2);
    assert!(doc["distributions"]
        .as_array()
        .unwrap()
        .iter()
        .any(|d| d["type"] == "histfactory_dist"));
    assert!(doc["data"].as_array().unwrap().len() >= 2);
    assert_eq!(doc["likelihoods"].as_array().unwrap().len(), 1);
    assert_eq!(doc["domains"].as_array().unwrap().len(), 1);
    assert!(doc["parameter_points"].as_array().unwrap().len() >= 2);
    assert_eq!(doc["analyses"].as_array().unwrap().len(), 1);

    // Import back into Model
    let rt = import_model_from_hs3_json(&hs3_json).unwrap();
    assert_eq!(rt.names, model.names, "parameter ordering must round-trip");
    assert_eq!(rt.bins, model.bins);
    assert_eq!(rt.pois, model.pois);
    assert_eq!(rt.lnn.len(), model.lnn.len());
    for (a, b) in rt.lnn.iter().zip(&model.lnn) {
        assert_eq!(a.cells, b.cells);
        for (&x, &y) in a.log_hi.iter().zip(&b.log_hi) {
            assert!((x - y).abs() < 1e-14);
        }
        for (&x, &y) in a.log_lo.iter().zip(&b.log_lo) {
            assert!((x - y).abs() < 1e-14);
        }
    }
    assert_eq!(rt.bb, model.bb);
    assert_eq!(rt.poisson, model.poisson);
    assert_eq!(rt.templates.len(), model.templates.len());

    // Check NLL & analytic gradient parity at multiple diverse parameter points (< 1e-10)
    let mut test_points: Vec<Vec<f64>> = vec![model.initial.clone()];
    let mut p1 = model.initial.clone();
    p1[model.index("lumi").unwrap()] = 0.35;
    p1[model.index("jes").unwrap()] = -0.72;
    p1[model.index("bkg_shape").unwrap()] = 0.41;
    p1[model.index("flat_norm").unwrap()] = -0.25;
    p1[model.index("sf_bkg").unwrap()] = 1.08;
    p1[model.index("mc_stat_cr").unwrap()] = 103.5;
    p1[model.index("r").unwrap()] = 1.35;
    p1[model.index("r_eft").unwrap()] = -0.6;
    test_points.push(p1);

    let mut p2 = model.initial.clone();
    p2[model.index("lumi").unwrap()] = -1.2;
    p2[model.index("jes").unwrap()] = 0.22; // inside smooth |theta| < 0.5 AsymPow regime
    p2[model.index("bkg_shape").unwrap()] = -1.4; // outside smooth region
    p2[model.index("sf_bkg").unwrap()] = 0.91; // below asymmetric param mean (uses sigma_down)
    p2[model.index("r").unwrap()] = 0.4;
    p2[model.index("r_eft").unwrap()] = 1.2;
    test_points.push(p2);

    for (idx, pt) in test_points.iter().enumerate() {
        let (nll_a, grad_a) = model.nll_and_grad(pt);
        let (nll_b, grad_b) = rt.nll_and_grad(pt);
        assert!(
            (nll_a - nll_b).abs() < 1e-11,
            "point {idx}: NLL mismatch {nll_a} vs {nll_b}"
        );
        for (k, (ga, gb)) in grad_a.iter().zip(&grad_b).enumerate() {
            assert!(
                (ga - gb).abs() < 1e-11,
                "point {idx} param {} ({}): grad mismatch {ga} vs {gb}",
                k,
                model.names[k]
            );
        }
    }

    // Check channel_mask round-trip too!
    let mut masked = model.clone();
    masked.set_channel_masked("cr", true);
    let masked_json = export_model_to_hs3_json(&masked, "masked_model").unwrap();
    let masked_rt = import_model_from_hs3_json(&masked_json).unwrap();
    assert!(masked_rt.is_channel_masked("cr"));
    let (mn_a, mg_a) = masked.nll_and_grad(&test_points[1]);
    let (mn_b, mg_b) = masked_rt.nll_and_grad(&test_points[1]);
    assert!((mn_a - mn_b).abs() < 1e-11);
    for (ga, gb) in mg_a.iter().zip(&mg_b) {
        assert!((ga - gb).abs() < 1e-11);
    }

    // Check MLE & asymptotic CLs limits round-trip on a single-POI slice (fixing r_eft = 0)
    let fixed_eft = vec![("r_eft".to_string(), 0.0)];
    let fit_a = fit_with(&model, &fixed_eft, None, 1e-12, 50, &hep_combine::quiet).unwrap();
    let fit_b = fit_with(&rt, &fixed_eft, None, 1e-12, 50, &hep_combine::quiet).unwrap();
    assert!(fit_a.converged && fit_b.converged);
    assert!((fit_a.nll - fit_b.nll).abs() < 1e-11);
    for (va, vb) in fit_a.values.iter().zip(&fit_b.values) {
        assert!(
            (va - vb).abs() < 1e-6 * (1.0 + va.abs()),
            "MLE mismatch {va} vs {vb}"
        );
    }
    // Cross-evaluate NLL and analytic gradient at the MLE to verify < 1e-11 exact parity
    let (nll_cross_a, g_cross_a) = model.nll_and_grad(&fit_a.point);
    let (nll_cross_b, g_cross_b) = rt.nll_and_grad(&fit_a.point);
    assert!((nll_cross_a - nll_cross_b).abs() < 1e-11);
    for (ga, gb) in g_cross_a.iter().zip(&g_cross_b) {
        assert!((ga - gb).abs() < 1e-11);
    }

    // Single-POI limits comparison (with r_eft frozen as constant)
    let mut m_1poi = model.clone();
    let r_eft_idx = m_1poi.index("r_eft").unwrap();
    m_1poi.initial[r_eft_idx] = 0.0;
    m_1poi.constant.push(r_eft_idx);
    m_1poi.pois = vec![m_1poi.index("r").unwrap()];
    let m_1poi_rt =
        import_model_from_hs3_json(&export_model_to_hs3_json(&m_1poi, "one_poi").unwrap()).unwrap();
    let lim_a = limits(&m_1poi, 0.95, false, true, &hep_combine::quiet).unwrap();
    let lim_b = limits(&m_1poi_rt, 0.95, false, true, &hep_combine::quiet).unwrap();
    assert!(
        (lim_a.observed.unwrap() - lim_b.observed.unwrap()).abs() < 1e-6,
        "obs limit mismatch: {:?} vs {:?}",
        lim_a.observed,
        lim_b.observed
    );
    for q in 0..5 {
        assert!(
            (lim_a.expected[q] - lim_b.expected[q]).abs() < 1e-6,
            "exp[{q}] limit mismatch: {} vs {}",
            lim_a.expected[q],
            lim_b.expected[q]
        );
    }
}

#[test]
fn hs3_v02_pure_external_json_without_misc() {
    // Pure HS3 v0.2 JSON containing ZERO Combine-specific `misc` metadata
    let ext_hs3 = r#"{
        "metadata": { "hs3_version": "0.2" },
        "distributions": [
            {
                "name": "model_SR",
                "type": "histfactory_dist",
                "axes": [{ "name": "obs_SR", "min": 0.0, "max": 2.0, "nbins": 2 }],
                "samples": [
                    {
                        "name": "signal",
                        "data": { "contents": [8.0, 12.0] },
                        "modifiers": [
                            { "name": "mu", "type": "normfactor", "parameter": "mu" }
                        ]
                    },
                    {
                        "name": "bkg",
                        "data": { "contents": [50.0, 40.0] },
                        "modifiers": [
                            { "name": "bkg_sys", "type": "normsys", "parameter": "bkg_sys", "data": { "hi": 1.1, "lo": 0.9 } }
                        ]
                    }
                ]
            }
        ],
        "data": [
            { "name": "data_SR", "type": "binned", "contents": [56.0, 50.0] }
        ],
        "likelihoods": [
            { "name": "lh", "distributions": ["model_SR"], "data": ["data_SR"] }
        ],
        "domains": [
            { "name": "dom", "type": "product_domain", "axes": [
                { "name": "mu", "min": 0.0, "max": 10.0 },
                { "name": "bkg_sys", "min": -5.0, "max": 5.0 }
            ]}
        ],
        "parameter_points": [
            { "name": "init", "parameters": [
                { "name": "mu", "value": 1.0 },
                { "name": "bkg_sys", "value": 0.0 }
            ]}
        ],
        "analyses": [
            { "name": "ana", "likelihood": "lh", "domains": ["dom"], "parameters_of_interest": ["mu"], "init": "init" }
        ]
    }"#;
    let m = import_model_from_hs3_json(ext_hs3).unwrap();
    assert_eq!(m.poi, "mu");
    assert_eq!(m.bins.len(), 2);
    let res = fit(&m, &[], None, &hep_combine::quiet).unwrap();
    assert!(res.converged);
    // Expected best-fit mu close to (56-50 + 50-40)/(8+12) = 16/20 = 0.8 (slightly shifted by bkg_sys)
    let mu_hat = res.point[m.index("mu").unwrap()];
    assert!((mu_hat - 0.8).abs() < 0.05, "mu_hat = {mu_hat}");
}

#[test]
fn pyhf_atlas_workspace_and_patchset_analytic_match() {
    // Realistic ATLAS-style background-only pyhf JSON workspace
    let bkgonly_json = r#"{
        "channels": [
            {
                "name": "SR",
                "samples": [
                    {
                        "name": "ttbar",
                        "data": [50.0, 30.0],
                        "modifiers": [
                            { "name": "ttbar_norm", "type": "normsys", "data": { "hi": 1.10, "lo": 0.9090909090909091 } },
                            { "name": "ttbar_shape", "type": "histosys", "data": { "hi_data": [54.0, 26.0], "lo_data": [46.0, 34.0] } },
                            { "name": "staterror_SR", "type": "staterror", "data": [3.0, 2.5] },
                            { "name": "lumi", "type": "lumi", "data": null }
                        ]
                    },
                    {
                        "name": "wjets",
                        "data": [20.0, 15.0],
                        "modifiers": [
                            { "name": "wjets_stat", "type": "shapesys", "data": [2.0, 1.5] }
                        ]
                    }
                ]
            }
        ],
        "observations": [
            { "name": "SR", "data": [75.0, 48.0] }
        ],
        "measurements": [
            {
                "name": "Measurement",
                "config": {
                    "poi": "mu_SIG",
                    "parameters": [
                        { "name": "mu_SIG", "inits": [1.0], "bounds": [[0.0, 10.0]], "fixed": false },
                        { "name": "lumi", "inits": [1.0], "bounds": [[0.5, 1.5]], "auxdata": [1.0], "sigmas": [0.017], "fixed": false }
                    ]
                }
            }
        ],
        "version": "1.0.0"
    }"#;

    // HEPData pyhf patchset injecting a BSM signal sample into SR
    let patchset_json = r#"{
        "metadata": { "analysis_id": "ATLAS-SUSY-TEST" },
        "patches": [
            {
                "metadata": { "name": "m500_m100" },
                "patch": [
                    {
                        "op": "add",
                        "path": "/channels/0/samples/-",
                        "value": {
                            "name": "signal_m500",
                            "data": [12.0, 8.0],
                            "modifiers": [
                                { "name": "mu_SIG", "type": "normfactor", "data": null },
                                { "name": "lumi", "type": "lumi", "data": null }
                            ]
                        }
                    }
                ]
            }
        ]
    }"#;

    // Test both apply_pyhf_patch (single-patch patchset) and apply_pyhf_patchset (named lookup)
    let patched_a = apply_pyhf_patch(bkgonly_json, patchset_json).unwrap();
    let patched_b = apply_pyhf_patchset(bkgonly_json, patchset_json, "m500_m100").unwrap();
    assert_eq!(patched_a, patched_b);

    let model = import_pyhf_json(&patched_a).unwrap();
    assert_eq!(model.poi, "mu_SIG");
    assert_eq!(model.bins.len(), 2);

    // Analytic likelihood verification at a specific test point
    let mut pt = model.initial.clone();
    pt[model.index("ttbar_norm").unwrap()] = 0.5; // symmetric lnN -> 1.1^0.5
    pt[model.index("ttbar_shape").unwrap()] = 1.0; // exact hi_data [54, 26]
    pt[model.index("lumi").unwrap()] = 1.02;
    pt[model.index("mu_SIG").unwrap()] = 0.8;
    let ws0 = model.index("wjets_stat_bin0").unwrap();
    let ws1 = model.index("wjets_stat_bin1").unwrap();
    // shapesys n_eff = (20/2)^2 = 100 and (15/1.5)^2 = 100
    assert!((model.gobs[ws0] - 100.0).abs() < 1e-12);
    assert!((model.gobs[ws1] - 100.0).abs() < 1e-12);
    pt[ws0] = 98.0;
    pt[ws1] = 102.0;

    // Verify analytic gradient matches central FD (< 1e-7) across ALL parameters!
    let (nll0, grad0) = model.nll_and_grad(&pt);
    assert!(nll0.is_finite());
    let eps = 1e-6;
    for k in 0..pt.len() {
        let mut up = pt.clone();
        let mut dn = pt.clone();
        up[k] += eps;
        dn[k] -= eps;
        let fd = (model.nll(&up) - model.nll(&dn)) / (2.0 * eps);
        assert!(
            (grad0[k] - fd).abs() < 1e-7 * (1.0 + fd.abs()),
            "pyhf param {} ({}): grad {} vs fd {}",
            k,
            model.names[k],
            grad0[k],
            fd
        );
    }

    // Verify fit & asymptotic CLs limits work cleanly
    let res = fit(&model, &[], None, &hep_combine::quiet).unwrap();
    assert!(res.converged, "pyhf fit failed: {}", res.message);
    let lim = limits(&model, 0.95, false, true, &hep_combine::quiet).unwrap();
    assert!(lim.observed.unwrap() > 0.0 && lim.expected[2] > 0.0);

    // Verify exact closed-form single-bin pyhf counting likelihood (1 bin, no systematics)
    let simple_pyhf = r#"{
        "channels": [{
            "name": "c1",
            "samples": [
                { "name": "sig", "data": [10.0], "modifiers": [{ "name": "mu", "type": "normfactor", "data": null }] },
                { "name": "bkg", "data": [20.0], "modifiers": [] }
            ]
        }],
        "observations": [{ "name": "c1", "data": [25.0] }],
        "measurements": [{ "name": "M", "config": { "poi": "mu", "parameters": [] } }],
        "version": "1.0.0"
    }"#;
    let m_simple = import_pyhf_json(simple_pyhf).unwrap();
    let f_simple = fit(&m_simple, &[], None, &hep_combine::quiet).unwrap();
    // Analytic MLE: 20 + 10*mu = 25 -> mu_hat = 0.5, sigma = sqrt(25)/10 = 0.5
    assert!((f_simple.values[0] - 0.5).abs() < 1e-10);
    assert!((f_simple.errors[0] - 0.5).abs() < 1e-8);

    // Export pyhf JSON and re-import to verify round-trip
    let re_exported = export_pyhf_json(&m_simple).unwrap();
    let re_imported = import_pyhf_json(&re_exported).unwrap();
    let f_re = fit(&re_imported, &[], None, &hep_combine::quiet).unwrap();
    assert!((f_re.values[0] - f_simple.values[0]).abs() < 1e-12);
    assert!((f_re.nll - f_simple.nll).abs() < 1e-12);
}

// ============================================================================
// 2. Simplified Likelihoods SLv1, SLv2 (overall_total_M3) & Composite (G3.03)
// ============================================================================

#[test]
fn slv2_reproduces_exact_moments_and_analytic_gradients() {
    // 3 correlated bins with positive, negative, and zero skewness
    let m1 = vec![25.0, 40.0, 15.0];
    let cov = DMatrix::from_row_slice(
        3,
        3,
        &[
            16.0, 6.0, -3.0, // var = 16, sigma = 4 -> max |m3| = 2*sqrt(2)*64 ≈ 181
            6.0, 25.0, 4.0, // var = 25, sigma = 5 -> max |m3| = 2*sqrt(2)*125 ≈ 353
            -3.0, 4.0, 9.0, // var = 9, sigma = 3 -> max |m3| = 2*sqrt(2)*27 ≈ 76.3
        ],
    );
    let m3 = vec![45.0, -30.0, 0.0];
    let sl = SimplifiedLikelihood {
        bin_names: vec!["b0".into(), "b1".into(), "b2".into()],
        observed: vec![28.0, 38.0, 17.0],
        background: m1.clone(),
        covariance: cov.clone(),
        third_moments: Some(m3.clone()),
        signal_nominal: vec![5.0, 8.0, 4.0],
    };

    // Verify JSON round-trip (CMS HEPData / Spey format)
    let sl_json = sl.to_json().unwrap();
    let sl_rt = SimplifiedLikelihood::from_json(&sl_json).unwrap();
    assert_eq!(sl_rt.bin_names, sl.bin_names);
    assert_eq!(sl_rt.observed, sl.observed);
    assert_eq!(sl_rt.third_moments, sl.third_moments);
    for r in 0..3 {
        for c in 0..3 {
            assert!((sl_rt.covariance[(r, c)] - cov[(r, c)]).abs() < 1e-14);
        }
    }

    // Verify SLv2 reproduces (m1, cov, m3) analytically to < 1e-12!
    let slv2 = Slv2Likelihood::new(&sl).unwrap();
    let (r_m1, r_m2, r_m3) = slv2.reproduced_moments();
    for i in 0..3 {
        assert!(
            (r_m1[i] - m1[i]).abs() < 1e-12,
            "m1[{i}]: got {} expected {}",
            r_m1[i],
            m1[i]
        );
        assert!(
            (r_m3[i] - m3[i]).abs() < 1e-12,
            "m3[{i}]: got {} expected {}",
            r_m3[i],
            m3[i]
        );
        for j in 0..3 {
            assert!(
                (r_m2[(i, j)] - cov[(i, j)]).abs() < 1e-12,
                "m2[{i},{j}]: got {} expected {}",
                r_m2[(i, j)],
                cov[(i, j)]
            );
        }
    }

    // Verify SLv1 & SLv2 analytic gradients match central FD to < 1e-7
    let slv1 = Slv1Likelihood::new(&sl).unwrap();
    let pt1 = vec![0.4, -0.7, 0.25, 1.2];
    let (_, g1) = slv1.nll_and_grad(&pt1);
    let (_, g2) = slv2.nll_and_grad(&pt1);
    let h = 1e-6;
    for k in 0..pt1.len() {
        let mut up = pt1.clone();
        let mut dn = pt1.clone();
        up[k] += h;
        dn[k] -= h;
        let fd1 = (slv1.nll(&up) - slv1.nll(&dn)) / (2.0 * h);
        let fd2 = (slv2.nll(&up) - slv2.nll(&dn)) / (2.0 * h);
        assert!(
            (g1[k] - fd1).abs() < 1e-7 * (1.0 + fd1.abs()),
            "SLv1 grad[{k}] {} vs fd {}",
            g1[k],
            fd1
        );
        assert!(
            (g2[k] - fd2).abs() < 1e-7 * (1.0 + fd2.abs()),
            "SLv2 grad[{k}] {} vs fd {}",
            g2[k],
            fd2
        );
    }

    // Verify SLv2 with m3 = 0 matches SLv1 fit, limits, and significance identically!
    let sl_sym = SimplifiedLikelihood {
        third_moments: Some(vec![0.0, 0.0, 0.0]),
        ..sl.clone()
    };
    let s1 = Slv1Likelihood::new(&sl_sym).unwrap();
    let s2 = Slv2Likelihood::new(&sl_sym).unwrap();
    let f1 = s1.fit(None).unwrap();
    let f2 = s2.fit(None).unwrap();
    assert!(f1.converged && f2.converged);
    assert!(
        (f1.point[3] - f2.point[3]).abs() < 1e-8,
        "r_hat SLv1={} vs SLv2(m3=0)={}",
        f1.point[3],
        f2.point[3]
    );
    let l1 = s1.limits(0.95, false, true).unwrap();
    let l2 = s2.limits(0.95, false, true).unwrap();
    assert!((l1.observed.unwrap() - l2.observed.unwrap()).abs() < 1e-6);
    assert!((l1.expected[2] - l2.expected[2]).abs() < 1e-6);
    let z1 = s1.significance(false, 1.0).unwrap();
    let z2 = s2.significance(false, 1.0).unwrap();
    assert!((z1.significance - z2.significance).abs() < 1e-6);

    // Verify skewed SLv2 fit, limits, and significance converge cleanly
    let f_skew = slv2.fit(None).unwrap();
    assert!(f_skew.converged);
    let l_skew = slv2.limits(0.95, false, true).unwrap();
    assert!(l_skew.observed.unwrap() > 0.0 && l_skew.expected[2] > 0.0);
    let z_skew = slv2.significance(true, 1.0).unwrap();
    assert!(z_skew.significance > 0.5);
}

#[test]
fn slv1_matches_full_model_on_gaussian_systematics_card() {
    // 2-bin card where background uncertainties are purely linear Gaussian (`rateParam` + `param`)!
    // For additive Gaussian background shifts, SLv1 IS mathematically exact!
    let card_text = r#"
imax 2
jmax 1
kmax *
------------
bin          b1    b2
observation  112   88
------------
bin          b1    b1    b2    b2
process      sig   bkg   sig   bkg
process      0     1     0     1
rate         12.0  100.0 10.0  80.0
------------
nb1          rateParam b1 bkg 1.0
nb2          rateParam b2 bkg 1.0
nb1          param 1.0 0.08
nb2          param 1.0 0.10
"#;
    let card = parse("gauss_bkg.txt", card_text).unwrap();
    let model = Model::new(&card, None).unwrap();

    // Extract simplified likelihood from a prefit/b-only exact Gaussian specification:
    // Here background_i = 100*nb1 ~ N(100, 8^2) and 80*nb2 ~ N(80, 8^2) independently!
    let sl_exact = SimplifiedLikelihood {
        bin_names: vec!["b1".into(), "b2".into()],
        observed: vec![112.0, 88.0],
        background: vec![100.0, 80.0],
        covariance: DMatrix::from_diagonal(&nalgebra::DVector::from_vec(vec![64.0, 64.0])),
        third_moments: None,
        signal_nominal: vec![12.0, 10.0],
    };
    let slv1 = Slv1Likelihood::new(&sl_exact).unwrap();

    let f_full = fit_with(&model, &[], None, 1e-12, 50, &hep_combine::quiet).unwrap();
    let f_sl = slv1.fit(None).unwrap();
    let r_full = f_full.point[model.index("r").unwrap()];
    let r_sl = f_sl.point[slv1.n_nuisances()];
    assert!(
        (r_full - r_sl).abs() < 1e-8,
        "MLE r mismatch: full={r_full}, SLv1={r_sl}"
    );

    let lim_full = limits(&model, 0.95, true, true, &hep_combine::quiet).unwrap();
    let lim_sl = slv1.limits(0.95, true, true).unwrap();
    assert!(
        (lim_full.observed.unwrap() - lim_sl.observed.unwrap()).abs() < 1e-5,
        "obs limit mismatch: full={:?}, SLv1={:?}",
        lim_full.observed,
        lim_sl.observed
    );
    assert!(
        (lim_full.expected[2] - lim_sl.expected[2]).abs() < 1e-5,
        "exp0 limit mismatch: full={}, SLv1={}",
        lim_full.expected[2],
        lim_sl.expected[2]
    );

    let sig_full = significance(&model, false, 1.0, &hep_combine::quiet);
    let sig_sl = slv1.significance(false, 1.0).unwrap();
    assert!(
        (sig_full.significance - sig_sl.significance).abs() < 1e-5,
        "significance mismatch: full={}, SLv1={}",
        sig_full.significance,
        sig_sl.significance
    );

    // Also verify extract_simplified_likelihood (deterministic toys + skewed lnN M3 > 0)
    let ln_card = parse(
        "skew.txt",
        r#"
imax 2
jmax 1
kmax *
------------
bin          b1   b2
observation  18   12
------------
bin          b1   b1   b2   b2
process      sig  bkg  sig  bkg
process      0    1    0    1
rate         5.0  15.0 4.0  10.0
------------
syst         lnN  -    1.45 -    1.35
"#,
    )
    .unwrap();
    let ln_model = Model::new(&ln_card, None).unwrap();
    // Unmasked post-fit extraction must be refused loudly to prevent double-counting observed data (EXT-22).
    let bfit = fit(&ln_model, &[("r".into(), 0.0)], None, &hep_combine::quiet).unwrap();
    assert!(
        extract_simplified_likelihood(&ln_model, &bfit, 100, 42).is_err(),
        "unmasked post-fit SL extraction must be refused"
    );
    let extracted_a = extract_simplified_likelihood_prefit(&ln_model, 4000, 42).unwrap();
    let extracted_b = extract_simplified_likelihood_prefit(&ln_model, 4000, 42).unwrap();
    assert_eq!(
        extracted_a, extracted_b,
        "toy extraction must be deterministic"
    );
    let m3 = extracted_a.third_moments.as_ref().unwrap();
    assert!(
        m3[0] > 0.0 && m3[1] > 0.0,
        "log-normal background must yield strictly positive M3: {m3:?}"
    );
    // Linear-propagation extraction (n_toys = 0) yields exact rank-1 covariance (1 systematic across 2 bins)
    let extracted_lin = extract_simplified_likelihood_prefit(&ln_model, 0, 0).unwrap();
    let rank1_slv1 = extracted_lin.to_slv1().unwrap();
    assert_eq!(rank1_slv1.n_nuisances(), 1);
    let f_rank1 = rank1_slv1.fit(None).unwrap();
    assert!(f_rank1.converged);

    // Toy-extracted curved lnN covariance + positive M3 fits cleanly in SLv1 & clamped SLv2
    // (a single lnN with different kappas 1.45 vs 1.35 overshoots exact rank-1 quadratic rho=1 by ~0.09%,
    // which strict to_slv2() reports and to_slv2_clamped() handles with an explicit warning: EXT-36).
    let toy_slv1 = extracted_a.to_slv1().unwrap();
    let (toy_slv2, slv2_warns) = extracted_a.to_slv2_clamped().unwrap();
    assert!(
        !slv2_warns.is_empty(),
        "expected boundary warning on rank-1 asymmetric lnN"
    );
    assert!(toy_slv1.fit(None).unwrap().converged);
    assert!(toy_slv2.fit(None).unwrap().converged);
}

#[test]
fn composite_sl_likelihood_tightens_poi_errors_matching_exact_gaussian_math() {
    // Purely Gaussian 2-POI SMEFT test:
    // Model measures (cHW, cHB) via 2 Gaussian `param` constraints (mean_1, cov_1) with a dummy masked bin
    // so NLL_model(cHW, cHB) = 0.5 * ((cHW - 0.8)/0.5)^2 + 0.5 * ((cHB + 0.4)/0.4)^2.
    // External MultivariateGaussian block measures (cHW, cHB) with correlated covariance Sigma_2!
    // Exact combined precision: P_comb = P_1 + P_2, combined covariance = P_comb^{-1},
    // combined MLE: mu_comb = Sigma_comb * (P_1 mu_1 + P_2 mu_2).
    let card_text = r#"
imax 1
jmax 1
kmax *
------------
bin          dummy
observation  10
------------
bin          dummy dummy
process      sig   bkg
process      0     1
rate         1.0   10.0
------------
cHW          rateParam dummy bkg 0.8
cHB          rateParam dummy bkg -0.4
cHW          param 0.8  0.5  [-10,10]
cHB          param -0.4 0.4  [-10,10]
"#;
    let card = parse("smeft.txt", card_text).unwrap();
    let mut model = Model::new(&card, None).unwrap();
    // Mask the dummy Poisson bin & freeze r so Model contributes the EXACT diagonal Gaussian on (cHW, cHB)
    model.set_channel_masked("dummy", true);
    let r_idx = model.index("r").unwrap();
    model.constant.push(r_idx);
    let chw_idx = model.index("cHW").unwrap();
    let chb_idx = model.index("cHB").unwrap();
    model.pois = vec![chw_idx, chb_idx];
    model.poi = "cHW".into();

    let mu1 = nalgebra::DVector::from_vec(vec![0.8, -0.4]);
    let p1 = DMatrix::from_row_slice(2, 2, &[1.0 / 0.25, 0.0, 0.0, 1.0 / 0.16]);

    let mu2 = nalgebra::DVector::from_vec(vec![0.2, 0.3]);
    let cov2 = DMatrix::from_row_slice(2, 2, &[0.09, 0.036, 0.036, 0.16]); // rho = 0.3
    let p2 = cov2.clone().try_inverse().unwrap();

    let p_comb = &p1 + &p2;
    let cov_comb_exact = p_comb.clone().try_inverse().unwrap();
    let mu_comb_exact = &cov_comb_exact * (&p1 * &mu1 + &p2 * &mu2);

    let mut comp = CompositeSlLikelihood::new(model);
    comp.add_gaussian_block(
        "external_smeft_cov",
        vec!["cHW".into(), "cHB".into()],
        vec![mu2[0], mu2[1]],
        cov2,
    )
    .unwrap();

    // Verify analytic gradient of CompositeSlLikelihood matches FD (< 1e-7)
    let probe = vec![0.5, -0.1, 1.0];
    let (_, g_comp) = comp.nll_and_grad(&probe);
    let eps = 1e-6;
    for k in 0..probe.len() {
        let mut up = probe.clone();
        let mut dn = probe.clone();
        up[k] += eps;
        dn[k] -= eps;
        let fd = (comp.nll(&up) - comp.nll(&dn)) / (2.0 * eps);
        assert!(
            (g_comp[k] - fd).abs() < 1e-7 * (1.0 + fd.abs()),
            "Composite grad[{k}] {} vs fd {}",
            g_comp[k],
            fd
        );
    }

    let res = comp.fit(&[], None).unwrap();
    assert!(res.converged, "Composite fit failed: {}", res.message);
    assert_eq!(res.names, vec!["cHW", "cHB"]);
    for i in 0..2 {
        assert!(
            (res.values[i] - mu_comb_exact[i]).abs() < 1e-9,
            "MLE[{i}]: got {} expected {}",
            res.values[i],
            mu_comb_exact[i]
        );
        for j in 0..2 {
            assert!(
                (res.covariance[(i, j)] - cov_comb_exact[(i, j)]).abs() < 1e-7,
                "Cov[{i},{j}]: got {} expected {}",
                res.covariance[(i, j)],
                cov_comb_exact[(i, j)]
            );
        }
    }
    // Verify combined errors are strictly tighter than standalone Model errors (0.5 and 0.4)
    assert!(res.errors[0] < 0.5 && res.errors[1] < 0.4);

    // Also test combining a full counting Model with external SLv1 and SLv2 blocks sharing `r`
    let base_card = parse(
        "base.txt",
        r#"
imax 1
jmax 1
kmax *
------------
bin          sr_cms
observation  120
------------
bin          sr_cms sr_cms
process      sig    bkg
process      0      1
rate         20.0   100.0
------------
bkg_unc      lnN    - 1.05
"#,
    )
    .unwrap();
    let base_model = Model::new(&base_card, None).unwrap();
    let base_fit = fit(&base_model, &[], None, &hep_combine::quiet).unwrap();
    let base_err_r = base_fit.errors[base_fit.names.iter().position(|n| n == "r").unwrap()];

    let ext_sl = SimplifiedLikelihood {
        bin_names: vec!["sr_ext0".into(), "sr_ext1".into()],
        observed: vec![62.0, 44.0],
        background: vec![50.0, 35.0],
        covariance: DMatrix::from_row_slice(2, 2, &[9.0, 2.0, 2.0, 6.25]),
        third_moments: Some(vec![4.0, 2.5]),
        signal_nominal: vec![12.0, 9.0],
    };

    let mut comp_sl12 = CompositeSlLikelihood::new(base_model);
    comp_sl12.add_slv1_block("ext_slv1", "r", &ext_sl).unwrap();
    comp_sl12.add_slv2_block("ext_slv2", "r", &ext_sl).unwrap();

    // Check joint analytic gradient vs FD across all parameters (Model + SLv1 + SLv2)
    let mut pt_j = comp_sl12.initial().to_vec();
    pt_j[0] = 0.2;
    pt_j[1] = 1.1;
    pt_j[2] = -0.3;
    pt_j[3] = 0.4;
    pt_j[4] = 0.15;
    pt_j[5] = -0.2;
    let (_, gj) = comp_sl12.nll_and_grad(&pt_j);
    for k in 0..pt_j.len() {
        let mut up = pt_j.clone();
        let mut dn = pt_j.clone();
        up[k] += eps;
        dn[k] -= eps;
        let fd = (comp_sl12.nll(&up) - comp_sl12.nll(&dn)) / (2.0 * eps);
        assert!(
            (gj[k] - fd).abs() < 1e-6 * (1.0 + fd.abs()),
            "Composite SL1+SL2 grad[{k}] ({}) {} vs fd {}",
            comp_sl12.names()[k],
            gj[k],
            fd
        );
    }

    let joint_fit = comp_sl12.fit(&[], None).unwrap();
    assert!(joint_fit.converged);
    let joint_err_r = joint_fit.errors[joint_fit.names.iter().position(|n| n == "r").unwrap()];
    assert!(
        joint_err_r < base_err_r,
        "joint error {joint_err_r} must be strictly smaller than standalone {base_err_r}"
    );
}

// ============================================================================
// 3. Horizontal Morphing, Moment Morphing, Spline1D & SplineND (G3.06)
// ============================================================================

fn gaussian_hist(edges: &[f64], mean: f64, sigma: f64, norm: f64) -> Vec<f64> {
    use hep_combine::stats::norm_cdf;
    let mut h = Vec::with_capacity(edges.len() - 1);
    for w in edges.windows(2) {
        let p = norm_cdf((w[1] - mean) / sigma) - norm_cdf((w[0] - mean) / sigma);
        h.push(norm * p);
    }
    let s: f64 = h.iter().sum();
    for v in &mut h {
        *v *= norm / s;
    }
    h
}

fn hist_mean_rms(edges: &[f64], h: &[f64]) -> (f64, f64) {
    let s: f64 = h.iter().sum();
    let mut mu = 0.0;
    for (b, &v) in h.iter().enumerate() {
        mu += (v / s) * 0.5 * (edges[b] + edges[b + 1]);
    }
    let mut var = 0.0;
    for (b, &v) in h.iter().enumerate() {
        let c = 0.5 * (edges[b] + edges[b + 1]);
        var += (v / s) * (c - mu).powi(2);
    }
    (mu, var.sqrt())
}

#[test]
fn horizontal_morph_1d_shifts_gaussian_preserving_width_integral_and_deriv() {
    let n_bins = 160;
    let edges: Vec<f64> = (0..=n_bins).map(|i| 50.0 + i as f64).collect(); // [50, 210], bin width 1
    let sigma = 8.0;
    let h_lo = gaussian_hist(&edges, 100.0, sigma, 100.0);
    let h_hi = gaussian_hist(&edges, 150.0, sigma, 200.0);

    // Midpoint m = 125: mean must be 125, width ~8 (single peak!), integral exact 150.0
    let (h_mid, _dh_mid) = horizontal_morph_1d(&edges, &h_lo, &h_hi, 100.0, 150.0, 125.0).unwrap();
    let integ: f64 = h_mid.iter().sum();
    assert!(
        (integ - 150.0).abs() < 1e-12,
        "integral not conserved: {integ} vs 150.0"
    );
    let (mu, rms) = hist_mean_rms(&edges, &h_mid);
    assert!((mu - 125.0).abs() < 0.05, "peak mean {mu} != 125.0");
    assert!((rms - sigma).abs() < 0.1, "width {rms} != {sigma}");
    // Single-peak check: maximum bin must be near x=125 (bin index 75), NOT at 100 or 150!
    let peak_bin = h_mid
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .unwrap()
        .0;
    let peak_x = 0.5 * (edges[peak_bin] + edges[peak_bin + 1]);
    assert!(
        (peak_x - 125.0).abs() <= 1.0,
        "peak_x = {peak_x} (double-peak artifact if far from 125)"
    );

    // Exact endpoint recovery
    let (h_e0, _) = horizontal_morph_1d(&edges, &h_lo, &h_hi, 100.0, 150.0, 100.0).unwrap();
    let (h_e1, _) = horizontal_morph_1d(&edges, &h_lo, &h_hi, 100.0, 150.0, 150.0).unwrap();
    for b in 0..n_bins {
        assert!((h_e0[b] - h_lo[b]).abs() < 1e-12);
        assert!((h_e1[b] - h_hi[b]).abs() < 1e-12);
    }

    // Analytic derivative vs central FD at a generic non-knot point m = 117.37
    let m_test = 117.37;
    let (_, dh) = horizontal_morph_1d(&edges, &h_lo, &h_hi, 100.0, 150.0, m_test).unwrap();
    let eps = 1e-5;
    let (h_up, _) = horizontal_morph_1d(&edges, &h_lo, &h_hi, 100.0, 150.0, m_test + eps).unwrap();
    let (h_dn, _) = horizontal_morph_1d(&edges, &h_lo, &h_hi, 100.0, 150.0, m_test - eps).unwrap();
    // Sum of derivatives equals exact dI/dm = (200 - 100) / 50 = 2.0
    let sum_dh: f64 = dh.iter().sum();
    assert!((sum_dh - 2.0).abs() < 1e-10, "sum(dh) = {sum_dh} != 2.0");
    for b in 0..n_bins {
        let fd = (h_up[b] - h_dn[b]) / (2.0 * eps);
        assert!(
            (dh[b] - fd).abs() < 1e-5 * (1.0 + fd.abs()),
            "bin {b}: dh={} vs fd={}",
            dh[b],
            fd
        );
    }

    // Multi-template grid morph across [100, 125, 150, 180]
    let grid_vals = [100.0, 125.0, 150.0, 180.0];
    let tpls: Vec<Vec<f64>> = grid_vals
        .iter()
        .map(|&m| gaussian_hist(&edges, m, sigma, 100.0))
        .collect();
    let (hg, _) = horizontal_morph_grid(&edges, &tpls, &grid_vals, 165.0).unwrap();
    let (mu_g, rms_g) = hist_mean_rms(&edges, &hg);
    assert!((mu_g - 165.0).abs() < 0.05);
    assert!((rms_g - sigma).abs() < 0.1);
}

#[test]
fn moment_morph_1d_shifts_mean_and_width_with_exact_deriv() {
    let n_bins = 160;
    let edges: Vec<f64> = (0..=n_bins).map(|i| 50.0 + i as f64).collect();
    // Templates with linearly varying mean AND linearly varying width (tests true sigma ratio, NOT variance ratio!)
    let grid = [100.0, 125.0, 150.0];
    let tpls = vec![
        gaussian_hist(&edges, 100.0, 6.0, 100.0),
        gaussian_hist(&edges, 125.0, 8.0, 125.0),
        gaussian_hist(&edges, 150.0, 10.0, 150.0),
    ];

    for mode in [
        MomentMorphMode::Linear,
        MomentMorphMode::NonLinear,
        MomentMorphMode::NonLinearPosFractions,
        MomentMorphMode::NonLinearLinFractions,
        MomentMorphMode::SineLinear,
    ] {
        let m_test = 112.5;
        let (h, _dh) = moment_morph_1d(&edges, &tpls, &grid, m_test, mode).unwrap();
        let integ: f64 = h.iter().sum();
        assert!(integ > 90.0 && integ < 160.0);
        let (mu, rms) = hist_mean_rms(&edges, &h);
        // RooFit's SineLinear uses s = sin(pi/2 * t) = sqrt(0.5) at t = 0.5 (EXT-41); linear modes use s = 0.5.
        let s_expected = if mode == MomentMorphMode::SineLinear {
            std::f64::consts::FRAC_1_SQRT_2
        } else {
            0.5
        };
        let mu_expected = 100.0 + s_expected * 25.0;
        let rms_expected = 6.0 + s_expected * 2.0;
        assert!(
            (mu - mu_expected).abs() < 0.15,
            "mode {mode:?}: mean {mu} != {mu_expected}"
        );
        assert!(
            (rms - rms_expected).abs() < 0.15,
            "mode {mode:?}: rms {rms} != {rms_expected}"
        );

        // Derivative check vs central FD at a smooth interior point
        let m_fd = 113.73;
        let (_, dh_fd) = moment_morph_1d(&edges, &tpls, &grid, m_fd, mode).unwrap();
        let eps = 1e-5;
        let (hu, _) = moment_morph_1d(&edges, &tpls, &grid, m_fd + eps, mode).unwrap();
        let (hd, _) = moment_morph_1d(&edges, &tpls, &grid, m_fd - eps, mode).unwrap();
        let mut max_err = 0.0_f64;
        for b in 0..n_bins {
            let fd = (hu[b] - hd[b]) / (2.0 * eps);
            max_err = max_err.max((dh_fd[b] - fd).abs());
        }
        assert!(
            max_err < 1e-4,
            "mode {mode:?}: max derivative error {max_err}"
        );
    }
}

#[test]
fn spline1d_exact_cubic_reproduction_akima_pchip_and_derivs() {
    let xs = vec![-2.0, -0.7, 0.0, 0.8, 1.9, 3.0];
    // Arbitrary cubic p(x) = 2.5 - 1.3 x + 0.7 x^2 - 0.4 x^3
    let poly = |x: f64| 2.5 - 1.3 * x + 0.7 * x * x - 0.4 * x * x * x;
    let dpoly = |x: f64| -1.3 + 1.4 * x - 1.2 * x * x;
    let d2poly = |x: f64| 1.4 - 2.4 * x;
    let ys: Vec<f64> = xs.iter().map(|&x| poly(x)).collect();

    // CubicClamped with exact endpoint slopes & CubicNotAKnot must reproduce ANY cubic to < 1e-12!
    let s_clamped = Spline1D::new(
        &xs,
        &ys,
        Spline1DKind::CubicClamped(dpoly(-2.0), dpoly(3.0)),
    )
    .unwrap();
    let s_nak = Spline1D::new(&xs, &ys, Spline1DKind::CubicNotAKnot).unwrap();

    for k in 0..=50 {
        let x = -2.0 + 5.0 * (k as f64) / 50.0;
        let (vc, dc) = s_clamped.eval_and_deriv(x);
        let d2c = s_clamped.eval_deriv2(x);
        assert!((vc - poly(x)).abs() < 1e-12, "clamped val at {x}");
        assert!((dc - dpoly(x)).abs() < 1e-12, "clamped d1 at {x}");
        assert!((d2c - d2poly(x)).abs() < 1e-12, "clamped d2 at {x}");

        let (vn, dn) = s_nak.eval_and_deriv(x);
        let d2n = s_nak.eval_deriv2(x);
        assert!((vn - poly(x)).abs() < 1e-12, "not-a-knot val at {x}");
        assert!((dn - dpoly(x)).abs() < 1e-12, "not-a-knot d1 at {x}");
        assert!((d2n - d2poly(x)).abs() < 1e-12, "not-a-knot d2 at {x}");
    }

    // CubicNatural: exact on a cubic with zero 2nd derivative at endpoints: q(x) = (x+1)^3 - 3(x+1) on [-1, 1]?
    // Actually q''(x) = 6(x - mid), zero at endpoints only if linear; check natural BCs S''(x0)=S''(xn)=0 & C^2 & exact FD deriv!
    let s_nat = Spline1D::new(&xs, &ys, Spline1DKind::CubicNatural).unwrap();
    assert!(s_nat.eval_deriv2(-2.0).abs() < 1e-12);
    assert!(s_nat.eval_deriv2(3.0).abs() < 1e-12);
    // Exact linear reproduction for Natural, Akima, Pchip
    let y_lin: Vec<f64> = xs.iter().map(|&x| 3.2 * x - 1.5).collect();
    for kind in [
        Spline1DKind::CubicNatural,
        Spline1DKind::Akima,
        Spline1DKind::Pchip,
    ] {
        let s = Spline1D::new(&xs, &y_lin, kind).unwrap();
        let (v, d) = s.eval_and_deriv(0.45);
        assert!((v - (3.2 * 0.45 - 1.5)).abs() < 1e-12);
        assert!((d - 3.2).abs() < 1e-12);
    }

    // Akima & Pchip on monotone step-like data: Pchip must stay strictly monotone (no overshoot!)
    let sx = vec![0.0, 1.0, 2.0, 3.0, 4.0, 5.0];
    let sy = vec![0.0, 0.0, 0.0, 1.0, 1.0, 1.0];
    let s_pchip = Spline1D::new(&sx, &sy, Spline1DKind::Pchip).unwrap();
    let s_akima = Spline1D::new(&sx, &sy, Spline1DKind::Akima).unwrap();
    let mut prev = -1.0;
    for k in 0..=100 {
        let x = 5.0 * (k as f64) / 100.0;
        let (vp, dp) = s_pchip.eval_and_deriv(x);
        assert!(vp >= prev - 1e-12 && (-1e-12..=1.0 + 1e-12).contains(&vp));
        assert!(dp >= -1e-12, "PCHIP negative slope {dp} at {x}");
        prev = vp;
        let va = s_akima.eval(x);
        assert!(
            (-1e-12..=1.0 + 1e-12).contains(&va),
            "Akima overshoot {va} at {x}"
        );
    }

    // FD derivative checks on Akima, Pchip, Natural & safe extrapolation
    for kind in [
        Spline1DKind::CubicNatural,
        Spline1DKind::Akima,
        Spline1DKind::Pchip,
    ] {
        let s = Spline1D::new(&xs, &ys, kind)
            .unwrap()
            .with_extrapolation(Extrapolation::Linear);
        for &x in &[-1.3, 0.35, 1.25, 2.4, -3.0, 4.5] {
            let (v, d) = s.eval_and_deriv(x);
            assert!(v.is_finite() && d.is_finite());
            let eps = 1e-6;
            let fd = (s.eval(x + eps) - s.eval(x - eps)) / (2.0 * eps);
            assert!(
                (d - fd).abs() < 1e-7 * (1.0 + fd.abs()),
                "Spline1D {kind:?} at {x}: d={d} vs fd={fd}"
            );
        }
    }
}

#[test]
fn splinend_2d_and_3d_kernels_interpolation_and_analytic_gradients() {
    // 2D smooth test function f(x, y) = sin(x) * cos(y) + 0.3 x - 0.2 y
    let f2d = |x: f64, y: f64| x.sin() * y.cos() + 0.3 * x - 0.2 * y;
    let mut pts2 = Vec::new();
    let mut vals2 = Vec::new();
    for ix in 0..5 {
        for iy in 0..5 {
            let x = -1.0 + 0.5 * ix as f64;
            let y = -1.0 + 0.5 * iy as f64;
            pts2.push(vec![x, y]);
            vals2.push(f2d(x, y));
        }
    }

    let kernels = [
        RbfKernel::ThinPlate,
        RbfKernel::Multiquadric(1.2),
        RbfKernel::Gaussian(1.5),
        RbfKernel::Cubic,
    ];
    let eps = 1e-6;
    for kernel in kernels {
        let sp = SplineND::new(&pts2, &vals2, kernel).unwrap();
        assert_eq!(sp.ndim(), 2);
        assert_eq!(sp.n_points(), 25);

        // Exact interpolation at sample knots (< 1e-10)
        for (pt, &v_true) in pts2.iter().zip(&vals2) {
            let v = sp.eval(pt);
            assert!(
                (v - v_true).abs() < 1e-10,
                "2D {kernel:?} knot mismatch: {v} vs {v_true}"
            );
        }

        // 2D analytic gradient vs central FD (< 1e-7)
        for probe in [[0.13, -0.27], [-0.62, 0.41], [0.75, 0.18]] {
            let (v, g) = sp.eval_and_grad(&probe);
            assert!((v - f2d(probe[0], probe[1])).abs() < 0.05);
            for d in 0..2 {
                let mut up = probe;
                let mut dn = probe;
                up[d] += eps;
                dn[d] -= eps;
                let fd = (sp.eval(&up) - sp.eval(&dn)) / (2.0 * eps);
                assert!(
                    (g[d] - fd).abs() < 1e-7 * (1.0 + fd.abs()),
                    "2D {kernel:?} grad[{d}] at {probe:?}: {} vs fd {fd}",
                    g[d]
                );
            }
        }
    }

    // Exact linear function reproduction in 3D via linear polynomial augmentation
    let lin3d = |x: f64, y: f64, z: f64| 1.5 - 2.3 * x + 0.7 * y + 4.1 * z;
    let mut pts3 = Vec::new();
    let mut vals3_lin = Vec::new();
    let mut vals3_nl = Vec::new();
    let nl3d = |x: f64, y: f64, z: f64| (0.5 * x).cos() + 0.4 * y * y - 0.3 * x * z + 0.2 * z;
    for ix in 0..3 {
        for iy in 0..3 {
            for iz in 0..3 {
                let x = -1.0 + ix as f64;
                let y = -1.0 + iy as f64;
                let z = -1.0 + iz as f64;
                pts3.push(vec![x, y, z]);
                vals3_lin.push(lin3d(x, y, z));
                vals3_nl.push(nl3d(x, y, z));
            }
        }
    }

    let sp3_lin = SplineND::new(&pts3, &vals3_lin, RbfKernel::ThinPlate).unwrap();
    let (vl, gl) = sp3_lin.eval_and_grad(&[0.37, -0.42, 0.81]);
    assert!((vl - lin3d(0.37, -0.42, 0.81)).abs() < 1e-11);
    assert!((gl[0] - (-2.3)).abs() < 1e-11);
    assert!((gl[1] - 0.7).abs() < 1e-11);
    assert!((gl[2] - 4.1).abs() < 1e-11);

    // 3D analytic gradient vs FD across all 4 kernels AND unaugmented Cholesky Gaussian
    for kernel in kernels {
        let sp3 = SplineND::new(&pts3, &vals3_nl, kernel).unwrap();
        let probe = [0.22, -0.35, 0.61];
        let (_, g) = sp3.eval_and_grad(&probe);
        for d in 0..3 {
            let mut up = probe;
            let mut dn = probe;
            up[d] += eps;
            dn[d] -= eps;
            let fd = (sp3.eval(&up) - sp3.eval(&dn)) / (2.0 * eps);
            assert!(
                (g[d] - fd).abs() < 1e-7 * (1.0 + fd.abs()),
                "3D {kernel:?} grad[{d}]: {} vs fd {fd}",
                g[d]
            );
        }
    }

    // Pure Combine RooSplineND mode (Gaussian without polynomial augmentation, Cholesky solve + ridge)
    let sp_chol = SplineND::with_options(
        &pts3,
        &vals3_nl,
        RbfKernel::Gaussian(1.5),
        SplineNDOptions {
            rescale: true,
            regularization: 1e-10,
            linear_polynomial: false,
        },
    )
    .unwrap();
    let probe = [0.22, -0.35, 0.61];
    let (_, gc) = sp_chol.eval_and_grad(&probe);
    for d in 0..3 {
        let mut up = probe;
        let mut dn = probe;
        up[d] += eps;
        dn[d] -= eps;
        let fd = (sp_chol.eval(&up) - sp_chol.eval(&dn)) / (2.0 * eps);
        assert!(
            (gc[d] - fd).abs() < 1e-7 * (1.0 + fd.abs()),
            "3D Cholesky Gaussian grad[{d}]: {} vs fd {fd}",
            gc[d]
        );
    }
}
