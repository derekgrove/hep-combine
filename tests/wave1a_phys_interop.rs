//! Wave 1A regression suite for physics models, HS3/pyhf interop, and simplified likelihoods
//! (`PHYS-01` through `PHYS-24`, excluding docs `PHYS-19`, perf `PHYS-25`, refactor `PHYS-26`,
//! and new models `PHYS-27`).

use hep_combine::datacard::parse;
use hep_combine::fit::fit;
use hep_combine::hs3::{
    apply_pyhf_patch, apply_pyhf_patch_with_options, apply_pyhf_patchset,
    apply_pyhf_patchset_with_options, export_model_to_hs3_json, export_pyhf_json,
    import_model_from_hs3_json, import_pyhf_json, import_pyhf_json_with_warnings, pyhf_to_datacard,
    pyhf_workspace_sha256,
};
use hep_combine::model::Model;
use hep_combine::physics_model::{apply_physics_model, PhysicsModelSpec};
use hep_combine::simplified::{
    extract_simplified_likelihood_prefit, SimplifiedLikelihood, Slv1Likelihood, Slv2Likelihood,
};
use nalgebra::DMatrix;
use serde_json::Value;

fn model_from_card(text: &str) -> Model {
    let card = parse("wave1a.txt", text).expect("parse card");
    Model::new(&card, None).expect("build model")
}

fn assert_close(actual: f64, expected: f64, tol: f64, label: &str) {
    assert!(
        (actual - expected).abs() <= tol,
        "{label}: got {actual}, expected {expected} (|diff| = {}, tol = {tol})",
        (actual - expected).abs()
    );
}

const HIGGS_CARD: &str = "\
imax 4
jmax *
kmax 1
bin          ch_gg    ch_zz    ch_bb    ch_zg
observation  140      125      135      115
bin          ch_gg    ch_gg    ch_gg    ch_zz    ch_zz    ch_zz    ch_bb    ch_bb    ch_bb    ch_zg    ch_zg    ch_zg
process      ggH_hgg  qqH_hgg  bkg      ggH_hzz  qqH_hzz  bkg      WH_hbb   ZH_hbb   bkg      ggH_hzg  qqH_hzg  bkg
process      -1       0        1        -1       0        1        -1       0        1        -1       0        1
rate         30       10       100      20       5        100      20       15       100      10       5        100
lumi lnN     1.025    1.025    1.025    1.025    1.025    1.025    1.025    1.025    1.025    1.025    1.025    1.025
";

// ============================================================================
// PHYS-01: twoHiggsUnconstrained & singletMixing SM/BSM classification & r_SM
// ============================================================================

#[test]
fn phys01_two_higgs_unconstrained_and_singlet_mixing_sm_bsm_rules() {
    // 1. Plain `ggH` is BSM (scaled by `r`); `ggH_SM` is SM (scaled by `r_SM`, fixed at 1.0 by default!)
    let twoh_card = "\
imax 1
jmax 2
kmax 1
bin ch1
observation 115
bin      ch1   ch1     ch1
process  ggH   ggH_SM  bkg
process  0     -1      1
rate     10    5       100
bkgsys lnN - - 1.05
";
    let mut m = model_from_card(twoh_card);
    let summary = apply_physics_model(
        &mut m,
        &PhysicsModelSpec::new(
            "HiggsAnalysis.CombinedLimit.TwoHiggsModels:twoHiggsUnconstrained",
            vec![],
        ),
    )
    .expect("twoHiggsUnconstrained");
    assert_eq!(summary.pois, vec!["r"]);
    let r_sm_idx = m.index("r_SM").unwrap();
    assert!(
        m.constant.contains(&r_sm_idx),
        "r_SM must be fixed at 1.0 by default matching TwoHiggsModels.py:161,188-193"
    );
    let res = fit(&m, &[], None, &hep_combine::quiet).expect("fit twoHiggsUnconstrained");
    assert!(res.converged, "fit must converge: {}", res.message);
    let r_hat = res.point[m.index("r").unwrap()];
    assert_close(r_hat, 1.0, 1e-4, "twoHiggsUnconstrained r_hat");
    assert!(res.errors[0].is_finite() && res.errors[0] > 0.0);

    // Verify `muSMFloating` floats r_SM as nuisance, and `muSMAsPOI` makes it a POI
    let mut m_float = model_from_card(twoh_card);
    let s_float = apply_physics_model(
        &mut m_float,
        &PhysicsModelSpec::new("twoHiggsUnconstrained", vec!["muSMFloating".into()]),
    )
    .unwrap();
    assert_eq!(s_float.pois, vec!["r"]);
    assert!(!m_float.constant.contains(&m_float.index("r_SM").unwrap()));

    let mut m_poi = model_from_card(twoh_card);
    let s_poi = apply_physics_model(
        &mut m_poi,
        &PhysicsModelSpec::new("twoHiggsUnconstrained", vec!["muSMAsPOI".into()]),
    )
    .unwrap();
    assert_eq!(s_poi.pois, vec!["r_SM", "r"]);

    // 2. `*_SM` declared as BACKGROUND MUST STILL be scaled by `r_SM` (and `1-r` in singletMixing)
    //    matching `TwoHiggsBase.getYieldScale` (`TwoHiggsModels.py:29-37`)!
    let sm_as_bkg_card = "\
imax 1
jmax 2
kmax 0
bin ch1
observation 120
bin      ch1   ch1     ch1
process  ggH   ggH_SM  bkg
process  0     1       2
rate     10    20      90
";
    let mut m_bg = model_from_card(sm_as_bkg_card);
    apply_physics_model(
        &mut m_bg,
        &PhysicsModelSpec::new("twoHiggsUnconstrained", vec!["muSMAsPOI".into()]),
    )
    .unwrap();
    let mut pt = m_bg.initial.clone();
    pt[m_bg.index("r").unwrap()] = 2.0;
    pt[m_bg.index("r_SM").unwrap()] = 3.0;
    let y = m_bg.cell_yields(&pt);
    assert_close(y[0], 20.0, 1e-12, "ggH BSM scaled by r");
    assert_close(y[1], 60.0, 1e-12, "ggH_SM background scaled by r_SM");
    assert_close(y[2], 90.0, 1e-12, "ordinary bkg unscaled");

    let mut m_sing = model_from_card(sm_as_bkg_card);
    apply_physics_model(&mut m_sing, &PhysicsModelSpec::new("singletMixing", vec![])).unwrap();
    let mut ps = m_sing.initial.clone();
    ps[m_sing.index("r").unwrap()] = 0.25;
    let ys = m_sing.cell_yields(&ps);
    assert_close(ys[0], 2.5, 1e-12, "singlet ggH BSM = r");
    assert_close(ys[1], 15.0, 1e-12, "singlet ggH_SM background = 1 - r");
    assert_close(ys[2], 90.0, 1e-12, "singlet bkg unscaled");

    // 3. Error if BSM POI `r` scales zero cells (e.g. only `ggH_SM` signal)
    let no_bsm_card = "\
imax 1
jmax 1
kmax 0
bin ch1
observation 105
bin      ch1     ch1
process  ggH_SM  bkg
process  0       1
rate     5       100
";
    let mut m_err = model_from_card(no_bsm_card);
    let err = apply_physics_model(
        &mut m_err,
        &PhysicsModelSpec::new("twoHiggsUnconstrained", vec![]),
    )
    .expect_err("zero BSM cells must error");
    assert!(err.contains("scales 0 cells"), "got: {err}");

    let mut m_sing_err = model_from_card(no_bsm_card);
    let err_s = apply_physics_model(
        &mut m_sing_err,
        &PhysicsModelSpec::new("singletMixing", vec![]),
    )
    .expect_err("zero BSM cells in singletMixing must error");
    assert!(err_s.contains("scales 0 cells"), "got: {err_s}");
}

// ============================================================================
// PHYS-02, PHYS-03, PHYS-07, PHYS-24: HS3 v0.2 import & export correctness
// ============================================================================

fn base_hs3_doc() -> Value {
    serde_json::json!({
        "metadata": { "hs3_version": "0.2" },
        "distributions": [
            {
                "name": "model_ch",
                "type": "histfactory_dist",
                "axes": [{ "name": "obs_x", "min": 0.0, "max": 2.0, "nbins": 2 }],
                "samples": [
                    {
                        "name": "signal",
                        "data": { "contents": [20.0, 10.0] },
                        "modifiers": [{ "name": "mu", "parameter": "mu", "type": "normfactor" }]
                    },
                    {
                        "name": "bkg",
                        "data": { "contents": [100.0, 80.0], "errors": [5.0, 0.0] },
                        "modifiers": [
                            {
                                "name": "syst2",
                                "parameter": "alpha_syst2",
                                "type": "normsys",
                                "constraint_name": "alpha_syst2Constraint",
                                "data": { "hi": 1.1, "lo": 0.9 }
                            },
                            {
                                "name": "mcstat",
                                "type": "staterror",
                                "constraint": "Gauss",
                                "parameters": ["gamma_stat_ch_bin_0", "gamma_stat_ch_bin_1"]
                            }
                        ]
                    }
                ]
            }
        ],
        "data": [
            {
                "name": "obsData_ch",
                "type": "binned",
                "axes": [{ "name": "obs_x", "min": 0.0, "max": 2.0, "nbins": 2 }],
                "contents": [125.0, 88.0]
            }
        ],
        "likelihoods": [
            { "name": "L", "distributions": ["model_ch"], "data": ["obsData_ch"] }
        ],
        "analyses": [
            { "name": "A", "likelihood": "L", "parameters_of_interest": ["mu"], "domains": ["dom"] }
        ],
        "domains": [
            {
                "name": "dom",
                "type": "product_domain",
                "axes": [
                    { "name": "mu", "min": 0.0, "max": 10.0 },
                    { "name": "alpha_syst2", "min": -5.0, "max": 5.0 }
                ]
            }
        ],
        "parameter_points": [
            {
                "name": "default_values",
                "parameters": [
                    { "name": "mu", "value": 1.0 },
                    { "name": "alpha_syst2", "value": 0.0 }
                ]
            }
        ]
    })
}

#[test]
fn phys02_hs3_per_parameter_constraints_aux_center_and_export_obs_defs() {
    let base_val = base_hs3_doc();
    let m_base = import_model_from_hs3_json(&base_val.to_string()).expect("import x1");
    let f_base = fit(&m_base, &[], None, &hep_combine::quiet).expect("fit x1");
    assert!(f_base.converged);
    let mu_base = f_base.point[m_base.index("mu").unwrap()];
    let a_base = f_base.point[m_base.index("alpha_syst2").unwrap()];

    // 1. HistFactory-style explicit gaussian_dist (`x = alpha_syst2, mean = nom_alpha_syst2`)
    let mut x9 = base_val.clone();
    x9["distributions"]
        .as_array_mut()
        .unwrap()
        .push(serde_json::json!({
            "name": "alpha_syst2Constraint",
            "type": "gaussian_dist",
            "x": "alpha_syst2",
            "mean": "nom_alpha_syst2",
            "sigma": 1.0
        }));
    x9["likelihoods"][0]["aux_distributions"] = serde_json::json!(["alpha_syst2Constraint"]);
    x9["parameter_points"][0]["parameters"]
        .as_array_mut()
        .unwrap()
        .push(serde_json::json!({ "name": "nom_alpha_syst2", "value": 0.0, "const": true }));
    let m_x9 = import_model_from_hs3_json(&x9.to_string()).expect("import x9");
    assert!(
        !m_x9.names.iter().any(|n| n == "nom_alpha_syst2"),
        "auxiliary observable nom_alpha_syst2 must not become a model parameter"
    );
    let f_x9 = fit(&m_x9, &[], None, &hep_combine::quiet).unwrap();
    assert_close(
        f_x9.point[m_x9.index("mu").unwrap()],
        mu_base,
        1e-10,
        "x9 mu matches x1",
    );
    assert_close(
        f_x9.point[m_x9.index("alpha_syst2").unwrap()],
        a_base,
        1e-10,
        "x9 alpha matches x1",
    );

    // 2. Unrelated Gaussian constraint on `Lumi` (`x = nominalLumi [const=1.0], mean = Lumi, sigma = 0.02`):
    //    - `alpha_syst2` MUST keep its default N(0,1) constraint!
    //    - `Lumi` MUST be centered at `1.0` (from `nominalLumi`), NOT `0.0`!
    let mut x11 = base_val.clone();
    x11["distributions"]
        .as_array_mut()
        .unwrap()
        .push(serde_json::json!({
            "name": "lumiConstraint",
            "type": "gaussian_dist",
            "x": "nominalLumi",
            "mean": "Lumi",
            "sigma": 0.02
        }));
    x11["parameter_points"][0]["parameters"]
        .as_array_mut()
        .unwrap()
        .extend([
            serde_json::json!({ "name": "Lumi", "value": 1.0 }),
            serde_json::json!({ "name": "nominalLumi", "value": 1.0, "const": true }),
        ]);
    let m_x11 = import_model_from_hs3_json(&x11.to_string()).expect("import x11");
    let f_x11 = fit(&m_x11, &[], None, &hep_combine::quiet).unwrap();
    assert!(f_x11.converged);
    assert_close(
        f_x11.point[m_x11.index("mu").unwrap()],
        mu_base,
        1e-10,
        "x11 mu preserves alpha_syst2 constraint",
    );
    assert_close(
        f_x11.point[m_x11.index("alpha_syst2").unwrap()],
        a_base,
        1e-10,
        "x11 alpha_syst2 matches x1",
    );
    assert_close(
        f_x11.point[m_x11.index("Lumi").unwrap()],
        1.0,
        1e-10,
        "x11 Lumi centered at nominalLumi=1.0",
    );
    let lumi_err = f_x11.errors[f_x11.names.iter().position(|n| n == "Lumi").unwrap()];
    assert_close(lumi_err, 0.02, 1e-6, "x11 Lumi sigma = 0.02");

    // 3. Unknown auxiliary distribution type (`lognormal_dist`) MUST return hard Err!
    let mut x10 = base_val.clone();
    x10["distributions"]
        .as_array_mut()
        .unwrap()
        .push(serde_json::json!({
            "name": "other",
            "type": "lognormal_dist",
            "x": "some_obs",
            "mu": 0.0,
            "sigma": 1.0
        }));
    let err_x10 = import_model_from_hs3_json(&x10.to_string())
        .expect_err("unknown auxiliary distribution must error");
    assert!(err_x10.contains("lognormal_dist"), "got: {err_x10}");

    // 4. HS3 export MUST define `*_obs` auxiliary observables in `default_values` and `domains[0].axes`
    //    for every emitted constraint distribution (ROOT 6.34 `RooJSONFactoryWSTool` compatibility).
    let rp_card = "\
imax 1
jmax 1
kmax 2
bin ch1
observation 110
bin      ch1   ch1
process  sig   bkg
process  0     1
rate     10    100
lumi lnN 1.02 -
bkgnorm rateParam ch1 bkg 1.0
bkgnorm param 1.0 0.1
";
    let m_rp = model_from_card(rp_card);
    let hs3_str = export_model_to_hs3_json(&m_rp, "rp").expect("export HS3");
    let hs3_doc: Value = serde_json::from_str(&hs3_str).unwrap();
    let dvals = hs3_doc["parameter_points"][0]["parameters"]
        .as_array()
        .unwrap();
    let dom_axes = hs3_doc["domains"][0]["axes"].as_array().unwrap();
    for dist in hs3_doc["distributions"].as_array().unwrap() {
        if dist["type"] != "histfactory_dist" {
            if let Some(x_name) = dist.get("x").and_then(Value::as_str) {
                assert!(
                    dvals
                        .iter()
                        .any(|p| p["name"] == x_name && p["const"] == true),
                    "exported aux observable '{x_name}' missing from default_values"
                );
                assert!(
                    dom_axes.iter().any(|a| a["name"] == x_name),
                    "exported aux observable '{x_name}' missing from domains[0].axes"
                );
            }
        }
    }
    // Round-trip preserves parameter list & NLL identically
    let m_rp_rt = import_model_from_hs3_json(&hs3_str).expect("round-trip HS3");
    assert_eq!(m_rp_rt.names, m_rp.names);
    assert_close(
        m_rp_rt.nll(&m_rp.initial),
        m_rp.nll(&m_rp.initial),
        1e-12,
        "HS3 roundtrip NLL",
    );
}

#[test]
fn phys03_phys07_phys24_hs3_likelihood_lookup_missing_data_staterror_and_strict_poi() {
    let base = base_hs3_doc();

    // PHYS-03: analyses[0].likelihood selects `L_obs` even when `L_asimov` comes first
    let mut x8 = base.clone();
    x8["data"] = serde_json::json!([
        { "name": "asimovData_ch", "type": "binned", "contents": [120.0, 90.0] },
        { "name": "obsData_ch", "type": "binned", "contents": [125.0, 88.0] }
    ]);
    x8["likelihoods"] = serde_json::json!([
        { "name": "L_asimov", "distributions": ["model_ch"], "data": ["asimovData_ch"] },
        { "name": "L_obs", "distributions": ["model_ch"], "data": ["obsData_ch"] }
    ]);
    x8["analyses"][0]["likelihood"] = serde_json::json!("L_obs");
    let m_x8 = import_model_from_hs3_json(&x8.to_string()).expect("import x8");
    assert_eq!(m_x8.n_obs, vec![125.0, 88.0]);

    // PHYS-03: missing dataset MUST return hard Err (never silently zero-fill!)
    let mut x4 = base.clone();
    x4["likelihoods"][0]["data"] = serde_json::json!(["obsData_TYPO"]);
    let err_x4 =
        import_model_from_hs3_json(&x4.to_string()).expect_err("missing dataset must error");
    assert!(err_x4.contains("obsData_TYPO"), "got: {err_x4}");

    // PHYS-07: staterror falls back to `sample.data.errors` so raising errors populates `rel_err` and changes fit/profile NLL!
    let m_x1 = import_model_from_hs3_json(&base.to_string()).unwrap();
    assert_eq!(m_x1.bb, vec![true, false]);
    let mut x5 = base.clone();
    x5["distributions"][0]["samples"][1]["data"]["errors"] = serde_json::json!([60.0, 50.0]);
    let m_x5 = import_model_from_hs3_json(&x5.to_string()).unwrap();
    assert_eq!(m_x5.bb, vec![true, true]);
    assert_close(m_x1.rel_err[2], 5.0 / 100.0, 1e-12, "x1 bkg bin0 rel_err");
    assert_close(m_x5.rel_err[2], 60.0 / 100.0, 1e-12, "x5 bkg bin0 rel_err");
    assert_close(m_x5.rel_err[3], 50.0 / 80.0, 1e-12, "x5 bkg bin1 rel_err");
    let f_x1 = fit(&m_x1, &[], None, &hep_combine::quiet).unwrap();
    let f_x5 = fit(&m_x5, &[], None, &hep_combine::quiet).unwrap();
    assert!(
        f_x5.nll < f_x1.nll - 1e-3,
        "raising sample.data.errors from [5,0] to [60,50] must lower best-fit NLL ({} vs {})",
        f_x5.nll,
        f_x1.nll
    );
    let f0_x1 = fit(&m_x1, &[("mu".to_string(), 0.0)], None, &hep_combine::quiet).unwrap();
    let f0_x5 = fit(&m_x5, &[("mu".to_string(), 0.0)], None, &hep_combine::quiet).unwrap();
    let q0_x1 = 2.0 * (f0_x1.nll - f_x1.nll);
    let q0_x5 = 2.0 * (f0_x5.nll - f_x5.nll);
    assert!(
        q0_x1 - q0_x5 > 0.2,
        "larger MC stat errors must substantially weaken discovery q0 ({q0_x1} vs {q0_x5})"
    );

    // PHYS-07: unknown modifier type MUST return hard Err!
    let mut x6 = base.clone();
    x6["distributions"][0]["samples"][1]["modifiers"]
        .as_array_mut()
        .unwrap()
        .push(serde_json::json!({
            "name": "weird",
            "type": "interp_custom_xyz",
            "parameter": "alpha_w"
        }));
    let err_x6 =
        import_model_from_hs3_json(&x6.to_string()).expect_err("unknown modifier must error");
    assert!(err_x6.contains("interp_custom_xyz"), "got: {err_x6}");

    // PHYS-24: missing `parameters_of_interest` MUST error instead of grabbing `extra_names.last()`
    let mut no_poi = base.clone();
    no_poi["analyses"] = serde_json::json!([{ "name": "A", "likelihood": "L" }]);
    let err_poi = import_model_from_hs3_json(&no_poi.to_string())
        .expect_err("HS3 without parameters_of_interest must error");
    assert!(err_poi.contains("parameters_of_interest"), "got: {err_poi}");

    // Standard generic_function without explicit `parameters` list (`expression: "mu*mu"`)
    let mut x3 = base.clone();
    x3["distributions"][0]["samples"][0]["modifiers"][0] =
        serde_json::json!({ "name": "mu2", "parameter": "mu2", "type": "normfactor" });
    x3["functions"] = serde_json::json!([
        { "name": "mu2", "type": "generic_function", "expression": "mu*mu" }
    ]);
    let m_x3 = import_model_from_hs3_json(&x3.to_string()).expect("import generic_function mu*mu");
    let mut p = m_x3.initial.clone();
    p[m_x3.index("mu").unwrap()] = 2.0;
    let y = m_x3.cell_yields(&p);
    assert_close(y[0], 80.0, 1e-10, "mu^2 * 20 = 80");
}

// ============================================================================
// PHYS-04, PHYS-05, PHYS-06, PHYS-08, PHYS-11, PHYS-14, PHYS-15, PHYS-18, PHYS-20, PHYS-22, PHYS-24
// ============================================================================

#[test]
fn phys04_phys05_phys06_phys11_phys14_phys15_physics_model_correctness() {
    // PHYS-04: STXStoSMEFTModel without `paramFile=` or explicit `preset=` fails closed
    let mut m_eft = model_from_card(HIGGS_CARD);
    let err_eft = apply_physics_model(
        &mut m_eft,
        &PhysicsModelSpec::new("STXStoSMEFTModel", vec![]),
    )
    .expect_err("STXStoSMEFTModel without paramFile or preset must fail closed");
    assert!(
        err_eft.contains("paramFile=") && err_eft.contains("preset=illustrative"),
        "got: {err_eft}"
    );

    let mut m_eft_ok = model_from_card(HIGGS_CARD);
    let s_eft = apply_physics_model(
        &mut m_eft_ok,
        &PhysicsModelSpec::new("STXStoSMEFTModel", vec!["preset=illustrative".into()]),
    )
    .expect("explicit preset=illustrative succeeds with warning");
    assert!(
        s_eft
            .notes
            .iter()
            .any(|n| n.contains("WARNING") && n.contains("illustrative")),
        "expected illustrative preset warning in notes: {:?}",
        s_eft.notes
    );

    // PHYS-05 (Wave 4): `BRU=1` now succeeds on cVcF, K2, and STXStoSMEFTModel, adding the YR4
    // partial-width nuisances into both numerator partial widths and total width.
    for (model_name, extra) in [
        ("cVcF", vec!["BRU=1".to_string()]),
        ("K2", vec!["BRU=1".to_string()]),
        (
            "STXStoSMEFTModel",
            vec!["preset=illustrative".into(), "BRU=1".into()],
        ),
    ] {
        let mut m = model_from_card(HIGGS_CARD);
        apply_physics_model(&mut m, &PhysicsModelSpec::new(model_name, extra))
            .unwrap_or_else(|e| panic!("{model_name} with BRU=1 must succeed in Wave 4: {e}"));
        assert!(
            m.names.iter().any(|n| n.starts_with("HiggsDecayWidthTHU_")),
            "{model_name} with BRU=1 must add YR4 partial-width nuisances"
        );
    }
    // Omitting BRU emits a warning note on cVcF / K2
    let mut m_warn = model_from_card(HIGGS_CARD);
    let s_warn = apply_physics_model(&mut m_warn, &PhysicsModelSpec::new("K2", vec![])).unwrap();
    assert!(
        s_warn.notes.iter().any(|n| n.contains("BRU=0")),
        "expected BRU=0 note when BRU omitted: {:?}",
        s_warn.notes
    );

    // PHYS-06 / PHYS-27 (Wave 4): `HiggsWidth:higgswidth` is now implemented as the real Combine
    // on-shell + off-shell HiggsWidth model (not a broken cVcF alias!), and `c5`/`c7`/`c7inv` stay valid.
    {
        let mut m_hw = model_from_card(HIGGS_CARD);
        let s_hw = apply_physics_model(
            &mut m_hw,
            &PhysicsModelSpec::new("HiggsAnalysis.CombinedLimit.HiggsWidth:higgswidth", vec![]),
        )
        .expect("Wave 4 real HiggsWidth:higgswidth must succeed");
        assert!(
            s_hw.pois.iter().any(|p| p == "CMS_zz4l_GGsm"),
            "real HiggsWidth must define CMS_zz4l_GGsm POI, got: {:?}",
            s_hw.pois
        );
    }

    for alias in [
        "HiggsCouplings:c5",
        "HiggsCouplings:c7",
        "HiggsCouplings:c7inv",
    ] {
        let mut m = model_from_card(HIGGS_CARD);
        apply_physics_model(&mut m, &PhysicsModelSpec::new(alias, vec!["BRU=0".into()]))
            .unwrap_or_else(|e| panic!("{alias} must remain valid: {e}"));
    }

    // PHYS-11 + REV-28: Exact decay-channel matching (no substring `contains("hmm")` false
    // positives) with Combine's `promote_hmm = True` default:
    // - A real `ggH_hmm` signal auto-creates floating nuisance `kappa_mu` (not forced into POIs);
    // - A non-hmm signal (`ggH_hgg`) inside a channel whose name happens to contain `"hmm"` does
    //   NOT create `kappa_mu`;
    // - `dohmm=0|false` disables `kappa_mu`, and `dohmm=1|true` enables floating nuisance `kappa_mu`.
    let hmm_card = "\
imax 1
jmax 1
kmax 0
bin ch_hmm_cat
observation 120
bin ch_hmm_cat ch_hmm_cat
process ggH_hmm bkg
process 0 1
rate 20 100
";
    let mut m_k1_default = model_from_card(hmm_card);
    let s_k1_def = apply_physics_model(
        &mut m_k1_default,
        &PhysicsModelSpec::new("K1", vec!["BRU=0".into()]),
    )
    .unwrap();
    assert!(
        !s_k1_def.pois.iter().any(|p| p == "kappa_mu"),
        "kappa_mu must float as a nuisance (not forced into POIs) matching Combine: {:?}",
        s_k1_def.pois
    );
    let kmu_idx = m_k1_default
        .names
        .iter()
        .position(|n| n == "kappa_mu")
        .expect("default K1 on ggH_hmm card must create floating kappa_mu");
    assert!(!m_k1_default.constant.contains(&kmu_idx));

    let non_hmm_substr_card = "\
imax 1
jmax 1
kmax 0
bin ch_hmm_cat
observation 120
bin ch_hmm_cat ch_hmm_cat
process ggH_hgg bkg
process 0 1
rate 20 100
";
    let mut m_k1_non_hmm = model_from_card(non_hmm_substr_card);
    apply_physics_model(
        &mut m_k1_non_hmm,
        &PhysicsModelSpec::new("K1", vec!["BRU=0".into()]),
    )
    .unwrap();
    assert!(
        !m_k1_non_hmm.names.iter().any(|n| n == "kappa_mu"),
        "kappa_mu must NOT be auto-created by channel substring heuristic when signal decay is hgg"
    );

    let mut m_k1_hmm_off = model_from_card(hmm_card);
    apply_physics_model(
        &mut m_k1_hmm_off,
        &PhysicsModelSpec::new("K1", vec!["BRU=0".into(), "dohmm=false".into()]),
    )
    .unwrap();
    assert!(!m_k1_hmm_off.names.iter().any(|n| n == "kappa_mu"));

    let mut m_k1_hmm = model_from_card(hmm_card);
    let s_k1_hmm = apply_physics_model(
        &mut m_k1_hmm,
        &PhysicsModelSpec::new("K1", vec!["BRU=0".into(), "dohmm=true".into()]),
    )
    .unwrap();
    assert!(m_k1_hmm.names.iter().any(|n| n == "kappa_mu"));
    assert!(!s_k1_hmm.pois.iter().any(|p| p == "kappa_mu"));

    // PHYS-14: Keep Combine no-ops (`dohccgluglu=1` on K2, `UseVisibleMu` on singletMixing);
    //          reject genuinely unimplemented active options!
    let mut m_k2_noop = model_from_card(HIGGS_CARD);
    apply_physics_model(
        &mut m_k2_noop,
        &PhysicsModelSpec::new("K2", vec!["BRU=0".into(), "dohccgluglu=1".into()]),
    )
    .expect("dohccgluglu=1 on K2 is a Combine no-op and must remain accepted");

    let mut m_sing_noop = model_from_card(
        "imax 1\njmax 1\nkmax 0\nbin c\nobservation 10\nbin c c\nprocess ggH ggH_SM\nprocess 0 1\nrate 5 5\n",
    );
    apply_physics_model(
        &mut m_sing_noop,
        &PhysicsModelSpec::new("singletMixing", vec!["UseVisibleMu".into()]),
    )
    .expect("UseVisibleMu without BSMDecays is a Combine no-op and must remain accepted");

    for (model_name, opts) in [
        (
            "STXStoSMEFTModel",
            vec!["preset=illustrative".into(), "stage0=1".into()],
        ),
        (
            "STXStoSMEFTModel",
            vec!["preset=illustrative".into(), "STXSU=1".into()],
        ),
        (
            "STXStoSMEFTModel",
            vec![
                "preset=illustrative".into(),
                "freezeOtherParameters=1".into(),
            ],
        ),
        ("cVcF", vec!["dohmm=1".into()]),
        ("cVcF", vec!["dohzg=1".into()]),
        ("twoHiggsUnconstrained", vec!["mHAsPOI".into()]),
        (
            "twoHiggsUnconstrained",
            vec!["higgsMassRange=120,130".into()],
        ),
        ("singletMixing", vec!["mHSMAsPOI".into()]),
    ] {
        let mut m = model_from_card(HIGGS_CARD);
        assert!(
            apply_physics_model(&mut m, &PhysicsModelSpec::new(model_name, opts.clone())).is_err(),
            "{model_name} with {opts:?} must return Err"
        );
    }

    // PHYS-15: K2 without `dohzg` sets `Scaling_hzg = kappa_gam^2` (LHCHCGModels.py:512-515)
    let mut m_k2 = model_from_card(HIGGS_CARD);
    apply_physics_model(
        &mut m_k2,
        &PhysicsModelSpec::new("K2", vec!["BRU=0".into()]),
    )
    .unwrap();
    let mut p = m_k2.initial.clone();
    p[m_k2.index("kappa_gam").unwrap()] = 1.4;
    p[m_k2.index("kappa_W").unwrap()] = 0.8;
    p[m_k2.index("kappa_Z").unwrap()] = 0.9;
    let y = m_k2.cell_yields(&p);
    // ggH_hzg (cell 9, rate 10) / ggH_hgg (cell 0, rate 30) MUST equal 1.0 identically!
    assert_close(
        (y[9] / 10.0) / (y[0] / 30.0),
        1.0,
        1e-12,
        "K2 without dohzg: Scaling_hzg == kappa_gam^2 == Scaling_hgg",
    );
}

#[test]
fn phys08_phys18_phys20_phys22_phys24_mass_guards_provenance_and_parsing() {
    // PHYS-08: `PhysicsModelSpec::with_mass` propagates mass, and out-of-range mass errors!
    let mut m125 = model_from_card(HIGGS_CARD);
    apply_physics_model(
        &mut m125,
        &PhysicsModelSpec::new("cVcF", vec!["BRU=0".into()]).with_mass(125.0),
    )
    .unwrap();
    let mut m12538 = model_from_card(HIGGS_CARD);
    let s12538 = apply_physics_model(
        &mut m12538,
        &PhysicsModelSpec::new("cVcF", vec!["BRU=0".into()]).with_mass(125.38),
    )
    .unwrap();
    // PHYS-08 (Wave 4): [120.0, 130.0] GeV is covered by real YR4 splines (no extrapolation warning at 125.38).
    assert!(
        !s12538.notes.iter().any(|n| n.contains("extrapolated")),
        "125.38 GeV is inside YR4 [120, 130] spline domain: {:?}",
        s12538.notes
    );
    let mut p = m125.initial.clone();
    p[m125.index("kappa_V").unwrap()] = 1.2;
    p[m125.index("kappa_F").unwrap()] = 0.9;
    assert!(
        (m125.cell_yields(&p)[0] - m12538.cell_yields(&p)[0]).abs() > 1e-3,
        "125.38 GeV mass must propagate via PhysicsModelSpec::with_mass"
    );

    for bad_m in [119.0, 119.9, 130.1, 135.0] {
        let mut m = model_from_card(HIGGS_CARD);
        let err = apply_physics_model(
            &mut m,
            &PhysicsModelSpec::new("cVcF", vec!["BRU=0".into()]).with_mass(bad_m),
        )
        .expect_err(&format!("mass {bad_m} outside [120.0, 130.0] must error"));
        assert!(err.contains("120") && err.contains("130"), "got: {err}");
    }

    // PHYS-20: 13p6TeV warns; unsupported energy errors
    let mut m_13p6 = model_from_card(HIGGS_CARD);
    let s_13p6 = apply_physics_model(
        &mut m_13p6,
        &PhysicsModelSpec::new("cVcF", vec!["BRU=0".into(), "energy=13p6TeV".into()]),
    )
    .unwrap();
    assert!(s_13p6.notes.iter().any(|n| n.contains("13.6 TeV")));

    let mut m_bad_e = model_from_card(HIGGS_CARD);
    assert!(apply_physics_model(
        &mut m_bad_e,
        &PhysicsModelSpec::new("cVcF", vec!["BRU=0".into(), "energy=27TeV".into()]),
    )
    .is_err());

    // PHYS-18: K2Undet denominator guard (`1 - BRinv - BRundet <= 0` -> NLL = +inf)
    let mut m_ku = model_from_card(HIGGS_CARD);
    let s_ku = apply_physics_model(
        &mut m_ku,
        &PhysicsModelSpec::new("K2Undet", vec!["BRU=0".into()]),
    )
    .unwrap();
    assert!(s_ku.pois.iter().any(|x| x == "BRundet"));
    let mut p_bad = m_ku.initial.clone();
    p_bad[m_ku.index("BRinv").unwrap()] = 0.5;
    p_bad[m_ku.index("BRundet").unwrap()] = 0.5;
    assert!(
        m_ku.nll(&p_bad).is_infinite(),
        "BRinv + BRundet == 1.0 must produce infinite NLL, got {}",
        m_ku.nll(&p_bad)
    );
    p_bad[m_ku.index("BRinv").unwrap()] = 0.6;
    p_bad[m_ku.index("BRundet").unwrap()] = 0.6;
    assert!(
        m_ku.nll(&p_bad).is_infinite(),
        "BRinv + BRundet > 1 must produce infinite NLL"
    );

    // PHYS-18: SMEFT total-width pole guard (`linear_only=1`, `cdH = 0.5` where S_tot = 1 - 2.8*0.5 < 0)
    let mut m_pole = model_from_card(HIGGS_CARD);
    apply_physics_model(
        &mut m_pole,
        &PhysicsModelSpec::new(
            "STXStoSMEFTModel",
            vec!["preset=illustrative".into(), "linear_only=1".into()],
        ),
    )
    .unwrap();
    let mut p_pole = m_pole.initial.clone();
    p_pole[m_pole.index("cdH").unwrap()] = 0.5;
    assert!(
        m_pole.nll(&p_pole).is_infinite(),
        "SMEFT total-width pole (S_tot <= 0) must yield infinite NLL, got {}",
        m_pole.nll(&p_pole)
    );

    // PHYS-22: ambiguous multiple decay matches & non-decay process postfix error
    let ambig_card = "\
imax 1
jmax 1
kmax 0
bin ch_hgg_hzz
observation 110
bin ch_hgg_hzz ch_hgg_hzz
process ggH bkg
process 0 1
rate 10 100
";
    let mut m_amb = model_from_card(ambig_card);
    let err_amb = apply_physics_model(
        &mut m_amb,
        &PhysicsModelSpec::new("cVcF", vec!["BRU=0".into()]),
    )
    .expect_err("ambiguous channel decay ch_hgg_hzz must error");
    assert!(err_amb.contains("ambiguous"), "got: {err_amb}");

    let bad_postfix_card = "\
imax 1
jmax 1
kmax 0
bin ch_hgg
observation 110
bin ch_hgg ch_hgg
process ggH_typo bkg
process 0 1
rate 10 100
";
    let mut m_pf = model_from_card(bad_postfix_card);
    assert!(
        apply_physics_model(
            &mut m_pf,
            &PhysicsModelSpec::new("cVcF", vec!["BRU=0".into()])
        )
        .is_err(),
        "non-decay process suffix ggH_typo must not silently fall back to channel ch_hgg"
    );

    // PHYS-24: scientific-notation parameter spec `a[1e+2,0,2e+2]` in interferenceModel JSON
    let card_interf = "\
imax 1
jmax 1
kmax 0
bin ch1
observation 120
bin ch1 ch1
process sig bkg
process 0 1
rate 20 100
";
    let tmp = std::env::temp_dir().join("wave1a_interf_sci.json");
    std::fs::write(
        &tmp,
        r#"[{"channel":"ch1","process":"sig","parameters":["a[1e+2,0,2e+2]"],"scaling":[[1.0]]}]"#,
    )
    .unwrap();
    let mut m_sci = model_from_card(card_interf);
    let s_sci = apply_physics_model(
        &mut m_sci,
        &PhysicsModelSpec::new(
            "interferenceModel",
            vec![format!("scalingData={}", tmp.display())],
        ),
    )
    .expect("scientific notation parameter spec a[1e+2,0,2e+2] must parse");
    let _ = std::fs::remove_file(&tmp);
    assert_eq!(s_sci.pois, vec!["a"]);
    assert_close(
        m_sci.initial[m_sci.index("a").unwrap()],
        100.0,
        1e-12,
        "a init = 1e+2",
    );
    assert_close(
        m_sci.bounds[m_sci.index("a").unwrap()].1,
        200.0,
        1e-12,
        "a hi = 2e+2",
    );
}

// ============================================================================
// PHYS-09, PHYS-10, PHYS-12, PHYS-13, PHYS-23, PHYS-24: pyhf interop & patches
// ============================================================================

#[test]
fn phys09_phys10_phys12_phys13_phys23_phys24_pyhf_interop_and_patchsets() {
    // PHYS-09: `sigmas` without `auxdata` on `normsys` defaults center to 0.0 (NOT 1.0!)
    let ws_sigmas = r#"{
        "channels": [{
            "name": "SR",
            "samples": [
                { "name": "sig", "data": [5, 10], "modifiers": [{ "name": "mu", "type": "normfactor", "data": null }] },
                { "name": "bkg", "data": [50, 60], "modifiers": [{ "name": "sys", "type": "normsys", "data": { "hi": 1.1, "lo": 0.9 } }] }
            ]
        }],
        "observations": [{ "name": "SR", "data": [55, 70] }],
        "measurements": [{
            "name": "m",
            "config": {
                "poi": "mu",
                "parameters": [
                    { "name": "sys", "sigmas": [0.5] },
                    { "name": "mu", "sigmas": [0.2], "auxdata": [1.0] }
                ]
            }
        }],
        "version": "1.0.0"
    }"#;
    let (m_sig, warns_sig) = import_pyhf_json_with_warnings(ws_sigmas).expect("import ws_sigmas");
    let sys_idx = m_sig.index("sys").unwrap();
    let mu_idx = m_sig.index("mu").unwrap();
    assert_close(
        m_sig.gobs[sys_idx],
        0.0,
        1e-12,
        "normsys default auxdata center == 0.0",
    );
    assert!(
        !m_sig.constraints.iter().any(|c| c.index == mu_idx),
        "unconstrained normfactor 'mu' must NEVER receive a Gaussian constraint"
    );
    assert!(
        warns_sig
            .iter()
            .any(|w| w.contains("unconstrained") && w.contains("mu")),
        "expected warning for ignored sigmas/auxdata on normfactor 'mu': {warns_sig:?}"
    );
    let f_sig = fit(&m_sig, &[], None, &hep_combine::quiet).unwrap();
    assert!(f_sig.converged);
    assert_close(f_sig.point[sys_idx], 0.0, 1e-6, "sys MLE remains 0.0");
    assert_close(f_sig.point[mu_idx], 1.0, 1e-6, "mu MLE remains 1.0");

    // PHYS-10: pyhf export refuses Gaussian-constrained non-`lumi` `rateParam`
    let rp_card = "\
imax 1
jmax 1
kmax 2
bin ch1
observation 110
bin      ch1   ch1
process  sig   bkg
process  0     1
rate     10    100
lumi lnN 1.02 -
bkgnorm rateParam ch1 bkg 1.0
bkgnorm param 1.0 0.1
";
    let m_rp = model_from_card(rp_card);
    let err_rp =
        export_pyhf_json(&m_rp).expect_err("constrained non-lumi rateParam must be refused");
    assert!(
        err_rp.contains("bkgnorm") && err_rp.contains("normfactor"),
        "got: {err_rp}"
    );

    // PHYS-13: `import_pyhf_json_with_warnings` reports asymmetric normsys & staterror approximations
    let ws_asym_stat = r#"{
        "channels": [{
            "name": "SR",
            "samples": [
                { "name": "sig", "data": [5, 10], "modifiers": [
                    { "name": "mu", "type": "normfactor", "data": null },
                    { "name": "stat_sig", "type": "staterror", "data": [1, 2] }
                ]},
                { "name": "bkg", "data": [50, 60], "modifiers": [
                    { "name": "asym", "type": "normsys", "data": { "hi": 1.3, "lo": 0.95 } },
                    { "name": "stat_bkg", "type": "staterror", "data": [5, 6] }
                ]}
            ]
        }],
        "observations": [{ "name": "SR", "data": [55, 72] }],
        "measurements": [{ "name": "m", "config": { "poi": "mu", "parameters": [] } }],
        "version": "1.0.0"
    }"#;
    let (_m_as, warns_as) = import_pyhf_json_with_warnings(ws_asym_stat).unwrap();
    assert!(
        warns_as
            .iter()
            .any(|w| w.contains("asymmetric normsys") && w.contains("asym")),
        "expected asymmetric normsys import warning: {warns_as:?}"
    );
    assert!(
        warns_as
            .iter()
            .any(|w| w.contains("staterror") && w.contains("SR")),
        "expected staterror import warning: {warns_as:?}"
    );

    // PHYS-23: `pyhf_to_datacard` errors on workspaces with `staterror` or `histosys`
    let err_stat_dc =
        pyhf_to_datacard(ws_asym_stat).expect_err("pyhf_to_datacard must refuse staterror");
    assert!(err_stat_dc.contains("staterror"), "got: {err_stat_dc}");

    let ws_histosys = r#"{
        "channels": [{
            "name": "SR",
            "samples": [
                { "name": "sig", "data": [5, 10], "modifiers": [{ "name": "mu", "type": "normfactor", "data": null }] },
                { "name": "bkg", "data": [50, 60], "modifiers": [
                    { "name": "shape_s", "type": "histosys", "data": { "hi_data": [55, 55], "lo_data": [45, 65] } }
                ]}
            ]
        }],
        "observations": [{ "name": "SR", "data": [55, 70] }],
        "measurements": [{ "name": "m", "config": { "poi": "mu", "parameters": [] } }],
        "version": "1.0.0"
    }"#;
    let err_hs_dc =
        pyhf_to_datacard(ws_histosys).expect_err("pyhf_to_datacard must refuse histosys");
    assert!(err_hs_dc.contains("histosys"), "got: {err_hs_dc}");

    // PHYS-12: Patchset `metadata.digests.sha256` verification + explicit opt-out
    let bad_patchset = r#"{
        "metadata": {
            "digests": { "sha256": "0000000000000000000000000000000000000000000000000000000000000000" }
        },
        "patches": [{
            "metadata": { "name": "sig" },
            "patch": [{ "op": "replace", "path": "/channels/0/samples/0/data", "value": [6, 12] }]
        }]
    }"#;
    let err_dig1 = apply_pyhf_patch(ws_asym_stat, bad_patchset)
        .expect_err("mismatched sha256 digest must fail by default");
    assert!(err_dig1.contains("digest mismatch"), "got: {err_dig1}");
    let err_dig2 = apply_pyhf_patchset(ws_asym_stat, bad_patchset, "sig")
        .expect_err("mismatched sha256 digest in patchset must fail by default");
    assert!(err_dig2.contains("digest mismatch"), "got: {err_dig2}");

    // Explicit opt-out works
    let opt_out = apply_pyhf_patchset_with_options(ws_asym_stat, bad_patchset, "sig", false)
        .expect("verify_digest=false override succeeds");
    assert!(import_pyhf_json(&opt_out).is_ok());

    // Valid digest matches regardless of whitespace / key order!
    let valid_sha = pyhf_workspace_sha256(ws_asym_stat).unwrap();
    let good_patchset = bad_patchset.replace(
        "0000000000000000000000000000000000000000000000000000000000000000",
        &valid_sha,
    );
    let patched = apply_pyhf_patchset(ws_asym_stat, &good_patchset, "sig")
        .expect("matching canonical sha256 digest succeeds");
    let patched_single = apply_pyhf_patch_with_options(ws_asym_stat, &good_patchset, true).unwrap();
    assert_eq!(patched, patched_single);

    // PHYS-24: RFC 6901 rejects leading zeros (`00`, `01`) and `+0` in JSON pointer array indices
    for bad_path in [
        "/channels/00/samples/0/data",
        "/channels/+0/samples/0/data",
        "/channels/0/samples/01/data",
    ] {
        let patch = format!(r#"[{{"op":"replace","path":"{bad_path}","value":[1,2]}}]"#);
        assert!(
            apply_pyhf_patch(ws_asym_stat, &patch).is_err(),
            "non-RFC-6901 pointer '{bad_path}' must be rejected"
        );
    }
}

// ============================================================================
// PHYS-16, PHYS-17, PHYS-21: Simplified likelihood PSD projection, mu<=0 & toys
// ============================================================================

#[test]
fn phys16_slv2_psd_correlation_projection_and_error_message() {
    // 1. Construct a PSD covariance + representable skewness whose element-wise SLv2 rho transform
    //    produces a non-PSD correlation matrix (mimicking 40-bin 30-toy `quick_demo` repro).
    let card_path =
        std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("examples/quick_demo/card.txt");
    let (_, model) = hep_combine::load(card_path.to_str().unwrap(), "125", &hep_combine::quiet)
        .expect("load quick_demo");
    let sl = extract_simplified_likelihood_prefit(&model, 30, 42).expect("extract 30 toys");
    // Strict `to_slv2()` must fail with accurate "correlation matrix" wording (NOT "covariance")
    // when transformed rho is non-PSD (or if skewness/rho exceeds domain).
    if let Err(err) = sl.to_slv2() {
        if err.contains("positive semi-definite") {
            assert!(
                err.contains("correlation matrix"),
                "error must name correlation matrix, got: {err}"
            );
        }
    }
    // Under `--allow-clamp` (`to_slv2_clamped`), SLv2 MUST succeed, emit a warning, and fit cleanly!
    let (slv2, warns) = sl
        .to_slv2_clamped()
        .expect("to_slv2_clamped must project non-PSD transformed rho and succeed");
    assert!(
        !warns.is_empty(),
        "expected projection/clamping warning on 30-toy 40-bin SLv2"
    );
    let fit_res = slv2.fit(None).expect("fit projected SLv2");
    assert!(
        fit_res.converged,
        "projected SLv2 fit failed: {}",
        fit_res.message
    );
    let lim = slv2
        .limits(0.95, false, true)
        .expect("projected SLv2 limits");
    assert!(lim.observed.unwrap().is_finite() && lim.observed.unwrap() > 0.0);

    // 2. Also test a deterministic 3-bin matrix whose input covariance is PSD, skewness is within
    //    bounds, but transformed rho is strictly non-PSD!
    //    Choose small b_i (large c_i) with correlations near boundary.
    //    Direct check: verify strict `new` rejects with "correlation matrix" and `new_clamped` projects!
    let cov3 = DMatrix::from_row_slice(3, 3, &[1.0, 0.7, -0.7, 0.7, 1.0, 0.0, -0.7, 0.0, 1.0]);
    // Eigenvalues of cov3: 1 + sqrt(0.98) ≈ 1.99, 1.0, 1 - sqrt(0.98) ≈ 0.010 > 0 (strictly PD!)
    // With large positive skewness on bin 0 and 1, and negative on bin 2, elementwise rho_ij shifts
    // off the PD cone!
    let sl3 = SimplifiedLikelihood {
        bin_names: vec!["b0".into(), "b1".into(), "b2".into()],
        observed: vec![10.0, 10.0, 10.0],
        background: vec![10.0, 10.0, 10.0],
        covariance: cov3,
        third_moments: Some(vec![2.5, 2.5, -2.5]),
        signal_nominal: vec![2.0, 2.0, 2.0],
    };
    let err3 = Slv2Likelihood::new(&sl3).expect_err("strict SLv2 must reject non-PSD rho");
    assert!(
        err3.contains("correlation matrix") && err3.contains("positive semi-definite"),
        "expected correlation matrix PSD error, got: {err3}"
    );
    let (slv2_3, warns3) = Slv2Likelihood::new_clamped(&sl3)
        .expect("new_clamped must project non-PSD transformed correlation matrix");
    assert!(
        warns3
            .iter()
            .any(|w| w.contains("projected to nearest PSD correlation matrix")),
        "expected PSD projection warning, got: {warns3:?}"
    );
    // Projected rho must be PSD with unit diagonal
    let eig_proj = slv2_3.rho.clone().symmetric_eigen();
    let min_ev = eig_proj
        .eigenvalues
        .iter()
        .copied()
        .fold(f64::INFINITY, f64::min);
    assert!(min_ev >= -1e-10, "projected rho min eigenvalue = {min_ev}");
    for i in 0..3 {
        assert_close(
            slv2_3.rho[(i, i)],
            1.0,
            1e-12,
            "projected rho unit diagonal",
        );
    }
}

#[test]
fn phys17_simplified_mu_zero_boundary_converges_and_nonconverged_refuses_limits() {
    // Exact `repro/physics-interop/s_n0.json` (n = 0, b = 1, variance = 4)
    let s_n0 = r#"{"format": "cms-simplified-likelihood", "version": "SLv1", "bin_names": ["a", "b"], "observed": [0, 50], "background": [1.0, 50.0], "covariance": [[4.0, 0.0], [0.0, 25.0]], "signal_nominal": [2.0, 5.0]}"#;
    let sl = SimplifiedLikelihood::from_json(s_n0).unwrap();

    // 1. SLv1 fit AND limits MUST now converge cleanly on `s_n0.json`!
    let slv1 = Slv1Likelihood::new(&sl).unwrap();
    let f1 = slv1.fit(None).unwrap();
    assert!(
        f1.converged,
        "SLv1 fit on s_n0 must converge: {}",
        f1.message
    );
    assert_close(f1.point[2], 0.0, 1e-8, "s_n0 SLv1 r_hat == 0");
    assert_close(
        f1.point[0],
        -1.0,
        1e-6,
        "s_n0 SLv1 theta_0 pinned at -b_0 = -1.0",
    );
    let lim1 = slv1.limits(0.95, false, true).expect("s_n0 SLv1 limits");
    assert!(lim1.observed.unwrap().is_finite() && lim1.observed.unwrap() > 0.0);
    assert!(lim1.expected.iter().all(|v| v.is_finite() && *v > 0.0));

    // 2. SLv2 (symmetric, m3 = None) MUST match SLv1 on `s_n0.json`!
    let slv2 = Slv2Likelihood::new(&sl).unwrap();
    let f2 = slv2.fit(None).unwrap();
    assert!(
        f2.converged,
        "SLv2 fit on s_n0 must converge: {}",
        f2.message
    );
    let lim2 = slv2.limits(0.95, false, true).expect("s_n0 SLv2 limits");
    assert_close(
        lim2.observed.unwrap(),
        lim1.observed.unwrap(),
        1e-5,
        "s_n0 SLv2(m3=0) obs limit == SLv1",
    );

    // 3. Pathological non-converging SL (observed > 0 with fixed zero-variance negative background
    //    and zero signal so NLL is +inf everywhere) MUST refuse to emit limits!
    let impossible = SimplifiedLikelihood {
        bin_names: vec!["bad".into()],
        observed: vec![10.0],
        background: vec![-5.0],
        covariance: DMatrix::from_row_slice(1, 1, &[0.0]),
        third_moments: None,
        signal_nominal: vec![0.0],
    };
    let sl_bad = Slv1Likelihood::new(&impossible).unwrap();
    let f_bad = sl_bad.fit(None).unwrap();
    assert!(
        !f_bad.converged,
        "impossible SL must report converged=false"
    );
    assert!(
        sl_bad.limits(0.95, false, true).is_err(),
        "limits() must return Err when profile fit does not converge"
    );
}

#[test]
fn phys21_simplified_toy_rejection_sampling_matches_truncated_normal_moments() {
    // Single-bin background with a bounded Gaussian rateParam `a ~ N(1.0, 0.5)` truncated to `[0.5, 2.0]`!
    // Clamping to `[0.5, 2.0]` piles ~15.9% probability mass at 0.5 (shifting the mean DOWN and
    // distorting variance/skewness), whereas rejection sampling produces the EXACT truncated normal:
    //   alpha = (0.5 - 1.0)/0.5 = -1.0, beta = (2.0 - 1.0)/0.5 = +2.0
    //   phi(-1) = 0.24197072, phi(2) = 0.05399097, Z = Phi(2) - Phi(-1) = 0.97724987 - 0.15865525 = 0.81859461
    //   E[a | 0.5 <= a <= 2.0] = 1.0 + 0.5 * (phi(-1) - phi(2)) / Z = 1.114818...
    //   Clamped E[clamp(a, 0.5, 2.0)] = 1.0 + 0.5*(phi(-1)-phi(2)) - 0.5*Phi(-1) + 1.0*(1-Phi(2)) = 1.0374...
    let card = "\
imax 1
jmax 1
kmax *
bin b0
observation 110
bin b0 b0
process sig bkg
process 0 1
rate 10 100
a rateParam b0 bkg 1.0 [0.5,2.0]
a param 1.0 0.5 [0.5,2.0]
";
    let model = model_from_card(card);
    assert_eq!(model.bounds[model.index("a").unwrap()], (0.5, 2.0));
    let sl = extract_simplified_likelihood_prefit(&model, 20_000, 12345).unwrap();
    let mean_a = sl.background[0] / 100.0;
    // Exact truncated normal mean is ~1.1148 (vs ~1.0374 if clamped!)
    assert!(
        (mean_a - 1.1148).abs() < 0.015,
        "rejection-sampled truncated normal mean should be ~1.1148 (clamped would be ~1.0374), got {mean_a}"
    );
    // Determinism check
    let sl2 = extract_simplified_likelihood_prefit(&model, 20_000, 12345).unwrap();
    assert_eq!(
        sl, sl2,
        "rejection-sampled toy extraction must remain bit-deterministic"
    );
}
