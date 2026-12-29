//! Wave 6A (`v2.0.0-rc2`) pre-release hardening regression suite covering:
//! - REV-01: Default `text2workspace.py` unequal-bin active-bin padding & strict bin-edge checks
//! - REV-16: Binary `CMSHistSum` `std::vector<CMSHistFunc::VerticalSetting>` enum reading & NLL parity
//! - REV-17: `VerticalInterpPdf` `_quadraticAlgo` `-1` and `1` exact values, analytic gradients & validation
//! - REV-18: `CMSHistFunc` horizontal morphing (H-before-V order, Closest `<=` tie, Moment mode, analytic grad)
//! - REV-15: `HHModel` per-`(channel, final_state)` benchmark design matrices & fail-closed guards
//! - REV-28: `K1`/`K2` `do_hmm` auto-detect default, non-POI floating `kappa_mu`, & Combine boolean spellings
//! - REV-29: `STXSModels:stage0` Combine `StageZero(denominator="WW")` parity & `stage0PerProc` alias

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use hep_combine::datacard::parse;
use hep_combine::model::Model;
use hep_combine::parametric::{fit_parametric, ParametricChannel};
use hep_combine::pdfs::combinators::VerticalInterpPdf;
use hep_combine::pdfs::{Gaussian, ParamRef, Pdf};
use hep_combine::physics_model::{apply_physics_model, PhysicsModelSpec};
use hep_combine::workspace::compile::{compile_workspace, CompileOptions};
use hep_combine::workspace::graph::{
    RooDataHistDef, RooFuncDef, RooModelConfigDef, RooPdfDef, RooVarDef, RooWorkspaceGraph,
};
use hep_combine::workspace::read_rooworkspace;

fn fixture_path(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests")
        .join("fixtures")
        .join(name)
}

fn eval_point(
    model: &hep_combine::parametric::ParametricModel,
    overrides: &[(&str, f64)],
) -> Vec<f64> {
    let mut p = model.initial.clone();
    for &(name, val) in overrides {
        let idx = model
            .names
            .iter()
            .position(|n| n == name)
            .unwrap_or_else(|| panic!("parameter '{name}' not found in {:?}", model.names));
        p[idx] = val;
    }
    p
}

// ---------------------------------------------------------------------------
// REV-01: Default text2workspace.py unequal-bin active-bin padding
// ---------------------------------------------------------------------------

#[test]
fn rev01_t2w_unequal_bin_active_padding_bb_and_plain() {
    // 1. Default text2workspace.py with Barlow-Beeston autoMCStats (`ws_bb.root`):
    //    ch1 has 8 bins, ch2 has 5 active bins padded to 8 via FastTemplate::setActiveBins(5).
    //    Oracle values are exact live RooFit / Combine v10.3.1 ΔNLL(pt) - NLL(base).
    let ws_bb = read_rooworkspace(&fixture_path("ws_bb.root"), Some("w"))
        .expect("ws_bb.root should decode cleanly");
    let comp_bb = compile_workspace(&ws_bb, &CompileOptions::default())
        .expect("ws_bb.root should compile cleanly");
    let model_bb = &comp_bb.model;

    let base_bb = eval_point(model_bb, &[("r", 1.0)]);
    let nll0_bb = model_bb.nll(&base_bb);

    let bb_checks: &[(&[(&str, f64)], f64)] = &[
        (&[("r", 1.0), ("lumi", -0.49)], 0.4276837535073641),
        (
            &[
                ("r", 0.5741034626826773),
                ("lumi", -1.8144896415736311),
                ("xs", -0.3015674091796776),
                ("jes", 2.201197724521371),
                ("res", -2.437839577139734),
                ("tune", -2.438109521371272),
                ("prop_binch1_bin0", 0.03656965911885379),
                ("prop_binch1_bin1", 1.4415946047072694),
                ("prop_binch1_bin2", -0.9654684162741103),
                ("prop_binch1_bin3", 1.062090310499916),
                ("prop_binch1_bin4", 0.29256724525816447),
                ("prop_binch1_bin5", -0.5564168456188039),
                ("prop_binch1_bin6", -0.35883837824020537),
                ("prop_binch1_bin7", -1.3983602645157398),
                ("prop_binch2_bin0", -0.6488223864952837),
                ("prop_binch2_bin1", 1.4063560835517808),
                ("prop_binch2_bin2", 0.2078220879327195),
                ("prop_binch2_bin3", -0.7138998112618778),
                ("prop_binch2_bin4", 0.2257292511982283),
            ],
            24.854606064495048,
        ),
        (
            &[
                ("r", 0.23779583281550265),
                ("lumi", -0.17008176297483812),
                ("xs", -1.0158880184372383),
                ("jes", -2.3333935352816972),
                ("res", -0.5350995490799821),
                ("tune", -0.9225594563734267),
                ("prop_binch1_bin0", -0.10019067587386443),
                ("prop_binch1_bin1", 1.1931747003744317),
                ("prop_binch1_bin2", 1.4862108919731298),
                ("prop_binch1_bin3", 1.1827706720205482),
                ("prop_binch1_bin4", 0.11743078834702625),
                ("prop_binch1_bin5", -0.06571254836820861),
                ("prop_binch1_bin6", -0.8464485679792857),
                ("prop_binch1_bin7", -0.45525699117650476),
                ("prop_binch2_bin0", -0.6017092142784836),
                ("prop_binch2_bin1", -1.2801976269322797),
                ("prop_binch2_bin2", 0.026471878992096798),
                ("prop_binch2_bin3", -0.46166283671035035),
                ("prop_binch2_bin4", -0.23707633336609257),
            ],
            46.49313666088767,
        ),
        (
            &[
                ("r", 2.5270616875599625),
                ("lumi", 0.5485619429788651),
                ("xs", 2.3065246507746937),
                ("jes", -0.6541997150447998),
                ("res", 2.5048308321863186),
                ("tune", 0.38771575942776026),
                ("prop_binch1_bin0", 0.4748150320490603),
                ("prop_binch1_bin1", 0.10981133971661028),
                ("prop_binch1_bin2", -0.6718125520547782),
                ("prop_binch1_bin3", -0.7343595663516282),
                ("prop_binch1_bin4", -0.7131757877135106),
                ("prop_binch1_bin5", 0.7067382228701984),
                ("prop_binch1_bin6", -0.25226825688741483),
                ("prop_binch1_bin7", 1.3632318706736992),
                ("prop_binch2_bin0", 1.3969732636458336),
                ("prop_binch2_bin1", -0.49047695640758704),
                ("prop_binch2_bin2", -1.1506495562130725),
                ("prop_binch2_bin3", -0.8781458582370343),
                ("prop_binch2_bin4", 0.9320549858640308),
            ],
            42.45860636462546,
        ),
    ];

    for (i, &(overrides, want_dnll)) in bb_checks.iter().enumerate() {
        let p = eval_point(model_bb, overrides);
        let got_dnll = model_bb.nll(&p) - nll0_bb;
        assert!(
            (got_dnll - want_dnll).abs() <= 1e-9,
            "ws_bb pt#{i}: got ΔNLL={got_dnll:.12}, want={want_dnll:.12}, diff={:.3e}",
            (got_dnll - want_dnll).abs()
        );
    }

    // Verify inactive trailing bins (5, 6, 7) on ch2 evaluate to exact 0.0 (no 1e-9 floor).
    let ch2 = model_bb
        .channels
        .iter()
        .find(|c| c.name() == "ch2")
        .expect("ch2 channel must exist");
    match ch2 {
        ParametricChannel::Unbinned { components, .. } => {
            for comp in components {
                for &x in &[5.5, 6.5, 7.5] {
                    let v = comp.pdf.eval_unnorm(&[x], &base_bb);
                    assert_eq!(
                        v, 0.0,
                        "ch2 inactive bin x={x} on component '{}' must be exact 0.0, got {v}",
                        comp.name
                    );
                }
            }
        }
        other => panic!("expected ch2 to compile as Unbinned, got {other:?}"),
    }

    // Fit parity: must recover Combine's r_hat = 1.336601 (NOT the broken pre-fix 1.4987!).
    let fit_bb = fit_parametric(model_bb, &[], None, &|_| {}).expect("ws_bb fit should succeed");
    assert!(fit_bb.converged, "ws_bb fit should converge");
    let r_idx_bb = model_bb.names.iter().position(|n| n == "r").unwrap();
    let r_hat_bb = fit_bb.point[r_idx_bb];
    assert!(
        (r_hat_bb - 1.336601).abs() < 1e-5,
        "ws_bb r_hat={r_hat_bb:.6} expected 1.336601"
    );

    // 2. Default text2workspace.py without Barlow-Beeston (`ws_plain.root`, FastVerticalInterpHistPdf2):
    let ws_plain = read_rooworkspace(&fixture_path("ws_plain.root"), Some("w"))
        .expect("ws_plain.root should decode cleanly");
    let comp_plain = compile_workspace(&ws_plain, &CompileOptions::default())
        .expect("ws_plain.root should compile cleanly");
    let model_plain = &comp_plain.model;
    let base_plain = eval_point(model_plain, &[("r", 1.0)]);
    let nll0_plain = model_plain.nll(&base_plain);

    let plain_checks: &[(&[(&str, f64)], f64)] = &[
        (&[("r", 1.0), ("lumi", -0.49)], 0.42768375362248623),
        (
            &[
                ("r", 0.7798115456058288),
                ("lumi", -0.4757423929778395),
                ("xs", -0.21742731539872118),
                ("jes", 0.14506494145112336),
                ("res", 1.6278562995534327),
                ("tune", -2.353306553429772),
            ],
            5.652337308440292,
        ),
        (
            &[
                ("r", 1.904162413053426),
                ("lumi", -0.5455001276527676),
                ("xs", -1.0610846433142134),
                ("jes", -1.2550764311215474),
                ("res", -1.0790404762105283),
                ("tune", -1.1356549685404542),
            ],
            3.355456075099257,
        ),
        (
            &[
                ("r", 0.018349404498878896),
                ("lumi", -1.6272968326896402),
                ("xs", 2.1475767588072583),
                ("jes", 1.134284770991941),
                ("res", -0.8965492628692238),
                ("tune", 0.5941717685301411),
            ],
            14.58200402433976,
        ),
    ];

    for (i, &(overrides, want_dnll)) in plain_checks.iter().enumerate() {
        let p = eval_point(model_plain, overrides);
        let got_dnll = model_plain.nll(&p) - nll0_plain;
        assert!(
            (got_dnll - want_dnll).abs() <= 1e-9,
            "ws_plain pt#{i}: got ΔNLL={got_dnll:.12}, want={want_dnll:.12}, diff={:.3e}",
            (got_dnll - want_dnll).abs()
        );
    }

    let fit_plain =
        fit_parametric(model_plain, &[], None, &|_| {}).expect("ws_plain fit should succeed");
    assert!(fit_plain.converged, "ws_plain fit should converge");
    let r_idx_plain = model_plain.names.iter().position(|n| n == "r").unwrap();
    let r_hat_plain = fit_plain.point[r_idx_plain];
    assert!(
        (r_hat_plain - 1.339279).abs() < 1e-5,
        "ws_plain r_hat={r_hat_plain:.6} expected 1.339279"
    );
}

#[test]
fn rev01_mismatched_bin_edges_fail_closed() {
    let base_graph = || {
        let mut ws = RooWorkspaceGraph {
            name: "w".into(),
            title: String::new(),
            variables: BTreeMap::new(),
            categories: BTreeMap::new(),
            formulas: BTreeMap::new(),
            pdfs: BTreeMap::new(),
            functions: BTreeMap::new(),
            datasets: BTreeMap::new(),
            data_hists: BTreeMap::new(),
            model_configs: vec![RooModelConfigDef {
                name: "ModelConfig".into(),
                pdf: Some("model_s".into()),
                observables: vec!["x".into()],
                pois: vec!["r".into()],
                nuisances: Vec::new(),
                global_observables: Vec::new(),
            }],
            snapshots: BTreeMap::new(),
            snapshot_categories: BTreeMap::new(),
            named_sets: BTreeMap::new(),
            discrete_params: Vec::new(),
        };
        ws.variables.insert(
            "x".into(),
            RooVarDef {
                name: "x".into(),
                title: String::new(),
                value: 1.0,
                min: 0.0,
                max: 5.0,
                error: 0.0,
                constant: false,
                bins: None,
            },
        );
        ws.variables.insert(
            "r".into(),
            RooVarDef {
                name: "r".into(),
                title: String::new(),
                value: 1.0,
                min: 0.0,
                max: 10.0,
                error: 0.0,
                constant: false,
                bins: None,
            },
        );
        ws.data_hists.insert(
            "data_obs".into(),
            RooDataHistDef {
                name: "data_obs".into(),
                observables: vec!["x".into()],
                bin_edges: vec![vec![0.0, 1.0, 2.0, 3.0, 4.0, 5.0]],
                weights: vec![10.0, 12.0, 8.0, 6.0, 4.0],
                sumw2: vec![10.0, 12.0, 8.0, 6.0, 4.0],
                sum_entries: 40.0,
            },
        );
        ws
    };

    // Case 1: CMSHistFunc with 3 values vs 6 bin edges (5 bins)
    {
        let mut ws = base_graph();
        ws.functions.insert(
            "hf".into(),
            RooFuncDef::CmsHistFunc {
                x: "x".into(),
                bin_edges: vec![0.0, 1.0, 2.0, 3.0, 4.0, 5.0],
                bin_widths: vec![1.0, 1.0, 1.0],
                nominal: vec![1.0, 2.0, 3.0],
                bin_errors: Vec::new(),
                vmorphs: Vec::new(),
                vmorph_templates: Vec::new(),
                vtype: 0,
                vsmooth_par: 1.0,
                divide_by_width: false,
            },
        );
        ws.pdfs.insert(
            "model_s".into(),
            RooPdfDef::RealSumPdf {
                funcs: vec!["hf".into()],
                coeffs: vec!["r".into()],
                extended: true,
                do_floor: false,
            },
        );
        let err = compile_workspace(&ws, &CompileOptions::default())
            .expect_err("CMSHistFunc with mismatched bin_edges must error");
        assert!(
            err.to_string().contains("bin_edges") || err.to_string().contains("bins"),
            "unexpected error: {err}"
        );
    }

    // Case 2: RooParametricHist with 3 bin_vars vs 6 bin_edges
    {
        let mut ws = base_graph();
        for i in 0..3 {
            let name = format!("b{i}");
            ws.variables.insert(
                name.clone(),
                RooVarDef {
                    name,
                    title: String::new(),
                    value: 5.0,
                    min: 0.0,
                    max: 100.0,
                    error: 0.0,
                    constant: false,
                    bins: None,
                },
            );
        }
        ws.pdfs.insert(
            "model_s".into(),
            RooPdfDef::ParametricHist {
                x: "x".into(),
                pars: vec!["b0".into(), "b1".into(), "b2".into()],
                bin_edges: vec![0.0, 1.0, 2.0, 3.0, 4.0, 5.0],
                morph_coeffs: Vec::new(),
                smooth_region: 1.0,
                morph_diffs: Vec::new(),
                morph_sums: Vec::new(),
            },
        );
        let err = compile_workspace(&ws, &CompileOptions::default())
            .expect_err("RooParametricHist with mismatched bin_edges must error");
        assert!(
            err.to_string().contains("bin_edges") || err.to_string().contains("bins"),
            "unexpected error: {err}"
        );
    }

    // Case 3: CMSHistHorizontalMorph with 3-bin template vs 6 bin_edges
    {
        let mut ws = base_graph();
        ws.variables.insert(
            "MH".into(),
            RooVarDef {
                name: "MH".into(),
                title: String::new(),
                value: 125.0,
                min: 120.0,
                max: 130.0,
                error: 0.0,
                constant: false,
                bins: None,
            },
        );
        ws.functions.insert(
            "hm".into(),
            RooFuncDef::CmsHistHorizontalMorph {
                x: "x".into(),
                bin_edges: vec![0.0, 1.0, 2.0, 3.0, 4.0, 5.0],
                bin_widths: vec![1.0, 1.0, 1.0],
                bin_errors: Vec::new(),
                hmorph: "MH".into(),
                hpoints: vec![120.0, 130.0],
                templates: vec![vec![1.0, 2.0, 3.0], vec![2.0, 2.0, 2.0]],
                vmorphs: Vec::new(),
                vmorph_templates: Vec::new(),
                htype: 1,
                mtype: 0,
                vtype: 0,
                vsmooth_par: 1.0,
                divide_by_width: false,
            },
        );
        ws.pdfs.insert(
            "model_s".into(),
            RooPdfDef::RealSumPdf {
                funcs: vec!["hm".into()],
                coeffs: vec!["r".into()],
                extended: true,
                do_floor: false,
            },
        );
        let err = compile_workspace(&ws, &CompileOptions::default())
            .expect_err("CMSHistHorizontalMorph with mismatched bin_edges must error");
        assert!(
            err.to_string().contains("bin_edges") || err.to_string().contains("bins"),
            "unexpected error: {err}"
        );
    }

    // Case 4: CMSHistSum with 3-bin nominal vs 6 bin_edges
    {
        let mut ws = base_graph();
        ws.functions.insert(
            "hs".into(),
            RooFuncDef::CmsHistSum {
                x: "x".into(),
                bin_edges: vec![0.0, 1.0, 2.0, 3.0, 4.0, 5.0],
                bin_widths: vec![1.0, 1.0, 1.0],
                morphpars: Vec::new(),
                coeffpars: vec!["r".into()],
                binpars: Vec::new(),
                n_procs: 1,
                n_morphs: 0,
                storage: vec![vec![1.0, 2.0, 3.0]],
                process_fields: vec![0],
                vmorph_fields: Vec::new(),
                bin_errors: vec![vec![0.0; 3]],
                vtype: vec![0],
                vsmooth_par: vec![1.0],
                bintypes: Vec::new(),
            },
        );
        ws.pdfs.insert(
            "model_s".into(),
            RooPdfDef::RealSumPdf {
                funcs: vec!["hs".into()],
                coeffs: vec!["r".into()],
                extended: true,
                do_floor: false,
            },
        );
        let err = compile_workspace(&ws, &CompileOptions::default())
            .expect_err("CMSHistSum with mismatched bin_edges must error");
        assert!(
            err.to_string().contains("bin_edges") || err.to_string().contains("bins"),
            "unexpected error: {err}"
        );
    }
}

// ---------------------------------------------------------------------------
// REV-16: Binary CMSHistSum enum vector reading & full NLL parity
// ---------------------------------------------------------------------------

#[test]
fn rev16_binary_cmshistsum_enum_vector_and_nll_parity() {
    // 1. Unequal-bin CMSHistSum (`ws_bb_histsum.root`):
    let ws_u = read_rooworkspace(&fixture_path("ws_bb_histsum.root"), Some("w"))
        .expect("ws_bb_histsum.root must decode vector<CMSHistFunc::VerticalSetting>");

    let mut found_histsum = 0usize;
    for func in ws_u.functions.values() {
        if let RooFuncDef::CmsHistSum { vtype, n_procs, .. } = func {
            found_histsum += 1;
            assert_eq!(
                vtype.len(),
                *n_procs,
                "CMSHistSum vtype vector length must match n_procs"
            );
            assert!(
                !vtype.is_empty(),
                "CMSHistSum vtype enum vector must be non-empty"
            );
        }
    }
    assert!(
        found_histsum >= 2,
        "expected >= 2 CMSHistSum objects in ws_bb_histsum.root, found {found_histsum}"
    );

    let comp_u = compile_workspace(&ws_u, &CompileOptions::default())
        .expect("ws_bb_histsum.root should compile cleanly");
    let model_u = &comp_u.model;
    let base_u = eval_point(model_u, &[("r", 1.0)]);
    let nll0_u = model_u.nll(&base_u);

    let u_checks: &[(&[(&str, f64)], f64)] = &[
        (&[("r", 1.0), ("lumi", -0.49)], 0.4276837535073641),
        (
            &[
                ("r", 0.5897538578426397),
                ("lumi", -2.138447015830228),
                ("xs", 1.450000388103709),
                ("jes", 1.6020159130677354),
                ("res", -1.607026464957598),
                ("tune", -0.32453187673035844),
                ("prop_binch1_bin0", -1.3262971492653661),
                ("prop_binch1_bin1", -1.0029454915873692),
                ("prop_binch1_bin2", -0.9075858426728677),
                ("prop_binch1_bin3", 0.6216868828688513),
                ("prop_binch1_bin4", -0.057157568750338505),
                ("prop_binch1_bin5", 0.871121076008937),
                ("prop_binch1_bin6", 1.1651752443951748),
                ("prop_binch1_bin7", 0.6625620485471355),
                ("prop_binch2_bin0", -1.3519799485133759),
                ("prop_binch2_bin1", 0.2384547268067454),
                ("prop_binch2_bin2", -0.7156006924828632),
                ("prop_binch2_bin3", 1.244128862001424),
                ("prop_binch2_bin4", -0.7129537334160864),
            ],
            17.168979825293842,
        ),
        (
            &[
                ("r", 2.137346162940797),
                ("lumi", -0.7073465161830639),
                ("xs", 1.9382592052900152),
                ("jes", -1.9286736194109122),
                ("res", 0.8051084725335191),
                ("tune", -0.5656198895844256),
                ("prop_binch1_bin0", 1.3352294345487574),
                ("prop_binch1_bin1", 1.1345461408354098),
                ("prop_binch1_bin2", 0.4082381852840973),
                ("prop_binch1_bin3", -1.1286020742438596),
                ("prop_binch1_bin4", 0.725490956039601),
                ("prop_binch1_bin5", 0.779115155948118),
                ("prop_binch1_bin6", -0.3820061712123848),
                ("prop_binch1_bin7", -0.35870363577111597),
                ("prop_binch2_bin0", 0.9680874078310278),
                ("prop_binch2_bin1", -0.9511539203112681),
                ("prop_binch2_bin2", -0.2079008371335389),
                ("prop_binch2_bin3", -0.1737626068596403),
                ("prop_binch2_bin4", -1.4778307687541212),
            ],
            33.472779335190275,
        ),
        (
            &[
                ("r", 0.05184798542378444),
                ("lumi", -0.33141269587629285),
                ("xs", 0.49482051147294825),
                ("jes", 0.9683457776229041),
                ("res", 2.5540702898658494),
                ("tune", -2.1935056193670226),
                ("prop_binch1_bin0", -0.6079037181423653),
                ("prop_binch1_bin1", -0.1792466313494654),
                ("prop_binch1_bin2", 0.0030887145117310943),
                ("prop_binch1_bin3", 0.2709098605994844),
                ("prop_binch1_bin4", 1.0652651220608869),
                ("prop_binch1_bin5", 1.4638877691222487),
                ("prop_binch1_bin6", 0.5092622125952988),
                ("prop_binch1_bin7", 0.7956554237680424),
                ("prop_binch2_bin0", -1.2372244111202817),
                ("prop_binch2_bin1", -0.43368308101518327),
                ("prop_binch2_bin2", 0.045489669203458316),
                ("prop_binch2_bin3", 0.7476399149893238),
                ("prop_binch2_bin4", 0.7328585338392384),
            ],
            16.398414913381043,
        ),
    ];

    for (i, &(overrides, want_dnll)) in u_checks.iter().enumerate() {
        let p = eval_point(model_u, overrides);
        let got_dnll = model_u.nll(&p) - nll0_u;
        assert!(
            (got_dnll - want_dnll).abs() <= 1e-9,
            "ws_bb_histsum pt#{i}: got ΔNLL={got_dnll:.12}, want={want_dnll:.12}"
        );
    }

    let fit_u = fit_parametric(model_u, &[], None, &|_| {}).expect("ws_bb_histsum fit");
    assert!(fit_u.converged);
    let r_idx_u = model_u.names.iter().position(|n| n == "r").unwrap();
    assert!(
        (fit_u.point[r_idx_u] - 1.336601).abs() < 1e-5,
        "ws_bb_histsum r_hat={:.6} expected 1.336601 (matching ws_bb)",
        fit_u.point[r_idx_u]
    );

    // 2. Equal-bin CMSHistSum (`ws_eq_bb_histsum.root`):
    let ws_eq = read_rooworkspace(&fixture_path("ws_eq_bb_histsum.root"), Some("w"))
        .expect("ws_eq_bb_histsum.root must decode");
    let comp_eq = compile_workspace(&ws_eq, &CompileOptions::default())
        .expect("ws_eq_bb_histsum.root should compile");
    let model_eq = &comp_eq.model;
    let base_eq = eval_point(model_eq, &[("r", 1.0)]);
    let nll0_eq = model_eq.nll(&base_eq);

    let eq_checks: &[(&[(&str, f64)], f64)] = &[
        (&[("r", 1.0), ("lumi", -0.49)], 0.44615804810150284),
        (
            &[
                ("r", 0.7725548876460114),
                ("lumi", 0.4437288142367919),
                ("xs", 2.0591779996464665),
                ("jes", -0.4138704842157934),
                ("res", 0.6446105630244077),
                ("tune", 1.8356547143084225),
                ("prop_binch1_bin0", 0.4502152021027901),
                ("prop_binch1_bin1", -1.2986714620191688),
                ("prop_binch1_bin2", 0.488678581920587),
                ("prop_binch1_bin3", 0.43292985268335826),
                ("prop_binch1_bin4", 1.2714509621958676),
                ("prop_binch1_bin5", 0.06225886669914882),
                ("prop_binch1_bin6", -1.0461200268707094),
                ("prop_binch1_bin7", 0.6557992441667526),
                ("prop_binch2_bin0", -0.5899953046632159),
                ("prop_binch2_bin1", 1.3887302834865762),
                ("prop_binch2_bin2", 1.1277693040197465),
                ("prop_binch2_bin3", 1.0493040203488793),
                ("prop_binch2_bin4", -1.2880106284254638),
                ("prop_binch2_bin5", -1.4670045325515155),
                ("prop_binch2_bin6", -1.3539717248802883),
                ("prop_binch2_bin7", -0.06794452598045253),
            ],
            24.78423438907471,
        ),
    ];

    for (i, &(overrides, want_dnll)) in eq_checks.iter().enumerate() {
        let p = eval_point(model_eq, overrides);
        let got_dnll = model_eq.nll(&p) - nll0_eq;
        assert!(
            (got_dnll - want_dnll).abs() <= 1e-9,
            "ws_eq_bb_histsum pt#{i}: got ΔNLL={got_dnll:.12}, want={want_dnll:.12}"
        );
    }

    let fit_eq = fit_parametric(model_eq, &[], None, &|_| {}).expect("ws_eq_bb_histsum fit");
    assert!(fit_eq.converged);
    let r_idx_eq = model_eq.names.iter().position(|n| n == "r").unwrap();
    assert!(
        (fit_eq.point[r_idx_eq] - 1.307885).abs() < 1e-5,
        "ws_eq_bb_histsum r_hat={:.6} expected 1.307885",
        fit_eq.point[r_idx_eq]
    );
}

// ---------------------------------------------------------------------------
// REV-17: VerticalInterpPdf _quadraticAlgo -1 and 1 + validation + gradients
// ---------------------------------------------------------------------------

#[test]
fn rev17_vertical_interp_pdf_algo_1_and_minus_1_and_validation() {
    let domain = &[(0.0_f64, 10.0_f64)];
    let nom = Pdf::Gaussian(Gaussian {
        obs_idx: 0,
        mean: ParamRef::Const(5.0),
        sigma: ParamRef::Const(1.2),
    });
    let up = Pdf::Gaussian(Gaussian {
        obs_idx: 0,
        mean: ParamRef::Const(5.4),
        sigma: ParamRef::Const(1.25),
    });
    let dn = Pdf::Gaussian(Gaussian {
        obs_idx: 0,
        mean: ParamRef::Const(4.6),
        sigma: ParamRef::Const(1.15),
    });

    let make_vip = |algo: i32, region: f64| -> Pdf {
        let vip = VerticalInterpPdf {
            obs_idx: 0,
            nominal: Box::new(nom.clone()),
            morphs: vec![(ParamRef::Param(0), up.clone(), dn.clone())],
            quadratic_region: region,
            quadratic_algo: algo,
            pdf_floor: 1e-15,
        };
        vip.validate().expect("supported algo should validate");
        Pdf::VerticalInterp(vip)
    };

    // 1. Algo 1 (and 101 alias): Combine's quadratic-linear formula with nonzero shift at θ=0 when R>0:
    //    For |θ| < R: c_up = (R+θ)^2 / (4R), c_dn = (R-θ)^2 / (4R), c_cen = -c_up - c_dn
    //    For |θ| >= R: linear extrapolation using (fUp - f0)*θ (θ>0) or (fDn - f0)*(-θ) (θ<0).
    for &region in &[0.0_f64, 0.5, 1.0, 2.0] {
        let vip1 = make_vip(1, region);
        let vip101 = make_vip(101, region);
        for &theta in &[
            -2.5_f64, -1.001, -1.0, -0.999, -0.3, 0.0, 0.3, 0.999, 1.0, 1.001, 2.5,
        ] {
            for &x in &[2.5_f64, 5.0, 7.2] {
                let f0 = nom.eval_unnorm(&[x], &[theta]);
                let fu = up.eval_unnorm(&[x], &[theta]);
                let fd = dn.eval_unnorm(&[x], &[theta]);
                let delta = if region > 0.0 && theta.abs() < region {
                    let c_up = (region + theta).powi(2) / (4.0 * region);
                    let c_dn = (region - theta).powi(2) / (4.0 * region);
                    c_up * (fu - f0) + c_dn * (fd - f0)
                } else if theta >= 0.0 {
                    theta * (fu - f0)
                } else {
                    (-theta) * (fd - f0)
                };
                let want_unnorm = (f0 + delta).max(1e-15);
                let got_1 = vip1.eval_unnorm(&[x], &[theta]);
                let got_101 = vip101.eval_unnorm(&[x], &[theta]);
                assert!(
                    (got_1 - want_unnorm).abs() <= 1e-13,
                    "algo=1 R={region} th={theta} x={x}: got={got_1} want={want_unnorm}"
                );
                assert!(
                    (got_101 - got_1).abs() <= 1e-15,
                    "algo=101 must match algo=1"
                );
            }
        }
    }

    // Check nonzero shift at θ = 0 for algo = 1 when R = 1.0:
    // f(0) = f0 + 0.25*(fUp + fDn - 2*f0) = 0.5*f0 + 0.25*fUp + 0.25*fDn != f0.
    {
        let vip1 = make_vip(1, 1.0);
        let f0 = nom.eval_unnorm(&[5.0], &[0.0]);
        let g0 = vip1.eval_unnorm(&[5.0], &[0.0]);
        assert!(
            (g0 - f0).abs() > 1e-3,
            "algo=1 at θ=0 with R=1 must exhibit Combine's quadratic shift away from f0"
        );
    }

    // 2. Algo -1 (multiplicative shapeN, no smoothing region):
    //    f0 * (fUp/f0)^θ for θ > 0,  f0 * (f0/fDn)^|θ| for θ < 0.
    for &region in &[0.0_f64, 1.0, 2.0] {
        let vip_m1 = make_vip(-1, region);
        for &theta in &[-2.5_f64, -0.7, -0.05, 0.0, 0.05, 0.7, 2.5] {
            for &x in &[3.0_f64, 5.0, 6.8] {
                let f0 = nom.eval_unnorm(&[x], &[theta]);
                let fu = up.eval_unnorm(&[x], &[theta]);
                let fd = dn.eval_unnorm(&[x], &[theta]);
                let want_unnorm = if theta > 0.0 {
                    f0 * (fu / f0).powf(theta)
                } else if theta < 0.0 {
                    f0 * (f0 / fd).powf(-theta)
                } else {
                    f0
                };
                let got = vip_m1.eval_unnorm(&[x], &[theta]);
                assert!(
                    (got - want_unnorm).abs() / want_unnorm.abs().max(1e-12) <= 1e-13,
                    "algo=-1 R={region} th={theta} x={x}: got={got} want={want_unnorm}"
                );
            }
        }
    }

    // 3. Analytic gradient vs central finite differences for algo = 1 and algo = -1
    //    - Unnormalized gradient across both interior (|θ| < R) and exterior (|θ| > R) regimes
    //    - Normalized gradient across both interior and exterior regimes where f(x) > 0 on [0, 10]
    let eps = 1e-6;
    for &(algo, region, thetas) in &[
        (1, 0.5_f64, &[-0.8_f64, -0.25, 0.0, 0.25, 0.8][..]),
        (-1, 1.0_f64, &[-1.3_f64, -0.4, 0.4, 1.3][..]),
    ] {
        let vip = make_vip(algo, region);
        for &th in thetas {
            for &x in &[3.5_f64, 5.2, 6.7] {
                let mut g_unnorm = [0.0_f64];
                let v_u = vip.eval_unnorm_and_grad(&[x], &[th], &mut g_unnorm);
                let fd_u = (vip.eval_unnorm(&[x], &[th + eps])
                    - vip.eval_unnorm(&[x], &[th - eps]))
                    / (2.0 * eps);
                let rel_u =
                    (g_unnorm[0] - fd_u).abs() / g_unnorm[0].abs().max(fd_u.abs()).max(1e-8);
                assert!(
                    rel_u < 1e-7 && v_u.is_finite(),
                    "algo={algo} unnorm th={th} x={x}: analytic={} vs fd={} (rel={rel_u:.3e})",
                    g_unnorm[0],
                    fd_u
                );

                let mut grad = [0.0_f64];
                let val = vip
                    .eval_norm_and_grad(&[x], domain, &[th], &mut grad)
                    .unwrap();
                let vp = vip.eval_norm(&[x], domain, &[th + eps]).unwrap();
                let vm = vip.eval_norm(&[x], domain, &[th - eps]).unwrap();
                let fd = (vp - vm) / (2.0 * eps);
                let scale = grad[0].abs().max(fd.abs()).max(1e-8);
                let rel = (grad[0] - fd).abs() / scale;
                assert!(
                    rel < 1e-6 && val.is_finite(),
                    "algo={algo} norm th={th} x={x}: analytic grad={} vs fd={} (rel={rel:.3e})",
                    grad[0],
                    fd
                );
            }
        }
    }

    // 4. Reject unknown quadratic_algo values cleanly
    for &bad_algo in &[-2, 3, 7, 99, 200] {
        let bad = VerticalInterpPdf {
            obs_idx: 0,
            nominal: Box::new(nom.clone()),
            morphs: vec![(ParamRef::Param(0), up.clone(), dn.clone())],
            quadratic_region: 1.0,
            quadratic_algo: bad_algo,
            pdf_floor: 1e-15,
        };
        assert!(
            bad.validate().is_err(),
            "unsupported quadratic_algo={bad_algo} must fail validation"
        );
    }
}

// ---------------------------------------------------------------------------
// REV-18: CMSHistFunc horizontal morphing (H-before-V, Closest tie, Moment, grad)
// ---------------------------------------------------------------------------

#[test]
fn rev18_cmshistfunc_horizontal_morphing_order_tie_moment_and_grad() {
    let ws = read_rooworkspace(&fixture_path("hmorph_ws.root"), Some("w"))
        .expect("hmorph_ws.root should decode cleanly");

    // Exact live Combine v10.3.1 ΔNLL(MH, θ) - NLL(125, 0) for all 8 models
    // (uniform & non-uniform bins × Closest+Quad, Integral+Quad, Integral+LogQuad, Moment+Quad).
    type HmorphOracleCase<'a> = (&'a str, &'a str, &'a [(f64, f64, f64)]);
    let oracle_cases: &[HmorphOracleCase<'_>] = &[
        (
            "rsp_uni_closest_quad",
            "data_uni",
            &[
                (122.5, 0.0, 0.0), // Exact midpoint tie -> snaps to upper grid point 125!
                (127.3, 0.0, 0.0),
                (116.0, 0.0, 48.03278846408011),
                (134.0, 0.0, 168.90697734380768),
                (122.5, 0.5, 7.066416555608669),
                (122.5, -0.5, -5.854852447279228),
                (122.5, 2.0, 32.60932357233463),
                (127.3, 0.5, 7.066416555608669),
                (127.3, 2.0, 32.60932357233463),
            ],
        ),
        (
            "rsp_uni_integral_quad",
            "data_uni",
            &[
                (122.5, 0.0, -15.214816159791496),
                (127.3, 0.0, 60.49502785998686),
                (116.0, 0.0, 48.03278846408011),
                (134.0, 0.0, 168.90697734380768),
                (122.5, 0.5, -17.360312842818644),
                (122.5, -0.5, -10.3025427924658),
                (122.5, 2.0, -12.386680399512471),
                (127.3, 0.5, 68.90458354386095),
                (127.3, 2.0, 95.58792728297885),
            ],
        ),
        (
            "rsp_uni_integral_log",
            "data_uni",
            &[
                (122.5, 0.0, -15.21481615979144),
                (127.3, 0.0, 60.49502785998686),
                (116.0, 0.0, 48.03278846408017),
                (134.0, 0.0, 168.90697734380768),
                (122.5, 0.5, -17.209735234806317),
                (122.5, -0.5, -10.187971880227053),
                (122.5, 2.0, -9.043720562375569),
                (127.3, 0.5, 67.67202345544342),
                (127.3, 2.0, 96.43055392833327),
            ],
        ),
        (
            "rsp_uni_moment_quad",
            "data_uni",
            &[
                (122.5, 0.0, -15.710650919691659),
                (127.3, 0.0, 60.04087366148434),
                (116.0, 0.0, 48.03278846408011),
                (134.0, 0.0, 168.90697734380768),
                (122.5, 0.5, -17.804246871126338),
                (122.5, -0.5, -10.805437099301514),
                (122.5, 2.0, -12.869698281345393),
                (127.3, 0.5, 68.58873189055697),
                (127.3, 2.0, 95.38366270575278),
            ],
        ),
        (
            "rsp_nu_closest_quad",
            "data_nu",
            &[
                (122.5, 0.0, 0.0),
                (127.3, 0.0, 0.0),
                (116.0, 0.0, 47.87687956753689),
                (134.0, 0.0, 162.30161070430972),
                (122.5, 0.5, 6.628265500371413),
                (122.5, -0.5, -5.474104287991025),
                (122.5, 2.0, 30.991559347206362),
                (127.3, 0.5, 6.628265500371413),
                (127.3, 2.0, 30.991559347206362),
            ],
        ),
        (
            "rsp_nu_integral_quad",
            "data_nu",
            &[
                (122.5, 0.0, -13.654562841121049),
                (127.3, 0.0, 51.06574524637938),
                (116.0, 0.0, 47.87687956753689),
                (134.0, 0.0, 162.30161070430972),
                (122.5, 0.5, -14.947476806544415),
                (122.5, -0.5, -9.814322326572778),
                (122.5, 2.0, -10.283098391914308),
                (127.3, 0.5, 59.09887201366092),
                (127.3, 2.0, 84.36655936824764),
            ],
        ),
        (
            "rsp_nu_integral_log",
            "data_nu",
            &[
                (122.5, 0.0, -13.654562841121106),
                (127.3, 0.0, 51.06574524637938),
                (116.0, 0.0, 47.87687956753689),
                (134.0, 0.0, 162.30161070430972),
                (122.5, 0.5, -14.832599140605794),
                (122.5, -0.5, -9.9775382016077),
                (122.5, 2.0, -8.601897759247976),
                (127.3, 0.5, 58.36858475820469),
                (127.3, 2.0, 83.86880456239396),
            ],
        ),
        (
            "rsp_nu_moment_quad",
            "data_nu",
            &[
                (122.5, 0.0, -13.874175141886411),
                (127.3, 0.0, 51.28656753792188),
                (116.0, 0.0, 47.87687956753689),
                (134.0, 0.0, 162.30161070430972),
                (122.5, 0.5, -15.273296098132988),
                (122.5, -0.5, -9.979073753682314),
                (122.5, 2.0, -10.794597596694672),
                (127.3, 0.5, 59.238471030388496),
                (127.3, 2.0, 84.05091504422103),
            ],
        ),
    ];

    for &(pdf_name, data_name, points) in oracle_cases {
        let opts = CompileOptions {
            pdf_name: Some(pdf_name.to_string()),
            data_name: Some(data_name.to_string()),
            ..CompileOptions::default()
        };
        let compiled = compile_workspace(&ws, &opts)
            .unwrap_or_else(|e| panic!("{pdf_name} compile failed: {e}"));
        let model = &compiled.model;
        let base = eval_point(model, &[("MH", 125.0), ("theta", 0.0)]);
        let nll0 = model.nll(&base);

        for &(mh, theta, want_dnll) in points {
            let p = eval_point(model, &[("MH", mh), ("theta", theta)]);
            let got = model.nll(&p) - nll0;
            assert!(
                (got - want_dnll).abs() <= 1e-9,
                "{pdf_name} (MH={mh}, θ={theta}): got ΔNLL={got:.12}, want={want_dnll:.12}, diff={:.3e}",
                (got - want_dnll).abs()
            );
        }
    }

    // Analytic gradient audit for off-grid horizontal + vertical morphing on non-uniform bins
    let eps = 1e-6;
    for &pdf_name in &[
        "rsp_nu_integral_quad",
        "rsp_nu_integral_log",
        "rsp_nu_moment_quad",
    ] {
        let opts = CompileOptions {
            pdf_name: Some(pdf_name.to_string()),
            data_name: Some("data_nu".to_string()),
            ..CompileOptions::default()
        };
        let model = compile_workspace(&ws, &opts).unwrap().model;
        let p = eval_point(&model, &[("MH", 122.5), ("theta", 0.4)]);
        let (val, grad) = model.nll_and_grad(&p);
        assert!(val.is_finite());
        for &pname in &["MH", "theta"] {
            let idx = model.names.iter().position(|n| n == pname).unwrap();
            let mut pp = p.clone();
            let mut pm = p.clone();
            pp[idx] += eps;
            pm[idx] -= eps;
            let fd = (model.nll(&pp) - model.nll(&pm)) / (2.0 * eps);
            let scale = grad[idx].abs().max(fd.abs()).max(1e-8);
            let rel = (grad[idx] - fd).abs() / scale;
            assert!(
                rel < 1e-5,
                "{pdf_name} grad[{pname}]: analytic={} vs fd={} (rel={rel:.3e})",
                grad[idx],
                fd
            );
        }
    }
}

// ---------------------------------------------------------------------------
// REV-15: HHModel heterogeneous channels & per-(channel, final_state) bases
// ---------------------------------------------------------------------------

fn hh_card(bins: &[(&str, Vec<(&str, f64)>)]) -> String {
    let mut ids: Vec<&str> = Vec::new();
    for (_, ps) in bins {
        for (p, _) in ps {
            if !ids.contains(p) {
                ids.push(p);
            }
        }
    }
    let mut b = String::new();
    let mut p = String::new();
    let mut i = String::new();
    let mut r = String::new();
    let mut l = String::new();
    for (bn, ps) in bins {
        for (pn, rate) in ps {
            b += &format!(" {bn}");
            p += &format!(" {pn}");
            i += &format!(" {}", -(ids.iter().position(|x| x == pn).unwrap() as i64));
            r += &format!(" {rate}");
            l += " 1.02";
        }
        b += &format!(" {bn}");
        p += " bkg";
        i += " 1";
        r += " 50";
        l += " 1.02";
    }
    let names: Vec<&str> = bins.iter().map(|x| x.0).collect();
    format!(
        "imax *\njmax *\nkmax *\n---\nbin {}\nobservation {}\n---\nbin{b}\nprocess{p}\nprocess{i}\nrate{r}\n---\nlumi lnN{l}\n",
        names.join(" "),
        names.iter().map(|_| "60").collect::<Vec<_>>().join(" ")
    )
}

#[test]
fn rev15_hhmodel_per_channel_final_state_bases_and_fail_closed() {
    // 1. Heterogeneous ggF channels: chA has 3 samples, chB has 4 samples (adds kl=0).
    let sig = |kl: f64| 70.0 - 50.0 * kl + 11.0 * kl * kl;
    let a = vec![
        ("ggHH_kl_1_kt_1", sig(1.0)),
        ("ggHH_kl_2p45_kt_1", sig(2.45)),
        ("ggHH_kl_5_kt_1", sig(5.0)),
    ];
    let mut b = a.clone();
    b.push(("ggHH_kl_0_kt_1", sig(0.0)));
    let text = hh_card(&[("chA", a.clone()), ("chB", b)]);
    let card = parse("hh_het.txt", &text).unwrap();
    let mut m = Model::new(&card, None).unwrap();
    apply_physics_model(&mut m, &PhysicsModelSpec::new("HHModel", vec![])).unwrap();
    let kl_idx = m.names.iter().position(|n| n == "kl").unwrap();

    for &(kl, expected) in &[
        (1.0, 31.0),
        (0.0, 70.0),
        (2.45, 13.5275),
        (5.0, 95.0),
        (-3.0, 319.0),
        (8.0, 374.0),
    ] {
        let mut p = m.initial.clone();
        p[kl_idx] = kl;
        let y = m.cell_yields(&p);
        let mut tot: BTreeMap<&str, f64> = BTreeMap::new();
        for (i, (ch, pr)) in m.cells.iter().enumerate() {
            if pr != "bkg" {
                *tot.entry(ch.as_str()).or_insert(0.0) += y[i];
            }
        }
        assert!(
            (tot["chA"] - expected).abs() < 1e-10,
            "chA mismatch at kl={kl}: got={}, expected={expected}",
            tot["chA"]
        );
        assert!(
            (tot["chB"] - expected).abs() < 1e-10,
            "chB mismatch at kl={kl}: got={}, expected={expected}",
            tot["chB"]
        );
    }

    // 2. Heterogeneous VBF channels: chA has 6 samples, chB has 7 samples.
    let vbf_sig = |cv: f64, c2v: f64, kl: f64| {
        2.0 * cv.powi(4) + 3.0 * c2v * c2v + 1.5 * cv * cv * kl * kl - 1.2 * cv * cv * c2v
            + 0.8 * cv.powi(3) * kl
            - 0.5 * cv * c2v * kl
    };
    let vbf_a = vec![
        ("qqHH_CV_1_C2V_1_kl_1", vbf_sig(1.0, 1.0, 1.0)),
        ("qqHH_CV_1_C2V_1_kl_0", vbf_sig(1.0, 1.0, 0.0)),
        ("qqHH_CV_1_C2V_1_kl_2", vbf_sig(1.0, 1.0, 2.0)),
        ("qqHH_CV_1_C2V_2_kl_1", vbf_sig(1.0, 2.0, 1.0)),
        ("qqHH_CV_1p5_C2V_1_kl_1", vbf_sig(1.5, 1.0, 1.0)),
        ("qqHH_CV_0p5_C2V_1_kl_1", vbf_sig(0.5, 1.0, 1.0)),
    ];
    let mut vbf_b = vbf_a.clone();
    vbf_b.push(("qqHH_CV_1_C2V_0_kl_1", vbf_sig(1.0, 0.0, 1.0)));
    let vbf_card = parse("hh_vbf.txt", &hh_card(&[("chA", vbf_a), ("chB", vbf_b)])).unwrap();
    let mut mv = Model::new(&vbf_card, None).unwrap();
    apply_physics_model(&mut mv, &PhysicsModelSpec::new("HHModel", vec![])).unwrap();
    let cv_idx = mv.names.iter().position(|n| n == "CV").unwrap();
    let c2v_idx = mv.names.iter().position(|n| n == "C2V").unwrap();
    let vkl_idx = mv.names.iter().position(|n| n == "kl").unwrap();
    for &(cv, c2v, kl) in &[(1.0, 1.0, 1.0), (0.7, -2.0, 4.5), (-1.1, 3.0, -6.0)] {
        let mut p = mv.initial.clone();
        p[cv_idx] = cv;
        p[c2v_idx] = c2v;
        p[vkl_idx] = kl;
        let y = mv.cell_yields(&p);
        let ya: f64 = mv
            .cells
            .iter()
            .enumerate()
            .filter(|(_, c)| c.0 == "chA" && c.1 != "bkg")
            .map(|(i, _)| y[i])
            .sum();
        let yb: f64 = mv
            .cells
            .iter()
            .enumerate()
            .filter(|(_, c)| c.0 == "chB" && c.1 != "bkg")
            .map(|(i, _)| y[i])
            .sum();
        let want = vbf_sig(cv, c2v, kl);
        assert!((ya - want).abs() < 1e-10, "VBF chA: {ya} vs {want}");
        assert!((yb - want).abs() < 1e-10, "VBF chB: {yb} vs {want}");
    }

    // 3. Single channel carrying two distinct final states (_hbbhgg with 3 samples, _hbbhtt with 4):
    let sig_tt = |kl: f64| 40.0 - 25.0 * kl + 6.0 * kl * kl;
    let mixed_fs = vec![
        ("ggHH_kl_1_kt_1_hbbhgg", sig(1.0)),
        ("ggHH_kl_2p45_kt_1_hbbhgg", sig(2.45)),
        ("ggHH_kl_5_kt_1_hbbhgg", sig(5.0)),
        ("ggHH_kl_1_kt_1_hbbhtt", sig_tt(1.0)),
        ("ggHH_kl_2p45_kt_1_hbbhtt", sig_tt(2.45)),
        ("ggHH_kl_5_kt_1_hbbhtt", sig_tt(5.0)),
        ("ggHH_kl_0_kt_1_hbbhtt", sig_tt(0.0)),
    ];
    let fs_card = parse("hh_fs.txt", &hh_card(&[("ch1", mixed_fs)])).unwrap();
    let mut mfs = Model::new(&fs_card, None).unwrap();
    apply_physics_model(&mut mfs, &PhysicsModelSpec::new("HHModel", vec![])).unwrap();
    let kl_fs = mfs.names.iter().position(|n| n == "kl").unwrap();
    let mut p = mfs.initial.clone();
    p[kl_fs] = -3.0;
    let y = mfs.cell_yields(&p);
    let y_gg: f64 = mfs
        .cells
        .iter()
        .enumerate()
        .filter(|(_, c)| c.1.ends_with("_hbbhgg"))
        .map(|(i, _)| y[i])
        .sum();
    let y_tt: f64 = mfs
        .cells
        .iter()
        .enumerate()
        .filter(|(_, c)| c.1.ends_with("_hbbhtt"))
        .map(|(i, _)| y[i])
        .sum();
    assert!((y_gg - sig(-3.0)).abs() < 1e-10);
    assert!((y_tt - sig_tt(-3.0)).abs() < 1e-10);

    // 4. Fail-closed: SM-only channel next to full channel must error cleanly.
    let sm_text = hh_card(&[
        ("chA", vec![("ggHH_kl_1_kt_1", sig(1.0))]),
        ("chB", a.clone()),
    ]);
    let sm_card = parse("hh_sm.txt", &sm_text).unwrap();
    let mut m_sm = Model::new(&sm_card, None).unwrap();
    let err = apply_physics_model(&mut m_sm, &PhysicsModelSpec::new("HHModel", vec![]))
        .expect_err("SM-only channel next to full channel must fail closed");
    assert!(
        err.contains("chA") && err.contains("3"),
        "unexpected error message: {err}"
    );

    // 5. Fail-closed: mixing sample benchmarks and diagram templates in the same group.
    let mix_text = hh_card(&[(
        "chA",
        vec![
            ("ggHH_kl_1_kt_1", 1.0),
            ("ggHH_kl_2p45_kt_1", 1.0),
            ("ggHH_kl_5_kt_1", 1.0),
            ("ggHH_box", 1.0),
        ],
    )]);
    let mix_card = parse("hh_mix.txt", &mix_text).unwrap();
    let mut m_mix = Model::new(&mix_card, None).unwrap();
    let err_mix = apply_physics_model(&mut m_mix, &PhysicsModelSpec::new("HHModel", vec![]))
        .expect_err("mixing benchmark samples and diagram templates must fail closed");
    assert!(
        err_mix.contains("cannot mix"),
        "unexpected error message: {err_mix}"
    );
}

// ---------------------------------------------------------------------------
// REV-28: K1/K2 do_hmm auto-detect default, non-POI kappa_mu, boolean spellings
// ---------------------------------------------------------------------------

#[test]
fn rev28_kappas_do_hmm_default_and_boolean_spellings() {
    let card_hmm = "\
imax 4
jmax *
kmax 0
---
bin      cat_hgg_13TeV cat_hmm_13TeV cat_htt_14TeV cat_hww_7TeV
observation 10 10 10 10
---
bin      cat_hgg_13TeV cat_hmm_13TeV cat_hmm_13TeV cat_htt_14TeV cat_hww_7TeV cat_hgg_13TeV cat_hmm_13TeV cat_htt_14TeV cat_hww_7TeV
process  ggH_hgg       ggH_hmm       ttH_hmm       ggH_htt       qqH_hww      bkg           bkg           bkg           bkg
process  0             -1            -2            -3            -4           1             1             1             1
rate     1.0           1.0           1.0           1.0           1.0          10.0          10.0          10.0          10.0
";
    let parsed = parse("k1_hmm.txt", card_hmm).unwrap();

    // 1. Default K1 (no dohmm flag) on an hmm card: auto-enables kappa_mu, floating in [0, 5], NOT in POIs.
    let mut m_k1 = Model::new(&parsed, None).unwrap();
    let sum_k1 = apply_physics_model(
        &mut m_k1,
        &PhysicsModelSpec::new(
            "HiggsAnalysis.CombinedLimit.LHCHCGModels:K1",
            vec!["BRU=0".into()],
        )
        .with_mass(125.0),
    )
    .expect("K1 default should succeed");
    assert_eq!(
        sum_k1.pois,
        vec!["kappa_W", "kappa_Z", "kappa_tau", "kappa_t", "kappa_b"]
    );
    let kmu_idx = m_k1
        .names
        .iter()
        .position(|n| n == "kappa_mu")
        .expect("kappa_mu must be created when card has hmm signal");
    assert!(!m_k1.constant.contains(&kmu_idx), "kappa_mu must float");
    assert_eq!(m_k1.bounds[kmu_idx], (0.0, 5.0));

    // Exact live Combine v10.3.1 scale factors at pt[3] of K1_m125p0_bru0:
    let mut p = m_k1.initial.clone();
    for &(name, val) in &[
        ("kappa_W", 1.7),
        ("kappa_Z", 0.2),
        ("kappa_t", 3.0),
        ("kappa_b", 0.1),
        ("kappa_tau", 2.5),
        ("kappa_mu", 0.1),
    ] {
        let idx = m_k1.names.iter().position(|n| n == name).unwrap();
        p[idx] = val;
    }
    let y = m_k1.cell_yields(&p);
    let scale_of = |ch: &str, pr: &str| -> f64 {
        let idx = m_k1
            .cells
            .iter()
            .position(|(c, p)| c == ch && p == pr)
            .unwrap();
        y[idx] / m_k1.rate[idx]
    };
    for &(ch, pr, want) in &[
        ("cat_hmm_13TeV", "ttH_hmm", 0.0428402245330193),
        ("cat_hmm_13TeV", "ggH_hmm", 0.044312592618968895),
        ("cat_htt_14TeV", "ggH_htt", 27.66947273055953),
        ("cat_hgg_13TeV", "ggH_hgg", 8.075571316651029),
    ] {
        let got = scale_of(ch, pr);
        let rel = (got - want).abs() / want.abs();
        assert!(
            rel < 1e-9,
            "K1 default {ch}|{pr}: got={got:.12}, want={want:.12}, rel={rel:.3e}"
        );
    }

    // 2. Default K2 also auto-enables floating non-POI kappa_mu.
    let mut m_k2 = Model::new(&parsed, None).unwrap();
    let sum_k2 = apply_physics_model(
        &mut m_k2,
        &PhysicsModelSpec::new(
            "HiggsAnalysis.CombinedLimit.LHCHCGModels:K2",
            vec!["BRU=0".into()],
        )
        .with_mass(125.0),
    )
    .expect("K2 default should succeed");
    assert_eq!(
        sum_k2.pois,
        vec![
            "kappa_W",
            "kappa_Z",
            "kappa_tau",
            "kappa_t",
            "kappa_b",
            "kappa_g",
            "kappa_gam"
        ]
    );
    assert!(m_k2.names.iter().any(|n| n == "kappa_mu"));

    // 3. Explicit Combine boolean spellings for dohmm= (true/True/yes/Yes/1 vs false/False/no/No/0)
    for &truthy in &[
        "dohmm=1",
        "dohmm=true",
        "dohmm=True",
        "dohmm=yes",
        "dohmm=Yes",
    ] {
        let mut m = Model::new(&parsed, None).unwrap();
        apply_physics_model(
            &mut m,
            &PhysicsModelSpec::new(
                "HiggsAnalysis.CombinedLimit.LHCHCGModels:K1",
                vec!["BRU=0".into(), truthy.into()],
            )
            .with_mass(125.0),
        )
        .unwrap_or_else(|e| panic!("'{truthy}' should be accepted: {e}"));
        assert!(m.names.iter().any(|n| n == "kappa_mu"));
    }
    for &falsy in &[
        "dohmm=0",
        "dohmm=false",
        "dohmm=False",
        "dohmm=no",
        "dohmm=No",
    ] {
        let mut m = Model::new(&parsed, None).unwrap();
        apply_physics_model(
            &mut m,
            &PhysicsModelSpec::new(
                "HiggsAnalysis.CombinedLimit.LHCHCGModels:K1",
                vec!["BRU=0".into(), falsy.into()],
            )
            .with_mass(125.0),
        )
        .unwrap_or_else(|e| panic!("'{falsy}' should be accepted: {e}"));
        assert!(
            !m.names.iter().any(|n| n == "kappa_mu"),
            "'{falsy}' should disable kappa_mu"
        );
        // Verify ttH_hmm scales with kappa_tau^2 matching Combine's K1_m125_dohmm0 (26.757847529596372)
        let mut pf = m.initial.clone();
        for &(name, val) in &[
            ("kappa_W", 1.7),
            ("kappa_Z", 0.2),
            ("kappa_t", 3.0),
            ("kappa_b", 0.1),
            ("kappa_tau", 2.5),
        ] {
            let idx = m.names.iter().position(|n| n == name).unwrap();
            pf[idx] = val;
        }
        let yf = m.cell_yields(&pf);
        let idx = m
            .cells
            .iter()
            .position(|(c, pr)| c == "cat_hmm_13TeV" && pr == "ttH_hmm")
            .unwrap();
        assert!(
            (yf[idx] / m.rate[idx] - 26.757847529596372).abs() < 1e-8,
            "dohmm=0 ttH_hmm scale mismatch"
        );
    }

    // Invalid boolean spelling must fail closed
    let mut m_bad = Model::new(&parsed, None).unwrap();
    assert!(apply_physics_model(
        &mut m_bad,
        &PhysicsModelSpec::new(
            "HiggsAnalysis.CombinedLimit.LHCHCGModels:K1",
            vec!["dohmm=maybe".into()],
        )
        .with_mass(125.0),
    )
    .is_err());

    // 4. Non-hmm card with "hmm" in bin name (not a Higgs decay channel) must NOT create kappa_mu!
    let card_no_hmm = "\
imax 1
jmax 1
kmax 0
---
bin         ch_hmm_cat
observation 10
---
bin         ch_hmm_cat ch_hmm_cat
process     ggH_hbb    bkg
process     0          1
rate        1.0        10.0
";
    let mut m_no = Model::new(&parse("no_hmm.txt", card_no_hmm).unwrap(), None).unwrap();
    apply_physics_model(
        &mut m_no,
        &PhysicsModelSpec::new(
            "HiggsAnalysis.CombinedLimit.LHCHCGModels:K1",
            vec!["BRU=0".into()],
        )
        .with_mass(125.0),
    )
    .unwrap();
    assert!(
        !m_no.names.iter().any(|n| n == "kappa_mu"),
        "non-hmm signal inside a bin named ch_hmm_cat must not false-trigger kappa_mu"
    );
}

// ---------------------------------------------------------------------------
// REV-29: STXSModels:stage0 Combine StageZero parity & stage0PerProc alias
// ---------------------------------------------------------------------------

#[test]
fn rev29_stxs_stage0_combine_parity_and_per_proc_alias() {
    let card_stxs = "\
imax 1
jmax 14
kmax 0
---
bin         ch1
observation 100
---
bin         ch1            ch1       ch1      ch1      ch1      ch1            ch1         ch1         ch1        ch1        ch1         ch1         ch1         ch1          ch1
process     ggH_FWDH_hww   bbH_hzz   qqH_hww  ttH_hgg  tHq_hzg  ggZH_lep_hbb   WH_lep_htt  ZH_had_hbb  VH_had_hbb ZH_hww     WH_hww      WPlusH_hww  ggZH_had_hww ggH_hbb     bkg
process     0              -1        -2       -3       -4       -5             -6          -7          -8         -9         -10         -11         -12          -13         1
rate        1              1         1        1        1        1              1           1           1          1          1           1           1            1           50
";
    let parsed = parse("stxs.txt", card_stxs).unwrap();

    // 1. Combine default STXSModels:stage0 -> StageZero(denominator="WW")
    let mut m = Model::new(&parsed, None).unwrap();
    let summary = apply_physics_model(
        &mut m,
        &PhysicsModelSpec::new("HiggsAnalysis.CombinedLimit.STXSModels:stage0", vec![]),
    )
    .expect("STXSModels:stage0 should succeed");

    for required_poi in [
        "mu_XS_ggH_x_BR_WW",
        "mu_XS_qqH_x_BR_WW",
        "mu_XS_ttH_x_BR_WW",
        "mu_XS_QQ2HLL_x_BR_WW",
        "mu_XS_QQ2HLNU_x_BR_WW",
        "mu_XS_VH2HQQ_x_BR_WW",
        "mu_BR_ZZ_r_BR_WW",
        "mu_BR_gamgam_r_BR_WW",
        "mu_BR_tautau_r_BR_WW",
        "mu_BR_bb_r_BR_WW",
    ] {
        assert!(
            summary.pois.iter().any(|p| p == required_poi),
            "missing StageZero POI '{required_poi}' in {:?}",
            summary.pois
        );
        let idx = m.names.iter().position(|n| n == required_poi).unwrap();
        assert_eq!(m.bounds[idx], (0.0, 5.0));
    }

    // Verify exact Combine fnmatch scaling & warnings on unmatched processes
    let mut params = m.initial.clone();
    let set_vals: &[(&str, f64)] = &[
        ("mu_XS_ggH_x_BR_WW", 2.0),
        ("mu_XS_qqH_x_BR_WW", 3.0),
        ("mu_XS_ttH_x_BR_WW", 4.0),
        ("mu_XS_QQ2HLL_x_BR_WW", 1.5),
        ("mu_XS_QQ2HLNU_x_BR_WW", 2.5),
        ("mu_XS_VH2HQQ_x_BR_WW", 3.5),
        ("mu_BR_ZZ_r_BR_WW", 0.5),
        ("mu_BR_gamgam_r_BR_WW", 1.2),
        ("mu_BR_tautau_r_BR_WW", 0.8),
        ("mu_BR_bb_r_BR_WW", 1.4),
    ];
    for &(name, val) in set_vals {
        let idx = m.names.iter().position(|n| n == name).unwrap();
        params[idx] = val;
    }
    let y = m.cell_yields(&params);
    let sc = |proc: &str| -> f64 {
        let idx = m.cells.iter().position(|(_, p)| p == proc).unwrap();
        y[idx] / m.rate[idx]
    };
    assert!((sc("ggH_FWDH_hww") - 2.0).abs() < 1e-12); // ggH* -> mu_XS_ggH_x_BR_WW
    assert!((sc("bbH_hzz") - 2.0 * 0.5).abs() < 1e-12); // bbH* -> ggH * BR_ZZ/BR_WW
    assert!((sc("qqH_hww") - 3.0).abs() < 1e-12); // qqH* -> qqH
    assert!((sc("ttH_hgg") - 4.0 * 1.2).abs() < 1e-12); // ttH* -> ttH * BR_gamgam/BR_WW
    assert!((sc("tHq_hzg") - 4.0 * 1.2).abs() < 1e-12); // tHq* -> ttH, hzg -> gamgam
    assert!((sc("ggZH_lep_hbb") - 1.5 * 1.4).abs() < 1e-12); // ggZH_lep* -> QQ2HLL * BR_bb/BR_WW
    assert!((sc("WH_lep_htt") - 2.5 * 0.8).abs() < 1e-12); // WH_lep* -> QQ2HLNU * BR_tautau/BR_WW
    assert!((sc("ZH_had_hbb") - 3.5 * 1.4).abs() < 1e-12); // [VWZ]H_had* -> VH2HQQ
    assert!((sc("VH_had_hbb") - 3.5 * 1.4).abs() < 1e-12);
    // Combine fnmatch does NOT match bare ZH, WH, WPlusH, or ggZH_had -> scale 1.0 + WARNING
    for unmatched in ["ZH_hww", "WH_hww", "WPlusH_hww", "ggZH_had_hww"] {
        assert!(
            (sc(unmatched) - 1.0).abs() < 1e-12,
            "unmatched process '{unmatched}' must remain at scale 1.0"
        );
    }
    assert!(
        summary.notes.iter().any(|n| n.contains("WARNING")),
        "unmatched StageZero processes must emit a WARNING note"
    );

    // 2. STXSModels:stage0ZZ -> denominator="ZZ"
    let mut m_zz = Model::new(&parsed, None).unwrap();
    let sum_zz = apply_physics_model(
        &mut m_zz,
        &PhysicsModelSpec::new("HiggsAnalysis.CombinedLimit.STXSModels:stage0ZZ", vec![]),
    )
    .expect("STXSModels:stage0ZZ should succeed");
    assert!(sum_zz.pois.iter().any(|p| p == "mu_XS_ggH_x_BR_ZZ"));
    assert!(sum_zz.pois.iter().any(|p| p == "mu_BR_WW_r_BR_ZZ"));

    // 3. Distinct non-Combine per-production-mode alias: stage0PerProc / stage0SignalStrengths
    for &alias in &[
        "STXSModels:stage0PerProc",
        "STXSModels:stage0SignalStrengths",
    ] {
        let mut m_pp = Model::new(&parsed, None).unwrap();
        let sum_pp = apply_physics_model(&mut m_pp, &PhysicsModelSpec::new(alias, vec![]))
            .unwrap_or_else(|e| panic!("{alias} should succeed: {e}"));
        assert!(sum_pp.pois.iter().any(|p| p == "r_ggH"));
        assert!(sum_pp.pois.iter().any(|p| p == "r_qqH"));
        assert!(sum_pp.pois.iter().any(|p| p == "r_VH"));
        assert!(sum_pp.pois.iter().any(|p| p == "r_ttH"));
        assert!(sum_pp.pois.iter().any(|p| p == "r_bbH"));
        assert!(sum_pp.pois.iter().any(|p| p == "r_tH"));
    }
}
