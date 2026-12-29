//! Comprehensive Wave 2 unit + integration + Combine-oracle test suite for:
//! - Built-in CMS `PhysicsModel`s (`src/physics_model/builtin.rs`)
//! - Declarative TOML/JSON `PhysicsModel`s (`src/physics_model/declarative.rs`)
//! - Tikhonov Regularized Likelihood Unfolding (`src/unfolding.rs`)
//! - Channel Masking & Per-Bin Transfer Factors / ABCD (`src/transfer.rs`)

mod common;
use common::assert_close;

use std::path::PathBuf;

use hep_combine::datacard::parse;
use hep_combine::fit::fit;
use hep_combine::model::{Model, YieldScale};
use hep_combine::physics_model::declarative::DeclarativeModel;
use hep_combine::physics_model::{apply_physics_model, PhysicsModelSpec};
use hep_combine::transfer::{
    apply_abcd, apply_channel_masks, apply_transfer_factors, build_abcd_model, masked_bin_count,
    masked_channels, parse_channel_masks, AbcdSpec, RegionTarget, TransferParamSpec,
    TransferRegionSpec,
};
use hep_combine::unfolding::{
    bias_test, build_unfolding_model, migration_matrix, scan_regularization, unfold, RegOrder,
    UnfoldConfig,
};

fn model_from_card(text: &str) -> Model {
    let card = parse("test_card.txt", text).expect("valid test datacard");
    Model::new(&card, None).expect("valid test model")
}

/// Verify Model::nll_and_grad analytic gradient against central finite differences for all floating parameters.
fn assert_analytic_grad_matches_fd(model: &Model, params: &[f64], eps: f64, rel_tol: f64) {
    let (nll0, grad) = model.nll_and_grad(params);
    assert!(nll0.is_finite(), "base NLL is not finite: {nll0}");
    for k in 0..params.len() {
        if model.constant.contains(&k) {
            continue;
        }
        let (lo, hi) = model.bounds[k];
        if params[k] - eps < lo || params[k] + eps > hi {
            continue;
        }
        let mut up = params.to_vec();
        let mut dn = params.to_vec();
        up[k] += eps;
        dn[k] -= eps;
        let fd = (model.nll(&up) - model.nll(&dn)) / (2.0 * eps);
        let scale = grad[k].abs().max(fd.abs()).max(1.0);
        assert!(
            (grad[k] - fd).abs() <= rel_tol * scale,
            "gradient mismatch on param '{}' (idx {k}): analytic={:.10}, fd={:.10}, diff={:.3e}",
            model.names[k],
            grad[k],
            fd,
            (grad[k] - fd).abs()
        );
    }
}

fn temp_file(tag: &str, ext: &str, contents: &str) -> PathBuf {
    let path =
        std::env::temp_dir().join(format!("hep_combine_w2_{tag}_{}.{ext}", std::process::id()));
    std::fs::write(&path, contents).expect("write temp file");
    path
}

// ===========================================================================
// 1. Default & MultiSignalModel (with Combine Oracle Parity)
// ===========================================================================

const CARD_MULTI_SIGNAL: &str = "\
imax 2
jmax 2
kmax 1
bin          ch1     ch2
observation  142     118
bin          ch1     ch1     ch1     ch2     ch2     ch2
process      ggH     qqH     bkg     ggH     qqH     bkg
process      -1      0       1       -1      0       1
rate         30      10      100     10      25      80
lumi   lnN   1.05    1.05    -       1.05    1.05    -
";

#[test]
fn default_model_applies_ranges_and_mass() {
    let mut m = model_from_card(CARD_MULTI_SIGNAL);
    let summary = apply_physics_model(
        &mut m,
        &PhysicsModelSpec::new(
            "HiggsAnalysis.CombinedLimit.PhysicsModel:defaultModel",
            vec!["rRange=-2,10".into(), "higgsMassRange=120,130".into()],
        ),
    )
    .unwrap();
    assert_eq!(summary.model_name, "defaultModel");
    assert_eq!(summary.pois, vec!["r", "MH"]);
    assert_eq!(m.bounds[m.index("r").unwrap()], (-2.0, 10.0));
    assert_eq!(m.bounds[m.index("MH").unwrap()], (120.0, 130.0));
    assert_eq!(summary.scaled_cells, 4);
    assert_eq!(summary.unity_cells, 2);
}

#[test]
fn multi_signal_model_matches_live_combine_oracle() {
    // Live Combine oracle (cascades-combine CMSSW_14_1_0_pre4):
    // ORACLE_MS: [('lumi', 0.0001, 0.994463), ('r_ggH', 1.031022, 0.487366), ('r_qqH', 1.108, 0.533151)]
    let mut m = model_from_card(CARD_MULTI_SIGNAL);
    let spec = PhysicsModelSpec::new(
        "HiggsAnalysis.CombinedLimit.PhysicsModel:multiSignalModel",
        vec![
            "verbose".into(),
            "map=.*/ggH:r_ggH[1,-5,10]".into(),
            "map=.*/qqH:r_qqH[1,-5,10]".into(),
        ],
    );
    let summary = apply_physics_model(&mut m, &spec).unwrap();
    assert_eq!(summary.pois, vec!["r_ggH", "r_qqH"]);
    assert_eq!(summary.scaled_cells, 4);
    assert_eq!(summary.unity_cells, 2);
    assert!(!summary.notes.is_empty());

    let res = fit(&m, &[], None, &hep_combine::quiet).unwrap();
    assert!(res.converged, "fit did not converge: {}", res.message);
    let get = |name: &str| {
        let i = res.names.iter().position(|n| n == name).unwrap();
        (res.values[i], res.errors[i])
    };
    let (r_ggh, e_ggh) = get("r_ggH");
    let (r_qqh, e_qqh) = get("r_qqH");
    let (lumi, e_lumi) = get("lumi");
    assert_close(r_ggh, 1.031022, 1e-3, 0.0, "r_ggH val vs Combine");
    assert_close(e_ggh, 0.487366, 6e-3, 0.0, "r_ggH err vs Combine");
    assert_close(r_qqh, 1.108000, 1e-3, 0.0, "r_qqH val vs Combine");
    assert_close(e_qqh, 0.533151, 6e-3, 0.0, "r_qqH err vs Combine");
    assert_close(lumi, 0.000100, 2e-3, 0.0, "lumi val vs Combine");
    assert_close(e_lumi, 0.994463, 1e-2, 0.0, "lumi err vs Combine");
}

#[test]
fn multi_signal_model_zero_one_expr_turnoff_and_options() {
    let mut m = model_from_card(CARD_MULTI_SIGNAL);
    // Test 0 disable, 1 fixed unity, inline factory expression, last-match-wins, noDefault, poiOnly
    let spec = PhysicsModelSpec::new(
        "multiSignalModel",
        vec![
            "map=.*/ggH:r_ggH[1,-5,10]".into(),
            "map=.*/qqH:0".into(),  // disable qqH
            "map=ch2/qqH:1".into(), // last-match-wins: re-enable qqH in ch2 fixed to 1
            "map=ch1/bkg:bkg_s=1.0 + 0.1 * r_ggH".into(),
            "noDefault".into(),
            "poiOnly=r_ggH".into(),
            "higgsMassRange=122,128".into(),
        ],
    );
    let summary = apply_physics_model(&mut m, &spec).unwrap();
    assert_eq!(summary.pois, vec!["r_ggH"]);
    assert_eq!(summary.zero_cells, 1); // ch1/qqH
                                       // Check cell yields at r_ggH = 2.0, lumi = 0.0:
                                       // ch1: ggH = 30*2 = 60, qqH = 0, bkg = 100*(1 + 0.2) = 120
                                       // ch2: ggH = 10*2 = 20, qqH = 25*1 = 25, bkg = 80*1 = 80
    let mut p = m.initial.clone();
    p[m.index("r_ggH").unwrap()] = 2.0;
    let y = m.cell_yields(&p);
    assert_close(y[0], 60.0, 1e-12, 0.0, "ch1/ggH");
    assert_close(y[1], 0.0, 1e-12, 0.0, "ch1/qqH turned off");
    assert_close(y[2], 120.0, 1e-12, 0.0, "ch1/bkg inline expr");
    assert_close(y[3], 20.0, 1e-12, 0.0, "ch2/ggH");
    assert_close(y[4], 25.0, 1e-12, 0.0, "ch2/qqH fixed unity");
    assert_close(y[5], 80.0, 1e-12, 0.0, "ch2/bkg unity");
    assert_analytic_grad_matches_fd(&m, &p, 1e-6, 1e-6);

    // Unknown option rejected
    let mut m2 = model_from_card(CARD_MULTI_SIGNAL);
    assert!(apply_physics_model(
        &mut m2,
        &PhysicsModelSpec::new("multiSignalModel", vec!["bogusOption=1".into()])
    )
    .is_err());

    // Combine RooFit factory syntax with `;` -> `:` and `turnoff=`
    let mut m3 = model_from_card(CARD_MULTI_SIGNAL);
    let s3 = apply_physics_model(
        &mut m3,
        &PhysicsModelSpec::new(
            "multiSignalModel",
            vec![
                "map=.*/ggH:r_a[2,0,10]".into(),
                "map=.*/qqH:r_sq=expr;;r_sq(\"@0*@0\",r_a)".into(),
                "turnoff=bkg".into(),
            ],
        ),
    )
    .unwrap();
    assert_eq!(s3.zero_cells, 2);
    let y3 = m3.cell_yields(&m3.initial);
    assert_close(y3[0], 60.0, 1e-12, 0.0, "r_a = 2");
    assert_close(y3[1], 40.0, 1e-12, 0.0, "r_a^2 = 4");
    assert_close(y3[2], 0.0, 1e-12, 0.0, "bkg turned off");
}

// ===========================================================================
// 2. Interference Models (CMSInterferenceFunc JSON, HH 3-template, Lagrange, SBI)
// ===========================================================================

const CARD_HH_DIAGRAMS: &str = "\
imax 2
jmax 3
kmax 1
bin          cat1    cat2
observation  140     165
bin          cat1    cat1    cat1    cat1    cat2    cat2    cat2    cat2
process      ggHH_box ggHH_tri ggHH_int bkg  ggHH_box ggHH_tri ggHH_int bkg
process      -2      -1      0       1       -2      -1      0       1
rate         70      12      -50     100     40      30      -35     120
lumi   lnN   1.02    1.02    1.02    -       1.02    1.02    1.02    -
";

#[test]
fn interference_hh_diagrams_negative_weights_exact_gradients() {
    // Negative rate on ggHH_int (-50, -35), positive total bin sum everywhere!
    let mut m = model_from_card(CARD_HH_DIAGRAMS);
    let summary = apply_physics_model(
        &mut m,
        &PhysicsModelSpec::new(
            "interferenceModel",
            vec!["mode=hh".into(), "verbose".into()],
        ),
    )
    .unwrap();
    assert_eq!(summary.pois, vec!["kl", "kt"]);

    // Verify quadratic/quartic scaling at (kl = 2.5, kt = 1.2):
    // cat1 signal = 70*kt^4 + 12*kt^2*kl^2 + (-50)*kt^3*kl
    let mut p = m.initial.clone();
    let (kl, kt) = (2.5_f64, 1.2_f64);
    p[m.index("kl").unwrap()] = kl;
    p[m.index("kt").unwrap()] = kt;
    let expected_cat1_sig =
        70.0 * kt.powi(4) + 12.0 * kt.powi(2) * kl.powi(2) - 50.0 * kt.powi(3) * kl;
    let expected_cat2_sig =
        40.0 * kt.powi(4) + 30.0 * kt.powi(2) * kl.powi(2) - 35.0 * kt.powi(3) * kl;
    let bin_y = m.bin_yields(&p, true);
    assert_close(
        bin_y[0],
        expected_cat1_sig + 100.0,
        1e-10,
        0.0,
        "cat1 HH yield",
    );
    assert_close(
        bin_y[1],
        expected_cat2_sig + 120.0,
        1e-10,
        0.0,
        "cat2 HH yield",
    );

    // Exact analytic gradients even with negative intermediate template!
    assert_analytic_grad_matches_fd(&m, &p, 1e-6, 1e-6);

    // Fix kt=1 and verify MLE converges cleanly on Asimov at kl=2.0
    let mut m_fix = model_from_card(CARD_HH_DIAGRAMS);
    apply_physics_model(
        &mut m_fix,
        &PhysicsModelSpec::new("interferenceModel", vec!["mode=hh".into(), "fixKt".into()]),
    )
    .unwrap();
    let mut p_true = m_fix.initial.clone();
    p_true[m_fix.index("kl").unwrap()] = 2.0;
    let (asimov_obs, _) = m_fix.expected(&p_true);
    let m_asimov = m_fix.with_data(Some(asimov_obs), None, None);
    let mut start = m_asimov.initial.clone();
    start[m_asimov.index("kl").unwrap()] = 1.8;
    let res = fit(&m_asimov, &[], Some(&start), &hep_combine::quiet).unwrap();
    assert!(res.converged);
    let kl_fit = res.values[res.names.iter().position(|n| n == "kl").unwrap()];
    assert_close(kl_fit, 2.0, 1e-4, 0.0, "HH kl MLE closure");
}

#[test]
fn interference_hh_lagrange_samples_and_sbi_and_json_matrix() {
    // 1. Positive 3-sample Lagrange basis (kl = 0, 1, 20)
    // Underlying truth: box=70, tri=12, int=-50 => P(kl) = 70 - 50*kl + 12*kl^2
    // P(0) = 70, P(1) = 32, P(20) = 70 - 1000 + 4800 = 3870 (ALL strictly positive!)
    let card_samples = "\
imax 1
jmax 3
kmax 0
bin          cat1
observation  150
bin          cat1       cat1       cat1        cat1
process      ggHH_kl0   ggHH_kl1   ggHH_kl20   bkg
process      -2         -1         0           1
rate         70         32         3870        100
";
    let mut m = model_from_card(card_samples);
    apply_physics_model(
        &mut m,
        &PhysicsModelSpec::new(
            "interferenceModel",
            vec!["samples=ggHH_kl0:0,ggHH_kl1:1,ggHH_kl20:20".into()],
        ),
    )
    .unwrap();
    let mut p = m.initial.clone();
    let (kl, kt) = (3.5_f64, 1.3_f64);
    p[m.index("kl").unwrap()] = kl;
    p[m.index("kt").unwrap()] = kt;
    let expected =
        70.0 * kt.powi(4) - 50.0 * kt.powi(3) * kl + 12.0 * kt.powi(2) * kl.powi(2) + 100.0;
    assert_close(
        m.bin_yields(&p, true)[0],
        expected,
        1e-9,
        0.0,
        "Lagrange HH identity",
    );
    assert_analytic_grad_matches_fd(&m, &p, 1e-6, 1e-6);

    // 2. 3-template positive S/B/SBI interference (HiggsWidth)
    // S = 20, B = 80, I = -15 => SBI = S + B + I = 85 (all positive!)
    let card_sbi = "\
imax 1
jmax 2
kmax 0
bin          cat1
observation  95
bin          cat1    cat1    cat1
process      ggH_s   ggH_b   ggH_sbi
process      -2      -1      0
rate         20      80      85
";
    let card_sbi_parsed = hep_combine::datacard::parse_with_options(
        "<sbi>",
        card_sbi,
        hep_combine::datacard::ParseOptions {
            allow_no_background: true,
            ..hep_combine::datacard::ParseOptions::default()
        },
    )
    .unwrap();
    let mut m_sbi = Model::new(&card_sbi_parsed, None).unwrap();
    apply_physics_model(
        &mut m_sbi,
        &PhysicsModelSpec::new(
            "interferenceModel",
            vec!["mode=sbi".into(), "poi=r[1,0,10]".into()],
        ),
    )
    .unwrap();
    for &mu in &[0.25_f64, 1.0, 2.5] {
        let mut ps = m_sbi.initial.clone();
        ps[m_sbi.index("r").unwrap()] = mu;
        let expected_sbi = mu * 20.0 + mu.sqrt() * (-15.0) + 80.0;
        assert_close(
            m_sbi.bin_yields(&ps, true)[0],
            expected_sbi,
            1e-10,
            0.0,
            "SBI identity",
        );
        assert_analytic_grad_matches_fd(&m_sbi, &ps, 1e-6, 1e-6);
    }

    // 3. CMSInterferenceFunc JSON lower-triangular quadratic matrix scalingData=
    let card_json = "\
imax 2
jmax 1
kmax 0
bin          ch1   ch2
observation  140   130
bin          ch1   ch1   ch2   ch2
process      sig   bkg   sig   bkg
process      0     1     0     1
rate         50    100   40    80
";
    let json_data = r#"[
      {
        "channel": "ch1",
        "process": "sig",
        "parameters": ["a0[1,-10,10]", "a1[1,-10,10]"],
        "scaling": [[1.4, -0.5, 0.6]]
      },
      {
        "channel": "ch2",
        "process": "sig",
        "parameters": ["a0[1,-10,10]", "a1[1,-10,10]"],
        "scaling": [[0.8, 0.25, 0.7]]
      }
    ]"#;
    let json_path = temp_file("interf_json", "json", json_data);
    let mut m_j = model_from_card(card_json);
    apply_physics_model(
        &mut m_j,
        &PhysicsModelSpec::new(
            "HiggsAnalysis.CombinedLimit.InterferenceModels:interferenceModel",
            vec![
                format!("scalingData={}", json_path.display()),
                "verbose".into(),
            ],
        ),
    )
    .unwrap();
    let _ = std::fs::remove_file(&json_path);

    let mut pj = m_j.initial.clone();
    let (a0, a1) = (1.5_f64, -0.8_f64);
    pj[m_j.index("a0").unwrap()] = a0;
    pj[m_j.index("a1").unwrap()] = a1;
    // Exact factor-of-2 on off-diagonal lower-tri entry: M00*a0^2 + 2*M10*a0*a1 + M11*a1^2
    let s_ch1 = 1.4 * a0 * a0 + 2.0 * (-0.5) * a0 * a1 + 0.6 * a1 * a1;
    let s_ch2 = 0.8 * a0 * a0 + 2.0 * 0.25 * a0 * a1 + 0.7 * a1 * a1;
    let yj = m_j.bin_yields(&pj, true);
    assert_close(
        yj[0],
        50.0 * s_ch1 + 100.0,
        1e-10,
        0.0,
        "JSON CMSInterferenceFunc ch1",
    );
    assert_close(
        yj[1],
        40.0 * s_ch2 + 80.0,
        1e-10,
        0.0,
        "JSON CMSInterferenceFunc ch2",
    );
    assert_analytic_grad_matches_fd(&m_j, &pj, 1e-6, 1e-6);
}

// ===========================================================================
// 3. SM Higgs Coupling Models (cVcF, c5, c7, floatingXSHiggs, rVrF, rWZrZ)
// ===========================================================================

const CARD_HIGGS_COUPLINGS: &str = "\
imax 4
jmax *
kmax 1
bin          ch_hgg_13TeV  ch_hzz_13TeV  ch_hbb_13TeV  ch_hww_13TeV
observation  135     88      215     120
bin          ch_hgg_13TeV  ch_hgg_13TeV  ch_hgg_13TeV  ch_hzz_13TeV  ch_hzz_13TeV  ch_hzz_13TeV  ch_hbb_13TeV  ch_hbb_13TeV  ch_hbb_13TeV  ch_hww_13TeV  ch_hww_13TeV  ch_hww_13TeV
process      ggH_hgg qqH_hgg bkg     ggH_hzz qqH_hzz bkg     WH_hbb  ZH_hbb  bkg     ggH_hww qqH_hww bkg
process      -1      0       1       -2      -3      1       -4      -5      1       -6      -7      1
rate         40      12      80      25      8       50      20      15      180     30      15      75
lumi   lnN   1.03    1.03    -       1.03    1.03    -       1.03    1.03    -       1.03    1.03    -
";

const CARD_HIGGS_XS: &str = "\
imax 3
jmax *
kmax 1
bin          ch1_hgg  ch2_hzz  ch3_hww
observation  140      90       125
bin          ch1_hgg  ch1_hgg  ch1_hgg  ch2_hzz  ch2_hzz  ch2_hzz  ch3_hww  ch3_hww  ch3_hww
process      ggH_hgg  qqH_hgg  bkg      ggH_hzz  qqH_hzz  bkg      WH_hww   ZH_hww   bkg
process      -1       0        1        -2       -3       1        -4       -5       1
rate         40       5        80       5        30       50       20       15       85
lumi   lnN   1.03     1.03     -        1.03     1.03     -        1.03     1.03     -
";

#[test]
fn sm_higgs_cvcf_c5_c7_exact_yr_scaling_and_gradients() {
    // --- cVcF ---
    let mut m = model_from_card(CARD_HIGGS_COUPLINGS);
    let sum = apply_physics_model(
        &mut m,
        &PhysicsModelSpec::new(
            "HiggsAnalysis.CombinedLimit.HiggsCouplings:cVcF",
            vec!["BRU=0".into()],
        ),
    )
    .unwrap();
    assert_eq!(sum.pois, vec!["kappa_V", "kappa_F"]);

    // SM point (1, 1): every signal scales identically by 1.0 (to Combine's 1e-11 Gamma_Hgluongluon table precision)
    let y_sm = m.cell_yields(&m.initial);
    for (i, &yi) in y_sm.iter().enumerate() {
        assert_close(yi, m.rate[i], 1e-8, 0.0, &format!("cVcF SM unity cell {i}"));
    }

    // Off-SM analytic verification at (kV=1.15, kF=0.85) against exact Combine BR4/couplings tables:
    let (kv, kf) = (1.15_f64, 0.85_f64);
    let mut p = m.initial.clone();
    p[m.index("kappa_V").unwrap()] = kv;
    p[m.index("kappa_F").unwrap()] = kf;
    let y = m.cell_yields(&p);
    // Analytic hgg scaling for (kV, kF):
    let hgg_c = [
        7.1482e-2, 1.9444e-5, 1.5887, -1.7672e-3, -0.67400, 8.3495e-3, 2.3464e-5, -1.9077e-3,
        4.2720e-5, 9.0143e-3,
    ];
    let hgg_ff = hgg_c[0] + hgg_c[1] + hgg_c[3] + hgg_c[6] + hgg_c[7] + hgg_c[8];
    let hgg_vv = hgg_c[2];
    let hgg_fv = hgg_c[4] + hgg_c[5] + hgg_c[9];
    let pw_hgg =
        (hgg_ff * kf * kf + hgg_vv * kv * kv + hgg_fv * kf * kv) / hgg_c.iter().sum::<f64>();
    let hzg_c = [
        3.4687e-3, 3.0408e-6, 1.1180, -1.7675e-4, -0.12455, 3.1761e-3, 2.3809e-9, -5.2753e-6,
        1.6882e-7, 9.4771e-5,
    ];
    let hzg_ff = hzg_c[0] + hzg_c[1] + hzg_c[3] + hzg_c[6] + hzg_c[7] + hzg_c[8];
    let hzg_vv = hzg_c[2];
    let hzg_fv = hzg_c[4] + hzg_c[5] + hzg_c[9];
    let pw_hzg =
        (hzg_ff * kf * kf + hzg_vv * kv * kv + hzg_fv * kf * kv) / hzg_c.iter().sum::<f64>();
    let br_f = 5.824e-1 + 6.272e-2 + 2.176e-4 + 2.891e-2 + 2.48e-4 + 8.19e-2;
    let br_v = 2.137e-1 + 2.619e-2;
    let br_sum = br_f + br_v + 2.270e-3 + 1.533e-3;
    let kh2 = (br_f * kf * kf + br_v * kv * kv + 2.270e-3 * pw_hgg + 1.533e-3 * pw_hzg) / br_sum;
    assert_close(
        y[0] / 40.0,
        kf * kf * pw_hgg / kh2,
        1e-9,
        0.0,
        "cVcF ggH_hgg",
    );
    assert_close(
        y[1] / 12.0,
        kv * kv * pw_hgg / kh2,
        1e-9,
        0.0,
        "cVcF qqH_hgg",
    );
    assert_close(
        y[3] / 25.0,
        kf * kf * kv * kv / kh2,
        1e-9,
        0.0,
        "cVcF ggH_hzz",
    );
    assert_close(
        y[6] / 20.0,
        kv * kv * kf * kf / kh2,
        1e-9,
        0.0,
        "cVcF WH_hbb",
    );
    assert_close(y[10] / 15.0, kv.powi(4) / kh2, 1e-9, 0.0, "cVcF qqH_hww");
    assert_analytic_grad_matches_fd(&m, &p, 1e-6, 1e-6);

    // Fit converges cleanly on observed data
    let fit_cvcf = fit(&m, &[], None, &hep_combine::quiet).unwrap();
    assert!(fit_cvcf.converged, "cVcF fit failed: {}", fit_cvcf.message);

    // --- c5 (K1: resolved loops) ---
    let mut m5 = model_from_card(CARD_HIGGS_COUPLINGS);
    let s5 =
        apply_physics_model(&mut m5, &PhysicsModelSpec::new("c5", vec!["BRU=0".into()])).unwrap();
    assert_eq!(
        s5.pois,
        vec!["kappa_W", "kappa_Z", "kappa_tau", "kappa_t", "kappa_b"]
    );
    let y5_sm = m5.cell_yields(&m5.initial);
    for (i, &yi) in y5_sm.iter().enumerate() {
        assert_close(yi, m5.rate[i], 1e-8, 0.0, &format!("c5 SM unity cell {i}"));
    }
    let mut p5 = m5.initial.clone();
    p5[m5.index("kappa_W").unwrap()] = 1.1;
    p5[m5.index("kappa_Z").unwrap()] = 0.95;
    p5[m5.index("kappa_t").unwrap()] = 1.2;
    p5[m5.index("kappa_b").unwrap()] = 0.9;
    p5[m5.index("kappa_tau").unwrap()] = 1.05;
    // Check WH_hbb / ZH_hbb ratio equals (kW / kZ)^2 identically!
    let y5 = m5.cell_yields(&p5);
    assert_close(
        (y5[6] / 20.0) / (y5[7] / 15.0),
        (1.1_f64 / 0.95).powi(2),
        1e-12,
        0.0,
        "c5 WH/ZH ratio == (kW/kZ)^2",
    );
    assert_analytic_grad_matches_fd(&m5, &p5, 1e-6, 1e-6);

    // --- c7 (K2: effective loops kappa_g, kappa_gam) ---
    let mut m7 = model_from_card(CARD_HIGGS_COUPLINGS);
    let s7 =
        apply_physics_model(&mut m7, &PhysicsModelSpec::new("c7", vec!["BRU=0".into()])).unwrap();
    assert_eq!(
        s7.pois,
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
    let mut p7 = m7.initial.clone();
    p7[m7.index("kappa_g").unwrap()] = 1.15;
    p7[m7.index("kappa_gam").unwrap()] = 0.92;
    p7[m7.index("kappa_W").unwrap()] = 1.1;
    p7[m7.index("kappa_Z").unwrap()] = 0.95;
    let y7 = m7.cell_yields(&p7);
    // In c7, ggH_hgg / ggH_hzz == (kappa_gam / kappa_Z)^2 identically!
    assert_close(
        (y7[0] / 40.0) / (y7[3] / 25.0),
        (0.92_f64 / 0.95).powi(2),
        1e-12,
        0.0,
        "c7 ggH_hgg/ggH_hzz == (kappa_gam/kappa_Z)^2",
    );
    assert_analytic_grad_matches_fd(&m7, &p7, 1e-6, 1e-6);
}

#[test]
fn sm_higgs_floating_xs_rvrf_rwzrz_match_live_combine_oracle() {
    // 1. floatingXSHiggs vs Combine oracle (strategy 2):
    // ORACLE_FXS2 [('lumi', 0.000296, 0.994472), ('r_VH', 1.142752, 0.319182), ('r_ggH', 1.361657, 0.304399), ('r_qqH', 1.107168, 0.326111)]
    let mut m_fxs = model_from_card(CARD_HIGGS_XS);
    let s_fxs = apply_physics_model(
        &mut m_fxs,
        &PhysicsModelSpec::new(
            "HiggsAnalysis.CombinedLimit.PhysicsModel:floatingXSHiggs",
            vec!["modes=ggH,qqH,VH".into()],
        ),
    )
    .unwrap();
    assert_eq!(s_fxs.pois, vec!["r_ggH", "r_qqH", "r_VH"]);
    let res_fxs = fit(&m_fxs, &[], None, &hep_combine::quiet).unwrap();
    assert!(res_fxs.converged);
    let val_of = |r: &hep_combine::FitResult, nm: &str| {
        let i = r.names.iter().position(|n| n == nm).unwrap();
        (r.values[i], r.errors[i])
    };
    let (r_vh, e_vh) = val_of(&res_fxs, "r_VH");
    let (r_ggh, e_ggh) = val_of(&res_fxs, "r_ggH");
    let (r_qqh, e_qqh) = val_of(&res_fxs, "r_qqH");
    assert_close(r_vh, 1.142752, 1e-3, 0.0, "floatingXSHiggs r_VH vs Combine");
    assert_close(
        e_vh,
        0.319182,
        5e-3,
        0.0,
        "floatingXSHiggs r_VH err vs Combine",
    );
    assert_close(
        r_ggh,
        1.361657,
        1e-3,
        0.0,
        "floatingXSHiggs r_ggH vs Combine",
    );
    assert_close(
        e_ggh,
        0.304399,
        5e-3,
        0.0,
        "floatingXSHiggs r_ggH err vs Combine",
    );
    assert_close(
        r_qqh,
        1.107168,
        1e-3,
        0.0,
        "floatingXSHiggs r_qqH vs Combine",
    );
    assert_close(
        e_qqh,
        0.326111,
        5e-3,
        0.0,
        "floatingXSHiggs r_qqH err vs Combine",
    );

    // Verify our bug fix for Combine's dead r_WH / r_ZH in floatingXSHiggs!
    let mut m_whzh = model_from_card(CARD_HIGGS_XS);
    let s_whzh = apply_physics_model(
        &mut m_whzh,
        &PhysicsModelSpec::new("floatingXSHiggs", vec!["modes=ggH,qqH,WH,ZH".into()]),
    )
    .unwrap();
    assert_eq!(s_whzh.pois, vec!["r_ggH", "r_qqH", "r_WH", "r_ZH"]);
    let mut p_w = m_whzh.initial.clone();
    p_w[m_whzh.index("r_WH").unwrap()] = 2.0;
    p_w[m_whzh.index("r_ZH").unwrap()] = 3.0;
    let y_w = m_whzh.cell_yields(&p_w);
    assert_close(y_w[6], 40.0, 1e-12, 0.0, "r_WH actually scales WH_hww!");
    assert_close(y_w[7], 45.0, 1e-12, 0.0, "r_ZH actually scales ZH_hww!");

    // 2. rVrF vs Combine oracle (strategy 2):
    // ORACLE_RVRF2 [('RF', 1.355745, 0.299022), ('RV', 1.125263, 0.229632), ('lumi', -0.002916, 0.994446)]
    let mut m_rvrf = model_from_card(CARD_HIGGS_XS);
    apply_physics_model(&mut m_rvrf, &PhysicsModelSpec::new("rVrF", vec![])).unwrap();
    let res_rvrf = fit(&m_rvrf, &[], None, &hep_combine::quiet).unwrap();
    assert!(res_rvrf.converged);
    let (rf, e_rf) = val_of(&res_rvrf, "RF");
    let (rv, e_rv) = val_of(&res_rvrf, "RV");
    assert_close(rf, 1.355745, 2e-3, 0.0, "rVrF RF vs Combine");
    assert_close(e_rf, 0.299022, 5e-3, 0.0, "rVrF RF err vs Combine");
    assert_close(rv, 1.125263, 2e-3, 0.0, "rVrF RV vs Combine");
    assert_close(e_rv, 0.229632, 5e-3, 0.0, "rVrF RV err vs Combine");

    // 3. rWZrZ / rWZ vs Combine oracle (strategy 2):
    // ORACLE_RWZ2 [('Rhzz', 1.142918, 0.271323), ('Rwz', 0.999901, 0.363621), ('lumi', 0.001241, 0.994473)]
    let mut m_rwz = model_from_card(CARD_HIGGS_XS);
    apply_physics_model(&mut m_rwz, &PhysicsModelSpec::new("rWZrZ", vec![])).unwrap();
    let res_rwz = fit(&m_rwz, &[], None, &hep_combine::quiet).unwrap();
    assert!(res_rwz.converged);
    let (rhzz, e_rhzz) = val_of(&res_rwz, "Rhzz");
    let (rwz, e_rwz) = val_of(&res_rwz, "Rwz");
    assert_close(rhzz, 1.142918, 1e-3, 0.0, "rWZrZ Rhzz vs Combine");
    assert_close(e_rhzz, 0.271323, 5e-3, 0.0, "rWZrZ Rhzz err vs Combine");
    assert_close(rwz, 0.999901, 1e-3, 0.0, "rWZrZ Rwz vs Combine");
    assert_close(e_rwz, 0.363621, 5e-3, 0.0, "rWZrZ Rwz err vs Combine");
}

// ===========================================================================
// 4. STXS-to-EFT / SMEFT (Linear, LinQuad, Rational vs Taylor, JSON/TOML Matrix)
// ===========================================================================

#[test]
fn stxs_eft_presets_linear_vs_linquad_and_custom_matrix() {
    // 1. Built-in preset: linear_only vs linquad_only and rational vs Taylor-expanded
    let mut m_lin = model_from_card(CARD_HIGGS_COUPLINGS);
    apply_physics_model(
        &mut m_lin,
        &PhysicsModelSpec::new(
            "STXStoSMEFTModel",
            vec![
                "preset=illustrative".into(),
                "linear_only=1".into(),
                "pois=cHG,cHW".into(),
            ],
        ),
    )
    .unwrap();

    let mut m_lq = model_from_card(CARD_HIGGS_COUPLINGS);
    apply_physics_model(
        &mut m_lq,
        &PhysicsModelSpec::new(
            "STXStoSMEFTModel",
            vec![
                "preset=illustrative".into(),
                "linquad_only=1".into(),
                "pois=cHG,cHW".into(),
            ],
        ),
    )
    .unwrap();

    let mut m_taylor = model_from_card(CARD_HIGGS_COUPLINGS);
    apply_physics_model(
        &mut m_taylor,
        &PhysicsModelSpec::new(
            "STXStoSMEFTModel",
            vec![
                "preset=illustrative".into(),
                "linquad_only=1".into(),
                "expand_equations=1".into(),
                "pois=cHG,cHW".into(),
            ],
        ),
    )
    .unwrap();

    // At SM point (cHG=0, cHW=0), ALL three equal nominal rates identically
    for (i, &rate) in m_lq.rate.iter().enumerate() {
        assert_close(
            m_lin.cell_yields(&m_lin.initial)[i],
            rate,
            1e-12,
            0.0,
            "SMEFT lin SM=1",
        );
        assert_close(
            m_lq.cell_yields(&m_lq.initial)[i],
            rate,
            1e-12,
            0.0,
            "SMEFT lq SM=1",
        );
        assert_close(
            m_taylor.cell_yields(&m_taylor.initial)[i],
            rate,
            1e-12,
            0.0,
            "SMEFT taylor SM=1",
        );
    }

    // Small perturbation: rational and Taylor-expanded agree to O(c^3)
    let mut p_small = m_lq.initial.clone();
    p_small[m_lq.index("cHG").unwrap()] = 0.05;
    p_small[m_lq.index("cHW").unwrap()] = 0.05;
    let y_rat = m_lq.cell_yields(&p_small);
    let y_tay = m_taylor.cell_yields(&p_small);
    for i in 0..y_rat.len() {
        assert_close(
            y_rat[i],
            y_tay[i],
            1e-3 * y_rat[i].max(1.0),
            0.0,
            "SMEFT rational vs Taylor small c",
        );
    }

    // Larger perturbation: linquad strictly differs from linear_only due to +96 * (0.01*cHG)^2 > 0
    let mut p_big = m_lq.initial.clone();
    p_big[m_lq.index("cHG").unwrap()] = 2.0;
    p_big[m_lq.index("cHW").unwrap()] = 0.5;
    assert!(m_lq.cell_yields(&p_big)[0] > m_lin.cell_yields(&p_big)[0]);
    assert_analytic_grad_matches_fd(&m_lq, &p_big, 1e-6, 1e-6);
    assert_analytic_grad_matches_fd(&m_taylor, &p_big, 1e-6, 1e-6);

    // 2. Custom TOML parameterization matrix with exponent scaling
    let eft_toml = r#"
[[poi]]
name = "c1"
initial = 0.0
bounds = [-5.0, 5.0]
exponent = 1

[[poi]]
name = "c2"
initial = 0.0
bounds = [-5.0, 5.0]
exponent = 0

[[bin]]
pattern = ".*/ggH"
linear = { c1 = 2.0, c2 = -0.5 }
quadratic = { "c1*c1" = 10.0, "c1*c2" = 4.0, "c2*c2" = 0.25 }

[[bin]]
pattern = ".*/qqH"
linear = { c2 = 1.5 }
quadratic = { "c2*c2" = 0.8 }
"#;
    let eft_path = temp_file("stxs_custom", "toml", eft_toml);
    let mut m_custom = model_from_card(CARD_MULTI_SIGNAL);
    let s_c = apply_physics_model(
        &mut m_custom,
        &PhysicsModelSpec::new(
            "stxs_eft",
            vec![
                format!("paramFile={}", eft_path.display()),
                "linquad_only=1".into(),
            ],
        ),
    )
    .unwrap();
    let _ = std::fs::remove_file(&eft_path);
    assert_eq!(s_c.pois, vec!["c1", "c2"]);

    // c1_phys = 0.1 * c1_val, c2_phys = c2_val
    let mut pc = m_custom.initial.clone();
    pc[m_custom.index("c1").unwrap()] = 2.0; // c1_phys = 0.2
    pc[m_custom.index("c2").unwrap()] = 0.4; // c2_phys = 0.4
    let expected_ggh = 1.0 + 2.0 * 0.2 - 0.5 * 0.4 + 10.0 * 0.04 + 4.0 * 0.08 + 0.25 * 0.16;
    let expected_qqh = 1.0 + 1.5 * 0.4 + 0.8 * 0.16;
    let yc = m_custom.cell_yields(&pc);
    assert_close(
        yc[0] / 30.0,
        expected_ggh,
        1e-12,
        0.0,
        "custom STXS EFT ggH",
    );
    assert_close(
        yc[1] / 10.0,
        expected_qqh,
        1e-12,
        0.0,
        "custom STXS EFT qqH",
    );
    assert_analytic_grad_matches_fd(&m_custom, &pc, 1e-6, 1e-6);
}

// ===========================================================================
// 5. BSM Higgs Models (twoHiggs / 2HDM Types 1-4, HiggsPlusBSM, singletMixing)
// ===========================================================================

#[test]
fn bsm_twohdm_exact_alignment_and_types_1_to_4() {
    for thdm_type in 1..=4 {
        let mut m = model_from_card(CARD_HIGGS_COUPLINGS);
        let summary = apply_physics_model(
            &mut m,
            &PhysicsModelSpec::new("twoHiggs", vec![format!("thdmtype={thdm_type}")]),
        )
        .unwrap();
        assert_eq!(summary.pois, vec!["cosbma", "tanbeta"]);

        // Alignment limit (cosbma = 0) for ANY tanbeta > 0 MUST recover SM identically!
        // (Fixes Combine AdditionalModels.py:336 sign bug where Type 2/4 flipped kappa_d to -1!)
        for &tb in &[0.5_f64, 1.0, 5.0, 20.0] {
            let mut p = m.initial.clone();
            p[m.index("cosbma").unwrap()] = 0.0;
            p[m.index("tanbeta").unwrap()] = tb;
            let y = m.cell_yields(&p);
            for (i, &yi) in y.iter().enumerate() {
                assert_close(
                    yi,
                    m.rate[i],
                    1e-8,
                    0.0,
                    &format!("2HDM Type {thdm_type} alignment limit tb={tb} cell {i}"),
                );
            }
        }

        // Off-alignment check at (cosbma = 0.15, tanbeta = 2.0):
        // sin(b-a) = sqrt(1 - 0.15^2), ku = s + c/tb, kd_alt = s - tb*c
        let mut p = m.initial.clone();
        let (c, tb) = (0.15_f64, 2.0_f64);
        p[m.index("cosbma").unwrap()] = c;
        p[m.index("tanbeta").unwrap()] = tb;
        let s = (1.0 - c * c).sqrt();
        let ku = s + c / tb;
        let kd = if thdm_type == 2 || thdm_type == 4 {
            s - tb * c
        } else {
            ku
        };
        let y = m.cell_yields(&p);
        // WH_hbb / qqH_hww ratio == (kV^2 * kd^2) / (kV^4) == (kd / kV)^2!
        assert_close(
            (y[6] / 20.0) / (y[10] / 15.0),
            (kd / s).powi(2),
            1e-10,
            0.0,
            &format!("2HDM Type {thdm_type} WH_hbb/qqH_hww ratio"),
        );
        assert_analytic_grad_matches_fd(&m, &p, 1e-6, 1e-6);
    }
}

#[test]
fn bsm_higgs_plus_bsm_and_singlet_mixing() {
    let card_bsm = "\
imax 2
jmax 2
kmax 0
bin          sr_sm   sr_bsm
observation  145     130
bin          sr_sm   sr_sm   sr_sm   sr_bsm  sr_bsm  sr_bsm
process      ggH_SM  H2_BSM  bkg     ggH_SM  H2_BSM  bkg
process      -1      0       1       -1      0       1
rate         40      5       100     5       25      100
";
    let mut m = model_from_card(card_bsm);
    let s = apply_physics_model(&mut m, &PhysicsModelSpec::new("HiggsPlusBSM", vec![])).unwrap();
    assert_eq!(s.pois, vec!["mu_SM", "mu_BSM"]);
    let res = fit(&m, &[], None, &hep_combine::quiet).unwrap();
    assert!(res.converged);
    let mu_sm = res.values[res.names.iter().position(|n| n == "mu_SM").unwrap()];
    let mu_bsm = res.values[res.names.iter().position(|n| n == "mu_BSM").unwrap()];
    assert_close(mu_sm, 1.0, 0.05, 0.0, "HiggsPlusBSM mu_SM");
    assert_close(mu_bsm, 1.0, 0.05, 0.0, "HiggsPlusBSM mu_BSM");

    // singletMixing with BSMDecays
    let mut m_sing = model_from_card(card_bsm);
    let s_sing = apply_physics_model(
        &mut m_sing,
        &PhysicsModelSpec::new("singletMixing", vec!["BSMDecays".into()]),
    )
    .unwrap();
    assert_eq!(s_sing.pois, vec!["r", "BR_BSM"]);
    let mut p = m_sing.initial.clone();
    p[m_sing.index("r").unwrap()] = 0.3;
    p[m_sing.index("BR_BSM").unwrap()] = 0.2;
    let y = m_sing.cell_yields(&p);
    assert_close(y[0], 40.0 * 0.7, 1e-12, 0.0, "singlet SM = 1 - r");
    assert_close(
        y[1],
        5.0 * 0.3 * 0.8,
        1e-12,
        0.0,
        "singlet BSM = r*(1 - BR_BSM)",
    );
    assert_analytic_grad_matches_fd(&m_sing, &p, 1e-6, 1e-6);
}

// ===========================================================================
// 6. Declarative TOML & JSON PhysicsModel Frontend
// ===========================================================================

#[test]
fn declarative_toml_and_json_models_match_and_fit() {
    let toml_spec = r#"
name = "custom_kappa_demo"
mask_channels = ["ch2"]

[[poi]]
name = "kV"
initial = 1.0
bounds = [0.0, 5.0]

[[poi]]
name = "kF"
initial = 1.0
bounds = [-5.0, 5.0]

[[param]]
name = "alpha"
initial = 0.5
bounds = [0.0, 2.0]
const = true

[[expr]]
name = "width_sq"
formula = "alpha * kF^2 + (1.0 - alpha) * kV^2"

[[expr]]
name = "mu_ggh"
formula = "kF^2 / width_sq"

[[scale]]
channel = "*"
process = "ggH"
expr = "mu_ggh"

[[scale]]
channel = "rgx{ch[12]}"
process = "qqH"
expr = "kV^2 / width_sq"

[[constraint]]
name = "prior_kV"
formula = "kV - 1.0"
sigma = 0.5
"#;

    let json_spec = r#"{
      "name": "custom_kappa_demo",
      "mask_channels": ["ch2"],
      "pois": [
        {"name": "kV", "initial": 1.0, "bounds": [0.0, 5.0]},
        {"name": "kF", "initial": 1.0, "bounds": [-5.0, 5.0]}
      ],
      "params": [
        {"name": "alpha", "initial": 0.5, "bounds": [0.0, 2.0], "const": true}
      ],
      "exprs": [
        {"name": "width_sq", "formula": "alpha * kF^2 + (1.0 - alpha) * kV^2"},
        {"name": "mu_ggh", "formula": "kF^2 / width_sq"}
      ],
      "scales": [
        {"channel_glob": "*", "process_glob": "ggH", "expr_text": "mu_ggh"},
        {"channel_glob": "rgx{ch[12]}", "process_glob": "qqH", "expr_text": "kV^2 / width_sq"}
      ],
      "constraints": [
        {"name": "prior_kV", "formula": "kV - 1.0", "sigma": 0.5}
      ]
    }"#;

    let d_toml = DeclarativeModel::from_toml(toml_spec).unwrap();
    let d_json = DeclarativeModel::from_json(json_spec).unwrap();

    let mut m_toml = model_from_card(CARD_MULTI_SIGNAL);
    let mut m_json = model_from_card(CARD_MULTI_SIGNAL);
    let s1 = d_toml.apply(&mut m_toml).unwrap();
    let s2 = d_json.apply(&mut m_json).unwrap();
    assert_eq!(s1.pois, vec!["kV", "kF"]);
    assert_eq!(s1.pois, s2.pois);
    assert_eq!(s1.formula_constraints_added, 1);
    assert!(m_toml.is_channel_masked("ch2"));
    assert!(!m_toml.is_channel_masked("ch1"));

    // Verify TOML and JSON produce identical NLL and gradients
    let mut p = m_toml.initial.clone();
    p[m_toml.index("kV").unwrap()] = 1.3;
    p[m_toml.index("kF").unwrap()] = 0.8;
    let (n1, g1) = m_toml.nll_and_grad(&p);
    let (n2, g2) = m_json.nll_and_grad(&p);
    assert_close(n1, n2, 1e-12, 0.0, "TOML vs JSON NLL");
    for (a, b) in g1.iter().zip(&g2) {
        assert_close(*a, *b, 1e-12, 0.0, "TOML vs JSON grad");
    }
    assert_analytic_grad_matches_fd(&m_toml, &p, 1e-6, 1e-6);

    // Also test loading from disk via apply_physics_model("-P file.toml")
    let path = temp_file("decl_test", "toml", toml_spec);
    let mut m_disk = model_from_card(CARD_MULTI_SIGNAL);
    let s3 = apply_physics_model(
        &mut m_disk,
        &PhysicsModelSpec::new(path.to_string_lossy().to_string(), vec![]),
    )
    .unwrap();
    let _ = std::fs::remove_file(&path);
    assert_eq!(s3.pois, vec!["kV", "kF"]);
    assert_close(m_disk.nll(&p), n1, 1e-12, 0.0, "disk TOML NLL");

    // Cyclic helper expression detection
    let cyclic = r#"
[[poi]]
name = "r1"
[[expr]]
name = "a"
formula = "b + 1"
[[expr]]
name = "b"
formula = "a + 1"
[[scale]]
channel = "*"
process = "ggH"
expr = "a"
"#;
    let dc = DeclarativeModel::from_toml(cyclic).unwrap();
    let mut mc = model_from_card(CARD_MULTI_SIGNAL);
    let err = dc.apply(&mut mc).unwrap_err();
    assert!(err.contains("cyclic"), "expected cyclic error, got: {err}");
}

// ===========================================================================
// 7. Tikhonov Regularized Likelihood Unfolding (Combine Oracle + Scan + Bias)
// ===========================================================================

const CARD_UNFOLD_4BIN: &str = "\
imax 4
jmax 4
kmax 0
bin          reco0 reco1 reco2 reco3
observation  145   175   155   125
bin          reco0 reco0 reco0 reco0 reco0  reco1 reco1 reco1 reco1 reco1  reco2 reco2 reco2 reco2 reco2  reco3 reco3 reco3 reco3 reco3
process      gen0  gen1  gen2  gen3  bkg    gen0  gen1  gen2  gen3  bkg    gen0  gen1  gen2  gen3  bkg    gen0  gen1  gen2  gen3  bkg
process      -3    -2    -1    0     1      -3    -2    -1    0     1      -3    -2    -1    0     1      -3    -2    -1    0     1
rate         70    25    5     0     50     25    70    25    5     50     5     25    70    25    50     0     5     25    70    50
";

#[test]
fn unfolding_matches_live_combine_oracle_unreg_and_tikhonov() {
    // Live Combine oracle (cascades-combine CMSSW_14_1_0_pre4):
    // ORACLE_UNFOLD_UNREG [('r_0', 0.895472, 0.213678), ('r_1', 1.138332, 0.271404), ('r_2', 0.774568, 0.258429), ('r_3', 0.713286, 0.198875)]
    //   GCC= [0.650431, 0.795597, 0.795908, 0.651134] mean= 0.723267
    // ORACLE_UNFOLD_REG (delta=0.25) [('r_0', 1.013742, 0.145506), ('r_1', 0.970066, 0.101479), ('r_2', 0.854939, 0.100836), ('r_3', 0.707656, 0.136117)]
    //   GCC= [0.314442, 0.435675, 0.434189, 0.304587] mean= 0.372223
    let base = model_from_card(CARD_UNFOLD_4BIN);
    let pois = vec!["gen0".into(), "gen1".into(), "gen2".into(), "gen3".into()];

    let cfg_unreg = UnfoldConfig::new(pois.clone(), RegOrder::Second, None);
    let res_unreg = unfold(&base, &cfg_unreg, &hep_combine::quiet).unwrap();
    assert!(res_unreg.fit.converged);
    let exp_unreg_v = [0.895472, 1.138332, 0.774568, 0.713286];
    let exp_unreg_e = [0.213678, 0.271404, 0.258429, 0.198875];
    let exp_unreg_gcc = [0.650431, 0.795597, 0.795908, 0.651134];
    for i in 0..4 {
        assert_close(
            res_unreg.values[i],
            exp_unreg_v[i],
            1e-3,
            0.0,
            &format!("unreg r_{i}"),
        );
        assert_close(
            res_unreg.errors[i],
            exp_unreg_e[i],
            2e-3,
            0.0,
            &format!("unreg err_{i}"),
        );
        assert_close(
            res_unreg.global_correlations[i],
            exp_unreg_gcc[i],
            2e-3,
            0.0,
            &format!("unreg gcc_{i}"),
        );
    }
    assert_close(
        res_unreg.mean_global_corr,
        0.723267,
        2e-3,
        0.0,
        "unreg mean GCC",
    );
    assert_close(res_unreg.reg_penalty, 0.0, 1e-12, 0.0, "unreg penalty == 0");

    let cfg_reg = UnfoldConfig::new(pois, RegOrder::Second, Some(0.25));
    let res_reg = unfold(&base, &cfg_reg, &hep_combine::quiet).unwrap();
    assert!(res_reg.fit.converged);
    let exp_reg_v = [1.013742, 0.970066, 0.854939, 0.707656];
    let exp_reg_e = [0.145506, 0.101479, 0.100836, 0.136117];
    let exp_reg_gcc = [0.314442, 0.435675, 0.434189, 0.304587];
    for i in 0..4 {
        assert_close(
            res_reg.values[i],
            exp_reg_v[i],
            1e-3,
            0.0,
            &format!("reg r_{i}"),
        );
        assert_close(
            res_reg.errors[i],
            exp_reg_e[i],
            2e-3,
            0.0,
            &format!("reg err_{i}"),
        );
        assert_close(
            res_reg.global_correlations[i],
            exp_reg_gcc[i],
            2e-3,
            0.0,
            &format!("reg gcc_{i}"),
        );
    }
    assert_close(
        res_reg.mean_global_corr,
        0.372223,
        2e-3,
        0.0,
        "reg mean GCC",
    );
    assert!(res_reg.reg_penalty > 0.0);
    assert_close(
        res_reg.total_nll,
        res_reg.data_nll + res_reg.reg_nll,
        1e-12,
        0.0,
        "NLL split",
    );
}

#[test]
fn unfolding_scan_lcurve_gcc_nonuniform_widths_and_bias_closure() {
    let base = model_from_card(CARD_UNFOLD_4BIN);
    let pois = vec!["gen0".into(), "gen1".into(), "gen2".into(), "gen3".into()];

    // 1. Parallel regularization scan across 11 deltas spanning strong -> weak regularization
    let deltas = [0.02, 0.05, 0.1, 0.15, 0.2, 0.25, 0.35, 0.5, 1.0, 2.0, 10.0];
    let cfg = UnfoldConfig::new(pois.clone(), RegOrder::Second, None);
    let scan = scan_regularization(&base, &cfg, &deltas, &hep_combine::quiet).unwrap();
    assert_eq!(scan.points.len(), deltas.len());

    // Classic U-shape of mean_global_corr(delta): optimal delta strictly beats both extremes!
    let gcc_overreg = scan.points.first().unwrap().mean_global_corr; // delta=0.02 (strong positive corr)
    let gcc_underreg = scan.points.last().unwrap().mean_global_corr; // delta=10.0 (strong negative corr)
    assert!(
        scan.min_mean_global_corr < gcc_overreg && scan.min_mean_global_corr < gcc_underreg,
        "expected interior U-minimum in GCC: min={} vs overreg={} underreg={}",
        scan.min_mean_global_corr,
        gcc_overreg,
        gcc_underreg
    );
    assert!(scan.optimal_delta > 0.05 && scan.optimal_delta < 2.0);
    // Square 4-reco x 4-truth card has unregularized data_deviance ≈ 0, so the log-log curve has
    // negative Menger curvature everywhere and no positive L-curve corner (`VAL-03`).
    assert!(scan.l_curve_corner_delta.is_none());
    assert!(scan.warnings.iter().any(|w| w.contains("deviance")));

    // Monotonicity along increasing tau (= decreasing delta): reg_norm_sq decreases, data_deviance increases
    for w in scan.points.windows(2) {
        // w[0].delta < w[1].delta => w[0].tau > w[1].tau
        assert!(
            w[0].reg_norm_sq <= w[1].reg_norm_sq + 1e-8,
            "reg_norm_sq should increase with delta: {} vs {}",
            w[0].reg_norm_sq,
            w[1].reg_norm_sq
        );
        assert!(
            w[0].data_deviance + 1e-6 >= w[1].data_deviance,
            "data_deviance should decrease with delta: {} vs {}",
            w[0].data_deviance,
            w[1].data_deviance
        );
    }

    // 2. Bias closure checks
    // (a) Unregularized: zero bias for arbitrary bumpy truth spectrum
    let bumpy = [0.8, 1.8, 0.6, 1.3];
    let b_unreg = bias_test(&base, &cfg, &bumpy, &hep_combine::quiet).unwrap();
    assert_close(
        b_unreg.max_abs_bias,
        0.0,
        1e-5,
        0.0,
        "unregularized Asimov bias == 0",
    );

    // (b) 2nd-order regularized on LINEAR truth spectrum: zero curvature => zero bias!
    let linear_truth = [0.7, 0.9, 1.1, 1.3];
    let cfg_reg = UnfoldConfig::new(pois.clone(), RegOrder::Second, Some(0.2));
    let b_lin = bias_test(&base, &cfg_reg, &linear_truth, &hep_combine::quiet).unwrap();
    assert_close(
        b_lin.max_abs_bias,
        0.0,
        1e-5,
        0.0,
        "2nd-order kernel linear truth bias == 0",
    );

    // (c) 2nd-order regularized on bumpy truth: nonzero bias that shrinks as delta grows
    let b_strong = bias_test(
        &base,
        &UnfoldConfig::new(pois.clone(), RegOrder::Second, Some(0.1)),
        &bumpy,
        &hep_combine::quiet,
    )
    .unwrap();
    let b_weak = bias_test(
        &base,
        &UnfoldConfig::new(pois.clone(), RegOrder::Second, Some(0.5)),
        &bumpy,
        &hep_combine::quiet,
    )
    .unwrap();
    assert!(b_strong.rms_bias > b_weak.rms_bias && b_weak.rms_bias > 1e-4);

    // 3. Non-uniform bin widths: linear ramp in physical x-centers has ZERO 2nd-order penalty!
    // Widths [1, 2, 4, 3] => centers [0.5, 2.0, 5.0, 8.5]
    let widths = vec![1.0, 2.0, 4.0, 3.0];
    let centers = [0.5_f64, 2.0, 5.0, 8.5];
    let linear_in_x: Vec<f64> = centers.iter().map(|&x| 0.5 + 0.1 * x).collect();
    let cfg_nu = UnfoldConfig {
        truth_pois: pois.clone(),
        reg_order: RegOrder::Second,
        delta: Some(0.15),
        allow_negative: true,
        bin_widths: Some(widths),
    };
    let b_nu = bias_test(&base, &cfg_nu, &linear_in_x, &hep_combine::quiet).unwrap();
    assert_close(
        b_nu.max_abs_bias,
        0.0,
        1e-5,
        0.0,
        "non-uniform 2nd-order linear ramp zero bias",
    );
    assert_close(
        b_nu.result.reg_norm_sq,
        0.0,
        1e-10,
        0.0,
        "non-uniform 2nd-order linear ramp zero norm",
    );

    // 4. Zeroth and First order regularization
    let r0 = unfold(
        &base,
        &UnfoldConfig::new(pois.clone(), RegOrder::Zeroth, Some(0.5)),
        &hep_combine::quiet,
    )
    .unwrap();
    let r1 = unfold(
        &base,
        &UnfoldConfig::new(pois.clone(), RegOrder::First, Some(0.3)),
        &hep_combine::quiet,
    )
    .unwrap();
    assert!(r0.fit.converged && r1.fit.converged);
    // `REV-PHYS-09.1`: Zeroth-order ridge pulls SM-normalized POIs toward 1.0 (not 0.0).
    let dist_unreg: f64 = scan
        .unregularized
        .values
        .iter()
        .map(|v| (v - 1.0).powi(2))
        .sum();
    let dist_r0: f64 = r0.values.iter().map(|v| (v - 1.0).powi(2)).sum();
    assert!(
        dist_r0 < dist_unreg,
        "zeroth-order ridge should pull toward 1.0: dist_r0={dist_r0} vs dist_unreg={dist_unreg}"
    );
    assert!(
        r0.values.iter().sum::<f64>() > scan.unregularized.values.iter().sum::<f64>(),
        "unregularized sum (3.52 < 4.0) should increase toward 4.0 under ridge toward 1.0"
    );

    // 5. Idempotency of build_unfolding_model
    let m_once = build_unfolding_model(&base, &cfg_reg).unwrap();
    let m_twice = build_unfolding_model(&m_once, &cfg_reg).unwrap();
    assert_eq!(
        m_once.formula_constraints.len(),
        m_twice.formula_constraints.len()
    );

    // 6. Migration matrix (column-normalized response vs row-normalized purity)
    let mm = migration_matrix(&base, &pois, None).unwrap();
    for c in 0..4 {
        let col_sum: f64 = (0..4).map(|r| mm.response[(r, c)]).sum();
        assert_close(col_sum, 1.0, 1e-12, 0.0, "response column sum == 1");
    }
    for r in 0..4 {
        let row_sum: f64 = (0..4).map(|c| mm.purity[(r, c)]).sum();
        assert_close(row_sum, 1.0, 1e-12, 0.0, "purity row sum == 1");
    }
    assert!(mm.condition_number > 1.0 && mm.condition_number.is_finite());
}

// ===========================================================================
// 8. Channel Masking & Per-Bin Transfer Factors / ABCD (with Combine Oracle)
// ===========================================================================

#[test]
fn channel_masking_matches_live_combine_oracle() {
    // Live Combine oracle (cascades-combine with `shapes * * FAKE` + `--channel-masks`):
    // ORACLE_MASK_SR_FAKE: [('norm_bkg', 0.409584, 0.467115)]
    let card = "\
imax 2
jmax 1
kmax 1
bin          SR   CR
observation  200  110
bin          SR   SR   CR   CR
process      sig  bkg  sig  bkg
process      0    1    0    1
rate         20   100  0    100
norm_bkg lnN -    1.20 -    1.20
";
    let mut m = model_from_card(card);
    let parsed = parse_channel_masks("mask_SR=1").unwrap();
    let touched = apply_channel_masks(&mut m, &parsed).unwrap();
    assert_eq!(touched, 1);
    assert_eq!(masked_bin_count(&m), 1);
    assert_eq!(masked_channels(&m), vec!["SR"]);

    let res = fit(&m, &[("r".into(), 1.0)], None, &hep_combine::quiet).unwrap();
    assert!(res.converged);
    assert_close(
        res.values[0],
        0.409584,
        1e-3,
        0.0,
        "masked norm_bkg val vs Combine",
    );
    assert_close(
        res.errors[0],
        0.467115,
        2e-3,
        0.0,
        "masked norm_bkg err vs Combine",
    );

    // Unmask using plain channel name and confirm unknown channel errors
    apply_channel_masks(&mut m, &[("SR".into(), false)]).unwrap();
    assert_eq!(masked_bin_count(&m), 0);
    assert!(apply_channel_masks(&mut m, &[("nonexistent".into(), true)]).is_err());
}

#[test]
fn abcd_single_bin_matches_live_combine_oracle() {
    // Live Combine oracle (cascades-combine):
    // ORACLE_ABCD: [('lumi', 0.00132, 0.994457), ('nA', 100.036464, 9.94455), ('nB', 77.117272, 9.539277),
    //               ('nC', 60.012912, 7.701991), ('nc', 0.000197, 0.994433), ('r', 1.437374, 0.682729)]
    let card = "\
imax 4
jmax 1
kmax 2
bin          A    B    C    D
observation  100  80   60   75
bin          A    A    B    B    C    C    D    D
process      sig  bkg  sig  bkg  sig  bkg  sig  bkg
process      0    1    0    1    0    1    0    1
rate         0    1    2    1    0    1    20   1
lumi lnN     1.05 -    1.05 -    1.05 -    1.05 -
nc   lnN     -    -    -    -    -    -    -    1.05
";
    let base = model_from_card(card);
    let spec = AbcdSpec::d_from_abc(
        "bkg",
        RegionTarget::channel("A"),
        RegionTarget::channel("B"),
        RegionTarget::channel("C"),
        RegionTarget::channel("D"),
    );
    let (m, summary) = build_abcd_model(&base, &spec).unwrap();
    assert_eq!(summary.n_bins, 1);
    assert_eq!(summary.linked_cells, 1);
    assert_eq!(summary.bin_params.len(), 3);
    assert_analytic_grad_matches_fd(&m, &m.initial, 1e-6, 1e-6);

    let res = fit(&m, &[], None, &hep_combine::quiet).unwrap();
    assert!(res.converged, "ABCD fit failed: {}", res.message);
    let get = |nm: &str| {
        let i = res.names.iter().position(|n| n == nm).unwrap();
        (res.values[i], res.errors[i])
    };
    let (r, e_r) = get("r");
    let (nb, e_nb) = get("abcd_cr1_bin_0");
    let (nc, e_nc) = get("abcd_cr2_bin_0");
    let (na, e_na) = get("abcd_crd_bin_0");
    // Exact closed-form MLE of 4-equation ABCD system with CR signal contamination:
    // nA = 100, nC = 60, nB + 2*r = 80, (nB * nC / nA) + 20*r = 75 => r = 27/18.8 = 1.43617021
    let r_exact = 27.0 / 18.8;
    let nb_exact = 80.0 - 2.0 * r_exact;
    assert_close(r, r_exact, 1e-5, 0.0, "ABCD r vs exact analytic MLE");
    assert_close(na, 100.0, 1e-4, 0.0, "ABCD nA vs exact analytic MLE");
    assert_close(nb, nb_exact, 1e-4, 0.0, "ABCD nB vs exact analytic MLE");
    assert_close(nc, 60.0, 1e-4, 0.0, "ABCD nC vs exact analytic MLE");
    // Also cross-check against Combine Minuit2 oracle (within Minuit2 default EDM tolerance)
    assert_close(r, 1.437374, 2e-3, 0.0, "ABCD r vs Combine");
    assert_close(e_r, 0.682729, 8e-3, 0.0, "ABCD r err vs Combine");
    assert_close(na, 100.036464, 5e-2, 0.0, "ABCD nA vs Combine");
    assert_close(e_na, 9.944550, 8e-2, 0.0, "ABCD nA err vs Combine");
    assert_close(nb, 77.117272, 2e-2, 0.0, "ABCD nB vs Combine");
    assert_close(e_nb, 9.539277, 8e-2, 0.0, "ABCD nB err vs Combine");
    assert_close(nc, 60.012912, 2e-2, 0.0, "ABCD nC vs Combine");
    assert_close(e_nc, 7.701991, 8e-2, 0.0, "ABCD nC err vs Combine");
}

#[test]
fn abcd_multibin_toml_json_nonclosure_and_zero_count_no_nan() {
    // 2-bin 4-region ABCD with non-closure kappa(theta) AND a zero-observed CR bin stress test!
    let card = "\
imax 8
jmax 1
kmax 0
bin          A0   A1   B0   B1   C0   C1   D0   D1
observation  200  0    100  20   80   15   60   5
bin          A0  A0  A1  A1  B0  B0  B1  B1  C0  C0  C1  C1  D0  D0  D1  D1
process      sig bkg sig bkg sig bkg sig bkg sig bkg sig bkg sig bkg sig bkg
process      0   1   0   1   0   1   0   1   0   1   0   1   0   1   0   1
rate         0   1   0   1   0   1   0   1   0   1   0   1   20  1   5   1
";
    let toml_spec = r#"
process = "bkg"
region_a = ["A0", "A1"]
region_b = ["B0", "B1"]
region_c = ["C0", "C1"]
region_d = ["D0", "D1"]
sr_region = "D"
param_prefix = "qcd"
kappa_exprs = ["exp(0.05 * nc_syst)", "exp(0.10 * nc_syst)"]
min_yield = 1.0e-4

[[extra_param]]
name = "nc_syst"
initial = 0.0
mean = 0.0
sigma = 1.0
"#;
    let spec = AbcdSpec::from_toml(toml_spec).unwrap();
    let mut m = model_from_card(card);
    let summary = apply_abcd(&mut m, &spec).unwrap();
    assert_eq!(summary.n_bins, 2);
    assert_eq!(summary.linked_cells, 2);
    assert_eq!(summary.extra_params, vec!["nc_syst"]);

    // Even when bin A1 has obs=0 and denominator approaches min_yield, NLL and grad are finite (NO 0/0 NaN!)
    let mut p_edge = m.initial.clone();
    p_edge[m.index("qcd_crd_bin_1").unwrap()] = 1.0e-4;
    let (nll_edge, grad_edge) = m.nll_and_grad(&p_edge);
    assert!(nll_edge.is_finite(), "edge NLL must not be NaN/Inf");
    assert!(
        grad_edge.iter().all(|g| g.is_finite()),
        "edge grad must not be NaN/Inf"
    );

    // Verify interior analytic gradients and fit convergence
    let mut p_mid = m.initial.clone();
    p_mid[m.index("qcd_crd_bin_1").unwrap()] = 10.0;
    p_mid[m.index("nc_syst").unwrap()] = 0.2;
    assert_analytic_grad_matches_fd(&m, &p_mid, 1e-6, 1e-6);

    let res = fit(&m, &[], Some(&p_mid), &hep_combine::quiet).unwrap();
    assert!(
        res.converged,
        "2-bin ABCD with 0-obs CR bin failed: {}",
        res.message
    );
}

#[test]
fn transfer_factors_cr_to_sr_with_parametric_nuisances_and_automcstats() {
    // 3-bin CR -> SR transfer model loaded from JSON, with correlated Gaussian TF nuisances
    // AND Barlow-Beeston-lite autoMCStats active on the signal process in the SAME channel!
    let card = "\
imax 6
jmax 1
kmax 0
bin          CR0  CR1  CR2  SR0  SR1  SR2
observation  100  200  150  70   135  85
bin          CR0 CR0 CR1 CR1 CR2 CR2 SR0 SR0 SR1 SR1 SR2 SR2
process      sig bkg sig bkg sig bkg sig bkg sig bkg sig bkg
process      0   1   0   1   0   1   0   1   0   1   0   1
rate         0   100 0   200 0   150 20  50  35  100 10  75
";
    let json_spec = r#"{
      "process": "bkg",
      "base_region": ["CR0", "CR1", "CR2"],
      "param_prefix": "zjets",
      "extra_params": [
        {"name": "tf_eff", "initial": 0.0, "mean": 0.0, "sigma": 1.0},
        {"name": "tf_acc", "initial": 0.0, "mean": 0.0, "sigma": 1.0}
      ],
      "targets": [
        {
          "region": ["SR0", "SR1", "SR2"],
          "transfer_exprs": [
            "0.5 * (1.02 ^ tf_eff) * (1.03 ^ tf_acc)",
            "0.5 * (1.02 ^ tf_eff) * (1.03 ^ tf_acc)",
            "0.5 * (1.02 ^ tf_eff) * (1.03 ^ tf_acc)"
          ]
        }
      ]
    }"#;
    let spec = TransferRegionSpec::from_json(json_spec).unwrap();
    let mut m = model_from_card(card);
    // Simulate active Barlow-Beeston-lite autoMCStats on SR bins (signal has 10% MC stat error)
    for b in 3..6 {
        m.bb[b] = true;
    }
    for c in 0..m.cells.len() {
        if m.is_signal[c] {
            m.structure_mut().rel_err[c] = 0.10;
        } else {
            m.structure_mut().rel_err[c] = 0.05; // should be cleared to 0 on data-driven bkg by apply_transfer_factors!
        }
    }

    let summary = apply_transfer_factors(&mut m, &spec).unwrap();
    assert_eq!(summary.n_bins, 3);
    assert_eq!(summary.linked_cells, 3);
    assert_eq!(
        summary.bin_params,
        vec!["zjets_bin_0", "zjets_bin_1", "zjets_bin_2"]
    );
    assert_eq!(summary.extra_params, vec!["tf_eff", "tf_acc"]);

    // Verify data-driven bkg rel_err cleared while signal autoMCStats rel_err preserved!
    for c in 0..m.cells.len() {
        if m.cells[c].1 == "bkg" {
            assert_eq!(m.rel_err[c], 0.0);
        } else {
            assert_eq!(m.rel_err[c], 0.10);
        }
        if m.cells[c].1 == "bkg" && m.cells[c].0.starts_with("SR") {
            assert!(matches!(m.cell_yield_scale[c], YieldScale::Expr(_)));
        }
    }

    // Exact yields at nominal (r=1, tf_eff=0, tf_acc=0):
    // SR0 = 20 + 0.5*100 = 70 == obs, SR1 = 35 + 0.5*200 = 135 == obs, SR2 = 10 + 0.5*150 = 85 == obs!
    let mut p_test = m.initial.clone();
    p_test[m.index("tf_eff").unwrap()] = 0.4;
    p_test[m.index("tf_acc").unwrap()] = -0.3;
    assert_analytic_grad_matches_fd(&m, &p_test, 1e-6, 1e-5);

    // Fit recovers exact truth (r = 1.0, zjets_bin = [100, 200, 150], tf_eff = 0, tf_acc = 0)
    let res = fit(&m, &[], None, &hep_combine::quiet).unwrap();
    assert!(
        res.converged,
        "CR->SR transfer + autoMCStats fit failed: {}",
        res.message
    );
    let r_hat = res.values[res.names.iter().position(|n| n == "r").unwrap()];
    let b0 = res.values[res.names.iter().position(|n| n == "zjets_bin_0").unwrap()];
    let b1 = res.values[res.names.iter().position(|n| n == "zjets_bin_1").unwrap()];
    let b2 = res.values[res.names.iter().position(|n| n == "zjets_bin_2").unwrap()];
    assert_close(r_hat, 1.0, 1e-4, 0.0, "CR->SR r closure");
    assert_close(b0, 100.0, 1e-3, 0.0, "CR->SR bin 0 closure");
    assert_close(b1, 200.0, 1e-3, 0.0, "CR->SR bin 1 closure");
    assert_close(b2, 150.0, 1e-3, 0.0, "CR->SR bin 2 closure");

    // Also test TransferParamSpec constructors
    let tp_u = TransferParamSpec::unconstrained("u", 1.0, (0.0, 5.0));
    let tp_g = TransferParamSpec::gaussian("g", 0.0, 1.0);
    assert!(tp_u.constraint.is_none());
    assert_eq!(tp_g.constraint, Some((0.0, 1.0, 1.0)));
}
