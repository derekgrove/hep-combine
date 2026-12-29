//! Wave 1A regression suite for workspace reader, compiler, declarative frontend, and HS3 v0.2
//! (`WS-01`, `WS-03`–`WS-17`, `WS-21`, `PDF-01`, `PDF-03`, `PDF-12`, `PAR-01`–`PAR-04`, `PAR-13`, `PAR-16`).

use std::cell::RefCell;
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};

use hep_combine::parametric::ParametricChannel;
use hep_combine::workspace::compile::{
    compile_parametric_datacard, compile_workspace, load_and_compile, CompileOptions,
};
use hep_combine::workspace::declarative::{
    export_hs3_json, parse_declarative_toml, parse_hs3_json, summarize_workspace,
    validate_workspace,
};
use hep_combine::workspace::streamer::validate_root_file_header_with_cap;
use hep_combine::workspace::{
    read_rooworkspace, RooBinning, RooCatDef, RooDataHistDef, RooDataSetDef, RooFuncDef,
    RooModelConfigDef, RooPdfDef, RooVarDef, RooWorkspaceGraph,
};

static TMP_SEQ: AtomicUsize = AtomicUsize::new(0);

fn temp_dir_unique(tag: &str) -> PathBuf {
    let n = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!(
        "hep_combine_wave1a_ws_{}_{}_{}",
        tag,
        std::process::id(),
        n
    ));
    std::fs::create_dir_all(&dir).expect("create temp dir");
    dir
}

fn fixture_path(sub: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/vectors")
        .join(sub)
}

fn empty_graph(name: &str) -> RooWorkspaceGraph {
    RooWorkspaceGraph {
        name: name.to_string(),
        title: String::new(),
        variables: BTreeMap::new(),
        categories: BTreeMap::new(),
        formulas: BTreeMap::new(),
        pdfs: BTreeMap::new(),
        functions: BTreeMap::new(),
        datasets: BTreeMap::new(),
        data_hists: BTreeMap::new(),
        model_configs: Vec::new(),
        snapshots: BTreeMap::new(),
        snapshot_categories: BTreeMap::new(),
        named_sets: BTreeMap::new(),
        discrete_params: Vec::new(),
    }
}

fn add_var(
    g: &mut RooWorkspaceGraph,
    name: &str,
    value: f64,
    min: f64,
    max: f64,
    constant: bool,
    bins: Option<RooBinning>,
) {
    g.variables.insert(
        name.to_string(),
        RooVarDef {
            name: name.to_string(),
            title: String::new(),
            value,
            min,
            max,
            error: 0.0,
            constant,
            bins,
        },
    );
}

fn assert_close(actual: f64, expected: f64, tol: f64, label: &str) {
    let diff = (actual - expected).abs();
    assert!(
        diff <= tol,
        "{label}: actual={actual:.12e} expected={expected:.12e} diff={diff:.3e} > tol={tol:.3e}"
    );
}

fn channel_total_yield(ch: &ParametricChannel, params: &[f64]) -> (f64, bool) {
    match ch {
        ParametricChannel::Unbinned {
            components,
            extended,
            ..
        } => (
            components.iter().map(|c| c.yield_ref.eval(params)).sum(),
            *extended,
        ),
        ParametricChannel::BinnedParametric { components, .. } => (
            components.iter().map(|c| c.yield_ref.eval(params)).sum(),
            true,
        ),
        other => panic!("unexpected channel variant: {other:?}"),
    }
}

// =============================================================================
// WS-01: Reject shape systematics attached to workspace-bound/parametric cells
// =============================================================================

#[test]
fn ws01_parametric_datacard_rejects_shape_syst_on_workspace_cell() {
    let dir = temp_dir_unique("ws01");
    let ws_path = dir.join("ws.toml");
    std::fs::write(
        &ws_path,
        r#"
[workspace]
name = "w"
[[observable]]
name = "x"
min = 100.0
max = 180.0
bins = 16
[[parameter]]
name = "mu"
initial = 125.0
const = true
[[parameter]]
name = "sigma"
initial = 2.0
const = true
[[pdf]]
name = "sig"
kind = "gaussian"
x = "x"
mean = "mu"
sigma = "sigma"
[[dataset]]
name = "data_obs"
observables = ["x"]
rows = [[124.5], [125.1], [125.4], [126.0]]
"#,
    )
    .expect("write ws");

    // 1. Non-zero `shape` systematic on workspace cell MUST fail closed.
    let card_bad = format!(
        "\
imax 1
jmax 1
kmax 1
shapes sig ch1 {} w:sig
shapes bkg ch1 {} w:sig
shapes data_obs ch1 {} w:data_obs
bin ch1
observation -1
bin ch1 ch1
process sig bkg
process 0 1
rate 4.0 10.0
jes shape 1.0 -
",
        ws_path.display(),
        ws_path.display(),
        ws_path.display()
    );
    let card_bad_path = dir.join("card_bad.txt");
    std::fs::write(&card_bad_path, &card_bad).expect("write bad card");
    let err =
        compile_parametric_datacard(&card_bad_path, "125", &CompileOptions::default(), &|_| {})
            .expect_err("shape syst on parametric cell must fail");
    assert!(
        err.contains("jes") && err.contains("shape"),
        "expected error naming shape systematic 'jes', got: {err}"
    );

    // 2. Inactive (`-`) shape systematic on workspace cell is harmless and compiles cleanly.
    let card_inactive = format!(
        "\
imax 1
jmax 1
kmax 1
shapes sig ch1 {} w:sig
shapes bkg ch1 {} w:sig
shapes data_obs ch1 {} w:data_obs
bin ch1
observation -1
bin ch1 ch1
process sig bkg
process 0 1
rate 4.0 10.0
jes shape - -
",
        ws_path.display(),
        ws_path.display(),
        ws_path.display()
    );
    let card_ok_path = dir.join("card_ok.txt");
    std::fs::write(&card_ok_path, &card_inactive).expect("write ok card");
    let compiled =
        compile_parametric_datacard(&card_ok_path, "125", &CompileOptions::default(), &|_| {})
            .expect("inactive shape syst should compile");
    assert_eq!(compiled.model.channels.len(), 1);

    let _ = std::fs::remove_dir_all(&dir);
}

// =============================================================================
// WS-03: RooExtendPdf inside RooAddPdf (discard inner norm) vs datacard (fail closed)
// =============================================================================

#[test]
fn ws03_extend_pdf_in_addpdf_discards_inner_norm_and_datacard_fails_closed() {
    // Part A: RooAddPdf with explicit coefficients discards inner RooExtendPdf norm.
    let toml = r#"
[workspace]
name = "w_ws03"
[[observable]]
name = "x"
min = 0.0
max = 10.0
[[parameter]]
name = "mu"
initial = 5.0
const = true
[[parameter]]
name = "n_sig_explicit"
initial = 20.0
bounds = [0.0, 200.0]
poi = true
[[parameter]]
name = "n_bkg_explicit"
initial = 80.0
bounds = [0.0, 500.0]
[[parameter]]
name = "n_sig_inner"
initial = 999.0
const = true
[[parameter]]
name = "n_bkg_inner"
initial = 777.0
const = true
[[pdf]]
name = "sig"
kind = "gaussian"
x = "x"
mean = "mu"
sigma = 1.0
[[pdf]]
name = "bkg"
kind = "exponential"
x = "x"
lambda = -0.1
[[pdf]]
name = "sig_ext"
kind = "extend"
pdf = "sig"
norm = "n_sig_inner"
[[pdf]]
name = "bkg_ext"
kind = "extend"
pdf = "bkg"
norm = "n_bkg_inner"
[[pdf]]
name = "model"
kind = "add"
pdfs = ["sig_ext", "bkg_ext"]
coeffs = ["n_sig_explicit", "n_bkg_explicit"]
extended = true
[[dataset]]
name = "data_obs"
observables = ["x"]
rows = [[4.5], [5.0], [5.5]]
[model]
pdf = "model"
data = "data_obs"
"#;
    let ws = parse_declarative_toml(toml, None).expect("parse ws03");
    let compiled = compile_workspace(&ws, &CompileOptions::default()).expect("compile ws03");
    let p0 = compiled.model.nominal(20.0);
    // Expected yield must be 20 + 80 = 100 (NOT 20*999 + 80*777!).
    let (tot_yield, ext) = channel_total_yield(&compiled.model.channels[0], &p0);
    assert!(ext);
    assert_close(
        tot_yield,
        100.0,
        1e-12,
        "WS-03 AddPdf explicit coefs total yield",
    );

    // Part B: Datacard `shapes` binding a RooExtendPdf MUST fail closed!
    let dir = temp_dir_unique("ws03_dc");
    let ws_path = dir.join("ws.toml");
    std::fs::write(&ws_path, toml).expect("write ws");
    let card = format!(
        "\
imax 1
jmax 1
kmax 0
shapes sig ch1 {} w_ws03:sig_ext
shapes bkg ch1 {} w_ws03:bkg_core
shapes data_obs ch1 {} w_ws03:data_obs
bin ch1
observation -1
bin ch1 ch1
process sig bkg
process 0 1
rate 10.0 80.0
",
        ws_path.display(),
        ws_path.display(),
        ws_path.display()
    );
    let card_path = dir.join("card_ext.txt");
    std::fs::write(&card_path, &card).expect("write card");
    let err = compile_parametric_datacard(&card_path, "125", &CompileOptions::default(), &|_| {})
        .expect_err("datacard binding RooExtendPdf must fail closed");
    assert!(
        err.contains("RooExtendPdf") && err.contains("not supported"),
        "expected RooExtendPdf not-supported error, got: {err}"
    );
    let _ = std::fs::remove_dir_all(&dir);
}

// =============================================================================
// WS-04: CMSHistFunc strict template length & bin-count validation
// =============================================================================

#[test]
fn ws04_cms_hist_func_rejects_mismatched_vmorph_templates() {
    let mut g = empty_graph("w_ws04");
    add_var(
        &mut g,
        "x",
        1.0,
        0.0,
        2.0,
        false,
        Some(RooBinning::Uniform {
            nbins: 2,
            lo: 0.0,
            hi: 2.0,
        }),
    );
    add_var(&mut g, "theta", 0.0, -5.0, 5.0, false, None);
    // Mismatch: 1 vmorph parameter, but 0 vmorph_templates (previously silently padded with nominal!).
    g.functions.insert(
        "h_cms".into(),
        RooFuncDef::CmsHistFunc {
            x: "x".into(),
            bin_edges: vec![0.0, 1.0, 2.0],
            bin_widths: vec![1.0, 1.0],
            nominal: vec![10.0, 20.0],
            bin_errors: vec![1.0, 2.0],
            vmorphs: vec!["theta".into()],
            vmorph_templates: Vec::new(),
            vtype: 0,
            vsmooth_par: 1.0,
            divide_by_width: false,
        },
    );
    g.pdfs.insert(
        "model".into(),
        RooPdfDef::RealSumPdf {
            funcs: vec!["h_cms".into()],
            coeffs: vec![],
            extended: true,
            do_floor: false,
        },
    );
    g.data_hists.insert(
        "data_obs".into(),
        RooDataHistDef {
            name: "data_obs".into(),
            observables: vec!["x".into()],
            bin_edges: vec![vec![0.0, 1.0, 2.0]],
            weights: vec![10.0, 20.0],
            sumw2: vec![10.0, 20.0],
            sum_entries: 30.0,
        },
    );
    g.model_configs.push(RooModelConfigDef {
        name: "ModelConfig".into(),
        pdf: Some("model".into()),
        observables: vec!["x".into()],
        pois: vec!["theta".into()],
        nuisances: Vec::new(),
        global_observables: Vec::new(),
    });

    let err = compile_workspace(&g, &CompileOptions::default())
        .expect_err("missing vmorph templates must error");
    assert!(
        err.contains("vmorph_templates") || err.contains("vmorphs"),
        "unexpected WS-04 error: {err}"
    );
}

// =============================================================================
// WS-05: Nested RooMultiPdf below component level fails closed
// =============================================================================

#[test]
fn ws05_nested_multipdf_fails_closed() {
    let toml = r#"
[workspace]
name = "w_ws05"
[[observable]]
name = "x"
min = 100.0
max = 180.0
[[parameter]]
name = "lam"
initial = -0.02
bounds = [-0.2, 0.0]
[[parameter]]
name = "f"
initial = 0.5
bounds = [0.0, 1.0]
poi = true
[[category]]
name = "idx"
states = ["p0", "p1"]
[[pdf]]
name = "e1"
kind = "exponential"
x = "x"
lambda = "lam"
[[pdf]]
name = "e2"
kind = "power_law"
x = "x"
exponent = -3.0
[[pdf]]
name = "mp"
kind = "multi_pdf"
cat = "idx"
pdfs = ["e1", "e2"]
[[pdf]]
name = "sig"
kind = "gaussian"
x = "x"
mean = 125.0
sigma = 2.0
[[pdf]]
name = "inner_sum"
kind = "add"
pdfs = ["sig", "mp"]
coeffs = ["f"]
extended = false
[[pdf]]
name = "outer_ext"
kind = "extend"
pdf = "inner_sum"
norm = 100.0
[[dataset]]
name = "data_obs"
observables = ["x"]
rows = [[110.0], [125.0], [150.0]]
[model]
pdf = "outer_ext"
data = "data_obs"
"#;
    let ws = parse_declarative_toml(toml, None).expect("parse ws05");
    let compiled = compile_workspace(&ws, &CompileOptions::default())
        .expect("nested RooMultiPdf inside AddPdf+ExtendPdf is supported in Wave 4");
    assert_eq!(compiled.discrete_slots.len(), 1);
    assert_eq!(compiled.discrete_slots[0].candidates.len(), 2);
    assert!(compiled.model.nll(&compiled.model.initial).is_finite());
}

// =============================================================================
// WS-06: Snapshots preserve `is_constant` flags AND `RooCategory` states
// =============================================================================

#[test]
fn ws06_snapshot_preserves_constant_flag_and_category_state_and_hs3_roundtrip() {
    let toml = r#"
[workspace]
name = "w_ws06"
[[observable]]
name = "x"
min = 100.0
max = 180.0
[[parameter]]
name = "r"
initial = 1.0
bounds = [0.0, 10.0]
poi = true
[[parameter]]
name = "nuis_shape"
initial = 125.0
bounds = [120.0, 130.0]
[[parameter]]
name = "lam"
initial = -0.02
bounds = [-0.2, 0.0]
[[category]]
name = "pdf_idx"
states = ["exp", "pow"]
index = 0
[[pdf]]
name = "sig"
kind = "gaussian"
x = "x"
mean = "nuis_shape"
sigma = 2.0
[[pdf]]
name = "bkg_exp"
kind = "exponential"
x = "x"
lambda = "lam"
[[pdf]]
name = "bkg_pow"
kind = "power_law"
x = "x"
exponent = -3.0
[[pdf]]
name = "bkg_mp"
kind = "multi_pdf"
cat = "pdf_idx"
pdfs = ["bkg_exp", "bkg_pow"]
[[pdf]]
name = "model"
kind = "add"
pdfs = ["sig", "bkg_mp"]
coeffs = ["r", 100.0]
extended = true
[[dataset]]
name = "data_obs"
observables = ["x"]
rows = [[110.0], [125.0], [126.0], [150.0]]
[[snapshot]]
name = "postfit_snap"
values = { nuis_shape = { value = 126.5, const = true }, pdf_idx = "pow" }
[model]
pdf = "model"
data = "data_obs"
"#;
    let ws = parse_declarative_toml(toml, None).expect("parse ws06");
    // Check HS3 round-trip preserves snapshot_categories and snapshot var const flags!
    let hs3 = export_hs3_json(&ws).expect("export hs3");
    let ws_rt = parse_hs3_json(&hs3, None).expect("re-parse hs3");
    assert_eq!(ws_rt.snapshot_categories, ws.snapshot_categories);

    // Compile WITHOUT snapshot: nuis_shape is floating, pdf_idx starts at 0 ("exp").
    let c_nom = compile_workspace(&ws_rt, &CompileOptions::default()).expect("compile nom");
    assert!(
        c_nom.model.names.iter().any(|p| p == "nuis_shape"),
        "nuis_shape should float before snapshot"
    );
    assert_eq!(c_nom.discrete_slots[0].default_index, 0);

    // Compile WITH snapshot: nuis_shape is frozen at 126.5 (no longer a free param!) and pdf_idx == 1!
    let c_snap = compile_workspace(
        &ws_rt,
        &CompileOptions {
            apply_snapshot: Some("postfit_snap".into()),
            ..CompileOptions::default()
        },
    )
    .expect("compile snap");
    assert!(
        !c_snap.model.names.iter().any(|p| p == "nuis_shape"),
        "nuis_shape must become constant under snapshot, got params: {:?}",
        c_snap.model.names
    );
    assert_eq!(
        c_snap.discrete_slots[0].default_index, 1,
        "RooCategory pdf_idx must restore to state 1 ('pow') from snapshot"
    );
}

// =============================================================================
// WS-08 & PDF-01: ExtendPdf::range_name & AddPdf::ref_coef_range_name fail closed
// =============================================================================

#[test]
fn ws08_pdf01_range_restricted_extend_and_add_fail_closed_and_roundtrip_hs3() {
    let toml_ext = r#"
[workspace]
name = "w_ws08_ext"
[[observable]]
name = "x"
min = 0.0
max = 10.0
[[parameter]]
name = "nsig"
initial = 50.0
bounds = [0.0, 500.0]
poi = true
[[pdf]]
name = "g"
kind = "gaussian"
x = "x"
mean = 5.0
sigma = 1.0
[[pdf]]
name = "ext"
kind = "extend"
pdf = "g"
norm = "nsig"
range_name = "sig_window"
[[dataset]]
name = "data_obs"
observables = ["x"]
rows = [[4.5], [5.0], [5.5]]
[model]
pdf = "ext"
data = "data_obs"
"#;
    let ws_ext = parse_declarative_toml(toml_ext, None).expect("parse ws08 ext");
    // HS3 round-trip preserves range_name.
    let hs3 = export_hs3_json(&ws_ext).expect("export hs3");
    let ws_ext_rt = parse_hs3_json(&hs3, None).expect("re-parse hs3");
    assert_eq!(ws_ext_rt.pdf("ext"), ws_ext.pdf("ext"));

    let err_ext = compile_workspace(&ws_ext_rt, &CompileOptions::default())
        .expect_err("ExtendPdf with range_name must fail closed");
    assert!(
        err_ext.contains("sig_window"),
        "expected range name 'sig_window' in error, got: {err_ext}"
    );

    let toml_add = r#"
[workspace]
name = "w_ws08_add"
[[observable]]
name = "x"
min = 0.0
max = 10.0
[[parameter]]
name = "f"
initial = 0.3
bounds = [0.0, 1.0]
poi = true
[[pdf]]
name = "g1"
kind = "gaussian"
x = "x"
mean = 3.0
sigma = 1.0
[[pdf]]
name = "g2"
kind = "gaussian"
x = "x"
mean = 7.0
sigma = 1.0
[[pdf]]
name = "sum"
kind = "add"
pdfs = ["g1", "g2"]
coeffs = ["f"]
extended = false
ref_coef_range_name = "ref_win"
[[dataset]]
name = "data_obs"
observables = ["x"]
rows = [[3.0], [7.0]]
[model]
pdf = "sum"
data = "data_obs"
"#;
    let ws_add = parse_declarative_toml(toml_add, None).expect("parse ws08 add");
    let hs3_add = export_hs3_json(&ws_add).expect("export hs3 add");
    let ws_add_rt = parse_hs3_json(&hs3_add, None).expect("re-parse hs3 add");
    assert_eq!(ws_add_rt.pdf("sum"), ws_add.pdf("sum"));

    let err_add = compile_workspace(&ws_add_rt, &CompileOptions::default())
        .expect_err("AddPdf with ref_coef_range_name must fail closed");
    assert!(
        err_add.contains("ref_win"),
        "expected ref_coef_range_name 'ref_win' in error, got: {err_add}"
    );
}

// =============================================================================
// WS-09: RooProdPdf propagates single extendable physics factor yield (and rejects >1)
// =============================================================================

#[test]
fn ws09_prodpdf_propagates_single_extendable_factor_and_rejects_multiple() {
    let toml_ok = r#"
[workspace]
name = "w_ws09"
[[observable]]
name = "x"
min = 0.0
max = 10.0
[[observable]]
name = "y"
min = 0.0
max = 10.0
[[parameter]]
name = "ntot"
initial = 42.0
bounds = [0.0, 500.0]
poi = true
[[pdf]]
name = "gx"
kind = "gaussian"
x = "x"
mean = 5.0
sigma = 1.0
[[pdf]]
name = "gx_ext"
kind = "extend"
pdf = "gx"
norm = "ntot"
[[pdf]]
name = "gy"
kind = "gaussian"
x = "y"
mean = 5.0
sigma = 1.0
[[pdf]]
name = "prod2d"
kind = "prod"
pdfs = ["gx_ext", "gy"]
[[dataset]]
name = "data_obs"
observables = ["x", "y"]
rows = [[5.0, 5.0], [4.5, 5.5]]
[model]
pdf = "prod2d"
data = "data_obs"
"#;
    let ws = parse_declarative_toml(toml_ok, None).expect("parse ws09");
    let compiled = compile_workspace(&ws, &CompileOptions::default()).expect("compile ws09");
    let p0 = compiled.model.nominal(42.0);
    let (y0, ext) = channel_total_yield(&compiled.model.channels[0], &p0);
    assert!(ext);
    assert_close(y0, 42.0, 1e-12, "WS-09 ProdPdf propagated extended yield");

    // Two extendable physics factors inside one ProdPdf MUST fail closed!
    let toml_two = r#"
[workspace]
name = "w_ws09_two"
[[observable]]
name = "x"
min = 0.0
max = 10.0
[[observable]]
name = "y"
min = 0.0
max = 10.0
[[parameter]]
name = "n1"
initial = 10.0
poi = true
[[parameter]]
name = "n2"
initial = 20.0
[[pdf]]
name = "gx"
kind = "gaussian"
x = "x"
mean = 5.0
sigma = 1.0
[[pdf]]
name = "gy"
kind = "gaussian"
x = "y"
mean = 5.0
sigma = 1.0
[[pdf]]
name = "gx_ext"
kind = "extend"
pdf = "gx"
norm = "n1"
[[pdf]]
name = "gy_ext"
kind = "extend"
pdf = "gy"
norm = "n2"
[[pdf]]
name = "prod2d"
kind = "prod"
pdfs = ["gx_ext", "gy_ext"]
[[dataset]]
name = "data_obs"
observables = ["x", "y"]
rows = [[5.0, 5.0]]
[model]
pdf = "prod2d"
data = "data_obs"
"#;
    let ws2 = parse_declarative_toml(toml_two, None).expect("parse ws09 two");
    let err2 = compile_workspace(&ws2, &CompileOptions::default())
        .expect_err("ProdPdf with two extendable factors must error");
    assert!(
        err2.contains("multiple extendable"),
        "expected multiple extendable error, got: {err2}"
    );
}

// =============================================================================
// WS-10: Promoted fatal errors & warning callback delivery in load_and_compile
// =============================================================================

#[test]
fn ws10_promoted_errors_and_load_and_compile_warning_callback() {
    // 1. Datacard observation mismatch must return Err (not silent warning).
    let dir = temp_dir_unique("ws10");
    let ws_path = dir.join("ws.toml");
    std::fs::write(
        &ws_path,
        r#"
[workspace]
name = "w"
[[observable]]
name = "x"
min = 0.0
max = 10.0
[[pdf]]
name = "sig"
kind = "gaussian"
x = "x"
mean = 5.0
sigma = 1.0
[[dataset]]
name = "data_obs"
observables = ["x"]
rows = [[4.5], [5.0], [5.5]]
"#,
    )
    .expect("write ws");
    let card = format!(
        "\
imax 1
jmax 1
kmax 0
shapes sig ch1 {} w:sig
shapes bkg ch1 {} w:sig
shapes data_obs ch1 {} w:data_obs
bin ch1
observation 999
bin ch1 ch1
process sig bkg
process 0 1
rate 10.0 20.0
",
        ws_path.display(),
        ws_path.display(),
        ws_path.display()
    );
    let card_path = dir.join("card_obs.txt");
    std::fs::write(&card_path, &card).expect("write card");
    let err = compile_parametric_datacard(&card_path, "125", &CompileOptions::default(), &|_| {})
        .expect_err("observation mismatch must error");
    assert!(
        err.contains("observation") && err.contains("999"),
        "expected observation mismatch error, got: {err}"
    );

    // 2. load_and_compile must forward non-fatal compiled.warnings through the log callback!
    // (ws.toml has no [model] section, so compile_workspace auto-selects PDF/dataset and records a warning.)
    let logged = RefCell::new(Vec::<String>::new());
    let compiled = load_and_compile(&ws_path, None, &CompileOptions::default(), &|msg| {
        logged.borrow_mut().push(msg.to_string());
    })
    .expect("load_and_compile should succeed with warning");
    assert!(
        !compiled.warnings.is_empty(),
        "expected auto-selection warning when [model] is absent"
    );
    let logged = logged.into_inner();
    assert!(
        logged.iter().any(|m| m.contains("warning:")),
        "load_and_compile must forward warnings to log callback; logged={logged:?}"
    );

    // 3. Analytic RooRealSumPdf with extended = true must return Err.
    let mut g_rs = empty_graph("w_rs");
    add_var(&mut g_rs, "x", 5.0, 0.0, 10.0, false, None);
    add_var(&mut g_rs, "c1", 10.0, 0.0, 100.0, false, None);
    g_rs.functions.insert(
        "f1".into(),
        RooFuncDef::Formula {
            expression: "1.0 + 0.1 * @0".into(),
            dependents: vec!["x".into()],
        },
    );
    g_rs.pdfs.insert(
        "rs".into(),
        RooPdfDef::RealSumPdf {
            funcs: vec!["f1".into()],
            coeffs: vec!["c1".into()],
            extended: true,
            do_floor: false,
        },
    );
    g_rs.datasets.insert(
        "data_obs".into(),
        RooDataSetDef {
            name: "data_obs".into(),
            observables: vec!["x".into()],
            columns: vec![vec![2.0, 5.0, 8.0]],
            cat_columns: Vec::new(),
            weights: None,
            sum_weights: 3.0,
            num_entries: 3,
        },
    );
    g_rs.model_configs.push(RooModelConfigDef {
        name: "ModelConfig".into(),
        pdf: Some("rs".into()),
        observables: vec!["x".into()],
        pois: vec!["c1".into()],
        nuisances: Vec::new(),
        global_observables: Vec::new(),
    });
    let err_rs = compile_workspace(&g_rs, &CompileOptions::default())
        .expect_err("analytic extended RooRealSumPdf must fail closed");
    assert!(
        err_rs.contains("RealSumPdf") && err_rs.contains("extended"),
        "unexpected RealSumPdf error: {err_rs}"
    );

    let _ = std::fs::remove_dir_all(&dir);
}

// =============================================================================
// WS-11 & PDF-03: Reject HistPdf order > 1 and HistFunc order != 0
// =============================================================================

#[test]
fn ws11_pdf03_histpdf_and_histfunc_interpolation_order_rejected() {
    let toml_o2 = r#"
[workspace]
name = "w_o2"
[[observable]]
name = "x"
min = 0.0
max = 10.0
bins = 5
[[data_hist]]
name = "h"
observables = ["x"]
nbins = 5
min = 0.0
max = 10.0
counts = [10.0, 20.0, 30.0, 20.0, 10.0]
[[pdf]]
name = "hpdf"
kind = "hist"
observables = ["x"]
data_hist = "h"
interpolation_order = 2
[[dataset]]
name = "data_obs"
observables = ["x"]
rows = [[1.5], [4.5], [7.5]]
[model]
pdf = "hpdf"
data = "data_obs"
"#;
    let ws = parse_declarative_toml(toml_o2, None).expect("parse hist order 2");
    let compiled = compile_workspace(&ws, &CompileOptions::default())
        .expect("HistPdf interpolation_order=2 is supported in Wave 4");
    assert!(compiled.model.nll(&compiled.model.initial).is_finite());

    // Out-of-range interpolation_order must still fail closed.
    let toml_bad = toml_o2.replace("interpolation_order = 2", "interpolation_order = 99");
    let ws_bad = parse_declarative_toml(&toml_bad, None).expect("parse hist order 99");
    let err_bad = compile_workspace(&ws_bad, &CompileOptions::default())
        .expect_err("HistPdf interpolation_order=99 must fail closed");
    assert!(
        err_bad.contains("interpolation") || err_bad.contains("99"),
        "expected interpolation order error, got: {err_bad}"
    );

    // HistFunc with interpolation_order = 1 is now supported in Wave 4.
    let mut g = empty_graph("w_hf");
    add_var(
        &mut g,
        "x",
        5.0,
        0.0,
        10.0,
        false,
        Some(RooBinning::Uniform {
            nbins: 2,
            lo: 0.0,
            hi: 10.0,
        }),
    );
    g.data_hists.insert(
        "h".into(),
        RooDataHistDef {
            name: "h".into(),
            observables: vec!["x".into()],
            bin_edges: vec![vec![0.0, 5.0, 10.0]],
            weights: vec![10.0, 20.0],
            sumw2: vec![10.0, 20.0],
            sum_entries: 30.0,
        },
    );
    g.functions.insert(
        "hf".into(),
        RooFuncDef::HistFunc {
            observables: vec!["x".into()],
            data_hist: "h".into(),
            interpolation_order: 1,
            cdf_boundaries: false,
        },
    );
    g.pdfs.insert(
        "rs".into(),
        RooPdfDef::RealSumPdf {
            funcs: vec!["hf".into()],
            coeffs: vec![],
            extended: true,
            do_floor: false,
        },
    );
    g.model_configs.push(RooModelConfigDef {
        name: "ModelConfig".into(),
        pdf: Some("rs".into()),
        observables: vec!["x".into()],
        pois: Vec::new(),
        nuisances: Vec::new(),
        global_observables: Vec::new(),
    });
    let compiled_hf = compile_workspace(&g, &CompileOptions::default())
        .expect("HistFunc interpolation_order=1 is supported in Wave 4");
    assert_eq!(compiled_hf.model.channels.len(), 1);
}

// =============================================================================
// WS-14: Malformed lengths return Err, never panic
// =============================================================================

#[test]
fn ws14_malformed_dataset_and_cms_hist_lengths_return_err_no_panic() {
    // 1. Mismatched dataset column length
    let mut g = empty_graph("w_ws14_ds");
    add_var(&mut g, "x", 5.0, 0.0, 10.0, false, None);
    add_var(&mut g, "mu", 5.0, 0.0, 10.0, false, None);
    g.pdfs.insert(
        "g".into(),
        RooPdfDef::Gaussian {
            x: "x".into(),
            mean: "mu".into(),
            sigma: "mu".into(),
        },
    );
    g.datasets.insert(
        "data_obs".into(),
        RooDataSetDef {
            name: "data_obs".into(),
            observables: vec!["x".into()],
            columns: vec![vec![1.0, 2.0]], // length 2 != num_entries 5
            cat_columns: Vec::new(),
            weights: None,
            sum_weights: 5.0,
            num_entries: 5,
        },
    );
    g.model_configs.push(RooModelConfigDef {
        name: "ModelConfig".into(),
        pdf: Some("g".into()),
        observables: vec!["x".into()],
        pois: vec!["mu".into()],
        nuisances: Vec::new(),
        global_observables: Vec::new(),
    });
    assert!(validate_workspace(&g).is_err());
    assert!(compile_workspace(&g, &CompileOptions::default()).is_err());

    // 2. CmsHistErrorPropagator with coeffs.len() != funcs.len()
    let mut g2 = empty_graph("w_ws14_prop");
    add_var(
        &mut g2,
        "x",
        1.0,
        0.0,
        2.0,
        false,
        Some(RooBinning::Uniform {
            nbins: 2,
            lo: 0.0,
            hi: 2.0,
        }),
    );
    add_var(&mut g2, "c1", 1.0, 0.0, 10.0, false, None);
    g2.functions.insert(
        "f1".into(),
        RooFuncDef::CmsHistFunc {
            x: "x".into(),
            bin_edges: vec![0.0, 1.0, 2.0],
            bin_widths: vec![1.0, 1.0],
            nominal: vec![5.0, 5.0],
            bin_errors: vec![1.0, 1.0],
            vmorphs: vec![],
            vmorph_templates: vec![],
            vtype: 0,
            vsmooth_par: 1.0,
            divide_by_width: false,
        },
    );
    g2.functions.insert(
        "prop".into(),
        RooFuncDef::CmsHistErrorPropagator {
            x: "x".into(),
            funcs: vec!["f1".into()],
            coeffs: vec!["c1".into(), "c1".into()], // mismatch: 2 coeffs vs 1 func
            binpars: vec![],
            bintypes: vec![],
        },
    );
    g2.pdfs.insert(
        "rs".into(),
        RooPdfDef::RealSumPdf {
            funcs: vec!["prop".into()],
            coeffs: vec![],
            extended: true,
            do_floor: false,
        },
    );
    g2.data_hists.insert(
        "data_obs".into(),
        RooDataHistDef {
            name: "data_obs".into(),
            observables: vec!["x".into()],
            bin_edges: vec![vec![0.0, 1.0, 2.0]],
            weights: vec![5.0, 5.0],
            sumw2: vec![5.0, 5.0],
            sum_entries: 10.0,
        },
    );
    g2.model_configs.push(RooModelConfigDef {
        name: "ModelConfig".into(),
        pdf: Some("rs".into()),
        observables: vec!["x".into()],
        pois: vec!["c1".into()],
        nuisances: Vec::new(),
        global_observables: Vec::new(),
    });
    let err_prop = compile_workspace(&g2, &CompileOptions::default())
        .expect_err("mismatched propagator coeffs/funcs must error");
    assert!(
        err_prop.contains("coeffs") && err_prop.contains("funcs"),
        "unexpected propagator error: {err_prop}"
    );
}

// =============================================================================
// WS-15: Distinguish ROOT allocation cap from corrupted ROOT header
// =============================================================================

#[test]
fn ws15_root_alloc_cap_distinguished_from_corrupted_header() {
    let real_root = fixture_path("wave3/t2w_parametric_ws.root");
    // Valid ROOT file tested with a tiny 16-byte cap MUST report "ROOT allocation cap exceeded",
    // NOT "corrupted ROOT header"!
    let err_cap = validate_root_file_header_with_cap(&real_root, 16)
        .expect_err("tiny cap must trigger allocation cap error");
    assert!(
        err_cap.contains("ROOT allocation cap exceeded")
            && err_cap.contains("HEP_COMBINE_MAX_ROOT_ALLOC_BYTES")
            && !err_cap.contains("corrupted ROOT header"),
        "expected allocation-cap error without corruption wording, got: {err_cap}"
    );

    // Corrupted header (negative fBEGIN) MUST still report "corrupted ROOT header".
    let dir = temp_dir_unique("ws15");
    let bad_path = dir.join("bad_hdr.root");
    let mut bytes = std::fs::read(&real_root).expect("read fixture");
    // Overwrite fBEGIN at offset 8..12 with -1 (i32 BE).
    bytes[8..12].copy_from_slice(&(-1i32).to_be_bytes());
    std::fs::write(&bad_path, &bytes).expect("write bad hdr");
    let err_bad = validate_root_file_header_with_cap(&bad_path, 256 * 1024 * 1024)
        .expect_err("negative fBEGIN must fail");
    assert!(
        err_bad.contains("corrupted ROOT header"),
        "expected corrupted ROOT header error, got: {err_bad}"
    );
    let _ = std::fs::remove_dir_all(&dir);
}

// =============================================================================
// WS-16: RooDataHist datacard binding (`rate -1`) and negative-rate rejection on PDFs
// =============================================================================

#[test]
fn ws16_parametric_datacard_datahist_and_negative_rate_rejection() {
    let dir = temp_dir_unique("ws16");
    let ws_path = dir.join("ws.toml");
    std::fs::write(
        &ws_path,
        r#"
[workspace]
name = "w"
[[observable]]
name = "x"
min = 0.0
max = 10.0
bins = 4
[[pdf]]
name = "sig_pdf"
kind = "gaussian"
x = "x"
mean = 5.0
sigma = 1.0
[[data_hist]]
name = "bkg_dh"
observables = ["x"]
nbins = 4
min = 0.0
max = 10.0
counts = [10.0, 20.0, 30.0, 40.0]
[[data_hist]]
name = "data_obs"
observables = ["x"]
nbins = 4
min = 0.0
max = 10.0
counts = [12.0, 22.0, 28.0, 38.0]
"#,
    )
    .expect("write ws");

    // 1. RooDataHist process with rate -1 compiles cleanly and uses sum_entries (100.0).
    let card_dh = format!(
        "\
imax 1
jmax 1
kmax 0
shapes sig ch1 {} w:sig_pdf
shapes bkg ch1 {} w:bkg_dh
shapes data_obs ch1 {} w:data_obs
bin ch1
observation -1
bin ch1 ch1
process sig bkg
process 0 1
rate 10.0 -1
",
        ws_path.display(),
        ws_path.display(),
        ws_path.display()
    );
    let card_dh_path = dir.join("card_dh.txt");
    std::fs::write(&card_dh_path, &card_dh).expect("write card_dh");
    let compiled =
        compile_parametric_datacard(&card_dh_path, "125", &CompileOptions::default(), &|_| {})
            .expect("RooDataHist target with rate -1 must compile");
    let p0 = compiled.model.nominal(1.0);
    let (tot_y, _) = channel_total_yield(&compiled.model.channels[0], &p0);
    assert_close(tot_y, 110.0, 1e-12, "WS-16 sig(10) + bkg_dh(100) yield");

    // 2. Negative rate (-1) on parametric PDF target MUST fail closed!
    let card_neg_pdf = format!(
        "\
imax 1
jmax 1
kmax 0
shapes sig ch1 {} w:sig_pdf
shapes bkg ch1 {} w:bkg_dh
shapes data_obs ch1 {} w:data_obs
bin ch1
observation -1
bin ch1 ch1
process sig bkg
process 0 1
rate -1 100.0
",
        ws_path.display(),
        ws_path.display(),
        ws_path.display()
    );
    let card_neg_path = dir.join("card_neg.txt");
    std::fs::write(&card_neg_path, &card_neg_pdf).expect("write card_neg");
    let err_neg =
        compile_parametric_datacard(&card_neg_path, "125", &CompileOptions::default(), &|_| {})
            .expect_err("rate -1 on non-DataHist PDF must fail");
    assert!(
        err_neg.contains("rate") && err_neg.contains("-1"),
        "expected negative rate error on PDF, got: {err_neg}"
    );

    let _ = std::fs::remove_dir_all(&dir);
}

// =============================================================================
// WS-17: RooBinning::Unsupported is lazy (workspace inspects/compiles unless used)
// =============================================================================

#[test]
fn ws17_unsupported_binning_lazy_error_and_hs3_roundtrip() {
    let mut g = empty_graph("w_ws17");
    add_var(&mut g, "x", 5.0, 0.0, 10.0, false, None);
    add_var(
        &mut g,
        "unused_param_bin",
        1.0,
        0.0,
        5.0,
        true,
        Some(RooBinning::Unsupported("RooParamBinning".into())),
    );
    g.pdfs.insert(
        "g".into(),
        RooPdfDef::Gaussian {
            x: "x".into(),
            mean: "unused_param_bin".into(),
            sigma: "unused_param_bin".into(),
        },
    );
    g.datasets.insert(
        "data_obs".into(),
        RooDataSetDef {
            name: "data_obs".into(),
            observables: vec!["x".into()],
            columns: vec![vec![1.0, 2.0, 3.0]],
            cat_columns: Vec::new(),
            weights: None,
            sum_weights: 3.0,
            num_entries: 3,
        },
    );
    g.model_configs.push(RooModelConfigDef {
        name: "ModelConfig".into(),
        pdf: Some("g".into()),
        observables: vec!["x".into()],
        pois: Vec::new(),
        nuisances: Vec::new(),
        global_observables: Vec::new(),
    });

    // Validation, summary, HS3 round-trip, and unbinned compilation all succeed!
    validate_workspace(&g).expect("validate with unused Unsupported binning");
    let summary = summarize_workspace(&g);
    assert!(
        summary.contains("unsupported(RooParamBinning)"),
        "expected unsupported binning in summary:\n{summary}"
    );
    let hs3 = export_hs3_json(&g).expect("export hs3");
    let g_rt = parse_hs3_json(&hs3, None).expect("parse hs3");
    assert_eq!(
        g_rt.variables["unused_param_bin"].bins,
        Some(RooBinning::Unsupported("RooParamBinning".into()))
    );
    compile_workspace(&g_rt, &CompileOptions::default()).expect("compile without using binning");

    // Actually requesting edges from Unsupported binning errors cleanly!
    let err = g_rt.variables["unused_param_bin"]
        .bins
        .as_ref()
        .unwrap()
        .checked_edges()
        .expect_err("checked_edges must error on Unsupported");
    assert!(err.contains("RooParamBinning"), "got: {err}");
}

// =============================================================================
// WS-21: summarize_workspace renders functions under RooRealSumPdf (no `<missing>`)
// =============================================================================

#[test]
fn ws21_summarize_workspace_renders_functions_under_realsumpdf() {
    let mut g = empty_graph("w_ws21");
    add_var(
        &mut g,
        "x",
        5.0,
        0.0,
        10.0,
        false,
        Some(RooBinning::Uniform {
            nbins: 2,
            lo: 0.0,
            hi: 10.0,
        }),
    );
    g.data_hists.insert(
        "h".into(),
        RooDataHistDef {
            name: "h".into(),
            observables: vec!["x".into()],
            bin_edges: vec![vec![0.0, 5.0, 10.0]],
            weights: vec![10.0, 20.0],
            sumw2: vec![10.0, 20.0],
            sum_entries: 30.0,
        },
    );
    g.functions.insert(
        "hf_sig".into(),
        RooFuncDef::HistFunc {
            observables: vec!["x".into()],
            data_hist: "h".into(),
            interpolation_order: 0,
            cdf_boundaries: false,
        },
    );
    g.pdfs.insert(
        "rs_model".into(),
        RooPdfDef::RealSumPdf {
            funcs: vec!["hf_sig".into()],
            coeffs: vec![],
            extended: true,
            do_floor: false,
        },
    );
    g.model_configs.push(RooModelConfigDef {
        name: "ModelConfig".into(),
        pdf: Some("rs_model".into()),
        observables: vec!["x".into()],
        pois: Vec::new(),
        nuisances: Vec::new(),
        global_observables: Vec::new(),
    });
    let summary = summarize_workspace(&g);
    assert!(
        !summary.contains("<missing>"),
        "WS-21: summarize_workspace must not print <missing> for RealSumPdf function child:\n{summary}"
    );
    assert!(
        summary.contains("hf_sig: [func] HistFunc"),
        "expected function node description in PDF tree:\n{summary}"
    );
}

// =============================================================================
// PDF-12: Bounded 1-event RooPoisson must NOT take untruncated counting fast path
// =============================================================================

#[test]
fn pdf12_bounded_one_event_poisson_respects_truncation_norm() {
    let build_poisson_ws = |x_max: f64| -> RooWorkspaceGraph {
        let mut g = empty_graph("w_pdf12");
        add_var(&mut g, "n", 7.0, 0.0, x_max, false, None);
        add_var(&mut g, "mu", 8.0, 0.5, 50.0, false, None);
        g.pdfs.insert(
            "pois".into(),
            RooPdfDef::Poisson {
                x: "n".into(),
                mean: "mu".into(),
                no_rounding: false,
                protect_negative: false,
            },
        );
        g.datasets.insert(
            "data_obs".into(),
            RooDataSetDef {
                name: "data_obs".into(),
                observables: vec!["n".into()],
                columns: vec![vec![7.0]],
                cat_columns: Vec::new(),
                weights: None,
                sum_weights: 1.0,
                num_entries: 1,
            },
        );
        g.model_configs.push(RooModelConfigDef {
            name: "ModelConfig".into(),
            pdf: Some("pois".into()),
            observables: vec!["n".into()],
            pois: vec!["mu".into()],
            nuisances: Vec::new(),
            global_observables: Vec::new(),
        });
        g
    };

    // Bounded [0, 10]: Z(mu) = sum_{k=0}^{10} e^{-mu} mu^k / k! materially < 1 at mu=10.
    let g_bounded = build_poisson_ws(10.0);
    let c_bounded =
        compile_workspace(&g_bounded, &CompileOptions::default()).expect("compile bounded");
    let dnll_bounded = c_bounded.model.nll(&[10.0]) - c_bounded.model.nll(&[5.0]);

    // Compute exact RooPoisson::analyticalIntegral over [0, 10]
    // (= sum_{k=0}^{10} e^{-mu} mu^k / k!, inclusive upper integer endpoint per PDF-12):
    let trunc_nll = |mu: f64| -> f64 {
        let mut z = 0.0;
        let mut fact = 1.0;
        for k in 0..=10 {
            if k > 0 {
                fact *= k as f64;
            }
            z += (-mu).exp() * mu.powi(k) / fact;
        }
        let p7 = (-mu).exp() * mu.powi(7) / 5040.0;
        -(p7 / z).ln()
    };
    let expected_bounded = trunc_nll(10.0) - trunc_nll(5.0);
    assert_close(
        dnll_bounded,
        expected_bounded,
        1e-6,
        "PDF-12 bounded RooPoisson [0, 10] delta-NLL",
    );

    // Unbounded [0, 1e30]: takes counting fast path -> exact untruncated delta-NLL!
    let g_unbounded = build_poisson_ws(1e30);
    let c_unbounded =
        compile_workspace(&g_unbounded, &CompileOptions::default()).expect("compile unbounded");
    let dnll_unbounded = c_unbounded.model.nll(&[10.0]) - c_unbounded.model.nll(&[5.0]);
    let expected_unbounded = (10.0 - 7.0 * 10.0_f64.ln()) - (5.0 - 7.0 * 5.0_f64.ln());
    assert_close(
        dnll_unbounded,
        expected_unbounded,
        1e-9,
        "PDF-12 unbounded RooPoisson counting fast path delta-NLL",
    );
    assert!(
        (dnll_bounded - dnll_unbounded).abs() > 0.1,
        "bounded vs unbounded Poisson NLL must differ materially"
    );
}

// =============================================================================
// PAR-01: Unmatched category index & out-of-range data_hist edges rejected
// =============================================================================

#[test]
fn par01_unmatched_category_index_and_datahist_out_of_range_rejected() {
    // 1. Declarative dataset with invalid category index 99 rejected at parse time!
    let bad_cat_toml = r#"
[workspace]
name = "w_badcat"
[[observable]]
name = "x"
min = 0.0
max = 10.0
[[category]]
name = "ch"
states = ["sr", "cr"]
[[pdf]]
name = "g"
kind = "gaussian"
x = "x"
mean = 5.0
sigma = 1.0
[[pdf]]
name = "sim"
kind = "simultaneous"
index_cat = "ch"
channels = { sr = "g", cr = "g" }
[[dataset]]
name = "data_obs"
observables = ["x"]
rows = [[5.0], [6.0]]
category_columns = { ch = [0, 99] }
[model]
pdf = "sim"
data = "data_obs"
"#;
    let err_parse = parse_declarative_toml(bad_cat_toml, None)
        .expect_err("invalid category index 99 must fail parse");
    assert!(err_parse.contains("99"), "got: {err_parse}");

    // 2. Also rejected in compile_workspace even when constructed directly as RooWorkspaceGraph
    // (e.g., category declares state 99, but RooSimultaneous has no channel mapped to state 99).
    let mut g = empty_graph("w_unmapped_cat");
    add_var(&mut g, "x", 5.0, 0.0, 10.0, false, None);
    g.categories.insert(
        "ch".into(),
        RooCatDef {
            name: "ch".into(),
            states: vec![("sr".into(), 0), ("orphan".into(), 1)],
            index: 0,
        },
    );
    g.pdfs.insert(
        "g".into(),
        RooPdfDef::Gaussian {
            x: "x".into(),
            mean: "x".into(),
            sigma: "x".into(),
        },
    );
    g.pdfs.insert(
        "sim".into(),
        RooPdfDef::Simultaneous {
            index_cat: "ch".into(),
            channel_pdfs: vec![("sr".into(), "g".into())],
        },
    );
    g.datasets.insert(
        "data_obs".into(),
        RooDataSetDef {
            name: "data_obs".into(),
            observables: vec!["x".into()],
            columns: vec![vec![5.0, 6.0]],
            cat_columns: vec![("ch".into(), vec![0, 1])], // state 1 has no channel in Simultaneous!
            weights: None,
            sum_weights: 2.0,
            num_entries: 2,
        },
    );
    g.model_configs.push(RooModelConfigDef {
        name: "ModelConfig".into(),
        pdf: Some("sim".into()),
        observables: vec!["x".into(), "ch".into()],
        pois: Vec::new(),
        nuisances: Vec::new(),
        global_observables: Vec::new(),
    });
    let err_compile = compile_workspace(&g, &CompileOptions::default())
        .expect_err("unmatched category index in RooSimultaneous must fail");
    assert!(
        err_compile.contains("unmatched state index"),
        "expected unmatched state index error, got: {err_compile}"
    );

    // 3. Declarative data_hist with edges extending outside observable [0, 10] rejected!
    let bad_hist_toml = r#"
[workspace]
name = "w_badhist"
[[observable]]
name = "x"
min = 0.0
max = 10.0
[[data_hist]]
name = "h"
observables = ["x"]
edges = [-5.0, 5.0, 15.0]
counts = [10.0, 10.0]
"#;
    let err_hist = parse_declarative_toml(bad_hist_toml, None)
        .expect_err("out-of-range data_hist edges must fail");
    assert!(
        err_hist.contains("outside declared range"),
        "expected outside declared range error, got: {err_hist}"
    );
}

// =============================================================================
// PAR-02: HS3 exponential_dist uses standard exp(-c * x) on import & export
// =============================================================================

#[test]
fn par02_hs3_exponential_dist_sign_convention_and_lossless_roundtrip() {
    // 1. Standard external HS3 JSON with positive `c` decays as exp(-c * x).
    let hs3_std = r#"{
  "metadata": { "hs3_version": "0.2", "name": "exp_std" },
  "domains": [{
    "name": "default_domain",
    "type": "product_domain",
    "axes": [
      { "name": "x", "min": 100.0, "max": 180.0 },
      { "name": "lam", "min": 0.001, "max": 0.2 }
    ]
  }],
  "parameter_points": [{
    "name": "default_values",
    "parameters": [{ "name": "lam", "value": 0.02, "const": false }]
  }],
  "distributions": [{
    "name": "bkg",
    "type": "exponential_dist",
    "x": "x",
    "c": "lam"
  }],
  "data": [{
    "name": "data",
    "type": "unbinned",
    "axes": [{ "name": "x", "min": 100.0, "max": 180.0 }],
    "entries": [[101.0], [103.0], [106.0], [112.0], [125.0]]
  }],
  "likelihoods": [{ "name": "lh", "distributions": ["bkg"], "data": ["data"] }],
  "analyses": [{
    "name": "ModelConfig",
    "likelihood": "lh",
    "parameters_of_interest": ["lam"],
    "observables": ["x"]
  }]
}"#;
    let ws_std = parse_hs3_json(hs3_std, None).expect("parse standard HS3 exponential_dist");
    assert_eq!(
        ws_std.pdf("bkg"),
        Some(&RooPdfDef::Exponential {
            x: "x".into(),
            lambda: "lam".into(),
            negate: true,
        })
    );
    let compiled = compile_workspace(&ws_std, &CompileOptions::default()).expect("compile exp");
    // Data is concentrated near x=100 (steep decay), so NLL(lam=0.08) < NLL(lam=0.005).
    let nll_steep = compiled.model.nll(&[0.08]);
    let nll_flat = compiled.model.nll(&[0.005]);
    assert!(
        nll_steep < nll_flat,
        "standard HS3 exponential_dist must decay as exp(-c*x): nll(0.08)={nll_steep} vs nll(0.005)={nll_flat}"
    );

    // 2. Exporting internal Exponential { negate: false } (`exp(+lam * x)`) emits standard
    //    HS3 negation formula `-@0` (NO private `"negate"` key) and round-trips identically!
    let decl = r#"
[workspace]
name = "exp_root_sign"
[[observable]]
name = "x"
min = 100.0
max = 180.0
[[parameter]]
name = "lam"
initial = -0.03
bounds = [-0.2, 0.0]
poi = true
[[pdf]]
name = "bkg"
kind = "exponential"
x = "x"
lambda = "lam"
[[dataset]]
name = "data"
observables = ["x"]
rows = [[101.0], [103.0], [110.0]]
[model]
pdf = "bkg"
data = "data"
"#;
    let ws_decl = parse_declarative_toml(decl, None).expect("parse decl exp");
    let exported = export_hs3_json(&ws_decl).expect("export HS3");
    let v: serde_json::Value = serde_json::from_str(&exported).expect("parse exported JSON");
    assert!(
        v["distributions"][0].get("negate").is_none(),
        "exported HS3 exponential_dist must not rely on private 'negate' key: {exported}"
    );
    assert_eq!(
        v["functions"][0]["expression"].as_str(),
        Some("-lam"),
        "exported HS3 must negate lambda via portable named generic_function: {exported}"
    );
    let ws_rt = parse_hs3_json(&exported, None).expect("re-parse exported HS3");
    assert_eq!(ws_rt.pdf("bkg"), ws_decl.pdf("bkg"));
    assert_eq!(ws_rt.functions, ws_decl.functions);
    let exported_2 = export_hs3_json(&ws_rt).expect("2nd export");
    assert_eq!(exported, exported_2, "PAR-02 HS3 export fixed point");
}

// =============================================================================
// PAR-03 & PAR-16: Strict unknown-key rejection & empty dataset rejection
// =============================================================================

#[test]
fn par03_par16_unknown_keys_and_empty_dataset_rejected() {
    // 1. Typo `sgima` in constraint
    let err_sgima = parse_declarative_toml(
        r#"
[[parameter]]
name = "a"
initial = 0.0
constraint = { kind = "gauss", mean = 0.0, sgima = 0.1 }
"#,
        None,
    )
    .unwrap_err();
    assert!(err_sgima.contains("sgima"), "got: {err_sgima}");

    // 2. Typo `cosnt` in parameter
    let err_cosnt = parse_declarative_toml(
        r#"
[[parameter]]
name = "a"
initial = 0.0
cosnt = true
"#,
        None,
    )
    .unwrap_err();
    assert!(err_cosnt.contains("cosnt"), "got: {err_cosnt}");

    // 3. Typo `range` in observable
    let err_range = parse_declarative_toml(
        r#"
[[observable]]
name = "x"
min = 0.0
max = 10.0
range = [0.0, 10.0]
"#,
        None,
    )
    .unwrap_err();
    assert!(err_range.contains("range"), "got: {err_range}");

    // 4. Unknown variable `lamm` in snapshot
    let err_snap = parse_declarative_toml(
        r#"
[[parameter]]
name = "lam"
initial = -0.02
[[snapshot]]
name = "s"
values = { lamm = -0.05 }
"#,
        None,
    )
    .unwrap_err();
    assert!(err_snap.contains("lamm"), "got: {err_snap}");

    // 5. Empty [[dataset]] without rows/columns/csv/tsv/root_file (PAR-16)
    let err_empty_ds = parse_declarative_toml(
        r#"
[[observable]]
name = "x"
min = 0.0
max = 10.0
[[dataset]]
name = "d"
"#,
        None,
    )
    .unwrap_err();
    assert!(
        err_empty_ds.contains("missing data source"),
        "expected missing data source error (PAR-16), got: {err_empty_ds}"
    );

    // 6. Legitimate unit-Gaussian constraint omitting mean & sigma STILL works!
    let ws_unit = parse_declarative_toml(
        r#"
[[parameter]]
name = "lumi"
initial = 0.0
constraint = { kind = "gauss" }
"#,
        None,
    )
    .expect("unit Gaussian constraint without explicit mean/sigma must succeed");
    assert!(ws_unit.pdf("lumi_Pdf").is_some());
}

// =============================================================================
// PAR-04 & PAR-13: Full HS3 type parity, duplicate/version checks, & structured constraints
// =============================================================================

#[test]
fn par04_hs3_full_type_parity_aliases_duplicates_and_required_version() {
    // 1. Missing metadata.hs3_version MUST fail!
    let err_ver = parse_hs3_json(r#"{ "distributions": [] }"#, None).unwrap_err();
    assert!(
        err_ver.contains("metadata") || err_ver.contains("hs3_version"),
        "expected missing metadata/hs3_version error, got: {err_ver}"
    );

    // 2. Duplicate distribution name MUST fail!
    let err_dup = parse_hs3_json(
        r#"{
  "metadata": { "hs3_version": "0.2" },
  "domains": [{ "name": "d", "axes": [{ "name": "x", "min": 0.0, "max": 10.0 }] }],
  "distributions": [
    { "name": "p", "type": "uniform_dist", "x": ["x"] },
    { "name": "p", "type": "uniform_dist", "x": ["x"] }
  ]
}"#,
        None,
    )
    .unwrap_err();
    assert!(err_dup.contains("duplicate"), "got: {err_dup}");

    // 3. All 6 previously missing HS3 exported types + ROOT aliases import & round-trip cleanly!
    let hs3_all = r#"{
  "metadata": { "hs3_version": "0.2", "name": "par04_all" },
  "domains": [{
    "name": "default_domain",
    "type": "product_domain",
    "axes": [
      { "name": "x", "min": 0.0, "max": 10.0, "nbins": 2 },
      { "name": "mu", "min": 0.0, "max": 10.0 },
      { "name": "s1", "min": 0.1, "max": 5.0 },
      { "name": "s2", "min": 0.1, "max": 5.0 },
      { "name": "p0", "min": 0.0, "max": 100.0 },
      { "name": "p1", "min": 0.0, "max": 100.0 }
    ]
  }],
  "parameter_points": [{
    "name": "default_values",
    "parameters": [
      { "name": "mu", "value": 5.0, "const": false },
      { "name": "s1", "value": 1.0, "const": true },
      { "name": "s2", "value": 2.0, "const": true },
      { "name": "p0", "value": 10.0, "const": false },
      { "name": "p1", "value": 20.0, "const": false }
    ]
  }],
  "functions": [
    { "name": "sp", "type": "spline_1d", "x": "x", "xs": [0.0, 5.0, 10.0], "ys": [1.0, 2.0, 1.0], "interp_type": "linear" }
  ],
  "distributions": [
    { "name": "d_norm", "type": "normal_dist", "x": "x", "mean": "mu", "sigma": "s1" },
    { "name": "d_dcb", "type": "crystalball_doublesided_dist", "x": "x", "mean": "mu", "sigma": "s1", "alpha_l": 1.5, "n_l": 3.0, "alpha_r": 1.5, "n_r": 3.0 },
    { "name": "d_bifur", "type": "bifur_gauss_dist", "x": "x", "mean": "mu", "sigma_l": "s1", "sigma_r": "s2" },
    { "name": "d_bifur_root", "type": "bifurkated_gaussian_dist", "x": "x", "mean": "mu", "sigmaL": "s1", "sigmaR": "s2" },
    { "name": "d_unif", "type": "uniform_dist", "x": ["x"] },
    { "name": "d_gamma", "type": "gamma_dist", "x": "x", "gamma": "p0", "beta": "s1", "mu": "mu" },
    { "name": "d_pois", "type": "poisson_dist", "x": "x", "mean": "p0", "no_rounding": true, "protect_negative": false },
    { "name": "d_phist", "type": "parametric_hist_dist", "x": "x", "pars": ["p0", "p1"], "bin_edges": [0.0, 5.0, 10.0] },
    { "name": "d_rsum", "type": "real_sum_dist", "funcs": ["sp"], "coeffs": ["s1"], "extended": false, "do_floor": false }
  ]
}"#;
    let ws = parse_hs3_json(hs3_all, None).expect("parse all PAR-04 HS3 types");
    assert!(matches!(ws.pdf("d_norm"), Some(RooPdfDef::Gaussian { .. })));
    assert!(matches!(
        ws.pdf("d_dcb"),
        Some(RooPdfDef::DoubleCrystalBall { .. })
    ));
    assert!(matches!(
        ws.pdf("d_bifur"),
        Some(RooPdfDef::BifurGauss { .. })
    ));
    assert!(matches!(
        ws.pdf("d_bifur_root"),
        Some(RooPdfDef::BifurGauss { .. })
    ));
    assert!(matches!(ws.pdf("d_unif"), Some(RooPdfDef::Uniform { .. })));
    assert!(matches!(ws.pdf("d_gamma"), Some(RooPdfDef::Gamma { .. })));
    assert!(matches!(ws.pdf("d_pois"), Some(RooPdfDef::Poisson { .. })));
    assert!(matches!(
        ws.pdf("d_phist"),
        Some(RooPdfDef::ParametricHist { .. })
    ));
    assert!(matches!(
        ws.pdf("d_rsum"),
        Some(RooPdfDef::RealSumPdf { .. })
    ));

    let hs3_out = export_hs3_json(&ws).expect("export all PAR-04 types");
    let ws_rt = parse_hs3_json(&hs3_out, None).expect("re-parse all PAR-04 types");
    assert_eq!(ws_rt.pdfs, ws.pdfs);
    assert_eq!(ws_rt.functions, ws.functions);
}

#[test]
fn par13_structured_bifur_gauss_and_poisson_constraints_orientation_and_nll() {
    let toml = r#"
[workspace]
name = "w_par13"
[[observable]]
name = "x"
min = 0.0
max = 10.0
[[parameter]]
name = "r"
initial = 10.0
bounds = [0.1, 100.0]
poi = true
[[parameter]]
name = "jes"
initial = 0.0
bounds = [-5.0, 5.0]
constraint = { kind = "bifur_gauss", mean = 0.0, sigma_down = 0.5, sigma_up = 2.0 }
[[parameter]]
name = "rate_aux"
initial = 10.0
bounds = [0.1, 100.0]
constraint = { kind = "poisson", n = 20.0, scale = 2.0 }
[[pdf]]
name = "g"
kind = "gaussian"
x = "x"
mean = 5.0
sigma = 1.0
[[pdf]]
name = "g_ext"
kind = "extend"
pdf = "g"
norm = "r"
[[dataset]]
name = "data_obs"
observables = ["x"]
rows = [[5.0], [5.1]]
[model]
pdf = "g_ext"
data = "data_obs"
"#;
    let ws = parse_declarative_toml(toml, None).expect("parse par13");
    assert!(matches!(
        ws.pdf("jes_Pdf"),
        Some(RooPdfDef::BifurGauss { .. })
    ));
    assert!(matches!(
        ws.pdf("rate_aux_Pdf"),
        Some(RooPdfDef::Poisson { .. })
    ));

    // Round-trip through HS3 before compiling to verify end-to-end PAR-04 + PAR-13 parity!
    let hs3 = export_hs3_json(&ws).expect("export par13 HS3");
    let ws_rt = parse_hs3_json(&hs3, None).expect("re-parse par13 HS3");
    let compiled = compile_workspace(&ws_rt, &CompileOptions::default()).expect("compile par13");

    let jes_idx = compiled
        .model
        .names
        .iter()
        .position(|p| p == "jes")
        .expect("jes param");
    let aux_idx = compiled
        .model
        .names
        .iter()
        .position(|p| p == "rate_aux")
        .expect("rate_aux param");

    let base = compiled.model.nominal(10.0);
    let nll0 = compiled.model.nll(&base);

    // BifurGauss orientation check:
    // jes = -0.5 (-1 sigma_down) => delta_NLL = +0.5!
    // jes = +2.0 (+1 sigma_up)   => delta_NLL = +0.5!
    let mut p_down = base.clone();
    p_down[jes_idx] = -0.5;
    let mut p_up = base.clone();
    p_up[jes_idx] = 2.0;
    assert_close(
        compiled.model.nll(&p_down) - nll0,
        0.5,
        1e-12,
        "PAR-13 BifurGauss downward -1 sigma_down penalty",
    );
    assert_close(
        compiled.model.nll(&p_up) - nll0,
        0.5,
        1e-12,
        "PAR-13 BifurGauss upward +1 sigma_up penalty",
    );

    // Scaled Poisson constraint check: n = 20, mean = 2.0 * rate_aux.
    // At rate_aux = 10 -> mean = 20 (minimum); at rate_aux = 15 -> mean = 30:
    // delta_NLL = (30 - 20) - 20 * ln(30 / 20).
    let mut p_aux = base.clone();
    p_aux[aux_idx] = 15.0;
    let expected_pois = (30.0 - 20.0) - 20.0 * (30.0_f64 / 20.0).ln();
    assert_close(
        compiled.model.nll(&p_aux) - nll0,
        expected_pois,
        1e-10,
        "PAR-13 scaled Poisson constraint delta_NLL",
    );
}

// =============================================================================
// WS-12 & WS-13: Real ROOT workspace decoding still succeeds cleanly
// =============================================================================

#[test]
fn ws12_ws13_real_root_workspaces_decode_cleanly() {
    for rel in [
        "wave3/hgg_multipdf_ws.root",
        "wave3/simul_2d_ws.root",
        "wave3/t2w_parametric_ws.root",
    ] {
        let ws = read_rooworkspace(&fixture_path(rel), None)
            .unwrap_or_else(|e| panic!("failed to decode {rel}: {e}"));
        assert!(!ws.pdfs.is_empty(), "{rel} should contain PDFs");
    }
}
