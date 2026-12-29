//! Offline verification of the declarative TOML/JSON + HS3 v0.2 workspace frontend (`G2.04`–`G2.06`).
//!
//! Verifies:
//! 1. Full declarative TOML & JSON parsing of an H->gammagamma `MultiPdf` workspace covering all
//!    analytic/composite PDFs, functions, constraints, inline/CSV/binned data, and exact TOML==JSON parity.
//! 2. Pure-Rust ROOT `TTree` loading from `tests/vectors/wave3/simul_2d_ws.root`.
//! 3. Lossless HS3 v0.2 round-trip on all 3 real binary `.root` fixtures (`hgg_multipdf_ws.root`,
//!    `simul_2d_ws.root`, `t2w_parametric_ws.root`) plus standalone external HS3 v0.2 JSON.
//! 4. `load_workspace_any`, `load_declarative_file`, `summarize_workspace`, inline numeric literal
//!    shorthands, named-variable formula rewriting, and strict reference/DAG error reporting.

mod common;
use common::assert_close;

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};

use hep_combine::formula;
use hep_combine::workspace::declarative::{
    export_hs3_json, load_declarative_file, load_workspace_any, parse_declarative_json,
    parse_declarative_toml, parse_hs3_json, summarize_workspace, validate_workspace,
};
use hep_combine::workspace::{
    read_rooworkspace, RooBinning, RooFuncDef, RooPdfDef, RooWorkspaceGraph,
};

static TMP_SEQ: AtomicUsize = AtomicUsize::new(0);

fn fixture_path(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/vectors/wave3")
        .join(name)
}

fn temp_dir_unique(tag: &str) -> PathBuf {
    let n = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!(
        "hep_combine_wave3_decl_{}_{}_{}",
        tag,
        std::process::id(),
        n
    ));
    std::fs::create_dir_all(&dir).expect("create temp dir");
    dir
}

fn assert_slice_close(actual: &[f64], expected: &[f64], tol: f64, label: &str) {
    assert_eq!(
        actual.len(),
        expected.len(),
        "{label}: length mismatch ({} vs {})",
        actual.len(),
        expected.len()
    );
    for (i, (&a, &e)) in actual.iter().zip(expected.iter()).enumerate() {
        assert_close(a, e, tol, 0.0, &format!("{label}[{i}]"));
    }
}

fn assert_graphs_equivalent(actual: &RooWorkspaceGraph, expected: &RooWorkspaceGraph, label: &str) {
    assert_eq!(actual.name, expected.name, "{label}: workspace name");
    assert_eq!(actual.title, expected.title, "{label}: workspace title");

    // Variables
    assert_eq!(
        actual.variables.len(),
        expected.variables.len(),
        "{label}: variable count"
    );
    for (k, ev) in &expected.variables {
        let av = actual
            .variables
            .get(k)
            .unwrap_or_else(|| panic!("{label}: missing variable '{k}'"));
        assert_eq!(av.name, ev.name, "{label}: var {k} name");
        assert_eq!(av.title, ev.title, "{label}: var {k} title");
        assert_close(
            av.value,
            ev.value,
            1e-12,
            0.0,
            &format!("{label}: var {k} value"),
        );
        if av.min.is_infinite() || ev.min.is_infinite() {
            assert_eq!(av.min, ev.min, "{label}: var {k} min");
        } else {
            assert_close(av.min, ev.min, 1e-12, 0.0, &format!("{label}: var {k} min"));
        }
        if av.max.is_infinite() || ev.max.is_infinite() {
            assert_eq!(av.max, ev.max, "{label}: var {k} max");
        } else {
            assert_close(av.max, ev.max, 1e-12, 0.0, &format!("{label}: var {k} max"));
        }
        assert_close(
            av.error,
            ev.error,
            1e-12,
            0.0,
            &format!("{label}: var {k} error"),
        );
        assert_eq!(av.constant, ev.constant, "{label}: var {k} constant");
        match (&av.bins, &ev.bins) {
            (None, None) => {}
            (
                Some(RooBinning::Uniform {
                    nbins: an,
                    lo: alo,
                    hi: ahi,
                }),
                Some(RooBinning::Uniform {
                    nbins: en,
                    lo: elo,
                    hi: ehi,
                }),
            ) => {
                assert_eq!(an, en, "{label}: var {k} uniform nbins");
                if alo.is_infinite() || elo.is_infinite() {
                    assert_eq!(alo, elo, "{label}: var {k} uniform lo");
                } else {
                    assert_close(
                        *alo,
                        *elo,
                        1e-12,
                        0.0,
                        &format!("{label}: var {k} uniform lo"),
                    );
                }
                if ahi.is_infinite() || ehi.is_infinite() {
                    assert_eq!(ahi, ehi, "{label}: var {k} uniform hi");
                } else {
                    assert_close(
                        *ahi,
                        *ehi,
                        1e-12,
                        0.0,
                        &format!("{label}: var {k} uniform hi"),
                    );
                }
            }
            (
                Some(RooBinning::Variable { edges: ae }),
                Some(RooBinning::Variable { edges: ee }),
            ) => {
                assert_slice_close(ae, ee, 1e-12, &format!("{label}: var {k} variable edges"));
            }
            (Some(RooBinning::Unsupported(ac)), Some(RooBinning::Unsupported(ec))) => {
                assert_eq!(ac, ec, "{label}: var {k} unsupported binning class");
            }
            (a, e) => panic!("{label}: var {k} binning mismatch: {a:?} vs {e:?}"),
        }
    }

    // Categories, formulas, PDFs, functions, model_configs, named_sets, discrete_params
    assert_eq!(
        actual.categories, expected.categories,
        "{label}: categories"
    );
    assert_eq!(actual.formulas, expected.formulas, "{label}: formulas");
    assert_eq!(actual.pdfs, expected.pdfs, "{label}: pdfs");
    assert_eq!(
        actual.functions.len(),
        expected.functions.len(),
        "{label}: functions count"
    );
    for (fname, ef) in &expected.functions {
        let af = actual
            .functions
            .get(fname)
            .unwrap_or_else(|| panic!("{label}: missing function '{fname}'"));
        match (af, ef) {
            (RooFuncDef::Const(a), RooFuncDef::Const(e)) => {
                assert_close(*a, *e, 1e-12, 0.0, &format!("{label}: func {fname} Const"));
            }
            (
                RooFuncDef::ProcessNormalization {
                    nominal: an,
                    sym_log_kappas: asy,
                    asym_log_kappas: aas,
                    other_factors: ao,
                },
                RooFuncDef::ProcessNormalization {
                    nominal: en,
                    sym_log_kappas: esy,
                    asym_log_kappas: eas,
                    other_factors: eo,
                },
            ) => {
                assert_close(
                    *an,
                    *en,
                    1e-12,
                    0.0,
                    &format!("{label}: func {fname} nominal"),
                );
                assert_eq!(asy.len(), esy.len(), "{label}: func {fname} sym len");
                for ((ap, al), (ep, el)) in asy.iter().zip(esy.iter()) {
                    assert_eq!(ap, ep);
                    assert_close(
                        *al,
                        *el,
                        1e-12,
                        0.0,
                        &format!("{label}: func {fname} sym {ap}"),
                    );
                }
                assert_eq!(aas.len(), eas.len(), "{label}: func {fname} asym len");
                for ((ap, alo, ahi), (ep, elo, ehi)) in aas.iter().zip(eas.iter()) {
                    assert_eq!(ap, ep);
                    assert_close(
                        *alo,
                        *elo,
                        1e-12,
                        0.0,
                        &format!("{label}: func {fname} asym lo {ap}"),
                    );
                    assert_close(
                        *ahi,
                        *ehi,
                        1e-12,
                        0.0,
                        &format!("{label}: func {fname} asym hi {ap}"),
                    );
                }
                assert_eq!(ao, eo, "{label}: func {fname} other_factors");
            }
            (a, e) => assert_eq!(a, e, "{label}: func {fname}"),
        }
    }
    assert_eq!(
        actual.model_configs, expected.model_configs,
        "{label}: model_configs"
    );
    assert_eq!(
        actual.named_sets, expected.named_sets,
        "{label}: named_sets"
    );
    assert_eq!(
        actual.discrete_params, expected.discrete_params,
        "{label}: discrete_params"
    );

    // Snapshots
    assert_eq!(
        actual.snapshots.len(),
        expected.snapshots.len(),
        "{label}: snapshots count"
    );
    for (sname, evars) in &expected.snapshots {
        let avars = actual
            .snapshots
            .get(sname)
            .unwrap_or_else(|| panic!("{label}: missing snapshot '{sname}'"));
        assert_eq!(avars.len(), evars.len(), "{label}: snapshot '{sname}' len");
        for (a, e) in avars.iter().zip(evars.iter()) {
            assert_eq!(a.name, e.name, "{label}: snapshot '{sname}' var name");
            assert_close(
                a.value,
                e.value,
                1e-12,
                0.0,
                &format!("{label}: snapshot '{sname}' {} value", e.name),
            );
            assert_eq!(a.constant, e.constant);
        }
    }
    assert_eq!(
        actual.snapshot_categories, expected.snapshot_categories,
        "{label}: snapshot_categories"
    );

    // Datasets
    assert_eq!(
        actual.datasets.len(),
        expected.datasets.len(),
        "{label}: datasets count"
    );
    for (dname, eds) in &expected.datasets {
        let ads = actual
            .datasets
            .get(dname)
            .unwrap_or_else(|| panic!("{label}: missing dataset '{dname}'"));
        assert_eq!(ads.observables, eds.observables, "{label}: ds {dname} obs");
        assert_eq!(
            ads.num_entries, eds.num_entries,
            "{label}: ds {dname} entries"
        );
        assert_close(
            ads.sum_weights,
            eds.sum_weights,
            1e-11,
            0.0,
            &format!("{label}: ds {dname} sum_weights"),
        );
        assert_eq!(ads.cat_columns, eds.cat_columns, "{label}: ds {dname} cats");
        assert_eq!(ads.columns.len(), eds.columns.len());
        for (c, (ac, ec)) in ads.columns.iter().zip(eds.columns.iter()).enumerate() {
            assert_slice_close(ac, ec, 1e-12, &format!("{label}: ds {dname} col[{c}]"));
        }
        match (&ads.weights, &eds.weights) {
            (None, None) => {}
            (Some(aw), Some(ew)) => {
                assert_slice_close(aw, ew, 1e-12, &format!("{label}: ds {dname} weights"));
            }
            (a, e) => panic!("{label}: ds {dname} weights mismatch: {a:?} vs {e:?}"),
        }
    }

    // DataHists
    assert_eq!(
        actual.data_hists.len(),
        expected.data_hists.len(),
        "{label}: data_hists count"
    );
    for (hname, edh) in &expected.data_hists {
        let adh = actual
            .data_hists
            .get(hname)
            .unwrap_or_else(|| panic!("{label}: missing data_hist '{hname}'"));
        assert_eq!(adh.observables, edh.observables, "{label}: dh {hname} obs");
        assert_eq!(adh.bin_edges.len(), edh.bin_edges.len());
        for (d, (ae, ee)) in adh.bin_edges.iter().zip(edh.bin_edges.iter()).enumerate() {
            assert_slice_close(ae, ee, 1e-12, &format!("{label}: dh {hname} edges[{d}]"));
        }
        assert_slice_close(
            &adh.weights,
            &edh.weights,
            1e-12,
            &format!("{label}: dh {hname} w"),
        );
        assert_slice_close(
            &adh.sumw2,
            &edh.sumw2,
            1e-12,
            &format!("{label}: dh {hname} sw2"),
        );
        assert_close(
            adh.sum_entries,
            edh.sum_entries,
            1e-11,
            0.0,
            &format!("{label}: dh {hname} sum"),
        );
    }
}

// =============================================================================
// 1. Declarative TOML & JSON Full H->gammagamma MultiPdf + Parity Check
// =============================================================================

#[test]
fn declarative_toml_and_json_hgg_multipdf_exact_parity() {
    let dir = temp_dir_unique("hgg_parity");
    let csv_path = dir.join("events.csv");
    std::fs::write(
        &csv_path,
        "# H->gammagamma diphoton events\n\
         mgg, weight, cat\n\
         105.2, 1.2, sr\n\
         124.9, 2.5, sr\n\
         125.4, 0.8, sr\n\
         142.1, 1.5, cr\n",
    )
    .expect("write csv");

    let toml_text = r#"
[workspace]
name = "hgg_ws"
title = "H->gammagamma Declarative MultiPdf"

[[observable]]
name = "mgg"
min = 100.0
max = 180.0
bins = 16

[[observable]]
name = "mjj"
edges = [1000.0, 1200.0, 1600.0, 2200.0, 3000.0]

[[parameter]]
name = "r"
initial = 1.0
bounds = [-5.0, 10.0]
poi = true

[[parameter]]
name = "MH"
initial = 125.0
bounds = [120.0, 130.0]
const = true

[[parameter]]
name = "sigma_sig"
initial = 1.5
bounds = [0.5, 4.0]

[[parameter]]
name = "lam_exp"
initial = -0.025
bounds = [-0.2, 0.0]

[[parameter]]
name = "c_bern0"
initial = 1.0
bounds = [0.0, 10.0]

[[parameter]]
name = "c_bern1"
initial = 0.5
bounds = [0.0, 10.0]

[[parameter]]
name = "c_cheb1"
initial = -0.3
bounds = [-1.0, 1.0]

[[parameter]]
name = "c_laur1"
initial = 1.0
bounds = [0.0, 10.0]

[[parameter]]
name = "c_laur2"
initial = 0.2
bounds = [0.0, 10.0]

[[parameter]]
name = "dj_p1"
initial = 5.0
bounds = [0.0, 20.0]

[[parameter]]
name = "dj_p2"
initial = 6.0
bounds = [0.0, 20.0]

[[parameter]]
name = "nbkg"
initial = 500.0
bounds = [0.0, 5000.0]

[[parameter]]
name = "lumi"
initial = 0.0
bounds = [-5.0, 5.0]
constraint = { kind = "gauss", mean = 0.0, sigma = 1.0 }

[[parameter]]
name = "jes"
initial = 0.0
bounds = [-5.0, 5.0]
constraint = { kind = "bifur_gauss", mean = 0.0, sigma_down = 0.8, sigma_up = 1.2 }

[[parameter]]
name = "mc_aux"
initial = 25.0
bounds = [0.1, 200.0]
constraint = { kind = "poisson", n = 25.0 }

[[category]]
name = "pdf_index"
states = ["exp", "bern", "cheb", "laurent", "dijet"]
index = 0

[[category]]
name = "ch_cat"
states = [{ label = "sr", index = 0 }, { label = "cr", index = 1 }]
index = 0

[[formula]]
name = "shifted_mh"
expr = "MH + 0.1 * jes"

[[function]]
name = "sig_norm"
kind = "process_norm"
nominal = 12.5
sym_log_kappas = [{ param = "lumi", kappa = 1.025 }]
asym_log_kappas = [{ param = "jes", kappa_low = 0.94, kappa_high = 1.07 }]
other_factors = ["r"]

[[pdf]]
name = "sig_dcb"
kind = "double_crystal_ball"
x = "mgg"
mean = "shifted_mh"
sigma = "sigma_sig"
alpha_l = 1.5
n_l = 3.0
alpha_r = 1.8
n_r = 4.0

[[pdf]]
name = "bkg_exp"
kind = "exponential"
x = "mgg"
lambda = "lam_exp"

[[pdf]]
name = "bkg_bern"
kind = "bernstein"
x = "mgg"
coeffs = ["c_bern0", "c_bern1"]

[[pdf]]
name = "bkg_cheb"
kind = "chebychev"
x = "mgg"
coeffs = ["c_cheb1"]

[[pdf]]
name = "bkg_laurent"
kind = "laurent"
x = "mgg"
terms = [{ coeff = "c_laur1", power = 4.0 }, { coeff = "c_laur2", power = 5.0 }]

[[pdf]]
name = "bkg_dijet"
kind = "dijet"
x = "mjj"
sqrt_s = 13600.0
params = ["dj_p1", "dj_p2"]

[[pdf]]
name = "bkg_multipdf"
kind = "multi_pdf"
cat = "pdf_index"
pdfs = ["bkg_exp", "bkg_bern", "bkg_cheb", "bkg_laurent", "bkg_dijet"]
correction = 0.5
per_pdf_corrections = [1.0, 2.0, 1.0, 2.0, 2.0]

[[pdf]]
name = "sig_ext"
kind = "extend"
pdf = "sig_dcb"
norm = "sig_norm"

[[pdf]]
name = "bkg_ext"
kind = "extend"
pdf = "bkg_multipdf"
norm = "nbkg"

[[pdf]]
name = "model_sr"
kind = "add"
pdfs = ["sig_ext", "bkg_ext"]

[[dataset]]
name = "data_inline"
observables = ["mgg"]
rows = [[105.2], [124.9], [125.4], [142.1]]
weights = [1.2, 2.5, 0.8, 1.5]
category_columns = { ch_cat = ["sr", "sr", "sr", "cr"] }

[[dataset]]
name = "data_csv"
csv = "events.csv"
columns = ["mgg"]
weight_column = "weight"
category_columns = { ch_cat = "cat" }

[[data_hist]]
name = "mjj_hist"
observables = ["mjj"]
edges = [1000.0, 1200.0, 1600.0, 2200.0, 3000.0]
counts = [50.0, 22.5, 8.0, 1.5]
sumw2 = [50.0, 25.0, 8.0, 2.25]

[model]
pdf = "model_sr"
data = "data_csv"
"#;

    let json_text = r#"{
  "workspace": {
    "name": "hgg_ws",
    "title": "H->gammagamma Declarative MultiPdf"
  },
  "observable": [
    { "name": "mgg", "min": 100.0, "max": 180.0, "bins": 16 },
    { "name": "mjj", "edges": [1000.0, 1200.0, 1600.0, 2200.0, 3000.0] }
  ],
  "parameter": [
    { "name": "r", "initial": 1.0, "bounds": [-5.0, 10.0], "poi": true },
    { "name": "MH", "initial": 125.0, "bounds": [120.0, 130.0], "const": true },
    { "name": "sigma_sig", "initial": 1.5, "bounds": [0.5, 4.0] },
    { "name": "lam_exp", "initial": -0.025, "bounds": [-0.2, 0.0] },
    { "name": "c_bern0", "initial": 1.0, "bounds": [0.0, 10.0] },
    { "name": "c_bern1", "initial": 0.5, "bounds": [0.0, 10.0] },
    { "name": "c_cheb1", "initial": -0.3, "bounds": [-1.0, 1.0] },
    { "name": "c_laur1", "initial": 1.0, "bounds": [0.0, 10.0] },
    { "name": "c_laur2", "initial": 0.2, "bounds": [0.0, 10.0] },
    { "name": "dj_p1", "initial": 5.0, "bounds": [0.0, 20.0] },
    { "name": "dj_p2", "initial": 6.0, "bounds": [0.0, 20.0] },
    { "name": "nbkg", "initial": 500.0, "bounds": [0.0, 5000.0] },
    { "name": "lumi", "initial": 0.0, "bounds": [-5.0, 5.0], "constraint": { "kind": "gauss", "mean": 0.0, "sigma": 1.0 } },
    { "name": "jes", "initial": 0.0, "bounds": [-5.0, 5.0], "constraint": { "kind": "bifur_gauss", "mean": 0.0, "sigma_down": 0.8, "sigma_up": 1.2 } },
    { "name": "mc_aux", "initial": 25.0, "bounds": [0.1, 200.0], "constraint": { "kind": "poisson", "n": 25.0 } }
  ],
  "category": [
    { "name": "pdf_index", "states": ["exp", "bern", "cheb", "laurent", "dijet"], "index": 0 },
    { "name": "ch_cat", "states": [{ "label": "sr", "index": 0 }, { "label": "cr", "index": 1 }], "index": 0 }
  ],
  "formula": [
    { "name": "shifted_mh", "expr": "MH + 0.1 * jes" }
  ],
  "function": [
    {
      "name": "sig_norm",
      "kind": "process_norm",
      "nominal": 12.5,
      "sym_log_kappas": [{ "param": "lumi", "kappa": 1.025 }],
      "asym_log_kappas": [{ "param": "jes", "kappa_low": 0.94, "kappa_high": 1.07 }],
      "other_factors": ["r"]
    }
  ],
  "pdf": [
    { "name": "sig_dcb", "kind": "double_crystal_ball", "x": "mgg", "mean": "shifted_mh", "sigma": "sigma_sig", "alpha_l": 1.5, "n_l": 3.0, "alpha_r": 1.8, "n_r": 4.0 },
    { "name": "bkg_exp", "kind": "exponential", "x": "mgg", "lambda": "lam_exp" },
    { "name": "bkg_bern", "kind": "bernstein", "x": "mgg", "coeffs": ["c_bern0", "c_bern1"] },
    { "name": "bkg_cheb", "kind": "chebychev", "x": "mgg", "coeffs": ["c_cheb1"] },
    { "name": "bkg_laurent", "kind": "laurent", "x": "mgg", "terms": [{ "coeff": "c_laur1", "power": 4.0 }, { "coeff": "c_laur2", "power": 5.0 }] },
    { "name": "bkg_dijet", "kind": "dijet", "x": "mjj", "sqrt_s": 13600.0, "params": ["dj_p1", "dj_p2"] },
    { "name": "bkg_multipdf", "kind": "multi_pdf", "cat": "pdf_index", "pdfs": ["bkg_exp", "bkg_bern", "bkg_cheb", "bkg_laurent", "bkg_dijet"], "correction": 0.5, "per_pdf_corrections": [1.0, 2.0, 1.0, 2.0, 2.0] },
    { "name": "sig_ext", "kind": "extend", "pdf": "sig_dcb", "norm": "sig_norm" },
    { "name": "bkg_ext", "kind": "extend", "pdf": "bkg_multipdf", "norm": "nbkg" },
    { "name": "model_sr", "kind": "add", "pdfs": ["sig_ext", "bkg_ext"] }
  ],
  "dataset": [
    {
      "name": "data_inline",
      "observables": ["mgg"],
      "rows": [[105.2], [124.9], [125.4], [142.1]],
      "weights": [1.2, 2.5, 0.8, 1.5],
      "category_columns": { "ch_cat": ["sr", "sr", "sr", "cr"] }
    },
    {
      "name": "data_csv",
      "csv": "events.csv",
      "columns": ["mgg"],
      "weight_column": "weight",
      "category_columns": { "ch_cat": "cat" }
    }
  ],
  "data_hist": [
    {
      "name": "mjj_hist",
      "observables": ["mjj"],
      "edges": [1000.0, 1200.0, 1600.0, 2200.0, 3000.0],
      "counts": [50.0, 22.5, 8.0, 1.5],
      "sumw2": [50.0, 25.0, 8.0, 2.25]
    }
  ],
  "model": {
    "pdf": "model_sr",
    "data": "data_csv"
  }
}"#;

    let ws_toml = parse_declarative_toml(toml_text, Some(&dir)).expect("parse TOML");
    let ws_json = parse_declarative_json(json_text, Some(&dir)).expect("parse JSON");

    // Exact structural equality between TOML and JSON frontends!
    assert_eq!(ws_toml, ws_json, "TOML and JSON must lower identically");

    // Inline dataset and CSV dataset must have identical event tables & weights!
    let ds_inline = ws_toml.dataset("data_inline").expect("data_inline");
    let ds_csv = ws_toml.dataset("data_csv").expect("data_csv");
    assert_eq!(ds_inline.observables, ds_csv.observables);
    assert_eq!(ds_inline.columns, ds_csv.columns);
    assert_eq!(ds_inline.cat_columns, ds_csv.cat_columns);
    assert_eq!(ds_inline.weights, ds_csv.weights);
    assert_close(ds_csv.sum_weights, 6.0, 1e-12, 0.0, "csv sum_weights");

    // Named-variable formula rewriting produced valid @0/@1 syntax parseable by crate::formula!
    let f = ws_toml.formula("shifted_mh").expect("shifted_mh");
    assert_eq!(f.expression, "@0 + 0.1 * @1");
    assert_eq!(f.dependents, vec!["MH", "jes"]);
    let parsed_expr = formula::parse(&f.expression).expect("formula::parse shifted_mh");
    assert_close(
        parsed_expr.eval(&[125.0, 2.0], None).0,
        125.2,
        1e-12,
        0.0,
        "shifted_mh eval",
    );

    // Inline numeric literal shorthand on DCB created Const functions cleanly.
    match ws_toml.pdf("sig_dcb").expect("sig_dcb") {
        RooPdfDef::DoubleCrystalBall {
            alpha_l,
            n_l,
            alpha_r,
            n_r,
            ..
        } => {
            assert_eq!(ws_toml.func(alpha_l), Some(&RooFuncDef::Const(1.5)));
            assert_eq!(ws_toml.func(n_l), Some(&RooFuncDef::Const(3.0)));
            assert_eq!(ws_toml.func(alpha_r), Some(&RooFuncDef::Const(1.8)));
            assert_eq!(ws_toml.func(n_r), Some(&RooFuncDef::Const(4.0)));
        }
        other => panic!("expected DoubleCrystalBall, got {other:?}"),
    }

    // Constraint PDFs + global observables + auto-wrapped ModelConfig::pdf.
    let mc = ws_toml.default_model_config().expect("ModelConfig");
    assert_eq!(mc.pdf.as_deref(), Some("model_sr_constrained"));
    assert_eq!(mc.pois, vec!["r"]);
    assert_eq!(mc.nuisances, vec!["lumi", "jes", "mc_aux"]);
    assert_eq!(
        mc.global_observables,
        vec!["lumi_In", "jes_In", "mc_aux_In"]
    );
    assert!(ws_toml.var("lumi_In").expect("lumi_In").constant);
    assert_eq!(ws_toml.discrete_params, vec!["pdf_index"]);

    // Verify Gaussian, BifurGauss, and Poisson constraint PDFs emit structured variants (PAR-13).
    match ws_toml.pdf("lumi_Pdf").expect("lumi_Pdf") {
        RooPdfDef::Gaussian { x, mean, sigma } => {
            assert_eq!(x, "lumi");
            assert_eq!(mean, "lumi_In");
            assert_eq!(ws_toml.func(sigma), Some(&RooFuncDef::Const(1.0)));
        }
        other => panic!("expected Gaussian lumi_Pdf, got {other:?}"),
    }
    match ws_toml.pdf("jes_Pdf").expect("jes_Pdf") {
        RooPdfDef::BifurGauss {
            x,
            mean,
            sigma_l,
            sigma_r,
        } => {
            assert_eq!(x, "jes");
            assert_eq!(mean, "jes_In");
            assert_eq!(ws_toml.func(sigma_l), Some(&RooFuncDef::Const(0.8)));
            assert_eq!(ws_toml.func(sigma_r), Some(&RooFuncDef::Const(1.2)));
        }
        other => panic!("expected BifurGauss jes_Pdf, got {other:?}"),
    }
    match ws_toml.pdf("mc_aux_Pdf").expect("mc_aux_Pdf") {
        RooPdfDef::Poisson {
            x,
            mean,
            no_rounding,
            protect_negative,
        } => {
            assert_eq!(x, "mc_aux_In");
            assert_eq!(mean, "mc_aux");
            assert!(*no_rounding);
            assert!(!*protect_negative);
        }
        other => panic!("expected Poisson mc_aux_Pdf, got {other:?}"),
    }

    // Round-trip this entire declarative workspace through HS3 v0.2 as well!
    let hs3 = export_hs3_json(&ws_toml).expect("export HS3");
    let ws_rt = parse_hs3_json(&hs3, None).expect("parse HS3 round-trip");
    assert_graphs_equivalent(&ws_rt, &ws_toml, "declarative Hgg HS3 round-trip");

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn declarative_all_23_pdf_variants_and_all_functions_roundtrip() {
    let toml_text = r#"
[workspace]
name = "all_variants"

[[observable]]
name = "x"
min = 0.0
max = 100.0
bins = 5

[[observable]]
name = "y"
min = 0.0
max = 10.0

[[parameter]]
name = "mu"
initial = 50.0
bounds = [10.0, 90.0]
poi = true

[[parameter]]
name = "sig"
initial = 5.0
bounds = [0.5, 20.0]

[[parameter]]
name = "w"
initial = 2.0
bounds = [0.1, 10.0]

[[parameter]]
name = "theta"
initial = 0.0
bounds = [-5.0, 5.0]

[[category]]
name = "ch"
states = ["sr", "cr"]

[[category]]
name = "mp_cat"
states = ["p0", "p1"]

[[function]]
name = "f_const"
kind = "const"
value = 3.5

[[function]]
name = "f_form"
kind = "formula"
expr = "mu + 1.5e-1 * theta"

[[function]]
name = "f_prod"
kind = "product"
args = ["f_const", "sig"]

[[function]]
name = "f_add"
kind = "addition"
args = ["mu", 1.0]

[[function]]
name = "f_lin"
kind = "linear"
var = "mu"
slope = 2.0
offset = -5.0

[[function]]
name = "f_rf"
kind = "recursive_fraction"
args = [0.3, 0.7]

[[function]]
name = "f_asym"
kind = "asym_pow"
kappa_low = 0.9
kappa_high = 1.15
theta = "theta"

[[data_hist]]
name = "h_template"
observables = ["x"]
nbins = 5
min = 0.0
max = 100.0
counts = [10.0, 20.0, 30.0, 20.0, 10.0]

[[pdf]]
name = "p_gaus"
kind = "gaussian"
x = "x"
mean = "mu"
sigma = "sig"

[[pdf]]
name = "p_cb"
kind = "crystal_ball"
x = "x"
mean = "mu"
sigma = "sig"
alpha = 1.5
n = 3.0

[[pdf]]
name = "p_dcb"
kind = "double_crystal_ball"
x = "x"
mean = "mu"
sigma = "sig"
sigma_r = 6.0
alpha_l = 1.2
n_l = 2.5
alpha_r = 1.8
n_r = 3.5

[[pdf]]
name = "p_voigt"
kind = "voigtian"
x = "x"
mean = "mu"
width = "w"
sigma = "sig"

[[pdf]]
name = "p_bw"
kind = "breit_wigner"
x = "x"
mean = "mu"
width = "w"

[[pdf]]
name = "p_landau"
kind = "landau"
x = "x"
mean = "mu"
sigma = "sig"

[[pdf]]
name = "p_argus"
kind = "argus"
x = "x"
m0 = 100.0
c = -5.0

[[pdf]]
name = "p_exp"
kind = "exponential"
x = "x"
lambda = 0.05
negate = true

[[pdf]]
name = "p_sumexp"
kind = "sum_exp"
x = "x"
terms = [[0.7, -0.02], [0.3, -0.08]]

[[pdf]]
name = "p_pow"
kind = "power_law"
x = "x"
exponent = -2.5

[[pdf]]
name = "p_laurent"
kind = "laurent"
x = "x"
terms = [[1.0, 3.0], [0.4, 4.0]]

[[pdf]]
name = "p_dijet"
kind = "dijet"
x = "x"
sqrt_s = 13000.0
params = [4.0, 5.0, 0.2]

[[pdf]]
name = "p_bern"
kind = "bernstein"
x = "x"
coeffs = [1.0, 0.5, 0.25]
xmin = 0.0
xmax = 100.0
squared = true
implicit_c0 = true

[[pdf]]
name = "p_cheb"
kind = "chebychev"
x = "x"
coeffs = [0.2, -0.1]

[[pdf]]
name = "p_poly"
kind = "polynomial"
x = "x"
coeffs = [0.5, -0.01]
lowest_order = 1

[[pdf]]
name = "p_gen"
kind = "generic"
formula = "TMath::Power(x / 100.0, -2.0) * exp(-0.01 * x)"

[[pdf]]
name = "p_hist"
kind = "hist"
observables = ["x"]
data_hist = "h_template"
interpolation_order = 1

[[pdf]]
name = "p_psb"
kind = "parametric_shape_bin"
pdf = "p_exp"
observable = "x"

[[pdf]]
name = "p_add_frac"
kind = "add"
pdfs = ["p_gaus", "p_exp"]
coeffs = [0.3]
recursive = true

[[pdf]]
name = "p_ext"
kind = "extend"
pdf = "p_add_frac"
norm = 100.0

[[pdf]]
name = "p_y"
kind = "gaussian"
x = "y"
mean = 5.0
sigma = 1.0

[[pdf]]
name = "p_prod"
kind = "prod"
pdfs = ["p_ext", "p_y"]
conditional_obs = { p_y = ["y"] }

[[pdf]]
name = "p_mp"
kind = "multi_pdf"
cat = "mp_cat"
pdfs = ["p_exp", "p_sumexp"]
correction = 1.0
per_pdf_corrections = [1.0, 3.0]

[[pdf]]
name = "p_sim"
kind = "simultaneous"
index_cat = "ch"
channels = { sr = "p_prod", cr = "p_mp" }

[[dataset]]
name = "ds_col"
columns = { x = [10.0, 50.0, 80.0], y = [4.0, 5.0, 6.0] }
category_columns = { ch = [0, 0, 1] }

[model]
pdf = "p_sim"
data = "ds_col"
"#;

    let ws = parse_declarative_toml(toml_text, None).expect("parse all 23 PDF variants");
    assert_eq!(ws.pdfs.len(), 24); // 23 distinct variants + p_y helper
    assert!(matches!(ws.pdf("p_sumexp"), Some(RooPdfDef::SumExp { .. })));
    assert!(matches!(
        ws.pdf("p_laurent"),
        Some(RooPdfDef::Laurent { .. })
    ));
    assert!(matches!(ws.pdf("p_dijet"), Some(RooPdfDef::Dijet { .. })));
    assert!(matches!(
        ws.pdf("p_psb"),
        Some(RooPdfDef::ParametricShapeBinPdf { bin_edges, .. }) if bin_edges.len() == 6
    ));
    assert!(matches!(
        ws.func("f_asym"),
        Some(RooFuncDef::AsymPow { .. })
    ));
    assert!(matches!(
        ws.func("f_rf"),
        Some(RooFuncDef::RecursiveFraction(_))
    ));

    // Round-trip ALL 23 PDF variants and ALL function variants losslessly through HS3 v0.2!
    let hs3 = export_hs3_json(&ws).expect("export all variants to HS3");
    let rt = parse_hs3_json(&hs3, None).expect("re-parse all variants from HS3");
    assert_graphs_equivalent(&rt, &ws, "all-23-variants HS3 round-trip");
}

// =============================================================================
// 2. Real ROOT TTree Dataset Loading via `[[dataset]] root_file = ...`
// =============================================================================

#[test]
fn declarative_dataset_loads_real_root_ttree_from_simul_2d_fixture() {
    let vec_dir = fixture_path("");
    let toml_text = r#"
[workspace]
name = "tree_test"

[[observable]]
name = "x"
min = 100.0
max = 160.0

[[category]]
name = "CMS_channel"
states = ["ch_sr", "ch_cr"]

[[dataset]]
name = "from_ttree"
root_file = "simul_2d_ws.root"
tree = "RooTreeDataStore_data_tree_Tree_data"
branches = ["x"]
category_branches = { CMS_channel = "CMS_channel_idx" }
weight_branch = "wgt"
"#;

    let decl_ws = parse_declarative_toml(toml_text, Some(&vec_dir)).expect("load TTree dataset");
    let root_ws = read_rooworkspace(&fixture_path("simul_2d_ws.root"), None).expect("read root ws");

    let decl_ds = decl_ws.dataset("from_ttree").expect("from_ttree");
    let ref_ds = root_ws.dataset("data_tree").expect("data_tree");

    assert_eq!(decl_ds.observables, ref_ds.observables);
    assert_eq!(decl_ds.num_entries, ref_ds.num_entries);
    assert_close(
        decl_ds.sum_weights,
        ref_ds.sum_weights,
        1e-12,
        0.0,
        "ttree sum_weights",
    );
    assert_slice_close(&decl_ds.columns[0], &ref_ds.columns[0], 1e-12, "ttree x");
    assert_eq!(decl_ds.cat_columns, ref_ds.cat_columns);
    assert_slice_close(
        decl_ds.weights.as_ref().expect("decl weights"),
        ref_ds.weights.as_ref().expect("ref weights"),
        1e-12,
        "ttree weights",
    );
}

// =============================================================================
// 3. Lossless HS3 v0.2 Round-Trip on ALL 3 Real Binary `.root` Fixtures
// =============================================================================

#[test]
fn lossless_hs3_v02_roundtrip_on_all_three_binary_root_fixtures() {
    for fname in [
        "hgg_multipdf_ws.root",
        "simul_2d_ws.root",
        "t2w_parametric_ws.root",
    ] {
        let path = fixture_path(fname);
        let original = read_rooworkspace(&path, None)
            .unwrap_or_else(|e| panic!("failed to decode {fname}: {e}"));

        let hs3_json = export_hs3_json(&original)
            .unwrap_or_else(|e| panic!("failed to export {fname} to HS3: {e}"));

        // Verify valid HS3 v0.2 JSON header & top-level keys.
        let parsed_val: serde_json::Value =
            serde_json::from_str(&hs3_json).expect("valid JSON output");
        assert_eq!(
            parsed_val["metadata"]["hs3_version"].as_str(),
            Some("0.2"),
            "{fname}: hs3_version must be 0.2"
        );
        assert!(parsed_val["domains"].is_array());
        assert!(parsed_val["distributions"].is_array());
        assert!(parsed_val["parameter_points"].is_array());
        assert!(parsed_val["data"].is_array());

        let roundtripped = parse_hs3_json(&hs3_json, None)
            .unwrap_or_else(|e| panic!("failed to re-parse HS3 JSON for {fname}: {e}"));

        assert_graphs_equivalent(&roundtripped, &original, fname);

        // Second round-trip remains equivalent to original and reaches a byte-exact fixed point!
        let hs3_json_2 = export_hs3_json(&roundtripped).expect("second HS3 export");
        let roundtripped_2 = parse_hs3_json(&hs3_json_2, None).expect("second HS3 parse");
        assert_graphs_equivalent(
            &roundtripped_2,
            &original,
            &format!("{fname} 2nd round-trip"),
        );
        let hs3_json_3 = export_hs3_json(&roundtripped_2).expect("third HS3 export");
        assert_eq!(
            hs3_json_2, hs3_json_3,
            "{fname}: HS3 export fixed-point idempotence"
        );
    }
}

#[test]
fn parse_standalone_external_hs3_v02_json_without_misc() {
    let hs3 = r#"{
  "metadata": {
    "hs3_version": "0.2",
    "name": "external_hs3"
  },
  "domains": [
    {
      "name": "default_domain",
      "type": "product_domain",
      "axes": [
        { "name": "mgg", "min": 100.0, "max": 180.0, "nbins": 16 },
        { "name": "mu", "min": 120.0, "max": 130.0 },
        { "name": "lam", "min": 0.0, "max": 0.2 },
        { "name": "nsig", "min": 0.0, "max": 500.0 },
        { "name": "nbkg", "min": 0.0, "max": 5000.0 },
        { "name": "lumi", "min": -5.0, "max": 5.0 },
        { "name": "lumi_obs", "min": -5.0, "max": 5.0 }
      ]
    }
  ],
  "parameter_points": [
    {
      "name": "initial",
      "parameters": [
        { "name": "mu", "value": 125.0, "const": false },
        { "name": "lam", "value": 0.02, "const": false },
        { "name": "nsig", "value": 20.0, "const": false },
        { "name": "nbkg", "value": 400.0, "const": false },
        { "name": "lumi", "value": 0.0, "const": false },
        { "name": "lumi_obs", "value": 0.0, "const": true }
      ]
    }
  ],
  "distributions": [
    { "name": "sig", "type": "gaussian_dist", "x": "mgg", "mean": "mu", "sigma": 1.5 },
    { "name": "bkg_exp", "type": "exponential_dist", "x": "mgg", "c": "lam" },
    { "name": "bkg_pow", "type": "power_law_dist", "x": "mgg", "exponent": -3.0 },
    {
      "name": "bkg_mp",
      "type": "multi_pdf_dist",
      "category": "pdf_idx",
      "pdfs": ["bkg_exp", "bkg_pow"],
      "correction": 0.5,
      "per_pdf_corrections": [1.0, 1.0]
    },
    {
      "name": "sb_model",
      "type": "sum_dist",
      "summands": ["sig", "bkg_mp"],
      "coefficients": ["nsig", "nbkg"],
      "extended": true
    },
    {
      "name": "lumi_constr",
      "type": "gaussian_dist",
      "x": "lumi",
      "mean": "lumi_obs",
      "sigma": 1.0
    }
  ],
  "data": [
    {
      "name": "obs_unbinned",
      "type": "unbinned",
      "axes": [{ "name": "mgg", "min": 100.0, "max": 180.0 }],
      "entries": [[112.5], [124.8], [125.3], [150.1]]
    },
    {
      "name": "obs_binned",
      "type": "binned",
      "axes": [{ "name": "mgg", "min": 100.0, "max": 180.0, "nbins": 4 }],
      "contents": [100.0, 80.0, 60.0, 40.0],
      "errors": [10.0, 8.0, 6.0, 5.0]
    },
    {
      "name": "lumi_point",
      "type": "point",
      "axes": ["lumi_obs"],
      "value": 0.1
    }
  ],
  "likelihoods": [
    {
      "name": "lh_main",
      "distributions": ["sb_model"],
      "data": ["obs_unbinned"],
      "aux_distributions": ["lumi_constr"]
    }
  ],
  "analyses": [
    {
      "name": "ModelConfig",
      "likelihood": "lh_main",
      "init": "initial",
      "parameters_of_interest": ["nsig"],
      "nuisances": ["lumi"],
      "global_observables": ["lumi_obs"]
    }
  ]
}"#;

    let ws = parse_hs3_json(hs3, None).expect("parse external HS3 v0.2");
    assert_eq!(ws.name, "external_hs3");
    assert_eq!(
        ws.pdf("bkg_exp"),
        Some(&RooPdfDef::Exponential {
            x: "mgg".into(),
            lambda: "lam".into(),
            negate: true,
        })
    );
    assert!(
        ws.cat("pdf_idx").is_some(),
        "auto-created MultiPdf category"
    );
    assert_eq!(ws.discrete_params, vec!["pdf_idx"]);
    // Point data updated lumi_obs value to 0.1 and created a 1-entry dataset.
    assert_close(
        ws.var("lumi_obs").expect("lumi_obs").value,
        0.1,
        1e-12,
        0.0,
        "point value",
    );
    assert_eq!(ws.dataset("lumi_point").expect("lumi_point").num_entries, 1);
    // Binned data converted errors -> sumw2 = errors^2.
    assert_slice_close(
        &ws.datahist("obs_binned").expect("obs_binned").sumw2,
        &[100.0, 64.0, 36.0, 25.0],
        1e-12,
        "hs3 errors->sumw2",
    );
    // Likelihood combined main + aux_distributions into ProdPdf automatically!
    let mc = ws.default_model_config().expect("ModelConfig");
    assert_eq!(mc.pois, vec!["nsig"]);
    assert_eq!(mc.observables, vec!["mgg"]);
    let root_pdf = mc.pdf.as_deref().expect("root pdf");
    assert_eq!(
        ws.pdf(root_pdf),
        Some(&RooPdfDef::ProdPdf {
            pdfs: vec!["sb_model".into(), "lumi_constr".into()],
            conditional_obs: vec![],
        })
    );
}

// =============================================================================
// 4. `load_workspace_any`, `load_declarative_file`, & `summarize_workspace`
// =============================================================================

#[test]
fn load_workspace_any_auto_detects_root_toml_decl_json_and_hs3_json() {
    let dir = temp_dir_unique("auto_loader");

    // 1. Binary `.root`
    let root_ws =
        load_workspace_any(&fixture_path("t2w_parametric_ws.root"), None).expect("load .root");
    assert_eq!(root_ws.name, "w");

    // 2. HS3 `.json` exported from the `.root` fixture
    let hs3_path = dir.join("exported.json");
    let hs3_text = export_hs3_json(&root_ws).expect("export hs3");
    std::fs::write(&hs3_path, &hs3_text).expect("write hs3");
    let from_hs3 = load_workspace_any(&hs3_path, None).expect("load HS3 .json");
    assert_graphs_equivalent(&from_hs3, &root_ws, "load_workspace_any HS3");

    // 3. Declarative `.toml`
    let toml_path = dir.join("simple.toml");
    std::fs::write(
        &toml_path,
        r#"
[workspace]
name = "simple_ws"
[[observable]]
name = "x"
min = 0.0
max = 10.0
[[parameter]]
name = "mu"
initial = 5.0
bounds = [0.0, 10.0]
poi = true
[[pdf]]
name = "g"
kind = "gaussian"
x = "x"
mean = "mu"
sigma = 1.0
[model]
pdf = "g"
"#,
    )
    .expect("write toml");
    let from_toml = load_workspace_any(&toml_path, None).expect("load .toml");
    let from_decl_loader = load_declarative_file(&toml_path).expect("load_declarative_file");
    assert_eq!(from_toml, from_decl_loader);

    // 4. Declarative `.json` (non-HS3!)
    let decl_json_path = dir.join("simple.json");
    std::fs::write(
        &decl_json_path,
        r#"{
  "workspace": { "name": "simple_ws" },
  "observable": [{ "name": "x", "min": 0.0, "max": 10.0 }],
  "parameter": [{ "name": "mu", "initial": 5.0, "bounds": [0.0, 10.0], "poi": true }],
  "pdf": [{ "name": "g", "kind": "gaussian", "x": "x", "mean": "mu", "sigma": 1.0 }],
  "model": { "pdf": "g" }
}"#,
    )
    .expect("write decl json");
    let from_decl_json = load_workspace_any(&decl_json_path, None).expect("load decl .json");
    assert_eq!(from_decl_json, from_toml);

    // 5. Extensionless HS3 file sniffed by content
    let noext_path = dir.join("workspace_noext");
    std::fs::write(&noext_path, &hs3_text).expect("write extensionless");
    let from_noext = load_workspace_any(&noext_path, None).expect("load extensionless");
    assert_graphs_equivalent(&from_noext, &root_ws, "extensionless HS3");

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn summarize_workspace_reports_model_multipdf_datasets_and_unsupported_classes() {
    let hgg = read_rooworkspace(&fixture_path("hgg_multipdf_ws.root"), None).expect("hgg");
    let s_hgg = summarize_workspace(&hgg);
    assert!(
        s_hgg.contains("RooWorkspace 'w'"),
        "missing header:\n{s_hgg}"
    );
    assert!(
        s_hgg.contains("[RooMultiPdf Families]"),
        "missing MultiPdf section:\n{s_hgg}"
    );
    assert!(
        s_hgg.contains("bkg_multipdf (cat=pdf_index, cFactor=0.5"),
        "missing MultiPdf cFactor:\n{s_hgg}"
    );
    assert!(
        s_hgg.contains("Novosibirsk("),
        "missing natively decoded Novosibirsk summary:\n{s_hgg}"
    );
    assert!(s_hgg.contains("data_unw"), "missing dataset:\n{s_hgg}");
    assert!(s_hgg.contains("data_hist"), "missing data_hist:\n{s_hgg}");

    // Verify Unsupported custom C++ PDFs still emit the Unsupported warning section.
    let mut hgg_unsup = hgg.clone();
    hgg_unsup.pdfs.insert(
        "pdf_custom".into(),
        RooPdfDef::Unsupported {
            class_name: "MyCustomExoticPdf".into(),
            servers: vec!["CMS_hgg_mass".into()],
        },
    );
    let s_unsup = summarize_workspace(&hgg_unsup);
    assert!(
        s_unsup.contains("WARNING: Unsupported Custom C++ Classes"),
        "missing Unsupported warning:\n{s_unsup}"
    );
    assert!(
        s_unsup.contains("MyCustomExoticPdf"),
        "missing MyCustomExoticPdf class:\n{s_unsup}"
    );

    let t2w = read_rooworkspace(&fixture_path("t2w_parametric_ws.root"), None).expect("t2w");
    let s_t2w = summarize_workspace(&t2w);
    assert!(s_t2w.contains("ModelConfig (pdf: model_s)"), ":\n{s_t2w}");
    assert!(
        s_t2w.contains("ModelConfig_bonly (pdf: model_b)"),
        ":\n{s_t2w}"
    );
    assert!(
        s_t2w.contains("Discrete parameters  : pdfindex_ch1"),
        ":\n{s_t2w}"
    );
    assert!(s_t2w.contains("ProcessNormalization"), ":\n{s_t2w}");
    assert!(
        !s_t2w.contains("WARNING: Unsupported Custom C++ Classes"),
        "t2w should have no unsupported classes:\n{s_t2w}"
    );
}

// =============================================================================
// 5. Named-Variable Formula Rewriting & Clear Error Reporting
// =============================================================================

#[test]
fn formula_rewriting_handles_scientific_notation_tmath_ternary_and_explicit_order() {
    let toml_text = r#"
[[observable]]
name = "mgg"
min = 100.0
max = 180.0

[[parameter]]
name = "a"
initial = 1.0

[[parameter]]
name = "b"
initial = 2.0

[[parameter]]
name = "c"
initial = 3.0

[[formula]]
name = "sci_and_tmath"
expr = "1.5e-3 * TMath::Power(mgg / 100.0, a) + 2.0E+2 * (b < c ? b : c)"

[[formula]]
name = "explicit_order"
expr = "b + 2.0 * a"
args = ["a", "b"]

[[formula]]
name = "positional_ok"
expr = "@0 * @1 + exp(-@0)"
dependents = ["a", "b"]
"#;

    let ws = parse_declarative_toml(toml_text, None).expect("parse formulas");

    let f1 = ws.formula("sci_and_tmath").expect("sci_and_tmath");
    assert_eq!(f1.dependents, vec!["mgg", "a", "b", "c"]);
    assert_eq!(
        f1.expression,
        "1.5e-3 * TMath::Power(@0 / 100.0, @1) + 2.0E+2 * (@2 < @3 ? @2 : @3)"
    );
    let e1 = formula::parse(&f1.expression).expect("formula::parse f1");
    assert_close(
        e1.eval(&[100.0, 2.0, 1.5, 3.0], None).0,
        1.5e-3 + 200.0 * 1.5,
        1e-12,
        0.0,
        "f1 eval",
    );

    let f2 = ws.formula("explicit_order").expect("explicit_order");
    assert_eq!(f2.dependents, vec!["a", "b"]);
    assert_eq!(f2.expression, "@1 + 2.0 * @0");

    let f3 = ws.formula("positional_ok").expect("positional_ok");
    assert_eq!(f3.dependents, vec!["a", "b"]);
    assert_eq!(f3.expression, "@0 * @1 + exp(-@0)");
}

#[test]
fn clear_errors_on_dangling_references_cycles_and_invalid_schemas() {
    // 1. Missing variable in PDF
    let err = parse_declarative_toml(
        r#"
[[observable]]
name = "x"
min = 0.0
max = 10.0
[[pdf]]
name = "g"
kind = "gaussian"
x = "x"
mean = "nonexistent_mu"
sigma = 1.0
"#,
        None,
    )
    .unwrap_err();
    assert!(
        err.contains("nonexistent_mu"),
        "expected missing var name in error, got: {err}"
    );

    // 2. Missing PDF in MultiPdf
    let err = parse_declarative_toml(
        r#"
[[category]]
name = "c"
states = ["a"]
[[pdf]]
name = "mp"
kind = "multi_pdf"
cat = "c"
pdfs = ["ghost_pdf"]
"#,
        None,
    )
    .unwrap_err();
    assert!(
        err.contains("ghost_pdf"),
        "expected missing pdf name in error, got: {err}"
    );

    // 3. Cycle in PDF DAG
    let err = parse_declarative_toml(
        r#"
[[pdf]]
name = "a"
kind = "extend"
pdf = "b"
norm = 10.0
[[pdf]]
name = "b"
kind = "extend"
pdf = "a"
norm = 10.0
"#,
        None,
    )
    .unwrap_err();
    assert!(
        err.to_ascii_lowercase().contains("cycle"),
        "expected cycle error, got: {err}"
    );

    // 4. Missing dataset referenced by [model]
    let err = parse_declarative_toml(
        r#"
[[observable]]
name = "x"
min = 0.0
max = 10.0
[[pdf]]
name = "g"
kind = "gaussian"
x = "x"
mean = 5.0
sigma = 1.0
[model]
pdf = "g"
data = "missing_ds"
"#,
        None,
    )
    .unwrap_err();
    assert!(
        err.contains("missing_ds"),
        "expected missing dataset error, got: {err}"
    );

    // 5. Unknown top-level key
    let err = parse_declarative_toml("bogus_section = 123\n", None).unwrap_err();
    assert!(
        err.contains("bogus_section"),
        "expected unknown key error, got: {err}"
    );

    // 6. Invalid Gaussian constraint sigma <= 0
    let err = parse_declarative_toml(
        r#"
[[parameter]]
name = "lumi"
initial = 0.0
constraint = { kind = "gauss", mean = 0.0, sigma = 0.0 }
"#,
        None,
    )
    .unwrap_err();
    assert!(err.contains("sigma"), "expected sigma error, got: {err}");

    // 7. Out-of-range positional @2 in formula
    let err = parse_declarative_toml(
        r#"
[[parameter]]
name = "a"
initial = 1.0
[[formula]]
name = "bad"
expr = "@0 + @2"
args = ["a"]
"#,
        None,
    )
    .unwrap_err();
    assert!(
        err.contains("@2"),
        "expected @2 out-of-range error, got: {err}"
    );

    // 8. Mismatched data_hist bin count
    let err = parse_declarative_toml(
        r#"
[[observable]]
name = "x"
min = 0.0
max = 10.0
[[data_hist]]
name = "bad_h"
observables = ["x"]
edges = [0.0, 5.0, 10.0]
counts = [1.0, 2.0, 3.0]
"#,
        None,
    )
    .unwrap_err();
    assert!(
        err.contains("counts length 3"),
        "expected bin count mismatch error, got: {err}"
    );

    // 9. Unsupported HS3 version
    let err = parse_hs3_json(r#"{ "metadata": { "hs3_version": "99.0" } }"#, None).unwrap_err();
    assert!(
        err.contains("99.0"),
        "expected unsupported HS3 version error, got: {err}"
    );

    // 10. Missing data_hist referenced by HistPdf validated directly via validate_workspace
    let err = parse_declarative_toml(
        r#"
[[observable]]
name = "x"
min = 0.0
max = 10.0
[[pdf]]
name = "hpdf"
kind = "hist"
observables = ["x"]
data_hist = "missing_hist"
"#,
        None,
    )
    .unwrap_err();
    assert!(
        err.contains("missing_hist"),
        "expected missing data_hist error, got: {err}"
    );

    // Sanity: valid minimal workspace passes validate_workspace cleanly.
    let ok = parse_declarative_toml(
        r#"
[[observable]]
name = "x"
min = 0.0
max = 10.0
"#,
        None,
    )
    .expect("minimal valid ws");
    assert!(validate_workspace(&ok).is_ok());
}
