//! Hardening & regression test suite for `v1.0.1` Track:
//! Workspace/Parser Security Hardening, Physics Models, Datacards, Transfer & Unfolding
//! (`EXT-06`, `EXT-19`, `REV-ARCH-05`, `REV-NUM-05`, `REV-PHYS-01/02/03/05/06/07/08/09`, `REV-STAT-07.2`).

mod common;
use common::assert_close;

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;

use hep_combine::cards::combine_cards::{combine_datacards, CombineCardsOptions};
use hep_combine::datacard;
use hep_combine::fit::fit;
use hep_combine::formula;
use hep_combine::model::{CellStat, Model, Template, TemplateMode};
use hep_combine::physics_model::{apply_physics_model, PhysicsModelSpec};
use hep_combine::transfer::{
    apply_transfer_factors, RegionTarget, TransferRegionSpec, TransferTargetSpec,
};
use hep_combine::unfolding::{bias_test, unfold, unfold_with_reference, RegOrder, UnfoldConfig};
use hep_combine::workspace::compile::{
    compile_parametric_datacard, compile_workspace, compile_workspace_strict, CompileOptions,
};
use hep_combine::workspace::graph::{
    extract_workspace_objects, RooBinning, RooDataSetDef, RooPdfDef, RooVarDef, RooWorkspaceGraph,
    MAX_BINNING_BINS,
};
use hep_combine::workspace::parse_rooworkspace_bytes_from_file_infos;
use hep_combine::workspace::streamer::{Infos, Object, Reader, Value};
use hep_root::source::LocalFile;
use hep_root::write::{Axis, Directory, Histogram, HistogramClass, Options as WriteOptions};

static COUNTER: AtomicUsize = AtomicUsize::new(0);

fn scratch_dir(tag: &str) -> PathBuf {
    let n = COUNTER.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!(
        "hep_combine_hardening_inputs_{tag}_{}_{n}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn make_th1d(name: &str, vals: &[f64], errs: Option<&[f64]>) -> Histogram {
    let edges: Vec<f64> = (0..=vals.len()).map(|i| i as f64).collect();
    let h =
        Histogram::new(HistogramClass::TH1D, name, name, Axis::Variable(edges)).with_values(vals);
    if let Some(e) = errs {
        let vars: Vec<f64> = e.iter().map(|v| v * v).collect();
        h.with_variances(&vars)
    } else {
        h
    }
}

fn write_root_hists(path: &Path, hists: Vec<Histogram>) {
    let mut dir = Directory::new();
    for h in hists {
        dir.add_histogram(h).unwrap();
    }
    dir.write_file(path, &WriteOptions::default()).unwrap();
}

// ============================================================================
// 1. EXT-06: Workspace OOM / Allocation & Truncation Hardening
// ============================================================================

#[test]
fn ext06_huge_binning_counts_return_clean_err_without_oom() {
    // Direct RooBinning::checked_edges rejects huge nbins cleanly and edges() never OOMs.
    let huge = RooBinning::Uniform {
        nbins: 0x7FFF_FFFF,
        lo: 0.0,
        hi: 4.0,
    };
    let err = huge.checked_edges().unwrap_err();
    assert!(
        err.contains("exceeds maximum allowed limit"),
        "expected cap error, got: {err}"
    );
    assert!(huge.edges().is_empty());

    // Malformed RooUniformBinning::_nbins = 0x7FFF_FFFF (the 4-byte -> 17.2 GB bomb)
    let infos = Infos::empty();
    let mut reader = Reader::new(&infos, 0);

    let bad_binning = Object::new("RooUniformBinning", 1)
        .with("_xlo", Value::Float(0.0))
        .with("_xhi", Value::Float(4.0))
        .with("_nbins", Value::Int(0x7FFF_FFFF));
    let bad_var = Object::new("RooRealVar", 1)
        .with("fName", Value::Str("x".into()))
        .with("_value", Value::Float(1.0))
        .with("_binning", Value::Pointer(0));
    reader.objects = vec![Some(bad_binning), Some(bad_var)];

    let all_nodes =
        Object::new("RooArgSet", 1).with("_list", Value::Array(vec![Value::Pointer(1)]));
    let ws_obj = Object::new("RooWorkspace", 8)
        .with("fName", Value::Str("w_oom_bin".into()))
        .with("_allOwnedNodes", Value::Object(Box::new(all_nodes)));

    let err = extract_workspace_objects(&reader, &ws_obj, "").unwrap_err();
    assert!(
        err.contains("RooUniformBinning::_nbins") && err.contains(&MAX_BINNING_BINS.to_string()),
        "expected RooUniformBinning cap error, got: {err}"
    );

    // Malformed RooRealVar::fitBins = 0x4000_0000 (no _binning pointer)
    let mut reader2 = Reader::new(&infos, 0);
    let bad_var2 = Object::new("RooRealVar", 1)
        .with("fName", Value::Str("x".into()))
        .with("_value", Value::Float(1.0))
        .with("fitMin", Value::Float(0.0))
        .with("fitMax", Value::Float(10.0))
        .with("fitBins", Value::Int(0x4000_0000));
    reader2.objects = vec![Some(bad_var2)];
    let all_nodes2 =
        Object::new("RooArgSet", 1).with("_list", Value::Array(vec![Value::Pointer(0)]));
    let ws_obj2 = Object::new("RooWorkspace", 8)
        .with("fName", Value::Str("w_oom_fitbins".into()))
        .with("_allOwnedNodes", Value::Object(Box::new(all_nodes2)));

    let err2 = extract_workspace_objects(&reader2, &ws_obj2, "").unwrap_err();
    assert!(
        err2.contains("RooRealVar::fitBins"),
        "expected fitBins cap error, got: {err2}"
    );

    // Binary replay: mutate `_nbins = 4` -> `0x7FFF_FFFF` inside real workspace fixture bytes
    let ws_path = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/vectors/validate/ws.root");
    if ws_path.exists() {
        let file = hep_root::RootFile::open(LocalFile::open(&ws_path).unwrap()).unwrap();
        let key = file.key_at("w").unwrap();
        let (orig_bytes, origin) = file.read_object(&key).unwrap();
        // Verify pristine decodes cleanly
        assert!(parse_rooworkspace_bytes_from_file_infos(&ws_path, &orig_bytes, origin).is_ok());

        // Find the RooUniformBinning (_xlo=0.0, _xhi=4.0, _nbins=4) pattern or test offset 1519
        let mut needle = Vec::new();
        needle.extend_from_slice(&0.0f64.to_be_bytes());
        needle.extend_from_slice(&4.0f64.to_be_bytes());
        needle.extend_from_slice(&4i32.to_be_bytes());
        if let Some(pos) = orig_bytes
            .windows(needle.len())
            .position(|w| w == needle.as_slice())
        {
            let mut mutated = orig_bytes.clone();
            mutated[pos + 16..pos + 20].copy_from_slice(&0x7FFF_FFFFi32.to_be_bytes());
            let err_bin =
                parse_rooworkspace_bytes_from_file_infos(&ws_path, &mutated, origin).unwrap_err();
            assert!(
                err_bin.contains("exceeds maximum allowed limit") || err_bin.contains("bin"),
                "mutated binary workspace should fail cleanly, got: {err_bin}"
            );
        }
    }
}

#[test]
fn ext06_inline_tree_huge_fentries_and_truncated_columns_return_clean_err() {
    let infos = Infos::empty();

    // Helper to build a synthetic RooWorkspace containing a RooDataSet with inline TTree.
    let build_inline_ws =
        |f_entries: i64, nev_buf: i64, buf_doubles: &[f64]| -> Result<RooWorkspaceGraph, String> {
            let mut raw_buf = Vec::with_capacity(buf_doubles.len() * 8);
            for &v in buf_doubles {
                raw_buf.extend_from_slice(&v.to_be_bytes());
            }
            let leaf = Object::new("TLeafD", 1).with("fName", Value::Str("x".into()));
            let basket = Object::new("TBasket", 1)
                .with("fNevBuf", Value::Int(nev_buf))
                .with("fBuffer", Value::Bytes(raw_buf));
            let branch = Object::new("TBranch", 1)
                .with("fName", Value::Str("x".into()))
                .with(
                    "fLeaves",
                    Value::Object(Box::new(
                        Object::new("TObjArray", 1)
                            .with("objects", Value::Array(vec![Value::Pointer(0)])),
                    )),
                )
                .with(
                    "fBaskets",
                    Value::Object(Box::new(
                        Object::new("TObjArray", 1)
                            .with("objects", Value::Array(vec![Value::Pointer(1)])),
                    )),
                );
            let tree = Object::new("TTree", 1)
                .with("fName", Value::Str("t".into()))
                .with("fEntries", Value::Int(f_entries))
                .with(
                    "fBranches",
                    Value::Object(Box::new(
                        Object::new("TObjArray", 1)
                            .with("objects", Value::Array(vec![Value::Pointer(2)])),
                    )),
                );
            let store = Object::new("RooTreeDataStore", 1)
                .with("fName", Value::Str("ds".into()))
                .with("_tree", Value::Pointer(3));
            let x_var = Object::new("RooRealVar", 1)
                .with("fName", Value::Str("x".into()))
                .with("_value", Value::Float(1.0));
            let ds = Object::new("RooDataSet", 1)
                .with("fName", Value::Str("data_obs".into()))
                .with("_dstore", Value::Pointer(4))
                .with(
                    "_vars",
                    Value::Object(Box::new(
                        Object::new("RooArgSet", 1)
                            .with("_list", Value::Array(vec![Value::Pointer(5)])),
                    )),
                );

            let mut reader = Reader::new(&infos, 0);
            reader.objects = vec![
                Some(leaf),   // 0
                Some(basket), // 1
                Some(branch), // 2
                Some(tree),   // 3
                Some(store),  // 4
                Some(x_var),  // 5
                Some(ds),     // 6
            ];

            let all_nodes =
                Object::new("RooArgSet", 1).with("_list", Value::Array(vec![Value::Pointer(5)]));
            let data_list = Object::new("RooLinkedList", 1)
                .with("objects", Value::Array(vec![Value::Pointer(6)]));
            let ws_obj = Object::new("RooWorkspace", 8)
                .with("fName", Value::Str("w_inline".into()))
                .with("_allOwnedNodes", Value::Object(Box::new(all_nodes)))
                .with("_dataList", Value::Object(Box::new(data_list)));

            extract_workspace_objects(&reader, &ws_obj, "")
        };

    // 1. Valid inline tree decodes cleanly
    let ok = build_inline_ws(3, 3, &[1.0, 2.0, 3.0]).unwrap();
    let ds = ok.dataset("data_obs").unwrap();
    assert_eq!(ds.num_entries, 3);
    assert_eq!(ds.columns[0], vec![1.0, 2.0, 3.0]);

    // 2. Huge fEntries = 2^62 (previously caused 5.8e17-byte request / capacity overflow panic!)
    let err_huge = build_inline_ws(1_i64 << 62, 3, &[1.0, 2.0, 3.0]).unwrap_err();
    assert!(
        err_huge.contains("exceeds maximum allowed limit"),
        "expected fEntries cap error, got: {err_huge}"
    );

    // 3. Truncated inline columns (fEntries = 10, basket only has 3 doubles) -> clean Err!
    let err_trunc = build_inline_ws(10, 3, &[1.0, 2.0, 3.0]).unwrap_err();
    assert!(
        err_trunc.contains("exceeds decoded payload capacity") || err_trunc.contains("decoded"),
        "expected truncated column error, got: {err_trunc}"
    );
}

#[test]
fn ext06_composite_store_huge_entries_returns_clean_err() {
    let infos = Infos::empty();
    let x_var = Object::new("RooRealVar", 1)
        .with("fName", Value::Str("x".into()))
        .with("_value", Value::Float(1.0));
    let sub_store = Object::new("RooVectorDataStore", 1)
        .with("fName", Value::Str("sub".into()))
        .with("_nEntries", Value::Int(0x7FFF_FFFF));
    let pair = Object::new("pair", 1)
        .with("first", Value::Int(0))
        .with("second", Value::Pointer(1));
    let comp = Object::new("RooCompositeDataStore", 1)
        .with("fName", Value::Str("comp".into()))
        .with(
            "_dataMap",
            Value::Array(vec![Value::Object(Box::new(pair))]),
        );
    let ds = Object::new("RooDataSet", 1)
        .with("fName", Value::Str("data_obs".into()))
        .with("_dstore", Value::Pointer(2))
        .with(
            "_vars",
            Value::Object(Box::new(
                Object::new("RooArgSet", 1).with("_list", Value::Array(vec![Value::Pointer(0)])),
            )),
        );

    let mut reader = Reader::new(&infos, 0);
    reader.objects = vec![Some(x_var), Some(sub_store), Some(comp), Some(ds)];

    let all_nodes =
        Object::new("RooArgSet", 1).with("_list", Value::Array(vec![Value::Pointer(0)]));
    let data_list =
        Object::new("RooLinkedList", 1).with("objects", Value::Array(vec![Value::Pointer(3)]));
    let ws_obj = Object::new("RooWorkspace", 8)
        .with("fName", Value::Str("w_comp".into()))
        .with("_allOwnedNodes", Value::Object(Box::new(all_nodes)))
        .with("_dataList", Value::Object(Box::new(data_list)));

    let err = extract_workspace_objects(&reader, &ws_obj, "").unwrap_err();
    assert!(
        err.contains("exceeds"),
        "expected composite-store count error, got: {err}"
    );
}

// ============================================================================
// 2. EXT-19 & REV-PHYS-04: Explicit Workspace Selection, Initial NLL Warning & [nofloat]
// ============================================================================

#[test]
fn ext19_missing_model_config_warns_strict_rejects_and_nonfinite_nll_warns() {
    let mut vars = BTreeMap::new();
    vars.insert(
        "x".into(),
        RooVarDef {
            name: "x".into(),
            title: "x".into(),
            value: 125.0,
            min: 100.0,
            max: 150.0,
            error: 0.0,
            constant: false,
            bins: None,
        },
    );
    vars.insert(
        "mu".into(),
        RooVarDef {
            name: "mu".into(),
            title: "mu".into(),
            value: 125.0,
            min: 110.0,
            max: 140.0,
            error: 1.0,
            constant: false,
            bins: None,
        },
    );
    vars.insert(
        "sigma".into(),
        RooVarDef {
            name: "sigma".into(),
            title: "sigma".into(),
            value: 2.0,
            min: 0.5,
            max: 10.0,
            error: 0.1,
            constant: true,
            bins: None,
        },
    );

    let mut pdfs = BTreeMap::new();
    pdfs.insert(
        "sig_pdf".into(),
        RooPdfDef::Gaussian {
            x: "x".into(),
            mean: "mu".into(),
            sigma: "sigma".into(),
        },
    );

    let mut datasets = BTreeMap::new();
    datasets.insert(
        "my_data".into(),
        RooDataSetDef {
            name: "my_data".into(),
            observables: vec!["x".into()],
            columns: vec![vec![124.0, 125.0, 126.0]],
            cat_columns: Vec::new(),
            weights: None,
            sum_weights: 3.0,
            num_entries: 3,
        },
    );

    let graph = RooWorkspaceGraph {
        name: "ws_no_mc".into(),
        title: String::new(),
        variables: vars,
        categories: BTreeMap::new(),
        formulas: BTreeMap::new(),
        pdfs,
        functions: BTreeMap::new(),
        datasets,
        data_hists: BTreeMap::new(),
        model_configs: Vec::new(),
        snapshots: BTreeMap::new(),
        snapshot_categories: BTreeMap::new(),
        named_sets: BTreeMap::new(),
        discrete_params: Vec::new(),
    };

    // Default compile_workspace succeeds and records warning naming BOTH PDF and dataset!
    let cw = compile_workspace(&graph, &CompileOptions::default()).unwrap();
    assert!(
        cw.warnings.iter().any(|w| {
            w.contains("no ModelConfig") && w.contains("sig_pdf") && w.contains("my_data")
        }),
        "expected heuristic selection warning naming PDF & dataset, got: {:?}",
        cw.warnings
    );

    // Strict mode without explicit pdf_name/data_name rejects cleanly!
    let err = compile_workspace_strict(&graph, &CompileOptions::default()).unwrap_err();
    assert!(
        err.contains("no ModelConfig") && err.contains("sig_pdf") && err.contains("my_data"),
        "expected strict error, got: {err}"
    );

    // Strict mode WITH explicit pdf_name and data_name succeeds without heuristic warning!
    let explicit_opts = CompileOptions {
        pdf_name: Some("sig_pdf".into()),
        data_name: Some("my_data".into()),
        ..CompileOptions::default()
    };
    let cw_strict = compile_workspace_strict(&graph, &explicit_opts).unwrap();
    assert!(
        !cw_strict
            .warnings
            .iter()
            .any(|w| w.contains("heuristically selected")),
        "explicit strict compile should not emit heuristic warning: {:?}",
        cw_strict.warnings
    );

    // Non-finite initial NLL: extreme far-tail event (sigma = 0.01, event 5000 sigma away -> density 0 -> NLL = +inf)
    let mut bad_graph = graph.clone();
    bad_graph.variables.get_mut("sigma").unwrap().value = 0.01;
    bad_graph.variables.get_mut("sigma").unwrap().min = 0.001;
    bad_graph.datasets.get_mut("my_data").unwrap().columns = vec![vec![149.0]];
    bad_graph.datasets.get_mut("my_data").unwrap().sum_weights = 1.0;
    bad_graph.datasets.get_mut("my_data").unwrap().num_entries = 1;
    let cw_inf = compile_workspace(&bad_graph, &explicit_opts).unwrap();
    assert!(
        !cw_inf.model.nll(&cw_inf.model.initial).is_finite(),
        "setup should yield non-finite initial NLL"
    );
    assert!(
        cw_inf
            .warnings
            .iter()
            .any(|w| w.contains("non-finite initial NLL")),
        "expected non-finite initial NLL warning, got: {:?}",
        cw_inf.warnings
    );
}

#[test]
fn rev_phys_04_parametric_datacard_does_not_freeze_nofloat() {
    let dir = scratch_dir("nofloat_param");
    let ws_abs =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/vectors/wave3/hgg_multipdf_ws.root");
    let ws_str = ws_abs.to_str().unwrap();
    let card_path = dir.join("card.txt");
    std::fs::write(
        &card_path,
        format!(
            "\
imax 1
jmax 1
kmax *
---
shapes data_obs ch1 {ws_str} w:data_unw
shapes sig      ch1 {ws_str} w:sig_dcb
shapes bkg      ch1 {ws_str} w:bkg_exp
---
bin ch1
observation -1
---
bin ch1 ch1
process sig bkg
process 0 1
rate 10 50
---
bsys[nofloat] lnN - 1.25
"
        ),
    )
    .unwrap();
    let cw = compile_parametric_datacard(
        &card_path,
        "125",
        &CompileOptions::default(),
        &hep_combine::quiet,
    )
    .unwrap();
    let bsys_idx = cw.model.index("bsys").expect("bsys param exists");
    assert!(
        !cw.model.constant.contains(&bsys_idx),
        "[nofloat] nuisance must NOT be frozen in parametric datacard fits (Combine parity)"
    );
    let _ = std::fs::remove_dir_all(&dir);
}

// ============================================================================
// 3. REV-ARCH-05 & REV-NUM-05: Parser Recursion Cap, Linear Glob, sqrt(0) & pow
// ============================================================================

#[test]
fn rev_arch_05_formula_depth_limit_and_linear_glob() {
    // 4,000 nested parentheses -> clean Err (no stack overflow!)
    let deep_parens = format!("{}1{}", "(".repeat(4000), ")".repeat(4000));
    let err = formula::parse(&deep_parens).unwrap_err();
    assert!(
        err.contains("nesting depth"),
        "expected depth limit error, got: {err}"
    );

    // 4,000 unary minuses -> clean Err
    let deep_neg = format!("{}1", "-".repeat(4000));
    assert!(formula::parse(&deep_neg)
        .unwrap_err()
        .contains("nesting depth"));

    // 4,000 right-associative `^` chain -> clean Err
    let deep_pow = format!("{}1", "2^".repeat(4000));
    assert!(formula::parse(&deep_pow)
        .unwrap_err()
        .contains("nesting depth"));

    // 4,000 nested exp(...) -> clean Err
    let deep_call = format!("{}0{}", "exp(".repeat(4000), ")".repeat(4000));
    assert!(formula::parse(&deep_call)
        .unwrap_err()
        .contains("nesting depth"));

    // Reasonable nesting depth still parses cleanly
    let ok_nested = format!("{}1{}", "(".repeat(50), ")".repeat(50));
    assert_eq!(formula::parse(&ok_nested).unwrap().eval_value(&[]), 1.0);

    // 15-star wildcard against 50-char string (functional correctness; wall-clock bound is in
    // `rev_arch_05_linear_glob_wall_clock_budget` so loaded CI runners do not flake).
    let pat = format!("{}*b", "*a".repeat(15));
    let text = "a".repeat(50);
    assert!(!datacard::matches(&pat, &text));

    // Positive match with 15 stars also fast and exact
    let text_match = format!("{}b", "a".repeat(50));
    assert!(datacard::matches(&pat, &text_match));

    // Character sets, negation, closing bracket as first char, and unclosed `[`
    assert!(datacard::matches("[]a]x", "]x"));
    assert!(datacard::matches("[]a]x", "ax"));
    assert!(!datacard::matches("[]a]x", "bx"));
    assert!(datacard::matches("[!]]x", "ax"));
    assert!(!datacard::matches("[!]]x", "]x"));
    assert!(datacard::matches("a[b", "a[b"));
    assert!(datacard::matches("a**b?c", "axxxbyc"));
}

#[test]
#[ignore = "wall-clock benchmark; run with --ignored"]
fn rev_arch_05_linear_glob_wall_clock_budget() {
    // 15-star wildcard against 50-char string finishes in < 10 ms (linear-time glob).
    let pat = format!("{}*b", "*a".repeat(15));
    let text = "a".repeat(50);
    let t0 = Instant::now();
    assert!(!datacard::matches(&pat, &text));
    let elapsed = t0.elapsed();
    assert!(
        elapsed.as_millis() < 10,
        "15-star wildcard took {:?} (expected < 10 ms)",
        elapsed
    );
}

#[test]
fn rev_num_05_sqrt_zero_and_negative_base_integer_pow() {
    // Direct formula checks
    let e_sqrt = formula::parse("sqrt(@0)").unwrap();
    let (v, g) = e_sqrt.eval_grad(&[0.0]);
    assert_eq!(v, 0.0);
    assert!(
        g[0].is_finite(),
        "sqrt(0) grad must be finite, got {}",
        g[0]
    );
    let (v_ev, d_ev) = e_sqrt.eval(&[0.0], Some(0));
    assert_eq!(v_ev, 0.0);
    assert!(d_ev.is_finite());

    // End-to-end sqrt(r) card evaluates cleanly at r = 0 with finite NLL & converged fit!
    let card_text = "\
imax 1
jmax 1
kmax 1
bin ch
observation 12
bin ch ch
process sig bkg
process 0 1
rate 5 10
lumi lnN 1.05 1.05
sscale rateParam ch sig (sqrt(@0)) r
";
    let card = datacard::parse("sqrt_card.txt", card_text).unwrap();
    let model = Model::new(&card, None).unwrap();
    let p_zero = model.nominal(0.0);
    let (nll0, grad0) = model.nll_and_grad(&p_zero);
    assert!(nll0.is_finite(), "NLL at r=0 must be finite, got {nll0}");
    assert!(
        grad0.iter().all(|x| x.is_finite()),
        "grad at r=0 must be finite, got {grad0:?}"
    );
    let fit_b = fit(&model, &[("r".into(), 0.0)], None, &hep_combine::quiet).unwrap();
    assert!(fit_b.converged && fit_b.nll.is_finite());

    // (-2)^2 with variable exponent: no NaN poisoning in d/dy!
    let e_pow = formula::parse("@0^@1").unwrap();
    let (vp, gp) = e_pow.eval_grad(&[-2.0, 2.0]);
    assert_close(vp, 4.0, 1e-12, 0.0, "(-2)^2 value");
    assert_close(gp[0], -4.0, 1e-12, 0.0, "d/dx (-2)^2");
    assert_close(gp[1], 0.0, 1e-12, 0.0, "d/dy (-2)^2 guarded to 0");
    let (vp2, dp2) = e_pow.eval(&[-2.0, 2.0], Some(1));
    assert_close(vp2, 4.0, 1e-12, 0.0, "eval (-2)^2");
    assert_close(dp2, 0.0, 1e-12, 0.0, "eval d/dy (-2)^2");

    // Card with fixed integer exponent on negative base evaluates finite NLL!
    let pow_card = "\
imax 1
jmax 1
kmax 0
bin ch
observation 14
bin ch ch
process sig bkg
process 0 1
rate 1 10
base_x extArg -2.0 [-5,5]
exp_n extArg 2.0 [const]
pscale rateParam ch sig (@0^@1) base_x,exp_n
";
    let card2 = datacard::parse("pow_card.txt", pow_card).unwrap();
    let model2 = Model::new(&card2, None).unwrap();
    let (nll_p, grad_p) = model2.nll_and_grad(&model2.initial);
    assert!(
        nll_p.is_finite(),
        "pow(-2, 2) NLL must be finite, got {nll_p}"
    );
    assert!(
        grad_p.iter().all(|g| g.is_finite()),
        "pow(-2, 2) grad must be finite, got {grad_p:?}"
    );
}

// ============================================================================
// 4. REV-PHYS-01, REV-PHYS-03, REV-PHYS-06.1, REV-PHYS-07: Shapes & Cards
// ============================================================================

#[test]
fn rev_phys_01_negative_integral_template_hard_error_and_zero_rate_ok() {
    let dir = scratch_dir("phys01_neg_template");
    let root_path = dir.join("shapes.root");
    write_root_hists(
        &root_path,
        vec![
            make_th1d("data_obs", &[10.0, 10.0], None),
            make_th1d("sig", &[-5.0, 2.0], None), // negative integral = -3.0
            make_th1d("bkg", &[8.0, 12.0], None),
            make_th1d("zero_proc", &[0.0, 0.0], None),
        ],
    );

    // Negative integral with rate -1 -> hard Err!
    let card_neg = dir.join("neg.txt");
    std::fs::write(
        &card_neg,
        "\
imax 1
jmax 1
kmax 0
shapes * * shapes.root $PROCESS
bin ch
observation -1
bin ch ch
process sig bkg
process 0 1
rate -1 -1
",
    )
    .unwrap();
    let err =
        hep_combine::load(card_neg.to_str().unwrap(), "125", &hep_combine::quiet).unwrap_err();
    assert!(
        err.to_string().contains("non-positive integral"),
        "expected hard error on negative-integral template, got: {err}"
    );

    // Intentional zero-rate process with rate = 0 and all-zero histogram still loads cleanly!
    let card_zero = dir.join("zero_ok.txt");
    std::fs::write(
        &card_zero,
        "\
imax 1
jmax 1
kmax 0
shapes * * shapes.root $PROCESS
bin ch
observation -1
bin ch ch
process zero_proc bkg
process 0 1
rate 0 -1
",
    )
    .unwrap();
    let (_, m_ok) =
        hep_combine::load(card_zero.to_str().unwrap(), "125", &hep_combine::quiet).unwrap();
    assert_eq!(m_ok.bins.len(), 2);

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn rev_phys_03_gmn_rate_minus1_gmn0_mismatch_and_combine_cards_keep_zero_rate_lnn() {
    let dir = scratch_dir("phys03_gmn");
    let root_path = dir.join("shapes.root");
    write_root_hists(
        &root_path,
        vec![
            make_th1d("data_obs", &[2.0, 3.0, 5.0, 6.0, 12.0], None),
            make_th1d("sig", &[1.0, 1.0, 1.0, 1.0, 1.0], None),
            make_th1d("bkg", &[1.0, 2.0, 3.0, 4.0, 10.0], None), // integral = 20.0
        ],
    );

    // 1. gmN 10 with alpha = 2.0 and rate -1 on shape process (integral 20) MUST be accepted!
    let card_m1 = dir.join("gmn_m1.txt");
    std::fs::write(
        &card_m1,
        "\
imax 1
jmax 1
kmax 1
shapes * * shapes.root $PROCESS
bin ch
observation -1
bin ch ch
process sig bkg
process 0 1
rate -1 -1
cr gmN 10 - 2.0
",
    )
    .unwrap();
    let (_, m) = hep_combine::load(card_m1.to_str().unwrap(), "125", &hep_combine::quiet).unwrap();
    // At nominal (cr = N+1 = 11): bkg = 2.0 * 11 * [1,2,3,4,10]/20 = [1.1, 2.2, 3.3, 4.4, 11.0]
    let y = m.cell_yields(&m.nominal(1.0));
    let bkg_yields: Vec<f64> = m
        .cells
        .iter()
        .enumerate()
        .filter(|(_, (_, p))| p == "bkg")
        .map(|(i, _)| y[i])
        .collect();
    let expected = [1.1, 2.2, 3.3, 4.4, 11.0];
    for (k, (&got, &exp)) in bkg_yields.iter().zip(&expected).enumerate() {
        assert_close(got, exp, 1e-12, 0.0, &format!("gmN rate -1 bin {k}"));
    }

    // 2. gmN 0 with rate 0 and non-empty template (integral 20) MUST be rejected loudly!
    let card_gmn0 = dir.join("gmn0.txt");
    std::fs::write(
        &card_gmn0,
        "\
imax 1
jmax 1
kmax 1
shapes * * shapes.root $PROCESS
bin ch
observation -1
bin ch ch
process sig bkg
process 0 1
rate -1 0
cr gmN 0 - 0.5
",
    )
    .unwrap();
    let err0 =
        hep_combine::load(card_gmn0.to_str().unwrap(), "125", &hep_combine::quiet).unwrap_err();
    assert!(
        err0.to_string().contains("Mismatch in normalizations"),
        "expected normalization mismatch error for gmN 0 + non-empty template, got: {err0}"
    );

    // 3. combine-cards MUST NOT drop `lnN` on a zero-rate process (e.g. gmN 0 background)!
    let c_sr = datacard::parse_raw(
        "sr.txt",
        "\
imax 1
jmax 1
kmax 2
bin sr
observation 5
bin sr sr
process sig bkg
process 0 1
rate 4 0
cr gmN 0 - 0.5
tf lnN - 1.20
",
    )
    .unwrap();
    let c_other = datacard::parse_raw(
        "other.txt",
        "\
imax 1
jmax 1
kmax 1
bin other
observation 12
bin other other
process sig bkg
process 0 1
rate 2 10
lumi lnN 1.02 1.02
",
    )
    .unwrap();
    let combined = combine_datacards(
        &[(Some("A".into()), c_sr), (Some("B".into()), c_other)],
        &CombineCardsOptions::default(),
    )
    .unwrap();
    assert!(
        combined.lognormals.iter().any(|l| l.name == "tf"),
        "combine-cards must retain lnN 'tf' on zero-rate gmN 0 process, got: {:?}",
        combined
            .lognormals
            .iter()
            .map(|l| &l.name)
            .collect::<Vec<_>>()
    );

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn rev_phys_06_channel_and_mass_substituted_in_shapes_file_path() {
    let dir = scratch_dir("phys06_path_subst");
    write_root_hists(
        &dir.join("chA_125.root"),
        vec![
            make_th1d("data_obs", &[15.0, 20.0], None),
            make_th1d("sig", &[5.0, 5.0], None),
            make_th1d("bkg", &[10.0, 15.0], None),
        ],
    );
    write_root_hists(
        &dir.join("chB_125.root"),
        vec![
            make_th1d("data_obs", &[8.0, 12.0], None),
            make_th1d("sig", &[3.0, 4.0], None),
            make_th1d("bkg", &[5.0, 8.0], None),
        ],
    );
    let card_path = dir.join("card.txt");
    std::fs::write(
        &card_path,
        "\
imax 2
jmax 1
kmax 1
shapes * * $CHANNEL_$MASS.root $PROCESS
bin chA chB
observation -1 -1
bin chA chA chB chB
process sig bkg sig bkg
process 0 1 0 1
rate -1 -1 -1 -1
lumi lnN 1.02 1.02 1.02 1.02
",
    )
    .unwrap();
    let (_, m) =
        hep_combine::load(card_path.to_str().unwrap(), "125", &hep_combine::quiet).unwrap();
    assert_eq!(m.bins.len(), 4);
    let res = fit(&m, &[], None, &hep_combine::quiet).unwrap();
    assert!(res.converged);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn rev_phys_07_constr_rename_shape_split_r_param_and_anchored_turnoff() {
    let dir = scratch_dir("phys07_edits");
    write_root_hists(
        &dir.join("shapes.root"),
        vec![
            make_th1d("data_obs", &[12.0, 18.0], None),
            make_th1d("sig", &[4.0, 6.0], None),
            make_th1d("bkg", &[8.0, 12.0], None),
            make_th1d("bkg_jesUp", &[9.0, 11.0], None),
            make_th1d("bkg_jesDown", &[7.0, 13.0], None),
        ],
    );

    // 1. `nuisance edit split` on a shape systematic populates shape_rename_map and loads cleanly!
    let split_card = dir.join("split_shape.txt");
    std::fs::write(
        &split_card,
        "\
imax 1
jmax 1
kmax 1
shapes * * shapes.root $PROCESS $PROCESS_$SYSTEMATIC
bin ch
observation -1
bin ch ch
process sig bkg
process 0 1
rate -1 -1
jes shape - 1.0
nuisance edit split bkg ch jes jes_a jes_b 0.6 0.8
",
    )
    .unwrap();
    let parsed_split = hep_combine::read(split_card.to_str().unwrap()).unwrap();
    assert_eq!(
        parsed_split
            .shape_rename_map
            .get(&("jes_a".into(), "ch".into(), "bkg".into()))
            .map(String::as_str),
        Some("jes")
    );
    assert_eq!(
        parsed_split
            .shape_rename_map
            .get(&("jes_b".into(), "ch".into(), "bkg".into()))
            .map(String::as_str),
        Some("jes")
    );
    let (_, m_split) =
        hep_combine::load(split_card.to_str().unwrap(), "125", &hep_combine::quiet).unwrap();
    let fit_split = fit(&m_split, &[], None, &hep_combine::quiet).unwrap();
    assert!(fit_split.converged);

    // 2. `nuisance edit rename` updates `card.constrs[*].args`!
    let constr_card = datacard::parse(
        "constr_rename.txt",
        "\
imax 1
jmax 1
kmax 1
bin ch
observation 12
bin ch ch
process sig bkg
process 0 1
rate 4 8
old_s lnN 1.05 1.05
reg constr (@0) old_s 1.0
nuisance edit rename old_s new_s
",
    )
    .unwrap();
    assert_eq!(constr_card.constrs[0].args, vec!["new_s".to_string()]);
    let m_constr = Model::new(&constr_card, None).unwrap();
    assert!(
        fit(&m_constr, &[], None, &hep_combine::quiet)
            .unwrap()
            .converged
    );

    // 3. `r param` with negative lower bound accepted!
    let r_neg = datacard::parse(
        "r_neg.txt",
        "\
imax 1
jmax 1
kmax 1
bin ch
observation 10
bin ch ch
process sig bkg
process 0 1
rate 5 10
r param 0 1 [-2,2]
",
    )
    .unwrap();
    assert_eq!(r_neg.params[0].bounds(), (-2.0, 2.0));

    // 4. `turnoff=ggH` does NOT zero `ggH_hgg`!
    let turnoff_card = datacard::parse(
        "turnoff.txt",
        "\
imax 1
jmax 2
kmax 0
bin ch
observation 35
bin ch ch ch
process ggH ggH_hgg bkg
process -1 0 1
rate 10 15 20
",
    )
    .unwrap();
    let mut m_to = Model::new(&turnoff_card, None).unwrap();
    apply_physics_model(
        &mut m_to,
        &PhysicsModelSpec::new(
            "multiSignalModel",
            vec!["turnoff=ggH".into(), "map=.*/ggH_hgg:r_hgg[1,0,5]".into()],
        ),
    )
    .unwrap();
    let y_to = m_to.cell_yields(&m_to.initial);
    assert_close(y_to[0], 0.0, 1e-12, 0.0, "ggH turned off");
    assert_close(
        y_to[1],
        15.0,
        1e-12,
        0.0,
        "ggH_hgg MUST NOT be zeroed by turnoff=ggH",
    );
    assert_close(y_to[2], 20.0, 1e-12, 0.0, "bkg untouched");

    let _ = std::fs::remove_dir_all(&dir);
}

// ============================================================================
// 5. REV-PHYS-02 & REV-PHYS-05: STXS/SMEFT Decay Scaling, HEL Rejection, MH Warning & VH
// ============================================================================

#[test]
fn rev_phys_02_stxs_smeft_bin_rules_include_decay_and_hel_is_rejected() {
    let eft_card = "\
imax 1
jmax 2
kmax 0
bin ch
observation 40
bin ch ch ch
process ggH_0J_hgg ggH_hgg bkg
process -1 0 1
rate 10 10 20
";
    let card = datacard::parse("eft.txt", eft_card).unwrap();

    // 1. stage1_2_smeft: bin-matched `ggH_0J_hgg` MUST include partial/total width scaling!
    let mut m = Model::new(&card, None).unwrap();
    apply_physics_model(
        &mut m,
        &PhysicsModelSpec::new("STXStoSMEFTModel", vec!["preset=stage1_2_smeft".into()]),
    )
    .unwrap();

    let mut p_hw = m.initial.clone();
    p_hw[m.index("cHW").unwrap()] = 1.0;
    let y_hw = m.cell_yields(&p_hw);
    assert_close(y_hw[0], 8.1288032454, 1e-3, 0.0, "ggH_0J_hgg at cHW=1");
    assert_close(
        y_hw[0],
        y_hw[1],
        1e-10,
        0.0,
        "ggH_0J_hgg matches factorized at cHW=1",
    );

    let mut p_hb = m.initial.clone();
    p_hb[m.index("cHB").unwrap()] = 1.0;
    let y_hb = m.cell_yields(&p_hb);
    assert_close(y_hb[0], 4.2084168337, 1e-3, 0.0, "ggH_0J_hgg at cHB=1");
    assert_close(
        y_hb[0],
        y_hb[1],
        1e-10,
        0.0,
        "ggH_0J_hgg matches factorized at cHB=1",
    );

    let mut p_hg = m.initial.clone();
    p_hg[m.index("cHG").unwrap()] = 1.0;
    let y_hg = m.cell_yields(&p_hg);
    assert_close(
        y_hg[0],
        11.855802912,
        1e-3,
        0.0,
        "ggH_0J_hgg at cHG=1 (with total width)",
    );

    // Also verify `expand_equations=1` applies decay/width scaling to bin-matched `ggH_0J_hgg`
    let mut m_exp = Model::new(&card, None).unwrap();
    apply_physics_model(
        &mut m_exp,
        &PhysicsModelSpec::new(
            "STXStoSMEFTModel",
            vec!["preset=stage1_2_smeft".into(), "expand_equations=1".into()],
        ),
    )
    .unwrap();
    let mut p_exp = m_exp.initial.clone();
    p_exp[m_exp.index("cHW").unwrap()] = 0.1;
    let y_exp = m_exp.cell_yields(&p_exp);
    assert!(
        (y_exp[0] - 10.0).abs() > 0.1,
        "expanded stage1_2_smeft ggH_0J_hgg must depend on cHW, got {}",
        y_exp[0]
    );

    // 2. STXStoEFTModel (HEL basis) without paramFile MUST error instead of silent Warsaw alias!
    for hel_name in ["STXStoEFTModel", "Stage0ToEFT", "AllStagesToEFT"] {
        let mut m_hel = Model::new(&card, None).unwrap();
        let err =
            apply_physics_model(&mut m_hel, &PhysicsModelSpec::new(hel_name, vec![])).unwrap_err();
        assert!(
            err.contains("HEL") && err.contains("paramFile="),
            "{hel_name} must reject silent Warsaw alias: {err}"
        );
    }
}

#[test]
fn rev_phys_05_dead_mh_warning_and_vh_weighting_0642() {
    let vh_card = "\
imax 1
jmax 4
kmax 0
bin ch
observation 60
bin ch ch ch ch ch
process WH_hbb ZH_hbb VH_hbb qqH_hbb bkg
process -3 -2 -1 0 1
rate 10 10 10 10 20
";
    let card = datacard::parse("vh.txt", vh_card).unwrap();
    let mut m = Model::new(&card, None).unwrap();
    let summary = apply_physics_model(
        &mut m,
        &PhysicsModelSpec::new("c7", vec!["higgsMassRange=120,130".into()]),
    )
    .unwrap();

    // Wave 4 (PHYS-08): MH now genuinely drives smooth YR4 BR splines inside kappa_H2,
    // so dNLL/dMH is non-zero (no longer dead!) when kappa_W != kappa_Z.
    assert!(
        !summary.notes.iter().any(|n| n.contains("dNLL/dMH == 0")),
        "MH is now active via YR4 BR splines, unexpected dead-MH note: {:?}",
        summary.notes
    );
    let mut p_mh = m.initial.clone();
    p_mh[m.index("kappa_Z").unwrap()] = 1.4;
    let (_, g_mh) = m.nll_and_grad(&p_mh);
    assert!(
        g_mh[m.index("MH").unwrap()].abs() > 1e-4,
        "expected non-zero analytic dNLL/dMH from YR4 BR splines, got {}",
        g_mh[m.index("MH").unwrap()]
    );

    // VH uses r_vh = 0.642 (sigma_ZH / sigma_WH), NOT VBF's 0.364!
    let mut p_kz = m.initial.clone();
    p_kz[m.index("kappa_Z").unwrap()] = 2.0;
    let y_kz = m.cell_yields(&p_kz);
    // VH_hbb = (WH_hbb + 0.642 * ZH_hbb) / 1.642
    let exp_vh_kz = (y_kz[0] + 0.642 * y_kz[1]) / 1.642;
    assert_close(
        y_kz[2],
        exp_vh_kz,
        1e-10,
        0.0,
        "VH_hbb at kappa_Z=2 uses 0.642",
    );
    assert!(
        (y_kz[2] - y_kz[3]).abs() > 3.0,
        "VH must differ from qqH (VBF 0.364)"
    );

    let mut p_kw = m.initial.clone();
    p_kw[m.index("kappa_W").unwrap()] = 2.0;
    let y_kw = m.cell_yields(&p_kw);
    let exp_vh_kw = (y_kw[0] + 0.642 * y_kw[1]) / 1.642;
    assert_close(
        y_kw[2],
        exp_vh_kw,
        1e-10,
        0.0,
        "VH_hbb at kappa_W=2 uses 0.642",
    );
}

// ============================================================================
// 6. REV-PHYS-08: Transfer Multi-Bin Density Drift & Stale cell_stats / bb
// ============================================================================

#[test]
fn rev_phys_08_transfer_multibin_density_zero_drift_and_stale_cell_stats_cleared() {
    let card = datacard::parse(
        "transfer_density.txt",
        "\
imax 4
jmax 1
kmax 0
bin CR__b1 CR__b2 SR__b1 SR__b2
observation 50 30 35 20
bin CR__b1 CR__b1 CR__b2 CR__b2 SR__b1 SR__b1 SR__b2 SR__b2
process sig bkg sig bkg sig bkg sig bkg
process 0 1 0 1 0 1 0 1
rate 0 1 0 1 10 1 5 1
",
    )
    .unwrap();
    let mut m = Model::new(&card, None).unwrap();

    // Attach a multi-bin Density template to CR bkg cells (1 and 3) with h0 = [1.0, 0.0]!
    // Previously cell 1 got rate = 1.0, then cell 3 patched h0[1] = 0.5 -> sum 1.5 -> cell 1 drifted to 0.667!
    m.structure_mut().templates.push(Template {
        cells: vec![1, 3],
        h0: vec![1.0, 0.0],
        morphs: Vec::new(),
        mode: TemplateMode::Density,
        log: false,
        integral: 1.0,
        err: vec![0.1, 0.0],
    });
    // Also simulate stale per-process Poisson CellStat on CR bkg cell 1, and bb=true on CR__b1 and SR__b1!
    let stat_p = m.add_parameter("prop_CR_bkg_0", 4.0, (0.0, 50.0)).unwrap();
    m.poisson.push(stat_p);
    m.gobs[stat_p] = 4.0;
    m.structure_mut().cell_stats.push(CellStat {
        param: stat_p,
        cell: 1,
        poisson: Some(4.0),
    });
    m.bb[0] = true; // CR__b1: only bkg had MC error -> should become false!
    m.bb[2] = true; // SR__b1: sig still has rel_err = 0.10 -> should stay true!
    m.structure_mut().rel_err[1] = 0.2;
    m.structure_mut().rel_err[4] = 0.1; // SR__b1 sig
    m.structure_mut().rel_err[5] = 0.15; // SR__b1 bkg

    let spec = TransferRegionSpec {
        process: "bkg".into(),
        base_region: RegionTarget::Bins(vec!["CR__b1".into(), "CR__b2".into()]),
        targets: vec![TransferTargetSpec {
            region: RegionTarget::Bins(vec!["SR__b1".into(), "SR__b2".into()]),
            process: None,
            transfer_exprs: vec!["0.5".into(), "0.5".into()],
        }],
        param_prefix: "qcd".into(),
        extra_params: Vec::new(),
        min_yield: 1e-6,
        max_yield_factor: None,
    };
    apply_transfer_factors(&mut m, &spec).unwrap();

    // 1. ZERO normalization drift: setting qcd_bin_0 = 50, qcd_bin_1 = 30 yields EXACTLY 50 and 30!
    let mut p = m.initial.clone();
    p[m.index("qcd_bin_0").unwrap()] = 50.0;
    p[m.index("qcd_bin_1").unwrap()] = 30.0;
    let y = m.cell_yields(&p);
    assert_close(
        y[1],
        50.0,
        1e-12,
        0.0,
        "CR__b1 bkg zero normalization drift",
    );
    assert_close(
        y[3],
        30.0,
        1e-12,
        0.0,
        "CR__b2 bkg zero normalization drift",
    );
    assert_close(y[5], 25.0, 1e-12, 0.0, "SR__b1 bkg = 0.5 * 50");
    assert_close(y[7], 15.0, 1e-12, 0.0, "SR__b2 bkg = 0.5 * 30");

    // 2. Stale cell_stats on cell 1 removed & frozen; bb recomputed cleanly!
    assert!(
        !m.cell_stats.iter().any(|s| s.cell == 1),
        "stale cell_stat on converted cell 1 must be removed"
    );
    assert!(
        m.constant.contains(&stat_p),
        "dropped cell_stat param must be frozen"
    );
    assert!(
        !m.poisson.contains(&stat_p),
        "dropped cell_stat poisson term must be removed"
    );
    assert!(
        !m.bb[0],
        "CR__b1 bb flag must be cleared when no MC error remains"
    );
    assert!(
        m.bb[2],
        "SR__b1 bb flag must be preserved because signal still has rel_err"
    );
}

// ============================================================================
// 7. REV-PHYS-09 & REV-STAT-07.2: Zeroth-Order Ridge Target & Pure Asimov bias_test
// ============================================================================

#[test]
fn rev_phys_09_zeroth_ridge_targets_one_and_bias_test_independent_of_n_obs() {
    let card_text = "\
imax 3
jmax 3
kmax 0
bin reco0 reco1 reco2
observation 120 130 110
bin reco0 reco0 reco0 reco0 reco1 reco1 reco1 reco1 reco2 reco2 reco2 reco2
process gen0 gen1 gen2 bkg gen0 gen1 gen2 bkg gen0 gen1 gen2 bkg
process -2 -1 0 1 -2 -1 0 1 -2 -1 0 1
rate 70 20 5 40 20 70 20 40 5 20 70 40
";
    let card = datacard::parse("unfold_3bin.txt", card_text).unwrap();
    let mut base = Model::new(&card, None).unwrap();
    let pois = vec!["gen0".into(), "gen1".into(), "gen2".into()];

    // 1. Default RegOrder::Zeroth targets 1.0 -> SM truth [1, 1, 1] has ZERO bias & ZERO penalty!
    let cfg_z = UnfoldConfig::new(pois.clone(), RegOrder::Zeroth, Some(0.2));
    let bt_sm = bias_test(&base, &cfg_z, &[1.0, 1.0, 1.0], &hep_combine::quiet).unwrap();
    assert_close(
        bt_sm.max_abs_bias,
        0.0,
        1e-6,
        0.0,
        "zeroth-order ridge zero bias at SM=1",
    );
    assert_close(
        bt_sm.result.reg_norm_sq,
        0.0,
        1e-10,
        0.0,
        "zeroth-order ridge zero norm at SM=1",
    );

    // Configurable custom reference (e.g. 0.0) works via unfold_with_reference
    let r_ref1 = unfold(&base, &cfg_z, &hep_combine::quiet).unwrap();
    let r_ref0 = unfold_with_reference(&base, &cfg_z, 0.0, &hep_combine::quiet).unwrap();
    assert!(
        r_ref1.values.iter().sum::<f64>() > r_ref0.values.iter().sum::<f64>() + 0.1,
        "reference=1.0 sum ({}) should exceed reference=0.0 sum ({})",
        r_ref1.values.iter().sum::<f64>(),
        r_ref0.values.iter().sum::<f64>()
    );

    // 2. REV-STAT-07.2: With autoMCStats (`bb = true`), bias_test MUST be completely independent
    // of observed `n_obs`!
    for b in 0..base.bins.len() {
        base.bb[b] = true;
    }
    for c in 0..base.cells.len() {
        base.structure_mut().rel_err[c] = 0.08;
    }
    let truth = [0.8, 1.3, 0.9];
    let cfg_unreg = UnfoldConfig::new(pois.clone(), RegOrder::Second, None);
    let m_obs_a = base.with_data(Some(vec![10.0, 20.0, 30.0]), None, None);
    let m_obs_b = base.with_data(Some(vec![9999.0, 1.0, 5000.0]), None, None);

    let bt_a = bias_test(&m_obs_a, &cfg_unreg, &truth, &hep_combine::quiet).unwrap();
    let bt_b = bias_test(&m_obs_b, &cfg_unreg, &truth, &hep_combine::quiet).unwrap();
    assert_close(
        bt_a.max_abs_bias,
        0.0,
        1e-5,
        0.0,
        "BB-lite bias_test closure (obs A)",
    );
    assert_close(
        bt_b.max_abs_bias,
        0.0,
        1e-5,
        0.0,
        "BB-lite bias_test closure (obs B)",
    );
    for i in 0..3 {
        assert_close(
            bt_a.fitted[i],
            bt_b.fitted[i],
            1e-12,
            0.0,
            &format!("bias_test fitted[{i}] independent of n_obs"),
        );
        assert_close(
            bt_a.errors[i],
            bt_b.errors[i],
            1e-12,
            0.0,
            &format!("bias_test errors[{i}] independent of n_obs"),
        );
    }
}
