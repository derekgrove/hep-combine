//! TOML, HS3 and pyhf models.

use hep_combine::datacard;
use hep_combine::hs3::{
    apply_pyhf_patch, import_model_from_hs3_json, import_pyhf_json, model_to_hs3, model_to_pyhf,
    pyhf_workspace_sha256,
};
use hep_combine::model::Model;
use hep_combine::workspace::declarative::export_declarative_toml;
use hep_combine::workspace::{export_hs3_json, parse_declarative_toml, parse_hs3_json};
use hep_root::write::{Column, Directory, Options, Tree};
use serde_json::{json, Value};

/// A Gaussian signal on an exponential background.
const SIGNAL_ON_BACKGROUND: &str = r#"
[[observable]]
name = "mass"
min = 100.0
max = 180.0
[[parameter]]
name = "mean"
initial = 125.0
bounds = [110.0, 140.0]
poi = true
[[parameter]]
name = "slope"
initial = -0.03
bounds = [-1.0, 0.0]
[[parameter]]
name = "fraction"
initial = 0.2
bounds = [0.0, 1.0]
[[category]]
name = "region"
states = ["u", "v"]
[[pdf]]
name = "signal"
kind = "gaussian"
x = "mass"
mean = "mean"
sigma = 2.0
[[pdf]]
name = "background"
kind = "exponential"
x = "mass"
lambda = "slope"
[[pdf]]
name = "total"
kind = "add"
pdfs = ["signal", "background"]
coeffs = ["fraction"]
"#;

/// Two counting bins with an asymmetric lnN, a gmN, a rateParam and a constrained parameter.
const CARD: &str = "
imax 2
jmax 1
kmax *
bin          a     b
observation  12    30
bin          a     a     b     b
process      sig   bkg   sig   bkg
process      0     1     0     1
rate         3.0   10.0  1.5   28.0
lumi  lnN    1.02  1.02  1.02  1.02
scale lnN    -     0.9/1.2  -  1.1
stat  gmN 25 -     0.4   -     -
norm  rateParam b bkg 1.0 [0.1,5.0]
norm  param  1.0  0.2
";

fn card_model() -> Model {
    Model::new(&datacard::parse("card.txt", CARD).unwrap(), None).unwrap()
}

/// The HS3 document of [`card_model`], with its snapshot.
fn card_hs3() -> Value {
    serde_json::from_str(&model_to_hs3(&card_model(), "card").unwrap()).unwrap()
}

/// The same without the snapshot, so that the import reads the standard nodes.
fn card_hs3_nodes() -> Value {
    let mut doc = card_hs3();
    doc.as_object_mut().unwrap().remove("misc");
    doc
}

fn hs3_error(doc: &Value) -> String {
    import_model_from_hs3_json(&doc.to_string())
        .err()
        .unwrap_or_else(|| panic!("accepted {doc}"))
}

fn toml_error(text: &str) -> String {
    parse_declarative_toml(text, None)
        .err()
        .unwrap_or_else(|| panic!("accepted {text}"))
}

/// Every prefix of a valid document is an error or a model, not a panic.
#[test]
fn truncated_documents() {
    for end in 0..SIGNAL_ON_BACKGROUND.len() {
        let _ = parse_declarative_toml(&SIGNAL_ON_BACKGROUND[..end], None);
    }
    let graph = parse_declarative_toml(SIGNAL_ON_BACKGROUND, None).unwrap();
    let parametric = export_hs3_json(&graph).unwrap();
    let pyhf = r#"{"channels":[{"name":"c","samples":[{"name":"s","data":[1.0],"modifiers":[
        {"name":"mu","type":"normfactor","data":null}]}]}],"observations":[{"name":"c","data":[1.0]}],
        "measurements":[{"name":"m","config":{"poi":"mu","parameters":[]}}],"version":"1.0.0"}"#;
    import_pyhf_json(pyhf).unwrap();
    for (text, step) in [(parametric.as_str(), 7), (pyhf, 1)] {
        for end in (0..text.len()).step_by(step) {
            assert!(parse_hs3_json(&text[..end], None).is_err());
            assert!(import_model_from_hs3_json(&text[..end]).is_err());
            assert!(import_pyhf_json(&text[..end]).is_err());
        }
    }
}

/// Numbers that need an exponent or have no fraction are written as TOML floats of the same value.
#[test]
fn huge_and_tiny_numbers_survive_toml() {
    let text = r#"
        [[parameter]]
        name = "x"
        initial = 1e-300
        bounds = [-1e20, 2e28]
        [[parameter]]
        name = "y"
        initial = 1e15
        bounds = [0.0, 1e19]
    "#;
    let graph = parse_declarative_toml(text, None).unwrap();
    let written = export_declarative_toml(&graph).unwrap();
    let again = parse_declarative_toml(&written, None).unwrap_or_else(|e| panic!("{e}\n{written}"));
    assert_eq!(format!("{graph:?}"), format!("{again:?}"));
}

/// TOML has control characters in strings as escapes only, U+007F included.
#[test]
fn control_characters_survive_toml() {
    let text = r#"
        [[parameter]]
        name = "x"
        initial = 1.0
        title = "a\u007Fb\u0001c\"\\ \n"
    "#;
    let graph = parse_declarative_toml(text, None).unwrap();
    let written = export_declarative_toml(&graph).unwrap();
    let again = parse_declarative_toml(&written, None).unwrap_or_else(|e| panic!("{e}\n{written}"));
    assert_eq!(format!("{graph:?}"), format!("{again:?}"));
}

/// Reject non-finite TOML values (`nan` and `inf`) for parameter fields.
#[test]
fn invalid_numbers_in_toml() {
    for (field, value) in [
        ("initial", "nan"),
        ("initial", "\"1.0\""),
        ("bounds", "[nan, 1.0]"),
        ("bounds", "[2.0, 1.0]"),
        ("bounds", "[1.0]"),
        ("bounds", "\"wide\""),
        ("error", "-1.0"),
    ] {
        let error = toml_error(&format!("[[parameter]]\nname = \"x\"\n{field} = {value}\n"));
        assert!(
            error.contains("'x'") || error.contains("NaN"),
            "{field} = {value}: {error}"
        );
    }
}

/// A PDF (or function) that is the product of one other.
fn product(section: &str, name: &str, factor: &str) -> String {
    format!("[[{section}]]\nname = \"{name}\"\nkind = \"product\"\nfactors = [\"{factor}\"]\n")
}

#[test]
fn cyclic_pdfs() {
    for (length, expected) in [
        (1, "cycle"),
        (2, "cycle"),
        (100, "cycle"),
        (5000, "too deeply"),
    ] {
        let mut text = String::new();
        for i in 0..length {
            let factor = format!("p{}", (i + 1) % length);
            text += &product("pdf", &format!("p{i}"), &factor);
        }
        let error = toml_error(&text);
        assert!(error.contains(expected), "{length}: {error}");
    }
}

/// PDFs and functions nested too deeply for recursion are refused, not a stack overflow.
#[test]
fn deeply_nested_pdfs_and_functions() {
    for (section, innermost) in [("pdf", "total"), ("function", "mean")] {
        // In the order of the names, the outermost or the innermost comes first.
        for is_outermost_first in [false, true] {
            let nested = |depth: usize| {
                let mut text = SIGNAL_ON_BACKGROUND.to_string();
                let mut last = innermost.to_string();
                for i in 0..depth {
                    let number = if is_outermost_first { depth - i } else { i };
                    let name = format!("n{number:06}");
                    text += &product(section, &name, &last);
                    last = name;
                }
                text
            };
            parse_declarative_toml(&nested(900), None).unwrap();
            let error = toml_error(&nested(50_000));
            assert!(error.contains("nested too deeply"), "{error}");
        }
    }
}

/// A count in a document does not decide how much memory is allocated.
#[test]
fn huge_counts() {
    let hist_sum = r#"
        [[function]]
        name = "h"
        kind = "cms_hist_sum"
        x = "mass"
        bin_edges = [100.0, 180.0]
        storage = [[1.0]]
    "#;
    let data_hist = r#"
        [[data_hist]]
        name = "h"
        observables = ["mass"]
        counts = [1.0]
    "#;
    for (entry, counts) in [
        (hist_sum, "n_procs = 9223372036854775807"),
        (hist_sum, "n_procs = 1\nn_morphs = 9223372036854775807"),
        (data_hist, "nbins = 9223372036854775807"),
    ] {
        let error = toml_error(&[SIGNAL_ON_BACKGROUND, entry, counts].concat());
        assert!(
            error.contains("'h'") && error.contains("exceeds"),
            "{counts}: {error}"
        );
    }
}

/// The observables that a model has by default come in the same order in every run.
#[test]
fn order_of_default_observables() {
    let mut text = SIGNAL_ON_BACKGROUND.to_string();
    for i in 0..8 {
        text += &format!(
            r#"
            [[category]]
            name = "cat{i}"
            states = ["u", "v"]
            [[pdf]]
            name = "sim{i}"
            kind = "simultaneous"
            index_cat = "cat{i}"
            channels = {{ u = "signal", v = "background" }}
            "#
        );
    }
    text += r#"
        [[pdf]]
        name = "all"
        kind = "product"
        pdfs = ["sim7", "sim2", "sim0", "sim1", "sim3", "sim4", "sim5", "sim6"]
        [model]
        pdf = "all"
    "#;
    let graph = parse_declarative_toml(&text, None).unwrap();
    let expected = "mass cat0 cat1 cat2 cat3 cat4 cat5 cat6 cat7";
    assert_eq!(graph.model_configs[0].observables.join(" "), expected);
}

/// Columns of a TTree keep their values or are refused.
#[test]
fn root_tree_columns() {
    let dir = std::env::temp_dir().join(format!("hc_declarative_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let columns = [
        ("mass", Column::F64(vec![110.0, 120.0])),
        ("nan", Column::F64(vec![110.0, f64::NAN])),
        ("u16", Column::U16(vec![1, 0])),
        ("wrapping", Column::I64(vec![1, 1 << 32])),
        ("undeclared", Column::I32(vec![0, 7])),
        ("float", Column::F64(vec![0.0, 1.0])),
    ];
    let columns = columns.map(|(name, column)| (name.to_string(), column));
    let mut file = Directory::default();
    file.add_tree(Tree::new("events", columns.into())).unwrap();
    let options = Options::default();
    file.write_file(dir.join("events.root"), &options).unwrap();
    let load = |mass: &str, region: &str| {
        let text = format!(
            r#"{SIGNAL_ON_BACKGROUND}
            [[dataset]]
            name = "data"
            root_file = "events.root"
            tree = "events"
            branches = {{ mass = "{mass}" }}
            category_branches = {{ region = "{region}" }}
            "#
        );
        parse_declarative_toml(&text, Some(&dir))
    };
    let graph = load("mass", "u16").unwrap();
    let data = &graph.datasets["data"];
    assert_eq!(data.columns, [[110.0, 120.0]]);
    assert_eq!(data.cat_columns, [("region".to_string(), vec![1, 0])]);
    for (mass, region, expected) in [
        ("nan", "u16", "non-finite"),
        ("mass", "wrapping", "4294967296"),
        ("mass", "undeclared", "index 7"),
        ("mass", "float", "unsupported"),
    ] {
        let error = load(mass, region).unwrap_err();
        assert!(error.contains(expected), "{mass}, {region}: {error}");
    }
    std::fs::remove_dir_all(&dir).unwrap();
}

/// A formula would read the name `n-sig` as a difference, so that its placeholder must stay.
#[test]
fn hs3_non_identifier_parameter_names() {
    let text = r#"
        [[parameter]]
        name = "n"
        initial = 7.0
        [[parameter]]
        name = "sig"
        initial = 5.0
        [[parameter]]
        name = "n-sig"
        initial = 3.0
        [[formula]]
        name = "sum"
        expr = "10*@0 + @1"
        dependents = ["n-sig", "n"]
        [[formula]]
        name = "power"
        expr = "@0^2 + @1"
        dependents = ["n-sig", "n"]
    "#;
    let written = export_hs3_json(&parse_declarative_toml(text, None).unwrap()).unwrap();
    let graph = parse_hs3_json(&written, None).unwrap();
    for (name, expected) in [("sum", 37.0), ("power", 16.0)] {
        let formula = &graph.formulas[name];
        let values: Vec<f64> = formula
            .dependents
            .iter()
            .map(|name| graph.variables[name].value)
            .collect();
        let expr = hep_combine::formula::parse(&formula.expression).unwrap();
        assert_eq!(expr.eval_value(&values), expected, "{formula:?}");
    }
}

/// The yields of a sample must have one MC error per bin.
#[test]
fn hs3_sample_errors_of_wrong_length() {
    let mut doc = card_hs3_nodes();
    for errors in [json!([]), json!([0.5, 0.5, 0.5])] {
        doc["distributions"][0]["samples"][0]["data"]["errors"] = errors;
        assert!(hs3_error(&doc).contains("errors"), "{}", hs3_error(&doc));
    }
}

#[test]
fn hs3_shapesys_of_wrong_length() {
    let mut doc = card_hs3_nodes();
    let modifiers = &mut doc["distributions"][0]["samples"][0]["modifiers"];
    modifiers.as_array_mut().unwrap().push(json!({
        "name": "mc", "type": "shapesys", "data": { "vals": [0.1, 0.1, 0.1] }
    }));
    assert!(hs3_error(&doc).contains("'mc'"), "{}", hs3_error(&doc));
}

/// The hash of a snapshot covers the rest of the document only, so an edited snapshot must not be
/// trusted to be consistent.
#[test]
fn hs3_snapshot_with_missing_items() {
    let doc = card_hs3();
    import_model_from_hs3_json(&doc.to_string()).unwrap();
    let snapshot = doc["misc"]["hep_combine"].as_object().unwrap();
    let mut n_lists = 0;
    for (key, value) in snapshot {
        let is_free = ["groups", "ignored_constraints", "param_attributes"].contains(&key.as_str());
        let is_empty = value.as_array().is_none_or(Vec::is_empty);
        if is_free || is_empty {
            continue;
        }
        let mut edited = doc.clone();
        edited["misc"]["hep_combine"][key]
            .as_array_mut()
            .unwrap()
            .remove(0);
        // Fewer constraints, POIs or constants are still a model.
        if ["constraints", "poisson", "pois", "constant"].contains(&key.as_str()) {
            let _ = import_model_from_hs3_json(&edited.to_string());
            continue;
        }
        n_lists += 1;
        let error = hs3_error(&edited);
        assert!(error.contains("misc.hep_combine"), "{key}: {error}");
    }
    assert!(n_lists >= 10, "{n_lists}");
}

#[test]
fn hs3_snapshot_with_indices_out_of_range() {
    let doc = card_hs3();
    for (pointer, value) in [
        ("/pois/0", json!(1000)),
        ("/cell_bin/0", json!(1000)),
        ("/constraints/0/index", json!(1000)),
        ("/poisson/0", json!(1000)),
        ("/lnn/0/cells/0", json!(1000)),
        ("/lnn/0/cells/0", json!(4294967296u64)),
        ("/n_lnn", json!(1000)),
        ("/n_rp", json!(1u64 << 60)),
    ] {
        let mut edited = doc.clone();
        *edited["misc"]["hep_combine"].pointer_mut(pointer).unwrap() = value;
        let error = hs3_error(&edited);
        assert!(error.contains("misc.hep_combine"), "{pointer}: {error}");
    }
}

/// Functions that use each other twice double in size with each level.
#[test]
fn hs3_functions_that_grow_exponentially() {
    let mut doc = card_hs3_nodes();
    let functions = doc["functions"].as_array_mut().unwrap();
    functions.push(json!({ "name": "f0", "type": "generic_function", "expression": "r*r" }));
    for i in 1..200 {
        let expression = format!("f{}+f{}", i - 1, i - 1);
        functions.push(json!({
            "name": format!("f{i}"), "type": "generic_function", "expression": expression
        }));
    }
    let error = hs3_error(&doc);
    assert!(error.contains("'f"), "{error}");
}

#[test]
fn hs3_functions_that_are_invalid() {
    for (expression, expected) in [
        ("f+1", "cyclic"),
        ("@5*2", "@5"),
        ("no_such_function(r)", "no_such_function"),
        ("r*", "'f'"),
        ("", "expression"),
    ] {
        let mut doc = card_hs3_nodes();
        doc["functions"].as_array_mut().unwrap().push(json!({
            "name": "f", "type": "generic_function", "expression": expression, "parameters": ["r"]
        }));
        let error = hs3_error(&doc);
        assert!(error.contains(expected), "{expression}: {error}");
    }
}

/// A channel can have the name that the first bin of another one gets.
#[test]
fn hs3_channel_named_like_a_bin() {
    let sample = |values: Value| {
        json!([{ "name": "s", "data": { "contents": values }, "modifiers": [
            { "name": "mu", "type": "normfactor" }] }])
    };
    let channel = |name: &str, values: Value| {
        json!({ "name": format!("model_{name}"), "type": "histfactory_dist", "channel": name,
            "samples": sample(values) })
    };
    let doc = json!({
        "metadata": { "hs3_version": "0.2" },
        "distributions": [channel("a", json!([1.0, 2.0])), channel("a__b1", json!([3.0]))],
        "data": [
            { "name": "data_a", "type": "binned", "contents": [10.0, 20.0] },
            { "name": "data_a__b1", "type": "binned", "contents": [30.0] }
        ],
        "analyses": [{ "name": "x", "parameters_of_interest": ["mu"] }]
    });
    let model = import_model_from_hs3_json(&doc.to_string()).unwrap();
    assert_eq!(model.cell_bin, [0, 1, 2]);
}

/// The digest of the example in the documentation of `pyhf.utils.digest`, and of numbers that
/// Python writes differently from Rust.
#[test]
fn pyhf_digest_is_that_of_pyhf() {
    for (workspace, digest) in [
        (
            r#"{"a": 2.0, "b": 3.0, "c": 1.0}"#,
            "a38f6093800189b79bc22ef677baf90c75705af2cfc7ff594159eca54eaa7928",
        ),
        (
            r#"{"b":1.0,"a":[1,2.5,1e-5,1e16,1e22,100000.0]}"#,
            "f279d6b0e48194c8dd60eaae4d04717ea91f2d178456cff3a0c6f341f7b0a3f0",
        ),
        (
            r#"{"x\"1.50": [0.6105263157894737, 1.10e-3, -0.0, -0, 123456789012345678901234567890, 5E-324, 9.007199254740993e+15, 1113178120592002.25, 2.98023223876953125e-8], "": null}"#,
            "276c8fb337bd1c124e46eb47311d21b5ee220bb597c6bf602e83ab11b4d5e322",
        ),
        (
            "{\"a\":\"\u{e9}\"}",
            "c6c0a269c3d5a55e9c687d138cc1fcd13962dc2d96c1b9ff1ea01ff4ad4047d3",
        ),
    ] {
        assert_eq!(
            pyhf_workspace_sha256(workspace).unwrap(),
            digest,
            "{workspace}"
        );
    }
}

#[test]
fn json_patch_edge_cases() {
    let base = r#"{"a": [1, 2.0, 3], "b": {"x~y/z": 1}}"#;
    let apply = |patch: Value| apply_pyhf_patch(base, &patch.to_string());
    // RFC 6902 compares numbers by value.
    apply(json!([{ "op": "test", "path": "/a", "value": [1.0, 2, 3.0] }])).unwrap();
    apply(json!([{ "op": "test", "path": "/b/x~0y~1z", "value": 1 }])).unwrap();
    let doc = apply(json!([{ "op": "add", "path": "/a/3", "value": 4 }])).unwrap();
    let doc: Value = serde_json::from_str(&doc).unwrap();
    assert_eq!(doc["a"], json!([1, 2.0, 3, 4]));
    for patch in [
        json!([{ "op": "add", "path": "/a/4", "value": 4 }]),
        json!([{ "op": "remove", "path": "/a/-" }]),
        json!([{ "op": "remove", "path": "" }]),
        json!([{ "op": "replace", "path": "/a/01", "value": 0 }]),
        json!([{ "op": "test", "path": "/a/0", "value": "1" }]),
        json!([{ "op": "move", "from": "/b", "path": "/b/c" }]),
        json!([{ "op": "copy", "path": "/c" }]),
        json!(["add"]),
        json!({ "patches": [] }),
        json!(3),
    ] {
        assert!(apply(patch.clone()).is_err(), "{patch}");
    }
}

/// A workspace whose sample has no events in a bin gives finite numbers in both directions.
#[test]
fn pyhf_bins_without_events() {
    let workspace = json!({
        "channels": [{ "name": "c", "samples": [
            { "name": "sig", "data": [0.0, 2.0], "modifiers": [
                { "name": "mu", "type": "normfactor", "data": null },
                { "name": "jes", "type": "histosys",
                  "data": { "hi_data": [0.0, 2.5], "lo_data": [0.0, 1.5] } }] },
            { "name": "bkg", "data": [0.0, 0.0], "modifiers": [
                { "name": "stat", "type": "staterror", "data": [0.0, 0.0] },
                { "name": "jes", "type": "histosys",
                  "data": { "hi_data": [0.0, 0.0], "lo_data": [0.0, 0.0] } }] }] }],
        "observations": [{ "name": "c", "data": [0.0, 3.0] }],
        "measurements": [{ "name": "m", "config": { "poi": "mu", "parameters": [] } }],
        "version": "1.0.0"
    });
    let model = import_pyhf_json(&workspace.to_string()).unwrap();
    let again = import_pyhf_json(&model_to_pyhf(&model).unwrap()).unwrap();
    for model in [&model, &again] {
        let nll = model.nll(&model.initial);
        assert!(nll.is_finite(), "{nll}");
    }
    assert_eq!(model.nll(&model.initial), again.nll(&again.initial));
}

#[test]
fn pyhf_modifiers_of_wrong_length() {
    for (kind, data) in [
        ("shapesys", json!([1.0])),
        ("staterror", json!([1.0, 1.0, 1.0])),
        (
            "histosys",
            json!({ "hi_data": [1.0, 2.0], "lo_data": [1.0] }),
        ),
        ("normsys", json!({ "hi": 0.0, "lo": 1.0 })),
        ("lumi", json!(null)),
        ("mystery", json!(null)),
    ] {
        let workspace = json!({
            "channels": [{ "name": "c", "samples": [{ "name": "s", "data": [1.0, 2.0], "modifiers": [
                { "name": "mu", "type": "normfactor", "data": null },
                { "name": "m", "type": kind, "data": data }] }] }],
            "observations": [{ "name": "c", "data": [1.0, 2.0] }],
            "measurements": [{ "name": "m", "config": { "poi": "mu", "parameters": [] } }],
            "version": "1.0.0"
        });
        let error = import_pyhf_json(&workspace.to_string()).err();
        assert!(error.is_some_and(|e| e.contains(kind)), "{kind}");
    }
}
