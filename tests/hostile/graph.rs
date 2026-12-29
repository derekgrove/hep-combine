//! Decoding of `RooWorkspace` files: damaged bytes, odd objects and the limits of what is read.

use std::path::{Path, PathBuf};

use hep_combine::workspace::graph::extract_workspace_objects;
use hep_combine::workspace::streamer::{
    normalise, validate_root_file_header, Infos, Object, Reader, Value,
};
use hep_combine::workspace::{
    list_rooworkspaces, parse_rooworkspace_raw_bytes, read_rooworkspace, RooBinning, RooDataSetDef,
    RooWorkspaceGraph,
};
use hep_root::write::{Column, Directory, FileUpdater, Named, Options, Tree};

fn vector(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/vectors/wave3")
        .join(name)
}

fn scratch(name: &str) -> PathBuf {
    let dir =
        std::env::temp_dir().join(format!("hep_combine_hostile_graph_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    dir.join(name)
}

fn text(s: &str) -> Value {
    Value::Str(s.into())
}

fn boxed(o: Object) -> Value {
    Value::Object(Box::new(o))
}

/// A decoded workspace in the making; objects refer to each other by index.
struct Builder {
    objects: Vec<Object>,
}

impl Builder {
    fn new() -> Self {
        Self {
            objects: Vec::new(),
        }
    }

    fn add(&mut self, object: Object) -> Value {
        self.objects.push(object);
        Value::Pointer(self.objects.len() - 1)
    }

    fn var(&mut self, name: &str, value: f64, binning: Option<Object>) -> Value {
        let mut var = Object::new("RooRealVar", 1)
            .with("fName", text(name))
            .with("_value", Value::Float(value));
        if let Some(binning) = binning {
            var = var.with("_binning", boxed(binning));
        }
        self.add(var)
    }

    /// The workspace with the given nodes and data.
    fn extract(self, nodes: Vec<Value>, data: Vec<Value>) -> Result<RooWorkspaceGraph, String> {
        let nodes = Object::new("RooArgSet", 1).with("_list", Value::Array(nodes));
        let data = Object::new("RooLinkedList", 1).with("objects", Value::Array(data));
        let workspace = Object::new("RooWorkspace", 8)
            .with("fName", text("w"))
            .with("_allOwnedNodes", boxed(nodes))
            .with("_dataList", boxed(data));
        let infos = Infos::empty();
        let mut reader = Reader::new(&infos, 0);
        reader.objects = self.objects.into_iter().map(Some).collect();
        extract_workspace_objects(&reader, &workspace, "")
    }

    fn data_set(mut self, vars: Vec<Value>, store: Object) -> Result<RooDataSetDef, String> {
        let vars = Object::new("RooArgSet", 1).with("_list", Value::Array(vars));
        let store = self.add(store);
        let data = Object::new("RooDataSet", 1)
            .with("fName", text("data_obs"))
            .with("_vars", boxed(vars))
            .with("_dstore", store);
        let data = self.add(data);
        let graph = self.extract(vec![], vec![data])?;
        Ok(graph.dataset("data_obs").unwrap().clone())
    }
}

fn binning(class: &str, nbins: i64, lo: f64, hi: f64) -> Object {
    Object::new(class, 1)
        .with("_nbins", Value::Int(nbins))
        .with("_xlo", Value::Float(lo))
        .with("_xhi", Value::Float(hi))
}

fn edges_of(binning: Object) -> Result<Vec<f64>, String> {
    let mut builder = Builder::new();
    let x = builder.var("x", 1.0, Some(binning));
    let graph = builder.extract(vec![x], vec![])?;
    match &graph.var("x").unwrap().bins {
        Some(bins) => bins.checked_edges(),
        None => Ok(Vec::new()),
    }
}

#[test]
fn non_workspace_bytes_are_rejected() {
    let inputs: [&[u8]; 5] = [
        b"",
        b"\0",
        b"\x40\0\0\x04\0\x08",
        b"\xff\xff\xff\xff\xff\xff\xff\xff\xff\xff",
        &[0; 4096],
    ];
    for bytes in inputs {
        parse_rooworkspace_raw_bytes(bytes, 0).unwrap_err();
        parse_rooworkspace_raw_bytes(bytes, u64::MAX).unwrap_err();
    }
}

#[test]
fn files_that_are_cut_off() {
    let whole = std::fs::read(vector("t2w_parametric_ws.root")).unwrap();
    let path = scratch("cut.root");
    for len in (0..whole.len()).step_by(97) {
        std::fs::write(&path, &whole[..len]).unwrap();
        let error = read_rooworkspace(&path, None).unwrap_err();
        assert!(error.contains("ROOT"), "{len} bytes: {error}");
    }
    std::fs::write(&path, &whole).unwrap();
    read_rooworkspace(&path, None).unwrap();
}

#[test]
fn files_with_long_names_and_titles() {
    for len in [100, 200, 300, 2000] {
        let path = scratch(&format!("long_{len}.root"));
        let mut dir = Directory::new();
        dir.add_named(Named::new("n".repeat(len), "t".repeat(len)))
            .unwrap();
        dir.write_file(&path, &Options::default()).unwrap();
        validate_root_file_header(&path).unwrap();
        assert!(list_rooworkspaces(&path).unwrap().is_empty());
        let error = read_rooworkspace(&path, None).unwrap_err();
        assert!(error.contains("no RooWorkspace keys found"), "{error}");
    }
}

#[test]
fn names_of_workspaces() {
    let path = vector("simul_2d_ws.root");
    for name in ["w_simul", "/w_simul", "w_simul/", "w_simul;1"] {
        let graph = read_rooworkspace(&path, Some(name));
        assert_eq!(graph.unwrap().name, "w_simul", "{name}");
    }
    for name in [
        "",
        "/",
        "w",
        "a/w_simul",
        "RooTreeDataStore_data_tree_Tree_data",
    ] {
        let error = read_rooworkspace(&path, Some(name)).unwrap_err();
        assert!(error.contains("key"), "{name:?}: {error}");
    }
}

#[test]
fn types_that_are_malformed() {
    let deep = "vector<".repeat(5000);
    for name in [
        "", "<", ">", "vector<", "map<int", "pair<,>", ",,", "a::", "*", &deep,
    ] {
        normalise(name);
    }
    assert_eq!(normalise("std::vector<int> "), normalise("vector<int>"));
}

#[test]
fn binning_with_narrowed_range() {
    let edges = Value::Doubles(vec![0.0, 5.0, 10.0, 20.0, 40.0]);
    let narrowed = |lo, hi| {
        edges_of(binning("RooBinning", 2, lo, hi).with("_boundaries", edges.clone())).unwrap()
    };
    assert_eq!(narrowed(0.0, 40.0), [0.0, 5.0, 10.0, 20.0, 40.0]);
    assert_eq!(narrowed(5.0, 20.0), [5.0, 10.0, 20.0]);
    assert_eq!(narrowed(7.0, 30.0), [7.0, 10.0, 20.0, 30.0]);
    assert_eq!(
        narrowed(-1.0, 41.0),
        [-1.0, 0.0, 5.0, 10.0, 20.0, 40.0, 41.0]
    );
    assert_eq!(narrowed(11.0, 12.0), [11.0, 12.0]);
}

#[test]
fn self_referential_binning_is_rejected() {
    let mut builder = Builder::new();
    let around = Object::new("RooLinTransBinning", 1)
        .with("_slope", Value::Float(2.0))
        .with("_offset", Value::Float(1.0))
        .with("_input", Value::Pointer(0));
    builder.add(around.clone());
    let x = builder.var("x", 1.0, Some(around));
    let error = builder.extract(vec![x], vec![]).unwrap_err();
    assert!(error.contains("RooLinTransBinning"), "{error}");
}

#[test]
fn binning_with_impossible_numbers() {
    for nbins in [-1, i64::MIN, i64::MAX, 1 << 40] {
        edges_of(binning("RooUniformBinning", nbins, 0.0, 1.0)).unwrap_err();
    }
    assert!(edges_of(binning("RooUniformBinning", 0, 0.0, 1.0))
        .unwrap()
        .is_empty());
    let error = edges_of(binning("RooParamBinning", 5, 0.0, 1.0)).unwrap_err();
    assert!(error.contains("RooParamBinning"), "{error}");
}

fn linear_transformation(slope: f64, offset: f64, input: Object) -> Object {
    Object::new("RooLinTransBinning", 1)
        .with("_slope", Value::Float(slope))
        .with("_offset", Value::Float(offset))
        .with("_input", boxed(input))
}

#[test]
fn binning_that_is_transformed() {
    let input =
        binning("RooBinning", 2, 0.0, 4.0).with("_boundaries", Value::Doubles(vec![0.0, 1.0, 4.0]));
    let once = linear_transformation(-2.0, 1.0, input);
    assert_eq!(edges_of(once.clone()).unwrap(), [-7.0, -1.0, 1.0]);
    let twice = linear_transformation(0.5, 0.0, once);
    assert_eq!(edges_of(twice).unwrap(), [-3.5, -0.5, 0.5]);
}

/// A `RooVectorDataStore` with real columns, a category `c` and possibly the weight variable `w`.
fn vector_store(reals: &[(&Value, &[f64])], states: &[i64], weight: Option<&Value>) -> Object {
    let reals = reals.iter().map(|(var, values)| {
        boxed(
            Object::new("RooVectorDataStore::RealVector", 1)
                .with("_nativeReal", (*var).clone())
                .with("_vec", Value::Doubles(values.to_vec())),
        )
    });
    let mut store =
        Object::new("RooVectorDataStore", 1).with("_realStoreList", Value::Array(reals.collect()));
    if !states.is_empty() {
        let states = states.iter().map(|&state| Value::Int(state)).collect();
        let category = Object::new("RooCategory", 1).with("fName", text("c"));
        let column = Object::new("RooVectorDataStore::CatVector", 1)
            .with("_cat", boxed(category))
            .with("_vec", Value::Array(states));
        store = store.with("_catStoreList", Value::Array(vec![boxed(column)]));
    }
    if let Some(weight) = weight {
        store = store.with("_wgtVar", weight.clone());
    }
    store
}

#[test]
fn vector_store_columns() {
    let mut builder = Builder::new();
    let [x, y, w] = ["x", "y", "w"].map(|name| builder.var(name, 1.0, None));
    let columns: [(&Value, &[f64]); 3] = [(&w, &[2.0, 0.5]), (&y, &[5.0, 6.0]), (&x, &[3.0, 4.0])];
    let store = vector_store(&columns, &[0, 1], Some(&w));
    let data = builder.data_set(vec![x, y], store).unwrap();
    assert_eq!(data.observables, ["x", "y"]);
    assert_eq!(data.columns, [[3.0, 4.0], [5.0, 6.0]]);
    assert_eq!(data.cat_columns, [("c".to_string(), vec![0, 1])]);
    assert_eq!(data.weights, Some(vec![2.0, 0.5]));
    assert_eq!((data.num_entries, data.sum_weights), (2, 2.5));
}

#[test]
fn vector_store_columns_of_different_length() {
    for (reals, states) in [
        ([1.0, 2.0].as_slice(), [0, 1, 1].as_slice()),
        (&[1.0], &[0, 1]),
    ] {
        let mut builder = Builder::new();
        let x = builder.var("x", 1.0, None);
        let store = vector_store(&[(&x, reals)], states, None);
        let error = builder.data_set(vec![x], store).unwrap_err();
        assert!(error.contains("category column 'c' length"), "{error}");
    }
}

#[test]
fn vector_store_without_columns() {
    for (entries, fits) in [(0, true), (5, false), (-1, false), (i64::MAX, false)] {
        let store = Object::new("RooVectorDataStore", 1).with("_nEntries", Value::Int(entries));
        let data = Builder::new().data_set(vec![], store);
        assert_eq!(
            data.is_ok_and(|data| data.num_entries == 0),
            fits,
            "{entries}"
        );
    }
}

#[test]
fn composite_store_of_parts_with_and_without_weights() {
    let mut builder = Builder::new();
    let [x, w] = ["x", "w"].map(|name| builder.var(name, 1.0, None));
    let plain = builder.add(vector_store(&[(&x, &[1.0, 2.0])], &[], None));
    let weighted = builder.add(vector_store(&[(&w, &[0.25]), (&x, &[3.0])], &[], Some(&w)));
    let empty = builder.add(vector_store(&[], &[], None));
    let parts = [(0, plain.clone()), (3, weighted), (1, empty), (-2, plain)];
    let parts = parts.map(|(index, part)| {
        boxed(
            Object::new("pair<int,RooAbsDataStore*>", 1)
                .with("first", Value::Int(index))
                .with("second", part),
        )
    });
    let category = Object::new("RooCategory", 1).with("fName", text("channel"));
    let store = Object::new("RooCompositeDataStore", 1)
        .with("_indexCat", boxed(category))
        .with("_dataMap", Value::Array(parts.to_vec()));
    let data = builder.data_set(vec![x], store).unwrap();
    assert_eq!(data.columns, [[1.0, 2.0, 3.0, 1.0, 2.0]]);
    let channels = vec![0, 0, 3, -2, -2];
    assert_eq!(data.cat_columns, [("channel".to_string(), channels)]);
    assert_eq!(data.weights, Some(vec![1.0, 1.0, 0.25, 1.0, 1.0]));
    assert_eq!((data.num_entries, data.sum_weights), (5, 4.25));
}

#[test]
fn self_referential_composite_store_is_rejected() {
    let mut builder = Builder::new();
    let part = Object::new("pair<int,RooAbsDataStore*>", 1)
        .with("first", Value::Int(0))
        .with("second", Value::Pointer(0));
    let store =
        Object::new("RooCompositeDataStore", 1).with("_dataMap", Value::Array(vec![boxed(part)]));
    builder.add(store.clone());
    let error = builder.data_set(vec![], store).unwrap_err();
    assert!(error.contains("RooCompositeDataStore"), "{error}");
}

/// The dataset of `simul_2d_ws.root` whose columns are in a tree next to the workspace, after replacing the tree.
fn data_from_tree(name: &str, columns: Vec<(&str, Column)>) -> Result<RooDataSetDef, String> {
    let path = scratch(name);
    std::fs::copy(vector("simul_2d_ws.root"), &path).unwrap();
    let mut file = FileUpdater::open(&path, &Options::default()).unwrap();
    let columns = columns
        .into_iter()
        .map(|(name, column)| (name.to_string(), column));
    let tree = Tree::new("RooTreeDataStore_data_tree_Tree_data", columns.collect());
    file.add_tree("", &tree).unwrap();
    file.finish().unwrap();
    let graph = read_rooworkspace(&path, None)?;
    Ok(graph.dataset("data_tree").unwrap().clone())
}

#[test]
fn tree_columns_of_other_types() {
    let columns = |x, channel| {
        vec![
            ("x", x),
            ("CMS_channel_idx", channel),
            ("wgt", Column::F32(vec![1.0, 2.0])),
        ]
    };
    let types = [
        Column::I8(vec![3, 4]),
        Column::U8(vec![3, 4]),
        Column::I16(vec![3, 4]),
        Column::U16(vec![3, 4]),
        Column::I64(vec![3, 4]),
        Column::U64(vec![3, 4]),
        Column::F32(vec![3.0, 4.0]),
    ];
    for (i, x) in types.into_iter().enumerate() {
        let states = Column::U16(vec![0, 1]);
        let data = data_from_tree(&format!("types_{i}.root"), columns(x, states)).unwrap();
        assert_eq!(data.columns, [[3.0, 4.0]]);
        assert_eq!(data.cat_columns, [("CMS_channel".to_string(), vec![0, 1])]);
        assert_eq!(data.weights, Some(vec![1.0, 2.0]));
    }
    // 2^32 + 1 is not state 1.
    let x = Column::F64(vec![3.0, 4.0]);
    let states = Column::I64(vec![0, (1 << 32) + 1]);
    let error = data_from_tree("states.root", columns(x, states)).unwrap_err();
    assert!(error.contains("4294967297 is out of range"), "{error}");
}

#[test]
fn tree_without_entries() {
    let columns = vec![
        ("x", Column::F64(vec![])),
        ("CMS_channel_idx", Column::I32(vec![])),
        ("wgt", Column::F64(vec![])),
    ];
    let data = data_from_tree("empty.root", columns).unwrap();
    assert_eq!((data.num_entries, data.sum_weights), (0, 0.0));
    assert_eq!(data.columns, vec![Vec::<f64>::new()]);
}

#[test]
fn tree_without_a_column() {
    let x = || Column::F64(vec![3.0]);
    let error = data_from_tree("missing.root", vec![("x", x())]).unwrap_err();
    assert!(
        error.contains("missing category branch CMS_channel_idx"),
        "{error}"
    );
    let columns = vec![("x", x()), ("CMS_channel_idx", Column::I32(vec![0]))];
    let error = data_from_tree("missing_weight.root", columns).unwrap_err();
    assert!(error.contains("missing weight branch wgt"), "{error}");
}

#[test]
fn data_hist_that_does_not_fit_its_binning() {
    let extract = |weights: Vec<f64>| {
        let mut builder = Builder::new();
        let x = builder.var("x", 1.0, Some(binning("RooUniformBinning", 2, 0.0, 1.0)));
        let y = builder.var("y", 1.0, Some(binning("RooUniformBinning", 3, 0.0, 1.0)));
        let vars = Object::new("RooArgSet", 1).with("_list", Value::Array(vec![x, y]));
        let hist = Object::new("RooDataHist", 1)
            .with("fName", text("h"))
            .with("_vars", boxed(vars))
            .with("_wgt", Value::Doubles(weights));
        let hist = builder.add(hist);
        builder.extract(vec![], vec![hist])
    };
    let graph = extract(vec![1.0; 6]).unwrap();
    assert_eq!(graph.datahist("h").unwrap().sum_entries, 6.0);
    for n in [0, 1, 5, 7] {
        extract(vec![1.0; n]).unwrap_err();
    }
}

#[test]
fn nodes_that_refer_to_nothing() {
    let proxy = |object| boxed(Object::new("RooRealProxy", 1).with("_arg", object));
    for target in [Value::Null, Value::Pointer(17), Value::Int(3)] {
        let mut gauss = Object::new("RooGaussian", 1)
            .with("fName", text("g"))
            .with("x", proxy(target.clone()))
            .with("mean", proxy(target.clone()))
            .with("sigma", proxy(target));
        gauss.bases.push(Object::new("RooAbsPdf", 1));
        let mut builder = Builder::new();
        let gauss = builder.add(gauss);
        builder.extract(vec![gauss], vec![]).unwrap_err();
    }
}

#[test]
fn uniform_binning_with_huge_count() {
    let huge = RooBinning::Uniform {
        nbins: usize::MAX,
        lo: 0.0,
        hi: 1.0,
    };
    assert!(huge.checked_edges().is_err() && huge.edges().is_empty());
}
