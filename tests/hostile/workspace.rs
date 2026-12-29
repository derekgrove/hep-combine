//! ROOT workspaces and their compilation.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};

use hep_combine::workspace::compile::{
    compile_workspace, load_and_compile, CompileOptions, CompiledWorkspace,
};
use hep_combine::workspace::graph::{
    RooCatDef, RooDataHistDef, RooDataSetDef, RooFuncDef, RooModelConfigDef, RooPdfDef, RooVarDef,
    RooWorkspaceGraph,
};

/// A directory of its own for one test, removed again when dropped.
struct Scratch(PathBuf);

impl Scratch {
    fn new(tag: &str) -> Self {
        static COUNTER: AtomicUsize = AtomicUsize::new(0);
        let n = COUNTER.fetch_add(1, Ordering::Relaxed);
        let name = format!(
            "hep_combine_hostile_workspace_{tag}_{}_{n}",
            std::process::id()
        );
        let dir = std::env::temp_dir().join(name);
        std::fs::create_dir_all(&dir).unwrap();
        Self(dir)
    }

    fn write(&self, file: &str, bytes: impl AsRef<[u8]>) -> PathBuf {
        let path = self.0.join(file);
        std::fs::write(&path, bytes).unwrap();
        path
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn names(names: &[&str]) -> Vec<String> {
    names.iter().map(|name| name.to_string()).collect()
}

/// The workspace of most tests: the PDF `model` in `x` (0 to 10, five bins in `hist`) with the
/// parameters `r`, `a` and `b`. `model` is missing until [`Workspace::pdf`] adds it.
struct Workspace(RooWorkspaceGraph);

impl Workspace {
    fn new() -> Self {
        let config = RooModelConfigDef {
            name: "ModelConfig".into(),
            pdf: Some("model".into()),
            observables: names(&["x"]),
            pois: names(&["r"]),
            nuisances: vec![],
            global_observables: vec![],
        };
        let mut workspace = Self(RooWorkspaceGraph {
            name: "w".into(),
            title: String::new(),
            variables: Default::default(),
            categories: Default::default(),
            formulas: Default::default(),
            pdfs: Default::default(),
            functions: Default::default(),
            datasets: Default::default(),
            data_hists: Default::default(),
            model_configs: vec![config],
            snapshots: Default::default(),
            snapshot_categories: Default::default(),
            named_sets: Default::default(),
            discrete_params: vec![],
        });
        workspace
            .var("x", 5.0, (0.0, 10.0))
            .var("r", 1.0, (0.0, 20.0))
            .var("a", 0.5, (-5.0, 5.0))
            .var("b", 2.0, (0.1, 5.0))
            .events("data_obs", &[1.0, 3.0, 5.0, 7.0])
            .histogram("hist", &[1.0, 2.0, 3.0, 2.0, 1.0]);
        workspace
    }

    fn var(&mut self, name: &str, value: f64, (min, max): (f64, f64)) -> &mut Self {
        let var = RooVarDef {
            name: name.into(),
            title: String::new(),
            value,
            min,
            max,
            error: 0.0,
            constant: false,
            bins: None,
        };
        self.0.variables.insert(name.into(), var);
        self
    }

    fn constant(&mut self, name: &str, value: f64) -> &mut Self {
        self.var(name, value, (value - 1.0, value + 1.0));
        self.0.variables.get_mut(name).unwrap().constant = true;
        self
    }

    fn events(&mut self, name: &str, x: &[f64]) -> &mut Self {
        let events = RooDataSetDef {
            name: name.into(),
            observables: names(&["x"]),
            columns: vec![x.to_vec()],
            cat_columns: vec![],
            weights: None,
            sum_weights: x.len() as f64,
            num_entries: x.len(),
        };
        self.0.datasets.insert(name.into(), events);
        self
    }

    /// A histogram in `x` with bins of the same width.
    fn histogram(&mut self, name: &str, weights: &[f64]) -> &mut Self {
        let step = 10.0 / weights.len() as f64;
        let edges = (0..=weights.len()).map(|i| i as f64 * step).collect();
        let histogram = RooDataHistDef {
            name: name.into(),
            observables: names(&["x"]),
            bin_edges: vec![edges],
            weights: weights.to_vec(),
            sumw2: vec![],
            sum_entries: weights.iter().sum(),
        };
        self.0.data_hists.insert(name.into(), histogram);
        self
    }

    fn pdf(&mut self, name: &str, def: RooPdfDef) -> &mut Self {
        self.0.pdfs.insert(name.into(), def);
        self
    }

    fn func(&mut self, name: &str, def: RooFuncDef) -> &mut Self {
        self.0.functions.insert(name.into(), def);
        self
    }

    fn compile(&self) -> Result<CompiledWorkspace, String> {
        compile_workspace(&self.0, &CompileOptions::default())
    }

    fn error(&self) -> String {
        match self.compile() {
            Ok(compiled) => panic!("compiled to {:?}", compiled.model.channels),
            Err(error) => error,
        }
    }

    /// The negative log-likelihood at the values of the workspace.
    fn nll(&self) -> f64 {
        nll(&self.compile().unwrap())
    }
}

fn nll(compiled: &CompiledWorkspace) -> f64 {
    let model = &compiled.model;
    let params = &model.initial;
    let (value, gradient) = model.nll_and_grad(params);
    assert_eq!(value.to_bits(), model.nll(params).to_bits());
    assert!(gradient.iter().all(|g| g.is_finite()), "{gradient:?}");
    value
}

fn gaussian(x: &str, mean: &str, sigma: &str) -> RooPdfDef {
    RooPdfDef::Gaussian {
        x: x.into(),
        mean: mean.into(),
        sigma: sigma.into(),
    }
}

fn exponential(lambda: &str) -> RooPdfDef {
    RooPdfDef::Exponential {
        x: "x".into(),
        lambda: lambda.into(),
        negate: false,
    }
}

fn product(pdfs: &[&str]) -> RooPdfDef {
    RooPdfDef::ProdPdf {
        pdfs: names(pdfs),
        conditional_obs: vec![],
    }
}

fn sum(pdfs: &[&str], coeffs: &[&str], extended: bool) -> RooPdfDef {
    RooPdfDef::AddPdf {
        pdfs: names(pdfs),
        coeffs: names(coeffs),
        recursive: false,
        extended,
        ref_coef_range_name: None,
    }
}

fn extend(pdf: &str, norm: &str, range: Option<&str>) -> RooPdfDef {
    RooPdfDef::ExtendPdf {
        pdf: pdf.into(),
        norm: norm.into(),
        range_name: range.map(String::from),
    }
}

fn formula(expression: &str, dependents: &[&str]) -> RooFuncDef {
    RooFuncDef::Formula {
        expression: expression.into(),
        dependents: names(dependents),
    }
}

fn template_sum(funcs: &[&str], coeffs: &[&str]) -> RooPdfDef {
    RooPdfDef::RealSumPdf {
        funcs: names(funcs),
        coeffs: names(coeffs),
        extended: true,
        do_floor: false,
    }
}

fn multipdf(category: &str, pdfs: &[&str]) -> RooPdfDef {
    RooPdfDef::MultiPdf {
        cat: category.into(),
        pdfs: names(pdfs),
        correction: 0.5,
        per_pdf_corrections: vec![],
    }
}

fn category(name: &str, n_states: i32, index: i32) -> RooCatDef {
    RooCatDef {
        name: name.into(),
        states: (0..n_states).map(|i| (format!("s{i}"), i)).collect(),
        index,
    }
}

fn hist_func(data_hist: &str, interpolation_order: i32) -> RooFuncDef {
    RooFuncDef::HistFunc {
        observables: names(&["x"]),
        data_hist: data_hist.into(),
        interpolation_order,
        cdf_boundaries: false,
    }
}

/// `CMSHistFunc` in five bins with the morphing parameter `a`.
fn cms_hist_func(nominal: &[f64], down: &[f64], up: &[f64], vtype: i32) -> RooFuncDef {
    RooFuncDef::CmsHistFunc {
        x: "x".into(),
        bin_edges: vec![0.0, 2.0, 4.0, 6.0, 8.0, 10.0],
        bin_widths: vec![2.0; 5],
        nominal: nominal.to_vec(),
        bin_errors: vec![0.1; 5],
        vmorphs: names(&["a"]),
        vmorph_templates: vec![(down.to_vec(), up.to_vec())],
        vtype,
        vsmooth_par: 1.0,
        divide_by_width: true,
    }
}

#[test]
fn nodes_that_contain_themselves_are_refused() {
    let edits: [fn(&mut Workspace); 11] = [
        |w| {
            w.pdf("model", product(&["model"]));
        },
        |w| {
            w.pdf("model", product(&["g", "p"]));
            w.pdf("p", product(&["model"]));
        },
        |w| {
            w.pdf("model", sum(&["g", "model"], &["a"], false));
        },
        |w| {
            w.pdf("model", sum(&["g", "model"], &["a", "b"], true));
        },
        |w| {
            w.pdf("model", extend("model", "r", None));
        },
        |w| {
            w.pdf("model", multipdf("c", &["g", "model"]));
            w.0.categories.insert("c".into(), category("c", 2, 0));
        },
        |w| {
            w.pdf("model", template_sum(&["f"], &["r"]));
            w.func("f", formula("f + r", &["f", "r"]));
        },
        |w| {
            w.pdf("model", gaussian("x", "f", "b"));
            w.func("f", RooFuncDef::Product(names(&["h", "a"])));
            w.func("h", RooFuncDef::Addition(names(&["f", "a"])));
        },
        |w| {
            w.pdf("model", template_sum(&["f"], &["r"]));
            w.func("f", RooFuncDef::Product(names(&["f", "a"])));
        },
        |w| {
            w.pdf("model", template_sum(&["f"], &["r"]));
            let wrapper = RooFuncDef::CmsHistFuncWrapper {
                x: "x".into(),
                func: "f".into(),
                err: "f".into(),
                idx: 0,
            };
            w.func("f", wrapper);
        },
        // the width of a constraint
        |w| {
            w.pdf("model", product(&["g", "constraint"]));
            w.constant("a_In", 0.0);
            w.pdf("constraint", gaussian("a", "a_In", "width"));
            w.func("width", formula("width * 2", &["width"]));
        },
    ];
    for (i, edit) in edits.into_iter().enumerate() {
        let mut workspace = Workspace::new();
        workspace.pdf("g", gaussian("x", "a", "b"));
        edit(&mut workspace);
        let error = workspace.error();
        assert!(error.contains("cyclic"), "case {i}: {error}");
    }
}

#[test]
fn functions_that_use_each_other_twice_do_not_grow_without_limit() {
    // f60 = a^(2^60) when written out
    for by_product in [false, true] {
        let mut workspace = Workspace::new();
        workspace.var("a", 1.0, (0.5, 1.5));
        workspace.func("f0", formula("@0", &["a"]));
        for i in 1..=60 {
            let last = format!("f{}", i - 1);
            let square = if by_product {
                RooFuncDef::Product(vec![last.clone(), last])
            } else {
                formula("@0 * @0", &[&last])
            };
            workspace.func(&format!("f{i}"), square);
        }
        workspace.pdf("model", gaussian("x", "f60", "b"));
        let value = workspace.nll();
        workspace.pdf("model", gaussian("x", "a", "b"));
        assert_eq!(value, workspace.nll());

        // the same functions as the width of a constraint
        workspace.pdf("g", gaussian("x", "a", "b"));
        workspace.pdf("model", product(&["g", "constraint"]));
        workspace.pdf("constraint", gaussian("a", "a_In", "f60"));
        workspace.constant("a_In", 1.0);
        assert_eq!(workspace.compile().unwrap().model.constraints.len(), 1);

        // and where a template could be
        workspace.pdf("model", template_sum(&["h"], &["f60"]));
        workspace.func("h", hist_func("hist", 0));
        assert!(workspace.nll().is_finite());
        workspace.pdf("model", template_sum(&["f60"], &["r"]));
        assert!(workspace.error().contains("extended=true is not supported"));
    }
}

#[test]
fn deep_node_chains_do_not_overflow_stack() {
    // Rejecting overly deep graphs (100_000 nodes) must never overflow even a 2 MiB worker thread
    // stack, because `compile_workspace` dispatches large graphs onto a dedicated 16 MiB stack.
    let mut too_deep = Workspace::new();
    for i in 0..10_000 {
        too_deep.pdf(&format!("p{i}"), sum(&[&format!("p{}", i + 1)], &[], false));
    }
    too_deep.pdf("p10000", gaussian("x", "a", "b"));
    too_deep.pdf("model", sum(&["p0"], &["r"], true));
    let err = too_deep.error();
    assert!(err.contains("deep"), "{err}");

    // Evaluating compiled 900-deep function / 450-deep PDF trees runs on a main-sized 8 MiB stack.
    let thread = std::thread::Builder::new().stack_size(8 << 20);
    thread.spawn(compile_long_chains).unwrap().join().unwrap();
}

fn compile_long_chains() {
    let check = |workspace: &Workspace, is_short: bool| match workspace.compile() {
        Ok(compiled) => assert!(is_short && nll(&compiled).is_finite()),
        Err(error) => assert!(!is_short && error.contains("deep"), "{error}"),
    };
    for length in [900, 100_000] {
        let mut workspace = Workspace::new();
        workspace.pdf("model", gaussian("x", "f0", "b"));
        for i in 0..length {
            let next = format!("f{}", i + 1);
            workspace.func(&format!("f{i}"), formula("@0 + 0.001", &[&next]));
        }
        workspace.func(&format!("f{length}"), formula("@0", &["a"]));
        check(&workspace, length == 900);
    }
    for length in [450, 100_000] {
        let mut workspace = Workspace::new();
        for i in 0..length {
            workspace.pdf(&format!("p{i}"), sum(&[&format!("p{}", i + 1)], &[], false));
        }
        workspace.pdf(&format!("p{length}"), gaussian("x", "a", "b"));
        workspace.pdf("model", sum(&["p0"], &["r"], true));
        check(&workspace, length == 450);
    }
}

#[test]
fn too_many_combinations_of_candidates_are_refused() {
    let mut workspace = Workspace::new();
    workspace.pdf("g", gaussian("x", "a", "b"));
    workspace.pdf("e", exponential("a"));
    let mut factors = Vec::new();
    for i in 0..13 {
        let (name, index) = (format!("m{i}"), format!("c{i}"));
        workspace
            .0
            .categories
            .insert(index.clone(), category(&index, 2, 0));
        workspace.pdf(&name, multipdf(&index, &["g", "e"]));
        factors.push(name);
    }
    let factors: Vec<&str> = factors.iter().map(String::as_str).collect();
    workspace.pdf("model", product(&factors));
    assert!(workspace.error().contains("4096"), "{}", workspace.error());
    workspace.pdf("model", product(&factors[..3]));
    let compiled = workspace.compile().unwrap();
    assert_eq!(compiled.discrete_slots[0].candidates.len(), 8);
}

#[test]
fn an_index_without_a_candidate_is_refused() {
    for index in [2, -1, i32::MIN, i32::MAX] {
        let mut workspace = Workspace::new();
        workspace.pdf("g", gaussian("x", "a", "b"));
        workspace.pdf("e", exponential("a"));
        workspace.pdf("model", multipdf("c", &["g", "e"]));
        workspace
            .0
            .categories
            .insert("c".into(), category("c", 2, index));
        assert!(
            workspace.error().contains("out of range"),
            "{}",
            workspace.error()
        );
        workspace
            .0
            .categories
            .insert("c".into(), category("c", 2, 1));
        let compiled = workspace.compile().unwrap();
        assert!(compiled.with_discrete_indices(&[]).is_err());
        assert!(compiled.with_discrete_indices(&[0, 0]).is_err());
        assert!(compiled.with_discrete_indices(&[2]).is_err());
        assert!(compiled.with_discrete_indices(&[usize::MAX]).is_err());
        assert!(compiled.with_discrete_indices(&[0]).is_ok());
    }
    let mut workspace = Workspace::new();
    workspace.pdf("model", multipdf("c", &[]));
    workspace
        .0
        .categories
        .insert("c".into(), category("c", 0, 0));
    assert!(workspace.compile().is_err());
}

#[test]
fn parameters_without_a_usable_value_or_range() {
    let inf = f64::INFINITY;
    let mut workspace = Workspace::new();
    workspace.pdf("model", gaussian("x", "a", "b"));
    // a reversed range is turned around, a value outside is moved to the edge
    workspace.var("a", 9.0, (5.0, -5.0));
    let compiled = workspace.compile().unwrap();
    let a = compiled.model.index("a").unwrap();
    assert_eq!(compiled.model.bounds[a], (-5.0, 5.0));
    assert_eq!(compiled.model.initial[a], 5.0);
    assert!(compiled.warnings.iter().any(|w| w.contains("clamped")));

    for (value, range) in [
        (f64::NAN, (-5.0, 5.0)),
        (inf, (-5.0, 5.0)),
        (0.5, (f64::NAN, 5.0)),
        (0.5, (-5.0, f64::NAN)),
        (0.5, (f64::NAN, f64::NAN)),
        (0.5, (-inf, inf)),
        (0.5, (inf, -inf)),
        (0.5, (inf, inf)),
        (0.5, (1e30, 1e30)),
        (0.5, (0.5, 0.5)),
    ] {
        workspace.var("a", value, range);
        if let Ok(compiled) = workspace.compile() {
            let a = compiled.model.index("a").unwrap();
            let (lo, hi) = compiled.model.bounds[a];
            assert!(lo <= hi, "{value} in {range:?}: {lo} {hi}");
            let says_so = |w: &String| w.contains("non-finite initial NLL");
            assert!(
                nll(&compiled).is_finite() || compiled.warnings.iter().any(says_so),
                "{value} in {range:?}"
            );
        }
    }
    // a constant takes part in formulas as it is
    workspace.constant("a", f64::NAN);
    if let Ok(compiled) = workspace.compile() {
        assert!(!compiled.model.nll(&compiled.model.initial).is_finite());
    }
}

#[test]
fn observables_need_a_range() {
    let inf = f64::INFINITY;
    for range in [
        (-1e30, 1e30),
        (-inf, inf),
        (0.0, inf),
        (f64::NAN, 1.0),
        (10.0, 0.0),
        (1.0, 1.0),
    ] {
        let mut workspace = Workspace::new();
        workspace.pdf("model", gaussian("x", "a", "b"));
        workspace.var("x", 5.0, range);
        assert!(workspace.compile().is_err(), "{range:?}");
        workspace.0.datasets.clear();
        workspace.0.data_hists.get_mut("hist").unwrap().name = "data_obs".into();
        let histogram = workspace.0.data_hists.remove("hist").unwrap();
        workspace.0.data_hists.insert("data_obs".into(), histogram);
        workspace.pdf("model", extend("g", "r", None));
        workspace.pdf("g", gaussian("x", "a", "b"));
        if let Ok(compiled) = workspace.compile() {
            assert!(nll(&compiled).is_finite(), "{range:?}");
        }
    }
}

#[test]
fn broken_datasets_are_refused() {
    type Edit = fn(&mut RooDataSetDef);
    let edits: [Edit; 8] = [
        |d| d.columns[0][1] = f64::NAN,
        |d| d.columns[0][1] = f64::INFINITY,
        |d| d.columns.clear(),
        |d| d.weights = Some(vec![1.0]),
        |d| d.weights = Some(vec![1.0, f64::NAN, 1.0, 1.0]),
        |d| d.weights = Some(vec![1.0, f64::INFINITY, 1.0, 1.0]),
        |d| d.observables = names(&["y"]),
        |d| d.observables.push("y".into()),
    ];
    for (i, edit) in edits.into_iter().enumerate() {
        let mut workspace = Workspace::new();
        workspace.pdf("model", gaussian("x", "a", "b"));
        assert!(workspace.nll().is_finite());
        edit(workspace.0.datasets.get_mut("data_obs").unwrap());
        assert!(workspace.compile().is_err(), "case {i}");
    }
    let mut workspace = Workspace::new();
    workspace.events("data_obs", &[]);
    workspace.pdf("model", extend("g", "r", None));
    workspace.pdf("g", gaussian("x", "a", "b"));
    // without events only the expected number is left
    assert_eq!(workspace.nll(), 1.0);
}

#[test]
fn broken_histograms_are_refused() {
    type Edit = fn(&mut RooDataHistDef);
    let edits: [Edit; 9] = [
        |h| h.weights[2] = f64::NAN,
        |h| h.weights[2] = f64::INFINITY,
        |h| h.weights[2] = -1.0,
        |h| h.weights.clear(),
        |h| h.weights.truncate(4),
        |h| h.bin_edges.clear(),
        |h| h.bin_edges[0].swap(1, 2),
        |h| h.bin_edges[0][1] = f64::NAN,
        |h| h.bin_edges[0] = vec![],
    ];
    for (i, edit) in edits.into_iter().enumerate() {
        // as data, as a PDF, as a template and as a function of a parameter
        for usage in [
            "data",
            "RooHistPdf",
            "vertical",
            "template",
            "interpolated",
            "function",
        ] {
            let mut workspace = Workspace::new();
            match usage {
                "data" => {
                    workspace.pdf("model", gaussian("x", "a", "b"));
                }
                "RooHistPdf" => {
                    let histogram = RooPdfDef::HistPdf {
                        observables: names(&["x"]),
                        data_hist: "hist".into(),
                        interpolation_order: 0,
                    };
                    workspace.pdf("model", histogram);
                }
                "vertical" => {
                    let histogram = |data_hist: &str| RooPdfDef::HistPdf {
                        observables: names(&["x"]),
                        data_hist: data_hist.into(),
                        interpolation_order: 0,
                    };
                    workspace.histogram("varied", &[1.0, 3.0, 3.0, 1.0, 1.0]);
                    workspace.pdf("nominal", histogram("hist"));
                    workspace.pdf("varied", histogram("varied"));
                    let morphed = RooPdfDef::FastVerticalInterpHistPdf {
                        x: "x".into(),
                        coefs: names(&["a"]),
                        funcs: names(&["nominal", "varied", "nominal"]),
                        smooth_region: 1.0,
                        smooth_algo: 1,
                        inline_edges: vec![],
                        inline_nominal: vec![],
                        inline_morph_diffs: vec![],
                        inline_morph_sums: vec![],
                    };
                    workspace.pdf("model", morphed);
                }
                "template" | "interpolated" => {
                    workspace.pdf("model", template_sum(&["h"], &["r"]));
                    workspace.func("h", hist_func("hist", i32::from(usage == "interpolated")));
                }
                _ => {
                    workspace.pdf("model", gaussian("x", "h", "b"));
                    let mut function = hist_func("hist", 0);
                    if let RooFuncDef::HistFunc { observables, .. } = &mut function {
                        *observables = names(&["a"]);
                    }
                    workspace.func("h", function);
                }
            }
            edit(workspace.0.data_hists.get_mut("hist").unwrap());
            if usage == "data" {
                workspace.0.datasets.clear();
                let histogram = workspace.0.data_hists.remove("hist").unwrap();
                workspace.0.data_hists.insert("data_obs".into(), histogram);
            }
            if let Ok(compiled) = workspace.compile() {
                let value = compiled.model.nll(&compiled.model.initial);
                assert!(!value.is_nan(), "case {i} as {usage}");
            }
        }
    }
}

#[test]
fn templates_with_wrong_sizes_are_refused() {
    let ones = [1.0; 5];
    let mut workspace = Workspace::new();
    workspace.pdf("model", template_sum(&["f"], &["r"]));
    for vtype in [0, 1, 7] {
        workspace.func("f", cms_hist_func(&ones, &[0.8; 5], &[1.2; 5], vtype));
        assert!(workspace.nll().is_finite());
        for (nominal, down, up) in [
            (&ones[..], &ones[..4], &ones[..]),
            (&ones[..], &ones[..], &ones[..0]),
            (&ones[..4], &ones[..4], &ones[..4]),
            (&ones[..0], &ones[..0], &ones[..0]),
        ] {
            workspace.func("f", cms_hist_func(nominal, down, up, vtype));
            assert!(workspace.compile().is_err());
        }
    }

    for (idx, n_types) in [(0, 5), (7, 5), (usize::MAX, 5), (0, 9), (0, 0)] {
        let propagator = |bintypes| RooFuncDef::CmsHistErrorPropagator {
            x: "x".into(),
            funcs: names(&["f"]),
            coeffs: names(&["r"]),
            binpars: names(&["a", "a", "a", "a", "a"]),
            bintypes,
        };
        workspace.func("f", cms_hist_func(&ones, &[0.8; 5], &[1.2; 5], 0));
        workspace.func("sum", propagator(vec![vec![1]; n_types]));
        let wrapper = RooFuncDef::CmsHistFuncWrapper {
            x: "x".into(),
            func: "f".into(),
            err: "sum".into(),
            idx,
        };
        workspace.func("wrapper", wrapper);
        for top in ["sum", "wrapper"] {
            workspace.pdf("model", template_sum(&[top], &["r"]));
            assert!(workspace.nll().is_finite());
        }
        // more types than parameters
        workspace.func("sum", propagator(vec![vec![1, 1]; 5]));
        workspace.pdf("model", template_sum(&["sum"], &["r"]));
        assert!(
            workspace.error().contains("bintypes"),
            "{}",
            workspace.error()
        );
    }
}

#[test]
fn sums_of_histograms_with_impossible_counts() {
    let hist_sum =
        |n_procs, n_morphs, process_fields: &[i32], vmorph_fields: &[i32]| RooFuncDef::CmsHistSum {
            x: "x".into(),
            bin_edges: vec![0.0, 2.0, 4.0, 6.0, 8.0, 10.0],
            bin_widths: vec![2.0; 5],
            morphpars: names(&["a"]),
            coeffpars: names(&["r"]),
            binpars: vec![],
            n_procs,
            n_morphs,
            storage: vec![vec![1.0; 5], vec![0.1; 5], vec![0.2; 5]],
            process_fields: process_fields.to_vec(),
            vmorph_fields: vmorph_fields.to_vec(),
            bin_errors: vec![vec![0.1; 5]],
            vtype: vec![0],
            vsmooth_par: vec![1.0],
            bintypes: vec![vec![0]; 5],
        };
    let mut workspace = Workspace::new();
    workspace.pdf("model", template_sum(&["f"], &["r"]));
    workspace.func("f", hist_sum(1, 1, &[0], &[1]));
    assert!(workspace.nll().is_finite());
    for (n_procs, process_fields) in [
        (0, &[0][..]),
        (usize::MAX, &[0][..]),
        (usize::MAX, &[][..]),
        (1, &[-1][..]),
        (1, &[i32::MAX][..]),
    ] {
        workspace.func("f", hist_sum(n_procs, 1, process_fields, &[1]));
        assert!(workspace.compile().is_err(), "{n_procs} {process_fields:?}");
    }
    // a morph without its two templates does not take part
    for (n_morphs, vmorph_fields) in [
        (usize::MAX, &[2][..]),
        (1, &[-1][..]),
        (1, &[i32::MAX][..]),
        (1, &[][..]),
    ] {
        workspace.func("f", hist_sum(1, n_morphs, &[0], vmorph_fields));
        assert!(workspace.nll().is_finite());
    }
}

#[test]
fn horizontal_morphs_with_wrong_sizes_are_refused() {
    let morph = |hpoints: &[f64], templates: &[usize], verticals: &[usize]| {
        RooFuncDef::CmsHistHorizontalMorph {
            x: "x".into(),
            bin_edges: vec![0.0, 2.0, 4.0, 6.0, 8.0, 10.0],
            bin_widths: vec![2.0; 5],
            bin_errors: vec![],
            hmorph: "b".into(),
            hpoints: hpoints.to_vec(),
            templates: templates.iter().map(|n| vec![1.0; *n]).collect(),
            vmorphs: names(&["a"]),
            vmorph_templates: verticals
                .iter()
                .map(|n| vec![(vec![0.9; *n], vec![1.1; *n])])
                .collect(),
            htype: 0,
            mtype: 0,
            vtype: 0,
            vsmooth_par: 1.0,
            divide_by_width: true,
        }
    };
    let mut workspace = Workspace::new();
    workspace.pdf("model", template_sum(&["f"], &["r"]));
    workspace.func("f", morph(&[1.0, 3.0], &[5, 5], &[5, 5]));
    assert!(workspace.nll().is_finite());
    for (hpoints, templates, verticals) in [
        (&[1.0, 3.0][..], &[5, 4][..], &[5, 5][..]),
        (&[1.0, 3.0][..], &[5][..], &[5, 5][..]),
        (&[1.0, 3.0][..], &[][..], &[][..]),
        (&[1.0, 3.0][..], &[0, 0][..], &[0, 0][..]),
        (&[1.0][..], &[5, 5][..], &[5, 5][..]),
        (&[][..], &[5, 5][..], &[5, 5][..]),
        (&[3.0, 1.0][..], &[5, 5][..], &[5, 5][..]),
        (&[1.0, 1.0][..], &[5, 5][..], &[5, 5][..]),
        (&[1.0, f64::NAN][..], &[5, 5][..], &[5, 5][..]),
        (&[1.0, 3.0][..], &[5, 5][..], &[5, 4][..]),
        (&[1.0, 3.0][..], &[5, 5][..], &[5][..]),
        (&[1.0, 3.0][..], &[5, 5][..], &[][..]),
    ] {
        workspace.func("f", morph(hpoints, templates, verticals));
        if let Ok(compiled) = workspace.compile() {
            let value = compiled.model.nll(&compiled.model.initial);
            assert!(
                value.is_finite(),
                "{hpoints:?} {templates:?} {verticals:?}: {value}"
            );
        }
    }
}

#[test]
fn ranges_of_a_yield_must_overlap_the_observable() {
    let mut workspace = Workspace::new();
    workspace.pdf("g", gaussian("x", "a", "b"));
    workspace.0.add_named_range("x", "half", 0.0, 5.0);
    workspace.0.add_named_range("x", "outside", 20.0, 30.0);
    workspace.0.add_named_range("x", "reversed", 5.0, 1.0);
    workspace.0.add_named_range("x", "nan", f64::NAN, f64::NAN);
    workspace.pdf("model", extend("g", "r", Some("half")));
    assert!(workspace.nll().is_finite());
    for range in [
        "outside",
        "reversed",
        "missing",
        ",",
        " , ",
        "half,missing",
        "half,outside",
    ] {
        workspace.pdf("model", extend("g", "r", Some(range)));
        assert!(
            workspace.error().contains("range"),
            "{range}: {}",
            workspace.error()
        );
    }
    workspace.pdf("model", extend("g", "r", Some("nan")));
    if let Ok(compiled) = workspace.compile() {
        assert!(nll(&compiled).is_finite());
    }
}

#[test]
fn constraints_without_a_width_are_refused() {
    for sigma in [0.0, -1.0, f64::NAN, f64::INFINITY] {
        let mut workspace = Workspace::new();
        workspace.pdf("g", gaussian("x", "a", "b"));
        workspace.pdf("model", product(&["g", "constraint"]));
        workspace.pdf("constraint", gaussian("a", "a_In", "sigma"));
        workspace.constant("a_In", 0.0).constant("sigma", sigma);
        assert!(workspace.error().contains("sigma"), "{sigma}");
    }
    for count in [-1.0, f64::NAN, f64::INFINITY] {
        let mut workspace = Workspace::new();
        workspace.pdf("g", gaussian("x", "a", "b"));
        workspace.pdf("model", product(&["g", "constraint"]));
        let constraint = RooPdfDef::Poisson {
            x: "count".into(),
            mean: "b".into(),
            no_rounding: false,
            protect_negative: true,
        };
        workspace
            .pdf("constraint", constraint)
            .constant("count", count);
        assert!(workspace.error().contains("count"), "{count}");
    }
}

fn compile_file(path: &Path) -> Result<CompiledWorkspace, String> {
    load_and_compile(path, None, &CompileOptions::default(), &hep_combine::quiet)
}

#[test]
fn damaged_workspace_files_do_not_panic() {
    let scratch = Scratch::new("damaged");
    let fixtures = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures");
    let whole = std::fs::read(fixtures.join("ws_bb.root")).unwrap();
    assert!(compile_file(&scratch.write("whole.root", &whole)).is_ok());
    for length in [0, 1, 4, 63, 100, 300, whole.len() / 2, whole.len() - 1] {
        let path = scratch.write("short.root", &whole[..length]);
        let _ = compile_file(&path);
    }
    for i in 0..60 {
        let mut bytes = whole.clone();
        // spread over the file, header included
        let at = (i * 7919 + 13) % bytes.len();
        bytes[at] ^= 1 << (i % 8);
        let _ = compile_file(&scratch.write("flipped.root", &bytes));
    }
    for text in [
        "",
        "\0",
        "{",
        "[]",
        "\u{feff}{}",
        "imax",
        "imax *\nshapes * * w.root",
    ] {
        let path = scratch.write("text.txt", text);
        assert!(compile_file(&path).is_err(), "{text:?}");
    }
    assert!(compile_file(&scratch.0).is_err());
    assert!(compile_file(&scratch.0.join("missing.root")).is_err());
}

#[test]
fn cards_with_broken_references_to_a_workspace() {
    let scratch = Scratch::new("cards");
    let workspace = r#"{
        "workspace": {"name": "w"},
        "observable": [{"name": "x", "min": 0.0, "max": 10.0}],
        "parameter": [{"name": "a", "initial": -0.2, "bounds": [-1.0, 1.0]}],
        "pdf": [{"name": "sig", "kind": "exponential", "x": "x", "lambda": "a"},
                {"name": "bkg", "kind": "uniform", "observables": ["x"]}],
        "dataset": [{"name": "data_obs", "observables": ["x"], "columns": {"x": [1.0, 2.0, 3.0]}}]
    }"#;
    scratch.write("w.json", workspace);
    scratch.write("garbage.root", [0xff; 64]);
    let card = |target: &str, rate: &str, rest: &str| {
        format!(
            "imax 1\njmax 1\nkmax *\nshapes * ch {target}\nbin ch\nobservation -1\n\
             bin ch ch\nprocess sig bkg\nprocess 0 1\nrate {rate}\n{rest}"
        )
    };
    let compile = |target: &str, rate: &str, rest: &str| {
        compile_file(&scratch.write("card.txt", card(target, rate, rest)))
    };
    let compiled = compile("w.json w:$PROCESS", "1 1", "a param 0 1\n").unwrap();
    assert!(nll(&compiled).is_finite());
    for target in [
        "missing.root w:$PROCESS",
        "garbage.root w:$PROCESS",
        ". w:$PROCESS",
        "w.json w:",
        "w.json :",
        "w.json w:$PROCESS_missing",
    ] {
        assert!(compile(target, "1 1", "").is_err(), "{target}");
    }
    for (rate, rest) in [
        ("nan 1", ""),
        ("inf 1", ""),
        ("1 1", "a param nan 1\n"),
        ("1 1", "a param 0 0\n"),
        ("1 1", "a param 0 -1\n"),
        ("1 1", "a extArg w.json:other\n"),
        ("1 1", "a extArg missing.root:w\n"),
    ] {
        assert!(
            compile("w.json w:$PROCESS", rate, rest).is_err(),
            "{rate} {rest}"
        );
    }
    // -1 is the rate of a PDF without a normalisation; ranges are turned around
    for (rate, rest) in [
        ("-1 -1", ""),
        ("0 0", ""),
        ("1 1", "a param 0 1 [3,-3]\n"),
        ("1 1", "z extArg 1 [5,2]\n"),
    ] {
        if let Ok(compiled) = compile("w.json w:$PROCESS", rate, rest) {
            let value = compiled.model.nll(&compiled.model.initial);
            assert!(!value.is_nan(), "{rate} {rest}");
        }
    }
}
