//! Wave 3A architectural schema, unified HS3 registry, and live ROOT interop tests
//! (`PAR-14`, `ARCH-08`, `ARCH-09`, `PHYS-26`, `TEST-17`).

use std::collections::{BTreeMap, HashMap, HashSet};
use std::path::Path;
use std::process::Command;

use serde_json::{json, Value};

use hep_combine::datacard::parse as parse_datacard;
use hep_combine::fit::fit;
use hep_combine::hs3::{
    classify_hs3_dialect as hs3_classify_dialect, export_model_to_hs3_json,
    import_model_from_hs3_json, resolve_hs3_dist_kind as hs3_resolve_dist_kind, Hs3Dialect,
    Hs3DistKind, HS3_VERSION,
};
use hep_combine::likelihood::Likelihood;
use hep_combine::model::Model;
use hep_combine::workspace::declarative::schema::{
    FuncKind, PdfCategory, PdfKind, FUNC_SCHEMAS, HS3_DIST_BIFURCATED_GAUSSIAN,
    HS3_DIST_BIFURKATED_GAUSSIAN, HS3_DIST_CRYSTALBALL_DOUBLESIDED, HS3_DIST_EXPONENTIAL,
    HS3_DIST_GAMMA, HS3_DIST_GAUSSIAN, HS3_DIST_GENERIC, HS3_DIST_HISTFACTORY, HS3_DIST_LOGNORMAL,
    HS3_DIST_MIXTURE, HS3_DIST_NORMAL, HS3_DIST_POISSON, HS3_DIST_SUM, HS3_DIST_UNIFORM,
    PDF_SCHEMAS,
};
use hep_combine::workspace::declarative::{
    classify_hs3_dialect as decl_classify_dialect, export_declarative_toml,
    resolve_hs3_dist_kind as decl_resolve_dist_kind,
};
use hep_combine::workspace::{
    compile_workspace, export_hs3_json, parse_declarative_toml, parse_hs3_json,
    summarize_workspace, validate_workspace, CompileOptions, RooBinning, RooCatDef, RooDataHistDef,
    RooDataSetDef, RooFormulaDef, RooFuncDef, RooModelConfigDef, RooPdfDef, RooVarDef,
    RooWorkspaceGraph,
};

fn empty_ws(name: &str) -> RooWorkspaceGraph {
    RooWorkspaceGraph {
        name: name.to_string(),
        title: name.to_string(),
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

fn make_var(name: &str, value: f64, min: f64, max: f64, constant: bool) -> (String, RooVarDef) {
    (
        name.to_string(),
        RooVarDef {
            name: name.to_string(),
            title: name.to_string(),
            value,
            min,
            max,
            error: 0.0,
            constant,
            bins: None,
        },
    )
}

fn assert_close(got: f64, want: f64, tol: f64, label: &str) {
    let diff = (got - want).abs();
    assert!(
        diff <= tol,
        "{label}: got {got:.12}, want {want:.12} (diff {diff:.3e} > tol {tol:.3e})"
    );
}

// ============================================================================
// 1. Exhaustive PdfSchemaSpec & FuncSchemaSpec Registry Integrity (`PAR-14`/`ARCH-08`)
// ============================================================================

#[test]
fn pdf_and_func_schema_registry_exhaustive_integrity() {
    // All 42 RooPdfDef variants & all 16 RooFuncDef variants must be registered.
    assert_eq!(PDF_SCHEMAS.len(), 42, "expected 42 RooPdfDef schema specs");
    assert_eq!(
        FUNC_SCHEMAS.len(),
        16,
        "expected 16 RooFuncDef schema specs"
    );

    let mut seen_pdf_kinds: HashSet<PdfKind> = HashSet::new();
    let mut seen_toml_kinds: HashSet<&str> = HashSet::new();
    let mut seen_toml_aliases: HashMap<String, PdfKind> = HashMap::new();
    let mut seen_hs3_types: HashSet<&str> = HashSet::new();
    let mut seen_hs3_aliases: HashMap<String, PdfKind> = HashMap::new();

    for spec in PDF_SCHEMAS {
        assert!(
            seen_pdf_kinds.insert(spec.kind),
            "duplicate PdfKind {:?} in PDF_SCHEMAS",
            spec.kind
        );
        assert_eq!(
            spec.kind.spec(),
            spec,
            "PdfKind::spec() mismatch for {:?}",
            spec.kind
        );
        assert!(!spec.display_name.is_empty());
        assert!(!spec.toml_kind.is_empty());
        assert!(!spec.hs3_type.is_empty());

        // Unique canonical TOML kind & HS3 type across all 34 PDFs.
        assert!(
            seen_toml_kinds.insert(spec.toml_kind),
            "duplicate canonical toml_kind '{}'",
            spec.toml_kind
        );
        assert!(
            seen_hs3_types.insert(spec.hs3_type),
            "duplicate canonical hs3_type '{}'",
            spec.hs3_type
        );

        // Canonical names must resolve back to their own PdfKind.
        assert_eq!(
            PdfKind::from_toml_kind(spec.toml_kind),
            Some(spec.kind),
            "from_toml_kind failed for '{}'",
            spec.toml_kind
        );
        assert_eq!(
            PdfKind::from_hs3_type(spec.hs3_type),
            Some(spec.kind),
            "from_hs3_type failed for '{}'",
            spec.hs3_type
        );
        assert_eq!(
            decl_resolve_dist_kind(spec.hs3_type),
            Some(Hs3DistKind::Parametric(spec.kind)),
            "resolve_hs3_dist_kind failed for '{}'",
            spec.hs3_type
        );

        // No alias collisions across variants; every alias resolves back to spec.kind.
        assert!(
            spec.toml_aliases.contains(&spec.toml_kind),
            "toml_aliases for {:?} must contain canonical '{}'",
            spec.kind,
            spec.toml_kind
        );
        for &alias in spec.toml_aliases {
            let key = alias.to_ascii_lowercase();
            if let Some(prev) = seen_toml_aliases.insert(key.clone(), spec.kind) {
                panic!(
                    "TOML alias '{key}' collides between {prev:?} and {:?}",
                    spec.kind
                );
            }
            assert_eq!(PdfKind::from_toml_kind(alias), Some(spec.kind));
        }

        assert!(
            spec.hs3_aliases
                .iter()
                .any(|a| a.eq_ignore_ascii_case(spec.hs3_type)),
            "hs3_aliases for {:?} must contain canonical '{}'",
            spec.kind,
            spec.hs3_type
        );
        for &alias in spec.hs3_aliases {
            let key = alias.to_ascii_lowercase();
            if let Some(prev) = seen_hs3_aliases.insert(key.clone(), spec.kind) {
                panic!(
                    "HS3 alias '{key}' collides between {prev:?} and {:?}",
                    spec.kind
                );
            }
            assert_eq!(PdfKind::from_hs3_type(alias), Some(spec.kind));
            assert_eq!(
                decl_resolve_dist_kind(alias),
                Some(Hs3DistKind::Parametric(spec.kind))
            );
        }

        // Strict unknown-key tables must always allow name + kind/type.
        assert!(spec.toml_allowed_keys.contains(&"name"));
        assert!(spec.toml_allowed_keys.contains(&"kind"));
        assert!(spec.hs3_allowed_keys.contains(&"name"));
        assert!(spec.hs3_allowed_keys.contains(&"type"));
    }

    // Check structural category distribution sanity.
    assert!(PDF_SCHEMAS
        .iter()
        .any(|s| s.category == PdfCategory::Analytic));
    assert!(PDF_SCHEMAS
        .iter()
        .any(|s| s.category == PdfCategory::BinnedTemplate));
    assert!(PDF_SCHEMAS
        .iter()
        .any(|s| s.category == PdfCategory::Composite));
    assert!(PDF_SCHEMAS
        .iter()
        .any(|s| s.category == PdfCategory::Unsupported));

    // Verify all 14 FuncSchemaSpecs for uniqueness and collision-free resolution.
    let mut seen_func_kinds: HashSet<FuncKind> = HashSet::new();
    let mut seen_func_toml: HashMap<String, FuncKind> = HashMap::new();
    let mut seen_func_hs3: HashMap<String, FuncKind> = HashMap::new();
    for fspec in FUNC_SCHEMAS {
        assert!(seen_func_kinds.insert(fspec.kind));
        assert_eq!(fspec.kind.spec(), fspec);
        assert_eq!(FuncKind::from_toml_kind(fspec.toml_kind), Some(fspec.kind));
        assert_eq!(FuncKind::from_hs3_type(fspec.hs3_type), Some(fspec.kind));
        for &alias in fspec.toml_aliases {
            let k = alias.to_ascii_lowercase();
            assert!(
                seen_func_toml.insert(k.clone(), fspec.kind).is_none(),
                "Func TOML alias '{k}' collides"
            );
            assert_eq!(FuncKind::from_toml_kind(alias), Some(fspec.kind));
        }
        for &alias in fspec.hs3_aliases {
            let k = alias.to_ascii_lowercase();
            assert!(
                seen_func_hs3.insert(k.clone(), fspec.kind).is_none(),
                "Func HS3 alias '{k}' collides"
            );
            assert_eq!(FuncKind::from_hs3_type(alias), Some(fspec.kind));
        }
        assert!(fspec.toml_allowed_keys.contains(&"name"));
        assert!(fspec.toml_allowed_keys.contains(&"kind"));
        assert!(fspec.hs3_allowed_keys.contains(&"name"));
        assert!(fspec.hs3_allowed_keys.contains(&"type"));
    }
}

// ============================================================================
// 2. Exhaustive 34-PDF + 14-Func Full Pipeline Round-Trip (`TEST-17`)
//    Workspace -> TOML -> Workspace -> validate -> HS3 -> Workspace -> validate -> summarize
// ============================================================================

#[test]
fn all_34_pdf_variants_and_all_14_func_variants_full_toml_and_hs3_roundtrip() {
    let mut ws = empty_ws("exhaustive_34_pdf_14_func");

    // Variables (observables + parameters)
    let mut x_var = make_var("x", 125.0, 100.0, 160.0, false).1;
    x_var.bins = Some(RooBinning::Uniform {
        nbins: 3,
        lo: 100.0,
        hi: 160.0,
    });
    ws.variables.insert("x".to_string(), x_var);
    for (k, v) in [
        make_var("y", 0.5, 0.0, 1.0, false),
        make_var("mean", 125.0, 115.0, 135.0, false),
        make_var("sigma", 2.0, 0.5, 5.0, false),
        make_var("sigma_r", 2.8, 0.5, 6.0, false),
        make_var("width", 1.2, 0.1, 4.0, false),
        make_var("alpha_l", 1.5, 0.2, 5.0, false),
        make_var("n_l", 3.0, 1.0, 10.0, false),
        make_var("alpha_r", 1.8, 0.2, 5.0, false),
        make_var("n_r", 4.0, 1.0, 10.0, false),
        make_var("m0", 160.0, 150.0, 170.0, true),
        make_var("arg_c", -20.0, -50.0, -1.0, false),
        make_var("arg_p", 0.5, 0.1, 2.0, false),
        make_var("lam", -0.04, -0.2, -0.001, false),
        make_var("lam2", -0.09, -0.3, -0.001, false),
        make_var("c0", 1.0, 0.0, 10.0, false),
        make_var("c1", 0.5, -2.0, 2.0, false),
        make_var("c2", 0.2, -2.0, 2.0, false),
        make_var("frac", 0.35, 0.0, 1.0, false),
        make_var("nsig", 20.0, 0.0, 200.0, false),
        make_var("nbkg", 100.0, 0.0, 500.0, false),
        make_var("theta", 0.0, -5.0, 5.0, false),
        make_var("kap_lo", 0.9, 0.5, 1.0, true),
        make_var("kap_hi", 1.1, 1.0, 1.5, true),
        make_var("gam_k", 2.5, 1.0, 10.0, false),
        make_var("gam_b", 5.0, 0.5, 20.0, false),
        make_var("gam_mu", 95.0, 80.0, 100.0, false),
        make_var("pois_m", 120.0, 100.0, 150.0, false),
        make_var("bin_p0", 10.0, 0.0, 100.0, false),
        make_var("bin_p1", 20.0, 0.0, 100.0, false),
        make_var("bin_p2", 15.0, 0.0, 100.0, false),
        make_var("bb_bin0", 0.0, -5.0, 5.0, false),
        make_var("bb_bin1", 0.0, -5.0, 5.0, false),
        make_var("bb_bin2", 0.0, -5.0, 5.0, false),
        make_var("mz_a", 0.02, -1.0, 1.0, false),
        make_var("mz_b", -0.001, -0.5, 0.5, false),
        make_var("mz_c", 0.5, 0.0, 5.0, false),
        make_var("mz_m", 91.2, 85.0, 95.0, true),
        make_var("mz_w", 2.5, 1.0, 5.0, true),
        make_var("ln_k", 1.15, 1.01, 2.0, false),
        make_var("novo_tail", 0.25, -2.0, 2.0, false),
        make_var("john_gam", 0.2, -5.0, 5.0, false),
        make_var("john_del", 1.5, 0.2, 5.0, false),
        make_var("mh", 125.0, 120.0, 130.0, false),
        make_var("mvg_x1", 0.1, -5.0, 5.0, false),
        make_var("mvg_x2", -0.1, -5.0, 5.0, false),
        make_var("mvg_m1", 0.0, -5.0, 5.0, true),
        make_var("mvg_m2", 0.0, -5.0, 5.0, true),
    ] {
        ws.variables.insert(k, v);
    }

    // Categories
    ws.categories.insert(
        "cat_ch".to_string(),
        RooCatDef {
            name: "cat_ch".to_string(),
            states: vec![("chA".to_string(), 0), ("chB".to_string(), 1)],
            index: 0,
        },
    );
    ws.categories.insert(
        "cat_multi".to_string(),
        RooCatDef {
            name: "cat_multi".to_string(),
            states: vec![("exp".to_string(), 0), ("bern".to_string(), 1)],
            index: 0,
        },
    );

    // DataHist (1D and 2D) + DataSet
    ws.data_hists.insert(
        "dh_1d".to_string(),
        RooDataHistDef {
            name: "dh_1d".to_string(),
            observables: vec!["x".to_string()],
            bin_edges: vec![vec![100.0, 120.0, 140.0, 160.0]],
            weights: vec![12.0, 28.0, 10.0],
            sumw2: vec![12.0, 28.0, 10.0],
            sum_entries: 50.0,
        },
    );
    ws.datasets.insert(
        "data_obs".to_string(),
        RooDataSetDef {
            name: "data_obs".to_string(),
            observables: vec!["x".to_string()],
            columns: vec![vec![110.0, 125.0, 145.0]],
            cat_columns: vec![("cat_ch".to_string(), vec![0, 0, 1])],
            weights: Some(vec![1.0, 1.5, 1.0]),
            sum_weights: 3.5,
            num_entries: 3,
        },
    );

    // ALL 14 RooFuncDef variants
    ws.functions
        .insert("f_const".to_string(), RooFuncDef::Const(2.5));
    ws.functions.insert(
        "f_formula".to_string(),
        RooFuncDef::Formula {
            expression: "@0 + 2.0*@1".to_string(),
            dependents: vec!["mean".to_string(), "sigma".to_string()],
        },
    );
    ws.formulas.insert(
        "f_formula".to_string(),
        RooFormulaDef {
            name: "f_formula".to_string(),
            expression: "@0 + 2.0*@1".to_string(),
            dependents: vec!["mean".to_string(), "sigma".to_string()],
        },
    );
    ws.functions.insert(
        "f_prod".to_string(),
        RooFuncDef::Product(vec!["nsig".to_string(), "f_const".to_string()]),
    );
    ws.functions.insert(
        "f_add".to_string(),
        RooFuncDef::Addition(vec!["nsig".to_string(), "nbkg".to_string()]),
    );
    ws.functions.insert(
        "f_lin".to_string(),
        RooFuncDef::LinearVar {
            var: "x".to_string(),
            slope: "c0".to_string(),
            offset: "c1".to_string(),
        },
    );
    ws.functions.insert(
        "f_rec".to_string(),
        RooFuncDef::RecursiveFraction(vec!["frac".to_string(), "c2".to_string()]),
    );
    ws.functions.insert(
        "f_pnorm".to_string(),
        RooFuncDef::ProcessNormalization {
            nominal: 12.5,
            sym_log_kappas: vec![("theta".to_string(), 0.05)],
            asym_log_kappas: vec![("theta".to_string(), -0.04, 0.06)],
            other_factors: vec!["nsig".to_string()],
        },
    );
    ws.functions.insert(
        "f_asym".to_string(),
        RooFuncDef::AsymPow {
            kappa_low: "kap_lo".to_string(),
            kappa_high: "kap_hi".to_string(),
            theta: "theta".to_string(),
        },
    );
    ws.functions.insert(
        "f_spline".to_string(),
        RooFuncDef::Spline1D {
            x: "x".to_string(),
            xs: vec![100.0, 120.0, 140.0, 160.0],
            ys: vec![1.0, 1.4, 1.1, 0.9],
            interp_type: "CSPLINE".to_string(),
        },
    );
    ws.functions.insert(
        "f_hist".to_string(),
        RooFuncDef::HistFunc {
            observables: vec!["x".to_string()],
            data_hist: "dh_1d".to_string(),
            interpolation_order: 0,
            cdf_boundaries: false,
        },
    );
    ws.functions.insert(
        "f_cmshist".to_string(),
        RooFuncDef::CmsHistFunc {
            x: "x".to_string(),
            bin_edges: vec![100.0, 120.0, 140.0, 160.0],
            bin_widths: vec![20.0, 20.0, 20.0],
            nominal: vec![0.5, 1.2, 0.4],
            bin_errors: vec![0.05, 0.1, 0.04],
            vmorphs: vec!["theta".to_string()],
            vmorph_templates: vec![(vec![0.45, 1.1, 0.35], vec![0.55, 1.3, 0.45])],
            vtype: 0,
            vsmooth_par: 1.0,
            divide_by_width: true,
        },
    );
    ws.functions.insert(
        "f_cmserr".to_string(),
        RooFuncDef::CmsHistErrorPropagator {
            x: "x".to_string(),
            funcs: vec!["f_cmshist".to_string()],
            coeffs: vec!["c0".to_string()],
            binpars: vec![
                "bb_bin0".to_string(),
                "bb_bin1".to_string(),
                "bb_bin2".to_string(),
            ],
            bintypes: vec![vec![1], vec![1], vec![1]],
        },
    );
    ws.functions.insert(
        "f_cmswrap".to_string(),
        RooFuncDef::CmsHistFuncWrapper {
            x: "x".to_string(),
            func: "f_cmshist".to_string(),
            err: "f_cmserr".to_string(),
            idx: 0,
        },
    );
    ws.functions.insert(
        "f_cmssum".to_string(),
        RooFuncDef::CmsHistSum {
            x: "x".to_string(),
            bin_edges: vec![100.0, 120.0, 140.0, 160.0],
            bin_widths: vec![20.0, 20.0, 20.0],
            morphpars: vec!["theta".to_string()],
            coeffpars: vec!["c0".to_string()],
            binpars: vec![
                "bb_bin0".to_string(),
                "bb_bin1".to_string(),
                "bb_bin2".to_string(),
            ],
            n_procs: 1,
            n_morphs: 1,
            storage: vec![
                vec![0.5, 1.2, 0.4],
                vec![0.0, 0.0, 0.0],
                vec![0.1, 0.2, 0.1],
            ],
            process_fields: vec![0],
            vmorph_fields: vec![1],
            bin_errors: vec![vec![0.05, 0.1, 0.04]],
            vtype: vec![0],
            vsmooth_par: vec![1.0],
            bintypes: vec![vec![1], vec![1], vec![1]],
        },
    );
    ws.functions.insert(
        "f_cmshmorph".to_string(),
        RooFuncDef::CmsHistHorizontalMorph {
            x: "x".to_string(),
            bin_edges: vec![100.0, 120.0, 140.0, 160.0],
            bin_widths: vec![20.0, 20.0, 20.0],
            bin_errors: vec![0.05, 0.1, 0.04],
            hmorph: "mh".to_string(),
            hpoints: vec![120.0, 125.0, 130.0],
            templates: vec![
                vec![0.8, 0.9, 0.3],
                vec![0.5, 1.2, 0.4],
                vec![0.3, 0.9, 0.8],
            ],
            vmorphs: vec!["theta".to_string()],
            vmorph_templates: vec![
                vec![(vec![0.75, 0.85, 0.25], vec![0.85, 0.95, 0.35])],
                vec![(vec![0.45, 1.10, 0.35], vec![0.55, 1.30, 0.45])],
                vec![(vec![0.25, 0.85, 0.75], vec![0.35, 0.95, 0.85])],
            ],
            htype: 1,
            mtype: 0,
            vtype: 0,
            vsmooth_par: 1.0,
            divide_by_width: true,
        },
    );
    ws.functions.insert(
        "f_unsup".to_string(),
        RooFuncDef::Unsupported {
            class_name: "MyCustomRooAbsReal".to_string(),
            servers: vec!["x".to_string()],
        },
    );

    // ALL 34 RooPdfDef variants
    let pdfs_all: Vec<(&str, RooPdfDef)> = vec![
        (
            "p_gauss",
            RooPdfDef::Gaussian {
                x: "x".into(),
                mean: "mean".into(),
                sigma: "sigma".into(),
            },
        ),
        (
            "p_cb",
            RooPdfDef::CrystalBall {
                x: "x".into(),
                mean: "mean".into(),
                sigma: "sigma".into(),
                alpha: "alpha_l".into(),
                n: "n_l".into(),
            },
        ),
        (
            "p_dcb",
            RooPdfDef::DoubleCrystalBall {
                x: "x".into(),
                mean: "mean".into(),
                sigma: "sigma".into(),
                sigma_r: Some("sigma_r".into()),
                alpha_l: "alpha_l".into(),
                n_l: "n_l".into(),
                alpha_r: "alpha_r".into(),
                n_r: "n_r".into(),
            },
        ),
        (
            "p_voigt",
            RooPdfDef::Voigtian {
                x: "x".into(),
                mean: "mean".into(),
                width: "width".into(),
                sigma: "sigma".into(),
            },
        ),
        (
            "p_bw",
            RooPdfDef::BreitWigner {
                x: "x".into(),
                mean: "mean".into(),
                width: "width".into(),
            },
        ),
        (
            "p_landau",
            RooPdfDef::Landau {
                x: "x".into(),
                mean: "mean".into(),
                sigma: "sigma".into(),
            },
        ),
        (
            "p_argus",
            RooPdfDef::Argus {
                x: "x".into(),
                m0: "m0".into(),
                c: "arg_c".into(),
                p: "arg_p".into(),
            },
        ),
        (
            "p_exp",
            RooPdfDef::Exponential {
                x: "x".into(),
                lambda: "lam".into(),
                negate: false,
            },
        ),
        (
            "p_sumexp",
            RooPdfDef::SumExp {
                x: "x".into(),
                terms: vec![("c0".into(), "lam".into()), ("c1".into(), "lam2".into())],
            },
        ),
        (
            "p_pow",
            RooPdfDef::PowerLaw {
                x: "x".into(),
                exponent: "arg_p".into(),
            },
        ),
        (
            "p_laurent",
            RooPdfDef::Laurent {
                x: "x".into(),
                terms: vec![("c0".into(), 2.0), ("c1".into(), 3.0)],
            },
        ),
        (
            "p_dijet",
            RooPdfDef::Dijet {
                x: "x".into(),
                sqrt_s: 13000.0,
                params: vec!["c0".into(), "c1".into()],
            },
        ),
        (
            "p_bern",
            RooPdfDef::Bernstein {
                x: "x".into(),
                coeffs: vec!["c0".into(), "c1".into(), "c2".into()],
                xmin: Some(100.0),
                xmax: Some(160.0),
                squared: false,
                implicit_c0: false,
            },
        ),
        (
            "p_cheb",
            RooPdfDef::Chebychev {
                x: "x".into(),
                coeffs: vec!["c1".into(), "c2".into()],
            },
        ),
        (
            "p_poly",
            RooPdfDef::Polynomial {
                x: "x".into(),
                coeffs: vec!["c1".into(), "c2".into()],
                lowest_order: 1,
            },
        ),
        (
            "p_generic",
            RooPdfDef::GenericPdf {
                formula: "exp(@1 * @0)".into(),
                dependents: vec!["x".into(), "lam".into()],
            },
        ),
        (
            "p_hist",
            RooPdfDef::HistPdf {
                observables: vec!["x".into()],
                data_hist: "dh_1d".into(),
                interpolation_order: 0,
            },
        ),
        (
            "p_psb",
            RooPdfDef::ParametricShapeBinPdf {
                pdf: "p_gauss".into(),
                observable: "x".into(),
                bin_edges: vec![100.0, 120.0, 140.0, 160.0],
            },
        ),
        (
            "p_add",
            RooPdfDef::AddPdf {
                pdfs: vec!["p_gauss".into(), "p_exp".into()],
                coeffs: vec!["nsig".into(), "nbkg".into()],
                recursive: false,
                extended: true,
                ref_coef_range_name: None,
            },
        ),
        (
            "p_ext",
            RooPdfDef::ExtendPdf {
                pdf: "p_gauss".into(),
                norm: "nsig".into(),
                range_name: None,
            },
        ),
        (
            "p_prod",
            RooPdfDef::ProdPdf {
                pdfs: vec!["p_add".into(), "p_bifur".into()],
                conditional_obs: vec![],
            },
        ),
        (
            "p_multi",
            RooPdfDef::MultiPdf {
                cat: "cat_multi".into(),
                pdfs: vec!["p_exp".into(), "p_bern".into()],
                correction: 0.5,
                per_pdf_corrections: vec![1.0, 2.0],
            },
        ),
        (
            "p_sim",
            RooPdfDef::Simultaneous {
                index_cat: "cat_ch".into(),
                channel_pdfs: vec![
                    ("chA".into(), "p_add".into()),
                    ("chB".into(), "p_multi".into()),
                ],
            },
        ),
        (
            "p_bifur",
            RooPdfDef::BifurGauss {
                x: "x".into(),
                mean: "mean".into(),
                sigma_l: "sigma".into(),
                sigma_r: "sigma_r".into(),
            },
        ),
        (
            "p_unif",
            RooPdfDef::Uniform {
                observables: vec!["x".into()],
            },
        ),
        (
            "p_gamma",
            RooPdfDef::Gamma {
                x: "x".into(),
                gamma: "gam_k".into(),
                beta: "gam_b".into(),
                mu: "gam_mu".into(),
            },
        ),
        (
            "p_pois",
            RooPdfDef::Poisson {
                x: "x".into(),
                mean: "pois_m".into(),
                no_rounding: true,
                protect_negative: true,
            },
        ),
        (
            "p_phist",
            RooPdfDef::ParametricHist {
                x: "x".into(),
                pars: vec!["bin_p0".into(), "bin_p1".into(), "bin_p2".into()],
                bin_edges: vec![100.0, 120.0, 140.0, 160.0],
                morph_coeffs: vec!["theta".into()],
                smooth_region: 1.0,
                morph_diffs: vec![vec![0.5], vec![1.0], vec![0.3]],
                morph_sums: vec![vec![0.1], vec![0.2], vec![0.05]],
            },
        ),
        (
            "p_realsum",
            RooPdfDef::RealSumPdf {
                funcs: vec!["f_cmswrap".into()],
                coeffs: vec!["c0".into()],
                extended: true,
                do_floor: true,
            },
        ),
        (
            "p_fft",
            RooPdfDef::FftConv {
                x: "x".into(),
                pdf1: "p_bw".into(),
                pdf2: "p_gauss".into(),
                buffer_fraction: 0.15,
                buffer_strategy: 0,
                n_bins: Some(1024),
                shift1: 0.0,
                shift2: 0.0,
                cache_obs: vec![],
            },
        ),
        (
            "p_fvi2d",
            RooPdfDef::FastVerticalInterpHistPdf2D {
                x: "x".into(),
                y: "y".into(),
                coefs: vec!["theta".into()],
                funcs: vec![],
                smooth_region: 1.0,
                smooth_algo: 1,
                conditional: false,
                inline_x_edges: vec![100.0, 130.0, 160.0],
                inline_y_edges: vec![0.0, 0.5, 1.0],
                inline_nominal: vec![0.2, 0.3, 0.3, 0.2],
                inline_morph_diffs: vec![vec![0.02, -0.02, 0.01, -0.01]],
                inline_morph_sums: vec![vec![0.0, 0.0, 0.0, 0.0]],
            },
        ),
        (
            "p_modz",
            RooPdfDef::ModZ {
                x: "x".into(),
                a: "mz_a".into(),
                b: Some("mz_b".into()),
                c: Some("mz_c".into()),
                m: Some("mz_m".into()),
                w: Some("mz_w".into()),
                bern_coeffs: vec!["c0".into(), "c1".into()],
                xmin: Some(100.0),
                xmax: Some(160.0),
            },
        ),
        (
            "p_sum2exp",
            RooPdfDef::SumTwoExp {
                x: "x".into(),
                a1: "lam".into(),
                a2: "lam2".into(),
                f: "frac".into(),
                m: Some("mean".into()),
                offset: true,
            },
        ),
        (
            "p_lognormal",
            RooPdfDef::Lognormal {
                x: "x".into(),
                m0: "mean".into(),
                k: "ln_k".into(),
                use_standard_parametrization: false,
            },
        ),
        (
            "p_novosibirsk",
            RooPdfDef::Novosibirsk {
                x: "x".into(),
                peak: "mean".into(),
                width: "sigma".into(),
                tail: "novo_tail".into(),
            },
        ),
        (
            "p_johnson",
            RooPdfDef::Johnson {
                x: "x".into(),
                mu: "mean".into(),
                lambda: "sigma".into(),
                gamma: "john_gam".into(),
                delta: "john_del".into(),
                mass_threshold: Some(100.0),
            },
        ),
        (
            "p_exppdf",
            RooPdfDef::ExpPdf {
                x: "x".into(),
                a1: "lam".into(),
                m: Some("mz_m".into()),
                offset: true,
            },
        ),
        (
            "p_powlawpdf",
            RooPdfDef::PowerLawPdf {
                x: "x".into(),
                exponent: "arg_p".into(),
                m: None,
                offset: true,
            },
        ),
        (
            "p_fvi1d",
            RooPdfDef::FastVerticalInterpHistPdf {
                x: "x".into(),
                coefs: vec!["theta".into()],
                funcs: vec![],
                smooth_region: 1.0,
                smooth_algo: 6,
                inline_edges: vec![100.0, 120.0, 140.0, 160.0],
                inline_nominal: vec![0.01, 0.03, 0.01],
                inline_morph_diffs: vec![vec![0.002, -0.004, 0.002]],
                inline_morph_sums: vec![vec![0.0, 0.0, 0.0]],
            },
        ),
        (
            "p_vinterp",
            RooPdfDef::VerticalInterpPdf {
                funcs: vec!["p_gauss".into(), "p_cb".into(), "p_bw".into()],
                coefs: vec!["theta".into()],
                quadratic_region: 1.0,
                quadratic_algo: 0,
                pdf_floor: 1e-10,
                integral_floor: 1e-10,
            },
        ),
        (
            "p_mvg",
            RooPdfDef::MultiVarGaussian {
                x: vec!["mvg_x1".into(), "mvg_x2".into()],
                mu: vec!["mvg_m1".into(), "mvg_m2".into()],
                cov: vec![1.0, 0.5, 0.5, 1.0],
                precision: vec![],
            },
        ),
        (
            "p_unsup",
            RooPdfDef::Unsupported {
                class_name: "MyCustomRooAbsPdf".into(),
                servers: vec!["x".into()],
            },
        ),
    ];

    // Confirm our test fixture covers EVERY SINGLE PdfKind & FuncKind variant!
    let covered_pdfs: HashSet<PdfKind> = pdfs_all.iter().map(|(_, p)| PdfKind::of_def(p)).collect();
    assert_eq!(
        covered_pdfs.len(),
        PDF_SCHEMAS.len(),
        "test fixture must cover all 34 PdfKinds"
    );
    let covered_funcs: HashSet<FuncKind> = ws.functions.values().map(FuncKind::of_def).collect();
    assert_eq!(
        covered_funcs.len(),
        FUNC_SCHEMAS.len(),
        "test fixture must cover all 14 FuncKinds"
    );

    for (name, def) in &pdfs_all {
        ws.pdfs.insert((*name).to_string(), def.clone());
    }

    ws.model_configs.push(RooModelConfigDef {
        name: "ModelConfig".to_string(),
        pdf: Some("p_sim".to_string()),
        observables: vec!["x".to_string()],
        pois: vec!["nsig".to_string()],
        nuisances: vec!["nbkg".to_string(), "theta".to_string()],
        global_observables: vec![],
    });

    ws.snapshots.insert(
        "postfit".to_string(),
        vec![make_var("nsig", 42.0, 0.0, 200.0, false).1],
    );

    // 0) Validate initial graph
    validate_workspace(&ws).expect("initial 34-PDF + 14-Func workspace must validate");

    // 1) Workspace -> TOML -> Workspace -> validate
    let toml_text = export_declarative_toml(&ws).expect("export_declarative_toml");
    let ws_from_toml = parse_declarative_toml(&toml_text, None).expect("parse_declarative_toml");
    validate_workspace(&ws_from_toml).expect("TOML round-tripped workspace must validate");

    assert_eq!(ws_from_toml.pdfs.len(), ws.pdfs.len());
    for (name, orig) in &ws.pdfs {
        let rt = ws_from_toml
            .pdfs
            .get(name)
            .unwrap_or_else(|| panic!("TOML round-trip dropped PDF '{name}'"));
        assert_eq!(
            PdfKind::of_def(rt),
            PdfKind::of_def(orig),
            "TOML kind mismatch for '{name}'"
        );
    }
    assert_eq!(ws_from_toml.functions.len(), ws.functions.len());
    for (name, orig) in &ws.functions {
        let rt = ws_from_toml
            .functions
            .get(name)
            .unwrap_or_else(|| panic!("TOML round-trip dropped function '{name}'"));
        assert_eq!(
            FuncKind::of_def(rt),
            FuncKind::of_def(orig),
            "TOML func kind mismatch for '{name}'"
        );
    }

    // 2) Workspace (from TOML) -> HS3 JSON -> Workspace -> validate
    let hs3_text = export_hs3_json(&ws_from_toml).expect("export_hs3_json");
    let ws_from_hs3 = parse_hs3_json(&hs3_text, None).expect("parse_hs3_json");
    validate_workspace(&ws_from_hs3).expect("HS3 round-tripped workspace must validate");

    assert_eq!(ws_from_hs3.pdfs.len(), ws.pdfs.len());
    for (name, orig) in &ws.pdfs {
        let rt = ws_from_hs3
            .pdfs
            .get(name)
            .unwrap_or_else(|| panic!("HS3 round-trip dropped PDF '{name}'"));
        assert_eq!(
            PdfKind::of_def(rt),
            PdfKind::of_def(orig),
            "HS3 kind mismatch for '{name}'"
        );
    }
    for (name, orig) in &ws.functions {
        let rt = ws_from_hs3
            .functions
            .get(name)
            .unwrap_or_else(|| panic!("HS3 round-trip dropped function '{name}'"));
        assert_eq!(
            FuncKind::of_def(rt),
            FuncKind::of_def(orig),
            "HS3 func kind mismatch for '{name}'"
        );
    }

    // 3) Inspect summary renders cleanly, including WS-21 RealSumPdf function lookup
    let summary = summarize_workspace(&ws_from_hs3);
    assert!(summary.contains("exhaustive_34_pdf_14_func"));
    assert!(summary.contains("p_sim"));
    assert!(summary.contains("p_multi"));
    assert!(summary.contains("MyCustomRooAbsPdf"));
    assert!(summary.contains("MyCustomRooAbsReal"));
}

// ============================================================================
// 3. HS3 Duplicate & Unknown-Field Strict Parity with TOML (`PAR-14`/`ARCH-08`)
// ============================================================================

#[test]
fn hs3_duplicate_and_unknown_field_strict_parity_with_toml() {
    let base_hs3 = json!({
        "metadata": { "hs3_version": "0.2" },
        "domains": [{
            "name": "default_domain",
            "type": "product_domain",
            "axes": [
                { "name": "x", "min": 100.0, "max": 160.0 },
                { "name": "mean", "min": 115.0, "max": 135.0 },
                { "name": "sigma", "min": 0.5, "max": 5.0 }
            ]
        }],
        "parameter_points": [{
            "name": "default_values",
            "parameters": [
                { "name": "x", "value": 125.0 },
                { "name": "mean", "value": 125.0 },
                { "name": "sigma", "value": 2.0 }
            ]
        }],
        "functions": [{
            "name": "f1",
            "type": "generic_function",
            "expression": "mean + sigma",
            "parameters": ["mean", "sigma"]
        }],
        "distributions": [{
            "name": "g1",
            "type": "gaussian_dist",
            "x": "x",
            "mean": "mean",
            "sigma": "sigma"
        }],
        "data": [{
            "name": "obs",
            "type": "unbinned",
            "axes": [{ "name": "x" }],
            "entries": [[124.0], [125.0], [126.0]]
        }],
        "likelihoods": [{
            "name": "L1",
            "distributions": ["g1"],
            "data": ["obs"]
        }],
        "analyses": [{
            "name": "A1",
            "likelihood": "L1",
            "parameters_of_interest": ["mean"]
        }]
    });

    // Baseline must succeed cleanly.
    parse_hs3_json(&base_hs3.to_string(), None).expect("baseline HS3 must parse");

    // --- Strict unknown-field rejections in HS3 ---
    let mut bad_top = base_hs3.clone();
    bad_top["bogus_top_section"] = json!([]);
    let err = parse_hs3_json(&bad_top.to_string(), None).expect_err("unknown top-level key");
    assert!(err.contains("bogus_top_section"), "got: {err}");

    let mut bad_dist_field = base_hs3.clone();
    bad_dist_field["distributions"][0]["sgima"] = json!("sigma");
    let err = parse_hs3_json(&bad_dist_field.to_string(), None).expect_err("typo on gaussian_dist");
    assert!(err.contains("sgima"), "got: {err}");

    let mut bad_func_field = base_hs3.clone();
    bad_func_field["functions"][0]["bogus_func_key"] = json!(1);
    let err = parse_hs3_json(&bad_func_field.to_string(), None).expect_err("unknown function key");
    assert!(err.contains("bogus_func_key"), "got: {err}");

    let mut bad_domain_field = base_hs3.clone();
    bad_domain_field["domains"][0]["extra_domain_key"] = json!(true);
    let err = parse_hs3_json(&bad_domain_field.to_string(), None).expect_err("unknown domain key");
    assert!(err.contains("extra_domain_key"), "got: {err}");

    let mut bad_pp_field = base_hs3.clone();
    bad_pp_field["parameter_points"][0]["unknown_pp_key"] = json!(1);
    let err = parse_hs3_json(&bad_pp_field.to_string(), None).expect_err("unknown pp key");
    assert!(err.contains("unknown_pp_key"), "got: {err}");

    let mut bad_lh_field = base_hs3.clone();
    bad_lh_field["likelihoods"][0]["unknown_lh_key"] = json!(1);
    let err = parse_hs3_json(&bad_lh_field.to_string(), None).expect_err("unknown lh key");
    assert!(err.contains("unknown_lh_key"), "got: {err}");

    let mut bad_an_field = base_hs3.clone();
    bad_an_field["analyses"][0]["unknown_an_key"] = json!(1);
    let err = parse_hs3_json(&bad_an_field.to_string(), None).expect_err("unknown analysis key");
    assert!(err.contains("unknown_an_key"), "got: {err}");

    // --- Matching strict unknown-field rejections in TOML ---
    let bad_toml_pdf = r#"
[workspace]
name = "w"

[[parameters]]
name = "x"
value = 125.0
min = 100.0
max = 160.0

[[parameters]]
name = "mean"
value = 125.0
min = 115.0
max = 135.0

[[parameters]]
name = "sigma"
value = 2.0
min = 0.5
max = 5.0

[[pdfs]]
name = "g1"
kind = "gaussian"
x = "x"
mean = "mean"
sigma = "sigma"
sgima = "sigma"
"#;
    let err = parse_declarative_toml(bad_toml_pdf, None).expect_err("TOML typo key");
    assert!(err.contains("sgima"), "got: {err}");

    // --- Strict duplicate-definition rejections in HS3 ---
    let mut dup_domain = base_hs3.clone();
    dup_domain["domains"].as_array_mut().unwrap().push(json!({
        "name": "default_domain",
        "type": "product_domain",
        "axes": []
    }));
    let err = parse_hs3_json(&dup_domain.to_string(), None).expect_err("duplicate domain");
    assert!(err.contains("duplicate domain"), "got: {err}");

    let mut dup_axis = base_hs3.clone();
    dup_axis["domains"][0]["axes"]
        .as_array_mut()
        .unwrap()
        .push(json!({ "name": "x", "min": 100.0, "max": 160.0 }));
    let err = parse_hs3_json(&dup_axis.to_string(), None).expect_err("duplicate domain axis");
    assert!(err.contains("duplicate axis"), "got: {err}");

    let mut dup_param = base_hs3.clone();
    dup_param["parameter_points"][0]["parameters"]
        .as_array_mut()
        .unwrap()
        .push(json!({ "name": "mean", "value": 126.0 }));
    let err = parse_hs3_json(&dup_param.to_string(), None).expect_err("duplicate param");
    assert!(err.contains("duplicate parameter"), "got: {err}");

    let mut dup_pp_name = base_hs3.clone();
    dup_pp_name["parameter_points"]
        .as_array_mut()
        .unwrap()
        .push(json!({
            "name": "default_values",
            "parameters": []
        }));
    let err = parse_hs3_json(&dup_pp_name.to_string(), None).expect_err("duplicate pp name");
    assert!(err.contains("duplicate parameter_point"), "got: {err}");

    let mut dup_snap_param = base_hs3.clone();
    dup_snap_param["parameter_points"]
        .as_array_mut()
        .unwrap()
        .push(json!({
            "name": "snap1",
            "parameters": [
                { "name": "mean", "value": 124.0 },
                { "name": "mean", "value": 126.0 }
            ]
        }));
    let err = parse_hs3_json(&dup_snap_param.to_string(), None).expect_err("duplicate snap param");
    assert!(err.contains("duplicate parameter"), "got: {err}");

    let mut dup_func = base_hs3.clone();
    dup_func["functions"].as_array_mut().unwrap().push(json!({
        "name": "f1",
        "type": "generic_function",
        "expression": "mean",
        "parameters": ["mean"]
    }));
    let err = parse_hs3_json(&dup_func.to_string(), None).expect_err("duplicate func");
    assert!(err.contains("duplicate function"), "got: {err}");

    let mut dup_dist = base_hs3.clone();
    dup_dist["distributions"]
        .as_array_mut()
        .unwrap()
        .push(json!({
            "name": "g1",
            "type": "gaussian_dist",
            "x": "x",
            "mean": "mean",
            "sigma": "sigma"
        }));
    let err = parse_hs3_json(&dup_dist.to_string(), None).expect_err("duplicate dist");
    assert!(err.contains("duplicate distribution"), "got: {err}");

    let mut dup_data = base_hs3.clone();
    dup_data["data"].as_array_mut().unwrap().push(json!({
        "name": "obs",
        "type": "unbinned",
        "axes": [{ "name": "x" }],
        "entries": [[125.0]]
    }));
    let err = parse_hs3_json(&dup_data.to_string(), None).expect_err("duplicate dataset");
    assert!(err.contains("duplicate dataset"), "got: {err}");

    let mut dup_lh = base_hs3.clone();
    dup_lh["likelihoods"].as_array_mut().unwrap().push(json!({
        "name": "L1",
        "distributions": ["g1"],
        "data": ["obs"]
    }));
    let err = parse_hs3_json(&dup_lh.to_string(), None).expect_err("duplicate likelihood");
    assert!(err.contains("duplicate likelihood"), "got: {err}");

    let mut dup_an = base_hs3.clone();
    dup_an["analyses"].as_array_mut().unwrap().push(json!({
        "name": "A1",
        "likelihood": "L1",
        "parameters_of_interest": ["mean"]
    }));
    let err = parse_hs3_json(&dup_an.to_string(), None).expect_err("duplicate analysis");
    assert!(err.contains("duplicate analysis"), "got: {err}");

    let mut dup_sim_ch = base_hs3.clone();
    dup_sim_ch["distributions"]
        .as_array_mut()
        .unwrap()
        .push(json!({
            "name": "sim_bad",
            "type": "simultaneous_dist",
            "index_cat": "ch",
            "channels": [
                ["sr", "g1"],
                ["sr", "g1"]
            ]
        }));
    let err = parse_hs3_json(&dup_sim_ch.to_string(), None).expect_err("duplicate sim channel");
    assert!(err.contains("duplicate channel"), "got: {err}");
}

// ============================================================================
// 4. Shared HS3 Registry & Cross-Dialect Routing Parity (`ARCH-09`/`PHYS-26`)
// ============================================================================

#[test]
fn shared_hs3_registry_and_cross_dialect_routing_parity() {
    // 1) Binned `hs3` and parametric `declarative` resolve every shared distribution identically.
    let shared_types = [
        (HS3_DIST_HISTFACTORY, Some(Hs3DistKind::HistFactory)),
        (HS3_DIST_LOGNORMAL, Some(Hs3DistKind::LogNormal)),
        (
            HS3_DIST_GAUSSIAN,
            Some(Hs3DistKind::Parametric(PdfKind::Gaussian)),
        ),
        (
            HS3_DIST_NORMAL,
            Some(Hs3DistKind::Parametric(PdfKind::Gaussian)),
        ),
        (
            HS3_DIST_BIFURCATED_GAUSSIAN,
            Some(Hs3DistKind::Parametric(PdfKind::BifurGauss)),
        ),
        (
            HS3_DIST_BIFURKATED_GAUSSIAN,
            Some(Hs3DistKind::Parametric(PdfKind::BifurGauss)),
        ),
        (
            HS3_DIST_POISSON,
            Some(Hs3DistKind::Parametric(PdfKind::Poisson)),
        ),
        (
            HS3_DIST_GAMMA,
            Some(Hs3DistKind::Parametric(PdfKind::Gamma)),
        ),
        (
            HS3_DIST_UNIFORM,
            Some(Hs3DistKind::Parametric(PdfKind::Uniform)),
        ),
        (
            HS3_DIST_EXPONENTIAL,
            Some(Hs3DistKind::Parametric(PdfKind::Exponential)),
        ),
        (
            HS3_DIST_MIXTURE,
            Some(Hs3DistKind::Parametric(PdfKind::AddPdf)),
        ),
        (HS3_DIST_SUM, Some(Hs3DistKind::Parametric(PdfKind::AddPdf))),
        (
            HS3_DIST_CRYSTALBALL_DOUBLESIDED,
            Some(Hs3DistKind::Parametric(PdfKind::DoubleCrystalBall)),
        ),
        ("ARGUS_dist", Some(Hs3DistKind::Parametric(PdfKind::Argus))),
        (
            HS3_DIST_GENERIC,
            Some(Hs3DistKind::Parametric(PdfKind::GenericPdf)),
        ),
        ("unknown_made_up_dist", None),
    ];

    for (raw, expected) in shared_types {
        assert_eq!(
            hs3_resolve_dist_kind(raw),
            expected,
            "hs3::resolve_hs3_dist_kind mismatch for '{raw}'"
        );
        assert_eq!(
            decl_resolve_dist_kind(raw),
            expected,
            "declarative::resolve_hs3_dist_kind mismatch for '{raw}'"
        );
    }

    // 2) Cross-dialect classification & routing diagnostics.
    let card_txt = r#"
imax 1
jmax 1
kmax *
------------
bin          sr
observation  115
------------
bin          sr     sr
process      sig    bkg
process      0      1
rate         20     100
------------
lumi   lnN   1.05   1.05
sym_p  param 0.0    1.0
bkg_s  param 0.0    -0.8/+1.2
"#;
    let card = parse_datacard("binned_test.txt", card_txt).expect("parse_datacard");
    let binned_model = Model::new(&card, None).expect("Model::new");
    let binned_hs3 = export_model_to_hs3_json(&binned_model, "binned_test").expect("export binned");
    let binned_val: Value = serde_json::from_str(&binned_hs3).expect("parse binned JSON");

    assert_eq!(
        hs3_classify_dialect(&binned_val),
        Hs3Dialect::BinnedHistFactory
    );
    assert_eq!(
        decl_classify_dialect(&binned_val),
        Hs3Dialect::BinnedHistFactory
    );

    // Parametric HS3 document
    let param_hs3 = json!({
        "metadata": { "hs3_version": HS3_VERSION },
        "domains": [{
            "name": "default_domain",
            "type": "product_domain",
            "axes": [
                { "name": "x", "min": 100.0, "max": 160.0 },
                { "name": "mean", "min": 115.0, "max": 135.0 },
                { "name": "sigma", "min": 0.5, "max": 5.0 }
            ]
        }],
        "parameter_points": [{
            "name": "default_values",
            "parameters": [
                { "name": "x", "value": 125.0 },
                { "name": "mean", "value": 125.0 },
                { "name": "sigma", "value": 2.0 }
            ]
        }],
        "distributions": [{
            "name": "g",
            "type": "gaussian_dist",
            "x": "x",
            "mean": "mean",
            "sigma": "sigma"
        }]
    });
    assert_eq!(
        hs3_classify_dialect(&param_hs3),
        Hs3Dialect::ParametricWorkspace
    );
    assert_eq!(
        decl_classify_dialect(&param_hs3),
        Hs3Dialect::ParametricWorkspace
    );

    // Hybrid & Empty classification
    let hybrid_hs3 = json!({
        "distributions": [
            { "name": "ch1", "type": "histfactory_dist" },
            { "name": "g", "type": "exponential_dist" }
        ]
    });
    assert_eq!(hs3_classify_dialect(&hybrid_hs3), Hs3Dialect::Hybrid);
    assert_eq!(
        hs3_classify_dialect(&json!({ "distributions": [] })),
        Hs3Dialect::Empty
    );

    // Handing parametric HS3 to binned importer gives clear cross-dialect diagnostic!
    let err_binned = import_model_from_hs3_json(&param_hs3.to_string())
        .expect_err("binned importer must reject parametric HS3");
    assert!(
        err_binned.contains("parse_hs3_json") && err_binned.contains("gaussian_dist"),
        "expected cross-dialect guidance, got: {err_binned}"
    );

    // Handing binned HS3 to parametric importer gives clear cross-dialect diagnostic!
    let err_param = parse_hs3_json(&binned_hs3, None)
        .expect_err("parametric importer must reject histfactory_dist HS3");
    assert!(
        err_param.contains("import_model_from_hs3_json") && err_param.contains("histfactory_dist"),
        "expected cross-dialect guidance, got: {err_param}"
    );

    // 3) Binned HS3 importer accepts shared registry aliases (`normal_dist` and ROOT's
    //    `bifurkated_gaussian_dist` with `sigmaL`/`sigmaR`) as well as PortableExact
    //    bifurcated `generic_dist` (with `misc` stripped) with exact fit NLL parity!
    let legacy_hs3 = hep_combine::hs3::export_model_to_hs3_json_with_profile(
        &binned_model,
        "binned_test_legacy",
        hep_combine::hs3::Hs3ExportProfile::LegacyInline,
    )
    .expect("export legacy binned")
    .json;
    let mut aliased_val: Value = serde_json::from_str(&legacy_hs3).expect("parse legacy JSON");
    let mut rewrote_gauss = false;
    let mut rewrote_bifur = false;
    for d in aliased_val["distributions"].as_array_mut().unwrap() {
        let dtype = d["type"].as_str().unwrap_or("");
        if dtype == HS3_DIST_GAUSSIAN {
            d["type"] = json!(HS3_DIST_NORMAL);
            rewrote_gauss = true;
        } else if dtype == HS3_DIST_BIFURCATED_GAUSSIAN {
            d["type"] = json!(HS3_DIST_BIFURKATED_GAUSSIAN);
            let sd = d.as_object_mut().unwrap().remove("sigma_down").unwrap();
            let su = d.as_object_mut().unwrap().remove("sigma_up").unwrap();
            d["sigmaL"] = sd;
            d["sigmaR"] = su;
            rewrote_bifur = true;
        }
    }
    assert!(
        rewrote_gauss,
        "expected gaussian_dist in exported binned HS3"
    );
    assert!(
        rewrote_bifur,
        "expected bifurcated_gaussian_dist in exported legacy binned HS3"
    );

    let mut norm_portable_val = binned_val.clone();
    norm_portable_val.as_object_mut().unwrap().remove("misc");

    let m_canon = import_model_from_hs3_json(&binned_hs3).expect("import canonical binned HS3");
    let m_alias = import_model_from_hs3_json(&aliased_val.to_string())
        .expect("import aliased normal_dist + bifurkated_gaussian_dist binned HS3");
    let m_norm = import_model_from_hs3_json(&norm_portable_val.to_string())
        .expect("import normative PortableExact generic_dist binned HS3");
    let f_canon = fit(&m_canon, &[], None, &hep_combine::quiet).expect("fit canonical");
    let f_alias = fit(&m_alias, &[], None, &hep_combine::quiet).expect("fit aliased");
    let f_norm = fit(&m_norm, &[], None, &hep_combine::quiet).expect("fit normative portable");
    assert_close(
        f_alias.nll,
        f_canon.nll,
        1e-10,
        "aliased constraint NLL parity",
    );
    assert_close(
        f_alias.values[0],
        f_canon.values[0],
        1e-8,
        "aliased constraint MLE parity",
    );
    assert_close(
        f_norm.nll,
        f_canon.nll,
        1e-10,
        "portable generic_dist constraint NLL parity",
    );
}

// ============================================================================
// 5. Structural HS3 v0.2 Export Schema Validation (`TEST-17`)
// ============================================================================

#[test]
fn structural_hs3_v02_export_schema_validation() {
    // Part A: Parametric export structural check
    let toml_src = r#"
[workspace]
name = "hs3_struct_param"

[[observables]]
name = "x"
value = 125.0
min = 100.0
max = 160.0

[[parameters]]
name = "mean"
value = 125.0
min = 115.0
max = 135.0

[[parameters]]
name = "sigma"
value = 2.0
min = 0.5
max = 5.0

[[parameters]]
name = "lam"
value = 0.04
min = 0.001
max = 0.2

[[parameters]]
name = "nsig"
value = 25.0
min = 0.0
max = 200.0

[[parameters]]
name = "nbkg"
value = 100.0
min = 0.0
max = 500.0

[[pdfs]]
name = "sig"
kind = "gaussian"
x = "x"
mean = "mean"
sigma = "sigma"

[[pdfs]]
name = "bkg"
kind = "exponential"
x = "x"
lambda = "lam"
negate = true

[[pdfs]]
name = "model"
kind = "add"
pdfs = ["sig", "bkg"]
coeffs = ["nsig", "nbkg"]

[[datasets]]
name = "data_obs"
observables = ["x"]
rows = [[105.0], [118.0], [124.5], [125.2], [126.1], [134.0], [148.0]]

[[models]]
name = "ModelConfig"
pdf = "model"
observables = ["x"]
pois = ["nsig"]
nuisances = ["nbkg", "lam"]
"#;
    let ws = parse_declarative_toml(toml_src, None).expect("parse toml");
    let param_json_str = export_hs3_json(&ws).expect("export_hs3_json");
    let pdoc: Value = serde_json::from_str(&param_json_str).expect("parse exported param JSON");

    assert_eq!(pdoc["metadata"]["hs3_version"].as_str(), Some("0.2"));
    for key in [
        "metadata",
        "distributions",
        "parameter_points",
        "domains",
        "data",
        "likelihoods",
        "analyses",
    ] {
        assert!(
            pdoc.get(key).is_some(),
            "parametric HS3 missing required top-level '{key}'"
        );
    }
    assert_eq!(pdoc["domains"][0]["type"].as_str(), Some("product_domain"));
    assert_eq!(
        pdoc["parameter_points"][0]["name"].as_str(),
        Some("default_values")
    );
    let model_dist = pdoc["distributions"]
        .as_array()
        .unwrap()
        .iter()
        .find(|d| d["name"].as_str() == Some("model"))
        .expect("model dist");
    assert_eq!(
        model_dist["type"].as_str(),
        Some(HS3_DIST_MIXTURE),
        "AddPdf must emit ROOT/HS3-standard 'mixture_dist'"
    );
    assert_eq!(model_dist["extended"].as_bool(), Some(true));

    // Part B: Binned HistFactory export structural check (including aux observables)
    let card_txt = r#"
imax 1
jmax 1
kmax *
------------
bin          sr
observation  118
------------
bin          sr     sr
process      sig    bkg
process      0      1
rate         22     95
------------
lumi   lnN   1.04   1.04
sym_p  param 0.0    1.0
asym   param 0.0    -0.9/+1.1
mc_gmn gmN 50 -     1.9
"#;
    let card = parse_datacard("struct_binned.txt", card_txt).expect("parse_datacard");
    let model = Model::new(&card, None).expect("Model::new");
    let binned_json_str =
        export_model_to_hs3_json(&model, "hs3_struct_binned").expect("export binned");
    let bdoc: Value = serde_json::from_str(&binned_json_str).expect("parse binned JSON");

    assert_eq!(bdoc["metadata"]["hs3_version"].as_str(), Some("0.2"));
    for key in [
        "metadata",
        "distributions",
        "parameter_points",
        "domains",
        "data",
        "likelihoods",
        "analyses",
    ] {
        assert!(
            bdoc.get(key).is_some(),
            "binned HS3 missing required top-level '{key}'"
        );
    }

    // Collect all declared domain axes and const parameters in default_values.
    let domain_axes: HashSet<&str> = bdoc["domains"][0]["axes"]
        .as_array()
        .unwrap()
        .iter()
        .filter_map(|a| {
            let min = a["min"].as_f64()?;
            let max = a["max"].as_f64()?;
            assert!(min.is_finite() && max.is_finite() && min <= max);
            a["name"].as_str()
        })
        .collect();
    let default_params: HashMap<&str, bool> = bdoc["parameter_points"]
        .as_array()
        .unwrap()
        .iter()
        .find(|pp| pp["name"].as_str() == Some("default_values"))
        .expect("default_values")["parameters"]
        .as_array()
        .unwrap()
        .iter()
        .filter_map(|p| {
            Some((
                p["name"].as_str()?,
                p.get("const").and_then(Value::as_bool).unwrap_or(false),
            ))
        })
        .collect();

    // Every auxiliary observable (x of gaussian_dist / bifurcated_gaussian_dist / poisson_dist)
    // must be declared const=true in default_values and have a domain axis so ROOT imports cleanly!
    let mut saw_hf = false;
    let mut saw_aux = 0usize;
    for d in bdoc["distributions"].as_array().unwrap() {
        let dtype = d["type"].as_str().unwrap_or("");
        if dtype == HS3_DIST_HISTFACTORY {
            saw_hf = true;
        } else if matches!(
            dtype,
            HS3_DIST_GAUSSIAN | HS3_DIST_BIFURCATED_GAUSSIAN | HS3_DIST_POISSON
        ) {
            saw_aux += 1;
            let aux_x = d["x"]
                .as_str()
                .expect("aux dist x must be named observable");
            assert!(
                domain_axes.contains(aux_x),
                "aux observable '{aux_x}' missing from domains[0].axes"
            );
            assert_eq!(
                default_params.get(aux_x).copied(),
                Some(true),
                "aux observable '{aux_x}' must be const=true in default_values"
            );
        }
    }
    assert!(saw_hf, "expected at least one histfactory_dist");
    assert!(
        saw_aux >= 3,
        "expected >=3 auxiliary constraints (gaussian, bifur, poisson), got {saw_aux}"
    );
}

// ============================================================================
// 6. Live ROOT RooJSONFactoryWSTool Round-Trip Test (Graceful CI Skip) (`TEST-17`)
// ============================================================================

fn find_root_python() -> Option<String> {
    let mut candidates: Vec<String> = Vec::new();
    if let Ok(env_py) = std::env::var("ROOT_PYTHON") {
        let trimmed = env_py.trim();
        if !trimmed.is_empty() {
            candidates.push(trimmed.to_string());
        }
    }
    candidates.push("python3".to_string());
    candidates.push("python".to_string());
    candidates.push("/Users/derekgrove/Analysis/KU_SUSY_framework/combine/bin/python3".to_string());
    for py in candidates {
        if py.starts_with('/') && !Path::new(&py).exists() {
            continue;
        }
        let ok = Command::new(&py)
            .args([
                "-c",
                "import ROOT; ROOT.gErrorIgnoreLevel = ROOT.kFatal; assert hasattr(ROOT, 'RooJSONFactoryWSTool')",
            ])
            .output()
            .map(|o| o.status.success())
            .unwrap_or(false);
        if ok {
            return Some(py);
        }
    }
    None
}

#[test]
fn live_root_roojsonfactorywstool_roundtrip_if_available() {
    let Some(py) = find_root_python() else {
        eprintln!(
            "[wave3a_arch_schema] SKIP live ROOT RooJSONFactoryWSTool round-trip: \
             no Python with ROOT.RooJSONFactoryWSTool found on this host"
        );
        return;
    };

    // --- Direction A1: hep-combine parametric HS3 -> live ROOT RooJSONFactoryWSTool ---
    let toml_src = r#"
[workspace]
name = "hc_to_root_param"

[[observables]]
name = "x"
value = 125.0
min = 100.0
max = 160.0

[[parameters]]
name = "mean"
value = 125.0
min = 115.0
max = 135.0

[[parameters]]
name = "sigma"
value = 2.0
min = 0.5
max = 5.0

[[parameters]]
name = "lam"
value = 0.04
min = 0.001
max = 0.2

[[parameters]]
name = "nsig"
value = 20.0
min = 0.0
max = 200.0

[[parameters]]
name = "nbkg"
value = 100.0
min = 0.0
max = 500.0

[[pdfs]]
name = "sig"
kind = "gaussian"
x = "x"
mean = "mean"
sigma = "sigma"

[[pdfs]]
name = "bkg"
kind = "exponential"
x = "x"
lambda = "lam"
negate = true

[[pdfs]]
name = "model"
kind = "add"
pdfs = ["sig", "bkg"]
coeffs = ["nsig", "nbkg"]

[[datasets]]
name = "data_obs"
observables = ["x"]
rows = [[105.0], [112.0], [123.5], [125.1], [126.2], [130.0], [142.0], [151.0]]

[[models]]
name = "ModelConfig"
pdf = "model"
observables = ["x"]
pois = ["nsig"]
nuisances = ["nbkg", "lam"]
"#;
    let ws_a = parse_declarative_toml(toml_src, None).expect("parse toml");
    let hs3_a = export_hs3_json(&ws_a).expect("export_hs3_json");
    let compiled_a =
        compile_workspace(&ws_a, &CompileOptions::default()).expect("compile_workspace");

    let eval_rust_nll =
        |compiled: &hep_combine::workspace::CompiledWorkspace, nsig_v: f64, nbkg_v: f64| -> f64 {
            let mut p = compiled.model.initial.clone();
            p[compiled.model.param_index("nsig").expect("nsig idx")] = nsig_v;
            p[compiled.model.param_index("nbkg").expect("nbkg idx")] = nbkg_v;
            compiled.model.nll(&p)
        };
    let rust_nll_1 = eval_rust_nll(&compiled_a, 20.0, 100.0);
    let rust_nll_2 = eval_rust_nll(&compiled_a, 35.0, 85.0);
    let rust_dnll = rust_nll_2 - rust_nll_1;

    // --- Direction A2: hep-combine binned HistFactory HS3 -> live ROOT RooJSONFactoryWSTool ---
    let card_txt = r#"
imax 1
jmax 1
kmax *
------------
bin          sr
observation  120
------------
bin          sr     sr
process      sig    bkg
process      0      1
rate         20     100
------------
lumi   lnN   1.05   1.05
"#;
    let card = parse_datacard("binned_test.txt", card_txt).expect("parse_datacard");
    let binned_model = Model::new(&card, None).expect("Model::new");
    let hs3_binned =
        export_model_to_hs3_json(&binned_model, "hc_to_root_binned").expect("export binned");

    let py_script = r#"
import json, sys, ROOT
ROOT.gErrorIgnoreLevel = ROOT.kFatal

payload = json.loads(sys.stdin.read())
hs3_param = payload["hs3_param"]
hs3_binned = payload["hs3_binned"]

# A1: Import hep-combine parametric HS3 into ROOT and evaluate NLL at two points
wp = ROOT.RooWorkspace("wp")
tp = ROOT.RooJSONFactoryWSTool(wp)
ok_p = tp.importJSONfromString(hs3_param)
assert ok_p, "ROOT failed to import hep-combine parametric HS3"
pdf_p = wp.pdf("model")
data_p = wp.data("data_obs")
assert pdf_p is not None and data_p is not None, "missing model or data_obs in ROOT"
nll_p = pdf_p.createNLL(data_p, ROOT.RooFit.Extended(True))
wp.var("nsig").setVal(20.0)
wp.var("nbkg").setVal(100.0)
root_nll_1 = float(nll_p.getVal())
wp.var("nsig").setVal(35.0)
wp.var("nbkg").setVal(85.0)
root_nll_2 = float(nll_p.getVal())

# A2: Import hep-combine binned HistFactory HS3 into ROOT
wb = ROOT.RooWorkspace("wb")
tb = ROOT.RooJSONFactoryWSTool(wb)
ok_b = tb.importJSONfromString(hs3_binned)
assert ok_b, "ROOT failed to import hep-combine binned HistFactory HS3"
mc_b = wb.obj("hc_to_root_binned")
assert mc_b is not None and bool(mc_b), "missing binned ModelConfig 'hc_to_root_binned' in ROOT"
pdf_b = wb.pdf("model_sr")
data_b = wb.data("data_sr")
assert pdf_b is not None and data_b is not None, "missing model_sr or data_sr in ROOT"

# B: Build rich RooWorkspace in ROOT, export HS3 JSON, and compute ROOT delta-NLL
wr = ROOT.RooWorkspace("w_from_root")
wr.factory("x[100,160]")
wr.factory("mean[125,115,135]")
wr.factory("sigma[2.0,0.5,5.0]")
wr.factory("sigmaR[3.0,0.5,6.0]")
wr.factory("alpha[1.5,0.2,5.0]")
wr.factory("n[3.0,1.0,10.0]")
wr.factory("alphaR[1.8,0.2,5.0]")
wr.factory("nR[4.0,1.0,10.0]")
wr.factory("lam[-0.04,-0.2,-0.001]")
wr.factory("nsig[20,0,200]")
wr.factory("nbkg[100,0,500]")
wr.factory("c0[1.0,0,10]")
wr.factory("c1[0.5,0,10]")
wr.factory("c2[0.2,0,10]")
wr.factory("p1[-0.01,-1,1]")
wr.factory("m0[160.0]")
wr.factory("arg_c[-20.0,-50,-1]")
wr.factory("arg_p[0.5,0.1,2.0]")
wr.factory("gam_k[2.5,1.0,10.0]")
wr.factory("gam_b[5.0,0.5,20.0]")
wr.factory("gam_mu[95.0,80.0,100.0]")
wr.factory("pois_m[120.0,100.0,150.0]")

wr.factory("Gaussian::g(x,mean,sigma)")
wr.factory("Exponential::e(x,lam)")
wr.factory("SUM::model(nsig*g,nbkg*e)")
wr.factory("BifurGauss::bg(x,mean,sigma,sigmaR)")
wr.factory("CBShape::cb(x,mean,sigma,alpha,n)")
wr.factory("CrystalBall::dcb(x,mean,sigma,sigmaR,alpha,n,alphaR,nR)")
wr.factory("Bernstein::bern(x,{c0,c1,c2})")
wr.factory("Polynomial::poly(x,{p1})")
wr.factory("ArgusBG::argus(x,m0,arg_c,arg_p)")
wr.factory("Landau::lan(x,mean,sigma)")
wr.factory("Gamma::gam(x,gam_k,gam_b,gam_mu)")
wr.factory("Poisson::pois(x,pois_m)")
wr.factory("Uniform::uni(x)")
wr.factory("PROD::prod(g,bg)")

x = wr.var("x")
ds = ROOT.RooDataSet("data_obs", "data_obs", ROOT.RooArgSet(x))
for val in [105.0, 112.0, 123.5, 125.1, 126.2, 130.0, 142.0, 151.0]:
    x.setVal(val)
    ds.add(ROOT.RooArgSet(x))
wr.Import(ds)

nll_r = wr.pdf("model").createNLL(wr.data("data_obs"), ROOT.RooFit.Extended(True))
wr.var("nsig").setVal(20.0)
wr.var("nbkg").setVal(100.0)
root_b_nll_1 = float(nll_r.getVal())
wr.var("nsig").setVal(35.0)
wr.var("nbkg").setVal(85.0)
root_b_nll_2 = float(nll_r.getVal())
# Reset to nominal before export
wr.var("nsig").setVal(20.0)
wr.var("nbkg").setVal(100.0)

tr = ROOT.RooJSONFactoryWSTool(wr)
exported_from_root = tr.exportJSONtoString()

print(json.dumps({
    "root_a_nll_1": root_nll_1,
    "root_a_nll_2": root_nll_2,
    "root_b_nll_1": root_b_nll_1,
    "root_b_nll_2": root_b_nll_2,
    "exported_from_root": exported_from_root,
}))
"#;

    let input_json = json!({
        "hs3_param": hs3_a,
        "hs3_binned": hs3_binned,
    })
    .to_string();

    let mut child = Command::new(&py)
        .args(["-c", py_script])
        .stdin(std::process::Stdio::piped())
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped())
        .spawn()
        .expect("spawn ROOT python");
    {
        use std::io::Write as _;
        let stdin = child.stdin.as_mut().expect("child stdin");
        stdin.write_all(input_json.as_bytes()).expect("write stdin");
    }
    let output = child.wait_with_output().expect("wait ROOT python");
    assert!(
        output.status.success(),
        "live ROOT interop script failed:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );

    // ROOT sometimes prints [#1] INFO lines to stdout before our JSON object; take the last line.
    let stdout = String::from_utf8_lossy(&output.stdout);
    let json_line = stdout
        .lines()
        .rev()
        .find(|l| l.trim_start().starts_with('{'))
        .unwrap_or_else(|| panic!("no JSON line in ROOT output: {stdout}"));
    let res: Value = serde_json::from_str(json_line).expect("parse ROOT output JSON");

    // Verify Direction A1 delta-NLL parity between hep-combine and live ROOT!
    let root_a_dnll = res["root_a_nll_2"].as_f64().unwrap() - res["root_a_nll_1"].as_f64().unwrap();
    assert_close(
        rust_dnll,
        root_a_dnll,
        1e-9,
        "Direction A1 (hep-combine HS3 -> live ROOT) delta-NLL",
    );

    // --- Direction B: Parse live ROOT's exported HS3 JSON in hep-combine ---
    let root_hs3_str = res["exported_from_root"]
        .as_str()
        .expect("exported_from_root string");
    let mut ws_from_root = parse_hs3_json(root_hs3_str, None).expect("parse live ROOT HS3 export");
    validate_workspace(&ws_from_root).expect("validate live ROOT HS3 workspace");

    // Verify all 14 ROOT-exported PDFs decoded with their exact PdfKinds!
    let expected_root_pdfs = [
        ("g", PdfKind::Gaussian),
        ("e", PdfKind::Exponential),
        ("model", PdfKind::AddPdf),
        ("bg", PdfKind::BifurGauss),
        ("cb", PdfKind::CrystalBall),
        ("dcb", PdfKind::DoubleCrystalBall),
        ("bern", PdfKind::Bernstein),
        ("poly", PdfKind::Polynomial),
        ("argus", PdfKind::Argus),
        ("lan", PdfKind::Landau),
        ("gam", PdfKind::Gamma),
        ("pois", PdfKind::Poisson),
        ("uni", PdfKind::Uniform),
        ("prod", PdfKind::ProdPdf),
    ];
    for (pname, want_kind) in expected_root_pdfs {
        let pdef = ws_from_root
            .pdfs
            .get(pname)
            .unwrap_or_else(|| panic!("missing ROOT PDF '{pname}'"));
        assert_eq!(
            PdfKind::of_def(pdef),
            want_kind,
            "ROOT PDF '{pname}' kind mismatch"
        );
    }

    // Attach ModelConfig for `model` and verify hep-combine delta-NLL matches live ROOT to < 1e-9!
    ws_from_root.model_configs.push(RooModelConfigDef {
        name: "ModelConfig".to_string(),
        pdf: Some("model".to_string()),
        observables: vec!["x".to_string()],
        pois: vec!["nsig".to_string()],
        nuisances: vec!["nbkg".to_string(), "lam".to_string()],
        global_observables: vec![],
    });
    let compiled_b = compile_workspace(&ws_from_root, &CompileOptions::default())
        .expect("compile live ROOT HS3 workspace");
    let rust_b_dnll =
        eval_rust_nll(&compiled_b, 35.0, 85.0) - eval_rust_nll(&compiled_b, 20.0, 100.0);
    let root_b_dnll = res["root_b_nll_2"].as_f64().unwrap() - res["root_b_nll_1"].as_f64().unwrap();
    assert_close(
        rust_b_dnll,
        root_b_dnll,
        1e-9,
        "Direction B (live ROOT HS3 -> hep-combine) delta-NLL",
    );
    eprintln!(
        "[wave3a_arch_schema] LIVE ROOT RooJSONFactoryWSTool bidirectional round-trip PASSED \
         (A1 |ΔNLL diff|={:.2e}, B |ΔNLL diff|={:.2e}, 14/14 ROOT PDFs decoded)",
        (rust_dnll - root_a_dnll).abs(),
        (rust_b_dnll - root_b_dnll).abs()
    );
}

// ============================================================================
// 7. Wave 3A Hygiene Audit: Zero .unwrap( / .expect( / unsafe in Non-Test Src
// ============================================================================

#[test]
fn wave3a_hygiene_audit_zero_unwrap_expect_unsafe() {
    let manifest_dir = Path::new(env!("CARGO_MANIFEST_DIR"));
    let owned_src_files = [
        "src/workspace/declarative/mod.rs",
        "src/workspace/declarative/schema.rs",
        "src/workspace/declarative/toml_io.rs",
        "src/workspace/declarative/hs3_io.rs",
        "src/workspace/declarative/validate.rs",
        "src/workspace/declarative/inspect.rs",
        "src/hs3.rs",
    ];
    let forbidden = [".unwrap(", ".expect(", "unsafe ", "unsafe{"];
    let mut violations = Vec::new();
    for rel in owned_src_files {
        let full = manifest_dir.join(rel);
        let text = std::fs::read_to_string(&full)
            .unwrap_or_else(|e| panic!("failed to read {}: {e}", full.display()));
        let non_test = text.split("#[cfg(test)]").next().unwrap_or(&text);
        for (idx, line) in non_test.lines().enumerate() {
            let trimmed = line.trim_start();
            if trimmed.starts_with("//") {
                continue;
            }
            for pat in forbidden {
                if line.contains(pat) {
                    violations.push(format!("{rel}:{}: contains `{pat}`: {}", idx + 1, trimmed));
                }
            }
        }
    }
    assert!(
        violations.is_empty(),
        "Wave 3A hygiene violations found:\n{}",
        violations.join("\n")
    );
}
