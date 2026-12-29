//! Wave 3B Regression & Static Hygiene Tests (`ARCH-04`, `CLI-16`, `ARCH-05`):
//!
//! 1. Typed [`EngineError`] -> [`CombineError`] exact variant-to-variant round-trip across all 12
//!    variants, plus `QuadError` conversion and `tagged_string` classification under adversarial
//!    payload strings.
//! 2. Adversarial filesystem paths (e.g. `toml_cards/nan_singular_unsupported_schema.txt`,
//!    `json_missing/resonance_nan.root`) and adversarial parameter/channel identifiers
//!    (e.g. `nan_schema_unsupported`) across `BinnedModel::from_datacard`,
//!    `WorkspaceModel::from_path`, `api::fit`, `api::asymptotic_limits`, `api::significance`,
//!    and typed engine entry points (`datacard::read_typed`, `shapes::expand_with_files_typed`,
//!    `workspace::read_workspace_typed`, `fit::fit_typed`, `fit::fit_checked_typed`,
//!    `likelihood::asymptotic_limits_generic_typed`, `likelihood::significance_generic_typed`,
//!    and `pdfs::combinators` quadrature errors).
//! 3. `ARCH-05` CI-enforced static hygiene audit across all non-test `.rs` files under `src/`:
//!    - Zero `.unwrap(` and zero `.expect(` across all core/API/engine/Wave-3B/Wave-4/new files
//!      (and frozen non-increasing ceiling on pre-existing unowned legacy files).
//!    - Zero `sanitize_finite` and zero NaN-to-zero result sanitizers across `src/`.
//!    - Audited `.max(0.0).sqrt()` guard ensuring no covariance/variance/error calculation
//!      silently clamps negative/NaN variance to `0.0`.
//!    - Zero `.contains("subinterval limit")` string-matched control flow in `src/pdfs/` (and `src/`).

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};

use hep_combine::api::{
    asymptotic_limits, fit, significance, BinnedModel, FitOptions, LimitsConfig,
    SignificanceConfig, WorkspaceLoadOptions, WorkspaceModel,
};
use hep_combine::datacard;
use hep_combine::error::{CombineError, EngineError};
use hep_combine::fit::{fit as kernel_fit, fit_checked_typed};
use hep_combine::likelihood::{asymptotic_limits_generic_typed, significance_generic_typed};
use hep_combine::pdfs::special::{adaptive_integrate_vec_typed, QuadConfig, QuadError};
use hep_combine::shapes;
use hep_combine::stats::{LimitsOptions, SignificanceOptions};
use hep_combine::workspace;

static SCRATCH_COUNTER: AtomicUsize = AtomicUsize::new(0);

fn scratch_dir(tag: &str) -> PathBuf {
    let n = SCRATCH_COUNTER.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!(
        "hep_combine_wave3b_{tag}_{}_{n}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("create temp scratch directory");
    dir
}

// ============================================================================
// 1. EngineError -> CombineError & QuadError Exact Round-Trip (`ARCH-04`)
// ============================================================================

#[test]
fn engine_error_to_combine_error_round_trip_all_12_variants() {
    // Every variant carries adversarial substrings from OTHER categories to prove conversion is
    // strictly variant-to-variant with ZERO substring matching.
    let cases: Vec<(EngineError, &'static str, &'static str)> = vec![
        (
            EngineError::Io {
                path: Some("/tmp/toml_cards/nan_singular_unsupported_schema.txt".into()),
                message: "No such file or directory (invalid TOML singular Hessian)".into(),
            },
            "io",
            "io",
        ),
        (
            EngineError::Parse {
                path: Some("json_missing/resonance_nan.root".into()),
                line: Some(17),
                message: "failed to open unsupported schema nan singular".into(),
            },
            "parse",
            "datacard",
        ),
        (
            EngineError::ShapeError {
                path: Some("toml_cards/nan_singular_unsupported_schema.root".into()),
                message: "unknown parameter 'nan_schema_unsupported' failed to open".into(),
            },
            "shape",
            "root_data",
        ),
        (
            EngineError::WorkspaceError {
                context: "rooworkspace".into(),
                message: "failed to open toml_cards/nan_singular_unsupported_schema.txt".into(),
            },
            "workspace",
            "root_data",
        ),
        (
            EngineError::Unsupported {
                feature: "exotic_pdf".into(),
                message: "failed to open /tmp/missing.root: singular Hessian invalid TOML".into(),
            },
            "unsupported",
            "unsupported",
        ),
        (
            EngineError::InvalidArgument {
                context: "fit".into(),
                message: "no RooWorkspace keys found in ROOT file; failed to open".into(),
            },
            "invalid_argument",
            "schema",
        ),
        (
            EngineError::NonFinite {
                context: "nll".into(),
                message: "invalid TOML at line 1; failed to open missing.root".into(),
            },
            "non_finite",
            "numerical",
        ),
        (
            EngineError::NonConvergence {
                context: "brentq".into(),
                message: "failed to open toml_cards/card.txt; unsupported feature".into(),
            },
            "non_convergence",
            "numerical",
        ),
        (
            EngineError::SingularHessian {
                context: "hesse".into(),
                message: "unsupported feature in toml; failed to open card.txt".into(),
            },
            "singular_hessian",
            "numerical",
        ),
        (
            EngineError::OutOfDomain {
                context: "limits".into(),
                message: "failed to open shape.root; invalid TOML schema".into(),
            },
            "out_of_domain",
            "numerical",
        ),
        (
            EngineError::SubintervalLimit {
                rtol: 1e-10,
                message: "unknown parameter 'toml'; failed to open shape.root".into(),
            },
            "subinterval_limit",
            "numerical",
        ),
        (
            EngineError::Internal {
                message: "failed to open toml_cards/nan_singular_unsupported.root".into(),
            },
            "internal",
            "other",
        ),
    ];

    assert_eq!(
        cases.len(),
        12,
        "all 12 EngineError variants must be covered"
    );

    for (err, expected_engine_kind, expected_combine_kind) in cases {
        assert_eq!(err.kind(), expected_engine_kind);

        // std::error::Error + Display + From<EngineError> for String
        let err_dyn: &dyn std::error::Error = &err;
        let display_str = err_dyn.to_string();
        assert!(!display_str.is_empty());
        let as_string: String = err.clone().into();
        assert_eq!(as_string, display_str);

        // Direct From<EngineError> for CombineError: exact variant mapping!
        let ce: CombineError = err.clone().into();
        assert_eq!(
            ce.kind(),
            expected_combine_kind,
            "EngineError::{expected_engine_kind} mapped to wrong CombineError: {ce:?}"
        );

        // Preserve structured path on Io!
        if let EngineError::Io {
            path: Some(ref want_path),
            ..
        } = err
        {
            match &ce {
                CombineError::Io {
                    path: Some(got), ..
                } => assert_eq!(got, want_path),
                other => panic!("expected CombineError::Io with path, got {other:?}"),
            }
        }

        // Tagged string retains exact `[<kind>] ` prefix for internal diagnostics.
        let tagged = err.tagged_string();
        assert!(tagged.starts_with(&format!("[{expected_engine_kind}] ")));
    }

    // QuadError -> EngineError -> CombineError round-trip across all 3 QuadError variants:
    let q_bounds = QuadError::InvalidBounds {
        a: f64::NAN,
        b: 1.0,
    };
    let e_bounds: EngineError = q_bounds.into();
    assert!(matches!(e_bounds, EngineError::OutOfDomain { .. }));
    assert_eq!(CombineError::from(e_bounds).kind(), "numerical");

    let q_nonfin = QuadError::NonFiniteIntegrand { x0: 2.0, x1: 2.5 };
    let e_nonfin: EngineError = q_nonfin.into();
    assert!(matches!(e_nonfin, EngineError::NonFinite { .. }));
    assert_eq!(CombineError::from(e_nonfin).kind(), "numerical");

    let q_sub = QuadError::SubintervalLimitExceeded {
        limit: 512,
        rtol: 1e-10,
    };
    let e_sub: EngineError = q_sub.into();
    assert!(
        matches!(e_sub, EngineError::SubintervalLimit { rtol, .. } if (rtol - 1e-10).abs() == 0.0)
    );
    assert_eq!(CombineError::from(e_sub).kind(), "numerical");
}

// ============================================================================
// 2. Adversarial Paths: Binned Datacard & Shapes (`ARCH-04`, `CLI-16`)
// ============================================================================

#[test]
fn adversarial_paths_binned_datacard_and_shapes_return_exact_variants() {
    let root = scratch_dir("binned_adversarial");
    let toml_cards_dir = root.join("toml_cards");
    let json_missing_dir = root.join("json_missing");
    std::fs::create_dir_all(&toml_cards_dir).unwrap();
    std::fs::create_dir_all(&json_missing_dir).unwrap();

    let adv_card_path = toml_cards_dir.join("nan_singular_unsupported_schema.txt");
    let adv_shape_path = json_missing_dir.join("resonance_nan.root");

    // 1. Missing datacard at adversarial path -> CombineError::Io & EngineError::Io
    let err_missing_api = BinnedModel::from_datacard(&adv_card_path, "125")
        .expect_err("missing datacard must return Io");
    assert_eq!(err_missing_api.kind(), "io");
    assert!(matches!(
        &err_missing_api,
        CombineError::Io { path: Some(p), .. } if p.contains("nan_singular_unsupported_schema.txt")
    ));
    let err_missing_typed = datacard::read_typed(adv_card_path.to_str().unwrap())
        .expect_err("read_typed on missing file must return EngineError::Io");
    assert!(matches!(
        err_missing_typed,
        EngineError::Io { path: Some(_), .. }
    ));

    // 2. Syntax-broken datacard at adversarial path -> CombineError::Datacard & EngineError::Parse
    std::fs::write(
        &adv_card_path,
        "imax 1\njmax 1\nkmax 0\nbin sr\nobservation not_a_float\n",
    )
    .unwrap();
    let err_syntax_api = BinnedModel::from_datacard(&adv_card_path, "125")
        .expect_err("syntax error in datacard must return Datacard");
    assert_eq!(
        err_syntax_api.kind(),
        "datacard",
        "adversarial path must NOT misclassify Parse error: {err_syntax_api:?}"
    );
    assert!(matches!(err_syntax_api, CombineError::Datacard(_)));
    let err_syntax_typed = datacard::read_typed(adv_card_path.to_str().unwrap())
        .expect_err("read_typed must return EngineError::Parse");
    assert!(matches!(
        err_syntax_typed,
        EngineError::Parse {
            path: Some(_),
            line: Some(5),
            ..
        }
    ));

    // 3. Unsupported datacard directive (workspace rateParam) at adversarial path -> Unsupported
    let unsupported_card = "\
imax 1
jmax 1
kmax 0
---
bin          sr
observation  20
---
bin          sr   sr
process      sig  bkg
process      0    1
rate         5.0  15.0
---
nan_scale rateParam sr bkg ../json_missing/resonance_nan.root:ws:scale
";
    std::fs::write(&adv_card_path, unsupported_card).unwrap();
    let err_unsup_api = BinnedModel::from_datacard(&adv_card_path, "125")
        .expect_err("workspace rateParam must return Unsupported");
    assert_eq!(err_unsup_api.kind(), "unsupported");
    assert!(matches!(err_unsup_api, CombineError::Unsupported(_)));
    let err_unsup_typed = datacard::read_typed(adv_card_path.to_str().unwrap())
        .expect_err("read_typed must return EngineError::Unsupported");
    assert!(matches!(err_unsup_typed, EngineError::Unsupported { .. }));

    // 4. Valid card referencing MISSING shape file `../json_missing/resonance_nan.root` -> Io
    let shape_card = "\
imax 1
jmax 1
kmax 0
shapes * * ../json_missing/resonance_nan.root $CHANNEL/$PROCESS
---
bin          sr
observation  -1
---
bin          sr   sr
process      sig  bkg
process      0    1
rate         -1   -1
";
    std::fs::write(&adv_card_path, shape_card).unwrap();
    let err_shape_missing_api = BinnedModel::from_datacard(&adv_card_path, "125")
        .expect_err("missing ROOT shape file must return Io");
    assert_eq!(
        err_shape_missing_api.kind(),
        "io",
        "missing shape file under adversarial path must return Io, got {err_shape_missing_api:?}"
    );
    assert!(matches!(
        err_shape_missing_api,
        CombineError::Io { path: Some(_), .. }
    ));
    let parsed_shape_card = datacard::read_typed(adv_card_path.to_str().unwrap()).unwrap();
    let err_shape_missing_typed =
        shapes::expand_with_files_typed(&parsed_shape_card, "125", &hep_combine::quiet)
            .expect_err("expand_with_files_typed must return EngineError::Io");
    assert!(matches!(
        err_shape_missing_typed,
        EngineError::Io { path: Some(_), .. }
    ));

    // 5. Present but CORRUPT shape file `../json_missing/resonance_nan.root` -> RootData / ShapeError
    std::fs::write(
        &adv_shape_path,
        b"NOT_A_ROOT_FILE_CORRUPT_HEADER_BYTES_12345",
    )
    .unwrap();
    let err_shape_corrupt_api = BinnedModel::from_datacard(&adv_card_path, "125")
        .expect_err("corrupt ROOT shape file must return RootData");
    assert_eq!(
        err_shape_corrupt_api.kind(),
        "root_data",
        "corrupt shape file under adversarial path must return RootData, got {err_shape_corrupt_api:?}"
    );
    assert!(matches!(err_shape_corrupt_api, CombineError::RootData(_)));
    let err_shape_corrupt_typed =
        shapes::expand_with_files_typed(&parsed_shape_card, "125", &hep_combine::quiet)
            .expect_err("expand_with_files_typed must return EngineError::ShapeError");
    assert!(matches!(
        err_shape_corrupt_typed,
        EngineError::ShapeError { path: Some(_), .. }
    ));

    // 6. Valid ROOT file copied to adversarial path, referenced with RooWorkspace `:` template -> Unsupported
    let real_shapes = Path::new(env!("CARGO_MANIFEST_DIR")).join("examples/quick_demo/shapes.root");
    std::fs::copy(&real_shapes, &adv_shape_path).unwrap();
    let ws_shape_card = shape_card.replace("$CHANNEL/$PROCESS", "ws:$PROCESS");
    std::fs::write(&adv_card_path, ws_shape_card).unwrap();
    let err_ws_shape_api = BinnedModel::from_datacard(&adv_card_path, "125")
        .expect_err("RooWorkspace colon shape rule must return Unsupported");
    assert_eq!(err_ws_shape_api.kind(), "unsupported");
    assert!(matches!(err_ws_shape_api, CombineError::Unsupported(_)));

    let _ = std::fs::remove_dir_all(&root);
}

// ============================================================================
// 3. Adversarial Paths: Workspace Loading & Compilation (`ARCH-04`, `CLI-16`)
// ============================================================================

#[test]
fn adversarial_paths_workspace_loading_and_compilation_return_exact_variants() {
    let root = scratch_dir("workspace_adversarial");
    let toml_cards_dir = root.join("toml_cards");
    let json_missing_dir = root.join("json_missing");
    std::fs::create_dir_all(&toml_cards_dir).unwrap();
    std::fs::create_dir_all(&json_missing_dir).unwrap();

    // 1. Missing workspace under adversarial path -> Io
    let missing_root = json_missing_dir.join("resonance_nan.root");
    let err_ws_missing = WorkspaceModel::from_path(&missing_root, &WorkspaceLoadOptions::default())
        .expect_err("missing workspace must return Io");
    assert_eq!(err_ws_missing.kind(), "io");
    assert!(matches!(
        err_ws_missing,
        CombineError::Io { path: Some(_), .. }
    ));
    let err_ws_missing_typed = workspace::read_workspace_typed(&missing_root, None)
        .expect_err("read_workspace_typed on missing file must return EngineError::Io");
    assert!(matches!(
        err_ws_missing_typed,
        EngineError::Io { path: Some(_), .. }
    ));

    // 2. Corrupt binary `.root` workspace under `toml_cards/` path -> RootData / WorkspaceError
    let corrupt_root = toml_cards_dir.join("nan_singular_unsupported_schema.root");
    std::fs::write(&corrupt_root, b"CORRUPT_BINARY_ROOT_FILE_PAYLOAD_987654321").unwrap();
    let err_ws_corrupt = WorkspaceModel::from_path(&corrupt_root, &WorkspaceLoadOptions::default())
        .expect_err("corrupt ROOT workspace must return RootData");
    assert_eq!(
        err_ws_corrupt.kind(),
        "root_data",
        "corrupt ROOT workspace under toml_cards/ must NOT be misclassified as Schema/Unsupported: {err_ws_corrupt:?}"
    );
    assert!(matches!(err_ws_corrupt, CombineError::RootData(_)));
    let err_ws_corrupt_typed = workspace::read_workspace_typed(&corrupt_root, None)
        .expect_err("read_workspace_typed on corrupt ROOT must return EngineError::WorkspaceError");
    assert!(matches!(
        err_ws_corrupt_typed,
        EngineError::WorkspaceError { .. }
    ));

    // 3. Malformed TOML workspace under `json_missing/resonance_nan_root.toml` -> Schema / InvalidArgument
    let bad_toml = json_missing_dir.join("resonance_nan_root.toml");
    std::fs::write(&bad_toml, "[workspace\nname = \"broken_toml_syntax").unwrap();
    let err_toml_bad = WorkspaceModel::from_path(&bad_toml, &WorkspaceLoadOptions::default())
        .expect_err("malformed TOML workspace must return Schema");
    assert_eq!(
        err_toml_bad.kind(),
        "schema",
        "malformed TOML under json_missing/ must return Schema, got {err_toml_bad:?}"
    );
    assert!(matches!(err_toml_bad, CombineError::Schema(_)));
    let err_toml_bad_typed = workspace::read_workspace_typed(&bad_toml, None)
        .expect_err("read_workspace_typed on bad TOML must return EngineError::InvalidArgument");
    assert!(matches!(
        err_toml_bad_typed,
        EngineError::InvalidArgument { .. }
    ));

    // 4. Declarative TOML with unsupported PDF kind under adversarial path -> Unsupported
    let unsup_toml = json_missing_dir.join("resonance_nan_schema.toml");
    std::fs::write(
        &unsup_toml,
        r#"
[workspace]
name = "ws_adv"

[[observable]]
name = "x"
min = 100.0
max = 160.0
bins = 10

[[pdf]]
name = "bad_pdf"
kind = "totally_exotic_unknown_pdf_kind"
x = "x"
"#,
    )
    .unwrap();
    let err_toml_unsup = WorkspaceModel::from_path(&unsup_toml, &WorkspaceLoadOptions::default())
        .expect_err("unsupported PDF kind in TOML must return Unsupported");
    assert_eq!(err_toml_unsup.kind(), "unsupported");
    assert!(matches!(err_toml_unsup, CombineError::Unsupported(_)));
    let err_toml_unsup_typed = workspace::read_workspace_typed(&unsup_toml, None).expect_err(
        "read_workspace_typed on unsupported PDF kind must return EngineError::Unsupported",
    );
    assert!(matches!(
        err_toml_unsup_typed,
        EngineError::Unsupported { .. }
    ));

    let _ = std::fs::remove_dir_all(&root);
}

// ============================================================================
// 4. Adversarial Identifiers: fit / limits / significance (`ARCH-04`, `CLI-16`)
// ============================================================================

#[test]
fn adversarial_identifiers_fit_limits_significance_return_exact_variants() {
    let root = scratch_dir("api_adversarial");
    let toml_cards_dir = root.join("toml_cards");
    std::fs::create_dir_all(&toml_cards_dir).unwrap();

    let adv_card_path = toml_cards_dir.join("nan_singular_unsupported_schema.txt");
    let valid_adv_card = "\
imax 1
jmax 1
kmax 1
---
bin          toml_root_missing
observation  24
---
bin          toml_root_missing  toml_root_missing
process      sig                bkg
process      0                  1
rate         6.0                18.0
---
nan_schema_unsupported lnN 1.05 1.10
";
    std::fs::write(&adv_card_path, valid_adv_card).unwrap();

    let bm = BinnedModel::from_datacard(&adv_card_path, "125")
        .expect("valid card with adversarial path & param names loads");

    // 4a. `fit`: unknown parameter with adversarial name -> UnknownName (NOT Numerical/Schema/Unsupported!)
    let err_unk = fit(
        &bm,
        &FitOptions::default().with_fixed("nan_schema_unsupported_missing", 0.0),
    )
    .expect_err("unknown fixed parameter must fail");
    assert_eq!(
        err_unk,
        CombineError::unknown_name("parameter", "nan_schema_unsupported_missing")
    );
    assert_eq!(err_unk.kind(), "unknown_name");

    // Typed `fit` with unknown fixed parameter -> EngineError::InvalidArgument
    let err_fit_typed_unk = kernel_fit(
        bm.inner(),
        &[("nan_schema_unsupported_missing".to_string(), 0.0)],
        None,
        &hep_combine::quiet,
    )
    .expect_err("fit must reject unknown fixed parameter");
    assert!(matches!(
        err_fit_typed_unk,
        EngineError::InvalidArgument { .. }
    ));

    // `fit`: non-finite fixed value -> Schema
    let err_nan_fix = fit(
        &bm,
        &FitOptions::default().with_fixed("nan_schema_unsupported", f64::NAN),
    )
    .expect_err("NaN fixed value must return Schema");
    assert_eq!(err_nan_fix.kind(), "schema");

    // `fit`: inverted POI bounds -> Schema
    let err_bad_bounds = fit(&bm, &FitOptions::default().with_r_min(5.0).with_r_max(1.0))
        .expect_err("inverted POI bounds must return Schema");
    assert_eq!(err_bad_bounds.kind(), "schema");

    // `fit_checked_typed` on collinear singular model with adversarial parameter names -> SingularHessian
    let singular_card = "\
imax 1
jmax 1
kmax 0
---
bin          toml_channel
observation  30
---
bin          toml_channel  toml_channel
process      sig           bkg
process      0             1
rate         5.0           20.0
---
toml_schema_a rateParam toml_channel bkg 1.0 [0.1,10.0]
unsupported_io_b rateParam toml_channel bkg 1.0 [0.1,10.0]
";
    let bm_sing = BinnedModel::from_text("toml_cards/singular.txt", singular_card).unwrap();
    let err_sing = fit_checked_typed(bm_sing.inner(), &[], None, &hep_combine::quiet)
        .expect_err("collinear rateParams must fail fit_checked_typed with SingularHessian");
    assert!(
        matches!(
            err_sing,
            EngineError::SingularHessian { .. } | EngineError::NonConvergence { .. }
        ),
        "expected SingularHessian or NonConvergence, got {err_sing:?}"
    );
    assert_eq!(CombineError::from(err_sing).kind(), "numerical");

    // Non-finite NLL model (NaN observation injected directly into Model):
    // - `fit_checked_typed` rejects non-finite NLL directly as `EngineError::NonFinite`
    // - `api::fit` rejects non-finite NLL directly as `CombineError::Numerical`
    let mut bad_model = bm.inner().clone();
    bad_model.n_obs[0] = f64::NAN;
    let err_nonfin_typed = fit_checked_typed(&bad_model, &[], None, &hep_combine::quiet)
        .expect_err("NaN data must fail fit_checked_typed with NonFinite");
    assert!(
        matches!(err_nonfin_typed, EngineError::NonFinite { .. }),
        "expected EngineError::NonFinite, got {err_nonfin_typed:?}"
    );
    let bad_bm = BinnedModel::from_parts(
        bm.card().clone(),
        bad_model,
        Some("toml_cards/nan_singular_unsupported_schema.txt".into()),
        None,
        "125",
    );
    let err_nonfin_api = fit(&bad_bm, &FitOptions::default())
        .expect_err("api::fit on NaN-data model must return Numerical");
    assert_eq!(err_nonfin_api.kind(), "numerical");

    // 4b. `asymptotic_limits`: valid run succeeds; invalid CL -> Schema; unbracketable range -> Numerical
    let lim_ok = asymptotic_limits(&bm, &LimitsConfig::default())
        .expect("asymptotic_limits succeeds on adversarial-named card");
    assert!(lim_ok.observed.is_some_and(|v| v.is_finite() && v > 0.0));
    assert!(lim_ok
        .expected
        .median
        .is_some_and(|v| v.is_finite() && v > 0.0));

    let err_bad_cl_api = asymptotic_limits(&bm, &LimitsConfig::default().with_cl(1.25))
        .expect_err("CL > 1 must return Schema");
    assert_eq!(err_bad_cl_api.kind(), "schema");

    let bad_cl_opts = LimitsOptions::default().with_cl(1.25);
    let err_bad_cl_typed =
        asymptotic_limits_generic_typed(bm.inner(), &bad_cl_opts, &hep_combine::quiet)
            .expect_err("asymptotic_limits_generic_typed must return InvalidArgument on bad CL");
    assert!(matches!(
        err_bad_cl_typed,
        EngineError::InvalidArgument { .. }
    ));

    // Zero-signal model under adversarial path/param names has no exclusion sensitivity -> OutOfDomain -> Numerical
    let zero_sig_card = valid_adv_card.replace("rate         6.0", "rate         0.0");
    let zero_sig_path = toml_cards_dir.join("nan_singular_zero_sig.txt");
    std::fs::write(&zero_sig_path, &zero_sig_card).unwrap();
    let zero_sig_bm = BinnedModel::from_datacard(&zero_sig_path, "125").unwrap();
    let obs_only_opts = LimitsOptions::default().with_observed_only(true);
    let err_unbracketed_typed =
        asymptotic_limits_generic_typed(zero_sig_bm.inner(), &obs_only_opts, &hep_combine::quiet)
            .expect_err("zero-signal model must fail observed limit with OutOfDomain");
    assert!(
        matches!(
            err_unbracketed_typed,
            EngineError::OutOfDomain { .. } | EngineError::NonConvergence { .. }
        ),
        "expected OutOfDomain or NonConvergence, got {err_unbracketed_typed:?}"
    );
    assert_eq!(
        CombineError::from(err_unbracketed_typed).kind(),
        "numerical"
    );

    let err_unbracketed_api = asymptotic_limits(
        &zero_sig_bm,
        &LimitsConfig::default().with_observed_only(true),
    )
    .expect_err("api::asymptotic_limits must propagate OutOfDomain as Numerical");
    assert_eq!(err_unbracketed_api.kind(), "numerical");

    // 4c. `significance`: valid run succeeds; non-finite expect_signal -> Schema; null_signal outside bounds -> OutOfDomain -> Numerical
    let sig_ok = significance(&bm, &SignificanceConfig::default())
        .expect("significance succeeds on adversarial-named card");
    assert!(sig_ok.significance.is_finite() && sig_ok.significance >= 0.0);

    let err_sig_nan = significance(
        &bm,
        &SignificanceConfig::default().with_expect_signal(f64::INFINITY),
    )
    .expect_err("infinite expect_signal must return Schema");
    assert_eq!(err_sig_nan.kind(), "schema");

    let mut bounded_sig_model = bm.inner().clone();
    let poi_idx = bounded_sig_model.primary_poi();
    bounded_sig_model.bounds[poi_idx] = (0.0, 20.0);
    let out_of_domain_sig_opts = SignificanceOptions::default().with_signal_for_significance(100.0);
    let err_sig_ood_typed = significance_generic_typed(
        &bounded_sig_model,
        &out_of_domain_sig_opts,
        &hep_combine::quiet,
    )
    .expect_err("null_signal above finite POI upper bound must return OutOfDomain");
    assert!(
        matches!(err_sig_ood_typed, EngineError::OutOfDomain { .. }),
        "expected EngineError::OutOfDomain, got {err_sig_ood_typed:?}"
    );
    let bounded_sig_bm = BinnedModel::from_parts(
        bm.card().clone(),
        bounded_sig_model,
        Some("toml_cards/nan_singular_unsupported_schema.txt".into()),
        None,
        "125",
    );
    let err_sig_ood_api = significance(
        &bounded_sig_bm,
        &SignificanceConfig::default().with_null_signal(100.0),
    )
    .expect_err("api::significance with null_signal > r_max must return Numerical");
    assert_eq!(err_sig_ood_api.kind(), "numerical");

    let _ = std::fs::remove_dir_all(&root);
}

// ============================================================================
// 5. PDF-16 Typed Quadrature Subinterval Limit Propagation (`ARCH-04`)
// ============================================================================

#[test]
fn pdf16_quadrature_subinterval_limit_propagates_as_typed_engine_error() {
    // High-frequency oscillatory integrand that exhausts the 8192-subinterval budget at rtol=1e-12.
    let cfg = QuadConfig {
        rtol: 1e-12,
        atol: 0.0,
        max_depth: 20,
    };
    let res = adaptive_integrate_vec_typed(0.0, 1.0, 1, cfg, &[], |x, out| {
        out[0] = (500_000.0 * x).cos();
        (500_000.0 * x).sin() + 2.0
    });
    let quad_err = res.expect_err("oscillatory integrand must hit subinterval limit");
    assert!(
        matches!(
            quad_err,
            QuadError::SubintervalLimitExceeded { limit: 8192, .. }
        ),
        "expected QuadError::SubintervalLimitExceeded, got {quad_err:?}"
    );

    let engine_err: EngineError = quad_err.into();
    assert!(
        matches!(engine_err, EngineError::SubintervalLimit { rtol, .. } if (rtol - 1e-12).abs() < 1e-18),
        "expected EngineError::SubintervalLimit, got {engine_err:?}"
    );
    assert_eq!(engine_err.kind(), "subinterval_limit");
    assert_eq!(CombineError::from(engine_err).kind(), "numerical");
}

// ============================================================================
// 6. ARCH-05 Static Hygiene Audit (CI-Enforced Across ALL of `src/`)
// ============================================================================

/// Strip line comments (`//`), nested block comments (`/* ... */`), normal/byte/C/raw string
/// literals, char literals, and `#[cfg(test)]` items from Rust source so hygiene checks scan
/// ONLY live non-test production code.
fn strip_non_test_rust_code(src: &str) -> String {
    let bytes = src.as_bytes();
    let n = bytes.len();
    let mut stripped = String::with_capacity(n);
    let mut i = 0;

    while i < n {
        let b = bytes[i];
        // Line comment `// ...`
        if b == b'/' && i + 1 < n && bytes[i + 1] == b'/' {
            i += 2;
            while i < n && bytes[i] != b'\n' {
                i += 1;
            }
            continue;
        }
        // Nested block comment `/* ... */`
        if b == b'/' && i + 1 < n && bytes[i + 1] == b'*' {
            let mut depth = 1usize;
            i += 2;
            while i < n && depth > 0 {
                if bytes[i] == b'/' && i + 1 < n && bytes[i + 1] == b'*' {
                    depth += 1;
                    i += 2;
                } else if bytes[i] == b'*' && i + 1 < n && bytes[i + 1] == b'/' {
                    depth -= 1;
                    i += 2;
                } else {
                    if bytes[i] == b'\n' {
                        stripped.push('\n');
                    }
                    i += 1;
                }
            }
            stripped.push(' ');
            continue;
        }
        // Raw string literal: `r#"..."#`, `br#"..."#`, `cr#"..."#`
        if b == b'r' || ((b == b'b' || b == b'c') && i + 1 < n && bytes[i + 1] == b'r') {
            let r_pos = if b == b'r' { i } else { i + 1 };
            let mut j = r_pos + 1;
            let mut hashes = 0usize;
            while j < n && bytes[j] == b'#' {
                hashes += 1;
                j += 1;
            }
            if j < n && bytes[j] == b'"' {
                j += 1;
                let mut found = false;
                while j < n {
                    if bytes[j] == b'\n' {
                        stripped.push('\n');
                        j += 1;
                    } else if bytes[j] == b'"' {
                        let mut k = 0;
                        while k < hashes && j + 1 + k < n && bytes[j + 1 + k] == b'#' {
                            k += 1;
                        }
                        if k == hashes {
                            j += 1 + hashes;
                            found = true;
                            break;
                        }
                        j += 1;
                    } else {
                        j += 1;
                    }
                }
                stripped.push_str("\"\"");
                i = if found { j } else { n };
                continue;
            }
        }
        // Normal / byte / C string literal
        if b == b'"' || ((b == b'b' || b == b'c') && i + 1 < n && bytes[i + 1] == b'"') {
            i = if b == b'"' { i + 1 } else { i + 2 };
            while i < n {
                if bytes[i] == b'\\' && i + 1 < n {
                    if bytes[i + 1] == b'\n' {
                        stripped.push('\n');
                    }
                    i += 2;
                } else if bytes[i] == b'"' {
                    i += 1;
                    break;
                } else {
                    if bytes[i] == b'\n' {
                        stripped.push('\n');
                    }
                    i += 1;
                }
            }
            stripped.push_str("\"\"");
            continue;
        }
        // Character literal (distinct from Rust lifetimes `'a` / `'static`)
        if b == b'\'' {
            if let Some(end) = match_char_literal(bytes, i) {
                stripped.push_str("' '");
                i = end;
                continue;
            }
        }
        // Preserve UTF-8 character safely
        let ch = src[i..].chars().next().unwrap();
        stripped.push(ch);
        i += ch.len_utf8();
    }

    // Second pass: remove `#[cfg(test)]` items cleanly by brace/semicolon matching.
    remove_cfg_test_items(&stripped)
}

fn match_char_literal(bytes: &[u8], start: usize) -> Option<usize> {
    let n = bytes.len();
    if start + 2 >= n || bytes[start] != b'\'' {
        return None;
    }
    if bytes[start + 1] == b'\\' {
        let mut j = start + 2;
        if j >= n {
            return None;
        }
        if bytes[j] == b'u' && j + 1 < n && bytes[j + 1] == b'{' {
            j += 2;
            while j < n && bytes[j] != b'}' {
                j += 1;
            }
            if j + 1 < n && bytes[j] == b'}' && bytes[j + 1] == b'\'' {
                return Some(j + 2);
            }
            return None;
        } else if bytes[j] == b'x' && j + 3 < n && bytes[j + 3] == b'\'' {
            return Some(j + 4);
        } else if j + 1 < n && bytes[j + 1] == b'\'' {
            return Some(j + 2);
        }
        None
    } else {
        // Single non-quote, non-backslash UTF-8 char followed by `'`
        let s = std::str::from_utf8(&bytes[start + 1..]).ok()?;
        let ch = s.chars().next()?;
        if ch == '\'' || ch == '\\' || ch == '\n' {
            return None;
        }
        let after = start + 1 + ch.len_utf8();
        if after < n && bytes[after] == b'\'' {
            Some(after + 1)
        } else {
            None
        }
    }
}

fn match_cfg_test_attr(s: &str, start: usize) -> Option<usize> {
    let rest = s.get(start..)?;
    if !rest.starts_with('#') {
        return None;
    }
    let mut idx = 1;
    let bytes = rest.as_bytes();
    while idx < bytes.len() && bytes[idx].is_ascii_whitespace() {
        idx += 1;
    }
    if idx >= bytes.len() || bytes[idx] != b'[' {
        return None;
    }
    idx += 1;
    let close = rest[idx..].find(']')?;
    let inner: String = rest[idx..idx + close]
        .chars()
        .filter(|c| !c.is_ascii_whitespace())
        .collect();
    if inner == "cfg(test)" {
        Some(start + idx + close + 1)
    } else {
        None
    }
}

fn remove_cfg_test_items(src: &str) -> String {
    let bytes = src.as_bytes();
    let n = bytes.len();
    let mut out = String::with_capacity(n);
    let mut i = 0;

    while i < n {
        if bytes[i] == b'#' {
            if let Some(mut j) = match_cfg_test_attr(src, i) {
                let mut depth = 0usize;
                let mut seen_brace = false;
                while j < n {
                    let b = bytes[j];
                    if b == b'\n' {
                        out.push('\n');
                    } else if b == b'{' {
                        depth += 1;
                        seen_brace = true;
                    } else if b == b'}' {
                        depth = depth.saturating_sub(1);
                        if seen_brace && depth == 0 {
                            j += 1;
                            break;
                        }
                    } else if b == b';' && !seen_brace {
                        j += 1;
                        break;
                    }
                    j += 1;
                }
                i = j;
                continue;
            }
        }
        let ch = src[i..].chars().next().unwrap();
        out.push(ch);
        i += ch.len_utf8();
    }
    out
}

fn collect_rs_files(dir: &Path, out: &mut Vec<PathBuf>) {
    let mut entries: Vec<PathBuf> = std::fs::read_dir(dir)
        .unwrap_or_else(|e| panic!("failed to read {}: {e}", dir.display()))
        .map(|entry| entry.expect("dir entry").path())
        .collect();
    entries.sort();
    for path in entries {
        if path.is_dir() {
            collect_rs_files(&path, out);
        } else if path.extension().and_then(|s| s.to_str()) == Some("rs") {
            out.push(path);
        }
    }
}

fn count_unwrap_expect(code: &str) -> usize {
    let bytes = code.as_bytes();
    let n = bytes.len();
    let mut count = 0;
    let mut i = 0;
    while i < n {
        if bytes[i] == b'.' {
            let rest = &code[i + 1..];
            let matched = if let Some(after) = rest.strip_prefix("unwrap") {
                Some(after)
            } else {
                rest.strip_prefix("expect")
            };
            if let Some(after) = matched {
                let trimmed = after.trim_start();
                if trimmed.starts_with('(') {
                    count += 1;
                }
            }
        }
        i += 1;
    }
    count
}

/// Detect single-expression NaN-to-zero result sanitizers of the form:
/// - `if <x>.is_finite() { <x> } else { 0.0 }`
/// - `if !<x>.is_finite() { 0.0 } else { <x> }`
/// - `<x>.is_finite().then_some(<x>).unwrap_or(0.0)`
fn find_nan_to_zero_sanitizers(code: &str) -> Vec<String> {
    let mut hits = Vec::new();
    let compact: String = code.chars().filter(|c| !c.is_ascii_whitespace()).collect();

    // Pattern 1: `.is_finite().then_some(...).unwrap_or(0.0)`
    let mut pos = 0;
    while let Some(rel) = compact[pos..].find(".is_finite().then_some(") {
        let start = pos + rel;
        let after = &compact[start + ".is_finite().then_some(".len()..];
        if let Some(close) = after.find(')') {
            let tail = &after[close + 1..];
            if tail.starts_with(".unwrap_or(0.0") || tail.starts_with(".unwrap_or(0_f64)") {
                hits.push(compact[start..(start + 60).min(compact.len())].to_string());
            }
        }
        pos = start + 1;
    }

    // Pattern 2: `if <expr>.is_finite(){<expr>}else{0.0}` (identity NaN->0.0 clamp)
    let mut pos = 0;
    while let Some(rel) = compact[pos..].find(".is_finite(){") {
        let start = pos + rel;
        // Walk backwards to the `if` condition expression
        let before = &compact[..start];
        if let Some(if_pos) = before.rfind("if") {
            let cond_var = &before[if_pos + 2..];
            let body_start = start + ".is_finite(){".len();
            if let Some(body_end_rel) = compact[body_start..].find('}') {
                let body = &compact[body_start..body_start + body_end_rel];
                let after_body = &compact[body_start + body_end_rel + 1..];
                let is_else_zero =
                    after_body.starts_with("else{0.0}") || after_body.starts_with("else{0.0_f64}");
                if is_else_zero && !cond_var.is_empty() && body == cond_var {
                    hits.push(format!(
                        "if {cond_var}.is_finite() {{ {body} }} else {{ 0.0 }}"
                    ));
                }
            }
        }
        pos = start + 1;
    }

    // Pattern 3: `if !<expr>.is_finite(){0.0}else{<expr>}`
    let mut pos = 0;
    while let Some(rel) = compact[pos..].find(".is_finite(){0.0") {
        let start = pos + rel;
        let before = &compact[..start];
        if let Some(if_pos) = before.rfind("if!") {
            let cond_var = &before[if_pos + 3..];
            if !cond_var.is_empty() && !cond_var.contains(';') && !cond_var.contains('{') {
                hits.push(format!("if !{cond_var}.is_finite() {{ 0.0 }} ..."));
            }
        }
        pos = start + 1;
    }

    hits
}

fn count_max_zero_sqrt(code: &str) -> usize {
    // Matches `.max(0.0).sqrt()`, `.max(0.0_f64).sqrt()`, `.max(0).sqrt()` across optional whitespace/newlines.
    let mut count = 0;
    let mut pos = 0;
    while let Some(rel) = code[pos..].find(".max") {
        let start = pos + rel + 4;
        let rest = code[start..].trim_start();
        if let Some(after_lparen) = rest.strip_prefix('(') {
            let arg = after_lparen.trim_start();
            let after_zero = arg
                .strip_prefix("0.0_f64")
                .or_else(|| arg.strip_prefix("0.0"))
                .or_else(|| arg.strip_prefix("0_f64"))
                .or_else(|| arg.strip_prefix('0'));
            if let Some(after_z) = after_zero {
                let after_z = after_z.trim_start();
                if let Some(after_rparen) = after_z.strip_prefix(')') {
                    let after_rparen = after_rparen.trim_start();
                    if let Some(after_sqrt) = after_rparen.strip_prefix(".sqrt") {
                        if after_sqrt.trim_start().starts_with('(') {
                            count += 1;
                        }
                    }
                }
            }
        }
        pos = start;
    }
    count
}

#[test]
fn arch05_static_hygiene_audit_enforced_across_src() {
    let manifest_dir = Path::new(env!("CARGO_MANIFEST_DIR"));
    let src_dir = manifest_dir.join("src");
    let mut rs_files = Vec::new();
    collect_rs_files(&src_dir, &mut rs_files);
    assert!(
        rs_files.len() >= 50,
        "expected full src/ tree scan, only found {} files",
        rs_files.len()
    );

    // Pre-existing legacy files outside Wave 3B file ownership carrying frozen non-increasing
    // `.unwrap(` / `.expect(` ceilings. EVERY other file under `src/` (including ALL Wave 3B
    // owned files, all Wave 4 files, all core engine modules, and any newly added file) is
    // strictly enforced at ZERO!
    let legacy_unwrap_ceilings: BTreeMap<&'static str, usize> = BTreeMap::from([
        ("src/cards/combine_cards.rs", 1),
        ("src/cards/nuisance_edit.rs", 4),
        ("src/formula.rs", 3),
        ("src/main.rs", 13),
        ("src/physics_model/declarative.rs", 1),
        ("src/plots/canvas.rs", 1),
        ("src/plots/scan.rs", 1),
        ("src/pyfmt.rs", 2),
        ("src/transfer.rs", 1),
        ("src/validate/hists.rs", 1),
        ("src/validate/official.rs", 7),
        ("src/validate/output.rs", 3),
        ("src/validate/structure.rs", 2),
        ("src/workspace/compile.rs", 1),
    ]);

    // Explicitly audited `.max(0.0).sqrt()` allowlist with exact mathematical justifications.
    // EVERY covariance/variance/error file outside this list (`fit.rs`, `diagnostics.rs`,
    // `parametric.rs`, `api.rs`, `datacard.rs`, `shapes.rs`, `error.rs`, `workspace/*`,
    // `impacts.rs`, `robust_hesse.rs`, `postfit_shapes.rs`, `toys/hybrid_new.rs`, and any new
    // file) is strictly enforced at ZERO!
    let audited_max_zero_sqrt: BTreeMap<&'static str, (usize, &'static str)> = BTreeMap::from([
        (
            "src/bayesian.rs",
            (3, "posterior second moment E[X^2]-E[X]^2 and sample variance (non-negative up to round-off)"),
        ),
        (
            "src/combine_cli/mod.rs",
            (1, "KKT diagonal curvature tolerance scale sqrt(max(h_kk, 0))"),
        ),
        (
            "src/combine_cli/multidim.rs",
            (3, "asymptotic significance sqrt(max(2*delta_nll, 0))"),
        ),
        (
            "src/discrete.rs",
            (1, "toy sample variance sum of squares >= 0"),
        ),
        (
            "src/exotic_pdfs.rs",
            (1, "pre-existing unowned legacy covariance diag (frozen ceiling; do not increase)"),
        ),
        (
            "src/global_impacts.rs",
            (8, "pre-existing unowned legacy variance decomposition (frozen ceiling; do not increase)"),
        ),
        (
            "src/gof_extra.rs",
            (1, "binomial p*(1-p)/n variance >= 0"),
        ),
        (
            "src/hs3.rs",
            (1, "gmN Poisson count sqrt(n_gmn)"),
        ),
        (
            "src/krylov.rs",
            (8, "7 PCG M-norm/Steihaug discriminants >= 0 + 1 converged non-neg-curvature POI step"),
        ),
        (
            "src/likelihood.rs",
            (1, "norm_sf(qmu.max(0.0).sqrt()) immediately after explicit finiteness & qmu < -1e-12 NaN guard"),
        ),
        (
            "src/model.rs",
            (1, "diagnostic warning display sqrt(nu_b[j])"),
        ),
        (
            "src/multidim.rs",
            (2, "square-dist monotone scan grid warp on [0, 1]"),
        ),
        (
            "src/pdfs/combinators.rs",
            (1, "convex combination of squares fa^2*(1-u) + fb^2*u >= 0 in spline CDF"),
        ),
        (
            "src/pdfs/mod.rs",
            (1, "sum of squared uncertainties sum2 >= 0"),
        ),
        (
            "src/plots/parametric.rs",
            (1, "histogram bin sumw2 plot error bar >= 0"),
        ),
        (
            "src/simplified.rs",
            (1, "PSD eigenvalue projection max(lambda_i, 0).sqrt()"),
        ),
        (
            "src/snapshot.rs",
            (6, "quadrature subtraction total^2 - stat^2 paired with explicit clamped warning flag"),
        ),
        (
            "src/toys/feldman_cousins.rs",
            (1, "paired toy difference sample variance >= 0"),
        ),
        (
            "src/toys/lee.rs",
            (3, "q0 >= 0 significance and Poisson/sample variance >= 0"),
        ),
        (
            "src/unfolding.rs",
            (1, "pre-existing unowned sandwich covariance diag after explicit finiteness guard"),
        ),
        (
            "src/zscore.rs",
            (1, "binomial p*(1-p)/n variance >= 0"),
        ),
    ]);

    let zero_unwrap_required = [
        "src/error.rs",
        "src/api.rs",
        "src/datacard.rs",
        "src/shapes.rs",
        "src/fit.rs",
        "src/likelihood.rs",
        "src/pdfs/combinators.rs",
        "src/workspace/mod.rs",
        "src/diagnostics.rs",
        "src/parametric.rs",
        "src/discrete.rs",
        "src/model.rs",
        "src/toys/hybrid_new.rs",
        "bindings/python/src/lib.rs",
    ];

    let mut unwrap_violations = Vec::new();
    let mut sqrt_violations = Vec::new();
    let mut sanitize_violations = Vec::new();
    let mut subinterval_violations = Vec::new();
    let mut nan_to_zero_violations = Vec::new();

    for path in &rs_files {
        let rel = path
            .strip_prefix(manifest_dir)
            .expect("relative to manifest")
            .to_string_lossy()
            .replace('\\', "/");
        let raw =
            std::fs::read_to_string(path).unwrap_or_else(|e| panic!("failed to read {rel}: {e}"));
        let code = strip_non_test_rust_code(&raw);

        // 1. `.unwrap(` / `.expect(` guard
        let u_count = count_unwrap_expect(&code);
        let u_limit = legacy_unwrap_ceilings
            .get(rel.as_str())
            .copied()
            .unwrap_or(0);
        if u_count > u_limit {
            unwrap_violations.push(format!("{rel}: found {u_count} > allowed {u_limit}"));
        }

        // 2. `sanitize_finite` completely banned across all of `src/`
        if code.contains("sanitize_finite") {
            sanitize_violations.push(rel.clone());
        }

        // 3. NaN-to-zero result sanitizers banned in API and core engine modules
        if rel == "src/api.rs"
            || rel == "src/fit.rs"
            || rel == "src/likelihood.rs"
            || rel == "src/diagnostics.rs"
            || rel == "src/parametric.rs"
            || rel == "src/discrete.rs"
            || rel == "src/profile_scan.rs"
            || rel.starts_with("src/api/")
            || rel.starts_with("src/fit/")
            || rel.starts_with("src/likelihood/")
            || rel.starts_with("src/diagnostics/")
            || rel.starts_with("src/parametric/")
            || rel.starts_with("src/discrete/")
            || rel.starts_with("src/toys/")
        {
            for hit in find_nan_to_zero_sanitizers(&code) {
                nan_to_zero_violations.push(format!("{rel}: {hit}"));
            }
        }

        // 4. `.max(0.0).sqrt()` audit guard
        let sq_count = count_max_zero_sqrt(&code);
        let (sq_limit, _reason) = audited_max_zero_sqrt
            .get(rel.as_str())
            .copied()
            .unwrap_or((0, "unlisted file must have 0 .max(0.0).sqrt()"));
        if sq_count > sq_limit {
            sqrt_violations.push(format!("{rel}: found {sq_count} > audited {sq_limit}"));
        }

        // 5. `.contains("subinterval limit")` string-matched control flow banned in `src/pdfs/` (and `src/`)
        let raw_lower = raw.to_ascii_lowercase();
        if raw_lower.contains(".contains(\"subinterval limit\")")
            || raw_lower.contains(".contains(\"subinterval")
        {
            subinterval_violations.push(rel);
        }
    }

    // Explicitly check `bindings/python/src/lib.rs` and all required-zero files.
    for rel in zero_unwrap_required {
        let p = manifest_dir.join(rel);
        let raw =
            std::fs::read_to_string(&p).unwrap_or_else(|e| panic!("failed to read {rel}: {e}"));
        let code = strip_non_test_rust_code(&raw);
        let u_count = count_unwrap_expect(&code);
        assert_eq!(
            u_count, 0,
            "ARCH-05: {rel} must have ZERO .unwrap( / .expect( in non-test code, found {u_count}"
        );
    }

    assert!(
        unwrap_violations.is_empty(),
        "ARCH-05: non-test .unwrap( / .expect( violations:\n{}",
        unwrap_violations.join("\n")
    );
    assert!(
        sanitize_violations.is_empty(),
        "ARCH-05: banned `sanitize_finite` found in: {:?}",
        sanitize_violations
    );
    assert!(
        nan_to_zero_violations.is_empty(),
        "ARCH-05: NaN-to-zero sanitizer found:\n{}",
        nan_to_zero_violations.join("\n")
    );
    assert!(
        sqrt_violations.is_empty(),
        "ARCH-05: unaudited `.max(0.0).sqrt()` violations:\n{}",
        sqrt_violations.join("\n")
    );
    assert!(
        subinterval_violations.is_empty(),
        "PDF-16 / ARCH-05: string-matched `.contains(\"subinterval...\")` found in: {:?}",
        subinterval_violations
    );
}
