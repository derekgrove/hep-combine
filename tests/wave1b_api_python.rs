//! Wave 1B Regression Tests (`api-python`):
//! - `CLI-06` & `ARCH-05`: Zero `NaN`/`Inf -> 0.0` fabrication in `hep_combine::api`
//! - `CLI-07`: `RooMultiPdf` discrete profiling preserved in `api::fit` (with `r_min`/`r_max`)
//!   and `api::profile_scan`
//! - `CLI-08`: `BinnedModel::prune` preserves shape templates, `autoMCStats` MC errors,
//!   shape file digests, and updates `source_sha256`
//! - `CLI-15`: `RunProvenance::shape_files` hashes every opened ROOT shape file
//! - `CLI-16`: `CombineError::classify` does not misclassify adversarial paths or identifiers
//! - `CLI-19`: `#[non_exhaustive]` + `#[serde(default)]` + ergonomic builders on `api.rs` configs
//! - `CLI-20`: Python bindings route through `api.rs` with zero `.unwrap(`/`.expect(` and honor
//!   `apply_snapshot` / workspace SHA-256
//! - `CLI-21`: Pure-Python reference renamed to `hep-combine-ref` / `hep_combine_ref` without
//!   shadowing console script

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};

use hep_combine::api::{
    asymptotic_limits, diagnostics, envelope_scan, fit, hybrid_limits, load_binned, load_workspace,
    profile_scan, ApiEnvelopeStrategy, BinnedModel, DiagnosticsConfig, EnvelopeConfig, FitOptions,
    GofConfig, HybridConfig, ImpactsConfig, LimitsConfig, ScanConfig, SignificanceConfig,
    WorkspaceLoadOptions, WorkspaceModel,
};
use hep_combine::cards::tools::PruneOptions;
use hep_combine::discrete::{fit_discrete, DiscreteModel, EnvelopeStrategy};
use hep_combine::error::CombineError;
use hep_combine::parametric::fit_parametric;
use hep_combine::provenance::{sha256_file, RunProvenance};

static COUNTER: AtomicUsize = AtomicUsize::new(0);

fn scratch_dir(tag: &str) -> PathBuf {
    let n = COUNTER.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!(
        "hep_combine_wave1b_{tag}_{}_{n}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("create temp dir");
    dir
}

/// Declarative RooMultiPdf workspace where candidate 0 (steep fixed-shape exponential with
/// narrow wrong slope bounds) fits the data VERY POORLY while candidate 1 (exponential with
/// matching negative slope) fits accurately. Any code path that drops discrete profiling stays
/// stuck on candidate 0 with a dramatically worse NLL!
const MULTIPDF_SWITCH_TOML: &str = r#"
[workspace]
name = "multipdf_switch_ws"

[[observable]]
name = "mgg"
min = 100.0
max = 160.0
bins = 12

[[parameter]]
name = "r"
initial = 1.0
bounds = [-5.0, 10.0]
poi = true

[[parameter]]
name = "mu_h"
initial = 125.0
bounds = [120.0, 130.0]
const = true

[[parameter]]
name = "sigma_h"
initial = 2.0
bounds = [0.5, 5.0]
const = true

[[parameter]]
name = "nsig_unit"
initial = 20.0
bounds = [0.0, 1000.0]
const = true

[[parameter]]
name = "nbkg"
initial = 400.0
bounds = [10.0, 5000.0]

[[parameter]]
name = "lam_bad"
initial = -0.15
bounds = [-0.25, -0.10]

[[parameter]]
name = "lam_good"
initial = -0.025
bounds = [-0.08, -0.002]

[[formula]]
name = "nsig"
expr = "r * nsig_unit"

[[category]]
name = "pdf_index"
states = ["bad_steep", "good_exp"]
index = 0

[[pdf]]
name = "sig_gaus"
kind = "gaussian"
x = "mgg"
mean = "mu_h"
sigma = "sigma_h"

[[pdf]]
name = "bkg_bad"
kind = "exponential"
x = "mgg"
lambda = "lam_bad"

[[pdf]]
name = "bkg_good"
kind = "exponential"
x = "mgg"
lambda = "lam_good"

[[pdf]]
name = "bkg_multipdf"
kind = "multi_pdf"
cat = "pdf_index"
pdfs = ["bkg_bad", "bkg_good"]
correction = 0.5

[[pdf]]
name = "sig_ext"
kind = "extend"
pdf = "sig_gaus"
norm = "nsig"

[[pdf]]
name = "bkg_ext"
kind = "extend"
pdf = "bkg_multipdf"
norm = "nbkg"

[[pdf]]
name = "model_s"
kind = "add"
pdfs = ["sig_ext", "bkg_ext"]

[[data_hist]]
name = "data_obs"
observables = ["mgg"]
edges = [100.0, 105.0, 110.0, 115.0, 120.0, 125.0, 130.0, 135.0, 140.0, 145.0, 150.0, 155.0, 160.0]
counts = [58.0, 51.0, 45.0, 40.0, 39.0, 42.0, 31.0, 27.0, 24.0, 21.0, 19.0, 17.0]

[model]
pdf = "model_s"
data = "data_obs"
pois = ["r"]
"#;

/// Counting card with two perfectly collinear unconstrained rateParams on the same process,
/// forcing a singular Hessian (`edm = None`, `covariance = None`, `error = None`, non-PD yield
/// uncertainties = `None`) so we verify `CLI-06` NEVER turns `NaN`/`Inf` into `0.0`!
const COLLINEAR_SINGULAR_CARD: &str = "\
imax 1
jmax 1
kmax 0
---
bin          sr
observation  30
---
bin          sr   sr
process      sig  bkg
process      0    1
rate         5.0  20.0
---
scale_a rateParam sr bkg 1.0 [0.1,10.0]
scale_b rateParam sr bkg 1.0 [0.1,10.0]
";

#[test]
fn cli06_no_sanitize_finite_and_singular_fit_never_fabricates_zero() {
    // 1. Static check: `sanitize_finite` is completely deleted from `src/api.rs`.
    let api_src = std::fs::read_to_string(Path::new(env!("CARGO_MANIFEST_DIR")).join("src/api.rs"))
        .expect("read src/api.rs");
    assert!(
        !api_src.contains("sanitize_finite"),
        "CLI-06: sanitize_finite must be deleted from src/api.rs"
    );

    // 2. Collinear unconstrained parameters produce singular Hessian: `fit` and `diagnostics`
    //    must expose `None` (JSON `null`) for undefined covariance / uncertainties, never `0.0`.
    let bm = BinnedModel::from_text("collinear.txt", COLLINEAR_SINGULAR_CARD)
        .expect("collinear card loads");
    let fit_res = fit(&bm, &FitOptions::default()).expect("fit returns summary");
    assert!(fit_res.nll.is_finite());
    assert!(
        fit_res.covariance.is_none() || fit_res.parameters.iter().any(|p| p.error.is_none()),
        "singular Hessian should yield None covariance or None parameter error, not 0.0"
    );
    for p in &fit_res.parameters {
        if let Some(err) = p.error {
            assert!(err.is_finite());
        }
    }

    let diag_res = diagnostics(&bm, &DiagnosticsConfig::default()).expect("diagnostics succeeds");
    assert!(diag_res.fit_b.nll.is_finite());
    assert!(!diag_res.fit_b.converged);
    assert!(
        diag_res.fit_b.parameters.iter().any(|p| p.error.is_none()),
        "CLI-06: singular fit_b must report None (not 0.0) for undefined parameter errors"
    );
    // With singular fit_b covariance, post-fit yield uncertainties must be `None`, NOT `Some(0.0)`!
    let b0 = &diag_res.fit_b.bins[0];
    assert!(b0.total[0].is_some_and(|v| v > 0.0));
    assert!(
        b0.total[1].is_none(),
        "CLI-06: singular covariance yield error must be None (not 0.0), got {:?}",
        b0.total[1]
    );
    assert!(
        diag_res.saturated_chi2.is_none(),
        "CLI-06: singular covariance zscores failure must yield saturated_chi2 = None (not 0.0)"
    );
    let json_val = serde_json::to_value(&diag_res).expect("diagnostics serializes");
    assert!(json_val["fit_b"]["bins"][0]["total"][1].is_null());
    assert!(json_val["saturated_chi2"].is_null());

    // 3. HybridNew with impossible search domain `[0.0, 0.01]` where CLs stays well above 0.05
    //    so bracketing fails: MUST fail closed with `CombineError::Numerical`, NEVER returning
    //    `observed = 0.0` (which would falsely claim exclusion at r < 0!).
    let strong_card = "\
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
rate         5.0  20.0
";
    let bm_hyb = BinnedModel::from_text("hyb_unbracketed.txt", strong_card).unwrap();
    let hyb_err = hybrid_limits(
        &bm_hyb,
        &HybridConfig::default()
            .with_toys_per_point(20)
            .with_seed(9)
            .with_r_min(0.0)
            .with_r_max(0.01)
            .with_max_iters(3),
    )
    .expect_err("CLI-06: unbracketable HybridNew range must return CombineError::Numerical");
    assert_eq!(hyb_err.kind(), "numerical");

    // And a normal HybridNew run exposes `Option<f64>` fields cleanly (never coercing clb == 0 to cls == 0.0):
    let hyb_ok = hybrid_limits(
        &bm_hyb,
        &HybridConfig::default()
            .with_toys_per_point(30)
            .with_seed(9)
            .with_r_min(0.0)
            .with_r_max(10.0)
            .with_max_iters(10),
    )
    .expect("normal HybridNew succeeds");
    assert!(hyb_ok.observed.is_some_and(|v| v > 0.0));
    for pt in &hyb_ok.grid_points {
        if pt.clb == Some(0.0) {
            assert!(
                pt.cls.is_none(),
                "CLI-06/TOY-01: when clb == 0.0, cls must be None, not Some(0.0)"
            );
        }
    }
}

#[test]
fn cli07_multipdf_fit_with_bounds_and_profile_scan_use_discrete_profiling() {
    let ws = WorkspaceModel::from_toml(MULTIPDF_SWITCH_TOML, &WorkspaceLoadOptions::default())
        .expect("multipdf switch workspace compiles");
    assert!(ws.has_multipdf());

    // Plain parametric fit (frozen at candidate 0 = bad_steep) has a much worse NLL than
    // discrete profiling (which switches to candidate 1 = good_exp).
    let mut bounded_compiled = ws.compiled().clone();
    let poi_idx = bounded_compiled.model.primary_poi().unwrap();
    bounded_compiled.model.bounds[poi_idx] = (0.0, 5.0);
    bounded_compiled.model.initial[poi_idx] =
        bounded_compiled.model.initial[poi_idx].clamp(0.0, 5.0);
    let plain_fit = fit_parametric(&bounded_compiled.model, &[], None, &hep_combine::quiet)
        .expect("plain parametric fit");
    let dm = DiscreteModel::from_compiled(&bounded_compiled).expect("DiscreteModel");
    let discrete_fit =
        fit_discrete(&dm, &[], EnvelopeStrategy::Auto, &hep_combine::quiet).expect("discrete fit");
    assert_eq!(
        discrete_fit.best_combo,
        vec![1],
        "discrete fit should switch from candidate 0 (bad_steep) to candidate 1 (good_exp)"
    );
    assert!(
        plain_fit.nll - discrete_fit.best_fit.nll > 5.0,
        "test fixture sanity: discrete profiling should improve NLL substantially ({} vs {})",
        discrete_fit.best_fit.nll,
        plain_fit.nll
    );

    // `api::fit` WITH `r_min` and `r_max` set MUST match `fit_discrete`, NOT `fit_parametric`!
    let api_res = fit(&ws, &FitOptions::default().with_r_min(0.0).with_r_max(5.0))
        .expect("api::fit with r_min/r_max on RooMultiPdf succeeds");
    assert!(api_res.converged);
    assert!(
        (api_res.nll - discrete_fit.best_fit.nll).abs() < 1e-8,
        "CLI-07: api::fit with bounds dropped discrete profiling! got nll={}, discrete={}, plain={}",
        api_res.nll,
        discrete_fit.best_fit.nll,
        plain_fit.nll
    );

    // Also verify `api::fit` with bounds on the binary ROOT RooMultiPdf fixture.
    let root_ws = load_workspace(
        "tests/vectors/wave3/t2w_parametric_ws.root",
        &WorkspaceLoadOptions::default().with_strict(true),
    )
    .expect("load t2w_parametric_ws.root");
    let mut root_comp = root_ws.compiled().clone();
    let r_idx = root_comp.model.primary_poi().unwrap();
    root_comp.model.bounds[r_idx] = (-1.0, 4.0);
    root_comp.model.initial[r_idx] = root_comp.model.initial[r_idx].clamp(-1.0, 4.0);
    let root_dm = DiscreteModel::from_compiled(&root_comp).unwrap();
    let root_disc =
        fit_discrete(&root_dm, &[], EnvelopeStrategy::Auto, &hep_combine::quiet).unwrap();
    let root_api = fit(
        &root_ws,
        &FitOptions::default().with_r_min(-1.0).with_r_max(4.0),
    )
    .expect("api::fit on binary ROOT RooMultiPdf with bounds");
    assert!(
        (root_api.nll - root_disc.best_fit.nll).abs() < 1e-8,
        "CLI-07: binary ROOT RooMultiPdf fit with bounds must match fit_discrete ({} vs {})",
        root_api.nll,
        root_disc.best_fit.nll
    );

    // `api::profile_scan` on `RooMultiPdf` MUST dispatch through `profile_envelope_1d`,
    // matching `api::envelope_scan`!
    let scan = profile_scan(
        &ws,
        &ScanConfig::default()
            .with_points(7)
            .with_r_min(0.0)
            .with_r_max(3.0),
    )
    .expect("api::profile_scan on RooMultiPdf succeeds");
    let env = envelope_scan(
        &ws,
        &EnvelopeConfig::default()
            .with_n_points(7)
            .with_min_val(0.0)
            .with_max_val(3.0)
            .with_strategy(ApiEnvelopeStrategy::Auto),
    )
    .expect("api::envelope_scan succeeds");
    assert_eq!(scan.points.len(), env.points.len());
    assert_eq!(
        scan.provenance
            .extra
            .get("discrete_profiling")
            .map(String::as_str),
        Some("envelope")
    );
    assert!(
        (scan.best_nll - env.penalized_nll).abs() < 1e-8,
        "CLI-07: profile_scan best_nll ({}) must match envelope_scan penalized_nll ({})",
        scan.best_nll,
        env.penalized_nll
    );
    for (s_pt, e_pt) in scan.points.iter().zip(&env.points) {
        assert!((s_pt.poi_val - e_pt.poi_val).abs() < 1e-12);
        let s_td = s_pt.two_delta_nll.expect("finite scan 2dnll");
        let e_td = e_pt.delta_2nll.expect("finite envelope 2dnll");
        assert!(
            (s_td - e_td).abs() < 1e-8,
            "CLI-07: profile_scan 2dnll ({s_td}) must match envelope_scan ({e_td}) at r={}",
            s_pt.poi_val
        );
    }

    // `fast_scan = true` on workspace must return explicit `Unsupported` instead of silently ignoring it.
    let err_fast = profile_scan(&ws, &ScanConfig::default().with_fast_scan(true))
        .expect_err("fast_scan on workspace must return Unsupported");
    assert_eq!(err_fast.kind(), "unsupported");
}

#[test]
fn cli08_and_cli15_shape_provenance_and_prune_preserve_templates_and_mcstats() {
    let card_path = Path::new("examples/quick_demo/card.txt");
    let shapes_path = Path::new("examples/quick_demo/shapes.root");
    let expected_shapes_sha = sha256_file(shapes_path).expect("hash quick_demo/shapes.root");

    // `CLI-15`: `BinnedModel::from_file` / `load_binned` captures and hashes all opened shape files.
    let bm = BinnedModel::from_file(card_path, "125").expect("load quick_demo/card.txt");
    assert_eq!(bm.shape_files().len(), 1, "expected 1 opened shape file");
    assert!(
        bm.shape_files()[0].path.ends_with("shapes.root"),
        "expected shapes.root path, got {}",
        bm.shape_files()[0].path
    );
    assert_eq!(bm.shape_files()[0].sha256, expected_shapes_sha);

    let fit_orig = fit(&bm, &FitOptions::default()).expect("original quick_demo fit succeeds");
    assert!(fit_orig.converged);
    assert_eq!(fit_orig.provenance.shape_files.len(), 1);
    assert_eq!(
        fit_orig.provenance.shape_files[0].sha256,
        expected_shapes_sha
    );

    let lim_orig = asymptotic_limits(&bm, &LimitsConfig::default().with_blind(true))
        .expect("original quick_demo limits succeed");
    assert_eq!(lim_orig.provenance.shape_files.len(), 1);
    assert_eq!(
        lim_orig.provenance.shape_files[0].sha256,
        expected_shapes_sha
    );

    // `CLI-15`: modifying a shape file changes `RunProvenance::with_shape_files` digest.
    let dir = scratch_dir("cli15_shapes");
    let f1 = dir.join("shapes_v1.root");
    let f2 = dir.join("shapes_v2.root");
    std::fs::write(&f1, b"version1_shapes_payload").unwrap();
    std::fs::write(&f2, b"version2_shapes_payload").unwrap();
    let p1 = RunProvenance::new("limits")
        .with_shape_files(&[f1])
        .expect("hash v1");
    let p2 = RunProvenance::new("limits")
        .with_shape_files(&[f2])
        .expect("hash v2");
    assert_ne!(p1.shape_files[0].sha256, p2.shape_files[0].sha256);

    // `CLI-08`: pruning `quick_demo/card.txt` (which has shape morphing `jes_shape` AND
    // `* autoMCStats 10 0 1`) preserves ALL templates, `autoMCStats` BB bins, `shape_files`,
    // and recomputes `source_sha256`!
    let orig_n_templates = bm.inner().templates.len();
    let orig_n_bb = bm.inner().bb.iter().filter(|&&b| b).count();
    assert!(orig_n_templates > 0, "quick_demo must have shape templates");
    assert!(orig_n_bb > 0, "quick_demo must have autoMCStats BB bins");

    let prune_opts = PruneOptions::default()
        .with_min_lnn_effect(0.02)
        .with_drop_empty_systematics(true);
    let (pruned, report) = bm
        .prune(&prune_opts)
        .expect("CLI-08: pruning shape+autoMCStats card must succeed");
    assert!(
        report.dropped_systematics.iter().any(|s| s == "lumi")
            && report.dropped_systematics.iter().any(|s| s == "trig_eff"),
        "expected lumi and trig_eff to be pruned, got: {:?}",
        report.dropped_systematics
    );
    assert!(
        pruned.parameter_names().iter().any(|n| n == "jes_shape"),
        "CLI-08: shape systematic jes_shape must be preserved"
    );
    assert!(
        !pruned.parameter_names().iter().any(|n| n == "lumi"),
        "pruned systematic lumi should be removed from parameter list"
    );
    assert_eq!(
        pruned.inner().templates.len(),
        orig_n_templates,
        "CLI-08: shape templates must be preserved after prune"
    );
    assert_eq!(
        pruned.inner().bb.iter().filter(|&&b| b).count(),
        orig_n_bb,
        "CLI-08: autoMCStats BB bins must be preserved after prune"
    );
    assert_eq!(
        pruned.shape_files(),
        bm.shape_files(),
        "CLI-08/CLI-15: shape_files digests must be preserved after prune"
    );
    let pruned_sha = pruned
        .source_sha256()
        .expect("pruned model has recomputed SHA-256");
    assert_eq!(pruned_sha.len(), 64);
    assert_ne!(
        Some(pruned_sha),
        bm.source_sha256(),
        "CLI-08: pruned model must NOT keep the stale unpruned datacard SHA-256"
    );
    let fit_pruned = fit(&pruned, &FitOptions::default()).expect("fit on pruned shape model");
    assert!(fit_pruned.converged);
    assert_eq!(
        fit_pruned.provenance.input_sha256.as_deref(),
        Some(pruned_sha)
    );
    assert_eq!(fit_pruned.provenance.shape_files.len(), 1);

    // No-op prune (`min_lnn_effect: 0.0`) preserves exact SHA-256 and exact fit NLL.
    let (unchanged, noop_report) = bm
        .prune(&PruneOptions::default().with_min_lnn_effect(0.0))
        .expect("no-op prune succeeds");
    assert!(noop_report.dropped_systematics.is_empty());
    assert_eq!(unchanged.source_sha256(), bm.source_sha256());
    let fit_unchanged = fit(&unchanged, &FitOptions::default()).unwrap();
    assert!((fit_unchanged.nll - fit_orig.nll).abs() < 1e-11);

    // Also test in-memory fallback when temp directory is deleted after `load_binned`.
    let tmp_copy = scratch_dir("cli08_deleted_disk");
    let copied_card = tmp_copy.join("card.txt");
    let copied_shapes = tmp_copy.join("shapes.root");
    std::fs::copy(card_path, &copied_card).unwrap();
    std::fs::copy(shapes_path, &copied_shapes).unwrap();
    let loaded_tmp = load_binned(&copied_card, "125").unwrap();
    std::fs::remove_dir_all(&tmp_copy).unwrap();
    let (pruned_mem, _) = loaded_tmp
        .prune(&prune_opts)
        .expect("in-memory fallback prune preserves templates & MC errors after disk removal");
    assert_eq!(pruned_mem.inner().templates.len(), orig_n_templates);
    assert_eq!(
        pruned_mem.inner().bb.iter().filter(|&&b| b).count(),
        orig_n_bb
    );
    assert_ne!(pruned_mem.source_sha256(), loaded_tmp.source_sha256());

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn cli16_error_classify_handles_adversarial_paths_and_identifiers() {
    use hep_combine::error::EngineError;

    // Typed EngineError -> CombineError mappings ignore adversarial paths and parameter names.
    assert_eq!(
        CombineError::from(EngineError::io_with_path(
            "toml_cards/nanoAOD/singular_region.txt",
            "No such file or directory"
        ))
        .kind(),
        "io"
    );
    assert_eq!(
        CombineError::from(EngineError::singular_hessian(
            "fit",
            "singular Hessian in Newton refinement"
        ))
        .kind(),
        "numerical"
    );
    assert_eq!(
        CombineError::from(EngineError::invalid_argument(
            "toml",
            "invalid TOML at line 12"
        ))
        .kind(),
        "schema"
    );
    assert_eq!(
        CombineError::from(EngineError::workspace(
            "rooworkspace",
            "no RooWorkspace keys found in ROOT file"
        ))
        .kind(),
        "root_data"
    );
    // Real public API call with adversarial nuisance names (`nan`, `unsupported`, `rooworkspace`)
    // MUST classify identically as `CombineError::Schema`, never misrouting to numerical/unsupported.
    for bad_name in ["nanoAOD", "nan", "unsupported", "rooworkspace", "singular"] {
        let dup_card = format!(
            "imax 1\njmax 1\nkmax 2\n---\nbin sr\nobservation 10\n---\nbin sr sr\nprocess sig bkg\nprocess 0 1\nrate 5 10\n---\n{bad_name} lnN 1.1 1.1\n{bad_name} lnN 1.2 1.2\n"
        );
        let err = BinnedModel::from_text("toml_cards/nanoAOD/card.txt", &dup_card)
            .expect_err("duplicate nuisance must fail");
        assert_eq!(
            err.kind(),
            "schema",
            "CLI-16/REV-41: adversarial nuisance '{bad_name}' misclassified as {err:?}"
        );
    }
}

#[test]
fn cli19_config_serde_defaults_and_builders() {
    // Every config struct deserializes cleanly from `{}` and partial JSON (`#[serde(default)]`).
    let fit_opts: FitOptions = serde_json::from_str(r#"{"r_min": -1.0}"#).unwrap();
    assert_eq!(fit_opts.r_min, Some(-1.0));
    assert!(fit_opts.include_covariance);
    assert_eq!(fit_opts.seed, 1);

    let lim_cfg: LimitsConfig = serde_json::from_str(r#"{"blind": true}"#).unwrap();
    assert!(lim_cfg.blind);
    assert_eq!(lim_cfg.cl, 0.95);
    assert!(lim_cfg.qtilde);

    let sig_cfg: SignificanceConfig = serde_json::from_str(r#"{"uncapped": true}"#).unwrap();
    assert!(sig_cfg.uncapped);
    assert_eq!(sig_cfg.expect_signal, 1.0);

    let _: DiagnosticsConfig = serde_json::from_str("{}").unwrap();
    let _: ImpactsConfig = serde_json::from_str("{}").unwrap();
    let _: ScanConfig = serde_json::from_str("{}").unwrap();
    let _: EnvelopeConfig = serde_json::from_str("{}").unwrap();
    let _: GofConfig = serde_json::from_str("{}").unwrap();
    let _: HybridConfig = serde_json::from_str("{}").unwrap();
    let _: WorkspaceLoadOptions = serde_json::from_str("{}").unwrap();
}

#[test]
fn cli20_and_cli21_python_bindings_and_reference_package_contracts() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR"));

    // `CLI-20`: PyO3 bindings route through `api.rs`, honor `apply_snapshot`, store workspace
    // SHA-256, and do not bypass the facade for fit/limits/significance/impacts/envelope.
    let py_lib = std::fs::read_to_string(root.join("bindings/python/src/lib.rs"))
        .expect("read bindings/python/src/lib.rs");
    assert!(py_lib.contains("rust_api_fit"));
    assert!(py_lib.contains("rust_api_limits"));
    assert!(py_lib.contains("rust_api_significance"));
    assert!(py_lib.contains("rust_api_diagnostics"));
    assert!(py_lib.contains("rust_api_impacts"));
    assert!(py_lib.contains("rust_api_envelope_scan"));
    assert!(py_lib.contains("rust_api_goodness_of_fit"));
    assert!(py_lib.contains("rust_api_hybrid_limits"));
    assert!(py_lib.contains("rust_api_export_pyhf"));
    assert!(py_lib.contains("apply_snapshot"));
    assert!(py_lib.contains("bm.prune(&opts)"));
    assert!(
        !py_lib.contains("fit_parametric("),
        "CLI-20: bindings must not call fit_parametric directly bypassing api::fit"
    );
    assert!(
        !py_lib.contains("limits_with("),
        "CLI-20: bindings must not call limits_with directly bypassing api::asymptotic_limits"
    );
    assert!(
        !py_lib.contains("significance_with("),
        "CLI-20: bindings must not call significance_with directly bypassing api::significance"
    );
    assert!(
        !py_lib.contains("let _ = sha256_file"),
        "CLI-20: load_workspace must store its computed SHA-256 digest instead of discarding it"
    );

    // `CLI-21` (Owner Decision D7): reference package renamed to `hep-combine-ref` / `hep_combine_ref`
    // and shadowing `hep-combine` console script removed.
    let ref_toml = std::fs::read_to_string(root.join("python/pyproject.toml"))
        .expect("read python/pyproject.toml");
    assert!(
        ref_toml.contains("name = \"hep-combine-ref\""),
        "CLI-21: python/pyproject.toml must be named 'hep-combine-ref'"
    );
    assert!(
        !ref_toml.contains("[project.scripts]") && !ref_toml.contains("hep-combine ="),
        "CLI-21: python/pyproject.toml must NOT install a shadowing 'hep-combine' console script"
    );
    assert!(
        root.join("python/hep_combine_ref/__init__.py").is_file(),
        "CLI-21: python/hep_combine_ref package must exist"
    );
    assert!(
        !root.join("python/hep_combine").exists(),
        "CLI-21: old python/hep_combine package directory must be removed"
    );
}
