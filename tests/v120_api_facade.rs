//! v1.2.0 Integration Tests for:
//! - Structured boundary error (`hep_combine::error::CombineError`) & typed `shapes.rs` errors
//! - Pure-Rust FIPS 180-4 SHA-256 & deterministic `RunProvenance` (`hep_combine::provenance`)
//! - Narrow, stable, `#[derive(Serialize)]` 12-function facade (`hep_combine::api`)
//! - Native `--provenance` stamp, `hep-combine migrate`, and CI-verified README CLI recipes (`REV-UX-15`).

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicUsize, Ordering};

use serde::de::DeserializeOwned;
use serde::Serialize;
use serde_json::Value;

use hep_combine::api::{
    asymptotic_limits, diagnostics, envelope_scan, export_pyhf, fit, goodness_of_fit,
    hybrid_limits, impacts, load_binned, load_workspace, profile_scan, significance,
    to_json_pretty, ApiEnvelopeStrategy, ApiGofAlgorithm, ApiLimitRule, ApiTestStat, ApiToyMode,
    DiagnosticsConfig, EnvelopeConfig, FitOptions, GofConfig, HybridConfig, ImpactsConfig,
    LimitsConfig, ScanConfig, SignificanceConfig, WorkspaceLoadOptions, WorkspaceModel,
};
use hep_combine::datacard::{self, DatacardError};
use hep_combine::diagnostics::{fit_diagnostics_options, FitDiagnosticsOptions};
use hep_combine::discrete::{fit_discrete, profile_envelope_1d, DiscreteModel, EnvelopeStrategy};
use hep_combine::error::CombineError;
use hep_combine::fit::fit as engine_fit;
use hep_combine::gof_extra::{run_gof_extra, GofAlgorithm, GofExtraOptions};
use hep_combine::hs3::import_pyhf_json;
use hep_combine::impacts::impacts as engine_impacts;
use hep_combine::multidim::{multi_dim_fit, MultiDimAlgo, MultiDimOptions};
use hep_combine::parametric::{
    asymptotic_limits_parametric, fit_parametric, profile_nll_1d_parametric,
    significance_parametric,
};
use hep_combine::provenance::{sha256_bytes, sha256_file, sha256_hex, RunProvenance, Sha256};
use hep_combine::shapes;
use hep_combine::stats::{limits_with, significance_with, LimitsOptions, SignificanceOptions};
use hep_combine::toys::{hybrid_new_limit, HybridNewOptions, HybridRule, TestStatKind, ToyMode};
use hep_combine::zscore;

static COUNTER: AtomicUsize = AtomicUsize::new(0);

fn scratch_dir(tag: &str) -> PathBuf {
    let n = COUNTER.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!(
        "hep_combine_v120_api_{tag}_{}_{n}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("create temp dir");
    dir
}

/// Clean 2-channel counting datacard with symmetric/asymmetric `lnN` and a nuisance group,
/// engineered to pass `lint` and `validate` cleanly with exit status 0.
const CLEAN_CARD: &str = "\
imax 2
jmax 1
kmax *
---
bin          sr1   sr2
observation  42    18
---
bin          sr1   sr1   sr2   sr2
process      sig   bkg   sig   bkg
process      0     1     0     1
rate         12.0  25.0  6.0   11.0
---
lumi         lnN   1.025 1.025 1.025 1.025
jes          lnN   0.95/1.06 0.96/1.05 0.94/1.07 0.97/1.04
bkg_norm     lnN   -     1.12  -     1.10
syst group = lumi jes bkg_norm
";

/// Minimal declarative TOML workspace WITHOUT `RooMultiPdf` (for testing parametric API &
/// verifying `envelope_scan` returns `CombineError::Unsupported`).
const SIMPLE_WS_TOML: &str = r#"
[workspace]
name = "simple_ws"

[[observable]]
name = "x"
min = 100.0
max = 160.0
bins = 30

[[parameter]]
name = "r"
initial = 1.0
bounds = [0.0, 10.0]
poi = true

[[parameter]]
name = "mu"
initial = 125.0
bounds = [120.0, 130.0]
const = true

[[parameter]]
name = "sigma"
initial = 2.0
bounds = [0.5, 5.0]
const = true

[[parameter]]
name = "lam"
initial = -0.03
bounds = [-0.2, -0.001]

[[parameter]]
name = "nsig_unit"
initial = 20.0
bounds = [0.0, 1000.0]
const = true

[[parameter]]
name = "nbkg"
initial = 200.0
bounds = [10.0, 2000.0]

[[formula]]
name = "nsig"
expr = "r * nsig_unit"

[[pdf]]
name = "sig_gaus"
kind = "gaussian"
x = "x"
mean = "mu"
sigma = "sigma"

[[pdf]]
name = "bkg_exp"
kind = "exponential"
x = "x"
lambda = "lam"

[[pdf]]
name = "sig_ext"
kind = "extend"
pdf = "sig_gaus"
norm = "nsig"

[[pdf]]
name = "bkg_ext"
kind = "extend"
pdf = "bkg_exp"
norm = "nbkg"

[[pdf]]
name = "model_s"
kind = "add"
pdfs = ["sig_ext", "bkg_ext"]

[[data_hist]]
name = "data_obs"
observables = ["x"]
edges = [100.0, 110.0, 120.0, 125.0, 130.0, 140.0, 150.0, 160.0]
counts = [58.0, 44.0, 22.0, 29.0, 28.0, 20.0, 15.0]

[model]
pdf = "model_s"
data = "data_obs"
pois = ["r"]
"#;

fn assert_is_sha256_hex(s: &str) {
    assert_eq!(s.len(), 64, "SHA-256 hex digest must be 64 chars, got: {s}");
    assert!(
        s.chars().all(|c| matches!(c, '0'..='9' | 'a'..='f')),
        "SHA-256 hex digest must be lowercase hex, got: {s}"
    );
}

fn assert_json_close(a: &Value, b: &Value, rel_tol: f64, ctx: &str) {
    match (a, b) {
        (Value::Null, Value::Null) => {}
        (Value::Bool(x), Value::Bool(y)) => assert_eq!(x, y, "{ctx}: bool mismatch"),
        (Value::String(x), Value::String(y)) => assert_eq!(x, y, "{ctx}: string mismatch"),
        (Value::Number(x), Value::Number(y)) => {
            if let (Some(xi), Some(yi)) = (x.as_i64(), y.as_i64()) {
                assert_eq!(xi, yi, "{ctx}: i64 mismatch");
            } else if let (Some(xu), Some(yu)) = (x.as_u64(), y.as_u64()) {
                assert_eq!(xu, yu, "{ctx}: u64 mismatch");
            } else {
                let xf = x.as_f64().expect("finite f64");
                let yf = y.as_f64().expect("finite f64");
                let scale = 1.0_f64.max(xf.abs()).max(yf.abs());
                assert!(
                    (xf - yf).abs() <= rel_tol * scale,
                    "{ctx}: float mismatch {xf} vs {yf}"
                );
            }
        }
        (Value::Array(xa), Value::Array(ya)) => {
            assert_eq!(xa.len(), ya.len(), "{ctx}: array length mismatch");
            for (i, (xi, yi)) in xa.iter().zip(ya.iter()).enumerate() {
                assert_json_close(xi, yi, rel_tol, &format!("{ctx}[{i}]"));
            }
        }
        (Value::Object(xo), Value::Object(yo)) => {
            assert_eq!(xo.len(), yo.len(), "{ctx}: object key count mismatch");
            for (k, xv) in xo {
                let yv = yo
                    .get(k)
                    .unwrap_or_else(|| panic!("{ctx}: missing key '{k}'"));
                assert_json_close(xv, yv, rel_tol, &format!("{ctx}.{k}"));
            }
        }
        _ => panic!("{ctx}: JSON type mismatch: {a:?} vs {b:?}"),
    }
}

fn assert_serde_roundtrip_and_provenance<T>(
    value: &T,
    expected_cmd: &str,
    expected_sha: Option<&str>,
) -> Value
where
    T: Serialize + DeserializeOwned + std::fmt::Debug,
{
    let val = serde_json::to_value(value).expect("to_value succeeds");
    let pretty = to_json_pretty(value).expect("to_json_pretty succeeds");
    let parsed_back: T = serde_json::from_str(&pretty).expect("serde round-trip succeeds");
    let val_back = serde_json::to_value(&parsed_back).expect("re-serialize succeeds");
    assert_json_close(&val_back, &val, 1e-13, expected_cmd);

    let prov = val
        .get("provenance")
        .unwrap_or_else(|| panic!("missing provenance block on {expected_cmd}"));
    assert_eq!(prov["crate_name"], "hep-combine");
    assert_eq!(prov["crate_version"], env!("CARGO_PKG_VERSION"));
    assert_eq!(prov["command"], expected_cmd);
    if let Some(sha) = expected_sha {
        assert_eq!(prov["input_sha256"], sha);
    } else if let Some(s) = prov["input_sha256"].as_str() {
        assert_is_sha256_hex(s);
    }
    val
}

// ============================================================================
// 1. Pure-Rust FIPS 180-4 SHA-256 & RunProvenance
// ============================================================================

#[test]
fn sha256_nist_fips_180_4_vectors_and_provenance() {
    // Official NIST FIPS 180-4 test vectors:
    assert_eq!(
        sha256_hex(b""),
        "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
    );
    assert_eq!(
        sha256_hex(b"abc"),
        "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    );
    assert_eq!(
        sha256_hex(b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq"),
        "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1"
    );
    assert_eq!(
        sha256_hex(
            b"abcdefghbcdefghicdefghijdefghijkefghijklfghijklmghijklmnhijklmnoijklmnopjklmnopqklmnopqrlmnopqrsmnopqrstnopqrstu"
        ),
        "cf5b16a778af8380036ce59e7b0492370b249b11e8f07a51afac45037afee9d1"
    );

    // 1,000,000 repetitions of 'a' (FIPS 180-4 long message vector):
    let mut million_a = Sha256::new();
    let chunk = [b'a'; 1000];
    for _ in 0..1000 {
        million_a.update(&chunk);
    }
    assert_eq!(
        million_a.finalize_hex(),
        "cdc76e5c9914fb9281a1c7e284d73e67f1809a48a497200e046d39ccc7112cd0"
    );

    // Raw bytes match hex encoding:
    let raw = sha256_bytes(b"abc");
    assert_eq!(raw[0], 0xba);
    assert_eq!(raw[1], 0x78);
    assert_eq!(raw[31], 0xad);

    // File hashing & RunProvenance::for_file:
    let dir = scratch_dir("sha256");
    let file_path = dir.join("sample.txt");
    std::fs::write(&file_path, CLEAN_CARD).unwrap();
    let file_hash = sha256_file(&file_path).expect("sha256_file succeeds");
    assert_eq!(file_hash, sha256_hex(CLEAN_CARD.as_bytes()));

    let prov1 = RunProvenance::for_file("fit", &file_path)
        .expect("for_file succeeds")
        .with_seed(7)
        .with_extra("zeta", "1")
        .with_extra("alpha", "2");
    let prov2 = RunProvenance::for_file("fit", &file_path)
        .expect("for_file succeeds")
        .with_seed(7)
        .with_extra("alpha", "2")
        .with_extra("zeta", "1");
    assert_eq!(
        serde_json::to_string_pretty(&prov1).unwrap(),
        serde_json::to_string_pretty(&prov2).unwrap(),
        "RunProvenance JSON must be byte-identical regardless of insertion order"
    );

    // Missing file returns CombineError::Io with path:
    let missing = dir.join("does_not_exist.txt");
    let err = sha256_file(&missing).expect_err("missing file must fail");
    assert_eq!(err.kind(), "io");
    assert!(matches!(err, CombineError::Io { path: Some(_), .. }));

    let _ = std::fs::remove_dir_all(&dir);
}

// ============================================================================
// 2. CombineError Variants & shapes.rs Structured Error Handling
// ============================================================================

#[test]
fn combine_error_variants_serialize_and_conversions() {
    let variants = [
        (
            CombineError::io_with_path("missing.txt", "entity not found"),
            "io",
        ),
        (
            CombineError::from(DatacardError("card.txt:12: bad rate".into())),
            "datacard",
        ),
        (
            CombineError::RootData("invalid TH1 stream".into()),
            "root_data",
        ),
        (
            CombineError::Unsupported("3D histogram not supported".into()),
            "unsupported",
        ),
        (CombineError::unknown_name("poi", "mu_bad"), "unknown_name"),
        (
            CombineError::Numerical("singular covariance matrix".into()),
            "numerical",
        ),
        (
            CombineError::Schema("cl must be in (0, 1)".into()),
            "schema",
        ),
        (CombineError::Cli("unknown option --bad".into()), "cli"),
        (CombineError::Other("unclassified".into()), "other"),
    ];

    for (err, expected_kind) in variants {
        assert_eq!(err.kind(), expected_kind);
        let cloned = err.clone();
        assert_eq!(cloned, err);
        let json_val = serde_json::to_value(&err).expect("CombineError serializes");
        assert_eq!(json_val["kind"], expected_kind);
        assert_eq!(json_val["message"], err.to_string());
    }

    // Standard io::Error conversion:
    let io_err: CombineError =
        std::io::Error::new(std::io::ErrorKind::PermissionDenied, "denied").into();
    assert_eq!(io_err.kind(), "io");

    // DatacardError preserves std::error::Error::source():
    let dc_err: CombineError = DatacardError("x.txt:1: oops".into()).into();
    assert!(std::error::Error::source(&dc_err).is_some());

    // Typed EngineError conversions map to structured CombineError kinds without string guessing:
    assert_eq!(
        CombineError::from(hep_combine::error::EngineError::invalid_argument(
            "fit",
            "unknown POI 'foo'"
        ))
        .kind(),
        "schema"
    );
    assert_eq!(
        CombineError::from(hep_combine::error::EngineError::unsupported(
            "envelope_scan",
            "workspace has no RooMultiPdf discrete slots"
        ))
        .kind(),
        "unsupported"
    );
    assert_eq!(
        CombineError::from(hep_combine::error::EngineError::io_with_path(
            "x.root",
            "No such file or directory"
        ))
        .kind(),
        "io"
    );
}

#[test]
fn shapes_missing_file_vs_corrupt_file_without_string_matching() {
    let dir = scratch_dir("shapes_err");

    // 1) Non-FAKE shapes line pointing to a non-existent file MUST fail closed in BOTH
    //    `shapes::expand` AND `read_bin_edges` — even on a counting-looking card with explicit
    //    rates/observations (`CARD-01`). Only `FAKE` rules fall back cleanly to counting.
    let missing_opt_card_text = "\
imax 1
jmax 1
kmax 0
shapes * * nonexistent_shapes.root $CHANNEL/$PROCESS
---
bin ch1
observation 12
---
bin     ch1 ch1
process sig bkg
process 0   1
rate    3.0 9.0
";
    let opt_path = dir.join("opt_missing.txt");
    std::fs::write(&opt_path, missing_opt_card_text).unwrap();
    let card_opt = datacard::read(opt_path.to_str().unwrap()).unwrap();
    assert!(
        shapes::expand(&card_opt, "120", &hep_combine::quiet).is_err(),
        "CARD-01: missing non-FAKE shapes file must fail closed instead of falling back to counting"
    );
    assert!(
        shapes::read_bin_edges(&card_opt, "120").is_err(),
        "CARD-01: missing non-FAKE shapes file must error in read_bin_edges"
    );

    // 1b) `FAKE` shapes rule continues to fall back cleanly to counting / unit bin edges:
    let fake_card_text = missing_opt_card_text.replace(
        "shapes * * nonexistent_shapes.root $CHANNEL/$PROCESS",
        "shapes * * FAKE",
    );
    let fake_path = dir.join("fake_shapes.txt");
    std::fs::write(&fake_path, &fake_card_text).unwrap();
    let card_fake = datacard::read(fake_path.to_str().unwrap()).unwrap();
    let expanded_fake = shapes::expand(&card_fake, "120", &hep_combine::quiet)
        .expect("FAKE shapes rule should fall back cleanly to counting");
    assert!(expanded_fake.is_none());
    let edges_fake = shapes::read_bin_edges(&card_fake, "120")
        .expect("read_bin_edges should return unit counting edges for FAKE");
    assert_eq!(edges_fake.len(), 1);
    assert_eq!(edges_fake[0].0, "ch1");
    assert_eq!(edges_fake[0].1.nbins(), 1);

    // 2) Required shapes line (rate = -1) pointing to a missing file MUST error loudly:
    let missing_req_card_text = missing_opt_card_text.replace("rate    3.0 9.0", "rate    -1  9.0");
    let req_path = dir.join("req_missing.txt");
    std::fs::write(&req_path, &missing_req_card_text).unwrap();
    let card_req = datacard::read(req_path.to_str().unwrap()).unwrap();
    assert!(
        shapes::expand(&card_req, "120", &hep_combine::quiet).is_err(),
        "missing required shapes file must return Err"
    );

    // 3) Present but CORRUPT (non-ROOT) shapes file MUST error loudly in BOTH `expand`
    //    AND `read_bin_edges` — never misclassified as NotFound!
    let corrupt_root = dir.join("corrupt.root");
    std::fs::write(&corrupt_root, b"NOT_A_VALID_ROOT_FILE_HEADER_12345").unwrap();
    let corrupt_card_text =
        missing_opt_card_text.replace("nonexistent_shapes.root", "corrupt.root");
    let corrupt_card_path = dir.join("corrupt_card.txt");
    std::fs::write(&corrupt_card_path, &corrupt_card_text).unwrap();
    let card_corrupt = datacard::read(corrupt_card_path.to_str().unwrap()).unwrap();
    assert!(
        shapes::expand(&card_corrupt, "120", &hep_combine::quiet).is_err(),
        "corrupt ROOT file must NOT fall back to counting"
    );
    assert!(
        shapes::read_bin_edges(&card_corrupt, "120").is_err(),
        "corrupt ROOT file must error in read_bin_edges"
    );

    let _ = std::fs::remove_dir_all(&dir);
}

// ============================================================================
// 3. All 12 `hep_combine::api` Functions End-to-End + Serde Round-Trip
// ============================================================================

fn assert_close(label: &str, actual: f64, expected: f64, abs_tol: f64, rel_tol: f64) {
    assert!(
        actual.is_finite() && expected.is_finite(),
        "{label}: non-finite comparison actual={actual} vs expected={expected}"
    );
    let diff = (actual - expected).abs();
    let tol = abs_tol.max(rel_tol * expected.abs());
    assert!(
        diff <= tol,
        "{label}: actual={actual:.12e}, expected={expected:.12e}, diff={diff:.3e} > tol={tol:.3e}"
    );
}

#[test]
fn all_12_api_facade_functions_end_to_end() {
    let dir = scratch_dir("facade_12");
    let card_path = dir.join("clean.txt");
    std::fs::write(&card_path, CLEAN_CARD).unwrap();
    let expected_card_sha = sha256_hex(CLEAN_CARD.as_bytes());

    // 1. `load_binned` (success + structured error checks)
    let binned = load_binned(&card_path, "125").expect("load_binned succeeds");
    assert_eq!(binned.source_sha256(), Some(expected_card_sha.as_str()));
    assert_eq!(binned.mass(), "125");
    assert_eq!(binned.poi(), "r");
    assert_eq!(binned.n_bins(), 2);

    let err_missing = load_binned(dir.join("nope.txt"), "120").expect_err("missing card fails");
    assert_eq!(err_missing.kind(), "io");
    let bad_path = dir.join("bad.txt");
    std::fs::write(&bad_path, "imax 1\nbin ch1\nobservation not_a_number\n").unwrap();
    let err_bad = load_binned(&bad_path, "120").expect_err("malformed card fails");
    assert_eq!(err_bad.kind(), "datacard");

    // 2. `load_workspace` (real binary ROOT RooMultiPdf fixture + inline TOML workspace)
    let root_ws_path = Path::new("tests/vectors/wave3/t2w_parametric_ws.root");
    let expected_ws_sha = sha256_file(root_ws_path).expect("hash t2w_parametric_ws.root");
    let ws_multipdf = load_workspace(
        root_ws_path,
        &WorkspaceLoadOptions::default().with_strict(true),
    )
    .expect("load_workspace succeeds on t2w_parametric_ws.root");
    assert!(ws_multipdf.has_multipdf());
    assert_eq!(ws_multipdf.source_sha256(), Some(expected_ws_sha.as_str()));

    let toml_ws_path = dir.join("simple_ws.toml");
    std::fs::write(&toml_ws_path, SIMPLE_WS_TOML).unwrap();
    let ws_simple = load_workspace(&toml_ws_path, &WorkspaceLoadOptions::default())
        .expect("load_workspace succeeds on declarative TOML");
    assert!(!ws_simple.has_multipdf());

    let err_ws_missing = load_workspace(dir.join("missing.root"), &WorkspaceLoadOptions::default())
        .expect_err("missing workspace fails");
    assert_eq!(err_ws_missing.kind(), "io");

    // 3. `fit` (binned + simple workspace + RooMultiPdf workspace: exact parity vs engine)
    let fit_res = fit(&binned, &FitOptions::default()).expect("binned fit succeeds");
    let eng_fit = engine_fit(binned.inner(), &[], None, &hep_combine::quiet).expect("engine fit");
    assert_eq!(fit_res.converged, eng_fit.converged);
    assert!(fit_res.converged);
    assert_close("fit.nll", fit_res.nll, eng_fit.nll, 1e-12, 1e-12);
    assert_close(
        "fit.edm",
        fit_res.edm.expect("finite edm"),
        eng_fit.edm,
        1e-12,
        1e-12,
    );
    assert_eq!(fit_res.parameters.len(), eng_fit.names.len());
    for (i, p) in fit_res.parameters.iter().enumerate() {
        assert_eq!(p.name, eng_fit.names[i]);
        assert_close("fit.param.value", p.value, eng_fit.values[i], 1e-12, 1e-12);
        assert_close(
            "fit.param.error",
            p.error.expect("finite param error"),
            eng_fit.errors[i],
            1e-12,
            1e-12,
        );
    }
    let cov = fit_res.covariance.as_ref().expect("covariance present");
    assert_eq!(cov.len(), eng_fit.covariance.nrows());
    for (r, row) in cov.iter().enumerate() {
        for (c, &val) in row.iter().enumerate() {
            assert_close("fit.cov", val, eng_fit.covariance[(r, c)], 1e-12, 1e-12);
        }
    }
    assert_serde_roundtrip_and_provenance(&fit_res, "fit", Some(&expected_card_sha));

    let ws_fit_res = fit(&ws_simple, &FitOptions::default()).expect("workspace fit succeeds");
    let eng_ws_fit = fit_parametric(&ws_simple.compiled().model, &[], None, &hep_combine::quiet)
        .expect("engine parametric fit");
    assert!(ws_fit_res.converged);
    assert_close("ws.fit.nll", ws_fit_res.nll, eng_ws_fit.nll, 1e-11, 1e-11);
    for (i, p) in ws_fit_res.parameters.iter().enumerate() {
        assert_close(
            "ws.fit.param.value",
            p.value,
            eng_ws_fit.values[i],
            1e-11,
            1e-11,
        );
    }
    assert_serde_roundtrip_and_provenance(&ws_fit_res, "fit", None);

    let mp_fit_res = fit(&ws_multipdf, &FitOptions::default()).expect("multipdf fit succeeds");
    let eng_dm = DiscreteModel::from_compiled(ws_multipdf.compiled()).expect("DiscreteModel");
    let eng_mp_fit = fit_discrete(&eng_dm, &[], EnvelopeStrategy::Auto, &hep_combine::quiet)
        .expect("engine fit_discrete")
        .best_fit;
    assert_eq!(mp_fit_res.converged, eng_mp_fit.converged);
    assert_close("mp.fit.nll", mp_fit_res.nll, eng_mp_fit.nll, 1e-11, 1e-11);
    assert_serde_roundtrip_and_provenance(&mp_fit_res, "fit", Some(&expected_ws_sha));

    let mut bad_fix = BTreeMap::new();
    bad_fix.insert("nonexistent_param".to_string(), 1.0);
    let err_fix = fit(&binned, &FitOptions::default().with_fixed_map(bad_fix))
        .expect_err("unknown fixed parameter fails");
    assert_eq!(err_fix.kind(), "unknown_name");

    // 4. `asymptotic_limits` (binned + workspace: exact parity vs stats::limits_with / parametric)
    let lim_res =
        asymptotic_limits(&binned, &LimitsConfig::default()).expect("binned limits succeed");
    let eng_lim = limits_with(
        binned.inner(),
        &LimitsOptions::default(),
        &hep_combine::quiet,
    )
    .expect("engine limits");
    assert_close(
        "limits.observed",
        lim_res.observed.expect("observed limit"),
        eng_lim.observed.expect("engine observed limit"),
        1e-10,
        1e-10,
    );
    let exp_arr = [
        lim_res.expected.minus_2sigma.expect("-2s"),
        lim_res.expected.minus_1sigma.expect("-1s"),
        lim_res.expected.median.expect("median"),
        lim_res.expected.plus_1sigma.expect("+1s"),
        lim_res.expected.plus_2sigma.expect("+2s"),
    ];
    for (i, (&got, &want)) in exp_arr.iter().zip(&eng_lim.expected).enumerate() {
        assert_close(&format!("limits.expected[{i}]"), got, want, 1e-10, 1e-10);
    }
    assert_serde_roundtrip_and_provenance(&lim_res, "asymptotic_limits", Some(&expected_card_sha));

    let ws_lim_res = asymptotic_limits(&ws_simple, &LimitsConfig::default().with_blind(true))
        .expect("workspace blind limits succeed");
    let eng_ws_lim = asymptotic_limits_parametric(
        &ws_simple.compiled().model,
        &LimitsOptions::default().with_blind(true),
        &hep_combine::quiet,
    )
    .expect("engine ws limits");
    assert!(ws_lim_res.observed.is_none());
    assert_close(
        "ws.limits.median",
        ws_lim_res.expected.median.expect("ws median"),
        eng_ws_lim.expected[2],
        1e-10,
        1e-10,
    );
    assert_serde_roundtrip_and_provenance(&ws_lim_res, "asymptotic_limits", None);

    let err_cl = asymptotic_limits(&binned, &LimitsConfig::default().with_cl(1.5))
        .expect_err("cl > 1 fails");
    assert_eq!(err_cl.kind(), "schema");

    // 5. `significance` (binned observed + expected, and workspace: exact parity vs engine)
    let sig_res = significance(&binned, &SignificanceConfig::default())
        .expect("binned significance succeeds");
    let eng_sig = significance_with(
        binned.inner(),
        &SignificanceOptions::default(),
        &hep_combine::quiet,
    )
    .expect("engine significance");
    assert_close(
        "sig.Z",
        sig_res.significance,
        eng_sig.significance,
        1e-11,
        1e-11,
    );
    assert_close("sig.q0", sig_res.q0, eng_sig.q0, 1e-11, 1e-11);
    assert_close("sig.best_r", sig_res.best_r, eng_sig.best_r, 1e-11, 1e-11);
    assert_close("sig.pvalue", sig_res.pvalue, eng_sig.pvalue, 1e-11, 1e-11);
    assert_serde_roundtrip_and_provenance(&sig_res, "significance", Some(&expected_card_sha));

    let sig_exp = significance(
        &binned,
        &SignificanceConfig::default()
            .with_expected(true)
            .with_expect_signal(1.0),
    )
    .expect("expected significance succeeds");
    let eng_sig_exp = significance_with(
        binned.inner(),
        &SignificanceOptions::default()
            .with_expected(true)
            .with_expect_signal(1.0),
        &hep_combine::quiet,
    )
    .expect("engine expected significance");
    assert!(sig_exp.expected);
    assert_close(
        "sig_exp.Z",
        sig_exp.significance,
        eng_sig_exp.significance,
        1e-11,
        1e-11,
    );
    assert_serde_roundtrip_and_provenance(&sig_exp, "significance", Some(&expected_card_sha));

    let ws_sig = significance(&ws_simple, &SignificanceConfig::default())
        .expect("workspace significance succeeds");
    let eng_ws_sig = significance_parametric(
        &ws_simple.compiled().model,
        &SignificanceOptions::default(),
        &hep_combine::quiet,
    )
    .expect("engine ws significance");
    assert_close(
        "ws.sig.Z",
        ws_sig.significance,
        eng_ws_sig.significance,
        1e-11,
        1e-11,
    );
    assert_close("ws.sig.q0", ws_sig.q0, eng_ws_sig.q0, 1e-11, 1e-11);
    assert_serde_roundtrip_and_provenance(&ws_sig, "significance", None);

    // 6. `diagnostics` (exact parity vs engine `fit_diagnostics_options` + `zscore::zscores`)
    let diag_res = diagnostics(&binned, &DiagnosticsConfig::default().with_do95(true))
        .expect("diagnostics succeeds");
    let eng_diag = fit_diagnostics_options(
        binned.inner(),
        &FitDiagnosticsOptions {
            do95: true,
            ..FitDiagnosticsOptions::default()
        },
        &hep_combine::quiet,
    )
    .expect("engine diagnostics");
    let eng_z = zscore::zscores(&eng_diag, "fit_b").expect("engine zscores");
    let eng_sat: f64 = eng_z.rows.iter().map(|r| r.sat_chi2).sum();
    assert!(diag_res.fit_b.converged);
    assert_close(
        "diag.fit_b.nll",
        diag_res.fit_b.nll,
        eng_diag.fit_b.result.nll,
        1e-12,
        1e-12,
    );
    let diag_fs = diag_res.fit_s.as_ref().expect("fit_s present");
    let eng_fs = eng_diag.fit_s.as_ref().expect("engine fit_s present");
    assert!(diag_fs.converged);
    assert_close(
        "diag.fit_s.nll",
        diag_fs.nll,
        eng_fs.result.nll,
        1e-12,
        1e-12,
    );
    assert_eq!(diag_res.n_unmasked_bins, 2);
    assert_eq!(diag_res.n_masked_bins, 0);
    assert_close(
        "diag.saturated_chi2",
        diag_res.saturated_chi2.expect("finite sat_chi2"),
        eng_sat,
        1e-12,
        1e-12,
    );
    let r68 = diag_res.r_err_68.expect("r_err_68");
    assert_close(
        "diag.r_err_68[0]",
        r68[0],
        eng_diag.r_err_68_lo.unwrap(),
        1e-10,
        1e-10,
    );
    assert_close(
        "diag.r_err_68[1]",
        r68[1],
        eng_diag.r_err_68_hi.unwrap(),
        1e-10,
        1e-10,
    );
    let r95 = diag_res.r_err_95.expect("r_err_95");
    assert_close(
        "diag.r_err_95[0]",
        r95[0],
        eng_diag.r_err_95_lo.unwrap(),
        1e-10,
        1e-10,
    );
    assert_close(
        "diag.r_err_95[1]",
        r95[1],
        eng_diag.r_err_95_hi.unwrap(),
        1e-10,
        1e-10,
    );
    for (i, b) in diag_res.fit_b.bins.iter().enumerate() {
        assert_close(
            "diag.fit_b.total_yield",
            b.total[0].expect("total yield"),
            eng_diag.fit_b.yields.bins[i].total[0],
            1e-12,
            1e-12,
        );
        assert_close(
            "diag.fit_b.total_err",
            b.total[1].expect("total err"),
            eng_diag.fit_b.yields.bins[i].total[1],
            1e-12,
            1e-12,
        );
    }
    assert_serde_roundtrip_and_provenance(&diag_res, "diagnostics", Some(&expected_card_sha));

    // 7. `impacts` (exact parity vs engine `impacts` + UnknownName check)
    let imp_res = impacts(&binned, &ImpactsConfig::default()).expect("impacts succeeds");
    let eng_imp = engine_impacts(binned.inner(), 0.0, &[], None, &hep_combine::quiet)
        .expect("engine impacts");
    assert_eq!(imp_res.poi, eng_imp.poi);
    for k in 0..3 {
        assert_close(
            &format!("impacts.poi_fit[{k}]"),
            imp_res.poi_fit[k].expect("poi_fit finite"),
            eng_imp.poi_fit[k],
            1e-11,
            1e-11,
        );
    }
    assert_eq!(imp_res.params.len(), eng_imp.params.len());
    for (got, want) in imp_res.params.iter().zip(&eng_imp.params) {
        assert_eq!(got.name, want.name);
        assert_close(
            &format!("impacts.{}.impact", got.name),
            got.impact.expect("finite impact"),
            want.impact,
            1e-11,
            1e-11,
        );
        for k in 0..3 {
            assert_close(
                &format!("impacts.{}.fit[{k}]", got.name),
                got.fit[k].expect("fit finite"),
                want.fit[k],
                1e-11,
                1e-11,
            );
            assert_close(
                &format!("impacts.{}.poi_shifts[{k}]", got.name),
                got.poi_shifts[k].expect("shift finite"),
                want.r[k],
                1e-11,
                1e-11,
            );
        }
    }
    assert_serde_roundtrip_and_provenance(&imp_res, "impacts", Some(&expected_card_sha));

    let err_imp = impacts(
        &binned,
        &ImpactsConfig::default().with_nuisances(vec!["bogus_nuis".into()]),
    )
    .expect_err("unknown nuisance fails");
    assert_eq!(err_imp.kind(), "unknown_name");

    // 8. `profile_scan` (binned + workspace: exact parity vs engine)
    let scan_res = profile_scan(
        &binned,
        &ScanConfig::default()
            .with_points(9)
            .with_r_min(0.0)
            .with_r_max(3.0),
    )
    .expect("binned profile_scan succeeds");
    let mut m_scan = binned.inner().clone();
    let poi_idx = m_scan.primary_poi();
    m_scan.bounds[poi_idx] = (0.0, 3.0);
    let eng_md = multi_dim_fit(
        &m_scan,
        &MultiDimOptions::default()
            .with_algo(MultiDimAlgo::Grid)
            .with_parameters(vec!["r".into()])
            .with_points(9)
            .with_align_edges(true),
        &hep_combine::quiet,
    )
    .expect("engine multi_dim_fit");
    assert_eq!(scan_res.points.len(), 9);
    assert_close(
        "scan.best_nll",
        scan_res.best_nll,
        eng_md.best_nll,
        1e-11,
        1e-11,
    );
    let mut eng_pts: Vec<(f64, f64)> = eng_md
        .points
        .iter()
        .skip(1)
        .map(|p| (p.poi_values[0], 2.0 * p.delta_nll))
        .collect();
    eng_pts.sort_by(|a, b| a.0.total_cmp(&b.0));
    for (i, (got, (want_x, want_td))) in scan_res.points.iter().zip(&eng_pts).enumerate() {
        assert_close(
            &format!("scan.pt[{i}].x"),
            got.poi_val,
            *want_x,
            1e-12,
            1e-12,
        );
        assert_close(
            &format!("scan.pt[{i}].2dnll"),
            got.two_delta_nll.expect("finite 2dnll"),
            *want_td,
            1e-10,
            1e-10,
        );
    }
    assert_serde_roundtrip_and_provenance(&scan_res, "profile_scan", Some(&expected_card_sha));

    let ws_scan = profile_scan(
        &ws_simple,
        &ScanConfig::default()
            .with_points(7)
            .with_r_min(0.0)
            .with_r_max(3.0),
    )
    .expect("workspace profile_scan succeeds");
    let ws_grid: Vec<f64> = (0..7).map(|i| 3.0 * (i as f64) / 6.0).collect();
    let eng_ws_scan = profile_nll_1d_parametric(
        &ws_simple.compiled().model,
        "r",
        &ws_grid,
        &[],
        &hep_combine::quiet,
    )
    .expect("engine ws profile scan");
    assert_eq!(ws_scan.points.len(), 7);
    for (i, (got, &(want_x, want_td, _))) in ws_scan.points.iter().zip(&eng_ws_scan).enumerate() {
        assert_close(
            &format!("ws.scan.pt[{i}].x"),
            got.poi_val,
            want_x,
            1e-12,
            1e-12,
        );
        assert_close(
            &format!("ws.scan.pt[{i}].2dnll"),
            got.two_delta_nll.expect("finite 2dnll"),
            want_td,
            1e-10,
            1e-10,
        );
    }
    assert_serde_roundtrip_and_provenance(&ws_scan, "profile_scan", None);

    // 9. `envelope_scan` (exact parity vs engine `profile_envelope_1d` + Unsupported on non-MultiPdf)
    let env_res = envelope_scan(
        &ws_multipdf,
        &EnvelopeConfig::default()
            .with_n_points(7)
            .with_min_val(-1.0)
            .with_max_val(3.0)
            .with_strategy(ApiEnvelopeStrategy::Auto),
    )
    .expect("envelope_scan succeeds on t2w_parametric_ws.root");
    let env_grid: Vec<f64> = (0..7).map(|i| -1.0 + 4.0 * (i as f64) / 6.0).collect();
    let eng_env = profile_envelope_1d(
        &eng_dm,
        &env_res.poi,
        &env_grid,
        &[],
        EnvelopeStrategy::Auto,
        &hep_combine::quiet,
    )
    .expect("engine profile_envelope_1d");
    assert_eq!(env_res.points.len(), 7);
    assert_eq!(env_res.best_combo, eng_env.best_fit.best_combo);
    assert_close(
        "env.penalized_nll",
        env_res.penalized_nll,
        eng_env.best_fit.penalized_nll,
        1e-10,
        1e-10,
    );
    for (i, (got, want)) in env_res.points.iter().zip(&eng_env.points).enumerate() {
        assert_close(
            &format!("env.pt[{i}].delta_2nll"),
            got.delta_2nll.expect("finite delta_2nll"),
            want.delta_2nll,
            1e-10,
            1e-10,
        );
        assert_eq!(got.winning_combo, want.winning_combo);
    }
    assert_serde_roundtrip_and_provenance(&env_res, "envelope_scan", Some(&expected_ws_sha));

    let inline_no_mp = WorkspaceModel::from_toml(SIMPLE_WS_TOML, &WorkspaceLoadOptions::default())
        .expect("inline TOML workspace compiles");
    let err_env = envelope_scan(&inline_no_mp, &EnvelopeConfig::default())
        .expect_err("envelope_scan on non-MultiPdf workspace must fail");
    assert_eq!(err_env.kind(), "unsupported");

    // 10. `goodness_of_fit` (saturated, KS, and AD: exact deterministic parity vs engine)
    for algo in [
        ApiGofAlgorithm::Saturated,
        ApiGofAlgorithm::Ks,
        ApiGofAlgorithm::Ad,
    ] {
        let gof_res = goodness_of_fit(
            &binned,
            &GofConfig::default()
                .with_algorithm(algo)
                .with_toys(12)
                .with_seed(7)
                .with_toy_mode(ApiToyMode::Frequentist)
                .with_mass(125.0),
        )
        .expect("goodness_of_fit succeeds");
        let eng_gof = match algo {
            ApiGofAlgorithm::Saturated => {
                hep_combine::combine_cli::saturated_gof(binned.inner(), 12, 7, 125.0)
                    .expect("engine saturated_gof")
            }
            ApiGofAlgorithm::Ks | ApiGofAlgorithm::Ad => {
                let g_algo = match algo {
                    ApiGofAlgorithm::Ks => GofAlgorithm::KolmogorovSmirnov,
                    ApiGofAlgorithm::Ad => GofAlgorithm::AndersonDarling,
                    _ => unreachable!(),
                };
                run_gof_extra(
                    binned.inner(),
                    g_algo,
                    &GofExtraOptions {
                        n_toys: 12,
                        seed: 7,
                        toy_mode: ToyMode::Frequentist,
                        fixed_r: None,
                        fit_toys: true,
                        mass: 125.0,
                        ..GofExtraOptions::default()
                    },
                    &hep_combine::quiet,
                )
                .expect("engine gof_extra")
                .to_gof_summary()
            }
            _ => unreachable!(),
        };
        assert_eq!(gof_res.n_toys, eng_gof.toys.len());
        assert_close("gof.observed", gof_res.observed, eng_gof.obs, 1e-12, 1e-12);
        assert_close(
            "gof.p_value",
            gof_res.p_value.expect("p_value"),
            eng_gof.p_value.expect("engine p_value"),
            1e-12,
            1e-12,
        );
        assert_serde_roundtrip_and_provenance(
            &gof_res,
            "goodness_of_fit",
            Some(&expected_card_sha),
        );
    }

    // 11. `hybrid_limits` (exact deterministic parity vs engine `hybrid_new_limit`)
    let hyb_res = hybrid_limits(
        &binned,
        &HybridConfig::default()
            .with_test_stat(ApiTestStat::Lhc)
            .with_toy_mode(ApiToyMode::Frequentist)
            .with_rule(ApiLimitRule::Cls)
            .with_cl(0.95)
            .with_toys_per_point(30)
            .with_seed(42)
            .with_r_abs_acc(0.0)
            .with_r_rel_acc(0.15)
            .with_cls_acc(0.05)
            .with_expected_quantiles(vec![0.5])
            .with_r_min(0.0)
            .with_r_max(10.0)
            .with_max_iters(12),
    )
    .expect("hybrid_limits succeeds");
    let eng_hyb = hybrid_new_limit(
        binned.inner(),
        &HybridNewOptions::default()
            .with_test_stat(TestStatKind::Lhc)
            .with_toy_mode(ToyMode::Frequentist)
            .with_rule(HybridRule::Cls)
            .with_cl(0.95)
            .with_toys_per_point(30)
            .with_seed(42)
            .with_r_abs_acc(0.0)
            .with_r_rel_acc(0.15)
            .with_cls_acc(0.05)
            .with_expected_quantiles(vec![0.5])
            .with_r_min(0.0)
            .with_r_max(10.0)
            .with_max_iters(12),
        &hep_combine::quiet,
    )
    .expect("engine hybrid_new_limit");
    assert_close(
        "hybrid.observed",
        hyb_res.observed.expect("hybrid observed finite"),
        eng_hyb.observed,
        1e-12,
        1e-12,
    );
    assert_close(
        "hybrid.observed_err",
        hyb_res.observed_err.expect("hybrid observed_err finite"),
        eng_hyb.observed_err,
        1e-12,
        1e-12,
    );
    assert_eq!(hyb_res.expected.len(), eng_hyb.expected.len());
    assert_close(
        "hybrid.expected[0].limit",
        hyb_res.expected[0].limit.expect("hybrid median finite"),
        eng_hyb.expected[0].1,
        1e-12,
        1e-12,
    );
    assert_eq!(hyb_res.grid_points.len(), eng_hyb.grid.points.len());
    assert_serde_roundtrip_and_provenance(&hyb_res, "hybrid_limits", Some(&expected_card_sha));

    // 12. `export_pyhf`
    let pyhf_json = export_pyhf(&binned).expect("export_pyhf succeeds");
    let pyhf_val: Value = serde_json::from_str(&pyhf_json).expect("valid pyhf JSON");
    assert_eq!(pyhf_val["version"], "1.0.0");
    let reimported = import_pyhf_json(&pyhf_json).expect("exported pyhf JSON re-imports cleanly");
    assert_eq!(reimported.bins.len(), binned.n_bins());

    let _ = std::fs::remove_dir_all(&dir);
}

// ============================================================================
// 4. CI-Verified README CLI Recipe Suite (`REV-UX-15`)
// ============================================================================

fn run_cli(args: &[&str]) -> (String, String) {
    let bin = env!("CARGO_BIN_EXE_hep-combine");
    let output = Command::new(bin)
        .args(args)
        .output()
        .unwrap_or_else(|e| panic!("failed to execute {bin} {args:?}: {e}"));
    let stdout = String::from_utf8_lossy(&output.stdout).into_owned();
    let stderr = String::from_utf8_lossy(&output.stderr).into_owned();
    assert!(
        output.status.success(),
        "command `hep-combine {}` failed (status {:?})\n--- stdout ---\n{stdout}\n--- stderr ---\n{stderr}",
        args.join(" "),
        output.status.code()
    );
    (stdout, stderr)
}

#[test]
fn ci_verified_readme_recipes_cli_smoke() {
    let dir = scratch_dir("readme_recipes");
    let card_path = dir.join("card.txt");
    std::fs::write(&card_path, CLEAN_CARD).unwrap();
    let card_str = card_path.to_str().unwrap();
    let card_sha = sha256_hex(CLEAN_CARD.as_bytes());

    // 1. `--version`
    let (out, _) = run_cli(&["--version"]);
    assert!(
        out.contains(env!("CARGO_PKG_VERSION")),
        "--version should report crate version, got: {out}"
    );

    // 2. `quirks` & `quirks --json`
    let (out, _) = run_cli(&["quirks"]);
    assert!(out.contains("Q003") && out.contains("Q012"));
    let (out_json, _) = run_cli(&["quirks", "--json"]);
    let quirks_val: Value = serde_json::from_str(&out_json).expect("valid quirks JSON");
    assert!(quirks_val.as_array().is_some_and(|a| a.len() >= 7));

    // 3. `migrate` & `migrate --json`
    let (out, _) = run_cli(&["migrate"]);
    assert!(out.contains("Migration Cheat-Sheet"));
    assert!(out.contains("--quirks"));
    assert!(out.contains("--provenance"));
    let (mig_json, _) = run_cli(&["migrate", "--json"]);
    let mig_val: Value = serde_json::from_str(&mig_json).expect("valid migrate JSON");
    assert_eq!(mig_val["version"], env!("CARGO_PKG_VERSION"));
    assert!(mig_val["commands"]
        .as_array()
        .is_some_and(|a| !a.is_empty()));

    // 4. `summary`
    let (out, _) = run_cli(&["summary", card_str]);
    assert!(out.contains("2 bins") || out.contains("bins"));

    // 5. `lint`
    let (out, _) = run_cli(&["lint", card_str]);
    assert!(out.contains("no findings"));

    // 6. `validate`
    let (val_out, _) = run_cli(&["validate", card_str]);
    assert!(
        val_out.contains("Validation results") || val_out.contains("hep-combine checks"),
        "validate output should include validation report, got: {val_out}"
    );

    // 7. `fit --json ... --provenance`
    let fit_json_path = dir.join("fit.json");
    let (out, _) = run_cli(&[
        "fit",
        card_str,
        "--json",
        fit_json_path.to_str().unwrap(),
        "--provenance",
    ]);
    assert!(out.contains(&card_sha));
    let fit_val: Value =
        serde_json::from_str(&std::fs::read_to_string(&fit_json_path).unwrap()).unwrap();
    assert_eq!(fit_val["converged"], true);
    assert_eq!(fit_val["provenance"]["command"], "fit");
    assert_eq!(fit_val["provenance"]["input_sha256"], card_sha);
    assert_eq!(
        fit_val["provenance"]["crate_version"],
        env!("CARGO_PKG_VERSION")
    );

    // 8. `diagnostics --out ... --no-plots`
    let diag_dir = dir.join("diag");
    let _ = run_cli(&[
        "diagnostics",
        card_str,
        "--out",
        diag_dir.to_str().unwrap(),
        "--no-plots",
    ]);
    assert!(diag_dir.join("diagnostics.json").exists());
    assert!(diag_dir.join("fitDiagnosticsCSV.csv").exists());
    assert!(diag_dir.join("zscores.txt").exists());

    // 9. `impacts --out ...`
    let imp_dir = dir.join("impacts");
    let _ = run_cli(&["impacts", card_str, "--out", imp_dir.to_str().unwrap()]);
    assert!(imp_dir.join("impacts.json").exists());

    // 10. `limits --json ... --provenance`
    let lim_json_path = dir.join("limits.json");
    let (out, _) = run_cli(&[
        "limits",
        card_str,
        "--json",
        lim_json_path.to_str().unwrap(),
        "--provenance",
    ]);
    assert!(out.contains(&card_sha));
    let lim_val: Value =
        serde_json::from_str(&std::fs::read_to_string(&lim_json_path).unwrap()).unwrap();
    let lim_entry = &lim_val["card"];
    assert!(lim_entry["exp0"].as_f64().is_some_and(|v| v > 0.0));
    assert_eq!(lim_entry["provenance"]["command"], "limits");
    assert_eq!(lim_entry["provenance"]["input_sha256"], card_sha);

    // 11. `significance --expected --json ... --provenance`
    let sig_json_path = dir.join("sig.json");
    let (out, _) = run_cli(&[
        "significance",
        card_str,
        "--expected",
        "--json",
        sig_json_path.to_str().unwrap(),
        "--provenance",
    ]);
    assert!(out.contains(&card_sha));
    let sig_val: Value =
        serde_json::from_str(&std::fs::read_to_string(&sig_json_path).unwrap()).unwrap();
    let sig_entry = &sig_val["card"];
    assert!(sig_entry["significance"].as_f64().is_some_and(|v| v > 0.0));
    assert_eq!(sig_entry["provenance"]["command"], "significance");
    assert_eq!(sig_entry["provenance"]["input_sha256"], card_sha);

    // 12. `scan --points 8 --json ...`
    let scan_json_path = dir.join("scan.json");
    let _ = run_cli(&[
        "scan",
        card_str,
        "--points",
        "8",
        "--json",
        scan_json_path.to_str().unwrap(),
    ]);
    assert!(scan_json_path.exists());

    // 13. `pulls`
    let (out, _) = run_cli(&["pulls", card_str]);
    assert!(out.contains("lumi") || out.contains("jes"));

    // 14. `hs3 --to-hs3 ... --to-pyhf ...`
    let hs3_out = dir.join("model.hs3.json");
    let pyhf_out = dir.join("model.pyhf.json");
    let _ = run_cli(&[
        "hs3",
        card_str,
        "--to-hs3",
        hs3_out.to_str().unwrap(),
        "--to-pyhf",
        pyhf_out.to_str().unwrap(),
    ]);
    assert!(hs3_out.exists());
    assert!(pyhf_out.exists());

    let _ = std::fs::remove_dir_all(&dir);
}
