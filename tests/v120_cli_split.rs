//! Integration tests for the `v1.2.0` `combine_cli` module decomposition (`REV-ARCH-09`),
//! unified `ProfileableLikelihood` CLI dispatch for `AsymptoticLimits` & `Significance`,
//! typed parameter-selector error mapping (`SelectorFlag` / `SelectorFlagError`), and
//! preservation of 100% of `hep_combine::combine_cli::*` public exports.

mod common;
use common::assert_close;

use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::sync::atomic::{AtomicUsize, Ordering};

use hep_combine::combine_cli::{
    self, detect_binned_json, ensure_primary_poi, has_floating_discrete,
    hybrid_new_expected_search, is_workspace_or_parametric_path, main as combine_main,
    materialize_locked, run as combine_run, run_with_args, runaway_scan, saturated_gof,
    BinnedJsonKind, HybridExpectedResult, SelectorFlag, SelectorFlagError,
};
use hep_combine::discrete::DiscreteModel;
use hep_combine::fit::fit;
use hep_combine::likelihood::{asymptotic_limits_generic, significance_generic};
use hep_combine::model::Model;
use hep_combine::parametric::ParametricModel;
use hep_combine::stats::{LimitRule, LimitsOptions, SignificanceOptions};
use hep_combine::toys::HybridNewOptions;
use hep_combine::workspace::{self, CompileOptions};
use hep_root::columns::Kind;
use hep_root::{LocalFile, RootFile};

const BIN: &str = env!("CARGO_BIN_EXE_hep-combine");
static SEQ: AtomicUsize = AtomicUsize::new(0);

struct Scratch(PathBuf);

impl Scratch {
    fn new(tag: &str) -> Self {
        let id = SEQ.fetch_add(1, Ordering::Relaxed);
        let dir = PathBuf::from(env!("CARGO_TARGET_TMPDIR"))
            .join(format!("v120-cli-split-{tag}-{}-{id}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("create scratch dir");
        Self(dir)
    }

    fn path(&self, name: &str) -> PathBuf {
        self.0.join(name)
    }

    fn write(&self, name: &str, text: &str) -> PathBuf {
        let p = self.path(name);
        std::fs::write(&p, text).expect("write fixture");
        p
    }

    fn open(&self, name: &str) -> RootFile<LocalFile> {
        let p = self.path(name);
        assert!(p.is_file(), "expected ROOT output {}", p.display());
        RootFile::open(LocalFile::open(&p).expect("open file")).expect("open RootFile")
    }

    fn files(&self) -> Vec<String> {
        let mut names: Vec<String> = std::fs::read_dir(&self.0)
            .expect("read_dir")
            .flatten()
            .map(|e| e.file_name().to_string_lossy().into_owned())
            .collect();
        names.sort();
        names
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn wave3_fixture(name: &str) -> String {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/vectors/wave3")
        .join(name)
        .to_string_lossy()
        .into_owned()
}

fn run_bin(dir: &Scratch, args: &[&str]) -> Output {
    Command::new(BIN)
        .current_dir(&dir.0)
        .args(args)
        .output()
        .expect("run hep-combine binary")
}

fn run_ok(dir: &Scratch, args: &[&str]) -> (String, String) {
    let out = run_bin(dir, args);
    let stdout = String::from_utf8_lossy(&out.stdout).into_owned();
    let stderr = String::from_utf8_lossy(&out.stderr).into_owned();
    assert!(
        out.status.success(),
        "expected success for {args:?}, got {:?}\nstdout:\n{stdout}\nstderr:\n{stderr}",
        out.status.code()
    );
    (stdout, stderr)
}

fn run_err(dir: &Scratch, args: &[&str]) -> (Option<i32>, String, String) {
    let out = run_bin(dir, args);
    let stdout = String::from_utf8_lossy(&out.stdout).into_owned();
    let stderr = String::from_utf8_lossy(&out.stderr).into_owned();
    assert!(
        !out.status.success(),
        "expected failure for {args:?}, got exit 0\nstdout:\n{stdout}\nstderr:\n{stderr}"
    );
    (out.status.code(), stdout, stderr)
}

fn column_f64(file: &RootFile<LocalFile>, tree: &str, branch: &str) -> Vec<f64> {
    let t = file
        .tree(tree)
        .unwrap_or_else(|e| panic!("tree {tree}: {e}"));
    let b = t
        .branch(branch)
        .unwrap_or_else(|| panic!("{tree} has no branch {branch}"));
    let v = file
        .read_range(b, 0, t.entries)
        .unwrap_or_else(|e| panic!("read {tree}.{branch}: {e}"));
    match v.kind {
        Kind::F64 => v
            .bytes
            .chunks_exact(8)
            .map(|c| f64::from_le_bytes(c.try_into().unwrap()))
            .collect(),
        Kind::F32 => v
            .bytes
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes(c.try_into().unwrap()) as f64)
            .collect(),
        Kind::I32 => v
            .bytes
            .chunks_exact(4)
            .map(|c| i32::from_le_bytes(c.try_into().unwrap()) as f64)
            .collect(),
        other => panic!("unexpected column kind {other:?} for {tree}.{branch}"),
    }
}

fn branch_names(file: &RootFile<LocalFile>, tree: &str) -> Vec<String> {
    file.tree(tree)
        .unwrap_or_else(|e| panic!("tree {tree}: {e}"))
        .branches
        .iter()
        .map(|b| b.name.clone())
        .collect()
}

const COUNTING_CARD: &str = "\
imax 1
jmax 1
kmax *
------------
bin          bin1
observation  14
------------
bin          bin1    bin1
process      sig     bkg
process      0       1
rate         3.0     5.0
------------
lumi    lnN  1.05    1.05
bkgsys  lnN  -       1.10
";

const LNU_CARD: &str = "\
imax 1
jmax 1
kmax *
------------
bin          bin1
observation  12
------------
bin          bin1    bin1
process      sig     bkg
process      0       1
rate         3.0     5.0
------------
bkgsys  lnN  -       1.10
flatbg  lnU  -       1.50
";

// ============================================================================
// 1. All Public `hep_combine::combine_cli::*` Exports Intact
// ============================================================================

#[test]
fn public_api_exports_intact() {
    let dir = Scratch::new("pub-exports");
    let card_path = dir.write("count.txt", COUNTING_CARD);
    let card = hep_combine::read(card_path.to_str().unwrap()).expect("read card");
    let model = Model::new(&card, None).expect("build model");

    // 1. `detect_binned_json` & `BinnedJsonKind`
    let pyhf_path = dir.write(
        "pyhf.json",
        r#"{"channels":[],"observations":[],"measurements":[],"version":"1.0.0"}"#,
    );
    assert_eq!(detect_binned_json(&pyhf_path), Some(BinnedJsonKind::Pyhf));
    let hs3_path = dir.write(
        "binned.hs3",
        r#"{"distributions":[{"name":"ch1","type":"histfactory_dist"}]}"#,
    );
    assert_eq!(
        detect_binned_json(&hs3_path),
        Some(BinnedJsonKind::BinnedHs3)
    );
    assert_eq!(detect_binned_json(&card_path), None);

    // 2. `is_workspace_or_parametric_path`
    assert!(!is_workspace_or_parametric_path(&card_path));
    assert!(!is_workspace_or_parametric_path(&pyhf_path));
    assert!(is_workspace_or_parametric_path(Path::new(&wave3_fixture(
        "t2w_parametric_ws.root"
    ))));
    assert!(is_workspace_or_parametric_path(Path::new(&wave3_fixture(
        "hgg_multipdf_ws.root"
    ))));

    // 3. `ensure_primary_poi`, `has_floating_discrete`, `materialize_locked`
    let mut pm = ParametricModel::new();
    pm.add_param("r", 1.0, (0.0, 10.0)).expect("add_param");
    assert!(pm.pois.is_empty());
    ensure_primary_poi(&mut pm);
    assert_eq!(pm.pois, vec![0]);

    let ws_disc = workspace::load_and_compile(
        Path::new(&wave3_fixture("hgg_multipdf_ws.root")),
        None,
        &CompileOptions::default(),
        &hep_combine::quiet,
    )
    .expect("compile multipdf workspace");
    let dm = DiscreteModel::from_compiled(&ws_disc).expect("build DiscreteModel");
    assert!(has_floating_discrete(&dm));
    let mat = materialize_locked(&dm).expect("materialize_locked");
    assert!(!mat.names.is_empty());

    // 4. `runaway_scan` & `saturated_gof`
    let fit_res = fit(&model, &[], None, &hep_combine::quiet).expect("fit model");
    assert!(runaway_scan(&model, &[], &fit_res).is_none());
    let gof = saturated_gof(&model, 5, 42, 125.0).expect("saturated_gof");
    assert!(gof.obs.is_finite());
    assert_eq!(gof.toys.len(), 5);

    // 5. `hybrid_new_expected_search` & `HybridExpectedResult`
    let hn_opts = HybridNewOptions::default()
        .with_toys_per_point(20)
        .with_seed(77)
        .with_max_iters(4)
        .with_r_min(0.0)
        .with_r_max(20.0);
    let hn_res: HybridExpectedResult =
        hybrid_new_expected_search(&model, &hn_opts, &[0.5], &hep_combine::quiet)
            .expect("hybrid_new_expected_search");
    assert_eq!(hn_res.expected.len(), 1);
    assert!(hn_res.expected[0].1.is_finite() && hn_res.expected[0].1 > 0.0);

    // 6. Entry points `main`, `run`, `run_with_args`
    let list_args = vec!["--quirks".to_string(), "list".to_string()];
    assert_eq!(combine_main(&list_args), Ok(0));
    assert_eq!(combine_run(&list_args), Ok(0));
    assert_eq!(run_with_args(&["-h", "-M", "AsymptoticLimits"]), Ok(0));
    assert_eq!(combine_cli::run_with_args(&["--quirk", "list"]), Ok(0));

    // 7. Typed selector error types (`SelectorFlag` & `SelectorFlagError`)
    let flag_cases = [
        (SelectorFlag::SetParameterRanges, "--setParameterRanges"),
        (SelectorFlag::SetParameters, "--setParameters"),
        (SelectorFlag::RedefineSignalPois, "--redefineSignalPOIs"),
        (SelectorFlag::FloatParameters, "--floatParameters"),
        (SelectorFlag::FreezeParameters, "--freezeParameters"),
        (SelectorFlag::TrackParameters, "--trackParameters"),
        (SelectorFlag::TrackErrors, "--trackErrors"),
    ];
    for (flag, expected_str) in flag_cases {
        assert_eq!(flag.as_str(), expected_str);
        let err = SelectorFlagError::UnknownParameter {
            flag,
            name: "ghost".to_string(),
        };
        assert_eq!(
            err.to_string(),
            format!("{expected_str}: no parameter ghost")
        );
        let _: &dyn std::error::Error = &err;
    }
}

// ============================================================================
// 2. Unified `AsymptoticLimits` Dispatch (Binned + Parametric + Discrete)
// ============================================================================

#[test]
fn unified_asymptotic_limits_binned_parametric_and_discrete() {
    let dir = Scratch::new("unified-limits");
    let card_path = dir.write("count.txt", COUNTING_CARD);
    let card_s = card_path.to_str().unwrap();

    // --- (a) Binned datacard: `--nam` prefix matching + `--quirks strict|safe` on `--rule Pmu` ---
    let (out_b, _) = run_ok(
        &dir,
        &[
            "combine",
            "-M",
            "AsymptoticLimits",
            card_s,
            "--nam",
            "BinnedLim",
        ],
    );
    assert!(out_b.contains("Observed Limit: r <"), "{out_b}");
    let f_b = dir.open("hepCombineBinnedLim.AsymptoticLimits.mH120.root");
    let lim_b = column_f64(&f_b, "limit", "limit");
    let q_b = column_f64(&f_b, "limit", "quantileExpected");
    assert_eq!(lim_b.len(), 6);
    assert_eq!(q_b.last().copied(), Some(-1.0));
    assert!(lim_b[..5].windows(2).all(|w| w[0] < w[1]), "{lim_b:?}");

    // Strict vs safe `Q003` on binned `--rule Pmu --run blind`
    let (_, err_b_strict) = run_ok(
        &dir,
        &[
            "combine",
            "-M",
            "AsymptoticLimits",
            card_s,
            "--run",
            "blind",
            "--rule",
            "Pmu",
            "--quirks",
            "strict",
            "--nam",
            "BinnedPmuStrict",
        ],
    );
    assert_eq!(
        err_b_strict.matches("[quirk Q003]").count(),
        1,
        "expected deduplicated [quirk Q003]: {err_b_strict}"
    );
    let lim_b_strict = column_f64(
        &dir.open("hepCombineBinnedPmuStrict.AsymptoticLimits.mH120.root"),
        "limit",
        "limit",
    );
    assert!(
        lim_b_strict[0] > 0.0,
        "strict Q003 keeps positive -2sigma Pmu limit: {lim_b_strict:?}"
    );

    let (_, err_b_safe) = run_ok(
        &dir,
        &[
            "combine",
            "-M",
            "AsymptoticLimits",
            card_s,
            "--run",
            "blind",
            "--rule",
            "Pmu",
            "--quirks",
            "safe",
            "--nam",
            "BinnedPmuSafe",
        ],
    );
    assert!(
        !err_b_safe.contains("[quirk Q003]"),
        "safe mode must not emit Q003 strict quirk: {err_b_safe}"
    );
    let lim_b_safe = column_f64(
        &dir.open("hepCombineBinnedPmuSafe.AsymptoticLimits.mH120.root"),
        "limit",
        "limit",
    );
    assert_eq!(lim_b_safe[0], 0.0, "safe mode clamps -2sigma Pmu to 0.0");
    assert_close(
        lim_b_strict[2],
        lim_b_safe[2],
        1e-6,
        1e-6,
        "binned Pmu median strict vs safe",
    );

    // --- (b) Parametric ROOT workspace (`t2w_parametric_ws.root`) ---
    let param_ws = wave3_fixture("t2w_parametric_ws.root");
    let (out_p, _) = run_ok(
        &dir,
        &[
            "combine",
            "-M",
            "AsymptoticLimits",
            &param_ws,
            "--nam",
            "ParamLim",
        ],
    );
    assert!(out_p.contains("Observed Limit:"), "{out_p}");
    let f_p = dir.open("hepCombineParamLim.AsymptoticLimits.mH120.root");
    let lim_p = column_f64(&f_p, "limit", "limit");
    assert_eq!(lim_p.len(), 6);
    assert!(lim_p[..5].windows(2).all(|w| w[0] < w[1]), "{lim_p:?}");

    // Cross-check against direct `likelihood::asymptotic_limits_generic` on compiled ParametricModel
    let compiled_p = workspace::load_and_compile(
        Path::new(&param_ws),
        None,
        &CompileOptions::default(),
        &hep_combine::quiet,
    )
    .expect("compile parametric ws");
    let ref_p = asymptotic_limits_generic(
        &compiled_p.model,
        &LimitsOptions::default(),
        &hep_combine::quiet,
    )
    .expect("direct asymptotic_limits_generic");
    for (i, (&actual, &expected)) in lim_p.iter().zip(&ref_p.expected).enumerate() {
        assert_close(actual, expected, 1e-4, 1e-4, &format!("param exp[{i}]"));
    }
    assert_close(lim_p[5], ref_p.observed.unwrap(), 1e-4, 1e-4, "param obs");

    // Unified `--rule Pmu --quirks strict|safe` on parametric workspace
    let (_, err_p_strict) = run_ok(
        &dir,
        &[
            "combine",
            "-M",
            "AsymptoticLimits",
            &param_ws,
            "--run",
            "blind",
            "--rule",
            "Pmu",
            "--quirks",
            "strict",
            "--nam",
            "ParamPmuStrict",
        ],
    );
    assert_eq!(
        err_p_strict.matches("[quirk Q003]").count(),
        1,
        "{err_p_strict}"
    );
    let lim_p_strict = column_f64(
        &dir.open("hepCombineParamPmuStrict.AsymptoticLimits.mH120.root"),
        "limit",
        "limit",
    );
    assert!(lim_p_strict[0] > 0.0, "{lim_p_strict:?}");

    let (_, err_p_safe) = run_ok(
        &dir,
        &[
            "combine",
            "-M",
            "AsymptoticLimits",
            &param_ws,
            "--run",
            "blind",
            "--rule",
            "Pmu",
            "--quirks",
            "safe",
            "--nam",
            "ParamPmuSafe",
        ],
    );
    assert!(!err_p_safe.contains("[quirk Q003]"), "{err_p_safe}");
    let lim_p_safe = column_f64(
        &dir.open("hepCombineParamPmuSafe.AsymptoticLimits.mH120.root"),
        "limit",
        "limit",
    );
    assert_eq!(
        lim_p_safe[0], 0.0,
        "parametric safe Pmu -2sigma must be 0.0"
    );
    assert_close(
        lim_p_strict[2],
        lim_p_safe[2],
        1e-5,
        1e-5,
        "param Pmu median strict vs safe",
    );

    // Unified `--singlePoint` on parametric workspace (now enabled via ProfileableLikelihood!)
    let (out_sp, _) = run_ok(
        &dir,
        &[
            "combine",
            "-M",
            "AsymptoticLimits",
            &param_ws,
            "--singlePoint",
            "1.5",
            "--nam",
            "ParamSP",
        ],
    );
    assert!(out_sp.contains("Single point"), "{out_sp}");
    let sp_grid = dir.path("hepCombineParamSP.AsymptoticLimits.mH120.root.grid.json");
    assert!(
        sp_grid.is_file(),
        "expected companion .grid.json for parametric --singlePoint"
    );
    let sp_json: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(&sp_grid).unwrap()).unwrap();
    assert!(sp_json["cls"].as_f64().unwrap().is_finite());

    // --- (c) Discrete-profiling RooMultiPdf workspace (`hgg_multipdf_ws.root`) ---
    let disc_ws = wave3_fixture("hgg_multipdf_ws.root");
    let (out_d, err_d_strict) = run_ok(
        &dir,
        &[
            "combine",
            "-M",
            "AsymptoticLimits",
            &disc_ws,
            "--run",
            "blind",
            "--rule",
            "Pmu",
            "--quirks",
            "strict",
            "--nam",
            "DiscPmuStrict",
        ],
    );
    assert!(out_d.contains("AsymptoticLimits ( Pmu )"), "{out_d}");
    assert_eq!(
        err_d_strict.matches("[quirk Q003]").count(),
        1,
        "{err_d_strict}"
    );
    let f_ds = dir.open("hepCombineDiscPmuStrict.AsymptoticLimits.mH120.root");
    let lim_d_strict = column_f64(&f_ds, "limit", "limit");
    assert_eq!(lim_d_strict.len(), 5);
    assert!(
        lim_d_strict[0] > 0.0,
        "discrete strict Pmu -2sigma should be > 0: {lim_d_strict:?}"
    );
    assert!(
        branch_names(&f_ds, "limit")
            .iter()
            .any(|b| b.contains("pdfindex") || b.contains("pdf_index")),
        "expected discrete index branch in limit tree: {:?}",
        branch_names(&f_ds, "limit")
    );

    let (_, err_d_safe) = run_ok(
        &dir,
        &[
            "combine",
            "-M",
            "AsymptoticLimits",
            &disc_ws,
            "--run",
            "blind",
            "--rule",
            "Pmu",
            "--quirks",
            "safe",
            "--nam",
            "DiscPmuSafe",
        ],
    );
    assert!(!err_d_safe.contains("[quirk Q003]"), "{err_d_safe}");
    let lim_d_safe = column_f64(
        &dir.open("hepCombineDiscPmuSafe.AsymptoticLimits.mH120.root"),
        "limit",
        "limit",
    );
    assert_eq!(lim_d_safe[0], 0.0, "discrete safe Pmu -2sigma must be 0.0");
    assert_close(
        lim_d_strict[2],
        lim_d_safe[2],
        1e-4,
        1e-4,
        "discrete Pmu median strict vs safe",
    );

    // Cross-check discrete safe Pmu against direct `asymptotic_limits_generic` on `DiscreteModel`
    let mut compiled_d = workspace::load_and_compile(
        Path::new(&disc_ws),
        None,
        &CompileOptions::default(),
        &hep_combine::quiet,
    )
    .expect("compile multipdf ws");
    ensure_primary_poi(&mut compiled_d.model);
    let dm = DiscreteModel::from_compiled(&compiled_d).expect("DiscreteModel");
    let ref_d = asymptotic_limits_generic(
        &dm,
        &LimitsOptions::default()
            .with_blind(true)
            .with_rule(LimitRule::Pmu)
            .with_legacy_pmu_compat(false),
        &hep_combine::quiet,
    )
    .expect("direct discrete asymptotic_limits_generic");
    for (i, (&actual, &expected)) in lim_d_safe.iter().zip(&ref_d.expected).enumerate() {
        assert_close(
            actual,
            expected,
            1e-4,
            1e-4,
            &format!("discrete Pmu safe exp[{i}]"),
        );
    }
}

// ============================================================================
// 3. Unified `Significance` Dispatch (Binned + Parametric + Discrete)
// ============================================================================

#[test]
fn unified_significance_binned_parametric_and_discrete() {
    let dir = Scratch::new("unified-sig");
    let card_path = dir.write("count.txt", COUNTING_CARD);
    let card_s = card_path.to_str().unwrap();

    // --- (a) Binned datacard with `--nam` prefix matching ---
    let (out_b, _) = run_ok(
        &dir,
        &[
            "combine",
            "-M",
            "Significance",
            card_s,
            "--nam",
            "BinnedSig",
        ],
    );
    assert!(out_b.contains("Significance:"), "{out_b}");
    let z_b = column_f64(
        &dir.open("hepCombineBinnedSig.Significance.mH120.root"),
        "limit",
        "limit",
    );
    assert_eq!(z_b.len(), 1);
    let card = hep_combine::read(card_s).unwrap();
    let model = Model::new(&card, None).unwrap();
    let ref_b = significance_generic(&model, &SignificanceOptions::default(), &hep_combine::quiet)
        .expect("direct binned significance_generic");
    assert_close(
        z_b[0],
        ref_b.significance,
        1e-5,
        1e-5,
        "binned significance",
    );

    // `--pvalue` + `--nam` prefix on binned
    let (out_bp, _) = run_ok(
        &dir,
        &[
            "combine",
            "-M",
            "Significance",
            card_s,
            "--pvalue",
            "--nam",
            "BinnedPval",
        ],
    );
    assert!(out_bp.contains("p-value of background:"), "{out_bp}");
    let p_b = column_f64(
        &dir.open("hepCombineBinnedPval.Significance.mH120.root"),
        "limit",
        "limit",
    );
    assert_close(p_b[0], ref_b.pvalue, 1e-5, 1e-5, "binned pvalue");

    // --- (b) Parametric ROOT workspace ---
    let param_ws = wave3_fixture("t2w_parametric_ws.root");
    let (out_p, _) = run_ok(
        &dir,
        &[
            "combine",
            "-M",
            "Significance",
            &param_ws,
            "--nam",
            "ParamSig",
        ],
    );
    assert!(out_p.contains("Significance:"), "{out_p}");
    let z_p = column_f64(
        &dir.open("hepCombineParamSig.Significance.mH120.root"),
        "limit",
        "limit",
    );
    assert_eq!(z_p.len(), 1);
    let compiled_p = workspace::load_and_compile(
        Path::new(&param_ws),
        None,
        &CompileOptions::default(),
        &hep_combine::quiet,
    )
    .unwrap();
    let ref_p = significance_generic(
        &compiled_p.model,
        &SignificanceOptions::default(),
        &hep_combine::quiet,
    )
    .unwrap();
    assert_close(
        z_p[0],
        ref_p.significance,
        1e-4,
        1e-4,
        "parametric significance",
    );

    // --- (c) Discrete-profiling RooMultiPdf workspace ---
    let disc_ws = wave3_fixture("hgg_multipdf_ws.root");
    let (out_d, _) = run_ok(
        &dir,
        &[
            "combine",
            "-M",
            "Significance",
            &disc_ws,
            "-t",
            "-1",
            "--expectSignal",
            "1",
            "--nam",
            "DiscSig",
        ],
    );
    assert!(out_d.contains("Significance:"), "{out_d}");
    let f_d = dir.open("hepCombineDiscSig.Significance.mH120.root");
    let z_d = column_f64(&f_d, "limit", "limit");
    let toy_d = column_f64(&f_d, "limit", "iToy");
    assert_eq!(z_d.len(), 1);
    assert_eq!(toy_d, vec![-1.0]);
    assert!(
        z_d[0].is_finite() && z_d[0] > 0.0,
        "expected positive Asimov significance: {z_d:?}"
    );
    let mut compiled_d = workspace::load_and_compile(
        Path::new(&disc_ws),
        None,
        &CompileOptions::default(),
        &hep_combine::quiet,
    )
    .unwrap();
    ensure_primary_poi(&mut compiled_d.model);
    let dm = DiscreteModel::from_compiled(&compiled_d).unwrap();
    let ref_d = significance_generic(
        &dm,
        &SignificanceOptions::default()
            .with_expected(true)
            .with_expect_signal(1.0),
        &hep_combine::quiet,
    )
    .unwrap();
    assert_close(
        z_d[0],
        ref_d.significance,
        1e-4,
        1e-4,
        "discrete Asimov significance",
    );
}

// ============================================================================
// 4. Typed Unknown-Parameter Errors Across All Selector Flags (Binned + Workspace)
// ============================================================================

#[test]
fn unknown_parameter_errors_binned_all_selector_flags() {
    let cases: &[(&[&str], &str)] = &[
        (
            &["-M", "Significance", "--setParameters", "bogus_p=1"],
            "--setParameters: no parameter bogus_p",
        ),
        (
            &[
                "-M",
                "Significance",
                "--setParameters",
                "lumi=0.5,bogus_p=1",
            ],
            "--setParameters: no parameter bogus_p",
        ),
        (
            &["-M", "Significance", "--freezeParameters", "bogus_p"],
            "--freezeParameters: no parameter bogus_p",
        ),
        (
            &["-M", "Significance", "--freezeParameters", "lumi,bogus_p"],
            "--freezeParameters: no parameter bogus_p",
        ),
        (
            &["-M", "Significance", "--setParameterRanges", "bogus_p=0,1"],
            "--setParameterRanges: no parameter bogus_p",
        ),
        (
            &[
                "-M",
                "Significance",
                "--setParameterRanges",
                "lumi=-2,2:bogus_p=0,5",
            ],
            "--setParameterRanges: no parameter bogus_p",
        ),
        (
            &["-M", "Significance", "--redefineSignalPOIs", "bogus_p"],
            "--redefineSignalPOIs: no parameter bogus_p",
        ),
        (
            &["-M", "Significance", "--floatParameters", "bogus_p"],
            "--floatParameters: no parameter bogus_p",
        ),
        (
            &["-M", "Significance", "--trackParameters", "bogus_p"],
            "--trackParameters: no parameter bogus_p",
        ),
        (
            &["-M", "Significance", "--trackErrors", "bogus_p"],
            "--trackErrors: no parameter bogus_p",
        ),
        // Precedence check: Step 3 (--setParameterRanges) fails before Step 4 (--setParameters)
        (
            &[
                "-M",
                "Significance",
                "--setParameterRanges",
                "bad_range_p=0,1",
                "--setParameters",
                "bad_set_p=1",
            ],
            "--setParameterRanges: no parameter bad_range_p",
        ),
        // Precedence check: Step 4 (--setParameters) fails before Step 6b (--freezeParameters)
        (
            &[
                "-M",
                "Significance",
                "--setParameters",
                "bad_set_p=1",
                "--freezeParameters",
                "bad_freeze_p",
            ],
            "--setParameters: no parameter bad_set_p",
        ),
    ];

    for (idx, (flags, expected_msg)) in cases.iter().enumerate() {
        let dir = Scratch::new(&format!("unk-binned-{idx}"));
        let card = dir.write("count.txt", COUNTING_CARD);
        let mut args = vec!["combine"];
        args.extend_from_slice(flags);
        args.push(card.to_str().unwrap());
        let (code, _, stderr) = run_err(&dir, &args);
        assert_eq!(code, Some(1), "{flags:?}: {stderr}");
        assert!(
            stderr.contains(expected_msg),
            "{flags:?}: expected `{expected_msg}` in stderr:\n{stderr}"
        );
        // Must not leave behind any output ROOT files
        assert_eq!(dir.files(), vec!["count.txt".to_string()], "{flags:?}");
    }

    // Verify valid selectors + Q005 (`lnU` in `allConstrainedNuisances`) still work cleanly in both quirk modes
    let dir_q5 = Scratch::new("q005-verify");
    let lnu_card = dir_q5.write("lnu.txt", LNU_CARD);
    let (_, err_strict) = run_ok(
        &dir_q5,
        &[
            "combine",
            "-M",
            "Significance",
            "--freezeParameters",
            "allConstrainedNuisances",
            "--quirks",
            "strict",
            "--nam",
            "Q5Strict",
            lnu_card.to_str().unwrap(),
        ],
    );
    assert_eq!(
        err_strict.matches("[quirk Q005]").count(),
        1,
        "{err_strict}"
    );
    let (_, err_safe) = run_ok(
        &dir_q5,
        &[
            "combine",
            "-M",
            "Significance",
            "--freezeParameters",
            "allConstrainedNuisances",
            "--quirks",
            "safe",
            "--nam",
            "Q5Safe",
            lnu_card.to_str().unwrap(),
        ],
    );
    assert!(!err_safe.contains("[quirk Q005]"), "{err_safe}");
}

#[test]
fn unknown_parameter_errors_workspace_all_selector_flags() {
    let param_ws = wave3_fixture("t2w_parametric_ws.root");
    let cases: &[(&[&str], &str)] = &[
        (
            &["-M", "Significance", "--setParameters", "ghost_ws=1"],
            "--setParameters: no parameter ghost_ws",
        ),
        (
            &["-M", "Significance", "--freezeParameters", "ghost_ws"],
            "--freezeParameters: no parameter ghost_ws",
        ),
        (
            &["-M", "Significance", "--setParameterRanges", "ghost_ws=0,1"],
            "--setParameterRanges: no parameter ghost_ws",
        ),
        (
            &["-M", "Significance", "--floatParameters", "ghost_ws"],
            "--floatParameters: no parameter ghost_ws",
        ),
        (
            &["-M", "Significance", "--trackParameters", "ghost_ws"],
            "--trackParameters: no parameter ghost_ws",
        ),
        (
            &["-M", "Significance", "--trackErrors", "ghost_ws"],
            "--trackErrors: no parameter ghost_ws",
        ),
        (
            &["-M", "Significance", "--redefineSignalPOIs", "ghost_ws"],
            "ghost_ws",
        ),
    ];

    for (idx, (flags, expected_msg)) in cases.iter().enumerate() {
        let dir = Scratch::new(&format!("unk-ws-{idx}"));
        let mut args = vec!["combine"];
        args.extend_from_slice(flags);
        args.push(&param_ws);
        let (code, _, stderr) = run_err(&dir, &args);
        assert_eq!(code, Some(1), "{flags:?}: {stderr}");
        assert!(
            stderr.contains(expected_msg),
            "{flags:?}: expected `{expected_msg}` in stderr:\n{stderr}"
        );
        assert!(dir.files().is_empty(), "{flags:?} wrote {:?}", dir.files());
    }
}
