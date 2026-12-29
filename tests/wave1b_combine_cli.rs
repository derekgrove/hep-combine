//! Wave 1B regression suite for Combine CLI parity & fail-closed workspace option guards:
//! - CLI-01 / TOY-07: HybridNew defaults to LEP + prior-predictive; `--LHCmode LHC-feldman-cousins`
//! - CLI-02 / WS-02: Fail closed on unconsumed workspace & parametric datacard options
//! - CLI-04: Real per-point profiled `--trackParameters` / `--trackErrors` on workspace MultiDimFit
//! - CLI-05: Reject `-t N` (N > 0) on HybridNew and FeldmanCousins (point to `-T`)
//! - CLI-09: Constant `nll` branch across 1D, multi-D, and workspace MultiDimFit trees
//! - CLI-10: `--saveInactivePOI 0|1` and scanned nuisance branch in `--algo impact` with `[ -1, +0.32, +0.32 ]`
//! - CLI-11 / TOY-06: FeldmanCousins 1-row upper limit by default, `--lowerLimit`, scan-edge failure
//! - CLI-12: FitDiagnostics opt-in `--runawayScan` and true `--skipBOnlyFit`
//! - CLI-13: Single deduplicated stderr notice for explicitly passed ignored tuning/minimizer options
//! - CLI-17: Combine v10.3.1 stdout headers and CL/credibility formatting
//! - CLI-22: Refuse `GenerateOnly --saveToys` on workspace / parametric inputs
//! - TEST-07: Default `hepCombine*`/`hepFitDiagnostics*` plus opt-in `--combine-filenames`
//! - TOY-02 / TOY-09: HybridNew unconverged non-zero exit & zero-tail significance lower bound
//! - Wave 1A wiring: PHYS-08 (`-m` -> `PhysicsModelSpec`), PHYS-13 (pyhf warnings), TOY-05 (KS/AD `--expectSignal`), WS-10 (`CompiledWorkspace.warnings`)

use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::sync::atomic::{AtomicU64, Ordering};

use hep_root::columns::Kind;
use hep_root::{LocalFile, RootFile};

const BIN: &str = env!("CARGO_BIN_EXE_hep-combine");
static COUNTER: AtomicU64 = AtomicU64::new(0);

struct Scratch(PathBuf);

impl Scratch {
    fn new(tag: &str) -> Self {
        let id = COUNTER.fetch_add(1, Ordering::Relaxed);
        let dir = PathBuf::from(env!("CARGO_TARGET_TMPDIR"))
            .join(format!("wave1b-cli-{tag}-{}-{id}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("create scratch dir");
        Self(dir)
    }

    fn write(&self, name: &str, content: &str) -> PathBuf {
        let path = self.0.join(name);
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent).expect("create parent dirs");
        }
        std::fs::write(&path, content).expect("write fixture file");
        path
    }

    fn path(&self, name: &str) -> PathBuf {
        self.0.join(name)
    }

    fn open(&self, name: &str) -> RootFile<LocalFile> {
        let path = self.0.join(name);
        RootFile::open(
            LocalFile::open(&path).unwrap_or_else(|e| panic!("open local {}: {e}", path.display())),
        )
        .unwrap_or_else(|e| panic!("open root {}: {e}", path.display()))
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn run_bin(dir: &Scratch, args: &[&str]) -> Output {
    Command::new(BIN)
        .current_dir(&dir.0)
        .args(args)
        .output()
        .expect("execute hep-combine binary")
}

fn run_ok(dir: &Scratch, args: &[&str]) -> (String, String) {
    let out = run_bin(dir, args);
    let stdout = String::from_utf8_lossy(&out.stdout).into_owned();
    let stderr = String::from_utf8_lossy(&out.stderr).into_owned();
    assert!(
        out.status.success(),
        "expected success ({args:?}):\nstdout:\n{stdout}\nstderr:\n{stderr}"
    );
    (stdout, stderr)
}

fn run_err(dir: &Scratch, args: &[&str]) -> (String, String) {
    let out = run_bin(dir, args);
    let stdout = String::from_utf8_lossy(&out.stdout).into_owned();
    let stderr = String::from_utf8_lossy(&out.stderr).into_owned();
    assert!(
        !out.status.success(),
        "expected non-zero exit ({args:?}), but succeeded:\nstdout:\n{stdout}\nstderr:\n{stderr}"
    );
    (stdout, stderr)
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
        .unwrap_or_else(|e| panic!("read_range {tree}/{branch}: {e}"));
    match v.kind {
        Kind::F64 => v
            .bytes
            .chunks_exact(8)
            .map(|c| f64::from_le_bytes(c.try_into().expect("f64 chunk")))
            .collect(),
        Kind::F32 => v
            .bytes
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes(c.try_into().expect("f32 chunk")) as f64)
            .collect(),
        Kind::I32 => v
            .bytes
            .chunks_exact(4)
            .map(|c| i32::from_le_bytes(c.try_into().expect("i32 chunk")) as f64)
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

fn wave3_fixture(name: &str) -> String {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/vectors/wave3")
        .join(name)
        .to_string_lossy()
        .into_owned()
}

fn counting_card(obs: f64, sig: f64, bkg: f64) -> String {
    format!(
        "imax 1\njmax 1\nkmax 1\n\
         bin ch1\nobservation {obs}\n\
         bin ch1 ch1\nprocess sig bkg\nprocess 0 1\nrate {sig} {bkg}\n\
         lumi lnN 1.05 1.10\n"
    )
}

fn simple_parametric_toml() -> &'static str {
    r#"
[workspace]
name = "simple_wave1b"

[[observable]]
name = "x"
min = 100.0
max = 160.0
bins = 12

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
edges = [100.0, 105.0, 110.0, 115.0, 120.0, 125.0, 130.0, 135.0, 140.0, 145.0, 150.0, 155.0, 160.0]
counts = [30.0, 26.0, 23.0, 20.0, 24.0, 26.0, 18.0, 15.0, 13.0, 11.0, 10.0, 9.0]
"#
}

// ============================================================================
// 1. CLI-02 & WS-02: Fail closed on unconsumed workspace / parametric options
// ============================================================================

#[test]
fn cli02_ws02_workspace_and_parametric_refuse_unconsumed_options() {
    let dir = Scratch::new("cli02-ws02");
    let toml_path = dir.write("simple.toml", simple_parametric_toml());
    let toml_s = toml_path.to_str().expect("utf8 path");
    let root_ws = wave3_fixture("t2w_parametric_ws.root");

    let refused_cases: &[(&[&str], &str)] = &[
        (
            &[
                "-M",
                "FitDiagnostics",
                "--freezeNuisanceGroups",
                "NOSUCHGROUP",
            ],
            "--freezeNuisanceGroups",
        ),
        (
            &["-M", "FitDiagnostics", "--freezeWithAttributes", "someAttr"],
            "--freezeWithAttributes",
        ),
        (
            &["-M", "FitDiagnostics", "--physicsModel", "NoSuchModel"],
            "--physicsModel",
        ),
        (
            &["-M", "FitDiagnostics", "-P", "NoSuchModel"],
            "--physicsModel",
        ),
        (&["-M", "FitDiagnostics", "--PO", "whatever=1"], "--PO"),
        (
            &["-M", "FitDiagnostics", "--saveWorkspace"],
            "--saveWorkspace",
        ),
        (&["-M", "FitDiagnostics", "--robustFit", "1"], "--robustFit"),
        (
            &["-M", "FitDiagnostics", "--robustHesse", "1"],
            "--robustHesse",
        ),
        (&["-M", "FitDiagnostics", "--saveShapes"], "--saveShapes"),
        (
            &["-M", "FitDiagnostics", "--saveWithUncertainties"],
            "--saveWithUncertainties",
        ),
        (
            &["-M", "FitDiagnostics", "--saveNormalizations"],
            "--saveNormalizations",
        ),
        (
            &["-M", "FitDiagnostics", "--initFromBonly"],
            "--initFromBonly",
        ),
        (&["-M", "FitDiagnostics", "--runawayScan"], "--runawayScan"),
        (&["-M", "FitDiagnostics", "--deepest"], "--deepest"),
        (&["-M", "MultiDimFit", "--fastScan"], "--fastScan"),
        (&["-M", "MultiDimFit", "--robustFit", "1"], "--robustFit"),
        (
            &["-M", "MultiDimFit", "--robustHesse", "1"],
            "--robustHesse",
        ),
        (
            &["-M", "MultiDimFit", "--skipInitialFit"],
            "--skipInitialFit",
        ),
        (
            &["-M", "MultiDimFit", "--autoBoundsPOIs", "r"],
            "--autoBoundsPOIs",
        ),
        (
            &["-M", "MultiDimFit", "--autoMaxPOIs", "r"],
            "--autoMaxPOIs",
        ),
        (&["-M", "AsymptoticLimits", "--fastScan"], "--fastScan"),
        (
            &["-M", "AsymptoticLimits", "--X-rtd", "UNBOUND_GAUSSIANS=0"],
            "UNBOUND_GAUSSIANS",
        ),
        (
            &["-M", "AsymptoticLimits", "--X-rtd", "OPTIMIZE_BOUNDS=0"],
            "OPTIMIZE_BOUNDS",
        ),
        (
            &[
                "-M",
                "AsymptoticLimits",
                "--X-rtd",
                "MINIMIZER_no_analytic=1",
            ],
            "MINIMIZER_no_analytic",
        ),
        (
            &["-M", "AsymptoticLimits", "--snapshotFile", "snap.json"],
            "--snapshotFile",
        ),
        (
            &["-M", "AsymptoticLimits", "--toysFile", "toys.json"],
            "--toysFile",
        ),
        (
            &["-M", "AsymptoticLimits", "--X-assign-flatParam-prior"],
            "--X-assign-flatParam-prior",
        ),
    ];

    for (flags, needle) in refused_cases {
        let mut args = vec!["combine"];
        args.extend_from_slice(flags);
        args.push(toml_s);
        let (_, stderr) = run_err(&dir, &args);
        assert!(
            stderr.contains(needle),
            "TOML workspace refusal for {flags:?} should mention {needle:?}, got:\n{stderr}"
        );
    }

    // Also verify ROOT workspace refuses unconsumed options (WS-02).
    for (flags, needle) in [
        (
            &["-M", "FitDiagnostics", "--freezeNuisanceGroups", "g1"][..],
            "--freezeNuisanceGroups",
        ),
        (&["-M", "MultiDimFit", "--fastScan"][..], "--fastScan"),
        (
            &["-M", "FitDiagnostics", "--saveWorkspace"][..],
            "--saveWorkspace",
        ),
    ] {
        let mut args = vec!["combine"];
        args.extend_from_slice(flags);
        args.push(&root_ws);
        let (_, stderr) = run_err(&dir, &args);
        assert!(
            stderr.contains(needle),
            "ROOT workspace refusal for {flags:?} should mention {needle:?}, got:\n{stderr}"
        );
    }
}

// ============================================================================
// 2. CLI-04: Workspace MultiDimFit tracks real per-point profiled params & errors
// ============================================================================

#[test]
fn cli04_workspace_multidimfit_tracks_per_point_values_and_errors() {
    let dir = Scratch::new("cli04-track");
    let toml_path = dir.write("ws.toml", simple_parametric_toml());
    let toml_s = toml_path.to_str().expect("utf8 path");

    // Grid scan with --trackParameters nbkg --trackErrors nbkg
    run_ok(
        &dir,
        &[
            "combine",
            "-M",
            "MultiDimFit",
            toml_s,
            "--algo",
            "grid",
            "--points",
            "6",
            "--rMin",
            "0",
            "--rMax",
            "6",
            "--trackParameters",
            "nbkg",
            "--trackErrors",
            "nbkg",
            "-n",
            "GridTrack",
        ],
    );
    let f_grid = dir.open("hepCombineGridTrack.MultiDimFit.mH120.root");
    let r_vals = column_f64(&f_grid, "limit", "r");
    let nbkg_vals = column_f64(&f_grid, "limit", "trackedParam_nbkg");
    let nbkg_errs = column_f64(&f_grid, "limit", "trackedError_nbkg");
    assert_eq!(r_vals.len(), 7, "1 best-fit row + 6 grid points");
    assert_eq!(nbkg_vals.len(), 7);
    assert_eq!(nbkg_errs.len(), 7);

    // As r increases from 0 to 6, profiled nbkg MUST decrease (anti-correlated with signal yield) —
    // never constant repeated global best-fit!
    let grid_nbkg = &nbkg_vals[1..];
    let spread = grid_nbkg.iter().copied().fold(f64::NEG_INFINITY, f64::max)
        - grid_nbkg.iter().copied().fold(f64::INFINITY, f64::min);
    assert!(
        spread > 2.0,
        "trackedParam_nbkg must vary across scan points (not constant global fit): {nbkg_vals:?}"
    );
    assert!(
        grid_nbkg[0] > grid_nbkg[grid_nbkg.len() - 1] + 2.0,
        "expected nbkg at r=0 ({}) > nbkg at r=6 ({})",
        grid_nbkg[0],
        grid_nbkg[grid_nbkg.len() - 1]
    );
    for &e in &nbkg_errs {
        assert!(
            e.is_finite() && e > 0.1,
            "trackedError_nbkg must be finite and positive: {nbkg_errs:?}"
        );
    }
    let err_spread = nbkg_errs[1..]
        .iter()
        .copied()
        .fold(f64::NEG_INFINITY, f64::max)
        - nbkg_errs[1..].iter().copied().fold(f64::INFINITY, f64::min);
    assert!(
        err_spread > 1e-3,
        "trackedError_nbkg should reflect per-point Hessian covariance: {nbkg_errs:?}"
    );

    // Singles scan also tracks per-row profiled values at best-fit, lo68, hi68
    run_ok(
        &dir,
        &[
            "combine",
            "-M",
            "MultiDimFit",
            toml_s,
            "--algo",
            "singles",
            "--trackParameters",
            "nbkg",
            "--trackErrors",
            "nbkg",
            "-n",
            "SinglesTrack",
        ],
    );
    let f_singles = dir.open("hepCombineSinglesTrack.MultiDimFit.mH120.root");
    let s_nbkg = column_f64(&f_singles, "limit", "trackedParam_nbkg");
    assert_eq!(s_nbkg.len(), 3);
    assert!(
        (s_nbkg[1] - s_nbkg[2]).abs() > 0.5,
        "singles trackedParam_nbkg must differ between lo68 and hi68: {s_nbkg:?}"
    );
}

// ============================================================================
// 3. CLI-01 & TOY-07: HybridNew default LEP + PriorPredictive & LHC-feldman-cousins
// ============================================================================

#[test]
fn cli01_toy07_hybrid_new_default_lep_and_lhc_feldman_cousins() {
    let dir = Scratch::new("cli01-toy07");
    let card = dir.write("card.txt", &counting_card(12.0, 5.0, 10.0));
    let card_s = card.to_str().expect("utf8");

    // 1. Omitted --LHCmode defaults to Combine's (LEP, PriorPredictive, CLs)
    let (out_def, _) = run_ok(
        &dir,
        &[
            "combine",
            "-M",
            "HybridNew",
            card_s,
            "--singlePoint",
            "2.0",
            "-T",
            "60",
            "-s",
            "42",
            "-n",
            "DefLEP",
        ],
    );
    assert!(out_def.contains(" -- Hybrid New -- "), "{out_def}");
    let grid_def: serde_json::Value = serde_json::from_str(
        &std::fs::read_to_string(dir.path("hepCombineDefLEP.HybridNew.mH120.42.root.grid.json"))
            .expect("read default grid json"),
    )
    .expect("parse json");
    assert_eq!(grid_def["test_stat"], "LEP");
    assert_eq!(grid_def["toy_mode"], "prior_predictive");

    // 2. Explicit --LHCmode LHC-limits uses (LHC, Frequentist, CLs)
    run_ok(
        &dir,
        &[
            "combine",
            "-M",
            "HybridNew",
            card_s,
            "--LHCmode",
            "LHC-limits",
            "--singlePoint",
            "2.0",
            "-T",
            "60",
            "-s",
            "42",
            "-n",
            "LHCLim",
        ],
    );
    let grid_lhc: serde_json::Value = serde_json::from_str(
        &std::fs::read_to_string(dir.path("hepCombineLHCLim.HybridNew.mH120.42.root.grid.json"))
            .expect("read LHC grid json"),
    )
    .expect("parse json");
    assert_eq!(grid_lhc["test_stat"], "LHC");
    assert_eq!(grid_lhc["toy_mode"], "frequentist");

    // 3. --LHCmode LHC-feldman-cousins (TOY-07): Profile + Frequentist + Pmu
    let (out_fc, _) = run_ok(
        &dir,
        &[
            "combine",
            "-M",
            "HybridNew",
            card_s,
            "--LHCmode",
            "LHC-feldman-cousins",
            "--singlePoint",
            "1.5",
            "-T",
            "60",
            "-s",
            "42",
            "-n",
            "LHCFC",
        ],
    );
    assert!(out_fc.contains(" -- Hybrid New -- "), "{out_fc}");
    assert!(out_fc.contains("Pmu ="), "{out_fc}");
    let grid_fc: serde_json::Value = serde_json::from_str(
        &std::fs::read_to_string(dir.path("hepCombineLHCFC.HybridNew.mH120.42.root.grid.json"))
            .expect("read FC grid json"),
    )
    .expect("parse json");
    assert_eq!(grid_fc["test_stat"], "Profile");
    assert_eq!(grid_fc["toy_mode"], "frequentist");

    // Missing --singlePoint on LHC-feldman-cousins is refused cleanly
    let (_, err_no_sp) = run_err(
        &dir,
        &[
            "combine",
            "-M",
            "HybridNew",
            card_s,
            "--LHCmode",
            "LHC-feldman-cousins",
            "-T",
            "40",
        ],
    );
    assert!(err_no_sp.contains("--singlePoint"), "{err_no_sp}");

    // Incompatible --rule CLs on LHC-feldman-cousins is refused cleanly
    let (_, err_cls) = run_err(
        &dir,
        &[
            "combine",
            "-M",
            "HybridNew",
            card_s,
            "--LHCmode",
            "LHC-feldman-cousins",
            "--singlePoint",
            "1.0",
            "--rule",
            "CLs",
            "-T",
            "40",
        ],
    );
    assert!(err_cls.contains("CLs"), "{err_cls}");
}

// ============================================================================
// 4. CLI-05: HybridNew & FeldmanCousins reject `-t N` (N > 0) and point to `-T`
// ============================================================================

#[test]
fn cli05_hybrid_new_and_feldman_cousins_reject_dash_t_toys() {
    let dir = Scratch::new("cli05-dash-t");
    let card = dir.write("card.txt", &counting_card(12.0, 5.0, 10.0));
    let card_s = card.to_str().expect("utf8");

    let (_, err_hn) = run_err(&dir, &["combine", "-M", "HybridNew", card_s, "-t", "50"]);
    assert!(
        err_hn.contains("-T") && err_hn.contains("-t 50"),
        "HybridNew -t 50 error should point to -T: {err_hn}"
    );

    let (_, err_fc) = run_err(
        &dir,
        &["combine", "-M", "FeldmanCousins", card_s, "-t", "50"],
    );
    assert!(
        err_fc.contains("-T") && err_fc.contains("-t 50"),
        "FeldmanCousins -t 50 error should point to -T: {err_fc}"
    );
}

// ============================================================================
// 5. TOY-02 & TOY-09: HybridNew unconverged fails + zero-tail lower bound
// ============================================================================

#[test]
fn toy02_toy09_hybrid_new_unconverged_fails_and_zero_tail_lower_bound() {
    let dir = Scratch::new("toy02-toy09");

    // TOY-02: Huge excess (obs=100, sig=10, bkg=10 -> r_hat ≈ 9) with tight rMax=0.5 cannot reach CLs=0.05
    let excess_card = dir.write("excess.txt", &counting_card(100.0, 10.0, 10.0));
    let excess_s = excess_card.to_str().expect("utf8");
    let (_, err_unconv) = run_err(
        &dir,
        &[
            "combine",
            "-M",
            "HybridNew",
            excess_s,
            "--LHCmode",
            "LHC-limits",
            "-T",
            "40",
            "--rMin",
            "0",
            "--rMax",
            "0.5",
            "--toysNoSystematics",
            "-s",
            "7",
        ],
    );
    assert!(
        err_unconv.contains("did not converge")
            || err_unconv.contains("could not bracket")
            || err_unconv.contains("converg"),
        "expected unbracketed/unconverged HybridNew error, got:\n{err_unconv}"
    );

    // Also trigger an unconverged root-finder (`!res.converged`) directly via ultra-tight accuracy with few toys
    let card_norm = dir.write("norm.txt", &counting_card(12.0, 5.0, 10.0));
    let norm_s = card_norm.to_str().expect("utf8");
    let (_, err_tight) = run_err(
        &dir,
        &[
            "combine",
            "-M",
            "HybridNew",
            norm_s,
            "--LHCmode",
            "LHC-limits",
            "-T",
            "10",
            "--rMin",
            "0",
            "--rMax",
            "10",
            "--rAbsAcc",
            "1e-12",
            "--rRelAcc",
            "1e-12",
            "--clsAcc",
            "1e-12",
            "--toysNoSystematics",
            "-s",
            "7",
        ],
    );
    assert!(
        err_tight.contains("did not converge"),
        "expected unconverged HybridNew error when tolerance cannot be met, got:\n{err_tight}"
    );

    // TOY-09: High-excess card with 0/50 background toys exceeding q0_obs prints `Significance > Z` without `+/-`
    let discovery_card = dir.write("discovery.txt", &counting_card(80.0, 50.0, 10.0));
    let disc_s = discovery_card.to_str().expect("utf8");
    let (out_sig, _) = run_ok(
        &dir,
        &[
            "combine",
            "-M",
            "HybridNew",
            disc_s,
            "--LHCmode",
            "LHC-significance",
            "-T",
            "50",
            "--toysNoSystematics",
            "-s",
            "11",
            "-n",
            "ZeroTailSig",
        ],
    );
    assert!(out_sig.contains(" -- Hybrid New -- "), "{out_sig}");
    assert!(
        out_sig.contains("Significance > ") && out_sig.contains("0 of 50 toys"),
        "expected zero-tail lower-bound significance message:\n{out_sig}"
    );
    let sig_line = out_sig
        .lines()
        .find(|l| l.contains("Significance >"))
        .expect("Significance > line");
    assert!(
        !sig_line.contains("+/-"),
        "zero-tail lower bound must NOT print bogus +/- error: {sig_line}"
    );
    let f_sig = dir.open("hepCombineZeroTailSig.HybridNew.mH120.11.root");
    assert!(column_f64(&f_sig, "limit", "limit")[0] > 1.0);
    assert_eq!(column_f64(&f_sig, "limit", "limitErr")[0], 0.0);

    // Also verify `--pvalue` zero-tail upper bound
    let (out_p, _) = run_ok(
        &dir,
        &[
            "combine",
            "-M",
            "HybridNew",
            disc_s,
            "--LHCmode",
            "LHC-significance",
            "--pvalue",
            "-T",
            "50",
            "--toysNoSystematics",
            "-s",
            "11",
            "-n",
            "ZeroTailP",
        ],
    );
    assert!(
        out_p.contains("p-value of background < ") && out_p.contains("0 of 50 toys"),
        "expected zero-tail upper-bound p-value message:\n{out_p}"
    );
    let f_p = dir.open("hepCombineZeroTailP.HybridNew.mH120.11.root");
    assert!(column_f64(&f_p, "limit", "limit")[0] > 0.0);
    assert_eq!(column_f64(&f_p, "limit", "limitErr")[0], 0.0);
}

// ============================================================================
// 6. CLI-09 & CLI-10: Constant nll, impact nuisance branch, --saveInactivePOI
// ============================================================================

#[test]
fn cli09_cli10_multidimfit_constant_nll_impact_nuisance_branch_and_save_inactive_poi() {
    let dir = Scratch::new("cli09-cli10");
    let card = dir.write("card.txt", &counting_card(14.0, 5.0, 10.0));
    let card_s = card.to_str().expect("utf8");
    let toml_path = dir.write("ws.toml", simple_parametric_toml());
    let toml_s = toml_path.to_str().expect("utf8");

    // CLI-09A: 1D grid without -P (`mdf_tree`) -> constant `nll`
    run_ok(
        &dir,
        &[
            "combine",
            "-M",
            "MultiDimFit",
            card_s,
            "--algo",
            "grid",
            "--points",
            "6",
            "--rMin",
            "0",
            "--rMax",
            "4",
            "--saveNLL",
            "-n",
            "Nll1D",
        ],
    );
    let f1 = dir.open("hepCombineNll1D.MultiDimFit.mH120.root");
    let nll1 = column_f64(&f1, "limit", "nll");
    let dnll1 = column_f64(&f1, "limit", "deltaNLL");
    assert_eq!(nll1.len(), 7);
    assert!(
        nll1.iter().all(|&v| (v - nll1[0]).abs() < 1e-6),
        "1D MultiDimFit `nll` must be constant across all rows (Combine convention): {nll1:?}"
    );
    assert!(
        dnll1.iter().any(|&d| d > 0.1),
        "deltaNLL must vary: {dnll1:?}"
    );

    // CLI-09B: Multi-D code path (`mdf_tree_multi` via explicit `-P r`) -> ALSO constant `nll` matching 1D!
    run_ok(
        &dir,
        &[
            "combine",
            "-M",
            "MultiDimFit",
            card_s,
            "--algo",
            "grid",
            "-P",
            "r",
            "--points",
            "6",
            "--rMin",
            "0",
            "--rMax",
            "4",
            "--saveNLL",
            "-n",
            "NllMulti",
        ],
    );
    let fm = dir.open("hepCombineNllMulti.MultiDimFit.mH120.root");
    let nllm = column_f64(&fm, "limit", "nll");
    let dnllm = column_f64(&fm, "limit", "deltaNLL");
    assert_eq!(nllm.len(), 7);
    assert!(
        nllm.iter().all(|&v| (v - nllm[0]).abs() < 1e-6),
        "mdf_tree_multi `nll` must be constant across all rows (CLI-09): {nllm:?}"
    );
    assert!(
        (nllm[0] - nll1[0]).abs() < 1e-4,
        "1D and multi-D `nll` must agree: {} vs {}",
        nll1[0],
        nllm[0]
    );
    assert!(
        dnllm.iter().any(|&d| d > 0.1),
        "deltaNLL must vary: {dnllm:?}"
    );

    // CLI-09C: Workspace MultiDimFit `--saveNLL` -> constant `nll`
    run_ok(
        &dir,
        &[
            "combine",
            "-M",
            "MultiDimFit",
            toml_s,
            "--algo",
            "grid",
            "--points",
            "5",
            "--rMin",
            "0",
            "--rMax",
            "5",
            "--saveNLL",
            "-n",
            "NllWS",
        ],
    );
    let fws = dir.open("hepCombineNllWS.MultiDimFit.mH120.root");
    let nllws = column_f64(&fws, "limit", "nll");
    assert_eq!(nllws.len(), 6);
    assert!(
        nllws.iter().all(|&v| (v - nllws[0]).abs() < 1e-6),
        "workspace MultiDimFit `nll` must be constant across all rows: {nllws:?}"
    );

    // CLI-10A: `--algo impact -P lumi --floatOtherPOIs 1 --saveInactivePOI 1`
    run_ok(
        &dir,
        &[
            "combine",
            "-M",
            "MultiDimFit",
            card_s,
            "--algo",
            "impact",
            "-P",
            "lumi",
            "--floatOtherPOIs",
            "1",
            "--saveInactivePOI",
            "1",
            "-n",
            "ImpactLumi",
        ],
    );
    let f_imp = dir.open("hepCombineImpactLumi.MultiDimFit.mH120.root");
    let imp_branches = branch_names(&f_imp, "limit");
    assert!(
        imp_branches.contains(&"r".to_string()) && imp_branches.contains(&"lumi".to_string()),
        "impact limit tree must contain both POI 'r' and scanned nuisance 'lumi': {imp_branches:?}"
    );
    let q_imp = column_f64(&f_imp, "limit", "quantileExpected");
    assert_eq!(q_imp.len(), 3);
    assert!((q_imp[0] - (-1.0)).abs() < 1e-5, "q={q_imp:?}");
    assert!(
        (q_imp[1] - 0.32).abs() < 1e-4,
        "Combine v10.3.1 writes +0.32 for both impact shifts: {q_imp:?}"
    );
    assert!(
        (q_imp[2] - 0.32).abs() < 1e-4,
        "Combine v10.3.1 writes +0.32 for both impact shifts: {q_imp:?}"
    );
    let lumi_imp = column_f64(&f_imp, "limit", "lumi");
    assert_eq!(lumi_imp.len(), 3);
    assert!(
        lumi_imp[1] < lumi_imp[0] && lumi_imp[0] < lumi_imp[2],
        "lumi branch should hold [best, lo, hi]: {lumi_imp:?}"
    );

    // CLI-10B: Multi-POI `--saveInactivePOI 1` vs `0` writes inactive POI branch
    let multipoi_card = dir.write(
        "multipoi.txt",
        "imax 2\njmax 2\nkmax 1\n\
         bin ch1 ch2\nobservation 15 20\n\
         bin ch1 ch1 ch2 ch2\n\
         process sig1 bkg sig2 bkg\n\
         process -1 1 0 1\n\
         rate 5 10 8 12\n\
         lumi lnN 1.05 1.05 1.05 1.05\n",
    );
    let mp_s = multipoi_card.to_str().expect("utf8");
    run_ok(
        &dir,
        &[
            "combine",
            "-M",
            "MultiDimFit",
            mp_s,
            "--physicsModel",
            "multiSignalModel",
            "--PO",
            "map=.*/sig1:r1[1,0,5]",
            "--PO",
            "map=.*/sig2:r2[1,0,5]",
            "--algo",
            "grid",
            "-P",
            "r1",
            "--points",
            "4",
            "--floatOtherPOIs",
            "1",
            "--saveInactivePOI",
            "1",
            "-n",
            "SaveInactOn",
        ],
    );
    let f_inact_on = dir.open("hepCombineSaveInactOn.MultiDimFit.mH120.root");
    let b_on = branch_names(&f_inact_on, "limit");
    assert!(
        b_on.contains(&"r1".to_string()) && b_on.contains(&"r2".to_string()),
        "expected inactive POI 'r2' branch with --saveInactivePOI 1: {b_on:?}"
    );
    let r2_vals = column_f64(&f_inact_on, "limit", "r2");
    assert_eq!(r2_vals.len(), 5);
    assert!(r2_vals.iter().all(|v| v.is_finite() && *v > 0.0));

    run_ok(
        &dir,
        &[
            "combine",
            "-M",
            "MultiDimFit",
            mp_s,
            "--physicsModel",
            "multiSignalModel",
            "--PO",
            "map=.*/sig1:r1[1,0,5]",
            "--PO",
            "map=.*/sig2:r2[1,0,5]",
            "--algo",
            "grid",
            "-P",
            "r1",
            "--points",
            "4",
            "--floatOtherPOIs",
            "1",
            "--saveInactivePOI",
            "0",
            "-n",
            "SaveInactOff",
        ],
    );
    let f_inact_off = dir.open("hepCombineSaveInactOff.MultiDimFit.mH120.root");
    let b_off = branch_names(&f_inact_off, "limit");
    assert!(
        b_off.contains(&"r1".to_string()) && !b_off.contains(&"r2".to_string()),
        "did not expect inactive POI 'r2' branch with --saveInactivePOI 0: {b_off:?}"
    );
}

// ============================================================================
// 7. CLI-11 & TOY-06: FeldmanCousins 1-row upper limit, --lowerLimit, scan edge
// ============================================================================

#[test]
fn cli11_toy06_feldman_cousins_upper_lower_limit_and_scan_edge_failure() {
    let dir = Scratch::new("cli11-toy06");
    let card = dir.write("card.txt", &counting_card(20.0, 5.0, 10.0));
    let card_s = card.to_str().expect("utf8");

    // Default: 1 upper-limit row
    let (out_hi, _) = run_ok(
        &dir,
        &[
            "combine",
            "-M",
            "FeldmanCousins",
            card_s,
            "--cl",
            "0.90",
            "-T",
            "60",
            "--points",
            "7",
            "--rMin",
            "0",
            "--rMax",
            "6",
            "--toysNoSystematics",
            "-s",
            "55",
            "-n",
            "FCHi",
        ],
    );
    assert!(out_hi.contains(" -- FeldmanCousins++ -- "), "{out_hi}");
    assert!(
        out_hi.contains("Limit: r < ") && out_hi.contains("@ 90% CL"),
        "{out_hi}"
    );
    let f_hi = dir.open("hepCombineFCHi.FeldmanCousins.mH120.55.root");
    let hi_lim = column_f64(&f_hi, "limit", "limit");
    assert_eq!(hi_lim.len(), 1);

    // --lowerLimit: 1 lower-limit row
    let (out_lo, _) = run_ok(
        &dir,
        &[
            "combine",
            "-M",
            "FeldmanCousins",
            card_s,
            "--lowerLimit",
            "--cl",
            "0.90",
            "-T",
            "60",
            "--points",
            "7",
            "--rMin",
            "0",
            "--rMax",
            "6",
            "--toysNoSystematics",
            "-s",
            "55",
            "-n",
            "FCLo",
        ],
    );
    assert!(out_lo.contains(" -- FeldmanCousins++ -- "), "{out_lo}");
    assert!(
        out_lo.contains("Limit: r > ") && out_lo.contains("@ 90% CL"),
        "{out_lo}"
    );
    let f_lo = dir.open("hepCombineFCLo.FeldmanCousins.mH120.55.root");
    let lo_lim = column_f64(&f_lo, "limit", "limit");
    assert_eq!(lo_lim.len(), 1);
    assert!(
        lo_lim[0] <= hi_lim[0],
        "lower ({}) > upper ({})",
        lo_lim[0],
        hi_lim[0]
    );

    // TOY-06: Scan edge truncation fails cleanly
    let edge_card = dir.write("edge.txt", &counting_card(80.0, 5.0, 10.0));
    let edge_s = edge_card.to_str().expect("utf8");
    let (_, err_edge) = run_err(
        &dir,
        &[
            "combine",
            "-M",
            "FeldmanCousins",
            edge_s,
            "--cl",
            "0.90",
            "-T",
            "40",
            "--points",
            "5",
            "--rMin",
            "0",
            "--rMax",
            "1.0",
            "--toysNoSystematics",
            "-s",
            "55",
        ],
    );
    assert!(
        err_edge.contains("scan edge")
            || err_edge.contains("rMax")
            || err_edge.contains("truncated"),
        "expected scan-edge failure message:\n{err_edge}"
    );
}

// ============================================================================
// 8. CLI-12: FitDiagnostics opt-in --runawayScan & true --skipBOnlyFit
// ============================================================================

#[test]
fn cli12_fit_diagnostics_runaway_scan_opt_in_and_skip_bonly() {
    let dir = Scratch::new("cli12-fd");
    let card = dir.write("card.txt", &counting_card(15.0, 5.0, 10.0));
    let card_s = card.to_str().expect("utf8");

    // 1. Default run + opt-in --runawayScan both succeed cleanly
    run_ok(
        &dir,
        &["combine", "-M", "FitDiagnostics", card_s, "-n", "Def"],
    );
    run_ok(
        &dir,
        &[
            "combine",
            "-M",
            "FitDiagnostics",
            card_s,
            "--runawayScan",
            "-n",
            "WithScan",
        ],
    );

    // 2. --skipBOnlyFit bypasses fit_b completely, writes placeholder tree_fit_b & valid tree_fit_sb,
    //    and writes norm_prefit & norm_fit_s without norm_fit_b
    run_ok(
        &dir,
        &[
            "combine",
            "-M",
            "FitDiagnostics",
            card_s,
            "--skipBOnlyFit",
            "--saveNormalizations",
            "-n",
            "SkipB",
        ],
    );
    let fd_skip = dir.open("hepFitDiagnosticsSkipB.root");
    assert_eq!(column_f64(&fd_skip, "tree_fit_b", "fit_status"), vec![-1.0]);
    assert_eq!(column_f64(&fd_skip, "tree_fit_b", "nll_min"), vec![-1.0]);
    assert_eq!(column_f64(&fd_skip, "tree_fit_sb", "fit_status"), vec![0.0]);
    let norms: serde_json::Value = serde_json::from_str(
        &std::fs::read_to_string(dir.path("hepFitDiagnosticsSkipB.norms.json"))
            .expect("read norms json"),
    )
    .expect("parse norms json");
    assert!(norms.get("norm_prefit").is_some());
    assert!(norms.get("norm_fit_s").is_some());
    assert!(
        norms.get("norm_fit_b").is_none(),
        "norm_fit_b must be omitted when --skipBOnlyFit is set: {norms}"
    );

    // 3. --skipBOnlyFit + --initFromBonly is rejected cleanly
    let (_, err_combo) = run_err(
        &dir,
        &[
            "combine",
            "-M",
            "FitDiagnostics",
            card_s,
            "--skipBOnlyFit",
            "--initFromBonly",
        ],
    );
    assert!(
        err_combo.contains("--skipBOnlyFit") && err_combo.contains("--initFromBonly"),
        "{err_combo}"
    );
}

// ============================================================================
// 9. CLI-13: Single deduplicated stderr notice for ignored tuning options
// ============================================================================

#[test]
fn cli13_ignored_tuning_options_single_deduplicated_notice() {
    let dir = Scratch::new("cli13-ignored");
    let card = dir.write("card.txt", &counting_card(12.0, 5.0, 10.0));
    let card_s = card.to_str().expect("utf8");

    // 1. No ignored options -> clean stderr
    let (_, stderr_clean) = run_ok(
        &dir,
        &["combine", "-M", "AsymptoticLimits", card_s, "-n", "Clean"],
    );
    assert!(
        stderr_clean.is_empty(),
        "expected empty stderr, got:\n{stderr_clean}"
    );

    // 2. AsymptoticLimits actually consumes --rAbsAcc, --rRelAcc, --cminDefaultMinimizerTolerance -> clean stderr
    let (_, stderr_asym) = run_ok(
        &dir,
        &[
            "combine",
            "-M",
            "AsymptoticLimits",
            card_s,
            "--rAbsAcc",
            "0.0005",
            "--rRelAcc",
            "0.005",
            "--cminDefaultMinimizerTolerance",
            "0.1",
            "-n",
            "AsymUsed",
        ],
    );
    assert!(
        stderr_asym.is_empty(),
        "AsymptoticLimits consumes acc/tol flags: {stderr_asym}"
    );

    // 3. Passing ignored tuning/minimizer flags (including repeated --cminFallbackAlgo) -> ONE deduplicated stderr notice
    let (_, stderr_ign) = run_ok(
        &dir,
        &[
            "combine",
            "-M",
            "FitDiagnostics",
            card_s,
            "--cminDefaultMinimizerStrategy",
            "0",
            "--cminFallbackAlgo",
            "Minuit2,0:0.1",
            "--cminFallbackAlgo",
            "Minuit2,0:0.2",
            "--cminDefaultMinimizerTolerance",
            "0.01",
            "--stepSize",
            "0.05",
            "--rRelAcc",
            "0.01",
            "--X-rtd",
            "ADDNLL_RECURSIVE=1",
            "-n",
            "Ignored",
        ],
    );
    let notice_lines: Vec<&str> = stderr_ign
        .lines()
        .filter(|l| l.contains("ignored Combine tuning/minimizer option(s)"))
        .collect();
    assert_eq!(
        notice_lines.len(),
        1,
        "expected exactly one deduplicated notice line, got:\n{stderr_ign}"
    );
    let line = notice_lines[0];
    assert_eq!(
        line.matches("--cminFallbackAlgo").count(),
        1,
        "repeated flag must be deduplicated: {line}"
    );
    assert!(line.contains("--cminDefaultMinimizerStrategy"), "{line}");
    assert!(line.contains("--cminDefaultMinimizerTolerance"), "{line}");
    assert!(line.contains("--stepSize"), "{line}");
    assert!(line.contains("--rRelAcc"), "{line}");
    assert!(line.contains("--X-rtd ADDNLL_RECURSIVE=1"), "{line}");
}

// ============================================================================
// 10. CLI-17: Combine v10.3.1 stdout headers and CL/credibility formatting
// ============================================================================

#[test]
fn cli17_combine_stdout_headers_and_cl_formatting() {
    let dir = Scratch::new("cli17-fmt");
    let card = dir.write("card.txt", &counting_card(11.0, 5.0, 10.0));
    let card_s = card.to_str().expect("utf8");

    let (out_hn, _) = run_ok(
        &dir,
        &[
            "combine",
            "-M",
            "HybridNew",
            card_s,
            "--LHCmode",
            "LHC-limits",
            "-T",
            "50",
            "--toysNoSystematics",
            "--rMax",
            "8",
            "--cl",
            "0.95",
            "-s",
            "17",
            "-n",
            "HN95",
        ],
    );
    assert!(out_hn.contains(" -- Hybrid New -- "), "{out_hn}");
    assert!(out_hn.contains("@ 95% CL"), "{out_hn}");

    let (out_bs, _) = run_ok(
        &dir,
        &[
            "combine",
            "-M",
            "BayesianSimple",
            card_s,
            "--cl",
            "0.95",
            "--rMax",
            "10",
            "-n",
            "BS95",
        ],
    );
    assert!(out_bs.contains(" -- BayesianSimple -- "), "{out_bs}");
    assert!(out_bs.contains("@ 95% credibility"), "{out_bs}");

    let (out_bt, _) = run_ok(
        &dir,
        &[
            "combine",
            "-M",
            "BayesianToyMC",
            card_s,
            "--cl",
            "0.90",
            "-i",
            "100",
            "--tries",
            "2",
            "--rMax",
            "10",
            "-s",
            "17",
            "-n",
            "BT90",
        ],
    );
    assert!(out_bt.contains(" -- BayesianToyMC -- "), "{out_bt}");
    assert!(out_bt.contains("@ 90% credibility"), "{out_bt}");
}

// ============================================================================
// 11. CLI-22: Refuse GenerateOnly --saveToys on workspace / parametric inputs
// ============================================================================

#[test]
fn cli22_generate_only_save_toys_refused_on_workspace() {
    let dir = Scratch::new("cli22-gen");
    let toml_path = dir.write("ws.toml", simple_parametric_toml());
    let toml_s = toml_path.to_str().expect("utf8");

    // Refused with --saveToys
    let (_, err) = run_err(
        &dir,
        &[
            "combine",
            "-M",
            "GenerateOnly",
            toml_s,
            "-t",
            "3",
            "-s",
            "7",
            "--saveToys",
        ],
    );
    assert!(
        err.contains("--saveToys") && err.contains("not supported"),
        "{err}"
    );
    assert!(!dir
        .path("hepCombineTest.GenerateOnly.mH120.7.root.toys.json")
        .exists());

    // Succeeds without --saveToys and does not write a non-replayable .toys.json sidecar
    run_ok(
        &dir,
        &[
            "combine",
            "-M",
            "GenerateOnly",
            toml_s,
            "-t",
            "3",
            "-s",
            "7",
        ],
    );
    assert!(dir
        .path("hepCombineTest.GenerateOnly.mH120.7.root")
        .exists());
    assert!(!dir
        .path("hepCombineTest.GenerateOnly.mH120.7.root.toys.json")
        .exists());
}

// ============================================================================
// 12. TEST-07: Default `hepCombine*`/`hepFitDiagnostics*` + opt-in `--combine-filenames`
// ============================================================================

#[test]
fn test07_combine_filenames_opt_in_flag() {
    let dir = Scratch::new("test07-names");
    let card = dir.write("card.txt", &counting_card(12.0, 5.0, 10.0));
    let card_s = card.to_str().expect("utf8");

    // Default filenames remain hepCombine* / hepFitDiagnostics*
    run_ok(
        &dir,
        &["combine", "-M", "FitDiagnostics", card_s, "-n", "Def"],
    );
    assert!(dir.path("hepCombineDef.FitDiagnostics.mH120.root").exists());
    assert!(dir.path("hepFitDiagnosticsDef.root").exists());
    assert!(!dir
        .path("higgsCombineDef.FitDiagnostics.mH120.root")
        .exists());
    assert!(!dir.path("fitDiagnosticsDef.root").exists());

    // Opt-in --combine-filenames switches to higgsCombine* / fitDiagnostics*
    run_ok(
        &dir,
        &[
            "combine",
            "-M",
            "FitDiagnostics",
            "--combine-filenames",
            card_s,
            "-n",
            "Compat",
        ],
    );
    assert!(dir
        .path("higgsCombineCompat.FitDiagnostics.mH120.root")
        .exists());
    assert!(dir.path("fitDiagnosticsCompat.root").exists());
    assert!(!dir
        .path("hepCombineCompat.FitDiagnostics.mH120.root")
        .exists());
    assert!(!dir.path("hepFitDiagnosticsCompat.root").exists());
}

// ============================================================================
// 13. Wave 1A wiring: PHYS-08, PHYS-13, TOY-05, WS-10
// ============================================================================

#[test]
fn wave1a_wiring_phys08_phys13_toy05_ws10() {
    let dir = Scratch::new("wave1a-wire");

    // --- PHYS-08: `-m` propagates into `PhysicsModelSpec::with_mass` (only when explicitly given) ---
    // Pull kappa_V != kappa_F (obs_zz = 45 vs SM 25, obs_bb = 30 vs SM 40) so Gamma_tot(m) shifts with mass
    let higgs_card = dir.write(
        "higgs_cvcf.txt",
        "imax 2\njmax 2\nkmax 1\n\
         bin ch_zz ch_bb\nobservation 45 30\n\
         bin ch_zz ch_zz ch_bb ch_bb\n\
         process ggH_hzz bkg qqH_hbb bkg\n\
         process -1 1 0 1\n\
         rate 10 15 15 25\n\
         lumi lnN 1.02 1.05 1.02 1.05\n",
    );
    let higgs_s = higgs_card.to_str().expect("utf8");

    // Default omitted `-m` (Combine default 120.0) must NOT fail out-of-range — uses model default 125.0
    run_ok(
        &dir,
        &[
            "combine",
            "-M",
            "MultiDimFit",
            higgs_s,
            "--physicsModel",
            "cVcF",
            "--PO",
            "BRU=0",
            "--algo",
            "none",
            "-n",
            "MassDef",
        ],
    );

    // Explicit `-m 125.00` vs `-m 125.38` shift SM Higgs BRs (H->ZZ changes significantly)
    run_ok(
        &dir,
        &[
            "combine",
            "-M",
            "MultiDimFit",
            higgs_s,
            "-m",
            "125.00",
            "--physicsModel",
            "cVcF",
            "--PO",
            "BRU=0",
            "--algo",
            "none",
            "-n",
            "Mass12500",
        ],
    );
    run_ok(
        &dir,
        &[
            "combine",
            "-M",
            "MultiDimFit",
            higgs_s,
            "-m",
            "125.38",
            "--physicsModel",
            "cVcF",
            "--PO",
            "BRU=0",
            "--algo",
            "none",
            "-n",
            "Mass12538",
        ],
    );
    let kv_12500 = column_f64(
        &dir.open("hepCombineMass12500.MultiDimFit.mH125.root"),
        "limit",
        "kappa_V",
    )[0];
    let kv_12538 = column_f64(
        &dir.open("hepCombineMass12538.MultiDimFit.mH125.38.root"),
        "limit",
        "kappa_V",
    )[0];
    let kf_12500 = column_f64(
        &dir.open("hepCombineMass12500.MultiDimFit.mH125.root"),
        "limit",
        "kappa_F",
    )[0];
    let kf_12538 = column_f64(
        &dir.open("hepCombineMass12538.MultiDimFit.mH125.38.root"),
        "limit",
        "kappa_F",
    )[0];
    assert!(
        (kv_12500 - kv_12538).abs() > 1e-4 || (kf_12500 - kf_12538).abs() > 1e-4,
        "explicit -m 125.38 must change cVcF couplings vs -m 125.00: kv=({kv_12500}, {kv_12538}), kf=({kf_12500}, {kf_12538})"
    );

    // Explicit out-of-range `-m 135` (outside YR4 [120, 130] GeV) must error cleanly
    let (_, err_m135) = run_err(
        &dir,
        &[
            "combine",
            "-M",
            "MultiDimFit",
            higgs_s,
            "-m",
            "135",
            "--physicsModel",
            "cVcF",
            "--PO",
            "BRU=0",
            "--algo",
            "none",
        ],
    );
    assert!(
        err_m135.contains("135") || err_m135.contains("mass"),
        "{err_m135}"
    );

    // --- PHYS-13: pyhf JSON import warnings printed to stderr ---
    let pyhf_json = r#"{
        "channels": [{
            "name": "singlechannel",
            "samples": [
                {
                    "name": "signal",
                    "data": [10.0, 15.0],
                    "modifiers": [
                        {"name": "mu", "type": "normfactor", "data": null}
                    ]
                },
                {
                    "name": "background",
                    "data": [50.0, 52.0],
                    "modifiers": [
                        {"name": "bkg_asym", "type": "normsys", "data": {"hi": 1.25, "lo": 0.85}}
                    ]
                }
            ]
        }],
        "observations": [{"name": "singlechannel", "data": [60.0, 67.0]}],
        "measurements": [{"name": "Measurement", "config": {"poi": "mu", "parameters": []}}],
        "version": "1.0.0"
    }"#;
    let pyhf_path = dir.write("pyhf_asym.json", pyhf_json);
    let (_, pyhf_stderr) = run_ok(
        &dir,
        &[
            "combine",
            "-M",
            "FitDiagnostics",
            pyhf_path.to_str().expect("utf8"),
            "-n",
            "PyhfWarn",
        ],
    );
    assert!(
        pyhf_stderr.contains("pyhf import approximation") && pyhf_stderr.contains("bkg_asym"),
        "expected PHYS-13 pyhf import warning on stderr, got:\n{pyhf_stderr}"
    );

    // --- TOY-05: GoodnessOfFit --algo KS honors --expectSignal (multi-bin channel so CDF differs) ---
    let gof_pyhf = r#"{
        "channels": [{
            "name": "sr",
            "samples": [
                {
                    "name": "signal",
                    "data": [0.5, 1.0, 20.0, 1.0, 0.5],
                    "modifiers": [
                        {"name": "r", "type": "normfactor", "data": null}
                    ]
                },
                {
                    "name": "background",
                    "data": [25.0, 22.0, 20.0, 18.0, 15.0],
                    "modifiers": [
                        {"name": "lumi", "type": "normsys", "data": {"hi": 1.05, "lo": 0.95}}
                    ]
                }
            ]
        }],
        "observations": [{"name": "sr", "data": [26.0, 23.0, 42.0, 19.0, 15.0]}],
        "measurements": [{"name": "Measurement", "config": {"poi": "r", "parameters": []}}],
        "version": "1.0.0"
    }"#;
    let gof_card = dir.write("gof_multi.json", gof_pyhf);
    let gof_s = gof_card.to_str().expect("utf8");
    run_ok(
        &dir,
        &[
            "combine",
            "-M",
            "GoodnessOfFit",
            gof_s,
            "--algo",
            "KS",
            "-t",
            "20",
            "-s",
            "42",
            "--expectSignal",
            "0",
            "-n",
            "KS0",
        ],
    );
    run_ok(
        &dir,
        &[
            "combine",
            "-M",
            "GoodnessOfFit",
            gof_s,
            "--algo",
            "KS",
            "-t",
            "20",
            "-s",
            "42",
            "--expectSignal",
            "5",
            "-n",
            "KS5",
        ],
    );
    let ks0 = column_f64(
        &dir.open("hepCombineKS0.GoodnessOfFit.mH120.42.root"),
        "limit",
        "limit",
    );
    let ks5 = column_f64(
        &dir.open("hepCombineKS5.GoodnessOfFit.mH120.42.root"),
        "limit",
        "limit",
    );
    assert_eq!(ks0.len(), 20);
    assert_eq!(ks5.len(), 20);
    assert!(
        ks0.iter().zip(&ks5).any(|(a, b)| (a - b).abs() > 1e-6),
        "GoodnessOfFit --algo KS toys must depend on --expectSignal (TOY-05): ks0={ks0:?}, ks5={ks5:?}"
    );

    // --- WS-10: CompiledWorkspace.warnings surfaced once on stderr for parametric datacard ---
    let root_ws = wave3_fixture("hgg_multipdf_ws.root");
    let param_card = dir.write(
        "param_warn.txt",
        &format!(
            "imax 1\njmax 1\nkmax *\n\
             shapes data_obs ch1 {root_ws} w:data_unw\n\
             shapes sig ch1 {root_ws} w:sig_dcb\n\
             shapes bkg ch1 {root_ws} w:bkg_multipdf\n\
             bin ch1\nobservation -1\n\
             bin ch1 ch1\nprocess sig bkg\nprocess 0 1\nrate 10.0 10.0\n\
             bkg_scale rateParam ch1 bkg 1.0 [0.05,50.0]\n\
             pdf_index discrete\n\
             orphan_pdf_index discrete\n"
        ),
    );
    let (_, ws_stderr) = run_ok(
        &dir,
        &[
            "combine",
            "-M",
            "FitDiagnostics",
            param_card.to_str().expect("utf8"),
            "--setParameters",
            "MH=125,sig_sigma=1.5,sig_a1=1.8,sig_n1=3.5,sig_a2=2.1,sig_n2=4.5,pdf_index=0",
            "--freezeParameters",
            "MH,sig_sigma,sig_a1,sig_n1,sig_a2,sig_n2,pdf_index",
            "-n",
            "WsWarn",
        ],
    );
    let ws_warn_count = ws_stderr.matches("orphan_pdf_index").count();
    assert_eq!(
        ws_warn_count, 1,
        "expected WS-10 CompiledWorkspace warning to be surfaced exactly once, got:\n{ws_stderr}"
    );
}
