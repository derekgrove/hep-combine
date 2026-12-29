//! Wave 4 Combine Parity Expansion test suite for Toys & Combine CLI (`CLI-10`, `CLI-11`,
//! `CLI-13`, `CLI-14`, `CLI-18`, `CLI-22`, `TOY-01`, `TOY-02`, `TOY-06`, `TOY-07`, `TOY-10`,
//! `hep-root 0.8.0` RooStats / RooFit decoding):
//!
//! 1. `-t 5` toy loops across `FitDiagnostics`, `MultiDimFit`, `Significance`, `AsymptoticLimits`,
//!    `HybridNew` (`-t 5 -T M`), and `FeldmanCousins` (`-t 5 -T M`) — `iToy = 1..=5` rows in
//!    ROOT `limit` / `tree_fit_sb` / `tree_fit_b` trees, bit-determinism with `-s`, and
//!    `FitDiagnostics -t -1 --toysFrequentist`.
//! 2. `--saveToys` -> `--toysFile` round-trip (both `.toys.json` and pure ROOT `toys/toy_N`
//!    without `.toys.json`, plus `--pickToy`) AND reading REAL CMS Combine v10.3.1-generated
//!    `toys/toy_N` (+ `toys/toy_N_snapshot`) and `HybridNew` grid ROOT files (`toys/HypoTestResult_*`)
//!    when local Combine binary is available.
//! 3. `HybridNew` `--frequentist`, `--generateNuisances`, `--fitNuisances`, `--testStat TEV`,
//!    `--fork 2` (bit-identical to `--fork 1`), small-`CLb` adaptive refinement (`TOY-01`), and
//!    `FeldmanCousins` bisection + auto-range extension (`TOY-06`, `TOY-10`) + `--lowerLimit`
//!    (`CLI-11`) + `LHCFC` sign-flip test statistic rule (`TOY-07`).
//! 4. `MultiDimFit` `--saveSpecifiedNuis`, `--saveSpecifiedFunc`, `--saveSpecifiedIndex`,
//!    `--algo impact -P <nuis>` (`CLI-10`, binned & workspace), `--combineFilenames` /
//!    `--higgsCombineName`, `-S 0`, `--startFromPreFit 1`, `--rAbsAcc`/`--rRelAcc`/`--stepSize`/
//!    `--setRobustFitTolerance`/`--setCrossingTolerance`, and `--minos none|poi|all` (`CLI-13`).

use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::sync::atomic::{AtomicU64, Ordering};

use hep_combine::datacard;
use hep_combine::model::Model;
use hep_combine::toys::{self, HybridNewOptions, HybridRule, TestStatKind, ToyMode};
use hep_root::columns::Kind;
use hep_root::file::latest_cycles;
use hep_root::{LocalFile, RootFile};

const BIN: &str = env!("CARGO_BIN_EXE_hep-combine");
const LOCAL_COMBINE_BIN: &str = "/Users/derekgrove/Analysis/KU_SUSY_framework/combine/bin/combine";
const LOCAL_COMBINE_LIB: &str = "/Users/derekgrove/Analysis/KU_SUSY_framework/combine/lib";
static COUNTER: AtomicU64 = AtomicU64::new(0);

struct Scratch(PathBuf);

impl Scratch {
    fn new(tag: &str) -> Self {
        let id = COUNTER.fetch_add(1, Ordering::Relaxed);
        let dir = PathBuf::from(env!("CARGO_TARGET_TMPDIR"))
            .join(format!("wave4-toys-cli-{tag}-{}-{id}", std::process::id()));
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

fn column_i32(file: &RootFile<LocalFile>, tree: &str, branch: &str) -> Vec<i32> {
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
        Kind::I32 => v
            .bytes
            .chunks_exact(4)
            .map(|c| i32::from_le_bytes(c.try_into().expect("i32 chunk")))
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

fn counting_card(obs: f64, sig: f64, bkg: f64) -> String {
    format!(
        "imax 1\njmax 1\nkmax 1\n\
         bin ch1\nobservation {obs}\n\
         bin ch1 ch1\nprocess sig bkg\nprocess 0 1\nrate {sig} {bkg}\n\
         lumi lnN 1.05 1.10\n"
    )
}

fn fake_shape_card(obs: f64, sig: f64, bkg: f64) -> String {
    format!(
        "imax 1\njmax 1\nkmax 1\n\
         shapes * * FAKE\n\
         bin ch1\nobservation {obs}\n\
         bin ch1 ch1\nprocess sig bkg\nprocess 0 1\nrate {sig} {bkg}\n\
         lumi lnN 1.05 1.10\n"
    )
}

fn two_channel_formula_card() -> &'static str {
    "imax 2\n\
     jmax 1\n\
     kmax *\n\
     bin ch1 ch2\n\
     observation 18 35\n\
     bin ch1 ch1 ch2 ch2\n\
     process sig bkg sig bkg\n\
     process 0 1 0 1\n\
     rate 6 10 8 25\n\
     lumi lnN 1.05 1.08 1.05 1.08\n\
     bkg_norm rateParam * bkg 1.0 [0.2,3.0]\n\
     scale_f rateParam ch1 sig (1.0+0.1*@0) lumi\n"
}

fn simple_parametric_toml() -> &'static str {
    r#"
[workspace]
name = "simple_wave4"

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

fn wave3_fixture(name: &str) -> String {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/vectors/wave3")
        .join(name)
        .to_string_lossy()
        .into_owned()
}

// ============================================================================
// 1. `-t N` Toy Loops (`iToy = 1..5`) & `-t -1 --toysFrequentist`
// ============================================================================

#[test]
fn toy_loop_fit_diagnostics_i_toy_and_determinism() {
    let dir = Scratch::new("fd-toys");
    let card = dir.write("card.txt", &counting_card(20.0, 10.0, 10.0));
    let card_s = card.to_str().expect("utf8 path");

    // Run 1: seed 42
    run_ok(
        &dir,
        &[
            "combine",
            "-M",
            "FitDiagnostics",
            card_s,
            "-n",
            "RunA",
            "-t",
            "5",
            "-s",
            "42",
            "--expectSignal",
            "1.0",
            "--toysFrequentist",
        ],
    );
    // Run 2: same seed 42 (must be bit-identical)
    run_ok(
        &dir,
        &[
            "combine",
            "-M",
            "FitDiagnostics",
            card_s,
            "-n",
            "RunB",
            "-t",
            "5",
            "-s",
            "42",
            "--expectSignal",
            "1.0",
            "--toysFrequentist",
        ],
    );
    // Run 3: different seed 99
    run_ok(
        &dir,
        &[
            "combine",
            "-M",
            "FitDiagnostics",
            card_s,
            "-n",
            "RunC",
            "-t",
            "5",
            "-s",
            "99",
            "--expectSignal",
            "1.0",
            "--toysFrequentist",
        ],
    );

    let lim_a = dir.open("hepCombineRunA.FitDiagnostics.mH120.42.root");
    let itoys_a = column_i32(&lim_a, "limit", "iToy");
    // 4 rows per toy (0.5, 0.16, 0.84, -1.0) * 5 toys = 20 rows
    assert_eq!(itoys_a.len(), 20);
    for t in 1..=5 {
        let count = itoys_a.iter().filter(|&&x| x == t).count();
        assert_eq!(count, 4, "expected 4 limit rows for iToy={t}, got {count}");
    }

    let fd_a = dir.open("hepFitDiagnosticsRunA.root");
    let fd_b = dir.open("hepFitDiagnosticsRunB.root");
    let fd_c = dir.open("hepFitDiagnosticsRunC.root");

    assert_eq!(
        column_i32(&fd_a, "tree_fit_sb", "iToy"),
        vec![1, 2, 3, 4, 5]
    );
    assert_eq!(column_i32(&fd_a, "tree_fit_b", "iToy"), vec![1, 2, 3, 4, 5]);
    let r_a = column_f64(&fd_a, "tree_fit_sb", "r");
    let r_b = column_f64(&fd_b, "tree_fit_sb", "r");
    let r_c = column_f64(&fd_c, "tree_fit_sb", "r");
    assert_eq!(r_a.len(), 5);
    assert_eq!(r_a, r_b, "same seed must yield bit-identical toy fits");
    assert_ne!(r_a, r_c, "different seeds must yield distinct toy fits");
}

#[test]
fn fit_diagnostics_asimov_toys_frequentist() {
    let dir = Scratch::new("fd-asimov-freq");
    let card = dir.write("card.txt", &counting_card(24.0, 10.0, 10.0));
    let card_s = card.to_str().expect("utf8 path");

    run_ok(
        &dir,
        &[
            "combine",
            "-M",
            "FitDiagnostics",
            card_s,
            "-t",
            "-1",
            "--toysFrequentist",
            "--expectSignal",
            "1.5",
        ],
    );
    let fd = dir.open("hepFitDiagnosticsTest.root");
    let r_vals = column_f64(&fd, "tree_fit_sb", "r");
    assert_eq!(r_vals.len(), 1);
    assert!(
        (r_vals[0] - 1.5).abs() < 1e-3,
        "frequentist Asimov at expectSignal=1.5 should recover r=1.5, got {}",
        r_vals[0]
    );
    let lim = dir.open("hepCombineTest.FitDiagnostics.mH120.root");
    let itoys = column_i32(&lim, "limit", "iToy");
    assert!(itoys.iter().all(|&x| x == -1));
}

#[test]
fn toy_loop_multidimfit_significance_and_asymptotic_limits() {
    let dir = Scratch::new("mdf-sig-asym-toys");
    let card = dir.write("card.txt", &counting_card(22.0, 10.0, 10.0));
    let card_s = card.to_str().expect("utf8 path");

    // 1. MultiDimFit --algo singles -t 5
    run_ok(
        &dir,
        &[
            "combine",
            "-M",
            "MultiDimFit",
            card_s,
            "--algo",
            "singles",
            "-t",
            "5",
            "-s",
            "42",
            "--expectSignal",
            "1.0",
        ],
    );
    run_ok(
        &dir,
        &[
            "combine",
            "-M",
            "MultiDimFit",
            card_s,
            "-n",
            "Det",
            "--algo",
            "singles",
            "-t",
            "5",
            "-s",
            "42",
            "--expectSignal",
            "1.0",
        ],
    );
    let mdf1 = dir.open("hepCombineTest.MultiDimFit.mH120.42.root");
    let mdf2 = dir.open("hepCombineDet.MultiDimFit.mH120.42.root");
    let mdf_itoys = column_i32(&mdf1, "limit", "iToy");
    assert_eq!(mdf_itoys.len(), 15, "3 rows/toy * 5 toys = 15 rows");
    for t in 1..=5 {
        assert_eq!(mdf_itoys.iter().filter(|&&x| x == t).count(), 3);
    }
    assert_eq!(
        column_f64(&mdf1, "limit", "r"),
        column_f64(&mdf2, "limit", "r"),
        "MultiDimFit -t 5 must be deterministic with -s"
    );

    // 2. Significance -t 5
    run_ok(
        &dir,
        &[
            "combine",
            "-M",
            "Significance",
            card_s,
            "-t",
            "5",
            "-s",
            "42",
            "--expectSignal",
            "1.0",
        ],
    );
    let sig_f = dir.open("hepCombineTest.Significance.mH120.42.root");
    assert_eq!(column_i32(&sig_f, "limit", "iToy"), vec![1, 2, 3, 4, 5]);
    let sig_vals = column_f64(&sig_f, "limit", "limit");
    assert!(sig_vals.iter().all(|v| v.is_finite() && *v >= 0.0));

    // 3. AsymptoticLimits -t 5
    run_ok(
        &dir,
        &[
            "combine",
            "-M",
            "AsymptoticLimits",
            card_s,
            "-t",
            "5",
            "-s",
            "42",
            "--toysNoSystematics",
        ],
    );
    let asym_f = dir.open("hepCombineTest.AsymptoticLimits.mH120.42.root");
    let asym_itoys = column_i32(&asym_f, "limit", "iToy");
    assert_eq!(asym_itoys.len(), 30, "6 rows/toy * 5 toys = 30 rows");
    for t in 1..=5 {
        assert_eq!(asym_itoys.iter().filter(|&&x| x == t).count(), 6);
    }
    let asym_lim = column_f64(&asym_f, "limit", "limit");
    assert!(asym_lim.iter().all(|v| v.is_finite() && *v > 0.0));
}

#[test]
fn toy_loop_hybrid_new_and_feldman_cousins() {
    let dir = Scratch::new("hn-fc-toys");
    let card = dir.write("card.txt", &counting_card(12.0, 10.0, 10.0));
    let card_s = card.to_str().expect("utf8 path");

    // CLI-05 protection preserved: -t without -T still fails with guidance naming -T
    let (_, err_hn) = run_err(&dir, &["combine", "-M", "HybridNew", card_s, "-t", "5"]);
    assert!(err_hn.contains("-T") && err_hn.contains("-t 5"));
    let (_, err_fc) = run_err(
        &dir,
        &["combine", "-M", "FeldmanCousins", card_s, "-t", "5"],
    );
    assert!(err_fc.contains("-T") && err_fc.contains("-t 5"));

    // HybridNew -t 5 -T 30 --singlePoint 1.5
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
            "1.5",
            "-t",
            "5",
            "-T",
            "30",
            "-s",
            "42",
        ],
    );
    run_ok(
        &dir,
        &[
            "combine",
            "-M",
            "HybridNew",
            card_s,
            "-n",
            "Det",
            "--LHCmode",
            "LHC-limits",
            "--singlePoint",
            "1.5",
            "-t",
            "5",
            "-T",
            "30",
            "-s",
            "42",
        ],
    );
    let hn1 = dir.open("hepCombineTest.HybridNew.mH120.42.root");
    let hn2 = dir.open("hepCombineDet.HybridNew.mH120.42.root");
    assert_eq!(column_i32(&hn1, "limit", "iToy"), vec![1, 2, 3, 4, 5]);
    assert_eq!(
        column_f64(&hn1, "limit", "limit"),
        column_f64(&hn2, "limit", "limit"),
        "HybridNew -t 5 -T 30 must be deterministic with -s"
    );

    // FeldmanCousins -t 5 -T 30 --singlePoint 1.0
    run_ok(
        &dir,
        &[
            "combine",
            "-M",
            "FeldmanCousins",
            card_s,
            "--singlePoint",
            "1.0",
            "-t",
            "5",
            "-T",
            "30",
            "-s",
            "42",
        ],
    );
    let fc1 = dir.open("hepCombineTest.FeldmanCousins.mH120.42.root");
    assert_eq!(column_i32(&fc1, "limit", "iToy"), vec![1, 2, 3, 4, 5]);
    let pvals = column_f64(&fc1, "limit", "limit");
    assert!(pvals
        .iter()
        .all(|p| p.is_finite() && (0.0..=1.0).contains(p)));
}

// ============================================================================
// 2. Combine-Compatible `toys/toy_N` & `HybridNew` Grid ROOT I/O
// ============================================================================

#[test]
fn save_toys_and_replay_root_roundtrip_and_pick_toy() {
    let dir = Scratch::new("save-replay-toys");
    let card = dir.write("card.txt", &counting_card(22.0, 10.0, 10.0));
    let card_s = card.to_str().expect("utf8 path");

    // Generate 5 frequentist toys and save them
    run_ok(
        &dir,
        &[
            "combine",
            "-M",
            "GenerateOnly",
            card_s,
            "-t",
            "5",
            "-s",
            "77",
            "--expectSignal",
            "1.0",
            "--toysFrequentist",
            "--saveToys",
        ],
    );
    let gen_root = dir.path("hepCombineTest.GenerateOnly.mH120.77.root");
    let gen_json = dir.path("hepCombineTest.GenerateOnly.mH120.77.root.toys.json");
    assert!(gen_root.is_file());
    assert!(gen_json.is_file());

    // Verify ROOT file itself contains toys/toy_1..5 and toys/toy_1_snapshot..5
    {
        let f = dir.open("hepCombineTest.GenerateOnly.mH120.77.root");
        let keys = f.directory_keys_at("toys").expect("toys directory keys");
        let names: Vec<String> = latest_cycles(&keys)
            .into_iter()
            .map(|k| k.name.clone())
            .collect();
        for k in 1..=5 {
            assert!(
                names.contains(&format!("toy_{k}")),
                "missing toys/toy_{k} in ROOT file: {names:?}"
            );
            assert!(
                names.contains(&format!("toy_{k}_snapshot")),
                "missing toys/toy_{k}_snapshot in ROOT file: {names:?}"
            );
        }
    }

    // Replay toy #3 from JSON sidecar first
    run_ok(
        &dir,
        &[
            "combine",
            "-M",
            "FitDiagnostics",
            card_s,
            "-n",
            "FromJson",
            "--toysFile",
            gen_json.to_str().expect("utf8"),
            "--pickToy",
            "3",
        ],
    );
    // Delete the JSON sidecar to prove pure ROOT `toys/toy_N` replay works standalone!
    std::fs::remove_file(&gen_json).expect("remove sidecar json");
    assert!(!gen_json.exists());

    run_ok(
        &dir,
        &[
            "combine",
            "-M",
            "FitDiagnostics",
            card_s,
            "-n",
            "FromRoot",
            "--toysFile",
            gen_root.to_str().expect("utf8"),
            "--pickToy",
            "3",
        ],
    );
    let fd_json = dir.open("hepFitDiagnosticsFromJson.root");
    let fd_root = dir.open("hepFitDiagnosticsFromRoot.root");
    let r_json = column_f64(&fd_json, "tree_fit_sb", "r")[0];
    let r_root = column_f64(&fd_root, "tree_fit_sb", "r")[0];
    assert!(
        (r_json - r_root).abs() < 1e-9,
        "pure ROOT toys/toy_3 replay ({r_root}) must match .toys.json ({r_json})"
    );
    let lim_root = dir.open("hepCombineFromRoot.FitDiagnostics.mH120.root");
    assert!(column_i32(&lim_root, "limit", "iToy")
        .iter()
        .all(|&x| x == 3));

    // Replay all 5 toys from pure ROOT into Significance -t 5
    run_ok(
        &dir,
        &[
            "combine",
            "-M",
            "Significance",
            card_s,
            "-n",
            "ReplayAll",
            "--toysFile",
            gen_root.to_str().expect("utf8"),
            "-t",
            "5",
        ],
    );
    let sig_rep = dir.open("hepCombineReplayAll.Significance.mH120.123456.root");
    assert_eq!(column_i32(&sig_rep, "limit", "iToy"), vec![1, 2, 3, 4, 5]);

    // Also verify `--saveToys` directly on AsymptoticLimits -t 3 embeds toys/toy_1..3 in ROOT
    run_ok(
        &dir,
        &[
            "combine",
            "-M",
            "AsymptoticLimits",
            card_s,
            "-n",
            "WithToys",
            "-t",
            "3",
            "-s",
            "55",
            "--saveToys",
        ],
    );
    let asym_f = dir.open("hepCombineWithToys.AsymptoticLimits.mH120.55.root");
    let keys = asym_f
        .directory_keys_at("toys")
        .expect("toys directory in AsymptoticLimits");
    let names: Vec<String> = latest_cycles(&keys)
        .into_iter()
        .map(|k| k.name.clone())
        .collect();
    assert!(names.contains(&"toy_1".to_string()));
    assert!(names.contains(&"toy_2".to_string()));
    assert!(names.contains(&"toy_3".to_string()));
}

#[test]
fn read_real_combine_v10_toys_root_and_hybrid_grid_root() {
    if !Path::new(LOCAL_COMBINE_BIN).is_file() {
        eprintln!(
            "skipping live Combine v10.3.1 ROOT interop check ({LOCAL_COMBINE_BIN} not present)"
        );
        return;
    }

    let dir = Scratch::new("real-combine-interop");
    let combine_bin_dir = Path::new(LOCAL_COMBINE_BIN)
        .parent()
        .expect("combine bin dir")
        .to_string_lossy()
        .to_string();
    let combined_path = match std::env::var("PATH") {
        Ok(p) if !p.is_empty() => format!("{combine_bin_dir}:{p}"),
        _ => combine_bin_dir,
    };
    let run_combine = |args: &[&str]| -> Output {
        Command::new(LOCAL_COMBINE_BIN)
            .current_dir(&dir.0)
            .env("PATH", &combined_path)
            .env("DYLD_LIBRARY_PATH", LOCAL_COMBINE_LIB)
            .args(args)
            .output()
            .expect("execute local Combine v10.3.1")
    };

    // 1. Counting card: real Combine GenerateOnly -> toys/toy_1..3 RooDataSet (`n_obs_binch1`)
    let card_cnt = dir.write("cnt.txt", &counting_card(15.0, 10.0, 10.0));
    let cnt_s = card_cnt.to_str().expect("utf8");
    let out_cnt = run_combine(&[
        "-M",
        "GenerateOnly",
        cnt_s,
        "-n",
        "_cnt",
        "-t",
        "3",
        "-s",
        "42",
        "--saveToys",
    ]);
    assert!(
        out_cnt.status.success(),
        "local Combine counting GenerateOnly failed: {}",
        String::from_utf8_lossy(&out_cnt.stderr)
    );
    let cnt_root = dir.path("higgsCombine_cnt.GenerateOnly.mH120.42.root");
    let dc_cnt = datacard::parse(cnt_s, &counting_card(15.0, 10.0, 10.0)).expect("parse card");
    let model_cnt = Model::new(&dc_cnt, None).expect("build model");
    let loaded_cnt = toys::load_toys_from_root(&cnt_root, &model_cnt)
        .expect("load real Combine counting toys/toy_N via hep-root 0.8.0");
    assert_eq!(loaded_cnt.len(), 3);
    assert!(loaded_cnt
        .iter()
        .all(|t| t.n_obs.len() == 1 && t.n_obs[0] >= 0.0));

    // Replay real Combine counting toy #2 through hep-combine FitDiagnostics
    run_ok(
        &dir,
        &[
            "combine",
            "-M",
            "FitDiagnostics",
            cnt_s,
            "-n",
            "ReplayCnt",
            "--toysFile",
            cnt_root.to_str().expect("utf8"),
            "--pickToy",
            "2",
        ],
    );
    let lim_cnt = dir.open("hepCombineReplayCnt.FitDiagnostics.mH120.root");
    assert!(column_i32(&lim_cnt, "limit", "iToy")
        .iter()
        .all(|&x| x == 2));

    // 2. Shape card (`shapes * * FAKE`): real Combine frequentist toys + `RooArgSet` `_snapshot`
    let card_sh = dir.write("fake_shape.txt", &fake_shape_card(18.0, 10.0, 10.0));
    let sh_s = card_sh.to_str().expect("utf8");
    let out_sh = run_combine(&[
        "-M",
        "GenerateOnly",
        sh_s,
        "-n",
        "_sh",
        "-t",
        "3",
        "-s",
        "42",
        "--toysFrequentist",
        "--saveToys",
    ]);
    assert!(
        out_sh.status.success(),
        "local Combine shape GenerateOnly failed: {}",
        String::from_utf8_lossy(&out_sh.stderr)
    );
    let sh_root = dir.path("higgsCombine_sh.GenerateOnly.mH120.42.root");
    let dc_sh = datacard::parse(sh_s, &fake_shape_card(18.0, 10.0, 10.0)).expect("parse card");
    let model_sh = Model::new(&dc_sh, None).expect("build model");
    let loaded_sh = toys::load_toys_from_root(&sh_root, &model_sh)
        .expect("load real Combine shape toys/toy_N + _snapshot via hep-root 0.8.0");
    assert_eq!(loaded_sh.len(), 3);
    // Frequentist snapshot must have populated non-identical gobs for `lumi` across toys
    let lumi_idx = model_sh
        .names
        .iter()
        .position(|n| n == "lumi")
        .expect("lumi idx");
    let gobs_lumi: Vec<f64> = loaded_sh.iter().map(|t| t.gobs[lumi_idx]).collect();
    assert!(
        gobs_lumi.iter().any(|&g| (g - 0.0).abs() > 1e-6),
        "expected frequentist snapshot gobs[lumi] to be populated from RooArgSet, got {gobs_lumi:?}"
    );

    // 3. Real Combine HybridNew grid ROOT files (`toys/HypoTestResult_*`) -> `--readHybridResults`
    let mut grid_paths = Vec::new();
    for (tag, r_val) in [("r05", "0.5"), ("r15", "1.5"), ("r30", "3.0")] {
        let out_hn = run_combine(&[
            "-M",
            "HybridNew",
            sh_s,
            "-n",
            tag,
            "--LHCmode",
            "LHC-limits",
            "--singlePoint",
            r_val,
            "-T",
            "120",
            "-s",
            "42",
            "--saveToys",
            "--saveHybridResult",
        ]);
        assert!(
            out_hn.status.success(),
            "local Combine HybridNew {tag} failed: {}",
            String::from_utf8_lossy(&out_hn.stderr)
        );
        grid_paths.push(dir.path(&format!("higgsCombine{tag}.HybridNew.mH120.42.root")));
    }

    // Verify hep-root 0.8.0 decodes all 3 Combine HypoTestResult files cleanly
    for (gp, expected_r) in grid_paths.iter().zip([0.5, 1.5, 3.0]) {
        let g = toys::load_grid_from_root(gp, Some("r"))
            .unwrap_or_else(|e| panic!("load_grid_from_root {}: {e}", gp.display()));
        assert_eq!(g.points.len(), 1);
        assert!((g.points[0].r - expected_r).abs() < 1e-6);
        assert!(!g.points[0].q_sb.is_empty());
        assert!(!g.points[0].q_b.is_empty());
        assert!(g.points[0].cls.is_finite() && g.points[0].clb > 0.0);
    }

    // Run hep-combine `--readHybridResults` directly on the 3 REAL Combine ROOT files (no datacard!)
    let g0 = grid_paths[0].to_str().expect("utf8");
    let g1 = grid_paths[1].to_str().expect("utf8");
    let g2 = grid_paths[2].to_str().expect("utf8");
    run_ok(
        &dir,
        &[
            "combine",
            "-M",
            "HybridNew",
            "-n",
            "FromCombineObs",
            "--readHybridResults",
            "--grid",
            g0,
            "--grid",
            g1,
            "--grid",
            g2,
        ],
    );
    let obs_f = dir.open("hepCombineFromCombineObs.HybridNew.mH120.root");
    let obs_lim = column_f64(&obs_f, "limit", "limit")[0];
    assert!(
        obs_lim > 0.5 && obs_lim < 3.0,
        "observed limit from Combine HybridNew ROOT grid should lie in (0.5, 3.0), got {obs_lim}"
    );

    // Also compute expected median (`--expectedFromGrid 0.5`) from the same real Combine ROOT files
    run_ok(
        &dir,
        &[
            "combine",
            "-M",
            "HybridNew",
            "-n",
            "FromCombineExp",
            "--readHybridResults",
            "--expectedFromGrid",
            "0.5",
            "--grid",
            g0,
            "--grid",
            g1,
            "--grid",
            g2,
        ],
    );
    let exp_f = dir.open("hepCombineFromCombineExp.HybridNew.mH120.quant0.500.root");
    let exp_lim = column_f64(&exp_f, "limit", "limit")[0];
    assert!(
        exp_lim > 0.5 && exp_lim < 3.0,
        "expected limit from Combine HybridNew ROOT grid should lie in (0.5, 3.0), got {exp_lim}"
    );
}

// ============================================================================
// 3. `HybridNew` & `FeldmanCousins` Parity
// ============================================================================

#[test]
fn hybrid_new_frequentist_nuisance_controls_tev_fork_and_small_clb() {
    let dir = Scratch::new("hn-parity");
    let card = dir.write("card.txt", &counting_card(12.0, 10.0, 10.0));
    let card_s = card.to_str().expect("utf8 path");

    // 1. `--frequentist` matches `--toysFrequentist` bit-for-bit
    run_ok(
        &dir,
        &[
            "combine",
            "-M",
            "HybridNew",
            card_s,
            "-n",
            "FreqA",
            "--frequentist",
            "--testStat",
            "LHC",
            "--singlePoint",
            "1.5",
            "-T",
            "40",
            "-s",
            "42",
        ],
    );
    run_ok(
        &dir,
        &[
            "combine",
            "-M",
            "HybridNew",
            card_s,
            "-n",
            "FreqB",
            "--toysFrequentist",
            "--testStat",
            "LHC",
            "--singlePoint",
            "1.5",
            "-T",
            "40",
            "-s",
            "42",
        ],
    );
    let fa = column_f64(
        &dir.open("hepCombineFreqA.HybridNew.mH120.42.root"),
        "limit",
        "limit",
    )[0];
    let fb = column_f64(
        &dir.open("hepCombineFreqB.HybridNew.mH120.42.root"),
        "limit",
        "limit",
    )[0];
    assert_eq!(fa, fb, "--frequentist must match --toysFrequentist exactly");

    // 2. `--generateNuisances` & `--fitNuisances` combinations
    run_ok(
        &dir,
        &[
            "combine",
            "-M",
            "HybridNew",
            card_s,
            "-n",
            "Gen0Fit1",
            "--testStat",
            "LHC",
            "--generateNuisances",
            "0",
            "--fitNuisances",
            "1",
            "--singlePoint",
            "1.5",
            "-T",
            "40",
            "-s",
            "42",
        ],
    );
    run_ok(
        &dir,
        &[
            "combine",
            "-M",
            "HybridNew",
            card_s,
            "-n",
            "Gen0Fit0",
            "--testStat",
            "LHC",
            "--generateNuisances",
            "0",
            "--fitNuisances",
            "0",
            "--singlePoint",
            "1.5",
            "-T",
            "40",
            "-s",
            "42",
        ],
    );
    let g0f1 = column_f64(
        &dir.open("hepCombineGen0Fit1.HybridNew.mH120.42.root"),
        "limit",
        "limit",
    )[0];
    let g0f0 = column_f64(
        &dir.open("hepCombineGen0Fit0.HybridNew.mH120.42.root"),
        "limit",
        "limit",
    )[0];
    assert!(g0f1.is_finite() && g0f0.is_finite());

    // 3. `--testStat TEV`
    run_ok(
        &dir,
        &[
            "combine",
            "-M",
            "HybridNew",
            card_s,
            "-n",
            "Tev",
            "--testStat",
            "TEV",
            "--singlePoint",
            "1.5",
            "-T",
            "40",
            "-s",
            "42",
        ],
    );
    let tev_cls = column_f64(
        &dir.open("hepCombineTev.HybridNew.mH120.42.root"),
        "limit",
        "limit",
    )[0];
    assert!(tev_cls.is_finite() && tev_cls >= 0.0);

    // 4. `--fork 1` vs `--fork 2` bit-identical + Convergence reporting (`TOY-02`)
    let (out1, _) = run_ok(
        &dir,
        &[
            "combine",
            "-M",
            "HybridNew",
            card_s,
            "-n",
            "Fork1",
            "--LHCmode",
            "LHC-limits",
            "-T",
            "60",
            "-s",
            "42",
            "--fork",
            "1",
        ],
    );
    let (out2, _) = run_ok(
        &dir,
        &[
            "combine",
            "-M",
            "HybridNew",
            card_s,
            "-n",
            "Fork2",
            "--LHCmode",
            "LHC-limits",
            "-T",
            "60",
            "-s",
            "42",
            "--fork",
            "2",
        ],
    );
    assert!(
        out1.contains("Convergence:"),
        "missing convergence status line:\n{out1}"
    );
    assert!(
        out2.contains("Convergence:"),
        "missing convergence status line:\n{out2}"
    );
    let fk1 = column_f64(
        &dir.open("hepCombineFork1.HybridNew.mH120.42.root"),
        "limit",
        "limit",
    )[0];
    let fk2 = column_f64(
        &dir.open("hepCombineFork2.HybridNew.mH120.42.root"),
        "limit",
        "limit",
    )[0];
    assert_eq!(fk1, fk2, "--fork 1 and --fork 2 must be bit-identical");

    // 5. Small-CLb adaptive refinement (`TOY-01`):
    //    (a) ~2-sigma downward fluctuation (obs=5, bkg=12): initial n_b=15 has k_b < 5, so
    //        adaptive refinement expands q_b beyond 15 and resolves CLb > 0 and finite CLs.
    let def_card = counting_card(5.0, 5.0, 12.0);
    let dc = datacard::parse("deficit.txt", &def_card).expect("parse deficit card");
    let def_model = Model::new(&dc, None).expect("deficit model");
    let opts = HybridNewOptions::default()
        .with_test_stat(TestStatKind::Lhc)
        .with_toy_mode(ToyMode::Frequentist)
        .with_rule(HybridRule::Cls)
        .with_toys_per_point(60)
        .with_seed(42);
    let pt = toys::eval_hypo_test_with_clb_refinement(&def_model, 1.0, &opts)
        .expect("adaptive small-CLb single point");
    assert!(
        pt.q_b.len() > 15,
        "small-CLb deficit should adaptively grow B-only toy pool beyond initial n_b=15, got {}",
        pt.q_b.len()
    );
    assert!(
        pt.clb > 0.0 && pt.cls.is_finite(),
        "adaptive refinement must resolve small CLb cleanly (clb={}, cls={})",
        pt.clb,
        pt.cls
    );

    //    (b) Extreme deficit (obs=0, bkg=30) with small budget hits adaptive cap without ever
    //        silently clamping CLs to 0.0 (`TOY-01`: CLb == 0 -> CLs = NaN).
    let ext_card = counting_card(0.0, 5.0, 30.0);
    let dc_ext = datacard::parse("extreme_deficit.txt", &ext_card).expect("parse extreme card");
    let ext_model = Model::new(&dc_ext, None).expect("extreme model");
    let ext_opts = opts.with_toys_per_point(20);
    let ext_pt = toys::eval_hypo_test_with_clb_refinement(&ext_model, 1.0, &ext_opts)
        .expect("extreme deficit single point");
    assert_eq!(
        ext_pt.q_b.len(),
        200,
        "should reach adaptive B-only ceiling 10*T=200"
    );
    assert_eq!(ext_pt.clb, 0.0);
    assert!(ext_pt.cls.is_nan(), "CLb==0 must report CLs=NaN, never 0.0");
}

#[test]
fn feldman_cousins_bisection_auto_extend_lower_limit_and_lhcfc() {
    let dir = Scratch::new("fc-parity");

    // 1. Two-sided observation (obs=25, sig=5, bkg=10 -> r_hat=3): default 1-row upper + `--lowerLimit`
    let card_2s = dir.write("fc2s.txt", &counting_card(25.0, 5.0, 10.0));
    let card_2s_s = card_2s.to_str().expect("utf8");
    run_ok(
        &dir,
        &[
            "combine",
            "-M",
            "FeldmanCousins",
            card_2s_s,
            "-n",
            "Upper",
            "--rMax",
            "8",
            "--points",
            "9",
            "-T",
            "60",
            "--rRelAcc",
            "0.01",
            "-s",
            "42",
        ],
    );
    run_ok(
        &dir,
        &[
            "combine",
            "-M",
            "FeldmanCousins",
            card_2s_s,
            "-n",
            "Lower",
            "--lowerLimit",
            "--rMax",
            "8",
            "--points",
            "9",
            "-T",
            "60",
            "--rRelAcc",
            "0.01",
            "-s",
            "42",
        ],
    );
    let up_vals = column_f64(
        &dir.open("hepCombineUpper.FeldmanCousins.mH120.42.root"),
        "limit",
        "limit",
    );
    let lo_vals = column_f64(
        &dir.open("hepCombineLower.FeldmanCousins.mH120.42.root"),
        "limit",
        "limit",
    );
    assert_eq!(
        up_vals.len(),
        1,
        "default FeldmanCousins writes 1 upper-limit row"
    );
    assert_eq!(lo_vals.len(), 1, "--lowerLimit writes 1 lower-limit row");
    assert!(
        lo_vals[0] > 0.0 && lo_vals[0] < 3.0 && up_vals[0] > 3.0 && up_vals[0] < 8.0,
        "expected 0 < lower ({}) < 3 < upper ({}) < 8",
        lo_vals[0],
        up_vals[0]
    );

    // 2. Auto-range extension (`TOY-06`) when true upper endpoint > initial scan edge 5.0 (obs=40 -> r_hat=6)
    let card_ext = dir.write("fcext.txt", &counting_card(40.0, 5.0, 10.0));
    run_ok(
        &dir,
        &[
            "combine",
            "-M",
            "FeldmanCousins",
            card_ext.to_str().expect("utf8"),
            "-n",
            "AutoExt",
            "--points",
            "9",
            "-T",
            "50",
            "-s",
            "42",
        ],
    );
    let ext_up = column_f64(
        &dir.open("hepCombineAutoExt.FeldmanCousins.mH120.42.root"),
        "limit",
        "limit",
    )[0];
    assert!(
        ext_up > 6.5 && ext_up < 15.0,
        "auto-range extension should bracket upper limit above initial r=5 edge, got {ext_up}"
    );

    // 3. LHCFC sign-flip rule (`TOY-07`): positive for hat_mu <= mu, negative for hat_mu > mu
    let dc = datacard::parse("fc2s.txt", &counting_card(25.0, 5.0, 10.0)).expect("parse");
    let model = Model::new(&dc, None).expect("model");
    // Here r_hat ≈ 3.0:
    // At mu = 1.0 (< r_hat): q_LHCFC < 0 and |q_LHCFC| == q_Profile
    let q_lhcfc_lo = toys::evaluate_test_stat(&model, TestStatKind::LhcFc, 1.0).expect("lhcfc lo");
    let q_prof_lo = toys::evaluate_test_stat(&model, TestStatKind::Profile, 1.0).expect("prof lo");
    assert!(
        q_lhcfc_lo < -0.1,
        "LHCFC must be negative when r_hat > mu, got {q_lhcfc_lo}"
    );
    assert!((q_lhcfc_lo.abs() - q_prof_lo).abs() < 1e-5);
    // At mu = 5.0 (> r_hat): q_LHCFC > 0 and q_LHCFC == q_Profile
    let q_lhcfc_hi = toys::evaluate_test_stat(&model, TestStatKind::LhcFc, 5.0).expect("lhcfc hi");
    let q_prof_hi = toys::evaluate_test_stat(&model, TestStatKind::Profile, 5.0).expect("prof hi");
    assert!(
        q_lhcfc_hi > 0.1,
        "LHCFC must be positive when r_hat < mu, got {q_lhcfc_hi}"
    );
    assert!((q_lhcfc_hi - q_prof_hi).abs() < 1e-5);
}

// ============================================================================
// 4. Downstream Outputs (`--combineFilenames`, `--saveSpecified*`, Impacts) & Fit Controls
// ============================================================================

#[test]
fn combine_filenames_and_higgs_combine_name_alias() {
    let dir = Scratch::new("combine-names");
    let card = dir.write("card.txt", &counting_card(15.0, 10.0, 10.0));
    let card_s = card.to_str().expect("utf8");

    // Default uses hepCombine* / hepFitDiagnostics*
    run_ok(
        &dir,
        &["combine", "-M", "AsymptoticLimits", card_s, "-n", "Def"],
    );
    assert!(dir
        .path("hepCombineDef.AsymptoticLimits.mH120.root")
        .is_file());
    assert!(!dir
        .path("higgsCombineDef.AsymptoticLimits.mH120.root")
        .exists());

    // `--combineFilenames` produces exact CMS Combine names
    run_ok(
        &dir,
        &[
            "combine",
            "-M",
            "FitDiagnostics",
            card_s,
            "-n",
            "CmsA",
            "--combineFilenames",
        ],
    );
    assert!(dir
        .path("higgsCombineCmsA.FitDiagnostics.mH120.root")
        .is_file());
    assert!(dir.path("fitDiagnosticsCmsA.root").is_file());

    // `--higgsCombineName` alias produces exact CMS Combine names
    run_ok(
        &dir,
        &[
            "combine",
            "-M",
            "AsymptoticLimits",
            card_s,
            "-n",
            "CmsB",
            "--higgsCombineName",
        ],
    );
    assert!(dir
        .path("higgsCombineCmsB.AsymptoticLimits.mH120.root")
        .is_file());
}

#[test]
fn multidimfit_save_specified_nuis_func_index_and_impacts_stage() {
    let dir = Scratch::new("mdf-specified-impacts");
    let card = dir.write("formula_card.txt", two_channel_formula_card());
    let card_s = card.to_str().expect("utf8");

    // 1. `--saveSpecifiedNuis` + `--saveSpecifiedFunc` on binned 1D grid scan
    run_ok(
        &dir,
        &[
            "combine",
            "-M",
            "MultiDimFit",
            card_s,
            "-n",
            "SpecGrid",
            "--algo",
            "grid",
            "--points",
            "5",
            "--rMin",
            "0.2",
            "--rMax",
            "2.0",
            "--saveSpecifiedNuis",
            "lumi,bkg_norm",
            "--saveSpecifiedFunc",
            "scale_f,n_exp_binch1_proc_sig",
        ],
    );
    let f_grid = dir.open("hepCombineSpecGrid.MultiDimFit.mH120.root");
    let cols = branch_names(&f_grid, "limit");
    for expected in ["r", "lumi", "bkg_norm", "scale_f", "n_exp_binch1_proc_sig"] {
        assert!(
            cols.iter().any(|c| c == expected),
            "expected direct branch '{expected}' in limit tree: {cols:?}"
        );
    }
    let lumi_col = column_f64(&f_grid, "limit", "lumi");
    let scale_f_col = column_f64(&f_grid, "limit", "scale_f");
    let r_col = column_f64(&f_grid, "limit", "r");
    let nsig_col = column_f64(&f_grid, "limit", "n_exp_binch1_proc_sig");
    assert_eq!(lumi_col.len(), 6);
    for i in 0..lumi_col.len() {
        let expected_sf = 1.0 + 0.1 * lumi_col[i];
        assert!(
            (scale_f_col[i] - expected_sf).abs() < 1e-4,
            "scale_f[{i}] = {}, expected {expected_sf} (lumi={})",
            scale_f_col[i],
            lumi_col[i]
        );
        assert!(
            nsig_col[i].is_finite() && nsig_col[i] > 0.0 && r_col[i] > 0.0,
            "expected positive n_exp_binch1_proc_sig at row {i}"
        );
    }

    // 2. `--algo impact -P lumi` on binned card (combineTool.py -M Impacts stage file)
    run_ok(
        &dir,
        &[
            "combine",
            "-M",
            "MultiDimFit",
            card_s,
            "-n",
            "_paramFit_Test_lumi",
            "--algo",
            "impact",
            "-P",
            "lumi",
            "--combineFilenames",
        ],
    );
    let f_imp = dir.open("higgsCombine_paramFit_Test_lumi.MultiDimFit.mH120.root");
    let imp_cols = branch_names(&f_imp, "limit");
    assert!(imp_cols.contains(&"r".to_string()) && imp_cols.contains(&"lumi".to_string()));
    let q_imp = column_f64(&f_imp, "limit", "quantileExpected");
    assert_eq!(q_imp.len(), 3);
    assert!((q_imp[0] + 1.0).abs() < 1e-4);
    assert!((q_imp[1] - 0.32).abs() < 1e-4);
    assert!((q_imp[2] - 0.32).abs() < 1e-4);
    let lumi_imp = column_f64(&f_imp, "limit", "lumi");
    assert!(
        lumi_imp[1] < lumi_imp[0] && lumi_imp[0] < lumi_imp[2],
        "impact scanned nuisance must bracket best fit: {lumi_imp:?}"
    );

    // 3. Workspace `--algo impact -P lam`, `--saveSpecifiedNuis`, `--saveSpecifiedFunc`
    let toml_path = dir.write("simple.toml", simple_parametric_toml());
    let toml_s = toml_path.to_str().expect("utf8");
    run_ok(
        &dir,
        &[
            "combine",
            "-M",
            "MultiDimFit",
            toml_s,
            "-n",
            "WsImpact",
            "--algo",
            "impact",
            "-P",
            "lam",
            "--saveSpecifiedNuis",
            "nbkg",
            "--saveSpecifiedFunc",
            "n_exp_model_s",
        ],
    );
    let f_wsimp = dir.open("hepCombineWsImpact.MultiDimFit.mH120.root");
    let ws_cols = branch_names(&f_wsimp, "limit");
    for expected in ["r", "lam", "nbkg", "n_exp_model_s"] {
        assert!(
            ws_cols.iter().any(|c| c == expected),
            "workspace impact missing branch '{expected}': {ws_cols:?}"
        );
    }
    let ws_q = column_f64(&f_wsimp, "limit", "quantileExpected");
    assert_eq!(ws_q.len(), 3);
    assert!((ws_q[0] + 1.0).abs() < 1e-4);
    assert!((ws_q[1] - 0.32).abs() < 1e-4);
    assert!((ws_q[2] - 0.32).abs() < 1e-4);

    // 4. `--saveSpecifiedIndex` on discrete RooMultiPdf workspace (`hgg_multipdf_ws.root`)
    let hgg_ws = wave3_fixture("hgg_multipdf_ws.root");
    run_ok(
        &dir,
        &[
            "combine",
            "-M",
            "MultiDimFit",
            &hgg_ws,
            "-n",
            "DiscIdx",
            "--algo",
            "none",
            "--saveSpecifiedIndex",
            "pdf_index",
        ],
    );
    let f_disc = dir.open("hepCombineDiscIdx.MultiDimFit.mH120.root");
    let disc_cols = branch_names(&f_disc, "limit");
    assert!(
        disc_cols.iter().any(|c| c == "pdf_index"),
        "expected discrete index branch 'pdf_index' in workspace MultiDimFit: {disc_cols:?}"
    );
    let idx_vals = column_i32(&f_disc, "limit", "pdf_index");
    assert_eq!(idx_vals.len(), 1);
    assert!(idx_vals[0] >= 0);

    // Unknown `--saveSpecifiedIndex` must return an error rather than silently ignoring
    let (_, err_idx) = run_err(
        &dir,
        &[
            "combine",
            "-M",
            "MultiDimFit",
            &hgg_ws,
            "-n",
            "BadIdx",
            "--algo",
            "none",
            "--saveSpecifiedIndex",
            "nonexistent_cat_idx",
        ],
    );
    assert!(
        err_idx.contains("nonexistent_cat_idx"),
        "expected unknown --saveSpecifiedIndex error, got: {err_idx}"
    );
}

#[test]
fn fit_controls_s0_minos_start_from_prefit_and_tolerances() {
    let dir = Scratch::new("fit-controls");
    let card = dir.write("card.txt", &counting_card(20.0, 10.0, 10.0));
    let card_s = card.to_str().expect("utf8");

    // 1. `-S 0` freezes all constrained nuisances AND sets `syst == 0` in `limit` tree
    run_ok(
        &dir,
        &[
            "combine",
            "-M",
            "AsymptoticLimits",
            card_s,
            "-n",
            "S0",
            "-S",
            "0",
        ],
    );
    run_ok(
        &dir,
        &[
            "combine",
            "-M",
            "AsymptoticLimits",
            card_s,
            "-n",
            "Frz",
            "--freezeParameters",
            "allConstrainedNuisances",
        ],
    );
    let f_s0 = dir.open("hepCombineS0.AsymptoticLimits.mH120.root");
    let f_frz = dir.open("hepCombineFrz.AsymptoticLimits.mH120.root");
    assert!(
        column_i32(&f_s0, "limit", "syst").iter().all(|&s| s == 0),
        "-S 0 must write syst=0 in limit tree"
    );
    assert!(
        column_i32(&f_frz, "limit", "syst").iter().all(|&s| s == 1),
        "default systematics must write syst=1"
    );
    for (a, b) in column_f64(&f_s0, "limit", "limit")
        .iter()
        .zip(column_f64(&f_frz, "limit", "limit"))
    {
        assert!(
            (a - b).abs() < 1e-6,
            "-S 0 limit ({a}) must match --freezeParameters allConstrainedNuisances ({b})"
        );
    }
    // Verify `-S 0` on FitDiagnostics and Significance too
    run_ok(
        &dir,
        &[
            "combine",
            "-M",
            "Significance",
            card_s,
            "-n",
            "SigS0",
            "-S",
            "0",
        ],
    );
    assert_eq!(
        column_i32(
            &dir.open("hepCombineSigS0.Significance.mH120.root"),
            "limit",
            "syst"
        ),
        vec![0]
    );
    run_ok(
        &dir,
        &[
            "combine",
            "-M",
            "FitDiagnostics",
            card_s,
            "-n",
            "FdS0",
            "-S",
            "0",
        ],
    );
    assert!(column_i32(
        &dir.open("hepCombineFdS0.FitDiagnostics.mH120.root"),
        "limit",
        "syst"
    )
    .iter()
    .all(|&s| s == 0));

    // 2. `--minos none`, `--minos poi`, `--minos all` on FitDiagnostics
    run_ok(
        &dir,
        &[
            "combine",
            "-M",
            "FitDiagnostics",
            card_s,
            "-n",
            "MinosNone",
            "--minos",
            "none",
        ],
    );
    let (out_all, _) = run_ok(
        &dir,
        &[
            "combine",
            "-M",
            "FitDiagnostics",
            card_s,
            "-n",
            "MinosAll",
            "--minos",
            "all",
        ],
    );
    assert!(
        out_all.contains("MINOS nuisance 68% intervals:") && out_all.contains("lumi"),
        "--minos all should report profile 68% intervals for floating nuisances:\n{out_all}"
    );
    let fd_none = dir.open("hepFitDiagnosticsMinosNone.root");
    let r_err_none = column_f64(&fd_none, "tree_fit_sb", "rErr")[0];
    let lo_none = column_f64(&fd_none, "tree_fit_sb", "rLoErr")[0];
    let hi_none = column_f64(&fd_none, "tree_fit_sb", "rHiErr")[0];
    assert!(
        (lo_none - r_err_none).abs() < 1e-6 && (hi_none - r_err_none).abs() < 1e-6,
        "--minos none should use symmetric Hesse error ({r_err_none}), got -{lo_none}/+{hi_none}"
    );
    // `--minos none` on MultiDimFit --algo singles
    run_ok(
        &dir,
        &[
            "combine",
            "-M",
            "MultiDimFit",
            card_s,
            "-n",
            "MdfMinosNone",
            "--algo",
            "singles",
            "--minos",
            "none",
        ],
    );
    let mdf_none = dir.open("hepCombineMdfMinosNone.MultiDimFit.mH120.root");
    let mdf_r = column_f64(&mdf_none, "limit", "r");
    assert_eq!(mdf_r.len(), 3);
    assert!((mdf_r[0] - mdf_r[1] - (mdf_r[2] - mdf_r[0])).abs() < 1e-4);

    // 3. `--startFromPreFit 1` + wired solver tolerances (no ignored-option warning!)
    let (_, err_wired_fd) = run_ok(
        &dir,
        &[
            "combine",
            "-M",
            "FitDiagnostics",
            card_s,
            "-n",
            "WiredFd",
            "--robustFit",
            "1",
            "--startFromPreFit",
            "1",
            "--stepSize",
            "0.05",
            "--setRobustFitTolerance",
            "1e-5",
            "--setCrossingTolerance",
            "1e-5",
        ],
    );
    assert!(
        !err_wired_fd.contains("ignored Combine tuning/minimizer option"),
        "wired crossing tolerances + --stepSize with --robustFit 1 should NOT be reported as ignored:\n{err_wired_fd}"
    );
    let (_, err_wired_mdf) = run_ok(
        &dir,
        &[
            "combine",
            "-M",
            "MultiDimFit",
            card_s,
            "-n",
            "WiredMdf",
            "--algo",
            "grid",
            "--points",
            "5",
            "--rMin",
            "0.0",
            "--rMax",
            "3.0",
            "--startFromPreFit",
            "1",
            "--stepSize",
            "0.05",
            "--setCrossingTolerance",
            "1e-5",
        ],
    );
    assert!(
        !err_wired_mdf.contains("ignored Combine tuning/minimizer option"),
        "wired MultiDimFit controls should NOT be reported as ignored:\n{err_wired_mdf}"
    );
    // MINUIT-only option still emits clear diagnostic notice (not silent discard)
    let (_, err_minuit) = run_ok(
        &dir,
        &[
            "combine",
            "-M",
            "AsymptoticLimits",
            card_s,
            "-n",
            "MinuitNote",
            "--rAbsAcc",
            "1e-4",
            "--rRelAcc",
            "1e-3",
            "--cminDefaultMinimizerStrategy",
            "0",
        ],
    );
    assert!(
        err_minuit.contains("ignored Combine tuning/minimizer option")
            && err_minuit.contains("--cminDefaultMinimizerStrategy")
            && !err_minuit.contains("--rAbsAcc")
            && !err_minuit.contains("--rRelAcc"),
        "expected diagnostic notice ONLY for MINUIT strategy, not wired --rAbsAcc/--rRelAcc:\n{err_minuit}"
    );
}
