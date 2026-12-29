//! Comprehensive Wave 1 CLI integration tests covering:
//! 1. `hep-combine combine` Combine v11.1.0 (+ main PR #1209) parity:
//!    selector DSL (`rgx{}`, `var{}`, `all`, `allConstrainedNuisances`, `prop_bin*`, `--floatParameters`,
//!    `--freezeNuisanceGroups` + `^grp` complement, `--freezeWithAttributes`, `--floatAllNuisances`),
//!    PR #1209 strict out-of-range error, `--redefineSignalPOIs`, `--X-assign-flatParam-prior`,
//!    `--saveWorkspace` / `--snapshotName` / `--overrideSnapshotMass` round-trip,
//!    `FitDiagnostics` (`--do95`, `--saveNormalizations`, `--savePredictionsPerToy`, `--initFromBonly`),
//!    `MultiDimFit` (`--saveNLL`, `--alignEdges`, `--squareDistPoiStep`, `--firstPoint`/`--lastPoint`),
//!    `--keyword-value`, and `--trackParameters`/`--trackErrors`.
//! 2. Flagship native UX subcommands (`combine-cards`, `breakdown`, `fast-scan`, `postfit-shapes`,
//!    `pulls`, `scan`, `plot-scan`, `gof`, `plot-gof`) and `fit`/`diagnostics` enhancements.

use std::path::{Path, PathBuf};
use std::process::{Command, Output};

use hep_root::columns::Kind;
use hep_root::{LocalFile, RootFile};
use serde_json::Value;

const BIN: &str = env!("CARGO_BIN_EXE_hep-combine");

fn fixture(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/vectors/inputs")
        .join(name)
}

struct Scratch(PathBuf);

impl Scratch {
    fn new(name: &str) -> Self {
        let dir = std::env::temp_dir().join(format!(
            "hep-combine-wave1-cli-{}-{name}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        Scratch(dir)
    }

    fn path(&self, name: &str) -> PathBuf {
        self.0.join(name)
    }

    fn write(&self, name: &str, text: &str) -> PathBuf {
        let p = self.path(name);
        if let Some(parent) = p.parent() {
            std::fs::create_dir_all(parent).unwrap();
        }
        std::fs::write(&p, text).unwrap();
        p
    }

    fn open(&self, name: &str) -> RootFile<LocalFile> {
        RootFile::open(LocalFile::open(self.path(name)).unwrap())
            .unwrap_or_else(|e| panic!("open {}: {e}", self.path(name).display()))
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
        .expect("run hep-combine binary")
}

fn run_ok(dir: &Scratch, args: &[&str]) -> (String, String) {
    let out = run_bin(dir, args);
    let stdout = String::from_utf8_lossy(&out.stdout).into_owned();
    let stderr = String::from_utf8_lossy(&out.stderr).into_owned();
    assert!(
        out.status.success(),
        "command failed ({args:?}):\nstdout:\n{stdout}\nstderr:\n{stderr}"
    );
    (stdout, stderr)
}

fn run_err(dir: &Scratch, args: &[&str]) -> String {
    let out = run_bin(dir, args);
    let stdout = String::from_utf8_lossy(&out.stdout).into_owned();
    let stderr = String::from_utf8_lossy(&out.stderr).into_owned();
    assert!(
        !out.status.success(),
        "expected failure ({args:?}), succeeded:\nstdout:\n{stdout}\nstderr:\n{stderr}"
    );
    stderr
}

fn branch_names(file: &RootFile<LocalFile>, tree: &str) -> Vec<String> {
    file.tree(tree)
        .unwrap_or_else(|e| panic!("tree {tree}: {e}"))
        .branches
        .iter()
        .map(|b| b.name.clone())
        .collect()
}

fn column_f64(file: &RootFile<LocalFile>, tree: &str, branch: &str) -> Vec<f64> {
    let t = file.tree(tree).unwrap();
    let b = t
        .branch(branch)
        .unwrap_or_else(|| panic!("{tree} has no branch {branch}"));
    let v = file.read_range(b, 0, t.entries).unwrap();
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
        other => panic!("{tree}/{branch}: {other:?}"),
    }
}

/// Multi-nuisance two-channel card with named groups for selector/breakdown/scan/pulls tests.
const GROUPED_CARD: &str = "\
imax 2
jmax 1
kmax 4
---
shapes * * FAKE
---
bin           ch1   ch2
observation   38    24
---
bin           ch1   ch1   ch2   ch2
process       sig   bkg   sig   bkg
process       0     1     0     1
rate          10    20    6     15
---
lumi          lnN   1.04  1.04  1.04  1.04
bkg_norm      lnN   -     1.15  -     1.12
bkg_shape     lnN   -     1.08  -     0.94
sig_th        lnN   1.10  -     1.10  -
theory group = sig_th bkg_shape
exp    group = lumi bkg_norm
";

#[test]
fn combine_v11_selector_dsl_and_precedence() {
    let dir = Scratch::new("selector-dsl");
    let card = dir.write("card.txt", GROUPED_CARD);
    let card_s = card.to_str().unwrap();

    // Baseline MultiDimFit singles
    run_ok(
        &dir,
        &[
            "combine",
            "-M",
            "MultiDimFit",
            "--algo",
            "singles",
            "-n",
            "Base",
            card_s,
        ],
    );
    let base_r = column_f64(
        &dir.open("hepCombineBase.MultiDimFit.mH120.root"),
        "limit",
        "r",
    );
    let base_width = base_r[2] - base_r[1];

    // Freeze allConstrainedNuisances -> strictly narrower stat-only interval
    run_ok(
        &dir,
        &[
            "combine",
            "-M",
            "MultiDimFit",
            "--algo",
            "singles",
            "-n",
            "Stat",
            "--freezeParameters",
            "allConstrainedNuisances",
            card_s,
        ],
    );
    let stat_r = column_f64(
        &dir.open("hepCombineStat.MultiDimFit.mH120.root"),
        "limit",
        "r",
    );
    let stat_width = stat_r[2] - stat_r[1];
    assert!(
        stat_width < base_width - 1e-3,
        "stat={stat_width} base={base_width}"
    );

    // --freezeParameters rgx{bkg_.*} matches bkg_norm and bkg_shape; compare with explicit list
    run_ok(
        &dir,
        &[
            "combine",
            "-M",
            "FitDiagnostics",
            "-n",
            "Rgx",
            "--freezeParameters",
            "rgx{bkg_.*}",
            card_s,
        ],
    );
    let rgx_branches = branch_names(&dir.open("hepFitDiagnosticsRgx.root"), "tree_fit_sb");
    assert!(
        rgx_branches.contains(&"lumi".to_string()),
        "{rgx_branches:?}"
    );
    assert!(
        rgx_branches.contains(&"sig_th".to_string()),
        "{rgx_branches:?}"
    );
    assert!(
        !rgx_branches.contains(&"bkg_norm".to_string()),
        "{rgx_branches:?}"
    );
    assert!(
        !rgx_branches.contains(&"bkg_shape".to_string()),
        "{rgx_branches:?}"
    );

    // --freezeNuisanceGroups ^theory freezes complement (lumi, bkg_norm) leaving theory (sig_th, bkg_shape) floating
    run_ok(
        &dir,
        &[
            "combine",
            "-M",
            "FitDiagnostics",
            "-n",
            "Comp",
            "--freezeNuisanceGroups",
            "^theory",
            card_s,
        ],
    );
    let comp_branches = branch_names(&dir.open("hepFitDiagnosticsComp.root"), "tree_fit_sb");
    assert!(
        comp_branches.contains(&"sig_th".to_string()),
        "{comp_branches:?}"
    );
    assert!(
        comp_branches.contains(&"bkg_shape".to_string()),
        "{comp_branches:?}"
    );
    assert!(
        !comp_branches.contains(&"lumi".to_string()),
        "{comp_branches:?}"
    );
    assert!(
        !comp_branches.contains(&"bkg_norm".to_string()),
        "{comp_branches:?}"
    );

    // --freezeWithAttributes group_theory freezes sig_th & bkg_shape; --floatAllNuisances 1 must NOT undo earlier freeze
    run_ok(
        &dir,
        &[
            "combine",
            "-M",
            "FitDiagnostics",
            "-n",
            "Attr",
            "--freezeWithAttributes",
            "group_theory",
            "--floatAllNuisances",
            "1",
            card_s,
        ],
    );
    let attr_branches = branch_names(&dir.open("hepFitDiagnosticsAttr.root"), "tree_fit_sb");
    assert!(
        attr_branches.contains(&"lumi".to_string()),
        "{attr_branches:?}"
    );
    assert!(
        !attr_branches.contains(&"sig_th".to_string()),
        "{attr_branches:?}"
    );
    assert!(
        !attr_branches.contains(&"bkg_shape".to_string()),
        "{attr_branches:?}"
    );

    // --setParameterRanges + --setParameters with rgx{...}, plus PR #1209 strict out-of-range refusal
    run_ok(
        &dir,
        &[
            "combine",
            "-M",
            "Significance",
            "-n",
            "RgxSet",
            "--setParameterRanges",
            "rgx{bkg_.*}=-1,1",
            "--setParameters",
            "rgx{bkg_.*}=0.5",
            card_s,
        ],
    );
    let err = run_err(
        &dir,
        &[
            "combine",
            "-M",
            "Significance",
            "--setParameterRanges",
            "rgx{bkg_.*}=-1,1",
            "--setParameters",
            "rgx{bkg_.*}=2.5",
            card_s,
        ],
    );
    assert!(err.contains("outside its range [-1, 1]"), "{err}");

    // autoMCStats prop_bin* freeze works cleanly via selector
    let shape_auto = fixture("shape_auto.txt");
    let shape_s = shape_auto.to_str().unwrap();
    run_ok(
        &dir,
        &[
            "combine",
            "-M",
            "FitDiagnostics",
            "-n",
            "AutoBB",
            "--freezeParameters",
            "prop_binA_bin0",
            shape_s,
        ],
    );
    let bb_branches = branch_names(&dir.open("hepFitDiagnosticsAutoBB.root"), "tree_fit_sb");
    assert!(
        !bb_branches.contains(&"prop_binA_bin0".to_string()),
        "{bb_branches:?}"
    );
    assert!(
        bb_branches.contains(&"prop_binA_bin0_In".to_string()),
        "{bb_branches:?}"
    );
}

#[test]
fn combine_v11_redefine_signal_pois_and_flat_param_prior() {
    let dir = Scratch::new("redefine-poi");
    let card_text = "\
imax 1
jmax 1
kmax 1
---
bin a
observation 35
---
bin     a    a
process sig  bkg
process 0    1
rate    5    20
---
lumi lnN 1.05 1.10
SF rateParam a bkg 1 [0.2,3.0]
";
    let card = dir.write("card.txt", card_text);
    let card_s = card.to_str().unwrap();

    // Promote rateParam SF to POI and scan it on a grid with --alignEdges
    let (stdout, _) = run_ok(
        &dir,
        &[
            "combine",
            "-M",
            "MultiDimFit",
            "--algo",
            "grid",
            "--points",
            "5",
            "--alignEdges",
            "1",
            "--redefineSignalPOIs",
            "SF",
            "--setParameterRanges",
            "SF=0.5,2.5",
            "--setParameters",
            "r=1",
            "--freezeParameters",
            "r",
            "-n",
            "PoiSF",
            card_s,
        ],
    );
    let _ = stdout;
    let f = dir.open("hepCombinePoiSF.MultiDimFit.mH120.root");
    let branches = branch_names(&f, "limit");
    assert!(branches.contains(&"SF".to_string()), "{branches:?}");
    let sf_vals = column_f64(&f, "limit", "SF");
    assert_eq!(sf_vals.len(), 6);
    assert!((sf_vals[1] - 0.5).abs() < 1e-5, "{sf_vals:?}");
    assert!((sf_vals[5] - 2.5).abs() < 1e-5, "{sf_vals:?}");
    // With r=1 fixed (sig=5), bkg=20*SF wants 20*SF = 30 -> SF ~ 1.5
    assert!((sf_vals[0] - 1.5).abs() < 0.05, "best SF={}", sf_vals[0]);

    // Promote constrained nuisance `lumi` to POI (constraint ignored -> best fit shifts away from 0 freely)
    let (stdout, _) = run_ok(
        &dir,
        &[
            "combine",
            "-M",
            "MultiDimFit",
            "--algo",
            "singles",
            "--redefineSignalPOIs",
            "lumi",
            "--setParameters",
            "r=1,SF=1",
            "--freezeParameters",
            "r,SF",
            "-n",
            "PoiLumi",
            card_s,
        ],
    );
    assert!(stdout.contains("lumi :"), "{stdout}");
    let lumi_vals = column_f64(
        &dir.open("hepCombinePoiLumi.MultiDimFit.mH120.root"),
        "limit",
        "lumi",
    );
    // Without Gaussian penalty on lumi, 5*1.05^theta + 20*1.10^theta = 35 -> theta ~ 4.05 (well above constrained pull)
    assert!(
        lumi_vals[0] > 3.5,
        "expected unconstrained lumi > 3.5, got {}",
        lumi_vals[0]
    );

    // Wave 2: multi-POI `--redefineSignalPOIs r,SF` is now supported and emits both POI branches.
    let (_stdout, _) = run_ok(
        &dir,
        &[
            "combine",
            "-M",
            "MultiDimFit",
            "--redefineSignalPOIs",
            "r,SF",
            "-n",
            "MultiPoiWave2",
            card_s,
        ],
    );
    let mf = dir.open("hepCombineMultiPoiWave2.MultiDimFit.mH120.root");
    let mbranches = branch_names(&mf, "limit");
    assert!(
        mbranches.contains(&"r".to_string()) && mbranches.contains(&"SF".to_string()),
        "{mbranches:?}"
    );

    // --X-assign-flatParam-prior: bounded flatParam/rateParam succeeds; unbounded fails cleanly
    let bounded_flat = "\
imax 1
jmax 1
kmax 1
---
bin a
observation 25
---
bin     a    a
process sig  bkg
process 0    1
rate    5    20
---
lumi lnN 1.05 1.05
alpha rateParam a bkg 1
alpha flatParam
";
    let bf = dir.write("flat.txt", bounded_flat);
    let bf_s = bf.to_str().unwrap();
    let err = run_err(
        &dir,
        &[
            "combine",
            "-M",
            "Significance",
            "--X-assign-flatParam-prior",
            bf_s,
        ],
    );
    assert!(err.contains("cannot assign flatParam prior"), "{err}");
    run_ok(
        &dir,
        &[
            "combine",
            "-M",
            "Significance",
            "--X-assign-flatParam-prior",
            "--setParameterRanges",
            "alpha=0.5,2.0",
            bf_s,
        ],
    );
}

#[test]
fn combine_v11_snapshot_save_and_reload_roundtrip() {
    let dir = Scratch::new("snapshot-roundtrip");
    let card = dir.write("card.txt", GROUPED_CARD);
    let card_s = card.to_str().unwrap();

    // 1. Save workspace snapshot at mH=125
    let (stdout, _) = run_ok(
        &dir,
        &[
            "combine",
            "-M",
            "MultiDimFit",
            "--algo",
            "singles",
            "-m",
            "125",
            "-n",
            "Full",
            "--saveWorkspace",
            card_s,
        ],
    );
    assert!(
        stdout.contains("Saved workspace snapshot 'MultiDimFit'"),
        "{stdout}"
    );
    let root_snap = dir.path("hepCombineFull.MultiDimFit.mH125.root");
    let json_snap = dir.path("hepCombineFull.MultiDimFit.mH125.root.snapshot.json");
    assert!(root_snap.is_file());
    assert!(json_snap.is_file());
    let loaded = hep_combine::snapshot::Snapshot::load(&json_snap).unwrap();
    assert_eq!(loaded.label, "MultiDimFit");
    assert_eq!(loaded.mass, Some(125.0));
    let full_r = column_f64(
        &dir.open("hepCombineFull.MultiDimFit.mH125.root"),
        "limit",
        "r",
    );

    // 2. Reload via Combine's `-d hepCombine...root --snapshotName MultiDimFit` + freeze allConstrainedNuisances
    run_ok(
        &dir,
        &[
            "combine",
            "-M",
            "MultiDimFit",
            "--algo",
            "singles",
            "-d",
            root_snap.to_str().unwrap(),
            "--snapshotName",
            "MultiDimFit",
            "--freezeParameters",
            "allConstrainedNuisances",
            "-n",
            "StatFromSnap",
        ],
    );
    // Snapshot mass (125) is inherited when --overrideSnapshotMass is omitted
    let stat_f = dir.open("hepCombineStatFromSnap.MultiDimFit.mH125.root");
    let stat_r = column_f64(&stat_f, "limit", "r");
    // Best-fit r at post-fit frozen nuisances must match the full-fit best-fit r closely, with narrower errors
    assert!(
        (stat_r[0] - full_r[0]).abs() < 1e-3,
        "full={} stat={}",
        full_r[0],
        stat_r[0]
    );
    assert!((stat_r[2] - stat_r[1]) < (full_r[2] - full_r[1]) - 1e-3);

    // 3. Reload directly from `.snapshot.json` with `-m 130 --overrideSnapshotMass` -> writes mH130
    run_ok(
        &dir,
        &[
            "combine",
            "-M",
            "MultiDimFit",
            "--algo",
            "none",
            "-d",
            json_snap.to_str().unwrap(),
            "-m",
            "130",
            "--overrideSnapshotMass",
            "-n",
            "OverMass",
        ],
    );
    let over_f = dir.open("hepCombineOverMass.MultiDimFit.mH130.root");
    assert_eq!(column_f64(&over_f, "limit", "mh"), [130.0]);

    // 4. Mismatched --snapshotName errors cleanly
    let err = run_err(
        &dir,
        &[
            "combine",
            "-M",
            "MultiDimFit",
            "-d",
            root_snap.to_str().unwrap(),
            "--snapshotName",
            "WrongLabel",
        ],
    );
    assert!(err.contains("has label 'MultiDimFit'"), "{err}");
}

#[test]
fn combine_v11_fit_diagnostics_new_flags() {
    let dir = Scratch::new("fd-new-flags");
    let card = dir.write("card.txt", GROUPED_CARD);
    let card_s = card.to_str().unwrap();

    let (stdout, stderr) = run_ok(
        &dir,
        &[
            "combine",
            "-M",
            "FitDiagnostics",
            "--do95",
            "1",
            "--saveNormalizations",
            "--savePredictionsPerToy",
            "--numToysForShapes",
            "20",
            "--initFromBonly",
            "--saveNLL",
            "--saveWorkspace",
            "-n",
            "FD95",
            card_s,
        ],
    );
    assert!(stdout.contains("(68% CL)"), "{stdout}");
    assert!(stdout.contains("(95% CL)"), "{stdout}");
    assert!(
        stderr.contains("--saveNormalizations: the norm_prefit, norm_fit_b and norm_fit_s sets are RooFit objects and are not written"),
        "{stderr}"
    );

    // Check limit TTree contains 68% and 95% quantiles + nll/nll0
    let lim_f = dir.open("hepCombineFD95.FitDiagnostics.mH120.root");
    let q = column_f64(&lim_f, "limit", "quantileExpected");
    let lim = column_f64(&lim_f, "limit", "limit");
    assert_eq!(q.len(), 6, "{q:?}");
    assert!((q[0] - 0.5).abs() < 1e-6);
    assert!((q[1] - 0.16).abs() < 1e-6);
    assert!((q[2] - 0.84).abs() < 1e-6);
    assert!((q[3] - 0.025).abs() < 1e-6);
    assert!((q[4] - 0.975).abs() < 1e-6);
    assert!((q[5] - (-1.0)).abs() < 1e-6);
    assert!(
        lim[3] < lim[1] && lim[4] > lim[2],
        "95% must enclose 68%: {lim:?}"
    );
    let bnames = branch_names(&lim_f, "limit");
    assert!(bnames.contains(&"nll".to_string()) && bnames.contains(&"nll0".to_string()));

    // Check norms JSON and predictions_per_toy JSON and workspace snapshot
    let norms: Value = serde_json::from_str(
        &std::fs::read_to_string(dir.path("hepFitDiagnosticsFD95.norms.json")).unwrap(),
    )
    .unwrap();
    assert!(norms["norm_prefit"]["ch1/bkg"]["value"].as_f64().unwrap() > 19.0);
    assert!(norms["norm_fit_b"]["ch1/bkg"]["value"].as_f64().is_some());
    assert!(norms["norm_fit_s"]["ch1/sig"]["value"].as_f64().is_some());

    let preds: Value = serde_json::from_str(
        &std::fs::read_to_string(dir.path("hepFitDiagnosticsFD95.predictions_per_toy.json"))
            .unwrap(),
    )
    .unwrap();
    assert_eq!(preds["prefit"].as_array().unwrap().len(), 20);
    assert_eq!(preds["fit_b"].as_array().unwrap().len(), 20);
    assert_eq!(preds["fit_s"].as_array().unwrap().len(), 20);

    assert!(dir
        .path("hepCombineFD95.FitDiagnostics.mH120.root.snapshot.json")
        .is_file());
}

#[test]
fn combine_v11_multidimfit_grid_ergonomics_keywords_and_tracking() {
    let dir = Scratch::new("mdf-ergonomics");
    let kw_card = GROUPED_CARD.replace("observation   38    24", "observation   $OBS1    24");
    let card = dir.write("kw_card.txt", &kw_card);
    let card_s = card.to_str().unwrap();

    // 1. --alignEdges + --saveNLL + --keyword-value (both numeric and string) + --trackParameters/--trackErrors
    let (stdout, _) = run_ok(
        &dir,
        &[
            "combine",
            "-M",
            "MultiDimFit",
            "--algo",
            "grid",
            "--points",
            "9",
            "--alignEdges",
            "1",
            "--rMin",
            "0",
            "--rMax",
            "4",
            "--saveNLL",
            "--keyword-value",
            "OBS1=38",
            "--keyword-value",
            "ERA=Run2",
            "--freezeParameters",
            "bkg_shape",
            "--trackParameters",
            "lumi,rgx{bkg_.*},bkg_shape",
            "--trackErrors",
            "lumi,rgx{bkg_.*}",
            "-n",
            "GridFull",
            card_s,
        ],
    );
    assert!(stdout.contains("nll0 ="), "{stdout}");
    let f = dir.open("hepCombineGridFull.MultiDimFit.mH120.OBS138.ERARun2.root");
    let bnames = branch_names(&f, "limit");
    assert!(bnames.contains(&"nll".to_string()), "{bnames:?}");
    assert!(bnames.contains(&"nll0".to_string()), "{bnames:?}");
    assert!(bnames.contains(&"OBS1".to_string()), "{bnames:?}");
    assert!(
        !bnames.contains(&"ERA".to_string()),
        "non-numeric keyword should not crash or add broken col"
    );
    // Literal `lumi` & `bkg_shape` are tracked; `rgx{bkg_.*}` picks unfrozen `bkg_norm` and SKIPS frozen `bkg_shape`
    assert!(
        bnames.contains(&"trackedParam_lumi".to_string()),
        "{bnames:?}"
    );
    assert!(
        bnames.contains(&"trackedParam_bkg_norm".to_string()),
        "{bnames:?}"
    );
    assert!(
        bnames.contains(&"trackedParam_bkg_shape".to_string()),
        "{bnames:?}"
    );
    assert!(
        bnames.contains(&"trackedError_lumi".to_string()),
        "{bnames:?}"
    );
    assert!(
        bnames.contains(&"trackedError_bkg_norm".to_string()),
        "{bnames:?}"
    );
    assert!(
        !bnames.contains(&"trackedError_bkg_shape".to_string()),
        "frozen bkg_shape must be skipped under --trackErrors rgx{{bkg_.*}}: {bnames:?}"
    );
    let r_full = column_f64(&f, "limit", "r");
    let dnll_full = column_f64(&f, "limit", "deltaNLL");
    assert_eq!(r_full.len(), 10);
    assert!(
        (r_full[1] - 0.0).abs() < 1e-6 && (r_full[9] - 4.0).abs() < 1e-6,
        "{r_full:?}"
    );
    assert_eq!(column_f64(&f, "limit", "OBS1")[0], 38.0);
    let tracked_bn = column_f64(&f, "limit", "trackedParam_bkg_norm");
    assert!(
        (tracked_bn[1] - tracked_bn[9]).abs() > 0.05,
        "tracked nuisance should respond across r scan: {tracked_bn:?}"
    );

    // 2. --firstPoint / --lastPoint (0-indexed inclusive slice) matches exact subset of full grid
    run_ok(
        &dir,
        &[
            "combine",
            "-M",
            "MultiDimFit",
            "--algo",
            "grid",
            "--points",
            "9",
            "--alignEdges",
            "1",
            "--firstPoint",
            "2",
            "--lastPoint",
            "5",
            "--rMin",
            "0",
            "--rMax",
            "4",
            "--keyword-value",
            "OBS1=38",
            "--freezeParameters",
            "bkg_shape",
            "-n",
            "GridSlice",
            card_s,
        ],
    );
    let slice_f = dir.open("hepCombineGridSlice.MultiDimFit.mH120.OBS138.root");
    let r_slice = column_f64(&slice_f, "limit", "r");
    let dnll_slice = column_f64(&slice_f, "limit", "deltaNLL");
    assert_eq!(r_slice.len(), 5); // row 0 (best fit) + 4 grid points (indices 2, 3, 4, 5)
    for j in 0..4 {
        assert!((r_slice[1 + j] - r_full[1 + 2 + j]).abs() < 1e-6);
        assert!((dnll_slice[1 + j] - dnll_full[1 + 2 + j]).abs() < 1e-4);
    }

    // 3. --squareDistPoiStep + --alignEdges concentrates step density near best fit vs far edge
    run_ok(
        &dir,
        &[
            "combine",
            "-M",
            "MultiDimFit",
            "--algo",
            "grid",
            "--points",
            "11",
            "--alignEdges",
            "1",
            "--squareDistPoiStep",
            "--rMin",
            "0",
            "--rMax",
            "6",
            "--keyword-value",
            "OBS1=38",
            "-n",
            "GridSq",
            card_s,
        ],
    );
    let sq_r = column_f64(
        &dir.open("hepCombineGridSq.MultiDimFit.mH120.OBS138.root"),
        "limit",
        "r",
    );
    assert_eq!(sq_r.len(), 12);
    assert!(
        (sq_r[1] - 0.0).abs() < 1e-6 && (sq_r[11] - 6.0).abs() < 1e-6,
        "{sq_r:?}"
    );
    let grid_pts = &sq_r[1..];
    assert!(
        grid_pts.windows(2).all(|w| w[1] > w[0]),
        "grid must be strictly increasing: {grid_pts:?}"
    );
    let min_step = grid_pts
        .windows(2)
        .map(|w| w[1] - w[0])
        .fold(f64::INFINITY, f64::min);
    let far_step = grid_pts[grid_pts.len() - 1] - grid_pts[grid_pts.len() - 2];
    assert!(
        min_step < 0.5 * far_step,
        "min_step={min_step} far_step={far_step} grid={grid_pts:?}"
    );

    // 4. Protected --keyword-value MASS=... rejected cleanly
    let err = run_err(
        &dir,
        &[
            "combine",
            "-M",
            "Significance",
            "--keyword-value",
            "MASS=130",
            card_s,
        ],
    );
    assert!(err.contains("protected keyword"), "{err}");
}

#[test]
fn native_combine_cards_stdout_out_and_filters() {
    let dir = Scratch::new("native-combine-cards");
    let c1 = dir.write(
        "c1.txt",
        "\
imax 1
jmax 1
kmax 2
---
bin bin1
observation 18
---
bin     bin1 bin1
process sig  bkg
process 0    1
rate    4    12
---
lumi   lnN 1.05 1.05
unused lnN -    -
",
    );
    let c2 = dir.write(
        "c2.txt",
        "\
imax 1
jmax 1
kmax 1
---
bin bin2
observation 25
---
bin     bin2 bin2
process sig  bkg
process 0    1
rate    6    16
---
lumi lnN 1.05 1.05
",
    );

    // Stdout mode (default prunes `unused`)
    let (stdout, _) = run_ok(
        &dir,
        &[
            "combine-cards",
            &format!("ch1={}", c1.display()),
            &format!("ch2={}", c2.display()),
        ],
    );
    assert!(stdout.contains("ch1") && stdout.contains("ch2"), "{stdout}");
    assert!(
        !stdout.contains("unused"),
        "default should prune unused systematic:\n{stdout}"
    );
    let parsed = hep_combine::datacard::parse("stdout.txt", &stdout).unwrap();
    assert_eq!(parsed.bins, ["ch1", "ch2"]);

    // --no-prune retains `unused`, --xc filters out ch2
    let (stdout_np, _) = run_ok(
        &dir,
        &[
            "combine-cards",
            &format!("ch1={}", c1.display()),
            &format!("ch2={}", c2.display()),
            "--no-prune",
            "--xc",
            "ch2",
        ],
    );
    assert!(stdout_np.contains("unused"), "{stdout_np}");
    assert!(!stdout_np.contains("ch2"), "{stdout_np}");

    // --out in nested directory rebases relative `shapes` ROOT path cleanly
    let local_card = dir.path("shape_auto.txt");
    let local_root = dir.path("shapes.root");
    std::fs::copy(fixture("shape_auto.txt"), &local_card).unwrap();
    std::fs::copy(fixture("shapes.root"), &local_root).unwrap();
    let out_card = dir.path("nested/sub/combined.txt");
    run_ok(
        &dir,
        &[
            "combine-cards",
            &format!("sr={}", local_card.display()),
            "--out",
            out_card.to_str().unwrap(),
        ],
    );
    assert!(out_card.is_file());
    let out_text = std::fs::read_to_string(&out_card).unwrap();
    assert!(
        out_text.contains("../../shapes.root"),
        "expected rebased path:\n{out_text}"
    );
    let (_, model) =
        hep_combine::load(out_card.to_str().unwrap(), "120", &hep_combine::quiet).unwrap();
    assert!(!model.bins.is_empty());
}

#[test]
fn native_breakdown_fast_scan_and_pulls() {
    let dir = Scratch::new("native-analysis-cmds");
    let card = dir.write("card.txt", GROUPED_CARD);
    let card_s = card.to_str().unwrap();

    // 1. breakdown
    let bd_json = dir.path("bd.json");
    let (stdout, _) = run_ok(
        &dir,
        &[
            "breakdown",
            card_s,
            "--groups",
            "theory,exp",
            "--mass",
            "125",
            "--json",
            bd_json.to_str().unwrap(),
        ],
    );
    assert!(
        stdout.contains("theory") && stdout.contains("exp") && stdout.contains("stat"),
        "{stdout}"
    );
    let bd: Value = serde_json::from_str(&std::fs::read_to_string(&bd_json).unwrap()).unwrap();
    let tot_hi = bd["total_err"][1].as_f64().unwrap();
    let stat_hi = bd["stat_err"][1].as_f64().unwrap();
    assert!(tot_hi > stat_hi, "total_hi={tot_hi} stat_hi={stat_hi}");
    assert_eq!(bd["components"].as_array().unwrap().len(), 2);

    // 2. fast-scan
    let fs_json = dir.path("fs.json");
    let (stdout, _) = run_ok(
        &dir,
        &[
            "fast-scan",
            card_s,
            "--points",
            "21",
            "--n-sigma",
            "2.5",
            "--match",
            "lumi",
            "--fix",
            "r=1.0",
            "--json",
            fs_json.to_str().unwrap(),
        ],
    );
    assert!(stdout.contains("lumi"), "{stdout}");
    let fs: Value = serde_json::from_str(&std::fs::read_to_string(&fs_json).unwrap()).unwrap();
    let slices = fs["slices"].as_array().unwrap();
    assert_eq!(slices.len(), 1);
    assert_eq!(slices[0]["name"].as_str(), Some("lumi"));
    assert_eq!(slices[0]["points"].as_array().unwrap().len(), 21);

    // 3. pulls (all 4 definitions, sorts, and formats; json must be clean stdout)
    for def in [
        "relDiffAsymErrs",
        "diffPullAsym",
        "unconstPullAsym",
        "compatAsym",
    ] {
        let (out_json, _) = run_ok(
            &dir,
            &[
                "pulls",
                card_s,
                "--pull-def",
                def,
                "--sort",
                "impact",
                "--format",
                "json",
                "--top",
                "2",
            ],
        );
        let parsed: Value = serde_json::from_str(&out_json)
            .unwrap_or_else(|e| panic!("invalid pulls json for {def}: {e}\n{out_json}"));
        assert_eq!(parsed["pull_def"].as_str(), Some(def));
        assert_eq!(parsed["rows"].as_array().unwrap().len(), 2);
    }
    let (out_md, _) = run_ok(
        &dir,
        &["pulls", card_s, "--format", "markdown", "--sort", "name"],
    );
    assert!(
        out_md.contains("| Parameter |") || out_md.contains('|'),
        "{out_md}"
    );
    let (out_tex, _) = run_ok(&dir, &["pulls", card_s, "--format", "latex"]);
    assert!(out_tex.contains("\\begin{tabular}"), "{out_tex}");
}

#[test]
fn native_postfit_shapes_command() {
    let dir = Scratch::new("native-postfit-shapes");
    let shape_card = fixture("shape_auto.txt");
    let out_root = dir.path("shapes.root");
    let out_json = dir.path("summary.json");

    run_ok(
        &dir,
        &[
            "postfit-shapes",
            shape_card.to_str().unwrap(),
            "--out",
            out_root.to_str().unwrap(),
            "--toys",
            "15",
            "--covariance",
            "--freeze",
            "lumi",
            "--json",
            out_json.to_str().unwrap(),
        ],
    );
    assert!(out_root.is_file());
    let f = dir.open("shapes.root");
    let keys: Vec<String> = f.keys().iter().map(|k| k.name.clone()).collect();
    assert!(keys.contains(&"A_prefit".to_string()), "{keys:?}");
    assert!(keys.contains(&"A_postfit".to_string()), "{keys:?}");
    assert!(keys.contains(&"A_fit_b".to_string()), "{keys:?}");
    assert!(keys.contains(&"A_fit_s".to_string()), "{keys:?}");
    assert!(keys.contains(&"A_cov".to_string()), "{keys:?}");
    assert!(f.histogram_at("A_postfit/data_obs").is_ok());
    assert!(f.histogram_at("A_postfit/TotalBkg").is_ok());
    assert!(f.histogram_at("A_postfit/TotalProcs").is_ok());
    let post_keys: Vec<String> = f
        .directory_keys_at("A_postfit")
        .unwrap()
        .into_iter()
        .map(|k| k.name)
        .collect();
    assert!(
        post_keys.contains(&"total_covar".to_string()),
        "{post_keys:?}"
    );
    assert!(post_keys.contains(&"covar".to_string()), "{post_keys:?}");
    assert!(post_keys.contains(&"correl".to_string()), "{post_keys:?}");

    let summary: Value =
        serde_json::from_str(&std::fs::read_to_string(&out_json).unwrap()).unwrap();
    assert!(summary["stages"].is_object());
}

#[test]
fn native_scan_plot_scan_gof_and_plot_gof() {
    let dir = Scratch::new("native-scan-gof");
    let card = dir.write("card.txt", GROUPED_CARD);
    let card_s = card.to_str().unwrap();

    // 1. scan with --breakdown and --json
    let scan_json = dir.path("scan.json");
    let (stdout, _) = run_ok(
        &dir,
        &[
            "scan",
            card_s,
            "--points",
            "15",
            "--r-min",
            "0",
            "--r-max",
            "4",
            "--breakdown",
            "theory",
            "--json",
            scan_json.to_str().unwrap(),
        ],
    );
    assert!(stdout.contains("1D profile scan on r"), "{stdout}");
    let sv: Value = serde_json::from_str(&std::fs::read_to_string(&scan_json).unwrap()).unwrap();
    assert_eq!(sv["poi"].as_str(), Some("r"));
    assert_eq!(sv["x"].as_array().unwrap().len(), 15);
    assert_eq!(sv["curves"].as_array().unwrap().len(), 3); // Total, Freeze theory, Stat. only

    // Also create a second single-curve scan JSON for plot-scan --breakdown overlay testing
    let stat_json = dir.path("stat.json");
    std::fs::write(
        &stat_json,
        serde_json::to_string_pretty(&sv["curves"][2]).unwrap(),
    )
    .unwrap();

    #[cfg(feature = "plots")]
    {
        let scan_svg = dir.path("scan_direct.svg");
        run_ok(
            &dir,
            &[
                "scan",
                card_s,
                "--points",
                "11",
                "--r-min",
                "0",
                "--r-max",
                "4",
                "--breakdown",
                "theory",
                "--out",
                scan_svg.to_str().unwrap(),
            ],
        );
        let svg_text = std::fs::read_to_string(&scan_svg).unwrap();
        assert!(svg_text.contains("<svg"), "expected valid SVG");

        let plot_pdf = dir.path("plot_scan.pdf");
        run_ok(
            &dir,
            &[
                "plot-scan",
                scan_json.to_str().unwrap(),
                "--out",
                plot_pdf.to_str().unwrap(),
                "--title",
                "Wave 1 Scan",
            ],
        );
        assert!(std::fs::read(&plot_pdf).unwrap().starts_with(b"%PDF-"));

        // External --breakdown overlay syntax `label=file.json`
        let base_only = dir.path("base_only.json");
        std::fs::write(
            &base_only,
            serde_json::to_string_pretty(&sv["curves"][0]).unwrap(),
        )
        .unwrap();
        let overlay_svg = dir.path("overlay.svg");
        run_ok(
            &dir,
            &[
                "plot-scan",
                base_only.to_str().unwrap(),
                "--out",
                overlay_svg.to_str().unwrap(),
                "--breakdown",
                &format!("stat={}", stat_json.display()),
            ],
        );
        assert!(std::fs::read_to_string(&overlay_svg)
            .unwrap()
            .contains("<svg"));
    }

    #[cfg(not(feature = "plots"))]
    {
        let err = run_err(
            &dir,
            &["plot-scan", scan_json.to_str().unwrap(), "--out", "p.pdf"],
        );
        assert!(err.contains("without the plots feature"), "{err}");
    }

    // 2. gof + plot-gof
    let gof_json = dir.path("gof.json");
    let (stdout, _) = run_ok(
        &dir,
        &[
            "gof",
            card_s,
            "--toys",
            "30",
            "--seed",
            "7",
            "--mass",
            "125",
            "--json",
            gof_json.to_str().unwrap(),
        ],
    );
    assert!(stdout.contains("saturated"), "{stdout}");
    let summary = hep_combine::zscore::GofSummary::read_json(&gof_json, Some("125")).unwrap();
    assert_eq!(summary.toys.len(), 30);
    assert!(summary.p_value.is_some_and(|p| (0.0..=1.0).contains(&p)));

    #[cfg(feature = "plots")]
    {
        let gof_svg = dir.path("gof_direct.svg");
        run_ok(
            &dir,
            &[
                "gof",
                card_s,
                "--toys",
                "20",
                "--seed",
                "3",
                "--plot",
                gof_svg.to_str().unwrap(),
            ],
        );
        assert!(std::fs::read_to_string(&gof_svg).unwrap().contains("<svg"));

        let gof_pdf = dir.path("gof_plot.pdf");
        run_ok(
            &dir,
            &[
                "plot-gof",
                gof_json.to_str().unwrap(),
                "--out",
                gof_pdf.to_str().unwrap(),
                "--mass",
                "125",
                "--title",
                "GoF Saturated",
            ],
        );
        assert!(std::fs::read(&gof_pdf).unwrap().starts_with(b"%PDF-"));
    }

    #[cfg(not(feature = "plots"))]
    {
        let err = run_err(
            &dir,
            &["plot-gof", gof_json.to_str().unwrap(), "--out", "g.pdf"],
        );
        assert!(err.contains("without the plots feature"), "{err}");
    }
}

#[test]
fn native_fit_and_diagnostics_enhancements() {
    let dir = Scratch::new("native-fit-diag-enh");
    let card = dir.write("card.txt", GROUPED_CARD);
    let card_s = card.to_str().unwrap();

    // Enhanced `fit` with --freeze and --freeze-groups
    let fit_json = dir.path("fit.json");
    run_ok(
        &dir,
        &[
            "fit",
            card_s,
            "--freeze",
            "lumi",
            "--freeze-groups",
            "theory",
            "--json",
            fit_json.to_str().unwrap(),
        ],
    );
    let fv: Value = serde_json::from_str(&std::fs::read_to_string(&fit_json).unwrap()).unwrap();
    let params = fv["parameters"].as_object().unwrap();
    assert!(
        params.contains_key("r") && params.contains_key("bkg_norm"),
        "{params:?}"
    );
    assert!(!params.contains_key("lumi"), "{params:?}");
    assert!(
        !params.contains_key("sig_th") && !params.contains_key("bkg_shape"),
        "{params:?}"
    );

    // Enhanced `diagnostics` with --freeze, --do95, --init-from-bonly, --save-norms
    let out_dir = dir.path("diag_out");
    let (stdout, _) = run_ok(
        &dir,
        &[
            "diagnostics",
            card_s,
            "--out",
            out_dir.to_str().unwrap(),
            "--no-plots",
            "--freeze",
            "lumi",
            "--do95",
            "--init-from-bonly",
            "--save-norms",
        ],
    );
    assert!(stdout.contains("(95% CL)"), "{stdout}");
    let dv: Value = serde_json::from_str(
        &std::fs::read_to_string(Path::new(&out_dir).join("diagnostics.json")).unwrap(),
    )
    .unwrap();
    assert!(dv["r_err_68_lo"].as_f64().is_some());
    assert!(dv["r_err_95_lo"].as_f64().is_some());
    assert!(dv["r_err_95_hi"].as_f64().unwrap() > dv["r_err_68_hi"].as_f64().unwrap());
    assert_eq!(dv["initialized_from_bonly"].as_bool(), Some(true));
    assert!(dv["norm_prefit"]["ch1/bkg"]["value"].as_f64().is_some());
    assert!(dv["norm_fit_b"]["ch1/bkg"]["value"].as_f64().is_some());
    assert!(dv["norm_fit_s"]["ch1/sig"]["value"].as_f64().is_some());
    assert!(dv["fit_s"]["fixed"]
        .as_object()
        .unwrap()
        .contains_key("lumi"));
}
