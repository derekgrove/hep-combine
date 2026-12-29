//! Integration tests for `v1.1.0` Combine Quirk Registry (`--quirks strict|safe|list`, `EXT-11`)
//! and Boost-compatible table-driven front-end option parser (`EXT-18`, `REV-UX-02` rescoped):
//!
//! 1. Centralized quirk registry (`--quirks list`, `hep-combine quirks`, `hep-combine --quirks list`,
//!    `QuirkMode`, `QuirkTracker` deduplication) covering all 7 documented quirks (`Q003`, `Q004`,
//!    `Q005`, `Q006`, `Q007`, `Q008`, `Q012`).
//! 2. `--quirks strict` (default) vs `--quirks safe` behavioral parity and `[quirk Qxxx]` notices:
//!    - `Q003`: `AsymptoticLimits --rule Pmu` negative quantile branch (Combine positive -2sigma vs exact 0.0).
//!    - `Q004`: `[nofloat]` nuisance attribute (floats in strict vs frozen + reported in safe).
//!    - `Q005`: `lnU` membership in `allConstrainedNuisances` (frozen in strict vs floating in safe).
//!    - `Q006`: Disjoint 68% lower crossing in `MultiDimFit --algo singles` (nearest vs outermost).
//!    - `Q007`: `RooMultiPdf` discrete-profiling penalty count on fit-time frozen shape params.
//!    - `Q008`: `GoodnessOfFit -t N` default toy signal strength `r = 0` notice.
//!    - `Q012`: `MultiDimFit --floatOtherPOIs 1` DoF (`K + n_other` in strict vs exact `K` in safe).
//! 3. Boost `program_options` unambiguous long-option prefix resolution (`--nam`, `--rMi`, `--rMa`,
//!    `--cl` exact precedence over `--clsAcc`, `--rM` / `--set` ambiguity errors, unknown & case
//!    rejections, and `BoolArg` vs pure `Flag` semantics).
//! 4. Method-filtered `-h` / `--help` and output filename parity (`--expectedFromGrid` `quant%.3f.`
//!    and `--saveToys` default seed `.123456.`).

use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::sync::atomic::{AtomicUsize, Ordering};

use hep_combine::multidim;
use hep_combine::quirks::{
    self, OptionKind, PrefixError, QuirkMode, QuirkTracker, COMBINE_OPTIONS, REGISTRY,
};
use hep_root::columns::Kind;
use hep_root::{LocalFile, RootFile};

const BIN: &str = env!("CARGO_BIN_EXE_hep-combine");

static COUNTER: AtomicUsize = AtomicUsize::new(0);

struct Scratch(PathBuf);

impl Scratch {
    fn new(tag: &str) -> Self {
        let id = COUNTER.fetch_add(1, Ordering::Relaxed);
        let dir = PathBuf::from(env!("CARGO_TARGET_TMPDIR"))
            .join(format!("v110-quirks-cli-{tag}-{}-{id}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("create scratch dir");
        Self(dir)
    }

    fn write(&self, name: &str, text: &str) -> PathBuf {
        let p = self.0.join(name);
        std::fs::write(&p, text).expect("write fixture file");
        p
    }

    fn path(&self, name: &str) -> PathBuf {
        self.0.join(name)
    }

    fn open(&self, name: &str) -> RootFile<LocalFile> {
        let p = self.path(name);
        assert!(p.is_file(), "expected ROOT file {} to exist", p.display());
        RootFile::open(LocalFile::open(&p).expect("open local file")).expect("open RootFile")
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
        .expect("run hep-combine")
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

fn column_f64(f: &RootFile<LocalFile>, tree_name: &str, branch: &str) -> Vec<f64> {
    let t = f
        .tree(tree_name)
        .unwrap_or_else(|e| panic!("tree {tree_name}: {e}"));
    let b = t
        .branch(branch)
        .unwrap_or_else(|| panic!("missing branch {branch} in {tree_name}"));
    let v = f
        .read_range(b, 0, t.entries)
        .unwrap_or_else(|e| panic!("read {branch}: {e}"));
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
        other => panic!("unexpected column kind {other:?} for {tree_name}.{branch}"),
    }
}

fn branch_names(f: &RootFile<LocalFile>, tree_name: &str) -> Vec<String> {
    let t = f
        .tree(tree_name)
        .unwrap_or_else(|e| panic!("tree {tree_name}: {e}"));
    t.branches.iter().map(|b| b.name.clone()).collect()
}

fn wave3_fixture(name: &str) -> String {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/vectors/wave3")
        .join(name)
        .to_string_lossy()
        .into_owned()
}

const COUNTING_CARD: &str = "\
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
";

const TWO_SIG_CARD: &str = "\
imax 2
jmax 2
kmax *
------------
bin          ch1   ch2
observation  28    24
------------
bin          ch1   ch1   ch1   ch2   ch2   ch2
process      s1    s2    bkg   s1    s2    bkg
process      -1    0     1     -1    0     1
rate         8.0   2.0   15.0  2.0   8.0   12.0
------------
lumi   lnN   1.05  1.05  1.05  1.05  1.05  1.05
";

// ============================================================================
// 1. Quirk Registry & `--quirks list`
// ============================================================================

#[test]
fn quirks_list_cli_and_registry_api() {
    let dir = Scratch::new("quirks-list");

    // Library API checks
    let expected_ids = ["Q003", "Q004", "Q005", "Q006", "Q007", "Q008", "Q012"];
    assert_eq!(REGISTRY.len(), expected_ids.len());
    for id in expected_ids {
        assert!(quirks::find_quirk(id).is_some(), "missing {id} in REGISTRY");
    }
    let tracker = QuirkTracker::new(QuirkMode::Strict);
    assert!(tracker.emit("Q003"));
    assert!(!tracker.emit("Q003"), "duplicate emit must be suppressed");
    assert_eq!(tracker.emitted_ids(), vec!["Q003".to_string()]);

    // `hep-combine combine --quirks list` (and prefix `--quirk list`) exits 0 without a datacard
    for args in [
        &["combine", "--quirks", "list"][..],
        &["combine", "--quirk", "list"][..],
        &["combine", "-M", "AsymptoticLimits", "--quirks=list"][..],
        &["--quirks", "list"][..],
        &["quirks"][..],
    ] {
        let (stdout, stderr) = run_ok(&dir, args);
        assert!(stderr.is_empty(), "{args:?} unexpected stderr: {stderr}");
        for id in expected_ids {
            assert!(stdout.contains(id), "{args:?} missing {id}:\n{stdout}");
        }
        assert!(
            stdout.contains("strict:") && stdout.contains("safe:"),
            "{stdout}"
        );
    }

    // `hep-combine quirks --json` returns structured JSON array of all 7 quirks
    let (json_out, _) = run_ok(&dir, &["quirks", "--json"]);
    let parsed: serde_json::Value = serde_json::from_str(&json_out).expect("valid quirks JSON");
    let arr = parsed.as_array().expect("JSON array");
    assert_eq!(arr.len(), 7);
    let json_ids: Vec<&str> = arr.iter().map(|v| v["id"].as_str().unwrap()).collect();
    assert_eq!(json_ids, expected_ids);

    // Invalid `--quirks` value fails loudly with non-zero exit
    let card = dir.write("count.txt", COUNTING_CARD);
    let (_, _, err) = run_err(
        &dir,
        &["combine", "--quirks", "bogus", card.to_str().unwrap()],
    );
    assert!(
        err.contains("--quirks bogus: expected strict, safe, or list"),
        "{err}"
    );
}

// ============================================================================
// 2. Q003: AsymptoticLimits `--rule Pmu` Strict vs Safe
// ============================================================================

#[test]
fn q003_asymptotic_pmu_strict_vs_safe() {
    let dir = Scratch::new("q003-pmu");
    let card = dir.write("count.txt", COUNTING_CARD);
    let card_s = card.to_str().unwrap();

    // Default (strict) AND explicit `--quirks strict`: Combine positive -2sigma + `[quirk Q003]`
    for (tag, extra) in [
        ("StrictDef", &[][..]),
        ("StrictExp", &["--quirks", "strict"][..]),
    ] {
        let mut args = vec![
            "combine",
            "-M",
            "AsymptoticLimits",
            card_s,
            "--run",
            "blind",
            "--rule",
            "Pmu",
            "-n",
            tag,
        ];
        args.extend_from_slice(extra);
        let (_, stderr) = run_ok(&dir, &args);
        assert_eq!(
            stderr.matches("[quirk Q003]").count(),
            1,
            "expected deduplicated [quirk Q003] on stderr:\n{stderr}"
        );
        let f = dir.open(&format!("hepCombine{tag}.AsymptoticLimits.mH120.root"));
        let lim = column_f64(&f, "limit", "limit");
        let q = column_f64(&f, "limit", "quantileExpected");
        assert_eq!(lim.len(), 5);
        assert!((q[0] - 0.025).abs() < 1e-5);
        // Real Combine gives ~0.2441 (hep-combine strict gives ~0.2508 > 0.20)
        assert!(
            lim[0] > 0.20 && lim[0] < 0.35,
            "strict Pmu -2sigma must reproduce Combine positive branch (~0.25), got {}",
            lim[0]
        );
    }

    // `--quirks safe`: exact 0.0 at -2sigma and NO strict `[quirk Q003]` reproduction notice
    let (_, safe_err) = run_ok(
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
            "-n",
            "SafePmu",
        ],
    );
    assert!(
        !safe_err.contains("[quirk Q003]"),
        "safe mode must not emit strict Q003 notice:\n{safe_err}"
    );
    let f_safe = dir.open("hepCombineSafePmu.AsymptoticLimits.mH120.root");
    let lim_safe = column_f64(&f_safe, "limit", "limit");
    assert_eq!(lim_safe.len(), 5);
    assert!(
        lim_safe[0].abs() < 1e-9,
        "safe Pmu -2sigma must be exact 0.0, got {}",
        lim_safe[0]
    );
    assert!(
        lim_safe.windows(2).all(|w| w[0] <= w[1] + 1e-9),
        "safe Pmu quantiles must be non-decreasing: {lim_safe:?}"
    );

    // At 90% CL (`--cl 0.9`), strict reproduces Combine's `AsymptoticLimits.cc:436-437` upward
    // sequential search (`-2sigma` squared onto the positive branch at ~0.567 and `-1sigma`
    // clamped upward at that previous limit, `REV-STAT-03`), while safe produces exact 0.0 at
    // -2sigma and exact ~0.228 at -1sigma!
    run_ok(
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
            "--cl",
            "0.9",
            "-n",
            "StrictPmu90",
        ],
    );
    let lim90_strict = column_f64(
        &dir.open("hepCombineStrictPmu90.AsymptoticLimits.mH120.root"),
        "limit",
        "limit",
    );
    assert!(
        lim90_strict[0] > 0.5
            && (lim90_strict[0] - lim90_strict[1]).abs() < 1e-6
            && lim90_strict.windows(2).all(|w| w[0] <= w[1] + 1e-9),
        "strict 90% Pmu reproduces Combine sequential upward search (16% clamped to 2.5% ~0.567): {lim90_strict:?}"
    );

    run_ok(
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
            "--cl",
            "0.9",
            "--quirks",
            "safe",
            "-n",
            "SafePmu90",
        ],
    );
    let f_safe90 = dir.open("hepCombineSafePmu90.AsymptoticLimits.mH120.root");
    let lim90 = column_f64(&f_safe90, "limit", "limit");
    assert!(lim90[0].abs() < 1e-9 && lim90[1] > 0.1, "{lim90:?}");
    assert!(lim90.windows(2).all(|w| w[0] <= w[1] + 1e-9), "{lim90:?}");
}

// ============================================================================
// 3. Q012: MultiDimFit `--floatOtherPOIs 1` Strict (`K + n_other`) vs Safe (`K`)
// ============================================================================

#[test]
fn q012_multidimfit_float_other_pois_strict_vs_safe() {
    let dir = Scratch::new("q012-mdf");
    let card = dir.write("two_sig.txt", TWO_SIG_CARD);
    let card_s = card.to_str().unwrap();

    // 1. `--algo grid` scanning 1 POI (`r1`, K=1) with 1 other floating POI (`r2`, n_other=1)
    let (strict_out, strict_err) = run_ok(
        &dir,
        &[
            "combine",
            "-M",
            "MultiDimFit",
            card_s,
            "-P",
            "multiSignalModel",
            "--PO",
            "map=.*/s1:r1[1,0,5]",
            "--PO",
            "map=.*/s2:r2[1,0,5]",
            "-P",
            "r1",
            "--floatOtherPOIs",
            "1",
            "--algo",
            "grid",
            "--points",
            "5",
            "--alignEdges",
            "1",
            "-n",
            "Q012Strict",
        ],
    );
    assert_eq!(
        strict_err.matches("[quirk Q012]").count(),
        1,
        "expected [quirk Q012] on stderr:\n{strict_err}"
    );
    assert!(
        strict_out.contains("ndof=2"),
        "strict must report ndof=2:\n{strict_out}"
    );

    let (safe_out, safe_err) = run_ok(
        &dir,
        &[
            "combine",
            "-M",
            "MultiDimFit",
            card_s,
            "-P",
            "multiSignalModel",
            "--PO",
            "map=.*/s1:r1[1,0,5]",
            "--PO",
            "map=.*/s2:r2[1,0,5]",
            "-P",
            "r1",
            "--floatOtherPOIs",
            "1",
            "--algo",
            "grid",
            "--points",
            "5",
            "--alignEdges",
            "1",
            "--quirks",
            "safe",
            "-n",
            "Q012Safe",
        ],
    );
    assert!(
        !safe_err.contains("[quirk Q012]"),
        "safe mode must not emit strict Q012 notice:\n{safe_err}"
    );
    assert!(
        safe_out.contains("ndof=1"),
        "safe must report exact ndof=1:\n{safe_out}"
    );

    let f_strict = dir.open("hepCombineQ012Strict.MultiDimFit.mH120.root");
    let f_safe = dir.open("hepCombineQ012Safe.MultiDimFit.mH120.root");
    let dnll_s = column_f64(&f_strict, "limit", "deltaNLL");
    let q_s = column_f64(&f_strict, "limit", "quantileExpected");
    let dnll_safe = column_f64(&f_safe, "limit", "deltaNLL");
    let q_safe = column_f64(&f_safe, "limit", "quantileExpected");
    assert_eq!(dnll_s.len(), dnll_safe.len());
    let mut checked_nonzero = false;
    for i in 1..dnll_s.len() {
        assert!(
            (dnll_s[i] - dnll_safe[i]).abs() < 1e-4,
            "deltaNLL must match at row {i}"
        );
        if dnll_s[i] > 0.25 {
            checked_nonzero = true;
            let expected_strict = multidim::chi2_pvalue(2.0 * dnll_s[i], 2);
            let expected_safe = multidim::chi2_pvalue(2.0 * dnll_safe[i], 1);
            assert!(
                (q_s[i] - expected_strict).abs() < 1e-4,
                "strict row {i}: got {}, expected chi2_pvalue(2*dnll, 2) = {expected_strict}",
                q_s[i]
            );
            assert!(
                (q_safe[i] - expected_safe).abs() < 1e-4,
                "safe row {i}: got {}, expected chi2_pvalue(2*dnll, 1) = {expected_safe}",
                q_safe[i]
            );
            assert!(
                q_safe[i] < q_s[i],
                "1-DoF p-value must be strictly smaller than 2-DoF p-value"
            );
        }
    }
    assert!(
        checked_nonzero,
        "expected at least one grid point with deltaNLL > 0.25"
    );

    // 2. `--algo cross` at 68.27% CL: safe uses 2*dNLL = 1.0 (1 DoF) vs strict 2.2957 (2 DoF)
    run_ok(
        &dir,
        &[
            "combine",
            "-M",
            "MultiDimFit",
            card_s,
            "-P",
            "multiSignalModel",
            "--PO",
            "map=.*/s1:r1[1,0,5]",
            "--PO",
            "map=.*/s2:r2[1,0,5]",
            "-P",
            "r1",
            "--floatOtherPOIs",
            "1",
            "--algo",
            "cross",
            "--cl",
            "0.682689",
            "-n",
            "CrossStrict",
        ],
    );
    run_ok(
        &dir,
        &[
            "combine",
            "-M",
            "MultiDimFit",
            card_s,
            "-P",
            "multiSignalModel",
            "--PO",
            "map=.*/s1:r1[1,0,5]",
            "--PO",
            "map=.*/s2:r2[1,0,5]",
            "-P",
            "r1",
            "--floatOtherPOIs",
            "1",
            "--algo",
            "cross",
            "--cl",
            "0.682689",
            "--quirks",
            "safe",
            "-n",
            "CrossSafe",
        ],
    );
    let fc_strict = dir.open("hepCombineCrossStrict.MultiDimFit.mH120.root");
    let fc_safe = dir.open("hepCombineCrossSafe.MultiDimFit.mH120.root");
    let r1_strict = column_f64(&fc_strict, "limit", "r1");
    let r1_safe = column_f64(&fc_safe, "limit", "r1");
    let width_strict = (r1_strict[2] - r1_strict[1]).abs();
    let width_safe = (r1_safe[2] - r1_safe[1]).abs();
    assert!(
        width_safe < width_strict * 0.85,
        "1-DoF cross interval ({width_safe}) must be significantly tighter than 2-DoF ({width_strict})"
    );
}

// ============================================================================
// 4. Q004 (`[nofloat]`), Q005 (`lnU` in `allConstrainedNuisances`), Q008 (GoF toys)
// ============================================================================

#[test]
fn q004_q005_q008_strict_vs_safe() {
    let dir = Scratch::new("q004-q005-q008");

    // Q004: `[nofloat]` floats in strict (Combine v10.3.1), frozen + reported in safe
    let nofloat_card = "\
imax 1
jmax 1
kmax *
------------
bin          bin1
observation  20
------------
bin          bin1    bin1
process      sig     bkg
process      0       1
rate         3.0     10.0
------------
bsys[nofloat]  lnN  -  1.25
lumi           lnN  1.05 1.05
";
    let nf_path = dir.write("nofloat.txt", nofloat_card);
    let nf_s = nf_path.to_str().unwrap();

    let (_, nf_strict_err) = run_ok(
        &dir,
        &["combine", "-M", "FitDiagnostics", nf_s, "-n", "NFStrict"],
    );
    assert!(nf_strict_err.contains("[quirk Q004]"), "{nf_strict_err}");
    let f_nf_strict = dir.open("hepFitDiagnosticsNFStrict.root");
    assert!(
        branch_names(&f_nf_strict, "tree_fit_sb").contains(&"bsys".to_string()),
        "strict mode must float [nofloat] nuisance bsys"
    );

    let (_, nf_safe_err) = run_ok(
        &dir,
        &[
            "combine",
            "-M",
            "FitDiagnostics",
            nf_s,
            "--quirks",
            "safe",
            "-n",
            "NFSafe",
        ],
    );
    assert!(nf_safe_err.contains("[quirk Q004 (safe)]"), "{nf_safe_err}");
    let f_nf_safe = dir.open("hepFitDiagnosticsNFSafe.root");
    assert!(
        !branch_names(&f_nf_safe, "tree_fit_sb").contains(&"bsys".to_string()),
        "safe mode must freeze [nofloat] nuisance bsys"
    );

    // Q005: `lnU` membership in `allConstrainedNuisances`
    let lnu_card = "\
imax 2
jmax 1
kmax *
------------
bin          sr    cr
observation  22    50
------------
bin          sr    sr    cr    cr
process      sig   bkg   sig   bkg
process      0     1     0     1
rate         5.0   12.0  0.5   45.0
------------
lumi    lnN  1.05  1.05  1.05  1.05
flat_u  lnU  -     1.50  -     1.50
";
    let lnu_path = dir.write("lnu.txt", lnu_card);
    let lnu_s = lnu_path.to_str().unwrap();

    let (_, lnu_strict_err) = run_ok(
        &dir,
        &[
            "combine",
            "-M",
            "FitDiagnostics",
            lnu_s,
            "--freezeParameters",
            "allConstrainedNuisances",
            "-n",
            "LnuStrict",
        ],
    );
    assert!(lnu_strict_err.contains("[quirk Q005]"), "{lnu_strict_err}");
    let b_strict = branch_names(&dir.open("hepFitDiagnosticsLnuStrict.root"), "tree_fit_sb");
    assert!(
        !b_strict.contains(&"flat_u".to_string()),
        "strict freezes flat_u: {b_strict:?}"
    );
    assert!(
        !b_strict.contains(&"lumi".to_string()),
        "strict freezes lumi: {b_strict:?}"
    );

    let (_, lnu_safe_err) = run_ok(
        &dir,
        &[
            "combine",
            "-M",
            "FitDiagnostics",
            lnu_s,
            "--freezeParameters",
            "allConstrainedNuisances",
            "--quirks",
            "safe",
            "-n",
            "LnuSafe",
        ],
    );
    assert!(!lnu_safe_err.contains("[quirk Q005]"), "{lnu_safe_err}");
    let b_safe = branch_names(&dir.open("hepFitDiagnosticsLnuSafe.root"), "tree_fit_sb");
    assert!(
        !b_safe.contains(&"lumi".to_string()),
        "safe freezes constrained lumi: {b_safe:?}"
    );
    assert!(
        b_safe.contains(&"flat_u".to_string()),
        "safe keeps unconstrained lnU floating: {b_safe:?}"
    );

    // Q008: GoodnessOfFit `-t N` default toy signal strength `r = 0`
    let card = dir.write("count.txt", COUNTING_CARD);
    let card_s = card.to_str().unwrap();

    let (_, gof_strict_err) = run_ok(
        &dir,
        &[
            "combine",
            "-M",
            "GoodnessOfFit",
            card_s,
            "--algo",
            "saturated",
            "-t",
            "3",
            "--toysFrequentist",
            "-n",
            "GofStrict",
        ],
    );
    assert!(gof_strict_err.contains("[quirk Q008]"), "{gof_strict_err}");

    let (_, gof_safe_err) = run_ok(
        &dir,
        &[
            "combine",
            "-M",
            "GoodnessOfFit",
            card_s,
            "--algo",
            "saturated",
            "-t",
            "3",
            "--toysFrequentist",
            "--quirks",
            "safe",
            "-n",
            "GofSafe",
        ],
    );
    assert!(
        gof_safe_err.contains("[quirk Q008 (safe)]"),
        "{gof_safe_err}"
    );

    // With explicit `--expectSignal`, Q008 does NOT trigger
    let (_, gof_exp_err) = run_ok(
        &dir,
        &[
            "combine",
            "-M",
            "GoodnessOfFit",
            card_s,
            "--algo",
            "saturated",
            "-t",
            "3",
            "--toysFrequentist",
            "--expectSignal",
            "1",
            "-n",
            "GofExp",
        ],
    );
    assert!(!gof_exp_err.contains("Q008"), "{gof_exp_err}");
}

// ============================================================================
// 5. Q007 (`RooMultiPdf` Penalty Count) & Q006 (Disjoint 68% Interval)
// ============================================================================

#[test]
fn q007_multipdf_penalty_and_q006_disjoint_singles() {
    let dir = Scratch::new("q007-q006");

    // Q007: fit-time freezing of a RooMultiPdf candidate shape parameter (`b_lam` of `bkg_exp`)
    let ws = wave3_fixture("t2w_parametric_ws.root");
    let (_, q7_strict_err) = run_ok(
        &dir,
        &[
            "combine",
            "-M",
            "MultiDimFit",
            &ws,
            "--algo",
            "none",
            "--freezeParameters",
            "b_lam",
            "--saveNLL",
            "-n",
            "Q7Strict",
        ],
    );
    assert!(q7_strict_err.contains("[quirk Q007]"), "{q7_strict_err}");

    let (_, q7_safe_err) = run_ok(
        &dir,
        &[
            "combine",
            "-M",
            "MultiDimFit",
            &ws,
            "--algo",
            "none",
            "--freezeParameters",
            "b_lam",
            "--saveNLL",
            "--quirks",
            "safe",
            "-n",
            "Q7Safe",
        ],
    );
    assert!(q7_safe_err.contains("[quirk Q007 (safe)]"), "{q7_safe_err}");
    // Strict retains construction-time penalty (+0.5 higher penalized NLL than safe when b_lam is frozen!)
    let nll_strict = column_f64(
        &dir.open("hepCombineQ7Strict.MultiDimFit.mH120.root"),
        "limit",
        "nll",
    )[0];
    let nll_safe = column_f64(
        &dir.open("hepCombineQ7Safe.MultiDimFit.mH120.root"),
        "limit",
        "nll",
    )[0];
    assert!(
        ((nll_strict - nll_safe) - 0.5).abs() < 1e-3,
        "expected strict NLL ({nll_strict}) - safe NLL ({nll_safe}) == 0.5 penalty difference"
    );

    // Q006: bimodal / disjoint 68% interval card via strictly-positive quadratic rateParam on r:
    //   bin b1 (scaled): hits obs=101.5 at r≈0.8 and r=3.0, with a huge barrier at r=2.0 (total=30)
    //   bin b2 (linear): prefers r=3.0 (13==13) over r≈0.8 (10.8 vs 13, 2*dNLL≈0.42 < 1.0)
    // => unique global minimum at r≈3.0, disjoint lower 68% island around r≈0.8!
    let bimodal_card = "\
imax 2
jmax 1
kmax *
------------
bin          b1     b2
observation  101.5  13
------------
bin          b1    b1    b2    b2
process      sig   bkg   sig   bkg
process      0     1     0     1
rate         10.0  10.0  1.0   10.0
------------
lumi    lnN  1.01  1.01  1.01  1.01
scale   rateParam b1 sig (1.0+5.0*(@0-2.0)*(@0-2.0)-2.95*(@0-2.0)) r
";
    let bi_path = dir.write("bimodal.txt", bimodal_card);
    let bi_s = bi_path.to_str().unwrap();

    let (_, bi_strict_err) = run_ok(
        &dir,
        &[
            "combine",
            "-M",
            "MultiDimFit",
            bi_s,
            "--algo",
            "singles",
            "--rMin",
            "0",
            "--rMax",
            "4",
            "--setParameters",
            "r=3.0",
            "-n",
            "Q6Strict",
        ],
    );
    let (_, bi_safe_err) = run_ok(
        &dir,
        &[
            "combine",
            "-M",
            "MultiDimFit",
            bi_s,
            "--algo",
            "singles",
            "--rMin",
            "0",
            "--rMax",
            "4",
            "--setParameters",
            "r=3.0",
            "--quirks",
            "safe",
            "-n",
            "Q6Safe",
        ],
    );
    assert!(
        bi_strict_err.contains("[quirk Q006]"),
        "strict must emit Q006:\n{bi_strict_err}"
    );
    assert!(
        bi_safe_err.contains("[quirk Q006 (safe)]"),
        "safe must emit Q006 safe notice:\n{bi_safe_err}"
    );

    let r_strict = column_f64(
        &dir.open("hepCombineQ6Strict.MultiDimFit.mH120.root"),
        "limit",
        "r",
    );
    let r_safe = column_f64(
        &dir.open("hepCombineQ6Safe.MultiDimFit.mH120.root"),
        "limit",
        "r",
    );
    // Row 0 = best (~3.0), row 1 = lower 68% crossing: strict reports nearest (> 2.0), safe reports outermost (< 2.0)!
    assert!(
        r_strict[1] > 2.0 && r_safe[1] < 2.0,
        "expected nearest ({}) > 2.0 and outermost ({}) < 2.0",
        r_strict[1],
        r_safe[1]
    );
}

// ============================================================================
// 6. Boost Prefix Matching, Exact Precedence, Ambiguity & Bool/Flag Semantics
// ============================================================================

#[test]
fn boost_prefix_resolution_and_bool_flag_semantics() {
    let dir = Scratch::new("boost-prefix");
    let card = dir.write("count.txt", COUNTING_CARD);
    let card_s = card.to_str().unwrap();

    // Table API direct checks
    assert_eq!(
        quirks::resolve_long_option("--nam", COMBINE_OPTIONS)
            .unwrap()
            .long,
        "--name"
    );
    assert_eq!(
        quirks::resolve_long_option("--cl", COMBINE_OPTIONS)
            .unwrap()
            .long,
        "--cl"
    );
    assert_eq!(
        quirks::resolve_long_option("--rMi", COMBINE_OPTIONS)
            .unwrap()
            .long,
        "--rMin"
    );
    assert_eq!(
        quirks::resolve_long_option("--rMa", COMBINE_OPTIONS)
            .unwrap()
            .long,
        "--rMax"
    );
    assert_eq!(
        quirks::resolve_long_option("--useMinos", COMBINE_OPTIONS)
            .unwrap()
            .kind,
        OptionKind::Flag
    );
    assert_eq!(
        quirks::resolve_long_option("--uncapped", COMBINE_OPTIONS)
            .unwrap()
            .kind,
        OptionKind::BoolArg
    );
    assert_eq!(
        quirks::resolve_long_option("--rM", COMBINE_OPTIONS),
        Err(PrefixError::Ambiguous {
            prefix: "--rM".to_string(),
            candidates: vec!["--rMin", "--rMax"],
        })
    );

    // End-to-end CLI unambiguous prefixes: `--meth`, `--nam`, `--cl`, `--rMi`, `--rMa`, `--freezePar`, `--mas`
    run_ok(
        &dir,
        &[
            "combine",
            "--meth",
            "AsymptoticLimits",
            "--nam",
            "PrefixTest",
            "--mas",
            "125",
            "--cl",
            "0.9",
            "--rMi",
            "-2",
            "--rMa",
            "20",
            "--freezePar",
            "bkgsys",
            card_s,
        ],
    );
    let f = dir.open("hepCombinePrefixTest.AsymptoticLimits.mH125.root");
    assert_eq!(column_f64(&f, "limit", "limit").len(), 6);

    // Method-scoped prefix `--alg` works for BOTH MultiDimFit (`--algo`) and GoodnessOfFit (`--algorithm`)
    run_ok(
        &dir,
        &[
            "combine",
            "-M",
            "MultiDimFit",
            "--alg",
            "singles",
            "--nam",
            "AlgMdf",
            card_s,
        ],
    );
    assert!(dir
        .path("hepCombineAlgMdf.MultiDimFit.mH120.root")
        .is_file());
    run_ok(
        &dir,
        &[
            "combine",
            "-M",
            "GoodnessOfFit",
            "--alg",
            "saturated",
            "--nam",
            "AlgGof",
            card_s,
        ],
    );
    assert!(dir
        .path("hepCombineAlgGof.GoodnessOfFit.mH120.root")
        .is_file());

    // Ambiguous prefixes fail with Boost-style error listing matching candidates
    let (code, _, err_rm) = run_err(
        &dir,
        &["combine", "-M", "AsymptoticLimits", "--rM", "2", card_s],
    );
    assert_eq!(code, Some(1));
    assert!(
        err_rm.contains("option '--rM' is ambiguous; possible matches: --rMin, --rMax"),
        "{err_rm}"
    );

    let (code, _, err_set) = run_err(
        &dir,
        &["combine", "-M", "AsymptoticLimits", "--set", "r=1", card_s],
    );
    assert_eq!(code, Some(1));
    assert!(
        err_set.contains("option '--set' is ambiguous; possible matches:")
            && err_set.contains("--setParameters")
            && err_set.contains("--setParameterRanges"),
        "{err_set}"
    );

    // BoolArg (`value<bool>`) requires explicit argument; bare `--uncapped` fails like Combine
    let (_, _, err_uncapped_end) = run_err(
        &dir,
        &["combine", "-M", "Significance", card_s, "--uncapped"],
    );
    assert!(
        err_uncapped_end.contains("the required argument for option '--uncapped' is missing"),
        "{err_uncapped_end}"
    );
    let (_, _, err_uncapped_card) = run_err(
        &dir,
        &["combine", "-M", "Significance", "--uncapped", card_s],
    );
    assert!(
        err_uncapped_card.contains("for option '--uncapped' is invalid"),
        "{err_uncapped_card}"
    );

    // Pure zero-token switches reject trailing values (`--useMinos 0`, `--initFromBonly 1`) like Combine
    let (_, _, err_minos) = run_err(
        &dir,
        &["combine", "-M", "Significance", card_s, "--useMinos", "0"],
    );
    assert!(
        err_minos.contains("option '--datacard' cannot be specified more than once"),
        "{err_minos}"
    );
    let (_, _, err_init) = run_err(
        &dir,
        &[
            "combine",
            "-M",
            "FitDiagnostics",
            card_s,
            "--initFromBonly",
            "1",
        ],
    );
    assert!(
        err_init.contains("option '--datacard' cannot be specified more than once"),
        "{err_init}"
    );
    let (_, _, err_minos_eq) = run_err(
        &dir,
        &["combine", "-M", "Significance", card_s, "--useMinos=0"],
    );
    assert!(
        err_minos_eq.contains("option '--useMinos' does not take any arguments"),
        "{err_minos_eq}"
    );
}

// ============================================================================
// 7. Method-Filtered `-h` and Output Filename Parity (`--expectedFromGrid`, `--saveToys`)
// ============================================================================

#[test]
fn method_filtered_help_and_filename_parity() {
    let dir = Scratch::new("help-and-filenames");
    let card = dir.write("count.txt", COUNTING_CARD);
    let card_s = card.to_str().unwrap();

    // Method-filtered `-h` dynamically lists ONLY that method's options + Common options
    let (h_asym, _) = run_ok(&dir, &["combine", "-M", "AsymptoticLimits", "-h"]);
    let (h_mdf, _) = run_ok(&dir, &["combine", "--meth", "MultiDimFit", "--hel"]);
    let (h_hn, _) = run_ok(&dir, &["combine", "-M", "HybridNew", "-h"]);
    let (h_all, _) = run_ok(&dir, &["combine", "-h"]);

    assert!(h_asym.contains("AsymptoticLimits options:"));
    assert!(h_asym.contains("--noFitAsimov") && h_asym.contains("--qtilde"));
    assert!(!h_asym.contains("--floatOtherPOIs") && !h_asym.contains("--expectedFromGrid"));

    assert!(h_mdf.contains("MultiDimFit options:"));
    assert!(h_mdf.contains("--floatOtherPOIs") && h_mdf.contains("--alignEdges"));
    assert!(!h_mdf.contains("--noFitAsimov") && !h_mdf.contains("--expectedFromGrid"));

    assert!(h_hn.contains("HybridNew options:"));
    assert!(h_hn.contains("--expectedFromGrid") && h_hn.contains("--LHCmode"));
    assert!(!h_hn.contains("--alignEdges") && !h_hn.contains("--noFitAsimov"));

    assert_ne!(h_asym, h_mdf);
    assert_ne!(h_mdf, h_hn);
    assert!(
        h_all.contains("-M AsymptoticLimits")
            && h_all.contains("-M MultiDimFit")
            && h_all.contains("-M HybridNew")
    );
    assert!(
        h_all.contains("--quirks"),
        "help must advertise --quirks:\n{h_all}"
    );

    // `--expectedFromGrid Q` (and prefix `--expected Q`) appends `quant%.3f.` to output filename
    run_ok(
        &dir,
        &[
            "combine",
            "-M",
            "HybridNew",
            card_s,
            "--singlePoint",
            "2.0",
            "--expectedFromGrid",
            "0.5",
            "--toysNoSystematics",
            "-T",
            "40",
            "-n",
            "QuantDef",
        ],
    );
    let f_qdef = dir.open("hepCombineQuantDef.HybridNew.mH120.quant0.500.root");
    assert_eq!(column_f64(&f_qdef, "limit", "limit").len(), 1);

    // Prefix `--expected 0.16` with explicit seed `-s 77` -> `.77.quant0.160.root`
    run_ok(
        &dir,
        &[
            "combine",
            "-M",
            "HybridNew",
            card_s,
            "--singlePoint",
            "2.0",
            "--expected",
            "0.16",
            "--toysNoSystematics",
            "-T",
            "40",
            "-s",
            "77",
            "-n",
            "QuantSeed",
        ],
    );
    let f_qseed = dir.open("hepCombineQuantSeed.HybridNew.mH120.77.quant0.160.root");
    let q_col = column_f64(&f_qseed, "limit", "quantileExpected");
    assert!((q_col[0] - 0.16).abs() < 1e-5, "{q_col:?}");

    // `--saveToys` with default seed (123456) adds `.123456.` to output filename (`b6adopt` row 35)
    run_ok(
        &dir,
        &[
            "combine",
            "-M",
            "AsymptoticLimits",
            card_s,
            "--saveToys",
            "-n",
            "SaveSeed",
        ],
    );
    let f_save = dir.open("hepCombineSaveSeed.AsymptoticLimits.mH120.123456.root");
    assert_eq!(column_f64(&f_save, "limit", "iSeed")[0], 123456.0);
}
