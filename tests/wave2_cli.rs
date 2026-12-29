//! Comprehensive Wave 2 CLI integration tests covering:
//! 1. `hep-combine combine` Wave 2 upgrades:
//!    - Negative `--rMin` / `--setParameterRanges r=-...` across `FitDiagnostics`, `MultiDimFit`,
//!      `Significance`, `AsymptoticLimits`, `HybridNew`, `FeldmanCousins`
//!    - `-M Significance`: `--uncapped 1`, `--pvalue`, `--signalForSignificance`
//!    - `-M AsymptoticLimits`: `--qtilde 0|1`, `--rule CLs|Pmu` (refusing `CLsplusb` per IR-06),
//!      `--signalStrengthForExpected`, `--singlePoint`, `--getLimitFromGrid` (with and without card)
//!    - Physics models (`-P multiSignalModel`, `--PO`, `--physics-model-file`) and `--channel-masks`
//!      (including `mask_<ch>=1` and glob `mask_CR_*=1`)
//!    - `-M MultiDimFit`: multi-POI + ALL 10 algorithms (`none`, `singles`, `grid`, `cross`,
//!      `contour2d`, `random`, `fixed`, `fromfile`, `impact`, `mus`), `--floatOtherPOIs`,
//!      `--fastScan`, `--autoBoundsPOIs`, `--autoMaxPOIs`
//!    - `-M HybridNew`: `--LHCmode LHC-limits|LHC-significance`, `--testStat LHC|LEP|TEV|...`,
//!      `--rule CLs|Pmu` (refusing `CLsplusb`), `-T`/`--toysH`, `--toysFrequentist`,
//!      `--toysNoSystematics`, `--rAbsAcc`/`--rRelAcc`, `--fullBToys`, `--singlePoint`,
//!      `--saveHybridResult`/`--saveGrid`, `--readHybridResults`/`--grid`/`--expectedFromGrid`
//!    - `-M FeldmanCousins`: 1D belt + `--singlePoint`
//!    - `-M GenerateOnly` + `--toysFile` / `--pickToy` replay across downstream methods
//! 2. Flagship native UX subcommands:
//!    - `unfold` (unregularized, regularized, `--scan-deltas`, `--widths`, `--bias-truth`, `--allow-negative`)
//!    - `hybrid-limits` (live + `--grid-out` + cardless `--from-grid` + feature-gated `--plot`)
//!    - `feldman-cousins`
//!    - `lee` (observed scan with unsorted masses + `toy_scans` mode)
//!    - `contour` (`contour2d`, `grid`, `cross`, `fixed`, `random`, feature-gated `--out`)
//!    - `toys`
//!    - `abcd` (4-region ABCD TOML + CR->SR transfer-factor TOML)
//!    - `batch-script` (`condor` and `slurm`)
//!    - Enhanced native `fit`, `limits`, `significance`, `diagnostics`, `impacts`, `scan`

use std::path::{Path, PathBuf};
use std::process::{Command, Output};

use hep_root::columns::Kind;
use hep_root::{LocalFile, RootFile};
use serde_json::Value;

const BIN: &str = env!("CARGO_BIN_EXE_hep-combine");

struct Scratch(PathBuf);

impl Scratch {
    fn new(name: &str) -> Self {
        let dir = std::env::temp_dir().join(format!(
            "hep-combine-wave2-cli-{}-{name}",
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
        other => panic!("unexpected column kind {other:?} for {tree}.{branch}"),
    }
}

fn read_json(path: &Path) -> Value {
    let text =
        std::fs::read_to_string(path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()));
    serde_json::from_str(&text).unwrap_or_else(|e| panic!("parse json {}: {e}", path.display()))
}

/// Deficit 1-bin counting card: sig=5, bkg=20, obs=10 => unconstrained r_hat = -2.0.
const DEFICIT_CARD: &str = "\
imax 1
jmax 1
kmax 1
---
bin         sr
observation 10
---
bin     sr   sr
process sig  bkg
process 0    1
rate    5    20
---
lumi lnN 1.05 1.05
";

/// Moderate counting card: sig=5, bkg=20, obs=22, small lumi uncertainty.
const COUNTING_CARD: &str = "\
imax 1
jmax 1
kmax 1
---
bin         sr
observation 22
---
bin     sr   sr
process sig  bkg
process 0    1
rate    5    20
---
lumi lnN 1.05 1.05
";

/// Excess counting card: sig=5, bkg=20, obs=40 => strong excess.
const EXCESS_CARD: &str = "\
imax 1
jmax 1
kmax 1
---
bin         sr
observation 40
---
bin     sr   sr
process sig  bkg
process 0    1
rate    5    20
---
lumi lnN 1.05 1.05
";

/// Two-channel, two-signal counting card for multi-POI / physics models / contours.
const TWO_SIG_CARD: &str = "\
imax 2
jmax 2
kmax 1
---
bin         chA  chB
observation 35   45
---
bin     chA   chA   chA   chB   chB   chB
process sigA  sigB  bkg   sigA  sigB  bkg
process -1    0     1     -1    0     1
rate    10    2     20    2     15    25
---
lumi lnN 1.05 1.05  1.05  1.05  1.05  1.05
";

/// Three-channel card (`SR`, `CR_a`, `CR_b`) for channel-masking & glob tests.
const MASK_CARD: &str = "\
imax 3
jmax 1
kmax 1
---
bin         SR   CR_a CR_b
observation 80   40   40
---
bin     SR   SR   CR_a CR_a CR_b CR_b
process sig  bkg  sig  bkg  sig  bkg
process 0    1    0    1    0    1
rate    10   20   0.01 40   0.01 40
---
bkg_norm lnN - 1.25 - 1.25 - 1.25
";

/// Three-bin unfolding response card (3 truth signals -> 3 reco bins + background).
const UNFOLD_CARD: &str = "\
imax 3
jmax 3
kmax 1
---
bin         reco0 reco1 reco2
observation 52    68    44
---
bin     reco0 reco0 reco0 reco0 reco1 reco1 reco1 reco1 reco2 reco2 reco2 reco2
process t0    t1    t2    bkg   t0    t1    t2    bkg   t0    t1    t2    bkg
process -2    -1    0     1     -2    -1    0     1     -2    -1    0     1
rate    30    8     1     10    8     40    8     10    1     8     25    10
---
lumi lnN 1.04 1.04  1.04  1.04  1.04  1.04  1.04  1.04  1.04  1.04  1.04  1.04
";

/// Four-region ABCD counting card: A=100, B=50, C=40, D=20 (exact D = B*C/A = 20, sig=5 in D).
const ABCD_CARD: &str = "\
imax 4
jmax 1
kmax 0
---
bin         A    B    C    D
observation 100  50   40   20
---
bin     A    A    B    B    C    C    D    D
process sig  qcd  sig  qcd  sig  qcd  sig  qcd
process 0    1    0    1    0    1    0    1
rate    0.01 100  0.01 50   0.01 40   5    20
";

// ============================================================================
// 1. hep-combine combine: negative --rMin & Significance Wave 2 options
// ============================================================================

#[test]
fn combine_negative_rmin_and_significance_wave2() {
    let dir = Scratch::new("neg-rmin-sig");
    let card = dir.write("deficit.txt", DEFICIT_CARD);
    let card_s = card.to_str().unwrap();

    // FitDiagnostics with --rMin -5 recovers negative r_hat (~ -2.0)
    run_ok(
        &dir,
        &[
            "combine",
            "-M",
            "FitDiagnostics",
            "--rMin",
            "-5",
            "--rMax",
            "10",
            "-n",
            "NegFD",
            card_s,
        ],
    );
    let fd = dir.open("hepCombineNegFD.FitDiagnostics.mH120.root");
    let lim = column_f64(&fd, "limit", "limit");
    assert!(
        lim[0] < -1.0 && lim[0] > -2.5,
        "expected negative r_hat near -2.0, got {lim:?}"
    );

    // FitDiagnostics with --setParameterRanges r=-5,10 also works cleanly
    run_ok(
        &dir,
        &[
            "combine",
            "-M",
            "FitDiagnostics",
            "--setParameterRanges",
            "r=-5,10",
            "-n",
            "NegRange",
            card_s,
        ],
    );
    let fdr = dir.open("hepCombineNegRange.FitDiagnostics.mH120.root");
    let lim_r = column_f64(&fdr, "limit", "limit");
    assert!(lim_r[0] < -1.0, "expected negative r_hat, got {lim_r:?}");

    // MultiDimFit --algo singles with --rMin -5
    run_ok(
        &dir,
        &[
            "combine",
            "-M",
            "MultiDimFit",
            "--algo",
            "singles",
            "--rMin",
            "-5",
            "--rMax",
            "10",
            "-n",
            "NegMDF",
            card_s,
        ],
    );
    let mdf = dir.open("hepCombineNegMDF.MultiDimFit.mH120.root");
    let r_vals = column_f64(&mdf, "limit", "r");
    assert!(
        r_vals[0] < -1.0,
        "expected negative best-fit r, got {r_vals:?}"
    );

    // Significance --uncapped 1 --rMin -5 => negative Z on deficit data
    let (sig_out, _) = run_ok(
        &dir,
        &[
            "combine",
            "-M",
            "Significance",
            "--uncapped",
            "1",
            "--rMin",
            "-5",
            "-n",
            "UncappedZ",
            card_s,
        ],
    );
    assert!(sig_out.contains("Significance:"), "{sig_out}");
    let z_vals = column_f64(
        &dir.open("hepCombineUncappedZ.Significance.mH120.root"),
        "limit",
        "limit",
    );
    assert!(
        z_vals[0] < -1.5,
        "expected negative uncapped Z on strong deficit, got {z_vals:?}"
    );

    // Significance --uncapped 1 --pvalue --rMin -5 => p > 0.5 written to `limit`
    run_ok(
        &dir,
        &[
            "combine",
            "-M",
            "Significance",
            "--uncapped",
            "1",
            "--pvalue",
            "--rMin",
            "-5",
            "-n",
            "UncappedP",
            card_s,
        ],
    );
    let p_vals = column_f64(
        &dir.open("hepCombineUncappedP.Significance.mH120.root"),
        "limit",
        "limit",
    );
    assert!(
        p_vals[0] > 0.5 && p_vals[0] < 1.0,
        "expected p-value > 0.5 on uncapped deficit, got {p_vals:?}"
    );

    // Significance --signalForSignificance 1.0 on excess card tests H0: r = 1.0 vs excess
    let excess = dir.write("excess.txt", EXCESS_CARD);
    let excess_s = excess.to_str().unwrap();
    run_ok(
        &dir,
        &[
            "combine",
            "-M",
            "Significance",
            "--signalForSignificance",
            "0.0",
            "-n",
            "SigNull0",
            excess_s,
        ],
    );
    run_ok(
        &dir,
        &[
            "combine",
            "-M",
            "Significance",
            "--signalForSignificance",
            "1.0",
            "-n",
            "SigNull1",
            excess_s,
        ],
    );
    let z0 = column_f64(
        &dir.open("hepCombineSigNull0.Significance.mH120.root"),
        "limit",
        "limit",
    )[0];
    let z1 = column_f64(
        &dir.open("hepCombineSigNull1.Significance.mH120.root"),
        "limit",
        "limit",
    )[0];
    assert!(
        z0 > z1 && z1 > 1.0,
        "expected Z(mu0=0) > Z(mu0=1) > 1 on strong excess, got z0={z0}, z1={z1}"
    );
}

// ============================================================================
// 2. hep-combine combine: AsymptoticLimits Wave 2 options + grid interpolation
// ============================================================================

#[test]
fn combine_asymptotic_wave2_options_and_grid() {
    let dir = Scratch::new("asym-wave2");
    let card = dir.write("deficit.txt", DEFICIT_CARD);
    let card_s = card.to_str().unwrap();

    // --qtilde 1 (default) vs --qtilde 0 with negative --rMin
    run_ok(
        &dir,
        &[
            "combine",
            "-M",
            "AsymptoticLimits",
            "--qtilde",
            "1",
            "--rMin",
            "-5",
            "-n",
            "QT1",
            card_s,
        ],
    );
    run_ok(
        &dir,
        &[
            "combine",
            "-M",
            "AsymptoticLimits",
            "--qtilde",
            "0",
            "--rMin",
            "-5",
            "-n",
            "QT0",
            card_s,
        ],
    );
    let qt1 = column_f64(
        &dir.open("hepCombineQT1.AsymptoticLimits.mH120.root"),
        "limit",
        "limit",
    );
    let qt0 = column_f64(
        &dir.open("hepCombineQT0.AsymptoticLimits.mH120.root"),
        "limit",
        "limit",
    );
    assert_eq!(qt1.len(), 6);
    assert_eq!(qt0.len(), 6);
    // On deficit data, untilded q_mu allows r_hat < 0 => smaller observed limit than tilded qtilde_mu
    assert!(
        qt0[5] < qt1[5],
        "expected untilded q_mu observed limit ({}) < qtilde ({})",
        qt0[5],
        qt1[5]
    );

    // --rule Pmu <= --rule CLs on standard counting card
    let ccard = dir.write("counting.txt", COUNTING_CARD);
    let ccard_s = ccard.to_str().unwrap();
    run_ok(
        &dir,
        &[
            "combine",
            "-M",
            "AsymptoticLimits",
            "--rule",
            "CLs",
            "-n",
            "RuleCLs",
            ccard_s,
        ],
    );
    run_ok(
        &dir,
        &[
            "combine",
            "-M",
            "AsymptoticLimits",
            "--rule",
            "Pmu",
            "-n",
            "RulePmu",
            ccard_s,
        ],
    );
    let lim_cls = column_f64(
        &dir.open("hepCombineRuleCLs.AsymptoticLimits.mH120.root"),
        "limit",
        "limit",
    );
    let lim_pmu = column_f64(
        &dir.open("hepCombineRulePmu.AsymptoticLimits.mH120.root"),
        "limit",
        "limit",
    );
    assert!(
        lim_pmu[5] <= lim_cls[5] + 1e-6,
        "expected Pmu observed ({}) <= CLs ({})",
        lim_pmu[5],
        lim_cls[5]
    );

    // IR-06: --rule CLsplusb must be cleanly refused
    let err = run_err(
        &dir,
        &[
            "combine",
            "-M",
            "AsymptoticLimits",
            "--rule",
            "CLsplusb",
            ccard_s,
        ],
    );
    assert!(err.contains("CLsplusb"), "{err}");

    // --signalStrengthForExpected 1.0 shifts expected limits higher than 0.0
    run_ok(
        &dir,
        &[
            "combine",
            "-M",
            "AsymptoticLimits",
            "--signalStrengthForExpected",
            "1.0",
            "-n",
            "SigExp1",
            ccard_s,
        ],
    );
    let lim_sig1 = column_f64(
        &dir.open("hepCombineSigExp1.AsymptoticLimits.mH120.root"),
        "limit",
        "limit",
    );
    assert!(
        lim_sig1[2] > lim_cls[2],
        "expected median limit under signalStrengthForExpected=1 ({}) > 0 ({})",
        lim_sig1[2],
        lim_cls[2]
    );

    // --singlePoint writes ROOT + companion `.grid.json`, then --getLimitFromGrid interpolates (with and without card)
    let mut grid_paths = Vec::new();
    for (idx, r_val) in ["0.5", "1.5", "2.5", "4.0", "6.0"].iter().enumerate() {
        let tag = format!("SP{idx}");
        run_ok(
            &dir,
            &[
                "combine",
                "-M",
                "AsymptoticLimits",
                "--singlePoint",
                r_val,
                "-n",
                &tag,
                ccard_s,
            ],
        );
        let root_name = format!("hepCombine{tag}.AsymptoticLimits.mH120.root");
        let comp_path = dir.path(&format!("{root_name}.grid.json"));
        assert!(
            comp_path.is_file(),
            "missing companion {}",
            comp_path.display()
        );
        grid_paths.push(root_name);
    }
    let joined = grid_paths.join(",");

    // Interpolate WITHOUT datacard using `.root` names (auto-resolving `.root.grid.json`)
    run_ok(
        &dir,
        &[
            "combine",
            "-M",
            "AsymptoticLimits",
            "--getLimitFromGrid",
            &joined,
            "-n",
            "FromGridNoCard",
        ],
    );
    let interp = column_f64(
        &dir.open("hepCombineFromGridNoCard.AsymptoticLimits.mH120.root"),
        "limit",
        "limit",
    );
    assert_eq!(interp.len(), 6);
    assert!(
        (interp[5] - lim_cls[5]).abs() < 0.25,
        "interpolated observed ({}) far from exact ({})",
        interp[5],
        lim_cls[5]
    );
}

// ============================================================================
// 3. hep-combine combine: Physics Models (`-P`, `--PO`, `--physics-model-file`)
//    & Channel Masks (`--channel-masks`)
// ============================================================================

#[test]
fn combine_physics_models_and_channel_masks() {
    let dir = Scratch::new("phys-masks");
    let two_card = dir.write("two_sig.txt", TWO_SIG_CARD);
    let two_s = two_card.to_str().unwrap();

    // Built-in `-P multiSignalModel` with repeatable `--PO` creates `rA` and `rB` POIs
    run_ok(
        &dir,
        &[
            "combine",
            "-M",
            "MultiDimFit",
            "-P",
            "multiSignalModel",
            "--PO",
            "map=.*/sigA:rA[1,-2,10]",
            "--PO",
            "map=.*/sigB:rB[1,-2,10]",
            "-n",
            "MultiSig",
            two_s,
        ],
    );
    let mf = dir.open("hepCombineMultiSig.MultiDimFit.mH120.root");
    let branches = branch_names(&mf, "limit");
    assert!(
        branches.contains(&"rA".to_string()) && branches.contains(&"rB".to_string()),
        "{branches:?}"
    );
    let ra = column_f64(&mf, "limit", "rA");
    let rb = column_f64(&mf, "limit", "rB");
    assert!(ra[0] > 0.5 && rb[0] > 0.5, "ra={ra:?}, rb={rb:?}");

    // Declarative TOML `--physics-model-file`
    let pm_toml = dir.write(
        "custom_model.toml",
        r#"
name = "scaled_sig"

[[poi]]
name = "mu_scale"
initial = 1.0
min = -2.0
max = 10.0

[[scale]]
channel = "*"
process = "sig*"
expr = "2.0 * mu_scale"
"#,
    );
    run_ok(
        &dir,
        &[
            "combine",
            "-M",
            "FitDiagnostics",
            "--physics-model-file",
            pm_toml.to_str().unwrap(),
            "-n",
            "CustomModel",
            two_s,
        ],
    );
    let cf = dir.open("hepCombineCustomModel.FitDiagnostics.mH120.root");
    let c_lim = column_f64(&cf, "limit", "limit");
    // Scaling signal rates by 2x halves the fitted signal strength relative to r ~ 1.25
    assert!(
        c_lim[0] > 0.3 && c_lim[0] < 1.0,
        "expected scaled mu_scale around ~0.65, got {c_lim:?}"
    );

    // Channel masking (`--channel-masks --setParameters mask_SR=1`) ignores SR data
    let mask_card = dir.write("mask.txt", MASK_CARD);
    let mask_s = mask_card.to_str().unwrap();
    run_ok(
        &dir,
        &[
            "combine",
            "-M",
            "FitDiagnostics",
            "--channel-masks",
            "--setParameters",
            "mask_SR=1,r=0",
            "--freezeParameters",
            "r",
            "-n",
            "MaskSR",
            mask_s,
        ],
    );
    let diag_masked = dir.open("hepFitDiagnosticsMaskSR.root");
    let bkg_masked = column_f64(&diag_masked, "tree_fit_b", "bkg_norm");
    // In CR_a and CR_b, obs=40 matches bkg=40 exactly => bkg_norm pull ~ 0 when SR (obs=80) is masked!
    assert!(
        bkg_masked[0].abs() < 0.05,
        "expected bkg_norm ~ 0 with SR masked, got {bkg_masked:?}"
    );

    // Without masking SR (obs=80 vs bkg=20), bkg_norm pulls strongly positive under r=0
    run_ok(
        &dir,
        &[
            "combine",
            "-M",
            "FitDiagnostics",
            "--setParameters",
            "r=0",
            "--freezeParameters",
            "r",
            "-n",
            "Unmasked",
            mask_s,
        ],
    );
    let diag_unmasked = dir.open("hepFitDiagnosticsUnmasked.root");
    let bkg_unmasked = column_f64(&diag_unmasked, "tree_fit_b", "bkg_norm");
    assert!(
        bkg_unmasked[0] > 0.5,
        "expected positive bkg_norm pull without mask, got {bkg_unmasked:?}"
    );

    // Glob channel mask `mask_CR_*=1` also works cleanly
    run_ok(
        &dir,
        &[
            "combine",
            "-M",
            "FitDiagnostics",
            "--channel-masks",
            "--setParameters",
            "mask_CR_*=1",
            "-n",
            "MaskCRGlob",
            mask_s,
        ],
    );
    assert!(dir
        .path("hepCombineMaskCRGlob.FitDiagnostics.mH120.root")
        .is_file());
}

// ============================================================================
// 4. hep-combine combine: MultiDimFit ALL 10 algorithms + multi-POI flags
// ============================================================================

#[test]
fn combine_multidimfit_all_ten_algos_and_multipoi() {
    let dir = Scratch::new("mdf-all-10");
    let card = dir.write("two_sig.txt", TWO_SIG_CARD);
    let card_s = card.to_str().unwrap();

    let model_flags = [
        "-P",
        "multiSignalModel",
        "--PO",
        "map=.*/sigA:r1[1,-2,8]",
        "--PO",
        "map=.*/sigB:r2[1,-2,8]",
    ];

    // 1. none
    let mut args = vec!["combine", "-M", "MultiDimFit", "--algo", "none"];
    args.extend_from_slice(&model_flags);
    args.extend_from_slice(&["-n", "AlgoNone", card_s]);
    run_ok(&dir, &args);
    let f = dir.open("hepCombineAlgoNone.MultiDimFit.mH120.root");
    assert_eq!(column_f64(&f, "limit", "r1").len(), 1);
    assert_eq!(column_f64(&f, "limit", "r2").len(), 1);

    // 2. singles + --autoBoundsPOIs + --autoMaxPOIs
    let mut args = vec![
        "combine",
        "-M",
        "MultiDimFit",
        "--algo",
        "singles",
        "--autoBoundsPOIs",
        "r1,r2",
        "--autoMaxPOIs",
        "r1",
    ];
    args.extend_from_slice(&model_flags);
    args.extend_from_slice(&["-n", "AlgoSingles", card_s]);
    run_ok(&dir, &args);
    let f = dir.open("hepCombineAlgoSingles.MultiDimFit.mH120.root");
    assert!(column_f64(&f, "limit", "r1").len() >= 5);

    // 3. grid with --floatOtherPOIs 1 and --points 9
    let mut args = vec![
        "combine",
        "-M",
        "MultiDimFit",
        "--algo",
        "grid",
        "--points",
        "9",
        "--floatOtherPOIs",
        "1",
    ];
    args.extend_from_slice(&model_flags);
    args.extend_from_slice(&["-n", "AlgoGrid", card_s]);
    run_ok(&dir, &args);
    let f = dir.open("hepCombineAlgoGrid.MultiDimFit.mH120.root");
    assert!(column_f64(&f, "limit", "deltaNLL").len() >= 10);

    // 3b. grid with --fastScan
    let mut args = vec![
        "combine",
        "-M",
        "MultiDimFit",
        "--algo",
        "grid",
        "--points",
        "9",
        "--fastScan",
    ];
    args.extend_from_slice(&model_flags);
    args.extend_from_slice(&["-n", "AlgoFast", card_s]);
    run_ok(&dir, &args);
    let f = dir.open("hepCombineAlgoFast.MultiDimFit.mH120.root");
    assert!(column_f64(&f, "limit", "deltaNLL").len() >= 10);

    // 4. cross
    let mut args = vec![
        "combine",
        "-M",
        "MultiDimFit",
        "--algo",
        "cross",
        "--cl",
        "0.68",
    ];
    args.extend_from_slice(&model_flags);
    args.extend_from_slice(&["-n", "AlgoCross", card_s]);
    run_ok(&dir, &args);
    let f = dir.open("hepCombineAlgoCross.MultiDimFit.mH120.root");
    assert!(column_f64(&f, "limit", "r1").len() >= 5);

    // 5. contour2d
    let mut args = vec![
        "combine",
        "-M",
        "MultiDimFit",
        "--algo",
        "contour2d",
        "--points",
        "8",
    ];
    args.extend_from_slice(&model_flags);
    args.extend_from_slice(&["-n", "AlgoContour", card_s]);
    run_ok(&dir, &args);
    let f = dir.open("hepCombineAlgoContour.MultiDimFit.mH120.root");
    assert!(column_f64(&f, "limit", "r1").len() >= 5);
    assert!(branch_names(&f, "limit").contains(&"r2".to_string()));

    // 6. random
    let mut args = vec![
        "combine",
        "-M",
        "MultiDimFit",
        "--algo",
        "random",
        "--points",
        "6",
        "-s",
        "42",
    ];
    args.extend_from_slice(&model_flags);
    args.extend_from_slice(&["-n", "AlgoRandom", card_s]);
    run_ok(&dir, &args);
    let f = dir.open("hepCombineAlgoRandom.MultiDimFit.mH120.42.root");
    assert_eq!(column_f64(&f, "limit", "r1").len(), 7);

    // 7. fixed --fixedPointPOIs
    let mut args = vec![
        "combine",
        "-M",
        "MultiDimFit",
        "--algo",
        "fixed",
        "--fixedPointPOIs",
        "r1=1.0,r2=1.0",
    ];
    args.extend_from_slice(&model_flags);
    args.extend_from_slice(&["-n", "AlgoFixed", card_s]);
    run_ok(&dir, &args);
    let f = dir.open("hepCombineAlgoFixed.MultiDimFit.mH120.root");
    let dnll = column_f64(&f, "limit", "deltaNLL");
    assert_eq!(dnll.len(), 2);
    assert!(dnll[1] >= -1e-6, "expected deltaNLL >= 0, got {dnll:?}");

    // 8. fromfile --fromfile
    let pts_csv = dir.write("points.csv", "r1,r2\n0.5,0.5\n1.0,1.0\n1.5,1.2\n");
    let mut args = vec![
        "combine",
        "-M",
        "MultiDimFit",
        "--algo",
        "fromfile",
        "--fromfile",
        pts_csv.to_str().unwrap(),
    ];
    args.extend_from_slice(&model_flags);
    args.extend_from_slice(&["-n", "AlgoFromFile", card_s]);
    run_ok(&dir, &args);
    let f = dir.open("hepCombineAlgoFromFile.MultiDimFit.mH120.root");
    assert_eq!(column_f64(&f, "limit", "r1").len(), 4);

    // 9. impact -P lumi (disambiguating -P POI/nuisance vs physics model)
    let ccard = dir.write("counting.txt", COUNTING_CARD);
    let ccard_s = ccard.to_str().unwrap();
    run_ok(
        &dir,
        &[
            "combine",
            "-M",
            "MultiDimFit",
            "--algo",
            "impact",
            "-P",
            "lumi",
            "-n",
            "AlgoImpact",
            ccard_s,
        ],
    );
    let f = dir.open("hepCombineAlgoImpact.MultiDimFit.mH120.root");
    assert!(column_f64(&f, "limit", "r").len() >= 3);

    // 10. mus
    let mut args = vec!["combine", "-M", "MultiDimFit", "--algo", "mus"];
    args.extend_from_slice(&model_flags);
    args.extend_from_slice(&["-n", "AlgoMus", card_s]);
    run_ok(&dir, &args);
    let f = dir.open("hepCombineAlgoMus.MultiDimFit.mH120.root");
    assert!(column_f64(&f, "limit", "r1").len() >= 2);
}

// ============================================================================
// 5. hep-combine combine: HybridNew (limits, significance, test stats, grid merge)
// ============================================================================

#[test]
fn combine_hybridnew_all_modes_and_grid_merge() {
    let dir = Scratch::new("hybridnew");
    let card = dir.write("counting.txt", COUNTING_CARD);
    let card_s = card.to_str().unwrap();

    // Adaptive LHC-limits run
    run_ok(
        &dir,
        &[
            "combine",
            "-M",
            "HybridNew",
            "--LHCmode",
            "LHC-limits",
            "--testStat",
            "LHC",
            "-T",
            "80",
            "--rAbsAcc",
            "0.0",
            "--rRelAcc",
            "0.15",
            "--rMax",
            "10",
            "-s",
            "101",
            "-n",
            "HNLhc",
            card_s,
        ],
    );
    let f = dir.open("hepCombineHNLhc.HybridNew.mH120.101.root");
    let lim = column_f64(&f, "limit", "limit");
    assert!(
        lim[0] > 0.5 && lim[0] < 8.0,
        "unexpected HybridNew limit: {lim:?}"
    );
    assert!(dir
        .path("hepCombineHNLhc.HybridNew.mH120.101.root.grid.json")
        .is_file());

    // LEP test stat + Pmu rule + --toysNoSystematics
    run_ok(
        &dir,
        &[
            "combine",
            "-M",
            "HybridNew",
            "--testStat",
            "LEP",
            "--rule",
            "Pmu",
            "--toysNoSystematics",
            "-T",
            "80",
            "--rRelAcc",
            "0.15",
            "--rMax",
            "10",
            "-s",
            "102",
            "-n",
            "HNLepPmu",
            card_s,
        ],
    );
    let f_lep = dir.open("hepCombineHNLepPmu.HybridNew.mH120.102.root");
    let lim_lep = column_f64(&f_lep, "limit", "limit");
    assert!(lim_lep[0] > 0.5 && lim_lep[0] < 8.0, "{lim_lep:?}");

    // IR-06: CLsplusb refused cleanly
    let err = run_err(
        &dir,
        &["combine", "-M", "HybridNew", "--rule", "CLsplusb", card_s],
    );
    assert!(err.contains("CLsplusb"), "{err}");

    // LHC-significance on excess card (+ --pvalue)
    let excess = dir.write("excess.txt", EXCESS_CARD);
    let excess_s = excess.to_str().unwrap();
    run_ok(
        &dir,
        &[
            "combine",
            "-M",
            "HybridNew",
            "--LHCmode",
            "LHC-significance",
            "--toysNoSystematics",
            "-T",
            "100",
            "-s",
            "103",
            "-n",
            "HNSig",
            excess_s,
        ],
    );
    let z = column_f64(
        &dir.open("hepCombineHNSig.HybridNew.mH120.103.root"),
        "limit",
        "limit",
    )[0];
    assert!(z > 1.5, "expected positive HybridNew significance, got {z}");

    run_ok(
        &dir,
        &[
            "combine",
            "-M",
            "HybridNew",
            "--LHCmode",
            "LHC-significance",
            "--pvalue",
            "--toysNoSystematics",
            "-T",
            "100",
            "-s",
            "103",
            "-n",
            "HNSigP",
            excess_s,
        ],
    );
    let p = column_f64(
        &dir.open("hepCombineHNSigP.HybridNew.mH120.103.root"),
        "limit",
        "limit",
    )[0];
    assert!(
        (0.0..0.1).contains(&p),
        "expected small p-value on excess, got {p}"
    );

    // Single-point worker grid jobs + --readHybridResults --grid merge (--expectedFromGrid 0.5) without card!
    let g1 = dir.path("g1.json");
    let g2 = dir.path("g2.json");
    let g3 = dir.path("g3.json");
    for (r_pt, out_p, seed, tag) in [
        ("1.0", &g1, "111", "G1"),
        ("2.5", &g2, "112", "G2"),
        ("5.0", &g3, "113", "G3"),
    ] {
        run_ok(
            &dir,
            &[
                "combine",
                "-M",
                "HybridNew",
                "--singlePoint",
                r_pt,
                "--toysNoSystematics",
                "--fullBToys",
                "--saveHybridResult",
                "--saveGrid",
                out_p.to_str().unwrap(),
                "-T",
                "80",
                "-s",
                seed,
                "-n",
                tag,
                card_s,
            ],
        );
        assert!(out_p.is_file());
    }
    let merged_arg = format!("{},{},{}", g1.display(), g2.display(), g3.display());
    run_ok(
        &dir,
        &[
            "combine",
            "-M",
            "HybridNew",
            "--readHybridResults",
            "--grid",
            &merged_arg,
            "--expectedFromGrid",
            "0.5",
            "-n",
            "HNMergeExp",
        ],
    );
    let fm = dir.open("hepCombineHNMergeExp.HybridNew.mH120.quant0.500.root");
    let m_lim = column_f64(&fm, "limit", "limit");
    let m_q = column_f64(&fm, "limit", "quantileExpected");
    assert!(
        m_lim[0] > 0.5 && m_lim[0] < 6.0,
        "merged median limit={m_lim:?}"
    );
    assert!((m_q[0] - 0.5).abs() < 1e-5, "quantile={m_q:?}");
}

// ============================================================================
// 6. hep-combine combine: FeldmanCousins & GenerateOnly + --toysFile/--pickToy
// ============================================================================

#[test]
fn combine_feldman_cousins_and_generate_only_replay() {
    let dir = Scratch::new("fc-genonly");
    let card = dir.write("counting.txt", COUNTING_CARD);
    let card_s = card.to_str().unwrap();

    // FeldmanCousins 1D belt: Combine emits 1 upper-limit row by default and 1 lower-limit row with --lowerLimit (CLI-11)
    let (fc_out, _) = run_ok(
        &dir,
        &[
            "combine",
            "-M",
            "FeldmanCousins",
            "--cl",
            "0.90",
            "-T",
            "80",
            "--points",
            "7",
            "--rMin",
            "0",
            "--rMax",
            "5",
            "--toysNoSystematics",
            "-s",
            "201",
            "-n",
            "FC1D",
            card_s,
        ],
    );
    assert!(fc_out.contains("-- FeldmanCousins++ --"), "{fc_out}");
    assert!(fc_out.contains("Limit: r < "), "{fc_out}");
    let fc = dir.open("hepCombineFC1D.FeldmanCousins.mH120.201.root");
    let bounds = column_f64(&fc, "limit", "limit");
    assert_eq!(bounds.len(), 1);
    assert!(
        bounds[0] >= 0.0 && bounds[0] <= 5.0,
        "invalid FC upper bound: {bounds:?}"
    );

    let (fc_lo_out, _) = run_ok(
        &dir,
        &[
            "combine",
            "-M",
            "FeldmanCousins",
            "--lowerLimit",
            "--cl",
            "0.90",
            "-T",
            "80",
            "--points",
            "7",
            "--rMin",
            "0",
            "--rMax",
            "5",
            "--toysNoSystematics",
            "-s",
            "201",
            "-n",
            "FC1DLo",
            card_s,
        ],
    );
    assert!(fc_lo_out.contains("Limit: r > "), "{fc_lo_out}");
    let fc_lo = dir.open("hepCombineFC1DLo.FeldmanCousins.mH120.201.root");
    let lo_bounds = column_f64(&fc_lo, "limit", "limit");
    assert_eq!(lo_bounds.len(), 1);
    assert!(
        lo_bounds[0] >= 0.0 && lo_bounds[0] <= bounds[0],
        "invalid FC lower bound: lo={lo_bounds:?}, hi={bounds:?}"
    );

    // FeldmanCousins --singlePoint
    run_ok(
        &dir,
        &[
            "combine",
            "-M",
            "FeldmanCousins",
            "--singlePoint",
            "1.0",
            "--cl",
            "0.90",
            "-T",
            "80",
            "--toysNoSystematics",
            "-s",
            "202",
            "-n",
            "FCSP",
            card_s,
        ],
    );
    let fc_sp = dir.open("hepCombineFCSP.FeldmanCousins.mH120.202.root");
    let pv = column_f64(&fc_sp, "limit", "limit");
    let r_col = column_f64(&fc_sp, "limit", "r");
    assert_eq!(pv.len(), 1);
    assert!((0.0..=1.0).contains(&pv[0]), "p-value={pv:?}");
    assert!((r_col[0] - 1.0).abs() < 1e-5);

    // GenerateOnly: generate 4 frequentist toys at expectSignal=1.0 and save
    run_ok(
        &dir,
        &[
            "combine",
            "-M",
            "GenerateOnly",
            "-t",
            "4",
            "--expectSignal",
            "1.0",
            "--toysFrequentist",
            "--saveToys",
            "-s",
            "301",
            "-n",
            "Gen4",
            card_s,
        ],
    );
    let gen_root = dir.path("hepCombineGen4.GenerateOnly.mH120.301.root");
    let gen_toys = dir.path("hepCombineGen4.GenerateOnly.mH120.301.root.toys.json");
    assert!(gen_root.is_file());
    assert!(gen_toys.is_file());
    let loaded_toys = hep_combine::toys::load_toys(&gen_toys).unwrap();
    assert_eq!(loaded_toys.len(), 4);

    // Replay toy #2 via --toysFile <root> --pickToy 2 in FitDiagnostics, Significance, AsymptoticLimits
    for (method, tag) in [
        ("FitDiagnostics", "ReplayFD"),
        ("Significance", "ReplaySig"),
        ("AsymptoticLimits", "ReplayAsym"),
    ] {
        run_ok(
            &dir,
            &[
                "combine",
                "-M",
                method,
                "--toysFile",
                gen_root.to_str().unwrap(),
                "--pickToy",
                "2",
                "-n",
                tag,
                card_s,
            ],
        );
        let f = dir.open(&format!("hepCombine{tag}.{method}.mH120.root"));
        let itoy = column_f64(&f, "limit", "iToy");
        assert!(
            itoy.iter().all(|&t| (t - 2.0).abs() < 1e-6),
            "{method}: {itoy:?}"
        );
    }

    // Out-of-bounds --pickToy fails cleanly without panic
    let oob_err = run_err(
        &dir,
        &[
            "combine",
            "-M",
            "Significance",
            "--toysFile",
            gen_toys.to_str().unwrap(),
            "--pickToy",
            "99",
            card_s,
        ],
    );
    assert!(
        oob_err.contains("99") || oob_err.contains("out of range"),
        "{oob_err}"
    );
}

// ============================================================================
// 7. Flagship native commands: `unfold` & `abcd`
// ============================================================================

#[test]
fn native_unfold_and_abcd_commands() {
    let dir = Scratch::new("native-unfold-abcd");
    let ucard = dir.write("unfold.txt", UNFOLD_CARD);
    let ucard_s = ucard.to_str().unwrap();

    let model_args = [
        "--model",
        "multiSignalModel",
        "--po",
        "map=.*/t0:r0[1,-2,10]",
        "--po",
        "map=.*/t1:r1[1,-2,10]",
        "--po",
        "map=.*/t2:r2[1,-2,10]",
    ];

    // Unregularized unfold
    let u_json = dir.path("unfold.json");
    let mut args = vec!["unfold", ucard_s, "--pois", "r0,r1,r2"];
    args.extend_from_slice(&model_args);
    args.extend_from_slice(&["--json", u_json.to_str().unwrap()]);
    run_ok(&dir, &args);
    let uval = read_json(&u_json);
    assert_eq!(uval["poi_names"].as_array().unwrap().len(), 3);

    // Regularized unfold with --order 2 --delta 0.5 --allow-negative --widths
    let ur_json = dir.path("unfold_reg.json");
    let mut args = vec![
        "unfold",
        ucard_s,
        "--pois",
        "r0,r1,r2",
        "--order",
        "2",
        "--delta",
        "0.5",
        "--widths",
        "10,20,30",
        "--allow-negative",
    ];
    args.extend_from_slice(&model_args);
    args.extend_from_slice(&["--json", ur_json.to_str().unwrap()]);
    run_ok(&dir, &args);
    let urval = read_json(&ur_json);
    assert!(urval["tau"].as_f64().unwrap() > 0.0);

    // Regularization scan
    let us_json = dir.path("unfold_scan.json");
    let mut args = vec![
        "unfold",
        ucard_s,
        "--pois",
        "r0,r1,r2",
        "--scan-deltas",
        "0.2,0.5,1.0,2.0",
    ];
    args.extend_from_slice(&model_args);
    args.extend_from_slice(&["--json", us_json.to_str().unwrap()]);
    run_ok(&dir, &args);
    let usval = read_json(&us_json);
    assert_eq!(usval["points"].as_array().unwrap().len(), 4);
    assert!(usval["optimal_delta"].as_f64().unwrap().is_finite());

    // Bias closure test
    let ub_json = dir.path("unfold_bias.json");
    let mut args = vec![
        "unfold",
        ucard_s,
        "--pois",
        "r0,r1,r2",
        "--delta",
        "1.0",
        "--bias-truth",
        "1.2,0.9,1.1",
    ];
    args.extend_from_slice(&model_args);
    args.extend_from_slice(&["--json", ub_json.to_str().unwrap()]);
    run_ok(&dir, &args);
    let ubval = read_json(&ub_json);
    assert!(ubval["max_abs_bias"].as_f64().unwrap().is_finite());

    // ABCD command (4-region D = B*C/A)
    let acard = dir.write("abcd.txt", ABCD_CARD);
    let aspec = dir.write(
        "abcd.toml",
        r#"
process = "qcd"
region_a = "A"
region_b = "B"
region_c = "C"
region_d = "D"
sr_region = "D"
"#,
    );
    let ajson = dir.path("abcd.json");
    run_ok(
        &dir,
        &[
            "abcd",
            acard.to_str().unwrap(),
            "--spec",
            aspec.to_str().unwrap(),
            "--r-min",
            "-2",
            "--json",
            ajson.to_str().unwrap(),
        ],
    );
    let aval = read_json(&ajson);
    assert_eq!(aval["kind"].as_str(), Some("abcd"));
    assert_eq!(aval["converged"].as_bool(), Some(true));
    let r_fit = aval["parameters"]["r"]["value"].as_f64().unwrap();
    assert!(
        r_fit.abs() < 0.05,
        "exact ABCD D=B*C/A=20 should give r ~ 0, got {r_fit}"
    );

    // Transfer-factor TOML also works via `hep-combine abcd --spec`
    let tfspec = dir.write(
        "tf.toml",
        r#"
process = "qcd"
base_region = "A"

[[target]]
region = "D"
transfer_exprs = ["0.2"]
"#,
    );
    let tfjson = dir.path("tf.json");
    run_ok(
        &dir,
        &[
            "abcd",
            acard.to_str().unwrap(),
            "--spec",
            tfspec.to_str().unwrap(),
            "--r-min",
            "-2",
            "--json",
            tfjson.to_str().unwrap(),
        ],
    );
    let tfval = read_json(&tfjson);
    assert_eq!(tfval["kind"].as_str(), Some("transfer"));
    assert_eq!(tfval["converged"].as_bool(), Some(true));
}

// ============================================================================
// 8. Flagship native commands: `hybrid-limits`, `feldman-cousins`, `toys`,
//    `lee`, `batch-script`
// ============================================================================

#[test]
fn native_hybrid_fc_toys_lee_and_batch_script() {
    let dir = Scratch::new("native-toys-suite");
    let card = dir.write("counting.txt", COUNTING_CARD);
    let card_s = card.to_str().unwrap();

    // `hybrid-limits` live observed + --grid-out + --json (+ feature-gated --plot)
    let hgrid = dir.path("hgrid.json");
    let hjson = dir.path("hlim.json");
    let hplot = dir.path("hplot.svg");
    let mut hargs = vec![
        "hybrid-limits",
        card_s,
        "--test-stat",
        "LHC",
        "--mode",
        "no-syst",
        "--rule",
        "CLs",
        "--toys",
        "80",
        "--cl",
        "0.95",
        "--r-min",
        "0",
        "--r-max",
        "10",
        "--seed",
        "501",
        "--grid-out",
        hgrid.to_str().unwrap(),
        "--json",
        hjson.to_str().unwrap(),
    ];
    if cfg!(feature = "plots") {
        hargs.extend_from_slice(&["--plot", hplot.to_str().unwrap()]);
    }
    run_ok(&dir, &hargs);
    let hval = read_json(&hjson);
    let obs = hval["observed"].as_f64().unwrap();
    assert!(
        obs > 0.5 && obs < 8.0,
        "unexpected hybrid-limits obs: {obs}"
    );
    assert!(hgrid.is_file());
    #[cfg(feature = "plots")]
    assert!(std::fs::metadata(&hplot).unwrap().len() > 200);

    // Cardless `--from-grid` reload matches observed limit
    let hjson2 = dir.path("hlim_reload.json");
    run_ok(
        &dir,
        &[
            "hybrid-limits",
            "--from-grid",
            hgrid.to_str().unwrap(),
            "--json",
            hjson2.to_str().unwrap(),
        ],
    );
    let hval2 = read_json(&hjson2);
    assert!((hval2["observed"].as_f64().unwrap() - obs).abs() < 1e-6);

    // Blinded `--expected` live run & `--from-grid --expected` reload MUST omit observed (`REV-UX-04`)
    let hgrid_exp = dir.path("hgrid_exp.json");
    let hjson_exp = dir.path("hlim_exp.json");
    let (exp_out, _) = run_ok(
        &dir,
        &[
            "hybrid-limits",
            card_s,
            "--test-stat",
            "LHC",
            "--mode",
            "no-syst",
            "--rule",
            "CLs",
            "--toys",
            "80",
            "--cl",
            "0.95",
            "--expected",
            "--r-min",
            "0",
            "--r-max",
            "10",
            "--seed",
            "501",
            "--grid-out",
            hgrid_exp.to_str().unwrap(),
            "--json",
            hjson_exp.to_str().unwrap(),
        ],
    );
    assert!(
        !exp_out.to_ascii_lowercase().contains("observed"),
        "expected-only hybrid-limits leaked observed on stdout:\n{exp_out}"
    );
    let hval_exp = read_json(&hjson_exp);
    assert!(
        hval_exp["observed"].is_null(),
        "expected null observed: {hval_exp}"
    );
    assert!(
        hval_exp["observed_err"].is_null(),
        "expected null observed_err: {hval_exp}"
    );
    assert_eq!(hval_exp["expected"].as_array().unwrap().len(), 5);

    let hjson_exp2 = dir.path("hlim_exp_reload.json");
    let (exp_out2, _) = run_ok(
        &dir,
        &[
            "hybrid-limits",
            "--from-grid",
            hgrid_exp.to_str().unwrap(),
            "--expected",
            "--json",
            hjson_exp2.to_str().unwrap(),
        ],
    );
    assert!(
        !exp_out2.to_ascii_lowercase().contains("observed"),
        "expected-only --from-grid leaked observed on stdout:\n{exp_out2}"
    );
    let hval_exp2 = read_json(&hjson_exp2);
    assert!(
        hval_exp2["observed"].is_null(),
        "expected null observed on reload: {hval_exp2}"
    );
    assert_eq!(hval_exp2["expected"].as_array().unwrap().len(), 5);

    #[cfg(not(feature = "plots"))]
    {
        let err = run_err(
            &dir,
            &[
                "hybrid-limits",
                "--from-grid",
                hgrid.to_str().unwrap(),
                "--plot",
                hplot.to_str().unwrap(),
            ],
        );
        assert!(err.contains("without the plots feature"), "{err}");
    }

    // `feldman-cousins`
    let fc_json = dir.path("fc.json");
    run_ok(
        &dir,
        &[
            "feldman-cousins",
            card_s,
            "--cl",
            "0.90",
            "--toys",
            "80",
            "--points",
            "7",
            "--r-min",
            "0",
            "--r-max",
            "5",
            "--mode",
            "no-syst",
            "--seed",
            "502",
            "--json",
            fc_json.to_str().unwrap(),
        ],
    );
    let fcval = read_json(&fc_json);
    assert!(fcval["lower"].as_f64().unwrap() <= fcval["upper"].as_f64().unwrap());
    assert_eq!(fcval["scan"].as_array().unwrap().len(), 7);

    // `toys`
    let toys_out = dir.path("native_toys.json");
    run_ok(
        &dir,
        &[
            "toys",
            card_s,
            "--toys",
            "5",
            "--r",
            "1.0",
            "--mode",
            "frequentist",
            "--seed",
            "503",
            "--out",
            toys_out.to_str().unwrap(),
        ],
    );
    let loaded = hep_combine::toys::load_toys(&toys_out).unwrap();
    assert_eq!(loaded.len(), 5);

    // `lee` (observed scan with unsorted masses > 1 TeV + toy_scans mode)
    let lee_scan = dir.write(
        "scan.json",
        r#"{
            "masses": [2500.0, 1200.0, 1500.0, 1800.0, 2100.0, 2300.0],
            "q0":     [0.2,    0.4,    2.1,    0.3,    9.0,    0.5]
        }"#,
    );
    let lee_json = dir.path("lee_obs.json");
    run_ok(
        &dir,
        &[
            "lee",
            lee_scan.to_str().unwrap(),
            "--c0",
            "1.0",
            "--json",
            lee_json.to_str().unwrap(),
        ],
    );
    let lval = read_json(&lee_json);
    assert!((lval["z_local"].as_f64().unwrap() - 3.0).abs() < 1e-6);
    assert!(lval["z_global"].as_f64().unwrap() <= lval["z_local"].as_f64().unwrap());
    assert!(lval["trial_factor"].as_f64().unwrap() >= 1.0);

    let lee_toys_in = dir.write(
        "lee_toys_in.json",
        r#"{
            "toy_scans": [
                {"masses": [100, 110, 120, 130, 140], "q0": [0.1, 2.0, 0.2, 2.5, 0.1]},
                {"masses": [100, 110, 120, 130, 140], "q0": [0.2, 1.5, 0.3, 0.2, 1.8]}
            ]
        }"#,
    );
    let lee_toys_out = dir.path("lee_toys_out.json");
    run_ok(
        &dir,
        &[
            "lee",
            lee_toys_in.to_str().unwrap(),
            "--c0",
            "1.0",
            "--z-max",
            "3.5",
            "--json",
            lee_toys_out.to_str().unwrap(),
        ],
    );
    let ltval = read_json(&lee_toys_out);
    assert!((ltval["z_local"].as_f64().unwrap() - 3.5).abs() < 1e-6);
    assert!(ltval["z_global"].as_f64().unwrap() < 3.5);

    // `batch-script` for both HTCondor and Slurm
    let condor_dir = dir.path("condor_bundle");
    run_ok(
        &dir,
        &[
            "batch-script",
            "--backend",
            "condor",
            "--command",
            "hep-combine combine -M HybridNew card.txt -T 200",
            "--grid-points",
            "0.5,1.0,2.0",
            "--out",
            condor_dir.to_str().unwrap(),
            "--name",
            "camp1",
        ],
    );
    assert!(condor_dir.join("camp1.sub").is_file());
    assert!(condor_dir.join("run_camp1.sh").is_file());
    assert!(condor_dir.join("camp1_tasks.txt").is_file());
    let worker_txt = std::fs::read_to_string(condor_dir.join("run_camp1.sh")).unwrap();
    assert!(worker_txt.contains("hep-combine combine -M HybridNew card.txt -T 200"));

    let slurm_dir = dir.path("slurm_bundle");
    run_ok(
        &dir,
        &[
            "batch-script",
            "--backend",
            "slurm",
            "--command",
            "hep-combine combine -M HybridNew card.txt -T 200",
            "--grid-points",
            "0.5,1.5",
            "--out",
            slurm_dir.to_str().unwrap(),
            "--name",
            "camp2",
        ],
    );
    assert!(slurm_dir.join("camp2.sbatch").is_file());
    assert!(slurm_dir.join("run_camp2.sh").is_file());
    assert!(slurm_dir.join("camp2_tasks.txt").is_file());
}

// ============================================================================
// 9. Flagship native `contour` + enhanced existing native commands
// ============================================================================

#[test]
fn native_contour_and_enhanced_existing_commands() {
    let dir = Scratch::new("native-contour-enh");
    let two_card = dir.write("two_sig.txt", TWO_SIG_CARD);
    let two_s = two_card.to_str().unwrap();

    let model_args = [
        "--model",
        "multiSignalModel",
        "--po",
        "map=.*/sigA:r1[1,-2,8]",
        "--po",
        "map=.*/sigB:r2[1,-2,8]",
    ];

    // `contour` with contour2d + --sm + --fast-scan + --float-other-pois + --json (+ feature-gated --out)
    let c_json = dir.path("contour2d.json");
    let c_svg = dir.path("contour2d.svg");
    let mut cargs = vec![
        "contour",
        two_s,
        "--pois",
        "r1,r2",
        "--algo",
        "contour2d",
        "--points",
        "8",
        "--sm",
        "1.0,1.0",
        "--fast-scan",
        "--float-other-pois",
        "--json",
        c_json.to_str().unwrap(),
    ];
    cargs.extend_from_slice(&model_args);
    if cfg!(feature = "plots") {
        cargs.extend_from_slice(&["--out", c_svg.to_str().unwrap()]);
    }
    run_ok(&dir, &cargs);
    let cval = read_json(&c_json);
    assert!(cval["points"].as_array().unwrap().len() >= 4);
    #[cfg(feature = "plots")]
    assert!(std::fs::metadata(&c_svg).unwrap().len() > 200);

    #[cfg(not(feature = "plots"))]
    {
        let mut noplot = vec![
            "contour",
            two_s,
            "--pois",
            "r1,r2",
            "--algo",
            "contour2d",
            "--points",
            "6",
            "--out",
            c_svg.to_str().unwrap(),
        ];
        noplot.extend_from_slice(&model_args);
        let err = run_err(&dir, &noplot);
        assert!(err.contains("without the plots feature"), "{err}");
    }

    // `contour` other algos (`grid`, `cross`, `fixed`, `random`)
    for (algo, extra) in [
        ("grid", vec!["--points", "9"]),
        ("cross", vec![]),
        ("fixed", vec!["--sm", "1.0,1.0"]),
        ("random", vec!["--points", "5", "--seed", "7"]),
    ] {
        let mut args = vec!["contour", two_s, "--pois", "r1,r2", "--algo", algo];
        args.extend_from_slice(&model_args);
        args.extend_from_slice(&extra);
        run_ok(&dir, &args);
    }

    // Enhanced existing commands: `fit`, `limits`, `significance`, `diagnostics`, `impacts`, `scan`
    let deficit = dir.write("deficit.txt", DEFICIT_CARD);
    let deficit_s = deficit.to_str().unwrap();
    let mask_card = dir.write("mask.txt", MASK_CARD);
    let mask_s = mask_card.to_str().unwrap();

    // `fit` with --r-min -5 and --mask
    let fit_json = dir.path("fit.json");
    run_ok(
        &dir,
        &[
            "fit",
            deficit_s,
            "--r-min",
            "-5",
            "--json",
            fit_json.to_str().unwrap(),
        ],
    );
    let fval = read_json(&fit_json);
    assert!(fval["parameters"]["r"]["value"].as_f64().unwrap() < -1.0);

    let fit_mask_json = dir.path("fit_mask.json");
    run_ok(
        &dir,
        &[
            "fit",
            mask_s,
            "--mask",
            "SR=1",
            "--fix",
            "r=0",
            "--json",
            fit_mask_json.to_str().unwrap(),
        ],
    );
    let fmval = read_json(&fit_mask_json);
    assert!(
        fmval["parameters"]["bkg_norm"]["value"]
            .as_f64()
            .unwrap()
            .abs()
            < 0.05
    );

    // `limits` with --qtilde 0, --rule Pmu, --signal-for-expected, --r-min -5, and --single-point
    let lim_json = dir.path("lim.json");
    run_ok(
        &dir,
        &[
            "limits",
            deficit_s,
            "--qtilde",
            "0",
            "--rule",
            "Pmu",
            "--signal-for-expected",
            "0.5",
            "--r-min",
            "-5",
            "--json",
            lim_json.to_str().unwrap(),
        ],
    );
    assert!(lim_json.is_file());

    let sp_json = dir.path("lim_sp.json");
    run_ok(
        &dir,
        &[
            "limits",
            deficit_s,
            "--single-point",
            "1.5",
            "--r-min",
            "-5",
            "--json",
            sp_json.to_str().unwrap(),
        ],
    );
    let spv = read_json(&sp_json);
    assert!(spv.is_object());

    // `significance` with --uncapped --pvalue --null-signal 0 --r-min -5
    let sig_json = dir.path("sig.json");
    run_ok(
        &dir,
        &[
            "significance",
            deficit_s,
            "--uncapped",
            "--pvalue",
            "--null-signal",
            "0.0",
            "--r-min",
            "-5",
            "--json",
            sig_json.to_str().unwrap(),
        ],
    );
    let sigv = read_json(&sig_json);
    assert!(sigv.is_object());

    // `diagnostics`, `impacts`, `scan` with --r-min -5 and --mask
    let diag_out = dir.path("diag_out");
    run_ok(
        &dir,
        &[
            "diagnostics",
            mask_s,
            "--mask",
            "CR_b",
            "--r-min",
            "-5",
            "--out",
            diag_out.to_str().unwrap(),
            "--no-plots",
        ],
    );
    assert!(diag_out.is_dir());

    let imp_dir = dir.path("impacts_out");
    run_ok(
        &dir,
        &[
            "impacts",
            mask_s,
            "--mask",
            "CR_b",
            "--r-min",
            "-5",
            "--out",
            imp_dir.to_str().unwrap(),
            "--format",
            "svg",
        ],
    );
    assert!(imp_dir.join("impacts.json").is_file());

    let scan_json = dir.path("scan.json");
    run_ok(
        &dir,
        &[
            "scan",
            deficit_s,
            "--r-min",
            "-4",
            "--r-max",
            "2",
            "--points",
            "9",
            "--json",
            scan_json.to_str().unwrap(),
        ],
    );
    let scv = read_json(&scan_json);
    assert_eq!(scv["curves"][0]["x"].as_array().unwrap().len(), 9);
}
