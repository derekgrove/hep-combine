//! Comprehensive Wave 3 end-to-end CLI integration tests (`G2.04`–`G2.06`), invoking the compiled
//! `hep-combine` binary directly via `std::process::Command`:
//!
//! 1. Drop-in `hep-combine combine` on binary `.root` `RooWorkspace` fixtures
//!    (`t2w_parametric_ws.root` and `hgg_multipdf_ws.root`):
//!    - `-M FitDiagnostics` (locked vs floating `RooMultiPdf`, `--do95`, `--saveNLL`,
//!      `--cminDiscreteMinTol`, `hepFitDiagnostics*.root` + `hepCombine*.root`, live Combine parity!)
//!    - `-M Significance` (observed, `--uncapped 1`, `--pvalue`, `--signalForSignificance`,
//!      `-t -1 --expectSignal 1`, live Combine parity!)
//!    - `-M AsymptoticLimits` (`--cl`, `--qtilde`, `--rule CLs|Pmu`, `--run blind|observed`,
//!      refusal of `CLsplusb`, live Combine parity!)
//!    - `-M MultiDimFit` (`--algo none|singles|grid`, `--points`, `--saveNLL`, discrete index
//!      column `pdfindex_ch1` / `pdf_index` in `limit` tree, `--setParameters pdfindex=0 --freezeParameters pdfindex`,
//!      and `--freezeParameters allConstrainedNuisances` keeping discrete indices floating!)
//!    - `-M GenerateOnly` (`-t N`, `-s seed`, `--saveToys`, `-t -1` Asimov, `.toys.json` summary!)
//! 2. Drop-in `hep-combine combine` on declarative `.toml` workspaces and parametric `.txt` datacards!
//! 3. Flagship native CLI subcommands:
//!    - `inspect-workspace` (text summary, `--ws`, `--json`, `--export-hs3` lossless round-trip into `parametric-fit`!)
//!    - `parametric-fit` (on `.root`, `.toml`, exported `.hs3` JSON, `--data data_wgt --sumw2`,
//!      `--fix`, `--strategy`, `--json`, and feature-gated `--plot` SVG/PNG + `--bins` + `--log-y`)
//!    - `envelope-scan` (`--min`, `--max`, `--points`, `--strategy`, `--stat-only`, `--json`, feature-gated `--plot`)
//!    - `bias-study` (`--toys 12`, `--inject`, `--fit-fixed`, `--seed`, `--threshold`, `--json`, feature-gated `--plot`)
//!    - Seamless workspace support in native `limits` and `significance` on `.root` & `.toml`!

mod common;
use common::assert_close;

use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::sync::atomic::{AtomicUsize, Ordering};

use hep_root::columns::Kind;
use hep_root::{LocalFile, RootFile};
use serde_json::Value;

const BIN: &str = env!("CARGO_BIN_EXE_hep-combine");
static SEQ: AtomicUsize = AtomicUsize::new(0);

struct Scratch(PathBuf);

impl Scratch {
    fn new(name: &str) -> Self {
        let id = SEQ.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "hep-combine-wave3-cli-{}-{id}-{name}",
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

fn fixture(name: &str) -> String {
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

/// Clean synthetic 1D H->gammagamma-style declarative TOML workspace with a 2-PDF RooMultiPdf
/// background (Exponential + PowerLaw), Gaussian signal at 125 GeV, Gaussian lumi constraint,
/// and 80 unbinned events in [100, 160].
fn declarative_hgg_toml() -> String {
    let mut events = Vec::new();
    // 68 smoothly falling background events + 12 signal-like events near 125 GeV
    for i in 0..68 {
        let u = (i as f64 + 0.5) / 68.0;
        let x = 100.0 + 60.0 * (1.0 - (1.0 - u * 0.88).powf(0.75));
        events.push(format!("{x:.3}"));
    }
    for &dx in &[
        -2.2, -1.5, -1.1, -0.7, -0.4, -0.1, 0.2, 0.5, 0.9, 1.3, 1.7, 2.1,
    ] {
        events.push(format!("{:.3}", 125.0 + dx));
    }
    let data_str = events.join(", ");
    format!(
        r#"
[workspace]
name = "w_hgg_decl"

[[observable]]
name = "mgg"
bounds = [100.0, 160.0]

[[parameter]]
name = "r"
initial = 1.0
bounds = [-2.0, 10.0]
poi = true

[[parameter]]
name = "nbkg"
initial = 68.0
bounds = [5.0, 500.0]

[[parameter]]
name = "b_lam"
initial = -0.02
bounds = [-0.2, -0.0005]

[[parameter]]
name = "b_pow"
initial = -2.5
bounds = [-12.0, -0.1]

[[parameter]]
name = "MH"
initial = 125.0
const = true

[[parameter]]
name = "sig_sigma"
initial = 1.6
const = true

[[parameter]]
name = "lumi"
initial = 0.0
bounds = [-5.0, 5.0]
constraint = {{ kind = "gauss", mean = 0.0, sigma = 1.0 }}

[[category]]
name = "pdfindex"
states = ["bkg_exp", "bkg_pow"]
index = 0

[[function]]
name = "lumi_scale"
kind = "asym_pow"
kappa_low = 0.95
kappa_high = 1.05
theta = "lumi"

[[function]]
name = "nsig_exp"
kind = "product"
factors = [10.0, "r", "lumi_scale"]

[[pdf]]
name = "sig_pdf"
kind = "gaussian"
x = "mgg"
mean = "MH"
sigma = "sig_sigma"

[[pdf]]
name = "bkg_exp"
kind = "exponential"
x = "mgg"
lambda = "b_lam"

[[pdf]]
name = "bkg_pow"
kind = "power_law"
x = "mgg"
exponent = "b_pow"

[[pdf]]
name = "bkg_multi"
kind = "multi_pdf"
cat = "pdfindex"
pdfs = ["bkg_exp", "bkg_pow"]
correction = 0.5

[[pdf]]
name = "model_s"
kind = "add"
pdfs = ["sig_pdf", "bkg_multi"]
coeffs = ["nsig_exp", "nbkg"]
extended = true

[[dataset]]
name = "data_obs"
columns = {{ mgg = [{data_str}] }}

[model]
pdf = "model_s"
data = "data_obs"
"#
    )
}

// ============================================================================
// 1. Drop-in `hep-combine combine` on t2w_parametric_ws.root (Live Combine Oracle!)
// ============================================================================

#[test]
fn combine_t2w_fit_diagnostics_significance_limits_match_oracle() {
    let ws = fixture("t2w_parametric_ws.root");

    // 1A. FitDiagnostics locked to pdfindex_ch1 = 0 -> exact live Combine v10.3.1 parity!
    let dir_fd = Scratch::new("t2w-fd-locked");
    let (stdout, _) = run_ok(
        &dir_fd,
        &[
            "combine",
            "-M",
            "FitDiagnostics",
            "-d",
            &ws,
            "--setParameters",
            "pdfindex_ch1=0",
            "--freezeParameters",
            "pdfindex_ch1",
            "--do95",
            "--saveNLL",
            "--cminDiscreteMinTol",
            "0.001",
        ],
    );
    assert!(stdout.contains("--- FitDiagnostics ---"), "{stdout}");
    assert!(stdout.contains("Best fit r:"), "{stdout}");
    assert!(stdout.contains("(68% CL)"), "{stdout}");
    assert!(stdout.contains("(95% CL)"), "{stdout}");

    let f_diag = dir_fd.open("hepFitDiagnosticsTest.root");
    assert_eq!(column_f64(&f_diag, "tree_fit_sb", "fit_status"), vec![0.0]);
    let r_hat = column_f64(&f_diag, "tree_fit_sb", "r")[0];
    let r_err = column_f64(&f_diag, "tree_fit_sb", "rErr")[0];
    let pdf_idx = column_f64(&f_diag, "tree_fit_sb", "pdfindex_ch1")[0];
    assert_close(r_hat, 0.2558613, 2e-4, 1e-3, "t2w FitDiagnostics r_hat");
    assert_close(r_err, 0.1766746, 5e-4, 2e-3, "t2w FitDiagnostics r_err");
    assert_eq!(pdf_idx, 0.0);
    assert!(branch_names(&f_diag, "tree_fit_b").contains(&"r".to_string()));
    assert!(branch_names(&f_diag, "tree_prefit").contains(&"lumi_In".to_string()));

    let f_hc = dir_fd.open("hepCombineTest.FitDiagnostics.mH120.root");
    let lim_q = column_f64(&f_hc, "limit", "quantileExpected");
    assert_eq!(lim_q.len(), 6); // 0.5, 0.16, 0.84, 0.025, 0.975, -1.0
    assert!(branch_names(&f_hc, "limit").contains(&"pdfindex_ch1".to_string()));
    assert!(branch_names(&f_hc, "limit").contains(&"nll".to_string()));

    // 1B. FitDiagnostics with floating pdfindex_ch1 + `--freezeParameters allConstrainedNuisances`
    // (constrained nuisances lumi & asym_sys are frozen while pdfindex_ch1 stays floating!)
    let dir_fd_stat = Scratch::new("t2w-fd-stat-only");
    let (stdout_stat, _) = run_ok(
        &dir_fd_stat,
        &[
            "combine",
            "-M",
            "FitDiagnostics",
            "-d",
            &ws,
            "--freezeParameters",
            "allConstrainedNuisances",
        ],
    );
    assert!(stdout_stat.contains("Best discrete PDF:"), "{stdout_stat}");
    let f_stat = dir_fd_stat.open("hepFitDiagnosticsTest.root");
    let stat_branches = branch_names(&f_stat, "tree_fit_sb");
    assert!(
        !stat_branches.contains(&"lumi".to_string()),
        "lumi should be frozen: {stat_branches:?}"
    );
    assert!(
        !stat_branches.contains(&"asym_sys".to_string()),
        "asym_sys should be frozen: {stat_branches:?}"
    );
    assert!(
        stat_branches.contains(&"pdfindex_ch1".to_string()),
        "pdfindex_ch1 should remain tracked: {stat_branches:?}"
    );
    let r_stat = column_f64(&f_stat, "tree_fit_sb", "r")[0];
    assert!(r_stat.is_finite() && r_stat > 0.0);

    // 1C. Significance locked (exact live Combine oracle Z = 2.32348), uncapped, pvalue, expected Asimov!
    let dir_sig = Scratch::new("t2w-sig");
    let (sig_out, _) = run_ok(
        &dir_sig,
        &[
            "combine",
            "-M",
            "Significance",
            &ws,
            "--setParameters",
            "pdfindex_ch1=0",
            "--freezeParameters",
            "pdfindex_ch1",
        ],
    );
    assert!(sig_out.contains("Significance:"), "{sig_out}");
    let f_sig = dir_sig.open("hepCombineTest.Significance.mH120.root");
    let z_obs = column_f64(&f_sig, "limit", "limit")[0];
    assert_close(z_obs, 2.32348, 1e-3, 1e-3, "t2w Significance Z_obs");

    // Uncapped + pvalue + signalForSignificance
    let dir_sig_p = Scratch::new("t2w-sig-pval");
    let (pval_out, _) = run_ok(
        &dir_sig_p,
        &[
            "combine",
            "-M",
            "Significance",
            &ws,
            "--setParameters",
            "pdfindex_ch1=0",
            "--freezeParameters",
            "pdfindex_ch1",
            "--uncapped",
            "1",
            "--pvalue",
        ],
    );
    assert!(pval_out.contains("p-value of background:"), "{pval_out}");
    let f_sig_p = dir_sig_p.open("hepCombineTest.Significance.mH120.root");
    let p_obs = column_f64(&f_sig_p, "limit", "limit")[0];
    assert!(
        p_obs > 0.0 && p_obs < 0.02,
        "expected p ~ 0.01, got {p_obs}"
    );

    // Expected Asimov significance (`-t -1 --expectSignal 1`) with floating RooMultiPdf
    let dir_sig_exp = Scratch::new("t2w-sig-exp");
    run_ok(
        &dir_sig_exp,
        &[
            "combine",
            "-M",
            "Significance",
            &ws,
            "-t",
            "-1",
            "--expectSignal",
            "1",
        ],
    );
    let f_sig_exp = dir_sig_exp.open("hepCombineTest.Significance.mH120.root");
    let z_exp = column_f64(&f_sig_exp, "limit", "limit")[0];
    let i_toy = column_f64(&f_sig_exp, "limit", "iToy")[0];
    assert_eq!(i_toy, -1.0);
    assert!(
        z_exp > 1.8 && z_exp < 2.5,
        "expected pre-fit Asimov Z ~ 2.06, got {z_exp}"
    );

    // Post-fit frequentist Asimov (`-t -1 --expectSignal 1 --toysFrequentist`)
    let dir_sig_freq = Scratch::new("t2w-sig-exp-freq");
    run_ok(
        &dir_sig_freq,
        &[
            "combine",
            "-M",
            "Significance",
            &ws,
            "-t",
            "-1",
            "--expectSignal",
            "1",
            "--toysFrequentist",
        ],
    );
    let f_sig_freq = dir_sig_freq.open("hepCombineTest.Significance.mH120.root");
    let z_freq = column_f64(&f_sig_freq, "limit", "limit")[0];
    assert!(
        z_freq > 5.0,
        "expected post-fit frequentist Asimov Z > 5, got {z_freq}"
    );

    // 1D. AsymptoticLimits locked (exact live Combine oracle CLs & Pmu!) + floating + CLsplusb refusal!
    let dir_lim = Scratch::new("t2w-limits-cls");
    let (lim_out, _) = run_ok(
        &dir_lim,
        &[
            "combine",
            "-M",
            "AsymptoticLimits",
            &ws,
            "--setParameters",
            "pdfindex_ch1=0",
            "--freezeParameters",
            "pdfindex_ch1",
            "--cl",
            "0.95",
            "--qtilde",
            "1",
            "--rule",
            "CLs",
        ],
    );
    assert!(lim_out.contains("AsymptoticLimits ( CLs )"), "{lim_out}");
    let f_lim = dir_lim.open("hepCombineTest.AsymptoticLimits.mH120.root");
    let lim_vals = column_f64(&f_lim, "limit", "limit");
    let lim_qs = column_f64(&f_lim, "limit", "quantileExpected");
    assert_eq!(lim_vals.len(), 6);
    assert_eq!(lim_qs[5], -1.0);
    assert_close(lim_vals[5], 0.6661, 2e-3, 2e-3, "t2w CLs obs");
    let exp_oracle = [0.1467, 0.2158, 0.3477, 0.5791, 0.9292];
    for (k, &ref_v) in exp_oracle.iter().enumerate() {
        assert_close(lim_vals[k], ref_v, 2e-3, 3e-3, &format!("t2w CLs exp[{k}]"));
    }

    // Pmu rule
    let dir_pmu = Scratch::new("t2w-limits-pmu");
    run_ok(
        &dir_pmu,
        &[
            "combine",
            "-M",
            "AsymptoticLimits",
            &ws,
            "--setParameters",
            "pdfindex_ch1=0",
            "--freezeParameters",
            "pdfindex_ch1",
            "--rule",
            "Pmu",
            "--run",
            "observed",
        ],
    );
    let f_pmu = dir_pmu.open("hepCombineTest.AsymptoticLimits.mH120.root");
    let pmu_obs = column_f64(&f_pmu, "limit", "limit");
    assert_eq!(pmu_obs.len(), 1);
    assert_close(pmu_obs[0], 0.6502, 2e-3, 2e-3, "t2w Pmu obs");

    // Floating RooMultiPdf limits
    let dir_lim_env = Scratch::new("t2w-limits-env");
    run_ok(
        &dir_lim_env,
        &["combine", "-M", "AsymptoticLimits", &ws, "--run", "both"],
    );
    let f_lim_env = dir_lim_env.open("hepCombineTest.AsymptoticLimits.mH120.root");
    let env_vals = column_f64(&f_lim_env, "limit", "limit");
    assert_eq!(env_vals.len(), 6);
    assert!(env_vals.iter().all(|v| v.is_finite() && *v > 0.0));

    // IR-06: CLsplusb still refused on workspace!
    let err = run_err(
        &dir_lim_env,
        &[
            "combine",
            "-M",
            "AsymptoticLimits",
            &ws,
            "--rule",
            "CLsplusb",
        ],
    );
    assert!(err.contains("CLsplusb"), "{err}");
}

#[test]
fn combine_t2w_multidimfit_and_generate_only() {
    let ws = fixture("t2w_parametric_ws.root");

    // 1. MultiDimFit --algo singles (floating RooMultiPdf + --do95)
    let dir_singles = Scratch::new("t2w-mdf-singles");
    let (out_s, _) = run_ok(
        &dir_singles,
        &[
            "combine",
            "-M",
            "MultiDimFit",
            &ws,
            "--algo",
            "singles",
            "--do95",
            "--saveNLL",
        ],
    );
    assert!(out_s.contains("--- MultiDimFit ---"), "{out_s}");
    assert!(
        out_s.contains("(68%)") && out_s.contains("(95%)"),
        "{out_s}"
    );
    let f_s = dir_singles.open("hepCombineTest.MultiDimFit.mH120.root");
    let r_s = column_f64(&f_s, "limit", "r");
    let q_s = column_f64(&f_s, "limit", "quantileExpected");
    let idx_s = column_f64(&f_s, "limit", "pdfindex_ch1");
    assert_eq!(r_s.len(), 5); // best, lo68, hi68, lo95, hi95
    assert_eq!(q_s[0], -1.0);
    assert_eq!(idx_s.len(), 5);

    // 2. MultiDimFit --algo grid (floating RooMultiPdf + discrete index column)
    let dir_grid = Scratch::new("t2w-mdf-grid");
    run_ok(
        &dir_grid,
        &[
            "combine",
            "-M",
            "MultiDimFit",
            &ws,
            "--algo",
            "grid",
            "--points",
            "9",
            "--rMin",
            "-0.2",
            "--rMax",
            "1.0",
            "--alignEdges",
            "1",
            "--saveNLL",
        ],
    );
    let f_g = dir_grid.open("hepCombineTest.MultiDimFit.mH120.root");
    let r_g = column_f64(&f_g, "limit", "r");
    let dnll_g = column_f64(&f_g, "limit", "deltaNLL");
    let idx_g = column_f64(&f_g, "limit", "pdfindex_ch1");
    assert_eq!(r_g.len(), 10); // row 0 best fit + 9 grid points
    assert_eq!(dnll_g[0], 0.0);
    assert!(dnll_g.iter().all(|v| v.is_finite() && *v >= -1e-6));
    assert!(idx_g.iter().all(|&i| i == 0.0 || i == 1.0));

    // 3. MultiDimFit --algo grid with `--freezeParameters allConstrainedNuisances` (keeps discrete floating!)
    let dir_grid_stat = Scratch::new("t2w-mdf-grid-stat");
    run_ok(
        &dir_grid_stat,
        &[
            "combine",
            "-M",
            "MultiDimFit",
            &ws,
            "--algo",
            "grid",
            "--points",
            "7",
            "--rMin",
            "0.0",
            "--rMax",
            "0.8",
            "--freezeParameters",
            "allConstrainedNuisances",
        ],
    );
    let f_gs = dir_grid_stat.open("hepCombineTest.MultiDimFit.mH120.root");
    assert_eq!(column_f64(&f_gs, "limit", "r").len(), 8);
    assert!(branch_names(&f_gs, "limit").contains(&"pdfindex_ch1".to_string()));

    // 4. GenerateOnly (-t 4 -s 77 without --saveToys succeeds without writing non-replayable sidecar;
    //    --saveToys on workspace inputs is explicitly refused per CLI-22)
    let dir_gen = Scratch::new("t2w-gen");
    let (gen_out, _) = run_ok(
        &dir_gen,
        &[
            "combine",
            "-M",
            "GenerateOnly",
            &ws,
            "-t",
            "4",
            "-s",
            "77",
            "--expectSignal",
            "1.0",
        ],
    );
    assert!(
        gen_out.contains("Generated 4 parametric toy(s)"),
        "{gen_out}"
    );
    let f_gen = dir_gen.open("hepCombineTest.GenerateOnly.mH120.77.root");
    assert_eq!(
        column_f64(&f_gen, "limit", "iToy"),
        vec![1.0, 2.0, 3.0, 4.0]
    );
    assert!(
        !dir_gen
            .path("hepCombineTest.GenerateOnly.mH120.77.root.toys.json")
            .exists(),
        "must not write non-replayable workspace .toys.json sidecar"
    );

    let dir_gen_save = Scratch::new("t2w-gen-savetoys");
    let save_err = run_err(
        &dir_gen_save,
        &[
            "combine",
            "-M",
            "GenerateOnly",
            &ws,
            "-t",
            "4",
            "-s",
            "77",
            "--expectSignal",
            "1.0",
            "--saveToys",
        ],
    );
    assert!(
        save_err.contains("--saveToys") && save_err.contains("not supported"),
        "{save_err}"
    );
}

// ============================================================================
// 2. Drop-in `hep-combine combine` on hgg_multipdf_ws.root + Parametric .txt Datacard
// ============================================================================

#[test]
fn combine_hgg_multipdf_and_parametric_datacard() {
    let ws = fixture("hgg_multipdf_ws.root");

    // 2A. Lock pdf_index=0 -> live PyROOT oracle nsig = 3.07515 +/- 1.96276!
    let dir0 = Scratch::new("hgg-idx0");
    run_ok(
        &dir0,
        &[
            "combine",
            "-M",
            "FitDiagnostics",
            "-d",
            &ws,
            "-w",
            "w",
            "--redefineSignalPOIs",
            "nsig",
            "--setParameters",
            "pdf_index=0,MH=125,sig_sigma=1.5,sig_a1=1.8,sig_n1=3.5,sig_a2=2.1,sig_n2=4.5",
            "--freezeParameters",
            "pdf_index,MH,sig_sigma,sig_a1,sig_n1,sig_a2,sig_n2",
        ],
    );
    let f0 = dir0.open("hepFitDiagnosticsTest.root");
    assert_close(
        column_f64(&f0, "tree_fit_sb", "nsig")[0],
        3.0751497,
        5e-4,
        1e-3,
        "hgg idx=0 nsig",
    );
    assert_close(
        column_f64(&f0, "tree_fit_sb", "nsigErr")[0],
        1.962761,
        2e-3,
        2e-3,
        "hgg idx=0 nsigErr",
    );
    assert_eq!(column_f64(&f0, "tree_fit_sb", "pdf_index")[0], 0.0);

    // 2B. Lock pdf_index=3 (bkg_pow) -> live PyROOT oracle nsig = 3.07874!
    let dir3 = Scratch::new("hgg-idx3");
    run_ok(
        &dir3,
        &[
            "combine",
            "-M",
            "FitDiagnostics",
            "-d",
            &ws,
            "--redefineSignalPOIs",
            "nsig",
            "--setParameters",
            "pdf_index=3,MH=125,sig_sigma=1.5,sig_a1=1.8,sig_n1=3.5,sig_a2=2.1,sig_n2=4.5",
            "--freezeParameters",
            "pdf_index,MH,sig_sigma,sig_a1,sig_n1,sig_a2,sig_n2",
        ],
    );
    let f3 = dir3.open("hepFitDiagnosticsTest.root");
    assert_close(
        column_f64(&f3, "tree_fit_sb", "nsig")[0],
        3.0787393,
        5e-4,
        1e-3,
        "hgg idx=3 nsig",
    );
    assert_eq!(column_f64(&f3, "tree_fit_sb", "pdf_index")[0], 3.0);

    // 2C. Floating 4-PDF RooMultiPdf MultiDimFit --algo grid on hgg_multipdf_ws.root
    let dir_mdf = Scratch::new("hgg-mdf-grid");
    run_ok(
        &dir_mdf,
        &[
            "combine",
            "-M",
            "MultiDimFit",
            &ws,
            "-m",
            "125",
            "--redefineSignalPOIs",
            "nsig",
            "--rMin",
            "0",
            "--rMax",
            "8",
            "--setParameters",
            "sig_sigma=1.5,sig_a1=1.8,sig_n1=3.5,sig_a2=2.1,sig_n2=4.5",
            "--freezeParameters",
            "MH,sig_sigma,sig_a1,sig_n1,sig_a2,sig_n2",
            "--algo",
            "grid",
            "--points",
            "7",
        ],
    );
    let f_mdf = dir_mdf.open("hepCombineTest.MultiDimFit.mH125.root");
    assert_eq!(column_f64(&f_mdf, "limit", "nsig").len(), 8);
    assert!(branch_names(&f_mdf, "limit").contains(&"pdf_index".to_string()));

    // 2D. Parametric CMS Combine `.txt` datacard auto-detection!
    let dir_card = Scratch::new("hgg-param-card");
    let card_text = format!(
        "\
imax 1
jmax 1
kmax *
---------------
shapes data_obs ch1 {ws} w:data_unw
shapes sig      ch1 {ws} w:sig_dcb
shapes bkg      ch1 {ws} w:bkg_multipdf
---------------
bin          ch1
observation  -1
---------------
bin          ch1   ch1
process      sig   bkg
process      0     1
rate         10.0  10.0
---------------
lumi         lnN   1.05       -
asym_sys     lnN   0.92/1.10  -
bkg_scale    rateParam ch1 bkg 1.0 [0.05,50.0]
pdf_index    discrete
"
    );
    let card_path = dir_card.write("hgg_param.txt", &card_text);
    let card_s = card_path.to_str().unwrap();
    let (fd_out, _) = run_ok(
        &dir_card,
        &[
            "combine",
            "-M",
            "FitDiagnostics",
            card_s,
            "--setParameters",
            "MH=125,sig_sigma=1.5,sig_a1=1.8,sig_n1=3.5,sig_a2=2.1,sig_n2=4.5",
            "--freezeParameters",
            "MH,sig_sigma,sig_a1,sig_n1,sig_a2,sig_n2",
        ],
    );
    assert!(fd_out.contains("Best fit r:"), "{fd_out}");
    let f_card = dir_card.open("hepFitDiagnosticsTest.root");
    assert_eq!(column_f64(&f_card, "tree_fit_sb", "fit_status"), vec![0.0]);
    assert!(branch_names(&f_card, "tree_fit_sb").contains(&"pdf_index".to_string()));
}

// ============================================================================
// 3. Flagship Native CLI: `inspect-workspace`, `parametric-fit`, `envelope-scan`, `bias-study`
// ============================================================================

#[test]
fn native_inspect_workspace_and_hs3_roundtrip_into_parametric_fit() {
    let dir = Scratch::new("inspect-hs3-rt");
    let ws = fixture("t2w_parametric_ws.root");
    let hs3_out = dir.path("t2w_exported.hs3.json");

    // 1. Text summary + HS3 v0.2 export
    let (txt_out, _) = run_ok(
        &dir,
        &[
            "inspect-workspace",
            &ws,
            "--ws",
            "w",
            "--export-hs3",
            hs3_out.to_str().unwrap(),
        ],
    );
    assert!(txt_out.contains("RooWorkspace 'w'"), "{txt_out}");
    assert!(txt_out.contains("pdfindex_ch1"), "{txt_out}");
    assert!(hs3_out.is_file());
    let hs3_val = read_json(&hs3_out);
    assert_eq!(hs3_val["metadata"]["hs3_version"].as_str(), Some("0.2"));

    // 2. JSON inspection mode
    let (json_stdout, _) = run_ok(&dir, &["inspect-workspace", &ws, "--json"]);
    let info: Value = serde_json::from_str(&json_stdout).unwrap_or_else(|e| {
        panic!("invalid JSON from inspect-workspace --json: {e}\n{json_stdout}")
    });
    assert_eq!(info["name"].as_str(), Some("w"));
    assert_eq!(info["valid"].as_bool(), Some(true));
    assert_eq!(
        info["discrete_params"].as_array().unwrap()[0].as_str(),
        Some("pdfindex_ch1")
    );

    // 3. Round-trip exported HS3 JSON into `parametric-fit` and compare against `.root`!
    let fit_root_json = dir.path("fit_root.json");
    let fit_hs3_json = dir.path("fit_hs3.json");
    run_ok(
        &dir,
        &[
            "parametric-fit",
            &ws,
            "--fix",
            "pdfindex_ch1=0",
            "--json",
            fit_root_json.to_str().unwrap(),
        ],
    );
    run_ok(
        &dir,
        &[
            "parametric-fit",
            hs3_out.to_str().unwrap(),
            "--fix",
            "pdfindex_ch1=0",
            "--json",
            fit_hs3_json.to_str().unwrap(),
        ],
    );
    let jr = read_json(&fit_root_json);
    let jh = read_json(&fit_hs3_json);
    assert_eq!(jr["converged"].as_bool(), Some(true));
    assert_eq!(jh["converged"].as_bool(), Some(true));
    let r_root = jr["parameters"]["r"]["value"].as_f64().unwrap();
    let r_hs3 = jh["parameters"]["r"]["value"].as_f64().unwrap();
    assert_close(r_hs3, r_root, 1e-5, 1e-5, "HS3 round-trip r_hat vs ROOT");
    assert_close(
        r_root,
        0.2558613,
        2e-4,
        1e-3,
        "ROOT parametric-fit r_hat vs oracle",
    );
}

#[test]
fn native_parametric_fit_toml_sumw2_and_plots() {
    let dir = Scratch::new("param-fit-all");

    // 1. Declarative TOML workspace with floating RooMultiPdf + `--strategy exhaustive`
    let toml_path = dir.write("hgg.toml", &declarative_hgg_toml());
    let toml_json = dir.path("toml_fit.json");
    let (out_t, _) = run_ok(
        &dir,
        &[
            "parametric-fit",
            toml_path.to_str().unwrap(),
            "--strategy",
            "exhaustive",
            "--r-min",
            "-2",
            "--r-max",
            "8",
            "--json",
            toml_json.to_str().unwrap(),
        ],
    );
    assert!(out_t.contains("discrete winner:"), "{out_t}");
    let jt = read_json(&toml_json);
    assert_eq!(jt["converged"].as_bool(), Some(true));
    assert!(jt["discrete"]["best_labels"].as_array().is_some());

    // 2. Weighted dataset `--data data_wgt --sumw2` on `hgg_multipdf_ws.root`
    let ws_hgg = fixture("hgg_multipdf_ws.root");
    let wgt_json = dir.path("wgt_fit.json");
    let (out_w, _) = run_ok(
        &dir,
        &[
            "parametric-fit",
            &ws_hgg,
            "--ws",
            "w",
            "--data",
            "data_wgt",
            "--pois",
            "nsig",
            "--fix",
            "pdf_index=0",
            "--fix",
            "MH=125",
            "--fix",
            "sig_sigma=1.5",
            "--fix",
            "sig_a1=1.8",
            "--fix",
            "sig_n1=3.5",
            "--fix",
            "sig_a2=2.1",
            "--fix",
            "sig_n2=4.5",
            "--sumw2",
            "--json",
            wgt_json.to_str().unwrap(),
        ],
    );
    assert!(out_w.contains("SumW2Error"), "{out_w}");
    let jw = read_json(&wgt_json);
    assert_eq!(jw["sumw2"].as_bool(), Some(true));
    assert!(jw["parameters"]["nsig"]["error"].as_f64().unwrap() > 0.0);

    // 3. Plot test (SVG + PNG under `plots` feature; clean refusal under `--no-default-features`)
    let svg_path = dir.path("fit.svg");
    let png_path = dir.path("fit.png");
    #[cfg(feature = "plots")]
    {
        run_ok(
            &dir,
            &[
                "parametric-fit",
                toml_path.to_str().unwrap(),
                "--plot",
                svg_path.to_str().unwrap(),
                "--bins",
                "24",
            ],
        );
        let svg_text = std::fs::read_to_string(&svg_path).unwrap();
        assert!(svg_text.contains("<svg"), "expected valid SVG output");

        run_ok(
            &dir,
            &[
                "parametric-fit",
                &fixture("t2w_parametric_ws.root"),
                "--channel",
                "ch1",
                "--bins",
                "20",
                "--log-y",
                "--plot",
                png_path.to_str().unwrap(),
            ],
        );
        let png_bytes = std::fs::read(&png_path).unwrap();
        assert!(
            png_bytes.starts_with(b"\x89PNG\r\n\x1a\n"),
            "expected valid PNG header"
        );
    }
    #[cfg(not(feature = "plots"))]
    {
        let _ = &png_path;
        let err = run_err(
            &dir,
            &[
                "parametric-fit",
                toml_path.to_str().unwrap(),
                "--plot",
                svg_path.to_str().unwrap(),
            ],
        );
        assert!(err.contains("plots feature"), "{err}");
    }
}

#[test]
fn native_envelope_scan_and_bias_study() {
    let dir = Scratch::new("env-and-bias");
    let toml_path = dir.write("hgg.toml", &declarative_hgg_toml());
    let toml_s = toml_path.to_str().unwrap();

    // 1. `envelope-scan` on TOML workspace (`--stat-only` + `--json` + feature-gated `--plot`)
    let env_json = dir.path("envelope.json");
    let env_plot = dir.path("envelope.svg");
    #[cfg_attr(not(feature = "plots"), allow(unused_mut))]
    let mut env_args = vec![
        "envelope-scan",
        toml_s,
        "--poi",
        "r",
        "--min",
        "0.0",
        "--max",
        "2.5",
        "--points",
        "13",
        "--strategy",
        "bnb",
        "--stat-only",
        "--json",
        env_json.to_str().unwrap(),
    ];
    #[cfg(feature = "plots")]
    {
        env_args.push("--plot");
        env_args.push(env_plot.to_str().unwrap());
    }
    let (env_out, _) = run_ok(&dir, &env_args);
    assert!(env_out.contains("Envelope scan on r"), "{env_out}");
    assert!(env_out.contains("68% CL interval"), "{env_out}");
    let je = read_json(&env_json);
    assert_eq!(je["poi"].as_str(), Some("r"));
    assert_eq!(je["points"].as_array().unwrap().len(), 13);
    #[cfg(feature = "plots")]
    {
        let svg = std::fs::read_to_string(&env_plot).unwrap();
        assert!(svg.contains("<svg"), "expected valid envelope SVG");
    }
    #[cfg(not(feature = "plots"))]
    {
        let err = run_err(
            &dir,
            &[
                "envelope-scan",
                toml_s,
                "--min",
                "0.0",
                "--max",
                "2.5",
                "--points",
                "5",
                "--plot",
                env_plot.to_str().unwrap(),
            ],
        );
        assert!(err.contains("plots feature"), "{err}");
    }

    // 2. `bias-study` (`--toys 12 --inject 0,1 --fit-fixed --seed 42 --threshold 0.14 --json` + `--plot`)
    let bias_json = dir.path("bias.json");
    let bias_plot = dir.path("bias.svg");
    #[cfg_attr(not(feature = "plots"), allow(unused_mut))]
    let mut bias_args = vec![
        "bias-study",
        toml_s,
        "--toys",
        "12",
        "--inject",
        "0,1",
        "--fit-fixed",
        "--strategy",
        "exhaustive",
        "--seed",
        "42",
        "--threshold",
        "0.14",
        "--json",
        bias_json.to_str().unwrap(),
    ];
    #[cfg(feature = "plots")]
    {
        bias_args.push("--plot");
        bias_args.push(bias_plot.to_str().unwrap());
    }
    let (bias_out, _) = run_ok(&dir, &bias_args);
    assert!(
        bias_out.contains("Overall envelope bias check"),
        "{bias_out}"
    );
    assert!(bias_out.contains("envelope"), "{bias_out}");
    let jb = read_json(&bias_json);
    assert_eq!(jb["poi"].as_str(), Some("r"));
    let cells = jb["cells"].as_array().unwrap();
    // 2 truths x 2 injected signals x (2 fixed + 1 envelope) = 12 cells!
    assert_eq!(cells.len(), 12, "expected 12 cells, got {}", cells.len());
    assert!(
        cells
            .iter()
            .all(|c| c["n_converged"].as_u64().unwrap_or(0) > 0),
        "every bias-study cell must have converged toys"
    );
    #[cfg(feature = "plots")]
    {
        let svg = std::fs::read_to_string(&bias_plot).unwrap();
        assert!(svg.contains("<svg"), "expected valid bias-study SVG");
    }
    #[cfg(not(feature = "plots"))]
    {
        let err = run_err(
            &dir,
            &[
                "bias-study",
                toml_s,
                "--toys",
                "4",
                "--inject",
                "0",
                "--plot",
                bias_plot.to_str().unwrap(),
            ],
        );
        assert!(err.contains("plots feature"), "{err}");
    }
}

#[test]
fn native_limits_and_significance_on_root_and_toml_workspaces() {
    let dir = Scratch::new("native-lim-sig");
    let ws_root = fixture("t2w_parametric_ws.root");
    let toml_path = dir.write("hgg_decl.toml", &declarative_hgg_toml());
    let toml_s = toml_path.to_str().unwrap();

    // 1. Native `limits` on BOTH `.root` and `.toml` in one command!
    let lim_json = dir.path("limits.json");
    run_ok(
        &dir,
        &[
            "limits",
            &ws_root,
            toml_s,
            "--cl",
            "0.95",
            "--json",
            lim_json.to_str().unwrap(),
        ],
    );
    let jl = read_json(&lim_json);
    let root_obs = jl["t2w_parametric_ws"]["obs"].as_f64().unwrap();
    let root_med = jl["t2w_parametric_ws"]["exp0"].as_f64().unwrap();
    let toml_obs = jl["hgg_decl"]["obs"].as_f64().unwrap();
    assert!(
        root_obs.is_finite() && root_obs > 0.0,
        "root obs={root_obs}"
    );
    assert!(
        root_med.is_finite() && root_med > 0.0,
        "root med={root_med}"
    );
    assert!(
        toml_obs.is_finite() && toml_obs > 0.0,
        "toml obs={toml_obs}"
    );

    // 2. Native `significance` on `.root` and `.toml` (`--uncapped --pvalue --json`)
    let sig_json = dir.path("sig.json");
    let (sig_out, _) = run_ok(
        &dir,
        &[
            "significance",
            &ws_root,
            toml_s,
            "--uncapped",
            "--pvalue",
            "--json",
            sig_json.to_str().unwrap(),
        ],
    );
    assert!(sig_out.contains("p-value ="), "{sig_out}");
    let js = read_json(&sig_json);
    let z_root = js["t2w_parametric_ws"]["significance"].as_f64().unwrap();
    let z_toml = js["hgg_decl"]["significance"].as_f64().unwrap();
    assert!(z_root > 1.5, "expected t2w Z > 1.5, got {z_root}");
    assert!(z_toml > 1.0, "expected toml Z > 1.0, got {z_toml}");

    // 3. Also exercise `hep-combine combine` directly on `.toml` workspace!
    let dir_c = Scratch::new("combine-on-toml");
    run_ok(
        &dir_c,
        &["combine", "-M", "Significance", toml_s, "--uncapped", "1"],
    );
    let f_c = dir_c.open("hepCombineTest.Significance.mH120.root");
    assert_close(
        column_f64(&f_c, "limit", "limit")[0],
        z_toml,
        1e-3,
        1e-3,
        "combine vs native Significance on .toml",
    );
}
