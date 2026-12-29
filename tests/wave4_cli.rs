//! Comprehensive Wave 4 end-to-end CLI integration tests (`G3.02`–`G3.07`, `G4.01`–`G4.05`),
//! invoking the compiled `hep-combine` binary directly via `std::process::Command`:
//!
//! 1. Drop-in `hep-combine combine`:
//!    - `-M BayesianSimple` (`--cl`, `--rMin`, `--rMax`, `--prior flat|jeffreys|log-uniform`, `limit` tree)
//!    - `-M BayesianToyMC` (`--cl`, `--tries`, `-t`, `-s`, `limit` tree)
//!    - `-M MarkovChainMC` (`--cl`, `-i`, `--tries`, `--burnInSteps`, `--proposal ortho|hmc`, `-s`, `--saveChain`)
//!    - `-M ChannelCompatibilityCheck` (`--group`, `--rMin`, `--rMax`, `--fixedSignalStrength`, `limit` tree)
//!    - `-M GoodnessOfFit --algo KS|AD|KolmogorovSmirnov|AndersonDarling` (observed & `-t N --toysFrequentist`)
//!    - Semantic `--X-rtd` controls (`OPTIMIZE_BOUNDS=0`, `UNBOUND_GAUSSIANS=1`,
//!      `REMOVE_CONSTANT_ZERO_POINT=1`, `GENTLE_LEE=1`, `longName=1`)
//!    - Seamless auto-loading of `pyhf` JSON and binned HS3 `v0.2` JSON files
//! 2. Flagship native CLI subcommands:
//!    - `krylov-fit` (matrix-free TRON Newton-CG + PCG POI errors, parity with dense `fit`)
//!    - `global-impacts` (dense & `--krylov`, `--poi`, `--groups groups.toml`, exact quadrature closure)
//!    - `hs3` (datacard -> HS3/pyhf export, HS3/pyhf import, `--patch` + `--name`, `--fit`, `--limits`)
//!    - `simplified` (datacard -> SLv2 JSON extraction + existing JSON -> SLv1/SLv2 `--fit`/`--limits`/`--significance`)
//!    - `bayesian` (`simple|toymc|mcmc|hmc`, `flat|jeffreys|log-uniform`, `upper|central|hpd`, `--chains-json`)
//!    - `ccc` (`--group`, `--r-min`, `--r-max`, `--fixed-r`, `--json`)
//!    - `html-report` (`--mode report|datacard|covariance`, zero-CDN self-contained HTML5)
//!    - `prune-card` (`--out`, `--min-lnn`, `--drop-zero-bkg`, `--csv`, `--json`)
//!    - `gof --algo saturated|ks|ad` (with `--toys`, `--seed`, `--json`, and feature-gated `--plot`)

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
            "hep-combine-wave4-cli-{}-{id}-{name}",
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

    fn files(&self) -> Vec<String> {
        let mut names: Vec<String> = std::fs::read_dir(&self.0)
            .unwrap()
            .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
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

fn input_card(name: &str) -> String {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/vectors/inputs")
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

/// Simple 1-channel counting card with 2 Gaussian nuisances (suitable for exact `BayesianSimple`,
/// `BayesianToyMC`, and `MarkovChainMC` cross-validation).
const SMALL_COUNTING_CARD: &str = "\
imax 1
jmax 1
kmax 2
---
bin ch1
observation 14
---
bin     ch1 ch1
process sig bkg
process 0   1
rate    5.0 10.0
---
lumi  lnN 1.05 1.05
bnorm lnN -    1.15
";

/// Multi-channel counting card with 3 channels (`chA1`, `chA2`, `chB1`) for CCC and grouping tests.
fn multi_channel_card(obs_a1: f64, obs_a2: f64, obs_b1: f64) -> String {
    format!(
        "\
imax 3
jmax 1
kmax 2
---
bin chA1 chA2 chB1
observation {obs_a1} {obs_a2} {obs_b1}
---
bin     chA1 chA1 chA2 chA2 chB1 chB1
process sig  bkg  sig  bkg  sig  bkg
process 0    1    0    1    0    1
rate    10   20   10   20   10   20
---
lumi  lnN 1.02 1.02 1.02 1.02 1.02 1.02
bnorm lnN -    1.10 -    1.10 -    1.10
"
    )
}

/// Minimal valid `pyhf` v1.0.0 workspace JSON (2-bin signal region + 1-bin control region).
fn sample_pyhf_workspace_json() -> &'static str {
    r#"{
  "channels": [
    {
      "name": "SR",
      "samples": [
        {
          "name": "signal",
          "data": [6.0, 4.0],
          "modifiers": [
            { "name": "mu", "type": "normfactor", "data": null },
            { "name": "lumi", "type": "normsys", "data": { "hi": 1.05, "lo": 0.95 } }
          ]
        },
        {
          "name": "bkg",
          "data": [20.0, 15.0],
          "modifiers": [
            { "name": "lumi", "type": "normsys", "data": { "hi": 1.05, "lo": 0.95 } },
            { "name": "staterr_SR", "type": "staterror", "data": [2.0, 1.5] }
          ]
        }
      ]
    }
  ],
  "observations": [
    { "name": "SR", "data": [27.0, 19.0] }
  ],
  "measurements": [
    {
      "name": "Measurement",
      "config": {
        "poi": "mu",
        "parameters": [
          { "name": "mu", "inits": [1.0], "bounds": [[0.0, 15.0]] }
        ]
      }
    }
  ],
  "version": "1.0.0"
}"#
}

/// Background-only `pyhf` JSON + multi-patch HEPData patchset for testing `hs3 --patch --name`.
fn sample_pyhf_bkgonly_and_patchset() -> (&'static str, &'static str) {
    let bkgonly = r#"{
  "channels": [
    {
      "name": "SR",
      "samples": [
        {
          "name": "bkg",
          "data": [25.0, 18.0],
          "modifiers": [
            { "name": "bkg_norm", "type": "normsys", "data": { "hi": 1.10, "lo": 0.90 } }
          ]
        }
      ]
    }
  ],
  "observations": [
    { "name": "SR", "data": [31.0, 22.0] }
  ],
  "measurements": [
    {
      "name": "Measurement",
      "config": {
        "poi": "mu",
        "parameters": [
          { "name": "mu", "inits": [1.0], "bounds": [[0.0, 10.0]] }
        ]
      }
    }
  ],
  "version": "1.0.0"
}"#;
    let patchset = r#"{
  "metadata": { "analysis_name": "TEST-SUSY", "description": "synthetic patchset" },
  "patches": [
    {
      "metadata": { "name": "sig_m400" },
      "patch": [
        {
          "op": "add",
          "path": "/channels/0/samples/0",
          "value": {
            "name": "sig_m400",
            "data": [8.0, 5.0],
            "modifiers": [
              { "name": "mu", "type": "normfactor", "data": null }
            ]
          }
        }
      ]
    },
    {
      "metadata": { "name": "sig_m600" },
      "patch": [
        {
          "op": "add",
          "path": "/channels/0/samples/0",
          "value": {
            "name": "sig_m600",
            "data": [3.0, 2.0],
            "modifiers": [
              { "name": "mu", "type": "normfactor", "data": null }
            ]
          }
        }
      ]
    }
  ],
  "version": "1.0.0"
}"#;
    (bkgonly, patchset)
}

// ============================================================================
// 1. Drop-In `hep-combine combine` Wave 4 Methods
// ============================================================================

#[test]
fn combine_bayesian_simple_toymc_and_mcmc_hmc_end_to_end() {
    let dir = Scratch::new("combine-bayesian");
    let card = dir.write("small.txt", SMALL_COUNTING_CARD);
    let card_s = card.to_str().unwrap();

    // 1A. BayesianSimple with flat, jeffreys, and log-uniform priors
    let (out_flat, _) = run_ok(
        &dir,
        &[
            "combine",
            "-M",
            "BayesianSimple",
            "-d",
            card_s,
            "-n",
            ".flat",
            "--cl",
            "0.95",
            "--rMin",
            "0",
            "--rMax",
            "15",
            "--prior",
            "flat",
        ],
    );
    assert!(
        out_flat.contains(" -- BayesianSimple -- ")
            && out_flat.contains("@ 95% credibility")
            && out_flat.contains("Posterior summary (flat):"),
        "{out_flat}"
    );
    let f_flat = dir.open("hepCombine.flat.BayesianSimple.mH120.root");
    let lim_flat = column_f64(&f_flat, "limit", "limit");
    assert_eq!(lim_flat.len(), 1);
    assert!(
        lim_flat[0] > 1.0 && lim_flat[0] < 6.0,
        "flat limit = {}",
        lim_flat[0]
    );

    let (out_jeff, _) = run_ok(
        &dir,
        &[
            "combine",
            "-M",
            "BayesianSimple",
            "-d",
            card_s,
            "-n",
            ".jeff",
            "--cl",
            "0.95",
            "--rMin",
            "0",
            "--rMax",
            "15",
            "--prior",
            "jeffreys",
        ],
    );
    assert!(
        out_jeff.contains(" -- BayesianSimple -- ")
            && out_jeff.contains("@ 95% credibility")
            && out_jeff.contains("Posterior summary (jeffreys):"),
        "{out_jeff}"
    );
    let lim_jeff = column_f64(
        &dir.open("hepCombine.jeff.BayesianSimple.mH120.root"),
        "limit",
        "limit",
    )[0];
    assert!(
        lim_jeff > 0.5 && lim_jeff < lim_flat[0],
        "jeffreys ({lim_jeff}) < flat ({})",
        lim_flat[0]
    );

    run_ok(
        &dir,
        &[
            "combine",
            "-M",
            "BayesianSimple",
            "-d",
            card_s,
            "-n",
            ".logu",
            "--cl",
            "0.95",
            "--rMin",
            "0.05",
            "--rMax",
            "15",
            "--prior",
            "log-uniform",
        ],
    );
    let lim_logu = column_f64(
        &dir.open("hepCombine.logu.BayesianSimple.mH120.root"),
        "limit",
        "limit",
    )[0];
    assert!(
        lim_logu > 0.05 && lim_logu < lim_flat[0],
        "log-uniform = {lim_logu}"
    );

    // 1B. BayesianToyMC (agrees closely with BayesianSimple on flat prior; `-i` controls nuisance draws)
    let (out_mc, _) = run_ok(
        &dir,
        &[
            "combine",
            "-M",
            "BayesianToyMC",
            "-d",
            card_s,
            "-n",
            ".mc",
            "--cl",
            "0.95",
            "--tries",
            "5",
            "-i",
            "500",
            "-s",
            "42",
            "--rMin",
            "0",
            "--rMax",
            "15",
        ],
    );
    assert!(
        out_mc.contains(" -- BayesianToyMC -- ")
            && out_mc.contains("@ 95% credibility")
            && out_mc.contains("Posterior summary (flat):"),
        "{out_mc}"
    );
    let f_mc = dir.open("hepCombine.mc.BayesianToyMC.mH120.42.root");
    let lim_mc = column_f64(&f_mc, "limit", "limit")[0];
    let err_mc = column_f64(&f_mc, "limit", "limitErr")[0];
    assert_close(
        lim_mc,
        lim_flat[0],
        0.05,
        0.06,
        "BayesianToyMC vs BayesianSimple",
    );
    assert!(err_mc > 0.0 && err_mc.is_finite());

    // 1C. MarkovChainMC with HMC + --saveChain
    let (out_hmc, _) = run_ok(
        &dir,
        &[
            "combine",
            "-M",
            "MarkovChainMC",
            "-d",
            card_s,
            "-n",
            ".hmc",
            "--cl",
            "0.95",
            "-i",
            "1500",
            "--tries",
            "2",
            "--burnInSteps",
            "300",
            "--proposal",
            "hmc",
            "-s",
            "42",
            "--rMin",
            "0",
            "--rMax",
            "15",
            "--saveChain",
        ],
    );
    assert!(
        out_hmc.contains(" -- MarkovChainMC -- ")
            && out_hmc.contains("@ 95% credibility")
            && out_hmc.contains("Posterior summary (preconditioned_hmc, flat):"),
        "{out_hmc}"
    );
    let f_hmc = dir.open("hepCombine.hmc.MarkovChainMC.mH120.42.root");
    let lim_hmc = column_f64(&f_hmc, "limit", "limit")[0];
    let err_hmc = column_f64(&f_hmc, "limit", "limitErr")[0];
    assert_close(
        lim_hmc,
        lim_flat[0],
        0.15,
        0.12,
        "MarkovChainMC HMC vs BayesianSimple",
    );
    assert!(
        err_hmc > 0.0 && err_hmc.is_finite(),
        "MCMC limitErr = {err_hmc}"
    );

    let chains_json =
        read_json(&dir.path("hepCombine.hmc.MarkovChainMC.mH120.42.root.chains.json"));
    assert_eq!(chains_json["proposal"], "preconditioned_hmc");
    assert_eq!(chains_json["n_chains"], 2);
    assert_eq!(chains_json["chains"].as_array().unwrap().len(), 2);
    assert_eq!(
        chains_json["chains"][0]["poi_trace"]
            .as_array()
            .unwrap()
            .len(),
        1500
    );

    // 1D. MarkovChainMC with --proposal ortho (Metropolis-Hastings)
    let (out_mh, _) = run_ok(
        &dir,
        &[
            "combine",
            "-M",
            "MarkovChainMC",
            "-d",
            card_s,
            "-n",
            ".mh",
            "-i",
            "3000",
            "--tries",
            "2",
            "--burnInSteps",
            "400",
            "--proposal",
            "ortho",
            "-s",
            "7",
        ],
    );
    assert!(
        out_mh.contains(" -- MarkovChainMC -- ")
            && out_mh.contains("@ 95% credibility")
            && out_mh.contains("Posterior summary (metropolis_hastings, flat):"),
        "{out_mh}"
    );
    let lim_mh = column_f64(
        &dir.open("hepCombine.mh.MarkovChainMC.mH120.7.root"),
        "limit",
        "limit",
    )[0];
    assert!(lim_mh > 1.0 && lim_mh < 7.0, "MH limit = {lim_mh}");

    // 1E. Invalid prior / proposal refused cleanly before writing files
    let bad_dir = Scratch::new("combine-bayesian-err");
    let err = run_err(
        &bad_dir,
        &[
            "combine",
            "-M",
            "BayesianSimple",
            "-d",
            card_s,
            "--prior",
            "bogus",
        ],
    );
    assert!(err.contains("--prior bogus"), "{err}");
    assert!(bad_dir.files().is_empty());
}

#[test]
fn combine_channel_compatibility_check_and_gof_ks_ad() {
    let dir = Scratch::new("combine-ccc-gof");

    // Consistent 3-channel card (all channels prefer r ~ 1.0) vs tension card (chB1 prefers r ~ 3.5)
    let c_cons = dir.write("cons.txt", &multi_channel_card(30.0, 30.0, 30.0));
    let c_tens = dir.write("tens.txt", &multi_channel_card(30.0, 30.0, 65.0));

    let (out_cons, _) = run_ok(
        &dir,
        &[
            "combine",
            "-M",
            "ChannelCompatibilityCheck",
            "-d",
            c_cons.to_str().unwrap(),
            "-n",
            ".cons",
            "--group",
            "grpA=chA*",
            "--group",
            "grpB=chB*",
            "--rMin",
            "-5",
            "--rMax",
            "10",
        ],
    );
    assert!(
        out_cons.contains("--- ChannelCompatibilityCheck ---"),
        "{out_cons}"
    );
    assert!(
        out_cons.contains("grpA") && out_cons.contains("grpB"),
        "{out_cons}"
    );
    let chi2_cons = column_f64(
        &dir.open("hepCombine.cons.ChannelCompatibilityCheck.mH120.root"),
        "limit",
        "limit",
    )[0];
    assert!(
        chi2_cons < 0.05,
        "consistent chi2 should be ~0, got {chi2_cons}"
    );

    let (out_tens, _) = run_ok(
        &dir,
        &[
            "combine",
            "-M",
            "ChannelCompatibilityCheck",
            "-d",
            c_tens.to_str().unwrap(),
            "-n",
            ".tens",
            "--group",
            "grpA=chA*",
            "--group",
            "grpB=chB*",
            "--fixedSignalStrength",
            "1.0",
        ],
    );
    assert!(out_tens.contains("r fixed at +1.0000"), "{out_tens}");
    let chi2_tens = column_f64(
        &dir.open("hepCombine.tens.ChannelCompatibilityCheck.mH120.root"),
        "limit",
        "limit",
    )[0];
    assert!(
        chi2_tens > 5.0,
        "tension card should give large chi2, got {chi2_tens}"
    );

    // GoodnessOfFit --algo KS & --algo AD (observed + toys) on multi-bin shape_plain.txt
    let shape_card = input_card("shape_plain.txt");
    for (algo_flag, tag) in [
        ("KS", ".ks"),
        ("AD", ".ad"),
        ("KolmogorovSmirnov", ".ksfull"),
        ("AndersonDarling", ".adfull"),
    ] {
        let (stdout, _) = run_ok(
            &dir,
            &[
                "combine",
                "-M",
                "GoodnessOfFit",
                "--algo",
                algo_flag,
                "-d",
                &shape_card,
                "-n",
                tag,
            ],
        );
        assert!(stdout.contains("Best fit test statistic:"), "{stdout}");
        let f = dir.open(&format!("hepCombine{tag}.GoodnessOfFit.mH120.root"));
        let vals = column_f64(&f, "limit", "limit");
        assert_eq!(vals.len(), 1);
        assert!(vals[0].is_finite() && vals[0] >= 0.0);
    }

    // Toy-calibrated KS & AD via combine CLI
    for (algo_flag, tag) in [("KS", ".kstoys"), ("AD", ".adtoys")] {
        let (stdout, _) = run_ok(
            &dir,
            &[
                "combine",
                "-M",
                "GoodnessOfFit",
                "--algo",
                algo_flag,
                "-d",
                &shape_card,
                "-n",
                tag,
                "-t",
                "12",
                "--toysFrequentist",
                "-s",
                "17",
            ],
        );
        assert!(stdout.contains("12 toys; mean test statistic"), "{stdout}");
        let f = dir.open(&format!("hepCombine{tag}.GoodnessOfFit.mH120.17.root"));
        let vals = column_f64(&f, "limit", "limit");
        let itoys = column_f64(&f, "limit", "iToy");
        assert_eq!(vals.len(), 12);
        assert_eq!(itoys, (1..=12).map(f64::from).collect::<Vec<_>>());
        assert!(vals.iter().all(|v| v.is_finite() && *v >= 0.0));
    }
}

#[test]
fn combine_semantic_x_rtd_controls_and_binned_json_autoload() {
    let dir = Scratch::new("combine-rtd-json");

    // 1. UNBOUND_GAUSSIANS=1 releases `param` 4-sigma clamp (`bscale param 1.0 0.02` -> default [0.92, 1.08])
    let param_clamp_card = "\
imax 2
jmax 1
kmax *
---
bin A B
observation 30 400
---
bin A A B B
process sig bkg sig bkg
process 0 1 0 1
rate 5 25 0.01 100
---
lumi lnN 1.02 1.02 1.02 1.02
bscale param 1.0 0.02
bscale rateParam B bkg 1 [0,5]
";
    let pcard = dir.write("param_clamp.txt", param_clamp_card);
    let pcard_s = pcard.to_str().unwrap();

    run_ok(
        &dir,
        &[
            "combine",
            "-M",
            "FitDiagnostics",
            "-d",
            pcard_s,
            "-n",
            ".clamped",
        ],
    );
    let bscale_clamped = column_f64(
        &dir.open("hepFitDiagnostics.clamped.root"),
        "tree_fit_b",
        "bscale",
    )[0];
    assert_close(
        bscale_clamped,
        1.08,
        1e-5,
        1e-5,
        "default bscale clamped at 1.08",
    );

    run_ok(
        &dir,
        &[
            "combine",
            "-M",
            "FitDiagnostics",
            "-d",
            pcard_s,
            "-n",
            ".unbound",
            "--X-rtd",
            "UNBOUND_GAUSSIANS=1",
        ],
    );
    let bscale_unbound = column_f64(
        &dir.open("hepFitDiagnostics.unbound.root"),
        "tree_fit_b",
        "bscale",
    )[0];
    assert!(
        bscale_unbound > 1.095,
        "UNBOUND_GAUSSIANS=1 should release param bound past 1.08, got {bscale_unbound}"
    );

    // 2. OPTIMIZE_BOUNDS=0 preserves nuisance range `--setParameterRanges bnorm=-0.5,0.5` in FitDiagnostics
    let bound_card = "\
imax 1
jmax 1
kmax 1
---
bin A
observation 120
---
bin A A
process sig bkg
process 0 1
rate 5 50
---
bnorm lnN - 1.20
";
    let bcard = dir.write("opt_bounds.txt", bound_card);
    let bcard_s = bcard.to_str().unwrap();

    run_ok(
        &dir,
        &[
            "combine",
            "-M",
            "FitDiagnostics",
            "-d",
            bcard_s,
            "-n",
            ".opt1",
            "--setParameterRanges",
            "bnorm=-0.5,0.5",
        ],
    );
    let bnorm_stripped = column_f64(
        &dir.open("hepFitDiagnostics.opt1.root"),
        "tree_fit_b",
        "bnorm",
    )[0];
    assert!(
        bnorm_stripped > 1.0,
        "OPTIMIZE_BOUNDS=1 should strip bnorm bound, got {bnorm_stripped}"
    );

    run_ok(
        &dir,
        &[
            "combine",
            "-M",
            "FitDiagnostics",
            "-d",
            bcard_s,
            "-n",
            ".opt0",
            "--setParameterRanges",
            "bnorm=-0.5,0.5",
            "--X-rtd",
            "OPTIMIZE_BOUNDS=0",
        ],
    );
    let bnorm_kept = column_f64(
        &dir.open("hepFitDiagnostics.opt0.root"),
        "tree_fit_b",
        "bnorm",
    )[0];
    assert_close(
        bnorm_kept,
        0.5,
        1e-4,
        1e-4,
        "OPTIMIZE_BOUNDS=0 keeps bnorm <= 0.5",
    );

    // 3. REMOVE_CONSTANT_ZERO_POINT=1 sets nll0 = 0.0 in MultiDimFit --saveNLL
    run_ok(
        &dir,
        &[
            "combine",
            "-M",
            "MultiDimFit",
            "-d",
            bcard_s,
            "-n",
            ".nozp",
            "--saveNLL",
            "--X-rtd",
            "REMOVE_CONSTANT_ZERO_POINT=1",
        ],
    );
    let nll0_nozp = column_f64(
        &dir.open("hepCombine.nozp.MultiDimFit.mH120.root"),
        "limit",
        "nll0",
    )[0];
    assert_eq!(nll0_nozp, 0.0);

    // 3b. GENTLE_LEE=1 is refused loudly (`EXT-40`: unimplemented no-op must not silently succeed)
    let err_lee = run_err(
        &dir,
        &[
            "combine",
            "-M",
            "MultiDimFit",
            "-d",
            bcard_s,
            "--X-rtd",
            "GENTLE_LEE=1",
        ],
    );
    assert!(err_lee.contains("GENTLE_LEE=1"), "{err_lee}");

    // 4. longName=1 preserves the main `hepCombine...root` filename and only extends the
    // FitDiagnostics companion file (`hepFitDiagnostics<name>.mH<mass>.root`, `EXT-40`).
    run_ok(
        &dir,
        &[
            "combine",
            "-M",
            "MultiDimFit",
            "--algo",
            "singles",
            "-d",
            bcard_s,
            "-n",
            ".ln",
            "--rMax",
            "10",
            "--X-rtd",
            "longName=1",
        ],
    );
    let expected_main = "hepCombine.ln.MultiDimFit.mH120.root";
    assert!(
        dir.path(expected_main).is_file(),
        "expected {expected_main}, got {:?}",
        dir.files()
    );
    run_ok(
        &dir,
        &[
            "combine",
            "-M",
            "FitDiagnostics",
            "-d",
            bcard_s,
            "-n",
            ".fdln",
            "--X-rtd",
            "longName=1",
        ],
    );
    assert!(
        dir.path("hepCombine.fdln.FitDiagnostics.mH120.root")
            .is_file(),
        "main FitDiagnostics output must keep standard name; got {:?}",
        dir.files()
    );
    assert!(
        dir.path("hepFitDiagnostics.fdln.mH120.root").is_file(),
        "companion FitDiagnostics file must include mH tag under longName=1; got {:?}",
        dir.files()
    );

    // 5. Seamless auto-loading of pyhf JSON in `hep-combine combine`
    let pyhf_path = dir.write("ws_pyhf.json", sample_pyhf_workspace_json());
    let pyhf_s = pyhf_path.to_str().unwrap();

    let (out_pyhf_lim, _) = run_ok(
        &dir,
        &[
            "combine",
            "-M",
            "AsymptoticLimits",
            "-d",
            pyhf_s,
            "-n",
            ".pyhf",
        ],
    );
    assert!(
        out_pyhf_lim.contains("Observed Limit: mu <"),
        "{out_pyhf_lim}"
    );
    let pyhf_limits = column_f64(
        &dir.open("hepCombine.pyhf.AsymptoticLimits.mH120.root"),
        "limit",
        "limit",
    );
    assert_eq!(pyhf_limits.len(), 6);
    assert!(pyhf_limits.iter().all(|v| v.is_finite() && *v > 0.0));

    let (out_pyhf_sig, _) = run_ok(
        &dir,
        &["combine", "-M", "Significance", "-d", pyhf_s, "-n", ".pyhf"],
    );
    assert!(out_pyhf_sig.contains("Significance:"), "{out_pyhf_sig}");

    let (out_pyhf_fd, _) = run_ok(
        &dir,
        &[
            "combine",
            "-M",
            "FitDiagnostics",
            "-d",
            pyhf_s,
            "-n",
            ".pyhf",
        ],
    );
    assert!(out_pyhf_fd.contains("Best fit mu:"), "{out_pyhf_fd}");

    // 6. Seamless auto-loading of binned HS3 v0.2 JSON in `hep-combine combine` with exact parity
    let counting = input_card("counting.txt");
    let hs3_out = dir.path("counting.hs3.json");
    run_ok(
        &dir,
        &["hs3", &counting, "--to-hs3", hs3_out.to_str().unwrap()],
    );
    run_ok(
        &dir,
        &[
            "combine",
            "-M",
            "AsymptoticLimits",
            "-d",
            &counting,
            "-n",
            ".card",
        ],
    );
    run_ok(
        &dir,
        &[
            "combine",
            "-M",
            "AsymptoticLimits",
            "-d",
            hs3_out.to_str().unwrap(),
            "-n",
            ".hs3",
        ],
    );
    let lim_card = column_f64(
        &dir.open("hepCombine.card.AsymptoticLimits.mH120.root"),
        "limit",
        "limit",
    );
    let lim_hs3 = column_f64(
        &dir.open("hepCombine.hs3.AsymptoticLimits.mH120.root"),
        "limit",
        "limit",
    );
    assert_eq!(lim_card.len(), lim_hs3.len());
    for (i, (&a, &b)) in lim_card.iter().zip(&lim_hs3).enumerate() {
        assert_close(b, a, 1e-5, 1e-4, &format!("HS3 vs card limit[{i}]"));
    }
}

// ============================================================================
// 2. Flagship Native CLI Commands (`krylov-fit`, `global-impacts`, `hs3`, `simplified`)
// ============================================================================

#[test]
fn native_krylov_fit_and_global_impacts_match_dense() {
    let dir = Scratch::new("native-krylov-impacts");
    let card = input_card("shape_auto.txt");

    // 1. Compare dense `fit` vs matrix-free `krylov-fit`
    let dense_json_p = dir.path("dense.json");
    let krylov_json_p = dir.path("krylov.json");
    run_ok(
        &dir,
        &[
            "fit",
            &card,
            "--r-min",
            "0",
            "--r-max",
            "20",
            "--json",
            dense_json_p.to_str().unwrap(),
        ],
    );
    let (k_stdout, _) = run_ok(
        &dir,
        &[
            "krylov-fit",
            &card,
            "--tol",
            "1e-7",
            "--max-iter",
            "80",
            "--r-min",
            "0",
            "--r-max",
            "20",
            "--mass",
            "120",
            "--json",
            krylov_json_p.to_str().unwrap(),
        ],
    );
    assert!(
        k_stdout.contains("Krylov TRON Newton-CG fit: converged"),
        "{k_stdout}"
    );

    let dj = read_json(&dense_json_p);
    let kj = read_json(&krylov_json_p);
    assert_eq!(kj["converged"], true);
    assert!(kj["total_hvps"].as_u64().unwrap() > 0);
    assert_close(
        kj["nll"].as_f64().unwrap(),
        dj["nll"].as_f64().unwrap(),
        1e-6,
        1e-6,
        "krylov NLL vs dense NLL",
    );
    assert_close(
        kj["pois"]["r"]["value"].as_f64().unwrap(),
        dj["parameters"]["r"]["value"].as_f64().unwrap(),
        1e-4,
        1e-4,
        "krylov r_hat vs dense r_hat",
    );
    assert_close(
        kj["pois"]["r"]["error"].as_f64().unwrap(),
        dj["parameters"]["r"]["error"].as_f64().unwrap(),
        1e-4,
        1e-3,
        "krylov r_err vs dense r_err",
    );

    // Also test `--fix` on krylov-fit
    let kfix_p = dir.path("krylov_fix.json");
    run_ok(
        &dir,
        &[
            "krylov-fit",
            &card,
            "--fix",
            "r=0",
            "--json",
            kfix_p.to_str().unwrap(),
        ],
    );
    let kfj = read_json(&kfix_p);
    assert_eq!(kfj["converged"], true);
    assert_eq!(kfj["fixed"]["r"], 0.0);

    // 2. `global-impacts` dense vs `--krylov` with custom TOML `--groups`
    let groups_toml = dir.write(
        "groups.toml",
        r#"
[[group]]
name = "exp_syst"
members = ["lumi", "jes", "res"]

[[group]]
name = "bkg_syst"
members = ["bnorm"]
"#,
    );
    let gi_dense_p = dir.path("gi_dense.json");
    let gi_krylov_p = dir.path("gi_krylov.json");

    let (gi_stdout, _) = run_ok(
        &dir,
        &[
            "global-impacts",
            &card,
            "--poi",
            "r",
            "--groups",
            groups_toml.to_str().unwrap(),
            "--mass",
            "120",
            "--json",
            gi_dense_p.to_str().unwrap(),
        ],
    );
    assert!(
        gi_stdout.contains("Global-Observable Impacts on r:"),
        "{gi_stdout}"
    );
    assert!(gi_stdout.contains("exp_syst"), "{gi_stdout}");

    run_ok(
        &dir,
        &[
            "global-impacts",
            &card,
            "--poi",
            "r",
            "--groups",
            groups_toml.to_str().unwrap(),
            "--krylov",
            "--json",
            gi_krylov_p.to_str().unwrap(),
        ],
    );

    let gd = read_json(&gi_dense_p);
    let gk = read_json(&gi_krylov_p);
    assert_eq!(gd["method"], "global_observable");
    assert!(gd["closure_residual"].as_f64().unwrap() < 1e-6);
    assert!(gk["closure_residual"].as_f64().unwrap() < 1e-5);
    assert_close(
        gk["poi_error"].as_f64().unwrap(),
        gd["poi_error"].as_f64().unwrap(),
        1e-4,
        1e-3,
        "global-impacts poi_error krylov vs dense",
    );
    assert_close(
        gk["data_stat"].as_f64().unwrap(),
        gd["data_stat"].as_f64().unwrap(),
        1e-4,
        1e-3,
        "global-impacts data_stat krylov vs dense",
    );
    let group_names: Vec<&str> = gd["groups"]
        .as_array()
        .unwrap()
        .iter()
        .filter_map(|g| g["name"].as_str())
        .collect();
    assert!(group_names.contains(&"exp_syst"));
    assert!(group_names.contains(&"bkg_syst"));
    assert!(group_names.contains(&"autoMCStats"));
}

#[test]
fn native_hs3_export_import_patchset_and_simplified_sl1_sl2() {
    let dir = Scratch::new("native-hs3-sl");
    let card = input_card("counting.txt");

    // 1. `hs3`: datacard -> HS3 & pyhf export -> import + --fit + --limits
    // (counting.txt has gmN, so use a pure-lnN card for --to-pyhf per EXT-21)
    let hs3_file = dir.path("out.hs3.json");
    let pyhf_file = dir.path("out.pyhf.json");
    let rt_json = dir.path("rt.json");
    let pyhf_lnn_card = dir.write("pyhf_lnn.txt", SMALL_COUNTING_CARD);

    run_ok(
        &dir,
        &[
            "hs3",
            &card,
            "--name",
            "counting_demo",
            "--to-hs3",
            hs3_file.to_str().unwrap(),
        ],
    );
    run_ok(
        &dir,
        &[
            "hs3",
            pyhf_lnn_card.to_str().unwrap(),
            "--name",
            "lnn_demo",
            "--to-pyhf",
            pyhf_file.to_str().unwrap(),
        ],
    );
    assert!(hs3_file.is_file());
    assert!(pyhf_file.is_file());

    let (hs3_out, _) = run_ok(
        &dir,
        &[
            "hs3",
            hs3_file.to_str().unwrap(),
            "--fit",
            "--limits",
            "--json",
            rt_json.to_str().unwrap(),
        ],
    );
    assert!(hs3_out.contains("Loaded hs3 model"), "{hs3_out}");
    assert!(hs3_out.contains("Asymptotic CLs limits"), "{hs3_out}");
    let rt = read_json(&rt_json);
    assert_eq!(rt["source_kind"], "hs3");
    assert_eq!(rt["fit"]["converged"], true);
    assert!(rt["limits"]["obs"].as_f64().unwrap() > 0.0);

    // 2. `hs3` with pyhf bkgonly + multi-patch HEPData patchset (`--patch` + `--name`)
    let (bkg_s, ps_s) = sample_pyhf_bkgonly_and_patchset();
    let bkg_p = dir.write("bkgonly.json", bkg_s);
    let ps_p = dir.write("patchset.json", ps_s);
    let patched_json = dir.path("patched.json");
    let (patch_out, _) = run_ok(
        &dir,
        &[
            "hs3",
            bkg_p.to_str().unwrap(),
            "--patch",
            ps_p.to_str().unwrap(),
            "--name",
            "sig_m400",
            "--fit",
            "--limits",
            "--json",
            patched_json.to_str().unwrap(),
        ],
    );
    assert!(patch_out.contains("Loaded pyhf model"), "{patch_out}");
    let pj = read_json(&patched_json);
    assert_eq!(pj["poi"], "mu");
    assert_eq!(pj["fit"]["converged"], true);
    assert!(pj["limits"]["obs"].as_f64().unwrap() > 0.0);

    // 3. `simplified`: extract SLv2 JSON from datacard, then run SLv1 and SLv2 from saved JSON
    let sl_json = dir.path("sl_extracted.json");
    let (sl_out, _) = run_ok(
        &dir,
        &[
            "simplified",
            &card,
            "--toys",
            "600",
            "--seed",
            "42",
            "--mode",
            "sl2",
            "--fit",
            "--limits",
            "--significance",
            "--json",
            sl_json.to_str().unwrap(),
        ],
    );
    assert!(sl_out.contains("SimplifiedLikelihood (SLv2)"), "{sl_out}");
    assert!(sl_out.contains("SLv2 fit (converged)"), "{sl_out}");
    assert!(sl_out.contains("SLv2 asymptotic CLs limits"), "{sl_out}");
    assert!(sl_out.contains("SLv2 discovery significance"), "{sl_out}");

    let sl_val = read_json(&sl_json);
    assert_eq!(sl_val["format"], "cms-simplified-likelihood");
    assert_eq!(sl_val["version"], "SLv2");
    assert!(sl_val["third_moments"].is_array());
    assert!(sl_val["covariance"].is_array());
    assert!(sl_val["limits"]["obs"].as_f64().unwrap() > 0.0);

    // Reload extracted JSON directly in SLv1 mode
    let sl1_out_json = dir.path("sl1_reloaded.json");
    let (sl1_out, _) = run_ok(
        &dir,
        &[
            "simplified",
            sl_json.to_str().unwrap(),
            "--mode",
            "sl1",
            "--fit",
            "--limits",
            "--significance",
            "--json",
            sl1_out_json.to_str().unwrap(),
        ],
    );
    assert!(sl1_out.contains("SLv1 fit (converged)"), "{sl1_out}");
    let sl1_val = read_json(&sl1_out_json);
    assert_eq!(sl1_val["mode"], "SLv1");
    assert_eq!(sl1_val["fit"]["converged"], true);
    assert!(sl1_val["significance"]["significance"]
        .as_f64()
        .unwrap()
        .is_finite());
}

// ============================================================================
// 3. Flagship Native CLI Commands (`bayesian`, `ccc`, `html-report`, `prune-card`, `gof --algo`)
// ============================================================================

#[test]
fn native_bayesian_and_ccc_commands() {
    let dir = Scratch::new("native-bayesian-ccc");
    let small = dir.write("small.txt", SMALL_COUNTING_CARD);
    let small_s = small.to_str().unwrap();

    // 1. bayesian: simple (flat + jeffreys/hpd), toymc (central), hmc (+ --chains-json), mcmc
    let j_simple = dir.path("b_simple.json");
    run_ok(
        &dir,
        &[
            "bayesian",
            small_s,
            "--method",
            "simple",
            "--prior",
            "flat",
            "--interval",
            "upper",
            "--cl",
            "0.95",
            "--r-min",
            "0",
            "--r-max",
            "15",
            "--json",
            j_simple.to_str().unwrap(),
        ],
    );
    let bs = read_json(&j_simple);
    assert_eq!(bs["method"], "BayesianSimple");
    assert_eq!(bs["prior"], "flat");
    assert_eq!(bs["interval_kind"], "upper_limit");
    assert_eq!(bs["lower"], 0.0);
    let simple_up = bs["upper"].as_f64().unwrap();
    assert!(simple_up > 1.0 && simple_up < 6.0);

    let j_hpd = dir.path("b_hpd.json");
    run_ok(
        &dir,
        &[
            "bayesian",
            small_s,
            "--method",
            "simple",
            "--prior",
            "jeffreys",
            "--interval",
            "hpd",
            "--cl",
            "0.68",
            "--r-min",
            "0",
            "--r-max",
            "15",
            "--json",
            j_hpd.to_str().unwrap(),
        ],
    );
    let bh = read_json(&j_hpd);
    assert_eq!(bh["prior"], "jeffreys");
    assert_eq!(bh["interval_kind"], "shortest_hpd");
    assert!(bh["upper"].as_f64().unwrap() > bh["lower"].as_f64().unwrap());

    let j_toymc = dir.path("b_toymc.json");
    run_ok(
        &dir,
        &[
            "bayesian",
            small_s,
            "--method",
            "toymc",
            "--interval",
            "central",
            "--cl",
            "0.68",
            "--toys",
            "400",
            "--seed",
            "11",
            "--r-min",
            "0",
            "--r-max",
            "15",
            "--json",
            j_toymc.to_str().unwrap(),
        ],
    );
    let bmc = read_json(&j_toymc);
    assert_eq!(bmc["method"], "BayesianToyMC");
    assert_eq!(bmc["interval_kind"], "central");

    let j_hmc = dir.path("b_hmc.json");
    let j_chains = dir.path("b_chains.json");
    run_ok(
        &dir,
        &[
            "bayesian",
            small_s,
            "--method",
            "hmc",
            "--prior",
            "flat",
            "--interval",
            "upper",
            "--cl",
            "0.95",
            "--chains",
            "2",
            "--samples",
            "300",
            "--burn-in",
            "100",
            "--seed",
            "42",
            "--r-min",
            "0",
            "--r-max",
            "15",
            "--json",
            j_hmc.to_str().unwrap(),
            "--chains-json",
            j_chains.to_str().unwrap(),
        ],
    );
    let bhmc = read_json(&j_hmc);
    assert_eq!(bhmc["proposal"], "preconditioned_hmc");
    assert_close(
        bhmc["upper"].as_f64().unwrap(),
        simple_up,
        0.15,
        0.12,
        "native HMC upper vs simple",
    );
    let chj = read_json(&j_chains);
    assert_eq!(chj["chains"].as_array().unwrap().len(), 2);

    // --chains-json with --method simple must fail clearly
    let err = run_err(
        &dir,
        &[
            "bayesian",
            small_s,
            "--method",
            "simple",
            "--chains-json",
            dir.path("bad.json").to_str().unwrap(),
        ],
    );
    assert!(err.contains("--chains-json"), "{err}");

    // 2. native `ccc`
    let mcard = dir.write("multi.txt", &multi_channel_card(30.0, 31.0, 55.0));
    let ccc_json = dir.path("ccc.json");
    let (ccc_out, _) = run_ok(
        &dir,
        &[
            "ccc",
            mcard.to_str().unwrap(),
            "--group",
            "grpA=chA*",
            "--group",
            "grpB=chB*",
            "--r-min",
            "-5",
            "--r-max",
            "10",
            "--json",
            ccc_json.to_str().unwrap(),
        ],
    );
    assert!(
        ccc_out.contains("--- ChannelCompatibilityCheck ---"),
        "{ccc_out}"
    );
    let cj = read_json(&ccc_json);
    assert_eq!(cj["ndof"], 1);
    assert_eq!(cj["channels"].as_array().unwrap().len(), 2);
    assert!(cj["chi2"].as_f64().unwrap() > 1.0);
    assert!(cj["p_value"].as_f64().unwrap() < 0.5);

    // `ccc` with `--fixed-r`
    let ccc_fix_json = dir.path("ccc_fix.json");
    run_ok(
        &dir,
        &[
            "ccc",
            mcard.to_str().unwrap(),
            "--fixed-r",
            "1.0",
            "--json",
            ccc_fix_json.to_str().unwrap(),
        ],
    );
    let cfj = read_json(&ccc_fix_json);
    assert_eq!(cfj["nominal_fixed"], true);
    assert_eq!(cfj["ndof"], 3);
}

#[test]
fn native_html_report_prune_card_and_gof_ks_ad() {
    let dir = Scratch::new("native-html-prune-gof");
    let counting = input_card("counting.txt");
    let shape_plain = input_card("shape_plain.txt");

    // 1. `html-report` across all three modes: report, datacard, covariance
    for (mode, file, needle) in [
        ("report", "report.html", "Wave 4 Dashboard"),
        ("datacard", "datacard.html", "DATACARD_DATA"),
        ("covariance", "cov.html", "COV_DATA"),
    ] {
        let out_p = dir.path(file);
        let (stdout, _) = run_ok(
            &dir,
            &[
                "html-report",
                &counting,
                "--out",
                out_p.to_str().unwrap(),
                "--mode",
                mode,
                "--title",
                "Wave 4 Dashboard",
                "--mass",
                "120",
            ],
        );
        assert!(stdout.contains("wrote "), "{stdout}");
        let html = std::fs::read_to_string(&out_p).unwrap();
        assert!(html.starts_with("<!DOCTYPE html>"), "{mode}");
        assert!(html.contains(needle), "{mode}: missing {needle}");
        assert!(
            !html.contains("https://cdn") && !html.contains("http://cdn"),
            "{mode}: must be zero-CDN offline HTML"
        );
    }

    // 2. `prune-card`: drops tiny lnN + zero-rate bkg, writes pruned card + CSV + JSON
    let noisy_card = "\
imax 2
jmax 2
kmax 2
---
bin ch1 ch2
observation 25 30
---
bin     ch1 ch1 ch1   ch2 ch2 ch2
process sig bkg empty sig bkg empty
process 0   1   2     0   1   2
rate    5   20  0     4   25  0
---
tiny lnN 1.001 1.002 -     1.001 -     -
real lnN 1.05  1.10  1.05  1.05  1.10  1.05
";
    let ncard_p = dir.write("noisy.txt", noisy_card);
    let pruned_p = dir.path("pruned.txt");
    let csv_p = dir.path("pruned.csv");
    let json_p = dir.path("pruned.json");

    let (prune_out, _) = run_ok(
        &dir,
        &[
            "prune-card",
            ncard_p.to_str().unwrap(),
            "--out",
            pruned_p.to_str().unwrap(),
            "--min-lnn",
            "0.005",
            "--drop-zero-bkg",
            "--csv",
            csv_p.to_str().unwrap(),
            "--json",
            json_p.to_str().unwrap(),
        ],
    );
    assert!(prune_out.contains("PruneReport:"), "{prune_out}");
    assert!(prune_out.contains("tiny"), "{prune_out}");
    assert!(prune_out.contains("empty"), "{prune_out}");

    let parsed_pruned = hep_combine::read(pruned_p.to_str().unwrap()).unwrap();
    assert_eq!(parsed_pruned.lognormals.len(), 1);
    assert_eq!(parsed_pruned.lognormals[0].name, "real");
    assert!(!parsed_pruned.processes().contains(&"empty"));

    let csv_text = std::fs::read_to_string(&csv_p).unwrap();
    assert!(csv_text.lines().count() >= 5, "{csv_text}");
    let rec_json = read_json(&json_p);
    assert_eq!(rec_json.as_array().unwrap().len(), 4);

    // 3. `gof --algo ks` and `gof --algo ad`
    for (algo, canon) in [("ks", "KS"), ("ad", "AD")] {
        let gof_json = dir.path(&format!("gof_{algo}.json"));
        #[cfg_attr(not(feature = "plots"), allow(unused_mut))]
        let mut cmd_args = vec![
            "gof",
            &shape_plain,
            "--algo",
            algo,
            "--toys",
            "15",
            "--seed",
            "7",
            "--mass",
            "125",
            "--json",
            gof_json.to_str().unwrap(),
        ];
        #[cfg(feature = "plots")]
        let plot_path = dir.path(&format!("gof_{algo}.svg"));
        #[cfg(feature = "plots")]
        {
            cmd_args.push("--plot");
            cmd_args.push(plot_path.to_str().unwrap());
        }
        let (stdout, _) = run_ok(&dir, &cmd_args);
        assert!(stdout.contains(canon), "{stdout}");
        let gj = read_json(&gof_json);
        assert_eq!(gj["algo"], canon);
        assert_eq!(gj["n_toys"], 15);
        let p_val = gj["p"].as_f64().unwrap();
        assert!((0.0..=1.0).contains(&p_val), "p={p_val}");
        assert!(gj["channel_p_values"].is_object());
        // Must also round-trip through GofSummary::read_json!
        let summary = hep_combine::zscore::GofSummary::read_json(&gof_json, Some("125")).unwrap();
        assert_eq!(summary.algo, canon);
        assert_eq!(summary.toys.len(), 15);
        #[cfg(feature = "plots")]
        assert!(std::fs::read_to_string(&plot_path)
            .unwrap()
            .contains("<svg"));
    }
}
