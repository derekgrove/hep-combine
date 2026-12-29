//! Round 2 Closure Sprint regression & oracle suite for Combine front-end honesty, `HybridNew`
//! uncertainty, Bayesian contracts, `ChannelCompatibilityCheck`, `--X-rtd`, bounds safety, and
//! `REV-STAT-03` parity (`EXT-28`, `EXT-29`, `EXT-30`, `EXT-31`, `EXT-32`, `EXT-37`, `EXT-39`,
//! `EXT-40`, `EXT-42`, `EXT-43.1/.13/.14`, `REV-STAT-03`).

use std::path::PathBuf;
use std::process::{Command, Output};
use std::sync::atomic::{AtomicUsize, Ordering};

use hep_combine::bayesian::{
    self, BayesianOptions, IntervalKind, McmcOptions, PriorKind, ProposalKind,
};
use hep_combine::{datacard, model, quiet};
use hep_root::columns::Kind;
use hep_root::{LocalFile, RootFile};

const BIN: &str = env!("CARGO_BIN_EXE_hep-combine");
static SEQ: AtomicUsize = AtomicUsize::new(0);

struct Scratch(PathBuf);

impl Scratch {
    fn new(name: &str) -> Self {
        let id = SEQ.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "hep-combine-r2-fb-{}-{id}-{name}",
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
        "command failed ({args:?}, status={:?}):\nstdout:\n{stdout}\nstderr:\n{stderr}",
        out.status.code()
    );
    (stdout, stderr)
}

fn run_fail_clean(dir: &Scratch, args: &[&str]) -> (i32, String, String) {
    let out = run_bin(dir, args);
    let stdout = String::from_utf8_lossy(&out.stdout).into_owned();
    let stderr = String::from_utf8_lossy(&out.stderr).into_owned();
    let code = out.status.code().unwrap_or(-1);
    assert!(
        !out.status.success(),
        "expected failure for {args:?}, but succeeded!\nstdout:\n{stdout}\nstderr:\n{stderr}"
    );
    assert_ne!(
        code, 101,
        "command PANICKED (exit 101) for {args:?}!\nstdout:\n{stdout}\nstderr:\n{stderr}"
    );
    assert!(
        !stderr.contains("panicked at"),
        "panic message in stderr for {args:?}:\n{stderr}"
    );
    (code, stdout, stderr)
}

fn column_f64(file: &RootFile<LocalFile>, tree_name: &str, branch: &str) -> Vec<f64> {
    let t = file
        .tree(tree_name)
        .unwrap_or_else(|e| panic!("tree {tree_name}: {e}"));
    let b = t
        .branch(branch)
        .unwrap_or_else(|| panic!("{tree_name} has no branch {branch}"));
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
        other => panic!("unexpected column kind {other:?} for {tree_name}/{branch}"),
    }
}

fn build_model(card_text: &str) -> model::Model {
    let card = datacard::parse("inline.txt", card_text).expect("parse card");
    model::Model::new(&card, None).expect("build model")
}

// ============================================================================
// Embedded audit repro datacards (self-contained so tests work in clean checkouts)
// ============================================================================

const F7_TWOMIN: &str = "\
imax 2
jmax 1
kmax *
---
bin A B
observation 5 10
---
bin A A B B
process sig bkg sig bkg
process 0 1 0 1
rate 1 2 0 10
---
lumi lnN 1.02 1.02 - 1.02
wb rateParam B bkg (1+(@0*(@0-4))*(@0*(@0-4))/16) r
";

const F2_CLIFF: &str = "\
imax 1
jmax 1
kmax *
---
bin ch
observation 0
---
bin ch ch
process sig bkg
process 0 1
rate 1 10
---
alpha param 0.0 1.0 [-5,5]
cl rateParam ch bkg (1-@0) alpha
";

const F2_CLIFF_2BIN: &str = "\
imax 2
jmax 1
kmax *
---
bin ch1 ch2
observation 0 0
---
bin ch1 ch1 ch2 ch2
process sig bkg sig bkg
process 0 1 0 1
rate 1 10 1 10
---
alpha param 0.0 1.0 [-5,5]
cl1 rateParam ch1 bkg (1-@0) alpha
cl2 rateParam ch2 bkg (1-@0) alpha
";

const F5_COUNT: &str = "\
imax 1
jmax 1
kmax *
---
bin ch
observation 8
---
bin ch ch
process sig bkg
process 0 1
rate 5 0.001
---
lumi lnN 1.02 1.02
";

const C100_80: &str = "\
imax 1
jmax 1
kmax *
---
bin ch
observation 100
---
bin ch ch
process sig bkg
process 0 1
rate 1 80
---
";

const C10_5_LNN: &str = "\
imax 1
jmax 1
kmax *
---
bin ch
observation 10
---
bin ch ch
process sig bkg
process 0 1
rate 1 5
---
bunc lnN - 1.3
";

const C0_3: &str = "\
imax 1
jmax 1
kmax *
---
bin ch
observation 0
---
bin ch ch
process sig bkg
process 0 1
rate 1 3
---
";

const CCC1F: &str = "\
imax 3
jmax 1
kmax 3
shapes * * FAKE
bin chA chB chC
observation 22 9 17
bin chA chA chB chB chC chC
process sig bkg sig bkg sig bkg
process 0 1 0 1 0 1
rate 5 10 6 12 4 8
lumi lnN 1.05 1.05 1.05 1.05 1.05 1.05
bkgA lnN - 1.10 - - - -
bkgBC lnN - - - 1.08 - 1.12
";

const CCC3F: &str = "\
imax 3
jmax 1
kmax 2
shapes * * FAKE
bin chA chB chC
observation 22 19 30
bin chA chA chB chB chC chC
process sig bkg sig bkg sig bkg
process 0 1 0 1 0 1
rate 5 10 6 12 0.01 25
lumi lnN 1.05 1.05 1.05 1.05 1.05 1.05
bkgall lnN - 1.10 - 1.10 - 1.10
";

const CCC5F: &str = "\
imax 4
jmax 1
kmax 2
shapes * * FAKE
bin ee_1 ee_2 mm_1 mm_2
observation 20 14 25 9
bin ee_1 ee_1 ee_2 ee_2 mm_1 mm_1 mm_2 mm_2
process sig bkg sig bkg sig bkg sig bkg
process 0 1 0 1 0 1 0 1
rate 4 12 3 9 6 14 2 8
lumi lnN 1.05 1.05 1.05 1.05 1.05 1.05 1.05 1.05
bkgsys lnN - 1.10 - 1.10 - 1.10 - 1.10
";

const COUNT_PMU: &str = "\
imax 1
jmax 1
kmax 1
bin ch
observation 12
bin ch ch
process sig bkg
process 0 1
rate 3.0 5.0
bkgsys lnN - 1.10
";

const TWO_CHANNEL_MULTIBIN: &str = "\
imax 4
jmax 1
kmax 1
bin chA_b1 chA_b2 chB_b1 chB_b2
observation 14 8 11 19
bin chA_b1 chA_b1 chA_b2 chA_b2 chB_b1 chB_b1 chB_b2 chB_b2
process sig bkg sig bkg sig bkg sig bkg
process 0 1 0 1 0 1 0 1
rate 4 10 2 6 3 8 5 14
lumi lnN 1.05 1.05 1.05 1.05 1.05 1.05 1.05 1.05
";

// ============================================================================
// 1. EXT-28: 1-POI MultiDimFit --algo grid unclamped negative deltaNLL
// ============================================================================

#[test]
fn ext28_multidimfit_1poi_grid_unclamped_negative_deltanll() {
    let dir = Scratch::new("ext28-f7");
    let card = dir.write("F7_twomin.txt", F7_TWOMIN);
    let card_s = card.to_str().unwrap();

    let (_stdout, stderr) = run_ok(
        &dir,
        &[
            "combine",
            "-M",
            "MultiDimFit",
            "--algo",
            "grid",
            "--points",
            "21",
            "-d",
            card_s,
            "-n",
            ".f7",
        ],
    );

    let f = dir.open("hepCombine.f7.MultiDimFit.mH120.root");
    let rs = column_f64(&f, "limit", "r");
    let dnlls = column_f64(&f, "limit", "deltaNLL");
    assert_eq!(rs.len(), 22, "best-fit row + 21 grid points");
    assert_eq!(dnlls.len(), 22);

    // Best-fit row is 0.0; deeper secondary minimum around r ~ 4.2857 must have negative deltaNLL
    // (Combine gives -0.72320 near r=3.3333 and -0.94619 near r=4.2857; NEVER clamped to 0.0!).
    let min_dnll = dnlls.iter().copied().fold(f64::INFINITY, f64::min);
    assert!(
        min_dnll < -0.9,
        "expected unclamped negative deltaNLL near -0.946, got min_dnll = {min_dnll} (dnlls = {dnlls:?})"
    );

    // Check the specific grid points around r = 3.2857..3.4286 and r = 4.14..4.43.
    let mut found_deep_4 = false;
    let mut found_neg_3 = false;
    for (&r_v, &d_v) in rs.iter().skip(1).zip(dnlls.iter().skip(1)) {
        if (r_v - 4.2857).abs() < 0.2 && d_v < -0.90 && d_v > -1.05 {
            found_deep_4 = true;
        }
        if (r_v - 3.3333).abs() < 0.25 && d_v < -0.55 {
            found_neg_3 = true;
        }
    }
    assert!(
        found_deep_4 && found_neg_3,
        "expected negative deltaNLL basin near r~3.33 and r~4.29; points: {:?}",
        rs.iter()
            .skip(1)
            .zip(dnlls.iter().skip(1))
            .collect::<Vec<_>>()
    );
    assert!(
        stderr.to_ascii_lowercase().contains("warning")
            && stderr.contains("dropped below the reported global minimum"),
        "expected stderr warning naming deeper minimum, got:\n{stderr}"
    );
}

// ============================================================================
// 2. EXT-29 / EXT-42: Failing-card matrix across ALL 12 Combine methods + MCMC zero posterior
// ============================================================================

#[test]
fn ext29_ext42_failing_card_matrix_all_12_methods() {
    let dir = Scratch::new("ext29-matrix");
    let cliff = dir.write("F2_cliff.txt", F2_CLIFF);
    let cliff_s = cliff.to_str().unwrap();
    let cliff2 = dir.write("F2_cliff2.txt", F2_CLIFF_2BIN);
    let cliff2_s = cliff2.to_str().unwrap();

    let cases: Vec<(&str, Vec<&str>)> = vec![
        (
            "AsymptoticLimits",
            vec![
                "combine",
                "-M",
                "AsymptoticLimits",
                "-d",
                cliff_s,
                "-n",
                ".asym",
            ],
        ),
        (
            "Significance",
            vec!["combine", "-M", "Significance", "-d", cliff_s, "-n", ".sig"],
        ),
        (
            "FitDiagnostics",
            vec![
                "combine",
                "-M",
                "FitDiagnostics",
                "-d",
                cliff_s,
                "-n",
                ".fd",
            ],
        ),
        (
            "MultiDimFit none",
            vec!["combine", "-M", "MultiDimFit", "-d", cliff_s, "-n", ".mdf"],
        ),
        (
            "MultiDimFit singles",
            vec![
                "combine",
                "-M",
                "MultiDimFit",
                "--algo",
                "singles",
                "-d",
                cliff_s,
                "-n",
                ".mdfs",
            ],
        ),
        (
            "GoodnessOfFit saturated",
            vec![
                "combine",
                "-M",
                "GoodnessOfFit",
                "--algo",
                "saturated",
                "-d",
                cliff_s,
                "-n",
                ".gofsat",
            ],
        ),
        (
            "GoodnessOfFit KS (1-bin cliff)",
            vec![
                "combine",
                "-M",
                "GoodnessOfFit",
                "--algo",
                "KS",
                "-d",
                cliff_s,
                "-n",
                ".gofks1",
            ],
        ),
        (
            "GoodnessOfFit KS (2-bin cliff)",
            vec![
                "combine",
                "-M",
                "GoodnessOfFit",
                "--algo",
                "KS",
                "-d",
                cliff2_s,
                "-n",
                ".gofks2",
            ],
        ),
        (
            "GoodnessOfFit AD (2-bin cliff)",
            vec![
                "combine",
                "-M",
                "GoodnessOfFit",
                "--algo",
                "AD",
                "-d",
                cliff2_s,
                "-n",
                ".gofad2",
            ],
        ),
        (
            "ChannelCompatibilityCheck",
            vec![
                "combine",
                "-M",
                "ChannelCompatibilityCheck",
                "-d",
                cliff2_s,
                "-n",
                ".ccc",
            ],
        ),
        (
            "HybridNew search",
            vec![
                "combine",
                "-M",
                "HybridNew",
                "-d",
                cliff_s,
                "--LHCmode",
                "LHC-limits",
                "-T",
                "20",
                "-s",
                "1",
                "-n",
                ".hn",
            ],
        ),
        (
            "HybridNew singlePoint",
            vec![
                "combine",
                "-M",
                "HybridNew",
                "-d",
                cliff_s,
                "--LHCmode",
                "LHC-limits",
                "--singlePoint",
                "1",
                "-T",
                "20",
                "-s",
                "1",
                "-n",
                ".hnsp",
            ],
        ),
        (
            "FeldmanCousins singlePoint",
            vec![
                "combine",
                "-M",
                "FeldmanCousins",
                "-d",
                cliff_s,
                "--singlePoint",
                "1",
                "-T",
                "20",
                "-s",
                "1",
                "-n",
                ".fc",
            ],
        ),
        (
            "BayesianSimple",
            vec![
                "combine",
                "-M",
                "BayesianSimple",
                "-d",
                cliff_s,
                "-n",
                ".bs",
            ],
        ),
        (
            "BayesianToyMC",
            vec![
                "combine",
                "-M",
                "BayesianToyMC",
                "-d",
                cliff_s,
                "-i",
                "200",
                "-s",
                "1",
                "-n",
                ".bt",
            ],
        ),
        (
            "MarkovChainMC",
            vec![
                "combine",
                "-M",
                "MarkovChainMC",
                "-d",
                cliff_s,
                "-i",
                "200",
                "--tries",
                "2",
                "-s",
                "1",
                "-n",
                ".mcmc",
            ],
        ),
        (
            "GenerateOnly -t 2",
            vec![
                "combine",
                "-M",
                "GenerateOnly",
                "-d",
                cliff_s,
                "-t",
                "2",
                "-s",
                "1",
                "-n",
                ".gen",
            ],
        ),
        (
            "GenerateOnly -t 2 --toysFrequentist",
            vec![
                "combine",
                "-M",
                "GenerateOnly",
                "-d",
                cliff_s,
                "-t",
                "2",
                "--toysFrequentist",
                "-s",
                "1",
                "-n",
                ".genf",
            ],
        ),
    ];

    for (label, args) in cases {
        let (_code, _stdout, stderr) = run_fail_clean(&dir, &args);
        assert!(
            stderr.to_ascii_lowercase().contains("warning")
                || stderr.to_ascii_lowercase().contains("did not converge"),
            "[{label}] expected fit-quality warning on stderr, got:\n{stderr}"
        );
    }

    // Zero-variance / constant-chain `split_rhat_and_ess` (`EXT-29`): MUST return (NaN, 0.0),
    // NEVER (1.0, 4000)!
    let (rhat_const, ess_const) =
        bayesian::split_rhat_and_ess(&[vec![-5.5; 1000], vec![-5.5; 1000]]);
    assert!(
        rhat_const.is_nan(),
        "constant chain split_rhat must be NaN, got {rhat_const}"
    );
    assert_eq!(
        ess_const, 0.0,
        "constant chain ESS must be 0.0, got {ess_const}"
    );

    // Zero-posterior MarkovChainMC (`F5_count.txt --rMin -10 --rMax -1`): library API & CLI
    let f5_model = build_model(F5_COUNT);
    let mcmc_opts = McmcOptions {
        r_min: -10.0,
        r_max: -1.0,
        n_chains: 2,
        n_samples: 200,
        burn_in: 50,
        proposal: ProposalKind::PreconditionedHmc,
        seed: 1,
        ..McmcOptions::default()
    };
    let mcmc_res = bayesian::markov_chain_mc(&f5_model, &mcmc_opts, &quiet).unwrap();
    assert_eq!(mcmc_res.acceptance_rate, 0.0);
    assert!(
        mcmc_res.split_rhat.is_nan(),
        "zero-posterior split_rhat must be NaN, got {}",
        mcmc_res.split_rhat
    );
    assert_eq!(mcmc_res.ess, 0.0);

    let f5_path = dir.write("F5_count.txt", F5_COUNT);
    let (_code, stdout_z, stderr_z) = run_fail_clean(
        &dir,
        &[
            "combine",
            "-M",
            "MarkovChainMC",
            "-d",
            f5_path.to_str().unwrap(),
            "--rMin",
            "-10",
            "--rMax",
            "-1",
            "-i",
            "200",
            "--tries",
            "2",
            "-s",
            "1",
            "-n",
            ".zero",
        ],
    );
    assert!(
        !stdout_z.contains("Limit: r <"),
        "zero-posterior MCMC must NOT print a fake limit:\n{stdout_z}"
    );
    assert!(
        stderr_z.contains("accept = 0.000")
            && stderr_z.contains("ESS = 0")
            && stderr_z.to_ascii_lowercase().contains("nan"),
        "zero-posterior MCMC stderr must report NaN Rhat, ESS=0, accept=0.000:\n{stderr_z}"
    );
}

// ============================================================================
// 3. EXT-30: HybridNew limit uncertainty from local CLs slope (NOT 1e-7 bracket)
// ============================================================================

#[test]
fn ext30_hybrid_new_limit_uncertainty_from_cls_slope() {
    let dir = Scratch::new("ext30-hn");
    let card = dir.write("F5_count.txt", F5_COUNT);
    let card_s = card.to_str().unwrap();

    for seed in ["1", "2"] {
        let tag = format!(".hn{seed}");
        let (_stdout, _stderr) = run_ok(
            &dir,
            &[
                "combine",
                "-M",
                "HybridNew",
                "-d",
                card_s,
                "--LHCmode",
                "LHC-limits",
                "-T",
                "50",
                "--rRelAcc",
                "0.2",
                "-s",
                seed,
                "-n",
                &tag,
            ],
        );
        let f = dir.open(&format!("hepCombine{tag}.HybridNew.mH120.{seed}.root"));
        let lim = column_f64(&f, "limit", "limit")[0];
        let err = column_f64(&f, "limit", "limitErr")[0];
        assert!(
            lim > 1.5 && lim < 4.5,
            "seed {seed}: unexpected HybridNew limit {lim}"
        );
        assert!(
            err > 0.01 && err < 0.6,
            "seed {seed}: HybridNew limitErr must reflect toy MC uncertainty (~0.04-0.15, NOT 1e-7), got {err}"
        );
    }
}

// ============================================================================
// 4. EXT-31 & EXT-43.13: Bayesian rMax auto-doubling, -i vs -t, log-uniform, MCMC limitErr
// ============================================================================

#[test]
fn ext31_bayesian_rmax_doubling_toymc_flags_and_mcmc_err() {
    let dir = Scratch::new("ext31-bayes");
    let c100 = dir.write("c100_80.txt", C100_80);
    let c100_s = c100.to_str().unwrap();
    let c10 = dir.write("c10_5_lnN.txt", C10_5_LNN);
    let c10_s = c10.to_str().unwrap();

    // (a) BayesianSimple auto-doubles rMax on c100_80.txt -> ~38.1509 (NOT 19.4223)
    let (_out_auto, err_auto) = run_ok(
        &dir,
        &[
            "combine",
            "-M",
            "BayesianSimple",
            "-d",
            c100_s,
            "-n",
            ".auto",
        ],
    );
    let lim_auto = column_f64(
        &dir.open("hepCombine.auto.BayesianSimple.mH120.root"),
        "limit",
        "limit",
    )[0];
    assert!(
        (lim_auto - 38.1509).abs() < 0.05,
        "BayesianSimple auto-doubled limit = {lim_auto}, expected ~38.1509"
    );
    assert!(
        err_auto.contains("extending rMax"),
        "expected note on stderr when rMax is auto-extended, got:\n{err_auto}"
    );

    // Explicit `--rMax 20` is respected (no auto-doubling -> ~19.4223)
    let (_out_locked, err_locked) = run_ok(
        &dir,
        &[
            "combine",
            "-M",
            "BayesianSimple",
            "-d",
            c100_s,
            "--rMax",
            "20",
            "-n",
            ".locked",
        ],
    );
    let lim_locked = column_f64(
        &dir.open("hepCombine.locked.BayesianSimple.mH120.root"),
        "limit",
        "limit",
    )[0];
    assert!(
        (lim_locked - 19.4223).abs() < 0.05,
        "BayesianSimple locked --rMax 20 limit = {lim_locked}, expected ~19.4223"
    );
    assert!(
        !err_locked.contains("extending rMax"),
        "explicit --rMax must not auto-extend:\n{err_locked}"
    );

    // BayesianToyMC also auto-doubles rMax on c100_80.txt
    run_ok(
        &dir,
        &[
            "combine",
            "-M",
            "BayesianToyMC",
            "-d",
            c100_s,
            "-i",
            "500",
            "-s",
            "1",
            "-n",
            ".tmcauto",
        ],
    );
    let lim_tmc_auto = column_f64(
        &dir.open("hepCombine.tmcauto.BayesianToyMC.mH120.1.root"),
        "limit",
        "limit",
    )[0];
    assert!(
        (lim_tmc_auto - 38.1509).abs() < 0.25,
        "BayesianToyMC auto-doubled limit = {lim_tmc_auto}, expected ~38.15"
    );

    // (b) `-i` controls nuisance MC draws in BayesianToyMC (`-i 500` vs `-i 50000` genuinely differ)
    let (out_500, _) = run_ok(
        &dir,
        &[
            "combine",
            "-M",
            "BayesianToyMC",
            "-d",
            c10_s,
            "-i",
            "500",
            "-s",
            "1",
            "-n",
            ".i500",
        ],
    );
    let (out_50k, _) = run_ok(
        &dir,
        &[
            "combine",
            "-M",
            "BayesianToyMC",
            "-d",
            c10_s,
            "-i",
            "50000",
            "-s",
            "1",
            "-n",
            ".i50k",
        ],
    );
    assert!(out_500.contains("500 draws"), "{out_500}");
    assert!(out_50k.contains("50000 draws"), "{out_50k}");
    let f_500 = dir.open("hepCombine.i500.BayesianToyMC.mH120.1.root");
    let f_50k = dir.open("hepCombine.i50k.BayesianToyMC.mH120.1.root");
    let lim_500 = column_f64(&f_500, "limit", "limit")[0];
    let err_500 = column_f64(&f_500, "limit", "limitErr")[0];
    let lim_50k = column_f64(&f_50k, "limit", "limit")[0];
    let err_50k = column_f64(&f_50k, "limit", "limitErr")[0];
    assert!(err_500 > 0.0 && err_500.is_finite(), "err_500 = {err_500}");
    assert!(err_50k > 0.0 && err_50k.is_finite(), "err_50k = {err_50k}");
    assert!(
        (lim_500 - lim_50k).abs() > 1e-6 || err_50k < err_500,
        "-i 500 ({lim_500} +/- {err_500}) and -i 50000 ({lim_50k} +/- {err_50k}) must genuinely use different draw counts"
    );

    // `-t 3` generates 3 toy datasets and writes 3 rows with iToy = 1, 2, 3 (NOT 3 nuisance draws!)
    run_ok(
        &dir,
        &[
            "combine",
            "-M",
            "BayesianToyMC",
            "-d",
            c10_s,
            "-t",
            "3",
            "-i",
            "200",
            "-s",
            "7",
            "-n",
            ".toys3",
        ],
    );
    let f_toys = dir.open("hepCombine.toys3.BayesianToyMC.mH120.7.root");
    let lim_toys = column_f64(&f_toys, "limit", "limit");
    let itoy_toys = column_f64(&f_toys, "limit", "iToy");
    assert_eq!(lim_toys.len(), 3, "expected 3 toy rows, got {lim_toys:?}");
    assert_eq!(itoy_toys, vec![1.0, 2.0, 3.0]);
    assert!(lim_toys.iter().all(|v| v.is_finite() && *v > 0.0));

    // (b2 / EXT-43.13) LogUniform prior in bayesian_toy_mc matches exact analytical 1.04993
    let m_c0 = build_model(C0_3);
    let res_logu = bayesian::bayesian_toy_mc(
        &m_c0,
        &BayesianOptions {
            cl: 0.95,
            r_min: 0.01,
            r_max: 20.0,
            prior: PriorKind::LogUniform,
            interval: IntervalKind::UpperLimit,
            n_toys: 200,
            n_tries: 1,
            seed: 1,
            ..BayesianOptions::default()
        },
        &quiet,
    )
    .expect("log-uniform toy MC");
    assert!(
        (res_logu.upper - 1.04993).abs() < 2e-3,
        "LogUniform BayesianToyMC upper = {}, expected 1.04993 (not biased 1.0010)",
        res_logu.upper
    );
    assert!(
        res_logu.limit_err > 0.0 && res_logu.limit_err.is_finite(),
        "LogUniform BayesianToyMC must report finite positive error, got {}",
        res_logu.limit_err
    );

    // (c) MarkovChainMC writes real non-zero limitErr into `limit` tree
    let (out_mcmc, err_mcmc) = run_ok(
        &dir,
        &[
            "combine",
            "-M",
            "MarkovChainMC",
            "-d",
            c10_s,
            "-i",
            "600",
            "--tries",
            "2",
            "--proposal",
            "hmc",
            "-s",
            "42",
            "-n",
            ".mcmcerr",
        ],
    );
    assert!(out_mcmc.contains("+/-"), "{out_mcmc}");
    assert!(err_mcmc.contains("--tries 2"), "{err_mcmc}");
    let f_mcmc = dir.open("hepCombine.mcmcerr.MarkovChainMC.mH120.42.root");
    let mcmc_err = column_f64(&f_mcmc, "limit", "limitErr")[0];
    assert!(
        mcmc_err > 0.0 && mcmc_err.is_finite(),
        "MarkovChainMC limitErr must be > 0 (NOT 0.0), got {mcmc_err}"
    );
}

// ============================================================================
// 5. EXT-32: ChannelCompatibilityCheck default bounds, --group NAME=MIN,MAX, zero-match, ndof
// ============================================================================

#[test]
fn ext32_ccc_default_bounds_group_ranges_zero_match_and_ndof() {
    let dir = Scratch::new("ext32-ccc");
    let c1 = dir.write("ccc1f.txt", CCC1F);
    let c3 = dir.write("ccc3f.txt", CCC3F);
    let c5 = dir.write("ccc5f.txt", CCC5F);

    // (a) Default bounds use model's POI range [0, 20] -> chB = 0.0000, Chi2 = 9.1115 (Combine: 9.11151)
    let (out1, _) = run_ok(
        &dir,
        &[
            "combine",
            "-M",
            "ChannelCompatibilityCheck",
            "-d",
            c1.to_str().unwrap(),
            "-n",
            ".c1def",
        ],
    );
    assert!(
        out1.contains("chB") && out1.contains("+0.0000"),
        "expected chB clamped at +0.0000 by default [0, 20]:\n{out1}"
    );
    let chi2_1 = column_f64(
        &dir.open("hepCombine.c1def.ChannelCompatibilityCheck.mH120.root"),
        "limit",
        "limit",
    )[0];
    assert!(
        (chi2_1 - 9.11151).abs() < 5e-3,
        "ccc1f default chi2 = {chi2_1}, expected 9.11151 (NOT 9.8652)"
    );

    // Explicit `--rMin -5` allows negative chB -> Chi2 ≈ 9.8652
    let (out1_neg, _) = run_ok(
        &dir,
        &[
            "combine",
            "-M",
            "ChannelCompatibilityCheck",
            "-d",
            c1.to_str().unwrap(),
            "--rMin",
            "-5",
            "-n",
            ".c1neg",
        ],
    );
    assert!(out1_neg.contains("-0.5000"), "{out1_neg}");
    let chi2_1_neg = column_f64(
        &dir.open("hepCombine.c1neg.ChannelCompatibilityCheck.mH120.root"),
        "limit",
        "limit",
    )[0];
    assert!(
        (chi2_1_neg - 9.8652).abs() < 5e-3,
        "ccc1f --rMin -5 chi2 = {chi2_1_neg}, expected ~9.8652"
    );

    // (b) `--group NAME=MIN,MAX` and `-g` short alias on ccc5f.txt -> Chi2 ≈ 0.0644448 (NOT 0.1038)
    for (flag, tag) in [("--group", ".c5long"), ("-g", ".c5short")] {
        let (out5, _) = run_ok(
            &dir,
            &[
                "combine",
                "-M",
                "ChannelCompatibilityCheck",
                "-d",
                c5.to_str().unwrap(),
                flag,
                "ee=0,5",
                flag,
                "mm",
                "-n",
                tag,
            ],
        );
        assert!(
            out5.contains("ee") && out5.contains("mm") && out5.contains("ndof = 1"),
            "expected groups ee and mm with ndof = 1:\n{out5}"
        );
        let chi2_5 = column_f64(
            &dir.open(&format!(
                "hepCombine{tag}.ChannelCompatibilityCheck.mH120.root"
            )),
            "limit",
            "limit",
        )[0];
        assert!(
            (chi2_5 - 0.0644448).abs() < 5e-3,
            "ccc5f grouped chi2 = {chi2_5}, expected 0.0644448 (NOT 0.1038)"
        );
    }

    // Zero-match `--group` MUST return a clean non-zero error
    let (_code, _out, err_nomatch) = run_fail_clean(
        &dir,
        &[
            "combine",
            "-M",
            "ChannelCompatibilityCheck",
            "-d",
            c5.to_str().unwrap(),
            "--group",
            "nonexistent",
        ],
    );
    assert!(
        err_nomatch.contains("matched no signal channels"),
        "expected zero-match error, got:\n{err_nomatch}"
    );

    // (c) Uninformative channel (`chC` with sig = 0.01) excluded from `ndof` -> ndof = 1, p ≈ 0.2814
    let (out3, _) = run_ok(
        &dir,
        &[
            "combine",
            "-M",
            "ChannelCompatibilityCheck",
            "-d",
            c3.to_str().unwrap(),
            "-n",
            ".c3",
        ],
    );
    assert!(
        out3.contains("ndof = 1"),
        "expected uninformative chC excluded so ndof = 1:\n{out3}"
    );
    assert!(
        out3.contains("p-value = 0.28"),
        "expected p-value ~0.2814 with ndof = 1:\n{out3}"
    );
}

// ============================================================================
// 6. EXT-37: CLI bounds safety (zero exit-101 panics on negative/inverted ranges)
// ============================================================================

#[test]
fn ext37_bounds_safety_no_panic() {
    let dir = Scratch::new("ext37-bounds");
    let card = dir.write("F5_count.txt", F5_COUNT);
    let card_s = card.to_str().unwrap();

    let bad_cmds: Vec<Vec<&str>> = vec![
        vec![
            "combine",
            "-M",
            "AsymptoticLimits",
            "-d",
            card_s,
            "--rMin",
            "-10",
            "--rMax",
            "-1",
        ],
        vec![
            "combine",
            "-M",
            "AsymptoticLimits",
            "-d",
            card_s,
            "--run",
            "blind",
            "--rMin",
            "-10",
            "--rMax",
            "-1",
        ],
        vec![
            "combine",
            "-M",
            "AsymptoticLimits",
            "-d",
            card_s,
            "--run",
            "observed",
            "--rMin",
            "-10",
            "--rMax",
            "-1",
        ],
        vec![
            "combine",
            "-M",
            "AsymptoticLimits",
            "-d",
            card_s,
            "--rMin",
            "5",
            "--rMax",
            "2",
        ],
        vec![
            "combine",
            "-M",
            "HybridNew",
            "-d",
            card_s,
            "--LHCmode",
            "LHC-limits",
            "-T",
            "20",
            "--rMin",
            "-10",
            "--rMax",
            "-1",
        ],
        vec![
            "combine",
            "-M",
            "HybridNew",
            "-d",
            card_s,
            "--LHCmode",
            "LHC-limits",
            "--singlePoint",
            "1",
            "-T",
            "20",
            "--rMin",
            "-10",
            "--rMax",
            "-1",
        ],
    ];

    for args in bad_cmds {
        let (code, _stdout, stderr) = run_fail_clean(&dir, &args);
        assert_eq!(code, 1, "expected clean exit code 1 for {args:?}");
        assert!(
            stderr.to_ascii_lowercase().contains("rmax")
                || stderr.to_ascii_lowercase().contains("bounds")
                || stderr.to_ascii_lowercase().contains("range"),
            "expected helpful bounds diagnostic for {args:?}, got:\n{stderr}"
        );
    }
}

// ============================================================================
// 7. EXT-39, EXT-40, EXT-43.1 & EXT-43.14: warning filter, --X-rtd, GoF branches, banner
// ============================================================================

#[test]
fn ext39_ext40_ext43_x_rtd_gof_branches_and_banner() {
    let dir = Scratch::new("ext40-43");
    let card = dir.write("c10.txt", C10_5_LNN);
    let card_s = card.to_str().unwrap();
    let multi = dir.write("multi.txt", TWO_CHANNEL_MULTIBIN);
    let multi_s = multi.to_str().unwrap();

    // EXT-40: Unknown `--X-rtd FOO=0` rejected loudly
    let (_code, _out, err_foo) = run_fail_clean(
        &dir,
        &[
            "combine",
            "-M",
            "AsymptoticLimits",
            "-d",
            card_s,
            "--X-rtd",
            "FOO=0",
        ],
    );
    assert!(err_foo.contains("FOO=0"), "{err_foo}");

    // EXT-40: `GENTLE_LEE=1` rejected loudly, `GENTLE_LEE=0` accepted
    let (_code, _out, err_lee) = run_fail_clean(
        &dir,
        &[
            "combine",
            "-M",
            "AsymptoticLimits",
            "-d",
            card_s,
            "--X-rtd",
            "GENTLE_LEE=1",
        ],
    );
    assert!(err_lee.contains("GENTLE_LEE=1"), "{err_lee}");

    let (out_lee0, _) = run_ok(
        &dir,
        &[
            "combine",
            "-M",
            "Significance",
            "-d",
            card_s,
            "-n",
            ".lee0",
            "--X-rtd",
            "GENTLE_LEE=0",
        ],
    );
    // EXT-43.14: Banner accurately notes Combine v10.3.1 / v11.1.0 compatibility
    assert!(
        out_lee0.contains("Combine v10.3.1 / v11.1.0"),
        "expected updated compatibility banner, got:\n{out_lee0}"
    );

    // EXT-40: `FITTER_*` emits a clear no-op warning on stderr
    let (_out_fit, err_fit) = run_ok(
        &dir,
        &[
            "combine",
            "-M",
            "Significance",
            "-d",
            card_s,
            "-n",
            ".fitrtd",
            "--X-rtd",
            "FITTER_NEW_CROSSING_ALGO",
        ],
    );
    assert!(
        err_fit.contains("FITTER_NEW_CROSSING_ALGO") && err_fit.contains("no effect"),
        "expected FITTER_* no-op warning on stderr, got:\n{err_fit}"
    );

    // EXT-40: `longName=1` preserves main `hepCombine...root` and only adds mass tag to companion
    run_ok(
        &dir,
        &[
            "combine",
            "-M",
            "FitDiagnostics",
            "-d",
            card_s,
            "-n",
            ".lncheck",
            "-m",
            "125",
            "--X-rtd",
            "longName=1",
        ],
    );
    assert!(
        dir.path("hepCombine.lncheck.FitDiagnostics.mH125.root")
            .is_file(),
        "main hepCombine file must not be renamed by longName=1; files = {:?}",
        dir.files()
    );
    assert!(
        dir.path("hepFitDiagnostics.lncheck.mH125.root").is_file(),
        "companion hepFitDiagnostics file must carry mH125 tag under longName=1; files = {:?}",
        dir.files()
    );

    // EXT-43.1: GoodnessOfFit --algo KS and --algo AD write per-channel branches into `limit` tree
    for (algo, tag) in [("KS", ".ksbr"), ("AD", ".adbr")] {
        run_ok(
            &dir,
            &[
                "combine",
                "-M",
                "GoodnessOfFit",
                "--algo",
                algo,
                "-d",
                multi_s,
                "-n",
                tag,
            ],
        );
        let f = dir.open(&format!("hepCombine{tag}.GoodnessOfFit.mH120.root"));
        let tot = column_f64(&f, "limit", "limit")[0];
        let ch_a = column_f64(&f, "limit", "chA_b1")[0];
        assert!(tot.is_finite() && tot >= 0.0, "{algo} total = {tot}");
        assert!(ch_a.is_finite() && ch_a >= 0.0, "{algo} chA_b1 = {ch_a}");
    }

    // EXT-39: Lowercase `warning:` log lines (`asimov_binning_warnings`) are forwarded to stderr
    // by `hep-combine combine` (case-insensitive filter).
    let narrow_ws = r#"
[workspace]
name = "w_narrow_ext39"

[[observable]]
name = "mgg"
bounds = [100.0, 180.0]

[[parameter]]
name = "r"
initial = 1.0
bounds = [0.0, 10.0]
poi = true

[[parameter]]
name = "nbkg"
initial = 50.0
bounds = [5.0, 500.0]

[[parameter]]
name = "b_lam"
initial = -0.02
bounds = [-0.2, -0.0005]

[[parameter]]
name = "MH"
initial = 125.0
const = true

[[parameter]]
name = "sig_sigma"
initial = 0.4
const = true

[[function]]
name = "nsig_exp"
kind = "product"
factors = [10.0, "r"]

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
name = "model_s"
kind = "add"
pdfs = ["sig_pdf", "bkg_exp"]
coeffs = ["nsig_exp", "nbkg"]
extended = true

[[dataset]]
name = "data_obs"
columns = { mgg = [105.0, 112.0, 118.0, 124.8, 125.1, 130.0, 141.0, 155.0, 168.0, 175.0] }

[model]
pdf = "model_s"
data = "data_obs"
"#;
    let ws_path = dir.write("narrow_ext39.toml", narrow_ws);
    let (_out_ws, err_ws) = run_ok(
        &dir,
        &[
            "combine",
            "-M",
            "AsymptoticLimits",
            "--run",
            "blind",
            "-d",
            ws_path.to_str().unwrap(),
            "-n",
            ".ext39",
        ],
    );
    assert!(
        err_ws.to_ascii_lowercase().contains("warning:")
            && err_ws.contains("narrowest signal feature scale"),
        "expected lowercase asimov_binning_warnings forwarded to stderr (`EXT-39`), got:\n{err_ws}"
    );
}

// ============================================================================
// 8. REV-STAT-03: `--rule Pmu --cl 0.9` Combine strict vs safe/native parity
// ============================================================================

#[test]
fn rev_stat_03_pmu_cl09_strict_vs_safe_parity() {
    let dir = Scratch::new("rev-stat-03");
    let card = dir.write("count.txt", COUNT_PMU);
    let card_s = card.to_str().unwrap();

    // Strict Combine mode (default): Combine's upward sequential search gives 16.0% ≈ 0.5662
    // matching Combine `AsymptoticLimits.cc:436-437` (NOT non-monotone 0.2277).
    run_ok(
        &dir,
        &[
            "combine",
            "-M",
            "AsymptoticLimits",
            "--run",
            "blind",
            "--rule",
            "Pmu",
            "--cl",
            "0.9",
            "-d",
            card_s,
            "-n",
            ".strict",
        ],
    );
    let lim_strict = column_f64(
        &dir.open("hepCombine.strict.AsymptoticLimits.mH120.root"),
        "limit",
        "limit",
    );
    assert_eq!(lim_strict.len(), 5, "5 expected quantiles");
    assert!(
        (lim_strict[0] - 0.5662).abs() < 2e-3,
        "strict 2.5% = {}, expected ~0.5662",
        lim_strict[0]
    );
    assert!(
        (lim_strict[1] - 0.5662).abs() < 2e-3,
        "strict 16.0% = {}, expected ~0.5662 (matching Combine sequential search, NOT 0.2277)",
        lim_strict[1]
    );
    assert!(
        lim_strict.windows(2).all(|w| w[1] >= w[0] - 1e-9),
        "strict quantiles must be monotone: {lim_strict:?}"
    );

    // Safe / exact native mode (`--quirks safe`): exact `0.0` at -2sigma and `~0.2277` at -1sigma.
    run_ok(
        &dir,
        &[
            "combine",
            "-M",
            "AsymptoticLimits",
            "--quirks",
            "safe",
            "--run",
            "blind",
            "--rule",
            "Pmu",
            "--cl",
            "0.9",
            "-d",
            card_s,
            "-n",
            ".safe",
        ],
    );
    let lim_safe = column_f64(
        &dir.open("hepCombine.safe.AsymptoticLimits.mH120.root"),
        "limit",
        "limit",
    );
    assert_eq!(lim_safe.len(), 5, "5 expected quantiles");
    assert_eq!(lim_safe[0], 0.0, "safe 2.5% must be exact 0.0");
    assert!(
        (lim_safe[1] - 0.2277).abs() < 2e-3,
        "safe 16.0% = {}, expected exact ~0.2277",
        lim_safe[1]
    );
}
