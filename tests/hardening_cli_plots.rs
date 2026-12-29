//! v1.0.1 Hardening Sprint integration & regression tests for:
//! - `REV-UX-14`: top-level `--version` and `-V`
//! - `REV-UX-01`: `batch-script` creates `<out>/logs/` and marks worker scripts executable (`0o755` on Unix)
//! - `REV-PHYS-09.4`: `unfold` defaults `allow_negative = true` and accepts `--no-negative` / `--allow-negative`
//! - `REV-UX-04`: `--expected` / `--expectedFromGrid` / `--run expected` / `--run blind` blinding across ALL modes,
//!   plus `[MASKED]` tagging and chi2 exclusion in `diagnostics` and `FitDiagnostics`
//! - `REV-UX-10`: all 5 plotting bugs (`>60` arbitrary bins, non-SMS `ggH` signal filter, single-mass `limit_bands`
//!   with generic label, Gaussian-only normalized pull plots, non-occluded same-sided impact bars)
//! - `EXT-15`: Combine front-end fit-quality warnings on `stderr` and non-zero exit on unconverged fits,
//!   plus `[quirk Q003]` (`--rule Pmu`) and `[quirk Q012]` (`--floatOtherPOIs 1`)
//! - `REV-STAT-06.2`: GoF `saturated()` includes `constr` penalties, asymmetric `param` toy sampling, and
//!   multi-POI GoF fixes ALL POIs (`model.pois`)

#[cfg(feature = "plots")]
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::sync::atomic::{AtomicUsize, Ordering};

use hep_root::columns::Kind;
use hep_root::{LocalFile, RootFile};
use serde_json::Value;

static NEXT_ID: AtomicUsize = AtomicUsize::new(0);

struct Scratch(PathBuf);

impl Scratch {
    fn new(tag: &str) -> Self {
        let id = NEXT_ID.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "hep_combine_hardening_cli_{}_{}_{}",
            std::process::id(),
            id,
            tag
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
        RootFile::open(LocalFile::open(self.path(name)).unwrap()).unwrap()
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn bin() -> &'static str {
    env!("CARGO_BIN_EXE_hep-combine")
}

fn run_raw(dir: &Path, args: &[&str]) -> Output {
    Command::new(bin())
        .current_dir(dir)
        .args(args)
        .output()
        .expect("spawn hep-combine")
}

fn run_ok(dir: &Scratch, args: &[&str]) -> (String, String) {
    let out = run_raw(&dir.0, args);
    let stdout = String::from_utf8_lossy(&out.stdout).into_owned();
    let stderr = String::from_utf8_lossy(&out.stderr).into_owned();
    assert!(
        out.status.success(),
        "command failed ({args:?}):\nstdout:\n{stdout}\nstderr:\n{stderr}"
    );
    (stdout, stderr)
}

fn run_err(dir: &Scratch, args: &[&str]) -> (i32, String, String) {
    let out = run_raw(&dir.0, args);
    let stdout = String::from_utf8_lossy(&out.stdout).into_owned();
    let stderr = String::from_utf8_lossy(&out.stderr).into_owned();
    assert!(
        !out.status.success(),
        "expected non-zero exit ({args:?}), succeeded:\nstdout:\n{stdout}\nstderr:\n{stderr}"
    );
    (out.status.code().unwrap_or(1), stdout, stderr)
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

const COUNTING_CARD: &str = "\
imax 1
jmax 1
kmax 1
---
bin          ch1
observation  14
---
bin          ch1  ch1
process      sig  bkg
process      0    1
rate         5    10
---
lumi lnN     1.05 1.05
";

// ============================================================================
// 1. REV-UX-14: `--version` and `-V`
// ============================================================================

#[test]
fn cli_version_flags_exit_zero_and_print_crate_version() {
    let dir = Scratch::new("version");
    let expected = format!("hep-combine {}", env!("CARGO_PKG_VERSION"));
    for flag in ["--version", "-V"] {
        let (stdout, stderr) = run_ok(&dir, &[flag]);
        assert_eq!(stdout.trim(), expected, "flag {flag}");
        assert!(stderr.is_empty(), "flag {flag} stderr: {stderr}");
    }
}

// ============================================================================
// 2. REV-UX-01: `batch-script` creates `logs/` and executable worker script
// ============================================================================

#[test]
fn batch_script_creates_logs_dir_and_executable_worker() {
    let dir = Scratch::new("batch-script");
    for backend in ["condor", "slurm"] {
        let out_dir = dir.path(&format!("jobs_{backend}"));
        run_ok(
            &dir,
            &[
                "batch-script",
                "--backend",
                backend,
                "--grid-points",
                "0.5,1.0,2.0",
                "--out",
                out_dir.to_str().unwrap(),
                "--name",
                "camp",
                "--toys",
                "100",
                "--jobs-per-point",
                "2",
            ],
        );
        let logs = out_dir.join("logs");
        assert!(
            logs.is_dir(),
            "{backend}: expected logs directory at {}",
            logs.display()
        );
        let worker = out_dir.join("run_camp.sh");
        assert!(
            worker.is_file(),
            "{backend}: missing worker {}",
            worker.display()
        );
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mode = std::fs::metadata(&worker).unwrap().permissions().mode() & 0o777;
            assert_eq!(
                mode, 0o755,
                "{backend}: worker script mode should be 0o755, got 0o{mode:o}"
            );
        }
    }
}

// ============================================================================
// 3. REV-PHYS-09.4: `unfold` defaults allow_negative = true and honors --no-negative
// ============================================================================

#[test]
fn unfold_cli_default_allows_negative_and_no_negative_clamps() {
    let dir = Scratch::new("unfold-neg");
    // Data deficit below background in bin0 so unconstrained MLE for r0 is negative!
    let card = dir.write(
        "unfold_deficit.txt",
        "\
imax 2
jmax 2
kmax 0
---
bin          r0   r1
observation  5    35
---
bin          r0   r0   r1   r1
process      t0   bkg  t1   bkg
process      -1   1    0    1
rate         10   15   10   20
---
",
    );
    let card_s = card.to_str().unwrap();
    let model_args = [
        "--model",
        "multiSignalModel",
        "--po",
        "map=.*/t0:mu0[1,-5,10]",
        "--po",
        "map=.*/t1:mu1[1,-5,10]",
    ];

    // Default (no flag): library default `allow_negative = true`, so mu0 < 0.
    let j_default = dir.path("default.json");
    let mut args = vec!["unfold", card_s, "--pois", "mu0,mu1"];
    args.extend_from_slice(&model_args);
    args.extend_from_slice(&["--json", j_default.to_str().unwrap()]);
    run_ok(&dir, &args);
    let v_def: Value = serde_json::from_str(&std::fs::read_to_string(&j_default).unwrap()).unwrap();
    let mu0_def = v_def["values"][0].as_f64().unwrap();
    assert!(
        mu0_def < -0.5,
        "default unfold must match library allow_negative=true (got mu0 = {mu0_def})"
    );

    // `--no-negative`: constrains truth POIs >= 0.
    let j_noneg = dir.path("noneg.json");
    let mut args = vec!["unfold", card_s, "--pois", "mu0,mu1", "--no-negative"];
    args.extend_from_slice(&model_args);
    args.extend_from_slice(&["--json", j_noneg.to_str().unwrap()]);
    run_ok(&dir, &args);
    let v_noneg: Value = serde_json::from_str(&std::fs::read_to_string(&j_noneg).unwrap()).unwrap();
    let mu0_noneg = v_noneg["values"][0].as_f64().unwrap();
    assert!(
        mu0_noneg >= -1e-6,
        "--no-negative must clamp mu0 >= 0 (got {mu0_noneg})"
    );

    // Backward-compatible `--allow-negative` flag still works and gives negative mu0.
    let j_allow = dir.path("allow.json");
    let mut args = vec!["unfold", card_s, "--pois", "mu0,mu1", "--allow-negative"];
    args.extend_from_slice(&model_args);
    args.extend_from_slice(&["--json", j_allow.to_str().unwrap()]);
    run_ok(&dir, &args);
    let v_allow: Value = serde_json::from_str(&std::fs::read_to_string(&j_allow).unwrap()).unwrap();
    let mu0_allow = v_allow["values"][0].as_f64().unwrap();
    assert!((mu0_allow - mu0_def).abs() < 1e-6);
}

// ============================================================================
// 4. REV-UX-04: Blinding across ALL search modes + masked-bin tagging
// ============================================================================

#[test]
fn expected_blinding_never_prints_or_writes_observed_in_any_mode() {
    let dir = Scratch::new("blinding");
    let card = dir.write("card.txt", COUNTING_CARD);
    let card_s = card.to_str().unwrap();

    // (a) Native `hybrid-limits --expected` (live search)
    let hgrid = dir.path("exp_grid.json");
    let hjson = dir.path("exp_lim.json");
    let (stdout, _) = run_ok(
        &dir,
        &[
            "hybrid-limits",
            card_s,
            "--mode",
            "no-syst",
            "--toys",
            "60",
            "--expected",
            "--r-min",
            "0",
            "--r-max",
            "10",
            "--seed",
            "7",
            "--grid-out",
            hgrid.to_str().unwrap(),
            "--json",
            hjson.to_str().unwrap(),
        ],
    );
    assert!(
        !stdout.to_ascii_lowercase().contains("observed"),
        "hybrid-limits --expected leaked observed on stdout:\n{stdout}"
    );
    assert!(stdout.contains("Expected 50.0%:"), "{stdout}");
    let hv: Value = serde_json::from_str(&std::fs::read_to_string(&hjson).unwrap()).unwrap();
    assert!(hv["observed"].is_null(), "JSON observed must be null: {hv}");
    assert!(
        hv["observed_err"].is_null(),
        "JSON observed_err must be null: {hv}"
    );
    assert_eq!(hv["expected"].as_array().unwrap().len(), 5);

    // (b) Native `hybrid-limits --from-grid ... --expected`
    let hjson2 = dir.path("exp_lim_from_grid.json");
    let (stdout2, _) = run_ok(
        &dir,
        &[
            "hybrid-limits",
            "--from-grid",
            hgrid.to_str().unwrap(),
            "--expected",
            "--json",
            hjson2.to_str().unwrap(),
        ],
    );
    assert!(
        !stdout2.to_ascii_lowercase().contains("observed"),
        "hybrid-limits --from-grid --expected leaked observed:\n{stdout2}"
    );
    let hv2: Value = serde_json::from_str(&std::fs::read_to_string(&hjson2).unwrap()).unwrap();
    assert!(
        hv2["observed"].is_null(),
        "reload observed must be null: {hv2}"
    );

    // (c) `combine -M HybridNew --expectedFromGrid 0.5` (adaptive search)
    let (hn_out, _) = run_ok(
        &dir,
        &[
            "combine",
            "-M",
            "HybridNew",
            card_s,
            "--expectedFromGrid",
            "0.5",
            "--toysNoSystematics",
            "-T",
            "60",
            "--rMax",
            "10",
            "-s",
            "11",
            "-n",
            "BlindSearch",
        ],
    );
    assert!(
        !hn_out.contains("Limit:"),
        "HybridNew --expectedFromGrid leaked observed Limit line:\n{hn_out}"
    );
    assert!(hn_out.contains("Expected 50.0%:"), "{hn_out}");
    let f_hn = dir.open("hepCombineBlindSearch.HybridNew.mH120.11.quant0.500.root");
    let q_hn = column_f64(&f_hn, "limit", "quantileExpected");
    assert_eq!(
        q_hn.len(),
        1,
        "must write ONLY expected row, got quantiles {q_hn:?}"
    );
    assert!((q_hn[0] - 0.5).abs() < 1e-5, "quantiles={q_hn:?}");

    // (d) `combine -M HybridNew --singlePoint 2.0 --expectedFromGrid 0.5`
    let (sp_out, _) = run_ok(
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
            "60",
            "-s",
            "12",
            "-n",
            "BlindSingle",
        ],
    );
    assert!(sp_out.contains("Expected 50.0%"), "{sp_out}");
    let f_sp = dir.open("hepCombineBlindSingle.HybridNew.mH120.12.quant0.500.root");
    let q_sp = column_f64(&f_sp, "limit", "quantileExpected");
    assert_eq!(
        q_sp.len(),
        1,
        "singlePoint --expectedFromGrid must have 1 row: {q_sp:?}"
    );
    assert!((q_sp[0] - 0.5).abs() < 1e-5);

    // (e) `combine -M AsymptoticLimits --run expected` and `--run blind`
    for run_mode in ["expected", "blind"] {
        let tag = format!("Asym_{run_mode}");
        let (a_out, _) = run_ok(
            &dir,
            &[
                "combine",
                "-M",
                "AsymptoticLimits",
                card_s,
                "--run",
                run_mode,
                "-n",
                &tag,
            ],
        );
        assert!(
            !a_out.contains("Observed Limit:"),
            "AsymptoticLimits --run {run_mode} leaked observed:\n{a_out}"
        );
        let f_a = dir.open(&format!("hepCombine{tag}.AsymptoticLimits.mH120.root"));
        let q_a = column_f64(&f_a, "limit", "quantileExpected");
        assert_eq!(
            q_a.len(),
            5,
            "--run {run_mode} must emit 5 expected rows only: {q_a:?}"
        );
        assert!(
            q_a.iter().all(|&q| q > 0.0),
            "found observed row (-1) in {q_a:?}"
        );
    }
}

#[test]
fn masked_bins_are_tagged_and_excluded_from_chi2_summaries() {
    let dir = Scratch::new("masked-summary");
    let make_card = |sr_obs: u32| {
        format!(
            "\
imax 2
jmax 1
kmax 1
---
bin          CR    SR
observation  100   {sr_obs}
---
bin          CR   CR    SR   SR
process      sig  bkg   sig  bkg
process      0    1     0    1
rate         0.1  100   10   20
---
bnorm lnN    -    1.10  -    1.10
"
        )
    };
    let card_lo = dir.write("mask_lo.txt", &make_card(20));
    let card_hi = dir.write("mask_hi.txt", &make_card(500));

    let out_lo = dir.path("diag_lo");
    let out_hi = dir.path("diag_hi");
    let (s_lo, _) = run_ok(
        &dir,
        &[
            "diagnostics",
            card_lo.to_str().unwrap(),
            "--mask",
            "mask_SR=1",
            "--no-plots",
            "--out",
            out_lo.to_str().unwrap(),
        ],
    );
    let (s_hi, _) = run_ok(
        &dir,
        &[
            "diagnostics",
            card_hi.to_str().unwrap(),
            "--mask",
            "mask_SR=1",
            "--no-plots",
            "--out",
            out_hi.to_str().unwrap(),
        ],
    );
    assert!(
        s_lo.contains("SR [MASKED]"),
        "stdout missing [MASKED] tag:\n{s_lo}"
    );
    assert!(
        s_lo.contains("over 1 unmasked bins (1 masked bin(s) excluded)"),
        "stdout missing masked exclusion footer:\n{s_lo}"
    );
    assert!(
        !s_hi.contains(" 500 "),
        "hidden SR observation 500 must not appear as unmasked count:\n{s_hi}"
    );
    let z_lo = std::fs::read_to_string(out_lo.join("zscores.txt")).unwrap();
    let z_hi = std::fs::read_to_string(out_hi.join("zscores.txt")).unwrap();
    // Changing hidden SR data from 20 to 500 must leave the entire masked zscores table identical!
    assert_eq!(
        z_lo, z_hi,
        "masked zscores.txt changed when hidden SR data changed"
    );

    // Combine front-end `FitDiagnostics` also tags masked bins clearly.
    let (fd_out, _) = run_ok(
        &dir,
        &[
            "combine",
            "-M",
            "FitDiagnostics",
            card_hi.to_str().unwrap(),
            "--channel-masks",
            "--setParameters",
            "mask_SR=1",
            "-n",
            "MaskedFD",
        ],
    );
    assert!(
        fd_out.contains("[MASKED] SR"),
        "FitDiagnostics summary must tag masked bins:\n{fd_out}"
    );
}

// ============================================================================
// 5. REV-UX-10: ALL FIVE confirmed plotting bugs
// ============================================================================

#[cfg(feature = "plots")]
#[test]
fn rev_ux_10_all_five_plotting_fixes() {
    use hep_combine::diagnostics::fit_diagnostics;
    use hep_combine::impacts::{Impact, Impacts};
    use hep_combine::plots;

    let dir = Scratch::new("ux10-plots");

    // --- Bug 1 (UX-10.1): 61-bin arbitrary-named card produces stack plots + empty --groups warns ---
    let mut c61 = String::from("imax 61\njmax 1\nkmax 1\n---\nbin");
    for i in 1..=61 {
        c61.push_str(&format!(" ch{i}"));
    }
    c61.push_str("\nobservation");
    for _ in 1..=61 {
        c61.push_str(" 10");
    }
    c61.push_str("\n---\nbin");
    for i in 1..=61 {
        c61.push_str(&format!(" ch{i} ch{i}"));
    }
    c61.push_str("\nprocess");
    for _ in 1..=61 {
        c61.push_str(" ggH bkg");
    }
    c61.push_str("\nprocess");
    for _ in 1..=61 {
        c61.push_str(" 0 1");
    }
    c61.push_str("\nrate");
    for _ in 1..=61 {
        c61.push_str(" 2 10");
    }
    c61.push_str("\n---\nlumi lnN");
    for _ in 1..=61 {
        c61.push_str(" 1.05 1.05");
    }
    c61.push('\n');
    let card61 = dir.write("c61.txt", &c61);
    let out61 = dir.path("out_c61");
    run_ok(
        &dir,
        &[
            "diagnostics",
            card61.to_str().unwrap(),
            "--skip-sb",
            "--format",
            "svg",
            "--out",
            out61.to_str().unwrap(),
        ],
    );
    let stacks_dir = out61.join("stacks");
    assert!(
        stacks_dir.is_dir(),
        "stacks/ directory was not created for 61-bin card"
    );
    let svg_files: Vec<String> = std::fs::read_dir(&stacks_dir)
        .unwrap()
        .filter_map(|e| e.ok())
        .map(|e| e.file_name().to_string_lossy().into_owned())
        .filter(|n| n.ends_with(".svg"))
        .collect();
    assert!(
        svg_files.len() >= 4,
        "expected >= 4 chunked stack SVGs (prefit/fit_b x 2 parts), got {svg_files:?}"
    );

    // Explicit `--groups` with zero-matching pattern warns clearly on stderr.
    let bad_groups = dir.write(
        "bad_groups.toml",
        "[[group]]\nname = \"missing_region\"\ninclude = [\"NO_SUCH_BIN_*\"]\n",
    );
    let out_warn = dir.path("out_warn");
    let (_, warn_stderr) = run_ok(
        &dir,
        &[
            "diagnostics",
            card61.to_str().unwrap(),
            "--skip-sb",
            "--format",
            "svg",
            "--groups",
            bad_groups.to_str().unwrap(),
            "--out",
            out_warn.to_str().unwrap(),
        ],
    );
    assert!(
        warn_stderr.contains("missing_region") && warn_stderr.contains("matched 0 bins"),
        "expected warning for zero-match --groups pattern, got stderr:\n{warn_stderr}"
    );

    // --- Bug 2 (UX-10.2): Non-SMS signal `ggH` is NOT stacked onto background ---
    let card3 = dir.write(
        "c3.txt",
        "\
imax 3
jmax 1
kmax 1
---
bin          ch1  ch2  ch3
observation  12   15   11
---
bin          ch1  ch1  ch2  ch2  ch3  ch3
process      ggH  bkg  ggH  bkg  ggH  bkg
process      0    1    0    1    0    1
rate         5    10   6    12   4    9
---
lumi lnN     1.05 1.05 1.05 1.05 1.05 1.05
",
    );
    let out3 = dir.path("out_c3");
    run_ok(
        &dir,
        &[
            "diagnostics",
            card3.to_str().unwrap(),
            "--skip-sb",
            "--format",
            "svg",
            "--out",
            out3.to_str().unwrap(),
        ],
    );
    let stack_svg = std::fs::read_to_string(out3.join("stacks/prefit_all.svg")).unwrap();
    assert!(
        stack_svg.contains("#1f77b4"),
        "expected background stack color #1f77b4 in SVG"
    );
    assert!(
        !stack_svg.contains("#aec7e8"),
        "non-SMS signal `ggH` was erroneously stacked onto background (second TAB20 color #aec7e8 found)"
    );
    // Control check: a 2-background card DOES emit the second TAB20 color `#aec7e8`, proving the check above is discriminating.
    let card3_two_bkg = dir.write(
        "c3_2bkg.txt",
        "\
imax 3
jmax 2
kmax 1
---
bin          ch1  ch2  ch3
observation  12   15   11
---
bin          ch1  ch1   ch1   ch2  ch2   ch2   ch3  ch3   ch3
process      ggH  bkg1  bkg2  ggH  bkg1  bkg2  ggH  bkg1  bkg2
process      0    1     2     0    1     2     0    1     2
rate         5    7     3     5    8     4     5    6     4
---
lumi lnN     1.05 1.05  1.05  1.05 1.05  1.05  1.05 1.05  1.05
",
    );
    let out3_2bkg = dir.path("out_c3_2bkg");
    run_ok(
        &dir,
        &[
            "diagnostics",
            card3_two_bkg.to_str().unwrap(),
            "--skip-sb",
            "--format",
            "svg",
            "--out",
            out3_2bkg.to_str().unwrap(),
        ],
    );
    let stack_2bkg_svg = std::fs::read_to_string(out3_2bkg.join("stacks/prefit_all.svg")).unwrap();
    assert!(
        stack_2bkg_svg.contains("#1f77b4") && stack_2bkg_svg.contains("#aec7e8"),
        "expected both background colors (#1f77b4, #aec7e8) in 2-background control SVG"
    );

    // --- Bug 3 (UX-10.3): Single-mass keys in `limit_bands` + process-aware / generic axis label ---
    let mut single_mass_pts = Vec::new();
    for (k, r0) in [("ggH_120", 1.2), ("ggH_125", 0.9), ("ggH_130", 1.1)] {
        let mut m = HashMap::new();
        m.insert("exp-2".into(), 0.5 * r0);
        m.insert("exp-1".into(), 0.7 * r0);
        m.insert("exp0".into(), r0);
        m.insert("exp+1".into(), 1.4 * r0);
        m.insert("exp+2".into(), 2.0 * r0);
        m.insert("obs".into(), 1.05 * r0);
        single_mass_pts.push((k.to_string(), m));
    }
    let bands_default_path = dir.path("single_mass_default.svg");
    let bands_generic_path = dir.path("single_mass_generic.svg");
    let bands_tchiwz_path = dir.path("single_mass_tchiwz.svg");
    plots::limit_bands(&single_mass_pts, &bands_default_path, None, None).unwrap();
    plots::limit_bands_with_process(
        &single_mass_pts,
        &bands_generic_path,
        None,
        Some("generic"),
        None,
    )
    .unwrap();
    plots::limit_bands_with_process(
        &single_mass_pts,
        &bands_tchiwz_path,
        None,
        Some("TChiWZ"),
        None,
    )
    .unwrap();
    let svg_default = std::fs::read_to_string(&bands_default_path).unwrap();
    let svg_generic = std::fs::read_to_string(&bands_generic_path).unwrap();
    let svg_tchiwz = std::fs::read_to_string(&bands_tchiwz_path).unwrap();
    assert!(svg_default.contains("#ffcc00") && svg_default.contains("#00cc00"));
    assert_eq!(
        svg_default, svg_generic,
        "default single-mass limit_bands must match generic 'Mass [GeV]' label"
    );
    assert_ne!(
        svg_default, svg_tchiwz,
        "default single-mass limit_bands must NOT use hard-coded TChiWZ label"
    );

    // Pure numeric single-mass keys ("120", "125", "130") via CLI `plot-limits --bands`
    let lim_json = dir.write(
        "single_limits.json",
        r#"{
  "120": {"exp-2": 0.6, "exp-1": 0.8, "exp0": 1.1, "exp+1": 1.6, "exp+2": 2.2, "obs": 1.2},
  "125": {"exp-2": 0.5, "exp-1": 0.7, "exp0": 0.9, "exp+1": 1.3, "exp+2": 1.9, "obs": 1.0},
  "130": {"exp-2": 0.55, "exp-1": 0.75, "exp0": 1.0, "exp+1": 1.4, "exp+2": 2.0, "obs": 1.05}
}"#,
    );
    let cli_bands = dir.path("cli_bands.svg");
    run_ok(
        &dir,
        &[
            "plot-limits",
            lim_json.to_str().unwrap(),
            "--bands",
            "--out",
            cli_bands.to_str().unwrap(),
        ],
    );
    let cli_bands_svg = std::fs::read_to_string(&cli_bands).unwrap();
    assert!(cli_bands_svg.contains("#ffcc00") && cli_bands_svg.contains("#00cc00"));

    // --- Bug 4 (UX-10.4): Pull plot filters to Gaussian nuisances (normalized) even with `mu_H` POI & huge `rateParam` ---
    let pull_card = dir.write(
        "pull_filter.txt",
        "\
imax 2
jmax 1
kmax *
---
bin          SR    CR
observation  120   5000
---
bin          SR   SR    CR   CR
process      sig  bkg   sig  bkg
process      0    1     0    1
rate         10   100   0.1  10
---
lumi lnN     1.05 1.05  1.05 1.05
big_norm rateParam CR bkg 500 [10,1000]
",
    );
    let (_, mut pull_model) =
        hep_combine::load(pull_card.to_str().unwrap(), "125", &hep_combine::quiet).unwrap();
    let spec = hep_combine::physics_model::PhysicsModelSpec::new(
        "multiSignalModel",
        vec!["map=.*/sig:mu_H[1,-5,20]".to_string()],
    );
    hep_combine::physics_model::apply_physics_model(&mut pull_model, &spec).unwrap();
    let diag_pull = fit_diagnostics(&pull_model, 0, 1, false, &hep_combine::quiet).unwrap();
    assert_eq!(
        diag_pull.gaussian_nuisances.len(),
        1,
        "expected only 1 Gaussian nuisance ('lumi'), got {:?}",
        diag_pull.gaussian_nuisances
    );
    let pulls_svg_path = dir.path("pulls_fit_s.svg");
    plots::pulls_plot(&diag_pull, &pulls_svg_path, "fit_s").unwrap();
    let pulls_svg = std::fs::read_to_string(&pulls_svg_path).unwrap();

    // Mutating `mu_H` and `big_norm` values (e.g., to 9999) in `fit_s` must produce an IDENTICAL
    // pull plot SVG, proving neither `mu_H` nor `big_norm` enters the plot or its x-axis!
    let mut diag_pull_mut = diag_pull.clone();
    if let Some(ref mut fs) = diag_pull_mut.fit_s {
        for (i, nm) in fs.result.names.iter().enumerate() {
            if nm == "mu_H" || nm == "big_norm" {
                fs.result.values[i] = 9999.0;
                fs.result.errors[i] = 500.0;
            }
        }
    }
    let pulls_mut_path = dir.path("pulls_fit_s_mut.svg");
    plots::pulls_plot(&diag_pull_mut, &pulls_mut_path, "fit_s").unwrap();
    let pulls_mut_svg = std::fs::read_to_string(&pulls_mut_path).unwrap();
    assert_eq!(
        pulls_svg, pulls_mut_svg,
        "pull plot depended on non-r POI 'mu_H' or unconstrained rateParam 'big_norm'!"
    );

    // Control: clearing `gaussian_nuisances` (fallback mode) lets `big_norm` change the SVG height & x-axis.
    let mut diag_pull_fallback = diag_pull.clone();
    diag_pull_fallback.gaussian_nuisances.clear();
    let pulls_fb_path = dir.path("pulls_fit_s_fallback.svg");
    plots::pulls_plot(&diag_pull_fallback, &pulls_fb_path, "fit_s").unwrap();
    let pulls_fb_svg = std::fs::read_to_string(&pulls_fb_path).unwrap();
    assert_ne!(
        pulls_svg, pulls_fb_svg,
        "filtered Gaussian-only pull plot should differ from unfiltered fallback plot"
    );

    // --- Bug 5 (UX-10.5): Same-sided impact bars do NOT occlude each other ---
    let imp = Impacts::from_parts(
        "r".into(),
        [0.5, 1.0, 1.5],
        vec![Impact::from_parts(
            "same_side_nuis".into(),
            [-1.0, 0.0, 1.0],
            [-0.8, 0.1, 0.9],
            // Both shifts are positive (+0.2 up, +0.5 down); blue (-1 sigma) is longer than red (+1 sigma)!
            [1.5, 1.0, 1.2],
            0.5,
            true,
            hep_combine::pulls::PriorKind::Gaussian,
            Vec::new(),
        )],
    );
    let imp_svg_path = dir.path("impacts_same_side.svg");
    plots::impacts_plot(&imp, &imp_svg_path, 10).unwrap();
    let imp_svg = std::fs::read_to_string(&imp_svg_path).unwrap();

    // Parse bounding box `(x_min, x_max, y_min, y_max)` of `<path ... fill="<color>" ... d="..."/>`
    // (usvg normalizes `<rect>` into `<path d="M x y L ... Z"/>`).
    let extract_bar_bbox = |color: &str| -> (f64, f64, f64, f64) {
        let tag = imp_svg
            .split('<')
            .find(|t| t.contains(color) && t.contains("d=\""))
            .unwrap_or_else(|| panic!("missing filled path for {color} in SVG:\n{imp_svg}"));
        let d_rest = tag.split("d=\"").nth(1).unwrap();
        let d = d_rest.split('"').next().unwrap();
        let tokens: Vec<&str> = d.split_whitespace().collect();
        let (mut cx, mut cy) = (0.0_f64, 0.0_f64);
        let (mut xmin, mut xmax) = (f64::INFINITY, f64::NEG_INFINITY);
        let (mut ymin, mut ymax) = (f64::INFINITY, f64::NEG_INFINITY);
        let mut i = 0;
        while i < tokens.len() {
            match tokens[i] {
                "M" | "L" => {
                    cx = tokens[i + 1].parse().unwrap();
                    cy = tokens[i + 2].parse().unwrap();
                    i += 3;
                }
                "H" => {
                    cx = tokens[i + 1].parse().unwrap();
                    i += 2;
                }
                "V" => {
                    cy = tokens[i + 1].parse().unwrap();
                    i += 2;
                }
                "Z" => {
                    i += 1;
                    continue;
                }
                other => panic!("unexpected path command {other:?} in {d:?}"),
            }
            xmin = xmin.min(cx);
            xmax = xmax.max(cx);
            ymin = ymin.min(cy);
            ymax = ymax.max(cy);
        }
        (xmin, xmax, ymin, ymax)
    };
    let (xr0, xr1, yr0, yr1) = extract_bar_bbox("#e0464b");
    let (xb0, xb1, yb0, yb1) = extract_bar_bbox("#4b7be0");
    assert!(
        xr1 - xr0 > 1.0 && xb1 - xb0 > 1.0,
        "both bars must have positive width"
    );
    assert!(
        yr1 - yr0 > 1.0 && yb1 - yb0 > 1.0,
        "both bars must have positive height"
    );
    // Disjoint vertical intervals: red bar ends where blue bar starts (zero occlusion)!
    let disjoint = (yr1 <= yb0 + 1e-2) || (yb1 <= yr0 + 1e-2);
    assert!(
        disjoint,
        "same-sided red y=[{yr0}, {yr1}] and blue y=[{yb0}, {yb1}] impact bars overlap!"
    );
}

// ============================================================================
// 6. EXT-15 & Quirk Notices (`Q003`, `Q012`)
// ============================================================================

#[test]
fn ext15_unconverged_fit_in_combine_frontend_warns_and_exits_nonzero() {
    let dir = Scratch::new("ext15-unconv");
    // Unrecoverable non-finite NLL everywhere in parameter bounds:
    // mu(r, alpha) = r + 10 * (-10 - alpha^2) <= 20 - 100 = -80 < 0 for every (r, alpha) in bounds,
    // so NLL = +inf everywhere (`converged = false`, `NLL is not finite`) regardless of optimizer
    // saddle-escape or multi-start strategies.
    let infeasible_card = dir.write(
        "infeasible.txt",
        "\
imax 1
jmax 1
kmax *
---
bin          a
observation  5
---
bin          a    a
process      sig  bkg
process      0    1
rate         1    10
---
alpha param  0.0  1.0 [-2,2]
scale rateParam a bkg (-10.0-@0*@0) alpha
",
    );
    let card_s = infeasible_card.to_str().unwrap();

    for method_args in [
        &["combine", "-M", "MultiDimFit", "--algo", "none", card_s][..],
        &["combine", "-M", "FitDiagnostics", card_s][..],
        &["combine", "-M", "Significance", card_s][..],
        &["combine", "-M", "AsymptoticLimits", card_s][..],
        &[
            "combine",
            "-M",
            "GoodnessOfFit",
            "--algo",
            "saturated",
            card_s,
        ][..],
    ] {
        let (code, _stdout, stderr) = run_err(&dir, method_args);
        assert_ne!(code, 0, "{method_args:?} exited 0 on unconverged fit!");
        assert!(
            stderr.contains("warning") && stderr.contains("did not converge"),
            "{method_args:?} missing clear convergence warning on stderr:\n{stderr}"
        );
    }

    // Rank-deficient flat valley still emits a clear warning to stderr (never silent!).
    let flat_card = dir.write(
        "flat.txt",
        "\
imax 1
jmax 1
kmax *
---
bin          a
observation  20
---
bin          a    a
process      sig  bkg
process      0    1
rate         5    10
---
rp1 rateParam a bkg 1 [0.1,10]
rp2 rateParam a bkg 1 [0.1,10]
",
    );
    let out_flat = run_raw(
        &dir.0,
        &[
            "combine",
            "-M",
            "MultiDimFit",
            "--algo",
            "none",
            flat_card.to_str().unwrap(),
        ],
    );
    let flat_stderr = String::from_utf8_lossy(&out_flat.stderr);
    assert!(
        flat_stderr.contains("warning"),
        "flat/singular Hessian card emitted no warning on stderr:\n{flat_stderr}"
    );

    // Quirk notices Q003 (--rule Pmu) and Q012 (--floatOtherPOIs 1) on converged cards.
    let ok_card = dir.write("ok.txt", COUNTING_CARD);
    let ok_s = ok_card.to_str().unwrap();
    let (_, pmu_stderr) = run_ok(
        &dir,
        &[
            "combine",
            "-M",
            "AsymptoticLimits",
            ok_s,
            "--run",
            "blind",
            "--rule",
            "Pmu",
            "-n",
            "Q003",
        ],
    );
    assert!(
        pmu_stderr.contains("[quirk Q003]"),
        "missing [quirk Q003] notice on stderr:\n{pmu_stderr}"
    );

    let (_, mdf_stderr) = run_ok(
        &dir,
        &[
            "combine",
            "-M",
            "MultiDimFit",
            ok_s,
            "--algo",
            "none",
            "--floatOtherPOIs",
            "1",
            "-n",
            "Q012",
        ],
    );
    assert!(
        mdf_stderr.contains("[quirk Q012]"),
        "missing [quirk Q012] notice on stderr:\n{mdf_stderr}"
    );
}

// ============================================================================
// 7. REV-STAT-06.2: GoF `saturated()` constr penalty, asym param, multi-POI
// ============================================================================

#[test]
fn rev_stat_06_2_gof_constr_penalty_and_multipoi_fixing() {
    let dir = Scratch::new("gof-stat062");

    // (a) `STAT-06.2a`: `constr` penalty on fixed parameter cancels cleanly in saturated GoF!
    // Data observation = 20 matches mu(r=2) = 5*2 + 10 = 20 exactly, while `c1 constr @0-1.0 r 0.5`
    // adds 0.5 * ((2-1)/0.5)^2 = 2.0 to both the fit NLL and the saturated model -> GoF = 0.0!
    let constr_card = dir.write(
        "gof_constr.txt",
        "\
imax 1
jmax 1
kmax *
---
bin          ch1
observation  20
---
bin          ch1  ch1
process      sig  bkg
process      0    1
rate         5    10
---
c1 constr @0-1.0 r 0.5
",
    );
    let (gof_out, _) = run_ok(
        &dir,
        &[
            "combine",
            "-M",
            "GoodnessOfFit",
            "--algo",
            "saturated",
            "--fixedSignalStrength",
            "2.0",
            constr_card.to_str().unwrap(),
            "-n",
            "ConstrSat",
        ],
    );
    let stat_val: f64 = gof_out
        .lines()
        .find_map(|l| l.strip_prefix("Best fit test statistic:"))
        .unwrap()
        .trim()
        .parse()
        .unwrap();
    assert!(
        stat_val.abs() < 1e-4,
        "saturated GoF omitted constr penalty: expected ~0.0 (not 4.0), got {stat_val}"
    );

    // (a2) Coupled `param` + `constr` on free parameter: saturated model minimizes both together
    // (`0.5 * bk^2 + 0.5 * (bk - 2)^2` minimized at `bk = 1.0`, NLL = 1.0); data matches `bk = 1.0` -> GoF = 0.0!
    let coupled_card = dir.write(
        "gof_coupled.txt",
        "\
imax 1
jmax 1
kmax *
---
bin          ch1
observation  11
---
bin          ch1  ch1
process      sig  bkg
process      0    1
rate         5    10
---
bk lnN       -    1.1
c1 constr @0-2.0 bk 1.0
",
    );
    let (gof_c_out, _) = run_ok(
        &dir,
        &[
            "combine",
            "-M",
            "GoodnessOfFit",
            "--algo",
            "saturated",
            "--fixedSignalStrength",
            "0.0",
            coupled_card.to_str().unwrap(),
            "-n",
            "CoupledSat",
        ],
    );
    let stat_coupled: f64 = gof_c_out
        .lines()
        .find_map(|l| l.strip_prefix("Best fit test statistic:"))
        .unwrap()
        .trim()
        .parse()
        .unwrap();
    assert!(
        (-1e-6..1e-4).contains(&stat_coupled),
        "coupled param+constr saturated GoF should be ~0.0 (and non-negative), got {stat_coupled}"
    );

    // (b) `STAT-06.2b`: GoF toys with strongly asymmetric `param` run cleanly via `sample_gobs`.
    let asym_card = dir.write(
        "gof_asym.txt",
        "\
imax 2
jmax 1
kmax *
---
bin          a    b
observation  20   30
---
bin          a    a    b    b
process      sig  bkg  sig  bkg
process      0    1    0    1
rate         5    15   5    25
---
nu param     1.0  -0.1/+0.8 [0.2,5.0]
scale rateParam * bkg (@0) nu
",
    );
    let (_, asym_model) =
        hep_combine::load(asym_card.to_str().unwrap(), "125", &hep_combine::quiet).unwrap();
    let asym_gof = hep_combine::combine_cli::saturated_gof(&asym_model, 25, 99, 125.0).unwrap();
    assert_eq!(asym_gof.toys.len(), 25);
    assert!(asym_gof.toys.iter().all(|v| v.is_finite() && *v >= -1e-6));

    // (c) `STAT-06.2c`: Multi-POI GoF fixes ALL POIs (not only `model.poi`).
    // With 2 POIs (`r1`, `r2`) and zero nuisances, changing `n_obs[ch2]` from 15 to 110 must NOT
    // float `r2` in the toy-generation base fit -> generated toy GoF values must be identical!
    let make_2poi = |obs2: u32| {
        format!(
            "\
imax 2
jmax 2
kmax 0
---
bin          ch1   ch2
observation  10    {obs2}
---
bin          ch1   ch1   ch2   ch2
process      s1    bkg   s2    bkg
process      -1    1     0     1
rate         5     10    5     10
---
"
        )
    };
    let c2_lo = dir.write("m2_lo.txt", &make_2poi(15));
    let c2_hi = dir.write("m2_hi.txt", &make_2poi(110));
    let load_2poi = |p: &Path| {
        let (_, mut m) =
            hep_combine::load(p.to_str().unwrap(), "125", &hep_combine::quiet).unwrap();
        let spec = hep_combine::physics_model::PhysicsModelSpec::new(
            "multiSignalModel",
            vec![
                "map=.*/s1:r1[1,0,30]".to_string(),
                "map=.*/s2:r2[1,0,30]".to_string(),
            ],
        );
        hep_combine::physics_model::apply_physics_model(&mut m, &spec).unwrap();
        m
    };
    let m_lo = load_2poi(&c2_lo);
    let m_hi = load_2poi(&c2_hi);
    let gof_lo = hep_combine::combine_cli::saturated_gof(&m_lo, 20, 42, 125.0).unwrap();
    let gof_hi = hep_combine::combine_cli::saturated_gof(&m_hi, 20, 42, 125.0).unwrap();
    assert_eq!(gof_lo.toys.len(), 20);
    assert_eq!(gof_hi.toys.len(), 20);
    for (i, (a, b)) in gof_lo.toys.iter().zip(&gof_hi.toys).enumerate() {
        assert!(
            (a - b).abs() < 1e-9,
            "multi-POI GoF toy #{i} depended on second channel data ({a} vs {b}): second POI was left floating!"
        );
    }

    // Same invariance via `combine -M GoodnessOfFit --algo saturated -t 15 --toysFrequentist --expectSignal 0`!
    for (tag, p) in [("M2Lo", &c2_lo), ("M2Hi", &c2_hi)] {
        run_ok(
            &dir,
            &[
                "combine",
                "-M",
                "GoodnessOfFit",
                "--algo",
                "saturated",
                "-P",
                "multiSignalModel",
                "--PO",
                "map=.*/s1:r1[1,0,30]",
                "--PO",
                "map=.*/s2:r2[1,0,30]",
                "-t",
                "15",
                "--toysFrequentist",
                "--expectSignal",
                "0",
                "-s",
                "77",
                "-n",
                tag,
                p.to_str().unwrap(),
            ],
        );
    }
    let t_lo = column_f64(
        &dir.open("hepCombineM2Lo.GoodnessOfFit.mH120.77.root"),
        "limit",
        "limit",
    );
    let t_hi = column_f64(
        &dir.open("hepCombineM2Hi.GoodnessOfFit.mH120.77.root"),
        "limit",
        "limit",
    );
    assert_eq!(t_lo.len(), 15);
    assert_eq!(t_hi.len(), 15);
    for (i, (a, b)) in t_lo.iter().zip(&t_hi).enumerate() {
        assert!(
            (a - b).abs() < 1e-9,
            "combine CLI multi-POI GoF toy #{i} depended on second channel data ({a} vs {b})"
        );
    }
}
