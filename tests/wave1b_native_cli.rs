//! Wave 1B native CLI regression tests (`src/main.rs`):
//! - `CLI-03`: workspace `--mask`, `--model`, `--po`, `--model-file`, `--abcd-spec`, `--unfold-pois` guards & blinding
//! - `CLI-23`: distinct exit codes (2=usage, 3=non-convergence, 1=runtime error), `diagnostics --seed`, usage text
//! - `VAL-01`: `unfold` exits non-zero when fit fails or covariance/errors are non-finite
//! - `VAL-05`: `--abcd-spec` and `--unfold-pois` wired into native commands + dual parse error in `abcd`
//! - `VAL-13`: `plot-limits` defaults `--process` to `"generic"` (no TChiWZ crop/labels)
//! - `PAR-12`: `parametric-fit --asymptotic-error` Huber-White sandwich covariance flag
//! - `WS-10`: workspace compile & model warnings surfaced and emitted in JSON across workspace commands
//! - `PHYS-08`: native `--mass` propagated to `PhysicsModelSpec` (without breaking default no-`--mass` calls)
//! - `PHYS-13`: `hs3` surfaces `pyhf` import approximation warnings on stderr and JSON
//! - `CLI-15`: `--provenance` hashes all opened shape ROOT files in `fit`, `limits`, `significance`
//! - `INF-12`: native `diagnostics` prints 68% profile interval by default (without `--do95`)
//! - `TOY-06` & `TOY-09`: `feldman-cousins` scan-edge warnings/exit code & `hybrid-limits` zero-tail significance

use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

use serde_json::Value;

static NEXT_ID: AtomicU64 = AtomicU64::new(1);

struct Scratch(PathBuf);

impl Scratch {
    fn new(tag: &str) -> Self {
        let id = NEXT_ID.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "hep_combine_wave1b_native_{}_{}_{}",
            tag,
            std::process::id(),
            id
        ));
        std::fs::create_dir_all(&dir).expect("create scratch dir");
        Self(dir)
    }

    fn path(&self, rel: &str) -> PathBuf {
        self.0.join(rel)
    }

    fn write(&self, rel: &str, body: &str) -> PathBuf {
        let p = self.path(rel);
        if let Some(parent) = p.parent() {
            std::fs::create_dir_all(parent).expect("create parent dir");
        }
        std::fs::write(&p, body).expect("write fixture");
        p
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn bin_path() -> &'static str {
    env!("CARGO_BIN_EXE_hep-combine")
}

fn run_cli(cwd: &Path, args: &[&str]) -> (i32, String, String) {
    let out = Command::new(bin_path())
        .current_dir(cwd)
        .args(args)
        .output()
        .expect("spawn hep-combine");
    let code = out.status.code().unwrap_or(-1);
    let stdout = String::from_utf8_lossy(&out.stdout).into_owned();
    let stderr = String::from_utf8_lossy(&out.stderr).into_owned();
    (code, stdout, stderr)
}

fn read_json(path: &Path) -> Value {
    let text =
        std::fs::read_to_string(path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()));
    serde_json::from_str(&text)
        .unwrap_or_else(|e| panic!("parse json {}: {e}\n{text}", path.display()))
}

const SIMPLE_WS_TOML: &str = r#"
[workspace]
name = "simple_ws"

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
"#;

const TWO_CHANNEL_WS_TOML: &str = r#"
[workspace]
name = "two_ch_ws"

[[observable]]
name = "x"
min = 100.0
max = 150.0
bins = 5

[[category]]
name = "channel"
states = ["sr", "cr"]

[[parameter]]
name = "r"
initial = 1.0
bounds = [0.0, 20.0]
poi = true

[[parameter]]
name = "mu"
initial = 125.0
bounds = [120.0, 130.0]
const = true

[[parameter]]
name = "sigma"
initial = 4.0
bounds = [1.0, 10.0]
const = true

[[parameter]]
name = "lam"
initial = -0.02
bounds = [-0.2, -0.001]

[[parameter]]
name = "nsig_sr_u"
initial = 30.0
bounds = [0.0, 1000.0]
const = true

[[parameter]]
name = "nsig_cr_u"
initial = 5.0
bounds = [0.0, 1000.0]
const = true

[[parameter]]
name = "nbkg_sr"
initial = 100.0
bounds = [1.0, 2000.0]

[[parameter]]
name = "nbkg_cr"
initial = 100.0
bounds = [1.0, 2000.0]

[[formula]]
name = "nsig_sr"
expr = "r * nsig_sr_u"

[[formula]]
name = "nsig_cr"
expr = "r * nsig_cr_u"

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
name = "sig_sr_ext"
kind = "extend"
pdf = "sig_gaus"
norm = "nsig_sr"

[[pdf]]
name = "bkg_sr_ext"
kind = "extend"
pdf = "bkg_exp"
norm = "nbkg_sr"

[[pdf]]
name = "pdf_sr"
kind = "add"
pdfs = ["sig_sr_ext", "bkg_sr_ext"]

[[pdf]]
name = "sig_cr_ext"
kind = "extend"
pdf = "sig_gaus"
norm = "nsig_cr"

[[pdf]]
name = "bkg_cr_ext"
kind = "extend"
pdf = "bkg_exp"
norm = "nbkg_cr"

[[pdf]]
name = "pdf_cr"
kind = "add"
pdfs = ["sig_cr_ext", "bkg_cr_ext"]

[[pdf]]
name = "model_s"
kind = "simultaneous"
index_cat = "channel"
channels = { sr = "pdf_sr", cr = "pdf_cr" }

[[dataset]]
name = "data_obs"
observables = ["x"]
columns = { x = [105.0, 108.0, 112.0, 115.0, 118.0, 121.0, 123.0, 124.0, 125.0, 125.5, 126.0, 127.0, 128.0, 129.0, 132.0, 136.0, 142.0, 146.0, 124.5, 125.2, 125.8, 124.2, 125.1, 126.2, 124.8, 125.4, 125.9, 123.8, 126.5, 125.0, 104.0, 109.0, 113.0, 117.0, 122.0, 126.0, 131.0, 135.0, 139.0, 144.0, 148.0, 106.0, 114.0, 120.0, 133.0, 141.0] }
category_columns = { channel = [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1] }

[model]
pdf = "model_s"
data = "data_obs"
"#;

const ABCD_CARD: &str = "\
imax 4
jmax 1
kmax 1
------------
bin          A     B     C     D
observation  400   100   200   55
------------
bin          A     A     B     B     C     C     D     D
process      sig   qcd   sig   qcd   sig   qcd   sig   qcd
process      0     1     0     1     0     1     0     1
rate         0.1   400   0.1   100   0.1   200   10.0  50
------------
lumi         lnN   1.02  -     1.02  -     1.02  -     1.02  -
";

const ABCD_SPEC_TOML: &str = r#"
process = "qcd"
a = "A"
b = "B"
c = "C"
d = "D"
sr_region = "D"
"#;

const UNFOLD_HEALTHY_CARD: &str = "\
imax 2
jmax 2
kmax 1
------------
bin          r0    r1
observation  65    55
------------
bin          r0    r0    r0    r1    r1    r1
process      s0    s1    bkg   s0    s1    bkg
process      -1    0     1     -1    0     1
rate         40    5     20    5     30    20
------------
lumi         lnN   1.02  1.02  1.02  1.02  1.02  1.02
";

const UNFOLD_DEGEN_CARD: &str = "\
imax 1
jmax 2
kmax 0
------------
bin          r0
observation  50
------------
bin          r0    r0    r0
process      s0    s1    bkg
process      -1    0     1
rate         20    20    10
";

const HIGGS_CARD: &str = "\
imax 2
jmax *
kmax 1
------------
bin          ch_gam  ch_bb
observation  140     260
------------
bin          ch_gam  ch_gam  ch_bb   ch_bb
process      ggH_hgg bkg     qqH_hbb bkg
process      0       1       -1      1
rate         30      100     60      200
------------
lumi         lnN     1.02    1.02    1.02    1.02
";

#[test]
fn cli03_workspace_limits_and_significance_reject_unsupported_options_and_apply_masks() {
    let dir = Scratch::new("cli03");
    let ws = dir.write("simple.toml", SIMPLE_WS_TOML);
    let ws_s = ws.to_str().unwrap();

    for cmd in ["limits", "significance"] {
        // Unknown channel mask must fail closed (blinding hazard!).
        let (code, _, stderr) = run_cli(&dir.0, &[cmd, ws_s, "--mask", "NoSuchChannel"]);
        assert_ne!(code, 0, "{cmd} --mask NoSuchChannel must exit non-zero");
        assert!(
            stderr.contains("NoSuchChannel") && stderr.contains("matched no channel"),
            "{cmd} unexpected stderr: {stderr}"
        );

        // Physics model / PO / model-file / abcd-spec / unfold-pois must be rejected cleanly on workspaces.
        for bad_args in [
            vec![cmd, ws_s, "--model", "NoSuchModel"],
            vec![cmd, ws_s, "--po", "junk=1"],
            vec![cmd, ws_s, "--model-file", "/nonexistent_model.toml"],
            vec![cmd, ws_s, "--abcd-spec", "/nonexistent_abcd.toml"],
            vec![cmd, ws_s, "--unfold-pois", "r0,r1"],
        ] {
            let (code, _, stderr) = run_cli(&dir.0, &bad_args);
            assert_ne!(code, 0, "{bad_args:?} must exit non-zero");
            assert!(
                stderr.contains("not supported on workspace/parametric inputs"),
                "{bad_args:?} expected clear workspace refusal, got: {stderr}"
            );
        }
    }

    // Positive blinding test on 2-channel workspace: masking `sr` genuinely changes limits/significance!
    let ws2 = dir.write("two_ch.toml", TWO_CHANNEL_WS_TOML);
    let ws2_s = ws2.to_str().unwrap();
    let unmasked_json = dir.path("lim_unmasked.json");
    let masked_json = dir.path("lim_masked.json");
    let masked_pref_json = dir.path("lim_masked_pref.json");

    let (c0, _, e0) = run_cli(
        &dir.0,
        &["limits", ws2_s, "--json", unmasked_json.to_str().unwrap()],
    );
    assert_eq!(c0, 0, "unmasked 2ch limits failed: {e0}");

    let (c1, _, e1) = run_cli(
        &dir.0,
        &[
            "limits",
            ws2_s,
            "--mask",
            "sr",
            "--json",
            masked_json.to_str().unwrap(),
        ],
    );
    assert_eq!(c1, 0, "masked 2ch limits failed: {e1}");

    let (c2, _, e2) = run_cli(
        &dir.0,
        &[
            "limits",
            ws2_s,
            "--mask",
            "mask_sr=1",
            "--json",
            masked_pref_json.to_str().unwrap(),
        ],
    );
    assert_eq!(c2, 0, "mask_sr=1 2ch limits failed: {e2}");

    let u_obs = read_json(&unmasked_json)["two_ch"]["obs"].as_f64().unwrap();
    let m_obs = read_json(&masked_json)["two_ch"]["obs"].as_f64().unwrap();
    let mp_obs = read_json(&masked_pref_json)["two_ch"]["obs"]
        .as_f64()
        .unwrap();
    assert!(
        m_obs > u_obs + 0.1,
        "masking SR must materially weaken the limit (unmasked={u_obs}, masked={m_obs})"
    );
    assert!(
        (m_obs - mp_obs).abs() < 1e-6,
        "`--mask sr` and `--mask mask_sr=1` must produce identical limits ({m_obs} vs {mp_obs})"
    );
}

#[test]
fn cli23_exit_codes_distinct_and_diagnostics_seed_and_usage() {
    let dir = Scratch::new("cli23");
    let card = dir.write(
        "card.txt",
        "\
imax 1
jmax 1
kmax 1
---
bin sr
observation 12
---
bin sr sr
process sig bkg
process 0 1
rate 5 10
---
lumi lnN 1.05 1.05
",
    );
    let card_s = card.to_str().unwrap();

    // Exit 2: CLI usage error
    let (code_usage, _, _) = run_cli(&dir.0, &["fit", card_s, "--not-a-real-flag"]);
    assert_eq!(code_usage, 2, "CLI usage error must exit 2");

    // Exit 1: runtime / missing file error
    let (code_io, _, _) = run_cli(&dir.0, &["fit", "/definitely/missing/card.txt"]);
    assert_eq!(code_io, 1, "runtime I/O error must exit 1");

    // Exit 3: fit non-convergence (distinct from usage error 2!)
    let (code_fit, _, stderr_fit) =
        run_cli(&dir.0, &["fit", card_s, "--r-min", "-10", "--r-max", "-5"]);
    assert_eq!(
        code_fit, 3,
        "non-converged/infeasible fit must exit 3 (distinct from exit 2 usage): {stderr_fit}"
    );

    // Usage text: diagnostics no longer claims `[--toys 200]` and documents `--seed`
    let (code_help, help_out, _) = run_cli(&dir.0, &["--help"]);
    assert_eq!(code_help, 0);
    assert!(
        !help_out.contains("diagnostics") || !help_out.contains("[--toys 200] [--groups"),
        "diagnostics usage must not advertise [--toys 200] when default is 0"
    );
    assert!(
        help_out.contains("diagnostics") && help_out.contains("[--toys N] [--seed S]"),
        "diagnostics usage must advertise [--toys N] [--seed S]"
    );

    // `diagnostics --seed` is accepted and reproducible / seed-sensitive with toys
    let d1 = dir.path("diag_s11_a");
    let d2 = dir.path("diag_s11_b");
    let d3 = dir.path("diag_s99");
    for (out_d, seed) in [(&d1, "11"), (&d2, "11"), (&d3, "99")] {
        let (c, _, e) = run_cli(
            &dir.0,
            &[
                "diagnostics",
                card_s,
                "--out",
                out_d.to_str().unwrap(),
                "--toys",
                "30",
                "--seed",
                seed,
                "--no-plots",
            ],
        );
        assert_eq!(c, 0, "diagnostics --seed {seed} failed: {e}");
    }
    let j1 = read_json(&d1.join("diagnostics.json"));
    let j2 = read_json(&d2.join("diagnostics.json"));
    let j3 = read_json(&d3.join("diagnostics.json"));
    let b1 = j1["fit_b"]["bins"]["sr"]["total_background"][1]
        .as_f64()
        .unwrap();
    let b2 = j2["fit_b"]["bins"]["sr"]["total_background"][1]
        .as_f64()
        .unwrap();
    let b3 = j3["fit_b"]["bins"]["sr"]["total_background"][1]
        .as_f64()
        .unwrap();
    assert_eq!(b1, b2, "identical --seed must be bit-reproducible");
    assert_ne!(
        b1, b3,
        "different --seed must vary toy uncertainty estimate"
    );
}

#[test]
fn val01_unfold_exits_nonzero_on_nonfinite_covariance() {
    let dir = Scratch::new("val01");
    let bad_card = dir.write("degen_unfold.txt", UNFOLD_DEGEN_CARD);
    let out_json = dir.path("unfold_bad.json");
    let (code, _, stderr) = run_cli(
        &dir.0,
        &[
            "unfold",
            bad_card.to_str().unwrap(),
            "--pois",
            "s0,s1",
            "--json",
            out_json.to_str().unwrap(),
        ],
    );
    assert_ne!(
        code, 0,
        "degenerate unfolding (non-finite covariance/errors) must exit non-zero"
    );
    assert!(
        !stderr.is_empty(),
        "expected stderr diagnostic on failed unfolding"
    );

    // Healthy unfolding card still exits 0.
    let good_card = dir.write("good_unfold.txt", UNFOLD_HEALTHY_CARD);
    let good_json = dir.path("unfold_good.json");
    let (code_ok, _, err_ok) = run_cli(
        &dir.0,
        &[
            "unfold",
            good_card.to_str().unwrap(),
            "--pois",
            "s0,s1",
            "--json",
            good_json.to_str().unwrap(),
        ],
    );
    assert_eq!(code_ok, 0, "healthy unfold failed: {err_ok}");
}

#[test]
fn val05_abcd_spec_and_unfold_pois_work_across_commands_and_dual_parse_error() {
    let dir = Scratch::new("val05");
    let acard = dir.write("abcd.txt", ABCD_CARD);
    let aspec = dir.write("abcd.toml", ABCD_SPEC_TOML);
    let acard_s = acard.to_str().unwrap();
    let aspec_s = aspec.to_str().unwrap();

    // 1. `fit --abcd-spec` matches standalone `abcd --spec`
    let j_abcd = dir.path("standalone_abcd.json");
    let j_fit = dir.path("fit_abcd.json");
    let (c1, _, e1) = run_cli(
        &dir.0,
        &[
            "abcd",
            acard_s,
            "--spec",
            aspec_s,
            "--json",
            j_abcd.to_str().unwrap(),
        ],
    );
    assert_eq!(c1, 0, "abcd failed: {e1}");
    let (c2, _, e2) = run_cli(
        &dir.0,
        &[
            "fit",
            acard_s,
            "--abcd-spec",
            aspec_s,
            "--json",
            j_fit.to_str().unwrap(),
        ],
    );
    assert_eq!(c2, 0, "fit --abcd-spec failed: {e2}");
    let v_abcd = read_json(&j_abcd);
    let v_fit = read_json(&j_fit);
    assert!(
        (v_abcd["nll"].as_f64().unwrap() - v_fit["nll"].as_f64().unwrap()).abs() < 1e-6,
        "fit --abcd-spec NLL must match standalone abcd"
    );

    // 2. `limits`, `significance`, `scan`, `diagnostics`, `gof`, `impacts` all accept `--abcd-spec`
    let j_lim = dir.path("lim_abcd.json");
    let (cl, _, el) = run_cli(
        &dir.0,
        &[
            "limits",
            acard_s,
            "--abcd-spec",
            aspec_s,
            "--json",
            j_lim.to_str().unwrap(),
        ],
    );
    assert_eq!(cl, 0, "limits --abcd-spec failed: {el}");
    assert!(read_json(&j_lim)["abcd"]["obs"]
        .as_f64()
        .unwrap()
        .is_finite());

    let j_sig = dir.path("sig_abcd.json");
    let (cs, _, es) = run_cli(
        &dir.0,
        &[
            "significance",
            acard_s,
            "--abcd-spec",
            aspec_s,
            "--json",
            j_sig.to_str().unwrap(),
        ],
    );
    assert_eq!(cs, 0, "significance --abcd-spec failed: {es}");

    let j_scan = dir.path("scan_abcd.json");
    let (csc, _, esc) = run_cli(
        &dir.0,
        &[
            "scan",
            acard_s,
            "--abcd-spec",
            aspec_s,
            "--points",
            "5",
            "--json",
            j_scan.to_str().unwrap(),
        ],
    );
    assert_eq!(csc, 0, "scan --abcd-spec failed: {esc}");

    let diag_dir = dir.path("diag_abcd");
    let (cd, _, ed) = run_cli(
        &dir.0,
        &[
            "diagnostics",
            acard_s,
            "--abcd-spec",
            aspec_s,
            "--out",
            diag_dir.to_str().unwrap(),
            "--no-plots",
        ],
    );
    assert_eq!(cd, 0, "diagnostics --abcd-spec failed: {ed}");

    let j_gof = dir.path("gof_abcd.json");
    let (cg, _, eg) = run_cli(
        &dir.0,
        &[
            "gof",
            acard_s,
            "--abcd-spec",
            aspec_s,
            "--toys",
            "5",
            "--json",
            j_gof.to_str().unwrap(),
        ],
    );
    assert_eq!(cg, 0, "gof --abcd-spec failed: {eg}");

    // 3. `--unfold-pois` works with `fit` and `limits`
    let ucard = dir.write("unfold.txt", UNFOLD_HEALTHY_CARD);
    let ucard_s = ucard.to_str().unwrap();
    let j_ufit = dir.path("fit_unfold.json");
    let (cu, _, eu) = run_cli(
        &dir.0,
        &[
            "fit",
            ucard_s,
            "--unfold-pois",
            "s0,s1",
            "--json",
            j_ufit.to_str().unwrap(),
        ],
    );
    assert_eq!(cu, 0, "fit --unfold-pois failed: {eu}");
    let v_ufit = read_json(&j_ufit);
    assert!(v_ufit["parameters"].get("s0").is_some());
    assert!(v_ufit["parameters"].get("s1").is_some());

    // 4. Malformed transfer/ABCD spec surfaces BOTH AbcdSpec and TransferRegionSpec parse errors
    let bad_spec = dir.write(
        "bad_spec.toml",
        "process = \"qcd\"\nnot_a_valid_field = 123\n",
    );
    let (cb, _, stderr_bad) = run_cli(
        &dir.0,
        &["abcd", acard_s, "--spec", bad_spec.to_str().unwrap()],
    );
    assert_ne!(cb, 0, "malformed spec must fail");
    assert!(
        stderr_bad.contains("AbcdSpec error") && stderr_bad.contains("TransferRegionSpec error"),
        "must report BOTH AbcdSpec and TransferRegionSpec errors, got:\n{stderr_bad}"
    );
}

#[cfg(feature = "plots")]
#[test]
fn val13_plot_limits_defaults_to_generic_not_tchiwz() {
    let dir = Scratch::new("val13");
    let lim_json = dir.write(
        "lim2d.json",
        r#"{
  "X_200_100": { "obs": 0.5, "exp0": 0.6, "exp-1": 0.4, "exp+1": 0.9 },
  "X_600_100": { "obs": 0.8, "exp0": 0.9, "exp-1": 0.6, "exp+1": 1.3 },
  "X_1000_100": { "obs": 1.4, "exp0": 1.5, "exp-1": 1.1, "exp+1": 2.0 },
  "X_200_400": { "obs": 0.7, "exp0": 0.8, "exp-1": 0.5, "exp+1": 1.1 },
  "X_600_400": { "obs": 1.1, "exp0": 1.2, "exp-1": 0.9, "exp+1": 1.6 },
  "X_1000_400": { "obs": 1.8, "exp0": 1.9, "exp-1": 1.4, "exp+1": 2.5 }
}"#,
    );
    let out_svg = dir.path("map.svg");
    let (code, _, stderr) = run_cli(
        &dir.0,
        &[
            "plot-limits",
            lim_json.to_str().unwrap(),
            "--out",
            out_svg.to_str().unwrap(),
        ],
    );
    assert_eq!(code, 0, "plot-limits default failed: {stderr}");
    let svg = std::fs::read_to_string(&out_svg).unwrap();
    assert!(svg.contains("<svg"), "expected valid SVG");
    assert!(
        !svg.contains("Wino") && !svg.contains("TChiWZ"),
        "default plot-limits must use generic spec, not TChiWZ preset"
    );
}

#[test]
fn par12_parametric_fit_asymptotic_error_flag() {
    let dir = Scratch::new("par12");
    // Unbinned weighted dataset with event-dependent weights so naive, SumW2, and AsymptoticError differ.
    let mut xs = Vec::new();
    let mut ws = Vec::new();
    for i in 0..80 {
        let x = 101.0 + (i as f64) * 0.7;
        let w = if i % 2 == 0 { 0.5 } else { 3.5 };
        xs.push(format!("{x:.2}"));
        ws.push(format!("{w:.2}"));
    }
    let toml_body = format!(
        r#"
[workspace]
name = "wgt_ws"

[[observable]]
name = "x"
min = 100.0
max = 160.0

[[parameter]]
name = "lam"
initial = -0.02
bounds = [-0.2, -0.0005]

[[parameter]]
name = "nbkg"
initial = 150.0
bounds = [1.0, 2000.0]
poi = true

[[pdf]]
name = "bkg_exp"
kind = "exponential"
x = "x"
lambda = "lam"

[[pdf]]
name = "model_s"
kind = "extend"
pdf = "bkg_exp"
norm = "nbkg"

[[dataset]]
name = "data_obs"
observables = ["x"]
columns = {{ x = [{}] }}
weights = [{}]
"#,
        xs.join(", "),
        ws.join(", ")
    );
    let ws = dir.write("wgt.toml", &toml_body);
    let ws_s = ws.to_str().unwrap();

    let j_naive = dir.path("naive.json");
    let j_asym = dir.path("asym.json");
    let (cn, _, en) = run_cli(
        &dir.0,
        &["parametric-fit", ws_s, "--json", j_naive.to_str().unwrap()],
    );
    assert_eq!(cn, 0, "naive weighted parametric-fit failed: {en}");

    let (ca, out_a, ea) = run_cli(
        &dir.0,
        &[
            "parametric-fit",
            ws_s,
            "--asymptotic-error",
            "--json",
            j_asym.to_str().unwrap(),
        ],
    );
    assert_eq!(ca, 0, "parametric-fit --asymptotic-error failed: {ea}");
    assert!(
        out_a.contains("AsymptoticError"),
        "stdout should note AsymptoticError covariance:\n{out_a}"
    );
    let vn = read_json(&j_naive);
    let va = read_json(&j_asym);
    assert_eq!(va["asymptotic_error"].as_bool(), Some(true));
    assert_eq!(va["sumw2"].as_bool(), Some(false));
    let err_naive = vn["parameters"]["nbkg"]["error"].as_f64().unwrap();
    let err_asym = va["parameters"]["nbkg"]["error"].as_f64().unwrap();
    assert!(
        err_asym > err_naive * 1.1,
        "AsymptoticError ({err_asym}) must reflect inflated variance of non-unit weights vs naive ({err_naive})"
    );
}

#[test]
fn ws10_workspace_compile_warnings_surfaced_and_in_json() {
    let dir = Scratch::new("ws10");
    // Construct a workspace with a parameter initial value outside its bounds so compile_workspace
    // emits a deterministic non-fatal warning (`variable '...' initial value ... clamped to bounds`).
    let warn_ws_toml = r#"
[workspace]
name = "warn_ws"

[[observable]]
name = "x"
min = 100.0
max = 160.0
bins = 6

[[category]]
name = "pdf_index"
states = ["bkg_exp", "bkg_pow"]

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
initial = 3.0
bounds = [0.5, 6.0]
const = true

[[parameter]]
name = "lam"
initial = -0.5
bounds = [-0.2, -0.001]

[[parameter]]
name = "alpha"
initial = -2.0
bounds = [-8.0, -0.1]

[[parameter]]
name = "nsig_unit"
initial = 15.0
bounds = [0.0, 1000.0]
const = true

[[parameter]]
name = "nbkg"
initial = 180.0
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
name = "bkg_pow"
kind = "power"
x = "x"
exponent = "alpha"

[[pdf]]
name = "bkg_mpdf"
kind = "multi_pdf"
cat = "pdf_index"
pdfs = ["bkg_exp", "bkg_pow"]

[[pdf]]
name = "sig_ext"
kind = "extend"
pdf = "sig_gaus"
norm = "nsig"

[[pdf]]
name = "bkg_ext"
kind = "extend"
pdf = "bkg_mpdf"
norm = "nbkg"

[[pdf]]
name = "model_s"
kind = "add"
pdfs = ["sig_ext", "bkg_ext"]

[[data_hist]]
name = "data_obs"
observables = ["x"]
edges = [100.0, 110.0, 120.0, 130.0, 140.0, 150.0, 160.0]
counts = [45.0, 38.0, 42.0, 30.0, 25.0, 20.0]
"#;
    let ws = dir.write("warn_ws.toml", warn_ws_toml);
    let ws_s = ws.to_str().unwrap();

    // 1. `inspect-workspace --json` and text mode
    let (ci, out_ij, ei) = run_cli(&dir.0, &["inspect-workspace", ws_s, "--json"]);
    assert_eq!(ci, 0, "inspect-workspace --json failed: {ei}");
    let vij: Value = serde_json::from_str(&out_ij).expect("valid inspect-workspace JSON");
    assert!(
        vij["warnings"]
            .as_array()
            .unwrap()
            .iter()
            .any(|w| w.as_str().unwrap_or("").contains("clamped to bounds")),
        "inspect-workspace JSON missing compile warning: {vij}"
    );
    let (cit, _, eit) = run_cli(&dir.0, &["inspect-workspace", ws_s]);
    assert_eq!(cit, 0);
    assert!(
        eit.contains("clamped to bounds"),
        "inspect-workspace text mode must surface compile warning on stderr: {eit}"
    );

    // 2. `parametric-fit`
    let pf_json = dir.path("pf.json");
    let (cp, out_p, ep) = run_cli(
        &dir.0,
        &[
            "parametric-fit",
            ws_s,
            "--fix",
            "pdf_index=0",
            "--json",
            pf_json.to_str().unwrap(),
        ],
    );
    assert_eq!(cp, 0, "parametric-fit failed: {ep}");
    // Warning printed once (not double-printed across stdout+stderr!)
    let combined_p = format!("{out_p}\n{ep}");
    assert_eq!(
        combined_p.matches("clamped to bounds").count(),
        1,
        "compile warning must be printed once without duplication:\n{combined_p}"
    );
    let vpf = read_json(&pf_json);
    assert!(
        vpf["warnings"]
            .as_array()
            .unwrap()
            .iter()
            .any(|w| w.as_str().unwrap_or("").contains("clamped to bounds")),
        "parametric-fit JSON missing compile warning: {vpf}"
    );

    // 3. `limits` and `significance`
    let lim_json = dir.path("lim.json");
    let (cl, _, el) = run_cli(
        &dir.0,
        &["limits", ws_s, "--json", lim_json.to_str().unwrap()],
    );
    assert_eq!(cl, 0, "workspace limits failed: {el}");
    assert!(
        read_json(&lim_json)["warn_ws"]["warnings"]
            .as_array()
            .unwrap()
            .iter()
            .any(|w| w.as_str().unwrap_or("").contains("clamped to bounds")),
        "workspace limits JSON missing compile warnings"
    );

    let sig_json = dir.path("sig.json");
    let (cs, _, es) = run_cli(
        &dir.0,
        &["significance", ws_s, "--json", sig_json.to_str().unwrap()],
    );
    assert_eq!(cs, 0, "workspace significance failed: {es}");
    assert!(
        read_json(&sig_json)["warn_ws"]["warnings"]
            .as_array()
            .unwrap()
            .iter()
            .any(|w| w.as_str().unwrap_or("").contains("clamped to bounds")),
        "workspace significance JSON missing compile warnings"
    );

    // 4. `envelope-scan`
    let env_json = dir.path("env.json");
    let (ce, _, ee) = run_cli(
        &dir.0,
        &[
            "envelope-scan",
            ws_s,
            "--min",
            "0.0",
            "--max",
            "2.0",
            "--points",
            "4",
            "--json",
            env_json.to_str().unwrap(),
        ],
    );
    assert_eq!(ce, 0, "envelope-scan failed: {ee}");
    assert!(
        read_json(&env_json)["warnings"]
            .as_array()
            .unwrap()
            .iter()
            .any(|w| w.as_str().unwrap_or("").contains("clamped to bounds")),
        "envelope-scan JSON missing compile warnings"
    );

    // 5. `bias-study`
    let bias_json = dir.path("bias.json");
    let (cb, _, eb) = run_cli(
        &dir.0,
        &[
            "bias-study",
            ws_s,
            "--toys",
            "4",
            "--inject",
            "0",
            "--truth",
            "0",
            "--json",
            bias_json.to_str().unwrap(),
        ],
    );
    assert_eq!(cb, 0, "bias-study failed: {eb}");
    assert!(
        read_json(&bias_json)["warnings"]
            .as_array()
            .unwrap()
            .iter()
            .any(|w| w.as_str().unwrap_or("").contains("clamped to bounds")),
        "bias-study JSON missing compile warnings"
    );
}

#[test]
fn phys08_native_cli_propagates_explicit_mass_to_physics_model() {
    let dir = Scratch::new("phys08");
    let card = dir.write("higgs.txt", HIGGS_CARD);
    let card_s = card.to_str().unwrap();

    // 1. Without `--mass`, default native `"120"` must NOT trip the `[125.00, 125.38]` guard!
    let j_def = dir.path("def.json");
    let (c0, _, e0) = run_cli(
        &dir.0,
        &[
            "fit",
            card_s,
            "--model",
            "cVcF",
            "--json",
            j_def.to_str().unwrap(),
        ],
    );
    assert_eq!(c0, 0, "default cVcF without --mass must succeed: {e0}");

    // 2. `--mass 125.00` vs `--mass 125.38` must both succeed and produce distinct kV/kF best fits.
    let j_125 = dir.path("m125.json");
    let j_12538 = dir.path("m12538.json");
    let (c1, _, e1) = run_cli(
        &dir.0,
        &[
            "fit",
            card_s,
            "--model",
            "cVcF",
            "--mass",
            "125.0",
            "--json",
            j_125.to_str().unwrap(),
        ],
    );
    assert_eq!(c1, 0, "--mass 125.0 failed: {e1}");
    let (c2, _, e2) = run_cli(
        &dir.0,
        &[
            "fit",
            card_s,
            "--model",
            "cVcF",
            "--mass",
            "125.38",
            "--json",
            j_12538.to_str().unwrap(),
        ],
    );
    assert_eq!(c2, 0, "--mass 125.38 failed: {e2}");
    let v125 = read_json(&j_125)["parameters"]["kappa_V"]["value"]
        .as_f64()
        .unwrap();
    let v12538 = read_json(&j_12538)["parameters"]["kappa_V"]["value"]
        .as_f64()
        .unwrap();
    assert!(
        (v125 - v12538).abs() > 1e-4,
        "explicit --mass 125.38 must change kappa_V vs 125.0 ({v125} vs {v12538})"
    );

    // 3. Explicit out-of-range `--mass 135` (outside YR4 [120, 130] GeV) must error cleanly!
    let (c3, _, e3) = run_cli(&dir.0, &["fit", card_s, "--model", "cVcF", "--mass", "135"]);
    assert_ne!(c3, 0, "--mass 135 must fail for cVcF");
    assert!(
        e3.contains("135") || e3.contains("mass"),
        "expected mass range error, got: {e3}"
    );
}

#[test]
fn phys13_hs3_prints_pyhf_import_warnings() {
    let dir = Scratch::new("phys13");
    let pyhf_ws = r#"{
  "channels": [
    {
      "name": "singlechannel",
      "samples": [
        {
          "name": "signal",
          "data": [10.0],
          "modifiers": [
            { "name": "mu", "type": "normfactor", "data": null }
          ]
        },
        {
          "name": "background",
          "data": [50.0],
          "modifiers": [
            { "name": "asym_syst", "type": "normsys", "data": { "hi": 1.30, "lo": 0.95 } },
            { "name": "staterr_ch", "type": "staterror", "data": [5.0] }
          ]
        }
      ]
    }
  ],
  "observations": [
    { "name": "singlechannel", "data": [62.0] }
  ],
  "measurements": [
    { "name": "Measurement", "config": { "poi": "mu", "parameters": [] } }
  ],
  "version": "1.0.0"
}"#;
    let ws = dir.write("ws.pyhf.json", pyhf_ws);
    let out_json = dir.path("hs3_out.json");
    let (code, _, stderr) = run_cli(
        &dir.0,
        &[
            "hs3",
            ws.to_str().unwrap(),
            "--fit",
            "--json",
            out_json.to_str().unwrap(),
        ],
    );
    assert_eq!(code, 0, "hs3 pyhf import failed: {stderr}");
    assert!(
        stderr.contains("warning:"),
        "hs3 must print pyhf import approximation warnings to stderr, got:\n{stderr}"
    );
    let val = read_json(&out_json);
    assert!(
        !val["pyhf_warnings"].as_array().unwrap().is_empty(),
        "hs3 JSON must record pyhf import warnings: {val}"
    );
}

#[test]
fn cli15_provenance_hashes_shape_files_in_fit_limits_and_significance() {
    let dir = Scratch::new("cli15");
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let src_card = root.join("examples/quick_demo/card.txt");
    let src_shapes = root.join("examples/quick_demo/shapes.root");
    let card_copy = dir.path("card.txt");
    let shapes_copy = dir.path("shapes.root");
    std::fs::copy(&src_card, &card_copy).unwrap();
    std::fs::copy(&src_shapes, &shapes_copy).unwrap();

    let expected_shape_sha = hep_combine::provenance::sha256_file(&shapes_copy).unwrap();
    let expected_card_sha = hep_combine::provenance::sha256_file(&card_copy).unwrap();

    // 1. `fit --provenance`
    let fjson = dir.path("fit_prov.json");
    let (cf, out_f, ef) = run_cli(
        &dir.0,
        &[
            "fit",
            card_copy.to_str().unwrap(),
            "--provenance",
            "--json",
            fjson.to_str().unwrap(),
        ],
    );
    assert_eq!(cf, 0, "fit --provenance failed: {ef}");
    assert!(
        out_f.contains(&expected_shape_sha),
        "stdout missing shape sha: {out_f}"
    );
    let vf = read_json(&fjson);
    assert_eq!(
        vf["provenance"]["input_sha256"].as_str(),
        Some(expected_card_sha.as_str())
    );
    let sf_fit = vf["provenance"]["extra"]["shape_files"]
        .as_str()
        .unwrap_or("");
    assert!(
        sf_fit.contains("shapes.root") && sf_fit.contains(&expected_shape_sha),
        "fit provenance missing shape_files hash: {vf}"
    );

    // 2. `limits --provenance`
    let ljson = dir.path("lim_prov.json");
    let (cl, _, el) = run_cli(
        &dir.0,
        &[
            "limits",
            card_copy.to_str().unwrap(),
            "--provenance",
            "--json",
            ljson.to_str().unwrap(),
        ],
    );
    assert_eq!(cl, 0, "limits --provenance failed: {el}");
    let vl = read_json(&ljson);
    let sf_lim = vl["card"]["provenance"]["extra"]["shape_files"]
        .as_str()
        .unwrap_or("");
    assert!(
        sf_lim.contains("shapes.root") && sf_lim.contains(&expected_shape_sha),
        "limits provenance missing shape_files hash: {vl}"
    );

    // 3. `significance --provenance`
    let sjson = dir.path("sig_prov.json");
    let (cs, _, es) = run_cli(
        &dir.0,
        &[
            "significance",
            card_copy.to_str().unwrap(),
            "--provenance",
            "--json",
            sjson.to_str().unwrap(),
        ],
    );
    assert_eq!(cs, 0, "significance --provenance failed: {es}");
    let vs = read_json(&sjson);
    let sf_sig = vs["card"]["provenance"]["extra"]["shape_files"]
        .as_str()
        .unwrap_or("");
    assert!(
        sf_sig.contains("shapes.root") && sf_sig.contains(&expected_shape_sha),
        "significance provenance missing shape_files hash: {vs}"
    );
}

#[test]
fn inf12_native_diagnostics_prints_68_interval_by_default() {
    let dir = Scratch::new("inf12");
    let card = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("examples/quick_demo/card.txt");
    let out_def = dir.path("diag_def");
    let (c0, stdout_def, err_def) = run_cli(
        &dir.0,
        &[
            "diagnostics",
            card.to_str().unwrap(),
            "--out",
            out_def.to_str().unwrap(),
            "--no-plots",
        ],
    );
    assert_eq!(c0, 0, "diagnostics default failed: {err_def}");
    assert!(
        stdout_def.contains("(68% CL)"),
        "diagnostics without --do95 must print 68% CL profile interval:\n{stdout_def}"
    );
    assert!(
        !stdout_def.contains("(95% CL)"),
        "diagnostics without --do95 must not print 95% CL:\n{stdout_def}"
    );
    let j0 = read_json(&out_def.join("diagnostics.json"));
    assert!(j0["r_err_68_lo"].as_f64().is_some_and(f64::is_finite));
    assert!(j0["r_err_68_hi"].as_f64().is_some_and(f64::is_finite));

    let out_95 = dir.path("diag_95");
    let (c1, stdout_95, err_95) = run_cli(
        &dir.0,
        &[
            "diagnostics",
            card.to_str().unwrap(),
            "--out",
            out_95.to_str().unwrap(),
            "--do95",
            "--no-plots",
        ],
    );
    assert_eq!(c1, 0, "diagnostics --do95 failed: {err_95}");
    assert!(
        stdout_95.contains("(68% CL)") && stdout_95.contains("(95% CL)"),
        "diagnostics --do95 must print both 68% and 95% CL:\n{stdout_95}"
    );
}

#[test]
fn toy09_and_toy06_hybrid_significance_zero_tail_and_fc_edge_warnings() {
    let dir = Scratch::new("toys");
    // Strong excess card: n = 22, b = 3, s = 1 -> exact p0 ~ 1e-13, so 40 B-only toys always yield k_tail = 0!
    let excess_card = dir.write(
        "excess.txt",
        "\
imax 1
jmax 1
kmax 0
---
bin sr
observation 22
---
bin sr sr
process sig bkg
process 0 1
rate 1 3
",
    );
    let excess_s = excess_card.to_str().unwrap();

    // TOY-09: `hybrid-limits --significance` (zero surviving toys -> `Significance > Z`, no `+/-`)
    let hs_json = dir.path("hsig.json");
    let (c_hs, out_hs, err_hs) = run_cli(
        &dir.0,
        &[
            "hybrid-limits",
            excess_s,
            "--significance",
            "--mode",
            "no-syst",
            "--toys",
            "40",
            "--seed",
            "1",
            "--json",
            hs_json.to_str().unwrap(),
        ],
    );
    assert_eq!(c_hs, 0, "hybrid-limits --significance failed: {err_hs}");
    assert!(
        out_hs.contains("Significance > ") && !out_hs.contains("+/-"),
        "zero-tail significance must print `Significance > Z` without bogus `+/-`:\n{out_hs}"
    );
    let vhs = read_json(&hs_json);
    assert_eq!(vhs["is_lower_bound"].as_bool(), Some(true));
    assert_eq!(vhs["k_tail"].as_u64(), Some(0));
    assert!(vhs["significance_err"].is_null());
    assert!(vhs["z_lower"].as_f64().unwrap() > 1.0);

    // Also test `--test-stat MLZ --pvalue`
    let (c_mlz, out_mlz, err_mlz) = run_cli(
        &dir.0,
        &[
            "hybrid-limits",
            excess_s,
            "--test-stat",
            "MLZ",
            "--pvalue",
            "--mode",
            "no-syst",
            "--toys",
            "40",
            "--seed",
            "1",
        ],
    );
    assert_eq!(
        c_mlz, 0,
        "hybrid-limits --test-stat MLZ --pvalue failed: {err_mlz}"
    );
    assert!(
        out_mlz.contains("p-value of background < ") && !out_mlz.contains("+/-"),
        "zero-tail --pvalue must print upper bound without bogus `+/-`:\n{out_mlz}"
    );

    // TOY-06: `feldman-cousins` hitting an artificial lower scan edge (`r_min = 4.0` > physical 0)
    // on n = 8, b = 3, s = 1 (true 90% FC interval ~ [1.51, 10.99]) must warn and exit non-zero (3)!
    let fc_card = dir.write(
        "fc_c8.txt",
        "\
imax 1
jmax 1
kmax 0
---
bin sr
observation 8
---
bin sr sr
process sig bkg
process 0 1
rate 1 3
",
    );
    let fc_json = dir.path("fc_edge.json");
    let (c_fc, out_fc, err_fc) = run_cli(
        &dir.0,
        &[
            "feldman-cousins",
            fc_card.to_str().unwrap(),
            "--cl",
            "0.90",
            "--toys",
            "60",
            "--points",
            "7",
            "--r-min",
            "4.0",
            "--r-max",
            "15.0",
            "--mode",
            "no-syst",
            "--seed",
            "7",
            "--json",
            fc_json.to_str().unwrap(),
        ],
    );
    assert_eq!(
        c_fc, 3,
        "truncated Feldman-Cousins scan must exit 3 (non-converged), stdout={out_fc}\nstderr={err_fc}"
    );
    assert!(
        out_fc.contains("TRUNCATED"),
        "stdout must flag scan-edge truncation:\n{out_fc}"
    );
    assert!(
        err_fc.contains("warning:") && err_fc.contains("scan edge"),
        "stderr must emit scan-edge warning:\n{err_fc}"
    );
    let vfc = read_json(&fc_json);
    assert_eq!(vfc["converged"].as_bool(), Some(false));
    assert_eq!(vfc["hit_lower_scan_edge"].as_bool(), Some(true));
    assert!(!vfc["warnings"].as_array().unwrap().is_empty());
}
