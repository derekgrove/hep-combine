//! The native and the `combine` command lines, and the API facade.

use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicUsize, Ordering};

use hep_root::columns::Kind;
use hep_root::{LocalFile, RootFile};

/// An unbinned workspace: a peak of `20 r` events, `r` from -30, over an exponential of `nbkg`.
const PEAK_WORKSPACE: &str = r#"
[workspace]
name = "peak"

[[observable]]
name = "x"
min = 100.0
max = 160.0
bins = 12

[[parameter]]
name = "r"
initial = 1.0
bounds = [-30.0, 10.0]
poi = true

[[parameter]]
name = "lam"
initial = -0.03
bounds = [-0.2, -0.001]

[[parameter]]
name = "nbkg"
initial = 200.0
bounds = [10.0, 2000.0]

[[formula]]
name = "nsig"
expr = "20 * r"

[[pdf]]
name = "peak"
kind = "gaussian"
x = "x"
mean = 125.0
sigma = 2.0

[[pdf]]
name = "falling"
kind = "exponential"
x = "x"
lambda = "lam"

[[pdf]]
name = "peak_ext"
kind = "extend"
pdf = "peak"
norm = "nsig"

[[pdf]]
name = "falling_ext"
kind = "extend"
pdf = "falling"
norm = "nbkg"

[[pdf]]
name = "model_s"
kind = "add"
pdfs = ["peak_ext", "falling_ext"]

[[data_hist]]
name = "data_obs"
observables = ["x"]
edges = [100.0, 105.0, 110.0, 115.0, 120.0, 125.0, 130.0, 135.0, 140.0, 145.0, 150.0, 155.0, 160.0]
counts = [30.0, 26.0, 23.0, 20.0, 24.0, 26.0, 18.0, 15.0, 13.0, 11.0, 10.0, 9.0]
"#;

/// A signal region and a control region with three nuisances.
const TWO_BIN_CARD: &str = "\
imax 2
jmax 1
kmax 3
bin SR CR
observation 12 40
bin SR SR CR CR
process sig bkg sig bkg
process 0 1 0 1
rate 5 8 0.5 42
lumi lnN 1.02 1.02 1.02 1.02
bk lnN - 1.1 - 1.1
sg lnN 1.05 - 1.05 -
";

/// A directory of the test's own, in which the program runs.
struct Scratch(PathBuf);

/// What a run printed, and how it ended.
struct Run {
    code: Option<i32>,
    stdout: String,
    stderr: String,
}

impl Scratch {
    fn new() -> Self {
        static COUNT: AtomicUsize = AtomicUsize::new(0);
        let n = COUNT.fetch_add(1, Ordering::Relaxed);
        let name = format!("hep-combine-hostile-commands-{}-{n}", std::process::id());
        let dir = std::env::temp_dir().join(name);
        std::fs::create_dir_all(&dir).unwrap();
        Self(dir)
    }

    fn with(files: &[(&str, &str)]) -> Self {
        let scratch = Self::new();
        for (name, text) in files {
            std::fs::write(scratch.0.join(name), text).unwrap();
        }
        scratch
    }

    /// Run the program with the words of `line`.
    fn run(&self, line: &str) -> Run {
        let output = Command::new(env!("CARGO_BIN_EXE_hep-combine"))
            .current_dir(&self.0)
            .args(line.split_whitespace())
            .output()
            .unwrap();
        let run = Run {
            code: output.status.code(),
            stdout: String::from_utf8(output.stdout).unwrap(),
            stderr: String::from_utf8(output.stderr).unwrap(),
        };
        assert!(!run.stderr.contains("panicked"), "{line}: {}", run.stderr);
        run
    }

    fn succeeds(&self, line: &str) -> Run {
        let run = self.run(line);
        assert_eq!(run.code, Some(0), "{line}: {}{}", run.stdout, run.stderr);
        run
    }

    /// The run of `line` fails, and says `message`.
    fn refuses(&self, line: &str, message: &str) {
        let run = self.run(line);
        assert!(
            run.code.is_some_and(|code| code != 0),
            "{line}: {}",
            run.stdout
        );
        assert!(run.stderr.contains(message), "{line}: {}", run.stderr);
    }

    /// A branch of the `limit` tree of `hepCombineTest.<method>.mH120.root`.
    fn limit_branch(&self, method: &str, branch: &str) -> Vec<f32> {
        let path = self.0.join(format!("hepCombineTest.{method}.mH120.root"));
        read_branch(&path, "limit", branch)
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn read_branch(path: &Path, tree: &str, branch: &str) -> Vec<f32> {
    let file = RootFile::open(LocalFile::open(path).unwrap()).unwrap();
    let tree = file.tree(tree).unwrap();
    let values = file
        .read_range(tree.branch(branch).unwrap(), 0, tree.entries)
        .unwrap();
    assert_eq!(values.kind, Kind::F32, "{branch}");
    let floats = values.bytes.chunks_exact(4);
    floats
        .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
        .collect()
}

/// `quantileExpected` of a point at `delta_nll` of the best fit, with two degrees of freedom.
fn p_value_of_two(delta_nll: f32) -> f32 {
    (-f64::from(delta_nll)).exp() as f32
}

#[track_caller]
fn assert_same(actual: f32, expected: f32) {
    let agree = (actual - expected).abs() <= 1e-5 * expected.abs();
    assert!(agree, "{actual} is not {expected}");
}

/// Combine's p-value of a point has one degree of freedom per scanned POI; the scans of a workspace had one for all.
#[test]
fn points_of_a_workspace_scan_have_a_degree_of_freedom_per_poi() {
    let scratch = Scratch::with(&[("ws.toml", PEAK_WORKSPACE)]);
    let base = "combine -M MultiDimFit ws.toml --redefineSignalPOIs r,nbkg --setParameterRanges r=0,2:nbkg=150,250";
    for algo in [
        "--algo fixed --fixedPointPOIs r=2,nbkg=180",
        "--algo grid --points 9",
        "--algo grid --points 9 --trackParameters lam",
    ] {
        scratch.succeeds(&format!("{base} {algo}"));
        let delta_nll = scratch.limit_branch("MultiDimFit", "deltaNLL");
        let quantile = scratch.limit_branch("MultiDimFit", "quantileExpected");
        assert!(delta_nll.len() > 1);
        for (&delta_nll, &quantile) in delta_nll.iter().zip(&quantile).skip(1) {
            assert_same(quantile, p_value_of_two(delta_nll));
        }
    }
}

/// A point without a likelihood (here a negative yield) is no point that agrees with the data: its p-value was 1, or
/// NaN, or its deltaNLL infinite, as the options would have it.
#[test]
fn points_without_a_likelihood_are_excluded() {
    let scratch = Scratch::with(&[("ws.toml", PEAK_WORKSPACE)]);
    for options in [
        "",
        "--trackParameters nbkg",
        "--redefineSignalPOIs r,nbkg",
        "--redefineSignalPOIs r,nbkg --trackParameters lam",
    ] {
        scratch.succeeds(&format!(
            "combine -M MultiDimFit ws.toml --algo grid --points 9 --setParameterRanges nbkg=10,300 {options}"
        ));
        let r = scratch.limit_branch("MultiDimFit", "r");
        let delta_nll = scratch.limit_branch("MultiDimFit", "deltaNLL");
        let quantile = scratch.limit_branch("MultiDimFit", "quantileExpected");
        assert!(r.iter().any(|&r| r <= -10.0));
        for k in 1..r.len() {
            if r[k] <= -10.0 {
                assert!(delta_nll[k].is_nan(), "{options}: {}", delta_nll[k]);
                assert_eq!(quantile[k], 0.0, "{options}");
            } else if r[k] > 0.0 {
                assert!(delta_nll[k].is_finite(), "{options}: {}", delta_nll[k]);
            }
        }
    }
}

/// Combine holds the POIs that `-P` leaves out where they are; with `--floatOtherPOIs 1` it fits them, and counts them
/// among the degrees of freedom (quirk Q012). The scans of a workspace fitted them always, and never counted them.
#[test]
fn a_workspace_scan_holds_the_pois_it_does_not_scan() {
    let scratch = Scratch::with(&[("ws.toml", PEAK_WORKSPACE)]);
    let scan = |options: &str| {
        scratch.succeeds(&format!(
            "combine -M MultiDimFit ws.toml --algo grid --points 4 --redefineSignalPOIs r,nbkg --setParameterRanges r=0,2 -P r {options}"
        ));
        let r = scratch.limit_branch("MultiDimFit", "r");
        let delta_nll = scratch.limit_branch("MultiDimFit", "deltaNLL");
        let quantile = scratch.limit_branch("MultiDimFit", "quantileExpected");
        (r, delta_nll, quantile)
    };
    let held = scan("");
    assert_eq!(held, scan("--freezeParameters nbkg"));
    let (floating_r, floating_nll, quantile) = scan("--floatOtherPOIs 1");
    assert_ne!(held.0[0], floating_r[0]);
    for (&delta_nll, &quantile) in floating_nll.iter().zip(&quantile).skip(1) {
        assert_same(quantile, p_value_of_two(delta_nll));
    }
    let (_, exact_nll, exact_quantile) = scan("--floatOtherPOIs 1 --quirks safe");
    assert_eq!(exact_nll, floating_nll);
    assert!(exact_quantile[1] < quantile[1]);
}

/// `contour` with a range for r that is none ended in a panic.
#[test]
fn contour_refuses_a_range_that_is_none() {
    let scratch = Scratch::with(&[("card.txt", TWO_BIN_CARD)]);
    for algo in ["grid", "contour2d", "cross", "none"] {
        for (range, message) in [
            ("--r-min nan", "contour: invalid POI bounds [NaN, inf]"),
            ("--r-max -1", "contour: invalid POI bounds [0, -1]"),
            ("--r-min 3 --r-max 2", "contour: invalid POI bounds [3, 2]"),
        ] {
            scratch.refuses(&format!("contour card.txt --algo {algo} {range}"), message);
        }
    }
}

/// Every command with `--fix` wants a number: `krylov-fit` held r at NaN and reported a fit that did not converge.
#[test]
fn a_parameter_is_fixed_at_a_finite_value() {
    let scratch = Scratch::with(&[("card.txt", TWO_BIN_CARD), ("ws.toml", PEAK_WORKSPACE)]);
    for command in [
        "fit card.txt",
        "krylov-fit card.txt",
        "fast-scan card.txt",
        "parametric-fit ws.toml",
    ] {
        for value in ["nan", "inf", "-inf"] {
            scratch.refuses(
                &format!("{command} --fix r={value}"),
                "--fix r: value must be finite",
            );
        }
        scratch.refuses(
            &format!("{command} --fix r=1x"),
            "--fix r: not a number: 1x",
        );
        scratch.refuses(
            &format!("{command} --fix r"),
            "--fix wants name=value, got r",
        );
    }
}
