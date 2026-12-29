//! The native and the `combine` command lines, and the API facade.

use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicUsize, Ordering};

use hep_combine::api::{
    asymptotic_limits, fit, profile_scan, significance, ApiLimitRule, BinnedModel, FitOptions,
    LimitsConfig, ScanConfig, SignificanceConfig,
};
use hep_combine::datacard;
use hep_combine::error::EngineError;
use hep_combine::html_viewer::{
    render_analysis_report_html, render_covariance_viewer_html, render_datacard_viewer_html,
    HtmlAnalysisReport, HtmlScanSeries,
};
use hep_combine::provenance::{sha256_hex, RunProvenance, Sha256};
use hep_root::columns::Kind;
use hep_root::{LocalFile, RootFile};
use nalgebra::DMatrix;
use serde_json::Value;

/// Binned parametric workspace: a Gaussian peak of `20 * r` events (`r >= -30`) over an
/// exponential background with yield `nbkg`.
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

    /// The names of the files in the directory, sorted.
    fn files(&self) -> Vec<String> {
        let entries = std::fs::read_dir(&self.0).unwrap();
        let mut names: Vec<String> = entries
            .map(|entry| entry.unwrap().file_name().into_string().unwrap())
            .collect();
        names.sort();
        names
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

/// Points with an undefined likelihood (here a negative yield) must be excluded (`deltaNLL = NaN`,
/// `quantileExpected = 0`), not treated as compatible with the data.
#[test]
fn points_with_undefined_likelihood_are_excluded() {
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

/// `contour` must reject invalid or inverted `r` bounds rather than panicking.
#[test]
fn contour_rejects_invalid_r_range() {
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

#[test]
fn non_datacard_input_is_rejected() {
    let scratch = Scratch::with(&[
        ("empty.txt", ""),
        ("words.txt", "a card is not\nthis text\n"),
        ("empty.toml", ""),
        ("empty.json", ""),
        ("brace.json", "{"),
        ("empty.root", ""),
    ]);
    std::fs::write(scratch.0.join("bytes.txt"), [0xff, 0xfe, 0x00, 0x80]).unwrap();
    std::fs::create_dir(scratch.0.join("folder")).unwrap();
    for input in [
        "empty.txt",
        "words.txt",
        "empty.toml",
        "empty.json",
        "brace.json",
        "empty.root",
        "bytes.txt",
        "folder",
        "missing.txt",
    ] {
        for line in [
            "limits",
            "combine -M AsymptoticLimits",
            "combine -M MultiDimFit",
        ] {
            scratch.refuses(&format!("{line} {input}"), "ombine: ");
        }
    }
    let outputs = |name: &String| name.starts_with("hepCombine");
    assert_eq!(
        scratch.files().iter().filter(|name| outputs(name)).count(),
        0
    );
}

#[test]
fn wrong_options_are_refused_before_any_work() {
    let scratch = Scratch::with(&[("c.txt", TWO_BIN_CARD)]);
    for (line, message) in [
        ("fit c.txt --cl 0.9", "unknown option --cl"),
        ("fit c.txt c.txt", "expected one card"),
        ("limits c.txt --cl", "--cl needs a value"),
        ("limits c.txt --cl 0,9", "not a valid value: 0,9"),
        ("limits c.txt --r-min 1e", "not a valid value: 1e"),
        ("toys c.txt --toys -1 --out t.json", "not a valid value: -1"),
        (
            "combine -M",
            "required argument for option '--method' is missing",
        ),
        ("combine c.txt --set r=1", "'--set' is ambiguous"),
        ("combine c.txt --nosuch", "nosuch"),
        ("combine c.txt --seed 1 --seed 2", "more than once"),
        ("combine c.txt c.txt", "more than once"),
        ("combine c.txt -t 99999999999999999999", "is invalid"),
        ("combine c.txt -m x", "is invalid"),
    ] {
        scratch.refuses(line, message);
        assert_eq!(scratch.run(line).stdout, "", "{line}");
    }
    assert_eq!(scratch.files(), ["c.txt"]);
}

#[test]
fn values_out_of_range_leave_no_result_file() {
    let scratch = Scratch::with(&[("c.txt", TWO_BIN_CARD)]);
    for (line, message) in [
        ("AsymptoticLimits --cl 1.2", "above 0 and below 1"),
        ("AsymptoticLimits --cl 0", "above 0 and below 1"),
        (
            "AsymptoticLimits --rMin 5 --rMax 1",
            "not above the lower end",
        ),
        (
            "AsymptoticLimits --quirks nosuch",
            "expected strict, safe, or list",
        ),
        ("MultiDimFit --algo cross --cl 0", "cl must lie in (0, 1)"),
        ("MultiDimFit --algo contour2d", "requires exactly 2"),
        ("MultiDimFit --algo grid --points -3", "out of range"),
        (
            "MultiDimFit --redefineSignalPOIs nosuch",
            "no parameter nosuch",
        ),
        ("MultiDimFit --freezeParameters rgx{(}", "invalid regex"),
        ("FitDiagnostics --setParameters r=nan", "not a number"),
        (
            "FitDiagnostics --setParameterRanges r=1",
            "expected name=lo,hi",
        ),
        ("FitDiagnostics --setParameterRanges r=3,1", "not a range"),
        ("HybridNew -T 0", "out of range"),
        ("HybridNew --LHCmode nosuch", "LHC-limits"),
        ("GoodnessOfFit --algo nosuch", "saturated, KS and AD"),
        ("GoodnessOfFit --algo saturated -t -5", "N above 0"),
        ("MarkovChainMC --iteration 0", "out of range"),
        ("GenerateOnly -t 0", "requires -t N"),
        ("NoSuchMethod", "not supported"),
    ] {
        let (method, options) = line.split_once(' ').unwrap_or((line, ""));
        scratch.refuses(&format!("combine -M {method} c.txt {options}"), message);
    }
    assert_eq!(scratch.files(), ["c.txt"]);
}

#[test]
fn a_command_line_cut_after_an_option_lacks_its_value() {
    let scratch = Scratch::with(&[("c.txt", TWO_BIN_CARD), ("ws.toml", PEAK_WORKSPACE)]);
    for (line, message) in [
        (
            "limits c.txt --r-min 0 --cl 0.9 --rule Pmu --qtilde 0 --json l.json",
            "needs a value",
        ),
        (
            "scan c.txt --points 3 --r-min 0 --r-max 2 --json s.json",
            "needs a value",
        ),
        (
            "combine c.txt -M MultiDimFit --algo grid --points 2 --setParameterRanges r=0,1 -P r",
            "is missing",
        ),
        (
            "combine ws.toml -M MultiDimFit --setParameters r=1 --freezeParameters lam -t -1",
            "is missing",
        ),
    ] {
        let words: Vec<&str> = line.split_whitespace().collect();
        for n in 2..=words.len() {
            let start = words[..n].join(" ");
            // The words after the input are pairs of an option and its value.
            if n % 2 == 0 {
                scratch.succeeds(&start);
            } else {
                scratch.refuses(&start, message);
            }
        }
    }
}

#[test]
fn api_rejects_non_finite_numeric_options() {
    let model = BinnedModel::from_text("c.txt", TWO_BIN_CARD).unwrap();
    let kind_of_fit = |options: FitOptions| fit(&model, &options).unwrap_err().kind();
    let options = FitOptions::default;
    assert_eq!(kind_of_fit(options().with_r_min(f64::NAN)), "schema");
    assert_eq!(
        kind_of_fit(options().with_r_min(3.0).with_r_max(1.0)),
        "schema"
    );
    assert_eq!(
        kind_of_fit(options().with_fixed("lumi", f64::INFINITY)),
        "schema"
    );
    assert_eq!(
        kind_of_fit(options().with_fixed("nosuch", 0.0)),
        "unknown_name"
    );

    for cl in [f64::NAN, -0.5, 0.0, 1.0, 95.0] {
        let config = LimitsConfig::default().with_cl(cl);
        assert_eq!(
            asymptotic_limits(&model, &config).unwrap_err().kind(),
            "schema"
        );
    }
    let config = SignificanceConfig::default().with_null_signal(f64::NAN);
    assert_eq!(significance(&model, &config).unwrap_err().kind(), "schema");
    let config = ScanConfig::default().with_poi("nosuch");
    assert_eq!(
        profile_scan(&model, &config).unwrap_err().kind(),
        "unknown_name"
    );
    assert_eq!(ApiLimitRule::parse("CLsb").unwrap_err().kind(), "schema");
}

#[test]
fn the_digest_is_right_where_the_padding_needs_another_block() {
    // hashlib.sha256(b"a" * n)
    for (n, digest) in [
        (
            55,
            "9f4390f8d30c2dd92ec9f095b65e2b9ae9b0a925a5258e241c9f1e910f734318",
        ),
        (
            56,
            "b35439a4ac6f0948b6d6f9e3c6af0f5f590ce20f1bde7090ef7970686ec6738a",
        ),
        (
            63,
            "7d3e74a05d7db15bce4ad9ec0658ea98e3f06eeecf16b4c6fff2da457ddc2f34",
        ),
        (
            64,
            "ffe054fe7ae0cb6dc65c3af9b61d5209f439851db43d0ba5997337df154668eb",
        ),
        (
            119,
            "31eba51c313a5c08226adf18d4a359cfdfd8d2e816b13f4af952f7ea6584dcfb",
        ),
        (
            120,
            "2f3d335432c70b580af0e8e1b3674a7c020d683aa5f73aaaedfdc55af904c21c",
        ),
    ] {
        let data = vec![b'a'; n];
        assert_eq!(sha256_hex(&data), digest);
        for split in 0..=n {
            let mut hasher = Sha256::new();
            hasher.update(&data[..split]);
            hasher.update(&[]);
            hasher.update(&data[split..]);
            assert_eq!(hasher.finalize_hex(), digest, "{n} bytes cut at {split}");
        }
    }
}

#[test]
fn a_missing_shape_file_is_an_error_with_its_name() {
    let stamp = RunProvenance::new("fit");
    let error = stamp
        .with_shape_files(&["/nosuch/shapes.root".into()])
        .unwrap_err();
    assert_eq!(error.kind(), "io");
    assert!(error.to_string().starts_with("/nosuch/shapes.root: "));
}

#[test]
fn an_error_says_where_it_is_once() {
    let shape = |path: &str, message: &str| EngineError::shape(Some(path.into()), message);
    assert_eq!(shape("a.root", "no key h").to_string(), "a.root: no key h");
    assert_eq!(
        shape("a.root", "a.root: no key h").to_string(),
        "a.root: no key h"
    );
    assert_eq!(shape("", "no key h").to_string(), "no key h");
    let parse = |line, message: &str| EngineError::parse_at("c.txt", line, message).to_string();
    assert_eq!(parse(Some(3), "bad rate"), "c.txt:3: bad rate");
    assert_eq!(parse(Some(3), "c.txt:3: bad rate"), "c.txt:3: bad rate");
    assert_eq!(
        parse(Some(3), "c.txt:4: bad rate"),
        "c.txt:3: c.txt:4: bad rate"
    );
    assert_eq!(parse(None, "c.txt has no rate"), "c.txt: c.txt has no rate");
}

/// The JSON that the script of `page` begins with.
fn payload(page: &str, name: &str) -> Value {
    let start = format!("const {name} = ");
    let from = page.find(&start).unwrap() + start.len();
    let line = page[from..].lines().next().unwrap();
    serde_json::from_str(line.strip_suffix(';').unwrap()).unwrap()
}

#[test]
fn non_finite_covariance_renders_without_numeric_entries() {
    let names: Vec<String> = ["r", "</script><b>", "c", "extra"].map(String::from).into();
    let (nan, inf) = (f64::NAN, f64::INFINITY);
    let matrix = DMatrix::from_row_slice(3, 3, &[4.0, 8.0, nan, 8.0, 1.0, 0.1, nan, 0.1, -inf]);
    let page = render_covariance_viewer_html(&names, &matrix, "a <title>");
    assert_eq!(page.matches("</script>").count(), 1);
    assert!(page.contains("<title>a &lt;title&gt;</title>"));

    let data = payload(&page, "COV_DATA");
    assert_eq!(data["names"], serde_json::json!(names[..3]));
    assert_eq!(data["sigmas"], serde_json::json!([2.0, 1.0, null]));
    // Beyond one is a correlation of one; without a variance there is none.
    assert_eq!(data["correlation"][0], serde_json::json!([1.0, 1.0, null]));
    assert_eq!(
        data["correlation"][2],
        serde_json::json!([null, null, null])
    );
    assert_eq!(data["pairs"].as_array().unwrap().len(), 1);
    assert_eq!(data["kpis"]["min_variance"], 1.0);

    let page = render_covariance_viewer_html(&[], &DMatrix::zeros(0, 0), "");
    assert_eq!(
        payload(&page, "COV_DATA")["kpis"]["min_variance"],
        Value::Null
    );
}

#[test]
fn a_blinded_page_does_not_hold_the_observation() {
    let card = TWO_BIN_CARD.replace("observation 12 40", "observation 76543 87654");
    let card = datacard::parse("c.txt", &card).unwrap();
    let model = hep_combine::model::Model::new(&card, None).unwrap();
    let page = render_datacard_viewer_html(&card, Some(&model), "blind");
    let report = render_analysis_report_html(&HtmlAnalysisReport {
        blind: true,
        card: Some(card),
        model: Some(model),
        ..Default::default()
    });
    for page in [page, report] {
        assert!(!page.contains("76543") && !page.contains("87654"));
        // Nor their sum.
        assert!(!page.contains("164197"));
    }
}

#[test]
fn points_without_a_likelihood_are_left_out_of_the_report() {
    let series = HtmlScanSeries {
        label: "scan".into(),
        poi_name: "r".into(),
        points: vec![
            (0.0, 1.0),
            (f64::NAN, 0.0),
            (1.0, f64::INFINITY),
            (2.0, 3.0),
        ],
        interval_68: Some((f64::NAN, 1.0)),
        interval_95: None,
    };
    let page = render_analysis_report_html(&HtmlAnalysisReport {
        scans: vec![series],
        ..Default::default()
    });
    let scan = &payload(&page, "REPORT")["scans"]["series"][0];
    assert_eq!(scan["points"], serde_json::json!([[0.0, 1.0], [2.0, 3.0]]));
    assert_eq!(scan["interval_68"], serde_json::json!([null, 1.0]));
}

/// `--frequentist` is an option of HybridNew: the toys of BayesianToyMC follow `--toysFrequentist` alone.
#[test]
fn the_toys_of_bayesian_toy_mc_do_not_follow_frequentist() {
    let scratch = Scratch::with(&[("card.txt", TWO_BIN_CARD)]);
    let toys = |options: &str| {
        let line = format!("combine -M BayesianToyMC card.txt -t 2 --tries 20 {options}");
        scratch.succeeds(&line).stdout
    };
    let usual = toys("");
    assert!(usual.contains("Toys: 2 dataset(s)"), "{usual}");
    assert_eq!(usual, toys("--frequentist"));
    assert_ne!(usual, toys("--toysFrequentist"));
}
