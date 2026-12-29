//! `hep-combine combine`: the built binary run on the synthetic cards of `tests/vectors/inputs/`, each run in a fresh
//! temporary directory, and its files read back with hep-root's readers: the file names, the trees' branches and
//! rows, the `shapes_*` directories and their histograms, and the command lines it refuses.

use std::path::PathBuf;
use std::process::{Command, Output};

use hep_combine::pyfmt::g;
use hep_root::columns::Kind;
use hep_root::write::{Axis, Directory, Histogram, HistogramClass, Options};
use hep_root::{LocalFile, RootFile};

/// A directory of its own for one test, removed when the test ends.
struct Scratch(PathBuf);

impl Scratch {
    fn new(test: &str) -> Self {
        static SEQ: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
        let id = SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "hep-combine-combine-{}-{id}-{test}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        Scratch(dir)
    }

    /// The files written here, sorted.
    fn files(&self) -> Vec<String> {
        let mut names: Vec<String> = std::fs::read_dir(&self.0)
            .unwrap()
            .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
            .collect();
        names.sort();
        names
    }

    fn open(&self, name: &str) -> RootFile<LocalFile> {
        RootFile::open(LocalFile::open(self.0.join(name)).unwrap()).unwrap()
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn card(name: &str) -> String {
    format!("{}/tests/vectors/inputs/{name}", env!("CARGO_MANIFEST_DIR"))
}

/// `hep-combine combine <args> <card>` in `dir`.
fn run_in(dir: &Scratch, args: &[&str], card_name: &str) -> Output {
    Command::new(env!("CARGO_BIN_EXE_hep-combine"))
        .arg("combine")
        .args(args)
        .arg(card(card_name))
        .current_dir(&dir.0)
        .output()
        .unwrap()
}

/// A run that succeeds, with its scratch directory and printed lines.
fn run(test: &str, args: &[&str], card_name: &str) -> (Scratch, String) {
    let dir = Scratch::new(test);
    let out = run_in(&dir, args, card_name);
    let stdout = String::from_utf8(out.stdout).unwrap();
    assert!(
        out.status.success(),
        "{args:?}: {}\n{stdout}",
        String::from_utf8_lossy(&out.stderr)
    );
    (dir, stdout)
}

/// What follows `prefix` on the printed line that starts with it.
fn printed<'a>(stdout: &'a str, prefix: &str) -> &'a str {
    stdout
        .lines()
        .find_map(|l| l.trim_start().strip_prefix(prefix))
        .unwrap_or_else(|| panic!("no line {prefix:?} in\n{stdout}"))
        .trim()
}

/// Every value of a branch, widened to f64.
fn column(file: &RootFile<LocalFile>, tree: &str, branch: &str) -> Vec<f64> {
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

/// Each branch's name and leaf class, in order.
fn branches(file: &RootFile<LocalFile>, tree: &str) -> Vec<(String, String)> {
    let t = file.tree(tree).unwrap();
    t.branches
        .iter()
        .map(|b| (b.name.clone(), b.leaves[0].class.clone()))
        .collect()
}

const LIMIT_BRANCHES: [(&str, &str); 10] = [
    ("limit", "TLeafD"),
    ("limitErr", "TLeafD"),
    ("mh", "TLeafD"),
    ("syst", "TLeafI"),
    ("iToy", "TLeafI"),
    ("iSeed", "TLeafI"),
    ("iChannel", "TLeafI"),
    ("t_cpu", "TLeafF"),
    ("t_real", "TLeafF"),
    ("quantileExpected", "TLeafF"),
];

/// The `limit` tree of `name`: checks its branches (with `extra` after Combine's ten), title, and the columns every
/// row holds the same in (`mh`, `syst`, `iSeed`, `iChannel`, the times), and returns (limit, iToy, quantileExpected).
fn limit_tree(
    dir: &Scratch,
    name: &str,
    extra: &[(&str, &str)],
    mh: f64,
    seed: f64,
) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    let f = dir.open(name);
    // Combine's two keys: an empty `toys` directory (hep-combine saves no toys), then the tree
    let top: Vec<(&str, &str)> = f
        .keys()
        .iter()
        .map(|k| (k.name.as_str(), k.class_name.as_str()))
        .collect();
    assert_eq!(top, [("toys", "TDirectory"), ("limit", "TTree")], "{name}");
    assert!(f.directory_keys_at("toys").unwrap().is_empty(), "{name}");
    let t = f.tree("limit").unwrap();
    assert_eq!(t.title, "limit");
    let want: Vec<(String, String)> = LIMIT_BRANCHES
        .iter()
        .chain(extra)
        .map(|(a, b)| (a.to_string(), b.to_string()))
        .collect();
    assert_eq!(branches(&f, "limit"), want, "{name}");
    let n = t.entries as usize;
    for (branch, value) in [
        ("mh", mh),
        ("syst", 1.0),
        ("iSeed", seed),
        ("iChannel", 0.0),
        ("t_cpu", 0.0),
        ("t_real", 0.0),
        ("limitErr", 0.0),
    ] {
        if branch == "limitErr" && name.contains("FitDiagnostics") {
            continue; // its last row holds the error
        }
        assert_eq!(
            column(&f, "limit", branch),
            vec![value; n],
            "{name}: {branch}"
        );
    }
    (
        column(&f, "limit", "limit"),
        column(&f, "limit", "iToy"),
        column(&f, "limit", "quantileExpected"),
    )
}

fn f32s(v: &[f32]) -> Vec<f64> {
    v.iter().map(|&x| x as f64).collect()
}

#[test]
fn asymptotic_limits_hold_the_quantiles_in_order_with_the_printed_limits() {
    for (run_mode, quantiles) in [
        ("both", vec![0.025f32, 0.16, 0.5, 0.84, 0.975, -1.0]),
        ("blind", vec![0.025, 0.16, 0.5, 0.84, 0.975]),
        ("expected", vec![0.025, 0.16, 0.5, 0.84, 0.975]),
        ("observed", vec![-1.0]),
    ] {
        let (dir, stdout) = run(
            &format!("asymptotic-{run_mode}"),
            &["-M", "AsymptoticLimits", "--run", run_mode],
            "counting.txt",
        );
        assert_eq!(dir.files(), ["hepCombineTest.AsymptoticLimits.mH120.root"]);
        let (limit, toy, q) = limit_tree(
            &dir,
            "hepCombineTest.AsymptoticLimits.mH120.root",
            &[],
            120.0,
            123456.0,
        );
        assert_eq!(q, f32s(&quantiles), "{run_mode}");
        assert_eq!(toy, vec![0.0; q.len()]);
        for (k, (&v, &q)) in limit.iter().zip(&q).enumerate() {
            let line = if q < 0.0 {
                "Observed Limit: r <".to_string()
            } else {
                format!("Expected {:4.1}%: r <", q * 100.0)
            };
            assert_eq!(
                printed(&stdout, &line),
                format!("{v:6.4}").trim(),
                "{run_mode} row {k}"
            );
        }
        assert!(
            limit
                .iter()
                .take(5)
                .collect::<Vec<_>>()
                .windows(2)
                .all(|w| w[0] < w[1])
                || run_mode == "observed"
        );
    }
}

#[test]
fn file_names_carry_name_mass_and_the_seed_only_when_it_matters() {
    let cases: [(&[&str], &str, f64, f64); 6] = [
        (
            &["-M", "AsymptoticLimits", "-n", ".x", "-m", "125", "-s", "7"],
            "hepCombine.x.AsymptoticLimits.mH125.7.root",
            125.0,
            7.0,
        ),
        (
            &["-M", "AsymptoticLimits", "-s", "123456"],
            "hepCombineTest.AsymptoticLimits.mH120.root",
            120.0,
            123456.0,
        ),
        (
            &["-M", "Significance", "-m", "125.5"],
            "hepCombineTest.Significance.mH125.5.root",
            125.5,
            123456.0,
        ),
        (
            &["-M", "Significance", "-t", "-1", "--expectSignal", "1"],
            "hepCombineTest.Significance.mH120.root",
            120.0,
            123456.0,
        ),
        (
            &[
                "-M",
                "GoodnessOfFit",
                "--algo",
                "saturated",
                "-t",
                "3",
                "--toysFrequentist",
            ],
            "hepCombineTest.GoodnessOfFit.mH120.123456.root",
            120.0,
            123456.0,
        ),
        (
            &["-M", "MultiDimFit", "-n", "_scan", "-s", "42"],
            "hepCombine_scan.MultiDimFit.mH120.42.root",
            120.0,
            42.0,
        ),
    ];
    for (i, (args, name, mh, seed)) in cases.iter().enumerate() {
        let (dir, _) = run(&format!("names-{i}"), args, "counting.txt");
        assert_eq!(dir.files(), [*name], "{args:?}");
        let extra: &[(&str, &str)] = if name.contains("MultiDimFit") {
            &[("r", "TLeafF"), ("deltaNLL", "TLeafF")]
        } else {
            &[]
        };
        limit_tree(&dir, name, extra, *mh, *seed);
    }
    let (dir, _) = run(
        "names-fitdiagnostics",
        &["-M", "FitDiagnostics", "-n", ".y", "-m", "125"],
        "counting.txt",
    );
    assert_eq!(
        dir.files(),
        [
            "hepCombine.y.FitDiagnostics.mH125.root",
            "hepFitDiagnostics.y.root"
        ]
    );
}

#[test]
fn significance_is_the_printed_one_observed_and_on_asimov() {
    for (args, toy) in [
        (&["-M", "Significance"][..], 0.0),
        (
            &["-M", "Significance", "-t", "-1", "--expectSignal", "1"][..],
            -1.0,
        ),
    ] {
        let (dir, stdout) = run(
            &format!("significance{}", -toy as i32),
            args,
            "shape_plain.txt",
        );
        let (limit, toys, q) = limit_tree(
            &dir,
            "hepCombineTest.Significance.mH120.root",
            &[],
            120.0,
            123456.0,
        );
        assert_eq!((toys, q), (vec![toy], vec![-1.0]));
        assert_eq!(g(limit[0], 6), printed(&stdout, "Significance:"));
        assert!(limit[0] > 0.0);
    }
}

const FIT_FIXED: [(&str, &str); 7] = [
    ("fit_status", "TLeafI"),
    ("r", "TLeafD"),
    ("rErr", "TLeafD"),
    ("rLoErr", "TLeafD"),
    ("rHiErr", "TLeafD"),
    ("numbadnll", "TLeafI"),
    ("nll_min", "TLeafD"),
];

/// A fit tree as Combine lays it out: one entry, the fixed columns (`nll_nll0` in the s+b fit only), then every global
/// observable (`<name>_In`), then every nuisance, all doubles; returns (nuisances, those with a global observable).
fn fit_tree(f: &RootFile<LocalFile>, name: &str, sb: bool) -> (Vec<String>, Vec<String>) {
    let t = f.tree(name).unwrap();
    assert_eq!((t.title.as_str(), t.entries), (name, 1));
    let b = branches(f, name);
    let fixed = FIT_FIXED.len() + sb as usize;
    let mut want: Vec<(String, String)> = FIT_FIXED
        .iter()
        .map(|(a, b)| (a.to_string(), b.to_string()))
        .collect();
    if sb {
        want.push(("nll_nll0".into(), "TLeafD".into()));
    }
    assert_eq!(b[..fixed], want[..], "{name}");
    nuisance_branches(&b[fixed..], name)
}

/// The nuisance branches of a tree: all the `_In` first, each of a nuisance that follows, in the nuisances' order.
fn nuisance_branches(b: &[(String, String)], name: &str) -> (Vec<String>, Vec<String>) {
    assert!(b.iter().all(|x| x.1 == "TLeafD"), "{name}: {b:?}");
    let k = b.iter().take_while(|x| x.0.ends_with("_In")).count();
    let constrained: Vec<String> = b[..k]
        .iter()
        .map(|x| x.0.strip_suffix("_In").unwrap().to_string())
        .collect();
    let params: Vec<String> = b[k..].iter().map(|x| x.0.clone()).collect();
    assert!(
        params.iter().all(|p| !p.ends_with("_In")),
        "{name}: the _In come first: {params:?}"
    );
    assert_eq!(
        params
            .iter()
            .filter(|p| constrained.contains(p))
            .cloned()
            .collect::<Vec<_>>(),
        constrained,
        "{name}"
    );
    (params, constrained)
}

/// The names of a directory's keys, in order.
fn key_names(f: &RootFile<LocalFile>, dir: &str) -> Vec<String> {
    let keys = if dir.is_empty() {
        f.keys().to_vec()
    } else {
        f.directory_keys_at(dir).unwrap()
    };
    keys.iter().map(|k| k.name.clone()).collect()
}

/// Combine 10.3.1's nuisances on shape_auto.txt, in its trees' order: the card's lines, then autoMCStats bin by bin.
const SHAPE_AUTO_NUISANCES: [&str; 12] = [
    "lumi",
    "bnorm",
    "jes",
    "res",
    "prop_binA_bin0",
    "prop_binA_bin1",
    "prop_binA_bin2",
    "prop_binA_bin3",
    "prop_binA_bin4",
    "prop_binB_bin0",
    "prop_binB_bin1",
    "prop_binB_bin2",
];

#[test]
fn fit_diagnostics_fit_trees_and_limit_rows() {
    let (dir, stdout) = run(
        "fitdiagnostics",
        &["-M", "FitDiagnostics"],
        "shape_auto.txt",
    );
    assert_eq!(
        dir.files(),
        [
            "hepCombineTest.FitDiagnostics.mH120.root",
            "hepFitDiagnosticsTest.root"
        ]
    );
    let f = dir.open("hepFitDiagnosticsTest.root");
    // Combine's order of the keys
    assert_eq!(
        key_names(&f, ""),
        ["tree_fit_sb", "tree_fit_b", "tree_prefit"]
    );
    let (params, constrained) = fit_tree(&f, "tree_fit_b", false);
    assert_eq!(params, SHAPE_AUTO_NUISANCES);
    assert_eq!(constrained, SHAPE_AUTO_NUISANCES);
    assert_eq!(
        fit_tree(&f, "tree_fit_sb", true),
        (params.clone(), constrained)
    );
    for t in ["tree_fit_b", "tree_fit_sb"] {
        assert_eq!(column(&f, t, "fit_status"), [0.0], "{t} converged");
        assert_eq!(column(&f, t, "numbadnll"), [0.0]);
    }
    assert_eq!(column(&f, "tree_fit_b", "r"), [0.0]);
    let r = column(&f, "tree_fit_sb", "r")[0];
    let (lo, hi) = (
        column(&f, "tree_fit_sb", "rLoErr")[0],
        column(&f, "tree_fit_sb", "rHiErr")[0],
    );
    assert_eq!(
        printed(&stdout, "Best fit r:"),
        format!("{}  {}/+{}  (68% CL)", g(r, 6), g(-lo, 6), g(hi, 6))
    );
    assert!(column(&f, "tree_fit_sb", "nll_nll0")[0] <= 0.0);

    let (limit, toy, q) = limit_tree(
        &dir,
        "hepCombineTest.FitDiagnostics.mH120.root",
        &[],
        120.0,
        123456.0,
    );
    assert_eq!((toy, q), (vec![0.0; 4], f32s(&[0.5, 0.16, 0.84, -1.0])));
    assert_eq!(limit, [r, r - lo, r + hi, r]);
}

/// A skipped fit's tree holds what Combine's FitDiagnostics leaves in it: fit_status, numbadnll and nll_min -1, r at
/// the value the fit would start from (0 for the background-only fit, 1 for the s+b fit), its errors 0, and -999 in
/// every nuisance and global observable. With the background-only fit skipped, nll_nll0 subtracts its unset nll_min,
/// so it is the s+b nll_min plus 1; with the s+b fit skipped it is -1.
#[test]
fn fit_diagnostics_skipped_fits_hold_combines_placeholders() {
    for (flag, skipped, r) in [
        ("--skipBOnlyFit", "tree_fit_b", 0.0),
        ("--skipSBFit", "tree_fit_sb", 1.0),
    ] {
        let (dir, _) = run(
            &format!("skip{flag}"),
            &["-M", "FitDiagnostics", "--saveShapes", flag],
            "shape_auto.txt",
        );
        let f = dir.open("hepFitDiagnosticsTest.root");
        let (shapes, ran) = if skipped == "tree_fit_b" {
            ("shapes_fit_s", "tree_fit_sb")
        } else {
            ("shapes_fit_b", "tree_fit_b")
        };
        assert_eq!(
            key_names(&f, ""),
            [
                "shapes_prefit",
                shapes,
                "tree_fit_sb",
                "tree_fit_b",
                "tree_prefit"
            ],
            "{flag}"
        );
        let sb = skipped == "tree_fit_sb";
        let (params, _) = fit_tree(&f, skipped, sb);
        assert_eq!(params, SHAPE_AUTO_NUISANCES);
        assert_eq!(column(&f, skipped, "fit_status"), [-1.0]);
        assert_eq!(column(&f, skipped, "numbadnll"), [-1.0]);
        assert_eq!(column(&f, skipped, "nll_min"), [-1.0]);
        assert_eq!(column(&f, skipped, "r"), [r], "{flag}");
        for b in ["rErr", "rLoErr", "rHiErr"] {
            assert_eq!(column(&f, skipped, b), [0.0], "{flag} {b}");
        }
        for p in &params {
            assert_eq!(column(&f, skipped, p), [-999.0], "{flag} {p}");
            assert_eq!(
                column(&f, skipped, &format!("{p}_In")),
                [-999.0],
                "{flag} {p}_In"
            );
        }
        assert_eq!(
            column(&f, ran, "fit_status"),
            [0.0],
            "{flag}: the other fit ran"
        );
        let nll_nll0 = column(&f, "tree_fit_sb", "nll_nll0")[0];
        if sb {
            assert_eq!(nll_nll0, -1.0);
        } else {
            let nll_min = column(&f, "tree_fit_sb", "nll_min")[0];
            assert!(
                (nll_nll0 - (nll_min + 1.0)).abs() < 1e-12,
                "{nll_nll0} {nll_min}"
            );
        }
    }
}

/// tree_prefit: every global observable, then every nuisance, at the values the toys of Combine start from. The
/// values are Combine 10.3.1's on these cards: a gmN's observable is its N (40) and its parameter N + 1; an lnU has
/// no global observable; an autoMCStats per-process parameter of a bin with few events (lowstat.txt) is its effective
/// count of MC events, (sum of weights)^2 / (sum of squared weights), rounded: 7, 3, 4, 2, 1 for these bins.
#[test]
fn fit_diagnostics_prefit_tree_holds_the_starting_values() {
    let (dir, _) = run("prefit-counting", &["-M", "FitDiagnostics"], "counting.txt");
    let f = dir.open("hepFitDiagnosticsTest.root");
    let b = branches(&f, "tree_prefit");
    let (params, constrained) = nuisance_branches(&b, "tree_prefit");
    assert_eq!(
        (params, constrained),
        (
            vec!["lumi".to_string(), "asym".into(), "cr".into(), "sc".into()],
            vec!["lumi".to_string(), "asym".into(), "cr".into()]
        )
    );
    for (p, v) in [
        ("lumi_In", 0.0),
        ("asym_In", 0.0),
        ("cr_In", 40.0),
        ("lumi", 0.0),
        ("asym", 0.0),
        ("cr", 41.0),
        ("sc", 0.0),
    ] {
        assert_eq!(column(&f, "tree_prefit", p), [v], "{p}");
    }
    // the fit trees have the same nuisances, in the same order
    assert_eq!(
        nuisance_branches(&branches(&f, "tree_fit_b")[7..], "tree_fit_b"),
        nuisance_branches(&b, "")
    );

    let (dir, _) = run("prefit-lowstat", &["-M", "FitDiagnostics"], "lowstat.txt");
    let f = dir.open("hepFitDiagnosticsTest.root");
    let (params, _) = nuisance_branches(&branches(&f, "tree_prefit"), "tree_prefit");
    let mut want = vec!["lumi".to_string(), "jes".into()];
    for bin in 0..4 {
        for p in ["sig", "bkg", "other"] {
            want.push(format!("prop_binC_bin{bin}_{p}"));
        }
    }
    assert_eq!(params, want);
    for p in &params {
        let n = match p.as_str() {
            "prop_binC_bin0_bkg" => 7.0,
            "prop_binC_bin0_other" => 3.0,
            "prop_binC_bin1_bkg" => 4.0,
            "prop_binC_bin1_other" => 2.0,
            "prop_binC_bin2_bkg" => 1.0,
            _ => 0.0,
        };
        assert_eq!(column(&f, "tree_prefit", p), [n], "{p}");
        assert_eq!(column(&f, "tree_prefit", &format!("{p}_In")), [n], "{p}_In");
    }
}

/// What one channel directory of `shapes_*` should hold, in order, with its data graph's title.
struct ShapeDir {
    channel: &'static str,
    title: &'static str,
    processes: &'static [&'static str],
    totals: &'static [&'static str],
}

/// shape_plain.txt as Combine 10.3.1 writes it: processes in the order of their normalisations' names
/// (`n_exp_binA_proc_other`, `n_exp_binA_proc_sig`, then `n_exp_final_binA_proc_bkg`: its shape systematics change
/// its rate), the data graph titled after the first; B's `other` has rate 0 and is not there.
const SHAPE_PLAIN: [ShapeDir; 2] = [
    ShapeDir {
        channel: "A",
        title: "other in A",
        processes: &["other", "sig", "bkg"],
        totals: &["total", "total_signal", "total_background"],
    },
    ShapeDir {
        channel: "B",
        title: "sig in B",
        processes: &["sig", "bkg"],
        totals: &["total", "total_signal", "total_background"],
    },
];

#[test]
fn fit_diagnostics_shapes_hold_the_yields_with_errors_only_when_asked() {
    let (_, mut model) =
        hep_combine::load(&card("shape_plain.txt"), "120", &hep_combine::quiet).unwrap();
    let last = model.names.len() - 1;
    model.bounds[last] = (0.0, 20.0);
    model.initial[last] = model.initial[last].min(20.0);
    let diag = hep_combine::diagnostics::fit_diagnostics_with(
        &model,
        0,
        123456,
        false,
        false,
        &hep_combine::quiet,
    )
    .unwrap();
    let with_toys = hep_combine::diagnostics::fit_diagnostics_with(
        &model,
        2000,
        123456,
        false,
        false,
        &hep_combine::quiet,
    )
    .unwrap();
    // Combine pads every channel to the widest: A has 5 bins, B 3
    let width = 5;
    for uncertainties in [false, true] {
        let mut args = vec!["-M", "FitDiagnostics", "--saveShapes"];
        if uncertainties {
            args.push("--saveWithUncertainties");
        }
        let (dir, _) = run(&format!("shapes-{uncertainties}"), &args, "shape_plain.txt");
        let f = dir.open("hepFitDiagnosticsTest.root");
        assert_eq!(
            key_names(&f, ""),
            [
                "shapes_prefit",
                "shapes_fit_b",
                "shapes_fit_s",
                "tree_fit_sb",
                "tree_fit_b",
                "tree_prefit"
            ]
        );
        let fit_s = diag.fit_s.as_ref().unwrap();
        let fit_s_toys = with_toys.fit_s.as_ref().unwrap();
        for (shapes, yields, toys) in [
            ("shapes_prefit", &diag.prefit, &with_toys.prefit),
            ("shapes_fit_b", &diag.fit_b.yields, &with_toys.fit_b.yields),
            ("shapes_fit_s", &fit_s.yields, &fit_s_toys.yields),
        ] {
            assert_eq!(key_names(&f, shapes), ["A", "B"]);
            for want in &SHAPE_PLAIN {
                let ch = want.channel;
                let mut names = vec!["data"];
                names.extend(want.processes);
                names.extend(want.totals);
                names.push("total_covar");
                assert_eq!(
                    key_names(&f, &format!("{shapes}/{ch}")),
                    names,
                    "{shapes}/{ch}"
                );
                let bins: Vec<usize> = (0..model.bins.len())
                    .filter(|&j| model.channel_of[j] == ch)
                    .collect();
                let pick = |y: &hep_combine::diagnostics::Yields, h: &str, k: usize| -> [f64; 2] {
                    let j = bins[k];
                    let b = &y.bins[j];
                    match h {
                        "total" => b.total,
                        "total_signal" => b.total_signal,
                        "total_background" => b.total_background,
                        p => b.processes.iter().find(|x| x.0 == p).unwrap().1,
                    }
                };
                for h in want.processes.iter().chain(want.totals) {
                    let what = format!("{shapes}/{ch}/{h} uncertainties={uncertainties}");
                    let hist = f.histogram_at(&format!("{shapes}/{ch}/{h}")).unwrap();
                    assert_eq!(
                        (hist.class_name.as_str(), hist.bins, hist.x_min, hist.x_max),
                        ("TH1F", width, 0.0, width as f64),
                        "{what}"
                    );
                    assert_eq!(
                        (hist.x_axis.title.as_str(), hist.y_axis.title.as_str()),
                        ("CMS_th1x", "Events / ( 1 )"),
                        "{what}"
                    );
                    let values: Vec<f64> = (0..bins.len())
                        .map(|k| pick(yields, h, k)[0] as f32 as f64)
                        .collect();
                    assert_eq!(hist.values()[..bins.len()], values[..], "{what}");
                    // a padded bin holds 1e-9 of the channel's rate (FastVerticalInterpHistPdf2::setActiveBins); in
                    // Combine 10.3.1's file, pre-fit B: sig 3e-09, bkg 2.75e-08 (rates 3 and 27.5)
                    let floor = 1e-9 * (0..bins.len()).map(|k| pick(yields, h, k)[0]).sum::<f64>();
                    for k in bins.len()..width {
                        assert!(
                            (hist.values()[k] - floor).abs() <= 1e-6 * floor,
                            "{what} bin {k}: {} {floor}",
                            hist.values()[k]
                        );
                    }
                    if shapes == "shapes_prefit" && ch == "B" && *h == "bkg" {
                        assert!(
                            (hist.values()[4] - 2.75e-8).abs() < 1e-15,
                            "{}",
                            hist.values()[4]
                        );
                    }
                    assert_eq!(hist.sumw2.len(), width + 2, "{what}: Sumw2 is always kept");
                    for k in 0..width {
                        // the squared toy errors, to the bit: the draws are added up in the same order in any run
                        let e = if uncertainties && k < bins.len() {
                            pick(toys, h, k)[1]
                        } else {
                            0.0
                        };
                        assert_eq!(hist.sumw2[k + 1], e * e, "{what} bin {k}");
                    }
                }
                // the data graph: the observed counts at the bin centres, ROOT's Poisson errors
                let data = f.graph_at(&format!("{shapes}/{ch}/data")).unwrap();
                assert_eq!(
                    (data.class_name.as_str(), data.title.as_str()),
                    ("TGraphAsymmErrors", want.title)
                );
                let counts: Vec<f64> = (0..width)
                    .map(|k| bins.get(k).map_or(0.0, |&j| model.n_obs[j]))
                    .collect();
                assert_eq!(
                    data.x,
                    (0..width).map(|k| k as f64 + 0.5).collect::<Vec<_>>()
                );
                assert_eq!(data.y, counts);
                assert_eq!(
                    (data.ex_low.clone(), data.ex_high.clone()),
                    (vec![0.5; width], vec![0.5; width])
                );
                let (lo, hi): (Vec<f64>, Vec<f64>) =
                    hep_combine::root_math::poisson_errors(&counts)
                        .into_iter()
                        .unzip();
                assert_eq!((data.ey_low.clone(), data.ey_high.clone()), (lo, hi));
                // ROOT 6.34 and 6.38 (TH1::kPoisson, GetBinErrorLow/Up): 54 events -7.3256 +8.3938, 0 events -0 +1.8410.
                // To the bit on macOS arm64, where these were taken; the last bit moves with the system's exp and log.
                let roots = |got: f64, root: f64| {
                    if cfg!(all(target_os = "macos", target_arch = "aarch64")) {
                        got == root
                    } else {
                        (got - root).abs() <= 1e-13 * root.max(1.0)
                    }
                };
                if ch == "A" {
                    assert!(
                        data.y[0] == 54.0
                            && roots(data.ey_low[0], 7.325640359979317)
                            && roots(data.ey_high[0], 8.393849924338511),
                        "{} -{} +{}",
                        data.y[0],
                        data.ey_low[0],
                        data.ey_high[0]
                    );
                } else {
                    assert!(
                        data.y[4] == 0.0
                            && data.ey_low[4] == 0.0
                            && roots(data.ey_high[4], 1.8410216445772387),
                        "a padded bin: {} -{} +{}",
                        data.y[4],
                        data.ey_low[4],
                        data.ey_high[4]
                    );
                }
                // total_covar: the covariance of the total's bins, symmetric, its diagonal the total's squared errors
                let cov = f
                    .histogram2d_at(&format!("{shapes}/{ch}/total_covar"))
                    .unwrap();
                assert_eq!(
                    (cov.class_name.as_str(), cov.title.as_str()),
                    ("TH2F", "Covariance signal+background")
                );
                assert_eq!(
                    (
                        cov.x_axis.bins,
                        cov.y_axis.bins,
                        cov.x_axis.title.as_str(),
                        cov.z_axis.title.as_str()
                    ),
                    (width, width, "Bin number", "covar (Events / ( 1 ))")
                );
                let total = f.histogram_at(&format!("{shapes}/{ch}/total")).unwrap();
                let c = |a: usize, b: usize| cov.contents[cov.cell(a + 1, b + 1).unwrap()];
                for a in 0..width {
                    for b in 0..width {
                        assert_eq!(c(a, b), c(b, a), "{shapes}/{ch} ({a}, {b})");
                        if !uncertainties || a >= bins.len() || b >= bins.len() {
                            assert_eq!(c(a, b), 0.0, "{shapes}/{ch} ({a}, {b})");
                            continue;
                        }
                        assert_eq!(c(a, b), toys.total_covariance[bins[a]][b] as f32 as f64);
                    }
                    // the same toys' deviations: equal but for the float the TH2F holds (2^-24 relative)
                    let var = total.sumw2[a + 1];
                    assert!(
                        (c(a, a) - var).abs() <= 1e-7 * var,
                        "{shapes}/{ch} bin {a}: {} {var}",
                        c(a, a)
                    );
                }
                assert_eq!(
                    cov.entries,
                    if uncertainties {
                        (width * width) as f64
                    } else {
                        0.0
                    }
                );
            }
        }
    }
}

/// A card whose B channel has only zero-rate signal and a zero-rate other: Combine leaves those processes out of the
/// channel (`ShapeTools.py`), writes no `total_signal` for B, and drops the systematics that then act on nothing
/// (`dead` acts only on a zero-rate process; an lnN of 1.0, `one`, is no effect); `free`, an lnU, has no global
/// observable. A counting card (no shapes line) has empty `shapes_*` directories, as Combine's.
#[test]
fn fit_diagnostics_leaves_out_what_combine_leaves_out() {
    let dir = Scratch::new("zero-rate");
    std::fs::copy(card("shapes.root"), dir.0.join("shapes.root")).unwrap();
    let text = std::fs::read_to_string(card("shape_plain.txt"))
        .unwrap()
        .replace("rate 10 131 5.62 3 27.5 0", "rate 10 131 5.62 0 27.5 0")
        + "dead lnN - - - 1.1 - 1.2\none lnN 1.0 1.0 - - - -\nfree lnU - 1.5 - - - -\n";
    std::fs::write(dir.0.join("zr.txt"), text).unwrap();
    let out = Command::new(env!("CARGO_BIN_EXE_hep-combine"))
        .args([
            "combine",
            "-M",
            "FitDiagnostics",
            "--saveShapes",
            "--saveWithUncertainties",
            "zr.txt",
        ])
        .current_dir(&dir.0)
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let f = dir.open("hepFitDiagnosticsTest.root");
    for shapes in ["shapes_prefit", "shapes_fit_b", "shapes_fit_s"] {
        assert_eq!(
            key_names(&f, &format!("{shapes}/B")),
            ["data", "bkg", "total", "total_background", "total_covar"],
            "{shapes}"
        );
        assert_eq!(
            f.graph_at(&format!("{shapes}/B/data")).unwrap().title,
            "bkg in B"
        );
        assert_eq!(
            key_names(&f, &format!("{shapes}/A")),
            [
                "data",
                "other",
                "sig",
                "bkg",
                "total",
                "total_signal",
                "total_background",
                "total_covar"
            ]
        );
    }
    let (params, constrained) = fit_tree(&f, "tree_fit_b", false);
    assert_eq!(params, ["lumi", "bnorm", "jes", "res", "free"]);
    assert_eq!(constrained, ["lumi", "bnorm", "jes", "res"]);

    let (dir, _) = run(
        "counting-shapes",
        &[
            "-M",
            "FitDiagnostics",
            "--saveShapes",
            "--saveWithUncertainties",
        ],
        "counting.txt",
    );
    let f = dir.open("hepFitDiagnosticsTest.root");
    for shapes in ["shapes_prefit", "shapes_fit_b", "shapes_fit_s"] {
        assert!(key_names(&f, shapes).is_empty(), "{shapes}");
    }
}

#[test]
fn multidimfit_rows_for_none_singles_and_grid() {
    let extra = [("r", "TLeafF"), ("deltaNLL", "TLeafF")];
    let file = "hepCombineTest.MultiDimFit.mH120.root";
    let (dir, _) = run(
        "mdf-none",
        &["-M", "MultiDimFit", "--algo", "none"],
        "shape_plain.txt",
    );
    let (_, toy, q) = limit_tree(&dir, file, &extra, 120.0, 123456.0);
    assert_eq!((toy, q), (vec![0.0], vec![-1.0]));
    let f = dir.open(file);
    let best = column(&f, "limit", "r")[0];
    assert_eq!(column(&f, "limit", "deltaNLL"), [0.0]);

    let (dir, stdout) = run(
        "mdf-singles",
        &["-M", "MultiDimFit", "--algo", "singles"],
        "shape_plain.txt",
    );
    let (_, _, q) = limit_tree(&dir, file, &extra, 120.0, 123456.0);
    assert_eq!(q, f32s(&[-1.0, -0.32, 0.32]));
    let f = dir.open(file);
    let r = column(&f, "limit", "r");
    assert_eq!(r[0], best);
    let line = printed(&stdout, "r :");
    let (center, interval) = line.split_once("   ").unwrap();
    assert_eq!(center, format!("{:+.3}", r[0]));
    assert!(r[1] < r[0] && r[0] < r[2], "{r:?}");
    assert!(interval.trim().ends_with("(68%)"));

    let (dir, _) = run(
        "mdf-grid",
        &["-M", "MultiDimFit", "--algo", "grid", "--points", "20"],
        "shape_plain.txt",
    );
    let (_, toy, q) = limit_tree(&dir, file, &extra, 120.0, 123456.0);
    assert_eq!(toy, vec![0.0; 21]);
    let f = dir.open(file);
    let r = column(&f, "limit", "r");
    assert_eq!(r[0], best);
    assert_eq!(
        r[1..],
        (0..20).map(|i| i as f64 + 0.5).collect::<Vec<_>>()[..]
    );
    let d = column(&f, "limit", "deltaNLL");
    assert_eq!(d[0], 0.0);
    assert!(
        d[1..].iter().all(|&x| x >= -1e-6)
            && q[0] == -1.0
            && q[1..].iter().all(|&p| (0.0..=1.0).contains(&p))
    );

    // `--points` is an unsigned int, into which boost reads `-0` as 0: the best fit alone in Combine, as with
    // `--points 0` (it was "out of range" here, as `-1` is, which boost reads as 4294967295)
    for points in ["0", "-0"] {
        let (dir, _) = run(
            &format!("mdf-grid-{points}"),
            &["-M", "MultiDimFit", "--algo", "grid", "--points", points],
            "shape_plain.txt",
        );
        assert_eq!(
            column(&dir.open(file), "limit", "r"),
            [best],
            "--points {points}"
        );
    }

    let (dir, _) = run(
        "mdf-asimov",
        &["-M", "MultiDimFit", "-t", "-1", "--expectSignal", "1"],
        "shape_plain.txt",
    );
    let (_, toy, _) = limit_tree(&dir, file, &extra, 120.0, 123456.0);
    assert_eq!(toy, [-1.0]);
}

#[test]
fn goodness_of_fit_on_data_and_toys() {
    let (dir, stdout) = run(
        "gof",
        &["-M", "GoodnessOfFit", "--algo", "saturated"],
        "counting.txt",
    );
    let (limit, toy, q) = limit_tree(
        &dir,
        "hepCombineTest.GoodnessOfFit.mH120.root",
        &[],
        120.0,
        123456.0,
    );
    assert_eq!((toy, q), (vec![0.0], vec![-1.0]));
    assert_eq!(g(limit[0], 6), printed(&stdout, "Best fit test statistic:"));

    let (dir, stdout) = run(
        "gof-toys",
        &[
            "-M",
            "GoodnessOfFit",
            "--algo",
            "saturated",
            "-t",
            "20",
            "--toysFrequentist",
            "-s",
            "7",
        ],
        "counting.txt",
    );
    let (limit, toy, q) = limit_tree(
        &dir,
        "hepCombineTest.GoodnessOfFit.mH120.7.root",
        &[],
        120.0,
        7.0,
    );
    assert_eq!(toy, (1..=20).map(f64::from).collect::<Vec<_>>());
    assert_eq!(q, vec![-1.0; 20]);
    let mean = limit.iter().sum::<f64>() / 20.0;
    assert_eq!(printed(&stdout, "20 toys; mean test statistic"), g(mean, 6));
}

#[test]
fn refusals_stop_before_any_file() {
    // Wave 2 lifted the legacy Wave 1 refusals on negative `--rMin`/`--setParameterRanges`,
    // `-M HybridNew`, and `-M MultiDimFit --algo cross`; Wave 4 lifted `--algo KS`, semantic
    // `--X-rtd OPTIMIZE_BOUNDS=0` / `UNBOUND_GAUSSIANS=1`, `-M AsymptoticLimits -t N`, and
    // `-M FitDiagnostics -t -1 --toysFrequentist`.
    let cases: [(&[&str], &str, &str); 27] = [
        (&["-M", "AsymptoticLimits", "--frobnicate"], "counting.txt", "--frobnicate: not supported"),
        (&["-M", "AsymptoticLimits", "--rule", "CLsplusb"], "counting.txt", "CLsplusb"),
        (&["-M", "MultiDimFit", "--algo", "singles", "--setParameterRanges", "r=1,20"], "counting.txt", "a range of r from above 0 (1 to 20): not supported yet, but for the grid of MultiDimFit"),
        (&["-M", "MultiDimFit", "--algo", "singles", "--rMin", "1"], "counting.txt", "a range of r from above 0 (1 to 20): not supported yet, but for the grid of MultiDimFit"),
        (&["-M", "Significance", "--rMin", "1"], "counting.txt", "a range of r from above 0 (1 to 20): not supported yet"),
        (&["-M", "Significance", "--rMax", "0"], "counting.txt", "--rMax 0: not above the lower end of r's range, 0"),
        (&["-M", "Significance", "--rMax", "inf"], "counting.txt", "--rMax inf: not a number"),
        (&["-M", "Significance", "--setParameterRanges", "nope=0,1"], "counting.txt", "--setParameterRanges: no parameter nope"),
        (&["-M", "Significance", "--setParameterRanges", "lumi=2,1"], "counting.txt", "--setParameterRanges lumi=2,1: not a range"),
        (&["-M", "AsymptoticLimits", "-t", "-1", "--toysFrequentist", "--run", "blind"], "counting.txt", "--run blind or --noFitAsimov with -t -1 --toysFrequentist: not supported yet"),
        (&["-M", "AsymptoticLimits", "--run", "blind", "--setParameters", "lumi=1"], "counting.txt", "--run blind or --noFitAsimov with --setParameters lumi: not supported yet"),
        (&["-M", "MultiDimFit", "--algo", "singles", "--setParameters", "r=1", "--freezeParameters", "r"], "counting.txt", "MultiDimFit with --freezeParameters r: not supported yet"),
        (&["-M", "GoodnessOfFit", "--algo", "saturated", "--freezeParameters", "r"], "counting.txt", "GoodnessOfFit with --freezeParameters r: not supported yet (--fixedSignalStrength"),
        (&["-M", "GoodnessOfFit", "--algo", "saturated", "-t", "-1"], "counting.txt", "GoodnessOfFit with -t -1: not supported (the toys of the test are -t N, N above 0)"),
        // Wave 3 supports binary `.root` RooWorkspace inputs (exercised in `tests/wave3_cli.rs`);
        // a plain histogram ROOT file with no RooWorkspace key still stops before writing any file.
        (&["-M", "AsymptoticLimits"], "shapes.root", "no RooWorkspace"),
        (&["-M", "MultiDimFit", "--algo", "grid3x3"], "counting.txt", "MultiDimFit --algo grid3x3: not supported yet"),
        // boost's parser, which Combine reads its command line with: an option once, no value on a flag, a bool
        (&["-M", "Significance", "--rMax", "5", "--rMax", "6"], "counting.txt", "option '--rMax' cannot be specified more than once"),
        (&["-M", "FitDiagnostics", "--saveShapes", "--saveShapes"], "counting.txt", "option '--saveShapes' cannot be specified more than once"),
        (&["-M", "Significance", "-m", "125", "--mass", "126"], "counting.txt", "option '--mass' cannot be specified more than once"),
        (&["-M", "Significance", "--setParameters", "lumi=1", "--setParameters", "asym=1"], "counting.txt", "option '--setParameters' cannot be specified more than once"),
        (&["-M", "Significance", "--freezeParameters", "lumi", "--freezeParameters", "asym"], "counting.txt", "option '--freezeParameters' cannot be specified more than once"),
        (&["-M", "Significance", "-t", "-1", "--toysFrequentist=0"], "counting.txt", "option '--toysFrequentist' does not take any arguments"),
        (&["-M", "FitDiagnostics", "--robustHesse", "2"], "counting.txt", "the argument ('2') for option '--robustHesse' is invalid. Valid choices are 'on|off', 'yes|no', '1|0' and 'true|false'"),
        (&["-M", "MultiDimFit", "--algorithm", "singles"], "counting.txt", "unrecognised option '--algorithm' (-M MultiDimFit takes --algo)"),
        // what Combine takes and this tool cannot do is said, not passed over
        (&["-M", "MultiDimFit", "--algo", "grid", "--saveFitResult"], "counting.txt", "--saveFitResult: not supported; stopping rather than ignoring it"),
        (&["-M", "Significance", "--setParameters", "lumi=nan"], "counting.txt", "--setParameters lumi=nan: not a number"),
        (&["-M", "Significance", "--setParameters", "lumi=1:asym=1"], "counting.txt", "--setParameters lumi=1:asym=1: not a number (the pairs are separated by commas)"),
    ];
    for (i, (args, card_name, message)) in cases.iter().enumerate() {
        let dir = Scratch::new(&format!("refusal-{i}"));
        let out = run_in(&dir, args, card_name);
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert_eq!(out.status.code(), Some(1), "{args:?}");
        assert!(
            stderr.starts_with("combine: ") && stderr.contains(message),
            "{args:?}: {stderr}"
        );
        assert!(dir.files().is_empty(), "{args:?} wrote {:?}", dir.files());
    }
}

#[test]
fn a_file_that_cannot_be_written_is_an_error_naming_it() {
    // `-n /x` puts the file in a directory `hepCombine` that does not exist
    let dir = Scratch::new("unwritable");
    let out = run_in(&dir, &["-M", "Significance", "-n", "/x"], "counting.txt");
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert_eq!(out.status.code(), Some(1));
    assert!(
        stderr.starts_with("combine: hepCombine/x.Significance.mH120.root: "),
        "{stderr}"
    );
    assert!(dir.files().is_empty());
}

/// `hep-combine combine <args> card.txt` in a directory of its own that holds `text` as card.txt: the directory, and what
/// was printed on each stream.
fn run_text(test: &str, args: &[&str], text: &str) -> (Scratch, String, String) {
    let dir = Scratch::new(test);
    std::fs::write(dir.0.join("card.txt"), text).unwrap();
    let out = Command::new(env!("CARGO_BIN_EXE_hep-combine"))
        .arg("combine")
        .args(args)
        .arg("card.txt")
        .current_dir(&dir.0)
        .output()
        .unwrap();
    let (stdout, stderr) = (
        String::from_utf8(out.stdout).unwrap(),
        String::from_utf8(out.stderr).unwrap(),
    );
    assert!(out.status.success(), "{args:?}: {stderr}\n{stdout}");
    (dir, stdout, stderr)
}

/// `rErr` is the error Minuit gives r, which has a range (0 to 20 by default): `MnUserTransformation::Int2extError`,
/// half the sum of the two steps one standard deviation of the fit's inner variable makes. Combine 10.3.1 on these
/// cards: 1.10715 where r is inside its range (r = 1.04416 -1.03189/+1.19583), and 0.33969 where the fit ends on
/// r = 0 (+0.30411), which is neither the Hessian's error nor the interval. The last `limit` row holds the largest of
/// the three errors.
#[test]
fn fit_diagnostics_r_error_is_minuits() {
    let (dir, _) = run("rerr-inside", &["-M", "FitDiagnostics"], "counting.txt");
    let f = dir.open("hepFitDiagnosticsTest.root");
    let get = |f: &RootFile<LocalFile>, b: &str| column(f, "tree_fit_sb", b)[0];
    let (r, err, lo, hi) = (
        get(&f, "r"),
        get(&f, "rErr"),
        get(&f, "rLoErr"),
        get(&f, "rHiErr"),
    );
    for (got, combine) in [(r, 1.04416), (err, 1.10715), (lo, 1.03189), (hi, 1.19583)] {
        assert!(
            (got / combine - 1.0).abs() < 5e-4,
            "{got} vs Combine's {combine}"
        );
    }
    let last = column(
        &dir.open("hepCombineTest.FitDiagnostics.mH120.root"),
        "limit",
        "limitErr",
    );
    assert_eq!(last, [0.0, 0.0, 0.0, hi.max(lo).max(err)]);
    assert_eq!(column(&f, "tree_fit_b", "rErr"), [0.0]);

    let deficit = "imax *\njmax *\nkmax *\n---\nshapes * * FAKE\n---\nbin a b\nobservation 14 40\n---\nbin a a b b\nprocess sig bkg sig bkg\nprocess 0 1 0 1\nrate 6 20 3 45\n---\nlumi lnN 1.02 1.02 1.02 1.02\nbnorm lnN - 1.15 - 1.10\neff lnN 1.08 - 1.08 -\n";
    let (dir, stdout, _) = run_text("rerr-bound", &["-M", "FitDiagnostics"], deficit);
    let f = dir.open("hepFitDiagnosticsTest.root");
    let (r, err, lo, hi) = (
        get(&f, "r"),
        get(&f, "rErr"),
        get(&f, "rLoErr"),
        get(&f, "rHiErr"),
    );
    assert_eq!((r, lo), (0.0, 0.0));
    assert!(
        (err / 0.33969 - 1.0).abs() < 5e-4 && (hi / 0.30411 - 1.0).abs() < 5e-4,
        "{err} {hi}"
    );
    assert_eq!(
        printed(&stdout, "Best fit r:"),
        format!("0  -0/+{}  (68% CL)", g(hi, 6))
    );
    let last = column(
        &dir.open("hepCombineTest.FitDiagnostics.mH120.root"),
        "limit",
        "limitErr",
    );
    assert_eq!(last, [0.0, 0.0, 0.0, err]);
}

/// Two parameters that scale the same yield, one of them in a range: the likelihood is flat in r from 3.5 to 4.5, and
/// any r there is a best fit (Combine stops at 3.69932, -1.48479/+2.22416). Wherever the fit stops, the interval's
/// ends are the two crossings, 2.21453 and 5.92348 in Combine: the errors are quoted from the best fit printed with
/// them.
#[test]
fn the_r_interval_is_quoted_from_the_best_fit_it_is_printed_with() {
    let text = "imax 2\njmax 1\nkmax *\n---\nbin A B\nobservation 45 150\n---\nbin A A B B\nprocess sig bkg sig bkg\nprocess 0 1 0 1\nrate 5 25 0.5 100\n---\nlumi lnN 1.02 1.02 1.02 1.02\nnorm rateParam B bkg 1 [0,10]\nSF rateParam A bkg 1\nSF rateParam B bkg 1 [0.9,1.1]\n";
    let (dir, stdout, _) = run_text("flat-valley", &["-M", "FitDiagnostics"], text);
    let f = dir.open("hepFitDiagnosticsTest.root");
    let get = |b: &str| column(&f, "tree_fit_sb", b)[0];
    let (r, lo, hi) = (get("r"), get("rLoErr"), get("rHiErr"));
    assert!((3.5..=4.5).contains(&r), "{r}");
    assert!(
        (r - lo - 2.21453).abs() < 1e-3 && (r + hi - 5.92348).abs() < 1e-3,
        "{r} -{lo} +{hi}"
    );
    assert_eq!(
        printed(&stdout, "Best fit r:"),
        format!("{}  {}/+{}  (68% CL)", g(r, 6), g(-lo, 6), g(hi, 6))
    );
}

/// Combine's `total`, `total_signal` and `total_background` are sums made with `TH1::Add`, which adds the entries
/// too: a process's histogram has one entry per bin, and a sum as many times that as it has processes.
#[test]
fn fit_diagnostics_totals_count_the_entries_of_their_processes() {
    let (dir, _) = run(
        "entries",
        &["-M", "FitDiagnostics", "--saveShapes"],
        "shape_plain.txt",
    );
    let f = dir.open("hepFitDiagnosticsTest.root");
    for shapes in ["shapes_prefit", "shapes_fit_b", "shapes_fit_s"] {
        // A has sig, bkg and other; B's other has rate 0 and is left out
        for (channel, signals, backgrounds) in [("A", 1.0, 2.0), ("B", 1.0, 1.0)] {
            let entries = |h: &str| {
                f.histogram_at(&format!("{shapes}/{channel}/{h}"))
                    .unwrap()
                    .entries
            };
            assert_eq!(entries("sig"), 5.0, "{shapes}/{channel}");
            assert_eq!(entries("bkg"), 5.0, "{shapes}/{channel}");
            assert_eq!(entries("total_signal"), 5.0 * signals, "{shapes}/{channel}");
            assert_eq!(
                entries("total_background"),
                5.0 * backgrounds,
                "{shapes}/{channel}"
            );
            assert_eq!(
                entries("total"),
                5.0 * (signals + backgrounds),
                "{shapes}/{channel}"
            );
        }
    }
}

/// A card without a shapes line has empty `shapes_*` directories, as Combine's file has: the run says so, and says
/// what makes each channel a shape of one bin. With that line the directories hold the channels.
#[test]
fn a_counting_card_says_why_its_shapes_are_empty() {
    let note = "a counting card (no shapes line)";
    let dir = Scratch::new("counting-note");
    let out = run_in(
        &dir,
        &["-M", "FitDiagnostics", "--saveShapes"],
        "counting.txt",
    );
    let stderr = String::from_utf8_lossy(&out.stderr).into_owned();
    assert!(
        out.status.success() && stderr.contains(note) && stderr.contains("shapes * * FAKE"),
        "{stderr}"
    );
    // not without --saveShapes
    let dir = Scratch::new("counting-no-note");
    let out = run_in(&dir, &["-M", "FitDiagnostics"], "counting.txt");
    assert!(out.status.success() && !String::from_utf8_lossy(&out.stderr).contains(note));

    let text = std::fs::read_to_string(card("counting.txt"))
        .unwrap()
        .replacen("---", "---\nshapes * * FAKE\n---", 1);
    let (dir, _, stderr) = run_text(
        "counting-fake",
        &["-M", "FitDiagnostics", "--saveShapes"],
        &text,
    );
    assert!(!stderr.contains(note), "{stderr}");
    let f = dir.open("hepFitDiagnosticsTest.root");
    for shapes in ["shapes_prefit", "shapes_fit_b", "shapes_fit_s"] {
        assert_eq!(key_names(&f, shapes), ["a", "b", "c"], "{shapes}");
        let h = f.histogram_at(&format!("{shapes}/a/bg1")).unwrap();
        assert_eq!((h.bins, h.x_min, h.x_max), (1, 0.0, 1.0));
    }
    // pre-fit, the card's rates
    assert_eq!(
        f.histogram_at("shapes_prefit/a/bg2").unwrap().values(),
        [6.0]
    );
}

/// One bin with `observation` events on a signal of 5 and a background of `background`, a lumi lnN on both, and
/// `lines` after it.
fn one_bin(observation: u32, background: u32, lumi: &str, lines: &str) -> String {
    format!("imax 1\njmax 1\nkmax *\n---\nshapes * * FAKE\n---\nbin a\nobservation {observation}\n---\nbin a a\nprocess sig bkg\nprocess 0 1\nrate 5 {background}\n---\nlumi lnN {lumi}\n{lines}")
}

/// With `-t -1` the data are the Asimov dataset of `--expectSignal` (0 without it), and the "observed" limit is the
/// one on it: Combine 10.3.1 has 2.1602 (bands 1.1034, 1.5064, 2.1562, 3.1447, 4.4109; it stops each search at 0.5%),
/// and 3.0777 with `--expectSignal 1`, with iToy -1 in every row. The flag was ignored, and the limit was the one on
/// the data: 4.14.
#[test]
fn asymptotic_limits_on_the_asimov_dataset() {
    let text = one_bin(30, 20, "1.02 1.1", "");
    let (dir, stdout, _) = run_text(
        "asimov-limits",
        &["-M", "AsymptoticLimits", "-t", "-1"],
        &text,
    );
    let (limit, toy, quantile) = limit_tree(
        &dir,
        "hepCombineTest.AsymptoticLimits.mH120.root",
        &[],
        120.0,
        123456.0,
    );
    assert_eq!(toy, [-1.0; 6]);
    assert_eq!(f32s(&[0.025, 0.16, 0.5, 0.84, 0.975, -1.0]), quantile);
    for (got, combine) in limit
        .iter()
        .zip([1.1034, 1.5064, 2.1562, 3.1447, 4.4109, 2.1602])
    {
        assert!((got / combine - 1.0).abs() < 5e-3, "{limit:?}");
    }
    // the data are their own expectation: the observed limit is the median expected one
    assert!((limit[5] / limit[2] - 1.0).abs() < 1e-6, "{limit:?}");
    assert_eq!(
        printed(&stdout, "Observed Limit: r <"),
        format!("{:6.4}", limit[5])
    );

    let (dir, _, _) = run_text(
        "asimov-limits-signal",
        &["-M", "AsymptoticLimits", "-t", "-1", "--expectSignal", "1"],
        &text,
    );
    let (limit, _, _) = limit_tree(
        &dir,
        "hepCombineTest.AsymptoticLimits.mH120.root",
        &[],
        120.0,
        123456.0,
    );
    assert!(
        (limit[5] / 3.0777 - 1.0).abs() < 5e-3 && (limit[2] / 2.1797 - 1.0).abs() < 5e-3,
        "{limit:?}"
    );
}

/// A param line on r gives the signal strength its range in Combine's fits. `r param 1 0.5 [0,3]` with 12 events on
/// 5 + 10: r = 0.81989 -0.421775/+0.433832, rErr 0.420986 (Minuit's, with the range 0 to 3). With 100 events on
/// 5 + 20 the fit ends at 2.73167 and the interval at the top of the range: +0.268335, rErr 0.424989; MultiDimFit
/// has the same r and interval.
#[test]
fn r_stays_in_the_range_its_param_line_gives() {
    let get = |f: &RootFile<LocalFile>, b: &str| column(f, "tree_fit_sb", b)[0];
    let (dir, _, _) = run_text(
        "rparam-inside",
        &["-M", "FitDiagnostics"],
        &one_bin(12, 10, "1.05 1.05", "r param 1 0.5 [0,3]\n"),
    );
    let f = dir.open("hepFitDiagnosticsTest.root");
    for (branch, combine) in [
        ("r", 0.81989),
        ("rErr", 0.420986),
        ("rLoErr", 0.421775),
        ("rHiErr", 0.433832),
    ] {
        assert!(
            (get(&f, branch) / combine - 1.0).abs() < 5e-4,
            "{branch}: {} vs Combine's {combine}",
            get(&f, branch)
        );
    }
    // one r column, and its global observable
    let names: Vec<String> = branches(&f, "tree_fit_sb")
        .into_iter()
        .map(|(name, _)| name)
        .collect();
    assert_eq!(names.iter().filter(|name| *name == "r").count(), 1);
    assert!(names.iter().any(|name| name == "r_In"), "{names:?}");

    let top = one_bin(100, 20, "1.02 1.1", "r param 1 0.5 [0,3]\n");
    let (dir, _, _) = run_text("rparam-top", &["-M", "FitDiagnostics"], &top);
    let f = dir.open("hepFitDiagnosticsTest.root");
    let (r, err, hi) = (get(&f, "r"), get(&f, "rErr"), get(&f, "rHiErr"));
    assert!(
        (r / 2.73167 - 1.0).abs() < 5e-4 && (err / 0.424989 - 1.0).abs() < 5e-4,
        "{r} {err}"
    );
    assert!(
        (hi - (3.0 - r)).abs() < 1e-6 && (hi - 0.268335).abs() < 1e-3,
        "{hi}"
    );
    let (_, stdout, _) = run_text(
        "rparam-top-mdf",
        &["-M", "MultiDimFit", "--algo", "singles"],
        &top,
    );
    assert_eq!(printed(&stdout, "r :"), "+2.731   -0.444/+0.269 (68%)");
    // --rMax counts before the card's range
    let (dir, _, _) = run_text(
        "rparam-rmax",
        &["-M", "FitDiagnostics", "--rMax", "2"],
        &top,
    );
    assert_eq!(get(&dir.open("hepFitDiagnosticsTest.root"), "r"), 2.0);
}

/// A parameter that nothing depends on is none of Combine's fit: with `k extArg 2` and no formula of k, r = 2
/// -1.11126/+1.23939 with rErr 1.16604; with a rateParam on a bin that does not have its process, r = 5.07288
/// -1.11992/+1.20038 with rErr 1.15627. As a flat direction of the fit here it left rErr at 20 and every yield without
/// an error.
#[test]
fn a_parameter_nothing_depends_on_leaves_the_errors_alone() {
    let get = |f: &RootFile<LocalFile>, b: &str| column(f, "tree_fit_sb", b)[0];
    let (dir, _, _) = run_text(
        "unused-extarg",
        &[
            "-M",
            "FitDiagnostics",
            "--saveShapes",
            "--saveWithUncertainties",
        ],
        &one_bin(30, 20, "1.02 1.1", "k extArg 2\n"),
    );
    let f = dir.open("hepFitDiagnosticsTest.root");
    for (branch, combine) in [
        ("r", 1.99999),
        ("rErr", 1.16604),
        ("rLoErr", 1.11126),
        ("rHiErr", 1.23939),
    ] {
        assert!(
            (get(&f, branch) / combine - 1.0).abs() < 5e-4,
            "{branch}: {} vs Combine's {combine}",
            get(&f, branch)
        );
    }
    // Combine: 21.588 +- 2.02 in its 200 draws
    let bkg = f
        .histogram(
            f.directory_keys_at("shapes_fit_b/a")
                .unwrap()
                .iter()
                .find(|k| k.name == "bkg")
                .unwrap(),
        )
        .unwrap();
    assert!(
        (bkg.values()[0] / 21.588 - 1.0).abs() < 1e-4
            && (bkg.variances()[0].sqrt() / 2.0 - 1.0).abs() < 0.15,
        "{:?} {:?}",
        bkg.values(),
        bkg.variances()
    );

    let two = "imax 2\njmax 2\nkmax *\n---\nshapes * * FAKE\n---\nbin a b\nobservation 60 45\n---\nbin a a a b b\nprocess sig bkg qcd sig bkg\nprocess 0 1 2 0 1\nrate 5 20 10 4 30\n---\nlumi lnN 1.02 1.02 1.02 1.02 1.02\nSF rateParam b qcd 1 [0,5]\n";
    let (dir, _, _) = run_text("unused-rateparam", &["-M", "FitDiagnostics"], two);
    let f = dir.open("hepFitDiagnosticsTest.root");
    for (branch, combine) in [
        ("r", 5.07288),
        ("rErr", 1.15627),
        ("rLoErr", 1.11992),
        ("rHiErr", 1.20038),
    ] {
        assert!(
            (get(&f, branch) / combine - 1.0).abs() < 5e-4,
            "{branch}: {} vs Combine's {combine}",
            get(&f, branch)
        );
    }
}

/// The number after `prefix` on a printed line.
fn number(stdout: &str, prefix: &str) -> f64 {
    printed(stdout, prefix)
        .parse()
        .unwrap_or_else(|_| panic!("{prefix:?} in\n{stdout}"))
}

fn within(got: f64, combine: f64, tolerance: f64) -> bool {
    (got / combine - 1.0).abs() < tolerance
}

/// `--setParameterRanges` counts for every parameter, not for r alone (the others were read and dropped). With a
/// rateParam held to 0.9..1.1 the 45 events on 5 + 20 are an excess: Combine's significance is 4.26616, and 0 with
/// the card's own 0..5. A Gaussian nuisance keeps a range given here in the limits and the significance (1.91597
/// with lumi in -0.5..0.5), and loses it in the fits of FitDiagnostics as it loses its own: its background-only fit
/// has lumi at 0.801733 with or without the flag.
#[test]
fn parameter_ranges_of_the_command_line() {
    let rate_param = one_bin(45, 20, "1.02 1.02", "SF rateParam a bkg 1 [0,5]\n");
    let (_, stdout, _) = run_text("ranges-none", &["-M", "Significance"], &rate_param);
    assert_eq!(number(&stdout, "Significance:"), 0.0);
    let (_, stdout, _) = run_text(
        "ranges-rateparam",
        &["-M", "Significance", "--setParameterRanges", "SF=0.9,1.1"],
        &rate_param,
    );
    assert!(
        within(number(&stdout, "Significance:"), 4.26616, 1e-5),
        "{stdout}"
    );
    // Combine v10.5.1+ PR #1209: setting a parameter outside its range is now a strict error rather than
    // silently clamping to the nearest bound (in-range boundary values such as SF=5 are still accepted).
    let stderr = refused(
        "ranges-clip-err",
        &[
            "-M",
            "Significance",
            "--setParameters",
            "SF=9",
            "--freezeParameters",
            "SF",
        ],
        &rate_param,
    );
    assert!(stderr.contains("outside its range [0, 5]"), "{stderr}");
    let (_, stdout, _) = run_text(
        "ranges-clip-bound",
        &[
            "-M",
            "Significance",
            "--setParameters",
            "SF=5",
            "--freezeParameters",
            "SF",
        ],
        &rate_param,
    );
    assert_eq!(number(&stdout, "Significance:"), 0.0);
    let (_, stdout, _) = run_text(
        "ranges-frozen",
        &[
            "-M",
            "Significance",
            "--setParameters",
            "SF=1.2",
            "--freezeParameters",
            "SF",
        ],
        &rate_param,
    );
    assert!(
        within(number(&stdout, "Significance:"), 3.79519, 1e-5),
        "{stdout}"
    );

    let plain = one_bin(30, 20, "1.02 1.1", "");
    let (_, stdout, _) = run_text(
        "ranges-lnn",
        &[
            "-M",
            "Significance",
            "--setParameterRanges",
            "lumi=-0.5,0.5",
        ],
        &plain,
    );
    assert!(
        within(number(&stdout, "Significance:"), 1.91597, 1e-5),
        "{stdout}"
    );
    for (test, flags) in [
        (
            "ranges-fd",
            &[
                "-M",
                "FitDiagnostics",
                "--setParameterRanges",
                "lumi=-0.5,0.5",
            ][..],
        ),
        ("ranges-fd-plain", &["-M", "FitDiagnostics"][..]),
    ] {
        let (dir, _, _) = run_text(test, flags, &plain);
        let lumi = column(
            &dir.open("hepFitDiagnosticsTest.root"),
            "tree_fit_b",
            "lumi",
        )[0];
        assert!((lumi - 0.801733).abs() < 2e-5, "{flags:?}: {lumi}");
    }
    // Combine v10.5.1+ PR #1209: out-of-range --setParameters values (lumi=9 outside [-7, 7], or lumi=3 outside
    // [-0.5, 0.5]) fail loudly instead of clamping silently; in-range boundary values (lumi=7, lumi=0.5) still
    // reproduce Combine's exact held fits (r = 0 +0.349 and 1.787 -1.020/+1.152).
    let stderr = refused(
        "ranges-held-9-err",
        &[
            "-M",
            "MultiDimFit",
            "--algo",
            "singles",
            "--freezeParameters",
            "lumi",
            "--setParameters",
            "lumi=9",
        ],
        &plain,
    );
    assert!(stderr.contains("outside its range [-7, 7]"), "{stderr}");
    let stderr = refused(
        "ranges-held-end-err",
        &[
            "-M",
            "MultiDimFit",
            "--algo",
            "singles",
            "--freezeParameters",
            "lumi",
            "--setParameterRanges",
            "lumi=-0.5,0.5",
            "--setParameters",
            "lumi=3",
        ],
        &plain,
    );
    assert!(stderr.contains("outside its range [-0.5, 0.5]"), "{stderr}");
    let frozen = |test: &str, flags: &[&str]| {
        let args: Vec<&str> = [
            "-M",
            "MultiDimFit",
            "--algo",
            "singles",
            "--freezeParameters",
            "lumi",
        ]
        .iter()
        .chain(flags)
        .copied()
        .collect();
        printed(&run_text(test, &args, &plain).1, "r :").to_string()
    };
    assert_eq!(
        frozen("ranges-held-7", &["--setParameters", "lumi=7"]),
        "+0.000   -0.000/+0.349 (68%)"
    );
    assert_eq!(
        frozen(
            "ranges-held-end",
            &[
                "--setParameterRanges",
                "lumi=-0.5,0.5",
                "--setParameters",
                "lumi=0.5"
            ]
        ),
        "+1.787   -1.020/+1.152 (68%)"
    );
    assert_eq!(
        frozen("ranges-held-3", &["--setParameters", "lumi=3"]),
        "+0.637   -0.637/+1.096 (68%)"
    );
    // The signal strength floats in Combine's Significance, limits and FitDiagnostics whatever the command line
    // holds: 1.88739 and a limit of 4.1376 on this card, with r frozen at 1 too (held there, the significance was
    // 1.66186)
    let held = ["--setParameters", "r=1", "--freezeParameters", "r"];
    let args: Vec<&str> = ["-M", "Significance"]
        .iter()
        .chain(&held)
        .copied()
        .collect();
    assert!(within(
        number(&run_text("held-r-z", &args, &plain).1, "Significance:"),
        1.88739,
        1e-5
    ));
    let args: Vec<&str> = ["-M", "AsymptoticLimits"]
        .iter()
        .chain(&held)
        .copied()
        .collect();
    assert!(within(
        number(
            &run_text("held-r-limit", &args, &plain).1,
            "Observed Limit: r <"
        ),
        4.1376,
        5e-3
    ));
    let args: Vec<&str> = ["-M", "FitDiagnostics"]
        .iter()
        .chain(&held)
        .copied()
        .collect();
    assert!(
        printed(&run_text("held-r-fd", &args, &plain).1, "Best fit r:").starts_with("2  -1.111")
    );
    // without an algorithm MultiDimFit prints the best fit alone (Combine: +1.999, at its tolerance)
    let (_, stdout, _) = run_text("mdf-none", &["-M", "MultiDimFit"], &plain);
    assert!(
        stdout.contains("\n --- MultiDimFit ---\nbest fit parameter values: \n   r :    +2.000\n"),
        "{stdout}"
    );
}

/// The signal strength a dataset is generated at. Combine sets r to `--expectSignal`, and RooFit moves a value
/// outside r's range to the range's end: with `--expectSignal 30` the Asimov dataset is that of r = 20 (a
/// significance of 12.524), and of r = 30 with `--rMax 40` (16.9627; a nuisance is at the end of its own range in
/// both). Without the flag, the r of `--setParameters` is the one (1.88739 for r = 2), and with both the flag
/// (0.982528). The dataset is made at the nuisances' values as they stand: 1.57387 with lumi set to 1.5.
#[test]
fn the_signal_strength_of_an_asimov_dataset() {
    let text = one_bin(30, 20, "1.02 1.1", "");
    let significance = |test: &str, flags: &[&str]| {
        let args: Vec<&str> = ["-M", "Significance", "-t", "-1"]
            .iter()
            .chain(flags)
            .copied()
            .collect();
        let (_, stdout, stderr) = run_text(test, &args, &text);
        (number(&stdout, "Significance:"), stderr)
    };
    let (z, note) = significance("signal-30", &["--expectSignal", "30"]);
    assert!(
        within(z, 12.524, 1e-5)
            && note.contains("a signal strength of 30 is outside r's range, 0 to 20"),
        "{z} {note}"
    );
    let (z, note) = significance("signal-30-wide", &["--expectSignal", "30", "--rMax", "40"]);
    assert!(within(z, 16.9627, 1e-5) && note.is_empty(), "{z} {note}");
    // (the strength is a float, and the next one above 20 is outside: it was said to be 20, outside 0 to 20)
    let (_, note) = significance("signal-next-float", &["--expectSignal", "20.000002"]);
    assert!(note.contains("a signal strength of 20.000002 is outside r's range, 0 to 20: the dataset is generated at r = 20,"), "{note}");
    // (and a float that is long written out has its exponent: it was a 1 and thirty noughts)
    let (z, note) = significance("signal-1e30", &["--expectSignal", "1e30"]);
    assert!(
        within(z, 12.524, 1e-5)
            && note.contains("a signal strength of 1e30 is outside r's range, 0 to 20:"),
        "{z} {note}"
    );
    assert!(
        significance("signal-at-the-top", &["--expectSignal", "20.0000001"])
            .1
            .is_empty()
    );
    assert!(within(
        significance("signal-set", &["--setParameters", "r=2"]).0,
        1.88739,
        1e-5
    ));
    assert!(within(
        significance(
            "signal-both",
            &["--setParameters", "r=2", "--expectSignal", "1"]
        )
        .0,
        0.982528,
        2e-5
    ));
    assert_eq!(significance("signal-none", &[]).0, 0.0);
    assert!(within(
        significance(
            "signal-nuisance",
            &["--expectSignal", "1", "--setParameters", "lumi=1.5"]
        )
        .0,
        1.57387,
        2e-5
    ));
    // a negative one is the range's lower end: the limit is the one of no signal, Combine's 2.1602
    let (_, stdout, stderr) = run_text(
        "signal-negative",
        &["-M", "AsymptoticLimits", "-t", "-1", "--expectSignal", "-1"],
        &text,
    );
    assert!(
        within(number(&stdout, "Observed Limit: r <"), 2.1602, 5e-3)
            && stderr.contains("generated at r = 0"),
        "{stdout} {stderr}"
    );
}

/// `-t -1 --toysFrequentist`: the Asimov dataset of a fit of the nuisances to the data, with the observables moved
/// to the fitted values (the flag was read and the dataset was the pre-fit one). Combine on the counting card, at
/// r = 1: a significance of 1.00873, for 1.05813 on the pre-fit dataset, and 1.00397 with `--bypassFrequentistFit`,
/// which leaves the fit out and still moves the observables (the gmN line's from 40 to the 41 its parameter starts
/// at). At r = 0: a limit of 2.2611 with a median expected one of 2.2578. MultiDimFit: r = 1 -0.992/+1.173.
#[test]
fn the_frequentist_asimov_dataset() {
    let significance = |test: &str, flags: &[&str]| {
        let args: Vec<&str> = ["-M", "Significance", "-t", "-1", "--expectSignal", "1"]
            .iter()
            .chain(flags)
            .copied()
            .collect();
        number(&run(test, &args, "counting.txt").1, "Significance:")
    };
    let (prefit, fitted, bypassed) = (
        significance("freq-prefit", &[]),
        significance("freq-fitted", &["--toysFrequentist"]),
        significance(
            "freq-bypass",
            &["--toysFrequentist", "--bypassFrequentistFit"],
        ),
    );
    assert!(
        within(prefit, 1.05813, 2e-5)
            && within(fitted, 1.00873, 1e-4)
            && within(bypassed, 1.00397, 2e-5),
        "{prefit} {fitted} {bypassed}"
    );

    let (dir, stdout) = run(
        "freq-limits",
        &["-M", "AsymptoticLimits", "-t", "-1", "--toysFrequentist"],
        "counting.txt",
    );
    assert!(
        within(number(&stdout, "Observed Limit: r <"), 2.2611, 5e-3)
            && within(number(&stdout, "Expected 50.0%: r <"), 2.2578, 5e-3),
        "{stdout}"
    );
    assert_eq!(
        limit_tree(
            &dir,
            "hepCombineTest.AsymptoticLimits.mH120.root",
            &[],
            120.0,
            123456.0
        )
        .1,
        [-1.0; 6]
    );
    let (_, stdout) = run(
        "freq-mdf",
        &[
            "-M",
            "MultiDimFit",
            "--algo",
            "singles",
            "-t",
            "-1",
            "--toysFrequentist",
            "--expectSignal",
            "1",
        ],
        "counting.txt",
    );
    assert_eq!(printed(&stdout, "r :"), "+1.000   -0.992/+1.173 (68%)");
}

/// In AsymptoticLimits `--bypassFrequentistFit` counts as `--noFitAsimov`: Combine has 3.0976 observed and 2.0547
/// expected with either on the counting card, for 3.1368 and 2.2578 without.
#[test]
fn the_asimov_dataset_of_the_limits_without_its_fit() {
    for (test, flags, observed, median) in [
        ("nofit-plain", &[][..], 3.1368, 2.2578),
        ("nofit-asimov", &["--noFitAsimov"][..], 3.0976, 2.0547),
        (
            "nofit-bypass",
            &["--bypassFrequentistFit"][..],
            3.0976,
            2.0547,
        ),
    ] {
        let args: Vec<&str> = ["-M", "AsymptoticLimits"]
            .iter()
            .chain(flags)
            .copied()
            .collect();
        let (_, stdout) = run(test, &args, "counting.txt");
        assert!(
            within(number(&stdout, "Observed Limit: r <"), observed, 5e-3)
                && within(number(&stdout, "Expected 50.0%: r <"), median, 5e-3),
            "{flags:?}: {stdout}"
        );
    }
}

/// Combine fits r on the data within r's range before it searches for the limit, and measures from that fit. With
/// 150 events on 5 + 20 the best r is 26, beyond the default range: the limit is 34.3660, and 30.4674 with
/// `--rMax 40`, which holds the best fit. Here as there, with a line that says so in the first case.
#[test]
fn the_observed_limit_is_measured_from_a_fit_in_the_range_of_r() {
    let text = one_bin(150, 20, "1.02 1.1", "");
    let (_, stdout, stderr) = run_text("limit-top", &["-M", "AsymptoticLimits"], &text);
    assert!(
        within(number(&stdout, "Observed Limit: r <"), 34.3660, 5e-3)
            && stderr.contains("the best fit of r is at the top of its range, 20"),
        "{stdout} {stderr}"
    );
    let (_, stdout, stderr) = run_text(
        "limit-wide",
        &["-M", "AsymptoticLimits", "--rMax", "40"],
        &text,
    );
    assert!(
        within(number(&stdout, "Observed Limit: r <"), 30.4674, 5e-3) && stderr.is_empty(),
        "{stdout} {stderr}"
    );
    // the significance does not depend on the range: 15.2075, with the lnN nuisance at the end of its own
    for (test, flags) in [
        ("z-default", &[][..]),
        ("z-wide", &["--rMax", "100"][..]),
        ("z-narrow", &["--rMax", "10"][..]),
    ] {
        let args: Vec<&str> = ["-M", "Significance"]
            .iter()
            .chain(flags)
            .copied()
            .collect();
        assert!(
            within(
                number(&run_text(test, &args, &text).1, "Significance:"),
                15.2075,
                1e-5
            ),
            "{flags:?}"
        );
    }
}

/// The toys of the saturated test are Combine's frequentist toys: generated at `--expectSignal`, which is 0 without
/// the flag, from the nuisances fitted to the data at that r. They were generated at the best fit of r, where one
/// bin with a free signal fits every toy: of 400 toys 4 had a statistic above 0.001, where Combine has 205 (and 68
/// with `--expectSignal 1`).
#[test]
fn goodness_of_fit_toys_are_generated_at_the_expected_signal() {
    let text = one_bin(30, 20, "1.02 1.1", "");
    let above = |test: &str, flags: &[&str]| {
        let args: Vec<&str> = [
            "-M",
            "GoodnessOfFit",
            "--algo",
            "saturated",
            "-t",
            "400",
            "--toysFrequentist",
            "-s",
            "7",
        ]
        .iter()
        .chain(flags)
        .copied()
        .collect();
        let (dir, _, _) = run_text(test, &args, &text);
        let (limit, _, _) = limit_tree(
            &dir,
            "hepCombineTest.GoodnessOfFit.mH120.7.root",
            &[],
            120.0,
            7.0,
        );
        assert_eq!(limit.len(), 400);
        limit.iter().filter(|t| **t > 1e-3).count()
    };
    let (background, signal, bypassed) = (
        above("gof-b", &[]),
        above("gof-s", &["--expectSignal", "1"]),
        above("gof-bypass", &["--bypassFrequentistFit"]),
    );
    assert!((170..=240).contains(&background), "{background}");
    assert!((40..=100).contains(&signal), "{signal}");
    assert!((170..=240).contains(&bypassed), "{bypassed}");
}

/// `observation` events on a signal of 5 and a background of 8, with a 10% lnN `lumi` on both and a 30% lnN `bk` on
/// the background.
fn two_nuisances(observation: u32) -> String {
    one_bin(observation, 8, "1.1 1.1", "bk lnN - 1.3\n")
}

/// 30 events on a signal of 5 and a background of 20, without a nuisance.
const NO_NUISANCE: &str = "imax 1\njmax 1\nkmax 0\n---\nshapes * * FAKE\n---\nbin a\nobservation 30\n---\nbin a a\nprocess sig bkg\nprocess 0 1\nrate 5 20\n---\n";

/// The one entry of a branch.
fn value(f: &RootFile<LocalFile>, tree: &str, branch: &str) -> f64 {
    let v = column(f, tree, branch);
    assert_eq!(v.len(), 1, "{tree}/{branch}");
    v[0]
}

fn branch_names(f: &RootFile<LocalFile>, tree: &str) -> Vec<String> {
    branches(f, tree).into_iter().map(|b| b.0).collect()
}

/// A card of `tests/vectors/inputs/` with its shapes file named in full, so that its text can be written anywhere.
fn vector_text(name: &str) -> String {
    std::fs::read_to_string(card(name))
        .unwrap()
        .replace("shapes.root", &card("shapes.root"))
}

/// r's range is set by `--rMin` and `--rMax` first and by `--setParameterRanges` after them, whatever their order on
/// the command line, and of two ranges of r the last one counts. With 30 events on 5 + 8 Combine 10.3.1 has
/// r = 4.40015 -1.22802/+1.39707 with `--rMax 2 --setParameterRanges r=0,10` in either order and with
/// `r=0,3:r=0,10`, and r = 3, the top, with `r=0,10:r=0,3`. A dataset is generated at a signal strength inside that
/// range: with `--expectSignal 6` the significance is 4.73434 where r goes to 8, by `--rMax 8` or by
/// `--rMax 5 --setParameterRanges r=0,8`, and that of r = 5, 4.21661, with `--rMax 5`. (`--setParameterRanges r=`
/// was one more upper end here, and the smallest counted.)
#[test]
fn the_range_of_r_is_set_by_set_parameter_ranges_last() {
    let text = two_nuisances(30);
    let orders: [&[&str]; 3] = [
        &["--rMax", "2", "--setParameterRanges", "r=0,10"],
        &["--setParameterRanges", "r=0,10", "--rMax", "2"],
        &["--setParameterRanges", "r=0,3:r=0,10"],
    ];
    for (i, flags) in orders.iter().enumerate() {
        let args: Vec<&str> = ["-M", "FitDiagnostics"]
            .iter()
            .chain(*flags)
            .copied()
            .collect();
        let (dir, _, _) = run_text(&format!("r-range-{i}"), &args, &text);
        let f = dir.open("hepFitDiagnosticsTest.root");
        for (branch, combine) in [("r", 4.40015), ("rLoErr", 1.22802), ("rHiErr", 1.39707)] {
            assert!(
                within(value(&f, "tree_fit_sb", branch), combine, 5e-4),
                "{flags:?}: {branch}"
            );
        }
    }
    let (dir, _, _) = run_text(
        "r-range-last",
        &[
            "-M",
            "FitDiagnostics",
            "--setParameterRanges",
            "r=0,10:r=0,3",
        ],
        &text,
    );
    assert_eq!(
        value(&dir.open("hepFitDiagnosticsTest.root"), "tree_fit_sb", "r"),
        3.0
    );

    let significance = |test: &str, flags: &[&str]| {
        let args: Vec<&str> = ["-M", "Significance", "-t", "-1", "--expectSignal", "6"]
            .iter()
            .chain(flags)
            .copied()
            .collect();
        let (_, stdout, stderr) = run_text(test, &args, &text);
        (number(&stdout, "Significance:"), stderr)
    };
    for (test, flags) in [
        (
            "r-generated-range",
            &["--rMax", "5", "--setParameterRanges", "r=0,8"][..],
        ),
        ("r-generated-rmax", &["--rMax", "8"]),
    ] {
        let (z, stderr) = significance(test, flags);
        assert!(
            within(z, 4.73434, 1e-5) && !stderr.contains("generated at"),
            "{flags:?}: {z} {stderr}"
        );
    }
    let (z, stderr) = significance("r-generated-clipped", &["--rMax", "5"]);
    assert!(within(z, 4.21661, 1e-5), "{z}");
    assert!(stderr.contains("a signal strength of 6 is outside r's range, 0 to 5: the dataset is generated at r = 5"), "{stderr}");
}

/// A scan of r over a range that starts above 0, which Combine's grid of MultiDimFit takes from
/// `--setParameterRanges` or from `--rMin`: the best fit is the lower end where the likelihood falls from there.
/// 12 events on 5 + 8, four points in 1 to 5: Combine has deltaNLL 0.285038, 1.55477, 3.42513 and 5.64934 above
/// r = 1, either way. With `-t -1` the dataset is the one of r = 1, the end of the range nearest the 0 it is asked
/// for, and the same with `--expectSignal 0.5`: 0.153769, 1.19488, 2.8807 and 4.95441 (above a best fit Combine has
/// at 1.01014, which is its tolerance). From 0 to `--rMax 4` its best fit is 0.805257, and the points are 0.0658749,
/// 0.312453, 1.58217 and 3.45254 above it (5e-5 less than here, where the best fit is at 0.8).
#[test]
fn a_grid_scan_can_start_above_zero() {
    let text = two_nuisances(12);
    let scan = |test: &str, flags: &[&str]| {
        let args: Vec<&str> = ["-M", "MultiDimFit", "--algo", "grid", "--points", "4"]
            .iter()
            .chain(flags)
            .copied()
            .collect();
        let (dir, _, stderr) = run_text(test, &args, &text);
        let f = dir.open("hepCombineTest.MultiDimFit.mH120.root");
        (
            column(&f, "limit", "r"),
            column(&f, "limit", "deltaNLL"),
            stderr,
        )
    };
    let close = |got: &[f64], combine: [f64; 4], tolerance: f64| {
        got[0] == 0.0
            && got[1..]
                .iter()
                .zip(combine)
                .all(|(g, c)| (g - c).abs() < tolerance)
    };
    for (test, flags) in [
        ("grid-range", &["--setParameterRanges", "r=1,5"][..]),
        ("grid-rmin", &["--rMin", "1", "--rMax", "5"]),
    ] {
        let (r, nll, _) = scan(test, flags);
        assert_eq!(r, [1.0, 1.5, 2.5, 3.5, 4.5], "{flags:?}");
        assert!(
            close(&nll, [0.285038, 1.55477, 3.42513, 5.64934], 5e-5),
            "{flags:?}: {nll:?}"
        );
    }
    for (test, flags) in [
        ("grid-asimov", &["-t", "-1"][..]),
        ("grid-asimov-signal", &["-t", "-1", "--expectSignal", "0.5"]),
    ] {
        let args: Vec<&str> = ["--setParameterRanges", "r=1,5"]
            .iter()
            .chain(flags)
            .copied()
            .collect();
        let (r, nll, stderr) = scan(test, &args);
        assert!(
            r[0] == 1.0 && close(&nll, [0.153769, 1.19488, 2.8807, 4.95441], 2e-4),
            "{flags:?}: {r:?} {nll:?}"
        );
        assert!(
            stderr.contains("the dataset is generated at r = 1"),
            "{stderr}"
        );
    }
    let (r, nll, _) = scan("grid-rmax", &["--rMax", "4"]);
    assert!(
        within(r[0], 0.8, 1e-5) && r[1..] == [0.5, 1.5, 2.5, 3.5],
        "{r:?}"
    );
    assert!(
        close(&nll, [0.0658749, 0.312453, 1.58217, 3.45254], 1e-4),
        "{nll:?}"
    );
}

/// The saturated statistic is twice the difference between the fit and the best any model could do, and a nuisance
/// that cannot reach its observable pays its constraint in both: Combine's saturated model has the constraints, and
/// minimises with the same parameters held and in the same ranges. With the background's nuisance held at 1 on 12
/// events on 5 + 8 Combine has 1.1e-05, which is nothing, where its constraint was counted here (1); with lumi kept
/// in 0.5 to 1 on four channels it has 0.280677 (at a tolerance of 0.001; 0.280839 at its own). In the toys a held
/// nuisance's observable is not drawn: 500 toys have a mean of 0.59 +- 0.07 in Combine (1.59 here before), and a
/// parameter nothing depends on changes none of them (0.53 +- 0.05 with a line `x param 0 1`, 0.54 +- 0.05 without).
#[test]
fn the_saturated_statistic_with_nuisances_held() {
    let text = two_nuisances(12);
    let test_of = |test: &str, flags: &[&str], text: &str| {
        let args: Vec<&str> = ["-M", "GoodnessOfFit", "--algo", "saturated"]
            .iter()
            .chain(flags)
            .copied()
            .collect();
        run_text(test, &args, text)
    };
    let (_, stdout, _) = test_of(
        "gof-held",
        &["--setParameters", "bk=1", "--freezeParameters", "bk"],
        &text,
    );
    assert!(
        number(&stdout, "Best fit test statistic:").abs() < 1e-4,
        "{stdout}"
    );

    let four = "imax 4\njmax 2\nkmax *\n---\nshapes * * FAKE\n---\nbin A B C D\nobservation 25 14 9 30\n---\n\
                bin A A A B B B C C C D D D\nprocess sig bkg oth sig bkg oth sig bkg oth sig bkg oth\nprocess 0 1 2 0 1 2 0 1 2 0 1 2\n\
                rate 4 12 6 2 9 1.5 1 6 3 0.5 25 2\n---\nlumi lnN 1.05 1.05 1.05 1.05 1.05 1.05 1.05 1.05 1.05 1.05 1.05 1.05\n\
                cr gmN 30 - - 0.2 - - 0.05 - - 0.1 - - -\nfree lnU - - - - - - - - - - - 2.0\nxs lnN - - 1.2 - - - - - - - - -\n\
                norm rateParam A bkg 1\nnorm rateParam B bkg 1\nnorm param 1 0.3\n";
    let (_, stdout, _) = test_of("gof-range", &["--setParameterRanges", "lumi=0.5,1"], four);
    assert!(
        within(number(&stdout, "Best fit test statistic:"), 0.280677, 1e-4),
        "{stdout}"
    );

    let toys = |test: &str, flags: &[&str], text: &str| {
        let args: Vec<&str> = ["-t", "500", "-s", "11", "--toysFrequentist"]
            .iter()
            .chain(flags)
            .copied()
            .collect();
        let (dir, _, _) = test_of(test, &args, text);
        let (limit, _, _) = limit_tree(
            &dir,
            "hepCombineTest.GoodnessOfFit.mH120.11.root",
            &[],
            120.0,
            11.0,
        );
        assert_eq!(limit.len(), 500);
        limit
    };
    let held = toys("gof-held-toys", &["--freezeParameters", "bk"], &text);
    let mean = held.iter().sum::<f64>() / 500.0;
    assert!(mean > 0.4 && mean < 0.8, "{mean}");
    let (plain, unused) = (
        toys("gof-plain-toys", &[], &text),
        toys("gof-unused-toys", &[], &format!("{text}x param 0 1\n")),
    );
    assert!(
        plain.iter().zip(&unused).all(|(a, b)| (a - b).abs() < 1e-9),
        "{:?}\n{:?}",
        &plain[..8],
        &unused[..8]
    );
}

/// What FitDiagnostics writes when the command line sets or holds nuisances (Combine 10.3.1, 12 events on 5 + 8):
/// `nll_min` is measured from the point the fits start at, with the values of `--setParameters` (-0.126262 for the
/// background-only fit and -0.61721 for the other with `bk=1`, which are -0.374633 and -0.865581 without it), and
/// the pre-fit shapes are those of that point, a background of 8 x 1.3. A held nuisance has its `_In` branch in the
/// three trees and no branch of its own. With every nuisance held nothing is left for Minuit without the signal,
/// and Combine's background-only fit is a failed one: a status of -1, -999 for the nuisances, no shapes_fit_b.
#[test]
fn fit_diagnostics_with_nuisances_set_or_held() {
    let text = two_nuisances(12);
    let fd = |test: &str, flags: &[&str]| {
        let args: Vec<&str> = ["-M", "FitDiagnostics", "--saveShapes"]
            .iter()
            .chain(flags)
            .copied()
            .collect();
        run_text(test, &args, &text).0
    };
    let all = [
        "shapes_prefit",
        "shapes_fit_b",
        "shapes_fit_s",
        "tree_fit_sb",
        "tree_fit_b",
        "tree_prefit",
    ];

    let dir = fd("fd-plain", &[]);
    let f = dir.open("hepFitDiagnosticsTest.root");
    for (tree, branch, combine) in [
        ("tree_fit_b", "nll_min", -0.374633),
        ("tree_fit_sb", "nll_min", -0.865581),
        ("tree_fit_sb", "nll_nll0", -0.490948),
    ] {
        assert!(
            (value(&f, tree, branch) - combine).abs() < 2e-6,
            "{tree} {branch}"
        );
    }

    let dir = fd("fd-set", &["--setParameters", "bk=1"]);
    let f = dir.open("hepFitDiagnosticsTest.root");
    assert_eq!(key_names(&f, ""), all);
    for (tree, branch, combine) in [
        ("tree_fit_b", "nll_min", -0.126262),
        ("tree_fit_sb", "nll_min", -0.61721),
        ("tree_fit_sb", "nll_nll0", -0.490948),
        ("tree_fit_b", "bk", 0.622918),
    ] {
        assert!(
            (value(&f, tree, branch) - combine).abs() < 2e-5,
            "{tree} {branch}: {}",
            value(&f, tree, branch)
        );
    }
    assert_eq!(value(&f, "tree_prefit", "bk"), 1.0);
    for (name, events) in [("bkg", 10.4), ("sig", 5.0), ("total", 15.4)] {
        let got = f
            .histogram_at(&format!("shapes_prefit/a/{name}"))
            .unwrap()
            .values()[0];
        assert!((got - events).abs() < 1e-5, "{name}: {got}");
    }

    let dir = fd(
        "fd-set-held",
        &["--setParameters", "bk=1", "--freezeParameters", "bk"],
    );
    let f = dir.open("hepFitDiagnosticsTest.root");
    assert_eq!(key_names(&f, ""), all);
    for (tree, branch, combine) in [
        ("tree_fit_b", "nll_min", -0.0106198),
        ("tree_fit_sb", "nll_min", -0.11721),
        ("tree_fit_sb", "nll_nll0", -0.10659),
        ("tree_fit_b", "lumi", 0.139253),
    ] {
        assert!(
            (value(&f, tree, branch) - combine).abs() < 2e-5,
            "{tree} {branch}: {}",
            value(&f, tree, branch)
        );
    }
    assert_eq!(
        branch_names(&f, "tree_prefit"),
        ["lumi_In", "bk_In", "lumi"]
    );
    for (tree, fixed) in [
        ("tree_fit_b", FIT_FIXED.len()),
        ("tree_fit_sb", FIT_FIXED.len() + 1),
    ] {
        assert_eq!(
            branch_names(&f, tree)[fixed..],
            ["lumi_In", "bk_In", "lumi"],
            "{tree}"
        );
        assert_eq!(value(&f, tree, "bk_In"), 0.0);
    }

    let dir = fd("fd-all-held", &["--freezeParameters", "lumi,bk"]);
    let f = dir.open("hepFitDiagnosticsTest.root");
    assert_eq!(
        key_names(&f, ""),
        [
            "shapes_prefit",
            "shapes_fit_s",
            "tree_fit_sb",
            "tree_fit_b",
            "tree_prefit"
        ]
    );
    assert_eq!(branch_names(&f, "tree_prefit"), ["lumi_In", "bk_In"]);
    assert_eq!(
        branch_names(&f, "tree_fit_b")[FIT_FIXED.len()..],
        ["lumi_In", "bk_In"]
    );
    for (branch, combine) in [
        ("fit_status", -1.0),
        ("numbadnll", -1.0),
        ("nll_min", 0.0),
        ("r", 0.0),
        ("rErr", 0.0),
        ("lumi_In", -999.0),
        ("bk_In", -999.0),
    ] {
        assert!(
            (value(&f, "tree_fit_b", branch) - combine).abs() < 1e-12,
            "{branch}"
        );
    }
    for (branch, combine) in [
        ("r", 0.8),
        ("rErr", 0.68922),
        ("rLoErr", 0.62782),
        ("rHiErr", 0.76103),
        ("nll_min", -0.865581),
        ("nll_nll0", -0.865581),
    ] {
        assert!(
            within(value(&f, "tree_fit_sb", branch), combine, 5e-5),
            "{branch}: {}",
            value(&f, "tree_fit_sb", branch)
        );
    }
    assert_eq!(
        (
            value(&f, "tree_fit_sb", "lumi_In"),
            value(&f, "tree_fit_sb", "fit_status")
        ),
        (0.0, 0.0)
    );
}

/// Cards without a nuisance for Minuit. Combine's FitDiagnostics makes its pre-fit block only where a nuisance has a
/// constraint: without one there is no shapes_prefit, and a tree_prefit without a branch, which is left out here and
/// said. Its background-only fit is the failed one where no parameter floats at all (30 events on 5 + 20 without a
/// systematic: r = 2 -1.02968/+1.16322, rErr 1.08939), and a fit like any other where a rateParam floats
/// (r = 3.99999 -1.11303/+1.2242 on two channels that share one). With the bins' parameters of autoMCStats alone the
/// pre-fit block is there and the background-only fit is the failed one again: those parameters are minimised
/// analytically and Minuit has none, and nll_min is the NLL that minimisation reaches, -0.586855.
#[test]
fn fit_diagnostics_without_a_nuisance_to_fit() {
    let args = ["-M", "FitDiagnostics", "--saveShapes"];
    let failed = [
        ("fit_status", -1.0),
        ("numbadnll", -1.0),
        ("r", 0.0),
        ("rErr", 0.0),
        ("rLoErr", 0.0),
        ("rHiErr", 0.0),
    ];

    let none = "imax 1\njmax 1\nkmax 0\n---\nshapes * * FAKE\n---\nbin a\nobservation 30\n---\nbin a a\nprocess sig bkg\nprocess 0 1\nrate 5 20\n---\n";
    let (dir, _, stderr) = run_text("fd-no-nuisance", &args, none);
    let f = dir.open("hepFitDiagnosticsTest.root");
    assert_eq!(
        key_names(&f, ""),
        ["shapes_fit_s", "tree_fit_sb", "tree_fit_b"]
    );
    assert!(
        stderr.contains(
            "no nuisance parameter: Combine's tree_prefit has no branch then, and is not written"
        ),
        "{stderr}"
    );
    assert_eq!(branch_names(&f, "tree_fit_b").len(), FIT_FIXED.len());
    for (branch, combine) in failed.into_iter().chain([("nll_min", 0.0)]) {
        assert!(
            (value(&f, "tree_fit_b", branch) - combine).abs() < 1e-12,
            "{branch}"
        );
    }
    for (branch, combine) in [
        ("r", 2.0),
        ("rErr", 1.08939),
        ("rLoErr", 1.02968),
        ("rHiErr", 1.16322),
        ("nll_min", -2.16395),
        ("nll_nll0", -2.16395),
    ] {
        assert!(
            within(value(&f, "tree_fit_sb", branch), combine, 5e-4),
            "{branch}: {}",
            value(&f, "tree_fit_sb", branch)
        );
    }

    let rate_param = "imax 2\njmax 1\nkmax *\n---\nshapes * * FAKE\n---\nbin A B\nobservation 30 25\n---\nbin A A B\nprocess sig bkg bkg\nprocess 0 1 1\nrate 5 8 20\n---\nSF rateParam * bkg 1\n";
    let (dir, _, _) = run_text("fd-rateparam-only", &args, rate_param);
    let f = dir.open("hepFitDiagnosticsTest.root");
    assert_eq!(
        key_names(&f, ""),
        ["shapes_fit_b", "shapes_fit_s", "tree_fit_sb", "tree_fit_b"]
    );
    assert_eq!(branch_names(&f, "tree_fit_b").len(), FIT_FIXED.len());
    assert_eq!(
        (
            value(&f, "tree_fit_b", "fit_status"),
            value(&f, "tree_fit_b", "numbadnll")
        ),
        (0.0, 0.0)
    );
    for (tree, branch, combine) in [
        ("tree_fit_b", "nll_min", -10.1321),
        ("tree_fit_sb", "r", 3.99999),
        ("tree_fit_sb", "rErr", 1.16206),
        ("tree_fit_sb", "rLoErr", 1.11303),
        ("tree_fit_sb", "nll_nll0", -8.09919),
    ] {
        assert!(
            within(value(&f, tree, branch), combine, 5e-4),
            "{tree} {branch}: {}",
            value(&f, tree, branch)
        );
    }

    let systematics = ["lumi ", "bnorm ", "jes ", "res "];
    let bins_only: String = vector_text("shape_auto.txt")
        .lines()
        .filter(|l| !systematics.iter().any(|s| l.starts_with(s)))
        .map(|l| format!("{l}\n"))
        .collect();
    let (dir, _, _) = run_text("fd-bins-only", &args, &bins_only);
    let f = dir.open("hepFitDiagnosticsTest.root");
    assert_eq!(
        key_names(&f, ""),
        [
            "shapes_prefit",
            "shapes_fit_s",
            "tree_fit_sb",
            "tree_fit_b",
            "tree_prefit"
        ]
    );
    for (branch, combine) in failed {
        assert_eq!(value(&f, "tree_fit_b", branch), combine, "{branch}");
    }
    assert!(
        (value(&f, "tree_fit_b", "nll_min") - -0.586855).abs() < 2e-6,
        "{}",
        value(&f, "tree_fit_b", "nll_min")
    );
    for p in &SHAPE_AUTO_NUISANCES[4..] {
        assert_eq!(
            (
                value(&f, "tree_fit_b", p),
                value(&f, "tree_fit_b", &format!("{p}_In"))
            ),
            (-999.0, -999.0),
            "{p}"
        );
    }
    for (branch, combine) in [
        ("r", 1.90926),
        ("rErr", 0.814428),
        ("rLoErr", 0.776529),
        ("rHiErr", 0.856895),
        ("nll_min", -4.26122),
        ("nll_nll0", -3.67436),
    ] {
        assert!(
            within(value(&f, "tree_fit_sb", branch), combine, 5e-4),
            "{branch}: {}",
            value(&f, "tree_fit_sb", branch)
        );
    }

    // Told to minimise the bins' parameters itself (`--X-rtd MINIMIZER_no_analytic`), Combine's minimiser has them,
    // and its background-only fit is a fit: status 0, the parameters where the NLL is lowest (0.0520669 to
    // 0.533257 at Combine's tolerance), a shapes_fit_b, the same nll_min. (The define was passed over, and the
    // failed fit written.) Set to 0, or set and then set to 0, it is off
    let minuit = |test: &str, defines: &[&str]| {
        let flags: Vec<&str> = defines.iter().flat_map(|d| ["--X-rtd", *d]).collect();
        run_text(test, &[&args[..], &flags[..]].concat(), &bins_only).0
    };
    let dir = minuit("fd-bins-only-minuit", &["MINIMIZER_no_analytic"]);
    let f = dir.open("hepFitDiagnosticsTest.root");
    assert_eq!(
        key_names(&f, ""),
        [
            "shapes_prefit",
            "shapes_fit_b",
            "shapes_fit_s",
            "tree_fit_sb",
            "tree_fit_b",
            "tree_prefit"
        ]
    );
    assert_eq!(
        (
            value(&f, "tree_fit_b", "fit_status"),
            value(&f, "tree_fit_b", "numbadnll")
        ),
        (0.0, 0.0)
    );
    assert!(
        (value(&f, "tree_fit_b", "nll_min") - -0.586855).abs() < 2e-6,
        "{}",
        value(&f, "tree_fit_b", "nll_min")
    );
    for (p, combine) in SHAPE_AUTO_NUISANCES[4..].iter().zip([
        0.0520669, 0.114357, 0.420675, 0.48803, 0.431416, 0.0524908, 0.242525, 0.533257,
    ]) {
        let (fitted, observable) = (
            value(&f, "tree_fit_b", p),
            value(&f, "tree_fit_b", &format!("{p}_In")),
        );
        assert!(
            (fitted - combine).abs() < 1e-3 && observable == 0.0,
            "{p}: {fitted} {observable}"
        );
    }
    for (test, defines) in [
        ("fd-bins-only-off", &["MINIMIZER_no_analytic=0"][..]),
        (
            "fd-bins-only-off-last",
            &["MINIMIZER_no_analytic", "MINIMIZER_no_analytic=0"][..],
        ),
    ] {
        let f = minuit(test, defines).open("hepFitDiagnosticsTest.root");
        assert_eq!(
            (
                value(&f, "tree_fit_b", "fit_status"),
                value(&f, "tree_fit_b", SHAPE_AUTO_NUISANCES[4])
            ),
            (-1.0, -999.0),
            "{test}"
        );
    }
}

/// `--robustHesse 1`: Combine's FitDiagnostics gives r the error of the robust covariance as it is (1.30737 for 30
/// events on 5 + 8, where Minuit's is 1.29979; 0.760372 for 6 events, where r ends at 0), and, as that result has
/// no interval, prints and writes the distance to each end of r's range: "Best fit r: 4.40014  -4.40014/+15.5999",
/// rows at 0 and 20, the error in the last row. The option is boost's bool: `0`, `false`, `off` and `no` are the
/// fit without it (rErr 1.29979, +1.39704), and an empty word is true, as `1` and `yes` are (it stopped the run
/// here).
#[test]
fn robust_hesse_gives_r_its_own_error_and_its_range_for_an_interval() {
    let text = two_nuisances(30);
    for word in ["1", "yes", ""] {
        let (dir, stdout, stderr) = run_text(
            &format!("robust-{word}"),
            &["-M", "FitDiagnostics", "--robustHesse", word],
            &text,
        );
        let f = dir.open("hepFitDiagnosticsTest.root");
        let (r, err) = (
            value(&f, "tree_fit_sb", "r"),
            value(&f, "tree_fit_sb", "rErr"),
        );
        assert!(
            within(r, 4.40014, 5e-4) && within(err, 1.30737, 5e-4),
            "{r} {err}"
        );
        assert_eq!(
            (
                value(&f, "tree_fit_sb", "rLoErr"),
                value(&f, "tree_fit_sb", "rHiErr")
            ),
            (r, 20.0 - r)
        );
        assert_eq!(
            printed(&stdout, "Best fit r:"),
            format!("{}  {}/+{}  (68% CL)", g(r, 6), g(-r, 6), g(20.0 - r, 6))
        );
        assert!(
            stderr.contains("--robustHesse: r's interval is the distance to each end of its range"),
            "{stderr}"
        );
        let limits = dir.open("hepCombineTest.FitDiagnostics.mH120.root");
        let rows = column(&limits, "limit", "limit");
        assert!(
            rows.iter()
                .zip([r, 0.0, 20.0, r])
                .all(|(got, want)| (got - want).abs() < 1e-12),
            "{rows:?}"
        );
        assert_eq!(column(&limits, "limit", "limitErr"), [0.0, 0.0, 0.0, err]);
    }
    for word in ["0", "false", "off", "no"] {
        let (dir, _, stderr) = run_text(
            &format!("robust-{word}"),
            &["-M", "FitDiagnostics", "--robustHesse", word],
            &text,
        );
        let f = dir.open("hepFitDiagnosticsTest.root");
        assert!(
            within(value(&f, "tree_fit_sb", "rErr"), 1.29979, 5e-4)
                && within(value(&f, "tree_fit_sb", "rHiErr"), 1.39704, 5e-4),
            "{word}"
        );
        assert!(!stderr.contains("robustHesse"), "{stderr}");
    }
    let (dir, stdout, _) = run_text(
        "robust-at-0",
        &["-M", "FitDiagnostics", "--robustHesse", "1"],
        &two_nuisances(6),
    );
    let f = dir.open("hepFitDiagnosticsTest.root");
    assert_eq!(
        (
            value(&f, "tree_fit_sb", "r"),
            value(&f, "tree_fit_sb", "rLoErr"),
            value(&f, "tree_fit_sb", "rHiErr")
        ),
        (0.0, 0.0, 20.0)
    );
    assert!(
        within(value(&f, "tree_fit_sb", "rErr"), 0.760372, 2e-3),
        "{}",
        value(&f, "tree_fit_sb", "rErr")
    );
    assert_eq!(printed(&stdout, "Best fit r:"), "0  -0/+20  (68% CL)");

    // Nothing but r to fit: the background-only fit floats nothing and has no Hessian (a panic here), and r's
    // error is the robust one. Combine 10.3.1 has `2 -2/+18` with rErr = 1.09567 on the card without a nuisance,
    // and `4.4 -4.4/+15.6` with rErr = 1.09566 on 30 events on 5 + 8 with both nuisances held
    for (test, flags, card, r) in [
        ("robust-alone", &[][..], NO_NUISANCE.to_string(), 2.0),
        (
            "robust-held",
            &["--freezeParameters", "lumi,bk"][..],
            text.clone(),
            4.4,
        ),
    ] {
        let args: Vec<&str> = ["-M", "FitDiagnostics", "--robustHesse", "1"]
            .iter()
            .chain(flags)
            .copied()
            .collect();
        let (dir, stdout, _) = run_text(test, &args, &card);
        let f = dir.open("hepFitDiagnosticsTest.root");
        let (got, err) = (
            value(&f, "tree_fit_sb", "r"),
            value(&f, "tree_fit_sb", "rErr"),
        );
        assert!(
            within(got, r, 1e-4) && within(err, 1.09567, 2e-3),
            "{test}: {got} {err}"
        );
        assert_eq!(
            printed(&stdout, "Best fit r:"),
            format!(
                "{}  {}/+{}  (68% CL)",
                g(got, 6),
                g(-got, 6),
                g(20.0 - got, 6)
            )
        );
        assert_eq!(value(&f, "tree_fit_b", "fit_status"), -1.0, "{test}");
    }
}

/// `--robustFit 1`: Combine looks for the ends of r's interval itself, where the likelihood has risen by half the
/// chi-square quantile that leaves 0.32 above it, 0.494473, and no longer where Minos does, at 0.5: its 68% is 0.68
/// in the one and a standard deviation, 0.6827, in the other. 30 events on 5 + 8: Combine 10.3.1 has r = 4.40014
/// -1.22111/+1.38856, and -1.2217/+1.38858 with `--setCrossingTolerance 0.000001 --stepSize 0.01`, where Minos has
/// -1.22798/+1.39704; with `--rMax 5` the upper end is the range's, -1.22126/+0.600125 around its 4.39988, as
/// without the option; MultiDimFit's singles are `-1.227/+1.384` around its 4.405, the same two ends. 12 events:
/// -0.799984/+0.893558, the distance to 0 below, where Minos has +0.899131. `--robustFit 0` is Minos. (The option
/// changed nothing here, and the interval was Minos's with it.)
#[test]
fn the_robust_fit_looks_for_another_rise() {
    let text = two_nuisances(30);
    let interval = |test: &str, flags: &[&str], text: &str| {
        let args: Vec<&str> = ["-M", "FitDiagnostics"]
            .iter()
            .chain(flags)
            .copied()
            .collect();
        let (dir, stdout, _) = run_text(test, &args, text);
        let f = dir.open("hepFitDiagnosticsTest.root");
        let (r, lo, hi) = (
            value(&f, "tree_fit_sb", "r"),
            value(&f, "tree_fit_sb", "rLoErr"),
            value(&f, "tree_fit_sb", "rHiErr"),
        );
        assert_eq!(
            printed(&stdout, "Best fit r:"),
            format!("{}  {}/+{}  (68% CL)", g(r, 6), g(-lo, 6), g(hi, 6)),
            "{flags:?}"
        );
        (lo, hi)
    };
    let (lo, hi) = interval("robust-fit", &["--robustFit", "1"], &text);
    assert!(
        within(lo, 1.2217, 3e-4) && within(hi, 1.38858, 3e-4),
        "{lo} {hi}"
    );
    let (lo, hi) = interval("robust-fit-off", &["--robustFit", "0"], &text);
    assert!(
        within(lo, 1.22798, 3e-4) && within(hi, 1.39704, 3e-4),
        "{lo} {hi}"
    );
    let (lo, hi) = interval(
        "robust-fit-top",
        &["--robustFit", "yes", "--rMax", "5"],
        &text,
    );
    assert!(
        within(lo, 1.22126, 5e-4) && within(hi, 0.600125, 5e-4),
        "{lo} {hi}"
    );
    let (lo, hi) = interval(
        "robust-fit-12",
        &["--robustFit", "true"],
        &two_nuisances(12),
    );
    assert!(
        within(lo, 0.799984, 5e-5) && within(hi, 0.893558, 3e-4),
        "{lo} {hi}"
    );
    let (_, stdout, _) = run_text(
        "robust-fit-singles",
        &["-M", "MultiDimFit", "--algo", "singles", "--robustFit", "1"],
        &text,
    );
    assert_eq!(printed(&stdout, "r :"), "+4.400   -1.222/+1.389 (68%)");
    let (_, stdout, _) = run_text(
        "robust-fit-singles-off",
        &["-M", "MultiDimFit", "--algo", "singles"],
        &text,
    );
    assert_eq!(printed(&stdout, "r :"), "+4.400   -1.228/+1.397 (68%)");
}

/// Without its analytic minimisation of the bins' MC-statistics parameters (`--X-rtd MINIMIZER_no_analytic`) Combine
/// keeps one minimiser through a fit, and with it the error level `FitterAlgoBase` asks for, half the quantile of
/// a chi-square that leaves 0.32 above it, 0.494473; with the analytic minimisation it makes its minimiser anew
/// for every step, with RooFit's 0.5. That is so on any card, with such parameters or without. Minos then looks
/// for a rise of 0.494473, and Minuit's error of r is the one of that level. Combine 10.3.1 at a tolerance of
/// 1e-5, on 30 events on 5 + 8 with two nuisances: 4.40001 -1.22142/+1.38889 with rErr 1.29256, for 4.4
/// -1.22784/+1.39718 and 1.2997 without the define; `+4.400 -1.221/+1.389` in MultiDimFit's singles; with r ending
/// at the top of `--rMax 3`, -0.416124 and rErr 0.465063 (-0.420158 and 0.469971); on 6 events, where r is 0,
/// +0.40886 and rErr 0.572765 (+0.412469 and 0.579118). The robust fit looks for 0.494473 either way, and the robust
/// Hesse has its own errors. (The define was read, and the interval and the error were those of 0.5.)
#[test]
fn without_the_analytic_minimisation_minuit_keeps_combines_error_level() {
    let define = ["--X-rtd", "MINIMIZER_no_analytic"];
    let fit = |test: &str, flags: &[&str], text: &str| {
        let args: Vec<&str> = ["-M", "FitDiagnostics"]
            .iter()
            .chain(flags)
            .copied()
            .collect();
        let (dir, stdout, _) = run_text(test, &args, text);
        let f = dir.open("hepFitDiagnosticsTest.root");
        let (r, err, lo, hi) = (
            value(&f, "tree_fit_sb", "r"),
            value(&f, "tree_fit_sb", "rErr"),
            value(&f, "tree_fit_sb", "rLoErr"),
            value(&f, "tree_fit_sb", "rHiErr"),
        );
        assert_eq!(
            printed(&stdout, "Best fit r:"),
            format!("{}  {}/+{}  (68% CL)", g(r, 6), g(-lo, 6), g(hi, 6)),
            "{flags:?}"
        );
        (err, lo, hi)
    };
    let text = two_nuisances(30);
    let (err, lo, hi) = fit("level-kept", &define, &text);
    assert!(
        within(lo, 1.22142, 2e-4) && within(hi, 1.38889, 2e-4) && within(err, 1.29256, 1e-4),
        "{err} {lo} {hi}"
    );
    let (err, lo, hi) = fit("level-made-anew", &[], &text);
    assert!(
        within(lo, 1.22784, 2e-4) && within(hi, 1.39718, 2e-4) && within(err, 1.2997, 1e-4),
        "{err} {lo} {hi}"
    );
    assert_eq!(
        fit(
            "level-define-0",
            &["--X-rtd", "MINIMIZER_no_analytic=0"],
            &text
        ),
        (err, lo, hi)
    );
    let (_, stdout, _) = run_text(
        "level-singles",
        &[
            "-M",
            "MultiDimFit",
            "--algo",
            "singles",
            "--X-rtd",
            "MINIMIZER_no_analytic",
        ],
        &text,
    );
    assert_eq!(printed(&stdout, "r :"), "+4.400   -1.222/+1.389 (68%)");
    let (err, lo, hi) = fit(
        "level-top",
        &["--X-rtd", "MINIMIZER_no_analytic", "--rMax", "3"],
        &text,
    );
    assert!(
        within(lo, 0.416124, 1e-4) && hi == 0.0 && within(err, 0.465063, 1e-4),
        "{err} {lo} {hi}"
    );
    let (err, lo, hi) = fit("level-at-0", &define, &two_nuisances(6));
    assert!(
        lo == 0.0 && within(hi, 0.40886, 2e-5) && within(err, 0.572765, 2e-5),
        "{err} {lo} {hi}"
    );
    // the robust fit's rise is the same number as a double, and the robust Hesse's errors are its own
    let (with, without) = (
        fit(
            "level-robust-fit",
            &["--X-rtd", "MINIMIZER_no_analytic", "--robustFit", "1"],
            &text,
        ),
        fit("level-robust-fit-alone", &["--robustFit", "1"], &text),
    );
    assert!(
        within(with.1, without.1, 1e-6)
            && within(with.2, without.2, 1e-6)
            && within(with.0, 1.29256, 1e-4),
        "{with:?} {without:?}"
    );
    assert_eq!(
        fit(
            "level-robust-hesse",
            &["--X-rtd", "MINIMIZER_no_analytic", "--robustHesse", "1"],
            &text
        ),
        fit("level-robust-hesse-alone", &["--robustHesse", "1"], &text)
    );
}

/// The uncertainties of the saved shapes are drawn from the fit's covariance, and Combine's is Minuit's: the inverse
/// of the Hessian times twice Minuit's error level. In the `fit_s` and `fit_b` that Combine 10.3.1 saves with
/// `--X-rtd MINIMIZER_no_analytic` the covariances are 0.989 times those without the define, on four cards (twice
/// 0.494473), and the errors of the parameters off their bounds 0.9944 to 0.9946 times. So the post-fit errors of
/// the shapes are 0.994458 times as large here, from the same draws, as far as a yield is linear in the parameters;
/// the yields are the same, and so is everything before the fit. (The draws were those of a level of 0.5.)
#[test]
fn without_the_analytic_minimisation_the_shapes_are_drawn_at_combines_error_level() {
    let shapes = |test: &str, flags: &[&str]| {
        let args: Vec<&str> = [
            "-M",
            "FitDiagnostics",
            "--saveShapes",
            "--saveWithUncertainties",
        ]
        .iter()
        .chain(flags)
        .copied()
        .collect();
        run(test, &args, "shape_plain.txt").0
    };
    let (kept_dir, anew_dir) = (
        shapes("level-shapes-kept", &["--X-rtd", "MINIMIZER_no_analytic"]),
        shapes("level-shapes-anew", &[]),
    );
    let (kept, anew) = (
        kept_dir.open("hepFitDiagnosticsTest.root"),
        anew_dir.open("hepFitDiagnosticsTest.root"),
    );
    let scale = (2.0 * 0.494473f64).sqrt();
    let mut scaled = 0;
    for (channel, bins) in [("A", 5), ("B", 3)] {
        for name in ["total", "total_signal", "total_background", "sig", "bkg"] {
            for fit in ["shapes_prefit", "shapes_fit_b", "shapes_fit_s"] {
                let path = format!("{fit}/{channel}/{name}");
                let (with, without) = (
                    kept.histogram_at(&path).unwrap(),
                    anew.histogram_at(&path).unwrap(),
                );
                assert_eq!(with.values(), without.values(), "{path}");
                for k in 1..=bins {
                    let (with, without) = (with.sumw2[k].sqrt(), without.sumw2[k].sqrt());
                    if fit == "shapes_prefit" || without == 0.0 {
                        assert_eq!(with, without, "{path} bin {k}");
                    } else {
                        assert!(
                            (with / without - scale).abs() < 1e-3,
                            "{path} bin {k}: {with} {without}"
                        );
                        scaled += 1;
                    }
                }
            }
        }
    }
    // every post-fit error but the signal's in the fit without it
    assert_eq!(scaled, (5 + 3) * (5 + 3));
}

/// The value of a runtime define is read by C's `atoi`: the digits it starts with after any white space and one
/// sign, 0 without any, the low 32 bits of a number that a `long` holds. So in Combine 10.3.1 the define is on for
/// `=1.5`, `=1x`, `=2abc`, `= 1`, `=-1`, `=+1`, `=1e0`, `=4294967297`, `=2147483648` and `=99999999999999999999`,
/// and off for `=x1`, `=0.9`, `=.5`, `=`, `=+-1`, `=- 1`, `=-0`, `=0x10` and `=4294967296`; the last one given
/// counts. (Here a value was on only as a whole number that is not 0: `=1.5` and `=1x` were off, with the interval
/// of the other mode and a line that called it Combine's, and `--X-rtd OPTIMIZE_BOUNDS=1.5` stopped the run.)
#[test]
fn a_defines_value_is_what_atoi_reads() {
    let text = two_nuisances(30);
    // on, Minos looks for the lower rise: +1.38871 for +1.397
    let upper = |test: &str, flags: &[&str]| {
        let args: Vec<&str> = ["-M", "FitDiagnostics"]
            .iter()
            .chain(flags)
            .copied()
            .collect();
        let (dir, _, _) = run_text(test, &args, &text);
        value(
            &dir.open("hepFitDiagnosticsTest.root"),
            "tree_fit_sb",
            "rHiErr",
        )
    };
    let (on, off) = (
        upper("atoi-on", &["--X-rtd", "MINIMIZER_no_analytic"]),
        upper("atoi-off", &[]),
    );
    assert!(
        within(on, 1.38871, 1e-5) && within(off, 1.397, 1e-5),
        "{on} {off}"
    );
    let values = [
        ("1.5", on),
        ("1x", on),
        ("2abc", on),
        (" 1", on),
        ("\t1", on),
        ("-1", on),
        ("+1", on),
        ("1e0", on),
        ("1=0", on),
        ("4294967297", on),
        ("2147483648", on),
        ("99999999999999999999", on),
        ("x1", off),
        ("0.9", off),
        (".5", off),
        ("", off),
        ("+-1", off),
        ("- 1", off),
        ("-0", off),
        ("0x10", off),
        ("00", off),
        ("4294967296", off),
        ("-4294967296", off),
        ("-9223372036854775809", off),
    ];
    for (i, (text, expected)) in values.iter().enumerate() {
        assert_eq!(
            upper(
                &format!("atoi-{i}"),
                &["--X-rtd", &format!("MINIMIZER_no_analytic={text}")]
            ),
            *expected,
            "={text:?}"
        );
    }
    assert_eq!(
        upper(
            "atoi-last",
            &[
                "--X-rtd",
                "MINIMIZER_no_analytic=1x",
                "--X-rtd",
                "MINIMIZER_no_analytic=x1"
            ]
        ),
        off
    );
    assert_eq!(
        upper(
            "atoi-last-on",
            &[
                "--X-rtd",
                "MINIMIZER_no_analytic=x1",
                "--X-rtd",
                "MINIMIZER_no_analytic=1x"
            ]
        ),
        on
    );
    // OPTIMIZE_BOUNDS=1.5 parses as on via atoi; ADDNLL_ROOREALSUM_KEEPZEROS=0x1 parses as 0 via atoi and is refused
    assert_eq!(
        upper("atoi-bounds", &["--X-rtd", "OPTIMIZE_BOUNDS=1.5"]),
        off
    );
    let stderr = refused(
        "atoi-keepzeros-off",
        &[
            "-M",
            "FitDiagnostics",
            "--X-rtd",
            "ADDNLL_ROOREALSUM_KEEPZEROS=0x1",
        ],
        &text,
    );
    assert!(
        stderr.contains("--X-rtd ADDNLL_ROOREALSUM_KEEPZEROS=0x1: not supported"),
        "{stderr}"
    );
}

/// A runtime define that leaves Combine as it is without the option is taken, and one that may change what Combine
/// computes stops the run. To Combine a define that is 0 is one that was not given, so one that is off without the
/// option is taken off, whatever it is: with `--X-rtd UNBOUND_GAUSSIANS=0`, `FOO=0`, `GENTLE_LEE=0`,
/// `NO_INITIAL_SNAP=0`, `SETPARAMETERS_AFTER_NLL=0`, `PLTSO_FULL_RESCAN=0` or `ADD_DISCRETE_FALLBACK=0` Combine
/// 10.3.1 has the significance and the fit it has without (2.06548, and 1.89486 -0.962604/+1.0338, on histograms
/// with bin-wise statistics). Of a define given again the last one counts: `OPTIMIZE_BOUNDS=0` and then `=1` is the
/// fit without the option (4.40014 -1.22798/+1.39704 on 30 events on 5 + 8), `=1` and then `=0` the one of `=0`
/// (4.40123 -1.22908/+1.39594), and `UNBOUND_GAUSSIANS=1` and then `=0` the one without. And two defines that are on
/// in Combine change its numbers off: with `ADDNLL_ROOREALSUM_BASICINT` at 0 or below (`=0`, `=-1`, `=0x1`) that
/// significance is 2.79783, and with `ADDNLL_ROOREALSUM_KEEPZEROS=0` it is 2.7043, where `=2`, `=1x` and, for the
/// second, `=-1` leave it at 2.06548; FitDiagnostics says "Fit failed." (Combine has 2.06548 again with
/// `MINIMIZER_no_analytic` beside either: it is its analytic minimisation of the bins' parameters that goes wrong.)
/// `MINIMIZER_MaxCalls` is no such define, but one of those that Combine's numbers follow as they follow the options
/// of its minimiser: with `=5` its fits end before they are done (2.7086, and "Fit failed."), and with `=100000`
/// they are the ones without. (Here every define outside the harmless ones stopped the run, `FOO=0` too, and at its
/// first value; and the two that are on in Combine were taken off.)
#[test]
fn a_define_is_taken_where_it_leaves_combine_as_it_is() {
    let text = two_nuisances(30);
    let significance = |test: &str, defines: &[&str]| {
        let args: Vec<&str> = ["-M", "Significance"]
            .into_iter()
            .chain(defines.iter().flat_map(|d| ["--X-rtd", *d]))
            .collect();
        number(&run_text(test, &args, &text).1, "Significance:")
    };
    let plain = significance("define-plain", &[]);
    // `EXT-40`: unknown defines (even `FOO=0` / `FOO=x`) are rejected loudly; known off-by-default
    // defines (`UNBOUND_GAUSSIANS=0`, `GENTLE_LEE=0`, `NO_INITIAL_SNAP=-0`) remain accepted when 0.
    let taken: [&[&str]; 14] = [
        &["UNBOUND_GAUSSIANS=0"],
        &["GENTLE_LEE=0"],
        &["NO_INITIAL_SNAP=-0"],
        &["OPTIMIZE_BOUNDS=0", "OPTIMIZE_BOUNDS=1"],
        &["UNBOUND_GAUSSIANS", "UNBOUND_GAUSSIANS=0"],
        &["ADDNLL_ROOREALSUM_BASICINT=2"],
        &["ADDNLL_ROOREALSUM_BASICINT=1x"],
        &["ADDNLL_ROOREALSUM_BASICINT=0", "ADDNLL_ROOREALSUM_BASICINT"],
        &["ADDNLL_ROOREALSUM_KEEPZEROS=-1"],
        &["ADDNLL_ROOREALSUM_FACTOR=0"],
        &["MINIMIZER_MaxCalls=5"],
        &["MINIMIZER_MaxCalls=9999999"],
        &[
            "FITTER_NEW_CROSSING_ALGO",
            "FITTER_NEVER_GIVE_UP",
            "FITTER_BOUND",
        ],
        &[
            "MINIMIZER_freezeDisassociatedParams",
            "MINIMIZER_multiMin_hideConstants",
            "MINIMIZER_multiMin_maskChannels=2",
        ],
    ];
    for (i, defines) in taken.iter().enumerate() {
        assert_eq!(
            significance(&format!("define-taken-{i}"), defines),
            plain,
            "{defines:?}"
        );
    }
    // Wave 4 supports semantic `OPTIMIZE_BOUNDS=0` and `UNBOUND_GAUSSIANS=1`; unknown/unsupported defines still stop
    // (including unknown `FOO=0` / `FOO=x` per `EXT-40`).
    let stops: [(&[&str], &str); 12] = [
        (&["FOO=0"], "FOO=0"),
        (&["FOO=x"], "FOO=x"),
        (&["FOO=7", "MINIMIZER_analytic", "FOO=0"], "FOO=0"),
        (&["FOO=0", "FOO=1"], "FOO=1"),
        (&["FOO=1", "MINIMIZER_analytic", "FOO=2"], "FOO=2"),
        (
            &["ADDNLL_ROOREALSUM_BASICINT=0"],
            "ADDNLL_ROOREALSUM_BASICINT=0",
        ),
        (
            &["ADDNLL_ROOREALSUM_BASICINT=-1"],
            "ADDNLL_ROOREALSUM_BASICINT=-1",
        ),
        (
            &["ADDNLL_ROOREALSUM_BASICINT=0x1"],
            "ADDNLL_ROOREALSUM_BASICINT=0x1",
        ),
        (
            &["ADDNLL_ROOREALSUM_BASICINT=0", "MINIMIZER_no_analytic"],
            "ADDNLL_ROOREALSUM_BASICINT=0",
        ),
        (
            &["ADDNLL_ROOREALSUM_KEEPZEROS=0"],
            "ADDNLL_ROOREALSUM_KEEPZEROS=0",
        ),
        (
            &["TMCSO_AdaptivePseudoAsimov=0"],
            "TMCSO_AdaptivePseudoAsimov=0",
        ),
        (
            &["TMCSO_AdaptivePseudoAsimov"],
            "TMCSO_AdaptivePseudoAsimov",
        ),
    ];
    for (i, (defines, said)) in stops.iter().enumerate() {
        let args: Vec<&str> = ["-M", "Significance"]
            .into_iter()
            .chain(defines.iter().flat_map(|d| ["--X-rtd", *d]))
            .collect();
        let stderr = refused(&format!("define-stops-{i}"), &args, &text);
        assert_eq!(stderr.trim_end(), format!("combine: --X-rtd {said}: not supported; it may change what Combine computes, and is not ignored"), "{defines:?}");
    }
    // of two refusals the one that stands first on the line is said, and a define stands where it was last given
    // (using known off-by-default define `NO_INITIAL_SNAP` alongside `--cl nan` so `=0` overrides an earlier `=1`)
    let first: [(&[&str], &str); 4] = [
        (
            &["--X-rtd", "FOO", "--cl", "nan"],
            "--X-rtd FOO: not supported",
        ),
        (&["--cl", "nan", "--X-rtd", "FOO"], "--cl nan: not a number"),
        (
            &[
                "--X-rtd",
                "NO_INITIAL_SNAP=0",
                "--cl",
                "nan",
                "--X-rtd",
                "NO_INITIAL_SNAP",
            ],
            "--cl nan: not a number",
        ),
        (
            &[
                "--X-rtd",
                "NO_INITIAL_SNAP",
                "--cl",
                "nan",
                "--X-rtd",
                "NO_INITIAL_SNAP=0",
            ],
            "--cl nan: not a number",
        ),
    ];
    for (i, (flags, said)) in first.iter().enumerate() {
        let args: Vec<&str> = ["-M", "Significance"]
            .iter()
            .chain(*flags)
            .copied()
            .collect();
        let stderr = refused(&format!("define-first-{i}"), &args, &text);
        assert!(
            stderr.starts_with(&format!("combine: {said}")),
            "{flags:?}: {stderr}"
        );
    }
}

/// A float of the command line is read straight from its text, as boost reads it. A text so near the middle between
/// two floats that a double is on that middle was read by way of the double here, which ends on the float with the
/// even last bit, whichever is nearer. `--cl 0.9999999701976776123046874` is a hair below the middle between
/// 0.99999994 and 1: Combine 10.3.1 has the limit of 0.99999994, 14.6662, and it was 1 here, and refused. `-m
/// 125.0000038146972656251` is a hair above its middle: mh is 125.00000762939453 in Combine, and was 125. `--rMax
/// 20.0000028610229492187` is 20.000001907348633 in Combine, whose one point of a scan is at 10.000000953674316; it
/// was at 10.000001907348633 here, where the text one digit further on puts it in both.
///
/// Where boost on Linux (libstdc++ 14, boost 1.83) and boost on macOS read a text differently, it is read as on
/// Linux: `1e-40` is the float nearest to it, 9.99995e-41, and `1e-46` is 0, where the Combine compared, on macOS,
/// stops at both ("the argument ('1e-40') for option '--mass' is invalid"); `0x1p3` is no number, where it reads 8.
#[test]
fn a_float_is_read_straight_from_its_text() {
    let text = two_nuisances(30);
    let (_, below, _) = run_text(
        "float-cl-below",
        &[
            "-M",
            "AsymptoticLimits",
            "--cl",
            "0.9999999701976776123046874",
        ],
        &text,
    );
    let (_, float, _) = run_text(
        "float-cl",
        &["-M", "AsymptoticLimits", "--cl", "0.99999994"],
        &text,
    );
    assert!(
        within(number(&below, "Observed Limit: r <"), 14.6662, 2e-3) && below == float,
        "{below}\n{float}"
    );
    let stderr = refused(
        "float-cl-above",
        &[
            "-M",
            "AsymptoticLimits",
            "--cl",
            "0.9999999701976776123046876",
        ],
        &text,
    );
    assert!(
        stderr.contains("--cl 1: a limit has a confidence level above 0 and below 1"),
        "{stderr}"
    );
    let (dir, _, _) = run_text(
        "float-mass",
        &["-M", "Significance", "-m", "125.0000038146972656251"],
        &text,
    );
    assert_eq!(
        column(
            &dir.open("hepCombineTest.Significance.mH125.root"),
            "limit",
            "mh"
        ),
        [125.00000762939453]
    );
    let (dir, _, _) = run_text(
        "float-mass-below",
        &["-M", "Significance", "-m", "125.0000038146972656249"],
        &text,
    );
    assert_eq!(
        column(
            &dir.open("hepCombineTest.Significance.mH125.root"),
            "limit",
            "mh"
        ),
        [125.0]
    );
    for (i, (top, point)) in [
        ("20.0000028610229492187", 10.000000953674316),
        ("20.0000028610229492188", 10.000001907348633),
    ]
    .iter()
    .enumerate()
    {
        let (dir, _, _) = run_text(
            &format!("float-rmax-{i}"),
            &[
                "-M",
                "MultiDimFit",
                "--algo",
                "grid",
                "--points",
                "1",
                "--rMax",
                top,
            ],
            &text,
        );
        assert_eq!(
            column(
                &dir.open("hepCombineTest.MultiDimFit.mH120.root"),
                "limit",
                "r"
            )[1],
            *point,
            "--rMax {top}"
        );
    }
    let (dir, _, _) = run_text(
        "float-below-normal",
        &["-M", "Significance", "-m", "1e-40"],
        &text,
    );
    assert_eq!(
        column(
            &dir.open("hepCombineTest.Significance.mH9.99995e-41.root"),
            "limit",
            "mh"
        ),
        [f64::from(1e-40f32)]
    );
    let (dir, _, _) = run_text(
        "float-below-all",
        &["-M", "Significance", "-m", "1e-46"],
        &text,
    );
    assert_eq!(
        column(
            &dir.open("hepCombineTest.Significance.mH0.root"),
            "limit",
            "mh"
        ),
        [0.0]
    );
    let stderr = refused("float-hex", &["-M", "Significance", "-m", "0x1p3"], &text);
    assert!(
        stderr.contains("the argument ('0x1p3') for option '--mass' is invalid"),
        "{stderr}"
    );
}

/// `--robustFit 1` where nothing but r is fitted: no nuisance, or every one held (the bins' MC-statistics
/// parameters are not the minimiser's). Combine's search for each end of the interval starts by minimising with r
/// held, its minimiser fails with nothing to minimise ("[ERROR] Minimization failed at r = 2"), no end is found,
/// and the interval Combine 10.3.1 then gives is the distance to each end of r's range: `2 -2/+18` on 30 events on
/// 5 + 20 without a nuisance, with rErr, 1.08939, for limitErr; `2 -2/+3` with `--rMax 5`; `1 -1/+19` on the
/// Asimov dataset of r = 1; `-2.000/+18.000` in MultiDimFit's singles; `4.4 -4.4/+15.6` on 30 events on 5 + 8
/// with both nuisances held, where Minos has -1.02967/+1.16321. With a rateParam to fit the search works, and the
/// interval is 3.99999 -1.10743/+1.21706. (The crossings were printed here in each case, -1.02447/+1.15628 for the
/// first, and nothing said.)
#[test]
fn the_robust_fit_finds_no_interval_with_nothing_but_r_to_fit() {
    let said = "--robustFit: nothing but r is fitted";
    let cases: [(&str, &[&str], String, f64, f64); 4] = [
        ("alone", &[], NO_NUISANCE.to_string(), 2.0, 20.0),
        (
            "alone-top",
            &["--rMax", "5"],
            NO_NUISANCE.to_string(),
            2.0,
            5.0,
        ),
        (
            "alone-asimov",
            &["-t", "-1", "--expectSignal", "1"],
            NO_NUISANCE.to_string(),
            1.0,
            20.0,
        ),
        (
            "held",
            &["--freezeParameters", "lumi,bk"],
            two_nuisances(30),
            4.4,
            20.0,
        ),
    ];
    for (test, flags, text, r, top) in cases {
        let args: Vec<&str> = ["-M", "FitDiagnostics", "--robustFit", "1"]
            .iter()
            .chain(flags)
            .copied()
            .collect();
        let (dir, stdout, stderr) = run_text(&format!("robust-fit-{test}"), &args, &text);
        assert!(stderr.contains(said), "{test}: {stderr}");
        let f = dir.open("hepFitDiagnosticsTest.root");
        let (got, lo, hi, err) = (
            value(&f, "tree_fit_sb", "r"),
            value(&f, "tree_fit_sb", "rLoErr"),
            value(&f, "tree_fit_sb", "rHiErr"),
            value(&f, "tree_fit_sb", "rErr"),
        );
        assert!(
            within(got, r, 1e-4) && (lo - got).abs() < 1e-12 && (hi - (top - got)).abs() < 1e-12,
            "{test}: {got} {lo} {hi}"
        );
        assert_eq!(
            printed(&stdout, "Best fit r:"),
            format!("{}  {}/+{}  (68% CL)", g(got, 6), g(-lo, 6), g(hi, 6)),
            "{test}"
        );
        if test == "alone" {
            assert!(within(err, 1.08939, 5e-4), "{err}");
        }
        let limits = dir.open("hepCombineTest.FitDiagnostics.mH120.root");
        assert_eq!(
            column(&limits, "limit", "limitErr"),
            [0.0, 0.0, 0.0, err],
            "{test}"
        );
    }
    let singles = ["-M", "MultiDimFit", "--algo", "singles"];
    let (dir, stdout, stderr) = run_text(
        "robust-fit-alone-singles",
        &[&singles[..], &["--robustFit", "1"]].concat(),
        NO_NUISANCE,
    );
    assert_eq!(printed(&stdout, "r :"), "+2.000   -2.000/+18.000 (68%)");
    assert!(stderr.contains(said), "{stderr}");
    let rows = column(
        &dir.open("hepCombineTest.MultiDimFit.mH120.root"),
        "limit",
        "r",
    );
    assert!(
        rows.iter()
            .zip([2.0, 0.0, 20.0])
            .all(|(got, want)| (got - want).abs() < 1e-4),
        "{rows:?}"
    );

    // Minos without the option, and the robust fit's own search where something else is fitted
    let (_, stdout, stderr) = run_text(
        "robust-fit-held-minos",
        &["-M", "FitDiagnostics", "--freezeParameters", "lumi,bk"],
        &two_nuisances(30),
    );
    assert_eq!(
        printed(&stdout, "Best fit r:"),
        "4.4  -1.02982/+1.1631  (68% CL)"
    );
    assert!(!stderr.contains("robustFit"), "{stderr}");
    let (dir, _, stderr) = run_text(
        "robust-fit-rate",
        &["-M", "FitDiagnostics", "--robustFit", "1"],
        SCALED,
    );
    let f = dir.open("hepFitDiagnosticsTest.root");
    let (lo, hi) = (
        value(&f, "tree_fit_sb", "rLoErr"),
        value(&f, "tree_fit_sb", "rHiErr"),
    );
    assert!(
        within(lo, 1.10743, 5e-4) && within(hi, 1.21706, 5e-4),
        "{lo} {hi}"
    );
    assert!(!stderr.contains(said), "{stderr}");

    // The bins' MC-statistics parameters alone: Combine minimises them analytically, its minimiser has nothing, and
    // the interval is the range, 1.90926 -1.90926/+18.0907. With `--X-rtd MINIMIZER_no_analytic` they are the
    // minimiser's and the search works: 1.9079 -0.77168/+0.853217 in Combine, whose fit of ten parameters stops
    // 1.4e-3 short of the best r, and in its singles `+1.908 -0.772/+0.853`
    let systematics = ["lumi ", "bnorm ", "jes ", "res "];
    let bins_only: String = vector_text("shape_auto.txt")
        .lines()
        .filter(|l| !systematics.iter().any(|s| l.starts_with(s)))
        .map(|l| format!("{l}\n"))
        .collect();
    let (_, stdout, stderr) = run_text(
        "robust-fit-bins",
        &["-M", "FitDiagnostics", "--robustFit", "1"],
        &bins_only,
    );
    assert_eq!(
        printed(&stdout, "Best fit r:"),
        "1.90927  -1.90927/+18.0907  (68% CL)"
    );
    assert!(stderr.contains(said), "{stderr}");
    let (dir, _, stderr) = run_text(
        "robust-fit-bins-minuit",
        &[
            "-M",
            "FitDiagnostics",
            "--robustFit",
            "1",
            "--X-rtd",
            "MINIMIZER_no_analytic",
        ],
        &bins_only,
    );
    let f = dir.open("hepFitDiagnosticsTest.root");
    let (r, lo, hi) = (
        value(&f, "tree_fit_sb", "r"),
        value(&f, "tree_fit_sb", "rLoErr"),
        value(&f, "tree_fit_sb", "rHiErr"),
    );
    assert!(
        (r - lo - (1.9079 - 0.77168)).abs() < 1e-3 && (r + hi - (1.9079 + 0.853217)).abs() < 1e-3,
        "{r} {lo} {hi}"
    );
    assert!(!stderr.contains(said), "{stderr}");
    let (_, stdout, _) = run_text(
        "robust-fit-bins-minuit-singles",
        &[
            &singles[..],
            &["--robustFit", "1", "--X-rtd", "MINIMIZER_no_analytic"],
        ]
        .concat(),
        &bins_only,
    );
    assert_eq!(printed(&stdout, "r :"), "+1.909   -0.773/+0.852 (68%)");
}

/// Combine's minimisers have names, and it checks them once it has read the line (`CascadeMinimizer::applyOptions`):
/// a type and an algorithm that type has, and for a fallback `Type[,Algo],strategy[:tolerance]`. Any other stops
/// Combine 10.3.1 before it fits, with these words and no result. The names were any text here, and the run went
/// on: a significance of 3.87398 for `--cminDefaultMinimizerAlgo migrad`. Which of its minimisers Combine uses
/// changes nothing here (its own number follows it: 3.66687 with `Scan`, which minimises nothing).
#[test]
fn the_names_of_combines_minimisers() {
    let text = two_nuisances(30);
    let stops: [(&[&str], &str); 10] = [
        (&["--cminDefaultMinimizerAlgo", "migrad"], "The combination of minimizer type/algo Minuit2/migrad, is not recognized. Please set these with --cminDefaultMinimizerType and --cminDefaultMinimizerAlgo"),
        (&["--cminDefaultMinimizerType", "minuit2"], "The combination of minimizer type/algo minuit2/Migrad, is not recognized."),
        (&["--cminDefaultMinimizerType", "GSLMultiMin"], "The combination of minimizer type/algo GSLMultiMin/Migrad, is not recognized."),
        (&["--cminDefaultMinimizerAlgo", ""], "The combination of minimizer type/algo Minuit2/, is not recognized."),
        (&["--cminFallbackAlgo", "Migrad"], "The fallback combination of minimizer type/algo /Migrad, is not recognized. Please check --cminFallbackAlgo again"),
        (&["--cminFallbackAlgo", ""], "The fallback combination of minimizer type/algo /, is not recognized."),
        (&["--cminFallbackAlgo", "x,1"], "The fallback combination of minimizer type/algo x/Migrad, is not recognized."),
        (&["--cminFallbackAlgo", "Minuit2,Migrad"], "The fallback command from --cminFallbackAlgo Minuit2,Migrad is malformed. It should be formatted as Type[,Algo],strategy[:tolerance]"),
        (&["--cminFallbackAlgo", "Minuit2,Migrad,0,1"], "The fallback command from --cminFallbackAlgo Minuit2,Migrad,0,1 is malformed."),
        (&["--cminFallbackAlgo", "Minuit2,Migrad,0:0.1", "--cminFallbackAlgo", "Bogus,Migrad,0"], "The fallback combination of minimizer type/algo Bogus/Migrad, is not recognized."),
    ];
    for (i, (flags, message)) in stops.iter().enumerate() {
        let args: Vec<&str> = ["-M", "Significance"]
            .iter()
            .chain(*flags)
            .copied()
            .collect();
        let stderr = refused(&format!("minimiser-{i}"), &args, &text);
        assert!(stderr.contains(message), "{flags:?}: {stderr}");
    }
    // Combine has its method first ("Unsupported method: Foo"), and a value boost cannot read before that
    let stderr = refused(
        "minimiser-method",
        &["-M", "Foo", "--cminDefaultMinimizerAlgo", "migrad"],
        &text,
    );
    assert!(
        stderr.contains("-M Foo: not supported yet") && !stderr.contains("minimizer"),
        "{stderr}"
    );
    let stderr = refused(
        "minimiser-value",
        &[
            "-M",
            "Significance",
            "--cminDefaultMinimizerAlgo",
            "migrad",
            "-t",
            "x",
        ],
        &text,
    );
    assert!(
        stderr.contains("the argument ('x') for option '--toys' is invalid")
            && !stderr.contains("minimizer"),
        "{stderr}"
    );
    // What Combine reads and this tool refuses is no stop of Combine's: Combine goes on to its minimisers' names
    // and stops there, and so does the run here, with those words (it stopped on its own refusal, first on the line).
    // Wave 2: negative `--rMin` is now supported; Wave 4: `OPTIMIZE_BOUNDS=0` is now supported.
    let own: [(&[&str], &str); 7] = [
        (
            &["--rMin", "5", "--rMax", "1"],
            "--rMax 1: not above the lower end of r's range, 5",
        ),
        (
            &["--setParameters", "lumi"],
            "--setParameters lumi: expected name=value",
        ),
        (
            &["--setParameterRanges", "lumi"],
            "--setParameterRanges lumi: expected name=lo,hi",
        ),
        (&["--cl", "nan"], "--cl nan: not a number"),
        (&["-m", "inf"], "-m inf: not a number"),
        (&["--X-rtd", "FOO"], "--X-rtd FOO: not supported"),
        (
            &["--cminDefaultMinimizerTolerance", "nan"],
            "--cminDefaultMinimizerTolerance nan: not a number",
        ),
    ];
    for (i, (flags, said)) in own.iter().enumerate() {
        let args: Vec<&str> = ["-M", "Significance"]
            .iter()
            .chain(*flags)
            .chain(&["--cminDefaultMinimizerAlgo", "migrad"])
            .copied()
            .collect();
        let stderr = refused(&format!("minimiser-before-{i}"), &args, &text);
        assert!(
            stderr.contains(
                "The combination of minimizer type/algo Minuit2/migrad, is not recognized."
            ) && !stderr.contains(said),
            "{flags:?}: {stderr}"
        );
        // (alone, the refusal stops the run)
        let args: Vec<&str> = ["-M", "Significance"]
            .iter()
            .chain(*flags)
            .copied()
            .collect();
        let stderr = refused(&format!("minimiser-without-{i}"), &args, &text);
        assert!(
            stderr.contains(said) && !stderr.contains("minimizer"),
            "{flags:?}: {stderr}"
        );
    }
    for (i, (flags, message)) in [
        (
            ["--points", "-1"],
            "The fallback combination of minimizer type/algo /Migrad",
        ),
        (["--numToysForShapes", "-1"], "The fallback combination"),
    ]
    .iter()
    .enumerate()
    {
        let method = if i == 0 {
            "MultiDimFit"
        } else {
            "FitDiagnostics"
        };
        let stderr = refused(
            &format!("minimiser-before-count-{i}"),
            &[
                "-M",
                method,
                flags[0],
                flags[1],
                "--cminFallbackAlgo",
                "Migrad",
            ],
            &text,
        );
        assert!(stderr.contains(message), "{flags:?}: {stderr}");
        let stderr = refused(
            &format!("minimiser-without-count-{i}"),
            &["-M", method, flags[0], flags[1]],
            &text,
        );
        assert!(
            stderr.contains(&format!("{} -1: out of range", flags[0])),
            "{flags:?}: {stderr}"
        );
    }
    // the method comes before a refusal too, a value boost cannot read before everything, and of two refusals the
    // first on the line is the one (Wave 2: `-m inf` replaces `--rMin -1` as the parse-time refusal)
    let stderr = refused("refusal-method", &["-M", "Foo", "-m", "inf"], &text);
    assert!(
        stderr.contains("-M Foo: not supported yet") && !stderr.contains("-m inf"),
        "{stderr}"
    );
    let stderr = refused(
        "refusal-value",
        &["-M", "Significance", "-m", "inf", "--cl", "x"],
        &text,
    );
    assert!(
        stderr.contains("the argument ('x') for option '--cl' is invalid")
            && !stderr.contains("-m inf"),
        "{stderr}"
    );
    let stderr = refused(
        "refusal-first",
        &["-M", "Significance", "--cl", "nan", "-m", "inf"],
        &text,
    );
    assert!(
        stderr.contains("--cl nan: not a number") && !stderr.contains("-m inf"),
        "{stderr}"
    );
    let runs: [&[&str]; 6] = [
        &[
            "--cminDefaultMinimizerType",
            "Minuit",
            "--cminDefaultMinimizerAlgo",
            "Combined",
        ],
        &["--cminFallbackAlgo", "Minuit2,Migrad,0:0.1"],
        &[
            "--cminFallbackAlgo",
            "Minuit2,0:1.0",
            "--cminFallbackAlgo",
            "GSLMultiMin,0",
        ],
        &["--cminFallbackAlgo", "Migrad:0.1"],
        &["--cminFallbackAlgo", "Simplex;0.1"],
        &[
            "--cminDefaultMinimizerType",
            "Minuit",
            "--cminFallbackAlgo",
            "Scan:0.5",
        ],
    ];
    for (i, flags) in runs.iter().enumerate() {
        let args: Vec<&str> = ["-M", "Significance"]
            .iter()
            .chain(*flags)
            .copied()
            .collect();
        let (_, stdout, _) = run_text(&format!("minimiser-run-{i}"), &args, &text);
        assert!(
            within(number(&stdout, "Significance:"), 3.87398, 1e-5),
            "{flags:?}: {stdout}"
        );
    }
}

/// What Combine's command line takes that is not a number of the fit: a runtime define that only chooses how Combine
/// computes, any number of times; `--algorithm` for the test of GoodnessOfFit, whose `--algo` is short for it; a
/// comma at the end of `--setParameters`; `-s -1` for a seed of the system's, which names the file and fills iSeed.
/// `--saveNormalizations` is said not to be written.
#[test]
fn options_that_change_no_number() {
    let text = two_nuisances(12);
    let plain = number(
        &run_text("options-plain", &["-M", "Significance"], &text).1,
        "Significance:",
    );
    assert!(within(plain, 0.990907, 1e-5), "{plain}");
    let defines = [
        "-M",
        "Significance",
        "--X-rtd",
        "MINIMIZER_analytic",
        "--X-rtd",
        "ADDNLL_RECURSIVE=0",
        "--X-rtd",
        "FITTER_NEW_CROSSING_ALGO",
        "--X-rtd",
        "OPTIMIZE_BOUNDS=1",
    ];
    assert_eq!(
        number(
            &run_text("options-defines", &defines, &text).1,
            "Significance:"
        ),
        plain
    );
    assert_eq!(
        number(
            &run_text(
                "options-comma",
                &["-M", "Significance", "--setParameters", "lumi=1,"],
                &text
            )
            .1,
            "Significance:"
        ),
        plain
    );
    let (_, stdout, _) = run_text(
        "options-algorithm",
        &["-M", "GoodnessOfFit", "--algorithm", "saturated"],
        &text,
    );
    assert!(
        number(&stdout, "Best fit test statistic:").abs() < 1e-6,
        "{stdout}"
    );
    let (_, _, stderr) = run_text(
        "options-normalizations",
        &["-M", "FitDiagnostics", "--saveNormalizations"],
        &text,
    );
    assert!(stderr.contains("--saveNormalizations: the norm_prefit, norm_fit_b and norm_fit_s sets are RooFit objects and are not written"), "{stderr}");

    let (dir, stdout, _) = run_text("options-seed", &["-M", "Significance", "-s", "-1"], &text);
    let files: Vec<String> = dir
        .files()
        .into_iter()
        .filter(|f| f.starts_with("hepCombine"))
        .collect();
    assert_eq!(files.len(), 1, "{files:?}");
    let seed: i32 = files[0]
        .strip_prefix("hepCombineTest.Significance.mH120.")
        .and_then(|f| f.strip_suffix(".root"))
        .unwrap_or_else(|| panic!("{files:?}"))
        .parse()
        .unwrap();
    assert_eq!(
        column(&dir.open(&files[0]), "limit", "iSeed"),
        [seed as f64]
    );
    assert!(
        stdout.contains(&format!(">>> Random number generator seed is {seed}\n")),
        "{stdout}"
    );
}

/// `-m`: Combine reads the mass as a float, names its file with `%g` of it, and hands text2workspace.py `%f` of it,
/// where `$MASS` is the number as Python writes it, without a point when it is whole. `-m 125.0` reads the histogram
/// `sig_M125` (5 events: Combine's best fit is r = 1.99999 -1.11126/+1.23939) and writes `...mH125.root`;
/// `-m 125.5` reads `sig_M125.5` (10 events: r = 1 -0.555628/+0.619684). The mass was text here: `125.0` in the
/// names of the file and of the histogram. `-m 125.09` is the float 125.08999633789062 in the tree and `mH125.09`
/// in the file's name, and the histogram Combine looks for is `sig_M125.089996`.
#[test]
fn the_mass_is_a_number() {
    let dir = std::path::PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("combine-mass");
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let mut top = Directory::new();
    let a = top.add_directory("a", Directory::new()).unwrap();
    for (name, events) in [
        ("data_obs", 30.0),
        ("bkg", 20.0),
        ("sig_M125", 5.0),
        ("sig_M125.5", 10.0),
    ] {
        let axis = Axis::Fixed {
            bins: 1,
            min: 0.0,
            max: 1.0,
        };
        a.add_histogram(
            Histogram::new(HistogramClass::TH1F, name, name, axis).with_values(&[events]),
        )
        .unwrap();
    }
    top.write_file(dir.join("shapes.root"), &Options::default())
        .unwrap();
    let text = "imax 1\njmax 1\nkmax *\n---\nshapes * * shapes.root $CHANNEL/$PROCESS\nshapes sig * shapes.root $CHANNEL/$PROCESS_M$MASS\n---\nbin a\nobservation -1\n---\nbin a a\nprocess sig bkg\nprocess 0 1\nrate -1 -1\n---\nlumi lnN 1.02 1.1\n";
    std::fs::write(dir.join("card.txt"), text).unwrap();
    let run = |mass: &str| {
        let out = Command::new(env!("CARGO_BIN_EXE_hep-combine"))
            .args(["combine", "-M", "FitDiagnostics", "-m", mass, "card.txt"])
            .current_dir(&dir)
            .output()
            .unwrap();
        (
            out.status.success(),
            String::from_utf8(out.stdout).unwrap(),
            String::from_utf8(out.stderr).unwrap(),
        )
    };
    let open = |file: &str| RootFile::open(LocalFile::open(dir.join(file)).unwrap()).unwrap();
    let cases = [
        ("125.0", "mH125", 2.0, 1.11126, 1.23939),
        ("125", "mH125", 2.0, 1.11126, 1.23939),
        ("125.5", "mH125.5", 1.0, 0.555628, 0.619684),
    ];
    for (mass, name, r, lo, hi) in cases {
        let (ok, _, stderr) = run(mass);
        assert!(ok, "-m {mass}: {stderr}");
        let f = open("hepFitDiagnosticsTest.root");
        for (branch, combine) in [("r", r), ("rLoErr", lo), ("rHiErr", hi)] {
            assert!(
                within(value(&f, "tree_fit_sb", branch), combine, 5e-4),
                "-m {mass}: {branch} {}",
                value(&f, "tree_fit_sb", branch)
            );
        }
        let limits = open(&format!("hepCombineTest.FitDiagnostics.{name}.root"));
        assert_eq!(
            column(&limits, "limit", "mh"),
            [mass.parse::<f64>().unwrap(); 4],
            "-m {mass}"
        );
    }
    let (ok, _, stderr) = run("125.09");
    assert!(
        !ok && stderr.contains("no histogram for process sig in channel a"),
        "{stderr}"
    );
    let (scratch, _, _) = run_text(
        "mass-float",
        &["-M", "Significance", "-m", "125.09"],
        &two_nuisances(12),
    );
    assert_eq!(
        column(
            &scratch.open("hepCombineTest.Significance.mH125.09.root"),
            "limit",
            "mh"
        ),
        [125.08999633789062]
    );
}

/// `hep-combine combine <args> card.txt` where it stops: what it says, having written nothing.
fn refused(test: &str, args: &[&str], text: &str) -> String {
    let dir = Scratch::new(test);
    std::fs::write(dir.0.join("card.txt"), text).unwrap();
    let out = Command::new(env!("CARGO_BIN_EXE_hep-combine"))
        .arg("combine")
        .args(args)
        .arg("card.txt")
        .current_dir(&dir.0)
        .output()
        .unwrap();
    let stderr = String::from_utf8(out.stderr).unwrap();
    assert_eq!(out.status.code(), Some(1), "{args:?}: {stderr}");
    assert!(stderr.starts_with("combine: "), "{args:?}: {stderr}");
    assert_eq!(dir.files(), ["card.txt"], "{args:?}");
    stderr
}

/// `-h` prints what is taken here and stops with a status of 0 and nothing written, where Combine prints its
/// options: before it looks at its method (`-M Foo -h`), at the names of its minimisers or at a datacard, and so
/// before a value that is refused here. What boost cannot read comes first in both (`--cl x -h`, `-h -t x`,
/// `--help=1`, `-h -h`, and `-n -h`, where the name is missing), and after `-n` the word `--help` is the name.
/// (`-h` was an option that is not supported. Combine 10.3.1 prints its help as well beside an option it does not
/// have and beside a value of a method's own option that boost cannot read; those stop the run here.)
#[test]
fn help_prints_what_is_taken() {
    let dir = Scratch::new("help");
    let run = |args: &[&str]| {
        let out = Command::new(env!("CARGO_BIN_EXE_hep-combine"))
            .arg("combine")
            .args(args)
            .current_dir(&dir.0)
            .output()
            .unwrap();
        (
            out.status.code(),
            String::from_utf8(out.stdout).unwrap(),
            String::from_utf8(out.stderr).unwrap(),
        )
    };
    let (code, usage, stderr) = run(&["-h"]);
    assert_eq!((code, stderr.as_str()), (Some(0), ""), "{usage}");
    assert!(
        usage.starts_with("usage: combine -M <method> <datacard> [options]")
            && usage.contains("-M GoodnessOfFit"),
        "{usage}"
    );
    for args in [&["--help"][..], &["-M", "Foo", "-h"][..]] {
        assert_eq!(
            run(args),
            (Some(0), usage.clone(), String::new()),
            "{args:?}"
        );
    }
    // Method-filtered `-h` / `--help` (EXT-18): stops before checking minimizers / bad method args / datacard
    // and dynamically prints the requested method's options from the option table.
    let method_helps: [(&[&str], &str, &str); 4] = [
        (
            &["-M", "MultiDimFit", "--help"],
            "MultiDimFit options:",
            "--floatOtherPOIs",
        ),
        (
            &[
                "-M",
                "Significance",
                "-h",
                "--cminDefaultMinimizerAlgo",
                "migrad",
            ],
            "Significance options:",
            "--uncapped",
        ),
        (
            &["-M", "Significance", "--rMin", "-1", "-h"],
            "Significance options:",
            "--signalForSignificance",
        ),
        (
            &["-h", "-M", "AsymptoticLimits", "--run", "bogus", "card.txt"],
            "AsymptoticLimits options:",
            "--noFitAsimov",
        ),
    ];
    for (args, section, flag) in method_helps {
        let (c, out, err) = run(args);
        assert_eq!((c, err.as_str()), (Some(0), ""), "{args:?}: {out}");
        assert!(
            out.contains(section) && out.contains(flag) && out.contains("Common options"),
            "{args:?}:\n{out}"
        );
    }
    let stops: [(&[&str], &str); 6] = [
        (
            &["--cl", "x", "-h"],
            "the argument ('x') for option '--cl' is invalid",
        ),
        (
            &["-h", "-t", "x"],
            "the argument ('x') for option '--toys' is invalid",
        ),
        (&["--help=1"], "option '--help' does not take any arguments"),
        (
            &["-h", "-h"],
            "option '--help' cannot be specified more than once",
        ),
        (
            &["-n", "-h"],
            "the required argument for option '--name' is missing",
        ),
        (&["-n", "--help"], "no datacard"),
    ];
    for (args, said) in stops {
        let (code, stdout, stderr) = run(args);
        assert!(
            code == Some(1)
                && stderr.starts_with(&format!("combine: {said}"))
                && !stdout.contains("usage:"),
            "{args:?}: {stdout}{stderr}"
        );
    }
    assert!(dir.files().is_empty(), "{:?}", dir.files());
}

/// Combine's own stops come in its order, and what it reads and this tool refuses after them. Once it has its
/// method Combine misses a datacard, then checks the names of its minimisers, then lets the method read its own
/// options, which stops on a `--run` AsymptoticLimits does not have and on an `--algo` MultiDimFit or GoodnessOfFit
/// does not have ("Error when configuring the algorithm", exit 210; GoodnessOfFit has no algorithm of its own).
/// Combine 10.3.1 stops there on `-M AsymptoticLimits --run bogus --rMin -1`, `-M MultiDimFit --algo bogus --cl nan`,
/// `-M GoodnessOfFit --algo bogus --rMin -1`, `-M MultiDimFit --algo bogus --points -1` and
/// `-M AsymptoticLimits --run bogus --X-rtd OPTIMIZE_BOUNDS=0`, and on `-M MultiDimFit --algo ""`, which is not the
/// `none` it has without the option; under the name of a minimiser with a bad `--run` or
/// `--algo` beside it; on "Unsupported method: Foo" for `-M Foo` without a datacard, and on "Missing datacard
/// file" for a name of a minimiser without one. (The refused value stopped these runs here, and a line without a
/// datacard was "no datacard" before the method was looked at.)
#[test]
fn combines_stops_come_in_its_order() {
    let text = two_nuisances(30);
    // Wave 2: negative `--rMin` and `MultiDimFit --algo cross` are now supported, so `-m inf` / `--cl nan`
    // act as the parse-time refusal probes for Combine stop-ordering below.
    let lines: [(&[&str], &str); 10] = [
        (
            &["-M", "AsymptoticLimits", "--run", "bogus", "-m", "inf"],
            "--run bogus: expected both, observed, expected or blind",
        ),
        (
            &[
                "-M",
                "AsymptoticLimits",
                "--run",
                "bogus",
                "--X-rtd",
                "OPTIMIZE_BOUNDS=0",
            ],
            "--run bogus:",
        ),
        (
            &["-M", "MultiDimFit", "--algo", "bogus", "--cl", "nan"],
            "MultiDimFit --algo bogus: no algorithm of Combine's",
        ),
        (
            &["-M", "MultiDimFit", "--algo", "bogus", "--points", "-1"],
            "MultiDimFit --algo bogus:",
        ),
        (
            &["-M", "MultiDimFit", "--algo", ""],
            "MultiDimFit --algo : no algorithm of Combine's",
        ),
        (
            &["-M", "GoodnessOfFit", "--algo", "bogus", "-m", "inf"],
            "GoodnessOfFit --algo \"bogus\": Combine has saturated, KS and AD",
        ),
        (
            &["-M", "GoodnessOfFit", "-m", "inf"],
            "GoodnessOfFit --algo \"\": Combine has saturated, KS and AD",
        ),
        // the names of the minimisers before the method's options
        (
            &[
                "-M",
                "AsymptoticLimits",
                "--run",
                "bogus",
                "--cminDefaultMinimizerAlgo",
                "migrad",
            ],
            "The combination of minimizer type/algo Minuit2/migrad, is not recognized.",
        ),
        (
            &[
                "-M",
                "MultiDimFit",
                "--algo",
                "bogus",
                "--cminFallbackAlgo",
                "Migrad",
            ],
            "The fallback combination of minimizer type/algo /Migrad, is not recognized.",
        ),
        // an algorithm Combine has and this tool does not is no stop of Combine's: the refused value comes first
        (
            &["-M", "MultiDimFit", "--algo", "grid3x3", "--cl", "nan"],
            "--cl nan: not a number",
        ),
    ];
    for (i, (flags, said)) in lines.iter().enumerate() {
        let stderr = refused(&format!("order-{i}"), flags, &text);
        assert!(
            stderr.starts_with(&format!("combine: {said}")),
            "{flags:?}: {stderr}"
        );
    }
    // alone, the algorithms Combine has and this tool does not are refused where the method runs
    // (Wave 4 supports GoodnessOfFit `--algo KS` and `--algo AD`, tested in `tests/wave4_cli.rs`)
    assert!(refused("order-grid3x3", &["-M", "MultiDimFit", "--algo", "grid3x3"], &text).contains("MultiDimFit --algo grid3x3: not supported yet (none, singles, grid, cross, contour2d, random, fixed, fromfile, impact, mus)"));
    // without a datacard: the method first, then the datacard, then the minimisers
    let no_card = |args: &[&str]| -> String {
        let out = Command::new(env!("CARGO_BIN_EXE_hep-combine"))
            .arg("combine")
            .args(args)
            .output()
            .unwrap();
        assert_eq!(out.status.code(), Some(1), "{args:?}");
        String::from_utf8(out.stderr).unwrap()
    };
    assert!(no_card(&["-M", "Foo"]).starts_with("combine: -M Foo: not supported yet"));
    assert!(no_card(&["-M", "Significance"]).starts_with("combine: no datacard"));
    assert!(
        no_card(&["-M", "Significance", "--cminDefaultMinimizerAlgo", "migrad"])
            .starts_with("combine: no datacard")
    );
    assert!(no_card(&["-M", "Significance", "-m", "inf"]).starts_with("combine: no datacard"));
    assert!(no_card(&["--cl", "x"])
        .starts_with("combine: the argument ('x') for option '--cl' is invalid"));
}

/// `--setParameterRanges` gives a parameter a range and leaves its value where it is, as RooFit's `setRange` does.
/// Outside the range, the value is still the one a dataset is generated at, the one a frozen parameter is held at
/// and the one the pre-fit tree and `nll_min` are counted from. 30 events on 5 + 8 with the background's nuisance
/// `bk` in 0.5 to 1, where it starts at 0. Combine 10.3.1: the Asimov dataset of r = 1 is the one of bk = 0, and its
/// significance in that range is 1.09981; held, bk is held at 0, and the significance is 5.58788, as without the
/// range; fitted, it is fitted in the range: 4.68406. FitDiagnostics, which takes the range away again for its fits,
/// has the trees it has without the flag: bk = 0 before the fit, nll_min -10.1488 and -17.6527. (The value moved to
/// the nearer end of the range here: 1.35066, 5.10267, and -7.45975 and -14.9636, counted from bk = 0.5.)
#[test]
fn a_range_moves_no_value() {
    let text = two_nuisances(30);
    let range = ["--setParameterRanges", "bk=0.5,1"];
    let significance = |test: &str, flags: &[&str]| {
        let args: Vec<&str> = ["-M", "Significance"]
            .iter()
            .chain(flags)
            .chain(&range)
            .copied()
            .collect();
        number(&run_text(test, &args, &text).1, "Significance:")
    };
    let asimov = significance("range-asimov", &["-t", "-1", "--expectSignal", "1"]);
    assert!(within(asimov, 1.09981, 1e-4), "{asimov}");
    let held = significance("range-held", &["--freezeParameters", "bk"]);
    assert!(within(held, 5.58788, 1e-5), "{held}");
    let fitted = significance("range-fitted", &[]);
    assert!(within(fitted, 4.68406, 1e-5), "{fitted}");

    let trees = |test: &str, flags: &[&str]| {
        let args: Vec<&str> = ["-M", "FitDiagnostics"]
            .iter()
            .chain(flags)
            .copied()
            .collect();
        let (dir, _, _) = run_text(test, &args, &text);
        let f = dir.open("hepFitDiagnosticsTest.root");
        [
            ("tree_prefit", "bk"),
            ("tree_fit_b", "nll_min"),
            ("tree_fit_b", "bk"),
            ("tree_fit_sb", "nll_min"),
            ("tree_fit_sb", "nll_nll0"),
            ("tree_fit_sb", "r"),
        ]
        .map(|(tree, branch)| value(&f, tree, branch))
    };
    let (ranged, plain) = (
        trees("range-trees", &range),
        trees("range-trees-plain", &[]),
    );
    assert_eq!(ranged, plain);
    assert_eq!(ranged[0], 0.0);
    for (got, combine) in ranged[1..]
        .iter()
        .zip([-10.1488, 2.90185, -17.6527, -7.50385, 4.40014])
    {
        assert!(within(*got, combine, 2e-4), "{ranged:?}");
    }
}

/// Two channels with a rateParam `SF` on their backgrounds, which starts at 1: 30 events on 5 + 8, and 25 on 20.
const SCALED: &str = "imax 2\njmax 1\nkmax *\n---\nshapes * * FAKE\n---\nbin A B\nobservation 30 25\n---\nbin A A B\nprocess sig bkg bkg\nprocess 0 1 1\nrate 5 8 20\n---\nSF rateParam * bkg 1\n";

/// A parameter without a Gaussian constraint that a range of the command line leaves out is not fitted by Combine's
/// first fit. Minuit starts each parameter from its error estimate; for a parameter that has none RooFit makes a
/// step up from where the value is in its range, which comes out negative for a value outside the range, and Minuit
/// takes a parameter with such a step for a constant, at the middle of the range. With `SF` in 1.5 to 3 Combine
/// 10.3.1 has a significance of 2.36383 (SF at 2.25 in the first fit, fitted in the second), a best r of 2.4 in
/// MultiDimFit and a saturated statistic of 10.6107. Refused here, with the way out, a value in the range, with
/// which Combine's fits are fits: 3.91337, r = 3.6 -1.02995/+1.16361, and 0.883923. (SF was moved to 1.5 here and
/// fitted, which gave 3.91337 for a command line Combine has 2.36383 for.) A gmN parameter, 4 events and a start
/// at 5, is the same: 2.69681 once it has a value in 6 to 12. A nuisance with a constraint has an error estimate
/// and is fitted from wherever it is: `alpha param 1.0 0.2` in 1.2 to 2 gives 4.63735, and in FitDiagnostics
/// r = 4.08042 -1.13932/+1.34085, with alpha = 1 in the pre-fit tree and nll_min -6.40021 and -17.1527.
#[test]
fn a_floating_parameter_outside_its_range_is_refused_without_a_constraint() {
    let range = ["--setParameterRanges", "SF=1.5,3"];
    let methods: [&[&str]; 5] = [
        &["-M", "Significance"],
        &["-M", "AsymptoticLimits"],
        &["-M", "FitDiagnostics"],
        &["-M", "MultiDimFit", "--algo", "singles"],
        &["-M", "GoodnessOfFit", "--algo", "saturated"],
    ];
    for (i, method) in methods.iter().enumerate() {
        let args: Vec<&str> = method.iter().chain(&range).copied().collect();
        let stderr = refused(&format!("stranded-{i}"), &args, SCALED);
        let said = stderr.contains("SF starts at 1, outside the range given for it (1.5 to 3)")
            && stderr.contains("holds it at the middle of the range, 2.25")
            && stderr.contains("--setParameters SF=<value>");
        assert!(said, "{method:?}: {stderr}");
    }
    let with = |test: &str, method: &[&str], set: &'static str| {
        let args: Vec<&str> = method
            .iter()
            .chain(&range)
            .chain(&["--setParameters", set])
            .copied()
            .collect();
        run_text(test, &args, SCALED)
    };
    let z = number(
        &with("stranded-set-z", methods[0], "SF=1.5").1,
        "Significance:",
    );
    assert!(within(z, 3.91337, 1e-5), "{z}");
    let saturated = number(
        &with("stranded-set-gof", methods[4], "SF=2").1,
        "Best fit test statistic:",
    );
    assert!(within(saturated, 0.883923, 1e-4), "{saturated}");
    let (dir, _, _) = with("stranded-set-fd", methods[2], "SF=2");
    let f = dir.open("hepFitDiagnosticsTest.root");
    for (tree, branch, combine) in [
        ("tree_fit_b", "nll_min", -0.0089822),
        ("tree_fit_sb", "nll_min", -7.66621),
        ("tree_fit_sb", "r", 3.6),
        ("tree_fit_sb", "rLoErr", 1.02995),
        ("tree_fit_sb", "rHiErr", 1.16361),
    ] {
        assert!(
            within(value(&f, tree, branch), combine, 1e-3),
            "{tree}/{branch}: {}",
            value(&f, tree, branch)
        );
    }

    let counted = one_bin(30, 8, "1.1 1.1", "cr gmN 4 - 2\n");
    let stderr = refused(
        "stranded-gmn",
        &["-M", "Significance", "--setParameterRanges", "cr=6,12"],
        &counted,
    );
    assert!(
        stderr.contains("cr starts at 5, outside the range given for it (6 to 12)"),
        "{stderr}"
    );
    let (_, stdout, _) = run_text(
        "stranded-gmn-set",
        &[
            "-M",
            "Significance",
            "--setParameterRanges",
            "cr=6,12",
            "--setParameters",
            "cr=8",
        ],
        &counted,
    );
    assert!(
        within(number(&stdout, "Significance:"), 2.69681, 1e-5),
        "{stdout}"
    );

    let constrained = one_bin(
        30,
        8,
        "1.1 1.1",
        "alpha param 1.0 0.2\nscale rateParam a bkg (@0) alpha\n",
    );
    let (_, stdout, _) = run_text(
        "outside-param-z",
        &["-M", "Significance", "--setParameterRanges", "alpha=1.2,2"],
        &constrained,
    );
    assert!(
        within(number(&stdout, "Significance:"), 4.63735, 1e-5),
        "{stdout}"
    );
    let (dir, _, _) = run_text(
        "outside-param-fd",
        &[
            "-M",
            "FitDiagnostics",
            "--setParameterRanges",
            "alpha=1.2,2",
        ],
        &constrained,
    );
    let f = dir.open("hepFitDiagnosticsTest.root");
    assert_eq!(value(&f, "tree_prefit", "alpha"), 1.0);
    let combine = [
        ("tree_fit_b", "nll_min", -6.40021),
        ("tree_fit_sb", "nll_min", -17.1527),
        ("tree_fit_sb", "alpha", 1.2),
        ("tree_fit_sb", "r", 4.08042),
        ("tree_fit_sb", "rLoErr", 1.13932),
        ("tree_fit_sb", "rHiErr", 1.34085),
    ];
    for (tree, branch, combine) in combine {
        assert!(
            within(value(&f, tree, branch), combine, 1e-3),
            "{tree}/{branch}: {}",
            value(&f, tree, branch)
        );
    }
}

/// Where r is when it is fitted. Combine starts r at 1, and in the middle of its range once `--rMin` or `--rMax` is
/// given (10 with `--rMax 20`); a range of `--setParameterRanges`, set after that, leaves r where it is. MultiDimFit
/// and the goodness of fit fit from there, and an r outside its range is held at the middle of the range by their
/// first fit, as any parameter without an error estimate is. With 30 events on 5 + 8, whose best r is 4.4, Combine
/// 10.3.1 has r = 4 for `--rMax 20 --setParameterRanges r=0,8` and a saturated statistic of 6.37812 for `r=0,3`,
/// which is 1.32139 with r fitted. Refused here, with the way out: with `--setParameters r=1` Combine has
/// r = 4.39944 and the interval 3.1721 to 5.797. A dataset's signal strength puts r in its range too (`-t -1
/// --expectSignal 1`: r = 1, 0.167753 to 1.93033), and the methods that set r before they fit are not concerned:
/// the significance is 3.87398 with the range and without. A scan from 2 to 6 with r started at 3 on 12 events has
/// deltaNLL 0.73151, 2.60189, 4.82609 and 7.26371 above r = 2; without the start Combine's "best fit" is r = 4, and
/// its first points are below it. `--rMin` above the top of r's range when Combine sets it is that top for RooFit,
/// and `--rMin 30 --rMax 40` the range 20 to 40; `--rMin 20 --rMax 30` is the range asked for, where Combine's five
/// points are 1.99313, 5.97668, 9.94309, 13.8807 and 17.7816 above r = 20; and `--rMin 20` alone is a range of one
/// value, in which Combine's every point is r = 20. (All of these ran here, from a start or on a range Combine does
/// not have, and `--rMin 25` panicked.)
#[test]
fn r_is_fitted_from_where_combine_has_it() {
    let text = two_nuisances(30);
    let stops: [(&[&str], &str); 8] = [
        (&["-M", "MultiDimFit", "--rMax", "20", "--setParameterRanges", "r=0,8"], "r starts at 10 (the middle of the range --rMin and --rMax give), outside the range of --setParameterRanges (0 to 8)"),
        (&["-M", "MultiDimFit", "--algo", "singles", "--setParameterRanges", "r=0,0.5"], "r starts at 1, outside the range of --setParameterRanges (0 to 0.5): Combine leaves it there, and its first fit then holds r at the middle of that range, 0.25"),
        (&["-M", "MultiDimFit", "--algo", "grid", "--points", "4", "--setParameterRanges", "r=2,6"], "r starts at 1, outside the range of --setParameterRanges (2 to 6)"),
        (&["-M", "GoodnessOfFit", "--algo", "saturated", "--rMax", "20", "--setParameterRanges", "r=0,3"], "r starts at 10 (the middle of the range --rMin and --rMax give), outside the range of --setParameterRanges (0 to 3)"),
        (&["-M", "MultiDimFit", "--algo", "grid", "--points", "4", "--rMin", "25"], "--rMin 25: above the top of r's range when Combine sets it, 20"),
        (&["-M", "MultiDimFit", "--algo", "grid", "--points", "4", "--rMin", "30", "--rMax", "40"], "--rMin 30: above the top of r's range when Combine sets it, 20 (--rMax comes after)"),
        (&["-M", "MultiDimFit", "--algo", "grid", "--points", "4", "--rMin", "20"], "r's range holds one value, 20"),
        (&["-M", "AsymptoticLimits", "--setParameterRanges", "r=0,0"], "r's range holds one value, 0"),
    ];
    for (i, (args, message)) in stops.iter().enumerate() {
        let stderr = refused(&format!("r-start-{i}"), args, &text);
        assert!(
            stderr.contains(message) && (i > 5 || stderr.contains("--setParameters r=<value>")),
            "{args:?}: {stderr}"
        );
    }
    let (dir, _, _) = run_text(
        "r-start-top",
        &[
            "-M",
            "MultiDimFit",
            "--algo",
            "grid",
            "--points",
            "5",
            "--rMin",
            "20",
            "--rMax",
            "30",
        ],
        &text,
    );
    let f = dir.open("hepCombineTest.MultiDimFit.mH120.root");
    assert_eq!(
        column(&f, "limit", "r"),
        [20.0, 21.0, 23.0, 25.0, 27.0, 29.0]
    );
    let nll = column(&f, "limit", "deltaNLL");
    assert!(
        nll[0] == 0.0
            && nll[1..]
                .iter()
                .zip([1.99313, 5.97668, 9.94309, 13.8807, 17.7816])
                .all(|(got, c)| (got - c).abs() < 1e-4),
        "{nll:?}"
    );

    let singles = |test: &str, flags: &[&str], combine: [f64; 3], tolerance: f64| {
        let args: Vec<&str> = ["-M", "MultiDimFit", "--algo", "singles"]
            .iter()
            .chain(flags)
            .copied()
            .collect();
        let (dir, _, _) = run_text(test, &args, &text);
        let r = column(
            &dir.open("hepCombineTest.MultiDimFit.mH120.root"),
            "limit",
            "r",
        );
        assert!(
            r.len() == 3
                && r.iter()
                    .zip(combine)
                    .all(|(got, c)| (got - c).abs() < tolerance),
            "{flags:?}: {r:?}"
        );
    };
    singles(
        "r-start-set",
        &[
            "--rMax",
            "20",
            "--setParameterRanges",
            "r=0,8",
            "--setParameters",
            "r=1",
        ],
        [4.39944, 3.1721, 5.797],
        2e-3,
    );
    singles(
        "r-start-asimov",
        &[
            "-t",
            "-1",
            "--expectSignal",
            "1",
            "--rMax",
            "20",
            "--setParameterRanges",
            "r=0,8",
        ],
        [1.0, 0.167753, 1.93033],
        2e-4,
    );
    let fitted = [
        "-M",
        "GoodnessOfFit",
        "--algo",
        "saturated",
        "--rMax",
        "20",
        "--setParameterRanges",
        "r=0,3",
        "--setParameters",
        "r=1",
    ];
    let (_, stdout, _) = run_text("r-start-gof", &fitted, &text);
    assert!(
        within(number(&stdout, "Best fit test statistic:"), 1.32139, 1e-4),
        "{stdout}"
    );
    for (test, flags) in [
        (
            "r-start-z",
            &["--rMax", "20", "--setParameterRanges", "r=0,8"][..],
        ),
        ("r-start-z-plain", &[]),
    ] {
        let args: Vec<&str> = ["-M", "Significance"]
            .iter()
            .chain(flags)
            .copied()
            .collect();
        assert!(
            within(
                number(&run_text(test, &args, &text).1, "Significance:"),
                3.87398,
                1e-5
            ),
            "{flags:?}"
        );
    }

    let scan = [
        "-M",
        "MultiDimFit",
        "--algo",
        "grid",
        "--points",
        "4",
        "--setParameterRanges",
        "r=2,6",
        "--setParameters",
        "r=3",
    ];
    let (dir, _, _) = run_text("r-start-grid", &scan, &two_nuisances(12));
    let f = dir.open("hepCombineTest.MultiDimFit.mH120.root");
    assert_eq!(column(&f, "limit", "r"), [2.0, 2.5, 3.5, 4.5, 5.5]);
    let nll = column(&f, "limit", "deltaNLL");
    assert!(
        nll[0] == 0.0
            && nll[1..]
                .iter()
                .zip([0.73151, 2.60189, 4.82609, 7.26371])
                .all(|(got, c)| (got - c).abs() < 1e-4),
        "{nll:?}"
    );
}

/// The range of r in which AsymptoticLimits fits the data is the one its search for the expected limits has left.
/// Combine looks for those first, takes the top of r's range to 1.1 times any r it tries at or beyond it, and the
/// range stays. With 30 events on 5 + 8 (best r 4.4) and `--rMax 3` the search goes to 5.54 and the top to 6.09,
/// which holds the best fit: Combine 10.3.1 has 6.8030, where the default range gives 6.8040, and 7.4214 with
/// `--run observed`, which looks for no expected limit and measures from r = 3. With 60 events (best r 10.4) and
/// `--rMax 6` the top goes to 9.47 and the limit is 14.1744 (14.0024 in the default range, and 17.8096 with
/// `--run observed`); with `--rMax 1`, 14.1483; with 100 events and `--rMax 2`, 27.2233. `--noFitAsimov` has the
/// expected limits of the nuisances as they are, and the search for those stays below `--rMax 5`: 47.3382. (The
/// data were fitted in the range of the command line here whatever ran first: 7.4162 and 17.8285 for the first two.)
#[test]
fn the_observed_limit_is_measured_in_the_range_the_expected_search_leaves() {
    let limit = |test: &str, observation: u32, flags: &[&str]| {
        let args: Vec<&str> = ["-M", "AsymptoticLimits"]
            .iter()
            .chain(flags)
            .copied()
            .collect();
        let (_, stdout, stderr) = run_text(test, &args, &two_nuisances(observation));
        (number(&stdout, "Observed Limit: r <"), stderr)
    };
    let (r, stderr) = limit("search-30", 30, &["--rMax", "3"]);
    assert!(within(r, 6.8030, 5e-3) && stderr.is_empty(), "{r} {stderr}");
    let (r, stderr) = limit(
        "search-30-observed",
        30,
        &["--rMax", "3", "--run", "observed"],
    );
    assert!(
        within(r, 7.4214, 5e-3)
            && stderr.contains("the best fit of r is at the top of its range, 3:"),
        "{r} {stderr}"
    );

    let (r, stderr) = limit("search-60", 60, &["--rMax", "6"]);
    assert!(within(r, 14.1744, 5e-3), "{r}");
    assert!(
        stderr.contains("the best fit of r is at the top of its range, 9.")
            && stderr
                .contains(", where Combine's search for the expected limits has taken it from 6:"),
        "{stderr}"
    );
    let (r, stderr) = limit(
        "search-60-observed",
        60,
        &["--rMax", "6", "--run", "observed"],
    );
    assert!(
        within(r, 17.8096, 5e-3)
            && stderr.contains("the best fit of r is at the top of its range, 6:"),
        "{r} {stderr}"
    );
    let (r, _) = limit("search-60-narrow", 60, &["--rMax", "1"]);
    assert!(within(r, 14.1483, 5e-3), "{r}");
    let (r, _) = limit("search-100", 100, &["--rMax", "2"]);
    assert!(within(r, 27.2233, 5e-3), "{r}");
    let (r, stderr) = limit("search-100-prefit", 100, &["--rMax", "5", "--noFitAsimov"]);
    assert!(
        within(r, 47.3382, 5e-3)
            && stderr.contains("the best fit of r is at the top of its range, 5:"),
        "{r} {stderr}"
    );

    // with no accuracy and no tolerance to end its searches Combine's limits are the crossings to its last digit,
    // 6.8080 and a median of 2.4732, and the search here ends where a step no longer moves r (it did not end)
    let exact = [
        "-M",
        "AsymptoticLimits",
        "--rMax",
        "3",
        "--rAbsAcc",
        "0",
        "--rRelAcc",
        "0",
        "--cminDefaultMinimizerTolerance",
        "0",
    ];
    let (_, stdout, stderr) = run_text("search-exact", &exact, &two_nuisances(30));
    assert!(
        within(number(&stdout, "Observed Limit: r <"), 6.8080, 2e-5)
            && within(number(&stdout, "Expected 50.0%: r <"), 2.4732, 2e-5)
            && stderr.is_empty(),
        "{stdout} {stderr}"
    );

    // From a top far below the limits the steps are a twentieth of it, 4000 of them come to r = 0.2, and there the
    // relative accuracy is met by the distance alone: Combine's "median" is 0.2, its 2.5% limit is found against
    // that, its 16% one has nowhere to go, no expected limit is printed and the range stays where the steps left
    // it, at 0.21: an observed limit of 11.5069. With `--rMax 0.01` the steps stop at 2 (a median of 2.0000 in
    // Combine, for 2.4732), the other searches go on from there, and the limit is 6.8029. And `--rRelAcc 0.0001`
    // takes the steps of `--rMax 0.001` all the way: 6.8081. (The two searches below the median were left out here,
    // and the others went on to a top of 0.61: 10.7872. Combine keeps `--rMax` as a float, 0.0010000000475, and the
    // steps are compared with the top: with the double, the top was 0.218.)
    let (r, stderr) = limit("search-30-far", 30, &["--rMax", "0.001"]);
    assert!(within(r, 11.5069, 2e-3) && stderr.contains("the best fit of r is at the top of its range, 0.209275, where Combine's search for the expected limits has taken it from 0.001:"), "{r} {stderr}");
    let (r, stderr) = limit("search-30-far-2", 30, &["--rMax", "0.01"]);
    assert!(within(r, 6.8029, 5e-3) && stderr.is_empty(), "{r} {stderr}");
    let (r, stderr) = limit(
        "search-30-far-accurate",
        30,
        &["--rMax", "0.001", "--rRelAcc", "0.0001"],
    );
    assert!(within(r, 6.8081, 5e-3) && stderr.is_empty(), "{r} {stderr}");

    // the float of 0.7 is below 0.7: a dataset asked for at the top of `--rMax 0.7` is the one Combine makes (a
    // significance of 0.87827 on it), and no line says that it was moved, as one does for `--expectSignal 0.8`
    let top = |test: &str, signal: &str| {
        run_text(
            test,
            &[
                "-M",
                "Significance",
                "-t",
                "-1",
                "--expectSignal",
                signal,
                "--rMax",
                "0.7",
            ],
            &two_nuisances(30),
        )
    };
    let (_, stdout, stderr) = top("float-top", "0.7");
    assert!(
        within(number(&stdout, "Significance:"), 0.87827, 1e-4) && stderr.is_empty(),
        "{stdout} {stderr}"
    );
    let (_, stdout, stderr) = top("float-over-top", "0.8");
    assert!(within(number(&stdout, "Significance:"), 0.87827, 1e-4) && stderr.contains("a signal strength of 0.8 is outside r's range, 0 to 0.7: the dataset is generated at r = 0.7"), "{stdout} {stderr}");
}

/// Combine looks for the observed limit from the best r of the data to three of the errors its fit has for r
/// beyond it, takes that end to its double five times, and where the limit is further still it prints the end of
/// the search, which is no limit. The error is Minuit's: at an end of a range that the fit would leave it is
/// between a fiftieth of the range (Combine's floor for it) and the whole of it. 30 events on 5 + 8, whose best r
/// is 4.4, with `--run observed`: from `--rMax 0.5` Combine 10.3.1 has 10.9768 and from `--rMax 0.1` 11.7214, the
/// limits measured from those tops (10.9881 and 11.7107 here); from `--rMax 0.05` it prints 6.2874, the end of its
/// search, where the limit is 11.8016. 100 events from `--rMax 0.5`: 47.1049 printed, for 59.7309. 6 events,
/// whose best r is 0: 1.2682 from `--rMax 0.05`, and 0.9371 from `--rMax 0.01` for 1.2671; with the expected
/// limits searched first, which widens the range, 1.2662 from `--rMax 0.01`, and from `--rMax 0.0001`, where that
/// search makes no step, 0.0084 and no expected limit. The limit here is the crossing in each, and a line says
/// where Combine's search ends when that can be before it. (No line said so, and the one about a best fit at the
/// top said that Combine's limit was measured the same way.)
#[test]
fn where_combines_search_for_the_observed_limit_ends() {
    let limit = |test: &str, observation: u32, flags: &[&str]| {
        let args: Vec<&str> = ["-M", "AsymptoticLimits"]
            .iter()
            .chain(flags)
            .copied()
            .collect();
        let (_, stdout, stderr) = run_text(test, &args, &two_nuisances(observation));
        (number(&stdout, "Observed Limit: r <"), stderr)
    };
    // in reach whatever error Minuit has
    let (r, stderr) = limit("reach-30-near", 30, &["--run", "observed", "--rMax", "0.5"]);
    assert!(
        within(r, 10.9768, 5e-3)
            && stderr.contains("is measured from there, as Combine's is,")
            && !stderr.contains("search"),
        "{r} {stderr}"
    );
    // in reach with the error it had
    let (r, stderr) = limit("reach-30-may", 30, &["--run", "observed", "--rMax", "0.1"]);
    assert!(within(r, 11.7214, 5e-3), "{r}");
    assert!(stderr.contains("the best fit of r is at the top of its range, 0.1: the observed limit, 11.7107, is measured from there"), "{stderr}");
    assert!(
        stderr.contains("Combine's own search for the limit ends between 3.392 and 12.8 (")
            && stderr.contains("where that is before the limit Combine prints where it ends"),
        "{stderr}"
    );
    // out of reach, and maybe so
    let (r, stderr) = limit(
        "reach-30-short",
        30,
        &["--run", "observed", "--rMax", "0.05"],
    );
    assert!(
        within(r, 11.8016, 1e-4)
            && stderr.contains(
                "Combine's own search for the limit ends before it, between 1.696 and 6.4 ("
            ),
        "{r} {stderr}"
    );
    let (r, stderr) = limit("reach-100", 100, &["--run", "observed", "--rMax", "0.5"]);
    assert!(
        within(r, 59.7309, 1e-4)
            && stderr.contains("Combine's own search for the limit ends between 16.96 and 64 ("),
        "{r} {stderr}"
    );
    // a best r of 0
    let (r, stderr) = limit("reach-6-near", 6, &["--run", "observed", "--rMax", "0.05"]);
    assert!(within(r, 1.2682, 5e-3) && stderr.is_empty(), "{r} {stderr}");
    let (r, stderr) = limit("reach-6-short", 6, &["--run", "observed", "--rMax", "0.01"]);
    assert!(within(r, 1.2671, 1e-4), "{r}");
    assert!(stderr.contains("the observed limit, 1.26713, is far above r's range, 0 to 0.01 (--rMax). Combine's own search for the limit ends before it, between 0.0192 and 0.96 ("), "{stderr}");
    let (r, stderr) = limit("reach-6-widened", 6, &["--rMax", "0.01"]);
    assert!(within(r, 1.2662, 5e-3) && stderr.is_empty(), "{r} {stderr}");
    let (r, stderr) = limit("reach-6-not-widened", 6, &["--rMax", "0.0001"]);
    assert!(within(r, 1.2671, 1e-4), "{r}");
    assert!(stderr.contains("is far above r's range, 0 to 0.0001 (--rMax). Combine's own search for the limit ends before it, between 0.000192 and 0.0096 ("), "{stderr}");
}

/// A limit has a confidence level above 0 and below 1. Combine 10.3.1 takes any number and prints the end of a
/// search that has found nothing: "r < 315.4442" for `--cl 1` with 30 events on 5 + 8, 8113.4419 for 1.5, and the
/// best r of 4.4 for 0 and for -0.5. Refused (1.5 and -0.5 ended in a panic here, 1 and 0 under a root finder's
/// words). At a level so low that every r above the best fit is excluded there is no crossing above it: Combine's
/// search starts at the best fit and prints that, 4.4215 for `--cl 0.3`, and the run stops here. With 6 events the
/// best r is 0 and the limit is there to find, 0.1903 in Combine. A level close to 1 is one: 13.2441 for 0.999999.
/// The other methods have no use for the level, and Combine's significance with `--cl 1.5` is its 3.87398.
#[test]
fn a_confidence_level_is_above_0_and_below_1() {
    let text = two_nuisances(30);
    for (i, cl) in ["1", "1.5", "0", "-0.5"].iter().enumerate() {
        let stderr = refused(
            &format!("cl-{i}"),
            &["-M", "AsymptoticLimits", "--cl", cl],
            &text,
        );
        assert!(
            stderr.contains(&format!(
                "--cl {cl}: a limit has a confidence level above 0 and below 1"
            )),
            "{stderr}"
        );
    }
    let stderr = refused("cl-low", &["-M", "AsymptoticLimits", "--cl", "0.3"], &text);
    assert!(stderr.contains("no observed limit at a confidence level of 0.3: every r above the best fit, 4.4, has a CLs below 0.7"), "{stderr}");
    let (_, stdout, _) = run_text(
        "cl-low-at-0",
        &["-M", "AsymptoticLimits", "--cl", "0.3"],
        &two_nuisances(6),
    );
    assert!(
        within(number(&stdout, "Observed Limit: r <"), 0.1903, 5e-3),
        "{stdout}"
    );
    let (_, stdout, _) = run_text(
        "cl-high",
        &["-M", "AsymptoticLimits", "--cl", "0.999999"],
        &text,
    );
    assert!(
        within(number(&stdout, "Observed Limit: r <"), 13.2441, 5e-3),
        "{stdout}"
    );
    let (_, stdout, _) = run_text("cl-unused", &["-M", "Significance", "--cl", "1.5"], &text);
    assert!(
        within(number(&stdout, "Significance:"), 3.87398, 1e-5),
        "{stdout}"
    );

    // The level is a float in Combine. 0.99999998 is 1 there, and Combine prints its 315.4442 of `--cl 1` (a limit
    // of 15.2318 was printed here); 0.9999999 is 0.99999988, with a limit of 14.3440 in Combine and a median of
    // 8.0312 (14.4188 and 8.1242 were those of the double); 0.99999994 and 0.99999997 are one float, 14.6662 in
    // Combine. Below 1.1e-16 one minus the level is 1, and Combine prints the best fit and no expected limit
    let stderr = refused(
        "cl-float-1",
        &["-M", "AsymptoticLimits", "--cl", "0.99999998"],
        &text,
    );
    assert!(
        stderr.contains("--cl 1: a limit has a confidence level above 0 and below 1"),
        "{stderr}"
    );
    let (_, stdout, _) = run_text(
        "cl-float",
        &["-M", "AsymptoticLimits", "--cl", "0.9999999"],
        &text,
    );
    assert!(
        within(number(&stdout, "Observed Limit: r <"), 14.3440, 2e-3)
            && within(number(&stdout, "Expected 50.0%: r <"), 8.0312, 5e-3),
        "{stdout}"
    );
    let (_, one, _) = run_text(
        "cl-float-one",
        &["-M", "AsymptoticLimits", "--cl", "0.99999994"],
        &text,
    );
    let (_, other, _) = run_text(
        "cl-float-other",
        &["-M", "AsymptoticLimits", "--cl", "0.99999997"],
        &text,
    );
    assert!(
        within(number(&one, "Observed Limit: r <"), 14.6662, 2e-3) && one == other,
        "{one}\n{other}"
    );
    let stderr = refused(
        "cl-near-0",
        &["-M", "AsymptoticLimits", "--cl", "1e-30"],
        &text,
    );
    assert!(
        stderr.contains("--cl 1e-30: too near 0 for a limit (one minus the level is 1)"),
        "{stderr}"
    );
}

/// A range of one value. It holds a parameter that is at that value, as `--freezeParameters` does: with the
/// background's nuisance set to 0.5 and `bk=0.5,0.5` on 30 events on 5 + 8, Combine 10.3.1 has a significance of
/// 5.10266 either way, and 5.58788 with `bk=0,0`, where the nuisance is. A nuisance that is elsewhere is neither
/// held there nor fitted by Combine: 4.55754 for `bk=0.5,0.5` alone (3.87398 with bk fitted), a limit of 8.5840 for
/// the 6.4975 of the held nuisance, and a saturated statistic of 13.4532 for 0. Refused here, with the way out. In
/// FitDiagnostics a Gaussian nuisance loses the range like any other, and the fit is the one without it. A
/// parameter without a constraint is held by such a range wherever it is, and a dataset is still generated at its
/// own value: with `SF=2,2` on the two channels with a rateParam at 1 Combine has 3.11713, a saturated statistic of
/// 6.49982, r = 2.8 in MultiDimFit and a significance of 0 on the Asimov dataset of r = 1, which is 1.19215 with SF
/// set to 2 and held. A `param` parameter is as the nuisance: 3.70505 in Combine for `alpha=1.5,1.5` with alpha at
/// 1, and 4.04186 with it set there or held there. It keeps its range in FitDiagnostics and MultiDimFit, whose fit
/// then fails in Combine wherever the parameter is ("Fit failed.", "MultiDimFit failed": Minuit finds no second
/// derivative for a parameter it has an error estimate for and cannot move), and is r = 3.60036 -1.13925/+1.34091
/// with alpha set to 1.5 and held.
#[test]
fn a_range_of_one_value() {
    let text = two_nuisances(30);
    let point = ["--setParameterRanges", "bk=0.5,0.5"];
    let methods: [&[&str]; 3] = [
        &["-M", "Significance"],
        &["-M", "AsymptoticLimits"],
        &["-M", "GoodnessOfFit", "--algo", "saturated"],
    ];
    for (i, method) in methods.iter().enumerate() {
        let args: Vec<&str> = method.iter().chain(&point).copied().collect();
        let stderr = refused(&format!("point-{i}"), &args, &text);
        assert!(
            stderr.contains("bk is at 0, and the range given for it holds 0.5 alone")
                && stderr.contains("--setParameters bk=0.5"),
            "{method:?}: {stderr}"
        );
    }
    let z = |test: &str, flags: &[&str], text: &str| {
        let args: Vec<&str> = ["-M", "Significance"]
            .iter()
            .chain(flags)
            .copied()
            .collect();
        number(&run_text(test, &args, text).1, "Significance:")
    };
    let set = z(
        "point-set",
        &[
            "--setParameters",
            "bk=0.5",
            "--setParameterRanges",
            "bk=0.5,0.5",
        ],
        &text,
    );
    assert!(
        within(set, 5.10266, 1e-5)
            && set
                == z(
                    "point-held",
                    &["--setParameters", "bk=0.5", "--freezeParameters", "bk"],
                    &text
                ),
        "{set}"
    );
    assert!(within(
        z(
            "point-where-it-is",
            &["--setParameterRanges", "bk=0,0"],
            &text
        ),
        5.58788,
        1e-5
    ));
    let (dir, _, _) = run_text(
        "point-fd",
        &["-M", "FitDiagnostics", point[0], point[1]],
        &text,
    );
    let f = dir.open("hepFitDiagnosticsTest.root");
    for (branch, combine) in [
        ("r", 4.40014),
        ("rLoErr", 1.22798),
        ("rHiErr", 1.39704),
        ("nll_min", -17.6527),
    ] {
        assert!(
            within(value(&f, "tree_fit_sb", branch), combine, 2e-4),
            "{branch}"
        );
    }

    let point = ["--setParameterRanges", "SF=2,2"];
    assert!(within(z("point-free", &point, SCALED), 3.11713, 1e-5));
    assert_eq!(
        z(
            "point-free-asimov",
            &["-t", "-1", "--expectSignal", "1", point[0], point[1]],
            SCALED
        ),
        0.0
    );
    assert!(within(
        z(
            "point-free-asimov-held",
            &[
                "-t",
                "-1",
                "--expectSignal",
                "1",
                "--setParameters",
                "SF=2",
                "--freezeParameters",
                "SF"
            ],
            SCALED
        ),
        1.19215,
        1e-5
    ));
    let (_, stdout, _) = run_text(
        "point-free-gof",
        &[
            "-M",
            "GoodnessOfFit",
            "--algo",
            "saturated",
            point[0],
            point[1],
        ],
        SCALED,
    );
    assert!(
        within(number(&stdout, "Best fit test statistic:"), 6.49982, 1e-5),
        "{stdout}"
    );
    let (dir, _, _) = run_text(
        "point-free-mdf",
        &["-M", "MultiDimFit", "--algo", "singles", point[0], point[1]],
        SCALED,
    );
    let r = column(
        &dir.open("hepCombineTest.MultiDimFit.mH120.root"),
        "limit",
        "r",
    );
    assert!(
        r.len() == 3
            && r.iter()
                .zip([2.8, 1.77, 3.963])
                .all(|(got, c)| (got - c).abs() < 2e-3),
        "{r:?}"
    );

    let constrained = one_bin(
        30,
        8,
        "1.1 1.1",
        "alpha param 1.0 0.2\nscale rateParam a bkg (@0) alpha\n",
    );
    let stderr = refused(
        "point-param",
        &[
            "-M",
            "Significance",
            "--setParameterRanges",
            "alpha=1.5,1.5",
        ],
        &constrained,
    );
    assert!(
        stderr.contains("alpha is at 1, and the range given for it holds 1.5 alone"),
        "{stderr}"
    );
    assert!(within(
        z(
            "point-param-set",
            &[
                "--setParameters",
                "alpha=1.5",
                "--setParameterRanges",
                "alpha=1.5,1.5"
            ],
            &constrained
        ),
        4.04186,
        1e-5
    ));
    let fits: [&[&str]; 4] = [
        &["-M", "FitDiagnostics", "--setParameterRanges", "alpha=1,1"],
        &[
            "-M",
            "FitDiagnostics",
            "--setParameters",
            "alpha=1.5",
            "--setParameterRanges",
            "alpha=1.5,1.5",
        ],
        &[
            "-M",
            "MultiDimFit",
            "--algo",
            "singles",
            "--setParameterRanges",
            "alpha=1.5,1.5",
        ],
        &[
            "-M",
            "MultiDimFit",
            "--algo",
            "grid",
            "--points",
            "3",
            "--setParameterRanges",
            "alpha=1,1",
        ],
    ];
    for (i, args) in fits.iter().enumerate() {
        let stderr = refused(&format!("point-param-fit-{i}"), args, &constrained);
        assert!(
            stderr.contains("alpha has a constraint and a range of one value, 1")
                && stderr.contains(&format!("the fit of Combine's {} fails with it", args[1]))
                && stderr.contains("--freezeParameters alpha"),
            "{args:?}: {stderr}"
        );
    }
    let (dir, _, _) = run_text(
        "point-param-held",
        &[
            "-M",
            "FitDiagnostics",
            "--setParameters",
            "alpha=1.5",
            "--freezeParameters",
            "alpha",
            "--setParameterRanges",
            "alpha=1.5,1.5",
        ],
        &constrained,
    );
    let f = dir.open("hepFitDiagnosticsTest.root");
    for (branch, combine) in [("r", 3.60036), ("rLoErr", 1.13925), ("rHiErr", 1.34091)] {
        assert!(
            within(value(&f, "tree_fit_sb", branch), combine, 5e-4),
            "{branch}"
        );
    }
}

/// Combine reads its command line with boost: a short option takes the rest of its word for its value, an `=`
/// included, and a bare `--` ends the options. `-MSignificance`, `-m125`, `-v0` and `-t-1` are `-M Significance`,
/// `-m 125`, `-v 0` and `-t -1` (Combine 10.3.1 on 12 events on 5 + 8: 0.990907, and 1.20814 for the Asimov dataset
/// of r = 1 on 30); `-n=x` names the file `hepCombine=x...`; `-m=125` is the mass "=125", which is no number; and
/// the datacard is the option `-d` wherever it stands, and is given once. (Here `-m125` was an option that is not
/// supported, `-m=125` the mass 125, `--` not known, and a second datacard an argument that was not expected.)
#[test]
fn a_short_option_takes_the_rest_of_its_word() {
    let text = two_nuisances(12);
    let z = |test: &str, args: &[&str]| {
        let (dir, stdout, _) = run_text(test, args, &text);
        (number(&stdout, "Significance:"), dir.files())
    };
    let (plain, files) = z("glued-plain", &["-M", "Significance"]);
    assert!(within(plain, 0.990907, 1e-5), "{plain}");
    assert_eq!(
        files,
        ["card.txt", "hepCombineTest.Significance.mH120.root"]
    );
    for (test, args) in [
        ("glued-method", &["-MSignificance"][..]),
        ("glued-verbose", &["-M", "Significance", "-v0"]),
        ("glued-end", &["-M", "Significance", "--"]),
    ] {
        assert_eq!(z(test, args), (plain, files.clone()), "{args:?}");
    }
    assert_eq!(
        z("glued-mass", &["-M", "Significance", "-m125"]),
        (
            plain,
            vec![
                "card.txt".to_string(),
                "hepCombineTest.Significance.mH125.root".to_string()
            ]
        )
    );
    assert_eq!(
        z("glued-name", &["-M", "Significance", "-n=x"]),
        (
            plain,
            vec![
                "card.txt".to_string(),
                "hepCombine=x.Significance.mH120.root".to_string()
            ]
        )
    );

    let asimov = |test: &str, toys: &[&str]| {
        let args: Vec<&str> = ["-M", "Significance", "--expectSignal", "1"]
            .iter()
            .chain(toys)
            .copied()
            .collect();
        number(
            &run_text(test, &args, &two_nuisances(30)).1,
            "Significance:",
        )
    };
    let glued = asimov("glued-toys", &["-t-1"]);
    assert!(
        within(glued, 1.20814, 1e-4) && glued == asimov("glued-toys-apart", &["-t", "-1"]),
        "{glued}"
    );

    let stderr = refused("glued-equals", &["-M", "Significance", "-m=125"], &text);
    assert!(
        stderr.contains("the argument ('=125') for option '--mass' is invalid"),
        "{stderr}"
    );
    for (test, args) in [
        (
            "glued-two-cards",
            &["-M", "Significance", "-d", "other.txt"][..],
        ),
        ("glued-two-words", &["-M", "Significance", "other.txt"]),
    ] {
        let stderr = refused(test, args, &text);
        assert!(
            stderr.contains("option '--datacard' cannot be specified more than once"),
            "{args:?}: {stderr}"
        );
    }
}

/// What boost takes for an option's value. A word that is one of Combine's short options is not one: `-n -m` and
/// `--setParameters -t` stop Combine 10.3.1 ("the required argument for option '--name' is missing"), and `-n -P`
/// stops MultiDimFit, which has a `-P`, and names the file in Significance, which has none. Any other word is a
/// value: `-n --rMax` and `-n -m125` name the files `hepCombine--rMax...` and `hepCombine-m125...`. And the value
/// of an option that changes nothing here is still read as Combine reads it: `-vv` is `-v v`, which is no whole
/// number, and `--robustFit 2` no bool. (Every one of these ran here: the word after an option was its value
/// whatever it was, and the values of these options were not looked at.)
///
/// Combine reads the options every method has before it knows its method's own, so in MultiDimFit a `-P` after
/// `--stepSize`, `--robustFit` or `--points` is the option and their value is missing, and after
/// `--cminDefaultMinimizerStrategy`, which every method has, it is a value that is no number; FitDiagnostics has no
/// `-P`, and there it is a value after `--stepSize` too. A long option that ends in its `=` stops boost wherever it
/// stands, under the name of the option it follows if that one wants a value ("the argument for option '--name'
/// should follow immediately after the equal sign", for `-n --x=`). An empty value is left out of boost's words,
/// and for a bool it is true. A number is read into the type Combine keeps it in, and one beyond that type stops
/// boost: 1e39 for a `float` (`--stepSize`, `--cl`, `--expectSignal`, `-m`, `--fixedSignalStrength`), 3000000000
/// for the `int` of `-t` and `--numToysForShapes`, 5000000000 for the `unsigned int` of `--points`; `inf` and `nan`
/// are floats to it. (Of these, `--cl 1e39` ended in a panic here, the two large counts started 5000000000 fits
/// and 3000000000 toys, `--robustFit ''` stopped the run, and the rest ran or stopped under other words.)
#[test]
fn what_is_an_options_value() {
    let text = two_nuisances(12);
    let stops: [(&[&str], &str); 44] = [
        (&["-M", "Significance", "-n", "-m"], "the required argument for option '--name' is missing"),
        (&["-M", "Significance", "-n", "-t", "-1"], "the required argument for option '--name' is missing"),
        (&["-M", "Significance", "-n", "-C"], "the required argument for option '--name' is missing"),
        (&["-M", "Significance", "--setParameters", "-t"], "the required argument for option '--setParameters' is missing"),
        (&["-M", "MultiDimFit", "-n", "-P"], "the required argument for option '--name' is missing"),
        (&["-M", "Significance", "-vv"], "the argument ('v') for option '--verbose' is invalid"),
        (&["-M", "Significance", "-v", "1.5"], "the argument ('1.5') for option '--verbose' is invalid"),
        (&["-M", "Significance", "--cminDefaultMinimizerStrategy", "x"], "the argument ('x') for option '--cminDefaultMinimizerStrategy' is invalid"),
        (&["-M", "FitDiagnostics", "--stepSize", "x"], "the argument ('x') for option '--stepSize' is invalid"),
        (&["-M", "FitDiagnostics", "--setCrossingTolerance", "x"], "the argument ('x') for option '--setCrossingTolerance' is invalid"),
        (&["-M", "FitDiagnostics", "--robustFit", "2"], "the argument ('2') for option '--robustFit' is invalid. Valid choices are 'on|off', 'yes|no', '1|0' and 'true|false'"),
        (&["-M", "MultiDimFit", "--stepSize", "-P"], "the required argument for option '--stepSize' is missing"),
        (&["-M", "MultiDimFit", "--robustFit", "-P"], "the required argument for option '--robustFit' is missing"),
        (&["-M", "MultiDimFit", "--algo", "grid", "--points", "-P"], "the required argument for option '--points' is missing"),
        (&["-M", "MultiDimFit", "--cminDefaultMinimizerStrategy", "-P"], "the argument ('-P') for option '--cminDefaultMinimizerStrategy' is invalid"),
        (&["-M", "FitDiagnostics", "--stepSize", "-P"], "the argument ('-P') for option '--stepSize' is invalid"),
        (&["-M", "Significance", "-n", "--x="], "the argument for option '--name' should follow immediately after the equal sign"),
        (&["-M", "Significance", "--name="], "the argument for option '--name' should follow immediately after the equal sign"),
        (&["-M", "Significance", "--bogus="], "the argument for option '--bogus' should follow immediately after the equal sign"),
        (&["-M", "Significance", "--="], "the argument for option should follow immediately after the equal sign"),
        (&["-M", "Significance", "-v", ""], "the argument for option '--verbose' is invalid"),
        (&["-M", "MultiDimFit", "--stepSize", ""], "the argument for option '--stepSize' is invalid"),
        (&["-M", "MultiDimFit", "--stepSize", "1e39"], "the argument ('1e39') for option '--stepSize' is invalid"),
        (&["-M", "AsymptoticLimits", "--cl", "1e39"], "the argument ('1e39') for option '--cl' is invalid"),
        (&["-M", "Significance", "-t", "-1", "--expectSignal", "1e39"], "the argument ('1e39') for option '--expectSignal' is invalid"),
        (&["-M", "Significance", "-m", "1e39"], "the argument ('1e39') for option '--mass' is invalid"),
        (&["-M", "GoodnessOfFit", "--algo", "saturated", "--fixedSignalStrength", "1e39"], "the argument ('1e39') for option '--fixedSignalStrength' is invalid"),
        (&["-M", "Significance", "-t", "3000000000"], "the argument ('3000000000') for option '--toys' is invalid"),
        (&["-M", "MultiDimFit", "--algo", "grid", "--points", "5000000000"], "the argument ('5000000000') for option '--points' is invalid"),
        (&["-M", "FitDiagnostics", "--saveShapes", "--saveWithUncertainties", "--numToysForShapes", "3000000000"], "the argument ('3000000000') for option '--numToysForShapes' is invalid"),
        // what is no number at all, under boost's words too
        (&["-M", "AsymptoticLimits", "--cl", "x"], "the argument ('x') for option '--cl' is invalid"),
        (&["-M", "AsymptoticLimits", "--cl", ""], "the argument for option '--cl' is invalid"),
        (&["-M", "AsymptoticLimits", "--rMax", "0.9 "], "the argument ('0.9 ') for option '--rMax' is invalid"),
        (&["-M", "AsymptoticLimits", "--rAbsAcc", "1e400"], "the argument ('1e400') for option '--rAbsAcc' is invalid"),
        (&["-M", "Significance", "-t", "x"], "the argument ('x') for option '--toys' is invalid"),
        (&["-M", "Significance", "-s", "1.5"], "the argument ('1.5') for option '--seed' is invalid"),
        (&["-M", "MultiDimFit", "--algo", "grid", "--points", "3.0"], "the argument ('3.0') for option '--points' is invalid"),
        (&["-M", "MultiDimFit", "--algo", "grid", "--points", "-5000000000"], "the argument ('-5000000000') for option '--points' is invalid"),
        (&["-M", "MultiDimFit", "--stepSize", "nan("], "the argument ('nan(') for option '--stepSize' is invalid"),
        // the method is MultiDimFit where `-M` says so, not where the name of the output does
        (&["-M", "Significance", "-n", "-MMultiDimFit", "--setParameters", "-P"], "--setParameters -P: expected name=value[,name=value...]"),
        // what boost reads and nothing here can use, under this tool's words
        (&["-M", "AsymptoticLimits", "--cl", "nan"], "--cl nan: not a number"),
        (&["-M", "AsymptoticLimits", "--rAbsAcc", "inf"], "--rAbsAcc inf: not a number"),
        (&["-M", "MultiDimFit", "--algo", "grid", "--points", "-1"], "--points -1: out of range"),
        (&["-M", "FitDiagnostics", "--saveShapes", "--saveWithUncertainties", "--numToysForShapes", "-5"], "--numToysForShapes -5: out of range"),
    ];
    for (i, (args, message)) in stops.iter().enumerate() {
        let stderr = refused(&format!("value-{i}"), args, &text);
        assert!(stderr.contains(message), "{args:?}: {stderr}");
    }
    // what boost reads for a float: `inf` and `nan` spelled out, and a number below the smallest normal float (the
    // float 9.99995e-41 to boost on Linux; the one on macOS stops there). Combine's fit is the same with each: r =
    // 0.799984 -0.799984/+0.899131.
    // And for a bool an empty word, which is true: the robust fit's 0.799984 -0.799984/+0.893558
    let reads = [
        (["--stepSize", "inf"], "+0.898988"),
        (["--stepSize", "nan"], "+0.898988"),
        (["--stepSize", "-NaN(abc)"], "+0.898988"),
        (["--stepSize", "-INFINITY"], "+0.898988"),
        (["--stepSize", "1e-40"], "+0.898988"),
        (["--robustFit", ""], "+0.893639"),
    ];
    for (i, (flags, interval)) in reads.iter().enumerate() {
        let args: Vec<&str> = ["-M", "FitDiagnostics"]
            .iter()
            .chain(flags)
            .copied()
            .collect();
        let (_, stdout, _) = run_text(&format!("value-fit-{i}"), &args, &text);
        assert_eq!(
            printed(&stdout, "Best fit r:"),
            format!("0.8  -0.8/{interval}  (68% CL)"),
            "{flags:?}"
        );
    }
    let runs: [(&[&str], &str); 6] = [
        (
            &["-n", "--rMax"],
            "hepCombine--rMax.Significance.mH120.root",
        ),
        (&["-n", "-m125"], "hepCombine-m125.Significance.mH120.root"),
        (&["-n", "-P"], "hepCombine-P.Significance.mH120.root"),
        (&["-n", "-1"], "hepCombine-1.Significance.mH120.root"),
        (&["-v", "-1"], "hepCombineTest.Significance.mH120.root"),
        (
            &[
                "--cminDefaultMinimizerStrategy",
                "1",
                "--stepSize",
                "0.1",
                "--robustFit",
                "on",
                "--setRobustFitTolerance",
                "1e-2",
            ],
            "hepCombineTest.Significance.mH120.root",
        ),
    ];
    for (i, (flags, file)) in runs.iter().enumerate() {
        let args: Vec<&str> = ["-M", "Significance"]
            .iter()
            .chain(*flags)
            .copied()
            .collect();
        let (dir, stdout, _) = run_text(&format!("value-run-{i}"), &args, &text);
        assert!(
            within(number(&stdout, "Significance:"), 0.990907, 1e-5),
            "{flags:?}: {stdout}"
        );
        assert_eq!(dir.files(), ["card.txt", file], "{flags:?}");
    }
}
