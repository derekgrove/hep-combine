//! `cardfit combine`: the built binary run on the synthetic cards of `tests/vectors/inputs/`, each run in a fresh
//! temporary directory, and its files read back with hep-root's readers: the file names, the trees' branches and
//! rows, the `shapes_*` directories and their histograms, and the command lines it refuses.

use std::path::PathBuf;
use std::process::{Command, Output};

use cardfit::pyfmt::g;
use hep_root::columns::Kind;
use hep_root::{LocalFile, RootFile};

/// A directory of its own for one test, removed when the test ends.
struct Scratch(PathBuf);

impl Scratch {
    fn new(test: &str) -> Self {
        let dir = std::env::temp_dir().join(format!("cardfit-combine-{}-{test}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        Scratch(dir)
    }

    /// The files written here, sorted.
    fn files(&self) -> Vec<String> {
        let mut names: Vec<String> = std::fs::read_dir(&self.0).unwrap().map(|e| e.unwrap().file_name().to_string_lossy().into_owned()).collect();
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

/// `cardfit combine <args> <card>` in `dir`.
fn run_in(dir: &Scratch, args: &[&str], card_name: &str) -> Output {
    Command::new(env!("CARGO_BIN_EXE_cardfit")).arg("combine").args(args).arg(card(card_name)).current_dir(&dir.0).output().unwrap()
}

/// A run that succeeds, with its scratch directory and printed lines.
fn run(test: &str, args: &[&str], card_name: &str) -> (Scratch, String) {
    let dir = Scratch::new(test);
    let out = run_in(&dir, args, card_name);
    let stdout = String::from_utf8(out.stdout).unwrap();
    assert!(out.status.success(), "{args:?}: {}\n{stdout}", String::from_utf8_lossy(&out.stderr));
    (dir, stdout)
}

/// What follows `prefix` on the printed line that starts with it.
fn printed<'a>(stdout: &'a str, prefix: &str) -> &'a str {
    stdout.lines().find_map(|l| l.trim_start().strip_prefix(prefix)).unwrap_or_else(|| panic!("no line {prefix:?} in\n{stdout}")).trim()
}

/// Every value of a branch, widened to f64.
fn column(file: &RootFile<LocalFile>, tree: &str, branch: &str) -> Vec<f64> {
    let t = file.tree(tree).unwrap();
    let b = t.branch(branch).unwrap_or_else(|| panic!("{tree} has no branch {branch}"));
    let v = file.read_range(b, 0, t.entries).unwrap();
    match v.kind {
        Kind::F64 => v.bytes.chunks_exact(8).map(|c| f64::from_le_bytes(c.try_into().unwrap())).collect(),
        Kind::F32 => v.bytes.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap()) as f64).collect(),
        Kind::I32 => v.bytes.chunks_exact(4).map(|c| i32::from_le_bytes(c.try_into().unwrap()) as f64).collect(),
        other => panic!("{tree}/{branch}: {other:?}"),
    }
}

/// Each branch's name and leaf class, in order.
fn branches(file: &RootFile<LocalFile>, tree: &str) -> Vec<(String, String)> {
    let t = file.tree(tree).unwrap();
    t.branches.iter().map(|b| (b.name.clone(), b.leaves[0].class.clone())).collect()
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
fn limit_tree(dir: &Scratch, name: &str, extra: &[(&str, &str)], mh: f64, seed: f64) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    let f = dir.open(name);
    // Combine's two keys: an empty `toys` directory (cardfit saves no toys), then the tree
    let top: Vec<(&str, &str)> = f.keys().iter().map(|k| (k.name.as_str(), k.class_name.as_str())).collect();
    assert_eq!(top, [("toys", "TDirectory"), ("limit", "TTree")], "{name}");
    assert!(f.directory_keys_at("toys").unwrap().is_empty(), "{name}");
    let t = f.tree("limit").unwrap();
    assert_eq!(t.title, "limit");
    let want: Vec<(String, String)> = LIMIT_BRANCHES.iter().chain(extra).map(|(a, b)| (a.to_string(), b.to_string())).collect();
    assert_eq!(branches(&f, "limit"), want, "{name}");
    let n = t.entries as usize;
    for (branch, value) in [("mh", mh), ("syst", 1.0), ("iSeed", seed), ("iChannel", 0.0), ("t_cpu", 0.0), ("t_real", 0.0), ("limitErr", 0.0)] {
        if branch == "limitErr" && name.contains("FitDiagnostics") {
            continue; // its last row holds the error
        }
        assert_eq!(column(&f, "limit", branch), vec![value; n], "{name}: {branch}");
    }
    (column(&f, "limit", "limit"), column(&f, "limit", "iToy"), column(&f, "limit", "quantileExpected"))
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
        let (dir, stdout) = run(&format!("asymptotic-{run_mode}"), &["-M", "AsymptoticLimits", "--run", run_mode], "counting.txt");
        assert_eq!(dir.files(), ["higgsCombineTest.AsymptoticLimits.mH120.root"]);
        let (limit, toy, q) = limit_tree(&dir, "higgsCombineTest.AsymptoticLimits.mH120.root", &[], 120.0, 123456.0);
        assert_eq!(q, f32s(&quantiles), "{run_mode}");
        assert_eq!(toy, vec![0.0; q.len()]);
        for (k, (&v, &q)) in limit.iter().zip(&q).enumerate() {
            let line = if q < 0.0 { "Observed Limit: r <".to_string() } else { format!("Expected {:4.1}%: r <", q * 100.0) };
            assert_eq!(printed(&stdout, &line), format!("{v:6.4}").trim(), "{run_mode} row {k}");
        }
        assert!(limit.iter().take(5).collect::<Vec<_>>().windows(2).all(|w| w[0] < w[1]) || run_mode == "observed");
    }
}

#[test]
fn file_names_carry_name_mass_and_the_seed_only_when_it_matters() {
    let cases: [(&[&str], &str, f64, f64); 6] = [
        (&["-M", "AsymptoticLimits", "-n", ".x", "-m", "125", "-s", "7"], "higgsCombine.x.AsymptoticLimits.mH125.7.root", 125.0, 7.0),
        (&["-M", "AsymptoticLimits", "-s", "123456"], "higgsCombineTest.AsymptoticLimits.mH120.root", 120.0, 123456.0),
        (&["-M", "Significance", "-m", "125.5"], "higgsCombineTest.Significance.mH125.5.root", 125.5, 123456.0),
        (&["-M", "Significance", "-t", "-1", "--expectSignal", "1"], "higgsCombineTest.Significance.mH120.root", 120.0, 123456.0),
        (&["-M", "GoodnessOfFit", "--algo", "saturated", "-t", "3", "--toysFrequentist"], "higgsCombineTest.GoodnessOfFit.mH120.123456.root", 120.0, 123456.0),
        (&["-M", "MultiDimFit", "-n", "_scan", "-s", "42"], "higgsCombine_scan.MultiDimFit.mH120.42.root", 120.0, 42.0),
    ];
    for (i, (args, name, mh, seed)) in cases.iter().enumerate() {
        let (dir, _) = run(&format!("names-{i}"), args, "counting.txt");
        assert_eq!(dir.files(), [*name], "{args:?}");
        let extra: &[(&str, &str)] = if name.contains("MultiDimFit") { &[("r", "TLeafF"), ("deltaNLL", "TLeafF")] } else { &[] };
        limit_tree(&dir, name, extra, *mh, *seed);
    }
    let (dir, _) = run("names-fitdiagnostics", &["-M", "FitDiagnostics", "-n", ".y", "-m", "125"], "counting.txt");
    assert_eq!(dir.files(), ["fitDiagnostics.y.root", "higgsCombine.y.FitDiagnostics.mH125.root"]);
}

#[test]
fn significance_is_the_printed_one_observed_and_on_asimov() {
    for (args, toy) in [(&["-M", "Significance"][..], 0.0), (&["-M", "Significance", "-t", "-1", "--expectSignal", "1"][..], -1.0)] {
        let (dir, stdout) = run(&format!("significance{}", -toy as i32), args, "shape_plain.txt");
        let (limit, toys, q) = limit_tree(&dir, "higgsCombineTest.Significance.mH120.root", &[], 120.0, 123456.0);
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
    let mut want: Vec<(String, String)> = FIT_FIXED.iter().map(|(a, b)| (a.to_string(), b.to_string())).collect();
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
    let constrained: Vec<String> = b[..k].iter().map(|x| x.0.strip_suffix("_In").unwrap().to_string()).collect();
    let params: Vec<String> = b[k..].iter().map(|x| x.0.clone()).collect();
    assert!(params.iter().all(|p| !p.ends_with("_In")), "{name}: the _In come first: {params:?}");
    assert_eq!(params.iter().filter(|p| constrained.contains(p)).cloned().collect::<Vec<_>>(), constrained, "{name}");
    (params, constrained)
}

/// The names of a directory's keys, in order.
fn key_names(f: &RootFile<LocalFile>, dir: &str) -> Vec<String> {
    let keys = if dir.is_empty() { f.keys().to_vec() } else { f.directory_keys_at(dir).unwrap() };
    keys.iter().map(|k| k.name.clone()).collect()
}

/// Combine 10.3.1's nuisances on shape_auto.txt, in its trees' order: the card's lines, then autoMCStats bin by bin.
const SHAPE_AUTO_NUISANCES: [&str; 12] =
    ["lumi", "bnorm", "jes", "res", "prop_binA_bin0", "prop_binA_bin1", "prop_binA_bin2", "prop_binA_bin3", "prop_binA_bin4", "prop_binB_bin0", "prop_binB_bin1", "prop_binB_bin2"];

#[test]
fn fit_diagnostics_fit_trees_and_limit_rows() {
    let (dir, stdout) = run("fitdiagnostics", &["-M", "FitDiagnostics"], "shape_auto.txt");
    assert_eq!(dir.files(), ["fitDiagnosticsTest.root", "higgsCombineTest.FitDiagnostics.mH120.root"]);
    let f = dir.open("fitDiagnosticsTest.root");
    // Combine's order of the keys
    assert_eq!(key_names(&f, ""), ["tree_fit_sb", "tree_fit_b", "tree_prefit"]);
    let (params, constrained) = fit_tree(&f, "tree_fit_b", false);
    assert_eq!(params, SHAPE_AUTO_NUISANCES);
    assert_eq!(constrained, SHAPE_AUTO_NUISANCES);
    assert_eq!(fit_tree(&f, "tree_fit_sb", true), (params.clone(), constrained));
    for t in ["tree_fit_b", "tree_fit_sb"] {
        assert_eq!(column(&f, t, "fit_status"), [0.0], "{t} converged");
        assert_eq!(column(&f, t, "numbadnll"), [0.0]);
    }
    assert_eq!(column(&f, "tree_fit_b", "r"), [0.0]);
    let r = column(&f, "tree_fit_sb", "r")[0];
    let (lo, hi) = (column(&f, "tree_fit_sb", "rLoErr")[0], column(&f, "tree_fit_sb", "rHiErr")[0]);
    assert_eq!(printed(&stdout, "Best fit r:"), format!("{}  {}/+{}  (68% CL)", g(r, 6), g(-lo, 6), g(hi, 6)));
    assert!(column(&f, "tree_fit_sb", "nll_nll0")[0] <= 0.0);

    let (limit, toy, q) = limit_tree(&dir, "higgsCombineTest.FitDiagnostics.mH120.root", &[], 120.0, 123456.0);
    assert_eq!((toy, q), (vec![0.0; 4], f32s(&[0.5, 0.16, 0.84, -1.0])));
    assert_eq!(limit, [r, r - lo, r + hi, r]);
}

/// A skipped fit's tree holds what Combine's FitDiagnostics leaves in it: fit_status, numbadnll and nll_min -1, r at
/// the value the fit would start from (0 for the background-only fit, 1 for the s+b fit), its errors 0, and -999 in
/// every nuisance and global observable. With the background-only fit skipped, nll_nll0 subtracts its unset nll_min,
/// so it is the s+b nll_min plus 1; with the s+b fit skipped it is -1.
#[test]
fn fit_diagnostics_skipped_fits_hold_combines_placeholders() {
    for (flag, skipped, r) in [("--skipBOnlyFit", "tree_fit_b", 0.0), ("--skipSBFit", "tree_fit_sb", 1.0)] {
        let (dir, _) = run(&format!("skip{flag}"), &["-M", "FitDiagnostics", "--saveShapes", flag], "shape_auto.txt");
        let f = dir.open("fitDiagnosticsTest.root");
        let (shapes, ran) = if skipped == "tree_fit_b" { ("shapes_fit_s", "tree_fit_sb") } else { ("shapes_fit_b", "tree_fit_b") };
        assert_eq!(key_names(&f, ""), ["shapes_prefit", shapes, "tree_fit_sb", "tree_fit_b", "tree_prefit"], "{flag}");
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
            assert_eq!(column(&f, skipped, &format!("{p}_In")), [-999.0], "{flag} {p}_In");
        }
        assert_eq!(column(&f, ran, "fit_status"), [0.0], "{flag}: the other fit ran");
        let nll_nll0 = column(&f, "tree_fit_sb", "nll_nll0")[0];
        if sb {
            assert_eq!(nll_nll0, -1.0);
        } else {
            let nll_min = column(&f, "tree_fit_sb", "nll_min")[0];
            assert!((nll_nll0 - (nll_min + 1.0)).abs() < 1e-12, "{nll_nll0} {nll_min}");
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
    let f = dir.open("fitDiagnosticsTest.root");
    let b = branches(&f, "tree_prefit");
    let (params, constrained) = nuisance_branches(&b, "tree_prefit");
    assert_eq!((params, constrained), (vec!["lumi".to_string(), "asym".into(), "cr".into(), "sc".into()], vec!["lumi".to_string(), "asym".into(), "cr".into()]));
    for (p, v) in [("lumi_In", 0.0), ("asym_In", 0.0), ("cr_In", 40.0), ("lumi", 0.0), ("asym", 0.0), ("cr", 41.0), ("sc", 0.0)] {
        assert_eq!(column(&f, "tree_prefit", p), [v], "{p}");
    }
    // the fit trees have the same nuisances, in the same order
    assert_eq!(nuisance_branches(&branches(&f, "tree_fit_b")[7..], "tree_fit_b"), nuisance_branches(&b, ""));

    let (dir, _) = run("prefit-lowstat", &["-M", "FitDiagnostics"], "lowstat.txt");
    let f = dir.open("fitDiagnosticsTest.root");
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
    ShapeDir { channel: "A", title: "other in A", processes: &["other", "sig", "bkg"], totals: &["total", "total_signal", "total_background"] },
    ShapeDir { channel: "B", title: "sig in B", processes: &["sig", "bkg"], totals: &["total", "total_signal", "total_background"] },
];

#[test]
fn fit_diagnostics_shapes_hold_the_yields_with_errors_only_when_asked() {
    let (_, mut model) = cardfit::load(&card("shape_plain.txt"), "120", &cardfit::quiet).unwrap();
    let last = model.names.len() - 1;
    model.bounds[last] = (0.0, 20.0);
    model.initial[last] = model.initial[last].min(20.0);
    let diag = cardfit::diagnostics::fit_diagnostics_with(&model, 0, 123456, false, false, &cardfit::quiet).unwrap();
    let with_toys = cardfit::diagnostics::fit_diagnostics_with(&model, 2000, 123456, false, false, &cardfit::quiet).unwrap();
    // Combine pads every channel to the widest: A has 5 bins, B 3
    let width = 5;
    for uncertainties in [false, true] {
        let mut args = vec!["-M", "FitDiagnostics", "--saveShapes"];
        if uncertainties {
            args.push("--saveWithUncertainties");
        }
        let (dir, _) = run(&format!("shapes-{uncertainties}"), &args, "shape_plain.txt");
        let f = dir.open("fitDiagnosticsTest.root");
        assert_eq!(key_names(&f, ""), ["shapes_prefit", "shapes_fit_b", "shapes_fit_s", "tree_fit_sb", "tree_fit_b", "tree_prefit"]);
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
                assert_eq!(key_names(&f, &format!("{shapes}/{ch}")), names, "{shapes}/{ch}");
                let bins: Vec<usize> = (0..model.bins.len()).filter(|&j| model.channel_of[j] == ch).collect();
                let pick = |y: &cardfit::diagnostics::Yields, h: &str, k: usize| -> [f64; 2] {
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
                    assert_eq!((hist.class_name.as_str(), hist.bins, hist.x_min, hist.x_max), ("TH1F", width, 0.0, width as f64), "{what}");
                    assert_eq!((hist.x_axis.title.as_str(), hist.y_axis.title.as_str()), ("CMS_th1x", "Events / ( 1 )"), "{what}");
                    let values: Vec<f64> = (0..bins.len()).map(|k| pick(yields, h, k)[0] as f32 as f64).collect();
                    assert_eq!(hist.values()[..bins.len()], values[..], "{what}");
                    // a padded bin holds 1e-9 of the channel's rate (FastVerticalInterpHistPdf2::setActiveBins); in
                    // Combine 10.3.1's file, pre-fit B: sig 3e-09, bkg 2.75e-08 (rates 3 and 27.5)
                    let floor = 1e-9 * (0..bins.len()).map(|k| pick(yields, h, k)[0]).sum::<f64>();
                    for k in bins.len()..width {
                        assert!((hist.values()[k] - floor).abs() <= 1e-6 * floor, "{what} bin {k}: {} {floor}", hist.values()[k]);
                    }
                    if shapes == "shapes_prefit" && ch == "B" && *h == "bkg" {
                        assert!((hist.values()[4] - 2.75e-8).abs() < 1e-15, "{}", hist.values()[4]);
                    }
                    assert_eq!(hist.sumw2.len(), width + 2, "{what}: Sumw2 is always kept");
                    for k in 0..width {
                        // the squared toy errors, to the bit: the draws are added up in the same order in any run
                        let e = if uncertainties && k < bins.len() { pick(toys, h, k)[1] } else { 0.0 };
                        assert_eq!(hist.sumw2[k + 1], e * e, "{what} bin {k}");
                    }
                }
                // the data graph: the observed counts at the bin centres, ROOT's Poisson errors
                let data = f.graph_at(&format!("{shapes}/{ch}/data")).unwrap();
                assert_eq!((data.class_name.as_str(), data.title.as_str()), ("TGraphAsymmErrors", want.title));
                let counts: Vec<f64> = (0..width).map(|k| bins.get(k).map_or(0.0, |&j| model.n_obs[j])).collect();
                assert_eq!(data.x, (0..width).map(|k| k as f64 + 0.5).collect::<Vec<_>>());
                assert_eq!(data.y, counts);
                assert_eq!((data.ex_low.clone(), data.ex_high.clone()), (vec![0.5; width], vec![0.5; width]));
                let (lo, hi): (Vec<f64>, Vec<f64>) = cardfit::root_math::poisson_errors(&counts).into_iter().unzip();
                assert_eq!((data.ey_low.clone(), data.ey_high.clone()), (lo, hi));
                // ROOT 6.34 and 6.38 (TH1::kPoisson, GetBinErrorLow/Up): 54 events -7.3256 +8.3938, 0 events -0 +1.8410
                if ch == "A" {
                    assert_eq!((data.y[0], data.ey_low[0], data.ey_high[0]), (54.0, 7.325640359979317, 8.393849924338511));
                } else {
                    assert_eq!((data.y[4], data.ey_low[4], data.ey_high[4]), (0.0, 0.0, 1.8410216445772387), "a padded bin");
                }
                // total_covar: the covariance of the total's bins, symmetric, its diagonal the total's squared errors
                let cov = f.histogram2d_at(&format!("{shapes}/{ch}/total_covar")).unwrap();
                assert_eq!((cov.class_name.as_str(), cov.title.as_str()), ("TH2F", "Covariance signal+background"));
                assert_eq!((cov.x_axis.bins, cov.y_axis.bins, cov.x_axis.title.as_str(), cov.z_axis.title.as_str()), (width, width, "Bin number", "covar (Events / ( 1 ))"));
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
                    assert!((c(a, a) - var).abs() <= 1e-7 * var, "{shapes}/{ch} bin {a}: {} {var}", c(a, a));
                }
                assert_eq!(cov.entries, if uncertainties { (width * width) as f64 } else { 0.0 });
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
    let text = std::fs::read_to_string(card("shape_plain.txt")).unwrap().replace("rate 10 131 5.62 3 27.5 0", "rate 10 131 5.62 0 27.5 0")
        + "dead lnN - - - 1.1 - 1.2\none lnN 1.0 1.0 - - - -\nfree lnU - 1.5 - - - -\n";
    std::fs::write(dir.0.join("zr.txt"), text).unwrap();
    let out = Command::new(env!("CARGO_BIN_EXE_cardfit"))
        .args(["combine", "-M", "FitDiagnostics", "--saveShapes", "--saveWithUncertainties", "zr.txt"])
        .current_dir(&dir.0)
        .output()
        .unwrap();
    assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
    let f = dir.open("fitDiagnosticsTest.root");
    for shapes in ["shapes_prefit", "shapes_fit_b", "shapes_fit_s"] {
        assert_eq!(key_names(&f, &format!("{shapes}/B")), ["data", "bkg", "total", "total_background", "total_covar"], "{shapes}");
        assert_eq!(f.graph_at(&format!("{shapes}/B/data")).unwrap().title, "bkg in B");
        assert_eq!(key_names(&f, &format!("{shapes}/A")), ["data", "other", "sig", "bkg", "total", "total_signal", "total_background", "total_covar"]);
    }
    let (params, constrained) = fit_tree(&f, "tree_fit_b", false);
    assert_eq!(params, ["lumi", "bnorm", "jes", "res", "free"]);
    assert_eq!(constrained, ["lumi", "bnorm", "jes", "res"]);

    let (dir, _) = run("counting-shapes", &["-M", "FitDiagnostics", "--saveShapes", "--saveWithUncertainties"], "counting.txt");
    let f = dir.open("fitDiagnosticsTest.root");
    for shapes in ["shapes_prefit", "shapes_fit_b", "shapes_fit_s"] {
        assert!(key_names(&f, shapes).is_empty(), "{shapes}");
    }
}

#[test]
fn multidimfit_rows_for_none_singles_and_grid() {
    let extra = [("r", "TLeafF"), ("deltaNLL", "TLeafF")];
    let file = "higgsCombineTest.MultiDimFit.mH120.root";
    let (dir, _) = run("mdf-none", &["-M", "MultiDimFit", "--algo", "none"], "shape_plain.txt");
    let (_, toy, q) = limit_tree(&dir, file, &extra, 120.0, 123456.0);
    assert_eq!((toy, q), (vec![0.0], vec![-1.0]));
    let f = dir.open(file);
    let best = column(&f, "limit", "r")[0];
    assert_eq!(column(&f, "limit", "deltaNLL"), [0.0]);

    let (dir, stdout) = run("mdf-singles", &["-M", "MultiDimFit", "--algo", "singles"], "shape_plain.txt");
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

    let (dir, _) = run("mdf-grid", &["-M", "MultiDimFit", "--algo", "grid", "--points", "20"], "shape_plain.txt");
    let (_, toy, q) = limit_tree(&dir, file, &extra, 120.0, 123456.0);
    assert_eq!(toy, vec![0.0; 21]);
    let f = dir.open(file);
    let r = column(&f, "limit", "r");
    assert_eq!(r[0], best);
    assert_eq!(r[1..], (0..20).map(|i| i as f64 + 0.5).collect::<Vec<_>>()[..]);
    let d = column(&f, "limit", "deltaNLL");
    assert_eq!(d[0], 0.0);
    assert!(d[1..].iter().all(|&x| x >= -1e-6) && q[0] == -1.0 && q[1..].iter().all(|&p| (0.0..=1.0).contains(&p)));

    let (dir, _) = run("mdf-asimov", &["-M", "MultiDimFit", "-t", "-1", "--expectSignal", "1"], "shape_plain.txt");
    let (_, toy, _) = limit_tree(&dir, file, &extra, 120.0, 123456.0);
    assert_eq!(toy, [-1.0]);
}

#[test]
fn goodness_of_fit_on_data_and_toys() {
    let (dir, stdout) = run("gof", &["-M", "GoodnessOfFit", "--algo", "saturated"], "counting.txt");
    let (limit, toy, q) = limit_tree(&dir, "higgsCombineTest.GoodnessOfFit.mH120.root", &[], 120.0, 123456.0);
    assert_eq!((toy, q), (vec![0.0], vec![-1.0]));
    assert_eq!(g(limit[0], 6), printed(&stdout, "Best fit test statistic:"));

    let (dir, stdout) = run("gof-toys", &["-M", "GoodnessOfFit", "--algo", "saturated", "-t", "20", "--toysFrequentist", "-s", "7"], "counting.txt");
    let (limit, toy, q) = limit_tree(&dir, "higgsCombineTest.GoodnessOfFit.mH120.7.root", &[], 120.0, 7.0);
    assert_eq!(toy, (1..=20).map(f64::from).collect::<Vec<_>>());
    assert_eq!(q, vec![-1.0; 20]);
    let mean = limit.iter().sum::<f64>() / 20.0;
    assert_eq!(printed(&stdout, "20 toys; mean test statistic"), g(mean, 6));
}

#[test]
fn refusals_stop_before_any_file() {
    let cases: [(&[&str], &str, &str); 5] = [
        (&["-M", "AsymptoticLimits", "--frobnicate"], "counting.txt", "--frobnicate: not supported"),
        (&["-M", "AsymptoticLimits"], "shapes.root", "a RooWorkspace cannot be read"),
        (&["-M", "HybridNew"], "counting.txt", "-M HybridNew: not supported yet"),
        (&["-M", "MultiDimFit", "--algo", "cross"], "counting.txt", "MultiDimFit --algo cross: not supported yet"),
        (&["-M", "GoodnessOfFit", "--algo", "KS"], "counting.txt", "only saturated is supported"),
    ];
    for (i, (args, card_name, message)) in cases.iter().enumerate() {
        let dir = Scratch::new(&format!("refusal-{i}"));
        let out = run_in(&dir, args, card_name);
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert_eq!(out.status.code(), Some(1), "{args:?}");
        assert!(stderr.starts_with("combine: ") && stderr.contains(message), "{args:?}: {stderr}");
        assert!(dir.files().is_empty(), "{args:?} wrote {:?}", dir.files());
    }
}

#[test]
fn a_file_that_cannot_be_written_is_an_error_naming_it() {
    // `-n /x` puts the file in a directory `higgsCombine` that does not exist
    let dir = Scratch::new("unwritable");
    let out = run_in(&dir, &["-M", "Significance", "-n", "/x"], "counting.txt");
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert_eq!(out.status.code(), Some(1));
    assert!(stderr.starts_with("combine: higgsCombine/x.Significance.mH120.root: "), "{stderr}");
    assert!(dir.files().is_empty());
}

/// `cardfit combine <args> card.txt` in a directory of its own that holds `text` as card.txt: the directory, and what
/// was printed on each stream.
fn run_text(test: &str, args: &[&str], text: &str) -> (Scratch, String, String) {
    let dir = Scratch::new(test);
    std::fs::write(dir.0.join("card.txt"), text).unwrap();
    let out = Command::new(env!("CARGO_BIN_EXE_cardfit")).arg("combine").args(args).arg("card.txt").current_dir(&dir.0).output().unwrap();
    let (stdout, stderr) = (String::from_utf8(out.stdout).unwrap(), String::from_utf8(out.stderr).unwrap());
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
    let f = dir.open("fitDiagnosticsTest.root");
    let get = |f: &RootFile<LocalFile>, b: &str| column(f, "tree_fit_sb", b)[0];
    let (r, err, lo, hi) = (get(&f, "r"), get(&f, "rErr"), get(&f, "rLoErr"), get(&f, "rHiErr"));
    for (got, combine) in [(r, 1.04416), (err, 1.10715), (lo, 1.03189), (hi, 1.19583)] {
        assert!((got / combine - 1.0).abs() < 5e-4, "{got} vs Combine's {combine}");
    }
    let last = column(&dir.open("higgsCombineTest.FitDiagnostics.mH120.root"), "limit", "limitErr");
    assert_eq!(last, [0.0, 0.0, 0.0, hi.max(lo).max(err)]);
    assert_eq!(column(&f, "tree_fit_b", "rErr"), [0.0]);

    let deficit = "imax *\njmax *\nkmax *\n---\nshapes * * FAKE\n---\nbin a b\nobservation 14 40\n---\nbin a a b b\nprocess sig bkg sig bkg\nprocess 0 1 0 1\nrate 6 20 3 45\n---\nlumi lnN 1.02 1.02 1.02 1.02\nbnorm lnN - 1.15 - 1.10\neff lnN 1.08 - 1.08 -\n";
    let (dir, stdout, _) = run_text("rerr-bound", &["-M", "FitDiagnostics"], deficit);
    let f = dir.open("fitDiagnosticsTest.root");
    let (r, err, lo, hi) = (get(&f, "r"), get(&f, "rErr"), get(&f, "rLoErr"), get(&f, "rHiErr"));
    assert_eq!((r, lo), (0.0, 0.0));
    assert!((err / 0.33969 - 1.0).abs() < 5e-4 && (hi / 0.30411 - 1.0).abs() < 5e-4, "{err} {hi}");
    assert_eq!(printed(&stdout, "Best fit r:"), format!("0  -0/+{}  (68% CL)", g(hi, 6)));
    let last = column(&dir.open("higgsCombineTest.FitDiagnostics.mH120.root"), "limit", "limitErr");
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
    let f = dir.open("fitDiagnosticsTest.root");
    let get = |b: &str| column(&f, "tree_fit_sb", b)[0];
    let (r, lo, hi) = (get("r"), get("rLoErr"), get("rHiErr"));
    assert!((3.5..=4.5).contains(&r), "{r}");
    assert!((r - lo - 2.21453).abs() < 1e-3 && (r + hi - 5.92348).abs() < 1e-3, "{r} -{lo} +{hi}");
    assert_eq!(printed(&stdout, "Best fit r:"), format!("{}  {}/+{}  (68% CL)", g(r, 6), g(-lo, 6), g(hi, 6)));
}

/// Combine's `total`, `total_signal` and `total_background` are sums made with `TH1::Add`, which adds the entries
/// too: a process's histogram has one entry per bin, and a sum as many times that as it has processes.
#[test]
fn fit_diagnostics_totals_count_the_entries_of_their_processes() {
    let (dir, _) = run("entries", &["-M", "FitDiagnostics", "--saveShapes"], "shape_plain.txt");
    let f = dir.open("fitDiagnosticsTest.root");
    for shapes in ["shapes_prefit", "shapes_fit_b", "shapes_fit_s"] {
        // A has sig, bkg and other; B's other has rate 0 and is left out
        for (channel, signals, backgrounds) in [("A", 1.0, 2.0), ("B", 1.0, 1.0)] {
            let entries = |h: &str| f.histogram_at(&format!("{shapes}/{channel}/{h}")).unwrap().entries;
            assert_eq!(entries("sig"), 5.0, "{shapes}/{channel}");
            assert_eq!(entries("bkg"), 5.0, "{shapes}/{channel}");
            assert_eq!(entries("total_signal"), 5.0 * signals, "{shapes}/{channel}");
            assert_eq!(entries("total_background"), 5.0 * backgrounds, "{shapes}/{channel}");
            assert_eq!(entries("total"), 5.0 * (signals + backgrounds), "{shapes}/{channel}");
        }
    }
}

/// A card without a shapes line has empty `shapes_*` directories, as Combine's file has: the run says so, and says
/// what makes each channel a shape of one bin. With that line the directories hold the channels.
#[test]
fn a_counting_card_says_why_its_shapes_are_empty() {
    let note = "a counting card (no shapes line)";
    let dir = Scratch::new("counting-note");
    let out = run_in(&dir, &["-M", "FitDiagnostics", "--saveShapes"], "counting.txt");
    let stderr = String::from_utf8_lossy(&out.stderr).into_owned();
    assert!(out.status.success() && stderr.contains(note) && stderr.contains("shapes * * FAKE"), "{stderr}");
    // not without --saveShapes
    let dir = Scratch::new("counting-no-note");
    let out = run_in(&dir, &["-M", "FitDiagnostics"], "counting.txt");
    assert!(out.status.success() && !String::from_utf8_lossy(&out.stderr).contains(note));

    let text = std::fs::read_to_string(card("counting.txt")).unwrap().replacen("---", "---\nshapes * * FAKE\n---", 1);
    let (dir, _, stderr) = run_text("counting-fake", &["-M", "FitDiagnostics", "--saveShapes"], &text);
    assert!(!stderr.contains(note), "{stderr}");
    let f = dir.open("fitDiagnosticsTest.root");
    for shapes in ["shapes_prefit", "shapes_fit_b", "shapes_fit_s"] {
        assert_eq!(key_names(&f, shapes), ["a", "b", "c"], "{shapes}");
        let h = f.histogram_at(&format!("{shapes}/a/bg1")).unwrap();
        assert_eq!((h.bins, h.x_min, h.x_max), (1, 0.0, 1.0));
    }
    // pre-fit, the card's rates
    assert_eq!(f.histogram_at("shapes_prefit/a/bg2").unwrap().values(), [6.0]);
}
