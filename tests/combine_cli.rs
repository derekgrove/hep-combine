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

/// A fit tree: one entry, the fixed columns (`nll_nll0` in the s+b fit only), then a double for each parameter's
/// global observable and value; returns the parameter names.
fn fit_tree(f: &RootFile<LocalFile>, name: &str, sb: bool) -> Vec<String> {
    let t = f.tree(name).unwrap();
    assert_eq!((t.title.as_str(), t.entries), (name, 1));
    let b = branches(f, name);
    let fixed = FIT_FIXED.len() + sb as usize;
    let mut want: Vec<(String, String)> = FIT_FIXED.iter().map(|(a, b)| (a.to_string(), b.to_string())).collect();
    if sb {
        want.push(("nll_nll0".into(), "TLeafD".into()));
    }
    assert_eq!(b[..fixed], want[..], "{name}");
    assert_eq!((b.len() - fixed) % 2, 0);
    let mut params = Vec::new();
    for pair in b[fixed..].chunks(2) {
        assert_eq!(pair[0].0, format!("{}_In", pair[1].0));
        assert_eq!((pair[0].1.as_str(), pair[1].1.as_str()), ("TLeafD", "TLeafD"));
        params.push(pair[1].0.clone());
    }
    assert_eq!(column(f, name, "fit_status"), [0.0], "{name} converged");
    assert_eq!(column(f, name, "numbadnll"), [0.0]);
    params
}

#[test]
fn fit_diagnostics_fit_trees_and_limit_rows() {
    let (dir, stdout) = run("fitdiagnostics", &["-M", "FitDiagnostics"], "shape_auto.txt");
    assert_eq!(dir.files(), ["fitDiagnosticsTest.root", "higgsCombineTest.FitDiagnostics.mH120.root"]);
    let f = dir.open("fitDiagnosticsTest.root");
    let names: Vec<&str> = f.keys().iter().map(|k| k.name.as_str()).collect();
    assert_eq!(names, ["tree_fit_b", "tree_fit_sb"]);
    let params = fit_tree(&f, "tree_fit_b", false);
    assert_eq!(fit_tree(&f, "tree_fit_sb", true), params);
    for p in ["lumi", "bnorm", "jes", "res", "prop_binA_bin0", "prop_binB_bin2"] {
        assert!(params.iter().any(|n| n == p), "{p} in {params:?}");
    }
    assert_eq!(column(&f, "tree_fit_b", "r"), [0.0]);
    let r = column(&f, "tree_fit_sb", "r")[0];
    let (lo, hi) = (column(&f, "tree_fit_sb", "rLoErr")[0], column(&f, "tree_fit_sb", "rHiErr")[0]);
    assert_eq!(printed(&stdout, "Best fit r:"), format!("{}  {}/+{}  (68% CL)", g(r, 6), g(-lo, 6), g(hi, 6)));
    assert!(column(&f, "tree_fit_sb", "nll_nll0")[0] <= 0.0);

    let (limit, toy, q) = limit_tree(&dir, "higgsCombineTest.FitDiagnostics.mH120.root", &[], 120.0, 123456.0);
    assert_eq!((toy, q), (vec![0.0; 4], f32s(&[0.5, 0.16, 0.84, -1.0])));
    assert_eq!(limit, [r, r - lo, r + hi, r]);

    // background only: no s+b tree, no rows
    let (dir, stdout) = run("fitdiagnostics-b", &["-M", "FitDiagnostics", "--skipSBFit"], "shape_auto.txt");
    assert!(stdout.contains("Done with the background-only fit"));
    let f = dir.open("fitDiagnosticsTest.root");
    assert_eq!(f.keys().iter().map(|k| k.name.as_str()).collect::<Vec<_>>(), ["tree_fit_b"]);
    fit_tree(&f, "tree_fit_b", false);
    let (limit, ..) = limit_tree(&dir, "higgsCombineTest.FitDiagnostics.mH120.root", &[], 120.0, 123456.0);
    assert!(limit.is_empty());
}

/// A histogram's name and (value, error) per bin.
type Hist = (String, Vec<[f64; 2]>);

/// What `shapes_*` should hold, from the library's own FitDiagnostics on the same model: per channel, (histogram,
/// [(value, error)] per bin), processes first in order, then the totals.
fn expected_shapes(model: &cardfit::Model, y: &cardfit::diagnostics::Yields) -> Vec<(String, Vec<Hist>)> {
    let mut channels: Vec<String> = Vec::new();
    for c in &model.channel_of {
        if !channels.contains(c) {
            channels.push(c.clone());
        }
    }
    channels
        .iter()
        .map(|ch| {
            let bins: Vec<usize> = (0..model.bins.len()).filter(|&j| model.channel_of[j] == *ch).collect();
            let mut procs: Vec<String> = Vec::new();
            for &j in &bins {
                for (p, _) in &y.bins[j].processes {
                    if !procs.contains(p) {
                        procs.push(p.clone());
                    }
                }
            }
            let mut hists: Vec<Hist> = procs
                .iter()
                .map(|p| (p.clone(), bins.iter().map(|&j| y.bins[j].processes.iter().find(|x| x.0 == *p).map_or([0.0; 2], |x| x.1)).collect()))
                .collect();
            hists.push(("total".into(), bins.iter().map(|&j| y.bins[j].total).collect()));
            hists.push(("total_background".into(), bins.iter().map(|&j| y.bins[j].total_background).collect()));
            hists.push(("total_signal".into(), bins.iter().map(|&j| y.bins[j].total_signal).collect()));
            (ch.clone(), hists)
        })
        .collect()
}

#[test]
fn fit_diagnostics_shapes_hold_the_yields_with_errors_only_when_asked() {
    for card_name in ["counting.txt", "shape_plain.txt"] {
        let (_, mut model) = cardfit::load(&card(card_name), "120", &cardfit::quiet).unwrap();
        let last = model.names.len() - 1;
        model.bounds[last] = (0.0, 20.0);
        model.initial[last] = model.initial[last].min(20.0);
        let diag = cardfit::diagnostics::fit_diagnostics_with(&model, 0, 123456, false, false, &cardfit::quiet).unwrap();
        let with_toys = cardfit::diagnostics::fit_diagnostics_with(&model, 2000, 123456, false, false, &cardfit::quiet).unwrap();
        for uncertainties in [false, true] {
            let mut args = vec!["-M", "FitDiagnostics", "--saveShapes"];
            if uncertainties {
                args.push("--saveWithUncertainties");
            }
            let (dir, _) = run(&format!("shapes-{card_name}-{uncertainties}"), &args, card_name);
            let f = dir.open("fitDiagnosticsTest.root");
            let top: Vec<(&str, &str)> = f.keys().iter().map(|k| (k.name.as_str(), k.class_name.as_str())).collect();
            assert_eq!(top[..2], [("tree_fit_b", "TTree"), ("tree_fit_sb", "TTree")]);
            assert_eq!(top[2..].iter().map(|k| k.0).collect::<Vec<_>>(), ["shapes_prefit", "shapes_fit_b", "shapes_fit_s"]);
            assert!(top[2..].iter().all(|k| k.1.starts_with("TDirectory")));
            let fit_s = diag.fit_s.as_ref().unwrap();
            let fit_s_toys = with_toys.fit_s.as_ref().unwrap();
            for (shapes, yields, toys) in [
                ("shapes_prefit", &diag.prefit, &with_toys.prefit),
                ("shapes_fit_b", &diag.fit_b.yields, &with_toys.fit_b.yields),
                ("shapes_fit_s", &fit_s.yields, &fit_s_toys.yields),
            ] {
                let want = expected_shapes(&model, yields);
                let errors = expected_shapes(&model, toys);
                let channels: Vec<String> = f.directory_keys_at(shapes).unwrap().iter().map(|k| k.name.clone()).collect();
                assert_eq!(channels, want.iter().map(|c| c.0.clone()).collect::<Vec<_>>(), "{card_name} {shapes}");
                for ((ch, hists), (_, err_hists)) in want.iter().zip(&errors) {
                    let keys = f.directory_keys_at(&format!("{shapes}/{ch}")).unwrap();
                    assert_eq!(keys.iter().map(|k| k.name.clone()).collect::<Vec<_>>(), hists.iter().map(|h| h.0.clone()).collect::<Vec<_>>());
                    for ((name, bins), (_, err_bins)) in hists.iter().zip(err_hists) {
                        let what = format!("{card_name} {shapes}/{ch}/{name} uncertainties={uncertainties}");
                        let h = f.histogram_at(&format!("{shapes}/{ch}/{name}")).unwrap();
                        let n = bins.len();
                        assert_eq!((h.class_name.as_str(), h.title.as_str(), h.bins, h.x_min, h.x_max), ("TH1F", name.as_str(), n, 0.0, n as f64), "{what}");
                        assert_eq!(h.entries, n as f64, "{what}");
                        let values: Vec<f64> = bins.iter().map(|b| b[0] as f32 as f64).collect();
                        assert_eq!(h.values(), values, "{what}");
                        assert_eq!(h.sumw2.len(), n + 2, "{what}: Sumw2 is always kept");
                        if uncertainties {
                            for (k, (e, want)) in h.errors().iter().zip(err_bins).enumerate() {
                                // the toys' sums may round differently from one run to the next in the last bits
                                assert!((e - want[1]).abs() <= 1e-9 * want[1], "{what} bin {k}: {e} vs {}", want[1]);
                            }
                        } else {
                            assert!(h.sumw2.iter().all(|&s| s == 0.0), "{what}: no errors without --saveWithUncertainties");
                        }
                    }
                    if !uncertainties {
                        continue;
                    }
                    let total = f.histogram_at(&format!("{shapes}/{ch}/total")).unwrap();
                    assert!(total.errors().iter().all(|&e| e > 0.0), "{card_name} {shapes}/{ch}: errors with --saveWithUncertainties");
                }
            }
        }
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
