//! `combine`'s command line on cardfit's machinery: the same flags, file names, trees and printed lines for the binned
//! methods. Run it as `cardfit combine ...`, or through a link named `combine`. A flag it does not know stops the run:
//! silently ignoring one could change the answer. The output files are written uncompressed with hep-root's writer
//! ([`hep_root::write`]), without ROOT.

use std::path::{Path, PathBuf};

use hep_root::write::{Axis, Column, Directory, Histogram, HistogramClass, Tree, WriteError};
use rayon::prelude::*;

use crate::fit::{fit, FitResult, Rng};
use crate::model::Model;
use crate::pyfmt::g;
use crate::roots::brentq;
use crate::stats::{self, norm_sf};

/// Flags that take a value and change nothing here, because this tool has no such knob (its fits run to full precision).
const IGNORED_WITH_VALUE: [&str; 13] = [
    "--cminDefaultMinimizerStrategy", "--cminDefaultMinimizerTolerance", "--cminDefaultMinimizerType", "--cminDefaultMinimizerAlgo",
    "--cminFallbackAlgo", "--X-rtd", "--rAbsAcc", "--rRelAcc", "--stepSize", "--robustFit", "--setRobustFitTolerance", "--setCrossingTolerance", "--verbose",
];
const IGNORED_FLAGS: [&str; 4] = ["--keepFailures", "--saveNLL", "--cminPreScan", "--saveNormalizations"];

#[derive(Default)]
struct Options {
    method: String,
    card: String,
    name: String,
    mass: String,
    toys: i64,
    seed: i32,
    expect_signal: f64,
    run: String,
    no_fit_asimov: bool,
    set: Vec<(String, f64)>,
    freeze: Vec<String>,
    ranges: Vec<(String, f64, f64)>,
    algo: String,
    points: usize,
    skip_sb: bool,
    skip_b: bool,
    save_shapes: bool,
    with_uncertainties: bool,
    shape_toys: usize,
    robust_hesse: bool,
    fixed_signal: Option<f64>,
    cl: f64,
    toys_frequentist: bool,
    deepest: bool,
    no_scan: bool,
}

fn pairs(text: &str) -> Result<Vec<(String, f64)>, String> {
    text.split(',')
        .map(|p| {
            let (k, v) = p.split_once('=').ok_or(format!("{p}: expected name=value"))?;
            Ok((k.to_string(), v.parse::<f64>().map_err(|_| format!("{p}: bad number"))?))
        })
        .collect()
}

fn parse(args: &[String]) -> Result<Options, String> {
    let mut o = Options { name: "Test".into(), mass: "120".into(), seed: 123456, expect_signal: 0.0, run: "both".into(), points: 50, shape_toys: 2000, cl: 0.95, ..Default::default() };
    let mut i = 0;
    let value = |i: &mut usize| -> Result<String, String> {
        *i += 1;
        args.get(*i).cloned().ok_or(format!("{} needs a value", args[*i - 1]))
    };
    while i < args.len() {
        let (flag, inline) = match args[i].split_once('=') {
            Some((f, v)) if f.starts_with('-') => (f.to_string(), Some(v.to_string())),
            _ => (args[i].clone(), None),
        };
        let val = |i: &mut usize| inline.clone().map(Ok).unwrap_or_else(|| value(i));
        match flag.as_str() {
            "-M" | "--method" => o.method = val(&mut i)?,
            "-d" | "--datacard" => o.card = val(&mut i)?,
            "-n" | "--name" => o.name = val(&mut i)?,
            "-m" | "--mass" => o.mass = val(&mut i)?,
            "-t" | "--toys" => o.toys = val(&mut i)?.parse().map_err(|_| "-t: not a number")?,
            "-s" | "--seed" => o.seed = val(&mut i)?.parse().map_err(|_| "-s: not a number")?,
            "-v" => {
                val(&mut i)?;
            }
            "-C" | "--cl" => o.cl = val(&mut i)?.parse().map_err(|_| "--cl: not a number")?,
            "--expectSignal" => o.expect_signal = val(&mut i)?.parse().map_err(|_| "--expectSignal: not a number")?,
            "--run" => o.run = val(&mut i)?,
            "--noFitAsimov" | "--bypassFrequentistFit" => o.no_fit_asimov = true,
            "--setParameters" => o.set.extend(pairs(&val(&mut i)?)?),
            "--freezeParameters" => o.freeze.extend(val(&mut i)?.split(',').map(String::from)),
            "--setParameterRanges" => {
                for part in val(&mut i)?.split(':') {
                    let (k, r) = part.split_once('=').ok_or("--setParameterRanges: name=lo,hi")?;
                    let (a, b) = r.split_once(',').ok_or("--setParameterRanges: name=lo,hi")?;
                    o.ranges.push((k.into(), a.parse().map_err(|_| "bad range")?, b.parse().map_err(|_| "bad range")?));
                }
            }
            "--rMin" => {
                let v: f64 = val(&mut i)?.parse().map_err(|_| "--rMin: not a number")?;
                if v != 0.0 {
                    return Err("--rMin other than 0: negative signal strengths are not supported yet".into());
                }
            }
            "--rMax" => {
                let v: f64 = val(&mut i)?.parse().map_err(|_| "--rMax: not a number")?;
                o.ranges.push(("r".into(), 0.0, v));
            }
            "--algo" | "--algorithm" => o.algo = val(&mut i)?,
            "--points" => o.points = val(&mut i)?.parse().map_err(|_| "--points: not a number")?,
            "--fixedSignalStrength" => o.fixed_signal = Some(val(&mut i)?.parse().map_err(|_| "not a number")?),
            "--skipSBFit" => o.skip_sb = true,
            "--skipBOnlyFit" => o.skip_b = true,
            "--saveShapes" => o.save_shapes = true,
            "--saveWithUncertainties" => o.with_uncertainties = true,
            "--numToysForShapes" => o.shape_toys = val(&mut i)?.parse().map_err(|_| "not a number")?,
            "--robustHesse" => o.robust_hesse = val(&mut i)? != "0",
            "--toysFrequentist" | "--toysFreq" => o.toys_frequentist = true,
            "--deepest" => o.deepest = true,
            "--noRunawayScan" => o.no_scan = true,
            f if IGNORED_WITH_VALUE.contains(&f) => {
                val(&mut i)?;
            }
            f if IGNORED_FLAGS.contains(&f) => {}
            f if f.starts_with('-') => return Err(format!("{f}: not supported; stopping rather than ignoring it")),
            _ if o.card.is_empty() => o.card = args[i].clone(),
            _ => return Err(format!("{}: unexpected argument", args[i])),
        }
        i += 1;
    }
    if o.card.is_empty() {
        return Err("no datacard: combine -M <method> card.txt".into());
    }
    if o.card.ends_with(".root") {
        return Err("a RooWorkspace cannot be read: give the text datacard".into());
    }
    if o.method.is_empty() {
        o.method = "AsymptoticLimits".into();
    }
    Ok(o)
}

/// Freeze parameters and apply `--setParameters`: frozen ones through equal bounds, which every fit respects.
fn prepared(model: &Model, o: &Options) -> Result<Model, String> {
    let mut m = model.clone();
    for (k, v) in &o.set {
        let at = m.names.iter().position(|n| n == k).ok_or(format!("--setParameters: no parameter {k}"))?;
        m.initial[at] = *v;
    }
    for k in &o.freeze {
        let at = m.names.iter().position(|n| n == k).ok_or(format!("--freezeParameters: no parameter {k}"))?;
        m.bounds[at] = (m.initial[at], m.initial[at]);
    }
    Ok(m)
}

fn file_name(o: &Options, method: &str) -> PathBuf {
    let seed = if o.toys > 0 || o.seed != 123456 { format!("{}.", o.seed) } else { String::new() };
    PathBuf::from(format!("higgsCombine{}.{method}.mH{}.{seed}root", o.name, o.mass))
}

fn preamble(o: &Options) {
    println!(" <<< Combine >>> ");
    println!(" <<< cardfit {}, Combine v11.1.0 command line >>>", env!("CARGO_PKG_VERSION"));
    println!(">>> Random number generator seed is {}", o.seed);
    println!(">>> Method used is {}", o.method);
}

fn mh(o: &Options) -> f64 {
    o.mass.parse().unwrap_or(120.0)
}

/// Combine's `limit` tree from its rows: (limit, limitErr, iToy, quantileExpected).
fn limit_tree(rows: &[(f64, f64, i32, f32)], mh: f64, seed: i32) -> Tree {
    let n = rows.len();
    Tree::new(
        "limit",
        vec![
            ("limit".into(), Column::F64(rows.iter().map(|r| r.0).collect())),
            ("limitErr".into(), Column::F64(rows.iter().map(|r| r.1).collect())),
            ("mh".into(), Column::F64(vec![mh; n])),
            ("syst".into(), Column::I32(vec![1; n])),
            ("iToy".into(), Column::I32(rows.iter().map(|r| r.2).collect())),
            ("iSeed".into(), Column::I32(vec![seed; n])),
            ("iChannel".into(), Column::I32(vec![0; n])),
            ("t_cpu".into(), Column::F32(vec![0.0; n])),
            ("t_real".into(), Column::F32(vec![0.0; n])),
            ("quantileExpected".into(), Column::F32(rows.iter().map(|r| r.3).collect())),
        ],
    )
}

/// A TH1F with the bins `values` and errors `errors` on [0, n] (`CMS_th1x`, as Combine's shapes directories), its
/// entries the number of bins and its statistics summed from the values as given.
fn th1f(name: &str, values: &[f64], errors: &[f64]) -> Histogram {
    let n = values.len();
    let err2: Vec<f64> = errors.iter().map(|e| e * e).collect();
    let mut h = Histogram::new(HistogramClass::TH1F, name, name, Axis::Fixed { bins: n, min: 0.0, max: n as f64 })
        .with_values(values)
        .with_variances(&err2);
    let (mut sx, mut sx2) = (0.0, 0.0);
    for (k, v) in values.iter().enumerate() {
        let c = k as f64 + 0.5;
        sx += v * c;
        sx2 += v * c * c;
    }
    h.entries = Some(n as f64);
    h.stats = Some(vec![values.iter().sum(), err2.iter().sum(), sx, sx2]);
    h
}

/// Write a file of `trees` and then the directories `dirs`, uncompressed, with hep-root's writer.
fn write(path: &Path, trees: Vec<Tree>, dirs: Vec<(&str, Result<Directory, WriteError>)>) -> Result<(), String> {
    let fail = |e: WriteError| match e {
        WriteError::Io(e) => e.to_string(), // already names the file
        e => format!("{}: {e}", path.display()),
    };
    let mut top = Directory::new();
    for t in trees {
        top.add_tree(t).map_err(fail)?;
    }
    for (name, d) in dirs {
        top.add_directory(name, d.map_err(fail)?).map_err(fail)?;
    }
    top.write_file(path, &hep_root::write::Options::default()).map_err(fail)
}

fn asymptotic(model: &Model, o: &Options) -> Result<(), String> {
    let observed = matches!(o.run.as_str(), "both" | "observed");
    let expected = matches!(o.run.as_str(), "both" | "blind" | "expected");
    if !matches!(o.run.as_str(), "both" | "observed" | "blind" | "expected") {
        return Err(format!("--run {}: expected both, observed, expected or blind", o.run));
    }
    let prefit = o.run == "blind" || o.no_fit_asimov;
    let l = stats::limits(model, o.cl, prefit, observed && o.run != "blind", &crate::quiet)?;
    println!("\n -- AsymptoticLimits ( CLs ) --");
    let mut rows = Vec::new();
    if let Some(v) = l.observed {
        println!("Observed Limit: r < {v:6.4}");
    }
    if expected {
        for (q, v) in [0.025f32, 0.16, 0.5, 0.84, 0.975].iter().zip(&l.expected) {
            println!("Expected {:4.1}%: r < {v:6.4}", q * 100.0);
            rows.push((*v, 0.0, 0, *q));
        }
    }
    if let Some(v) = l.observed {
        rows.push((v, 0.0, 0, -1.0));
    }
    write(&file_name(o, "AsymptoticLimits"), vec![limit_tree(&rows, mh(o), o.seed)], vec![])
}

fn significance(model: &Model, o: &Options) -> Result<(), String> {
    if o.toys > 0 {
        return Err("Significance with -t N (N > 0) is not supported yet".into());
    }
    let asimov = o.toys == -1;
    let s = stats::significance(model, asimov, o.expect_signal, &crate::quiet);
    println!("\n -- Significance -- ");
    println!("Significance: {}", g(s.significance, 6));
    let row = (s.significance, 0.0, if asimov { -1 } else { 0 }, -1.0);
    write(&file_name(o, "Significance"), vec![limit_tree(&[row], mh(o), o.seed)], vec![])
}

/// The data this run fits: the observed counts, or an Asimov dataset with `-t -1`.
fn dataset(model: &Model, o: &Options) -> Result<Model, String> {
    match o.toys {
        0 => Ok(model.clone()),
        -1 => Ok(stats::asimov_signal(model, o.expect_signal)),
        _ => Err(format!("{} with -t {}: not supported yet", o.method, o.toys)),
    }
}

/// Where the profile likelihood in r rises by 0.5 on either side of its minimum (r >= 0).
fn r_interval(model: &Model) -> Result<(f64, f64), String> {
    let mut p = stats::Profile::new(model);
    let best = p.best_r;
    let mut f = |r: f64| p.q(r) - 1.0;
    let lo = if best > 0.0 && f(0.0) > 0.0 { brentq(&mut f, 0.0, best, 1e-6, 1e-6, 100)? } else { 0.0 };
    let top = model.bounds[model.names.len() - 1].1;
    if best >= top {
        return Ok((best - lo, 0.0)); // at the range's end: nothing above it
    }
    let mut hi = ((best * 1.5).max(best + 0.5)).min(top);
    for _ in 0..60 {
        if f(hi) > 0.0 || hi >= top {
            break;
        }
        hi = (best + (hi - best) * 2.0).min(top);
    }
    if f(hi) <= 0.0 {
        return Ok((best - lo, top - best)); // no crossing inside the range: Combine reports the distance to its edge
    }
    let up = brentq(&mut f, best, hi, 1e-6, 1e-6, 100)?;
    Ok((best - lo, up - best))
}

/// One fit tree: the fit's status and every parameter with its global observable.
fn fit_tree(name: &str, model: &Model, r: &FitResult, nll0: f64, poi: (f64, f64, f64, f64), nll_ratio: Option<f64>) -> Tree {
    let mut b: Vec<(String, Column)> = vec![
        ("fit_status".into(), Column::I32(vec![if r.converged { 0 } else { -1 }])),
        ("r".into(), Column::F64(vec![poi.0])),
        ("rErr".into(), Column::F64(vec![poi.1])),
        ("rLoErr".into(), Column::F64(vec![poi.2])),
        ("rHiErr".into(), Column::F64(vec![poi.3])),
        ("numbadnll".into(), Column::I32(vec![0])),
        ("nll_min".into(), Column::F64(vec![r.nll - nll0])),
    ];
    if let Some(v) = nll_ratio {
        b.push(("nll_nll0".into(), Column::F64(vec![v])));
    }
    let last = model.names.len() - 1;
    for (k, n) in model.names.iter().enumerate().take(last) {
        b.push((format!("{n}_In"), Column::F64(vec![model.gobs[k]])));
        b.push((n.clone(), Column::F64(vec![r.point[k]])));
    }
    // the Barlow-Beeston parameters, at their best values for this fit
    let (_, x) = model.expected(&r.point);
    for j in 0..model.bins.len() {
        if model.bb[j] {
            let (bin, ch) = (&model.bins[j], &model.channel_of[j]);
            let i = if bin == ch { 0 } else { bin.rsplit("__b").next().and_then(|s| s.parse::<usize>().ok()).unwrap_or(1) - 1 };
            let n = format!("prop_bin{ch}_bin{i}");
            b.push((format!("{n}_In"), Column::F64(vec![model.bb_gobs[j]])));
            b.push((n, Column::F64(vec![x[j]])));
        }
    }
    Tree::new(name, b)
}

/// `shapes_*`: one directory per channel, each with its processes and totals as histograms.
fn shapes_dir(model: &Model, y: &crate::diagnostics::Yields, errors: bool) -> Result<Directory, WriteError> {
    let mut channels: Vec<String> = Vec::new();
    for c in &model.channel_of {
        if !channels.contains(c) {
            channels.push(c.clone());
        }
    }
    let mut top = Directory::new();
    for ch in &channels {
        let bins: Vec<usize> = (0..model.bins.len()).filter(|&j| model.channel_of[j] == *ch).collect();
        let hist = |h: &str, pick: &dyn Fn(usize) -> Option<[f64; 2]>| {
            let v: Vec<[f64; 2]> = bins.iter().map(|&j| pick(j).unwrap_or([0.0, 0.0])).collect();
            let values: Vec<f64> = v.iter().map(|a| a[0]).collect();
            let errs: Vec<f64> = v.iter().map(|a| if errors { a[1] } else { 0.0 }).collect();
            th1f(h, &values, &errs)
        };
        let per = &y.bins;
        let mut procs: Vec<String> = Vec::new();
        for &j in &bins {
            for (p, _) in &per[j].processes {
                if !procs.contains(p) {
                    procs.push(p.clone());
                }
            }
        }
        let dir = top.add_directory(ch, Directory::new())?;
        for p in &procs {
            dir.add_histogram(hist(p, &|j| per[j].processes.iter().find(|x| x.0 == *p).map(|x| x.1)))?;
        }
        dir.add_histogram(hist("total", &|j| Some(per[j].total)))?;
        dir.add_histogram(hist("total_background", &|j| Some(per[j].total_background)))?;
        dir.add_histogram(hist("total_signal", &|j| Some(per[j].total_signal)))?;
    }
    Ok(top)
}

/// Look for a deeper minimum far along each nuisance: with autoMCStats a bin's MC error grows with its process's rate, so
/// inflating a process can let the MC-stat parameters absorb the data, a second well no local fit reaches from the
/// start (or falls into, depending on its path). Returns the deepest point found below `best`, as (nuisance, value,
/// NLL gain, point). Only with autoMCStats, where it arises.
pub fn runaway_scan(model: &Model, fixed: &[(String, f64)], best: &FitResult) -> Option<(String, f64, f64, Vec<f64>)> {
    if !model.bb.iter().any(|&b| b) {
        return None;
    }
    let grid: Vec<f64> = [4.0, 6.0, 8.0, 10.0, 12.0, 14.0, 16.0, 18.0, 20.0].iter().flat_map(|v: &f64| [*v, -*v]).collect();
    let jobs: Vec<(usize, f64)> = (0..model.n_lnn).flat_map(|k| grid.iter().map(move |&v| (k, v))).collect();
    let found: Vec<(usize, f64, f64, Vec<f64>)> = jobs
        .par_iter()
        .filter_map(|&(k, v)| {
            let mut all = fixed.to_vec();
            all.push((model.names[k].clone(), v));
            let f = fit(model, &all, Some(&best.point), &crate::quiet).ok()?;
            (f.nll.is_finite() && f.nll < best.nll - 1e-3).then(|| (k, v, best.nll - f.nll, f.point))
        })
        .collect();
    found.into_iter().max_by(|a, b| a.2.total_cmp(&b.2)).map(|f| (model.names[f.0].clone(), f.1, f.2, f.3))
}

/// r's range in the fitting methods: Combine's default [0, 20], or `--rMax`. (Limits and significance widen it, as Combine does.)
fn with_r_range(model: &mut Model, o: &Options) {
    let last = model.names.len() - 1;
    let hi = o.ranges.iter().find(|r| r.0 == "r").map_or(20.0, |r| r.2);
    model.bounds[last] = (0.0, hi);
    model.initial[last] = model.initial[last].min(hi);
}

fn fit_diagnostics(model: &Model, o: &Options) -> Result<(), String> {
    let mut m = dataset(model, o)?;
    with_r_range(&mut m, o);
    let toys = if o.save_shapes && o.with_uncertainties { o.shape_toys } else { 0 };
    // the second well autoMCStats can open: always looked for and reported; --deepest fits from it
    let b_only = [(m.poi.clone(), 0.0)];
    let local = fit(&m, &b_only, None, &crate::quiet)?;
    let mut deep_start = None;
    let scan = if o.no_scan { None } else { runaway_scan(&m, &b_only, &local) };
    if let Some((name, value, gain, point)) = scan {
        println!("WARNING: a deeper background-only minimum exists: NLL lower by {} with {name} near {}.", g(gain, 5), g(value, 3));
        println!("         With autoMCStats a process's MC error grows with its rate, so an inflated process can absorb the data.");
        println!("         This fit stays in the minimum it reaches from the start; Combine's fit may reach either. See --deepest.");
        if o.deepest {
            deep_start = Some(point);
        }
    }
    let nominal_model = m.clone();
    if let Some(p) = deep_start {
        m.initial = p;
    }
    let mut diag = crate::diagnostics::fit_diagnostics_with(&m, toys, o.seed as u64, o.skip_sb, o.robust_hesse, &crate::quiet)?;
    if o.deepest {
        // pre-fit means the card's nominal point, wherever the fit started
        diag.prefit = crate::diagnostics::fit_diagnostics_with(&nominal_model, toys, o.seed as u64, true, false, &crate::quiet)?.prefit;
    }
    let m = nominal_model;
    let nll0 = m.nll_prefit(&m.nominal(0.0));
    let fb = &diag.fit_b.result;
    let mut trees = vec![fit_tree("tree_fit_b", &m, fb, nll0, (0.0, 0.0, 0.0, 0.0), None)];
    println!("\n --- FitDiagnostics ---");
    let toy = if o.toys == -1 { -1 } else { 0 };
    let mut rows = Vec::new();
    if let Some(fs) = &diag.fit_s {
        let last = m.names.len() - 1;
        let r_hat = fs.result.point[last];
        let r_err = fs.result.names.iter().position(|n| *n == m.poi).map_or(0.0, |i| fs.result.errors[i]);
        let (lo, hi) = r_interval(&m)?;
        println!("Best fit r: {}  {}/+{}  (68% CL)", g(r_hat, 6), g(-lo, 6), g(hi, 6));
        trees.push(fit_tree("tree_fit_sb", &m, &fs.result, nll0, (r_hat, r_err, lo, hi), Some(fs.result.nll - fb.nll)));
        rows.push((r_hat, 0.0, toy, 0.5f32));
        rows.push((r_hat - lo, 0.0, toy, 0.16));
        rows.push((r_hat + hi, 0.0, toy, 0.84));
        rows.push((r_hat, hi.max(lo).max(r_err), toy, -1.0));
    } else {
        println!("Done with the background-only fit (r = 0)");
    }
    let mut dirs = Vec::new();
    if o.save_shapes {
        dirs.push(("shapes_prefit", shapes_dir(&m, &diag.prefit, o.with_uncertainties)));
        dirs.push(("shapes_fit_b", shapes_dir(&m, &diag.fit_b.yields, o.with_uncertainties)));
        if let Some(fs) = &diag.fit_s {
            dirs.push(("shapes_fit_s", shapes_dir(&m, &fs.yields, o.with_uncertainties)));
        }
    }
    write(&PathBuf::from(format!("fitDiagnostics{}.root", o.name)), trees, dirs)?;
    write(&file_name(o, "FitDiagnostics"), vec![limit_tree(&rows, mh(o), o.seed)], vec![])
}

fn mdf_tree(rows: &[(f32, f32, f32)], o: &Options, toy: i32) -> Tree {
    let base: Vec<(f64, f64, i32, f32)> = rows.iter().map(|r| (0.0, 0.0, toy, r.2)).collect();
    let mut t = limit_tree(&base, mh(o), o.seed);
    t.columns.push(("r".into(), Column::F32(rows.iter().map(|r| r.0).collect())));
    t.columns.push(("deltaNLL".into(), Column::F32(rows.iter().map(|r| r.1).collect())));
    t
}

fn multidimfit(model: &Model, o: &Options) -> Result<(), String> {
    let m = dataset(model, o)?;
    let toy = if o.toys == -1 { -1 } else { 0 };
    let mut p = stats::Profile::new(&m);
    let best = p.best_r;
    let mut rows = vec![(best as f32, 0.0f32, -1.0f32)];
    match if o.algo.is_empty() { "none" } else { o.algo.as_str() } {
        "none" => {}
        "singles" => {
            let (lo, hi) = r_interval(&m)?;
            println!("\n --- MultiDimFit ---\nbest fit parameter values and profile-likelihood uncertainties: ");
            println!("   r :    {:+.3}   {:.3}/{:+.3} (68%)", best, -lo, hi);
            rows.push(((best - lo) as f32, 0.0, -0.32));
            rows.push(((best + hi) as f32, 0.0, 0.32));
        }
        "grid" => {
            let (a, b) = o.ranges.iter().find(|r| r.0 == "r").map_or((0.0, 20.0), |r| (r.1, r.2));
            for i in 0..o.points {
                let x = a + (i as f64 + 0.5) * (b - a) / o.points as f64;
                let d = 0.5 * p.q(x);
                rows.push((x as f32, d as f32, (2.0 * norm_sf((2.0 * d).max(0.0).sqrt())) as f32));
            }
        }
        other => return Err(format!("MultiDimFit --algo {other}: not supported yet (none, singles, grid)")),
    }
    write(&file_name(o, "MultiDimFit"), vec![mdf_tree(&rows, o, toy)], vec![])
}

/// The saturated test statistic of a dataset.
fn saturated(m: &Model, fixed: &[(String, f64)]) -> Result<f64, String> {
    let f = fit(m, fixed, None, &crate::quiet)?;
    let sat: f64 = m.n_obs.iter().map(|&n| if n > 0.0 { n - n * n.ln() } else { 0.0 }).sum();
    let constraints: f64 = m.poisson.iter().map(|&k| {
        let g = m.gobs[k];
        if g > 0.0 { g - g * g.ln() } else { 0.0 }
    }).sum();
    Ok(2.0 * (f.nll - sat - constraints))
}

/// A Poisson draw (inversion below 30, the normal approximation with continuity above is not exact: PTRS there).
fn poisson(rng: &mut Rng, mu: f64) -> f64 {
    if mu <= 0.0 {
        return 0.0;
    }
    if mu < 30.0 {
        let limit = (-mu).exp();
        let (mut k, mut p) = (0.0, rng.uniform());
        while p > limit {
            k += 1.0;
            p *= rng.uniform();
        }
        return k;
    }
    // Hörmann's PTRS
    let b = 0.931 + 2.53 * mu.sqrt();
    let a = -0.059 + 0.02483 * b;
    let inv = 1.1239 + 1.1328 / (b - 3.4);
    let v_r = 0.9277 - 3.6224 / (b - 2.0);
    loop {
        let u = rng.uniform() - 0.5;
        let v = rng.uniform();
        let us = 0.5 - u.abs();
        let k = ((2.0 * a / us + b) * u + mu + 0.43).floor();
        if us >= 0.07 && v <= v_r {
            return k;
        }
        if k < 0.0 || (us < 0.013 && v > us) {
            continue;
        }
        let lhs = v.ln() + inv.ln() - (a / (us * us) + b).ln();
        if lhs <= -mu + k * mu.ln() - statrs::function::gamma::ln_gamma(k + 1.0) {
            return k;
        }
    }
}

fn goodness_of_fit(model: &Model, o: &Options) -> Result<(), String> {
    if o.algo != "saturated" {
        return Err(format!("GoodnessOfFit --algo {:?}: only saturated is supported yet", o.algo));
    }
    let fixed: Vec<(String, f64)> = o.fixed_signal.map(|r| vec![(model.poi.clone(), r)]).unwrap_or_default();
    if o.toys == 0 {
        let t = saturated(model, &fixed)?;
        println!("\n --- GoodnessOfFit --- ");
        println!("Best fit test statistic: {}", g(t, 6));
        return write(&file_name(o, "GoodnessOfFit"), vec![limit_tree(&[(t, 0.0, 0, -1.0)], mh(o), o.seed)], vec![]);
    }
    if o.toys < 0 {
        return Err("GoodnessOfFit -t -1 is not meaningful".into());
    }
    if !o.toys_frequentist {
        return Err("GoodnessOfFit toys: use --toysFrequentist, as Combine's documentation requires for the saturated test".into());
    }
    // frequentist toys around the fit to data; every toy has its own stream, so the result does not depend on threads
    let base = fit(model, &fixed, None, &crate::quiet)?;
    let (mu, _) = model.expected(&base.point);
    let rows: Vec<Option<(f64, f64, i32, f32)>> = (0..o.toys)
        .into_par_iter()
        .map(|i| {
            let mut rng = Rng::new((o.seed as u64) << 20 ^ (i as u64 + 1));
            let n: Vec<f64> = mu.iter().map(|&v| poisson(&mut rng, v)).collect();
            let mut gobs = model.gobs.clone();
            for c in &model.constraints {
                gobs[c.index] = base.point[c.index] + rng.normal(0.0, 0.5 * (c.sigma_down + c.sigma_up));
            }
            for &k in &model.poisson {
                gobs[k] = poisson(&mut rng, base.point[k]);
            }
            let bb: Vec<f64> = model.bb.iter().map(|&on| if on { rng.normal(0.0, 1.0) } else { 0.0 }).collect();
            let toy = model.with_data(Some(n), Some(gobs), Some(bb));
            saturated(&toy, &fixed).ok().map(|t| (t, 0.0, i as i32 + 1, -1.0f32))
        })
        .collect();
    let rows: Vec<_> = rows.into_iter().flatten().collect();
    let values: Vec<f64> = rows.iter().map(|r| r.0).collect();
    println!("\n --- GoodnessOfFit --- ");
    println!("{} toys; mean test statistic {}", values.len(), g(values.iter().sum::<f64>() / values.len().max(1) as f64, 6));
    write(&file_name(o, "GoodnessOfFit"), vec![limit_tree(&rows, mh(o), o.seed)], vec![])
}

/// Run a `combine` command line; returns the exit code.
pub fn main(args: &[String]) -> Result<u8, String> {
    let o = parse(args)?;
    preamble(&o);
    let (_, model) = crate::load(&o.card, &o.mass, &crate::quiet)?;
    let model = prepared(&model, &o)?;
    match o.method.as_str() {
        "AsymptoticLimits" => asymptotic(&model, &o)?,
        "Significance" | "ProfileLikelihood" => significance(&model, &o)?,
        "FitDiagnostics" | "MaxLikelihoodFit" => fit_diagnostics(&model, &o)?,
        "MultiDimFit" => multidimfit(&model, &o)?,
        "GoodnessOfFit" => goodness_of_fit(&model, &o)?,
        other => return Err(format!("-M {other}: not supported yet")),
    }
    Ok(0)
}
