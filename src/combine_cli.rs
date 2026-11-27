//! `combine`'s command line on cardfit's machinery: the same flags, file names, trees and printed lines for the binned
//! methods. Run it as `cardfit combine ...`, or through a link named `combine`. A flag it does not know stops the run:
//! silently ignoring one could change the answer. The output files are written uncompressed with hep-root's writer
//! ([`hep_root::write`]), without ROOT.

use std::path::{Path, PathBuf};

use hep_root::write::{Axis, Column, Directory, Graph, Histogram, HistogramClass, Tree, WriteError};
use rayon::prelude::*;

use crate::fit::{fit, FitResult, Rng};
use crate::datacard::Datacard;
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
/// entries the number of bins and its statistics summed from the values as given; titled as Combine titles it, with
/// its x axis named after the observable.
fn th1f(name: &str, title: &str, x_title: &str, values: &[f64], errors: &[f64]) -> Histogram {
    let n = values.len();
    let err2: Vec<f64> = errors.iter().map(|e| e * e).collect();
    let mut h = Histogram::new(HistogramClass::TH1F, name, title, Axis::Fixed { bins: n, min: 0.0, max: n as f64 })
        .with_values(values)
        .with_variances(&err2);
    h.x_title = x_title.into();
    h.y_title = "Events / ( 1 )".into();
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

/// Named directories to write.
type Dirs<'a> = Vec<(&'a str, Result<Directory, WriteError>)>;

/// Write a file of the directories `dirs` and then the `trees`, in that order, uncompressed, with hep-root's writer.
fn write(path: &Path, dirs: Dirs, trees: Vec<Tree>) -> Result<(), String> {
    let fail = |e: WriteError| match e {
        WriteError::Io(e) => e.to_string(), // already names the file
        e => format!("{}: {e}", path.display()),
    };
    let mut top = Directory::new();
    for (name, d) in dirs {
        top.add_directory(name, d.map_err(fail)?).map_err(fail)?;
    }
    for t in trees {
        top.add_tree(t).map_err(fail)?;
    }
    top.write_file(path, &hep_root::write::Options::default()).map_err(fail)
}

/// A result file, laid out as Combine's: the `toys` directory (empty: cardfit saves no toys, and stops on
/// `--saveToys`), then the `limit` tree.
fn write_result(path: &Path, limit: Tree) -> Result<(), String> {
    write(path, vec![("toys", Ok(Directory::new()))], vec![limit])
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
    write_result(&file_name(o, "AsymptoticLimits"), limit_tree(&rows, mh(o), o.seed))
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
    write_result(&file_name(o, "Significance"), limit_tree(&[row], mh(o), o.seed))
}

/// The data this run fits: the observed counts, or an Asimov dataset with `-t -1`.
fn dataset(model: &Model, o: &Options) -> Result<Model, String> {
    match o.toys {
        0 => Ok(model.clone()),
        -1 => Ok(stats::asimov_signal(model, o.expect_signal)),
        _ => Err(format!("{} with -t {}: not supported yet", o.method, o.toys)),
    }
}

/// Where the profile likelihood in r rises by 0.5 on either side of its minimum (r >= 0), as distances from `r_hat`,
/// the best fit they are quoted with. The crossings are looked for from the profile's own best fit, which is another
/// r than `r_hat` when the likelihood is flat between them (two parameters that scale the same yield, one of them
/// in a range): the distances are then those of the same two crossings.
fn r_interval(model: &Model, r_hat: f64) -> Result<(f64, f64), String> {
    let mut p = stats::Profile::new(model);
    let best = p.best_r;
    let below = |x: f64| (r_hat - x).max(0.0);
    let above = |x: f64| (x - r_hat).max(0.0);
    let mut f = |r: f64| p.q(r) - 1.0;
    let lo = if best > 0.0 && f(0.0) > 0.0 { brentq(&mut f, 0.0, best, 1e-6, 1e-6, 100)? } else { 0.0 };
    let top = model.bounds[model.names.len() - 1].1;
    if best >= top {
        return Ok((below(lo), 0.0)); // at the range's end: nothing above it
    }
    let mut hi = ((best * 1.5).max(best + 0.5)).min(top);
    for _ in 0..60 {
        if f(hi) > 0.0 || hi >= top {
            break;
        }
        hi = (best + (hi - best) * 2.0).min(top);
    }
    if f(hi) <= 0.0 {
        return Ok((below(lo), above(top))); // no crossing inside the range: Combine reports the distance to its edge
    }
    let up = brentq(&mut f, best, hi, 1e-6, 1e-6, 100)?;
    Ok((below(lo), above(up)))
}

/// A nuisance parameter of Combine's trees: the model's parameter, or the Barlow-Beeston-lite parameter of a bin.
#[derive(Debug, Clone, Copy)]
enum Param {
    Model(usize),
    Bin(usize),
}

/// One nuisance of Combine's trees: its name, where its value is, and whether it has a global observable.
struct Nuisance {
    name: String,
    param: Param,
    constrained: bool,
}

/// Whether Combine keeps the card's cell `c`: its rate is not 0 (a gmN factor on it makes it 1e-6, so it stays).
fn live(card: &Datacard, c: usize) -> bool {
    card.rates[c] != 0.0 || card.gammas.iter().any(|g| g.alphas.iter().any(|&(k, a)| k == c && a != 0.0))
}

/// The nuisance parameters of Combine's trees, in its order: the card's systematic lines in the card's order, without
/// those that act on no process of non-zero rate (`DatacardParser.py` drops them), rateParams not among them; then
/// the autoMCStats parameters bin by bin, the per-process ones of a bin in the order of its processes. `card` is the
/// card as written, `m` the model of the run.
fn tree_nuisances(card: &Datacard, m: &Model) -> Vec<Nuisance> {
    let mut out = Vec::new();
    for name in &card.systematics {
        let param_line = card.params.iter().any(|p| p.name == *name);
        let ln = card.lognormals.iter().find(|l| l.name == *name);
        let shape = card.shape_systs.iter().find(|s| s.name == *name);
        let effect = param_line
            || ln.is_some_and(|l| l.effects.iter().any(|e| live(card, e.cell)))
            || shape.is_some_and(|s| s.scales.iter().any(|&(c, _)| live(card, c)))
            || card.gammas.iter().any(|g| g.name == *name && !g.alphas.is_empty());
        let Some(k) = m.names.iter().position(|n| n == name) else { continue };
        if !effect {
            continue;
        }
        let flat = ln.is_some_and(|l| l.flat) || shape.is_some_and(|s| s.kind == "shapeU");
        out.push(Nuisance { name: name.clone(), param: Param::Model(k), constrained: param_line || !flat });
    }
    for j in 0..m.bins.len() {
        if m.bb[j] {
            let (bin, ch) = (&m.bins[j], &m.channel_of[j]);
            let i = if bin == ch { 0 } else { bin.rsplit("__b").next().and_then(|s| s.parse::<usize>().ok()).unwrap_or(1) - 1 };
            out.push(Nuisance { name: format!("prop_bin{ch}_bin{i}"), param: Param::Bin(j), constrained: true });
        }
        for st in m.cell_stats.iter().filter(|st| m.cell_bin[st.cell] == j) {
            out.push(Nuisance { name: m.names[st.param].clone(), param: Param::Model(st.param), constrained: true });
        }
    }
    out
}

/// The nuisance branches of a tree, as Combine lays them out: every global observable (`<name>_In`), then every
/// nuisance, from the parameter values `point` and the Barlow-Beeston-lite values `x`; `None`: a fit that did not run,
/// whose branches Combine leaves at -999.
fn nuisance_columns(nuisances: &[Nuisance], m: &Model, values: Option<(&[f64], &[f64])>) -> Vec<(String, Column)> {
    let mut b: Vec<(String, Column)> = Vec::new();
    for n in nuisances.iter().filter(|n| n.constrained) {
        let g = match (values, n.param) {
            (None, _) => -999.0,
            (_, Param::Model(k)) => m.gobs[k],
            (_, Param::Bin(j)) => m.bb_gobs[j],
        };
        b.push((format!("{}_In", n.name), Column::F64(vec![g])));
    }
    for n in nuisances {
        let v = match (values, n.param) {
            (None, _) => -999.0,
            (Some((point, _)), Param::Model(k)) => point[k],
            (Some((_, x)), Param::Bin(j)) => x[j],
        };
        b.push((n.name.clone(), Column::F64(vec![v])));
    }
    b
}

/// The header of a fit tree: fit_status, r, rErr, rLoErr, rHiErr, numbadnll, nll_min and (s+b) nll_nll0.
fn fit_header(status: i32, poi: (f64, f64, f64, f64), numbadnll: i32, nll_min: f64, nll_ratio: Option<f64>) -> Vec<(String, Column)> {
    let mut b: Vec<(String, Column)> = vec![
        ("fit_status".into(), Column::I32(vec![status])),
        ("r".into(), Column::F64(vec![poi.0])),
        ("rErr".into(), Column::F64(vec![poi.1])),
        ("rLoErr".into(), Column::F64(vec![poi.2])),
        ("rHiErr".into(), Column::F64(vec![poi.3])),
        ("numbadnll".into(), Column::I32(vec![numbadnll])),
        ("nll_min".into(), Column::F64(vec![nll_min])),
    ];
    if let Some(v) = nll_ratio {
        b.push(("nll_nll0".into(), Column::F64(vec![v])));
    }
    b
}

/// The error Minuit gives a parameter it keeps in `[lo, hi]`, which Combine writes as `rErr` (the `RooRealVar`'s error
/// after the fit). Minuit fits an angle, `value = lo + (hi - lo) (sin(angle) + 1) / 2`, and gives half the distance
/// between the values one standard deviation of the angle either side, the upper side counting as the whole range
/// above one radian (`MnUserTransformation::Int2extError`). Off the limits the angle's standard deviation is the
/// parameter's, `sigma`, over the slope of the transformation. On a limit that slope is 0, and the angle's variance
/// comes from the slope of the NLL in the parameter, `slope`: 2 / (|slope| (hi - lo)).
fn minuit_error(value: f64, (lo, hi): (f64, f64), sigma: f64, slope: Option<f64>) -> f64 {
    let range = hi - lo;
    if !range.is_finite() {
        return sigma;
    }
    let angle = (2.0 * (value - lo) / range - 1.0).clamp(-1.0, 1.0).asin();
    let at = |a: f64| lo + 0.5 * range * (a.sin() + 1.0);
    let step = match slope {
        Some(g) => (2.0 / (g.abs() * range)).sqrt(),
        None => sigma / (0.5 * range * angle.cos()),
    };
    if !step.is_finite() {
        return range;
    }
    let up = if step > 1.0 { range } else { (at(angle + step) - value).abs() };
    0.5 * (up + (at(angle - step) - value).abs())
}

/// One fit tree: the fit's status and every nuisance with its global observable.
fn fit_tree(name: &str, model: &Model, nuisances: &[Nuisance], r: &FitResult, nll0: f64, poi: (f64, f64, f64, f64), nll_ratio: Option<f64>) -> Tree {
    let mut b = fit_header(if r.converged { 0 } else { -1 }, poi, 0, r.nll - nll0, nll_ratio);
    // the Barlow-Beeston parameters, at their best values for this fit
    let (_, x) = model.expected(&r.point);
    b.extend(nuisance_columns(nuisances, model, Some((&r.point, &x))));
    Tree::new(name, b)
}

/// The tree of a fit skipped (`--skipBOnlyFit`, `--skipSBFit`), filled as Combine fills it: status, numbadnll and
/// nll_min -1, r at its value for that fit, its errors 0, every nuisance and global observable -999.
fn skipped_tree(name: &str, model: &Model, nuisances: &[Nuisance], r: f64, nll_ratio: Option<f64>) -> Tree {
    let mut b = fit_header(-1, (r, 0.0, 0.0, 0.0), -1, -1.0, nll_ratio);
    b.extend(nuisance_columns(nuisances, model, None));
    Tree::new(name, b)
}

/// A channel of the shapes directories, as Combine lays it out.
struct ShapeChannel {
    name: String,
    /// The model's bins of this channel, in order.
    bins: Vec<usize>,
    /// Its processes of non-zero rate, in the order of their normalisations' names (`n_exp_bin<ch>_proc_<p>`, or
    /// `n_exp_final_bin<ch>_proc_<p>` when a shape systematic changes the process's normalisation), each with whether
    /// it is a signal.
    processes: Vec<(String, bool)>,
    /// Bins written: a channel of histograms has as many as the widest (Combine pads the others with empty bins), a
    /// counting channel one.
    width: usize,
    /// The observable: `CMS_th1x`, or `CMS_fakeObs` for a counting channel.
    observable: &'static str,
    /// Whether the bins it is padded with hold 1e-9 of each process's rate: a channel of histograms without
    /// autoMCStats, whose processes are `FastVerticalInterpHistPdf2`s; their `setActiveBins` raises the bins beyond the
    /// channel's own to 1e-9 of the normalised template (`CropUnderflows(1e-9, false)`). With autoMCStats
    /// (`CMSHistFunc`) they are 0.
    floor: bool,
    /// The smallest name of its processes' normalisations: Combine makes the directories in that order.
    first: String,
}

/// The channels of the shapes directories: what Combine's `getShapesAndNorms` finds in the workspace text2workspace
/// makes of the card as written (`card`), on the model `m`. A process whose rate is 0 is not in it (`ShapeTools.py`
/// leaves it out of the channel's pdf), nor a channel's `total_signal` when no signal is left.
fn shape_channels(card: &Datacard, m: &Model) -> Vec<ShapeChannel> {
    let mut channels = Vec::new();
    // A card without a shapes line is a counting experiment, whose channel pdfs depend on no observable: Combine
    // leaves the directories empty (a card with `shapes * * FAKE` has one-bin channels, written below).
    if card.shapes.is_empty() {
        return channels;
    }
    for ch in &card.bins {
        let bins: Vec<usize> = (0..m.bins.len()).filter(|&j| m.channel_of[j] == *ch).collect();
        let mut named: Vec<(String, String, bool)> = Vec::new();
        let mut histograms = false;
        for (c, (b, p)) in card.cells.iter().enumerate() {
            if b != ch || !live(card, c) {
                continue;
            }
            histograms |= crate::shapes::rule(card, p, ch).is_some_and(|l| l.file != "FAKE");
            // the model's cells of this process in this channel
            let cells: Vec<usize> = (0..m.cells.len()).filter(|&i| m.cells[i].1 == *p && m.channel_of[m.cell_bin[i]] == *ch).collect();
            // a shape systematic that changes the normalisation adds a factor, and the coefficient becomes n_exp_final_
            let extra_norm = m.templates.iter().any(|t| {
                t.cells.iter().any(|c| cells.contains(c))
                    && t.morphs.iter().any(|mo| {
                        m.lnn_names.iter().position(|n| *n == mo.name).is_some_and(|k| m.lnn[k].cells.iter().any(|&c| cells.contains(&(c as usize))))
                    })
            });
            let coefficient = format!("n_exp_{}bin{ch}_proc_{p}", if extra_norm { "final_" } else { "" });
            named.push((coefficient, p.clone(), card.signals.contains(p)));
        }
        if named.is_empty() {
            continue;
        }
        named.sort();
        channels.push(ShapeChannel {
            name: ch.clone(),
            first: named[0].0.clone(),
            processes: named.into_iter().map(|(_, p, s)| (p, s)).collect(),
            width: bins.len(),
            bins,
            observable: if histograms { "CMS_th1x" } else { "CMS_fakeObs" },
            floor: histograms && !card.auto_mc_stats.iter().any(|a| crate::datacard::matches(&a.channel, ch)),
        });
    }
    let widest = channels.iter().filter(|c| c.observable == "CMS_th1x").map(|c| c.width).max().unwrap_or(1);
    for c in &mut channels {
        if c.observable == "CMS_th1x" {
            c.width = widest;
        }
    }
    channels.sort_by(|a, b| a.first.cmp(&b.first));
    channels
}

/// Combine's data graph of a channel (`utils::makeDataGraph`): the observed counts (held in a TH1F, so rounded to
/// float) at the bin centres, x errors of half a bin, and ROOT's Poisson errors of the rounded counts.
fn data_graph(title: &str, counts: &[f64]) -> Graph {
    let y: Vec<f64> = counts.iter().map(|&v| v as f32 as f64).collect();
    let (lo, hi): (Vec<f64>, Vec<f64>) = crate::root_math::poisson_errors(&y).into_iter().unzip();
    let x: Vec<f64> = (0..y.len()).map(|k| k as f64 + 0.5).collect();
    let half = vec![0.5; y.len()];
    Graph::with_asymmetric_errors("data", title, x, y, half.clone(), half, lo, hi)
}

/// `shapes_*`: one directory per channel, each with the data graph, its processes and totals as histograms, and the
/// covariance of the total's bins, as Combine writes them (the errors and the covariance 0 without uncertainties, as
/// Combine's).
fn shapes_dir(model: &Model, channels: &[ShapeChannel], y: &crate::diagnostics::Yields, errors: bool) -> Result<Directory, WriteError> {
    let mut top = Directory::new();
    for ch in channels {
        let (name, w) = (&ch.name, ch.width);
        let padded = |v: Vec<f64>, fill: f64| -> Vec<f64> { (0..w).map(|k| v.get(k).copied().unwrap_or(fill)).collect() };
        let per = &y.bins;
        let value = |p: &str, j: usize| per[j].processes.iter().find(|x| x.0 == p).map(|x| x.1);
        // what a padded bin holds: 1e-9 of the process's rate in the channel (the errors there, about 1e-9 of the
        // rate's, are not written), and the sums of those in the totals'
        let fill = |p: &str| if ch.floor { 1e-9 * ch.bins.iter().map(|&j| value(p, j).map_or(0.0, |v| v[0])).sum::<f64>() } else { 0.0 };
        let fills = |signal: Option<bool>| ch.processes.iter().filter(|q| signal.is_none_or(|s| q.1 == s)).map(|q| fill(&q.0)).sum::<f64>();
        let hist = |h: &str, title: String, fill: f64, pick: &dyn Fn(usize) -> Option<[f64; 2]>| {
            let v: Vec<[f64; 2]> = ch.bins.iter().map(|&j| pick(j).unwrap_or([0.0, 0.0])).collect();
            let values = padded(v.iter().map(|a| a[0]).collect(), fill);
            let errs = padded(v.iter().map(|a| if errors { a[1] } else { 0.0 }).collect(), 0.0);
            th1f(h, &title, ch.observable, &values, &errs)
        };
        let dir = top.add_directory(name, Directory::new())?;
        let counts = padded(ch.bins.iter().map(|&j| model.n_obs[j]).collect(), 0.0);
        // titled after the channel's first process, as Combine's is
        dir.add_graph(data_graph(&format!("{} in {name}", ch.processes[0].0), &counts))?;
        for (p, _) in &ch.processes {
            dir.add_histogram(hist(p, format!("{p} in {name}"), fill(p), &|j| value(p, j)))?;
        }
        // a total is the sum of its processes' histograms (`TH1::Add`), so it has the entries of them all
        let total = |h: &str, title: String, signal: Option<bool>, pick: &dyn Fn(usize) -> Option<[f64; 2]>| {
            let mut sum = hist(h, title, fills(signal), pick);
            sum.entries = Some((w * ch.processes.iter().filter(|q| signal.is_none_or(|s| q.1 == s)).count()) as f64);
            sum
        };
        dir.add_histogram(total("total", format!("Total signal+background in {name}"), None, &|j| Some(per[j].total)))?;
        if ch.processes.iter().any(|p| p.1) {
            dir.add_histogram(total("total_signal", format!("Total signal in {name}"), Some(true), &|j| Some(per[j].total_signal)))?;
        }
        if ch.processes.iter().any(|p| !p.1) {
            dir.add_histogram(total("total_background", format!("Total background in {name}"), Some(false), &|j| Some(per[j].total_background)))?;
        }
        // cell (a, b): the covariance of bins a and b, x fastest as the writer takes the cells (the matrix is symmetric)
        let mut cov = vec![0.0; w * w];
        if errors {
            for (a, &j) in ch.bins.iter().enumerate() {
                for (b, v) in y.total_covariance[j].iter().enumerate() {
                    cov[b * w + a] = *v;
                }
            }
        }
        let axis = Axis::Fixed { bins: w, min: 0.0, max: w as f64 };
        let mut h = Histogram::new_2d(HistogramClass::TH2F, "total_covar", "Covariance signal+background", axis.clone(), axis).with_values(&cov);
        h.x_title = "Bin number".into();
        h.y_title = "Bin number".into();
        h.z_title = "covar (Events / ( 1 ))".into();
        h.entries = Some(if errors { (w * w) as f64 } else { 0.0 });
        h.stats = Some(vec![0.0; 7]);
        dir.add_histogram(h)?;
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
    let card = crate::read(&o.card).map_err(|e| e.to_string())?;
    let nuisances = tree_nuisances(&card, &m);
    let nll0 = m.nll_prefit(&m.nominal(0.0));
    let fb = &diag.fit_b.result;
    let mut trees = vec![if o.skip_b {
        skipped_tree("tree_fit_b", &m, &nuisances, 0.0, None)
    } else {
        fit_tree("tree_fit_b", &m, &nuisances, fb, nll0, (0.0, 0.0, 0.0, 0.0), None)
    }];
    println!("\n --- FitDiagnostics ---");
    let toy = if o.toys == -1 { -1 } else { 0 };
    let mut rows = Vec::new();
    if let Some(fs) = &diag.fit_s {
        let last = m.names.len() - 1;
        let r_hat = fs.result.point[last];
        // rErr: the error Minuit gives r in its range, from r's variance with what the fit holds at a bound held
        // there, or on a bound itself from the slope of the NLL
        let sigma = crate::diagnostics::full_covariance(&m, &fs.result)[(last, last)].sqrt();
        let slope = if fs.result.at_bound.contains(&m.poi) { Some(m.nll_and_grad(&fs.result.point).1[last]) } else { None };
        let r_err = if fs.result.names.contains(&m.poi) { minuit_error(r_hat, m.bounds[last], sigma, slope) } else { 0.0 };
        let (lo, hi) = r_interval(&m, r_hat)?;
        println!("Best fit r: {}  {}/+{}  (68% CL)", g(r_hat, 6), g(-lo, 6), g(hi, 6));
        // with the background-only fit skipped, Combine subtracts its unset NLL, -1
        let ratio = if o.skip_b { fs.result.nll - nll0 + 1.0 } else { fs.result.nll - fb.nll };
        trees.push(fit_tree("tree_fit_sb", &m, &nuisances, &fs.result, nll0, (r_hat, r_err, lo, hi), Some(ratio)));
        rows.push((r_hat, 0.0, toy, 0.5f32));
        rows.push((r_hat - lo, 0.0, toy, 0.16));
        rows.push((r_hat + hi, 0.0, toy, 0.84));
        rows.push((r_hat, hi.max(lo).max(r_err), toy, -1.0));
    } else {
        println!("Done with the background-only fit (r = 0)");
        trees.push(skipped_tree("tree_fit_sb", &m, &nuisances, 1.0, Some(-1.0)));
    }
    // the pre-fit tree: every nuisance at its starting value
    let zeros = vec![0.0; m.bins.len()];
    trees.push(Tree::new("tree_prefit", nuisance_columns(&nuisances, &m, Some((&m.initial, &zeros)))));
    let mut dirs = Vec::new();
    if o.save_shapes {
        let channels = shape_channels(&card, &m);
        if card.shapes.is_empty() {
            eprintln!("{}: a counting card (no shapes line): the shapes directories are empty, as Combine's. With a line `shapes * * FAKE` each channel is a shape of one bin.", o.card);
        }
        dirs.push(("shapes_prefit", shapes_dir(&m, &channels, &diag.prefit, o.with_uncertainties)));
        if !o.skip_b {
            dirs.push(("shapes_fit_b", shapes_dir(&m, &channels, &diag.fit_b.yields, o.with_uncertainties)));
        }
        if let Some(fs) = &diag.fit_s {
            dirs.push(("shapes_fit_s", shapes_dir(&m, &channels, &fs.yields, o.with_uncertainties)));
        }
    }
    // Combine's order: the directories, then the trees, the s+b fit's first
    trees.swap(0, 1);
    write(&PathBuf::from(format!("fitDiagnostics{}.root", o.name)), dirs, trees)?;
    write_result(&file_name(o, "FitDiagnostics"), limit_tree(&rows, mh(o), o.seed))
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
            let (lo, hi) = r_interval(&m, best)?;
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
    write_result(&file_name(o, "MultiDimFit"), mdf_tree(&rows, o, toy))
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
        return write_result(&file_name(o, "GoodnessOfFit"), limit_tree(&[(t, 0.0, 0, -1.0)], mh(o), o.seed));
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
    write_result(&file_name(o, "GoodnessOfFit"), limit_tree(&rows, mh(o), o.seed))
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
