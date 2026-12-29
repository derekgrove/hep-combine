//! `FitDiagnostics` CLI handlers across binned ([`Model`]), parametric
//! ([`crate::parametric::ParametricModel`]), and discrete-profiling ([`DiscreteModel`]) models:
//! pre/post-fit shapes, masked-channel tagging, `tree_fit_s`/`tree_fit_b`/`tree_prefit` ROOT trees,
//! and autoMCStats runaway-minimum scanning.

use std::path::{Path, PathBuf};

use hep_root::write::{Axis, Column, Directory, Histogram, HistogramClass, Tree, WriteError};
use rayon::prelude::*;

use crate::datacard::Datacard;
use crate::diagnostics::{
    self, DetailedYields, Diagnostics, FitDiagnosticsOptions, FitEntry, NormEntry,
    ProfileDiagnosticsOptions, ToyPredictions, YieldExtras, Yields,
};
use crate::discrete::DiscreteModel;
use crate::fit::{fit, FitResult};
use crate::model::Model;
use crate::multidim::{self, MultiDimAlgo, MultiDimOptions, DELTA_NLL_1SIGMA, DELTA_NLL_95_1D};
use crate::parametric;
use crate::pyfmt::g;
use crate::robust_hesse;
use crate::toys::ToyDataset;

use super::multidim::discrete_poi_interval;
use super::options::Options;
use super::root_out::{
    active_i_toy, add_branch, add_nll_branches, add_workspace_branches, data_graph,
    fit_diagnostics_stem, fit_tree, limit_tree, th1f, wave3_fit_tree, write, write_json, FitRow,
    LimitRow, Output, Source,
};
use super::wave4::{WorkspaceFit, WorkspaceFitter};
use super::{
    asimov_saved_toy, check_fit_quality, combine_warn_log, effective_crossing_tol, interval_rise,
    minuit_level, only_r_floats, r_interval_with_opts, starting_nll, with_r_range,
    ROBUST_FIT_UNFOUND, SIGMAS_95,
};

/// The distances below and above a best fit at which an interval ends.
type Interval = (f64, f64);

/// A nuisance parameter of Combine's trees: the model's parameter, or the Barlow-Beeston-lite parameter of a bin.
#[derive(Debug, Clone, Copy)]
enum Param {
    Model(usize),
    Bin(usize),
}

/// One nuisance of Combine's trees: its name, where its value is, whether it has a global observable, and whether
/// the command line holds it (`--freezeParameters`): Combine's trees then have its observable and not its value.
struct Nuisance {
    name: String,
    param: Param,
    constrained: bool,
    frozen: bool,
}

impl Nuisance {
    fn of_param(m: &Model, k: usize, constrained: bool) -> Self {
        Self {
            name: m.names[k].clone(),
            param: Param::Model(k),
            constrained,
            frozen: m.constant.contains(&k),
        }
    }

    /// The Barlow-Beeston-lite parameter of bin `j`: `prop_bin<channel>_bin<i>`, `i` counting the channel's bins from 0.
    fn of_bin(m: &Model, j: usize) -> Self {
        let (bin, channel) = (&m.bins[j], &m.channel_of[j]);
        let number = if bin == channel {
            1
        } else {
            let suffix = bin.rsplit("__b").next();
            suffix.and_then(|s| s.parse::<usize>().ok()).unwrap_or(1)
        };
        Self {
            name: format!("prop_bin{channel}_bin{}", number - 1),
            param: Param::Bin(j),
            constrained: true,
            frozen: m.bb_frozen[j].is_some(),
        }
    }
}

/// Whether Combine keeps the card's cell `c`: its rate is not 0 (a gmN factor on it makes it 1e-6, so it stays).
fn live(card: &Datacard, c: usize) -> bool {
    card.rates[c] != 0.0
        || card
            .gammas
            .iter()
            .any(|g| g.alphas.iter().any(|&(k, a)| k == c && a != 0.0))
}

/// The nuisance parameters of Combine's trees, in its order: the card's systematic lines in the card's order, without
/// those that act on no process of non-zero rate (`DatacardParser.py` drops them), rateParams not among them; then
/// the autoMCStats parameters bin by bin, the per-process ones of a bin in the order of its processes. `card` is the
/// card as written, `m` the model of the run; without a card (a `pyhf` or binned HS3 workspace) the model's order.
fn tree_nuisances(card: Option<&Datacard>, m: &Model) -> Vec<Nuisance> {
    let bins = (0..m.bins.len()).filter(|&j| m.bb[j]);
    let Some(card) = card else {
        return (0..m.names.len())
            .filter(|k| !m.pois.contains(k))
            .map(|k| Nuisance::of_param(m, k, m.is_constrained(k)))
            .chain(bins.map(|j| Nuisance::of_bin(m, j)))
            .collect();
    };
    let mut out = Vec::new();
    for name in &card.systematics {
        let Some(k) = m.names.iter().position(|n| n == name) else {
            continue;
        };
        let param_line = card.params.iter().any(|p| p.name == *name);
        let ln = card.lognormals.iter().find(|l| l.name == *name);
        let shape = card.shape_systs.iter().find(|s| s.name == *name);
        let exotic = m.exotic_constraints.iter().find(|ex| ex.name() == name);
        let effect = param_line
            || ln.is_some_and(|l| l.effects.iter().any(|e| live(card, e.cell)))
            || shape.is_some_and(|s| s.scales.iter().any(|&(c, _)| live(card, c)))
            || card
                .gammas
                .iter()
                .any(|g| g.name == *name && !g.alphas.is_empty())
            || exotic.is_some();
        if !effect {
            continue;
        }
        let flat = ln.is_some_and(|l| l.flat) || shape.is_some_and(|s| s.kind == "shapeU");
        let constrained = match exotic {
            Some(ex) => ex.has_global_observable(),
            None => param_line || !flat,
        };
        out.push(Nuisance::of_param(m, k, constrained));
    }
    for j in 0..m.bins.len() {
        if m.bb[j] {
            out.push(Nuisance::of_bin(m, j));
        }
        for st in m.cell_stats.iter().filter(|st| m.cell_bin[st.cell] == j) {
            out.push(Nuisance::of_param(m, st.param, true));
        }
    }
    out
}

/// The global observable and the value of every nuisance in a fit; `None`: a fit that did not run, whose branches
/// Combine leaves at -999.
type NuisanceRow = Option<Vec<(f64, f64)>>;

/// The nuisances at the parameter values `point` and the Barlow-Beeston-lite values `x`.
fn nuisance_row(nuisances: &[Nuisance], m: &Model, point: &[f64], x: &[f64]) -> NuisanceRow {
    let values = nuisances.iter().map(|n| match n.param {
        Param::Model(k) => (m.gobs[k], point[k]),
        Param::Bin(j) => (m.bb_gobs[j], x[j]),
    });
    Some(values.collect())
}

/// The nuisance branches of a tree, as Combine lays them out: every global observable (`<name>_In`), then every
/// nuisance that is not frozen.
fn nuisance_columns(nuisances: &[Nuisance], rows: &[&NuisanceRow]) -> Vec<(String, Column)> {
    let column = |k: usize, pick: fn(&(f64, f64)) -> f64| {
        let values = rows
            .iter()
            .map(|row| row.as_ref().map_or(-999.0, |values| pick(&values[k])));
        Column::F64(values.collect())
    };
    let numbered = || nuisances.iter().enumerate();
    let observables = numbered()
        .filter(|(_, n)| n.constrained)
        .map(|(k, n)| (format!("{}_In", n.name), column(k, |v| v.0)));
    let values = numbered()
        .filter(|(_, n)| !n.frozen)
        .map(|(k, n)| (n.name.clone(), column(k, |v| v.1)));
    observables.chain(values).collect()
}

/// The pre-fit tree: every nuisance at its starting value. Without a nuisance Combine's has no branch, which cannot
/// be written: the file is then without the tree.
fn prefit_tree(nuisances: &[Nuisance], m: &Model) -> Option<Tree> {
    let zeros = vec![0.0; m.bins.len()];
    let row = nuisance_row(nuisances, m, &m.initial, &zeros);
    let columns = nuisance_columns(nuisances, &[&row]);
    (!columns.is_empty()).then(|| Tree::new("tree_prefit", columns))
}

/// The error Minuit gives a parameter it keeps in `[lo, hi]`, which Combine writes as `rErr` (the `RooRealVar`'s error
/// after the fit). Minuit fits an angle, `value = lo + (hi - lo) (sin(angle) + 1) / 2`, and gives half the distance
/// between the values one standard deviation of the angle either side, the upper side counting as the whole range
/// above one radian (`MnUserTransformation::Int2extError`). Off the limits the angle's standard deviation is the
/// parameter's, `sigma`, over the slope of the transformation. On a limit that slope is 0, and the angle's variance
/// comes from the slope of the NLL in the parameter, `slope`: 2 / (|slope| (hi - lo)). A standard deviation is that
/// of a rise of 0.5; Minuit's error is the one of its error level, `level` (`minuit_level`), the square root of
/// twice the level times as large, in the angle.
fn minuit_error(
    value: f64,
    (lo, hi): (f64, f64),
    sigma: f64,
    slope: Option<f64>,
    level: f64,
) -> f64 {
    let range = hi - lo;
    let scale = (2.0 * level).sqrt();
    if !range.is_finite() {
        return sigma * scale;
    }
    let angle = (2.0 * (value - lo) / range - 1.0).clamp(-1.0, 1.0).asin();
    let at = |a: f64| lo + 0.5 * range * (a.sin() + 1.0);
    let step = scale
        * match slope {
            Some(g) => (2.0 / (g.abs() * range)).sqrt(),
            None => sigma / (0.5 * range * angle.cos()),
        };
    if !step.is_finite() {
        return range;
    }
    let up = if step > 1.0 {
        range
    } else {
        (at(angle + step) - value).abs()
    };
    0.5 * (up + (at(angle - step) - value).abs())
}

/// A fit of a binned model as the fit trees hold it.
struct TreeRow {
    fit: FitRow,
    nuisances: NuisanceRow,
}

impl TreeRow {
    fn fitted(
        nuisances: &[Nuisance],
        m: &Model,
        res: &FitResult,
        nll0: f64,
        poi: (f64, f64, f64, f64),
        nll_ratio: Option<f64>,
    ) -> Self {
        // the Barlow-Beeston parameters, at their best values for this fit
        let (_, x) = m.expected(&res.point);
        Self {
            fit: FitRow::fitted(res, nll0, poi, nll_ratio),
            nuisances: nuisance_row(nuisances, m, &res.point, &x),
        }
    }

    /// The background-only fit `fb`, `None` when skipped. `unfitted`: nothing floats in it.
    fn background(
        nuisances: &[Nuisance],
        m: &Model,
        fb: Option<&FitResult>,
        unfitted: bool,
        nll0: f64,
    ) -> Self {
        match fb {
            Some(fb) if !unfitted => {
                Self::fitted(nuisances, m, fb, nll0, (0.0, 0.0, 0.0, 0.0), None)
            }
            _ => Self {
                fit: FitRow::unfitted(0.0, fb.map_or(-1.0, |fb| fb.nll - nll0), None),
                nuisances: None,
            },
        }
    }

    /// The signal-plus-background fit skipped.
    fn no_signal() -> Self {
        Self {
            fit: FitRow::unfitted(1.0, -1.0, Some(-1.0)),
            nuisances: None,
        }
    }
}

/// The fit tree of `rows`: each fit's status and every nuisance with its global observable.
fn nuisance_fit_tree(name: &str, m: &Model, nuisances: &[Nuisance], rows: &[&TreeRow]) -> Tree {
    let fits: Vec<&FitRow> = rows.iter().map(|row| &row.fit).collect();
    let values: Vec<&NuisanceRow> = rows.iter().map(|row| &row.nuisances).collect();
    fit_tree(name, &m.poi, &fits, nuisance_columns(nuisances, &values))
}

/// `nll_nll0`: the NLL of the signal-plus-background fit above the background-only fit's. With that fit skipped,
/// Combine subtracts its unset NLL, -1.
fn nll_ratio(nll_s: f64, nll_b: Option<f64>, nll0: f64) -> f64 {
    match nll_b {
        None => nll_s - nll0 + 1.0,
        Some(nll_b) => nll_s - nll_b,
    }
}

/// The rows of the `limit` tree: r, the ends of its 68% and 95% intervals (given as distances from r), and r with
/// `error`.
fn limit_rows(
    r: f64,
    (lo, hi): Interval,
    interval_95: Option<Interval>,
    error: f64,
    i_toy: i32,
) -> Vec<LimitRow> {
    let mut rows = vec![
        (r, 0.0, i_toy, 0.5),
        (r - lo, 0.0, i_toy, 0.16),
        (r + hi, 0.0, i_toy, 0.84),
    ];
    if let Some((lo, hi)) = interval_95 {
        rows.push((r - lo, 0.0, i_toy, 0.025));
        rows.push((r + hi, 0.0, i_toy, 0.975));
    }
    rows.push((r, error, i_toy, -1.0));
    rows
}

/// r in a signal-plus-background fit of a binned model, as FitDiagnostics reports it.
struct FittedSignal<'a> {
    model: &'a Model,
    o: &'a Options,
    r: f64,
    /// `rErr`: the error Minuit gives r in its range, from r's variance with what the fit holds at a bound held there,
    /// or on a bound itself from the slope of the NLL. (`--robustHesse` gives r the error of its own covariance, on a
    /// bound too, without Minuit's transformation.)
    error: f64,
    /// Whether r's intervals are the distances to the ends of its range. Combine's robust Hesse puts a fit result of
    /// its own in the place of the fit's, and that one has no interval of r: FitDiagnostics then reports those
    /// distances. So it does where the robust fit finds no end (`ROBUST_FIT_UNFOUND`).
    no_interval: bool,
}

impl<'a> FittedSignal<'a> {
    /// `sigma` is the square root of r's variance (`diagnostics::full_covariance`).
    fn new(model: &'a Model, o: &'a Options, res: &FitResult, sigma: f64) -> Result<Self, String> {
        let poi = model.primary_poi();
        let r = res.point[poi];
        let error = match res.names.iter().position(|n| *n == model.poi) {
            None => 0.0,
            Some(at) if o.robust_hesse => res.errors[at],
            Some(_) => {
                let on_bound = res.at_bound.contains(&model.poi);
                let slope = on_bound.then(|| model.nll_and_grad(&res.point).1[poi]);
                minuit_error(r, model.bounds[poi], sigma, slope, minuit_level(o))
            }
        };
        let unfound = o.robust_fit && only_r_floats(model, o, &res.names)?;
        Ok(Self {
            model,
            o,
            r,
            error,
            no_interval: o.robust_hesse || unfound,
        })
    }

    /// The distances from r to the ends of its interval: where the profile NLL has risen by `rise`, or `sigmas` errors
    /// with `--minos none`.
    fn interval(&self, rise: f64, sigmas: f64) -> Result<Interval, String> {
        let (bottom, top) = self.model.bounds[self.model.primary_poi()];
        let (below, above) = (self.r - bottom, top - self.r);
        if self.no_interval {
            Ok((below.max(0.0), above.max(0.0)))
        } else if self.o.minos.eq_ignore_ascii_case("none") {
            let error = sigmas * self.error;
            Ok((below.min(error).max(0.0), above.min(error).max(0.0)))
        } else {
            r_interval_with_opts(self.model, self.r, rise, self.o)
        }
    }

    fn interval_68(&self) -> Result<Interval, String> {
        self.interval(interval_rise(self.o), 1.0)
    }

    fn interval_95(&self) -> Result<Interval, String> {
        self.interval(diagnostics::delta_nll_95(), SIGMAS_95)
    }

    fn limit_rows(
        &self,
        interval: Interval,
        interval_95: Option<Interval>,
        i_toy: i32,
    ) -> Vec<LimitRow> {
        let error = if self.no_interval {
            self.error
        } else {
            interval.1.max(interval.0).max(self.error)
        };
        limit_rows(self.r, interval, interval_95, error, i_toy)
    }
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
        let bins: Vec<usize> = (0..m.bins.len())
            .filter(|&j| m.channel_of[j] == *ch)
            .collect();
        let mut named: Vec<(String, String, bool)> = Vec::new();
        let mut histograms = false;
        for (c, (b, p)) in card.cells.iter().enumerate() {
            if b != ch || !live(card, c) {
                continue;
            }
            histograms |= crate::shapes::rule(card, p, ch).is_some_and(|l| l.file != "FAKE");
            // the model's cells of this process in this channel
            let cells: Vec<usize> = (0..m.cells.len())
                .filter(|&i| m.cells[i].1 == *p && m.channel_of[m.cell_bin[i]] == *ch)
                .collect();
            // a shape systematic that changes the normalisation adds a factor, and the coefficient becomes n_exp_final_
            let extra_norm = m.templates.iter().any(|t| {
                t.cells.iter().any(|c| cells.contains(c))
                    && t.morphs.iter().any(|mo| {
                        m.lnn_names
                            .iter()
                            .position(|n| *n == mo.name)
                            .is_some_and(|k| {
                                m.lnn[k]
                                    .cells
                                    .iter()
                                    .any(|&c| cells.contains(&(c as usize)))
                            })
                    })
            });
            let coefficient = format!(
                "n_exp_{}bin{ch}_proc_{p}",
                if extra_norm { "final_" } else { "" }
            );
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
            observable: if histograms {
                "CMS_th1x"
            } else {
                "CMS_fakeObs"
            },
            floor: histograms
                && !card
                    .auto_mc_stats
                    .iter()
                    .any(|a| crate::datacard::matches(&a.channel, ch)),
        });
    }
    let widest = channels
        .iter()
        .filter(|c| c.observable == "CMS_th1x")
        .map(|c| c.width)
        .max()
        .unwrap_or(1);
    for c in &mut channels {
        if c.observable == "CMS_th1x" {
            c.width = widest;
        }
    }
    channels.sort_by(|a, b| a.first.cmp(&b.first));
    channels
}

/// `shapes_*`: one directory per channel, each with the data graph, its processes and totals as histograms, and the
/// covariance of the total's bins, as Combine writes them (the errors and the covariance 0 without uncertainties, as
/// Combine's).
fn shapes_dir(
    model: &Model,
    channels: &[ShapeChannel],
    y: &Yields,
    errors: bool,
) -> Result<Directory, WriteError> {
    let mut top = Directory::new();
    for ch in channels {
        let (name, w) = (&ch.name, ch.width);
        let padded = |mut values: Vec<f64>, fill: f64| {
            values.resize(w, fill);
            values
        };
        let process_yield = |process: &str, j: usize| {
            let mut processes = y.bins[j].processes.iter();
            processes.find(|p| p.0 == process).map(|p| p.1)
        };
        // what a padded bin holds: 1e-9 of the process's rate in the channel (the errors there, about 1e-9 of the
        // rate's, are not written), and the sums of those in the totals'
        let fill = |process: &str| {
            if ch.floor {
                1e-9 * ch
                    .bins
                    .iter()
                    .map(|&j| process_yield(process, j).map_or(0.0, |v| v[0]))
                    .sum::<f64>()
            } else {
                0.0
            }
        };
        let hist = |h: &str, title: String, fill: f64, bins: Vec<[f64; 2]>| {
            let values = padded(bins.iter().map(|b| b[0]).collect(), fill);
            let sigmas = bins.iter().map(|b| if errors { b[1] } else { 0.0 });
            th1f(
                h,
                &title,
                ch.observable,
                &values,
                &padded(sigmas.collect(), 0.0),
            )
        };
        let dir = top.add_directory(name, Directory::new())?;
        let counts = padded(ch.bins.iter().map(|&j| model.n_obs[j]).collect(), 0.0);
        // titled after the channel's first process, as Combine's is
        dir.add_graph(data_graph(
            &format!("{} in {name}", ch.processes[0].0),
            &counts,
        ))?;
        for (p, _) in &ch.processes {
            let bins = ch.bins.iter();
            let bins = bins.map(|&j| process_yield(p, j).unwrap_or([0.0, 0.0]));
            dir.add_histogram(hist(p, format!("{p} in {name}"), fill(p), bins.collect()))?;
        }
        for (h, what, signal) in [
            ("total", "signal+background", None),
            ("total_signal", "signal", Some(true)),
            ("total_background", "background", Some(false)),
        ] {
            let summed: Vec<&str> = ch
                .processes
                .iter()
                .filter(|p| signal.is_none_or(|s| p.1 == s))
                .map(|p| p.0.as_str())
                .collect();
            if summed.is_empty() {
                continue;
            }
            let bins = ch.bins.iter().map(|&j| match signal {
                None => y.bins[j].total,
                Some(true) => y.bins[j].total_signal,
                Some(false) => y.bins[j].total_background,
            });
            let fills = summed.iter().map(|p| fill(p)).sum::<f64>();
            let mut sum = hist(h, format!("Total {what} in {name}"), fills, bins.collect());
            // a total is the sum of its processes' histograms (`TH1::Add`), so it has the entries of them all
            sum.entries = Some((w * summed.len()) as f64);
            dir.add_histogram(sum)?;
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
        let axis = Axis::Fixed {
            bins: w,
            min: 0.0,
            max: w as f64,
        };
        let mut h = Histogram::new_2d(
            HistogramClass::TH2F,
            "total_covar",
            "Covariance signal+background",
            axis.clone(),
            axis,
        )
        .with_values(&cov);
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
/// start (or falls into, depending on its path). Returns the deepest point found below `best`, as `(nuisance, value,
/// NLL gain, point)`. Only with autoMCStats, where it arises.
pub fn runaway_scan(
    model: &Model,
    fixed: &[(String, f64)],
    best: &FitResult,
) -> Option<(String, f64, f64, Vec<f64>)> {
    if !model.bb.iter().any(|&b| b) {
        return None;
    }
    let grid: Vec<f64> = [4.0, 6.0, 8.0, 10.0, 12.0, 14.0, 16.0, 18.0, 20.0]
        .iter()
        .flat_map(|v: &f64| [*v, -*v])
        .collect();
    let jobs: Vec<(usize, f64)> = (0..model.n_lnn)
        .flat_map(|k| grid.iter().map(move |&v| (k, v)))
        .collect();
    let found: Vec<(usize, f64, f64, Vec<f64>)> = jobs
        .par_iter()
        .filter_map(|&(k, v)| {
            let mut all = fixed.to_vec();
            all.push((model.names[k].clone(), v));
            let f = fit(model, &all, Some(&best.point), &crate::quiet).ok()?;
            (f.nll.is_finite() && f.nll < best.nll - 1e-3).then_some((
                k,
                v,
                best.nll - f.nll,
                f.point,
            ))
        })
        .collect();
    found
        .into_iter()
        .max_by(|a, b| a.2.total_cmp(&b.2))
        .map(|f| (model.names[f.0].clone(), f.1, f.2, f.3))
}

/// What the fits of `FitDiagnostics` give the output; `--skipBOnlyFit` never runs the background-only one.
struct CliDiagnostics {
    /// `None`: nothing asked for them.
    prefit: Option<Yields>,
    fit_b: Option<FitEntry>,
    fit_s: Option<FitEntry>,
    /// The distances from r to the ends of its 95% interval.
    interval_95: Option<Interval>,
    norm_prefit: Option<Vec<NormEntry>>,
    norm_fit_b: Option<Vec<NormEntry>>,
    norm_fit_s: Option<Vec<NormEntry>>,
    predictions_per_toy: Option<ToyPredictions>,
}

impl From<Diagnostics> for CliDiagnostics {
    fn from(d: Diagnostics) -> Self {
        Self {
            prefit: Some(d.prefit),
            fit_b: Some(d.fit_b),
            fit_s: d.fit_s,
            interval_95: d.r_err_95_lo.zip(d.r_err_95_hi),
            norm_prefit: d.norm_prefit,
            norm_fit_b: d.norm_fit_b,
            norm_fit_s: d.norm_fit_s,
            predictions_per_toy: d.predictions_per_toy,
        }
    }
}

fn yield_extras(options: &FitDiagnosticsOptions) -> YieldExtras {
    YieldExtras {
        norms: options.save_normalizations,
        toy_predictions: options.save_predictions_per_toy,
        ..YieldExtras::default()
    }
}

/// The yields where the parameters of `model` start, at r = 1 (Combine's `preFitValue`).
fn prefit_yields(model: &Model, options: &FitDiagnosticsOptions) -> Result<DetailedYields, String> {
    diagnostics::yields_detailed(
        model,
        &model.with_value(&model.initial, &model.poi, 1.0)?,
        &diagnostics::prior_covariance(model),
        options.toys,
        options.seed,
        true,
        1.0,
        yield_extras(options),
    )
}

/// The yields at the fit `res`.
fn postfit_yields(
    model: &Model,
    res: &FitResult,
    options: &FitDiagnosticsOptions,
) -> Result<DetailedYields, String> {
    let covariance = diagnostics::full_covariance(model, res) * options.cov_scale;
    let extras = YieldExtras {
        allow_nan_covariance: options.toys == 0,
        ..yield_extras(options)
    };
    diagnostics::yields_detailed(
        model,
        &res.point,
        &covariance,
        options.toys,
        options.seed,
        false,
        options.cov_scale,
        extras,
    )
}

/// `--robustHesse`: give the fit `res` the covariance of `--robustHesseLoad`, or the one computed here, which
/// `--robustHesseSave` keeps.
fn apply_robust_hesse(model: &Model, o: &Options, res: &mut FitResult) -> Result<(), String> {
    if let Some(path) = &o.robust_hesse_load {
        robust_hesse::load_robust_hesse_json(path)?.apply_to_fit(res)?;
    } else if let Some(path) = &o.robust_hesse_save {
        let captured = robust_hesse::apply_and_capture(model, res, &combine_warn_log)?;
        robust_hesse::save_robust_hesse_json(&captured, path)?;
    } else {
        robust_hesse::apply(model, res, &combine_warn_log);
    }
    Ok(())
}

/// Run `FitDiagnostics` with the background-only fit completely skipped (`--skipBOnlyFit`, CLI-12).
fn fit_diagnostics_skip_b(
    model: &Model,
    o: &Options,
    options: &FitDiagnosticsOptions,
) -> Result<CliDiagnostics, String> {
    if o.init_from_bonly {
        return Err("FitDiagnostics: cannot combine --skipBOnlyFit with --initFromBonly".into());
    }
    for (i, &n) in model.n_obs.iter().enumerate() {
        diagnostics::try_garwood(n).map_err(|e| {
            format!(
                "fit_diagnostics: invalid observation in bin '{}': {e}",
                model.bins[i]
            )
        })?;
    }
    let prefit = if o.save_shapes || o.save_normalizations || o.save_predictions_per_toy {
        Some(prefit_yields(model, options)?)
    } else {
        None
    };
    let signal = if options.skip_sb {
        None
    } else {
        Some(signal_fit(model, o, options)?)
    };
    let interval_95 = match &signal {
        Some((fs, _)) if options.do95 && fs.converged && !options.robust_hesse => {
            let rise = diagnostics::delta_nll_95();
            Some(diagnostics::profile_poi_interval(model, fs, rise)?)
        }
        _ => None,
    };
    let (prefit, norm_prefit, prefit_toys) = match prefit {
        Some(d) => (Some(d.yields), Some(d.norms), d.toy_predictions),
        None => (None, None, Vec::new()),
    };
    let (fit_s, norm_fit_s, fit_s_toys) = match signal {
        Some((result, d)) => {
            let yields = d.yields;
            let entry = FitEntry { result, yields };
            (Some(entry), Some(d.norms), Some(d.toy_predictions))
        }
        None => (None, None, None),
    };
    let norms = options.save_normalizations;
    Ok(CliDiagnostics {
        prefit,
        fit_b: None,
        fit_s,
        interval_95,
        norm_prefit: norm_prefit.filter(|_| norms),
        norm_fit_b: None,
        norm_fit_s: norm_fit_s.filter(|_| norms),
        predictions_per_toy: options.save_predictions_per_toy.then_some(ToyPredictions {
            prefit: prefit_toys,
            fit_b: Vec::new(),
            fit_s: fit_s_toys,
        }),
    })
}

/// The signal-plus-background fit and the yields at it.
fn signal_fit(
    model: &Model,
    o: &Options,
    options: &FitDiagnosticsOptions,
) -> Result<(FitResult, DetailedYields), String> {
    let mut res = fit(model, &[], None, &combine_warn_log)?;
    if options.robust_hesse || o.robust_hesse_load.is_some() {
        apply_robust_hesse(model, o, &mut res)?;
    }
    let detail = postfit_yields(model, &res, options).map_err(|e| {
        if res.converged {
            return format!("FitDiagnostics (fit_s): {e}");
        }
        let msg = format!(
            "FitDiagnostics (fit_s): fit did not converge ({}; EDM = {}); {e}",
            res.message,
            g(res.edm, 4)
        );
        combine_warn_log(&format!("  WARNING: {msg}"));
        msg
    })?;
    if !detail.cov_valid {
        res.converged = false;
        let reason = detail
            .cov_warning
            .as_deref()
            .unwrap_or("parameter covariance is non-finite (Hessian not positive definite)");
        combine_warn_log(&format!(
            "  WARNING: FitDiagnostics (fit_s): yield uncertainties are undefined (NaN): {reason}"
        ));
    }
    Ok((res, detail))
}

/// The fits, yields and intervals of a single `FitDiagnostics` run.
fn run_fits(
    model: &Model,
    o: &Options,
    options: &FitDiagnosticsOptions,
) -> Result<CliDiagnostics, String> {
    if o.skip_b {
        return fit_diagnostics_skip_b(model, o, options);
    }
    // a robust Hesse that is saved or loaded is the signal-plus-background fit's alone: the background-only fit and
    // the pre-fit yields are those of a run without it
    let kept = o.robust_hesse_save.is_some() || o.robust_hesse_load.is_some();
    let base = FitDiagnosticsOptions {
        robust_hesse: options.robust_hesse && !kept,
        ..options.clone()
    };
    // Combine's `FitDiagnostics` either computes toy shape uncertainties (`--saveShapes --saveWithUncertainties`,
    // `toys > 0`) or writes zero shape uncertainties (`errors = false`) and never writes `diagnostics.json`, so skip
    // the native linear-mode check here.
    let profile_options = ProfileDiagnosticsOptions {
        base,
        linearity_check: false,
        ..ProfileDiagnosticsOptions::default()
    };
    let mut d = diagnostics::fit_diagnostics_profiled(model, &profile_options, &combine_warn_log)?;
    if let Some(fs) = d.fit_s.as_mut().filter(|_| kept) {
        apply_robust_hesse(model, o, &mut fs.result)?;
        let detail = postfit_yields(model, &fs.result, options)?;
        fs.yields = detail.yields;
        d.norm_fit_s = options.save_normalizations.then_some(detail.norms);
        if let Some(predictions) = d.predictions_per_toy.as_mut() {
            predictions.fit_s = Some(detail.toy_predictions);
        }
    }
    Ok(d.into())
}

/// The fits of one toy.
struct FittedToy {
    fit_b: TreeRow,
    fit_s: TreeRow,
    limit_rows: Vec<LimitRow>,
    /// The NLL of the signal-plus-background fit, or else of the background-only fit, above the starting NLL.
    nll: f64,
}

fn fit_toy(
    toy: &ToyDataset,
    i_toy: i32,
    model: &Model,
    nuisances: &[Nuisance],
    o: &Options,
) -> Result<FittedToy, String> {
    let m = toy.to_model(model);
    let nll0 = starting_nll(&m, o)?;
    // Only `fb.nll`, `fb.point`, `fb.converged`, and `fb.names` are written to
    // `tree_fit_b` in toy mode; `fb.covariance` and `fb.errors` are never read, so
    // `robust_hesse::apply` is not needed here (it still runs on `fs` below for `rErr`).
    let fb = if o.skip_b {
        None
    } else {
        let background_only = diagnostics::background_only_fixed(model);
        Some(fit(&m, &background_only, None, &crate::quiet)?)
    };
    let b_unfitted = match &fb {
        Some(fb) => only_r_floats(&m, o, &fb.names)?,
        None => false,
    };
    let fit_b = TreeRow::background(nuisances, &m, fb.as_ref(), b_unfitted, nll0);
    if o.skip_sb {
        return Ok(FittedToy {
            fit_b,
            fit_s: TreeRow::no_signal(),
            limit_rows: Vec::new(),
            nll: fb.map_or(-1.0, |fb| fb.nll - nll0),
        });
    }
    let from_b = o.init_from_bonly && !o.start_from_prefit;
    let start = fb.as_ref().filter(|_| from_b).map(|fb| &fb.point[..]);
    let mut fs = fit(&m, &[], start, &crate::quiet)?;
    if o.robust_hesse {
        robust_hesse::apply(&m, &mut fs, &crate::quiet);
    }
    let poi = m.primary_poi();
    let variance = diagnostics::full_covariance(&m, &fs)[(poi, poi)];
    let sigma = if variance > 0.0 { variance.sqrt() } else { 0.0 };
    let signal = FittedSignal::new(&m, o, &fs, sigma)?;
    let interval = signal.interval_68()?;
    let interval_95 = if o.do95 {
        Some(signal.interval_95()?)
    } else {
        None
    };
    let summary = (signal.r, signal.error, interval.0, interval.1);
    let ratio = nll_ratio(fs.nll, fb.map(|fb| fb.nll), nll0);
    Ok(FittedToy {
        fit_b,
        fit_s: TreeRow::fitted(nuisances, &m, &fs, nll0, summary, Some(ratio)),
        limit_rows: signal.limit_rows(interval, interval_95, i_toy),
        nll: fs.nll - nll0,
    })
}

/// Multi-toy (`-t N` / `--toysFile -t N`) `FitDiagnostics` loop reusing the shared
/// `Arc<ModelStructure>` via `toy.to_model(&m)` overlays and writing `iToy = 1..=N` entries into
/// `tree_fit_sb`, `tree_fit_b`, and the `limit` TTree (`CLI-14`, `CLI-22`).
fn fit_diagnostics_toys(
    output: &Output,
    m: &Model,
    nuisances: &[Nuisance],
    o: &Options,
    toys: &[ToyDataset],
) -> Result<(), String> {
    let fitted: Vec<FittedToy> = toys
        .par_iter()
        .enumerate()
        .map(|(index, toy)| fit_toy(toy, index as i32 + 1, m, nuisances, o))
        .collect::<Result<_, String>>()?;

    let toys_tree = |name: &str, pick: fn(&FittedToy) -> &TreeRow| {
        let rows: Vec<&TreeRow> = fitted.iter().map(pick).collect();
        let mut tree = nuisance_fit_tree(name, m, nuisances, &rows);
        let i_toy = Column::I32((1..=fitted.len() as i32).collect());
        tree.columns.insert(0, ("iToy".into(), i_toy));
        tree
    };
    let mut trees = vec![
        toys_tree("tree_fit_sb", |toy| &toy.fit_s),
        toys_tree("tree_fit_b", |toy| &toy.fit_b),
    ];
    trees.extend(prefit_tree(nuisances, m));
    let path = format!("{}.root", fit_diagnostics_stem(o));
    write(Path::new(&path), Vec::new(), trees)?;

    let r_hats: Vec<f64> = fitted
        .iter()
        .filter(|toy| toy.fit_s.nuisances.is_some())
        .map(|toy| toy.fit_s.fit.poi.0)
        .filter(|r| r.is_finite())
        .collect();
    println!("\n --- FitDiagnostics ---");
    if r_hats.is_empty() {
        println!("{} toys fitted (background-only)", fitted.len());
    } else {
        let mean = r_hats.iter().sum::<f64>() / r_hats.len() as f64;
        println!(
            "{} toys fitted; mean best-fit {}: {}",
            fitted.len(),
            m.poi,
            g(mean, 6)
        );
    }
    let mut rows = Vec::with_capacity(6 * fitted.len());
    let mut nlls = Vec::with_capacity(6 * fitted.len());
    for toy in &fitted {
        rows.extend_from_slice(&toy.limit_rows);
        nlls.resize(rows.len(), toy.nll as f32);
    }
    let mut tree = limit_tree(&rows, o);
    add_nll_branches(&mut tree, o, nlls, starting_nll(m, o)?);
    output.add_run_branches(&mut tree, None)?;
    output.write_tree(tree, toys)?;
    output.save_snapshot(None)
}

/// CLI-12: autoMCStats runaway-minimum scan, opt-in via `--runawayScan` (or `--deepest`), never run by default and
/// never run when `--skipBOnlyFit` is requested. The start `--deepest` asks for, where there is a deeper minimum.
fn deeper_start(m: &Model, o: &Options) -> Result<Option<Vec<f64>>, String> {
    let asked = (o.runaway_scan || o.deepest) && !o.no_scan && !o.skip_b;
    if !asked || !m.bb.iter().any(|&b| b) {
        return Ok(None);
    }
    let b_only = diagnostics::background_only_fixed(m);
    let local = fit(m, &b_only, None, &crate::quiet)?;
    let Some((name, value, gain, point)) = runaway_scan(m, &b_only, &local) else {
        return Ok(None);
    };
    println!(
        "WARNING: a deeper background-only minimum exists: NLL lower by {} with {name} near {}.",
        g(gain, 5),
        g(value, 3)
    );
    println!(
        "         With autoMCStats a process's MC error grows with its rate, so an inflated process can absorb the data."
    );
    println!(
        "         This fit stays in the minimum it reaches from the start; Combine's fit may reach either. See --deepest."
    );
    Ok(o.deepest.then_some(point))
}

/// Binned `FitDiagnostics` / `MaxLikelihoodFit` CLI entry point (single dataset, `-t -1`,
/// `--toysFile`, or `-t N` toy loop).
pub(super) fn fit_diagnostics(
    model: &Model,
    raw_card: Option<&Datacard>,
    o: &Options,
    card_path: &str,
    toys: Option<&[ToyDataset]>,
) -> Result<(), String> {
    let m = with_r_range(model);
    let nuisances = tree_nuisances(raw_card, &m);
    let mut output = Output::new("FitDiagnostics", Source::Binned(&m, card_path), o);
    output.label = &o.method;
    if let Some(toys) = toys {
        return fit_diagnostics_toys(&output, &m, &nuisances, o, toys);
    }
    let options = FitDiagnosticsOptions {
        toys: if (o.save_shapes && o.with_uncertainties) || o.save_predictions_per_toy {
            o.shape_toys
        } else {
            0
        },
        seed: o.seed as u64,
        skip_sb: o.skip_sb,
        robust_hesse: o.robust_hesse,
        // (Minuit's covariance, from which Combine draws the uncertainties of the yields, is the fit's times twice
        // Minuit's error level; the covariance of the robust Hesse is its own)
        cov_scale: if o.robust_hesse {
            1.0
        } else {
            2.0 * minuit_level(o)
        },
        do95: o.do95,
        save_normalizations: o.save_normalizations,
        save_predictions_per_toy: o.save_predictions_per_toy,
        init_from_bonly: o.init_from_bonly && !o.start_from_prefit,
    };
    let diag = match deeper_start(&m, o)? {
        None => run_fits(&m, o, &options)?,
        Some(point) => {
            let mut deeper = m.clone();
            deeper.initial = point;
            let mut diag = run_fits(&deeper, o, &options)?;
            // pre-fit means the card's nominal point, wherever the fit started
            let nominal = prefit_yields(&m, &options)?;
            diag.prefit = Some(nominal.yields);
            diag.norm_prefit = o.save_normalizations.then_some(nominal.norms);
            diag
        }
    };
    let nll0 = starting_nll(&m, o)?;
    let fb = diag.fit_b.as_ref().map(|f| &f.result);
    // A background-only fit in which nothing floats (no nuisance, or every one frozen; the bins' MC-statistics
    // parameters are not the minimiser's, unless Combine is told to minimise them itself) is no fit to Combine's
    // minimiser: its tree is that of a failed fit, with the NLL where it is, and the file has no shapes_fit_b
    let b_unfitted = match fb {
        Some(fb) => only_r_floats(&m, o, &fb.names)?,
        None => false,
    };
    if let Some(fb) = fb.filter(|_| !b_unfitted) {
        check_fit_quality("FitDiagnostics (fit_b)", fb, Some(&m))?;
    }
    if let Some(fs) = &diag.fit_s {
        check_fit_quality("FitDiagnostics (fit_s)", &fs.result, Some(&m))?;
    }
    println!("\n --- FitDiagnostics ---");
    if m.channel_mask.iter().any(|&masked| masked) {
        let masked: Vec<String> = m
            .bins
            .iter()
            .zip(&m.channel_mask)
            .filter(|(_, &masked)| masked)
            .map(|(name, _)| format!("[MASKED] {name}"))
            .collect();
        println!(
            "Masked bins (excluded from fit and chi2): {}",
            masked.join(", ")
        );
    }
    let mut rows = Vec::new();
    let row_s = match &diag.fit_s {
        Some(fs) => {
            let fs = &fs.result;
            let poi = m.primary_poi();
            let sigma = diagnostics::full_covariance(&m, fs)[(poi, poi)].sqrt();
            let signal = FittedSignal::new(&m, o, fs, sigma)?;
            let (interval, interval_95) = report_signal(&signal, diag.interval_95)?;
            rows = signal.limit_rows(interval, interval_95, active_i_toy(o));
            let summary = (signal.r, signal.error, interval.0, interval.1);
            let ratio = nll_ratio(fs.nll, fb.map(|fb| fb.nll), nll0);
            TreeRow::fitted(&nuisances, &m, fs, nll0, summary, Some(ratio))
        }
        None => {
            println!("Done with the background-only fit ({} = 0)", m.poi);
            TreeRow::no_signal()
        }
    };
    let row_b = TreeRow::background(&nuisances, &m, fb, b_unfitted, nll0);
    // Combine's order: the directories, then the trees, the s+b fit's first
    let mut trees = vec![
        nuisance_fit_tree("tree_fit_sb", &m, &nuisances, &[&row_s]),
        nuisance_fit_tree("tree_fit_b", &m, &nuisances, &[&row_b]),
    ];
    let stem = fit_diagnostics_stem(o);
    save_norms_and_predictions(&diag, o, &stem)?;
    match prefit_tree(&nuisances, &m) {
        Some(tree) => trees.push(tree),
        None => eprintln!(
            "{}: no nuisance parameter: Combine's tree_prefit has no branch then, and is not written",
            o.card
        ),
    }
    let mut dirs = Vec::new();
    if o.save_shapes {
        let channels = raw_card.map(|c| shape_channels(c, &m)).unwrap_or_default();
        if raw_card.is_none_or(|c| c.shapes.is_empty()) {
            eprintln!(
                "{}: a counting card (no shapes line): the shapes directories are empty, as Combine's. With a line `shapes * * FAKE` each channel is a shape of one bin.",
                o.card
            );
        }
        // Combine makes its pre-fit shapes when the card has a constrained nuisance, held or not
        let has_prefit = nuisances.iter().any(|n| n.constrained);
        let fit_b = diag.fit_b.as_ref().filter(|_| !b_unfitted);
        for (name, yields) in [
            ("shapes_prefit", diag.prefit.as_ref().filter(|_| has_prefit)),
            ("shapes_fit_b", fit_b.map(|f| &f.yields)),
            ("shapes_fit_s", diag.fit_s.as_ref().map(|f| &f.yields)),
        ] {
            if let Some(yields) = yields {
                dirs.push((
                    name,
                    shapes_dir(&m, &channels, yields, o.with_uncertainties),
                ));
            }
        }
    }
    write(Path::new(&format!("{stem}.root")), dirs, trees)?;

    let best_fit = diag.fit_s.as_ref().map(|f| &f.result).or(fb);
    let nll = best_fit.map_or(-1.0, |f| f.nll - nll0);
    let mut tree = limit_tree(&rows, o);
    add_nll_branches(&mut tree, o, vec![nll as f32; rows.len()], nll0);
    output.add_run_branches(&mut tree, best_fit)?;
    output.write_tree(tree, &asimov_saved_toy(&m, o))?;
    output.save_snapshot(best_fit)
}

fn print_best_fit(poi: &str, r: f64, (lo, hi): Interval, level: &str) {
    println!(
        "Best fit {poi}: {}  {}/+{}  ({level} CL)",
        g(r, 6),
        g(-lo, 6),
        g(hi, 6)
    );
}

/// Print r and its 68% and, with `--do95`, 95% intervals, and return the intervals. `interval_95` is the latter, where
/// the fit has it.
fn report_signal(
    signal: &FittedSignal,
    interval_95: Option<Interval>,
) -> Result<(Interval, Option<Interval>), String> {
    let (m, o) = (signal.model, signal.o);
    if o.robust_hesse {
        eprintln!("combine: --robustHesse: r's interval is the distance to each end of its range, as Combine's is then (its robust Hesse result has no interval); run without --robustHesse for the 68% interval");
    } else if signal.no_interval {
        eprintln!("{ROBUST_FIT_UNFOUND}");
    }
    let interval = signal.interval_68()?;
    print_best_fit(&m.poi, signal.r, interval, "68%");
    if o.minos.eq_ignore_ascii_case("all") && !signal.no_interval {
        print_nuisance_intervals(m, o);
    }
    if !o.do95 {
        return Ok((interval, None));
    }
    let profiled = !signal.no_interval && !o.minos.eq_ignore_ascii_case("none");
    let interval_95 = match interval_95.filter(|_| profiled) {
        Some(found) => found,
        None => signal.interval_95()?,
    };
    print_best_fit(&m.poi, signal.r, interval_95, "95%");
    Ok((interval, Some(interval_95)))
}

/// `--minos all`: print the 68% interval of every floating nuisance.
fn print_nuisance_intervals(m: &Model, o: &Options) {
    let floating: Vec<String> = (0..m.names.len())
        .filter(|k| !m.pois.contains(k) && !m.constant.contains(k))
        .map(|k| m.names[k].clone())
        .collect();
    if floating.is_empty() {
        return;
    }
    let options = MultiDimOptions {
        algo: MultiDimAlgo::Singles,
        parameters: floating,
        float_other_pois: true,
        robust_fit: o.robust_fit,
        combine_exact_68: o.no_analytic,
        tolerance: effective_crossing_tol(o),
        ..MultiDimOptions::default()
    };
    if let Ok(res) = multidim::multi_dim_fit(m, &options, &crate::quiet) {
        println!("MINOS nuisance 68% intervals:");
        for iv in &res.singles_intervals {
            println!(
                "   {} :  {:+8.3}   {:+6.3}/{:+6.3} (68% MINOS)",
                iv.name, iv.best, -iv.err_lo_68, iv.err_hi_68
            );
        }
    }
}

/// Write the JSON companions of the `<stem>.root` file: `--saveNormalizations` and `--savePredictionsPerToy`.
fn save_norms_and_predictions(
    diag: &CliDiagnostics,
    o: &Options,
    stem: &str,
) -> Result<(), String> {
    if o.save_normalizations {
        let path = PathBuf::from(format!("{stem}.norms.json"));
        let mut sets = serde_json::Map::new();
        for (name, norms) in [
            ("norm_prefit", &diag.norm_prefit),
            ("norm_fit_b", &diag.norm_fit_b),
            ("norm_fit_s", &diag.norm_fit_s),
        ] {
            if let Some(norms) = norms {
                let entries = norms
                    .iter()
                    .map(|e| (format!("{}/{}", e.channel, e.process), e.to_json()));
                sets.insert(name.into(), serde_json::Value::Object(entries.collect()));
            }
        }
        write_json(&path, &serde_json::Value::Object(sets))?;
        eprintln!(
            "combine: --saveNormalizations: the norm_prefit, norm_fit_b and norm_fit_s sets are RooFit objects and are not written (--saveShapes writes each process's histogram, whose integral is its normalisation); wrote JSON summary to {}",
            path.display()
        );
    }
    if let Some(predictions) = &diag.predictions_per_toy {
        let path = PathBuf::from(format!("{stem}.predictions_per_toy.json"));
        write_json(&path, &predictions.to_json())?;
        let n_toys = if !predictions.fit_b.is_empty() {
            predictions.fit_b.len()
        } else if let Some(fit_s) = &predictions.fit_s {
            fit_s.len()
        } else {
            predictions.prefit.len()
        };
        println!(
            "Saved per-toy predictions ({n_toys} toys) to {}",
            path.display()
        );
    }
    Ok(())
}

/// r in a signal-plus-background fit of a workspace.
struct WorkspaceSignal {
    r: f64,
    error: f64,
    /// The distances from r to the ends of its 68% interval.
    interval: Interval,
    interval_95: Option<Interval>,
    /// The discrete indices at the ends of the intervals, the 68% one's first.
    combos: Vec<Vec<usize>>,
}

/// r's intervals on the envelope of the floating discrete indices.
fn envelope_signal(
    dm: &DiscreteModel,
    poi_name: &str,
    best: &WorkspaceFit,
    o: &Options,
) -> Result<WorkspaceSignal, String> {
    let poi_idx = dm.base.primary_poi()?;
    let r = best.fit.point[poi_idx];
    let at = best.fit.names.iter().position(|n| n == poi_name);
    let error = at.map_or(0.0, |at| best.fit.errors[at]);
    let mut combos = Vec::new();
    let mut interval = |rise: f64| -> Result<Interval, String> {
        let ((lo, lo_combo), (hi, hi_combo)) = discrete_poi_interval(dm, poi_name, best, rise)?;
        combos.extend([lo_combo, hi_combo]);
        Ok(((r - lo).max(0.0), (hi - r).max(0.0)))
    };
    let interval_68 = if o.minos.eq_ignore_ascii_case("none") {
        None
    } else {
        Some(interval(DELTA_NLL_1SIGMA)?)
    };
    let interval_95 = if o.do95 {
        Some(interval(DELTA_NLL_95_1D)?)
    } else {
        None
    };
    let interval = interval_68.unwrap_or_else(|| {
        combos.splice(0..0, [best.combo.clone(), best.combo.clone()]);
        let (bottom, top) = dm.base.bounds[poi_idx];
        let (lo, hi) = ((r - error).max(bottom), (r + error).min(top));
        ((r - lo).max(0.0), (hi - r).max(0.0))
    });
    Ok(WorkspaceSignal {
        r,
        error,
        interval,
        interval_95,
        combos,
    })
}

/// r's intervals in a workspace without floating discrete indices.
fn parametric_signal(
    fitter: &WorkspaceFitter,
    poi_name: &str,
    o: &Options,
) -> Result<WorkspaceSignal, String> {
    let poi = [poi_name.to_string()];
    let intervals = parametric::singles_parametric(&fitter.locked, &poi, &[], &crate::quiet)?;
    let iv = &intervals[0];
    let r = iv.best;
    let error = if iv.hesse_err.is_finite() {
        iv.hesse_err
    } else {
        0.0
    };
    let interval = if o.minos.eq_ignore_ascii_case("none") {
        let (bottom, top) = fitter.dm.base.bounds[fitter.dm.base.primary_poi()?];
        (
            (r - bottom).min(error).max(0.0),
            (top - r).min(error).max(0.0),
        )
    } else {
        (iv.err_lo_68, iv.err_hi_68)
    };
    let interval_95 = ((r - iv.lo_95).max(0.0), (iv.hi_95 - r).max(0.0));
    Ok(WorkspaceSignal {
        r,
        error,
        interval,
        interval_95: o.do95.then_some(interval_95),
        combos: vec![fitter.dm.default_combo(); if o.do95 { 4 } else { 2 }],
    })
}

/// Parametric & discrete-profiling `FitDiagnostics` / `MaxLikelihoodFit` CLI entry point.
pub(super) fn wave3_fit_diagnostics(dm: &DiscreteModel, o: &Options) -> Result<(), String> {
    let poi_name = dm.base.primary_poi_name()?.to_string();
    let fitter = WorkspaceFitter::new(dm)?;
    let nll0 = if o.rtd.remove_constant_zero_point {
        0.0
    } else {
        fitter.locked.nll(&fitter.locked.nominal(0.0))
    };
    let checked_fit = |what: &str, fixed: &[(String, f64)]| -> Result<WorkspaceFit, String> {
        let best = fitter.fit(fixed, &combine_warn_log)?;
        check_fit_quality(&format!("FitDiagnostics ({what})"), &best.fit, None)?;
        Ok(best)
    };

    let fit_b = if o.skip_b {
        None
    } else {
        Some(checked_fit("fit_b", &[(poi_name.clone(), 0.0)])?)
    };
    let row_b = match &fit_b {
        Some(fb) => FitRow::fitted(&fb.fit, nll0, (0.0, 0.0, 0.0, 0.0), None),
        None => FitRow::unfitted(0.0, -1.0, None),
    };

    println!("\n --- FitDiagnostics ---");
    let mut rows = Vec::new();
    let mut combos = Vec::new();
    let (fit_s, row_s) = if o.skip_sb {
        println!("Done with the background-only fit ({poi_name} = 0)");
        (None, FitRow::unfitted(1.0, -1.0, Some(-1.0)))
    } else {
        let best = checked_fit("fit_s", &[])?;
        let signal = if fitter.floating {
            envelope_signal(dm, &poi_name, &best, o)?
        } else {
            parametric_signal(&fitter, &poi_name, o)?
        };
        print_best_fit(&poi_name, signal.r, signal.interval, "68%");
        if let Some(interval) = signal.interval_95 {
            print_best_fit(&poi_name, signal.r, interval, "95%");
        }
        if fitter.floating {
            let labels = dm.combo_names(&best.combo);
            let chosen: Vec<String> = dm
                .slots
                .iter()
                .zip(&best.combo)
                .zip(&labels)
                .map(|((slot, index), label)| format!("{} = {index} ({label})", slot.index_name))
                .collect();
            println!(
                "Best discrete PDF: {}  (penalized NLL = {}, penalty = {})",
                chosen.join(", "),
                g(best.nll, 6),
                g(best.penalty, 4)
            );
        }
        let (lo, hi) = signal.interval;
        let error = hi.max(lo).max(signal.error);
        rows = limit_rows(
            signal.r,
            signal.interval,
            signal.interval_95,
            error,
            active_i_toy(o),
        );
        combos.push(best.combo.clone());
        combos.extend(signal.combos);
        combos.push(best.combo.clone());
        let ratio = nll_ratio(best.nll, fit_b.as_ref().map(|fb| fb.nll), nll0);
        let summary = (signal.r, signal.error, lo, hi);
        let row = FitRow::fitted(&best.fit, nll0, summary, Some(ratio));
        (Some(best), row)
    };

    let mut trees = vec![
        wave3_fit_tree("tree_fit_sb", dm, &poi_name, fit_s.as_ref(), &row_s),
        wave3_fit_tree("tree_fit_b", dm, &poi_name, fit_b.as_ref(), &row_b),
    ];
    let mut prefit = Tree::new("tree_prefit", Vec::new());
    for c in &dm.base.constraints {
        let name = format!("{}_In", dm.base.names[c.index]);
        add_branch(&mut prefit, name, Column::F64(vec![dm.base.gobs[c.index]]));
    }
    for (idx, name) in dm.base.names.iter().enumerate() {
        if !dm.base.constant.contains(&idx) && !dm.base.pois.contains(&idx) {
            add_branch(&mut prefit, name, Column::F64(vec![dm.base.initial[idx]]));
        }
    }
    if !prefit.columns.is_empty() {
        trees.push(prefit);
    }
    let path = format!("{}.root", fit_diagnostics_stem(o));
    write(Path::new(&path), Vec::new(), trees)?;

    let best_fit = fit_s.as_ref().or(fit_b.as_ref()).map(|best| &best.fit);
    let nll = best_fit.map_or(nll0, |f| f.nll) - nll0;
    let mut tree = limit_tree(&rows, o);
    add_nll_branches(&mut tree, o, vec![nll as f32; rows.len()], nll0);
    add_workspace_branches(&mut tree, o, dm, &combos, best_fit)?;
    Output::new("FitDiagnostics", Source::Workspace(dm), o).write_tree(tree, &[])
}
