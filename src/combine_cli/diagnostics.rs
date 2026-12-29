//! `FitDiagnostics` CLI handlers across binned ([`Model`]), parametric
//! ([`crate::parametric::ParametricModel`]), and discrete-profiling ([`DiscreteModel`]) models:
//! pre/post-fit shapes, masked-channel tagging, `tree_fit_s`/`tree_fit_b`/`tree_prefit` ROOT trees,
//! and autoMCStats runaway-minimum scanning.

use std::path::PathBuf;

use hep_root::write::{Axis, Column, Directory, Histogram, HistogramClass, Tree, WriteError};
use rayon::prelude::*;

use crate::datacard::Datacard;
use crate::diagnostics::{
    self, FitDiagnosticsOptions, FitEntry, NormEntry, ToyPredictions, YieldExtras, Yields,
};
use crate::discrete::{self, DiscreteModel, EnvelopeStrategy};
use crate::fit::{fit, FitResult};
use crate::model::Model;
use crate::multidim::{self, MultiDimAlgo, MultiDimOptions, DELTA_NLL_1SIGMA, DELTA_NLL_95_1D};
use crate::parametric;
use crate::pyfmt::g;
use crate::toys::ToyDataset;

use super::multidim::discrete_poi_interval;
use super::options::{save_workspace_snapshot, Options};
use super::root_out::{
    active_i_toy, append_wave3_extra_branches, data_graph, file_name, finalize_limit_tree,
    fit_diagnostics_stem, fit_header, limit_tree, mh, th1f, wave3_fit_tree, with_header, write,
    write_result, write_result_with_toys,
};
use super::wave4::{has_floating_discrete, materialize_locked};
use super::{
    asimov_saved_toy, check_fit_quality, combine_warn_log, effective_crossing_tol, interval_rise,
    minuit_level, only_r_floats, r_interval_with_opts, with_r_range, ROBUST_FIT_UNFOUND,
};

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
/// card as written, `m` the model of the run.
fn tree_nuisances(card: &Datacard, m: &Model) -> Vec<Nuisance> {
    let mut out = Vec::new();
    for name in &card.systematics {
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
        let Some(k) = m.names.iter().position(|n| n == name) else {
            continue;
        };
        if !effect {
            continue;
        }
        let flat = ln.is_some_and(|l| l.flat) || shape.is_some_and(|s| s.kind == "shapeU");
        let constrained = if let Some(ex) = exotic {
            ex.has_global_observable()
        } else {
            param_line || !flat
        };
        out.push(Nuisance {
            name: name.clone(),
            param: Param::Model(k),
            constrained,
            frozen: false,
        });
    }
    for j in 0..m.bins.len() {
        if m.bb[j] {
            let (bin, ch) = (&m.bins[j], &m.channel_of[j]);
            let i = if bin == ch {
                0
            } else {
                bin.rsplit("__b")
                    .next()
                    .and_then(|s| s.parse::<usize>().ok())
                    .unwrap_or(1)
                    - 1
            };
            out.push(Nuisance {
                name: format!("prop_bin{ch}_bin{i}"),
                param: Param::Bin(j),
                constrained: true,
                frozen: false,
            });
        }
        for st in m.cell_stats.iter().filter(|st| m.cell_bin[st.cell] == j) {
            out.push(Nuisance {
                name: m.names[st.param].clone(),
                param: Param::Model(st.param),
                constrained: true,
                frozen: false,
            });
        }
    }
    out
}

/// Build `tree_nuisances` from either a `Datacard` (exact Combine order) or directly from a `Model`
/// (for imported `pyhf` / binned HS3 JSON workspaces that have no text datacard).
fn tree_nuisances_opt(card: Option<&Datacard>, m: &Model) -> Vec<Nuisance> {
    if let Some(c) = card {
        return tree_nuisances(c, m);
    }
    let mut out = Vec::new();
    for k in 0..m.names.len() {
        if m.pois.contains(&k) {
            continue;
        }
        let constrained = m.is_constrained(k);
        out.push(Nuisance {
            name: m.names[k].clone(),
            param: Param::Model(k),
            constrained,
            frozen: false,
        });
    }
    for j in 0..m.bins.len() {
        if m.bb[j] {
            let (bin, ch) = (&m.bins[j], &m.channel_of[j]);
            let i = if bin == ch {
                0
            } else {
                bin.rsplit("__b")
                    .next()
                    .and_then(|s| s.parse::<usize>().ok())
                    .unwrap_or(1)
                    - 1
            };
            out.push(Nuisance {
                name: format!("prop_bin{ch}_bin{i}"),
                param: Param::Bin(j),
                constrained: true,
                frozen: false,
            });
        }
    }
    out
}

/// The nuisance branches of a tree, as Combine lays them out: every global observable (`<name>_In`), then every
/// nuisance that is not frozen, from the parameter values `point` and the Barlow-Beeston-lite values `x`; `None`: a
/// fit that did not run, whose branches Combine leaves at -999.
fn nuisance_columns(
    nuisances: &[Nuisance],
    m: &Model,
    values: Option<(&[f64], &[f64])>,
) -> Vec<(String, Column)> {
    let mut b: Vec<(String, Column)> = Vec::new();
    for n in nuisances.iter().filter(|n| n.constrained) {
        let g = match (values, n.param) {
            (None, _) => -999.0,
            (_, Param::Model(k)) => m.gobs[k],
            (_, Param::Bin(j)) => m.bb_gobs[j],
        };
        b.push((format!("{}_In", n.name), Column::F64(vec![g])));
    }
    for n in nuisances.iter().filter(|n| !n.frozen) {
        let v = match (values, n.param) {
            (None, _) => -999.0,
            (Some((point, _)), Param::Model(k)) => point[k],
            (Some((_, x)), Param::Bin(j)) => x[j],
        };
        b.push((n.name.clone(), Column::F64(vec![v])));
    }
    b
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

/// One fit tree: the fit's status and every nuisance with its global observable.
fn fit_tree(
    name: &str,
    model: &Model,
    nuisances: &[Nuisance],
    r: &FitResult,
    nll0: f64,
    poi: (f64, f64, f64, f64),
    nll_ratio: Option<f64>,
) -> Tree {
    let header = fit_header(
        &model.poi,
        if r.converged { 0 } else { -1 },
        poi,
        0,
        r.nll - nll0,
        nll_ratio,
    );
    // the Barlow-Beeston parameters, at their best values for this fit
    let (_, x) = model.expected(&r.point);
    Tree::new(
        name,
        with_header(
            header,
            nuisance_columns(nuisances, model, Some((&r.point, &x))),
        ),
    )
}

/// The tree of a fit that gave no result, filled as Combine fills it: status and numbadnll -1, r at its value for
/// that fit, its errors 0, every nuisance and global observable -999. `nll_min` is -1 for a fit skipped
/// (`--skipBOnlyFit`, `--skipSBFit`), and where the NLL ended for a fit in which nothing floats.
fn unfitted_tree(
    name: &str,
    model: &Model,
    nuisances: &[Nuisance],
    r: f64,
    nll_min: f64,
    nll_ratio: Option<f64>,
) -> Tree {
    let header = fit_header(&model.poi, -1, (r, 0.0, 0.0, 0.0), -1, nll_min, nll_ratio);
    Tree::new(
        name,
        with_header(header, nuisance_columns(nuisances, model, None)),
    )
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
    y: &crate::diagnostics::Yields,
    errors: bool,
) -> Result<Directory, WriteError> {
    let mut top = Directory::new();
    for ch in channels {
        let (name, w) = (&ch.name, ch.width);
        let padded = |v: Vec<f64>, fill: f64| -> Vec<f64> {
            (0..w).map(|k| v.get(k).copied().unwrap_or(fill)).collect()
        };
        let per = &y.bins;
        let value = |p: &str, j: usize| per[j].processes.iter().find(|x| x.0 == p).map(|x| x.1);
        // what a padded bin holds: 1e-9 of the process's rate in the channel (the errors there, about 1e-9 of the
        // rate's, are not written), and the sums of those in the totals'
        let fill = |p: &str| {
            if ch.floor {
                1e-9 * ch
                    .bins
                    .iter()
                    .map(|&j| value(p, j).map_or(0.0, |v| v[0]))
                    .sum::<f64>()
            } else {
                0.0
            }
        };
        let fills = |signal: Option<bool>| {
            ch.processes
                .iter()
                .filter(|q| signal.is_none_or(|s| q.1 == s))
                .map(|q| fill(&q.0))
                .sum::<f64>()
        };
        let hist = |h: &str, title: String, fill: f64, pick: &dyn Fn(usize) -> Option<[f64; 2]>| {
            let v: Vec<[f64; 2]> = ch
                .bins
                .iter()
                .map(|&j| pick(j).unwrap_or([0.0, 0.0]))
                .collect();
            let values = padded(v.iter().map(|a| a[0]).collect(), fill);
            let errs = padded(
                v.iter().map(|a| if errors { a[1] } else { 0.0 }).collect(),
                0.0,
            );
            th1f(h, &title, ch.observable, &values, &errs)
        };
        let dir = top.add_directory(name, Directory::new())?;
        let counts = padded(ch.bins.iter().map(|&j| model.n_obs[j]).collect(), 0.0);
        // titled after the channel's first process, as Combine's is
        dir.add_graph(data_graph(
            &format!("{} in {name}", ch.processes[0].0),
            &counts,
        ))?;
        for (p, _) in &ch.processes {
            dir.add_histogram(hist(p, format!("{p} in {name}"), fill(p), &|j| value(p, j)))?;
        }
        // a total is the sum of its processes' histograms (`TH1::Add`), so it has the entries of them all
        let total = |h: &str,
                     title: String,
                     signal: Option<bool>,
                     pick: &dyn Fn(usize) -> Option<[f64; 2]>| {
            let mut sum = hist(h, title, fills(signal), pick);
            sum.entries = Some(
                (w * ch
                    .processes
                    .iter()
                    .filter(|q| signal.is_none_or(|s| q.1 == s))
                    .count()) as f64,
            );
            sum
        };
        dir.add_histogram(total(
            "total",
            format!("Total signal+background in {name}"),
            None,
            &|j| Some(per[j].total),
        ))?;
        if ch.processes.iter().any(|p| p.1) {
            dir.add_histogram(total(
                "total_signal",
                format!("Total signal in {name}"),
                Some(true),
                &|j| Some(per[j].total_signal),
            ))?;
        }
        if ch.processes.iter().any(|p| !p.1) {
            dir.add_histogram(total(
                "total_background",
                format!("Total background in {name}"),
                Some(false),
                &|j| Some(per[j].total_background),
            ))?;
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

/// Internal CLI diagnostics container so `--skipBOnlyFit` never runs `fit_b` at all.
struct CliDiagnostics {
    bins: Vec<String>,
    masked_bins: Vec<bool>,
    prefit: Yields,
    fit_b: Option<FitEntry>,
    fit_s: Option<FitEntry>,
    r_err_95_lo: Option<f64>,
    r_err_95_hi: Option<f64>,
    norm_prefit: Option<Vec<NormEntry>>,
    norm_fit_b: Option<Vec<NormEntry>>,
    norm_fit_s: Option<Vec<NormEntry>>,
    predictions_per_toy: Option<ToyPredictions>,
}

/// Run `FitDiagnostics` with the background-only fit completely skipped (`--skipBOnlyFit`, CLI-12).
fn fit_diagnostics_skip_b(
    model: &Model,
    o: &Options,
    fd_opts: &FitDiagnosticsOptions,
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
    let need_prefit = o.save_shapes || o.save_normalizations || o.save_predictions_per_toy;
    let extras = YieldExtras {
        norms: fd_opts.save_normalizations,
        process_covariances: false,
        toy_predictions: fd_opts.save_predictions_per_toy,
        allow_nan_covariance: false,
        bin_totals_only: false,
    };
    let (prefit, norm_prefit, prefit_toys) = if need_prefit {
        let prior = diagnostics::prior_covariance(model);
        let detail = diagnostics::yields_detailed(
            model,
            &model.with_value(&model.initial, &model.poi, 1.0)?,
            &prior,
            fd_opts.toys,
            fd_opts.seed,
            true,
            1.0,
            extras,
        )?;
        (
            detail.yields,
            fd_opts.save_normalizations.then_some(detail.norms),
            detail.toy_predictions,
        )
    } else {
        (
            Yields {
                cells: Vec::new(),
                bins: Vec::new(),
                total_covariance: Vec::new(),
            },
            None,
            Vec::new(),
        )
    };

    let (fit_s, norm_fit_s, fit_s_toys) = if fd_opts.skip_sb {
        (None, None, None)
    } else {
        let mut fs = fit(model, &[], None, &combine_warn_log)?;
        if let Some(load_path) = &o.robust_hesse_load {
            let loaded = crate::robust_hesse::load_robust_hesse_json(load_path)?;
            loaded.apply_to_fit(&mut fs)?;
        } else if fd_opts.robust_hesse {
            if let Some(save_path) = &o.robust_hesse_save {
                let captured =
                    crate::robust_hesse::apply_and_capture(model, &mut fs, &combine_warn_log)?;
                crate::robust_hesse::save_robust_hesse_json(&captured, save_path)?;
            } else {
                crate::robust_hesse::apply(model, &mut fs, &combine_warn_log);
            }
        }
        let cov = diagnostics::full_covariance(model, &fs) * fd_opts.cov_scale;
        let mut fs_extras = extras;
        fs_extras.allow_nan_covariance = fd_opts.toys == 0;
        let detail = diagnostics::yields_detailed(
            model,
            &fs.point,
            &cov,
            fd_opts.toys,
            fd_opts.seed,
            false,
            fd_opts.cov_scale,
            fs_extras,
        )
        .map_err(|e| {
            if !fs.converged {
                let msg = format!(
                    "FitDiagnostics (fit_s): fit did not converge ({}; EDM = {}); {e}",
                    fs.message,
                    g(fs.edm, 4)
                );
                combine_warn_log(&format!("  WARNING: {msg}"));
                msg
            } else {
                format!("FitDiagnostics (fit_s): {e}")
            }
        })?;
        if !detail.cov_valid {
            fs.converged = false;
            let reason = detail
                .cov_warning
                .as_deref()
                .unwrap_or("parameter covariance is non-finite (Hessian not positive definite)");
            combine_warn_log(&format!(
                "  WARNING: FitDiagnostics (fit_s): yield uncertainties are undefined (NaN): {reason}"
            ));
        }
        let entry = FitEntry {
            result: fs,
            yields: detail.yields,
        };
        (
            Some(entry),
            fd_opts.save_normalizations.then_some(detail.norms),
            Some(detail.toy_predictions),
        )
    };

    let (r_err_95_lo, r_err_95_hi) = if let Some(fs) = &fit_s {
        if fd_opts.do95 && fs.result.converged && !fd_opts.robust_hesse {
            let (lo95, hi95) =
                diagnostics::profile_poi_interval(model, &fs.result, diagnostics::delta_nll_95())?;
            (Some(lo95), Some(hi95))
        } else {
            (None, None)
        }
    } else {
        (None, None)
    };

    let predictions_per_toy = fd_opts.save_predictions_per_toy.then_some(ToyPredictions {
        prefit: prefit_toys,
        fit_b: Vec::new(),
        fit_s: fit_s_toys,
    });

    Ok(CliDiagnostics {
        bins: model.bins.clone(),
        masked_bins: model.channel_mask.clone(),
        prefit,
        fit_b: None,
        fit_s,
        r_err_95_lo,
        r_err_95_hi,
        norm_prefit,
        norm_fit_b: None,
        norm_fit_s,
        predictions_per_toy,
    })
}

struct ToyFitBranchData {
    status: i32,
    poi: (f64, f64, f64, f64),
    numbadnll: i32,
    nll_min: f64,
    nll_ratio: Option<f64>,
    point: Option<Vec<f64>>,
    bb_x: Option<Vec<f64>>,
}

struct ToyDiagRecord {
    i_toy: i32,
    gobs: Vec<f64>,
    bb_gobs: Vec<f64>,
    fit_b: ToyFitBranchData,
    fit_s: ToyFitBranchData,
    limit_rows: Vec<(f64, f64, i32, f32)>,
    best_nll_delta: f64,
}

fn build_multi_toy_fit_tree(
    name: &str,
    poi_name: &str,
    nuisances: &[Nuisance],
    records: &[ToyDiagRecord],
    pick: impl Fn(&ToyDiagRecord) -> &ToyFitBranchData,
    include_ratio: bool,
) -> Tree {
    let n = records.len();
    let mut cols: Vec<(String, Column)> = Vec::new();
    cols.push((
        "iToy".into(),
        Column::I32(records.iter().map(|r| r.i_toy).collect()),
    ));
    cols.push((
        "fit_status".into(),
        Column::I32(records.iter().map(|r| pick(r).status).collect()),
    ));
    cols.push((
        poi_name.into(),
        Column::F64(records.iter().map(|r| pick(r).poi.0).collect()),
    ));
    cols.push((
        format!("{poi_name}Err"),
        Column::F64(records.iter().map(|r| pick(r).poi.1).collect()),
    ));
    cols.push((
        format!("{poi_name}LoErr"),
        Column::F64(records.iter().map(|r| pick(r).poi.2).collect()),
    ));
    cols.push((
        format!("{poi_name}HiErr"),
        Column::F64(records.iter().map(|r| pick(r).poi.3).collect()),
    ));
    cols.push((
        "numbadnll".into(),
        Column::I32(records.iter().map(|r| pick(r).numbadnll).collect()),
    ));
    cols.push((
        "nll_min".into(),
        Column::F64(records.iter().map(|r| pick(r).nll_min).collect()),
    ));
    if include_ratio {
        cols.push((
            "nll_nll0".into(),
            Column::F64(
                records
                    .iter()
                    .map(|r| pick(r).nll_ratio.unwrap_or(-1.0))
                    .collect(),
            ),
        ));
    }

    for nuis in nuisances.iter().filter(|nu| nu.constrained) {
        let cname = format!("{}_In", nuis.name);
        if cols.iter().any(|(existing, _)| existing == &cname) {
            continue;
        }
        let mut vals = Vec::with_capacity(n);
        for rec in records {
            let d = pick(rec);
            let v = if d.point.is_none() {
                -999.0
            } else {
                match nuis.param {
                    Param::Model(k) => rec.gobs.get(k).copied().unwrap_or(-999.0),
                    Param::Bin(j) => rec.bb_gobs.get(j).copied().unwrap_or(-999.0),
                }
            };
            vals.push(v);
        }
        cols.push((cname, Column::F64(vals)));
    }
    for nuis in nuisances.iter().filter(|nu| !nu.frozen) {
        if cols.iter().any(|(existing, _)| existing == &nuis.name) {
            continue;
        }
        let mut vals = Vec::with_capacity(n);
        for rec in records {
            let d = pick(rec);
            let v = match (&d.point, &d.bb_x, nuis.param) {
                (Some(pt), _, Param::Model(k)) => pt.get(k).copied().unwrap_or(-999.0),
                (_, Some(x), Param::Bin(j)) => x.get(j).copied().unwrap_or(-999.0),
                _ => -999.0,
            };
            vals.push(v);
        }
        cols.push((nuis.name.clone(), Column::F64(vals)));
    }
    Tree::new(name, cols)
}

/// Multi-toy (`-t N` / `--toysFile -t N`) `FitDiagnostics` loop reusing the shared
/// `Arc<ModelStructure>` via `toy.to_model(&m)` overlays and writing `iToy = 1..=N` entries into
/// `tree_fit_sb`, `tree_fit_b`, and the `limit` TTree (`CLI-14`, `CLI-22`).
fn fit_diagnostics_toys(
    model: &Model,
    raw_card: Option<&Datacard>,
    o: &Options,
    card_path: &str,
    batch: &[(ToyDataset, i32)],
) -> Result<(), String> {
    let mut m = model.clone();
    with_r_range(&mut m, o);
    let mut nuisances = tree_nuisances_opt(raw_card, &m);
    for n in &mut nuisances {
        n.frozen = match n.param {
            Param::Model(k) => m.constant.contains(&k),
            Param::Bin(j) => m.bb_frozen[j].is_some(),
        };
    }
    let poi_idx = m.primary_poi();
    let minos = o.minos.to_ascii_lowercase();
    let b_fixed = diagnostics::background_only_fixed(&m);
    let init_from_bonly = o.init_from_bonly && !o.start_from_prefit;

    let records: Vec<ToyDiagRecord> = batch
        .par_iter()
        .map(|(toy, i_toy)| -> Result<ToyDiagRecord, String> {
            let toy_m = toy.to_model(&m);
            let nll0 = if o.rtd.remove_constant_zero_point {
                0.0
            } else {
                toy_m.nll_prefit(&toy_m.with_value(&toy_m.initial, &toy_m.poi, 0.0)?)
            };

            let fb_opt = if o.skip_b {
                None
            } else {
                // Only `fb.nll`, `fb.point`, `fb.converged`, and `fb.names` are written to
                // `tree_fit_b` in toy mode; `fb.covariance` and `fb.errors` are never read, so
                // `robust_hesse::apply` is not needed here (it still runs on `fs` below for `rErr`).
                Some(fit(&toy_m, &b_fixed, None, &crate::quiet)?)
            };
            let b_unfitted = match &fb_opt {
                Some(fb) => only_r_floats(&toy_m, o, &fb.names)?,
                None => false,
            };
            let fit_b = match &fb_opt {
                None => ToyFitBranchData {
                    status: -1,
                    poi: (0.0, 0.0, 0.0, 0.0),
                    numbadnll: -1,
                    nll_min: -1.0,
                    nll_ratio: None,
                    point: None,
                    bb_x: None,
                },
                Some(fb) if b_unfitted => ToyFitBranchData {
                    status: -1,
                    poi: (0.0, 0.0, 0.0, 0.0),
                    numbadnll: -1,
                    nll_min: fb.nll - nll0,
                    nll_ratio: None,
                    point: None,
                    bb_x: None,
                },
                Some(fb) => {
                    let (_, x) = toy_m.expected(&fb.point);
                    ToyFitBranchData {
                        status: if fb.converged { 0 } else { -1 },
                        poi: (0.0, 0.0, 0.0, 0.0),
                        numbadnll: 0,
                        nll_min: fb.nll - nll0,
                        nll_ratio: None,
                        point: Some(fb.point.clone()),
                        bb_x: Some(x),
                    }
                }
            };

            let mut limit_rows = Vec::with_capacity(6);
            let (fit_s, best_nll_delta) = if o.skip_sb {
                let best_delta = fb_opt.as_ref().map_or(-1.0, |fb| fb.nll - nll0);
                (
                    ToyFitBranchData {
                        status: -1,
                        poi: (1.0, 0.0, 0.0, 0.0),
                        numbadnll: -1,
                        nll_min: -1.0,
                        nll_ratio: Some(-1.0),
                        point: None,
                        bb_x: None,
                    },
                    best_delta,
                )
            } else {
                let sb_start = if init_from_bonly {
                    fb_opt.as_ref().map(|fb| fb.point.as_slice())
                } else {
                    None
                };
                let mut fs = fit(&toy_m, &[], sb_start, &crate::quiet)?;
                if o.robust_hesse {
                    crate::robust_hesse::apply(&toy_m, &mut fs, &crate::quiet);
                }
                let r_hat = fs.point[poi_idx];
                let var = crate::diagnostics::full_covariance(&toy_m, &fs)[(poi_idx, poi_idx)];
                let sigma = if var > 0.0 { var.sqrt() } else { 0.0 };
                let slope = if fs.at_bound.contains(&toy_m.poi) {
                    Some(toy_m.nll_and_grad(&fs.point).1[poi_idx])
                } else {
                    None
                };
                let r_err = match fs.names.iter().position(|n| *n == toy_m.poi) {
                    None => 0.0,
                    Some(at) if o.robust_hesse => fs.errors[at],
                    Some(_) => {
                        minuit_error(r_hat, toy_m.bounds[poi_idx], sigma, slope, minuit_level(o))
                    }
                };
                let unfound = o.robust_fit && only_r_floats(&toy_m, o, &fs.names)?;
                let (lo, hi) = if o.robust_hesse || unfound {
                    (
                        (r_hat - toy_m.bounds[poi_idx].0).max(0.0),
                        (toy_m.bounds[poi_idx].1 - r_hat).max(0.0),
                    )
                } else if minos == "none" {
                    (
                        (r_hat - toy_m.bounds[poi_idx].0).min(r_err).max(0.0),
                        (toy_m.bounds[poi_idx].1 - r_hat).min(r_err).max(0.0),
                    )
                } else {
                    r_interval_with_opts(&toy_m, r_hat, interval_rise(o), o)?
                };
                limit_rows.push((r_hat, 0.0, *i_toy, 0.5f32));
                limit_rows.push((r_hat - lo, 0.0, *i_toy, 0.16));
                limit_rows.push((r_hat + hi, 0.0, *i_toy, 0.84));
                if o.do95 {
                    let (lo95, hi95) = if o.robust_hesse || unfound {
                        (
                            (r_hat - toy_m.bounds[poi_idx].0).max(0.0),
                            (toy_m.bounds[poi_idx].1 - r_hat).max(0.0),
                        )
                    } else if minos == "none" {
                        let e95 = 1.959_963_984_540_054 * r_err;
                        (
                            (r_hat - toy_m.bounds[poi_idx].0).min(e95).max(0.0),
                            (toy_m.bounds[poi_idx].1 - r_hat).min(e95).max(0.0),
                        )
                    } else {
                        r_interval_with_opts(&toy_m, r_hat, diagnostics::delta_nll_95(), o)?
                    };
                    limit_rows.push((r_hat - lo95, 0.0, *i_toy, 0.025));
                    limit_rows.push((r_hat + hi95, 0.0, *i_toy, 0.975));
                }
                limit_rows.push((
                    r_hat,
                    if o.robust_hesse || unfound {
                        r_err
                    } else {
                        hi.max(lo).max(r_err)
                    },
                    *i_toy,
                    -1.0,
                ));
                let ratio = match &fb_opt {
                    None => fs.nll - nll0 + 1.0,
                    Some(fb) => fs.nll - fb.nll,
                };
                let (_, x) = toy_m.expected(&fs.point);
                let best_delta = fs.nll - nll0;
                (
                    ToyFitBranchData {
                        status: if fs.converged { 0 } else { -1 },
                        poi: (r_hat, r_err, lo, hi),
                        numbadnll: 0,
                        nll_min: fs.nll - nll0,
                        nll_ratio: Some(ratio),
                        point: Some(fs.point),
                        bb_x: Some(x),
                    },
                    best_delta,
                )
            };

            Ok(ToyDiagRecord {
                i_toy: *i_toy,
                gobs: toy_m.gobs.clone(),
                bb_gobs: toy_m.bb_gobs.clone(),
                fit_b,
                fit_s,
                limit_rows,
                best_nll_delta,
            })
        })
        .collect::<Result<Vec<_>, String>>()?;

    let tree_sb = build_multi_toy_fit_tree(
        "tree_fit_sb",
        &m.poi,
        &nuisances,
        &records,
        |r| &r.fit_s,
        true,
    );
    let tree_b = build_multi_toy_fit_tree(
        "tree_fit_b",
        &m.poi,
        &nuisances,
        &records,
        |r| &r.fit_b,
        false,
    );
    let mut trees = vec![tree_sb, tree_b];
    let zeros = vec![0.0; m.bins.len()];
    let prefit = nuisance_columns(&nuisances, &m, Some((&m.initial, &zeros)));
    if !prefit.is_empty() {
        trees.push(Tree::new("tree_prefit", prefit));
    }

    let fd_stem = fit_diagnostics_stem(o);
    write(&PathBuf::from(format!("{fd_stem}.root")), Vec::new(), trees)?;

    let mut all_rows = Vec::with_capacity(records.len() * 6);
    let mut nll_col = Vec::with_capacity(records.len() * 6);
    let mut r_hats = Vec::with_capacity(records.len());
    let nll0_base = if o.rtd.remove_constant_zero_point {
        0.0
    } else {
        m.nll_prefit(&m.with_value(&m.initial, &m.poi, 0.0)?)
    };
    for rec in &records {
        if rec.fit_s.point.is_some() && rec.fit_s.poi.0.is_finite() {
            r_hats.push(rec.fit_s.poi.0);
        }
        for row in &rec.limit_rows {
            all_rows.push(*row);
            nll_col.push(rec.best_nll_delta as f32);
        }
    }
    println!("\n --- FitDiagnostics ---");
    if !r_hats.is_empty() {
        let mean_r = r_hats.iter().sum::<f64>() / r_hats.len() as f64;
        println!(
            "{} toys fitted; mean best-fit {}: {}",
            records.len(),
            m.poi,
            g(mean_r, 6)
        );
    } else {
        println!("{} toys fitted (background-only)", records.len());
    }
    let mut lim_tree = limit_tree(&all_rows, mh(o), o.seed);
    if o.save_nll {
        let n_rows = all_rows.len();
        lim_tree.columns.push(("nll".into(), Column::F32(nll_col)));
        lim_tree
            .columns
            .push(("nll0".into(), Column::F32(vec![nll0_base as f32; n_rows])));
    }
    lim_tree = finalize_limit_tree(lim_tree, &m, o, None)?;
    let root_path = file_name(o, "FitDiagnostics");
    let raw_toys: Vec<ToyDataset> = batch.iter().map(|(t, _)| t.clone()).collect();
    write_result_with_toys(&root_path, lim_tree, &m, o, Some((&raw_toys, false)))?;
    if o.save_workspace {
        save_workspace_snapshot(&root_path, card_path, &m, None, &o.method, mh(o))?;
    }
    Ok(())
}

/// Binned `FitDiagnostics` / `MaxLikelihoodFit` CLI entry point (single dataset, `-t -1`,
/// `--toysFile`, or `-t N` toy loop).
pub(super) fn fit_diagnostics(
    model: &Model,
    raw_card: Option<&Datacard>,
    o: &Options,
    card_path: &str,
    toy_batch: Option<&[(ToyDataset, i32)]>,
) -> Result<(), String> {
    if let Some(batch) = toy_batch {
        return fit_diagnostics_toys(model, raw_card, o, card_path, batch);
    }
    let mut m = model.clone();
    with_r_range(&mut m, o);
    let toys = if (o.save_shapes && o.with_uncertainties) || o.save_predictions_per_toy {
        o.shape_toys
    } else {
        0
    };
    // CLI-12: autoMCStats runaway-minimum scan is opt-in via `--runawayScan` (or `--deepest`),
    // never run by default and never run when `--skipBOnlyFit` is requested.
    let mut deep_start = None;
    if (o.runaway_scan || o.deepest) && !o.no_scan && !o.skip_b && m.bb.iter().any(|&b| b) {
        let b_only = diagnostics::background_only_fixed(&m);
        let local = fit(&m, &b_only, None, &crate::quiet)?;
        if let Some((name, value, gain, point)) = runaway_scan(&m, &b_only, &local) {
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
            if o.deepest {
                deep_start = Some(point);
            }
        }
    }
    let nominal_model = m.clone();
    if let Some(p) = deep_start {
        m.initial = p;
    }
    // (Minuit's covariance, from which Combine draws the uncertainties of the yields, is the fit's times twice
    // Minuit's error level; the covariance of the robust Hesse is its own)
    let drawn = if o.robust_hesse {
        1.0
    } else {
        2.0 * minuit_level(o)
    };
    let fd_opts = FitDiagnosticsOptions {
        toys,
        seed: o.seed as u64,
        skip_sb: o.skip_sb,
        robust_hesse: o.robust_hesse,
        cov_scale: drawn,
        do95: o.do95,
        save_normalizations: o.save_normalizations,
        save_predictions_per_toy: o.save_predictions_per_toy,
        init_from_bonly: o.init_from_bonly && !o.start_from_prefit,
    };
    let mut diag = if o.skip_b {
        fit_diagnostics_skip_b(&m, o, &fd_opts)?
    } else if o.robust_hesse_save.is_some() || o.robust_hesse_load.is_some() {
        // When --robustHesseSave / --robustHesseLoad is active, apply load/save on fit_s directly
        // while keeping normal fit_b and prefit yields identical.
        let mut opts_no_rh = fd_opts.clone();
        opts_no_rh.robust_hesse = false;
        let mut d = diagnostics::fit_diagnostics_profiled(
            &m,
            &diagnostics::ProfileDiagnosticsOptions {
                base: opts_no_rh,
                linearity_check: false,
                ..diagnostics::ProfileDiagnosticsOptions::default()
            },
            &combine_warn_log,
        )?;
        if let Some(fs) = d.fit_s.as_mut() {
            if let Some(load_path) = &o.robust_hesse_load {
                let loaded = crate::robust_hesse::load_robust_hesse_json(load_path)?;
                loaded.apply_to_fit(&mut fs.result)?;
            } else if let Some(save_path) = &o.robust_hesse_save {
                let captured =
                    crate::robust_hesse::apply_and_capture(&m, &mut fs.result, &combine_warn_log)?;
                crate::robust_hesse::save_robust_hesse_json(&captured, save_path)?;
            }
            let cov = diagnostics::full_covariance(&m, &fs.result) * fd_opts.cov_scale;
            let extras = YieldExtras {
                norms: fd_opts.save_normalizations,
                process_covariances: true,
                toy_predictions: fd_opts.save_predictions_per_toy,
                allow_nan_covariance: fd_opts.toys == 0,
                bin_totals_only: false,
            };
            let detail = diagnostics::yields_detailed(
                &m,
                &fs.result.point,
                &cov,
                fd_opts.toys,
                fd_opts.seed,
                false,
                fd_opts.cov_scale,
                extras,
            )?;
            fs.yields = detail.yields;
            d.norm_fit_s = fd_opts.save_normalizations.then_some(detail.norms);
            if let Some(tp) = d.predictions_per_toy.as_mut() {
                tp.fit_s = Some(detail.toy_predictions);
            }
        }
        CliDiagnostics {
            bins: d.bins,
            masked_bins: d.masked_bins,
            prefit: d.prefit,
            fit_b: Some(d.fit_b),
            fit_s: d.fit_s,
            r_err_95_lo: d.r_err_95_lo,
            r_err_95_hi: d.r_err_95_hi,
            norm_prefit: d.norm_prefit,
            norm_fit_b: d.norm_fit_b,
            norm_fit_s: d.norm_fit_s,
            predictions_per_toy: d.predictions_per_toy,
        }
    } else {
        // Combine's `FitDiagnostics` either computes toy shape uncertainties (`--saveShapes
        // --saveWithUncertainties`, `toys > 0`) or writes zero shape uncertainties (`errors = false`)
        // and never writes `diagnostics.json`, so skip the native linear-mode check here.
        let d = diagnostics::fit_diagnostics_profiled(
            &m,
            &diagnostics::ProfileDiagnosticsOptions {
                base: fd_opts.clone(),
                linearity_check: false,
                ..diagnostics::ProfileDiagnosticsOptions::default()
            },
            &combine_warn_log,
        )?;
        CliDiagnostics {
            bins: d.bins,
            masked_bins: d.masked_bins,
            prefit: d.prefit,
            fit_b: Some(d.fit_b),
            fit_s: d.fit_s,
            r_err_95_lo: d.r_err_95_lo,
            r_err_95_hi: d.r_err_95_hi,
            norm_prefit: d.norm_prefit,
            norm_fit_b: d.norm_fit_b,
            norm_fit_s: d.norm_fit_s,
            predictions_per_toy: d.predictions_per_toy,
        }
    };
    if o.deepest && !o.skip_b {
        // pre-fit means the card's nominal point, wherever the fit started
        let pre_extras = YieldExtras {
            norms: o.save_normalizations,
            process_covariances: false,
            toy_predictions: false,
            allow_nan_covariance: false,
            bin_totals_only: false,
        };
        let prior = diagnostics::prior_covariance(&nominal_model);
        let pre = diagnostics::yields_detailed(
            &nominal_model,
            &nominal_model.with_value(&nominal_model.initial, &nominal_model.poi, 1.0)?,
            &prior,
            fd_opts.toys,
            fd_opts.seed,
            true,
            1.0,
            pre_extras,
        )?;
        diag.prefit = pre.yields;
        if o.save_normalizations {
            diag.norm_prefit = Some(pre.norms);
        }
    }
    let m = nominal_model;
    let mut nuisances = tree_nuisances_opt(raw_card, &m);
    // Combine makes its pre-fit shapes when the card has a constrained nuisance, held or not
    let has_prefit = nuisances.iter().any(|n| n.constrained);
    for n in &mut nuisances {
        n.frozen = match n.param {
            Param::Model(k) => m.constant.contains(&k),
            Param::Bin(j) => m.bb_frozen[j].is_some(),
        };
    }
    // nll_min is measured from where the run starts: the values of --setParameters, r = 0
    // (or 0.0 when `--X-rtd REMOVE_CONSTANT_ZERO_POINT=1` is set).
    let nll0 = if o.rtd.remove_constant_zero_point {
        0.0
    } else {
        m.nll_prefit(&m.with_value(&m.initial, &m.poi, 0.0)?)
    };
    let fb = diag.fit_b.as_ref().map(|f| &f.result);
    // A background-only fit in which nothing floats (no nuisance, or every one frozen; the bins' MC-statistics
    // parameters are not the minimiser's, unless Combine is told to minimise them itself) is no fit to Combine's
    // minimiser: its tree is that of a failed fit, with the NLL where it is, and the file has no shapes_fit_b
    let b_unfitted = match fb {
        Some(fb) => only_r_floats(&m, o, &fb.names)?,
        None => false,
    };
    if let Some(fb) = fb {
        if !b_unfitted {
            check_fit_quality("FitDiagnostics (fit_b)", fb, Some(&m), false)?;
        }
    }
    if let Some(fs) = &diag.fit_s {
        check_fit_quality("FitDiagnostics (fit_s)", &fs.result, Some(&m), false)?;
    }
    let mut trees = vec![match fb {
        None => unfitted_tree("tree_fit_b", &m, &nuisances, 0.0, -1.0, None),
        Some(fb) if b_unfitted => {
            unfitted_tree("tree_fit_b", &m, &nuisances, 0.0, fb.nll - nll0, None)
        }
        Some(fb) => fit_tree(
            "tree_fit_b",
            &m,
            &nuisances,
            fb,
            nll0,
            (0.0, 0.0, 0.0, 0.0),
            None,
        ),
    }];
    println!("\n --- FitDiagnostics ---");
    if diag.masked_bins.iter().any(|&masked| masked) {
        let masked_list: Vec<String> = diag
            .bins
            .iter()
            .enumerate()
            .filter(|(i, _)| diag.masked_bins.get(*i).copied().unwrap_or(false))
            .map(|(_, name)| format!("[MASKED] {name}"))
            .collect();
        println!(
            "Masked bins (excluded from fit and chi2): {}",
            masked_list.join(", ")
        );
    }
    let toy = active_i_toy(o);
    let mut rows = Vec::new();
    let poi_idx = m.primary_poi();
    if let Some(fs) = &diag.fit_s {
        let r_hat = fs.result.point[poi_idx];
        // rErr: the error Minuit gives r in its range, from r's variance with what the fit holds at a bound held
        // there, or on a bound itself from the slope of the NLL
        let sigma = crate::diagnostics::full_covariance(&m, &fs.result)[(poi_idx, poi_idx)].sqrt();
        let slope = if fs.result.at_bound.contains(&m.poi) {
            Some(m.nll_and_grad(&fs.result.point).1[poi_idx])
        } else {
            None
        };
        // (--robustHesse gives r the error of its own covariance, on a bound too, without Minuit's transformation)
        let r_err = match fs.result.names.iter().position(|n| *n == m.poi) {
            None => 0.0,
            Some(at) if o.robust_hesse => fs.result.errors[at],
            Some(_) => minuit_error(r_hat, m.bounds[poi_idx], sigma, slope, minuit_level(o)),
        };
        // Combine's robust Hesse puts a fit result of its own in the place of the fit's, and that one has no
        // interval of r: FitDiagnostics then reports the distances to the ends of r's range. So it does where the
        // robust fit finds no end (`ROBUST_FIT_UNFOUND`)
        let unfound = o.robust_fit && only_r_floats(&m, o, &fs.result.names)?;
        let minos = o.minos.to_ascii_lowercase();
        let (lo, hi) = if o.robust_hesse {
            eprintln!("combine: --robustHesse: r's interval is the distance to each end of its range, as Combine's is then (its robust Hesse result has no interval); run without --robustHesse for the 68% interval");
            (r_hat - m.bounds[poi_idx].0, m.bounds[poi_idx].1 - r_hat)
        } else if unfound {
            eprintln!("{ROBUST_FIT_UNFOUND}");
            (r_hat - m.bounds[poi_idx].0, m.bounds[poi_idx].1 - r_hat)
        } else if minos == "none" {
            (
                (r_hat - m.bounds[poi_idx].0).min(r_err).max(0.0),
                (m.bounds[poi_idx].1 - r_hat).min(r_err).max(0.0),
            )
        } else {
            r_interval_with_opts(&m, r_hat, interval_rise(o), o)?
        };
        println!(
            "Best fit {}: {}  {}/+{}  (68% CL)",
            m.poi,
            g(r_hat, 6),
            g(-lo, 6),
            g(hi, 6)
        );
        if minos == "all" && !o.robust_hesse && !unfound {
            let floating_nuis: Vec<String> = (0..m.names.len())
                .filter(|&k| !m.pois.contains(&k) && !m.constant.contains(&k))
                .map(|k| m.names[k].clone())
                .collect();
            if !floating_nuis.is_empty() {
                let minos_opts = MultiDimOptions {
                    algo: MultiDimAlgo::Singles,
                    parameters: floating_nuis,
                    float_other_pois: true,
                    robust_fit: o.robust_fit,
                    combine_exact_68: o.no_analytic,
                    tolerance: effective_crossing_tol(o),
                    ..MultiDimOptions::default()
                };
                if let Ok(minos_res) = multidim::multi_dim_fit(&m, &minos_opts, &crate::quiet) {
                    println!("MINOS nuisance 68% intervals:");
                    for iv in &minos_res.singles_intervals {
                        println!(
                            "   {} :  {:+8.3}   {:+6.3}/{:+6.3} (68% MINOS)",
                            iv.name, iv.best, -iv.err_lo_68, iv.err_hi_68
                        );
                    }
                }
            }
        }
        let bounds_95 = if o.do95 {
            let (lo95, hi95) = if o.robust_hesse || unfound {
                (r_hat - m.bounds[poi_idx].0, m.bounds[poi_idx].1 - r_hat)
            } else if minos == "none" {
                let e95 = 1.959_963_984_540_054 * r_err;
                (
                    (r_hat - m.bounds[poi_idx].0).min(e95).max(0.0),
                    (m.bounds[poi_idx].1 - r_hat).min(e95).max(0.0),
                )
            } else if let (Some(a), Some(b)) = (diag.r_err_95_lo, diag.r_err_95_hi) {
                (a, b)
            } else {
                r_interval_with_opts(&m, r_hat, diagnostics::delta_nll_95(), o)?
            };
            println!(
                "Best fit {}: {}  {}/+{}  (95% CL)",
                m.poi,
                g(r_hat, 6),
                g(-lo95, 6),
                g(hi95, 6)
            );
            Some((lo95, hi95))
        } else {
            None
        };
        // with the background-only fit skipped, Combine subtracts its unset NLL, -1
        let ratio = match fb {
            None => fs.result.nll - nll0 + 1.0,
            Some(fb) => fs.result.nll - fb.nll,
        };
        trees.push(fit_tree(
            "tree_fit_sb",
            &m,
            &nuisances,
            &fs.result,
            nll0,
            (r_hat, r_err, lo, hi),
            Some(ratio),
        ));
        rows.push((r_hat, 0.0, toy, 0.5f32));
        rows.push((r_hat - lo, 0.0, toy, 0.16));
        rows.push((r_hat + hi, 0.0, toy, 0.84));
        if let Some((lo95, hi95)) = bounds_95 {
            rows.push((r_hat - lo95, 0.0, toy, 0.025));
            rows.push((r_hat + hi95, 0.0, toy, 0.975));
        }
        rows.push((
            r_hat,
            if o.robust_hesse || unfound {
                r_err
            } else {
                hi.max(lo).max(r_err)
            },
            toy,
            -1.0,
        ));
    } else {
        println!("Done with the background-only fit ({} = 0)", m.poi);
        trees.push(unfitted_tree(
            "tree_fit_sb",
            &m,
            &nuisances,
            1.0,
            -1.0,
            Some(-1.0),
        ));
    }
    let fd_stem = fit_diagnostics_stem(o);
    if o.save_normalizations {
        let norms_path = PathBuf::from(format!("{fd_stem}.norms.json"));
        let to_obj = |entries: &[diagnostics::NormEntry]| {
            let mut map = serde_json::Map::new();
            for e in entries {
                map.insert(format!("{}/{}", e.channel, e.process), e.to_json());
            }
            serde_json::Value::Object(map)
        };
        let mut root_obj = serde_json::Map::new();
        if let Some(np) = &diag.norm_prefit {
            root_obj.insert("norm_prefit".into(), to_obj(np));
        }
        if let Some(nb) = &diag.norm_fit_b {
            root_obj.insert("norm_fit_b".into(), to_obj(nb));
        }
        if let Some(ns) = &diag.norm_fit_s {
            root_obj.insert("norm_fit_s".into(), to_obj(ns));
        }
        let text = serde_json::to_string_pretty(&serde_json::Value::Object(root_obj))
            .map_err(|e| format!("{}: {e}", norms_path.display()))?;
        std::fs::write(&norms_path, text + "\n")
            .map_err(|e| format!("{}: {e}", norms_path.display()))?;
        eprintln!(
            "combine: --saveNormalizations: the norm_prefit, norm_fit_b and norm_fit_s sets are RooFit objects and are not written (--saveShapes writes each process's histogram, whose integral is its normalisation); wrote JSON summary to {}",
            norms_path.display()
        );
    }
    if o.save_predictions_per_toy {
        if let Some(preds) = &diag.predictions_per_toy {
            let preds_path = PathBuf::from(format!("{fd_stem}.predictions_per_toy.json"));
            let text = serde_json::to_string_pretty(&preds.to_json())
                .map_err(|e| format!("{}: {e}", preds_path.display()))?;
            std::fs::write(&preds_path, text + "\n")
                .map_err(|e| format!("{}: {e}", preds_path.display()))?;
            let n_toy_preds = if !preds.fit_b.is_empty() {
                preds.fit_b.len()
            } else if let Some(fs) = &preds.fit_s {
                fs.len()
            } else {
                preds.prefit.len()
            };
            println!(
                "Saved per-toy predictions ({n_toy_preds} toys) to {}",
                preds_path.display()
            );
        }
    }
    // the pre-fit tree: every nuisance at its starting value. Without a nuisance Combine's has no branch, which
    // cannot be written: the file is then without the tree
    let zeros = vec![0.0; m.bins.len()];
    let prefit = nuisance_columns(&nuisances, &m, Some((&m.initial, &zeros)));
    if prefit.is_empty() {
        eprintln!(
            "{}: no nuisance parameter: Combine's tree_prefit has no branch then, and is not written",
            o.card
        );
    } else {
        trees.push(Tree::new("tree_prefit", prefit));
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
        if has_prefit {
            dirs.push((
                "shapes_prefit",
                shapes_dir(&m, &channels, &diag.prefit, o.with_uncertainties),
            ));
        }
        if let Some(fb_entry) = &diag.fit_b {
            if !b_unfitted {
                dirs.push((
                    "shapes_fit_b",
                    shapes_dir(&m, &channels, &fb_entry.yields, o.with_uncertainties),
                ));
            }
        }
        if let Some(fs) = &diag.fit_s {
            dirs.push((
                "shapes_fit_s",
                shapes_dir(&m, &channels, &fs.yields, o.with_uncertainties),
            ));
        }
    }
    // Combine's order: the directories, then the trees, the s+b fit's first
    trees.swap(0, 1);
    write(&PathBuf::from(format!("{fd_stem}.root")), dirs, trees)?;
    let best_fit_ref = diag.fit_s.as_ref().map(|f| &f.result).or(fb);
    let mut lim_tree = limit_tree(&rows, mh(o), o.seed);
    if o.save_nll {
        let n_rows = rows.len();
        let best_nll_delta = best_fit_ref.map_or(-1.0, |f| f.nll - nll0);
        lim_tree.columns.push((
            "nll".into(),
            Column::F32(vec![best_nll_delta as f32; n_rows]),
        ));
        lim_tree
            .columns
            .push(("nll0".into(), Column::F32(vec![nll0 as f32; n_rows])));
    }
    lim_tree = finalize_limit_tree(lim_tree, &m, o, best_fit_ref)?;
    let root_path = file_name(o, "FitDiagnostics");
    let asimov_toys = asimov_saved_toy(&m, o);
    write_result_with_toys(
        &root_path,
        lim_tree,
        &m,
        o,
        asimov_toys.as_deref().map(|ts| (ts, true)),
    )?;
    if o.save_workspace {
        save_workspace_snapshot(&root_path, card_path, &m, best_fit_ref, &o.method, mh(o))?;
    }
    Ok(())
}

/// Parametric & discrete-profiling `FitDiagnostics` / `MaxLikelihoodFit` CLI entry point.
pub(super) fn wave3_fit_diagnostics(dm: &DiscreteModel, o: &Options) -> Result<(), String> {
    let poi_idx = dm.base.primary_poi()?;
    let poi_name = dm.base.names[poi_idx].clone();
    let floating_discrete = has_floating_discrete(dm);
    let mat_default = materialize_locked(dm)?;
    let nll0 = if o.rtd.remove_constant_zero_point {
        0.0
    } else {
        mat_default.nll(&mat_default.nominal(0.0))
    };
    let toy = active_i_toy(o);

    // 1. Background-only fit (POI = 0)
    let (fit_b, combo_b, pen_nll_b) = if o.skip_b {
        (None, None, f64::NAN)
    } else if floating_discrete {
        let fb = discrete::fit_discrete(
            dm,
            &[(poi_name.clone(), 0.0)],
            EnvelopeStrategy::Auto,
            &combine_warn_log,
        )?;
        check_fit_quality("FitDiagnostics (fit_b)", &fb.best_fit, None, false)?;
        let pen = fb.penalized_nll;
        (Some(fb.best_fit), Some(fb.best_combo), pen)
    } else {
        let fb = parametric::fit_parametric(
            &mat_default,
            &[(poi_name.clone(), 0.0)],
            None,
            &combine_warn_log,
        )?;
        check_fit_quality("FitDiagnostics (fit_b)", &fb, None, false)?;
        let nll = fb.nll;
        (Some(fb), Some(dm.default_combo()), nll)
    };

    // 2. Signal + Background fit
    println!("\n --- FitDiagnostics ---");
    let mut rows = Vec::new();
    let mut row_combos: Vec<Vec<usize>> = Vec::new();
    let mut best_fit_for_track: Option<FitResult> = None;

    let mut push_sb_summary =
        |r_hat: f64,
         r_err: f64,
         lo: f64,
         hi: f64,
         best_combo: &[usize],
         lo68_c: Vec<usize>,
         hi68_c: Vec<usize>,
         bounds_95: Option<(f64, f64, Vec<usize>, Vec<usize>)>| {
            println!(
                "Best fit {poi_name}: {}  {}/+{}  (68% CL)",
                g(r_hat, 6),
                g(-lo, 6),
                g(hi, 6)
            );
            if let Some((lo95, hi95, _, _)) = &bounds_95 {
                println!(
                    "Best fit {poi_name}: {}  {}/+{}  (95% CL)",
                    g(r_hat, 6),
                    g(-lo95, 6),
                    g(*hi95, 6)
                );
            }
            rows.push((r_hat, 0.0, toy, 0.5f32));
            row_combos.push(best_combo.to_vec());
            rows.push((r_hat - lo, 0.0, toy, 0.16f32));
            row_combos.push(lo68_c);
            rows.push((r_hat + hi, 0.0, toy, 0.84f32));
            row_combos.push(hi68_c);
            if let Some((lo95, hi95, lo95_c, hi95_c)) = bounds_95 {
                rows.push((r_hat - lo95, 0.0, toy, 0.025f32));
                row_combos.push(lo95_c);
                rows.push((r_hat + hi95, 0.0, toy, 0.975f32));
                row_combos.push(hi95_c);
            }
            rows.push((r_hat, hi.max(lo).max(r_err), toy, -1.0f32));
            row_combos.push(best_combo.to_vec());
        };

    let tree_sb = if o.skip_sb {
        println!("Done with the background-only fit ({poi_name} = 0)");
        wave3_fit_tree(
            "tree_fit_sb",
            dm,
            &poi_name,
            None,
            None,
            nll0,
            (1.0, 0.0, 0.0, 0.0),
            Some(-1.0),
        )
    } else if floating_discrete {
        let fs = discrete::fit_discrete(dm, &[], EnvelopeStrategy::Auto, &combine_warn_log)?;
        check_fit_quality("FitDiagnostics (fit_s)", &fs.best_fit, None, false)?;
        let r_hat = fs.best_fit.point[poi_idx];
        let r_err = fs
            .best_fit
            .names
            .iter()
            .position(|n| n == &poi_name)
            .map_or(0.0, |p| fs.best_fit.errors[p]);
        let ((lo68_x, lo68_c), (hi68_x, hi68_c)) = if o.minos.eq_ignore_ascii_case("none") {
            let (lo_b, hi_b) = dm.base.bounds[poi_idx];
            (
                ((r_hat - r_err).max(lo_b), fs.best_combo.clone()),
                ((r_hat + r_err).min(hi_b), fs.best_combo.clone()),
            )
        } else {
            discrete_poi_interval(dm, &poi_name, &fs, DELTA_NLL_1SIGMA, EnvelopeStrategy::Auto)?
        };
        let lo = (r_hat - lo68_x).max(0.0);
        let hi = (hi68_x - r_hat).max(0.0);
        let bounds_95 = if o.do95 {
            let ((lo95_x, lo95_c), (hi95_x, hi95_c)) =
                discrete_poi_interval(dm, &poi_name, &fs, DELTA_NLL_95_1D, EnvelopeStrategy::Auto)?;
            Some((
                (r_hat - lo95_x).max(0.0),
                (hi95_x - r_hat).max(0.0),
                lo95_c,
                hi95_c,
            ))
        } else {
            None
        };
        push_sb_summary(
            r_hat,
            r_err,
            lo,
            hi,
            &fs.best_combo,
            lo68_c,
            hi68_c,
            bounds_95,
        );
        if !dm.slots.is_empty() {
            let desc: Vec<String> = dm
                .slots
                .iter()
                .zip(&fs.best_combo)
                .zip(&fs.best_labels)
                .map(|((slot, &idx), lbl)| format!("{} = {idx} ({lbl})", slot.index_name))
                .collect();
            println!(
                "Best discrete PDF: {}  (penalized NLL = {}, penalty = {})",
                desc.join(", "),
                g(fs.penalized_nll, 6),
                g(fs.penalty, 4)
            );
        }
        let ratio = if o.skip_b {
            fs.penalized_nll - nll0 + 1.0
        } else {
            fs.penalized_nll - pen_nll_b
        };
        let tree = wave3_fit_tree(
            "tree_fit_sb",
            dm,
            &poi_name,
            Some(&fs.best_fit),
            Some(&fs.best_combo),
            nll0,
            (r_hat, r_err, lo, hi),
            Some(ratio),
        );
        best_fit_for_track = Some(fs.best_fit);
        tree
    } else {
        let fs = parametric::fit_parametric(&mat_default, &[], None, &combine_warn_log)?;
        check_fit_quality("FitDiagnostics (fit_s)", &fs, None, false)?;
        let singles = parametric::singles_parametric(
            &mat_default,
            std::slice::from_ref(&poi_name),
            &[],
            &crate::quiet,
        )?;
        let iv = &singles[0];
        let r_hat = iv.best;
        let r_err = if iv.hesse_err.is_finite() {
            iv.hesse_err
        } else {
            0.0
        };
        let (lo, hi) = if o.minos.eq_ignore_ascii_case("none") {
            let (lo_b, hi_b) = dm.base.bounds[poi_idx];
            (
                (r_hat - lo_b).min(r_err).max(0.0),
                (hi_b - r_hat).min(r_err).max(0.0),
            )
        } else {
            (iv.err_lo_68, iv.err_hi_68)
        };
        let def_c = dm.default_combo();
        let bounds_95 = o.do95.then(|| {
            (
                (r_hat - iv.lo_95).max(0.0),
                (iv.hi_95 - r_hat).max(0.0),
                def_c.clone(),
                def_c.clone(),
            )
        });
        push_sb_summary(
            r_hat,
            r_err,
            lo,
            hi,
            &def_c,
            def_c.clone(),
            def_c.clone(),
            bounds_95,
        );
        let ratio = if o.skip_b {
            fs.nll - nll0 + 1.0
        } else {
            fs.nll - pen_nll_b
        };
        let tree = wave3_fit_tree(
            "tree_fit_sb",
            dm,
            &poi_name,
            Some(&fs),
            Some(&def_c),
            nll0,
            (r_hat, r_err, lo, hi),
            Some(ratio),
        );
        best_fit_for_track = Some(fs);
        tree
    };

    let tree_b = wave3_fit_tree(
        "tree_fit_b",
        dm,
        &poi_name,
        fit_b.as_ref(),
        combo_b.as_deref(),
        nll0,
        (0.0, 0.0, 0.0, 0.0),
        None,
    );

    let mut prefit_cols: Vec<(String, Column)> = Vec::new();
    let mut seen_gobs = std::collections::HashSet::new();
    for c in &dm.base.constraints {
        if seen_gobs.insert(c.index) {
            prefit_cols.push((
                format!("{}_In", dm.base.names[c.index]),
                Column::F64(vec![dm.base.gobs[c.index]]),
            ));
        }
    }
    for (idx, pname) in dm.base.names.iter().enumerate() {
        if !dm.base.constant.contains(&idx)
            && !dm.base.pois.contains(&idx)
            && !prefit_cols.iter().any(|(n, _)| n == pname)
        {
            prefit_cols.push((pname.clone(), Column::F64(vec![dm.base.initial[idx]])));
        }
    }
    let mut trees = vec![tree_sb, tree_b];
    if !prefit_cols.is_empty() {
        trees.push(Tree::new("tree_prefit", prefit_cols));
    }

    write(
        &PathBuf::from(format!("{}.root", fit_diagnostics_stem(o))),
        Vec::new(),
        trees,
    )?;

    let mut lim_tree = limit_tree(&rows, mh(o), o.seed);
    if o.save_nll {
        let best_nll = best_fit_for_track
            .as_ref()
            .or(fit_b.as_ref())
            .map_or(nll0, |f| f.nll);
        let n_rows = rows.len();
        lim_tree.columns.push((
            "nll".into(),
            Column::F32(vec![(best_nll - nll0) as f32; n_rows]),
        ));
        lim_tree
            .columns
            .push(("nll0".into(), Column::F32(vec![nll0 as f32; n_rows])));
    }
    append_wave3_extra_branches(
        &mut lim_tree,
        o,
        dm,
        (!dm.slots.is_empty()).then_some(&row_combos),
        best_fit_for_track.as_ref().or(fit_b.as_ref()),
    )?;
    let root_path = file_name(o, "FitDiagnostics");
    write_result(&root_path, lim_tree)
}
