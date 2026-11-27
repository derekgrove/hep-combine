//! The likelihood of a counting datacard, as Combine builds it, with an analytic gradient.
//!
//! ```text
//! nu_c(theta) = rate_c * exp( sum_k f(theta_k; kappa_ck) ) * prod(rateParams on c) * (r if c is signal)
//! nu_b        = sum of nu_c over the cells c of bin b
//! NLL(theta)  = sum_b [ nu_b - n_b log nu_b ]  +  sum_k theta_k^2 / 2  +  param constraints
//! ```
//!
//! f is Combine's asymmetric log-normal (`CombineMathFuncs.h` `logKappaForX`, v10.3.1):
//!
//! ```text
//! |theta| >= 0.5:  f = theta * (log kappa_up if theta >= 0 else -log kappa_down)
//! |theta| <  0.5:  f = theta * (avg + halfdiff * h(2 theta)),  h(x) = (3x^5 - 10x^3 + 15x) / 8
//! ```
//!
//! with avg, halfdiff the mean and half-difference of log kappa_up and -log kappa_down. A symmetric kappa is
//! (1/kappa, kappa), for which f = theta * log kappa everywhere.
//!
//! Parameters are one vector: `[lnN nuisances..., rateParams..., r]`. Constants (the n_b log n_b terms) are left
//! out, so NLL values differ from Combine's by a constant; differences and minima do not.
//!
//! autoMCStats, "Barlow-Beeston lite" (`CMSHistErrorPropagator.cc`, v10.3.1): a bin b gets one parameter x_b,
//!
//! ```text
//! nu_b = sum_c nu_c + T_b x_b,   T_b = sqrt( sum_c (rel_c nu_c)^2 ),   constraint x_b^2 / 2,
//! ```
//!
//! where rel_c is the relative MC error of cell c (histogram error / content), so each process's MC error scales
//! with its current normalisation. x_b is profiled in closed form (Combine's analytic Barlow-Beeston): it solves
//! `x^2 + x (T + V/T) + (V - n) = 0` (the larger root), V = sum_c nu_c.
//! Which bins get one: Combine decides at setup, from the pre-fit yields with signal left out unless
//! include-signal: no parameter if the error is 0; per-process parameters if round(sum^2 / err^2) <= threshold
//! (not supported here yet: an error names the bins); otherwise x_b.
//!
//! A bin observing 0 events may reach expectation 0 (the MC-stat parameter's boundary); its term is then mu, with
//! no log.
//!
//! Global observables (Combine's name): each Gaussian constraint is centred on one, `gobs` (its mean for real data),
//! and each Barlow-Beeston-lite parameter on its own, `bb_gobs` (0 for real data). An Asimov dataset made after a fit
//! moves them to the fitted values; the constraints become (theta - g)^2 / 2 and (x - g_b)^2 / 2, and x_b then solves
//! `x^2 + x (T + V/T - g_b) + (V - n - g_b V/T) = 0`. [`Model::with_data`] makes such a dataset's model.

use crate::datacard::{matches, AutoMcStats, Datacard};

/// The smoothstep of Combine's interpolation, h(x) = (3x^5 - 10x^3 + 15x) / 8: h(±1) = ±1, h'(±1) = h''(±1) = 0.
pub fn h(x: f64) -> f64 {
    0.125 * x * (x * x * (3.0 * x * x - 10.0) + 15.0)
}

/// The derivative of `h`.
pub fn dh(x: f64) -> f64 {
    0.125 * (15.0 * x.powi(4) - 30.0 * x * x + 15.0)
}

/// NumPy's `maximum`: NaN if either is NaN (`f64::max` would drop it).
fn np_maximum(a: f64, b: f64) -> f64 {
    if a.is_nan() || b.is_nan() {
        f64::NAN
    } else {
        a.max(b)
    }
}

/// One lnN nuisance's effects: the cells it touches and, for each, log kappa_up, -log kappa_down, and their mean
/// and half-difference (one array per quantity, so a pass over the cells reads only what it uses).
#[derive(Debug, Clone, PartialEq, Default)]
pub struct LnNColumn {
    /// Indices into `Model::cells`, ascending (u32 keeps the arrays the evaluation streams through small).
    pub cells: Vec<u32>,
    /// log kappa_up.
    pub log_hi: Vec<f64>,
    /// -log kappa_down.
    pub log_lo: Vec<f64>,
    /// (log_hi + log_lo) / 2.
    pub avg: Vec<f64>,
    /// (log_hi - log_lo) / 2.
    pub halfdiff: Vec<f64>,
}

/// How one nuisance's value enters the exponent of every cell it touches: f = avg a + halfdiff b + log_hi c +
/// log_lo d, and df/dtheta = avg da + halfdiff db + log_hi dc + log_lo dd. Within |theta| < 0.5 only (a, b) are
/// non-zero, beyond it only c (theta >= 0) or d (theta < 0).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Coefficients {
    /// Coefficient of avg in f: theta inside |theta| < 0.5.
    pub a: f64,
    /// Coefficient of halfdiff in f: theta h(2 theta) inside |theta| < 0.5.
    pub b: f64,
    /// Coefficient of log kappa_up in f: theta when theta >= 0.5.
    pub c: f64,
    /// Coefficient of -log kappa_down in f: theta when theta <= -0.5.
    pub d: f64,
    /// d a / d theta.
    pub da: f64,
    /// d b / d theta = h(2 theta) + 2 theta h'(2 theta).
    pub db: f64,
    /// d c / d theta.
    pub dc: f64,
    /// d d / d theta.
    pub dd: f64,
}

impl Coefficients {
    /// The coefficients at `theta`.
    pub fn at(theta: f64) -> Self {
        let zero = Coefficients {
            a: 0.0,
            b: 0.0,
            c: 0.0,
            d: 0.0,
            da: 0.0,
            db: 0.0,
            dc: 0.0,
            dd: 0.0,
        };
        if theta.abs() < 0.5 {
            let x = 2.0 * theta;
            Coefficients {
                a: theta,
                b: theta * h(x),
                da: 1.0,
                db: h(x) + x * dh(x),
                ..zero
            }
        } else if theta >= 0.0 {
            Coefficients {
                c: theta,
                dc: 1.0,
                ..zero
            }
        } else {
            Coefficients {
                d: theta,
                dd: 1.0,
                ..zero
            }
        }
    }
}

impl LnNColumn {
    /// Combine's `logKappaForX` at `theta` for the `i`-th cell of this nuisance: the exponent f(theta) it adds to
    /// the cell's yield, and df/dtheta.
    pub fn log_kappa(&self, i: usize, theta: f64) -> (f64, f64) {
        let k = Coefficients::at(theta);
        let f = self.avg[i] * k.a
            + self.halfdiff[i] * k.b
            + self.log_hi[i] * k.c
            + self.log_lo[i] * k.d;
        let df = self.avg[i] * k.da
            + self.halfdiff[i] * k.db
            + self.log_hi[i] * k.dc
            + self.log_lo[i] * k.dd;
        (f, df)
    }
}

/// A Gaussian constraint on parameter `index`: mean, sigma below the mean, sigma above.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Constraint {
    /// The constrained parameter (index into `Model::names`).
    pub index: usize,
    /// Mean of the Gaussian.
    pub mean: f64,
    /// Its width below the mean.
    pub sigma_down: f64,
    /// Its width above the mean.
    pub sigma_up: f64,
}

/// The likelihood of one datacard.
#[derive(Debug, Clone)]
pub struct Model {
    /// Channel names, as in the card.
    pub bins: Vec<String>,
    /// (bin, process) of each cell, in the order of the rate line.
    pub cells: Vec<(String, String)>,
    /// The bin of each cell (index into `bins`).
    pub cell_bin: Vec<usize>,
    /// The rate line.
    pub rate: Vec<f64>,
    /// Whether each cell is a signal process (scaled by r).
    pub is_signal: Vec<bool>,
    /// Observed count of each bin.
    pub n_obs: Vec<f64>,
    /// Names of the lnN nuisances (the first `n_lnn` parameters).
    pub lnn_names: Vec<String>,
    /// The effects of each lnN nuisance, in the order of `lnn_names`.
    pub lnn: Vec<LnNColumn>,
    /// Names of the rateParams (the next `n_rp` parameters).
    pub rp_names: Vec<String>,
    /// For each cell, the rateParams scaling it (indices into `rp_names`, ascending).
    pub cell_rate_params: Vec<Vec<usize>>,
    /// For each rateParam, the cells it scales (ascending).
    pub rate_param_cells: Vec<Vec<usize>>,
    /// The parameter of interest's name (`r`), always the last parameter.
    pub poi: String,
    /// All parameter names: lnN nuisances, rateParams, then the POI.
    pub names: Vec<String>,
    /// Number of lnN nuisances.
    pub n_lnn: usize,
    /// Number of rateParams.
    pub n_rp: usize,
    /// Starting values: 0 for nuisances, each rateParam's initial value, r = 1.
    pub initial: Vec<f64>,
    /// (min, max) of each parameter; infinite where unbounded. r is kept >= 0, as in Combine.
    pub bounds: Vec<(f64, f64)>,
    /// Gaussian constraints: every lnN nuisance (0, 1), then the param lines (on any parameter).
    pub constraints: Vec<Constraint>,
    /// The global observable of every parameter (the centre of its constraint; 0 for unconstrained ones).
    pub gobs: Vec<f64>,
    /// Bins with a Barlow-Beeston-lite parameter.
    pub bb: Vec<bool>,
    /// The global observable of each bin's Barlow-Beeston-lite parameter (0 for real data).
    pub bb_gobs: Vec<f64>,
    /// Relative MC error of each cell (histogram error / content; 0 without one).
    pub rel_err: Vec<f64>,
    /// The card's nuisance groups (name and members, in the order first defined).
    pub groups: Vec<(String, Vec<String>)>,
    /// Templates of channels with histograms; a cell in none has unit shape 1.
    pub templates: Vec<Template>,
    /// Parameters with a Poisson constraint (gmN, per-process MC statistics): In = gobs, as Combine's noRounding Poisson.
    pub poisson: Vec<usize>,
    /// Per-process MC-statistics parameters.
    pub cell_stats: Vec<CellStat>,
    /// rateParams defined by formulas.
    pub formulas: Vec<Formula>,
    /// The channel of each bin (differs from `bins` when a channel holds several histogram bins).
    pub channel_of: Vec<String>,
}

/// How a template's bins relate to its rate: Combine's two binned evaluation paths.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum TemplateMode {
    /// Plain channels (`FastVerticalInterpHistPdf2`): morph the unit-normalised density, crop at 1e-9, renormalise.
    Density,
    /// Channels with autoMCStats (`CMSHistFunc`): morph in events, crop at 1e-9, no renormalisation.
    Events,
}

/// One shape systematic of a template.
#[derive(Debug, Clone)]
pub struct Morph {
    pub name: String,
    /// Index of its nuisance (resolved by `Model::build`).
    pub param: usize,
    pub scale: f64,
    /// The range of the smooth interpolation.
    pub region: f64,
    /// hi - lo and hi + lo per bin.
    pub diff: Vec<f64>,
    pub sum: Vec<f64>,
}

/// The bins of one (channel, process), with its shape systematics.
#[derive(Debug, Clone)]
pub struct Template {
    pub cells: Vec<usize>,
    pub h0: Vec<f64>,
    pub morphs: Vec<Morph>,
    pub mode: TemplateMode,
    /// `shapeN`: morph in log space.
    pub log: bool,
    /// The nominal integral.
    pub integral: f64,
    /// MC error per bin in the units of the coefficient.
    pub err: Vec<f64>,
}

/// Combine's smooth step S(x; R) and its derivative.
fn smooth(x: f64, r: f64) -> (f64, f64) {
    if x.abs() >= r {
        (x.signum(), 0.0)
    } else {
        let u = x / r;
        let u2 = u * u;
        (0.125 * u * (u2 * (3.0 * u2 - 10.0) + 15.0), 1.875 * (1.0 - u2).powi(2) / r)
    }
}

impl Template {
    /// The unit shape f per bin (ν = coefficient x f) at `params`, and with `seed` = Some(morph) its derivative in
    /// that morph's nuisance.
    fn shape(&self, params: &[f64], seed: Option<usize>) -> (Vec<f64>, Vec<f64>) {
        let n = self.h0.len();
        let mut h = vec![0.0; n];
        let mut dh = vec![0.0; n];
        // the sum of the morphs' terms, in events (or log events)
        for (k, m) in self.morphs.iter().enumerate() {
            let x = m.scale * params[m.param];
            let (s, ds) = smooth(x, m.region);
            for b in 0..n {
                h[b] += 0.5 * x * (m.diff[b] + s * m.sum[b]);
                if seed == Some(k) {
                    dh[b] = m.scale * 0.5 * (m.diff[b] + s * m.sum[b] + x * ds * m.sum[b]);
                }
            }
        }
        for b in 0..n {
            if self.log {
                let v = if self.h0[b] > 0.0 { self.h0[b] * h[b].exp() } else { 0.0 };
                dh[b] *= v;
                h[b] = v;
            } else {
                h[b] += self.h0[b];
            }
            if !self.log && h[b] < 1e-9 {
                h[b] = 1e-9;
                dh[b] = 0.0;
            }
        }
        let renormalise = self.mode == TemplateMode::Density || self.log;
        if renormalise {
            let (total, dtotal): (f64, f64) = (h.iter().sum(), dh.iter().sum());
            let f: Vec<f64> = h.iter().map(|v| v / total).collect();
            let df = (0..n).map(|b| (dh[b] - f[b] * dtotal) / total).collect();
            (f, df)
        } else {
            let i = self.integral;
            (h.iter().map(|v| v / i).collect(), dh.iter().map(|v| v / i).collect())
        }
    }
}

/// A per-process MC-statistics parameter (autoMCStats below its threshold).
#[derive(Debug, Clone, Copy)]
pub struct CellStat {
    pub param: usize,
    pub cell: usize,
    /// `Some(n)`: Poisson, the yield scales by param / n. `None`: Gaussian, shift param x error.
    pub poisson: Option<f64>,
}

/// A rateParam that is a formula.
#[derive(Debug, Clone)]
pub struct Formula {
    pub name: String,
    pub expr: crate::formula::Expr,
    pub args: Vec<usize>,
    pub cells: Vec<usize>,
}

/// MC statistical content and error of each cell, in the order of `Datacard::cells` (`(0, 0)` for cells without a
/// histogram), from `shapes::read_cells`.
pub type McErrors = Vec<(f64, f64)>;

impl Model {
    /// Whether parameter `k` is a flat nuisance: an `lnU` or `shapeU` line, a nuisance without a constraint, which
    /// Combine keeps in [-1, 1] with a uniform density.
    pub fn is_flat(&self, k: usize) -> bool {
        k < self.n_lnn && !self.constraints.iter().any(|c| c.index == k)
    }

    /// Build the model of `card`. `mc_errors` is needed when the card has `autoMCStats`.
    pub fn new(card: &Datacard, mc_errors: Option<&McErrors>) -> Result<Model, String> {
        Self::build(card, mc_errors, None)
    }

    /// `new`, for a card made by `shapes::expand`.
    pub fn build(card: &Datacard, mc_errors: Option<&McErrors>, expanded: Option<crate::shapes::Expanded>) -> Result<Model, String> {
        let bins = card.bins.clone();
        let cells = card.cells.clone();
        let cell_bin: Vec<usize> = cells
            .iter()
            .map(|(b, _)| {
                bins.iter()
                    .position(|x| x == b)
                    .expect("the reader checks every cell's bin")
            })
            .collect();
        let mut rate = card.rates.clone();
        for g in &card.gammas {
            for &(c, alpha) in &g.alphas {
                rate[c] = alpha;
            }
        }
        let is_signal: Vec<bool> = cells
            .iter()
            .map(|(_, p)| card.signals.contains(p))
            .collect();
        let n_obs = card.observation.clone();

        // lnN effects as a list of (cell, nuisance, log kappa_up, -log kappa_down)
        let lnn_names: Vec<String> = card.lognormals.iter().map(|l| l.name.clone()).collect();
        let mut lnn = Vec::new();
        for ln in &card.lognormals {
            let mut column = LnNColumn::default();
            for e in &ln.effects {
                let (log_hi, log_lo) = (e.kappa_up.ln(), -e.kappa_down.ln());
                column.cells.push(e.cell as u32);
                column.log_hi.push(log_hi);
                column.log_lo.push(log_lo);
                column.avg.push(0.5 * (log_hi + log_lo));
                column.halfdiff.push(0.5 * (log_hi - log_lo));
            }
            lnn.push(column);
        }

        // rateParams: which cells each one scales
        // an extArg or gmN is a rateParam-like factor; gmN starts at N + 1 with a Poisson constraint
        let mut rate_params = card.rate_params.clone();
        for g in &card.gammas {
            rate_params.push(crate::datacard::RateParam {
                name: g.name.clone(),
                targets: Vec::new(),
                initial: g.n + 1.0,
                bounds: Some((0.0, f64::INFINITY)),
            });
        }
        for (name, value, range) in &card.ext_args {
            if !rate_params.iter().any(|r| r.name == *name) {
                rate_params.push(crate::datacard::RateParam { name: name.clone(), targets: Vec::new(), initial: *value, bounds: *range });
            }
        }
        // A param line makes its parameter before the rateParam and extArg lines are read (ModelTools.py: doNuisances,
        // then doExtArgs and doRateParams, which leave alone a parameter already made): it starts at the mean, in the
        // line's own range or 4 sigma either side of the mean, whatever a rateParam line of its name says, which only
        // tells what it scales. A parameter named by a param line alone can be the argument of a formula.
        for p in &card.params {
            if lnn_names.contains(&p.name) {
                continue;
            }
            match rate_params.iter_mut().find(|r| r.name == p.name) {
                Some(r) => (r.initial, r.bounds) = (p.mean, Some(p.bounds())),
                None => rate_params.push(crate::datacard::RateParam { name: p.name.clone(), targets: Vec::new(), initial: p.mean, bounds: Some(p.bounds()) }),
            }
        }
        let rp_names: Vec<String> = rate_params.iter().map(|rp| rp.name.clone()).collect();
        let mut cell_rate_params = vec![Vec::new(); cells.len()];
        let mut rate_param_cells = vec![Vec::new(); rp_names.len()];
        let channel_of: Vec<String> = expanded.as_ref().map(|e| e.channel_of.clone()).unwrap_or_else(|| bins.clone());
        let bin_index: std::collections::HashMap<&str, usize> = bins.iter().enumerate().map(|(j, b)| (b.as_str(), j)).collect();
        let channel = |b: &String| -> String { bin_index.get(b.as_str()).map_or(b.clone(), |&j| channel_of[j].clone()) };
        for g in &card.gammas {
            let j = rp_names.iter().position(|n| *n == g.name).unwrap();
            for &(c, _) in &g.alphas {
                cell_rate_params[c].push(j);
                rate_param_cells[j].push(c);
            }
        }
        // exact (channel, process) targets through a table: framework cards have thousands of them
        let mut by_cell: std::collections::HashMap<(String, &str), Vec<usize>> = std::collections::HashMap::new();
        for (i, (b, p)) in cells.iter().enumerate() {
            by_cell.entry((channel(b), p.as_str())).or_default().push(i);
        }
        let wild = |s: &str| s.contains(['*', '?', '[']);
        for (j, rp) in rate_params.iter().enumerate() {
            let mut hit: Vec<usize> = Vec::new();
            for (bpat, ppat) in &rp.targets {
                if wild(bpat) || wild(ppat) {
                    for (i, (b, p)) in cells.iter().enumerate() {
                        if matches(bpat, &channel(b)) && matches(ppat, p) {
                            hit.push(i);
                        }
                    }
                } else if let Some(list) = by_cell.get(&(bpat.clone(), ppat.as_str())) {
                    hit.extend(list);
                }
            }
            hit.sort_unstable();
            hit.dedup();
            for i in hit {
                cell_rate_params[i].push(j);
                rate_param_cells[j].push(i);
            }
        }

        let poi = "r".to_string();
        let n_lnn = lnn_names.len();
        let n_rp = rp_names.len();
        let mut names = lnn_names.clone();
        names.extend(rp_names.iter().cloned());
        names.push(poi.clone());
        let mut initial = vec![0.0; n_lnn];
        initial.extend(rate_params.iter().map(|rp| rp.initial));
        initial.push(1.0);
        let unbounded = (f64::NEG_INFINITY, f64::INFINITY);
        let mut bounds: Vec<(f64, f64)> = card.lognormals.iter().map(|l| if l.flat { (-1.0, 1.0) } else { unbounded }).collect();
        bounds.extend(
            rate_params
                .iter()
                .map(|rp| rp.bounds.unwrap_or(unbounded)),
        );
        bounds.push((0.0, f64::INFINITY)); // r >= 0, as in Combine (its default range is [0, 20], widened as needed)

        // Gaussian constraints: every lnN nuisance (0, 1), plus param lines (on any parameter)
        let mut constraints: Vec<Constraint> = (0..n_lnn)
            .filter(|&k| !card.lognormals[k].flat)
            .map(|k| Constraint {
                index: k,
                mean: 0.0,
                sigma_down: 1.0,
                sigma_up: 1.0,
            })
            .collect();
        for p in &card.params {
            let Some(index) = names.iter().position(|n| *n == p.name) else {
                return Err(format!("param {}: no such parameter in the model", p.name));
            };
            let c = Constraint {
                index,
                mean: p.mean,
                sigma_down: p.sigma_down,
                sigma_up: p.sigma_up,
            };
            match constraints.iter_mut().find(|c| c.index == index) {
                Some(existing) => *existing = c,
                None => constraints.push(c),
            }
        }

        // global observables: the centre of each constraint; an Asimov dataset made after a fit moves them
        let mut gobs = vec![0.0; names.len()];
        for c in &constraints {
            gobs[c.index] = c.mean;
        }

        let mut poisson = Vec::new();
        for g in &card.gammas {
            let j = names.iter().position(|n| *n == g.name).unwrap();
            gobs[j] = g.n;
            poisson.push(j);
        }
        let mut formulas = Vec::new();
        for f in &card.formulas {
            let mut args = Vec::new();
            for a in &f.args {
                let Some(k) = names.iter().position(|n| n == a) else {
                    return Err(format!("rateParam {}: {a} is not a parameter of the model", f.name));
                };
                args.push(k);
            }
            let cells_of: Vec<usize> = (0..cells.len()).filter(|&i| {
                let b = channel(&cells[i].0);
                f.targets.iter().any(|(bp, pp)| matches(bp, &b) && matches(pp, &cells[i].1))
            }).collect();
            formulas.push(Formula { name: f.name.clone(), expr: f.expr.clone(), args, cells: cells_of });
        }
        let mut templates = expanded.map(|e| e.templates).unwrap_or_default();
        for t in &mut templates {
            for m in &mut t.morphs {
                m.param = names.iter().position(|n| *n == m.name).ok_or("a shape systematic has no parameter")?;
            }
        }

        let n_bins = bins.len();
        let n_cells = cells.len();
        let mut model = Model {
            templates,
            poisson,
            cell_stats: Vec::new(),
            formulas,
            channel_of,
            bins,
            cells,
            cell_bin,
            rate,
            is_signal,
            n_obs,
            lnn_names,
            lnn,
            rp_names,
            cell_rate_params,
            rate_param_cells,
            poi,
            names,
            n_lnn,
            n_rp,
            initial,
            bounds,
            constraints,
            gobs,
            bb: vec![false; n_bins],
            bb_gobs: vec![0.0; n_bins],
            rel_err: vec![0.0; n_cells],
            groups: card.groups.clone(),
        };
        model.setup_mc_stats(card, mc_errors)?;
        Ok(model)
    }

    /// Decide which bins get a Barlow-Beeston-lite parameter, as Combine does at text2workspace time.
    fn setup_mc_stats(
        &mut self,
        card: &Datacard,
        mc_errors: Option<&McErrors>,
    ) -> Result<(), String> {
        if card.auto_mc_stats.is_empty() {
            return Ok(());
        }
        let Some(mc_errors) = mc_errors else {
            return Err("the card has autoMCStats: pass the MC errors (shapes::read_cells)".into());
        };
        // The last autoMCStats line matching a bin's channel decides for it (the pattern names the card's channel, not
        // the `<channel>__b<k>` bins a multi-bin template is split into).
        let mut flags: Vec<Option<&AutoMcStats>> = vec![None; self.bins.len()];
        for a in &card.auto_mc_stats {
            for (j, channel) in self.channel_of.iter().enumerate() {
                if matches(&a.channel, channel) {
                    flags[j] = Some(a);
                }
            }
        }
        for (i, &(content, error)) in mc_errors.iter().enumerate() {
            self.rel_err[i] = if content > 0.0 { error / content } else { 0.0 };
        }
        // rel_err x coefficient is the bin's error, also for cells of a template (their coefficient is the integral)
        for t in &self.templates {
            for (b, &c) in t.cells.iter().enumerate() {
                self.rel_err[c] = t.err[b];
                if t.mode == TemplateMode::Events && t.integral > 0.0 {
                    self.rel_err[c] = mc_errors[c].1 / t.integral;
                }
            }
        }
        let nu = self.cell_yields(&self.initial); // pre-fit, r = 1, as at text2workspace time
        let coeff = self.cell_coeffs(&self.initial);
        let mut stats: Vec<(usize, Option<f64>)> = Vec::new();
        for j in 0..self.bins.len() {
            let Some(a) = flags[j] else { continue };
            let (mut sub_sum, mut sub_err2) = (0.0, 0.0);
            for i in 0..nu.len() {
                if self.cell_bin[i] == j && (a.include_signal || !self.is_signal[i]) {
                    sub_sum += nu[i];
                    sub_err2 += (self.rel_err[i] * coeff[i]).powi(2);
                }
            }
            let sub_err = sub_err2.sqrt();
            if sub_err <= 0.0 {
                continue;
            }
            if (0.5 + sub_sum * sub_sum / (sub_err * sub_err)).floor() <= a.threshold {
                // per process, for every process including signal; from the template's own content and error
                for i in 0..nu.len() {
                    if self.cell_bin[i] != j {
                        continue;
                    }
                    let (v, e) = mc_errors[i];
                    if e <= 0.0 || v < 0.0 || self.rate[i] == 0.0 {
                        continue;
                    }
                    if v > 0.0 && v >= 0.999 * e {
                        let n = (0.5 + v * v / (e * e)).floor();
                        stats.push((i, if n <= a.threshold { Some(n) } else { None }));
                    } else {
                        stats.push((i, None));
                    }
                }
                continue;
            }
            self.bb[j] = true;
        }
        // the new parameters go before the POI, which stays last
        for (i, kind) in stats {
            let (b, p) = &self.cells[i];
            let param = self.names.len() - 1;
            let channel = self.channel_of[self.cell_bin[i]].clone();
            let k = if b == &channel { 0 } else { b.rsplit("__b").next().and_then(|s| s.parse::<usize>().ok()).unwrap_or(1) - 1 };
            self.names.insert(param, format!("prop_bin{channel}_bin{k}_{p}"));
            self.initial.insert(param, kind.unwrap_or(0.0));
            self.bounds.insert(param, if kind.is_some() { (0.0, f64::INFINITY) } else { (f64::NEG_INFINITY, f64::INFINITY) });
            self.gobs.insert(param, kind.unwrap_or(0.0));
            match kind {
                Some(_) => self.poisson.push(param),
                None => self.constraints.push(Constraint { index: param, mean: 0.0, sigma_down: 1.0, sigma_up: 1.0 }),
            }
            for f in &mut self.formulas {
                for a in &mut f.args {
                    if *a >= param {
                        *a += 1;
                    }
                }
            }
            self.cell_stats.push(CellStat { param, cell: i, poisson: kind });
        }
        Ok(())
    }

    /// The same model with other observed counts and/or global observables (e.g. an Asimov dataset).
    pub fn with_data(
        &self,
        n_obs: Option<Vec<f64>>,
        gobs: Option<Vec<f64>>,
        bb_gobs: Option<Vec<f64>>,
    ) -> Model {
        let mut m = self.clone();
        if let Some(n) = n_obs {
            m.n_obs = n;
        }
        if let Some(g) = gobs {
            m.gobs = g;
        }
        if let Some(g) = bb_gobs {
            m.bb_gobs = g;
        }
        m
    }

    /// The expected count of every bin at `params`, with each MC-stat parameter at its best value for the current
    /// data (counts below 0 raised to 0), and those values: (counts, x).
    pub fn expected(&self, params: &[f64]) -> (Vec<f64>, Vec<f64>) {
        let nu_c = self.cell_coeffs(params);
        let nu_b = self.sum_by_bin(self.cell_yields(params).into_iter());
        let (x, t) = self.bb_profile(&nu_c, &nu_b);
        let counts = (0..self.bins.len())
            .map(|j| np_maximum(nu_b[j] + t[j] * x[j], 0.0))
            .collect();
        (counts, x)
    }

    /// The parameter vector with `name` set to `value`.
    pub fn with_value(&self, params: &[f64], name: &str, value: f64) -> Vec<f64> {
        let mut p = params.to_vec();
        p[self.index(name)] = value;
        p
    }

    /// The index of parameter `name` (panics if there is none).
    pub fn index(&self, name: &str) -> usize {
        self.names
            .iter()
            .position(|n| n == name)
            .unwrap_or_else(|| panic!("no parameter {name}"))
    }

    /// The nominal point with the signal strength at `r`: lnN nuisances at their global observables, rateParams at
    /// their initial values (the parameters of a pre-fit Asimov dataset, Combine's `-t -1 --expectSignal r`).
    pub fn nominal(&self, r: f64) -> Vec<f64> {
        let mut p = self.initial.clone();
        p[..self.n_lnn].copy_from_slice(&self.gobs[..self.n_lnn]);
        let last = p.len() - 1;
        p[last] = r;
        p
    }

    // ---- expected yields ----

    /// sum_k f(theta_k) for every cell, and each nuisance's interpolation coefficients.
    fn log_factor(&self, params: &[f64]) -> (Vec<f64>, Vec<Coefficients>) {
        let mut f = vec![0.0; self.cells.len()];
        let coefficients: Vec<Coefficients> = params[..self.n_lnn]
            .iter()
            .map(|&t| Coefficients::at(t))
            .collect();
        for (column, c) in self.lnn.iter().zip(&coefficients) {
            // one regime per nuisance: only its non-zero coefficients contribute
            if c.da != 0.0 {
                for ((&cell, avg), halfdiff) in
                    column.cells.iter().zip(&column.avg).zip(&column.halfdiff)
                {
                    f[cell as usize] += avg * c.a + halfdiff * c.b;
                }
            } else {
                let (log_kappa, theta) = if c.dc != 0.0 {
                    (&column.log_hi, c.c)
                } else {
                    (&column.log_lo, c.d)
                };
                for (&cell, lk) in column.cells.iter().zip(log_kappa) {
                    f[cell as usize] += lk * theta;
                }
            }
        }
        (f, coefficients)
    }

    /// The product of the rateParams on each cell (1 without any).
    fn rate_param_factor(&self, params: &[f64]) -> Vec<f64> {
        let rp = &params[self.n_lnn..self.n_lnn + self.n_rp];
        self.cell_rate_params
            .iter()
            .map(|js| js.iter().fold(1.0, |product, &j| product * rp[j]))
            .collect::<Vec<f64>>()
            .into_iter()
            .enumerate()
            .map(|(i, v)| {
                let mut v = v;
                for f in &self.formulas {
                    if f.cells.binary_search(&i).is_ok() {
                        v *= self.formula_value(f, params, None).0;
                    }
                }
                v
            })
            .collect()
    }

    fn formula_value(&self, f: &Formula, params: &[f64], wrt: Option<usize>) -> (f64, f64) {
        let args: Vec<f64> = f.args.iter().map(|&k| params[k]).collect();
        f.expr.eval(&args, wrt)
    }

    /// The unit shape of every cell at `params`: 1 unless the cell is in a template or has a per-process MC parameter.
    fn cell_shapes(&self, params: &[f64]) -> Vec<f64> {
        let mut f = vec![1.0; self.cells.len()];
        for t in &self.templates {
            let (s, _) = t.shape(params, None);
            for (b, &c) in t.cells.iter().enumerate() {
                f[c] = s[b];
            }
        }
        for s in &self.cell_stats {
            match s.poisson {
                Some(n) => f[s.cell] *= params[s.param] / n,
                None => f[s.cell] += params[s.param] * self.rel_err[s.cell],
            }
        }
        f
    }

    /// Each cell's coefficient (its yield without the unit shape): what its MC error scales with.
    pub fn cell_coeffs(&self, params: &[f64]) -> Vec<f64> {
        let (f, _) = self.log_factor(params);
        let rp_factor = self.rate_param_factor(params);
        let r = params[params.len() - 1];
        (0..self.cells.len())
            .map(|i| self.rate[i] * f[i].exp() * rp_factor[i] * if self.is_signal[i] { r } else { 1.0 })
            .collect()
    }

    /// The expected yield of every cell at `params`.
    pub fn cell_yields(&self, params: &[f64]) -> Vec<f64> {
        let shapes = self.cell_shapes(params);
        self.cell_coeffs(params).iter().zip(shapes).map(|(c, f)| c * f).collect()
    }

    /// The expected yield of every bin at `params` (without signal if `signal` is false).
    pub fn bin_yields(&self, params: &[f64], signal: bool) -> Vec<f64> {
        let nu = self.cell_yields(params);
        let mut out = vec![0.0; self.bins.len()];
        for (i, v) in nu.iter().enumerate() {
            if signal || !self.is_signal[i] {
                out[self.cell_bin[i]] += v;
            }
        }
        out
    }

    /// Per-cell values summed into their bins.
    pub fn sum_by_bin(&self, per_cell: impl Iterator<Item = f64>) -> Vec<f64> {
        let mut out = vec![0.0; self.bins.len()];
        for (i, v) in per_cell.enumerate() {
            out[self.cell_bin[i]] += v;
        }
        out
    }

    /// T_b of every bin (0 for bins without a Barlow-Beeston-lite parameter), for cell yields `nu_c`.
    pub fn mc_error(&self, nu_c: &[f64]) -> Vec<f64> {
        let t2 = self.sum_by_bin(
            nu_c.iter()
                .zip(&self.rel_err)
                .map(|(nu, rel)| (rel * nu).powi(2)),
        );
        t2.iter()
            .zip(&self.bb)
            .map(|(t2, &bb)| if bb { t2.sqrt() } else { 0.0 })
            .collect()
    }

    /// The best x_b of each Barlow-Beeston-lite bin (0 elsewhere), and T_b, for cell yields `nu_c` and bin yields
    /// `nu_b`.
    pub fn bb_profile(&self, nu_c: &[f64], nu_b: &[f64]) -> (Vec<f64>, Vec<f64>) {
        let t = self.mc_error(nu_c);
        let mut x = vec![0.0; self.bins.len()];
        for j in 0..self.bins.len() {
            if self.bb[j] && t[j] > 0.0 {
                let (v, tj, n, g) = (nu_b[j], t[j], self.n_obs[j], self.bb_gobs[j]);
                let b = tj + v / tj - g;
                let c = v - n - (v / tj) * g;
                let tmp = -0.5 * (b + 1f64.copysign(b) * (b * b - 4.0 * c).sqrt());
                x[j] = np_maximum(tmp, c / tmp);
            }
        }
        (x, t)
    }

    /// Conditions at a point that make Hessian-based errors unreliable, as readable sentences.
    pub fn warnings(&self, params: &[f64]) -> Vec<String> {
        let nu_c = self.cell_coeffs(params);
        let nu_b = self.sum_by_bin(self.cell_yields(params).into_iter());
        let (_, t) = self.bb_profile(&nu_c, &nu_b);
        let mut out = Vec::new();
        for j in 0..self.bins.len() {
            if self.bb[j] && self.n_obs[j] == 0.0 && t[j] * t[j] >= nu_b[j] {
                out.push(format!(
                    "bin {} observes 0 and its MC error ({}) exceeds sqrt(yield) ({}): its expectation is pinned at 0, a kink in the likelihood",
                    self.bins[j],
                    crate::pyfmt::g(t[j], 3),
                    crate::pyfmt::g(nu_b[j], 3)
                ));
            }
        }
        out
    }

    // ---- NLL and gradient ----

    /// The NLL at `params` with every merged MC-stat parameter at its global observable rather than profiled:
    /// the state a pre-fit point has in Combine, which its `nll_min` is measured from.
    pub fn nll_prefit(&self, params: &[f64]) -> f64 {
        let nu = self.bin_yields(params, true);
        let t = self.mc_error(&self.cell_coeffs(params));
        let mut mu_nll = 0.0;
        for j in 0..self.bins.len() {
            let mu = nu[j] + t[j] * self.bb_gobs[j];
            let n = self.n_obs[j];
            mu_nll += mu - if n > 0.0 { n * mu.max(1e-9).ln() } else { 0.0 };
        }
        let saved = self.with_mc_stats_off();
        let (with_constraints, no_constraints) = (saved.nll(params), saved.nll_without_constraints(params));
        mu_nll + with_constraints - no_constraints
    }

    fn with_mc_stats_off(&self) -> Model {
        let mut m = self.clone();
        m.bb = vec![false; self.bins.len()];
        m
    }

    fn nll_without_constraints(&self, params: &[f64]) -> f64 {
        let nu = self.bin_yields(params, true);
        (0..self.bins.len()).map(|j| nu[j] - if self.n_obs[j] > 0.0 { self.n_obs[j] * nu[j].max(1e-300).ln() } else { 0.0 }).sum()
    }

    /// The negative log-likelihood at `params`.
    pub fn nll(&self, params: &[f64]) -> f64 {
        self.nll_and_grad(params).0
    }

    /// The negative log-likelihood at `params` and its gradient. A point where a bin that observes events expects
    /// none (or fewer) gives an infinite NLL and a zero gradient.
    pub fn nll_and_grad(&self, params: &[f64]) -> (f64, Vec<f64>) {
        let n_cells = self.cells.len();
        let (f, coefficients) = self.log_factor(params);
        let base: Vec<f64> = (0..n_cells).map(|i| self.rate[i] * f[i].exp()).collect();
        let rp_factor = self.rate_param_factor(params);
        let r = params[params.len() - 1];
        let nu_c: Vec<f64> = (0..n_cells)
            .map(|i| base[i] * rp_factor[i] * if self.is_signal[i] { r } else { 1.0 })
            .collect();
        let shape = self.cell_shapes(params);
        let nu_b = self.sum_by_bin(nu_c.iter().zip(&shape).map(|(c, f)| c * f));
        let (x, t) = self.bb_profile(&nu_c, &nu_b);

        // expected count with the MC-stat shift; a bin observing 0 may reach expectation 0: its term is mu, no log
        let mut mu_b: Vec<f64> = (0..self.bins.len())
            .map(|j| nu_b[j] + t[j] * x[j])
            .collect();
        let empty: Vec<bool> = self.n_obs.iter().map(|&n| n == 0.0).collect();
        for j in 0..self.bins.len() {
            if empty[j] {
                mu_b[j] = np_maximum(mu_b[j], 0.0);
            } else if mu_b[j] <= 0.0 {
                return (f64::INFINITY, vec![0.0; params.len()]);
            }
        }
        let mut nll = 0.0;
        for j in 0..self.bins.len() {
            let log_term = if empty[j] {
                0.0
            } else {
                self.n_obs[j] * mu_b[j].ln()
            };
            nll += mu_b[j] - log_term;
        }
        nll += 0.5
            * (0..self.bins.len())
                .filter(|&j| self.bb[j])
                .map(|j| (x[j] - self.bb_gobs[j]).powi(2))
                .sum::<f64>();
        for j in 0..self.bins.len() {
            if empty[j] {
                mu_b[j] = 1.0; // only n/mu is used below; n = 0 there
            }
        }

        // dNLL/dnu_c: through V_b, and through T_b (x_b is at its optimum, so it does not contribute)
        let pull: Vec<f64> = (0..self.bins.len())
            .map(|j| 1.0 - self.n_obs[j] / mu_b[j])
            .collect();
        let g_nu: Vec<f64> = (0..n_cells)
            .map(|i| {
                let b = self.cell_bin[i];
                let safe_t = if t[b] > 0.0 { t[b] } else { 1.0 };
                let d_t = if self.bb[b] {
                    self.rel_err[i].powi(2) * nu_c[i] / safe_t
                } else {
                    0.0
                };
                pull[b] * (shape[i] + x[b] * d_t)
            })
            .collect();
        // dNLL/dlog(nu_c)
        let w: Vec<f64> = (0..n_cells).map(|i| g_nu[i] * nu_c[i]).collect();

        let mut grad = vec![0.0; params.len()];
        for (k, (column, c)) in self.lnn.iter().zip(&coefficients).enumerate() {
            // (avg^T w) da + (halfdiff^T w) db + (log_hi^T w) dc + (log_lo^T w) dd, the non-zero terms only
            grad[k] = if c.da != 0.0 {
                let (mut avg_w, mut halfdiff_w) = (0.0, 0.0);
                for ((&cell, avg), halfdiff) in
                    column.cells.iter().zip(&column.avg).zip(&column.halfdiff)
                {
                    avg_w += avg * w[cell as usize];
                    halfdiff_w += halfdiff * w[cell as usize];
                }
                avg_w * c.da + halfdiff_w * c.db
            } else {
                let (log_kappa, slope) = if c.dc != 0.0 {
                    (&column.log_hi, c.dc)
                } else {
                    (&column.log_lo, c.dd)
                };
                column
                    .cells
                    .iter()
                    .zip(log_kappa)
                    .map(|(&cell, lk)| lk * w[cell as usize])
                    .sum::<f64>()
                    * slope
            };
        }
        // d nu_c / d rp_j = nu_c without rp_j: the product of the cell's other rateParams, so it stays right when
        // rp_j = 0 (a normalisation on its lower bound)
        let rp = &params[self.n_lnn..self.n_lnn + self.n_rp];
        for (j, cells) in self.rate_param_cells.iter().enumerate() {
            grad[self.n_lnn + j] = cells
                .iter()
                .map(|&i| {
                    let others: f64 = self.cell_rate_params[i]
                        .iter()
                        .filter(|&&k| k != j)
                        .map(|&k| rp[k])
                        .product();
                    let signal = if self.is_signal[i] { r } else { 1.0 };
                    let formulas: f64 = self.formulas.iter().filter(|f| f.cells.binary_search(&i).is_ok()).map(|f| self.formula_value(f, params, None).0).product();
                    g_nu[i] * base[i] * signal * others * formulas
                })
                .sum();
        }
        let last = params.len() - 1;
        grad[last] = (0..n_cells)
            .filter(|&i| self.is_signal[i])
            .map(|i| g_nu[i] * base[i] * rp_factor[i])
            .sum::<f64>();
        // a formula's dependencies, by the chain rule
        for f in &self.formulas {
            let value = self.formula_value(f, params, None).0;
            let d_f: f64 = f.cells.iter().map(|&i| {
                let signal = if self.is_signal[i] { r } else { 1.0 };
                let others = if value != 0.0 { rp_factor[i] / value } else { 0.0 };
                g_nu[i] * base[i] * signal * others
            }).sum();
            for (a, &k) in f.args.iter().enumerate() {
                grad[k] += d_f * self.formula_value(f, params, Some(a)).1;
            }
        }
        // shape systematics: through the unit shape, with the coefficient fixed
        let stat_factor: Vec<f64> = {
            let mut v = vec![1.0; n_cells];
            for s in &self.cell_stats {
                if let Some(n) = s.poisson {
                    v[s.cell] = params[s.param] / n;
                }
            }
            v
        };
        for t in &self.templates {
            for (k, m) in t.morphs.iter().enumerate() {
                let (_, df) = t.shape(params, Some(k));
                for (b, &c) in t.cells.iter().enumerate() {
                    grad[m.param] += pull[self.cell_bin[c]] * nu_c[c] * stat_factor[c] * df[b];
                }
            }
        }
        for s in &self.cell_stats {
            let (pb, c) = (pull[self.cell_bin[s.cell]], nu_c[s.cell]);
            grad[s.param] += match s.poisson {
                Some(n) => pb * c * (shape[s.cell] / params[s.param].max(f64::MIN_POSITIVE)).max(0.0) * if n > 0.0 { 1.0 } else { 0.0 },
                None => pb * c * self.rel_err[s.cell],
            };
        }
        for &k in &self.poisson {
            let (v, g) = (params[k], self.gobs[k]);
            if v <= 0.0 {
                if g > 0.0 {
                    return (f64::INFINITY, vec![0.0; params.len()]);
                }
                nll += v;
                grad[k] += 1.0;
            } else {
                nll += v - g * v.ln();
                grad[k] += 1.0 - g / v;
            }
        }
        for c in &self.constraints {
            let d = params[c.index] - self.gobs[c.index];
            let s = if d >= 0.0 { c.sigma_up } else { c.sigma_down };
            nll += 0.5 * (d / s).powi(2);
            grad[c.index] += d / (s * s);
        }
        (nll, grad)
    }
}
