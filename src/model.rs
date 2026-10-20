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
}

/// MC statistical content and error of each cell, in the order of `Datacard::cells` (`(0, 0)` for cells without a
/// histogram), from `shapes::read_cells`.
pub type McErrors = Vec<(f64, f64)>;

impl Model {
    /// Build the model of `card`. `mc_errors` is needed when the card has `autoMCStats`.
    pub fn new(card: &Datacard, mc_errors: Option<&McErrors>) -> Result<Model, String> {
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
        let rate = card.rates.clone();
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
        let rp_names: Vec<String> = card.rate_params.iter().map(|rp| rp.name.clone()).collect();
        let mut cell_rate_params = vec![Vec::new(); cells.len()];
        let mut rate_param_cells = vec![Vec::new(); rp_names.len()];
        for (j, rp) in card.rate_params.iter().enumerate() {
            for (i, (b, p)) in cells.iter().enumerate() {
                if rp
                    .targets
                    .iter()
                    .any(|(bpat, ppat)| matches(bpat, b) && matches(ppat, p))
                {
                    cell_rate_params[i].push(j);
                    rate_param_cells[j].push(i);
                }
            }
        }

        let poi = "r".to_string();
        let n_lnn = lnn_names.len();
        let n_rp = rp_names.len();
        let mut names = lnn_names.clone();
        names.extend(rp_names.iter().cloned());
        names.push(poi.clone());
        let mut initial = vec![0.0; n_lnn];
        initial.extend(card.rate_params.iter().map(|rp| rp.initial));
        initial.push(1.0);
        let unbounded = (f64::NEG_INFINITY, f64::INFINITY);
        let mut bounds = vec![unbounded; n_lnn];
        bounds.extend(
            card.rate_params
                .iter()
                .map(|rp| rp.bounds.unwrap_or(unbounded)),
        );
        bounds.push((0.0, f64::INFINITY)); // r >= 0, as in Combine (its default range is [0, 20], widened as needed)

        // Gaussian constraints: every lnN nuisance (0, 1), plus param lines (on any parameter)
        let mut constraints: Vec<Constraint> = (0..n_lnn)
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

        let n_bins = bins.len();
        let n_cells = cells.len();
        let mut model = Model {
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
        // The last autoMCStats line matching a bin decides for it.
        let mut flags: Vec<Option<&AutoMcStats>> = vec![None; self.bins.len()];
        for a in &card.auto_mc_stats {
            for (j, b) in self.bins.iter().enumerate() {
                if matches(&a.channel, b) {
                    flags[j] = Some(a);
                }
            }
        }
        for (i, &(content, error)) in mc_errors.iter().enumerate() {
            self.rel_err[i] = if content > 0.0 { error / content } else { 0.0 };
        }
        let nu = self.cell_yields(&self.initial); // pre-fit, r = 1, as at text2workspace time
        let mut per_process = Vec::new();
        for (j, b) in self.bins.iter().enumerate() {
            let Some(a) = flags[j] else { continue };
            let (mut sub_sum, mut sub_err2) = (0.0, 0.0);
            for (i, nu) in nu.iter().enumerate() {
                if self.cell_bin[i] == j && (a.include_signal || !self.is_signal[i]) {
                    sub_sum += nu;
                    sub_err2 += (self.rel_err[i] * nu).powi(2);
                }
            }
            let sub_err = sub_err2.sqrt();
            if sub_err <= 0.0 {
                continue;
            }
            if (0.5 + sub_sum * sub_sum / (sub_err * sub_err)).floor() <= a.threshold {
                per_process.push(b.clone());
                continue;
            }
            self.bb[j] = true;
        }
        if !per_process.is_empty() {
            let first: Vec<&str> = per_process.iter().take(3).map(|s| s.as_str()).collect();
            return Err(format!(
                "{} bins are below the autoMCStats threshold and need per-process parameters (not supported yet), e.g. {first:?}",
                per_process.len()
            ));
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
        let nu_c = self.cell_yields(params);
        let nu_b = self.sum_by_bin(nu_c.iter().copied());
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
            .collect()
    }

    /// The expected yield of every cell at `params`.
    pub fn cell_yields(&self, params: &[f64]) -> Vec<f64> {
        let (f, _) = self.log_factor(params);
        let rp_factor = self.rate_param_factor(params);
        let r = params[params.len() - 1];
        (0..self.cells.len())
            .map(|i| {
                let nu = self.rate[i] * f[i].exp() * rp_factor[i];
                if self.is_signal[i] {
                    nu * r
                } else {
                    nu
                }
            })
            .collect()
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
        let nu_c = self.cell_yields(params);
        let nu_b = self.sum_by_bin(nu_c.iter().copied());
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
        let nu_b = self.sum_by_bin(nu_c.iter().copied());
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
                pull[b] * (1.0 + x[b] * d_t)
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
                    g_nu[i] * base[i] * signal * others
                })
                .sum();
        }
        let last = params.len() - 1;
        grad[last] = (0..n_cells)
            .filter(|&i| self.is_signal[i])
            .map(|i| g_nu[i] * base[i] * rp_factor[i])
            .sum::<f64>();
        for c in &self.constraints {
            let d = params[c.index] - self.gobs[c.index];
            let s = if d >= 0.0 { c.sigma_up } else { c.sigma_down };
            nll += 0.5 * (d / s).powi(2);
            grad[c.index] += d / (s * s);
        }
        (nll, grad)
    }
}
