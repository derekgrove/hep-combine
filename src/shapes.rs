//! Read the histograms a datacard's `shapes` lines point to, for one-bin (counting) channels.
//!
//! Used for what the text card does not carry: the MC statistical error of each (bin, process), which
//! autoMCStats needs.
//!
//! Rule matching follows Combine (`ShapeTools.py` `getShape`): an exact (process, channel) rule beats
//! (*, channel), which beats (process, *), which beats (*, *). `$PROCESS`, `$CHANNEL` and `$MASS` are substituted.
//! Multi-bin histograms are refused for now: the model here is one number per (bin, process).

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use hep_root::file::{latest_cycles, Key};
use hep_root::{LocalFile, RootFile};

use crate::datacard::{Datacard, ShapesLine};
use crate::model::McErrors;

/// The shapes line that covers `process` in `channel`, by Combine's precedence.
pub fn rule<'a>(card: &'a Datacard, process: &str, channel: &str) -> Option<&'a ShapesLine> {
    rule_in(&card.shapes, process, channel)
}

fn rule_in<'a>(shapes: &'a [ShapesLine], process: &str, channel: &str) -> Option<&'a ShapesLine> {
    for (p, c) in [
        (process, channel),
        ("*", channel),
        (process, "*"),
        ("*", "*"),
    ] {
        if let Some(line) = shapes
            .iter()
            .find(|l| l.process == p && l.channel == c)
        {
            return Some(line);
        }
    }
    None
}

/// A shapes-line template with `$PROCESS`, `$CHANNEL` and `$MASS` filled in.
pub fn name(template: &str, process: &str, channel: &str, mass: &str) -> String {
    template
        .replace("$PROCESS", process)
        .replace("$CHANNEL", channel)
        .replace("$MASS", mass)
}

/// One opened shapes file, and the keys of each of its directories read so far (highest cycle of each name).
struct Opened {
    file: RootFile<LocalFile>,
    directories: HashMap<String, HashMap<String, Key>>,
}

/// (content, error) of every cell of the card, in the order of `card.cells`, from the shapes files; `(0, 0)` for
/// cells whose shapes line says `FAKE`. Each file is reported through `log` when first opened.
pub fn read_cells(card: &Datacard, mass: &str, log: &dyn Fn(&str)) -> Result<McErrors, String> {
    let mut files: HashMap<PathBuf, Opened> = HashMap::new();
    let mut out = vec![(0.0, 0.0); card.cells.len()];
    let mut missing = Vec::new();
    let base = Path::new(&card.path).parent().unwrap_or(Path::new(""));
    for (i, (b, p)) in card.cells.iter().enumerate() {
        let Some(line) = rule(card, p, b) else {
            return Err(format!("no shapes line covers process {p} in bin {b}"));
        };
        if line.file == "FAKE" {
            continue;
        }
        let path = base.join(&line.file);
        if !files.contains_key(&path) {
            log(&format!("  reading histograms from {}", path.display()));
            let file = LocalFile::open(&path)
                .and_then(RootFile::open)
                .map_err(|e| format!("{}: {e}", path.display()))?;
            files.insert(
                path.clone(),
                Opened {
                    file,
                    directories: HashMap::new(),
                },
            );
        }
        let opened = files.get_mut(&path).unwrap();
        let key = name(&line.histogram, p, b, mass);
        let (dir, hist) = key
            .trim_matches('/')
            .rsplit_once('/')
            .unwrap_or(("", key.trim_matches('/')));
        if !opened.directories.contains_key(dir) {
            let keys = match opened.file.directory_keys_at(dir) {
                Ok(keys) => latest_cycles(&keys)
                    .into_iter()
                    .map(|k| (k.name.clone(), k.clone()))
                    .collect(),
                Err(hep_root::Error::KeyNotFound(_)) => HashMap::new(),
                Err(e) => return Err(format!("{}:{dir}: {e}", path.display())),
            };
            opened.directories.insert(dir.to_string(), keys);
        }
        let Some(k) = opened.directories[dir].get(hist) else {
            missing.push(key);
            continue;
        };
        let h = opened
            .file
            .histogram(k)
            .map_err(|e| format!("{}:{key}: {e}", path.display()))?;
        if h.bins != 1 {
            return Err(format!(
                "{}:{key} has {} bins; only one-bin channels are supported yet",
                path.display(),
                h.bins
            ));
        }
        out[i] = (h.values()[0], h.variances()[0].sqrt());
    }
    if !missing.is_empty() {
        return Err(format!(
            "{} histograms not found, e.g. {:?}",
            missing.len(),
            &missing[..missing.len().min(3)]
        ));
    }
    Ok(out)
}

// ---- shape channels: multi-bin histograms and shape systematics ----

/// What a card with templates adds to the plain model.
#[derive(Debug, Clone, Default)]
pub struct Expanded {
    /// One per (channel, process) with a template that needs evaluating.
    pub templates: Vec<crate::model::Template>,
    /// Name of the card's channel for each internal bin.
    pub channel_of: Vec<String>,
}

/// Opens each shapes file once and fetches histograms.
struct Reader<'c> {
    rules: HashMap<(&'c str, &'c str), &'c ShapesLine>,
    mass: String,
    base: PathBuf,
    files: HashMap<PathBuf, Opened>,
    log: &'c dyn Fn(&str),
}

impl Reader<'_> {
    /// The rule's histogram with `$SYSTEMATIC` filled: `Ok(None)` when absent (or FAKE).
    fn get(&mut self, process: &str, channel: &str, syst: Option<&str>) -> Result<Option<(Vec<f64>, Vec<f64>)>, String> {
        let found = [(process, channel), ("*", channel), (process, "*"), ("*", "*")].iter().find_map(|k| self.rules.get(k).copied());
        let Some(line) = found else { return Ok(None) };
        if line.file == "FAKE" {
            return Ok(None);
        }
        let template = match syst {
            Some(s) => match &line.systematic {
                Some(t) => t.replace("$SYSTEMATIC", s),
                None => return Ok(None),
            },
            None => line.histogram.clone(),
        };
        let path = self.base.join(&line.file);
        if !self.files.contains_key(&path) {
            (self.log)(&format!("  reading histograms from {}", path.display()));
            let file = LocalFile::open(&path).and_then(RootFile::open).map_err(|e| format!("{}: {e}", path.display()))?;
            self.files.insert(path.clone(), Opened { file, directories: HashMap::new() });
        }
        let opened = self.files.get_mut(&path).unwrap();
        let key = name(&template, process, channel, &self.mass);
        if key.contains(':') {
            return Err(format!("{key}: shapes from a RooWorkspace are not supported yet"));
        }
        let (dir, hist) = key.trim_matches('/').rsplit_once('/').unwrap_or(("", key.trim_matches('/')));
        if !opened.directories.contains_key(dir) {
            let keys = match opened.file.directory_keys_at(dir) {
                Ok(keys) => latest_cycles(&keys).into_iter().map(|k| (k.name.clone(), k.clone())).collect(),
                Err(hep_root::Error::KeyNotFound(_)) => HashMap::new(),
                Err(e) => return Err(format!("{}:{dir}: {e}", path.display())),
            };
            opened.directories.insert(dir.to_string(), keys);
        }
        let Some(k) = opened.directories[dir].get(hist) else { return Ok(None) };
        let h = opened.file.histogram(k).map_err(|e| format!("{}:{key}: {e}", path.display()))?;
        Ok(Some((h.values().to_vec(), h.errors_or_sqrt())))
    }
}

trait Errors {
    fn errors_or_sqrt(&self) -> Vec<f64>;
}
impl Errors for hep_root::Histogram1D {
    fn errors_or_sqrt(&self) -> Vec<f64> {
        self.variances().iter().map(|v| v.sqrt()).collect()
    }
}

fn six_decimals(x: f64) -> f64 {
    (x * 1e6).round() / 1e6 // Combine writes these with %f
}

/// A card whose channels hold histograms into a plain card of one-bin channels plus templates: each (channel, process)
/// bin becomes a cell. Returns `None` when the card needs none of it, so the plain path applies.
pub fn expand(card: &Datacard, mass: &str, log: &dyn Fn(&str)) -> Result<Option<(Datacard, McErrors, Expanded)>, String> {
    use crate::model::{Morph, Template, TemplateMode};
    if card.shapes.is_empty() {
        if !card.shape_systs.is_empty() {
            return Err("the card has shape systematics but no shapes line".into());
        }
        return Ok(None);
    }
    let needed = !card.shape_systs.is_empty()
        || !card.auto_mc_stats.is_empty()
        || card.rates.iter().any(|&r| r < 0.0)
        || card.observation.iter().any(|&o| o < 0.0);
    let base = Path::new(&card.path).parent().unwrap_or(Path::new("")).to_path_buf();
    let mut rules = HashMap::new();
    for l in &card.shapes {
        rules.entry((l.process.as_str(), l.channel.as_str())).or_insert(l);
    }
    let mut reader = Reader { rules, mass: mass.into(), base, files: HashMap::new(), log };
    let mut nominal = Vec::with_capacity(card.cells.len());
    for (b, p) in &card.cells {
        match reader.get(p, b, None) {
            Ok(h) => nominal.push(h),
            Err(e) if !needed && e.contains("No such file") => {
                log(&format!("  {e}: treating the card as counting"));
                return Ok(None);
            }
            Err(e) => return Err(e),
        }
    }
    let mut width_map: HashMap<&str, usize> = HashMap::new();
    for (h, c) in nominal.iter().zip(&card.cells) {
        if let Some(h) = h {
            let w = width_map.entry(c.0.as_str()).or_insert(1);
            *w = (*w).max(h.0.len());
        }
    }
    let widths: Vec<usize> = card.bins.iter().map(|b| width_map.get(b.as_str()).copied().unwrap_or(1)).collect();
    if !needed && widths.iter().all(|&w| w == 1) {
        return Ok(None);
    }

    let auto_on = |ch: &str| card.auto_mc_stats.iter().any(|a| crate::datacard::matches(&a.channel, ch));
    // the new bins and observation
    let (mut bins, mut observation, mut channel_of) = (Vec::new(), Vec::new(), Vec::new());
    for (j, ch) in card.bins.iter().enumerate() {
        let data = reader.get("data_obs", ch, None)?;
        if let Some(d) = &data {
            if (widths[j] > 1 || card.observation[j] < 0.0) && d.0.len() != widths[j] {
                return Err(format!("channel {ch}: data_obs has {} bins, its templates {}", d.0.len(), widths[j]));
            }
        }
        for k in 0..widths[j] {
            bins.push(if widths[j] == 1 { ch.clone() } else { format!("{ch}__b{}", k + 1) });
            channel_of.push(ch.clone());
            let line = card.observation[j];
            observation.push(match &data {
                Some(d) if widths[j] > 1 || line < 0.0 => d.0[k],
                None if widths[j] > 1 => return Err(format!("channel {ch}: no data_obs histogram")),
                _ => line,
            });
        }
    }
    let mut cells = Vec::new();
    let mut rates = Vec::new();
    let mut mc: McErrors = Vec::new();
    let mut first_cell = Vec::with_capacity(card.cells.len());
    let mut coefficient = Vec::with_capacity(card.cells.len()); // the factor multiplying the template's unit shape
    let mut templates: Vec<Option<Template>> = Vec::with_capacity(card.cells.len());
    let mut lognormals = card.lognormals.clone();
    for (i, (ch, p)) in card.cells.iter().enumerate() {
        let width = widths[card.bins.iter().position(|b| b == ch).unwrap()];
        first_cell.push(cells.len());
        let name_in = |k: usize| if width == 1 { ch.clone() } else { format!("{ch}__b{}", k + 1) };
        let (h0, e0) = match &nominal[i] {
            Some(h) => h.clone(),
            None if card.rates[i] == 0.0 => (vec![0.0; width], vec![0.0; width]),
            None if width == 1 && reader.rules.values().any(|l| l.file == "FAKE") && rule(card, p, ch).is_some_and(|l| l.file == "FAKE") => (vec![card.rates[i]], vec![0.0]),
            None => return Err(format!("no histogram for process {p} in channel {ch}")),
        };
        if h0.len() != width {
            return Err(format!("{p} in {ch} has {} bins, the channel {width}", h0.len()));
        }
        let integral: f64 = h0.iter().sum();
        let rate = if card.rates[i] < 0.0 { integral } else { card.rates[i] };
        if card.rates[i] > 0.0 && (integral - rate).abs() > 0.01 * rate.max(1.0) && nominal[i].is_some() {
            return Err(format!("{p} in {ch}: rate {rate} but the histogram's integral is {integral}"));
        }
        let auto = auto_on(ch);
        // with autoMCStats the template carries the rate, but a rate of 0 leaves the process out (ShapeTools.py), whatever
        // its histogram holds
        let c0 = if auto && card.rates[i] != 0.0 { integral } else { rate };
        coefficient.push(c0);
        let scale_shape = if integral > 0.0 { 1.0 / integral } else { 0.0 };
        for k in 0..width {
            cells.push((name_in(k), p.clone()));
            rates.push(c0 * h0[k] * scale_shape);
            mc.push((h0[k], e0[k]));
        }
        let mode = if auto { TemplateMode::Events } else { TemplateMode::Density };
        let (h, _) = (h0.clone(), 0);
        let mut t = Template {
            cells: (first_cell[i]..first_cell[i] + width).collect(),
            h0: match mode {
                TemplateMode::Density => h.iter().map(|v| v * scale_shape).collect(),
                _ => h,
            },
            morphs: Vec::new(),
            mode,
            log: false,
            integral,
            err: e0.iter().map(|e| e * scale_shape).collect(),
        };
        // shape systematics on this cell
        for syst in &card.shape_systs {
            let Some(&(_, scale)) = syst.scales.iter().find(|(c, _)| *c == i) else { continue };
            let (up, down) = (
                reader.get(p, ch, Some(&format!("{}Up", syst.name)))?,
                reader.get(p, ch, Some(&format!("{}Down", syst.name)))?,
            );
            let at = lognormals.iter().position(|l| l.name == syst.name).unwrap_or_else(|| {
                lognormals.push(crate::datacard::LogNormal { name: syst.name.clone(), effects: Vec::new(), flat: syst.kind == "shapeU" });
                lognormals.len() - 1
            });
            let (Some(up), Some(down)) = (up, down) else {
                if syst.kind.contains('?') {
                    // no histograms: an lnN of that size, on every bin (remapped below with the others)
                    lognormals[at].effects.push(crate::datacard::Effect { cell: i, kappa_down: 1.0 / scale, kappa_up: scale });
                    continue;
                }
                return Err(format!("{}: no Up/Down histograms for {p} in {ch}", syst.name));
            };
            let (iu, id): (f64, f64) = (up.0.iter().sum(), down.0.iter().sum());
            if integral > 0.0 && (iu <= 0.0 || id <= 0.0) {
                return Err(format!("{}: non-positive integral for {p} in {ch}", syst.name));
            }
            if integral > 0.0 {
                let (ku, kd) = (iu / integral, id / integral);
                if (ku - 1.0).abs() >= 1e-3 || (kd - 1.0).abs() >= 1e-3 {
                    lognormals[at].effects.push(crate::datacard::Effect {
                        cell: i,
                        kappa_down: six_decimals(kd.powf(scale)),
                        kappa_up: six_decimals(ku.powf(scale)),
                    });
                }
            }
            let log_morph = syst.kind == "shapeN";
            if !t.morphs.is_empty() && t.log != log_morph {
                return Err(format!("{p} in {ch}: {} asks for another morphing algorithm than the others of this process; Combine allows one", syst.name));
            }
            t.log = log_morph;
            let unit = |values: &[f64], own: f64| -> Vec<f64> {
                let f = match mode {
                    TemplateMode::Density if own > 0.0 => 1.0 / own,
                    TemplateMode::Events if own > 0.0 => integral / own,
                    _ => 1.0,
                };
                values.iter().map(|v| v * f).collect()
            };
            let (u, d) = (unit(&up.0, iu), unit(&down.0, id));
            let (mut diff, mut sum) = (vec![0.0; width], vec![0.0; width]);
            for k in 0..width {
                let (hi, lo) = if log_morph {
                    let ratio = |v: f64| if v > 0.0 && t.h0[k] > 0.0 { (v / t.h0[k]).ln() } else { 0.0 };
                    (ratio(u[k]), ratio(d[k]))
                } else {
                    (u[k] - t.h0[k], d[k] - t.h0[k])
                };
                diff[k] = hi - lo;
                sum[k] = hi + lo;
            }
            t.morphs.push(Morph { name: syst.name.clone(), param: usize::MAX, scale, region: scale.min(1.0), diff, sum });
        }
        // the interpolation range: the smallest scale among this (channel, process)'s morphs, and 1
        let region = t.morphs.iter().map(|m| m.scale).fold(1.0, f64::min);
        for m in &mut t.morphs {
            m.region = region;
        }
        templates.push(if t.morphs.is_empty() && mode == TemplateMode::Density { None } else if integral > 0.0 { Some(t) } else { None });
    }
    // the effects and factors of each old cell apply to all its new cells
    let total_cells = cells.len();
    let span = |i: usize| first_cell[i]..first_cell.get(i + 1).copied().unwrap_or(total_cells);
    for l in &mut lognormals {
        l.effects = l.effects.iter().flat_map(|e| span(e.cell).map(move |c| crate::datacard::Effect { cell: c, ..*e })).collect();
    }
    let mut out = card.clone();
    out.bins = bins;
    out.observation = observation;
    out.cells = cells;
    out.lognormals = lognormals;
    out.gammas = card.gammas.iter().map(|g| crate::datacard::Gamma {
        name: g.name.clone(),
        n: g.n,
        // with templates that carry the rate the card's value is replaced by 1/N of the integral
        alphas: g.alphas.iter().flat_map(|&(c, a)| {
            let self_norm = templates[c].as_ref().is_some_and(|t| t.mode == TemplateMode::Events) || auto_on(&card.cells[c].0);
            let total = coefficient[c];
            let alpha = if self_norm && g.n > 0.0 { total / g.n } else { a };
            let weights: Vec<(usize, f64)> = span(c).map(|k| (k, if total > 0.0 { alpha * rates[k] / total } else { alpha })).collect();
            weights
        }).collect(),
    }).collect();
    out.rates = rates;
    // a template's cells carry coefficient only: the unit shape is the template's
    let mut extra = Expanded { templates: Vec::new(), channel_of };
    for (i, t) in templates.into_iter().enumerate() {
        if let Some(t) = t {
            for c in span(i) {
                out.rates[c] = coefficient[i];
            }
            extra.templates.push(t);
        }
    }
    // gmN alpha on template cells, likewise
    for g in &mut out.gammas {
        for a in &mut g.alphas {
            if let Some(t) = extra.templates.iter().find(|t| t.cells.contains(&a.0)) {
                let old = card.gammas.iter().find(|x| x.name == g.name).unwrap();
                let old_cell = first_cell.iter().rposition(|&f| f <= t.cells[0]).unwrap();
                let v = old.alphas.iter().find(|(c, _)| *c == old_cell).unwrap().1;
                a.1 = if t.mode == TemplateMode::Events && old.n > 0.0 { t.integral / old.n } else { v };
            }
        }
    }
    Ok(Some((out, mc, extra)))
}
