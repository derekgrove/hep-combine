//! The histograms of the shapes files, read once, and a small model of ROOT's `TH1` for the operations
//! CombineHarvester applies to them.
//!
//! The official checks compare numbers that CombineHarvester gets after a chain of `TH1` operations (normalise at
//! import, copy into a `TH1F`, zero the negative bins, scale by the rate, add the processes), and some of their
//! outcomes depend on ROOT details: a `TH1F` stores its contents as 32-bit floats, `TH1::Scale` always creates the
//! sums of squared weights (from the contents when the histogram had none and `fEntries > 0`, as zeros otherwise),
//! `SetBinContent` counts an entry, and a bin past the last one reads as the overflow. [`H`] keeps those (each
//! checked against ROOT 6.38).

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use hep_root::file::{latest_cycles, Key};
use hep_root::{LocalFile, RootFile};

/// A one-dimensional histogram as ROOT holds it: every cell (underflow, the bins, overflow), the sums of squared
/// weights if it keeps them, and `fEntries`.
#[derive(Debug, Clone, PartialEq)]
pub struct H {
    /// A `TH1F`: contents are stored as 32-bit floats.
    pub float: bool,
    /// The `bins + 2` cells.
    pub cells: Vec<f64>,
    /// `fSumw2`, one per cell; `None` when `GetSumw2N() == 0`.
    pub sumw2: Option<Vec<f64>>,
    /// `fEntries`.
    pub entries: f64,
}

impl H {
    /// The histogram as read from a file.
    pub fn from_root(h: &hep_root::Histogram1D) -> H {
        H {
            float: h.class_name == "TH1F",
            cells: h.contents.clone(),
            sumw2: (!h.sumw2.is_empty()).then(|| h.sumw2.clone()),
            entries: h.entries,
        }
    }

    /// A histogram with these bin contents (no underflow or overflow), with or without sums of squared weights.
    pub fn from_bins(float: bool, bins: &[f64], sumw2: Option<&[f64]>) -> H {
        let mut cells = vec![0.0];
        cells.extend_from_slice(bins);
        cells.push(0.0);
        let sumw2 = sumw2.map(|s| {
            let mut v = vec![0.0];
            v.extend_from_slice(s);
            v.push(0.0);
            v
        });
        let mut h = H { float, cells, sumw2, entries: bins.len() as f64 };
        h.cells = h.cells.iter().map(|&v| h.store(v)).collect();
        h
    }

    /// `GetNbinsX()`.
    pub fn nbins(&self) -> usize {
        self.cells.len().saturating_sub(2)
    }

    /// The contents of bins 1..=N.
    pub fn bins(&self) -> &[f64] {
        &self.cells[1..=self.nbins()]
    }

    /// `GetBinContent(i)`: a bin past the last cell reads as the last cell (the overflow), as in ROOT.
    pub fn content(&self, i: usize) -> f64 {
        self.cells[i.min(self.cells.len() - 1)]
    }

    /// `GetBinError(i)` with `kNormal` errors: the square root of the sum of squared weights, or of |content|
    /// without them.
    pub fn error(&self, i: usize) -> f64 {
        let i = i.min(self.cells.len() - 1);
        match &self.sumw2 {
            Some(s) => s[i].sqrt(),
            None => self.cells[i].abs().sqrt(),
        }
    }

    fn store(&self, v: f64) -> f64 {
        if self.float {
            v as f32 as f64
        } else {
            v
        }
    }

    /// `Integral()`: the sum of bins 1..=N (no underflow or overflow).
    pub fn integral(&self) -> f64 {
        self.bins().iter().sum()
    }

    /// `TH1::Sumw2()`: keep sums of squared weights, starting from |content| when the histogram has entries.
    fn sumw2_on(&mut self) {
        if self.sumw2.is_none() {
            self.sumw2 = Some(if self.entries > 0.0 { self.cells.iter().map(|v| v.abs()).collect() } else { vec![0.0; self.cells.len()] });
        }
    }

    /// `TH1::Scale(c)`: creates the sums of squared weights first, then scales every cell (and them by c²).
    pub fn scale(&mut self, c: f64) {
        self.sumw2_on();
        self.cells = self.cells.iter().map(|&v| self.store(c * v)).collect();
        if let Some(s) = &mut self.sumw2 {
            for v in s.iter_mut() {
                *v *= c * c;
            }
        }
    }

    /// `SetBinContent(i, v)`, which also counts an entry.
    pub fn set_content(&mut self, i: usize, v: f64) {
        self.cells[i] = self.store(v);
        self.entries += 1.0;
    }

    /// `TH1::Copy` into a fresh `TH1F` (`Process::ShapeAsTH1F`): the contents rounded to 32-bit floats, the sums of
    /// squared weights and the entries as they are.
    pub fn to_th1f(&self) -> H {
        H { float: true, cells: self.cells.iter().map(|&v| v as f32 as f64).collect(), sumw2: self.sumw2.clone(), entries: self.entries }
    }

    /// `TH1::Reset()`: contents, sums of squared weights (kept, at zero) and entries to zero.
    pub fn reset(&mut self) {
        self.cells.iter_mut().for_each(|v| *v = 0.0);
        if let Some(s) = &mut self.sumw2 {
            s.iter_mut().for_each(|v| *v = 0.0);
        }
        self.entries = 0.0;
    }

    /// `TH1::Add(other)`: cell by cell, squared errors added; ROOT refuses (and changes nothing) when the bin counts
    /// differ, which is returned as `false`.
    pub fn add(&mut self, other: &H) -> bool {
        if other.cells.len() != self.cells.len() {
            return false;
        }
        if self.sumw2.is_none() && other.sumw2.is_some() {
            self.sumw2_on();
        }
        for i in 0..self.cells.len() {
            self.cells[i] = self.store(self.cells[i] + other.cells[i]);
            if let Some(s) = &mut self.sumw2 {
                let e = other.error(i);
                s[i] += e * e;
            }
        }
        self.entries += other.entries;
        true
    }
}

/// What looking up an object in a shapes file found.
#[derive(Debug, Clone, PartialEq)]
pub enum Fetched {
    /// A `TH1F` or `TH1D`.
    Hist(H),
    /// The file could not be opened (the reason).
    NoFile(String),
    /// The file has no object of that name.
    Missing,
    /// There is an object, but not a one-dimensional histogram this reader can read (the reason).
    Unreadable(String),
}

struct Opened {
    file: RootFile<LocalFile>,
    directories: HashMap<String, HashMap<String, Key>>,
}

/// Every shapes file a card names, each opened once, and every object looked up, each read once.
#[derive(Default)]
pub struct Files {
    opened: HashMap<PathBuf, Result<Opened, String>>,
    cache: HashMap<(PathBuf, String), Fetched>,
}

impl Files {
    /// The object `name` (`dir/sub/hist`) in the file at `path`.
    pub fn get(&mut self, path: &Path, name: &str) -> Fetched {
        let key = (path.to_path_buf(), name.to_string());
        if let Some(f) = self.cache.get(&key) {
            return f.clone();
        }
        let fetched = self.fetch(path, name);
        self.cache.insert(key, fetched.clone());
        fetched
    }

    /// Whether the file at `path` opens as a ROOT file.
    pub fn opens(&mut self, path: &Path) -> Result<(), String> {
        self.open(path).map(|_| ())
    }

    fn open(&mut self, path: &Path) -> Result<&mut Opened, String> {
        let entry = self.opened.entry(path.to_path_buf()).or_insert_with(|| {
            LocalFile::open(path)
                .and_then(RootFile::open)
                .map(|file| Opened { file, directories: HashMap::new() })
                .map_err(|e| e.to_string())
        });
        entry.as_mut().map_err(|e| e.clone())
    }

    fn fetch(&mut self, path: &Path, name: &str) -> Fetched {
        let opened = match self.open(path) {
            Ok(o) => o,
            Err(e) => return Fetched::NoFile(e),
        };
        let trimmed = name.trim_matches('/');
        let (dir, hist) = trimmed.rsplit_once('/').unwrap_or(("", trimmed));
        if !opened.directories.contains_key(dir) {
            let keys = match opened.file.directory_keys_at(dir) {
                Ok(keys) => latest_cycles(&keys).into_iter().map(|k| (k.name.clone(), k.clone())).collect(),
                Err(hep_root::Error::KeyNotFound(_)) => HashMap::new(),
                Err(e) => return Fetched::Unreadable(e.to_string()),
            };
            opened.directories.insert(dir.to_string(), keys);
        }
        let Some(k) = opened.directories[dir].get(hist) else { return Fetched::Missing };
        if !hep_root::histogram::is_histogram1d(&k.class_name) {
            return Fetched::Unreadable(format!("a {}, not a TH1F or TH1D", k.class_name));
        }
        match opened.file.histogram(k) {
            Ok(h) => Fetched::Hist(H::from_root(&h)),
            Err(e) => Fetched::Unreadable(e.to_string()),
        }
    }
}

/// The shapes rule that covers `process` in `channel`, by Combine's and CombineHarvester's precedence: (process,
/// channel), then (`*`, channel), then (process, `*`), then (`*`, `*`) (`ShapeTools.py` `getShape`,
/// `CombineHarvester::GenerateShapeMapAttempts`). `rules` holds (process, channel) of each rule, in card order; the
/// first rule of a pair wins.
pub fn resolve(rules: &[(String, String)], process: &str, channel: &str) -> Option<usize> {
    for (p, c) in [(process, channel), ("*", channel), (process, "*"), ("*", "*")] {
        if let Some(i) = rules.iter().position(|(rp, rc)| rp == p && rc == c) {
            return Some(i);
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn th1_operations_as_root() {
        // Values checked with ROOT 6.38.04 (TH1::Scale creates Sumw2 from |content| when fEntries > 0, else zeros).
        let mut h = H::from_bins(true, &[4.0, 6.0], None);
        assert_eq!(h.integral(), 10.0);
        h.scale(0.1);
        assert_eq!(h.content(1), 0.4f32 as f64);
        assert!((h.error(1) - 0.2).abs() < 1e-12);
        let mut z = H::from_bins(true, &[4.0, 0.0], None);
        z.entries = 0.0;
        z.scale(0.5);
        assert_eq!(z.error(1), 0.0);
        let d = H::from_bins(false, &[0.1, -0.3], None);
        assert_eq!(d.to_th1f().content(1), 0.10000000149011612);
        // past the last bin: the overflow
        let mut o = H::from_bins(true, &[1.0, 2.0], None);
        o.cells[3] = 5.0;
        assert_eq!(o.content(7), 5.0);
    }

    #[test]
    fn precedence_as_combine() {
        let rules: Vec<(String, String)> =
            [("*", "*"), ("sig", "*"), ("*", "A")].iter().map(|(p, c)| (p.to_string(), c.to_string())).collect();
        assert_eq!(resolve(&rules, "sig", "A"), Some(2)); // (*, A) before (sig, *)
        assert_eq!(resolve(&rules, "sig", "B"), Some(1));
        assert_eq!(resolve(&rules, "bkg", "B"), Some(0));
    }
}
