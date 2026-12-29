//! The histograms and RooWorkspaces of the shapes files, each read once, and a small model of ROOT's `TH1` for the
//! operations CombineHarvester applies to the histograms.
//!
//! The official checks compare numbers that CombineHarvester gets after a chain of `TH1` operations (normalise at
//! import, copy into a `TH1F`, zero the negative bins, scale by the rate, add the processes), and some of their
//! outcomes depend on ROOT details: a `TH1F` stores its contents as 32-bit floats and a `TH1I` as whole numbers
//! (so normalising one empties it), `TH1::Scale` always creates the sums of squared weights (from the contents when
//! the histogram had none and `fEntries > 0`, as zeros otherwise), `SetBinContent` counts an entry, and a bin past
//! the last one reads as the overflow. [`H`] keeps those (each checked against ROOT 6.38).

use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::rc::Rc;

use hep_root::file::{latest_cycles, Key};
use hep_root::streamer_info::ElementKind;
use hep_root::{BinErrorOption, Dataset, LocalFile, Node, RootFile, Workspace};

/// The class of a one- or two-dimensional histogram, by what a cell holds.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Class {
    /// `TH1C`: whole numbers.
    C,
    /// `TH1S`: whole numbers.
    S,
    /// `TH1I`: whole numbers.
    I,
    /// `TH1L`: whole numbers.
    L,
    /// `TH1F`: 32-bit floats.
    F,
    /// `TH1D`: doubles.
    D,
    /// `TH2C`: 2D whole numbers.
    C2,
    /// `TH2S`: 2D whole numbers.
    S2,
    /// `TH2I`: 2D whole numbers.
    I2,
    /// `TH2L`: 2D whole numbers.
    L2,
    /// `TH2F`: 2D 32-bit floats.
    F2,
    /// `TH2D`: 2D doubles.
    D2,
}

impl Class {
    /// The class called `name`, if it is a one- or two-dimensional histogram class.
    pub fn of(name: &str) -> Option<Class> {
        Some(match name {
            "TH1C" => Class::C,
            "TH1S" => Class::S,
            "TH1I" => Class::I,
            "TH1L" => Class::L,
            "TH1F" => Class::F,
            "TH1D" => Class::D,
            "TH2C" => Class::C2,
            "TH2S" => Class::S2,
            "TH2I" => Class::I2,
            "TH2L" => Class::L2,
            "TH2F" => Class::F2,
            "TH2D" => Class::D2,
            _ => return None,
        })
    }

    /// ROOT's name of the class.
    pub fn name(self) -> &'static str {
        match self {
            Class::C => "TH1C",
            Class::S => "TH1S",
            Class::I => "TH1I",
            Class::L => "TH1L",
            Class::F => "TH1F",
            Class::D => "TH1D",
            Class::C2 => "TH2C",
            Class::S2 => "TH2S",
            Class::I2 => "TH2I",
            Class::L2 => "TH2L",
            Class::F2 => "TH2F",
            Class::D2 => "TH2D",
        }
    }

    /// 1 for `TH1*`, 2 for `TH2*`.
    pub fn dimension(self) -> usize {
        match self {
            Class::C | Class::S | Class::I | Class::L | Class::F | Class::D => 1,
            Class::C2 | Class::S2 | Class::I2 | Class::L2 | Class::F2 | Class::D2 => 2,
        }
    }

    /// A `TH1F`, `TH1D`, `TH2F` or `TH2D`: floating-point histogram classes that can be normalised and summed.
    pub fn real(self) -> bool {
        matches!(self, Class::F | Class::D | Class::F2 | Class::D2)
    }

    /// A one-dimensional floating-point histogram (`TH1F` or `TH1D`): what CombineHarvester's
    /// `Process::ShapeAsTH1F` accepts (`VAL-16`).
    pub fn real_1d(self) -> bool {
        matches!(self, Class::F | Class::D)
    }
}

/// A one- or two-dimensional histogram as ROOT holds it: every cell (underflow, the bins, overflow; 2D histograms
/// flattened in Combine's `FastHisto2D` order `ix` outer `0..nx`, `iy` inner `0..ny` between zero flow cells), the
/// sums of squared weights if it keeps them, and `fEntries`.
#[derive(Debug, Clone, PartialEq)]
pub struct H {
    /// What a cell holds: a `TH1F`/`TH2F` rounds its contents to 32-bit floats, an integer class cuts them to whole numbers.
    pub class: Class,
    /// The `bins + 2` cells.
    pub cells: Vec<f64>,
    /// `fSumw2`, one per cell; `None` when `GetSumw2N() == 0`.
    pub sumw2: Option<Vec<f64>>,
    /// `fEntries`.
    pub entries: f64,
    /// `GetBinErrorOption()`: the errors the histogram is set to give (`kNormal`, or Poisson intervals). It stays
    /// with the histogram through `Clone`, `Scale` and `Copy`.
    pub(crate) error_option: BinErrorOption,
    /// For 2D histograms (`TH2*`), the `(nx, ny)` bin counts; `None` for 1D histograms.
    pub dims_2d: Option<(usize, usize)>,
}

impl H {
    /// The one-dimensional histogram of class `class` as read from a file.
    pub(crate) fn from_root(class: Class, h: &hep_root::Histogram1D) -> H {
        H {
            class,
            cells: h.contents.clone(),
            sumw2: (!h.sumw2.is_empty()).then(|| h.sumw2.clone()),
            entries: h.entries,
            error_option: h.bin_error_option,
            dims_2d: None,
        }
    }

    /// The two-dimensional histogram of class `class` as read from a file, flattened in Combine's deterministic
    /// `FastHisto2D` / `FastVerticalInterpHistPdf2D2` order (`ix` in `0..nx`, `iy` in `0..ny`).
    pub(crate) fn from_root_2d(class: Class, h: &hep_root::Histogram2D) -> H {
        let (nx, ny) = (h.x_axis.bins, h.y_axis.bins);
        let mut cells = Vec::with_capacity(nx * ny + 2);
        cells.push(0.0);
        let has_sumw2 = !h.sumw2.is_empty();
        let mut sumw2 = has_sumw2.then(|| {
            let mut v = Vec::with_capacity(nx * ny + 2);
            v.push(0.0);
            v
        });
        for ix in 0..nx {
            for iy in 0..ny {
                let cell = h.cell(ix + 1, iy + 1).expect("in-range 2D bin");
                cells.push(h.contents[cell]);
                if let Some(ref mut s) = sumw2 {
                    s.push(h.sumw2[cell]);
                }
            }
        }
        cells.push(0.0);
        if let Some(ref mut s) = sumw2 {
            s.push(0.0);
        }
        H {
            class,
            cells,
            sumw2,
            entries: h.entries,
            error_option: h.bin_error_option,
            dims_2d: Some((nx, ny)),
        }
    }

    /// A histogram with these bin contents (no underflow or overflow), with or without sums of squared weights.
    pub fn from_bins(class: Class, bins: &[f64], sumw2: Option<&[f64]>) -> H {
        let mut cells = vec![0.0];
        cells.extend_from_slice(bins);
        cells.push(0.0);
        let sumw2 = sumw2.map(|s| {
            let mut v = vec![0.0];
            v.extend_from_slice(s);
            v.push(0.0);
            v
        });
        let mut h = H {
            class,
            cells,
            sumw2,
            entries: bins.len() as f64,
            error_option: BinErrorOption::Normal,
            dims_2d: None,
        };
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

    /// `GetBinError(i)`: the square root of the sum of squared weights, or of |content| without them (whatever
    /// the bin error option, which only `GetBinErrorLow` and `GetBinErrorUp` follow).
    pub fn error(&self, i: usize) -> f64 {
        let i = i.min(self.cells.len() - 1);
        match &self.sumw2 {
            Some(s) => s[i].sqrt(),
            None => self.cells[i].abs().sqrt(),
        }
    }

    /// What a cell keeps of `v` (`UpdateBinContent`, a cast to the cell's type): an integer class drops the
    /// fraction. The ranges of the integer types are not modelled.
    fn store(&self, v: f64) -> f64 {
        match self.class {
            Class::F | Class::F2 => v as f32 as f64,
            Class::D | Class::D2 => v,
            Class::C
            | Class::S
            | Class::I
            | Class::L
            | Class::C2
            | Class::S2
            | Class::I2
            | Class::L2 => v.trunc(),
        }
    }

    /// `Integral()`: the sum of bins 1..=N (no underflow or overflow).
    pub fn integral(&self) -> f64 {
        self.bins().iter().sum()
    }

    /// `TH1::Sumw2()`: keep sums of squared weights, starting from |content| when the histogram has entries.
    fn sumw2_on(&mut self) {
        if self.sumw2.is_none() {
            self.sumw2 = Some(if self.entries > 0.0 {
                self.cells.iter().map(|v| v.abs()).collect()
            } else {
                vec![0.0; self.cells.len()]
            });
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

    /// `TH1::Copy` into a fresh `TH1F` (`Process::ShapeAsTH1F`, which takes a `TH1F` or a `TH1D` only): the contents
    /// rounded to 32-bit floats, the sums of squared weights, the entries and the bin error option as they are.
    pub fn to_th1f(&self) -> H {
        H {
            class: Class::F,
            cells: self.cells.iter().map(|&v| v as f32 as f64).collect(),
            ..self.clone()
        }
    }

    /// `TH1::Reset()`: contents, sums of squared weights (kept, at zero) and entries to zero.
    pub fn reset(&mut self) {
        self.cells.iter_mut().for_each(|v| *v = 0.0);
        if let Some(s) = &mut self.sumw2 {
            s.iter_mut().for_each(|v| *v = 0.0);
        }
        self.entries = 0.0;
    }

    /// `TH1::Add(other)` of a `TH1F`/`TH1D` (or flattened `TH2F`/`TH2D`): cell by cell, squared errors added; ROOT
    /// refuses (and changes nothing) when the bin counts (or 2D dimensions) differ, which is returned as `false`.
    pub fn add(&mut self, other: &H) -> bool {
        if other.cells.len() != self.cells.len() || other.dims_2d != self.dims_2d {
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
    /// A one-dimensional histogram (`TH1F`, `TH1D`, or an integer class).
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

/// A `RooWorkspace` as hep-root reads it (nothing in it is evaluated), with the base classes of every class the
/// file's streamer infos describe, so that what `RooWorkspace::function` and `dynamic_cast` would accept can be told.
#[derive(Debug)]
pub struct Ws {
    pub(crate) w: Workspace,
    bases: HashMap<String, Vec<String>>,
}

impl Ws {
    /// Whether `class` is `base` or derives from it, by the file's streamer infos; `None` when a class on the way
    /// is not described there.
    pub fn is_a(&self, class: &str, base: &str) -> Option<bool> {
        // each class is looked at once: a file can describe a class as a base of its own base
        let (mut seen, mut todo, mut known) = (HashSet::new(), vec![class], true);
        while let Some(c) = todo.pop() {
            if c == base {
                return Some(true);
            }
            if !seen.insert(c) {
                continue;
            }
            match self.bases.get(c) {
                Some(bases) => todo.extend(bases.iter().map(String::as_str)),
                None => known = false,
            }
        }
        known.then_some(false)
    }

    /// `RooWorkspace::data(name)`: a dataset of the workspace (not an embedded one).
    pub(crate) fn data(&self, name: &str) -> Option<&Dataset> {
        self.w.datasets.iter().find(|d| d.name == name)
    }

    /// `RooWorkspace::arg(name)`: a node the workspace owns (a pdf, a function, a variable, a category).
    pub(crate) fn arg(&self, name: &str) -> Option<&Node> {
        self.w.nodes.iter().find(|n| n.name == name)
    }
}

/// What reading a `RooWorkspace` gave: the workspace, or why hep-root could not read it (a class or layout it does
/// not read, for instance).
pub type WsRead = Rc<Result<Ws, String>>;

/// Every shapes file a card names, each opened once, and every object looked up, each read once.
#[derive(Default)]
pub struct Files {
    opened: HashMap<PathBuf, Result<Opened, String>>,
    cache: HashMap<(PathBuf, String), Fetched>,
    workspaces: HashMap<(PathBuf, String), WsRead>,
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

    /// The class of the object `name` (`dir/sub/object`) in the file at `path`: `Ok(None)` when the file has no
    /// such object, `Err` when the file does not open or the directory cannot be read.
    pub fn class_of(&mut self, path: &Path, name: &str) -> Result<Option<String>, String> {
        let opened = self.open(path)?;
        Ok(key(opened, name)?.map(|k| k.class_name))
    }

    /// The `RooWorkspace` `name` (`dir/sub/w`) of the file at `path`, read once: `Ok(None)` when the file has no
    /// `RooWorkspace` of that name, `Err` when the file does not open or the directory cannot be read (as
    /// [`Files::class_of`]).
    pub fn workspace(&mut self, path: &Path, name: &str) -> Result<Option<WsRead>, String> {
        let k = (path.to_path_buf(), name.to_string());
        if let Some(w) = self.workspaces.get(&k) {
            return Ok(Some(w.clone()));
        }
        if self.class_of(path, name)?.as_deref() != Some("RooWorkspace") {
            return Ok(None);
        }
        let opened = self.open(path)?;
        let read = (|| {
            let w = opened.file.workspace_at(name.trim_matches('/'))?;
            let mut bases: HashMap<String, Vec<String>> = HashMap::new();
            for info in opened.file.streamer_infos()? {
                let of = info
                    .elements
                    .iter()
                    .filter(|e| e.kind == ElementKind::Base)
                    .map(|e| e.name.clone());
                bases.entry(info.class).or_default().extend(of);
            }
            Ok::<_, hep_root::Error>(Ws { w, bases })
        })()
        .map_err(|e| e.to_string());
        let read = Rc::new(read);
        self.workspaces.insert(k, read.clone());
        Ok(Some(read))
    }

    fn open(&mut self, path: &Path) -> Result<&mut Opened, String> {
        let entry = self.opened.entry(path.to_path_buf()).or_insert_with(|| {
            LocalFile::open(path)
                .and_then(RootFile::open)
                .map(|file| Opened {
                    file,
                    directories: HashMap::new(),
                })
                .map_err(|e| e.to_string())
        });
        entry.as_mut().map_err(|e| e.clone())
    }

    fn fetch(&mut self, path: &Path, name: &str) -> Fetched {
        let opened = match self.open(path) {
            Ok(o) => o,
            Err(e) => return Fetched::NoFile(e),
        };
        let k = match key(opened, name) {
            Ok(Some(k)) => k,
            Ok(None) => return Fetched::Missing,
            Err(e) => return Fetched::Unreadable(e),
        };
        let Some(class) = Class::of(&k.class_name) else {
            return Fetched::Unreadable(format!(
                "a {}, not a one- or two-dimensional histogram (TH1F, TH1D, TH2F, TH2D, ...)",
                k.class_name
            ));
        };
        match opened.file.any_histogram(&k) {
            Ok(hep_root::AnyHistogram::One(h)) => Fetched::Hist(H::from_root(class, &h)),
            Ok(hep_root::AnyHistogram::Two(h)) => Fetched::Hist(H::from_root_2d(class, &h)),
            Ok(hep_root::AnyHistogram::Three(_)) => Fetched::Unreadable(format!(
                "a {}, not a one- or two-dimensional histogram",
                k.class_name
            )),
            Err(e) => Fetched::Unreadable(e.to_string()),
        }
    }
}

/// The key of the object `name` (`dir/sub/object`), highest cycle; the keys of each directory are listed once.
fn key(opened: &mut Opened, name: &str) -> Result<Option<Key>, String> {
    let trimmed = name.trim_matches('/');
    let (dir, object) = trimmed.rsplit_once('/').unwrap_or(("", trimmed));
    if !opened.directories.contains_key(dir) {
        let keys = match opened.file.directory_keys_at(dir) {
            Ok(keys) => latest_cycles(&keys)
                .into_iter()
                .map(|k| (k.name.clone(), k.clone()))
                .collect(),
            Err(hep_root::Error::KeyNotFound(_)) => HashMap::new(),
            Err(e) => return Err(e.to_string()),
        };
        opened.directories.insert(dir.to_string(), keys);
    }
    Ok(opened.directories[dir].get(object).cloned())
}

/// The shapes rule that covers `process` in `channel`, by Combine's and CombineHarvester's precedence: (process,
/// channel), then (`*`, channel), then (process, `*`), then (`*`, `*`) (`ShapeTools.py` `getShape`,
/// `CombineHarvester::GenerateShapeMapAttempts`). `rules` holds (process, channel) of each rule, in card order; the
/// first rule of a pair wins.
pub fn resolve(rules: &[(String, String)], process: &str, channel: &str) -> Option<usize> {
    for (p, c) in [
        (process, channel),
        ("*", channel),
        (process, "*"),
        ("*", "*"),
    ] {
        if let Some(i) = rules.iter().position(|(rp, rc)| rp == p && rc == c) {
            return Some(i);
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `Ws::is_a` over base classes as a file's streamer infos give them: a class is its bases' bases, an
    /// undescribed class on the way leaves the answer open unless the base was found, and a file that describes
    /// classes as bases of each other (which no ROOT writes, but a file can say) ends the search all the same.
    #[test]
    fn is_a_follows_the_bases_a_file_describes() {
        let ws = |bases: &[(&str, &[&str])]| Ws {
            w: Workspace {
                name: "w".into(),
                title: String::new(),
                nodes: vec![],
                variables: vec![],
                categories: vec![],
                datasets: vec![],
                embedded_datasets: vec![],
                snapshots: vec![],
                named_sets: vec![],
                generic_objects: vec![],
                data_hists: vec![],
                data_sets: vec![],
                hist_pdfs: vec![],
                formulas: vec![],
                model_configs: vec![],
                hypo_test_results: vec![],
                hypo_test_inverter_results: vec![],
            },
            bases: bases
                .iter()
                .map(|(class, of)| {
                    (
                        class.to_string(),
                        of.iter().map(|b| b.to_string()).collect(),
                    )
                })
                .collect(),
        };
        let w = ws(&[
            ("RooGaussian", &["RooAbsPdf"]),
            ("RooAbsPdf", &["RooAbsReal"]),
            ("RooAbsReal", &["RooAbsArg"]),
            ("RooAbsArg", &["TNamed", "RooPrintable"]),
            ("TNamed", &[]),
            ("RooPrintable", &[]),
        ]);
        assert_eq!(w.is_a("RooGaussian", "RooAbsReal"), Some(true));
        assert_eq!(w.is_a("RooGaussian", "RooGaussian"), Some(true));
        assert_eq!(w.is_a("RooAbsReal", "RooAbsPdf"), Some(false));
        assert_eq!(
            w.is_a("RooUnknown", "RooAbsReal"),
            None,
            "a class the file does not describe"
        );
        // TNamed's base is not described: found on another branch is still found, not found is open
        let open = ws(&[
            ("RooAbsArg", &["TNamed", "RooPrintable"]),
            ("TNamed", &["TObject"]),
            ("RooPrintable", &[]),
        ]);
        assert_eq!(open.is_a("RooAbsArg", "RooPrintable"), Some(true));
        assert_eq!(open.is_a("RooAbsArg", "RooAbsReal"), None);
        // classes described as bases of each other, and of themselves
        let cyclic = ws(&[("A", &["B", "A"]), ("B", &["A", "C"]), ("C", &[])]);
        assert_eq!(cyclic.is_a("A", "C"), Some(true));
        assert_eq!(cyclic.is_a("A", "D"), Some(false));
        assert_eq!(cyclic.is_a("C", "A"), Some(false));
    }

    #[test]
    fn th1_operations_as_root() {
        // Values checked with ROOT 6.38.04 (TH1::Scale creates Sumw2 from |content| when fEntries > 0, else zeros).
        let mut h = H::from_bins(Class::F, &[4.0, 6.0], None);
        assert_eq!(h.integral(), 10.0);
        h.scale(0.1);
        assert_eq!(h.content(1), 0.4f32 as f64);
        assert!((h.error(1) - 0.2).abs() < 1e-12);
        let mut z = H::from_bins(Class::F, &[4.0, 0.0], None);
        z.entries = 0.0;
        z.scale(0.5);
        assert_eq!(z.error(1), 0.0);
        let d = H::from_bins(Class::D, &[0.1, -0.3], None);
        assert_eq!(d.to_th1f().content(1), 0.10000000149011612);
        // past the last bin: the overflow
        let mut o = H::from_bins(Class::F, &[1.0, 2.0], None);
        o.cells[3] = 5.0;
        assert_eq!(o.content(7), 5.0);
    }

    #[test]
    fn integer_histograms_keep_whole_numbers() {
        // Values checked with ROOT 6.38.04, the same for TH1C, TH1S, TH1I and TH1L: Scale and SetBinContent cut
        // toward zero, the sums of squared weights are made and scaled as for any class, and normalising empties
        // the histogram (also a one-bin one when 1/n * n falls below 1, as for 49).
        for class in [Class::C, Class::S, Class::I, Class::L] {
            let h = H::from_bins(class, &[7.0, 5.0, 3.0], None);
            let mut half = h.clone();
            half.scale(0.5);
            assert_eq!(half.bins(), [3.0, 2.0, 1.0]);
            assert_eq!(
                (half.error(1), half.error(3)),
                (1.75f64.sqrt(), 0.75f64.sqrt())
            );
            let mut unit = h.clone();
            unit.scale(1.0 / h.integral());
            assert_eq!((unit.bins(), unit.integral()), (&[0.0, 0.0, 0.0][..], 0.0));
            assert!((unit.error(1) - 0.176383).abs() < 1e-6);
            unit.scale(15.0);
            assert_eq!(unit.bins(), [0.0, 0.0, 0.0]);
            assert!((unit.error(1) - 7f64.sqrt()).abs() < 1e-12);
            let mut set = h.clone();
            set.set_content(1, -3.7);
            set.set_content(2, 3.7);
            set.set_content(3, 0.9);
            assert_eq!((set.bins(), set.entries), (&[-3.0, 3.0, 0.0][..], 6.0));
            for (n, kept) in [(3.0, 1.0), (7.0, 1.0), (49.0, 0.0), (10.0, 1.0)] {
                let mut one = H::from_bins(class, &[n], None);
                one.scale(1.0 / one.integral());
                assert_eq!(one.content(1), kept, "{n}");
            }
        }
        assert_eq!(Class::of("TH1I").map(Class::name), Some("TH1I"));
        assert_eq!(Class::of("TH2F"), Some(Class::F2));
        assert_eq!(Class::of("TH2D").map(Class::name), Some("TH2D"));
        assert_eq!((Class::F2.dimension(), Class::F2.real()), (2, true));
        assert_eq!((Class::of("TH3F"), Class::of("TProfile")), (None, None));
    }

    #[test]
    fn precedence_as_combine() {
        let rules: Vec<(String, String)> = [("*", "*"), ("sig", "*"), ("*", "A")]
            .iter()
            .map(|(p, c)| (p.to_string(), c.to_string()))
            .collect();
        assert_eq!(resolve(&rules, "sig", "A"), Some(2)); // (*, A) before (sig, *)
        assert_eq!(resolve(&rules, "sig", "B"), Some(1));
        assert_eq!(resolve(&rules, "bkg", "B"), Some(0));
    }
}
