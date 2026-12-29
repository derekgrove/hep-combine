//! Read the histograms a datacard's `shapes` lines point to: both 1D (`TH1*`) and 2D (`TH2*`) templates.
//!
//! Used for template shapes, shape systematics (`shape`, `shapeN`, `shapeU`, `shape?`), physical bin-edge
//! preservation, and the MC statistical error of each (bin, process) needed by `autoMCStats`.
//!
//! Rule matching follows Combine (`ShapeTools.py` `getShape`): an exact (process, channel) rule beats
//! (*, channel), which beats (process, *), which beats (*, *). `$PROCESS`, `$CHANNEL` and `$MASS` are substituted.
//! 2D histograms (`TH2*`) are flattened in Combine's deterministic `FastHisto2D` / `FastVerticalInterpHistPdf2D2`
//! bin order (`ix` outer in `0..nx`, `iy` inner in `0..ny`, flat index `ix * ny + iy`), while preserving exact
//! physical `x` and `y` bin edges in [`Expanded::bin_edges`].

use std::collections::hash_map::Entry;
use std::collections::HashMap;
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};

use hep_root::file::{latest_cycles, Key};
use hep_root::{AnyHistogram, LocalFile, RootFile};

use crate::datacard::{Datacard, Effect, Gamma, LogNormal, ShapeSyst, ShapesLine};
use crate::error::{EngineError, EngineResult};
use crate::model::{McErrors, Morph, Template, TemplateMode};

/// Maximum byte allocation permitted for any single ROOT header/directory/key payload (`EXT-35`).
const MAX_ROOT_HEADER_ALLOC: u64 = 256 * 1024 * 1024;

/// The big-endian number at `at`.
fn be_u32(buf: &[u8], at: usize) -> u64 {
    buf[at..at + 4].iter().fold(0, |n, &b| (n << 8) | b as u64)
}

fn be_u64(buf: &[u8], at: usize) -> u64 {
    (be_u32(buf, at) << 32) | be_u32(buf, at + 4)
}

fn read_exact_at(
    file: &mut std::fs::File,
    offset: u64,
    buf: &mut [u8],
    path: &Path,
) -> EngineResult<()> {
    let read = file.seek(SeekFrom::Start(offset));
    read.and_then(|_| file.read_exact(buf)).map_err(|err| {
        let path = path.display().to_string();
        if err.kind() == std::io::ErrorKind::UnexpectedEof {
            let message = format!("truncated ROOT header at offset {offset}: {err}");
            EngineError::shape(Some(path), message)
        } else {
            EngineError::io_with_path(path, err)
        }
    })
}

/// Pre-open binary sanity check for ROOT `.root` files (`EXT-35`).
///
/// Validates the `TFile` header (`magic == "root"`, `fBEGIN`, `fEND`, `fSeekInfo`/`fNbytesInfo`,
/// `fSeekFree`/`fNbytesFree`, `fNbytesName`), the top-level key `fNbytes`, the top `TDirectory`
/// (`fNbytesKeys`, `fSeekKeys`), and the key-list `TKey` (`fNbytes`, `fObjlen`) against both the
/// actual file size on disk and `MAX_ROOT_HEADER_ALLOC` (`256 MiB`) BEFORE calling
/// `hep_root::RootFile::open`, preventing multi-gigabyte OOM allocations on corrupted/crafted files.
pub fn validate_root_header(path: &Path) -> Result<u64, String> {
    validate_root_header_typed(path).map_err(String::from)
}

/// Typed variant of [`validate_root_header`] returning [`EngineError::Io`] for filesystem errors
/// and [`EngineError::ShapeError`] for malformed or out-of-bounds ROOT headers (`ARCH-04`).
pub fn validate_root_header_typed(path: &Path) -> EngineResult<u64> {
    let io_error = |err| EngineError::io_with_path(path.display().to_string(), err);
    let mut file = std::fs::File::open(path).map_err(io_error)?;
    let file_len = file.metadata().map_err(io_error)?.len();
    let invalid = |message: String| {
        Err(EngineError::shape(
            Some(path.display().to_string()),
            message,
        ))
    };
    let corrupted = |message: String| invalid(format!("corrupted ROOT header: {message}"));
    let fits = |offset: u64, nbytes: u64| {
        nbytes <= MAX_ROOT_HEADER_ALLOC && offset.saturating_add(nbytes) <= file_len
    };
    let too_large = format!("exceeds file size ({file_len} bytes) or 256 MiB limit");

    if file_len < 64 {
        return corrupted(format!("file too small ({file_len} bytes)"));
    }
    let mut head = [0u8; 64];
    read_exact_at(&mut file, 0, &mut head, path)?;
    if !head.starts_with(b"root") {
        return invalid("invalid ROOT file magic (expected 'root')".into());
    }
    let version = be_u32(&head, 4);
    let begin = be_u32(&head, 8);
    let is_large = version >= 1_000_000;
    let [end, seek_free, nbytes_free, nbytes_name, seek_info, nbytes_info] = if is_large {
        [
            be_u64(&head, 12),
            be_u64(&head, 20),
            be_u32(&head, 28),
            be_u32(&head, 36),
            be_u64(&head, 45),
            be_u32(&head, 53),
        ]
    } else {
        [12, 16, 20, 28, 37, 41].map(|at| be_u32(&head, at))
    };
    if begin < 32 || begin > file_len {
        return corrupted(format!(
            "fBEGIN ({begin}) out of file range ({file_len} bytes)"
        ));
    }
    if end > file_len {
        return corrupted(format!("fEND ({end}) exceeds file size ({file_len} bytes)"));
    }
    if !fits(seek_info, nbytes_info) {
        return corrupted(format!(
            "fNbytesInfo ({nbytes_info}) at fSeekInfo ({seek_info}) {too_large}"
        ));
    }
    if !fits(seek_free, nbytes_free) {
        return corrupted(format!(
            "fNbytesFree ({nbytes_free}) at fSeekFree ({seek_free}) {too_large}"
        ));
    }
    if !fits(begin, nbytes_name) {
        return corrupted(format!(
            "fNbytesName ({nbytes_name}) at fBEGIN ({begin}) exceeds file size ({file_len} bytes)"
        ));
    }

    // Validate top key header at fBEGIN
    if fits(begin, 4) {
        let mut raw = [0u8; 4];
        read_exact_at(&mut file, begin, &mut raw, path)?;
        let nbytes = i32::from_be_bytes(raw);
        if nbytes <= 0 || !fits(begin, nbytes as u64) {
            return corrupted(format!("top key fNbytes ({nbytes}) {too_large}"));
        }
    }

    // Validate top TDirectory record (`fNbytesKeys`, `fSeekKeys`)
    let dir_start = begin + nbytes_name;
    let available = file_len - dir_start;
    if available < 30 {
        return corrupted(format!(
            "top directory at offset {dir_start} truncated ({available} bytes left)"
        ));
    }
    let mut dir = vec![0u8; available.min(42) as usize];
    read_exact_at(&mut file, dir_start, &mut dir, path)?;
    let is_large = u16::from_be_bytes([dir[0], dir[1]]) > 1000;
    if is_large && dir.len() < 42 {
        return corrupted("64-bit top directory truncated".into());
    }
    let nbytes_keys = be_u32(&dir, 10);
    let seek_keys = if is_large {
        be_u64(&dir, 34)
    } else {
        be_u32(&dir, 26)
    };
    if !fits(seek_keys, nbytes_keys) {
        return corrupted(format!(
            "fNbytesKeys ({nbytes_keys}) at fSeekKeys ({seek_keys}) {too_large}"
        ));
    }

    // Validate key-list TKey header at fSeekKeys (`fNbytes`, `fObjlen`)
    if seek_keys > 0 && nbytes_keys >= 18 {
        let mut key = [0u8; 18];
        read_exact_at(&mut file, seek_keys, &mut key, path)?;
        let nbytes = i32::from_be_bytes([key[0], key[1], key[2], key[3]]);
        let obj_len = be_u32(&key, 6);
        if nbytes <= 0 || !fits(seek_keys, nbytes as u64) || obj_len > MAX_ROOT_HEADER_ALLOC {
            return corrupted(format!(
                "key-list TKey fNbytes ({nbytes}) / fObjlen ({obj_len}) {too_large}"
            ));
        }
    }

    Ok(file_len)
}

fn validate_key_bounds(k: &Key, file_len: u64, path: &Path, key_label: &str) -> EngineResult<()> {
    let nbytes = k.nbytes as u64;
    let obj_len = k.obj_len as u64;
    if nbytes > MAX_ROOT_HEADER_ALLOC
        || obj_len > MAX_ROOT_HEADER_ALLOC
        || k.seek_key.saturating_add(nbytes) > file_len
    {
        return Err(EngineError::shape(
            Some(format!("{}:{key_label}", path.display())),
            format!(
                "corrupted ROOT key (fNbytes={nbytes}, fObjlen={obj_len}, fSeekKey={}, file_len={file_len})",
                k.seek_key
            ),
        ));
    }
    Ok(())
}

/// Physical bin edges of a channel's histogram, preserved from the input ROOT file.
#[derive(Debug, Clone, PartialEq)]
pub enum BinEdges {
    /// 1D x-axis bin edges (`nbins + 1` monotonically increasing values).
    OneD(Vec<f64>),
    /// 2D x- and y-axis bin edges (`nx + 1` and `ny + 1` monotonically increasing values).
    ///
    /// Flattened bins follow Combine's `FastHisto2D` / `FastVerticalInterpHistPdf2D2` order:
    /// outer `ix` in `0..nx`, inner `iy` in `0..ny` (`flat = ix * ny + iy`), reading ROOT bin `(ix + 1, iy + 1)`.
    TwoD { x: Vec<f64>, y: Vec<f64> },
}

impl BinEdges {
    /// Unit-width fallback edges `[0.0, 1.0, ..., nbins as f64]` for pure counting / `FAKE` channels.
    pub fn counting(nbins: usize) -> Self {
        let n = nbins.max(1);
        BinEdges::OneD((0..=n).map(|i| i as f64).collect())
    }

    /// Total number of flattened bins (`nx` for 1D, `nx * ny` for 2D).
    pub fn nbins(&self) -> usize {
        let (nx, ny) = self.dims();
        nx * ny.unwrap_or(1)
    }

    /// Bin counts along each axis: `(nx, None)` for 1D, `(nx, Some(ny))` for 2D.
    pub fn dims(&self) -> (usize, Option<usize>) {
        match self {
            BinEdges::OneD(x) => (x.len().saturating_sub(1), None),
            BinEdges::TwoD { x, y } => (x.len().saturating_sub(1), Some(y.len().saturating_sub(1))),
        }
    }

    /// Whether these edges describe a 2D (`TH2*`) channel.
    pub fn is_2d(&self) -> bool {
        matches!(self, BinEdges::TwoD { .. })
    }

    /// The x-axis bin edges.
    pub fn x_edges(&self) -> &[f64] {
        match self {
            BinEdges::OneD(x) | BinEdges::TwoD { x, .. } => x,
        }
    }

    /// The y-axis bin edges for a 2D channel (`None` for 1D).
    pub fn y_edges(&self) -> Option<&[f64]> {
        match self {
            BinEdges::OneD(_) => None,
            BinEdges::TwoD { y, .. } => Some(y),
        }
    }

    /// Flattened 0-based bin index for 2D coordinates `(ix, iy)` in `FastHisto2D` order (`ix * ny + iy`).
    pub fn flat_index_2d(&self, ix: usize, iy: usize) -> Option<usize> {
        let (nx, Some(ny)) = self.dims() else {
            return None;
        };
        (ix < nx && iy < ny).then_some(ix * ny + iy)
    }

    /// Convert an edge array (`nbins + 1` values) to a `hep_root::write::Axis`, using `Axis::Fixed`
    /// when uniform edges reproduce every edge bit-for-bit and `Axis::Variable` otherwise.
    pub(crate) fn to_hep_axis(edges: &[f64]) -> hep_root::write::Axis {
        let n = edges.len().saturating_sub(1);
        if n >= 1 {
            let (min, max) = (edges[0], edges[n]);
            let width = (max - min) / n as f64;
            if (0..=n).all(|i| min + i as f64 * width == edges[i]) {
                return hep_root::write::Axis::Fixed { bins: n, min, max };
            }
        }
        hep_root::write::Axis::Variable(edges.to_vec())
    }
}

/// Contents, errors and physical bin edges decoded from one 1D or 2D ROOT histogram.
#[derive(Debug, Clone)]
struct ReadHist {
    values: Vec<f64>,
    errors: Vec<f64>,
    edges: BinEdges,
}

/// Extract flattened bin values, bin errors (`sqrt(fSumw2)` or `sqrt(|content|)`), and exact physical bin edges
/// from a 1D (`TH1*`) or 2D (`TH2*`) histogram.
fn extract_histogram(hist: AnyHistogram, path: &Path, key: &str) -> EngineResult<ReadHist> {
    let location = || format!("{}:{key}", path.display());
    match hist {
        AnyHistogram::One(h) => Ok(ReadHist {
            values: h.values().to_vec(),
            errors: h.variances().iter().map(|v| v.sqrt()).collect(),
            edges: BinEdges::OneD(h.x_axis.bin_edges()),
        }),
        AnyHistogram::Two(h) => {
            let (nx, ny) = (h.x_axis.bins, h.y_axis.bins);
            let mut values = Vec::with_capacity(nx * ny);
            let mut errors = Vec::with_capacity(nx * ny);
            // Combine `FastTemplate::CopyValues(const TH2&)` / `FastHisto2D` order:
            // outer ix in 0..nx, inner iy in 0..ny, flat index = ix * ny + iy.
            for ix in 0..nx {
                for iy in 0..ny {
                    let cell = h.cell(ix + 1, iy + 1).ok_or_else(|| {
                        let message = format!("out-of-range 2D bin ({}, {})", ix + 1, iy + 1);
                        EngineError::shape(Some(location()), message)
                    })?;
                    values.push(h.contents[cell]);
                    errors.push(h.variance(cell).sqrt());
                }
            }
            let (x, y) = (h.x_axis.bin_edges(), h.y_axis.bin_edges());
            Ok(ReadHist {
                values,
                errors,
                edges: BinEdges::TwoD { x, y },
            })
        }
        AnyHistogram::Three(h) => Err(EngineError::unsupported(
            format!("3D histogram ({})", h.class_name),
            format!(
                "{}: 3D histograms ({}) are not supported yet",
                location(),
                h.class_name
            ),
        )),
    }
}

/// The shapes line that covers `process` in `channel`, by Combine's precedence.
pub fn rule<'a>(card: &'a Datacard, process: &str, channel: &str) -> Option<&'a ShapesLine> {
    by_precedence(process, channel, |(p, c)| {
        let mut lines = card.shapes.iter();
        lines.find(|l| l.process == p && l.channel == c)
    })
}

fn by_precedence<'a>(
    process: &str,
    channel: &str,
    find: impl Fn((&str, &str)) -> Option<&'a ShapesLine>,
) -> Option<&'a ShapesLine> {
    let keys = [
        (process, channel),
        ("*", channel),
        (process, "*"),
        ("*", "*"),
    ];
    keys.into_iter().find_map(find)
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
    file_len: u64,
    directories: HashMap<String, HashMap<String, Key>>,
}

impl Opened {
    fn open(path: &Path) -> EngineResult<Self> {
        let error = |err| map_hep_root_error(path, None, err);
        let file_len = validate_root_header_typed(path)?;
        let local = LocalFile::open(path).map_err(error)?;
        Ok(Opened {
            file: RootFile::open(local).map_err(error)?,
            file_len,
            directories: HashMap::new(),
        })
    }

    /// The histogram at `key` (`path` is the file's), `None` where there is none.
    fn histogram(&mut self, path: &Path, key: &str) -> EngineResult<Option<ReadHist>> {
        let trimmed = key.trim_matches('/');
        let (dir, name) = trimmed.rsplit_once('/').unwrap_or(("", trimmed));
        if !self.directories.contains_key(dir) {
            let keys = match self.file.directory_keys_at(dir) {
                Ok(keys) => latest_cycles(&keys)
                    .into_iter()
                    .map(|k| (k.name.clone(), k.clone()))
                    .collect(),
                Err(hep_root::Error::KeyNotFound(_)) => HashMap::new(),
                Err(e) => return Err(map_hep_root_error(path, Some(dir), e)),
            };
            self.directories.insert(dir.to_string(), keys);
        }
        let Some(k) = self.directories[dir].get(name) else {
            return Ok(None);
        };
        validate_key_bounds(k, self.file_len, path, key)?;
        let hist = self.file.any_histogram(k);
        let hist = hist.map_err(|e| map_hep_root_error(path, Some(key), e))?;
        extract_histogram(hist, path, key).map(Some)
    }
}

/// An error that is not about one file.
fn refuse<T>(message: String) -> EngineResult<T> {
    Err(EngineError::shape(None, message))
}

/// Combine's sentinel value (`-1`) meaning "take normalization / observation from the histogram"
/// (`ShapeTools.py:537, 546`). Any other negative value is NOT a sentinel (`CARD-12`).
fn is_hist_sentinel(v: f64) -> bool {
    (v + 1.0).abs() < 1e-12
}

/// Build the `(process, channel) -> ShapesLine` lookup map, rejecting duplicate definitions
/// (`CARD-11`, matching Combine's `ShapeTools` "Duplicate definition" check).
fn build_rules(shapes: &[ShapesLine]) -> EngineResult<HashMap<(&str, &str), &ShapesLine>> {
    let mut rules = HashMap::with_capacity(shapes.len());
    for l in shapes {
        let key = (l.process.as_str(), l.channel.as_str());
        if rules.insert(key, l).is_some() {
            return refuse(format!(
                "duplicate shapes definition for process '{}' in channel '{}'",
                l.process, l.channel
            ));
        }
    }
    Ok(rules)
}

/// (content, error) of every cell of the card, in the order of `card.cells`, from the shapes files; `(0, 0)` for
/// cells whose shapes line says `FAKE`. Each file is reported through `log` when first opened.
pub fn read_cells(card: &Datacard, mass: &str, log: &dyn Fn(&str)) -> Result<McErrors, String> {
    read_cells_typed(card, mass, log).map_err(String::from)
}

/// Typed variant of [`read_cells`] returning [`EngineError::Io`], [`EngineError::ShapeError`], or
/// [`EngineError::Unsupported`] directly (`ARCH-04`).
pub fn read_cells_typed(card: &Datacard, mass: &str, log: &dyn Fn(&str)) -> EngineResult<McErrors> {
    let mut reader = Reader::new(card, mass, log)?;
    let mut out = vec![(0.0, 0.0); card.cells.len()];
    let mut missing = Vec::new();
    for (entry, (b, p)) in out.iter_mut().zip(&card.cells) {
        let Some(line) = reader.rule(p, b) else {
            return refuse(format!("no shapes line covers process {p} in bin {b}"));
        };
        if line.file == "FAKE" {
            continue;
        }
        let path = reader.base.join(name(&line.file, p, b, mass));
        let key = name(&line.histogram, p, b, mass);
        let Some(hist) = reader.open(&path)?.histogram(&path, &key)? else {
            missing.push(key);
            continue;
        };
        let (&[value], &[error]) = (&hist.values[..], &hist.errors[..]) else {
            return Err(EngineError::shape(
                Some(format!("{}:{key}", path.display())),
                format!(
                    "has {} bins; only one-bin channels are supported in read_cells (use shapes::expand for multi-bin/2D channels)",
                    hist.values.len()
                ),
            ));
        };
        *entry = (value, error);
    }
    if !missing.is_empty() {
        return refuse(format!(
            "{} histograms not found, e.g. {:?}",
            missing.len(),
            &missing[..missing.len().min(3)]
        ));
    }
    Ok(out)
}

fn map_hep_root_error(path: &Path, subkey: Option<&str>, err: hep_root::Error) -> EngineError {
    match err {
        hep_root::Error::Io(io_err) if io_err.kind() != std::io::ErrorKind::UnexpectedEof => {
            EngineError::io_with_path(path.display().to_string(), io_err)
        }
        other => {
            let loc = match subkey {
                Some(k) if !k.is_empty() => format!("{}:{k}", path.display()),
                _ => path.display().to_string(),
            };
            EngineError::shape(Some(loc), other.to_string())
        }
    }
}

// ---- shape channels: multi-bin (1D & 2D) histograms and shape systematics ----

/// What a card with templates adds to the plain model.
#[derive(Debug, Clone, Default)]
pub struct Expanded {
    /// One per (channel, process) with a template that needs evaluating.
    pub templates: Vec<Template>,
    /// Name of the card's channel for each internal bin.
    pub channel_of: Vec<String>,
    /// Physical bin edges for each original channel (in `card.bins` order).
    pub bin_edges: Vec<(String, BinEdges)>,
    /// Unique, sorted, canonicalized paths of all ROOT shape files opened during expansion (`CLI-15`).
    pub shape_files: Vec<PathBuf>,
}

impl Expanded {
    /// Physical bin edges recorded for original channel `channel`, if present.
    pub fn edges_of(&self, channel: &str) -> Option<&BinEdges> {
        let mut channels = self.bin_edges.iter();
        channels.find(|(c, _)| c == channel).map(|(_, e)| e)
    }

    /// Unique, sorted, canonicalized paths of all ROOT shape files opened during expansion (`CLI-15`).
    pub fn shape_files(&self) -> &[PathBuf] {
        &self.shape_files
    }
}

/// Opens each shapes file once and fetches 1D or 2D histograms.
struct Reader<'c> {
    rules: HashMap<(&'c str, &'c str), &'c ShapesLine>,
    mass: &'c str,
    /// The card's directory: the files are given relative to it.
    base: &'c Path,
    files: HashMap<PathBuf, Opened>,
    log: &'c dyn Fn(&str),
}

impl<'c> Reader<'c> {
    fn new(card: &'c Datacard, mass: &'c str, log: &'c dyn Fn(&str)) -> EngineResult<Self> {
        Ok(Reader {
            rules: build_rules(&card.shapes)?,
            mass,
            base: Path::new(&card.path).parent().unwrap_or(Path::new("")),
            files: HashMap::new(),
            log,
        })
    }

    fn rule(&self, process: &str, channel: &str) -> Option<&'c ShapesLine> {
        by_precedence(process, channel, |key| self.rules.get(&key).copied())
    }

    fn open(&mut self, path: &Path) -> EngineResult<&mut Opened> {
        match self.files.entry(path.to_path_buf()) {
            Entry::Occupied(e) => Ok(e.into_mut()),
            Entry::Vacant(e) => {
                (self.log)(&format!("  reading histograms from {}", path.display()));
                Ok(e.insert(Opened::open(path)?))
            }
        }
    }

    /// The rule's histogram with `$SYSTEMATIC` filled: `Ok(None)` when absent (or FAKE).
    fn get(
        &mut self,
        process: &str,
        channel: &str,
        syst: Option<&str>,
    ) -> EngineResult<Option<ReadHist>> {
        let Some(line) = self.rule(process, channel).filter(|l| l.file != "FAKE") else {
            return Ok(None);
        };
        let fill = |template: &str| name(template, process, channel, self.mass);
        let (file, key) = match (syst, &line.systematic) {
            (None, _) => (fill(&line.file), fill(&line.histogram)),
            (Some(syst), Some(template)) => (
                fill(&line.file).replace("$SYSTEMATIC", syst),
                fill(&template.replace("$SYSTEMATIC", syst)),
            ),
            (Some(_), None) => return Ok(None),
        };
        let path = self.base.join(file);
        let opened = self.open(&path)?;
        if key.contains(':') {
            return Err(EngineError::unsupported(
                "RooWorkspace shapes",
                format!("{key}: shapes from a RooWorkspace are not supported yet"),
            ));
        }
        opened.histogram(&path, &key)
    }

    /// Sorted, deduplicated, canonicalized paths of all ROOT files opened.
    fn opened_files(&self) -> Vec<PathBuf> {
        let paths = self.files.keys();
        let paths = paths.map(|p| std::fs::canonicalize(p).unwrap_or_else(|_| p.clone()));
        let mut paths: Vec<PathBuf> = paths.collect();
        paths.sort();
        paths.dedup();
        paths
    }
}

/// Read the physical bin edges for every original channel of `card` (`card.bins` order).
///
/// For counting or `FAKE` channels without ROOT histograms, falls back to unit edges `[0.0, 1.0]`.
/// A non-`FAKE` shapes rule pointing to a missing or corrupt ROOT file returns `Err` (`CARD-01`).
pub fn read_bin_edges(card: &Datacard, mass: &str) -> Result<Vec<(String, BinEdges)>, String> {
    read_bin_edges_typed(card, mass).map_err(String::from)
}

/// Typed variant of [`read_bin_edges`] returning [`EngineError::Io`], [`EngineError::ShapeError`],
/// or [`EngineError::Unsupported`] directly (`ARCH-04`).
pub fn read_bin_edges_typed(card: &Datacard, mass: &str) -> EngineResult<Vec<(String, BinEdges)>> {
    let mut reader = Reader::new(card, mass, &crate::quiet)?;
    let mut out = Vec::with_capacity(card.bins.len());
    for ch in &card.bins {
        let processes = card.cells.iter().filter(|(b, _)| b == ch).map(|(_, p)| p);
        let mut edges = None;
        for process in std::iter::once("data_obs").chain(processes.map(String::as_str)) {
            if let Some(hist) = reader.get(process, ch, None)? {
                edges = Some(hist.edges);
                break;
            }
        }
        out.push((ch.clone(), edges.unwrap_or_else(|| BinEdges::counting(1))));
    }
    Ok(out)
}

fn six_decimals(x: f64) -> f64 {
    (x * 1e6).round() / 1e6 // Combine writes these with %f
}

/// Output of [`expand`]: expanded plain datacard, per-cell MC errors, and template/edge/file metadata.
pub type ExpandedCard = (Datacard, McErrors, Expanded);

/// Expand shapes like [`expand`] and also return the sorted, deduplicated list of all ROOT shape
/// files opened during expansion (`CLI-15`).
pub fn expand_with_files(
    card: &Datacard,
    mass: &str,
    log: &dyn Fn(&str),
) -> Result<(Option<ExpandedCard>, Vec<PathBuf>), String> {
    expand_with_files_typed(card, mass, log).map_err(String::from)
}

/// Typed variant of [`expand_with_files`] producing [`EngineError::Io`], [`EngineError::ShapeError`],
/// or [`EngineError::Unsupported`] directly without substring classification (`ARCH-04`, `CLI-16`).
pub fn expand_with_files_typed(
    card: &Datacard,
    mass: &str,
    log: &dyn Fn(&str),
) -> EngineResult<(Option<ExpandedCard>, Vec<PathBuf>)> {
    let res = expand_typed(card, mass, log)?;
    let files = res
        .as_ref()
        .map(|(_, _, extra)| extra.shape_files.clone())
        .unwrap_or_default();
    Ok((res, files))
}

/// A card whose channels hold 1D (`TH1*`) or 2D (`TH2*`) histograms into a plain card of one-bin channels plus
/// templates: each (channel, process) bin becomes a cell, and every original channel's physical bin edges are
/// preserved in [`Expanded::bin_edges`] and opened ROOT paths in [`Expanded::shape_files`].
/// Returns `None` when the card has no non-`FAKE` shapes files and needs no expansion, so the plain path applies.
pub fn expand(
    card: &Datacard,
    mass: &str,
    log: &dyn Fn(&str),
) -> Result<Option<ExpandedCard>, String> {
    expand_typed(card, mass, log).map_err(String::from)
}

/// Typed variant of [`expand`] returning [`EngineError::Io`], [`EngineError::ShapeError`], or
/// [`EngineError::Unsupported`] directly (`ARCH-04`).
pub fn expand_typed(
    card: &Datacard,
    mass: &str,
    log: &dyn Fn(&str),
) -> EngineResult<Option<ExpandedCard>> {
    if card.shapes.is_empty() {
        if !card.shape_systs.is_empty() {
            return refuse("the card has shape systematics but no shapes line".into());
        }
        return Ok(None);
    }
    let mut reader = Reader::new(card, mass, log)?;
    // `CARD-01`: always fail closed if a non-FAKE shapes rule points to a missing ROOT file
    // (or unresolved `$KEYWORD` path); only `FAKE` rules return `Ok(None)`.
    let mut nominal = Vec::with_capacity(card.cells.len());
    for (b, p) in &card.cells {
        nominal.push(reader.get(p, b, None)?);
    }
    let mut channels = read_channels(card, &nominal)?;
    // `CARD-04`: read `data_obs` BEFORE any early return so 1-bin shape channels also fail on
    // missing files, bin mismatches, and `observation` vs `data_obs` normalization discrepancies.
    for channel in &mut channels {
        channel.data = reader.get("data_obs", channel.name, None)?;
    }
    let needed = !card.shape_systs.is_empty()
        || !card.auto_mc_stats.is_empty()
        || card.rates.iter().any(|&r| is_hist_sentinel(r))
        || card.observation.iter().any(|&o| is_hist_sentinel(o));
    // Pure counting / `FAKE`-only cards that opened no ROOT files and need no expansion take the plain path.
    if !needed && channels.iter().all(|c| c.width == 1) && reader.files.is_empty() {
        return Ok(None);
    }

    let mut out = Datacard {
        bins: Vec::new(),
        observation: Vec::new(),
        cells: Vec::new(),
        rates: Vec::new(),
        ..card.clone()
    };
    let mut extra = Expanded::default();
    for (channel, &observed) in channels.iter_mut().zip(&card.observation) {
        channel.check_data(observed)?;
        for k in 0..channel.width {
            out.bins.push(channel.bin_name(k));
            extra.channel_of.push(channel.name.to_string());
            let data = channel.data.as_ref();
            out.observation.push(data.map_or(observed, |d| d.values[k]));
        }
        let edges = channel.edges.clone();
        let edges = edges.unwrap_or_else(|| BinEdges::counting(channel.width));
        extra.bin_edges.push((channel.name.to_string(), edges));
    }
    let channel_index: HashMap<&str, usize> = channels
        .iter()
        .enumerate()
        .map(|(j, channel)| (channel.name, j))
        .collect();

    // `CARD-18`: what a large card would otherwise be searched for again in every cell
    let shape_systs = by_cell(card, &card.shape_systs, |syst| &syst.scales);
    let gammas = by_cell(card, &card.gammas, |g| &g.alphas);
    let mut lognormal_index: HashMap<&str, usize> = card
        .lognormals
        .iter()
        .enumerate()
        .map(|(k, l)| (l.name.as_str(), k))
        .collect();

    let mut mc: McErrors = Vec::new();
    let mut parts: Vec<Part> = Vec::with_capacity(card.cells.len());
    for (i, hist) in nominal.into_iter().enumerate() {
        let (ch, p) = &card.cells[i];
        let channel = &channels[channel_index[ch.as_str()]];
        let is_fake = reader.rule(p, ch).is_some_and(|line| line.file == "FAKE");
        let cell = Nominal::new(card, i, channel, hist, is_fake)?;
        cell.check_gammas(card, i, &gammas[i])?;
        // with autoMCStats the template carries the rate, but a rate of 0 leaves the process out (ShapeTools.py), whatever
        // its histogram holds
        let coefficient = if channel.has_mc_stats && card.rates[i] != 0.0 {
            cell.integral
        } else {
            cell.rate
        };
        let first = out.cells.len();
        for k in 0..channel.width {
            out.cells.push((channel.bin_name(k), p.clone()));
            out.rates
                .push(if !cell.has_histogram && channel.width == 1 {
                    coefficient
                } else {
                    coefficient * cell.values[k] * cell.to_unit
                });
            mc.push((cell.values[k], cell.errors[k]));
        }
        let cells = first..out.cells.len();
        let mut template = cell.template(cells.clone().collect(), channel.has_mc_stats);
        for &(syst, scale) in &shape_systs[i] {
            let key = (syst.name.clone(), ch.clone(), p.clone());
            let in_file = card.shape_rename_map.get(&key).unwrap_or(&syst.name);
            let mut up = reader.get(p, ch, Some(&format!("{in_file}Up")))?;
            let mut down = reader.get(p, ch, Some(&format!("{in_file}Down")))?;
            if card.flipped_shapes.contains(&key) {
                std::mem::swap(&mut up, &mut down);
            }
            let effect = match (up, down) {
                (Some(up), Some(down)) => {
                    add_morph(&mut template, syst, scale, channel, p, up, down)?
                }
                // no histograms: an lnN of that size (or asymmetric fallback recorded in shape_opt_asym), on every bin
                _ if syst.kind.contains('?') => {
                    let kappas = card.shape_opt_asym.get(&(syst.name.clone(), i));
                    Some(kappas.copied().unwrap_or((1.0 / scale, scale)))
                }
                _ => {
                    return refuse(format!(
                        "{}: no Up/Down histograms for {p} in {ch}",
                        syst.name
                    ))
                }
            };
            let at = *lognormal_index.entry(&syst.name).or_insert_with(|| {
                out.lognormals.push(LogNormal {
                    name: syst.name.clone(),
                    effects: Vec::new(),
                    flat: syst.kind == "shapeU",
                });
                out.lognormals.len() - 1
            });
            let effect = effect.map(|(kappa_down, kappa_up)| Effect {
                cell: i,
                kappa_down,
                kappa_up,
            });
            out.lognormals[at].effects.extend(effect);
        }
        // the interpolation range: the smallest scale among this (channel, process)'s morphs, and 1
        let region = template.morphs.iter().map(|m| m.scale).fold(1.0, f64::min);
        for m in &mut template.morphs {
            m.region = region;
        }
        let is_plain = template.morphs.is_empty() && !channel.has_mc_stats;
        if is_plain && cell.has_histogram {
            cell.clip_negative_bins(coefficient, &mut out.rates[cells.clone()]);
        }
        parts.push(Part {
            cells,
            coefficient,
            has_mc_stats: channel.has_mc_stats,
            template: (!is_plain && cell.integral > 0.0).then_some(template),
        });
    }

    // the effects and factors of each old cell apply to all its new cells
    for l in &mut out.lognormals {
        let spread = |e: &Effect| {
            let effect = e.clone();
            let cells = parts[e.cell].cells.clone();
            cells.map(move |cell| Effect { cell, ..effect })
        };
        l.effects = l.effects.iter().flat_map(spread).collect();
    }
    for g in &mut out.gammas {
        let alphas = g.alphas.iter();
        g.alphas = alphas
            .flat_map(|&(old, alpha)| parts[old].alphas(g, alpha, &out.rates))
            .collect();
    }
    // a template's cells carry coefficient only: the unit shape is the template's
    for part in parts {
        if let Some(template) = part.template {
            out.rates[part.cells].fill(part.coefficient);
            extra.templates.push(template);
        }
    }
    extra.shape_files = reader.opened_files();
    Ok(Some((out, mc, extra)))
}

/// For each cell of the card, the lines that have an entry for it, with that entry.
fn by_cell<'c, L>(
    card: &Datacard,
    lines: &'c [L],
    entries: impl Fn(&'c L) -> &'c [(usize, f64)],
) -> Vec<Vec<(&'c L, f64)>> {
    let mut cells = vec![Vec::new(); card.cells.len()];
    for line in lines {
        for &(cell, entry) in entries(line) {
            cells[cell].push((line, entry));
        }
    }
    cells
}

/// A channel of the card, with what its histograms say of its bins.
struct Channel<'c> {
    name: &'c str,
    /// How many bins it has.
    width: usize,
    /// `None` for a channel without histograms.
    edges: Option<BinEdges>,
    data: Option<ReadHist>,
    has_mc_stats: bool,
}

/// The channels as the nominal histograms of their cells give them, without their data.
fn read_channels<'c>(
    card: &'c Datacard,
    nominal: &[Option<ReadHist>],
) -> EngineResult<Vec<Channel<'c>>> {
    let new = |name: &'c String| {
        let mut mc_stats = card.auto_mc_stats.iter();
        Channel {
            name,
            width: 1,
            edges: None,
            data: None,
            has_mc_stats: mc_stats.any(|a| crate::datacard::matches(&a.channel, name)),
        }
    };
    let mut channels: Vec<Channel> = card.bins.iter().map(new).collect();
    let bins = card.bins.iter().enumerate();
    let index: HashMap<&str, usize> = bins.map(|(j, b)| (b.as_str(), j)).collect();
    for (hist, (ch, p)) in nominal.iter().zip(&card.cells) {
        let Some(&j) = index.get(ch.as_str()) else {
            return refuse(format!(
                "cell ({ch}, {p}) references unknown channel '{ch}'"
            ));
        };
        let Some(hist) = hist else {
            continue;
        };
        let channel = &mut channels[j];
        let edges = channel.edges.get_or_insert_with(|| hist.edges.clone());
        if edges.dims() != hist.edges.dims() {
            return refuse(format!(
                "{p} in {ch} has binning {:?}, the channel {:?}",
                hist.edges.dims(),
                edges.dims()
            ));
        }
        channel.width = channel.width.max(hist.values.len());
    }
    Ok(channels)
}

impl Channel<'_> {
    /// The name of the `k`-th bin as a channel of its own.
    fn bin_name(&self, k: usize) -> String {
        if self.width == 1 {
            self.name.to_string()
        } else {
            format!("{}__b{}", self.name, k + 1)
        }
    }

    /// Check `data_obs` against the templates and the card's observation, and take its bin edges if no template has any.
    fn check_data(&mut self, observed: f64) -> EngineResult<()> {
        let (ch, width) = (self.name, self.width);
        let is_from_data = is_hist_sentinel(observed);
        let Some(data) = &self.data else {
            if width > 1 {
                return refuse(format!("channel {ch}: no data_obs histogram"));
            }
            if is_from_data {
                return refuse(format!(
                    "channel {ch}: observation is -1 but no data_obs histogram was found"
                ));
            }
            return Ok(());
        };
        if data.values.len() != width {
            return refuse(format!(
                "channel {ch}: data_obs has {} bins, its templates {width}",
                data.values.len()
            ));
        }
        let edges = self.edges.get_or_insert_with(|| data.edges.clone());
        if data.edges.dims() != edges.dims() {
            return refuse(format!(
                "channel {ch}: data_obs has binning {:?}, its templates {:?}",
                data.edges.dims(),
                edges.dims()
            ));
        }
        let total: f64 = data.values.iter().sum();
        if !total.is_finite() {
            return refuse(format!(
                "channel {ch}: data_obs histogram has non-finite integral {total}"
            ));
        }
        // `CARD-04`: cross-check `data_obs` integral against the card's observation using
        // Combine's exact tolerance (`ShapeTools.py:539-544`).
        let differs = if observed == 0.0 {
            total.abs() > 0.01
        } else {
            observed < 0.0 || (total / observed - 1.0).abs() > 0.005
        };
        if differs && !is_from_data {
            let hint = if observed < 0.0 {
                " (use -1 to take observation from data_obs)"
            } else {
                ""
            };
            return refuse(format!(
                "Mismatch in normalizations for observed data in bin {ch}: text {observed}, shape {total}{hint}"
            ));
        }
        Ok(())
    }
}

/// The nominal template of one (channel, process) of the card.
struct Nominal {
    values: Vec<f64>,
    errors: Vec<f64>,
    integral: f64,
    /// The factor to a unit integral, 0 for an empty template.
    to_unit: f64,
    /// The card's rate, or the integral where the card says -1.
    rate: f64,
    has_histogram: bool,
}

impl Nominal {
    /// Cell `i` of the card, checked against the card's rate.
    fn new(
        card: &Datacard,
        i: usize,
        channel: &Channel,
        hist: Option<ReadHist>,
        is_fake: bool,
    ) -> EngineResult<Self> {
        let (ch, p) = &card.cells[i];
        let (card_rate, width) = (card.rates[i], channel.width);
        let has_histogram = hist.is_some();
        let (values, errors) = match hist {
            Some(hist) => (hist.values, hist.errors),
            None if card_rate == 0.0 => (vec![0.0; width], vec![0.0; width]),
            None if width == 1 && is_fake => (vec![card_rate], vec![0.0]),
            None => return refuse(format!("no histogram for process {p} in channel {ch}")),
        };
        if values.len() != width {
            return refuse(format!(
                "{p} in {ch} has {} bins, the channel {width}",
                values.len()
            ));
        }
        let integral: f64 = values.iter().sum();
        if !integral.is_finite() {
            return refuse(format!(
                "{p} in {ch}: nominal template has non-finite integral {integral}"
            ));
        }
        if channel.has_mc_stats && !errors.iter().all(|e| e.is_finite()) {
            return refuse(format!(
                "{p} in {ch}: autoMCStats needs the errors of the nominal template, and one is not a finite number"
            ));
        }
        // `CARD-12`: only `-1` means "take rate from histogram integral" (`ShapeTools.py:546`).
        let is_from_histogram = is_hist_sentinel(card_rate);
        let rate = if is_from_histogram {
            integral
        } else {
            card_rate
        };
        if has_histogram {
            // `REV-PHYS-01`: refuse negative-integral nominal templates and non-positive templates on
            // non-zero-rate processes loudly instead of silently zeroing `to_unit` and dropping them.
            // Intentional zero-rate processes with an all-zero (or absent) histogram remain allowed.
            let is_empty = values.iter().all(|&v| v == 0.0);
            if integral < 0.0 || (integral == 0.0 && (card_rate != 0.0 || !is_empty)) {
                return refuse(format!(
                    "{p} in {ch}: nominal template has non-positive integral {integral} (card rate {card_rate})"
                ));
            }
            // `CARD-04` & `CARD-12`: cross-check explicit non-zero card rate against histogram integral
            // for both 1-bin and multi-bin shape channels (also catching negative non-`-1` rates).
            let differs = card_rate < 0.0 || (integral - rate).abs() > 0.01 * rate.max(1.0);
            if !is_from_histogram && card_rate != 0.0 && differs {
                return refuse(format!(
                    "{p} in {ch}: rate {rate} but the histogram's integral is {integral}"
                ));
            }
        }
        Ok(Nominal {
            to_unit: if integral > 0.0 { 1.0 / integral } else { 0.0 },
            values,
            errors,
            integral,
            rate,
            has_histogram,
        })
    }

    /// `REV-PHYS-03`: cross-check `gmN` against the resolved shape integral (matching Combine
    /// `ShapeTools.py:564-569` & `ModelTools.py:957-962`).
    fn check_gammas(
        &self,
        card: &Datacard,
        i: usize,
        gammas: &[(&Gamma, f64)],
    ) -> EngineResult<()> {
        let ((ch, p), card_rate) = (&card.cells[i], card.rates[i]);
        let (rate, integral) = (self.rate, self.integral);
        for &(g, alpha) in gammas {
            if g.n == 0.0 && card_rate == 0.0 && self.has_histogram && integral > 0.0 {
                return refuse(format!(
                    "Mismatch in normalizations for bin {ch}, process {p}: gmN '{}' has N = 0 (rate 0) but shape integral is {integral}",
                    g.name
                ));
            }
            let expected = alpha * g.n;
            let tolerance = (0.05 * rate.max(1.0)).max(alpha);
            if is_hist_sentinel(card_rate) && (expected - rate).abs() > tolerance {
                return refuse(format!(
                    "{}: {p} in {ch}: alpha x N = {expected} but the resolved shape rate is {rate}",
                    g.name
                ));
            }
        }
        Ok(())
    }

    fn template(&self, cells: Vec<usize>, has_mc_stats: bool) -> Template {
        let unit = |values: &[f64]| values.iter().map(|v| v * self.to_unit).collect();
        let (mode, h0) = if has_mc_stats {
            (TemplateMode::Events, self.values.clone())
        } else {
            (TemplateMode::Density, unit(&self.values))
        };
        Template {
            cells,
            h0,
            morphs: Vec::new(),
            mode,
            log: false,
            integral: self.integral,
            err: unit(&self.errors),
        }
    }

    /// `CARD-02`: without `autoMCStats` (`TemplateMode::Density`, matching Combine's
    /// `FastVerticalInterpHistPdf2` and `hep-combine`'s own morphed `Density` path in
    /// `model.rs`), clip negative nominal bins to the `1e-9` density floor and renormalize
    /// back to the signed TH1 integral (`coefficient`). Using `1e-9` (instead of `0.0`) matches
    /// `FastVerticalInterpHistPdf2` bit-for-bit on prefit yields and keeps `r = 0` b-only
    /// NLL finite when data is present in a clipped bin.
    /// With `autoMCStats` (`TemplateMode::Events` / `CMSHistFunc`), the template stays
    /// in `templates` and clips without renormalizing.
    fn clip_negative_bins(&self, coefficient: f64, rates: &mut [f64]) {
        if self.integral <= 0.0 || self.values.iter().all(|&v| v >= 0.0) {
            return;
        }
        let floor = 1e-9 * self.integral;
        let clipped: Vec<f64> = self.values.iter().map(|&v| v.max(floor)).collect();
        let renorm = coefficient / clipped.iter().sum::<f64>();
        for (rate, v) in rates.iter_mut().zip(clipped) {
            *rate = v * renorm;
        }
    }
}

/// Add a shape systematic with its histograms to a template. Gives the lnN kappas (down, up) of its effect on the
/// integral, if it has one.
fn add_morph(
    template: &mut Template,
    syst: &ShapeSyst,
    scale: f64,
    channel: &Channel,
    p: &str,
    up: ReadHist,
    down: ReadHist,
) -> EngineResult<Option<(f64, f64)>> {
    let (name, ch) = (&syst.name, channel.name);
    let (width, integral) = (channel.width, template.integral);
    if up.values.len() != width || down.values.len() != width {
        return refuse(format!(
            "{name}: Up/Down templates for {p} in {ch} have {}/{} bins, expected {width}",
            up.values.len(),
            down.values.len()
        ));
    }
    if let Some(edges) = &channel.edges {
        let (up, down) = (up.edges.dims(), down.edges.dims());
        if up != edges.dims() || down != edges.dims() {
            return refuse(format!(
                "{name}: Up/Down templates for {p} in {ch} have binning {up:?}/{down:?}, expected {:?}",
                edges.dims()
            ));
        }
    }
    let total_up: f64 = up.values.iter().sum();
    let total_down: f64 = down.values.iter().sum();
    if !total_up.is_finite() || !total_down.is_finite() {
        return refuse(format!(
            "{name}: Up/Down templates for {p} in {ch} have non-finite integrals {total_up}/{total_down}"
        ));
    }
    let mut kappas = None;
    if integral > 0.0 {
        if total_up <= 0.0 || total_down <= 0.0 {
            return refuse(format!("{name}: non-positive integral for {p} in {ch}"));
        }
        let (kappa_up, kappa_down) = (total_up / integral, total_down / integral);
        if (kappa_up - 1.0).abs() >= 1e-3 || (kappa_down - 1.0).abs() >= 1e-3 {
            kappas = Some((
                six_decimals(kappa_down.powf(scale)),
                six_decimals(kappa_up.powf(scale)),
            ));
        }
    }
    let log = syst.kind.starts_with("shapeN");
    if !template.morphs.is_empty() && template.log != log {
        return refuse(format!(
            "{p} in {ch}: {name} asks for another morphing algorithm than the others of this process; Combine allows one"
        ));
    }
    template.log = log;
    // the integral of the nominal template, which the two are brought to
    let target = match template.mode {
        TemplateMode::Density => 1.0,
        _ => integral,
    };
    // the distance of each bin from the nominal one: of the logarithms for `shapeN`
    let distances = |values: &[f64], total: f64| -> Vec<f64> {
        let factor = if total > 0.0 { target / total } else { 1.0 };
        let bins = values.iter().map(|v| v * factor).zip(&template.h0);
        bins.map(|(v, &nominal)| match log {
            false => v - nominal,
            true if v > 0.0 && nominal > 0.0 => (v / nominal).ln(),
            true => 0.0,
        })
        .collect()
    };
    let up = distances(&up.values, total_up);
    let down = distances(&down.values, total_down);
    template.morphs.push(Morph {
        name: name.clone(),
        param: usize::MAX,
        scale,
        region: scale.min(1.0),
        diff: up.iter().zip(&down).map(|(up, down)| up - down).collect(),
        sum: up.iter().zip(&down).map(|(up, down)| up + down).collect(),
    });
    Ok(kappas)
}

/// What a cell of the card has become.
struct Part {
    /// The new cells.
    cells: std::ops::Range<usize>,
    /// The factor multiplying the template's unit shape.
    coefficient: f64,
    has_mc_stats: bool,
    /// `None` where the rates of the new cells say it all.
    template: Option<Template>,
}

impl Part {
    /// The alphas of the new cells for that of the card's cell. With autoMCStats, where the templates carry the rate,
    /// the card's value is replaced by 1/N of the integral.
    fn alphas(&self, g: &Gamma, alpha: f64, rates: &[f64]) -> Vec<(usize, f64)> {
        let cells = self.cells.clone();
        let (total, replaced) = (self.coefficient, self.has_mc_stats && g.n > 0.0);
        if let Some(template) = &self.template {
            let alpha = if replaced {
                template.integral / g.n
            } else {
                alpha
            };
            return cells.map(|k| (k, alpha)).collect();
        }
        let alpha = if replaced { total / g.n } else { alpha };
        let width = cells.len().max(1) as f64;
        let share = |k: usize| {
            if total > 0.0 {
                alpha * rates[k] / total
            } else {
                alpha / width
            }
        };
        cells.map(|k| (k, share(k))).collect()
    }
}
