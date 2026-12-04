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

use std::collections::HashMap;
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};

use hep_root::file::{latest_cycles, Key};
use hep_root::{AnyHistogram, LocalFile, RootFile};

use crate::datacard::{Datacard, ShapesLine};
use crate::model::McErrors;

/// Maximum byte allocation permitted for any single ROOT header/directory/key payload (`EXT-35`).
const MAX_ROOT_HEADER_ALLOC: u64 = 256 * 1024 * 1024;

fn read_exact_at(
    file: &mut std::fs::File,
    offset: u64,
    buf: &mut [u8],
    path: &Path,
) -> Result<(), ShapeReadError> {
    file.seek(SeekFrom::Start(offset))
        .and_then(|_| file.read_exact(buf))
        .map_err(|err| ShapeReadError::Other(format!("{}: truncated ROOT header at offset {offset}: {err}", path.display())))
}

/// Pre-open binary sanity check for ROOT `.root` files (`EXT-35`).
///
/// Validates the `TFile` header (`magic == "root"`, `fBEGIN`, `fEND`, `fSeekInfo`/`fNbytesInfo`,
/// `fSeekFree`/`fNbytesFree`, `fNbytesName`), the top-level key `fNbytes`, the top `TDirectory`
/// (`fNbytesKeys`, `fSeekKeys`), and the key-list `TKey` (`fNbytes`, `fObjlen`) against both the
/// actual file size on disk and [`MAX_ROOT_HEADER_ALLOC`] (`256 MiB`) BEFORE calling
/// `hep_root::RootFile::open`, preventing multi-gigabyte OOM allocations on corrupted/crafted files.
pub fn validate_root_header(path: &Path) -> Result<u64, String> {
    validate_root_header_inner(path).map_err(ShapeReadError::into_string)
}

fn validate_root_header_inner(path: &Path) -> Result<u64, ShapeReadError> {
    let mut file = std::fs::File::open(path).map_err(|err| {
        let msg = format!("{}: {err}", path.display());
        if err.kind() == std::io::ErrorKind::NotFound {
            ShapeReadError::NotFound(msg)
        } else {
            ShapeReadError::Other(msg)
        }
    })?;
    let file_len = file
        .metadata()
        .map_err(|err| ShapeReadError::Other(format!("{}: {err}", path.display())))?
        .len();
    if file_len < 64 {
        return Err(ShapeReadError::Other(format!(
            "{}: corrupted ROOT header: file too small ({file_len} bytes)",
            path.display()
        )));
    }
    let head_len = (file_len as usize).min(2048);
    let mut head = vec![0u8; head_len];
    read_exact_at(&mut file, 0, &mut head, path)?;
    if &head[0..4] != b"root" {
        return Err(ShapeReadError::Other(format!(
            "{}: invalid ROOT file magic (expected 'root')",
            path.display()
        )));
    }
    let version = u32::from_be_bytes([head[4], head[5], head[6], head[7]]);
    let begin = u32::from_be_bytes([head[8], head[9], head[10], head[11]]) as u64;
    let large = version >= 1_000_000;
    let (end, seek_free, nbytes_free, nbytes_name, seek_info, nbytes_info) = if large {
        if head_len < 57 {
            return Err(ShapeReadError::Other(format!(
                "{}: truncated 64-bit ROOT file header",
                path.display()
            )));
        }
        (
            u64::from_be_bytes(head[12..20].try_into().unwrap()),
            u64::from_be_bytes(head[20..28].try_into().unwrap()),
            u32::from_be_bytes(head[28..32].try_into().unwrap()) as u64,
            u32::from_be_bytes(head[36..40].try_into().unwrap()) as u64,
            u64::from_be_bytes(head[45..53].try_into().unwrap()),
            u32::from_be_bytes(head[53..57].try_into().unwrap()) as u64,
        )
    } else {
        (
            u32::from_be_bytes(head[12..16].try_into().unwrap()) as u64,
            u32::from_be_bytes(head[16..20].try_into().unwrap()) as u64,
            u32::from_be_bytes(head[20..24].try_into().unwrap()) as u64,
            u32::from_be_bytes(head[28..32].try_into().unwrap()) as u64,
            u32::from_be_bytes(head[37..41].try_into().unwrap()) as u64,
            u32::from_be_bytes(head[41..45].try_into().unwrap()) as u64,
        )
    };

    if begin < 32 || begin > file_len {
        return Err(ShapeReadError::Other(format!(
            "{}: corrupted ROOT header: fBEGIN ({begin}) out of file range ({file_len} bytes)",
            path.display()
        )));
    }
    if end > file_len {
        return Err(ShapeReadError::Other(format!(
            "{}: corrupted ROOT header: fEND ({end}) exceeds file size ({file_len} bytes)",
            path.display()
        )));
    }
    if nbytes_info > MAX_ROOT_HEADER_ALLOC
        || nbytes_info > file_len
        || (seek_info > 0 && seek_info.saturating_add(nbytes_info) > file_len)
    {
        return Err(ShapeReadError::Other(format!(
            "{}: corrupted ROOT header: fNbytesInfo ({nbytes_info}) at fSeekInfo ({seek_info}) exceeds file size ({file_len} bytes) or 256 MiB limit",
            path.display()
        )));
    }
    if nbytes_free > MAX_ROOT_HEADER_ALLOC
        || nbytes_free > file_len
        || (seek_free > 0 && seek_free.saturating_add(nbytes_free) > file_len)
    {
        return Err(ShapeReadError::Other(format!(
            "{}: corrupted ROOT header: fNbytesFree ({nbytes_free}) at fSeekFree ({seek_free}) exceeds file size ({file_len} bytes) or 256 MiB limit",
            path.display()
        )));
    }
    if nbytes_name > MAX_ROOT_HEADER_ALLOC || begin.saturating_add(nbytes_name) > file_len {
        return Err(ShapeReadError::Other(format!(
            "{}: corrupted ROOT header: fNbytesName ({nbytes_name}) at fBEGIN ({begin}) exceeds file size ({file_len} bytes)",
            path.display()
        )));
    }

    // Validate top key header at fBEGIN
    if begin.saturating_add(4) <= file_len {
        let mut top_nbytes_raw = [0u8; 4];
        read_exact_at(&mut file, begin, &mut top_nbytes_raw, path)?;
        let top_nbytes = i32::from_be_bytes(top_nbytes_raw);
        if top_nbytes <= 0
            || (top_nbytes as u64) > MAX_ROOT_HEADER_ALLOC
            || (top_nbytes as u64) > file_len
            || begin.saturating_add(top_nbytes as u64) > file_len
        {
            return Err(ShapeReadError::Other(format!(
                "{}: corrupted ROOT header: top key fNbytes ({top_nbytes}) exceeds file size ({file_len} bytes) or 256 MiB limit",
                path.display()
            )));
        }
    }

    // Validate top TDirectory record (`fNbytesKeys`, `fSeekKeys`)
    let dir_start = begin + nbytes_name;
    let avail_dir = file_len.saturating_sub(dir_start);
    if avail_dir < 30 {
        return Err(ShapeReadError::Other(format!(
            "{}: corrupted ROOT header: top directory at offset {dir_start} truncated ({avail_dir} bytes left)",
            path.display()
        )));
    }
    let dir_read_len = (avail_dir as usize).min(42);
    let mut dir_buf = vec![0u8; dir_read_len];
    read_exact_at(&mut file, dir_start, &mut dir_buf, path)?;
    let dir_version = u16::from_be_bytes([dir_buf[0], dir_buf[1]]);
    let nbytes_keys = u32::from_be_bytes([dir_buf[10], dir_buf[11], dir_buf[12], dir_buf[13]]) as u64;
    let seek_keys = if dir_version > 1000 {
        if dir_read_len < 42 {
            return Err(ShapeReadError::Other(format!(
                "{}: corrupted ROOT header: 64-bit top directory truncated",
                path.display()
            )));
        }
        u64::from_be_bytes(dir_buf[34..42].try_into().unwrap())
    } else {
        u32::from_be_bytes([dir_buf[26], dir_buf[27], dir_buf[28], dir_buf[29]]) as u64
    };

    if nbytes_keys > MAX_ROOT_HEADER_ALLOC
        || nbytes_keys > file_len
        || seek_keys.saturating_add(nbytes_keys) > file_len
    {
        return Err(ShapeReadError::Other(format!(
            "{}: corrupted ROOT header: fNbytesKeys ({nbytes_keys}) at fSeekKeys ({seek_keys}) exceeds file size ({file_len} bytes) or 256 MiB limit",
            path.display()
        )));
    }

    // Validate key-list TKey header at fSeekKeys (`fNbytes`, `fObjlen`)
    if seek_keys > 0 && nbytes_keys >= 18 {
        let mut kl_buf = [0u8; 18];
        read_exact_at(&mut file, seek_keys, &mut kl_buf, path)?;
        let kl_nbytes = i32::from_be_bytes([kl_buf[0], kl_buf[1], kl_buf[2], kl_buf[3]]);
        let kl_obj_len = u32::from_be_bytes([kl_buf[6], kl_buf[7], kl_buf[8], kl_buf[9]]) as u64;
        if kl_nbytes <= 0
            || (kl_nbytes as u64) > MAX_ROOT_HEADER_ALLOC
            || (kl_nbytes as u64) > file_len
            || seek_keys.saturating_add(kl_nbytes as u64) > file_len
            || kl_obj_len > MAX_ROOT_HEADER_ALLOC
        {
            return Err(ShapeReadError::Other(format!(
                "{}: corrupted ROOT header: key-list TKey fNbytes ({kl_nbytes}) / fObjlen ({kl_obj_len}) exceeds file size ({file_len} bytes) or 256 MiB limit",
                path.display()
            )));
        }
    }

    Ok(file_len)
}

fn validate_key_bounds(k: &Key, file_len: u64, path: &Path, key_label: &str) -> Result<(), ShapeReadError> {
    let nbytes = k.nbytes as u64;
    let obj_len = k.obj_len as u64;
    if nbytes > MAX_ROOT_HEADER_ALLOC
        || obj_len > MAX_ROOT_HEADER_ALLOC
        || nbytes > file_len
        || k.seek_key.saturating_add(nbytes) > file_len
    {
        return Err(ShapeReadError::Other(format!(
            "{}:{key_label}: corrupted ROOT key (fNbytes={nbytes}, fObjlen={obj_len}, fSeekKey={}, file_len={file_len})",
            path.display(),
            k.seek_key
        )));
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
        match self {
            BinEdges::OneD(x) => x.len().saturating_sub(1),
            BinEdges::TwoD { x, y } => x.len().saturating_sub(1) * y.len().saturating_sub(1),
        }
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
        let (nx, Some(ny)) = self.dims() else { return None };
        (ix < nx && iy < ny).then_some(ix * ny + iy)
    }

    /// Convert an edge array (`nbins + 1` values) to a `hep_root::write::Axis`, using `Axis::Fixed`
    /// when uniform edges reproduce every edge bit-for-bit and `Axis::Variable` otherwise.
    pub fn to_hep_axis(edges: &[f64]) -> hep_root::write::Axis {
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
fn extract_histogram(hist: AnyHistogram, path: &Path, key: &str) -> Result<ReadHist, String> {
    match hist {
        AnyHistogram::One(h) => {
            let values = h.values().to_vec();
            let errors = h.variances().iter().map(|v| v.sqrt()).collect();
            let edges = BinEdges::OneD(h.x_axis.bin_edges());
            Ok(ReadHist { values, errors, edges })
        }
        AnyHistogram::Two(h) => {
            let (nx, ny) = (h.x_axis.bins, h.y_axis.bins);
            let mut values = Vec::with_capacity(nx * ny);
            let mut errors = Vec::with_capacity(nx * ny);
            // Combine `FastTemplate::CopyValues(const TH2&)` / `FastHisto2D` order:
            // outer ix in 0..nx, inner iy in 0..ny, flat index = ix * ny + iy.
            for ix in 0..nx {
                for iy in 0..ny {
                    let cell = h
                        .cell(ix + 1, iy + 1)
                        .ok_or_else(|| format!("{}:{key}: out-of-range 2D bin ({}, {})", path.display(), ix + 1, iy + 1))?;
                    values.push(h.contents[cell]);
                    errors.push(h.variance(cell).sqrt());
                }
            }
            let edges = BinEdges::TwoD {
                x: h.x_axis.bin_edges(),
                y: h.y_axis.bin_edges(),
            };
            Ok(ReadHist { values, errors, edges })
        }
        AnyHistogram::Three(h) => Err(format!(
            "{}:{key}: 3D histograms ({}) are not supported yet",
            path.display(),
            h.class_name
        )),
    }
}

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
    file_len: u64,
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
        let path = base.join(name(&line.file, p, b, mass));
        let opened = match files.entry(path.clone()) {
            std::collections::hash_map::Entry::Occupied(e) => e.into_mut(),
            std::collections::hash_map::Entry::Vacant(e) => {
                log(&format!("  reading histograms from {}", path.display()));
                let file_len = validate_root_header(&path)?;
                let file = LocalFile::open(&path)
                    .and_then(RootFile::open)
                    .map_err(|err| format!("{}: {err}", path.display()))?;
                e.insert(Opened {
                    file,
                    file_len,
                    directories: HashMap::new(),
                })
            }
        };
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
        validate_key_bounds(k, opened.file_len, &path, &key).map_err(ShapeReadError::into_string)?;
        let h = opened
            .file
            .any_histogram(k)
            .map_err(|e| format!("{}:{key}: {e}", path.display()))?;
        let rh = extract_histogram(h, &path, &key)?;
        if rh.values.len() != 1 {
            return Err(format!(
                "{}:{key} has {} bins; only one-bin channels are supported in read_cells (use shapes::expand for multi-bin/2D channels)",
                path.display(),
                rh.values.len()
            ));
        }
        out[i] = (rh.values[0], rh.errors[0]);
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

// ---- shape channels: multi-bin (1D & 2D) histograms and shape systematics ----

/// What a card with templates adds to the plain model.
#[derive(Debug, Clone, Default)]
pub struct Expanded {
    /// One per (channel, process) with a template that needs evaluating.
    pub templates: Vec<crate::model::Template>,
    /// Name of the card's channel for each internal bin.
    pub channel_of: Vec<String>,
    /// Physical bin edges for each original channel (in `card.bins` order).
    pub bin_edges: Vec<(String, BinEdges)>,
}

impl Expanded {
    /// Physical bin edges recorded for original channel `channel`, if present.
    pub fn edges_of(&self, channel: &str) -> Option<&BinEdges> {
        self.bin_edges.iter().find(|(c, _)| c == channel).map(|(_, e)| e)
    }
}

/// Internal structured error for [`Reader::get`] so callers distinguish a missing shapes file
/// from corrupt ROOT payloads or unsupported shapes without matching error-message substrings.
#[derive(Debug, Clone)]
enum ShapeReadError {
    NotFound(String),
    Other(String),
}

impl ShapeReadError {
    fn into_string(self) -> String {
        match self {
            ShapeReadError::NotFound(msg) | ShapeReadError::Other(msg) => msg,
        }
    }
}

/// Opens each shapes file once and fetches 1D or 2D histograms.
struct Reader<'c> {
    rules: HashMap<(&'c str, &'c str), &'c ShapesLine>,
    mass: String,
    base: PathBuf,
    files: HashMap<PathBuf, Opened>,
    log: &'c dyn Fn(&str),
}

impl Reader<'_> {
    /// The rule's histogram with `$SYSTEMATIC` filled: `Ok(None)` when absent (or FAKE).
    fn get(&mut self, process: &str, channel: &str, syst: Option<&str>) -> Result<Option<ReadHist>, ShapeReadError> {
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
        let mut file_resolved = name(&line.file, process, channel, &self.mass);
        if let Some(s) = syst {
            file_resolved = file_resolved.replace("$SYSTEMATIC", s);
        }
        let path = self.base.join(&file_resolved);
        let opened = match self.files.entry(path.clone()) {
            std::collections::hash_map::Entry::Occupied(e) => e.into_mut(),
            std::collections::hash_map::Entry::Vacant(e) => {
                (self.log)(&format!("  reading histograms from {}", path.display()));
                let file_len = validate_root_header_inner(&path)?;
                let file = LocalFile::open(&path)
                    .and_then(RootFile::open)
                    .map_err(|err| {
                        let msg = format!("{}: {err}", path.display());
                        match &err {
                            hep_root::Error::Io(io_err)
                                if io_err.kind() == std::io::ErrorKind::NotFound =>
                            {
                                ShapeReadError::NotFound(msg)
                            }
                            _ => ShapeReadError::Other(msg),
                        }
                    })?;
                e.insert(Opened {
                    file,
                    file_len,
                    directories: HashMap::new(),
                })
            }
        };
        let key = name(&template, process, channel, &self.mass);
        if key.contains(':') {
            return Err(ShapeReadError::Other(format!(
                "{key}: shapes from a RooWorkspace are not supported yet"
            )));
        }
        let (dir, hist) = key.trim_matches('/').rsplit_once('/').unwrap_or(("", key.trim_matches('/')));
        if !opened.directories.contains_key(dir) {
            let keys = match opened.file.directory_keys_at(dir) {
                Ok(keys) => latest_cycles(&keys).into_iter().map(|k| (k.name.clone(), k.clone())).collect(),
                Err(hep_root::Error::KeyNotFound(_)) => HashMap::new(),
                Err(e) => return Err(ShapeReadError::Other(format!("{}:{dir}: {e}", path.display()))),
            };
            opened.directories.insert(dir.to_string(), keys);
        }
        let Some(k) = opened.directories[dir].get(hist) else { return Ok(None) };
        validate_key_bounds(k, opened.file_len, &path, &key)?;
        let h = opened
            .file
            .any_histogram(k)
            .map_err(|e| ShapeReadError::Other(format!("{}:{key}: {e}", path.display())))?;
        extract_histogram(h, &path, &key)
            .map(Some)
            .map_err(ShapeReadError::Other)
    }
}

/// Read the physical bin edges for every original channel of `card` (`card.bins` order).
///
/// For counting or `FAKE` channels without ROOT histograms, falls back to unit edges `[0.0, 1.0]`.
pub fn read_bin_edges(card: &Datacard, mass: &str) -> Result<Vec<(String, BinEdges)>, String> {
    if card.shapes.is_empty() {
        return Ok(card.bins.iter().map(|ch| (ch.clone(), BinEdges::counting(1))).collect());
    }
    let base = Path::new(&card.path).parent().unwrap_or(Path::new("")).to_path_buf();
    let mut rules = HashMap::new();
    for l in &card.shapes {
        rules.entry((l.process.as_str(), l.channel.as_str())).or_insert(l);
    }
    let quiet = crate::quiet;
    let mut reader = Reader { rules, mass: mass.into(), base, files: HashMap::new(), log: &quiet };
    let mut out = Vec::with_capacity(card.bins.len());
    for ch in &card.bins {
        let mut found: Option<BinEdges> = None;
        match reader.get("data_obs", ch, None) {
            Ok(Some(h)) => found = Some(h.edges),
            Ok(None) | Err(ShapeReadError::NotFound(_)) => {}
            Err(e) => return Err(e.into_string()),
        }
        if found.is_none() {
            for (b, p) in &card.cells {
                if b == ch {
                    match reader.get(p, ch, None) {
                        Ok(Some(h)) => {
                            found = Some(h.edges);
                            break;
                        }
                        Ok(None) => continue,
                        Err(ShapeReadError::NotFound(_)) => break,
                        Err(e) => return Err(e.into_string()),
                    }
                }
            }
        }
        out.push((ch.clone(), found.unwrap_or_else(|| BinEdges::counting(1))));
    }
    Ok(out)
}

fn six_decimals(x: f64) -> f64 {
    (x * 1e6).round() / 1e6 // Combine writes these with %f
}

/// A card whose channels hold 1D (`TH1*`) or 2D (`TH2*`) histograms into a plain card of one-bin channels plus
/// templates: each (channel, process) bin becomes a cell, and every original channel's physical bin edges are
/// preserved in [`Expanded::bin_edges`]. Returns `None` when the card needs none of it, so the plain path applies.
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
            Err(ShapeReadError::NotFound(e)) if !needed => {
                log(&format!("  {e}: treating the card as counting"));
                return Ok(None);
            }
            Err(e) => return Err(e.into_string()),
        }
    }
    let mut width_map: HashMap<&str, usize> = HashMap::new();
    let mut edge_map: HashMap<&str, BinEdges> = HashMap::new();
    for (h, c) in nominal.iter().zip(&card.cells) {
        if let Some(h) = h {
            let w = width_map.entry(c.0.as_str()).or_insert(1);
            *w = (*w).max(h.values.len());
            if let Some(existing) = edge_map.get(c.0.as_str()) {
                if existing.dims() != h.edges.dims() {
                    return Err(format!(
                        "{} in {} has binning {:?}, the channel {:?}",
                        c.1,
                        c.0,
                        h.edges.dims(),
                        existing.dims()
                    ));
                }
            } else {
                edge_map.insert(c.0.as_str(), h.edges.clone());
            }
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
        let data = reader
            .get("data_obs", ch, None)
            .map_err(ShapeReadError::into_string)?;
        if let Some(d) = &data {
            if (widths[j] > 1 || card.observation[j] < 0.0) && d.values.len() != widths[j] {
                return Err(format!("channel {ch}: data_obs has {} bins, its templates {}", d.values.len(), widths[j]));
            }
            if let Some(existing) = edge_map.get(ch.as_str()) {
                if (widths[j] > 1 || card.observation[j] < 0.0) && d.edges.dims() != existing.dims() {
                    return Err(format!(
                        "channel {ch}: data_obs has binning {:?}, its templates {:?}",
                        d.edges.dims(),
                        existing.dims()
                    ));
                }
            } else {
                edge_map.insert(ch.as_str(), d.edges.clone());
            }
        }
        for k in 0..widths[j] {
            bins.push(if widths[j] == 1 { ch.clone() } else { format!("{ch}__b{}", k + 1) });
            channel_of.push(ch.clone());
            let line = card.observation[j];
            observation.push(match &data {
                Some(d) if widths[j] > 1 || line < 0.0 => d.values[k],
                None if widths[j] > 1 => return Err(format!("channel {ch}: no data_obs histogram")),
                _ => line,
            });
        }
    }
    let bin_edges: Vec<(String, BinEdges)> = card
        .bins
        .iter()
        .enumerate()
        .map(|(j, ch)| {
            let edges = edge_map
                .get(ch.as_str())
                .cloned()
                .unwrap_or_else(|| BinEdges::counting(widths[j]));
            (ch.clone(), edges)
        })
        .collect();
    let mut cells = Vec::new();
    let mut rates = Vec::new();
    let mut mc: McErrors = Vec::new();
    let mut first_cell = Vec::with_capacity(card.cells.len());
    let mut coefficient = Vec::with_capacity(card.cells.len()); // the factor multiplying the template's unit shape
    let mut templates: Vec<Option<Template>> = Vec::with_capacity(card.cells.len());
    let mut lognormals = card.lognormals.clone();
    for (i, (ch, p)) in card.cells.iter().enumerate() {
        let bin_idx = card
            .bins
            .iter()
            .position(|b| b == ch)
            .ok_or_else(|| format!("cell ({ch}, {p}) references unknown channel '{ch}'"))?;
        let width = widths[bin_idx];
        first_cell.push(cells.len());
        let name_in = |k: usize| if width == 1 { ch.clone() } else { format!("{ch}__b{}", k + 1) };
        let (h0, e0) = match &nominal[i] {
            Some(h) => (h.values.clone(), h.errors.clone()),
            None if card.rates[i] == 0.0 => (vec![0.0; width], vec![0.0; width]),
            None if width == 1 && reader.rules.values().any(|l| l.file == "FAKE") && rule(card, p, ch).is_some_and(|l| l.file == "FAKE") => (vec![card.rates[i]], vec![0.0]),
            None => return Err(format!("no histogram for process {p} in channel {ch}")),
        };
        if h0.len() != width {
            return Err(format!("{p} in {ch} has {} bins, the channel {width}", h0.len()));
        }
        let integral: f64 = h0.iter().sum();
        if !integral.is_finite() {
            return Err(format!("{p} in {ch}: nominal template has non-finite integral {integral}"));
        }
        // `REV-PHYS-01`: refuse negative-integral nominal templates and non-positive templates on
        // non-zero-rate processes loudly instead of silently zeroing `scale_shape` and dropping them.
        // Intentional zero-rate processes (`card.rates[i] == 0.0`) with an all-zero (or absent)
        // histogram remain allowed.
        if nominal[i].is_some() {
            let has_nonzero_bin = h0.iter().any(|&v| v != 0.0);
            if integral < 0.0 || (integral == 0.0 && (card.rates[i] != 0.0 || has_nonzero_bin)) {
                return Err(format!(
                    "{p} in {ch}: nominal template has non-positive integral {integral} (card rate {})",
                    card.rates[i]
                ));
            }
        }
        let rate = if card.rates[i] < 0.0 { integral } else { card.rates[i] };
        if card.rates[i] > 0.0 && (integral - rate).abs() > 0.01 * rate.max(1.0) && nominal[i].is_some() {
            return Err(format!("{p} in {ch}: rate {rate} but the histogram's integral is {integral}"));
        }
        // `REV-PHYS-03`: cross-check `gmN` against the resolved shape integral (matching Combine
        // `ShapeTools.py:564-569` & `ModelTools.py:957-962`).
        for g in &card.gammas {
            if let Some(&(_, alpha)) = g.alphas.iter().find(|&&(c, _)| c == i) {
                if g.n == 0.0 && card.rates[i] == 0.0 && nominal[i].is_some() && integral > 0.0 {
                    return Err(format!(
                        "Mismatch in normalizations for bin {ch}, process {p}: gmN '{}' has N = 0 (rate 0) but shape integral is {integral}",
                        g.name
                    ));
                }
                if card.rates[i] < 0.0
                    && (alpha * g.n - rate).abs() > (0.05 * rate.max(1.0)).max(alpha)
                {
                    return Err(format!(
                        "{}: {p} in {ch}: alpha x N = {} but the resolved shape rate is {rate}",
                        g.name,
                        alpha * g.n
                    ));
                }
            }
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
            let hist_syst = card
                .shape_rename_map
                .get(&(syst.name.clone(), ch.clone(), p.clone()))
                .map(String::as_str)
                .unwrap_or(syst.name.as_str());
            let (mut up, mut down) = (
                reader
                    .get(p, ch, Some(&format!("{hist_syst}Up")))
                    .map_err(ShapeReadError::into_string)?,
                reader
                    .get(p, ch, Some(&format!("{hist_syst}Down")))
                    .map_err(ShapeReadError::into_string)?,
            );
            if card.flipped_shapes.contains(&(syst.name.clone(), ch.clone(), p.clone())) {
                std::mem::swap(&mut up, &mut down);
            }
            let at = lognormals.iter().position(|l| l.name == syst.name).unwrap_or_else(|| {
                lognormals.push(crate::datacard::LogNormal { name: syst.name.clone(), effects: Vec::new(), flat: syst.kind == "shapeU" });
                lognormals.len() - 1
            });
            let (Some(up), Some(down)) = (up, down) else {
                if syst.kind.contains('?') {
                    // no histograms: an lnN of that size (or asymmetric fallback recorded in shape_opt_asym), on every bin
                    let (kappa_down, kappa_up) = card
                        .shape_opt_asym
                        .get(&(syst.name.clone(), i))
                        .copied()
                        .unwrap_or((1.0 / scale, scale));
                    lognormals[at].effects.push(crate::datacard::Effect { cell: i, kappa_down, kappa_up });
                    continue;
                }
                return Err(format!("{}: no Up/Down histograms for {p} in {ch}", syst.name));
            };
            if up.values.len() != width || down.values.len() != width {
                return Err(format!(
                    "{}: Up/Down templates for {p} in {ch} have {}/{} bins, expected {width}",
                    syst.name,
                    up.values.len(),
                    down.values.len()
                ));
            }
            if let Some(expected_edges) = edge_map.get(ch.as_str()) {
                if up.edges.dims() != expected_edges.dims() || down.edges.dims() != expected_edges.dims() {
                    return Err(format!(
                        "{}: Up/Down templates for {p} in {ch} have binning {:?}/{:?}, expected {:?}",
                        syst.name,
                        up.edges.dims(),
                        down.edges.dims(),
                        expected_edges.dims()
                    ));
                }
            }
            let (iu, id): (f64, f64) = (up.values.iter().sum(), down.values.iter().sum());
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
            let log_morph = syst.kind.starts_with("shapeN");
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
            let (u, d) = (unit(&up.values, iu), unit(&down.values, id));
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
            let cell_span = span(c);
            let span_len = (cell_span.end - cell_span.start).max(1) as f64;
            let weights: Vec<(usize, f64)> = cell_span
                .map(|k| {
                    (
                        k,
                        if total > 0.0 {
                            alpha * rates[k] / total
                        } else {
                            alpha / span_len
                        },
                    )
                })
                .collect();
            weights
        }).collect(),
    }).collect();
    out.rates = rates;
    // a template's cells carry coefficient only: the unit shape is the template's
    let mut extra = Expanded { templates: Vec::new(), channel_of, bin_edges };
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
                let old = card
                    .gammas
                    .iter()
                    .find(|x| x.name == g.name)
                    .ok_or_else(|| format!("internal error: missing gmN '{}' during shape expansion", g.name))?;
                let first_t_cell = *t.cells.first().ok_or_else(|| {
                    format!("internal error: empty template for gmN '{}'", g.name)
                })?;
                let old_cell = first_cell
                    .iter()
                    .rposition(|&f| f <= first_t_cell)
                    .ok_or_else(|| {
                        format!(
                            "internal error: cell {first_t_cell} out of range for gmN '{}'",
                            g.name
                        )
                    })?;
                let v = old
                    .alphas
                    .iter()
                    .find(|(c, _)| *c == old_cell)
                    .map(|&(_, v)| v)
                    .ok_or_else(|| {
                        format!(
                            "internal error: missing gmN '{}' alpha for cell {old_cell}",
                            g.name
                        )
                    })?;
                a.1 = if t.mode == TemplateMode::Events && old.n > 0.0 {
                    t.integral / old.n
                } else {
                    v
                };
            }
        }
    }
    Ok(Some((out, mc, extra)))
}
