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

use std::collections::{HashMap, HashSet};
use std::io::{Read, Seek, SeekFrom};
use std::path::{Component, Path, PathBuf};

use hep_root::file::{latest_cycles, Key};
use hep_root::{AnyHistogram, LocalFile, RootFile};

use crate::datacard::{Datacard, ShapesLine};
use crate::error::{EngineError, EngineResult};
use crate::model::McErrors;

/// Maximum byte allocation permitted for any single ROOT header/directory/key payload (`EXT-35`).
const MAX_ROOT_HEADER_ALLOC: u64 = 256 * 1024 * 1024;

fn be_u32(buf: &[u8], off: usize, path: &Path, label: &str) -> EngineResult<u32> {
    let s = buf.get(off..off + 4).ok_or_else(|| {
        EngineError::shape(
            Some(path.display().to_string()),
            format!("corrupted ROOT header: truncated {label} at offset {off}"),
        )
    })?;
    Ok(u32::from_be_bytes([s[0], s[1], s[2], s[3]]))
}

fn be_u64(buf: &[u8], off: usize, path: &Path, label: &str) -> EngineResult<u64> {
    let s = buf.get(off..off + 8).ok_or_else(|| {
        EngineError::shape(
            Some(path.display().to_string()),
            format!("corrupted ROOT header: truncated {label} at offset {off}"),
        )
    })?;
    Ok(u64::from_be_bytes([
        s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7],
    ]))
}

fn read_exact_at(
    file: &mut std::fs::File,
    offset: u64,
    buf: &mut [u8],
    path: &Path,
) -> EngineResult<()> {
    file.seek(SeekFrom::Start(offset))
        .and_then(|_| file.read_exact(buf))
        .map_err(|err| {
            if err.kind() == std::io::ErrorKind::UnexpectedEof {
                EngineError::shape(
                    Some(path.display().to_string()),
                    format!("truncated ROOT header at offset {offset}: {err}"),
                )
            } else {
                EngineError::io_with_path(path.display().to_string(), err)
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
    let path_str = path.display().to_string();
    let mut file =
        std::fs::File::open(path).map_err(|err| EngineError::io_with_path(&path_str, err))?;
    let file_len = file
        .metadata()
        .map_err(|err| EngineError::io_with_path(&path_str, err))?
        .len();
    if file_len < 64 {
        return Err(EngineError::shape(
            Some(path_str),
            format!("corrupted ROOT header: file too small ({file_len} bytes)"),
        ));
    }
    let head_len = (file_len as usize).min(2048);
    let mut head = vec![0u8; head_len];
    read_exact_at(&mut file, 0, &mut head, path)?;
    if &head[0..4] != b"root" {
        return Err(EngineError::shape(
            Some(path_str),
            "invalid ROOT file magic (expected 'root')",
        ));
    }
    let version = be_u32(&head, 4, path, "fVersion")?;
    let begin = be_u32(&head, 8, path, "fBEGIN")? as u64;
    let large = version >= 1_000_000;
    let (end, seek_free, nbytes_free, nbytes_name, seek_info, nbytes_info) = if large {
        if head_len < 57 {
            return Err(EngineError::shape(
                Some(path_str),
                "truncated 64-bit ROOT file header",
            ));
        }
        (
            be_u64(&head, 12, path, "fEND")?,
            be_u64(&head, 20, path, "fSeekFree")?,
            be_u32(&head, 28, path, "fNbytesFree")? as u64,
            be_u32(&head, 36, path, "fNbytesName")? as u64,
            be_u64(&head, 45, path, "fSeekInfo")?,
            be_u32(&head, 53, path, "fNbytesInfo")? as u64,
        )
    } else {
        (
            be_u32(&head, 12, path, "fEND")? as u64,
            be_u32(&head, 16, path, "fSeekFree")? as u64,
            be_u32(&head, 20, path, "fNbytesFree")? as u64,
            be_u32(&head, 28, path, "fNbytesName")? as u64,
            be_u32(&head, 37, path, "fSeekInfo")? as u64,
            be_u32(&head, 41, path, "fNbytesInfo")? as u64,
        )
    };

    if begin < 32 || begin > file_len {
        return Err(EngineError::shape(
            Some(path_str),
            format!("corrupted ROOT header: fBEGIN ({begin}) out of file range ({file_len} bytes)"),
        ));
    }
    if end > file_len {
        return Err(EngineError::shape(
            Some(path_str),
            format!("corrupted ROOT header: fEND ({end}) exceeds file size ({file_len} bytes)"),
        ));
    }
    if nbytes_info > MAX_ROOT_HEADER_ALLOC
        || nbytes_info > file_len
        || (seek_info > 0 && seek_info.saturating_add(nbytes_info) > file_len)
    {
        return Err(EngineError::shape(
            Some(path_str),
            format!(
                "corrupted ROOT header: fNbytesInfo ({nbytes_info}) at fSeekInfo ({seek_info}) exceeds file size ({file_len} bytes) or 256 MiB limit"
            ),
        ));
    }
    if nbytes_free > MAX_ROOT_HEADER_ALLOC
        || nbytes_free > file_len
        || (seek_free > 0 && seek_free.saturating_add(nbytes_free) > file_len)
    {
        return Err(EngineError::shape(
            Some(path_str),
            format!(
                "corrupted ROOT header: fNbytesFree ({nbytes_free}) at fSeekFree ({seek_free}) exceeds file size ({file_len} bytes) or 256 MiB limit"
            ),
        ));
    }
    if nbytes_name > MAX_ROOT_HEADER_ALLOC || begin.saturating_add(nbytes_name) > file_len {
        return Err(EngineError::shape(
            Some(path_str),
            format!(
                "corrupted ROOT header: fNbytesName ({nbytes_name}) at fBEGIN ({begin}) exceeds file size ({file_len} bytes)"
            ),
        ));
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
            return Err(EngineError::shape(
                Some(path_str),
                format!(
                    "corrupted ROOT header: top key fNbytes ({top_nbytes}) exceeds file size ({file_len} bytes) or 256 MiB limit"
                ),
            ));
        }
    }

    // Validate top TDirectory record (`fNbytesKeys`, `fSeekKeys`)
    let dir_start = begin + nbytes_name;
    let avail_dir = file_len.saturating_sub(dir_start);
    if avail_dir < 30 {
        return Err(EngineError::shape(
            Some(path_str),
            format!(
                "corrupted ROOT header: top directory at offset {dir_start} truncated ({avail_dir} bytes left)"
            ),
        ));
    }
    let dir_read_len = (avail_dir as usize).min(42);
    let mut dir_buf = vec![0u8; dir_read_len];
    read_exact_at(&mut file, dir_start, &mut dir_buf, path)?;
    let dir_version = u16::from_be_bytes([dir_buf[0], dir_buf[1]]);
    let nbytes_keys = be_u32(&dir_buf, 10, path, "TDirectory.fNbytesKeys")? as u64;
    let seek_keys = if dir_version > 1000 {
        if dir_read_len < 42 {
            return Err(EngineError::shape(
                Some(path_str),
                "corrupted ROOT header: 64-bit top directory truncated",
            ));
        }
        be_u64(&dir_buf, 34, path, "TDirectory.fSeekKeys")?
    } else {
        be_u32(&dir_buf, 26, path, "TDirectory.fSeekKeys")? as u64
    };

    if nbytes_keys > MAX_ROOT_HEADER_ALLOC
        || nbytes_keys > file_len
        || seek_keys.saturating_add(nbytes_keys) > file_len
    {
        return Err(EngineError::shape(
            Some(path_str),
            format!(
                "corrupted ROOT header: fNbytesKeys ({nbytes_keys}) at fSeekKeys ({seek_keys}) exceeds file size ({file_len} bytes) or 256 MiB limit"
            ),
        ));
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
            return Err(EngineError::shape(
                Some(path_str),
                format!(
                    "corrupted ROOT header: key-list TKey fNbytes ({kl_nbytes}) / fObjlen ({kl_obj_len}) exceeds file size ({file_len} bytes) or 256 MiB limit"
                ),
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
        || nbytes > file_len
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
    match hist {
        AnyHistogram::One(h) => {
            let values = h.values().to_vec();
            let errors = h.variances().iter().map(|v| v.sqrt()).collect();
            let edges = BinEdges::OneD(h.x_axis.bin_edges());
            Ok(ReadHist {
                values,
                errors,
                edges,
            })
        }
        AnyHistogram::Two(h) => {
            let (nx, ny) = (h.x_axis.bins, h.y_axis.bins);
            let mut values = Vec::with_capacity(nx * ny);
            let mut errors = Vec::with_capacity(nx * ny);
            // Combine `FastTemplate::CopyValues(const TH2&)` / `FastHisto2D` order:
            // outer ix in 0..nx, inner iy in 0..ny, flat index = ix * ny + iy.
            for ix in 0..nx {
                for iy in 0..ny {
                    let cell = h.cell(ix + 1, iy + 1).ok_or_else(|| {
                        EngineError::shape(
                            Some(format!("{}:{key}", path.display())),
                            format!("out-of-range 2D bin ({}, {})", ix + 1, iy + 1),
                        )
                    })?;
                    values.push(h.contents[cell]);
                    errors.push(h.variance(cell).sqrt());
                }
            }
            let edges = BinEdges::TwoD {
                x: h.x_axis.bin_edges(),
                y: h.y_axis.bin_edges(),
            };
            Ok(ReadHist {
                values,
                errors,
                edges,
            })
        }
        AnyHistogram::Three(h) => Err(EngineError::unsupported(
            format!("3D histogram ({})", h.class_name),
            format!(
                "{}:{key}: 3D histograms ({}) are not supported yet",
                path.display(),
                h.class_name
            ),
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
        if let Some(line) = shapes.iter().find(|l| l.process == p && l.channel == c) {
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
        if rules
            .insert((l.process.as_str(), l.channel.as_str()), l)
            .is_some()
        {
            return Err(EngineError::shape(
                None,
                format!(
                    "duplicate shapes definition for process '{}' in channel '{}'",
                    l.process, l.channel
                ),
            ));
        }
    }
    Ok(rules)
}

/// Lexical fallback path normalization when `std::fs::canonicalize` is unavailable.
fn normalize_path(path: &Path) -> PathBuf {
    let mut out = PathBuf::new();
    for comp in path.components() {
        match comp {
            Component::CurDir => {}
            Component::ParentDir => {
                if !out.pop() {
                    out.push(comp);
                }
            }
            other => out.push(other),
        }
    }
    out
}

/// (content, error) of every cell of the card, in the order of `card.cells`, from the shapes files; `(0, 0)` for
/// cells whose shapes line says `FAKE`. Each file is reported through `log` when first opened.
pub fn read_cells(card: &Datacard, mass: &str, log: &dyn Fn(&str)) -> Result<McErrors, String> {
    read_cells_typed(card, mass, log).map_err(String::from)
}

/// Typed variant of [`read_cells`] returning [`EngineError::Io`], [`EngineError::ShapeError`], or
/// [`EngineError::Unsupported`] directly (`ARCH-04`).
pub fn read_cells_typed(card: &Datacard, mass: &str, log: &dyn Fn(&str)) -> EngineResult<McErrors> {
    let rules = build_rules(&card.shapes)?;
    let mut files: HashMap<PathBuf, Opened> = HashMap::new();
    let mut out = vec![(0.0, 0.0); card.cells.len()];
    let mut missing = Vec::new();
    let base = Path::new(&card.path).parent().unwrap_or(Path::new(""));
    for (i, (b, p)) in card.cells.iter().enumerate() {
        let Some(line) = [
            (p.as_str(), b.as_str()),
            ("*", b.as_str()),
            (p.as_str(), "*"),
            ("*", "*"),
        ]
        .iter()
        .find_map(|k| rules.get(k).copied()) else {
            return Err(EngineError::shape(
                None,
                format!("no shapes line covers process {p} in bin {b}"),
            ));
        };
        if line.file == "FAKE" {
            continue;
        }
        let path = base.join(name(&line.file, p, b, mass));
        let opened = match files.entry(path.clone()) {
            std::collections::hash_map::Entry::Occupied(e) => e.into_mut(),
            std::collections::hash_map::Entry::Vacant(e) => {
                log(&format!("  reading histograms from {}", path.display()));
                let file_len = validate_root_header_typed(&path)?;
                let local =
                    LocalFile::open(&path).map_err(|err| map_hep_root_error(&path, None, err))?;
                let file =
                    RootFile::open(local).map_err(|err| map_hep_root_error(&path, None, err))?;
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
                Err(e) => return Err(map_hep_root_error(&path, Some(dir), e)),
            };
            opened.directories.insert(dir.to_string(), keys);
        }
        let Some(k) = opened.directories[dir].get(hist) else {
            missing.push(key);
            continue;
        };
        validate_key_bounds(k, opened.file_len, &path, &key)?;
        let h = opened
            .file
            .any_histogram(k)
            .map_err(|e| map_hep_root_error(&path, Some(&key), e))?;
        let rh = extract_histogram(h, &path, &key)?;
        if rh.values.len() != 1 {
            return Err(EngineError::shape(
                Some(format!("{}:{key}", path.display())),
                format!(
                    "has {} bins; only one-bin channels are supported in read_cells (use shapes::expand for multi-bin/2D channels)",
                    rh.values.len()
                ),
            ));
        }
        out[i] = (rh.values[0], rh.errors[0]);
    }
    if !missing.is_empty() {
        return Err(EngineError::shape(
            None,
            format!(
                "{} histograms not found, e.g. {:?}",
                missing.len(),
                &missing[..missing.len().min(3)]
            ),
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
    pub templates: Vec<crate::model::Template>,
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
        self.bin_edges
            .iter()
            .find(|(c, _)| c == channel)
            .map(|(_, e)| e)
    }

    /// Unique, sorted, canonicalized paths of all ROOT shape files opened during expansion (`CLI-15`).
    pub fn shape_files(&self) -> &[PathBuf] {
        &self.shape_files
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
    fn get(
        &mut self,
        process: &str,
        channel: &str,
        syst: Option<&str>,
    ) -> EngineResult<Option<ReadHist>> {
        let found = [
            (process, channel),
            ("*", channel),
            (process, "*"),
            ("*", "*"),
        ]
        .iter()
        .find_map(|k| self.rules.get(k).copied());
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
                let file_len = validate_root_header_typed(&path)?;
                let local =
                    LocalFile::open(&path).map_err(|err| map_hep_root_error(&path, None, err))?;
                let file =
                    RootFile::open(local).map_err(|err| map_hep_root_error(&path, None, err))?;
                e.insert(Opened {
                    file,
                    file_len,
                    directories: HashMap::new(),
                })
            }
        };
        let key = name(&template, process, channel, &self.mass);
        if key.contains(':') {
            return Err(EngineError::unsupported(
                "RooWorkspace shapes",
                format!("{key}: shapes from a RooWorkspace are not supported yet"),
            ));
        }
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
                Err(e) => return Err(map_hep_root_error(&path, Some(dir), e)),
            };
            opened.directories.insert(dir.to_string(), keys);
        }
        let Some(k) = opened.directories[dir].get(hist) else {
            return Ok(None);
        };
        validate_key_bounds(k, opened.file_len, &path, &key)?;
        let h = opened
            .file
            .any_histogram(k)
            .map_err(|e| map_hep_root_error(&path, Some(&key), e))?;
        extract_histogram(h, &path, &key).map(Some)
    }

    /// Sorted, deduplicated, canonicalized (or lexically normalized) paths of all ROOT files opened.
    fn opened_files(&self) -> Vec<PathBuf> {
        let mut paths: Vec<PathBuf> = self
            .files
            .keys()
            .map(|p| std::fs::canonicalize(p).unwrap_or_else(|_| normalize_path(p)))
            .collect();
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
    if card.shapes.is_empty() {
        return Ok(card
            .bins
            .iter()
            .map(|ch| (ch.clone(), BinEdges::counting(1)))
            .collect());
    }
    let base = Path::new(&card.path)
        .parent()
        .unwrap_or(Path::new(""))
        .to_path_buf();
    let rules = build_rules(&card.shapes)?;
    let quiet = crate::quiet;
    let mut reader = Reader {
        rules,
        mass: mass.into(),
        base,
        files: HashMap::new(),
        log: &quiet,
    };
    let mut out = Vec::with_capacity(card.bins.len());
    for ch in &card.bins {
        let mut found: Option<BinEdges> = reader.get("data_obs", ch, None)?.map(|h| h.edges);
        if found.is_none() {
            for (b, p) in &card.cells {
                if b == ch {
                    if let Some(h) = reader.get(p, ch, None)? {
                        found = Some(h.edges);
                        break;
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
    use crate::model::{Morph, Template, TemplateMode};
    if card.shapes.is_empty() {
        if !card.shape_systs.is_empty() {
            return Err(EngineError::shape(
                None,
                "the card has shape systematics but no shapes line",
            ));
        }
        return Ok(None);
    }
    let needed = !card.shape_systs.is_empty()
        || !card.auto_mc_stats.is_empty()
        || card.rates.iter().any(|&r| is_hist_sentinel(r))
        || card.observation.iter().any(|&o| is_hist_sentinel(o));
    let base = Path::new(&card.path)
        .parent()
        .unwrap_or(Path::new(""))
        .to_path_buf();
    let rules = build_rules(&card.shapes)?;
    let mut reader = Reader {
        rules,
        mass: mass.into(),
        base,
        files: HashMap::new(),
        log,
    };
    // `CARD-01`: always fail closed if a non-FAKE shapes rule points to a missing ROOT file
    // (or unresolved `$KEYWORD` path); only `FAKE` rules return `Ok(None)`.
    let mut nominal = Vec::with_capacity(card.cells.len());
    for (b, p) in &card.cells {
        let h = reader.get(p, b, None)?;
        nominal.push(h);
    }
    let mut width_map: HashMap<&str, usize> = HashMap::new();
    let mut edge_map: HashMap<&str, BinEdges> = HashMap::new();
    for (h, c) in nominal.iter().zip(&card.cells) {
        if let Some(h) = h {
            let w = width_map.entry(c.0.as_str()).or_insert(1);
            *w = (*w).max(h.values.len());
            if let Some(existing) = edge_map.get(c.0.as_str()) {
                if existing.dims() != h.edges.dims() {
                    return Err(EngineError::shape(
                        None,
                        format!(
                            "{} in {} has binning {:?}, the channel {:?}",
                            c.1,
                            c.0,
                            h.edges.dims(),
                            existing.dims()
                        ),
                    ));
                }
            } else {
                edge_map.insert(c.0.as_str(), h.edges.clone());
            }
        }
    }
    let widths: Vec<usize> = card
        .bins
        .iter()
        .map(|b| width_map.get(b.as_str()).copied().unwrap_or(1))
        .collect();
    // `CARD-04`: read `data_obs` BEFORE any early return so 1-bin shape channels also fail on
    // missing files, bin mismatches, and `observation` vs `data_obs` normalization discrepancies.
    let mut data_obs_hists = Vec::with_capacity(card.bins.len());
    for ch in &card.bins {
        let d = reader.get("data_obs", ch, None)?;
        data_obs_hists.push(d);
    }
    // Pure counting / `FAKE`-only cards that opened no ROOT files and need no expansion take the plain path.
    if !needed && widths.iter().all(|&w| w == 1) && reader.files.is_empty() {
        return Ok(None);
    }

    let auto_by_bin: Vec<bool> = card
        .bins
        .iter()
        .map(|ch| {
            card.auto_mc_stats
                .iter()
                .any(|a| crate::datacard::matches(&a.channel, ch))
        })
        .collect();
    let bin_index: HashMap<&str, usize> = card
        .bins
        .iter()
        .enumerate()
        .map(|(j, b)| (b.as_str(), j))
        .collect();

    // the new bins and observation
    let (mut bins, mut observation, mut channel_of) = (Vec::new(), Vec::new(), Vec::new());
    for (j, ch) in card.bins.iter().enumerate() {
        let line = card.observation[j];
        let obs_from_hist = is_hist_sentinel(line);
        let data = &data_obs_hists[j];
        if let Some(d) = data {
            if d.values.len() != widths[j] {
                return Err(EngineError::shape(
                    None,
                    format!(
                        "channel {ch}: data_obs has {} bins, its templates {}",
                        d.values.len(),
                        widths[j]
                    ),
                ));
            }
            if let Some(existing) = edge_map.get(ch.as_str()) {
                if d.edges.dims() != existing.dims() {
                    return Err(EngineError::shape(
                        None,
                        format!(
                            "channel {ch}: data_obs has binning {:?}, its templates {:?}",
                            d.edges.dims(),
                            existing.dims()
                        ),
                    ));
                }
            } else {
                edge_map.insert(ch.as_str(), d.edges.clone());
            }
            let data_norm: f64 = d.values.iter().sum();
            if !data_norm.is_finite() {
                return Err(EngineError::shape(
                    None,
                    format!("channel {ch}: data_obs histogram has non-finite integral {data_norm}"),
                ));
            }
            // `CARD-04`: cross-check `data_obs` integral against `card.observation[j]` using
            // Combine's exact tolerance (`ShapeTools.py:539-544`).
            if !obs_from_hist {
                if line < 0.0 {
                    return Err(EngineError::shape(
                        None,
                        format!(
                            "Mismatch in normalizations for observed data in bin {ch}: text {line}, shape {data_norm} (use -1 to take observation from data_obs)"
                        ),
                    ));
                } else if (line == 0.0 && data_norm.abs() > 0.01)
                    || (line > 0.0 && (data_norm / line - 1.0).abs() > 0.005)
                {
                    return Err(EngineError::shape(
                        None,
                        format!(
                            "Mismatch in normalizations for observed data in bin {ch}: text {line}, shape {data_norm}"
                        ),
                    ));
                }
            }
        } else if widths[j] > 1 {
            return Err(EngineError::shape(
                None,
                format!("channel {ch}: no data_obs histogram"),
            ));
        } else if obs_from_hist {
            return Err(EngineError::shape(
                None,
                format!("channel {ch}: observation is -1 but no data_obs histogram was found"),
            ));
        }
        for k in 0..widths[j] {
            bins.push(if widths[j] == 1 {
                ch.clone()
            } else {
                format!("{ch}__b{}", k + 1)
            });
            channel_of.push(ch.clone());
            observation.push(match data {
                Some(d) => d.values[k],
                None => line,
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

    // `CARD-18`: pre-index shape systematics, gammas, rename/flip/asym maps, and lognormals by cell/name
    // to eliminate repeated linear scans and per-pair `String` clones on large cards.
    let mut cell_shape_systs: Vec<Vec<(usize, f64)>> = vec![Vec::new(); card.cells.len()];
    for (s_idx, syst) in card.shape_systs.iter().enumerate() {
        for &(cell_idx, scale) in &syst.scales {
            if cell_idx < cell_shape_systs.len() {
                cell_shape_systs[cell_idx].push((s_idx, scale));
            }
        }
    }
    let mut cell_gammas: Vec<Vec<(usize, f64)>> = vec![Vec::new(); card.cells.len()];
    for (g_idx, g) in card.gammas.iter().enumerate() {
        for &(cell_idx, alpha) in &g.alphas {
            if cell_idx < cell_gammas.len() {
                cell_gammas[cell_idx].push((g_idx, alpha));
            }
        }
    }
    let rename_lookup: HashMap<(&str, &str, &str), &str> = card
        .shape_rename_map
        .iter()
        .map(|((s, c, p), v)| ((s.as_str(), c.as_str(), p.as_str()), v.as_str()))
        .collect();
    let flipped_lookup: HashSet<(&str, &str, &str)> = card
        .flipped_shapes
        .iter()
        .map(|(s, c, p)| (s.as_str(), c.as_str(), p.as_str()))
        .collect();
    let opt_asym_lookup: HashMap<(&str, usize), (f64, f64)> = card
        .shape_opt_asym
        .iter()
        .map(|((s, c), &v)| ((s.as_str(), *c), v))
        .collect();

    let mut cells = Vec::new();
    let mut rates = Vec::new();
    let mut mc: McErrors = Vec::new();
    let mut first_cell = Vec::with_capacity(card.cells.len());
    let mut coefficient = Vec::with_capacity(card.cells.len()); // the factor multiplying the template's unit shape
    let mut templates: Vec<Option<Template>> = Vec::with_capacity(card.cells.len());
    let mut lognormals = card.lognormals.clone();
    let mut lnn_index: HashMap<&str, usize> = card
        .lognormals
        .iter()
        .enumerate()
        .map(|(idx, l)| (l.name.as_str(), idx))
        .collect();

    for (i, (ch, p)) in card.cells.iter().enumerate() {
        let &bin_idx = bin_index.get(ch.as_str()).ok_or_else(|| {
            EngineError::shape(
                None,
                format!("cell ({ch}, {p}) references unknown channel '{ch}'"),
            )
        })?;
        let width = widths[bin_idx];
        first_cell.push(cells.len());
        let name_in = |k: usize| {
            if width == 1 {
                ch.clone()
            } else {
                format!("{ch}__b{}", k + 1)
            }
        };
        let is_fake_cell = [
            (p.as_str(), ch.as_str()),
            ("*", ch.as_str()),
            (p.as_str(), "*"),
            ("*", "*"),
        ]
        .iter()
        .find_map(|k| reader.rules.get(k).copied())
        .is_some_and(|l| l.file == "FAKE");
        let (h0, e0) = match &nominal[i] {
            Some(h) => (h.values.clone(), h.errors.clone()),
            None if card.rates[i] == 0.0 => (vec![0.0; width], vec![0.0; width]),
            None if width == 1 && is_fake_cell => (vec![card.rates[i]], vec![0.0]),
            None => {
                return Err(EngineError::shape(
                    None,
                    format!("no histogram for process {p} in channel {ch}"),
                ))
            }
        };
        if h0.len() != width {
            return Err(EngineError::shape(
                None,
                format!("{p} in {ch} has {} bins, the channel {width}", h0.len()),
            ));
        }
        let integral: f64 = h0.iter().sum();
        if !integral.is_finite() {
            return Err(EngineError::shape(
                None,
                format!("{p} in {ch}: nominal template has non-finite integral {integral}"),
            ));
        }
        // `REV-PHYS-01`: refuse negative-integral nominal templates and non-positive templates on
        // non-zero-rate processes loudly instead of silently zeroing `scale_shape` and dropping them.
        // Intentional zero-rate processes (`card.rates[i] == 0.0`) with an all-zero (or absent)
        // histogram remain allowed.
        if nominal[i].is_some() {
            let has_nonzero_bin = h0.iter().any(|&v| v != 0.0);
            if integral < 0.0 || (integral == 0.0 && (card.rates[i] != 0.0 || has_nonzero_bin)) {
                return Err(EngineError::shape(
                    None,
                    format!(
                        "{p} in {ch}: nominal template has non-positive integral {integral} (card rate {})",
                        card.rates[i]
                    ),
                ));
            }
        }
        // `CARD-12`: only `-1` means "take rate from histogram integral" (`ShapeTools.py:546`).
        let rate_from_hist = is_hist_sentinel(card.rates[i]);
        let rate = if rate_from_hist {
            integral
        } else {
            card.rates[i]
        };
        // `CARD-04` & `CARD-12`: cross-check explicit non-zero card rate against histogram integral
        // for both 1-bin and multi-bin shape channels (also catching negative non-`-1` rates).
        if nominal[i].is_some()
            && !rate_from_hist
            && card.rates[i] != 0.0
            && (card.rates[i] < 0.0 || (integral - rate).abs() > 0.01 * rate.max(1.0))
        {
            return Err(EngineError::shape(
                None,
                format!("{p} in {ch}: rate {rate} but the histogram's integral is {integral}"),
            ));
        }
        // `REV-PHYS-03`: cross-check `gmN` against the resolved shape integral (matching Combine
        // `ShapeTools.py:564-569` & `ModelTools.py:957-962`).
        for &(g_idx, alpha) in &cell_gammas[i] {
            let g = &card.gammas[g_idx];
            if g.n == 0.0 && card.rates[i] == 0.0 && nominal[i].is_some() && integral > 0.0 {
                return Err(EngineError::shape(
                    None,
                    format!(
                        "Mismatch in normalizations for bin {ch}, process {p}: gmN '{}' has N = 0 (rate 0) but shape integral is {integral}",
                        g.name
                    ),
                ));
            }
            if rate_from_hist && (alpha * g.n - rate).abs() > (0.05 * rate.max(1.0)).max(alpha) {
                return Err(EngineError::shape(
                    None,
                    format!(
                        "{}: {p} in {ch}: alpha x N = {} but the resolved shape rate is {rate}",
                        g.name,
                        alpha * g.n
                    ),
                ));
            }
        }
        let auto = auto_by_bin[bin_idx];
        // with autoMCStats the template carries the rate, but a rate of 0 leaves the process out (ShapeTools.py), whatever
        // its histogram holds
        let c0 = if auto && card.rates[i] != 0.0 {
            integral
        } else {
            rate
        };
        coefficient.push(c0);
        let scale_shape = if integral > 0.0 { 1.0 / integral } else { 0.0 };
        for k in 0..width {
            cells.push((name_in(k), p.clone()));
            let bin_rate = if nominal[i].is_none() && width == 1 {
                c0
            } else {
                c0 * h0[k] * scale_shape
            };
            rates.push(bin_rate);
            mc.push((h0[k], e0[k]));
        }
        let mode = if auto {
            TemplateMode::Events
        } else {
            TemplateMode::Density
        };
        let mut t = Template {
            cells: (first_cell[i]..first_cell[i] + width).collect(),
            h0: match mode {
                TemplateMode::Density => h0.iter().map(|v| v * scale_shape).collect(),
                _ => h0.clone(),
            },
            morphs: Vec::new(),
            mode,
            log: false,
            integral,
            err: e0.iter().map(|e| e * scale_shape).collect(),
        };
        // shape systematics on this cell
        for &(s_idx, scale) in &cell_shape_systs[i] {
            let syst = &card.shape_systs[s_idx];
            let hist_syst = rename_lookup
                .get(&(syst.name.as_str(), ch.as_str(), p.as_str()))
                .copied()
                .unwrap_or(syst.name.as_str());
            let (mut up, mut down) = (
                reader.get(p, ch, Some(&format!("{hist_syst}Up")))?,
                reader.get(p, ch, Some(&format!("{hist_syst}Down")))?,
            );
            if flipped_lookup.contains(&(syst.name.as_str(), ch.as_str(), p.as_str())) {
                std::mem::swap(&mut up, &mut down);
            }
            let at = *lnn_index.entry(syst.name.as_str()).or_insert_with(|| {
                let idx = lognormals.len();
                lognormals.push(crate::datacard::LogNormal {
                    name: syst.name.clone(),
                    effects: Vec::new(),
                    flat: syst.kind == "shapeU",
                });
                idx
            });
            let (Some(up), Some(down)) = (up, down) else {
                if syst.kind.contains('?') {
                    // no histograms: an lnN of that size (or asymmetric fallback recorded in shape_opt_asym), on every bin
                    let (kappa_down, kappa_up) = opt_asym_lookup
                        .get(&(syst.name.as_str(), i))
                        .copied()
                        .unwrap_or((1.0 / scale, scale));
                    lognormals[at].effects.push(crate::datacard::Effect {
                        cell: i,
                        kappa_down,
                        kappa_up,
                    });
                    continue;
                }
                return Err(EngineError::shape(
                    None,
                    format!("{}: no Up/Down histograms for {p} in {ch}", syst.name),
                ));
            };
            if up.values.len() != width || down.values.len() != width {
                return Err(EngineError::shape(
                    None,
                    format!(
                        "{}: Up/Down templates for {p} in {ch} have {}/{} bins, expected {width}",
                        syst.name,
                        up.values.len(),
                        down.values.len()
                    ),
                ));
            }
            if let Some(expected_edges) = edge_map.get(ch.as_str()) {
                if up.edges.dims() != expected_edges.dims()
                    || down.edges.dims() != expected_edges.dims()
                {
                    return Err(EngineError::shape(
                        None,
                        format!(
                            "{}: Up/Down templates for {p} in {ch} have binning {:?}/{:?}, expected {:?}",
                            syst.name,
                            up.edges.dims(),
                            down.edges.dims(),
                            expected_edges.dims()
                        ),
                    ));
                }
            }
            let (iu, id): (f64, f64) = (up.values.iter().sum(), down.values.iter().sum());
            if integral > 0.0 && (iu <= 0.0 || id <= 0.0) {
                return Err(EngineError::shape(
                    None,
                    format!("{}: non-positive integral for {p} in {ch}", syst.name),
                ));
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
                return Err(EngineError::shape(
                    None,
                    format!(
                        "{p} in {ch}: {} asks for another morphing algorithm than the others of this process; Combine allows one",
                        syst.name
                    ),
                ));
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
                    let ratio = |v: f64| {
                        if v > 0.0 && t.h0[k] > 0.0 {
                            (v / t.h0[k]).ln()
                        } else {
                            0.0
                        }
                    };
                    (ratio(u[k]), ratio(d[k]))
                } else {
                    (u[k] - t.h0[k], d[k] - t.h0[k])
                };
                diff[k] = hi - lo;
                sum[k] = hi + lo;
            }
            t.morphs.push(Morph {
                name: syst.name.clone(),
                param: usize::MAX,
                scale,
                region: scale.min(1.0),
                diff,
                sum,
            });
        }
        // the interpolation range: the smallest scale among this (channel, process)'s morphs, and 1
        let region = t.morphs.iter().map(|m| m.scale).fold(1.0, f64::min);
        for m in &mut t.morphs {
            m.region = region;
        }
        if t.morphs.is_empty() && mode == TemplateMode::Density {
            // `CARD-02`: without `autoMCStats` (`TemplateMode::Density`, matching Combine's
            // `FastVerticalInterpHistPdf2` and `hep-combine`'s own morphed `Density` path in
            // `model.rs`), clip negative nominal bins to the `1e-9` density floor and renormalize
            // back to the signed TH1 integral (`c0`). Using `1e-9` (instead of `0.0`) matches
            // `FastVerticalInterpHistPdf2` bit-for-bit on prefit yields and keeps `r = 0` b-only
            // NLL finite when data is present in a clipped bin.
            // With `autoMCStats` (`TemplateMode::Events` / `CMSHistFunc`), the template stays
            // in `templates` and clips without renormalizing — untouched here.
            if nominal[i].is_some() && integral > 0.0 && h0.iter().any(|&v| v < 0.0) {
                let floor = 1e-9 * integral;
                let clipped: Vec<f64> = h0.iter().map(|&v| v.max(floor)).collect();
                let pos_sum: f64 = clipped.iter().sum();
                if pos_sum > 0.0 {
                    let renorm = c0 / pos_sum;
                    for (k, &cv) in clipped.iter().enumerate() {
                        rates[first_cell[i] + k] = cv * renorm;
                    }
                }
            }
            templates.push(None);
        } else if integral > 0.0 {
            templates.push(Some(t));
        } else {
            templates.push(None);
        }
    }
    // the effects and factors of each old cell apply to all its new cells
    let total_cells = cells.len();
    let span = |i: usize| first_cell[i]..first_cell.get(i + 1).copied().unwrap_or(total_cells);
    for l in &mut lognormals {
        l.effects = l
            .effects
            .iter()
            .flat_map(|e| span(e.cell).map(move |c| crate::datacard::Effect { cell: c, ..*e }))
            .collect();
    }
    let mut out = card.clone();
    out.bins = bins;
    out.observation = observation;
    out.cells = cells;
    out.lognormals = lognormals;
    out.gammas = card
        .gammas
        .iter()
        .map(|g| crate::datacard::Gamma {
            name: g.name.clone(),
            n: g.n,
            // with templates that carry the rate the card's value is replaced by 1/N of the integral
            alphas: g
                .alphas
                .iter()
                .flat_map(|&(c, a)| {
                    let self_norm = templates[c]
                        .as_ref()
                        .is_some_and(|t| t.mode == TemplateMode::Events)
                        || bin_index
                            .get(card.cells[c].0.as_str())
                            .is_some_and(|&bj| auto_by_bin[bj]);
                    let total = coefficient[c];
                    let alpha = if self_norm && g.n > 0.0 {
                        total / g.n
                    } else {
                        a
                    };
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
                })
                .collect(),
        })
        .collect();
    out.rates = rates;
    // a template's cells carry coefficient only: the unit shape is the template's
    let shape_files = reader.opened_files();
    let mut extra = Expanded {
        templates: Vec::new(),
        channel_of,
        bin_edges,
        shape_files,
    };
    let mut cell_to_template: HashMap<usize, (usize, usize)> = HashMap::new();
    for (i, t) in templates.into_iter().enumerate() {
        if let Some(t) = t {
            let t_idx = extra.templates.len();
            for c in span(i) {
                out.rates[c] = coefficient[i];
                if !out.gammas.is_empty() {
                    cell_to_template.insert(c, (i, t_idx));
                }
            }
            extra.templates.push(t);
        }
    }
    // gmN alpha on template cells, likewise
    if !out.gammas.is_empty() {
        let old_gamma_by_name: HashMap<&str, &crate::datacard::Gamma> =
            card.gammas.iter().map(|g| (g.name.as_str(), g)).collect();
        for g in &mut out.gammas {
            for a in &mut g.alphas {
                if let Some(&(old_cell, t_idx)) = cell_to_template.get(&a.0) {
                    let t = &extra.templates[t_idx];
                    let old = old_gamma_by_name
                        .get(g.name.as_str())
                        .copied()
                        .ok_or_else(|| {
                            EngineError::internal(format!(
                                "internal error: missing gmN '{}' during shape expansion",
                                g.name
                            ))
                        })?;
                    let v = old
                        .alphas
                        .iter()
                        .find(|(c, _)| *c == old_cell)
                        .map(|&(_, v)| v)
                        .ok_or_else(|| {
                            EngineError::internal(format!(
                                "internal error: missing gmN '{}' alpha for cell {old_cell}",
                                g.name
                            ))
                        })?;
                    a.1 = if t.mode == TemplateMode::Events && old.n > 0.0 {
                        t.integral / old.n
                    } else {
                        v
                    };
                }
            }
        }
    }
    Ok(Some((out, mc, extra)))
}
