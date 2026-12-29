//! Checks of the sizes and offsets in a ROOT file before `hep_root` allocates anything (`EXT-35`, `WS-15`).

use std::collections::HashSet;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::Path;

use hep_root::error::{Error, Result as RootResult};
use hep_root::source::{ByteSource, LocalFile};

/// Default per-key / per-read allocation cap (256 MiB) for a `TFile` header block,
/// directory key list, `TStreamerInfo` block, `TKey` payload, or `TTree` basket buffer (`EXT-35`, `WS-15`).
/// Override at runtime with `HEP_COMBINE_MAX_ROOT_ALLOC_BYTES` (clamped to [`ROOT_MAX_OBJECT_BYTES`]).
pub const MAX_ROOT_HEADER_ALLOC_BYTES: u64 = 256 * 1024 * 1024;

/// ROOT's own hard 1 GiB (`TBufferFile` / `TKey`) single-object serialization limit (`WS-15`).
/// Byte counts above this threshold cannot originate from any valid ROOT file and are treated as
/// header corruption rather than an allocation-cap rejection.
pub const ROOT_MAX_OBJECT_BYTES: u64 = 1024 * 1024 * 1024;

/// Maximum length of a class name, name or title in a key.
const LONGEST_KEY_STRING: usize = 1024;

const RAISE_THE_CAP: &str = "set HEP_COMBINE_MAX_ROOT_ALLOC_BYTES to increase";

/// Active configurable per-key/per-read allocation cap (`WS-15`).
/// Reads `HEP_COMBINE_MAX_ROOT_ALLOC_BYTES` if set to a valid positive integer, clamped to
/// `[1 MiB, ROOT_MAX_OBJECT_BYTES]`; otherwise returns [`MAX_ROOT_HEADER_ALLOC_BYTES`].
pub fn root_header_alloc_cap_bytes() -> u64 {
    std::env::var("HEP_COMBINE_MAX_ROOT_ALLOC_BYTES")
        .ok()
        .and_then(|s| s.trim().parse::<u64>().ok())
        .filter(|&v| v >= 1024 * 1024)
        .map_or(MAX_ROOT_HEADER_ALLOC_BYTES, |v| {
            v.min(ROOT_MAX_OBJECT_BYTES)
        })
}

/// Bounded [`ByteSource`] wrapper around [`LocalFile`] that validates every file header, directory,
/// key list, and coalesced read range against the real file length and
/// [`root_header_alloc_cap_bytes`] BEFORE any buffer is allocated (`EXT-35`, `WS-15`; acts as
/// configurable defense-in-depth alongside `hep-root 0.8`'s built-in hostile-input bounds).
pub(crate) struct BoundedFile {
    inner: LocalFile,
    alloc_cap: u64,
}

impl BoundedFile {
    /// Validate the ROOT binary header/directory/key-list byte counts and open `path`.
    pub fn open(path: &Path) -> Result<Self, String> {
        let alloc_cap = root_header_alloc_cap_bytes();
        validate_root_file_header_with_cap(path, alloc_cap)?;
        let inner = LocalFile::open(path)
            .map_err(|e| format!("failed to open ROOT file {}: {e}", path.display()))?;
        Ok(Self { inner, alloc_cap })
    }

    /// `span` and `request` name the read in the error texts.
    fn check_read(&self, offset: u64, len: u64, span: &str, request: &str) -> RootResult<()> {
        let file_len = self.inner.len();
        let problem = match offset.checked_add(len) {
            None => format!("corrupted ROOT header: {span} offset + length overflow"),
            Some(end) if end > file_len => format!(
                "corrupted ROOT header: {span} [{offset}..{end}) exceeds file size ({file_len} bytes)"
            ),
            _ if len > self.alloc_cap => format!(
                "ROOT allocation cap exceeded: {request} of {len} bytes exceeds configured {}-byte limit ({RAISE_THE_CAP})",
                self.alloc_cap
            ),
            _ => return Ok(()),
        };
        Err(Error::format(offset, problem))
    }
}

impl ByteSource for BoundedFile {
    fn len(&self) -> u64 {
        self.inner.len()
    }

    fn read_at(&self, offset: u64, buf: &mut [u8]) -> RootResult<()> {
        self.check_read(offset, buf.len() as u64, "read", "read request")?;
        self.inner.read_at(offset, buf)
    }

    fn describe(&self) -> String {
        self.inner.describe()
    }

    fn read_ranges(&self, ranges: &[(u64, usize)]) -> RootResult<Vec<Vec<u8>>> {
        let mut total_bytes = 0u64;
        for &(offset, len) in ranges {
            self.check_read(offset, len as u64, "range", "range read")?;
            total_bytes = total_bytes.saturating_add(len as u64);
            if total_bytes > self.alloc_cap {
                return Err(Error::format(
                    offset,
                    format!(
                        "ROOT allocation cap exceeded: cumulative range read ({total_bytes} bytes) exceeds configured {}-byte limit ({RAISE_THE_CAP})",
                        self.alloc_cap
                    ),
                ));
            }
        }
        self.inner.read_ranges(ranges)
    }
}

/// Big-endian numbers and strings of a header block; an error names the field that is cut off.
struct Fields {
    bytes: Vec<u8>,
    pos: usize,
}

impl Fields {
    fn take(&mut self, n: usize) -> Option<&[u8]> {
        let bytes = self.bytes.get(self.pos..self.pos + n)?;
        self.pos += n;
        Some(bytes)
    }

    fn array<const N: usize>(&mut self, field: &str) -> Result<[u8; N], String> {
        self.take(N)
            .and_then(|bytes| bytes.try_into().ok())
            .ok_or_else(|| format!("corrupted ROOT header: truncated while reading {field}"))
    }

    fn u16(&mut self, field: &str) -> Result<u16, String> {
        self.array(field).map(u16::from_be_bytes)
    }

    fn u32(&mut self, field: &str) -> Result<u32, String> {
        self.array(field).map(u32::from_be_bytes)
    }

    fn i32(&mut self, field: &str) -> Result<i32, String> {
        self.array(field).map(i32::from_be_bytes)
    }

    /// A file offset, of 64 bits in the format of `large` files.
    fn seek(&mut self, large: bool, field: &str) -> Result<i64, String> {
        if large {
            self.array(field).map(i64::from_be_bytes)
        } else {
            self.i32(field).map(i64::from)
        }
    }

    /// `TString`: one length byte, or 255 followed by a 32-bit length.
    fn string(&mut self, field: &str) -> Result<String, String> {
        let [short_len] = self.array(field)?;
        let mut len = short_len as usize;
        if len == 255 {
            let n = self.i32(field)?;
            len = usize::try_from(n)
                .ok()
                .filter(|&len| len <= LONGEST_KEY_STRING)
                .ok_or_else(|| {
                    format!("corrupted ROOT header: invalid string length {n} for {field}")
                })?;
        }
        self.take(len)
            .map(|bytes| String::from_utf8_lossy(bytes).into_owned())
            .ok_or_else(|| format!("corrupted ROOT header: truncated string {field}"))
    }
}

/// The checked parts of a `TKey` header that the caller needs.
struct RawKey {
    nbytes: u64,
    obj_len: u64,
    key_len: u64,
    seek_key: u64,
    class_name: String,
}

/// A ROOT file of which nothing has been checked yet.
struct UntrustedFile {
    file: File,
    file_len: u64,
    alloc_cap: u64,
}

impl UntrustedFile {
    fn read(&mut self, offset: u64, len: u64) -> Result<Fields, String> {
        let end = offset.checked_add(len).ok_or_else(|| {
            format!("corrupted ROOT header: offset {offset} + len {len} overflows u64")
        })?;
        if end > self.file_len {
            return Err(format!(
                "corrupted ROOT header: span [{offset}..{end}) exceeds file size ({} bytes)",
                self.file_len
            ));
        }
        if len > self.alloc_cap {
            return Err(format!(
                "ROOT allocation cap exceeded: refusing to read {len} bytes (> configured {}-byte limit; {RAISE_THE_CAP})",
                self.alloc_cap
            ));
        }
        self.file
            .seek(SeekFrom::Start(offset))
            .map_err(|e| format!("corrupted ROOT header: seek to {offset} failed: {e}"))?;
        let mut bytes = vec![0u8; len as usize];
        self.file.read_exact(&mut bytes).map_err(|e| {
            format!("corrupted ROOT header: failed to read {len} bytes at {offset}: {e}")
        })?;
        Ok(Fields { bytes, pos: 0 })
    }

    /// A byte count that may be larger than the file: the size of an object before compression.
    fn check_object_size(&self, raw: u32, field: &str) -> Result<u64, String> {
        let signed = raw as i32;
        if signed < 0 {
            return Err(format!(
                "corrupted ROOT header: {field} is negative ({signed}, raw u32 {raw})"
            ));
        }
        let n = raw as u64;
        if n > ROOT_MAX_OBJECT_BYTES {
            return Err(format!(
                "corrupted ROOT header: {field} ({n} bytes) exceeds ROOT 1 GiB single-object limit ({ROOT_MAX_OBJECT_BYTES})"
            ));
        }
        if n > self.alloc_cap {
            return Err(format!(
                "ROOT allocation cap exceeded: {field} ({n} bytes) exceeds configured {}-byte limit ({RAISE_THE_CAP})",
                self.alloc_cap
            ));
        }
        Ok(n)
    }

    /// The byte count of something in the file.
    fn check_byte_count(&self, raw: u32, field: &str) -> Result<u64, String> {
        if raw as i32 >= 0 && raw as u64 > self.file_len {
            return Err(format!(
                "corrupted ROOT header: {field} ({raw} bytes) exceeds file size ({} bytes)",
                self.file_len
            ));
        }
        self.check_object_size(raw, field)
    }

    fn check_offset(&self, raw: i64, field: &str) -> Result<u64, String> {
        let offset = u64::try_from(raw)
            .map_err(|_| format!("corrupted ROOT header: {field} is negative ({raw})"))?;
        if offset > self.file_len {
            return Err(format!(
                "corrupted ROOT header: {field} ({offset}) exceeds file size ({} bytes)",
                self.file_len
            ));
        }
        Ok(offset)
    }

    /// `offset` and `len` come with the names of their fields.
    fn check_span(&self, offset: (u64, &str), len: (u64, &str)) -> Result<(), String> {
        let ((offset, offset_field), (len, len_field)) = (offset, len);
        let end = offset.checked_add(len).ok_or_else(|| {
            format!(
                "corrupted ROOT header: {offset_field} ({offset}) + {len_field} ({len}) overflows u64"
            )
        })?;
        if end > self.file_len {
            return Err(format!(
                "corrupted ROOT header: {offset_field} ({offset}) + {len_field} ({len}) = {end} exceeds file size ({} bytes)",
                self.file_len
            ));
        }
        Ok(())
    }

    /// The `TKey` header at the current position of `fields`; `ctx` names the key in the error texts.
    fn key(&self, fields: &mut Fields, ctx: &str) -> Result<RawKey, String> {
        let name = |field: &str| format!("{ctx}.{field}");
        let nbytes = fields.u32(&name("fNbytes"))?;
        let nbytes = self.check_byte_count(nbytes, &name("fNbytes"))?;
        let large = fields.u16(&name("fVersion"))? > 1000;
        let obj_len = fields.u32(&name("fObjlen"))?;
        let obj_len = self.check_object_size(obj_len, &name("fObjlen"))?;
        fields.u32(&name("fDatime"))?;
        let key_len = fields.u16(&name("fKeylen"))? as u64;
        fields.u16(&name("fCycle"))?;
        let seek_key = fields.seek(large, &name("fSeekKey"))?;
        let seek_parent = fields.seek(large, &name("fSeekPdir"))?;
        let seek_key = self.check_offset(seek_key, &name("fSeekKey"))?;
        self.check_offset(seek_parent, &name("fSeekPdir"))?;
        let class_name = fields.string(&name("fClassName"))?;
        fields.string(&name("fName"))?;
        fields.string(&name("fTitle"))?;
        if nbytes > 0 && key_len > nbytes {
            return Err(format!(
                "corrupted ROOT header: {ctx}.fKeylen ({key_len}) exceeds fNbytes ({nbytes})"
            ));
        }
        Ok(RawKey {
            nbytes,
            obj_len,
            key_len,
            seek_key,
            class_name,
        })
    }

    /// The `TKey` header stored at `offset` in front of its `nbytes` bytes.
    fn stored_key(
        &mut self,
        offset: (u64, &str),
        nbytes: u64,
        ctx: &str,
    ) -> Result<RawKey, String> {
        let mut fields = self.read(offset.0, nbytes.min(256))?;
        let key = self.key(&mut fields, ctx)?;
        if key.nbytes > 0 {
            self.check_span(offset, (key.nbytes, &format!("{ctx}.fNbytes")))?;
        }
        Ok(key)
    }

    /// Checks the `TFile` header and returns the offset of the top `TDirectory` record.
    fn check_file_header(&mut self, path: &Path) -> Result<u64, String> {
        let mut head = self.read(0, self.file_len.min(2048))?;
        if head.array("magic") != Ok(*b"root") {
            return Err(format!(
                "corrupted ROOT header: {} is not a ROOT file (missing 'root' magic)",
                path.display()
            ));
        }
        let version = head.i32("fVersion")?;
        if version <= 0 {
            return Err(format!(
                "corrupted ROOT header: invalid fVersion ({version})"
            ));
        }
        let large = version >= 1_000_000;
        let begin = head.i32("fBEGIN")?;
        if begin < 32 {
            return Err(format!("corrupted ROOT header: invalid fBEGIN ({begin})"));
        }
        let begin = self.check_offset(begin.into(), "fBEGIN")?;
        let end = head.seek(large, "fEND")?;
        let seek_free = head.seek(large, "fSeekFree")?;
        let end = self.check_offset(end, "fEND")?;
        if end < begin {
            return Err(format!(
                "corrupted ROOT header: fEND ({end}) < fBEGIN ({begin})"
            ));
        }
        let seek_free = self.check_offset(seek_free, "fSeekFree")?;
        let nbytes_free = self.check_byte_count(head.u32("fNbytesFree")?, "fNbytesFree")?;
        if nbytes_free > 0 && seek_free > 0 {
            self.check_span((seek_free, "fSeekFree"), (nbytes_free, "fNbytesFree"))?;
        }
        let nfree = head.i32("fNfree")?;
        if nfree < 0 {
            return Err(format!("corrupted ROOT header: negative fNfree ({nfree})"));
        }
        let nbytes_name = self.check_byte_count(head.u32("fNbytesName")?, "fNbytesName")?;
        self.check_span((begin, "fBEGIN"), (nbytes_name, "fNbytesName"))?;
        let [_units] = head.array("fUnits")?;
        let compress = head.i32("fCompress")?;
        if compress < 0 {
            return Err(format!(
                "corrupted ROOT header: negative fCompress ({compress})"
            ));
        }
        let seek_info = head.seek(large, "fSeekInfo")?;
        let seek_info = self.check_offset(seek_info, "fSeekInfo")?;
        let nbytes_info = self.check_byte_count(head.u32("fNbytesInfo")?, "fNbytesInfo")?;
        if nbytes_info > 0 {
            if seek_info == 0 {
                return Err(format!(
                    "corrupted ROOT header: fNbytesInfo ({nbytes_info}) > 0 with fSeekInfo == 0"
                ));
            }
            let seek_info = (seek_info, "fSeekInfo");
            self.check_span(seek_info, (nbytes_info, "fNbytesInfo"))?;
            // The size of the decompressed TStreamerInfo list counts too.
            self.stored_key(seek_info, nbytes_info, "TStreamerInfo")?;
        }
        Ok(begin + nbytes_name)
    }

    /// Checks the `TDirectory` record at `offset`; returns offset and size of its key list if it has one.
    fn check_directory(&mut self, offset: u64) -> Result<Option<(u64, u64)>, String> {
        if offset >= self.file_len {
            return Err(format!(
                "corrupted ROOT header: TDirectory offset ({offset}) exceeds file size ({} bytes)",
                self.file_len
            ));
        }
        let len = (self.file_len - offset).min(64);
        if len < 22 {
            return Err(format!(
                "corrupted ROOT header: truncated TDirectory at {offset} ({len} bytes left)"
            ));
        }
        let mut dir = self.read(offset, len)?;
        let large = dir.u16("TDirectory.fVersion")? > 1000;
        dir.u32("TDirectory.fDatimeC")?;
        dir.u32("TDirectory.fDatimeM")?;
        let nbytes_keys = dir.u32("TDirectory.fNbytesKeys")?;
        let nbytes_keys = self.check_byte_count(nbytes_keys, "fNbytesKeys")?;
        let nbytes_name = dir.u32("TDirectory.fNbytesName")?;
        self.check_byte_count(nbytes_name, "TDirectory.fNbytesName")?;
        let seek_dir = dir.seek(large, "TDirectory.fSeekDir")?;
        let seek_parent = dir.seek(large, "TDirectory.fSeekParent")?;
        let seek_keys = dir.seek(large, "TDirectory.fSeekKeys")?;
        self.check_offset(seek_dir, "fSeekDir")?;
        self.check_offset(seek_parent, "fSeekParent")?;
        let seek_keys = self.check_offset(seek_keys, "fSeekKeys")?;
        if nbytes_keys == 0 {
            return Ok(None);
        }
        if seek_keys == 0 {
            return Err(format!(
                "corrupted ROOT header: fNbytesKeys ({nbytes_keys}) > 0 with fSeekKeys == 0"
            ));
        }
        self.check_span((seek_keys, "fSeekKeys"), (nbytes_keys, "fNbytesKeys"))?;
        Ok(Some((seek_keys, nbytes_keys)))
    }

    /// Checks a key list and all its keys; returns the offsets of the uncompressed subdirectories.
    fn check_key_list(&mut self, seek_keys: u64, nbytes_keys: u64) -> Result<Vec<u64>, String> {
        let mut list = self.read(seek_keys, nbytes_keys)?;
        let list_key = self.key(&mut list, "KeyList")?;
        if list_key.nbytes > 0 {
            let nbytes = (list_key.nbytes, "KeyList.fNbytes");
            self.check_span((seek_keys, "fSeekKeys"), nbytes)?;
        }
        let body_start = list_key.key_len;
        if body_start + 4 > nbytes_keys {
            return Err(format!(
                "corrupted ROOT header: key list body start ({body_start}) exceeds fNbytesKeys ({nbytes_keys})"
            ));
        }
        list.pos = body_start as usize;
        let n_keys = list.i32("KeyList.nKeys")?;
        let n_keys = usize::try_from(n_keys)
            .map_err(|_| format!("corrupted ROOT header: negative key list count ({n_keys})"))?;
        let remaining = list.bytes.len() - list.pos;
        // Minimum serialized TKey header is 29 bytes (26 fixed + 3 single-byte string lengths).
        if n_keys.saturating_mul(20) > remaining {
            return Err(format!(
                "corrupted ROOT header: key count ({n_keys}) impossible for {remaining} remaining bytes in key list"
            ));
        }

        let mut subdirectories = Vec::new();
        for i in 0..n_keys {
            let ctx = format!("TKey[{i}]");
            let key = self.key(&mut list, &ctx)?;
            if key.nbytes == 0 {
                return Err(format!("corrupted ROOT header: {ctx}.fNbytes is zero"));
            }
            let seek_field = format!("{ctx}.fSeekKey");
            let seek_key = (key.seek_key, seek_field.as_str());
            self.check_span(seek_key, (key.nbytes, &format!("{ctx}.fNbytes")))?;
            // The header in front of the object repeats that of the key list.
            self.stored_key(seek_key, key.nbytes, &format!("{ctx}@disk"))?;
            if key.class_name.starts_with("TDirectory")
                && key.nbytes >= key.key_len + key.obj_len
                && key.obj_len >= 22
            {
                subdirectories.push(key.seek_key + key.key_len);
            }
        }
        Ok(subdirectories)
    }
}

/// Pure-Rust pre-open ROOT binary header validator (`EXT-35`, `WS-15`).
///
/// Parses the ROOT file header (`magic == b"root"`, `fVersion`, `fBEGIN`, `fEND`, `fSeekInfo`,
/// `fNbytesInfo`), the top `TDirectory` header at `fBEGIN + fNbytesName` (`fNbytesKeys`,
/// `fSeekKeys`), the `TStreamerInfo` key header at `fSeekInfo`, and every key in the top-level
/// (and uncompressed subdirectory) key lists before `hep_root::RootFile::open` is called.
/// Distinguishes genuine header corruption (negative counts, spans exceeding file size, or
/// objects exceeding ROOT's 1 GiB `TBuffer` limit) from exceeding the configurable allocation cap
/// (`HEP_COMBINE_MAX_ROOT_ALLOC_BYTES`, default 256 MiB).
pub fn validate_root_file_header(path: &Path) -> Result<(), String> {
    validate_root_file_header_with_cap(path, root_header_alloc_cap_bytes())
}

/// Validate a ROOT binary file header against an explicit per-key/per-read allocation cap `alloc_cap`.
pub fn validate_root_file_header_with_cap(path: &Path, alloc_cap: u64) -> Result<(), String> {
    let file = File::open(path)
        .map_err(|e| format!("failed to open ROOT file {}: {e}", path.display()))?;
    let metadata = file
        .metadata()
        .map_err(|e| format!("failed to stat ROOT file {}: {e}", path.display()))?;
    let file_len = metadata.len();
    if file_len < 64 {
        return Err(format!(
            "corrupted ROOT header: file {} is only {file_len} bytes (< 64-byte ROOT header minimum)",
            path.display()
        ));
    }
    let mut file = UntrustedFile {
        file,
        file_len,
        alloc_cap,
    };

    // The top directory and its uncompressed subdirectories, to a depth of 8.
    let mut visited = HashSet::new();
    let mut pending = vec![(file.check_file_header(path)?, 0)];
    while let Some((offset, depth)) = pending.pop() {
        if depth > 8 || !visited.insert(offset) {
            continue;
        }
        if let Some((seek_keys, nbytes_keys)) = file.check_directory(offset)? {
            let subdirectories = file.check_key_list(seek_keys, nbytes_keys)?;
            pending.extend(subdirectories.into_iter().map(|offset| (offset, depth + 1)));
        }
    }
    Ok(())
}
