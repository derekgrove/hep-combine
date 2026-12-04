// External review (reviewer b1a): deterministic mutation fuzzer for the binary RooWorkspace decoder.
//
// Only the pub API of combine_fit and hep_root is used (no private function is copied).
//
// Layers:
//   L1  raw fixture file bytes                         -> combine_fit::workspace::read_rooworkspace(path, ws)
//   L2  "uncompressed twin" of the fixture file: the RooWorkspace / TTree / TStreamerInfo records are
//       re-serialised uncompressed and appended, the key list and the header are re-pointed
//                                                      -> read_rooworkspace(path, ws)
//   L3  decompressed RooWorkspace key payload          -> parse_rooworkspace_bytes(infos, bytes, origin)
//   L4  decompressed TStreamerInfo TList payload       -> hep_root parse_streamer_infos(mutant) then
//                                                         parse_rooworkspace_bytes(infos', pristine ws bytes, origin)
//
// Process model: `driver` spawns one `worker` process per (layer, target). The worker runs every input on a
// runner thread under catch_unwind with a 2 s wall-clock watchdog and a counting global allocator that refuses any
// single request above 512 MiB (and any request that would take the live heap above 3 GiB). A refused allocation
// aborts the worker (Rust's alloc-error handler), a stack overflow kills it with a signal, a hang makes it exit: in
// each case the driver records the input index and restarts the worker at the next index.
//
// Usage:
//   ext_b1a_fuzz driver <fixtures_dir> <out_dir> [--jobs N] [--random N] [--seed S] [--layers L1,L2,L3,L4]
//                       [--no-sweep] [--only <substring>]
//   ext_b1a_fuzz replay <layer> <fixture.root> <ws|-> <seed> <index> <tmpdir> [--dump <file>]
//   ext_b1a_fuzz plan   <layer> <fixture.root> <ws|-> <tmpdir>
//   ext_b1a_fuzz twin   <fixture.root> <out.root>

use std::alloc::{GlobalAlloc, Layout, System};
use std::collections::{BTreeMap, HashMap, VecDeque};
use std::io::{BufRead, BufReader, Write};
use std::panic::{self, AssertUnwindSafe};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::mpsc;
use std::sync::Mutex;
use std::time::{Duration, Instant};

use combine_fit::workspace::{parse_rooworkspace_bytes, read_rooworkspace, RooWorkspaceGraph};
use hep_root::cursor::Cursor;
use hep_root::file::{parse_key, RootFile};
use hep_root::source::MemorySource;
use hep_root::streamer_info::{parse_streamer_infos, StreamerInfo};

// ---------------------------------------------------------------------------------------------------------------
// Counting allocator

const GIANT: usize = 512 << 20;
const LIVE_CAP: usize = 3 << 30;

static TRACE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
thread_local! {
    static IN_TRACE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// In replay mode: print the call stack of a refused request (the capture allocates, hence the re-entrancy guard).
fn trace_refusal(size: usize) {
    if !TRACE.load(Ordering::Relaxed) {
        return;
    }
    let entered = IN_TRACE.with(|f| f.replace(true));
    if entered {
        return;
    }
    let bt = std::backtrace::Backtrace::force_capture();
    eprintln!("=== refused allocation of {size} bytes; call stack:\n{bt}");
    IN_TRACE.with(|f| f.set(false));
}

static LIVE: AtomicUsize = AtomicUsize::new(0);
static PEAK: AtomicUsize = AtomicUsize::new(0);
static BIGGEST: AtomicUsize = AtomicUsize::new(0);

extern "C" {
    fn write(fd: i32, buf: *const u8, count: usize) -> isize;
}

/// Write "<tag> <size>\n" to fd 1 without allocating.
fn raw_report(tag: u8, size: usize) {
    let mut buf = [0u8; 48];
    let mut digits = [0u8; 24];
    let mut n = size;
    let mut d = 0;
    loop {
        digits[d] = b'0' + (n % 10) as u8;
        d += 1;
        n /= 10;
        if n == 0 {
            break;
        }
    }
    buf[0] = tag;
    buf[1] = b' ';
    let mut at = 2;
    while d > 0 {
        d -= 1;
        buf[at] = digits[d];
        at += 1;
    }
    buf[at] = b'\n';
    at += 1;
    unsafe {
        write(1, buf.as_ptr(), at);
    }
}

struct Counting;

impl Counting {
    #[inline]
    fn admit(size: usize) -> bool {
        if size > GIANT {
            raw_report(b'G', size);
            trace_refusal(size);
            return false;
        }
        let live = LIVE.fetch_add(size, Ordering::Relaxed) + size;
        if live > LIVE_CAP {
            LIVE.fetch_sub(size, Ordering::Relaxed);
            raw_report(b'L', size);
            return false;
        }
        PEAK.fetch_max(live, Ordering::Relaxed);
        BIGGEST.fetch_max(size, Ordering::Relaxed);
        true
    }
}

unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, l: Layout) -> *mut u8 {
        if !Self::admit(l.size()) {
            return std::ptr::null_mut();
        }
        let p = System.alloc(l);
        if p.is_null() {
            LIVE.fetch_sub(l.size(), Ordering::Relaxed);
        }
        p
    }
    unsafe fn alloc_zeroed(&self, l: Layout) -> *mut u8 {
        if !Self::admit(l.size()) {
            return std::ptr::null_mut();
        }
        let p = System.alloc_zeroed(l);
        if p.is_null() {
            LIVE.fetch_sub(l.size(), Ordering::Relaxed);
        }
        p
    }
    unsafe fn dealloc(&self, p: *mut u8, l: Layout) {
        LIVE.fetch_sub(l.size(), Ordering::Relaxed);
        System.dealloc(p, l)
    }
    unsafe fn realloc(&self, p: *mut u8, l: Layout, new_size: usize) -> *mut u8 {
        if new_size > GIANT {
            raw_report(b'G', new_size);
            trace_refusal(new_size);
            return std::ptr::null_mut();
        }
        if new_size > l.size() {
            let delta = new_size - l.size();
            let live = LIVE.fetch_add(delta, Ordering::Relaxed) + delta;
            if live > LIVE_CAP {
                LIVE.fetch_sub(delta, Ordering::Relaxed);
                raw_report(b'L', new_size);
                return std::ptr::null_mut();
            }
            PEAK.fetch_max(live, Ordering::Relaxed);
            BIGGEST.fetch_max(new_size, Ordering::Relaxed);
        } else {
            LIVE.fetch_sub(l.size() - new_size, Ordering::Relaxed);
        }
        let q = System.realloc(p, l, new_size);
        if q.is_null() {
            if new_size > l.size() {
                LIVE.fetch_sub(new_size - l.size(), Ordering::Relaxed);
            } else {
                LIVE.fetch_add(l.size() - new_size, Ordering::Relaxed);
            }
        }
        q
    }
}

#[global_allocator]
static ALLOC: Counting = Counting;

// ---------------------------------------------------------------------------------------------------------------
// PRNG (splitmix64)

struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Self {
        Rng(seed)
    }
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    fn below(&mut self, n: usize) -> usize {
        if n == 0 {
            0
        } else {
            (self.next() % n as u64) as usize
        }
    }
}

fn mix(seed: u64, tag: &str, index: u64) -> u64 {
    let mut h = seed ^ 0xcbf2_9ce4_8422_2325;
    for b in tag.bytes() {
        h ^= b as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01B3);
    }
    let mut r = Rng::new(h ^ index.wrapping_mul(0xD6E8_FEB8_6659_FD93));
    r.next()
}

// ---------------------------------------------------------------------------------------------------------------
// Targets

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Layer {
    L1,
    L2,
    L3,
    L4,
}

impl Layer {
    fn parse(s: &str) -> Layer {
        match s {
            "L1" => Layer::L1,
            "L2" => Layer::L2,
            "L3" => Layer::L3,
            "L4" => Layer::L4,
            other => panic!("unknown layer {other}"),
        }
    }
    fn name(self) -> &'static str {
        match self {
            Layer::L1 => "L1",
            Layer::L2 => "L2",
            Layer::L3 => "L3",
            Layer::L4 => "L4",
        }
    }
}

enum Ctx {
    File { tmp: PathBuf, ws: Option<String> },
    Buf { infos: Vec<StreamerInfo>, origin: u64 },
    InfoBuf { info_origin: u64, ws_bytes: Vec<u8>, ws_origin: u64 },
}

struct Target {
    tag: String,
    base: Vec<u8>,
    /// Byte ranges of `base` that mutations address (all of it, except the dead compressed records of a twin).
    live: Vec<(usize, usize)>,
    ctx: Ctx,
}

fn be32(b: &[u8], at: usize) -> u32 {
    u32::from_be_bytes([b[at], b[at + 1], b[at + 2], b[at + 3]])
}

fn put32(b: &mut [u8], at: usize, v: u32) {
    b[at..at + 4].copy_from_slice(&v.to_be_bytes());
}

/// The fixture with its RooWorkspace, TTree and TStreamerInfo records re-serialised uncompressed and appended; the
/// top key list and the file header are re-pointed in place. Returns the twin and its live byte ranges.
fn build_twin(orig: &[u8]) -> Result<(Vec<u8>, Vec<(usize, usize)>), String> {
    let file = RootFile::open(MemorySource(orig.to_vec())).map_err(|e| e.to_string())?;
    let header = file.header().clone();
    let dir = file.directory().clone();
    if header.large() || dir.version > 1000 {
        return Err("twin builder handles small (32-bit seek) files only".into());
    }
    let mut out = orig.to_vec();
    let mut dead: Vec<(usize, usize)> = Vec::new();

    // Key list entries: find each entry's offset inside the list.
    let list_at = dir.seek_keys as usize;
    let list = &orig[list_at..list_at + dir.nbytes_keys as usize];
    let mut c = Cursor::new(list, 0);
    let list_key = parse_key(&mut c).map_err(|e| e.to_string())?;
    c.seek(list_key.key_len as usize).map_err(|e| e.to_string())?;
    let n = c.u32().map_err(|e| e.to_string())?;
    for _ in 0..n {
        let entry_at = list_at + c.pos();
        let key = parse_key(&mut c).map_err(|e| e.to_string())?;
        if key.version > 1000 {
            return Err("big key".into());
        }
        if !(key.class_name == "RooWorkspace" || key.class_name == "TTree") || !key.compressed() {
            continue;
        }
        let (object, _) = file.read_object(&key).map_err(|e| e.to_string())?;
        let old_at = key.seek_key as usize;
        let new_at = out.len();
        let mut head = orig[old_at..old_at + key.key_len as usize].to_vec();
        let nbytes = key.key_len as u32 + object.len() as u32;
        put32(&mut head, 0, nbytes);
        put32(&mut head, 18, new_at as u32);
        out.extend_from_slice(&head);
        out.extend_from_slice(&object);
        // re-point the list entry
        put32(&mut out, entry_at, nbytes);
        put32(&mut out, entry_at + 18, new_at as u32);
        dead.push((old_at, old_at + key.nbytes as usize));
    }

    // Streamer info record.
    if header.seek_info != 0 && header.nbytes_info != 0 {
        let old_at = header.seek_info as usize;
        let raw = &orig[old_at..old_at + header.nbytes_info as usize];
        let key = parse_key(&mut Cursor::new(raw, 0)).map_err(|e| e.to_string())?;
        if key.compressed() {
            let (object, _) = file.read_object(&key).map_err(|e| e.to_string())?;
            let new_at = out.len();
            let mut head = raw[..key.key_len as usize].to_vec();
            let nbytes = key.key_len as u32 + object.len() as u32;
            put32(&mut head, 0, nbytes);
            put32(&mut head, 18, new_at as u32);
            out.extend_from_slice(&head);
            out.extend_from_slice(&object);
            put32(&mut out, 37, new_at as u32); // fSeekInfo
            put32(&mut out, 41, nbytes); // fNbytesInfo
            dead.push((old_at, old_at + header.nbytes_info as usize));
        }
    }
    let end = out.len() as u32;
    put32(&mut out, 12, end); // fEND

    dead.sort();
    let mut live = Vec::new();
    let mut at = 0usize;
    for (a, b) in dead {
        if a > at {
            live.push((at, a));
        }
        at = at.max(b);
    }
    if at < out.len() {
        live.push((at, out.len()));
    }
    Ok((out, live))
}

fn ws_arg(ws: &str) -> Option<String> {
    if ws == "-" {
        None
    } else {
        Some(ws.to_string())
    }
}

fn make_target(layer: Layer, fixture: &Path, ws: &str, tmpdir: &Path) -> Target {
    let orig = std::fs::read(fixture).expect("read fixture");
    let stem = fixture.file_stem().unwrap().to_string_lossy().to_string();
    let tag = format!("{}_{}_{}", layer.name(), stem, if ws == "-" { "auto" } else { ws });
    let tmp = tmpdir.join(format!("{tag}.{}.root", std::process::id()));
    let open = || RootFile::open(MemorySource(orig.clone())).expect("open fixture");
    let ws_key_name = |file: &RootFile<MemorySource>| -> String {
        match ws_arg(ws) {
            Some(n) => n,
            None => file.keys().iter().find(|k| k.class_name == "RooWorkspace").expect("a workspace").name.clone(),
        }
    };
    match layer {
        Layer::L1 => {
            let live = vec![(0, orig.len())];
            Target { tag, base: orig, live, ctx: Ctx::File { tmp, ws: ws_arg(ws) } }
        }
        Layer::L2 => {
            let (twin, live) = build_twin(&orig).expect("twin");
            Target { tag, base: twin, live, ctx: Ctx::File { tmp, ws: ws_arg(ws) } }
        }
        Layer::L3 => {
            let file = open();
            let infos = file.streamer_infos().expect("infos");
            let key = file.key_at(&ws_key_name(&file)).expect("ws key");
            let (bytes, origin) = file.read_object(&key).expect("ws object");
            let live = vec![(0, bytes.len())];
            Target { tag, base: bytes, live, ctx: Ctx::Buf { infos, origin } }
        }
        Layer::L4 => {
            let file = open();
            let key = file.key_at(&ws_key_name(&file)).expect("ws key");
            let (ws_bytes, ws_origin) = file.read_object(&key).expect("ws object");
            let h = file.header().clone();
            let raw = file.read(h.seek_info, h.nbytes_info as usize).expect("info raw");
            let ikey = parse_key(&mut Cursor::new(&raw, 0)).expect("info key");
            let (info_obj, info_origin) = file.read_object(&ikey).expect("info object");
            let live = vec![(0, info_obj.len())];
            Target { tag, base: info_obj, live, ctx: Ctx::InfoBuf { info_origin, ws_bytes, ws_origin } }
        }
    }
}

fn run_input(ctx: &Ctx, bytes: &[u8]) -> Result<RooWorkspaceGraph, String> {
    match ctx {
        Ctx::File { tmp, ws } => {
            std::fs::write(tmp, bytes).map_err(|e| format!("HARNESS write: {e}"))?;
            read_rooworkspace(tmp, ws.as_deref())
        }
        Ctx::Buf { infos, origin } => parse_rooworkspace_bytes(infos, bytes, *origin),
        Ctx::InfoBuf { info_origin, ws_bytes, ws_origin } => {
            let infos = parse_streamer_infos(bytes, *info_origin).map_err(|e| format!("INFOS: {e}"))?;
            parse_rooworkspace_bytes(&infos, ws_bytes, *ws_origin)
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------
// Mutations

const SWEEP: [u32; 4] = [0x7FFF_FFFF, 0xFFFF_FFFF, 0x4000_0000, 0x8000_0000];
const EXTRA32: [u32; 16] = [
    0x0000_0000, 0x0000_0001, 0x7FFF_FFFE, 0x3FFF_FFFF, 0x4000_0001, 0x4000_0002, 0xBFFF_FFFF, 0xC000_0000,
    0x8000_0001, 0x00FF_FFFF, 0x0000_FFFF, 0x0001_0000, 0x7FFF_0000, 0xFFFF_0000, 0x4000_FFFF, 0x0100_0000,
];
const FILL: [u8; 4] = [0x00, 0xFF, 0x7F, 0x80];
const INT16: [u16; 6] = [0x7FFF, 0xFFFF, 0x8000, 0x4000, 0x0000, 0x0001];

struct Plan {
    n_trunc: u64,
    n_random: u64,
    n_sweep: u64,
}

impl Plan {
    fn total(&self) -> u64 {
        self.n_trunc + self.n_random + self.n_sweep
    }
}

fn live_len(live: &[(usize, usize)]) -> usize {
    live.iter().map(|(a, b)| b - a).sum()
}

/// The `k`-th live byte's offset in the base.
fn live_at(live: &[(usize, usize)], mut k: usize) -> usize {
    for (a, b) in live {
        if k < b - a {
            return a + k;
        }
        k -= b - a;
    }
    live.last().map_or(0, |(_, b)| b.saturating_sub(1))
}

fn make_plan(t: &Target, n_random: u64, sweep: bool) -> Plan {
    let n_trunc = (t.base.len() as u64).div_ceil(64);
    let n_sweep = if sweep { 4 * live_len(&t.live).saturating_sub(3) as u64 } else { 0 };
    Plan { n_trunc, n_random, n_sweep }
}

fn mutate(t: &Target, plan: &Plan, seed: u64, index: u64) -> (Vec<u8>, String) {
    let base = &t.base;
    let len = base.len();
    if index < plan.n_trunc {
        let keep = (index as usize) * 64;
        return (base[..keep.min(len)].to_vec(), format!("trunc={keep}"));
    }
    if index >= plan.n_trunc + plan.n_random {
        let k = (index - plan.n_trunc - plan.n_random) as usize;
        let off = live_at(&t.live, k / 4);
        let v = SWEEP[k % 4];
        let mut out = base.clone();
        if off + 4 <= len {
            put32(&mut out, off, v);
        }
        return (out, format!("sweep32@{off}={v:#010x}"));
    }
    let mut r = Rng::new(mix(seed, &t.tag, index));
    let nlive = live_len(&t.live);
    let pick = |r: &mut Rng| live_at(&t.live, r.below(nlive));
    let mut out = base.clone();
    let op = r.below(100);
    let desc;
    if op < 18 {
        // single-byte flip
        let off = pick(&mut r);
        let x = if r.below(2) == 0 { 1u8 << r.below(8) } else { (r.below(255) + 1) as u8 };
        out[off] ^= x;
        desc = format!("flip@{off}^{x:#04x}");
    } else if op < 40 {
        // multi-byte overwrite with a fill byte
        let off = pick(&mut r);
        let n = 1 + r.below(8);
        let v = FILL[r.below(4)];
        for b in out.iter_mut().skip(off).take(n) {
            *b = v;
        }
        desc = format!("fill@{off}+{n}={v:#04x}");
    } else if op < 68 {
        // interesting 32-bit big-endian value, aligned or unaligned
        let mut off = pick(&mut r);
        let aligned = r.below(2) == 0;
        if aligned {
            off &= !3;
        }
        let v = if r.below(10) < 6 { SWEEP[r.below(4)] } else { EXTRA32[r.below(EXTRA32.len())] };
        if off + 4 <= len {
            put32(&mut out, off, v);
        }
        desc = format!("u32@{off}={v:#010x}{}", if aligned { " aligned" } else { "" });
    } else if op < 78 {
        // arithmetic on a big-endian 32-bit / 16-bit / 8-bit field
        let off = pick(&mut r);
        let delta = (1 + r.below(16)) as u32;
        let neg = r.below(2) == 0;
        match r.below(3) {
            0 if off + 4 <= len => {
                let v = be32(&out, off);
                let w = if neg { v.wrapping_sub(delta) } else { v.wrapping_add(delta) };
                put32(&mut out, off, w);
                desc = format!("arith32@{off}{}{delta}", if neg { "-" } else { "+" });
            }
            1 if off + 2 <= len => {
                let v = u16::from_be_bytes([out[off], out[off + 1]]);
                let w = if neg { v.wrapping_sub(delta as u16) } else { v.wrapping_add(delta as u16) };
                out[off..off + 2].copy_from_slice(&w.to_be_bytes());
                desc = format!("arith16@{off}{}{delta}", if neg { "-" } else { "+" });
            }
            _ => {
                let v = out[off];
                out[off] = if neg { v.wrapping_sub(delta as u8) } else { v.wrapping_add(delta as u8) };
                desc = format!("arith8@{off}{}{delta}", if neg { "-" } else { "+" });
            }
        }
    } else if op < 85 {
        // chunk duplication (insertion of a copy)
        let a = pick(&mut r);
        let n = (1 + r.below(256)).min(len - a);
        let b = pick(&mut r);
        let chunk = base[a..a + n].to_vec();
        out.splice(b..b, chunk);
        desc = format!("dup[{a}+{n}]->ins@{b}");
    } else if op < 91 {
        // splice (overwrite with a chunk from elsewhere)
        let a = pick(&mut r);
        let n = (1 + r.below(256)).min(len - a);
        let b = pick(&mut r);
        let n = n.min(len - b);
        let chunk = base[a..a + n].to_vec();
        out[b..b + n].copy_from_slice(&chunk);
        desc = format!("splice[{a}+{n}]->over@{b}");
    } else if op < 95 {
        // chunk deletion
        let a = pick(&mut r);
        let n = (1 + r.below(64)).min(len - a);
        out.drain(a..a + n);
        desc = format!("del[{a}+{n}]");
    } else {
        // interesting 16-bit / 8-bit value
        let off = pick(&mut r);
        if r.below(2) == 0 && off + 2 <= len {
            let v = INT16[r.below(INT16.len())];
            out[off..off + 2].copy_from_slice(&v.to_be_bytes());
            desc = format!("u16@{off}={v:#06x}");
        } else {
            let v = [0u8, 1, 0x7f, 0x80, 0xff, 0x40, 0xfe][r.below(7)];
            out[off] = v;
            desc = format!("u8@{off}={v:#04x}");
        }
    }
    (out, desc)
}

// ---------------------------------------------------------------------------------------------------------------
// Graph comparison

fn dbg<T: std::fmt::Debug>(v: &T, limit: usize) -> String {
    let mut s = format!("{v:?}");
    if s.len() > limit {
        let mut cut = limit;
        while !s.is_char_boundary(cut) {
            cut -= 1;
        }
        s.truncate(cut);
        s.push('~');
    }
    s.replace(['\n', '\t'], " ")
}

fn diff_map<V: std::fmt::Debug>(
    name: &str,
    a: &BTreeMap<String, V>,
    b: &BTreeMap<String, V>,
    out: &mut Vec<String>,
    structural: &mut bool,
) {
    let removed: Vec<&String> = a.keys().filter(|k| !b.contains_key(*k)).collect();
    let added: Vec<&String> = b.keys().filter(|k| !a.contains_key(*k)).collect();
    let changed: Vec<&String> =
        a.iter().filter(|(k, v)| b.get(*k).is_some_and(|w| format!("{v:?}") != format!("{w:?}"))).map(|(k, _)| k).collect();
    if removed.is_empty() && added.is_empty() && changed.is_empty() {
        return;
    }
    if !removed.is_empty() || !added.is_empty() {
        *structural = true;
    }
    let mut s = format!("{name}: -{} +{} ~{}", removed.len(), added.len(), changed.len());
    if let Some(k) = removed.first() {
        s.push_str(&format!(" removed[{}]", dbg(k, 40)));
    }
    if let Some(k) = added.first() {
        s.push_str(&format!(" added[{}]", dbg(k, 40)));
    }
    if let Some(k) = changed.first() {
        s.push_str(&format!(" changed[{}]: {} => {}", dbg(k, 40), dbg(&a[*k], 150), dbg(&b[*k], 150)));
    }
    out.push(s);
}

/// (is structural, description) of the difference between two graphs; `None` when they are the same.
fn diff_graph(a: &RooWorkspaceGraph, b: &RooWorkspaceGraph) -> Option<(bool, String)> {
    if a == b {
        return None;
    }
    let mut out = Vec::new();
    let mut structural = false;
    if a.name != b.name {
        out.push(format!("name: {} => {}", dbg(&a.name, 40), dbg(&b.name, 40)));
    }
    if a.title != b.title {
        out.push(format!("title: {} => {}", dbg(&a.title, 40), dbg(&b.title, 40)));
    }
    diff_map("variables", &a.variables, &b.variables, &mut out, &mut structural);
    diff_map("categories", &a.categories, &b.categories, &mut out, &mut structural);
    diff_map("formulas", &a.formulas, &b.formulas, &mut out, &mut structural);
    diff_map("pdfs", &a.pdfs, &b.pdfs, &mut out, &mut structural);
    diff_map("functions", &a.functions, &b.functions, &mut out, &mut structural);
    diff_map("datasets", &a.datasets, &b.datasets, &mut out, &mut structural);
    diff_map("data_hists", &a.data_hists, &b.data_hists, &mut out, &mut structural);
    diff_map("snapshots", &a.snapshots, &b.snapshots, &mut out, &mut structural);
    diff_map("named_sets", &a.named_sets, &b.named_sets, &mut out, &mut structural);
    if format!("{:?}", a.model_configs) != format!("{:?}", b.model_configs) {
        if a.model_configs.len() != b.model_configs.len() {
            structural = true;
        }
        out.push(format!("model_configs: {} => {}", dbg(&a.model_configs, 150), dbg(&b.model_configs, 150)));
    }
    if a.discrete_params != b.discrete_params {
        out.push(format!("discrete_params: {} => {}", dbg(&a.discrete_params, 80), dbg(&b.discrete_params, 80)));
    }
    if out.is_empty() {
        // PartialEq differs only through NaN != NaN
        return None;
    }
    Some((structural, out.join(" ; ")))
}

// ---------------------------------------------------------------------------------------------------------------
// Worker

static PANICS: Mutex<Vec<String>> = Mutex::new(Vec::new());

fn install_hook() {
    panic::set_hook(Box::new(|info| {
        let loc = info.location().map_or("?".to_string(), |l| format!("{}:{}:{}", l.file(), l.line(), l.column()));
        let msg = if let Some(s) = info.payload().downcast_ref::<&str>() {
            (*s).to_string()
        } else if let Some(s) = info.payload().downcast_ref::<String>() {
            s.clone()
        } else {
            "<non-string payload>".to_string()
        };
        let thread = std::thread::current().name().unwrap_or("?").to_string();
        if let Ok(mut p) = PANICS.lock() {
            p.push(format!("{loc} || {} || thread={thread}", msg.replace('\n', " ")));
        }
    }));
}

fn short_path(s: &str) -> String {
    // strip the absolute prefixes of the snapshot and of the cargo registry
    let mut out = s.to_string();
    for marker in ["/scratchpad/snap/", "/index.crates.io-1949cf8c6b5b557f/", "/rustc/"] {
        if let Some(i) = out.find(marker) {
            let start = out[..i].rfind(' ').map_or(0, |j| j + 1);
            out.replace_range(start..i + marker.len(), "");
        }
    }
    out
}

/// Error text with digits, hex and quoted names replaced, for grouping.
fn category(msg: &str) -> String {
    let mut out = String::with_capacity(msg.len().min(120));
    let mut last_hash = false;
    for ch in msg.chars() {
        if out.len() >= 110 {
            out.push('~');
            break;
        }
        if ch.is_ascii_digit() {
            if !last_hash {
                out.push('#');
                last_hash = true;
            }
        } else {
            last_hash = false;
            out.push(if ch == '\n' || ch == '\t' { ' ' } else { ch });
        }
    }
    out
}

enum Outcome {
    Graph(Box<RooWorkspaceGraph>),
    Err(String),
    Panic,
}

struct Done {
    outcome: Outcome,
    micros: u128,
    peak: usize,
    biggest: usize,
    panics: Vec<String>,
}

fn execute(ctx: &Ctx, bytes: &[u8]) -> Done {
    if let Ok(mut p) = PANICS.lock() {
        p.clear();
    }
    let live0 = LIVE.load(Ordering::Relaxed);
    PEAK.store(live0, Ordering::Relaxed);
    BIGGEST.store(0, Ordering::Relaxed);
    let t0 = Instant::now();
    let res = panic::catch_unwind(AssertUnwindSafe(|| run_input(ctx, bytes)));
    let micros = t0.elapsed().as_micros();
    let peak = PEAK.load(Ordering::Relaxed).saturating_sub(live0);
    let biggest = BIGGEST.load(Ordering::Relaxed);
    let panics = PANICS.lock().map(|p| p.clone()).unwrap_or_default();
    let outcome = match res {
        Ok(Ok(g)) => Outcome::Graph(Box::new(g)),
        Ok(Err(e)) => Outcome::Err(e),
        Err(_) => Outcome::Panic,
    };
    Done { outcome, micros, peak, biggest, panics }
}

fn worker(args: &[String]) {
    // worker <layer> <fixture> <ws|-> <seed> <n_random> <sweep 0|1> <start> <end> <tmpdir>
    let layer = Layer::parse(&args[0]);
    let fixture = PathBuf::from(&args[1]);
    let ws = args[2].clone();
    let seed: u64 = args[3].parse().unwrap();
    let n_random: u64 = args[4].parse().unwrap();
    let sweep = args[5] == "1";
    let start: u64 = args[6].parse().unwrap();
    let end: u64 = args[7].parse().unwrap();
    let tmpdir = PathBuf::from(&args[8]);
    install_hook();
    let target = make_target(layer, &fixture, &ws, &tmpdir);
    let plan = make_plan(&target, n_random, sweep);
    let pristine = execute(&target.ctx, &target.base);
    let pristine_graph = match &pristine.outcome {
        Outcome::Graph(g) => {
            println!("P ok {} us peak={} biggest={}", pristine.micros, pristine.peak, pristine.biggest);
            Some((**g).clone())
        }
        Outcome::Err(e) => {
            println!("P err {} us || {}", pristine.micros, e.replace('\n', " "));
            None
        }
        Outcome::Panic => {
            println!("P panic");
            None
        }
    };
    let pristine_err = match &pristine.outcome {
        Outcome::Err(e) => Some(e.clone()),
        _ => None,
    };
    println!("T {} trunc={} random={} sweep={} base_len={}", plan.total(), plan.n_trunc, plan.n_random, plan.n_sweep, target.base.len());

    let (tx_job, rx_job) = mpsc::channel::<Vec<u8>>();
    let (tx_res, rx_res) = mpsc::channel::<Done>();
    let Target { tag, base, live, ctx } = target;
    let tmp_path: Option<PathBuf> = match &ctx {
        Ctx::File { tmp, .. } => Some(tmp.clone()),
        _ => None,
    };
    let runner_ctx = ctx;
    std::thread::Builder::new()
        .name("b1a-runner".into())
        .spawn(move || {
            for bytes in rx_job {
                let done = execute(&runner_ctx, &bytes);
                if tx_res.send(done).is_err() {
                    break;
                }
            }
        })
        .unwrap();
    // The mutation only needs tag, base and live.
    let shadow = Target { tag, base, live, ctx: Ctx::Buf { infos: Vec::new(), origin: 0 } };
    let mut cats: HashMap<String, usize> = HashMap::new();
    let stop = end.min(plan.total());
    let mut i = start;
    while i < stop {
        let (bytes, desc) = mutate(&shadow, &plan, seed, i);
        println!("B {i}");
        tx_job.send(bytes).unwrap();
        match rx_res.recv_timeout(Duration::from_secs(2)) {
            Err(_) => {
                println!("E {i} h 2000000 0 0 {desc}");
                let _ = std::io::stdout().flush();
                std::process::exit(3);
            }
            Ok(done) => {
                let head = format!("{} {} {}", done.micros, done.peak, done.biggest);
                match done.outcome {
                    Outcome::Graph(g) => match &pristine_graph {
                        Some(p) => match diff_graph(p, &g) {
                            None => println!("E {i} s {head}"),
                            Some((structural, d)) => {
                                println!("E {i} d {head} {} || {desc} || {d}", if structural { "structure" } else { "values" })
                            }
                        },
                        None => println!("E {i} d {head} was-error || {desc} || pristine is an error, mutant decodes"),
                    },
                    Outcome::Err(e) => {
                        if e.contains("panicked unexpectedly") {
                            let loc = done.panics.first().map_or("?".to_string(), |p| short_path(p));
                            println!("E {i} c {head} {desc} || {loc}");
                        } else {
                            let same = pristine_err.as_deref() == Some(e.as_str());
                            let cat = category(&e);
                            let next = cats.len();
                            let id = *cats.entry(cat.clone()).or_insert_with(|| {
                                println!("K {next} {cat}");
                                next
                            });
                            if !done.panics.is_empty() {
                                // a panic was caught somewhere and turned into another error text
                                let loc = short_path(&done.panics[0]);
                                println!("E {i} c {head} {desc} || {loc} || err={}", category(&e));
                            } else {
                                println!("E {i} e {head} {id}{}", if same { " same" } else { "" });
                            }
                        }
                    }
                    Outcome::Panic => {
                        let loc = done.panics.first().map_or("?".to_string(), |p| short_path(p));
                        println!("E {i} p {head} {desc} || {loc}");
                    }
                }
            }
        }
        i += 1;
    }
    println!("F {stop}");
    if let Some(tmp) = &tmp_path {
        let _ = std::fs::remove_file(tmp);
    }
}

// ---------------------------------------------------------------------------------------------------------------
// Driver

#[derive(Default)]
struct Tally {
    total: u64,
    same: u64,
    diff_values: u64,
    diff_structure: u64,
    diff_was_error: u64,
    err: u64,
    err_same_as_pristine: u64,
    contained: u64,
    propagated: u64,
    hang: u64,
    giant: u64,
    live_cap: u64,
    died: u64,
    cats: BTreeMap<String, u64>,
    panic_sites: BTreeMap<String, (u64, u64, String)>,
    giant_sizes: BTreeMap<u64, (u64, u64)>,
    deaths: Vec<String>,
    slowest: (u128, u64),
    biggest_peak: (usize, u64),
    biggest_single: (usize, u64),
    pristine: String,
    plan: String,
    restarts: u64,
}

struct Task {
    layer: Layer,
    fixture: PathBuf,
    ws: String,
    sweep: bool,
}

fn site_of(detail: &str) -> String {
    // detail = "<mutdesc> || <loc> || <msg> || thread=.."
    let parts: Vec<&str> = detail.split(" || ").collect();
    let loc = parts.get(1).copied().unwrap_or("?");
    let msg = parts.get(2).copied().unwrap_or("");
    format!("{loc} :: {}", category(msg))
}

fn run_task(exe: &Path, task: &Task, seed: u64, n_random: u64, out_dir: &Path, tmpdir: &Path) -> (String, Tally) {
    let stem = task.fixture.file_stem().unwrap().to_string_lossy().to_string();
    let tag = format!("{}_{}_{}", task.layer.name(), stem, if task.ws == "-" { "auto" } else { &task.ws });
    let mut log = std::fs::File::create(out_dir.join(format!("{tag}.log"))).unwrap();
    let mut tally = Tally::default();
    let mut start = 0u64;
    let mut total: Option<u64> = None;
    loop {
        let stderr_file = std::fs::OpenOptions::new().create(true).append(true).open(out_dir.join(format!("{tag}.stderr"))).unwrap();
        let mut child = Command::new(exe)
            .arg("worker")
            .arg(task.layer.name())
            .arg(&task.fixture)
            .arg(&task.ws)
            .arg(seed.to_string())
            .arg(n_random.to_string())
            .arg(if task.sweep { "1" } else { "0" })
            .arg(start.to_string())
            .arg(u64::MAX.to_string())
            .arg(tmpdir)
            .stdout(Stdio::piped())
            .stderr(Stdio::from(stderr_file))
            .spawn()
            .expect("spawn worker");
        let reader = BufReader::new(child.stdout.take().unwrap());
        let mut begun: Option<u64> = None;
        let mut ended = true;
        let mut finished = false;
        let mut giant_line: Option<(char, u64)> = None;
        let mut cat_names: HashMap<usize, String> = HashMap::new();
        for line in reader.lines() {
            let Ok(line) = line else { break };
            let mut it = line.splitn(2, ' ');
            let kind = it.next().unwrap_or("");
            let rest = it.next().unwrap_or("");
            match kind {
                "P" => {
                    if tally.pristine.is_empty() {
                        tally.pristine = rest.to_string();
                        writeln!(log, "{line}").unwrap();
                    }
                }
                "T" => {
                    let n: u64 = rest.split(' ').next().unwrap().parse().unwrap();
                    total = Some(n);
                    if tally.plan.is_empty() {
                        tally.plan = rest.to_string();
                        writeln!(log, "{line}").unwrap();
                    }
                }
                "K" => {
                    let mut k = rest.splitn(2, ' ');
                    let id: usize = k.next().unwrap().parse().unwrap();
                    cat_names.insert(id, k.next().unwrap_or("").to_string());
                }
                "B" => {
                    begun = rest.parse().ok();
                    ended = false;
                    giant_line = None;
                }
                "G" | "L" => {
                    giant_line = Some((kind.chars().next().unwrap(), rest.trim().parse().unwrap_or(0)));
                }
                "E" => {
                    ended = true;
                    tally.total += 1;
                    let f: Vec<&str> = rest.splitn(6, ' ').collect();
                    let idx: u64 = f[0].parse().unwrap();
                    let code = f[1];
                    let micros: u128 = f[2].parse().unwrap_or(0);
                    let peak: usize = f[3].parse().unwrap_or(0);
                    let biggest: usize = f[4].parse().unwrap_or(0);
                    let detail = f.get(5).copied().unwrap_or("");
                    if micros > tally.slowest.0 {
                        tally.slowest = (micros, idx);
                    }
                    if peak > tally.biggest_peak.0 {
                        tally.biggest_peak = (peak, idx);
                    }
                    if biggest > tally.biggest_single.0 {
                        tally.biggest_single = (biggest, idx);
                    }
                    match code {
                        "s" => tally.same += 1,
                        "d" => {
                            if detail.starts_with("structure") {
                                tally.diff_structure += 1;
                            } else if detail.starts_with("was-error") {
                                tally.diff_was_error += 1;
                            } else {
                                tally.diff_values += 1;
                            }
                            writeln!(log, "{line}").unwrap();
                        }
                        "e" => {
                            tally.err += 1;
                            let mut d = detail.split(' ');
                            let id: usize = d.next().unwrap_or("0").parse().unwrap_or(0);
                            if d.next() == Some("same") {
                                tally.err_same_as_pristine += 1;
                            }
                            let name = cat_names.get(&id).cloned().unwrap_or_else(|| "?".into());
                            *tally.cats.entry(name).or_insert(0) += 1;
                        }
                        "c" | "p" => {
                            if code == "c" {
                                tally.contained += 1;
                            } else {
                                tally.propagated += 1;
                            }
                            let site = format!("{} {}", if code == "c" { "contained" } else { "PROPAGATED" }, site_of(detail));
                            let e = tally.panic_sites.entry(site).or_insert((0, idx, detail.to_string()));
                            e.0 += 1;
                            writeln!(log, "{line}").unwrap();
                        }
                        "h" => {
                            tally.hang += 1;
                            tally.deaths.push(format!("HANG index={idx} {detail}"));
                            writeln!(log, "{line}").unwrap();
                        }
                        _ => {}
                    }
                }
                "F" => finished = true,
                _ => {}
            }
        }
        let status = child.wait().expect("wait worker");
        if finished {
            break;
        }
        // The worker died or exited early.
        use std::os::unix::process::ExitStatusExt;
        let Some(at) = begun else {
            tally.deaths.push(format!("worker died before its first input: status {status:?}"));
            writeln!(log, "X worker died before first input: {status:?}").unwrap();
            break;
        };
        if !ended {
            tally.total += 1;
            let sig = status.signal();
            let what = match giant_line {
                Some(('G', size)) => {
                    tally.giant += 1;
                    let e = tally.giant_sizes.entry(size).or_insert((0, at));
                    e.0 += 1;
                    format!("GIANT-ALLOC request={size} bytes signal={sig:?}")
                }
                Some((_, size)) => {
                    tally.live_cap += 1;
                    format!("LIVE-HEAP-CAP exceeded (request {size} bytes on top of >3 GiB live) signal={sig:?}")
                }
                None => {
                    tally.died += 1;
                    format!("DIED signal={sig:?} code={:?}", status.code())
                }
            };
            let line = format!("X {at} {what}");
            writeln!(log, "{line}").unwrap();
            tally.deaths.push(line);
        }
        tally.restarts += 1;
        start = at + 1;
        if let Some(n) = total {
            if start >= n {
                break;
            }
        }
    }
    (tag, tally)
}

fn print_tally(tag: &str, t: &Tally, out: &mut dyn Write) {
    writeln!(out, "=== {tag}").unwrap();
    writeln!(out, "  pristine: {}", t.pristine).unwrap();
    writeln!(out, "  plan: {}", t.plan).unwrap();
    writeln!(
        out,
        "  inputs={} ok_same={} ok_diff_values={} ok_diff_structure={} ok_where_pristine_errs={} clean_err={} (same text as pristine: {}) panic_contained={} panic_propagated={} hang={} giant_alloc={} live_cap={} died_other={} worker_restarts={}",
        t.total, t.same, t.diff_values, t.diff_structure, t.diff_was_error, t.err, t.err_same_as_pristine, t.contained, t.propagated, t.hang, t.giant, t.live_cap, t.died, t.restarts
    )
    .unwrap();
    writeln!(out, "  slowest: {} us at index {}; largest heap growth: {} bytes at index {}; largest single allocation admitted: {} bytes at index {}", t.slowest.0, t.slowest.1, t.biggest_peak.0, t.biggest_peak.1, t.biggest_single.0, t.biggest_single.1).unwrap();
    for (site, (n, idx, detail)) in &t.panic_sites {
        writeln!(out, "  PANIC x{n} first index {idx}: {site}\n        first: {detail}").unwrap();
    }
    for (size, (n, idx)) in &t.giant_sizes {
        writeln!(out, "  GIANT x{n} first index {idx}: request of {size} bytes").unwrap();
    }
    for d in t.deaths.iter().filter(|d| !d.contains("GIANT-ALLOC")).take(40) {
        writeln!(out, "  {d}").unwrap();
    }
    let mut cats: Vec<(&String, &u64)> = t.cats.iter().collect();
    cats.sort_by(|a, b| b.1.cmp(a.1));
    writeln!(out, "  error categories: {} distinct; top:", cats.len()).unwrap();
    for (c, n) in cats.iter().take(12) {
        writeln!(out, "     {n:7}  {c}").unwrap();
    }
}

fn driver(args: &[String]) {
    let fixtures = PathBuf::from(&args[0]);
    let out_dir = PathBuf::from(&args[1]);
    std::fs::create_dir_all(&out_dir).unwrap();
    let tmpdir = out_dir.join("tmp");
    std::fs::create_dir_all(&tmpdir).unwrap();
    let mut jobs = 4usize;
    let mut n_random = 24_000u64;
    let mut seed = 0xB1Au64;
    let mut layers = vec![Layer::L1, Layer::L2, Layer::L3, Layer::L4];
    let mut sweep = true;
    let mut only: Option<String> = None;
    let mut i = 2;
    while i < args.len() {
        match args[i].as_str() {
            "--jobs" => {
                jobs = args[i + 1].parse().unwrap();
                i += 1;
            }
            "--random" => {
                n_random = args[i + 1].parse().unwrap();
                i += 1;
            }
            "--seed" => {
                seed = args[i + 1].parse().unwrap();
                i += 1;
            }
            "--layers" => {
                layers = args[i + 1].split(',').map(Layer::parse).collect();
                i += 1;
            }
            "--no-sweep" => sweep = false,
            "--only" => {
                only = Some(args[i + 1].clone());
                i += 1;
            }
            other => panic!("unknown option {other}"),
        }
        i += 1;
    }
    let mut targets: Vec<(PathBuf, String)> = Vec::new();
    let mut names: Vec<PathBuf> = std::fs::read_dir(&fixtures).unwrap().filter_map(|e| e.ok().map(|e| e.path())).filter(|p| p.extension().is_some_and(|e| e == "root")).collect();
    names.sort();
    for p in names {
        let orig = std::fs::read(&p).unwrap();
        let file = RootFile::open(MemorySource(orig)).unwrap();
        let ws: Vec<String> = file.keys().iter().filter(|k| k.class_name == "RooWorkspace").map(|k| k.name.clone()).collect();
        if ws.len() == 1 {
            targets.push((p.clone(), "-".into()));
        } else {
            for w in ws {
                targets.push((p.clone(), w));
            }
        }
    }
    let mut queue: VecDeque<Task> = VecDeque::new();
    for layer in &layers {
        for (p, ws) in &targets {
            let task = Task { layer: *layer, fixture: p.clone(), ws: ws.clone(), sweep };
            let stem = p.file_stem().unwrap().to_string_lossy().to_string();
            let tag = format!("{}_{}_{}", layer.name(), stem, if ws == "-" { "auto" } else { ws });
            if only.as_ref().is_some_and(|o| !o.split(',').any(|part| tag.contains(part))) {
                continue;
            }
            queue.push_back(task);
        }
    }
    let exe = std::env::current_exe().unwrap();
    let queue = Mutex::new(queue);
    let results: Mutex<Vec<(String, Tally)>> = Mutex::new(Vec::new());
    let t0 = Instant::now();
    std::thread::scope(|s| {
        for _ in 0..jobs {
            s.spawn(|| loop {
                let task = queue.lock().unwrap().pop_front();
                let Some(task) = task else { break };
                let (tag, tally) = run_task(&exe, &task, seed, n_random, &out_dir, &tmpdir);
                eprintln!("[{:7.1}s] done {tag}: inputs={}", t0.elapsed().as_secs_f64(), tally.total);
                let mut summary = std::fs::File::create(out_dir.join(format!("{tag}.summary.txt"))).unwrap();
                print_tally(&tag, &tally, &mut summary);
                results.lock().unwrap().push((tag, tally));
            });
        }
    });
    let mut results = results.into_inner().unwrap();
    results.sort_by(|a, b| a.0.cmp(&b.0));
    let stdout = std::io::stdout();
    let mut out = stdout.lock();
    writeln!(out, "seed={seed} random_per_target={n_random} sweep={sweep} wall={:.1}s", t0.elapsed().as_secs_f64()).unwrap();
    let mut grand = [0u64; 12];
    for (tag, t) in &results {
        print_tally(tag, t, &mut out);
        for (k, v) in [t.total, t.same, t.diff_values, t.diff_structure, t.diff_was_error, t.err, t.contained, t.propagated, t.hang, t.giant, t.live_cap, t.died].iter().enumerate() {
            grand[k] += v;
        }
    }
    writeln!(out, "=== GRAND TOTAL inputs={} ok_same={} ok_diff_values={} ok_diff_structure={} ok_where_pristine_errs={} clean_err={} panic_contained={} panic_propagated={} hang={} giant_alloc={} live_cap={} died_other={}", grand[0], grand[1], grand[2], grand[3], grand[4], grand[5], grand[6], grand[7], grand[8], grand[9], grand[10], grand[11]).unwrap();
}

fn replay(args: &[String]) {
    // replay <layer> <fixture> <ws|-> <seed> <index> <tmpdir> [--random N] [--no-sweep] [--dump file]
    let layer = Layer::parse(&args[0]);
    let fixture = PathBuf::from(&args[1]);
    let seed: u64 = args[3].parse().unwrap();
    let index: u64 = args[4].parse().unwrap();
    let tmpdir = PathBuf::from(&args[5]);
    let mut n_random = 24_000u64;
    let mut sweep = true;
    let mut dump: Option<String> = None;
    let mut i = 6;
    while i < args.len() {
        match args[i].as_str() {
            "--random" => {
                n_random = args[i + 1].parse().unwrap();
                i += 1;
            }
            "--no-sweep" => sweep = false,
            "--dump" => {
                dump = Some(args[i + 1].clone());
                i += 1;
            }
            "--trace" => TRACE.store(true, Ordering::Relaxed),
            other => panic!("unknown option {other}"),
        }
        i += 1;
    }
    install_hook();
    let target = make_target(layer, &fixture, &args[2], &tmpdir);
    let plan = make_plan(&target, n_random, sweep);
    let pristine = execute(&target.ctx, &target.base);
    let (bytes, desc) = mutate(&target, &plan, seed, index);
    println!("target={} base_len={} index={index} mutation: {desc}  mutant_len={}", target.tag, target.base.len(), bytes.len());
    if let Some(d) = &dump {
        std::fs::write(d, &bytes).unwrap();
        println!("mutant written to {d}");
    }
    let _ = std::io::stdout().flush();
    let done = execute(&target.ctx, &bytes);
    println!("elapsed={} us heap_growth={} bytes largest_single_alloc={} bytes", done.micros, done.peak, done.biggest);
    for p in &done.panics {
        println!("panic: {}", short_path(p));
    }
    match (&pristine.outcome, &done.outcome) {
        (_, Outcome::Err(e)) => println!("outcome: Err({e})"),
        (_, Outcome::Panic) => println!("outcome: PANIC propagated to the caller"),
        (Outcome::Graph(p), Outcome::Graph(g)) => match diff_graph(p, g) {
            None => println!("outcome: Ok, same graph as pristine"),
            Some((structural, d)) => println!("outcome: Ok, DIFFERENT graph ({}): {d}", if structural { "structure" } else { "values" }),
        },
        (_, Outcome::Graph(_)) => println!("outcome: Ok although the pristine input is an error"),
    }
    if let Ctx::File { tmp, .. } = &target.ctx {
        let _ = std::fs::remove_file(tmp);
    }
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match args.first().map(String::as_str) {
        Some("driver") => driver(&args[1..]),
        Some("worker") => worker(&args[1..]),
        Some("replay") => replay(&args[1..]),
        Some("plan") => {
            let layer = Layer::parse(&args[1]);
            let target = make_target(layer, Path::new(&args[2]), &args[3], Path::new(&args[4]));
            let plan = make_plan(&target, 24_000, true);
            println!("{} base_len={} live={:?} trunc={} random={} sweep={} total={}", target.tag, target.base.len(), target.live, plan.n_trunc, plan.n_random, plan.n_sweep, plan.total());
            install_hook();
            let done = execute(&target.ctx, &target.base);
            match done.outcome {
                Outcome::Graph(_) => println!("pristine: Ok in {} us, heap growth {} bytes", done.micros, done.peak),
                Outcome::Err(e) => println!("pristine: Err({e})"),
                Outcome::Panic => println!("pristine: PANIC"),
            }
            if let Ctx::File { tmp, .. } = &target.ctx {
                let _ = std::fs::remove_file(tmp);
            }
        }
        Some("twin") => {
            let orig = std::fs::read(&args[1]).unwrap();
            let (twin, live) = build_twin(&orig).unwrap();
            std::fs::write(&args[2], &twin).unwrap();
            println!("twin of {} bytes written ({} bytes original); live ranges {live:?}", twin.len(), orig.len());
        }
        _ => eprintln!("usage: ext_b1a_fuzz driver|worker|replay|plan|twin ..."),
    }
}
