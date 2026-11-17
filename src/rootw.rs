//! A small ROOT file writer, so Combine's output files can be made without ROOT: nested directories, TH1F histograms
//! and flat TTrees of numbers (the `limit` tree, the fit trees), uncompressed. Written from the ROOT file format and
//! checked byte for byte against what ROOT writes for the same content (`references/rootw_check.py`), and read back
//! with ROOT and uproot.

use std::path::Path;

const BEGIN: usize = 100;
const BYTECOUNT: u32 = 0x4000_0000;
const CLASS_MASK: u32 = 0x8000_0000;
const NEW_CLASS: u32 = 0xFFFF_FFFF;
const ON_HEAP: u32 = 0x0100_0000;
const NOT_DELETED: u32 = 0x0200_0000;
const MUST_CLEANUP: u32 = 1 << 3;
const IO_FEATURES_CHECKSUM: u32 = 0x1aa1_2f10;

#[derive(Default)]
struct Buf(Vec<u8>);

impl Buf {
    fn u8(&mut self, x: u8) -> &mut Self {
        self.0.push(x);
        self
    }
    fn i16(&mut self, x: i16) -> &mut Self {
        self.0.extend(x.to_be_bytes());
        self
    }
    fn u16(&mut self, x: u16) -> &mut Self {
        self.0.extend(x.to_be_bytes());
        self
    }
    fn i32(&mut self, x: i32) -> &mut Self {
        self.0.extend(x.to_be_bytes());
        self
    }
    fn u32(&mut self, x: u32) -> &mut Self {
        self.0.extend(x.to_be_bytes());
        self
    }
    fn i64(&mut self, x: i64) -> &mut Self {
        self.0.extend(x.to_be_bytes());
        self
    }
    fn f32(&mut self, x: f32) -> &mut Self {
        self.0.extend(x.to_be_bytes());
        self
    }
    fn f64(&mut self, x: f64) -> &mut Self {
        self.0.extend(x.to_be_bytes());
        self
    }
    fn string(&mut self, s: &str) -> &mut Self {
        let b = s.as_bytes();
        if b.len() < 255 {
            self.u8(b.len() as u8);
        } else {
            self.u8(255).i32(b.len() as i32);
        }
        self.0.extend(b);
        self
    }
    fn array_d(&mut self, v: &[f64]) -> &mut Self {
        self.i32(v.len() as i32);
        for x in v {
            self.f64(*x);
        }
        self
    }
    /// A block: its byte count and version, then what `body` writes.
    fn versioned(&mut self, version: u16, body: impl FnOnce(&mut Buf)) -> &mut Self {
        let at = self.0.len();
        self.u32(0).u16(version);
        body(self);
        let n = (self.0.len() - at - 4) as u32;
        self.0[at..at + 4].copy_from_slice(&(n | BYTECOUNT).to_be_bytes());
        self
    }
    fn tobject(&mut self, bits: u32) -> &mut Self {
        self.u16(1).u32(0).u32(bits)
    }
    fn tnamed(&mut self, name: &str, title: &str, bits: u32) -> &mut Self {
        self.versioned(1, |b| {
            b.tobject(bits).string(name).string(title);
        })
    }
    fn io_features(&mut self) -> &mut Self {
        // TIOFeatures: count 7, version 0 with its checksum, no bits
        self.u32(7 | BYTECOUNT).u16(0).u32(IO_FEATURES_CHECKSUM).u8(0)
    }
    fn object_array(&mut self, bits: u32, n: i32, body: impl FnOnce(&mut Buf)) -> &mut Self {
        self.versioned(3, |b| {
            b.tobject(bits).string("").i32(n).i32(0);
            body(b);
        })
    }
}

fn taxis(b: &mut Buf, name: &str, n: i32, lo: f64, hi: f64) {
    b.versioned(10, |b| {
        b.tnamed(name, "", ON_HEAP | NOT_DELETED);
        b.versioned(4, |b| {
            b.i32(510).i16(1).i16(1).i16(42).f32(0.005).f32(0.035).f32(0.03).f32(1.0).f32(0.035).i16(1).i16(42);
        });
        b.i32(n).f64(lo).f64(hi);
        b.array_d(&[]);
        b.i32(0).i32(0).u16(0).u8(0);
        b.string("");
        b.u32(0).u32(0);
    });
}

/// A TH1F with the bins `values` and errors `errors` on [0, n] (`CMS_th1x`, as Combine's shapes directories).
pub fn th1f(name: &str, values: &[f64], errors: &[f64]) -> Vec<u8> {
    let n = values.len();
    let mut b = Buf::default();
    let total: f64 = values.iter().sum();
    let err2: f64 = errors.iter().map(|e| e * e).sum();
    b.versioned(3, |b| {
        b.versioned(8, |b| {
            b.tnamed(name, name, ON_HEAP | NOT_DELETED | MUST_CLEANUP);
            b.versioned(2, |b| {
                b.i16(602).i16(1).i16(1);
            });
            b.versioned(2, |b| {
                b.i16(0).i16(1001);
            });
            b.versioned(2, |b| {
                b.i16(1).i16(1).f32(1.0);
            });
            b.i32(n as i32 + 2);
            taxis(b, "xaxis", n as i32, 0.0, n as f64);
            taxis(b, "yaxis", 1, 0.0, 1.0);
            taxis(b, "zaxis", 1, 0.0, 1.0);
            b.i16(0).i16(1000);
            let (mut sx, mut sx2) = (0.0, 0.0);
            for (k, v) in values.iter().enumerate() {
                let c = k as f64 + 0.5;
                sx += v * c;
                sx2 += v * c * c;
            }
            b.f64(n as f64).f64(total).f64(err2).f64(sx).f64(sx2);
            b.f64(-1111.0).f64(-1111.0).f64(0.0);
            b.array_d(&[]);
            let mut sumw2 = vec![0.0; n + 2];
            for (k, e) in errors.iter().enumerate() {
                sumw2[k + 1] = e * e;
            }
            b.array_d(&sumw2);
            b.string("");
            b.versioned(5, |b| {
                b.tobject(ON_HEAP | NOT_DELETED | (1 << 16)).string("").i32(0);
            });
            b.i32(0).u8(0);
            b.i32(0).i32(2);
        });
        b.i32(n as i32 + 2).f32(0.0);
        for v in values {
            b.f32(*v as f32);
        }
        b.f32(0.0);
    });
    b.0
}

/// One column of a tree.
pub enum Column {
    D(Vec<f64>),
    F(Vec<f32>),
    I(Vec<i32>),
}

impl Column {
    fn len(&self) -> usize {
        match self {
            Column::D(v) => v.len(),
            Column::F(v) => v.len(),
            Column::I(v) => v.len(),
        }
    }
    fn bytes(&self) -> Vec<u8> {
        match self {
            Column::D(v) => v.iter().flat_map(|x| x.to_be_bytes()).collect(),
            Column::F(v) => v.iter().flat_map(|x| x.to_be_bytes()).collect(),
            Column::I(v) => v.iter().flat_map(|x| x.to_be_bytes()).collect(),
        }
    }
    fn leaf(&self) -> (&'static str, char, i32) {
        match self {
            Column::D(_) => ("TLeafD", 'D', 8),
            Column::F(_) => ("TLeafF", 'F', 4),
            Column::I(_) => ("TLeafI", 'I', 4),
        }
    }
}

/// What goes in a directory.
pub enum Node {
    Dir(String, Vec<Node>),
    Hist(String, Vec<u8>),
    Tree(String, Vec<(String, Column)>),
}

const BASKET_ARRAY: usize = 10;

/// The TTree record, given each branch's basket position and size.
fn tree_object(name: &str, branches: &[(String, Column)], baskets: &[(usize, usize)], keylen: usize) -> Vec<u8> {
    let entries = branches.first().map_or(0, |b| b.1.len()) as i64;
    let total: i64 = baskets.iter().map(|b| b.1 as i64).sum();
    let mut b = Buf::default();
    let mut class_at: Vec<(&'static str, usize)> = Vec::new();
    let mut leaf_at: Vec<usize> = Vec::new();
    let tag = |pos: usize| (pos + keylen + 2) as u32;
    b.versioned(20, |b| {
        b.tnamed(name, name, MUST_CLEANUP);
        b.versioned(2, |b| {
            b.i16(602).i16(1).i16(1);
        });
        b.versioned(2, |b| {
            b.i16(0).i16(1001);
        });
        b.versioned(3, |b| {
            b.i16(1).i16(1).f32(1.0);
        });
        b.i64(entries).i64(total).i64(total).i64(0).i64(0).f64(1.0);
        b.i32(0).i32(25).i32(0).i32(1000).i32(0);
        b.i64(1_000_000_000_000).i64(1_000_000_000_000).i64(0).i64(-300_000_000).i64(-30_000_000).i64(1_000_000);
        b.u8(0).u8(0);
        b.io_features();
        b.versioned(3, |b| {
            b.tobject(0x0040_0000).string("").i32(branches.len() as i32).i32(0);
            for (bi, (bname, col)) in branches.iter().enumerate() {
                let (leaf_class, code, size) = col.leaf();
                // the branch: byte count, class tag or reference
                let obj_at = b.0.len();
                b.u32(0);
                match class_at.iter().find(|c| c.0 == "TBranch") {
                    Some(c) => {
                        b.u32(CLASS_MASK | tag(c.1));
                    }
                    None => {
                        class_at.push(("TBranch", b.0.len()));
                        b.u32(NEW_CLASS);
                        b.0.extend(b"TBranch\0");
                    }
                }
                b.versioned(13, |b| {
                    b.tnamed(bname, &format!("{bname}/{code}"), 0x0040_0000);
                    b.versioned(2, |b| {
                        b.i16(0).i16(1001);
                    });
                    b.i32(0).i32(32000).i32(0).i32(1).i64(entries);
                    b.io_features();
                    b.i32(0).i32(BASKET_ARRAY as i32).i32(0).i64(entries).i64(0);
                    b.i64(baskets[bi].1 as i64).i64(baskets[bi].1 as i64);
                    b.object_array(0, 0, |_| {}); // fBranches
                    b.object_array(0, 1, |b| {
                        // fLeaves: the one leaf
                        let at = b.0.len();
                        b.u32(0);
                        leaf_at.push(at);
                        match class_at.iter().find(|c| c.0 == leaf_class) {
                            Some(c) => {
                                b.u32(CLASS_MASK | tag(c.1));
                            }
                            None => {
                                class_at.push((leaf_class, b.0.len()));
                                b.u32(NEW_CLASS);
                                b.0.extend(leaf_class.as_bytes());
                                b.u8(0);
                            }
                        }
                        b.versioned(1, |b| {
                            b.versioned(2, |b| {
                                b.tnamed(bname, bname, 0);
                                b.i32(1).i32(size).i32(0).u8(0).u8(0).u32(0);
                            });
                            match col {
                                Column::D(_) => {
                                    b.f64(0.0).f64(0.0);
                                }
                                Column::F(_) => {
                                    b.f32(0.0).f32(0.0);
                                }
                                Column::I(_) => {
                                    b.i32(0).i32(0);
                                }
                            }
                        });
                        let n = (b.0.len() - at - 4) as u32;
                        b.0[at..at + 4].copy_from_slice(&(n | BYTECOUNT).to_be_bytes());
                    });
                    b.object_array(0, 2, |b| {
                        // fBaskets: empty slots, the basket is on file
                        b.u32(0).u32(0);
                    });
                    b.u8(1);
                    b.i32(baskets[bi].1 as i32);
                    for _ in 1..BASKET_ARRAY {
                        b.i32(0);
                    }
                    b.u8(1).i64(0).i64(entries);
                    for _ in 2..BASKET_ARRAY {
                        b.i64(0);
                    }
                    b.u8(1).i64(baskets[bi].0 as i64);
                    for _ in 1..BASKET_ARRAY {
                        b.i64(0);
                    }
                    b.string("");
                });
                let n = (b.0.len() - obj_at - 4) as u32;
                b.0[obj_at..obj_at + 4].copy_from_slice(&(n | BYTECOUNT).to_be_bytes());
            }
        });
        b.object_array(0, branches.len() as i32, |b| {
            for &at in &leaf_at {
                b.u32(tag(at));
            }
        });
        b.u32(0); // fAliases
        b.i32(0); // fIndexValues
        b.i32(0); // fIndex
        b.u32(0).u32(0).u32(0).u32(0); // fTreeIndex, fFriends, fUserInfo, fBranchRef
    });
    b.0
}

fn datime() -> u32 {
    let secs = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_secs()) as i64;
    let (days, rem) = (secs.div_euclid(86400), secs.rem_euclid(86400));
    let z = days + 719468;
    let era = z.div_euclid(146097);
    let doe = z - era * 146097;
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let day = doy - (153 * mp + 2) / 5 + 1;
    let month = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = yoe + era * 400 + if month <= 2 { 1 } else { 0 };
    (((year - 1995) << 26) | (month << 22) | (day << 17) | ((rem / 3600) << 12) | ((rem % 3600 / 60) << 6) | (rem % 60)) as u32
}

#[allow(clippy::too_many_arguments)]
fn key_header(nbytes: usize, objlen: usize, seek: usize, pdir: usize, class: &str, name: &str, title: &str, dt: u32) -> Vec<u8> {
    let mut b = Buf::default();
    b.i32(nbytes as i32).i16(4).i32(objlen as i32).u32(dt);
    let at = b.0.len();
    b.i16(0).i16(1).i32(seek as i32).i32(pdir as i32).string(class).string(name).string(title);
    let kl = b.0.len() as i16;
    b.0[at..at + 2].copy_from_slice(&kl.to_be_bytes());
    b.0
}

fn key_len(class: &str, name: &str, title: &str) -> usize {
    key_header(0, 0, 0, 0, class, name, title, 0).len()
}

fn dir_record(dt: u32, nbytes_keys: usize, nbytes_name: usize, seek_dir: usize, seek_parent: usize, seek_keys: usize, uuid: &[u8; 16]) -> Vec<u8> {
    let mut b = Buf::default();
    b.i16(5).u32(dt).u32(dt).i32(nbytes_keys as i32).i32(nbytes_name as i32).i32(seek_dir as i32).i32(seek_parent as i32).i32(seek_keys as i32);
    b.u16(1);
    b.0.extend(uuid);
    b.i32(0).i32(0).i32(0);
    b.0
}

fn keys_list(out: &mut Vec<u8>, keys: &[Vec<u8>], class: &str, name: &str, title: &str, pdir: usize, dt: u32) -> (usize, usize) {
    let at = out.len();
    let mut data = Buf::default();
    data.i32(keys.len() as i32);
    for k in keys {
        data.0.extend(k);
    }
    let kl = key_len(class, name, title);
    out.extend(key_header(kl + data.0.len(), data.0.len(), at, pdir, class, name, title, dt));
    out.extend(&data.0);
    (at, out.len() - at)
}

/// A branch's one basket at the end of `out`: (position, size), in ROOT's 64-bit key form.
fn basket(out: &mut Vec<u8>, branch: &str, tree: &str, col: &Column, pdir: usize, dt: u32) -> (usize, usize) {
    let data = col.bytes();
    let at = out.len();
    let mut key = Buf::default();
    let keylen = 34 + 1 + 7 + 1 + branch.len() + 1 + tree.len() + 19;
    let nbytes = keylen + data.len();
    key.i32(nbytes as i32).i16(1004).i32(data.len() as i32).u32(dt).i16(keylen as i16).i16(0).i64(at as i64).i64(pdir as i64);
    key.string("TBasket").string(branch).string(tree);
    key.i16(3).i32(32000).i32(col.leaf().2).i32(col.len() as i32).i32(nbytes as i32).u8(0);
    out.extend(&key.0);
    out.extend(&data);
    (at, nbytes)
}

fn write_nodes(out: &mut Vec<u8>, nodes: &[Node], pdir: usize, dt: u32, uuid: &[u8; 16]) -> Vec<Vec<u8>> {
    let mut keys = Vec::new();
    for node in nodes {
        match node {
            Node::Hist(name, data) => {
                let at = out.len();
                let kl = key_len("TH1F", name, name);
                let h = key_header(kl + data.len(), data.len(), at, pdir, "TH1F", name, name, dt);
                out.extend(&h);
                out.extend(data);
                keys.push(h);
            }
            Node::Tree(name, branches) => {
                let baskets: Vec<(usize, usize)> = branches.iter().map(|(b, c)| basket(out, b, name, c, pdir, dt)).collect();
                let at = out.len();
                let kl = key_len("TTree", name, name);
                let data = tree_object(name, branches, &baskets, kl);
                let h = key_header(kl + data.len(), data.len(), at, pdir, "TTree", name, name, dt);
                out.extend(&h);
                out.extend(&data);
                keys.push(h);
            }
            Node::Dir(name, children) => {
                let kl = key_len("TDirectory", name, "");
                let at = out.len();
                let rec_len = dir_record(0, 0, 0, 0, 0, 0, uuid).len();
                out.resize(at + kl + rec_len, 0);
                let inner = write_nodes(out, children, at, dt, uuid);
                let (seek_keys, nbytes_keys) = keys_list(out, &inner, "TDirectory", name, "", at, dt);
                let h = key_header(kl + rec_len, rec_len, at, pdir, "TDirectory", name, "", dt);
                out[at..at + kl].copy_from_slice(&h);
                out[at + kl..at + kl + rec_len].copy_from_slice(&dir_record(dt, nbytes_keys, kl, at, pdir, seek_keys, uuid));
                keys.push(h);
            }
        }
    }
    keys
}

/// Write a ROOT file holding `nodes`.
pub fn write(path: &Path, nodes: &[Node]) -> Result<(), String> {
    let dt = datime();
    let fname = path.file_name().map(|n| n.to_string_lossy().to_string()).unwrap_or_default();
    let mut uuid = [0u8; 16];
    for (i, b) in uuid.iter_mut().enumerate() {
        *b = (dt.rotate_left(i as u32 * 5) as u8) ^ (i as u8).wrapping_mul(37);
    }
    let mut out = vec![0u8; BEGIN];
    let top_kl = key_len("TFile", &fname, "");
    let mut tn = Buf::default();
    tn.string(&fname).string("");
    let nbytes_name = top_kl + tn.0.len();
    let top_rec = tn.0.len() + dir_record(0, 0, 0, 0, 0, 0, &uuid).len();
    out.resize(BEGIN + top_kl + top_rec, 0);
    let keys = write_nodes(&mut out, nodes, BEGIN, dt, &uuid);
    let (seek_keys, nbytes_keys) = keys_list(&mut out, &keys, "TFile", &fname, "", BEGIN, dt);
    let seek_info = out.len();
    let mut sl = Buf::default();
    sl.versioned(5, |b| {
        b.tobject(ON_HEAP | NOT_DELETED).string("").i32(0);
    });
    let skl = key_len("TList", "StreamerInfo", "Doubly linked list");
    out.extend(key_header(skl + sl.0.len(), sl.0.len(), seek_info, BEGIN, "TList", "StreamerInfo", "Doubly linked list", dt));
    out.extend(&sl.0);
    let nbytes_info = out.len() - seek_info;
    let seek_free = out.len();
    let fkl = key_len("TFile", &fname, "");
    let end = seek_free + fkl + 10;
    out.extend(key_header(fkl + 10, 10, seek_free, BEGIN, "TFile", &fname, "", dt));
    let mut fr = Buf::default();
    fr.i16(1).i32(end as i32).i32(2_000_000_000);
    out.extend(&fr.0);
    let nbytes_free = out.len() - seek_free;
    let th = key_header(top_kl + top_rec, top_rec, BEGIN, 0, "TFile", &fname, "", dt);
    out[BEGIN..BEGIN + top_kl].copy_from_slice(&th);
    let mut rec = tn.0.clone();
    rec.extend(dir_record(dt, nbytes_keys, nbytes_name, BEGIN, 0, seek_keys, &uuid));
    out[BEGIN + top_kl..BEGIN + top_kl + top_rec].copy_from_slice(&rec);
    let mut h = Buf::default();
    h.0.extend(b"root");
    h.i32(62400).i32(BEGIN as i32).i32(end as i32).i32(seek_free as i32).i32(nbytes_free as i32).i32(1).i32(nbytes_name as i32);
    h.u8(4).i32(0).i32(seek_info as i32).i32(nbytes_info as i32).u16(1);
    h.0.extend(uuid);
    out[..h.0.len()].copy_from_slice(&h.0);
    std::fs::write(path, &out).map_err(|e| format!("{}: {e}", path.display()))
}

/// Combine's `limit` tree from its rows: (limit, limitErr, iToy, quantileExpected).
pub fn limit_tree(rows: &[(f64, f64, i32, f32)], mh: f64, seed: i32) -> Node {
    let n = rows.len();
    Node::Tree(
        "limit".into(),
        vec![
            ("limit".into(), Column::D(rows.iter().map(|r| r.0).collect())),
            ("limitErr".into(), Column::D(rows.iter().map(|r| r.1).collect())),
            ("mh".into(), Column::D(vec![mh; n])),
            ("syst".into(), Column::I(vec![1; n])),
            ("iToy".into(), Column::I(rows.iter().map(|r| r.2).collect())),
            ("iSeed".into(), Column::I(vec![seed; n])),
            ("iChannel".into(), Column::I(vec![0; n])),
            ("t_cpu".into(), Column::F(vec![0.0; n])),
            ("t_real".into(), Column::F(vec![0.0; n])),
            ("quantileExpected".into(), Column::F(rows.iter().map(|r| r.3).collect())),
        ],
    )
}
