//! Pure-Rust SHA-256 hashing (FIPS 180-4) and deterministic run provenance metadata (`REV-UX-05`).
//!
//! Zero external crypto dependencies and 100% `#![forbid(unsafe_code)]`.

use std::collections::BTreeMap;
use std::fs::File;
use std::io::Read;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

use crate::error::CombineError;

/// Initial hash values $H^{(0)}_0 \dots H^{(0)}_7$ (FIPS 180-4 §5.3.3).
const H0: [u32; 8] = [
    0x6a09_e667,
    0xbb67_ae85,
    0x3c6e_f372,
    0xa54f_f53a,
    0x510e_527f,
    0x9b05_688c,
    0x1f83_d9ab,
    0x5be0_cd19,
];

/// Round constants $K_0 \dots K_{63}$ (FIPS 180-4 §4.2.2).
const K: [u32; 64] = [
    0x428a_2f98,
    0x7137_4491,
    0xb5c0_fbcf,
    0xe9b5_dba5,
    0x3956_c25b,
    0x59f1_11f1,
    0x923f_82a4,
    0xab1c_5ed5,
    0xd807_aa98,
    0x1283_5b01,
    0x2431_85be,
    0x550c_7dc3,
    0x72be_5d74,
    0x80de_b1fe,
    0x9bdc_06a7,
    0xc19b_f174,
    0xe49b_69c1,
    0xefbe_4786,
    0x0fc1_9dc6,
    0x240c_a1cc,
    0x2de9_2c6f,
    0x4a74_84aa,
    0x5cb0_a9dc,
    0x76f9_88da,
    0x983e_5152,
    0xa831_c66d,
    0xb003_27c8,
    0xbf59_7fc7,
    0xc6e0_0bf3,
    0xd5a7_9147,
    0x06ca_6351,
    0x1429_2967,
    0x27b7_0a85,
    0x2e1b_2138,
    0x4d2c_6dfc,
    0x5338_0d13,
    0x650a_7354,
    0x766a_0abb,
    0x81c2_c92e,
    0x9272_2c85,
    0xa2bf_e8a1,
    0xa81a_664b,
    0xc24b_8b70,
    0xc76c_51a3,
    0xd192_e819,
    0xd699_0624,
    0xf40e_3585,
    0x106a_a070,
    0x19a4_c116,
    0x1e37_6c08,
    0x2748_774c,
    0x34b0_bcb5,
    0x391c_0cb3,
    0x4ed8_aa4a,
    0x5b9c_ca4f,
    0x682e_6ff3,
    0x748f_82ee,
    0x78a5_636f,
    0x84c8_7814,
    0x8cc7_0208,
    0x90be_fffa,
    0xa450_6ceb,
    0xbef9_a3f7,
    0xc671_78f2,
];

/// Streaming FIPS 180-4 SHA-256 hasher.
#[derive(Debug, Clone)]
pub struct Sha256 {
    state: [u32; 8],
    block: [u8; 64],
    block_len: usize,
    total_bytes: u64,
}

impl Default for Sha256 {
    fn default() -> Self {
        Self::new()
    }
}

impl Sha256 {
    /// Initialize a new SHA-256 hasher state.
    pub fn new() -> Self {
        Self {
            state: H0,
            block: [0u8; 64],
            block_len: 0,
            total_bytes: 0,
        }
    }

    /// Feed arbitrary bytes into the hash state.
    pub fn update(&mut self, mut data: &[u8]) {
        self.total_bytes = self.total_bytes.wrapping_add(data.len() as u64);

        if self.block_len > 0 {
            let take = (64 - self.block_len).min(data.len());
            self.block[self.block_len..self.block_len + take].copy_from_slice(&data[..take]);
            self.block_len += take;
            data = &data[take..];
            if self.block_len == 64 {
                let blk = self.block;
                compress(&mut self.state, &blk);
                self.block_len = 0;
            }
        }

        while data.len() >= 64 {
            let mut blk = [0u8; 64];
            blk.copy_from_slice(&data[..64]);
            compress(&mut self.state, &blk);
            data = &data[64..];
        }

        if !data.is_empty() {
            self.block[..data.len()].copy_from_slice(data);
            self.block_len = data.len();
        }
    }

    /// Finalize the digest and return the 32-byte SHA-256 hash.
    pub fn finalize(mut self) -> [u8; 32] {
        let bit_len = self.total_bytes.wrapping_mul(8);
        self.block[self.block_len] = 0x80;
        self.block_len += 1;

        if self.block_len > 56 {
            for b in &mut self.block[self.block_len..] {
                *b = 0;
            }
            let blk = self.block;
            compress(&mut self.state, &blk);
            self.block = [0u8; 64];
            self.block_len = 0;
        }

        for b in &mut self.block[self.block_len..56] {
            *b = 0;
        }
        self.block[56..64].copy_from_slice(&bit_len.to_be_bytes());
        let blk = self.block;
        compress(&mut self.state, &blk);

        let mut out = [0u8; 32];
        for (i, &word) in self.state.iter().enumerate() {
            out[4 * i..4 * i + 4].copy_from_slice(&word.to_be_bytes());
        }
        out
    }

    /// Finalize the digest and format it as a 64-character lowercase hexadecimal string.
    pub fn finalize_hex(self) -> String {
        encode_hex(&self.finalize())
    }
}

fn compress(state: &mut [u32; 8], block: &[u8; 64]) {
    let mut w = [0u32; 64];
    for (i, chunk) in block.chunks_exact(4).enumerate() {
        w[i] = u32::from_be_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
    }
    for i in 16..64 {
        let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
        let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
        w[i] = w[i - 16]
            .wrapping_add(s0)
            .wrapping_add(w[i - 7])
            .wrapping_add(s1);
    }

    let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = *state;

    for i in 0..64 {
        let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
        let ch = (e & f) ^ ((!e) & g);
        let temp1 = h
            .wrapping_add(s1)
            .wrapping_add(ch)
            .wrapping_add(K[i])
            .wrapping_add(w[i]);
        let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
        let maj = (a & b) ^ (a & c) ^ (b & c);
        let temp2 = s0.wrapping_add(maj);

        h = g;
        g = f;
        f = e;
        e = d.wrapping_add(temp1);
        d = c;
        c = b;
        b = a;
        a = temp1.wrapping_add(temp2);
    }

    state[0] = state[0].wrapping_add(a);
    state[1] = state[1].wrapping_add(b);
    state[2] = state[2].wrapping_add(c);
    state[3] = state[3].wrapping_add(d);
    state[4] = state[4].wrapping_add(e);
    state[5] = state[5].wrapping_add(f);
    state[6] = state[6].wrapping_add(g);
    state[7] = state[7].wrapping_add(h);
}

fn encode_hex(digest: &[u8; 32]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(64);
    for &byte in digest {
        out.push(HEX[(byte >> 4) as usize] as char);
        out.push(HEX[(byte & 0x0f) as usize] as char);
    }
    out
}

/// Compute the 32-byte FIPS 180-4 SHA-256 digest of `data`.
pub fn sha256_bytes(data: &[u8]) -> [u8; 32] {
    let mut hasher = Sha256::new();
    hasher.update(data);
    hasher.finalize()
}

/// Compute the 64-character lowercase hexadecimal SHA-256 digest of `data`.
pub fn sha256_hex(data: &[u8]) -> String {
    encode_hex(&sha256_bytes(data))
}

/// Compute the 64-character lowercase hexadecimal SHA-256 digest of the file at `path` by
/// streaming in fixed-size chunks.
pub fn sha256_file(path: impl AsRef<Path>) -> Result<String, CombineError> {
    let path_ref = path.as_ref();
    let display = path_ref.display().to_string();
    let mut file = File::open(path_ref).map_err(|e| CombineError::io_with_path(&display, e))?;
    let mut hasher = Sha256::new();
    let mut buf = [0u8; 64 * 1024];
    loop {
        let n = file
            .read(&mut buf)
            .map_err(|e| CombineError::io_with_path(&display, e))?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    Ok(hasher.finalize_hex())
}

/// Path and FIPS 180-4 SHA-256 digest for an auxiliary input file (e.g. a ROOT shape template
/// file opened while expanding a datacard).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct InputDigest {
    /// Filesystem path of the hashed input file.
    pub path: String,
    /// Lowercase 64-character FIPS 180-4 SHA-256 digest of the file bytes.
    pub sha256: String,
}

/// Deterministic, self-describing run provenance metadata attached to API and CLI JSON results
/// (`REV-UX-05`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RunProvenance {
    /// Crate identifier (`env!("CARGO_PKG_NAME")`, i.e. `"hep-combine"`).
    pub crate_name: String,
    /// Semantic version of `hep-combine` (`env!("CARGO_PKG_VERSION")`).
    pub crate_version: String,
    /// Logical operation or CLI subcommand that produced this result (e.g. `"fit"`, `"limits"`).
    pub command: String,
    /// Path (or logical name) of the primary input datacard or workspace, when available.
    pub input_path: Option<String>,
    /// Lowercase 64-character FIPS 180-4 SHA-256 digest of the input bytes, when available.
    pub input_sha256: Option<String>,
    /// Digests of all external ROOT shape files opened while expanding a binned datacard (`CLI-15`).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub shape_files: Vec<InputDigest>,
    /// Active CMS Combine quirk policy (`"native"`, `"strict"`, or `"safe"`), when applicable.
    pub quirk_mode: Option<String>,
    /// Deterministic RNG seed used for toys or multi-start fits, when applicable.
    pub seed: Option<u64>,
    /// Additional sorted key-value metadata (e.g. `mass`, `model_kind`, `strategy`).
    pub extra: BTreeMap<String, String>,
}

impl RunProvenance {
    /// Create a provenance stamp for `command` using the compiled crate name and version.
    pub fn new(command: impl Into<String>) -> Self {
        Self {
            crate_name: env!("CARGO_PKG_NAME").to_string(),
            crate_version: env!("CARGO_PKG_VERSION").to_string(),
            command: command.into(),
            input_path: None,
            input_sha256: None,
            shape_files: Vec::new(),
            quirk_mode: Some("native".to_string()),
            seed: None,
            extra: BTreeMap::new(),
        }
    }

    /// Create a provenance stamp for `command` and hash the file at `path` with SHA-256.
    pub fn for_file(
        command: impl Into<String>,
        path: impl AsRef<Path>,
    ) -> Result<Self, CombineError> {
        let p = path.as_ref();
        let digest = sha256_file(p)?;
        let mut prov = Self::new(command);
        prov.input_path = Some(p.display().to_string());
        prov.input_sha256 = Some(digest);
        Ok(prov)
    }

    /// Attach a precomputed input path and SHA-256 digest (e.g. cached on a loaded model).
    pub fn with_input(mut self, path: Option<String>, sha256: Option<String>) -> Self {
        self.input_path = path;
        self.input_sha256 = sha256;
        self
    }

    /// Hash each external shape file path in `paths` with FIPS 180-4 SHA-256 and record them
    /// deterministically (sorted and deduplicated by path) on [`Self::shape_files`] (`CLI-15`).
    pub fn with_shape_files(mut self, paths: &[PathBuf]) -> Result<Self, CombineError> {
        let mut digests = Vec::with_capacity(paths.len());
        for p in paths {
            let sha256 = sha256_file(p)?;
            digests.push(InputDigest {
                path: p.display().to_string(),
                sha256,
            });
        }
        digests.sort_by(|a, b| a.path.cmp(&b.path).then_with(|| a.sha256.cmp(&b.sha256)));
        digests.dedup_by(|a, b| a.path == b.path);
        self.shape_files = digests;
        Ok(self)
    }

    /// Attach precomputed external shape file digests (sorted and deduplicated by path).
    pub fn with_shape_file_digests(mut self, mut digests: Vec<InputDigest>) -> Self {
        digests.sort_by(|a, b| a.path.cmp(&b.path).then_with(|| a.sha256.cmp(&b.sha256)));
        digests.dedup_by(|a, b| a.path == b.path);
        self.shape_files = digests;
        self
    }

    /// Set the active quirk compatibility mode (`"native"`, `"strict"`, or `"safe"`).
    pub fn with_quirk_mode(mut self, mode: impl Into<String>) -> Self {
        self.quirk_mode = Some(mode.into());
        self
    }

    /// Record the RNG seed used for the calculation.
    pub fn with_seed(mut self, seed: u64) -> Self {
        self.seed = Some(seed);
        self
    }

    /// Insert one deterministic extra metadata key-value entry.
    pub fn with_extra(mut self, key: impl Into<String>, value: impl Into<String>) -> Self {
        self.extra.insert(key.into(), value.into());
        self
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sha256_matches_nist_fips_180_4_vectors() {
        assert_eq!(
            sha256_hex(b""),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
        assert_eq!(
            sha256_hex(b"abc"),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
        assert_eq!(
            sha256_hex(b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq"),
            "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1"
        );
        assert_eq!(
            sha256_hex(
                b"abcdefghbcdefghicdefghijdefghijkefghijklfghijklmghijklmnhijklmnoijklmnopjklmnopqklmnopqrlmnopqrsmnopqrstnopqrstu"
            ),
            "cf5b16a778af8380036ce59e7b0492370b249b11e8f07a51afac45037afee9d1"
        );

        // Streaming byte-by-byte update must match one-shot digest identically.
        let msg = b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq";
        let mut h = Sha256::new();
        for chunk in msg.chunks(3) {
            h.update(chunk);
        }
        assert_eq!(h.finalize_hex(), sha256_hex(msg));
    }

    #[test]
    fn provenance_serializes_deterministically() {
        let p = RunProvenance::new("fit")
            .with_input(Some("card.txt".into()), Some(sha256_hex(b"abc")))
            .with_seed(42)
            .with_extra("mass", "125")
            .with_extra("alpha", "1");
        let s1 = serde_json::to_string_pretty(&p).unwrap();
        let s2 = serde_json::to_string_pretty(&p).unwrap();
        assert_eq!(s1, s2);
        let back: RunProvenance = serde_json::from_str(&s1).unwrap();
        assert_eq!(back, p);
        assert_eq!(back.crate_name, "hep-combine");
        assert_eq!(back.crate_version, env!("CARGO_PKG_VERSION"));
        assert!(
            !s1.contains("shape_files"),
            "empty shape_files should be omitted"
        );
    }

    #[test]
    fn provenance_hashes_and_deduplicates_shape_files() {
        let tmp =
            std::env::temp_dir().join(format!("hep_combine_prov_shapes_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(&tmp).unwrap();
        let f_b = tmp.join("b.root");
        let f_a = tmp.join("a.root");
        std::fs::write(&f_b, b"beta_bytes").unwrap();
        std::fs::write(&f_a, b"alpha_bytes").unwrap();

        let p = RunProvenance::new("fit")
            .with_shape_files(&[f_b.clone(), f_a.clone(), f_b.clone()])
            .expect("with_shape_files succeeds");
        assert_eq!(p.shape_files.len(), 2);
        assert_eq!(p.shape_files[0].path, f_a.display().to_string());
        assert_eq!(p.shape_files[0].sha256, sha256_hex(b"alpha_bytes"));
        assert_eq!(p.shape_files[1].path, f_b.display().to_string());
        assert_eq!(p.shape_files[1].sha256, sha256_hex(b"beta_bytes"));

        let s = serde_json::to_string_pretty(&p).unwrap();
        assert!(s.contains("shape_files"));
        let back: RunProvenance = serde_json::from_str(&s).unwrap();
        assert_eq!(back, p);

        let _ = std::fs::remove_dir_all(&tmp);
    }
}
