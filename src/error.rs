//! Structured boundary error type (`CombineError`) for public API, workspace loading, and CLI entry points.
//!
//! Keeps internal engine functions ergonomic while giving Rust callers, JSON consumers, and Python
//! bindings (`bindings/python/`) a stable, typed error classification (`REV-ARCH-06` reduced).

use std::fmt;

use serde::ser::SerializeMap;
use serde::{Serialize, Serializer};

use crate::datacard::DatacardError;

/// Structured error returned by public boundary APIs (`hep_combine::api`, provenance I/O, and
/// Python bindings).
///
/// Marked `#[non_exhaustive]` so additional boundary error categories can be added in minor
/// releases without breaking downstream `match` expressions.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq)]
pub enum CombineError {
    /// Filesystem or stream I/O failure (missing file, permission denied, write error).
    Io {
        /// Associated filesystem path, when known.
        path: Option<String>,
        /// Underlying I/O error message.
        message: String,
    },
    /// Datacard text syntax or semantic error (preserving file/line location from [`DatacardError`]).
    Datacard(DatacardError),
    /// Malformed or unreadable ROOT file, histogram, or binary `RooWorkspace` payload.
    RootData(String),
    /// Requested physics feature, PDF class, or workflow is not supported.
    Unsupported(String),
    /// Caller referenced an unknown parameter, POI, channel, nuisance, group, or workspace key.
    UnknownName {
        /// Category of the missing symbol (e.g. `"parameter"`, `"poi"`, `"nuisance"`, `"channel"`).
        kind: &'static str,
        /// Unrecognized symbol name supplied by the caller.
        name: String,
    },
    /// Numerical failure (non-finite value, non-converged fit, bracketing failure, singular Hessian).
    Numerical(String),
    /// Schema, configuration, JSON/TOML/HS3/pyhf format, or invalid-argument validation failure.
    Schema(String),
    /// Command-line argument parsing or invocation error.
    Cli(String),
    /// Catch-all for internal or unclassified string errors.
    Other(String),
}

impl CombineError {
    /// Stable lowercase machine-readable error kind identifier.
    pub fn kind(&self) -> &'static str {
        match self {
            CombineError::Io { .. } => "io",
            CombineError::Datacard(_) => "datacard",
            CombineError::RootData(_) => "root_data",
            CombineError::Unsupported(_) => "unsupported",
            CombineError::UnknownName { .. } => "unknown_name",
            CombineError::Numerical(_) => "numerical",
            CombineError::Schema(_) => "schema",
            CombineError::Cli(_) => "cli",
            CombineError::Other(_) => "other",
        }
    }

    /// Construct an [`CombineError::Io`] attached to a specific path.
    pub fn io_with_path(path: impl Into<String>, err: impl fmt::Display) -> Self {
        CombineError::Io {
            path: Some(path.into()),
            message: err.to_string(),
        }
    }

    /// Construct an [`CombineError::UnknownName`] for a named entity of `kind`.
    pub fn unknown_name(kind: &'static str, name: impl Into<String>) -> Self {
        CombineError::UnknownName {
            kind,
            name: name.into(),
        }
    }

    /// Best-effort classification of a legacy internal `String` error into a structured boundary
    /// variant.
    ///
    /// Prefer constructing exact variants directly when the error source is typed (e.g.
    /// `std::io::Error`, [`DatacardError`], or explicit validation checks).
    ///
    /// To prevent user filesystem paths or parameter/channel identifiers (such as `toml_cards/`,
    /// `nanoAOD/`, `schemas/`, `singular_region.txt`, or `'resonance'`) from misclassifying
    /// errors (`CLI-16`), quoted identifiers and path-like tokens are masked out before matching
    /// word-bounded diagnostic phrases.
    pub fn classify(message: impl Into<String>) -> Self {
        let msg = message.into();
        let diag = sanitize_for_classification(&msg);

        if has_any_phrase(
            &diag,
            &[
                "no such file",
                "failed to open",
                "cannot open",
                "cannot read",
                "cannot write",
                "cannot create",
                "permission denied",
                "os error 2",
                "is a directory",
            ],
        ) {
            return CombineError::Io {
                path: None,
                message: msg,
            };
        }

        if has_any_phrase(
            &diag,
            &[
                "not supported",
                "unsupported",
                "has no roomultipdf",
                "built without the plots feature",
            ],
        ) {
            return CombineError::Unsupported(msg);
        }

        if has_any_phrase(
            &diag,
            &[
                "unknown parameter",
                "unknown poi",
                "unknown nuisance",
                "unknown channel",
                "unknown group",
                "not found in model",
                "no such parameter",
            ],
        ) {
            let kind = if contains_word_phrase(&diag, "unknown poi") {
                "poi"
            } else if contains_word_phrase(&diag, "unknown nuisance") {
                "nuisance"
            } else if contains_word_phrase(&diag, "unknown channel") {
                "channel"
            } else if contains_word_phrase(&diag, "unknown group") {
                "group"
            } else {
                "parameter"
            };
            let extracted = extract_quoted_name(&msg).unwrap_or_else(|| msg.clone());
            return CombineError::UnknownName {
                kind,
                name: extracted,
            };
        }

        if has_any_phrase(
            &diag,
            &[
                "malformed root",
                "invalid root",
                "corrupt root",
                "unreadable root",
                "root file",
                "rooworkspace",
                "tstreamerinfo",
                "no histogram",
                "invalid histogram",
                "corrupt histogram",
                "malformed histogram",
                "3d histogram",
                "data_obs histogram",
            ],
        ) {
            return CombineError::RootData(msg);
        }

        if has_any_phrase(
            &diag,
            &[
                "invalid json",
                "expected json",
                "invalid toml",
                "toml parse",
                "failed to parse toml",
                "declarative toml",
                "missing or invalid",
                "invalid poi bounds",
                "must be in (0, 1)",
                "must be finite",
                "must be >=",
                "must be > 0",
                "invalid schema",
                "schema error",
                "schema validation",
                "unknown top-level declarative workspace key",
            ],
        ) {
            return CombineError::Schema(msg);
        }

        if has_any_phrase(
            &diag,
            &[
                "nan",
                "non-finite",
                "singular matrix",
                "singular hessian",
                "singular covariance",
                "is singular",
                "near-singular",
                "not converged",
                "did not converge",
                "failed to bracket",
                "bracketing failed",
                "cannot bracket",
                "could not bracket",
                "numerical underflow",
                "hessian inversion",
                "hessian failed",
                "indefinite hessian",
                "non-positive-definite",
            ],
        ) {
            return CombineError::Numerical(msg);
        }

        CombineError::Other(msg)
    }
}

/// Mask out quoted user identifiers (`'...'`, `"..."`) and path-like tokens (containing `/`, `\`,
/// or common file extensions) so user names and paths cannot trigger false classifications.
fn sanitize_for_classification(msg: &str) -> String {
    // Pass 1: replace quoted spans `'...'` and `"..."` with spaces.
    let mut unquoted = String::with_capacity(msg.len());
    let mut quote: Option<char> = None;
    for ch in msg.chars() {
        if let Some(q) = quote {
            if ch == q {
                quote = None;
                unquoted.push(' ');
            }
        } else if ch == '\'' || ch == '"' {
            quote = Some(ch);
            unquoted.push(' ');
        } else {
            unquoted.push(ch);
        }
    }

    // Pass 2: drop whitespace-delimited tokens that look like filesystem paths or filenames.
    let mut out = String::with_capacity(unquoted.len());
    for token in unquoted.split_whitespace() {
        if !out.is_empty() {
            out.push(' ');
        }
        if is_path_like_token(token) {
            out.push_str("<path>");
        } else {
            out.push_str(&token.to_ascii_lowercase());
        }
    }
    out
}

fn is_path_like_token(token: &str) -> bool {
    let trimmed = token.trim_matches(|c: char| matches!(c, '(' | ')' | '[' | ']' | ',' | ';' | ':'));
    if trimmed.is_empty() {
        return false;
    }
    if trimmed.contains('/') || trimmed.contains('\\') {
        return true;
    }
    // Strip optional `:line` / `:line:col` suffix on filename tokens like `singular_region.txt:12`.
    let head = trimmed.split(':').next().unwrap_or(trimmed);
    let lower = head.to_ascii_lowercase();
    const EXTS: &[&str] = &[
        ".txt", ".root", ".toml", ".json", ".hs3", ".csv", ".tsv", ".py", ".dat", ".card", ".yaml",
        ".yml", ".svg", ".png", ".pdf", ".html", ".log",
    ];
    EXTS.iter().any(|ext| lower.len() > ext.len() && lower.ends_with(ext))
}

fn has_any_phrase(haystack: &str, phrases: &[&str]) -> bool {
    phrases.iter().any(|&p| contains_word_phrase(haystack, p))
}

fn is_ident_byte(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_' || b == b'-'
}

fn contains_word_phrase(haystack: &str, phrase: &str) -> bool {
    let hb = haystack.as_bytes();
    let pb = phrase.as_bytes();
    if pb.is_empty() || pb.len() > hb.len() {
        return false;
    }
    let mut start = 0usize;
    while let Some(rel) = haystack[start..].find(phrase) {
        let pos = start + rel;
        let end = pos + pb.len();
        let left_ok = pos == 0 || !is_ident_byte(hb[pos - 1]);
        let right_ok = end == hb.len() || !is_ident_byte(hb[end]);
        if left_ok && right_ok {
            return true;
        }
        start = pos + 1;
    }
    false
}

fn extract_quoted_name(msg: &str) -> Option<String> {
    let start = msg.find('\'')?;
    let rest = &msg[start + 1..];
    let end = rest.find('\'')?;
    let candidate = &rest[..end];
    if candidate.is_empty() {
        None
    } else {
        Some(candidate.to_string())
    }
}

impl fmt::Display for CombineError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            CombineError::Io {
                path: Some(p),
                message,
            } => write!(f, "{p}: {message}"),
            CombineError::Io {
                path: None,
                message,
            } => f.write_str(message),
            CombineError::Datacard(err) => write!(f, "{err}"),
            CombineError::RootData(msg)
            | CombineError::Unsupported(msg)
            | CombineError::Numerical(msg)
            | CombineError::Schema(msg)
            | CombineError::Cli(msg)
            | CombineError::Other(msg) => f.write_str(msg),
            CombineError::UnknownName { kind, name } => write!(f, "unknown {kind} '{name}'"),
        }
    }
}

impl std::error::Error for CombineError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            CombineError::Datacard(err) => Some(err),
            _ => None,
        }
    }
}

impl Serialize for CombineError {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        let mut extra_fields = 0usize;
        match self {
            CombineError::Io { path: Some(_), .. } => extra_fields = 1,
            CombineError::UnknownName { .. } => extra_fields = 2,
            _ => {}
        }
        let mut map = serializer.serialize_map(Some(2 + extra_fields))?;
        map.serialize_entry("kind", self.kind())?;
        map.serialize_entry("message", &self.to_string())?;
        match self {
            CombineError::Io { path: Some(p), .. } => {
                map.serialize_entry("path", p)?;
            }
            CombineError::UnknownName { kind, name } => {
                map.serialize_entry("name_kind", kind)?;
                map.serialize_entry("name", name)?;
            }
            _ => {}
        }
        map.end()
    }
}

impl From<String> for CombineError {
    fn from(message: String) -> Self {
        CombineError::Other(message)
    }
}

impl From<&str> for CombineError {
    fn from(message: &str) -> Self {
        CombineError::Other(message.to_string())
    }
}

impl From<DatacardError> for CombineError {
    fn from(err: DatacardError) -> Self {
        CombineError::Datacard(err)
    }
}

impl From<std::io::Error> for CombineError {
    fn from(err: std::io::Error) -> Self {
        CombineError::Io {
            path: None,
            message: err.to_string(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn kinds_display_and_serialize_roundtrip() {
        let cases: Vec<(CombineError, &str)> = vec![
            (
                CombineError::Io {
                    path: Some("missing.txt".into()),
                    message: "not found".into(),
                },
                "io",
            ),
            (
                CombineError::Datacard(DatacardError("card.txt:4: bad rate".into())),
                "datacard",
            ),
            (CombineError::RootData("corrupt TH1".into()), "root_data"),
            (
                CombineError::Unsupported("3D histogram".into()),
                "unsupported",
            ),
            (CombineError::unknown_name("poi", "mu_h"), "unknown_name"),
            (
                CombineError::Numerical("singular Hessian".into()),
                "numerical",
            ),
            (
                CombineError::Schema("cl must be in (0, 1)".into()),
                "schema",
            ),
            (CombineError::Cli("unknown flag --foo".into()), "cli"),
            (CombineError::from("misc error".to_string()), "other"),
        ];

        for (err, expected_kind) in cases {
            assert_eq!(err.kind(), expected_kind);
            let val = serde_json::to_value(&err).expect("CombineError serializes");
            assert_eq!(val["kind"], expected_kind);
            assert_eq!(val["message"], err.to_string());
        }
    }

    #[test]
    fn from_conversions_work() {
        let io_err = std::io::Error::new(std::io::ErrorKind::NotFound, "gone");
        let e: CombineError = io_err.into();
        assert_eq!(e.kind(), "io");

        let dc_err = DatacardError("x.txt:1: nope".into());
        let e: CombineError = dc_err.into();
        assert_eq!(e.kind(), "datacard");
        assert!(std::error::Error::source(&e).is_some());

        let s_err: CombineError = String::from("raw").into();
        assert_eq!(s_err.kind(), "other");
    }

    #[test]
    fn classify_does_not_misclassify_paths_or_identifiers() {
        // Adversarial paths and English words/identifiers (`CLI-16`):
        let must_be_other = [
            "/data/toml_cards/card.txt: unexpected failure",
            "toml_cards/run2/card.txt: unexpected failure",
            "/data/nanoAOD/signal_sr.txt: unexpected failure",
            "nanoAOD/card.txt: unexpected failure",
            "singular_region.txt: unexpected failure",
            "/tmp/singular_region.txt:12: unexpected failure",
            "/data/schemas/v2/card.txt: unexpected failure",
            "resonance parameter out of bounds",
            "parameter 'resonance' failed check",
            "parameter 'nan' could not be initialized",
            "parameter 'toml' could not be initialized",
            "channel 'underflow_cr' has empty yield",
            "channel 'histogram_bin' rejected",
            "bracket_cut.txt: unexpected failure",
        ];
        for msg in must_be_other {
            let err = CombineError::classify(msg);
            assert_eq!(
                err.kind(),
                "other",
                "adversarial message should classify as 'other', got {:?} for: {msg}",
                err
            );
        }

        // Genuine diagnostics with adversarial paths still classify accurately:
        assert_eq!(
            CombineError::classify(
                "failed to open /data/toml_cards/nanoAOD/singular_region.txt: No such file or directory"
            )
            .kind(),
            "io"
        );
        let unk = CombineError::classify("unknown POI 'nanoAOD'");
        assert_eq!(
            unk,
            CombineError::UnknownName {
                kind: "poi",
                name: "nanoAOD".into(),
            }
        );
        assert_eq!(
            CombineError::classify("fit did not converge: singular Hessian").kind(),
            "numerical"
        );
        assert_eq!(
            CombineError::classify("NLL returned NaN at step 3").kind(),
            "numerical"
        );
        assert_eq!(
            CombineError::classify("invalid TOML at line 4: expected key").kind(),
            "schema"
        );
        assert_eq!(
            CombineError::classify("no RooWorkspace keys found in ROOT file").kind(),
            "root_data"
        );
        assert_eq!(
            CombineError::classify("workspace has no RooMultiPdf discrete slots").kind(),
            "unsupported"
        );
    }
}
