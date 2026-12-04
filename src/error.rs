//! Structured boundary error type (`CombineError`) for public API, workspace loading, and CLI entry points.
//!
//! Keeps internal engine functions ergonomic while giving Rust callers, JSON consumers, and Python
//! bindings (`bindings/python/`) a stable, typed error classification (`REV-ARCH-06` reduced).

use std::fmt;

use serde::ser::SerializeMap;
use serde::{Serialize, Serializer};

use crate::datacard::DatacardError;

/// Structured error returned by public boundary APIs (`combine_fit::api`, provenance I/O, and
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
    pub fn classify(message: impl Into<String>) -> Self {
        let msg = message.into();
        let lower = msg.to_ascii_lowercase();

        if lower.contains("no such file")
            || lower.contains("failed to open")
            || lower.contains("cannot read")
            || lower.contains("cannot write")
            || lower.contains("cannot create")
            || lower.contains("permission denied")
            || lower.contains("os error 2")
        {
            return CombineError::Io {
                path: None,
                message: msg,
            };
        }

        if lower.contains("not supported")
            || lower.contains("unsupported")
            || lower.contains("has no roomultipdf")
            || lower.contains("built without the plots feature")
        {
            return CombineError::Unsupported(msg);
        }

        if lower.contains("unknown parameter")
            || lower.contains("unknown poi")
            || lower.contains("unknown nuisance")
            || lower.contains("unknown channel")
            || lower.contains("unknown group")
            || lower.contains("not found in model")
        {
            let kind = if lower.contains("poi") {
                "poi"
            } else if lower.contains("nuisance") {
                "nuisance"
            } else if lower.contains("channel") {
                "channel"
            } else if lower.contains("group") {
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

        if lower.contains("root file")
            || lower.contains("rooworkspace")
            || lower.contains("tstreamerinfo")
            || lower.contains("histogram")
            || lower.contains("malformed root")
        {
            return CombineError::RootData(msg);
        }

        if lower.contains("invalid json")
            || lower.contains("expected json")
            || lower.contains("missing or invalid")
            || lower.contains("invalid poi bounds")
            || lower.contains("must be in (0, 1)")
            || lower.contains("must be finite")
            || lower.contains("must be >=")
            || lower.contains("must be > 0")
            || lower.contains("schema")
            || lower.contains("toml")
        {
            return CombineError::Schema(msg);
        }

        if lower.contains("nan")
            || lower.contains("non-finite")
            || lower.contains("singular")
            || lower.contains("not converged")
            || lower.contains("did not converge")
            || lower.contains("bracket")
            || lower.contains("underflow")
            || lower.contains("hessian")
        {
            return CombineError::Numerical(msg);
        }

        CombineError::Other(msg)
    }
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
}
