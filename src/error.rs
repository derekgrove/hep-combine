//! Structured internal engine error ([`EngineError`]) and boundary error ([`CombineError`]) for
//! public API, workspace loading, and CLI entry points (`ARCH-04`, `CLI-16`).
//!
//! Core engine modules expose typed `EngineResult<T>` (`Result<T, EngineError>`) entry points that
//! propagate directly into [`CombineError`] via exact variant-to-variant `From<EngineError>`
//! conversion (zero substring matching), while legacy `Result<_, String>` functions delegate via
//! `From<EngineError> for String` for 100% backward compatibility.

use std::fmt;

use serde::ser::SerializeMap;
use serde::{Serialize, Serializer};

use crate::datacard::DatacardError;
use crate::pdfs::special::QuadError;

/// Result alias for typed internal engine operations (`ARCH-04`).
pub type EngineResult<T> = Result<T, EngineError>;

/// Structured internal error returned by typed engine entry points across `datacard`, `shapes`,
/// `fit`, `likelihood`, `workspace`, and `pdfs` (`ARCH-04`, `CLI-16`).
///
/// Converts directly into [`CombineError`] via `From<EngineError>` with exact variant-to-variant
/// mapping (zero substring matching) and into `String` via `From<EngineError>` for legacy callers.
#[derive(Debug, Clone, PartialEq)]
pub enum EngineError {
    /// Filesystem or stream I/O failure.
    Io {
        /// Associated filesystem path, when known.
        path: Option<String>,
        /// Underlying I/O error message.
        message: String,
    },
    /// Datacard text syntax, header, or semantic parse error.
    Parse {
        /// Datacard file path or logical name, when known.
        path: Option<String>,
        /// 1-based line number, when known.
        line: Option<usize>,
        /// Parse diagnostic message.
        message: String,
    },
    /// ROOT shape file, histogram, binning, or normalization validation error.
    ShapeError {
        /// Associated shape file path or `file:key` locator, when known.
        path: Option<String>,
        /// Shape diagnostic message.
        message: String,
    },
    /// Binary `RooWorkspace`, declarative TOML/JSON, or HS3 workspace loading/compilation error.
    WorkspaceError {
        /// Subsystem or format context (e.g. `"rooworkspace"`, `"compile"`, `"workspace"`).
        context: String,
        /// Workspace diagnostic message.
        message: String,
    },
    /// Requested physics feature, PDF class, datacard directive, or workflow is not supported.
    Unsupported {
        /// Unsupported feature, directive, or class identifier.
        feature: String,
        /// Human-readable explanation.
        message: String,
    },
    /// Invalid caller argument, unknown parameter name, or out-of-range configuration.
    InvalidArgument {
        /// Operation or parameter context (e.g. `"fit"`, `"limits"`, `"toml"`).
        context: String,
        /// Validation diagnostic message.
        message: String,
    },
    /// Non-finite (`NaN` / `±inf`) objective, gradient, yield, or test statistic.
    NonFinite {
        /// Operation or quantity context.
        context: String,
        /// Diagnostic message.
        message: String,
    },
    /// Optimizer or root-finder failed to converge or bracket a solution.
    NonConvergence {
        /// Operation context (e.g. `"fit"`, `"bracket_above"`, `"brentq"`).
        context: String,
        /// Diagnostic message.
        message: String,
    },
    /// Hessian or covariance matrix is singular, indefinite, or non-positive-definite.
    SingularHessian {
        /// Operation context (e.g. `"fit"`, `"hesse"`).
        context: String,
        /// Diagnostic message.
        message: String,
    },
    /// Evaluation, bound, or query lies outside the valid physical/mathematical domain.
    OutOfDomain {
        /// Operation or quantity context.
        context: String,
        /// Diagnostic message.
        message: String,
    },
    /// Adaptive quadrature exceeded its hard subinterval limit at relative tolerance `rtol`.
    SubintervalLimit {
        /// Strict relative tolerance at which adaptive subdivision halted.
        rtol: f64,
        /// Diagnostic message.
        message: String,
    },
    /// Internal engine invariant violation.
    Internal {
        /// Diagnostic message.
        message: String,
    },
}

impl EngineError {
    /// Stable lowercase machine-readable variant tag for structured logging and prefix encoding.
    pub fn kind(&self) -> &'static str {
        match self {
            EngineError::Io { .. } => "io",
            EngineError::Parse { .. } => "parse",
            EngineError::ShapeError { .. } => "shape",
            EngineError::WorkspaceError { .. } => "workspace",
            EngineError::Unsupported { .. } => "unsupported",
            EngineError::InvalidArgument { .. } => "invalid_argument",
            EngineError::NonFinite { .. } => "non_finite",
            EngineError::NonConvergence { .. } => "non_convergence",
            EngineError::SingularHessian { .. } => "singular_hessian",
            EngineError::OutOfDomain { .. } => "out_of_domain",
            EngineError::SubintervalLimit { .. } => "subinterval_limit",
            EngineError::Internal { .. } => "internal",
        }
    }

    /// Construct an [`EngineError::Io`] attached to a specific filesystem path.
    pub fn io_with_path(path: impl Into<String>, err: impl fmt::Display) -> Self {
        EngineError::Io {
            path: Some(path.into()),
            message: err.to_string(),
        }
    }

    /// Construct an [`EngineError::Parse`] attached to a path and optional 1-based line number.
    pub fn parse_at(
        path: impl Into<String>,
        line: Option<usize>,
        message: impl Into<String>,
    ) -> Self {
        EngineError::Parse {
            path: Some(path.into()),
            line,
            message: message.into(),
        }
    }

    /// Construct an [`EngineError::ShapeError`] with optional path/locator context.
    pub fn shape(path: Option<String>, message: impl Into<String>) -> Self {
        EngineError::ShapeError {
            path,
            message: message.into(),
        }
    }

    /// Construct an [`EngineError::WorkspaceError`] with explicit subsystem context.
    pub fn workspace(context: impl Into<String>, message: impl Into<String>) -> Self {
        EngineError::WorkspaceError {
            context: context.into(),
            message: message.into(),
        }
    }

    /// Construct an [`EngineError::Unsupported`] for an unsupported feature/class/directive.
    pub fn unsupported(feature: impl Into<String>, message: impl Into<String>) -> Self {
        EngineError::Unsupported {
            feature: feature.into(),
            message: message.into(),
        }
    }

    /// Construct an [`EngineError::InvalidArgument`] with operation context.
    pub fn invalid_argument(context: impl Into<String>, message: impl Into<String>) -> Self {
        EngineError::InvalidArgument {
            context: context.into(),
            message: message.into(),
        }
    }

    /// Construct an [`EngineError::NonFinite`] with operation context.
    pub fn non_finite(context: impl Into<String>, message: impl Into<String>) -> Self {
        EngineError::NonFinite {
            context: context.into(),
            message: message.into(),
        }
    }

    /// Construct an [`EngineError::NonConvergence`] with operation context.
    pub fn non_convergence(context: impl Into<String>, message: impl Into<String>) -> Self {
        EngineError::NonConvergence {
            context: context.into(),
            message: message.into(),
        }
    }

    /// Construct an [`EngineError::SingularHessian`] with operation context.
    pub fn singular_hessian(context: impl Into<String>, message: impl Into<String>) -> Self {
        EngineError::SingularHessian {
            context: context.into(),
            message: message.into(),
        }
    }

    /// Construct an [`EngineError::OutOfDomain`] with operation context.
    pub fn out_of_domain(context: impl Into<String>, message: impl Into<String>) -> Self {
        EngineError::OutOfDomain {
            context: context.into(),
            message: message.into(),
        }
    }

    /// Construct an [`EngineError::SubintervalLimit`] for adaptive quadrature exhaustion.
    pub fn subinterval_limit(rtol: f64, message: impl Into<String>) -> Self {
        EngineError::SubintervalLimit {
            rtol,
            message: message.into(),
        }
    }

    /// Construct an [`EngineError::Internal`] invariant violation error.
    pub fn internal(message: impl Into<String>) -> Self {
        EngineError::Internal {
            message: message.into(),
        }
    }

    /// Format this error with a deterministic `[<kind>] ` prefix tag so even legacy `String`
    /// boundaries can round-trip back through [`CombineError::classify`] without heuristic
    /// substring matching.
    pub fn tagged_string(&self) -> String {
        format!("[{}] {}", self.kind(), self)
    }
}

fn fmt_with_context(f: &mut fmt::Formatter<'_>, context: &str, message: &str) -> fmt::Result {
    if context.is_empty() || message.starts_with(context) {
        f.write_str(message)
    } else {
        write!(f, "{context}: {message}")
    }
}

impl fmt::Display for EngineError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            EngineError::Io {
                path: Some(p),
                message,
            } => {
                if message.starts_with(p) {
                    f.write_str(message)
                } else {
                    write!(f, "{p}: {message}")
                }
            }
            EngineError::Io {
                path: None,
                message,
            } => f.write_str(message),
            EngineError::Parse {
                path: Some(p),
                line: Some(l),
                message,
            } => {
                let prefix = format!("{p}:{l}");
                if message.starts_with(&prefix) {
                    f.write_str(message)
                } else {
                    write!(f, "{p}:{l}: {message}")
                }
            }
            EngineError::Parse {
                path: Some(p),
                line: None,
                message,
            } => {
                if message.starts_with(p) && message[p.len()..].starts_with(':') {
                    f.write_str(message)
                } else {
                    write!(f, "{p}: {message}")
                }
            }
            EngineError::Parse {
                path: None,
                line: Some(l),
                message,
            } => write!(f, "line {l}: {message}"),
            EngineError::Parse {
                path: None,
                line: None,
                message,
            } => f.write_str(message),
            EngineError::ShapeError {
                path: Some(p),
                message,
            } => {
                if message.starts_with(p) {
                    f.write_str(message)
                } else {
                    write!(f, "{p}: {message}")
                }
            }
            EngineError::ShapeError {
                path: None,
                message,
            } => f.write_str(message),
            EngineError::WorkspaceError { context, message } => {
                fmt_with_context(f, context, message)
            }
            EngineError::Unsupported { feature, message } => {
                if message.is_empty() {
                    write!(f, "unsupported {feature}")
                } else if feature.is_empty()
                    || message
                        .to_ascii_lowercase()
                        .contains(&feature.to_ascii_lowercase())
                {
                    f.write_str(message)
                } else {
                    write!(f, "unsupported {feature}: {message}")
                }
            }
            EngineError::InvalidArgument { context, message }
            | EngineError::NonFinite { context, message }
            | EngineError::NonConvergence { context, message }
            | EngineError::SingularHessian { context, message }
            | EngineError::OutOfDomain { context, message } => {
                fmt_with_context(f, context, message)
            }
            EngineError::SubintervalLimit { rtol, message } => {
                if message.is_empty() {
                    write!(
                        f,
                        "adaptive quadrature exceeded subinterval limit at rtol={rtol:.1e}"
                    )
                } else {
                    f.write_str(message)
                }
            }
            EngineError::Internal { message } => f.write_str(message),
        }
    }
}

impl std::error::Error for EngineError {}

impl From<EngineError> for String {
    fn from(err: EngineError) -> Self {
        err.to_string()
    }
}

impl From<std::io::Error> for EngineError {
    fn from(err: std::io::Error) -> Self {
        EngineError::Io {
            path: None,
            message: err.to_string(),
        }
    }
}

impl From<QuadError> for EngineError {
    fn from(err: QuadError) -> Self {
        match err {
            QuadError::InvalidBounds { .. } => EngineError::OutOfDomain {
                context: "quadrature".into(),
                message: err.to_string(),
            },
            QuadError::NonFiniteIntegrand { .. } => EngineError::NonFinite {
                context: "quadrature".into(),
                message: err.to_string(),
            },
            QuadError::SubintervalLimitExceeded { rtol, .. } => EngineError::SubintervalLimit {
                rtol,
                message: err.to_string(),
            },
        }
    }
}

impl From<EngineError> for CombineError {
    fn from(err: EngineError) -> Self {
        match err {
            EngineError::Io { path, message } => CombineError::Io { path, message },
            EngineError::Parse { .. } => CombineError::Datacard(DatacardError(err.to_string())),
            EngineError::ShapeError { .. } | EngineError::WorkspaceError { .. } => {
                CombineError::RootData(err.to_string())
            }
            EngineError::Unsupported { .. } => CombineError::Unsupported(err.to_string()),
            EngineError::InvalidArgument { .. } => CombineError::Schema(err.to_string()),
            EngineError::NonFinite { .. }
            | EngineError::NonConvergence { .. }
            | EngineError::SingularHessian { .. }
            | EngineError::OutOfDomain { .. }
            | EngineError::SubintervalLimit { .. } => CombineError::Numerical(err.to_string()),
            EngineError::Internal { message } => CombineError::Other(message),
        }
    }
}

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
    /// Prefer constructing exact variants directly via [`EngineError`] (`From<EngineError>`),
    /// `std::io::Error`, [`DatacardError`], or explicit validation checks.
    ///
    /// Checks deterministic `[<kind>] ` prefixes emitted by [`EngineError::tagged_string`] first
    /// (zero heuristic matching), then masks out quoted identifiers and path-like tokens before
    /// matching word-bounded diagnostic phrases so user filesystem paths or parameter/channel
    /// names (such as `/tmp/toml_cards/nan_singular_resonance.txt` or `nan_schema_unsupported`)
    /// cannot misclassify errors (`ARCH-04`, `CLI-16`).
    pub fn classify(message: impl Into<String>) -> Self {
        let msg = message.into();
        if let Some(prefixed) = classify_tagged_prefix(&msg) {
            return prefixed;
        }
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
                "corrupted root",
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

/// Deterministic prefix decoder for `[<kind>] <message>` strings produced by
/// [`EngineError::tagged_string`], immune to any embedded user paths or parameter names.
fn classify_tagged_prefix(msg: &str) -> Option<CombineError> {
    if let Some(rest) = msg.strip_prefix("[io] ") {
        return Some(CombineError::Io {
            path: None,
            message: rest.to_string(),
        });
    }
    if let Some(rest) = msg.strip_prefix("[parse] ") {
        return Some(CombineError::Datacard(DatacardError(rest.to_string())));
    }
    if let Some(rest) = msg
        .strip_prefix("[shape] ")
        .or_else(|| msg.strip_prefix("[workspace] "))
    {
        return Some(CombineError::RootData(rest.to_string()));
    }
    if let Some(rest) = msg.strip_prefix("[unsupported] ") {
        return Some(CombineError::Unsupported(rest.to_string()));
    }
    if let Some(rest) = msg.strip_prefix("[invalid_argument] ") {
        return Some(CombineError::Schema(rest.to_string()));
    }
    if let Some(rest) = msg
        .strip_prefix("[non_finite] ")
        .or_else(|| msg.strip_prefix("[non_convergence] "))
        .or_else(|| msg.strip_prefix("[singular_hessian] "))
        .or_else(|| msg.strip_prefix("[out_of_domain] "))
        .or_else(|| msg.strip_prefix("[subinterval_limit] "))
    {
        return Some(CombineError::Numerical(rest.to_string()));
    }
    if let Some(rest) = msg.strip_prefix("[internal] ") {
        return Some(CombineError::Other(rest.to_string()));
    }
    None
}

/// Mask out quoted user identifiers (`'...'`, `"..."`, `` `...` ``) and path-like tokens
/// (containing `/`, `\`, or common file extensions) so user names and paths cannot trigger false
/// classifications.
pub(crate) fn sanitize_diagnostic_text(msg: &str) -> String {
    sanitize_for_classification(msg)
}

/// Check whether `sanitized` (produced by [`sanitize_diagnostic_text`]) contains any word-bounded
/// diagnostic phrase from `phrases`.
pub(crate) fn has_diagnostic_phrase(sanitized: &str, phrases: &[&str]) -> bool {
    has_any_phrase(sanitized, phrases)
}

fn sanitize_for_classification(msg: &str) -> String {
    // Pass 1: replace properly closed quoted spans `'...'`, `"..."`, and `` `...` `` with spaces,
    // without treating English contractions/possessives (`can't`, `model's`) as opening quotes.
    let chars: Vec<char> = msg.chars().collect();
    let mut unquoted = String::with_capacity(msg.len());
    let mut i = 0usize;
    while i < chars.len() {
        let ch = chars[i];
        let is_open_quote = match ch {
            '\'' => {
                let prev_alnum = i > 0 && chars[i - 1].is_ascii_alphanumeric();
                !prev_alnum
            }
            '"' | '`' => true,
            _ => false,
        };
        if is_open_quote {
            if let Some(rel_end) = chars[i + 1..].iter().position(|&c| c == ch) {
                unquoted.push(' ');
                i = i + 1 + rel_end + 1;
                continue;
            }
        }
        unquoted.push(ch);
        i += 1;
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
    // Strip optional `:line` / `:line:col` / `:ws_name` suffix on filename tokens like
    // `singular_region.txt:12` or `nan_ws.root:w`.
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
        // Unquoted adversarial identifiers & apostrophe contractions (`ARCH-04`, `CLI-16`):
        assert_eq!(
            CombineError::classify("/tmp/toml_cards/nan_singular_resonance.txt: unexpected state")
                .kind(),
            "other"
        );
        assert_eq!(
            CombineError::classify("parameter nan_schema_unsupported failed check").kind(),
            "other"
        );
        assert_eq!(
            CombineError::classify("parameter `nan` failed check").kind(),
            "other"
        );
        assert_eq!(
            CombineError::classify("model's Hessian is singular").kind(),
            "numerical"
        );
        assert_eq!(
            CombineError::classify(
                "file doesn't exist: cannot open /tmp/toml_cards/nan.txt: No such file or directory"
            )
            .kind(),
            "io"
        );
    }

    #[test]
    fn engine_error_variants_convert_directly_and_roundtrip_tagged_strings() {
        let cases: Vec<(EngineError, &str, &str)> = vec![
            (
                EngineError::io_with_path("/tmp/toml_cards/nan_singular.txt", "missing"),
                "io",
                "io",
            ),
            (
                EngineError::parse_at("/tmp/toml_cards/nan_singular.txt", Some(7), "bad token"),
                "parse",
                "datacard",
            ),
            (
                EngineError::shape(
                    Some("/tmp/toml_cards/nan_singular.root".into()),
                    "missing TH1",
                ),
                "shape",
                "root_data",
            ),
            (
                EngineError::workspace("rooworkspace", "corrupt TKey"),
                "workspace",
                "root_data",
            ),
            (
                EngineError::unsupported("gmM", "gmM not supported"),
                "unsupported",
                "unsupported",
            ),
            (
                EngineError::invalid_argument("fit", "bad tolerance"),
                "invalid_argument",
                "schema",
            ),
            (
                EngineError::non_finite("fit", "NLL is NaN"),
                "non_finite",
                "numerical",
            ),
            (
                EngineError::non_convergence("fit", "EDM above tolerance"),
                "non_convergence",
                "numerical",
            ),
            (
                EngineError::singular_hessian("fit", "indefinite Hessian"),
                "singular_hessian",
                "numerical",
            ),
            (
                EngineError::out_of_domain("limits", "no crossing"),
                "out_of_domain",
                "numerical",
            ),
            (
                EngineError::subinterval_limit(1e-8, "exceeded 8192 subintervals"),
                "subinterval_limit",
                "numerical",
            ),
            (
                EngineError::internal("unexpected state"),
                "internal",
                "other",
            ),
        ];

        for (eng, expected_eng_kind, expected_combine_kind) in cases {
            assert_eq!(eng.kind(), expected_eng_kind);
            let tagged = eng.tagged_string();
            let classified = CombineError::classify(&tagged);
            assert_eq!(
                classified.kind(),
                expected_combine_kind,
                "tagged round-trip mismatch for {eng:?} ({tagged})"
            );
            let direct: CombineError = eng.clone().into();
            assert_eq!(direct.kind(), expected_combine_kind);
            let s: String = eng.into();
            assert!(!s.is_empty());
        }

        let qe = QuadError::SubintervalLimitExceeded {
            limit: 8192,
            rtol: 1e-8,
        };
        let ee: EngineError = qe.into();
        assert!(matches!(ee, EngineError::SubintervalLimit { rtol, .. } if (rtol - 1e-8).abs() < 1e-15));
        assert_eq!(CombineError::from(ee).kind(), "numerical");
    }
}
