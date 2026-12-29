//! Pure-Rust ROOT 6 / CMS Combine binary `RooWorkspace` decoder (`G2.04`–`G2.06`).
//!
//! Decodes binary `.root` `RooWorkspace` files (standalone ROOT 6 workspaces as well as
//! `text2workspace.py` CMS Combine workspaces including `RooMultiPdf`, `ProcessNormalization`,
//! `RooDataSet` over `RooVectorDataStore`/`RooTreeDataStore`, `RooDataHist`, and `ModelConfig`)
//! into a typed [`RooWorkspaceGraph`] intermediate representation.

pub mod compile;
pub mod declarative;
pub mod graph;
pub mod streamer;

use std::path::Path;

use hep_root::cursor::Cursor;
use hep_root::file::{latest_cycles, RootFile};
use hep_root::source::{ByteSource, LocalFile};
use hep_root::streamer_info::StreamerInfo;

use crate::error::{has_diagnostic_phrase, sanitize_diagnostic_text, EngineError, EngineResult};

pub use compile::{
    compile_parametric_datacard, compile_workspace, load_and_compile, CompileOptions,
    CompiledCandidate, CompiledDiscreteSlot, CompiledWorkspace,
};
pub use declarative::{
    export_hs3_json, export_hs3_json_typed, load_declarative_file, load_workspace_any,
    parse_declarative_json, parse_declarative_toml, parse_hs3_json, summarize_workspace,
    validate_workspace,
};
pub use graph::{
    RooBinning, RooCatDef, RooDataHistDef, RooDataSetDef, RooFormulaDef, RooFuncDef,
    RooModelConfigDef, RooPdfDef, RooVarDef, RooWorkspaceGraph,
};
use streamer::{on_deep_stack, BoundedFile, Infos, Reader};
pub use streamer::{
    root_header_alloc_cap_bytes, validate_root_file_header, MAX_DECODED_GRAPH_BUDGET,
    MAX_ROOT_HEADER_ALLOC_BYTES, ROOT_MAX_OBJECT_BYTES,
};

/// List the names (or `dir/name` paths) of all `RooWorkspace` keys in a ROOT file.
pub fn list_rooworkspaces(path: &Path) -> Result<Vec<String>, String> {
    list_rooworkspaces_typed(path).map_err(String::from)
}

/// Typed variant of [`list_rooworkspaces`] returning [`EngineError::Io`] or
/// [`EngineError::WorkspaceError`] directly (`ARCH-04`).
pub fn list_rooworkspaces_typed(path: &Path) -> EngineResult<Vec<String>> {
    let path_str = path.display().to_string();
    std::fs::File::open(path).map_err(|e| EngineError::io_with_path(&path_str, e))?;
    let source = BoundedFile::open(path).map_err(|e| EngineError::workspace("rooworkspace", e))?;
    let file = RootFile::open(source).map_err(|e| {
        EngineError::workspace(
            "rooworkspace",
            format!("failed to parse ROOT file {path_str}: {e}"),
        )
    })?;
    list_rooworkspaces_in_file_typed(&file)
}

/// List all `RooWorkspace` key paths in an already-opened [`RootFile`].
#[allow(dead_code)]
pub(crate) fn list_rooworkspaces_in_file<S: ByteSource>(
    file: &RootFile<S>,
) -> Result<Vec<String>, String> {
    list_rooworkspaces_in_file_typed(file).map_err(String::from)
}

/// Typed variant of [`list_rooworkspaces_in_file`].
pub(crate) fn list_rooworkspaces_in_file_typed<S: ByteSource>(
    file: &RootFile<S>,
) -> EngineResult<Vec<String>> {
    let mut out = Vec::new();
    for key in latest_cycles(file.keys()) {
        if key.class_name == "RooWorkspace" {
            out.push(key.name.clone());
        } else if key.class_name.starts_with("TDirectory") {
            if let Ok(sub_keys) = file.directory_keys(key) {
                for sub in latest_cycles(&sub_keys) {
                    if sub.class_name == "RooWorkspace" {
                        out.push(format!("{}/{}", key.name, sub.name));
                    }
                }
            }
        }
    }
    Ok(out)
}

/// Read and decode a binary `RooWorkspace` from a ROOT file into a [`RooWorkspaceGraph`].
///
/// When `ws_name` is `None`, automatically selects the single `RooWorkspace` key in the file
/// (returning an error if the file contains zero or multiple workspaces).
/// When `ws_name` is `Some(name)`, reads the key at `name` (supporting `"dir/w"` paths).
pub fn read_rooworkspace(path: &Path, ws_name: Option<&str>) -> Result<RooWorkspaceGraph, String> {
    read_rooworkspace_typed(path, ws_name).map_err(String::from)
}

/// Typed variant of [`read_rooworkspace`] returning [`EngineError::Io`] for filesystem failures
/// and [`EngineError::WorkspaceError`] for corrupt ROOT headers, missing keys, or streamer decode
/// errors (`ARCH-04`).
pub fn read_rooworkspace_typed(
    path: &Path,
    ws_name: Option<&str>,
) -> EngineResult<RooWorkspaceGraph> {
    let path_str = path.display().to_string();
    std::fs::File::open(path).map_err(|e| EngineError::io_with_path(&path_str, e))?;
    let source = BoundedFile::open(path).map_err(|e| EngineError::workspace("rooworkspace", e))?;
    let file = RootFile::open(source).map_err(|e| {
        EngineError::workspace(
            "rooworkspace",
            format!("failed to parse ROOT file {path_str}: {e}"),
        )
    })?;
    read_rooworkspace_from_file_typed(&file, ws_name)
}

/// Auto-detect and load any supported workspace format from disk (`.root`, `.toml`, `.json`,
/// `.hs3`, or magic-byte detection), returning [`EngineError::Io`],
/// [`EngineError::WorkspaceError`], [`EngineError::InvalidArgument`], or
/// [`EngineError::Unsupported`] directly without substring classification on file paths
/// (`ARCH-04`, `CLI-16`).
pub fn read_workspace_typed(path: &Path, ws_name: Option<&str>) -> EngineResult<RooWorkspaceGraph> {
    let path_str = path.display().to_string();
    let ext = path
        .extension()
        .and_then(|s| s.to_str())
        .map(|s| s.to_ascii_lowercase());
    match ext.as_deref() {
        Some("root") => return read_rooworkspace_typed(path, ws_name),
        Some("toml") => {
            let text = std::fs::read_to_string(path)
                .map_err(|e| EngineError::io_with_path(&path_str, e))?;
            return parse_declarative_toml_typed(&text, path.parent());
        }
        Some("json") | Some("hs3") => {
            let text = std::fs::read_to_string(path)
                .map_err(|e| EngineError::io_with_path(&path_str, e))?;
            return parse_json_workspace_typed(&text, path.parent());
        }
        _ => {}
    }

    let raw = std::fs::read(path).map_err(|e| EngineError::io_with_path(&path_str, e))?;
    if raw.starts_with(b"root") {
        return read_rooworkspace_typed(path, ws_name);
    }
    let text = String::from_utf8(raw).map_err(|e| {
        EngineError::workspace(
            "workspace",
            format!("{path_str} is neither a ROOT file nor valid UTF-8 text: {e}"),
        )
    })?;
    if text.trim_start().starts_with('{') {
        parse_json_workspace_typed(&text, path.parent())
    } else {
        parse_declarative_toml_typed(&text, path.parent())
    }
}

/// Typed wrapper around [`parse_declarative_toml`] distinguishing [`EngineError::Unsupported`]
/// from [`EngineError::InvalidArgument`] (schema/syntax failure) without trusting raw user names.
pub fn parse_declarative_toml_typed(
    text: &str,
    base_dir: Option<&Path>,
) -> EngineResult<RooWorkspaceGraph> {
    parse_declarative_toml(text, base_dir).map_err(|msg| map_declarative_error("toml", msg))
}

fn parse_json_workspace_typed(
    text: &str,
    base_dir: Option<&Path>,
) -> EngineResult<RooWorkspaceGraph> {
    let val: serde_json::Value = serde_json::from_str(text).map_err(|e| {
        EngineError::invalid_argument("json", format!("failed to parse workspace JSON: {e}"))
    })?;
    let is_hs3 = val.as_object().is_some_and(|obj| {
        obj.get("metadata")
            .and_then(serde_json::Value::as_object)
            .is_some_and(|m| m.contains_key("hs3_version"))
            || obj.contains_key("distributions")
            || obj.contains_key("domains")
            || obj.contains_key("parameter_points")
            || obj.contains_key("likelihoods")
            || obj.contains_key("analyses")
    });
    if is_hs3 {
        parse_hs3_json(text, base_dir).map_err(|msg| map_declarative_error("hs3", msg))
    } else {
        parse_declarative_json(text, base_dir).map_err(|msg| map_declarative_error("json", msg))
    }
}

fn map_declarative_error(context: &str, msg: String) -> EngineError {
    let diag = sanitize_diagnostic_text(&msg);
    if has_diagnostic_phrase(&diag, &["unsupported", "not supported"]) {
        EngineError::unsupported(context, msg)
    } else {
        EngineError::invalid_argument(context, msg)
    }
}

/// Typed wrapper around [`compile_workspace`] / [`compile::compile_workspace_strict`] returning
/// [`EngineError::Unsupported`], [`EngineError::InvalidArgument`], [`EngineError::NonFinite`],
/// or [`EngineError::WorkspaceError`] directly (`ARCH-04`).
pub fn compile_workspace_typed(
    graph: &RooWorkspaceGraph,
    opts: &CompileOptions,
    strict: bool,
) -> EngineResult<CompiledWorkspace> {
    if let Some(m) = opts.mass {
        if !m.is_finite() {
            return Err(EngineError::invalid_argument(
                "compile_workspace",
                format!("CompileOptions::mass must be finite, got {m}"),
            ));
        }
    }
    let res = if strict {
        compile::compile_workspace_strict(graph, opts)
    } else {
        compile_workspace(graph, opts)
    };
    res.map_err(|msg| {
        let diag = sanitize_diagnostic_text(&msg);
        if has_diagnostic_phrase(&diag, &["not supported", "unsupported"]) {
            EngineError::unsupported("workspace", msg)
        } else if has_diagnostic_phrase(&diag, &["must be finite"]) {
            EngineError::invalid_argument("compile_workspace", msg)
        } else if has_diagnostic_phrase(&diag, &["non-finite", "nan"]) {
            EngineError::non_finite("compile_workspace", msg)
        } else {
            EngineError::workspace("compile_workspace", msg)
        }
    })
}

/// Read and decode a binary `RooWorkspace` from an already-opened [`RootFile`].
#[allow(dead_code)]
pub(crate) fn read_rooworkspace_from_file<S: ByteSource + Sync>(
    file: &RootFile<S>,
    ws_name: Option<&str>,
) -> Result<RooWorkspaceGraph, String> {
    read_rooworkspace_from_file_typed(file, ws_name).map_err(String::from)
}

/// Typed variant of [`read_rooworkspace_from_file`] returning [`EngineError::WorkspaceError`]
/// directly (`ARCH-04`).
pub(crate) fn read_rooworkspace_from_file_typed<S: ByteSource + Sync>(
    file: &RootFile<S>,
    ws_name: Option<&str>,
) -> EngineResult<RooWorkspaceGraph> {
    let file_len = file.source().len();
    let hdr = file.header();
    let alloc_cap = root_header_alloc_cap_bytes();
    let nbytes_info_i32 = hdr.nbytes_info as i32;
    if nbytes_info_i32 < 0
        || (hdr.nbytes_info > 0
            && hdr
                .seek_info
                .checked_add(hdr.nbytes_info as u64)
                .is_none_or(|e| e > file_len))
    {
        return Err(EngineError::workspace(
            "rooworkspace",
            format!(
                "corrupted ROOT header: fNbytesInfo ({}) / fSeekInfo ({}) out of bounds for {file_len}-byte file",
                hdr.nbytes_info, hdr.seek_info
            ),
        ));
    }
    if (hdr.nbytes_info as u64) > alloc_cap {
        return Err(EngineError::workspace(
            "rooworkspace",
            format!(
                "ROOT allocation cap exceeded: fNbytesInfo ({} bytes) exceeds configured {alloc_cap}-byte limit (set HEP_COMBINE_MAX_ROOT_ALLOC_BYTES to increase)",
                hdr.nbytes_info
            ),
        ));
    }

    let target_path = match ws_name {
        Some(name) => name.trim_matches('/').to_string(),
        None => {
            let found = list_rooworkspaces_in_file_typed(file)?;
            match found.as_slice() {
                [] => {
                    return Err(EngineError::workspace(
                        "rooworkspace",
                        "no RooWorkspace keys found in ROOT file",
                    ))
                }
                [only] => only.clone(),
                many => {
                    return Err(EngineError::workspace(
                        "rooworkspace",
                        format!(
                            "multiple RooWorkspace keys found ({}); specify ws_name explicitly",
                            many.join(", ")
                        ),
                    ));
                }
            }
        }
    };

    let key = file.key_at(&target_path).map_err(|e| {
        EngineError::workspace(
            "rooworkspace",
            format!("RooWorkspace key '{target_path}' not found: {e}"),
        )
    })?;
    if key.class_name != "RooWorkspace" {
        return Err(EngineError::workspace(
            "rooworkspace",
            format!(
                "key '{target_path}' has class '{}', expected 'RooWorkspace'",
                key.class_name
            ),
        ));
    }
    if (key.nbytes as i32) < 0
        || (key.obj_len as i32) < 0
        || (key.obj_len as u64) > ROOT_MAX_OBJECT_BYTES
        || key
            .seek_key
            .checked_add(key.nbytes as u64)
            .is_none_or(|e| e > file_len)
    {
        return Err(EngineError::workspace(
            "rooworkspace",
            format!(
                "corrupted ROOT header: key '{target_path}' fNbytes ({}) / fObjlen ({}) out of bounds for {file_len}-byte file",
                key.nbytes, key.obj_len
            ),
        ));
    }
    if (key.nbytes as u64) > alloc_cap || (key.obj_len as u64) > alloc_cap {
        return Err(EngineError::workspace(
            "rooworkspace",
            format!(
                "ROOT allocation cap exceeded: key '{target_path}' fNbytes ({}) / fObjlen ({}) exceeds configured {alloc_cap}-byte limit (set HEP_COMBINE_MAX_ROOT_ALLOC_BYTES to increase)",
                key.nbytes, key.obj_len
            ),
        ));
    }

    let dir = target_path
        .rsplit_once('/')
        .map_or("", |(parent, _)| parent);
    let infos = file.streamer_infos().map_err(|e| {
        EngineError::workspace(
            "rooworkspace",
            format!("failed to read TStreamerInfo list: {e}"),
        )
    })?;
    let (bytes, origin) = file.read_object(&key).map_err(|e| {
        EngineError::workspace(
            "rooworkspace",
            format!("failed to read RooWorkspace '{target_path}' bytes: {e}"),
        )
    })?;

    on_deep_stack(|| {
        let index = Infos::new(&infos);
        let mut cursor = Cursor::new(&bytes, origin);
        let mut reader = Reader::new(&index, bytes.len());
        let top = reader.read_top(&mut cursor, "RooWorkspace")?;
        let ws_obj = reader.object(top)?;
        graph::extract_workspace(&reader, ws_obj, Some(file), dir)
    })
    .map_err(|e| EngineError::workspace("rooworkspace", e))
}

/// Decode a `RooWorkspace` directly from its decompressed `TKey` object bytes and
/// `TStreamerInfo` table (without a backing [`RootFile`]; out-of-line `RooTreeDataStore`
/// datasets cannot be loaded through this entry point).
pub(crate) fn parse_rooworkspace_bytes(
    infos: &[StreamerInfo],
    bytes: &[u8],
    origin: u64,
) -> Result<RooWorkspaceGraph, String> {
    on_deep_stack(|| {
        let index = Infos::new(infos);
        let mut cursor = Cursor::new(bytes, origin);
        let mut reader = Reader::new(&index, bytes.len());
        let top = reader.read_top(&mut cursor, "RooWorkspace")?;
        let ws_obj = reader.object(top)?;
        graph::extract_workspace::<LocalFile>(&reader, ws_obj, None, "")
    })
}

/// Decode a `RooWorkspace` from raw decompressed `TKey` bytes using an empty streamer-info table
/// (internal fuzz/hardening test helper; exposes no `hep_root` types).
#[doc(hidden)]
pub fn parse_rooworkspace_raw_bytes(
    bytes: &[u8],
    origin: u64,
) -> Result<RooWorkspaceGraph, String> {
    parse_rooworkspace_bytes(&[], bytes, origin)
}

/// Decode raw `RooWorkspace` `TKey` bytes using the `TStreamerInfo` table from `infos_file`
/// (internal hardening test helper; exposes no `hep_root` types).
#[doc(hidden)]
pub fn parse_rooworkspace_bytes_from_file_infos(
    infos_file: &Path,
    bytes: &[u8],
    origin: u64,
) -> Result<RooWorkspaceGraph, String> {
    let source = BoundedFile::open(infos_file)?;
    let file = RootFile::open(source).map_err(|e| format!("failed to open ROOT file: {e}"))?;
    let infos = file
        .streamer_infos()
        .map_err(|e| format!("failed to read TStreamerInfo list: {e}"))?;
    parse_rooworkspace_bytes(&infos, bytes, origin)
}
