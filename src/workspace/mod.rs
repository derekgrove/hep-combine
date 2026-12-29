//! Pure-Rust ROOT 6 / CMS Combine binary `RooWorkspace` decoder (`G2.04`–`G2.06`).
//!
//! Decodes binary `.root` `RooWorkspace` files (standalone ROOT 6 workspaces as well as
//! `text2workspace.py` CMS Combine workspaces including `RooMultiPdf`, `ProcessNormalization`,
//! `RooDataSet` over `RooVectorDataStore`/`RooTreeDataStore`, `RooDataHist`, and `ModelConfig`)
//! into a typed [`RooWorkspaceGraph`] intermediate representation.

pub mod compile;
pub mod declarative;
pub mod graph;
mod root_header;
pub mod streamer;

use std::path::Path;

use hep_root::file::{latest_cycles, Key, RootFile};
use hep_root::source::ByteSource;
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
use declarative::{is_hs3_json, parse_json_value, WorkspaceFile};
pub use graph::{
    RooBinning, RooCatDef, RooDataHistDef, RooDataSetDef, RooFormulaDef, RooFuncDef,
    RooModelConfigDef, RooPdfDef, RooVarDef, RooWorkspaceGraph,
};
use streamer::{on_deep_stack, BoundedFile, Infos, Input, Reader};
pub use streamer::{
    root_header_alloc_cap_bytes, validate_root_file_header, MAX_DECODED_GRAPH_BUDGET,
    MAX_ROOT_HEADER_ALLOC_BYTES, ROOT_MAX_OBJECT_BYTES,
};

fn workspace_error(message: impl Into<String>) -> EngineError {
    EngineError::workspace("rooworkspace", message)
}

fn open_root_file(path: &Path) -> EngineResult<RootFile<BoundedFile>> {
    let path_str = path.display().to_string();
    std::fs::File::open(path).map_err(|e| EngineError::io_with_path(&path_str, e))?;
    let source = BoundedFile::open(path).map_err(workspace_error)?;
    RootFile::open(source)
        .map_err(|e| workspace_error(format!("failed to parse ROOT file {path_str}: {e}")))
}

/// List the names (or `dir/name` paths) of all `RooWorkspace` keys in a ROOT file.
pub fn list_rooworkspaces(path: &Path) -> Result<Vec<String>, String> {
    list_rooworkspaces_typed(path).map_err(String::from)
}

/// Typed variant of [`list_rooworkspaces`] returning [`EngineError::Io`] or
/// [`EngineError::WorkspaceError`] directly (`ARCH-04`).
pub fn list_rooworkspaces_typed(path: &Path) -> EngineResult<Vec<String>> {
    Ok(workspace_keys(&open_root_file(path)?))
}

/// The paths of the `RooWorkspace` keys in the top directory and the directories in it.
fn workspace_keys(file: &RootFile<BoundedFile>) -> Vec<String> {
    let mut out = Vec::new();
    for key in latest_cycles(file.keys()) {
        if key.class_name == "RooWorkspace" {
            out.push(key.name.clone());
        } else if key.class_name.starts_with("TDirectory") {
            let sub_keys = file.directory_keys(key).unwrap_or_default();
            let workspaces = latest_cycles(&sub_keys).into_iter();
            let workspaces = workspaces.filter(|sub| sub.class_name == "RooWorkspace");
            out.extend(workspaces.map(|sub| format!("{}/{}", key.name, sub.name)));
        }
    }
    out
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
    let file = open_root_file(path)?;
    let target_path = match ws_name {
        Some(name) => name.trim_matches('/').to_string(),
        None => {
            let mut found = workspace_keys(&file);
            if found.len() > 1 {
                return Err(workspace_error(format!(
                    "multiple RooWorkspace keys found ({}); specify ws_name explicitly",
                    found.join(", ")
                )));
            }
            found
                .pop()
                .ok_or_else(|| workspace_error("no RooWorkspace keys found in ROOT file"))?
        }
    };
    let key = file
        .key_at(&target_path)
        .map_err(|e| workspace_error(format!("RooWorkspace key '{target_path}' not found: {e}")))?;
    if key.class_name != "RooWorkspace" {
        return Err(workspace_error(format!(
            "key '{target_path}' has class '{}', expected 'RooWorkspace'",
            key.class_name
        )));
    }
    check_key_size(&file, &key, &target_path)?;

    let infos = file
        .streamer_infos()
        .map_err(|e| workspace_error(format!("failed to read TStreamerInfo list: {e}")))?;
    let (bytes, origin) = file.read_object(&key).map_err(|e| {
        workspace_error(format!(
            "failed to read RooWorkspace '{target_path}' bytes: {e}"
        ))
    })?;
    let dir = target_path.rsplit_once('/').map_or("", |(dir, _)| dir);
    decode_rooworkspace(&infos, &bytes, origin, Some(&file), dir).map_err(workspace_error)
}

/// The header check covers the keys of the upper directories only.
fn check_key_size(file: &RootFile<BoundedFile>, key: &Key, path: &str) -> EngineResult<()> {
    let file_len = file.source().len();
    let alloc_cap = root_header_alloc_cap_bytes();
    let (nbytes, obj_len) = (key.nbytes as u64, key.obj_len as u64);
    let end = key.seek_key.checked_add(nbytes);
    if (key.nbytes as i32) < 0
        || obj_len > ROOT_MAX_OBJECT_BYTES
        || end.is_none_or(|end| end > file_len)
    {
        return Err(workspace_error(format!(
            "corrupted ROOT header: key '{path}' fNbytes ({nbytes}) / fObjlen ({obj_len}) out of bounds for {file_len}-byte file"
        )));
    }
    if nbytes > alloc_cap || obj_len > alloc_cap {
        return Err(workspace_error(format!(
            "ROOT allocation cap exceeded: key '{path}' fNbytes ({nbytes}) / fObjlen ({obj_len}) exceeds configured {alloc_cap}-byte limit (set HEP_COMBINE_MAX_ROOT_ALLOC_BYTES to increase)"
        )));
    }
    Ok(())
}

/// `file` and `dir` say where the workspace comes from: a `RooTreeDataStore` may have its tree next to it.
fn decode_rooworkspace(
    infos: &[StreamerInfo],
    bytes: &[u8],
    origin: u64,
    file: Option<&RootFile<BoundedFile>>,
    dir: &str,
) -> Result<RooWorkspaceGraph, String> {
    on_deep_stack(|| {
        let index = Infos::new(infos);
        let mut reader = Reader::new(&index, bytes.len());
        let workspace = reader.read_top(&mut Input::new(bytes, origin), "RooWorkspace")?;
        graph::extract_workspace(&reader, reader.object(workspace)?, file, dir)
    })
}

/// Auto-detect and load any supported workspace format from disk (`.root`, `.toml`, `.json`,
/// `.hs3`, or magic-byte detection), returning [`EngineError::Io`],
/// [`EngineError::WorkspaceError`], [`EngineError::InvalidArgument`], or
/// [`EngineError::Unsupported`] directly without substring classification on file paths
/// (`ARCH-04`, `CLI-16`).
pub fn read_workspace_typed(path: &Path, ws_name: Option<&str>) -> EngineResult<RooWorkspaceGraph> {
    let file = WorkspaceFile::read(path)
        .map_err(|e| EngineError::io_with_path(path.display().to_string(), e))?;
    match file {
        WorkspaceFile::Root => read_rooworkspace_typed(path, ws_name),
        WorkspaceFile::Toml(text) => parse_declarative_toml_typed(&text, path.parent()),
        WorkspaceFile::Json(text) => parse_json_workspace_typed(&text, path.parent()),
        WorkspaceFile::Unknown(problem) => Err(EngineError::workspace("workspace", problem)),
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
    let context = if is_hs3_json(&val) { "hs3" } else { "json" };
    parse_json_value(&val, base_dir).map_err(|msg| map_declarative_error(context, msg))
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

/// Decode a `RooWorkspace` from raw decompressed `TKey` bytes using an empty streamer-info table
/// (internal fuzz/hardening test helper; exposes no `hep_root` types).
#[doc(hidden)]
pub fn parse_rooworkspace_raw_bytes(
    bytes: &[u8],
    origin: u64,
) -> Result<RooWorkspaceGraph, String> {
    decode_rooworkspace(&[], bytes, origin, None, "")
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
    decode_rooworkspace(&infos, bytes, origin, None, "")
}
