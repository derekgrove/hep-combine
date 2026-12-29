//! RFC 6902 JSON patches and HEPData `pyhf` patchsets.

use std::collections::BTreeMap;

use serde_json::{Map, Value};

fn decode_json_pointer(pointer: &str) -> Result<Vec<String>, String> {
    if pointer.is_empty() {
        return Ok(Vec::new());
    }
    if !pointer.starts_with('/') {
        return Err(format!(
            "JSON pointer '{pointer}' must be empty or start with '/'"
        ));
    }
    Ok(pointer[1..]
        .split('/')
        .map(|tok| tok.replace("~1", "/").replace("~0", "~"))
        .collect())
}

/// Strictly validate an RFC 6901 §4 JSON Pointer array index (`"0"` or `[1-9][0-9]*`,
/// rejecting signs like `"+1"` and leading zeros like `"01"`, `PHYS-24`).
fn parse_rfc6901_array_index(tok: &str, ctx: &str) -> Result<usize, String> {
    let bytes = tok.as_bytes();
    if bytes.is_empty() || !bytes.iter().all(u8::is_ascii_digit) {
        return Err(format!("{ctx}: invalid array index '{tok}'"));
    }
    if bytes.len() > 1 && bytes[0] == b'0' {
        return Err(format!(
            "{ctx}: invalid RFC 6901 array index '{tok}' (leading zeros are forbidden)"
        ));
    }
    tok.parse::<usize>()
        .map_err(|_| format!("{ctx}: array index '{tok}' out of range"))
}

fn pointer_get<'a>(doc: &'a Value, tokens: &[String]) -> Result<&'a Value, String> {
    let mut cur = doc;
    for tok in tokens {
        match cur {
            Value::Object(map) => {
                cur = map
                    .get(tok)
                    .ok_or_else(|| format!("JSON pointer key '{tok}' not found"))?;
            }
            Value::Array(arr) => {
                let idx = parse_rfc6901_array_index(tok, "JSON pointer")?;
                cur = arr
                    .get(idx)
                    .ok_or_else(|| format!("JSON pointer array index {idx} out of bounds"))?;
            }
            _ => {
                return Err(format!(
                    "JSON pointer cannot traverse non-container at '{tok}'"
                ));
            }
        }
    }
    Ok(cur)
}

fn pointer_parent_mut<'a, 'b>(
    doc: &'a mut Value,
    tokens: &'b [String],
) -> Result<(&'a mut Value, &'b str), String> {
    let (last, parents) = tokens
        .split_last()
        .ok_or_else(|| "JSON pointer cannot be empty for container mutation".to_string())?;
    let mut cur = doc;
    for tok in parents {
        match cur {
            Value::Object(map) => {
                cur = map
                    .get_mut(tok)
                    .ok_or_else(|| format!("JSON pointer key '{tok}' not found"))?;
            }
            Value::Array(arr) => {
                let idx = parse_rfc6901_array_index(tok, "JSON pointer")?;
                cur = arr
                    .get_mut(idx)
                    .ok_or_else(|| format!("JSON pointer array index {idx} out of bounds"))?;
            }
            _ => {
                return Err(format!(
                    "JSON pointer cannot traverse non-container at '{tok}'"
                ));
            }
        }
    }
    Ok((cur, last.as_str()))
}

fn patch_add(doc: &mut Value, path: &str, val: Value) -> Result<(), String> {
    let tokens = decode_json_pointer(path)?;
    if tokens.is_empty() {
        *doc = val;
        return Ok(());
    }
    let (parent, key) = pointer_parent_mut(doc, &tokens)?;
    match parent {
        Value::Object(map) => {
            map.insert(key.to_string(), val);
            Ok(())
        }
        Value::Array(arr) => {
            if key == "-" {
                arr.push(val);
                Ok(())
            } else {
                let idx = parse_rfc6901_array_index(key, "patch add")?;
                if idx > arr.len() {
                    return Err(format!(
                        "patch add: index {idx} out of bounds for len {}",
                        arr.len()
                    ));
                }
                arr.insert(idx, val);
                Ok(())
            }
        }
        _ => Err(format!("patch add: parent at '{path}' is not a container")),
    }
}

fn patch_remove(doc: &mut Value, path: &str) -> Result<Value, String> {
    let tokens = decode_json_pointer(path)?;
    let (parent, key) = pointer_parent_mut(doc, &tokens)?;
    match parent {
        Value::Object(map) => map
            .shift_remove(key)
            .ok_or_else(|| format!("patch remove: key '{key}' not found at '{path}'")),
        Value::Array(arr) => {
            let idx = parse_rfc6901_array_index(key, "patch remove")?;
            if idx >= arr.len() {
                return Err(format!(
                    "patch remove: index {idx} out of bounds for len {}",
                    arr.len()
                ));
            }
            Ok(arr.remove(idx))
        }
        _ => Err(format!(
            "patch remove: parent at '{path}' is not a container"
        )),
    }
}

fn patch_replace(doc: &mut Value, path: &str, val: Value) -> Result<(), String> {
    let tokens = decode_json_pointer(path)?;
    if tokens.is_empty() {
        *doc = val;
        return Ok(());
    }
    let (parent, key) = pointer_parent_mut(doc, &tokens)?;
    match parent {
        Value::Object(map) => {
            if let Some(slot) = map.get_mut(key) {
                *slot = val;
                Ok(())
            } else {
                Err(format!("patch replace: key '{key}' not found at '{path}'"))
            }
        }
        Value::Array(arr) => {
            let idx = parse_rfc6901_array_index(key, "patch replace")?;
            let len = arr.len();
            let slot = arr
                .get_mut(idx)
                .ok_or_else(|| format!("patch replace: index {idx} out of bounds for len {len}"))?;
            *slot = val;
            Ok(())
        }
        _ => Err(format!(
            "patch replace: parent at '{path}' is not a container"
        )),
    }
}

fn apply_rfc6902_ops(doc: &mut Value, ops: &[Value]) -> Result<(), String> {
    for (i, op_val) in ops.iter().enumerate() {
        let op_obj = op_val
            .as_object()
            .ok_or_else(|| format!("apply_pyhf_patch: op[{i}] must be a JSON object"))?;
        let op = op_obj
            .get("op")
            .and_then(Value::as_str)
            .ok_or_else(|| format!("apply_pyhf_patch: op[{i}] missing 'op'"))?;
        let path = op_obj
            .get("path")
            .and_then(Value::as_str)
            .ok_or_else(|| format!("apply_pyhf_patch: op[{i}] missing 'path'"))?;
        match op {
            "add" => {
                let val = op_obj
                    .get("value")
                    .cloned()
                    .ok_or_else(|| format!("apply_pyhf_patch: op[{i}] add missing 'value'"))?;
                patch_add(doc, path, val)?;
            }
            "remove" => {
                patch_remove(doc, path)?;
            }
            "replace" => {
                let val = op_obj
                    .get("value")
                    .cloned()
                    .ok_or_else(|| format!("apply_pyhf_patch: op[{i}] replace missing 'value'"))?;
                patch_replace(doc, path, val)?;
            }
            "move" => {
                let from = op_obj
                    .get("from")
                    .and_then(Value::as_str)
                    .ok_or_else(|| format!("apply_pyhf_patch: op[{i}] move missing 'from'"))?;
                let moved = patch_remove(doc, from)?;
                patch_add(doc, path, moved)?;
            }
            "copy" => {
                let from = op_obj
                    .get("from")
                    .and_then(Value::as_str)
                    .ok_or_else(|| format!("apply_pyhf_patch: op[{i}] copy missing 'from'"))?;
                let tokens = decode_json_pointer(from)?;
                let copied = pointer_get(doc, &tokens)?.clone();
                patch_add(doc, path, copied)?;
            }
            "test" => {
                let expected = op_obj
                    .get("value")
                    .ok_or_else(|| format!("apply_pyhf_patch: op[{i}] test missing 'value'"))?;
                let tokens = decode_json_pointer(path)?;
                let actual = pointer_get(doc, &tokens)?;
                if actual != expected {
                    return Err(format!("apply_pyhf_patch: op[{i}] test failed at '{path}'"));
                }
            }
            other => {
                return Err(format!(
                    "apply_pyhf_patch: op[{i}] unknown JSON Patch op '{other}'"
                ));
            }
        }
    }
    Ok(())
}

/// Recursively sort all JSON object keys in lexicographic order so serialization produces
/// canonical JSON matching `pyhf.utils.digest` (`json.dumps(obj, sort_keys=True, separators=(",", ":"))`).
pub(super) fn canonicalize_json_value(val: &Value) -> Value {
    match val {
        Value::Object(map) => {
            let sorted: BTreeMap<&str, Value> = map
                .iter()
                .map(|(k, v)| (k.as_str(), canonicalize_json_value(v)))
                .collect();
            let mut out = Map::with_capacity(sorted.len());
            for (k, v) in sorted {
                out.insert(k.to_string(), v);
            }
            Value::Object(out)
        }
        Value::Array(arr) => Value::Array(arr.iter().map(canonicalize_json_value).collect()),
        other => other.clone(),
    }
}

/// Compute the canonical SHA-256 hex digest of a `pyhf` JSON workspace value matching
/// `pyhf.utils.digest(obj, algorithm="sha256")` (sorted keys, compact separators `","` / `":"`).
fn pyhf_value_sha256(doc: &Value) -> Result<String, String> {
    let canonical = canonicalize_json_value(doc);
    let compact = serde_json::to_string(&canonical)
        .map_err(|e| format!("pyhf_workspace_sha256: failed to serialize canonical JSON: {e}"))?;
    Ok(crate::provenance::sha256_hex(compact.as_bytes()))
}

/// Compute the canonical SHA-256 hex digest of a `pyhf` JSON workspace string matching
/// `pyhf.utils.digest(..., algorithm="sha256")` (`PHYS-12`).
pub fn pyhf_workspace_sha256(workspace_json: &str) -> Result<String, String> {
    let doc: Value = serde_json::from_str(workspace_json)
        .map_err(|e| format!("pyhf_workspace_sha256: invalid JSON: {e}"))?;
    pyhf_value_sha256(&doc)
}

/// Verify `metadata.digests.sha256` on a `pyhf` patchset/patch object against `base_doc` (`PHYS-12`).
fn verify_patchset_digests(base_doc: &Value, patch_obj: &Value, ctx: &str) -> Result<(), String> {
    let Some(digests) = patch_obj
        .get("metadata")
        .and_then(|m| m.get("digests"))
        .and_then(Value::as_object)
    else {
        return Ok(());
    };
    if digests.is_empty() {
        return Ok(());
    }
    if let Some(expected) = digests.get("sha256").and_then(Value::as_str) {
        let actual = pyhf_value_sha256(base_doc)?;
        if !actual.eq_ignore_ascii_case(expected) {
            return Err(format!(
                "{ctx}: base workspace SHA-256 digest mismatch (patchset metadata.digests.sha256 expects '{expected}', computed '{actual}'); pass verify_digest=false to override"
            ));
        }
        return Ok(());
    }
    let algs: Vec<&str> = digests.keys().map(String::as_str).collect();
    Err(format!(
        "{ctx}: patchset metadata.digests specifies unsupported algorithm(s) [{}] without 'sha256'; pass verify_digest=false to override",
        algs.join(", ")
    ))
}

/// Apply an RFC 6902 `pyhf` JSON patch (or single-patch HEPData patch object) to a background-only
/// `pyhf` workspace JSON string, verifying `metadata.digests.sha256` when `verify_digest` is `true`
/// (`PHYS-12`).
pub fn apply_pyhf_patch_with_options(
    base_json: &str,
    patch_json: &str,
    verify_digest: bool,
) -> Result<String, String> {
    let mut doc: Value = serde_json::from_str(base_json)
        .map_err(|e| format!("apply_pyhf_patch: invalid base JSON: {e}"))?;
    let patch_val: Value = serde_json::from_str(patch_json)
        .map_err(|e| format!("apply_pyhf_patch: invalid patch JSON: {e}"))?;

    if verify_digest && patch_val.is_object() {
        verify_patchset_digests(&doc, &patch_val, "apply_pyhf_patch")?;
    }

    let ops: &[Value] = if let Some(arr) = patch_val.as_array() {
        arr.as_slice()
    } else if let Some(arr) = patch_val.get("patch").and_then(Value::as_array) {
        arr.as_slice()
    } else if let Some(patches) = patch_val.get("patches").and_then(Value::as_array) {
        if patches.len() != 1 {
            return Err(format!(
                "apply_pyhf_patch: patchset contains {} patches; use apply_pyhf_patchset to select one by name",
                patches.len()
            ));
        }
        if verify_digest {
            verify_patchset_digests(&doc, &patches[0], "apply_pyhf_patch")?;
        }
        patches[0]
            .get("patch")
            .and_then(Value::as_array)
            .map(Vec::as_slice)
            .ok_or_else(|| "apply_pyhf_patch: patchset entry missing 'patch' array".to_string())?
    } else {
        return Err(
            "apply_pyhf_patch: patch JSON must be an RFC 6902 array or object with 'patch'"
                .to_string(),
        );
    };

    apply_rfc6902_ops(&mut doc, ops)?;
    serde_json::to_string_pretty(&doc)
        .map_err(|e| format!("apply_pyhf_patch: failed to serialize patched JSON: {e}"))
}

/// Apply an RFC 6902 `pyhf` JSON patch (or single-patch HEPData patch object) to a background-only
/// `pyhf` workspace JSON string, returning the patched workspace JSON string.
///
/// Verifies `metadata.digests.sha256` against canonicalized JSON when present; call
/// [`apply_pyhf_patch_with_options`] with `verify_digest = false` to explicitly opt out.
pub fn apply_pyhf_patch(base_json: &str, patch_json: &str) -> Result<String, String> {
    apply_pyhf_patch_with_options(base_json, patch_json, true)
}

/// Select a named signal patch (`metadata.name == patch_name`) from an ATLAS/HEPData `pyhf`
/// `patchset.json` and apply it to `base_json`, verifying `metadata.digests.sha256` when
/// `verify_digest` is `true` (`PHYS-12`).
pub fn apply_pyhf_patchset_with_options(
    base_json: &str,
    patchset_json: &str,
    patch_name: &str,
    verify_digest: bool,
) -> Result<String, String> {
    let mut doc: Value = serde_json::from_str(base_json)
        .map_err(|e| format!("apply_pyhf_patchset: invalid base JSON: {e}"))?;
    let ps: Value = serde_json::from_str(patchset_json)
        .map_err(|e| format!("apply_pyhf_patchset: invalid patchset JSON: {e}"))?;
    if verify_digest {
        verify_patchset_digests(&doc, &ps, "apply_pyhf_patchset")?;
    }
    let patches = ps
        .get("patches")
        .and_then(Value::as_array)
        .ok_or_else(|| "apply_pyhf_patchset: missing 'patches' array".to_string())?;

    let entry = patches
        .iter()
        .find(|p| {
            p.get("metadata")
                .and_then(|m| m.get("name"))
                .and_then(Value::as_str)
                == Some(patch_name)
                || p.get("name").and_then(Value::as_str) == Some(patch_name)
        })
        .ok_or_else(|| {
            format!("apply_pyhf_patchset: patch '{patch_name}' not found in patchset")
        })?;
    if verify_digest {
        verify_patchset_digests(&doc, entry, "apply_pyhf_patchset")?;
    }
    let ops = entry
        .get("patch")
        .and_then(Value::as_array)
        .ok_or_else(|| {
            format!("apply_pyhf_patchset: patch '{patch_name}' missing 'patch' array")
        })?;

    apply_rfc6902_ops(&mut doc, ops)?;
    serde_json::to_string_pretty(&doc)
        .map_err(|e| format!("apply_pyhf_patchset: failed to serialize patched JSON: {e}"))
}

/// Select a named signal patch (`metadata.name == patch_name`) from an ATLAS/HEPData `pyhf`
/// `patchset.json` and apply it to `base_json`.
///
/// Verifies `metadata.digests.sha256` against canonicalized JSON when present; call
/// [`apply_pyhf_patchset_with_options`] with `verify_digest = false` to explicitly opt out.
pub fn apply_pyhf_patchset(
    base_json: &str,
    patchset_json: &str,
    patch_name: &str,
) -> Result<String, String> {
    apply_pyhf_patchset_with_options(base_json, patchset_json, patch_name, true)
}
