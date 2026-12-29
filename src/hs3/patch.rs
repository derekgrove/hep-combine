//! RFC 6902 JSON patches and HEPData `pyhf` patchsets.

use std::collections::BTreeMap;

use serde::de::IgnoredAny;
use serde_json::Value;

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

fn pointer_get<'a>(doc: &'a mut Value, tokens: &[String]) -> Result<&'a mut Value, String> {
    let mut cur = doc;
    for tok in tokens {
        cur = match cur {
            Value::Object(map) => map
                .get_mut(tok)
                .ok_or_else(|| format!("JSON pointer key '{tok}' not found"))?,
            Value::Array(arr) => {
                let idx = parse_rfc6901_array_index(tok, "JSON pointer")?;
                arr.get_mut(idx)
                    .ok_or_else(|| format!("JSON pointer array index {idx} out of bounds"))?
            }
            _ => {
                return Err(format!(
                    "JSON pointer cannot traverse non-container at '{tok}'"
                ));
            }
        };
    }
    Ok(cur)
}

fn pointer_parent<'a, 'b>(
    doc: &'a mut Value,
    tokens: &'b [String],
) -> Result<(&'a mut Value, &'b str), String> {
    let (last, parents) = tokens
        .split_last()
        .ok_or_else(|| "JSON pointer cannot be empty for container mutation".to_string())?;
    Ok((pointer_get(doc, parents)?, last.as_str()))
}

fn patch_add(doc: &mut Value, path: &str, val: Value) -> Result<(), String> {
    let tokens = decode_json_pointer(path)?;
    if tokens.is_empty() {
        *doc = val;
        return Ok(());
    }
    let (parent, key) = pointer_parent(doc, &tokens)?;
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
    let (parent, key) = pointer_parent(doc, &tokens)?;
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
    let (parent, key) = pointer_parent(doc, &tokens)?;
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

/// Equality as RFC 6902 defines it: numbers are compared by value, so that `1` equals `1.0`.
fn is_equal(a: &Value, b: &Value) -> bool {
    match (a, b) {
        (Value::Number(x), Value::Number(y)) if x.is_f64() != y.is_f64() => {
            x.as_f64() == y.as_f64()
        }
        (Value::Array(a), Value::Array(b)) => {
            a.len() == b.len() && a.iter().zip(b).all(|(a, b)| is_equal(a, b))
        }
        (Value::Object(a), Value::Object(b)) => {
            let has_equal = |(key, a)| b.get(key).is_some_and(|b| is_equal(a, b));
            a.len() == b.len() && a.iter().all(has_equal)
        }
        _ => a == b,
    }
}

fn apply_rfc6902_ops(doc: &mut Value, ops: &[Value]) -> Result<(), String> {
    for (i, op_val) in ops.iter().enumerate() {
        if !op_val.is_object() {
            return Err(format!("apply_pyhf_patch: op[{i}] must be a JSON object"));
        }
        let text = |key: &str| op_val[key].as_str();
        let op = text("op").ok_or_else(|| format!("apply_pyhf_patch: op[{i}] missing 'op'"))?;
        let path =
            text("path").ok_or_else(|| format!("apply_pyhf_patch: op[{i}] missing 'path'"))?;
        let missing = |key: &str| format!("apply_pyhf_patch: op[{i}] {op} missing '{key}'");
        let value = || op_val.get("value").ok_or_else(|| missing("value"));
        let from = || text("from").ok_or_else(|| missing("from"));
        match op {
            "add" => patch_add(doc, path, value()?.clone())?,
            "remove" => {
                patch_remove(doc, path)?;
            }
            "replace" => patch_replace(doc, path, value()?.clone())?,
            "move" => {
                let moved = patch_remove(doc, from()?)?;
                patch_add(doc, path, moved)?;
            }
            "copy" => {
                let tokens = decode_json_pointer(from()?)?;
                let copied = pointer_get(doc, &tokens)?.clone();
                patch_add(doc, path, copied)?;
            }
            "test" => {
                let expected = value()?;
                let tokens = decode_json_pointer(path)?;
                if !is_equal(pointer_get(doc, &tokens)?, expected) {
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

/// Starts a string that stands for a number in the output of [`mark_numbers`].
const NUMBER_MARK: char = '\0';

/// Replace the numbers in a JSON text by marked strings that hold them as Python writes them.
/// (`serde_json` can be off by one unit in the last place when it reads a float.)
fn mark_numbers(json: &str) -> String {
    let mut out = String::with_capacity(2 * json.len());
    let mut rest = json;
    while let Some(start) = rest.find(|c: char| c == '"' || c == '-' || c.is_ascii_digit()) {
        out.push_str(&rest[..start]);
        rest = &rest[start..];
        let is_string = rest.starts_with('"');
        let len = if is_string {
            let mut is_escaped = false;
            let closing_quote = rest.bytes().skip(1).position(|b| {
                let is_closing = b == b'"' && !is_escaped;
                is_escaped = b == b'\\' && !is_escaped;
                is_closing
            });
            closing_quote.map(|n| n + 2)
        } else {
            rest.find(|c: char| !(c.is_ascii_digit() || "+-.eE".contains(c)))
        };
        let (token, after) = rest.split_at(len.unwrap_or(rest.len()));
        rest = after;
        let is_float = token.contains(['.', 'e', 'E']);
        match token.parse::<f64>() {
            _ if is_string => out.push_str(token),
            Ok(value) if is_float && value.is_finite() => {
                out += &format!("\"\\u0000{}\"", python_float(value));
            }
            Ok(_) if !is_float => {
                let integer = if token == "-0" { "0" } else { token };
                out += &format!("\"\\u0000{integer}\"");
            }
            // No number, or too large: an error when the text is parsed.
            _ => out.push_str(token),
        }
    }
    out + rest
}

/// `repr(value)` of Python: `0.0001`, `1e-05`, `100000.0`, `1.5e+16`.
fn python_float(value: f64) -> String {
    let scientific = format!("{value:e}");
    let exponent = scientific.split_once('e');
    let exponent = exponent.and_then(|(_, exponent)| exponent.parse::<i32>().ok());
    let is_scientific = exponent.is_some_and(|exponent| !(-4..16).contains(&exponent));
    let shortest = if is_scientific {
        scientific
    } else {
        format!("{value:?}")
    };
    // If two shortest notations are equally near, Python takes the one with an even last digit. Rust
    // does so only for a given number of decimals: 1125899906842624.2(5), 2.980232238769531(25)e-08
    let digits = shortest.split('e').next().unwrap_or_default();
    let n_decimals = digits
        .split_once('.')
        .map_or(0, |(_, decimals)| decimals.len());
    let nearest = if is_scientific {
        format!("{value:.n_decimals$e}")
    } else {
        format!("{value:.n_decimals$}")
    };
    let is_exact = nearest.parse() == Ok(value);
    let text = if is_exact { nearest } else { shortest };
    match text.split_once('e') {
        Some((digits, exponent)) => {
            let size = exponent.trim_start_matches('-');
            let sign = if size == exponent { '+' } else { '-' };
            format!("{digits}e{sign}{size:0>2}")
        }
        None => text,
    }
}

/// Write a JSON value with marked numbers like `json.dumps(obj, sort_keys=True, ensure_ascii=False)`.
fn write_python_json(out: &mut String, value: &Value) {
    match value {
        Value::Array(items) => {
            out.push('[');
            for (i, item) in items.iter().enumerate() {
                out.push_str(if i > 0 { ", " } else { "" });
                write_python_json(out, item);
            }
            out.push(']');
        }
        Value::Object(map) => {
            out.push('{');
            let sorted: BTreeMap<&String, &Value> = map.iter().collect();
            for (i, (key, item)) in sorted.into_iter().enumerate() {
                out.push_str(if i > 0 { ", " } else { "" });
                *out += &format!("{}: ", Value::from(key.as_str()));
                write_python_json(out, item);
            }
            out.push('}');
        }
        Value::String(text) if text.starts_with(NUMBER_MARK) => {
            out.push_str(text.trim_start_matches(NUMBER_MARK));
        }
        _ => *out += &value.to_string(),
    }
}

/// Compute the canonical SHA-256 hex digest of a `pyhf` JSON workspace string matching
/// `pyhf.utils.digest(..., algorithm="sha256")` (`PHYS-12`).
pub fn pyhf_workspace_sha256(workspace_json: &str) -> Result<String, String> {
    let invalid = |e| format!("pyhf_workspace_sha256: invalid JSON: {e}");
    let _: IgnoredAny = serde_json::from_str(workspace_json).map_err(invalid)?;
    let doc = serde_json::from_str(&mark_numbers(workspace_json)).map_err(invalid)?;
    let mut text = String::new();
    write_python_json(&mut text, &doc);
    Ok(crate::provenance::sha256_hex(text.as_bytes()))
}

/// Verify `metadata.digests.sha256` on a `pyhf` patchset/patch object against `base_json` (`PHYS-12`).
fn verify_patchset_digests(base_json: &str, patch_obj: &Value, ctx: &str) -> Result<(), String> {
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
        let actual = pyhf_workspace_sha256(base_json)?;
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
        verify_patchset_digests(base_json, &patch_val, "apply_pyhf_patch")?;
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
            verify_patchset_digests(base_json, &patches[0], "apply_pyhf_patch")?;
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
/// Verifies `metadata.digests.sha256` against the text that `pyhf` hashes when present; call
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
        verify_patchset_digests(base_json, &ps, "apply_pyhf_patchset")?;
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
        verify_patchset_digests(base_json, entry, "apply_pyhf_patchset")?;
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
/// Verifies `metadata.digests.sha256` against the text that `pyhf` hashes when present; call
/// [`apply_pyhf_patchset_with_options`] with `verify_digest = false` to explicitly opt out.
pub fn apply_pyhf_patchset(
    base_json: &str,
    patchset_json: &str,
    patch_name: &str,
) -> Result<String, String> {
    apply_pyhf_patchset_with_options(base_json, patchset_json, patch_name, true)
}
