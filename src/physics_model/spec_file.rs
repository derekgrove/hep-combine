//! Reading the TOML/JSON specifications of declarative physics models, transfer factors and EFT tables.

use std::path::Path;

use serde_json::{Map, Number, Value};

use crate::physics_model::parse_f64_or_inf;

/// A TOML table or JSON object.
pub(crate) type Table = Map<String, Value>;

/// Parse the TOML `text` of a specification; `what` names it in errors.
pub(crate) fn parse_toml(text: &str, what: &str) -> Result<Value, String> {
    let table: toml::Table = text
        .parse()
        .map_err(|e| format!("failed to parse {what} TOML: {e}"))?;
    toml_to_json(&toml::Value::Table(table))
}

/// Parse the JSON `text` of a specification; `what` names it in errors.
pub(crate) fn parse_json(text: &str, what: &str) -> Result<Value, String> {
    serde_json::from_str(text).map_err(|e| format!("failed to parse {what} JSON: {e}"))
}

/// Read a specification: JSON if the file is named `.json` or starts with `{`, which no TOML file does.
pub(crate) fn load(path: &Path, what: &str) -> Result<Value, String> {
    let text = std::fs::read_to_string(path)
        .map_err(|e| format!("failed to read {}: {e}", path.display()))?;
    let is_json = path
        .extension()
        .is_some_and(|e| e.eq_ignore_ascii_case("json"));
    if is_json || text.trim_start().starts_with('{') {
        parse_json(&text, what)
    } else {
        parse_toml(&text, what)
    }
}

/// Convert a `toml::Value` into a `serde_json::Value` so TOML and JSON parsers share one validated loader.
pub(crate) fn toml_to_json(val: &toml::Value) -> Result<Value, String> {
    Ok(match val {
        toml::Value::String(s) => Value::String(s.clone()),
        toml::Value::Integer(n) => Value::Number(Number::from(*n)),
        toml::Value::Float(f) => Number::from_f64(*f)
            .map(Value::Number)
            .ok_or_else(|| format!("non-finite float {f} in TOML"))?,
        toml::Value::Boolean(b) => Value::Bool(*b),
        toml::Value::Datetime(dt) => Value::String(dt.to_string()),
        toml::Value::Array(items) => {
            Value::Array(items.iter().map(toml_to_json).collect::<Result<_, _>>()?)
        }
        toml::Value::Table(table) => Value::Object(
            table
                .iter()
                .map(|(key, v)| Ok((key.clone(), toml_to_json(v)?)))
                .collect::<Result<_, String>>()?,
        ),
    })
}

/// The value of the first of `keys` that is there.
pub(crate) fn first_of<'v>(table: &'v Table, keys: &[&str]) -> Option<&'v Value> {
    keys.iter().find_map(|&key| table.get(key))
}

/// [`first_of`] when that value is a string.
pub(crate) fn text_of(table: &Table, keys: &[&str]) -> Option<String> {
    first_of(table, keys)?.as_str().map(str::to_string)
}

/// [`first_of`] when that value is a number.
pub(crate) fn number_of(table: &Table, keys: &[&str]) -> Option<f64> {
    first_of(table, keys)?.as_f64()
}

/// A number, or a string such as `"inf"` for what JSON has no number for.
pub(crate) fn number_or_inf(value: &Value) -> Option<f64> {
    value
        .as_f64()
        .or_else(|| parse_f64_or_inf(value.as_str()?).ok())
}
