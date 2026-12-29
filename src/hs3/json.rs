//! Reading fields and lists of a [`Value`].

use std::collections::HashMap;
use std::fmt;

use serde_json::Value;

use super::{parse_optional_bound, validate_bound_pair, UNBOUNDED};

/// What a field that is missing reads as. (`value["key"]` gives this, too.)
pub(super) static NULL: Value = Value::Null;

/// The items of a JSON array, none if the value is something else.
pub(super) fn items(value: &Value) -> &[Value] {
    value.as_array().map_or(&[], Vec::as_slice)
}

/// The strings in a JSON array.
pub(super) fn strings(value: &Value) -> impl Iterator<Item = &str> {
    items(value).iter().filter_map(Value::as_str)
}

pub(super) fn owned_strings(value: &Value) -> Vec<String> {
    strings(value).map(str::to_string).collect()
}

/// The field with the first of these names that the object has.
pub(super) fn find_field<'a>(object: &'a Value, keys: &[&str]) -> Option<&'a Value> {
    keys.iter().find_map(|&key| object.get(key))
}

/// Same, with `Null` if there is none.
pub(super) fn first_field<'a>(object: &'a Value, keys: &[&str]) -> &'a Value {
    find_field(object, keys).unwrap_or(&NULL)
}

/// The named entries of a list. Of entries with the same name, the last one counts.
pub(super) fn by_name(list: &[Value]) -> HashMap<&str, &Value> {
    list.iter()
        .filter_map(|entry| Some((entry["name"].as_str()?, entry)))
        .collect()
}

pub(super) fn parse_list<T>(
    value: &Value,
    ctx: fmt::Arguments<'_>,
    (items_are, item_is): (&str, &str),
    read: impl Fn(&Value) -> Option<T>,
) -> Result<Vec<T>, String> {
    let list = value
        .as_array()
        .ok_or_else(|| format!("{ctx}: expected JSON array of {items_are}"))?;
    let read_item = |(i, item)| read(item).ok_or_else(|| format!("{ctx}[{i}]: expected {item_is}"));
    list.iter().enumerate().map(read_item).collect()
}

/// Read an array of numbers, which are finite because JSON has no others.
pub(super) fn parse_f64_vec(value: &Value, ctx: fmt::Arguments<'_>) -> Result<Vec<f64>, String> {
    parse_list(value, ctx, ("numbers", "number"), Value::as_f64)
}

pub(super) fn check_len(
    len: usize,
    expected: usize,
    ctx: fmt::Arguments<'_>,
) -> Result<(), String> {
    if len != expected {
        return Err(format!("{ctx} has {len} entries, expected {expected}"));
    }
    Ok(())
}

pub(super) fn parse_usize_vec(
    value: &Value,
    ctx: fmt::Arguments<'_>,
) -> Result<Vec<usize>, String> {
    parse_list(value, ctx, ("integers", "non-negative integer"), as_index)
}

pub(super) fn parse_string_vec(
    value: &Value,
    ctx: fmt::Arguments<'_>,
) -> Result<Vec<String>, String> {
    parse_list(value, ctx, ("strings", "string"), |item| {
        item.as_str().map(str::to_string)
    })
}

pub(super) fn as_index(value: &Value) -> Option<usize> {
    value.as_u64().map(|i| i as usize)
}

/// Read optional lower and upper bounds, which `labels` name in errors.
pub(super) fn parse_bounds(
    lo: Option<&Value>,
    hi: Option<&Value>,
    labels: [&str; 2],
    ctx: fmt::Arguments<'_>,
) -> Result<(f64, f64), String> {
    let [lo_label, hi_label] = labels;
    let lo = parse_optional_bound(lo, UNBOUNDED.0, format_args!("{ctx}{lo_label}"))?;
    let hi = parse_optional_bound(hi, UNBOUNDED.1, format_args!("{ctx}{hi_label}"))?;
    validate_bound_pair(lo, hi, ctx)
}

pub(super) fn parse_bound_pair(
    value: &Value,
    ctx: fmt::Arguments<'_>,
) -> Result<(f64, f64), String> {
    let pair = value
        .as_array()
        .ok_or_else(|| format!("{ctx}: expected [min, max] array"))?;
    parse_bounds(pair.first(), pair.get(1), ["[0]", "[1]"], ctx)
}
