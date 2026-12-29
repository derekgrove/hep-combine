//! `validation.json` as CombineHarvester writes it, and the text summary.
//!
//! The file is written by `ValidateCards` with `outfile << std::setw(4) << output_js << std::endl`: nlohmann::json
//! with four-space indentation, object keys in `std::map` order (sorted bytewise), and doubles as nlohmann's
//! `to_chars` prints them (shortest round-trip digits; `1.0`, `0.0001`, `1e-05`, `1e+16`; NaN and infinities as
//! `null`). nlohmann's digits come from Grisu2, which is shortest in all but rare cases; here they are Rust's
//! shortest digits, so a number can (rarely) print with a different but equal last digit.
//!
//! The summary's official block is `ValidateDatacards.py`'s, line for line, including how its `print` calls join
//! their arguments with spaces and how `json.dumps` writes the lists.

use std::collections::BTreeMap;

use super::{Finding, Layer, Report, Severity, Value, RULES};
use serde_json::{json, Value as Json};

/// A JSON tree with nlohmann's distinction between integers and doubles.
#[derive(Debug, Clone, PartialEq)]
pub enum Tree {
    Object(BTreeMap<String, Tree>),
    Array(Vec<Tree>),
    Number(f64),
    Integer(i64),
    Text(String),
    Null,
}

impl Tree {
    fn object(&mut self) -> &mut BTreeMap<String, Tree> {
        if !matches!(self, Tree::Object(_)) {
            *self = Tree::Object(BTreeMap::new());
        }
        match self {
            Tree::Object(m) => m,
            _ => unreachable!(),
        }
    }

    /// `self[key]`, made an object if it is not one (as nlohmann's `operator[]` on null).
    fn at(&mut self, key: &str) -> &mut Tree {
        self.object().entry(key.to_string()).or_insert(Tree::Null)
    }

    /// `push_back`, made an array if it is not one.
    fn push(&mut self, v: Tree) {
        if !matches!(self, Tree::Array(_)) {
            *self = Tree::Array(Vec::new());
        }
        if let Tree::Array(a) = self {
            a.push(v);
        }
    }
}

fn value_tree(v: &Value) -> Tree {
    match v {
        Value::Number(x) => Tree::Number(*x),
        Value::Integer(i) => Tree::Integer(*i),
        Value::Text(s) => Tree::Text(s.clone()),
    }
}

/// The `validation.json` tree of the official findings, nested as `ValidationTools.cc` nests them.
pub fn official_tree<'a>(findings: impl Iterator<Item = &'a Finding>) -> Tree {
    let mut root = Tree::Null;
    for f in findings {
        let a = &f.at;
        let (c, p, n) = (
            a.channel.as_deref().unwrap_or(""),
            a.process.as_deref().unwrap_or(""),
            a.nuisance.as_deref().unwrap_or(""),
        );
        match f.rule {
            // jsobj[rule][name][bin][process] = {fields}
            "uncertVarySameDirect"
            | "uncertTemplSame"
            | "emptySystematicShape"
            | "largeNormEff"
            | "smallShapeEff"
            | "smallShapeEff1bin" => {
                let fields = f
                    .values
                    .iter()
                    .map(|(k, v)| (k.to_string(), value_tree(v)))
                    .collect();
                *root.at(f.rule).at(n).at(c).at(p) = Tree::Object(fields);
            }
            // jsobj[rule][bin].push_back(process)
            "emptyProcessShape" => root.at(f.rule).at(c).push(Tree::Text(p.to_string())),
            // jsobj[rule][bin].push_back(i)
            "emptyBkgBin" | "largeBinError" => root
                .at(f.rule)
                .at(c)
                .push(Tree::Integer(a.bin.unwrap_or(0) as i64)),
            // jsobj[rule][bin][process] = "NoSumw2Defined" | "BinErrorIsSqrtN"
            "binErrorIsNotSumw2" => {
                *root.at(f.rule).at(c).at(p) =
                    f.value("error").map(value_tree).unwrap_or(Tree::Null)
            }
            // jsobj[rule][bin][process] = {sigrate_tot, procrate}
            "smallSignalProc" => {
                let fields = f
                    .values
                    .iter()
                    .map(|(k, v)| (k.to_string(), value_tree(v)))
                    .collect();
                *root.at(f.rule).at(c).at(p) = Tree::Object(fields);
            }
            _ => {}
        }
    }
    root
}

/// The tree as a `serde_json` value (NaN and infinities as null, as nlohmann writes them).
pub fn tree_to_json(t: &Tree) -> Json {
    match t {
        Tree::Object(m) => Json::Object(
            m.iter()
                .map(|(k, v)| (k.clone(), tree_to_json(v)))
                .collect(),
        ),
        Tree::Array(a) => Json::Array(a.iter().map(tree_to_json).collect()),
        Tree::Number(x) => serde_json::Number::from_f64(*x)
            .map(Json::Number)
            .unwrap_or(Json::Null),
        Tree::Integer(i) => json!(i),
        Tree::Text(s) => json!(s),
        Tree::Null => Json::Null,
    }
}

/// The shortest round-trip decimal digits of a finite, nonzero |x| and the position of the decimal point:
/// |x| = 0.d1d2...dk x 10^point.
fn digits(x: f64) -> (String, i32) {
    let s = format!("{:e}", x.abs());
    let (mantissa, exponent) = s.split_once('e').expect("{:e} has an exponent");
    let digits: String = mantissa.chars().filter(|c| *c != '.').collect();
    (
        digits,
        exponent.parse::<i32>().expect("an integer exponent") + 1,
    )
}

fn exponent_part(e: i32) -> String {
    format!("{}{:02}", if e < 0 { '-' } else { '+' }, e.abs())
}

/// A double as nlohmann::json's `dump` prints it (`to_chars` with exponents from -4 to 15 in fixed notation).
pub fn nlohmann_number(x: f64) -> String {
    if !x.is_finite() {
        return "null".into();
    }
    if x == 0.0 {
        return if x.is_sign_negative() {
            "-0.0".into()
        } else {
            "0.0".into()
        };
    }
    let sign = if x < 0.0 { "-" } else { "" };
    let (d, n) = digits(x);
    let k = d.len() as i32;
    let body = if k <= n && n <= 15 {
        format!("{d}{}.0", "0".repeat((n - k) as usize))
    } else if 0 < n && n <= 15 {
        format!("{}.{}", &d[..n as usize], &d[n as usize..])
    } else if -4 < n && n <= 0 {
        format!("0.{}{d}", "0".repeat((-n) as usize))
    } else if k == 1 {
        format!("{d}e{}", exponent_part(n - 1))
    } else {
        format!("{}.{}e{}", &d[..1], &d[1..], exponent_part(n - 1))
    };
    format!("{sign}{body}")
}

/// A float as Python's `repr` prints it (fixed notation for 1e-4 <= |x| < 1e16).
pub fn python_repr(x: f64) -> String {
    if x.is_nan() {
        return "NaN".into(); // json.dumps' spelling
    }
    if x.is_infinite() {
        return if x > 0.0 {
            "Infinity".into()
        } else {
            "-Infinity".into()
        };
    }
    if x == 0.0 {
        return if x.is_sign_negative() {
            "-0.0".into()
        } else {
            "0.0".into()
        };
    }
    let sign = if x < 0.0 { "-" } else { "" };
    let (d, n) = digits(x);
    let k = d.len() as i32;
    let body = if -4 < n && n <= 16 {
        if n <= 0 {
            format!("0.{}{d}", "0".repeat((-n) as usize))
        } else if k <= n {
            format!("{d}{}.0", "0".repeat((n - k) as usize))
        } else {
            format!("{}.{}", &d[..n as usize], &d[n as usize..])
        }
    } else if k == 1 {
        format!("{d}e{}", exponent_part(n - 1))
    } else {
        format!("{}.{}e{}", &d[..1], &d[1..], exponent_part(n - 1))
    };
    format!("{sign}{body}")
}

fn nlohmann_string(s: &str) -> String {
    let mut out = String::from("\"");
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\u{8}' => out.push_str("\\b"),
            '\u{c}' => out.push_str("\\f"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

fn dump(t: &Tree, level: usize, out: &mut String) {
    let pad = |l: usize| " ".repeat(4 * l);
    match t {
        Tree::Object(m) if m.is_empty() => out.push_str("{}"),
        Tree::Object(m) => {
            out.push_str("{\n");
            for (i, (k, v)) in m.iter().enumerate() {
                out.push_str(&pad(level + 1));
                out.push_str(&nlohmann_string(k));
                out.push_str(": ");
                dump(v, level + 1, out);
                out.push_str(if i + 1 < m.len() { ",\n" } else { "\n" });
            }
            out.push_str(&pad(level));
            out.push('}');
        }
        Tree::Array(a) if a.is_empty() => out.push_str("[]"),
        Tree::Array(a) => {
            out.push_str("[\n");
            for (i, v) in a.iter().enumerate() {
                out.push_str(&pad(level + 1));
                dump(v, level + 1, out);
                out.push_str(if i + 1 < a.len() { ",\n" } else { "\n" });
            }
            out.push_str(&pad(level));
            out.push(']');
        }
        Tree::Number(x) => out.push_str(&nlohmann_number(*x)),
        Tree::Integer(i) => out.push_str(&i.to_string()),
        Tree::Text(s) => out.push_str(&nlohmann_string(s)),
        Tree::Null => out.push_str("null"),
    }
}

/// `std::setw(4) << json << std::endl`.
pub fn nlohmann(t: &Tree) -> String {
    let mut out = String::new();
    dump(t, 0, &mut out);
    out.push('\n');
    out
}

/// Python's `json.dumps` (default separators, `ensure_ascii`).
fn python_dumps(t: &Tree) -> String {
    match t {
        Tree::Object(m) => format!(
            "{{{}}}",
            m.iter()
                .map(|(k, v)| format!("{}: {}", python_string(k), python_dumps(v)))
                .collect::<Vec<_>>()
                .join(", ")
        ),
        Tree::Array(a) => format!(
            "[{}]",
            a.iter().map(python_dumps).collect::<Vec<_>>().join(", ")
        ),
        Tree::Number(x) if !x.is_finite() => "null".into(), // written as null by nlohmann, read back as None
        Tree::Number(x) => python_repr(*x),
        Tree::Integer(i) => i.to_string(),
        Tree::Text(s) => python_string(s),
        Tree::Null => "null".into(),
    }
}

fn python_string(s: &str) -> String {
    let mut out = String::from("\"");
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '\u{8}' => out.push_str("\\b"),
            '\u{c}' => out.push_str("\\f"),
            c if (c as u32) < 0x20 || (c as u32) > 0x7e => {
                let mut buf = [0u16; 2];
                for unit in c.encode_utf16(&mut buf) {
                    out.push_str(&format!("\\u{unit:04x}"));
                }
            }
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

fn entries(t: &Tree) -> Vec<(&String, &Tree)> {
    match t {
        Tree::Object(m) => m.iter().collect(),
        _ => Vec::new(),
    }
}

fn len(t: &Tree) -> usize {
    match t {
        Tree::Object(m) => m.len(),
        Tree::Array(a) => a.len(),
        _ => 0,
    }
}

/// `ValidateDatacards.py`'s report of `data` (the loaded `validation.json`) at `level` > 0.
fn python_block(
    data: &Tree,
    level: u8,
    check_uncert_over: f64,
    report_bin_err_over: f64,
) -> Vec<String> {
    let mut out = vec![
        "================================".to_string(),
        "=======Validation results=======".into(),
        "================================".into(),
    ];
    if len(data) == 0 {
        out.push(">>>There were no warnings".into());
        return out;
    }
    let get = |key: &str| match data {
        Tree::Object(m) => m.get(key),
        _ => None,
    };
    let print_uncertainty = |out: &mut Vec<String>, key: &str, msg: &str| {
        let Some(js) = get(key) else {
            out.push(format!(">>>There were no warnings of type  {msg}"));
            return;
        };
        let per: Vec<(&String, usize)> = entries(js)
            .into_iter()
            .map(|(u, bins)| (u, entries(bins).iter().map(|(_, procs)| len(procs)).sum()))
            .collect();
        out.push(format!(
            ">>>There were  {} warnings of type  {msg}",
            per.iter().map(|(_, n)| n).sum::<usize>()
        ));
        if level > 1 {
            for ((u, n), (_, bins)) in per.iter().zip(entries(js)) {
                out.push(format!(
                    "    For uncertainty {u} there were  {n}  such warnings"
                ));
                if level > 2 {
                    for (b, procs) in entries(bins) {
                        let names = Tree::Array(
                            entries(procs)
                                .iter()
                                .map(|(p, _)| Tree::Text(p.to_string()))
                                .collect(),
                        );
                        out.push(format!(
                            "        In bin  {b} the affected processes are:  {}",
                            python_dumps(&names)
                        ));
                    }
                }
            }
        }
    };
    let print_by_bin = |out: &mut Vec<String>, key: &str, msg: &str, info: bool, what: &str| {
        let Some(js) = get(key) else {
            out.push(format!(
                ">>>There were no {} of type  {msg}",
                if info { "alerts" } else { "warnings" }
            ));
            return;
        };
        let total: usize = entries(js).iter().map(|(_, v)| len(v)).sum();
        out.push(if info {
            format!(">>>INFO: there were  {total}  alerts of type  {msg}")
        } else {
            format!(">>>There were  {total} warnings of type  {msg}")
        });
        if level > 1 {
            for (b, v) in entries(js) {
                let noun = if info { "alerts" } else { "warnings" };
                out.push(format!(
                    "    For bin {b} there were  {}  such {noun}. The affected {what} are:  {}",
                    len(v),
                    python_dumps(v)
                ));
            }
        }
    };
    print_uncertainty(
        &mut out,
        "uncertVarySameDirect",
        "'up/down templates vary the yield in the same direction'",
    );
    print_uncertainty(
        &mut out,
        "uncertTemplSame",
        "'up/down templates are identical'",
    );
    print_uncertainty(
        &mut out,
        "emptySystematicShape",
        "'At least one of the up/down systematic uncertainty templates is empty'",
    );
    print_uncertainty(
        &mut out,
        "largeNormEff",
        &format!(
            "'Uncertainty has normalisation effect of more than {:.1}%'",
            check_uncert_over * 100.0
        ),
    );
    print_uncertainty(
        &mut out,
        "smallShapeEff",
        "'Uncertainty probably has no genuine shape effect'",
    );
    print_by_bin(
        &mut out,
        "emptyProcessShape",
        "'Empty process'",
        false,
        "processes",
    );
    print_by_bin(
        &mut out,
        "emptyBkgBin",
        "'Bins of the template empty in background'",
        false,
        "bins of the template",
    );
    print_by_bin(
        &mut out,
        "binErrorIsNotSumw2",
        "'Histogram bin errors are not sqrt(sumw2), needed for accurate bin-by-bin uncertainties'",
        false,
        "processes",
    );
    print_by_bin(
        &mut out,
        "largeBinError",
        &format!(
            "'Bins of the background template have a relative bin error larger than {:.1}%'",
            report_bin_err_over * 100.0
        ),
        false,
        "bins of the template",
    );
    print_by_bin(
        &mut out,
        "smallSignalProc",
        "'Small signal process'",
        true,
        "processes",
    );
    print_by_bin(
        &mut out,
        "smallShapeEff1bin",
        "'Shape uncertainties with 1 bin only. You can consider replacing them with lnN'",
        true,
        "processes",
    );
    out
}

fn place(f: &Finding) -> String {
    match (f.at.line, f.at.columns) {
        (Some(l), Some((a, b))) => format!(" [line {l}, columns {a}-{b}]"),
        (Some(l), None) => format!(" [line {l}]"),
        _ => String::new(),
    }
}

/// The text summary (see `Report::summary`).
pub fn summary(r: &Report, level: u8) -> String {
    if level == 0 {
        return String::new();
    }
    let count = |s: Severity| r.findings.iter().filter(|f| f.severity == s).count();
    let mut out = vec![format!(
        "hep-combine validate: {}\n  {} errors, {} warnings, {} infos{}",
        r.card,
        count(Severity::Error),
        count(Severity::Warning),
        count(Severity::Info),
        if r.shape_card {
            ""
        } else {
            "; not a shape card for CombineHarvester, so its template checks were skipped"
        }
    )];
    out.extend(python_block(
        &r.official_tree(),
        level,
        r.options.check_uncert_over,
        r.options.report_bin_err_over,
    ));
    out.push("================================".into());
    out.push("=======hep-combine checks===========".into());
    out.push("================================".into());
    let shown = match level {
        1 => 1,
        2 => 10,
        _ => usize::MAX,
    };
    let mut any = false;
    for rule in RULES.iter().filter(|r| r.layer != Layer::Official) {
        let list: Vec<&Finding> = r.of(rule.code).collect();
        if list.is_empty() {
            continue;
        }
        any = true;
        let worst = list.iter().map(|f| f.severity).min().unwrap();
        out.push(format!(
            ">>>{} {} ({}): {}",
            worst.as_str(),
            rule.code,
            list.len(),
            rule.title
        ));
        // the most affected names: nuisance, else process, else channel
        let mut counts: Vec<(String, usize)> = Vec::new();
        for f in &list {
            let Some(name) =
                f.at.nuisance
                    .clone()
                    .or_else(|| f.at.process.clone())
                    .or_else(|| f.at.channel.clone())
            else {
                continue;
            };
            match counts.iter_mut().find(|(n, _)| *n == name) {
                Some(e) => e.1 += 1,
                None => counts.push((name, 1)),
            }
        }
        counts.sort_by(|a, b| b.1.cmp(&a.1));
        if list.len() > 1 && !counts.is_empty() {
            out.push(format!(
                "    most affected: {}",
                counts
                    .iter()
                    .take(5)
                    .map(|(n, c)| format!("{n} ({c})"))
                    .collect::<Vec<_>>()
                    .join(", ")
            ));
        }
        for f in list.iter().take(shown) {
            out.push(format!("    {}{}", f.message, place(f)));
        }
        if list.len() > shown {
            out.push(format!(
                "    ... and {} more (--print-level {} lists them)",
                list.len() - shown,
                if level < 2 { 2 } else { 3 }
            ));
        }
    }
    if !any {
        out.push(">>>no findings".into());
    }
    out.join("\n")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn numbers_as_nlohmann() {
        // nlohmann::json 3.x dump of these doubles
        for (x, s) in [
            (1.0, "1.0"),
            (0.5, "0.5"),
            (0.0, "0.0"),
            (-2.0, "-2.0"),
            (1.1, "1.1"),
            (0.0001, "0.0001"),
            (0.00001, "1e-05"),
            (1.5e-7, "1.5e-07"),
            (123456789012345.0, "123456789012345.0"),
            (1e15, "1e+15"),
            (1.25e20, "1.25e+20"),
            (0.30000000000000004, "0.30000000000000004"),
            (f64::NAN, "null"),
        ] {
            assert_eq!(nlohmann_number(x), s, "{x}");
        }
    }

    #[test]
    fn numbers_as_python_repr() {
        for (x, s) in [
            (1.0, "1.0"),
            (0.0001, "0.0001"),
            (0.00001, "1e-05"),
            (1e15, "1000000000000000.0"),
            (1e16, "1e+16"),
            (2.5e-7, "2.5e-07"),
            (12.25, "12.25"),
        ] {
            assert_eq!(python_repr(x), s, "{x}");
        }
    }

    #[test]
    fn layout_as_nlohmann() {
        let mut t = Tree::Null;
        t.at("b").push(Tree::Integer(2));
        t.at("a").at("x").push(Tree::Text("p\"q".into()));
        assert_eq!(nlohmann(&t), "{\n    \"a\": {\n        \"x\": [\n            \"p\\\"q\"\n        ]\n    },\n    \"b\": [\n        2\n    ]\n}\n");
        assert_eq!(nlohmann(&Tree::Null), "null\n");
    }
}
