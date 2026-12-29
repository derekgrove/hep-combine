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

use super::{Finding, Layer, Options, Report, Severity, Value, RULES};
use crate::lint::most_common;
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
        let at = &f.at;
        let c = at.channel.as_deref().unwrap_or("");
        let p = at.process.as_deref().unwrap_or("");
        let n = at.nuisance.as_deref().unwrap_or("");
        let fields = || {
            let fields = f.values.iter();
            Tree::Object(
                fields
                    .map(|(k, v)| (k.to_string(), value_tree(v)))
                    .collect(),
            )
        };
        let of_rule = root.at(f.rule);
        match f.rule {
            // jsobj[rule][bin].push_back(process)
            "emptyProcessShape" => of_rule.at(c).push(Tree::Text(p.to_string())),
            // jsobj[rule][bin].push_back(i)
            "emptyBkgBin" | "largeBinError" => {
                of_rule
                    .at(c)
                    .push(Tree::Integer(at.bin.unwrap_or(0) as i64));
            }
            // jsobj[rule][bin][process] = "NoSumw2Defined" | "BinErrorIsSqrtN"
            "binErrorIsNotSumw2" => {
                *of_rule.at(c).at(p) = f.value("error").map_or(Tree::Null, value_tree);
            }
            // jsobj[rule][bin][process] = {sigrate_tot, procrate}
            "smallSignalProc" => *of_rule.at(c).at(p) = fields(),
            // the rules on uncertainties: jsobj[rule][name][bin][process] = {fields}
            _ => *of_rule.at(n).at(c).at(p) = fields(),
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
        Tree::Number(x) => json!(x),
        Tree::Integer(i) => json!(i),
        Tree::Text(s) => json!(s),
        Tree::Null => Json::Null,
    }
}

/// A finite double with the shortest digits that read back as `x`: in fixed notation when it has at most `max_whole`
/// digits before the point and at most three zeros after it, else with an exponent of two digits or more.
fn shortest(x: f64, max_whole: i32) -> String {
    let sign = if x.is_sign_negative() { "-" } else { "" };
    let scientific = format!("{:e}", x.abs());
    let (mantissa, exponent) = scientific.split_once('e').expect("{:e} has an exponent");
    let exponent: i32 = exponent.parse().expect("an integer exponent");
    // |x| = 0.d1d2...dk x 10^point
    let (digits, point) = (mantissa.replace('.', ""), exponent + 1);
    let k = digits.len() as i32;
    let body = if -4 < point && point <= 0 {
        format!("0.{}{digits}", "0".repeat(-point as usize))
    } else if k <= point && point <= max_whole {
        format!("{digits}{}.0", "0".repeat((point - k) as usize))
    } else if 0 < point && point <= max_whole {
        let (whole, fraction) = digits.split_at(point as usize);
        format!("{whole}.{fraction}")
    } else {
        let sign = if exponent < 0 { '-' } else { '+' };
        format!("{mantissa}e{sign}{:02}", exponent.abs())
    };
    format!("{sign}{body}")
}

/// A double as nlohmann::json's `dump` prints it (`to_chars` with exponents from -4 to 15 in fixed notation).
pub fn nlohmann_number(x: f64) -> String {
    if x.is_finite() {
        shortest(x, 15)
    } else {
        "null".into()
    }
}

/// A float as Python's `repr` prints it (fixed notation for 1e-4 <= |x| < 1e16), or as `json.dumps` spells NaN and
/// the infinities.
pub fn python_repr(x: f64) -> String {
    if x.is_nan() {
        "NaN".into()
    } else if x == f64::INFINITY {
        "Infinity".into()
    } else if x == f64::NEG_INFINITY {
        "-Infinity".into()
    } else {
        shortest(x, 16)
    }
}

/// A string as nlohmann::json quotes it (as serde_json does).
fn nlohmann_string(s: &str) -> String {
    json!(s).to_string()
}

/// A string as Python's `json.dumps` quotes it: everything outside printable ASCII escaped.
fn python_string(s: &str) -> String {
    let mut out = String::new();
    for c in nlohmann_string(s).chars() {
        if c <= '~' {
            out.push(c);
        } else {
            let mut units = [0u16; 2];
            for unit in c.encode_utf16(&mut units) {
                out.push_str(&format!("\\u{unit:04x}"));
            }
        }
    }
    out
}

/// How a program writes JSON: on indented lines or on one, and its spelling of numbers and strings.
struct Style {
    indented: bool,
    number: fn(f64) -> String,
    string: fn(&str) -> String,
}

fn dump(t: &Tree, style: &Style, level: usize) -> String {
    let write = |v: &Tree| dump(v, style, level + 1);
    let (open, close, items): (char, char, Vec<String>) = match t {
        Tree::Object(m) => {
            let item = |(k, v): (&String, &Tree)| format!("{}: {}", (style.string)(k), write(v));
            ('{', '}', m.iter().map(item).collect())
        }
        Tree::Array(a) => ('[', ']', a.iter().map(write).collect()),
        Tree::Number(x) => return (style.number)(*x),
        Tree::Integer(i) => return i.to_string(),
        Tree::Text(s) => return (style.string)(s),
        Tree::Null => return "null".into(),
    };
    if items.is_empty() || !style.indented {
        return format!("{open}{}{close}", items.join(", "));
    }
    let (outer, inner) = (" ".repeat(4 * level), " ".repeat(4 * (level + 1)));
    let items = items.join(&format!(",\n{inner}"));
    format!("{open}\n{inner}{items}\n{outer}{close}")
}

/// `std::setw(4) << json << std::endl`.
pub fn nlohmann(t: &Tree) -> String {
    let style = Style {
        indented: true,
        number: nlohmann_number,
        string: nlohmann_string,
    };
    dump(t, &style, 0) + "\n"
}

/// Python's `json.dumps` (default separators, `ensure_ascii`) of what nlohmann wrote, where a NaN or an infinity
/// became null.
fn python_dumps(t: &Tree) -> String {
    let style = Style {
        indented: false,
        number: |x| {
            if x.is_finite() {
                python_repr(x)
            } else {
                "null".into()
            }
        },
        string: python_string,
    };
    dump(t, &style, 0)
}

const RULER: &str = "================================";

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
fn python_block(data: &Tree, level: u8, options: &Options) -> Vec<String> {
    let mut out = vec![
        RULER.to_string(),
        "=======Validation results=======".into(),
        RULER.into(),
    ];
    if len(data) == 0 {
        out.push(">>>There were no warnings".into());
        return out;
    }
    let get = |key: &str| match data {
        Tree::Object(m) => m.get(key),
        _ => None,
    };
    let over = format!(
        "'Uncertainty has normalisation effect of more than {:.1}%'",
        options.check_uncert_over * 100.0
    );
    for (key, msg) in [
        (
            "uncertVarySameDirect",
            "'up/down templates vary the yield in the same direction'",
        ),
        ("uncertTemplSame", "'up/down templates are identical'"),
        (
            "emptySystematicShape",
            "'At least one of the up/down systematic uncertainty templates is empty'",
        ),
        ("largeNormEff", &over),
        (
            "smallShapeEff",
            "'Uncertainty probably has no genuine shape effect'",
        ),
    ] {
        let Some(js) = get(key) else {
            out.push(format!(">>>There were no warnings of type  {msg}"));
            continue;
        };
        let affected = |bins: &Tree| {
            entries(bins)
                .iter()
                .map(|(_, procs)| len(procs))
                .sum::<usize>()
        };
        let total: usize = entries(js).iter().map(|(_, bins)| affected(bins)).sum();
        out.push(format!(">>>There were  {total} warnings of type  {msg}"));
        if level < 2 {
            continue;
        }
        for (u, bins) in entries(js) {
            let n = affected(bins);
            out.push(format!(
                "    For uncertainty {u} there were  {n}  such warnings"
            ));
            if level < 3 {
                continue;
            }
            for (b, procs) in entries(bins) {
                let names = entries(procs)
                    .iter()
                    .map(|(p, _)| Tree::Text(p.to_string()))
                    .collect();
                let names = python_dumps(&Tree::Array(names));
                out.push(format!(
                    "        In bin  {b} the affected processes are:  {names}"
                ));
            }
        }
    }
    let over = format!(
        "'Bins of the background template have a relative bin error larger than {:.1}%'",
        options.report_bin_err_over * 100.0
    );
    let (warnings, alerts) = ("warnings", "alerts");
    let (processes, bins) = ("processes", "bins of the template");
    for (key, msg, noun, what) in [
        ("emptyProcessShape", "'Empty process'", warnings, processes),
        ("emptyBkgBin", "'Bins of the template empty in background'", warnings, bins),
        ("binErrorIsNotSumw2", "'Histogram bin errors are not sqrt(sumw2), needed for accurate bin-by-bin uncertainties'", warnings, processes),
        ("largeBinError", &over, warnings, bins),
        ("smallSignalProc", "'Small signal process'", alerts, processes),
        ("smallShapeEff1bin", "'Shape uncertainties with 1 bin only. You can consider replacing them with lnN'", alerts, processes),
    ] {
        let Some(js) = get(key) else {
            out.push(format!(">>>There were no {noun} of type  {msg}"));
            continue;
        };
        let total: usize = entries(js).iter().map(|(_, v)| len(v)).sum();
        out.push(if noun == alerts {
            format!(">>>INFO: there were  {total}  alerts of type  {msg}")
        } else {
            format!(">>>There were  {total} warnings of type  {msg}")
        });
        if level > 1 {
            for (b, v) in entries(js) {
                out.push(format!("    For bin {b} there were  {}  such {noun}. The affected {what} are:  {}", len(v), python_dumps(v)));
            }
        }
    }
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
    out.extend(python_block(&r.official_tree(), level, &r.options));
    out.extend([RULER, "=======hep-combine checks===========", RULER].map(String::from));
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
        let affected = list.iter().filter_map(|f| {
            let at = &f.at;
            at.nuisance
                .as_ref()
                .or(at.process.as_ref())
                .or(at.channel.as_ref())
        });
        let counts = most_common(affected);
        if list.len() > 1 && !counts.is_empty() {
            let top = counts.iter().take(5).map(|(n, c)| format!("{n} ({c})"));
            let top: Vec<String> = top.collect();
            out.push(format!("    most affected: {}", top.join(", ")));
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
