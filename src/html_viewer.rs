//! Zero-CDN offline interactive HTML5 report, datacard & covariance viewer (`G4.05`, `REV-UX-12`).
//!
//! Generates 100% self-contained single-file HTML5 documents with inline CSS, vanilla ES6
//! JavaScript, inline vector SVG graphics, and HTML5 `<canvas>` heatmaps — strictly **zero**
//! external network requests or CDN `<script>`/`<link>` tags (works offline via `file://`,
//! CERNBox, or GitLab Pages).
//!
//! Public entry points:
//! - [`render_datacard_viewer_html`]: interactive datacard matrix inspector (searchable/filterable
//!   channel × process yield table with blind-by-default observation toggle, systematic effect
//!   heatmap highlighting asymmetric/large `lnN`, `shape`, `rateParam`, `gmN`, `autoMCStats`,
//!   KPI cards, dark/light theme, and offline JSON/CSV export).
//! - [`render_covariance_viewer_html`]: interactive HTML5 `<canvas>` correlation & covariance
//!   heatmap with `|rho|` threshold slider, exact hover tooltip, search filter, and sortable
//!   top-correlated pairs table.
//! - [`render_analysis_report_html`]: flagship single-file CMS pre-approval interactive dashboard
//!   unifying datacard overview, fit & covariance heatmap, pulls & impacts with inline SVG tornado
//!   bars, 1D likelihood scan & discrete envelope charts, asymptotic limits Brazil band,
//!   significance, Goodness-of-Fit histogram, embedded raw SVG plots, and one-click JSON download.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::fmt::Write as _;

use nalgebra::DMatrix;
use serde_json::{json, Map, Value};

use crate::datacard::{matches as glob_matches, Datacard};
use crate::discrete::EnvelopeScanResult;
use crate::fit::FitResult;
use crate::impacts::Impacts;
use crate::model::Model;
use crate::pulls::{PullTable, PullValue};
use crate::stats::{Limits, Significance, QUANTILES};
use crate::zscore::GofSummary;

// ============================================================================
// 1. Escaping & Sanitization Utilities
// ============================================================================

/// Escape HTML special characters (`&`, `<`, `>`, `"`, `'`) so arbitrary user strings
/// can never inject markup or break HTML attributes/text nodes.
pub fn escape_html(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    for ch in input.chars() {
        match ch {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '"' => out.push_str("&quot;"),
            '\'' => out.push_str("&#39;"),
            other => out.push(other),
        }
    }
    out
}

/// Serialize a [`serde_json::Value`] into RFC 8259 JSON safe for embedding inside an HTML5
/// `<script>` tag.
///
/// Replaces `<`, `>`, `&`, U+2028, and U+2029 with standard JSON Unicode escapes (`\u003c`,
/// `\u003e`, `\u0026`, `\u2028`, `\u2029`) so strings containing `</script>`, `<script>`,
/// or `<!--` can never terminate or inject into the surrounding `<script>` element while still
/// decoding identically through `JSON.parse`.
pub fn escape_json_for_script(value: &Value) -> String {
    let raw = serde_json::to_string(value).unwrap_or_else(|_| "{}".to_string());
    let mut out = String::with_capacity(raw.len());
    for ch in raw.chars() {
        match ch {
            '<' => out.push_str("\\u003c"),
            '>' => out.push_str("\\u003e"),
            '&' => out.push_str("\\u0026"),
            '\u{2028}' => out.push_str("\\u2028"),
            '\u{2029}' => out.push_str("\\u2029"),
            other => out.push(other),
        }
    }
    out
}

/// Strip a paired HTML/SVG element (`<tag ...>...</tag>`, case-insensitive) from `input`.
fn strip_tag_block(input: &str, tag: &str) -> String {
    let open = format!("<{tag}");
    let close = format!("</{tag}>");
    let lower = input.to_ascii_lowercase();
    let mut out = String::with_capacity(input.len());
    let mut cursor = 0usize;
    while cursor < input.len() {
        let Some(rel_start) = lower[cursor..].find(&open) else {
            out.push_str(&input[cursor..]);
            break;
        };
        let start = cursor + rel_start;
        out.push_str(&input[cursor..start]);
        if let Some(rel_end) = lower[start..].find(&close) {
            cursor = start + rel_end + close.len();
        } else {
            // Unclosed tag: drop the remainder safely.
            break;
        }
    }
    out
}

/// Strip dangerous active-content elements (`<script>`, `<foreignObject>`), inline event handler
/// attributes (`on*=`), and `javascript:` URIs from an externally supplied SVG string (`VAL-22`).
fn sanitize_embedded_svg(svg: &str) -> String {
    static RE_EVENT: std::sync::OnceLock<Option<regex::Regex>> = std::sync::OnceLock::new();
    static RE_JS_URI: std::sync::OnceLock<Option<regex::Regex>> = std::sync::OnceLock::new();

    let stripped = strip_tag_block(&strip_tag_block(svg, "script"), "foreignobject");
    let no_events = match RE_EVENT.get_or_init(|| {
        regex::Regex::new(
            r#"[ \t\r\n]+[oO][nN][a-zA-Z]+[ \t\r\n]*=[ \t\r\n]*(?:"[^"]*"|'[^']*'|[^ \t\r\n>]+)"#,
        )
        .ok()
    }) {
        Some(re) => re.replace_all(&stripped, "").into_owned(),
        None => stripped,
    };
    let cleaned = match RE_JS_URI.get_or_init(|| {
        regex::Regex::new(
            r#"(?:[xX][lL][iI][nN][kK]:)?[hH][rR][eE][fF][ \t\r\n]*=[ \t\r\n]*(?:"[ \t\r\n]*[jJ][aA][vV][aA][sS][cC][rR][iI][pP][tT]:[^"]*"|'[ \t\r\n]*[jJ][aA][vV][aA][sS][cC][rR][iI][pP][tT]:[^']*')"#,
        )
        .ok()
    }) {
        Some(re) => re.replace_all(&no_events, "").into_owned(),
        None => no_events,
    };
    let trimmed = cleaned.trim();
    if trimmed.to_ascii_lowercase().starts_with("<svg") && !trimmed.contains("xmlns=") {
        if let Some(rest) = trimmed.get(4..) {
            return format!(r#"<svg xmlns="http://www.w3.org/2000/svg"{rest}"#);
        }
    }
    cleaned
}

/// Zero-dependency RFC 4648 base64 encoder for embedding sanitized SVGs inside `<img src="data:...">`.
fn base64_encode(bytes: &[u8]) -> String {
    const TABLE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(bytes.len().div_ceil(3) * 4);
    for chunk in bytes.chunks(3) {
        let b0 = chunk[0] as u32;
        let b1 = if chunk.len() > 1 { chunk[1] as u32 } else { 0 };
        let b2 = if chunk.len() > 2 { chunk[2] as u32 } else { 0 };
        let triple = (b0 << 16) | (b1 << 8) | b2;
        out.push(TABLE[((triple >> 18) & 0x3f) as usize] as char);
        out.push(TABLE[((triple >> 12) & 0x3f) as usize] as char);
        if chunk.len() > 1 {
            out.push(TABLE[((triple >> 6) & 0x3f) as usize] as char);
        } else {
            out.push('=');
        }
        if chunk.len() > 2 {
            out.push(TABLE[(triple & 0x3f) as usize] as char);
        } else {
            out.push('=');
        }
    }
    out
}

fn json_num(v: f64) -> Value {
    if v.is_finite() {
        json!(v)
    } else {
        Value::Null
    }
}

fn fmt_compact(v: f64) -> String {
    if !v.is_finite() {
        return "NaN".into();
    }
    if v == 0.0 {
        return "0".into();
    }
    let s = format!("{v:.6}");
    let trimmed = s.trim_end_matches('0').trim_end_matches('.');
    if trimmed.is_empty() || trimmed == "-0" {
        "0".into()
    } else {
        trimmed.to_string()
    }
}

fn is_symmetric_lnn(kd: f64, ku: f64) -> bool {
    ku > 0.0 && (kd - 1.0 / ku).abs() <= 1e-4 * kd.abs().max(1.0)
}

// ============================================================================
// 2. Public Report Input Structures
// ============================================================================

/// One 1D likelihood scan curve (`2 * Delta NLL` vs POI) embedded in [`HtmlAnalysisReport`].
#[derive(Debug, Clone, PartialEq)]
pub struct HtmlScanSeries {
    /// Series display label (e.g., `"Total"`, `"Stat-only"`, `"Observed"`).
    pub label: String,
    /// Scanned parameter name (e.g., `"r"`).
    pub poi_name: String,
    /// Evaluated `(poi_value, two_delta_nll)` points.
    pub points: Vec<(f64, f64)>,
    /// Optional 68% CL interval `(lo, hi)`.
    pub interval_68: Option<(f64, f64)>,
    /// Optional 95% CL interval `(lo, hi)`.
    pub interval_95: Option<(f64, f64)>,
}

/// One raw vector SVG plot card embedded in [`HtmlAnalysisReport`].
#[derive(Debug, Clone, PartialEq)]
pub struct HtmlSvgPlot {
    /// Card title.
    pub title: String,
    /// Optional descriptive caption.
    pub caption: Option<String>,
    /// Raw SVG markup (rendered inline inside a framed responsive card).
    pub svg: String,
}

/// Flagship single-file CMS pre-approval analysis report bundle rendered by
/// [`render_analysis_report_html`].
#[derive(Debug, Clone, Default)]
pub struct HtmlAnalysisReport {
    /// Report title shown in the browser tab and dashboard header.
    pub title: String,
    /// Optional subtitle (e.g., `"HIG-23-001 · 138 fb^-1 (13 TeV)"`).
    pub subtitle: Option<String>,
    /// Start with observed yields and observed upper limits masked behind a reveal toggle.
    pub blind: bool,
    /// Optional datacard for the interactive Datacard Overview section.
    pub card: Option<Datacard>,
    /// Optional compiled model for pre-fit/parameter metadata.
    pub model: Option<Model>,
    /// Optional primary fit result (post-fit parameters, Hessian eigenvalues, and covariance heatmap).
    pub fit: Option<FitResult>,
    /// Optional pull diagnostics table (`diffNuisances` / [`PullTable`]).
    pub pulls: Option<PullTable>,
    /// Optional profile-likelihood nuisance impacts ([`Impacts`]).
    pub impacts: Option<Impacts>,
    /// Optional asymptotic upper limits ([`Limits`]).
    pub limits: Option<Limits>,
    /// Optional profile-likelihood discovery significance ([`Significance`]).
    pub significance: Option<Significance>,
    /// Optional 1D profile-likelihood scan series.
    pub scans: Vec<HtmlScanSeries>,
    /// Optional discrete-profiling `RooMultiPdf` envelope scan ([`EnvelopeScanResult`]).
    pub envelope: Option<EnvelopeScanResult>,
    /// Optional Goodness-of-Fit toy summary ([`GofSummary`]).
    pub gof: Option<GofSummary>,
    /// Optional raw SVG plots embedded directly into the Plots tab.
    pub svg_plots: Vec<HtmlSvgPlot>,
    /// Optional free-form notes or pre-approval checklist items.
    pub notes: Vec<String>,
}

// ============================================================================
// 3. Structured JSON Payload Builders
// ============================================================================

fn build_datacard_payload(
    card: &Datacard,
    model: Option<&Model>,
    title: &str,
    blind: bool,
) -> Value {
    let processes: Vec<String> = card.processes().into_iter().map(String::from).collect();
    let proc_is_signal: Vec<bool> = processes.iter().map(|p| card.signals.contains(p)).collect();

    // Map (bin, proc) -> (cell_idx, rate)
    let mut cell_lookup: HashMap<(&str, &str), (usize, f64)> = HashMap::new();
    for (idx, (b, p)) in card.cells.iter().enumerate() {
        let rate = card.rates.get(idx).copied().unwrap_or(0.0);
        cell_lookup.insert((b.as_str(), p.as_str()), (idx, rate));
    }

    // Build per-channel rows for yield matrix
    let mut total_obs = 0.0_f64;
    let mut total_bkg = 0.0_f64;
    let mut total_sig = 0.0_f64;
    let mut channels_json = Vec::with_capacity(card.bins.len());

    for (bi, bin) in card.bins.iter().enumerate() {
        let obs = card.observation.get(bi).copied().unwrap_or(0.0);
        if obs.is_finite() {
            total_obs += obs;
        }
        let mut ch_sig = 0.0_f64;
        let mut ch_bkg = 0.0_f64;
        let mut proc_rates = Vec::with_capacity(processes.len());
        for (pi, proc_name) in processes.iter().enumerate() {
            if let Some(&(_, rate)) = cell_lookup.get(&(bin.as_str(), proc_name.as_str())) {
                proc_rates.push(json_num(rate));
                if rate.is_finite() && rate > 0.0 {
                    if proc_is_signal.get(pi).copied().unwrap_or(false) {
                        ch_sig += rate;
                    } else {
                        ch_bkg += rate;
                    }
                }
            } else {
                proc_rates.push(Value::Null);
            }
        }
        total_sig += ch_sig;
        total_bkg += ch_bkg;

        let auto_mc = card
            .auto_mc_stats
            .iter()
            .filter(|a| glob_matches(&a.channel, bin))
            .next_back()
            .map(|a| {
                json!({
                    "threshold": json_num(a.threshold),
                    "include_signal": a.include_signal,
                    "hist_mode": a.hist_mode,
                    "active": a.threshold >= 0.0,
                })
            })
            .unwrap_or(Value::Null);

        channels_json.push(json!({
            "name": bin,
            "observation": if blind { Value::Null } else { json_num(obs) },
            "rates": proc_rates,
            "total_signal": json_num(ch_sig),
            "total_background": json_num(ch_bkg),
            "total_expected": json_num(ch_sig + ch_bkg),
            "auto_mc_stats": auto_mc,
        }));
    }

    // Group membership lookup
    let mut groups_of: HashMap<&str, Vec<String>> = HashMap::new();
    for (gname, members) in &card.groups {
        for m in members {
            groups_of.entry(m.as_str()).or_default().push(gname.clone());
        }
    }

    // Cell labels for systematic matrix columns
    let cell_headers: Vec<Value> = card
        .cells
        .iter()
        .enumerate()
        .map(|(idx, (b, p))| {
            json!({
                "index": idx,
                "bin": b,
                "process": p,
                "is_signal": card.signals.contains(p),
                "rate": json_num(card.rates.get(idx).copied().unwrap_or(0.0)),
            })
        })
        .collect();

    // Systematic rows covering lnN, lnU, shape*, gmN, rateParam, formula, autoMCStats
    let mut syst_rows: Vec<Value> = Vec::new();
    let mut n_asym = 0usize;
    let mut n_large = 0usize;

    for ln in &card.lognormals {
        let kind = if ln.flat { "lnU" } else { "lnN" };
        let mut entries = Map::new();
        let mut max_dev = 0.0_f64;
        let mut has_asym = false;
        for e in &ln.effects {
            let dev = (e.kappa_up - 1.0).abs().max((e.kappa_down - 1.0).abs());
            if dev.is_finite() && dev > max_dev {
                max_dev = dev;
            }
            let sym = is_symmetric_lnn(e.kappa_down, e.kappa_up);
            if !sym {
                has_asym = true;
            }
            let display = if sym {
                fmt_compact(e.kappa_up)
            } else {
                format!("{}/{}", fmt_compact(e.kappa_down), fmt_compact(e.kappa_up))
            };
            entries.insert(
                e.cell.to_string(),
                json!({
                    "display": display,
                    "kappa_down": json_num(e.kappa_down),
                    "kappa_up": json_num(e.kappa_up),
                    "dev": json_num(dev),
                    "asymmetric": !sym,
                    "large": dev >= 0.20,
                }),
            );
        }
        if has_asym {
            n_asym += 1;
        }
        if max_dev >= 0.20 {
            n_large += 1;
        }
        syst_rows.push(json!({
            "name": ln.name,
            "kind": kind,
            "n_cells": ln.effects.len(),
            "max_dev": json_num(max_dev),
            "asymmetric": has_asym,
            "large": max_dev >= 0.20,
            "groups": groups_of.get(ln.name.as_str()).cloned().unwrap_or_default(),
            "entries": Value::Object(entries),
        }));
    }

    for sh in &card.shape_systs {
        let mut entries = Map::new();
        let mut has_asym = false;
        for &(cell, sc) in &sh.scales {
            let asym = card.shape_opt_asym.get(&(sh.name.clone(), cell)).copied();
            if asym.is_some() {
                has_asym = true;
            }
            let display = match asym {
                Some((kd, ku)) => format!("{}/{}", fmt_compact(kd), fmt_compact(ku)),
                None => fmt_compact(sc),
            };
            entries.insert(
                cell.to_string(),
                json!({
                    "display": display,
                    "scale": json_num(sc),
                    "asymmetric": asym.is_some(),
                    "large": false,
                }),
            );
        }
        syst_rows.push(json!({
            "name": sh.name,
            "kind": sh.kind,
            "n_cells": sh.scales.len(),
            "max_dev": Value::Null,
            "asymmetric": has_asym,
            "large": false,
            "groups": groups_of.get(sh.name.as_str()).cloned().unwrap_or_default(),
            "entries": Value::Object(entries),
        }));
    }

    for gm in &card.gammas {
        let mut entries = Map::new();
        let rel_unc = if gm.n > 0.0 { 1.0 / gm.n.sqrt() } else { 1.0 };
        for &(cell, alpha) in &gm.alphas {
            entries.insert(
                cell.to_string(),
                json!({
                    "display": format!("N={} α={}", gm.n.round() as i64, fmt_compact(alpha)),
                    "gm_n": json_num(gm.n),
                    "alpha": json_num(alpha),
                    "dev": json_num(rel_unc),
                    "asymmetric": false,
                    "large": rel_unc >= 0.20,
                }),
            );
        }
        syst_rows.push(json!({
            "name": gm.name,
            "kind": "gmN",
            "n_cells": gm.alphas.len(),
            "max_dev": json_num(rel_unc),
            "asymmetric": false,
            "large": rel_unc >= 0.20,
            "groups": groups_of.get(gm.name.as_str()).cloned().unwrap_or_default(),
            "entries": Value::Object(entries),
        }));
    }

    for rp in &card.rate_params {
        let mut entries = Map::new();
        let mut n_matched = 0usize;
        let bounds_txt = match rp.bounds {
            Some((lo, hi)) => format!(" [{},{}]", fmt_compact(lo), fmt_compact(hi)),
            None => String::new(),
        };
        let disp = format!("×{}{bounds_txt}", fmt_compact(rp.initial));
        for (idx, (bin, proc_name)) in card.cells.iter().enumerate() {
            if rp
                .targets
                .iter()
                .any(|(bp, pp)| glob_matches(bp, bin) && glob_matches(pp, proc_name))
            {
                n_matched += 1;
                entries.insert(
                    idx.to_string(),
                    json!({
                        "display": disp,
                        "asymmetric": false,
                        "large": false,
                    }),
                );
            }
        }
        syst_rows.push(json!({
            "name": rp.name,
            "kind": "rateParam",
            "n_cells": n_matched,
            "max_dev": Value::Null,
            "asymmetric": false,
            "large": false,
            "groups": groups_of.get(rp.name.as_str()).cloned().unwrap_or_default(),
            "entries": Value::Object(entries),
        }));
    }

    for f in &card.formulas {
        let mut entries = Map::new();
        let mut n_matched = 0usize;
        let disp = format!("f({})", f.text);
        for (idx, (bin, proc_name)) in card.cells.iter().enumerate() {
            if f.targets
                .iter()
                .any(|(bp, pp)| glob_matches(bp, bin) && glob_matches(pp, proc_name))
            {
                n_matched += 1;
                entries.insert(
                    idx.to_string(),
                    json!({
                        "display": disp,
                        "asymmetric": false,
                        "large": false,
                    }),
                );
            }
        }
        syst_rows.push(json!({
            "name": f.name,
            "kind": "rateParam",
            "n_cells": n_matched,
            "max_dev": Value::Null,
            "asymmetric": false,
            "large": false,
            "groups": groups_of.get(f.name.as_str()).cloned().unwrap_or_default(),
            "entries": Value::Object(entries),
        }));
    }

    for amc in &card.auto_mc_stats {
        let mut entries = Map::new();
        let mut n_matched = 0usize;
        let disp = format!(
            "thr={}{}",
            fmt_compact(amc.threshold),
            if amc.include_signal { " +sig" } else { "" }
        );
        for (idx, (bin, proc_name)) in card.cells.iter().enumerate() {
            let is_sig = card.signals.contains(proc_name);
            if glob_matches(&amc.channel, bin)
                && amc.threshold >= 0.0
                && (!is_sig || amc.include_signal)
            {
                n_matched += 1;
                entries.insert(
                    idx.to_string(),
                    json!({
                        "display": disp,
                        "asymmetric": false,
                        "large": false,
                    }),
                );
            }
        }
        syst_rows.push(json!({
            "name": format!("autoMCStats({})", amc.channel),
            "kind": "autoMCStats",
            "n_cells": n_matched,
            "max_dev": Value::Null,
            "asymmetric": false,
            "large": false,
            "groups": Vec::<String>::new(),
            "entries": Value::Object(entries),
        }));
    }

    let params_json: Vec<Value> = card
        .params
        .iter()
        .map(|p| {
            json!({
                "name": p.name,
                "mean": json_num(p.mean),
                "sigma_down": json_num(p.sigma_down),
                "sigma_up": json_num(p.sigma_up),
                "range": p.range.map(|(a, b)| json!([json_num(a), json_num(b)])),
            })
        })
        .collect();

    let model_json = match model {
        Some(m) => {
            let poi_names: Vec<String> = m
                .pois
                .iter()
                .filter_map(|&idx| m.names.get(idx).cloned())
                .collect();
            let bb_count = m.bb.iter().filter(|&&b| b).count();
            let prefit_nll = if blind {
                Value::Null
            } else {
                json_num(m.nll(&m.initial))
            };
            let warnings = if blind {
                Vec::new()
            } else {
                m.warnings(&m.initial)
            };
            json!({
                "n_params": m.names.len(),
                "n_free": m.names.len().saturating_sub(m.constant.len()),
                "n_constant": m.constant.len(),
                "n_constraints": m.constraints.len(),
                "n_poisson": m.poisson.len(),
                "n_bb_bins": bb_count,
                "n_templates": m.templates.len(),
                "pois": poi_names,
                "prefit_nll": prefit_nll,
                "warnings": warnings,
            })
        }
        None => Value::Null,
    };

    json!({
        "title": title,
        "path": card.path,
        "blind": blind,
        "kpis": {
            "n_channels": card.bins.len(),
            "n_processes": processes.len(),
            "n_signals": proc_is_signal.iter().filter(|&&s| s).count(),
            "n_backgrounds": proc_is_signal.iter().filter(|&&s| !s).count(),
            "n_cells": card.cells.len(),
            "total_observation": if blind { Value::Null } else { json_num(total_obs) },
            "total_background": json_num(total_bkg),
            "total_signal": json_num(total_sig),
            "n_lnn": card.lognormals.iter().filter(|l| !l.flat).count(),
            "n_lnu": card.lognormals.iter().filter(|l| l.flat).count(),
            "n_shape": card.shape_systs.len(),
            "n_gmn": card.gammas.len(),
            "n_rate_params": card.rate_params.len() + card.formulas.len(),
            "n_params": card.params.len(),
            "n_auto_mc_stats": card.auto_mc_stats.len(),
            "n_constrs": card.constrs.len(),
            "n_discretes": card.discretes.len(),
            "n_asymmetric_systs": n_asym,
            "n_large_systs": n_large,
        },
        "processes": processes,
        "process_is_signal": proc_is_signal,
        "channels": channels_json,
        "cells": cell_headers,
        "systematics": syst_rows,
        "param_constraints": params_json,
        "groups": card.groups.iter().map(|(g, ms)| json!({"name": g, "members": ms})).collect::<Vec<_>>(),
        "model": model_json,
    })
}

fn build_covariance_payload(names: &[String], covariance: &DMatrix<f64>, title: &str) -> Value {
    let n = names.len().min(covariance.nrows()).min(covariance.ncols());
    let used_names: Vec<String> = names.iter().take(n).cloned().collect();

    let sigmas: Vec<f64> = (0..n)
        .map(|i| {
            let v = covariance[(i, i)];
            if v.is_finite() && v > 0.0 {
                v.sqrt()
            } else {
                f64::NAN
            }
        })
        .collect();

    let mut cov_rows: Vec<Vec<Value>> = Vec::with_capacity(n);
    let mut corr_rows: Vec<Vec<Value>> = Vec::with_capacity(n);
    let mut pairs: Vec<(usize, usize, f64, f64)> = Vec::new();
    let mut max_abs_corr = 0.0_f64;
    let mut n_pairs_gt_05 = 0usize;
    let mut n_pairs_gt_08 = 0usize;
    let mut min_var = f64::INFINITY;

    for i in 0..n {
        let diag = covariance[(i, i)];
        if diag.is_finite() && diag < min_var {
            min_var = diag;
        }
        let mut c_row = Vec::with_capacity(n);
        let mut r_row = Vec::with_capacity(n);
        for j in 0..n {
            let cij = covariance[(i, j)];
            c_row.push(json_num(cij));
            let rho = if i == j {
                if sigmas[i].is_finite() {
                    1.0
                } else {
                    f64::NAN
                }
            } else if cij.is_finite() && sigmas[i].is_finite() && sigmas[j].is_finite() {
                (cij / (sigmas[i] * sigmas[j])).clamp(-1.0, 1.0)
            } else {
                f64::NAN
            };
            r_row.push(json_num(rho));

            if j > i && rho.is_finite() {
                let ar = rho.abs();
                if ar > max_abs_corr {
                    max_abs_corr = ar;
                }
                if ar >= 0.5 {
                    n_pairs_gt_05 += 1;
                }
                if ar >= 0.8 {
                    n_pairs_gt_08 += 1;
                }
                pairs.push((i, j, rho, cij));
            }
        }
        cov_rows.push(c_row);
        corr_rows.push(r_row);
    }

    // Sort pairs by descending |rho| (deterministic tie-break by (i, j)).
    pairs.sort_by(|a, b| {
        b.2.abs()
            .total_cmp(&a.2.abs())
            .then_with(|| a.0.cmp(&b.0))
            .then_with(|| a.1.cmp(&b.1))
    });

    // Keep up to 5000 pairs in embedded JSON so very large 1000-NP matrices stay lightweight in HTML.
    let pairs_json: Vec<Value> = pairs
        .iter()
        .take(5000)
        .map(|&(i, j, rho, cij)| {
            json!({
                "i": i,
                "j": j,
                "param_i": used_names.get(i).cloned().unwrap_or_default(),
                "param_j": used_names.get(j).cloned().unwrap_or_default(),
                "corr": json_num(rho),
                "abs_corr": json_num(rho.abs()),
                "cov": json_num(cij),
            })
        })
        .collect();

    let params_json: Vec<Value> = (0..n)
        .map(|i| {
            json!({
                "index": i,
                "name": used_names.get(i).cloned().unwrap_or_default(),
                "variance": json_num(covariance[(i, i)]),
                "sigma": json_num(sigmas[i]),
            })
        })
        .collect();

    json!({
        "title": title,
        "n_params": n,
        "names": used_names,
        "sigmas": sigmas.iter().map(|&s| json_num(s)).collect::<Vec<_>>(),
        "covariance": cov_rows,
        "correlation": corr_rows,
        "pairs": pairs_json,
        "params": params_json,
        "kpis": {
            "n_params": n,
            "n_pairs": pairs.len(),
            "max_abs_corr": json_num(max_abs_corr),
            "n_pairs_ge_05": n_pairs_gt_05,
            "n_pairs_ge_08": n_pairs_gt_08,
            "min_variance": if min_var.is_finite() { json!(min_var) } else { Value::Null },
        }
    })
}

fn pull_val_json(pv: PullValue) -> Value {
    match pv {
        PullValue::Defined(v) => json_num(v),
        _ => Value::Null,
    }
}

fn build_pulls_impacts_payload(pulls: Option<&PullTable>, impacts: Option<&Impacts>) -> Value {
    let mut rows_by_name: BTreeMap<String, Map<String, Value>> = BTreeMap::new();
    let mut order: Vec<String> = Vec::new();
    let mut seen: HashSet<String> = HashSet::new();

    if let Some(imp) = impacts {
        for p in &imp.params {
            if seen.insert(p.name.clone()) {
                order.push(p.name.clone());
            }
            let [pre_lo, pre_val, pre_hi] = p.prefit;
            let [fit_lo, fit_val, fit_hi] = p.fit;
            let [r_lo, r_hat, r_hi] = p.r;
            let s0 = 0.5 * ((pre_val - pre_lo).abs() + (pre_hi - pre_val).abs());
            let pull = if p.constrained && s0 > 0.0 {
                Some((fit_val - pre_val) / s0)
            } else {
                None
            };
            let constraint = if p.constrained && s0 > 0.0 {
                Some(0.5 * ((fit_val - fit_lo).abs() + (fit_hi - fit_val).abs()) / s0)
            } else {
                None
            };
            let mut m = Map::new();
            m.insert("name".into(), json!(p.name));
            m.insert("constrained".into(), json!(p.constrained));
            m.insert("groups".into(), json!(p.groups));
            m.insert(
                "prefit".into(),
                json!([json_num(pre_lo), json_num(pre_val), json_num(pre_hi)]),
            );
            m.insert(
                "fit".into(),
                json!([json_num(fit_lo), json_num(fit_val), json_num(fit_hi)]),
            );
            m.insert("pull".into(), pull.map(json_num).unwrap_or(Value::Null));
            m.insert(
                "constraint".into(),
                constraint.map(json_num).unwrap_or(Value::Null),
            );
            m.insert("impact_lo".into(), json_num(r_lo - r_hat));
            m.insert("impact_hi".into(), json_num(r_hi - r_hat));
            m.insert("impact".into(), json_num(p.impact));
            m.insert("poi_at_lo".into(), json_num(r_lo));
            m.insert("poi_hat".into(), json_num(r_hat));
            m.insert("poi_at_hi".into(), json_num(r_hi));
            rows_by_name.insert(p.name.clone(), m);
        }
    }

    if let Some(pt) = pulls {
        for r in &pt.rows {
            if seen.insert(r.name.clone()) {
                order.push(r.name.clone());
            }
            let entry = rows_by_name.entry(r.name.clone()).or_insert_with(|| {
                let mut m = Map::new();
                m.insert("name".into(), json!(r.name));
                m.insert("constrained".into(), json!(r.prior.constrained));
                m.insert("groups".into(), json!(Vec::<String>::new()));
                m
            });
            if let Some(fp) = r.primary() {
                if !entry.contains_key("pull") || entry.get("pull") == Some(&Value::Null) {
                    entry.insert("pull".into(), pull_val_json(fp.rel_diff));
                }
                if !entry.contains_key("constraint")
                    || entry.get("constraint") == Some(&Value::Null)
                {
                    entry.insert(
                        "constraint".into(),
                        fp.constraint.map(json_num).unwrap_or(Value::Null),
                    );
                }
                entry.insert("value".into(), json_num(fp.value));
                entry.insert("err_lo".into(), json_num(fp.err_lo));
                entry.insert("err_hi".into(), json_num(fp.err_hi));
                entry.insert("diff_pull".into(), pull_val_json(fp.diff_pull));
                entry.insert("unconst_pull".into(), pull_val_json(fp.unconst_pull));
                entry.insert("compat_pull".into(), pull_val_json(fp.compat.pull));
                entry.insert(
                    "compat_data_only_val".into(),
                    fp.compat
                        .data_only_value
                        .map(json_num)
                        .unwrap_or(Value::Null),
                );
                entry.insert(
                    "compat_data_only_err".into(),
                    fp.compat.data_only_err.map(json_num).unwrap_or(Value::Null),
                );
                entry.insert(
                    "rho_poi".into(),
                    fp.rho_poi.map(json_num).unwrap_or(Value::Null),
                );
                entry.insert(
                    "approx_impact".into(),
                    fp.approx_impact.map(json_num).unwrap_or(Value::Null),
                );
                if !entry.contains_key("impact") {
                    if let Some(ai) = fp.approx_impact {
                        entry.insert("impact_lo".into(), json_num(-ai));
                        entry.insert("impact_hi".into(), json_num(ai));
                        entry.insert("impact".into(), json_num(ai.abs()));
                        entry.insert("impact_approx".into(), json!(true));
                    }
                }
            }
        }
    }

    let rows: Vec<Value> = order
        .into_iter()
        .filter_map(|name| rows_by_name.remove(&name).map(Value::Object))
        .collect();

    let poi_name = impacts
        .map(|i| i.poi.clone())
        .or_else(|| pulls.map(|p| p.poi.clone()))
        .unwrap_or_else(|| "r".to_string());
    let poi_fit = impacts
        .map(|i| {
            json!([
                json_num(i.poi_fit[0]),
                json_num(i.poi_fit[1]),
                json_num(i.poi_fit[2])
            ])
        })
        .or_else(|| {
            pulls.and_then(|p| match (p.poi_value, p.poi_error) {
                (Some(v), Some(e)) => Some(json!([json_num(v - e), json_num(v), json_num(v + e)])),
                _ => None,
            })
        })
        .unwrap_or(Value::Null);

    json!({
        "poi": poi_name,
        "poi_fit": poi_fit,
        "has_exact_impacts": impacts.is_some(),
        "has_pulls": pulls.is_some(),
        "rows": rows,
    })
}

fn build_fit_payload(fit: &FitResult) -> Value {
    let at_bound_set: HashSet<&str> = fit.at_bound.iter().map(String::as_str).collect();
    let params: Vec<Value> = fit
        .names
        .iter()
        .enumerate()
        .map(|(i, name)| {
            let val = fit.values.get(i).copied().unwrap_or(f64::NAN);
            let err = fit.errors.get(i).copied().unwrap_or(f64::NAN);
            json!({
                "index": i,
                "name": name,
                "value": json_num(val),
                "error": json_num(err),
                "at_bound": at_bound_set.contains(name.as_str()),
            })
        })
        .collect();

    let weakest: Vec<Value> = fit
        .eigenvalues
        .iter()
        .enumerate()
        .take(8)
        .map(|(j, &ev)| {
            let mut comps: Vec<(usize, f64)> = if j < fit.eigenvectors.ncols() {
                (0..fit.eigenvectors.nrows())
                    .map(|r| (r, fit.eigenvectors[(r, j)]))
                    .collect()
            } else {
                Vec::new()
            };
            comps.sort_by(|a, b| b.1.abs().total_cmp(&a.1.abs()));
            let sign = comps
                .first()
                .map(|&(_, v)| if v < 0.0 { -1.0 } else { 1.0 })
                .unwrap_or(1.0);
            let top_terms: Vec<Value> = comps
                .into_iter()
                .take(4)
                .map(|(r, w)| {
                    json!({
                        "name": fit.names.get(r).cloned().unwrap_or_default(),
                        "weight": json_num(sign * w),
                    })
                })
                .collect();
            json!({
                "eigenvalue": json_num(ev),
                "components": top_terms,
            })
        })
        .collect();

    let cov_payload = build_covariance_payload(&fit.names, &fit.covariance, "Post-Fit Covariance");

    json!({
        "nll": json_num(fit.nll),
        "edm": json_num(fit.edm),
        "converged": fit.converged,
        "message": fit.message,
        "seconds": json_num(fit.seconds),
        "n_free": fit.names.len(),
        "at_bound": fit.at_bound,
        "warnings": fit.warnings,
        "params": params,
        "weakest_eigenvalues": weakest,
        "covariance": cov_payload,
    })
}

fn build_scans_payload(scans: &[HtmlScanSeries], envelope: Option<&EnvelopeScanResult>) -> Value {
    let series_json: Vec<Value> = scans
        .iter()
        .map(|s| {
            let pts: Vec<Value> = s
                .points
                .iter()
                .filter(|&&(x, y)| x.is_finite() && y.is_finite())
                .map(|&(x, y)| json!([x, y]))
                .collect();
            json!({
                "label": s.label,
                "poi_name": s.poi_name,
                "points": pts,
                "interval_68": s.interval_68.map(|(a, b)| json!([json_num(a), json_num(b)])),
                "interval_95": s.interval_95.map(|(a, b)| json!([json_num(a), json_num(b)])),
            })
        })
        .collect();

    let env_json = envelope.map(|env| {
        let pts: Vec<Value> = env
            .points
            .iter()
            .map(|p| {
                json!({
                    "poi_val": json_num(p.poi_val),
                    "delta_2nll": json_num(p.delta_2nll),
                    "bma_delta_2nll": json_num(p.bma_delta_2nll),
                    "winning_label": p.winning_label,
                    "per_combo_delta_2nll": p.per_combo_delta_2nll.iter().map(|&v| json_num(v)).collect::<Vec<_>>(),
                })
            })
            .collect();
        let switches: Vec<Value> = env
            .switching_points
            .iter()
            .map(|(x, l, r)| json!({"poi_val": json_num(*x), "left_combo": l, "right_combo": r}))
            .collect();
        json!({
            "poi": env.poi,
            "best_labels": env.best_fit.best_labels,
            "penalized_nll": json_num(env.best_fit.penalized_nll),
            "interval_68": env.interval_68.map(|(a, b)| json!([json_num(a), json_num(b)])),
            "interval_95": env.interval_95.map(|(a, b)| json!([json_num(a), json_num(b)])),
            "combo_labels": env.combo_labels,
            "switching_points": switches,
            "points": pts,
        })
    });

    json!({
        "series": series_json,
        "envelope": env_json,
    })
}

fn build_limits_payload(limits: &Limits, blind: bool) -> Value {
    let mut map = Map::new();
    for (i, &(label, q)) in QUANTILES.iter().enumerate() {
        map.insert(
            label.to_string(),
            json!({
                "quantile": q,
                "value": json_num(limits.expected[i]),
            }),
        );
    }
    json!({
        "expected": Value::Object(map),
        "observed": if blind { Value::Null } else { limits.observed.map(json_num).unwrap_or(Value::Null) },
    })
}

fn build_significance_payload(sig: &Significance) -> Value {
    json!({
        "significance": json_num(sig.significance),
        "q0": json_num(sig.q0),
        "best_r": json_num(sig.best_r),
        "pvalue": json_num(sig.pvalue),
        "uncapped": sig.uncapped,
        "null_signal": json_num(sig.null_signal),
    })
}

fn build_gof_payload(gof: &GofSummary) -> Value {
    let quantiles = gof.quantiles.map(|q| {
        json!({
            "q025": json_num(q.q025),
            "q16": json_num(q.q16),
            "q50": json_num(q.q50),
            "q84": json_num(q.q84),
            "q975": json_num(q.q975),
        })
    });
    json!({
        "mass": json_num(gof.mass),
        "algo": gof.algo,
        "obs": json_num(gof.obs),
        "n_toys": gof.toys.len(),
        "n_dropped": gof.n_dropped,
        "p_value": gof.p_value.map(json_num).unwrap_or(Value::Null),
        "p_value_err": gof.p_value_err.map(json_num).unwrap_or(Value::Null),
        "quantiles": quantiles,
        "toys": gof.toys.iter().take(5000).map(|&t| json_num(t)).collect::<Vec<_>>(),
    })
}

// ============================================================================
// 4. Shared Zero-CDN Inline CSS & Vanilla ES6 JS Library
// ============================================================================

const BASE_CSS: &str = r###"
:root {
  --bg: #f6f8fb;
  --surface: #ffffff;
  --surface-2: #f0f3f8;
  --border: #d8dee9;
  --text: #1b2430;
  --muted: #596577;
  --accent: #1d5fd6;
  --accent-soft: rgba(29, 95, 214, 0.12);
  --good: #17803d;
  --warn: #b45309;
  --bad: #c02626;
  --sig-bg: rgba(29, 95, 214, 0.10);
  --asym-bg: rgba(180, 83, 9, 0.14);
  --large-bg: rgba(192, 38, 38, 0.14);
  --shadow: 0 2px 10px rgba(15, 23, 42, 0.06);
  --mono: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, "Liberation Mono", monospace;
  --sans: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
}
[data-theme="dark"] {
  --bg: #0e141b;
  --surface: #161f2b;
  --surface-2: #1d2838;
  --border: #2c3a4f;
  --text: #e6edf5;
  --muted: #93a4bc;
  --accent: #58a6ff;
  --accent-soft: rgba(88, 166, 255, 0.15);
  --good: #3fb950;
  --warn: #e3a008;
  --bad: #f85149;
  --sig-bg: rgba(88, 166, 255, 0.15);
  --asym-bg: rgba(227, 160, 8, 0.18);
  --large-bg: rgba(248, 81, 73, 0.22);
  --shadow: 0 4px 16px rgba(0, 0, 0, 0.35);
}
* { box-sizing: border-box; }
body {
  margin: 0;
  background: var(--bg);
  color: var(--text);
  font-family: var(--sans);
  font-size: 14px;
  line-height: 1.45;
}
.topbar {
  position: sticky;
  top: 0;
  z-index: 30;
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  justify-content: space-between;
  gap: 12px;
  padding: 12px 20px;
  background: var(--surface);
  border-bottom: 1px solid var(--border);
  box-shadow: var(--shadow);
}
.brand h1 {
  margin: 0;
  font-size: 18px;
  font-weight: 700;
  letter-spacing: -0.01em;
}
.brand .sub {
  font-size: 12px;
  color: var(--muted);
  margin-top: 2px;
}
.actions {
  display: flex;
  flex-wrap: wrap;
  gap: 8px;
  align-items: center;
}
.btn {
  appearance: none;
  border: 1px solid var(--border);
  background: var(--surface-2);
  color: var(--text);
  padding: 6px 12px;
  border-radius: 6px;
  font-size: 12px;
  font-weight: 600;
  cursor: pointer;
  transition: background 0.15s, border-color 0.15s;
}
.btn:hover { border-color: var(--accent); background: var(--accent-soft); }
.btn.active { background: var(--accent); color: #fff; border-color: var(--accent); }
.btn.warn { border-color: var(--warn); color: var(--warn); }
.container { max-width: 1480px; margin: 0 auto; padding: 18px 20px 40px; }
.tabs {
  display: flex;
  flex-wrap: wrap;
  gap: 6px;
  margin-bottom: 16px;
  border-bottom: 1px solid var(--border);
  padding-bottom: 10px;
}
.tab-btn {
  appearance: none;
  border: 1px solid var(--border);
  background: var(--surface);
  color: var(--muted);
  padding: 7px 14px;
  border-radius: 6px;
  font-size: 13px;
  font-weight: 600;
  cursor: pointer;
}
.tab-btn.active { background: var(--accent); color: #fff; border-color: var(--accent); }
.panel { display: none; }
.panel.active { display: block; }
.kpi-grid {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(165px, 1fr));
  gap: 12px;
  margin-bottom: 18px;
}
.kpi {
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: 8px;
  padding: 12px 14px;
  box-shadow: var(--shadow);
}
.kpi .label { font-size: 11px; text-transform: uppercase; letter-spacing: 0.04em; color: var(--muted); }
.kpi .val { font-size: 20px; font-weight: 700; margin-top: 4px; font-family: var(--mono); }
.kpi .hint { font-size: 11px; color: var(--muted); margin-top: 2px; }
.card {
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: 10px;
  padding: 16px;
  margin-bottom: 18px;
  box-shadow: var(--shadow);
}
.card h2 {
  margin: 0 0 12px;
  font-size: 15px;
  font-weight: 700;
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 10px;
}
.controls {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 10px;
  margin-bottom: 12px;
}
.input {
  background: var(--surface-2);
  color: var(--text);
  border: 1px solid var(--border);
  border-radius: 6px;
  padding: 6px 10px;
  font-size: 13px;
  min-width: 210px;
}
.input:focus { outline: none; border-color: var(--accent); }
.pill {
  display: inline-block;
  padding: 2px 7px;
  border-radius: 999px;
  font-size: 11px;
  font-weight: 600;
  font-family: var(--mono);
  background: var(--surface-2);
  border: 1px solid var(--border);
}
.pill.sig { background: var(--sig-bg); border-color: var(--accent); color: var(--accent); }
.pill.good { color: var(--good); border-color: var(--good); }
.pill.warn { background: var(--asym-bg); color: var(--warn); border-color: var(--warn); }
.pill.bad { background: var(--large-bg); color: var(--bad); border-color: var(--bad); }
.table-wrap { overflow-x: auto; max-height: 540px; border: 1px solid var(--border); border-radius: 8px; }
table { width: 100%; border-collapse: collapse; font-size: 12.5px; }
th, td { padding: 6px 10px; border-bottom: 1px solid var(--border); text-align: left; white-space: nowrap; }
thead th {
  position: sticky;
  top: 0;
  background: var(--surface-2);
  font-weight: 700;
  z-index: 2;
  cursor: pointer;
  user-select: none;
}
tbody tr:hover { background: var(--accent-soft); }
.num { text-align: right; font-family: var(--mono); }
.cell-asym { background: var(--asym-bg); font-weight: 600; }
.cell-large { background: var(--large-bg); color: var(--bad); font-weight: 700; }
.cell-shape { background: var(--sig-bg); color: var(--accent); font-weight: 600; }
.cell-muted { color: var(--muted); text-align: center; }
.heatmap-layout {
  display: grid;
  grid-template-columns: minmax(320px, 1.25fr) minmax(300px, 1fr);
  gap: 16px;
  align-items: start;
}
@media (max-width: 980px) { .heatmap-layout { grid-template-columns: 1fr; } }
.canvas-box {
  position: relative;
  overflow: auto;
  border: 1px solid var(--border);
  border-radius: 8px;
  background: var(--surface-2);
  padding: 10px;
}
.tooltip {
  position: fixed;
  pointer-events: none;
  z-index: 100;
  background: var(--surface);
  color: var(--text);
  border: 1px solid var(--accent);
  border-radius: 6px;
  padding: 8px 10px;
  font-size: 12px;
  font-family: var(--mono);
  box-shadow: var(--shadow);
  display: none;
  max-width: 360px;
}
.svg-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(420px, 1fr)); gap: 16px; }
.svg-card svg, .svg-card img { width: 100%; height: auto; display: block; }
.slider-group { display: inline-flex; align-items: center; gap: 8px; font-size: 12.5px; }
.slider-group input[type="range"] { width: 140px; }
.note-list { margin: 0; padding-left: 18px; }
.note-list li { margin-bottom: 4px; }
.footer { text-align: center; font-size: 11.5px; color: var(--muted); margin-top: 24px; }
"###;

const SHARED_JS: &str = r###"
function esc(s) {
  return String(s == null ? "" : s)
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#39;");
}
function fmt(v, d) {
  if (v === null || v === undefined || Number.isNaN(v)) return "-";
  const n = Number(v);
  if (!Number.isFinite(n)) return "-";
  if (d !== undefined) return n.toFixed(d);
  if (Math.abs(n) >= 1e5 || (Math.abs(n) > 0 && Math.abs(n) < 1e-3)) return n.toExponential(3);
  return Number(n.toPrecision(5)).toString();
}
function downloadText(filename, content, mime) {
  const blob = new Blob([content], { type: mime || "application/json;charset=utf-8" });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  setTimeout(function() { document.body.removeChild(a); URL.revokeObjectURL(url); }, 100);
}
function toggleTheme() {
  const root = document.documentElement;
  const cur = root.getAttribute("data-theme") || "light";
  const next = cur === "dark" ? "light" : "dark";
  root.setAttribute("data-theme", next);
  const btn = document.getElementById("theme-toggle");
  if (btn) btn.textContent = next === "dark" ? "Light Theme" : "Dark Theme";
  document.dispatchEvent(new CustomEvent("cf-theme-change", { detail: next }));
}
function corrColor(rho) {
  if (rho === null || rho === undefined || !Number.isFinite(rho)) return "rgb(140,140,140)";
  const v = Math.max(-1, Math.min(1, rho));
  const dark = (document.documentElement.getAttribute("data-theme") || "light") === "dark";
  const mid = dark ? 28 : 248;
  if (v >= 0) {
    const r = Math.round(mid + (214 - mid) * v);
    const g = Math.round(mid + (48 - mid) * v);
    const b = Math.round(mid + (49 - mid) * v);
    return "rgb(" + r + "," + g + "," + b + ")";
  } else {
    const t = -v;
    const r = Math.round(mid + (36 - mid) * t);
    const g = Math.round(mid + (113 - mid) * t);
    const b = Math.round(mid + (218 - mid) * t);
    return "rgb(" + r + "," + g + "," + b + ")";
  }
}
function renderDatacardWidget(mountId, data, state) {
  const root = document.getElementById(mountId);
  if (!root || !data) return;
  const k = data.kpis;
  const revealed = !!state.unblinded && !data.blind;
  const obsDisplay = (revealed && k.total_observation !== null) ? fmt(k.total_observation, 1) : "BLINDED";
  let html = "";
  html += '<div class="kpi-grid">';
  html += '<div class="kpi"><div class="label">Channels</div><div class="val">' + esc(k.n_channels) + '</div><div class="hint">' + esc(k.n_cells) + ' (bin, proc) cells</div></div>';
  html += '<div class="kpi"><div class="label">Processes</div><div class="val">' + esc(k.n_processes) + '</div><div class="hint">' + esc(k.n_signals) + ' sig / ' + esc(k.n_backgrounds) + ' bkg</div></div>';
  html += '<div class="kpi"><div class="label">Total Observed</div><div class="val">' + esc(obsDisplay) + '</div><div class="hint">' + (revealed ? 'unblinded' : 'blind-by-default') + '</div></div>';
  html += '<div class="kpi"><div class="label">Expected Bkg / Sig</div><div class="val">' + esc(fmt(k.total_background, 2)) + '</div><div class="hint">signal: ' + esc(fmt(k.total_signal, 2)) + '</div></div>';
  html += '<div class="kpi"><div class="label">Systematics</div><div class="val">' + esc(data.systematics.length) + '</div><div class="hint">' + esc(k.n_lnn) + ' lnN · ' + esc(k.n_shape) + ' shape · ' + esc(k.n_gmn) + ' gmN · ' + esc(k.n_rate_params) + ' rateP</div></div>';
  html += '<div class="kpi"><div class="label">Flags</div><div class="val">' + esc(k.n_asymmetric_systs) + ' / ' + esc(k.n_large_systs) + '</div><div class="hint">asym / large (&ge;20%) lnN · ' + esc(k.n_auto_mc_stats) + ' autoMC</div></div>';
  html += '</div>';

  if (data.model) {
    const m = data.model;
    html += '<div class="card"><h2>Compiled Model Summary <span class="pill">' + esc((m.pois || []).join(", ")) + '</span></h2>';
    html += '<div class="controls">';
    html += '<span class="pill">Params: ' + esc(m.n_params) + ' (' + esc(m.n_free) + ' free)</span>';
    html += '<span class="pill">Constraints: ' + esc(m.n_constraints) + ' Gauss · ' + esc(m.n_poisson) + ' Pois</span>';
    html += '<span class="pill">BB-lite bins: ' + esc(m.n_bb_bins) + '</span>';
    html += '<span class="pill">Pre-fit NLL: ' + esc(fmt(m.prefit_nll, 4)) + '</span>';
    html += '</div>';
    if (m.warnings && m.warnings.length) {
      html += '<ul class="note-list">' + m.warnings.map(function(w) { return '<li>' + esc(w) + '</li>'; }).join("") + '</ul>';
    }
    html += '</div>';
  }

  // Channel x Process Yield Matrix
  const chQuery = (state.chSearch || "").toLowerCase();
  const filteredCh = data.channels.filter(function(ch) {
    return !chQuery || ch.name.toLowerCase().indexOf(chQuery) !== -1;
  });
  html += '<div class="card"><h2>Channel &times; Process Yield Matrix <span class="pill">' + filteredCh.length + ' / ' + data.channels.length + ' channels</span></h2>';
  html += '<div class="controls">';
  html += '<input class="input" id="' + esc(mountId) + '-ch-search" placeholder="Filter channels..." value="' + esc(state.chSearch || "") + '">';
  html += '<button class="btn ' + (revealed ? 'warn' : '') + '" id="' + esc(mountId) + '-blind-btn">' + (revealed ? 'Re-blind Observed Data' : 'Reveal Observed Data') + '</button>';
  html += '</div>';
  html += '<div class="table-wrap"><table><thead><tr><th>Channel</th><th class="num">Observed</th>';
  data.processes.forEach(function(p, idx) {
    const isSig = data.process_is_signal[idx];
    html += '<th class="num">' + esc(p) + (isSig ? ' <span class="pill sig">sig</span>' : '') + '</th>';
  });
  html += '<th class="num">Total Bkg</th><th class="num">Total Sig</th><th class="num">S/&radic;B</th><th>autoMCStats</th></tr></thead><tbody>';
  filteredCh.forEach(function(ch) {
    const sOverSqrtB = ch.total_background > 0 ? ch.total_signal / Math.sqrt(ch.total_background) : null;
    const amc = ch.auto_mc_stats;
    const amcBadge = amc && amc.active ? '<span class="pill good">thr=' + esc(fmt(amc.threshold, 1)) + '</span>' : '<span class="cell-muted">-</span>';
    html += '<tr><td><strong>' + esc(ch.name) + '</strong></td>';
    html += '<td class="num">' + (revealed && ch.observation !== null ? esc(fmt(ch.observation, 2)) : '<span class="pill">BLIND</span>') + '</td>';
    ch.rates.forEach(function(r) {
      html += '<td class="num">' + (r === null ? '<span class="cell-muted">-</span>' : esc(fmt(r, 3))) + '</td>';
    });
    html += '<td class="num">' + esc(fmt(ch.total_background, 3)) + '</td>';
    html += '<td class="num">' + esc(fmt(ch.total_signal, 3)) + '</td>';
    html += '<td class="num">' + (sOverSqrtB === null ? '-' : esc(fmt(sOverSqrtB, 3))) + '</td>';
    html += '<td>' + amcBadge + '</td></tr>';
  });
  html += '</tbody></table></div></div>';

  // Systematic Effect Matrix
  const sQuery = (state.systSearch || "").toLowerCase();
  const sFilter = state.systFilter || "ALL";
  const filteredSysts = data.systematics.filter(function(s) {
    if (sQuery && s.name.toLowerCase().indexOf(sQuery) === -1 && s.kind.toLowerCase().indexOf(sQuery) === -1) return false;
    if (sFilter === "ALL") return true;
    if (sFilter === "ASYM") return !!s.asymmetric;
    if (sFilter === "LARGE") return !!s.large;
    if (sFilter === "SHAPE") return s.kind.indexOf("shape") === 0;
    return s.kind === sFilter;
  });

  const filters = [
    ["ALL", "All"], ["lnN", "lnN"], ["lnU", "lnU"], ["SHAPE", "shape*"],
    ["gmN", "gmN"], ["rateParam", "rateParam"], ["autoMCStats", "autoMCStats"],
    ["ASYM", "Asymmetric"], ["LARGE", "Large >=20%"]
  ];
  html += '<div class="card"><h2>Systematic Effect Matrix <span class="pill">' + filteredSysts.length + ' / ' + data.systematics.length + ' rows</span></h2>';
  html += '<div class="controls">';
  html += '<input class="input" id="' + esc(mountId) + '-syst-search" placeholder="Search systematics (name or type)..." value="' + esc(state.systSearch || "") + '">';
  filters.forEach(function(f) {
    html += '<button class="btn ' + (sFilter === f[0] ? 'active' : '') + '" data-sfilter="' + esc(f[0]) + '">' + esc(f[1]) + '</button>';
  });
  html += '</div>';
  html += '<div class="table-wrap"><table><thead><tr><th>Systematic</th><th>Type</th><th class="num">Cells</th><th class="num">Max |&delta;|</th>';
  data.cells.forEach(function(c) {
    html += '<th class="num">' + esc(c.bin) + '<br><span style="font-weight:400;color:var(--muted)">' + esc(c.process) + '</span></th>';
  });
  html += '</tr></thead><tbody>';
  filteredSysts.forEach(function(s) {
    let flags = "";
    if (s.asymmetric) flags += ' <span class="pill warn">asym</span>';
    if (s.large) flags += ' <span class="pill bad">&ge;20%</span>';
    html += '<tr><td><strong>' + esc(s.name) + '</strong>' + flags + '</td>';
    html += '<td><span class="pill">' + esc(s.kind) + '</span></td>';
    html += '<td class="num">' + esc(s.n_cells) + '</td>';
    html += '<td class="num">' + (s.max_dev === null ? '-' : esc((s.max_dev * 100).toFixed(1) + '%')) + '</td>';
    data.cells.forEach(function(c) {
      const e = s.entries[String(c.index)];
      if (!e) {
        html += '<td class="cell-muted">-</td>';
      } else {
        let cls = "num";
        if (e.large) cls += " cell-large";
        else if (e.asymmetric) cls += " cell-asym";
        else if (s.kind.indexOf("shape") === 0 || s.kind === "rateParam" || s.kind === "autoMCStats") cls += " cell-shape";
        html += '<td class="' + cls + '">' + esc(e.display) + '</td>';
      }
    });
    html += '</tr>';
  });
  html += '</tbody></table></div></div>';

  root.innerHTML = html;

  const chInput = document.getElementById(mountId + "-ch-search");
  if (chInput) {
    chInput.oninput = function(ev) {
      state.chSearch = ev.target.value;
      renderDatacardWidget(mountId, data, state);
      const el = document.getElementById(mountId + "-ch-search");
      if (el) { el.focus(); el.setSelectionRange(el.value.length, el.value.length); }
    };
  }
  const blindBtn = document.getElementById(mountId + "-blind-btn");
  if (blindBtn) {
    blindBtn.onclick = function() {
      state.unblinded = !state.unblinded;
      renderDatacardWidget(mountId, data, state);
    };
  }
  const sInput = document.getElementById(mountId + "-syst-search");
  if (sInput) {
    sInput.oninput = function(ev) {
      state.systSearch = ev.target.value;
      renderDatacardWidget(mountId, data, state);
      const el = document.getElementById(mountId + "-syst-search");
      if (el) { el.focus(); el.setSelectionRange(el.value.length, el.value.length); }
    };
  }
  root.querySelectorAll("[data-sfilter]").forEach(function(btn) {
    btn.onclick = function() {
      state.systFilter = btn.getAttribute("data-sfilter");
      renderDatacardWidget(mountId, data, state);
    };
  });
}

function renderCovarianceWidget(mountId, data, state) {
  const root = document.getElementById(mountId);
  if (!root || !data) return;
  const thr = state.threshold !== undefined ? state.threshold : 0.0;
  const query = (state.search || "").toLowerCase();
  const mode = state.mode || "corr";
  const sortKey = state.sortKey || "abs_corr";
  const sortAsc = !!state.sortAsc;

  const activeIdx = [];
  for (let i = 0; i < data.names.length; i++) {
    if (!query || data.names[i].toLowerCase().indexOf(query) !== -1) activeIdx.push(i);
  }
  const filteredPairs = data.pairs.filter(function(p) {
    if (Math.abs(p.corr) < thr) return false;
    if (!query) return true;
    return p.param_i.toLowerCase().indexOf(query) !== -1 || p.param_j.toLowerCase().indexOf(query) !== -1;
  });
  filteredPairs.sort(function(a, b) {
    let cmp = 0;
    if (sortKey === "param_i") cmp = a.param_i.localeCompare(b.param_i);
    else if (sortKey === "param_j") cmp = a.param_j.localeCompare(b.param_j);
    else if (sortKey === "corr") cmp = a.corr - b.corr;
    else if (sortKey === "cov") cmp = a.cov - b.cov;
    else cmp = a.abs_corr - b.abs_corr;
    return sortAsc ? cmp : -cmp;
  });

  const k = data.kpis;
  let html = "";
  html += '<div class="kpi-grid">';
  html += '<div class="kpi"><div class="label">Parameters</div><div class="val">' + esc(k.n_params) + '</div><div class="hint">' + esc(activeIdx.length) + ' shown</div></div>';
  html += '<div class="kpi"><div class="label">Max Off-Diag |&rho;|</div><div class="val">' + esc(fmt(k.max_abs_corr, 3)) + '</div><div class="hint">' + esc(k.n_pairs) + ' unique pairs</div></div>';
  html += '<div class="kpi"><div class="label">Strong Pairs (|&rho;|&ge;0.5)</div><div class="val">' + esc(k.n_pairs_ge_05) + '</div><div class="hint">&ge;0.8: ' + esc(k.n_pairs_ge_08) + '</div></div>';
  html += '<div class="kpi"><div class="label">Min Variance</div><div class="val">' + esc(fmt(k.min_variance)) + '</div><div class="hint">diagonal C<sub>ii</sub></div></div>';
  html += '</div>';

  html += '<div class="card"><h2>Correlation &amp; Covariance Matrix Explorer</h2>';
  html += '<div class="controls">';
  html += '<input class="input" id="' + esc(mountId) + '-search" placeholder="Filter parameters..." value="' + esc(state.search || "") + '">';
  html += '<label class="slider-group">|&rho;| &ge; <input type="range" id="' + esc(mountId) + '-thr" min="0" max="0.99" step="0.01" value="' + esc(thr.toFixed(2)) + '"><span class="pill" id="' + esc(mountId) + '-thr-val">' + esc(thr.toFixed(2)) + '</span></label>';
  html += '<button class="btn ' + (mode === "corr" ? "active" : "") + '" id="' + esc(mountId) + '-mode-corr">Correlation (&rho;)</button>';
  html += '<button class="btn ' + (mode === "cov" ? "active" : "") + '" id="' + esc(mountId) + '-mode-cov">Covariance (C)</button>';
  html += '</div>';

  html += '<div class="heatmap-layout">';
  html += '<div class="canvas-box"><canvas id="' + esc(mountId) + '-canvas"></canvas><div style="margin-top:6px;font-size:11.5px;color:var(--muted)">Hover cells for exact (&rho;, cov, &sigma;). Blue = &minus;1, neutral = 0, red = +1.</div></div>';

  html += '<div>';
  html += '<div style="margin-bottom:8px;font-weight:700;font-size:13px">Top Correlated Pairs <span class="pill">' + filteredPairs.length + '</span></div>';
  html += '<div class="table-wrap" style="max-height:460px"><table><thead><tr>';
  html += '<th data-csort="param_i">Param i</th><th data-csort="param_j">Param j</th><th class="num" data-csort="corr">&rho;</th><th data-csort="abs_corr">Bar</th><th class="num" data-csort="cov">Cov</th>';
  html += '</tr></thead><tbody>';
  filteredPairs.slice(0, 250).forEach(function(p) {
    const w = Math.round(Math.min(1, Math.abs(p.corr)) * 45);
    const barX = p.corr >= 0 ? 50 : 50 - w;
    const barFill = p.corr >= 0 ? "#d63031" : "#2471da";
    const svg = '<svg width="100" height="12" viewBox="0 0 100 12"><line x1="50" y1="0" x2="50" y2="12" stroke="currentColor" stroke-opacity="0.3"/><rect x="' + barX + '" y="2" width="' + w + '" height="8" rx="2" fill="' + barFill + '"/></svg>';
    html += '<tr><td>' + esc(p.param_i) + '</td><td>' + esc(p.param_j) + '</td><td class="num">' + esc(fmt(p.corr, 4)) + '</td><td>' + svg + '</td><td class="num">' + esc(fmt(p.cov)) + '</td></tr>';
  });
  if (!filteredPairs.length) {
    html += '<tr><td colspan="5" class="cell-muted">No pairs match filter &amp; threshold</td></tr>';
  }
  html += '</tbody></table></div></div></div></div>';

  root.innerHTML = html;

  // Draw HiDPI canvas heatmap
  const canvas = document.getElementById(mountId + "-canvas");
  if (canvas) {
    const m = activeIdx.length;
    const labelPad = Math.min(160, Math.max(70, m > 0 ? 115 : 40));
    const cell = m <= 12 ? 32 : m <= 25 ? 22 : m <= 50 ? 14 : Math.max(5, Math.floor(520 / Math.max(1, m)));
    const gridW = m * cell;
    const width = labelPad + gridW + 24;
    const height = labelPad + gridW + 24;
    const dpr = window.devicePixelRatio || 1;
    canvas.width = Math.max(1, Math.floor(width * dpr));
    canvas.height = Math.max(1, Math.floor(height * dpr));
    canvas.style.width = width + "px";
    canvas.style.height = height + "px";
    const ctx = canvas.getContext("2d");
    if (ctx) {
      ctx.scale(dpr, dpr);
      const dark = (document.documentElement.getAttribute("data-theme") || "light") === "dark";
      ctx.fillStyle = dark ? "#161f2b" : "#ffffff";
      ctx.fillRect(0, 0, width, height);

      let maxCov = 0;
      if (mode === "cov") {
        for (let r = 0; r < m; r++) {
          for (let c = 0; c < m; c++) {
            const v = Math.abs(data.covariance[activeIdx[r]][activeIdx[c]] || 0);
            if (Number.isFinite(v) && v > maxCov) maxCov = v;
          }
        }
      }

      for (let r = 0; r < m; r++) {
        const gi = activeIdx[r];
        for (let c = 0; c < m; c++) {
          const gj = activeIdx[c];
          const rho = data.correlation[gi][gj];
          const cov = data.covariance[gi][gj];
          const pass = gi === gj || (rho !== null && Math.abs(rho) >= thr);
          let valNorm = mode === "cov" ? (maxCov > 0 && cov !== null ? cov / maxCov : 0) : rho;
          ctx.fillStyle = pass ? corrColor(valNorm) : (dark ? "#1d2838" : "#f1f4f9");
          ctx.fillRect(labelPad + c * cell, labelPad + r * cell, cell - 0.5, cell - 0.5);
          if (cell >= 24 && pass && rho !== null) {
            ctx.fillStyle = Math.abs(valNorm || 0) > 0.55 ? "#ffffff" : (dark ? "#e6edf5" : "#1b2430");
            ctx.font = "10px monospace";
            ctx.textAlign = "center";
            ctx.textBaseline = "middle";
            ctx.fillText((mode === "cov" ? fmt(cov, 2) : rho.toFixed(2)), labelPad + c * cell + cell / 2, labelPad + r * cell + cell / 2);
          }
        }
      }

      if (cell >= 10) {
        ctx.fillStyle = dark ? "#c9d6e5" : "#223042";
        ctx.font = Math.min(11, Math.max(8, cell - 3)) + "px monospace";
        for (let r = 0; r < m; r++) {
          const lbl = data.names[activeIdx[r]].slice(0, 18);
          ctx.textAlign = "right";
          ctx.textBaseline = "middle";
          ctx.fillText(lbl, labelPad - 6, labelPad + r * cell + cell / 2);
          ctx.save();
          ctx.translate(labelPad + r * cell + cell / 2, labelPad - 6);
          ctx.rotate(-Math.PI / 3);
          ctx.textAlign = "left";
          ctx.fillText(lbl, 0, 0);
          ctx.restore();
        }
      }

      const tip = document.getElementById("cf-tooltip");
      canvas.onmousemove = function(ev) {
        if (!tip) return;
        const rect = canvas.getBoundingClientRect();
        const x = ev.clientX - rect.left - labelPad;
        const y = ev.clientY - rect.top - labelPad;
        const c = Math.floor(x / cell);
        const r = Math.floor(y / cell);
        if (r >= 0 && r < m && c >= 0 && c < m) {
          const gi = activeIdx[r];
          const gj = activeIdx[c];
          tip.style.display = "block";
          tip.style.left = (ev.clientX + 14) + "px";
          tip.style.top = (ev.clientY + 14) + "px";
          tip.innerHTML =
            "<strong>" + esc(data.names[gi]) + "</strong> &times; <strong>" + esc(data.names[gj]) + "</strong><br>" +
            "corr &rho; = " + esc(fmt(data.correlation[gi][gj], 5)) + "<br>" +
            "cov C<sub>ij</sub> = " + esc(fmt(data.covariance[gi][gj])) + "<br>" +
            "&sigma;<sub>i</sub> = " + esc(fmt(data.sigmas[gi])) + ", &sigma;<sub>j</sub> = " + esc(fmt(data.sigmas[gj]));
        } else {
          tip.style.display = "none";
        }
      };
      canvas.onmouseleave = function() {
        const tipEl = document.getElementById("cf-tooltip");
        if (tipEl) tipEl.style.display = "none";
      };
    }
  }

  const sInput = document.getElementById(mountId + "-search");
  if (sInput) {
    sInput.oninput = function(ev) {
      state.search = ev.target.value;
      renderCovarianceWidget(mountId, data, state);
      const el = document.getElementById(mountId + "-search");
      if (el) { el.focus(); el.setSelectionRange(el.value.length, el.value.length); }
    };
  }
  const thrInput = document.getElementById(mountId + "-thr");
  if (thrInput) {
    thrInput.oninput = function(ev) {
      state.threshold = parseFloat(ev.target.value) || 0;
      renderCovarianceWidget(mountId, data, state);
    };
  }
  const mCorr = document.getElementById(mountId + "-mode-corr");
  if (mCorr) mCorr.onclick = function() { state.mode = "corr"; renderCovarianceWidget(mountId, data, state); };
  const mCov = document.getElementById(mountId + "-mode-cov");
  if (mCov) mCov.onclick = function() { state.mode = "cov"; renderCovarianceWidget(mountId, data, state); };
  root.querySelectorAll("[data-csort]").forEach(function(th) {
    th.onclick = function() {
      const kName = th.getAttribute("data-csort");
      if (state.sortKey === kName) state.sortAsc = !state.sortAsc;
      else { state.sortKey = kName; state.sortAsc = (kName === "param_i" || kName === "param_j"); }
      renderCovarianceWidget(mountId, data, state);
    };
  });
}
"###;

// ============================================================================
// 5. Public HTML5 Renderers
// ============================================================================

/// Render a standalone, zero-CDN offline interactive HTML5 datacard inspector
/// (surpasses CMS Combine's `view_datacard.html`).
///
/// Features:
/// - KPI summary strip + optional compiled [`Model`] summary
/// - Blind-by-default observation toggle (`REV-UX-12`)
/// - Searchable channel × process yield matrix
/// - Searchable & type-filterable systematic effect matrix highlighting asymmetric and large `lnN`,
///   `shape*`, `gmN`, `rateParam`, and `autoMCStats`
/// - Dark / light theme toggle and offline JSON download
pub fn render_datacard_viewer_html(card: &Datacard, model: Option<&Model>, title: &str) -> String {
    render_datacard_viewer_html_with_blind(card, model, title, true)
}

/// Render a standalone, zero-CDN offline interactive HTML5 datacard inspector with explicit
/// blinding control (`EXT-43.4`). When `blind` is `true`, observed counts and pre-fit NLL are
/// redacted from the embedded JSON payload (never written to the HTML file).
pub fn render_datacard_viewer_html_with_blind(
    card: &Datacard,
    model: Option<&Model>,
    title: &str,
    blind: bool,
) -> String {
    let payload = build_datacard_payload(card, model, title, blind);
    let json_script = escape_json_for_script(&payload);
    let escaped_title = escape_html(title);
    let escaped_path = escape_html(&card.path);
    let init_unblinded = if blind { "false" } else { "true" };

    let mut html = String::with_capacity(16 * 1024);
    let _ = write!(
        html,
        r#"<!DOCTYPE html>
<html lang="en" data-theme="light">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{escaped_title}</title>
<style>{BASE_CSS}</style>
</head>
<body>
<header class="topbar">
  <div class="brand">
    <h1>{escaped_title}</h1>
    <div class="sub">hep-combine offline datacard viewer &middot; {escaped_path}</div>
  </div>
  <div class="actions">
    <button class="btn" id="download-json">Download JSON</button>
    <button class="btn" id="theme-toggle">Dark Theme</button>
  </div>
</header>
<main class="container">
  <div id="datacard-root"></div>
  <div class="footer">Generated offline by hep-combine &middot; zero external dependencies</div>
</main>
<div class="tooltip" id="cf-tooltip"></div>
<script>
const DATACARD_DATA = {json_script};
{SHARED_JS}
const dcState = {{ unblinded: {init_unblinded}, chSearch: "", systSearch: "", systFilter: "ALL" }};
document.getElementById("theme-toggle").onclick = toggleTheme;
document.getElementById("download-json").onclick = function() {{
  downloadText("datacard_summary.json", JSON.stringify(DATACARD_DATA, null, 2));
}};
renderDatacardWidget("datacard-root", DATACARD_DATA, dcState);
</script>
</body>
</html>
"#
    );
    html
}

/// Render a standalone, zero-CDN offline interactive HTML5 correlation & covariance heatmap viewer
/// (surpasses CMS Combine's `view_cov_json.html`).
///
/// Features:
/// - Interactive HiDPI HTML5 `<canvas>` correlation & covariance heatmap
/// - Live `|rho| >= threshold` slider masking weak correlations in both heatmap and pairs table
/// - Exact hover tooltip displaying `(param_i, param_j, corr, cov, sigma_i, sigma_j)`
/// - Search filter, sortable top-correlated pairs table with inline diverging SVG bars,
///   dark/light theme toggle, and offline JSON download
pub fn render_covariance_viewer_html(
    names: &[String],
    covariance: &DMatrix<f64>,
    title: &str,
) -> String {
    let payload = build_covariance_payload(names, covariance, title);
    let json_script = escape_json_for_script(&payload);
    let escaped_title = escape_html(title);

    let mut html = String::with_capacity(16 * 1024);
    let _ = write!(
        html,
        r#"<!DOCTYPE html>
<html lang="en" data-theme="light">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{escaped_title}</title>
<style>{BASE_CSS}</style>
</head>
<body>
<header class="topbar">
  <div class="brand">
    <h1>{escaped_title}</h1>
    <div class="sub">hep-combine offline covariance &amp; correlation viewer</div>
  </div>
  <div class="actions">
    <button class="btn" id="download-json">Download JSON</button>
    <button class="btn" id="theme-toggle">Dark Theme</button>
  </div>
</header>
<main class="container">
  <div id="cov-root"></div>
  <div class="footer">Generated offline by hep-combine &middot; zero external dependencies</div>
</main>
<div class="tooltip" id="cf-tooltip"></div>
<script>
const COV_DATA = {json_script};
{SHARED_JS}
const covState = {{ threshold: 0.0, search: "", mode: "corr", sortKey: "abs_corr", sortAsc: false }};
document.getElementById("theme-toggle").onclick = toggleTheme;
document.getElementById("download-json").onclick = function() {{
  downloadText("covariance.json", JSON.stringify(COV_DATA, null, 2));
}};
document.addEventListener("cf-theme-change", function() {{
  renderCovarianceWidget("cov-root", COV_DATA, covState);
}});
renderCovarianceWidget("cov-root", COV_DATA, covState);
</script>
</body>
</html>
"#
    );
    html
}

/// Render the flagship single-file, zero-CDN offline CMS pre-approval HTML5 analysis dashboard.
///
/// Unifies all provided sections of [`HtmlAnalysisReport`] (datacard overview, fit summary &
/// interactive covariance heatmap, sortable/searchable pulls & impacts table with inline SVG
/// tornado & pull whisker graphics, 1D scan & discrete envelope SVG curves, asymptotic limits
/// Brazil band, discovery significance, Goodness-of-Fit toy histogram, embedded raw SVG plots,
/// and one-click JSON download) into one self-contained HTML5 file.
pub fn render_analysis_report_html(report: &HtmlAnalysisReport) -> String {
    let title = if report.title.trim().is_empty() {
        "hep-combine Analysis Report"
    } else {
        report.title.as_str()
    };
    let escaped_title = escape_html(title);
    let subtitle_str = report
        .subtitle
        .as_deref()
        .unwrap_or("hep-combine CMS pre-approval interactive dashboard");
    let escaped_subtitle = escape_html(subtitle_str);

    let datacard_json = report
        .card
        .as_ref()
        .map(|c| build_datacard_payload(c, report.model.as_ref(), title, report.blind))
        .unwrap_or(Value::Null);
    let fit_json = report
        .fit
        .as_ref()
        .map(build_fit_payload)
        .unwrap_or(Value::Null);
    let pulls_impacts_json = if report.pulls.is_some() || report.impacts.is_some() {
        build_pulls_impacts_payload(report.pulls.as_ref(), report.impacts.as_ref())
    } else {
        Value::Null
    };
    let scans_json = if !report.scans.is_empty() || report.envelope.is_some() {
        build_scans_payload(&report.scans, report.envelope.as_ref())
    } else {
        Value::Null
    };
    let limits_json = report
        .limits
        .as_ref()
        .map(|l| build_limits_payload(l, report.blind))
        .unwrap_or(Value::Null);
    let significance_json = report
        .significance
        .as_ref()
        .map(build_significance_payload)
        .unwrap_or(Value::Null);
    let gof_json = report
        .gof
        .as_ref()
        .map(build_gof_payload)
        .unwrap_or(Value::Null);

    let root_payload = json!({
        "format": "hep_combine_html_report_v1",
        "title": title,
        "subtitle": subtitle_str,
        "blind": report.blind,
        "notes": report.notes,
        "datacard": datacard_json,
        "fit": fit_json,
        "pulls_impacts": pulls_impacts_json,
        "scans": scans_json,
        "limits": limits_json,
        "significance": significance_json,
        "gof": gof_json,
        "n_svg_plots": report.svg_plots.len(),
    });
    let json_script = escape_json_for_script(&root_payload);

    // Pre-render embedded SVG plot cards safely as base64 data-URI `<img>` tags (`VAL-22`) so
    // browsers can never execute script, event handlers, `<foreignObject>`, or `javascript:` URIs.
    let mut svg_cards_html = String::new();
    for plot in &report.svg_plots {
        let pt = escape_html(&plot.title);
        let safe_svg = sanitize_embedded_svg(&plot.svg);
        let b64 = base64_encode(safe_svg.as_bytes());
        let _ = write!(
            svg_cards_html,
            r#"<div class="card svg-card"><h2>{pt}</h2><div><img src="data:image/svg+xml;base64,{b64}" alt="{pt}"/></div>"#
        );
        if let Some(cap) = &plot.caption {
            let _ = write!(
                svg_cards_html,
                r#"<div style="margin-top:8px;font-size:12px;color:var(--muted)">{}</div>"#,
                escape_html(cap)
            );
        }
        svg_cards_html.push_str("</div>");
    }

    let report_js = r###"
const rState = {
  activeTab: "overview",
  unblinded: !REPORT.blind,
  dc: { unblinded: !REPORT.blind, chSearch: "", systSearch: "", systFilter: "ALL" },
  cov: { threshold: 0.0, search: "", mode: "corr", sortKey: "abs_corr", sortAsc: false },
  piSearch: "",
  piSort: "impact",
  piAsc: false,
  fitSearch: ""
};

function renderOverview() {
  const el = document.getElementById("panel-overview");
  if (!el) return;
  let html = '<div class="kpi-grid">';
  if (REPORT.fit) {
    const f = REPORT.fit;
    const convBadge = f.converged ? '<span class="pill good">CONVERGED</span>' : '<span class="pill bad">NOT CONVERGED</span>';
    html += '<div class="kpi"><div class="label">Fit Status</div><div class="val">' + convBadge + '</div><div class="hint">EDM = ' + esc(fmt(f.edm)) + ' · ' + esc(fmt(f.seconds, 2)) + 's</div></div>';
    html += '<div class="kpi"><div class="label">Best-Fit NLL</div><div class="val">' + esc(fmt(f.nll, 4)) + '</div><div class="hint">' + esc(f.n_free) + ' free params</div></div>';
  }
  if (REPORT.pulls_impacts && REPORT.pulls_impacts.poi_fit) {
    const pf = REPORT.pulls_impacts.poi_fit;
    html += '<div class="kpi"><div class="label">POI (' + esc(REPORT.pulls_impacts.poi) + ')</div><div class="val">' + esc(fmt(pf[1], 3)) + '</div><div class="hint">[' + esc(fmt(pf[0], 3)) + ', ' + esc(fmt(pf[2], 3)) + ']</div></div>';
  }
  if (REPORT.limits) {
    const exp0 = REPORT.limits.expected && REPORT.limits.expected.exp0 ? REPORT.limits.expected.exp0.value : null;
    const obs = REPORT.limits.observed;
    html += '<div class="kpi"><div class="label">Median Exp Limit</div><div class="val">' + esc(fmt(exp0, 3)) + '</div><div class="hint">Obs: ' + (rState.unblinded ? esc(fmt(obs, 3)) : 'BLINDED') + '</div></div>';
  }
  if (REPORT.significance) {
    html += '<div class="kpi"><div class="label">Significance Z</div><div class="val">' + esc(fmt(REPORT.significance.significance, 3)) + '&sigma;</div><div class="hint">p<sub>0</sub> = ' + esc(fmt(REPORT.significance.pvalue)) + '</div></div>';
  }
  if (REPORT.gof) {
    html += '<div class="kpi"><div class="label">GoF (' + esc(REPORT.gof.algo) + ')</div><div class="val">p = ' + esc(fmt(REPORT.gof.p_value, 3)) + '</div><div class="hint">t<sub>obs</sub> = ' + esc(fmt(REPORT.gof.obs, 2)) + ' (' + esc(REPORT.gof.n_toys) + ' toys)</div></div>';
  }
  if (REPORT.datacard) {
    const k = REPORT.datacard.kpis;
    html += '<div class="kpi"><div class="label">Datacard Scope</div><div class="val">' + esc(k.n_channels) + ' ch &times; ' + esc(k.n_processes) + ' pr</div><div class="hint">' + esc(REPORT.datacard.systematics.length) + ' systematics</div></div>';
  }
  html += '</div>';

  if (REPORT.notes && REPORT.notes.length) {
    html += '<div class="card"><h2>Pre-Approval Notes &amp; Checklist</h2><ul class="note-list">';
    REPORT.notes.forEach(function(n) { html += '<li>' + esc(n) + '</li>'; });
    html += '</ul></div>';
  }
  if (REPORT.fit && REPORT.fit.warnings && REPORT.fit.warnings.length) {
    html += '<div class="card"><h2>Fit Warnings</h2><ul class="note-list">';
    REPORT.fit.warnings.forEach(function(w) { html += '<li>' + esc(w) + '</li>'; });
    html += '</ul></div>';
  }
  el.innerHTML = html;
}

function renderFitPanel() {
  const el = document.getElementById("panel-fit");
  if (!el || !REPORT.fit) return;
  const f = REPORT.fit;
  const q = (rState.fitSearch || "").toLowerCase();
  const rows = f.params.filter(function(p) { return !q || p.name.toLowerCase().indexOf(q) !== -1; });
  let html = '<div class="card"><h2>Post-Fit Parameters <span class="pill">' + rows.length + ' / ' + f.params.length + '</span></h2>';
  html += '<div class="controls"><input class="input" id="fit-param-search" placeholder="Search parameters..." value="' + esc(rState.fitSearch || "") + '"></div>';
  html += '<div class="table-wrap" style="max-height:360px"><table><thead><tr><th>Parameter</th><th class="num">Value</th><th class="num">&plusmn; Error</th><th>Status</th></tr></thead><tbody>';
  rows.forEach(function(p) {
    const st = p.at_bound ? '<span class="pill warn">at bound</span>' : '<span class="pill good">interior</span>';
    html += '<tr><td><strong>' + esc(p.name) + '</strong></td><td class="num">' + esc(fmt(p.value, 4)) + '</td><td class="num">' + esc(fmt(p.error, 4)) + '</td><td>' + st + '</td></tr>';
  });
  html += '</tbody></table></div></div>';

  if (f.weakest_eigenvalues && f.weakest_eigenvalues.length) {
    html += '<div class="card"><h2>Weakest Hessian Directions</h2><div class="table-wrap"><table><thead><tr><th class="num">Eigenvalue</th><th>Dominant Components</th></tr></thead><tbody>';
    f.weakest_eigenvalues.forEach(function(ev) {
      const desc = ev.components.map(function(c) { return (c.weight >= 0 ? "+" : "") + fmt(c.weight, 2) + " " + c.name; }).join(", ");
      html += '<tr><td class="num">' + esc(fmt(ev.eigenvalue)) + '</td><td style="font-family:var(--mono)">' + esc(desc) + '</td></tr>';
    });
    html += '</tbody></table></div></div>';
  }
  html += '<div id="report-cov-mount"></div>';
  el.innerHTML = html;

  const sEl = document.getElementById("fit-param-search");
  if (sEl) {
    sEl.oninput = function(ev) {
      rState.fitSearch = ev.target.value;
      renderFitPanel();
      const inp = document.getElementById("fit-param-search");
      if (inp) { inp.focus(); inp.setSelectionRange(inp.value.length, inp.value.length); }
    };
  }
  if (f.covariance) {
    renderCovarianceWidget("report-cov-mount", f.covariance, rState.cov);
  }
}

function renderPullsImpacts() {
  const el = document.getElementById("panel-pulls");
  if (!el || !REPORT.pulls_impacts) return;
  const pi = REPORT.pulls_impacts;
  const q = (rState.piSearch || "").toLowerCase();
  const rows = pi.rows.filter(function(r) {
    if (!q) return true;
    const gStr = (r.groups || []).join(" ").toLowerCase();
    return r.name.toLowerCase().indexOf(q) !== -1 || gStr.indexOf(q) !== -1;
  });
  rows.sort(function(a, b) {
    const val = function(x, k) {
      if (k === "name") return x.name;
      if (k === "pull") return Math.abs(x.pull == null ? -1 : x.pull);
      if (k === "constraint") return x.constraint == null ? 999 : x.constraint;
      return Math.abs(x.impact == null ? -1 : x.impact);
    };
    const av = val(a, rState.piSort), bv = val(b, rState.piSort);
    let cmp = typeof av === "string" ? av.localeCompare(bv) : av - bv;
    return rState.piAsc ? cmp : -cmp;
  });

  let maxImp = 0;
  pi.rows.forEach(function(r) {
    if (r.impact != null && Math.abs(r.impact) > maxImp) maxImp = Math.abs(r.impact);
  });
  if (maxImp <= 0) maxImp = 1;

  let html = '<div class="card"><h2>Pulls &amp; Impacts on ' + esc(pi.poi) + ' <span class="pill">' + rows.length + ' / ' + pi.rows.length + '</span></h2>';
  html += '<div class="controls">';
  html += '<input class="input" id="pi-search" placeholder="Search nuisance or group..." value="' + esc(rState.piSearch || "") + '">';
  html += '<button class="btn ' + (rState.piSort === "impact" ? "active" : "") + '" data-pisort="impact">Sort: |Impact|</button>';
  html += '<button class="btn ' + (rState.piSort === "pull" ? "active" : "") + '" data-pisort="pull">Sort: |Pull|</button>';
  html += '<button class="btn ' + (rState.piSort === "constraint" ? "active" : "") + '" data-pisort="constraint">Sort: Constraint</button>';
  html += '<button class="btn ' + (rState.piSort === "name" ? "active" : "") + '" data-pisort="name">Sort: Name</button>';
  html += '</div>';

  html += '<div class="table-wrap"><table><thead><tr>';
  html += '<th>Nuisance</th><th>Pull Whisker (&plusmn;2&sigma;)</th><th class="num">Pull</th><th class="num">&sigma;/&sigma;<sub>0</sub></th><th class="num">diffPull</th><th class="num">&Delta;' + esc(pi.poi) + ' (&minus;/&plus;)</th><th>Tornado Impact</th><th class="num">|Impact|</th>';
  html += '</tr></thead><tbody>';

  rows.forEach(function(r) {
    // Inline SVG Pull Whisker (-2.5 to +2.5 sigma mapped to 0..120)
    const mapX = function(z) { return 60 + Math.max(-2.4, Math.min(2.4, z)) * 22; };
    let pullSvg = '<svg width="120" height="18" viewBox="0 0 120 18">';
    pullSvg += '<rect x="16" y="2" width="88" height="14" fill="#e3a008" fill-opacity="0.16"/>';
    pullSvg += '<rect x="38" y="2" width="44" height="14" fill="#17803d" fill-opacity="0.18"/>';
    pullSvg += '<line x1="60" y1="0" x2="60" y2="18" stroke="currentColor" stroke-opacity="0.35" stroke-dasharray="2,2"/>';
    if (r.pull !== null && r.pull !== undefined) {
      const cx = mapX(r.pull);
      const halfW = (r.constraint != null ? r.constraint : 1.0) * 22;
      const x1 = Math.max(4, cx - halfW), x2 = Math.min(116, cx + halfW);
      pullSvg += '<line x1="' + x1.toFixed(1) + '" y1="9" x2="' + x2.toFixed(1) + '" y2="9" stroke="currentColor" stroke-width="1.6"/>';
      pullSvg += '<circle cx="' + cx.toFixed(1) + '" cy="9" r="3.2" fill="var(--accent)"/>';
    }
    pullSvg += '</svg>';

    // Inline SVG Tornado Bar (center 70, range +/- 64)
    const impLo = r.impact_lo != null ? r.impact_lo : 0;
    const impHi = r.impact_hi != null ? r.impact_hi : 0;
    const scale = 64 / maxImp;
    const drawBar = function(val, color) {
      const w = Math.abs(val) * scale;
      const x = val >= 0 ? 70 : 70 - w;
      return '<rect x="' + x.toFixed(1) + '" y="3" width="' + w.toFixed(1) + '" height="12" rx="2" fill="' + color + '" fill-opacity="0.82"/>';
    };
    let tornSvg = '<svg width="140" height="18" viewBox="0 0 140 18">';
    tornSvg += '<line x1="70" y1="0" x2="70" y2="18" stroke="currentColor" stroke-opacity="0.35"/>';
    tornSvg += drawBar(impLo, "#2471da") + drawBar(impHi, "#e05a2b");
    tornSvg += '</svg>';

    const grp = (r.groups && r.groups.length) ? ' <span class="pill">' + esc(r.groups.join(",")) + '</span>' : '';
    const dStr = (r.impact_lo != null || r.impact_hi != null)
      ? (fmt(r.impact_lo, 4) + " / " + fmt(r.impact_hi, 4))
      : "-";
    html += '<tr><td><strong>' + esc(r.name) + '</strong>' + grp + '</td>';
    html += '<td>' + pullSvg + '</td>';
    html += '<td class="num">' + esc(fmt(r.pull, 3)) + '</td>';
    html += '<td class="num">' + esc(fmt(r.constraint, 3)) + '</td>';
    html += '<td class="num">' + esc(fmt(r.diff_pull, 3)) + '</td>';
    html += '<td class="num">' + esc(dStr) + '</td>';
    html += '<td>' + tornSvg + '</td>';
    html += '<td class="num"><strong>' + esc(fmt(r.impact, 4)) + '</strong></td></tr>';
  });
  html += '</tbody></table></div></div>';
  el.innerHTML = html;

  const sEl = document.getElementById("pi-search");
  if (sEl) {
    sEl.oninput = function(ev) {
      rState.piSearch = ev.target.value;
      renderPullsImpacts();
      const inp = document.getElementById("pi-search");
      if (inp) { inp.focus(); inp.setSelectionRange(inp.value.length, inp.value.length); }
    };
  }
  el.querySelectorAll("[data-pisort]").forEach(function(btn) {
    btn.onclick = function() {
      const k = btn.getAttribute("data-pisort");
      if (rState.piSort === k) rState.piAsc = !rState.piAsc;
      else { rState.piSort = k; rState.piAsc = (k === "name" || k === "constraint"); }
      renderPullsImpacts();
    };
  });
}

function renderScansPanel() {
  const el = document.getElementById("panel-scans");
  if (!el || !REPORT.scans) return;
  const curves = [];
  (REPORT.scans.series || []).forEach(function(s) {
    curves.push({ label: s.label, poi: s.poi_name, pts: s.points, dash: "" });
  });
  if (REPORT.scans.envelope) {
    const env = REPORT.scans.envelope;
    curves.push({
      label: "Discrete Envelope (" + env.poi + ")",
      poi: env.poi,
      pts: env.points.filter(function(p) { return p.poi_val != null && p.delta_2nll != null; }).map(function(p) { return [p.poi_val, p.delta_2nll]; }),
      dash: ""
    });
    curves.push({
      label: "Laplace-BMA",
      poi: env.poi,
      pts: env.points.filter(function(p) { return p.poi_val != null && p.bma_delta_2nll != null; }).map(function(p) { return [p.poi_val, p.bma_delta_2nll]; }),
      dash: "5,3"
    });
  }

  let xmin = Infinity, xmax = -Infinity, ymax = 5.0;
  curves.forEach(function(c) {
    c.pts.forEach(function(pt) {
      if (pt[0] < xmin) xmin = pt[0];
      if (pt[0] > xmax) xmax = pt[0];
      if (pt[1] > ymax && pt[1] <= 25) ymax = pt[1];
    });
  });
  if (!Number.isFinite(xmin) || xmax <= xmin) { xmin = 0; xmax = 1; }
  ymax = Math.max(4.5, Math.min(25, ymax * 1.1));

  const W = 720, H = 300, padL = 54, padR = 24, padT = 20, padB = 36;
  const sx = function(x) { return padL + (x - xmin) / (xmax - xmin) * (W - padL - padR); };
  const sy = function(y) { return H - padB - Math.min(y, ymax) / ymax * (H - padT - padB); };
  const colors = ["#1d5fd6", "#d63031", "#17803d", "#b45309", "#7c3aed"];

  let svg = '<svg viewBox="0 0 ' + W + ' ' + H + '" style="max-width:780px;width:100%;height:auto">';
  svg += '<rect x="' + padL + '" y="' + padT + '" width="' + (W - padL - padR) + '" height="' + (H - padT - padB) + '" fill="none" stroke="currentColor" stroke-opacity="0.25"/>';
  [1.0, 3.8415].forEach(function(lvl, i) {
    const yy = sy(lvl);
    svg += '<line x1="' + padL + '" y1="' + yy.toFixed(1) + '" x2="' + (W - padR) + '" y2="' + yy.toFixed(1) + '" stroke="currentColor" stroke-opacity="0.35" stroke-dasharray="4,4"/>';
    svg += '<text x="' + (W - padR - 4) + '" y="' + (yy - 4).toFixed(1) + '" text-anchor="end" font-size="10" fill="currentColor">' + (i === 0 ? "68% CL (1.0)" : "95% CL (3.84)") + '</text>';
  });
  curves.forEach(function(c, idx) {
    if (!c.pts.length) return;
    const d = c.pts.map(function(pt, i) { return (i === 0 ? "M" : "L") + sx(pt[0]).toFixed(1) + "," + sy(pt[1]).toFixed(1); }).join(" ");
    svg += '<path d="' + d + '" fill="none" stroke="' + colors[idx % colors.length] + '" stroke-width="2.2"' + (c.dash ? ' stroke-dasharray="' + c.dash + '"' : '') + '/>';
  });
  svg += '<text x="' + ((padL + W - padR) / 2) + '" y="' + (H - 8) + '" text-anchor="middle" font-size="11" fill="currentColor">' + esc(curves[0] ? curves[0].poi : "POI") + '</text>';
  svg += '<text x="16" y="' + ((padT + H - padB) / 2) + '" text-anchor="middle" font-size="11" fill="currentColor" transform="rotate(-90 16 ' + ((padT + H - padB) / 2) + ')">2&Delta;NLL</text>';
  svg += '</svg>';

  let html = '<div class="card"><h2>1D Profile Likelihood &amp; Envelope Scan</h2>' + svg;
  html += '<div class="controls" style="margin-top:8px">';
  curves.forEach(function(c, idx) {
    html += '<span class="pill" style="border-color:' + colors[idx % colors.length] + ';color:' + colors[idx % colors.length] + '">' + esc(c.label) + '</span>';
  });
  html += '</div></div>';

  if (REPORT.scans.envelope) {
    const env = REPORT.scans.envelope;
    html += '<div class="card"><h2>Discrete Envelope Table <span class="pill">' + esc(env.poi) + '</span></h2>';
    html += '<div class="table-wrap" style="max-height:320px"><table><thead><tr><th class="num">' + esc(env.poi) + '</th><th class="num">2&Delta;NLL (Env)</th><th class="num">2&Delta;NLL (BMA)</th><th>Winning PDF</th></tr></thead><tbody>';
    env.points.forEach(function(p) {
      html += '<tr><td class="num">' + esc(fmt(p.poi_val, 4)) + '</td><td class="num">' + esc(fmt(p.delta_2nll, 4)) + '</td><td class="num">' + esc(fmt(p.bma_delta_2nll, 4)) + '</td><td>' + esc(p.winning_label) + '</td></tr>';
    });
    html += '</tbody></table></div></div>';
  }
  el.innerHTML = html;
}

function renderLimitsGofPanel() {
  const el = document.getElementById("panel-stats");
  if (!el) return;
  let html = "";
  if (REPORT.limits) {
    const L = REPORT.limits;
    const e = L.expected;
    const vals = ["exp-2", "exp-1", "exp0", "exp+1", "exp+2"].map(function(k) { return e[k] ? e[k].value : null; });
    const obs = rState.unblinded ? L.observed : null;
    const finiteVals = vals.concat(obs != null ? [obs] : []).filter(function(v) { return v != null && Number.isFinite(v); });
    const vmin = finiteVals.length ? Math.min.apply(null, finiteVals) * 0.85 : 0;
    const vmax = finiteVals.length ? Math.max.apply(null, finiteVals) * 1.15 : 1;
    const span = vmax > vmin ? vmax - vmin : 1;
    const bx = function(v) { return 30 + ((v - vmin) / span) * 460; };
    let bSvg = '<svg viewBox="0 0 520 72" style="max-width:560px;width:100%;height:auto">';
    if (vals[0] != null && vals[4] != null) bSvg += '<rect x="' + bx(vals[0]).toFixed(1) + '" y="16" width="' + Math.max(1, bx(vals[4]) - bx(vals[0])).toFixed(1) + '" height="28" rx="3" fill="#facc15"/>';
    if (vals[1] != null && vals[3] != null) bSvg += '<rect x="' + bx(vals[1]).toFixed(1) + '" y="16" width="' + Math.max(1, bx(vals[3]) - bx(vals[1])).toFixed(1) + '" height="28" rx="3" fill="#22c55e"/>';
    if (vals[2] != null) bSvg += '<line x1="' + bx(vals[2]).toFixed(1) + '" y1="12" x2="' + bx(vals[2]).toFixed(1) + '" y2="48" stroke="#111" stroke-width="2" stroke-dasharray="4,3"/>';
    if (obs != null) bSvg += '<circle cx="' + bx(obs).toFixed(1) + '" cy="30" r="5" fill="#c02626"/>';
    bSvg += '<text x="30" y="64" font-size="10" fill="currentColor">' + esc(fmt(vmin, 3)) + '</text>';
    bSvg += '<text x="490" y="64" text-anchor="end" font-size="10" fill="currentColor">' + esc(fmt(vmax, 3)) + '</text></svg>';

    html += '<div class="card"><h2>Asymptotic Upper Limits (Brazil Band)</h2>' + bSvg;
    html += '<div class="table-wrap" style="margin-top:10px"><table><thead><tr><th>Quantile</th><th class="num">Upper Limit</th></tr></thead><tbody>';
    ["exp-2", "exp-1", "exp0", "exp+1", "exp+2"].forEach(function(k) {
      html += '<tr><td>' + esc(k) + '</td><td class="num">' + esc(fmt(e[k] ? e[k].value : null, 4)) + '</td></tr>';
    });
    html += '<tr><td><strong>observed</strong></td><td class="num">' + (rState.unblinded ? esc(fmt(L.observed, 4)) : '<span class="pill">BLINDED</span>') + '</td></tr>';
    html += '</tbody></table></div></div>';
  }
  if (REPORT.significance) {
    const s = REPORT.significance;
    html += '<div class="card"><h2>Discovery Significance</h2><div class="kpi-grid">';
    html += '<div class="kpi"><div class="label">Z</div><div class="val">' + esc(fmt(s.significance, 4)) + '&sigma;</div></div>';
    html += '<div class="kpi"><div class="label">q<sub>0</sub></div><div class="val">' + esc(fmt(s.q0, 4)) + '</div></div>';
    html += '<div class="kpi"><div class="label">p<sub>0</sub></div><div class="val">' + esc(fmt(s.pvalue)) + '</div></div>';
    html += '<div class="kpi"><div class="label">Best-fit &mu;</div><div class="val">' + esc(fmt(s.best_r, 4)) + '</div></div>';
    html += '</div></div>';
  }
  if (REPORT.gof) {
    const g = REPORT.gof;
    const toys = (g.toys || []).filter(function(v) { return v != null && Number.isFinite(v); });
    let hSvg = "";
    if (toys.length) {
      const lo = Math.min.apply(null, toys.concat(g.obs != null ? [g.obs] : []));
      const hi = Math.max.apply(null, toys.concat(g.obs != null ? [g.obs] : []));
      const nb = Math.min(24, Math.max(8, Math.round(Math.sqrt(toys.length))));
      const bins = new Array(nb).fill(0);
      const sp = hi > lo ? hi - lo : 1;
      toys.forEach(function(t) {
        const bi = Math.min(nb - 1, Math.max(0, Math.floor(((t - lo) / sp) * nb)));
        bins[bi] += 1;
      });
      const maxC = Math.max.apply(null, bins) || 1;
      const W = 520, H = 180, pL = 36, pR = 16, pT = 16, pB = 28;
      const bw = (W - pL - pR) / nb;
      hSvg = '<svg viewBox="0 0 ' + W + ' ' + H + '" style="max-width:560px;width:100%;height:auto">';
      bins.forEach(function(cnt, i) {
        const bh = (cnt / maxC) * (H - pT - pB);
        hSvg += '<rect x="' + (pL + i * bw).toFixed(1) + '" y="' + (H - pB - bh).toFixed(1) + '" width="' + Math.max(1, bw - 1).toFixed(1) + '" height="' + bh.toFixed(1) + '" fill="#1d5fd6" fill-opacity="0.65"/>';
      });
      if (g.obs != null) {
        const ox = pL + ((g.obs - lo) / sp) * (W - pL - pR);
        hSvg += '<line x1="' + ox.toFixed(1) + '" y1="' + pT + '" x2="' + ox.toFixed(1) + '" y2="' + (H - pB) + '" stroke="#c02626" stroke-width="2.4"/>';
      }
      hSvg += '<text x="' + pL + '" y="' + (H - 8) + '" font-size="10" fill="currentColor">' + esc(fmt(lo, 2)) + '</text>';
      hSvg += '<text x="' + (W - pR) + '" y="' + (H - 8) + '" text-anchor="end" font-size="10" fill="currentColor">' + esc(fmt(hi, 2)) + '</text></svg>';
    }
    html += '<div class="card"><h2>Goodness-of-Fit (' + esc(g.algo) + ')</h2>' + hSvg;
    html += '<div class="controls" style="margin-top:8px"><span class="pill">t<sub>obs</sub> = ' + esc(fmt(g.obs, 3)) + '</span><span class="pill">p-value = ' + esc(fmt(g.p_value, 4)) + ' &plusmn; ' + esc(fmt(g.p_value_err, 4)) + '</span><span class="pill">toys = ' + esc(g.n_toys) + '</span></div></div>';
  }
  el.innerHTML = html;
}

function activateTab(tabId) {
  rState.activeTab = tabId;
  document.querySelectorAll(".tab-btn").forEach(function(b) {
    b.classList.toggle("active", b.getAttribute("data-tab") === tabId);
  });
  document.querySelectorAll(".panel").forEach(function(p) {
    p.classList.toggle("active", p.id === "panel-" + tabId);
  });
  if (tabId === "fit" && REPORT.fit && REPORT.fit.covariance) {
    renderCovarianceWidget("report-cov-mount", REPORT.fit.covariance, rState.cov);
  }
}

document.getElementById("theme-toggle").onclick = toggleTheme;
document.getElementById("download-json").onclick = function() {
  downloadText("analysis_report.json", JSON.stringify(REPORT, null, 2));
};
const topBlindBtn = document.getElementById("global-blind-toggle");
if (topBlindBtn) {
  topBlindBtn.onclick = function() {
    rState.unblinded = !rState.unblinded;
    rState.dc.unblinded = rState.unblinded;
    topBlindBtn.textContent = rState.unblinded ? "Re-blind Data" : "Reveal Observed";
    renderOverview();
    if (REPORT.datacard) renderDatacardWidget("panel-datacard", REPORT.datacard, rState.dc);
    renderLimitsGofPanel();
  };
}
document.querySelectorAll(".tab-btn").forEach(function(b) {
  b.onclick = function() { activateTab(b.getAttribute("data-tab")); };
});
document.addEventListener("cf-theme-change", function() {
  if (REPORT.fit && REPORT.fit.covariance) {
    renderCovarianceWidget("report-cov-mount", REPORT.fit.covariance, rState.cov);
  }
});

renderOverview();
if (REPORT.datacard) renderDatacardWidget("panel-datacard", REPORT.datacard, rState.dc);
if (REPORT.fit) renderFitPanel();
if (REPORT.pulls_impacts) renderPullsImpacts();
if (REPORT.scans) renderScansPanel();
if (REPORT.limits || REPORT.significance || REPORT.gof) renderLimitsGofPanel();
activateTab("overview");
"###;

    // Build dynamic tab buttons for populated sections.
    let mut tabs_html =
        String::from(r#"<button class="tab-btn active" data-tab="overview">Overview</button>"#);
    if report.card.is_some() {
        tabs_html.push_str(r#"<button class="tab-btn" data-tab="datacard">Datacard</button>"#);
    }
    if report.fit.is_some() {
        tabs_html
            .push_str(r#"<button class="tab-btn" data-tab="fit">Fit &amp; Covariance</button>"#);
    }
    if report.pulls.is_some() || report.impacts.is_some() {
        tabs_html
            .push_str(r#"<button class="tab-btn" data-tab="pulls">Pulls &amp; Impacts</button>"#);
    }
    if !report.scans.is_empty() || report.envelope.is_some() {
        tabs_html
            .push_str(r#"<button class="tab-btn" data-tab="scans">Scans &amp; Envelope</button>"#);
    }
    if report.limits.is_some() || report.significance.is_some() || report.gof.is_some() {
        tabs_html.push_str(r#"<button class="tab-btn" data-tab="stats">Limits &amp; GoF</button>"#);
    }
    if !report.svg_plots.is_empty() {
        tabs_html.push_str(r#"<button class="tab-btn" data-tab="plots">Plots</button>"#);
    }

    let blind_btn_html = if report.blind {
        String::from(r#"<span class="pill">BLINDED (observed data redacted)</span>"#)
    } else if report.card.is_some() || report.limits.is_some() {
        String::from(r#"<button class="btn" id="global-blind-toggle">Re-blind Data</button>"#)
    } else {
        String::new()
    };

    let mut html = String::with_capacity(32 * 1024);
    let _ = write!(
        html,
        r#"<!DOCTYPE html>
<html lang="en" data-theme="light">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{escaped_title}</title>
<style>{BASE_CSS}</style>
</head>
<body>
<header class="topbar">
  <div class="brand">
    <h1>{escaped_title}</h1>
    <div class="sub">{escaped_subtitle}</div>
  </div>
  <div class="actions">
    {blind_btn_html}
    <button class="btn" id="download-json">Download JSON</button>
    <button class="btn" id="theme-toggle">Dark Theme</button>
  </div>
</header>
<main class="container">
  <nav class="tabs">{tabs_html}</nav>
  <section class="panel active" id="panel-overview"></section>
  <section class="panel" id="panel-datacard"></section>
  <section class="panel" id="panel-fit"></section>
  <section class="panel" id="panel-pulls"></section>
  <section class="panel" id="panel-scans"></section>
  <section class="panel" id="panel-stats"></section>
  <section class="panel" id="panel-plots"><div class="svg-grid">{svg_cards_html}</div></section>
  <div class="footer">Generated offline by hep-combine &middot; zero external dependencies</div>
</main>
<div class="tooltip" id="cf-tooltip"></div>
<script>
const REPORT = {json_script};
{SHARED_JS}
{report_js}
</script>
</body>
</html>
"#
    );
    html
}
