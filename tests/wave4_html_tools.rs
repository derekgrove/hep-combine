//! Wave 4 (`v1.0.0`) integration tests for:
//! - Zero-CDN offline interactive HTML5 viewers (`src/html_viewer.rs`: `G4.05`, `REV-UX-12`)
//! - Datacard uncertainty pruning, `AutoRebin` + `apply_rebin_map`, and tidy DataFrame CSV/JSON export
//!   (`src/cards/tools.rs`: `G4.05`).

use nalgebra::DMatrix;
use serde_json::Value;

use hep_combine::cards::combine_cards::format_datacard;
use hep_combine::cards::tools::{
    apply_rebin_map, auto_rebin_histogram, card_to_csv, card_to_records, card_to_records_json,
    prune_uncertainties, AutoRebinOptions, MergeDirection, PruneOptions,
};
use hep_combine::datacard;
use hep_combine::diagnostics::fit_diagnostics;
use hep_combine::discrete::{
    profile_envelope_1d, DiscreteCandidate, DiscreteModel, DiscreteSlot, EnvelopeStrategy,
};
use hep_combine::fit::fit;
use hep_combine::html_viewer::{
    escape_html, escape_json_for_script, render_analysis_report_html,
    render_covariance_viewer_html, render_datacard_viewer_html, HtmlAnalysisReport, HtmlScanSeries,
    HtmlSvgPlot,
};
use hep_combine::impacts::impacts;
use hep_combine::model::Model;
use hep_combine::parametric::{
    ParamComponent, ParametricChannel, ParametricModel, UnbinnedDataset,
};
use hep_combine::pdfs::{Exponential, Gaussian, ParamRef, Pdf, PowerLaw};
use hep_combine::pulls::{PullDef, PullTable};
use hep_combine::stats::{limits, significance};
use hep_combine::zscore::GofSummary;

const RICH_CARD: &str = "\
imax 2
jmax 2
kmax *
---
bin          sr1   sr2
observation  42    18
---
bin          sr1   sr1   sr1   sr2   sr2   sr2
process      sig   bkg1  bkg2  sig   bkg1  bkg2
process      0     1     2     0     1     2
rate         10    25    5     6     10    2
---
lumi         lnN   1.025 1.025 1.025 1.025 1.025 1.025
jes          lnN   0.92/1.10 0.95/1.06 - 0.90/1.12 0.96/1.05 -
big_theory   lnN   -     1.30  -     -     1.25  -
flat_norm    lnU   -     -     1.50  -     -     1.50
cr_stat      gmN 10 -    -     0.5   -     -     0.2
sf_bkg1      rateParam sr* bkg1 1.0 [0.2,3.0]
sr1          autoMCStats 10 0 1
theory group = big_theory jes
";

fn assert_valid_zero_cdn_html5(html: &str) {
    assert!(
        html.starts_with("<!DOCTYPE html>"),
        "expected HTML5 DOCTYPE header"
    );
    assert!(html.contains("<html"), "expected <html> tag");
    assert!(html.contains("</html>"), "expected closing </html> tag");
    assert!(html.contains("<head>"), "expected <head> tag");
    assert!(html.contains("<body>"), "expected <body> tag");
    assert!(html.contains("</body>"), "expected closing </body> tag");
    assert!(
        !html.contains("http://") && !html.contains("https://"),
        "HTML output must have ZERO external http:// or https:// URLs"
    );
    let lower = html.to_ascii_lowercase();
    assert!(
        !lower.contains("<script src="),
        "HTML output must have zero external <script src=...> tags"
    );
    assert!(
        !lower.contains("<link "),
        "HTML output must have zero external <link ...> tags"
    );
}

fn extract_const_json(html: &str, const_name: &str) -> Value {
    let marker = format!("const {const_name} = ");
    let start = html
        .find(&marker)
        .unwrap_or_else(|| panic!("missing `{marker}` in HTML"))
        + marker.len();
    let tail = &html[start..];
    let end = tail
        .find(";\n")
        .unwrap_or_else(|| panic!("missing terminating `;\\n` after `{marker}`"));
    let json_text = &tail[..end];
    serde_json::from_str(json_text)
        .unwrap_or_else(|e| panic!("invalid embedded JSON for `{const_name}`: {e}\n{json_text}"))
}

// ============================================================================
// 1. Offline Zero-CDN Interactive HTML5 Viewers
// ============================================================================

#[test]
fn datacard_viewer_html_structure_zero_cdn_and_payload() {
    let card = datacard::parse("rich.txt", RICH_CARD).expect("rich card parses");
    let model = Model::new(&card, None).expect("model builds");
    let html = render_datacard_viewer_html(&card, Some(&model), "CMS Rich Datacard");

    assert_valid_zero_cdn_html5(&html);
    assert!(
        html.contains("theme-toggle"),
        "missing dark/light theme toggle"
    );
    assert!(
        html.contains("download-json"),
        "missing JSON download action"
    );
    assert!(
        html.contains("Reveal Observed Data"),
        "missing blind toggle label"
    );

    let payload = extract_const_json(&html, "DATACARD_DATA");
    assert_eq!(payload["title"], "CMS Rich Datacard");
    assert_eq!(payload["blind"], true);
    assert_eq!(payload["kpis"]["n_channels"], 2);
    assert_eq!(payload["kpis"]["n_processes"], 3);
    assert_eq!(payload["kpis"]["n_signals"], 1);
    assert_eq!(payload["kpis"]["n_backgrounds"], 2);
    assert_eq!(payload["kpis"]["n_asymmetric_systs"], 1);
    // Both `big_theory` (1.30 -> 30%) and `flat_norm` (lnU 1.50 -> 50%) have >= 20% deviation
    assert_eq!(payload["kpis"]["n_large_systs"], 2);
    assert_eq!(payload["kpis"]["n_auto_mc_stats"], 1);
    assert!(payload["model"].is_object());
    assert_eq!(payload["model"]["pois"], serde_json::json!(["r"]));

    let systs = payload["systematics"]
        .as_array()
        .expect("systematics array");
    let kinds: Vec<&str> = systs.iter().filter_map(|s| s["kind"].as_str()).collect();
    assert!(kinds.contains(&"lnN"));
    assert!(kinds.contains(&"lnU"));
    assert!(kinds.contains(&"gmN"));
    assert!(kinds.contains(&"rateParam"));
    assert!(kinds.contains(&"autoMCStats"));

    let jes = systs
        .iter()
        .find(|s| s["name"] == "jes")
        .expect("jes systematic present");
    assert_eq!(jes["asymmetric"], true);

    let big = systs
        .iter()
        .find(|s| s["name"] == "big_theory")
        .expect("big_theory systematic present");
    assert_eq!(big["large"], true);
}

#[test]
fn covariance_viewer_html_canvas_correlations_and_slider() {
    let names = vec!["r".to_string(), "lumi".to_string(), "bkg_norm".to_string()];
    // Variances: 4.0 (sigma=2), 1.0 (sigma=1), 9.0 (sigma=3)
    // Cov(0,1) = 1.6 => rho = 1.6 / (2*1) = 0.8
    // Cov(0,2) = -3.0 => rho = -3.0 / (2*3) = -0.5
    // Cov(1,2) = 0.0 => rho = 0.0
    let cov = DMatrix::from_row_slice(
        3,
        3,
        &[
            4.0, 1.6, -3.0, //
            1.6, 1.0, 0.0, //
            -3.0, 0.0, 9.0,
        ],
    );

    let html = render_covariance_viewer_html(&names, &cov, "Fit Covariance Matrix");
    assert_valid_zero_cdn_html5(&html);
    assert!(html.contains("<canvas"), "missing interactive HTML5 canvas");
    assert!(
        html.contains("type=\"range\""),
        "missing correlation threshold slider"
    );
    assert!(
        html.contains("cf-tooltip"),
        "missing hover tooltip container"
    );
    assert!(html.contains("theme-toggle"), "missing theme toggle");

    let payload = extract_const_json(&html, "COV_DATA");
    assert_eq!(payload["n_params"], 3);
    assert_eq!(payload["kpis"]["n_pairs"], 3);
    assert_eq!(payload["kpis"]["n_pairs_ge_05"], 2);
    assert_eq!(payload["kpis"]["n_pairs_ge_08"], 1);

    let rho_01 = payload["correlation"][0][1]
        .as_f64()
        .expect("rho_01 finite");
    let rho_02 = payload["correlation"][0][2]
        .as_f64()
        .expect("rho_02 finite");
    let rho_12 = payload["correlation"][1][2]
        .as_f64()
        .expect("rho_12 finite");
    assert!((rho_01 - 0.8).abs() < 1e-12);
    assert!((rho_02 + 0.5).abs() < 1e-12);
    assert!(rho_12.abs() < 1e-12);

    let pairs = payload["pairs"].as_array().expect("pairs array");
    assert_eq!(pairs.len(), 3);
    // Sorted descending by |rho|: (r, lumi) = 0.8, (r, bkg_norm) = -0.5, (lumi, bkg_norm) = 0.0
    assert_eq!(pairs[0]["param_i"], "r");
    assert_eq!(pairs[0]["param_j"], "lumi");
    assert_eq!(pairs[1]["param_i"], "r");
    assert_eq!(pairs[1]["param_j"], "bkg_norm");

    // Edge case: zero variance & mismatched sizes must not panic
    let degenerate = DMatrix::zeros(2, 2);
    let deg_html = render_covariance_viewer_html(&names, &degenerate, "Degenerate");
    assert_valid_zero_cdn_html5(&deg_html);
    let deg_payload = extract_const_json(&deg_html, "COV_DATA");
    assert_eq!(deg_payload["n_params"], 2);
}

#[test]
fn analysis_report_html_full_cms_dashboard() {
    let card_text = "\
imax 2
jmax 1
kmax *
---
bin          sr   cr
observation  35   105
---
bin          sr   sr   cr   cr
process      sig  bkg  sig  bkg
process      0    1    0    1
rate         12   20   0.5  100
---
lumi         lnN  1.05 1.05 1.05 1.05
bkg_syst     lnN  -    1.15 -    1.08
";
    let card = datacard::parse("analysis.txt", card_text).expect("card parses");
    let model = Model::new(&card, None).expect("model builds");
    let fit_res = fit(&model, &[], None, &hep_combine::quiet).expect("fit succeeds");
    let diag =
        fit_diagnostics(&model, 0, 1, false, &hep_combine::quiet).expect("diagnostics succeeds");
    let pull_table = PullTable::from_diagnostics(&model, &diag, PullDef::RelDiffAsymErrs);
    let imp = impacts(&model, 0.0, &[], None, &hep_combine::quiet).expect("impacts succeeds");
    let lim = limits(&model, 0.95, false, true, &hep_combine::quiet).expect("limits succeeds");
    let sig = significance(&model, false, 1.0, &hep_combine::quiet);
    let gof = GofSummary::new(
        125.0,
        "saturated",
        1.85,
        &[0.4, 0.9, 1.2, 1.5, 2.1, 2.6, 3.0, 0.7, 1.4, 2.3],
    );

    // Build a tiny 2-candidate discrete envelope scan for the Envelope tab
    let data_pts: Vec<f64> = (0..40).map(|i| 105.0 + (i as f64) * 1.1).collect();
    let ds = UnbinnedDataset::from_1d("mgg", data_pts).expect("dataset valid");
    let mut pm = ParametricModel::new();
    let r_idx = pm.add_poi("r", 0.5, (-2.0, 5.0)).expect("add poi");
    let nbkg_idx = pm.add_param("n_bkg", 35.0, (1.0, 500.0)).expect("add nbkg");
    let tau_idx = pm.add_param("tau", -0.02, (-0.5, -0.001)).expect("add tau");
    let alpha_idx = pm
        .add_param("alpha", -2.0, (-10.0, -0.1))
        .expect("add alpha");

    let sig_pdf = Pdf::Gaussian(Gaussian {
        obs_idx: 0,
        mean: ParamRef::Const(125.0),
        sigma: ParamRef::Const(2.0),
    });
    let bkg_exp = Pdf::Exponential(Exponential {
        obs_idx: 0,
        lambda: ParamRef::Param(tau_idx),
    });
    let bkg_pow = Pdf::PowerLaw(PowerLaw {
        obs_idx: 0,
        alpha: ParamRef::Param(alpha_idx),
    });
    let sig_yield = ParamRef::from_expr_str("10.0 * @0", vec![r_idx]).expect("sig yield expr");

    pm.add_channel(ParametricChannel::Unbinned {
        name: "cat0".into(),
        observables: vec!["mgg".into()],
        domain: vec![(100.0, 160.0)],
        components: vec![
            ParamComponent {
                name: "sig".into(),
                pdf: sig_pdf,
                yield_ref: sig_yield,
                is_signal: true,
            },
            ParamComponent {
                name: "bkg".into(),
                pdf: bkg_exp.clone(),
                yield_ref: ParamRef::Param(nbkg_idx),
                is_signal: false,
            },
        ],
        data: ds,
        masked: false,
        extended: true,
    })
    .expect("add channel");

    let slot = DiscreteSlot::new(
        "pdfindex_cat0",
        0,
        1,
        vec![
            DiscreteCandidate::new("exp", bkg_exp),
            DiscreteCandidate::new("pow", bkg_pow),
        ],
    );
    let dm = DiscreteModel::new(pm, vec![slot]).expect("discrete model valid");
    let env = profile_envelope_1d(
        &dm,
        "r",
        &[-0.5, 0.0, 0.5, 1.0, 1.5],
        &[],
        EnvelopeStrategy::Exhaustive,
        &hep_combine::quiet,
    )
    .expect("envelope scan succeeds");

    let report = HtmlAnalysisReport {
        title: "HIG-24-001 Pre-Approval Dashboard".into(),
        subtitle: Some("138 fb^-1 (13 TeV) · Run 2 Legacy".into()),
        blind: false,
        card: Some(card),
        model: Some(model),
        fit: Some(fit_res),
        pulls: Some(pull_table),
        impacts: Some(imp),
        limits: Some(lim),
        significance: Some(sig),
        scans: vec![HtmlScanSeries {
            label: "Total".into(),
            poi_name: "r".into(),
            points: vec![(0.0, 4.2), (0.5, 1.1), (1.0, 0.0), (1.5, 1.0), (2.0, 3.9)],
            interval_68: Some((0.52, 1.48)),
            interval_95: Some((0.05, 1.98)),
        }],
        envelope: Some(env),
        gof: Some(gof),
        svg_plots: vec![HtmlSvgPlot {
            title: "Signal Region Stack".into(),
            caption: Some("Post-fit S+B yield comparison".into()),
            svg: r#"<svg viewBox="0 0 200 100"><rect x="10" y="20" width="80" height="60" fill="steelblue"/></svg>"#.into(),
        }],
        notes: vec![
            "All nuisance pulls within +/- 1 sigma".into(),
            "GoF saturated p-value healthy".into(),
        ],
    };

    let html = render_analysis_report_html(&report);
    assert_valid_zero_cdn_html5(&html);
    assert!(html.contains("data-tab=\"overview\""));
    assert!(html.contains("data-tab=\"datacard\""));
    assert!(html.contains("data-tab=\"fit\""));
    assert!(html.contains("data-tab=\"pulls\""));
    assert!(html.contains("data-tab=\"scans\""));
    assert!(html.contains("data-tab=\"stats\""));
    assert!(html.contains("data-tab=\"plots\""));
    assert!(html.contains("download-json"));
    assert!(html.contains("Tornado Impact"));
    assert!(html.contains("Signal Region Stack"));

    let payload = extract_const_json(&html, "REPORT");
    assert_eq!(payload["format"], "hep_combine_html_report_v1");
    assert_eq!(payload["fit"]["converged"], true);
    assert_eq!(payload["pulls_impacts"]["has_exact_impacts"], true);
    assert_eq!(payload["pulls_impacts"]["has_pulls"], true);
    assert!(
        payload["pulls_impacts"]["rows"]
            .as_array()
            .expect("pulls/impacts rows")
            .len()
            >= 2
    );
    assert!(payload["limits"]["expected"]["exp0"]["value"].is_f64());
    assert!(payload["significance"]["significance"].is_f64());
    assert!(
        payload["scans"]["envelope"]["points"]
            .as_array()
            .expect("envelope points")
            .len()
            == 5
    );
    assert_eq!(payload["gof"]["n_toys"], 10);
    assert_eq!(payload["n_svg_plots"], 1);
}

#[test]
fn html_viewers_escape_adversarial_script_injection() {
    let evil = r#"bad</script><script>alert("xss")</script><img src=x onerror='1'>&"#;
    assert_eq!(
        escape_html(evil),
        "bad&lt;/script&gt;&lt;script&gt;alert(&quot;xss&quot;)&lt;/script&gt;&lt;img src=x onerror=&#39;1&#39;&gt;&amp;"
    );

    let json_safe = escape_json_for_script(&serde_json::json!({"x": evil}));
    assert!(!json_safe.contains("</script>"));
    assert!(!json_safe.contains("<script>"));
    let parsed: Value = serde_json::from_str(&json_safe).expect("escaped JSON still valid");
    assert_eq!(parsed["x"], evil);

    // Inject adversarial strings into datacard fields, covariance names, and report plots
    let base_text = "\
imax 1
jmax 1
kmax *
---
bin sr
observation 10
---
bin sr sr
process sig bkg
process 0 1
rate 3 7
---
lumi lnN 1.05 1.05
";
    let mut card = datacard::parse("evil.txt", base_text).expect("card parses");
    card.path = evil.to_string();
    card.bins[0] = evil.to_string();
    card.cells[0].0 = evil.to_string();
    card.cells[1].0 = evil.to_string();
    card.lognormals[0].name = evil.to_string();

    let dc_html = render_datacard_viewer_html(&card, None, evil);
    assert_valid_zero_cdn_html5(&dc_html);
    assert_eq!(
        dc_html.matches("</script>").count(),
        1,
        "datacard viewer must contain exactly one closing </script> tag"
    );
    assert!(!dc_html.contains("<script>alert"));
    let dc_json = extract_const_json(&dc_html, "DATACARD_DATA");
    assert_eq!(dc_json["title"], evil);
    assert_eq!(dc_json["channels"][0]["name"], evil);

    let cov_names = vec![evil.to_string(), "p2".to_string()];
    let cov = DMatrix::from_row_slice(2, 2, &[1.0, 0.4, 0.4, 1.0]);
    let cov_html = render_covariance_viewer_html(&cov_names, &cov, evil);
    assert_valid_zero_cdn_html5(&cov_html);
    assert_eq!(
        cov_html.matches("</script>").count(),
        1,
        "covariance viewer must contain exactly one closing </script> tag"
    );
    assert!(!cov_html.contains("<script>alert"));
    let cov_json = extract_const_json(&cov_html, "COV_DATA");
    assert_eq!(cov_json["names"][0], evil);

    let report = HtmlAnalysisReport {
        title: evil.to_string(),
        subtitle: Some(evil.to_string()),
        card: Some(card),
        notes: vec![evil.to_string()],
        svg_plots: vec![HtmlSvgPlot {
            title: evil.to_string(),
            caption: Some(evil.to_string()),
            svg: r#"<svg viewBox="0 0 10 10"><script>evil_svg_xss()</script><circle cx="5" cy="5" r="3"/></svg>"#.into(),
        }],
        ..HtmlAnalysisReport::default()
    };
    let rep_html = render_analysis_report_html(&report);
    assert_valid_zero_cdn_html5(&rep_html);
    assert_eq!(
        rep_html.matches("</script>").count(),
        1,
        "analysis report must contain exactly one closing </script> tag"
    );
    assert!(!rep_html.contains("<script>alert"));
    assert!(!rep_html.contains("evil_svg_xss"));
    let rep_json = extract_const_json(&rep_html, "REPORT");
    assert_eq!(rep_json["title"], evil);
}

// ============================================================================
// 2. Datacard Pruning (`prune_uncertainties`)
// ============================================================================

#[test]
fn prune_uncertainties_drops_small_lnn_keeps_large_and_roundtrips_model() {
    let text = "\
imax 2
jmax 1
kmax *
---
bin          sr1  sr2
observation  28   15
---
bin          sr1  sr1  sr2  sr2
process      sig  bkg  sig  bkg
process      0    1    0    1
rate         8    20   4    10
---
tiny_all     lnN  1.001 0.998/1.002 1.003 -
mixed_syst   lnN  1.002 1.08        -     1.004
large_asym   lnN  0.85/1.20 -       0.90/1.15 -
flat_tiny    lnU  -     1.002       -     -
keep_me      lnN  1.001 -           -     -
g_all group = tiny_all mixed_syst large_asym
";
    let card = datacard::parse("prune_test.txt", text).expect("card parses");
    let opts = PruneOptions::default()
        .with_min_lnn_effect(0.005)
        .with_keep_systematics(vec!["keep_me".to_string()]);

    let (pruned, report) = prune_uncertainties(&card, &opts);

    // tiny_all had 3 entries all < 0.005 -> dropped completely
    // mixed_syst had 2 small entries (< 0.005) dropped and 1 large (1.08) kept
    // flat_tiny is lnU and prune_flat_lnu=false -> kept
    // keep_me is protected -> kept
    assert_eq!(report.dropped_entries.len(), 5);
    assert_eq!(report.dropped_systematics, vec!["tiny_all".to_string()]);
    assert_eq!(report.kmax_before, 5);
    assert_eq!(report.kmax_after, 4);
    assert!(report.summary().contains("tiny_all"));
    assert!(report.summary().contains("kmax 5 -> 4"));

    assert!(!pruned.systematics.contains(&"tiny_all".to_string()));
    assert_eq!(pruned.systematics.len(), pruned.first_kinds.len());
    let mixed = pruned
        .lognormals
        .iter()
        .find(|l| l.name == "mixed_syst")
        .expect("mixed_syst retained");
    assert_eq!(mixed.effects.len(), 1);
    assert_eq!(mixed.effects[0].cell, 1);

    // Group membership cleaned of dropped systematic
    assert_eq!(
        pruned.groups,
        vec![(
            "g_all".to_string(),
            vec!["mixed_syst".to_string(), "large_asym".to_string()]
        )]
    );

    // Direct Model::new AND format_datacard -> datacard::parse -> Model::new must match identically
    let formatted = format_datacard(&pruned);
    assert!(formatted.contains("kmax 4"));
    let reparsed =
        datacard::parse("pruned_roundtrip.txt", &formatted).expect("pruned card reparses");

    let m_direct = Model::new(&pruned, None).expect("direct model builds");
    let m_reparsed = Model::new(&reparsed, None).expect("reparsed model builds");
    assert_eq!(m_direct.names, m_reparsed.names);
    assert_eq!(m_direct.cells, m_reparsed.cells);
    assert_eq!(m_direct.rate, m_reparsed.rate);

    let f_direct = fit(&m_direct, &[], None, &hep_combine::quiet).expect("direct fit");
    let f_reparsed = fit(&m_reparsed, &[], None, &hep_combine::quiet).expect("reparsed fit");
    assert!((f_direct.nll - f_reparsed.nll).abs() < 1e-10);
    for (a, b) in f_direct.values.iter().zip(&f_reparsed.values) {
        assert!((a - b).abs() < 1e-8);
    }
}

#[test]
fn prune_uncertainties_drops_zero_rate_backgrounds_and_preserves_shape_sentinel() {
    let text = "\
imax 1
jmax 2
kmax *
---
bin sr
observation 25
---
bin      sr    sr     sr
process  sig   bkg1   bkg_zero
process  0     1      2
rate     5.0   20.0   0.0
---
lumi     lnN   1.05   1.05   1.05
zero_only lnN  -      -      1.20
";
    let card = datacard::parse_with_options(
        "zero_bkg.txt",
        text,
        datacard::ParseOptions {
            prune_zero_rate_systematics: false,
            ..Default::default()
        },
    )
    .expect("card parses");
    let opts = PruneOptions::default()
        .with_min_lnn_effect(0.005)
        .with_drop_zero_rate_backgrounds(true)
        .with_min_rate(0.0);

    let (pruned, report) = prune_uncertainties(&card, &opts);
    assert_eq!(
        report.dropped_cells,
        vec![("sr".to_string(), "bkg_zero".to_string())]
    );
    assert_eq!(report.dropped_processes, vec!["bkg_zero".to_string()]);
    assert_eq!(report.jmax_before, 2);
    assert_eq!(report.jmax_after, 1);
    assert_eq!(report.dropped_systematics, vec!["zero_only".to_string()]);
    assert_eq!(pruned.cells.len(), 2);

    // Format, re-parse, and verify Model builds cleanly
    let formatted = format_datacard(&pruned);
    assert!(formatted.contains("jmax 1"));
    assert!(formatted.contains("kmax 1"));
    let reparsed = datacard::parse("zero_bkg_pruned.txt", &formatted).expect("reparses");
    let m = Model::new(&reparsed, None).expect("model builds after dropping zero-rate bkg");
    assert_eq!(m.cells.len(), 2);
    assert_eq!(m.lnn_names, vec!["lumi".to_string()]);

    // Shape card sentinel `rate = -1` must NEVER be dropped as a zero-rate background
    let shape_text = "\
imax 1
jmax 1
kmax *
---
shapes * * shapes.root $PROCESS $PROCESS_$SYSTEMATIC
---
bin sr
observation -1
---
bin      sr   sr
process  sig  bkg
process  0    1
rate     -1   -1
---
lumi     lnN  1.05 1.05
";
    let shape_card = datacard::parse("shape_sentinel.txt", shape_text).expect("shape card parses");
    let (pruned_shape, shape_rep) = prune_uncertainties(&shape_card, &opts);
    assert!(shape_rep.dropped_cells.is_empty());
    assert_eq!(pruned_shape.cells.len(), 2);
}

// ============================================================================
// 3. `AutoRebin` & `apply_rebin_map`
// ============================================================================

#[test]
fn auto_rebin_conserves_counts_sumw2_and_meets_rel_err_all_directions() {
    // 10-bin falling spectrum with a sparse/empty high-x tail
    let edges: Vec<f64> = (0..=10).map(|i| i as f64 * 10.0).collect();
    let bkg_counts = vec![120.0, 80.0, 45.0, 22.0, 9.0, 4.0, 2.0, 1.0, 0.0, 0.5];
    let bkg_sumw2 = vec![120.0, 80.0, 45.0, 22.0, 9.0, 4.0, 2.0, 1.0, 0.0, 0.5];
    let sig_counts = vec![0.5, 1.0, 2.5, 4.0, 6.0, 5.0, 3.0, 2.0, 1.0, 0.5];
    let sig_sumw2 = vec![0.05, 0.1, 0.25, 0.4, 0.6, 0.5, 0.3, 0.2, 0.1, 0.05];

    let orig_bkg_sum: f64 = bkg_counts.iter().sum();
    let orig_bkg_w2: f64 = bkg_sumw2.iter().sum();
    let orig_sig_sum: f64 = sig_counts.iter().sum();
    let orig_sig_w2: f64 = sig_sumw2.iter().sum();

    for direction in [
        MergeDirection::HighToLow,
        MergeDirection::LowToHigh,
        MergeDirection::LowestContentFirst,
    ] {
        let opts = AutoRebinOptions::default()
            .with_min_yield(5.0)
            .with_max_rel_err(0.25)
            .with_min_bins(1)
            .with_direction(direction);
        let reb = auto_rebin_histogram(&edges, &bkg_counts, &bkg_sumw2, &opts)
            .expect("auto_rebin succeeds");

        assert!(reb.all_pass(&opts), "all bins must pass for {direction:?}");
        assert!(reb.n_bins() < bkg_counts.len());
        assert_eq!(reb.edges.len(), reb.n_bins() + 1);
        assert_eq!(reb.merge_map.len(), bkg_counts.len());
        assert!((reb.edges[0] - edges[0]).abs() < 1e-12);
        assert!((reb.edges[reb.n_bins()] - edges[bkg_counts.len()]).abs() < 1e-12);

        // Exact conservation of total yield & sumw2
        assert!(
            (reb.total_count() - orig_bkg_sum).abs() < 1e-12,
            "total bkg count conserved for {direction:?}"
        );
        assert!(
            (reb.total_sumw2() - orig_bkg_w2).abs() < 1e-12,
            "total bkg sumw2 conserved for {direction:?}"
        );

        // Every merged bin meets both min_yield and max_rel_err
        for (&c, &s2) in reb.counts.iter().zip(&reb.sumw2) {
            assert!(c >= opts.min_yield);
            assert!(s2.sqrt() / c <= opts.max_rel_err + 1e-12);
        }

        // Re-applying merge_map to background reproduces auto_rebin identically
        let bkg_reapplied = apply_rebin_map(&edges, &bkg_counts, &bkg_sumw2, &reb.merge_map)
            .expect("reapply bkg succeeds");
        assert_eq!(bkg_reapplied, reb);

        // Applying exact same merge_map to signal conserves signal total count & sumw2 identically
        let sig_reb = apply_rebin_map(&edges, &sig_counts, &sig_sumw2, &reb.merge_map)
            .expect("apply_rebin_map to signal succeeds");
        assert_eq!(sig_reb.edges, reb.edges);
        assert_eq!(sig_reb.n_bins(), reb.n_bins());
        assert!((sig_reb.total_count() - orig_sig_sum).abs() < 1e-12);
        assert!((sig_reb.total_sumw2() - orig_sig_w2).abs() < 1e-12);
    }
}

#[test]
fn auto_rebin_respects_min_bins_and_rejects_invalid_inputs() {
    let edges = vec![0.0, 1.0, 2.0, 3.0, 4.0];
    let counts = vec![1.0, 1.0, 1.0, 1.0];
    let sumw2 = vec![1.0, 1.0, 1.0, 1.0];
    let opts = AutoRebinOptions::default()
        .with_min_yield(100.0)
        .with_max_rel_err(0.05)
        .with_min_bins(2)
        .with_direction(MergeDirection::HighToLow);
    let reb = auto_rebin_histogram(&edges, &counts, &sumw2, &opts).expect("rebin with min_bins");
    assert_eq!(reb.n_bins(), 2);
    assert!((reb.total_count() - 4.0).abs() < 1e-12);

    // Invalid inputs must return Err, never panic
    assert!(auto_rebin_histogram(&[], &[], &[], &opts).is_err());
    assert!(auto_rebin_histogram(&[0.0, 2.0, 1.0], &[1.0, 1.0], &[1.0, 1.0], &opts).is_err());
    assert!(auto_rebin_histogram(&[0.0, 1.0], &[1.0], &[-0.5], &opts).is_err());
    assert!(apply_rebin_map(&edges, &counts, &sumw2, &[0, 0, 2, 2]).is_err()); // gap in merge_map
    assert!(apply_rebin_map(&edges, &counts, &sumw2, &[1, 1, 2, 2]).is_err()); // doesn't start at 0
}

// ============================================================================
// 4. Tidy DataFrame Export (`card_to_csv` & `card_to_records_json`)
// ============================================================================

#[test]
fn card_to_csv_and_records_json_tidy_schema() {
    let card = datacard::parse("tidy.txt", RICH_CARD).expect("rich card parses");

    let recs = card_to_records(&card);
    assert_eq!(recs.len(), card.cells.len());
    assert_eq!(recs[0].channel, "sr1");
    assert_eq!(recs[0].process, "sig");
    assert!(recs[0].is_signal);
    assert!((recs[0].rate - 10.0).abs() < 1e-12);
    assert!((recs[0].observation - 42.0).abs() < 1e-12);
    assert!(recs[0].auto_mc_stats);
    assert!(!recs[3].auto_mc_stats); // sr2 has no autoMCStats
    assert_eq!(recs[1].rate_params, vec!["sf_bkg1".to_string()]);
    assert!(recs[0].systematics.contains_key("lumi"));
    assert!(recs[0].systematics.contains_key("jes"));
    assert!(recs[2].systematics.contains_key("cr_stat"));

    let csv = card_to_csv(&card);
    let lines: Vec<&str> = csv.lines().collect();
    assert_eq!(lines.len(), card.cells.len() + 1);
    assert!(lines[0].starts_with("channel,process,process_id,is_signal,rate,observation,"));
    assert!(lines[0].contains("lumi"));
    assert!(lines[0].contains("jes"));
    assert!(lines[0].ends_with(",rate_params,auto_mc_stats"));
    assert!(lines[1].starts_with("sr1,sig,0,true,10,42,"));
    assert!(lines[2].contains("sf_bkg1"));

    let json_str = card_to_records_json(&card);
    let arr: Value = serde_json::from_str(&json_str).expect("valid JSON records");
    let items = arr.as_array().expect("top-level JSON array");
    assert_eq!(items.len(), card.cells.len());
    assert_eq!(items[0]["channel"], "sr1");
    assert_eq!(items[0]["process"], "sig");
    assert_eq!(items[0]["is_signal"], true);
    assert_eq!(items[0]["rate"], 10.0);
    assert_eq!(items[0]["observation"], 42.0);
    assert_eq!(items[0]["systematics"]["lumi"]["kind"], "lnN");
    assert_eq!(items[0]["systematics"]["jes"]["display"], "0.92/1.1");
    assert_eq!(items[2]["systematics"]["cr_stat"]["kind"], "gmN");
    assert_eq!(items[2]["systematics"]["cr_stat"]["gm_n"], 10.0);
    assert_eq!(items[1]["rate_params"], serde_json::json!(["sf_bkg1"]));
}
