//! Wave 1 (`v0.4.0`, `debug-plots`) integration and mathematical verification tests:
//! - `FastScan` 1D NLL / analytic gradient / finite-difference second-derivative profiler and anomaly detectors
//!   (kinks, flat directions, negative curvature, domain cliffs, asymmetry, regex filtering, table & JSON export).
//! - Complete pull diagnostics (`RelDiffAsymErrs`, `DiffPullAsym` CDF-5776, `UnconstPullAsym`, fixed `CompatAsym`,
//!   exact linear correlation impact $\rho_{\theta,\mu}\hat\sigma_\mu$, sorting, and text/Markdown/LaTeX/JSON tables).
//! - `GofSummary` (`gof.json`) aggregation, Combine `CollectGoodnessOfFit` interoperability, and round-trip I/O.
//! - Native zero-ROOT vector plots (`plot_scan` with breakdown overlays and unbounded $2\Delta\mathrm{NLL}<1$ edge
//!   handling; `plot_gof` with proper binning, shaded tail, observed arrow, and SVG/PNG/PDF generation).

use std::path::PathBuf;

use hep_combine::datacard;
use hep_combine::diagnostics::fit_diagnostics;
use hep_combine::fast_scan::{fast_scan, AnomalyKind, FastScanConfig};
use hep_combine::fit::fit;
use hep_combine::impacts::impacts;
use hep_combine::model::{Morph, Template, TemplateMode};
use hep_combine::pulls::{
    compat_asym, diff_pull_asym, linear_impact, rel_diff_asym_errs, unconst_pull_asym, PullDef,
    PullSort, PullTable, PullValue,
};
use hep_combine::zscore::GofSummary;
use hep_combine::{quiet, Model};

const SMOOTH_CARD: &str = "\
imax 2
jmax 1
kmax *
---
bin          A     B
observation  14    32
---
bin          A     A     B     B
process      sig   bkg   sig   bkg
process      0     1     0     1
rate         3.0   10.0  1.5   25.0
---
lumi         lnN   1.025 1.025 1.025 1.025
jes_asym     lnN   0.90/1.20 0.95/1.05 1.10 -
bkg_norm     rateParam B bkg 1.0 [0,5]
bkg_norm     param 1.0 0.2
";

fn temp_dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "hep_combine_wave1_debug_plots_{tag}_{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("create temp test dir");
    dir
}

// ============================================================================
// 1. FastScan tests (`src/fast_scan.rs`)
// ============================================================================

#[test]
fn fast_scan_smooth_card_derivatives_match_finite_differences_and_no_false_kinks() {
    let card = datacard::parse("smooth.txt", SMOOTH_CARD).unwrap();
    let model = Model::new(&card, None).unwrap();
    let best = fit(&model, &[], None, &quiet).unwrap();
    assert!(best.converged);

    let cfg = FastScanConfig {
        points: 31,
        ..FastScanConfig::default()
    };
    let scan = fast_scan(&model, &best.point, &cfg).unwrap();
    assert_eq!(scan.slices.len(), model.names.len());

    // Check analytic gradient and second derivative against numerical finite differences of NLL on every slice.
    for slice in &scan.slices {
        assert_eq!(slice.points.len(), 31);
        assert_eq!(slice.non_finite_count, 0);
        // Smooth C2 AsymPow / Gaussian constraints must NOT false-positive as kinks, flat, or non-convex.
        assert!(
            !slice.has_anomaly(AnomalyKind::Kink),
            "unexpected kink on smooth param {}: {:?}",
            slice.name,
            slice.anomalies
        );
        assert!(
            !slice.has_anomaly(AnomalyKind::FlatDirection),
            "unexpected flat direction on {}",
            slice.name
        );
        assert!(
            !slice.has_anomaly(AnomalyKind::NegativeCurvature),
            "unexpected negative curvature on {}",
            slice.name
        );
        assert!(!slice.has_anomaly(AnomalyKind::DomainCliff));

        // Verify interior points' analytic gradient & d2nll numerically.
        for pt in &slice.points[2..slice.points.len() - 2] {
            let h = 1e-5;
            let mut p_up = best.point.clone();
            let mut p_dn = best.point.clone();
            p_up[slice.index] = pt.theta + h;
            p_dn[slice.index] = pt.theta - h;
            let (nll_up, g_up) = model.nll_and_grad(&p_up);
            let (nll_dn, g_dn) = model.nll_and_grad(&p_dn);
            let num_g = (nll_up - nll_dn) / (2.0 * h);
            let num_d2 = (g_up[slice.index] - g_dn[slice.index]) / (2.0 * h);
            assert!(
                (pt.grad - num_g).abs() < 1e-4 * num_g.abs().max(1.0),
                "{} at {}: grad {} vs fd {}",
                slice.name,
                pt.theta,
                pt.grad,
                num_g
            );
            assert!(
                (pt.d2nll - num_d2).abs() < 1e-3 * num_d2.abs().max(1.0),
                "{} at {}: d2nll {} vs fd {}",
                slice.name,
                pt.theta,
                pt.d2nll,
                num_d2
            );
        }
    }

    // Table and JSON exports are well-formed.
    let table = scan.table();
    assert!(table.contains("lumi") && table.contains("jes_asym") && table.contains("bkg_norm"));
    let js = scan.to_json();
    assert_eq!(js["n_params"].as_u64(), Some(model.names.len() as u64));
    assert_eq!(js["slices"].as_array().unwrap().len(), model.names.len());

    // Regex match / exclude filtering.
    let filtered_cfg = FastScanConfig {
        points: 15,
        match_patterns: vec!["^(lumi|jes_)".into()],
        exclude_patterns: vec!["lumi".into()],
        ..FastScanConfig::default()
    };
    let filtered = fast_scan(&model, &best.point, &filtered_cfg).unwrap();
    assert_eq!(filtered.slices.len(), 1);
    assert_eq!(filtered.slices[0].name, "jes_asym");
}

#[test]
fn fast_scan_detects_c0_template_floor_kink_and_c1_asymmetric_param_kink() {
    // 1. C0 gradient kink from Template CropUnderflows(1e-9):
    // Bin 1 has nominal yield 2.0 and linear downward morph of slope 4.0/sigma -> crosses 1e-9 near theta = -0.5,
    // where Template::shape sets dh[1] = 0 discontinuously.
    let card_str = "\
imax 2
jmax 0
kmax *
---
bin          ch__b1  ch__b2
observation  10      5
---
bin          ch__b1  ch__b2
process      bkg     bkg
process      1       1
rate         10.0    2.0
---
morph_kink   lnN     1.0001  1.0001
";
    let bkg_only = datacard::ParseOptions {
        allow_no_signal: true,
        ..Default::default()
    };
    let card = datacard::parse_with_options("kink_c0.txt", card_str, bkg_only).unwrap();
    let mut model = Model::new(&card, None).unwrap();
    // Attach an Events-mode template with a morph that drives bin 2 below 1e-9 for theta < -0.5.
    let k_morph = model.index("morph_kink").unwrap();
    model.structure_mut().templates.push(Template {
        cells: vec![0, 1],
        h0: vec![10.0, 2.0],
        morphs: vec![Morph {
            name: "morph_kink".into(),
            param: k_morph,
            scale: 1.0,
            region: 1.0,
            // h(x) = h0 + 0.5 * x * (diff + S(x)*sum) => with sum=0, h1(x) = 2.0 + 4.0 * x -> hits 1e-9 at x = -0.5!
            diff: vec![0.0, 8.0],
            sum: vec![0.0, 0.0],
        }],
        mode: TemplateMode::Events,
        log: false,
        integral: 12.0,
        err: vec![0.0, 0.0],
    });
    // Adjust rates to match template integral so nu = integral * (h / integral) = h.
    model.structure_mut().rate = vec![12.0, 12.0];

    let cfg = FastScanConfig {
        points: 41,
        default_range: Some((-2.0, 2.0)),
        ..FastScanConfig::default()
    };
    let scan = fast_scan(&model, &model.initial, &cfg).unwrap();
    let slice = scan.slice("morph_kink").unwrap();
    assert!(
        slice.has_anomaly(AnomalyKind::Kink),
        "expected C0 kink near theta = -0.5, got anomalies: {:?}",
        slice.anomalies
    );
    let kink = slice
        .anomalies
        .iter()
        .find(|a| a.kind == AnomalyKind::Kink)
        .unwrap();
    let theta_kink = kink.theta.expect("localized kink theta");
    assert!(
        (theta_kink - (-0.5)).abs() < 0.05,
        "expected kink near -0.5, got {theta_kink}"
    );

    // 2. C1 curvature discontinuity from strongly asymmetric `param 1.0 -0.2/+1.0`:
    // d2NLL/dtheta2 jumps from 1/0.04 = 25 (left of 1.0) to 1/1.0 = 1 (right of 1.0).
    let asym_param_card = "\
imax 1
jmax 0
kmax *
---
bin          A
observation  20
---
bin          A
process      bkg
process      1
rate         20.0
---
scale_bkg    rateParam A bkg 1.0 [0.1,4.0]
scale_bkg    param 1.0 -0.2/+1.0
";
    let card2 = datacard::parse_with_options("kink_c1.txt", asym_param_card, bkg_only).unwrap();
    let model2 = Model::new(&card2, None).unwrap();
    let scan2 = fast_scan(
        &model2,
        &model2.initial,
        &FastScanConfig {
            points: 41,
            ranges: vec![("scale_bkg".into(), 0.2, 2.2)],
            ..FastScanConfig::default()
        },
    )
    .unwrap();
    let s2 = scan2.slice("scale_bkg").unwrap();
    assert!(
        s2.has_anomaly(AnomalyKind::Kink),
        "expected C1 curvature jump at theta = 1.0, got anomalies: {:?}",
        s2.anomalies
    );
    let kink2 = s2
        .anomalies
        .iter()
        .find(|a| a.kind == AnomalyKind::Kink)
        .unwrap();
    assert!(
        (kink2.theta.unwrap() - 1.0).abs() < 0.05,
        "expected C1 kink near 1.0, got {:?}",
        kink2.theta
    );
}

#[test]
fn fast_scan_detects_flat_direction_negative_curvature_domain_cliff_and_asymmetry() {
    // 1. Flat direction: signal has rate 0 so NLL is completely flat in `r`.
    let flat_card = "\
imax 1
jmax 1
kmax *
---
bin          A
observation  10
---
bin          A     A
process      sig   bkg
process      0     1
rate         0.0   10.0
---
lumi         lnN   - 1.05
";
    let model_flat = Model::new(&datacard::parse("flat.txt", flat_card).unwrap(), None).unwrap();
    let scan_flat =
        fast_scan(&model_flat, &model_flat.initial, &FastScanConfig::default()).unwrap();
    let r_slice = scan_flat.slice("r").unwrap();
    assert!(
        r_slice.has_anomaly(AnomalyKind::FlatDirection),
        "expected flat direction for zero-rate signal r, got: {:?}",
        r_slice.anomalies
    );
    assert!(r_slice.d2nll_at_ref.abs() < 1e-10);

    // 2. Negative curvature (non-convexity): same-sided lnN (2.0/2.0) where yield rises for BOTH +theta and -theta
    // in a bin with observation >> rate, making NLL curve downward (concave) around theta = 0!
    let nonconvex_card = "\
imax 1
jmax 0
kmax *
---
bin          A
observation  50
---
bin          A
process      bkg
process      1
rate         10.0
---
same_sided   lnN   2.0/2.0
";
    let bkg_only = datacard::ParseOptions {
        allow_no_signal: true,
        ..Default::default()
    };
    let model_nc = Model::new(
        &datacard::parse_with_options("nc.txt", nonconvex_card, bkg_only).unwrap(),
        None,
    )
    .unwrap();
    let scan_nc = fast_scan(&model_nc, &model_nc.initial, &FastScanConfig::default()).unwrap();
    let nc_slice = scan_nc.slice("same_sided").unwrap();
    assert!(
        nc_slice.has_anomaly(AnomalyKind::NegativeCurvature),
        "expected negative curvature for same-sided lnN, min_d2nll={}, anomalies={:?}",
        nc_slice.min_d2nll,
        nc_slice.anomalies
    );
    assert!(nc_slice.min_d2nll < -1.0);

    // 3. Domain cliff: explicit scan range pushes rateParam below 0 on a bin with n_obs > 0 -> NLL = +inf.
    let cliff_card = "\
imax 1
jmax 0
kmax *
---
bin          A
observation  15
---
bin          A
process      bkg
process      1
rate         15.0
---
scale        rateParam A bkg 1.0 [0,5]
";
    let model_cliff = Model::new(
        &datacard::parse_with_options("cliff.txt", cliff_card, bkg_only).unwrap(),
        None,
    )
    .unwrap();
    let scan_cliff = fast_scan(
        &model_cliff,
        &model_cliff.initial,
        &FastScanConfig {
            points: 25,
            ranges: vec![("scale".into(), -1.0, 2.0)],
            ..FastScanConfig::default()
        },
    )
    .unwrap();
    let cliff_slice = scan_cliff.slice("scale").unwrap();
    assert!(cliff_slice.has_anomaly(AnomalyKind::DomainCliff));
    assert!(cliff_slice.non_finite_count > 0);
    // JSON export must stay valid (non-finite encoded as null).
    let js_str = serde_json::to_string(&scan_cliff.to_json()).unwrap();
    assert!(js_str.contains("domain_cliff"));

    // 4. Strong asymmetry: lnN 0.99/2.5 on a high-yield bin.
    let asym_card = "\
imax 1
jmax 0
kmax *
---
bin          A
observation  100
---
bin          A
process      bkg
process      1
rate         100.0
---
skew_syst    lnN   0.99/2.50
";
    let model_asym = Model::new(
        &datacard::parse_with_options("asym.txt", asym_card, bkg_only).unwrap(),
        None,
    )
    .unwrap();
    let scan_asym =
        fast_scan(&model_asym, &model_asym.initial, &FastScanConfig::default()).unwrap();
    let asym_slice = scan_asym.slice("skew_syst").unwrap();
    assert!(
        asym_slice.has_anomaly(AnomalyKind::Asymmetry),
        "expected asymmetry > 0.25, got asym={} anomalies={:?}",
        asym_slice.asymmetry,
        asym_slice.anomalies
    );
}

// ============================================================================
// 2. Complete pull diagnostics tests (`src/pulls.rs`)
// ============================================================================

#[test]
fn pulls_all_four_definitions_and_fixed_compat_asym() {
    // Construct an exact Gaussian combination with NON-UNIT prior width (sx0 = 0.5, x0 = 2.0) to directly expose
    // Combine's `1.0 / sx0 * sx0 == 1.0` precedence bug as well as the other 3 bugs in `calculate_pulls.py:24-28`.
    let x0 = 2.0_f64;
    let sx0 = 0.5_f64;
    let x_data_true = 3.2_f64;
    let sx_data_true = 0.75_f64;

    // Exact inverse-variance posterior (prior + independent data):
    let w0 = 1.0 / (sx0 * sx0);
    let wd = 1.0 / (sx_data_true * sx_data_true);
    let sx = (1.0 / (w0 + wd)).sqrt();
    let x = (w0 * x0 + wd * x_data_true) / (w0 + wd);

    // 1. RelDiffAsymErrs
    let (p_rel, c_lo, c_hi) = rel_diff_asym_errs(x, sx, sx, x0, sx0, sx0);
    assert!((p_rel.value().unwrap() - (x - x0) / sx0).abs() < 1e-12);
    assert!((c_lo.unwrap() - sx / sx0).abs() < 1e-12);
    assert!((c_hi.unwrap() - sx / sx0).abs() < 1e-12);

    // 2. DiffPullAsym (CDF-5776)
    let p_diff = diff_pull_asym(x, sx, sx, x0, sx0, sx0);
    let expected_pull = (x_data_true - x0) / (sx_data_true * sx_data_true + sx0 * sx0).sqrt();
    assert!(
        (p_diff.value().unwrap() - expected_pull).abs() < 1e-12,
        "diffPullAsym {} vs exact {}",
        p_diff.value().unwrap(),
        expected_pull
    );

    // 3. UnconstPullAsym (also test negative RooFit lower-error sign convention: must NOT drop it!)
    let p_unconst = unconst_pull_asym(x, -sx, 2.0 * sx, x0);
    assert!(
        (p_unconst.value().unwrap() - (x - x0) / sx).abs() < 1e-12,
        "unconstPullAsym must use |sx_lo| when x >= x0"
    );
    let p_unconst_neg = unconst_pull_asym(x0 - 0.6, -sx, 0.3, x0);
    assert!(
        (p_unconst_neg.value().unwrap() - (-0.6 / 0.3)).abs() < 1e-12,
        "unconstPullAsym must use sx_hi when x < x0"
    );

    // 4. Fixed CompatAsym: recovers exact (x_data_true, sx_data_true) and matches CDF-5776 pull identically!
    let compat = compat_asym(x, sx, sx, x0, sx0, sx0);
    assert!(
        (compat.data_only_value.unwrap() - x_data_true).abs() < 1e-12,
        "deconvolved x_D {} vs true {}",
        compat.data_only_value.unwrap(),
        x_data_true
    );
    assert!(
        (compat.data_only_err.unwrap() - sx_data_true).abs() < 1e-12,
        "deconvolved sigma_D {} vs true {}",
        compat.data_only_err.unwrap(),
        sx_data_true
    );
    assert!(
        (compat.pull.value().unwrap() - expected_pull).abs() < 1e-12,
        "fixed compatAsym {} vs exact {}",
        compat.pull.value().unwrap(),
        expected_pull
    );
    assert!(
        (compat.pull.value().unwrap() - p_diff.value().unwrap()).abs() < 1e-12,
        "fixed compatAsym must equal CDF-5776 diffPullAsym in the Gaussian limit"
    );

    // Confirm Combine's buggy `calculate_pulls.py:24-28` formula would have produced garbage on these exact inputs!
    let buggy_sxo = 1.0 / ((1.0 / (sx * sx)) - (1.0 / sx0 * sx0)); // Bug 1: 1/sx0*sx0 == 1.0!
    let buggy_xo = (x - (1.0 / (sx0 * sx0)) * x0) * buggy_sxo; // Bug 2: missing 1/sx^2 on x!
    let buggy_pull = (x - buggy_xo) / (sx * sx + buggy_sxo * buggy_sxo).sqrt(); // Bugs 3 & 4!
    assert!(
        (buggy_pull - expected_pull).abs() > 1.0,
        "sanity check: Combine buggy compatAsym ({buggy_pull}) differs drastically from true ({expected_pull})"
    );

    // 5. Edge case: when post-fit error >= pre-fit error (not constrained beyond prior),
    // DiffPullAsym and CompatAsym report NotConstrained cleanly while UnconstPullAsym stays Defined.
    let nc_diff = diff_pull_asym(0.4, 1.05, 1.05, 0.0, 1.0, 1.0);
    assert!(
        matches!(nc_diff, PullValue::NotConstrained { sigma_ratio } if (sigma_ratio - 1.05).abs() < 1e-12)
    );
    let nc_compat = compat_asym(0.4, 1.05, 1.05, 0.0, 1.0, 1.0);
    assert!(matches!(nc_compat.pull, PullValue::NotConstrained { .. }));
    assert!(nc_compat.data_only_value.is_none());
    let nc_unconst = unconst_pull_asym(0.4, 1.05, 1.05, 0.0);
    assert!((nc_unconst.value().unwrap() - 0.4 / 1.05).abs() < 1e-12);
}

#[test]
fn pulls_linear_impact_fixes_diffnuisances_bug_and_formats_tables() {
    // High-statistics card where a background nuisance (`bkg_syst`) is strongly constrained (sigma_hat << 1)
    // and strongly correlated with `r`. This directly distinguishes exact linear impact `rho * sigma_r`
    // from Combine `diffNuisances.py:409`'s buggy `sigma_theta * rho * sigma_r`!
    let card_str = "\
imax 2
jmax 1
kmax *
---
bin          SR     CR
observation  1200   10000
---
bin          SR     SR     CR     CR
process      sig    bkg    sig    bkg
process      0      1      0      1
rate         200.0  1000.0 0.0    10000.0
---
bkg_syst     lnN    -      1.20   -      1.20
sig_syst     lnN    1.10   -      -      -
";
    let card = datacard::parse("impact_check.txt", card_str).unwrap();
    let model = Model::new(&card, None).unwrap();
    let diag = fit_diagnostics(&model, 0, 0, false, &quiet).unwrap();
    let imp = impacts(&model, 0.0, &[], None, &quiet).unwrap();

    let mut table = PullTable::from_diagnostics(&model, &diag, PullDef::DiffPullAsym);
    assert_eq!(table.poi, "r");
    let bkg_row = table.rows.iter().find(|r| r.name == "bkg_syst").unwrap();
    let fs = bkg_row.fit_s.expect("fit_s pulls present");
    // bkg_syst is strongly constrained by the 10,000-event CR: sigma_hat << 1!
    assert!(
        fs.constraint.unwrap() < 0.15,
        "expected strong constraint on bkg_syst, got {:?}",
        fs.constraint
    );
    let rho = fs.rho_poi.unwrap();
    let sigma_r = table.poi_error.unwrap();
    let approx = fs.approx_impact.unwrap();
    assert!((approx - linear_impact(rho, sigma_r)).abs() < 1e-12);

    // Compare against exact profile-likelihood impact on this nearly-Gaussian high-stats card:
    let exact_imp = imp
        .params
        .iter()
        .find(|p| p.name == "bkg_syst")
        .unwrap()
        .impact;
    let buggy_diffnuisances = fs.err_lo * rho.abs() * sigma_r;
    assert!(
        (approx.abs() - exact_imp).abs() / exact_imp < 0.05,
        "exact linear impact ({}) should match profile impact ({exact_imp}) within 5%",
        approx.abs()
    );
    assert!(
        (buggy_diffnuisances - exact_imp).abs() / exact_imp > 0.80,
        "buggy diffNuisances formula ({buggy_diffnuisances}) underestimates true impact ({exact_imp}) by ~sigma_theta!"
    );

    // Verify sorting across all 4 sort keys.
    table.sort_by(PullSort::Name);
    assert_eq!(table.rows[0].name, "bkg_syst");
    assert_eq!(table.rows[1].name, "sig_syst");

    table.sort_by(PullSort::Constraint);
    assert_eq!(table.rows[0].name, "bkg_syst"); // tighter constraint first

    let by_impact = table.sorted(PullSort::Impact);
    assert!(
        by_impact.rows[0]
            .primary()
            .unwrap()
            .approx_impact
            .unwrap()
            .abs()
            >= by_impact.rows[1]
                .primary()
                .unwrap()
                .approx_impact
                .unwrap()
                .abs()
    );

    let by_pull = table.sorted(PullSort::AbsPull);
    assert_eq!(by_pull.rows.len(), 2);

    // Verify Text, Markdown, LaTeX, and JSON formatters.
    let txt = table.format_text(None);
    assert!(txt.contains("diffPullAsym") && txt.contains("bkg_syst") && txt.contains("d"));
    let md = table.format_markdown(None);
    assert!(md.contains("| Parameter |") && md.contains("`bkg_syst`"));
    let tex = table.format_latex(None);
    assert!(
        tex.contains(r"\begin{tabular}")
            && tex.contains(r"bkg\_syst")
            && tex.contains(r"\end{tabular}")
    );
    let js = table.to_json();
    assert_eq!(js["pull_def"].as_str(), Some("diffPullAsym"));
    assert_eq!(js["rows"].as_array().unwrap().len(), 2);

    // Also verify PullTable::from_fit and PullTable::from_impacts.
    let single = PullTable::from_fit(
        &model,
        &diag.fit_s.as_ref().unwrap().result,
        PullDef::CompatAsym,
        None,
    );
    assert_eq!(single.rows.len(), 2);
    let from_imp = PullTable::from_impacts(&imp, PullDef::RelDiffAsymErrs);
    assert_eq!(from_imp.rows.len(), 2);
    assert!(PullDef::parse("compatAsym").unwrap() == PullDef::CompatAsym);
    assert!(PullSort::parse("abs_pull").unwrap() == PullSort::AbsPull);
}

// ============================================================================
// 3. GoF JSON aggregator tests (`src/zscore.rs`)
// ============================================================================

#[test]
fn gof_summary_json_round_trip_and_combine_compat() {
    let dir = temp_dir("gof_json");
    let path = dir.join("gof.json");

    // Include failed toys (< -0.5 and NaN) that must be filtered out like CollectGoodnessOfFit.
    let raw_toys = vec![
        5.0,
        8.0,
        10.0,
        12.0,
        14.0,
        16.0,
        18.0,
        20.0,
        22.0,
        25.0,
        -1.0,
        -999.0,
        f64::NAN,
    ];
    let summary = GofSummary::new(125.0, "saturated", 15.0, &raw_toys);
    assert_eq!(summary.toys.len(), 10);
    assert_eq!(summary.n_dropped, 3);
    assert_eq!(summary.mass_key(), "125.0");
    // 5 of 10 valid toys >= 15.0 -> p = 0.5, err = sqrt(0.25 / 10)
    assert!((summary.p_value.unwrap() - 0.5).abs() < 1e-12);
    assert!((summary.p_value_err.unwrap() - (0.25_f64 / 10.0).sqrt()).abs() < 1e-12);
    let q = summary.quantiles.unwrap();
    assert!((q.q50 - 15.0).abs() < 1e-12);
    assert!(q.q025 <= q.q16 && q.q16 <= q.q50 && q.q50 <= q.q84 && q.q84 <= q.q975);

    // Round-trip write_json / read_json (matching both "125.0", "125", and None).
    summary.write_json(&path).unwrap();
    let back_none = GofSummary::read_json(&path, None).unwrap();
    let back_exact = GofSummary::read_json(&path, Some("125.0")).unwrap();
    let back_int = GofSummary::read_json(&path, Some("125")).unwrap();
    assert_eq!(back_none, summary);
    assert_eq!(back_exact, summary);
    assert_eq!(back_int, summary);

    // Parse a vanilla Combine `combineTool.py -M CollectGoodnessOfFit` gof.json (minimal schema).
    let combine_json: serde_json::Value = serde_json::from_str(
        r#"{
            "160.0": {
                "obs": [14.0],
                "p": 0.4,
                "toy": [8.0, 10.0, 12.0, 15.0, 20.0]
            }
        }"#,
    )
    .unwrap();
    let parsed = GofSummary::from_json(&combine_json, Some("160.0")).unwrap();
    assert_eq!(parsed.mass, 160.0);
    assert_eq!(parsed.algo, "saturated");
    assert_eq!(parsed.obs, 14.0);
    assert_eq!(parsed.toys.len(), 5);
    assert!((parsed.p_value.unwrap() - 0.4).abs() < 1e-12);
    assert!((parsed.p_value_err.unwrap() - (0.4 * 0.6 / 5.0_f64).sqrt()).abs() < 1e-12);
    assert!(parsed.quantiles.is_some());

    // Multi-mass collect_from_rows + write_all_json / read_all_json + zero-toy safety.
    let rows = vec![
        (120.0, 0, 10.5),
        (120.0, 1, 9.0),
        (120.0, 2, 11.0),
        (120.0, 3, -1.0), // dropped
        (130.0, 0, 7.0),  // zero toys -> no ZeroDivisionError!
    ];
    let collected = GofSummary::collect_from_rows(&rows, "saturated").unwrap();
    assert_eq!(collected.len(), 2);
    assert_eq!(collected[0].mass, 120.0);
    assert!((collected[0].p_value.unwrap() - 0.5).abs() < 1e-12);
    assert_eq!(collected[1].mass, 130.0);
    assert!(collected[1].p_value.is_none());

    let multi_path = dir.join("gof_multi.json");
    GofSummary::write_all_json(&collected, &multi_path).unwrap();
    let multi_back = GofSummary::read_all_json(&multi_path).unwrap();
    assert_eq!(multi_back, collected);

    // Merge additional toys.
    let mut merged = collected[0].clone();
    merged.merge(&[12.0, 13.0]);
    assert_eq!(merged.toys.len(), 4);
    assert!((merged.p_value.unwrap() - 0.75).abs() < 1e-12);

    let _ = std::fs::remove_dir_all(&dir);
}

// ============================================================================
// 4. Native zero-ROOT vector plot tests (`#[cfg(feature = "plots")]`)
// ============================================================================

#[cfg(feature = "plots")]
mod plot_tests {
    use super::*;
    use hep_combine::fit::Rng;
    use hep_combine::plots::{
        analyze_scan, plot_gof, plot_scan, Crossing, GofPlotOptions, LineStyle, ScanCurve,
        ScanPlotOptions,
    };

    fn assert_valid_svg(path: &PathBuf) {
        let bytes = std::fs::read(path).expect("read svg");
        assert!(bytes.len() > 500, "svg unexpectedly small: {}", bytes.len());
        let text = String::from_utf8(bytes).expect("utf-8 svg");
        assert!(text.starts_with("<svg"), "missing <svg header");
        assert!(text.contains("</svg>"), "missing </svg> footer");
    }

    fn assert_valid_png(path: &PathBuf) {
        let bytes = std::fs::read(path).expect("read png");
        assert!(
            bytes.len() > 1000,
            "png unexpectedly small: {}",
            bytes.len()
        );
        assert_eq!(&bytes[..8], b"\x89PNG\r\n\x1a\n", "invalid PNG signature");
    }

    fn assert_valid_pdf(path: &PathBuf) {
        let bytes = std::fs::read(path).expect("read pdf");
        assert!(
            bytes.len() > 1000,
            "pdf unexpectedly small: {}",
            bytes.len()
        );
        assert_eq!(&bytes[..5], b"%PDF-", "invalid PDF header");
    }

    #[test]
    fn plot_scan_breakdown_crossings_and_svg_png_pdf_outputs() {
        let dir = temp_dir("plot_scan_breakdown");

        // Exact parabolic curves:
        // Total:     2*dNLL(r) = ((r - 1.2) / 0.5)^2 -> 1sigma = 1.2 +/- 0.5
        // Stat-only: 2*dNLL(r) = ((r - 1.2) / 0.3)^2 -> 1sigma = 1.2 +/- 0.3
        // Quadrature syst = sqrt(0.5^2 - 0.3^2) = 0.4!
        let xs: Vec<f64> = (0..=24).map(|i| -0.2 + 0.12 * i as f64).collect();
        let total = ScanCurve::from_points(
            "Total",
            &xs.iter()
                .map(|&r| (r, ((r - 1.2) / 0.5).powi(2)))
                .collect::<Vec<_>>(),
        );
        let stat = ScanCurve::from_points(
            "Stat. only",
            &xs.iter()
                .map(|&r| (r, ((r - 1.2) / 0.3).powi(2)))
                .collect::<Vec<_>>(),
        )
        .with_color("#1f77b4")
        .with_style(LineStyle::Dashed);

        let opts = ScanPlotOptions {
            poi: "r".into(),
            breakdown_labels: vec!["syst".into(), "stat".into()],
            lumi: Some(r"138 fb$^{-1}$ (13 TeV)".into()),
            show_points: true,
            ..ScanPlotOptions::default()
        };

        let svg = dir.join("scan.svg");
        let png = dir.join("scan.png");
        let pdf = dir.join("scan.pdf");
        let res = plot_scan(&[total.clone(), stat.clone()], &svg, &opts).unwrap();
        plot_scan(&[total.clone(), stat.clone()], &png, &opts).unwrap();
        plot_scan(&[total, stat], &pdf, &opts).unwrap();

        assert_valid_svg(&svg);
        assert_valid_png(&png);
        assert_valid_pdf(&pdf);

        // Verify exact not-a-knot spline minimum and 1sigma/2sigma crossings.
        let tot = &res.summaries[0];
        assert!((tot.best_x - 1.2).abs() < 1e-9);
        assert!((tot.ci_1sigma.err_lo(tot.best_x).unwrap() - 0.5).abs() < 1e-6);
        assert!((tot.ci_1sigma.err_hi(tot.best_x).unwrap() - 0.5).abs() < 1e-6);
        let expected_95 = 0.5 * 3.841_458_820_694_124_f64.sqrt();
        assert!((tot.ci_95.err_lo(tot.best_x).unwrap() - expected_95).abs() < 1e-5);
        assert!((tot.ci_95.err_hi(tot.best_x).unwrap() - expected_95).abs() < 1e-5);

        // Verify quadrature breakdown: syst = 0.4, stat = 0.3.
        assert_eq!(res.breakdown.len(), 2);
        assert_eq!(res.breakdown[0].label, "syst");
        assert!((res.breakdown[0].err_lo.unwrap() - 0.4).abs() < 1e-5);
        assert!((res.breakdown[0].err_hi.unwrap() - 0.4).abs() < 1e-5);
        assert!(!res.breakdown[0].inverted);
        assert_eq!(res.breakdown[1].label, "stat");
        assert!((res.breakdown[1].err_lo.unwrap() - 0.3).abs() < 1e-5);
        assert!((res.breakdown[1].err_hi.unwrap() - 0.3).abs() < 1e-5);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn plot_scan_unbounded_crossing_annotates_edge_instead_of_faking_1sigma_error() {
        let dir = temp_dir("plot_scan_unbounded");

        // Case 1: Lower side never crosses 2*dNLL = 1 (curve pinned near r = 0 boundary: y(0) = 0.16 < 1.0).
        let pts_lo_unb: Vec<(f64, f64)> = (0..=30)
            .map(|i| {
                let r = 0.1 * i as f64;
                (r, ((r - 0.2) / 0.5).powi(2))
            })
            .collect();
        let curve_lo = ScanCurve::from_points("One-sided lower", &pts_lo_unb);
        let res_lo = plot_scan(
            &[curve_lo],
            &dir.join("scan_lo_unbounded.svg"),
            &ScanPlotOptions::default(),
        )
        .unwrap();
        assert_valid_svg(&dir.join("scan_lo_unbounded.svg"));
        assert!(matches!(
            res_lo.summaries[0].ci_1sigma.lo,
            Crossing::Unbounded { edge, y_at_edge } if edge.abs() < 1e-12 && y_at_edge < 1.0
        ));
        assert!(res_lo.summaries[0].ci_1sigma.hi.is_crossed());
        assert!(
            res_lo.annotations[0].contains("< edge"),
            "expected '< edge' annotation, got: {:?}",
            res_lo.annotations
        );

        // Case 2: Upper side never crosses 2*dNLL = 1.
        let pts_hi_unb: Vec<(f64, f64)> = (0..=30)
            .map(|i| {
                let r = -2.0 + 0.1 * i as f64;
                (r, ((r - 0.8) / 0.5).powi(2))
            })
            .collect();
        let sum_hi = analyze_scan(
            &ScanCurve::from_points("One-sided upper", &pts_hi_unb),
            true,
        )
        .unwrap();
        assert!(sum_hi.ci_1sigma.lo.is_crossed());
        assert!(matches!(
            sum_hi.ci_1sigma.hi,
            Crossing::Unbounded { edge, y_at_edge } if (edge - 1.0).abs() < 1e-12 && y_at_edge < 1.0
        ));
        assert!(sum_hi.format_1sigma("r").contains("> edge"));

        // Case 3: Shallow scan where 2*dNLL < 1 across the ENTIRE scanned interval!
        let pts_both: Vec<(f64, f64)> = (0..=20)
            .map(|i| {
                let r = 0.1 * i as f64;
                (r, 0.35 * (r - 1.0).powi(2))
            })
            .collect();
        let curve_both = ScanCurve::from_points("Shallow", &pts_both);
        let res_both = plot_scan(
            &[curve_both],
            &dir.join("scan_both_unbounded.png"),
            &ScanPlotOptions::default(),
        )
        .unwrap();
        assert_valid_png(&dir.join("scan_both_unbounded.png"));
        assert!(!res_both.summaries[0].ci_1sigma.lo.is_crossed());
        assert!(!res_both.summaries[0].ci_1sigma.hi.is_crossed());
        assert!(res_both.annotations[0].contains("< edge"));
        assert!(res_both.annotations[0].contains("> edge"));

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn plot_gof_renders_svg_png_pdf_and_preserves_binning_invariants() {
        let dir = temp_dir("plot_gof");
        let mut rng = Rng::new(42);
        // 300 draws from chi2(10) = 2 * Gamma(shape = 5).
        let toys: Vec<f64> = (0..300).map(|_| 2.0 * rng.gamma(5.0)).collect();
        let summary = GofSummary::new(125.0, "saturated", 12.5, &toys);

        let opts = GofPlotOptions {
            lumi: Some(r"138 fb$^{-1}$ (13 TeV)".into()),
            title: Some("Saturated GoF (m = 125 GeV)".into()),
            chi2_ndof: Some(10.0),
            ..GofPlotOptions::default()
        };

        let svg = dir.join("gof.svg");
        let png = dir.join("gof.png");
        let pdf = dir.join("gof.pdf");
        let res = plot_gof(&summary, &svg, &opts).unwrap();
        plot_gof(&summary, &png, &opts).unwrap();
        plot_gof(&summary, &pdf, &opts).unwrap();

        assert_valid_svg(&svg);
        assert_valid_png(&png);
        assert_valid_pdf(&pdf);

        // Under automatic x_range, zero toys fall into underflow or overflow, and all toys are accounted for.
        assert_eq!(res.underflow, 0);
        assert_eq!(res.overflow, 0);
        assert_eq!(res.bin_edges.len(), res.counts.len() + 1);
        assert_eq!(res.counts.iter().sum::<usize>(), 300);
        assert_eq!(res.p_value, summary.p_value);

        // Explicit narrow x_range + log_y: underflow/overflow counted explicitly without dropping toys,
        // and off-range observed value draws cleanly without panicking.
        let narrow_opts = GofPlotOptions {
            bins: Some(10),
            x_range: Some((6.0, 14.0)),
            log_y: true,
            ..GofPlotOptions::default()
        };
        let summary_hi_obs = GofSummary::new(125.0, "saturated", 18.0, &toys);
        let narrow_svg = dir.join("gof_narrow_log.svg");
        let res_narrow = plot_gof(&summary_hi_obs, &narrow_svg, &narrow_opts).unwrap();
        assert_valid_svg(&narrow_svg);
        assert!(res_narrow.underflow > 0 && res_narrow.overflow > 0);
        assert_eq!(
            res_narrow.counts.iter().sum::<usize>() + res_narrow.underflow + res_narrow.overflow,
            300
        );

        let _ = std::fs::remove_dir_all(&dir);
    }
}
