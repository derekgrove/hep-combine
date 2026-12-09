//! Wave 1A (`inf-like`) regression tests covering:
//! - INF-07 & ARCH-05: non-finite CLs / profile-fit failure guards (no bogus limit at domain walls)
//! - INF-03: gmN/Poisson and AsymmetricGaussian constraint typing & pre-fit intervals in `impacts.json`
//! - INF-04: `compatAsym` text/Markdown/LaTeX tables expose deconvolved `(theta_D, sigma_D)` columns
//! - INF-05: linear-detrended `fast_scan` asymmetry avoids false positives at pre-fit references
//! - INF-06, INF-15, INF-16 & ARCH-05: `robust_hesse` POI protection, 4-pt stencil preservation,
//!   collapsed-stencil error handling, and NaN variance propagation
//! - INF-10: `<DiscreteModel as Likelihood>::nll` / `nll_and_grad` coordinate descent above 2,048 combos
//! - INF-14: library-level pre-fit vs post-fit Asimov significance & `--qtilde 0` unbounded lower bound
//! - INF-16: panic-free error returns in `impacts.rs` (e.g. frozen POI, unknown parameters)

use std::path::PathBuf;

use hep_combine::datacard;
use hep_combine::diagnostics::fit_diagnostics;
use hep_combine::discrete::{DiscreteCandidate, DiscreteModel, DiscreteSlot};
use hep_combine::fast_scan::{fast_scan, AnomalyKind, FastScanConfig};
use hep_combine::fit::{fit, FitResult};
use hep_combine::impacts::{impacts, profile_interval};
use hep_combine::likelihood::{
    asymptotic_limits_generic, bracket_above, cls_at_r, cls_from_q, pmu_at_r,
    significance_generic, significance_generic_with_asimov, Likelihood, ProfileCache, ProfileFit,
    ProfileableLikelihood,
};
use hep_combine::model::Model;
use hep_combine::parametric::{BinnedParametricData, ParamComponent, ParametricChannel, ParametricModel};
use hep_combine::pdfs::{Exponential, Gaussian, ParamRef, Pdf};
use hep_combine::pulls::{compat_asym, diff_pull_asym, linear_impact, PriorKind, PullDef, PullTable};
use hep_combine::robust_hesse::{self, robust_hesse_with_protected};
use hep_combine::stats::{
    asimov_fitted, limits_with, LimitsOptions, SignificanceOptions,
};
use hep_combine::{load, quiet};
use nalgebra::DMatrix;

fn parse_model(name: &str, text: &str) -> Model {
    let card = datacard::parse(name, text).expect("valid datacard");
    Model::new(&card, None).expect("valid model")
}

// ============================================================================
// 1. INF-07 & ARCH-05: Non-finite CLs / profile fit failure guards
// ============================================================================

#[test]
fn inf07_cls_from_q_guards_nonfinite_and_negative_inputs() {
    let bad_pairs = [
        (f64::NAN, 1.0),
        (1.0, f64::NAN),
        (f64::NAN, f64::NAN),
        (f64::INFINITY, f64::INFINITY),
        (1.0, f64::INFINITY),
        (f64::INFINITY, 1.0),
        (f64::NEG_INFINITY, 1.0),
        (1.0, f64::NEG_INFINITY),
        (-1e-6, 1.0),
        (1.0, -1e-6),
    ];
    for &(qmu, qa) in &bad_pairs {
        for qtilde in [true, false] {
            let (cls, pmu, onempb) = cls_from_q(qmu, qa, qtilde);
            assert!(
                cls.is_nan() && pmu.is_nan() && onempb.is_nan(),
                "cls_from_q({qmu}, {qa}, {qtilde}) must return (NaN, NaN, NaN), got ({cls}, {pmu}, {onempb})"
            );
        }
    }

    // Tiny negative floating-point roundoff (within -1e-12) still clamps cleanly to 0.
    let (cls_r, pmu_r, onempb_r) = cls_from_q(-1e-15, 4.0, true);
    assert!(cls_r.is_finite() && pmu_r.is_finite() && onempb_r.is_finite());
    assert!((pmu_r - 0.5).abs() < 1e-12);

    // Genuine machine-precision underflow of 1 - p_b with finite qmu, qa still yields 0.0.
    let (cls_u, pmu_u, onempb_u) = cls_from_q(1e6, 1.0, false);
    assert_eq!(onempb_u, 0.0);
    assert_eq!(pmu_u, 0.0);
    assert_eq!(cls_u, 0.0);
}

#[test]
fn inf07_bracket_above_rejects_wall_without_crossing_and_finds_crossing_before_wall() {
    // Wall at x = 5.0 where f(x) = +0.65 right before 5.0 and NaN / -inf past 5.0: must return Err!
    let mut wall_nan = |x: f64| if x < 5.0 { 0.65 } else { f64::NAN };
    let err = bracket_above(&mut wall_nan, 0.0, 2.0).expect_err("NaN wall must error");
    assert!(
        err.contains("non-finite") || err.contains("failed"),
        "unexpected error: {err}"
    );

    let mut wall_inf = |x: f64| if x < 5.0 { 0.65 } else { f64::NEG_INFINITY };
    let err_inf = bracket_above(&mut wall_inf, 0.0, 2.0).expect_err("-inf wall must error");
    assert!(
        err_inf.contains("non-finite") || err_inf.contains("failed"),
        "unexpected error: {err_inf}"
    );

    // True finite crossing at x = 4.6 before a wall at x = 5.0, even when initial step jumps past 5.0.
    let mut crossing_before_wall = |x: f64| if x < 5.0 { 4.6 - x } else { f64::NAN };
    let hi = bracket_above(&mut crossing_before_wall, 0.0, 8.0)
        .expect("should bisect back from wall to find finite crossing");
    assert!(hi > 4.6 && hi < 5.0, "expected hi in (4.6, 5.0), got {hi}");
    assert!(crossing_before_wall(hi) < 0.0);
}

#[test]
fn inf07_two_bin_negative_signal_wall_does_not_return_bogus_limit_5() {
    // Exact 2-bin audit reproducer: n = [90, 0.005], sig = [0.5, -0.001], bkg = [98, 0.005].
    // Wall is at r = 0.005 / 0.001 = 5.0, where CLs is still ~0.70 right before the wall!
    let card_text = "\
imax 2
jmax 1
kmax *
---------------
bin         a      b
observation 90     0.005
---------------
bin         a      a      b       b
process     sig    bkg    sig     bkg
process     0      1      0       1
rate        0.5    98     -0.001  0.005
---------------
lumi  lnN   1.02   1.02   1.02    1.02
bnorm lnN   -      1.05   -       1.05
";
    let model = parse_model("wall_2bin.txt", card_text);

    // Sanity check: right before r = 5.0 (at r = 4.9), CLs is finite and >> 0.05 (~0.70).
    let asimov_raw = model.generate_asimov_at(0.0, false, &quiet).unwrap();
    let mut pd = ProfileCache::new(&model).unwrap();
    let mut pa = ProfileCache::new(&asimov_raw).unwrap();
    let (cls_before, _, _) = cls_at_r(&mut pd, &mut pa, 4.9, true);
    assert!(
        cls_before.is_finite() && cls_before > 0.5,
        "expected CLs >> 0.05 before wall at r = 4.9, got {cls_before}"
    );
    // Past the wall (r = 5.5), CLs and p_mu MUST be NaN (never 0.0!).
    let (cls_after, pmu_after, clb_after) = cls_at_r(&mut pd, &mut pa, 5.5, true);
    assert!(cls_after.is_nan() && pmu_after.is_nan() && clb_after.is_nan());
    assert!(pmu_at_r(&mut pd, None::<&mut ProfileCache<'_, Model>>, 5.5, false).is_nan());

    // Observed-only limit MUST error instead of returning a bogus `r < 5.0000`!
    let obs_only = LimitsOptions {
        observed_only: true,
        ..LimitsOptions::default()
    };
    let err_obs = limits_with(&model, &obs_only, &quiet)
        .expect_err("observed-only limit must fail at domain wall instead of reporting r < 5.0");
    assert!(
        err_obs.contains("non-finite") || err_obs.contains("failed"),
        "unexpected error: {err_obs}"
    );

    // Full expected+observed limits MUST also error cleanly.
    let err_full = limits_with(&model, &LimitsOptions::default(), &quiet)
        .expect_err("full limits must fail at domain wall");
    assert!(
        err_full.contains("non-finite") || err_full.contains("failed"),
        "unexpected error: {err_full}"
    );

    // Also check `cliff.txt` (n = [100, 0], sig = [0.5, -0.1], bkg = [98, 0.5]).
    let cliff_text = "\
imax 2
jmax 1
kmax *
---------------
bin         a    b
observation 100  0
---------------
bin         a    a    b    b
process     sig  bkg  sig  bkg
process     0    1    0    1
rate        0.5  98   -0.1 0.5
---------------
lumi  lnN   1.02 1.02 1.02 1.02
bnorm lnN   -    1.05 -    1.05
";
    let cliff = parse_model("cliff.txt", cliff_text);
    assert!(limits_with(&cliff, &obs_only, &quiet).is_err());
}

#[derive(Clone)]
struct FailingProfileMock {
    names: Vec<String>,
    bounds: Vec<(f64, f64)>,
    initial: Vec<f64>,
    fail_above: f64,
    center: f64,
}

impl Likelihood for FailingProfileMock {
    fn param_names(&self) -> &[String] {
        &self.names
    }
    fn param_bounds(&self) -> &[(f64, f64)] {
        &self.bounds
    }
    fn param_initial(&self) -> &[f64] {
        &self.initial
    }
    fn primary_poi_index(&self) -> usize {
        0
    }
    fn primary_poi_name(&self) -> &str {
        &self.names[0]
    }
    fn poi_indices(&self) -> Vec<usize> {
        vec![0]
    }
    fn nll(&self, params: &[f64]) -> f64 {
        let d = params[0] - self.center;
        0.5 * d * d / 25.0
    }
    fn nll_and_grad(&self, params: &[f64]) -> (f64, Vec<f64>) {
        let d = params[0] - self.center;
        (0.5 * d * d / 25.0, vec![d / 25.0])
    }
}

impl ProfileableLikelihood for FailingProfileMock {
    fn fit_free(&self, _extra_fixed: &[(String, f64)], _start: Option<&[f64]>) -> Result<ProfileFit, String> {
        let r = self.center.clamp(self.bounds[0].0, self.bounds[0].1);
        let nll = self.nll(&[r]);
        Ok(ProfileFit::from_fit(FitResult {
            names: self.names.clone(),
            values: vec![r],
            errors: vec![5.0],
            covariance: DMatrix::from_element(1, 1, 25.0),
            point: vec![r],
            nll,
            converged: true,
            edm: 0.0,
            seconds: 0.0,
            eigenvalues: vec![1.0 / 25.0],
            eigenvectors: DMatrix::identity(1, 1),
            warnings: Vec::new(),
            at_bound: Vec::new(),
            message: "ok".into(),
        }))
    }
    fn fit_fixed_poi(
        &self,
        _poi_name: &str,
        r: f64,
        _extra_fixed: &[(String, f64)],
        _start: Option<&[f64]>,
    ) -> Result<ProfileFit, String> {
        if r >= self.fail_above {
            return Err(format!("mock minimizer diverged at r = {r}"));
        }
        let nll = self.nll(&[r]);
        Ok(ProfileFit::from_fit(FitResult {
            names: Vec::new(),
            values: Vec::new(),
            errors: Vec::new(),
            covariance: DMatrix::zeros(0, 0),
            point: vec![r],
            nll,
            converged: true,
            edm: 0.0,
            seconds: 0.0,
            eigenvalues: Vec::new(),
            eigenvectors: DMatrix::zeros(0, 0),
            warnings: Vec::new(),
            at_bound: Vec::new(),
            message: "ok".into(),
        }))
    }
    fn with_poi_bounds(&self, lower: f64, upper: f64) -> Result<Self, String> {
        let mut c = self.clone();
        c.bounds[0] = (lower, upper);
        Ok(c)
    }
    fn generate_asimov_at(&self, mu0: f64, _prefit: bool, _log: &dyn Fn(&str)) -> Result<Self, String> {
        let mut c = self.clone();
        c.center = mu0;
        Ok(c)
    }
}

#[test]
fn inf07_failed_conditional_fit_errors_instead_of_excluding() {
    let mock = FailingProfileMock {
        names: vec!["r".into()],
        bounds: vec![(0.0, 100.0)],
        initial: vec![0.0],
        fail_above: 2.0,
        center: 0.0,
    };
    let opts = LimitsOptions {
        observed_only: true,
        ..LimitsOptions::default()
    };
    let res = asymptotic_limits_generic(&mock, &opts, &quiet);
    assert!(
        res.is_err(),
        "failed conditional fit above r=2 must return Err, got {res:?}"
    );
}

// ============================================================================
// 2. INF-03: gmN / Poisson & AsymmetricGaussian typing in impacts.json
// ============================================================================

#[test]
fn inf03_impacts_gmn_poisson_asymmetric_gaussian_and_unconstrained_typing() {
    // Based directly on repro/inference-aux/gmn.txt, extended with an asymmetric `param` and
    // an unconstrained `rateParam` so all 4 constraint labels are verified simultaneously.
    let card_text = "\
imax 2
jmax 2
kmax *
---------------
bin         a     cr
observation 30    100
---------------
bin         a     a     a     cr
process     sig   bkg   fake  bkg
process     0     1     2     1
rate        5     20    6     100
---------------
lumi  lnN     1.02  1.02  -     1.02
bnorm lnN     -     1.10  -     1.10
fk    gmN 12  -     -     0.5   -
asym  lnN     -     0.85/1.30 - -
ap    rateParam a bkg 1.0 [0.2,3.0]
ap    param 1.0 -0.10/+0.20 [0.2,3.0]
free_k rateParam cr bkg 1.0 [0.2,5.0]
";
    let model = parse_model("gmn_full.txt", card_text);
    let imp = impacts(&model, 0.0, &[], None, &quiet).expect("impacts succeeds");
    let js = imp.to_json();
    let params = js["params"].as_array().expect("params array");

    let by_name = |name: &str| {
        params
            .iter()
            .find(|p| p["name"].as_str() == Some(name))
            .unwrap_or_else(|| panic!("missing param {name} in impacts JSON"))
    };

    // 1. gmN 12 -> Poisson with non-degenerate Gamma-quantile pre-fit interval centered at 12.0
    let fk = by_name("fk");
    assert_eq!(fk["type"].as_str(), Some("Poisson"));
    let fk_pre: Vec<f64> = fk["prefit"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_f64().unwrap())
        .collect();
    assert!((fk_pre[1] - 12.0).abs() < 1e-12, "fk prefit center must be 12.0, got {fk_pre:?}");
    assert!(fk_pre[0] > 7.5 && fk_pre[0] < 9.5, "fk prefit lo ~ 8.58, got {fk_pre:?}");
    assert!(fk_pre[2] > 15.5 && fk_pre[2] < 17.5, "fk prefit hi ~ 16.58, got {fk_pre:?}");
    // Asymmetric Poisson tail: upper error > lower error
    assert!((fk_pre[2] - fk_pre[1]) > (fk_pre[1] - fk_pre[0]));

    // 2. Symmetric Gaussian lnN
    let lumi = by_name("lumi");
    assert_eq!(lumi["type"].as_str(), Some("Gaussian"));
    let lumi_pre = lumi["prefit"].as_array().unwrap();
    assert!((lumi_pre[0].as_f64().unwrap() + 1.0).abs() < 1e-12);
    assert!((lumi_pre[1].as_f64().unwrap()).abs() < 1e-12);
    assert!((lumi_pre[2].as_f64().unwrap() - 1.0).abs() < 1e-12);

    // 3. Asymmetric Gaussian param (-0.10/+0.20)
    let ap = by_name("ap");
    assert_eq!(ap["type"].as_str(), Some("AsymmetricGaussian"));
    let ap_pre = ap["prefit"].as_array().unwrap();
    assert!((ap_pre[0].as_f64().unwrap() - 0.9).abs() < 1e-12);
    assert!((ap_pre[1].as_f64().unwrap() - 1.0).abs() < 1e-12);
    assert!((ap_pre[2].as_f64().unwrap() - 1.2).abs() < 1e-12);

    // 4. Truly unconstrained rateParam
    let fk_free = by_name("free_k");
    assert_eq!(fk_free["type"].as_str(), Some("Unconstrained"));
    let free_pre = fk_free["prefit"].as_array().unwrap();
    assert_eq!(free_pre[0].as_f64().unwrap(), free_pre[1].as_f64().unwrap());
    assert_eq!(free_pre[1].as_f64().unwrap(), free_pre[2].as_f64().unwrap());

    // 5. PullTable::from_impacts preserves PriorKind::Poisson for `fk`
    let pt = PullTable::from_impacts(&imp, PullDef::RelDiffAsymErrs);
    let fk_row = pt.rows.iter().find(|r| r.name == "fk").unwrap();
    assert_eq!(fk_row.prior.kind, PriorKind::Poisson);
    assert!(fk_row.prior.constrained);
}

// ============================================================================
// 3. INF-04: compatAsym text/Markdown/LaTeX tables show (theta_D, sigma_D)
// ============================================================================

#[test]
fn inf04_compat_asym_tables_display_deconvolved_data_only_columns() {
    let card_text = "\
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
    let model = parse_model("compat_table.txt", card_text);
    let diag = fit_diagnostics(&model, 0, 0, false, &quiet).unwrap();

    let t_diff = PullTable::from_diagnostics(&model, &diag, PullDef::DiffPullAsym);
    let t_compat = PullTable::from_diagnostics(&model, &diag, PullDef::CompatAsym);

    let txt_diff = t_diff.format_text(None);
    let txt_compat = t_compat.format_text(None);
    assert_ne!(txt_diff, txt_compat);
    assert!(
        txt_compat.contains("th_D") && txt_compat.contains("sig_D"),
        "expected theta_D/sigma_D columns in compatAsym text table:\n{txt_compat}"
    );
    assert!(!txt_diff.contains("th_D"));

    let md_diff = t_diff.format_markdown(None);
    let md_compat = t_compat.format_markdown(None);
    assert_ne!(md_diff, md_compat);
    assert!(
        md_compat.contains("θ_D") && md_compat.contains("σ_D"),
        "expected θ_D/σ_D columns in compatAsym Markdown table:\n{md_compat}"
    );

    let tex_diff = t_diff.format_latex(None);
    let tex_compat = t_compat.format_latex(None);
    assert_ne!(tex_diff, tex_compat);
    assert!(
        tex_compat.contains(r"\hat{\theta}_D") && tex_compat.contains(r"\sigma_D"),
        "expected LaTeX theta_D/sigma_D headers in compatAsym LaTeX table:\n{tex_compat}"
    );

    // Check that the printed data-only values match JSON values and fixed math stays intact!
    let bkg_row = t_compat.rows.iter().find(|r| r.name == "bkg_syst").unwrap();
    let fs = bkg_row.fit_s.unwrap();
    let td = fs.compat.data_only_value.expect("bkg_syst constrained -> data_only_value present");
    let sd = fs.compat.data_only_err.expect("bkg_syst constrained -> data_only_err present");
    assert!(
        txt_compat.contains(&format!("{td:+.3}")),
        "expected formatted theta_D ({td:+.3}) in:\n{txt_compat}"
    );
    assert!(sd.is_finite() && sd > 0.0);

    // Confirm mathematically fixed formulas (not reverted to buggy Combine formulas)
    let c = compat_asym(0.5, 0.3, 0.3, 0.0, 0.5, 0.5);
    let d = diff_pull_asym(0.5, 0.3, 0.3, 0.0, 0.5, 0.5);
    assert!((c.pull.value().unwrap() - d.value().unwrap()).abs() < 1e-12);
    assert!((linear_impact(0.4, 2.0) - 0.8).abs() < 1e-12);
}

// ============================================================================
// 4. INF-05: FastScan linear-detrended asymmetry
// ============================================================================

#[test]
fn inf05_fast_scan_no_false_asymmetry_at_prefit_and_still_catches_true_skew() {
    // 1. Healthy card evaluated at pre-fit reference FAR from the minimum (large nonzero gradient g_ref)
    //    must NOT falsely trigger AnomalyKind::Asymmetry.
    let shifted_card = "\
imax 1
jmax 1
kmax *
---
bin          SR
observation  140
---
bin          SR    SR
process      sig   bkg
process      0     1
rate         10    100
---
lumi         lnN   1.05  1.05
";
    let model = parse_model("shifted.txt", shifted_card);
    let scan = fast_scan(&model, &model.initial, &FastScanConfig::default()).unwrap();
    let lumi_sl = scan.slice("lumi").unwrap();
    assert!(
        !lumi_sl.has_anomaly(AnomalyKind::Asymmetry),
        "lumi at pre-fit reference should not falsely trigger asymmetry: asym={}, anomalies={:?}",
        lumi_sl.asymmetry,
        lumi_sl.anomalies
    );
    assert!(
        lumi_sl.asymmetry < 0.1,
        "expected small detrended asymmetry for nearly-quadratic lumi, got {}",
        lumi_sl.asymmetry
    );

    // 2. Verify on examples/quick_demo/card.txt at default pre-fit model.initial:
    //    previously ALL 10 parameters fired false asymmetry!
    let quick_demo_path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("examples/quick_demo/card.txt");
    let (_, qm) = load(quick_demo_path.to_str().unwrap(), "125", &quiet).unwrap();
    let qscan = fast_scan(&qm, &qm.initial, &FastScanConfig::default()).unwrap();
    let asym_flagged: Vec<&str> = qscan
        .slices
        .iter()
        .filter(|s| s.has_anomaly(AnomalyKind::Asymmetry))
        .map(|s| s.name.as_str())
        .collect();
    // Standard symmetric Gaussian nuisances (lumi, sig_theory, bkg1_norm, etc.) must NOT fire asymmetry.
    for healthy in ["lumi", "sig_theory"] {
        if let Some(sl) = qscan.slice(healthy) {
            assert!(
                !sl.has_anomaly(AnomalyKind::Asymmetry),
                "quick_demo '{healthy}' must not fire false asymmetry at pre-fit ref (asym={}): flagged={asym_flagged:?}",
                sl.asymmetry
            );
        }
    }
    assert!(
        asym_flagged.len() < qscan.slices.len() / 2,
        "expected majority of quick_demo parameters NOT to fire asymmetry; flagged={asym_flagged:?}"
    );

    // 3. True strong skewness (lnN 0.99/2.50) STILL triggers AnomalyKind::Asymmetry.
    let skew_card = "\
imax 1
jmax 1
kmax *
---
bin          A
observation  100
---
bin          A     A
process      sig   bkg
process      0     1
rate         1.0   100.0
---
skew_syst    lnN   -     0.99/2.50
";
    let m_skew = parse_model("skew.txt", skew_card);
    let s_skew = fast_scan(&m_skew, &m_skew.initial, &FastScanConfig::default()).unwrap();
    assert!(s_skew.slice("skew_syst").unwrap().has_anomaly(AnomalyKind::Asymmetry));
}

// ============================================================================
// 5. INF-06, INF-15, INF-16 & ARCH-05: RobustHesse POI protection & NaN safety
// ============================================================================

#[test]
fn inf06_robust_hesse_protects_pois_and_preserves_4pt_stencil_and_nan() {
    // 1. Direct collinearity test where protected index 0 has STRICTLY LARGER component in the
    //    scaled-Hessian null eigenvector: f(r, k1, k2) = 0.5*(r + k1)^2 + 0.5*(r + k2)^2.
    //    In scaled coordinates, H_s has exact null eigenvector [1/sqrt(2), -0.5, -0.5], so
    //    |v_0| = 0.7071 > |v_1| = |v_2| = 0.5:
    //    - unprotected removes index 0 (the POI!);
    //    - protected (&[0]) removes index 1 or 2 and keeps index 0 with finite error 1.0!
    let collin3 = |p: &[f64]| 0.5 * (p[0] + p[1]).powi(2) + 0.5 * (p[0] + p[2]).powi(2);
    let bounds3 = [(-10.0, 10.0), (-10.0, 10.0), (-10.0, 10.0)];
    let unprot = robust_hesse::robust_hesse(&collin3, &[0.0, 0.0, 0.0], &[0.5, 0.5, 0.5], &bounds3);
    assert!(
        unprot.removed.contains(&0),
        "control: unprotected robust_hesse must remove index 0 (|v0|=0.707 > 0.5): {:?}",
        unprot.removed
    );

    let prot =
        robust_hesse_with_protected(&collin3, &[0.0, 0.0, 0.0], &[0.5, 0.5, 0.5], &bounds3, &[0]);
    assert!(
        !prot.removed.contains(&0),
        "protected index 0 must NEVER be removed: {:?}",
        prot.removed
    );
    assert!(
        prot.removed.contains(&1) || prot.removed.contains(&2),
        "an unprotected parameter should be removed instead: {:?}",
        prot.removed
    );
    assert!(
        (prot.errors[0] - 1.0).abs() < 1e-4,
        "expected error 1.0 on protected index 0, got {}",
        prot.errors[0]
    );

    // 2. Model-level `robust_hesse::apply` protects POI `r` even in a 2-channel card where `r`
    //    is degenerate with per-channel free rateParams `sf1`, `sf2` (exact physics analog of above).
    let degen_poi_card = "\
imax 2
jmax 1
kmax *
---
bin          SR1   SR2
observation  120   120
---
bin          SR1   SR1   SR2   SR2
process      sig   bkg   sig   bkg
process      0     1     0     1
rate         50    70    50    70
---
lumi         lnN   1.02  1.02  1.02  1.02
sf1          rateParam SR1 sig 1.0 [0.1,10.0]
sf2          rateParam SR2 sig 1.0 [0.1,10.0]
";
    let model = parse_model("degen_poi.txt", degen_poi_card);
    let mut res = fit(&model, &[], None, &quiet).unwrap();
    robust_hesse::apply(&model, &mut res, &quiet);
    let r_pos = res.names.iter().position(|n| n == "r").unwrap();
    assert!(
        res.errors[r_pos].is_finite() && res.errors[r_pos] > 0.0,
        "POI 'r' must remain protected and have finite positive error, got {}",
        res.errors[r_pos]
    );

    // 3. INF-16: Collapsed / flat / NaN stencils must NEVER panic!
    let flat = |_p: &[f64]| 1.0;
    let r_flat = robust_hesse::robust_hesse(&flat, &[0.0], &[0.1], &[(-1.0, 1.0)]);
    assert_eq!(r_flat.removed, vec![0]);

    let nan_nll = |p: &[f64]| if p[0] == 0.0 { 0.0 } else { f64::NAN };
    let r_nan = robust_hesse::robust_hesse(&nan_nll, &[0.0], &[0.1], &[(-1.0, 1.0)]);
    assert_eq!(r_nan.removed, vec![0]);

    let tiny_bound = |p: &[f64]| 0.5 * p[0] * p[0];
    let r_pin = robust_hesse::robust_hesse(&tiny_bound, &[0.0], &[0.1], &[(0.0, 0.0)]);
    assert_eq!(r_pin.removed, vec![0]);

    // 4. ARCH-05: When inversion fails on a singular all-protected submatrix, errors MUST be NaN
    //    (NEVER clamped to 0.0 by `.max(0.0).sqrt()`!).
    let collin2 = |p: &[f64]| 0.5 * (p[0] + p[1]).powi(2);
    let bounds2 = [(-10.0, 10.0), (-10.0, 10.0)];
    let r_sing_prot =
        robust_hesse_with_protected(&collin2, &[0.0, 0.0], &[0.5, 0.5], &bounds2, &[0, 1]);
    assert!(
        r_sing_prot.removed.is_empty(),
        "neither protected index should be removed: {:?}",
        r_sing_prot.removed
    );
    assert!(
        r_sing_prot.errors[0].is_nan() && r_sing_prot.errors[1].is_nan(),
        "failed inversion must propagate NaN errors (not 0.0), got {:?}",
        r_sing_prot.errors
    );

    // 5. INF-15: Verify 4-point finite-ΔNLL≈0.1 secant stencil is preserved on a quartic NLL:
    //    f(x) = 0.5 * x^2 + 2.0 * x^4 has local H(0) = 1.0 (local sigma = 1.0),
    //    but ΔNLL = 0.1 occurs at x ≈ 0.3545 where secant d2 ≈ 1.503 -> sigma ≈ 0.816 != 1.0!
    let quartic = |p: &[f64]| 0.5 * p[0] * p[0] + 2.0 * p[0].powi(4);
    let r_q = robust_hesse::robust_hesse(&quartic, &[0.0], &[0.5], &[(-5.0, 5.0)]);
    assert!(
        (r_q.errors[0] - 1.0).abs() > 0.1 && r_q.errors[0] > 0.75 && r_q.errors[0] < 0.88,
        "expected finite-DeltaNLL=0.1 secant error (~0.816), got {}",
        r_q.errors[0]
    );
}

// ============================================================================
// 6. INF-10: DiscreteModel::nll / nll_and_grad above 2,048 combinations
// ============================================================================

#[test]
fn inf10_discrete_likelihood_uses_coordinate_descent_above_2048_combinations() {
    // 12 independent channels x 2 candidates each = 2^12 = 4,096 > 2,048 combinations!
    // On even channels, candidate 1 (flatter exp) matches the data much better than default cand 0;
    // on odd channels, default cand 0 matches better.
    let n_slots = 12usize;
    let mut base = ParametricModel::new();
    let r_idx = base.add_poi("r", 0.0, (-5.0, 10.0)).unwrap();
    let edges: Vec<f64> = (0..=10).map(|i| 100.0 + 4.0 * i as f64).collect();
    let sig_pdf = Pdf::Gaussian(Gaussian {
        obs_idx: 0,
        mean: ParamRef::Const(120.0),
        sigma: ParamRef::Const(2.0),
    });

    let mut slots = Vec::with_capacity(n_slots);
    let mut expected_winner = Vec::with_capacity(n_slots);

    for s in 0..n_slots {
        let nb = base.add_param(format!("nb_{s}"), 400.0, (10.0, 2000.0)).unwrap();
        let lam0 = base.add_param(format!("lam0_{s}"), -0.08, (-0.5, -0.001)).unwrap();
        let lam1 = base.add_param(format!("lam1_{s}"), -0.01, (-0.5, -0.001)).unwrap();
        let pdf0 = Pdf::Exponential(Exponential {
            obs_idx: 0,
            lambda: ParamRef::Param(lam0),
        });
        let pdf1 = Pdf::Exponential(Exponential {
            obs_idx: 0,
            lambda: ParamRef::Param(lam1),
        });
        // Even slots generated from cand 1 (lam = -0.01), odd slots from cand 0 (lam = -0.08).
        let true_idx = usize::from(s % 2 == 0);
        expected_winner.push(true_idx);
        let true_lam = if true_idx == 1 { -0.01 } else { -0.08 };
        let gen_pdf = Pdf::Exponential(Exponential {
            obs_idx: 0,
            lambda: ParamRef::Const(true_lam),
        });
        let (probs, _) = gen_pdf.bin_integrals_and_grad(&edges, &[]).unwrap();
        let counts: Vec<f64> = probs.iter().map(|&p| 400.0 * p).collect();
        let data = BinnedParametricData::new("mgg", edges.clone(), counts).unwrap();
        base.add_channel(ParametricChannel::BinnedParametric {
            name: format!("cat{s}"),
            observable: "mgg".into(),
            bin_edges: edges.clone(),
            components: vec![
                ParamComponent {
                    name: format!("sig{s}"),
                    pdf: sig_pdf.clone(),
                    yield_ref: ParamRef::from_expr_str("10.0 * @0", vec![r_idx]).unwrap(),
                    is_signal: true,
                },
                ParamComponent {
                    name: format!("bkg{s}"),
                    pdf: pdf0.clone(),
                    yield_ref: ParamRef::Param(nb),
                    is_signal: false,
                },
            ],
            data,
            masked: false,
        })
        .unwrap();

        slots.push(DiscreteSlot::new(
            format!("pdfindex_{s}"),
            s,
            1,
            vec![
                DiscreteCandidate::new(format!("steep_{s}"), pdf0),
                DiscreteCandidate::new(format!("flat_{s}"), pdf1),
            ],
        ));
    }

    let dm = DiscreteModel::new(base, slots).expect("valid 12-slot discrete model");
    assert_eq!(dm.total_combinations(), 4096);

    let p = dm.param_initial().to_vec();
    let (mat_def, _, pen_def) = dm.materialize(&dm.default_combo()).unwrap();
    let nll_default = mat_def.nll(&p) + pen_def;

    let (mat_opt, _, pen_opt) = dm.materialize(&expected_winner).unwrap();
    let (nll_opt_raw, grad_opt) = mat_opt.nll_and_grad(&p);
    let nll_opt = nll_opt_raw + pen_opt;

    let env_nll = Likelihood::nll(&dm, &p);
    let (env_nll2, env_grad) = Likelihood::nll_and_grad(&dm, &p);

    assert!(
        env_nll < nll_default - 50.0,
        "envelope NLL ({env_nll}) must beat default_combo ({nll_default}) by > 50!"
    );
    assert!(
        (env_nll - nll_opt).abs() < 1e-10,
        "coordinate descent must match exact 4096-combo global envelope ({nll_opt}), got {env_nll}"
    );
    assert!((env_nll - env_nll2).abs() < 1e-12);
    assert_eq!(env_grad.len(), grad_opt.len());
    for (g_got, g_exp) in env_grad.iter().zip(&grad_opt) {
        assert!((g_got - g_exp).abs() < 1e-10, "grad mismatch: {g_got} vs {g_exp}");
    }
}

// ============================================================================
// 7. INF-14: Pre-fit vs post-fit Asimov significance & --qtilde 0 lower bound
// ============================================================================

#[test]
fn inf14_postfit_vs_prefit_asimov_significance_and_unbounded_qtilde0() {
    // Card where observed CR data strongly pulls background up (120 vs 80), so post-fit Asimov
    // has higher background (lower expected significance) than pre-fit nominal Asimov!
    let card_text = "\
imax 2
jmax 1
kmax *
---
bin          SR    CR
observation  135   140
---
bin          SR    SR    CR    CR
process      sig   bkg   sig   bkg
process      0     1     0     1
rate         25    80    0     80
---
bkg_norm     lnN   -     1.50  -     1.50
";
    let model = parse_model("sig_asimov.txt", card_text);
    let opts = SignificanceOptions {
        expected: true,
        expect_signal: 1.0,
        ..SignificanceOptions::default()
    };

    let s_default = significance_generic(&model, &opts, &quiet).unwrap();
    let s_prefit = significance_generic_with_asimov(&model, &opts, true, &quiet).unwrap();
    let s_postfit = significance_generic_with_asimov(&model, &opts, false, &quiet).unwrap();

    // Default matches pre-fit identically.
    assert!((s_default.significance - s_prefit.significance).abs() < 1e-12);
    // Post-fit Asimov reflects the pulled higher background -> noticeably lower expected Z.
    assert!(
        s_postfit.significance < s_prefit.significance - 0.1,
        "post-fit Asimov Z ({}) should be noticeably smaller than pre-fit Z ({})",
        s_postfit.significance,
        s_prefit.significance
    );

    // Cross-check post-fit Asimov significance against manual asimov_fitted + observed significance.
    let (asimov_pf, _) = asimov_fitted(&model, 1.0).unwrap();
    let s_manual = significance_generic(
        &asimov_pf,
        &SignificanceOptions {
            expected: false,
            ..SignificanceOptions::default()
        },
        &quiet,
    )
    .unwrap();
    assert!(
        (s_postfit.significance - s_manual.significance).abs() < 1e-9,
        "postfit helper ({}) must match manual asimov_fitted ({})",
        s_postfit.significance,
        s_manual.significance
    );

    // Audit rule: `--qtilde 0` keeps data lower bound at -inf (NOT clipped to `-rMax`), so a
    // deficit card with small rMax = 0.5 still lets `best_r` float below `-0.5`.
    let deficit_card = "\
imax 1
jmax 1
kmax *
---
bin          SR
observation  80
---
bin          SR    SR
process      sig   bkg
process      0     1
rate         10    100
---
lumi         lnN   1.02  1.02
";
    let m_small_rmax = parse_model("deficit_rmax.txt", deficit_card).with_poi_bounds(0.0, 0.5);
    let lim_q0 = limits_with(
        &m_small_rmax,
        &LimitsOptions {
            qtilde: false,
            ..LimitsOptions::default()
        },
        &quiet,
    );
    // Expected and observed limits exist cleanly with unbounded lower bound (true best_r ≈ -2.0 < -rMax = -0.5).
    assert!(lim_q0.is_ok(), "qtilde=0 with small rMax=0.5 should succeed: {lim_q0:?}");
}

// ============================================================================
// 8. INF-16: Panic-free error returns in impacts.rs
// ============================================================================

#[test]
fn inf16_impacts_returns_err_instead_of_panicking_on_frozen_or_unknown_params() {
    let card_text = "\
imax 1
jmax 1
kmax *
---
bin          SR
observation  110
---
bin          SR    SR
process      sig   bkg
process      0     1
rate         10    100
---
lumi         lnN   1.05  1.05
";
    let base = parse_model("frozen_poi.txt", card_text);

    // 1. Frozen POI -> Err instead of panic at `.expect("a floating parameter")`
    let mut frozen = base.clone();
    let k_r = frozen.index("r");
    frozen.constant.push(k_r);
    let err_frozen = impacts(&frozen, 0.0, &[], None, &quiet)
        .expect_err("frozen POI must return Err instead of panicking");
    assert!(
        err_frozen.contains("not a floating parameter"),
        "unexpected error: {err_frozen}"
    );

    // 2. Unknown POI -> Err instead of panic in `model.index`
    let mut bad_poi = base.clone();
    bad_poi.poi = "no_such_poi".into();
    assert!(impacts(&bad_poi, 0.0, &[], None, &quiet).is_err());

    // 3. Unknown nuisance -> Err
    assert!(impacts(&base, 0.0, &["no_such_nuis".into()], None, &quiet).is_err());

    // 4. Unknown parameter in profile_interval -> Err
    let best = fit(&base, &[], None, &quiet).unwrap();
    assert!(profile_interval(&base, "no_such_param", &best, 0.5).is_err());
}
