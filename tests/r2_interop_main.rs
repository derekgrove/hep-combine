//! Round 2 Closure Sprint integration tests for:
//! - `EXT-21`: Honest `pyhf v1.0.0` export refusals (non-linear `rateParam` formulas, `gmN`,
//!   per-process Poisson-regime `autoMCStats`), approximation warnings (asymmetric `lnN`,
//!   Gaussian `autoMCStats`), and finite bounds on both `pyhf` and `HS3 v0.2`.
//! - `EXT-22`: `simplified` pre-fit moments by default (matching full-model limit without
//!   double-counting observed data), `--mask` CR-only fit provenance, and refusal of unmasked
//!   post-fit extraction.
//! - `EXT-36`: Strict `SLv2` moment/correlation/PSD validation with explicit opt-in clamp mode.
//! - `EXT-34`: `prune-card --drop-zero-bkg` preservation of `gmN 0`, `rateParam`, formula, and
//!   shape cells, plus relative `shapes` path rebasing on `--out` in another directory.
//! - `EXT-35`: Pre-open ROOT binary header guard rejecting corrupted allocation counts before
//!   `hep-root` allocates gigabytes.
//! - `EXT-37`: `pyhf` / `HS3` JSON validation (inverted/non-finite bounds, POI required, explicit
//!   `lumi` config, no invalid-JSON fallthrough to text datacard parser).
//! - `EXT-24` CLI & `EXT-43` items 4, 5, 7, 10: `html-report --blind` JSON redaction,
//!   `batch-script` consistent `<out>` paths without `<out>/<out>/logs`, infeasible `fit` non-zero
//!   exit, and `global-impacts` `--r-min`/`--r-max`/`--mask`/non-zero error/group validation.

use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicUsize, Ordering};

use hep_root::write::{Axis, Directory, Histogram, HistogramClass, Options as WriteOptions};
use nalgebra::DMatrix;
use serde_json::Value;

use hep_combine::cards::tools::{prune_uncertainties, PruneOptions};
use hep_combine::datacard::parse;
use hep_combine::fit::fit;
use hep_combine::hs3::{
    export_model_to_hs3_json, export_pyhf_json, export_pyhf_json_with_warnings,
    import_model_from_hs3_json, import_pyhf_json,
};
use hep_combine::model::Model;
use hep_combine::shapes;
use hep_combine::simplified::{
    extract_simplified_likelihood, extract_simplified_likelihood_prefit, SimplifiedLikelihood,
    Slv2Likelihood,
};
use hep_combine::stats::limits;

static SCRATCH_ID: AtomicUsize = AtomicUsize::new(0);

struct ScratchDir(PathBuf);

impl ScratchDir {
    fn new(tag: &str) -> Self {
        let id = SCRATCH_ID.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "hep_combine_r2_interop_main_{tag}_{}_{}",
            std::process::id(),
            id
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("create scratch dir");
        Self(dir)
    }

    fn path(&self, rel: &str) -> PathBuf {
        self.0.join(rel)
    }

    fn write(&self, rel: &str, text: &str) -> PathBuf {
        let p = self.path(rel);
        if let Some(parent) = p.parent() {
            std::fs::create_dir_all(parent).expect("create parent dirs");
        }
        std::fs::write(&p, text).expect("write scratch file");
        p
    }
}

impl Drop for ScratchDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn bin_path() -> &'static str {
    env!("CARGO_BIN_EXE_hep-combine")
}

fn run_cli(cwd: &Path, args: &[&str]) -> (i32, String, String) {
    let out = Command::new(bin_path())
        .current_dir(cwd)
        .args(args)
        .output()
        .expect("spawn hep-combine");
    let code = out.status.code().unwrap_or(-1);
    let stdout = String::from_utf8_lossy(&out.stdout).into_owned();
    let stderr = String::from_utf8_lossy(&out.stderr).into_owned();
    (code, stdout, stderr)
}

fn make_hist(name: &str, vals: &[f64], errs: &[f64]) -> Histogram {
    let vars: Vec<f64> = errs.iter().map(|e| e * e).collect();
    Histogram::new(
        HistogramClass::TH1D,
        name,
        name,
        Axis::Fixed {
            bins: vals.len(),
            min: 0.0,
            max: vals.len() as f64,
        },
    )
    .with_values(vals)
    .with_variances(&vars)
}

fn write_two_channel_shapes(path: &Path) {
    let mut top = Directory::new();
    let sr = top.add_directory("SR", Directory::new()).unwrap();
    sr.add_histogram(make_hist("data_obs", &[32.0, 18.0], &[0.0, 0.0]))
        .unwrap();
    sr.add_histogram(make_hist("sig", &[5.0, 3.0], &[0.5, 0.4]))
        .unwrap();
    sr.add_histogram(make_hist("bkg", &[20.0, 10.0], &[2.0, 1.5]))
        .unwrap();
    sr.add_histogram(make_hist("bkg_shpUp", &[22.0, 9.0], &[2.0, 1.5]))
        .unwrap();
    sr.add_histogram(make_hist("bkg_shpDown", &[18.0, 11.0], &[2.0, 1.5]))
        .unwrap();
    sr.add_histogram(make_hist("bkg2", &[6.0, 4.0], &[1.0, 0.8]))
        .unwrap();

    let cr = top.add_directory("CR", Directory::new()).unwrap();
    cr.add_histogram(make_hist("data_obs", &[65.0, 45.0], &[0.0, 0.0]))
        .unwrap();
    cr.add_histogram(make_hist("sig", &[0.5, 0.3], &[0.1, 0.1]))
        .unwrap();
    cr.add_histogram(make_hist("bkg", &[55.0, 35.0], &[3.0, 2.5]))
        .unwrap();
    cr.add_histogram(make_hist("bkg_shpUp", &[58.0, 33.0], &[3.0, 2.5]))
        .unwrap();
    cr.add_histogram(make_hist("bkg_shpDown", &[52.0, 37.0], &[3.0, 2.5]))
        .unwrap();
    cr.add_histogram(make_hist("bkg2", &[8.0, 6.0], &[1.2, 1.0]))
        .unwrap();

    top.write_file(path, &WriteOptions::default())
        .expect("write shapes.root");
}

fn assert_hs3_all_bounds_finite(tag: &str, hs3_json: &str) {
    let doc: Value = serde_json::from_str(hs3_json).expect("valid HS3 JSON");
    let domains = doc["domains"]
        .as_array()
        .unwrap_or_else(|| panic!("{tag}: HS3 missing domains array"));
    assert!(!domains.is_empty(), "{tag}: empty HS3 domains");
    for dom in domains {
        if let Some(axes) = dom.get("axes").and_then(Value::as_array) {
            for ax in axes {
                assert!(
                    ax.get("min")
                        .and_then(Value::as_f64)
                        .is_some_and(f64::is_finite),
                    "{tag}: non-finite/null HS3 min bound in {ax}"
                );
                assert!(
                    ax.get("max")
                        .and_then(Value::as_f64)
                        .is_some_and(f64::is_finite),
                    "{tag}: non-finite/null HS3 max bound in {ax}"
                );
            }
        }
    }
}

fn assert_pyhf_all_bounds_finite(tag: &str, pyhf_json: &str) {
    let doc: Value = serde_json::from_str(pyhf_json).expect("valid pyhf JSON");
    if let Some(params) = doc["measurements"][0]["config"]["parameters"].as_array() {
        for p in params {
            if let Some(bounds) = p.get("bounds").and_then(Value::as_array) {
                for b in bounds {
                    let pair = b.as_array().expect("bound pair");
                    assert_eq!(pair.len(), 2);
                    let lo = pair[0]
                        .as_f64()
                        .unwrap_or_else(|| panic!("{tag}: non-numeric pyhf lo bound in {p}"));
                    let hi = pair[1]
                        .as_f64()
                        .unwrap_or_else(|| panic!("{tag}: non-numeric pyhf hi bound in {p}"));
                    assert!(
                        lo.is_finite() && hi.is_finite() && lo <= hi,
                        "{tag}: invalid pyhf bounds [{lo}, {hi}] in {p}"
                    );
                }
            }
        }
    }
}

// ============================================================================
// EXT-21: Honest pyhf v1.0.0 export refusals, warnings, & finite bounds
// ============================================================================

#[test]
fn ext21_pyhf_refuses_formula_gmn_poisson_mcstats_and_warns_approximations() {
    let dir = ScratchDir::new("ext21");
    write_two_channel_shapes(&dir.path("shapes.root"));

    // 1. Non-linear rateParam formula (`s5_rateformula.txt`: rB = (@0*@0) rA)
    let s5_path = dir.write(
        "s5_rateformula.txt",
        r#"
imax *
jmax *
kmax *
------------
shapes * * shapes.root $CHANNEL/$PROCESS $CHANNEL/$PROCESS_$SYSTEMATIC
------------
bin SR CR
observation -1 -1
------------
bin      SR   SR   SR   CR   CR   CR
process  sig  bkg  bkg2 sig  bkg  bkg2
process  0    1    2    0    1    2
rate     -1   -1   -1   -1   -1   -1
------------
lumi lnN 1.025 - 1.025 1.025 - 1.025
b2n  lnN -     -  1.30  -   -   1.30
shp shape -    1   -     -   1   -
rA rateParam SR bkg 1
rB rateParam CR bkg (@0*@0) rA
"#,
    );
    let (_, m_s5) =
        hep_combine::load(s5_path.to_str().unwrap(), "125", &hep_combine::quiet).expect("load s5");
    let err_s5 = export_pyhf_json(&m_s5).expect_err("non-linear formula must be refused in pyhf");
    assert!(
        err_s5.contains("rB") || err_s5.contains("formula"),
        "expected formula/rB error, got: {err_s5}"
    );
    // CLI must also fail loudly
    let (code, _, stderr) = run_cli(
        &dir.0,
        &["hs3", "s5_rateformula.txt", "--to-pyhf", "s5.json"],
    );
    assert_ne!(code, 0, "hs3 --to-pyhf must fail on non-linear formula");
    assert!(
        stderr.contains("rB") || stderr.contains("formula"),
        "CLI stderr should name formula/rB, got: {stderr}"
    );
    // HS3 v0.2 export remains exact with finite bounds
    let hs3_s5 = export_model_to_hs3_json(&m_s5, "s5").expect("HS3 export of s5");
    assert_hs3_all_bounds_finite("s5", &hs3_s5);
    let hs3_s5_rt = import_model_from_hs3_json(&hs3_s5).expect("HS3 import of s5");
    let lim_orig = limits(&m_s5, 0.95, false, true, &hep_combine::quiet).unwrap();
    let lim_hs3 = limits(&hs3_s5_rt, 0.95, false, true, &hep_combine::quiet).unwrap();
    assert!(
        (lim_orig.observed.unwrap() - lim_hs3.observed.unwrap()).abs() < 1e-6,
        "HS3 round-trip mismatch on s5"
    );

    // 2. gmN systematic (`c4_gmn_lnu.txt`)
    let c4_path = dir.write(
        "c4_gmn_lnu.txt",
        r#"
imax 1
jmax 2
kmax *
------------
bin    A
observation 9
------------
bin      A    A    A
process  sig  bkg  oth
process  0    1    2
rate     3.0  5.0  1.2
------------
cr  gmN 25  -  0.2  -
flatu lnU - - 1.5
lumi lnN 1.03 - 1.03
"#,
    );
    let (_, m_c4) =
        hep_combine::load(c4_path.to_str().unwrap(), "125", &hep_combine::quiet).expect("load c4");
    let err_c4 = export_pyhf_json(&m_c4).expect_err("gmN must be refused in pyhf");
    assert!(
        err_c4.contains("gmN") && err_c4.contains("cr"),
        "expected gmN + 'cr' in error, got: {err_c4}"
    );
    let hs3_c4 = export_model_to_hs3_json(&m_c4, "c4").expect("HS3 export of c4");
    assert_hs3_all_bounds_finite("c4", &hs3_c4);
    let hs3_c4_rt = import_model_from_hs3_json(&hs3_c4).expect("HS3 import of c4");
    let l4_orig = limits(&m_c4, 0.95, false, true, &hep_combine::quiet).unwrap();
    let l4_hs3 = limits(&hs3_c4_rt, 0.95, false, true, &hep_combine::quiet).unwrap();
    assert!((l4_orig.observed.unwrap() - l4_hs3.observed.unwrap()).abs() < 1e-6);

    // 3. Poisson-regime per-process autoMCStats (`s6_mcstats_allpois.txt`)
    let s6_path = dir.write(
        "s6_mcstats_allpois.txt",
        r#"
imax *
jmax *
kmax *
------------
shapes * * shapes.root $CHANNEL/$PROCESS $CHANNEL/$PROCESS_$SYSTEMATIC
------------
bin SR CR
observation -1 -1
------------
bin      SR   SR   SR   CR   CR   CR
process  sig  bkg  bkg2 sig  bkg  bkg2
process  0    1    2    0    1    2
rate     -1   -1   -1   -1   -1   -1
------------
lumi lnN 1.025 - 1.025 1.025 - 1.025
b2n  lnN -     -  1.30  -   -   1.30
shp shape -    1   -     -   1   -
SR autoMCStats 1000 0 1
"#,
    );
    let (_, m_s6) =
        hep_combine::load(s6_path.to_str().unwrap(), "125", &hep_combine::quiet).expect("load s6");
    let err_s6 =
        export_pyhf_json(&m_s6).expect_err("per-process Poisson autoMCStats must be refused");
    assert!(
        err_s6.contains("autoMCStats") || err_s6.contains("prop_bin"),
        "expected autoMCStats/prop_bin error, got: {err_s6}"
    );
    let hs3_s6 = export_model_to_hs3_json(&m_s6, "s6").expect("HS3 export of s6");
    assert_hs3_all_bounds_finite("s6", &hs3_s6);

    // 4. Asymmetric lnN (`c2_asym.txt`) exports to pyhf WITH warning + finite bounds + CLI stderr warning
    let c2_path = dir.write(
        "c2_asym.txt",
        r#"
imax 1
jmax 1
kmax 3
------------
bin ch1
observation 12
------------
bin      ch1   ch1
process  sig   bkg
process  0     1
rate     4.0   9.0
------------
ssys lnN 1.10  -
basym lnN -    0.75/1.40
bhilo lnN -    1.20/1.10
"#,
    );
    let (_, m_c2) =
        hep_combine::load(c2_path.to_str().unwrap(), "125", &hep_combine::quiet).expect("load c2");
    let exp_c2 = export_pyhf_json_with_warnings(&m_c2).expect("c2 exports with warning");
    assert!(
        exp_c2
            .warnings
            .iter()
            .any(|w| w.contains("asymmetric") && w.contains("basym")),
        "expected asymmetric lnN warning naming basym, got: {:?}",
        exp_c2.warnings
    );
    assert_pyhf_all_bounds_finite("c2", &exp_c2.json);
    let hs3_c2 = export_model_to_hs3_json(&m_c2, "c2").expect("HS3 export of c2");
    assert_hs3_all_bounds_finite("c2", &hs3_c2);

    let (code_c2, _, stderr_c2) = run_cli(&dir.0, &["hs3", "c2_asym.txt", "--to-pyhf", "c2.json"]);
    assert_eq!(code_c2, 0, "c2 pyhf export should succeed: {stderr_c2}");
    assert!(
        stderr_c2.contains("warning:") && stderr_c2.contains("basym"),
        "CLI stderr must emit asymmetric lnN warning, got: {stderr_c2}"
    );

    // 5. Gaussian autoMCStats 0 (`staterror`) exports to pyhf WITH explicit warning
    let s3_path = dir.write(
        "s3_bb.txt",
        r#"
imax *
jmax *
kmax *
------------
shapes * * shapes.root $CHANNEL/$PROCESS $CHANNEL/$PROCESS_$SYSTEMATIC
------------
bin SR CR
observation -1 -1
------------
bin      SR   SR   SR   CR   CR   CR
process  sig  bkg  bkg2 sig  bkg  bkg2
process  0    1    2    0    1    2
rate     -1   -1   -1   -1   -1   -1
------------
lumi lnN 1.025 - 1.025 1.025 - 1.025
SR autoMCStats 0
"#,
    );
    let (_, m_s3) =
        hep_combine::load(s3_path.to_str().unwrap(), "125", &hep_combine::quiet).expect("load s3");
    let exp_s3 = export_pyhf_json_with_warnings(&m_s3).expect("s3 exports with warning");
    assert!(
        exp_s3
            .warnings
            .iter()
            .any(|w| w.contains("staterror") && w.contains("autoMCStats")),
        "expected staterror/autoMCStats warning, got: {:?}",
        exp_s3.warnings
    );
    assert_pyhf_all_bounds_finite("s3", &exp_s3.json);
}

// ============================================================================
// EXT-22: Simplified likelihood pre-fit default & masked CR-only fit
// ============================================================================

#[test]
fn ext22_simplified_prefit_default_and_masked_cr_fit_no_double_counting() {
    let dir = ScratchDir::new("ext22");
    let sl_card_text = r#"
imax 2
jmax 1
kmax 2
------------
bin A B
observation 105 82
------------
bin      A    A    B   B
process  sig  bkg  sig bkg
process  0    1    0   1
rate     6.0  100  4.0 80
------------
k1 lnN -  1.05 - 1.04
k2 lnN -  1.03 - 0.97
"#;
    let card_path = dir.write("sl_gauss.txt", sl_card_text);
    let card = parse("sl_gauss.txt", sl_card_text).unwrap();
    let model = Model::new(&card, None).unwrap();

    // Full-model observed limit ~ 3.6822
    let full_lim = limits(&model, 0.95, false, true, &hep_combine::quiet).unwrap();
    let full_obs = full_lim.observed.unwrap();
    assert!(
        (full_obs - 3.6822).abs() < 0.01,
        "unexpected full-model observed limit: {full_obs}"
    );

    // Library: unmasked post-fit extraction MUST be refused
    let bfit = fit(&model, &[("r".into(), 0.0)], None, &hep_combine::quiet).unwrap();
    let err = extract_simplified_likelihood(&model, &bfit, 1000, 7)
        .expect_err("unmasked post-fit extraction must fail loudly");
    assert!(
        err.contains("mask") || err.contains("double-counting"),
        "expected double-counting/mask error, got: {err}"
    );

    // Library: pre-fit extraction matches full model (~3.695 vs 3.6822, NOT 3.4428)
    let sl_prefit = extract_simplified_likelihood_prefit(&model, 20000, 7).unwrap();
    let slv2_lim = sl_prefit
        .to_slv2()
        .unwrap()
        .limits(0.95, false, true)
        .unwrap();
    let sl_obs = slv2_lim.observed.unwrap();
    assert!(
        (sl_obs - full_obs).abs() < 0.04,
        "pre-fit SLv2 observed limit {sl_obs} should match full model {full_obs} (~3.695, not 3.4428)"
    );

    // CLI default (pre-fit): prints provenance & matches ~3.695
    let out_json = dir.path("sl_prefit.json");
    let (code, stdout, stderr) = run_cli(
        &dir.0,
        &[
            "simplified",
            card_path.to_str().unwrap(),
            "--toys",
            "20000",
            "--seed",
            "7",
            "--limits",
            "--json",
            out_json.to_str().unwrap(),
        ],
    );
    assert_eq!(code, 0, "simplified CLI failed: {stderr}");
    assert!(
        stdout.contains("moments source: pre-fit"),
        "stdout missing pre-fit provenance:\n{stdout}"
    );
    let doc: Value = serde_json::from_str(&std::fs::read_to_string(&out_json).unwrap()).unwrap();
    assert_eq!(doc["moments_source"], "pre-fit");
    let cli_obs = doc["limits"]["obs"].as_f64().unwrap();
    assert!(
        (cli_obs - full_obs).abs() < 0.04,
        "CLI SLv2 observed limit {cli_obs} vs full {full_obs}"
    );

    // CLI with `--mask mask_A=1`: CR-only fit on B predicting masked SR A only
    let cr_json = dir.path("sl_cr.json");
    let (code_cr, stdout_cr, stderr_cr) = run_cli(
        &dir.0,
        &[
            "simplified",
            card_path.to_str().unwrap(),
            "--mask",
            "mask_A=1",
            "--toys",
            "2000",
            "--seed",
            "7",
            "--json",
            cr_json.to_str().unwrap(),
        ],
    );
    assert_eq!(code_cr, 0, "simplified --mask failed: {stderr_cr}");
    assert!(
        stdout_cr.contains("control-region fit") && stdout_cr.contains("A"),
        "stdout missing CR-fit provenance:\n{stdout_cr}"
    );
    let cr_doc: Value = serde_json::from_str(&std::fs::read_to_string(&cr_json).unwrap()).unwrap();
    assert_eq!(
        cr_doc["bin_names"],
        serde_json::json!(["A"]),
        "masked CR fit must emit only masked SR bin A"
    );
    assert!(cr_doc["moments_source"]
        .as_str()
        .unwrap()
        .contains("control-region fit"));

    // Masking ALL channels must fail cleanly
    let (code_all, _, stderr_all) = run_cli(
        &dir.0,
        &[
            "simplified",
            card_path.to_str().unwrap(),
            "--mask",
            "mask_A=1,mask_B=1",
        ],
    );
    assert_ne!(code_all, 0, "masking all channels must fail");
    assert!(
        stderr_all.contains("masked") || stderr_all.contains("control region"),
        "unexpected stderr: {stderr_all}"
    );
}

// ============================================================================
// EXT-36: SLv2 strict moment/correlation/PSD validation + opt-in clamp mode
// ============================================================================

#[test]
fn ext36_slv2_rejects_unrepresentable_moments_and_non_psd_with_opt_in_clamp() {
    // 1. Unrepresentable skewness: m2 = 4 => max |m3| = 2*sqrt(2)*8 = 22.6274; pass 45.255 (2x bound)
    let sl_skew = SimplifiedLikelihood {
        bin_names: vec!["sr0".into()],
        observed: vec![12.0],
        background: vec![10.0],
        signal_nominal: vec![3.0],
        covariance: DMatrix::from_row_slice(1, 1, &[4.0]),
        third_moments: Some(vec![45.254834]),
    };
    let err_skew =
        Slv2Likelihood::new(&sl_skew).expect_err("SLv2 strict mode must reject |m3|^2 > 8*m2^3");
    assert!(
        err_skew.contains("third moment") && err_skew.contains("45.25"),
        "expected clear skewness error, got: {err_skew}"
    );
    let (_clamped_skew, skew_warns) =
        Slv2Likelihood::new_clamped(&sl_skew).expect("opt-in clamp succeeds");
    assert!(
        !skew_warns.is_empty() && skew_warns[0].contains("clamped"),
        "opt-in clamp must record warning: {skew_warns:?}"
    );

    // 2. Unrepresentable correlation (|rho_ij| > 1 without silent sign flip)
    let sl_corr = SimplifiedLikelihood {
        bin_names: vec!["b0".into(), "b1".into()],
        observed: vec![12.0, 12.0],
        background: vec![10.0, 10.0],
        signal_nominal: vec![2.0, 2.0],
        covariance: DMatrix::from_row_slice(2, 2, &[4.0, -3.9, -3.9, 4.0]),
        third_moments: Some(vec![22.0, 22.0]),
    };
    let err_corr = Slv2Likelihood::new(&sl_corr).expect_err(
        "SLv2 strict mode must reject unrepresentable correlation / negative discriminant",
    );
    assert!(
        err_corr.contains("rho")
            || err_corr.contains("correlation")
            || err_corr.contains("discriminant"),
        "expected correlation/discriminant error, got: {err_corr}"
    );
    let (_clamped_corr, corr_warns) = Slv2Likelihood::new_clamped(&sl_corr)
        .expect("opt-in clamp succeeds for negative discriminant");
    assert!(
        !corr_warns.is_empty() && corr_warns[0].contains("clamped"),
        "opt-in clamp must record correlation warning: {corr_warns:?}"
    );

    // 2b. Unrepresentable |rho_ij| > 1 with positive discriminant (m3 = [20, -20], cov = [[4, 3.8], [3.8, 4]])
    let sl_rho = SimplifiedLikelihood {
        bin_names: vec!["b0".into(), "b1".into()],
        observed: vec![12.0, 12.0],
        background: vec![10.0, 10.0],
        signal_nominal: vec![2.0, 2.0],
        covariance: DMatrix::from_row_slice(2, 2, &[4.0, 3.8, 3.8, 4.0]),
        third_moments: Some(vec![20.0, -20.0]),
    };
    let err_rho =
        Slv2Likelihood::new(&sl_rho).expect_err("SLv2 strict mode must reject |rho_ij| > 1");
    assert!(
        err_rho.contains("rho") || err_rho.contains("discriminant"),
        "expected rho/discriminant error, got: {err_rho}"
    );

    // 3. Non-PSD input covariance (eigenvalues 3 and -1) rejected in BOTH strict and clamped modes
    let sl_nonpsd = SimplifiedLikelihood {
        bin_names: vec!["b0".into(), "b1".into()],
        observed: vec![10.0, 10.0],
        background: vec![10.0, 10.0],
        signal_nominal: vec![2.0, 2.0],
        covariance: DMatrix::from_row_slice(2, 2, &[1.0, 2.0, 2.0, 1.0]),
        third_moments: Some(vec![0.0, 0.0]),
    };
    let err_psd = Slv2Likelihood::new(&sl_nonpsd).expect_err("non-PSD must fail");
    assert!(
        err_psd.contains("positive semi-definite"),
        "expected PSD error, got: {err_psd}"
    );
    assert!(
        Slv2Likelihood::new_clamped(&sl_nonpsd).is_err(),
        "non-PSD covariance must fail even in clamped mode"
    );
}

// ============================================================================
// EXT-34: prune-card --drop-zero-bkg preserves gmN 0 / rateParam / shape & rebases shapes
// ============================================================================

#[test]
fn ext34_prune_card_preserves_gmn0_rateparam_shape_and_rebases_shapes_paths() {
    let dir = ScratchDir::new("ext34");

    // 1. Exact `prune_gmn0.txt` repro: median limit stays 4.5445 (NOT 3.404!)
    let gmn0_text = r#"
imax 1
jmax 2
kmax *
---------------
bin         a
observation 3
---------------
bin         a     a     a
process     sig   bkg   ddbkg
process     0     1     2
rate        1.0   1.0   0.0
---------------
lumi        lnN   1.02  1.02  -
cr_stat     gmN 0 -     -     2.0
"#;
    let gmn0_path = dir.write("prune_gmn0.txt", gmn0_text);
    let (_, orig_model) =
        hep_combine::load(gmn0_path.to_str().unwrap(), "125", &hep_combine::quiet).unwrap();
    let orig_lim = limits(&orig_model, 0.95, false, true, &hep_combine::quiet).unwrap();
    assert!(
        (orig_lim.expected[2] - 4.5445).abs() < 0.01,
        "unexpected baseline gmN 0 median limit: {}",
        orig_lim.expected[2]
    );

    let pruned_path = dir.path("out/pruned_gmn0.txt");
    let (code, _, stderr) = run_cli(
        &dir.0,
        &[
            "prune-card",
            "prune_gmn0.txt",
            "--drop-zero-bkg",
            "--out",
            pruned_path.to_str().unwrap(),
        ],
    );
    assert_eq!(code, 0, "prune-card failed: {stderr}");
    let pruned_text = std::fs::read_to_string(&pruned_path).unwrap();
    assert!(
        pruned_text.contains("ddbkg") && pruned_text.contains("cr_stat"),
        "pruned card must keep gmN 0 background ddbkg and cr_stat:\n{pruned_text}"
    );
    let (_, pruned_model) =
        hep_combine::load(pruned_path.to_str().unwrap(), "125", &hep_combine::quiet).unwrap();
    let pruned_lim = limits(&pruned_model, 0.95, false, true, &hep_combine::quiet).unwrap();
    assert!(
        (pruned_lim.expected[2] - orig_lim.expected[2]).abs() < 1e-5,
        "gmN 0 median limit shifted after --drop-zero-bkg: {} -> {}",
        orig_lim.expected[2],
        pruned_lim.expected[2]
    );

    // 2. Unit check: rateParam, formula, and shape cells with rate=0 are preserved; inert zero bkg is dropped
    let mixed_card = hep_combine::datacard::parse_with_options(
        "mixed.txt",
        r#"
imax 1
jmax 4
kmax *
------------
bin a
observation 5
------------
bin     a    a     a      a      a
process sig  rp_b  fm_b   sh_b   dead_b
process 0    1     2      3      4
rate    2.0  0.0   0.0    0.0    0.0
------------
lumi    lnN  1.02  -      -      -      -
shp     shape -    -      -      1.0    -
rp1     rateParam a rp_b 1.0 [0,5]
fm1     rateParam a fm_b (@0+1.0) rp1
"#,
        hep_combine::datacard::ParseOptions {
            allow_no_background: true,
            prune_zero_rate_systematics: false,
            ..Default::default()
        },
    )
    .unwrap();
    let opts = PruneOptions::default().with_drop_zero_rate_backgrounds(true);
    let (pruned, rep) = prune_uncertainties(&mixed_card, &opts);
    let kept_procs: Vec<&str> = pruned.cells.iter().map(|(_, p)| p.as_str()).collect();
    assert!(
        kept_procs.contains(&"rp_b"),
        "rateParam cell dropped: {kept_procs:?}"
    );
    assert!(
        kept_procs.contains(&"fm_b"),
        "formula cell dropped: {kept_procs:?}"
    );
    assert!(
        kept_procs.contains(&"sh_b"),
        "shape cell dropped: {kept_procs:?}"
    );
    assert!(
        !kept_procs.contains(&"dead_b") && rep.dropped_cells.len() == 1,
        "inert zero-rate bkg should be dropped: kept={kept_procs:?}, dropped={:?}",
        rep.dropped_cells
    );

    // 3. Relative `shapes` rebasing when `--out` is in a different directory
    let src_dir = dir.path("cards/sub");
    std::fs::create_dir_all(&src_dir).unwrap();
    write_two_channel_shapes(&src_dir.join("shapes.root"));
    let shaped_card = dir.write(
        "cards/sub/card.txt",
        r#"
imax *
jmax *
kmax *
------------
shapes * * shapes.root $CHANNEL/$PROCESS $CHANNEL/$PROCESS_$SYSTEMATIC
------------
bin SR CR
observation -1 -1
------------
bin      SR   SR   CR   CR
process  sig  bkg  sig  bkg
process  0    1    0    1
rate     -1   -1   -1   -1
------------
lumi lnN 1.025 1.025 1.025 1.025
shp shape - 1 - 1
"#,
    );
    let moved_out = dir.path("elsewhere/nested/pruned.txt");
    let (code_mv, _, stderr_mv) = run_cli(
        &dir.0,
        &[
            "prune-card",
            shaped_card.to_str().unwrap(),
            "--out",
            moved_out.to_str().unwrap(),
        ],
    );
    assert_eq!(code_mv, 0, "prune-card cross-dir failed: {stderr_mv}");
    let (_, m_orig_sh) =
        hep_combine::load(shaped_card.to_str().unwrap(), "125", &hep_combine::quiet).unwrap();
    let (_, m_moved_sh) =
        hep_combine::load(moved_out.to_str().unwrap(), "125", &hep_combine::quiet)
            .expect("pruned card in different directory must load rebased shapes.root cleanly");
    let f_orig = fit(&m_orig_sh, &[], None, &hep_combine::quiet).unwrap();
    let f_moved = fit(&m_moved_sh, &[], None, &hep_combine::quiet).unwrap();
    assert!((f_orig.nll - f_moved.nll).abs() < 1e-9);
}

// ============================================================================
// EXT-35: Pre-open ROOT binary header guard blocks gigabyte-alloc mutants
// ============================================================================

#[test]
fn ext35_shapes_root_header_guard_rejects_corrupted_allocation_fields() {
    let dir = ScratchDir::new("ext35");
    let valid_path = dir.path("valid.root");
    write_two_channel_shapes(&valid_path);

    // Valid ROOT file passes header check cleanly
    let file_len = shapes::validate_root_header(&valid_path).expect("valid ROOT header");
    assert!(file_len > 100);
    let orig_bytes = std::fs::read(&valid_path).unwrap();

    // Parse header offsets (ROOT TFile format) to construct exact EXT-35 mutants
    let version = u32::from_be_bytes(orig_bytes[4..8].try_into().unwrap());
    let f_begin = u32::from_be_bytes(orig_bytes[8..12].try_into().unwrap()) as usize;
    let is_64 = version >= 1_000_000;
    let nbytes_info_off = if is_64 { 53 } else { 41 };
    let nbytes_name_off = if is_64 { 36 } else { 28 };

    // Mutant 1: fNbytesInfo = 4,278,202,393 (exact EXT-35 mutant 483 OOM trigger!)
    let mut m_info = orig_bytes.clone();
    m_info[nbytes_info_off..nbytes_info_off + 4].copy_from_slice(&4_278_202_393u32.to_be_bytes());
    let m_info_path = dir.path("mutant_nbytes_info.root");
    std::fs::write(&m_info_path, &m_info).unwrap();
    let err1 = shapes::validate_root_header(&m_info_path)
        .expect_err("corrupted fNbytesInfo must be rejected");
    assert!(
        err1.contains("fNbytesInfo") || err1.contains("header"),
        "unexpected error: {err1}"
    );

    // Mutant 2: top TDirectory fNbytesKeys = 3,194,877,869 (exact EXT-35 3.19 GB trigger!)
    let f_nbytes_name = u32::from_be_bytes(
        orig_bytes[nbytes_name_off..nbytes_name_off + 4]
            .try_into()
            .unwrap(),
    ) as usize;
    let tdir_off = f_begin + f_nbytes_name;
    let mut m_keys = orig_bytes.clone();
    m_keys[tdir_off + 10..tdir_off + 14].copy_from_slice(&3_194_877_869u32.to_be_bytes());
    let m_keys_path = dir.path("mutant_nbytes_keys.root");
    std::fs::write(&m_keys_path, &m_keys).unwrap();
    let err2 = shapes::validate_root_header(&m_keys_path)
        .expect_err("corrupted fNbytesKeys must be rejected");
    assert!(
        err2.contains("fNbytesKeys") || err2.contains("TDirectory"),
        "unexpected error: {err2}"
    );

    // Mutant 3: top key fNbytes = 2,100,000,000 at fBEGIN
    let mut m_topkey = orig_bytes.clone();
    m_topkey[f_begin..f_begin + 4].copy_from_slice(&2_100_000_000i32.to_be_bytes());
    let m_topkey_path = dir.path("mutant_topkey.root");
    std::fs::write(&m_topkey_path, &m_topkey).unwrap();
    assert!(
        shapes::validate_root_header(&m_topkey_path).is_err(),
        "corrupted top key fNbytes must be rejected"
    );

    // Also verify end-to-end `hep_combine::load` fails cleanly without OOM/panic on the mutant!
    let mut_card = dir.write(
        "mut_card.txt",
        r#"
imax 1
jmax 1
kmax *
------------
shapes * * mutant_nbytes_info.root $CHANNEL/$PROCESS
------------
bin SR
observation -1
------------
bin     SR   SR
process sig  bkg
process 0    1
rate    -1   -1
"#,
    );
    let err_load = hep_combine::load(mut_card.to_str().unwrap(), "125", &hep_combine::quiet)
        .expect_err("load must reject corrupted ROOT file cleanly");
    assert!(
        err_load.to_string().contains("fNbytesInfo") || err_load.to_string().contains("corrupted"),
        "unexpected load error: {err_load}"
    );
}

// ============================================================================
// EXT-37: pyhf / HS3 JSON validation (no panic, no datacard fallthrough)
// ============================================================================

#[test]
fn ext37_pyhf_hs3_json_validation_no_panic_no_datacard_fallthrough() {
    let dir = ScratchDir::new("ext37");

    // 1. Exact `bounds_inverted.json` ("bounds": [[5, 1]])
    let inverted_json = r#"{"channels": [{"name": "SR", "samples": [{"name": "sig", "data": [2.0, 4.0, 3.0], "modifiers": [{"name": "mu", "type": "normfactor", "data": null}, {"name": "lumi", "type": "lumi", "data": null}]}, {"name": "bkg", "data": [20.0, 12.0, 6.0], "modifiers": [{"name": "jes", "type": "normsys", "data": {"hi": 0.92, "lo": 1.12}}, {"name": "jes", "type": "histosys", "data": {"hi_data": [21.0, 11.0, 5.0], "lo_data": [18.5, 12.8, 7.2]}}, {"name": "kb", "type": "normfactor", "data": null}]}]}, {"name": "CR", "samples": [{"name": "bkg", "data": [50.0, 40.0], "modifiers": [{"name": "jes", "type": "normsys", "data": {"hi": 0.95, "lo": 1.07}}, {"name": "kb", "type": "normfactor", "data": null}]}, {"name": "bkg2", "data": [10.0, 8.0], "modifiers": [{"name": "sf", "type": "shapefactor", "data": null}, {"name": "xs2", "type": "normsys", "data": {"hi": 1.2, "lo": 0.85}}]}]}], "observations": [{"name": "SR", "data": [27, 14, 9]}, {"name": "CR", "data": [58, 51]}], "measurements": [{"name": "meas", "config": {"poi": "mu", "parameters": [{"name": "mu", "bounds": [[5, 1]]}, {"name": "lumi", "auxdata": [1.0], "sigmas": [0.05], "bounds": [[0.5, 1.5]], "inits": [1.0]}]}}], "version": "1.0.0"}"#;
    let err_inv = import_pyhf_json(inverted_json).expect_err("inverted bounds must fail");
    assert!(
        err_inv.contains("bound") || err_inv.contains("5") && err_inv.contains("1"),
        "expected bounds error, got: {err_inv}"
    );
    let inv_path = dir.write("bounds_inverted.json", inverted_json);
    let (code, _, stderr) = run_cli(&dir.0, &["hs3", inv_path.to_str().unwrap(), "--fit"]);
    assert_ne!(code, 0, "inverted bounds must fail");
    assert_ne!(
        code, 101,
        "inverted bounds must NOT panic (exit 101): {stderr}"
    );
    assert!(
        !stderr.contains("panicked"),
        "stderr must not contain panic: {stderr}"
    );

    // 2. Missing/unknown POI rejected
    let no_poi = r#"{"channels":[{"name":"SR","samples":[{"name":"sig","data":[5.0],"modifiers":[{"name":"mu","type":"normfactor","data":null}]}]}],"observations":[{"name":"SR","data":[6.0]}],"measurements":[{"name":"m","config":{"poi":"","parameters":[]}}],"version":"1.0.0"}"#;
    assert!(import_pyhf_json(no_poi).is_err(), "empty POI must fail");
    let bad_poi = r#"{"channels":[{"name":"SR","samples":[{"name":"sig","data":[5.0],"modifiers":[{"name":"mu","type":"normfactor","data":null}]}]}],"observations":[{"name":"SR","data":[6.0]}],"measurements":[{"name":"m","config":{"poi":"nonexistent","parameters":[]}}],"version":"1.0.0"}"#;
    let err_poi = import_pyhf_json(bad_poi).expect_err("unknown POI must fail");
    assert!(
        err_poi.contains("nonexistent"),
        "expected unknown POI error, got: {err_poi}"
    );

    // 3. `lumi` without explicit sigmas/auxdata config rejected (no silent 0.017 fallback)
    let bare_lumi = r#"{"channels":[{"name":"SR","samples":[{"name":"sig","data":[5.0],"modifiers":[{"name":"mu","type":"normfactor","data":null},{"name":"lumi","type":"lumi","data":null}]}]}],"observations":[{"name":"SR","data":[6.0]}],"measurements":[{"name":"m","config":{"poi":"mu","parameters":[]}}],"version":"1.0.0"}"#;
    let err_lumi = import_pyhf_json(bare_lumi).expect_err("unconfigured lumi must fail");
    assert!(
        err_lumi.contains("lumi") && err_lumi.contains("sigmas"),
        "expected explicit lumi config error, got: {err_lumi}"
    );

    // 4. Invalid JSON file does NOT fall through to text datacard parser
    let bad_json = dir.write("broken.json", "{ not valid json");
    let (code_bj, _, stderr_bj) = run_cli(&dir.0, &["fit", bad_json.to_str().unwrap()]);
    assert_ne!(code_bj, 0);
    assert!(
        stderr_bj.contains("invalid JSON") && !stderr_bj.contains("no bin/observation"),
        "broken.json must report JSON error instead of datacard parse error: {stderr_bj}"
    );
    let unknown_json = dir.write("unknown.json", r#"{"hello": "world"}"#);
    let (code_uj, _, stderr_uj) = run_cli(&dir.0, &["hs3", unknown_json.to_str().unwrap()]);
    assert_ne!(code_uj, 0);
    assert!(
        stderr_uj.contains("unrecognized JSON") && !stderr_uj.contains("no bin/observation"),
        "unknown.json must report unrecognized JSON workspace error: {stderr_uj}"
    );
}

// ============================================================================
// EXT-43 (4, 5, 7, 10) & EXT-24 CLI: html-report --blind, batch-script,
// infeasible fit exit code, global-impacts CLI
// ============================================================================

#[test]
fn ext43_and_ext24_cli_blinding_batch_script_infeasible_fit_global_impacts() {
    let dir = ScratchDir::new("ext43");

    // --- EXT-43.4: html-report --blind redacts observed counts from embedded JSON ---
    let blind_card = dir.write(
        "blind_sentinel.txt",
        r#"
imax 2
jmax 1
kmax *
------------
bin          sr1   sr2
observation  7319  4283
------------
bin          sr1   sr1   sr2   sr2
process      sig   bkg   sig   bkg
process      0     1     0     1
rate         120   7100  85    4150
------------
lumi         lnN   1.025 1.025 1.025 1.025
bkg_syst     lnN   -     1.08  -     1.06
"#,
    );
    let rep_html_path = dir.path("report_blind.html");
    let (code_r, _, stderr_r) = run_cli(
        &dir.0,
        &[
            "html-report",
            blind_card.to_str().unwrap(),
            "--blind",
            "--out",
            rep_html_path.to_str().unwrap(),
        ],
    );
    assert_eq!(code_r, 0, "html-report --blind failed: {stderr_r}");
    let rep_html = std::fs::read_to_string(&rep_html_path).unwrap();
    for secret in ["7319", "4283", "11602"] {
        assert!(
            !rep_html.contains(secret),
            "blinded html-report leaked sentinel observation '{secret}'!"
        );
    }

    let dc_html_path = dir.path("datacard_blind.html");
    let (code_dc, _, stderr_dc) = run_cli(
        &dir.0,
        &[
            "html-report",
            blind_card.to_str().unwrap(),
            "--mode",
            "datacard",
            "--blind",
            "--out",
            dc_html_path.to_str().unwrap(),
        ],
    );
    assert_eq!(
        code_dc, 0,
        "html-report --mode datacard --blind failed: {stderr_dc}"
    );
    let dc_html = std::fs::read_to_string(&dc_html_path).unwrap();
    for secret in ["7319", "4283", "11602"] {
        assert!(
            !dc_html.contains(secret),
            "blinded datacard viewer leaked sentinel observation '{secret}'!"
        );
    }

    let (code_cov_blind, _, _) = run_cli(
        &dir.0,
        &[
            "html-report",
            blind_card.to_str().unwrap(),
            "--mode",
            "covariance",
            "--blind",
            "--out",
            dir.path("cov_blind.html").to_str().unwrap(),
        ],
    );
    assert_ne!(
        code_cov_blind, 0,
        "--mode covariance --blind must be refused"
    );

    // --- EXT-43.5: batch-script creates <out>/logs without <out>/<out>/logs ---
    let simple_card = dir.write(
        "simple.txt",
        r#"
imax 1
jmax 1
kmax 1
------------
bin          sr
observation  12
------------
bin          sr    sr
process      sig   bkg
process      0     1
rate         5.0   10.0
------------
lumi         lnN   1.05  1.05
"#,
    );
    let (code_bc, _, stderr_bc) = run_cli(
        &dir.0,
        &[
            "batch-script",
            "simple.txt",
            "--backend",
            "condor",
            "--out",
            "bs_condor",
            "--grid-points",
            "0.5,1.0,2.0",
        ],
    );
    assert_eq!(code_bc, 0, "batch-script condor failed: {stderr_bc}");
    assert!(
        dir.path("bs_condor/logs").is_dir(),
        "bs_condor/logs must exist"
    );
    assert!(
        !dir.path("bs_condor/bs_condor").exists(),
        "stray bs_condor/bs_condor must NOT exist"
    );
    let sub_txt = std::fs::read_to_string(dir.path("bs_condor/hybrid_grid.sub")).unwrap();
    assert!(
        sub_txt.contains("logs/"),
        "hybrid_grid.sub should use consistent logs/ path:\n{sub_txt}"
    );
    assert!(
        !sub_txt.contains("bs_condor/logs"),
        "hybrid_grid.sub must not double-prefix bs_condor/logs:\n{sub_txt}"
    );
    let tasks_txt = std::fs::read_to_string(dir.path("bs_condor/hybrid_grid_tasks.txt")).unwrap();
    assert!(
        !tasks_txt.contains("bs_condor/"),
        "tasks manifest should use paths relative to output dir:\n{tasks_txt}"
    );

    let (code_bs, _, stderr_bs) = run_cli(
        &dir.0,
        &[
            "batch-script",
            "simple.txt",
            "--backend",
            "slurm",
            "--out",
            "bs_slurm",
            "--grid-points",
            "0.5,1.0,2.0",
        ],
    );
    assert_eq!(code_bs, 0, "batch-script slurm failed: {stderr_bs}");
    assert!(
        dir.path("bs_slurm/logs").is_dir(),
        "bs_slurm/logs must exist"
    );
    assert!(
        !dir.path("bs_slurm/bs_slurm").exists(),
        "stray bs_slurm/bs_slurm must NOT exist"
    );
    let slurm_txt = std::fs::read_to_string(dir.path("bs_slurm/hybrid_grid.sbatch")).unwrap();
    assert!(
        slurm_txt.contains("logs/") && !slurm_txt.contains("bs_slurm/logs"),
        "hybrid_grid.sbatch must use consistent logs/ path:\n{slurm_txt}"
    );

    // --- EXT-43.7: infeasible `fit` exits non-zero (never prints ± NaN with exit 0) ---
    let (code_inf, _, stderr_inf) = run_cli(
        &dir.0,
        &[
            "fit",
            simple_card.to_str().unwrap(),
            "--r-min",
            "-10",
            "--r-max",
            "-5",
        ],
    );
    assert_ne!(
        code_inf, 0,
        "infeasible fit (negative total yield across r in [-10,-5]) must exit non-zero"
    );
    assert!(
        !stderr_inf.is_empty(),
        "infeasible fit should emit diagnostic on stderr"
    );

    // --- EXT-24 CLI & EXT-43.10: global-impacts --r-min/--r-max/--mask & errors ---
    let bound_card = dir.write(
        "bound_hit.txt",
        r#"
imax 2
jmax 1
kmax 2
------------
bin          sr    cr
observation  6     102
------------
bin          sr    sr    cr    cr
process      sig   bkg   sig   bkg
process      0     1     0     1
rate         5.0   10.0  0.2   100.0
------------
lumi         lnN   1.03  1.03  1.03  1.03
bkg_n        lnN   -     1.10  -     1.05
"#,
    );
    // Default r in [0, inf) pins r at 0 on lower bound: must NEVER silently exit 0 with `0 ± 0`.
    // Either exits non-zero advising --r-min/--r-max (when POI variance is 0), or succeeds with
    // unconstrained tangent poi_error > 0 AND an explicit bound warning on stderr.
    let gi0_json = dir.path("gi0.json");
    let (code_gi0, stdout_gi0, stderr_gi0) = run_cli(
        &dir.0,
        &[
            "global-impacts",
            bound_card.to_str().unwrap(),
            "--json",
            gi0_json.to_str().unwrap(),
        ],
    );
    if code_gi0 != 0 {
        assert!(
            stderr_gi0.contains("--r-min") || stderr_gi0.contains("bound"),
            "stderr should advise --r-min/--r-max, got: {stderr_gi0}"
        );
    } else {
        let gi0_doc: Value =
            serde_json::from_str(&std::fs::read_to_string(&gi0_json).unwrap()).unwrap();
        assert!(
            gi0_doc["poi_error"].as_f64().unwrap_or(0.0) > 0.1,
            "global-impacts exited 0 without positive poi_error: {stdout_gi0}\n{stderr_gi0}"
        );
        assert!(
            stderr_gi0.to_ascii_lowercase().contains("bound")
                || stdout_gi0.to_ascii_lowercase().contains("warning"),
            "expected bound warning when POI sits on active bound: stdout={stdout_gi0}\nstderr={stderr_gi0}"
        );
    }

    // Infeasible/non-converged fit in global-impacts MUST unconditionally exit non-zero
    let (code_gi_fail, _, stderr_gi_fail) = run_cli(
        &dir.0,
        &[
            "global-impacts",
            simple_card.to_str().unwrap(),
            "--r-min",
            "-10",
            "--r-max",
            "-5",
        ],
    );
    assert_ne!(
        code_gi_fail, 0,
        "global-impacts on non-converged/infeasible fit must exit non-zero"
    );
    assert!(
        !stderr_gi_fail.is_empty(),
        "global-impacts failure should print error to stderr"
    );

    // With --r-min -5 --r-max 10: succeeds with finite poi_error > 0 and exact quadrature closure
    let gi_json = dir.path("gi.json");
    let (code_gi1, _, stderr_gi1) = run_cli(
        &dir.0,
        &[
            "global-impacts",
            bound_card.to_str().unwrap(),
            "--r-min",
            "-5",
            "--r-max",
            "10",
            "--json",
            gi_json.to_str().unwrap(),
        ],
    );
    assert_eq!(
        code_gi1, 0,
        "global-impacts --r-min -5 failed: {stderr_gi1}"
    );
    let gi_doc: Value = serde_json::from_str(&std::fs::read_to_string(&gi_json).unwrap()).unwrap();
    assert!(gi_doc["poi_error"].as_f64().unwrap() > 0.1);
    assert!(gi_doc["closure_residual"].as_f64().unwrap() < 1e-6);

    // --mask support on global-impacts (mask sr, propagate masked channel from cr)
    let gi_mask_json = dir.path("gi_mask.json");
    let (code_gim, stdout_gim, stderr_gim) = run_cli(
        &dir.0,
        &[
            "global-impacts",
            bound_card.to_str().unwrap(),
            "--r-min",
            "-200",
            "--r-max",
            "200",
            "--mask",
            "mask_sr=1",
            "--json",
            gi_mask_json.to_str().unwrap(),
        ],
    );
    assert_eq!(code_gim, 0, "global-impacts --mask failed: {stderr_gim}");
    assert!(
        stdout_gim.contains("Propagated"),
        "expected masked channel propagation summary:\n{stdout_gim}"
    );

    // Misspelt group member in --groups TOML exits non-zero naming the unknown parameter
    let bad_groups = dir.write(
        "bad_groups.toml",
        r#"
[[group]]
name = "typo_grp"
members = ["lumi_misspelt"]
"#,
    );
    let (code_bg, _, stderr_bg) = run_cli(
        &dir.0,
        &[
            "global-impacts",
            bound_card.to_str().unwrap(),
            "--r-min",
            "-5",
            "--groups",
            bad_groups.to_str().unwrap(),
        ],
    );
    assert_ne!(code_bg, 0, "misspelt group member must fail loudly");
    assert!(
        stderr_bg.contains("lumi_misspelt"),
        "stderr should name misspelt parameter, got: {stderr_bg}"
    );
}
