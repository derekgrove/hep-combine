//! Tight CMS Combine v10.3.1 oracle regression suite for `examples/scale_500bin/card.txt`
//! (`TEST-01` & `TEST-03`).
//!
//! Validates `hep-combine` against a freshly recorded CMS Combine v10.3.1 reference on the
//! synthetic 10-channel, 500-bin, 545-parameter benchmark card stored in
//! `tests/vectors/scale_500bin_combine_oracle.json`:
//! - Global ML `fit` (`r_hat`, Hesse `r_err`, `NLL_min - NLL_prefit`, top-5 correlated nuisances)
//! - `MultiDimFit --algo singles --robustFit 1` (68.00% CL asymmetric profile errors)
//! - `AsymptoticLimits` (observed + all 5 expected quantiles, tight `--rRelAcc 1e-5`)
//! - `Significance` (observed & expected `-t -1 --expectSignal 1`)
//! - `MultiDimFit --algo grid --points 10 --alignEdges 1 --rMin 0 --rMax 2` (`deltaNLL` scan)
//! - `MultiDimFit --algo impact --robustFit 1` for the top-3 correlated nuisances
//!
//! Observed deltas on `hep-combine 1.2.2` vs Combine v10.3.1 (Apple Silicon arm64):
//! - Global `r_hat`: `2.8e-5` rel vs FitDiagnostics (`3.6e-6` rel vs MultiDimFit)
//! - Global `r_hesse_err`: `4.8e-4` rel
//! - Global `NLL_min - NLL_prefit`: `7.4e-7` abs (`3.7e-8` rel)
//! - `AsymptoticLimits` obs: `1.6e-6` rel; expected quantiles: `<= 2.8e-5` rel
//! - `Significance` obs & exp: `<= 3.1e-7` abs (`<= 8.6e-8` rel)
//! - 10-point `MultiDimFit` grid `deltaNLL`: `<= 1.2e-6` abs (`<= 1.1e-5` rel)
//! - `MultiDimFit --algo singles --robustFit 1` 68% errors: `<= 6.1e-4` rel
//! - Top-3 nuisance `impact_r`: `<= 1.6e-4` abs (`<= 2.6e-3` rel)

use std::path::{Path, PathBuf};

use hep_combine::fit::fit;
use hep_combine::multidim::{multi_dim_fit, MultiDimAlgo, MultiDimOptions};
use hep_combine::stats::{
    limits_with, significance_with, LimitsOptions, SignificanceOptions, QUANTILES,
};
use hep_combine::{load, quiet, Model};
use serde_json::Value;

fn repo_path(rel: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join(rel)
}

fn load_oracle() -> Value {
    let path = repo_path("tests/vectors/scale_500bin_combine_oracle.json");
    let text = std::fs::read_to_string(&path)
        .unwrap_or_else(|e| panic!("failed to read {}: {e}", path.display()));
    serde_json::from_str(&text)
        .unwrap_or_else(|e| panic!("invalid JSON in {}: {e}", path.display()))
}

fn load_scale_model(oracle: &Value) -> (hep_combine::Datacard, Model) {
    let card_rel = oracle["card"].as_str().expect("oracle.card");
    let mass = oracle["mass"].as_str().unwrap_or("125");
    let card_abs = repo_path(card_rel);
    load(card_abs.to_str().expect("UTF-8 card path"), mass, &quiet)
        .unwrap_or_else(|e| panic!("failed to load {card_rel}: {e}"))
}

fn tol(oracle: &Value, key: &str) -> f64 {
    oracle["tolerances"][key]
        .as_f64()
        .unwrap_or_else(|| panic!("missing tolerance '{key}' in oracle JSON"))
}

fn assert_close(label: &str, actual: f64, expected: f64, abs_tol: f64, rel_tol: f64) {
    assert!(
        actual.is_finite(),
        "{label}: got non-finite {actual} (expected {expected})"
    );
    let diff = (actual - expected).abs();
    let rel = if expected.abs() > 0.0 {
        diff / expected.abs()
    } else {
        diff
    };
    let bound = abs_tol.max(rel_tol * expected.abs());
    assert!(
        diff <= bound,
        "{label}: actual={actual:.10}, expected={expected:.10}, diff={diff:.3e} (rel={rel:.3e}) > bound={bound:.3e}"
    );
}

#[test]
fn scale_500bin_oracle_provenance_and_fit() {
    let oracle = load_oracle();
    let prov = &oracle["provenance"];
    assert_eq!(prov["combine_version"].as_str(), Some("v10.3.1"));
    assert!(
        prov["combine_banner"]
            .as_str()
            .is_some_and(|b| b.contains("<<< v10.3.1 >>>")),
        "missing authentic Combine version banner in provenance"
    );
    assert!(prov["root_version"].as_str().is_some());
    assert!(prov["platform"].as_str().is_some());
    assert!(prov["generated_utc"].as_str().is_some());

    let (card, base) = load_scale_model(&oracle);
    let mut model = base.with_combine_ranges(&card);
    let poi_idx = model.primary_poi();
    let ref_fit = &oracle["reference"]["fit"];
    model.bounds[poi_idx] = (
        ref_fit["r_min"].as_f64().unwrap(),
        ref_fit["r_max"].as_f64().unwrap(),
    );

    let res = fit(&model, &[], None, &quiet).expect("global fit");
    assert!(
        res.converged,
        "scale_500bin global fit did not converge: {}",
        res.message
    );

    let r_hat = res.point[poi_idx];
    let r_free_pos = res.names.iter().position(|n| n == &model.poi).unwrap();
    let r_err = res.errors[r_free_pos];
    let nll_delta = res.nll - model.nll_prefit(&model.initial);

    assert_close(
        "fit r_hat",
        r_hat,
        ref_fit["r_hat"].as_f64().unwrap(),
        tol(&oracle, "fit_r_hat_abs"),
        tol(&oracle, "fit_r_hat_rel"),
    );
    assert_close(
        "fit r_hesse_err",
        r_err,
        ref_fit["r_hesse_err"].as_f64().unwrap(),
        tol(&oracle, "fit_r_hesse_err_abs"),
        tol(&oracle, "fit_r_hesse_err_rel"),
    );
    assert_close(
        "fit NLL - NLL_prefit",
        nll_delta,
        ref_fit["nll_delta_from_prefit"].as_f64().unwrap(),
        tol(&oracle, "fit_nll_delta_abs"),
        tol(&oracle, "fit_nll_delta_rel"),
    );

    for nuis in ref_fit["top_correlated_nuisances"].as_array().unwrap() {
        let name = nuis["name"].as_str().unwrap();
        let idx = res.names.iter().position(|n| n == name).unwrap();
        assert_close(
            &format!("nuis {name} val"),
            res.values[idx],
            nuis["val"].as_f64().unwrap(),
            tol(&oracle, "nuis_val_abs"),
            tol(&oracle, "nuis_val_rel"),
        );
        assert_close(
            &format!("nuis {name} err"),
            res.errors[idx],
            nuis["err"].as_f64().unwrap(),
            tol(&oracle, "nuis_err_abs"),
            tol(&oracle, "nuis_err_rel"),
        );
    }

    // MultiDimFit --algo singles --robustFit 1 (Combine exact 68.00% CL)
    let ref_rob = &oracle["reference"]["multidim_singles"]["robust_fit_68cl"];
    let opts_rob = MultiDimOptions {
        algo: MultiDimAlgo::Singles,
        robust_fit: true,
        ..MultiDimOptions::default()
    };
    let mdf_rob = multi_dim_fit(&model, &opts_rob, &quiet).expect("MultiDimFit singles robust");
    let iv_rob = &mdf_rob.singles_intervals[0];
    assert_close(
        "singles(robust 68%) best",
        iv_rob.best,
        ref_rob["best_fit"].as_f64().unwrap(),
        tol(&oracle, "singles_best_abs"),
        tol(&oracle, "singles_best_rel"),
    );
    assert_close(
        "singles(robust 68%) err_lo",
        iv_rob.err_lo_68,
        ref_rob["err_lo"].as_f64().unwrap(),
        tol(&oracle, "singles_err_abs"),
        tol(&oracle, "singles_err_rel"),
    );
    assert_close(
        "singles(robust 68%) err_hi",
        iv_rob.err_hi_68,
        ref_rob["err_hi"].as_f64().unwrap(),
        tol(&oracle, "singles_err_abs"),
        tol(&oracle, "singles_err_rel"),
    );
}

#[test]
fn scale_500bin_oracle_asymptotic_limits() {
    let oracle = load_oracle();
    let (card, base) = load_scale_model(&oracle);
    let model = base.with_combine_ranges(&card);

    let lim = limits_with(&model, &LimitsOptions::default(), &quiet).expect("asymptotic limits");
    let ref_lim = &oracle["reference"]["asymptotic_limits"];
    let atol = tol(&oracle, "limits_abs");
    let rtol = tol(&oracle, "limits_rel");

    assert_close(
        "limits observed",
        lim.observed.expect("observed limit"),
        ref_lim["observed"].as_f64().unwrap(),
        atol,
        rtol,
    );
    for (i, (key, _)) in QUANTILES.iter().enumerate() {
        assert_close(
            &format!("limits {key}"),
            lim.expected[i],
            ref_lim["expected"][*key].as_f64().unwrap(),
            atol,
            rtol,
        );
    }
}

#[test]
fn scale_500bin_oracle_significance() {
    let oracle = load_oracle();
    let (card, base) = load_scale_model(&oracle);
    let model = base.with_combine_ranges(&card);
    let ref_sig = &oracle["reference"]["significance"];
    let atol = tol(&oracle, "sig_abs");
    let rtol = tol(&oracle, "sig_rel");

    let sig_obs = significance_with(&model, &SignificanceOptions::default(), &quiet)
        .expect("observed significance");
    assert_close(
        "significance observed Z",
        sig_obs.significance,
        ref_sig["observed_z"].as_f64().unwrap(),
        atol,
        rtol,
    );

    let sig_exp = significance_with(
        &model,
        &SignificanceOptions {
            expected: true,
            expect_signal: ref_sig["expect_signal"].as_f64().unwrap(),
            ..SignificanceOptions::default()
        },
        &quiet,
    )
    .expect("expected significance");
    assert_close(
        "significance expected Z",
        sig_exp.significance,
        ref_sig["expected_z"].as_f64().unwrap(),
        atol,
        rtol,
    );
}

#[test]
fn scale_500bin_oracle_multidim_grid_and_impacts() {
    let oracle = load_oracle();
    let (card, base) = load_scale_model(&oracle);
    let mut model = base.with_combine_ranges(&card);
    let poi_idx = model.primary_poi();

    // 10-point 1D grid scan over [0, 2] with aligned edges
    let ref_grid = &oracle["reference"]["multidim_grid"];
    model.bounds[poi_idx] = (
        ref_grid["r_min"].as_f64().unwrap(),
        ref_grid["r_max"].as_f64().unwrap(),
    );
    let opts = MultiDimOptions {
        algo: MultiDimAlgo::Grid,
        points: ref_grid["points"].as_u64().unwrap() as usize,
        align_edges: ref_grid["align_edges"].as_bool().unwrap(),
        ..MultiDimOptions::default()
    };
    let grid = multi_dim_fit(&model, &opts, &quiet).expect("10-pt MultiDimFit grid");
    let scan_ref = ref_grid["scan"].as_array().unwrap();
    // points[0] is global best fit; points[1..] are the 10 grid points
    assert_eq!(grid.points.len(), scan_ref.len() + 1);
    let dnll_atol = tol(&oracle, "grid_dnll_abs");
    let dnll_rtol = tol(&oracle, "grid_dnll_rel");
    for (pt, want) in grid.points[1..].iter().zip(scan_ref.iter()) {
        assert!(
            pt.converged,
            "grid point r={} did not converge",
            pt.poi_values[0]
        );
        let want_r = want["r"].as_f64().unwrap();
        let want_dnll = want["delta_nll"].as_f64().unwrap();
        assert_close(
            &format!("grid r={want_r:.4} coord"),
            pt.poi_values[0],
            want_r,
            1e-9,
            1e-9,
        );
        assert_close(
            &format!("grid r={want_r:.4} deltaNLL"),
            pt.delta_nll,
            want_dnll,
            dnll_atol,
            dnll_rtol,
        );
    }

    // Top-3 nuisance impacts (--algo impact --robustFit 1)
    let ref_fit = &oracle["reference"]["fit"];
    model.bounds[poi_idx] = (
        ref_fit["r_min"].as_f64().unwrap(),
        ref_fit["r_max"].as_f64().unwrap(),
    );
    let nuis_atol = tol(&oracle, "impact_nuis_abs");
    let nuis_rtol = tol(&oracle, "impact_nuis_rel");
    let end_atol = tol(&oracle, "impact_r_endpoint_abs");
    let end_rtol = tol(&oracle, "impact_r_endpoint_rel");
    let shift_atol = tol(&oracle, "impact_r_shift_abs");
    let shift_rtol = tol(&oracle, "impact_r_shift_rel");

    for entry in oracle["reference"]["impacts_top3_robust68"]
        .as_array()
        .unwrap()
    {
        let name = entry["name"].as_str().unwrap();
        let opts_imp = MultiDimOptions {
            algo: MultiDimAlgo::Impact(name.to_string()),
            robust_fit: true,
            ..MultiDimOptions::default()
        };
        let imp_res = multi_dim_fit(&model, &opts_imp, &quiet)
            .unwrap_or_else(|e| panic!("impact {name} failed: {e}"));
        let imp = imp_res.impact.as_ref().expect("impact entry present");
        let want_nf = entry["nuis_fit"].as_array().unwrap();
        let want_rf = entry["r_fit"].as_array().unwrap();
        let poi_imp = &imp.poi_impacts[0];
        assert_close(
            &format!("impact {name} nuis_lo"),
            imp.nuisance_fit[0],
            want_nf[0].as_f64().unwrap(),
            nuis_atol,
            nuis_rtol,
        );
        assert_close(
            &format!("impact {name} nuis_hi"),
            imp.nuisance_fit[2],
            want_nf[2].as_f64().unwrap(),
            nuis_atol,
            nuis_rtol,
        );
        assert_close(
            &format!("impact {name} r_lo"),
            poi_imp.at_lo,
            want_rf[0].as_f64().unwrap(),
            end_atol,
            end_rtol,
        );
        assert_close(
            &format!("impact {name} r_hi"),
            poi_imp.at_hi,
            want_rf[2].as_f64().unwrap(),
            end_atol,
            end_rtol,
        );
        assert_close(
            &format!("impact {name} impact_r"),
            poi_imp.impact,
            entry["impact_r"].as_f64().unwrap(),
            shift_atol,
            shift_rtol,
        );
    }
}
