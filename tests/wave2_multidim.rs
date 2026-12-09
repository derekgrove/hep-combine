//! Wave 2 (`v0.5.0`, `multidim-scan`) comprehensive unit, analytic, Combine-oracle, and 2D contour
//! plotting tests for `src/multidim.rs` and `src/plots/contour.rs` (`G2.02`, `G2.09`).
//!
//! Covers:
//! 1. Exact analytic 2D correlated Gaussian ellipse (exact marginal/conditional intervals, `float_other_pois` 0 vs 1,
//!    Combine `0.494473` vs `0.5` error-level split, exact $\chi^2_2$ `Cross` axis & diagonal points, exact
//!    `Contour2D` 68% [`2.2957`] and 95% [`5.9915`] curves, and `Fixed` SM $2\Delta\mathrm{NLL}$ / $p$-value).
//! 2. Live CMS Combine (`cascades-combine`) oracle parity on both 2-channel and 3-channel overconstrained 2-POI
//!    `multiSignalModel` datacards with asymmetric `lnN` and pulled nuisances across `none`, `singles`, `grid`,
//!    `fastScan`, `fixed`, `cross`, `contour2d`, `impact`, and `--floatOtherPOIs 0|1`.
//! 3. All 10 `MultiDimAlgo` variants (`None`, `Singles`, `Grid` [1D/2D/3D, `align_edges`, `square_dist_poi_step`,
//!    `first_point`/`last_point` slicing], `Cross`, `Contour2D`, `Random` [uniform & Latin Hypercube determinism],
//!    `Fixed`, `FromFile` + `parse_points_csv`, `Impact`, `Mus`), plus `auto_bounds_pois`/`auto_max_pois`,
//!    deeper-minimum detection & `delta_nll` re-zeroing, parameter/error tracking, `to_json()`, and `table()`.
//! 4. Native zero-ROOT vector 2D contour plotting (`plot_contour_2d`) to PNG, SVG, and PDF from `Contour2D`,
//!    regular `Grid`, and scattered `Random` scans (gated behind `#[cfg(feature = "plots")]`).

use hep_combine::datacard;
use hep_combine::formula;
use hep_combine::model::{Model, YieldScale};
use hep_combine::multidim::{
    chi2_pvalue, chi2_quantile, multi_dim_fit, parse_points_csv, MultiDimAlgo, MultiDimOptions,
    CL_1SIGMA, DELTA_NLL_68_COMBINE, TWO_DELTA_NLL_2D_68, TWO_DELTA_NLL_2D_95,
};
use hep_combine::quiet;

/// 2-channel, 2-signal counting card matching the live `cascades-combine` 2-POI oracle.
const CARD_2CH_2POI: &str = "\
imax 2
jmax 2
kmax *
---
bin          chA    chB
observation  38     46
---
bin          chA    chA    chA    chB    chB    chB
process      sig1   sig2   bkg    sig1   sig2   bkg
process      -1     0      1      -1     0      1
rate         12.0   4.0    20.0   3.0    15.0   25.0
---
lumi         lnN    1.05   1.05   1.05   1.05   1.05   1.05
bkg_syst     lnN    -      -      1.12   -      -      1.08
sig1_eff     lnN    0.92/1.10 -   -      0.95/1.07 -  -
";

/// 3-channel overconstrained 2-signal counting card where `bkg_syst` is pulled to `+0.525` at the global MLE.
const CARD_3CH_2POI: &str = "\
imax 3
jmax 2
kmax *
---
bin          chA    chB    chC
observation  42     51     118
---
bin          chA    chA    chA    chB    chB    chB    chC    chC    chC
process      sig1   sig2   bkg    sig1   sig2   bkg    sig1   sig2   bkg
process      -1     0      1      -1     0      1      -1     0      1
rate         12.0   4.0    20.0   3.0    15.0   25.0   2.0    2.0    100.0
---
lumi         lnN    1.05   1.05   1.05   1.05   1.05   1.05   1.05   1.05   1.05
bkg_syst     lnN    -      -      1.12   -      -      1.08   -      -      1.15
sig1_eff     lnN    0.92/1.10 -   -      0.95/1.07 -  -      1.04   -      -
";

/// Build a 2-POI `multiSignalModel` (`r1` scales `sig1`, `r2` scales `sig2`, both in `[0, 5]`, init `1.0`).
fn build_2poi_model(card_text: &str) -> Model {
    let card = datacard::parse("card_2poi.txt", card_text).expect("valid card");
    let mut model = Model::new(&card, None).expect("valid model");
    let old_r = model.index("r");
    model.constant.push(old_r);

    let r1 = model.add_parameter("r1", 1.0, (0.0, 5.0)).unwrap();
    let r2 = model.add_parameter("r2", 1.0, (0.0, 5.0)).unwrap();
    let st = model.structure_mut();
    for (c, (_, proc_name)) in st.cells.iter().enumerate() {
        st.cell_yield_scale[c] = match proc_name.as_str() {
            "sig1" => YieldScale::Param(r1),
            "sig2" => YieldScale::Param(r2),
            _ => YieldScale::One,
        };
    }
    model.redefine_pois(vec![r1, r2]).unwrap();
    model
}

/// Build an exact 2D correlated Gaussian likelihood:
/// `NLL(x, y) = 0.5 * [x - mu_x, y - mu_y] * Sigma^{-1} * [x - mu_x, y - mu_y]^T`
/// using exact Cholesky factors in two `FormulaConstraint`s with the dummy counting bin masked out.
fn build_exact_gaussian_2d(
    mu_x: f64,
    mu_y: f64,
    sx: f64,
    sy: f64,
    rho: f64,
    bounds: ((f64, f64), (f64, f64)),
) -> Model {
    let dummy_card = "\
imax 1
jmax 1
kmax 0
---
bin          ch0
observation  10
---
bin          ch0  ch0
process      sig  bkg
process      0    1
rate         1.0  9.0
";
    let card = datacard::parse("gauss2d.txt", dummy_card).unwrap();
    let mut model = Model::new(&card, None).unwrap();
    model.set_channel_masked("ch0", true);
    let old_r = model.index("r");
    model.constant.push(old_r);

    let px = model.add_parameter("x", 0.0, bounds.0).unwrap();
    let py = model.add_parameter("y", 0.0, bounds.1).unwrap();
    model.redefine_pois(vec![px, py]).unwrap();

    // Precision matrix Lambda = Sigma^{-1}:
    //   2 * NLL = (u^2 - 2 rho u v + v^2) / (1 - rho^2)
    //           = u^2 + ((v - rho u) / sqrt(1 - rho^2))^2
    // where u = (x - mu_x) / sx, v = (y - mu_y) / sy.
    let e1 = formula::parse(&format!("(@0 - ({mu_x:.12})) / ({sx:.12})")).unwrap();
    let denom = (1.0 - rho * rho).sqrt();
    let e2 = formula::parse(&format!(
        "((@1 - ({mu_y:.12})) / ({sy:.12}) - ({rho:.12}) * (@0 - ({mu_x:.12})) / ({sx:.12})) / ({denom:.12})"
    ))
    .unwrap();
    model.add_formula_constraint("g1", e1, vec![px], 1.0).unwrap();
    model
        .add_formula_constraint("g2", e2, vec![px, py], 1.0)
        .unwrap();
    model
}

fn quad_form_2d(x: f64, y: f64, mu_x: f64, mu_y: f64, sx: f64, sy: f64, rho: f64) -> f64 {
    let u = (x - mu_x) / sx;
    let v = (y - mu_y) / sy;
    (u * u - 2.0 * rho * u * v + v * v) / (1.0 - rho * rho)
}

// ============================================================================
// 1. Exact Analytic 2D Correlated Gaussian Ellipse Verification
// ============================================================================

#[test]
fn analytic_2d_correlated_gaussian_all_modes_exact() {
    let (mu_x, mu_y) = (1.25, 0.85);
    let (sx, sy, rho) = (0.40, 0.30, -0.60);
    let model = build_exact_gaussian_2d(mu_x, mu_y, sx, sy, rho, ((-3.0, 5.0), (-3.0, 5.0)));

    // 1a. None (global best fit)
    let res_none = multi_dim_fit(&model, &MultiDimOptions::default(), &quiet).unwrap();
    assert_eq!(res_none.poi_names, vec!["x", "y"]);
    assert_eq!(res_none.points.len(), 1);
    assert!((res_none.best_poi_values[0] - mu_x).abs() < 1e-9);
    assert!((res_none.best_poi_values[1] - mu_y).abs() < 1e-9);
    assert_eq!(res_none.points[0].quantile_expected, -1.0);
    assert_eq!(res_none.points[0].delta_nll, 0.0);

    // 1b. Singles (1-sigma = 0.5 vs Combine robustFit = 0.4944732407, plus 95% CL)
    let res_singles = multi_dim_fit(
        &model,
        &MultiDimOptions {
            algo: MultiDimAlgo::Singles,
            do_95: true,
            ..MultiDimOptions::default()
        },
        &quiet,
    )
    .unwrap();
    assert_eq!(res_singles.singles_intervals.len(), 2);
    let ix = &res_singles.singles_intervals[0];
    let iy = &res_singles.singles_intervals[1];
    assert!((ix.err_lo_68 - sx).abs() < 1e-6);
    assert!((ix.err_hi_68 - sx).abs() < 1e-6);
    assert!((iy.err_lo_68 - sy).abs() < 1e-6);
    assert!((iy.err_hi_68 - sy).abs() < 1e-6);
    let z95 = chi2_quantile(0.95, 1).unwrap().sqrt();
    let (lx95, hx95) = ix.interval_95.unwrap();
    assert!((mu_x - lx95 - z95 * sx).abs() < 1e-5);
    assert!((hx95 - mu_x - z95 * sx).abs() < 1e-5);

    // Combine exact 68.00% CL mode (`DELTA_NLL_68_COMBINE`)
    let res_rob = multi_dim_fit(
        &model,
        &MultiDimOptions {
            algo: MultiDimAlgo::Singles,
            robust_fit: true,
            ..MultiDimOptions::default()
        },
        &quiet,
    )
    .unwrap();
    let scale_68 = (2.0 * DELTA_NLL_68_COMBINE).sqrt();
    assert!((res_rob.singles_intervals[0].err_lo_68 - scale_68 * sx).abs() < 1e-6);
    assert!((res_rob.singles_intervals[1].err_hi_68 - scale_68 * sy).abs() < 1e-6);

    // 1c. -P x with float_other_pois = false (y frozen at 0.0) vs true (y profiled)
    // Conditional distribution of x | y=0:
    //   mean = mu_x + rho * (sx / sy) * (0 - mu_y), sigma = sx * sqrt(1 - rho^2)
    let cond_mean = mu_x + rho * (sx / sy) * (0.0 - mu_y);
    let cond_sigma = sx * (1.0 - rho * rho).sqrt();
    let res_f0 = multi_dim_fit(
        &model,
        &MultiDimOptions {
            algo: MultiDimAlgo::Singles,
            parameters: vec!["x".into()],
            float_other_pois: false,
            ..MultiDimOptions::default()
        },
        &quiet,
    )
    .unwrap();
    assert_eq!(res_f0.n_other_floating_pois, 0);
    assert!((res_f0.singles_intervals[0].best - cond_mean).abs() < 1e-7);
    assert!((res_f0.singles_intervals[0].err_lo_68 - cond_sigma).abs() < 1e-6);
    assert!((res_f0.singles_intervals[0].err_hi_68 - cond_sigma).abs() < 1e-6);

    let res_f1 = multi_dim_fit(
        &model,
        &MultiDimOptions {
            algo: MultiDimAlgo::Singles,
            parameters: vec!["x".into()],
            float_other_pois: true,
            ..MultiDimOptions::default()
        },
        &quiet,
    )
    .unwrap();
    assert_eq!(res_f1.n_other_floating_pois, 1);
    assert!((res_f1.singles_intervals[0].best - mu_x).abs() < 1e-7);
    assert!((res_f1.singles_intervals[0].err_lo_68 - sx).abs() < 1e-6);

    // 1d. Cross at 68% (1-sigma 2D -> 2*dNLL = 2.295749) and 95% (5.991465)
    for (cl, expected_2dnll) in [(CL_1SIGMA, TWO_DELTA_NLL_2D_68), (0.95, TWO_DELTA_NLL_2D_95)] {
        // Default `include_diagonal_rays = false` (TOY-19): best fit + 4 axis-aligned extrema = 5 points.
        let res_cross_axis = multi_dim_fit(
            &model,
            &MultiDimOptions {
                algo: MultiDimAlgo::Cross,
                cl,
                ..MultiDimOptions::default()
            },
            &quiet,
        )
        .unwrap();
        assert_eq!(res_cross_axis.points.len(), 5);

        // Opt-in `include_diagonal_rays = true`: best fit + 4 axis-aligned extrema + 4 diagonal crossings = 9 points.
        let res_cross = multi_dim_fit(
            &model,
            &MultiDimOptions {
                algo: MultiDimAlgo::Cross,
                cl,
                include_diagonal_rays: true,
                ..MultiDimOptions::default()
            },
            &quiet,
        )
        .unwrap();
        assert_eq!(res_cross.points.len(), 9);
        let r_scale = expected_2dnll.sqrt();
        // Axis extrema: points[1] = x_min, points[2] = x_max, points[3] = y_min, points[4] = y_max
        assert!((res_cross.points[1].poi_values[0] - (mu_x - r_scale * sx)).abs() < 1e-5);
        assert!((res_cross.points[1].poi_values[1] - (mu_y - rho * r_scale * sy)).abs() < 1e-5);
        assert!((res_cross.points[2].poi_values[0] - (mu_x + r_scale * sx)).abs() < 1e-5);
        assert!((res_cross.points[2].poi_values[1] - (mu_y + rho * r_scale * sy)).abs() < 1e-5);
        assert!((res_cross.points[3].poi_values[1] - (mu_y - r_scale * sy)).abs() < 1e-5);
        assert!((res_cross.points[4].poi_values[1] - (mu_y + r_scale * sy)).abs() < 1e-5);
        // Every single boundary point (axis + diagonal) lies strictly on the exact chi2_2 ellipse
        for pt in &res_cross.points[1..] {
            let q_exact = quad_form_2d(
                pt.poi_values[0],
                pt.poi_values[1],
                mu_x,
                mu_y,
                sx,
                sy,
                rho,
            );
            assert!(
                (q_exact - expected_2dnll).abs() < 1e-4,
                "cl={cl}: point {:?} had exact 2*dNLL={q_exact}, expected {expected_2dnll}",
                pt.poi_values
            );
            assert!((2.0 * pt.delta_nll - expected_2dnll).abs() < 1e-4);
            assert!((pt.quantile_expected - (1.0 - cl)).abs() < 1e-6);
        }
    }

    // 1e. Contour2D default 68% (2.2957) & 95% (5.9915): every contour vertex lies on exact ellipse!
    let res_c2d = multi_dim_fit(
        &model,
        &MultiDimOptions {
            algo: MultiDimAlgo::Contour2D,
            contour_grid_points: Some(25),
            contour_radial_rays: 72,
            ..MultiDimOptions::default()
        },
        &quiet,
    )
    .unwrap();
    assert_eq!(res_c2d.contours.len(), 2);
    assert!((res_c2d.contours[0].level - TWO_DELTA_NLL_2D_68).abs() < 1e-6);
    assert!((res_c2d.contours[1].level - TWO_DELTA_NLL_2D_95).abs() < 1e-6);
    for lv in &res_c2d.contours {
        assert_eq!(lv.loops.len(), 1);
        assert_eq!(lv.radial_points.len(), 72);
        // Closed loop
        assert_eq!(lv.loops[0].first(), lv.loops[0].last());
        for &(x, y) in &lv.loops[0] {
            let q_exact = quad_form_2d(x, y, mu_x, mu_y, sx, sy, rho);
            assert!(
                (q_exact - lv.level).abs() < 1e-4,
                "{}: vertex ({x}, {y}) has exact 2*dNLL={q_exact}, expected {}",
                lv.label,
                lv.level
            );
        }
    }

    // 1f. Fixed at SM (1.0, 1.0)
    let res_fixed = multi_dim_fit(
        &model,
        &MultiDimOptions {
            algo: MultiDimAlgo::Fixed,
            fixed_point: vec![("x".into(), 1.0), ("y".into(), 1.0)],
            ..MultiDimOptions::default()
        },
        &quiet,
    )
    .unwrap();
    let expected_q = quad_form_2d(1.0, 1.0, mu_x, mu_y, sx, sy, rho);
    assert!((2.0 * res_fixed.points[1].delta_nll - expected_q).abs() < 1e-9);
    assert!((res_fixed.points[1].quantile_expected - (-0.5 * expected_q).exp()).abs() < 1e-9);
}

// ============================================================================
// 2. Live CMS Combine Oracle Parity Tests (2-Channel & 3-Channel 2-POI Cards)
// ============================================================================

#[test]
fn combine_oracle_2ch_2poi_full_parity() {
    let model = build_2poi_model(CARD_2CH_2POI);

    // Oracle from `cascades-combine` (CMSSW_14_1_0_pre4, multiSignalModel):
    //   none: r1 = 1.107231 (exact 31/28 = 1.107143), r2 = 1.178499 (exact 33/28 = 1.178571)
    let res_none = multi_dim_fit(&model, &MultiDimOptions::default(), &quiet).unwrap();
    assert!((res_none.best_poi_values[0] - 31.0 / 28.0).abs() < 2e-4);
    assert!((res_none.best_poi_values[1] - 33.0 / 28.0).abs() < 2e-4);
    assert!((res_none.best_poi_values[0] - 1.107231).abs() < 3e-4);
    assert!((res_none.best_poi_values[1] - 1.178499).abs() < 3e-4);
    // And with tight tolerance (1e-12), Newton hits exact analytic 31/28 & 33/28 to < 1e-7!
    let res_tight = multi_dim_fit(
        &model,
        &MultiDimOptions {
            tolerance: 1e-12,
            ..MultiDimOptions::default()
        },
        &quiet,
    )
    .unwrap();
    assert!((res_tight.best_poi_values[0] - 31.0 / 28.0).abs() < 1e-6);
    assert!((res_tight.best_poi_values[1] - 33.0 / 28.0).abs() < 1e-6);

    // singles --robustFit 1 (Combine: r1 [0.529614, 1.755391], r2 [0.684689, 1.724250])
    let res_s = multi_dim_fit(
        &model,
        &MultiDimOptions {
            algo: MultiDimAlgo::Singles,
            robust_fit: true,
            ..MultiDimOptions::default()
        },
        &quiet,
    )
    .unwrap();
    assert!((res_s.singles_intervals[0].lo_68 - 0.529614).abs() < 1e-3);
    assert!((res_s.singles_intervals[0].hi_68 - 1.755391).abs() < 1e-3);
    assert!((res_s.singles_intervals[1].lo_68 - 0.684689).abs() < 1e-3);
    assert!((res_s.singles_intervals[1].hi_68 - 1.724250).abs() < 1e-3);

    // -P r1 --floatOtherPOIs 0 vs 1 (Combine: 1.181173 [0.633952, 1.796527] vs 1.107231 [0.529927, 1.755426])
    let res_f0 = multi_dim_fit(
        &model,
        &MultiDimOptions {
            algo: MultiDimAlgo::Singles,
            parameters: vec!["r1".into()],
            float_other_pois: false,
            robust_fit: true,
            ..MultiDimOptions::default()
        },
        &quiet,
    )
    .unwrap();
    assert!((res_f0.singles_intervals[0].best - 1.181173).abs() < 1e-3);
    assert!((res_f0.singles_intervals[0].lo_68 - 0.633952).abs() < 2e-3);
    assert!((res_f0.singles_intervals[0].hi_68 - 1.796527).abs() < 2e-3);

    let res_f1 = multi_dim_fit(
        &model,
        &MultiDimOptions {
            algo: MultiDimAlgo::Singles,
            parameters: vec!["r1".into()],
            float_other_pois: true,
            robust_fit: true,
            ..MultiDimOptions::default()
        },
        &quiet,
    )
    .unwrap();
    assert!((res_f1.singles_intervals[0].best - 1.107231).abs() < 1e-3);
    assert!((res_f1.singles_intervals[0].lo_68 - 0.529614).abs() < 1e-3);
    assert!((res_f1.singles_intervals[0].hi_68 - 1.755391).abs() < 1e-3);

    // fixed r1=1.0, r2=1.0 (Combine: deltaNLL = 0.110727, quantileExpected = 0.895183)
    let res_fix = multi_dim_fit(
        &model,
        &MultiDimOptions {
            algo: MultiDimAlgo::Fixed,
            fixed_point: vec![("r1".into(), 1.0), ("r2".into(), 1.0)],
            ..MultiDimOptions::default()
        },
        &quiet,
    )
    .unwrap();
    assert!((res_fix.points[1].delta_nll - 0.110727).abs() < 5e-4);
    assert!((res_fix.points[1].quantile_expected - 0.895183).abs() < 5e-4);

    // cross --cl 0.68 (Combine doBox 4 points)
    let res_cross = multi_dim_fit(
        &model,
        &MultiDimOptions {
            algo: MultiDimAlgo::Cross,
            cl: 0.68,
            ..MultiDimOptions::default()
        },
        &quiet,
    )
    .unwrap();
    let expected_box = [
        (0.252075, 1.474368),
        (2.124253, 0.921881),
        (1.439201, 0.446205),
        (0.792166, 2.028756),
    ];
    for (i, &(er1, er2)) in expected_box.iter().enumerate() {
        let pt = &res_cross.points[1 + i];
        assert!(
            (pt.poi_values[0] - er1).abs() < 2e-3 && (pt.poi_values[1] - er2).abs() < 2e-3,
            "cross box[{i}]: got {:?}, Combine oracle ({er1}, {er2})",
            pt.poi_values
        );
    }

    // impact -P lumi --robustFit 1 (Combine: lumi [-0.994345, +0.994488], r1 [1.221964, 0.998142], r2 [1.307818, 1.055225])
    let res_imp = multi_dim_fit(
        &model,
        &MultiDimOptions {
            algo: MultiDimAlgo::Impact("lumi".into()),
            robust_fit: true,
            ..MultiDimOptions::default()
        },
        &quiet,
    )
    .unwrap();
    let imp = res_imp.impact.as_ref().unwrap();
    assert!((imp.nuisance_fit[0] - (-0.994345)).abs() < 2e-3);
    assert!((imp.nuisance_fit[2] - 0.994488).abs() < 2e-3);
    assert!((imp.poi_impacts[0].at_lo - 1.221964).abs() < 2e-3);
    assert!((imp.poi_impacts[0].at_hi - 0.998142).abs() < 2e-3);
    assert!((imp.poi_impacts[1].at_lo - 1.307818).abs() < 2e-3);
    assert!((imp.poi_impacts[1].at_hi - 1.055225).abs() < 2e-3);

    // 2D 5x5 grid (--points 25 --alignEdges 1) + --fastScan vs live Combine oracle
    let combine_grid_dnll: [f64; 25] = [
        8.000147, 2.204440, 3.300588, 8.165924, 15.266212, // r1 = 0.00
        3.517867, 0.052344, 3.102304, 9.461089, 17.682877, // r1 = 1.25
        3.927143, 2.341893, 6.560596, 13.697050, 22.461012, // r1 = 2.50
        6.847070, 6.677676, 11.653154, 19.241875, 28.293919, // r1 = 3.75
        11.045317, 11.970403, 17.484814, 25.367228, 34.586422, // r1 = 5.00
    ];
    let combine_fast_dnll: [f64; 25] = [
        13.440755, 2.968291, 3.382489, 9.205526, 18.329470, // r1 = 0.00
        4.495619, 0.074742, 4.044115, 12.326096, 23.284607, // r1 = 1.25
        4.052090, 3.228056, 9.329398, 19.120316, 31.237146, // r1 = 2.50
        7.809082, 9.565535, 17.199465, 28.076382, 41.032017, // r1 = 3.75
        14.140630, 17.903652, 26.739916, 38.468155, 52.081440, // r1 = 5.00
    ];

    let res_grid = multi_dim_fit(
        &model,
        &MultiDimOptions {
            algo: MultiDimAlgo::Grid,
            points: 25,
            align_edges: true,
            ..MultiDimOptions::default()
        },
        &quiet,
    )
    .unwrap();
    let res_fast = multi_dim_fit(
        &model,
        &MultiDimOptions {
            algo: MultiDimAlgo::Grid,
            points: 25,
            align_edges: true,
            fast_scan: true,
            ..MultiDimOptions::default()
        },
        &quiet,
    )
    .unwrap();

    assert_eq!(res_grid.points.len(), 26);
    assert_eq!(res_fast.points.len(), 26);
    for i in 0..25 {
        let gp = &res_grid.points[1 + i];
        let fp = &res_fast.points[1 + i];
        assert!(gp.converged && fp.converged);
        assert!(
            (gp.delta_nll - combine_grid_dnll[i]).abs() < 2e-3,
            "grid[{i}] ({:?}): got {}, Combine {}",
            gp.poi_values,
            gp.delta_nll,
            combine_grid_dnll[i]
        );
        assert!(
            (fp.delta_nll - combine_fast_dnll[i]).abs() < 2e-2,
            "fast[{i}] ({:?}): got {}, Combine {}",
            fp.poi_values,
            fp.delta_nll,
            combine_fast_dnll[i]
        );
        // Holding nuisances fixed (fastScan) can never achieve a lower NLL than profiling them!
        assert!(
            fp.delta_nll + 1e-8 >= gp.delta_nll,
            "fastScan deltaNLL {} < profiled {} at {:?}",
            fp.delta_nll,
            gp.delta_nll,
            gp.poi_values
        );
    }
}

#[test]
fn combine_oracle_3ch_2poi_pulled_nuisances_parity() {
    let model = build_2poi_model(CARD_3CH_2POI);

    // Live Combine oracle on overconstrained 3-channel card (`bkg_syst` pulled to +0.525162):
    //   none: r1 = 1.253605, r2 = 1.395747
    let res_none = multi_dim_fit(&model, &MultiDimOptions::default(), &quiet).unwrap();
    assert!((res_none.best_poi_values[0] - 1.253605).abs() < 2e-4);
    assert!((res_none.best_poi_values[1] - 1.395747).abs() < 2e-4);

    // singles --robustFit 1
    let res_s = multi_dim_fit(
        &model,
        &MultiDimOptions {
            algo: MultiDimAlgo::Singles,
            robust_fit: true,
            ..MultiDimOptions::default()
        },
        &quiet,
    )
    .unwrap();
    assert!((res_s.singles_intervals[0].lo_68 - 0.660896).abs() < 1e-3);
    assert!((res_s.singles_intervals[0].hi_68 - 1.921849).abs() < 1e-3);
    assert!((res_s.singles_intervals[1].lo_68 - 0.885079).abs() < 1e-3);
    assert!((res_s.singles_intervals[1].hi_68 - 1.958603).abs() < 1e-3);

    // -P r1 --floatOtherPOIs 0 (Combine: 1.447428 [0.894011, 2.078167])
    let res_f0 = multi_dim_fit(
        &model,
        &MultiDimOptions {
            algo: MultiDimAlgo::Singles,
            parameters: vec!["r1".into()],
            float_other_pois: false,
            robust_fit: true,
            ..MultiDimOptions::default()
        },
        &quiet,
    )
    .unwrap();
    assert!((res_f0.singles_intervals[0].best - 1.447428).abs() < 1e-3);
    assert!((res_f0.singles_intervals[0].lo_68 - 0.894011).abs() < 1e-3);
    assert!((res_f0.singles_intervals[0].hi_68 - 2.078167).abs() < 1e-3);

    // fixed (1, 1) (Combine: deltaNLL = 0.605806, quantileExpected = 0.545634)
    let res_fix = multi_dim_fit(
        &model,
        &MultiDimOptions {
            algo: MultiDimAlgo::Fixed,
            fixed_point: vec![("r1".into(), 1.0), ("r2".into(), 1.0)],
            ..MultiDimOptions::default()
        },
        &quiet,
    )
    .unwrap();
    assert!((res_fix.points[1].delta_nll - 0.605806).abs() < 5e-4);
    assert!((res_fix.points[1].quantile_expected - 0.545634).abs() < 5e-4);

    // cross --cl 0.68 (Combine doBox 4 points)
    let res_cross = multi_dim_fit(
        &model,
        &MultiDimOptions {
            algo: MultiDimAlgo::Cross,
            cl: 0.68,
            ..MultiDimOptions::default()
        },
        &quiet,
    )
    .unwrap();
    let expected_box = [
        (0.379469, 1.754639),
        (2.303471, 1.100620),
        (1.650728, 0.639920),
        (0.890199, 2.272311),
    ];
    for (i, &(er1, er2)) in expected_box.iter().enumerate() {
        let pt = &res_cross.points[1 + i];
        assert!(
            (pt.poi_values[0] - er1).abs() < 2e-3 && (pt.poi_values[1] - er2).abs() < 2e-3,
            "3ch cross box[{i}]: got {:?}, Combine oracle ({er1}, {er2})",
            pt.poi_values
        );
    }

    // impact -P bkg_syst --robustFit 1 (Combine: bkg_syst 0.525162 [-0.106033, 1.147247])
    let res_imp = multi_dim_fit(
        &model,
        &MultiDimOptions {
            algo: MultiDimAlgo::Impact("bkg_syst".into()),
            robust_fit: true,
            ..MultiDimOptions::default()
        },
        &quiet,
    )
    .unwrap();
    let imp = res_imp.impact.as_ref().unwrap();
    assert!((imp.nuisance_fit[1] - 0.525162).abs() < 1e-3);
    assert!((imp.nuisance_fit[0] - (-0.106033)).abs() < 2e-3);
    assert!((imp.nuisance_fit[2] - 1.147247).abs() < 2e-3);
    assert!((imp.poi_impacts[0].at_lo - 1.347033).abs() < 2e-3);
    assert!((imp.poi_impacts[0].at_hi - 1.159108).abs() < 2e-3);
    assert!((imp.poi_impacts[1].at_lo - 1.430207).abs() < 2e-3);
    assert!((imp.poi_impacts[1].at_hi - 1.364187).abs() < 2e-3);

    // 3x3 profiled grid & fastScan parity (nuisances genuinely pulled!)
    let combine_grid_3x3 = [
        13.188176, 2.978122, 13.312388, 4.620011, 4.983541, 19.715445, 10.407341, 15.140938,
        31.187702,
    ];
    let combine_fast_3x3 = [
        17.142931, 3.031122, 15.541933, 4.743873, 6.806265, 26.882160, 12.828263, 22.892273,
        46.860912,
    ];
    let res_g = multi_dim_fit(
        &model,
        &MultiDimOptions {
            algo: MultiDimAlgo::Grid,
            points: 9,
            align_edges: true,
            ..MultiDimOptions::default()
        },
        &quiet,
    )
    .unwrap();
    let res_f = multi_dim_fit(
        &model,
        &MultiDimOptions {
            algo: MultiDimAlgo::Grid,
            points: 9,
            align_edges: true,
            fast_scan: true,
            ..MultiDimOptions::default()
        },
        &quiet,
    )
    .unwrap();
    for i in 0..9 {
        assert!(
            (res_g.points[1 + i].delta_nll - combine_grid_3x3[i]).abs() < 2e-3,
            "3ch grid[{i}]: got {}, Combine {}",
            res_g.points[1 + i].delta_nll,
            combine_grid_3x3[i]
        );
        assert!(
            (res_f.points[1 + i].delta_nll - combine_fast_3x3[i]).abs() < 5e-3,
            "3ch fast[{i}]: got {}, Combine {}",
            res_f.points[1 + i].delta_nll,
            combine_fast_3x3[i]
        );
    }
}

// ============================================================================
// 3. Grid Slicing, Spacing, 3D Grid, Random/LHS, FromFile, Mus, AutoBounds,
//    Deeper Minimum Re-Zeroing, Tracking, JSON & Table Output
// ============================================================================

#[test]
fn grid_1d_3d_slicing_align_edges_and_square_dist_step() {
    let model = build_2poi_model(CARD_3CH_2POI);

    // 1D grid with cell-centering (align_edges=false) vs edge-aligned vs squareDistPoiStep
    let g_center = multi_dim_fit(
        &model,
        &MultiDimOptions {
            algo: MultiDimAlgo::Grid,
            parameters: vec!["r1".into()],
            float_other_pois: true,
            points: 5,
            align_edges: false,
            ..MultiDimOptions::default()
        },
        &quiet,
    )
    .unwrap();
    assert_eq!(g_center.points.len(), 6);
    assert!((g_center.points[1].poi_values[0] - 0.5).abs() < 1e-12);
    assert!((g_center.points[5].poi_values[0] - 4.5).abs() < 1e-12);

    let g_sq = multi_dim_fit(
        &model,
        &MultiDimOptions {
            algo: MultiDimAlgo::Grid,
            parameters: vec!["r1".into()],
            float_other_pois: true,
            points: 11,
            align_edges: true,
            square_dist_poi_step: true,
            ..MultiDimOptions::default()
        },
        &quiet,
    )
    .unwrap();
    let xs: Vec<f64> = g_sq.points[1..].iter().map(|p| p.poi_values[0]).collect();
    assert!((xs[0] - 0.0).abs() < 1e-12);
    assert!((xs[5] - 2.5).abs() < 1e-12);
    assert!((xs[10] - 5.0).abs() < 1e-12);
    // Midpoint spacing must be strictly tighter than edge spacing under squareDistPoiStep
    let edge_step = xs[1] - xs[0];
    let mid_step = xs[6] - xs[5];
    assert!(
        mid_step < edge_step,
        "expected denser steps near midpoint ({mid_step}) than near edges ({edge_step})"
    );

    // 2D rectangular grid_points = [3, 4] stitched from two first_point/last_point slices
    let full = multi_dim_fit(
        &model,
        &MultiDimOptions {
            algo: MultiDimAlgo::Grid,
            grid_points: vec![3, 4],
            align_edges: true,
            ..MultiDimOptions::default()
        },
        &quiet,
    )
    .unwrap();
    let slice_a = multi_dim_fit(
        &model,
        &MultiDimOptions {
            algo: MultiDimAlgo::Grid,
            grid_points: vec![3, 4],
            align_edges: true,
            first_point: Some(0),
            last_point: Some(5),
            ..MultiDimOptions::default()
        },
        &quiet,
    )
    .unwrap();
    let slice_b = multi_dim_fit(
        &model,
        &MultiDimOptions {
            algo: MultiDimAlgo::Grid,
            grid_points: vec![3, 4],
            align_edges: true,
            first_point: Some(6),
            last_point: Some(11),
            ..MultiDimOptions::default()
        },
        &quiet,
    )
    .unwrap();
    assert!(full.grid.as_ref().unwrap().complete);
    assert!(!slice_a.grid.as_ref().unwrap().complete);
    let stitched: Vec<_> = slice_a.points[1..]
        .iter()
        .chain(&slice_b.points[1..])
        .collect();
    assert_eq!(stitched.len(), 12);
    for (a, b) in full.points[1..].iter().zip(&stitched) {
        assert_eq!(a.poi_values, b.poi_values);
        assert!((a.delta_nll - b.delta_nll).abs() < 1e-10);
    }

    // 3D grid across 3 simultaneous POIs (r1, r2, plus promoted lumi)
    let mut m3 = model.clone();
    let lumi_idx = m3.index("lumi");
    let r1_idx = m3.index("r1");
    let r2_idx = m3.index("r2");
    m3.bounds[lumi_idx] = (-2.0, 2.0);
    m3.redefine_pois(vec![r1_idx, r2_idx, lumi_idx]).unwrap();
    let g3 = multi_dim_fit(
        &m3,
        &MultiDimOptions {
            algo: MultiDimAlgo::Grid,
            grid_points: vec![2, 2, 2],
            align_edges: true,
            ..MultiDimOptions::default()
        },
        &quiet,
    )
    .unwrap();
    assert_eq!(g3.poi_names.len(), 3);
    assert_eq!(g3.ndof(), 3);
    assert_eq!(g3.points.len(), 1 + 8);
    for pt in &g3.points[1..] {
        assert_eq!(pt.poi_values.len(), 3);
        let expected_p = chi2_pvalue(2.0 * pt.delta_nll, 3);
        assert!((pt.quantile_expected - expected_p).abs() < 1e-10);
    }
}

#[test]
fn random_uniform_and_lhs_fromfile_and_mus_summary() {
    let model = build_2poi_model(CARD_3CH_2POI);

    // Random uniform determinism
    let opts_r = MultiDimOptions {
        algo: MultiDimAlgo::Random,
        points: 16,
        seed: 4242,
        ..MultiDimOptions::default()
    };
    let r1 = multi_dim_fit(&model, &opts_r, &quiet).unwrap();
    let r2 = multi_dim_fit(&model, &opts_r, &quiet).unwrap();
    assert_eq!(r1.points.len(), 17);
    assert_eq!(r1.points, r2.points);

    // Random Latin Hypercube: exactly 1 sample per stratum along each dimension!
    let r_lhs = multi_dim_fit(
        &model,
        &MultiDimOptions {
            algo: MultiDimAlgo::Random,
            points: 10,
            seed: 99,
            latin_hypercube: true,
            ..MultiDimOptions::default()
        },
        &quiet,
    )
    .unwrap();
    assert_eq!(r_lhs.points.len(), 11);
    for dim in 0..2 {
        let mut strata: Vec<usize> = r_lhs.points[1..]
            .iter()
            .map(|p| ((p.poi_values[dim] / 5.0) * 10.0).floor().min(9.0) as usize)
            .collect();
        strata.sort_unstable();
        assert_eq!(strata, (0..10).collect::<Vec<_>>());
    }

    // FromFile CSV parsing + evaluation matches Fixed identically
    let csv = "\
# Evaluate SM and two shifted points
r1, r2
1.0, 1.0
1.25, 1.40
2.0, 0.5
";
    let parsed = parse_points_csv(csv).unwrap();
    let res_ff = multi_dim_fit(
        &model,
        &MultiDimOptions {
            algo: MultiDimAlgo::FromFile(parsed),
            track_parameters: vec!["bkg_syst".into(), "lumi".into()],
            track_errors: vec!["bkg_syst".into()],
            ..MultiDimOptions::default()
        },
        &quiet,
    )
    .unwrap();
    assert_eq!(res_ff.points.len(), 4);
    assert!((res_ff.points[1].delta_nll - 0.605806).abs() < 5e-4);
    for pt in &res_ff.points {
        assert_eq!(pt.tracked_params.len(), 2);
        assert_eq!(pt.tracked_errors.len(), 1);
        assert!(pt.tracked_params[0].1.is_finite());
        assert!(pt.tracked_errors[0].1.is_finite() && pt.tracked_errors[0].1 > 0.0);
    }

    // Mus mode + JSON & Table formatting
    let res_mus = multi_dim_fit(
        &model,
        &MultiDimOptions {
            algo: MultiDimAlgo::Mus,
            do_95: true,
            ..MultiDimOptions::default()
        },
        &quiet,
    )
    .unwrap();
    assert_eq!(res_mus.singles_intervals.len(), 2);
    let json = res_mus.to_json();
    assert_eq!(json["algo"], "mus");
    assert_eq!(json["poi_names"].as_array().unwrap().len(), 2);
    assert_eq!(json["singles_intervals"].as_array().unwrap().len(), 2);
    let tbl = res_mus.table();
    assert!(tbl.contains("MultiDimFit (mus"));
    assert!(tbl.contains("r1"));
    assert!(tbl.contains("r2"));
}

#[test]
fn auto_bounds_expansion_and_deeper_minimum_rezeroing() {
    // 1. AutoMaxPOIs expands tight upper bound [0, 0.8] to recover true MLE (~1.25, ~1.40)
    let mut tight = build_2poi_model(CARD_3CH_2POI);
    let k1 = tight.index("r1");
    let k2 = tight.index("r2");
    tight.bounds[k1] = (0.0, 0.8);
    tight.bounds[k2] = (0.0, 0.8);
    tight.initial[k1] = 0.5;
    tight.initial[k2] = 0.5;

    let res_auto = multi_dim_fit(
        &tight,
        &MultiDimOptions {
            algo: MultiDimAlgo::None,
            auto_max_pois: vec!["*".into()],
            ..MultiDimOptions::default()
        },
        &quiet,
    )
    .unwrap();
    assert!((res_auto.best_poi_values[0] - 1.253605).abs() < 1e-3);
    assert!((res_auto.best_poi_values[1] - 1.395747).abs() < 1e-3);
    assert!(
        res_auto.warnings.iter().any(|w| w.contains("auto-expanded")),
        "expected auto-expanded warning, got {:?}",
        res_auto.warnings
    );

    // 2. Deeper minimum discovery during scan (via skip_initial_fit far from minimum):
    //    must warn, update best_nll & points[0], and re-zero all delta_nll >= 0!
    let mut bad_start = build_2poi_model(CARD_3CH_2POI);
    bad_start.initial[k1] = 4.5;
    bad_start.initial[k2] = 4.5;
    let res_deep = multi_dim_fit(
        &bad_start,
        &MultiDimOptions {
            algo: MultiDimAlgo::Grid,
            grid_points: vec![5, 5],
            align_edges: true,
            skip_initial_fit: true,
            ..MultiDimOptions::default()
        },
        &quiet,
    )
    .unwrap();
    assert!(
        res_deep
            .warnings
            .iter()
            .any(|w| w.contains("deeper minimum")),
        "expected deeper-minimum warning, got {:?}",
        res_deep.warnings
    );
    assert_eq!(res_deep.points[0].delta_nll, 0.0);
    assert_eq!(res_deep.points[0].quantile_expected, -1.0);
    for pt in &res_deep.points {
        assert!(
            pt.delta_nll >= 0.0,
            "found negative delta_nll={} after deeper-min update",
            pt.delta_nll
        );
    }
    // Updated minimum must be near (1.25, 1.25) on the 5x5 grid
    assert!((res_deep.best_poi_values[0] - 1.25).abs() < 1e-9);
    assert!((res_deep.best_poi_values[1] - 1.25).abs() < 1e-9);
}

#[test]
fn edge_cases_boundary_clipped_contour_infinite_bounds_ndof3_bb_fastscan_and_errors() {
    // 1. Boundary-clipped 2D contour (best fit at x=0.15 with x >= 0.0 physical boundary!)
    let clipped_model =
        build_exact_gaussian_2d(0.15, 1.0, 0.45, 0.35, -0.4, ((0.0, 4.0), (-2.0, 4.0)));
    let res_clip = multi_dim_fit(
        &clipped_model,
        &MultiDimOptions {
            algo: MultiDimAlgo::Contour2D,
            contour_grid_points: Some(25),
            contour_radial_rays: 32,
            ..MultiDimOptions::default()
        },
        &quiet,
    )
    .unwrap();
    assert_eq!(res_clip.contours.len(), 2);
    assert!(!res_clip.contours[0].loops.is_empty());
    assert!(!res_clip.contours[1].loops.is_empty());
    // Every vertex must respect x >= 0.0
    for lv in &res_clip.contours {
        for poly in &lv.loops {
            for &(x, _) in poly {
                assert!(x >= -1e-9, "contour vertex crossed lower bound: x={x}");
            }
        }
    }

    // 2. Contour2D on unbounded (infinite) POI bounds: auto-derives finite box via doBox!
    let inf_model = build_exact_gaussian_2d(
        -0.5,
        2.0,
        0.3,
        0.5,
        0.5,
        (
            (f64::NEG_INFINITY, f64::INFINITY),
            (f64::NEG_INFINITY, f64::INFINITY),
        ),
    );
    let res_inf = multi_dim_fit(
        &inf_model,
        &MultiDimOptions {
            algo: MultiDimAlgo::Contour2D,
            contour_grid_points: Some(19),
            contour_radial_rays: 24,
            ..MultiDimOptions::default()
        },
        &quiet,
    )
    .unwrap();
    assert_eq!(res_inf.contours.len(), 2);
    assert_eq!(res_inf.contours[0].radial_points.len(), 24);
    for &(x, y) in &res_inf.contours[0].loops[0] {
        let q = quad_form_2d(x, y, -0.5, 2.0, 0.3, 0.5, 0.5);
        assert!((q - TWO_DELTA_NLL_2D_68).abs() < 1e-4);
    }

    // 3. 3-POI model scanning 2 POIs with float_other_pois=true -> ndof = 2 + 1 = 3 (Combine parity!)
    let mut m3 = build_2poi_model(CARD_3CH_2POI);
    let lumi = m3.index("lumi");
    let r1 = m3.index("r1");
    let r2 = m3.index("r2");
    m3.bounds[lumi] = (-3.0, 3.0);
    m3.redefine_pois(vec![r1, r2, lumi]).unwrap();
    let res_ndof3 = multi_dim_fit(
        &m3,
        &MultiDimOptions {
            algo: MultiDimAlgo::Cross,
            parameters: vec!["r1".into(), "r2".into()],
            float_other_pois: true,
            cl: 0.68,
            ..MultiDimOptions::default()
        },
        &quiet,
    )
    .unwrap();
    assert_eq!(res_ndof3.ndof(), 3);
    assert_eq!(res_ndof3.n_other_floating_pois, 1);
    let target_chi2_3 = chi2_quantile(0.68, 3).unwrap();
    // All non-bound-clipped crossings hit 2*dNLL = chi2_3^{-1}(0.68) ~ 3.5059!
    for pt in &res_ndof3.points[1..] {
        if (pt.quantile_expected - 0.32).abs() < 1e-6 {
            assert!(
                (2.0 * pt.delta_nll - target_chi2_3).abs() < 2e-3,
                "ndof=3 cross point {:?}: 2*dNLL={} vs chi2_3(0.68)={}",
                pt.poi_values,
                2.0 * pt.delta_nll,
                target_chi2_3
            );
        }
    }

    // 4. fast_scan with active autoMCStats (Barlow-Beeston-lite) freezes BB bins at global best fit
    let mut bb_model = build_2poi_model(CARD_3CH_2POI);
    bb_model.bb = vec![true, true, true];
    bb_model.rel_err = vec![0.08; bb_model.cells.len()];
    let res_bb_prof = multi_dim_fit(
        &bb_model,
        &MultiDimOptions {
            algo: MultiDimAlgo::Fixed,
            fixed_point: vec![("r1".into(), 2.5), ("r2".into(), 2.5)],
            ..MultiDimOptions::default()
        },
        &quiet,
    )
    .unwrap();
    let res_bb_fast = multi_dim_fit(
        &bb_model,
        &MultiDimOptions {
            algo: MultiDimAlgo::Fixed,
            fixed_point: vec![("r1".into(), 2.5), ("r2".into(), 2.5)],
            fast_scan: true,
            ..MultiDimOptions::default()
        },
        &quiet,
    )
    .unwrap();
    // Freezing nuisances + BB bins must give strictly higher deltaNLL away from the minimum
    assert!(res_bb_fast.points[1].delta_nll > res_bb_prof.points[1].delta_nll);
    // And at the exact best fit, fast_scan gives deltaNLL == 0
    let res_bb_fast_at_best = multi_dim_fit(
        &bb_model,
        &MultiDimOptions {
            algo: MultiDimAlgo::Fixed,
            fixed_point: vec![
                ("r1".into(), res_bb_prof.best_poi_values[0]),
                ("r2".into(), res_bb_prof.best_poi_values[1]),
            ],
            fast_scan: true,
            ..MultiDimOptions::default()
        },
        &quiet,
    )
    .unwrap();
    assert!(res_bb_fast_at_best.points[1].delta_nll < 1e-10);

    // 5. Validation & clear error messages
    let err_1d_c2d = multi_dim_fit(
        &inf_model,
        &MultiDimOptions {
            algo: MultiDimAlgo::Contour2D,
            parameters: vec!["x".into()],
            ..MultiDimOptions::default()
        },
        &quiet,
    );
    assert!(err_1d_c2d.is_err());

    let err_inf_grid = multi_dim_fit(
        &inf_model,
        &MultiDimOptions {
            algo: MultiDimAlgo::Grid,
            points: 9,
            ..MultiDimOptions::default()
        },
        &quiet,
    );
    assert!(err_inf_grid.is_err());

    let err_bad_imp = multi_dim_fit(
        &bb_model,
        &MultiDimOptions {
            algo: MultiDimAlgo::Impact("does_not_exist".into()),
            ..MultiDimOptions::default()
        },
        &quiet,
    );
    assert!(err_bad_imp.is_err());

    let err_const_imp = multi_dim_fit(
        &bb_model,
        &MultiDimOptions {
            algo: MultiDimAlgo::Impact("r".into()), // legacy r is constant
            ..MultiDimOptions::default()
        },
        &quiet,
    );
    assert!(err_const_imp.is_err());
}

// ============================================================================
// 4. Native Zero-ROOT Vector 2D Contour Plotter (PNG / SVG / PDF)
// ============================================================================

#[cfg(feature = "plots")]
#[test]
fn contour_2d_plots_png_svg_pdf_from_contour2d_grid_and_random() {
    use hep_combine::plots::{plot_contour_2d, ContourPlotOptions};

    let dir = std::env::temp_dir().join(format!("hep_combine_wave2_contour_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();

    // 4a. From Contour2D on correlated 3-channel 2-POI model -> PNG, SVG, PDF
    let model = build_2poi_model(CARD_3CH_2POI);
    let res_c2d = multi_dim_fit(
        &model,
        &MultiDimOptions {
            algo: MultiDimAlgo::Contour2D,
            contour_grid_points: Some(25),
            contour_radial_rays: 72,
            ..MultiDimOptions::default()
        },
        &quiet,
    )
    .unwrap();

    let opts = ContourPlotOptions {
        title: Some("2-POI Profile Likelihood".into()),
        xlabel: Some(r"$\mu_{\mathrm{sig1}}$".into()),
        ylabel: Some(r"$\mu_{\mathrm{sig2}}$".into()),
        zmax: 10.0,
        sm_point: Some((1.0, 1.0)),
        lumi: Some(r"138 fb$^{-1}$ (13 TeV)".into()),
        note: Some("3-ch correlated card".into()),
        ..ContourPlotOptions::default()
    };

    let png_path = dir.join("contour2d.png");
    let svg_path = dir.join("contour2d.svg");
    let pdf_path = dir.join("contour2d.pdf");

    let r_png = plot_contour_2d(&res_c2d, &png_path, &opts).unwrap();
    let r_svg = plot_contour_2d(&res_c2d, &svg_path, &opts).unwrap();
    let r_pdf = plot_contour_2d(&res_c2d, &pdf_path, &opts).unwrap();

    assert_eq!(r_png.contours.len(), 2);
    assert!(!r_png.contours[0].loops.is_empty());
    assert!(!r_png.contours[1].loops.is_empty());
    assert_eq!(r_png, r_svg);
    assert_eq!(r_png, r_pdf);

    // Check magic headers & non-trivial sizes
    let png_bytes = std::fs::read(&png_path).unwrap();
    assert!(png_bytes.len() > 5_000, "PNG unexpectedly small: {}", png_bytes.len());
    assert_eq!(&png_bytes[..8], b"\x89PNG\r\n\x1a\n");

    let svg_text = std::fs::read_to_string(&svg_path).unwrap();
    assert!(svg_text.starts_with("<svg"));
    assert!(svg_text.contains("#440154") || svg_text.contains("rgb(")); // viridis palette present
    assert!(svg_text.contains("stroke-dasharray")); // dashed 95% CL contour present

    let pdf_bytes = std::fs::read(&pdf_path).unwrap();
    assert!(pdf_bytes.len() > 2_000);
    assert_eq!(&pdf_bytes[..5], b"%PDF-");

    // 4b. From regular 2D Grid scan (without heatmap!)
    let res_grid = multi_dim_fit(
        &model,
        &MultiDimOptions {
            algo: MultiDimAlgo::Grid,
            grid_points: vec![11, 11],
            align_edges: true,
            ..MultiDimOptions::default()
        },
        &quiet,
    )
    .unwrap();
    let grid_svg = dir.join("grid_plain.svg");
    let r_grid = plot_contour_2d(
        &res_grid,
        &grid_svg,
        &ContourPlotOptions {
            show_heatmap: false,
            sm_point: Some((1.0, 1.0)),
            ..ContourPlotOptions::default()
        },
    )
    .unwrap();
    assert!(!r_grid.contours[0].loops.is_empty());
    assert!(std::fs::metadata(&grid_svg).unwrap().len() > 1_000);

    // 4c. From scattered 2D Random scan (via TriGrid Delaunay interpolation!)
    let g_model = build_exact_gaussian_2d(1.0, 1.0, 0.35, 0.35, 0.45, ((0.0, 2.0), (0.0, 2.0)));
    let res_rand = multi_dim_fit(
        &g_model,
        &MultiDimOptions {
            algo: MultiDimAlgo::Random,
            points: 64,
            seed: 7,
            latin_hypercube: true,
            ..MultiDimOptions::default()
        },
        &quiet,
    )
    .unwrap();
    let rand_png = dir.join("random_trigrid.png");
    let r_rand = plot_contour_2d(&res_rand, &rand_png, &ContourPlotOptions::default()).unwrap();
    assert!(!r_rand.contours[0].loops.is_empty());
    let rand_bytes = std::fs::read(&rand_png).unwrap();
    assert_eq!(&rand_bytes[..8], b"\x89PNG\r\n\x1a\n");

    // 4d. Error handling: invalid zmax or 1D result
    assert!(plot_contour_2d(
        &res_c2d,
        &dir.join("bad.png"),
        &ContourPlotOptions {
            zmax: -1.0,
            ..ContourPlotOptions::default()
        }
    )
    .is_err());
    let res_1d = multi_dim_fit(
        &model,
        &MultiDimOptions {
            algo: MultiDimAlgo::None,
            parameters: vec!["r1".into()],
            ..MultiDimOptions::default()
        },
        &quiet,
    )
    .unwrap();
    assert!(plot_contour_2d(&res_1d, &dir.join("bad1d.png"), &ContourPlotOptions::default()).is_err());

    let _ = std::fs::remove_dir_all(&dir);
}
