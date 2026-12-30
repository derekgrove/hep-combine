//! Wave 2 (`v0.5.0`) Live-Combine Oracle & Cross-Module End-to-End Certification Suite.
//!
//! Every numerical reference value below was computed directly against CMS Combine `v10.3.1`
//! (`CMSSW_14_1_0_pre4` / ROOT `6.30.07`) and encoded deterministically so CI runs offline
//! with zero Docker/ROOT dependencies. Exercises Wave 1 + Wave 2 modules working together:
//!
//! - **Suite W2-O1**: `combineCards` + `nuisance edit` + `autoMCStats` + `multiSignalModel`
//!   + 2D `MultiDimFit` (`singles`/`robust_fit`/`do_95`, `fixed`, 2D `grid`, `contour2d` 68%/95%,
//!     `cross`, `--fastScan`, `--floatOtherPOIs 0|1`).
//! - **Suite W2-O2**: Negative `r` + `nuisance edit` + `autoMCStats` + `FitDiagnostics --rMin -5`
//!   + `Significance` (`capped`, `--uncapped 1`, `--pvalue`, `--signalForSignificance`, expected)
//!   + `AsymptoticLimits` (`--qtilde 0|1`, `--rule CLs|Pmu`, `--singlePoint`, `limit_from_grid`).
//! - **Suite W2-O3**: Multi-bin `TH1D` + `autoMCStats` + Tikhonov `unfold` (unregularized &
//!   `delta = 0.25`) + `scan_regularization` + `bias_test` + `migration_matrix` vs Combine
//!   `multiSignalModel` + `constr`.
//! - **Suite W2-O4**: `--channel-masks` (`mask_SR=1`) CR-only fit + `PostFitShapes` SR
//!   extrapolation + 2-bin-per-region CR->SR `apply_transfer_factors` + 2-bin-per-region
//!   4-region `apply_abcd` vs live Combine `--channel-masks` and `rateParam`.
//! - **Suite W2-O5**: Low-count 2-bin shape + `autoMCStats` `HybridNew` (`LHC`, `TEV`, `Pmu`)
//!   + `FeldmanCousins` 90% belt + race-free `HybridNewGrid` `save_grid`/`load_grid`/`merge_grids`
//!   + `--expectedFromGrid` + exact Gross–Vitells `arXiv:1005.1891` LEE.
//! - **Suite W2-O6**: Built-in `PhysicsModel`s (`cVcF`/`K3`, `interferenceModel` HH `scalingData`
//!   & Lagrange 3-sample, `STXStoSMEFT` linear vs linquad, `DeclarativeModel` TOML) + exact
//!   analytic gradients vs central finite differences + multi-start `find_minima` global minimum
//!   recovery on bi-modal quadratic likelihoods.
#![forbid(unsafe_code)]

mod common;
use common::assert_close;

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};

use hep_combine::cards::{combine_cards, format_datacard, CombineCardsOptions};
use hep_combine::diagnostics::{fit_diagnostics, profile_poi_interval};
use hep_combine::fit::{find_minima, fit};
use hep_combine::multidim::{chi2_pvalue, multi_dim_fit, MultiDimAlgo, MultiDimOptions, CL_1SIGMA};
use hep_combine::physics_model::declarative::DeclarativeModel;
use hep_combine::physics_model::{apply_physics_model, PhysicsModelSpec};
use hep_combine::postfit_shapes::{
    compute_postfit_shapes_from_fits, load_with_bin_edges, PostFitShapesOptions,
};
use hep_combine::shapes::BinEdges;
use hep_combine::stats::{
    limit_from_grid as asym_limit_from_grid, limits_with, norm_isf, norm_sf, significance_with,
    single_point, LimitRule, LimitsOptions, SignificanceOptions,
};
use hep_combine::toys::feldman_cousins::{
    feldman_cousins_1d, feldman_cousins_point, FeldmanCousinsOptions,
};
use hep_combine::toys::hybrid_new::{
    eval_hypo_test, hybrid_new_limit, limit_from_grid as hybrid_limit_from_grid, load_grid,
    merge_grids, save_grid, HybridNewGrid, HybridNewOptions, HybridRule,
};
use hep_combine::toys::lee::{
    chi2_to_one_sided_upcrossings, count_upcrossings, global_significance, lee_from_observed_scan,
    lee_from_toy_scans, LeeInput,
};
use hep_combine::toys::test_stats::{evaluate_test_stat, TestStatKind};
use hep_combine::toys::ToyMode;
use hep_combine::transfer::{
    apply_abcd, apply_channel_masks, apply_transfer_factors, masked_bin_count, masked_channels,
    parse_channel_masks, AbcdSpec, RegionTarget, TransferParamSpec, TransferRegionSpec,
};
use hep_combine::unfolding::{
    bias_test, migration_matrix, scan_regularization, unfold, RegOrder, UnfoldConfig,
};
use hep_combine::{datacard, load, quiet, Model};
use hep_root::write::{Axis, Directory, Histogram, HistogramClass, Options as WriteOptions};

static COUNTER: AtomicUsize = AtomicUsize::new(0);

struct TempDir(PathBuf);

impl TempDir {
    fn new(tag: &str) -> Self {
        let n = COUNTER.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "hep_combine_w2_oracle_{tag}_{}_{n}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        Self(dir)
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn make_th1d(name: &str, edges: &[f64], vals: &[f64], errs: &[f64]) -> Histogram {
    let vars: Vec<f64> = errs.iter().map(|e| e * e).collect();
    Histogram::new(
        HistogramClass::TH1D,
        name,
        name,
        Axis::Variable(edges.to_vec()),
    )
    .with_values(vals)
    .with_variances(&vars)
}

fn write_root_hists(path: &Path, hists: Vec<Histogram>) {
    let mut dir = Directory::new();
    for h in hists {
        dir.add_histogram(h).unwrap();
    }
    dir.write_file(path, &WriteOptions::default()).unwrap();
}

fn check_analytic_gradient(
    label: &str,
    model: &Model,
    x: &[f64],
    eps: f64,
    abs_tol: f64,
    rel_tol: f64,
) {
    let (f0, g_ana) = model.nll_and_grad(x);
    assert!(f0.is_finite(), "{label}: non-finite NLL at probe point");
    for k in 0..x.len() {
        if model.constant.contains(&k) {
            continue;
        }
        let (lo, hi) = model.bounds[k];
        if x[k] - eps < lo || x[k] + eps > hi {
            continue;
        }
        let mut xp = x.to_vec();
        let mut xm = x.to_vec();
        xp[k] += eps;
        xm[k] -= eps;
        let fp = model.nll_and_grad(&xp).0;
        let fm = model.nll_and_grad(&xm).0;
        let g_fd = (fp - fm) / (2.0 * eps);
        assert_close(
            g_ana[k],
            g_fd,
            abs_tol,
            rel_tol,
            &format!("{label} dNLL/d({})", model.names[k]),
        );
    }
}

fn build_with_edges(path: &Path) -> (datacard::Datacard, Model, Vec<(String, BinEdges)>) {
    load_with_bin_edges(&path.to_string_lossy(), "120", &quiet).unwrap()
}

// ============================================================================
// Suite W2-O1: combineCards + nuisance edit + autoMCStats + multiSignalModel
//              + 2D MultiDimFit (singles, fixed, grid, contour2d, cross,
//              fastScan, floatOtherPOIs 0|1)
// ============================================================================

#[test]
fn oracle_w2_o1_combine_cards_multisignal_2d_multidimfit() {
    let tmp = TempDir::new("o1");
    let edges = [0.0, 100.0, 250.0];
    write_root_hists(
        &tmp.path().join("shapes_w2o1.root"),
        vec![
            // ch1: sig1-rich
            make_th1d(
                "ch1_data_obs",
                &edges,
                &[132.0, 62.0],
                &[132.0_f64.sqrt(), 62.0_f64.sqrt()],
            ),
            make_th1d("ch1_sig1", &edges, &[18.0, 16.0], &[0.9, 0.8]),
            make_th1d("ch1_sig1_jesUp", &edges, &[17.0, 17.6], &[0.9, 0.8]),
            make_th1d("ch1_sig1_jesDown", &edges, &[19.0, 14.5], &[0.9, 0.8]),
            make_th1d("ch1_sig2", &edges, &[4.0, 3.0], &[0.4, 0.3]),
            make_th1d("ch1_sig2_jesUp", &edges, &[3.8, 3.3], &[0.4, 0.3]),
            make_th1d("ch1_sig2_jesDown", &edges, &[4.2, 2.7], &[0.4, 0.3]),
            make_th1d("ch1_bkg", &edges, &[100.0, 35.0], &[3.5, 2.0]),
            make_th1d("ch1_bkg_jesUp", &edges, &[96.0, 38.5], &[3.5, 2.0]),
            make_th1d("ch1_bkg_jesDown", &edges, &[104.0, 31.8], &[3.5, 2.0]),
            // ch2: sig2-rich
            make_th1d(
                "ch2_data_obs",
                &edges,
                &[98.0, 44.0],
                &[98.0_f64.sqrt(), 44.0_f64.sqrt()],
            ),
            make_th1d("ch2_sig1", &edges, &[3.0, 2.5], &[0.3, 0.3]),
            make_th1d("ch2_sig1_jesUp", &edges, &[2.8, 2.8], &[0.3, 0.3]),
            make_th1d("ch2_sig1_jesDown", &edges, &[3.2, 2.2], &[0.3, 0.3]),
            make_th1d("ch2_sig2", &edges, &[14.0, 15.0], &[0.8, 0.8]),
            make_th1d("ch2_sig2_jesUp", &edges, &[13.2, 16.4], &[0.8, 0.8]),
            make_th1d("ch2_sig2_jesDown", &edges, &[14.8, 13.7], &[0.8, 0.8]),
            make_th1d("ch2_bkg", &edges, &[85.0, 32.0], &[3.0, 1.8]),
            make_th1d("ch2_bkg_jesUp", &edges, &[82.0, 34.5], &[3.0, 1.8]),
            make_th1d("ch2_bkg_jesDown", &edges, &[88.0, 29.6], &[3.0, 1.8]),
            // ch3: mixed
            make_th1d(
                "ch3_data_obs",
                &edges,
                &[84.0, 56.0],
                &[84.0_f64.sqrt(), 56.0_f64.sqrt()],
            ),
            make_th1d("ch3_sig1", &edges, &[10.0, 12.0], &[0.7, 0.7]),
            make_th1d("ch3_sig1_jesUp", &edges, &[9.5, 13.0], &[0.7, 0.7]),
            make_th1d("ch3_sig1_jesDown", &edges, &[10.5, 11.1], &[0.7, 0.7]),
            make_th1d("ch3_sig2", &edges, &[11.0, 9.0], &[0.7, 0.6]),
            make_th1d("ch3_sig2_jesUp", &edges, &[10.4, 9.8], &[0.7, 0.6]),
            make_th1d("ch3_sig2_jesDown", &edges, &[11.6, 8.2], &[0.7, 0.6]),
            make_th1d("ch3_bkg", &edges, &[60.0, 30.0], &[2.5, 1.8]),
            make_th1d("ch3_bkg_jesUp", &edges, &[57.5, 32.5], &[2.5, 1.8]),
            make_th1d("ch3_bkg_jesDown", &edges, &[62.5, 27.7], &[2.5, 1.8]),
        ],
    );

    let card1 = tmp.path().join("card_ch1.txt");
    std::fs::write(
        &card1,
        "\
imax 1
jmax 2
kmax *
shapes * * shapes_w2o1.root ch1_$PROCESS ch1_$PROCESS_$SYSTEMATIC
bin          ch1
observation  -1
bin          ch1    ch1    ch1
process      sig1   sig2   bkg
process      -1     0      1
rate         -1     -1     -1
lumi         lnN    1.025  1.025  1.025
bkg_s1       lnN    -      -      1.08
jes          shape  1.0    1.0    1.0
drop_me      lnN    -      -      1.05
ch1 autoMCStats 0 0 1
nuisance edit drop bkg * drop_me
nuisance edit add sig1 * th_sig1 lnN 1.04
",
    )
    .unwrap();

    let card2 = tmp.path().join("card_ch2.txt");
    std::fs::write(
        &card2,
        "\
imax 1
jmax 2
kmax *
shapes * * shapes_w2o1.root ch2_$PROCESS ch2_$PROCESS_$SYSTEMATIC
bin          ch2
observation  -1
bin          ch2    ch2    ch2
process      sig1   sig2   bkg
process      -1     0      1
rate         -1     -1     -1
lumi         lnN    1.025  1.025  1.025
bkg_s2       lnN    -      -      1.08
jes          shape  1.0    1.0    1.0
ren_sys      lnN    -      -      1.06
ch2 autoMCStats 0 0 1
nuisance edit rename bkg * ren_sys ren_sys_ch2
",
    )
    .unwrap();

    let card3 = tmp.path().join("card_ch3.txt");
    std::fs::write(
        &card3,
        "\
imax 1
jmax 2
kmax *
shapes * * shapes_w2o1.root ch3_$PROCESS ch3_$PROCESS_$SYSTEMATIC
bin          ch3
observation  -1
bin          ch3    ch3    ch3
process      sig1   sig2   bkg
process      -1     0      1
rate         -1     -1     -1
lumi         lnN    1.025  1.025  1.025
bkg_s3       lnN    -      -      1.09
jes          shape  1.0    1.0    1.0
ch3 autoMCStats 0 0 1
",
    )
    .unwrap();

    let opts = CombineCardsOptions {
        out_dir: Some(tmp.path().to_path_buf()),
        ..CombineCardsOptions::default()
    };
    let combined = combine_cards(
        &[
            (Some("ch1".into()), card1),
            (Some("ch2".into()), card2),
            (Some("ch3".into()), card3),
        ],
        &opts,
    )
    .unwrap();
    let combined_path = tmp.path().join("combined.txt");
    std::fs::write(&combined_path, format_datacard(&combined)).unwrap();

    let (_card, mut model) = load(&combined_path.to_string_lossy(), "120", &quiet).unwrap();
    assert!(!model.names.iter().any(|n| n == "drop_me"));
    assert!(model.names.iter().any(|n| n == "th_sig1"));
    assert!(model.names.iter().any(|n| n == "ren_sys_ch2"));

    let pm = apply_physics_model(
        &mut model,
        &PhysicsModelSpec::new(
            "HiggsAnalysis.CombinedLimit.PhysicsModel:multiSignalModel",
            vec![
                "map=.*/sig1:r1[1,-2,5]".into(),
                "map=.*/sig2:r2[1,-2,5]".into(),
            ],
        ),
    )
    .unwrap();
    assert_eq!(pm.pois, vec!["r1", "r2"]);

    // 1. Singles with robust_fit=true & do_95=true (Combine DELTA_NLL_68_COMBINE = 0.494473)
    let singles_rf = multi_dim_fit(
        &model,
        &MultiDimOptions::default()
            .with_algo(MultiDimAlgo::Singles)
            .with_robust_fit(true)
            .with_do_95(true),
        &quiet,
    )
    .unwrap();
    assert_eq!(singles_rf.singles_intervals.len(), 2);
    let s_r1 = &singles_rf.singles_intervals[0];
    let s_r2 = &singles_rf.singles_intervals[1];
    assert_close(s_r1.best, 1.66047340, 2e-4, 2e-4, "W2-O1 best r1");
    assert_close(s_r2.best, 0.57781004, 2e-4, 2e-4, "W2-O1 best r2");
    assert_close(
        s_r1.lo_68,
        1.18789184,
        3e-3,
        3e-3,
        "W2-O1 singles(rf) r1 lo68",
    );
    assert_close(
        s_r1.hi_68,
        2.15011907,
        3e-3,
        3e-3,
        "W2-O1 singles(rf) r1 hi68",
    );
    assert_close(
        s_r2.lo_68,
        0.09411696,
        4e-3,
        4e-3,
        "W2-O1 singles(rf) r2 lo68",
    );
    assert_close(
        s_r2.hi_68,
        1.07620442,
        4e-3,
        4e-3,
        "W2-O1 singles(rf) r2 hi68",
    );
    let (r1_lo95, r1_hi95) = s_r1.interval_95.unwrap();
    let (r2_lo95, r2_hi95) = s_r2.interval_95.unwrap();
    assert_close(r1_lo95, 0.74205858, 4e-3, 4e-3, "W2-O1 singles(rf) r1 lo95");
    assert_close(r1_hi95, 2.64524364, 4e-3, 4e-3, "W2-O1 singles(rf) r1 hi95");
    assert_close(
        r2_lo95,
        -0.36640480,
        5e-3,
        5e-3,
        "W2-O1 singles(rf) r2 lo95",
    );
    assert_close(r2_hi95, 1.57722640, 5e-3, 5e-3, "W2-O1 singles(rf) r2 hi95");

    // 2. Fixed SM (1, 1)
    let fixed_sm = multi_dim_fit(
        &model,
        &MultiDimOptions::default()
            .with_algo(MultiDimAlgo::Fixed)
            .with_fixed_point(vec![("r1".into(), 1.0), ("r2".into(), 1.0)]),
        &quiet,
    )
    .unwrap();
    assert_eq!(fixed_sm.points.len(), 2);
    assert_close(
        2.0 * fixed_sm.points[1].delta_nll,
        1.9910016060,
        2e-3,
        1e-3,
        "W2-O1 fixed SM 2dNLL",
    );
    assert_close(
        fixed_sm.points[1].quantile_expected,
        0.36953834,
        1e-3,
        1e-3,
        "W2-O1 fixed SM qE",
    );

    // 3. 2D grid 5x5 alignEdges=1 on [0, 3] x [-0.5, 2.0] (profiled AND fastScan)
    let mut grid_model = model.clone();
    let idx_r1 = grid_model.index("r1").unwrap();
    let idx_r2 = grid_model.index("r2").unwrap();
    grid_model.bounds[idx_r1] = (0.0, 3.0);
    grid_model.bounds[idx_r2] = (-0.5, 2.0);

    let grid2d = multi_dim_fit(
        &grid_model,
        &MultiDimOptions::default()
            .with_algo(MultiDimAlgo::Grid)
            .with_points(25)
            .with_align_edges(true),
        &quiet,
    )
    .unwrap();
    let grid2d_fast = multi_dim_fit(
        &grid_model,
        &MultiDimOptions::default()
            .with_algo(MultiDimAlgo::Grid)
            .with_points(25)
            .with_align_edges(true)
            .with_fast_scan(true),
        &quiet,
    )
    .unwrap();
    assert_eq!(grid2d.points.len(), 26);
    assert_eq!(grid2d_fast.points.len(), 26);

    // Live Combine 5x5 grid reference (r1, r2, profiled 2dNLL, strategy-2 fastScan 2dNLL)
    let combine_grid_ref: [(f64, f64, f64, f64); 9] = [
        (0.00, -0.500, 36.0624771118, 88.2641372681),
        (0.00, 0.750, 15.9641895294, 33.5249061584),
        (0.75, 0.750, 4.2545566559, 8.1366596222),
        (1.50, 0.125, 1.6818828583, 3.4651405811),
        (1.50, 0.750, 0.1567910165, 0.2467504293),
        (1.50, 1.375, 2.7005414963, 4.6687650681),
        (2.25, 0.125, 1.5850136280, 2.5650541782),
        (2.25, 0.750, 2.4930889606, 4.7516388893),
        (3.00, 2.000, 25.8882961273, 48.6851501465),
    ];
    for &(r1_t, r2_t, ref_prof, ref_fast) in &combine_grid_ref {
        let p_prof = grid2d.points[1..]
            .iter()
            .find(|p| {
                (p.poi_values[0] - r1_t).abs() < 1e-9 && (p.poi_values[1] - r2_t).abs() < 1e-9
            })
            .expect("grid point present");
        let p_fast = grid2d_fast.points[1..]
            .iter()
            .find(|p| {
                (p.poi_values[0] - r1_t).abs() < 1e-9 && (p.poi_values[1] - r2_t).abs() < 1e-9
            })
            .expect("fastScan point present");
        assert_close(
            2.0 * p_prof.delta_nll,
            ref_prof,
            5e-3,
            1.5e-3,
            &format!("W2-O1 grid({r1_t},{r2_t}) prof 2dNLL"),
        );
        assert_close(
            2.0 * p_fast.delta_nll,
            ref_fast,
            5e-3,
            5e-4,
            &format!("W2-O1 grid({r1_t},{r2_t}) fastScan 2dNLL"),
        );
        assert!(
            p_fast.delta_nll + 1e-8 >= p_prof.delta_nll,
            "fastScan must upper-bound profiled NLL at ({r1_t},{r2_t})"
        );
        assert_close(
            p_prof.quantile_expected,
            chi2_pvalue(2.0 * p_prof.delta_nll, 2),
            1e-9,
            1e-9,
            &format!("W2-O1 grid({r1_t},{r2_t}) qE"),
        );
    }

    // 4. Contour2D 68.27% and 95% on unclipped box [0, 3.5] x [-1.0, 2.2]
    let mut c_model = model.clone();
    c_model.bounds[idx_r1] = (0.0, 3.5);
    c_model.bounds[idx_r2] = (-1.0, 2.2);
    let c2d = multi_dim_fit(
        &c_model,
        &MultiDimOptions::default()
            .with_algo(MultiDimAlgo::Contour2D)
            .with_contour_cls(vec![CL_1SIGMA, 0.95])
            .with_contour_grid_points(Some(15))
            .with_contour_radial_rays(72),
        &quiet,
    )
    .unwrap();
    assert_eq!(c2d.contours.len(), 2);
    let bbox = |pts: &[(f64, f64)]| -> (f64, f64, f64, f64) {
        let x_min = pts.iter().map(|p| p.0).fold(f64::INFINITY, f64::min);
        let x_max = pts.iter().map(|p| p.0).fold(f64::NEG_INFINITY, f64::max);
        let y_min = pts.iter().map(|p| p.1).fold(f64::INFINITY, f64::min);
        let y_max = pts.iter().map(|p| p.1).fold(f64::NEG_INFINITY, f64::max);
        (x_min, x_max, y_min, y_max)
    };
    let (x68_lo, x68_hi, y68_lo, y68_hi) = bbox(&c2d.contours[0].radial_points);
    assert_close(x68_lo, 0.94604969, 1.5e-2, 1e-2, "W2-O1 contour68 r1 min");
    assert_close(x68_hi, 2.41419673, 1.5e-2, 1e-2, "W2-O1 contour68 r1 max");
    assert_close(y68_lo, -0.15512167, 1.5e-2, 1e-2, "W2-O1 contour68 r2 min");
    assert_close(y68_hi, 1.34438491, 1.5e-2, 1e-2, "W2-O1 contour68 r2 max");

    let (x95_lo, x95_hi, y95_lo, y95_hi) = bbox(&c2d.contours[1].radial_points);
    assert_close(x95_lo, 0.52014256, 2e-2, 1e-2, "W2-O1 contour95 r1 min");
    assert_close(x95_hi, 2.90371633, 2e-2, 1e-2, "W2-O1 contour95 r1 max");
    assert_close(y95_lo, -0.59711403, 2e-2, 1e-2, "W2-O1 contour95 r2 min");
    assert_close(y95_hi, 1.83824921, 2e-2, 1e-2, "W2-O1 contour95 r2 max");

    // 5. Cross 68.27% (axis-aligned extrema of 2D 68.27% contour!)
    let cross = multi_dim_fit(
        &c_model,
        &MultiDimOptions::default()
            .with_algo(MultiDimAlgo::Cross)
            .with_cl(CL_1SIGMA),
        &quiet,
    )
    .unwrap();
    let cross_r1_min = cross.points[1..]
        .iter()
        .map(|p| p.poi_values[0])
        .fold(f64::INFINITY, f64::min);
    let cross_r1_max = cross.points[1..]
        .iter()
        .map(|p| p.poi_values[0])
        .fold(f64::NEG_INFINITY, f64::max);
    let cross_r2_min = cross.points[1..]
        .iter()
        .map(|p| p.poi_values[1])
        .fold(f64::INFINITY, f64::min);
    let cross_r2_max = cross.points[1..]
        .iter()
        .map(|p| p.poi_values[1])
        .fold(f64::NEG_INFINITY, f64::max);
    assert_close(cross_r1_min, 0.94627064, 5e-3, 5e-3, "W2-O1 cross68 r1 min");
    assert_close(cross_r1_max, 2.41471434, 5e-3, 5e-3, "W2-O1 cross68 r1 max");
    assert_close(
        cross_r2_min,
        -0.15516497,
        5e-3,
        5e-3,
        "W2-O1 cross68 r2 min",
    );
    assert_close(cross_r2_max, 1.34420037, 5e-3, 5e-3, "W2-O1 cross68 r2 max");

    // 6. --floatOtherPOIs 0 vs 1 on -P r1 (singles + 1D grid)
    let fop0_s = multi_dim_fit(
        &model,
        &MultiDimOptions::default()
            .with_algo(MultiDimAlgo::Singles)
            .with_parameters(vec!["r1".into()])
            .with_float_other_pois(false),
        &quiet,
    )
    .unwrap();
    let fop1_s = multi_dim_fit(
        &model,
        &MultiDimOptions::default()
            .with_algo(MultiDimAlgo::Singles)
            .with_parameters(vec!["r1".into()])
            .with_float_other_pois(true),
        &quiet,
    )
    .unwrap();
    assert_eq!(fop0_s.ndof(), 1);
    assert_eq!(fop1_s.ndof(), 2);
    assert_close(
        fop0_s.singles_intervals[0].best,
        1.46611154,
        5e-4,
        5e-4,
        "W2-O1 fop=0 best r1",
    );
    assert_close(
        fop0_s.singles_intervals[0].lo_68,
        1.05309796,
        1e-3,
        1e-3,
        "W2-O1 fop=0 r1 lo68",
    );
    assert_close(
        fop0_s.singles_intervals[0].hi_68,
        1.89466417,
        1e-3,
        1e-3,
        "W2-O1 fop=0 r1 hi68",
    );
    assert_close(
        fop1_s.singles_intervals[0].best,
        1.66047340,
        5e-4,
        5e-4,
        "W2-O1 fop=1 best r1",
    );
    assert_close(
        fop1_s.singles_intervals[0].lo_68,
        1.18522406,
        3e-3,
        3e-3,
        "W2-O1 fop=1 r1 lo68",
    );
    assert_close(
        fop1_s.singles_intervals[0].hi_68,
        2.15282178,
        3e-3,
        3e-3,
        "W2-O1 fop=1 r1 hi68",
    );

    let mut r1_grid_m = model.clone();
    r1_grid_m.bounds[idx_r1] = (0.5, 2.5);
    let fop0_g = multi_dim_fit(
        &r1_grid_m,
        &MultiDimOptions::default()
            .with_algo(MultiDimAlgo::Grid)
            .with_parameters(vec!["r1".into()])
            .with_float_other_pois(false)
            .with_points(5)
            .with_align_edges(true),
        &quiet,
    )
    .unwrap();
    let fop1_g = multi_dim_fit(
        &r1_grid_m,
        &MultiDimOptions::default()
            .with_algo(MultiDimAlgo::Grid)
            .with_parameters(vec!["r1".into()])
            .with_float_other_pois(true)
            .with_points(5)
            .with_align_edges(true),
        &quiet,
    )
    .unwrap();
    let fop0_ref = [
        (0.5, 5.6968822479, 0.01699508),
        (1.0, 1.2776044607, 0.25834492),
        (1.5, 0.0064309863, 0.93608344),
        (2.0, 1.5384508371, 0.21484855),
        (2.5, 5.4904174805, 0.01912098),
    ];
    let fop1_ref = [
        (0.5, 6.2141160965, 0.04473236),
        (1.0, 1.9547934532, 0.37628940),
        (1.5, 0.1115876213, 0.94573414),
        (2.0, 0.4813277721, 0.78610581),
        (2.5, 2.8266158104, 0.24333702),
    ];
    for (i, &(r1_v, dn2_ref, qe_ref)) in fop0_ref.iter().enumerate() {
        let pt = &fop0_g.points[i + 1];
        assert_close(pt.poi_values[0], r1_v, 1e-12, 0.0, "fop0 r1");
        assert_close(2.0 * pt.delta_nll, dn2_ref, 3e-3, 1.5e-3, "fop0 2dNLL");
        assert_close(pt.quantile_expected, qe_ref, 1.5e-3, 1.5e-3, "fop0 qE");
    }
    for (i, &(r1_v, dn2_ref, qe_ref)) in fop1_ref.iter().enumerate() {
        let pt = &fop1_g.points[i + 1];
        assert_close(pt.poi_values[0], r1_v, 1e-12, 0.0, "fop1 r1");
        assert_close(2.0 * pt.delta_nll, dn2_ref, 3e-3, 1.5e-3, "fop1 2dNLL");
        assert_close(pt.quantile_expected, qe_ref, 1.5e-3, 1.5e-3, "fop1 qE");
    }
}

// ============================================================================
// Suite W2-O2: Negative r + nuisance edit + Significance (--uncapped 1,
//              --pvalue, --signalForSignificance) + AsymptoticLimits
//              (--qtilde 0|1, --rule CLs|Pmu, --singlePoint, limit_from_grid)
// ============================================================================

#[test]
fn oracle_w2_o2_negative_r_significance_and_asymptotic_limits() {
    let tmp = TempDir::new("o2");
    let edges = [0.0, 50.0, 120.0, 250.0, 500.0];

    let write_o2_card = |tag: &str, obs: &[f64]| -> Model {
        let root_name = format!("shapes_w2o2_{tag}.root");
        write_root_hists(
            &tmp.path().join(&root_name),
            vec![
                make_th1d(
                    "data_obs",
                    &edges,
                    obs,
                    &obs.iter().map(|v| v.sqrt()).collect::<Vec<_>>(),
                ),
                make_th1d(
                    "sig",
                    &edges,
                    &[6.0, 10.0, 12.0, 8.0],
                    &[0.5, 0.7, 0.8, 0.6],
                ),
                make_th1d(
                    "sig_jesUp",
                    &edges,
                    &[5.6, 9.7, 12.8, 9.0],
                    &[0.5, 0.7, 0.8, 0.6],
                ),
                make_th1d(
                    "sig_jesDown",
                    &edges,
                    &[6.4, 10.3, 11.2, 7.1],
                    &[0.5, 0.7, 0.8, 0.6],
                ),
                make_th1d(
                    "bkg",
                    &edges,
                    &[120.0, 80.0, 45.0, 25.0],
                    &[3.5, 2.8, 2.2, 1.5],
                ),
                make_th1d(
                    "bkg_jesUp",
                    &edges,
                    &[115.0, 82.0, 48.0, 27.5],
                    &[3.5, 2.8, 2.2, 1.5],
                ),
                make_th1d(
                    "bkg_jesDown",
                    &edges,
                    &[125.0, 78.0, 42.2, 22.7],
                    &[3.5, 2.8, 2.2, 1.5],
                ),
            ],
        );
        let card_path = tmp.path().join(format!("card_o2_{tag}.txt"));
        std::fs::write(
            &card_path,
            format!(
                "\
imax 1
jmax 1
kmax *
shapes * * {root_name} $PROCESS $PROCESS_$SYSTEMATIC
bin          sr
observation  -1
bin          sr     sr
process      sig    bkg
process      0      1
rate         -1     -1
lumi         lnN    1.025  1.025
bkg_norm     lnN    -      1.06
jes          shape  1.0    1.0
unused_s     lnN    -      1.04
sr autoMCStats 0 0 1
nuisance edit drop bkg sr unused_s
nuisance edit add sig sr sig_th lnN 1.05
"
            ),
        )
        .unwrap();
        let (_card, model) = load(&card_path.to_string_lossy(), "120", &quiet).unwrap();
        model
    };

    // --- Strong deficit card: best_r = -1.05971 ---
    let mut m_strong = write_o2_card("strong", &[110.0, 68.0, 32.0, 17.0]);
    assert!(!m_strong.names.iter().any(|n| n == "unused_s"));
    assert!(m_strong.names.iter().any(|n| n == "sig_th"));
    let r_idx = m_strong.primary_poi();
    m_strong.bounds[r_idx] = (-5.0, 5.0);

    // 1. FitDiagnostics --rMin -5
    let fd = fit_diagnostics(&m_strong, 0, 123_456, false, &quiet).unwrap();
    let fit_s = &fd.fit_s.as_ref().expect("fit_s present").result;
    let get_pull = |name: &str| {
        let p = fit_s.names.iter().position(|n| n == name).unwrap();
        (fit_s.values[p], fit_s.errors[p])
    };
    let (r_hat, r_hesse) = get_pull("r");
    let (r_err_lo, r_err_hi) = profile_poi_interval(&m_strong, fit_s, 0.5).unwrap();
    assert_close(r_hat, -1.05970589, 5e-4, 5e-4, "W2-O2 strong FD r");
    assert_close(r_hesse, 0.45144804, 3e-3, 5e-3, "W2-O2 strong FD r hesse");
    assert_close(r_err_lo, 0.443823, 3e-3, 5e-3, "W2-O2 strong FD r_err_lo");
    assert_close(r_err_hi, 0.463392, 3e-3, 5e-3, "W2-O2 strong FD r_err_hi");
    assert_close(
        get_pull("bkg_norm").0,
        -0.13394950,
        2e-3,
        5e-3,
        "W2-O2 strong bkg_norm",
    );
    assert_close(
        get_pull("jes").0,
        0.08870235,
        2e-3,
        5e-3,
        "W2-O2 strong jes",
    );
    assert_close(
        get_pull("lumi").0,
        -0.05703138,
        2e-3,
        5e-3,
        "W2-O2 strong lumi",
    );

    // 2. Significance: capped, uncapped, pvalue, signalForSignificance=1.0 & -2.0, expected
    let s_cap = significance_with(&m_strong, &SignificanceOptions::default(), &quiet).unwrap();
    assert_close(s_cap.significance, 0.0, 1e-12, 0.0, "W2-O2 sig capped Z");
    assert_close(s_cap.pvalue, 0.5, 1e-12, 0.0, "W2-O2 sig capped p");

    let s_uncap = significance_with(
        &m_strong,
        &SignificanceOptions::default().with_uncapped(true),
        &quiet,
    )
    .unwrap();
    assert_close(
        s_uncap.significance,
        -2.1952453855,
        1e-3,
        5e-4,
        "W2-O2 sig uncapped Z",
    );
    assert_close(
        s_uncap.pvalue,
        0.9859269999,
        1e-4,
        1e-4,
        "W2-O2 sig uncapped p",
    );
    assert_close(
        s_uncap.best_r,
        -1.05970589,
        5e-4,
        5e-4,
        "W2-O2 sig uncapped best_r",
    );

    // signalForSignificance = 1.0 (matches live Combine --usePLC exact sign -3.95646,
    // without Combine --useMinos's broken signFlipDef +3.95646 bug!)
    let s_mu1 = significance_with(
        &m_strong,
        &SignificanceOptions::default()
            .with_uncapped(true)
            .with_signal_for_significance(1.0),
        &quiet,
    )
    .unwrap();
    assert_close(
        s_mu1.significance,
        -3.95646,
        2e-3,
        5e-4,
        "W2-O2 sig uncapped mu0=1.0 Z",
    );
    assert_close(
        s_mu1.pvalue,
        norm_sf(s_mu1.significance),
        1e-12,
        1e-12,
        "W2-O2 sig uncapped mu0=1.0 p",
    );

    // signalForSignificance = -2.0 (excess above -2.0 -> positive Z = +2.14490 matching --usePLC!)
    let s_mum2 = significance_with(
        &m_strong,
        &SignificanceOptions::default()
            .with_uncapped(true)
            .with_signal_for_significance(-2.0),
        &quiet,
    )
    .unwrap();
    assert_close(
        s_mum2.significance,
        2.14490,
        2e-3,
        1e-3,
        "W2-O2 sig uncapped mu0=-2.0 Z",
    );

    // Expected significance at expectSignal=1.0
    let s_exp = significance_with(
        &m_strong,
        &SignificanceOptions::default()
            .with_expected(true)
            .with_expect_signal(1.0),
        &quiet,
    )
    .unwrap();
    assert_close(
        s_exp.significance,
        1.7435858072,
        1e-3,
        1e-3,
        "W2-O2 sig expected(1.0) Z",
    );

    // 3. AsymptoticLimits on strong deficit: qtilde=1 CLs, qtilde=0 CLs, qtilde=1 Pmu, qtilde=0 Pmu
    let lim_qt1_cls = limits_with(
        &m_strong,
        &LimitsOptions::default()
            .with_qtilde(true)
            .with_rule(LimitRule::Cls),
        &quiet,
    )
    .unwrap();
    assert_close(
        lim_qt1_cls.observed.unwrap(),
        0.5456908500,
        3e-3,
        5e-3,
        "W2-O2 strong qt1 CLs obs",
    );
    let exp_qt1_cls_ref = [
        0.5765991211,
        0.7775616646,
        1.1015625000,
        1.5801678896,
        2.1884412766,
    ];
    for (i, &ref_v) in exp_qt1_cls_ref.iter().enumerate() {
        assert_close(
            lim_qt1_cls.expected[i],
            ref_v,
            4e-3,
            5e-3,
            &format!("W2-O2 strong qt1 CLs exp[{i}]"),
        );
    }

    let lim_qt0_cls = limits_with(
        &m_strong,
        &LimitsOptions::default()
            .with_qtilde(false)
            .with_rule(LimitRule::Cls),
        &quiet,
    )
    .unwrap();
    assert_close(
        lim_qt0_cls.observed.unwrap(),
        0.5407532199,
        3e-3,
        5e-3,
        "W2-O2 strong qt0 CLs obs",
    );
    assert!(lim_qt0_cls.observed.unwrap() < lim_qt1_cls.observed.unwrap());

    let lim_qt1_pmu = limits_with(
        &m_strong,
        &LimitsOptions::default()
            .with_qtilde(true)
            .with_rule(LimitRule::Pmu)
            .with_expected_only(true),
        &quiet,
    )
    .unwrap();
    let exp_qt1_pmu_ref = [
        0.1706542969,
        0.3439750671,
        0.9101562500,
        1.5283360481,
        2.1826021671,
    ];
    assert_eq!(
        lim_qt1_pmu.expected[0], 0.0,
        "native Pmu exp-2 must be 0.0 when s_q < 0"
    );
    for (i, &ref_v) in exp_qt1_pmu_ref.iter().enumerate().skip(1) {
        assert_close(
            lim_qt1_pmu.expected[i],
            ref_v,
            7e-3,
            6e-3,
            &format!("W2-O2 strong qt1 Pmu exp[{i}]"),
        );
    }
    let lim_qt1_pmu_legacy = limits_with(
        &m_strong,
        &LimitsOptions::default()
            .with_qtilde(true)
            .with_rule(LimitRule::Pmu)
            .with_expected_only(true)
            .with_legacy_pmu_compat(true),
        &quiet,
    )
    .unwrap();
    for (i, &ref_v) in exp_qt1_pmu_ref.iter().enumerate() {
        // Combine AsymptoticLimits stops its binary search at ~0.005 absolute / 0.5% relative step
        assert_close(
            lim_qt1_pmu_legacy.expected[i],
            ref_v,
            7e-3,
            6e-3,
            &format!("W2-O2 strong qt1 Pmu legacy exp[{i}]"),
        );
    }

    // Under qtilde=0 + rule=Pmu on the 2.2-sigma deficit, p_mu(0) = 0.014 < 0.05,
    // so the exact crossing p_mu(r) = 0.05 lies cleanly at negative r < 0!
    let lim_qt0_pmu = limits_with(
        &m_strong,
        &LimitsOptions::default()
            .with_qtilde(false)
            .with_rule(LimitRule::Pmu)
            .with_observed_only(true),
        &quiet,
    )
    .unwrap();
    let r_neg_pmu = lim_qt0_pmu.observed.unwrap();
    assert!(
        r_neg_pmu < 0.0 && r_neg_pmu > -1.06,
        "expected exact negative Pmu crossing in (-1.06, 0), got {r_neg_pmu}"
    );
    let sp_check = single_point(
        &m_strong,
        r_neg_pmu,
        &LimitsOptions::default()
            .with_qtilde(false)
            .with_rule(LimitRule::Pmu)
            .with_observed_only(true),
        &quiet,
    )
    .unwrap();
    assert_close(
        sp_check.clsb,
        0.05,
        1e-6,
        1e-6,
        "W2-O2 exact Pmu(r_lim) == 0.05",
    );

    // 4. singlePoint r = 0.8 across all 4 (qtilde x rule) combinations
    let sp_qt1_cls = single_point(
        &m_strong,
        0.8,
        &LimitsOptions::default()
            .with_qtilde(true)
            .with_rule(LimitRule::Cls),
        &quiet,
    )
    .unwrap();
    assert_close(
        sp_qt1_cls.cls,
        0.0100766106,
        3e-4,
        1e-2,
        "W2-O2 sp(0.8) qt1 CLs obs",
    );
    let sp_exp_cls_ref = [
        0.0127121099,
        0.0445878969,
        0.1453972355,
        0.3835843384,
        0.7106282296,
    ];
    for (i, &ref_v) in sp_exp_cls_ref.iter().enumerate() {
        assert_close(
            sp_qt1_cls.expected[i],
            ref_v,
            5e-4,
            5e-3,
            &format!("W2-O2 sp(0.8) qt1 CLs exp[{i}]"),
        );
    }

    let sp_qt0_cls = single_point(
        &m_strong,
        0.8,
        &LimitsOptions::default()
            .with_qtilde(false)
            .with_rule(LimitRule::Cls),
        &quiet,
    )
    .unwrap();
    assert_close(
        sp_qt0_cls.cls,
        0.0095869642,
        3e-4,
        1e-2,
        "W2-O2 sp(0.8) qt0 CLs obs",
    );

    let sp_qt1_pmu = single_point(
        &m_strong,
        0.8,
        &LimitsOptions::default()
            .with_qtilde(true)
            .with_rule(LimitRule::Pmu),
        &quiet,
    )
    .unwrap();
    assert_close(
        sp_qt1_pmu.clsb,
        0.0001656991,
        2e-5,
        3e-2,
        "W2-O2 sp(0.8) qt1 Pmu obs",
    );
    let sp_exp_pmu_ref = [
        0.0003178027,
        0.0071340635,
        0.0726986178,
        0.3222108443,
        0.6928625239,
    ];
    for (i, &ref_v) in sp_exp_pmu_ref.iter().enumerate() {
        assert_close(
            sp_qt1_pmu.expected[i],
            ref_v,
            5e-4,
            5e-3,
            &format!("W2-O2 sp(0.8) qt1 Pmu exp[{i}]"),
        );
    }

    let sp_qt0_pmu = single_point(
        &m_strong,
        0.8,
        &LimitsOptions::default()
            .with_qtilde(false)
            .with_rule(LimitRule::Pmu),
        &quiet,
    )
    .unwrap();
    assert_close(
        sp_qt0_pmu.clsb,
        0.0001436458,
        2e-5,
        3e-2,
        "W2-O2 sp(0.8) qt0 Pmu obs",
    );

    // 5. Moderate deficit card (best_r = -0.361324): positive observed limits under BOTH CLs and Pmu!
    let mut m_mod = write_o2_card("mod", &[117.0, 76.0, 41.0, 22.0]);
    m_mod.bounds[r_idx] = (-5.0, 5.0);
    let mod_qt1_cls = limits_with(
        &m_mod,
        &LimitsOptions::default()
            .with_qtilde(true)
            .with_rule(LimitRule::Cls),
        &quiet,
    )
    .unwrap();
    let mod_qt0_cls = limits_with(
        &m_mod,
        &LimitsOptions::default()
            .with_qtilde(false)
            .with_rule(LimitRule::Cls)
            .with_observed_only(true),
        &quiet,
    )
    .unwrap();
    let mod_qt1_pmu = limits_with(
        &m_mod,
        &LimitsOptions::default()
            .with_qtilde(true)
            .with_rule(LimitRule::Pmu),
        &quiet,
    )
    .unwrap();
    let mod_qt0_pmu = limits_with(
        &m_mod,
        &LimitsOptions::default()
            .with_qtilde(false)
            .with_rule(LimitRule::Pmu)
            .with_observed_only(true),
        &quiet,
    )
    .unwrap();
    assert_close(
        mod_qt1_cls.observed.unwrap(),
        0.8767989549,
        4e-3,
        5e-3,
        "W2-O2 mod qt1 CLs obs",
    );
    assert_close(
        mod_qt0_cls.observed.unwrap(),
        0.8757044756,
        4e-3,
        5e-3,
        "W2-O2 mod qt0 CLs obs",
    );
    assert_close(
        mod_qt1_pmu.observed.unwrap(),
        0.5241702397,
        4e-3,
        5e-3,
        "W2-O2 mod qt1 Pmu obs",
    );
    assert_close(
        mod_qt0_pmu.observed.unwrap(),
        0.5223049366,
        4e-3,
        5e-3,
        "W2-O2 mod qt0 Pmu obs",
    );
    assert_close(
        mod_qt1_pmu.expected[2],
        0.9257812500,
        5e-3,
        5e-3,
        "W2-O2 mod qt1 Pmu exp0",
    );

    // 6. Asymptotic limit_from_grid interpolation round-trip on moderate deficit
    let grid_rs = [0.2, 0.5, 0.7, 0.9, 1.2, 1.7, 2.5];
    let grid_pts: Vec<_> = grid_rs
        .iter()
        .map(|&rv| {
            single_point(
                &m_mod,
                rv,
                &LimitsOptions::default()
                    .with_qtilde(true)
                    .with_rule(LimitRule::Cls),
                &quiet,
            )
            .unwrap()
        })
        .collect();
    let from_grid = asym_limit_from_grid(&grid_pts, 0.95, LimitRule::Cls).unwrap();
    assert_close(
        from_grid.observed.unwrap(),
        mod_qt1_cls.observed.unwrap(),
        2e-2,
        2e-2,
        "W2-O2 limit_from_grid obs",
    );
    assert_close(
        from_grid.expected[2],
        mod_qt1_cls.expected[2],
        2e-2,
        2e-2,
        "W2-O2 limit_from_grid exp0",
    );
}

// ============================================================================
// Suite W2-O3: Multi-bin TH1D + autoMCStats + Tikhonov Unfolding
//              (unfold unreg & delta=0.25, scan_regularization, bias_test)
// ============================================================================

#[test]
fn oracle_w2_o3_tikhonov_unfolding_scan_and_bias() {
    let tmp = TempDir::new("o3");
    let edges = [0.0, 50.0, 100.0, 200.0, 400.0];
    write_root_hists(
        &tmp.path().join("shapes_w2o3.root"),
        vec![
            make_th1d(
                "data_obs",
                &edges,
                &[110.0, 102.0, 108.0, 58.0],
                &[
                    110.0_f64.sqrt(),
                    102.0_f64.sqrt(),
                    108.0_f64.sqrt(),
                    58.0_f64.sqrt(),
                ],
            ),
            make_th1d(
                "truth_0",
                &edges,
                &[42.0, 18.0, 3.0, 0.5],
                &[1.4, 0.9, 0.4, 0.2],
            ),
            make_th1d(
                "truth_0_jesUp",
                &edges,
                &[40.0, 19.5, 3.5, 0.6],
                &[1.4, 0.9, 0.4, 0.2],
            ),
            make_th1d(
                "truth_0_jesDown",
                &edges,
                &[44.0, 16.6, 2.6, 0.4],
                &[1.4, 0.9, 0.4, 0.2],
            ),
            make_th1d(
                "truth_1",
                &edges,
                &[16.0, 46.0, 18.0, 2.5],
                &[0.9, 1.5, 0.9, 0.4],
            ),
            make_th1d(
                "truth_1_jesUp",
                &edges,
                &[15.0, 44.5, 19.6, 2.9],
                &[0.9, 1.5, 0.9, 0.4],
            ),
            make_th1d(
                "truth_1_jesDown",
                &edges,
                &[17.0, 47.4, 16.5, 2.2],
                &[0.9, 1.5, 0.9, 0.4],
            ),
            make_th1d(
                "truth_2",
                &edges,
                &[2.5, 17.0, 40.0, 15.0],
                &[0.4, 0.9, 1.4, 0.8],
            ),
            make_th1d(
                "truth_2_jesUp",
                &edges,
                &[2.2, 16.0, 39.0, 16.6],
                &[0.4, 0.9, 1.4, 0.8],
            ),
            make_th1d(
                "truth_2_jesDown",
                &edges,
                &[2.8, 18.0, 41.0, 13.5],
                &[0.4, 0.9, 1.4, 0.8],
            ),
            make_th1d(
                "truth_3",
                &edges,
                &[0.5, 2.5, 14.0, 34.0],
                &[0.2, 0.4, 0.8, 1.3],
            ),
            make_th1d(
                "truth_3_jesUp",
                &edges,
                &[0.4, 2.2, 13.2, 36.2],
                &[0.2, 0.4, 0.8, 1.3],
            ),
            make_th1d(
                "truth_3_jesDown",
                &edges,
                &[0.6, 2.8, 14.8, 31.9],
                &[0.2, 0.4, 0.8, 1.3],
            ),
            make_th1d(
                "bkg",
                &edges,
                &[35.0, 28.0, 20.0, 12.0],
                &[2.0, 1.8, 1.5, 1.1],
            ),
            make_th1d(
                "bkg_jesUp",
                &edges,
                &[33.5, 29.0, 21.5, 13.2],
                &[2.0, 1.8, 1.5, 1.1],
            ),
            make_th1d(
                "bkg_jesDown",
                &edges,
                &[36.5, 27.0, 18.6, 10.9],
                &[2.0, 1.8, 1.5, 1.1],
            ),
        ],
    );

    let card_path = tmp.path().join("card_unfold.txt");
    std::fs::write(
        &card_path,
        "\
imax 1
jmax 4
kmax *
shapes * * shapes_w2o3.root $PROCESS $PROCESS_$SYSTEMATIC
bin          reco
observation  -1
bin          reco     reco     reco     reco     reco
process      truth_0  truth_1  truth_2  truth_3  bkg
process      -3       -2       -1       0        1
rate         -1       -1       -1       -1       -1
lumi         lnN      1.025    1.025    1.025    1.025    1.025
bkg_norm     lnN      -        -        -        -        1.08
jes          shape    1.0      1.0      1.0      1.0      1.0
reco autoMCStats 0 0 1
",
    )
    .unwrap();

    let (_card, model) = load(&card_path.to_string_lossy(), "120", &quiet).unwrap();
    let truth_pois = vec![
        "r_truth_0".to_string(),
        "r_truth_1".to_string(),
        "r_truth_2".to_string(),
        "r_truth_3".to_string(),
    ];

    // 1. Unregularized unfolding vs live Combine multiSignalModel
    //    (strategy-2 MLE values match to 8 digits; strategy-0 covariance avoids Minuit2 strategy-2's
    //     scalar-NLL saturated-fit Hesse overshoot that inflated lumi err to 1.0115 > 1.0!)
    let unreg_cfg = UnfoldConfig::new(truth_pois.clone(), RegOrder::Second, None);
    let unreg = unfold(&model, &unreg_cfg, &quiet).unwrap();
    let ref_unreg_val = [1.55099545, 0.32600227, 1.75004532, 0.53408285];
    let ref_unreg_err = [0.38149335, 0.40186332, 0.44965083, 0.37682948];
    let ref_unreg_cov = [
        [0.14566491, -0.10252620, 0.06540075, -0.04750074],
        [-0.10252620, 0.16166313, -0.12728797, 0.07002717],
        [0.06540075, -0.12728797, 0.20243104, -0.11746036],
        [-0.04750074, 0.07002717, -0.11746036, 0.14212894],
    ];
    let ref_unreg_gcc = [0.69031664, 0.82977327, 0.82737333, 0.70334094];
    for i in 0..4 {
        assert_close(
            unreg.values[i],
            ref_unreg_val[i],
            1e-3,
            1e-3,
            &format!("W2-O3 unreg val[{i}]"),
        );
        assert_close(
            unreg.errors[i],
            ref_unreg_err[i],
            2e-3,
            5e-3,
            &format!("W2-O3 unreg err[{i}]"),
        );
        assert_close(
            unreg.global_correlations[i],
            ref_unreg_gcc[i],
            3e-3,
            5e-3,
            &format!("W2-O3 unreg gcc[{i}]"),
        );
        for (j, &ref_c) in ref_unreg_cov[i].iter().enumerate() {
            assert_close(
                unreg.covariance[(i, j)],
                ref_c,
                2e-3,
                1e-2,
                &format!("W2-O3 unreg cov[{i},{j}]"),
            );
        }
    }
    assert_close(
        unreg.mean_global_corr,
        0.7627010449,
        3e-3,
        5e-3,
        "W2-O3 unreg mean_gcc",
    );

    // 2. Tikhonov 2nd-order regularized unfolding (delta = 0.25) vs live Combine constr (strategy 2)
    let reg_cfg = UnfoldConfig::new(truth_pois.clone(), RegOrder::Second, Some(0.25));
    let reg = unfold(&model, &reg_cfg, &quiet).unwrap();
    let ref_reg_val = [1.10576573, 1.03764455, 1.02614959, 0.97991505];
    let ref_reg_err = [0.21704865, 0.13243330, 0.13148531, 0.23082549];
    let ref_reg_cov = [
        [0.04682360, 0.01060822, -0.00779504, -0.01786972],
        [0.01060822, 0.01744611, 0.00518640, -0.00872650],
        [-0.00779504, 0.00518640, 0.01730254, 0.01165055],
        [-0.01786972, -0.00872650, 0.01165055, 0.05348055],
    ];
    let ref_reg_gcc = [0.55171537, 0.63901186, 0.64099583, 0.57132713];
    for i in 0..4 {
        assert_close(
            reg.values[i],
            ref_reg_val[i],
            1e-3,
            1e-3,
            &format!("W2-O3 reg val[{i}]"),
        );
        assert_close(
            reg.errors[i],
            ref_reg_err[i],
            2e-3,
            5e-3,
            &format!("W2-O3 reg err[{i}]"),
        );
        assert_close(
            reg.global_correlations[i],
            ref_reg_gcc[i],
            3e-3,
            5e-3,
            &format!("W2-O3 reg gcc[{i}]"),
        );
        for (j, &ref_c) in ref_reg_cov[i].iter().enumerate() {
            assert_close(
                reg.covariance[(i, j)],
                ref_c,
                1.5e-3,
                1.5e-2,
                &format!("W2-O3 reg cov[{i},{j}]"),
            );
        }
    }
    assert_close(
        reg.mean_global_corr,
        0.6007625460,
        3e-3,
        5e-3,
        "W2-O3 reg mean_gcc",
    );
    assert_close(reg.tau, 16.0, 1e-12, 0.0, "W2-O3 reg tau");

    // 3. Regularization scan: optimal delta strictly reduces mean_global_corr + L-curve corner found
    let deltas = [0.05, 0.1, 0.2, 0.25, 0.4, 0.7, 1.2, 2.5, 5.0];
    let scan = scan_regularization(&model, &unreg_cfg, &deltas, &quiet).unwrap();
    assert_eq!(scan.points.len(), deltas.len());
    assert!(scan.min_mean_global_corr < scan.unregularized.mean_global_corr);
    // Square 4-reco x 4-truth card has unregularized data_deviance ≈ 0, so no positive L-curve corner (`VAL-03`).
    assert!(scan.l_curve_corner_delta.is_none());
    assert!(scan.warnings.iter().any(|w| w.contains("deviance")));
    // Monotonic L-curve trade-off: as delta increases (tau decreases), data_deviance decreases and reg_norm_sq increases
    assert!(scan.points.first().unwrap().data_deviance > scan.points.last().unwrap().data_deviance);
    assert!(scan.points.first().unwrap().reg_norm_sq < scan.points.last().unwrap().reg_norm_sq);

    // 4. Bias closure test:
    //    - Unregularized on curved spectrum -> exact zero bias!
    //    - 2nd-order Tikhonov on linear ramp [0.8, 1.0, 1.2, 1.4] -> zero curvature => exact zero bias!
    //    - 2nd-order Tikhonov on curved spectrum [1.3, 0.8, 0.9, 1.4] -> measurable non-zero bias!
    let curved = [1.3, 0.8, 0.9, 1.4];
    let linear = [0.8, 1.0, 1.2, 1.4];
    let b_unreg = bias_test(&model, &unreg_cfg, &curved, &quiet).unwrap();
    assert!(
        b_unreg.max_abs_bias < 1e-5,
        "unreg bias = {}",
        b_unreg.max_abs_bias
    );
    let b_lin = bias_test(&model, &reg_cfg, &linear, &quiet).unwrap();
    assert!(
        b_lin.max_abs_bias < 1e-5,
        "linear ramp bias = {}",
        b_lin.max_abs_bias
    );
    let b_curv = bias_test(&model, &reg_cfg, &curved, &quiet).unwrap();
    assert!(b_curv.max_abs_bias > 0.1 && b_curv.chi2_bias > 1.0);

    // 5. Migration matrix diagnostics
    let mig = migration_matrix(
        &model,
        &[
            "truth_0".to_string(),
            "truth_1".to_string(),
            "truth_2".to_string(),
            "truth_3".to_string(),
        ],
        None,
    )
    .unwrap();
    assert_eq!(mig.yields.nrows(), 4);
    assert_eq!(mig.yields.ncols(), 4);
    for col in 0..4 {
        let sum: f64 = (0..4).map(|r| mig.response[(r, col)]).sum();
        assert_close(sum, 1.0, 1e-12, 0.0, &format!("response col {col} sum"));
    }
    for row in 0..4 {
        let sum: f64 = (0..4).map(|c| mig.purity[(row, c)]).sum();
        assert_close(sum, 1.0, 1e-12, 0.0, &format!("purity row {row} sum"));
    }
    assert!(mig.condition_number > 2.0 && mig.condition_number.is_finite());
}

// ============================================================================
// Suite W2-O4: --channel-masks CR-only fit + PostFitShapes SR extrapolation
//              + 2-bin CR->SR transfer factors + 2-bin 4-region ABCD
// ============================================================================

#[test]
fn oracle_w2_o4_channel_masks_postfit_extrapolation_and_abcd() {
    let tmp = TempDir::new("o4");
    let edges3 = [0.0, 100.0, 200.0, 400.0];
    write_root_hists(
        &tmp.path().join("shapes_w2o4_mask.root"),
        vec![
            make_th1d(
                "SR_data_obs",
                &edges3,
                &[52.0, 46.0, 35.0],
                &[52.0_f64.sqrt(), 46.0_f64.sqrt(), 35.0_f64.sqrt()],
            ),
            make_th1d("SR_sig", &edges3, &[5.0, 14.0, 18.0], &[0.5, 0.8, 0.9]),
            make_th1d(
                "SR_sig_jesUp",
                &edges3,
                &[4.6, 14.8, 19.6],
                &[0.5, 0.8, 0.9],
            ),
            make_th1d(
                "SR_sig_jesDown",
                &edges3,
                &[5.4, 13.2, 16.5],
                &[0.5, 0.8, 0.9],
            ),
            make_th1d("SR_bkg", &edges3, &[40.0, 25.0, 12.0], &[2.0, 1.5, 1.0]),
            make_th1d(
                "SR_bkg_jesUp",
                &edges3,
                &[37.5, 26.8, 13.8],
                &[2.0, 1.5, 1.0],
            ),
            make_th1d(
                "SR_bkg_jesDown",
                &edges3,
                &[42.5, 23.3, 10.4],
                &[2.0, 1.5, 1.0],
            ),
            make_th1d(
                "CR_data_obs",
                &edges3,
                &[252.0, 206.0, 142.0],
                &[252.0_f64.sqrt(), 206.0_f64.sqrt(), 142.0_f64.sqrt()],
            ),
            make_th1d("CR_bkg", &edges3, &[240.0, 175.0, 110.0], &[6.0, 5.0, 4.0]),
            make_th1d(
                "CR_bkg_jesUp",
                &edges3,
                &[226.0, 184.0, 124.0],
                &[6.0, 5.0, 4.0],
            ),
            make_th1d(
                "CR_bkg_jesDown",
                &edges3,
                &[254.0, 166.0, 97.0],
                &[6.0, 5.0, 4.0],
            ),
        ],
    );

    let card_mask = tmp.path().join("card_mask.txt");
    std::fs::write(
        &card_mask,
        "\
imax 2
jmax 1
kmax *
shapes * * shapes_w2o4_mask.root $CHANNEL_$PROCESS $CHANNEL_$PROCESS_$SYSTEMATIC
bin          SR    CR
observation  -1    -1
bin          SR    SR    CR
process      sig   bkg   bkg
process      0     1     1
rate         -1    -1    -1
lumi         lnN   1.025 1.025 1.025
bkg_norm     lnN   -     1.12  1.12
jes          shape 1.0   1.0   1.0
SR autoMCStats 0 0 1
CR autoMCStats 0 0 1
",
    )
    .unwrap();

    // --- Part A: CR-only masked fit + PostFitShapes SR extrapolation ---
    let (_card, mut m_mask, edges_vec) = build_with_edges(&card_mask);
    let parsed_masks = parse_channel_masks("mask_SR=1").unwrap();
    let touched = apply_channel_masks(&mut m_mask, &parsed_masks).unwrap();
    assert_eq!(touched, 3);
    assert_eq!(masked_bin_count(&m_mask), 3);
    assert_eq!(masked_channels(&m_mask), vec!["SR".to_string()]);

    let fit_b = fit(&m_mask, &[("r".into(), 0.0)], None, &quiet).unwrap();
    assert!(fit_b.converged);
    let pull = |name: &str| {
        let p = fit_b.names.iter().position(|n| n == name).unwrap();
        (fit_b.values[p], fit_b.errors[p])
    };
    assert_close(
        pull("bkg_norm").0,
        0.87628516,
        1.5e-3,
        2e-3,
        "W2-O4 mask bkg_norm val",
    );
    assert_close(
        pull("bkg_norm").1,
        0.41418216,
        2e-3,
        5e-3,
        "W2-O4 mask bkg_norm err",
    );
    assert_close(
        pull("jes").0,
        0.85897353,
        1.5e-3,
        2e-3,
        "W2-O4 mask jes val",
    );
    assert_close(pull("jes").1, 0.51622892, 2e-3, 5e-3, "W2-O4 mask jes err");
    assert_close(
        pull("lumi").0,
        0.19096400,
        1.5e-3,
        5e-3,
        "W2-O4 mask lumi val",
    );
    assert_close(
        pull("lumi").1,
        0.98013893,
        2e-3,
        3e-3,
        "W2-O4 mask lumi err",
    );

    // Verify masked SR BB-lite shifts are exactly 0 (unpulled), while CR BB-lite shifts match Combine!
    let (_exp_counts, bb_shifts) = m_mask.expected(&fit_b.point);
    assert_close(bb_shifts[0], 0.0, 1e-12, 0.0, "W2-O4 mask SR bb0");
    assert_close(bb_shifts[1], 0.0, 1e-12, 0.0, "W2-O4 mask SR bb1");
    assert_close(bb_shifts[2], 0.0, 1e-12, 0.0, "W2-O4 mask SR bb2");
    assert_close(bb_shifts[3], -0.02263038, 1e-3, 5e-3, "W2-O4 mask CR bb0");
    assert_close(bb_shifts[4], 0.07810860, 1e-3, 5e-3, "W2-O4 mask CR bb1");
    assert_close(bb_shifts[5], 0.19089548, 1e-3, 5e-3, "W2-O4 mask CR bb2");

    // PostFitShapes SR extrapolation using the CR-only fit!
    let pfs = compute_postfit_shapes_from_fits(
        &m_mask,
        Some(&edges_vec),
        Some(&fit_b),
        None,
        &PostFitShapesOptions {
            include_prefit: true,
            include_fit_b: true,
            include_fit_s: false,
            covariance: true,
            ..PostFitShapesOptions::default()
        },
    )
    .unwrap();
    let sr_post = pfs.channel("postfit", "SR").unwrap();
    let cr_post = pfs.channel("postfit", "CR").unwrap();
    let ref_sr_val = [42.007782, 29.453337, 15.027561];
    let ref_sr_err = [3.350548, 2.165718, 1.551393];
    let ref_cr_val = [252.849838, 203.187180, 136.231613];
    for b in 0..3 {
        assert_close(
            sr_post.total_bkg.values[b],
            ref_sr_val[b],
            5e-2,
            2e-3,
            &format!("W2-O4 SR postfit bkg[{b}]"),
        );
        assert_close(
            sr_post.total_bkg.errors[b],
            ref_sr_err[b],
            0.15,
            5e-2,
            &format!("W2-O4 SR postfit err[{b}]"),
        );
        assert_close(
            cr_post.total_bkg.values[b],
            ref_cr_val[b],
            0.1,
            1e-3,
            &format!("W2-O4 CR postfit bkg[{b}]"),
        );
    }

    // --- Part B: 2-bin-per-region CR -> SR transfer-factor model with systematic uncertainty ---
    let edges2 = [0.0, 100.0, 250.0];
    write_root_hists(
        &tmp.path().join("shapes_w2o4_tf.root"),
        vec![
            make_th1d(
                "CR_data_obs",
                &edges2,
                &[412.0, 215.0],
                &[412.0_f64.sqrt(), 215.0_f64.sqrt()],
            ),
            make_th1d("CR_qcd", &edges2, &[400.0, 200.0], &[0.0, 0.0]),
            make_th1d("CR_ewk", &edges2, &[12.0, 8.0], &[0.0, 0.0]),
            make_th1d(
                "SR_data_obs",
                &edges2,
                &[118.0, 52.0],
                &[118.0_f64.sqrt(), 52.0_f64.sqrt()],
            ),
            make_th1d("SR_sig", &edges2, &[10.0, 14.0], &[0.0, 0.0]),
            make_th1d("SR_qcd", &edges2, &[100.0, 30.0], &[0.0, 0.0]),
            make_th1d("SR_ewk", &edges2, &[6.0, 4.0], &[0.0, 0.0]),
        ],
    );
    let card_tf = tmp.path().join("card_tf.txt");
    std::fs::write(
        &card_tf,
        "\
imax 2
jmax 2
kmax *
shapes * * shapes_w2o4_tf.root $CHANNEL_$PROCESS
bin          CR     SR
observation  -1     -1
bin          CR     CR     SR     SR     SR
process      qcd    ewk    sig    qcd    ewk
process      1      2      0      1      2
rate         -1     -1     -1     -1     -1
lumi         lnN    -      1.025  1.025  -      1.025
ewk_norm     lnN    -      1.10   -      -      1.10
",
    )
    .unwrap();
    let (_c_tf, mut m_tf) = load(&card_tf.to_string_lossy(), "120", &quiet).unwrap();
    let mut tf_spec = TransferRegionSpec::simple(
        "qcd",
        RegionTarget::channel("CR"),
        RegionTarget::channel("SR"),
        vec![
            "0.25 * pow(1.08, tf_sys)".into(),
            "0.15 * pow(1.12, tf_sys)".into(),
        ],
    );
    tf_spec
        .extra_params
        .push(TransferParamSpec::gaussian("tf_sys", 0.0, 1.0));
    let tf_sum = apply_transfer_factors(&mut m_tf, &tf_spec).unwrap();
    assert_eq!(tf_sum.n_bins, 2);
    assert_eq!(tf_sum.linked_cells, 2);
    let r_tf_idx = m_tf.primary_poi();
    m_tf.bounds[r_tf_idx] = (-5.0, 10.0);

    let fit_tf = fit(&m_tf, &[], None, &quiet).unwrap();
    assert!(fit_tf.converged);
    check_analytic_gradient("W2-O4 TF", &m_tf, &fit_tf.point, 1e-6, 1e-5, 1e-5);
    let tf_val = |name: &str| {
        let p = fit_tf.names.iter().position(|n| n == name).unwrap();
        (fit_tf.values[p], fit_tf.errors[p])
    };
    // Combine MultiDimFit sets Minuit ErrorDef = 0.5 * chi2_inv(0.68, 1) = 0.49447324, scaling all
    // Hesse errors by sqrt(2 * 0.49447324) = 0.9944579 relative to exact 1-sigma (ErrorDef = 0.5).
    let combine_mdf_scale = (2.0 * hep_combine::multidim::DELTA_NLL_68_COMBINE).sqrt();
    assert_close(tf_val("r").0, 1.20986310, 5e-4, 5e-4, "W2-O4 TF r val");
    assert_close(
        tf_val("r").1 * combine_mdf_scale,
        0.58076065,
        1.5e-3,
        3e-3,
        "W2-O4 TF r err (scaled to MDF 68%)",
    );
    assert_close(
        tf_val("tf_bin_0").0,
        399.94563355,
        5e-2,
        2e-4,
        "W2-O4 TF bin0 val",
    );
    assert_close(
        tf_val("tf_bin_0").1 * combine_mdf_scale,
        18.87731953,
        5e-2,
        2e-3,
        "W2-O4 TF bin0 err (scaled to MDF 68%)",
    );
    assert_close(
        tf_val("tf_bin_1").0,
        207.01165898,
        5e-2,
        2e-4,
        "W2-O4 TF bin1 val",
    );
    assert_close(
        tf_val("tf_bin_1").1 * combine_mdf_scale,
        14.51237971,
        5e-2,
        2e-3,
        "W2-O4 TF bin1 err (scaled to MDF 68%)",
    );
    assert_close(
        tf_val("tf_sys").0,
        -0.00279198,
        1e-3,
        1e-2,
        "W2-O4 TF tf_sys val",
    );
    assert_close(
        tf_val("tf_sys").1 * combine_mdf_scale,
        0.91694593,
        1e-2,
        1.5e-2,
        "W2-O4 TF tf_sys err",
    );

    // --- Part C: 2-bin-per-region 4-region ABCD model with kappa systematic ---
    let card_abcd = tmp.path().join("card_abcd.txt");
    std::fs::write(
        &card_abcd,
        "\
imax 8
jmax 1
kmax *
bin          A_b0  A_b1  B_b0  B_b1  C_b0  C_b1  D_b0  D_b1
observation  200   120   80    50    100   60    55    42
bin          A_b0  A_b1  B_b0  B_b1  C_b0  C_b1  D_b0  D_b0  D_b1  D_b1
process      qcd   qcd   qcd   qcd   qcd   qcd   sig   qcd   sig   qcd
process      1     1     1     1     1     1     0     1     0     1
rate         200   120   80    50    100   60    12.0  40.0  15.0  25.0
lumi         lnN   -     -     -     -     -     -     1.025 -     1.025 -
",
    )
    .unwrap();
    let (_c_abcd, mut m_abcd) = load(&card_abcd.to_string_lossy(), "120", &quiet).unwrap();
    let mut abcd_spec = AbcdSpec::d_from_abc(
        "qcd",
        RegionTarget::bins(["A_b0", "A_b1"]),
        RegionTarget::bins(["B_b0", "B_b1"]),
        RegionTarget::bins(["C_b0", "C_b1"]),
        RegionTarget::bins(["D_b0", "D_b1"]),
    );
    abcd_spec.kappa_exprs = vec!["pow(1.06, kappa_sys)".into()];
    abcd_spec
        .extra_params
        .push(TransferParamSpec::gaussian("kappa_sys", 0.0, 1.0));
    let abcd_sum = apply_abcd(&mut m_abcd, &abcd_spec).unwrap();
    assert_eq!(abcd_sum.n_bins, 2);
    assert_eq!(abcd_sum.linked_cells, 2);
    let r_abcd_idx = m_abcd.primary_poi();
    m_abcd.bounds[r_abcd_idx] = (-5.0, 10.0);

    let fit_abcd = fit(&m_abcd, &[], None, &quiet).unwrap();
    assert!(fit_abcd.converged);
    let av = |name: &str| {
        let p = fit_abcd.names.iter().position(|n| n == name).unwrap();
        (fit_abcd.values[p], fit_abcd.errors[p])
    };
    assert_close(av("r").0, 1.16750508, 3e-3, 3e-3, "W2-O4 ABCD r val");
    assert_close(
        av("r").1 * combine_mdf_scale,
        0.47834156,
        5e-3,
        1e-2,
        "W2-O4 ABCD r err (scaled to MDF 68%)",
    );
    assert_close(
        av("abcd_crd_bin_0").0,
        199.70968617,
        0.2,
        1e-3,
        "W2-O4 ABCD crd_0",
    );
    assert_close(
        av("abcd_crd_bin_1").0,
        120.21677065,
        0.2,
        1e-3,
        "W2-O4 ABCD crd_1",
    );
    assert_close(
        av("abcd_cr1_bin_0").0,
        80.42915357,
        0.1,
        1e-3,
        "W2-O4 ABCD cr1_0",
    );
    assert_close(
        av("abcd_cr2_bin_0").0,
        100.39034130,
        0.1,
        1e-3,
        "W2-O4 ABCD cr2_0",
    );
    assert_close(
        av("kappa_sys").1 * combine_mdf_scale,
        0.97952822,
        1e-2,
        1.5e-2,
        "W2-O4 ABCD kappa_sys err",
    );
    check_analytic_gradient("W2-O4 ABCD", &m_abcd, &fit_abcd.point, 1e-6, 1e-5, 1e-5);
}

// ============================================================================
// Suite W2-O5: Low-count shape + autoMCStats HybridNew (LHC, TEV, Pmu)
//              + FeldmanCousins + race-free HybridNewGrid merge
//              + Gross–Vitells LEE (arXiv:1005.1891)
// ============================================================================

#[test]
fn oracle_w2_o5_low_count_hybridnew_feldman_cousins_grid_and_lee() {
    let tmp = TempDir::new("o5");
    let edges = [0.0, 100.0, 250.0];
    write_root_hists(
        &tmp.path().join("shapes_w2o5.root"),
        vec![
            make_th1d("data_obs", &edges, &[3.0, 1.0], &[3.0_f64.sqrt(), 1.0]),
            make_th1d("sig", &edges, &[2.5, 2.0], &[0.25, 0.20]),
            make_th1d("sig_jesUp", &edges, &[2.3, 2.2], &[0.25, 0.20]),
            make_th1d("sig_jesDown", &edges, &[2.7, 1.8], &[0.25, 0.20]),
            make_th1d("bkg", &edges, &[2.2, 1.1], &[0.35, 0.22]),
            make_th1d("bkg_jesUp", &edges, &[2.0, 1.25], &[0.35, 0.22]),
            make_th1d("bkg_jesDown", &edges, &[2.4, 0.96], &[0.35, 0.22]),
        ],
    );
    let card_o5 = tmp.path().join("card_o5.txt");
    std::fs::write(
        &card_o5,
        "\
imax 1
jmax 1
kmax *
shapes * * shapes_w2o5.root $PROCESS $PROCESS_$SYSTEMATIC
bin          sr
observation  -1
bin          sr     sr
process      sig    bkg
process      0      1
rate         -1     -1
lumi         lnN    1.025  1.025
bkg_norm     lnN    -      1.15
jes          shape  1.0    1.0
sr autoMCStats 0 0 1
",
    )
    .unwrap();
    let (_c, model) = load(&card_o5.to_string_lossy(), "120", &quiet).unwrap();

    // 1. Exact observed test statistics vs live Combine HypoTestResult (2 * q_half)
    //    Note: Combine `--LHCmode LHC-feldman-cousins` uses `Profile` (`PL`, non-negative),
    //    while `LhcFc` (`signFlipDef = 2`, TOY-07) flips sign when hat_r > mu (r = 0.0).
    let q_lhc_15 = evaluate_test_stat(&model, TestStatKind::Lhc, 1.5).unwrap();
    assert_close(q_lhc_15, 4.7625357870, 3e-3, 1e-3, "W2-O5 q_LHC(1.5)");
    for &(rv, q_ref, sign_lhcfc) in &[
        (0.0, 0.0666767704, -1.0),
        (1.0, 2.3490397378, 1.0),
        (1.5, 4.7626950197, 1.0),
        (2.0, 7.5323590034, 1.0),
    ] {
        let q_prof = evaluate_test_stat(&model, TestStatKind::Profile, rv).unwrap();
        assert_close(q_prof, q_ref, 3e-3, 1e-3, &format!("W2-O5 q_Profile({rv})"));
        let q_fc = evaluate_test_stat(&model, TestStatKind::LhcFc, rv).unwrap();
        assert_close(
            q_fc,
            sign_lhcfc * q_ref,
            3e-3,
            1e-3,
            &format!("W2-O5 q_LHCFC({rv})"),
        );
    }

    // 2. HybridNew single-point LHC & TEV at r = 1.5 vs live Combine (2000 toys)
    let pt_lhc = eval_hypo_test(
        &model,
        1.5,
        &HybridNewOptions::default()
            .with_test_stat(TestStatKind::Lhc)
            .with_toy_mode(ToyMode::Frequentist)
            .with_rule(HybridRule::Cls)
            .with_toys_per_point(1500)
            .with_full_b_toys(true)
            .with_seed(4242),
    )
    .unwrap();
    assert_close(pt_lhc.cls, 0.030534, 0.015, 0.0, "W2-O5 LHC(1.5) CLs");
    assert_close(pt_lhc.clsb, 0.020000, 0.012, 0.0, "W2-O5 LHC(1.5) CLs+b");
    assert_close(pt_lhc.clb, 0.655000, 0.04, 0.0, "W2-O5 LHC(1.5) CLb");

    let pt_tev = eval_hypo_test(
        &model,
        1.5,
        &HybridNewOptions::default()
            .with_test_stat(TestStatKind::Tev)
            .with_toy_mode(ToyMode::Frequentist)
            .with_rule(HybridRule::Cls)
            .with_toys_per_point(1500)
            .with_full_b_toys(true)
            .with_seed(4242),
    )
    .unwrap();
    assert_close(pt_tev.cls, 0.041193, 0.015, 0.0, "W2-O5 TEV(1.5) CLs");
    assert_close(pt_tev.clsb, 0.028000, 0.012, 0.0, "W2-O5 TEV(1.5) CLs+b");
    assert_close(pt_tev.clb, 0.679728, 0.04, 0.0, "W2-O5 TEV(1.5) CLb");

    // 3. HybridNew 95% upper limits: LHC CLs, LHC Pmu, TEV CLs vs live Combine
    let lim_lhc_cls = hybrid_new_limit(
        &model,
        &HybridNewOptions::default()
            .with_test_stat(TestStatKind::Lhc)
            .with_toy_mode(ToyMode::Frequentist)
            .with_rule(HybridRule::Cls)
            .with_toys_per_point(2000)
            .with_r_abs_acc(0.0)
            .with_r_rel_acc(0.02)
            .with_cls_acc(0.005)
            .with_r_min(0.0)
            .with_r_max(5.0)
            .with_seed(1001),
        &quiet,
    )
    .unwrap();
    let lim_lhc_pmu = hybrid_new_limit(
        &model,
        &HybridNewOptions::default()
            .with_test_stat(TestStatKind::Lhc)
            .with_toy_mode(ToyMode::Frequentist)
            .with_rule(HybridRule::Pmu)
            .with_toys_per_point(2000)
            .with_r_abs_acc(0.0)
            .with_r_rel_acc(0.02)
            .with_cls_acc(0.005)
            .with_r_min(0.0)
            .with_r_max(5.0)
            .with_seed(1002),
        &quiet,
    )
    .unwrap();
    let lim_tev_cls = hybrid_new_limit(
        &model,
        &HybridNewOptions::default()
            .with_test_stat(TestStatKind::Tev)
            .with_toy_mode(ToyMode::Frequentist)
            .with_rule(HybridRule::Cls)
            .with_toys_per_point(2000)
            .with_r_abs_acc(0.0)
            .with_r_rel_acc(0.02)
            .with_cls_acc(0.005)
            .with_r_min(0.0)
            .with_r_max(5.0)
            .with_seed(1003),
        &quiet,
    )
    .unwrap();
    assert_close(
        lim_lhc_cls.observed,
        1.31784,
        0.08,
        0.06,
        "W2-O5 LHC CLs 95% limit",
    );
    assert_close(
        lim_lhc_pmu.observed,
        1.15996,
        0.08,
        0.06,
        "W2-O5 LHC Pmu 95% limit",
    );
    assert_close(
        lim_tev_cls.observed,
        1.33197,
        0.08,
        0.06,
        "W2-O5 TEV CLs 95% limit",
    );
    assert!(lim_lhc_pmu.observed < lim_lhc_cls.observed);

    // 4. FeldmanCousins 90% belt vs live Combine
    let fc_opts = FeldmanCousinsOptions {
        cl: 0.90,
        toys_per_point: 1000,
        toy_mode: ToyMode::Frequentist,
        seed: 7777,
        points: 9,
        r_min: 0.0,
        r_max: 2.0,
        ..FeldmanCousinsOptions::default()
    };
    let fc_p0 = feldman_cousins_point(&model, &[("r".into(), 0.0)], &fc_opts).unwrap();
    let fc_p10 = feldman_cousins_point(&model, &[("r".into(), 1.0)], &fc_opts).unwrap();
    let fc_p15 = feldman_cousins_point(&model, &[("r".into(), 1.5)], &fc_opts).unwrap();
    let fc_p20 = feldman_cousins_point(&model, &[("r".into(), 2.0)], &fc_opts).unwrap();
    assert!(fc_p0.in_belt && fc_p10.in_belt && !fc_p15.in_belt && !fc_p20.in_belt);
    assert_close(fc_p0.p_value, 0.368, 0.05, 0.0, "W2-O5 FC p(0.0)");
    assert_close(fc_p10.p_value, 0.1313, 0.035, 0.0, "W2-O5 FC p(1.0)");
    assert_close(fc_p15.p_value, 0.036, 0.02, 0.0, "W2-O5 FC p(1.5)");
    assert_close(fc_p20.p_value, 0.011, 0.015, 0.0, "W2-O5 FC p(2.0)");

    let fc_1d = feldman_cousins_1d(&model, &fc_opts, &quiet).unwrap();
    assert!(fc_1d.at_lower_boundary);
    assert_close(fc_1d.lower, 0.0, 1e-12, 0.0, "W2-O5 FC 90% lower");
    assert!(
        fc_1d.upper > 1.0 && fc_1d.upper < 1.45,
        "FC 90% upper = {}",
        fc_1d.upper
    );

    // 5. Race-free HybridNewGrid persistence, merge_grids exact pooling, and --expectedFromGrid
    let grid_rs = [0.6, 1.0, 1.35, 1.8, 2.5, 3.2];
    let mut g_a = HybridNewGrid::new(TestStatKind::Lhc, ToyMode::Frequentist);
    let mut g_b = HybridNewGrid::new(TestStatKind::Lhc, ToyMode::Frequentist);
    for &rv in &grid_rs {
        let pa = eval_hypo_test(
            &model,
            rv,
            &HybridNewOptions::default()
                .with_test_stat(TestStatKind::Lhc)
                .with_toy_mode(ToyMode::Frequentist)
                .with_toys_per_point(600)
                .with_full_b_toys(true)
                .with_seed(2001),
        )
        .unwrap();
        let pb = eval_hypo_test(
            &model,
            rv,
            &HybridNewOptions::default()
                .with_test_stat(TestStatKind::Lhc)
                .with_toy_mode(ToyMode::Frequentist)
                .with_toys_per_point(600)
                .with_full_b_toys(true)
                .with_seed(2002),
        )
        .unwrap();
        g_a.insert(pa);
        g_b.insert(pb);
    }
    let path_a = tmp.path().join("grid_a.json");
    let path_b = tmp.path().join("grid_b.json");
    save_grid(&g_a, &path_a).unwrap();
    save_grid(&g_b, &path_b).unwrap();
    let loaded_a = load_grid(&path_a).unwrap();
    let loaded_b = load_grid(&path_b).unwrap();
    let merged = merge_grids(&[loaded_a.clone(), loaded_b.clone()]);
    assert_eq!(merged.points.len(), grid_rs.len());
    assert_eq!(
        merged.total_toys(),
        loaded_a.total_toys() + loaded_b.total_toys()
    );

    // Verify exact pooled CLs at every r matches weighted average of tail counts!
    for idx in 0..grid_rs.len() {
        let pa = &loaded_a.points[idx];
        let pb = &loaded_b.points[idx];
        let pm = &merged.points[idx];
        assert_eq!(pm.q_sb.len(), pa.q_sb.len() + pb.q_sb.len());
        assert_eq!(pm.q_b.len(), pa.q_b.len() + pb.q_b.len());
        let expected_clsb = 0.5 * (pa.clsb + pb.clsb);
        let expected_clb = 0.5 * (pa.clb + pb.clb);
        let expected_cls = if expected_clb > 0.0 {
            expected_clsb / expected_clb
        } else {
            0.0
        };
        assert_close(pm.clsb, expected_clsb, 1e-12, 1e-12, "merged CLs+b");
        assert_close(pm.clb, expected_clb, 1e-12, 1e-12, "merged CLb");
        assert_close(pm.cls, expected_cls, 1e-12, 1e-12, "merged CLs");
    }

    // --expectedFromGrid quantiles strictly ordered and observed limit consistent!
    let (obs_grid_lim, _obs_err) =
        hybrid_limit_from_grid(&merged, 0.95, HybridRule::Cls, None).unwrap();
    assert_close(obs_grid_lim, 1.31784, 0.10, 0.08, "merged grid obs limit");
    let qs = [0.025, 0.16, 0.50, 0.84, 0.975];
    let exp_lims: Vec<f64> = qs
        .iter()
        .map(|&q| {
            hybrid_limit_from_grid(&merged, 0.95, HybridRule::Cls, Some(q))
                .unwrap()
                .0
        })
        .collect();
    for w in exp_lims.windows(2) {
        assert!(
            w[0] <= w[1] + 1e-9,
            "expectedFromGrid quantiles must be non-decreasing: {exp_lims:?}"
        );
    }

    // 6. Gross–Vitells LEE (arXiv:1005.1891): unsorted high-mass (> 999 GeV!) exact formula check
    let masses_unsorted = vec![
        1800.0, 200.0, 1200.0, 600.0, 2400.0, 400.0, 1500.0, 900.0, 2100.0, 100.0, 1100.0, 2600.0,
    ];
    // Sorted by mass: [100, 200, 400, 600, 900, 1100, 1200, 1500, 1800, 2100, 2400, 2600]
    // Assign q0 values so there are 4 exact upcrossings of c0 = 0.5 (including above 999 GeV!)
    // and peak Z_max = 4.0 (q0 = 16.0) at m = 1800 GeV:
    let q0_unsorted = vec![
        16.0, // 1800 (upcrossing #3)
        1.2,  // 200  (upcrossing #1)
        0.1,  // 1200 (below)
        2.5,  // 600  (upcrossing #2)
        3.2,  // 2400 (upcrossing #4, well above 999 GeV!)
        0.2,  // 400  (below)
        0.4,  // 1500 (below)
        0.3,  // 900  (below)
        0.0,  // 2100 (below)
        0.0,  // 100  (below)
        0.5,  // 1100 (exact touch at c0=0.5 -> NOT an upcrossing!)
        0.2,  // 2600 (below)
    ];
    assert_eq!(count_upcrossings(&masses_unsorted, &q0_unsorted, 0.5), 4);
    let scan = LeeInput::new(masses_unsorted, q0_unsorted).unwrap();
    assert_eq!(scan.peak(), Some((1800.0, 4.0)));

    let lee = lee_from_observed_scan(&scan, 0.5).unwrap();
    let expected_p_local = norm_sf(4.0);
    let expected_p_global = expected_p_local + 4.0 * (-0.5_f64 * (16.0 - 0.5)).exp();
    let expected_z_global = norm_isf(expected_p_global);
    assert_close(lee.p_local, expected_p_local, 1e-15, 1e-12, "LEE p_local");
    assert_close(lee.n_upcrossings, 4.0, 1e-12, 0.0, "LEE n_upcrossings");
    assert_close(
        lee.p_global,
        expected_p_global,
        1e-15,
        1e-12,
        "LEE p_global",
    );
    assert_close(
        lee.z_global,
        expected_z_global,
        1e-12,
        1e-12,
        "LEE z_global",
    );
    assert_close(
        lee.trial_factor,
        expected_p_global / expected_p_local,
        1e-12,
        1e-12,
        "LEE trial_factor",
    );

    // Multi-toy LEE aggregation & two-sided chi2 halving helper
    assert_close(
        chi2_to_one_sided_upcrossings(7.0),
        3.5,
        1e-12,
        0.0,
        "chi2 halving",
    );
    let toy_a = LeeInput::new(
        vec![100.0, 500.0, 1000.0, 1500.0, 2000.0],
        vec![0.0, 1.0, 0.0, 2.0, 0.0],
    )
    .unwrap();
    let toy_b = LeeInput::new(
        vec![100.0, 500.0, 1000.0, 1500.0, 2000.0],
        vec![0.0, 1.0, 0.0, 0.2, 0.0],
    )
    .unwrap();
    let toy_c = LeeInput::new(
        vec![100.0, 500.0, 1000.0, 1500.0, 2000.0],
        vec![0.0, 1.0, 0.0, 1.5, 2.0],
    )
    .unwrap();
    // Upcrossings of c0 = 0.5: [2, 1, 2] -> mean = 5/3, sem = sqrt(((1/9)+(4/9)+(1/9))/2 / 3) = sqrt(1/9) = 1/3
    let lee_toys = lee_from_toy_scans(4.0, &[toy_a, toy_b, toy_c], 0.5).unwrap();
    let direct = global_significance(4.0, 0.5, 5.0 / 3.0, 1.0 / 3.0);
    assert_close(
        lee_toys.n_upcrossings,
        5.0 / 3.0,
        1e-12,
        1e-12,
        "LEE toy mean",
    );
    assert_close(
        lee_toys.n_upcrossings_err,
        1.0 / 3.0,
        1e-12,
        1e-12,
        "LEE toy sem",
    );
    assert_close(
        lee_toys.p_global,
        direct.p_global,
        1e-15,
        1e-12,
        "LEE toy p_global",
    );
}

// ============================================================================
// Suite W2-O6: Built-in PhysicsModels (cVcF/K3, interferenceModel HH kl &
//              Lagrange 3-sample, STXStoSMEFT linear/linquad, DeclarativeModel)
//              + exact analytic gradients + multi-start find_minima
// ============================================================================

#[test]
fn oracle_w2_o6_physics_models_gradients_and_bimodal_find_minima() {
    let tmp = TempDir::new("o6");

    // --- Part A: cVcF (LHCHCGModels:K3, MH=125, 13TeV) vs live Combine ---
    let edges_h = [0.0, 100.0, 250.0];
    write_root_hists(
        &tmp.path().join("shapes_w2o6_higgs.root"),
        vec![
            make_th1d(
                "hgg_data_obs",
                &edges_h,
                &[132.0, 56.0],
                &[132.0_f64.sqrt(), 56.0_f64.sqrt()],
            ),
            make_th1d("hgg_ggH_hgg", &edges_h, &[22.0, 10.0], &[1.0, 0.6]),
            make_th1d("hgg_qqH_hgg", &edges_h, &[4.0, 14.0], &[0.4, 0.8]),
            make_th1d("hgg_bkg", &edges_h, &[95.0, 28.0], &[3.0, 1.8]),
            make_th1d(
                "hzz_data_obs",
                &edges_h,
                &[52.0, 28.0],
                &[52.0_f64.sqrt(), 28.0_f64.sqrt()],
            ),
            make_th1d("hzz_ggH_hzz", &edges_h, &[18.0, 6.0], &[0.9, 0.5]),
            make_th1d("hzz_qqH_hzz", &edges_h, &[3.0, 10.0], &[0.3, 0.7]),
            make_th1d("hzz_bkg", &edges_h, &[24.0, 10.0], &[1.5, 1.0]),
        ],
    );
    let card_higgs = tmp.path().join("card_higgs.txt");
    std::fs::write(
        &card_higgs,
        "\
imax 2
jmax *
kmax *
shapes * hgg_13TeV shapes_w2o6_higgs.root hgg_$PROCESS
shapes * hzz_13TeV shapes_w2o6_higgs.root hzz_$PROCESS
bin          hgg_13TeV  hzz_13TeV
observation  -1         -1
bin          hgg_13TeV  hgg_13TeV  hgg_13TeV  hzz_13TeV  hzz_13TeV  hzz_13TeV
process      ggH_hgg    qqH_hgg    bkg        ggH_hzz    qqH_hzz    bkg
process      -1         0          1          -1         0          1
rate         -1         -1         -1         -1         -1         -1
lumi         lnN   1.025  1.025  1.025  1.025  1.025  1.025
bkg_hgg      lnN   -      -      1.06   -      -      -
bkg_hzz      lnN   -      -      -      -      -      1.08
hgg_13TeV autoMCStats 0 0 1
hzz_13TeV autoMCStats 0 0 1
",
    )
    .unwrap();

    let (_ch, base_higgs) = load(&card_higgs.to_string_lossy(), "125", &quiet).unwrap();
    let mut m_cvcf = base_higgs.clone();
    let pm_cvcf = apply_physics_model(
        &mut m_cvcf,
        &PhysicsModelSpec::new(
            "HiggsAnalysis.CombinedLimit.HiggsCouplings:cVcF",
            vec![
                "mass=125".into(),
                "energy=13TeV".into(),
                "kVRange=0.01,2.0".into(),
            ],
        ),
    )
    .unwrap();
    assert_eq!(pm_cvcf.pois, vec!["kappa_V", "kappa_F"]);

    let fit_cvcf = fit(&m_cvcf, &[], None, &quiet).unwrap();
    assert!(fit_cvcf.converged);
    let cv_val = |f: &hep_combine::FitResult, name: &str| {
        let p = f.names.iter().position(|n| n == name).unwrap();
        (f.values[p], f.errors[p])
    };
    // Cross-checked against live Combine strategy-2 wide-bound Hesse (free of Minuit2 [-2,2] sine distortion)
    assert_close(
        cv_val(&fit_cvcf, "kappa_V").0,
        1.14809479,
        5e-4,
        5e-4,
        "W2-O6 cVcF kappa_V",
    );
    assert_close(
        cv_val(&fit_cvcf, "kappa_V").1,
        0.12526911,
        1e-3,
        5e-3,
        "W2-O6 cVcF kappa_V err",
    );
    assert_close(
        cv_val(&fit_cvcf, "kappa_F").0,
        1.29338073,
        5e-4,
        5e-4,
        "W2-O6 cVcF kappa_F",
    );
    assert_close(
        cv_val(&fit_cvcf, "kappa_F").1,
        0.44288009,
        1e-3,
        3e-3,
        "W2-O6 cVcF kappa_F err",
    );

    // Fixed SM (1,1) and wrong-sign (1.1, -0.9) 2dNLL vs live Combine
    let cvcf_sm = multi_dim_fit(
        &m_cvcf,
        &MultiDimOptions::default()
            .with_algo(MultiDimAlgo::Fixed)
            .with_fixed_point(vec![("kappa_V".into(), 1.0), ("kappa_F".into(), 1.0)]),
        &quiet,
    )
    .unwrap();
    assert_close(
        2.0 * cvcf_sm.points[1].delta_nll,
        1.56686568,
        3e-3,
        2e-3,
        "W2-O6 cVcF fixed SM 2dNLL",
    );
    let cvcf_neg = multi_dim_fit(
        &m_cvcf,
        &MultiDimOptions::default()
            .with_algo(MultiDimAlgo::Fixed)
            .with_fixed_point(vec![("kappa_V".into(), 1.1), ("kappa_F".into(), -0.9)]),
        &quiet,
    )
    .unwrap();
    assert_close(
        2.0 * cvcf_neg.points[1].delta_nll,
        22.84340477,
        2e-2,
        2e-3,
        "W2-O6 cVcF fixed (1.1,-0.9) 2dNLL",
    );

    // Analytic gradient check on cVcF at an off-minimum point
    let mut probe_cvcf = fit_cvcf.point.clone();
    let idx_kv = m_cvcf.index("kappa_V").unwrap();
    let idx_kf = m_cvcf.index("kappa_F").unwrap();
    probe_cvcf[idx_kv] = 1.05;
    probe_cvcf[idx_kf] = -0.85;
    check_analytic_gradient("W2-O6 cVcF", &m_cvcf, &probe_cvcf, 1e-6, 1e-5, 1e-5);

    // Multi-start find_minima on cVcF discovers BOTH +kappa_F global and -kappa_F local minima!
    let minima_cvcf = find_minima(&m_cvcf, &[], 16, 42, 1.5, &quiet).unwrap();
    assert!(
        minima_cvcf.len() >= 2,
        "cVcF should have >= 2 distinct minima (+kF and -kF), found {}",
        minima_cvcf.len()
    );
    assert_close(
        minima_cvcf[0].result.point[idx_kv],
        1.14813168,
        2e-3,
        2e-3,
        "W2-O6 cVcF global kV",
    );
    assert_close(
        minima_cvcf[0].result.point[idx_kf],
        1.29342051,
        3e-3,
        3e-3,
        "W2-O6 cVcF global kF",
    );
    let has_neg_kf = minima_cvcf
        .iter()
        .any(|m| (m.result.point[idx_kf] - (-0.83951432)).abs() < 0.02);
    assert!(
        has_neg_kf,
        "find_minima must discover secondary -kappa_F minimum"
    );

    // --- Part B: interferenceModel HH kl (JSON scalingData + DeclarativeModel TOML + Lagrange) ---
    // Note: Combine's CMSHistSum::injectExternalMorph scales signal yields by CMSInterferenceFunc
    // without scaling the signal's BB-lite bin error, whereas hep-combine's YieldScale::Expr scales
    // signal yield and signal MC error proportionally. Setting signal MC err=0 (while keeping bkg
    // autoMCStats active at [1.8, 1.4]) verifies exact apples-to-apples CMSInterferenceFunc parity!
    let edges_hh = [250.0, 450.0, 800.0];
    write_root_hists(
        &tmp.path().join("shapes_w2o6_hh.root"),
        vec![
            make_th1d(
                "data_obs",
                &edges_hh,
                &[52.0, 34.0],
                &[52.0_f64.sqrt(), 34.0_f64.sqrt()],
            ),
            make_th1d("ggHH", &edges_hh, &[15.0, 12.0], &[0.0, 0.0]),
            make_th1d("bkg", &edges_hh, &[30.0, 20.0], &[1.8, 1.4]),
        ],
    );
    let scaling_path = tmp.path().join("hh_scaling.json");
    std::fs::write(
        &scaling_path,
        r#"[
  {
    "channel": "hh_sr",
    "process": "ggHH",
    "parameters": ["c_box[1.0]", "kl[1.0,-10.0,15.0]"],
    "scaling": [
      [2.20, -0.75, 0.30],
      [1.70, -0.45, 0.20]
    ]
  }
]"#,
    )
    .unwrap();
    let card_hh = tmp.path().join("card_hh.txt");
    std::fs::write(
        &card_hh,
        "\
imax 1
jmax 1
kmax *
shapes * * shapes_w2o6_hh.root $PROCESS
bin          hh_sr
observation  -1
bin          hh_sr  hh_sr
process      ggHH   bkg
process      0      1
rate         -1     -1
lumi         lnN    1.025  1.025
bkg_norm     lnN    -      1.08
hh_sr autoMCStats 0 0 1
",
    )
    .unwrap();
    let (_chh, base_hh) = load(&card_hh.to_string_lossy(), "120", &quiet).unwrap();
    let mut m_hh = base_hh.clone();
    let pm_hh = apply_physics_model(
        &mut m_hh,
        &PhysicsModelSpec::new(
            "HiggsAnalysis.CombinedLimit.InterferenceModels:interferenceModel",
            vec![
                format!("scalingData={}", scaling_path.display()),
                "POIs=kl[1,-10,15]".into(),
            ],
        ),
    )
    .unwrap();
    assert_eq!(pm_hh.pois, vec!["kl"]);

    // Verify BOTH bi-modal minima against live Combine CMSInterferenceFunc!
    let idx_kl = m_hh.index("kl").unwrap();
    let start_low = m_hh.with_value(&m_hh.initial, "kl", 0.5).unwrap();
    let start_hi = m_hh.with_value(&m_hh.initial, "kl", 4.5).unwrap();
    let fit_hh1 = fit(&m_hh, &[], Some(&start_low), &quiet).unwrap();
    let fit_hh2 = fit(&m_hh, &[], Some(&start_hi), &quiet).unwrap();
    let combine_mdf_scale = (2.0 * hep_combine::multidim::DELTA_NLL_68_COMBINE).sqrt();
    assert_close(
        fit_hh1.point[idx_kl],
        0.58276787,
        5e-4,
        5e-4,
        "W2-O6 HH min1 kl",
    );
    assert_close(
        cv_val(&fit_hh1, "kl").1 * combine_mdf_scale,
        0.40654373,
        3e-3,
        1e-2,
        "W2-O6 HH min1 err (scaled to MDF 68%)",
    );
    assert_close(
        fit_hh2.point[idx_kl],
        4.26424215,
        5e-4,
        5e-4,
        "W2-O6 HH min2 kl",
    );
    assert_close(
        cv_val(&fit_hh2, "kl").1 * combine_mdf_scale,
        0.41158342,
        3e-3,
        1e-2,
        "W2-O6 HH min2 err (scaled to MDF 68%)",
    );
    assert!(
        fit_hh1.nll < fit_hh2.nll,
        "kl=0.583 must be strictly deeper than kl=4.264"
    );

    // Analytic gradient check across both basins and barrier (kl = 2.5)
    for &kl_probe in &[0.0, 1.5, 2.5, 4.0, 5.2] {
        let pt = m_hh.with_value(&fit_hh1.point, "kl", kl_probe).unwrap();
        check_analytic_gradient(
            &format!("W2-O6 HH(kl={kl_probe})"),
            &m_hh,
            &pt,
            1e-6,
            1e-5,
            1e-5,
        );
    }

    // Verify 1D kl scan against live Combine CMSInterferenceFunc scan (including barrier peak at kl=2.5 & 2nd minimum at kl=4.25!)
    let mut m_hh_scan = m_hh.clone();
    m_hh_scan.bounds[idx_kl] = (-1.0, 6.0);
    let hh_scan = multi_dim_fit(
        &m_hh_scan,
        &MultiDimOptions::default()
            .with_algo(MultiDimAlgo::Grid)
            .with_points(29)
            .with_align_edges(true),
        &quiet,
    )
    .unwrap();
    for &(kl_t, dn2_ref) in &[
        (-1.00, 23.04188728),
        (0.00, 2.49555969),
        (0.50, 0.04248165),
        (1.00, 0.86505860),
        (2.50, 5.92396879),
        (4.25, 0.56725115),
        (5.00, 4.69506073),
        (6.00, 28.99976921),
    ] {
        let pt = hh_scan.points[1..]
            .iter()
            .find(|p| (p.poi_values[0] - kl_t).abs() < 1e-9)
            .expect("kl scan point present");
        assert_close(
            2.0 * pt.delta_nll,
            dn2_ref,
            5e-3,
            2e-3,
            &format!("W2-O6 HH scan kl={kl_t}"),
        );
    }

    // Even when m_hh.initial is poisoned in the WRONG basin (kl = 4.5), find_minima recovers BOTH minima and ranks kl = 0.583 first!
    // Even when m_hh.initial is poisoned in the WRONG basin (kl = 4.5), find_minima recovers BOTH minima and ranks kl = 0.583 first!
    let mut m_hh_wrong_init = m_hh.clone();
    m_hh_wrong_init.initial[idx_kl] = 4.5;
    let hh_minima = find_minima(&m_hh_wrong_init, &[], 16, 123, 3.0, &quiet).unwrap();
    assert!(hh_minima.len() >= 2, "expected >= 2 distinct HH minima");
    assert_close(
        hh_minima[0].result.point[idx_kl],
        0.58269745,
        2e-3,
        3e-3,
        "W2-O6 HH find_minima global kl",
    );
    assert_close(
        hh_minima[1].result.point[idx_kl],
        4.26397063,
        2e-3,
        3e-3,
        "W2-O6 HH find_minima local kl",
    );
    assert_close(
        2.0 * (hh_minima[1].result.nll - hh_minima[0].result.nll),
        0.558,
        0.02,
        0.03,
        "W2-O6 HH 2dNLL(min2 - min1)",
    );

    // DeclarativeModel (TOML) reproduces the EXACT same HH quadratic interference likelihood!
    let decl_toml = r#"
name = "hh_kl_declarative"

[[poi]]
name = "kl"
initial = 1.0
bounds = [-10.0, 15.0]

[[expr]]
name = "scale_b0"
formula = "2.20 - 1.50 * kl + 0.30 * kl^2"

[[expr]]
name = "scale_b1"
formula = "1.70 - 0.90 * kl + 0.20 * kl^2"

[[scale]]
channel = "hh_sr__b1"
process = "ggHH"
expr = "scale_b0"

[[scale]]
channel = "hh_sr__b2"
process = "ggHH"
expr = "scale_b1"
"#;
    let decl = DeclarativeModel::from_toml(decl_toml).unwrap();
    let mut m_decl = base_hh.clone();
    let pm_decl = decl.apply(&mut m_decl).unwrap();
    assert_eq!(pm_decl.pois, vec!["kl"]);
    let fit_decl = fit(&m_decl, &[], None, &quiet).unwrap();
    assert_close(
        fit_decl.point[m_decl.index("kl").unwrap()],
        fit_hh1.point[idx_kl],
        1e-8,
        1e-8,
        "W2-O6 DeclarativeModel kl == interferenceModel",
    );
    assert_close(
        fit_decl.nll,
        fit_hh1.nll,
        1e-8,
        1e-8,
        "W2-O6 DeclarativeModel nll == interferenceModel",
    );

    // Also verify interferenceModel HH Lagrange 3-sample mode (kl = 0, 1, 5) reproduces exact same
    // quadratic polynomial in both bins!
    // At kl=0: [2.20*15, 1.70*12] = [33.0, 20.4]; kl=1: [15.0, 12.0]; kl=5: [2.20*15, 2.20*12]?
    // Compute exact values at kl = 0, 1, 5:
    //   bin0(kl) = 15 * (2.20 - 1.50*kl + 0.30*kl^2): kl=0 -> 33.0, kl=1 -> 15.0, kl=5 -> 33.0
    //   bin1(kl) = 12 * (1.70 - 0.90*kl + 0.20*kl^2): kl=0 -> 20.4, kl=1 -> 12.0, kl=5 -> 26.4
    write_root_hists(
        &tmp.path().join("shapes_w2o6_hh_lag.root"),
        vec![
            make_th1d(
                "data_obs",
                &edges_hh,
                &[52.0, 34.0],
                &[52.0_f64.sqrt(), 34.0_f64.sqrt()],
            ),
            make_th1d("ggHH_kl0", &edges_hh, &[33.0, 20.4], &[0.0, 0.0]),
            make_th1d("ggHH_kl1", &edges_hh, &[15.0, 12.0], &[0.0, 0.0]),
            make_th1d("ggHH_kl5", &edges_hh, &[33.0, 26.4], &[0.0, 0.0]),
            make_th1d("bkg", &edges_hh, &[30.0, 20.0], &[1.8, 1.4]),
        ],
    );
    let card_hh_lag = tmp.path().join("card_hh_lag.txt");
    std::fs::write(
        &card_hh_lag,
        "\
imax 1
jmax 3
kmax *
shapes * * shapes_w2o6_hh_lag.root $PROCESS
bin          hh_sr
observation  -1
bin          hh_sr     hh_sr     hh_sr     hh_sr
process      ggHH_kl0  ggHH_kl1  ggHH_kl5  bkg
process      -2        -1        0         1
rate         -1        -1        -1        -1
lumi         lnN    1.025  1.025  1.025  1.025
bkg_norm     lnN    -      -      -      1.08
hh_sr autoMCStats 0 0 1
",
    )
    .unwrap();
    let (_clag, mut m_hh_lag) = load(&card_hh_lag.to_string_lossy(), "120", &quiet).unwrap();
    let pm_lag = apply_physics_model(
        &mut m_hh_lag,
        &PhysicsModelSpec::new(
            "interferenceModel",
            vec![
                "samples=ggHH_kl0:0,ggHH_kl1:1,ggHH_kl5:5".into(),
                "fixKt=1".into(),
                "klRange=-10,15".into(),
            ],
        ),
    )
    .unwrap();
    assert_eq!(pm_lag.pois, vec!["kl"]);
    let fit_lag = fit(&m_hh_lag, &[], None, &quiet).unwrap();
    assert_close(
        fit_lag.point[m_hh_lag.index("kl").unwrap()],
        fit_hh1.point[idx_kl],
        1e-6,
        1e-6,
        "W2-O6 HH Lagrange kl == CMSInterferenceFunc",
    );
    check_analytic_gradient(
        "W2-O6 HH Lagrange",
        &m_hh_lag,
        &fit_lag.point,
        1e-6,
        1e-5,
        1e-5,
    );

    // --- Part C: STXStoSMEFT linear_only vs linquad_only + bi-modal quadratic cHG find_minima ---
    let mut m_eft_lin = base_higgs.clone();
    let pm_lin = apply_physics_model(
        &mut m_eft_lin,
        &PhysicsModelSpec::new(
            "STXStoSMEFT",
            vec![
                "preset=illustrative".into(),
                "linear_only=1".into(),
                "pois=cHG,cHW".into(),
            ],
        ),
    )
    .unwrap();
    assert_eq!(pm_lin.pois, vec!["cHG", "cHW"]);

    let mut m_eft_lq = base_higgs.clone();
    let pm_lq = apply_physics_model(
        &mut m_eft_lq,
        &PhysicsModelSpec::new(
            "STXStoSMEFT",
            vec![
                "preset=illustrative".into(),
                "linquad_only=1".into(),
                "pois=cHG,cHW".into(),
            ],
        ),
    )
    .unwrap();
    assert_eq!(pm_lq.pois, vec!["cHG", "cHW"]);

    let fit_lin = fit(&m_eft_lin, &[], None, &quiet).unwrap();
    let fit_lq = fit(&m_eft_lq, &[], None, &quiet).unwrap();
    assert!(fit_lin.converged && fit_lq.converged);
    // Analytic gradient check on both linear & linquad SMEFT models!
    let mut probe_eft = fit_lq.point.clone();
    let idx_chg = m_eft_lq.index("cHG").unwrap();
    let idx_chw = m_eft_lq.index("cHW").unwrap();
    probe_eft[idx_chg] = 0.04;
    probe_eft[idx_chw] = -0.15;
    check_analytic_gradient(
        "W2-O6 SMEFT linquad",
        &m_eft_lq,
        &probe_eft,
        1e-6,
        1e-5,
        1e-5,
    );
    let mut probe_lin = fit_lin.point.clone();
    probe_lin[m_eft_lin.index("cHG").unwrap()] = 0.04;
    probe_lin[m_eft_lin.index("cHW").unwrap()] = -0.15;
    check_analytic_gradient(
        "W2-O6 SMEFT linear",
        &m_eft_lin,
        &probe_lin,
        1e-6,
        1e-5,
        1e-5,
    );

    // Bi-modal quadratic SMEFT in 1D cHG (exponent = 2 => ggH scaling = 1 + 0.196*cHG + 0.0096*cHG^2,
    // vertex at cHG = -0.196 / 0.0192 = -10.208, giving two distinct minima straddling -10.208!)
    let mut m_chg = base_higgs.clone();
    apply_physics_model(
        &mut m_chg,
        &PhysicsModelSpec::new(
            "STXStoSMEFT",
            vec![
                "preset=illustrative".into(),
                "linquad_only=1".into(),
                "pois=cHG".into(),
            ],
        ),
    )
    .unwrap();
    let chg_i = m_chg.index("cHG").unwrap();
    m_chg.bounds[chg_i] = (-25.0, 10.0);
    m_chg.initial[chg_i] = -22.0; // start on the flipped-sign side!
    let minima_chg = find_minima(&m_chg, &[], 16, 99, 2.0, &quiet).unwrap();
    assert!(
        minima_chg.len() >= 2,
        "quadratic SMEFT cHG should exhibit 2 distinct minima around cHG=-10.21, found {}",
        minima_chg.len()
    );
    let chg_a = minima_chg[0].result.point[chg_i];
    let chg_b = minima_chg[1].result.point[chg_i];
    assert!(
        (chg_a > -10.21) != (chg_b > -10.21),
        "SMEFT minima should straddle the quadratic vertex cHG=-10.21: got ({chg_a:.4}, {chg_b:.4})"
    );
    assert!(minima_chg[0].result.nll <= minima_chg[1].result.nll + 1e-9);
    // The SM-side global minimum (+2.2414) is strictly deeper than the mirror minimum (-22.6461) by 4.25e-5!
    assert_close(chg_a, 2.241406, 1e-3, 1e-3, "W2-O6 SMEFT cHG global min");
    assert_close(chg_b, -22.646074, 2e-3, 1e-3, "W2-O6 SMEFT cHG mirror min");
}
