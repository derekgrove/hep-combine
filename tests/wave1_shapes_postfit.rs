//! Wave 1 integration and unit tests for:
//! - G1.09: 2D `TH2` shape reading (`FastHisto2D` bin ordering), physical bin-edge preservation,
//!   2D shape systematics (`shape`, `shapeN`, `shapeU`, `shape?`), 2D `autoMCStats`, and validation.
//! - G1.08: Physical-binning `PostFitShapes` engine & uncompressed ROOT writer, including exact
//!   Schur-complement conditioning for frozen parameters (fixing CombineHarvester's freeze bug).
//! - G1.07: `FitDiagnostics` seams (`do95`, `save_normalizations`, `save_predictions_per_toy`,
//!   `init_from_bonly`, and `nuisances_prefit_res` handling flat `lnU`/`shapeU` properly).

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};

use hep_combine::diagnostics::{
    delta_nll_95, fit_diagnostics, fit_diagnostics_options, full_covariance,
    prefit_nuisance_summary, profile_poi_interval, FitDiagnosticsOptions, NuisancePriorKind,
    DELTA_NLL_68,
};
use hep_combine::fit::fit;
use hep_combine::postfit_shapes::{
    compute_postfit_shapes, condition_covariance, condition_covariance_and_point,
    load_with_bin_edges, schur_complement, write_postfit_shapes, write_postfit_shapes_from_fits,
    PostFitShapesOptions,
};
use hep_combine::shapes::{self, BinEdges};
use hep_combine::validate::{self, Options as ValidateOptions};
use hep_combine::{datacard, quiet, Model};
use hep_root::histogram::BinErrorOption;
use hep_root::write::{Axis, Directory, Histogram, HistogramClass, Options as WriteOptions};
use hep_root::{AnyHistogram, LocalFile, RootFile};
use nalgebra::DMatrix;

static COUNTER: AtomicUsize = AtomicUsize::new(0);

fn scratch_dir(tag: &str) -> PathBuf {
    let n = COUNTER.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!("hep_combine_w1_{tag}_{}_{n}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

/// Build a 2D `TH2D` histogram from `grid[ix][iy]` (with optional `errs[ix][iy]`), converting from
/// `FastHisto2D` `(ix, iy)` coordinates into `hep_root::write`'s x-fastest layout.
fn make_th2d(
    name: &str,
    x_edges: &[f64],
    y_edges: &[f64],
    grid: &[&[f64]],
    errs: Option<&[&[f64]]>,
) -> Histogram {
    let nx = x_edges.len() - 1;
    let ny = y_edges.len() - 1;
    assert_eq!(grid.len(), nx);
    let mut vals = Vec::with_capacity(nx * ny);
    let mut vars = Vec::with_capacity(nx * ny);
    for iy in 0..ny {
        for ix in 0..nx {
            vals.push(grid[ix][iy]);
            if let Some(e) = errs {
                vars.push(e[ix][iy] * e[ix][iy]);
            }
        }
    }
    let h = Histogram::new_2d(
        HistogramClass::TH2D,
        name,
        name,
        Axis::Variable(x_edges.to_vec()),
        Axis::Variable(y_edges.to_vec()),
    )
    .with_values(&vals);
    if errs.is_some() {
        h.with_variances(&vars)
    } else {
        h
    }
}

/// Build a 1D `TH1D` with variable physical edges.
fn make_th1d(name: &str, x_edges: &[f64], vals: &[f64], errs: Option<&[f64]>) -> Histogram {
    let h = Histogram::new(
        HistogramClass::TH1D,
        name,
        name,
        Axis::Variable(x_edges.to_vec()),
    )
    .with_values(vals);
    if let Some(e) = errs {
        let vars: Vec<f64> = e.iter().map(|v| v * v).collect();
        h.with_variances(&vars)
    } else {
        h
    }
}

fn write_root_hists(path: &Path, hists: Vec<Histogram>) {
    let mut dir = Directory::new();
    for h in hists {
        dir.add_histogram(h).unwrap();
    }
    dir.write_file(path, &WriteOptions::default()).unwrap();
}

fn close(a: f64, b: f64, tol: f64) -> bool {
    (a - b).abs() <= tol * (1.0 + a.abs().max(b.abs()))
}

// ============================================================================
// 1. G1.09: 2D TH2 Shapes & Physical Bin-Edge Preservation
// ============================================================================

#[test]
fn th2_shapes_expand_preserves_fast2d_order_edges_systematics_and_mcstats() {
    let dir = scratch_dir("th2_full");
    let x_edges = [10.0, 30.0, 80.0, 200.0]; // nx = 3 (non-uniform)
    let y_edges = [-2.4, 0.0, 2.4]; // ny = 2

    // Distinct asymmetric values across (ix, iy) so any transpose bug is immediately caught.
    let sig_nom: [&[f64]; 3] = [&[1.0, 3.0], &[5.0, 12.0], &[2.0, 9.0]];
    let sig_err: [&[f64]; 3] = [&[0.2, 0.4], &[0.5, 0.8], &[0.3, 0.7]];
    let bkg_nom: [&[f64]; 3] = [&[40.0, 25.0], &[20.0, 15.0], &[10.0, 8.0]];
    let bkg_err: [&[f64]; 3] = [&[2.0, 1.5], &[1.2, 1.0], &[0.8, 0.7]];
    let bkg_up: [&[f64]; 3] = [&[44.0, 23.0], &[23.0, 13.0], &[12.0, 7.0]];
    let bkg_dn: [&[f64]; 3] = [&[36.0, 27.0], &[17.0, 17.0], &[8.0, 9.0]];
    let sig_u_up: [&[f64]; 3] = [&[1.2, 2.8], &[5.5, 11.5], &[2.3, 8.7]];
    let sig_u_dn: [&[f64]; 3] = [&[0.8, 3.2], &[4.5, 12.5], &[1.7, 9.3]];
    let data: [&[f64]; 3] = [&[43.0, 30.0], &[29.0, 33.0], &[14.0, 21.0]];

    let root_path = dir.join("shapes2d.root");
    write_root_hists(
        &root_path,
        vec![
            make_th2d("sig", &x_edges, &y_edges, &sig_nom, Some(&sig_err)),
            make_th2d("bkg", &x_edges, &y_edges, &bkg_nom, Some(&bkg_err)),
            make_th2d("bkg_morphUp", &x_edges, &y_edges, &bkg_up, Some(&bkg_err)),
            make_th2d("bkg_morphDown", &x_edges, &y_edges, &bkg_dn, Some(&bkg_err)),
            make_th2d(
                "sig_flat2dUp",
                &x_edges,
                &y_edges,
                &sig_u_up,
                Some(&sig_err),
            ),
            make_th2d(
                "sig_flat2dDown",
                &x_edges,
                &y_edges,
                &sig_u_dn,
                Some(&sig_err),
            ),
            make_th2d("bkg_autoqUp", &x_edges, &y_edges, &bkg_up, Some(&bkg_err)),
            make_th2d("bkg_autoqDown", &x_edges, &y_edges, &bkg_dn, Some(&bkg_err)),
            make_th2d("data_obs", &x_edges, &y_edges, &data, None),
        ],
    );

    let card_path = dir.join("card2d.txt");
    std::fs::write(
        &card_path,
        "\
imax 1
jmax 1
kmax *
shapes * * shapes2d.root $PROCESS $PROCESS_$SYSTEMATIC
bin ch2d
observation -1
bin      ch2d ch2d
process  sig  bkg
process  0    1
rate     -1   -1
lumi   lnN    1.05 1.05
morph  shape  -    1.0
flat2d shapeU 1.0  -
autoq  shape? -    1.0
ch2d autoMCStats 0 0 1
",
    )
    .unwrap();

    let card = datacard::read(card_path.to_str().unwrap()).unwrap();
    let (expanded, mc, extra) = shapes::expand(&card, "120", &quiet).unwrap().unwrap();

    // Exact physical 2D bin edges preserved in Expanded::bin_edges
    assert_eq!(extra.bin_edges.len(), 1);
    let edges = extra.edges_of("ch2d").expect("bin edges for ch2d");
    assert_eq!(
        edges,
        &BinEdges::TwoD {
            x: x_edges.to_vec(),
            y: y_edges.to_vec(),
        }
    );
    assert!(edges.is_2d());
    assert_eq!(edges.dims(), (3, Some(2)));
    assert_eq!(edges.nbins(), 6);
    assert_eq!(edges.flat_index_2d(0, 0), Some(0));
    assert_eq!(edges.flat_index_2d(0, 1), Some(1));
    assert_eq!(edges.flat_index_2d(1, 0), Some(2));
    assert_eq!(edges.flat_index_2d(2, 1), Some(5));
    assert_eq!(edges.flat_index_2d(3, 0), None);

    // Verify exact FastHisto2D flattening order: ix outer (0..3), iy inner (0..2)
    let expected_data = vec![43.0, 30.0, 29.0, 33.0, 14.0, 21.0];
    assert_eq!(expanded.observation, expected_data);
    assert_eq!(expanded.bins.len(), 6);

    // Build model and verify pre-fit yields + autoMCStats + flat shapeU
    let model = Model::build(&expanded, Some(&mc), Some(extra)).unwrap();
    assert_eq!(model.bins.len(), 6);
    assert!(
        model.bb.iter().all(|&b| b),
        "all 6 bins should have BB-lite active"
    );
    let flat_idx = model.index("flat2d").unwrap();
    assert!(model.is_flat(flat_idx));

    let prefit_sig: Vec<f64> = model
        .cell_yields(&model.nominal(1.0))
        .into_iter()
        .enumerate()
        .filter(|&(i, _)| model.is_signal[i])
        .map(|(_, v)| v)
        .collect();
    let expected_sig = vec![1.0, 3.0, 5.0, 12.0, 2.0, 9.0];
    for (got, want) in prefit_sig.iter().zip(&expected_sig) {
        assert!(
            close(*got, *want, 1e-10),
            "sig bin mismatch: {got} vs {want}"
        );
    }

    // Fit converges cleanly on the 2D card
    let res = fit(&model, &[], None, &quiet).unwrap();
    assert!(res.converged, "2D fit should converge: {}", res.message);
    let r_hat = res.point[model.index("r").unwrap()];
    assert!(r_hat > 0.8 && r_hat < 2.2, "unexpected 2D r_hat = {r_hat}");

    // ValidateDatacards reads TH2 histograms cleanly with zero hard errors
    let report = validate::validate(card_path.to_str().unwrap(), &ValidateOptions::default());
    assert!(
        report
            .findings
            .iter()
            .all(|f| f.severity != validate::Severity::Error),
        "unexpected error findings on TH2 card: {:?}",
        report.findings
    );
}

#[test]
fn th2_oracle_parity_against_cms_combine_v10_3_1() {
    // Exact 3x2 non-uniform TH2D model cross-checked against live CMS Combine v10.3.1
    // (`FitDiagnostics --rMin 0 --rMax 10 --robustFit 1 --do95 1 --saveNormalizations --saveWithUncertainties`).
    let dir = scratch_dir("oracle_2d");
    let x_edges = [10.0, 30.0, 80.0, 200.0];
    let y_edges = [-2.4, 0.0, 2.4];

    let sig_nom: [&[f64]; 3] = [&[1.0, 3.0], &[5.0, 12.0], &[2.0, 9.0]];
    let sig_err: [&[f64]; 3] = [&[0.2, 0.4], &[0.5, 0.8], &[0.3, 0.7]];
    let bkg_nom: [&[f64]; 3] = [&[40.0, 25.0], &[20.0, 15.0], &[10.0, 8.0]];
    let bkg_err: [&[f64]; 3] = [&[2.0, 1.5], &[1.2, 1.0], &[0.8, 0.7]];
    let bkg_up: [&[f64]; 3] = [&[44.0, 23.0], &[23.0, 13.0], &[12.0, 7.0]];
    let bkg_dn: [&[f64]; 3] = [&[36.0, 27.0], &[17.0, 17.0], &[8.0, 9.0]];
    let data: [&[f64]; 3] = [&[43.0, 30.0], &[29.0, 33.0], &[14.0, 21.0]];

    let shapes_path = dir.join("shapes2d.root");
    write_root_hists(
        &shapes_path,
        vec![
            make_th2d("sig", &x_edges, &y_edges, &sig_nom, Some(&sig_err)),
            make_th2d("bkg", &x_edges, &y_edges, &bkg_nom, Some(&bkg_err)),
            make_th2d("bkg_morphUp", &x_edges, &y_edges, &bkg_up, Some(&bkg_err)),
            make_th2d("bkg_morphDown", &x_edges, &y_edges, &bkg_dn, Some(&bkg_err)),
            make_th2d("data_obs", &x_edges, &y_edges, &data, None),
        ],
    );

    let card_path = dir.join("card2d.txt");
    std::fs::write(
        &card_path,
        "\
imax 1
jmax 1
kmax *
shapes * * shapes2d.root $PROCESS $PROCESS_$SYSTEMATIC
bin ch2d
observation -1
bin      ch2d ch2d
process  sig  bkg
process  0    1
rate     -1   -1
lumi  lnN   1.05 1.05
morph shape -    1.0
ch2d autoMCStats 0 0 1
",
    )
    .unwrap();

    let (_, model, _) = load_with_bin_edges(card_path.to_str().unwrap(), "120", &quiet).unwrap();
    let diag = fit_diagnostics_options(
        &model,
        &FitDiagnosticsOptions {
            do95: true,
            save_normalizations: true,
            ..FitDiagnosticsOptions::default()
        },
        &quiet,
    )
    .unwrap();

    let fs = diag.fit_s.as_ref().unwrap();
    let r_hat = fs.result.point[model.index("r").unwrap()];
    let lumi = fs.result.point[model.index("lumi").unwrap()];
    let morph = fs.result.point[model.index("morph").unwrap()];

    // Live CMS Combine v10.3.1 oracle values:
    //   r     = 1.525381 (--minos poi 68% CL: -0.353174 / +0.391537; --robustFit --do95 95% CL: -0.6597 / +0.8072)
    //   lumi  = 0.081051 +/- 0.950369
    //   morph = 0.182742 +/- 0.681906
    assert!(
        close(r_hat, 1.525381, 2e-4),
        "r_hat = {r_hat} vs Combine 1.525381"
    );
    assert!(
        close(lumi, 0.081051, 5e-4),
        "lumi = {lumi} vs Combine 0.081051"
    );
    assert!(
        close(morph, 0.182742, 5e-4),
        "morph = {morph} vs Combine 0.182742"
    );
    assert!(
        close(diag.r_err_68_lo.unwrap(), 0.353174, 5e-4),
        "r_err_68_lo = {} vs Combine --minos poi 0.353174",
        diag.r_err_68_lo.unwrap()
    );
    assert!(
        close(diag.r_err_68_hi.unwrap(), 0.391537, 5e-4),
        "r_err_68_hi = {} vs Combine --minos poi 0.391537",
        diag.r_err_68_hi.unwrap()
    );
    assert!(
        close(diag.r_err_95_lo.unwrap(), 0.659731, 1e-2),
        "r_err_95_lo = {} vs Combine 0.659731",
        diag.r_err_95_lo.unwrap()
    );
    assert!(
        close(diag.r_err_95_hi.unwrap(), 0.807234, 1e-2),
        "r_err_95_hi = {} vs Combine 0.807234",
        diag.r_err_95_hi.unwrap()
    );
    // Also verify exact DeltaNLL = delta_nll_95() at our 95% profile endpoints to < 1e-5!
    let at_lo95 = fit(
        &model,
        &[("r".into(), r_hat - diag.r_err_95_lo.unwrap())],
        Some(&fs.result.point),
        &quiet,
    )
    .unwrap();
    let at_hi95 = fit(
        &model,
        &[("r".into(), r_hat + diag.r_err_95_hi.unwrap())],
        Some(&fs.result.point),
        &quiet,
    )
    .unwrap();
    assert!((at_lo95.nll - fs.result.nll - delta_nll_95()).abs() < 1e-5);
    assert!((at_hi95.nll - fs.result.nll - delta_nll_95()).abs() < 1e-5);

    // Normalizations parity against Combine `norm_prefit`, `norm_fit_b`, `norm_fit_s`:
    //   norm_prefit: sig 32.0, bkg 118.0
    //   norm_fit_b:  sig 0.0,  bkg 129.962596
    //   norm_fit_s:  sig 49.002033, bkg 119.338201
    let pre_bkg = diag
        .norm_prefit
        .as_ref()
        .unwrap()
        .iter()
        .find(|n| n.process == "bkg")
        .unwrap();
    let fb_bkg = diag
        .norm_fit_b
        .as_ref()
        .unwrap()
        .iter()
        .find(|n| n.process == "bkg")
        .unwrap();
    let fs_sig = diag
        .norm_fit_s
        .as_ref()
        .unwrap()
        .iter()
        .find(|n| n.process == "sig")
        .unwrap();
    let fs_bkg = diag
        .norm_fit_s
        .as_ref()
        .unwrap()
        .iter()
        .find(|n| n.process == "bkg")
        .unwrap();

    assert!(close(pre_bkg.value, 118.0, 1e-6));
    assert!(
        close(fb_bkg.value, 129.962596, 1e-3),
        "fb_bkg = {} vs 129.962596",
        fb_bkg.value
    );
    assert!(
        close(fs_sig.value, 49.002033, 1e-3),
        "fs_sig = {} vs 49.002033",
        fs_sig.value
    );
    assert!(
        close(fs_bkg.value, 119.338201, 1e-3),
        "fs_bkg = {} vs 119.338201",
        fs_bkg.value
    );
}

#[test]
fn th2_shape_n_log_morphing_and_dimension_mismatch_error() {
    let dir = scratch_dir("th2_shapen");
    let x_edges = [0.0, 10.0, 30.0]; // nx = 2
    let y_edges = [0.0, 5.0, 15.0, 40.0]; // ny = 3

    let sig: [&[f64]; 2] = [&[2.0, 4.0, 6.0], &[3.0, 5.0, 7.0]];
    let bkg: [&[f64]; 2] = [&[20.0, 30.0, 10.0], &[15.0, 25.0, 12.0]];
    let bkg_up: [&[f64]; 2] = [&[24.0, 28.0, 11.0], &[18.0, 23.0, 13.0]];
    let bkg_dn: [&[f64]; 2] = [&[16.0, 32.0, 9.0], &[12.0, 27.0, 11.0]];
    let data: [&[f64]; 2] = [&[23.0, 34.0, 17.0], &[18.0, 31.0, 20.0]];

    let root_path = dir.join("s.root");
    write_root_hists(
        &root_path,
        vec![
            make_th2d("sig", &x_edges, &y_edges, &sig, None),
            make_th2d("bkg", &x_edges, &y_edges, &bkg, None),
            make_th2d("bkg_logmUp", &x_edges, &y_edges, &bkg_up, None),
            make_th2d("bkg_logmDown", &x_edges, &y_edges, &bkg_dn, None),
            make_th2d("data_obs", &x_edges, &y_edges, &data, None),
        ],
    );

    let card_path = dir.join("card_shapen.txt");
    std::fs::write(
        &card_path,
        "\
imax 1
jmax 1
kmax *
shapes * * s.root $PROCESS $PROCESS_$SYSTEMATIC
bin ch2d
observation -1
bin      ch2d ch2d
process  sig  bkg
process  0    1
rate     -1   -1
logm shapeN - 1.0
",
    )
    .unwrap();

    let card = datacard::read(card_path.to_str().unwrap()).unwrap();
    let (expanded, mc, extra) = shapes::expand(&card, "120", &quiet).unwrap().unwrap();
    assert!(
        extra.templates.iter().any(|t| t.log),
        "shapeN should set Template::log = true"
    );
    let model = Model::build(&expanded, Some(&mc), Some(extra)).unwrap();
    let res = fit(&model, &[], None, &quiet).unwrap();
    assert!(res.converged);

    // Mismatched 2D shape (3x2 instead of 2x3) must error cleanly!
    let bad_root = dir.join("bad.root");
    let bad_x = [0.0, 10.0, 20.0, 30.0]; // nx = 3
    let bad_y = [0.0, 20.0, 40.0]; // ny = 2 (same total nbins = 6, different dims!)
    let bad_up: [&[f64]; 3] = [&[10.0, 10.0], &[10.0, 10.0], &[10.0, 10.0]];
    write_root_hists(
        &bad_root,
        vec![
            make_th2d("sig", &x_edges, &y_edges, &sig, None),
            make_th2d("bkg", &x_edges, &y_edges, &bkg, None),
            make_th2d("bkg_logmUp", &bad_x, &bad_y, &bad_up, None),
            make_th2d("bkg_logmDown", &x_edges, &y_edges, &bkg_dn, None),
            make_th2d("data_obs", &x_edges, &y_edges, &data, None),
        ],
    );
    let bad_card_path = dir.join("bad_card.txt");
    std::fs::write(
        &bad_card_path,
        "\
imax 1
jmax 1
kmax *
shapes * * bad.root $PROCESS $PROCESS_$SYSTEMATIC
bin ch2d
observation -1
bin      ch2d ch2d
process  sig  bkg
process  0    1
rate     -1   -1
logm shape - 1.0
",
    )
    .unwrap();
    let bad_card = datacard::read(bad_card_path.to_str().unwrap()).unwrap();
    let err = shapes::expand(&bad_card, "120", &quiet).unwrap_err();
    assert!(
        err.contains("binning"),
        "expected 2D binning mismatch error, got: {err}"
    );
}

#[test]
fn read_bin_edges_handles_1bin_shapes_and_counting_fallback() {
    let dir = scratch_dir("edges_1bin");
    let root_path = dir.join("onebin.root");
    write_root_hists(
        &root_path,
        vec![
            make_th1d("sig", &[50.0, 150.0], &[10.0], Some(&[1.0])),
            make_th1d("bkg", &[50.0, 150.0], &[40.0], Some(&[2.0])),
            make_th1d("data_obs", &[50.0, 150.0], &[52.0], None),
        ],
    );
    let card_path = dir.join("card.txt");
    std::fs::write(
        &card_path,
        "\
imax 2
jmax 1
kmax *
shapes * ch_hist onebin.root $PROCESS
shapes * ch_fake FAKE
bin ch_hist ch_fake
observation -1 25
bin      ch_hist ch_hist ch_fake ch_fake
process  sig     bkg     sig     bkg
process  0       1       0       1
rate     10      40      5       20
",
    )
    .unwrap();

    let (_, _, edges) = load_with_bin_edges(card_path.to_str().unwrap(), "120", &quiet).unwrap();
    assert_eq!(edges.len(), 2);
    assert_eq!(
        edges[0],
        ("ch_hist".into(), BinEdges::OneD(vec![50.0, 150.0]))
    );
    assert_eq!(edges[1], ("ch_fake".into(), BinEdges::OneD(vec![0.0, 1.0])));
}

// ============================================================================
// 2. G1.08: Schur-Complement Conditioning & PostFitShapes Engine/Writer
// ============================================================================

#[test]
fn schur_complement_exact_analytical_and_rank_deficient_stability() {
    // 2x2 correlated matrix: Sigma = [[4, 3], [3, 4]] (rho = 0.75)
    // Conditioning on index 1 gives exact Sigma_{0|1} = 4 - 9/4 = 1.75 (vs naive 4.0!)
    let cov2 = DMatrix::from_row_slice(2, 2, &[4.0, 3.0, 3.0, 4.0]);
    let cond2 = schur_complement(&cov2, &[1]).unwrap();
    assert!(close(cond2[(0, 0)], 1.75, 1e-12));
    assert_eq!(cond2[(0, 1)], 0.0);
    assert_eq!(cond2[(1, 0)], 0.0);
    assert_eq!(cond2[(1, 1)], 0.0);
    assert!(
        cond2[(0, 0)] < cov2[(0, 0)],
        "Schur complement must strictly reduce variance for correlated variables"
    );

    // 3x3 correlated SPD matrix
    let cov3 = DMatrix::from_row_slice(
        3,
        3,
        &[
            4.0, 2.0, 1.0, //
            2.0, 5.0, 2.0, //
            1.0, 2.0, 3.0,
        ],
    );
    // Freeze indices [1, 2]: S_BB = [[5, 2], [2, 3]], det = 11, S_BB^-1 = (1/11) [[3, -2], [-2, 5]]
    // S_AB = [2, 1], S_AB S_BB^-1 S_BA = (1/11) (2*(6-2) + 1*(-4+5)) = 9/11
    // S_{0|1,2} = 4 - 9/11 = 35/11
    let cond3 = schur_complement(&cov3, &[2, 1, 1]).unwrap(); // tests unsorted & duplicate indices
    assert!(close(cond3[(0, 0)], 35.0 / 11.0, 1e-12));
    for r in 0..3 {
        for c in 0..3 {
            if r != 0 || c != 0 {
                assert_eq!(cond3[(r, c)], 0.0);
            }
        }
    }

    // Rank-deficient S_BB: variables 1 and 2 are perfectly correlated (var 1, cov 1), var 0 has cov 0.5 with both
    // Exact Moore-Penrose pseudoinverse of [[1, 1], [1, 1]] is (1/4)[[1, 1], [1, 1]],
    // so S_AB S_BB^+ S_BA = [0.5, 0.5] * (1/4)[[1,1],[1,1]] * [0.5, 0.5]^T = 0.25 -> S_{0|1,2} = 2.0 - 0.25 = 1.75
    let rank_def = DMatrix::from_row_slice(
        3,
        3,
        &[
            2.0, 0.5, 0.5, //
            0.5, 1.0, 1.0, //
            0.5, 1.0, 1.0,
        ],
    );
    let cond_rd = schur_complement(&rank_def, &[1, 2]).unwrap();
    assert!(cond_rd.iter().all(|v| v.is_finite()));
    assert!(close(cond_rd[(0, 0)], 1.75, 1e-11));

    // Zero-variance already-fixed frozen variable leaves others completely unchanged
    let with_fixed = DMatrix::from_row_slice(
        2,
        2,
        &[
            3.0, 0.0, //
            0.0, 0.0,
        ],
    );
    let cond_fixed = schur_complement(&with_fixed, &[1]).unwrap();
    assert!(close(cond_fixed[(0, 0)], 3.0, 1e-12));

    // Freezing everything yields zero matrix; freezing nothing yields identity copy
    let all_frozen = schur_complement(&cov2, &[0, 1]).unwrap();
    assert!(all_frozen.iter().all(|&v| v == 0.0));
    let none_frozen = schur_complement(&cov2, &[]).unwrap();
    assert_eq!(none_frozen, cov2);
}

#[test]
fn condition_covariance_and_point_shifts_conditional_mean_and_narrows_postfit_bands() {
    // Counting card with two strongly anti-correlated nuisances (`alpha`, `beta`) controlling
    // two backgrounds in a single well-measured bin, plus signal `r`.
    let card_text = "\
imax 1
jmax 2
kmax *
bin sr
observation 205
bin      sr   sr    sr
process  sig  bkg1  bkg2
process  0    1     2
rate     10   100   100
alpha lnN - 1.30 -
beta  lnN - -    1.30
";
    let card = datacard::parse("corr.txt", card_text).unwrap();
    let model = Model::new(&card, None).unwrap();
    let fb = fit(&model, &[("r".into(), 0.0)], None, &quiet).unwrap();
    let cov_b = full_covariance(&model, &fb);

    let ia = model.index("alpha").unwrap();
    let ib = model.index("beta").unwrap();
    let rho = cov_b[(ia, ib)] / (cov_b[(ia, ia)] * cov_b[(ib, ib)]).sqrt();
    assert!(
        rho < -0.5,
        "alpha and beta should be strongly anti-correlated post-fit, got rho = {rho}"
    );

    // Verify exact conditional mean shift when freezing `alpha=0.5`
    let (pt_cond, cov_cond) =
        condition_covariance_and_point(&model, &fb.point, &cov_b, &["alpha=0.5".into()]).unwrap();
    let expected_beta = fb.point[ib] + (cov_b[(ib, ia)] / cov_b[(ia, ia)]) * (0.5 - fb.point[ia]);
    let expected_var_beta = cov_b[(ib, ib)] - cov_b[(ib, ia)].powi(2) / cov_b[(ia, ia)];
    assert!(close(pt_cond[ia], 0.5, 1e-12));
    assert!(close(pt_cond[ib], expected_beta, 1e-12));
    assert_eq!(cov_cond[(ia, ia)], 0.0);
    assert!(close(cov_cond[(ib, ib)], expected_var_beta, 1e-12));

    // Also test `condition_covariance` directly
    let cov_only = condition_covariance(&model, &cov_b, &["alpha".into()]).unwrap();
    assert!(close(cov_only[(ib, ib)], expected_var_beta, 1e-12));

    // Verify PostFitShapes with frozen `alpha` produces strictly smaller `bkg2` uncertainty
    // than naive zeroing (which leaves var(beta) = cov_b[ib, ib] unconditioned!)
    let unfrozen = compute_postfit_shapes(
        &model,
        None,
        &PostFitShapesOptions {
            include_prefit: false,
            include_fit_b: true,
            include_fit_s: false,
            ..PostFitShapesOptions::default()
        },
        &quiet,
    )
    .unwrap();
    let frozen_lin = compute_postfit_shapes(
        &model,
        None,
        &PostFitShapesOptions {
            include_prefit: false,
            include_fit_b: true,
            include_fit_s: false,
            frozen_params: vec!["alpha".into()],
            ..PostFitShapesOptions::default()
        },
        &quiet,
    )
    .unwrap();
    let frozen_toys = compute_postfit_shapes(
        &model,
        None,
        &PostFitShapesOptions {
            toys: 4000,
            seed: 99,
            include_prefit: false,
            include_fit_b: true,
            include_fit_s: false,
            frozen_params: vec!["alpha".into()],
            ..PostFitShapesOptions::default()
        },
        &quiet,
    )
    .unwrap();

    let err_bkg2_unfrozen = unfrozen
        .channel("postfit", "sr")
        .unwrap()
        .process("bkg2")
        .unwrap()
        .errors[0];
    let err_bkg2_frozen = frozen_lin
        .channel("postfit", "sr")
        .unwrap()
        .process("bkg2")
        .unwrap()
        .errors[0];
    let err_bkg2_toys = frozen_toys
        .channel("postfit", "sr")
        .unwrap()
        .process("bkg2")
        .unwrap()
        .errors[0];
    let err_bkg1_frozen = frozen_lin
        .channel("postfit", "sr")
        .unwrap()
        .process("bkg1")
        .unwrap()
        .errors[0];

    // Freezing `alpha` fixes `bkg1` completely (error = 0) and shrinks `bkg2`'s error by sqrt(1 - rho^2)!
    assert!(
        err_bkg1_frozen < 1e-12,
        "bkg1 error should be 0 when alpha is frozen"
    );
    let expected_ratio = (1.0 - rho * rho).sqrt();
    let actual_ratio = err_bkg2_frozen / err_bkg2_unfrozen;
    assert!(
        close(actual_ratio, expected_ratio, 1e-6),
        "Schur conditioning ratio mismatch: {actual_ratio} vs {expected_ratio}"
    );
    assert!(
        (err_bkg2_toys - err_bkg2_frozen).abs() / err_bkg2_frozen < 0.05,
        "toy mode Schur error ({err_bkg2_toys}) should match linear ({err_bkg2_frozen})"
    );
}

#[test]
fn postfit_shapes_1d_nonuniform_root_roundtrip_and_covariances() {
    let dir = scratch_dir("pfs_1d");
    let x_edges = [0.0, 25.0, 60.0, 120.0, 500.0]; // 4 non-uniform physical bins

    let sig = [2.0, 6.0, 10.0, 4.0];
    let sig_e = [0.3, 0.5, 0.7, 0.4];
    let bkg1 = [50.0, 35.0, 20.0, 10.0];
    let bkg1_e = [2.5, 2.0, 1.5, 1.0];
    let bkg1_up = [55.0, 33.0, 22.0, 9.0];
    let bkg1_dn = [45.0, 37.0, 18.0, 11.0];
    let bkg2 = [20.0, 18.0, 12.0, 8.0];
    let bkg2_e = [1.5, 1.2, 1.0, 0.8];
    let data = [75.0, 62.0, 46.0, 23.0];

    let shapes_path = dir.join("shapes1d.root");
    write_root_hists(
        &shapes_path,
        vec![
            make_th1d("sig", &x_edges, &sig, Some(&sig_e)),
            make_th1d("bkg1", &x_edges, &bkg1, Some(&bkg1_e)),
            make_th1d("bkg1_jesUp", &x_edges, &bkg1_up, Some(&bkg1_e)),
            make_th1d("bkg1_jesDown", &x_edges, &bkg1_dn, Some(&bkg1_e)),
            make_th1d("bkg2", &x_edges, &bkg2, Some(&bkg2_e)),
            make_th1d("data_obs", &x_edges, &data, None),
        ],
    );

    let card_path = dir.join("card1d.txt");
    std::fs::write(
        &card_path,
        "\
imax 1
jmax 2
kmax *
shapes * * shapes1d.root $PROCESS $PROCESS_$SYSTEMATIC
bin sr
observation -1
bin      sr   sr    sr
process  sig  bkg1  bkg2
process  0    1     2
rate     -1   -1    -1
lumi lnN   1.05 1.05 1.05
norm lnN   -    1.15 -
jes  shape -    1.0  -
sr autoMCStats 0 0 1
",
    )
    .unwrap();

    let (_, model, bin_edges) =
        load_with_bin_edges(card_path.to_str().unwrap(), "120", &quiet).unwrap();
    let out_root = dir.join("postfit_1d.root");
    let opts = PostFitShapesOptions {
        toys: 0,
        seed: 1,
        covariance: true,
        frozen_params: Vec::new(),
        include_prefit: true,
        include_fit_b: true,
        include_fit_s: true,
    };
    let summary = write_postfit_shapes(&model, Some(&bin_edges), &out_root, &opts, &quiet).unwrap();
    assert_eq!(summary.output_path.as_deref(), Some(out_root.as_path()));
    assert_eq!(summary.postfit_source.as_deref(), Some("fit_s"));

    // Read back with hep_root and verify directories, physical bin edges, values, errors, and matrices
    let rf = RootFile::open(LocalFile::open(&out_root).unwrap()).unwrap();
    for stage_dir in ["sr_prefit", "sr_postfit", "sr_fit_b", "sr_fit_s"] {
        let keys = rf.directory_keys_at(stage_dir).unwrap();
        let names: Vec<&str> = keys.iter().map(|k| k.name.as_str()).collect();
        for expected in [
            "data_obs",
            "sig",
            "bkg1",
            "bkg2",
            "TotalBkg",
            "TotalSig",
            "TotalProcs",
            "total_covar",
            "covar",
            "correl",
        ] {
            assert!(
                names.contains(&expected),
                "missing '{expected}' in {stage_dir}; got {names:?}"
            );
        }

        // Check physical bin edges and Poisson option on data_obs
        let k_data = keys.iter().find(|k| k.name == "data_obs").unwrap();
        let h_data = rf.histogram(k_data).unwrap();
        assert_eq!(h_data.x_axis.bin_edges(), x_edges);
        assert_eq!(h_data.values(), data);
        assert_eq!(h_data.bin_error_option, BinErrorOption::Poisson);

        // Check TotalProcs physical edges, values, and consistency with total_covar diagonal
        let k_tot = keys.iter().find(|k| k.name == "TotalProcs").unwrap();
        let h_tot = rf.histogram(k_tot).unwrap();
        assert_eq!(h_tot.x_axis.bin_edges(), x_edges);

        let k_bkg = keys.iter().find(|k| k.name == "TotalBkg").unwrap();
        let h_bkg = rf.histogram(k_bkg).unwrap();
        let k_sig = keys.iter().find(|k| k.name == "TotalSig").unwrap();
        let h_sig = rf.histogram(k_sig).unwrap();
        for b in 0..4 {
            assert!(close(
                h_tot.values()[b],
                h_bkg.values()[b] + h_sig.values()[b],
                1e-12
            ));
        }

        let k_tcov = keys.iter().find(|k| k.name == "total_covar").unwrap();
        let h_tcov = rf.histogram2d(k_tcov).unwrap();
        assert_eq!((h_tcov.x_axis.bins, h_tcov.y_axis.bins), (4, 4));
        for b in 0..4 {
            let cell = h_tcov.cell(b + 1, b + 1).unwrap();
            assert!(close(h_tcov.contents[cell], h_tot.variances()[b], 1e-10));
        }

        // Check labeled process covariance & correlation TH2D
        let k_cor = keys.iter().find(|k| k.name == "correl").unwrap();
        let h_cor = rf.histogram2d(k_cor).unwrap();
        assert_eq!((h_cor.x_axis.bins, h_cor.y_axis.bins), (3, 3));
        assert_eq!(h_cor.x_axis.label(1), Some("sig"));
        assert_eq!(h_cor.x_axis.label(2), Some("bkg1"));
        assert_eq!(h_cor.x_axis.label(3), Some("bkg2"));
        assert_eq!(h_cor.y_axis.label(2), Some("bkg1"));
        // Diagonal of correlation matrix is 1.0 for active processes (bkg1, bkg2)
        for idx in [2usize, 3] {
            let cell = h_cor.cell(idx, idx).unwrap();
            assert!(close(h_cor.contents[cell], 1.0, 1e-12));
        }
    }

    // Top-level `<ch>_cov` and `<ch>_cor` exist once per channel
    let top_keys = rf.directory_keys_at("").unwrap();
    assert_eq!(top_keys.iter().filter(|k| k.name == "sr_cov").count(), 1);
    assert_eq!(top_keys.iter().filter(|k| k.name == "sr_cor").count(), 1);

    // JSON summary contains full metadata, edges, and matrices
    let j = summary.to_json();
    assert_eq!(j["postfit_source"], "fit_s");
    assert_eq!(
        j["stages"]["postfit"]["sr"]["bin_edges"]["x"],
        serde_json::json!(x_edges)
    );
    assert!(j["stages"]["postfit"]["sr"]["total_covar"].is_array());
    assert!(j["stages"]["postfit"]["sr"]["process_covariance"]["correlation"].is_array());
}

#[test]
fn postfit_shapes_2d_nonuniform_root_roundtrip_and_all_frozen_toy_mode() {
    let dir = scratch_dir("pfs_2d");
    let x_edges = [10.0, 30.0, 80.0, 200.0]; // nx = 3
    let y_edges = [-2.4, 0.0, 2.4]; // ny = 2

    let sig: [&[f64]; 3] = [&[1.0, 3.0], &[5.0, 12.0], &[2.0, 9.0]];
    let bkg: [&[f64]; 3] = [&[40.0, 25.0], &[20.0, 15.0], &[10.0, 8.0]];
    let bkg_e: [&[f64]; 3] = [&[2.0, 1.5], &[1.2, 1.0], &[0.8, 0.7]];
    let data: [&[f64]; 3] = [&[42.0, 29.0], &[26.0, 28.0], &[13.0, 18.0]];

    let shapes_path = dir.join("s2d.root");
    write_root_hists(
        &shapes_path,
        vec![
            make_th2d("sig", &x_edges, &y_edges, &sig, None),
            make_th2d("bkg", &x_edges, &y_edges, &bkg, Some(&bkg_e)),
            make_th2d("data_obs", &x_edges, &y_edges, &data, None),
        ],
    );
    let card_path = dir.join("card2d.txt");
    std::fs::write(
        &card_path,
        "\
imax 1
jmax 1
kmax *
shapes * * s2d.root $PROCESS
bin ch2d
observation -1
bin      ch2d ch2d
process  sig  bkg
process  0    1
rate     -1   -1
lumi lnN 1.05 1.10
ch2d autoMCStats 0 0 1
",
    )
    .unwrap();

    let (_, model, bin_edges) =
        load_with_bin_edges(card_path.to_str().unwrap(), "120", &quiet).unwrap();
    let out_root = dir.join("postfit_2d.root");
    let summary = write_postfit_shapes(
        &model,
        Some(&bin_edges),
        &out_root,
        &PostFitShapesOptions {
            covariance: true,
            include_prefit: true,
            include_fit_b: false,
            include_fit_s: true,
            ..PostFitShapesOptions::default()
        },
        &quiet,
    )
    .unwrap();

    // Open written ROOT file and verify exact 2D TH2D bin edges & un-transposed cell contents/errors
    let rf = RootFile::open(LocalFile::open(&out_root).unwrap()).unwrap();
    for (stage_name, dir_name) in [("prefit", "ch2d_prefit"), ("postfit", "ch2d_postfit")] {
        let ch_sum = summary.channel(stage_name, "ch2d").unwrap();
        let keys = rf.directory_keys_at(dir_name).unwrap();

        let k_data = keys.iter().find(|k| k.name == "data_obs").unwrap();
        let AnyHistogram::Two(h_data) = rf.any_histogram(k_data).unwrap() else {
            panic!("expected 2D TH2D for data_obs in {dir_name}");
        };
        assert_eq!(h_data.x_axis.bin_edges(), x_edges);
        assert_eq!(h_data.y_axis.bin_edges(), y_edges);
        assert_eq!(h_data.bin_error_option, BinErrorOption::Poisson);

        let k_tot = keys.iter().find(|k| k.name == "TotalProcs").unwrap();
        let AnyHistogram::Two(h_tot) = rf.any_histogram(k_tot).unwrap() else {
            panic!("expected 2D TH2D for TotalProcs in {dir_name}");
        };
        assert_eq!(h_tot.x_axis.bin_edges(), x_edges);
        assert_eq!(h_tot.y_axis.bin_edges(), y_edges);

        // Verify EVERY (ix, iy) cell matches FastHisto2D index ix * ny + iy
        for (ix, row) in data.iter().enumerate() {
            for (iy, &want_data) in row.iter().enumerate() {
                let flat = ix * 2 + iy;
                let cell = h_data.cell(ix + 1, iy + 1).unwrap();
                assert!(close(h_data.contents[cell], want_data, 1e-12));
                assert!(close(
                    h_tot.contents[cell],
                    ch_sum.total_procs.values[flat],
                    1e-12
                ));
                assert!(close(
                    h_tot.variance(cell).sqrt(),
                    ch_sum.total_procs.errors[flat],
                    1e-12
                ));
            }
        }
    }

    // Edge case: freezing ALL model parameters (`lumi` and `r`) in toy mode must still succeed
    // (propagating residual BB-lite autoMCStats uncertainty cleanly with empty `free` parameter set)
    let all_frozen = compute_postfit_shapes(
        &model,
        Some(&bin_edges),
        &PostFitShapesOptions {
            toys: 200,
            seed: 7,
            frozen_params: vec!["lumi".into(), "r".into()],
            include_prefit: false,
            include_fit_b: false,
            include_fit_s: true,
            ..PostFitShapesOptions::default()
        },
        &quiet,
    )
    .unwrap();
    let tot_errs = &all_frozen
        .channel("postfit", "ch2d")
        .unwrap()
        .total_procs
        .errors;
    assert!(tot_errs.iter().all(|&e| e.is_finite() && e > 0.0));
}

#[test]
fn postfit_shapes_counting_fallback_and_write_from_fits() {
    let dir = scratch_dir("pfs_counting");
    let card_text = "\
imax 2
jmax 1
kmax *
bin ch1 ch2
observation 55 30
bin      ch1 ch1 ch2 ch2
process  sig bkg sig bkg
process  0   1   0   1
rate     5   50  3   25
lumi lnN 1.05 1.05 1.05 1.05
";
    let card = datacard::parse("counting.txt", card_text).unwrap();
    let model = Model::new(&card, None).unwrap();
    let fb = fit(&model, &[("r".into(), 0.0)], None, &quiet).unwrap();

    let out_root = dir.join("counting_postfit.root");
    let opts = PostFitShapesOptions {
        include_prefit: true,
        include_fit_b: true,
        include_fit_s: false,
        covariance: true,
        ..PostFitShapesOptions::default()
    };
    let summary =
        write_postfit_shapes_from_fits(&model, None, Some(&fb), None, &out_root, &opts).unwrap();
    assert_eq!(summary.postfit_source.as_deref(), Some("fit_b"));
    assert!(summary.stage("fit_s").is_none());

    let rf = RootFile::open(LocalFile::open(&out_root).unwrap()).unwrap();
    for ch in ["ch1", "ch2"] {
        let ch_s = summary.channel("postfit", ch).unwrap();
        assert_eq!(ch_s.bin_edges, BinEdges::OneD(vec![0.0, 1.0]));
        let keys = rf.directory_keys_at(&format!("{ch}_postfit")).unwrap();
        let k = keys.iter().find(|k| k.name == "TotalBkg").unwrap();
        let h = rf.histogram(k).unwrap();
        assert_eq!(h.x_axis.bin_edges(), vec![0.0, 1.0]);
    }
}

// ============================================================================
// 3. G1.07: FitDiagnostics Seams
// ============================================================================

#[test]
fn fit_diagnostics_do95_matches_profile_nll_crossing_and_gaussian_ratio() {
    // High-statistics card where likelihood is nearly exact Gaussian around r_hat = 1.0:
    // bkg = 10_000, sig = 1_000, obs = 11_000 -> sigma_r ≈ sqrt(11000)/1000 ≈ 0.10488
    let card_text = "\
imax 1
jmax 1
kmax *
bin sr
observation 11000
bin      sr   sr
process  sig  bkg
process  0    1
rate     1000 10000
lumi lnN 1.02 1.02
";
    let card = datacard::parse("gauss.txt", card_text).unwrap();
    let model = Model::new(&card, None).unwrap();

    let diag = fit_diagnostics_options(
        &model,
        &FitDiagnosticsOptions {
            do95: true,
            ..FitDiagnosticsOptions::default()
        },
        &quiet,
    )
    .unwrap();

    let fs = diag.fit_s.as_ref().unwrap();
    let r_hat = fs.result.point[model.index("r").unwrap()];
    let lo68 = diag.r_err_68_lo.expect("68% lo");
    let hi68 = diag.r_err_68_hi.expect("68% hi");
    let lo95 = diag.r_err_95_lo.expect("95% lo");
    let hi95 = diag.r_err_95_hi.expect("95% hi");

    // Verify exact 1.959964 ratio in the Gaussian limit
    let expected_ratio = (delta_nll_95() / DELTA_NLL_68).sqrt(); // 1.95996398...
    assert!(close(expected_ratio, 1.959963984540054, 1e-12));
    assert!(
        close(lo95 / lo68, expected_ratio, 0.02),
        "95/68 lo ratio = {}, expected ~{expected_ratio}",
        lo95 / lo68
    );
    assert!(
        close(hi95 / hi68, expected_ratio, 0.02),
        "95/68 hi ratio = {}, expected ~{expected_ratio}",
        hi95 / hi68
    );

    // Directly verify profile NLL rises by delta_nll_95() at r_hat - lo95 and r_hat + hi95
    let rise_95 = delta_nll_95();
    let at_lo = fit(
        &model,
        &[("r".into(), r_hat - lo95)],
        Some(&fs.result.point),
        &quiet,
    )
    .unwrap();
    let at_hi = fit(
        &model,
        &[("r".into(), r_hat + hi95)],
        Some(&fs.result.point),
        &quiet,
    )
    .unwrap();
    assert!(
        (at_lo.nll - fs.result.nll - rise_95).abs() < 1e-4,
        "NLL rise at lower 95% bound: {} vs {rise_95}",
        at_lo.nll - fs.result.nll
    );
    assert!(
        (at_hi.nll - fs.result.nll - rise_95).abs() < 1e-4,
        "NLL rise at upper 95% bound: {} vs {rise_95}",
        at_hi.nll - fs.result.nll
    );

    // JSON exposes the 68% and 95% errors
    let j = diag.to_json();
    assert!(close(j["r_err_95_lo"].as_f64().unwrap(), lo95, 1e-12));
    assert!(close(j["r_err_95_hi"].as_f64().unwrap(), hi95, 1e-12));

    // Direct call to `profile_poi_interval` matches
    let (p_lo, p_hi) = profile_poi_interval(&model, &fs.result, rise_95).unwrap();
    assert!(close(p_lo, lo95, 1e-12));
    assert!(close(p_hi, hi95, 1e-12));

    // Boundary check: when data has a deficit (r_hat == 0 on lower bound 0), lo95 == 0 and hi95 > hi68
    let deficit_text = "\
imax 1
jmax 1
kmax *
bin sr
observation 80
bin      sr   sr
process  sig  bkg
process  0    1
rate     20   100
";
    let def_model = Model::new(&datacard::parse("def.txt", deficit_text).unwrap(), None).unwrap();
    let def_diag = fit_diagnostics_options(
        &def_model,
        &FitDiagnosticsOptions {
            do95: true,
            ..FitDiagnosticsOptions::default()
        },
        &quiet,
    )
    .unwrap();
    assert!(def_diag.r_err_95_lo.unwrap() <= 1e-9);
    assert!(def_diag.r_err_95_hi.unwrap() > def_diag.r_err_68_hi.unwrap());
}

#[test]
fn fit_diagnostics_save_normalizations_and_predictions_per_toy_and_init_from_bonly() {
    let dir = scratch_dir("diag_seams");
    let x_edges = [0.0, 50.0, 100.0, 200.0];
    let shapes_path = dir.join("s.root");
    write_root_hists(
        &shapes_path,
        vec![
            make_th1d("sig", &x_edges, &[5.0, 10.0, 15.0], Some(&[0.5, 0.7, 0.9])),
            make_th1d("bkg", &x_edges, &[40.0, 30.0, 20.0], Some(&[2.0, 1.8, 1.5])),
            make_th1d("data_obs", &x_edges, &[55.0, 52.0, 48.0], None),
        ],
    );
    let card_path = dir.join("card.txt");
    std::fs::write(
        &card_path,
        "\
imax 1
jmax 1
kmax *
shapes * * s.root $PROCESS
bin sr
observation -1
bin      sr   sr
process  sig  bkg
process  0    1
rate     -1   -1
norm_bkg lnN -    1.25
lumi     lnN 1.05 1.05
sr autoMCStats 0 0 1
",
    )
    .unwrap();
    let (_, model, _) = load_with_bin_edges(card_path.to_str().unwrap(), "120", &quiet).unwrap();

    // Linear mode: verify correlated integrated normalizations across the 3 bins of `sr`
    let diag_lin = fit_diagnostics_options(
        &model,
        &FitDiagnosticsOptions {
            save_normalizations: true,
            init_from_bonly: true,
            ..FitDiagnosticsOptions::default()
        },
        &quiet,
    )
    .unwrap();

    assert!(diag_lin.initialized_from_bonly);
    assert_eq!(diag_lin.to_json()["initialized_from_bonly"], true);

    let norm_pre = diag_lin.norm_prefit.as_ref().unwrap();
    let norm_b = diag_lin.norm_fit_b.as_ref().unwrap();
    let norm_s = diag_lin.norm_fit_s.as_ref().unwrap();
    assert_eq!(norm_pre.len(), 2);
    assert_eq!(norm_b.len(), 2);
    assert_eq!(norm_s.len(), 2);

    // Pre-fit bkg norm across 3 bins = 40 + 30 + 20 = 90; correlated error > quadrature sum of bin errors!
    let pre_bkg = norm_pre.iter().find(|n| n.process == "bkg").unwrap();
    assert!(close(pre_bkg.value, 90.0, 1e-10));
    let quad_bin_err: f64 = diag_lin
        .prefit
        .bins
        .iter()
        .map(|b| b.processes.iter().find(|(p, _)| p == "bkg").unwrap().1[1].powi(2))
        .sum::<f64>()
        .sqrt();
    assert!(
        pre_bkg.error > quad_bin_err * 1.4,
        "correlated norm error ({}) should exceed uncorrelated quadrature sum ({quad_bin_err})",
        pre_bkg.error
    );

    // B-only fit has zero signal norm; S+B fit has positive signal norm
    let b_sig = norm_b.iter().find(|n| n.process == "sig").unwrap();
    assert!(b_sig.value.abs() < 1e-12 && b_sig.error.abs() < 1e-12);
    let s_sig = norm_s.iter().find(|n| n.process == "sig").unwrap();
    assert!(s_sig.value > 20.0 && s_sig.error > 0.0);

    // Compare init_from_bonly S+B minimum against standard fit_diagnostics (must find same global minimum)
    let diag_std = fit_diagnostics(&model, 0, 1, false, &quiet).unwrap();
    assert!(!diag_std.initialized_from_bonly);
    assert!(close(
        diag_lin.fit_s.as_ref().unwrap().result.nll,
        diag_std.fit_s.as_ref().unwrap().result.nll,
        1e-8
    ));

    // Toy mode with save_predictions_per_toy + save_normalizations:
    // Verify per-toy traces reproduce yields & norm RMS to machine precision!
    let n_toys = 150;
    let diag_toys = fit_diagnostics_options(
        &model,
        &FitDiagnosticsOptions {
            toys: n_toys,
            seed: 42,
            save_normalizations: true,
            save_predictions_per_toy: true,
            ..FitDiagnosticsOptions::default()
        },
        &quiet,
    )
    .unwrap();
    let preds = diag_toys.predictions_per_toy.as_ref().unwrap();
    assert_eq!(preds.prefit.len(), n_toys);
    assert_eq!(preds.fit_b.len(), n_toys);
    let fs_preds = preds.fit_s.as_ref().unwrap();
    assert_eq!(fs_preds.len(), n_toys);
    for (idx, p) in fs_preds.iter().enumerate() {
        assert_eq!(
            p.toy, idx,
            "toy traces must be in deterministic 0..toys order"
        );
        assert_eq!(p.bin_totals.len(), 3);
        assert_eq!(p.process_norms.len(), 2);
    }

    // RMS of per-toy bin_totals around central value == yields.bins[b].total[1] bit-for-bit!
    let fs_yields = &diag_toys.fit_s.as_ref().unwrap().yields;
    for b in 0..3 {
        let central = fs_yields.bins[b].total[0];
        let rms = (fs_preds
            .iter()
            .map(|p| (p.bin_totals[b] - central).powi(2))
            .sum::<f64>()
            / n_toys as f64)
            .sqrt();
        assert!(
            close(rms, fs_yields.bins[b].total[1], 1e-12),
            "bin {b} toy trace RMS {rms} != reported error {}",
            fs_yields.bins[b].total[1]
        );
    }

    // RMS of per-toy process_norms around central norm == norm_fit_s error bit-for-bit!
    for (m, norm) in diag_toys.norm_fit_s.as_ref().unwrap().iter().enumerate() {
        let rms = (fs_preds
            .iter()
            .map(|p| (p.process_norms[m].2 - norm.value).powi(2))
            .sum::<f64>()
            / n_toys as f64)
            .sqrt();
        assert!(
            close(rms, norm.error, 1e-12),
            "norm {} toy trace RMS {rms} != reported error {}",
            norm.process,
            norm.error
        );
    }

    // JSON serialization includes norm_* and predictions_per_toy
    let j = diag_toys.to_json();
    assert!(j["norm_prefit"]["sr/bkg"]["value"].is_f64());
    assert!(j["norm_fit_s"]["sr/sig"]["error"].is_f64());
    assert_eq!(
        j["predictions_per_toy"]["fit_s"].as_array().unwrap().len(),
        n_toys
    );
}

#[test]
fn fit_diagnostics_nuisances_prefit_res_preserves_flat_and_constrained_uncertainties() {
    // Regression test matching Combine `main` commit 1b40285:
    // Flat `lnU` nuisances must retain their uniform standard deviation `(hi - lo) / sqrt(12)`
    // and must NEVER zero out uncertainties of Gaussian/Poisson/BB-lite nuisances!
    let dir = scratch_dir("prefit_res");
    let root_path = dir.join("h.root");
    write_root_hists(
        &root_path,
        vec![
            make_th1d("sig", &[0.0, 1.0], &[10.0], Some(&[1.0])),
            make_th1d("bkg1", &[0.0, 1.0], &[50.0], Some(&[3.0])),
            make_th1d("bkg2", &[0.0, 1.0], &[30.0], Some(&[2.0])),
            make_th1d("data_obs", &[0.0, 1.0], &[92.0], None),
        ],
    );
    let card_path = dir.join("card.txt");
    std::fs::write(
        &card_path,
        "\
imax 1
jmax 2
kmax *
shapes * * h.root $PROCESS
bin sr
observation -1
bin      sr   sr    sr
process  sig  bkg1  bkg2
process  0    1     2
rate     10   50    30
lumi      lnN     1.05 1.05 1.05
flat_norm lnU     -    1.50 -
mc_gmn    gmN 20  -    -    1.5
rp_free   rateParam sr bkg2 1.0 [0.0,5.0]
rp_asym   rateParam sr bkg1 1.0 [0.5,2.0]
rp_asym   param   1.0 -0.1/+0.2
sr autoMCStats 0 0 1
",
    )
    .unwrap();

    let (_, model, _) = load_with_bin_edges(card_path.to_str().unwrap(), "120", &quiet).unwrap();
    let prefit_res = prefit_nuisance_summary(&model);

    // Gaussian lnN keeps exact error = 1.0 even with flat `lnU` present!
    let lumi = prefit_res.get("lumi").expect("lumi");
    assert_eq!(lumi.kind, NuisancePriorKind::Gaussian);
    assert!(close(lumi.mean, 0.0, 1e-12));
    assert!(close(lumi.error, 1.0, 1e-12));
    assert!(lumi.constrained);

    // Flat lnU has exact uniform std = (1 - (-1)) / sqrt(12) = 2 / sqrt(12) > 0
    let flat = prefit_res.get("flat_norm").expect("flat_norm");
    assert_eq!(flat.kind, NuisancePriorKind::Flat);
    assert!(close(flat.error, 2.0 / 12.0_f64.sqrt(), 1e-12));
    assert!(!flat.constrained);

    // Poisson gmN (N = 20 -> initial = 21) has error = sqrt(21)
    let gmn = prefit_res.get("mc_gmn").expect("mc_gmn");
    assert_eq!(gmn.kind, NuisancePriorKind::Poisson);
    assert!(close(gmn.mean, 21.0, 1e-12));
    assert!(close(gmn.error, 21.0_f64.sqrt(), 1e-12));
    assert!(gmn.constrained);

    // Asymmetric param constraint (-0.1/+0.2)
    let asym = prefit_res.get("rp_asym").expect("rp_asym");
    assert_eq!(asym.kind, NuisancePriorKind::AsymmetricGaussian);
    assert!(close(asym.sigma_down, 0.1, 1e-12));
    assert!(close(asym.sigma_up, 0.2, 1e-12));
    assert!(close(asym.error, 0.15, 1e-12));
    assert!(asym.constrained);

    // Unconstrained rateParam
    let free = prefit_res.get("rp_free").expect("rp_free");
    assert_eq!(free.kind, NuisancePriorKind::Unconstrained);
    assert_eq!(free.error, 0.0);
    assert!(!free.constrained);

    // Merged BB-lite parameter prop_binsr_bin0
    let bb = prefit_res.get("prop_binsr_bin0").expect("prop_binsr_bin0");
    assert_eq!(bb.kind, NuisancePriorKind::Gaussian);
    assert!(close(bb.error, 1.0, 1e-12));
    assert!(bb.constrained);

    // POI `r` is NOT in nuisances_prefit_res
    assert!(prefit_res.get("r").is_none());

    // Diagonal covariance matches error^2 for every parameter
    let m = prefit_res.params.len();
    assert_eq!(prefit_res.covariance.len(), m);
    for i in 0..m {
        for j in 0..m {
            let want = if i == j {
                prefit_res.params[i].error.powi(2)
            } else {
                0.0
            };
            assert!(close(prefit_res.covariance[i][j], want, 1e-12));
        }
    }

    // FitDiagnostics populates nuisances_prefit_res and serializes it to JSON
    let diag = fit_diagnostics(&model, 0, 1, true, &quiet).unwrap();
    assert_eq!(diag.nuisances_prefit_res.as_ref(), Some(&prefit_res));
    let j = diag.to_json();
    assert_eq!(
        j["nuisances_prefit_res"]["names"].as_array().unwrap().len(),
        m
    );
}
