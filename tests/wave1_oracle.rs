//! Wave 1 (`v0.4.0`) Live-Combine Oracle & Cross-Module End-to-End Certification Suite.
//!
//! Every numerical reference value below was computed directly against CMS Combine `v10.3.1`
//! (`CMSSW_14_1_0_pre4` / ROOT `6.30.07`, `CombineHarvester` `PostFitShapesFromWorkspace`, and
//! `combineTool.py -M CollectGoodnessOfFit`) and encoded deterministically so CI runs offline
//! with zero Docker/ROOT dependencies. Combine `v11.1.0` (+ `main` PR `#1209`) behavioral deltas
//! (strict out-of-range `--setParameters` errors, exact Schur-complement `PostFitShapes` freeze
//! conditioning, and mathematically fixed `pulls::compat_asym`) are also explicitly verified.

mod common;
use common::assert_close;

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};

use hep_combine::cards::{combine_cards, format_datacard, CombineCardsOptions};
use hep_combine::diagnostics::{fit_diagnostics, full_covariance, profile_poi_interval};
use hep_combine::fast_scan::{fast_scan, FastScanConfig};
use hep_combine::fit::fit;
use hep_combine::postfit_shapes::{
    compute_postfit_shapes, condition_covariance, condition_covariance_and_point,
    load_with_bin_edges, schur_complement, write_postfit_shapes, PostFitShapesOptions,
};
use hep_combine::pulls::{
    compat_asym, diff_pull_asym, linear_impact, PullDef, PullTable, PullValue,
};
use hep_combine::selector::{apply_combine_v11_config, ParamConfig};
use hep_combine::shapes::BinEdges;
use hep_combine::snapshot::{breakdown, breakdown_with, Snapshot};
use hep_combine::stats;
use hep_combine::zscore::GofSummary;
use hep_combine::{datacard, quiet, Model};
use hep_root::histogram::BinErrorOption;
use hep_root::write::{Axis, Directory, Histogram, HistogramClass, Options as WriteOptions};
use hep_root::{AnyHistogram, LocalFile, RootFile};
use nalgebra::DMatrix;
use serde_json::Value;

static COUNTER: AtomicUsize = AtomicUsize::new(0);

struct TempDir(PathBuf);

impl TempDir {
    fn new(tag: &str) -> Self {
        let n = COUNTER.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "hep_combine_w1_oracle_{tag}_{}_{n}",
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

/// Build a 2D `TH2D` histogram from `grid[ix][iy]` and `errs[ix][iy]`, translating
/// `(ix, iy)` into `hep_root::write`'s x-fastest layout.
fn make_th2d(
    name: &str,
    x_edges: &[f64],
    y_edges: &[f64],
    grid: &[&[f64]],
    errs: &[&[f64]],
) -> Histogram {
    let nx = x_edges.len() - 1;
    let ny = y_edges.len() - 1;
    assert_eq!(grid.len(), nx);
    let mut vals = Vec::with_capacity(nx * ny);
    let mut vars = Vec::with_capacity(nx * ny);
    for iy in 0..ny {
        for ix in 0..nx {
            vals.push(grid[ix][iy]);
            vars.push(errs[ix][iy] * errs[ix][iy]);
        }
    }
    Histogram::new_2d(
        HistogramClass::TH2D,
        name,
        name,
        Axis::Variable(x_edges.to_vec()),
        Axis::Variable(y_edges.to_vec()),
    )
    .with_values(&vals)
    .with_variances(&vars)
}

fn write_root_hists(path: &Path, hists: Vec<Histogram>) {
    let mut dir = Directory::new();
    for h in hists {
        dir.add_histogram(h).unwrap();
    }
    dir.write_file(path, &WriteOptions::default()).unwrap();
}

fn build_model_from_card_path(path: &Path) -> (datacard::Datacard, Model, Vec<(String, BinEdges)>) {
    load_with_bin_edges(&path.to_string_lossy(), "120", &quiet).unwrap()
}

fn write_1d_nonuniform_shapes(path: &Path) {
    let edges = [0.0, 50.0, 120.0, 250.0, 500.0];
    write_root_hists(
        path,
        vec![
            make_th1d(
                "data_obs",
                &edges,
                &[122.0, 88.0, 47.0, 19.0],
                &[
                    122.0_f64.sqrt(),
                    88.0_f64.sqrt(),
                    47.0_f64.sqrt(),
                    19.0_f64.sqrt(),
                ],
            ),
            make_th1d(
                "sig",
                &edges,
                &[5.0, 12.0, 11.0, 7.0],
                &[0.5, 0.8, 0.7, 0.5],
            ),
            make_th1d(
                "sig_jesUp",
                &edges,
                &[4.5, 11.5, 12.2, 8.3],
                &[0.5, 0.8, 0.7, 0.5],
            ),
            make_th1d(
                "sig_jesDown",
                &edges,
                &[5.5, 12.4, 9.9, 5.9],
                &[0.5, 0.8, 0.7, 0.5],
            ),
            make_th1d(
                "bkg",
                &edges,
                &[110.0, 70.0, 32.0, 11.0],
                &[3.5, 2.8, 2.0, 1.2],
            ),
            make_th1d(
                "bkg_jesUp",
                &edges,
                &[104.0, 73.0, 36.0, 13.5],
                &[3.5, 2.8, 2.0, 1.2],
            ),
            make_th1d(
                "bkg_jesDown",
                &edges,
                &[116.0, 67.0, 28.5, 9.0],
                &[3.5, 2.8, 2.0, 1.2],
            ),
        ],
    );
}

// ============================================================================
// Suite 1 (G1.04, G1.05): combineCards + all 8 nuisance edit commands + Fit & Limits Parity
// ============================================================================

#[test]
fn oracle_s1_combine_cards_nuisance_edit_fit_and_limits() {
    let tmp = TempDir::new("s1");
    let edges_a = [0.0, 50.0, 120.0, 250.0, 500.0];
    let edges_b = [0.0, 100.0, 200.0];

    write_root_hists(
        &tmp.path().join("shapes_sr.root"),
        vec![
            make_th1d(
                "a_data_obs",
                &edges_a,
                &[122.0, 88.0, 47.0, 19.0],
                &[
                    122.0_f64.sqrt(),
                    88.0_f64.sqrt(),
                    47.0_f64.sqrt(),
                    19.0_f64.sqrt(),
                ],
            ),
            make_th1d(
                "a_sig",
                &edges_a,
                &[5.0, 12.0, 11.0, 7.0],
                &[0.5, 0.8, 0.7, 0.5],
            ),
            make_th1d(
                "a_sig_jesUp",
                &edges_a,
                &[4.5, 11.5, 12.2, 8.3],
                &[0.5, 0.8, 0.7, 0.5],
            ),
            make_th1d(
                "a_sig_jesDown",
                &edges_a,
                &[5.5, 12.4, 9.9, 5.9],
                &[0.5, 0.8, 0.7, 0.5],
            ),
            make_th1d(
                "a_bkg1",
                &edges_a,
                &[100.0, 62.0, 28.0, 10.0],
                &[3.0, 2.5, 1.8, 1.1],
            ),
            make_th1d(
                "a_bkg1_jesUp",
                &edges_a,
                &[95.0, 64.0, 31.5, 12.0],
                &[3.0, 2.5, 1.8, 1.1],
            ),
            make_th1d(
                "a_bkg1_jesDown",
                &edges_a,
                &[105.0, 60.0, 24.8, 8.2],
                &[3.0, 2.5, 1.8, 1.1],
            ),
            make_th1d(
                "a_bkg2",
                &edges_a,
                &[14.0, 10.0, 6.0, 2.0],
                &[1.2, 1.0, 0.8, 0.4],
            ),
            make_th1d(
                "a_bkg2_jesUp",
                &edges_a,
                &[13.5, 10.2, 6.4, 2.3],
                &[1.2, 1.0, 0.8, 0.4],
            ),
            make_th1d(
                "a_bkg2_jesDown",
                &edges_a,
                &[14.5, 9.8, 5.6, 1.7],
                &[1.2, 1.0, 0.8, 0.4],
            ),
            make_th1d(
                "b_data_obs",
                &edges_b,
                &[68.0, 42.0],
                &[68.0_f64.sqrt(), 42.0_f64.sqrt()],
            ),
            make_th1d("b_sig", &edges_b, &[8.0, 10.0], &[0.6, 0.7]),
            make_th1d("b_sig_jesUp", &edges_b, &[7.6, 11.2], &[0.6, 0.7]),
            make_th1d("b_sig_jesDown", &edges_b, &[8.4, 8.9], &[0.6, 0.7]),
            make_th1d("b_bkg1", &edges_b, &[50.0, 26.0], &[2.2, 1.6]),
            make_th1d("b_bkg1_jesUp", &edges_b, &[47.5, 29.0], &[2.2, 1.6]),
            make_th1d("b_bkg1_jesDown", &edges_b, &[52.5, 23.2], &[2.2, 1.6]),
            make_th1d("b_bkg2", &edges_b, &[7.0, 4.0], &[0.8, 0.6]),
            make_th1d("b_bkg2_jesUp", &edges_b, &[6.8, 4.3], &[0.8, 0.6]),
            make_th1d("b_bkg2_jesDown", &edges_b, &[7.2, 3.7], &[0.8, 0.6]),
        ],
    );

    let card_sr = tmp.path().join("card_sr.txt");
    std::fs::write(
        &card_sr,
        "\
imax 2
jmax 2
kmax *
shapes * * shapes_sr.root $CHANNEL_$PROCESS $CHANNEL_$PROCESS_$SYSTEMATIC
---------------
bin          a      b
observation  -1     -1
---------------
bin          a      a      a      b      b      b
process      sig    bkg1   bkg2   sig    bkg1   bkg2
process      0      1      2      0      1      2
rate         -1     -1     -1     -1     -1     -1
---------------
lumi         lnN    1.025  1.025  1.025  1.025  1.025  1.025
jes          shape  1      1      1      1      1      1
th_a         lnN    1.08   -      -      1.08   -      -
th_b         lnN    1.06   -      -      1.06   -      -
to_split     lnN    -      1.10   -      -      -      -
to_drop      lnN    -      -      1.15   -      -      -
to_freeze    lnN    -      1.05   -      -      1.05   -
to_flip      lnN    -      -      1.12   -      -      1.12
to_chpdf     lnN    -      -      1.20   -      -      1.20
to_ren       lnN    -      -      1.07   -      -      1.07
bkg_norm     rateParam a bkg1 1.0 [0.2,5.0]
bkg_norm     rateParam b bkg1 1.0 [0.2,5.0]
a autoMCStats 0 0 1
b autoMCStats 0 0 1
theory group = th_a th_b
exp group = lumi jes
nuisance edit add sig a added_sys lnN 1.04
nuisance edit drop bkg2 a to_drop
nuisance edit rename bkg2 a to_ren to_ren_a
nuisance edit changepdf to_chpdf lnU
nuisance edit merge sig a th_a th_b
nuisance edit split bkg1 a to_split sp1 sp2 1.06 1.08
nuisance edit freeze to_freeze
nuisance edit flip bkg2 a to_flip p2n
",
    )
    .unwrap();

    let card_cr = tmp.path().join("card_cr.txt");
    std::fs::write(
        &card_cr,
        "\
imax 1
jmax 1
kmax *
---------------
bin          cr
observation  215
---------------
bin          cr     cr
process      bkg1   bkg2
process      1      2
rate         190.0  20.0
---------------
lumi         lnN    1.025  1.025
jes          lnN    1.04   -
bkg_norm     rateParam cr bkg1 1.0 [0.2,5.0]
exp group = lumi jes
",
    )
    .unwrap();

    let opts = CombineCardsOptions {
        out_dir: Some(tmp.path().to_path_buf()),
        ..CombineCardsOptions::default()
    };
    let combined = combine_cards(
        &[(Some("sr".into()), card_sr), (Some("cr".into()), card_cr)],
        &opts,
    )
    .unwrap();
    let combined_text = format_datacard(&combined);
    let combined_path = tmp.path().join("combined.txt");
    std::fs::write(&combined_path, &combined_text).unwrap();

    // Parse back (applying all 8 nuisance edit commands), expand shapes, and build Model.
    let (_card, model, _edges) = build_model_from_card_path(&combined_path);

    // Structural checks on nuisance edits
    assert!(model.names.contains(&"added_sys".to_string()));
    assert!(model.names.contains(&"to_ren_a".to_string()));
    assert!(model.names.contains(&"sp1".to_string()));
    assert!(model.names.contains(&"sp2".to_string()));
    assert!(!model.names.contains(&"to_drop".to_string()));
    assert!(!model.names.contains(&"to_split".to_string()));
    let freeze_idx = model.index("to_freeze").unwrap();
    assert!(
        model.constant.contains(&freeze_idx),
        "nuisance edit freeze must freeze to_freeze"
    );
    let chpdf_idx = model.index("to_chpdf").unwrap();
    assert!(
        model.is_flat(chpdf_idx),
        "nuisance edit changepdf must convert to_chpdf to lnU"
    );

    // FitDiagnostics parity vs Combine v10.3.1
    let diag = fit_diagnostics(&model, 0, 1, false, &quiet).unwrap();
    let fit_s = &diag.fit_s.as_ref().unwrap().result;
    let fit_b = &diag.fit_b.result;
    let nll_diff = fit_s.nll - fit_b.nll;
    let (r_lo_err, r_hi_err) = profile_poi_interval(&model, fit_s, 0.5).unwrap();

    for &(name, expected) in &[
        ("r", 1.0441318083),
        ("bkg_norm", 1.0264886659),
        ("jes", -0.0080465367),
        ("lumi", 0.0000274610),
        ("to_chpdf", 0.6571452761),
        ("sp1", -0.0302433936),
        ("sp2", -0.0398821908),
        ("to_flip", 0.0180305818),
        ("to_ren", 0.0053586661),
        ("to_ren_a", -0.0053927514),
        ("th_a", -0.0025760338),
        ("th_b", 0.0076649003),
        ("added_sys", -0.0051638690),
        ("to_freeze", 0.0),
    ] {
        let actual = fit_s.point[model.index(name).unwrap()];
        assert_close(
            actual,
            expected,
            1.5e-3,
            1.5e-3,
            &format!("S1 fit_s {name}"),
        );
    }
    assert_close(r_lo_err, 0.5046359455, 1e-3, 1e-3, "S1 rLoErr");
    assert_close(r_hi_err, 0.6644484828, 1e-3, 1e-3, "S1 rHiErr");
    assert_close(nll_diff, -2.5206065385, 1e-4, 1e-4, "S1 nll_nll0");

    // AsymptoticLimits parity vs Combine v10.3.1 (Combine stops at 0.5% rRelAcc)
    let raw_card = datacard::read(&combined_path.to_string_lossy()).unwrap();
    let lim_model = model.with_combine_ranges(&raw_card);
    let lim = stats::limits(&lim_model, 0.95, false, true, &quiet).unwrap();
    let expected_exp = [
        0.6315231323,
        0.8009925485,
        1.0742187500,
        1.4809975624,
        2.0041062832,
    ];
    for (i, &exp_c) in expected_exp.iter().enumerate() {
        assert_close(
            lim.expected[i],
            exp_c,
            3e-3,
            6e-3,
            &format!("S1 limit exp[{i}]"),
        );
    }
    assert_close(
        lim.observed.unwrap(),
        2.0836806667,
        3e-3,
        6e-3,
        "S1 limit obs",
    );
}

// ============================================================================
// Suite 2 (G1.08, G1.09): 1D Non-Uniform + 2D TH2 + PostFitShapes + Schur Freeze
// ============================================================================

#[test]
fn oracle_s2a_postfit_shapes_1d_nonuniform() {
    let tmp = TempDir::new("s2a");
    let edges_1d = [0.0, 50.0, 120.0, 250.0, 500.0];
    write_1d_nonuniform_shapes(&tmp.path().join("shapes_1d.root"));

    let card_1d = tmp.path().join("card_1d_plain.txt");
    std::fs::write(
        &card_1d,
        "\
imax 1
jmax 1
kmax *
shapes * * shapes_1d.root $PROCESS $PROCESS_$SYSTEMATIC
---------------
bin          ch1
observation  -1
---------------
bin          ch1    ch1
process      sig    bkg
process      0      1
rate         -1     -1
---------------
lumi         lnN    1.03   1.03
jes          shape  1      1
ch1 autoMCStats 0 0 1
",
    )
    .unwrap();

    let (_card, model, edges) = build_model_from_card_path(&card_1d);
    assert_eq!(edges.len(), 1);
    assert_eq!(edges[0].1, BinEdges::OneD(edges_1d.to_vec()));

    let fit_s = fit(&model, &[], None, &quiet).unwrap();
    let fit_b = fit(&model, &[("r".into(), 0.0)], None, &quiet).unwrap();
    let (r_lo_err, r_hi_err) = profile_poi_interval(&model, &fit_s, 0.5).unwrap();
    assert_close(
        fit_s.point[model.index("r").unwrap()],
        1.4361269475,
        2e-4,
        2e-4,
        "S2A r",
    );
    assert_close(
        fit_s.point[model.index("jes").unwrap()],
        -0.2585203427,
        2e-4,
        2e-4,
        "S2A jes",
    );
    assert_close(
        fit_s.point[model.index("lumi").unwrap()],
        0.0856466751,
        2e-4,
        2e-4,
        "S2A lumi",
    );
    assert_close(r_lo_err, 0.5231544318, 5e-4, 5e-4, "S2A rLoErr");
    assert_close(r_hi_err, 0.5641716617, 5e-4, 5e-4, "S2A rHiErr");
    assert_close(
        fit_s.nll - fit_b.nll,
        -4.4655581687,
        1e-4,
        1e-4,
        "S2A nll_nll0",
    );

    // Write physical-binning 1D PostFitShapes ROOT file & compare against PostFitShapesFromWorkspace!
    let pfs_root = tmp.path().join("pfs_1d.root");
    let summary = write_postfit_shapes(
        &model,
        Some(&edges),
        &pfs_root,
        &PostFitShapesOptions {
            covariance: true,
            ..PostFitShapesOptions::default()
        },
        &quiet,
    )
    .unwrap();

    // Cross-check prefit & postfit yields against CombineHarvester PostFitShapesFromWorkspace
    let pre = summary.channel("prefit", "ch1").unwrap();
    let post = summary.channel("postfit", "ch1").unwrap();
    let exp_pre_tot = [115.0, 82.0, 43.0, 18.0];
    let exp_pre_tot_err = [8.142983, 4.567186, 5.487805, 3.725007];
    let exp_post_sig = [7.398382, 17.455809, 15.427333, 9.623117];
    let exp_post_bkg = [112.111732, 69.505989, 31.178778, 10.403216];
    let exp_post_tot = [119.510117, 86.961800, 46.606110, 20.026333];
    // PostFitShapesFromWorkspace uses 200-toy sampling from the joint Hesse matrix (including
    // negative BB-nuisance correlations), whereas linear propagation adds profiled BB in quadrature.
    let exp_post_tot_err = [7.045298, 5.519416, 4.903744, 3.201872];
    for b in 0..4 {
        assert_close(
            pre.total_procs.values[b],
            exp_pre_tot[b],
            1e-6,
            1e-6,
            &format!("S2A prefit total[{b}]"),
        );
        assert_close(
            pre.total_procs.errors[b],
            exp_pre_tot_err[b],
            0.4,
            0.08,
            &format!("S2A prefit total err[{b}]"),
        );
        assert_close(
            post.process("sig").unwrap().values[b],
            exp_post_sig[b],
            2e-3,
            1e-3,
            &format!("S2A postfit sig[{b}]"),
        );
        assert_close(
            post.process("bkg").unwrap().values[b],
            exp_post_bkg[b],
            2e-3,
            1e-3,
            &format!("S2A postfit bkg[{b}]"),
        );
        assert_close(
            post.total_procs.values[b],
            exp_post_tot[b],
            2e-3,
            1e-3,
            &format!("S2A postfit total[{b}]"),
        );
        assert_close(
            post.total_procs.errors[b],
            exp_post_tot_err[b],
            1.0,
            0.15,
            &format!("S2A postfit total err[{b}]"),
        );
    }

    // Verify written ROOT file preserves exact non-uniform TH1D bin edges and Poisson data_obs
    let rf = RootFile::open(LocalFile::open(&pfs_root).unwrap()).unwrap();
    let keys = rf.directory_keys_at("ch1_postfit").unwrap();
    let k_data = keys.iter().find(|k| k.name == "data_obs").unwrap();
    let AnyHistogram::One(h_data) = rf.any_histogram(k_data).unwrap() else {
        panic!("expected 1D TH1D for data_obs");
    };
    assert_eq!(h_data.x_axis.bin_edges(), edges_1d);
    assert_eq!(h_data.bin_error_option, BinErrorOption::Poisson);

    let k_tot = keys.iter().find(|k| k.name == "TotalProcs").unwrap();
    let AnyHistogram::One(h_tot) = rf.any_histogram(k_tot).unwrap() else {
        panic!("expected 1D TH1D for TotalProcs");
    };
    assert_eq!(h_tot.x_axis.bin_edges(), edges_1d);
    for b in 0..4 {
        assert_close(
            h_tot.contents[b + 1],
            post.total_procs.values[b],
            1e-10,
            1e-10,
            &format!("S2A ROOT TH1D TotalProcs[{b}]"),
        );
    }
}

#[test]
fn oracle_s2b_postfit_shapes_2d_th2_and_schur_freeze() {
    let tmp = TempDir::new("s2b");
    let x_edges = [0.0, 10.0, 30.0, 100.0];
    let y_edges = [0.0, 1.5, 4.0];

    let data_2d: [&[f64]; 3] = [&[58.0, 34.0], &[44.0, 27.0], &[22.0, 16.0]];
    let data_e: [&[f64]; 3] = [
        &[58.0_f64.sqrt(), 34.0_f64.sqrt()],
        &[44.0_f64.sqrt(), 27.0_f64.sqrt()],
        &[22.0_f64.sqrt(), 16.0_f64.sqrt()],
    ];
    let sig_2d: [&[f64]; 3] = [&[3.0, 5.0], &[8.0, 9.0], &[6.0, 7.0]];
    let sig_e: [&[f64]; 3] = [&[0.3, 0.4], &[0.6, 0.7], &[0.5, 0.5]];
    let sig_u: [&[f64]; 3] = [&[2.7, 4.8], &[8.6, 10.1], &[6.8, 8.0]];
    let sig_d: [&[f64]; 3] = [&[3.3, 5.2], &[7.4, 8.0], &[5.3, 6.1]];
    let bkg_2d: [&[f64]; 3] = [&[50.0, 28.0], &[34.0, 16.0], &[14.0, 8.0]];
    let bkg_e: [&[f64]; 3] = [&[2.2, 1.6], &[1.9, 1.3], &[1.2, 0.9]];
    let bkg_u: [&[f64]; 3] = [&[47.0, 27.0], &[36.0, 17.5], &[16.0, 9.5]];
    let bkg_d: [&[f64]; 3] = [&[53.0, 29.0], &[32.0, 14.6], &[12.2, 6.7]];

    write_root_hists(
        &tmp.path().join("shapes_2d.root"),
        vec![
            make_th2d("data_obs", &x_edges, &y_edges, &data_2d, &data_e),
            make_th2d("sig", &x_edges, &y_edges, &sig_2d, &sig_e),
            make_th2d("sig_shUp", &x_edges, &y_edges, &sig_u, &sig_e),
            make_th2d("sig_shDown", &x_edges, &y_edges, &sig_d, &sig_e),
            make_th2d("bkg", &x_edges, &y_edges, &bkg_2d, &bkg_e),
            make_th2d("bkg_shUp", &x_edges, &y_edges, &bkg_u, &bkg_e),
            make_th2d("bkg_shDown", &x_edges, &y_edges, &bkg_d, &bkg_e),
        ],
    );

    // 2B-1: Morphed 2D TH2D + autoMCStats (matches Combine FastHisto2D order ix*ny + iy)
    let card_2d_bb = tmp.path().join("card_2d_bb.txt");
    std::fs::write(
        &card_2d_bb,
        "\
imax 1
jmax 1
kmax *
shapes * * shapes_2d.root $PROCESS $PROCESS_$SYSTEMATIC
---------------
bin          ch2d
observation  -1
---------------
bin          ch2d   ch2d
process      sig    bkg
process      0      1
rate         -1     -1
---------------
lumi         lnN    1.04   1.04
sh           shape  1      1
ch2d autoMCStats 0 0 1
",
    )
    .unwrap();

    let (_card, model, edges) = build_model_from_card_path(&card_2d_bb);
    assert_eq!(
        edges[0].1,
        BinEdges::TwoD {
            x: x_edges.to_vec(),
            y: y_edges.to_vec(),
        }
    );

    let fit_s = fit(&model, &[], None, &quiet).unwrap();
    let fit_b = fit(&model, &[("r".into(), 0.0)], None, &quiet).unwrap();
    let r_hat = fit_s.point[model.index("r").unwrap()];
    let sh_hat = fit_s.point[model.index("sh").unwrap()];
    let lumi_hat = fit_s.point[model.index("lumi").unwrap()];
    let nll_nll0 = fit_s.nll - fit_b.nll;
    assert_close(r_hat, 1.2802336243, 5e-4, 5e-4, "S2B 2D+BB r");
    assert_close(sh_hat, -0.1731650308, 5e-4, 5e-4, "S2B 2D+BB sh");
    assert_close(lumi_hat, 0.0958766378, 5e-4, 5e-4, "S2B 2D+BB lumi");
    assert_close(nll_nll0, -6.1792601565, 2e-4, 2e-4, "S2B 2D+BB nll_nll0");

    // Check profiled BB shifts in FastHisto2D order against Combine
    let (_, bb_x) = model.expected(&fit_s.point);
    let expected_bb = [
        0.1254007605,
        -0.0337037678,
        0.0030183975,
        -0.0078054735,
        0.0424495970,
        -0.0359721636,
    ];
    for (b, &exp_x) in expected_bb.iter().enumerate() {
        assert_close(
            bb_x[b],
            exp_x,
            5e-4,
            5e-4,
            &format!("S2B 2D+BB prop_binch2d_bin{b}"),
        );
    }

    // Write physical-binning 2D PostFitShapes ROOT file & verify yields + TH2D axes on readback
    let pfs_root = tmp.path().join("postfit_2d.root");
    let pfs_opts = PostFitShapesOptions {
        covariance: true,
        ..PostFitShapesOptions::default()
    };
    let summary = write_postfit_shapes(&model, Some(&edges), &pfs_root, &pfs_opts, &quiet).unwrap();
    let post = summary.channel("postfit", "ch2d").unwrap();
    let combine_sig = [3.931359, 6.465961, 10.147400, 11.330799, 7.559225, 8.773666];
    let combine_bkg = [
        50.986294, 28.230162, 33.787762, 15.803569, 13.773931, 7.766359,
    ];
    let combine_tot = [
        54.917652, 34.696121, 43.935162, 27.134369, 21.333155, 16.540026,
    ];
    for b in 0..6 {
        assert_close(
            post.process("sig").unwrap().values[b],
            combine_sig[b],
            2e-3,
            1e-3,
            &format!("S2B postfit sig[{b}]"),
        );
        assert_close(
            post.process("bkg").unwrap().values[b],
            combine_bkg[b],
            2e-3,
            1e-3,
            &format!("S2B postfit bkg[{b}]"),
        );
        assert_close(
            post.total_procs.values[b],
            combine_tot[b],
            2e-3,
            1e-3,
            &format!("S2B postfit total[{b}]"),
        );
    }

    let rf = RootFile::open(LocalFile::open(&pfs_root).unwrap()).unwrap();
    let keys = rf.directory_keys_at("ch2d_postfit").unwrap();
    let k_tot = keys.iter().find(|k| k.name == "TotalProcs").unwrap();
    let AnyHistogram::Two(h2) = rf.any_histogram(k_tot).unwrap() else {
        panic!("expected 2D TH2D in PostFitShapes ROOT file");
    };
    assert_eq!(h2.x_axis.bin_edges(), x_edges);
    assert_eq!(h2.y_axis.bin_edges(), y_edges);
    for ix in 0..3 {
        for iy in 0..2 {
            let flat_b = ix * 2 + iy;
            let cell = h2.cell(ix + 1, iy + 1).unwrap();
            assert_close(
                h2.contents[cell],
                post.total_procs.values[flat_b],
                1e-10,
                1e-10,
                &format!("S2B ROOT TH2D ({ix},{iy})"),
            );
        }
    }

    // 2B-2: Unmorphed 2D TH2D matches Combine's 2D RooDataHist directly (`s2d_nomorph`)
    let card_2d_nomorph = tmp.path().join("card_2d_nomorph.txt");
    std::fs::write(
        &card_2d_nomorph,
        "\
imax 1
jmax 1
kmax *
shapes * * shapes_2d.root $PROCESS $PROCESS_$SYSTEMATIC
---------------
bin          ch2d
observation  -1
---------------
bin          ch2d   ch2d
process      sig    bkg
process      0      1
rate         -1     -1
---------------
lumi         lnN    1.04   1.04
",
    )
    .unwrap();
    let (_, model_nm, _) = build_model_from_card_path(&card_2d_nomorph);
    let fit_nm_s = fit(&model_nm, &[], None, &quiet).unwrap();
    let fit_nm_b = fit(&model_nm, &[("r".into(), 0.0)], None, &quiet).unwrap();
    assert_close(
        fit_nm_s.point[model_nm.index("r").unwrap()],
        1.2239471104,
        2e-4,
        2e-4,
        "S2B 2D nomorph r",
    );
    assert_close(
        fit_nm_s.point[model_nm.index("lumi").unwrap()],
        0.1351414702,
        2e-4,
        2e-4,
        "S2B 2D nomorph lumi",
    );
    assert_close(
        fit_nm_s.nll - fit_nm_b.nll,
        -8.9182997492,
        1e-4,
        1e-4,
        "S2B 2D nomorph nll_nll0",
    );

    // 2C: Exact Schur-complement freeze identity vs (H_AA)^{-1} AND nonlinear refitting
    let cov_full = full_covariance(&model, &fit_s);
    let h_full = cov_full.clone().try_inverse().unwrap();
    let idx_sh = model.index("sh").unwrap();
    let cond_cov = schur_complement(&cov_full, &[idx_sh]).unwrap();
    let a_idx: Vec<usize> = (0..model.names.len()).filter(|&k| k != idx_sh).collect();
    let h_aa = DMatrix::from_fn(a_idx.len(), a_idx.len(), |r, c| {
        h_full[(a_idx[r], a_idx[c])]
    });
    let h_aa_inv = h_aa.try_inverse().unwrap();
    for (r, &i) in a_idx.iter().enumerate() {
        for (c, &j) in a_idx.iter().enumerate() {
            assert_close(
                cond_cov[(i, j)],
                h_aa_inv[(r, c)],
                1e-10,
                1e-10,
                &format!("Schur vs H_AA^-1 ({i},{j})"),
            );
        }
    }

    // Nonlinear refit with `sh` held constant at its MLE equals Schur-conditioned covariance!
    let fit_frozen = fit(&model, &[("sh".into(), sh_hat)], Some(&fit_s.point), &quiet).unwrap();
    let cov_refit = full_covariance(&model, &fit_frozen);
    let cond_named = condition_covariance(&model, &cov_full, &["sh".into()]).unwrap();
    for i in 0..model.names.len() {
        for j in 0..model.names.len() {
            assert_close(
                cond_named[(i, j)],
                cov_refit[(i, j)],
                5e-4,
                5e-3,
                &format!("Schur vs nonlinear refit cov ({i},{j})"),
            );
        }
    }

    // Shifted freeze (`sh=0.5`): conditional mean shifts `r` consistently with nonlinear refit
    let (shifted_pt, _) =
        condition_covariance_and_point(&model, &fit_s.point, &cov_full, &["sh=0.5".into()])
            .unwrap();
    let fit_shifted = fit(&model, &[("sh".into(), 0.5)], Some(&fit_s.point), &quiet).unwrap();
    assert_close(
        shifted_pt[model.index("r").unwrap()],
        fit_shifted.point[model.index("r").unwrap()],
        0.04,
        0.04,
        "Schur shifted r vs nonlinear refit (sh=0.5)",
    );

    // PostFitShapes with frozen_params does not overestimate uncertainties
    let pfs_frozen = compute_postfit_shapes(
        &model,
        Some(&edges),
        &PostFitShapesOptions {
            frozen_params: vec!["sh".into()],
            ..PostFitShapesOptions::default()
        },
        &quiet,
    )
    .unwrap();
    let pf_unfrozen = summary.channel("postfit", "ch2d").unwrap();
    let pf_frozen = pfs_frozen.channel("postfit", "ch2d").unwrap();
    for b in 0..6 {
        assert!(
            pf_frozen.total_procs.errors[b] <= pf_unfrozen.total_procs.errors[b] + 1e-12,
            "freezing sh must not increase postfit bin error in bin {b}"
        );
    }
}

// ============================================================================
// Suite 3 (G1.01, G1.02, G1.03): Selector + Snapshot::breakdown + prop_bin* freeze
// ============================================================================

#[test]
fn oracle_s3_selector_snapshot_breakdown_and_bb_freeze() {
    let tmp = TempDir::new("s3");
    let edges = [0.0, 100.0, 200.0, 300.0];

    write_root_hists(
        &tmp.path().join("shapes_s3.root"),
        vec![
            make_th1d(
                "data_obs",
                &edges,
                &[105.0, 74.0, 41.0],
                &[105.0_f64.sqrt(), 74.0_f64.sqrt(), 41.0_f64.sqrt()],
            ),
            make_th1d("sig", &edges, &[6.0, 14.0, 16.0], &[0.6, 0.9, 1.0]),
            make_th1d("sig_jesUp", &edges, &[5.6, 13.5, 17.5], &[0.6, 0.9, 1.0]),
            make_th1d("sig_jesDown", &edges, &[6.4, 14.4, 14.6], &[0.6, 0.9, 1.0]),
            make_th1d("bkg", &edges, &[94.0, 56.0, 22.0], &[3.5, 2.8, 1.8]),
            make_th1d("bkg_jesUp", &edges, &[89.0, 58.0, 25.0], &[3.5, 2.8, 1.8]),
            make_th1d("bkg_jesDown", &edges, &[99.0, 54.0, 19.3], &[3.5, 2.8, 1.8]),
        ],
    );

    let card_path = tmp.path().join("card_s3.txt");
    std::fs::write(
        &card_path,
        "\
imax 2
jmax 1
kmax *
shapes * ch1 shapes_s3.root $PROCESS $PROCESS_$SYSTEMATIC
shapes * cr1 FAKE
---------------
bin          ch1    cr1
observation  -1     198
---------------
bin          ch1    ch1    cr1
process      sig    bkg    bkg
process      0      1      1
rate         -1     -1     190.0
---------------
lumi         lnN    1.03   1.03   1.03
jes          shape  1      1      -
sig_th       lnN    1.08   -      -
bkg_th       lnN    -      1.06   1.06
bkg_norm     rateParam ch1 bkg 1.0 [0.2,5.0]
bkg_norm     rateParam cr1 bkg 1.0 [0.2,5.0]
ch1 autoMCStats 0 0 1
theory group = sig_th bkg_th
exp group = lumi jes
",
    )
    .unwrap();

    let (_card, model, _edges) = build_model_from_card_path(&card_path);

    // 1. Snapshot::breakdown (deltaNLL = 0.5 matching default Combine MultiDimFit --algo singles)
    let bd = breakdown(&model, &["theory".into(), "exp".into()], &quiet).unwrap();

    // Cross-check snapshot postfit parameters against Combine MultiDimFit snapshot
    let snap = &bd.snapshot;
    let snap_val = |name: &str| {
        let i = snap.names.iter().position(|n| n == name).unwrap();
        snap.values[i]
    };
    assert_close(snap_val("r"), 1.1281297017, 2e-4, 2e-4, "S3 snap r");
    assert_close(snap_val("lumi"), 0.0000075748, 5e-4, 5e-4, "S3 snap lumi");
    assert_close(snap_val("jes"), -0.0073979238, 5e-4, 5e-4, "S3 snap jes");
    assert_close(
        snap_val("sig_th"),
        0.0000181547,
        5e-4,
        5e-4,
        "S3 snap sig_th",
    );
    assert_close(
        snap_val("bkg_th"),
        -0.0000034044,
        5e-4,
        5e-4,
        "S3 snap bkg_th",
    );
    assert_close(
        snap_val("bkg_norm"),
        1.0424912203,
        5e-4,
        5e-4,
        "S3 snap bkg_norm",
    );
    assert_close(
        snap.bb_values[0],
        0.0062993775,
        1e-3,
        1e-3,
        "S3 snap prop_binch1_bin0",
    );
    assert_close(
        snap.bb_values[1],
        -0.0054404051,
        1e-3,
        1e-3,
        "S3 snap prop_binch1_bin1",
    );
    assert_close(
        snap.bb_values[2],
        0.0031365186,
        1e-3,
        1e-3,
        "S3 snap prop_binch1_bin2",
    );

    // Cross-check sequential breakdown intervals against live Combine MultiDimFit --snapshotName runs
    assert_close(bd.total[0], 0.69265521, 1e-3, 1e-3, "S3 total lo");
    assert_close(bd.total[2], 1.60203683, 1e-3, 1e-3, "S3 total hi");
    assert_close(
        bd.components[0].interval_after[0],
        0.69605559,
        1e-3,
        1e-3,
        "S3 no_theory lo",
    );
    assert_close(
        bd.components[0].interval_after[2],
        1.58652091,
        1e-3,
        1e-3,
        "S3 no_theory hi",
    );
    assert_close(
        bd.components[1].interval_after[0],
        0.75276011,
        1e-3,
        1e-3,
        "S3 no_theory_exp lo",
    );
    assert_close(
        bd.components[1].interval_after[2],
        1.52775276,
        1e-3,
        1e-3,
        "S3 no_theory_exp hi",
    );
    assert_close(bd.stat[0], 0.77062309, 1e-3, 1e-3, "S3 stat lo");
    assert_close(bd.stat[2], 1.50804746, 1e-3, 1e-3, "S3 stat hi");
    assert_eq!(bd.components[2].name, "rest");
    assert_eq!(bd.components[2].frozen.len(), 3);

    // Snapshot JSON save/load round-trip
    let snap_path = tmp.path().join("postfit.snap.json");
    snap.save(&snap_path).unwrap();
    let loaded_snap = Snapshot::load(&snap_path).unwrap();
    assert_eq!(loaded_snap.values.len(), snap.values.len());
    assert_eq!(loaded_snap.bb_values, snap.bb_values);

    // 2. Complement group `--freezeNuisanceGroups ^theory` from postfit snapshot
    let mut m_comp = model.clone();
    apply_combine_v11_config(
        &mut m_comp,
        &ParamConfig {
            snapshot: Some(loaded_snap),
            freeze_nuisance_groups: vec!["^theory".into()],
            ..ParamConfig::default()
        },
    )
    .unwrap();
    let fit_comp = fit(&m_comp, &[], None, &quiet).unwrap();
    let c_best = fit_comp.point[m_comp.index("r").unwrap()];
    let (c_lo_err, c_hi_err) = profile_poi_interval(&m_comp, &fit_comp, 0.5).unwrap();
    assert_close(c_best, 1.12806726, 1e-3, 1e-3, "S3 ^theory r");
    assert_close(c_best - c_lo_err, 0.76559359, 1e-3, 1e-3, "S3 ^theory lo");
    assert_close(c_best + c_hi_err, 1.52493668, 1e-3, 1e-3, "S3 ^theory hi");

    // 3. Individual `prop_binch1_bin0=0.5` frozen from clean model
    let mut m_bb0 = model.clone();
    apply_combine_v11_config(
        &mut m_bb0,
        &ParamConfig {
            set_parameters: vec!["prop_binch1_bin0=0.5".into()],
            freeze_parameters: vec!["prop_binch1_bin0".into()],
            ..ParamConfig::default()
        },
    )
    .unwrap();
    let fit_bb0 = fit(&m_bb0, &[], None, &quiet).unwrap();
    let b0_best = fit_bb0.point[m_bb0.index("r").unwrap()];
    let (b0_lo_err, b0_hi_err) = profile_poi_interval(&m_bb0, &fit_bb0, 0.5).unwrap();
    assert_close(b0_best, 1.11439216, 1e-3, 1e-3, "S3 bb_freeze0 r");
    assert_close(
        b0_best - b0_lo_err,
        0.68111730,
        1e-3,
        1e-3,
        "S3 bb_freeze0 lo",
    );
    assert_close(
        b0_best + b0_hi_err,
        1.58557403,
        1e-3,
        1e-3,
        "S3 bb_freeze0 hi",
    );

    // 4. Regex `rgx{prop_binch1_bin[01]}` frozen at 0
    let mut m_bbrgx = model.clone();
    let applied_rgx = apply_combine_v11_config(
        &mut m_bbrgx,
        &ParamConfig {
            freeze_parameters: vec!["rgx{prop_binch1_bin[01]}".into()],
            ..ParamConfig::default()
        },
    )
    .unwrap();
    assert_eq!(applied_rgx.frozen_bb_bins, vec![0, 1]);
    let fit_rgx = fit(&m_bbrgx, &[], None, &quiet).unwrap();
    let rgx_best = fit_rgx.point[m_bbrgx.index("r").unwrap()];
    let (rgx_lo_err, rgx_hi_err) = profile_poi_interval(&m_bbrgx, &fit_rgx, 0.5).unwrap();
    assert_close(rgx_best, 1.12788284, 1e-3, 1e-3, "S3 bb_rgx r");
    assert_close(
        rgx_best - rgx_lo_err,
        0.69668466,
        1e-3,
        1e-3,
        "S3 bb_rgx lo",
    );
    assert_close(
        rgx_best + rgx_hi_err,
        1.59560215,
        1e-3,
        1e-3,
        "S3 bb_rgx hi",
    );

    // 5. Combine v11.1.0 PR #1209 strict out-of-range error vs legacy v10.3.1 clamping
    let mut m_v11 = model.clone();
    let err = apply_combine_v11_config(
        &mut m_v11,
        &ParamConfig {
            set_parameters: vec!["bkg_norm=99.0".into()],
            clamp_v10_3: false,
            ..ParamConfig::default()
        },
    );
    assert!(
        err.is_err(),
        "v11.1.0 PR #1209 must reject out-of-range --setParameters"
    );
    let mut m_v10 = model.clone();
    apply_combine_v11_config(
        &mut m_v10,
        &ParamConfig {
            set_parameters: vec!["bkg_norm=99.0".into()],
            clamp_v10_3: true,
            ..ParamConfig::default()
        },
    )
    .unwrap();
    assert_close(
        m_v10.initial[m_v10.index("bkg_norm").unwrap()],
        5.0,
        1e-12,
        0.0,
        "v10.3.1 clamp",
    );

    // 6. breakdown_with at Combine's 68.00% CL threshold (0.4944731145) is strictly narrower than 0.5
    let bd68 = breakdown_with(&model, &["theory".into()], 0.4944731145, &quiet).unwrap();
    assert!(bd68.total_err[0] < bd.total_err[0] && bd68.total_err[1] < bd.total_err[1]);
}

// ============================================================================
// Suite 4 (G1.03, Wave 1 core seam): constr Formula Constraint + hist-mode=2
// ============================================================================

#[test]
fn oracle_s4_constr_and_hist_mode_2() {
    let tmp = TempDir::new("s4");

    // --- 4A: constr formula constraint (`@0/@1/@2` positional syntax) ---
    let card_constr_path = tmp.path().join("card_constr.txt");
    std::fs::write(
        &card_constr_path,
        "\
imax 3
jmax 1
kmax *
shapes * * FAKE
---------------
bin          b0     b1     b2
observation  128    82     142
---------------
bin          b0     b0     b1     b1     b2     b2
process      sig    bkg    sig    bkg    sig    bkg
process      0      1      0      1      0      1
rate         12     100    8      100    15     100
---------------
nu0          lnN    -      1.20   -      -      -      -
nu1          lnN    -      -      -      1.20   -      -
nu2          lnN    -      -      -      -      -      1.20
reg1         constr @0-2*@1+@2 {nu0,nu1,nu2} 0.35
reg2         constr @0-1.0-0.5*@1 {r,nu1} 0.60
",
    )
    .unwrap();

    let (_c, m_constr, _) = build_model_from_card_path(&card_constr_path);
    assert_eq!(m_constr.formula_constraints.len(), 2);
    let fit_s = fit(&m_constr, &[], None, &quiet).unwrap();
    let fit_b = fit(&m_constr, &[("r".into(), 0.0)], None, &quiet).unwrap();
    let r_hat = fit_s.point[m_constr.index("r").unwrap()];
    let (r_lo_err, r_hi_err) = profile_poi_interval(&m_constr, &fit_s, 0.5).unwrap();
    assert_close(r_hat, 1.3883040797, 2e-4, 2e-4, "S4A constr r");
    assert_close(
        r_hat - r_lo_err,
        0.9406229258,
        5e-4,
        5e-4,
        "S4A constr r_lo",
    );
    assert_close(
        r_hat + r_hi_err,
        1.8347077370,
        5e-4,
        5e-4,
        "S4A constr r_hi",
    );
    assert_close(
        fit_s.point[m_constr.index("nu0").unwrap()],
        -0.0802435324,
        2e-4,
        2e-4,
        "S4A constr nu0",
    );
    assert_close(
        fit_s.point[m_constr.index("nu1").unwrap()],
        -0.0180935411,
        2e-4,
        2e-4,
        "S4A constr nu1",
    );
    assert_close(
        fit_s.point[m_constr.index("nu2").unwrap()],
        0.2982844510,
        2e-4,
        2e-4,
        "S4A constr nu2",
    );
    assert_close(
        fit_s.nll - fit_b.nll,
        -4.7701606548,
        1e-4,
        1e-4,
        "S4A constr nll_nll0",
    );
    assert_close(
        fit_b.point[m_constr.index("nu0").unwrap()],
        0.3733846171,
        2e-4,
        2e-4,
        "S4A constr fit_b nu0",
    );
    assert_close(
        fit_b.point[m_constr.index("nu1").unwrap()],
        0.4315586985,
        2e-4,
        2e-4,
        "S4A constr fit_b nu1",
    );
    assert_close(
        fit_b.point[m_constr.index("nu2").unwrap()],
        0.9120168321,
        2e-4,
        2e-4,
        "S4A constr fit_b nu2",
    );

    // --- 4B: hist-mode=1 (normalized + AsymPow) vs hist-mode=2 (unnormalized linear morphing) ---
    let edges = [0.0, 100.0, 200.0, 300.0];
    write_root_hists(
        &tmp.path().join("shapes_hm.root"),
        vec![
            make_th1d(
                "data_obs",
                &edges,
                &[128.0, 125.0, 92.0],
                &[128.0_f64.sqrt(), 125.0_f64.sqrt(), 92.0_f64.sqrt()],
            ),
            make_th1d("sig", &edges, &[3.0, 10.0, 20.0], &[0.4, 0.7, 1.0]),
            make_th1d("bkg", &edges, &[100.0, 70.0, 30.0], &[3.0, 2.5, 1.5]),
            make_th1d("bkg_bigUp", &edges, &[120.0, 95.0, 50.0], &[3.0, 2.5, 1.5]),
            make_th1d("bkg_bigDown", &edges, &[82.0, 48.0, 18.0], &[3.0, 2.5, 1.5]),
        ],
    );

    for (hm, exp_r, exp_big, exp_b_big, exp_lo, exp_hi, exp_dnll) in [
        (
            1,
            2.2174308930,
            1.0233465232,
            2.0016829182,
            1.3142354488,
            3.1039836407,
            -2.7398571903,
        ),
        (
            2,
            2.2505480218,
            1.0054924190,
            2.2266052137,
            1.4727257490,
            3.0824406147,
            -4.4845504892,
        ),
    ] {
        let p = tmp.path().join(format!("card_hm{hm}.txt"));
        std::fs::write(
            &p,
            format!(
                "\
imax 1
jmax 1
kmax *
shapes * * shapes_hm.root $PROCESS $PROCESS_$SYSTEMATIC
---------------
bin          ch1
observation  -1
---------------
bin          ch1    ch1
process      sig    bkg
process      0      1
rate         -1     -1
---------------
big          shape  -      1
ch1 autoMCStats 0 0 {hm}
"
            ),
        )
        .unwrap();
        let (_, m, _) = build_model_from_card_path(&p);
        let fs = fit(&m, &[], None, &quiet).unwrap();
        let fb = fit(&m, &[("r".into(), 0.0)], None, &quiet).unwrap();
        let r_v = fs.point[m.index("r").unwrap()];
        let (lo_err, hi_err) = profile_poi_interval(&m, &fs, 0.5).unwrap();
        let big_v = fs.point[m.index("big").unwrap()];
        let b_big = fb.point[m.index("big").unwrap()];
        let dnll = fs.nll - fb.nll;
        assert_close(r_v, exp_r, 5e-4, 5e-4, &format!("S4B hm={hm} r"));
        assert_close(big_v, exp_big, 5e-4, 5e-4, &format!("S4B hm={hm} big"));
        assert_close(
            b_big,
            exp_b_big,
            5e-4,
            5e-4,
            &format!("S4B hm={hm} fit_b.big"),
        );
        assert_close(
            r_v - lo_err,
            exp_lo,
            1e-3,
            1e-3,
            &format!("S4B hm={hm} r_lo"),
        );
        assert_close(
            r_v + hi_err,
            exp_hi,
            1e-3,
            1e-3,
            &format!("S4B hm={hm} r_hi"),
        );
        assert_close(dnll, exp_dnll, 2e-4, 2e-4, &format!("S4B hm={hm} nll_nll0"));
    }
}

// ============================================================================
// Suite 5 (G1.10, G1.11): FastScan Derivatives + Fixed pulls::compat_asym + GofSummary
// ============================================================================

#[test]
fn oracle_s5_fast_scan_pulls_compat_asym_and_gof_json() {
    let tmp = TempDir::new("s5");

    // --- 5A: FastScan analytic 1st/2nd derivatives + Combine 1D NLL slice parity ---
    let edges = [0.0, 100.0, 200.0, 300.0];
    write_root_hists(
        &tmp.path().join("shapes_s3.root"),
        vec![
            make_th1d(
                "data_obs",
                &edges,
                &[105.0, 74.0, 41.0],
                &[105.0_f64.sqrt(), 74.0_f64.sqrt(), 41.0_f64.sqrt()],
            ),
            make_th1d("sig", &edges, &[6.0, 14.0, 16.0], &[0.6, 0.9, 1.0]),
            make_th1d("sig_jesUp", &edges, &[5.6, 13.5, 17.5], &[0.6, 0.9, 1.0]),
            make_th1d("sig_jesDown", &edges, &[6.4, 14.4, 14.6], &[0.6, 0.9, 1.0]),
            make_th1d("bkg", &edges, &[94.0, 56.0, 22.0], &[3.5, 2.8, 1.8]),
            make_th1d("bkg_jesUp", &edges, &[89.0, 58.0, 25.0], &[3.5, 2.8, 1.8]),
            make_th1d("bkg_jesDown", &edges, &[99.0, 54.0, 19.3], &[3.5, 2.8, 1.8]),
        ],
    );
    let card_s3 = tmp.path().join("card_s3.txt");
    std::fs::write(
        &card_s3,
        "\
imax 2
jmax 1
kmax *
shapes * ch1 shapes_s3.root $PROCESS $PROCESS_$SYSTEMATIC
shapes * cr1 FAKE
---------------
bin          ch1    cr1
observation  -1     198
---------------
bin          ch1    ch1    cr1
process      sig    bkg    bkg
process      0      1      1
rate         -1     -1     190.0
---------------
lumi         lnN    1.03   1.03   1.03
jes          shape  1      1      -
sig_th       lnN    1.08   -      -
bkg_th       lnN    -      1.06   1.06
bkg_norm     rateParam ch1 bkg 1.0 [0.2,5.0]
bkg_norm     rateParam cr1 bkg 1.0 [0.2,5.0]
ch1 autoMCStats 0 0 1
",
    )
    .unwrap();
    let (_, m3, _) = build_model_from_card_path(&card_s3);
    let best3 = fit(&m3, &[], None, &quiet).unwrap();
    let scan = fast_scan(
        &m3,
        &best3.point,
        &FastScanConfig {
            points: 21,
            ranges: vec![
                ("r".into(), 0.2, 2.5),
                ("jes".into(), -2.0, 2.0),
                ("bkg_norm".into(), 0.6, 1.5),
            ],
            ..FastScanConfig::default()
        },
    )
    .unwrap();

    // Verify analytic 1st and 2nd derivatives against central finite differences on every interior point
    let h1 = 1e-6;
    let h2 = 1e-4;
    for pname in ["r", "jes", "bkg_norm", "lumi", "sig_th", "bkg_th"] {
        let sl = scan.slice(pname).unwrap();
        let k = sl.index;
        for pt in &sl.points {
            let mut p_plus = best3.point.clone();
            let mut p_minus = best3.point.clone();
            let mut p_mid = best3.point.clone();
            p_mid[k] = pt.theta;
            p_plus[k] = pt.theta + h1;
            p_minus[k] = pt.theta - h1;
            let fd_grad = (m3.nll(&p_plus) - m3.nll(&p_minus)) / (2.0 * h1);
            assert_close(
                pt.grad,
                fd_grad,
                5e-5,
                1e-5,
                &format!("FastScan grad {pname}@{:.3}", pt.theta),
            );
            // Skip exact C^2 smoothstep boundary |theta|=0.5 or 1.0 where 3rd derivative jumps
            if (pt.theta.abs() - 0.5).abs() > 0.02 && (pt.theta.abs() - 1.0).abs() > 0.02 {
                p_plus[k] = pt.theta + h2;
                p_minus[k] = pt.theta - h2;
                let fd_d2 = (m3.nll(&p_plus) - 2.0 * m3.nll(&p_mid) + m3.nll(&p_minus)) / (h2 * h2);
                assert_close(
                    pt.d2nll,
                    fd_d2,
                    5e-3,
                    2e-3,
                    &format!("FastScan d2nll {pname}@{:.3}", pt.theta),
                );
            }
        }
    }

    // Freeze prop_bin* at snapshot values and verify FastScan deltaNLL matches live Combine createNLL!
    let mut m3_bb_fixed = m3.clone();
    let (_, bb_hat) = m3.expected(&best3.point);
    for (b, &v) in bb_hat.iter().enumerate() {
        if m3_bb_fixed.bb[b] {
            m3_bb_fixed.bb_frozen[b] = Some(v);
        }
    }
    let scan_comb = fast_scan(
        &m3_bb_fixed,
        &best3.point,
        &FastScanConfig {
            points: 3,
            ranges: vec![
                ("r".into(), 0.5, 2.0),
                ("jes".into(), -1.5, 1.5),
                ("bkg_norm".into(), 0.8, 1.3),
            ],
            ..FastScanConfig::default()
        },
    )
    .unwrap();
    assert_close(
        scan_comb.slice("r").unwrap().points[0].delta_nll,
        2.1154398192,
        5e-4,
        5e-4,
        "FastScan vs Combine r=0.5",
    );
    assert_close(
        scan_comb.slice("r").unwrap().points[2].delta_nll,
        2.9772656104,
        5e-4,
        5e-4,
        "FastScan vs Combine r=2.0",
    );
    assert_close(
        scan_comb.slice("jes").unwrap().points[0].delta_nll,
        2.0650300153,
        5e-4,
        5e-4,
        "FastScan vs Combine jes=-1.5",
    );
    assert_close(
        scan_comb.slice("jes").unwrap().points[1].delta_nll,
        0.0000523706,
        5e-5,
        1e-2,
        "FastScan vs Combine jes=0.0",
    );
    assert_close(
        scan_comb.slice("jes").unwrap().points[2].delta_nll,
        2.1195604725,
        5e-4,
        5e-4,
        "FastScan vs Combine jes=+1.5",
    );
    assert_close(
        scan_comb.slice("bkg_norm").unwrap().points[0].delta_nll,
        11.0782834771,
        2e-3,
        5e-4,
        "FastScan vs Combine bkg_norm=0.8",
    );
    assert_close(
        scan_comb.slice("bkg_norm").unwrap().points[2].delta_nll,
        9.2335654860,
        2e-3,
        5e-4,
        "FastScan vs Combine bkg_norm=1.3",
    );

    // --- 5B: Fixed pulls::compat_asym + PullTable + fixed linear impact ---
    let card_s5_path = tmp.path().join("card_s5.txt");
    std::fs::write(
        &card_s5_path,
        "\
imax 3
jmax 1
kmax *
shapes * * FAKE
---------------
bin          b1     b2     b3
observation  120    85     42
---------------
bin          b1     b1     b2     b2     b3     b3
process      sig    bkg    sig    bkg    sig    bkg
process      0      1      0      1      0      1
rate         5      100    10     70     15     25
---------------
lumi         lnN    1.03   1.03   1.03   1.03   1.03   1.03
bkg_sys      lnN    -      1.15   -      1.15   -      1.15
asym_p       rateParam b1 bkg 1.0 [0.2,3.0]
asym_p       param 1.0 -0.10/+0.20 [0.2,3.0]
",
    )
    .unwrap();
    let (_, m5, _) = build_model_from_card_path(&card_s5_path);
    let diag5 = fit_diagnostics(&m5, 0, 1, false, &quiet).unwrap();
    let table = PullTable::from_diagnostics(&m5, &diag5, PullDef::CompatAsym);

    let row_bkg = table.rows.iter().find(|r| r.name == "bkg_sys").unwrap();
    let row_asym = table.rows.iter().find(|r| r.name == "asym_p").unwrap();
    let row_lumi = table.rows.iter().find(|r| r.name == "lumi").unwrap();
    let fs_bkg = row_bkg.fit_s.as_ref().unwrap();
    let fs_asym = row_asym.fit_s.as_ref().unwrap();
    let fs_lumi = row_lumi.fit_s.as_ref().unwrap();

    assert_close(table.poi_value.unwrap(), 1.0839992932, 2e-4, 2e-4, "S5 r");
    assert_close(fs_bkg.value, 0.3232763112, 2e-4, 2e-4, "S5 bkg_sys");
    assert_close(fs_bkg.err_lo, 0.7247923984, 5e-4, 1e-3, "S5 bkg_sys err");
    assert_close(fs_asym.value, 1.0732226060, 2e-4, 2e-4, "S5 asym_p");
    assert_close(fs_lumi.value, 0.0683760904, 2e-4, 2e-4, "S5 lumi");
    assert_close(
        fs_bkg.rho_poi.unwrap(),
        -0.5653848642,
        5e-4,
        1e-3,
        "S5 corr(bkg_sys,r)",
    );
    assert_close(
        fs_asym.rho_poi.unwrap(),
        0.2787638274,
        5e-4,
        1e-3,
        "S5 corr(asym_p,r)",
    );
    assert_close(
        fs_lumi.rho_poi.unwrap(),
        -0.1529410345,
        5e-4,
        1e-3,
        "S5 corr(lumi,r)",
    );

    // Fixed linear impact = rho * sigma_r (fixes Combine diffNuisances.py:409 extra sigma_theta bug)
    assert_close(
        fs_bkg.approx_impact.unwrap(),
        linear_impact(fs_bkg.rho_poi.unwrap(), table.poi_error.unwrap()),
        1e-12,
        1e-12,
        "S5 fixed linear impact",
    );

    // Fixed compat_asym: equals diff_pull_asym identically AND deconvolved data-only estimate
    // matches Combine's true unconstrained `--redefineSignalPOIs r,bkg_sys` fit (+0.6739, -1.052/+0.947)!
    let c_bkg = compat_asym(fs_bkg.value, fs_bkg.err_lo, fs_bkg.err_hi, 0.0, 1.0, 1.0);
    let d_bkg = diff_pull_asym(fs_bkg.value, fs_bkg.err_lo, fs_bkg.err_hi, 0.0, 1.0, 1.0);
    assert_close(
        c_bkg.pull.value().unwrap(),
        d_bkg.value().unwrap(),
        1e-12,
        1e-12,
        "S5 compat_asym == diff_pull_asym",
    );
    assert_close(
        c_bkg.data_only_value.unwrap(),
        0.6738973856,
        0.02,
        0.02,
        "S5 deconvolved data_only_value vs Combine unconstrained",
    );
    assert_close(
        c_bkg.data_only_err.unwrap(),
        1.0518,
        0.03,
        0.03,
        "S5 deconvolved data_only_err vs Combine unconstrained",
    );

    // Asymmetric param pulls compute cleanly (avoiding Combine diffNuisances.py's ZeroDivisionError)
    assert!(matches!(fs_asym.rel_diff, PullValue::Defined(_)));
    assert!(matches!(fs_asym.compat.pull, PullValue::Defined(_)));

    // --- 5C: GofSummary vs verbatim combineTool.py -M CollectGoodnessOfFit JSON ---
    let fit_s5 = &diag5.fit_s.as_ref().unwrap().result;
    let nll_sat: f64 = m5
        .n_obs
        .iter()
        .map(|&n| if n > 0.0 { n - n * n.ln() } else { 0.0 })
        .sum();
    let sat_t = 2.0 * (fit_s5.nll - nll_sat);
    assert_close(sat_t, 0.29165876197046836, 1e-4, 1e-4, "S5 saturated GoF");

    // Verbatim JSON emitted by `combineTool.py -M CollectGoodnessOfFit` in cascades-combine
    let combine_gof_json: Value = serde_json::from_str(
        r#"{
          "125.0": {
            "obs": [0.29165876197046836],
            "p": 0.95,
            "toy": [
              1.0221648653108029, 3.5176587763968556, 1.8217586957852145, 5.8997302107240595,
              2.831475406891111, 2.9390807167103894, 6.561404939252001, 0.8546953454289619,
              2.8246793075259253, 1.070041160771097, 1.3555169792000337, 4.799962961381471,
              3.8491661761035667, 0.7291860318378878, 0.612566146582253, 0.20971072601606083,
              0.4727808688727672, 2.3798987669587888, 2.461378018908186, 5.402800565736437
            ]
          }
        }"#,
    )
    .unwrap();
    let parsed = GofSummary::from_json(&combine_gof_json, Some("125")).unwrap();
    assert_close(parsed.mass, 125.0, 1e-12, 0.0, "GofSummary mass");
    assert_close(
        parsed.obs,
        0.29165876197046836,
        1e-12,
        0.0,
        "GofSummary obs",
    );
    assert_eq!(parsed.toys.len(), 20);
    assert_close(parsed.p_value.unwrap(), 0.95, 1e-12, 0.0, "GofSummary p");

    let out_json = parsed.to_json();
    let entry = out_json.get("125.0").expect("mass key '125.0'");
    assert_eq!(entry["obs"].as_array().unwrap().len(), 1);
    assert_eq!(entry["toy"].as_array().unwrap().len(), 20);
    assert_close(
        entry["p"].as_f64().unwrap(),
        0.95,
        1e-12,
        0.0,
        "GofSummary exported p",
    );
}

// ============================================================================
// Stage 1A Regression Oracle Tests (Ignored pending Stage 1A bugfixes on wave-1)
// ============================================================================

/// Blocked on Stage 1A Bug #1A (`src/shapes.rs:522-526`):
/// `shape_rename_map` is keyed by `(syst_name, bin, process)` in `datacard.rs`/`nuisance_edit.rs`,
/// but looked up as `(ch, p, syst.name)` in `shapes.rs:524`.
#[test]
fn oracle_reg_shape_rename_map_matches_combine() {
    let tmp = TempDir::new("reg_ren");
    write_1d_nonuniform_shapes(&tmp.path().join("shapes_1d.root"));
    let p_ren = tmp.path().join("card_ren.txt");
    std::fs::write(
        &p_ren,
        "\
imax 1
jmax 1
kmax *
shapes * * shapes_1d.root $PROCESS $PROCESS_$SYSTEMATIC
bin ch1
observation -1
bin ch1 ch1
process sig bkg
process 0 1
rate -1 -1
lumi lnN 1.03 1.03
jes shape 1 1
ch1 autoMCStats 0 0 1
nuisance edit rename bkg ch1 jes jes_bkg
",
    )
    .unwrap();
    let (_, m, _) = build_model_from_card_path(&p_ren);
    let fs = fit(&m, &[], None, &quiet).unwrap();
    // Live Combine v10.3.1 FitDiagnostics reference:
    assert_close(
        fs.point[m.index("r").unwrap()],
        1.4003869911,
        5e-4,
        5e-4,
        "shape_rename r",
    );
    assert_close(
        fs.point[m.index("jes").unwrap()],
        -0.1084116460,
        5e-4,
        5e-4,
        "shape_rename jes",
    );
    assert_close(
        fs.point[m.index("jes_bkg").unwrap()],
        -0.2026116775,
        5e-4,
        5e-4,
        "shape_rename jes_bkg",
    );
    assert_close(
        fs.point[m.index("lumi").unwrap()],
        0.1038960463,
        5e-4,
        5e-4,
        "shape_rename lumi",
    );
}

/// Blocked on Stage 1A Bug #1B (`src/shapes.rs:531-533`):
/// `flipped_shapes` is keyed by `(syst_name, bin, process)` in `datacard.rs`/`nuisance_edit.rs`,
/// but checked as `(ch, p, syst.name)` in `shapes.rs:531`.
#[test]
fn oracle_reg_flipped_shapes_matches_combine() {
    let tmp = TempDir::new("reg_flip");
    write_1d_nonuniform_shapes(&tmp.path().join("shapes_1d.root"));
    let p_flip = tmp.path().join("card_flip.txt");
    std::fs::write(
        &p_flip,
        "\
imax 1
jmax 1
kmax *
shapes * * shapes_1d.root $PROCESS $PROCESS_$SYSTEMATIC
bin ch1
observation -1
bin ch1 ch1
process sig bkg
process 0 1
rate -1 -1
lumi lnN 1.03 1.03
jes shape 1 1
ch1 autoMCStats 0 0 1
nuisance edit flip bkg ch1 jes
",
    )
    .unwrap();
    let (_, m, _) = build_model_from_card_path(&p_flip);
    let fs = fit(&m, &[], None, &quiet).unwrap();
    let fb = fit(&m, &[("r".into(), 0.0)], None, &quiet).unwrap();
    // Live Combine v10.3.1 reference (with bkg_jesUp/bkg_jesDown swapped):
    assert_close(
        fs.point[m.index("r").unwrap()],
        1.3458235973,
        5e-4,
        5e-4,
        "flipped_shapes r",
    );
    assert_close(
        fs.point[m.index("jes").unwrap()],
        0.1201682244,
        5e-4,
        5e-4,
        "flipped_shapes jes",
    );
    assert_close(
        fs.point[m.index("lumi").unwrap()],
        0.1316670825,
        5e-4,
        5e-4,
        "flipped_shapes lumi",
    );
    assert_close(
        fs.nll - fb.nll,
        -4.4199581759,
        2e-4,
        2e-4,
        "flipped_shapes nll_nll0",
    );
}

/// Blocked on Stage 1A Bug #2 (`src/shapes.rs:538-544`):
/// `shape?` asymmetric lnN fallback stored in `card.shape_opt_asym` is ignored by `shapes::expand`,
/// which pushes `(1/scale, scale) = (1.0, 1.0)` instead of `(kd, ku)`.
#[test]
fn oracle_reg_shape_opt_asym_fallback_matches_combine() {
    let tmp = TempDir::new("reg_asym");
    write_1d_nonuniform_shapes(&tmp.path().join("shapes_1d.root"));
    let p_asym = tmp.path().join("card_asym.txt");
    std::fs::write(
        &p_asym,
        "\
imax 2
jmax 1
kmax *
shapes * a FAKE
shapes * s shapes_1d.root $PROCESS $PROCESS_$SYSTEMATIC
bin s a
observation -1 140
bin s s a a
process sig bkg sig bkg
process 0 1 0 1
rate -1 -1 10 100
jes shape? 1.0 1.0 - 0.85/1.2
",
    )
    .unwrap();
    let (_, m, _) = build_model_from_card_path(&p_asym);
    let fs = fit(&m, &[], None, &quiet).unwrap();
    // Live Combine v10.3.1 FitDiagnostics reference:
    assert_close(
        fs.point[m.index("r").unwrap()],
        1.2060512127,
        5e-4,
        5e-4,
        "shape? asym r",
    );
    assert_close(
        fs.point[m.index("jes").unwrap()],
        0.7379480073,
        5e-4,
        5e-4,
        "shape? asym jes",
    );
}

/// Blocked on Stage 1A Bug #3 (`src/model.rs:878`):
/// `datacard.rs:973` parses Combine's canonical named-variable 4-token `constr` syntax
/// (`reg1 constr nu0-2*nu1+nu2 0.35`), but `Model::build` passes the raw named formula directly
/// to `formula::parse` without rewriting `c.args[i]` -> `@i`.
#[test]
fn oracle_reg_constr_named_vars_matches_combine() {
    let tmp = TempDir::new("reg_constr");
    let p_named = tmp.path().join("card_constr_named.txt");
    std::fs::write(
        &p_named,
        "\
imax 3
jmax 1
kmax *
shapes * * FAKE
bin b0 b1 b2
observation 128 82 142
bin b0 b0 b1 b1 b2 b2
process sig bkg sig bkg sig bkg
process 0 1 0 1 0 1
rate 12 100 8 100 15 100
nu0 lnN - 1.20 - - - -
nu1 lnN - - - 1.20 - -
nu2 lnN - - - - - 1.20
reg1 constr nu0-2*nu1+nu2 0.35
reg2 constr r-1.0-0.5*nu1 0.60
",
    )
    .unwrap();
    let (_, m, _) = build_model_from_card_path(&p_named);
    let fs = fit(&m, &[], None, &quiet).unwrap();
    let fb = fit(&m, &[("r".into(), 0.0)], None, &quiet).unwrap();
    // Identical to positional syntax in Combine v10.3.1:
    assert_close(
        fs.point[m.index("r").unwrap()],
        1.3883040797,
        2e-4,
        2e-4,
        "constr named r",
    );
    assert_close(
        fs.point[m.index("nu0").unwrap()],
        -0.0802435324,
        2e-4,
        2e-4,
        "constr named nu0",
    );
    assert_close(
        fs.point[m.index("nu1").unwrap()],
        -0.0180935411,
        2e-4,
        2e-4,
        "constr named nu1",
    );
    assert_close(
        fs.point[m.index("nu2").unwrap()],
        0.2982844510,
        2e-4,
        2e-4,
        "constr named nu2",
    );
    assert_close(
        fs.nll - fb.nll,
        -4.7701606548,
        1e-4,
        1e-4,
        "constr named nll_nll0",
    );
}
