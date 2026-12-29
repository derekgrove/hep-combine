//! Wave 1A regression tests for `src/shapes.rs` audit fixes:
//! - `CARD-01`: Missing shapes ROOT files (and unresolved `$KEYWORD` paths) fail closed instead
//!   of silently falling back to a counting experiment; `FAKE` rules continue to work cleanly.
//! - `CARD-02`: Unmorphed `TemplateMode::Density` templates clip negative nominal bins to the
//!   `1e-9` density floor and renormalize back to the signed TH1 integral (matching Combine
//!   `FastVerticalInterpHistPdf2` and `hep-combine`'s morphed `Density` path), while
//!   `TemplateMode::Events` (`autoMCStats`, matching `CMSHistFunc`) clips without renormalizing.
//! - `CARD-04`: `data_obs` is always cross-checked against `observation` (exact Combine
//!   `ShapeTools.py:539-544` tolerance), and 1-bin shape channels also run both `observation`
//!   and `rate` cross-checks before any early return.
//! - `CARD-11`: Duplicate `(process, channel)` entries in `card.shapes` fail loudly in `expand`,
//!   `read_bin_edges`, and `read_cells`.
//! - `CARD-12`: Only `-1` is treated as the "take from histogram" sentinel (`ShapeTools.py:537, 546`),
//!   while legitimate negative rates on counting/`FAKE` interference models remain allowed.
//! - `CLI-15`: `Expanded::shape_files` and `shapes::expand_with_files` record sorted, deduplicated,
//!   canonicalized paths of every ROOT file opened during expansion (including 1-bin shape cards
//!   and per-systematic ROOT files).
//! - `CARD-18`: Indexed shape systematic expansion preserves rename, flip, and `shape?` asymmetric
//!   fallback semantics cleanly on larger multi-channel cards.

mod common;

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};

use common::assert_close;
use hep_combine::fit::fit;
use hep_combine::model::TemplateMode;
use hep_combine::shapes::{self, BinEdges};
use hep_combine::{datacard, quiet, Model};
use hep_root::write::{Axis, Directory, Histogram, HistogramClass, Options as WriteOptions};

static COUNTER: AtomicUsize = AtomicUsize::new(0);

struct ScratchDir(PathBuf);

impl ScratchDir {
    fn new(tag: &str) -> Self {
        let n = COUNTER.fetch_add(1, Ordering::Relaxed);
        let dir = PathBuf::from(env!("CARGO_TARGET_TMPDIR"))
            .join(format!("wave1a_shapes_{tag}_{}_{n}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        Self(dir)
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for ScratchDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn make_th1d(name: &str, edges: &[f64], vals: &[f64], errs: Option<&[f64]>) -> Histogram {
    assert_eq!(edges.len(), vals.len() + 1);
    let h = Histogram::new(
        HistogramClass::TH1D,
        name,
        name,
        Axis::Variable(edges.to_vec()),
    )
    .with_values(vals);
    if let Some(e) = errs {
        let vars: Vec<f64> = e.iter().map(|x| x * x).collect();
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

fn write_root_subdirs(path: &Path, subdirs: Vec<(&str, Vec<Histogram>)>) {
    let mut root = Directory::new();
    for (sub_name, hists) in subdirs {
        let mut sub = Directory::new();
        for h in hists {
            sub.add_histogram(h).unwrap();
        }
        root.add_directory(sub_name, sub).unwrap();
    }
    root.write_file(path, &WriteOptions::default()).unwrap();
}

fn write_card(dir: &Path, name: &str, text: &str) -> PathBuf {
    let p = dir.join(name);
    std::fs::write(&p, text).unwrap();
    p
}

// ============================================================================
// CARD-01: Missing shapes ROOT file / unresolved $KEYWORD must fail closed
// ============================================================================

#[test]
fn card01_missing_shapes_file_and_unresolved_keyword_fail_closed_while_fake_works() {
    let dir = ScratchDir::new("card01");

    // 1) Explicit rates/observations, no shape systs, no autoMCStats, missing shapes ROOT file.
    let missing_path = write_card(
        dir.path(),
        "missing.txt",
        "\
imax 1
jmax 1
kmax 1
shapes * * nonexistent.root $CHANNEL/$PROCESS
bin sr
observation 12
bin     sr  sr
process sig bkg
process 0   1
rate    3.0 9.0
lumi lnN 1.02 1.02
",
    );
    let card_missing = datacard::read(missing_path.to_str().unwrap()).unwrap();
    let err_exp = shapes::expand(&card_missing, "125", &quiet)
        .expect_err("CARD-01: missing shapes file must error in expand");
    assert!(
        err_exp.contains("nonexistent.root"),
        "expected missing path in error, got: {err_exp}"
    );
    let err_edges = shapes::read_bin_edges(&card_missing, "125")
        .expect_err("CARD-01: missing shapes file must error in read_bin_edges");
    assert!(
        err_edges.contains("nonexistent.root"),
        "expected missing path in read_bin_edges error, got: {err_edges}"
    );
    assert!(
        hep_combine::load(missing_path.to_str().unwrap(), "125", &quiet).is_err(),
        "CARD-01: hep_combine::load must fail closed on missing shapes file"
    );

    // 2) Unsupported `$KEYWORD` left unresolved in the shapes file path must also fail closed.
    let kw_path = write_card(
        dir.path(),
        "unresolved_kw.txt",
        "\
imax 1
jmax 1
kmax 0
shapes * * $UNSUPPORTED_ERA/shapes.root $CHANNEL/$PROCESS
bin sr
observation 12
bin     sr  sr
process sig bkg
process 0   1
rate    3.0 9.0
",
    );
    let card_kw = datacard::read(kw_path.to_str().unwrap()).unwrap();
    let err_kw = shapes::expand(&card_kw, "125", &quiet)
        .expect_err("CARD-01: unresolved $KEYWORD path must fail closed");
    assert!(
        err_kw.contains("$UNSUPPORTED_ERA"),
        "expected unresolved keyword path in error, got: {err_kw}"
    );
    assert!(
        shapes::read_bin_edges(&card_kw, "125").is_err(),
        "CARD-01: unresolved $KEYWORD path must fail in read_bin_edges"
    );

    // 3) Separate `data_obs` shapes rule pointing to a missing file must also fail closed even on
    //    a 1-bin card whose process histograms exist.
    let proc_root = dir.path().join("procs.root");
    write_root_hists(
        &proc_root,
        vec![
            make_th1d("sig", &[0.0, 1.0], &[3.0], Some(&[0.3])),
            make_th1d("bkg", &[0.0, 1.0], &[9.0], Some(&[0.9])),
        ],
    );
    let missing_data_path = write_card(
        dir.path(),
        "missing_data.txt",
        "\
imax 1
jmax 1
kmax 0
shapes *        sr procs.root $PROCESS
shapes data_obs sr missing_data.root data_obs
bin sr
observation 12
bin     sr  sr
process sig bkg
process 0   1
rate    3.0 9.0
",
    );
    let card_missing_data = datacard::read(missing_data_path.to_str().unwrap()).unwrap();
    let err_data = shapes::expand(&card_missing_data, "125", &quiet)
        .expect_err("CARD-01: missing data_obs ROOT file must fail closed");
    assert!(
        err_data.contains("missing_data.root"),
        "expected missing_data.root in error, got: {err_data}"
    );

    // 4) `FAKE` shapes rule continues to fall back cleanly to counting with no opened files.
    let fake_path = write_card(
        dir.path(),
        "fake.txt",
        "\
imax 1
jmax 1
kmax 1
shapes * * FAKE
bin sr
observation 12
bin     sr  sr
process sig bkg
process 0   1
rate    3.0 9.0
lumi lnN 1.02 1.02
",
    );
    let card_fake = datacard::read(fake_path.to_str().unwrap()).unwrap();
    let (expanded_fake, files_fake) =
        shapes::expand_with_files(&card_fake, "125", &quiet).expect("FAKE card expands cleanly");
    assert!(expanded_fake.is_none());
    assert!(files_fake.is_empty());
    let edges_fake = shapes::read_bin_edges(&card_fake, "125").expect("FAKE edges succeed");
    assert_eq!(
        edges_fake,
        vec![("sr".into(), BinEdges::OneD(vec![0.0, 1.0]))]
    );
    let (_, model_fake) = hep_combine::load(fake_path.to_str().unwrap(), "125", &quiet).unwrap();
    let fit_fake = fit(&model_fake, &[], None, &quiet).unwrap();
    assert!(fit_fake.converged);
    assert_close(
        fit_fake.point[model_fake.index("r").unwrap()],
        1.0,
        1e-6,
        0.0,
        "FAKE r",
    );
}

// ============================================================================
// CARD-02: Negative bins — Density (clip & renorm) vs Events (clip, no renorm)
// ============================================================================

#[test]
fn card02_negative_bin_density_vs_events_matches_combine_parity() {
    let dir = ScratchDir::new("card02");
    let edges = [0.0, 1.0, 2.0, 3.0, 4.0, 5.0];
    // Matches repro/datacard-frontend/t2/t.root (`neg/`):
    //   data_obs = [12, 9, 7, 5, 3]
    //   sig      = [0.5, 1.0, 1.5, 1.0, 0.5] (integral = 4.5)
    //   bkg      = [10, 8, 6, -0.5, 2.5] (signed integral = 26.0, clipped sum = 26.5)
    let root_path = dir.path().join("neg.root");
    write_root_subdirs(
        &root_path,
        vec![(
            "neg",
            vec![
                make_th1d("data_obs", &edges, &[12.0, 9.0, 7.0, 5.0, 3.0], None),
                make_th1d(
                    "sig",
                    &edges,
                    &[0.5, 1.0, 1.5, 1.0, 0.5],
                    Some(&[0.1, 0.15, 0.2, 0.15, 0.1]),
                ),
                make_th1d(
                    "bkg",
                    &edges,
                    &[10.0, 8.0, 6.0, -0.5, 2.5],
                    Some(&[0.5, 0.4, 0.35, 0.25, 0.2]),
                ),
                make_th1d(
                    "bkg_shpUp",
                    &edges,
                    &[11.0, 8.2, 5.8, -0.4, 2.2],
                    Some(&[0.5, 0.4, 0.35, 0.25, 0.2]),
                ),
                make_th1d(
                    "bkg_shpDown",
                    &edges,
                    &[9.0, 7.8, 6.2, -0.6, 2.8],
                    Some(&[0.5, 0.4, 0.35, 0.25, 0.2]),
                ),
            ],
        )],
    );

    // 1) Unmorphed Density (NO autoMCStats, NO shape nuisance — mirrors `t2/negA.txt`).
    //    Combine gives r = +2.9108 ± 1.0629 (signed integral 26.0 preserved after clipping).
    let neg_a_path = write_card(
        dir.path(),
        "negA.txt",
        "\
imax 1
jmax 1
kmax *
shapes * * neg.root neg/$PROCESS neg/$PROCESS_$SYSTEMATIC
bin neg
observation -1
bin     neg neg
process sig bkg
process 0   1
rate    -1  -1
lumi lnN 1.02 1.02
",
    );
    let card_a = datacard::read(neg_a_path.to_str().unwrap()).unwrap();
    let (exp_a, mc_a, extra_a) = shapes::expand(&card_a, "125", &quiet).unwrap().unwrap();
    assert!(
        extra_a.templates.is_empty(),
        "unmorphed Density keeps templates empty"
    );
    // Background bins occupy cells 5..10 (sig is 0..5).
    let bkg_rates_a = &exp_a.rates[5..10];
    let bkg_sum_a: f64 = bkg_rates_a.iter().sum();
    assert_close(
        bkg_sum_a,
        26.0,
        1e-12,
        0.0,
        "unmorphed Density signed integral",
    );
    assert!(
        bkg_rates_a.iter().all(|&v| v > 0.0),
        "clipped bins must be strictly positive (1e-9 density floor): {bkg_rates_a:?}"
    );
    assert_close(
        bkg_rates_a[0],
        26.0 * (10.0 / 26.5),
        1e-6,
        0.0,
        "unmorphed Density bin 0 renormalized yield",
    );
    assert!(
        bkg_rates_a[3] > 0.0 && bkg_rates_a[3] < 1e-6,
        "clipped negative bin should sit at ~2.55e-8, got {}",
        bkg_rates_a[3]
    );

    let model_a = Model::build(&exp_a, Some(&mc_a), Some(extra_a)).unwrap();
    let fit_a = fit(&model_a, &[], None, &quiet).unwrap();
    assert!(fit_a.converged);
    assert_close(
        fit_a.point[model_a.index("r").unwrap()],
        2.9108,
        5e-4,
        0.0,
        "CARD-02 negA r vs Combine (+2.9108)",
    );
    // Background-only fit (r = 0) must ALSO be finite and converge cleanly (1e-9 floor).
    let fit_a_bonly = fit(&model_a, &[("r".into(), 0.0)], None, &quiet).unwrap();
    assert!(
        fit_a_bonly.converged && fit_a_bonly.nll.is_finite(),
        "b-only fit on negA must converge with finite NLL, got nll={}",
        fit_a_bonly.nll
    );

    // 2) Morphed Density (NO autoMCStats, WITH `shp shape - 1` — mirrors `t2/negB.txt`).
    //    Prefit yields at nominal must match unmorphed `negA` identically!
    let neg_b_path = write_card(
        dir.path(),
        "negB.txt",
        "\
imax 1
jmax 1
kmax *
shapes * * neg.root neg/$PROCESS neg/$PROCESS_$SYSTEMATIC
bin neg
observation -1
bin     neg neg
process sig bkg
process 0   1
rate    -1  -1
lumi lnN   1.02 1.02
shp  shape -    1
",
    );
    let (_, model_b) = hep_combine::load(neg_b_path.to_str().unwrap(), "125", &quiet).unwrap();
    let nom_a = model_a.bin_yields(&model_a.nominal(1.0), false);
    let nom_b = model_b.bin_yields(&model_b.nominal(1.0), false);
    for (k, (&ya, &yb)) in nom_a.iter().zip(&nom_b).enumerate() {
        assert_close(
            ya,
            yb,
            1e-12,
            1e-12,
            &format!("unmorphed vs morphed Density prefit bkg bin {k}"),
        );
    }

    // 3) WITH autoMCStats (`TemplateMode::Events`, matching Combine `CMSHistFunc`):
    //    MUST clip negative bin to floor WITHOUT renormalizing (sum = 26.5, NOT 26.0!).
    let neg_auto_path = write_card(
        dir.path(),
        "negA_auto.txt",
        "\
imax 1
jmax 1
kmax *
shapes * * neg.root neg/$PROCESS neg/$PROCESS_$SYSTEMATIC
bin neg
observation -1
bin     neg neg
process sig bkg
process 0   1
rate    -1  -1
lumi lnN 1.02 1.02
* autoMCStats 0
",
    );
    let card_auto = datacard::read(neg_auto_path.to_str().unwrap()).unwrap();
    let (exp_auto, mc_auto, extra_auto) =
        shapes::expand(&card_auto, "125", &quiet).unwrap().unwrap();
    assert!(
        extra_auto
            .templates
            .iter()
            .all(|t| t.mode == TemplateMode::Events),
        "autoMCStats channel must remain TemplateMode::Events"
    );
    let model_auto = Model::build(&exp_auto, Some(&mc_auto), Some(extra_auto)).unwrap();
    let bkg_yields_auto = model_auto.bin_yields(&model_auto.nominal(1.0), false);
    let bkg_sum_auto: f64 = bkg_yields_auto.iter().sum();
    assert_close(
        bkg_sum_auto,
        26.5,
        1e-7,
        0.0,
        "Events (autoMCStats) clips without renormalizing (sum = 26.5)",
    );
    assert_close(
        bkg_yields_auto[0],
        10.0,
        1e-12,
        0.0,
        "Events bin 0 unchanged",
    );
    assert_close(
        bkg_yields_auto[1],
        8.0,
        1e-12,
        0.0,
        "Events bin 1 unchanged",
    );
    assert_close(
        bkg_yields_auto[2],
        6.0,
        1e-12,
        0.0,
        "Events bin 2 unchanged",
    );
    assert_close(
        bkg_yields_auto[3],
        1e-9,
        1e-15,
        0.0,
        "Events bin 3 clipped to 1e-9",
    );
    assert_close(
        bkg_yields_auto[4],
        2.5,
        1e-12,
        0.0,
        "Events bin 4 unchanged",
    );

    // 4) Non-negative template with legitimate 0.0 bins must NOT perturb exact zeros.
    let zero_root = dir.path().join("zero_ok.root");
    write_root_hists(
        &zero_root,
        vec![
            make_th1d("data_obs", &[0.0, 1.0, 2.0, 3.0], &[10.0, 8.0, 5.0], None),
            make_th1d("sig", &[0.0, 1.0, 2.0, 3.0], &[0.0, 2.0, 0.0], None),
            make_th1d("bkg", &[0.0, 1.0, 2.0, 3.0], &[10.0, 6.0, 5.0], None),
        ],
    );
    let zero_card_path = write_card(
        dir.path(),
        "zero_ok.txt",
        "\
imax 1
jmax 1
kmax 0
shapes * * zero_ok.root $PROCESS
bin sr
observation -1
bin     sr  sr
process sig bkg
process 0   1
rate    -1  -1
",
    );
    let card_zero = datacard::read(zero_card_path.to_str().unwrap()).unwrap();
    let (exp_zero, _, _) = shapes::expand(&card_zero, "125", &quiet).unwrap().unwrap();
    assert_eq!(
        exp_zero.rates[0], 0.0,
        "legitimate zero bin stays exact 0.0"
    );
    assert_eq!(exp_zero.rates[1], 2.0);
    assert_eq!(
        exp_zero.rates[2], 0.0,
        "legitimate zero bin stays exact 0.0"
    );
}

#[test]
fn card02_unmorphed_density_negative_bin_with_gmn_has_nonnegative_alphas() {
    let dir = ScratchDir::new("card02_gmn");
    let edges = [0.0, 1.0, 2.0, 3.0];
    write_root_hists(
        &dir.path().join("gmn.root"),
        vec![
            make_th1d("data_obs", &edges, &[12.0, 8.0, 4.0], None),
            make_th1d("sig", &edges, &[1.0, 1.0, 1.0], None),
            // signed integral = 20.0, clipped sum = 20.5
            make_th1d("bkg", &edges, &[12.0, -0.5, 8.5], None),
        ],
    );
    let card_path = write_card(
        dir.path(),
        "gmn.txt",
        "\
imax 1
jmax 1
kmax 1
shapes * * gmn.root $PROCESS
bin sr
observation -1
bin     sr  sr
process sig bkg
process 0   1
rate    -1  -1
bg_stat gmN 10 - 2.0
",
    );
    let card = datacard::read(card_path.to_str().unwrap()).unwrap();
    let (exp, _, _) = shapes::expand(&card, "125", &quiet).unwrap().unwrap();
    let alphas = &exp.gammas[0].alphas;
    assert_eq!(alphas.len(), 3);
    assert!(
        alphas.iter().all(|&(_, a)| a > 0.0),
        "all expanded gmN alphas must be positive after clipping: {alphas:?}"
    );
    let alpha_sum: f64 = alphas.iter().map(|&(_, a)| a).sum();
    assert_close(alpha_sum, 2.0, 1e-12, 0.0, "gmN alpha sum preserved");
}

// ============================================================================
// CARD-04: Observation cross-check & 1-bin observation/rate cross-checks
// ============================================================================

#[test]
fn card04_observation_and_one_bin_rate_cross_checks() {
    let dir = ScratchDir::new("card04");

    // Multi-bin channel: data_obs integral = 100.0
    write_root_hists(
        &dir.path().join("multi.root"),
        vec![
            make_th1d("data_obs", &[0.0, 1.0, 2.0, 3.0], &[40.0, 35.0, 25.0], None),
            make_th1d("sig", &[0.0, 1.0, 2.0, 3.0], &[4.0, 4.0, 2.0], None),
            make_th1d("bkg", &[0.0, 1.0, 2.0, 3.0], &[36.0, 31.0, 23.0], None),
        ],
    );

    // (a) Multi-bin observation mismatch (text 90 vs shape 100) -> rejected!
    let obsmis_path = write_card(
        dir.path(),
        "multi_obsmis.txt",
        "\
imax 1
jmax 1
kmax 0
shapes * * multi.root $PROCESS
bin sr
observation 90
bin     sr  sr
process sig bkg
process 0   1
rate    10  90
",
    );
    let err = shapes::expand(
        &datacard::read(obsmis_path.to_str().unwrap()).unwrap(),
        "125",
        &quiet,
    )
    .expect_err("CARD-04: multi-bin observation mismatch must fail");
    assert!(
        err.contains("Mismatch in normalizations for observed data"),
        "unexpected error: {err}"
    );

    // (b) Exact Combine tolerance (ShapeTools.py:539-544):
    //     |100 / 99.6 - 1| = 0.00402 <= 0.005 -> OK
    //     |100 / 99.4 - 1| = 0.00604 >  0.005 -> ERR
    let obs_tol_ok = write_card(
        dir.path(),
        "multi_tol_ok.txt",
        "\
imax 1
jmax 1
kmax 0
shapes * * multi.root $PROCESS
bin sr
observation 99.6
bin     sr  sr
process sig bkg
process 0   1
rate    10  90
",
    );
    assert!(
        shapes::expand(
            &datacard::read(obs_tol_ok.to_str().unwrap()).unwrap(),
            "125",
            &quiet
        )
        .is_ok(),
        "0.4% observation discrepancy must be within Combine's 0.5% tolerance"
    );

    let obs_tol_bad = write_card(
        dir.path(),
        "multi_tol_bad.txt",
        "\
imax 1
jmax 1
kmax 0
shapes * * multi.root $PROCESS
bin sr
observation 99.4
bin     sr  sr
process sig bkg
process 0   1
rate    10  90
",
    );
    assert!(
        shapes::expand(
            &datacard::read(obs_tol_bad.to_str().unwrap()).unwrap(),
            "125",
            &quiet
        )
        .is_err(),
        "0.6% observation discrepancy must exceed Combine's 0.5% tolerance"
    );

    // (c) `obs == 0` tolerance: `norm <= 0.01` allowed, `norm > 0.01` rejected.
    write_root_hists(
        &dir.path().join("zero_obs_ok.root"),
        vec![
            make_th1d("data_obs", &[0.0, 1.0, 2.0], &[0.004, 0.004], None),
            make_th1d("sig", &[0.0, 1.0, 2.0], &[1.0, 1.0], None),
            make_th1d("bkg", &[0.0, 1.0, 2.0], &[2.0, 2.0], None),
        ],
    );
    write_root_hists(
        &dir.path().join("zero_obs_bad.root"),
        vec![
            make_th1d("data_obs", &[0.0, 1.0, 2.0], &[0.01, 0.01], None),
            make_th1d("sig", &[0.0, 1.0, 2.0], &[1.0, 1.0], None),
            make_th1d("bkg", &[0.0, 1.0, 2.0], &[2.0, 2.0], None),
        ],
    );
    let z_ok = write_card(
        dir.path(),
        "z_ok.txt",
        "\
imax 1
jmax 1
kmax 0
shapes * * zero_obs_ok.root $PROCESS
bin sr
observation 0
bin     sr  sr
process sig bkg
process 0   1
rate    2   4
",
    );
    assert!(shapes::expand(
        &datacard::read(z_ok.to_str().unwrap()).unwrap(),
        "125",
        &quiet
    )
    .is_ok());

    let z_bad = write_card(
        dir.path(),
        "z_bad.txt",
        "\
imax 1
jmax 1
kmax 0
shapes * * zero_obs_bad.root $PROCESS
bin sr
observation 0
bin     sr  sr
process sig bkg
process 0   1
rate    2   4
",
    );
    assert!(shapes::expand(
        &datacard::read(z_bad.to_str().unwrap()).unwrap(),
        "125",
        &quiet
    )
    .is_err());

    // (d) 1-bin shape channel (no shape systs, no autoMCStats, explicit rates & obs):
    //     Must NOT skip checks via early return!
    let one_root = dir.path().join("one.root");
    write_root_hists(
        &one_root,
        vec![
            make_th1d("data_obs", &[50.0, 150.0], &[10.0], None),
            make_th1d("sig", &[50.0, 150.0], &[2.0], Some(&[0.2])),
            make_th1d("bkg", &[50.0, 150.0], &[8.0], Some(&[0.5])),
        ],
    );

    // Mirrors `t2/one_obs.txt`: observation 14 vs data_obs 10
    let one_obs_path = write_card(
        dir.path(),
        "one_obs.txt",
        "\
imax 1
jmax 1
kmax 1
shapes * * one.root $PROCESS
bin one
observation 14
bin     one one
process sig bkg
process 0   1
rate    2   8
lumi lnN 1.02 1.02
",
    );
    let err_one_obs = shapes::expand(
        &datacard::read(one_obs_path.to_str().unwrap()).unwrap(),
        "125",
        &quiet,
    )
    .expect_err("CARD-04: 1-bin observation mismatch must fail");
    assert!(
        err_one_obs.contains("Mismatch in normalizations for observed data"),
        "unexpected error: {err_one_obs}"
    );

    // Mirrors `t2/one_rate.txt`: rate 9 vs bkg integral 8
    let one_rate_path = write_card(
        dir.path(),
        "one_rate.txt",
        "\
imax 1
jmax 1
kmax 1
shapes * * one.root $PROCESS
bin one
observation 10
bin     one one
process sig bkg
process 0   1
rate    2   9
lumi lnN 1.02 1.02
",
    );
    let err_one_rate = shapes::expand(
        &datacard::read(one_rate_path.to_str().unwrap()).unwrap(),
        "125",
        &quiet,
    )
    .expect_err("CARD-04: 1-bin rate mismatch must fail");
    assert!(
        err_one_rate.contains("bkg in one: rate 9"),
        "unexpected error: {err_one_rate}"
    );

    // Consistent 1-bin shape card succeeds, preserves bin edges, and records `shape_files`!
    let one_ok_path = write_card(
        dir.path(),
        "one_ok.txt",
        "\
imax 1
jmax 1
kmax 1
shapes * * one.root $PROCESS
bin one
observation 10
bin     one one
process sig bkg
process 0   1
rate    2   8
lumi lnN 1.02 1.02
",
    );
    let card_one_ok = datacard::read(one_ok_path.to_str().unwrap()).unwrap();
    let (exp_opt, files) = shapes::expand_with_files(&card_one_ok, "125", &quiet).unwrap();
    let (_, _, extra) =
        exp_opt.expect("1-bin shape card returns Expanded with edges & shape_files");
    assert_eq!(
        extra.edges_of("one"),
        Some(&BinEdges::OneD(vec![50.0, 150.0]))
    );
    let canon_one = std::fs::canonicalize(&one_root).unwrap();
    assert_eq!(extra.shape_files(), std::slice::from_ref(&canon_one));
    assert_eq!(files, vec![canon_one]);
}

// ============================================================================
// CARD-11: Duplicate `(process, channel)` shapes definitions must fail loudly
// ============================================================================

#[test]
fn card11_duplicate_shapes_rules_rejected_everywhere() {
    let dir = ScratchDir::new("card11");
    write_root_hists(
        &dir.path().join("a.root"),
        vec![
            make_th1d("data_obs", &[0.0, 1.0, 2.0], &[10.0, 10.0], None),
            make_th1d("sig", &[0.0, 1.0, 2.0], &[2.0, 2.0], None),
            make_th1d("bkg", &[0.0, 1.0, 2.0], &[8.0, 8.0], None),
        ],
    );

    // Duplicate wildcard `shapes * * ...`
    let dup_wild = write_card(
        dir.path(),
        "dup_wild.txt",
        "\
imax 1
jmax 1
kmax 0
shapes * * a.root $PROCESS
shapes * * other.root $PROCESS
bin ch1
observation -1
bin     ch1 ch1
process sig bkg
process 0   1
rate    -1  -1
",
    );
    // CARD-11: datacard::read now rejects duplicate shapes up front, AND shapes::* rejects
    // programmatically constructed duplicate `card.shapes` entries too.
    assert!(
        datacard::read(dup_wild.to_str().unwrap())
            .unwrap_err()
            .to_string()
            .to_ascii_lowercase()
            .contains("duplicate"),
        "CARD-11: datacard::read must reject duplicate wildcard shapes"
    );
    let mut card_dup_wild = datacard::read(
        write_card(
            dir.path(),
            "dup_wild_base.txt",
            "\
imax 1
jmax 1
kmax 0
shapes * * a.root $PROCESS
bin ch1
observation -1
bin     ch1 ch1
process sig bkg
process 0   1
rate    -1  -1
",
        )
        .to_str()
        .unwrap(),
    )
    .unwrap();
    let mut second = card_dup_wild.shapes[0].clone();
    second.file = "other.root".into();
    card_dup_wild.shapes.push(second);
    for (label, res) in [
        (
            "expand",
            shapes::expand(&card_dup_wild, "125", &quiet).err(),
        ),
        (
            "read_bin_edges",
            shapes::read_bin_edges(&card_dup_wild, "125").err(),
        ),
        (
            "read_cells",
            shapes::read_cells(&card_dup_wild, "125", &quiet).err(),
        ),
    ] {
        let msg = res.unwrap_or_else(|| panic!("CARD-11: {label} must reject duplicate shapes"));
        assert!(
            msg.contains("duplicate shapes definition"),
            "{label}: unexpected error: {msg}"
        );
    }

    // Duplicate exact `(sig, ch1)`
    let dup_exact = write_card(
        dir.path(),
        "dup_exact.txt",
        "\
imax 1
jmax 1
kmax 0
shapes *   *   a.root $PROCESS
shapes sig ch1 a.root sig
shapes sig ch1 a.root sig
bin ch1
observation -1
bin     ch1 ch1
process sig bkg
process 0   1
rate    -1  -1
",
    );
    assert!(
        datacard::read(dup_exact.to_str().unwrap())
            .unwrap_err()
            .to_string()
            .to_ascii_lowercase()
            .contains("duplicate"),
        "CARD-11: datacard::read must reject duplicate exact shapes"
    );
    let mut card_dup_exact = card_dup_wild.clone();
    card_dup_exact.shapes.truncate(1);
    let mut exact_rule = card_dup_exact.shapes[0].clone();
    exact_rule.process = "sig".into();
    exact_rule.channel = "ch1".into();
    exact_rule.histogram = "sig".into();
    card_dup_exact.shapes.push(exact_rule.clone());
    card_dup_exact.shapes.push(exact_rule);
    let err_exact = shapes::expand(&card_dup_exact, "125", &quiet)
        .expect_err("CARD-11: duplicate exact (sig, ch1) must fail");
    assert!(err_exact.contains("duplicate shapes definition"));
    assert!(err_exact.contains("sig") && err_exact.contains("ch1"));

    // Distinct precedence tiers (`(*, ch1)`, `(sig, *)`, `(*, *)`) are NOT duplicates!
    let valid_prec = write_card(
        dir.path(),
        "valid_prec.txt",
        "\
imax 1
jmax 1
kmax 0
shapes *   ch1 a.root $PROCESS
shapes sig *   a.root $PROCESS
shapes *   *   a.root $PROCESS
bin ch1
observation -1
bin     ch1 ch1
process sig bkg
process 0   1
rate    -1  -1
",
    );
    let card_valid_prec = datacard::read(valid_prec.to_str().unwrap()).unwrap();
    assert!(shapes::expand(&card_valid_prec, "125", &quiet).is_ok());
}

// ============================================================================
// CARD-12: Only `-1` is the "take integral from histogram" sentinel
// ============================================================================

#[test]
fn card12_only_minus_one_is_histogram_sentinel_preserving_counting_interference() {
    let dir = ScratchDir::new("card12");
    write_root_hists(
        &dir.path().join("ok.root"),
        vec![
            make_th1d("data_obs", &[0.0, 1.0, 2.0], &[15.0, 20.0], None),
            make_th1d("sig", &[0.0, 1.0, 2.0], &[2.0, 2.5], None),
            make_th1d("bkg", &[0.0, 1.0, 2.0], &[13.0, 17.0], None),
        ],
    );

    // Mirrors `t2/rateNeg.txt`: `rate -7 -3` must fail rate mismatch, NOT act like `-1 -1`!
    let rate_neg_path = write_card(
        dir.path(),
        "rateNeg.txt",
        "\
imax 1
jmax 1
kmax 0
shapes * * ok.root $PROCESS
bin ok
observation -1
bin     ok  ok
process sig bkg
process 0   1
rate    -7  -3
",
    );
    let err_rate_neg = shapes::expand(
        &datacard::read(rate_neg_path.to_str().unwrap()).unwrap(),
        "125",
        &quiet,
    )
    .expect_err("CARD-12: rate -7 -3 must NOT be treated as -1 -1");
    assert!(
        err_rate_neg.contains("rate -7") && err_rate_neg.contains("4.5"),
        "unexpected error: {err_rate_neg}"
    );

    // `observation -5` (not `-1`) must also be rejected against `data_obs`!
    let obs_neg_path = write_card(
        dir.path(),
        "obsNeg.txt",
        "\
imax 1
jmax 1
kmax 0
shapes * * ok.root $PROCESS
bin ok
observation -5
bin     ok  ok
process sig bkg
process 0   1
rate    -1  -1
",
    );
    // `observation -5` is rejected at datacard::read AND by shapes::expand if mutated directly.
    assert!(
        datacard::read(obs_neg_path.to_str().unwrap()).is_err(),
        "CARD-12: datacard::read must reject observation -5"
    );
    let mut card_obs_neg = datacard::read(
        write_card(
            dir.path(),
            "obsNeg_base.txt",
            "\
imax 1
jmax 1
kmax 0
shapes * * ok.root $PROCESS
bin ok
observation -1
bin     ok  ok
process sig bkg
process 0   1
rate    -1  -1
",
        )
        .to_str()
        .unwrap(),
    )
    .unwrap();
    card_obs_neg.observation[0] = -5.0;
    assert!(
        shapes::expand(&card_obs_neg, "125", &quiet).is_err(),
        "CARD-12: observation -5 must NOT be treated as -1"
    );

    // `rate -1 -1` and `observation -1` continue to pull exact histogram integrals!
    let rate_ok_path = write_card(
        dir.path(),
        "rateOK.txt",
        "\
imax 1
jmax 1
kmax 0
shapes * * ok.root $PROCESS
bin ok
observation -1
bin     ok  ok
process sig bkg
process 0   1
rate    -1  -1
",
    );
    let (exp_ok, _, _) = shapes::expand(
        &datacard::read(rate_ok_path.to_str().unwrap()).unwrap(),
        "125",
        &quiet,
    )
    .unwrap()
    .unwrap();
    assert_close(
        exp_ok.rates[0] + exp_ok.rates[1],
        4.5,
        1e-12,
        0.0,
        "sig rate -1",
    );
    assert_close(
        exp_ok.rates[2] + exp_ok.rates[3],
        30.0,
        1e-12,
        0.0,
        "bkg rate -1",
    );

    // Mixed card with a real shape channel + a `FAKE` interference channel having negative rate
    // `-50.0` (analogous to `wave2_physics_unfold.rs` HH interference) remains allowed!
    let mixed_interference = write_card(
        dir.path(),
        "mixed_interf.txt",
        "\
imax 2
jmax 3
kmax 0
shapes * ch_shape ok.root $PROCESS
shapes * ch_fake  FAKE
bin ch_shape ch_fake
observation -1 120
bin     ch_shape ch_shape ch_fake   ch_fake   ch_fake
process sig      bkg      ggHH_box  ggHH_int  bkg
process 0        1        -1        0         1
rate    -1       -1       70        -50       100
",
    );
    let (exp_mix, _, _) = shapes::expand(
        &datacard::read(mixed_interference.to_str().unwrap()).unwrap(),
        "125",
        &quiet,
    )
    .expect("FAKE channel negative interference rate must remain allowed")
    .unwrap();
    // Cells: ch_shape__b1/b2 sig (0,1), ch_shape__b1/b2 bkg (2,3), ch_fake ggHH_box (4), ggHH_int (5), bkg (6)
    assert_close(exp_mix.rates[4], 70.0, 1e-12, 0.0, "FAKE box rate");
    assert_close(
        exp_mix.rates[5],
        -50.0,
        1e-12,
        0.0,
        "FAKE negative interference rate",
    );
    assert_close(exp_mix.rates[6], 100.0, 1e-12, 0.0, "FAKE bkg rate");
}

// ============================================================================
// CLI-15: `Expanded::shape_files` & `expand_with_files` tracking
// ============================================================================

#[test]
fn cli15_tracks_all_unique_sorted_canonical_shape_files_across_channels_and_systs() {
    let dir = ScratchDir::new("cli15");
    std::fs::create_dir_all(dir.path().join("sub")).unwrap();

    let file_a = dir.path().join("shapes_a.root");
    let file_b = dir.path().join("shapes_b.root");
    let file_up = dir.path().join("shapes_syst_jesUp.root");
    let file_dn = dir.path().join("shapes_syst_jesDown.root");

    let e = [0.0, 10.0, 20.0];
    write_root_subdirs(
        &file_a,
        vec![
            (
                "chA",
                vec![
                    make_th1d("data_obs", &e, &[12.0, 8.0], None),
                    make_th1d("sig", &e, &[2.0, 2.0], None),
                    make_th1d("bkg", &e, &[10.0, 6.0], None),
                ],
            ),
            (
                "chB",
                vec![
                    make_th1d("data_obs", &e, &[15.0, 10.0], None),
                    make_th1d("sig", &e, &[3.0, 2.0], None),
                ],
            ),
        ],
    );
    write_root_hists(&file_b, vec![make_th1d("bkg", &e, &[12.0, 8.0], None)]);
    write_root_hists(
        &file_up,
        vec![make_th1d("bkg_jesUp", &e, &[11.0, 6.2], None)],
    );
    write_root_hists(
        &file_dn,
        vec![make_th1d("bkg_jesDown", &e, &[9.0, 5.8], None)],
    );

    // Note:
    // - `chA` uses `./shapes_a.root`
    // - `chB` uses `sub/../shapes_a.root` (same canonical file -> MUST deduplicate!)
    // - `bkg` in `chB` uses `shapes_b.root`
    // - `bkg` in `chA` uses `shapes_syst_$SYSTEMATIC.root` for its Up/Down templates?
    //   Wait: nominal comes from `shapes_a.root` while a single ShapesLine shares `file` for nominal
    //   and syst unless `$SYSTEMATIC` is absent on nominal. So test separate systematic file via
    //   a process whose `shapes` line has a distinct file, plus `chC FAKE`.
    let file_c = dir.path().join("shapes_c.root");
    write_root_hists(
        &file_c,
        vec![
            make_th1d("bkg", &e, &[10.0, 6.0], None),
            make_th1d("bkg_jesUp", &e, &[11.0, 6.2], None),
            make_th1d("bkg_jesDown", &e, &[9.0, 5.8], None),
        ],
    );

    // Also test `$SYSTEMATIC` in a shapes filename (`shapes_syst_$SYSTEMATIC.root` with nominal
    // having literal `$SYSTEMATIC` isn't standard, whereas `shapes_c.root` + `shapes_b.root` +
    // deduplicated `./shapes_a.root` vs `sub/../shapes_a.root` + `FAKE` covers multi-file + dedup).
    let card_path = write_card(
        dir.path(),
        "multi_files.txt",
        "\
imax 3
jmax 1
kmax *
shapes *   chA ./shapes_a.root chA/$PROCESS
shapes bkg chA shapes_c.root $PROCESS $PROCESS_$SYSTEMATIC
shapes *   chB sub/../shapes_a.root chB/$PROCESS
shapes bkg chB shapes_b.root $PROCESS
shapes *   chC FAKE
bin chA chB chC
observation -1 -1 20
bin     chA chA chB chB chC chC
process sig bkg sig bkg sig bkg
process 0   1   0   1   0   1
rate    -1  -1  -1  -1  5   15
jes shape - 1 - - - -
",
    );
    let card = datacard::read(card_path.to_str().unwrap()).unwrap();
    let (expanded_opt, files_helper) = shapes::expand_with_files(&card, "125", &quiet).unwrap();
    let (_, _, extra) = expanded_opt.unwrap();

    let mut expected = vec![
        std::fs::canonicalize(&file_a).unwrap(),
        std::fs::canonicalize(&file_b).unwrap(),
        std::fs::canonicalize(&file_c).unwrap(),
    ];
    expected.sort();

    assert_eq!(extra.shape_files, expected);
    assert_eq!(extra.shape_files(), expected.as_slice());
    assert_eq!(files_helper, expected);
    // Unused files are not listed:
    assert!(!extra
        .shape_files
        .contains(&std::fs::canonicalize(&file_up).unwrap()));
    assert!(!extra
        .shape_files
        .contains(&std::fs::canonicalize(&file_dn).unwrap()));
}

// ============================================================================
// CARD-18: Indexed shape systs with rename, flip, and `shape?` asym fallback
// ============================================================================

#[test]
fn card18_indexed_shape_systs_with_rename_flip_and_opt_asym_scale_cleanly() {
    let dir = ScratchDir::new("card18");
    let n_ch = 20usize;
    let n_proc = 5usize; // sig + bkg1..bkg4
    let n_syst = 12usize;
    let edges = [0.0, 1.0, 2.0, 3.0, 4.0];

    let mut subdirs = Vec::with_capacity(n_ch);
    for c in 0..n_ch {
        let mut hists = Vec::new();
        hists.push(make_th1d(
            "data_obs",
            &edges,
            &[22.0, 18.0, 14.0, 10.0],
            None,
        ));
        for p in 0..n_proc {
            let pname = if p == 0 {
                "sig".to_string()
            } else {
                format!("bkg{p}")
            };
            let base = if p == 0 {
                [1.0, 1.5, 1.5, 1.0]
            } else {
                [5.0, 4.0, 3.0, 2.0]
            };
            hists.push(make_th1d(&pname, &edges, &base, None));
            for s in 0..n_syst {
                // Leave syst 11 absent on purpose so `shape?` exercises the asymmetric lnN fallback!
                if s == n_syst - 1 {
                    continue;
                }
                // Syst 0 uses renamed histogram key `orig_s0` on ch0/bkg1!
                let key_base = if s == 0 && c == 0 && p == 1 {
                    "orig_s0".to_string()
                } else {
                    format!("s{s}")
                };
                let up = [
                    base[0] * 1.06,
                    base[1] * 1.02,
                    base[2] * 0.98,
                    base[3] * 0.94,
                ];
                let dn = [
                    base[0] * 0.94,
                    base[1] * 0.98,
                    base[2] * 1.02,
                    base[3] * 1.06,
                ];
                hists.push(make_th1d(
                    &format!("{pname}_{key_base}Up"),
                    &edges,
                    &up,
                    None,
                ));
                hists.push(make_th1d(
                    &format!("{pname}_{key_base}Down"),
                    &edges,
                    &dn,
                    None,
                ));
            }
        }
        subdirs.push((format!("ch{c}"), hists));
    }
    let root_path = dir.path().join("large.root");
    {
        let mut root = Directory::new();
        for (name, hists) in subdirs {
            let mut sub = Directory::new();
            for h in hists {
                sub.add_histogram(h).unwrap();
            }
            root.add_directory(&name, sub).unwrap();
        }
        root.write_file(&root_path, &WriteOptions::default())
            .unwrap();
    }

    let mut text = String::new();
    text.push_str(&format!("imax {n_ch}\njmax {}\nkmax *\n", n_proc - 1));
    text.push_str("shapes * * large.root $CHANNEL/$PROCESS $CHANNEL/$PROCESS_$SYSTEMATIC\n");
    text.push_str("bin");
    for c in 0..n_ch {
        text.push_str(&format!(" ch{c}"));
    }
    text.push_str("\nobservation");
    for _ in 0..n_ch {
        text.push_str(" -1");
    }
    text.push_str("\nbin");
    for c in 0..n_ch {
        for _ in 0..n_proc {
            text.push_str(&format!(" ch{c}"));
        }
    }
    text.push_str("\nprocess");
    for _ in 0..n_ch {
        text.push_str(" sig bkg1 bkg2 bkg3 bkg4");
    }
    text.push_str("\nprocess");
    for _ in 0..n_ch {
        text.push_str(" 0 1 2 3 4");
    }
    text.push_str("\nrate");
    for _ in 0..(n_ch * n_proc) {
        text.push_str(" -1");
    }
    text.push('\n');
    for s in 0..n_syst {
        let kind = if s == n_syst - 1 { "shape?" } else { "shape" };
        text.push_str(&format!("s{s} {kind}"));
        for _ in 0..(n_ch * n_proc) {
            if s == n_syst - 1 {
                text.push_str(" 0.92/1.09");
            } else {
                text.push_str(" 1.0");
            }
        }
        text.push('\n');
    }

    let card_path = write_card(dir.path(), "large.txt", &text);
    let mut card = datacard::read(card_path.to_str().unwrap()).unwrap();
    // Wire up rename + flip metadata to verify borrowed lookup maps match exact semantics:
    card.shape_rename_map
        .insert(("s0".into(), "ch0".into(), "bkg1".into()), "orig_s0".into());
    card.flipped_shapes
        .insert(("s1".into(), "ch0".into(), "bkg1".into()));

    let (exp, mc, extra) = shapes::expand(&card, "125", &quiet).unwrap().unwrap();
    assert_eq!(exp.bins.len(), n_ch * 4);
    assert_eq!(exp.cells.len(), n_ch * n_proc * 4);
    assert_eq!(extra.templates.len(), n_ch * n_proc);
    assert_eq!(extra.shape_files.len(), 1);

    // Check ch0/bkg1 (template index 1):
    // - s0 used `orig_s0` and has positive diff[0] (up > down in bin 0)
    // - s1 was flipped so diff[0] is negated compared to s0!
    let t_ch0_bkg1 = &extra.templates[1];
    let m_s0 = t_ch0_bkg1.morphs.iter().find(|m| m.name == "s0").unwrap();
    let m_s1 = t_ch0_bkg1.morphs.iter().find(|m| m.name == "s1").unwrap();
    assert!(
        m_s0.diff[0] > 0.0,
        "renamed s0 should have positive diff[0]"
    );
    assert_close(
        m_s1.diff[0],
        -m_s0.diff[0],
        1e-12,
        0.0,
        "flipped s1 must negate diff[0]",
    );

    // Check `shape?` asymmetric fallback on the last systematic (`s11`):
    let lnn_opt = exp
        .lognormals
        .iter()
        .find(|l| l.name == format!("s{}", n_syst - 1))
        .expect("shape? fallback lnN must be created");
    assert_eq!(lnn_opt.effects.len(), n_ch * n_proc * 4);
    assert_close(
        lnn_opt.effects[0].kappa_down,
        0.92,
        1e-12,
        0.0,
        "shape? asym down",
    );
    assert_close(
        lnn_opt.effects[0].kappa_up,
        1.09,
        1e-12,
        0.0,
        "shape? asym up",
    );

    // And the expanded model builds cleanly:
    let model = Model::build(&exp, Some(&mc), Some(extra)).unwrap();
    assert_eq!(model.bins.len(), n_ch * 4);
}
