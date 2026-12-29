//! Wave 6A (`v2.0.0-rc2`) Regression Tests for Toys, Combine CLI, and Exotic Constraints:
//! - `REV-03`: `hybrid_new_significance_importance` deadlock fix (2,000-call watchdog on default pool)
//! - `REV-02`: Importance-sampling weights preserved on `HypoTestPoint` across `recompute_at_q`,
//!   `to_json`/`from_json`, `merge_grids`, `expected_metric`, and `hybrid_new_limit`
//! - `REV-04`: `FitDiagnostics` 68% interval lower & upper non-finite boundary guard (`--rMin -5`)
//! - `REV-05` & `REV-44`: `gmM`/`trG`/`dFD` global observables (Asimov closure, post-fit
//!   `Significance`, `AsymptoticLimits`, frequentist toy variance, validator support)
//! - `REV-06` & `REV-37`: `GoodnessOfFit -t N --toysFile` replay + `--toysFile` without `-t`
//! - `REV-48`: Q7 scale-invariant flat-valley stationarity up to `1.95e8` events

use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::mpsc;
use std::time::{Duration, Instant};

use hep_combine::datacard::parse;
use hep_combine::fit::fit;
use hep_combine::gof_extra::{evaluate_gof_statistic, GofAlgorithm};
use hep_combine::model::Model;
use hep_combine::stats::{self, LimitsOptions};
use hep_combine::toys::{
    eval_hypo_test, eval_hypo_test_importance, generate_toys, hybrid_new_limit,
    hybrid_new_significance_importance, limit_from_grid, load_toys_for_model, merge_grids,
    HybridNewGrid, HybridNewOptions, HybridRule, ImportanceSamplingConfig, TestStatKind, ToyMode,
};
use hep_combine::validate;
use hep_root::columns::Kind;
use hep_root::write::{Axis, Directory, Histogram, HistogramClass, Options as RootWriteOptions};
use hep_root::{LocalFile, RootFile};

static TMP_COUNTER: AtomicUsize = AtomicUsize::new(0);

fn scratch_dir(tag: &str) -> PathBuf {
    let n = TMP_COUNTER.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!(
        "hep_combine_wave6_rc2_{tag}_{}_{n}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("create scratch dir");
    dir
}

fn bin_path() -> &'static str {
    env!("CARGO_BIN_EXE_hep-combine")
}

fn run_cli(cwd: &Path, args: &[&str]) -> (bool, String, String) {
    let out = Command::new(bin_path())
        .current_dir(cwd)
        .args(args)
        .output()
        .expect("spawn hep-combine");
    (
        out.status.success(),
        String::from_utf8_lossy(&out.stdout).into_owned(),
        String::from_utf8_lossy(&out.stderr).into_owned(),
    )
}

fn read_root_f64(path: &Path, tree_name: &str, branch_name: &str) -> Vec<f64> {
    let file = RootFile::open(LocalFile::open(path).expect("open root")).expect("parse root");
    let tree = file.tree(tree_name).expect("find tree");
    let br = tree.branch(branch_name).expect("find branch");
    let v = file.read_range(br, 0, tree.entries).expect("read branch");
    match v.kind {
        Kind::F64 => v
            .bytes
            .chunks_exact(8)
            .map(|c| f64::from_le_bytes(c.try_into().expect("f64 chunk")))
            .collect(),
        Kind::F32 => v
            .bytes
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes(c.try_into().expect("f32 chunk")) as f64)
            .collect(),
        Kind::I32 => v
            .bytes
            .chunks_exact(4)
            .map(|c| i32::from_le_bytes(c.try_into().expect("i32 chunk")) as f64)
            .collect(),
        other => panic!("unexpected column kind {other:?} for {tree_name}.{branch_name}"),
    }
}

fn ln_fact(n: usize) -> f64 {
    (1..=n).map(|k| (k as f64).ln()).sum()
}

fn pois_cdf(lam: f64, n: usize) -> f64 {
    (0..=n)
        .map(|k| (-lam + (k as f64) * lam.ln() - ln_fact(k)).exp())
        .sum()
}

fn exact_r95_deficit(n: usize) -> f64 {
    let clb = pois_cdf(20.0, n);
    let (mut lo, mut hi) = (0.0_f64, 30.0_f64);
    for _ in 0..80 {
        let mid = 0.5 * (lo + hi);
        if pois_cdf(20.0 + 5.0 * mid, n) / clb > 0.05 {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    0.5 * (lo + hi)
}

// ============================================================================
// REV-03 [BLOCKER]: `hybrid_new_significance_importance` deadlock watchdog
// ============================================================================

#[test]
fn rev03_is_significance_2000_calls_watchdog_never_deadlocks() {
    let card = "\
imax 2
jmax 1
kmax 2
bin          sr     cr
observation  215    400
bin          sr     sr     cr     cr
process      sig    bkg    sig    bkg
process      0      1      0      1
rate         20.0   100.0  0.0    400.0
bnorm lnN    -      1.25   -      -
xtrap lnN    -      1.10   -      1.02
";
    let model = Model::new(&parse("rev03_deadlock.txt", card).unwrap(), None).unwrap();

    let n_calls: u64 = 2000;
    let timeout = Duration::from_secs(60);
    let (tx, rx) = mpsc::channel::<(u64, f64)>();
    std::thread::spawn(move || {
        for seed in 0..n_calls {
            let t0 = Instant::now();
            let res = hybrid_new_significance_importance(
                &model,
                &ImportanceSamplingConfig::default()
                    .with_n_toys(1000)
                    .with_toy_mode(ToyMode::Frequentist)
                    .with_seed(seed),
                &hep_combine::quiet,
            )
            .expect("IS significance must succeed");
            assert!(res.p_value.is_finite());
            let _ = tx.send((seed, t0.elapsed().as_secs_f64()));
        }
    });

    let mut done = 0u64;
    let mut slowest = 0.0_f64;
    while done < n_calls {
        match rx.recv_timeout(timeout) {
            Ok((_, dt)) => {
                done += 1;
                slowest = slowest.max(dt);
            }
            Err(_) => {
                panic!(
                    "REV-03 DEADLOCK: call #{done} did not return within {}s (slowest={slowest:.2}s)",
                    timeout.as_secs()
                );
            }
        }
    }
    assert_eq!(done, n_calls);
}

// ============================================================================
// REV-02 [BLOCKER]: IS weights preserved through HypoTestPoint / grid machinery
// ============================================================================

#[test]
fn rev02_is_weights_preserved_across_recompute_json_merge_expected_and_limit() {
    let card_deficit = "\
imax 1
jmax 1
kmax 0
bin          sr
observation  6
bin          sr    sr
process      sig   bkg
process      0     1
rate         5.0   20.0
";
    let m = Model::new(&parse("rev02_deficit.txt", card_deficit).unwrap(), None).unwrap();
    let clb_exact = pois_cdf(20.0, 6);
    let clsb_exact = pois_cdf(25.0, 6);
    let cls_exact = clsb_exact / clb_exact;

    let opts = |seed: u64| {
        HybridNewOptions::default()
            .with_test_stat(TestStatKind::Lhc)
            .with_toy_mode(ToyMode::NoSystematics)
            .with_rule(HybridRule::Cls)
            .with_toys_per_point(1000)
            .with_full_b_toys(true)
            .with_seed(seed)
            .with_cls_acc(0.0)
            .with_importance_sampling(true)
    };

    let is_pt = eval_hypo_test_importance(&m, 1.0, &opts(71002)).unwrap();
    let pt = eval_hypo_test(&m, 1.0, &opts(71002)).unwrap();
    assert!(pt.is_weighted(), "IS HypoTestPoint must carry weights");
    assert_eq!(pt.w_sb.as_ref().map(Vec::len), Some(pt.q_sb.len()));
    assert_eq!(pt.w_b.as_ref().map(Vec::len), Some(pt.q_b.len()));
    assert!(
        (pt.cls - is_pt.cls).abs() < 1e-12,
        "to_hypo_test_point must preserve exact CLs"
    );
    assert!(
        (pt.cls - cls_exact).abs() <= 3.0 * pt.cls_err.max(1e-3),
        "live IS CLs={} should agree with exact {cls_exact:.5} within 3*err ({:.5})",
        pt.cls,
        pt.cls_err
    );

    // (a) recompute_at_q(q_obs) preserves exact weighted CLs / CLb / CLs+b (never unweighted 1.083!)
    let tail = TestStatKind::Lhc.tail_direction();
    let (clsb_r, _, clb_r, _, cls_r, cls_err_r) = pt.recompute_at_q(pt.q_obs, tail);
    assert!(
        (clsb_r - pt.clsb).abs() < 1e-12,
        "recompute_at_q CLs+b drifted: {clsb_r} vs {}",
        pt.clsb
    );
    assert!(
        (clb_r - pt.clb).abs() < 1e-12,
        "recompute_at_q CLb drifted: {clb_r} vs {}",
        pt.clb
    );
    assert!(
        (cls_r - pt.cls).abs() < 1e-12,
        "recompute_at_q CLs drifted: {cls_r} vs {} (unweighted bug would give ~1.08)",
        pt.cls
    );
    assert!(cls_err_r.is_finite() && cls_err_r > 0.0);
    assert!(
        (pt.weighted_k_b(tail) / (pt.q_b.len() as f64) - pt.clb).abs() < 1e-12,
        "weighted_k_b / n_b must equal CLb"
    );

    // (b) JSON round trip preserves weights and exact CLs
    let mut g1 = HybridNewGrid::new(TestStatKind::Lhc, ToyMode::NoSystematics);
    g1.insert(pt.clone());
    let reloaded = HybridNewGrid::from_json(&g1.to_json()).unwrap();
    let rp = &reloaded.points[0];
    assert!(rp.is_weighted(), "JSON round-trip must preserve IS weights");
    assert!(
        (rp.cls - pt.cls).abs() <= 1e-12,
        "JSON round-trip CLs changed: {} vs {}",
        rp.cls,
        pt.cls
    );
    assert!(
        (rp.clb - pt.clb).abs() <= 1e-12,
        "JSON round-trip CLb changed: {} vs {}",
        rp.clb,
        pt.clb
    );

    // (c) merge_grids of two independent IS jobs pools weighted sums accurately (never ~1.05!)
    let pt2 = eval_hypo_test(&m, 1.0, &opts(81002)).unwrap();
    let mut g2 = HybridNewGrid::new(TestStatKind::Lhc, ToyMode::NoSystematics);
    g2.insert(pt2.clone());
    let merged = merge_grids(&[g1.clone(), g2.clone()]);
    let mp = &merged.points[0];
    assert_eq!(mp.q_sb.len(), pt.q_sb.len() + pt2.q_sb.len());
    assert_eq!(mp.w_sb.as_ref().map(Vec::len), Some(mp.q_sb.len()));
    assert!(
        (mp.cls - cls_exact).abs() <= 3.0 * mp.cls_err.max(1e-3),
        "merged IS CLs={} (inputs {:.5}, {:.5}) must agree with exact {cls_exact:.5}",
        mp.cls,
        pt.cls,
        pt2.cls
    );
    // Exact pooled CLsb = 0.5*(clsb1 + clsb2) and CLb = 0.5*(clb1 + clb2) for equal N.
    let expected_merged_cls = (0.5 * (pt.clsb + pt2.clsb)) / (0.5 * (pt.clb + pt2.clb));
    assert!(
        (mp.cls - expected_merged_cls).abs() < 1e-12,
        "merged CLs={} must equal pooled weighted ratio {expected_merged_cls}",
        mp.cls
    );

    // Also verify merging a weighted IS point with an unweighted point preserves exact pooled weighting
    let plain_pt = eval_hypo_test(
        &m,
        1.0,
        &HybridNewOptions::default()
            .with_test_stat(TestStatKind::Lhc)
            .with_toy_mode(ToyMode::NoSystematics)
            .with_rule(HybridRule::Cls)
            .with_toys_per_point(200)
            .with_full_b_toys(true)
            .with_seed(91002)
            .with_cls_acc(0.0),
    )
    .unwrap();
    assert!(!plain_pt.is_weighted());
    let mut g_mixed = g1.clone();
    g_mixed.insert(plain_pt.clone());
    let mix_pt = &g_mixed.points[0];
    assert!(mix_pt.is_weighted());
    assert_eq!(mix_pt.q_sb.len(), pt.q_sb.len() + plain_pt.q_sb.len());
    assert_eq!(mix_pt.w_sb.as_ref().map(Vec::len), Some(mix_pt.q_sb.len()));
    assert_eq!(mix_pt.w_b.as_ref().map(Vec::len), Some(mix_pt.q_b.len()));
    assert!(mix_pt.cls.is_finite() && (mix_pt.cls - cls_exact).abs() < 0.05);

    // (d) full hybrid_new_limit live vs JSON-reloaded (--from-grid path) & expected median
    let lim_opts = HybridNewOptions::default()
        .with_test_stat(TestStatKind::Lhc)
        .with_toy_mode(ToyMode::NoSystematics)
        .with_rule(HybridRule::Cls)
        .with_cl(0.95)
        .with_toys_per_point(600)
        .with_full_b_toys(true)
        .with_seed(71003)
        .with_r_rel_acc(0.03)
        .with_cls_acc(0.0)
        .with_r_min(0.0)
        .with_r_max(6.0)
        .with_expected_quantiles(vec![0.5])
        .with_importance_sampling(true);
    let live_is = hybrid_new_limit(&m, &lim_opts, &hep_combine::quiet).unwrap();
    let r95_obs_exact = exact_r95_deficit(6);
    let r95_med_exact = exact_r95_deficit(20);
    let re = HybridNewGrid::from_json(&live_is.grid.to_json()).unwrap();
    let (re_obs, _re_err) = limit_from_grid(&re, 0.95, HybridRule::Cls, None).unwrap();
    assert!(
        (re_obs - live_is.observed).abs() <= 2.0 * live_is.observed_err.max(0.05),
        "reloaded IS limit ({re_obs:.4}) must match live ({:.4} +/- {:.4}) and exact ({r95_obs_exact:.4})",
        live_is.observed,
        live_is.observed_err
    );
    assert!(
        (re_obs - r95_obs_exact).abs() < 0.25,
        "reloaded IS limit {re_obs:.4} should be close to exact {r95_obs_exact:.4} (not 2.24!)"
    );
    for p in &live_is.grid.points {
        let q = re
            .points
            .iter()
            .find(|x| (x.r - p.r).abs() < 1e-12)
            .expect("matching r after reload");
        if p.cls.is_finite() {
            assert!(
                (p.cls - q.cls).abs() < 1e-12,
                "per-point reloaded CLs at r={}: live={} vs reloaded={}",
                p.r,
                p.cls,
                q.cls
            );
        }
    }
    let (re_med, _) = limit_from_grid(&re, 0.95, HybridRule::Cls, Some(0.5)).unwrap();
    assert!(
        (re_med - r95_med_exact).abs() < 0.4,
        "reloaded expected median r95={re_med:.4} should agree with exact {r95_med_exact:.4}"
    );
}

// ============================================================================
// REV-04 [HIGH]: FitDiagnostics lower & upper 68% error at non-finite bounds
// ============================================================================

fn write_4bin_shape_card(dir: &Path, with_auto_mc: bool, neg_signal_bin: bool) -> PathBuf {
    let root_path = dir.join("shape.root");
    let mut top = Directory::new();
    let data_obs = [18.0, 25.0, 21.0, 16.0];
    let bkg = [16.0, 22.0, 18.0, 13.0];
    let bkg_up = [16.5, 22.4, 18.3, 12.8];
    let bkg_dn = [15.5, 21.6, 17.7, 13.2];
    let sig = if neg_signal_bin {
        // Negative signal yield in bin 3 creates an infeasible upper wall at large positive r!
        [3.0, 4.0, 3.0, -2.5]
    } else {
        // Large positive signal in bin 3 creates an infeasible lower wall at r <= -13/4 = -3.25!
        [1.5, 2.5, 2.0, 4.0]
    };
    let bkg_err = [1.6, 2.1, 1.9, 1.5];
    let sig_err = [0.3, 0.4, 0.35, 0.45];

    let add_th1 = |d: &mut Directory, name: &str, bins: &[f64], errs: Option<&[f64]>| {
        let axis = Axis::Fixed {
            bins: bins.len(),
            min: 0.0,
            max: bins.len() as f64,
        };
        let mut h = Histogram::new(HistogramClass::TH1D, name, name, axis).with_values(bins);
        if let Some(es) = errs {
            let sumw2: Vec<f64> = es.iter().map(|e| e * e).collect();
            h = h.with_variances(&sumw2);
        }
        d.add_histogram(h).expect("add th1d");
    };
    add_th1(&mut top, "data_obs", &data_obs, None);
    add_th1(&mut top, "sig", &sig, Some(&sig_err));
    add_th1(&mut top, "bkg", &bkg, Some(&bkg_err));
    add_th1(&mut top, "bkg_scaleUp", &bkg_up, Some(&bkg_err));
    add_th1(&mut top, "bkg_scaleDown", &bkg_dn, Some(&bkg_err));
    top.write_file(&root_path, &RootWriteOptions::default())
        .expect("write shape.root");

    let card_path = dir.join("shape.txt");
    let mc_line = if with_auto_mc {
        "ch1 autoMCStats 10 0 1\n"
    } else {
        ""
    };
    let card = format!(
        "\
imax 1
jmax 1
kmax *
------------
shapes * * shape.root $PROCESS $PROCESS_$SYSTEMATIC
------------
bin ch1
observation -1
------------
bin             ch1    ch1
process         sig    bkg
process         0      1
rate            -1     -1
------------
lumi    lnN    1.03   1.03
scale   shape  -      1
{mc_line}"
    );
    std::fs::write(&card_path, card).expect("write shape.txt");
    card_path
}

#[test]
fn rev04_fit_diagnostics_non_finite_rmin_and_rmax_bounds() {
    let dir = scratch_dir("rev04");
    let card = write_4bin_shape_card(&dir, false, false);
    let card_s = card.to_str().unwrap();

    // (a) Lower bound infeasible at rMin = -5 (q(-5) = NaN) must match safe rMin = -2!
    let (ok_safe, _, err_safe) = run_cli(
        &dir,
        &[
            "combine",
            "-M",
            "FitDiagnostics",
            card_s,
            "--rMin",
            "-2",
            "-n",
            ".safe",
        ],
    );
    assert!(ok_safe, "rMin -2 failed:\n{err_safe}");
    let (ok_deep, _, err_deep) = run_cli(
        &dir,
        &[
            "combine",
            "-M",
            "FitDiagnostics",
            card_s,
            "--rMin",
            "-5",
            "-n",
            ".deep",
        ],
    );
    assert!(ok_deep, "rMin -5 failed:\n{err_deep}");

    let fd_safe = dir.join("hepFitDiagnostics.safe.root");
    let fd_deep = dir.join("hepFitDiagnostics.deep.root");
    let lo_safe = read_root_f64(&fd_safe, "tree_fit_sb", "rLoErr")[0];
    let hi_safe = read_root_f64(&fd_safe, "tree_fit_sb", "rHiErr")[0];
    let lo_deep = read_root_f64(&fd_deep, "tree_fit_sb", "rLoErr")[0];
    let hi_deep = read_root_f64(&fd_deep, "tree_fit_sb", "rHiErr")[0];
    let r_deep = read_root_f64(&fd_deep, "tree_fit_sb", "r")[0];

    assert!(
        (lo_deep - lo_safe).abs() < 1e-4,
        "REV-04: rLoErr at --rMin -5 ({lo_deep}) must match --rMin -2 ({lo_safe}), NOT r_hat + 5 ({})",
        r_deep + 5.0
    );
    assert!(
        (hi_deep - hi_safe).abs() < 1e-4,
        "rHiErr at --rMin -5 ({hi_deep}) must match --rMin -2 ({hi_safe})"
    );

    // (b) Asimov `-t -1 --expectSignal 1 --rMin -5` must not return rLoErr = 6.0!
    let (ok_asi_safe, _, err_as) = run_cli(
        &dir,
        &[
            "combine",
            "-M",
            "FitDiagnostics",
            card_s,
            "--rMin",
            "-2",
            "-t",
            "-1",
            "--expectSignal",
            "1",
            "-n",
            ".asi_safe",
        ],
    );
    assert!(ok_asi_safe, "Asimov rMin -2 failed:\n{err_as}");
    let (ok_asi_deep, _, err_ad) = run_cli(
        &dir,
        &[
            "combine",
            "-M",
            "FitDiagnostics",
            card_s,
            "--rMin",
            "-5",
            "-t",
            "-1",
            "--expectSignal",
            "1",
            "-n",
            ".asi_deep",
        ],
    );
    assert!(ok_asi_deep, "Asimov rMin -5 failed:\n{err_ad}");
    let lo_asi_safe = read_root_f64(
        &dir.join("hepFitDiagnostics.asi_safe.root"),
        "tree_fit_sb",
        "rLoErr",
    )[0];
    let lo_asi_deep = read_root_f64(
        &dir.join("hepFitDiagnostics.asi_deep.root"),
        "tree_fit_sb",
        "rLoErr",
    )[0];
    assert!(
        (lo_asi_deep - lo_asi_safe).abs() < 1e-4,
        "REV-04 Asimov: rLoErr at --rMin -5 ({lo_asi_deep}) must match --rMin -2 ({lo_asi_safe}), NOT 6.0"
    );

    // (c) Upper-side non-finite bound: counting card with negative signal bin so r >= 10 is NaN.
    let card_upper = "\
imax 2
jmax 1
kmax 0
bin          b1     b2
observation  24     18
bin          b1     b1     b2     b2
process      sig    bkg    sig    bkg
process      0      1      0      1
rate         4.0    20.0   -2.0   20.0
";
    let upper_path = dir.join("upper_wall.txt");
    std::fs::write(&upper_path, card_upper).unwrap();
    let up_s = upper_path.to_str().unwrap();
    let (ok_u1, _, e_u1) = run_cli(
        &dir,
        &[
            "combine",
            "-M",
            "FitDiagnostics",
            up_s,
            "--rMin",
            "-2",
            "--rMax",
            "5",
            "-n",
            ".u5",
        ],
    );
    assert!(ok_u1, "upper wall rMax 5 failed:\n{e_u1}");
    let (ok_u2, _, e_u2) = run_cli(
        &dir,
        &[
            "combine",
            "-M",
            "FitDiagnostics",
            up_s,
            "--rMin",
            "-2",
            "--rMax",
            "30",
            "-n",
            ".u30",
        ],
    );
    assert!(ok_u2, "upper wall rMax 30 failed:\n{e_u2}");
    let hi_u5 = read_root_f64(
        &dir.join("hepFitDiagnostics.u5.root"),
        "tree_fit_sb",
        "rHiErr",
    )[0];
    let hi_u30 = read_root_f64(
        &dir.join("hepFitDiagnostics.u30.root"),
        "tree_fit_sb",
        "rHiErr",
    )[0];
    assert!(
        (hi_u30 - hi_u5).abs() < 1e-4,
        "REV-04 upper bound: rHiErr at --rMax 30 ({hi_u30}) must match --rMax 5 ({hi_u5})"
    );
}

// ============================================================================
// REV-05 [HIGH] + REV-44: gmM / trG / dFD global observables & validator parity
// ============================================================================

#[test]
fn rev05_exotic_global_observables_asimov_closure_limits_significance_toys_and_validate() {
    let make_one_card = |line: &str| {
        format!(
            "\
imax 1
jmax 1
kmax *
------------
shapes * * FAKE
------------
bin          b1
observation  34
------------
bin             b1     b1
process         sig    bkg
process         0      1
rate            4.0    30.0
------------
{line}
"
        )
    };

    // Combine v10.3.1 live oracle reference values from `oracle/tc/repro_tc02.sh`:
    //   AsymptoticLimits default (exp50, obs), Significance -t -1 --expectSignal 3 --toysFrequentist
    let cases = [
        ("tg", "tg trG - 0.40", 6.5938_f64, 7.2979_f64, 0.899282_f64),
        ("gm", "gm gmM - 0.40", 5.7656_f64, 7.0359_f64, 0.912124_f64),
        (
            "fd",
            "fd dFD 3 - 0.40",
            5.8281_f64,
            6.5528_f64,
            0.924032_f64,
        ),
    ];

    let dir = scratch_dir("rev05");
    for (name, line, ref_exp50, ref_obs, ref_sig_post) in cases {
        let text = make_one_card(line);
        let card_path = dir.join(format!("one_{name}.txt"));
        std::fs::write(&card_path, &text).unwrap();

        // (a) REV-44: validator must NOT emit `notSupportedByHepCombine` for gmM/trG/dFD!
        let val_report =
            validate::validate(card_path.to_str().unwrap(), &validate::Options::default());
        assert_eq!(
            val_report.of("notSupportedByHepCombine").count(),
            0,
            "REV-44: validate must not flag {name} as notSupportedByHepCombine: {:#?}",
            val_report.findings
        );

        let dc = parse(&format!("one_{name}.txt"), &text).unwrap();
        let model = Model::new(&dc, None)
            .unwrap()
            .try_with_poi_bounds(0.0, 40.0)
            .unwrap();
        let nuis_idx = model.names.iter().position(|n| n == name).unwrap();

        // (b) Combine-independent Asimov closure: fitting `asimov_fitted(model, r)` recovers theta_hat!
        for r_test in [0.0_f64, 3.0_f64] {
            let (asimov, orig_fit) = stats::asimov_fitted(&model, r_test).unwrap();
            let closed = fit(
                &asimov,
                &[(model.poi.clone(), r_test)],
                None,
                &hep_combine::quiet,
            )
            .unwrap();
            assert!(
                (closed.point[nuis_idx] - orig_fit.point[nuis_idx]).abs() < 1e-6,
                "REV-05 Asimov closure failed for {name} at r={r_test}: refit={} vs orig={}",
                closed.point[nuis_idx],
                orig_fit.point[nuis_idx]
            );
        }

        // (c) Default AsymptoticLimits (post-fit Asimov) matches Combine v10.3.1!
        let lim =
            stats::limits_with(&model, &LimitsOptions::default(), &hep_combine::quiet).unwrap();
        let obs_lim = lim.observed.expect("observed limit");
        let exp50 = lim.expected[2];
        assert!(
            (exp50 - ref_exp50).abs() / ref_exp50 < 0.005,
            "REV-05 {name} AsymptoticLimits exp50={exp50:.4} vs Combine {ref_exp50:.4}"
        );
        assert!(
            (obs_lim - ref_obs).abs() / ref_obs < 0.005,
            "REV-05 {name} AsymptoticLimits obs={obs_lim:.4} vs Combine {ref_obs:.4}"
        );

        // (d) Post-fit Asimov Significance (`-t -1 --expectSignal 3 --toysFrequentist`) matches Combine!
        let (ok_sig, out_sig, err_sig) = run_cli(
            &dir,
            &[
                "combine",
                "-M",
                "Significance",
                card_path.to_str().unwrap(),
                "-t",
                "-1",
                "--expectSignal",
                "3",
                "--toysFrequentist",
                "--rMax",
                "40",
                "-n",
                &format!(".sig_{name}"),
            ],
        );
        assert!(ok_sig, "Significance {name} failed:\n{err_sig}");
        let z_line = out_sig
            .lines()
            .find(|l| l.starts_with("Significance:"))
            .expect("Significance line");
        let z_val: f64 = z_line
            .trim_start_matches("Significance:")
            .trim()
            .parse()
            .expect("parse Z");
        assert!(
            (z_val - ref_sig_post).abs() < 1e-3,
            "REV-05 {name} post-fit Significance={z_val:.6} vs Combine {ref_sig_post:.6}"
        );

        // (e) Frequentist toys fluctuate the exotic global observable with positive variance!
        let toys = generate_toys(&model, 2000, 0.0, ToyMode::Frequentist, 42).unwrap();
        let gvals: Vec<f64> = toys.iter().map(|t| t.gobs[nuis_idx]).collect();
        let mean = gvals.iter().sum::<f64>() / gvals.len() as f64;
        let var = gvals.iter().map(|&x| (x - mean).powi(2)).sum::<f64>() / (gvals.len() - 1) as f64;
        assert!(
            var > 0.2,
            "REV-05 {name}: frequentist exotic gobs variance must be > 0.2, got {var:.4} (mean={mean:.4})"
        );
        if name == "gm" {
            // Exact RooGamma(x=gm_hat=1.0828, g=gm_In, theta=0.16) on [1, 16.5]: mean ~7.76, std ~2.55
            assert!(
                (mean - 7.76).abs() < 0.25 && (var.sqrt() - 2.55).abs() < 0.25,
                "REV-05 gmM frequentist gobs distribution mean={mean:.3}, std={:.3}",
                var.sqrt()
            );
        }
    }

    // Also verify `unif` and `dFD2` pass validator without `notSupportedByHepCombine` (REV-44).
    for (tag, line) in [("unif", "u unif -1 1 - 0.30"), ("dfd2", "f2 dFD2 3 - 0.30")] {
        let p = dir.join(format!("one_{tag}.txt"));
        std::fs::write(&p, make_one_card(line)).unwrap();
        let vr = validate::validate(p.to_str().unwrap(), &validate::Options::default());
        assert_eq!(
            vr.of("notSupportedByHepCombine").count(),
            0,
            "REV-44: validate must not flag {tag} as notSupportedByHepCombine"
        );
    }
}

// ============================================================================
// REV-06 [HIGH] + REV-37 bullet 1: GoodnessOfFit --toysFile & --toysFile w/o -t
// ============================================================================

#[test]
fn rev06_rev37_gof_toys_file_replay_and_toys_file_without_t() {
    let dir = scratch_dir("rev06");
    let card_path = write_4bin_shape_card(&dir, true, false);
    let card_s = card_path.to_str().unwrap();

    // Generate 5 frequentist toys via Combine CLI into a ROOT file (then delete JSON sidecar
    // so we test pure ROOT `toys/toy_N` + snapshot replay too!).
    let (ok_gen, _, err_gen) = run_cli(
        &dir,
        &[
            "combine",
            "-M",
            "GenerateOnly",
            card_s,
            "-t",
            "5",
            "-s",
            "77",
            "--toysFrequentist",
            "--saveToys",
            "-n",
            ".gen",
        ],
    );
    assert!(ok_gen, "GenerateOnly failed:\n{err_gen}");
    let toys_root = dir.join("hepCombine.gen.GenerateOnly.mH120.77.root");
    let toys_json = dir.join("hepCombine.gen.GenerateOnly.mH120.77.root.toys.json");
    let _ = std::fs::remove_file(&toys_json);

    let (_, model) = hep_combine::load(card_s, "120", &hep_combine::quiet).unwrap();
    let toys = load_toys_for_model(&toys_root, &model).unwrap();
    assert_eq!(toys.len(), 5);

    // Compute exact reference per-toy KS and AD statistics by fitting each toy directly.
    for (algo_str, algo_enum) in [
        ("KS", GofAlgorithm::KolmogorovSmirnov),
        ("AD", GofAlgorithm::AndersonDarling),
    ] {
        let (ok_obs, _, err_obs) = run_cli(
            &dir,
            &[
                "combine",
                "-M",
                "GoodnessOfFit",
                card_s,
                "--algo",
                algo_str,
                "-n",
                &format!(".obs_{algo_str}"),
            ],
        );
        assert!(ok_obs, "obs GoF {algo_str} failed:\n{err_obs}");
        let obs_stat = read_root_f64(
            &dir.join(format!(
                "hepCombine.obs_{algo_str}.GoodnessOfFit.mH120.root"
            )),
            "limit",
            "limit",
        )[0];

        let mut expected_toy_stats = Vec::with_capacity(5);
        for toy in &toys {
            let tm = toy.to_model(&model);
            let f = fit(&tm, &[], None, &hep_combine::quiet).unwrap();
            let bd = evaluate_gof_statistic(&tm, algo_enum, &f.point).unwrap();
            expected_toy_stats.push(bd.combined);
        }

        let (ok_rep, out_rep, err_rep) = run_cli(
            &dir,
            &[
                "combine",
                "-M",
                "GoodnessOfFit",
                card_s,
                "--algo",
                algo_str,
                "-t",
                "5",
                "--toysFile",
                toys_root.to_str().unwrap(),
                "-n",
                &format!(".rep_{algo_str}"),
            ],
        );
        assert!(ok_rep, "replayed GoF {algo_str} failed:\n{err_rep}");

        // (a) Printed observed statistic MUST stay that of the real observed data (NOT toy #1!).
        let best_line = out_rep
            .lines()
            .find(|l| l.starts_with("Best fit test statistic:"))
            .expect("Best fit test statistic line");
        let printed_obs: f64 = best_line
            .trim_start_matches("Best fit test statistic:")
            .trim()
            .parse()
            .expect("parse obs stat");
        assert!(
            (printed_obs - obs_stat).abs() < 1e-5,
            "REV-06 ({algo_str}): printed observed stat ({printed_obs}) must equal real data ({obs_stat}), not toy #1 ({})",
            expected_toy_stats[0]
        );

        // (b) Limit TTree rows MUST match each replayed toy's exact statistic in order iToy = 1..=5!
        let rep_root = dir.join(format!(
            "hepCombine.rep_{algo_str}.GoodnessOfFit.mH120.123456.root"
        ));
        let got_stats = read_root_f64(&rep_root, "limit", "limit");
        let got_itoys = read_root_f64(&rep_root, "limit", "iToy");
        assert_eq!(got_stats.len(), 5);
        assert_eq!(got_itoys, vec![1.0, 2.0, 3.0, 4.0, 5.0]);
        for (idx, (&got, &exp)) in got_stats.iter().zip(&expected_toy_stats).enumerate() {
            assert!(
                (got - exp).abs() < 1e-4,
                "REV-06 ({algo_str}) toy #{}: got {got}, expected {exp}",
                idx + 1
            );
        }
    }

    // (c) Saturated GoF with `--toysFile` replays each toy's exact saturated statistic!
    let (ok_sat, _, err_sat) = run_cli(
        &dir,
        &[
            "combine",
            "-M",
            "GoodnessOfFit",
            card_s,
            "--algo",
            "saturated",
            "-t",
            "5",
            "--toysFile",
            toys_root.to_str().unwrap(),
            "--toysFrequentist",
            "-n",
            ".rep_sat",
        ],
    );
    assert!(ok_sat, "replayed GoF saturated failed:\n{err_sat}");
    let sat_root = dir.join("hepCombine.rep_sat.GoodnessOfFit.mH120.123456.root");
    let sat_stats = read_root_f64(&sat_root, "limit", "limit");
    assert_eq!(sat_stats.len(), 5);
    // Compare toy #1 against running `--pickToy 1` directly as a single observed dataset
    let (ok_t1, _, err_t1) = run_cli(
        &dir,
        &[
            "combine",
            "-M",
            "GoodnessOfFit",
            card_s,
            "--algo",
            "saturated",
            "--toysFile",
            toys_root.to_str().unwrap(),
            "--pickToy",
            "1",
            "-n",
            ".sat_t1",
        ],
    );
    assert!(ok_t1, "saturated --pickToy 1 failed:\n{err_t1}");
    let sat_t1 = read_root_f64(
        &dir.join("hepCombine.sat_t1.GoodnessOfFit.mH120.root"),
        "limit",
        "limit",
    )[0];
    assert!(
        (sat_stats[0] - sat_t1).abs() < 1e-4,
        "REV-06 saturated toy #1 ({}) must equal --pickToy 1 ({sat_t1})",
        sat_stats[0]
    );

    // (d) REV-37 bullet 1: `--toysFile` WITHOUT `-t` (and without `--pickToy`) MUST leave real observed data untouched!
    let (ok_d, _, err_d) = run_cli(
        &dir,
        &["combine", "-M", "MultiDimFit", card_s, "-n", ".mdf_data"],
    );
    assert!(ok_d, "MultiDimFit data failed:\n{err_d}");
    let (ok_tf, _, err_tf) = run_cli(
        &dir,
        &[
            "combine",
            "-M",
            "MultiDimFit",
            card_s,
            "--toysFile",
            toys_root.to_str().unwrap(),
            "-n",
            ".mdf_tf_not",
        ],
    );
    assert!(ok_tf, "MultiDimFit --toysFile without -t failed:\n{err_tf}");
    let r_data = read_root_f64(
        &dir.join("hepCombine.mdf_data.MultiDimFit.mH120.root"),
        "limit",
        "r",
    )[0];
    let r_tf = read_root_f64(
        &dir.join("hepCombine.mdf_tf_not.MultiDimFit.mH120.root"),
        "limit",
        "r",
    )[0];
    let itoy_tf = read_root_f64(
        &dir.join("hepCombine.mdf_tf_not.MultiDimFit.mH120.root"),
        "limit",
        "iToy",
    )[0];
    assert!(
        (r_tf - r_data).abs() < 1e-6,
        "REV-37: --toysFile without -t returned r={r_tf}, must match observed data r={r_data}"
    );
    assert_eq!(
        itoy_tf, 0.0,
        "REV-37: --toysFile without -t should record iToy=0"
    );
}

// ============================================================================
// REV-48 [LOW]: Q7 scale-invariant flat-valley stationarity (up to 1.95e8 events)
// ============================================================================

#[test]
fn rev48_q7_flat_valley_stationarity_up_to_1_95e8_events() {
    let dir = scratch_dir("rev48");
    let make_flat_card = |scale: f64| {
        format!(
            "\
imax 2
jmax 1
kmax *
bin          a      b
observation  {:.0}     {:.0}
bin          a      a      b      b
process      sig    bkg    sig    bkg
process      0      1      0      1
rate         {:e}   {:e}     {:e}   {:e}
lumi  lnN    1.03   1.03   1.03   1.03
k1 rateParam * bkg 1.0 [0.1,10]
k2 rateParam * bkg 1.0 [0.1,10]
",
            55.0 * scale,
            140.0 * scale,
            12.0 * scale,
            40.0 * scale,
            5.0 * scale,
            130.0 * scale
        )
    };

    for (tag, scale) in [("1e0", 1.0), ("1e4", 1e4), ("1e6", 1e6)] {
        let p = dir.join(format!("flat_valley_{tag}.txt"));
        std::fs::write(&p, make_flat_card(scale)).unwrap();
        let ps = p.to_str().unwrap();

        let (ok_mdf, out_mdf, err_mdf) = run_cli(
            &dir,
            &[
                "combine",
                "-M",
                "MultiDimFit",
                ps,
                "-n",
                &format!(".mdf_{tag}"),
            ],
        );
        assert!(
            ok_mdf,
            "REV-48: MultiDimFit failed on flat_valley_{tag}:\nstdout:\n{out_mdf}\nstderr:\n{err_mdf}"
        );
        let r_mdf = read_root_f64(
            &dir.join(format!("hepCombine.mdf_{tag}.MultiDimFit.mH120.root")),
            "limit",
            "r",
        )[0];
        assert!(
            (r_mdf - 1.1397).abs() < 1e-3,
            "flat_valley_{tag}: unexpected r={r_mdf}"
        );

        let (ok_fd, out_fd, err_fd) = run_cli(
            &dir,
            &[
                "combine",
                "-M",
                "FitDiagnostics",
                ps,
                "-n",
                &format!(".fd_{tag}"),
            ],
        );
        assert!(
            ok_fd,
            "REV-48: FitDiagnostics failed on flat_valley_{tag}:\nstdout:\n{out_fd}\nstderr:\n{err_fd}"
        );

        let (ok_sig, out_sig, err_sig) = run_cli(
            &dir,
            &[
                "combine",
                "-M",
                "Significance",
                ps,
                "-n",
                &format!(".sig_{tag}"),
            ],
        );
        assert!(
            ok_sig,
            "REV-48: Significance failed on flat_valley_{tag}:\nstdout:\n{out_sig}\nstderr:\n{err_sig}"
        );
    }
}
