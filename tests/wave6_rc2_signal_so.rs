//! Wave 6A (`v2.0.0-rc2`) Regression Tests: Signal-Grid & Second-Order Hardening.
//!
//! Covers:
//! - `REV-09`: Bimodal signal-grid profiles where `dNLL/dr >= 0` at `(0, theta_b)` (fuzz seeds
//!   322 & 204): never skips the S+B fit from `model.initial`, finds the true deeper minimum
//!   matching independent cold runs to `< 1e-5`, and records a bimodal `diagnostic` note.
//! - `REV-50`: `r_err = None` when `r_hat` sits on a bound or when profiled `I_r` is singular
//!   (flat/non-identifiable POI sets diagnostic), and propagation of `!b_fit.converged` into
//!   every point's `diagnostic`.
//! - `REV-10`: Fail-closed structural invariance enforcement (`EngineError::Unsupported`) on
//!   per-process signal `autoMCStats` (`CellStat` in signal bins, including empty-base-signal
//!   bins), `autoMCStats` with `include-signal = 1`, and signal vertical shape morphs, while
//!   confirming exact `< 1e-6` parity on merged `autoMCStats 0` and counting cards.
//! - `REV-11`: `load_signal_grid_from_cards` / `signal_point_from_model` pre-scale signal rate
//!   extraction (no double-application of signal `rateParam`) and strict base-vs-point validation
//!   (rejecting point-only systematics, modified background `lnN`/rates, and observation diffs).
//! - `REV-14`: Tangent continuation lower-envelope hysteresis protection across all 3 double-well
//!   tilts (`+0.03`, `-0.03`, `0.0`), anchor-independence, rich 4-channel deficit card,
//!   `TangentScanStats` telemetry (`envelope_checked`, `cold_probes`, `envelope_replacements`),
//!   and smooth-profile evaluation efficiency.
//! - `REV-19`: Scale-invariant EDM stationarity in `fit::minimize` and `lbfgs` across
//!   `s0 in {1.0, 1e-2, 1e-4, 1e-6, 1e-7, 1e-8}`, end-to-end profile impacts & grid scans at
//!   `s0 = 1e-7`, and flat-valley stationarity.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};

use hep_combine::datacard;
use hep_combine::error::EngineError;
use hep_combine::fit::{fit, minimize};
use hep_combine::impacts::{impacts_for_poi, ImpactApprox};
use hep_combine::model::{McStatModel, Model, Morph, Template, TemplateMode};
use hep_combine::multidim::{multi_dim_fit, multi_dim_fit_tangent, MultiDimAlgo, MultiDimOptions};
use hep_combine::signal_grid::{
    apply_signal_point, load_signal_grid_from_cards, run_signal_grid_typed, signal_cell_indices,
    signal_point_from_model, SharedBackgroundCache, SignalGridOptions, SignalPointSpec,
};
use hep_combine::stats::{self, LimitsOptions, SignificanceOptions};

static SCRATCH_ID: AtomicUsize = AtomicUsize::new(0);

fn scratch_dir(tag: &str) -> PathBuf {
    let id = SCRATCH_ID.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!(
        "hep_combine_wave6_rc2_{tag}_{}_{id}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("create temp scratch dir");
    dir
}

fn parse_model(text: &str) -> Model {
    let dc = datacard::parse("wave6_rc2.txt", text).expect("parse card");
    Model::new(&dc, None).expect("build model")
}

// ============================================================================
// Deterministic fuzz generator (exact match to sg_cache_invariance.rs seeds)
// ============================================================================

struct FuzzRng(u64);

impl FuzzRng {
    fn new(seed: u64) -> Self {
        Self(
            seed.wrapping_mul(0x9E37_79B9_7F4A_7C15)
                .wrapping_add(0xD1B5_4A32_D192_ED03),
        )
    }

    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn uni(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 / (1u64 << 53) as f64
    }

    fn range(&mut self, lo: f64, hi: f64) -> f64 {
        lo + (hi - lo) * self.uni()
    }

    fn below(&mut self, n: usize) -> usize {
        (self.next_u64() % n as u64) as usize
    }

    fn normal(&mut self) -> f64 {
        let u1 = self.uni().max(1e-300);
        let u2 = self.uni();
        (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()
    }
}

fn build_sg_fuzz_case(
    seed: u64,
    bb: bool,
    gamma: bool,
    big_kappa: bool,
    legacy_bins: bool,
) -> (Model, Vec<SignalPointSpec>) {
    let mut rng = FuzzRng::new(seed);
    let n_bins = if legacy_bins {
        2 + rng.below(5)
    } else {
        4 + rng.below(5)
    };
    let n_bkg = 2 + rng.below(2);
    let mut sig = Vec::new();
    let mut bkg = vec![Vec::new(); n_bkg];
    let mut obs = Vec::new();
    let mu_true = rng.range(0.0, 1.5);
    for _b in 0..n_bins {
        let s = (rng.range(0.5, 12.0) * 100.0).round() / 100.0;
        sig.push(s);
        let mut tot = 0.0;
        for bkg_col in &mut bkg {
            let v = (rng.range(1.0, 80.0) * 100.0).round() / 100.0;
            bkg_col.push(v);
            tot += v;
        }
        let mean = (tot + mu_true * s).max(0.0);
        let n = (mean + rng.normal() * mean.sqrt()).round().max(0.0);
        obs.push(n);
    }
    let np = n_bkg + 1;
    let n_lnn = 2 + rng.below(4);
    let mut lnn = Vec::new();
    for s in 0..n_lnn {
        let mut entries = Vec::new();
        for _b in 0..n_bins {
            for p in 0..np {
                let active = match s {
                    0 => true,
                    1 => p == 0,
                    _ => rng.uni() < 0.6,
                };
                if !active {
                    entries.push("-".to_string());
                    continue;
                }
                let amp = if big_kappa {
                    rng.range(0.05, 0.9)
                } else {
                    rng.range(0.01, 0.12)
                };
                if rng.uni() < 0.4 {
                    let d = 1.0 / (1.0 + amp * rng.range(0.5, 1.5));
                    let u = 1.0 + amp * rng.range(0.5, 1.5);
                    let ss = rng.uni() < 0.15;
                    if ss && legacy_bins {
                        entries.push(format!("{:.4}/{:.4}", 1.0 + 0.5 * amp, u));
                    } else {
                        entries.push(format!("{d:.4}/{u:.4}"));
                    }
                } else {
                    entries.push(format!("{:.4}", 1.0 + amp));
                }
            }
        }
        lnn.push((format!("syst{s}"), entries));
    }
    let mut extra = vec!["sf_bkg0 rateParam * bkg0 1.0 [0.2,4.0]".to_string()];
    if rng.uni() < 0.5 {
        extra.push("sf_bkg1 rateParam * bkg1 1.0 [0.2,4.0]".to_string());
    }

    let bins: Vec<String> = (0..n_bins).map(|b| format!("b{b}")).collect();
    let mut card = format!("imax {n_bins}\njmax {n_bkg}\nkmax *\n---\n");
    card += &format!("bin {}\n", bins.join(" "));
    card += &format!(
        "observation {}\n---\n",
        obs.iter()
            .map(|v| format!("{v}"))
            .collect::<Vec<_>>()
            .join(" ")
    );
    let (mut l_bin, mut l_proc, mut l_pid, mut l_rate) = (vec![], vec![], vec![], vec![]);
    for (b, bin_name) in bins.iter().enumerate() {
        for p in 0..np {
            l_bin.push(bin_name.clone());
            if p == 0 {
                l_proc.push("sig".to_string());
                l_rate.push(format!("{}", sig[b]));
            } else {
                l_proc.push(format!("bkg{}", p - 1));
                l_rate.push(format!("{}", bkg[p - 1][b]));
            }
            l_pid.push(format!("{p}"));
        }
    }
    card += &format!("bin {}\n", l_bin.join(" "));
    card += &format!("process {}\n", l_proc.join(" "));
    card += &format!("process {}\n", l_pid.join(" "));
    card += &format!("rate {}\n---\n", l_rate.join(" "));
    for (name, entries) in &lnn {
        card += &format!("{name} lnN {}\n", entries.join(" "));
    }
    for line in &extra {
        card += line;
        card += "\n";
    }

    let mut base = parse_model(&card);
    if bb {
        let mut r2 = FuzzRng::new(seed ^ 0xABCDEF);
        let errs: Vec<f64> = (0..base.cells.len())
            .map(|_| r2.range(0.02, 0.35))
            .collect();
        base.bb = vec![true; n_bins];
        base.bb_range = Some(7.0);
        {
            let st = base.structure_mut();
            for (i, &e) in errs.iter().enumerate() {
                st.rel_err[i] = e;
            }
        }
        if gamma {
            base = base.with_mc_stat_model(McStatModel::GammaBbLite);
        }
    }

    let sig_cells = signal_cell_indices(&base);
    let n_sig = sig_cells.len();
    let mut pts = Vec::new();
    for p in 0..5 {
        let amp = match p % 5 {
            0 => 0.3,
            1 => 1.0,
            2 => 4.0,
            3 => 15.0,
            _ => 60.0,
        };
        let rates: Vec<f64> = (0..n_sig)
            .map(|_| {
                if rng.uni() < 0.15 {
                    0.0
                } else {
                    (amp * rng.range(0.2, 3.0) * 1e4).round() / 1e4
                }
            })
            .collect();
        let rates = if rates.iter().all(|&v| v == 0.0) {
            vec![amp; n_sig]
        } else {
            rates
        };
        let mut spec = SignalPointSpec::from_rates(format!("p{p}"), rates);
        if bb {
            spec = spec.with_rel_errs((0..n_sig).map(|_| rng.range(0.0, 0.5)).collect());
        }
        for name in &base.lnn_names {
            if rng.uni() < 0.5 {
                let ov: Vec<Option<(f64, f64)>> = (0..n_sig)
                    .map(|_| {
                        let u = rng.uni();
                        if u < 0.25 {
                            None
                        } else if u < 0.4 {
                            Some((1.0, 1.0))
                        } else if u < 0.7 {
                            let k = 1.0 + rng.range(0.02, 0.8);
                            Some((1.0 / k, k))
                        } else {
                            Some((rng.range(0.5, 0.98), rng.range(1.02, 2.2)))
                        }
                    })
                    .collect();
                spec = spec.with_lnn_override(name.clone(), ov);
            }
        }
        let mut meta = BTreeMap::new();
        meta.insert("amp".to_string(), amp);
        spec = spec.with_metadata(meta);
        pts.push(spec);
    }
    (base, pts)
}

// ============================================================================
// 1. REV-09: Signal-grid r = 0 KKT shortcut on bimodal profiles (seeds 322 & 204)
// ============================================================================

#[test]
fn rev09_signal_grid_bimodal_profiles_seeds_322_and_204_match_cold() {
    let opts = SignalGridOptions::default();

    // Case 1: Fuzz seed 322, point 3 (Gaussian BB-lite + large signal kappas; dNLL/dr = +0.879 at r=0)
    let (base_322, pts_322) = build_sg_fuzz_case(322, true, false, true, false);
    let spec_322 = &pts_322[3];
    let grid_322 = run_signal_grid_typed(&base_322, std::slice::from_ref(spec_322), &opts)
        .expect("seed 322 grid");
    let g322 = &grid_322.points[0];
    let pm_322 = apply_signal_point(&base_322, spec_322).expect("apply 322");
    let cold_lim_322 = stats::limits_with(&pm_322, &LimitsOptions::default(), &hep_combine::quiet)
        .expect("cold limits 322");
    let cold_sig_322 = stats::significance_with(
        &pm_322,
        &SignificanceOptions::default(),
        &hep_combine::quiet,
    )
    .expect("cold sig 322");

    assert!(g322.converged, "seed 322 must converge");
    let z_obs_322 = g322.observed_significance.expect("z_obs 322");
    let obs_lim_322 = g322.observed_limit.expect("obs_lim 322");
    let r_hat_322 = g322.r_hat.expect("r_hat 322");

    assert!(
        (z_obs_322 - 1.919241).abs() < 1e-4,
        "seed 322 Z_obs must match true global minimum ~1.919241 (got {z_obs_322}, cold {})",
        cold_sig_322.significance
    );
    assert!(
        (z_obs_322 - cold_sig_322.significance).abs() < 1e-5,
        "seed 322 Z_obs grid={z_obs_322} vs cold={}",
        cold_sig_322.significance
    );
    assert!(
        (obs_lim_322 - 4.38614).abs() < 1e-3,
        "seed 322 obs_limit must match ~4.38614 (got {obs_lim_322}, cold {:?})",
        cold_lim_322.observed
    );
    assert!(
        (obs_lim_322 - cold_lim_322.observed.expect("cold obs 322")).abs() < 1e-4,
        "seed 322 obs_limit grid={obs_lim_322} vs cold={:?}",
        cold_lim_322.observed
    );
    assert!(
        (r_hat_322 - 2.4577).abs() < 1e-3,
        "seed 322 r_hat expected ~2.4577, got {r_hat_322}"
    );
    assert!(
        g322.diagnostic
            .as_deref()
            .is_some_and(|d| d.contains("bimodal")),
        "seed 322 must record bimodal diagnostic note, got: {:?}",
        g322.diagnostic
    );

    // Case 2: Fuzz seed 204, point 2 (Gamma BB-lite, ordinary 5-15% systematics)
    let (base_204, pts_204) = build_sg_fuzz_case(204, true, true, false, false);
    let spec_204 = &pts_204[2];
    let grid_204 = run_signal_grid_typed(&base_204, std::slice::from_ref(spec_204), &opts)
        .expect("seed 204 grid");
    let g204 = &grid_204.points[0];
    let pm_204 = apply_signal_point(&base_204, spec_204).expect("apply 204");
    let cold_lim_204 = stats::limits_with(&pm_204, &LimitsOptions::default(), &hep_combine::quiet)
        .expect("cold limits 204");
    let cold_sig_204 = stats::significance_with(
        &pm_204,
        &SignificanceOptions::default(),
        &hep_combine::quiet,
    )
    .expect("cold sig 204");

    assert!(g204.converged, "seed 204 must converge");
    let z_obs_204 = g204.observed_significance.expect("z_obs 204");
    let obs_lim_204 = g204.observed_limit.expect("obs_lim 204");
    let r_hat_204 = g204.r_hat.expect("r_hat 204");
    assert!(
        (z_obs_204 - cold_sig_204.significance).abs() < 1e-5,
        "seed 204 Z_obs grid={z_obs_204} vs cold={}",
        cold_sig_204.significance
    );
    assert!(
        (obs_lim_204 - cold_lim_204.observed.expect("cold obs 204")).abs() < 1e-4,
        "seed 204 obs_limit grid={obs_lim_204} vs cold={:?}",
        cold_lim_204.observed
    );
    assert!(
        (r_hat_204 - 1.486).abs() < 1e-2,
        "seed 204 r_hat expected ~1.486, got {r_hat_204}"
    );
    assert!(
        g204.diagnostic
            .as_deref()
            .is_some_and(|d| d.contains("bimodal")),
        "seed 204 must record bimodal diagnostic note, got: {:?}",
        g204.diagnostic
    );
}

// ============================================================================
// 2. REV-50: r_err = None at bound / singular I_r + !b_fit.converged diagnostic
// ============================================================================

#[test]
fn rev50_r_err_none_at_bound_singular_ir_and_unconverged_shared_bg_diagnostic() {
    let opts = SignalGridOptions::default();

    // 2a. Ordinary deficit counting card: r_hat sits on r = 0 bound -> r_err MUST be None (never Some(0.0))
    let deficit_card = "\
imax 2
jmax 1
kmax *
---
bin b0 b1
observation 85 90
---
bin b0 b0 b1 b1
process sig bkg sig bkg
process 0 1 0 1
rate 10 100 10 100
---
lumi lnN 1.03 1.03 1.03 1.03
";
    let deficit_model = parse_model(deficit_card);
    let pts = vec![SignalPointSpec::from_rates("def", vec![10.0, 10.0])];
    let res = run_signal_grid_typed(&deficit_model, &pts, &opts).expect("deficit grid");
    let p = &res.points[0];
    assert!(p.converged);
    assert_eq!(p.r_hat, Some(0.0));
    assert_eq!(
        p.r_err, None,
        "r_err at bound must be None, never Some(0.0)"
    );
    assert_eq!(
        p.diagnostic, None,
        "well-posed deficit bound optimum should have no spurious diagnostic"
    );

    // 2b. Flat / non-identifiable POI card (2 bins, sig + 2 independent free background rateParams):
    // every r in [0, 20] has identical profiled NLL -> r_err = None + singular I_r diagnostic!
    let flat_poi_card = "\
imax 2
jmax 2
kmax *
---
bin b0 b1
observation 50 60
---
bin b0 b0 b0 b1 b1 b1
process sig bkg0 bkg1 sig bkg0 bkg1
process 0 1 2 0 1 2
rate 5 30 20 8 40 20
---
sf0 rateParam * bkg0 1.0 [0.1,5.0]
sf1 rateParam * bkg1 1.0 [0.1,5.0]
";
    let flat_poi_model = parse_model(flat_poi_card);
    let flat_pts = vec![SignalPointSpec::from_rates("flat", vec![5.0, 8.0])];
    let flat_res = run_signal_grid_typed(&flat_poi_model, &flat_pts, &opts).expect("flat POI grid");
    let fp = &flat_res.points[0];
    assert_eq!(
        fp.r_err, None,
        "flat/non-identifiable POI must report r_err = None, never Some(0.0)"
    );
    assert!(
        fp.diagnostic
            .as_deref()
            .is_some_and(|d| d.contains("singular")),
        "flat/non-identifiable POI must flag singular I_r in diagnostic, got: {:?}",
        fp.diagnostic
    );

    // 2c. Non-converged shared B-only fit (`k1 * k2` degenerate background product -> Hessian not PD):
    // `b_fit.converged == false` MUST propagate into `SharedBackgroundCache::bg_obs_diagnostic()`
    // and into EVERY evaluated point's `diagnostic`!
    let deg_bg_card = "\
imax 2
jmax 1
kmax *
---
bin a b
observation 55 140
---
bin a a b b
process sig bkg sig bkg
process 0 1 0 1
rate 12 40 5 130
---
lumi lnN 1.03 1.03 1.03 1.03
k1 rateParam * bkg 1.0 [0.1,10]
k2 rateParam * bkg 1.0 [0.1,10]
";
    let deg_bg_model = parse_model(deg_bg_card);
    let cache = SharedBackgroundCache::build(&deg_bg_model, &opts).expect("build cache");
    assert!(
        cache.bg_obs_diagnostic().is_some(),
        "non-converged shared B-only fit (k1*k2 singular Hessian) must record bg_obs_diagnostic"
    );
    let deg_pts = vec![
        SignalPointSpec::from_rates("p0", vec![12.0, 5.0]),
        SignalPointSpec::from_rates("p1", vec![6.0, 15.0]),
    ];
    let deg_res = run_signal_grid_typed(&deg_bg_model, &deg_pts, &opts).expect("deg bg grid");
    for pt in &deg_res.points {
        assert!(
            pt.diagnostic.as_deref().is_some_and(
                |d| d.contains("background-only fit") && d.contains("did not converge")
            ),
            "point '{}' must inherit shared B-only non-convergence diagnostic, got: {:?}",
            pt.label,
            pt.diagnostic
        );
    }
}

// ============================================================================
// 3. REV-10 & REV-11: Signal-grid structural invariance & card-loader hygiene
// ============================================================================

fn quick_demo_shapes_path() -> String {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("examples/quick_demo/shapes.root")
        .to_str()
        .expect("utf8 path")
        .to_string()
}

fn write_shape_card(
    dir: &Path,
    filename: &str,
    shapes_path: &str,
    sig_hist: &str,
    bkg3_lnn: &str,
    extra_lines: &[&str],
) -> PathBuf {
    let mut text = format!(
        "\
imax 1
jmax 3
kmax *
---
shapes sig sr_low {shapes_path} {sig_hist} {sig_hist}_$SYSTEMATIC
shapes * sr_low {shapes_path} sr_low/$PROCESS sr_low/$PROCESS_$SYSTEMATIC
---
bin sr_low
observation 645
---
bin sr_low sr_low sr_low sr_low
process sig bkg1 bkg2 bkg3
process 0 1 2 3
rate -1 -1 -1 -1
---
lumi lnN 1.02 1.02 1.02 1.02
bkg3_norm lnN - - - {bkg3_lnn}
sig_acc lnN 1.05 - - -
"
    );
    for line in extra_lines {
        text.push_str(line);
        text.push('\n');
    }
    let path = dir.join(filename);
    std::fs::write(&path, text).expect("write temp card");
    path
}

#[test]
fn rev10_signal_grid_refuses_incompatible_mc_stats_and_signal_morphs_and_matches_mcs0() {
    let dir = scratch_dir("rev10");
    let shapes = quick_demo_shapes_path();
    let opts = SignalGridOptions::default();

    // 3a. Control: merged `autoMCStats 0 0 1` with NO signal morphs -> ACCEPTED and exact < 1e-6!
    let c_mcs0_a = write_shape_card(
        &dir,
        "mcs0_a.txt",
        &shapes,
        "sr_low/sig",
        "1.20",
        &["* autoMCStats 0 0 1"],
    );
    let c_mcs0_b = write_shape_card(
        &dir,
        "mcs0_b.txt",
        &shapes,
        "sr_high/sig",
        "1.20",
        &["* autoMCStats 0 0 1"],
    );
    let (_, base_mcs0) = hep_combine::load(c_mcs0_a.to_str().unwrap(), "125", &hep_combine::quiet)
        .expect("load mcs0");
    let specs_mcs0 = load_signal_grid_from_cards(&base_mcs0, &[&c_mcs0_a, &c_mcs0_b], "125")
        .expect("mcs0 cards must succeed");
    let res_mcs0 =
        run_signal_grid_typed(&base_mcs0, &specs_mcs0, &opts).expect("mcs0 grid must succeed");
    assert_eq!(res_mcs0.shared_bg_fits, 1);
    for (card_path, got) in [
        (&c_mcs0_a, &res_mcs0.points[0]),
        (&c_mcs0_b, &res_mcs0.points[1]),
    ] {
        let (_, cold_m) =
            hep_combine::load(card_path.to_str().unwrap(), "125", &hep_combine::quiet)
                .expect("load cold mcs0");
        let cold_lim = stats::limits_with(&cold_m, &LimitsOptions::default(), &hep_combine::quiet)
            .expect("cold limits");
        let obs_got = got.observed_limit.expect("obs lim");
        let obs_ref = cold_lim.observed.expect("ref obs lim");
        assert!(
            (obs_got - obs_ref).abs() <= 1e-6 * obs_ref.abs().max(1.0),
            "mcs0 obs limit mismatch: grid={obs_got} vs cold={obs_ref}"
        );
        let exp_got = got.expected_limits.expect("exp lim");
        for (q, (&got_q, &ref_q)) in exp_got.iter().zip(cold_lim.expected.iter()).enumerate() {
            assert!(
                (got_q - ref_q).abs() <= 1e-6 * ref_q.abs().max(1.0),
                "mcs0 exp[{q}] mismatch: grid={got_q} vs cold={ref_q}"
            );
        }
    }

    // 3b. Per-process signal `autoMCStats` (`threshold = 1e9` -> every bin creates CellStat):
    // MUST fail closed with EngineError::Unsupported at SharedBackgroundCache & run_signal_grid_typed!
    let c_perproc = write_shape_card(
        &dir,
        "mcs_perproc.txt",
        &shapes,
        "sr_low/sig",
        "1.20",
        &["* autoMCStats 1e9 0 1"],
    );
    let (_, m_perproc) = hep_combine::load(c_perproc.to_str().unwrap(), "125", &hep_combine::quiet)
        .expect("load perproc");
    assert!(!m_perproc.cell_stats.is_empty());
    let err_cache = SharedBackgroundCache::build(&m_perproc, &opts)
        .expect_err("per-process autoMCStats must fail closed");
    assert!(
        matches!(err_cache, EngineError::Unsupported { .. }),
        "expected Unsupported, got {err_cache:?}"
    );
    assert!(
        err_cache.to_string().contains("autoMCStats") && err_cache.to_string().contains("CellStat"),
        "expected actionable message naming autoMCStats/CellStat, got: {err_cache}"
    );
    let sig_len = signal_cell_indices(&m_perproc).len();
    let err_run = run_signal_grid_typed(
        &m_perproc,
        &[SignalPointSpec::from_rates("p", vec![1.0; sig_len])],
        &opts,
    )
    .expect_err("run_signal_grid_typed must refuse per-process autoMCStats");
    assert!(matches!(err_run, EngineError::Unsupported { .. }));

    // Also test empty-base-signal per-process bin (CellStat exists on background cell in a signal bin):
    let mut m_empty_sig_cs = m_perproc.clone();
    {
        let st = m_empty_sig_cs.structure_mut();
        st.cell_stats.retain(|cs| !st.is_signal[cs.cell]);
        assert!(!st.cell_stats.is_empty());
    }
    let err_empty_sig_cs = SharedBackgroundCache::build(&m_empty_sig_cs, &opts)
        .expect_err("per-process background CellStat in signal bin must fail closed");
    assert!(matches!(err_empty_sig_cs, EngineError::Unsupported { .. }));

    // 3c. `autoMCStats` with `include-signal = 1` (`threshold > 0`):
    // MUST fail closed in `load_signal_grid_from_cards` with EngineError::Unsupported!
    let c_incsig = write_shape_card(
        &dir,
        "mcs_incsig.txt",
        &shapes,
        "sr_low/sig",
        "1.20",
        &["* autoMCStats 10 1 1"],
    );
    let (_, m_incsig) = hep_combine::load(c_incsig.to_str().unwrap(), "125", &hep_combine::quiet)
        .expect("load incsig");
    let err_incsig = load_signal_grid_from_cards(&m_incsig, &[&c_incsig], "125")
        .expect_err("include-signal=1 with threshold>0 must fail closed");
    assert!(
        matches!(err_incsig, EngineError::Unsupported { .. }),
        "expected Unsupported for include-signal=1, got {err_incsig:?}"
    );
    assert!(
        err_incsig.to_string().contains("include-signal=1"),
        "expected message naming include-signal=1, got: {err_incsig}"
    );

    // 3d. Vertical shape morphing on signal template (`jes_shape shape 1.0 - - -`):
    // MUST fail closed with EngineError::Unsupported!
    let c_sigmorph = write_shape_card(
        &dir,
        "sig_morph.txt",
        &shapes,
        "sr_low/sig",
        "1.20",
        &["jes_shape shape 1.0 1.0 - -"],
    );
    let (_, m_sigmorph) =
        hep_combine::load(c_sigmorph.to_str().unwrap(), "125", &hep_combine::quiet)
            .expect("load sigmorph");
    let err_morph = SharedBackgroundCache::build(&m_sigmorph, &opts)
        .expect_err("signal template morphs must fail closed");
    assert!(
        matches!(err_morph, EngineError::Unsupported { .. }),
        "expected Unsupported for signal morphs, got {err_morph:?}"
    );
    assert!(
        err_morph.to_string().contains("jes_shape"),
        "expected error naming morph 'jes_shape', got: {err_morph}"
    );

    // 3e. Background-only shape morph (NO morphs on signal template!) MUST remain ACCEPTED!
    let c_bkgmorph = write_shape_card(
        &dir,
        "bkg_morph.txt",
        &shapes,
        "sr_low/sig",
        "1.20",
        &["jes_shape shape - 1.0 - -"],
    );
    let (_, m_bkgmorph) =
        hep_combine::load(c_bkgmorph.to_str().unwrap(), "125", &hep_combine::quiet)
            .expect("load bkgmorph");
    let specs_bkgmorph = load_signal_grid_from_cards(&m_bkgmorph, &[&c_bkgmorph], "125")
        .expect("background-only shape morph must be accepted");
    let res_bkgmorph = run_signal_grid_typed(&m_bkgmorph, &specs_bkgmorph, &opts)
        .expect("background-only shape morph grid must succeed");
    assert!(res_bkgmorph.points[0].converged);

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn rev11_load_signal_grid_from_cards_rateparam_prescale_and_strict_consistency() {
    let dir = scratch_dir("rev11");
    let shapes = quick_demo_shapes_path();
    let opts = SignalGridOptions::default();

    // 4a. Card with fixed signal `rateParam` (`sigscale rateParam sr_low sig 0.5 [0.5,0.5]`):
    // Loading the base card as a grid point of itself MUST reproduce `limits_with(base)` to < 1e-6
    // (NOT 2x wrong from double-applying 0.5!).
    let c_rp_a = write_shape_card(
        &dir,
        "rp_a.txt",
        &shapes,
        "sr_low/sig",
        "1.20",
        &["sigscale rateParam sr_low sig 0.5 [0.5,0.5]"],
    );
    let c_rp_b = write_shape_card(
        &dir,
        "rp_b.txt",
        &shapes,
        "sr_high/sig",
        "1.20",
        &["sigscale rateParam sr_low sig 0.5 [0.5,0.5]"],
    );
    let (_, base_rp) =
        hep_combine::load(c_rp_a.to_str().unwrap(), "125", &hep_combine::quiet).expect("load rp_a");
    let specs_rp = load_signal_grid_from_cards(&base_rp, &[&c_rp_a, &c_rp_b], "125")
        .expect("load_signal_grid_from_cards with signal rateParam");
    let res_rp = run_signal_grid_typed(&base_rp, &specs_rp, &opts).expect("run rp grid");

    for (card_path, got) in [(&c_rp_a, &res_rp.points[0]), (&c_rp_b, &res_rp.points[1])] {
        let (_, cold_m) =
            hep_combine::load(card_path.to_str().unwrap(), "125", &hep_combine::quiet)
                .expect("load cold rp");
        let cold_lim = stats::limits_with(&cold_m, &LimitsOptions::default(), &hep_combine::quiet)
            .expect("cold rp limits");
        let obs_got = got.observed_limit.expect("rp obs lim");
        let obs_ref = cold_lim.observed.expect("cold rp obs lim");
        assert!(
            (obs_got - obs_ref).abs() <= 1e-6 * obs_ref.abs().max(1.0),
            "signal rateParam obs limit mismatch (must NOT double-scale!): grid={obs_got} vs cold={obs_ref}"
        );
        let exp_got = got.expected_limits.expect("rp exp lim");
        for (q, (&got_q, &ref_q)) in exp_got.iter().zip(cold_lim.expected.iter()).enumerate() {
            assert!(
                (got_q - ref_q).abs() <= 1e-6 * ref_q.abs().max(1.0),
                "signal rateParam exp[{q}] mismatch: grid={got_q} vs cold={ref_q}"
            );
        }
    }

    // 4b. Also test pure counting card with signal rateParam via `signal_point_from_model`
    let count_rp_card = "\
imax 2
jmax 1
kmax *
---
bin sr1 sr2
observation 115 62
---
bin sr1 sr1 sr2 sr2
process sig bkg sig bkg
process 0 1 0 1
rate 10 100 8 50
---
lumi lnN 1.03 1.03 1.03 1.03
sigscale rateParam * sig 0.5 [0.5,0.5]
";
    let count_rp_model = parse_model(count_rp_card);
    let self_spec =
        signal_point_from_model("self", &count_rp_model, &count_rp_model, BTreeMap::new())
            .expect("counting signal_point_from_model");
    let count_res =
        run_signal_grid_typed(&count_rp_model, &[self_spec], &opts).expect("count rp grid");
    let count_cold = stats::limits_with(
        &count_rp_model,
        &LimitsOptions::default(),
        &hep_combine::quiet,
    )
    .expect("cold count rp limits");
    let obs_c_got = count_res.points[0].observed_limit.expect("obs");
    let obs_c_ref = count_cold.observed.expect("ref obs");
    assert!(
        (obs_c_got - obs_c_ref).abs() <= 1e-6 * obs_c_ref.abs().max(1.0),
        "counting signal rateParam mismatch: grid={obs_c_got} vs cold={obs_c_ref}"
    );

    // 4c. Point-only signal systematic (`sig_pdf lnN 1.30 - - -`) -> MUST return Err!
    let c_base = write_shape_card(&dir, "base.txt", &shapes, "sr_low/sig", "1.20", &[]);
    let c_ptonly = write_shape_card(
        &dir,
        "ptonly.txt",
        &shapes,
        "sr_high/sig",
        "1.20",
        &["sig_pdf lnN 1.30 - - -"],
    );
    let (_, base_m) =
        hep_combine::load(c_base.to_str().unwrap(), "125", &hep_combine::quiet).expect("load base");
    let err_ptonly = load_signal_grid_from_cards(&base_m, &[&c_ptonly], "125")
        .expect_err("point-only signal systematic must fail");
    assert!(
        err_ptonly.to_string().contains("sig_pdf"),
        "expected error naming 'sig_pdf', got: {err_ptonly}"
    );

    // 4d. Modified background `lnN` kappa (`bkg3_norm 1.05` vs `1.20`) -> MUST return Err!
    let c_bkgdiff = write_shape_card(&dir, "bkgdiff.txt", &shapes, "sr_high/sig", "1.05", &[]);
    let err_bkgdiff = load_signal_grid_from_cards(&base_m, &[&c_bkgdiff], "125")
        .expect_err("modified background lnN kappa must fail");
    assert!(
        err_bkgdiff.to_string().contains("bkg3_norm"),
        "expected error naming 'bkg3_norm', got: {err_bkgdiff}"
    );

    // 4e. Modified observation on a valid counting card (`135` vs `130`) -> MUST return Err naming 'observation'!
    let c_cnt_base = dir.join("cnt_obs_base.txt");
    let c_cnt_obsdiff = dir.join("cnt_obs_diff.txt");
    std::fs::write(
        &c_cnt_base,
        "imax 1\njmax 1\nkmax *\nbin sr\nobservation 130\nbin sr sr\nprocess sig bkg\nprocess 0 1\nrate 20 100\nbnorm lnN - 1.10\n",
    )
    .expect("write cnt_obs_base");
    std::fs::write(
        &c_cnt_obsdiff,
        "imax 1\njmax 1\nkmax *\nbin sr\nobservation 135\nbin sr sr\nprocess sig bkg\nprocess 0 1\nrate 25 100\nbnorm lnN - 1.10\n",
    )
    .expect("write cnt_obs_diff");
    let (_, cnt_obs_base_m) =
        hep_combine::load(c_cnt_base.to_str().unwrap(), "125", &hep_combine::quiet)
            .expect("load cnt_obs_base");
    let err_obsdiff = load_signal_grid_from_cards(&cnt_obs_base_m, &[&c_cnt_obsdiff], "125")
        .expect_err("modified observation must fail");
    assert!(
        err_obsdiff.to_string().contains("observation"),
        "expected error naming 'observation', got: {err_obsdiff}"
    );

    // 4f. Modified background rate on a valid counting card (`110` vs `100`) -> MUST return Err naming 'background rate'!
    let c_cnt_bkgrate = dir.join("cnt_bkgrate_diff.txt");
    std::fs::write(
        &c_cnt_bkgrate,
        "imax 1\njmax 1\nkmax *\nbin sr\nobservation 130\nbin sr sr\nprocess sig bkg\nprocess 0 1\nrate 25 110\nbnorm lnN - 1.10\n",
    )
    .expect("write cnt_bkgrate_diff");
    let err_bkgrate = load_signal_grid_from_cards(&cnt_obs_base_m, &[&c_cnt_bkgrate], "125")
        .expect_err("modified background rate must fail");
    assert!(
        err_bkgrate.to_string().contains("background rate"),
        "expected error naming 'background rate', got: {err_bkgrate}"
    );

    let _ = std::fs::remove_dir_all(&dir);
}

// ============================================================================
// 4. REV-14: Tangent continuation local-branch hysteresis (double-well + deficit)
// ============================================================================

fn double_well_model(tilt: f64) -> Model {
    let card = format!(
        "\
imax 2
jmax 1
kmax *
bin          cr      sr
observation  80      150
bin          cr      cr      sr      sr
process      sig     bkg     sig     bkg
process      0       1       0       1
rate         0.001   50      20      100
theta param 0 1
kcr rateParam cr bkg (1+{tilt}*@0+0.5*@0*@0) theta
ksr rateParam sr bkg (exp(0.2624*@0)) theta
"
    );
    let mut m = parse_model(&card);
    let r = m.primary_poi();
    m.bounds[r] = (0.0, 5.0);
    m
}

fn brute_profile_1d_theta(m: &Model, r: f64) -> (f64, f64) {
    let ri = m.primary_poi();
    let ti = m.index("theta").unwrap();
    let f = |t: f64| {
        let mut p = m.initial.clone();
        p[ri] = r;
        p[ti] = t;
        m.nll(&p)
    };
    let n = 4001;
    let grid: Vec<f64> = (0..n)
        .map(|i| -5.0 + 10.0 * i as f64 / (n - 1) as f64)
        .collect();
    let vals: Vec<f64> = grid.iter().map(|&t| f(t)).collect();
    let mut best = (f64::INFINITY, 0.0);
    for i in 1..(n - 1) {
        if vals[i] <= vals[i - 1] && vals[i] <= vals[i + 1] {
            let (mut a, mut b) = (grid[i - 1], grid[i + 1]);
            let g = 0.618_033_988_749_894_9;
            for _ in 0..80 {
                let c = b - g * (b - a);
                let d = a + g * (b - a);
                if f(c) < f(d) {
                    b = d;
                } else {
                    a = c;
                }
            }
            let t = 0.5 * (a + b);
            let v = f(t);
            if v < best.0 {
                best = (v, t);
            }
        }
    }
    best
}

#[test]
fn rev14_tangent_continuation_double_well_all_three_tilts_and_anchor_invariance() {
    for tilt in [0.03_f64, -0.03, 0.0] {
        let m = double_well_model(tilt);
        let opts = MultiDimOptions::default()
            .with_algo(MultiDimAlgo::Grid)
            .with_parameters(vec!["r".into()])
            .with_points(51)
            .with_align_edges(true)
            .with_track_parameters(vec!["theta".into()]);
        let tan = multi_dim_fit_tangent(&m, &opts, &hep_combine::quiet).expect("tangent scan");
        assert!(tan.stats.envelope_checked, "envelope_checked must be true");
        assert!(tan.stats.cold_probes >= 2, "must run cold probes");
        assert!(
            tan.stats.envelope_replacements > 0,
            "tilt {tilt}: expected envelope replacements on double-well branch switch, got {:?}",
            tan.stats
        );

        let mut max_err = 0.0_f64;
        for tp in tan.result.points.iter().skip(1) {
            assert!(
                tp.converged,
                "tilt {tilt} r={:?} did not converge",
                tp.poi_values
            );
            let (bn, _) = brute_profile_1d_theta(&m, tp.poi_values[0]);
            let err = (tp.nll - bn).abs();
            max_err = max_err.max(err);
        }
        assert!(
            max_err < 1e-6,
            "REV-14 tilt {tilt}: max |tangent NLL - brute NLL| = {max_err:.3e} >= 1e-6 (stats={:?})",
            tan.stats
        );

        // For tilt = -0.03, the second well is globally deeper than the initial fit's local minimum:
        // tangent scan must re-anchor and emit the existing "deeper minimum found" warning!
        if tilt < 0.0 {
            assert!(
                tan.result
                    .warnings
                    .iter()
                    .any(|w| w.contains("deeper minimum found")),
                "tilt -0.03 must re-anchor and emit 'deeper minimum found' warning, got: {:?}",
                tan.result.warnings
            );
        }
    }

    // Anchor-independence hysteresis test (same likelihood, opposite starting anchors)
    let m_a = double_well_model(0.03);
    let mut m_b = m_a.clone();
    let k_r = m_b.primary_poi();
    let k_t = m_b.index("theta").unwrap();
    m_b.initial[k_r] = 3.7;
    m_b.initial[k_t] = -1.0;

    let opts = MultiDimOptions::default()
        .with_algo(MultiDimAlgo::Grid)
        .with_parameters(vec!["r".into()])
        .with_points(51)
        .with_align_edges(true);
    let tan_a = multi_dim_fit_tangent(&m_a, &opts, &hep_combine::quiet).expect("anchor A");
    let tan_b = multi_dim_fit_tangent(&m_b, &opts, &hep_combine::quiet).expect("anchor B");
    let mut worst_ab = 0.0_f64;
    for (pa, pb) in tan_a.result.points.iter().zip(&tan_b.result.points).skip(1) {
        worst_ab = worst_ab.max((pa.nll - pb.nll).abs());
    }
    assert!(
        worst_ab < 1e-6,
        "REV-14 anchor hysteresis loop detected: max |NLL(A) - NLL(B)| = {worst_ab:.3e}"
    );
}

#[test]
fn rev14_tangent_continuation_rich_4ch_deficit_matches_standard_and_keeps_smooth_speed() {
    let card_txt = "\
imax 4
jmax 2
kmax *
bin          sr1      sr2      sr3      cr1
observation  95       140      72       210
bin          sr1      sr1      sr1      sr2      sr2      sr2      sr3      sr3      sr3      cr1      cr1      cr1
process      sig      bkgA     bkgB     sig      bkgA     bkgB     sig      bkgA     bkgB     sig      bkgA     bkgB
process      0        1        2        0        1        2        0        1        2        0        1        2
rate         18       45       25       26       75       32       12       38       20       2        140      65
lumi   lnN   1.025    1.025    1.025    1.025    1.025    1.025    1.025    1.025    1.025    1.025    1.025    1.025
jes    lnN   0.94/1.07 0.96/1.05 -      0.92/1.09 0.95/1.06 -      0.93/1.08 0.96/1.05 -      -        0.97/1.04 1.03
btag   lnN   1.04     0.97/1.04 0.92/1.09 1.05   0.98/1.03 0.91/1.10 1.03    0.97/1.04 0.93/1.08 -     1.02      0.94/1.07
big    lnN   -        0.5/2.5  -        -        0.6/2.0  -        -        0.55/2.2 -        -        -         -
sh_nuis lnN  1.01     1.02     -        1.01     1.02     -        1.01     1.02     -        -        1.01      -
gam    gmN 12 -       -        2.0      -        -        2.6      -        -        1.6      -        -         5.4
free   lnU   -        -        -        -        -        -        -        -        -        -        1.5       -
alpha  rateParam * bkgA 1.0 [0.3,3.0]
beta   rateParam sr2 bkgB (0.9+0.15*exp(0.25*@0)) alpha
alpha  param 1.0 0.25
";
    let mut base = parse_model(card_txt);
    let sh_idx = base.index("sh_nuis").unwrap();
    base.structure_mut().templates = vec![Template {
        cells: vec![1, 4, 7, 10],
        h0: vec![45.0, 75.0, 38.0, 140.0],
        morphs: vec![Morph {
            name: "sh_nuis".into(),
            param: sh_idx,
            scale: 1.0,
            region: 1.0,
            diff: vec![9.5, -7.5, 6.0, -8.0],
            sum: vec![4.6, 3.4, -2.5, 5.7],
        }],
        mode: TemplateMode::Density,
        log: false,
        integral: 298.0,
        err: vec![0.0; 4],
    }];
    for &c in &[1usize, 4, 7, 10] {
        base.structure_mut().rate[c] = 298.0;
    }
    base.bb = vec![true; 4];
    for i in 0..base.cells.len() {
        let is_sig = base.is_signal[i];
        base.structure_mut().rel_err[i] = if is_sig { 0.04 } else { 0.10 };
    }
    base.mc_stat_model = McStatModel::GammaBbLite;

    // Deficit data (SO-01 Evidence C: previously +0.405 NLL excess at r = 4.70!)
    let mut m_def = base.with_data(Some(vec![60.0, 80.0, 45.0, 120.0]), None, None);
    let k_r = m_def.primary_poi();
    m_def.bounds[k_r] = (0.0, 6.0);

    let opts = MultiDimOptions::default()
        .with_algo(MultiDimAlgo::Grid)
        .with_parameters(vec!["r".into()])
        .with_points(61)
        .with_align_edges(true);
    let std_res = multi_dim_fit(&m_def, &opts, &hep_combine::quiet).expect("std deficit");
    let tan_res = multi_dim_fit_tangent(&m_def, &opts, &hep_combine::quiet).expect("tan deficit");
    assert!(tan_res.stats.envelope_checked);

    let mut worst_diff = 0.0_f64;
    for (sp, tp) in std_res.points.iter().zip(&tan_res.result.points).skip(1) {
        assert!(tp.converged);
        worst_diff = worst_diff.max((tp.nll - sp.nll).abs());
    }
    assert!(
        worst_diff < 1e-8,
        "REV-14 rich 4ch deficit max |tangent - standard| = {worst_diff:.3e} >= 1e-8"
    );

    // Smooth unimodal nominal dataset: zero envelope replacements, low per-point march evals!
    let mut m_nom = base;
    m_nom.bounds[k_r] = (0.0, 6.0);
    let tan_nom = multi_dim_fit_tangent(&m_nom, &opts, &hep_combine::quiet).expect("tan nominal");
    assert!(tan_nom.stats.envelope_checked);
    assert_eq!(
        tan_nom.stats.envelope_replacements, 0,
        "smooth unimodal profile should require 0 envelope replacements"
    );
    assert!(
        tan_nom.stats.mean_evals_per_point <= 4.5,
        "smooth unimodal tangent march should stay ~3-4 evals/pt, got {:.2}",
        tan_nom.stats.mean_evals_per_point
    );
}

// ============================================================================
// 5. REV-19: Scale-invariant EDM stationarity in `fit::minimize` and `lbfgs`
// ============================================================================

fn counting_scaled_card(s0: f64) -> String {
    format!(
        "\
imax 1
jmax 1
kmax *
bin          sr
observation  130
bin          sr      sr
process      sig     bkg
process      0       1
rate         {s0:e}  100
bnorm lnN    -       1.10
"
    )
}

#[test]
fn rev19_scale_invariance_minimize_impacts_and_scan_across_s0_sweep() {
    // 5a. Scale sweep s0 in {1.0, 1e-2, 1e-4, 1e-6, 1e-7, 1e-8}:
    // True minimum is signal yield r * s0 = 30.000 for EVERY s0.
    for s0 in [1.0, 1e-2, 1e-4, 1e-6, 1e-7, 1e-8] {
        let mut model = parse_model(&counting_scaled_card(s0));
        let k_r = model.primary_poi();
        model.bounds[k_r] = (0.0, 400.0 / s0);

        let min = minimize(&model, &[], None, None).expect("fit::minimize");
        let yield_min = min.point[k_r] * s0;
        assert!(
            min.converged,
            "s0={s0:e}: minimize must converge cleanly after curvature scaling (got yield={yield_min})"
        );
        assert!(
            (yield_min - 30.0).abs() < 1e-3,
            "REV-19 s0={s0:e}: minimize recovered wrong yield {yield_min:.6} (expected 30.000; must NEVER stop at 0 with converged=true!)"
        );

        let fr = fit(&model, &[], None, &hep_combine::quiet).expect("fit::fit");
        let yield_fr = fr.point[k_r] * s0;
        eprintln!(
            "[REV-19] s0={s0:e}: min_yield={yield_min:.8} (conv={}, evals={}) | fit_yield={yield_fr:.8} (conv={}, edm={:.3e}) | dNLL={:.3e}",
            min.converged,
            min.evaluations,
            fr.converged,
            fr.edm,
            (min.nll - fr.nll).abs()
        );
        assert!(fr.converged, "s0={s0:e}: fit::fit did not converge");
        assert!(
            (yield_fr - 30.0).abs() < 1e-3,
            "s0={s0:e}: fit::fit yield={yield_fr:.8} (expected 30.0)"
        );
        assert!(
            (min.nll - fr.nll).abs() < 1e-6,
            "REV-19 s0={s0:e}: minimize NLL {} vs fit NLL {}",
            min.nll,
            fr.nll
        );
    }

    // 5b. End-to-end impacts & conditional grid scan at s0 = 1e-7 vs s0 = 1.0
    let mut m_ref = parse_model(&counting_scaled_card(1.0));
    let k_r_ref = m_ref.primary_poi();
    m_ref.bounds[k_r_ref] = (0.0, 400.0);
    let imp_ref = impacts_for_poi(
        &m_ref,
        "r",
        None,
        &[],
        None,
        ImpactApprox::Profile,
        &hep_combine::quiet,
    )
    .expect("impacts s0=1");

    let s0 = 1e-7;
    let mut m_scaled = parse_model(&counting_scaled_card(s0));
    let k_r_s = m_scaled.primary_poi();
    m_scaled.bounds[k_r_s] = (0.0, 400.0 / s0);
    let imp_scaled = impacts_for_poi(
        &m_scaled,
        "r",
        None,
        &[],
        None,
        ImpactApprox::Profile,
        &hep_combine::quiet,
    )
    .expect("impacts s0=1e-7");

    let dr_lo_ref = imp_ref.params[0].r[0] - imp_ref.params[0].r[1];
    let dr_hi_ref = imp_ref.params[0].r[2] - imp_ref.params[0].r[1];
    let dr_lo_s = (imp_scaled.params[0].r[0] - imp_scaled.params[0].r[1]) * s0;
    let dr_hi_s = (imp_scaled.params[0].r[2] - imp_scaled.params[0].r[1]) * s0;
    assert!(
        (dr_lo_s - dr_lo_ref).abs() < 1e-4 && (dr_hi_s - dr_hi_ref).abs() < 1e-4,
        "REV-19 impacts s0=1e-7 mismatch: [{dr_lo_s}, {dr_hi_s}] vs ref [{dr_lo_ref}, {dr_hi_ref}]"
    );

    // 1D grid scan of bnorm with badly scaled r profiled
    let mut m_scan = m_scaled.clone();
    let k_b = m_scan.index("bnorm").unwrap();
    m_scan.bounds[k_b] = (-2.0, 2.0);
    m_scan.redefine_pois(vec![k_b]).expect("redefine poi");
    let scan_opts = MultiDimOptions::default()
        .with_algo(MultiDimAlgo::Grid)
        .with_parameters(vec!["bnorm".into()])
        .with_points(9)
        .with_align_edges(true)
        .with_track_parameters(vec!["r".into()]);
    let scan = multi_dim_fit(&m_scan, &scan_opts, &hep_combine::quiet).expect("scan s0=1e-7");
    for p in scan.points.iter().skip(1) {
        assert!(p.converged);
        let t = p.poi_values[0];
        let y_got = p
            .tracked_params
            .iter()
            .find(|(n, _)| n == "r")
            .expect("tracked r")
            .1
            * s0;
        let y_true = (130.0 - 100.0 * 1.1_f64.powf(t)).max(0.0);
        let mut pt_true = m_scan.initial.clone();
        pt_true[m_scan.index("bnorm").unwrap()] = t;
        pt_true[m_scan.index("r").unwrap()] = y_true / s0;
        let nll_err = (p.nll - m_scan.nll(&pt_true)).abs();
        assert!(
            nll_err < 1e-6 && (y_got - y_true).abs() < 1e-3,
            "REV-19 scan s0=1e-7 at bnorm={t}: yield={y_got:.4} (true {y_true:.4}), nll_err={nll_err:.3e}"
        );
    }
}
