//! Wave 2 verification tests for `PERF-05`, `TOY-14`, and `TOY-11`:
//! - Per-toy minimisation reduction + bound-override elimination of `Model::clone()` (`src/toys/test_stats.rs`)
//! - Hoisted BB-lite toy generation + warm-started `HybridNew` / `FeldmanCousins` (`src/toys/mod.rs`, `hybrid_new.rs`, `feldman_cousins.rs`)
//! - Parallel two-phase 1D & 2D `MultiDimFit` continuation grid scans (`src/multidim.rs`)

use std::path::Path;

use hep_combine::datacard::parse;
use hep_combine::fit::{fit, Rng};
use hep_combine::model::{McStatModel, Model};
use hep_combine::multidim::{multi_dim_fit, MultiDimAlgo, MultiDimOptions};
use hep_combine::stats;
use hep_combine::toys::{
    eval_hypo_test, evaluate_test_stat, evaluate_test_stat_multi_poi, feldman_cousins_1d,
    feldman_cousins_1d_crn, feldman_cousins_2d, generate_toys, hybrid_new_limit,
    hybrid_new_limit_crn, hybrid_new_significance, FeldmanCousinsOptions, HybridNewOptions,
    TestStatKind, ToyMode,
};
use hep_combine::{load, quiet};

fn load_quick_demo() -> Model {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("examples/quick_demo/card.txt");
    let (_, model) =
        load(path.to_str().expect("utf8 path"), "120", &quiet).expect("load quick_demo");
    model
}

fn build_multi_nuisance_bb_model(mc_model: McStatModel) -> Model {
    let card_txt = "\
imax 3
jmax 2
kmax *
shapes * * multi_nuis_bb.root $CHANNEL/$PROCESS
bin b1 b2 b3
observation 28 54 19
bin b1 b1 b1 b2 b2 b2 b3 b3 b3
process sig bkg1 bkg2 sig bkg1 bkg2 sig bkg1 bkg2
process 0 1 2 0 1 2 0 1 2
rate 8.0 15.0 6.0 14.0 30.0 12.0 4.0 10.0 5.0
lumi lnN 1.05 1.02 - 1.05 1.02 - 1.05 1.02 -
asym lnN 0.90/1.14 - 1.08 0.92/1.12 - 1.08 0.95/1.10 - 1.08
cr_stat gmN 25 - 0.60 - - 1.20 - - 0.40 -
b2_norm rateParam b2 bkg2 1.0 [0.3,2.5]
b2_norm param 1.0 -0.15/+0.22
* autoMCStats 0 1 1
";
    let card = parse("multi_nuis_bb.txt", card_txt).expect("parse multi-nuisance card");
    let errs = [0.9, 1.8, 0.8, 1.2, 2.4, 1.3, 0.6, 1.4, 0.7];
    let mc_err: Vec<(f64, f64)> = card
        .rates
        .iter()
        .zip(errs)
        .map(|(&rate, err)| (rate, err))
        .collect();
    let mut model = Model::new(&card, Some(&mc_err)).expect("build multi-nuisance BB model");
    model.mc_stat_model = mc_model;
    assert!(
        model.bb.iter().all(|&active| active),
        "expected all 3 bins to have active BB-lite"
    );
    model
}

fn build_two_poi_unimodal_model() -> Model {
    let card_txt = "\
imax 2
jmax 2
kmax 2
bin ch1 ch2
observation 48 64
bin ch1 ch1 ch1 ch2 ch2 ch2
process sig1 sig2 bkg sig1 sig2 bkg
process -1 0 1 -1 0 1
rate 15.0 5.0 25.0 6.0 18.0 35.0
lumi lnN 1.04 1.04 1.02 1.04 1.04 1.02
bkg_sys lnN - - 1.10 - - 1.08
r1 rateParam * sig1 1.0 [0.0,3.0]
r2 rateParam * sig2 1.0 [0.0,3.0]
";
    let card = parse("two_poi.txt", card_txt).expect("parse 2-POI card");
    let mut m = Model::new(&card, None).expect("build 2-POI model");
    let r_idx = m.index("r").unwrap();
    let r1_idx = m.index("r1").unwrap();
    let r2_idx = m.index("r2").unwrap();
    m.initial[r_idx] = 1.0;
    m.constant.push(r_idx);
    m.redefine_pois(vec![r1_idx, r2_idx]).expect("2 POIs");
    m
}

fn build_bimodal_1d_model() -> Model {
    let card_txt = "\
imax 1
jmax 1
kmax 1
bin ch1
observation 116
bin ch1 ch1
process sig bkg
process 0 1
rate 25.0 100.0
a extArg 2.0 [-4,4]
shift rateParam ch1 bkg (1.0+0.08*@0) a
well constr (a*a-4.0) a 1.5
";
    let card = parse("bimodal_1d.txt", card_txt).expect("parse bimodal 1D");
    let mut m = Model::new(&card, None).expect("build bimodal 1D");
    let r_idx = m.index("r").unwrap();
    let a_idx = m.index("a").unwrap();
    m.initial[r_idx] = 0.0;
    m.initial[a_idx] = 2.0;
    m.bounds[r_idx] = (0.0, 6.0);
    m
}

fn build_bimodal_2d_model() -> Model {
    let card_txt = "\
imax 1
jmax 2
kmax 1
bin ch1
observation 116
bin ch1 ch1 ch1
process sig1 sig2 bkg
process -1 0 1
rate 20.0 10.0 100.0
r1 rateParam ch1 sig1 0.0 [0,5]
r2 rateParam ch1 sig2 0.0 [0,5]
a extArg 2.0 [-4,4]
shift rateParam ch1 bkg (1.0+0.08*@0) a
well constr (a*a-4.0) a 1.5
";
    let card = parse("bimodal_2d.txt", card_txt).expect("parse bimodal 2D");
    let mut m = Model::new(&card, None).expect("build bimodal 2D");
    let r_idx = m.index("r").unwrap();
    let r1_idx = m.index("r1").unwrap();
    let r2_idx = m.index("r2").unwrap();
    let a_idx = m.index("a").unwrap();
    m.initial[r_idx] = 1.0;
    m.constant.push(r_idx);
    m.redefine_pois(vec![r1_idx, r2_idx]).expect("2 POIs");
    m.initial[r1_idx] = 0.0;
    m.initial[r2_idx] = 0.0;
    m.initial[a_idx] = 2.0;
    m
}

/// Independent oracle using full Newton `fit::fit` to verify `test_stats` values.
fn oracle_test_stat(model: &Model, kind: TestStatKind, mu: f64) -> f64 {
    let poi_idx = model.primary_poi();
    let poi_name = model.names[poi_idx].clone();
    match kind {
        TestStatKind::Lep => {
            let p0 = model.nominal(0.0);
            let pmu = model.nominal(mu);
            2.0 * (model.nll_prefit(&p0) - model.nll_prefit(&pmu))
        }
        TestStatKind::Tev => {
            let f0 = fit(model, &[(poi_name.clone(), 0.0)], None, &quiet).expect("oracle TEV 0");
            let fmu = fit(model, &[(poi_name, mu)], None, &quiet).expect("oracle TEV mu");
            2.0 * (f0.nll - fmu.nll)
        }
        TestStatKind::Lhc => {
            let mut m = model.clone();
            let (lo, hi) = m.bounds[poi_idx];
            m.bounds[poi_idx] = (
                lo.max(0.0),
                if hi < mu {
                    (mu * 2.0).max(mu + 1.0)
                } else {
                    hi
                },
            );
            let f_best = fit(&m, &[], None, &quiet).expect("oracle LHC best");
            if f_best.point[poi_idx] > mu + 1e-12 {
                return 0.0;
            }
            let f_mu =
                fit(&m, &[(poi_name, mu)], Some(&f_best.point), &quiet).expect("oracle LHC mu");
            (2.0 * (f_mu.nll - f_best.nll)).max(0.0)
        }
        TestStatKind::LhcFc => {
            let mut m = model.clone();
            let (lo, _) = m.bounds[poi_idx];
            m.bounds[poi_idx].0 = if lo < 0.0 { lo } else { 0.0 };
            let f_best = fit(&m, &[], None, &quiet).expect("oracle LHCFC best");
            let f_mu =
                fit(&m, &[(poi_name, mu)], Some(&f_best.point), &quiet).expect("oracle LHCFC mu");
            let q = (2.0 * (f_mu.nll - f_best.nll)).max(0.0);
            if f_best.point[poi_idx] > mu + 1e-12 {
                -q
            } else {
                q
            }
        }
        TestStatKind::Profile => {
            let mut m = model.clone();
            let (lo, hi) = m.bounds[poi_idx];
            m.bounds[poi_idx] = (
                lo.min(mu),
                if hi < mu {
                    (mu * 2.0).max(mu + 1.0)
                } else {
                    hi
                },
            );
            let f_best = fit(&m, &[], None, &quiet).expect("oracle Profile best");
            let f_mu =
                fit(&m, &[(poi_name, mu)], Some(&f_best.point), &quiet).expect("oracle Profile mu");
            (2.0 * (f_mu.nll - f_best.nll)).max(0.0)
        }
        TestStatKind::Mlz => {
            let f_best = fit(model, &[], None, &quiet).expect("oracle MLZ best");
            if f_best.point[poi_idx] <= 0.0 {
                return 0.0;
            }
            let f0 =
                fit(model, &[(poi_name, 0.0)], Some(&f_best.point), &quiet).expect("oracle MLZ 0");
            (2.0 * (f0.nll - f_best.nll)).max(0.0)
        }
    }
}

#[test]
fn perf05_test_stats_match_oracle_on_quick_demo_and_multi_nuisance_cards() {
    let quick = load_quick_demo();
    let multi = build_multi_nuisance_bb_model(McStatModel::GaussianBbLite);
    let mut neg_bound = multi.clone();
    let poi_idx = neg_bound.primary_poi();
    neg_bound.bounds[poi_idx] = (-0.5, 5.0);

    let kinds = [
        TestStatKind::Lhc,
        TestStatKind::LhcFc,
        TestStatKind::Profile,
        TestStatKind::Lep,
        TestStatKind::Tev,
        TestStatKind::Mlz,
    ];

    for (label, model, mus) in [
        ("quick_demo", &quick, vec![0.0, 0.5, 1.0, 2.0]),
        ("multi_nuis_bb", &multi, vec![0.0, 0.4, 1.0, 2.5]),
        (
            "multi_nuis_neg_bound",
            &neg_bound,
            vec![-0.2, 0.0, 0.8, 2.0],
        ),
    ] {
        for &kind in &kinds {
            for &mu in &mus {
                if mu < 0.0 && matches!(kind, TestStatKind::Lhc | TestStatKind::Mlz) {
                    continue;
                }
                let got = evaluate_test_stat(model, kind, mu)
                    .unwrap_or_else(|e| panic!("{label} {} mu={mu}: {e}", kind.as_str()));
                let want = oracle_test_stat(model, kind, mu);
                assert!(
                    (got - want).abs() < 1e-4,
                    "{label} {} mu={mu}: got={got:.8}, oracle={want:.8}",
                    kind.as_str()
                );
            }
        }
    }

    // Also verify 2D multi-POI profile test stat against full Newton fit oracle.
    let two_poi = build_two_poi_unimodal_model();
    let f_best = fit(&two_poi, &[], None, &quiet).expect("2-POI global fit");
    for &(r1, r2) in &[(0.5, 0.5), (1.0, 1.0), (1.8, 1.2)] {
        let pts = vec![("r1".to_string(), r1), ("r2".to_string(), r2)];
        let got = evaluate_test_stat_multi_poi(&two_poi, &pts).expect("multi-POI test stat");
        let f_cond = fit(&two_poi, &pts, Some(&f_best.point), &quiet).expect("2-POI cond fit");
        let want = (2.0 * (f_cond.nll - f_best.nll)).max(0.0);
        assert!(
            (got - want).abs() < 1e-4,
            "multi-POI ({r1}, {r2}): got={got:.8}, oracle={want:.8}"
        );
    }
}

#[test]
fn toy14_hoisted_bb_lite_toy_generator_matches_sample_gobs_distribution() {
    for mc_model in [McStatModel::GaussianBbLite, McStatModel::GammaBbLite] {
        let model = build_multi_nuisance_bb_model(mc_model);
        let r_gen = 1.0;
        let poi_name = model.names[model.primary_poi()].clone();
        let cond = fit(&model, &[(poi_name, r_gen)], None, &quiet).expect("conditional fit");
        let (exp_counts, x_hat) = model.expected(&cond.point);

        let n_toys = 2_000usize;
        let toys =
            generate_toys(&model, n_toys, r_gen, ToyMode::Frequentist, 20261209).expect("toys");
        assert_eq!(toys.len(), n_toys);

        // 1. Direct per-toy RNG fidelity check against `Model::sample_gobs_for_toy` on first 20 toys.
        for toy in toys.iter().take(20) {
            let mut rng = Rng::new(toy.seed);
            for (j, &mu_j) in exp_counts.iter().enumerate() {
                if !model.channel_mask[j] {
                    let n_ref = rng.poisson(mu_j.max(0.0));
                    // Expected counts agree to optimizer precision (~1e-7), so almost every draw matches.
                    assert!(
                        (toy.n_obs[j] - n_ref).abs() <= 1.0,
                        "n_obs divergence on toy {} bin {j}: got={}, ref={}",
                        toy.index,
                        toy.n_obs[j],
                        n_ref
                    );
                }
            }
            let (ref_gobs, ref_bb_gobs) = model.sample_gobs_for_toy(&cond.point, &mut rng);
            // If Poisson consumption matched identically, gobs and bb_gobs agree to optimizer tol!
            let max_gobs_diff = toy
                .gobs
                .iter()
                .zip(&ref_gobs)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f64, f64::max);
            let max_bb_diff = toy
                .bb_gobs
                .iter()
                .zip(&ref_bb_gobs)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f64, f64::max);
            // Guard against the extremely rare case where a 1e-8 shift in Poisson lambda crosses an
            // integer boundary and changes the RNG stream; when n_obs matches, gobs & bb_gobs must match tightly.
            let n_obs_identical = toy.n_obs.iter().enumerate().all(|(j, &v)| {
                let mut r_check = Rng::new(toy.seed);
                let mut val = model.n_obs[j];
                for (jj, &mu_jj) in exp_counts.iter().enumerate() {
                    if !model.channel_mask[jj] {
                        let d = r_check.poisson(mu_jj.max(0.0));
                        if jj == j {
                            val = d;
                        }
                    }
                }
                (v - val).abs() == 0.0
            });
            if n_obs_identical {
                assert!(
                    max_gobs_diff < 1e-4,
                    "{mc_model:?} toy {}: gobs diff {max_gobs_diff}",
                    toy.index
                );
                assert!(
                    max_bb_diff < 1e-4,
                    "{mc_model:?} toy {}: bb_gobs diff {max_bb_diff}",
                    toy.index
                );
            }
        }

        // 2. Empirical distribution check across all 2,000 toys: bb_gobs ~ N(x_hat[j], 1.0)
        let nf = n_toys as f64;
        for (j, &xh) in x_hat.iter().enumerate() {
            if model.bb[j] && model.bb_frozen[j].is_none() {
                let mean = toys.iter().map(|t| t.bb_gobs[j]).sum::<f64>() / nf;
                let var = toys
                    .iter()
                    .map(|t| (t.bb_gobs[j] - mean).powi(2))
                    .sum::<f64>()
                    / (nf - 1.0);
                let se_mean = (1.0 / nf).sqrt();
                assert!(
                    (mean - xh).abs() < 4.5 * se_mean,
                    "{mc_model:?} bin {j}: bb_gobs mean {mean:.4} vs x_hat {xh:.4}"
                );
                assert!(
                    (var - 1.0).abs() < 0.15,
                    "{mc_model:?} bin {j}: bb_gobs var {var:.4} expected ~1.0"
                );
            }
        }

        // 3. Empirical Poisson count mean matches expected counts
        for (j, &mu_j) in exp_counts.iter().enumerate() {
            let mean_n = toys.iter().map(|t| t.n_obs[j]).sum::<f64>() / nf;
            let se = (mu_j / nf).sqrt();
            assert!(
                (mean_n - mu_j).abs() < 4.5 * se.max(1e-3),
                "{mc_model:?} bin {j}: n_obs mean {mean_n:.3} vs expected {mu_j:.3}"
            );
        }
    }
}

#[test]
fn toy14_hybrid_new_and_feldman_cousins_accuracy_and_determinism() {
    let quick = load_quick_demo();
    let asym = stats::limits(&quick, 0.95, false, true, &quiet).expect("asymptotic limits");
    let r_asym = asym.observed.expect("observed asymptotic limit");

    // 1. Single-point HybridNew determinism and sanity.
    let single_opts = HybridNewOptions::lhc_limits()
        .with_toys_per_point(120)
        .with_seed(77711);
    let pt1 = eval_hypo_test(&quick, r_asym, &single_opts).expect("eval_hypo_test 1");
    let pt2 = eval_hypo_test(&quick, r_asym, &single_opts).expect("eval_hypo_test 2");
    assert_eq!(pt1, pt2, "eval_hypo_test must be bit-deterministic");
    assert!(
        pt1.cls.is_finite() && pt1.cls > 0.0 && pt1.cls < 0.25,
        "CLs near asymptotic 95% limit should be near 0.05, got {:.4}",
        pt1.cls
    );

    // 2. Full HybridNew limit search (reusing hoisted B-only state & nearest-r warm-start cache)
    //    with expected quantiles.
    let lim_opts = HybridNewOptions::lhc_limits()
        .with_toys_per_point(150)
        .with_seed(77722)
        .with_r_rel_acc(0.08)
        .with_cls_acc(0.02)
        .with_expected_quantiles(vec![0.16, 0.5, 0.84]);
    let res = hybrid_new_limit(&quick, &lim_opts, &quiet).expect("hybrid_new_limit");
    assert!(
        res.observed.is_finite() && (res.observed - r_asym).abs() / r_asym < 0.25,
        "HybridNew observed {:.4} should track asymptotic {:.4}",
        res.observed,
        r_asym
    );
    assert_eq!(res.expected.len(), 3);
    assert!(
        res.expected[0].1 <= res.expected[1].1 + 1e-6
            && res.expected[1].1 <= res.expected[2].1 + 1e-6,
        "expected quantiles must be ordered: {:?}",
        res.expected
    );

    // 3. CRN HybridNew limit search matches standard within MC precision.
    let crn_opts = lim_opts
        .clone()
        .with_crn(true)
        .with_expected_quantiles(Vec::new());
    let res_crn = hybrid_new_limit_crn(&quick, &crn_opts, &quiet).expect("hybrid_new_limit_crn");
    let comb_err = res
        .observed_err
        .hypot(res_crn.observed_err)
        .max(0.05 * r_asym);
    assert!(
        (res.observed - res_crn.observed).abs() < 4.0 * comb_err,
        "HybridNew ({:.4} +/- {:.4}) vs CRN ({:.4} +/- {:.4})",
        res.observed,
        res.observed_err,
        res_crn.observed,
        res_crn.observed_err
    );

    // 4. HybridNew significance.
    let sig_opts = HybridNewOptions::lhc_significance()
        .with_toys_per_point(100)
        .with_seed(77733);
    let sig = hybrid_new_significance(&quick, &sig_opts).expect("hybrid_new_significance");
    assert!(sig.q0_obs.is_finite() && sig.q0_obs >= 0.0);
    assert!(sig.p_value.is_finite() && (0.0..=1.0).contains(&sig.p_value));

    // 5. Feldman-Cousins 1D (standard & CRN) and 2D with warm-started states.
    let fc_opts = FeldmanCousinsOptions {
        cl: 0.90,
        toys_per_point: 120,
        toy_mode: ToyMode::Frequentist,
        seed: 77744,
        points: 11,
        r_min: 0.0,
        r_max: 2.5,
        ..FeldmanCousinsOptions::default()
    };
    let fc1 = feldman_cousins_1d(&quick, &fc_opts, &quiet).expect("fc 1d");
    let fc1_crn = feldman_cousins_1d_crn(&quick, &fc_opts, &quiet).expect("fc 1d crn");
    assert!(fc1.converged && fc1.lower < fc1.upper);
    assert!(fc1_crn.converged && fc1_crn.lower < fc1_crn.upper);
    assert!(
        (fc1.upper - fc1_crn.upper).abs() < 0.35,
        "FC 1D upper {:.4} vs CRN {:.4}",
        fc1.upper,
        fc1_crn.upper
    );

    let two_poi = build_two_poi_unimodal_model();
    let fc2_opts = FeldmanCousinsOptions {
        cl: 0.90,
        toys_per_point: 40,
        toy_mode: ToyMode::Frequentist,
        seed: 77755,
        ..FeldmanCousinsOptions::default()
    };
    let fc2 = feldman_cousins_2d(
        &two_poi,
        ("r1", &[0.5, 1.2]),
        ("r2", &[0.5, 1.2]),
        &fc2_opts,
    )
    .expect("fc 2d");
    assert_eq!(fc2.len(), 4);
    assert!(fc2.iter().all(|p| p.p_value.is_finite() && p.q_obs >= 0.0));
}

#[test]
fn toy11_multidim_parallel_continuation_1d_and_2d_unimodal_matches_oracle() {
    // 1D unimodal: quick_demo (give r a finite scan box [0, 3])
    let mut quick = load_quick_demo();
    let poi_idx = quick.primary_poi();
    quick.bounds[poi_idx] = (0.0, 3.0);
    let base_opts = MultiDimOptions::default()
        .with_algo(MultiDimAlgo::Grid)
        .with_points(41)
        .with_align_edges(true);
    let res_cont =
        multi_dim_fit(&quick, &base_opts.clone().with_continuation(true), &quiet).expect("1D cont");
    let res_cold = multi_dim_fit(&quick, &base_opts.clone().with_continuation(false), &quiet)
        .expect("1D cold");
    assert_eq!(res_cont.points.len(), 42);
    assert_eq!(res_cold.points.len(), 42);

    let f_best = fit(&quick, &[], None, &quiet).expect("quick best");
    let poi_name = quick.names[quick.primary_poi()].clone();
    for (p_cont, p_cold) in res_cont
        .points
        .iter()
        .skip(1)
        .zip(res_cold.points.iter().skip(1))
    {
        let r = p_cont.poi_values[0];
        assert!((p_cold.poi_values[0] - r).abs() < 1e-12);
        let f_ref = fit(
            &quick,
            &[(poi_name.clone(), r)],
            Some(&f_best.point),
            &quiet,
        )
        .expect("oracle 1D point");
        let dnll_ref = (f_ref.nll - f_best.nll).max(0.0);
        assert!(
            (p_cont.delta_nll - dnll_ref).abs() < 1e-6,
            "1D unimodal cont vs oracle at r={r:.4}: cont={:.8}, ref={:.8}",
            p_cont.delta_nll,
            dnll_ref
        );
        assert!(
            (p_cont.delta_nll - p_cold.delta_nll).abs() < 1e-6,
            "1D unimodal cont vs cold at r={r:.4}: cont={:.8}, cold={:.8}",
            p_cont.delta_nll,
            p_cold.delta_nll
        );
    }

    // 2D unimodal: two-POI model
    let two_poi = build_two_poi_unimodal_model();
    let opts_2d = MultiDimOptions::default()
        .with_algo(MultiDimAlgo::Grid)
        .with_grid_points(vec![7, 7])
        .with_align_edges(true);
    let res2_cont =
        multi_dim_fit(&two_poi, &opts_2d.clone().with_continuation(true), &quiet).expect("2D cont");
    let res2_cold = multi_dim_fit(&two_poi, &opts_2d.clone().with_continuation(false), &quiet)
        .expect("2D cold");
    assert_eq!(res2_cont.points.len(), 50);
    assert_eq!(res2_cold.points.len(), 50);

    let f2_best = fit(&two_poi, &[], None, &quiet).expect("2D best");
    for (p_cont, p_cold) in res2_cont
        .points
        .iter()
        .skip(1)
        .zip(res2_cold.points.iter().skip(1))
    {
        let (r1, r2) = (p_cont.poi_values[0], p_cont.poi_values[1]);
        let f_ref = fit(
            &two_poi,
            &[("r1".into(), r1), ("r2".into(), r2)],
            Some(&f2_best.point),
            &quiet,
        )
        .expect("oracle 2D point");
        let dnll_ref = (f_ref.nll - f2_best.nll).max(0.0);
        assert!(
            (p_cont.delta_nll - dnll_ref).abs() < 1e-6,
            "2D unimodal cont vs oracle at ({r1:.3}, {r2:.3}): cont={:.8}, ref={:.8}",
            p_cont.delta_nll,
            dnll_ref
        );
        assert!(
            (p_cont.delta_nll - p_cold.delta_nll).abs() < 1e-6,
            "2D unimodal cont vs cold at ({r1:.3}, {r2:.3}): cont={:.8}, cold={:.8}",
            p_cont.delta_nll,
            p_cold.delta_nll
        );
    }
}

#[test]
fn toy11_multidim_parallel_continuation_1d_and_2d_bimodal_exact_lower_envelope() {
    // 1. 1D bimodal fold-bifurcation model (REV-STAT-14 style)
    let m1 = build_bimodal_1d_model();
    let a1_idx = m1.index("a").unwrap();
    let opts_1d = MultiDimOptions::default()
        .with_algo(MultiDimAlgo::Grid)
        .with_points(31)
        .with_align_edges(true);
    let res1_cold = multi_dim_fit(&m1, &opts_1d.clone().with_continuation(false), &quiet)
        .expect("1D bimodal cold");
    let res1_cont = multi_dim_fit(&m1, &opts_1d.clone().with_continuation(true), &quiet)
        .expect("1D bimodal cont");

    let mut gains_1d = 0usize;
    let mut max_gain_1d = 0.0_f64;
    for (p_cold, p_cont) in res1_cold
        .points
        .iter()
        .skip(1)
        .zip(res1_cont.points.iter().skip(1))
    {
        let r = p_cont.poi_values[0];
        let mut s_pos = m1.initial.clone();
        s_pos[a1_idx] = 2.0;
        let mut s_neg = m1.initial.clone();
        s_neg[a1_idx] = -2.0;
        let nll_pos = fit(&m1, &[("r".into(), r)], Some(&s_pos), &quiet)
            .expect("pos")
            .nll;
        let nll_neg = fit(&m1, &[("r".into(), r)], Some(&s_neg), &quiet)
            .expect("neg")
            .nll;
        let exact = nll_pos.min(nll_neg);
        assert!(
            (p_cont.nll - exact).abs() < 1e-6,
            "1D parallel continuation missed lower envelope at r={r:.3}: got={:.6}, exact={:.6} (cold={:.6})",
            p_cont.nll,
            exact,
            p_cold.nll
        );
        let gain = p_cold.nll - p_cont.nll;
        if gain > 0.5 {
            gains_1d += 1;
            max_gain_1d = max_gain_1d.max(gain);
        }
    }
    assert!(
        gains_1d >= 3 && max_gain_1d > 2.0,
        "1D parallel continuation should beat cold-start hysteresis: gains={gains_1d}, max_gain={max_gain_1d:.4}"
    );

    // 2. 1D bimodal with edge-probe discovery: set n_obs = 114 and initial = (r=3.0, a=+2.0) on
    //    r in [0, 3.0]. Starting at r=3.0 falls over the fold onto Branch - (r=1.2, a=-2.0) which
    //    is the global minimum (mu=114 exact), while model.initial still has a=+2.0. Thus Phase 1
    //    from best.point stays on Branch - at small r, whereas the parallel edge probe from
    //    model.initial at r=0 discovers Branch + and Phase 2 propagates it across the crossing!
    let mut m1_edge = build_bimodal_1d_model();
    m1_edge.n_obs[0] = 114.0;
    let r_idx = m1_edge.index("r").unwrap();
    m1_edge.bounds[r_idx] = (0.0, 3.0);
    m1_edge.initial[r_idx] = 3.0;
    m1_edge.initial[a1_idx] = 2.0;
    let opts_edge = MultiDimOptions::default()
        .with_algo(MultiDimAlgo::Grid)
        .with_points(31)
        .with_align_edges(true);
    let res_edge_cold = multi_dim_fit(
        &m1_edge,
        &opts_edge.clone().with_continuation(false),
        &quiet,
    )
    .expect("1D edge-probe cold");
    let res_edge = multi_dim_fit(&m1_edge, &opts_edge.with_continuation(true), &quiet)
        .expect("1D edge-probe cont");
    let mut edge_gains = 0usize;
    for (p_cold, p_cont) in res_edge_cold
        .points
        .iter()
        .skip(1)
        .zip(res_edge.points.iter().skip(1))
    {
        let r = p_cont.poi_values[0];
        let mut s_pos = m1_edge.initial.clone();
        s_pos[a1_idx] = 2.0;
        let mut s_neg = m1_edge.initial.clone();
        s_neg[a1_idx] = -2.0;
        let nll_pos = fit(&m1_edge, &[("r".into(), r)], Some(&s_pos), &quiet)
            .expect("pos")
            .nll;
        let nll_neg = fit(&m1_edge, &[("r".into(), r)], Some(&s_neg), &quiet)
            .expect("neg")
            .nll;
        let exact = nll_pos.min(nll_neg);
        assert!(
            (p_cont.nll - exact).abs() < 1e-6,
            "1D edge-probe continuation missed lower envelope at r={r:.3}: got={:.6}, exact={:.6} (cold={:.6})",
            p_cont.nll,
            exact,
            p_cold.nll
        );
        if p_cold.nll - p_cont.nll > 0.5 {
            edge_gains += 1;
        }
    }
    assert!(
        edge_gains >= 2,
        "expected edge-probe wavefront to recover Branch + at small r on >= 2 points, got {edge_gains}"
    );

    // 3. 2D bimodal fold-bifurcation model (9x9 grid)
    let m2 = build_bimodal_2d_model();
    let a2_idx = m2.index("a").unwrap();
    let opts_2d = MultiDimOptions::default()
        .with_algo(MultiDimAlgo::Grid)
        .with_grid_points(vec![9, 9])
        .with_align_edges(true);
    let res2_cold = multi_dim_fit(&m2, &opts_2d.clone().with_continuation(false), &quiet)
        .expect("2D bimodal cold");
    let res2_cont = multi_dim_fit(&m2, &opts_2d.clone().with_continuation(true), &quiet)
        .expect("2D bimodal cont");

    let mut gains_2d = 0usize;
    let mut max_gain_2d = 0.0_f64;
    for (p_cold, p_cont) in res2_cold
        .points
        .iter()
        .skip(1)
        .zip(res2_cont.points.iter().skip(1))
    {
        let (r1, r2) = (p_cont.poi_values[0], p_cont.poi_values[1]);
        let fx = vec![("r1".into(), r1), ("r2".into(), r2)];
        let mut s_pos = m2.initial.clone();
        s_pos[a2_idx] = 2.0;
        let mut s_neg = m2.initial.clone();
        s_neg[a2_idx] = -2.0;
        let nll_pos = fit(&m2, &fx, Some(&s_pos), &quiet).expect("2D pos").nll;
        let nll_neg = fit(&m2, &fx, Some(&s_neg), &quiet).expect("2D neg").nll;
        let exact = nll_pos.min(nll_neg);
        assert!(
            (p_cont.nll - exact).abs() < 1e-6,
            "2D parallel continuation missed lower envelope at ({r1:.3}, {r2:.3}): got={:.6}, exact={:.6} (cold={:.6})",
            p_cont.nll,
            exact,
            p_cold.nll
        );
        let gain = p_cold.nll - p_cont.nll;
        if gain > 0.5 {
            gains_2d += 1;
            max_gain_2d = max_gain_2d.max(gain);
        }
    }
    assert!(
        gains_2d >= 5 && max_gain_2d > 2.0,
        "2D parallel continuation should beat cold-start hysteresis: gains={gains_2d}, max_gain={max_gain_2d:.4}"
    );
}
