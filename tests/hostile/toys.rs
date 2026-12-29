//! Toys, HybridNew hypothesis tests, their grids, Feldman–Cousins belts and the look-elsewhere effect.

use std::path::PathBuf;

use hep_combine::datacard::parse;
use hep_combine::toys::feldman_cousins::{
    feldman_cousins_1d, feldman_cousins_1d_with_refine, feldman_cousins_2d, feldman_cousins_point,
    FeldmanCousinsOptions, FeldmanCousinsRefineOptions,
};
use hep_combine::toys::hybrid_new::{
    eval_hypo_test, eval_hypo_test_crn, eval_hypo_test_importance, generate_batch_script,
    hybrid_new_limit, hybrid_new_significance, limit_accuracy, limit_from_grid, load_grid,
    merge_grids, save_grid, BatchBackend, BatchConfig, HybridNewGrid, HybridNewOptions, HybridRule,
    HypoTestPoint,
};
use hep_combine::toys::lee::{
    count_upcrossings, global_significance, lee_from_toy_scans, LeeInput,
};
use hep_combine::toys::test_stats::{evaluate_test_stat, TailDirection, TestStatKind};
use hep_combine::toys::{
    generate_toys, generate_toys_crn, load_toys, load_toys_for_model, pick_toy, pick_toy_1based,
    save_toys, CrnSequence, ToyDataset, ToyMode,
};
use hep_combine::Model;
use serde_json::{json, Value};

const ALL_MODES: [ToyMode; 3] = [
    ToyMode::Frequentist,
    ToyMode::PriorPredictive,
    ToyMode::NoSystematics,
];

fn quiet(_: &str) {}

fn model(text: &str) -> Model {
    let card = parse("toys.txt", text).unwrap_or_else(|e| panic!("{e}\n{text}"));
    Model::new(&card, None).unwrap_or_else(|e| panic!("{e}\n{text}"))
}

/// One channel with `observed` events, `signal` r + `background` expected ones, and `nuisances`.
fn counting(observed: f64, signal: f64, background: f64, nuisances: &str) -> Model {
    model(&format!(
        "imax 1\njmax 1\nkmax *\n---\nbin a\nobservation {observed}\n---\nbin a a\nprocess s b\n\
         process 0 1\nrate {signal} {background}\n---\n{nuisances}\n"
    ))
}

/// Every kind of constraint, and a channel that expects next to nothing.
fn every_constraint() -> Model {
    model(
        "imax 3\njmax 2\nkmax *\n---\nbin a b empty\nobservation 12 3 0\n---\n\
         bin a a a b b b empty\nprocess s b c s b c b\nprocess 0 1 2 0 1 2 1\n\
         rate 2 8 1.5 1 2 0.5 1e-30\n---\n\
         lumi lnN 1.02 1.02 1.02 1.02 1.02 1.02 1.02\n\
         asym lnN 0.9/1.2 - - - 0.8/1.1 - -\n\
         flat lnU - 1.5 - - 1.5 - -\n\
         side gmN 4 - - 0.375 - - 0.125 -\n\
         a autoMCStats 0\n",
    )
}

fn point(r: f64, q_obs: f64, q_sb: &[f64], q_b: &[f64]) -> HypoTestPoint {
    HypoTestPoint::from_samples(r, q_obs, q_sb.to_vec(), q_b.to_vec(), TailDirection::Right)
}

/// Points with a CLs of `cls / 100` from 100 toys each, all B-only toys being in the tail.
fn grid(points: &[(f64, usize)]) -> HybridNewGrid {
    let mut grid = HybridNewGrid::new(TestStatKind::Lhc, ToyMode::Frequentist);
    for &(r, cls) in points {
        let q_sb: Vec<f64> = (0..100).map(|i| f64::from(u8::from(i < cls))).collect();
        grid.insert(point(r, 1.0, &q_sb, &[1.0; 100]));
    }
    grid
}

/// An empty folder for test `name`.
fn folder(name: &str) -> PathBuf {
    let folder =
        std::env::temp_dir().join(format!("hc_hostile_toys_{}_{name}", std::process::id()));
    let _ = std::fs::remove_dir_all(&folder);
    std::fs::create_dir_all(&folder).expect("a folder");
    folder
}

/// Seeds and counts are the same, and the observables are up to the last digit, which reading JSON may change.
fn assert_same_toys(read: &[ToyDataset], saved: &[ToyDataset]) {
    assert_eq!(read.len(), saved.len());
    for (read, saved) in read.iter().zip(saved) {
        assert_eq!((read.seed, read.index), (saved.seed, saved.index));
        assert_eq!(read.n_obs, saved.n_obs);
        assert_eq!(read.bb_gobs.len(), saved.bb_gobs.len());
        assert_eq!(read.gobs.len(), saved.gobs.len());
        for (a, b) in read.gobs.iter().zip(&saved.gobs) {
            assert!((a - b).abs() <= 4e-16 * b.abs(), "{a} instead of {b}");
        }
    }
}

fn in_pool<T: Send>(threads: usize, work: impl FnOnce() -> T + Send) -> T {
    let pool = rayon::ThreadPoolBuilder::new().num_threads(threads).build();
    pool.expect("a thread pool").install(work)
}

#[test]
fn toys_do_not_depend_on_the_number_of_threads() {
    let model = every_constraint();
    for mode in ALL_MODES {
        let toys = |threads| {
            in_pool(threads, || {
                let independent = generate_toys(&model, 40, 0.7, mode, 11);
                let common = generate_toys_crn(&model, 40, 0.7, mode, 11, CrnSequence::Sobol);
                (independent.expect("toys"), common.expect("common toys"))
            })
        };
        let expected = toys(1);
        assert_ne!(expected.0, expected.1);
        for threads in [2, 7] {
            assert_eq!(toys(threads), expected, "{mode:?} with {threads} threads");
        }
    }
}

#[test]
fn hypothesis_tests_do_not_depend_on_the_number_of_threads() {
    let model = every_constraint();
    let options = HybridNewOptions::lhc_limits().with_toys_per_point(24);
    let common = options.clone().with_crn(true);
    let weighted = options.clone().with_importance_sampling(true);
    for options in [options, common, weighted] {
        let test = |threads| {
            let point = in_pool(threads, || eval_hypo_test(&model, 1.5, &options));
            point.expect("a hypothesis test").to_json().to_string()
        };
        assert_eq!(test(1), test(5), "{options:?}");
    }
}

/// Two of the toys of this card have no finite likelihood: the background is a product of two parameters, one of them
/// negative.
#[test]
fn the_first_failing_toy_is_named_on_any_number_of_threads() {
    let model = model(
        "imax 1\njmax 1\nkmax *\n---\nbin a\nobservation 10\n---\nbin a a\nprocess s b\n\
         process 0 1\nrate 1 10\n---\n\
         cHW rateParam a b 0.8\ncHB rateParam a b -0.4\n\
         cHW param 0.8 0.5 [-10,10]\ncHB param -0.4 0.4 [-10,10]\n",
    );
    let options = HybridNewOptions::default()
        .with_test_stat(TestStatKind::Profile)
        .with_toy_mode(ToyMode::PriorPredictive)
        .with_seed(11);
    let test = |toys: usize| {
        let options = options.clone().with_toys_per_point(toys);
        eval_hypo_test_crn(&model, 0.0, &options)
    };
    test(7).expect("the toys before the first that fails");
    for threads in [1, 3, 8] {
        for _ in 0..5 {
            let error = in_pool(threads, || test(24)).unwrap_err();
            assert_eq!(
                error,
                "HybridNew(CRN): non-finite S+B test statistic on toy 7 at r = 0"
            );
        }
    }
}

#[test]
fn toys_with_common_numbers_never_lose_events_when_the_signal_grows() {
    let model = every_constraint();
    for sequence in [CrnSequence::Sobol, CrnSequence::PseudoRandom] {
        let toys = |r| {
            generate_toys_crn(&model, 64, r, ToyMode::NoSystematics, 5, sequence).expect("toys")
        };
        for (less, more) in toys(0.5).iter().zip(&toys(3.0)) {
            for (low, high) in less.n_obs.iter().zip(&more.n_obs) {
                assert!(low <= high, "{sequence:?}: {low} > {high}");
            }
        }
    }
}

#[test]
fn a_bin_that_expects_next_to_nothing_stays_empty() {
    let model = every_constraint();
    for mode in ALL_MODES {
        for r in [0.0, 50.0] {
            let toys = generate_toys(&model, 200, r, mode, 3).expect("toys");
            assert!(toys.iter().all(|toy| toy.n_obs[2] == 0.0), "{mode:?}");
        }
    }
}

#[test]
fn huge_and_tiny_means_give_counts_near_them() {
    for (background, spread) in [(1e12_f64, 8e6), (1e-9, 0.0), (3e15, 5e8)] {
        let model = counting(background.round(), 1.0, background, "");
        for mode in ALL_MODES {
            for toy in generate_toys(&model, 50, 0.0, mode, 17).expect("toys") {
                let count = toy.n_obs[0];
                assert_eq!(count, count.round());
                assert!(
                    (count - background).abs() <= spread + 0.5,
                    "{mode:?}: {count} for a mean of {background}"
                );
            }
        }
    }
}

#[test]
fn a_signal_strength_that_is_none_is_refused() {
    let model = counting(3.0, 1.0, 2.0, "");
    let options = HybridNewOptions::lhc_limits().with_toys_per_point(5);
    let belt = FeldmanCousinsOptions {
        toys_per_point: 5,
        ..FeldmanCousinsOptions::default()
    };
    for r in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let toys = generate_toys(&model, 2, r, ToyMode::NoSystematics, 1);
        assert!(toys.unwrap_err().contains("not finite"));
        for test in [eval_hypo_test, eval_hypo_test_crn] {
            let error = test(&model, r, &options).unwrap_err();
            assert_eq!(error, format!("eval_hypo_test: r must be finite, got {r}"));
        }
        assert!(eval_hypo_test_importance(&model, r, &options).is_err());
        assert!(evaluate_test_stat(&model, TestStatKind::Lhc, r).is_err());
        assert!(feldman_cousins_point(&model, &[("r".into(), r)], &belt).is_err());
    }
    let unknown = feldman_cousins_point(&model, &[("mu".into(), 1.0)], &belt);
    assert!(unknown.unwrap_err().contains("'mu'"));
}

#[test]
fn options_out_of_range_are_refused_before_any_toy() {
    let model = counting(3.0, 1.0, 2.0, "");
    // so many toys that a test of any point would not end
    let usual = HybridNewOptions::lhc_limits().with_toys_per_point(1 << 40);
    for (options, complaint) in [
        (usual.clone().with_cl(1.0), "cl must be in (0, 1), got 1"),
        (
            usual.clone().with_cl(f64::NAN),
            "cl must be in (0, 1), got NaN",
        ),
        (
            usual.clone().with_toys_per_point(0),
            "toys_per_point must be >= 1",
        ),
        (
            usual.clone().with_r_min(5.0).with_r_max(5.0),
            "search range [5, 5]",
        ),
        (
            usual.clone().with_r_max(f64::INFINITY),
            "search range [0, inf]",
        ),
        (
            usual.clone().with_r_min(-3.0).with_r_max(-1.0),
            "r_max (-1) must be > 0",
        ),
        (usual.clone().with_max_iters(0), "max_iters must be >= 1"),
        (
            usual.clone().with_r_rel_acc(-0.1),
            "must be finite and >= 0",
        ),
        (usual.clone().with_r_rel_acc(0.0), "must be > 0"),
        (
            usual.clone().with_crn(true).with_importance_sampling(true),
            "cannot both be enabled",
        ),
    ] {
        let error = hybrid_new_limit(&model, &options, &quiet).unwrap_err();
        assert!(error.contains(complaint), "{error}");
    }
}

#[test]
fn a_belt_needs_a_range_toys_and_a_confidence_level() {
    let model = counting(3.0, 1.0, 2.0, "");
    let usual = FeldmanCousinsOptions {
        toys_per_point: 5,
        ..FeldmanCousinsOptions::default()
    };
    let refused = [
        FeldmanCousinsOptions {
            cl: 0.0,
            ..usual.clone()
        },
        FeldmanCousinsOptions {
            cl: f64::NAN,
            ..usual.clone()
        },
        FeldmanCousinsOptions {
            toys_per_point: 0,
            ..usual.clone()
        },
        FeldmanCousinsOptions {
            points: 1,
            ..usual.clone()
        },
        FeldmanCousinsOptions {
            r_min: 2.0,
            r_max: 1.0,
            ..usual.clone()
        },
        FeldmanCousinsOptions {
            r_max: f64::NAN,
            ..usual.clone()
        },
    ];
    for options in refused {
        assert!(
            feldman_cousins_1d(&model, &options, &quiet).is_err(),
            "{options:?}"
        );
    }
    let no_points = feldman_cousins_2d(&model, ("r", &[]), ("r", &[1.0]), &usual);
    assert!(no_points.map_or(true, |points| points.is_empty()));
}

#[test]
fn a_belt_that_ends_before_the_interval_does_says_so() {
    let model = counting(30.0, 1.0, 2.0, "");
    let options = FeldmanCousinsOptions {
        toys_per_point: 60,
        points: 4,
        r_min: 20.0,
        r_max: 30.0,
        ..FeldmanCousinsOptions::default()
    };
    let as_asked = FeldmanCousinsRefineOptions {
        auto_extend_upper: false,
        ..FeldmanCousinsRefineOptions::default()
    };
    let belt = feldman_cousins_1d_with_refine(&model, &options, &as_asked, &quiet).expect("belt");
    assert_eq!((belt.lower, belt.upper), (20.0, 30.0));
    assert!(belt.hit_lower_scan_edge && belt.hit_upper_scan_edge && !belt.converged);
    assert!(!belt.warnings.is_empty());
    assert_eq!(belt.scan.len(), 4);
}

#[test]
fn no_background_toy_in_the_tail_is_no_exclusion() {
    let tested = point(1.0, 5.0, &[1.0, 6.0], &[1.0, 2.0]);
    assert_eq!((tested.clsb, tested.clb), (0.5, 0.0));
    assert!(tested.cls.is_nan() && tested.cls_err.is_nan());
    assert!(tested.clb_err > 0.0);

    let without_toys = point(1.0, 5.0, &[], &[]);
    assert!(without_toys.cls.is_nan());
    let error = without_toys.expected_metric(0.5, HybridRule::Cls, TailDirection::Right);
    assert!(error.unwrap_err().contains("empty toy distribution"));

    // a point without a CLs says nothing about the limit
    let mut some = grid(&[(1.0, 40), (3.0, 1)]);
    let expected = limit_from_grid(&some, 0.95, HybridRule::Cls, None).expect("a limit");
    some.insert(point(2.0, 5.0, &[6.0], &[1.0]));
    let limit = limit_from_grid(&some, 0.95, HybridRule::Cls, None).expect("a limit");
    assert_eq!(limit, expected);
}

#[test]
fn toys_with_the_observed_value_are_in_both_tails() {
    let q = [0.0, 0.0, 1.0, 1.0, 1.0, f64::INFINITY];
    let right = point(1.0, 1.0, &q, &q);
    assert_eq!(
        (right.clsb, right.k_b(TailDirection::Right)),
        (4.0 / 6.0, 4)
    );
    let left = HypoTestPoint::from_samples(1.0, 1.0, q.into(), q.into(), TailDirection::Left);
    assert_eq!((left.clsb, left.k_b(TailDirection::Left)), (5.0 / 6.0, 5));
}

#[test]
fn a_grid_has_a_limit_only_between_its_points() {
    let limit =
        |points: &[(f64, usize)]| limit_from_grid(&grid(points), 0.95, HybridRule::Cls, None);
    assert!(limit(&[]).unwrap_err().contains("no points"));
    assert!(limit(&[(1.0, 50)])
        .unwrap_err()
        .contains("at least 2 grid points"));
    let never_excluded = limit(&[(1.0, 50), (2.0, 30)]).unwrap_err();
    assert!(
        never_excluded.contains("does not bracket"),
        "{never_excluded}"
    );

    // CLs is 1 without a signal
    let (r, _) = limit(&[(2.0, 1)]).expect("a limit below the only point");
    let expected = 2.0 * 0.05_f64.ln() / 0.01_f64.ln();
    assert!((r - expected).abs() < 1e-12, "{r} instead of {expected}");
    let (r, err) = limit(&[(1.0, 40), (2.0, 5), (3.0, 1)]).expect("a limit at a point");
    assert_eq!(r, 2.0);
    assert!(err > 0.0 && err < 1.0);

    for cl in [0.0, 1.0, f64::NAN] {
        assert!(limit_from_grid(&grid(&[(1.0, 1)]), cl, HybridRule::Cls, None).is_err());
    }
    for quantile in [-0.1, 1.1, f64::NAN] {
        let some = grid(&[(1.0, 40), (3.0, 1)]);
        assert!(limit_from_grid(&some, 0.95, HybridRule::Cls, Some(quantile)).is_err());
    }
}

#[test]
fn merged_grids_have_the_toys_of_all_jobs() {
    assert_eq!(merge_grids(&[]).points.len(), 0);
    let one = grid(&[(1.0, 40), (3.0, 1)]);
    let other = grid(&[(1.0 + 1e-12, 20), (2.0, 5)]);
    let merged = merge_grids(&[one.clone(), other.clone()]);
    let r: Vec<f64> = merged.points.iter().map(|p| p.r).collect();
    assert_eq!(r, [1.0, 2.0, 3.0]);
    assert_eq!(merged.points[0].clsb, 0.3);
    assert_eq!(merged.total_toys(), one.total_toys() + other.total_toys());

    // toys without weights count as much as those with the weight 1
    let text =
        json!({"r": 1.0, "q_obs": 1.0, "q_sb": [0.0, 2.0], "q_b": [2.0], "w_sb": [1.0, 0.5]});
    let weighted = HypoTestPoint::from_json(&text, TailDirection::Right).expect("a point");
    let mut mixed = HybridNewGrid::new(TestStatKind::Lhc, ToyMode::Frequentist);
    mixed.insert(point(1.0, 1.0, &[2.0, 2.0], &[2.0]));
    mixed.insert(weighted);
    assert_eq!(
        mixed.points[0].w_sb.as_deref(),
        Some([1.0, 1.0, 1.0, 0.5].as_slice())
    );
    assert_eq!(mixed.points[0].w_b, None);
    assert_eq!(mixed.points[0].clsb, 2.5 / 4.0);
}

#[test]
fn a_grid_file_that_is_none_is_refused() {
    let folder = folder("grids");
    let good = grid(&[(1.0, 40), (3.0, 1)]);
    let path = folder.join("deep/er/grid.json");
    save_grid(&good, &path).expect("saved");
    assert_eq!(load_grid(&path).expect("loaded"), good);

    let text = std::fs::read_to_string(&path).expect("text");
    let with = |change: &dyn Fn(&mut Value)| {
        let mut value: Value = serde_json::from_str(&text).expect("JSON");
        change(&mut value);
        value.to_string()
    };
    for (name, text, complaint) in [
        (
            "cut.json",
            text[..text.len() / 2].to_string(),
            "invalid JSON",
        ),
        ("list.json", "[]".into(), "expected JSON object"),
        (
            "format.json",
            with(&|v| v["format"] = json!("v9")),
            "unsupported format 'v9'",
        ),
        (
            "stat.json",
            with(&|v| v["test_stat"] = json!("best")),
            "best",
        ),
        (
            "mode.json",
            with(&|v| v["toy_mode"] = json!(3)),
            "missing 'toy_mode'",
        ),
        (
            "r.json",
            with(&|v| v["points"][0]["r"] = json!(null)),
            "invalid 'r'",
        ),
        (
            "q.json",
            with(&|v| v["points"][1]["q_b"][3] = json!("1")),
            "in 'q_b'",
        ),
        (
            "w.json",
            with(&|v| v["points"][1]["w_b"] = json!([1.0])),
            "w_b length (1)",
        ),
        ("text.root", "root of all evil".into(), "cannot read ROOT"),
    ] {
        let path = folder.join(name);
        std::fs::write(&path, text).expect("written");
        let error = load_grid(&path).unwrap_err();
        assert!(error.contains(complaint), "{name}: {error}");
    }
    assert!(load_grid(&folder.join("none.json")).is_err());
    assert!(load_grid(&folder).is_err());
    let _ = std::fs::remove_dir_all(folder);
}

#[test]
fn a_toy_file_that_is_none_is_refused() {
    let folder = folder("toys");
    let model = every_constraint();
    let mut toys = generate_toys(&model, 3, 0.5, ToyMode::Frequentist, 9).expect("toys");
    toys[1].seed = u64::MAX;
    toys[1].gobs[0] = 1.0 / 3.0 * 1e-300;
    let path = folder.join("toys.json");
    save_toys(&toys, &path).expect("saved");
    assert_same_toys(&load_toys(&path).expect("loaded"), &toys);

    let text = std::fs::read_to_string(&path).expect("text");
    let one = |text: &str| format!("[{text}]");
    let toy = toys[0].to_json().to_string();
    for (name, text, complaint) in [
        (
            "cut.json",
            text[..text.len() / 2].to_string(),
            "invalid JSON",
        ),
        ("number.json", "3".into(), "expected JSON object or array"),
        ("none.json", "{\"toy\": []}".into(), "missing 'toys' array"),
        (
            "format.json",
            "{\"format\": \"x\", \"toys\": []}".into(),
            "unsupported format 'x'",
        ),
        (
            "seed.json",
            one(&toy.replace("\"seed\":", "\"seed\":-")),
            "'seed'",
        ),
        ("field.json", one(&toy.replace("n_obs", "obs")), "'n_obs'"),
        ("nested.json", one(&one(&toy)), "expected JSON object"),
        (
            "huge.json",
            one(&toy.replace("\"index\":0", "\"index\":1e999")),
            "invalid JSON",
        ),
        ("text.root", "root of all evil".into(), "cannot read ROOT"),
    ] {
        let path = folder.join(name);
        std::fs::write(&path, text).expect("written");
        let error = load_toys_for_model(&path, &model).unwrap_err();
        assert!(error.contains(complaint), "{name}: {error}");
    }
    // the toys beside a ROOT file without any
    save_toys(&toys, &folder.join("text.root.toys.json")).expect("saved");
    let beside = load_toys_for_model(&folder.join("text.root"), &model);
    assert_same_toys(&beside.expect("the toys beside the file"), &toys);
    let _ = std::fs::remove_dir_all(folder);
}

#[test]
fn a_toy_is_picked_by_a_number_that_exists() {
    let toy = |index| ToyDataset {
        seed: 0,
        index,
        n_obs: vec![],
        gobs: vec![],
        bb_gobs: vec![],
        signal_strength: 0.0,
    };
    let toys = [toy(0), toy(1)];
    assert_eq!(pick_toy(&toys, 1).expect("the last").index, 1);
    assert_eq!(pick_toy_1based(&toys, 1).expect("the first").index, 0);
    for wrong in [2, usize::MAX] {
        assert!(pick_toy(&toys, wrong).unwrap_err().contains("0..=1"));
    }
    for wrong in [0, 3, usize::MAX] {
        assert!(pick_toy_1based(&toys, wrong).is_err());
    }
    assert!(pick_toy(&[], 0).unwrap_err().contains("empty"));
    assert!(pick_toy_1based(&[], 1).unwrap_err().contains("empty"));
}

#[test]
fn the_required_accuracy_is_that_of_the_stricter_criterion() {
    assert_eq!(limit_accuracy(2.0, 0.05, 0.1), Ok(0.05));
    assert_eq!(limit_accuracy(-0.2, 0.05, 0.1), Ok(0.1 * 0.2));
    assert_eq!(limit_accuracy(1e300, 0.0, 0.1), Ok(0.1 * 1e300));
    assert_eq!(limit_accuracy(0.0, 0.05, 0.0), Ok(0.05));
    assert!(limit_accuracy(0.0, 0.0, 0.1).expect("an accuracy") > 0.0);
    for (abs, rel) in [
        (0.0, 0.0),
        (-1.0, 0.1),
        (f64::NAN, 0.1),
        (0.1, f64::INFINITY),
    ] {
        assert!(limit_accuracy(1.0, abs, rel).is_err(), "{abs} {rel}");
    }
}

#[test]
fn an_excess_beyond_all_toys_is_a_lower_bound() {
    let model = counting(60.0, 10.0, 5.0, "");
    let options = HybridNewOptions::lhc_significance().with_toys_per_point(40);
    let result = hybrid_new_significance(&model, &options).expect("a significance");
    assert!(result.is_lower_bound());
    assert!(
        result.significance.is_finite() && result.significance > 1.0,
        "{}",
        result.significance
    );

    // and data below the background are none
    let deficit = hybrid_new_significance(&counting(0.0, 10.0, 5.0, ""), &options);
    let deficit = deficit.expect("a significance");
    assert_eq!((deficit.p_value, deficit.q0_obs), (1.0, 0.0));
    assert!(!deficit.is_lower_bound());
}

#[test]
fn upcrossings_are_counted_in_the_order_of_the_masses() {
    let masses = [300.0, 100.0, 1500.0, 200.0, 400.0];
    let q0 = [0.1, 0.0, 3.0, 4.0, 0.5];
    assert_eq!(count_upcrossings(&masses, &q0, 0.5), 2);
    assert_eq!(count_upcrossings(&masses, &q0, f64::NAN), 0);
    assert_eq!(count_upcrossings(&masses[..1], &q0[..1], 0.0), 0);
    assert_eq!(
        count_upcrossings(&[1.0, f64::NAN, 2.0], &[0.0, 9.0, 1.0], 0.5),
        1
    );

    assert!(LeeInput::new(vec![1.0], vec![]).is_err());
    assert!(LeeInput::new(vec![], vec![]).is_err());
    assert!(LeeInput::new(vec![1.0, f64::NAN], vec![0.0, 0.0]).is_err());
    let scan = LeeInput::new(masses.to_vec(), q0.to_vec()).expect("a scan");
    assert_eq!(scan.peak(), Some((200.0, 2.0)));
    assert!(lee_from_toy_scans(2.0, &[], 0.5).is_err());
    assert!(lee_from_toy_scans(f64::INFINITY, std::slice::from_ref(&scan), 0.5).is_err());
    assert!(lee_from_toy_scans(2.0, &[scan], -0.5).is_err());
}

#[test]
fn a_global_significance_is_never_above_the_local_one() {
    // beyond 38 sigma a p-value is too small for a number
    for z in [0.0, 1.0, 5.0, 38.0] {
        for crossings in [0.0, 3.0, 1e9] {
            let result = global_significance(z, 0.5, crossings, crossings.sqrt());
            assert!((0.0..=1.0).contains(&result.p_global));
            assert!(result.p_global >= result.p_local);
            assert!(
                result.z_global >= 0.0 && result.z_global <= z + 1e-6,
                "{result:?}"
            );
            assert!(result.trial_factor >= 1.0);
        }
    }
}

#[test]
fn the_jobs_of_a_campaign_test_all_points_with_seeds_of_their_own() {
    let config = BatchConfig {
        r_values: vec![0.5, 2.5e-9, 1e6],
        jobs_per_point: 2,
        base_seed: u64::MAX,
        job_name: "a b/../c;d".into(),
        ..BatchConfig::default()
    };
    for backend in [BatchBackend::Condor, BatchBackend::Slurm] {
        let bundle = generate_batch_script(backend, &config).expect("a campaign");
        let jobs: Vec<Vec<&str>> = (bundle.manifest.lines())
            .map(|line| line.split(' ').collect())
            .collect();
        assert_eq!((jobs.len(), bundle.total_jobs), (6, 6));
        for (k, job) in jobs.iter().enumerate() {
            assert_eq!(job[0].parse(), Ok(config.r_values[k / 2]), "{job:?}");
            let seed = u64::MAX.wrapping_add(k as u64).to_string();
            assert_eq!(job[1], seed);
            assert!(job[2].starts_with("hybrid_grids/a_b____c_d_r"), "{job:?}");
        }
        assert!(bundle.worker_filename.starts_with("run_a_b____c_d"));
    }
    for wrong in [
        BatchConfig {
            r_values: vec![],
            ..config.clone()
        },
        BatchConfig {
            r_values: vec![f64::NAN],
            ..config.clone()
        },
        BatchConfig {
            toys_per_job: 0,
            ..config.clone()
        },
        BatchConfig {
            jobs_per_point: 0,
            ..config.clone()
        },
        BatchConfig {
            cl: 1.0,
            ..config.clone()
        },
    ] {
        assert!(generate_batch_script(BatchBackend::Slurm, &wrong).is_err());
    }
}

#[test]
fn names_of_options_are_refused_when_there_are_none() {
    assert!(HybridRule::parse("CLsplusb").unwrap_err().contains("Pmu"));
    for wrong in ["", "CL", "cls\0"] {
        assert!(HybridRule::parse(wrong).is_err());
        assert!(TestStatKind::parse(wrong).is_err());
        assert!(ToyMode::parse(wrong).is_err());
        assert!(BatchBackend::parse(wrong).is_err());
    }
    for mode in ALL_MODES {
        assert_eq!(ToyMode::parse(mode.as_str()), Ok(mode));
    }
}
