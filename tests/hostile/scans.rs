//! Scans, limits, significances and signal grids where the likelihood is flat, walled, one-sided or not finite, and
//! with requests that have no answer.

use hep_combine::datacard::parse;
use hep_combine::fast_scan::{fast_scan, FastScanConfig};
use hep_combine::likelihood::{
    asymptotic_limits_generic, significance_generic, LimitsOptions, SignificanceOptions,
};
use hep_combine::multidim::{
    chi2_pvalue, chi2_quantile, extract_contours_from_grid, multi_dim_fit, multi_dim_fit_tangent,
    parse_points_csv, MultiDimAlgo, MultiDimOptions, MultiDimResult,
};
use hep_combine::selector::{all_nuisances, resolve_selector, split_top_level, SelectorScope};
use hep_combine::signal_grid::{
    apply_signal_point, parse_signal_grid_json, run_signal_grid, SignalGridOptions, SignalPointSpec,
};
use hep_combine::Model;

fn quiet(_: &str) {}

/// The model of a card, for a signal strength from 0 to 20 as on the command line.
fn model_of(text: &str) -> Model {
    let card = parse("scans.txt", text).unwrap_or_else(|e| panic!("{e}\n{text}"));
    let mut model = Model::new(&card, None).unwrap_or_else(|e| panic!("{e}\n{text}"));
    let r = model.pois[0];
    model.bounds[r] = (0.0, 20.0);
    model
}

/// Two channels with the same signal strength.
fn channels(observed: [f64; 2], signal: [f64; 2], background: [f64; 2], nuisances: &str) -> Model {
    model_of(&format!(
        "imax 2\njmax 1\nkmax *\n---\nbin a b\nobservation {} {}\n---\nbin a a b b\nprocess s b s b\n\
         process 0 1 0 1\nrate {} {} {} {}\n---\n{nuisances}\n",
        observed[0], observed[1], signal[0], background[0], signal[1], background[1]
    ))
}

/// One channel: the likelihood is that of a Poisson count with mean `signal` r + `background`.
fn counting(observed: f64, signal: f64, background: f64) -> Model {
    model_of(&format!(
        "imax 1\njmax 1\nkmax *\n---\nbin a\nobservation {observed}\n---\nbin a a\nprocess s b\nprocess 0 1\n\
         rate {signal} {background}\n---\n"
    ))
}

fn scan(model: &Model, options: MultiDimOptions) -> MultiDimResult {
    multi_dim_fit(model, &options, &quiet).unwrap_or_else(|e| panic!("{e}"))
}

fn options(algo: MultiDimAlgo) -> MultiDimOptions {
    MultiDimOptions::default().with_algo(algo)
}

/// The rise of the NLL of [`counting`] from its unbounded minimum.
fn poisson_rise(observed: f64, mean: f64) -> f64 {
    if observed == 0.0 {
        return mean;
    }
    mean - observed - observed * (mean / observed).ln()
}

#[test]
fn intervals_of_a_count_solve_its_likelihood_equation() {
    for (observed, signal, background) in [
        (12.0, 5.0, 3.0),
        (1.0, 0.01, 0.2),
        (1e6, 1e3, 9.9e5),
        (300.0, 100.0, 1e-3),
    ] {
        let mut model = counting(observed, signal, background);
        model.bounds[0] = (-background / signal, 100.0 * observed / signal);
        let result = scan(&model, options(MultiDimAlgo::Singles).with_do_95(true));
        let interval = &result.singles_intervals[0];
        let (lo_95, hi_95) = interval.interval_95.unwrap();
        for (r, rise) in [
            (interval.lo_68, 0.5),
            (interval.hi_68, 0.5),
            (lo_95, 1.9207),
            (hi_95, 1.9207),
        ] {
            let is_at_bound = r == model.bounds[0].0;
            let found = poisson_rise(observed, signal * r + background);
            assert!(
                is_at_bound || (found - rise).abs() < 1e-3 * rise,
                "n = {observed}: the NLL rises by {found}, not {rise}, at r = {r}"
            );
        }
        assert!(interval.lo_68 < interval.best && interval.best < interval.hi_68);
    }
}

#[test]
fn an_interval_that_ends_at_a_bound_says_so() {
    // nothing observed: the best fit is r = 0 and the NLL rises by 5 r
    let mut model = counting(0.0, 5.0, 1.0);
    model.bounds[0] = (0.0, 20.0);
    let interval = scan(&model, options(MultiDimAlgo::Singles))
        .singles_intervals
        .remove(0);
    assert!(interval.hit_lo_bound && interval.lo_68 == 0.0 && interval.best.abs() < 1e-9);
    assert!(!interval.hit_hi_bound && (interval.hi_68 - 0.1).abs() < 1e-6);

    // the range is too short for the upper end
    model.bounds[0] = (0.0, 0.05);
    let interval = scan(&model, options(MultiDimAlgo::Singles))
        .singles_intervals
        .remove(0);
    assert!(interval.hit_hi_bound && interval.hi_68 == 0.05);

    // no signal at all: the likelihood is flat
    let flat = counting(7.0, 0.0, 7.0);
    let result = scan(&flat, options(MultiDimAlgo::Singles));
    let interval = &result.singles_intervals[0];
    assert!(
        interval.hit_lo_bound && interval.hit_hi_bound,
        "{interval:?}"
    );
    assert_eq!((interval.lo_68, interval.hi_68), flat.bounds[0]);
}

#[test]
fn a_wall_of_the_likelihood_ends_the_interval() {
    // below r = -0.6 the expected count is negative
    let mut model = counting(1.0, 5.0, 3.0);
    model.bounds[0] = (-10.0, 10.0);
    let result = scan(&model, options(MultiDimAlgo::Singles).with_do_95(true));
    let interval = &result.singles_intervals[0];
    let (lo_95, _) = interval.interval_95.unwrap();
    assert!(
        lo_95 >= -0.6 - 1e-9 && lo_95 <= interval.lo_68,
        "{interval:?}"
    );
    assert!(
        result.points.iter().all(|p| p.nll.is_finite()),
        "{:?}",
        result.points
    );
}

#[test]
fn slices_of_a_grid_are_the_points_of_the_whole() {
    let model = channels(
        [12.0, 9.0],
        [5.0, 4.0],
        [3.0, 6.0],
        "norm lnN 1.1 1.2 - 1.3",
    );
    let whole = |points| options(MultiDimAlgo::Grid).with_points(points);
    let all = scan(&model, whole(7)).points;
    assert_eq!(all.len(), 8);
    for (first, last) in [(0, 0), (2, 4), (6, 6), (5, usize::MAX)] {
        let slice = whole(7)
            .with_first_point(Some(first))
            .with_last_point(Some(last));
        let result = scan(&model, slice);
        let expected = &all[1 + first..=1 + last.min(6)];
        assert_eq!(result.points.len(), 1 + expected.len());
        assert!(!result.grid.unwrap().complete);
        for (a, b) in result.points[1..].iter().zip(expected) {
            assert_eq!(a.poi_values, b.poi_values);
            assert!((a.nll - b.nll).abs() < 1e-7);
        }
    }
    for (first, last) in [(7, 9), (4, 2), (usize::MAX, usize::MAX)] {
        let empty = whole(7)
            .with_first_point(Some(first))
            .with_last_point(Some(last));
        assert_eq!(scan(&model, empty).points.len(), 1);
    }
    // no points are one point, in the middle or at the lower edge
    let (lo, hi) = model.bounds[model.pois[0]];
    assert_eq!(
        scan(&model, whole(0)).points[1].poi_values,
        [0.5 * (lo + hi)]
    );
    assert_eq!(
        scan(&model, whole(1).with_align_edges(true)).points[1].poi_values,
        [lo]
    );
}

#[test]
fn all_ways_through_a_grid_find_the_same_minima() {
    let nuisances = "one lnN 1.3 - - 1.4\ntwo lnN - 1.5 1.2/0.7 1.1";
    let mut model = channels([14.0, 3.0], [4.0, 6.0], [3.0, 6.0], nuisances);
    let two = model.names.iter().position(|n| n == "two").unwrap();
    model.bounds[two] = (-3.0, 3.0);
    let grid = options(MultiDimAlgo::Grid)
        .with_parameters(vec!["r".into(), "two".into()])
        .with_grid_points(vec![6, 5]);
    let independent = scan(&model, grid.clone().with_continuation(false));
    let envelope = scan(&model, grid.clone());
    let tangents = multi_dim_fit_tangent(&model, &grid, &quiet).unwrap();
    assert_eq!(tangents.stats.points_evaluated, 30);
    for ((a, b), c) in independent
        .points
        .iter()
        .zip(&envelope.points)
        .zip(&tangents.result.points)
    {
        assert!((a.nll - b.nll).abs() < 1e-6, "{a:?}\n{b:?}");
        assert!((a.nll - c.nll).abs() < 1e-6, "{a:?}\n{c:?}");
        let mut fixed = model.clone();
        fixed.bounds[model.pois[0]] = (-1.0, 100.0);
        let held = [
            ("r".to_string(), a.poi_values[0]),
            ("two".to_string(), a.poi_values[1]),
        ];
        let fit = hep_combine::fit::fit(&fixed, &held, None, &quiet).unwrap();
        assert!((a.nll - fit.nll).abs() < 1e-6, "{a:?}\n{}", fit.nll);
    }
}

#[test]
fn contour_points_are_on_the_contour() {
    // the rate of `two` is a nuisance parameter of its own, so the likelihood is not a parabola
    let mut model = channels(
        [20.0, 40.0],
        [10.0, 5.0],
        [10.0, 30.0],
        "two lnN - 1.2 - 1.2",
    );
    let two = model.names.iter().position(|n| n == "two").unwrap();
    model.bounds[two] = (-4.0, 4.0);
    model.bounds[model.pois[0]] = (-1.5, 6.0);
    let contour = options(MultiDimAlgo::Contour2D)
        .with_parameters(vec!["r".into(), "two".into()])
        .with_contour_cls(vec![0.5, 0.99])
        .with_contour_grid_points(Some(15))
        .with_contour_radial_rays(0);
    let result = scan(&model, contour.clone());
    for contour in &result.contours {
        assert_eq!(contour.loops.len(), 1, "{}", contour.label);
        assert_eq!(contour.loops[0].first(), contour.loops[0].last());
        assert_eq!(contour.radial_points.len(), 8);
        for &(r, two_value) in &contour.radial_points {
            let mut point = result.best_fit.point.clone();
            point[model.pois[0]] = r;
            point[two] = two_value;
            let rise = 2.0 * (model.nll(&point) - result.best_nll);
            assert!(
                (rise - contour.level).abs() < 1e-4,
                "{rise} at {r}, {two_value}"
            );
        }
    }
    let too_few = contour.clone().with_parameters(vec!["r".into()]);
    assert!(multi_dim_fit(&model, &too_few, &quiet)
        .unwrap_err()
        .contains("exactly 2"));
    for cl in [0.0, 1.0, -0.1, f64::NAN] {
        let bad = contour.clone().with_contour_cls(vec![cl]);
        assert!(multi_dim_fit(&model, &bad, &quiet)
            .unwrap_err()
            .contains("cl must lie"));
    }
}

#[test]
fn points_without_a_meaning_are_refused_by_name() {
    let model = counting(5.0, 1.0, 3.0);
    let at = |name: &str, value: f64| vec![(name.to_string(), value)];
    for (point, message) in [
        (at("nobody", 1.0), "unknown parameter 'nobody'"),
        (at("r", f64::NAN), "non-finite value NaN for 'r'"),
        (at("r", f64::INFINITY), "non-finite value inf for 'r'"),
    ] {
        let fixed = options(MultiDimAlgo::Fixed).with_fixed_point(point.clone());
        let listed = options(MultiDimAlgo::FromFile(vec![at("r", 1.0), point]));
        for request in [fixed, listed] {
            let error = multi_dim_fit(&model, &request, &quiet).unwrap_err();
            assert!(error.contains(message), "{error}");
        }
    }
    assert_eq!(
        scan(&model, options(MultiDimAlgo::FromFile(Vec::new())))
            .points
            .len(),
        1
    );
    // a point that names nothing is the initial one
    let unnamed = scan(&model, options(MultiDimAlgo::Fixed));
    assert_eq!(unnamed.points[1].poi_values, [model.initial[model.pois[0]]]);

    let mut unbounded = model.clone();
    unbounded.bounds[model.pois[0]] = (0.0, f64::INFINITY);
    for algo in [MultiDimAlgo::Grid, MultiDimAlgo::Random] {
        let error = multi_dim_fit(&unbounded, &options(algo), &quiet).unwrap_err();
        assert!(
            error.contains("requires finite bounds") && error.contains("'r'"),
            "{error}"
        );
    }
}

#[test]
fn tables_of_points_are_read_strictly() {
    let points = parse_points_csv("# comment\r\n r , b \r\n1, -2e3\r\n\r\n0.5,1\r\n").unwrap();
    assert_eq!(
        points[0],
        [("r".to_string(), 1.0), ("b".to_string(), -2000.0)]
    );
    assert_eq!(points.len(), 2);
    assert_eq!(
        parse_points_csv("r,b").unwrap(),
        Vec::<Vec<(String, f64)>>::new()
    );
    for (text, message) in [
        ("", "empty CSV"),
        ("# only\n#comments", "empty CSV"),
        ("r,,b\n1,2,3", "line 1: invalid header"),
        ("r,b,r\n1,2,3", "line 1: duplicate column 'r'"),
        ("r,b\n1,2,3", "line 2: expected 2 columns"),
        ("r,b\n\n1,", "line 3: column 'b' is not a number: ''"),
        ("r\ninf", "line 2: column 'r' is not finite: 'inf'"),
        ("r\n1e999", "line 2: column 'r' is not finite: '1e999'"),
    ] {
        let error = parse_points_csv(text).unwrap_err();
        assert!(error.contains(message), "{text:?}: {error}");
    }
}

#[test]
fn contours_through_holes_and_plateaus_have_finite_points() {
    let axis = [0.0, 1.0, 2.0];
    let nan = f64::NAN;
    let saddle = [1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0];
    let with_holes = [0.0, 1.0, nan, 1.0, 3.0, f64::INFINITY, 2.0, 5.0, 6.0];
    let plateau = [1.0; 9];
    let step = [0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0];
    for (values, level, lines) in [
        (saddle, 0.5, 4),
        (with_holes, 1.5, 1),
        (plateau, 1.0, 0),
        (step, 1.0, 1),
    ] {
        let found = extract_contours_from_grid(&axis, &axis, &values, level);
        assert_eq!(found.len(), lines, "{values:?} at {level}: {found:?}");
        let inside = |v: f64| (0.0..=2.0).contains(&v);
        assert!(found.iter().flatten().all(|&(x, y)| inside(x) && inside(y)));
    }
    assert!(extract_contours_from_grid(&axis, &axis, &saddle[..8], 0.5).is_empty());
    assert!(extract_contours_from_grid(&axis[..1], &axis, &saddle[..3], 0.5).is_empty());
    assert!(extract_contours_from_grid(&axis, &axis, &saddle, nan).is_empty());
}

#[test]
fn chi_squared_levels_at_the_edges() {
    for cl in [0.0, 1.0, -1.0, 2.0, f64::NAN, f64::INFINITY] {
        assert!(chi2_quantile(cl, 2).is_err(), "{cl}");
    }
    assert!(chi2_quantile(0.5, 0).is_err());
    for ndof in [1, 2, 3, 40, 400] {
        for cl in [1e-6, 0.3, 0.95, 1.0 - 1e-9] {
            let probability = chi2_pvalue(chi2_quantile(cl, ndof).unwrap(), ndof);
            assert!(
                (probability - (1.0 - cl)).abs() < 1e-6 * (1.0 - cl) + 1e-12,
                "{ndof} degrees of freedom, {cl}: {probability}"
            );
        }
        assert_eq!(chi2_pvalue(-3.0, ndof), 1.0);
        assert_eq!(chi2_pvalue(f64::NAN, ndof), 0.0);
        assert_eq!(chi2_pvalue(f64::INFINITY, ndof), 0.0);
        assert!(chi2_pvalue(1e5, ndof) < 1e-300);
    }
}

#[test]
fn random_points_stay_in_the_box_and_repeat() {
    let model = channels(
        [12.0, 9.0],
        [5.0, 4.0],
        [3.0, 6.0],
        "norm lnN 1.1 1.2 - 1.3",
    );
    for latin in [false, true] {
        for n in [0, 1, 25] {
            let random = options(MultiDimAlgo::Random)
                .with_points(n)
                .with_latin_hypercube(latin)
                .with_seed(u64::MAX);
            let points = scan(&model, random.clone()).points;
            assert_eq!(points.len(), n + 1);
            assert_eq!(points, scan(&model, random).points);
            let (lo, hi) = model.bounds[model.pois[0]];
            let mut slices: Vec<usize> = Vec::new();
            for point in &points[1..] {
                let r = point.poi_values[0];
                assert!(lo <= r && r <= hi);
                slices.push(((r - lo) / (hi - lo) * n as f64) as usize);
            }
            slices.sort_unstable();
            assert!(!latin || slices == (0..n).collect::<Vec<_>>(), "{slices:?}");
        }
    }
}

#[test]
fn fast_scans_of_odd_ranges_do_not_panic() {
    let model = channels(
        [12.0, 0.0],
        [5.0, 4.0],
        [3.0, 6.0],
        "norm lnN 1.1 1.2 - 1.3",
    );
    let reference = model.initial.clone();
    for n_sigma in [1e-300, 1e-12, 1e-6, 1e3, 1e8] {
        for points in [2, 3, 50] {
            let config = FastScanConfig {
                n_sigma,
                points,
                ..Default::default()
            };
            match fast_scan(&model, &reference, &config) {
                Ok(scan) => assert!(scan
                    .slices
                    .iter()
                    .all(|slice| slice.points.len() <= points + 1)),
                Err(e) => assert!(!e.is_empty()),
            }
        }
    }
    for (n_sigma, points) in [(f64::NAN, 10), (0.0, 10), (-1.0, 10), (1.0, 0)] {
        let config = FastScanConfig {
            n_sigma,
            points,
            ..Default::default()
        };
        assert!(
            fast_scan(&model, &reference, &config).is_err(),
            "{n_sigma} {points}"
        );
    }
    assert!(fast_scan(&model, &reference[1..], &FastScanConfig::default()).is_err());
}

#[test]
fn selectors_with_broken_brackets_are_errors() {
    let model = counting(3.0, 1.0, 2.0);
    let nuisances = all_nuisances(&model);
    for selector in ["rgx{(}", "rgx{", "rgx{[}"] {
        assert!(
            resolve_selector(&model, selector, SelectorScope::AllParams).is_err(),
            "{selector}"
        );
    }
    for text in ["a,b{c,d}", "a,b(c,d),[e,f]"] {
        assert_eq!(split_top_level(text, ',').unwrap()[0], "a");
    }
    for text in ["a{b", "a}b", "}{"] {
        assert!(split_top_level(text, ',').is_err(), "{text}");
    }
    assert!(nuisances.is_empty());
}

#[test]
fn limits_without_an_answer_are_errors() {
    let limits = |model: &Model| {
        asymptotic_limits_generic(model, &LimitsOptions::default(), &quiet).map(|l| l.observed)
    };
    assert!(
        limits(&counting(7.0, 0.0, 7.0)).is_err(),
        "a limit without any signal"
    );
    for cl in [0.0, 1.0, f64::NAN, 95.0] {
        let options = LimitsOptions::default().with_cl(cl);
        let model = counting(7.0, 1.0, 7.0);
        assert!(
            asymptotic_limits_generic(&model, &options, &quiet).is_err(),
            "{cl}"
        );
    }
    // a limit scales with the signal, over many orders of magnitude
    let reference = limits(&counting(3.0, 1.0, 5.0)).unwrap().unwrap();
    for scale in [1e-4, 1e-2, 30.0, 1e4] {
        let mut model = counting(3.0, scale, 5.0);
        model.bounds[0] = (0.0, 20.0 / scale);
        model.initial[0] = 1.0 / scale;
        let limit = limits(&model).unwrap().unwrap() * scale;
        assert!(
            (limit / reference - 1.0).abs() < 1e-4,
            "{scale}: {limit} and {reference}"
        );
    }
}

#[test]
fn significance_of_nothing_is_zero() {
    let significance = |observed: f64, signal: f64, uncapped: bool| {
        let options = SignificanceOptions::default().with_uncapped(uncapped);
        significance_generic(&counting(observed, signal, 10.0), &options, &quiet)
    };
    assert_eq!(significance(10.0, 5.0, false).unwrap().significance, 0.0);
    assert_eq!(significance(2.0, 5.0, false).unwrap().significance, 0.0);
    // the excess of a count: sqrt(2 (n ln(n / b) - n + b))
    let expected = (2.0 * poisson_rise(40.0, 10.0)).sqrt();
    let found = significance(40.0, 5.0, false).unwrap().significance;
    assert!((found - expected).abs() < 1e-5, "{found} and {expected}");
    match significance(40.0, 0.0, false) {
        Ok(result) => assert!(result.significance.abs() < 1e-6),
        Err(e) => assert!(!e.is_empty()),
    }
}

#[test]
fn signal_points_far_from_zero_work() {
    // a range of r that starts above 100 has no room for the usual search from below
    let model = channels(
        [12.0, 9.0],
        [5.0, 4.0],
        [3.0, 6.0],
        "norm lnN 1.1 1.2 - 1.3",
    );
    let point = SignalPointSpec::from_rates("tiny", vec![5e-3, 4e-3]);
    for (r_min, r_max) in [(100.0, 1e5), (150.0, 2e4), (99.9995, 1e5)] {
        let options = SignalGridOptions::default()
            .with_parallel(false)
            .with_compute_significance(false)
            .with_r_min(Some(r_min))
            .with_r_max(Some(r_max));
        let result = run_signal_grid(&model, std::slice::from_ref(&point), &options);
        let limit = result.unwrap().points[0].observed_limit;
        assert!(
            limit.is_some_and(|limit| limit > r_min && limit < r_max),
            "{limit:?}"
        );
    }
}

#[test]
fn impossible_signal_points_are_named() {
    let model = channels(
        [12.0, 9.0],
        [5.0, 4.0],
        [3.0, 6.0],
        "norm lnN 1.1 1.2 - 1.3",
    );
    for rates in [
        vec![],
        vec![1.0],
        vec![1.0; 3],
        vec![f64::NAN, 1.0],
        vec![-1.0, 1.0],
    ] {
        let point = SignalPointSpec::from_rates("odd point", rates.clone());
        let error = apply_signal_point(&model, &point)
            .err()
            .map(|e| e.to_string());
        assert!(error.is_some(), "{rates:?}");
        assert!(run_signal_grid(&model, &[point], &SignalGridOptions::default()).is_err());
    }
    for errors in [vec![0.1], vec![0.1, -0.1], vec![0.1, f64::INFINITY]] {
        let point = SignalPointSpec::from_rates("p", vec![1.0, 1.0]).with_rel_errs(errors);
        assert!(apply_signal_point(&model, &point).is_err());
    }
    for (r_min, r_max) in [(2.0, 1.0), (f64::NAN, 1.0), (0.0, f64::NAN)] {
        let options = SignalGridOptions::default()
            .with_r_min(Some(r_min))
            .with_r_max(Some(r_max));
        let point = SignalPointSpec::from_rates("p", vec![1.0, 1.0]);
        assert!(
            run_signal_grid(&model, &[point], &options).is_err(),
            "{r_min} {r_max}"
        );
    }
    let none = run_signal_grid(&model, &[], &SignalGridOptions::default()).unwrap();
    assert!(none.points.is_empty());
    for text in [
        "",
        "null",
        "{}",
        "[]",
        "[1]",
        "{\"points\": 3}",
        "{\"points\": [{}]}",
    ] {
        if let Ok(points) = parse_signal_grid_json(text) {
            assert!(points.is_empty(), "{text}: {points:?}");
        }
    }
}
