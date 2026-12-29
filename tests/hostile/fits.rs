//! Fits, their errors, and what is made from them, for likelihoods that are flat, walled, degenerate, not finite or
//! made of absurd counts.

use hep_combine::datacard::parse;
use hep_combine::diagnostics::{
    fit_diagnostics_options, garwood, try_data_error, try_garwood, FitDiagnosticsOptions,
};
use hep_combine::fit::{find_minima_from, fit, minimize, FitResult};
use hep_combine::impacts::{impacts, impacts_for_poi, profile_interval, ImpactApprox};
use hep_combine::krylov::{fit_krylov, KrylovOptions};
use hep_combine::lbfgs::{self, Options};
use hep_combine::pulls::{compat_asym, diff_pull_asym, prior_of, PullValue};
use hep_combine::robust_hesse::{
    apply, robust_hesse, robust_hesse_with_protected, RobustHesseResult,
};
use hep_combine::zscore::bin_z;
use hep_combine::Model;
use nalgebra::DMatrix;

const FREE: (f64, f64) = (f64::NEG_INFINITY, f64::INFINITY);

fn quiet(_: &str) {}

/// A counting experiment with one signal and one background.
fn counting(observed: &str, signal: &str, background: &str, nuisances: &str) -> Model {
    let text = format!(
        "imax 1\njmax 1\nkmax *\n---\nbin a\nobservation {observed}\n---\nbin a a\nprocess s b\n\
         process 0 1\nrate {signal} {background}\n---\n{nuisances}\n"
    );
    let card = parse("hostile.txt", &text).unwrap_or_else(|e| panic!("{e}\n{text}"));
    Model::new(&card, None).unwrap_or_else(|e| panic!("{e}\n{text}"))
}

fn value(fit: &FitResult, name: &str) -> f64 {
    let at = fit.names.iter().position(|n| n == name);
    fit.values[at.unwrap_or_else(|| panic!("{name} is not in the fit"))]
}

/// No point near the fit's has a lower NLL, whichever parameters move.
fn assert_is_minimum(model: &Model, fit: &FitResult, what: &str) {
    assert!(fit.converged, "{what}: {}", fit.message);
    let free: Vec<usize> = fit.names.iter().map(|n| model.index(n).unwrap()).collect();
    let mut state = 12345_u64;
    for size in [1e-3, 1e-2, 0.1, 1.0] {
        for _ in 0..200 {
            let mut x = fit.point.clone();
            for &k in &free {
                state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
                let direction = (state >> 33) as f64 / (1_u64 << 30) as f64 - 1.0;
                let (lo, hi) = model.bounds[k];
                x[k] = (x[k] + size * direction).clamp(lo, hi);
            }
            let nll = model.nll(&x);
            assert!(
                nll.is_nan() || nll >= fit.nll - 1e-7,
                "{what}: {nll} at {x:?} is below the fit's {}",
                fit.nll
            );
        }
    }
}

#[test]
fn counting_experiments_at_the_edges_have_the_right_best_fit() {
    // (observed, signal, background, best r)
    for (observed, signal, background, best) in [
        ("0", "3", "1e-9", 0.0),
        ("0", "3", "9", 0.0),
        ("1", "3", "9", 0.0),
        ("9", "3", "9", 0.0),
        ("12", "3", "9", 1.0),
        ("10.5", "3", "9", 0.5),
        ("3", "3", "1e-9", 1.0),
        ("1e8", "1e7", "9e7", 1.0),
        ("1e-3", "1e-3", "1e-9", 1.0),
    ] {
        let model = counting(observed, signal, background, "");
        let result = fit(&model, &[], None, &quiet).unwrap();
        let what = format!("{observed} observed, {signal} r + {background} expected");
        assert_is_minimum(&model, &result, &what);
        let r = value(&result, "r");
        assert!((r - best).abs() < 1e-5, "{what}: r = {r}");
    }
}

#[test]
fn extreme_uncertainties_still_have_a_minimum() {
    for nuisances in [
        "u lnN - 1000",
        "u lnN - 0.001/1000",
        "u lnN - 0.5/0.5",
        "u lnN - 1.000001",
        "u lnN 3 0.3\nv lnN 0.3 3",
        "u gmN 1 - 9",
        "u gmN 1000000 - 9e-6",
        "u trG - 0.9",
    ] {
        let model = counting("10", "3", "9", nuisances);
        let result = fit(&model, &[], None, &quiet).unwrap();
        assert_is_minimum(&model, &result, nuisances);
        assert!(value(&result, "r").is_finite(), "{nuisances}");
    }
    // Any background from 9/50 to 450 is as good, so r is not measured: the fit reaches the minimum and says so.
    let model = counting("10", "3", "9", "u lnU - 50");
    let result = fit(&model, &[], None, &quiet).unwrap();
    let expected: f64 = model.cell_yields(&result.point).iter().sum();
    assert!((expected - 10.0).abs() < 1e-4, "{expected}");
    assert!(!result.converged && result.message.contains("not positive definite"));
}

/// Two parameters with the same effect: the data fix their sum only, and the constraints share it equally.
#[test]
fn parameters_that_do_the_same_share_the_pull() {
    let model = counting("20", "1", "9", "u lnN - 1.2\nv lnN - 1.2");
    let fixed = [("r".to_string(), 0.0)];
    let result = fit(&model, &fixed, None, &quiet).unwrap();
    assert_is_minimum(&model, &result, "two equal nuisance parameters");
    let (u, v) = (value(&result, "u"), value(&result, "v"));
    assert!(u > 0.5 && (u - v).abs() < 1e-6, "u = {u}, v = {v}");
}

/// Two free normalizations of one process: any split of the product is as good. The fit must say so or give errors
/// that are not finite or huge, but it must not claim a well-measured value.
#[test]
fn a_direction_without_information_is_not_reported_as_measured() {
    let model = counting(
        "20",
        "1",
        "9",
        "x rateParam a b 1 [0,10]\ny rateParam a b 1 [0,10]",
    );
    let fixed = [("r".to_string(), 0.0)];
    let result = fit(&model, &fixed, None, &quiet).unwrap();
    let product = value(&result, "x") * value(&result, "y") * 9.0;
    assert!((product - 20.0).abs() < 1e-4, "{product}");
    let smallest = result.eigenvalues.iter().copied().fold(f64::MAX, f64::min);
    let largest = result.eigenvalues.iter().copied().fold(0.0, f64::max);
    let is_flagged = !result.converged || result.errors.iter().any(|e| e.is_nan() || *e >= 1.0);
    assert!(
        is_flagged || smallest < 1e-5 * largest,
        "eigenvalues {:?}, errors {:?}",
        result.eigenvalues,
        result.errors
    );
}

#[test]
fn starting_points_outside_the_model_do_not_end_as_converged_nonsense() {
    let model = counting("12", "3", "9", "u lnN - 1.1");
    let n = model.initial.len();
    let best = fit(&model, &[], None, &quiet).unwrap();
    for start in [1e300, -1e300, 1e6, -1e6, f64::NAN, f64::INFINITY] {
        match fit(&model, &[], Some(&vec![start; n]), &quiet) {
            Err(_) => {}
            Ok(result) if result.converged => {
                assert!((result.nll - best.nll).abs() < 1e-6, "from {start}");
            }
            Ok(result) => assert!(!result.message.is_empty(), "from {start}"),
        }
    }
    assert!(fit(&model, &[("nobody".into(), 0.0)], None, &quiet).is_err());
}

fn quadratic(x: &[f64]) -> (f64, Vec<f64>) {
    let f = x.iter().map(|v| (v - 3.0) * (v - 3.0)).sum();
    (f, x.iter().map(|v| 2.0 * (v - 3.0)).collect())
}

#[test]
fn the_descent_never_calls_a_function_that_is_not_finite_converged() {
    let hessian = DMatrix::identity(2, 2) * 2.0;
    let nan = f64::NAN;
    for (f, gradient) in [
        (nan, vec![nan, nan]),
        (1.0, vec![nan, 0.0]),
        (nan, vec![0.0, 0.0]),
        (f64::INFINITY, vec![1.0, 1.0]),
    ] {
        let mut broken = |_: &[f64]| (f, gradient.clone());
        let options = Options::default();
        let start = [0.0, 0.0];
        let plain = lbfgs::minimize(&mut broken, &start, &[FREE; 2], &options);
        let with_metric =
            lbfgs::minimize_preconditioned(&mut broken, &start, &[FREE; 2], &options, &hessian);
        for outcome in [plain, with_metric] {
            let message = &outcome.message;
            assert!(!message.starts_with("CONV"), "{f} {gradient:?}: {message}");
            assert_eq!(outcome.x, start);
        }
    }
}

#[test]
fn the_descent_stays_inside_odd_boxes() {
    let inf = f64::INFINITY;
    for (bounds, start, best) in [
        ([(0.0, 1.0), (5.0, 9.0)], [0.5, 6.0], [1.0, 5.0]),
        ([(2.0, 2.0), (-inf, inf)], [2.0, 0.0], [2.0, 3.0]),
        ([(-inf, 0.0), (4.0, inf)], [-1.0, 1e6], [0.0, 4.0]),
        ([(0.0, 1.0), (-1.0, 1.0)], [1.0, 1.0], [1.0, 1.0]),
    ] {
        let hessian = DMatrix::identity(2, 2) * 2.0;
        let is_inside = |x: &[f64]| {
            let pairs = x.iter().zip(&bounds);
            pairs.into_iter().all(|(x, (lo, hi))| lo <= x && x <= hi)
        };
        let mut objective = |x: &[f64]| {
            assert!(is_inside(x), "evaluated at {x:?}, outside {bounds:?}");
            quadratic(x)
        };
        let options = Options::default();
        let plain = lbfgs::minimize(&mut objective, &start, &bounds, &options);
        let with_metric =
            lbfgs::minimize_preconditioned(&mut objective, &start, &bounds, &options, &hessian);
        for outcome in [plain, with_metric] {
            for (x, best) in outcome.x.iter().zip(best) {
                assert!((x - best).abs() < 1e-7, "{bounds:?}: {:?}", outcome.x);
            }
        }
    }
}

/// A likelihood that ends in a wall (ln of a negative yield) right next to the minimum.
#[test]
fn a_wall_next_to_the_minimum_does_not_stop_the_descent() {
    let mut walled = |x: &[f64]| {
        if x[0] <= 0.0 {
            return (f64::INFINITY, vec![f64::NAN]);
        }
        (x[0] - 1e-6 * x[0].ln(), vec![1.0 - 1e-6 / x[0]])
    };
    let outcome = lbfgs::minimize(&mut walled, &[5.0], &[FREE], &Options::default());
    assert!((outcome.x[0] - 1e-6).abs() < 1e-9, "{outcome:?}");
}

#[test]
fn minimising_nothing_works() {
    let model = counting("12", "3", "9", "u lnN - 1.1");
    let fixed = [("r".to_string(), 1.0), ("u".to_string(), 0.0)];
    let result = minimize(&model, &fixed, None, None).unwrap();
    let (r, u) = (model.index("r").unwrap(), model.index("u").unwrap());
    assert_eq!((result.point[r], result.point[u]), (1.0, 0.0));
    assert_eq!(result.nll, model.nll(&result.point));
    let result = fit(&model, &fixed, None, &quiet).unwrap();
    assert!(result.names.is_empty() && result.converged);
}

/// Of a parabola, the finite differences are exact: the covariance is the inverse of its matrix.
#[test]
fn robust_hesse_inverts_a_badly_scaled_parabola() {
    let scales = [1e-6, 1.0, 1e5];
    let rho = 0.99;
    let nll = |x: &[f64]| {
        let y: Vec<f64> = x.iter().zip(scales).map(|(x, s)| (x - s) / s).collect();
        let pair = (y[0] * y[0] - 2.0 * rho * y[0] * y[1] + y[1] * y[1]) / (1.0 - rho * rho);
        0.5 * (pair + y[2] * y[2])
    };
    // (first steps that are far too small, far too large or unusable)
    for steps in [[1e-9, 1e-4, 1.0], [1.0, 1e4, 1e9], [f64::NAN, 0.0, -1.0]] {
        let result = robust_hesse(&nll, &scales, &steps, &[FREE; 3]);
        assert!(result.removed.is_empty(), "{steps:?}");
        for (error, scale) in result.errors.iter().zip(scales) {
            assert!((error / scale - 1.0).abs() < 1e-4, "{steps:?}: {result:?}");
        }
        let correlation = result.covariance[(0, 1)] / (result.errors[0] * result.errors[1]);
        assert!((correlation - rho).abs() < 1e-4, "{steps:?}: {correlation}");
    }
}

#[test]
fn robust_hesse_leaves_out_what_it_cannot_vary() {
    let parabola = |x: &[f64]| 0.5 * x[0] * x[0];
    let x = [0.0, 0.0];
    // the second variable does nothing, has no room, or leads to nothing finite
    let flat = robust_hesse(&parabola, &x, &[1.0; 2], &[FREE; 2]);
    let held = robust_hesse(&parabola, &x, &[1.0; 2], &[FREE, (0.0, 0.0)]);
    let walled = |x: &[f64]| parabola(x) + if x[1] == 0.0 { 0.0 } else { f64::NAN };
    let walled = robust_hesse(&walled, &x, &[1.0; 2], &[FREE; 2]);
    for result in [flat, held, walled] {
        assert_eq!(result.removed, [1]);
        assert!((result.errors[0] - 1.0).abs() < 1e-6, "{result:?}");
        assert_eq!(result.errors[1], 0.0);
    }

    let nowhere = robust_hesse(&|_| f64::NAN, &x, &[1.0; 2], &[FREE; 2]);
    assert!(nowhere.errors.iter().all(|e| e.is_nan()));
    let nothing = robust_hesse(&|_| 1.0, &[], &[], &[]);
    assert!(nothing.errors.is_empty() && nothing.removed.is_empty());
}

/// A saddle: Combine removes the variable that makes the Hessian indefinite, unless it is protected.
#[test]
fn robust_hesse_removes_a_saddle_but_no_protected_variable() {
    let saddle = |x: &[f64]| 0.5 * (x[0] * x[0] + x[1] * x[1]) + 3.0 * x[0] * x[1];
    let x = [0.0, 0.0];
    for protected in [0, 1] {
        let result = robust_hesse_with_protected(&saddle, &x, &[1.0; 2], &[FREE; 2], &[protected]);
        assert_eq!(result.removed, [1 - protected]);
        assert!((result.errors[protected] - 1.0).abs() < 1e-6, "{result:?}");
    }
    let result = robust_hesse_with_protected(&saddle, &x, &[1.0; 2], &[FREE; 2], &[0, 1]);
    assert!(result.removed.is_empty());
}

#[test]
fn a_robust_hesse_file_that_does_not_fit_is_refused() {
    let names = || vec!["r".to_string(), "u".to_string()];
    let unit = DMatrix::identity(2, 2);
    let build = |values: Vec<f64>, covariance: &DMatrix<f64>| {
        RobustHesseResult::from_parts(names(), values, covariance, 0, Vec::new())
    };
    assert!(build(vec![1.0], &unit).is_err());
    assert!(build(vec![1.0, f64::NAN], &unit).is_err());
    assert!(build(vec![1.0, 0.0], &DMatrix::identity(3, 3)).is_err());
    assert!(build(vec![1.0, 0.0], &(-&unit)).is_err());
    assert!(build(vec![1.0, 0.0], &(&unit * f64::INFINITY)).is_err());

    let good = build(vec![1.0, 0.0], &unit).unwrap();
    let mut cut = good.clone();
    cut.covariance.pop();
    assert!(cut.validate().is_err());
    let mut negative = good.clone();
    negative.errors[0] = -1.0;
    assert!(negative.validate().is_err());

    let model = counting("12", "3", "9", "u lnN - 1.1\nw lnN - 1.05");
    let mut result = fit(&model, &[], None, &quiet).unwrap();
    let before = result.errors.clone();
    let refusal = good.apply_to_fit(&mut result).unwrap_err();
    assert!(refusal.contains("'w'"), "{refusal}");
    assert_eq!(result.errors, before);
}

#[test]
fn robust_hesse_of_a_model_agrees_with_the_fit_where_the_likelihood_is_a_parabola() {
    let model = counting("1000000", "100000", "900000", "u lnN - 1.001");
    let mut result = fit(&model, &[], None, &quiet).unwrap();
    let hesse = result.errors.clone();
    assert!(apply(&model, &mut result, &quiet) > 0);
    for (robust, hesse) in result.errors.iter().zip(&hesse) {
        assert!((robust / hesse - 1.0).abs() < 1e-3, "{robust} {hesse}");
    }
}

/// The exact interval needs a time that grows with the square root of the count: 1e18 did not end within minutes.
#[test]
fn poisson_intervals_of_absurd_counts_are_quick_and_continuous() {
    for n in [1e11, 1e15, 1e18, 1e100, 1e300] {
        let (lo, hi) = garwood(n);
        assert!((lo / f64::sqrt(n) - 1.0).abs() < 1e-5, "{n}: {lo}");
        assert!((hi / f64::sqrt(n) - 1.0).abs() < 1e-5, "{n}: {hi}");
    }
    // both sides of the count at which the limit for large counts takes over
    let (below, above) = (garwood(1e10), garwood(1e10 * (1.0 + 1e-15)));
    assert!(
        (below.0 / above.0 - 1.0).abs() < 1e-5,
        "{below:?} {above:?}"
    );
    assert!(
        (below.1 / above.1 - 1.0).abs() < 1e-5,
        "{below:?} {above:?}"
    );

    for n in [-1.0, f64::NAN, f64::INFINITY] {
        assert!(try_garwood(n).is_err() && try_data_error(n).is_err());
        assert!(garwood(n).0.is_nan());
    }
    let (lo, hi) = garwood(0.0);
    assert!(lo == 0.0 && (hi - 1.841).abs() < 1e-3);

    let model = counting("10", "3", "9", "u gmN 1000000000000 - 9e-12");
    let prior = prior_of(&model, model.index("u").unwrap());
    assert!((prior.sigma_lo / 1e6 - 1.0).abs() < 1e-5, "{prior:?}");
    assert!((prior.sigma_hi / 1e6 - 1.0).abs() < 1e-5, "{prior:?}");
}

#[test]
fn z_scores_of_odd_bins_have_the_right_sign() {
    assert_eq!(bin_z(0.0, 0.0, 0.0).0, 0.0);
    assert!(bin_z(3.0, 0.0, 0.0).0 > 5.0);
    assert!(bin_z(0.0, 50.0, 0.0).0 < -5.0);
    assert!(bin_z(0.0, 1e-300, 1e-300).0.abs() < 1e-9);
    assert_eq!(bin_z(10.0, 10.0, 1e9).0, 0.0);
    for (n, b, s) in [
        (f64::NAN, 1.0, 1.0),
        (-1.0, 1.0, 1.0),
        (1.0, f64::INFINITY, 1.0),
        (1.0, 1.0, f64::NAN),
    ] {
        assert!(bin_z(n, b, s).0.is_nan(), "{n} {b} {s}");
    }
}

#[test]
fn pulls_without_a_meaning_say_so() {
    let nan = f64::NAN;
    assert_eq!(
        diff_pull_asym(nan, 0.5, 0.5, 0.0, 1.0, 1.0),
        PullValue::Invalid
    );
    assert_eq!(
        diff_pull_asym(0.3, 0.5, 0.5, 0.0, 0.0, 0.0),
        PullValue::Unconstrained
    );
    // a fit that is no better than the prior, or worse
    for error in [1.0, 1.5] {
        for pull in [
            diff_pull_asym(0.3, error, error, 0.0, 1.0, 1.0),
            compat_asym(0.3, error, error, 0.0, 1.0, 1.0).pull,
        ] {
            assert_eq!(pull, PullValue::NotConstrained { sigma_ratio: error });
        }
    }
    let pull = compat_asym(0.3, 0.0, 0.0, 0.0, 1.0, 1.0);
    assert_eq!(pull.pull, PullValue::Invalid);
}

/// The background-only model is impossible where data are observed and nothing but signal is expected.
#[test]
fn an_impossible_background_is_an_error_or_flagged_not_a_number() {
    let model = counting("3", "3", "9", "u lnN 1.1 -\nx rateParam a b 1 [0,10]");
    let fixed = [("r".to_string(), 0.0), ("x".to_string(), 0.0)];
    match fit(&model, &fixed, None, &quiet) {
        Ok(result) => assert!(!result.converged, "{}", result.message),
        Err(e) => assert!(!e.to_string().is_empty()),
    }
    // (the same failure from the same place is one entry, reached twice)
    let start = vec![0.0; model.initial.len()];
    let minima = find_minima_from(&model, &fixed, &[start.clone(), start], &quiet).unwrap();
    assert_eq!(minima.len(), 1);
    assert_eq!(minima[0].starts, 2);

    let best = fit(&model, &[], None, &quiet).unwrap();
    let mut infinite = best.clone();
    infinite.nll = f64::INFINITY;
    infinite.point = model.initial.clone();
    for name in ["r", "x"] {
        infinite.point[model.index(name).unwrap()] = 0.0;
    }
    assert!(profile_interval(&model, "u", &infinite, 0.5).is_err());
    assert!(profile_interval(&model, "nobody", &best, 0.5).is_err());
    for rise in [0.0, -1.0, f64::NAN, f64::INFINITY] {
        assert!(profile_interval(&model, "r", &best, rise).is_err());
    }
    let empty = FitResult::empty();
    assert!(empty.names.is_empty() && !empty.converged);
}

/// The interval of r alone in a counting experiment without nuisances solves a known equation.
#[test]
fn profile_intervals_solve_the_likelihood_equation() {
    let model = counting("12", "3", "9", "");
    let best = fit(&model, &[], None, &quiet).unwrap();
    let [lo, r, hi] = profile_interval(&model, "r", &best, 0.5).unwrap();
    assert!((r - 1.0).abs() < 1e-5);
    let nll = |r: f64| 3.0 * r + 9.0 - 12.0 * (3.0 * r + 9.0).ln();
    assert!((nll(hi) - nll(1.0) - 0.5).abs() < 1e-5, "{hi}");
    // (the lower side ends at r = 0, unless the likelihood falls enough before it)
    let expected = if nll(0.0) - nll(1.0) < 0.5 { 0.0 } else { 0.5 };
    assert!(
        lo == expected || (nll(lo) - nll(1.0) - 0.5).abs() < 1e-5,
        "{lo}"
    );
}

#[test]
fn impacts_of_impossible_requests_are_refused() {
    let model = counting("12", "3", "9", "u lnN - 1.1");
    let nobody = ["nobody".to_string()];
    assert!(impacts(&model, 0.0, &nobody, None, &quiet).is_err());
    assert!(impacts(&model, f64::NAN, &[], None, &quiet).is_err());
    assert!(impacts(&model, 0.0, &[], Some(f64::NAN), &quiet).is_err());
    let approx = ImpactApprox::Profile;
    assert!(impacts_for_poi(&model, "nobody", None, &[], None, approx, &quiet).is_err());
    // a card with nothing to study
    let model = counting("12", "3", "9", "");
    if let Ok(result) = impacts(&model, 0.0, &[], None, &quiet) {
        assert!(result.params.is_empty());
    }
}

#[test]
fn diagnostics_work_without_data_and_without_nuisance_parameters() {
    for (observed, background, nuisances) in [
        ("0", "9", ""),
        ("0", "0.001", "u lnN - 1.5"),
        ("12", "9", ""),
        ("1e6", "9", "u lnN - 1.5"),
    ] {
        let model = counting(observed, "3", background, nuisances);
        for toys in [0, 20] {
            let options = FitDiagnosticsOptions {
                toys,
                save_normalizations: true,
                robust_hesse: toys > 0,
                ..FitDiagnosticsOptions::default()
            };
            let what = format!("{observed} on {background}, '{nuisances}', {toys} draws");
            let diagnostics = fit_diagnostics_options(&model, &options, &quiet)
                .unwrap_or_else(|e| panic!("{what}: {e}"));
            assert!(diagnostics.fit_b.result.nll.is_finite(), "{what}");
            let text = diagnostics.to_json().to_string();
            assert!(text.contains("fit_b"), "{what}");
        }
    }
}

/// The second derivative of `a^e` for `e` is NaN for a negative `a`. The Krylov fit then judges its steps by the NLL
/// alone, instead of making them ever smaller.
#[test]
fn a_krylov_fit_goes_on_where_a_second_derivative_is_not_finite() {
    let nuisances =
        "lumi lnN 1.05 1.05\na extArg -2 [-5,5]\ne extArg 2 [0,5]\nf rateParam a s (@0^@1) a,e";
    let model = counting("20", "1", "10", nuisances);
    let fit = fit_krylov(&model, &[], None, &KrylovOptions::default(), &quiet).unwrap();
    // r a² = 10 fits the data without a pull
    let (r, a) = (fit.value("r").unwrap(), fit.value("a").unwrap());
    assert!((r * a * a - 10.0).abs() < 1e-5, "r = {r}, a = {a}");
    assert!(fit.value("lumi").unwrap().abs() < 1e-6);
    assert!(fit.outer_iters < 60, "{} iterations", fit.outer_iters);
}
