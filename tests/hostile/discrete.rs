//! Parametric models and discrete profiling: data, constraints, fits, scans, model averages and bias studies.

use hep_combine::discrete::*;
use hep_combine::fit::Rng;
use hep_combine::formula;
use hep_combine::parametric::*;
use hep_combine::pdfs::{Exponential, Gaussian, ParamRef, Pdf, Uniform};

const STRATEGIES: [EnvelopeStrategy; 4] = [
    EnvelopeStrategy::Auto,
    EnvelopeStrategy::Exhaustive,
    EnvelopeStrategy::CoordDescent,
    EnvelopeStrategy::BranchAndBound,
];

fn quiet(_: &str) {}

fn uniform() -> Pdf {
    Pdf::Uniform(Uniform::new_1d(0))
}

fn exponential(lambda: ParamRef) -> Pdf {
    Pdf::Exponential(Exponential { obs_idx: 0, lambda })
}

fn gaussian(mean: f64, sigma: f64) -> Pdf {
    Pdf::Gaussian(Gaussian {
        obs_idx: 0,
        mean: ParamRef::Const(mean),
        sigma: ParamRef::Const(sigma),
    })
}

fn component(name: &str, pdf: Pdf, yield_ref: ParamRef) -> ParamComponent {
    ParamComponent {
        name: name.into(),
        pdf,
        yield_ref,
        is_signal: name == "signal",
    }
}

fn unbinned(name: &str, x: Vec<f64>, components: Vec<ParamComponent>) -> ParametricChannel {
    ParametricChannel::Unbinned {
        name: name.into(),
        observables: vec!["x".into()],
        domain: vec![(0.0, 1.0)],
        components,
        data: UnbinnedDataset::from_1d("x", x).unwrap(),
        masked: false,
        extended: true,
    }
}

/// `n` events spread evenly over (0, 1).
fn even(n: usize) -> Vec<f64> {
    (0..n).map(|i| (i as f64 + 0.5) / n as f64).collect()
}

/// `n` events that fall off as exp(-`rate` x) over (0, 1), without fluctuations.
fn falling(n: usize, rate: f64) -> Vec<f64> {
    let at = |u: f64| -(1.0 - u * (1.0 - (-rate).exp())).ln() / rate;
    even(n).into_iter().map(at).collect()
}

/// `n` events of a uniform density whose yield is the only parameter: a counting experiment.
fn counting(n: usize, bounds: (f64, f64)) -> ParametricModel {
    let mut model = ParametricModel::new();
    let events = model.add_poi("n", 10.0, bounds).unwrap();
    let all = component("signal", uniform(), ParamRef::Param(events));
    model
        .add_channel(unbinned("c", even(n), vec![all]))
        .unwrap();
    model
}

/// `n_channels` channels with a peak and a falling background, each of which may be exponential, flat or fixed.
fn envelope(n_channels: usize) -> DiscreteModel {
    let mut model = ParametricModel::new();
    let r = model.add_poi("r", 1.0, (-5.0, 20.0)).unwrap();
    let mut slots = Vec::new();
    for c in 0..n_channels {
        let events = model.add_param(format!("b{c}"), 100.0, (0.0, 1000.0));
        let slope = model.add_param(format!("slope{c}"), -1.0, (-20.0, 20.0));
        let background = exponential(ParamRef::Param(slope.unwrap()));
        let signal = ParamRef::from_expr_str("10 * @0", vec![r]).unwrap();
        let components = vec![
            component("signal", gaussian(0.4, 0.05), signal),
            component(
                "background",
                background.clone(),
                ParamRef::Param(events.unwrap()),
            ),
        ];
        let mut x = falling(100 + 30 * c, 2.0 + c as f64);
        x.extend([0.36, 0.38, 0.39, 0.4, 0.4, 0.41, 0.43, 0.45]);
        let channel = model.add_channel(unbinned(&format!("c{c}"), x, components));
        let candidates = vec![
            DiscreteCandidate::new("exponential", background),
            DiscreteCandidate::new("flat", uniform()),
            DiscreteCandidate::new("steep", exponential(ParamRef::Const(-9.0))),
        ];
        slots.push(DiscreteSlot::new(
            format!("i{c}"),
            channel.unwrap(),
            1,
            candidates,
        ));
    }
    DiscreteModel::new(model, slots).unwrap()
}

fn assert_close(value: f64, expected: f64, tolerance: f64) {
    assert!(
        (value - expected).abs() <= tolerance,
        "{value} instead of {expected}"
    );
}

/// Checks that every case is an error that contains the given words.
fn assert_errors<T: std::fmt::Debug>(cases: Vec<(&str, Result<T, String>)>) {
    for (words, result) in cases {
        let error = result.expect_err(words);
        assert!(
            error.contains(words),
            "'{error}' does not contain '{words}'"
        );
    }
}

#[test]
fn data_with_wrong_lengths_or_numbers_are_refused() {
    let from_1d = |x: &[f64]| UnbinnedDataset::from_1d("x", x.to_vec());
    let weighted = |w: &[f64]| from_1d(&[0.1, 0.2])?.with_weights(w.to_vec());
    let two = |x: Vec<Vec<f64>>| UnbinnedDataset::from_columns(vec!["x".into(), "y".into()], x);
    assert_errors(vec![
        (
            "at least one observable",
            UnbinnedDataset::from_columns(vec![], vec![]),
        ),
        ("does not match columns length", two(vec![vec![1.0]])),
        (
            "does not match column 0 length",
            two(vec![vec![1.0], vec![]]),
        ),
        ("non-finite value NaN at event 1", from_1d(&[0.1, f64::NAN])),
        ("does not match event count (2)", weighted(&[1.0])),
        (
            "non-finite weight inf at event 0",
            weighted(&[f64::INFINITY, 1.0]),
        ),
    ]);

    let binned = |edges: &[f64], counts: &[f64]| {
        BinnedParametricData::new("x", edges.to_vec(), counts.to_vec())
    };
    assert_errors(vec![
        ("at least 2 bin edges", binned(&[], &[])),
        ("at least 2 bin edges", binned(&[1.0], &[])),
        ("strictly increasing", binned(&[0.0, 1.0, 1.0], &[1.0, 1.0])),
        ("strictly increasing", binned(&[0.0, f64::NAN], &[1.0])),
        (
            "does not match bin count (1)",
            binned(&[0.0, 1.0], &[1.0, 2.0]),
        ),
        ("must be finite >= 0, got -1", binned(&[0.0, 1.0], &[-1.0])),
        (
            "must be finite >= 0",
            binned(&[0.0, 1.0], &[2.0]).and_then(|d| d.with_sumw2(vec![f64::NAN])),
        ),
    ]);
}

#[test]
fn parameters_need_a_new_name_a_finite_value_and_ordered_bounds() {
    let mut model = counting(3, (0.0, 100.0));
    assert_errors(vec![
        ("already exists", model.add_param("n", 0.0, (0.0, 1.0))),
        (
            "must be finite, got NaN",
            model.add_param("a", f64::NAN, (0.0, 1.0)),
        ),
        (
            "invalid bounds [1, 0]",
            model.add_param("a", 0.0, (1.0, 0.0)),
        ),
        ("invalid bounds", model.add_param("a", 0.0, (f64::NAN, 1.0))),
        (
            "must be finite, got inf",
            model.add_constant_param("a", f64::INFINITY),
        ),
    ]);
    assert_eq!(model.names, ["n"]);
    assert!(model
        .add_param("a", 0.0, (f64::NEG_INFINITY, f64::INFINITY))
        .is_ok());
}

#[test]
fn constraints_need_known_parameters_and_positive_widths() {
    let mut model = counting(3, (0.0, 100.0));
    let sum = || formula::parse("@0 + @1").unwrap();
    assert_errors(vec![
        (
            "constraint parameter",
            model.add_gaussian_constraint(1, 0.0, 1.0),
        ),
        ("sigma_down=0", model.add_gaussian_constraint(0, 0.0, 0.0)),
        (
            "sigma_up=NaN",
            model.add_asym_gaussian_constraint(0, 0.0, 1.0, f64::NAN),
        ),
        (
            "mean=inf",
            model.add_gaussian_constraint(0, f64::INFINITY, 1.0),
        ),
    ]);
    assert_errors(vec![
        (
            "sigma must be finite > 0",
            model.add_formula_constraint("f", sum(), vec![0, 0], -1.0),
        ),
        (
            "references @1 but only 1 args",
            model.add_formula_constraint("f", sum(), vec![0], 1.0),
        ),
        (
            "formula constraint parameter",
            model.add_formula_constraint("f", sum(), vec![0, 7], 1.0),
        ),
    ]);
    let poisson = |mean: usize, obs: f64| CountConstraint::poisson("p", ParamRef::Param(mean), obs);
    let mut heavy = poisson(0, 1.0);
    heavy.weight = f64::NAN;
    assert_errors(vec![
        (
            "invalid observed value -1",
            model.add_count_constraint(poisson(0, -1.0)),
        ),
        (
            "invalid observed value NaN",
            model.add_count_constraint(poisson(0, f64::NAN)),
        ),
        ("invalid weight NaN", model.add_count_constraint(heavy)),
        (
            "count constraint",
            model.add_count_constraint(poisson(5, 1.0)),
        ),
    ]);
    let both = |covariance: &[f64]| {
        let vars = vec![ParamRef::Param(0), ParamRef::Param(0)];
        MultiVarGaussianConstraint::from_covariance("m", vars, vec![0.0, 0.0], covariance)
    };
    assert_errors(vec![
        (
            "empty vars",
            MultiVarGaussianConstraint::from_covariance("m", vec![], vec![], &[]),
        ),
        ("finite entries, got 3", both(&[1.0, 0.0, 1.0])),
        ("not symmetric", both(&[1.0, 0.5, 0.0, 1.0])),
        ("not positive definite", both(&[1.0, 1.0, 1.0, 1.0])),
        ("not positive definite", both(&[1.0, 2.0, 2.0, 1.0])),
    ]);
    assert!(model.constraints.is_empty() && model.formula_constraints.is_empty());
    assert!(model.count_constraints.is_empty() && model.multivar_constraints.is_empty());
}

#[test]
fn channels_without_a_domain_or_a_component_are_refused() {
    let mut model = counting(3, (0.0, 100.0));
    let one = || vec![component("signal", uniform(), ParamRef::Param(0))];
    let with_domain = |bounds: Vec<(f64, f64)>| {
        let mut channel = unbinned("d", even(2), one());
        if let ParametricChannel::Unbinned { domain, .. } = &mut channel {
            *domain = bounds;
        }
        channel
    };
    let unknown = vec![component("signal", uniform(), ParamRef::Param(9))];
    assert_errors(vec![
        (
            "requires >= 1 component",
            model.add_channel(unbinned("d", even(2), vec![])),
        ),
        ("domain length (0)", model.add_channel(with_domain(vec![]))),
        (
            "domain length (2)",
            model.add_channel(with_domain(vec![(0.0, 1.0); 2])),
        ),
        (
            "invalid domain[0] = [1, 1]",
            model.add_channel(with_domain(vec![(1.0, 1.0)])),
        ),
        (
            "invalid domain[0]",
            model.add_channel(with_domain(vec![(0.0, f64::INFINITY)])),
        ),
        ("signal", model.add_channel(unbinned("d", even(2), unknown))),
    ]);
    assert_eq!(model.channels.len(), 1);
}

#[test]
fn events_outside_the_domain_do_not_count() {
    let mut model = ParametricModel::new();
    let n = model.add_poi("n", 1.0, (0.0, 100.0)).unwrap();
    let all = component("signal", uniform(), ParamRef::Param(n));
    let events = vec![-0.1, 0.0, 0.5, 1.0, 1.0 + 1e-9, 1e300];
    model.add_channel(unbinned("c", events, vec![all])).unwrap();
    assert_eq!(model.warnings.len(), 1);
    // the three events within [0, 1], with both ends
    assert_close(model.nll(&[3.0]), 3.0 - 3.0 * 3.0_f64.ln(), 1e-12);
}

#[test]
fn a_count_is_estimated_by_itself_even_without_events() {
    for n in [1, 25, 4000] {
        let fit = fit_parametric(&counting(n, (0.0, 1e5)), &[], None, &quiet).unwrap();
        let n = n as f64;
        assert_close(fit.point[0], n, 1e-3 * n.sqrt());
        assert_close(fit.covariance[0].sqrt(), n.sqrt(), 1e-3 * n.sqrt());
    }
    let fit = fit_parametric(&counting(0, (0.0, 50.0)), &[], None, &quiet).unwrap();
    assert_eq!((fit.point[0], fit.nll), (0.0, 0.0));
}

#[test]
fn a_model_with_every_parameter_fixed_is_only_evaluated() {
    let model = counting(4, (0.0, 100.0));
    let fixed = [("n".to_string(), 5.0)];
    let fit = fit_parametric(&model, &fixed, None, &quiet).unwrap();
    assert!(fit.converged && fit.names.is_empty() && fit.covariance.is_empty());
    assert_close(fit.nll, 5.0 - 4.0 * 5.0_f64.ln(), 1e-12);
}

#[test]
fn fits_of_many_events_with_parameters_at_their_bounds_end() {
    // Enough events for a parallel likelihood, and four components that the data do not have: the covariance needs the
    // gradient at the best point for each of them, from a function that is itself parallel.
    let mut model = ParametricModel::new();
    let mut components = Vec::new();
    for (i, pdf) in [
        uniform(),
        gaussian(0.2, 0.01),
        gaussian(0.4, 0.01),
        gaussian(0.6, 0.01),
        gaussian(0.8, 0.01),
    ]
    .into_iter()
    .enumerate()
    {
        let events = model
            .add_param(format!("n{i}"), 1000.0, (0.0, 1e5))
            .unwrap();
        components.push(component("b", pdf, ParamRef::Param(events)));
    }
    let is_apart = |x: &f64| {
        [0.2, 0.4, 0.6, 0.8]
            .iter()
            .all(|peak| (x - peak).abs() > 0.05)
    };
    let events: Vec<f64> = even(10_000).into_iter().filter(is_apart).collect();
    let n = events.len() as f64;
    model
        .add_channel(unbinned("c", events, components))
        .unwrap();
    for _ in 0..20 {
        let fit = fit_parametric(&model, &[], None, &quiet).unwrap();
        assert_close(fit.point[0], n, 0.01 * n);
        assert_eq!(fit.point[1..], [0.0; 4]);
        assert!(fit.errors[0].is_finite());
    }
}

#[test]
fn fits_refuse_unknown_names_bad_values_and_short_starts() {
    let model = counting(4, (0.0, 100.0));
    let fit = |name: &str, value: f64, start: Option<&[f64]>| {
        fit_parametric(&model, &[(name.into(), value)], start, &quiet)
    };
    assert!(fit("nothing", 1.0, None).is_err());
    assert!(fit("n", f64::NAN, None).is_err());
    assert!(fit("n", f64::INFINITY, None).is_err());
    assert!(fit("n", 1.0, Some(&[])).is_err());
    assert!(fit("n", 1.0, Some(&[1.0, 2.0])).is_err());
}

#[test]
fn fit_ranges_are_sorted_merged_and_checked() {
    let mut model = counting(100, (0.0, 1e4));
    model
        .set_fit_ranges(
            "c",
            &[(0.5, 0.75), (0.0, 0.2), (0.1, 0.25), (0.25, 0.25001)],
        )
        .unwrap();
    assert_eq!(
        model.fit_ranges_for("c"),
        Some(&[(0.0, 0.25001), (0.5, 0.75)][..])
    );
    assert_errors(vec![
        (
            "require finite lo < hi",
            model.set_fit_ranges("c", &[(0.0, 0.5), (0.7, 0.7)]),
        ),
        (
            "require finite lo < hi",
            model.set_fit_ranges("c", &[(f64::NAN, 0.5)]),
        ),
        (
            "undefined named range 'low'",
            model.set_fit_range_names("c", &["low"]),
        ),
        ("empty range list", model.set_fit_range_names("c", &[" , "])),
        (
            "channel 'd' not found",
            model.set_fit_range_names("d", &["low"]),
        ),
    ]);
    // half of the events of a flat density: the yield is still that of the whole domain
    model
        .set_fit_ranges("c", &[(0.0, 0.25), (0.5, 0.75)])
        .unwrap();
    let fit = fit_parametric(&model, &[], None, &quiet).unwrap();
    assert_close(fit.point[0], 100.0, 1e-2);
    model.set_fit_ranges("c", &[]).unwrap();
    assert_eq!(model.fit_ranges_for("c"), None);
}

#[test]
fn asimov_data_give_back_the_values_they_are_made_with() {
    let model = envelope(1).base;
    let truth = [2.0, 80.0, -3.0];
    let asimov = generate_asimov_parametric_at(&model, &truth).unwrap();
    let fit = fit_parametric(&asimov, &[], None, &quiet).unwrap();
    for (value, truth) in fit.point.iter().zip(truth) {
        assert_close(*value, truth, 1e-3 * truth.abs());
    }
    assert!(generate_asimov_parametric_at(&model, &truth[..2]).is_err());
    assert!(generate_asimov_parametric_at(&model, &[2.0, f64::NAN, -3.0]).is_err());
}

#[test]
fn toys_need_yields_that_are_not_negative() {
    let model = counting(4, (-100.0, 100.0));
    let mut rng = Rng::new(1);
    let empty = generate_toy_parametric(&model, &[0.0], &mut rng).unwrap();
    assert_close(empty.nll(&[7.0]), 7.0, 1e-12);
    for events in [-1.0, f64::NAN, f64::INFINITY] {
        let toy = generate_toy_parametric(&model, &[events], &mut rng);
        assert!(toy.unwrap_err().contains("invalid yield"));
    }
    assert!(generate_toy_parametric(&model, &[], &mut rng).is_err());
}

#[test]
fn scans_check_their_points_and_keep_their_order() {
    let model = counting(25, (0.0, 100.0));
    let scan = |points: &[f64]| profile_nll_1d_parametric(&model, "n", points, &[], &quiet);
    assert_eq!(scan(&[]).unwrap(), []);
    assert!(scan(&[1.0, f64::NAN]).is_err());
    let points = scan(&[36.0, 16.0, 36.0]).unwrap();
    for (&(x, height, _), expected) in points.iter().zip([36.0, 16.0, 36.0]) {
        assert_eq!(x, expected);
        assert_close(height, 2.0 * (x - 25.0 - 25.0 * (x / 25.0).ln()), 1e-6);
    }

    let grid = |min: f64, max: f64, n_points: usize| {
        let name = "n".into();
        let axis = ParametricPoiSpec {
            name,
            min,
            max,
            n_points,
        };
        multidim_grid_parametric(&model, &[axis], &[], &quiet).map(|grid| grid.axes)
    };
    assert_errors(vec![
        ("invalid range [2, 1]", grid(2.0, 1.0, 3)),
        ("invalid range", grid(0.0, f64::NAN, 3)),
        ("n_points must be >= 1", grid(0.0, 1.0, 0)),
        (
            "at least one",
            multidim_grid_parametric(&model, &[], &[], &quiet).map(|grid| grid.axes),
        ),
    ]);
    assert_eq!(grid(10.0, 30.0, 1).unwrap(), [[20.0]]);
}

#[test]
fn an_interval_ends_at_a_bound_that_cuts_it_off() {
    let single = |bounds: (f64, f64)| {
        let intervals = singles_parametric(&counting(25, bounds), &["n".into()], &[], &quiet);
        intervals.unwrap().remove(0)
    };
    let free = single((0.0, 100.0));
    assert!(!free.hit_lo_bound && !free.hit_hi_bound);
    for end in [free.lo_68, free.hi_68] {
        assert_close(end - 25.0 - 25.0 * (end / 25.0).ln(), 0.5, 1e-4);
    }
    let cut = single((22.0, 27.0));
    assert_eq!((cut.lo_68, cut.hi_68), (22.0, 27.0));
    assert!(cut.hit_lo_bound && cut.hit_hi_bound);
}

#[test]
fn slots_that_do_not_fit_the_model_are_refused() {
    let good = envelope(1);
    let changed = |change: &dyn Fn(&mut DiscreteSlot)| {
        let mut slot = good.slots[0].clone();
        change(&mut slot);
        DiscreteModel::new(good.base.clone(), vec![slot])
    };
    assert_errors(vec![
        ("cannot be empty", changed(&|slot| slot.index_name.clear())),
        (
            "correction must be finite >= 0",
            changed(&|slot| slot.correction = -0.5),
        ),
        (
            "correction must be finite >= 0",
            changed(&|slot| slot.correction = f64::NAN),
        ),
        (
            "channel_idx 1 out of range",
            changed(&|slot| slot.channel_idx = 1),
        ),
        (
            "component_idx 2 out of range",
            changed(&|slot| slot.component_idx = 2),
        ),
        (
            "at least one candidate",
            changed(&|slot| slot.candidates.clear()),
        ),
        (
            "default_index 3 out of range",
            changed(&|slot| slot.default_index = 3),
        ),
        (
            "frozen_index 9 out of range",
            changed(&|slot| slot.frozen_index = Some(9)),
        ),
        (
            "candidate 1 has an empty name",
            changed(&|slot| slot.candidates[1].name.clear()),
        ),
        (
            "invalid n_params NaN",
            changed(&|slot| slot.candidates[0].n_params = Some(f64::NAN)),
        ),
        (
            "references param index 8",
            changed(&|slot| slot.candidates[0].pdf = exponential(ParamRef::Param(8))),
        ),
        (
            "own_params index 8",
            changed(&|slot| slot.candidates[0].own_params = vec![8]),
        ),
    ]);
    let two = |change: &dyn Fn(&mut DiscreteSlot)| {
        let mut slots = vec![good.slots[0].clone(), good.slots[0].clone()];
        change(&mut slots[1]);
        DiscreteModel::new(good.base.clone(), slots)
    };
    assert_errors(vec![
        (
            "duplicate DiscreteSlot index_name 'i0'",
            two(&|slot| slot.component_idx = 0),
        ),
        (
            "multiple DiscreteSlots target",
            two(&|slot| slot.index_name = "other".into()),
        ),
    ]);
}

#[test]
fn combinations_need_one_known_candidate_per_slot() {
    let mut model = envelope(2);
    assert_eq!(model.total_combinations(), 9);
    for combo in [
        vec![],
        vec![0],
        vec![0, 0, 0],
        vec![0, 3],
        vec![usize::MAX, 0],
    ] {
        assert!(model.penalty(&combo).is_err(), "{combo:?}");
        assert!(model.materialize(&combo).is_err(), "{combo:?}");
        assert!(model.with_asimov_from(&combo, &model.base.initial).is_err());
    }
    assert!(model.lock_index("i0", 3).is_err());
    assert!(model.lock_index("nothing", 0).is_err());
    model.lock_index("i0", 2).unwrap();
    assert_eq!(model.enumerate_combinations(), [[2, 0], [2, 1], [2, 2]]);
    model.unlock_index("i0").unwrap();
    assert_eq!(model.total_combinations(), 9);
}

#[test]
fn a_model_without_slots_is_an_ordinary_fit() {
    let base = envelope(1).base;
    let model = DiscreteModel::new(base.clone(), vec![]).unwrap();
    assert_eq!(model.enumerate_combinations(), [[0_usize; 0]]);
    let expected = fit_parametric(&base, &[], None, &quiet).unwrap();
    for strategy in STRATEGIES {
        let fit = fit_discrete(&model, &[], strategy, &quiet).unwrap();
        assert_eq!(fit.penalized_nll, expected.nll, "{strategy:?}");
        assert_eq!(fit.bma_weights, [(vec![], 1.0)]);
    }
    let audited =
        fit_discrete_bnb_audited(&model, &[], None, &DiscreteFitOptions::default(), &quiet);
    let audit = audited.unwrap().audit;
    assert_eq!((audit.total_leaves, audit.pruned_leaves), (1, 0));
}

#[test]
fn equal_candidates_share_the_weight_and_the_first_one_wins() {
    let mut model = envelope(2);
    for slot in &mut model.slots {
        slot.candidates = vec![slot.candidates[0].clone(); 2];
    }
    for strategy in STRATEGIES {
        let fit = fit_discrete(&model, &[], strategy, &quiet).unwrap();
        assert_eq!(fit.best_combo, [0, 0], "{strategy:?}");
        let n = fit.bma_weights.len() as f64;
        for (_, weight) in &fit.bma_weights {
            assert_close(*weight, 1.0 / n, 1e-5);
        }
    }
}

#[test]
fn every_strategy_finds_the_lowest_of_all_combinations() {
    let model = envelope(3);
    let all = fit_discrete(&model, &[], EnvelopeStrategy::Exhaustive, &quiet).unwrap();
    assert_eq!(all.candidates_evaluated, 27);
    assert_eq!(all.best_combo, [0, 0, 0]);
    let lowest = all.per_combo_nll.iter().map(|entry| entry.1);
    assert_eq!(lowest.fold(f64::INFINITY, f64::min), all.penalized_nll);
    for strategy in STRATEGIES {
        let fit = fit_discrete(&model, &[], strategy, &quiet).unwrap();
        assert_eq!(fit.best_combo, all.best_combo, "{strategy:?}");
        assert_close(fit.penalized_nll, all.penalized_nll, 1e-5);
    }
}

#[test]
fn branch_and_bound_keeps_the_observable_of_every_formula_constraint() {
    // Two channels whose yields each have a formula constraint, centred at 0 and at 5, where the data are.
    let mut base = ParametricModel::new();
    let mut slots = Vec::new();
    for (c, centre) in [0.0, 5.0].into_iter().enumerate() {
        let shift = base
            .add_param(format!("shift{c}"), 0.0, (-9.0, 9.0))
            .unwrap();
        let events = ParamRef::from_expr_str("100 + 10 * @0", vec![shift]).unwrap();
        let x = even(100 + 50 * c);
        let channel = unbinned(&format!("c{c}"), x, vec![component("b", uniform(), events)]);
        base.add_channel(channel).unwrap();
        base.add_formula_constraint(
            format!("f{c}"),
            formula::parse("@0").unwrap(),
            vec![shift],
            1.0,
        )
        .unwrap();
        base.formula_constraint_gobs[c] = centre;
        let candidates = vec![
            DiscreteCandidate::new("flat", uniform()),
            DiscreteCandidate::new("steep", exponential(ParamRef::Const(-9.0))),
        ];
        slots.push(DiscreteSlot::new(format!("i{c}"), c, 0, candidates));
    }
    let model = DiscreteModel::new(base, slots).unwrap();
    let options = DiscreteFitOptions::default().with_audit_pruned_leaves(true);
    let result = fit_discrete_bnb_audited(&model, &[], None, &options, &quiet).unwrap();
    assert_eq!(result.fit.best_combo, [0, 0]);
    assert_close(result.fit.best_fit.point[1], 5.0, 1e-4);
    assert!(
        !result.audit.fell_back_to_exhaustive,
        "{:?}",
        result.fit.warnings
    );
    assert!(result.audit.pruned_leaves > 0 && result.audit.certified);
}

#[test]
fn an_audit_is_a_certificate_only_if_it_covers_everything() {
    let model = envelope(3);
    let audit = |max_leaves: Option<usize>| {
        let options = DiscreteFitOptions::default()
            .with_audit_pruned_leaves(true)
            .with_max_audit_leaves(max_leaves);
        let result = fit_discrete_bnb_audited(&model, &[], None, &options, &quiet);
        result.unwrap().audit
    };
    let full = audit(None);
    assert!(full.pruned_leaves > 0 && !full.fell_back_to_exhaustive);
    assert_eq!(full.evaluated_leaves + full.pruned_leaves, 27);
    assert_eq!(full.audited_pruned_leaves, full.pruned_leaves);
    assert!(full.certified && full.worst_bound_slack > -1e-5 && full.worst_winner_gap > 0.0);
    let none = audit(Some(0));
    assert_eq!((none.audited_pruned_leaves, none.certified), (0, false));
    assert!(none.worst_bound_slack.is_nan() && none.to_json()["worst_bound_slack"].is_null());
    assert_eq!(audit(Some(1)).audited_pruned_leaves, 1);
    assert!(audit(Some(usize::MAX)).certified);
}

#[test]
fn discrete_fits_refuse_unknown_names_and_bad_values() {
    let model = envelope(2);
    for strategy in STRATEGIES {
        for (name, value) in [("nothing", 0.0), ("r", f64::NAN), ("slope0", f64::INFINITY)] {
            let fit = fit_discrete(&model, &[(name.into(), value)], strategy, &quiet);
            assert!(fit.is_err(), "{strategy:?} {name} = {value}");
        }
        let options = ParametricFitOptions::default();
        let fit = fit_discrete_with(&model, &[], Some(&[1.0]), &options, strategy, &quiet);
        assert!(fit.is_err(), "{strategy:?} with a short start");
    }
}

/// The evidence of `n` events for a mean with a flat prior on `(lo, hi)`, by Simpson's rule.
fn evidence_of_a_count(n: usize, lo: f64, hi: f64) -> f64 {
    let steps = 200_000;
    let width = (hi - lo) / steps as f64;
    let term = |i: usize| {
        let mean = lo + i as f64 * width;
        let weight = if i == 0 || i == steps {
            1.0
        } else {
            2.0 + 2.0 * (i % 2) as f64
        };
        weight * (n as f64 * mean.ln() - mean).exp()
    };
    (0..=steps).map(term).sum::<f64>() * width / 3.0 / (hi - lo)
}

/// One slot with one candidate, for averages over a single model.
fn alone(base: ParametricModel) -> DiscreteModel {
    let candidates = vec![DiscreteCandidate::new("flat", uniform())];
    DiscreteModel::new(base, vec![DiscreteSlot::new("i", 0, 0, candidates)]).unwrap()
}

fn average(
    model: &DiscreteModel,
    fixed: &[(String, f64)],
    priors: &LaplacePriorSpec,
) -> Result<ModelAveragingResult, String> {
    let method = ModelAveragingMethod::LaplaceEvidence;
    model_average_discrete(
        model,
        fixed,
        method,
        priors,
        &ParametricFitOptions::default(),
        &quiet,
    )
}

#[test]
fn the_evidence_of_a_count_is_its_integral() {
    // Far from the bounds; with the best value on a bound; and with it beyond one. An integral over half of the peak
    // also has the skewness of the likelihood, about 1 / (2 sqrt(n)), which the approximation leaves out.
    let cases = [
        (100, (1.0, 300.0), 0.002),
        (100, (100.0, 300.0), 0.06),
        (100, (1.0, 95.0), 0.06),
    ];
    for (n, (lo, hi), tolerance) in cases {
        let priors = LaplacePriorSpec::default();
        let result = average(&alone(counting(n, (lo, hi))), &[], &priors).unwrap();
        let expected = evidence_of_a_count(n, lo, hi).ln();
        assert_close(result.log_total_evidence, expected, tolerance);
        assert_eq!(result.weights, [(vec![0], 1.0)]);
    }
}

#[test]
fn averages_need_usable_priors() {
    let model = envelope(1);
    let default = LaplacePriorSpec::default;
    let models = |weights: &[(usize, f64)]| {
        let weights = weights.iter().map(|&(i, weight)| (vec![i], weight));
        average(&model, &[], &default().with_model_priors(weights.collect()))
    };
    let parameter = |prior| average(&model, &[], &default().with_param_prior("r", prior));
    assert_errors(vec![
        (
            "missing active combination [2]",
            models(&[(0, 1.0), (1, 1.0)]),
        ),
        (
            "invalid model prior weight -1",
            models(&[(0, 1.0), (1, -1.0), (2, 1.0)]),
        ),
        (
            "invalid model prior weight NaN",
            models(&[(0, f64::NAN), (1, 1.0), (2, 1.0)]),
        ),
        ("positive sum", models(&[(0, 0.0), (1, 0.0), (2, 0.0)])),
        (
            "requires finite lo < hi",
            parameter(ParameterPrior::UniformBox { lo: 1.0, hi: 1.0 }),
        ),
        (
            "sigma > 0",
            parameter(ParameterPrior::Gaussian {
                mean: 0.0,
                sigma: 0.0,
            }),
        ),
    ]);
    let mut unbounded = model.clone();
    unbounded.base.bounds[0] = (-5.0, f64::INFINITY);
    let error = average(&unbounded, &[], &default()).unwrap_err();
    assert!(error.contains("non-finite or degenerate bounds"), "{error}");

    // a model without prior probability has no weight
    let only_flat = models(&[(0, 0.0), (1, 3.0), (2, 0.0)]).unwrap();
    assert_eq!(
        only_flat.weights,
        [(vec![0], 0.0), (vec![1], 1.0), (vec![2], 0.0)]
    );
    assert_eq!(only_flat.bma_between_variance, 0.0);
}

#[test]
fn an_average_with_a_fixed_signal_has_no_uncertainty() {
    let fixed = [("r".to_string(), 0.5)];
    let result = average(&envelope(1), &fixed, &LaplacePriorSpec::default()).unwrap();
    assert_close(result.bma_poi_estimate, 0.5, 1e-15);
    assert_close(result.bma_poi_err, 0.0, 1e-12);
    let everything = [("r", 0.5), ("b0", 100.0), ("slope0", -2.0)].map(|(k, v)| (k.into(), v));
    let result = average(&envelope(1), &everything, &LaplacePriorSpec::default()).unwrap();
    for candidate in &result.candidates {
        // nothing to integrate over
        assert_eq!(candidate.n_free_params, 0);
        assert_close(candidate.log_evidence, -candidate.raw_nll, 1e-12);
    }
}

#[test]
fn envelope_scans_check_their_points_and_keep_their_order() {
    let model = envelope(1);
    let scan = |poi: &str, points: &[f64]| {
        profile_envelope_1d(
            &model,
            poi,
            points,
            &[],
            EnvelopeStrategy::Exhaustive,
            &quiet,
        )
    };
    assert!(scan("nothing", &[1.0]).unwrap_err().contains("unknown POI"));
    assert!(scan("r", &[1.0, f64::INFINITY])
        .unwrap_err()
        .contains("must be finite"));

    let backwards = scan("r", &[3.0, 0.0, 0.0, 1.0]).unwrap();
    let at: Vec<f64> = backwards.points.iter().map(|point| point.poi_val).collect();
    assert_eq!(at, [3.0, 0.0, 0.0, 1.0]);
    assert_eq!(backwards.points[1], backwards.points[2]);
    let forwards = scan("r", &[0.0, 1.0, 3.0]).unwrap();
    let (lo, hi) = backwards.interval_68.unwrap();
    let (expected_lo, expected_hi) = forwards.interval_68.unwrap();
    assert_close(lo, expected_lo, 1e-3);
    assert_close(hi, expected_hi, 1e-3);
    // the interval does not need any points
    let (lo, hi) = scan("r", &[]).unwrap().interval_68.unwrap();
    assert_close(lo, expected_lo, 1e-3);
    assert_close(hi, expected_hi, 1e-3);
}

#[test]
fn bias_studies_need_toys_signals_and_a_threshold() {
    let model = envelope(1);
    let study = |config: BiasStudyConfig| run_bias_study(&model, &config, &quiet);
    let default = || BiasStudyConfig::default().with_n_toys(2);
    assert_errors(vec![
        ("n_toys must be >= 1", study(default().with_n_toys(0))),
        (
            "must not be empty",
            study(default().with_injected_signals(vec![])),
        ),
        (
            "must be finite",
            study(default().with_injected_signals(vec![f64::NAN])),
        ),
        (
            "pull_threshold must be finite > 0",
            study(default().with_pull_threshold(0.0)),
        ),
        (
            "pull_threshold must be finite > 0",
            study(default().with_pull_threshold(f64::NAN)),
        ),
        (
            "run_bias_study",
            study(default().with_truth_combos(vec![vec![7]])),
        ),
        (
            "run_bias_study",
            study(default().with_truth_combos(vec![vec![0, 0]])),
        ),
    ]);
    let mut without_poi = model.clone();
    without_poi.base.pois.clear();
    assert!(run_bias_study(&without_poi, &default(), &quiet).is_err());
}

#[test]
fn a_bias_study_of_one_toy_has_no_width() {
    let config = BiasStudyConfig::default()
        .with_n_toys(1)
        .with_injected_signals(vec![1.0])
        .with_truth_combos(vec![vec![0]]);
    let result = run_bias_study(&envelope(1), &config, &quiet).unwrap();
    // the envelope and three fixed candidates
    assert_eq!(result.cells.len(), 4);
    let again = run_bias_study(&envelope(1), &config, &quiet).unwrap();
    assert_eq!(result.to_json(), again.to_json());
    assert!(!result.to_json().contains("NaN"));
}
