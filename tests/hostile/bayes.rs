//! Posteriors, compatibility of channels and goodness of fit at the edges: nothing observed, no background, huge
//! counts, likelihoods that vanish, chains that do not move, and options without a meaning.

use hep_combine::bayesian::{
    bayesian_simple, bayesian_toy_mc, markov_chain_mc, quantile_ess, split_rhat_and_ess, tail_ess,
    BayesianOptions, BayesianResult, IntervalKind, McmcOptions, PriorKind, ProposalKind,
};
use hep_combine::ccc::{channel_compatibility_check, CccOptions, CccResult};
use hep_combine::datacard::parse;
use hep_combine::gof_extra::{
    evaluate_gof_statistic, run_gof_extra, GofAlgorithm, GofExtraOptions,
};
use hep_combine::Model;
use statrs::function::gamma::gamma_lr;

fn quiet(_: &str) {}

/// A counting experiment: `(channel, observed, signal, background)`.
type Counts<'a> = (&'a str, f64, f64, f64);

/// Counting experiments with nuisance parameters.
fn counting(channels: &[Counts], nuisances: &str) -> Model {
    let join = |of: &dyn Fn(&Counts) -> String| -> String {
        channels.iter().map(of).collect::<Vec<_>>().join(" ")
    };
    let text = format!(
        "imax *\njmax *\nkmax *\n---\nbin {}\nobservation {}\n---\nbin {}\nprocess {}\nprocess {}\n\
         rate {}\n---\n{nuisances}\n",
        join(&|c| c.0.to_string()),
        join(&|c| format!("{:e}", c.1)),
        join(&|c| format!("{0} {0}", c.0)),
        join(&|_| "s b".to_string()),
        join(&|_| "0 1".to_string()),
        join(&|c| format!("{:e} {:e}", c.2, c.3)),
    );
    let card = parse("hostile.txt", &text).unwrap_or_else(|e| panic!("{e}\n{text}"));
    Model::new(&card, None).unwrap_or_else(|e| panic!("{e}\n{text}"))
}

fn assert_near(found: f64, expected: f64, tolerance: f64, what: &str) {
    assert!(
        (found - expected).abs() <= tolerance * expected.abs().max(1e-3),
        "{what}: {found} instead of {expected}"
    );
}

fn simple(model: &Model, opts: &BayesianOptions) -> BayesianResult {
    bayesian_simple(model, opts, &quiet).unwrap_or_else(|e| panic!("{opts:?}: {e}"))
}

#[test]
fn nothing_observed_gives_an_exponential_posterior() {
    // The background cancels, and so does its uncertainty but for the evidence.
    let signal = 3.0;
    for (background, nuisances) in [(1e-9, ""), (5.0, ""), (5.0, "scale lnN - 1.3")] {
        let model = counting(&[("a", 0.0, signal, background)], nuisances);
        for (cl, r_max) in [(0.95, 20.0), (0.95, 0.5), (0.5, 1e3), (0.999_999, 40.0)] {
            let opts = BayesianOptions {
                cl,
                r_max,
                ..BayesianOptions::default()
            };
            let all = 1.0 - (-signal * r_max).exp();
            let quantile = |p: f64| -(-p * all).ln_1p() / signal;
            let what = format!("background {background} {nuisances:?}, cl {cl}, r_max {r_max}");
            let result = simple(&model, &opts);
            assert_near(result.upper, quantile(cl), 1e-6, &what);
            assert_near(result.posterior_median, quantile(0.5), 1e-6, &what);
            let mean = 1.0 / signal - r_max * (-signal * r_max).exp() / all;
            assert_near(result.posterior_mean, mean, 1e-6, &what);
            assert_eq!((result.lower, result.posterior_mode), (0.0, 0.0), "{what}");

            let shortest = BayesianOptions {
                interval: IntervalKind::ShortestHpd,
                ..opts.clone()
            };
            let shortest = simple(&model, &shortest);
            assert!(shortest.lower.abs() < 1e-6, "{what}: {}", shortest.lower);
            assert_near(shortest.upper, quantile(cl), 1e-5, &what);
            let central = BayesianOptions {
                interval: IntervalKind::Central,
                ..opts
            };
            let central = simple(&model, &central);
            assert_near(central.lower, quantile(0.5 - 0.5 * cl), 1e-5, &what);
            assert_near(central.upper, quantile(0.5 + 0.5 * cl), 1e-5, &what);
        }
    }
}

#[test]
fn counts_without_background_give_gamma_distributions() {
    // The posterior of n events is a gamma distribution of shape n + 1, for 1/sqrt(r) of n + 1/2 and for 1/r of n.
    let priors = [
        (PriorKind::Flat, 1.0),
        (PriorKind::Jeffreys, 0.5),
        (PriorKind::LogUniform, 0.0),
    ];
    for observed in [1.0, 3.0, 40.0, 1e6] {
        let model = counting(&[("a", observed, observed, 1e-12)], "");
        for (prior, extra) in priors {
            let opts = BayesianOptions {
                prior,
                r_min: if extra == 0.0 { 0.01 } else { 0.0 },
                r_max: if observed > 1e3 { 2.0 } else { 15.0 },
                ..BayesianOptions::default()
            };
            let result = simple(&model, &opts);
            let cdf = |r: f64| match r {
                0.0 => 0.0,
                _ => gamma_lr(observed + extra, observed * r),
            };
            let (below, all) = (cdf(opts.r_min), cdf(opts.r_max));
            let probability = (cdf(result.upper) - below) / (all - below);
            let what = format!("{observed} observed, {prior:?}: r < {}", result.upper);
            assert_near(probability, 0.95, 1e-5, &what);
        }
    }
}

#[test]
fn all_methods_agree_with_awkward_nuisance_parameters() {
    for nuisances in [
        "a lnN - 1.5/0.4",
        "a param 0 1 [-0.5,3]\nscale rateParam a b (exp(0.2*@0)) a",
        "a lnU - 2",
        "a gmN 2 - 2.5",
        "a lnN 1.8 -\nc lnN - 3",
    ] {
        let model = counting(&[("a", 6.0, 2.0, 5.0)], nuisances);
        let opts = BayesianOptions {
            n_toys: 20_000,
            ..BayesianOptions::default()
        };
        let exact = simple(&model, &opts);
        assert!(exact.upper > 0.5 && exact.upper < 19.0, "{nuisances}");
        let toys = bayesian_toy_mc(&model, &opts, &quiet).unwrap();
        let distance = (toys.upper - exact.upper).abs();
        assert!(
            distance < 5.0 * toys.limit_err + 1e-3 * exact.upper,
            "{nuisances}: {} +- {} instead of {}",
            toys.upper,
            toys.limit_err,
            exact.upper
        );
        assert_near(toys.log_evidence, exact.log_evidence, 0.02, nuisances);
        for proposal in [
            ProposalKind::PreconditionedHmc,
            ProposalKind::MetropolisHastings,
        ] {
            let opts = McmcOptions {
                proposal,
                ..McmcOptions::default()
            };
            let chains = markov_chain_mc(&model, &opts, &quiet).unwrap();
            let distance = (chains.upper - exact.upper).abs();
            assert!(
                distance < 6.0 * chains.limit_err,
                "{nuisances} {proposal:?}: {} +- {} instead of {}",
                chains.upper,
                chains.limit_err,
                exact.upper
            );
        }
    }
}

#[test]
fn a_million_events_give_a_narrow_posterior_at_the_best_fit() {
    // The other channel only has a parameter of its own, which makes the methods integrate.
    let other = "scale rateParam b b 1 [0,10]";
    for observed in [300_003.0, 1_000_010.0, 4e6] {
        let model = counting(&[("a", observed, 1e6, 1e-4), ("b", 0.0, 1e-9, 1.0)], other);
        let best = observed / 1e6;
        let error = observed.sqrt() / 1e6;
        for r_max in [5.0, 10.0, 20.0, 60.0] {
            let opts = BayesianOptions {
                r_max,
                ..BayesianOptions::default()
            };
            let toys = bayesian_toy_mc(&model, &opts, &quiet).unwrap();
            for result in [simple(&model, &opts), toys] {
                let what = format!("{observed} events, r < {r_max}");
                assert_near(result.posterior_median, best, 1e-5, &what);
                assert_near(result.posterior_std, error, 1e-3, &what);
                assert_near(result.upper, best + 1.644_854 * error, 1e-5, &what);
            }
        }
    }
}

#[test]
fn a_strong_signal_without_an_excess_has_a_limit_near_zero() {
    // The best fit is at the end of the range, where it has no error that could tell how narrow the posterior is.
    for observed in [0.0, 2.0, 5.0] {
        let reference = simple(
            &counting(&[("a", observed, 1.0, 5.0)], ""),
            &BayesianOptions {
                r_max: 100.0,
                ..BayesianOptions::default()
            },
        );
        for signal in [10.0, 30.0, 100.0, 1e3, 1e5, 1e7] {
            let what = format!("{observed} observed, signal {signal}");
            let channels = [("a", observed, signal, 5.0), ("b", 0.0, 1e-9, 1.0)];
            let model = counting(&channels, "scale rateParam b b 1 [0,10]");
            let opts = BayesianOptions::default();
            for result in [
                simple(&model, &opts),
                bayesian_toy_mc(&model, &opts, &quiet).unwrap(),
            ] {
                assert_near(result.upper * signal, reference.upper, 2e-3, &what);
                assert_near(
                    result.posterior_std * signal,
                    reference.posterior_std,
                    5e-3,
                    &what,
                );
            }
        }
    }
}

#[test]
fn a_posterior_that_vanishes_is_an_error_or_a_warning() {
    // Events, but no expected ones anywhere in the range.
    let mut model = counting(&[("a", 5.0, 3.0, 1e-9)], "");
    model.bounds[0] = (-10.0, 10.0);
    let opts = BayesianOptions {
        r_min: -3.0,
        r_max: -1.0,
        ..BayesianOptions::default()
    };
    for result in [
        bayesian_simple(&model, &opts, &quiet),
        bayesian_toy_mc(&model, &opts, &quiet),
    ] {
        let error = result.expect_err("no likelihood, but a result");
        assert!(error.contains("zero everywhere"), "{error}");
    }
    for proposal in [
        ProposalKind::PreconditionedHmc,
        ProposalKind::MetropolisHastings,
    ] {
        let opts = McmcOptions {
            r_min: -3.0,
            r_max: -1.0,
            n_samples: 50,
            burn_in: 20,
            proposal,
            ..McmcOptions::default()
        };
        let result = markov_chain_mc(&model, &opts, &quiet).unwrap();
        assert_eq!(result.acceptance_rate, 0.0, "{proposal:?}");
        assert!(result.limit_err.is_nan(), "{proposal:?}");
        assert!(result.warnings.len() >= 3, "{:?}", result.warnings);
    }
}

#[test]
fn options_without_a_meaning_are_refused() {
    let model = counting(&[("a", 6.0, 2.0, 5.0)], "a lnN - 1.2");
    let nan = f64::NAN;
    let default = BayesianOptions::default;
    let gaussian = |mean: f64, sigma: f64| PriorKind::Gaussian { mean, sigma };
    #[rustfmt::skip]
    let shared = [
        (BayesianOptions { cl: 0.0, ..default() }, "cl must lie"),
        (BayesianOptions { cl: 1.0, ..default() }, "cl must lie"),
        (BayesianOptions { cl: nan, ..default() }, "cl must lie"),
        (BayesianOptions { r_min: 20.0, ..default() }, "finite r_min < r_max"),
        (BayesianOptions { r_max: f64::INFINITY, ..default() }, "finite r_min < r_max"),
        (BayesianOptions { r_min: nan, ..default() }, "finite r_min < r_max"),
        (BayesianOptions { prior: PriorKind::LogUniform, ..default() }, "r_min > 0"),
        (BayesianOptions { prior: gaussian(0.0, 0.0), ..default() }, "sigma > 0"),
        (BayesianOptions { prior: gaussian(nan, 1.0), ..default() }, "finite mean"),
    ];
    for (opts, expected) in &shared {
        let chains = McmcOptions {
            cl: opts.cl,
            r_min: opts.r_min,
            r_max: opts.r_max,
            prior: opts.prior,
            ..McmcOptions::default()
        };
        for error in [
            bayesian_simple(&model, opts, &quiet).err(),
            bayesian_toy_mc(&model, opts, &quiet).err(),
            markov_chain_mc(&model, &chains, &quiet).err(),
        ] {
            let error = error.unwrap_or_else(|| panic!("{opts:?} was accepted"));
            assert!(error.contains(expected), "{opts:?}: {error}");
        }
    }
    for tolerance in [0.0, -1.0, nan, f64::INFINITY] {
        let opts = BayesianOptions {
            tolerance,
            ..default()
        };
        assert!(bayesian_simple(&model, &opts, &quiet).is_err());
    }
    let opts = BayesianOptions {
        n_toys: 0,
        ..default()
    };
    assert!(bayesian_toy_mc(&model, &opts, &quiet).is_err());
    let opts = BayesianOptions {
        max_nuis_dim: 0,
        ..default()
    };
    assert!(bayesian_simple(&model, &opts, &quiet).is_err());
    let default = McmcOptions::default;
    #[rustfmt::skip]
    let chains = [
        McmcOptions { n_chains: 0, ..default() },
        McmcOptions { n_samples: 3, ..default() },
        McmcOptions { hmc_leapfrog_steps: 0, ..default() },
        McmcOptions { hmc_step_size: Some(0.0), ..default() },
        McmcOptions { hmc_step_size: Some(nan), ..default() },
    ];
    for opts in &chains {
        assert!(markov_chain_mc(&model, opts, &quiet).is_err(), "{opts:?}");
    }

    for text in ["", " Flat ", "1 / sqrt( R )", "1/r", "gauss:-1e-3,2"] {
        assert!(PriorKind::parse(text).is_ok(), "{text}");
    }
    for text in [
        "1/r^2",
        "gaussian:",
        "gaussian:1",
        "gaussian:1,2,3",
        "gaussian:x,1",
        "gaussian:0,-1",
        "gaussian:nan,1",
        "gaussian:0,inf",
    ] {
        let error = PriorKind::parse(text).expect_err(text);
        assert!(error.contains(text), "{error}");
    }
}

#[test]
fn chains_that_tell_nothing_have_no_rhat() {
    let none: Vec<Vec<Vec<f64>>> = vec![
        vec![],
        vec![vec![]],
        vec![vec![1.0; 3], vec![2.0; 100]],
        vec![vec![0.7; 100]; 4],
    ];
    for chains in &none {
        let (rhat, ess) = split_rhat_and_ess(chains);
        assert!(rhat.is_nan() && ess == 0.0, "{chains:?}: {rhat} {ess}");
        assert_eq!(tail_ess(chains), 0.0);
        assert_eq!(quantile_ess(chains, 0.5), 0.0);
    }
    // Chains that each stay where they are, but at different places, have not mixed at all.
    let wave =
        |start: f64| -> Vec<f64> { (0..400).map(|i| start + (0.7 * i as f64).sin()).collect() };
    let (rhat, _) = split_rhat_and_ess(&[wave(0.0), wave(50.0)]);
    assert!(rhat > 1.5, "{rhat}");
    let (rhat, ess) = split_rhat_and_ess(&[wave(0.0), wave(1e-3)]);
    assert!((0.95..1.05).contains(&rhat) && ess > 100.0, "{rhat} {ess}");
}

fn compatibility(model: &Model, opts: &CccOptions) -> CccResult {
    channel_compatibility_check(model, opts, &quiet).unwrap_or_else(|e| panic!("{opts:?}: {e}"))
}

/// The NLL of a count for a mean, above that for a mean as observed.
fn poisson_rise(observed: f64, mean: f64) -> f64 {
    let logarithm = if observed > 0.0 {
        observed * (observed / mean).ln()
    } else {
        0.0
    };
    mean - observed + logarithm
}

#[test]
fn channels_without_common_nuisances_are_compared_exactly() {
    let channels = [
        ("low", 3.0, 2.0, 4.0),
        ("high", 30.0, 5.0, 10.0),
        ("none", 0.0, 4.0, 1e-6),
        ("control", 7.0, 0.0, 9.0),
    ];
    let model = counting(&channels, "");
    // (where the expected number of events would be negative, the likelihood is flat)
    let opts = CccOptions {
        r_min: -1.9,
        group_ranges: vec![("none".to_string(), 0.0, 20.0)],
        ..CccOptions::default()
    };
    let result = compatibility(&model, &opts);
    assert_eq!(result.background_only_channels, ["control"]);
    assert_eq!(result.channels.len(), 3);
    assert_eq!(result.ndof, 2);
    let r = result.r_nominal;
    let slope: f64 = channels
        .iter()
        .map(|c| c.2 - c.1 * c.2 / (c.2 * r + c.3))
        .sum();
    assert!(
        slope.abs() < 1e-4,
        "the common fit is not at a minimum: {r}"
    );

    let mut chi2 = 0.0;
    for (channel, &(name, observed, signal, background)) in result.channels.iter().zip(&channels) {
        assert_eq!(channel.group, name);
        assert_eq!(channel.param_name, format!("r_{name}"));
        let best = ((observed - background) / signal).max(if name == "none" { 0.0 } else { -1.9 });
        assert_near(channel.r_hat, best, 1e-4, name);
        let rise = |r: f64| poisson_rise(observed, signal * r + background);
        chi2 += 2.0 * (rise(r) - rise(best));
        assert_near(rise(channel.r_hat + channel.err_hi), 0.5, 1e-3, name);
        assert_eq!(channel.lo_at_bound, name == "none", "{name}");
        if name != "none" {
            assert_near(rise(channel.r_hat - channel.err_lo), 0.5, 1e-3, name);
        }
    }
    assert_near(result.chi2, chi2, 1e-5, "chi2");
}

#[test]
fn groups_take_the_channels_they_name() {
    let channels = [
        ("ee_a", 12.0, 5.0, 8.0),
        ("ee_b", 9.0, 5.0, 8.0),
        ("mm_a", 20.0, 5.0, 8.0),
    ];
    // The nuisance parameters have the names that the signal strengths would get.
    let model = counting(
        &channels,
        "r_e lnN 1.1 1.2 1.1 1.2 1.1 1.2\nr_mm_a lnN 1.1 - - - - -",
    );
    let group = |name: &str, pattern: &str| (name.to_string(), pattern.to_string());
    for pattern in ["ee", "ee_*", "e?_*", "^ee", "rgx{e+_[ab]}", " ee "] {
        let opts = CccOptions {
            groups: vec![group(" e ", pattern)],
            group_ranges: vec![("e".to_string(), 0.0, 0.25)],
            ..CccOptions::default()
        };
        let result = compatibility(&model, &opts);
        assert_eq!(result.channels[0].channels, ["ee_a", "ee_b"], "{pattern}");
        assert_eq!(result.channels[0].param_name, "r_e_1");
        assert_eq!(result.channels[0].r_hat, 0.25, "{pattern}");
        assert!(result.channels[0].hi_at_bound, "{pattern}");
        assert_eq!(result.channels[1].param_name, "r_mm_a_1");
        assert!(result.nll_alternate <= result.nll_nominal + 1e-8 || result.chi2 == 0.0);
    }
    // One group is the nominal model again.
    let one = CccOptions {
        groups: vec![group("all", "*")],
        ..CccOptions::default()
    };
    let result = compatibility(&model, &one);
    assert_eq!((result.ndof, result.p_value), (0, 1.0));
    assert!(result.chi2 < 1e-6, "{}", result.chi2);
    assert_near(
        result.channels[0].r_hat,
        result.r_nominal,
        1e-4,
        "one group",
    );

    for (groups, ranges, expected) in [
        (
            vec![group("e", "tau")],
            vec![],
            "matched no signal channels",
        ),
        (vec![group("e", "")], vec![], "empty group pattern"),
        (vec![group(" ", "ee")], vec![], "empty group name"),
        (vec![group("e", "rgx{(}")], vec![], "invalid regex"),
        (
            vec![group("e", "ee")],
            vec![("e", 1.0, 1.0)],
            "invalid per-group range",
        ),
        (
            vec![group("e", "ee")],
            vec![("e", f64::NAN, 1.0)],
            "invalid per-group range",
        ),
        (vec![], vec![("", 0.0, 1.0)], "empty group name"),
    ] {
        let ranges = ranges.into_iter();
        let opts = CccOptions {
            groups,
            group_ranges: ranges
                .map(|(name, lo, hi)| (name.to_string(), lo, hi))
                .collect(),
            ..CccOptions::default()
        };
        let error = channel_compatibility_check(&model, &opts, &quiet).unwrap_err();
        assert!(error.contains(expected), "{opts:?}: {error}");
    }
    let mut masked = model.clone();
    masked.channel_mask = vec![true; 3];
    let error = channel_compatibility_check(&masked, &CccOptions::default(), &quiet).unwrap_err();
    assert!(error.contains("no unmasked channels"), "{error}");
}

#[test]
fn distances_of_empty_and_impossible_channels_are_defined() {
    let channels = [
        ("empty", 0.0, 1.0, 5.0),
        ("one", 4.0, 1.0, 5.0),
        ("impossible", 3.0, 1.0, 5.0),
    ];
    let mut model = counting(&channels, "none rateParam impossible b 0 [0,1]");
    model.constant = vec![model.index("none").unwrap()];
    let nothing = [0.0; 2];
    for (algorithm, impossible) in [
        (GofAlgorithm::KolmogorovSmirnov, 1.0),
        (GofAlgorithm::AndersonDarling, f64::INFINITY),
    ] {
        let result = evaluate_gof_statistic(&model, algorithm, &nothing).unwrap();
        let found: Vec<(bool, f64)> = result
            .channels
            .iter()
            .map(|c| (c.empty, c.statistic))
            .collect();
        assert_eq!(found, [(true, 0.0), (false, 0.0), (false, impossible)]);
        assert_eq!(
            (result.combined, result.max_channel),
            (impossible, impossible)
        );
        assert!(evaluate_gof_statistic(&model, algorithm, &[]).is_err());
        assert!(evaluate_gof_statistic(&model, algorithm, &[f64::NAN; 2]).is_err());

        let opts = GofExtraOptions {
            n_toys: 50,
            fixed_r: Some(1.0),
            ..GofExtraOptions::default()
        };
        let result = run_gof_extra(&model, algorithm, &opts, &quiet).unwrap();
        // One bin per channel leaves nothing to compare: every toy is as far away as the data.
        assert_eq!((result.p_value, result.p_value_err), (Some(1.0), Some(0.0)));
        assert_eq!(result.channel_p_values[0], ("empty".to_string(), None));
        for opts in [
            GofExtraOptions {
                fixed_r: Some(f64::NAN),
                ..opts.clone()
            },
            GofExtraOptions {
                mass: f64::INFINITY,
                ..opts.clone()
            },
        ] {
            assert!(run_gof_extra(&model, algorithm, &opts, &quiet).is_err());
        }
        let none = GofExtraOptions { n_toys: 0, ..opts };
        let result = run_gof_extra(&model, algorithm, &none, &quiet).unwrap();
        assert_eq!((result.p_value, result.toy_values.len()), (None, 0));
    }
}
