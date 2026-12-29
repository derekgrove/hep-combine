//! Densities, their integrals and derivatives, morphing and formulas.

use hep_combine::exotic_pdfs::{ExoticConstraint, SemanticRtdConfig};
use hep_combine::fit::Rng;
use hep_combine::formula;
use hep_combine::morph::{
    horizontal_morph_1d, horizontal_morph_grid, moment_morph_1d, MomentMorphMode, RbfKernel,
    Spline1D, Spline1DKind, SplineND,
};
use hep_combine::names::{masses, parse_mass_token};
use hep_combine::pdfs::special::{adaptive_integrate, erf, erfc, erfcx, landau_pdf_deriv_cdf};
use hep_combine::pdfs::*;
use hep_combine::root_math::{
    gamma_parameter_range, poisson_errors, poisson_observable_range, GMN_TAIL,
};
use hep_combine::roots::brentq;

/// The parameters `first`, `first + 1`, ... as references.
fn params_from<const N: usize>(first: usize) -> [ParamRef; N] {
    std::array::from_fn(|i| ParamRef::Param(first + i))
}

fn gaussian(obs_idx: usize, mean: ParamRef, sigma: ParamRef) -> Pdf {
    Pdf::Gaussian(Gaussian {
        obs_idx,
        mean,
        sigma,
    })
}

/// A density of every kind with parameters, and a good value of each parameter, on [1, 9].
fn one_of_each_kind() -> Vec<(&'static str, Pdf, Vec<f64>)> {
    let obs_idx = 0;
    let [p0, p1, p2, p3, p4, p5] = params_from(0);
    let two = || vec![ParamRef::Param(0), ParamRef::Param(1)];
    let edges = vec![1.0, 3.0, 5.0, 9.0];
    vec![
        ("gauss", gaussian(0, p0.clone(), p1.clone()), vec![4.0, 1.5]),
        (
            "crystal ball",
            Pdf::CrystalBall(CrystalBall {
                obs_idx,
                mean: p0.clone(),
                sigma: p1.clone(),
                alpha: p2.clone(),
                n: p3.clone(),
            }),
            vec![5.0, 1.0, 1.2, 3.0],
        ),
        (
            "double crystal ball",
            Pdf::DoubleCrystalBall(DoubleCrystalBall {
                obs_idx,
                mean: p0.clone(),
                sigma: p1.clone(),
                alpha_l: p2.clone(),
                n_l: p3.clone(),
                alpha_r: p4.clone(),
                n_r: p5.clone(),
            }),
            vec![5.0, 1.0, 1.2, 3.0, 1.5, 4.0],
        ),
        (
            "voigtian",
            Pdf::Voigtian(Voigtian {
                obs_idx,
                mean: p0.clone(),
                width: p1.clone(),
                sigma: p2.clone(),
            }),
            vec![5.0, 0.5, 0.8],
        ),
        (
            "breit-wigner",
            Pdf::BreitWigner(BreitWigner {
                obs_idx,
                mean: p0.clone(),
                width: p1.clone(),
            }),
            vec![5.0, 0.5],
        ),
        (
            "landau",
            Pdf::Landau(Landau {
                obs_idx,
                mpv: p0.clone(),
                sigma: p1.clone(),
            }),
            vec![4.0, 0.7],
        ),
        (
            "argus",
            Pdf::Argus(Argus {
                obs_idx,
                m0: p0.clone(),
                c: p1.clone(),
                p: p2.clone(),
            }),
            vec![8.0, -5.0, 0.5],
        ),
        (
            "exponential",
            Pdf::Exponential(Exponential {
                obs_idx,
                lambda: p0.clone(),
            }),
            vec![-0.4],
        ),
        (
            "power law",
            Pdf::PowerLaw(PowerLaw {
                obs_idx,
                alpha: p0.clone(),
            }),
            vec![-2.5],
        ),
        (
            "bernstein",
            Pdf::Bernstein(Bernstein {
                obs_idx,
                x_min: 1.0,
                x_max: 9.0,
                coeffs: two(),
                squared_coeffs: false,
            }),
            vec![1.0, 2.0],
        ),
        (
            "bifurcated gauss",
            Pdf::BifurGauss(BifurGauss {
                obs_idx,
                mean: p0.clone(),
                sigma_l: p1.clone(),
                sigma_r: p2.clone(),
            }),
            vec![5.0, 1.0, 2.0],
        ),
        (
            "gamma",
            Pdf::Gamma(Gamma {
                obs_idx,
                gamma: p0.clone(),
                beta: p1.clone(),
                mu: p2.clone(),
            }),
            vec![2.5, 1.2, 0.0],
        ),
        (
            "poisson",
            Pdf::Poisson(Poisson {
                obs_idx,
                mean: p0.clone(),
                no_rounding: false,
                protect_negative: true,
            }),
            vec![4.0],
        ),
        (
            "lognormal",
            Pdf::Lognormal(Lognormal::new(0, p0.clone(), p1.clone())),
            vec![4.0, 1.4],
        ),
        (
            "novosibirsk",
            Pdf::Novosibirsk(Novosibirsk {
                obs_idx,
                peak: p0.clone(),
                width: p1.clone(),
                tail: p2.clone(),
            }),
            vec![5.0, 1.0, 0.3],
        ),
        (
            "sum of two exponentials",
            Pdf::SumTwoExp(SumTwoExpPdf::new(0, p0.clone(), p1.clone(), p2.clone())),
            vec![-0.4, -1.1, 0.3],
        ),
        (
            "bw times Z",
            Pdf::ModZ(ModZPdf {
                obs_idx,
                a: p0.clone(),
                b: ParamRef::Const(0.0),
                c: p1.clone(),
                m: ParamRef::Const(0.5),
                w: p2.clone(),
                bern_coeffs: Vec::new(),
                xmin: None,
                xmax: None,
            }),
            vec![-0.2, 1.5, 0.3],
        ),
        (
            "parametric histogram",
            Pdf::ParametricHist(ParametricHistPdf {
                obs_idx,
                bin_edges: edges.clone(),
                bin_yields: params_from::<3>(0).to_vec(),
                min_bin_yield: 0.0,
            }),
            vec![3.0, 5.0, 2.0],
        ),
        (
            "extended sum",
            Pdf::Add(AddPdf {
                pdfs: vec![
                    gaussian(0, p2.clone(), ParamRef::Const(1.0)),
                    Pdf::Uniform(Uniform::new_1d(0)),
                ],
                coeffs: two(),
                mode: AddMode::Extended,
            }),
            vec![10.0, 20.0, 5.0],
        ),
        (
            "generic",
            Pdf::Generic(
                GenericPdf::from_str(
                    "exp(@1*@0) + @2",
                    vec![
                        GenericArg::Obs(0),
                        GenericArg::Param(p0.clone()),
                        GenericArg::Param(p1.clone()),
                    ],
                )
                .unwrap(),
            ),
            vec![-0.4, 0.2],
        ),
    ]
}

/// What is wrong with the density and the log-likelihood of one event at `x`, if anything: a density that is not a
/// number, or a likelihood that accepts a density without a logarithm or disagrees with it.
fn density_complaint(pdf: &Pdf, x: f64, domain: &[(f64, f64)], params: &[f64]) -> Option<String> {
    let mut grad = vec![0.0; params.len()];
    let log_p = pdf.eval_log_norm_batch(&[&[x]], domain, params, None, &mut grad);
    let Ok(p) = pdf.eval_norm(&[x], domain, params) else {
        return log_p.ok().map(|ll| format!("no density, but ln p = {ll}"));
    };
    let agrees = match &log_p {
        Ok(ll) => {
            p > 0.0
                && (ll - p.ln()).abs() <= 1e-9 * (1.0 + ll.abs())
                && !grad.iter().any(|g| g.is_nan())
        }
        Err(_) => p <= 0.0 || p.is_infinite(),
    };
    (p.is_nan() || !agrees).then(|| format!("p = {p}, ln p = {log_p:?}, gradient {grad:?}"))
}

#[test]
fn every_kind_answers_bad_parameters_with_an_error_or_a_density() {
    let domain = [(1.0, 9.0)];
    let hostile = [
        0.0,
        -1.0,
        f64::NAN,
        f64::INFINITY,
        f64::NEG_INFINITY,
        1e300,
        -1e300,
        1e-300,
    ];
    let mut complaints = Vec::new();
    for (kind, pdf, good) in one_of_each_kind() {
        let at_good = pdf.eval_norm(&[4.0], &domain, &good).unwrap();
        assert!(at_good > 0.0 && at_good.is_finite(), "{kind}: {at_good}");
        for k in 0..good.len() {
            for bad in hostile {
                let mut params = good.clone();
                params[k] = bad;
                for x in [1.0, 4.0, 9.0] {
                    if let Some(complaint) = density_complaint(&pdf, x, &domain, &params) {
                        complaints.push(format!(
                            "{kind}, parameter {k} = {bad}, x = {x}: {complaint}"
                        ));
                    } else if bad.is_nan() && kind != "parametric histogram" {
                        // A histogram counts a yield that is not a number as its floor.
                        if pdf.eval_norm(&[x], &domain, &params).is_ok() {
                            let accepted =
                                format!("{kind}, parameter {k} = NaN, x = {x}: accepted");
                            complaints.push(accepted);
                        }
                    }
                }
            }
        }
    }
    assert!(complaints.is_empty(), "{}", complaints.join("\n"));
}

#[test]
fn every_kind_rejects_ranges_that_are_empty_inverted_or_not_numbers() {
    for (kind, pdf, good) in one_of_each_kind() {
        for range in [(9.0, 1.0), (4.0, 4.0), (f64::NAN, 9.0), (1.0, f64::NAN)] {
            let result = pdf.eval_norm(&[4.0], &[range], &good);
            assert!(result.is_err(), "{kind} on {range:?}: {result:?}");
            let drawn = pdf.sample(&[range], &good, 3, &mut Rng::new(1));
            assert!(drawn.is_err(), "{kind} sampled on {range:?}: {drawn:?}");
        }
        let nowhere = pdf.eval_norm(&[4.0], &[], &good);
        assert!(nowhere.is_err(), "{kind} without a domain: {nowhere:?}");
        for edges in [
            vec![],
            vec![1.0],
            vec![1.0, 1.0],
            vec![5.0, 1.0],
            vec![1.0, f64::NAN],
        ] {
            assert!(
                pdf.bin_integrals_and_grad(&edges, &good).is_err(),
                "{kind}: edges {edges:?}"
            );
        }
    }
}

#[test]
fn landau_of_nan_is_nan_and_infinite_arguments_saturate() {
    let (pdf, deriv, cdf) = landau_pdf_deriv_cdf(f64::NAN);
    assert!(pdf.is_nan() && deriv.is_nan() && cdf.is_nan());
    assert_eq!(landau_pdf_deriv_cdf(f64::INFINITY), (0.0, 0.0, 1.0));
    assert_eq!(landau_pdf_deriv_cdf(f64::NEG_INFINITY), (0.0, 0.0, 0.0));
}

#[test]
fn error_functions_saturate_and_pass_nan_on() {
    assert_eq!((erf(f64::INFINITY), erf(f64::NEG_INFINITY)), (1.0, -1.0));
    assert_eq!((erfc(f64::INFINITY), erfc(f64::NEG_INFINITY)), (0.0, 2.0));
    assert_eq!(erfcx(f64::INFINITY), 0.0);
    assert!(erf(f64::NAN).is_nan() && erfc(f64::NAN).is_nan() && erfcx(f64::NAN).is_nan());
}

/// A Bernstein-modulated Z shape that ends at m = 100 because of its non-integer power.
fn modz_with_threshold() -> Pdf {
    Pdf::ModZ(ModZPdf {
        obs_idx: 0,
        a: ParamRef::Const(-0.02),
        b: ParamRef::Const(0.0),
        c: ParamRef::Const(1.5),
        m: ParamRef::Const(100.0),
        w: ParamRef::Const(2.5),
        bern_coeffs: vec![ParamRef::Param(0), ParamRef::Param(1)],
        xmin: Some(90.0),
        xmax: Some(150.0),
    })
}

#[test]
fn modz_has_no_bernstein_gradient_outside_its_support() {
    let pdf = modz_with_threshold();
    let params = [0.25, 0.1];
    // From below the threshold to above it, so the quadrature visits both sides.
    let domain = [(90.0, 150.0)];
    let mut grad = [0.0; 2];
    pdf.integral_and_grad(&domain, &params, &mut grad).unwrap();
    for (k, analytic) in grad.into_iter().enumerate() {
        let integral = |step: f64| {
            let mut moved = params;
            moved[k] += step;
            pdf.integral(&domain, &moved).unwrap()
        };
        let numeric = (integral(1e-3) - integral(-1e-3)) / 2e-3;
        assert!(
            (analytic - numeric).abs() < 1e-7 * numeric.abs().max(1e-3),
            "coefficient {k}: {analytic} vs {numeric}"
        );
    }
}

#[test]
fn prepared_modz_does_not_carry_a_gradient_from_one_event_to_the_next() {
    let pdf = modz_with_threshold();
    let params = [0.25, 0.1];
    let domain = [(90.0, 150.0)];
    let prepared = pdf.prepare(&domain, &params, true).unwrap();
    let mut scratch = PreparedScratch::new(params.len());
    let mut inside = [0.0; 2];
    let density = prepared.eval_scaled_and_accum_grad(&[120.0], 1.0, &mut scratch, &mut inside);
    assert!(density.unwrap() > 0.0 && inside != [0.0; 2]);
    let mut outside = [0.0; 2];
    let density = prepared.eval_scaled_and_accum_grad(&[95.0], 1.0, &mut scratch, &mut outside);
    assert_eq!(density, Ok(0.0));
    assert_eq!(outside, [0.0; 2]);
}

#[test]
fn histogram_of_yields_that_follow_another_observable_cannot_be_sampled_alone() {
    let pdf = Pdf::ParametricHist(ParametricHistPdf {
        obs_idx: 0,
        bin_edges: vec![0.0, 1.0, 2.0],
        bin_yields: vec![ParamRef::Obs(1), ParamRef::Const(1.0)],
        min_bin_yield: 0.0,
    });
    let error = pdf
        .sample(&[(0.0, 2.0), (0.0, 5.0)], &[], 4, &mut Rng::new(3))
        .unwrap_err();
    assert!(error.contains("got 2 observables"), "{error}");
}

#[test]
fn vertical_interpolation_of_a_nan_nuisance_is_the_floor_not_the_nominal_shape() {
    let shape = |mean| gaussian(0, ParamRef::Const(mean), ParamRef::Const(1.0));
    for quadratic_algo in [-1, 0, 1, 2, 6, 100, 101, 102] {
        let pdf = Pdf::VerticalInterp(VerticalInterpPdf {
            obs_idx: 0,
            nominal: Box::new(shape(5.0)),
            morphs: vec![(ParamRef::Param(0), shape(5.5), shape(4.5))],
            quadratic_region: 1.0,
            quadratic_algo,
            pdf_floor: 1e-9,
        });
        assert!(pdf.eval_unnorm(&[5.0], &[0.3]) > 0.5);
        for theta in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let mut grad = [0.0];
            let floor = pdf.eval_unnorm_and_grad(&[5.0], &[theta], &mut grad);
            assert_eq!(
                (floor, grad),
                (1e-9, [0.0]),
                "algorithm {quadratic_algo}, theta {theta}"
            );
        }
    }
}

#[test]
fn sums_reject_missing_components_and_weights_that_are_not_numbers() {
    let sum = |n_pdfs: usize, coeffs: Vec<ParamRef>, mode| {
        let pdfs = vec![Pdf::Uniform(Uniform::new_1d(0)); n_pdfs];
        Pdf::Add(AddPdf { pdfs, coeffs, mode })
    };
    let recursive = AddMode::Fractions { recursive: true };
    let plain = AddMode::Fractions { recursive: false };
    let one = || vec![ParamRef::Param(0)];
    let density = |pdf: &Pdf, value: f64| pdf.eval_norm(&[0.5], &[(0.0, 1.0)], &[value]);
    for (pdf, value) in [
        (sum(0, vec![], plain), 0.0),
        (sum(0, vec![], AddMode::Extended), 0.0),
        (sum(2, vec![], plain), 0.0),
        (sum(3, one(), recursive), 0.5),
        (sum(2, one(), AddMode::Extended), 1.0),
        (sum(2, one(), plain), f64::NAN),
        (sum(2, one(), recursive), f64::INFINITY),
        (sum(1, one(), AddMode::Extended), f64::NAN),
        (sum(1, one(), AddMode::Extended), 0.0),
    ] {
        let result = density(&pdf, value);
        assert!(result.is_err(), "{pdf:?} at {value}: {result:?}");
    }
    assert_eq!(density(&sum(2, one(), plain), 0.25), Ok(1.0));
}

#[test]
fn conditional_factors_in_a_cycle_are_an_error() {
    let given = |obs_idx: usize, other: usize| ProdFactor {
        pdf: gaussian(obs_idx, ParamRef::Obs(other), ParamRef::Const(1.0)),
        conditional_obs: Some(vec![obs_idx]),
    };
    let cycle = Pdf::Prod(ProdPdf::new(vec![given(0, 1), given(1, 0)]));
    let domain = [(0.0, 10.0), (0.0, 10.0)];
    let drawn = cycle.sample(&domain, &[], 2, &mut Rng::new(5));
    assert!(drawn.is_err(), "{drawn:?}");
}

#[test]
fn histograms_are_checked_and_vanish_outside_their_edges() {
    let hist = |bin_edges: &[f64], bin_contents: &[f64], interpolation| HistPdf {
        obs_idx: 0,
        bin_edges: bin_edges.to_vec(),
        bin_contents: bin_contents.to_vec(),
        interpolation,
    };
    let step = HistInterpolation::PiecewiseConstant;
    for bad in [
        hist(&[], &[], step),
        hist(&[0.0], &[], step),
        hist(&[0.0, 1.0, 1.0], &[1.0, 1.0], step),
        hist(&[1.0, 0.0], &[1.0], step),
        hist(&[0.0, f64::INFINITY], &[1.0], step),
        hist(&[0.0, 1.0], &[-1.0], step),
        hist(&[0.0, 1.0], &[f64::NAN], step),
        hist(&[0.0, 1.0], &[1.0, 2.0], step),
        hist(&[0.0, 1.0], &[1.0], HistInterpolation::Polynomial(0)),
        hist(
            &[0.0, 1.0],
            &[1.0],
            HistInterpolation::Polynomial(usize::MAX),
        ),
    ] {
        assert!(bad.validate().is_err(), "{bad:?}");
    }
    for interpolation in [
        step,
        HistInterpolation::Linear,
        HistInterpolation::Polynomial(3),
    ] {
        let pdf = hist(&[0.0, 1.0, 3.0], &[2.0, 4.0], interpolation);
        pdf.validate().unwrap();
        for outside in [-1e300, -1e-9, 3.0 + 1e-9, f64::INFINITY, f64::NAN] {
            assert_eq!(
                pdf.eval_unnorm(&[outside]),
                0.0,
                "{interpolation:?} at {outside}"
            );
        }
        assert_eq!(
            pdf.eval_unnorm(&[]),
            0.0,
            "{interpolation:?} without the observable"
        );
    }
}

#[test]
fn fft_convolution_bounds_its_grid_before_allocating_it() {
    assert!(normalize_fft_bins(usize::MAX).is_err());
    let bins = normalize_fft_bins(0).unwrap();
    assert!(bins.is_power_of_two());
    assert!(fft_radix2(&mut [Complex::default(); 3]).is_err());

    let conv = |sigma: f64| {
        let signal = gaussian(0, ParamRef::Const(5.0), ParamRef::Const(1.0));
        FftConvPdf::new(
            0,
            signal,
            gaussian(0, ParamRef::Const(0.0), ParamRef::Const(sigma)),
        )
    };
    let density = |pdf: FftConvPdf| pdf.density(5.0, (0.0, 10.0), &[]);
    assert!(density(conv(0.5)).unwrap() > 0.0);
    for bad in [
        conv(0.5).with_n_bins(0),
        conv(0.5).with_n_bins(1000),
        conv(0.5).with_n_bins(1 << 60),
        conv(0.5).with_buffer_fraction(f64::NAN),
        conv(0.5).with_buffer_fraction(1e9),
        conv(0.5).with_shifts(f64::INFINITY, 0.0),
        conv(0.5).with_norm_domain(3.0, 3.0),
        conv(f64::NAN),
    ] {
        let result = density(bad);
        assert!(result.is_err(), "{result:?}");
    }
    assert!(conv(0.5).density(5.0, (10.0, 0.0), &[]).is_err());
}

#[test]
fn morph_templates_in_two_dimensions_must_fill_their_axes() {
    let axes = |x: &[f64], y: &[f64], counts: &[f64]| {
        let (x, y) = (x.to_vec(), y.to_vec());
        FastVerticalInterpHist2DPdf::from_counts(0, 1, x, y, counts, vec![], &[], 1.0, 1, false)
    };
    let (x, y) = ([0.0, 1.0, 2.0], [0.0, 5.0]);
    assert!(axes(&x, &y, &[1.0, 2.0]).is_ok());
    for (x, y, counts) in [
        (&x[..], &y[..], &[1.0][..]),
        (&x[..], &y[..1], &[]),
        (&[], &[], &[]),
        (&[0.0, 0.0, 1.0], &y, &[1.0, 2.0]),
        (&x, &y, &[0.0, 0.0]),
        (&x, &y, &[1.0, f64::NAN]),
    ] {
        assert!(axes(x, y, counts).is_err(), "{x:?} {y:?} {counts:?}");
    }
}

#[test]
fn quadrature_reports_what_it_cannot_integrate() {
    let integrate = |a, b, f: fn(f64) -> f64| adaptive_integrate(a, b, 1e-10, 1e-12, 20, f);
    assert_eq!(integrate(2.0, 2.0, |x| x), Ok(0.0));
    for (a, b, f) in [
        (0.0, 1.0, (|_| f64::NAN) as fn(f64) -> f64),
        (0.0, 1.0, |x| if x > 0.7 { f64::INFINITY } else { 1.0 }),
        (0.0, f64::INFINITY, |x| (-x).exp()),
        (f64::NAN, 1.0, |x| x),
    ] {
        let result = integrate(a, b, f);
        assert!(result.is_err(), "[{a}, {b}]: {result:?}");
    }
}

#[test]
fn splines_reject_knots_that_do_not_increase() {
    let kinds = [
        Spline1DKind::CubicNatural,
        Spline1DKind::CubicNotAKnot,
        Spline1DKind::Akima,
        Spline1DKind::Pchip,
    ];
    let bad: [(&[f64], &[f64]); 7] = [
        (&[], &[]),
        (&[1.0], &[1.0]),
        (&[1.0, 2.0], &[1.0]),
        (&[1.0, 1.0, 2.0], &[1.0, 2.0, 3.0]),
        (&[2.0, 1.0], &[1.0, 2.0]),
        (&[1.0, f64::NAN], &[1.0, 2.0]),
        (&[1.0, 2.0], &[1.0, f64::INFINITY]),
    ];
    for (xs, ys) in bad {
        for kind in kinds {
            assert!(
                Spline1D::new(xs, ys, kind).is_err(),
                "{kind:?} through {xs:?}, {ys:?}"
            );
        }
        for algo in ["LINEAR", "CSPLINE", "POLYNOMIAL"] {
            assert!(
                Spline1DCurve::new(xs, ys, algo).is_err(),
                "{algo} through {xs:?}, {ys:?}"
            );
        }
    }
    for algo in ["CSPLINE_PERIODIC", "nonsense"] {
        assert!(
            Spline1DCurve::new(&[1.0, 2.0], &[1.0, 2.0], algo).is_err(),
            "{algo}"
        );
    }
    let many: Vec<f64> = (0..10_000).map(f64::from).collect();
    assert!(Spline1DCurve::new(&many, &many, "POLYNOMIAL").is_err());
    // Two knots are a straight line for every kind, and the value at NaN is NaN.
    for kind in kinds {
        let line = Spline1D::new(&[0.0, 2.0], &[1.0, 5.0], kind).unwrap();
        assert!((line.eval(0.5) - 2.0).abs() < 1e-12, "{kind:?}");
        assert!(line.eval(f64::NAN).is_nan(), "{kind:?}");
    }
}

#[test]
fn radial_splines_survive_repeated_points_and_reject_ragged_ones() {
    let kernel = RbfKernel::Gaussian(1.0);
    let ragged = [vec![0.0, 0.0], vec![1.0]];
    assert!(SplineND::new(&ragged, &[1.0, 2.0], kernel).is_err());
    assert!(SplineND::new(&[], &[], kernel).is_err());
    assert!(SplineND::new(&[vec![]], &[1.0], kernel).is_err());
    assert!(SplineND::new(&[vec![f64::NAN]], &[1.0], kernel).is_err());
    let bad_kernel = RbfKernel::Gaussian(0.0);
    assert!(SplineND::new(&[vec![0.0]], &[1.0], bad_kernel).is_err());

    let points = [vec![0.0], vec![1.0], vec![1.0], vec![2.0]];
    if let Ok(spline) = SplineND::new(&points, &[1.0, 2.0, 2.0, 3.0], kernel) {
        let (value, grad) = spline.eval_and_grad(&[1.0]);
        assert!((value - 2.0).abs() < 1e-6, "{value}");
        assert!(grad[0].is_finite());
    }
}

#[test]
fn horizontal_morphing_clamps_outside_its_templates() {
    let edges = [0.0, 1.0, 2.0, 3.0];
    let (lo, hi) = ([4.0, 2.0, 0.0], [0.0, 2.0, 4.0]);
    let at = |mass| horizontal_morph_1d(&edges, &lo, &hi, 100.0, 200.0, mass);
    let (middle, _) = at(150.0).unwrap();
    assert!(
        (middle.iter().sum::<f64>() - 6.0).abs() < 1e-12,
        "{middle:?}"
    );
    assert_eq!(at(-1e300).unwrap(), (lo.to_vec(), vec![0.0; 3]));
    assert_eq!(at(1e300).unwrap(), (hi.to_vec(), vec![0.0; 3]));
    assert!(at(f64::NAN).is_err());
    assert!(horizontal_morph_1d(&edges, &lo, &hi, 100.0, 100.0, 100.0).is_err());
    assert!(horizontal_morph_1d(&edges, &lo, &hi[..2], 100.0, 200.0, 150.0).is_err());
    assert!(horizontal_morph_1d(&edges, &lo, &[1.0, -1.0, 1.0], 100.0, 200.0, 150.0).is_err());
}

#[test]
fn template_grids_must_increase_and_match_their_templates() {
    let edges = [0.0, 1.0, 2.0, 3.0];
    let templates = [[4.0, 2.0, 1.0], [1.0, 2.0, 4.0]];
    let modes = [
        MomentMorphMode::Linear,
        MomentMorphMode::NonLinear,
        MomentMorphMode::NonLinearPosFractions,
        MomentMorphMode::NonLinearLinFractions,
        MomentMorphMode::SineLinear,
    ];
    let bad_grids: [&[f64]; 5] = [&[], &[1.0], &[1.0, 1.0], &[2.0, 1.0], &[1.0, f64::NAN]];
    for grid in bad_grids {
        assert!(
            horizontal_morph_grid(&edges, &templates, grid, 1.0).is_err(),
            "{grid:?}"
        );
        for mode in modes {
            let result = moment_morph_1d(&edges, &templates, grid, 1.0, mode);
            assert!(result.is_err(), "{mode:?} on {grid:?}");
        }
    }
    let empty = [[0.0; 3], [0.0; 3]];
    for mode in modes {
        assert!(
            moment_morph_1d(&edges, &empty, &[1.0, 2.0], 1.5, mode).is_err(),
            "{mode:?}"
        );
    }
}

#[test]
fn formulas_that_are_not_formulas_do_not_parse() {
    for text in [
        "",
        " ",
        "(",
        ")",
        "()",
        "1 +",
        "* 2",
        "1 2",
        "@",
        "@-1",
        "@x",
        "sqrt(",
        "sqrt(1",
        "sqrt(1,)",
        "1 ? 2",
        "1 ? 2 :",
        "1 ? : 3",
        "a b",
        "1..2",
        "@99999999999999999999999",
        "2 ** ",
        "1 = 2",
        "é",
        "\0",
    ] {
        let result = formula::parse(text);
        assert!(result.is_err(), "{text:?} parsed as {result:?}");
    }
}

#[test]
fn a_formula_of_a_million_terms_is_refused_or_added_up() {
    let text = vec!["1"; 1_000_000].join("+");
    match formula::parse(&text) {
        Ok(sum) => assert_eq!(sum.eval_value(&[]), 1e6),
        Err(error) => assert!(
            !error.is_empty() && error.len() < 10_000,
            "a message as long as the formula"
        ),
    }
}

#[test]
fn formula_densities_check_their_arguments_and_their_values() {
    let parameter = || GenericArg::Param(ParamRef::Param(0));
    let build = |text: &str| GenericPdf::from_str(text, vec![GenericArg::Obs(0), parameter()]);
    assert!(build("@2 * @0").is_err());
    assert!(build("nosuchfunction(@0)").is_err());
    assert!(build("exp(@0, @1)").is_err());
    let density = |text: &str, param: f64| {
        let pdf = Pdf::Generic(build(text).unwrap());
        pdf.eval_norm(&[0.5], &[(0.0, 1.0)], &[param])
    };
    assert_eq!(density("@1", 3.0), Ok(1.0));
    for (text, param) in [
        ("sqrt(@1 * @0)", -1.0),
        ("log(@1 * @0)", 0.0),
        ("@1 / (@0 - @0)", 1.0),
        ("@0 * @1", 0.0),
        ("@0 * @1", -2.0),
        ("@0 * @1", f64::NAN),
        ("exp(@1 * @0)", 1e6),
    ] {
        let result = density(text, param);
        assert!(result.is_err(), "{text} at {param}: {result:?}");
    }
}

#[test]
fn ranges_of_tiny_and_huge_counts_end() {
    let (lo, hi) = gamma_parameter_range(0.01);
    assert!(lo == 0.0 && hi > 1.01 && hi < 100.0, "[{lo}, {hi}]");
    for n in [1e34, 1e100] {
        let (lo, hi) = poisson_observable_range(n, GMN_TAIL);
        assert!(lo <= n && n <= hi, "{n:e}: [{lo:e}, {hi:e}]");
    }
}

#[test]
fn poisson_errors_of_odd_contents_are_numbers_or_nan() {
    let errors = poisson_errors(&[0.0, f64::NAN, f64::INFINITY, -4.0, 9.0]);
    assert_eq!(errors[0].0, 0.0);
    assert!((errors[0].1 - 1.841).abs() < 1e-3);
    assert!(errors[1].0.is_nan() && errors[2].1.is_nan());
    // A negative content switches the histogram to normal errors from that bin on.
    assert_eq!(errors[3..], [(2.0, 2.0), (3.0, 3.0)]);
}

fn exotics() -> Vec<ExoticConstraint> {
    let name = || "k".to_string();
    vec![
        ExoticConstraint::from_gmm_delta("k", 0, 0.2).unwrap(),
        ExoticConstraint::TruncatedGauss {
            name: name(),
            param_idx: 0,
            mean: 1.0,
            sigma: 0.3,
            lo: 0.0,
            hi: 2.0,
        },
        ExoticConstraint::Uniform {
            name: name(),
            param_idx: 0,
            lo: 0.0,
            hi: 2.0,
        },
        ExoticConstraint::from_combine_dfd("k", 0, 0.0, 10.0).unwrap(),
        ExoticConstraint::DoubleFermiDirac {
            name: name(),
            param_idx: 0,
            lo: 0.0,
            hi: 2.0,
            width: 0.1,
        },
    ]
}

#[test]
fn constraints_accept_a_user_range_outside_their_support() {
    // As `--setParameterRanges k=5,6` gives a saturated goodness of fit, and the same below the support.
    for range in [(5.0, 6.0), (-6.0, -5.0), (6.0, 5.0)] {
        for constraint in exotics() {
            let kind = constraint.kind_str();
            let best = constraint.saturated_param_for_gobs(1.0, range);
            assert!(best.is_finite(), "{kind} on {range:?}: {best}");
            if let Some(asimov) = constraint.asimov_gobs_for_param(1.0, range) {
                assert!(asimov.is_finite(), "{kind} on {range:?}: {asimov}");
            }
            if let Some(drawn) = constraint.sample_gobs(1.0, range, &mut Rng::new(7)) {
                assert!(drawn.is_finite(), "{kind} on {range:?}: {drawn}");
            }
        }
    }
}

#[test]
fn constraints_with_no_width_or_inverted_support_are_invalid() {
    let name = || "k".to_string();
    for constraint in exotics() {
        assert_eq!(constraint.validate(), Ok(()));
    }
    for delta in [0.0, -0.1, f64::NAN, f64::INFINITY] {
        assert!(
            ExoticConstraint::from_gmm_delta("k", 0, delta).is_err(),
            "{delta}"
        );
        assert!(
            ExoticConstraint::from_combine_dfd("k", 0, 0.0, delta).is_err(),
            "{delta}"
        );
    }
    let no_width = ExoticConstraint::DoubleFermiDirac {
        name: name(),
        param_idx: 0,
        lo: 0.0,
        hi: 2.0,
        width: 0.0,
    };
    let inverted = ExoticConstraint::Uniform {
        name: name(),
        param_idx: 0,
        lo: 2.0,
        hi: 0.0,
    };
    for constraint in [no_width, inverted] {
        assert!(constraint.validate().is_err(), "{constraint:?}");
        assert!(
            constraint.sample(&mut Rng::new(7)).is_nan(),
            "{constraint:?}"
        );
    }
}

#[test]
fn runtime_defines_are_known_and_boolean() {
    let parse = |flags: &str| SemanticRtdConfig::parse_rtd_flags(&[flags.to_string()]);
    assert_eq!(parse(" , ,"), Ok(SemanticRtdConfig::default()));
    let config = parse("gentle-lee, UNBOUND_GAUSSIANS=on,OPTIMIZE_BOUNDS=0").unwrap();
    assert!(config.gentle_lee && config.unbound_gaussians && !config.optimize_bounds);
    for bad in [
        "=1",
        "GENTLE_LEE=2",
        "GENTLE_LEE=",
        "GENTLE_LEE=1=1",
        "NO_SUCH_DEFINE",
    ] {
        assert!(parse(bad).is_err(), "{bad}");
    }
}

#[test]
fn root_finding_needs_a_bracket_of_numbers() {
    let solve = |a, b, f: fn(f64) -> f64| brentq(&mut { f }, a, b, 1e-12, 1e-12, 100);
    assert_eq!(solve(0.0, 1.0, |x| x), Ok(0.0));
    for (a, b, f) in [
        (1.0, 2.0, (|x| x) as fn(f64) -> f64),
        (f64::NAN, 1.0, |x| x),
        (-1.0, f64::INFINITY, |x| x),
        (-1.0, 1.0, |_| f64::NAN),
        (-1.0, 1.0, |x| x / 0.0),
        (-1.0, 2.0, |x| if x.abs() < 0.6 { f64::NAN } else { x }),
    ] {
        let result = solve(a, b, f);
        assert!(result.is_err(), "[{a}, {b}]: {result:?}");
    }
}

#[test]
fn signal_names_without_masses_are_an_error() {
    assert_eq!(masses("TChiWZ_300_292p5"), Ok((300.0, 292.5)));
    for name in [
        "",
        "_",
        "signal",
        "S_300",
        "S_300_",
        "S_3p_2",
        "S_-300_100",
        "nan",
        "inf",
        "1e999",
    ] {
        let result = masses(name);
        assert!(result.is_err(), "{name:?}: {result:?}");
    }
    for token in [
        "", "p5", "29p", "2p9p5", ".5", "29.", "-1", "1e5", "nan", "٣",
    ] {
        assert_eq!(parse_mass_token(token), None, "{token:?}");
    }
    assert_eq!(parse_mass_token(&"9".repeat(400)), None);
}
