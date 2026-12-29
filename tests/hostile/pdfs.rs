//! Densities, their integrals and derivatives, morphing and formulas.

use hep_combine::exotic_pdfs::ExoticConstraint;
use hep_combine::fit::Rng;
use hep_combine::names::{masses, parse_mass_token};
use hep_combine::pdfs::*;
use hep_combine::pdfs::special::landau_pdf_deriv_cdf;
use hep_combine::root_math::{gamma_parameter_range, poisson_observable_range, GMN_TAIL};

fn gaussian(obs_idx: usize, mean: ParamRef, sigma: ParamRef) -> Pdf {
    Pdf::Gaussian(Gaussian {
        obs_idx,
        mean,
        sigma,
    })
}

#[test]
fn landau_of_nan_is_nan_and_infinite_arguments_saturate() {
    let (pdf, deriv, cdf) = landau_pdf_deriv_cdf(f64::NAN);
    assert!(pdf.is_nan() && deriv.is_nan() && cdf.is_nan());
    assert_eq!(landau_pdf_deriv_cdf(f64::INFINITY), (0.0, 0.0, 1.0));
    assert_eq!(landau_pdf_deriv_cdf(f64::NEG_INFINITY), (0.0, 0.0, 0.0));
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
fn ranges_of_tiny_and_huge_counts_end() {
    let (lo, hi) = gamma_parameter_range(0.01);
    assert!(lo == 0.0 && hi > 1.01 && hi < 100.0, "[{lo}, {hi}]");
    for n in [1e34, 1e100] {
        let (lo, hi) = poisson_observable_range(n, GMN_TAIL);
        assert!(lo <= n && n <= hi, "{n:e}: [{lo:e}, {hi:e}]");
    }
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
