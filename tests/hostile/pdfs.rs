//! Densities, their integrals and derivatives, morphing and formulas.

use hep_combine::pdfs::special::landau_pdf_deriv_cdf;

#[test]
fn landau_of_nan_is_nan_and_infinite_arguments_saturate() {
    let (pdf, deriv, cdf) = landau_pdf_deriv_cdf(f64::NAN);
    assert!(pdf.is_nan() && deriv.is_nan() && cdf.is_nan());
    assert_eq!(landau_pdf_deriv_cdf(f64::INFINITY), (0.0, 0.0, 1.0));
    assert_eq!(landau_pdf_deriv_cdf(f64::NEG_INFINITY), (0.0, 0.0, 0.0));
}
