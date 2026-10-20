//! Python's `g` number format, so messages read the same as the Python reference's.

/// `format(value, f".{precision}g")`: `precision` significant digits, trailing zeros dropped, scientific notation
/// (`1.5e-05`, `2e+06`) when the exponent is below -4 or at least `precision`.
pub fn g(value: f64, precision: usize) -> String {
    if value.is_nan() {
        return "nan".into();
    }
    if value.is_infinite() {
        return if value > 0.0 {
            "inf".into()
        } else {
            "-inf".into()
        };
    }
    let p = precision.max(1);
    if value == 0.0 {
        return if value.is_sign_negative() {
            "-0".into()
        } else {
            "0".into()
        };
    }
    // The exponent after rounding to p significant digits, as Python decides it.
    let scientific = format!("{:.*e}", p - 1, value);
    let (mantissa, exponent) = scientific
        .split_once('e')
        .expect("Rust's {:e} has an exponent");
    let exponent: i32 = exponent.parse().expect("an integer exponent");
    if exponent < -4 || exponent >= p as i32 {
        let mantissa = strip_zeros(mantissa);
        let sign = if exponent < 0 { '-' } else { '+' };
        format!("{mantissa}e{sign}{:02}", exponent.abs())
    } else {
        let decimals = (p as i32 - 1 - exponent).max(0) as usize;
        strip_zeros(&format!("{value:.decimals$}")).to_string()
    }
}

fn strip_zeros(text: &str) -> &str {
    if text.contains('.') {
        text.trim_end_matches('0').trim_end_matches('.')
    } else {
        text
    }
}

#[cfg(test)]
mod tests {
    use super::g;

    #[test]
    fn as_python() {
        // Each pair checked with Python 3.13's format(value, '.Ng').
        assert_eq!(g(3.0, 6), "3");
        assert_eq!(g(1.0, 3), "1");
        assert_eq!(g(15.93, 3), "15.9");
        assert_eq!(g(2.7612, 3), "2.76");
        assert_eq!(g(1.03e-8, 3), "1.03e-08");
        assert_eq!(g(4.0e-5, 3), "4e-05");
        assert_eq!(g(0.0001234, 3), "0.000123");
        assert_eq!(g(2920.4, 3), "2.92e+03");
        assert_eq!(g(999.6, 3), "1e+03");
        assert_eq!(g(-0.5, 3), "-0.5");
        assert_eq!(g(123456.0, 6), "123456");
        assert_eq!(g(1234567.0, 6), "1.23457e+06");
        assert_eq!(g(0.0, 3), "0");
        assert_eq!(g(-1e-300, 3), "-1e-300");
    }
}
