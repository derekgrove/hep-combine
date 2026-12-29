//! Brent's root finder, step for step as scipy's `brentq` (`scipy/optimize/Zeros/brentq.c`), so the points it
//! evaluates (and with them the warm starts of the fits behind each evaluation) are those of the Python reference.

/// A root of `f` in [a, b], where f(a) and f(b) have opposite signs: inverse quadratic interpolation, secant and
/// bisection steps (Brent 1973), until the bracket is narrower than `xtol + rtol |x|`. The values are scipy's
/// arguments; scipy's default `maxiter` is 100.
pub fn brentq(
    f: &mut dyn FnMut(f64) -> f64,
    a: f64,
    b: f64,
    xtol: f64,
    rtol: f64,
    maxiter: usize,
) -> Result<f64, String> {
    if !a.is_finite() || !b.is_finite() {
        return Err(format!("brentq: non-finite bracket endpoints [{a}, {b}]"));
    }
    let (mut xpre, mut xcur) = (a, b);
    let (mut xblk, mut fblk, mut spre, mut scur) = (0.0, 0.0, 0.0, 0.0);
    let mut fpre = f(xpre);
    if fpre.is_nan() {
        return Err(format!("brentq: NaN evaluation f({xpre}) = {fpre}"));
    }
    let mut fcur = f(xcur);
    if fcur.is_nan() {
        return Err(format!("brentq: NaN evaluation f({xcur}) = {fcur}"));
    }
    if !fpre.is_finite() && !fcur.is_finite() {
        return Err(format!(
            "brentq: both bracket evaluations non-finite (f({a}) = {fpre}, f({b}) = {fcur})"
        ));
    }
    if fpre == 0.0 {
        return Ok(xpre);
    }
    if fcur == 0.0 {
        return Ok(xcur);
    }
    if fpre.is_sign_negative() == fcur.is_sign_negative() {
        return Err(format!(
            "f(a) and f(b) must have different signs (f({a}) = {fpre}, f({b}) = {fcur})"
        ));
    }
    let mut had_finite_bracket = fpre.is_finite() && fcur.is_finite();
    for _ in 0..maxiter {
        if fpre != 0.0 && fcur != 0.0 && fpre.is_sign_negative() != fcur.is_sign_negative() {
            // the root lies between xpre and xcur: xpre becomes the other end of the bracket
            xblk = xpre;
            fblk = fpre;
            spre = xcur - xpre;
            scur = spre;
        }
        if fblk.is_finite() && fcur.is_finite() {
            had_finite_bracket = true;
        }
        if fblk.abs() < fcur.abs() {
            // keep the best point in xcur
            xpre = xcur;
            xcur = xblk;
            xblk = xpre;
            fpre = fcur;
            fcur = fblk;
            fblk = fpre;
        }

        let delta = (xtol + rtol * xcur.abs()) / 2.0;
        let sbis = (xblk - xcur) / 2.0;
        if fcur == 0.0 {
            return Ok(xcur);
        }
        if sbis.abs() < delta {
            if !fcur.is_finite() || !fblk.is_finite() {
                return Err(format!(
                    "brentq: bracket collapsed onto non-finite wall at x = {xcur} (f = {fcur}, fblk = {fblk})"
                ));
            }
            return Ok(xcur);
        }

        let all_finite = fpre.is_finite() && fcur.is_finite() && fblk.is_finite();
        if all_finite && spre.abs() > delta && fcur.abs() < fpre.abs() {
            let stry = if xpre == xblk {
                // interpolate (secant)
                -fcur * (xcur - xpre) / (fcur - fpre)
            } else {
                // extrapolate (inverse quadratic)
                let dpre = (fpre - fcur) / (xpre - xcur);
                let dblk = (fblk - fcur) / (xblk - xcur);
                -fcur * (fblk * dblk - fpre * dpre) / (dblk * dpre * (fblk - fpre))
            };
            if stry.is_finite() && 2.0 * stry.abs() < spre.abs().min(3.0 * sbis.abs() - delta) {
                // a good short step
                spre = scur;
                scur = stry;
            } else {
                spre = sbis;
                scur = sbis;
            }
        } else {
            // bisect (also forced while shrinking away from a +-inf domain wall)
            spre = sbis;
            scur = sbis;
        }

        xpre = xcur;
        fpre = fcur;
        if scur.abs() > delta {
            xcur += scur;
        } else {
            xcur += if sbis > 0.0 { delta } else { -delta };
        }
        if !xcur.is_finite() {
            return Err(format!("brentq: non-finite iterate x = {xcur}"));
        }
        fcur = f(xcur);
        if fcur.is_nan() {
            return Err(format!("brentq: NaN evaluation f({xcur}) = {fcur}"));
        }
        if !fcur.is_finite()
            && (had_finite_bracket || fcur.is_sign_negative() == fpre.is_sign_negative())
        {
            return Err(format!("brentq: non-finite evaluation f({xcur}) = {fcur}"));
        }
    }
    Err(format!(
        "brentq: no convergence in {maxiter} iterations (last x {xcur})"
    ))
}

#[cfg(test)]
mod tests {
    use super::brentq;

    #[test]
    fn finds_square_root_of_two() {
        let mut calls = 0;
        let root = brentq(
            &mut |x| {
                calls += 1;
                x * x - 2.0
            },
            0.0,
            2.0,
            1e-12,
            1e-12,
            100,
        )
        .unwrap();
        // scipy.optimize.brentq(lambda x: x*x - 2, 0, 2, xtol=1e-12, rtol=1e-12, full_output=True): this root,
        // in 9 calls
        assert_eq!((root, calls), (1.4142135623731364, 9));
    }

    #[test]
    fn same_signs_are_an_error() {
        assert!(brentq(&mut |x| x * x + 1.0, 0.0, 2.0, 1e-12, 1e-12, 100).is_err());
    }
}
