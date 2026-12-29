//! [`Spline1DCurve`]: interpolation between knots with the algorithms of `RooSpline1D`.

use crate::morph::{check_increasing, Spline1D, Spline1DKind};

/// Differentiable 1D interpolation curve backing [`super::ParamRef::Spline1D`] (`RooSpline1D`).
///
/// Matches ROOT / GSL `RooSpline1D` domain semantics: arguments strictly outside the knot range
/// `[x_min, x_max]` evaluate to `NaN` (never silently extrapolated).
#[derive(Debug, Clone, PartialEq)]
pub enum Spline1DCurve {
    /// Smooth cubic / Akima / PCHIP spline backed by [`crate::morph::Spline1D`].
    Spline(Spline1D),
    /// Piecewise-linear interpolation (`RooSpline1D` with `type_ == "LINEAR"`).
    Linear { xs: Vec<f64>, ys: Vec<f64> },
    /// Exact global degree-$(n-1)$ interpolating polynomial (`RooSpline1D` with
    /// `type_ == "POLYNOMIAL"`), represented in Leja-ordered Newton divided-difference form
    /// over normalized coordinates $u = (x - x_{\text{mid}}) / h \in [-1, 1]$ with exact analytic
    /// Horner derivative.
    Polynomial {
        x_min: f64,
        x_max: f64,
        x_mid: f64,
        half_span: f64,
        /// Leja-ordered normalized knot coordinates $u_i \in [-1, 1]$.
        us: Vec<f64>,
        /// Newton divided-difference coefficients matching `us`.
        dd: Vec<f64>,
    },
}

impl Spline1DCurve {
    /// Construct a 1D interpolation curve matching ROOT/Combine `RooSpline1D` algorithm names
    /// (`"CSPLINE"`, `"LINEAR"`, `"AKIMA"`, `"PCHIP"`, `"NOTAKNOT"`, `"POLYNOMIAL"`).
    ///
    /// Periodic variants (`"CSPLINE_PERIODIC"`, `"AKIMA_PERIODIC"`) are rejected explicitly rather
    /// than silently falling back to non-periodic splines.
    pub fn new(xs: &[f64], ys: &[f64], algo: &str) -> Result<Self, String> {
        let n = xs.len();
        if n < 2 || ys.len() != n {
            return Err(format!(
                "Spline1DCurve::new: need >= 2 knots with matching lengths ({n} vs {})",
                ys.len()
            ));
        }
        if xs.iter().any(|v| !v.is_finite()) || ys.iter().any(|v| !v.is_finite()) {
            return Err("Spline1DCurve::new: knots and values must be finite".into());
        }
        check_increasing(xs, "Spline1DCurve::new: x-knots")?;
        let spline = |kind| Spline1D::new(xs, ys, kind).map(Self::Spline);
        let kind_upper = algo.trim().to_ascii_uppercase();
        match kind_upper.as_str() {
            "LINEAR" => Ok(Self::Linear {
                xs: xs.to_vec(),
                ys: ys.to_vec(),
            }),
            "" | "CSPLINE" | "CUBIC" | "CUBIC_NATURAL" => spline(Spline1DKind::CubicNatural),
            "AKIMA" => spline(Spline1DKind::Akima),
            "PCHIP" | "MONOTONE" => spline(Spline1DKind::Pchip),
            "NOTAKNOT" | "CUBIC_NOT_A_KNOT" => spline(Spline1DKind::CubicNotAKnot),
            "POLYNOMIAL" => Self::polynomial(xs, ys),
            "CSPLINE_PERIODIC" | "AKIMA_PERIODIC" => Err(format!(
                "unsupported RooSpline1D periodic interpolation type '{kind_upper}': periodic boundary splines are not implemented"
            )),
            other => Err(format!(
                "unsupported RooSpline1D interpolation type '{other}'"
            )),
        }
    }

    /// Global degree-(n-1) polynomial interpolation (GSL / RooSpline1D POLYNOMIAL).
    fn polynomial(xs: &[f64], ys: &[f64]) -> Result<Self, String> {
        const MAX_POLY_KNOTS: usize = 64;
        let n = xs.len();
        if n > MAX_POLY_KNOTS {
            return Err(format!(
                "Spline1DCurve::new: POLYNOMIAL interpolation supports at most {MAX_POLY_KNOTS} knots, got {n}"
            ));
        }
        let x_min = xs[0];
        let x_max = xs[n - 1];
        let x_mid = 0.5 * (x_min + x_max);
        let half_span = 0.5 * (x_max - x_min);
        if !half_span.is_finite() || half_span <= 0.0 {
            return Err("Spline1DCurve::new: degenerate knot span for POLYNOMIAL".into());
        }
        let u_raw: Vec<f64> = xs.iter().map(|&xv| (xv - x_mid) / half_span).collect();
        let order = leja_order(&u_raw)?;
        let us: Vec<f64> = order.iter().map(|&i| u_raw[i]).collect();
        let mut dd: Vec<f64> = order.iter().map(|&i| ys[i]).collect();
        for j in 1..n {
            for i in (j..n).rev() {
                let denom = us[i] - us[i - j];
                if denom == 0.0 {
                    return Err(
                        "Spline1DCurve::new: coincident knots in POLYNOMIAL interpolation".into(),
                    );
                }
                dd[i] = (dd[i] - dd[i - 1]) / denom;
            }
        }
        if dd.iter().any(|v| !v.is_finite()) {
            return Err(
                "Spline1DCurve::new: non-finite divided differences in POLYNOMIAL interpolation"
                    .into(),
            );
        }
        Ok(Self::Polynomial {
            x_min,
            x_max,
            x_mid,
            half_span,
            us,
            dd,
        })
    }

    /// Evaluate value $S(x)$, returning `NaN` if `x` is outside `[x_min, x_max]` (matching RooFit/GSL).
    #[inline]
    pub fn eval(&self, x: f64) -> f64 {
        self.eval_and_deriv(x).0
    }

    /// Checked evaluation returning an explicit `Err` when `x` is non-finite or outside `[x_min, x_max]`.
    pub fn try_eval_and_deriv(&self, x: f64) -> Result<(f64, f64), String> {
        let (x_min, x_max) = self.domain();
        if !(x_min..=x_max).contains(&x) {
            return Err(format!(
                "RooSpline1D argument {x} is outside knot domain [{x_min}, {x_max}]"
            ));
        }
        Ok(self.eval_and_deriv(x))
    }

    /// Evaluate both value and exact first derivative `(S(x), S'(x))`.
    /// Returns `(NaN, NaN)` when `x` is non-finite or strictly outside `[x_min, x_max]`
    /// (matching ROOT/GSL `RooSpline1D` out-of-range semantics).
    pub fn eval_and_deriv(&self, x: f64) -> (f64, f64) {
        let (x_min, x_max) = self.domain();
        if !(x_min..=x_max).contains(&x) {
            return (f64::NAN, f64::NAN);
        }
        match self {
            Self::Spline(s) => s.eval_and_deriv(x),
            Self::Linear { xs, ys } => {
                let n = xs.len();
                if n < 2 {
                    return (ys.first().copied().unwrap_or(0.0), 0.0);
                }
                let pos = xs.partition_point(|&xk| xk <= x);
                let seg = pos.saturating_sub(1).min(n - 2);
                let h = xs[seg + 1] - xs[seg];
                let slope = (ys[seg + 1] - ys[seg]) / h;
                (ys[seg] + slope * (x - xs[seg]), slope)
            }
            Self::Polynomial {
                x_mid,
                half_span,
                us,
                dd,
                ..
            } => {
                let n = dd.len();
                let u = (x - x_mid) / half_span;
                let mut val = dd[n - 1];
                let mut dval_du = 0.0_f64;
                for i in (0..n - 1).rev() {
                    let du = u - us[i];
                    dval_du = dval_du * du + val;
                    val = val * du + dd[i];
                }
                (val, dval_du / half_span)
            }
        }
    }

    /// Knot domain `(x_min, x_max)`.
    pub fn domain(&self) -> (f64, f64) {
        match self {
            Self::Spline(s) => s.domain(),
            Self::Linear { xs, .. } => (
                xs.first().copied().unwrap_or(0.0),
                xs.last().copied().unwrap_or(0.0),
            ),
            Self::Polynomial { x_min, x_max, .. } => (*x_min, *x_max),
        }
    }
}

/// Leja ordering of the knots, which minimizes rounding amplification in Newton divided
/// differences while producing the exact same unique interpolating polynomial.
fn leja_order(us: &[f64]) -> Result<Vec<usize>, String> {
    let mut order = vec![0];
    let mut left: Vec<usize> = (1..us.len()).collect();
    while !left.is_empty() {
        let mut best = None;
        let mut best_score = f64::NEG_INFINITY;
        for (slot, &i) in left.iter().enumerate() {
            let mut log_prod = 0.0_f64;
            for &j in &order {
                log_prod += (us[i] - us[j]).abs().ln();
            }
            if log_prod > best_score {
                best_score = log_prod;
                best = Some(slot);
            }
        }
        let best = best.ok_or("Spline1DCurve::new: failed to construct Leja knot ordering")?;
        order.push(left.remove(best));
    }
    Ok(order)
}
