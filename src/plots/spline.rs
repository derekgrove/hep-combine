//! The not-a-knot cubic spline of likelihood scans ($C^2$, exact on polynomials up to degree 3).

/// Piecewise cubic through the knots `x`: `a + b t + c t^2 + d t^3` with `t` the distance from the knot to the left.
pub struct CubicSpline {
    /// The knots, ascending.
    pub x: Vec<f64>,
    a: Vec<f64>,
    b: Vec<f64>,
    c: Vec<f64>,
    d: Vec<f64>,
}

impl CubicSpline {
    /// The spline through `(x[i], y[i])`; `None` if there are fewer than two points, `x` does not increase, or the
    /// system is singular.
    pub fn not_a_knot(x: &[f64], y: &[f64]) -> Option<Self> {
        let n = x.len();
        if n < 2 || y.len() != n {
            return None;
        }
        let h: Vec<f64> = x.windows(2).map(|w| w[1] - w[0]).collect();
        if h.iter().any(|&step| step <= 0.0 || !step.is_finite()) {
            return None;
        }
        let slope: Vec<f64> = (0..n - 1).map(|i| (y[i + 1] - y[i]) / h[i]).collect();
        let (b, c, d) = match n {
            2 => (slope, vec![0.0], vec![0.0]),
            3 => {
                let c = (slope[1] - slope[0]) / (h[0] + h[1]);
                let b = vec![slope[0] - c * h[0], slope[0] + c * h[0]];
                (b, vec![c; 2], vec![0.0; 2])
            }
            _ => {
                let m = second_derivatives(&h, &slope)?;
                let segments = 0..n - 1;
                let b = |i: usize| slope[i] - h[i] * (2.0 * m[i] + m[i + 1]) / 6.0;
                let d = |i: usize| (m[i + 1] - m[i]) / (6.0 * h[i]);
                (
                    segments.clone().map(b).collect(),
                    segments.clone().map(|i| 0.5 * m[i]).collect(),
                    segments.map(d).collect(),
                )
            }
        };
        let (x, a) = (x.to_vec(), y[..n - 1].to_vec());
        Some(CubicSpline { x, a, b, c, d })
    }

    /// The value at `x`, constant outside the knots.
    pub fn eval(&self, x: f64) -> f64 {
        let last = self.x.len() - 1;
        let clamped = x.clamp(self.x[0], self.x[last]);
        let i = self.x.partition_point(|&knot| knot < clamped);
        let i = i.saturating_sub(1).min(last - 1);
        let t = clamped - self.x[i];
        ((self.d[i] * t + self.c[i]) * t + self.b[i]) * t + self.a[i]
    }

    /// The coefficients of `t`, `t^2` and `t^3` in segment `i`.
    pub fn coefficients(&self, i: usize) -> (f64, f64, f64) {
        (self.b[i], self.c[i], self.d[i])
    }
}

/// The second derivatives at the knots, from the knot distances `h` and the slopes between knots (at least three).
fn second_derivatives(h: &[f64], slope: &[f64]) -> Option<Vec<f64>> {
    let n = h.len() + 1;
    let k = n - 2;
    let (mut lower, mut diagonal, mut upper) = (vec![0.0; k], vec![0.0; k], vec![0.0; k]);
    for j in 0..k {
        let (left, right) = (h[j], h[j + 1]);
        if j == 0 {
            diagonal[0] = (left + right) * (left + 2.0 * right) / right;
            upper[0] = (right * right - left * left) / right;
        } else if j == k - 1 {
            lower[j] = (left * left - right * right) / left;
            diagonal[j] = (left + right) * (2.0 * left + right) / left;
        } else {
            lower[j] = left;
            diagonal[j] = 2.0 * (left + right);
            upper[j] = right;
        }
    }
    let rhs: Vec<f64> = slope.windows(2).map(|s| 6.0 * (s[1] - s[0])).collect();
    let inner = solve_tridiagonal(&lower, &diagonal, &upper, &rhs)?;
    let mut m = vec![0.0; n];
    m[1..n - 1].copy_from_slice(&inner);
    m[0] = ((h[0] + h[1]) * m[1] - h[0] * m[2]) / h[1];
    m[n - 1] = ((h[n - 3] + h[n - 2]) * m[n - 2] - h[n - 2] * m[n - 3]) / h[n - 3];
    Some(m)
}

/// Thomas' algorithm; `None` if the system is singular.
fn solve_tridiagonal(
    lower: &[f64],
    diagonal: &[f64],
    upper: &[f64],
    rhs: &[f64],
) -> Option<Vec<f64>> {
    let n = diagonal.len();
    let mut upper_reduced = vec![0.0; n];
    let mut x = vec![0.0; n];
    for i in 0..n {
        let (left, before) = match i {
            0 => (0.0, 0.0),
            _ => (upper_reduced[i - 1], x[i - 1]),
        };
        let pivot = diagonal[i] - lower[i] * left;
        if pivot.abs() < 1e-15 || !pivot.is_finite() {
            return None;
        }
        upper_reduced[i] = upper[i] / pivot;
        x[i] = (rhs[i] - lower[i] * before) / pivot;
    }
    for i in (0..n - 1).rev() {
        x[i] -= upper_reduced[i] * x[i + 1];
    }
    x.iter().all(|v| v.is_finite()).then_some(x)
}
