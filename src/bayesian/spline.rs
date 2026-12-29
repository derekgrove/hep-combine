//! Smooth cubic Hermite interpolation over tabulated log-likelihood points.

/// Log-likelihood drop below the peak beyond which density contributions are negligible (`e^-60`).
const NEGLIGIBLE: f64 = 60.0;

/// Cubic Hermite spline whose nodal slopes follow from adjacent secants. Non-finite knot values
/// leave gaps bounded by `-inf` up to the neighboring knots.
pub(super) struct Spline {
    xs: Vec<f64>,
    ys: Vec<f64>,
    slopes: Vec<f64>,
    highest: f64,
}

/// A single spline segment between two adjacent knots.
struct Piece {
    width: f64,
    /// Normalized position along the segment, in `[0, 1]`.
    t: f64,
    values: [f64; 2],
    /// Endpoint derivatives with respect to `t`.
    slopes: [f64; 2],
}

impl Piece {
    fn value(&self) -> f64 {
        let (t, t2) = (self.t, self.t * self.t);
        let t3 = t2 * t;
        (2.0 * t3 - 3.0 * t2 + 1.0) * self.values[0]
            + (t3 - 2.0 * t2 + t) * self.slopes[0]
            + (-2.0 * t3 + 3.0 * t2) * self.values[1]
            + (t3 - t2) * self.slopes[1]
    }

    /// Clamp endpoint slopes so the cubic segment is monotone (Fritsch & Carlson 1980).
    fn monotonic(mut self) -> Self {
        let rise = self.values[1] - self.values[0];
        for slope in &mut self.slopes {
            *slope = slope.clamp((3.0 * rise).min(0.0), (3.0 * rise).max(0.0));
        }
        self
    }

    fn slope(&self) -> f64 {
        let (t, t2) = (self.t, self.t * self.t);
        let along_t = (6.0 * t2 - 6.0 * t) * self.values[0]
            + (3.0 * t2 - 4.0 * t + 1.0) * self.slopes[0]
            + (-6.0 * t2 + 6.0 * t) * self.values[1]
            + (3.0 * t2 - 2.0 * t) * self.slopes[1];
        along_t / self.width
    }
}

impl Spline {
    /// Build a spline through at least two knots with strictly increasing `xs`.
    pub fn new(xs: Vec<f64>, ys: Vec<f64>) -> Self {
        let secant = |i: usize| {
            let is_gap = !(ys[i].is_finite() && ys[i + 1].is_finite());
            (!is_gap).then(|| (ys[i + 1] - ys[i]) / (xs[i + 1] - xs[i]))
        };
        let slope_at = |i: usize| {
            let before = (i > 0).then(|| secant(i - 1)).flatten();
            let after = (i + 1 < xs.len()).then(|| secant(i)).flatten();
            match (before, after) {
                (Some(before), Some(after)) => {
                    let (left, right) = (xs[i] - xs[i - 1], xs[i + 1] - xs[i]);
                    (right * before + left * after) / (left + right)
                }
                (Some(slope), None) | (None, Some(slope)) => slope,
                (None, None) => 0.0,
            }
        };
        let slopes = (0..xs.len()).map(slope_at).collect();
        let finite = ys.iter().copied().filter(|y| y.is_finite());
        let highest = finite.fold(f64::NEG_INFINITY, f64::max);
        Spline {
            xs,
            ys,
            slopes,
            highest,
        }
    }

    fn piece(&self, x: f64) -> Piece {
        let next = self.xs.partition_point(|&other| other <= x);
        let i = next.saturating_sub(1).min(self.xs.len() - 2);
        let width = self.xs[i + 1] - self.xs[i];
        Piece {
            width,
            t: (x - self.xs[i]) / width,
            values: [self.ys[i], self.ys[i + 1]],
            slopes: [self.slopes[i] * width, self.slopes[i + 1] * width],
        }
    }

    /// Interpolated value at `x`, returning `-inf` inside non-finite gaps or outside the knot range.
    ///
    /// When adjacent log-likelihood values drop sharply, an unclamped cubic can overshoot above the
    /// true peak. Any segment deep in the tail or with slopes violating Fritsch-Carlson monotonicity
    /// bounds (unless it genuinely brackets an interior peak) falls back to the monotone cubic.
    pub fn value(&self, x: f64) -> f64 {
        if let Ok(i) = self.xs.binary_search_by(|other| other.total_cmp(&x)) {
            return self.ys[i];
        }
        let is_inside = self.xs[0] < x && x < self.xs[self.xs.len() - 1];
        let piece = self.piece(x);
        if !(is_inside && piece.values.iter().all(|y| y.is_finite())) {
            return f64::NEG_INFINITY;
        }
        let rise = piece.values[1] - piece.values[0];
        let brackets_peak = piece.slopes[0] > 0.0 && piece.slopes[1] < 0.0;
        let exceeds_monotonic_bounds = !brackets_peak
            && piece
                .slopes
                .iter()
                .any(|&s| s * rise < 0.0 || s.abs() > 3.0 * rise.abs());
        if piece.values[0].min(piece.values[1]) < self.highest - NEGLIGIBLE
            || exceeds_monotonic_bounds
        {
            piece.monotonic().value()
        } else {
            piece.value()
        }
    }

    /// Value and derivative at `x`, clamped to the nearest endpoint if `x` is outside the knot range.
    pub fn value_and_slope(&self, x: f64) -> (f64, f64) {
        let piece = self.piece(x.clamp(self.xs[0], self.xs[self.xs.len() - 1]));
        (piece.value(), piece.slope())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cliff_adjacent_cell_does_not_overshoot() {
        let xs = vec![0.0, 1.0, 2.0, 3.0];
        let ys = vec![0.0, -20.0, -50.0, -5000.0];
        let spline = Spline::new(xs.clone(), ys.clone());
        for i in 0..xs.len() - 1 {
            let cap = ys[i].max(ys[i + 1]);
            for k in 1..20 {
                let x = xs[i] + (xs[i + 1] - xs[i]) * (k as f64 / 20.0);
                let y = spline.value(x);
                assert!(
                    y <= cap + 1e-12,
                    "overshoot at x={x}: got {y}, expected <= {cap}"
                );
            }
        }
    }

    #[test]
    fn interior_peak_cell_preserves_smooth_maximum() {
        let spline = Spline::new(vec![0.0, 1.0, 2.0, 3.0], vec![-4.0, -1.0, -1.0, -4.0]);
        assert!(spline.value(1.5) > -1.0);
    }
}
