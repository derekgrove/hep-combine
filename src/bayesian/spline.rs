//! Smooth curves through the points of a table.

/// How far below the highest value of a table of logarithms nothing counts anymore: `e^-60` of it.
const NEGLIGIBLE: f64 = 60.0;

/// A cubic Hermite spline whose slope at a point follows from its two neighbours. A value that is not finite leaves a
/// gap up to the points next to it.
pub(super) struct Spline {
    xs: Vec<f64>,
    ys: Vec<f64>,
    slopes: Vec<f64>,
    highest: f64,
}

/// A piece of a spline between two of its points.
struct Piece {
    width: f64,
    /// The position on the piece, from 0 to 1.
    t: f64,
    values: [f64; 2],
    /// The slopes with respect to `t`.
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

    /// The same with slopes that let the curve only rise or only fall (Fritsch & Carlson 1980).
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
    /// The spline through at least two points with increasing `xs`.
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

    /// The value at `x`: minus infinity in a gap and outside of the points.
    ///
    /// For a likelihood that rises by thousands from one point to the next, a cubic can overshoot by more than what there
    /// is of a peak. Hence the curve does not overshoot next to a point where nothing counts anymore.
    pub fn value(&self, x: f64) -> f64 {
        if let Ok(i) = self.xs.binary_search_by(|other| other.total_cmp(&x)) {
            return self.ys[i];
        }
        let is_inside = self.xs[0] < x && x < self.xs[self.xs.len() - 1];
        let piece = self.piece(x);
        if !(is_inside && piece.values.iter().all(|y| y.is_finite())) {
            f64::NEG_INFINITY
        } else if piece.values[0].min(piece.values[1]) < self.highest - NEGLIGIBLE {
            piece.monotonic().value()
        } else {
            piece.value()
        }
    }

    /// The value and the slope at `x`, or at the nearest end for an `x` outside of the points.
    pub fn value_and_slope(&self, x: f64) -> (f64, f64) {
        let piece = self.piece(x.clamp(self.xs[0], self.xs[self.xs.len() - 1]));
        (piece.value(), piece.slope())
    }
}
