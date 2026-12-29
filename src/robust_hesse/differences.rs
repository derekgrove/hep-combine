//! Combine's finite differences: a stencil for every variable, the Hessian from them, and its inverse without the
//! variables that keep it from being positive definite.

use nalgebra::{DMatrix, DVector};
use rayon::prelude::*;

const TARGET: f64 = 0.1;
const LOW: f64 = 0.095;
const HIGH: f64 = 0.105;

/// A function around its minimum, which several threads can evaluate.
pub(super) trait Surface: Sync {
    /// What a thread needs to evaluate it.
    type Buffers;

    fn buffers(&self) -> Self::Buffers;

    /// How much the function rises when the variables `moves` have the given values and the others stay.
    fn rise(&self, buffers: &mut Self::Buffers, moves: &[(usize, f64)]) -> f64;
}

/// A variable's three stencil points in units of `scale`, and their finite-difference coefficients for the first and
/// second derivative; the middle one may be off centre when the two sides reached the band at different distances.
pub(super) struct Stencil {
    pub scale: f64,
    pub points: [f64; 3],
    pub first: [f64; 3],
    pub second: [f64; 3],
}

impl Stencil {
    /// The stencil of a variable at `x` whose function rises by `rise(value)`, with `step` the first distance to try;
    /// and the number of evaluations. `None` if neither side has a usable point within `bounds`.
    pub fn find(
        mut rise: impl FnMut(f64) -> f64,
        x: f64,
        step: f64,
        (lo, hi): (f64, f64),
    ) -> (Option<Self>, usize) {
        let mut evaluations = 0;
        let mut counted = |value: f64| {
            evaluations += 1;
            rise(value)
        };
        let step = if step > 0.0 && step.is_finite() {
            step
        } else {
            1e-3
        };
        let up = side(&mut counted, x, step, hi).filter(|h| *h > 0.0);
        let down = side(&mut counted, x, -step, lo).filter(|l| *l < 0.0);
        let (scale, points) = match (down, up) {
            (Some(down), Some(up)) => {
                let scale = 0.5 * (up - down);
                (scale, [down / scale, 0.0, up / scale])
            }
            (None, Some(up)) => (up, [0.0, 0.5, 1.0]),
            (Some(down), None) => (-down, [-1.0, -0.5, 0.0]),
            (None, None) => return (None, evaluations),
        };
        let stencil = coefficients(points).filter(|_| scale.is_finite() && scale > 0.0);
        let stencil = stencil.map(|[first, second]| Stencil {
            scale,
            points,
            first,
            second,
        });
        (stencil, evaluations)
    }
}

/// The coefficients of three points for the first and the second derivative: the solutions of the Vandermonde system
/// (Combine's `getFdCoeffs`). `None` if the points are not finite or not distinct (`INF-16`).
fn coefficients(points: [f64; 3]) -> Option<[[f64; 3]; 2]> {
    if points.iter().any(|p| !p.is_finite()) {
        return None;
    }
    let powers = DMatrix::from_fn(3, 3, |r, c| points[c].powi(r as i32)).lu();
    let solve = |rhs: [f64; 3]| {
        let x = powers.solve(&DVector::from_column_slice(&rhs))?;
        let is_finite = x.iter().all(|v| v.is_finite());
        is_finite.then(|| [x[0], x[1], x[2]])
    };
    Some([solve([0.0, 1.0, 0.0])?, solve([0.0, 0.0, 2.0])?])
}

/// One side of a variable: the distance from `x` at which the function has risen into the band, if there is one
/// before the bound. The sign of `step` is the side.
fn side(rise: &mut dyn FnMut(f64) -> f64, x: f64, step: f64, bound: f64) -> Option<f64> {
    if !x.is_finite() {
        return None;
    }
    let towards = |distance: f64| {
        if step > 0.0 {
            (x + distance).min(bound)
        } else {
            (x + distance).max(bound)
        }
    };
    let is_at_bound = |value: f64| (value - bound).abs() < 1e-12;
    let mut trial = towards(step);
    if !trial.is_finite() || trial == x {
        return None;
    }
    let mut d = rise(trial);
    if d < LOW && !is_at_bound(trial) {
        // findBound: double until past the target, or the bound
        let mut multiple = 2.0;
        for _ in 0..100 {
            trial = towards(step * multiple);
            if !trial.is_finite() {
                return None;
            }
            d = rise(trial);
            if d.is_nan() || d > TARGET || is_at_bound(trial) {
                break;
            }
            multiple *= 2.0;
        }
    }
    if d.is_nan() || d < LOW {
        return None;
    }
    if d > HIGH {
        // improveWithBisect, between x and the point
        let (mut near, mut far) = (x, trial);
        for _ in 0..20 {
            trial = 0.5 * (near + far);
            d = rise(trial);
            if d < LOW {
                near = trial;
            } else if d.is_nan() || d > HIGH {
                far = trial;
            } else {
                break;
            }
        }
    }
    let distance = trial - x;
    (distance.is_finite() && distance != 0.0 && d.is_finite()).then_some(distance)
}

/// The rises of a function at the points of one variable's stencil.
pub(super) struct FirstDifferences<T> {
    pub rises: [f64; 3],
    /// What was kept of each evaluation; `None` at the minimum itself, where there is none.
    pub kept: [Option<T>; 3],
}

/// The variables that have a stencil.
pub(super) struct Variables {
    /// Their indices.
    pub kept: Vec<usize>,
    pub stencils: Vec<Stencil>,
    /// The other variables.
    pub removed: Vec<usize>,
    /// Evaluations of the function so far.
    pub evaluations: usize,
    x: Vec<f64>,
}

impl Variables {
    pub fn new<S: Surface>(surface: &S, x: &[f64], steps: &[f64], bounds: &[(f64, f64)]) -> Self {
        let find = |buffers: &mut S::Buffers, i: usize| {
            let rise = |value: f64| surface.rise(buffers, &[(i, value)]);
            Stencil::find(rise, x[i], steps[i], bounds[i])
        };
        let found = (0..x.len()).into_par_iter();
        let found: Vec<(Option<Stencil>, usize)> =
            found.map_init(|| surface.buffers(), find).collect();
        let mut variables = Variables {
            kept: Vec::new(),
            stencils: Vec::new(),
            removed: Vec::new(),
            evaluations: found.iter().map(|(_, evaluations)| evaluations).sum(),
            x: x.to_vec(),
        };
        for (i, (stencil, _)) in found.into_iter().enumerate() {
            match stencil {
                Some(stencil) => {
                    variables.kept.push(i);
                    variables.stencils.push(stencil);
                }
                None => variables.removed.push(i),
            }
        }
        variables
    }

    /// Kept variable `a` moved to a point of its stencil.
    fn moved(&self, a: usize, point: f64) -> (usize, f64) {
        let i = self.kept[a];
        (i, self.x[i] + point * self.stencils[a].scale)
    }

    /// The function at every variable's stencil, keeping `keep(buffers)` of each evaluation.
    pub fn first_differences<S: Surface, T: Send>(
        &mut self,
        surface: &S,
        keep: impl Fn(&S::Buffers) -> T + Sync,
    ) -> Vec<FirstDifferences<T>> {
        self.evaluations += 2 * self.kept.len();
        let of_variable = |buffers: &mut S::Buffers, a: usize| {
            let mut out = FirstDifferences {
                rises: [0.0; 3],
                kept: [None, None, None],
            };
            for (k, &point) in self.stencils[a].points.iter().enumerate() {
                if point != 0.0 {
                    out.rises[k] = surface.rise(buffers, &[self.moved(a, point)]);
                    out.kept[k] = Some(keep(buffers));
                }
            }
            out
        };
        let variables = (0..self.kept.len()).into_par_iter();
        variables
            .map_init(|| surface.buffers(), of_variable)
            .collect()
    }

    /// The Hessian over the kept variables, in units of their scales; 0 for a pair of variables that is `separate`.
    pub fn hessian<S: Surface, T: Sync>(
        &mut self,
        surface: &S,
        singles: &[FirstDifferences<T>],
        separate: &(dyn Fn(usize, usize) -> bool + Sync),
    ) -> DMatrix<f64> {
        let n = self.kept.len();
        let pairs: Vec<(usize, usize)> = (0..n)
            .flat_map(|a| (a + 1..n).map(move |b| (a, b)))
            .filter(|&(a, b)| !separate(self.kept[a], self.kept[b]))
            .collect();
        self.evaluations += 4 * pairs.len();
        let mixed = |buffers: &mut S::Buffers, &(a, b): &(usize, usize)| {
            let (of_a, of_b) = (&self.stencils[a], &self.stencils[b]);
            let mut sum = 0.0;
            for (k, &point_a) in of_a.points.iter().enumerate() {
                for (l, &point_b) in of_b.points.iter().enumerate() {
                    let rise = if point_b == 0.0 {
                        singles[a].rises[k]
                    } else if point_a == 0.0 {
                        singles[b].rises[l]
                    } else {
                        surface.rise(buffers, &[self.moved(a, point_a), self.moved(b, point_b)])
                    };
                    sum += of_a.first[k] * of_b.first[l] * rise;
                }
            }
            sum
        };
        let mixed: Vec<f64> = (pairs.par_iter())
            .map_init(|| surface.buffers(), mixed)
            .collect();
        let mut hessian = DMatrix::zeros(n, n);
        for (a, (stencil, single)) in self.stencils.iter().zip(singles).enumerate() {
            let terms = stencil.second.iter().zip(&single.rises);
            hessian[(a, a)] = terms.map(|(coefficient, rise)| coefficient * rise).sum();
        }
        for ((a, b), element) in pairs.into_iter().zip(mixed) {
            hessian[(a, b)] = element;
            hessian[(b, a)] = element;
        }
        hessian
    }

    /// An inverse Hessian over the kept variables as the covariance of the first `n` variables.
    pub fn unscaled(&self, inverse: &DMatrix<f64>, n: usize) -> DMatrix<f64> {
        let mut covariance = DMatrix::zeros(n, n);
        let among_first = |a: &usize| self.kept[*a] < n;
        for r in (0..inverse.nrows()).filter(among_first) {
            for c in (0..inverse.ncols()).filter(among_first) {
                covariance[(self.kept[r], self.kept[c])] =
                    inverse[(r, c)] * self.stencils[r].scale * self.stencils[c].scale;
            }
        }
        covariance
    }

    fn remove(&mut self, a: usize) {
        self.stencils.remove(a);
        self.removed.push(self.kept.remove(a));
    }
}

/// The covariance of the first `n` variables. As Combine: up to 20 variables are removed that make the Hessian not
/// finite or not positive definite, but none of the `protected`.
pub(super) fn prune_and_invert(
    hessian: &DMatrix<f64>,
    variables: &mut Variables,
    n: usize,
    protected: &[usize],
) -> DMatrix<f64> {
    let mut hessian = hessian.clone();
    for _ in 0..20 {
        let is_removable = |a: &usize| !protected.contains(&variables.kept[*a]);
        let Some(worst) = worst_variable(&hessian, is_removable) else {
            break;
        };
        variables.remove(worst);
        hessian = hessian.remove_row(worst).remove_column(worst);
    }
    let size = hessian.nrows();
    let is_finite = hessian.iter().all(|v| v.is_finite());
    let inverse = Some(hessian).filter(|_| is_finite);
    let inverse = inverse.and_then(DMatrix::try_inverse);
    let inverse = inverse.unwrap_or_else(|| DMatrix::from_element(size, size, f64::NAN));
    variables.unscaled(&inverse, n)
}

/// The variable to remove from a Hessian that is not finite (the one with the most such elements) or not positive
/// definite (the one with the largest part in the worst direction); `None` if there is nothing to remove.
fn worst_variable(hessian: &DMatrix<f64>, is_removable: impl Fn(&usize) -> bool) -> Option<usize> {
    let n = hessian.nrows();
    let candidates = (0..n).filter(is_removable);
    if hessian.iter().any(|v| !v.is_finite()) {
        let is_bad =
            |a: usize, b: usize| !hessian[(a, b)].is_finite() || !hessian[(b, a)].is_finite();
        let count = |a: usize| (0..n).filter(|&b| is_bad(a, b)).count();
        let bad = candidates.map(|a| (count(a), a));
        let worst = bad
            .filter(|(count, _)| *count > 0)
            .max_by_key(|(count, _)| *count);
        return worst.map(|(_, a)| a);
    }
    if n == 0 {
        return None;
    }
    let eigen = hessian.clone().symmetric_eigen();
    let (index, smallest) = eigen.eigenvalues.argmin();
    if smallest > 1e-12 * eigen.eigenvalues.amax().max(1.0) {
        return None;
    }
    let direction = eigen.eigenvectors.column(index);
    candidates
        .filter(|&a| direction[a].abs() > 1e-12)
        .max_by(|&a, &b| direction[a].abs().total_cmp(&direction[b].abs()))
}
