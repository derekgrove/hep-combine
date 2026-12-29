//! A Newton step within a trust region, by conjugate gradients (Steihaug and Toint).

use super::{add_scaled, dot, squared_length, HessianProducts};

/// Termination status of the Steihaug-Toint conjugate-gradient trust-region subproblem.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum End {
    /// Converged to the quadratic-model minimum within the requested CG tolerance.
    Converged,
    /// Reached the trust-region boundary along a positive-curvature direction.
    Edge,
    /// Reached the trust-region boundary along a negative-curvature direction.
    NegativeCurvature,
    /// Exhausted the CG iteration budget or encountered a non-finite Hessian-vector product.
    Stopped,
}

pub(super) struct Step {
    pub step: Vec<f64>,
    /// How much lower the quadratic model of the NLL is there.
    pub decrease: f64,
    /// The length in the metric.
    pub length: f64,
    pub end: End,
}

/// How far a point can go along a direction until its distance from the origin is `radius`; `point2` and
/// `direction2` are their squared lengths and `product` is their scalar product.
fn distance_to_edge(point2: f64, product: f64, direction2: f64, radius: f64) -> f64 {
    let missing = radius * radius - point2;
    if direction2 <= 0.0 || missing <= 0.0 {
        return 0.0;
    }
    let root = (product * product + direction2 * missing).sqrt();
    if product >= 0.0 {
        missing / (product + root).max(1e-30)
    } else {
        (root - product) / direction2
    }
}

/// The minimum of the quadratic model with the `gradient` and the `hessian` within `radius`, in the metric with the
/// diagonal `metric`. The conjugate gradients stop at a gradient `accuracy` times the first one, or a smaller one near
/// the minimum of the NLL.
pub(super) fn step_within(
    radius: f64,
    gradient: &[f64],
    metric: &[f64],
    hessian: &mut HessianProducts<'_>,
    accuracy: f64,
    max_iterations: usize,
) -> Step {
    let inverse: Vec<f64> = metric.iter().map(|m| 1.0 / m).collect();
    let mut step = vec![0.0; gradient.len()];
    let mut residual = gradient.to_vec();
    let mut size2 = squared_length(&residual, &inverse);
    let size = size2.sqrt();
    if size == 0.0 {
        return Step {
            step,
            decrease: 0.0,
            length: 0.0,
            end: End::Converged,
        };
    }
    let mut accuracy = accuracy.min(size.sqrt()).max(1e-7);
    if size < 1e-3 {
        accuracy = accuracy.min(1e-4);
    }
    let target = (accuracy * size).max(1e-13);

    let downhill = |residual: &[f64]| -> Vec<f64> {
        let terms = residual.iter().zip(&inverse);
        terms.map(|(r, weight)| -(r * weight)).collect()
    };
    let mut direction = downhill(&residual);
    let mut change = 0.0;
    let mut length2 = 0.0;
    let mut end = End::Stopped;
    for _ in 0..max_iterations {
        let product = hessian.times(&direction);
        let curvature = dot(&direction, &product);
        let direction2 = squared_length(&direction, metric);
        let along: f64 = (0..step.len())
            .map(|i| metric[i] * step[i] * direction[i])
            .sum();
        let slope = dot(&residual, &direction);
        let is_convex = curvature.is_finite() && curvature > 1e-16 * direction2.max(1e-30);
        let newton = size2 / curvature;
        let next_length2 = length2 + 2.0 * newton * along + newton * newton * direction2;
        if !is_convex || next_length2 >= radius * radius {
            let far = distance_to_edge(length2, along, direction2, radius);
            add_scaled(&mut step, far, &direction);
            (end, change) = if is_convex {
                (
                    End::Edge,
                    change + far * slope + 0.5 * far * far * curvature,
                )
            } else {
                let curvature = curvature.min(0.0);
                let change = change + far * slope + 0.5 * far * far * curvature;
                (End::NegativeCurvature, change)
            };
            length2 = radius * radius;
            break;
        }
        change += newton * slope + 0.5 * newton * newton * curvature;
        length2 = next_length2.max(0.0);
        add_scaled(&mut step, newton, &direction);
        add_scaled(&mut residual, newton, &product);
        let next = squared_length(&residual, &inverse);
        if !next.is_finite() {
            break;
        }
        if next.sqrt() <= target {
            end = End::Converged;
            break;
        }
        let beta = next / size2;
        for (d, new) in direction.iter_mut().zip(downhill(&residual)) {
            *d = new + beta * *d;
        }
        size2 = next;
    }
    Step {
        step,
        decrease: -change,
        length: length2.sqrt(),
        end,
    }
}
