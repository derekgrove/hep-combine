//! Horizontal CDF-quantile / moment template morphing and `Spline1D`/`SplineND` (`G3.06`).
//!
//! - [`horizontal_morph_1d`] & [`horizontal_morph_grid`]: Read (1999) `th1fmorph` exact
//!   CDF-quantile horizontal interpolation returning `(morphed_counts, d_counts_d_param)` with
//!   machine-precision integral conservation, support for arbitrary variable bin widths and
//!   interior zero bins, and exact implicit-function-theorem derivatives (free of Combine's
//!   fixed-buffer and variance-ratio bugs).
//! - [`moment_morph_1d`]: `RooMomentMorph`-style mean and standard-deviation affine shifting
//!   (Baak et al., `arXiv:1410.7388`, using true standard deviations $\sigma_i$ rather than
//!   Combine `CMSHistFunc`'s squared-variance ratio bug) supporting [`MomentMorphMode::Linear`],
//!   [`MomentMorphMode::NonLinear`], [`MomentMorphMode::NonLinearPosFractions`],
//!   [`MomentMorphMode::NonLinearLinFractions`], and [`MomentMorphMode::SineLinear`], with exact
//!   analytic derivatives.
//! - [`Spline1D`]: 1D smooth interpolation (`CubicNatural`, `CubicClamped`, `CubicNotAKnot`,
//!   `Akima`, `Pchip` monotone cubic) with safe configurable out-of-range extrapolation and exact
//!   `eval`, `eval_and_deriv`, and `eval_deriv2`.
//! - [`SplineND`]: multi-dimensional Radial Basis Function (RBF) interpolation (`ThinPlate`,
//!   `Multiquadric`, `Gaussian`, `Cubic`) with optional linear polynomial augmentation, Combine
//!   `RooSplineND` $M^{1/N}/\text{range}_j$ coordinate rescaling, regularized Cholesky/SVD solve,
//!   and exact analytic gradient `eval_and_grad`.

use std::f64::consts::FRAC_PI_2;

use nalgebra::{DMatrix, DVector};

// ============================================================================
// Validation helpers
// ============================================================================

/// `label` starts the error for a pair of values that does not increase.
pub(crate) fn check_increasing(xs: &[f64], label: &str) -> Result<(), String> {
    for w in xs.windows(2) {
        if w[1] <= w[0] {
            return Err(format!(
                "{label} must be strictly increasing ({} >= {})",
                w[0], w[1]
            ));
        }
    }
    Ok(())
}

fn validate_edges(edges: &[f64], ctx: &str) -> Result<usize, String> {
    if edges.len() < 2 {
        return Err(format!("{ctx}: edges must have at least 2 entries (1 bin)"));
    }
    if edges.iter().any(|v| !v.is_finite()) {
        return Err(format!("{ctx}: edges contain non-finite value"));
    }
    check_increasing(edges, &format!("{ctx}: edges"))?;
    Ok(edges.len() - 1)
}

/// Check the parameter values of `n_templates` templates, and the value called `val_name` to
/// morph to.
fn validate_grid(
    grid_vals: &[f64],
    n_templates: usize,
    val: f64,
    val_name: &str,
    ctx: &str,
) -> Result<(), String> {
    if n_templates < 2 || grid_vals.len() != n_templates {
        return Err(format!(
            "{ctx}: need >= 2 templates matching grid_vals len ({n_templates} vs {})",
            grid_vals.len()
        ));
    }
    if !val.is_finite() || grid_vals.iter().any(|v| !v.is_finite()) {
        return Err(format!("{ctx}: grid_vals and {val_name} must be finite"));
    }
    check_increasing(grid_vals, &format!("{ctx}: grid_vals"))
}

fn validate_hist(h: &[f64], n_bins: usize, label: &str, ctx: &str) -> Result<f64, String> {
    if h.len() != n_bins {
        return Err(format!(
            "{ctx}: {label} has {} bins, expected {n_bins}",
            h.len()
        ));
    }
    let mut sum = 0.0;
    for (i, &v) in h.iter().enumerate() {
        if !v.is_finite() {
            return Err(format!("{ctx}: {label}[{i}] is non-finite"));
        }
        if v < 0.0 {
            return Err(format!("{ctx}: {label}[{i}] = {v} must be non-negative"));
        }
        sum += v;
    }
    Ok(sum)
}

/// The segment `i < n_segments` with `at_or_below(i)` true and `at_or_below(i + 1)` false, found
/// by bisection; the first or last segment if there is none.
fn find_segment(n_segments: usize, at_or_below: impl Fn(usize) -> bool) -> usize {
    let mut lo = 0;
    let mut hi = n_segments;
    while lo + 1 < hi {
        let mid = lo + (hi - lo) / 2;
        if at_or_below(mid) {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    lo
}

// ============================================================================
// Horizontal CDF-Quantile Morphing (Read 1999 th1fmorph)
// ============================================================================

#[derive(Debug, Clone, Copy)]
struct ActiveSeg {
    y0: f64,
    y1: f64,
    x0: f64,
    x1: f64,
}

impl ActiveSeg {
    fn x_at(&self, y: f64) -> f64 {
        let dy = self.y1 - self.y0;
        if dy <= 0.0 {
            self.x0
        } else {
            let t = ((y - self.y0) / dy).clamp(0.0, 1.0);
            self.x0 + t * (self.x1 - self.x0)
        }
    }
}

#[derive(Debug, Clone, Copy)]
struct CdfKnot {
    x: f64,
    dx_dw: f64,
    y: f64,
}

fn build_active_segments(edges: &[f64], counts: &[f64], integral: f64) -> Vec<ActiveSeg> {
    let mut segs = Vec::with_capacity(counts.len());
    let mut y_acc = 0.0;
    for (b, &v) in counts.iter().enumerate() {
        if v > 0.0 {
            let y1 = y_acc + v / integral;
            segs.push(ActiveSeg {
                y0: y_acc,
                y1,
                x0: edges[b],
                x1: edges[b + 1],
            });
            y_acc = y1;
        }
    }
    if let Some(last) = segs.last_mut() {
        last.y1 = 1.0;
    }
    segs
}

/// Evaluate the morphed piecewise-linear CDF `F(x; w)` and its exact derivative `dF/dw`
/// via the implicit-function identity $\partial_w F(x; w) = -f(x; w) \, \partial_w Q(F(x; w); w)$.
fn eval_morphed_cdf(knots: &[CdfKnot], x: f64) -> (f64, f64) {
    let m = knots.len();
    if m < 2 {
        return (0.0, 0.0);
    }
    let (first, last) = (&knots[0], &knots[m - 1]);
    let tol = 1e-13 * (last.x - first.x).abs().max(1.0);

    // Density on segment [k, k+1], 0 if it is degenerate.
    let seg_density = |k: usize| -> f64 {
        let dx = knots[k + 1].x - knots[k].x;
        let dy = knots[k + 1].y - knots[k].y;
        if dx > 0.0 {
            dy / dx
        } else {
            0.0
        }
    };
    // On a knot, where the density jumps: the mean of both sides, with 0 beyond the ends.
    let at_knot = |k: usize| -> (f64, f64) {
        let rho_l = if k > 0 { seg_density(k - 1) } else { 0.0 };
        let rho_r = if k + 1 < m { seg_density(k) } else { 0.0 };
        (knots[k].y, -0.5 * (rho_l + rho_r) * knots[k].dx_dw)
    };

    if x < first.x - tol {
        return (0.0, 0.0);
    }
    if (x - first.x).abs() <= tol {
        return at_knot(0);
    }
    if x > last.x + tol {
        return (1.0, 0.0);
    }
    if (x - last.x).abs() <= tol {
        return at_knot(m - 1);
    }

    let mut k = find_segment(m - 1, |i| knots[i].x <= x);
    // Advance past zero-width segments if any
    while k + 1 < m && knots[k + 1].x <= knots[k].x {
        k += 1;
    }
    if k + 1 >= m {
        return (1.0, 0.0);
    }
    if (x - knots[k].x).abs() <= tol {
        return at_knot(k);
    }
    if (x - knots[k + 1].x).abs() <= tol {
        return at_knot(k + 1);
    }

    let dx = knots[k + 1].x - knots[k].x;
    let dy = knots[k + 1].y - knots[k].y;
    let t = (x - knots[k].x) / dx;
    let f = knots[k].y + t * dy;
    let rho = dy / dx;
    let x_prime = (1.0 - t) * knots[k].dx_dw + t * knots[k + 1].dx_dw;
    (f, -rho * x_prime)
}

/// Read (1999) `th1fmorph` exact 1D horizontal CDF-quantile template interpolation.
///
/// Interpolates between two binned templates `h_lo` (at `param_lo`) and `h_hi` (at `param_hi`)
/// defined on bin edges `edges` (length `n_bins + 1`), returning `(morphed_counts, d_counts_d_param)`.
///
/// - Conserves exact linearly interpolated integral $I(m) = (1 - w) I_{\text{lo}} + w I_{\text{hi}}$.
/// - Matches CMS Combine's C++ `th1fmorph` to machine precision ($\le 6\times 10^{-14}$) inside
///   `[min(param_lo, param_hi), max(param_lo, param_hi)]`. Strictly outside the template range,
///   intentionally clamps to the endpoint template (with zero derivative) rather than linearly
///   extrapolating like Combine's `th1fmorph` (which can produce unphysical negative bin yields).
/// - Smoothly shifts resonance peaks in $x$ while preserving peak width (avoiding the double-peak
///   artifact of vertical morphing).
pub fn horizontal_morph_1d(
    edges: &[f64],
    h_lo: &[f64],
    h_hi: &[f64],
    param_lo: f64,
    param_hi: f64,
    param_val: f64,
) -> Result<(Vec<f64>, Vec<f64>), String> {
    let n = validate_edges(edges, "horizontal_morph_1d")?;
    if !param_lo.is_finite() || !param_hi.is_finite() || !param_val.is_finite() {
        return Err("horizontal_morph_1d: parameter values must be finite".into());
    }
    if (param_hi - param_lo).abs() <= 0.0 {
        return Err("horizontal_morph_1d: param_lo and param_hi must be distinct".into());
    }
    let i_lo = validate_hist(h_lo, n, "h_lo", "horizontal_morph_1d")?;
    let i_hi = validate_hist(h_hi, n, "h_hi", "horizontal_morph_1d")?;

    // Order templates so m1 < m2
    let (h1, h2, i1, i2, m1, m2) = if param_lo < param_hi {
        (h_lo, h_hi, i_lo, i_hi, param_lo, param_hi)
    } else {
        (h_hi, h_lo, i_hi, i_lo, param_hi, param_lo)
    };
    let dm = m2 - m1;
    let clamped = param_val < m1 || param_val > m2;
    let w = ((param_val - m1) / dm).clamp(0.0, 1.0);
    let dw_dm = if clamped { 0.0 } else { 1.0 / dm };

    // Handle zero-integral edge cases
    if i1 == 0.0 && i2 == 0.0 {
        return Ok((vec![0.0; n], vec![0.0; n]));
    }
    let scaled = |h: &[f64], factor: f64| -> Vec<f64> { h.iter().map(|&v| factor * v).collect() };
    if i1 == 0.0 {
        return Ok((scaled(h2, w), scaled(h2, dw_dm)));
    }
    if i2 == 0.0 {
        return Ok((scaled(h1, 1.0 - w), scaled(h1, -dw_dm)));
    }

    let segs1 = build_active_segments(edges, h1, i1);
    let segs2 = build_active_segments(edges, h2, i2);

    // Merge CDF quantile segments of h1 and h2
    let knot = |x1: f64, x2: f64, y: f64| CdfKnot {
        x: (1.0 - w) * x1 + w * x2,
        dx_dw: x2 - x1,
        y,
    };
    let mut knots: Vec<CdfKnot> = Vec::with_capacity(segs1.len() + segs2.len() + 4);
    knots.push(knot(segs1[0].x0, segs2[0].x0, 0.0));

    let (mut i, mut j) = (0usize, 0usize);
    let mut y_cur = 0.0;
    while i < segs1.len() && j < segs2.len() {
        let y_next = segs1[i].y1.min(segs2[j].y1);
        if y_next > y_cur {
            knots.push(knot(segs1[i].x_at(y_next), segs2[j].x_at(y_next), y_next));
            y_cur = y_next;
        }
        let adv1 = segs1[i].y1 <= y_next + 1e-15;
        let adv2 = segs2[j].y1 <= y_next + 1e-15;
        if adv1 {
            i += 1;
        }
        if adv2 {
            j += 1;
        }
        if !adv1 && !adv2 {
            // Safeguard against floating-point stalemate
            if segs1[i].y1 <= segs2[j].y1 {
                i += 1;
            } else {
                j += 1;
            }
        }
        if i < segs1.len() && j < segs2.len() {
            // The quantile jumps over empty bins.
            let start = knot(segs1[i].x_at(y_cur), segs2[j].x_at(y_cur), y_cur);
            if knots.last().is_some_and(|last| start.x > last.x + 1e-15) {
                knots.push(start);
            }
        }
    }
    if let Some(last) = knots.last_mut() {
        last.y = 1.0;
    }

    // F and dF/dw at all bin edges E_0 .. E_n
    let mut cdf = vec![(0.0, 0.0)];
    cdf.extend(edges[1..n].iter().map(|&x| eval_morphed_cdf(&knots, x)));
    cdf.push((1.0, 0.0));

    let integral = (1.0 - w) * i1 + w * i2;
    let d_integral_dm = (i2 - i1) * dw_dm;
    let bins = cdf.windows(2).map(|edge| {
        let p = (edge[1].0 - edge[0].0).max(0.0);
        let dp_dw = edge[1].1 - edge[0].1;
        let deriv = d_integral_dm * p + integral * dp_dw * dw_dm;
        (integral * p, deriv)
    });
    Ok(bins.unzip())
}

/// Multi-template piecewise [`horizontal_morph_1d`] across a sorted parameter grid `grid_vals`.
///
/// Locates the bracketing templates `[grid_vals[k], grid_vals[k+1]]` containing `param_val`
/// (clamping to endpoints outside `[grid_vals[0], grid_vals[M-1]]` with zero derivative).
pub fn horizontal_morph_grid<T: AsRef<[f64]>>(
    edges: &[f64],
    templates: &[T],
    grid_vals: &[f64],
    param_val: f64,
) -> Result<(Vec<f64>, Vec<f64>), String> {
    let n = validate_edges(edges, "horizontal_morph_grid")?;
    let ctx = "horizontal_morph_grid";
    let m = templates.len();
    validate_grid(grid_vals, m, param_val, "param_val", ctx)?;
    for (idx, tpl) in templates.iter().enumerate() {
        validate_hist(tpl.as_ref(), n, &format!("templates[{idx}]"), ctx)?;
    }

    if param_val < grid_vals[0] {
        return Ok((templates[0].as_ref().to_vec(), vec![0.0; n]));
    }
    if param_val > grid_vals[m - 1] {
        return Ok((templates[m - 1].as_ref().to_vec(), vec![0.0; n]));
    }
    let seg = segment_up_to(grid_vals, param_val);
    horizontal_morph_1d(
        edges,
        templates[seg].as_ref(),
        templates[seg + 1].as_ref(),
        grid_vals[seg],
        grid_vals[seg + 1],
        param_val,
    )
}

/// The first `k` with `x <= xs[k + 1]`, for `x` within the knots `xs`.
fn segment_up_to(xs: &[f64], x: f64) -> usize {
    let above = xs[1..].iter().position(|&upper| x <= upper);
    above.unwrap_or(xs.len() - 2)
}

// ============================================================================
// Moment Morphing (RooMomentMorph — Baak et al., arXiv:1410.7388)
// ============================================================================

/// Weighting strategy for [`moment_morph_1d`] (`RooMomentMorph` modes).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MomentMorphMode {
    /// Piecewise linear interpolation between bracketing templates.
    Linear,
    /// Global polynomial (Lagrange/Vandermonde) weights across all templates.
    NonLinear,
    /// Global polynomial moment weights with non-negative renormalized template mixture fractions.
    NonLinearPosFractions,
    /// Piecewise linear template mixture fractions with global polynomial target moments.
    NonLinearLinFractions,
    /// RooFit `RooMomentMorph::Setting::SineLinear` piecewise sine weighting between bracketing
    /// templates: $s(t) = \sin(\tfrac{\pi}{2} t)$, $w_k = 1 - s(t)$, $w_{k+1} = s(t)$.
    SineLinear,
}

/// Evaluate piecewise-linear histogram CDF $F(x)$ and density $f(x) = F'(x)$ for normalized bin
/// probabilities `probs` on `edges`.
fn eval_hist_cdf_and_density(edges: &[f64], cdf: &[f64], probs: &[f64], x: f64) -> (f64, f64) {
    let n = probs.len();
    if x <= edges[0] {
        return (0.0, 0.0);
    }
    if x >= edges[n] {
        return (1.0, 0.0);
    }
    let b = find_segment(n, |i| edges[i] <= x);
    let dens = probs[b] / (edges[b + 1] - edges[b]);
    (cdf[b] + (x - edges[b]) * dens, dens)
}

/// Exact Lagrange basis weights $L_i(x)$ and derivatives $L'_i(x)$ at `x` for distinct knots `xs`.
fn lagrange_weights_and_derivs(xs: &[f64], x: f64) -> (Vec<f64>, Vec<f64>) {
    let m = xs.len();
    // Barycentric weights w_i = 1 / prod_{j != i} (x_i - x_j)
    let mut bw = vec![1.0; m];
    for i in 0..m {
        let mut prod = 1.0;
        for j in 0..m {
            if i != j {
                prod *= xs[i] - xs[j];
            }
        }
        bw[i] = 1.0 / prod;
    }

    // Check if x coincides with a knot xs[hit]
    let scale = (xs[m - 1] - xs[0]).abs().max(1.0);
    if let Some(hit) = xs.iter().position(|&xi| (x - xi).abs() <= 1e-13 * scale) {
        let mut w = vec![0.0; m];
        let mut dw = vec![0.0; m];
        w[hit] = 1.0;
        let mut sum_diag = 0.0;
        for j in 0..m {
            if j != hit {
                let dj = (bw[j] / bw[hit]) / (xs[hit] - xs[j]);
                dw[j] = dj;
                sum_diag += dj;
            }
        }
        dw[hit] = -sum_diag;
        return (w, dw);
    }

    let mut l_vals = vec![0.0; m];
    let mut dl_vals = vec![0.0; m];
    let mut denom = 0.0;
    let mut d_denom = 0.0;
    let mut q = vec![0.0; m];
    let mut dq = vec![0.0; m];
    for i in 0..m {
        let inv = 1.0 / (x - xs[i]);
        q[i] = bw[i] * inv;
        dq[i] = -q[i] * inv;
        denom += q[i];
        d_denom += dq[i];
    }
    for i in 0..m {
        l_vals[i] = q[i] / denom;
        dl_vals[i] = (dq[i] * denom - q[i] * d_denom) / (denom * denom);
    }
    (l_vals, dl_vals)
}

/// Weights of the two templates around `x`, and their derivatives; the upper one gets `blend(t)`,
/// given with `d blend / dt`, at the fraction `t` of the way between them.
fn bracketing_weights(
    xs: &[f64],
    x: f64,
    blend: impl Fn(f64) -> (f64, f64),
) -> (Vec<f64>, Vec<f64>) {
    let last = xs.len() - 1;
    let mut w = vec![0.0; xs.len()];
    let mut dw = vec![0.0; xs.len()];
    if x < xs[0] {
        w[0] = 1.0;
    } else if x > xs[last] {
        w[last] = 1.0;
    } else {
        let k = segment_up_to(xs, x);
        let h = xs[k + 1] - xs[k];
        let (upper, d_upper) = blend((x - xs[k]) / h);
        w[k] = 1.0 - upper;
        w[k + 1] = upper;
        dw[k] = -(d_upper / h);
        dw[k + 1] = d_upper / h;
    }
    (w, dw)
}

fn piecewise_linear_weights(xs: &[f64], x: f64) -> (Vec<f64>, Vec<f64>) {
    bracketing_weights(xs, x, |t| (t, 1.0))
}

/// Exact RooFit `RooMomentMorph::Setting::SineLinear` weighting (`EXT-41`): `w_hi = sin(pi/2 * t)`,
/// `w_lo = 1 - sin(pi/2 * t)`.
fn piecewise_sine_weights(xs: &[f64], x: f64) -> (Vec<f64>, Vec<f64>) {
    let (w, mut dw) = bracketing_weights(xs, x, |t| {
        let angle = FRAC_PI_2 * t;
        (angle.sin(), FRAC_PI_2 * angle.cos())
    });
    if x == xs[xs.len() - 1] {
        dw.fill(0.0); // cos(pi/2) only rounds to about zero
    }
    (w, dw)
}

/// Weights of the templates in the target moments and in the mixture, each with its derivatives.
struct MorphWeights {
    moments: (Vec<f64>, Vec<f64>),
    fractions: (Vec<f64>, Vec<f64>),
}

impl MorphWeights {
    fn new(mode: MomentMorphMode, grid_vals: &[f64], val: f64) -> Self {
        let linear = || piecewise_linear_weights(grid_vals, val);
        let moments = match mode {
            MomentMorphMode::Linear => linear(),
            MomentMorphMode::SineLinear => piecewise_sine_weights(grid_vals, val),
            MomentMorphMode::NonLinear
            | MomentMorphMode::NonLinearLinFractions
            | MomentMorphMode::NonLinearPosFractions => lagrange_weights_and_derivs(grid_vals, val),
        };
        let fractions = match mode {
            MomentMorphMode::NonLinearLinFractions => linear(),
            MomentMorphMode::NonLinearPosFractions => {
                positive_fractions(&moments).unwrap_or_else(linear)
            }
            _ => moments.clone(),
        };
        Self { moments, fractions }
    }
}

/// Positive weights, renormalized; `None` if there are none.
fn positive_fractions((w, dw): &(Vec<f64>, Vec<f64>)) -> Option<(Vec<f64>, Vec<f64>)> {
    let pos: Vec<f64> = w.iter().map(|&v| v.max(0.0)).collect();
    let dpos: Vec<f64> = w
        .iter()
        .zip(dw)
        .map(|(&v, &dv)| if v > 0.0 { dv } else { 0.0 })
        .collect();
    let s: f64 = pos.iter().sum();
    let ds: f64 = dpos.iter().sum();
    let fractions = pos.iter().zip(&dpos);
    (s > 0.0).then(|| {
        fractions
            .map(|(&p, &dp)| (p / s, (dp * s - p * ds) / (s * s)))
            .unzip()
    })
}

/// A template as a probability distribution, with its integral and moments.
struct MomentTemplate {
    integral: f64,
    probs: Vec<f64>,
    cdf: Vec<f64>,
    mean: f64,
    /// Sum over the bins of the `spread` given to [`Self::new`].
    spread: f64,
}

impl MomentTemplate {
    /// `spread(p, d, width)` is the contribution to the variance of a bin with probability `p`
    /// whose centre is `d` away from the mean.
    fn new(
        edges: &[f64],
        counts: &[f64],
        label: &str,
        ctx: &str,
        spread: impl Fn(f64, f64, f64) -> f64,
    ) -> Result<Self, String> {
        let n = edges.len() - 1;
        let integral = validate_hist(counts, n, label, ctx)?;
        if integral <= 0.0 {
            return Err(format!("{ctx}: {label} has zero integral"));
        }
        let probs: Vec<f64> = counts.iter().map(|&v| v / integral).collect();
        let mut cdf = vec![0.0; n + 1];
        for b in 0..n {
            cdf[b + 1] = cdf[b] + probs[b];
        }
        cdf[n] = 1.0;

        let bins = || probs.iter().zip(edges.windows(2));
        let mut mean = 0.0;
        for (&p, edge) in bins() {
            mean += p * (0.5 * (edge[0] + edge[1]));
        }
        let mut variance = 0.0;
        for (&p, edge) in bins() {
            let center = 0.5 * (edge[0] + edge[1]);
            variance += spread(p, center - mean, edge[1] - edge[0]);
        }
        Ok(Self {
            integral,
            probs,
            cdf,
            mean,
            spread: variance,
        })
    }
}

/// A target moment and its derivative: `sum_i w_i moment(i)`.
fn weighted_moment(
    (w, dw): &(Vec<f64>, Vec<f64>),
    templates: &[MomentTemplate],
    moment: impl Fn(&MomentTemplate) -> f64,
) -> (f64, f64) {
    let sum = |w: &[f64]| w.iter().zip(templates).map(|(w, t)| w * moment(t)).sum();
    (sum(w), sum(dw))
}

/// Mixture, on the bins `edges`, of the templates moved to the mean `mu` and scaled to the spread
/// `width` (each given with its derivative), and the derivative of that mixture; template `i`
/// counts `norm(i)` times its fraction.
fn mix_shifted_templates(
    edges: &[f64],
    templates: &[MomentTemplate],
    fractions: &(Vec<f64>, Vec<f64>),
    (mu, dmu): (f64, f64),
    (width, dwidth): (f64, f64),
    norm: impl Fn(&MomentTemplate) -> f64,
) -> (Vec<f64>, Vec<f64>) {
    let n = edges.len() - 1;
    let mut counts = vec![0.0; n];
    let mut deriv = vec![0.0; n];
    for ((template, &frac), &dfrac) in templates.iter().zip(&fractions.0).zip(&fractions.1) {
        if frac == 0.0 && dfrac == 0.0 {
            continue;
        }
        let slope = template.spread / width;
        let d_slope = -template.spread * dwidth / (width * width);
        let norm = norm(template);
        // The template's CDF at the edges mapped back onto it.
        let cdf_at = |x: f64| {
            let x_mapped = slope * (x - mu) + template.mean;
            let dx = d_slope * (x - mu) - slope * dmu;
            let (cdf, density) =
                eval_hist_cdf_and_density(edges, &template.cdf, &template.probs, x_mapped);
            (cdf, density * dx)
        };
        let mut lower = cdf_at(edges[0]);
        for b in 0..n {
            let upper = cdf_at(edges[b + 1]);
            let p = upper.0 - lower.0;
            let dp = upper.1 - lower.1;
            counts[b] += frac * norm * p;
            deriv[b] += (dfrac * p + frac * dp) * norm;
            lower = upper;
        }
    }
    (counts, deriv)
}

/// 1D Moment Morphing (`RooMomentMorph`-style mean + RMS affine shifting with exact derivative).
///
/// Given `M >= 2` binned templates on `edges` at strictly increasing `grid_vals`, computes the
/// target mean $\mu(m)$ and standard deviation $\sigma(m)$ (using true RMS $\sigma_i = \sqrt{\text{Var}_i}$,
/// fixing Combine `CMSHistFunc`'s variance-ratio bug), shifts and scales each template onto
/// target bin edges via exact piecewise-linear CDF integration, and returns
/// `(morphed_counts, d_counts_d_param)`.
pub fn moment_morph_1d<T: AsRef<[f64]>>(
    edges: &[f64],
    templates: &[T],
    grid_vals: &[f64],
    val: f64,
    mode: MomentMorphMode,
) -> Result<(Vec<f64>, Vec<f64>), String> {
    let ctx = "moment_morph_1d";
    let n = validate_edges(edges, ctx)?;
    validate_grid(grid_vals, templates.len(), val, "val", ctx)?;
    let templates = templates
        .iter()
        .enumerate()
        .map(|(i, counts)| {
            let label = format!("templates[{i}]");
            let variance = |p, d: f64, width| p * (d * d + width * width / 12.0);
            let mut template = MomentTemplate::new(edges, counts.as_ref(), &label, ctx, variance)?;
            template.spread = template.spread.sqrt();
            Ok(template)
        })
        .collect::<Result<Vec<_>, String>>()?;

    let MorphWeights { moments, fractions } = MorphWeights::new(mode, grid_vals, val);
    let mean = weighted_moment(&moments, &templates, |t| t.mean);
    let sigma = weighted_moment(&moments, &templates, |t| t.spread);
    if sigma.0 <= 0.0 {
        return Err(format!(
            "{ctx}: interpolated standard deviation is non-positive ({})",
            sigma.0
        ));
    }
    let (integral, d_integral) = weighted_moment(&fractions, &templates, |t| t.integral);
    let (raw, d_raw) = mix_shifted_templates(edges, &templates, &fractions, mean, sigma, |_| 1.0);

    // Renormalize to the exact integral (handles any shifted tail extending outside [e_0, e_n])
    let total: f64 = raw.iter().sum();
    let d_total: f64 = d_raw.iter().sum();
    if total <= 0.0 {
        return Ok((vec![0.0; n], vec![0.0; n]));
    }
    let bins = raw.iter().zip(&d_raw).map(|(&bin, &d_bin)| {
        let p = bin / total;
        let dp = (d_bin * total - bin * d_total) / (total * total);
        (integral * p, d_integral * p + integral * dp)
    });
    Ok(bins.unzip())
}

/// CMS Combine v10.3.1 `CMSHistFunc::Moment` horizontal morphing (`htype == 2`).
///
/// Reproduces `CMSHistFunc::setMeanSig` / `updateCache` exactly (to `<= 3e-14` across all five
/// `MomentSetting` modes):
/// - `mean_i = sum_b (c_{i,b} / I_i) * center_b`
/// - `sigma_i = sum_b (c_{i,b} / I_i) * (center_b - mean_i)^2` (variance without `sqrt` or `w^2/12`)
/// - clamps `val` to `[grid_vals[0], grid_vals[m - 1]]`
/// - shifts each template's unnormalized CDF without post-hoc tail renormalization.
pub(crate) fn moment_morph_1d_combine<T: AsRef<[f64]>>(
    edges: &[f64],
    templates: &[T],
    grid_vals: &[f64],
    val: f64,
    mode: MomentMorphMode,
) -> Result<(Vec<f64>, Vec<f64>), String> {
    let ctx = "moment_morph_1d_combine";
    validate_edges(edges, ctx)?;
    validate_grid(grid_vals, templates.len(), val, "val", ctx)?;
    let templates = templates
        .iter()
        .enumerate()
        .map(|(i, counts)| {
            let label = format!("templates[{i}]");
            let variance = |p, d, _width| p * d * d;
            MomentTemplate::new(edges, counts.as_ref(), &label, ctx, variance)
        })
        .collect::<Result<Vec<_>, String>>()?;

    let clamped_val = val.clamp(grid_vals[0], grid_vals[grid_vals.len() - 1]);
    let mut weights = MorphWeights::new(mode, grid_vals, clamped_val);
    if clamped_val != val {
        weights.moments.1.fill(0.0);
        weights.fractions.1.fill(0.0);
    }
    let mean = weighted_moment(&weights.moments, &templates, |t| t.mean);
    let variance = weighted_moment(&weights.moments, &templates, |t| t.spread);
    if variance.0 <= 0.0 {
        return Err(format!(
            "{ctx}: interpolated variance is non-positive ({})",
            variance.0
        ));
    }
    let fractions = &weights.fractions;
    Ok(mix_shifted_templates(
        edges,
        &templates,
        fractions,
        mean,
        variance,
        |t| t.integral,
    ))
}

// ============================================================================
// Spline1D (RooSpline1D: CubicNatural, CubicClamped, CubicNotAKnot, Akima, Pchip)
// ============================================================================

/// 1D spline interpolation algorithm.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Spline1DKind {
    /// Natural cubic spline ($S''(x_0) = S''(x_{n-1}) = 0$, $C^2$ continuous).
    CubicNatural,
    /// Clamped cubic spline with exact endpoint derivatives `(dy_left, dy_right)` ($C^2$ continuous;
    /// reproduces arbitrary cubic polynomials to machine precision).
    CubicClamped(f64, f64),
    /// Not-a-knot cubic spline ($C^2$ continuous; reproduces arbitrary cubic polynomials without
    /// requiring endpoint slopes).
    CubicNotAKnot,
    /// Akima (1970) outlier-resistant $C^1$ cubic spline (matching GSL / ROOT `"AKIMA"`).
    Akima,
    /// Fritsch–Carlson (1980) PCHIP monotone-preserving $C^1$ piecewise cubic Hermite interpolant.
    Pchip,
}

/// Out-of-range behavior when evaluating [`Spline1D`] outside `[xs[0], xs[n-1]]`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Extrapolation {
    /// $C^1$ linear tangent continuation from endpoint (default: safe, never diverges or returns NaN).
    #[default]
    Linear,
    /// Clamp to boundary value (derivative 0 outside domain).
    Clamp,
    /// Continue evaluating the boundary cubic polynomial.
    Polynomial,
}

/// 1D piecewise cubic spline (`RooSpline1D` replacement with safe out-of-range handling and exact
/// analytic derivatives).
#[derive(Debug, Clone, PartialEq)]
pub struct Spline1D {
    xs: Vec<f64>,
    /// Per-interval coefficients `[a, b, c, d]`: $S_i(t) = a + b t + c t^2 + d t^3$, $t = x - x_i$.
    coeffs: Vec<[f64; 4]>,
    extrapolation: Extrapolation,
}

/// Solve an $n \times n$ tridiagonal system with subdiagonal `lower`, diagonal `diag`,
/// superdiagonal `upper`, and RHS `rhs` via the Thomas algorithm.
fn solve_tridiagonal(
    lower: &[f64],
    diag: &[f64],
    upper: &[f64],
    rhs: &[f64],
) -> Result<Vec<f64>, String> {
    let n = diag.len();
    if n == 0 {
        return Ok(Vec::new());
    }
    let mut c_prime = vec![0.0; n];
    let mut d_prime = vec![0.0; n];
    if diag[0].abs() <= 1e-300 {
        return Err("Spline1D: singular tridiagonal pivot at row 0".into());
    }
    c_prime[0] = if n > 1 { upper[0] / diag[0] } else { 0.0 };
    d_prime[0] = rhs[0] / diag[0];
    for i in 1..n {
        let denom = diag[i] - lower[i - 1] * c_prime[i - 1];
        if denom.abs() <= 1e-300 {
            return Err(format!("Spline1D: singular tridiagonal pivot at row {i}"));
        }
        c_prime[i] = if i + 1 < n { upper[i] / denom } else { 0.0 };
        d_prime[i] = (rhs[i] - lower[i - 1] * d_prime[i - 1]) / denom;
    }
    let mut x = vec![0.0; n];
    x[n - 1] = d_prime[n - 1];
    for i in (0..(n - 1)).rev() {
        x[i] = d_prime[i] - c_prime[i] * x[i + 1];
    }
    Ok(x)
}

/// Cubic coefficients `[a, b, c, d]` of an interval of length `h` with the secant slope `delta`,
/// from the slopes at its ends.
fn hermite_coeffs(h: f64, delta: f64, y0: f64, m0: f64, m1: f64) -> [f64; 4] {
    let c = (3.0 * delta - 2.0 * m0 - m1) / h;
    let d = (m0 + m1 - 2.0 * delta) / (h * h);
    [y0, m0, c, d]
}

/// The same from the second derivatives at the ends.
fn second_deriv_coeffs(h: f64, delta: f64, y0: f64, dd0: f64, dd1: f64) -> [f64; 4] {
    let b = delta - (h / 6.0) * (2.0 * dd0 + dd1);
    [y0, b, 0.5 * dd0, (dd1 - dd0) / (6.0 * h)]
}

fn pchip_endpoint_slope(h0: f64, h1: f64, del0: f64, del1: f64) -> f64 {
    let mut d = ((2.0 * h0 + h1) * del0 - h0 * del1) / (h0 + h1);
    if d.signum() != del0.signum() || del0 == 0.0 {
        d = 0.0;
    } else if del0.signum() != del1.signum() && d.abs() > 3.0 * del0.abs() {
        d = 3.0 * del0;
    }
    d
}

impl Spline1D {
    /// Construct a 1D spline through `(xs[i], ys[i])` with strictly increasing `xs` (`len >= 2`).
    pub fn new(xs: &[f64], ys: &[f64], kind: Spline1DKind) -> Result<Self, String> {
        let n = xs.len();
        if n < 2 || ys.len() != n {
            return Err(format!(
                "Spline1D::new: need >= 2 knots with matching lengths ({n} vs {})",
                ys.len()
            ));
        }
        if xs.iter().any(|v| !v.is_finite()) || ys.iter().any(|v| !v.is_finite()) {
            return Err("Spline1D::new: xs and ys must be finite".into());
        }
        check_increasing(xs, "Spline1D::new: xs")?;

        let h: Vec<f64> = (0..(n - 1)).map(|i| xs[i + 1] - xs[i]).collect();
        let delta: Vec<f64> = (0..(n - 1)).map(|i| (ys[i + 1] - ys[i]) / h[i]).collect();

        // From the slopes, or from the second derivatives, at the knots.
        let from_slopes = |m: &[f64]| -> Vec<[f64; 4]> {
            let segment = |i| hermite_coeffs(h[i], delta[i], ys[i], m[i], m[i + 1]);
            (0..(n - 1)).map(segment).collect()
        };
        let from_second_derivs = |dd: &[f64]| -> Vec<[f64; 4]> {
            let segment = |i| second_deriv_coeffs(h[i], delta[i], ys[i], dd[i], dd[i + 1]);
            (0..(n - 1)).map(segment).collect()
        };

        let coeffs = match kind {
            // Without end slopes, a straight line.
            _ if n == 2 && !matches!(kind, Spline1DKind::CubicClamped(..)) => {
                vec![[ys[0], delta[0], 0.0, 0.0]]
            }
            Spline1DKind::CubicNatural => {
                // Unknown second derivatives at the inner knots 1..=n-2, zero at the ends.
                let inner = 1..(n - 1);
                let diag: Vec<f64> = inner.clone().map(|i| 2.0 * (h[i - 1] + h[i])).collect();
                let rhs: Vec<f64> = inner.map(|i| 6.0 * (delta[i] - delta[i - 1])).collect();
                let off_diag = &h[1..(n - 2)];
                let mut m_dd = vec![0.0; n];
                m_dd[1..(n - 1)]
                    .copy_from_slice(&solve_tridiagonal(off_diag, &diag, off_diag, &rhs)?);
                from_second_derivs(&m_dd)
            }
            Spline1DKind::CubicClamped(dy0, dyn_end) => {
                if !dy0.is_finite() || !dyn_end.is_finite() {
                    return Err("Spline1D::new: clamped slopes must be finite".into());
                }
                let mut diag = vec![0.0; n];
                let mut rhs = vec![0.0; n];
                diag[0] = 2.0 * h[0];
                rhs[0] = 6.0 * (delta[0] - dy0);
                for i in 1..(n - 1) {
                    diag[i] = 2.0 * (h[i - 1] + h[i]);
                    rhs[i] = 6.0 * (delta[i] - delta[i - 1]);
                }
                diag[n - 1] = 2.0 * h[n - 2];
                rhs[n - 1] = 6.0 * (dyn_end - delta[n - 2]);
                from_second_derivs(&solve_tridiagonal(&h, &diag, &h, &rhs)?)
            }
            Spline1DKind::CubicNotAKnot => {
                if n == 3 {
                    // Unique quadratic through 3 knots: constant second derivative M
                    let m2 = 2.0 * (delta[1] - delta[0]) / (h[0] + h[1]);
                    from_second_derivs(&[m2, m2, m2])
                } else {
                    // Dense banded solve for not-a-knot conditions at x_1 and x_{n-2}
                    let mut mat = DMatrix::zeros(n, n);
                    let mut rhs = DVector::zeros(n);
                    // Row 0: h_1 M_0 - (h_0 + h_1) M_1 + h_0 M_2 = 0
                    mat[(0, 0)] = h[1];
                    mat[(0, 1)] = -(h[0] + h[1]);
                    mat[(0, 2)] = h[0];
                    for i in 1..(n - 1) {
                        mat[(i, i - 1)] = h[i - 1];
                        mat[(i, i)] = 2.0 * (h[i - 1] + h[i]);
                        mat[(i, i + 1)] = h[i];
                        rhs[i] = 6.0 * (delta[i] - delta[i - 1]);
                    }
                    // Row n-1: h_{n-2} M_{n-3} - (h_{n-3} + h_{n-2}) M_{n-2} + h_{n-3} M_{n-1} = 0
                    mat[(n - 1, n - 3)] = h[n - 2];
                    mat[(n - 1, n - 2)] = -(h[n - 3] + h[n - 2]);
                    mat[(n - 1, n - 1)] = h[n - 3];
                    let sol = mat.lu().solve(&rhs).ok_or_else(|| {
                        "Spline1D::new: singular not-a-knot cubic system".to_string()
                    })?;
                    from_second_derivs(sol.as_slice())
                }
            }
            Spline1DKind::Akima => {
                // Padded secant array s[i + 2] = delta[i]
                let n_seg = n - 1;
                let mut s = vec![0.0; n_seg + 4];
                s[2..(n_seg + 2)].copy_from_slice(&delta);
                s[1] = 2.0 * s[2] - s[3];
                s[0] = 2.0 * s[1] - s[2];
                s[n_seg + 2] = 2.0 * s[n_seg + 1] - s[n_seg];
                s[n_seg + 3] = 2.0 * s[n_seg + 2] - s[n_seg + 1];

                let slope = |i: usize| {
                    let w1 = (s[i + 3] - s[i + 2]).abs();
                    let w2 = (s[i + 1] - s[i]).abs();
                    let denom = w1 + w2;
                    if denom > 0.0 {
                        (w1 * s[i + 1] + w2 * s[i + 2]) / denom
                    } else {
                        0.5 * (s[i + 1] + s[i + 2])
                    }
                };
                from_slopes(&(0..n).map(slope).collect::<Vec<_>>())
            }
            Spline1DKind::Pchip => {
                let mut slopes = vec![0.0; n];
                for i in 1..(n - 1) {
                    if delta[i - 1] * delta[i] > 0.0 {
                        let w1 = 2.0 * h[i] + h[i - 1];
                        let w2 = h[i] + 2.0 * h[i - 1];
                        slopes[i] = (w1 + w2) / (w1 / delta[i - 1] + w2 / delta[i]);
                    }
                }
                slopes[0] = pchip_endpoint_slope(h[0], h[1], delta[0], delta[1]);
                slopes[n - 1] =
                    pchip_endpoint_slope(h[n - 2], h[n - 3], delta[n - 2], delta[n - 3]);
                from_slopes(&slopes)
            }
        };

        Ok(Self {
            xs: xs.to_vec(),
            coeffs,
            extrapolation: Extrapolation::Linear,
        })
    }

    /// Configure out-of-range extrapolation behavior (`Linear` by default).
    pub fn with_extrapolation(mut self, extrapolation: Extrapolation) -> Self {
        self.extrapolation = extrapolation;
        self
    }

    /// Spline knot domain `(x_min, x_max)`.
    pub fn domain(&self) -> (f64, f64) {
        (self.xs[0], self.xs[self.xs.len() - 1])
    }

    /// `(S(x), S'(x), S''(x))` from the cubic of the interval of `x`, or of the closest one.
    fn eval_cubic(&self, x: f64) -> (f64, f64, f64) {
        let i = find_segment(self.coeffs.len(), |i| self.xs[i] <= x);
        let [a, b, c, d] = self.coeffs[i];
        let t = x - self.xs[i];
        let val = a + t * (b + t * (c + t * d));
        let d1 = b + t * (2.0 * c + 3.0 * t * d);
        let d2 = 2.0 * c + 6.0 * t * d;
        (val, d1, d2)
    }

    /// The end of the domain that `x` is beyond, unless the boundary cubics extend there.
    fn boundary_beyond(&self, x: f64) -> Option<f64> {
        let (x_min, x_max) = self.domain();
        if self.extrapolation == Extrapolation::Polynomial {
            None
        } else if x < x_min {
            Some(x_min)
        } else if x > x_max {
            Some(x_max)
        } else {
            None
        }
    }

    /// Evaluate the spline value $S(x)$.
    pub fn eval(&self, x: f64) -> f64 {
        self.eval_and_deriv(x).0
    }

    /// Evaluate both value and exact first derivative `(S(x), S'(x))`.
    pub fn eval_and_deriv(&self, x: f64) -> (f64, f64) {
        let Some(end) = self.boundary_beyond(x) else {
            let (val, slope, _) = self.eval_cubic(x);
            return (val, slope);
        };
        let (val, slope, _) = self.eval_cubic(end);
        if self.extrapolation == Extrapolation::Clamp {
            (val, 0.0)
        } else {
            (val + slope * (x - end), slope)
        }
    }

    /// Evaluate the exact second derivative $S''(x)$.
    pub fn eval_deriv2(&self, x: f64) -> f64 {
        if self.boundary_beyond(x).is_some() {
            return 0.0;
        }
        self.eval_cubic(x).2
    }
}

// ============================================================================
// SplineND (RooSplineND: multi-dimensional RBF + linear polynomial augmentation)
// ============================================================================

/// Radial basis function kernel for [`SplineND`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum RbfKernel {
    /// Thin-plate spline: $\phi(r) = r^2 \ln(r)$ ($\phi(0) = 0$).
    ThinPlate,
    /// Multiquadric with shape parameter $\epsilon > 0$: $\phi(r) = \sqrt{r^2 + \epsilon^2}$.
    Multiquadric(f64),
    /// Gaussian with shape parameter $\epsilon > 0$ (Combine `RooSplineND` kernel):
    /// $\phi(r) = \exp(-r^2 / \epsilon^2)$.
    Gaussian(f64),
    /// Polyharmonic cubic: $\phi(r) = r^3$.
    Cubic,
}

impl RbfKernel {
    fn validate(&self) -> Result<(), String> {
        match *self {
            RbfKernel::Multiquadric(eps) | RbfKernel::Gaussian(eps) => {
                if !(eps.is_finite() && eps > 0.0) {
                    return Err(format!(
                        "RbfKernel: epsilon must be finite and > 0, got {eps}"
                    ));
                }
                Ok(())
            }
            RbfKernel::ThinPlate | RbfKernel::Cubic => Ok(()),
        }
    }

    /// Evaluate $(\phi(r), \psi(r))$ where $\psi(r) = \frac{1}{r}\frac{d\phi}{dr}$ so that
    /// $\nabla_{\mathbf{x}} \phi(\|\tilde{\mathbf{x}} - \tilde{\mathbf{x}}_i\|) = \psi(r) \, \mathbf{s}^2 \odot (\mathbf{x} - \mathbf{x}_i)$.
    fn eval_and_psi(&self, r2: f64) -> (f64, f64) {
        match *self {
            RbfKernel::ThinPlate => {
                if r2 <= 0.0 {
                    (0.0, 0.0)
                } else {
                    let ln_r = 0.5 * r2.ln();
                    (r2 * ln_r, 2.0 * ln_r + 1.0)
                }
            }
            RbfKernel::Multiquadric(eps) => {
                let s = (r2 + eps * eps).sqrt();
                (s, 1.0 / s)
            }
            RbfKernel::Gaussian(eps) => {
                let inv_e2 = 1.0 / (eps * eps);
                let v = (-r2 * inv_e2).exp();
                (v, -2.0 * inv_e2 * v)
            }
            RbfKernel::Cubic => {
                let r = r2.sqrt();
                (r * r2, 3.0 * r)
            }
        }
    }
}

fn distance_sq(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(&a, &b)| (a - b) * (a - b)).sum()
}

fn max_abs<'a>(vals: impl IntoIterator<Item = &'a f64>) -> f64 {
    vals.into_iter().map(|v| v.abs()).fold(0.0_f64, f64::max)
}

/// Solve `system * weights = rhs` by SVD. An ill-conditioned system is an error if the solution
/// misses one of the first `n_nodes` right-hand sides by more than `1e-5 * val_scale`, unless it
/// is `regularized`.
fn solve_svd(
    system: &DMatrix<f64>,
    rhs: &DVector<f64>,
    n_nodes: usize,
    regularized: bool,
    val_scale: f64,
) -> Result<DVector<f64>, String> {
    let svd = system.clone().svd(true, true);
    let singular_values = svd.singular_values.iter().copied();
    let max_sv = singular_values.clone().fold(0.0_f64, f64::max);
    let min_sv = singular_values.fold(f64::INFINITY, f64::min);
    let tol = 1e-12 * max_sv.max(1.0);
    let sol = svd
        .solve(rhs, tol)
        .map_err(|e| format!("SplineND: SVD solve failed: {e}"))?;
    if sol.iter().any(|v| !v.is_finite()) {
        return Err("SplineND: SVD solve produced non-finite weights".into());
    }
    if !regularized && min_sv < tol {
        let resid = max_abs((system * &sol - rhs).rows(0, n_nodes).iter());
        if resid > 1e-5 * val_scale {
            return Err(format!(
                "SplineND: ill-conditioned RBF system (min/max singular value = {:.3e}, max node residual = {:.3e}); set SplineNDOptions::regularization > 0 or adjust kernel shape parameter",
                min_sv / max_sv.max(f64::MIN_POSITIVE),
                resid
            ));
        }
    }
    Ok(sol)
}

/// Configuration options for [`SplineND::with_options`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SplineNDOptions {
    /// Apply Combine `RooSplineND`'s isotropic grid coordinate rescaling
    /// $\tilde{x}_j = M^{1/N} (x_j - c_j) / \text{range}_j$ (default `true`).
    pub rescale: bool,
    /// Tikhonov ridge $\lambda \ge 0$ added to the RBF diagonal $\Phi + \lambda I$ (default `0.0`).
    pub regularization: f64,
    /// Include linear polynomial augmentation $p_0 + \sum_{j=1}^N p_j \tilde{x}_j$ (default `true`,
    /// guaranteeing exact reproduction of all linear functions and conditioning conditionally PD kernels).
    pub linear_polynomial: bool,
}

impl Default for SplineNDOptions {
    fn default() -> Self {
        Self {
            rescale: true,
            regularization: 0.0,
            linear_polynomial: true,
        }
    }
}

/// Multi-dimensional Radial Basis Function spline (`RooSplineND` replacement, fixing Combine's
/// `new float(ndim_)` heap buffer overflow and adding exact analytic gradients + polynomial
/// augmentation).
#[derive(Debug, Clone, PartialEq)]
pub struct SplineND {
    ndim: usize,
    points: Vec<Vec<f64>>,
    /// Per-axis center shift $c_j$.
    center: Vec<f64>,
    /// Per-axis scale factor $s_j$ ($\tilde{x}_j = s_j (x_j - c_j)$).
    scale: Vec<f64>,
    kernel: RbfKernel,
    weights: Vec<f64>,
    /// Optional linear polynomial coefficients `[p_0, p_1, ..., p_N]`.
    poly: Option<Vec<f64>>,
}

impl SplineND {
    /// Build a multi-dimensional RBF spline with default options (`rescale = true`,
    /// `regularization = 0.0`, `linear_polynomial = true`).
    pub fn new(points: &[Vec<f64>], values: &[f64], kernel: RbfKernel) -> Result<Self, String> {
        Self::with_options(points, values, kernel, SplineNDOptions::default())
    }

    /// Build a multi-dimensional RBF spline with custom [`SplineNDOptions`].
    ///
    /// Uses Cholesky factorization for SPD unaugmented Gaussian systems (falling back to SVD when
    /// ill-conditioned) and SVD for polynomial-augmented saddle-point and conditionally PD kernels.
    pub fn with_options(
        points: &[Vec<f64>],
        values: &[f64],
        kernel: RbfKernel,
        opts: SplineNDOptions,
    ) -> Result<Self, String> {
        kernel.validate()?;
        if !opts.regularization.is_finite() || opts.regularization < 0.0 {
            return Err(format!(
                "SplineND: regularization must be finite and >= 0, got {}",
                opts.regularization
            ));
        }
        let m = points.len();
        if m == 0 || values.len() != m {
            return Err(format!(
                "SplineND: need >= 1 point with matching values len ({m} vs {})",
                values.len()
            ));
        }
        let ndim = points[0].len();
        if ndim == 0 {
            return Err("SplineND: point dimension must be >= 1".into());
        }
        for (i, pt) in points.iter().enumerate() {
            if pt.len() != ndim {
                return Err(format!(
                    "SplineND: point[{i}] has dim {}, expected {ndim}",
                    pt.len()
                ));
            }
            if pt.iter().any(|v| !v.is_finite()) {
                return Err(format!(
                    "SplineND: point[{i}] contains non-finite coordinate"
                ));
            }
        }
        if values.iter().any(|v| !v.is_finite()) {
            return Err("SplineND: values contain non-finite entry".into());
        }

        // Coordinate rescaling: Combine RooSplineND exact M^{1/N} / range_j
        let mut center = vec![0.0; ndim];
        let mut scale = vec![1.0; ndim];
        if opts.rescale {
            let axis_pts = (m as f64).powf(1.0 / ndim as f64);
            for d in 0..ndim {
                let mut lo = f64::INFINITY;
                let mut hi = f64::NEG_INFINITY;
                for pt in points {
                    lo = lo.min(pt[d]);
                    hi = hi.max(pt[d]);
                }
                center[d] = 0.5 * (lo + hi);
                let range = hi - lo;
                scale[d] = if range > 0.0 { axis_pts / range } else { 1.0 };
            }
        }

        let scaled_pts: Vec<Vec<f64>> = points
            .iter()
            .map(|pt| (0..ndim).map(|d| scale[d] * (pt[d] - center[d])).collect())
            .collect();

        // Guard against duplicate or near-duplicate nodes when unregularized (`EXT-41`):
        // nodes closer than 1e-6 in scaled coordinates make the unregularized RBF Gram matrix
        // severely ill-conditioned (producing O(1e6) blowups on O(1) data).
        let regularized = opts.regularization != 0.0;
        if !regularized {
            const MIN_SCALED_DIST_SQ: f64 = 1e-12; // scaled distance 1e-6
            for i in 0..m {
                for j in (i + 1)..m {
                    let r2 = distance_sq(&scaled_pts[i], &scaled_pts[j]);
                    if r2 < MIN_SCALED_DIST_SQ {
                        return Err(format!(
                            "SplineND: points {i} and {j} are duplicate or nearly coincident (scaled distance {:.3e} < 1e-6); remove near-duplicate nodes or set SplineNDOptions::regularization > 0",
                            r2.sqrt()
                        ));
                    }
                }
            }
        }

        // Build M x M kernel matrix Phi + lambda I
        let mut phi = DMatrix::zeros(m, m);
        for i in 0..m {
            for j in i..m {
                let (v, _) = kernel.eval_and_psi(distance_sq(&scaled_pts[i], &scaled_pts[j]));
                phi[(i, j)] = v;
                phi[(j, i)] = v;
            }
            phi[(i, i)] += opts.regularization;
        }

        let val_scale = max_abs(values).max(1.0);

        let (weights, poly) = if opts.linear_polynomial {
            let p_dim = ndim + 1;
            let sz = m + p_dim;
            let mut a = DMatrix::zeros(sz, sz);
            for i in 0..m {
                for j in 0..m {
                    a[(i, j)] = phi[(i, j)];
                }
                a[(i, m)] = 1.0;
                a[(m, i)] = 1.0;
                for d in 0..ndim {
                    let c = scaled_pts[i][d];
                    a[(i, m + 1 + d)] = c;
                    a[(m + 1 + d, i)] = c;
                }
            }
            let mut rhs = DVector::zeros(sz);
            rhs.rows_mut(0, m).copy_from_slice(values);
            let sol = solve_svd(&a, &rhs, m, regularized, val_scale)?;
            let (weights, poly) = sol.as_slice().split_at(m);
            (weights.to_vec(), Some(poly.to_vec()))
        } else {
            let rhs = DVector::from_column_slice(values);
            // Try regularized Cholesky first for SPD Gaussian kernels; verify conditioning and
            // residual before accepting (falling back to SVD or failing loudly on blowup).
            let cholesky = matches!(kernel, RbfKernel::Gaussian(_))
                .then(|| phi.clone().cholesky())
                .flatten()
                .map(|factor| factor.solve(&rhs))
                .filter(|sol| {
                    sol.iter().all(|v| v.is_finite())
                        && max_abs((&phi * sol - &rhs).iter()) <= 1e-6 * val_scale
                        && (regularized || max_abs(sol.iter()) <= 1e9 * val_scale)
                });
            let sol = match cholesky {
                Some(sol) => sol,
                None => solve_svd(&phi, &rhs, m, regularized, val_scale)?,
            };
            (sol.as_slice().to_vec(), None)
        };

        Ok(Self {
            ndim,
            points: points.to_vec(),
            center,
            scale,
            kernel,
            weights,
            poly,
        })
    }

    /// Input dimensionality $N$.
    pub fn ndim(&self) -> usize {
        self.ndim
    }

    /// Number of interpolation sample points $M$.
    pub fn n_points(&self) -> usize {
        self.points.len()
    }

    /// Evaluate the interpolant $f(\mathbf{x})$ at `x` (length `ndim`).
    pub fn eval(&self, x: &[f64]) -> f64 {
        self.eval_and_grad(x).0
    }

    /// Evaluate both value and exact analytic gradient `(f(x), grad f(x))` at `x` (length `ndim`).
    pub fn eval_and_grad(&self, x: &[f64]) -> (f64, Vec<f64>) {
        if x.len() != self.ndim {
            return (f64::NAN, vec![f64::NAN; x.len()]);
        }
        let mut val = 0.0;
        let mut grad = vec![0.0; self.ndim];

        for (i, pt) in self.points.iter().enumerate() {
            let w = self.weights[i];
            let mut r2 = 0.0;
            for d in 0..self.ndim {
                let diff = self.scale[d] * (x[d] - pt[d]);
                r2 += diff * diff;
            }
            let (phi_v, psi_v) = self.kernel.eval_and_psi(r2);
            val += w * phi_v;
            let factor = w * psi_v;
            for d in 0..self.ndim {
                let s = self.scale[d];
                grad[d] += factor * (s * s) * (x[d] - pt[d]);
            }
        }

        if let Some(ref poly) = self.poly {
            val += poly[0];
            for d in 0..self.ndim {
                val += poly[1 + d] * self.scale[d] * (x[d] - self.center[d]);
                grad[d] += poly[1 + d] * self.scale[d];
            }
        }

        (val, grad)
    }
}
