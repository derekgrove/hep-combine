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

use nalgebra::{DMatrix, DVector};

// ============================================================================
// Validation helpers
// ============================================================================

fn validate_edges(edges: &[f64], ctx: &str) -> Result<usize, String> {
    if edges.len() < 2 {
        return Err(format!("{ctx}: edges must have at least 2 entries (1 bin)"));
    }
    if edges.iter().any(|v| !v.is_finite()) {
        return Err(format!("{ctx}: edges contain non-finite value"));
    }
    for w in edges.windows(2) {
        if w[1] <= w[0] {
            return Err(format!(
                "{ctx}: edges must be strictly increasing ({} >= {})",
                w[0], w[1]
            ));
        }
    }
    Ok(edges.len() - 1)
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
    let scale = (knots[m - 1].x - knots[0].x).abs().max(1.0);
    let tol = 1e-13 * scale;

    // Helper: density on segment [k, k+1] (0 if degenerate)
    let seg_density = |k: usize| -> f64 {
        let dx = knots[k + 1].x - knots[k].x;
        let dy = knots[k + 1].y - knots[k].y;
        if dx > 0.0 {
            dy / dx
        } else {
            0.0
        }
    };

    if x < knots[0].x - tol {
        return (0.0, 0.0);
    }
    if (x - knots[0].x).abs() <= tol {
        let rho_r = seg_density(0);
        return (knots[0].y, -0.5 * rho_r * knots[0].dx_dw);
    }
    if x > knots[m - 1].x + tol {
        return (1.0, 0.0);
    }
    if (x - knots[m - 1].x).abs() <= tol {
        let rho_l = seg_density(m - 2);
        return (knots[m - 1].y, -0.5 * rho_l * knots[m - 1].dx_dw);
    }

    // Binary search for largest index lo with knots[lo].x <= x
    let mut lo = 0usize;
    let mut hi = m - 1;
    while lo + 1 < hi {
        let mid = lo + (hi - lo) / 2;
        if knots[mid].x <= x {
            lo = mid;
        } else {
            hi = mid;
        }
    }

    // Advance past zero-width segments if any
    while lo + 1 < m && knots[lo + 1].x <= knots[lo].x {
        lo += 1;
    }
    if lo + 1 >= m {
        return (1.0, 0.0);
    }

    if (x - knots[lo].x).abs() <= tol {
        let rho_l = if lo > 0 { seg_density(lo - 1) } else { 0.0 };
        let rho_r = seg_density(lo);
        return (knots[lo].y, -0.5 * (rho_l + rho_r) * knots[lo].dx_dw);
    }
    if (x - knots[lo + 1].x).abs() <= tol {
        let rho_l = seg_density(lo);
        let rho_r = if lo + 2 < m { seg_density(lo + 1) } else { 0.0 };
        return (
            knots[lo + 1].y,
            -0.5 * (rho_l + rho_r) * knots[lo + 1].dx_dw,
        );
    }

    let dx = knots[lo + 1].x - knots[lo].x;
    let dy = knots[lo + 1].y - knots[lo].y;
    let t = (x - knots[lo].x) / dx;
    let f = knots[lo].y + t * dy;
    let rho = dy / dx;
    let x_prime = (1.0 - t) * knots[lo].dx_dw + t * knots[lo + 1].dx_dw;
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
    if i1 == 0.0 {
        let counts: Vec<f64> = h2.iter().map(|&v| w * v).collect();
        let deriv: Vec<f64> = h2.iter().map(|&v| dw_dm * v).collect();
        return Ok((counts, deriv));
    }
    if i2 == 0.0 {
        let w1 = 1.0 - w;
        let counts: Vec<f64> = h1.iter().map(|&v| w1 * v).collect();
        let deriv: Vec<f64> = h1.iter().map(|&v| -dw_dm * v).collect();
        return Ok((counts, deriv));
    }

    let segs1 = build_active_segments(edges, h1, i1);
    let segs2 = build_active_segments(edges, h2, i2);

    // Merge CDF quantile segments of h1 and h2
    let mut knots: Vec<CdfKnot> = Vec::with_capacity(segs1.len() + segs2.len() + 4);
    let x1_0 = segs1[0].x0;
    let x2_0 = segs2[0].x0;
    knots.push(CdfKnot {
        x: (1.0 - w) * x1_0 + w * x2_0,
        dx_dw: x2_0 - x1_0,
        y: 0.0,
    });

    let (mut i, mut j) = (0usize, 0usize);
    let mut y_cur = 0.0;
    while i < segs1.len() && j < segs2.len() {
        let y_next = segs1[i].y1.min(segs2[j].y1);
        if y_next > y_cur {
            let x1_e = segs1[i].x_at(y_next);
            let x2_e = segs2[j].x_at(y_next);
            knots.push(CdfKnot {
                x: (1.0 - w) * x1_e + w * x2_e,
                dx_dw: x2_e - x1_e,
                y: y_next,
            });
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
            let x1_s = segs1[i].x_at(y_cur);
            let x2_s = segs2[j].x_at(y_cur);
            let x_s = (1.0 - w) * x1_s + w * x2_s;
            let last_x = knots.last().map(|k| k.x).unwrap_or(x_s);
            if x_s > last_x + 1e-15 {
                knots.push(CdfKnot {
                    x: x_s,
                    dx_dw: x2_s - x1_s,
                    y: y_cur,
                });
            }
        }
    }
    if let Some(last) = knots.last_mut() {
        last.y = 1.0;
    }

    // Evaluate F and dF/dw at all bin edges E_0 .. E_n
    let mut cdf = vec![0.0; n + 1];
    let mut dcdf = vec![0.0; n + 1];
    cdf[0] = 0.0;
    dcdf[0] = 0.0;
    cdf[n] = 1.0;
    dcdf[n] = 0.0;
    for k in 1..n {
        let (f, df) = eval_morphed_cdf(&knots, edges[k]);
        cdf[k] = f;
        dcdf[k] = df;
    }

    let integral = (1.0 - w) * i1 + w * i2;
    let d_integral_dm = (i2 - i1) * dw_dm;
    let mut counts = vec![0.0; n];
    let mut deriv = vec![0.0; n];
    for b in 0..n {
        let p = (cdf[b + 1] - cdf[b]).max(0.0);
        let dp_dw = dcdf[b + 1] - dcdf[b];
        counts[b] = integral * p;
        deriv[b] = d_integral_dm * p + integral * dp_dw * dw_dm;
    }
    Ok((counts, deriv))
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
    let m = templates.len();
    if m < 2 || grid_vals.len() != m {
        return Err(format!(
            "horizontal_morph_grid: need >= 2 templates matching grid_vals len ({m} vs {})",
            grid_vals.len()
        ));
    }
    if !param_val.is_finite() || grid_vals.iter().any(|v| !v.is_finite()) {
        return Err("horizontal_morph_grid: grid_vals and param_val must be finite".into());
    }
    for w in grid_vals.windows(2) {
        if w[1] <= w[0] {
            return Err(format!(
                "horizontal_morph_grid: grid_vals must be strictly increasing ({} >= {})",
                w[0], w[1]
            ));
        }
    }
    for (idx, tpl) in templates.iter().enumerate() {
        validate_hist(
            tpl.as_ref(),
            n,
            &format!("templates[{idx}]"),
            "horizontal_morph_grid",
        )?;
    }

    if param_val <= grid_vals[0] {
        if param_val < grid_vals[0] {
            return Ok((templates[0].as_ref().to_vec(), vec![0.0; n]));
        }
        return horizontal_morph_1d(
            edges,
            templates[0].as_ref(),
            templates[1].as_ref(),
            grid_vals[0],
            grid_vals[1],
            param_val,
        );
    }
    if param_val >= grid_vals[m - 1] {
        if param_val > grid_vals[m - 1] {
            return Ok((templates[m - 1].as_ref().to_vec(), vec![0.0; n]));
        }
        return horizontal_morph_1d(
            edges,
            templates[m - 2].as_ref(),
            templates[m - 1].as_ref(),
            grid_vals[m - 2],
            grid_vals[m - 1],
            param_val,
        );
    }

    let mut seg = 0;
    for k in 0..(m - 1) {
        if param_val >= grid_vals[k] && param_val <= grid_vals[k + 1] {
            seg = k;
            break;
        }
    }
    horizontal_morph_1d(
        edges,
        templates[seg].as_ref(),
        templates[seg + 1].as_ref(),
        grid_vals[seg],
        grid_vals[seg + 1],
        param_val,
    )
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
    // Binary search for bin b with edges[b] <= x < edges[b+1]
    let mut lo = 0usize;
    let mut hi = n;
    while lo + 1 < hi {
        let mid = lo + (hi - lo) / 2;
        if edges[mid] <= x {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    let width = edges[lo + 1] - edges[lo];
    let dens = probs[lo] / width;
    let val = cdf[lo] + (x - edges[lo]) * dens;
    (val, dens)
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

fn piecewise_linear_weights(xs: &[f64], x: f64) -> (Vec<f64>, Vec<f64>) {
    let m = xs.len();
    let mut w = vec![0.0; m];
    let mut dw = vec![0.0; m];
    if x <= xs[0] {
        w[0] = 1.0;
        if x == xs[0] && m >= 2 {
            let d = 1.0 / (xs[1] - xs[0]);
            dw[0] = -d;
            dw[1] = d;
        }
        return (w, dw);
    }
    if x >= xs[m - 1] {
        w[m - 1] = 1.0;
        if x == xs[m - 1] && m >= 2 {
            let d = 1.0 / (xs[m - 1] - xs[m - 2]);
            dw[m - 2] = -d;
            dw[m - 1] = d;
        }
        return (w, dw);
    }
    for k in 0..(m - 1) {
        if x >= xs[k] && x <= xs[k + 1] {
            let h = xs[k + 1] - xs[k];
            let t = (x - xs[k]) / h;
            w[k] = 1.0 - t;
            w[k + 1] = t;
            dw[k] = -1.0 / h;
            dw[k + 1] = 1.0 / h;
            break;
        }
    }
    (w, dw)
}

fn piecewise_sine_weights(xs: &[f64], x: f64) -> (Vec<f64>, Vec<f64>) {
    let m = xs.len();
    let mut w = vec![0.0; m];
    let mut dw = vec![0.0; m];
    let half_pi = std::f64::consts::FRAC_PI_2;
    if x <= xs[0] {
        w[0] = 1.0;
        if x == xs[0] && m >= 2 {
            let d = half_pi / (xs[1] - xs[0]);
            dw[0] = -d;
            dw[1] = d;
        }
        return (w, dw);
    }
    if x >= xs[m - 1] {
        w[m - 1] = 1.0;
        return (w, dw);
    }
    // Exact RooFit `RooMomentMorph::Setting::SineLinear` weighting (`EXT-41`):
    // w_hi = sin(pi/2 * t), w_lo = 1 - sin(pi/2 * t), dw_hi/dx = (pi/2) * cos(pi/2 * t) / h.
    for k in 0..(m - 1) {
        if x >= xs[k] && x <= xs[k + 1] {
            let h = xs[k + 1] - xs[k];
            let t = (x - xs[k]) / h;
            let s = (half_pi * t).sin();
            let ds = half_pi * (half_pi * t).cos() / h;
            w[k] = 1.0 - s;
            w[k + 1] = s;
            dw[k] = -ds;
            dw[k + 1] = ds;
            break;
        }
    }
    (w, dw)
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
    let n = validate_edges(edges, "moment_morph_1d")?;
    let m = templates.len();
    if m < 2 || grid_vals.len() != m {
        return Err(format!(
            "moment_morph_1d: need >= 2 templates matching grid_vals len ({m} vs {})",
            grid_vals.len()
        ));
    }
    if !val.is_finite() || grid_vals.iter().any(|v| !v.is_finite()) {
        return Err("moment_morph_1d: grid_vals and val must be finite".into());
    }
    for w in grid_vals.windows(2) {
        if w[1] <= w[0] {
            return Err(format!(
                "moment_morph_1d: grid_vals must be strictly increasing ({} >= {})",
                w[0], w[1]
            ));
        }
    }

    let mut integrals = Vec::with_capacity(m);
    let mut probs_all = Vec::with_capacity(m);
    let mut cdfs_all = Vec::with_capacity(m);
    let mut means = Vec::with_capacity(m);
    let mut sigmas = Vec::with_capacity(m);

    for (idx, tpl) in templates.iter().enumerate() {
        let h = tpl.as_ref();
        let integ = validate_hist(h, n, &format!("templates[{idx}]"), "moment_morph_1d")?;
        if integ <= 0.0 {
            return Err(format!(
                "moment_morph_1d: templates[{idx}] has zero integral"
            ));
        }
        let probs: Vec<f64> = h.iter().map(|&v| v / integ).collect();
        let mut cdf = vec![0.0; n + 1];
        for b in 0..n {
            cdf[b + 1] = cdf[b] + probs[b];
        }
        cdf[n] = 1.0;

        let mut mu = 0.0;
        for b in 0..n {
            let center = 0.5 * (edges[b] + edges[b + 1]);
            mu += probs[b] * center;
        }
        let mut var = 0.0;
        for b in 0..n {
            let center = 0.5 * (edges[b] + edges[b + 1]);
            let width = edges[b + 1] - edges[b];
            var += probs[b] * ((center - mu).powi(2) + width * width / 12.0);
        }
        integrals.push(integ);
        probs_all.push(probs);
        cdfs_all.push(cdf);
        means.push(mu);
        sigmas.push(var.sqrt());
    }

    // Determine moment weights (c_mom) and template mixture weights (c_frac)
    let (c_mom, dc_mom, c_frac, dc_frac) = match mode {
        MomentMorphMode::Linear => {
            let (w, dw) = piecewise_linear_weights(grid_vals, val);
            (w.clone(), dw.clone(), w, dw)
        }
        MomentMorphMode::SineLinear => {
            let (w, dw) = piecewise_sine_weights(grid_vals, val);
            (w.clone(), dw.clone(), w, dw)
        }
        MomentMorphMode::NonLinear => {
            let (w, dw) = lagrange_weights_and_derivs(grid_vals, val);
            (w.clone(), dw.clone(), w, dw)
        }
        MomentMorphMode::NonLinearLinFractions => {
            let (wm, dwm) = lagrange_weights_and_derivs(grid_vals, val);
            let (wf, dwf) = piecewise_linear_weights(grid_vals, val);
            (wm, dwm, wf, dwf)
        }
        MomentMorphMode::NonLinearPosFractions => {
            let (wm, dwm) = lagrange_weights_and_derivs(grid_vals, val);
            let pos: Vec<f64> = wm.iter().map(|&v| v.max(0.0)).collect();
            let dpos: Vec<f64> = wm
                .iter()
                .zip(&dwm)
                .map(|(&v, &dv)| if v > 0.0 { dv } else { 0.0 })
                .collect();
            let s: f64 = pos.iter().sum();
            let ds: f64 = dpos.iter().sum();
            if s > 0.0 {
                let wf: Vec<f64> = pos.iter().map(|&p| p / s).collect();
                let dwf: Vec<f64> = pos
                    .iter()
                    .zip(&dpos)
                    .map(|(&p, &dp)| (dp * s - p * ds) / (s * s))
                    .collect();
                (wm, dwm, wf, dwf)
            } else {
                let (wf, dwf) = piecewise_linear_weights(grid_vals, val);
                (wm, dwm, wf, dwf)
            }
        }
    };

    let mu_t: f64 = c_mom.iter().zip(&means).map(|(w, u)| w * u).sum();
    let dmu_t: f64 = dc_mom.iter().zip(&means).map(|(dw, u)| dw * u).sum();
    let sig_raw: f64 = c_mom.iter().zip(&sigmas).map(|(w, s)| w * s).sum();
    let dsig_raw: f64 = dc_mom.iter().zip(&sigmas).map(|(dw, s)| dw * s).sum();
    if sig_raw <= 0.0 {
        return Err(format!(
            "moment_morph_1d: interpolated standard deviation is non-positive ({sig_raw})"
        ));
    }
    let sig_t = sig_raw;
    let dsig_t = dsig_raw;

    let target_integral: f64 = c_frac.iter().zip(&integrals).map(|(w, i)| w * i).sum();
    let d_target_integral: f64 = dc_frac.iter().zip(&integrals).map(|(dw, i)| dw * i).sum();

    // Combine shifted/scaled normalized templates over target bin edges
    let mut raw_bins = vec![0.0; n];
    let mut d_raw_bins = vec![0.0; n];

    for i in 0..m {
        if c_frac[i] == 0.0 && dc_frac[i] == 0.0 {
            continue;
        }
        let alpha = sigmas[i] / sig_t;
        let d_alpha = -sigmas[i] * dsig_t / (sig_t * sig_t);

        let mut f_edge = vec![0.0; n + 1];
        let mut df_edge = vec![0.0; n + 1];
        for k in 0..=n {
            let x_mapped = alpha * (edges[k] - mu_t) + means[i];
            let dx_dm = d_alpha * (edges[k] - mu_t) - alpha * dmu_t;
            let (cdf_v, dens_v) =
                eval_hist_cdf_and_density(edges, &cdfs_all[i], &probs_all[i], x_mapped);
            f_edge[k] = cdf_v;
            df_edge[k] = dens_v * dx_dm;
        }
        for b in 0..n {
            let pb = f_edge[b + 1] - f_edge[b];
            let dpb = df_edge[b + 1] - df_edge[b];
            raw_bins[b] += c_frac[i] * pb;
            d_raw_bins[b] += dc_frac[i] * pb + c_frac[i] * dpb;
        }
    }

    // Renormalize to exact target_integral (handles any shifted tail extending outside [e_0, e_n])
    let total: f64 = raw_bins.iter().sum();
    let d_total: f64 = d_raw_bins.iter().sum();
    if total <= 0.0 {
        return Ok((vec![0.0; n], vec![0.0; n]));
    }
    let mut counts = vec![0.0; n];
    let mut deriv = vec![0.0; n];
    for b in 0..n {
        let p = raw_bins[b] / total;
        let dp = (d_raw_bins[b] * total - raw_bins[b] * d_total) / (total * total);
        counts[b] = target_integral * p;
        deriv[b] = d_target_integral * p + target_integral * dp;
    }

    Ok((counts, deriv))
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
    let n = validate_edges(edges, "moment_morph_1d_combine")?;
    let m = templates.len();
    if m < 2 || grid_vals.len() != m {
        return Err(format!(
            "moment_morph_1d_combine: need >= 2 templates matching grid_vals len ({m} vs {})",
            grid_vals.len()
        ));
    }
    if !val.is_finite() || grid_vals.iter().any(|v| !v.is_finite()) {
        return Err("moment_morph_1d_combine: grid_vals and val must be finite".into());
    }
    for w in grid_vals.windows(2) {
        if w[1] <= w[0] {
            return Err(format!(
                "moment_morph_1d_combine: grid_vals must be strictly increasing ({} >= {})",
                w[0], w[1]
            ));
        }
    }

    let mut integrals = Vec::with_capacity(m);
    let mut probs_all = Vec::with_capacity(m);
    let mut cdfs_all = Vec::with_capacity(m);
    let mut means = Vec::with_capacity(m);
    let mut vars = Vec::with_capacity(m);

    for (idx, tpl) in templates.iter().enumerate() {
        let h = tpl.as_ref();
        let integ = validate_hist(
            h,
            n,
            &format!("templates[{idx}]"),
            "moment_morph_1d_combine",
        )?;
        if integ <= 0.0 {
            return Err(format!(
                "moment_morph_1d_combine: templates[{idx}] has zero integral"
            ));
        }
        let probs: Vec<f64> = h.iter().map(|&v| v / integ).collect();
        let mut cdf = vec![0.0; n + 1];
        for b in 0..n {
            cdf[b + 1] = cdf[b] + probs[b];
        }
        cdf[n] = 1.0;

        let mut mu = 0.0;
        for b in 0..n {
            let center = 0.5 * (edges[b] + edges[b + 1]);
            mu += probs[b] * center;
        }
        let mut var = 0.0;
        for b in 0..n {
            let center = 0.5 * (edges[b] + edges[b + 1]);
            let d = center - mu;
            var += probs[b] * d * d;
        }
        integrals.push(integ);
        probs_all.push(probs);
        cdfs_all.push(cdf);
        means.push(mu);
        vars.push(var);
    }

    let clamped = val < grid_vals[0] || val > grid_vals[m - 1];
    let v_eff = val.clamp(grid_vals[0], grid_vals[m - 1]);

    let (c_mom, mut dc_mom, c_frac, mut dc_frac) = match mode {
        MomentMorphMode::Linear => {
            let (w, dw) = piecewise_linear_weights(grid_vals, v_eff);
            (w.clone(), dw.clone(), w, dw)
        }
        MomentMorphMode::SineLinear => {
            let (w, dw) = piecewise_sine_weights(grid_vals, v_eff);
            (w.clone(), dw.clone(), w, dw)
        }
        MomentMorphMode::NonLinear => {
            let (w, dw) = lagrange_weights_and_derivs(grid_vals, v_eff);
            (w.clone(), dw.clone(), w, dw)
        }
        MomentMorphMode::NonLinearLinFractions => {
            let (wm, dwm) = lagrange_weights_and_derivs(grid_vals, v_eff);
            let (wf, dwf) = piecewise_linear_weights(grid_vals, v_eff);
            (wm, dwm, wf, dwf)
        }
        MomentMorphMode::NonLinearPosFractions => {
            let (wm, dwm) = lagrange_weights_and_derivs(grid_vals, v_eff);
            let pos: Vec<f64> = wm.iter().map(|&v| v.max(0.0)).collect();
            let dpos: Vec<f64> = wm
                .iter()
                .zip(&dwm)
                .map(|(&v, &dv)| if v > 0.0 { dv } else { 0.0 })
                .collect();
            let s: f64 = pos.iter().sum();
            let ds: f64 = dpos.iter().sum();
            if s > 0.0 {
                let wf: Vec<f64> = pos.iter().map(|&p| p / s).collect();
                let dwf: Vec<f64> = pos
                    .iter()
                    .zip(&dpos)
                    .map(|(&p, &dp)| (dp * s - p * ds) / (s * s))
                    .collect();
                (wm, dwm, wf, dwf)
            } else {
                let (wf, dwf) = piecewise_linear_weights(grid_vals, v_eff);
                (wm, dwm, wf, dwf)
            }
        }
    };
    if clamped {
        dc_mom.fill(0.0);
        dc_frac.fill(0.0);
    }

    let mu_t: f64 = c_mom.iter().zip(&means).map(|(w, u)| w * u).sum();
    let dmu_t: f64 = dc_mom.iter().zip(&means).map(|(dw, u)| dw * u).sum();
    let var_t: f64 = c_mom.iter().zip(&vars).map(|(w, s)| w * s).sum();
    let dvar_t: f64 = dc_mom.iter().zip(&vars).map(|(dw, s)| dw * s).sum();
    if var_t <= 0.0 {
        return Err(format!(
            "moment_morph_1d_combine: interpolated variance is non-positive ({var_t})"
        ));
    }

    let mut counts = vec![0.0; n];
    let mut deriv = vec![0.0; n];

    for i in 0..m {
        if c_frac[i] == 0.0 && dc_frac[i] == 0.0 {
            continue;
        }
        let slope = vars[i] / var_t;
        let d_slope = -vars[i] * dvar_t / (var_t * var_t);

        let mut f_edge = vec![0.0; n + 1];
        let mut df_edge = vec![0.0; n + 1];
        for k in 0..=n {
            let x_mapped = slope * (edges[k] - mu_t) + means[i];
            let dx_dm = d_slope * (edges[k] - mu_t) - slope * dmu_t;
            let (cdf_v, dens_v) =
                eval_hist_cdf_and_density(edges, &cdfs_all[i], &probs_all[i], x_mapped);
            f_edge[k] = cdf_v;
            df_edge[k] = dens_v * dx_dm;
        }
        let integ_i = integrals[i];
        for b in 0..n {
            let pb = f_edge[b + 1] - f_edge[b];
            let dpb = df_edge[b + 1] - df_edge[b];
            counts[b] += c_frac[i] * integ_i * pb;
            deriv[b] += (dc_frac[i] * pb + c_frac[i] * dpb) * integ_i;
        }
    }

    Ok((counts, deriv))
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
    /// Per-interval cubic coefficients: $S_i(t) = a_i + b_i t + c_i t^2 + d_i t^3$, $t = x - x_i$.
    a: Vec<f64>,
    b: Vec<f64>,
    c: Vec<f64>,
    d: Vec<f64>,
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

/// Convert knot values `ys` and knot slopes `slopes` to Hermite cubic coefficients `(a, b, c, d)`.
fn hermite_coeffs(
    xs: &[f64],
    ys: &[f64],
    slopes: &[f64],
) -> (Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>) {
    let n_seg = xs.len() - 1;
    let mut a = Vec::with_capacity(n_seg);
    let mut b = Vec::with_capacity(n_seg);
    let mut c = Vec::with_capacity(n_seg);
    let mut d = Vec::with_capacity(n_seg);
    for i in 0..n_seg {
        let h = xs[i + 1] - xs[i];
        let delta = (ys[i + 1] - ys[i]) / h;
        let m0 = slopes[i];
        let m1 = slopes[i + 1];
        a.push(ys[i]);
        b.push(m0);
        c.push((3.0 * delta - 2.0 * m0 - m1) / h);
        d.push((m0 + m1 - 2.0 * delta) / (h * h));
    }
    (a, b, c, d)
}

/// Convert second derivatives `m_dd[0..n]` to cubic spline coefficients `(a, b, c, d)`.
fn second_deriv_coeffs(
    xs: &[f64],
    ys: &[f64],
    m_dd: &[f64],
) -> (Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>) {
    let n_seg = xs.len() - 1;
    let mut a = Vec::with_capacity(n_seg);
    let mut b = Vec::with_capacity(n_seg);
    let mut c = Vec::with_capacity(n_seg);
    let mut d = Vec::with_capacity(n_seg);
    for i in 0..n_seg {
        let h = xs[i + 1] - xs[i];
        let delta = (ys[i + 1] - ys[i]) / h;
        a.push(ys[i]);
        b.push(delta - (h / 6.0) * (2.0 * m_dd[i] + m_dd[i + 1]));
        c.push(0.5 * m_dd[i]);
        d.push((m_dd[i + 1] - m_dd[i]) / (6.0 * h));
    }
    (a, b, c, d)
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
        for w in xs.windows(2) {
            if w[1] <= w[0] {
                return Err(format!(
                    "Spline1D::new: xs must be strictly increasing ({} >= {})",
                    w[0], w[1]
                ));
            }
        }

        let h: Vec<f64> = (0..(n - 1)).map(|i| xs[i + 1] - xs[i]).collect();
        let delta: Vec<f64> = (0..(n - 1)).map(|i| (ys[i + 1] - ys[i]) / h[i]).collect();

        let (a, b, c, d) = match kind {
            Spline1DKind::CubicNatural => {
                if n == 2 {
                    (vec![ys[0]], vec![delta[0]], vec![0.0], vec![0.0])
                } else {
                    let m_int = n - 2;
                    let mut lower = vec![0.0; m_int.saturating_sub(1)];
                    let mut diag = vec![0.0; m_int];
                    let mut upper = vec![0.0; m_int.saturating_sub(1)];
                    let mut rhs = vec![0.0; m_int];
                    for k in 0..m_int {
                        let i = k + 1;
                        diag[k] = 2.0 * (h[i - 1] + h[i]);
                        rhs[k] = 6.0 * (delta[i] - delta[i - 1]);
                        if k > 0 {
                            lower[k - 1] = h[i - 1];
                        }
                        if k + 1 < m_int {
                            upper[k] = h[i];
                        }
                    }
                    let sol = solve_tridiagonal(&lower, &diag, &upper, &rhs)?;
                    let mut m_dd = vec![0.0; n];
                    m_dd[1..=m_int].copy_from_slice(&sol[..m_int]);
                    second_deriv_coeffs(xs, ys, &m_dd)
                }
            }
            Spline1DKind::CubicClamped(dy0, dyn_end) => {
                if !dy0.is_finite() || !dyn_end.is_finite() {
                    return Err("Spline1D::new: clamped slopes must be finite".into());
                }
                let mut lower = vec![0.0; n - 1];
                let mut diag = vec![0.0; n];
                let mut upper = vec![0.0; n - 1];
                let mut rhs = vec![0.0; n];
                diag[0] = 2.0 * h[0];
                upper[0] = h[0];
                rhs[0] = 6.0 * (delta[0] - dy0);
                for i in 1..(n - 1) {
                    lower[i - 1] = h[i - 1];
                    diag[i] = 2.0 * (h[i - 1] + h[i]);
                    upper[i] = h[i];
                    rhs[i] = 6.0 * (delta[i] - delta[i - 1]);
                }
                lower[n - 2] = h[n - 2];
                diag[n - 1] = 2.0 * h[n - 2];
                rhs[n - 1] = 6.0 * (dyn_end - delta[n - 2]);
                let m_dd = solve_tridiagonal(&lower, &diag, &upper, &rhs)?;
                second_deriv_coeffs(xs, ys, &m_dd)
            }
            Spline1DKind::CubicNotAKnot => {
                if n == 2 {
                    (vec![ys[0]], vec![delta[0]], vec![0.0], vec![0.0])
                } else if n == 3 {
                    // Unique quadratic through 3 knots: constant second derivative M
                    let m2 = 2.0 * (delta[1] - delta[0]) / (h[0] + h[1]);
                    second_deriv_coeffs(xs, ys, &[m2, m2, m2])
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
                    let m_dd: Vec<f64> = (0..n).map(|i| sol[i]).collect();
                    second_deriv_coeffs(xs, ys, &m_dd)
                }
            }
            Spline1DKind::Akima => {
                if n == 2 {
                    (vec![ys[0]], vec![delta[0]], vec![0.0], vec![0.0])
                } else {
                    // Padded secant array s[i + 2] = delta[i]
                    let n_seg = n - 1;
                    let mut s = vec![0.0; n_seg + 4];
                    s[2..(n_seg + 2)].copy_from_slice(&delta[..n_seg]);
                    s[1] = 2.0 * s[2] - s[3];
                    s[0] = 2.0 * s[1] - s[2];
                    s[n_seg + 2] = 2.0 * s[n_seg + 1] - s[n_seg];
                    s[n_seg + 3] = 2.0 * s[n_seg + 2] - s[n_seg + 1];

                    let mut slopes = vec![0.0; n];
                    for i in 0..n {
                        let w1 = (s[i + 3] - s[i + 2]).abs();
                        let w2 = (s[i + 1] - s[i]).abs();
                        let denom = w1 + w2;
                        slopes[i] = if denom > 0.0 {
                            (w1 * s[i + 1] + w2 * s[i + 2]) / denom
                        } else {
                            0.5 * (s[i + 1] + s[i + 2])
                        };
                    }
                    hermite_coeffs(xs, ys, &slopes)
                }
            }
            Spline1DKind::Pchip => {
                if n == 2 {
                    (vec![ys[0]], vec![delta[0]], vec![0.0], vec![0.0])
                } else {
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
                    hermite_coeffs(xs, ys, &slopes)
                }
            }
        };

        Ok(Self {
            xs: xs.to_vec(),
            a,
            b,
            c,
            d,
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

    fn locate_segment(&self, x: f64) -> usize {
        let last_seg = self.a.len() - 1;
        if x <= self.xs[0] {
            return 0;
        }
        if x >= self.xs[last_seg] {
            return last_seg;
        }
        let mut lo = 0usize;
        let mut hi = self.xs.len() - 1;
        while lo + 1 < hi {
            let mid = lo + (hi - lo) / 2;
            if self.xs[mid] <= x {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        lo.min(last_seg)
    }

    fn eval_seg(&self, i: usize, t: f64) -> (f64, f64, f64) {
        let val = self.a[i] + t * (self.b[i] + t * (self.c[i] + t * self.d[i]));
        let d1 = self.b[i] + t * (2.0 * self.c[i] + 3.0 * t * self.d[i]);
        let d2 = 2.0 * self.c[i] + 6.0 * t * self.d[i];
        (val, d1, d2)
    }

    /// Evaluate the spline value $S(x)$.
    pub fn eval(&self, x: f64) -> f64 {
        self.eval_and_deriv(x).0
    }

    /// Evaluate both value and exact first derivative `(S(x), S'(x))`.
    pub fn eval_and_deriv(&self, x: f64) -> (f64, f64) {
        let x_min = self.xs[0];
        let x_max = self.xs[self.xs.len() - 1];
        if x < x_min {
            match self.extrapolation {
                Extrapolation::Clamp => return (self.a[0], 0.0),
                Extrapolation::Linear => {
                    let y0 = self.a[0];
                    let s0 = self.b[0];
                    return (y0 + s0 * (x - x_min), s0);
                }
                Extrapolation::Polynomial => {
                    let (v, d1, _) = self.eval_seg(0, x - x_min);
                    return (v, d1);
                }
            }
        }
        if x > x_max {
            let last = self.a.len() - 1;
            let h_last = x_max - self.xs[last];
            match self.extrapolation {
                Extrapolation::Clamp => {
                    let (y_end, _, _) = self.eval_seg(last, h_last);
                    return (y_end, 0.0);
                }
                Extrapolation::Linear => {
                    let (y_end, s_end, _) = self.eval_seg(last, h_last);
                    return (y_end + s_end * (x - x_max), s_end);
                }
                Extrapolation::Polynomial => {
                    let (v, d1, _) = self.eval_seg(last, x - self.xs[last]);
                    return (v, d1);
                }
            }
        }
        let i = self.locate_segment(x);
        let (v, d1, _) = self.eval_seg(i, x - self.xs[i]);
        (v, d1)
    }

    /// Evaluate the exact second derivative $S''(x)$.
    pub fn eval_deriv2(&self, x: f64) -> f64 {
        let x_min = self.xs[0];
        let x_max = self.xs[self.xs.len() - 1];
        if (x < x_min || x > x_max) && self.extrapolation != Extrapolation::Polynomial {
            return 0.0;
        }
        let i = self.locate_segment(x);
        self.eval_seg(i, x - self.xs[i]).2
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
        if opts.regularization == 0.0 {
            const MIN_SCALED_DIST_SQ: f64 = 1e-12; // scaled distance 1e-6
            for i in 0..m {
                for j in (i + 1)..m {
                    let r2: f64 = scaled_pts[i]
                        .iter()
                        .zip(&scaled_pts[j])
                        .map(|(&a, &b)| (a - b) * (a - b))
                        .sum();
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
                let r2: f64 = scaled_pts[i]
                    .iter()
                    .zip(&scaled_pts[j])
                    .map(|(&a, &b)| (a - b) * (a - b))
                    .sum();
                let (v, _) = kernel.eval_and_psi(r2);
                phi[(i, j)] = v;
                phi[(j, i)] = v;
            }
            phi[(i, i)] += opts.regularization;
        }

        let val_scale = values.iter().map(|v| v.abs()).fold(1.0_f64, f64::max);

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
            for i in 0..m {
                rhs[i] = values[i];
            }
            let svd = a.clone().svd(true, true);
            let max_sv = svd.singular_values.iter().copied().fold(0.0_f64, f64::max);
            let min_sv = svd
                .singular_values
                .iter()
                .copied()
                .fold(f64::INFINITY, f64::min);
            let tol = 1e-12 * max_sv.max(1.0);
            let sol = svd
                .solve(&rhs, tol)
                .map_err(|e| format!("SplineND: SVD solve failed: {e}"))?;
            if sol.iter().any(|v| !v.is_finite()) {
                return Err("SplineND: SVD solve produced non-finite weights".into());
            }
            if opts.regularization == 0.0 && min_sv < tol {
                let resid = (&a * &sol - &rhs)
                    .rows(0, m)
                    .iter()
                    .map(|v| v.abs())
                    .fold(0.0_f64, f64::max);
                if resid > 1e-5 * val_scale {
                    return Err(format!(
                        "SplineND: ill-conditioned RBF system (min/max singular value = {:.3e}, max node residual = {:.3e}); set SplineNDOptions::regularization > 0 or adjust kernel shape parameter",
                        min_sv / max_sv.max(f64::MIN_POSITIVE),
                        resid
                    ));
                }
            }
            let w: Vec<f64> = (0..m).map(|i| sol[i]).collect();
            let p: Vec<f64> = (0..p_dim).map(|k| sol[m + k]).collect();
            (w, Some(p))
        } else {
            let rhs = DVector::from_column_slice(values);
            // Try regularized Cholesky first for SPD Gaussian kernels; verify conditioning and
            // residual before accepting (falling back to SVD or failing loudly on blowup).
            let sol_opt = if matches!(kernel, RbfKernel::Gaussian(_)) {
                phi.clone().cholesky().and_then(|chol| {
                    let s = chol.solve(&rhs);
                    if !s.iter().all(|v| v.is_finite()) {
                        return None;
                    }
                    let resid = (&phi * &s - &rhs)
                        .iter()
                        .map(|v| v.abs())
                        .fold(0.0_f64, f64::max);
                    let max_w = s.iter().map(|v| v.abs()).fold(0.0_f64, f64::max);
                    if resid > 1e-6 * val_scale
                        || (opts.regularization == 0.0 && max_w > 1e9 * val_scale)
                    {
                        None
                    } else {
                        Some(s)
                    }
                })
            } else {
                None
            };
            let sol = match sol_opt {
                Some(s) => s,
                None => {
                    let svd = phi.clone().svd(true, true);
                    let max_sv = svd.singular_values.iter().copied().fold(0.0_f64, f64::max);
                    let min_sv = svd
                        .singular_values
                        .iter()
                        .copied()
                        .fold(f64::INFINITY, f64::min);
                    let tol = 1e-12 * max_sv.max(1.0);
                    let s = svd
                        .solve(&rhs, tol)
                        .map_err(|e| format!("SplineND: SVD solve failed: {e}"))?;
                    if s.iter().any(|v| !v.is_finite()) {
                        return Err("SplineND: SVD solve produced non-finite weights".into());
                    }
                    if opts.regularization == 0.0 && min_sv < tol {
                        let resid = (&phi * &s - &rhs)
                            .iter()
                            .map(|v| v.abs())
                            .fold(0.0_f64, f64::max);
                        if resid > 1e-5 * val_scale {
                            return Err(format!(
                                "SplineND: ill-conditioned RBF system (min/max singular value = {:.3e}, max node residual = {:.3e}); set SplineNDOptions::regularization > 0 or adjust kernel shape parameter",
                                min_sv / max_sv.max(f64::MIN_POSITIVE),
                                resid
                            ));
                        }
                    }
                    s
                }
            };
            let w: Vec<f64> = (0..m).map(|i| sol[i]).collect();
            (w, None)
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
