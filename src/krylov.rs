//! Matrix-free exact analytic Hessian-vector products (`hvp`), Jacobi-preconditioned
//! Conjugate Gradient (`hinv_solve`, `poi_covariance_matrix_free`), and Preconditioned
//! Projected Trust-Region Newton-CG (`fit_krylov`) for mega-scale HL-LHC fits (`G3.04`).
//!
//! All second derivatives are computed analytically in $O(\text{nnz})$ via forward-over-reverse
//! dual-number automatic differentiation (`Dual { v, d }`), with **zero $N\times N$ matrix
//! allocations** and **exact Implicit-Function-Theorem Schur complements** for profiled
//! Barlow–Beeston-lite (`autoMCStats`) bin parameters.

use std::f64::consts::{FRAC_2_SQRT_PI, LN_10, PI};
use std::ops::{Add, AddAssign, Div, Mul, Neg, Sub, SubAssign};
use std::time::Instant;

use nalgebra::DMatrix;
use rayon::prelude::*;

use crate::formula::{CmpOp, Expr, LogicOp};
use crate::lbfgs;
use crate::model::{
    dh, gamma_kl, h, safe_ln_ratio, McStatModel, Model, TemplateMode, YieldScale,
};
use crate::pyfmt::g;

// ============================================================================
// First-order Dual number arithmetic (a + eps * da, eps^2 = 0)
// ============================================================================

#[derive(Debug, Clone, Copy, PartialEq, Default)]
struct Dual {
    v: f64,
    d: f64,
}

impl Dual {
    const ZERO: Self = Self { v: 0.0, d: 0.0 };
    const ONE: Self = Self { v: 1.0, d: 0.0 };

    #[inline]
    fn new(v: f64, d: f64) -> Self {
        Self { v, d }
    }

    #[inline]
    fn constant(v: f64) -> Self {
        Self { v, d: 0.0 }
    }

    #[inline]
    fn exp(self) -> Self {
        let e = self.v.exp();
        Self { v: e, d: e * self.d }
    }

    #[inline]
    fn ln(self) -> Self {
        Self {
            v: self.v.ln(),
            d: if self.d == 0.0 { 0.0 } else { self.d / self.v },
        }
    }

    #[inline]
    fn sqrt(self) -> Self {
        let s = self.v.sqrt();
        Self {
            v: s,
            d: if s > 0.0 && self.d != 0.0 {
                0.5 * self.d / s
            } else {
                0.0
            },
        }
    }

    #[inline]
    fn sq(self) -> Self {
        Self {
            v: self.v * self.v,
            d: 2.0 * self.v * self.d,
        }
    }
}

/// Cancellation-free Dual version of $\beta - \beta_g - \beta_g \ln(\beta / \beta_g)$
/// for $\beta > 0$, $\beta_g > 0$, given `delta = beta - beta_g`.
#[inline]
fn gamma_kl_dual(beta: Dual, beta_g: Dual, delta: Dual) -> Dual {
    let val = gamma_kl(beta.v, beta_g.v, delta.v);
    let ln_rat = safe_ln_ratio(beta.v, beta_g.v, delta.v);
    let d = (delta.v / beta.v) * beta.d - ln_rat * beta_g.d;
    Dual::new(val, d)
}

/// Cancellation-free Dual version of $\ln(\beta / \beta_g)$ given `delta = beta - beta_g`.
#[inline]
fn safe_ln_ratio_dual(beta: Dual, beta_g: Dual, delta: Dual) -> Dual {
    let val = safe_ln_ratio(beta.v, beta_g.v, delta.v);
    let d = (beta_g.v * delta.d - delta.v * beta_g.d) / (beta.v * beta_g.v);
    Dual::new(val, d)
}

impl Add for Dual {
    type Output = Self;
    #[inline]
    fn add(self, rhs: Self) -> Self {
        Self {
            v: self.v + rhs.v,
            d: self.d + rhs.d,
        }
    }
}

impl AddAssign for Dual {
    #[inline]
    fn add_assign(&mut self, rhs: Self) {
        self.v += rhs.v;
        self.d += rhs.d;
    }
}

impl Sub for Dual {
    type Output = Self;
    #[inline]
    fn sub(self, rhs: Self) -> Self {
        Self {
            v: self.v - rhs.v,
            d: self.d - rhs.d,
        }
    }
}

impl SubAssign for Dual {
    #[inline]
    fn sub_assign(&mut self, rhs: Self) {
        self.v -= rhs.v;
        self.d -= rhs.d;
    }
}

impl Mul for Dual {
    type Output = Self;
    #[inline]
    fn mul(self, rhs: Self) -> Self {
        Self {
            v: self.v * rhs.v,
            d: self.d * rhs.v + self.v * rhs.d,
        }
    }
}

impl Div for Dual {
    type Output = Self;
    #[inline]
    fn div(self, rhs: Self) -> Self {
        let inv = 1.0 / rhs.v;
        let q = self.v * inv;
        Self {
            v: q,
            d: (self.d - q * rhs.d) * inv,
        }
    }
}

impl Neg for Dual {
    type Output = Self;
    #[inline]
    fn neg(self) -> Self {
        Self {
            v: -self.v,
            d: -self.d,
        }
    }
}

// ============================================================================
// Exact Forward-over-Reverse Dual AD for `crate::formula::Expr`
// ============================================================================

#[derive(Debug, Clone, Copy)]
enum DualTapeOp {
    Const,
    Arg(usize),
    Unary(usize, Dual),
    Binary(usize, Dual, usize, Dual),
}

#[inline]
fn eval_cmp_primal(op: CmpOp, x: f64, y: f64) -> f64 {
    let b = match op {
        CmpOp::Lt => x < y,
        CmpOp::Le => x <= y,
        CmpOp::Gt => x > y,
        CmpOp::Ge => x >= y,
        CmpOp::Eq => x == y,
        CmpOp::Ne => x != y,
    };
    if b { 1.0 } else { 0.0 }
}

/// Value, first derivative `f'(x)`, and second derivative `f''(x)` for all supported
/// 1-argument math functions in [`crate::formula::Expr`].
fn unary_math_012(name: &str, x: f64) -> Option<(f64, f64, f64)> {
    let out = match name {
        "sin" => {
            let (s, c) = x.sin_cos();
            (s, c, -s)
        }
        "cos" => {
            let (s, c) = x.sin_cos();
            (c, -s, -c)
        }
        "tan" => {
            let t = x.tan();
            let c = x.cos();
            let sec2 = 1.0 / (c * c);
            (t, sec2, 2.0 * t * sec2)
        }
        "asin" => {
            let s = (1.0 - x * x).sqrt();
            (x.asin(), 1.0 / s, x / (s * s * s))
        }
        "acos" => {
            let s = (1.0 - x * x).sqrt();
            (x.acos(), -1.0 / s, -x / (s * s * s))
        }
        "atan" => {
            let q = 1.0 + x * x;
            (x.atan(), 1.0 / q, -2.0 * x / (q * q))
        }
        "sinh" => {
            let sh = x.sinh();
            let ch = x.cosh();
            (sh, ch, sh)
        }
        "cosh" => {
            let sh = x.sinh();
            let ch = x.cosh();
            (ch, sh, ch)
        }
        "tanh" => {
            let t = x.tanh();
            let sech2 = 1.0 - t * t;
            (t, sech2, -2.0 * t * sech2)
        }
        "erf" => {
            let e = FRAC_2_SQRT_PI * (-x * x).exp();
            (statrs::function::erf::erf(x), e, -2.0 * x * e)
        }
        "erfc" => {
            let e = FRAC_2_SQRT_PI * (-x * x).exp();
            (statrs::function::erf::erfc(x), -e, 2.0 * x * e)
        }
        "exp" => {
            let e = x.exp();
            (e, e, e)
        }
        "log" | "ln" => {
            let inv = 1.0 / x;
            (x.ln(), inv, -inv * inv)
        }
        "log10" => {
            let inv = 1.0 / (x * LN_10);
            (x.log10(), inv, -inv / x)
        }
        "sqrt" => {
            let s = x.sqrt();
            (s, 0.5 / s, -0.25 / (s * x))
        }
        "abs" => {
            let d = if x > 0.0 {
                1.0
            } else if x < 0.0 {
                -1.0
            } else {
                0.0
            };
            (x.abs(), d, 0.0)
        }
        _ => return None,
    };
    Some(out)
}

/// Dual value and Dual partial derivatives `(val, d/dx, d/dy)` of `x^y`.
fn pow_partials_dual(x: Dual, y: Dual, y_is_const: bool) -> (Dual, Dual, Dual) {
    if y_is_const {
        let yc = y.v;
        if yc == 0.0 {
            return (Dual::ONE, Dual::ZERO, Dual::ZERO);
        }
        if yc == 1.0 {
            return (x, Dual::ONE, Dual::ZERO);
        }
        if yc == 2.0 {
            return (
                x.sq(),
                Dual::new(2.0 * x.v, 2.0 * x.d),
                Dual::ZERO,
            );
        }
        let val_v = x.v.powf(yc);
        let dx_v = yc * x.v.powf(yc - 1.0);
        let val_d = if x.d == 0.0 { 0.0 } else { dx_v * x.d };
        let dx_d = if x.d == 0.0 {
            0.0
        } else {
            yc * (yc - 1.0) * x.v.powf(yc - 2.0) * x.d
        };
        return (Dual::new(val_v, val_d), Dual::new(dx_v, dx_d), Dual::ZERO);
    }

    let val_v = x.v.powf(y.v);
    let dx_v = if y.v == 0.0 {
        0.0
    } else if y.v == 1.0 {
        1.0
    } else {
        y.v * x.v.powf(y.v - 1.0)
    };
    let dy_v = if x.v == 0.0 && y.v > 0.0 {
        0.0
    } else {
        val_v * x.v.ln()
    };
    let val_d = (if x.d == 0.0 { 0.0 } else { dx_v * x.d })
        + (if y.d == 0.0 { 0.0 } else { dy_v * y.d });
    let val = Dual::new(val_v, val_d);

    let d2x = if x.d == 0.0 || y.v == 0.0 || y.v == 1.0 {
        0.0
    } else {
        y.v * (y.v - 1.0) * x.v.powf(y.v - 2.0) * x.d
    };
    let dxy = if y.d == 0.0 {
        0.0
    } else if y.v == 0.0 {
        if x.v == 0.0 { 0.0 } else { y.d / x.v }
    } else {
        x.v.powf(y.v - 1.0) * (1.0 + y.v * x.v.ln()) * y.d
    };
    let dx = Dual::new(dx_v, d2x + dxy);

    let dy = if x.v == 0.0 && y.v > 0.0 {
        Dual::ZERO
    } else {
        val * x.ln()
    };
    (val, dx, dy)
}

fn expr_forward_dual(
    expr: &Expr,
    args: &[Dual],
    primal_args: &[f64],
    tape: &mut Vec<DualTapeOp>,
) -> (usize, Dual) {
    match expr {
        Expr::Number(v) => {
            let idx = tape.len();
            tape.push(DualTapeOp::Const);
            (idx, Dual::constant(*v))
        }
        Expr::Arg(i) => {
            let idx = tape.len();
            tape.push(DualTapeOp::Arg(*i));
            (idx, args.get(*i).copied().unwrap_or(Dual::ZERO))
        }
        Expr::Neg(e) => {
            let (ia, a) = expr_forward_dual(e, args, primal_args, tape);
            let idx = tape.len();
            tape.push(DualTapeOp::Unary(ia, Dual::constant(-1.0)));
            (idx, -a)
        }
        Expr::Not(e) => {
            let v = if e.eval_value(primal_args) == 0.0 {
                1.0
            } else {
                0.0
            };
            let idx = tape.len();
            tape.push(DualTapeOp::Const);
            (idx, Dual::constant(v))
        }
        Expr::Compare(op, a, b) => {
            let v = eval_cmp_primal(*op, a.eval_value(primal_args), b.eval_value(primal_args));
            let idx = tape.len();
            tape.push(DualTapeOp::Const);
            (idx, Dual::constant(v))
        }
        Expr::Logic(LogicOp::And, a, b) => {
            let v = if a.eval_value(primal_args) != 0.0 && b.eval_value(primal_args) != 0.0 {
                1.0
            } else {
                0.0
            };
            let idx = tape.len();
            tape.push(DualTapeOp::Const);
            (idx, Dual::constant(v))
        }
        Expr::Logic(LogicOp::Or, a, b) => {
            let v = if a.eval_value(primal_args) != 0.0 || b.eval_value(primal_args) != 0.0 {
                1.0
            } else {
                0.0
            };
            let idx = tape.len();
            tape.push(DualTapeOp::Const);
            (idx, Dual::constant(v))
        }
        Expr::Ternary(cond, then_e, else_e) => {
            if cond.eval_value(primal_args) != 0.0 {
                expr_forward_dual(then_e, args, primal_args, tape)
            } else {
                expr_forward_dual(else_e, args, primal_args, tape)
            }
        }
        Expr::Binary(op, a, b) => {
            let (ia, x) = expr_forward_dual(a, args, primal_args, tape);
            let (ib, y) = expr_forward_dual(b, args, primal_args, tape);
            let (val, dx, dy) = match op {
                '+' => (x + y, Dual::ONE, Dual::ONE),
                '-' => (x - y, Dual::ONE, Dual::constant(-1.0)),
                '*' => (x * y, y, x),
                '/' => {
                    let inv_y = Dual::ONE / y;
                    let dy = -(x * inv_y) * inv_y;
                    (x * inv_y, inv_y, dy)
                }
                _ => pow_partials_dual(x, y, matches!(b.as_ref(), Expr::Number(_))),
            };
            let idx = tape.len();
            tape.push(DualTapeOp::Binary(ia, dx, ib, dy));
            (idx, val)
        }
        Expr::Call(name, list) => match (name.as_str(), list.len()) {
            ("pi", 0) => {
                let idx = tape.len();
                tape.push(DualTapeOp::Const);
                (idx, Dual::constant(PI))
            }
            (f, 1) => {
                let (ix, x) = expr_forward_dual(&list[0], args, primal_args, tape);
                let (val, dv) = match unary_math_012(f, x.v) {
                    Some((v, d1, d2)) => (
                        Dual::new(v, if x.d == 0.0 { 0.0 } else { d1 * x.d }),
                        Dual::new(d1, if x.d == 0.0 { 0.0 } else { d2 * x.d }),
                    ),
                    None => (Dual::new(f64::NAN, f64::NAN), Dual::new(f64::NAN, f64::NAN)),
                };
                let idx = tape.len();
                tape.push(DualTapeOp::Unary(ix, dv));
                (idx, val)
            }
            ("pow" | "power", 2) => {
                let (ix, x) = expr_forward_dual(&list[0], args, primal_args, tape);
                let (iy, y) = expr_forward_dual(&list[1], args, primal_args, tape);
                let (val, dx, dy) = pow_partials_dual(x, y, matches!(&list[1], Expr::Number(_)));
                let idx = tape.len();
                tape.push(DualTapeOp::Binary(ix, dx, iy, dy));
                (idx, val)
            }
            ("atan2", 2) => {
                let (iy, y) = expr_forward_dual(&list[0], args, primal_args, tape);
                let (ix, x) = expr_forward_dual(&list[1], args, primal_args, tape);
                let r2 = x.sq() + y.sq();
                let dy = x / r2;
                let dx = -y / r2;
                let val = Dual::new(y.v.atan2(x.v), (x.v * y.d - y.v * x.d) / r2.v);
                let idx = tape.len();
                tape.push(DualTapeOp::Binary(iy, dy, ix, dx));
                (idx, val)
            }
            ("min", 2) => {
                let (ia, x) = expr_forward_dual(&list[0], args, primal_args, tape);
                let (ib, y) = expr_forward_dual(&list[1], args, primal_args, tape);
                if x.v < y.v { (ia, x) } else { (ib, y) }
            }
            ("max", 2) => {
                let (ia, x) = expr_forward_dual(&list[0], args, primal_args, tape);
                let (ib, y) = expr_forward_dual(&list[1], args, primal_args, tape);
                if x.v > y.v { (ia, x) } else { (ib, y) }
            }
            _ => {
                let idx = tape.len();
                tape.push(DualTapeOp::Const);
                (idx, Dual::new(f64::NAN, f64::NAN))
            }
        },
    }
}

/// Evaluate `expr` in forward-over-reverse Dual arithmetic: returns `(Dual(f, df.v), Vec<Dual(grad_k, (H_f v)_k)>)`.
fn eval_expr_grad_dual(expr: &Expr, args: &[Dual]) -> (Dual, Vec<Dual>) {
    let primal_args: Vec<f64> = args.iter().map(|a| a.v).collect();
    let mut tape = Vec::new();
    let (root, val) = expr_forward_dual(expr, args, &primal_args, &mut tape);
    let mut adj = vec![Dual::ZERO; tape.len()];
    if root < adj.len() {
        adj[root] = Dual::ONE;
    }
    let mut grad = vec![Dual::ZERO; args.len()];
    for i in (0..tape.len()).rev() {
        let a = adj[i];
        if a.v == 0.0 && a.d == 0.0 {
            continue;
        }
        match tape[i] {
            DualTapeOp::Const => {}
            DualTapeOp::Arg(k) => {
                if k < grad.len() {
                    grad[k] += a;
                }
            }
            DualTapeOp::Unary(c, dc) => {
                if dc.v != 0.0 || dc.d != 0.0 {
                    adj[c] += a * dc;
                }
            }
            DualTapeOp::Binary(c1, dc1, c2, dc2) => {
                if dc1.v != 0.0 || dc1.d != 0.0 {
                    adj[c1] += a * dc1;
                }
                if dc2.v != 0.0 || dc2.d != 0.0 {
                    adj[c2] += a * dc2;
                }
            }
        }
    }
    (val, grad)
}

// ============================================================================
// Exact Analytic lnN & Template 2nd-Derivative Helpers
// ============================================================================

/// Second derivative of Combine's quintic smoothstep `h(x) = (3x^5 - 10x^3 + 15x) / 8`.
#[inline]
fn d2h(x: f64) -> f64 {
    7.5 * x * (x * x - 1.0)
}

/// Combine's template smoothstep `S(x; R)` together with `S'(x; R)` and `S''(x; R)`.
#[inline]
fn smooth_012(x: f64, r: f64) -> (f64, f64, f64) {
    if r <= 0.0 || x.abs() >= r {
        (x.signum(), 0.0, 0.0)
    } else {
        let u = x / r;
        let u2 = u * u;
        let s = 0.125 * u * (u2 * (3.0 * u2 - 10.0) + 15.0);
        let ds = 1.875 * (1.0 - u2).powi(2) / r;
        let d2s = 7.5 * u * (u2 - 1.0) / (r * r);
        (s, ds, d2s)
    }
}

/// Dual-valued Combine asymmetric log-normal interpolation coefficients at `theta + eps * v`.
#[derive(Debug, Clone, Copy)]
struct DualCoefficients {
    interior: bool,
    upper: bool,
    a: Dual,
    b: Dual,
    c: Dual,
    d: Dual,
    da: Dual,
    db: Dual,
    dc: Dual,
    dd: Dual,
}

impl DualCoefficients {
    #[inline]
    fn at(theta: f64, vt: f64) -> Self {
        let zero = Dual::ZERO;
        if theta.abs() < 0.5 {
            let x = 2.0 * theta;
            let hx = h(x);
            let dhx = dh(x);
            let d2hx = d2h(x);
            let db_val = hx + x * dhx;
            let d2b_val = 4.0 * dhx + 2.0 * x * d2hx;
            Self {
                interior: true,
                upper: false,
                a: Dual::new(theta, vt),
                b: Dual::new(theta * hx, db_val * vt),
                c: zero,
                d: zero,
                da: Dual::ONE,
                db: Dual::new(db_val, d2b_val * vt),
                dc: zero,
                dd: zero,
            }
        } else if theta >= 0.0 {
            Self {
                interior: false,
                upper: true,
                a: zero,
                b: zero,
                c: Dual::new(theta, vt),
                d: zero,
                da: zero,
                db: zero,
                dc: Dual::ONE,
                dd: zero,
            }
        } else {
            Self {
                interior: false,
                upper: false,
                a: zero,
                b: zero,
                c: zero,
                d: Dual::new(theta, vt),
                da: zero,
                db: zero,
                dc: zero,
                dd: Dual::ONE,
            }
        }
    }
}

/// Cached per-template dual forward state so reverse propagation runs in one $O(M_t B_t)$ pass.
struct TemplateDualState {
    morph_dc_diff: Vec<Dual>,
    morph_dc_sum: Vec<Dual>,
    dh_dhraw: Vec<Dual>,
    f: Vec<Dual>,
    total: Dual,
    renormalise: bool,
}

// ============================================================================
// Core Forward-over-Reverse HVP & Directional Decomposition
// ============================================================================

/// Result of a single matrix-free directional evaluation at `params` along `v`,
/// exposing the exact profiled HVP alongside data-Hessian, expected-Fisher, BB-lite
/// Schur shift, and formula-constraint directional pieces for [`crate::global_impacts`].
#[derive(Debug, Clone)]
pub struct DirectionalDecomposition {
    /// NLL at `params`.
    pub nll: f64,
    /// Analytic gradient at `params`.
    pub grad: Vec<f64>,
    /// Exact matrix-free Hessian-vector product `H(params) * v`.
    pub hvp: Vec<f64>,
    /// Exact data-only Hessian quadratic form `v_full^T H_data v_full` (unmasked bins).
    pub data_hessian_quad: f64,
    /// Expected-Fisher data variance `sum_{b unmasked} (1 / mu_b) * dmu_b(v)^2`.
    pub data_fisher_var: f64,
    /// Per-bin BB-lite directional shift `dx_b = (d x_hat_b / d theta) . v`.
    pub bb_dx: Vec<f64>,
    /// Profiled BB-lite parameter values `x_b` at `params`.
    pub bb_x: Vec<f64>,
    /// Whether bin `b` has an active unfrozen interior BB-lite parameter contributing to the Schur complement.
    pub bb_active: Vec<bool>,
    /// Whether bin `b` is an unfrozen unmasked zero-count Gaussian BB-lite bin pinned at $\mu_b = 0$
    /// ($x_{\text{pin},b} = -V_b / T_b > g_b - T_b$ within bounds), whose global observable $g_b$
    /// carries exact tangent sensitivity `bb_dx[b]`.
    pub bb_pinned_zero: Vec<bool>,
    /// Exact signed second-order curvature remainder $\sum_{b \in \text{pinned}} (x_{\text{pin},b} - g_b)(v^\top \nabla^2 x_{\text{pin},b} v)$
    /// of pinned zero-count BB-lite bins (`0.0` when no bins are pinned).
    pub bb_pinned_curvature_remainder: f64,
    /// Primal formula-constraint values `f_c(params)`.
    pub fc_values: Vec<f64>,
    /// Directional derivatives `(grad f_c) . v`.
    pub fc_directional_derivs: Vec<f64>,
    /// Exact Hessian quadratic form `(v^T H_{fc,c} v)` for each formula constraint `c`.
    pub fc_hessian_quads: Vec<f64>,
}

/// Single-pass exact forward-over-reverse dual evaluation returning NLL, analytic gradient,
/// exact HVP `H(params) * v`, and directional decomposition pieces in $O(\text{nnz})$ time
/// with zero $N\times N$ allocation.
pub fn directional_decomposition(
    model: &Model,
    params: &[f64],
    v: &[f64],
) -> DirectionalDecomposition {
    let n_params = model.names.len();
    let n_cells = model.cells.len();
    let n_bins = model.bins.len();
    let zero_decomp = |nll: f64| DirectionalDecomposition {
        nll,
        grad: vec![0.0; n_params],
        hvp: vec![0.0; n_params],
        data_hessian_quad: 0.0,
        data_fisher_var: 0.0,
        bb_dx: vec![0.0; n_bins],
        bb_x: vec![0.0; n_bins],
        bb_active: vec![false; n_bins],
        bb_pinned_zero: vec![false; n_bins],
        bb_pinned_curvature_remainder: 0.0,
        fc_values: vec![0.0; model.formula_constraints.len()],
        fc_directional_derivs: vec![0.0; model.formula_constraints.len()],
        fc_hessian_quads: vec![0.0; model.formula_constraints.len()],
    };
    if params.len() != n_params || v.len() != n_params {
        return zero_decomp(f64::NAN);
    }

    let p_dual: Vec<Dual> = (0..n_params).map(|k| Dual::new(params[k], v[k])).collect();

    // 1. Asymmetric lnN log-factors
    let mut f_log = vec![Dual::ZERO; n_cells];
    let coeffs: Vec<DualCoefficients> = (0..model.n_lnn)
        .map(|k| DualCoefficients::at(params[k], v[k]))
        .collect();
    for (col, c) in model.lnn.iter().zip(&coeffs) {
        if c.interior {
            for ((&cell, &avg), &hd) in col.cells.iter().zip(&col.avg).zip(&col.halfdiff) {
                let ci = cell as usize;
                f_log[ci] += Dual::new(avg * c.a.v + hd * c.b.v, avg * c.a.d + hd * c.b.d);
            }
        } else if c.upper {
            for (&cell, &lk) in col.cells.iter().zip(&col.log_hi) {
                let ci = cell as usize;
                f_log[ci] += Dual::new(lk * c.c.v, lk * c.c.d);
            }
        } else {
            for (&cell, &lk) in col.cells.iter().zip(&col.log_lo) {
                let ci = cell as usize;
                f_log[ci] += Dual::new(lk * c.d.v, lk * c.d.d);
            }
        }
    }

    let base: Vec<Dual> = (0..n_cells)
        .map(|i| {
            if model.rate[i] == 0.0 {
                Dual::ZERO
            } else {
                Dual::constant(model.rate[i]) * f_log[i].exp()
            }
        })
        .collect();

    // 2. Formula rateParams (exact Dual forward-over-reverse)
    let formula_evals: Vec<(Dual, Vec<Dual>)> = model
        .formulas
        .iter()
        .map(|fm| {
            let args: Vec<Dual> = fm.args.iter().map(|&k| p_dual[k]).collect();
            eval_expr_grad_dual(&fm.expr, &args)
        })
        .collect();

    let cell_formulas: Vec<Vec<usize>> = if model.formulas.is_empty() {
        Vec::new()
    } else {
        let mut cf = vec![Vec::new(); n_cells];
        for (fi, fm) in model.formulas.iter().enumerate() {
            for &cell in &fm.cells {
                cf[cell].push(fi);
            }
        }
        cf
    };

    let rp_dual = &p_dual[model.n_lnn..model.n_lnn + model.n_rp];
    let mut rp_factor: Vec<Dual> = model
        .cell_rate_params
        .iter()
        .map(|js| js.iter().fold(Dual::ONE, |acc, &j| acc * rp_dual[j]))
        .collect();
    for (fi, fm) in model.formulas.iter().enumerate() {
        let fv = formula_evals[fi].0;
        for &i in &fm.cells {
            rp_factor[i] = rp_factor[i] * fv;
        }
    }

    // 3. Yield expressions & physics-model yield scales
    let ye_evals: Vec<(Dual, Vec<Dual>)> = model
        .yield_exprs
        .iter()
        .map(|ye| {
            let args: Vec<Dual> = ye.args.iter().map(|&k| p_dual[k]).collect();
            eval_expr_grad_dual(&ye.expr, &args)
        })
        .collect();
    let scale_vec: Vec<Dual> = (0..n_cells)
        .map(|i| match model.cell_yield_scale[i] {
            YieldScale::One => Dual::ONE,
            YieldScale::Param(k) => p_dual[k],
            YieldScale::Expr(e) => ye_evals[e].0,
        })
        .collect();

    let nu_c: Vec<Dual> = (0..n_cells)
        .map(|i| base[i] * rp_factor[i] * scale_vec[i])
        .collect();

    // 4. Templates (exact Dual vertical morphing) & per-process cell_stats
    let mut shape_tmpl = vec![Dual::ONE; n_cells];
    let mut tmpl_states: Vec<TemplateDualState> = Vec::with_capacity(model.templates.len());
    for t in &model.templates {
        let nb_t = t.h0.len();
        let mut h_raw = vec![Dual::ZERO; nb_t];
        let mut morph_dc_diff = Vec::with_capacity(t.morphs.len());
        let mut morph_dc_sum = Vec::with_capacity(t.morphs.len());
        for m in &t.morphs {
            let x = m.scale * params[m.param];
            let xd = m.scale * v[m.param];
            let (s, ds, d2s) = smooth_012(x, m.region);
            let c_diff = Dual::new(0.5 * x, 0.5 * xd);
            let c_sum = Dual::new(0.5 * x * s, 0.5 * (s + x * ds) * xd);
            morph_dc_diff.push(Dual::constant(0.5 * m.scale));
            morph_dc_sum.push(Dual::new(
                0.5 * m.scale * (s + x * ds),
                0.5 * m.scale * (2.0 * ds + x * d2s) * xd,
            ));
            for ((hr, &d_b), &s_b) in h_raw.iter_mut().zip(&m.diff).zip(&m.sum) {
                *hr += Dual::new(
                    c_diff.v * d_b + c_sum.v * s_b,
                    c_diff.d * d_b + c_sum.d * s_b,
                );
            }
        }
        let mut h_val = vec![Dual::ZERO; nb_t];
        let mut dh_dhraw = vec![Dual::ZERO; nb_t];
        for b in 0..nb_t {
            if t.log {
                if t.h0[b] > 0.0 {
                    let hv = Dual::constant(t.h0[b]) * h_raw[b].exp();
                    h_val[b] = hv;
                    dh_dhraw[b] = hv;
                }
            } else {
                let hb = h_raw[b] + Dual::constant(t.h0[b]);
                if hb.v < 1e-9 {
                    h_val[b] = Dual::constant(1e-9);
                    dh_dhraw[b] = Dual::ZERO;
                } else {
                    h_val[b] = hb;
                    dh_dhraw[b] = Dual::ONE;
                }
            }
        }
        let renormalise = t.mode == TemplateMode::Density
            || (t.log && t.mode != TemplateMode::Unnormalized);
        let (f_t, total) = if renormalise {
            let tot = h_val.iter().copied().fold(Dual::ZERO, |a, b| a + b);
            let f_vec: Vec<Dual> = h_val.iter().map(|&hv| hv / tot).collect();
            (f_vec, tot)
        } else {
            let inv_i = Dual::constant(1.0 / t.integral);
            let f_vec: Vec<Dual> = h_val.iter().map(|&hv| hv * inv_i).collect();
            (f_vec, Dual::constant(t.integral))
        };
        for (b, &c) in t.cells.iter().enumerate() {
            shape_tmpl[c] = f_t[b];
        }
        tmpl_states.push(TemplateDualState {
            morph_dc_diff,
            morph_dc_sum,
            dh_dhraw,
            f: f_t,
            total,
            renormalise,
        });
    }

    let mut shape = shape_tmpl.clone();
    let mut stat_factor = vec![Dual::ONE; n_cells];
    for s in &model.cell_stats {
        match s.poisson {
            Some(n) => {
                if n > 0.0 {
                    let fac = p_dual[s.param] / Dual::constant(n);
                    shape[s.cell] = shape[s.cell] * fac;
                    stat_factor[s.cell] = stat_factor[s.cell] * fac;
                } else {
                    shape[s.cell] = Dual::ZERO;
                    stat_factor[s.cell] = Dual::ZERO;
                }
            }
            None => {
                shape[s.cell] += p_dual[s.param] * Dual::constant(model.rel_err[s.cell]);
            }
        }
    }

    // 5. Bin raw yields V_b and MC errors T_b in Dual
    let mut nu_b = vec![Dual::ZERO; n_bins];
    let mut t2_b = vec![Dual::ZERO; n_bins];
    for i in 0..n_cells {
        let b = model.cell_bin[i];
        nu_b[b] += nu_c[i] * shape[i];
        if model.bb[b] && model.rel_err[i] != 0.0 {
            let scaled = Dual::constant(model.rel_err[i]) * nu_c[i];
            t2_b[b] += scaled.sq();
        }
    }

    // 6 & 7. Barlow-Beeston-lite (Gaussian or Gamma) profiling, data NLL, and per-bin Dual adjoints
    let mut t_b = vec![Dual::ZERO; n_bins];
    for j in 0..n_bins {
        if model.bb[j] && t2_b[j].v > 0.0 {
            t_b[j] = t2_b[j].sqrt();
        }
    }
    let mut x_b = vec![Dual::ZERO; n_bins];
    let mut bb_active = vec![false; n_bins];
    let mut bb_pinned_zero = vec![false; n_bins];
    let mut nll = 0.0;
    let mut data_fisher_var = 0.0;
    let mut gamma_mc_quad = 0.0;
    let mut d_nll_dv = vec![Dual::ZERO; n_bins];
    let mut d_nll_dt = vec![Dual::ZERO; n_bins];

    match model.mc_stat_model {
        McStatModel::GaussianBbLite => {
            for j in 0..n_bins {
                if !model.bb[j] {
                    continue;
                }
                if let Some(val) = model.bb_frozen[j] {
                    x_b[j] = Dual::constant(val);
                    continue;
                }
                if model.channel_mask[j] {
                    let (lo, hi) = model.bb_effective_bounds(j);
                    x_b[j] = Dual::constant(model.bb_gobs[j].clamp(lo, hi));
                    continue;
                }
                let tj = t_b[j].v;
                if tj > 0.0 {
                    let (vv, n, g_obs) = (nu_b[j].v, model.n_obs[j], model.bb_gobs[j]);
                    let bq = tj + vv / tj - g_obs;
                    let cq = vv - n - (vv / tj) * g_obs;
                    let disc = (bq * bq - 4.0 * cq).max(0.0);
                    let tmp = -0.5 * (bq + 1.0_f64.copysign(bq) * disc.sqrt());
                    let x_free = if tmp == 0.0 {
                        0.0
                    } else {
                        let r2 = cq / tmp;
                        if tmp.is_nan() || r2.is_nan() {
                            f64::NAN
                        } else {
                            tmp.max(r2)
                        }
                    };
                    let (lo, hi) = model.bb_effective_bounds(j);
                    let clamped = (lo.is_finite() && x_free < lo) || (hi.is_finite() && x_free > hi);
                    let xv = if lo.is_finite() || hi.is_finite() {
                        x_free.clamp(lo, hi)
                    } else {
                        x_free
                    };
                    let xd = if clamped || !xv.is_finite() {
                        0.0
                    } else if n == 0.0 {
                        let x_pin = -vv / tj;
                        let x_int = g_obs - tj;
                        if x_pin > x_int {
                            // Pinned at mu = 0: V + T x = 0 => dx = -(dV + x dT) / T
                            bb_pinned_zero[j] = true;
                            -(nu_b[j].d + xv * t_b[j].d) / tj
                        } else {
                            // Interior zero-count optimum: x = g - T => dx = -dT
                            bb_active[j] = true;
                            -t_b[j].d
                        }
                    } else {
                        let mu_v = vv + tj * xv;
                        if mu_v > 0.0 {
                            bb_active[j] = true;
                            let w = n / (mu_v * mu_v);
                            let denom = 1.0 + w * tj * tj;
                            let num = (w * tj) * nu_b[j].d
                                + (1.0 - n / mu_v + w * tj * xv) * t_b[j].d;
                            -num / denom
                        } else {
                            0.0
                        }
                    };
                    x_b[j] = Dual::new(xv, xd);
                }
            }

            let mut mu_b: Vec<Dual> = (0..n_bins).map(|j| nu_b[j] + t_b[j] * x_b[j]).collect();
            let empty: Vec<bool> = model.n_obs.iter().map(|&n| n == 0.0).collect();
            let mut clamped_zero = vec![false; n_bins];
            for j in 0..n_bins {
                if model.channel_mask[j] {
                    continue;
                }
                if !mu_b[j].v.is_finite() {
                    return zero_decomp(f64::INFINITY);
                }
                if empty[j] {
                    if bb_pinned_zero[j] {
                        mu_b[j] = Dual::ZERO;
                        continue;
                    }
                    let bb_unfrozen_roundoff = model.bb[j]
                        && model.bb_frozen[j].is_none()
                        && nu_b[j].v >= 0.0
                        && mu_b[j].v
                            >= -1e-12 * (nu_b[j].v.abs() + t_b[j].v * x_b[j].v.abs()).max(1.0);
                    if mu_b[j].v < 0.0 && !bb_unfrozen_roundoff {
                        clamped_zero[j] = true;
                    }
                    if mu_b[j].v < 0.0 {
                        mu_b[j] = Dual::ZERO;
                    }
                } else if mu_b[j].v <= 0.0 {
                    return zero_decomp(f64::INFINITY);
                }
            }

            for j in 0..n_bins {
                if model.channel_mask[j] {
                    continue;
                }
                let log_term = if empty[j] {
                    0.0
                } else {
                    model.n_obs[j] * mu_b[j].v.ln()
                };
                nll += mu_b[j].v - log_term;
                if !clamped_zero[j] && !bb_pinned_zero[j] && mu_b[j].v > 0.0 {
                    data_fisher_var += (mu_b[j].d * mu_b[j].d) / mu_b[j].v;
                }
            }
            for ((&is_bb, &xb), &g_obs) in model.bb.iter().zip(&x_b).zip(&model.bb_gobs) {
                if is_bb {
                    nll += 0.5 * (xb.v - g_obs).powi(2);
                }
            }

            for j in 0..n_bins {
                let p = if model.channel_mask[j] || clamped_zero[j] {
                    Dual::ZERO
                } else if bb_pinned_zero[j] {
                    -(x_b[j] - Dual::constant(model.bb_gobs[j])) / t_b[j]
                } else if empty[j] {
                    Dual::ONE
                } else {
                    Dual::ONE - Dual::constant(model.n_obs[j]) / mu_b[j]
                };
                d_nll_dv[j] = p;
                d_nll_dt[j] = p * x_b[j];
            }
        }
        McStatModel::GammaBbLite => {
            for j in 0..n_bins {
                let v_d = nu_b[j];
                let t_d = t_b[j];
                let n = model.n_obs[j];
                let masked = model.channel_mask[j];

                if !model.bb[j] || t_d.v <= 0.0 {
                    if masked {
                        continue;
                    }
                    if !v_d.v.is_finite() {
                        return zero_decomp(f64::INFINITY);
                    }
                    if n == 0.0 {
                        if v_d.v > 0.0 {
                            nll += v_d.v;
                            data_fisher_var += (v_d.d * v_d.d) / v_d.v;
                            d_nll_dv[j] = Dual::ONE;
                        }
                    } else if v_d.v <= 0.0 {
                        return zero_decomp(f64::INFINITY);
                    } else {
                        nll += v_d.v - n * v_d.v.ln();
                        data_fisher_var += (v_d.d * v_d.d) / v_d.v;
                        d_nll_dv[j] = Dual::ONE - Dual::constant(n) / v_d;
                    }
                    continue;
                }

                if !v_d.v.is_finite() || !t_d.v.is_finite() {
                    return zero_decomp(f64::INFINITY);
                }
                if v_d.v <= 0.0 {
                    if !masked && n > 0.0 {
                        return zero_decomp(f64::INFINITY);
                    }
                    continue;
                }

                let s = v_d / t_d;
                let m = s.sq();
                let g_val = model.bb_gobs[j];
                let g_d = Dual::constant(g_val);
                let beta_g = Dual::ONE + g_d / s;

                let (beta, delta, fixed_x_opt) = if let Some(x_f) = model.bb_frozen[j] {
                    let xf = Dual::constant(x_f);
                    x_b[j] = xf;
                    (Dual::ONE + xf / s, Dual::constant(x_f - g_val) / s, Some(x_f))
                } else if masked {
                    let (lo, hi) = model.bb_effective_bounds(j);
                    let clamped = (lo.is_finite() && g_val < lo) || (hi.is_finite() && g_val > hi);
                    if clamped {
                        let x_c = g_val.clamp(lo, hi);
                        let xc = Dual::constant(x_c);
                        x_b[j] = xc;
                        (Dual::ONE + xc / s, Dual::constant(x_c - g_val) / s, Some(x_c))
                    } else {
                        x_b[j] = g_d;
                        continue;
                    }
                } else {
                    let (lo, hi) = model.bb_effective_bounds(j);
                    if beta_g.v > 0.0 {
                        let delta_free = (Dual::constant(n) - v_d * beta_g) / (v_d + m);
                        let x_free = s * delta_free + g_d;
                        let clamped = (lo.is_finite() && x_free.v < lo)
                            || (hi.is_finite() && x_free.v > hi);
                        if clamped {
                            let x_c = x_free.v.clamp(lo, hi);
                            let xc = Dual::constant(x_c);
                            x_b[j] = xc;
                            (Dual::ONE + xc / s, Dual::constant(x_c - g_val) / s, Some(x_c))
                        } else {
                            x_b[j] = x_free;
                            bb_active[j] = true;
                            (beta_g + delta_free, delta_free, None)
                        }
                    } else {
                        let beta_free = Dual::constant(n) / (v_d + m);
                        let x_free = s * (beta_free - Dual::ONE);
                        let clamped = (lo.is_finite() && x_free.v < lo)
                            || (hi.is_finite() && x_free.v > hi);
                        if clamped {
                            let x_c = x_free.v.clamp(lo, hi);
                            let xc = Dual::constant(x_c);
                            x_b[j] = xc;
                            (Dual::ONE + xc / s, Dual::constant(x_c - g_val) / s, Some(x_c))
                        } else {
                            x_b[j] = x_free;
                            bb_active[j] = n > 0.0;
                            (beta_free, Dual::ZERO, None)
                        }
                    }
                };

                if !beta.v.is_finite() {
                    return zero_decomp(f64::INFINITY);
                }
                if beta.v <= 0.0 {
                    if (!masked && n > 0.0) || beta_g.v > 0.0 || beta.v < 0.0 {
                        return zero_decomp(f64::INFINITY);
                    }
                    continue;
                }

                let d_data_dv = if masked {
                    Dual::ZERO
                } else {
                    let mu = v_d * beta;
                    nll += if n > 0.0 {
                        mu.v - n * mu.v.ln()
                    } else {
                        mu.v
                    };
                    if mu.v > 0.0 {
                        data_fisher_var += (mu.d * mu.d) / mu.v;
                    }
                    if n > 0.0 {
                        beta - Dual::constant(n) / v_d
                    } else {
                        beta
                    }
                };

                let ds_mc = if beta_g.v > 0.0 {
                    let kl = gamma_kl_dual(beta, beta_g, delta);
                    nll += m.v * kl.v;
                    if bb_active[j] {
                        gamma_mc_quad += m.v * beta_g.v * (beta.d * beta.d) / (beta.v * beta.v);
                    }
                    Dual::constant(2.0) * s * kl + g_d * safe_ln_ratio_dual(beta, beta_g, delta)
                } else {
                    nll += m.v * beta.v;
                    Dual::constant(2.0) * s * beta
                };

                let ds_tot = if let Some(x_fix) = fixed_x_opt {
                    let m_obs = if beta_g.v > 0.0 {
                        m * beta_g
                    } else {
                        Dual::ZERO
                    };
                    let dl_dbeta = if masked {
                        m - m_obs / beta
                    } else {
                        (v_d + m) - (Dual::constant(n) + m_obs) / beta
                    };
                    ds_mc - dl_dbeta * (Dual::constant(x_fix) / m)
                } else {
                    ds_mc
                };

                d_nll_dv[j] = d_data_dv + ds_tot / t_d;
                d_nll_dt[j] = -(s * ds_tot) / t_d;
            }
        }
    }

    // 8. Reverse pass (in Dual!) over data + BB-lite terms
    let reverse_pass = |dv_bins: &[Dual], dt_bins: &[Dual]| -> Vec<Dual> {
        let g_nu: Vec<Dual> = (0..n_cells)
            .map(|i| {
                let b = model.cell_bin[i];
                let dv = dv_bins[b];
                let dt = dt_bins[b];
                if dv.v == 0.0 && dv.d == 0.0 && dt.v == 0.0 && dt.d == 0.0 {
                    return Dual::ZERO;
                }
                let d_t = if model.bb[b] && t_b[b].v > 0.0 && model.rel_err[i] != 0.0 {
                    Dual::constant(model.rel_err[i] * model.rel_err[i]) * nu_c[i] / t_b[b]
                } else {
                    Dual::ZERO
                };
                dv * shape[i] + dt * d_t
            })
            .collect();

        let w_cell: Vec<Dual> = (0..n_cells).map(|i| g_nu[i] * nu_c[i]).collect();

        let mut grad_out = vec![Dual::ZERO; n_params];

        // lnN gradients & HVPs
        for (k, (col, c)) in model.lnn.iter().zip(&coeffs).enumerate() {
            if c.interior {
                let mut avg_w = Dual::ZERO;
                let mut hd_w = Dual::ZERO;
                for ((&cell, &avg), &hd) in col.cells.iter().zip(&col.avg).zip(&col.halfdiff) {
                    let wc = w_cell[cell as usize];
                    avg_w += Dual::new(avg * wc.v, avg * wc.d);
                    hd_w += Dual::new(hd * wc.v, hd * wc.d);
                }
                grad_out[k] += avg_w * c.da + hd_w * c.db;
            } else if c.upper {
                let mut acc = Dual::ZERO;
                for (&cell, &lk) in col.cells.iter().zip(&col.log_hi) {
                    let wc = w_cell[cell as usize];
                    acc += Dual::new(lk * wc.v, lk * wc.d);
                }
                grad_out[k] += acc * c.dc;
            } else {
                let mut acc = Dual::ZERO;
                for (&cell, &lk) in col.cells.iter().zip(&col.log_lo) {
                    let wc = w_cell[cell as usize];
                    acc += Dual::new(lk * wc.v, lk * wc.d);
                }
                grad_out[k] += acc * c.dd;
            }
        }

        // rateParam gradients & HVPs (zero-safe when rp[j] == 0)
        for (j, cells) in model.rate_param_cells.iter().enumerate() {
            let mut sum = Dual::ZERO;
            for &i in cells {
                let others = model.cell_rate_params[i]
                    .iter()
                    .filter(|&&k| k != j)
                    .fold(Dual::ONE, |acc, &k| acc * rp_dual[k]);
                let f_prod = if cell_formulas.is_empty() {
                    Dual::ONE
                } else {
                    cell_formulas[i]
                        .iter()
                        .fold(Dual::ONE, |acc, &fi| acc * formula_evals[fi].0)
                };
                sum += g_nu[i] * base[i] * scale_vec[i] * others * f_prod;
            }
            grad_out[model.n_lnn + j] += sum;
        }

        // Physics-model yield scales (POIs and yield_exprs)
        let mut ye_adjoint = vec![Dual::ZERO; model.yield_exprs.len()];
        for i in 0..n_cells {
            match model.cell_yield_scale[i] {
                YieldScale::One => {}
                YieldScale::Param(k) => {
                    grad_out[k] += g_nu[i] * base[i] * rp_factor[i];
                }
                YieldScale::Expr(e) => {
                    ye_adjoint[e] += g_nu[i] * base[i] * rp_factor[i];
                }
            }
        }
        for (e, &adj) in ye_adjoint.iter().enumerate() {
            if adj.v == 0.0 && adj.d == 0.0 {
                continue;
            }
            for (&k, &d) in model.yield_exprs[e].args.iter().zip(&ye_evals[e].1) {
                grad_out[k] += adj * d;
            }
        }

        // Formula rateParam chain rule
        for (fi, fm) in model.formulas.iter().enumerate() {
            let (fval, ref df) = formula_evals[fi];
            let mut d_f = Dual::ZERO;
            for &i in &fm.cells {
                let others = if fval.v != 0.0 {
                    rp_factor[i] / fval
                } else {
                    let rp_prod = model.cell_rate_params[i]
                        .iter()
                        .fold(Dual::ONE, |acc, &k| acc * rp_dual[k]);
                    let other_f = cell_formulas[i]
                        .iter()
                        .filter(|&&oj| oj != fi)
                        .fold(Dual::ONE, |acc, &oj| acc * formula_evals[oj].0);
                    rp_prod * other_f
                };
                d_f += g_nu[i] * base[i] * scale_vec[i] * others;
            }
            for (&k, &d) in fm.args.iter().zip(df) {
                grad_out[k] += d_f * d;
            }
        }

        // Template morphing reverse pass (single O(M_t B_t) pass!)
        for (t, state) in model.templates.iter().zip(&tmpl_states) {
            if t.morphs.is_empty() {
                continue;
            }
            let nb_t = t.h0.len();
            let adj_f: Vec<Dual> = t
                .cells
                .iter()
                .map(|&c| dv_bins[model.cell_bin[c]] * nu_c[c] * stat_factor[c])
                .collect();
            if adj_f.iter().all(|a| a.v == 0.0 && a.d == 0.0) {
                continue;
            }
            let adj_hraw: Vec<Dual> = if state.renormalise {
                let dot = adj_f
                    .iter()
                    .zip(&state.f)
                    .fold(Dual::ZERO, |acc, (&a, &f)| acc + a * f);
                (0..nb_t)
                    .map(|b| ((adj_f[b] - dot) / state.total) * state.dh_dhraw[b])
                    .collect()
            } else {
                let inv_i = Dual::constant(1.0 / t.integral);
                (0..nb_t)
                    .map(|b| (adj_f[b] * inv_i) * state.dh_dhraw[b])
                    .collect()
            };
            for (k, m) in t.morphs.iter().enumerate() {
                let dc_diff = state.morph_dc_diff[k];
                let dc_sum = state.morph_dc_sum[k];
                let mut acc = Dual::ZERO;
                for ((&ah, &d_b), &s_b) in adj_hraw.iter().zip(&m.diff).zip(&m.sum) {
                    let dm = Dual::new(
                        dc_diff.v * d_b + dc_sum.v * s_b,
                        dc_diff.d * d_b + dc_sum.d * s_b,
                    );
                    acc += ah * dm;
                }
                grad_out[m.param] += acc;
            }
        }

        // Per-process cell_stats reverse pass
        for s in &model.cell_stats {
            let pb = dv_bins[model.cell_bin[s.cell]];
            let nc = nu_c[s.cell];
            match s.poisson {
                Some(n) => {
                    if n > 0.0 && params[s.param] > 0.0 {
                        grad_out[s.param] += pb * nc * (shape_tmpl[s.cell] / Dual::constant(n));
                    }
                }
                None => {
                    grad_out[s.param] += pb * nc * Dual::constant(model.rel_err[s.cell]);
                }
            }
        }

        grad_out
    };

    let mut grad_dual = reverse_pass(&d_nll_dv, &d_nll_dt);

    // Compute exact data-only Hessian quadratic form v_full^T H_data v_full BEFORE adding
    // auxiliary parameter constraints!
    // For Gaussian BB-lite active interior bins: d(NLL_data)/dx_b = pull_b * T_b, whose tangent
    // is (pull_b * T_b).d. For pinned zero-count BB-lite bins (EXT-25), separate out the full
    // pinned-bin Hessian contribution into rank-1 `(x_b.d)^2` (booked into BB-MC) plus its exact
    // signed 2nd-order remainder `(x_pin - g) (v^T nabla^2 x_pin v)`, leaving `data_hessian_quad`
    // purely for unpinned data bins!
    let any_pinned = bb_pinned_zero.iter().any(|&p| p);
    let (mut data_hessian_quad, bb_pinned_curvature_remainder) = if any_pinned {
        let mut d_pin_dv = vec![Dual::ZERO; n_bins];
        let mut d_pin_dt = vec![Dual::ZERO; n_bins];
        let mut pinned_gn_quad = 0.0;
        for j in 0..n_bins {
            if bb_pinned_zero[j] {
                d_pin_dv[j] = d_nll_dv[j];
                d_pin_dt[j] = d_nll_dt[j];
                pinned_gn_quad += x_b[j].d * x_b[j].d;
            }
        }
        let grad_pin_dual = reverse_pass(&d_pin_dv, &d_pin_dt);
        let full_quad: f64 = (0..n_params)
            .map(|k| if v[k] != 0.0 { v[k] * grad_dual[k].d } else { 0.0 })
            .sum();
        let pinned_hess_quad: f64 = (0..n_params)
            .map(|k| if v[k] != 0.0 { v[k] * grad_pin_dual[k].d } else { 0.0 })
            .sum();
        (full_quad - pinned_hess_quad, pinned_hess_quad - pinned_gn_quad)
    } else {
        let quad: f64 = (0..n_params)
            .map(|k| if v[k] != 0.0 { v[k] * grad_dual[k].d } else { 0.0 })
            .sum();
        (quad, 0.0)
    };
    match model.mc_stat_model {
        McStatModel::GaussianBbLite => {
            for j in 0..n_bins {
                if bb_active[j] {
                    let g_data_x_dot = (d_nll_dv[j] * t_b[j]).d;
                    data_hessian_quad += x_b[j].d * g_data_x_dot;
                }
            }
        }
        McStatModel::GammaBbLite => {
            data_hessian_quad -= gamma_mc_quad;
        }
    }

    // 9. Auxiliary constraints (Poisson, Gaussian/bifur-Gaussian, FormulaConstraint)
    let ignored_mask: Vec<bool> = if model.ignored_constraints.is_empty() {
        Vec::new()
    } else {
        let mut m = vec![false; n_params];
        for &k in &model.ignored_constraints {
            if k < n_params {
                m[k] = true;
            }
        }
        m
    };
    let is_ignored = |k: usize| !ignored_mask.is_empty() && ignored_mask[k];

    for &k in &model.poisson {
        if is_ignored(k) {
            continue;
        }
        let (val, g_obs) = (params[k], model.gobs[k]);
        if val <= 0.0 {
            if g_obs > 0.0 {
                return zero_decomp(f64::INFINITY);
            }
            nll += val;
            grad_dual[k] += Dual::ONE;
        } else {
            nll += val - g_obs * val.ln();
            grad_dual[k] += Dual::ONE - Dual::constant(g_obs) / p_dual[k];
        }
    }

    for c in &model.constraints {
        if is_ignored(c.index) {
            continue;
        }
        let g_obs = model.gobs[c.index];
        let diff = p_dual[c.index] - Dual::constant(g_obs);
        let sigma = if diff.v >= 0.0 {
            c.sigma_up
        } else {
            c.sigma_down
        };
        let inv_s2 = 1.0 / (sigma * sigma);
        nll += 0.5 * (diff.v / sigma).powi(2);
        grad_dual[c.index] += Dual::new(diff.v * inv_s2, diff.d * inv_s2);
    }

    let mut fc_values = Vec::with_capacity(model.formula_constraints.len());
    let mut fc_directional_derivs = Vec::with_capacity(model.formula_constraints.len());
    let mut fc_hessian_quads = Vec::with_capacity(model.formula_constraints.len());
    for fc in &model.formula_constraints {
        let args: Vec<Dual> = fc.args.iter().map(|&k| p_dual[k]).collect();
        let (val, df) = eval_expr_grad_dual(&fc.expr, &args);
        let inv_s2 = 1.0 / (fc.sigma * fc.sigma);
        nll += 0.5 * (val.v / fc.sigma).powi(2);
        let scale = Dual::new(val.v * inv_s2, val.d * inv_s2);
        let mut quad = 0.0;
        for (&k, &d) in fc.args.iter().zip(&df) {
            let contrib = scale * d;
            grad_dual[k] += contrib;
            quad += v[k] * contrib.d;
        }
        fc_values.push(val.v);
        fc_directional_derivs.push(val.d);
        fc_hessian_quads.push(quad);
    }

    let grad: Vec<f64> = grad_dual.iter().map(|g| g.v).collect();
    let hvp_vec: Vec<f64> = grad_dual.iter().map(|g| g.d).collect();
    if !nll.is_finite() {
        return zero_decomp(f64::INFINITY);
    }

    let bb_dx: Vec<f64> = x_b.iter().map(|xb| xb.d).collect();
    let bb_x: Vec<f64> = x_b.iter().map(|xb| xb.v).collect();

    DirectionalDecomposition {
        nll,
        grad,
        hvp: hvp_vec,
        data_hessian_quad,
        data_fisher_var,
        bb_dx,
        bb_x,
        bb_active,
        bb_pinned_zero,
        bb_pinned_curvature_remainder,
        fc_values,
        fc_directional_derivs,
        fc_hessian_quads,
    }
}

/// Compute `(nll, grad, H(params) * v)` in a single $O(\text{nnz})$ forward-over-reverse pass.
pub fn nll_grad_hvp(model: &Model, params: &[f64], v: &[f64]) -> (f64, Vec<f64>, Vec<f64>) {
    let d = directional_decomposition(model, params, v);
    (d.nll, d.grad, d.hvp)
}

/// Exact matrix-free Hessian-vector product $H(\theta)\mathbf{v}$ in $O(\text{nnz})$ time
/// with zero $N\times N$ matrix allocation.
///
/// Covers all [`Model`] physics: symmetric & asymmetric `lnN` (exact 2nd derivative of Combine's
/// quintic smoothstep), `rateParam`, formula `rateParam`, `YieldScale::Expr`, `Template` vertical
/// morphing (`Density`, `Events`, `Unnormalized`, `shapeN`), `autoMCStats` Barlow–Beeston-lite
/// with the exact Implicit-Function-Theorem Schur complement, `gmN` Poisson, `cell_stats`,
/// symmetric & bifurcated Gaussian `Constraint`, `FormulaConstraint`, and `channel_mask`.
pub fn hvp(model: &Model, params: &[f64], v: &[f64]) -> Vec<f64> {
    directional_decomposition(model, params, v).hvp
}

/// Restrict [`hvp`] cleanly to free parameters: indices in `fixed` and `model.constant`
/// are zeroed in both the input direction `v` and the output product.
pub fn hvp_free(model: &Model, params: &[f64], fixed: &[usize], v: &[f64]) -> Vec<f64> {
    let n = model.names.len();
    if params.len() != n || v.len() != n {
        return vec![f64::NAN; n];
    }
    let is_fixed = build_fixed_mask(model, fixed);
    let mut v_masked = v.to_vec();
    for k in 0..n {
        if is_fixed[k] {
            v_masked[k] = 0.0;
        }
    }
    let mut out = hvp(model, params, &v_masked);
    for k in 0..n {
        if is_fixed[k] {
            out[k] = 0.0;
        }
    }
    out
}

/// Gauss–Newton + Barlow–Beeston-lite Schur + prior curvature diagonal preconditioner computed in
/// $O(\text{nnz})$ time with zero $N\times N$ allocation.
///
/// This is a guaranteed non-negative SPD Jacobi preconditioner for [`hinv_solve`] and
/// [`fit_krylov`], **not** the exact Hessian diagonal `diag(H)`: it omits second-order
/// data-residual curvature $\frac{\partial^2 \mu_b}{\partial \theta_k^2}(1 - n_b/\mu_b)$ and
/// pinned-BB curvature $(x_{\text{pin},b} - g_b)\frac{\partial^2 x_{\text{pin},b}}{\partial \theta_k^2}$.
/// It matches `diag(H)` identically on exact Asimov data (where all residuals vanish), and may
/// differ from exact `diag(H)` on observed data with strong residuals or zero-count/pinned bins.
pub fn hessian_diag(model: &Model, params: &[f64]) -> Vec<f64> {
    let n_params = model.names.len();
    let n_cells = model.cells.len();
    let n_bins = model.bins.len();
    if params.len() != n_params {
        return vec![f64::NAN; n_params];
    }

    // 1. Primal forward quantities
    let mut f_log = vec![0.0; n_cells];
    let coeffs: Vec<crate::model::Coefficients> = (0..model.n_lnn)
        .map(|k| crate::model::Coefficients::at(params[k]))
        .collect();
    for (col, c) in model.lnn.iter().zip(&coeffs) {
        if c.da != 0.0 {
            for ((&cell, &avg), &hd) in col.cells.iter().zip(&col.avg).zip(&col.halfdiff) {
                f_log[cell as usize] += avg * c.a + hd * c.b;
            }
        } else if c.dc != 0.0 {
            for (&cell, &lk) in col.cells.iter().zip(&col.log_hi) {
                f_log[cell as usize] += lk * c.c;
            }
        } else {
            for (&cell, &lk) in col.cells.iter().zip(&col.log_lo) {
                f_log[cell as usize] += lk * c.d;
            }
        }
    }
    let base: Vec<f64> = (0..n_cells)
        .map(|i| {
            if model.rate[i] == 0.0 {
                0.0
            } else {
                model.rate[i] * f_log[i].exp()
            }
        })
        .collect();

    let formula_evals: Vec<(f64, Vec<f64>)> = model
        .formulas
        .iter()
        .map(|fm| {
            let args: Vec<f64> = fm.args.iter().map(|&k| params[k]).collect();
            fm.expr.eval_grad(&args)
        })
        .collect();
    let cell_formulas: Vec<Vec<usize>> = if model.formulas.is_empty() {
        Vec::new()
    } else {
        let mut cf = vec![Vec::new(); n_cells];
        for (fi, fm) in model.formulas.iter().enumerate() {
            for &cell in &fm.cells {
                cf[cell].push(fi);
            }
        }
        cf
    };
    let rp = &params[model.n_lnn..model.n_lnn + model.n_rp];
    let mut rp_factor: Vec<f64> = model
        .cell_rate_params
        .iter()
        .map(|js| js.iter().fold(1.0, |acc, &j| acc * rp[j]))
        .collect();
    for (fi, fm) in model.formulas.iter().enumerate() {
        let fv = formula_evals[fi].0;
        for &i in &fm.cells {
            rp_factor[i] *= fv;
        }
    }

    let ye_evals: Vec<(f64, Vec<f64>)> = model
        .yield_exprs
        .iter()
        .map(|ye| {
            let args: Vec<f64> = ye.args.iter().map(|&k| params[k]).collect();
            ye.expr.eval_grad(&args)
        })
        .collect();
    let scale_vec: Vec<f64> = (0..n_cells)
        .map(|i| match model.cell_yield_scale[i] {
            YieldScale::One => 1.0,
            YieldScale::Param(k) => params[k],
            YieldScale::Expr(e) => ye_evals[e].0,
        })
        .collect();
    let nu_c: Vec<f64> = (0..n_cells)
        .map(|i| base[i] * rp_factor[i] * scale_vec[i])
        .collect();

    // Shapes & per-morph shape derivatives (sparse per parameter!)
    let mut shape_tmpl = vec![1.0; n_cells];
    // Sparse contributions: for each param k, list of (cell, d_nuc_dk, d_shape_dk)
    let mut param_cell_derivs: Vec<Vec<(usize, f64, f64)>> = vec![Vec::new(); n_params];

    // Template shapes & exact analytic df/d(m.param)
    let mut stat_factor = vec![1.0; n_cells];
    for s in &model.cell_stats {
        if let Some(n) = s.poisson {
            stat_factor[s.cell] = if n > 0.0 { params[s.param] / n } else { 0.0 };
        }
    }
    for t in &model.templates {
        let nb_t = t.h0.len();
        let mut h_raw = vec![0.0; nb_t];
        let mut morph_slopes: Vec<(usize, Vec<f64>)> = Vec::with_capacity(t.morphs.len());
        for m in &t.morphs {
            let x = m.scale * params[m.param];
            let (s, ds, _) = smooth_012(x, m.region);
            let mut dh_k = vec![0.0; nb_t];
            for b in 0..nb_t {
                h_raw[b] += 0.5 * x * (m.diff[b] + s * m.sum[b]);
                dh_k[b] = m.scale * 0.5 * (m.diff[b] + (s + x * ds) * m.sum[b]);
            }
            morph_slopes.push((m.param, dh_k));
        }
        let mut h_val = vec![0.0; nb_t];
        let mut dh_dhraw = vec![0.0; nb_t];
        for b in 0..nb_t {
            if t.log {
                if t.h0[b] > 0.0 {
                    let hv = t.h0[b] * h_raw[b].exp();
                    h_val[b] = hv;
                    dh_dhraw[b] = hv;
                }
            } else {
                let hb = h_raw[b] + t.h0[b];
                if hb < 1e-9 {
                    h_val[b] = 1e-9;
                    dh_dhraw[b] = 0.0;
                } else {
                    h_val[b] = hb;
                    dh_dhraw[b] = 1.0;
                }
            }
        }
        let renormalise = t.mode == TemplateMode::Density
            || (t.log && t.mode != TemplateMode::Unnormalized);
        let total: f64 = if renormalise {
            h_val.iter().sum()
        } else {
            t.integral
        };
        let f_t: Vec<f64> = h_val.iter().map(|&hv| hv / total).collect();
        for (b, &c) in t.cells.iter().enumerate() {
            shape_tmpl[c] = f_t[b];
        }
        for (param, dh_k) in morph_slopes {
            let dh_h: Vec<f64> = (0..nb_t).map(|b| dh_k[b] * dh_dhraw[b]).collect();
            let dtotal: f64 = if renormalise { dh_h.iter().sum() } else { 0.0 };
            for (b, &c) in t.cells.iter().enumerate() {
                let df_b = if renormalise {
                    (dh_h[b] - f_t[b] * dtotal) / total
                } else {
                    dh_h[b] / total
                };
                if df_b != 0.0 {
                    param_cell_derivs[param].push((c, 0.0, df_b * stat_factor[c]));
                }
            }
        }
    }

    let mut shape = shape_tmpl.clone();
    for s in &model.cell_stats {
        match s.poisson {
            Some(n) => {
                if n > 0.0 {
                    shape[s.cell] *= params[s.param] / n;
                    if params[s.param] > 0.0 {
                        param_cell_derivs[s.param].push((s.cell, 0.0, shape_tmpl[s.cell] / n));
                    }
                } else {
                    shape[s.cell] = 0.0;
                }
            }
            None => {
                shape[s.cell] += params[s.param] * model.rel_err[s.cell];
                param_cell_derivs[s.param].push((s.cell, 0.0, model.rel_err[s.cell]));
            }
        }
    }

    // Populate d_nuc_dk for lnN, rateParams, yield_scales, formulas
    for (k, (col, c)) in model.lnn.iter().zip(&coeffs).enumerate() {
        if c.da != 0.0 {
            for ((&cell, &avg), &hd) in col.cells.iter().zip(&col.avg).zip(&col.halfdiff) {
                let ci = cell as usize;
                let slope = avg * c.da + hd * c.db;
                param_cell_derivs[k].push((ci, nu_c[ci] * slope, 0.0));
            }
        } else {
            let (lks, slope) = if c.dc != 0.0 {
                (&col.log_hi, c.dc)
            } else {
                (&col.log_lo, c.dd)
            };
            for (&cell, &lk) in col.cells.iter().zip(lks) {
                let ci = cell as usize;
                param_cell_derivs[k].push((ci, nu_c[ci] * lk * slope, 0.0));
            }
        }
    }
    for (j, cells) in model.rate_param_cells.iter().enumerate() {
        let param = model.n_lnn + j;
        for &i in cells {
            let others: f64 = model.cell_rate_params[i]
                .iter()
                .filter(|&&k| k != j)
                .map(|&k| rp[k])
                .product();
            let f_prod: f64 = if cell_formulas.is_empty() {
                1.0
            } else {
                cell_formulas[i].iter().map(|&fi| formula_evals[fi].0).product()
            };
            let dnuc = base[i] * scale_vec[i] * others * f_prod;
            param_cell_derivs[param].push((i, dnuc, 0.0));
        }
    }
    for i in 0..n_cells {
        match model.cell_yield_scale[i] {
            YieldScale::One => {}
            YieldScale::Param(k) => {
                param_cell_derivs[k].push((i, base[i] * rp_factor[i], 0.0));
            }
            YieldScale::Expr(e) => {
                let coeff = base[i] * rp_factor[i];
                for (&k, &d) in model.yield_exprs[e].args.iter().zip(&ye_evals[e].1) {
                    if d != 0.0 {
                        param_cell_derivs[k].push((i, coeff * d, 0.0));
                    }
                }
            }
        }
    }
    for (fi, fm) in model.formulas.iter().enumerate() {
        let (fval, ref df) = formula_evals[fi];
        for &i in &fm.cells {
            let others = if fval != 0.0 {
                rp_factor[i] / fval
            } else {
                let rp_prod: f64 = model.cell_rate_params[i].iter().map(|&k| rp[k]).product();
                let other_f: f64 = cell_formulas[i]
                    .iter()
                    .filter(|&&oj| oj != fi)
                    .map(|&oj| formula_evals[oj].0)
                    .product();
                rp_prod * other_f
            };
            let coeff = base[i] * scale_vec[i] * others;
            for (&k, &d) in fm.args.iter().zip(df) {
                if d != 0.0 {
                    param_cell_derivs[k].push((i, coeff * d, 0.0));
                }
            }
        }
    }

    // 2. Bin yields, BB profile, and per-bin effective curvature parameters
    let nu_b = model.sum_by_bin((0..n_cells).map(|i| nu_c[i] * shape[i]));
    let (x, t) = model.bb_profile(&nu_c, &nu_b);
    let mut bb_interior = vec![false; n_bins];
    let mut bb_pinned_zero = vec![false; n_bins];
    let mut mu_b = vec![0.0; n_bins];
    for j in 0..n_bins {
        mu_b[j] = nu_b[j] + t[j] * x[j];
        if !model.bb[j] || model.bb_frozen[j].is_some() || model.channel_mask[j] || t[j] <= 0.0 {
            continue;
        }
        let (lo, hi) = model.bb_effective_bounds(j);
        let at_bb_bound = (lo.is_finite() && x[j] <= lo + 1e-12)
            || (hi.is_finite() && x[j] >= hi - 1e-12);
        if at_bb_bound {
            continue;
        }
        match model.mc_stat_model {
            McStatModel::GaussianBbLite => {
                if model.n_obs[j] == 0.0 {
                    let x_pin = -nu_b[j] / t[j];
                    let x_int = model.bb_gobs[j] - t[j];
                    if x_pin > x_int {
                        bb_pinned_zero[j] = true;
                    }
                } else if mu_b[j] > 0.0 {
                    bb_interior[j] = true;
                }
            }
            McStatModel::GammaBbLite => {
                if nu_b[j] > 0.0 && mu_b[j] > 0.0 {
                    bb_interior[j] = true;
                }
            }
        }
    }

    // 3. Accumulate Gauss-Newton + BB-Schur diagonal in O(nnz) using sparse touched-bin scratch
    let mut diag = vec![0.0; n_params];
    let mut dv_bin = vec![0.0; n_bins];
    let mut dt_bin = vec![0.0; n_bins];
    let mut touched_flag = vec![false; n_bins];
    let mut touched = Vec::new();

    for (k, entries) in param_cell_derivs.iter().enumerate() {
        for &(i, d_nuc, d_shape) in entries {
            let b = model.cell_bin[i];
            if model.channel_mask[b] {
                continue;
            }
            if !touched_flag[b] {
                touched_flag[b] = true;
                touched.push(b);
            }
            dv_bin[b] += d_nuc * shape[i] + nu_c[i] * d_shape;
            if model.bb[b] && t[b] > 0.0 && model.rel_err[i] != 0.0 && d_nuc != 0.0 {
                dt_bin[b] += (model.rel_err[i] * model.rel_err[i] * nu_c[i] / t[b]) * d_nuc;
            }
        }
        let mut d_k = 0.0;
        for &b in &touched {
            let dv = dv_bin[b];
            let dt = dt_bin[b];
            match model.mc_stat_model {
                McStatModel::GaussianBbLite => {
                    if bb_pinned_zero[b] && t[b] > 0.0 {
                        let dx = -(dv + x[b] * dt) / t[b];
                        d_k += dx * dx;
                    } else if model.n_obs[b] > 0.0 && mu_b[b] > 0.0 {
                        let w = model.n_obs[b] / (mu_b[b] * mu_b[b]);
                        if bb_interior[b] {
                            let denom = 1.0 + w * t[b] * t[b];
                            let num = (w * t[b]) * dv
                                + (1.0 - model.n_obs[b] / mu_b[b] + w * t[b] * x[b]) * dt;
                            let dx = -num / denom;
                            let dmu = dv + x[b] * dt + t[b] * dx;
                            d_k += w * dmu * dmu + dx * dx;
                        } else {
                            let dmu = dv + x[b] * dt;
                            d_k += w * dmu * dmu;
                        }
                    }
                }
                McStatModel::GammaBbLite => {
                    if model.bb[b] && t[b] > 0.0 && nu_b[b] > 0.0 {
                        let v = nu_b[b];
                        let tj = t[b];
                        let s = v / tj;
                        let m = s * s;
                        let g_obs = model.bb_gobs[b];
                        let beta_g = 1.0 + g_obs / s;
                        let beta = 1.0 + x[b] / s;
                        if beta > 0.0 {
                            let ds = (dv - s * dt) / tj;
                            let dm = 2.0 * s * ds;
                            let (m_obs, dbeta) = if bb_interior[b] {
                                if beta_g > 0.0 {
                                    let m_o = m * beta_g;
                                    let dbeta_g = -g_obs * ds / m;
                                    let dm_o = dm * beta_g + m * dbeta_g;
                                    (m_o, (dm_o - beta * (dv + dm)) / (v + m))
                                } else {
                                    (0.0, -beta * (dv + dm) / (v + m))
                                }
                            } else {
                                let m_o = if beta_g > 0.0 { m * beta_g } else { 0.0 };
                                (m_o, -x[b] * ds / m)
                            };
                            let mu = v * beta;
                            let dmu = beta * dv + v * dbeta;
                            if model.n_obs[b] > 0.0 && mu > 0.0 {
                                d_k += (model.n_obs[b] / (mu * mu)) * dmu * dmu;
                            }
                            if m_obs > 0.0 {
                                d_k += (m_obs / (beta * beta)) * dbeta * dbeta;
                            }
                        }
                    } else if model.n_obs[b] > 0.0 && nu_b[b] > 0.0 {
                        d_k += (model.n_obs[b] / (nu_b[b] * nu_b[b])) * dv * dv;
                    }
                }
            }
            dv_bin[b] = 0.0;
            dt_bin[b] = 0.0;
            touched_flag[b] = false;
        }
        touched.clear();
        diag[k] += d_k;
    }

    // 4. Auxiliary constraint diagonals
    let ignored_mask: Vec<bool> = if model.ignored_constraints.is_empty() {
        Vec::new()
    } else {
        let mut m = vec![false; n_params];
        for &k in &model.ignored_constraints {
            if k < n_params {
                m[k] = true;
            }
        }
        m
    };
    let is_ignored = |k: usize| !ignored_mask.is_empty() && ignored_mask[k];

    for c in &model.constraints {
        if is_ignored(c.index) {
            continue;
        }
        let s = if params[c.index] >= model.gobs[c.index] {
            c.sigma_up
        } else {
            c.sigma_down
        };
        diag[c.index] += 1.0 / (s * s);
    }
    for &k in &model.poisson {
        if is_ignored(k) {
            continue;
        }
        if params[k] > 0.0 {
            diag[k] += model.gobs[k] / (params[k] * params[k]);
        }
    }
    for fc in &model.formula_constraints {
        let args: Vec<f64> = fc.args.iter().map(|&k| params[k]).collect();
        let (_, df) = fc.expr.eval_grad(&args);
        let inv_s2 = 1.0 / (fc.sigma * fc.sigma);
        for (&k, &d) in fc.args.iter().zip(&df) {
            diag[k] += d * d * inv_s2;
        }
    }

    diag
}

// ============================================================================
// Preconditioned Conjugate Gradient (`hinv_solve`, `poi_covariance_matrix_free`)
// ============================================================================

/// Outcome of a matrix-free Jacobi-preconditioned Conjugate Gradient solve $H_{\text{free}} u = \text{rhs}$.
#[derive(Debug, Clone)]
pub struct PcgResult {
    /// Solution vector `u` in full `Model::names` coordinates (fixed/constant entries are `0.0`).
    pub solution: Vec<f64>,
    /// True Euclidean residual norm `||H_free * u - rhs_free||_2`.
    pub residual_norm: f64,
    /// Scale-invariant preconditioned relative residual norm
    /// `||r||_{M^-1} / ||rhs_free||_{M^-1} = sqrt(r^T M^-1 r) / sqrt(b^T M^-1 b)`.
    pub relative_residual: f64,
    /// Number of PCG iterations (HVP evaluations during iteration).
    pub iterations: usize,
    /// Whether `relative_residual <= tol` without encountering non-positive curvature.
    pub converged: bool,
    /// Whether PCG detected a non-positive curvature direction (`p^T H p <= 0`).
    pub negative_curvature: bool,
}

fn build_fixed_mask(model: &Model, fixed: &[usize]) -> Vec<bool> {
    let n = model.names.len();
    let mut mask = vec![false; n];
    for &k in &model.constant {
        if k < n {
            mask[k] = true;
        }
    }
    for &k in fixed {
        if k < n {
            mask[k] = true;
        }
    }
    mask
}

/// Solve $H_{\text{free}}(\theta) \mathbf{u} = \mathbf{rhs}_{\text{free}}$ matrix-free using
/// Jacobi-preconditioned Conjugate Gradient with [`hessian_diag`] preconditioning.
///
/// `params` and `rhs` have length `model.names.len()`. Indices in `fixed` and `model.constant`
/// are held out of the linear system (`solution[k] == 0.0`).
pub fn hinv_solve(
    model: &Model,
    params: &[f64],
    fixed: &[usize],
    rhs: &[f64],
    tol: f64,
    max_iter: usize,
) -> Result<PcgResult, String> {
    let n = model.names.len();
    if params.len() != n {
        return Err(format!(
            "hinv_solve: params length {} does not match model parameter count {n}",
            params.len()
        ));
    }
    if rhs.len() != n {
        return Err(format!(
            "hinv_solve: rhs length {} does not match model parameter count {n}",
            rhs.len()
        ));
    }
    if !(tol > 0.0 && tol.is_finite()) {
        return Err(format!("hinv_solve: tol must be finite and > 0, got {tol}"));
    }

    let is_fixed = build_fixed_mask(model, fixed);
    let free: Vec<usize> = (0..n).filter(|&k| !is_fixed[k]).collect();
    if free.is_empty() {
        return Ok(PcgResult {
            solution: vec![0.0; n],
            residual_norm: 0.0,
            relative_residual: 0.0,
            iterations: 0,
            converged: true,
            negative_curvature: false,
        });
    }

    let b_norm = free.iter().map(|&k| rhs[k] * rhs[k]).sum::<f64>().sqrt();
    if b_norm == 0.0 {
        return Ok(PcgResult {
            solution: vec![0.0; n],
            residual_norm: 0.0,
            relative_residual: 0.0,
            iterations: 0,
            converged: true,
            negative_curvature: false,
        });
    }

    let diag = hessian_diag(model, params);
    let m_diag: Vec<f64> = free
        .iter()
        .map(|&k| {
            let d = diag[k];
            if d.is_finite() && d > 1e-30 {
                d
            } else {
                1.0
            }
        })
        .collect();
    let inv_m: Vec<f64> = m_diag.iter().map(|&d| 1.0 / d).collect();

    let mut x = vec![0.0; n];
    let mut r: Vec<f64> = free.iter().map(|&k| rhs[k]).collect();
    let mut z: Vec<f64> = r.iter().zip(&inv_m).map(|(&ri, &mi)| ri * mi).collect();
    let mut p = z.clone();
    let mut rz: f64 = r.iter().zip(&z).map(|(&a, &b)| a * b).sum();
    let b_m_norm = rz.max(0.0).sqrt();
    if !b_m_norm.is_finite() || b_m_norm == 0.0 {
        return Ok(PcgResult {
            solution: vec![0.0; n],
            residual_norm: 0.0,
            relative_residual: 0.0,
            iterations: 0,
            converged: true,
            negative_curvature: false,
        });
    }
    let mut p_full = vec![0.0; n];

    // EXT-27: test convergence in the scale-invariant preconditioned norm
    // sqrt(r^T M^-1 r) <= tol * sqrt(b^T M^-1 b) instead of raw unscaled ||r||_2, so correlated
    // parameters differing by >= 1e9 in physical units never stop prematurely after 1 iteration.
    let target_m = tol * b_m_norm;
    let mut iterations = 0;
    let mut negative_curvature = false;
    let mut converged = false;

    for _ in 0..max_iter {
        for (&idx, &pi) in free.iter().zip(&p) {
            p_full[idx] = pi;
        }
        let ap_full = hvp(model, params, &p_full);
        iterations += 1;

        let mut pap = 0.0;
        let mut p_m_p = 0.0;
        for (j, &idx) in free.iter().enumerate() {
            let pi = p[j];
            pap += pi * ap_full[idx];
            p_m_p += m_diag[j] * pi * pi;
        }
        if !pap.is_finite() || pap <= 1e-14 * p_m_p.max(f64::MIN_POSITIVE) {
            negative_curvature = true;
            break;
        }
        let alpha = rz / pap;
        let mut rz_new = 0.0;
        for (j, &idx) in free.iter().enumerate() {
            x[idx] += alpha * p[j];
            r[j] -= alpha * ap_full[idx];
            z[j] = r[j] * inv_m[j];
            rz_new += r[j] * z[j];
        }
        if !rz_new.is_finite() {
            break;
        }
        if rz_new.max(0.0).sqrt() <= target_m {
            // Certify true preconditioned residual to prevent recurrence drift on ill-conditioned systems
            let ax_full = hvp(model, params, &x);
            let mut true_rz = 0.0;
            for (j, &idx) in free.iter().enumerate() {
                r[j] = rhs[idx] - ax_full[idx];
                z[j] = r[j] * inv_m[j];
                true_rz += r[j] * z[j];
            }
            if true_rz.is_finite() && true_rz.max(0.0).sqrt() <= target_m * 2.0 {
                converged = true;
                break;
            }
            if !true_rz.is_finite() || true_rz <= 0.0 {
                break;
            }
            // Restart direction from true residual if recurrence drifted
            p.copy_from_slice(&z);
            rz = true_rz;
            continue;
        }
        if rz_new <= 0.0 {
            break;
        }
        let beta = rz_new / rz;
        for j in 0..free.len() {
            p[j] = z[j] + beta * p[j];
        }
        rz = rz_new;
    }

    let final_ax = hvp(model, params, &x);
    let mut residual_norm2 = 0.0;
    let mut precond_res2 = 0.0;
    for (j, &idx) in free.iter().enumerate() {
        let rj = rhs[idx] - final_ax[idx];
        residual_norm2 += rj * rj;
        precond_res2 += rj * rj * inv_m[j];
    }
    let residual_norm = residual_norm2.sqrt();
    let relative_residual = precond_res2.max(0.0).sqrt() / b_m_norm;
    if !negative_curvature && relative_residual.is_finite() && relative_residual <= tol * 2.0 {
        converged = true;
    }

    Ok(PcgResult {
        solution: x,
        residual_norm,
        relative_residual,
        iterations,
        converged,
        negative_curvature,
    })
}

/// Compute the exact $K \times K$ POI covariance submatrix $(H_{\text{free}}^{-1})_{\text{POI},\text{POI}}$
/// via **only $K$ matrix-free PCG solves** (e.g. $K = 1$ solve even for $N = 2{,}000$ nuisances).
pub fn poi_covariance_matrix_free(
    model: &Model,
    params: &[f64],
    fixed: &[usize],
    poi_indices: &[usize],
    tol: f64,
) -> Result<DMatrix<f64>, String> {
    let n = model.names.len();
    if params.len() != n {
        return Err(format!(
            "poi_covariance_matrix_free: params length {} does not match model parameter count {n}",
            params.len()
        ));
    }
    for &p in poi_indices {
        if p >= n {
            return Err(format!(
                "poi_covariance_matrix_free: POI index {p} out of range (model has {n} parameters)"
            ));
        }
    }
    let k = poi_indices.len();
    if k == 0 {
        return Ok(DMatrix::zeros(0, 0));
    }
    let is_fixed = build_fixed_mask(model, fixed);
    let n_free = is_fixed.iter().filter(|&&f| !f).count();
    let max_iter = (2 * n_free).clamp(100, 4000);

    let cols: Vec<Result<Vec<f64>, String>> = poi_indices
        .par_iter()
        .map(|&p| {
            if is_fixed[p] {
                return Ok(vec![0.0; n]);
            }
            let mut rhs = vec![0.0; n];
            rhs[p] = 1.0;
            let res = hinv_solve(model, params, fixed, &rhs, tol, max_iter)?;
            if res.negative_curvature {
                return Err(format!(
                    "poi_covariance_matrix_free: Hessian is not positive definite along POI '{}'",
                    model.names[p]
                ));
            }
            if !res.converged {
                return Err(format!(
                    "poi_covariance_matrix_free: PCG did not converge for POI '{}' (iters={}, rel_res={:.3e})",
                    model.names[p], res.iterations, res.relative_residual
                ));
            }
            Ok(res.solution)
        })
        .collect();

    let mut cov = DMatrix::zeros(k, k);
    for (a, col_res) in cols.into_iter().enumerate() {
        let col = col_res?;
        for (b, &pb) in poi_indices.iter().enumerate() {
            cov[(a, b)] = col[pb];
        }
    }
    Ok((&cov + cov.transpose()) * 0.5)
}

// ============================================================================
// Matrix-Free Preconditioned Projected Trust-Region Newton-CG (Steihaug–Toint / TRON)
// ============================================================================

/// Options controlling [`fit_krylov`].
#[derive(Debug, Clone)]
pub struct KrylovOptions {
    /// Stopping EDM tolerance (`EDM = 0.5 * g^T H^-1 g < tolerance`). Default: `1e-6`.
    pub tolerance: f64,
    /// Maximum outer Trust-Region Newton-CG iterations. Default: `100`.
    pub max_outer_iter: usize,
    /// Maximum inner Steihaug–Toint CG iterations per outer trust-region step. Default: `200`.
    pub cg_max_iter: usize,
    /// Eisenstat–Walker inexact CG forcing cap (`eta = min(cg_tol_factor, sqrt(||g||))`). Default: `0.1`.
    pub cg_tol_factor: f64,
    /// Initial trust-region radius in the preconditioned $M$-norm `||p||_M <= Delta`. Default: `10.0`.
    pub initial_trust_radius: f64,
    /// Compute exact matrix-free POI errors at the minimum via [`poi_covariance_matrix_free`]. Default: `true`.
    pub compute_poi_errors: bool,
    /// Run a short L-BFGS-B warmup pass before Trust-Region Newton-CG polishing. Default: `true`.
    pub use_lbfgs_warmup: bool,
}

impl Default for KrylovOptions {
    fn default() -> Self {
        Self {
            tolerance: 1e-6,
            max_outer_iter: 100,
            cg_max_iter: 200,
            cg_tol_factor: 0.1,
            initial_trust_radius: 10.0,
            compute_poi_errors: true,
            use_lbfgs_warmup: true,
        }
    }
}

/// Result of a matrix-free [`fit_krylov`] optimization.
#[derive(Debug, Clone)]
pub struct KrylovFitResult {
    /// Names of the free parameters.
    pub names: Vec<String>,
    /// Best-fit values of the free parameters.
    pub values: Vec<f64>,
    /// Exact matrix-free 1-sigma errors for each model POI `(name, error)` (empty if `!compute_poi_errors`).
    pub poi_errors: Vec<(String, f64)>,
    /// Final NLL at the minimum.
    pub nll: f64,
    /// Projected infinity-norm of the gradient at the minimum.
    pub grad_norm: f64,
    /// Estimated distance to the minimum `0.5 * g^T H^-1 g` computed matrix-free.
    pub edm: f64,
    /// Whether the fit converged with `edm < tolerance`, positive curvature, and finite NLL.
    pub converged: bool,
    /// Outer Trust-Region Newton-CG iterations executed.
    pub outer_iters: usize,
    /// Total matrix-free HVP evaluations performed (optimization + POI error solves).
    pub total_hvps: usize,
    /// Wall-clock runtime in seconds.
    pub seconds: f64,
    /// Full parameter vector at the solution (in `Model::names` order, fixed ones included).
    pub point: Vec<f64>,
    /// Free parameter names held at a box bound by an outward-pointing gradient.
    pub at_bound: Vec<String>,
    /// Human-readable convergence status message.
    pub message: String,
}

impl KrylovFitResult {
    /// Look up the best-fit value of parameter `name` among the free parameters.
    pub fn value(&self, name: &str) -> Option<f64> {
        self.names
            .iter()
            .position(|n| n == name)
            .map(|i| self.values[i])
    }

    /// Look up the matrix-free 1-sigma error of POI `name`.
    pub fn poi_error(&self, name: &str) -> Option<f64> {
        self.poi_errors
            .iter()
            .find(|(n, _)| n == name)
            .map(|(_, e)| *e)
    }
}

fn held_at_bound(x: &[f64], gradient: &[f64], bounds: &[(f64, f64)]) -> Vec<bool> {
    (0..x.len())
        .map(|i| {
            let (lo, hi) = bounds[i];
            (x[i] <= lo + 1e-12 && gradient[i] > 0.0) || (x[i] >= hi - 1e-12 && gradient[i] < 0.0)
        })
        .collect()
}

fn projected_grad_inf_norm(x: &[f64], g: &[f64], bounds: &[(f64, f64)]) -> f64 {
    x.iter()
        .zip(g)
        .zip(bounds)
        .map(|((&xi, &gi), &(lo, hi))| ((xi - gi).clamp(lo, hi) - xi).abs())
        .fold(0.0_f64, f64::max)
}

/// Positive root `tau > 0` solving `(p + tau d)^T M (p + tau d) = delta^2`.
fn trust_boundary_tau(p_m_p: f64, p_m_d: f64, d_m_d: f64, delta: f64) -> f64 {
    let c = p_m_p - delta * delta;
    if d_m_d <= 0.0 || c >= 0.0 {
        return 0.0;
    }
    let disc = (p_m_d * p_m_d - d_m_d * c).max(0.0).sqrt();
    if p_m_d >= 0.0 {
        (-c) / (p_m_d + disc).max(1e-30)
    } else {
        (-p_m_d + disc) / d_m_d
    }
}

struct SteihaugStep {
    step: Vec<f64>,
    q_val: f64,
    p_m_norm: f64,
    hit_boundary: bool,
    neg_curv: bool,
    hvps: usize,
}

/// Preconditioned Steihaug–Toint Trust-Region CG on the moving subspace `moving`,
/// using the scaled metric `||p||_M = sqrt(p^T M p) <= delta` with diagonal preconditioner `m_diag`.
#[allow(clippy::too_many_arguments)]
fn steihaug_toint_cg(
    model: &Model,
    full_point: &[f64],
    free: &[usize],
    moving: &[usize],
    g_free: &[f64],
    m_diag_free: &[f64],
    delta: f64,
    cg_tol_factor: f64,
    cg_max_iter: usize,
) -> SteihaugStep {
    let nf = free.len();
    let nm = moving.len();
    let mut step_free = vec![0.0; nf];
    if nm == 0 {
        return SteihaugStep {
            step: step_free,
            q_val: 0.0,
            p_m_norm: 0.0,
            hit_boundary: false,
            neg_curv: false,
            hvps: 0,
        };
    }

    let n_all = model.names.len();
    let inv_m: Vec<f64> = moving.iter().map(|&i| 1.0 / m_diag_free[i]).collect();
    let m_sub: Vec<f64> = moving.iter().map(|&i| m_diag_free[i]).collect();

    let mut p = vec![0.0; nm];
    let mut r: Vec<f64> = moving.iter().map(|&i| g_free[i]).collect();
    let mut z: Vec<f64> = (0..nm).map(|j| r[j] * inv_m[j]).collect();
    let mut d: Vec<f64> = z.iter().map(|&zj| -zj).collect();

    let mut rz: f64 = r.iter().zip(&z).map(|(&a, &b)| a * b).sum();
    let g_norm_m = rz.max(0.0).sqrt();
    if g_norm_m == 0.0 {
        return SteihaugStep {
            step: step_free,
            q_val: 0.0,
            p_m_norm: 0.0,
            hit_boundary: false,
            neg_curv: false,
            hvps: 0,
        };
    }

    let mut eta = cg_tol_factor.min(g_norm_m.sqrt()).max(1e-7);
    if g_norm_m < 1e-3 {
        eta = eta.min(1e-4);
    }
    let stop_tol = (eta * g_norm_m).max(1e-13);

    let mut d_full = vec![0.0; n_all];
    let mut q_val = 0.0;
    let mut p_m_p = 0.0;
    let mut hit_boundary = false;
    let mut neg_curv = false;
    let mut hvps = 0;

    for _ in 0..cg_max_iter {
        for (j, &fi) in moving.iter().enumerate() {
            d_full[free[fi]] = d[j];
        }
        let hd_full = hvp(model, full_point, &d_full);
        hvps += 1;

        let mut dhd = 0.0;
        let mut d_m_d = 0.0;
        let mut p_m_d = 0.0;
        let mut rd = 0.0;
        for (j, &fi) in moving.iter().enumerate() {
            let hdj = hd_full[free[fi]];
            dhd += d[j] * hdj;
            d_m_d += m_sub[j] * d[j] * d[j];
            p_m_d += m_sub[j] * p[j] * d[j];
            rd += r[j] * d[j];
        }

        if !dhd.is_finite() || dhd <= 1e-16 * d_m_d.max(1e-30) {
            // Negative or zero curvature: ride d to the trust-region boundary (strict descent!)
            let tau = trust_boundary_tau(p_m_p, p_m_d, d_m_d, delta);
            for j in 0..nm {
                p[j] += tau * d[j];
            }
            q_val += tau * rd + 0.5 * tau * tau * dhd.min(0.0);
            p_m_p = delta * delta;
            hit_boundary = true;
            neg_curv = true;
            break;
        }

        let alpha = rz / dhd;
        let next_p_m_p = p_m_p + 2.0 * alpha * p_m_d + alpha * alpha * d_m_d;
        if next_p_m_p >= delta * delta {
            let tau = trust_boundary_tau(p_m_p, p_m_d, d_m_d, delta);
            for j in 0..nm {
                p[j] += tau * d[j];
            }
            q_val += tau * rd + 0.5 * tau * tau * dhd;
            p_m_p = delta * delta;
            hit_boundary = true;
            break;
        }

        q_val += alpha * rd + 0.5 * alpha * alpha * dhd;
        p_m_p = next_p_m_p.max(0.0);
        for (j, &fi) in moving.iter().enumerate() {
            p[j] += alpha * d[j];
            r[j] += alpha * hd_full[free[fi]];
        }
        let mut rz_new = 0.0;
        for j in 0..nm {
            z[j] = r[j] * inv_m[j];
            rz_new += r[j] * z[j];
        }
        if !rz_new.is_finite() || rz_new.max(0.0).sqrt() <= stop_tol {
            break;
        }
        let beta = rz_new / rz;
        for j in 0..nm {
            d[j] = -z[j] + beta * d[j];
        }
        rz = rz_new;
    }

    for (j, &fi) in moving.iter().enumerate() {
        step_free[fi] = p[j];
    }
    SteihaugStep {
        step: step_free,
        q_val,
        p_m_norm: p_m_p.sqrt(),
        hit_boundary,
        neg_curv,
        hvps,
    }
}

/// Minimize the NLL of `model` matrix-free using optional short L-BFGS-B warm-start followed
/// by Preconditioned Projected Trust-Region Newton-CG (Steihaug–Toint / TRON), with automatic
/// negative-curvature saddle-point escape and matrix-free exact POI error evaluation.
pub fn fit_krylov(
    model: &Model,
    fixed: &[(String, f64)],
    start: Option<&[f64]>,
    opts: &KrylovOptions,
    log: &dyn Fn(&str),
) -> Result<KrylovFitResult, String> {
    let t0 = Instant::now();
    if !(opts.tolerance > 0.0 && opts.tolerance.is_finite()) {
        return Err(format!(
            "fit_krylov: tolerance must be finite and > 0, got {}",
            opts.tolerance
        ));
    }

    // Separate normal parameter fixes and merged BB-lite parameter overrides
    let mut bb_overrides: Vec<(usize, f64)> = Vec::new();
    let mut held_params: Vec<(usize, f64)> = Vec::with_capacity(fixed.len() + model.constant.len());
    for (name, val) in fixed {
        if let Some(idx) = model.names.iter().position(|n| n == name) {
            held_params.push((idx, *val));
        } else if let Some(bin_idx) = model.bb_index(name) {
            bb_overrides.push((bin_idx, *val));
        } else {
            return Err(format!("fit_krylov: cannot fix '{name}': no such parameter"));
        }
    }
    let overridden;
    let model = if bb_overrides.is_empty() {
        model
    } else {
        let mut m = model.clone();
        for (bin_idx, val) in bb_overrides {
            m.bb_frozen[bin_idx] = Some(val);
        }
        overridden = m;
        &overridden
    };
    for &k in &model.constant {
        if !held_params.iter().any(|&(idx, _)| idx == k) {
            held_params.push((k, model.initial[k]));
        }
    }

    let n_all = model.names.len();
    let mut full = match start {
        Some(s) => {
            if s.len() != n_all {
                return Err(format!(
                    "fit_krylov: start length {} does not match model parameter count {n_all}",
                    s.len()
                ));
            }
            s.to_vec()
        }
        None => model.initial.clone(),
    };
    let mut is_fixed = vec![false; n_all];
    for &(idx, val) in &held_params {
        full[idx] = val;
        is_fixed[idx] = true;
    }

    let free: Vec<usize> = (0..n_all).filter(|&k| !is_fixed[k]).collect();
    let names: Vec<String> = free.iter().map(|&k| model.names[k].clone()).collect();
    let bounds: Vec<(f64, f64)> = free.iter().map(|&k| model.bounds[k]).collect();
    let nf = free.len();

    let expand = |x: &[f64]| -> Vec<f64> {
        let mut p = full.clone();
        for (i, &k) in free.iter().enumerate() {
            p[k] = x[i];
        }
        p
    };
    let fg = |x: &[f64]| -> (f64, Vec<f64>) {
        let (v, gr) = model.nll_and_grad(&expand(x));
        let g_free: Vec<f64> = free.iter().map(|&k| gr[k]).collect();
        if !v.is_finite() || g_free.iter().any(|c| !c.is_finite()) {
            (f64::INFINITY, vec![0.0; free.len()])
        } else {
            (v, g_free)
        }
    };

    if nf == 0 {
        let (nll, _) = model.nll_and_grad(&full);
        return Ok(KrylovFitResult {
            names,
            values: Vec::new(),
            poi_errors: Vec::new(),
            nll,
            grad_norm: 0.0,
            edm: 0.0,
            converged: nll.is_finite(),
            outer_iters: 0,
            total_hvps: 0,
            seconds: t0.elapsed().as_secs_f64(),
            point: full,
            at_bound: Vec::new(),
            message: if nll.is_finite() {
                "converged (no free parameters)".into()
            } else {
                "NLL is not finite".into()
            },
        });
    }

    // Clamp initial point and guard against non-finite domain walls
    let mut x: Vec<f64> = free
        .iter()
        .enumerate()
        .map(|(i, &k)| full[k].clamp(bounds[i].0, bounds[i].1))
        .collect();
    if !fg(&x).0.is_finite() {
        let mut alt = x.clone();
        for (i, &k) in free.iter().enumerate() {
            if model.pois.contains(&k) {
                alt[i] = 0.0_f64.clamp(bounds[i].0, bounds[i].1);
            }
        }
        if fg(&alt).0.is_finite() {
            x = alt;
        }
    }

    log(&format!(
        "fit_krylov: {nf} free parameters, {} fixed",
        held_params.len()
    ));

    // Phase 1: optional short L-BFGS-B warm-start to enter the quadratic basin cheaply
    if opts.use_lbfgs_warmup && fg(&x).0.is_finite() {
        let warm_opts = lbfgs::Options {
            memory: 15,
            max_iterations: 80,
            max_evaluations: 200,
            ftol: 1e-12,
            gtol: 1e-2,
        };
        let res = lbfgs::minimize(&mut |p: &[f64]| fg(p), &x, &bounds, &warm_opts);
        if res.f.is_finite() {
            x = res.x;
            log(&format!(
                "  L-BFGS-B warmup: {} iters, NLL {:.6}",
                res.iterations, res.f
            ));
        }
    }

    // Phase 2: Preconditioned Projected Trust-Region Newton-CG (Steihaug–Toint / TRON)
    let (mut f_cur, mut g_cur) = fg(&x);
    let mut full_cur = expand(&x);
    let mut diag_full = hessian_diag(model, &full_cur);
    let mut m_diag_free: Vec<f64> = free
        .iter()
        .map(|&k| {
            let d = diag_full[k];
            if d.is_finite() && d > 1e-30 { d } else { 1.0 }
        })
        .collect();

    let mut delta = opts.initial_trust_radius.max(1e-2);
    let mut outer_iters = 0;
    let mut total_hvps = 0;
    let mut edm = f64::INFINITY;
    let mut converged = false;
    let mut last_neg_curv = false;

    if f_cur.is_finite() {
        for it in 0..opts.max_outer_iter {
            outer_iters = it + 1;
            let pg_inf = projected_grad_inf_norm(&x, &g_cur, &bounds);
            let held = held_at_bound(&x, &g_cur, &bounds);
            let moving: Vec<usize> = (0..nf).filter(|&i| !held[i]).collect();

            if moving.is_empty() || pg_inf <= 1e-13 {
                edm = 0.0;
                converged = true;
                last_neg_curv = false;
                break;
            }

            let st = steihaug_toint_cg(
                model,
                &full_cur,
                &free,
                &moving,
                &g_cur,
                &m_diag_free,
                delta,
                opts.cg_tol_factor,
                opts.cg_max_iter,
            );
            total_hvps += st.hvps;
            last_neg_curv = st.neg_curv;

            // Project onto box bounds
            let mut x_trial = vec![0.0; nf];
            let mut s = vec![0.0; nf];
            let mut bound_clipped = false;
            for i in 0..nf {
                let raw = x[i] + st.step[i];
                let clamped = raw.clamp(bounds[i].0, bounds[i].1);
                if (clamped - raw).abs() > 1e-15 {
                    bound_clipped = true;
                }
                x_trial[i] = clamped;
                s[i] = clamped - x[i];
            }

            let (mut pred, mut s_m_norm) = if !bound_clipped {
                (-st.q_val, st.p_m_norm)
            } else {
                let mut s_full = vec![0.0; n_all];
                for (i, &k) in free.iter().enumerate() {
                    s_full[k] = s[i];
                }
                let hs_full = hvp(model, &full_cur, &s_full);
                total_hvps += 1;
                let mut gs = 0.0;
                let mut shs = 0.0;
                let mut sms = 0.0;
                for (i, &k) in free.iter().enumerate() {
                    gs += g_cur[i] * s[i];
                    shs += s[i] * hs_full[k];
                    sms += m_diag_free[i] * s[i] * s[i];
                }
                (-(gs + 0.5 * shs), sms.sqrt())
            };

            // If box-bound clipping ruined quadratic decrease, fall back to a projected Cauchy step
            if pred <= 0.0 || s_m_norm == 0.0 {
                let mut d_cauchy = vec![0.0; nf];
                let mut d_m_d = 0.0;
                for &i in &moving {
                    let di = -g_cur[i] / m_diag_free[i];
                    d_cauchy[i] = di;
                    d_m_d += m_diag_free[i] * di * di;
                }
                let mut step_len = if d_m_d > 0.0 {
                    (delta / d_m_d.sqrt()).min(1.0)
                } else {
                    0.0
                };
                for _ in 0..16 {
                    for i in 0..nf {
                        x_trial[i] = (x[i] + step_len * d_cauchy[i]).clamp(bounds[i].0, bounds[i].1);
                        s[i] = x_trial[i] - x[i];
                    }
                    let mut s_full = vec![0.0; n_all];
                    for (i, &k) in free.iter().enumerate() {
                        s_full[k] = s[i];
                    }
                    let hs_full = hvp(model, &full_cur, &s_full);
                    total_hvps += 1;
                    let mut gs = 0.0;
                    let mut shs = 0.0;
                    let mut sms = 0.0;
                    for (i, &k) in free.iter().enumerate() {
                        gs += g_cur[i] * s[i];
                        shs += s[i] * hs_full[k];
                        sms += m_diag_free[i] * s[i] * s[i];
                    }
                    pred = -(gs + 0.5 * shs);
                    s_m_norm = sms.sqrt();
                    if pred > 0.0 {
                        break;
                    }
                    step_len *= 0.25;
                }
            }

            // Matrix-free EDM when CG reached the interior quadratic minimum with positive curvature
            if !st.hit_boundary && !st.neg_curv && !bound_clipped {
                edm = pred.max(0.0);
            }

            let (f_trial, g_trial) = fg(&x_trial);
            if !f_trial.is_finite() {
                delta = (0.25 * s_m_norm.min(delta)).max(1e-12);
                if delta <= 1e-12 {
                    break;
                }
                continue;
            }

            let ared = f_cur - f_trial;
            let rho = if pred > 1e-30 {
                ared / pred
            } else if ared >= 0.0 {
                1.0
            } else {
                -1.0
            };

            let accepted = rho > 1e-4 || (ared > 0.0 && pred <= 1e-12);
            if accepted {
                x = x_trial;
                f_cur = f_trial;
                g_cur = g_trial;
                full_cur = expand(&x);
                diag_full = hessian_diag(model, &full_cur);
                for (i, &k) in free.iter().enumerate() {
                    let d = diag_full[k];
                    m_diag_free[i] = if d.is_finite() && d > 1e-30 { d } else { 1.0 };
                }
            }

            // Check convergence after taking an interior positive-curvature Newton step
            if !st.hit_boundary
                && !st.neg_curv
                && !bound_clipped
                && edm.is_finite()
                && edm < opts.tolerance
            {
                let pg_tol = (opts.tolerance.sqrt() * 10.0).max(1e-5);
                let pg_after = projected_grad_inf_norm(&x, &g_cur, &bounds);
                let pg_m_after = x
                    .iter()
                    .zip(&g_cur)
                    .zip(&bounds)
                    .zip(&m_diag_free)
                    .map(|(((&xi, &gi), &(lo, hi)), &mi)| {
                        (((xi - gi / mi).clamp(lo, hi) - xi) * mi.sqrt()).abs()
                    })
                    .fold(0.0_f64, f64::max);
                if pg_after <= pg_tol || pg_m_after <= pg_tol {
                    converged = true;
                    break;
                }
            }

            // Trust-region radius update
            if rho < 0.25 {
                let next_d = 0.25 * if s_m_norm > 0.0 { s_m_norm.min(delta) } else { delta };
                delta = next_d;
            } else if rho > 0.75 && (st.hit_boundary || s_m_norm >= 0.9 * delta) {
                delta = (2.0 * delta).min(1e6);
            }

            if delta < 1e-12 {
                // Verify whether we're already at an accurate minimum
                if edm.is_finite() && edm < opts.tolerance && !last_neg_curv {
                    converged = true;
                }
                break;
            }
        }
    }

    let grad_norm = projected_grad_inf_norm(&x, &g_cur, &bounds);
    let held_final = held_at_bound(&x, &g_cur, &bounds);
    let at_bound: Vec<String> = (0..nf)
        .filter(|&i| held_final[i])
        .map(|i| names[i].clone())
        .collect();

    // Exact matrix-free POI errors (only K PCG solves!)
    let mut poi_errors = Vec::new();
    let mut pcg_failed = false;
    if opts.compute_poi_errors && f_cur.is_finite() {
        let mut fixed_indices: Vec<usize> = held_params.iter().map(|&(idx, _)| idx).collect();
        // Condition out non-POI parameters held at a bound, matching Minuit's active-set covariance
        for (i, &k) in free.iter().enumerate() {
            if held_final[i] && !model.pois.contains(&k) {
                fixed_indices.push(k);
            }
        }
        let max_pcg_iter = (2 * nf).clamp(100, 4000);
        for &poi_idx in &model.pois {
            if is_fixed[poi_idx] {
                poi_errors.push((model.names[poi_idx].clone(), 0.0));
                continue;
            }
            let mut rhs = vec![0.0; n_all];
            rhs[poi_idx] = 1.0;
            match hinv_solve(model, &full_cur, &fixed_indices, &rhs, 1e-8, max_pcg_iter) {
                Ok(pcg) => {
                    total_hvps += pcg.iterations;
                    let err = if pcg.negative_curvature || !pcg.converged {
                        converged = false;
                        if pcg.negative_curvature {
                            last_neg_curv = true;
                        } else {
                            pcg_failed = true;
                        }
                        f64::NAN
                    } else {
                        pcg.solution[poi_idx].max(0.0).sqrt()
                    };
                    poi_errors.push((model.names[poi_idx].clone(), err));
                }
                Err(_) => {
                    converged = false;
                    pcg_failed = true;
                    poi_errors.push((model.names[poi_idx].clone(), f64::NAN));
                }
            }
        }
    }

    let mut message = if converged {
        "converged".to_string()
    } else if !f_cur.is_finite() {
        "NLL is not finite".to_string()
    } else if last_neg_curv {
        "encountered negative curvature".to_string()
    } else if pcg_failed {
        "PCG covariance solve did not converge".to_string()
    } else {
        "EDM above tolerance".to_string()
    };
    if !at_bound.is_empty() {
        message += &format!(" ({} at a bound)", at_bound.join(", "));
    }

    let seconds = t0.elapsed().as_secs_f64();
    log(&format!(
        "  Krylov TRON: {outer_iters} outer iter(s), {total_hvps} HVPs, EDM {}, NLL {f_cur:.6}, {seconds:.3} s ({message})",
        g(edm, 3)
    ));

    Ok(KrylovFitResult {
        names,
        values: x,
        poi_errors,
        nll: f_cur,
        grad_norm,
        edm,
        converged,
        outer_iters,
        total_hvps,
        seconds,
        point: full_cur,
        at_bound,
        message,
    })
}
