//! The likelihood of a counting datacard, as Combine builds it, with an analytic gradient.
//!
//! ```text
//! nu_c(theta) = rate_c * exp( sum_k f(theta_k; kappa_ck) ) * prod(rateParams on c) * (r if c is signal)
//! nu_b        = sum of nu_c over the cells c of bin b
//! NLL(theta)  = sum_b [ nu_b - n_b log nu_b ]  +  sum_k theta_k^2 / 2  +  param constraints
//! ```
//!
//! f is Combine's asymmetric log-normal (`CombineMathFuncs.h` `logKappaForX`, v10.3.1):
//!
//! ```text
//! |theta| >= 0.5:  f = theta * (log kappa_up if theta >= 0 else -log kappa_down)
//! |theta| <  0.5:  f = theta * (avg + halfdiff * h(2 theta)),  h(x) = (3x^5 - 10x^3 + 15x) / 8
//! ```
//!
//! with avg, halfdiff the mean and half-difference of log kappa_up and -log kappa_down. A symmetric kappa is
//! (1/kappa, kappa), for which f = theta * log kappa everywhere.
//!
//! Parameters are one vector: `[lnN nuisances..., rateParams..., r]`. Constants (the n_b log n_b terms) are left
//! out, so NLL values differ from Combine's by a constant; differences and minima do not.
//!
//! autoMCStats, "Barlow-Beeston lite" (`CMSHistErrorPropagator.cc`, v10.3.1): a bin b gets one parameter x_b,
//!
//! ```text
//! nu_b = sum_c nu_c + T_b x_b,   T_b = sqrt( sum_c (rel_c nu_c)^2 ),   constraint x_b^2 / 2,
//! ```
//!
//! where rel_c is the relative MC error of cell c (histogram error / content), so each process's MC error scales
//! with its current normalisation. x_b is profiled in closed form (Combine's analytic Barlow-Beeston): it solves
//! `x^2 + x (T + V/T) + (V - n) = 0` (the larger root), V = sum_c nu_c.
//! Which bins get one: Combine decides at setup, from the pre-fit yields with signal left out unless
//! include-signal: no parameter if the error is 0; per-process parameters if round(sum^2 / err^2) <= threshold
//! (not supported here yet: an error names the bins); otherwise x_b.
//!
//! A bin observing 0 events may reach expectation 0 (the MC-stat parameter's boundary); its term is then mu, with
//! no log.
//!
//! Global observables (Combine's name): each Gaussian constraint is centred on one, `gobs` (its mean for real data),
//! and each Barlow-Beeston-lite parameter on its own, `bb_gobs` (0 for real data). An Asimov dataset made after a fit
//! moves them to the fitted values; the constraints become (theta - g)^2 / 2 and (x - g_b)^2 / 2, and x_b then solves
//! `x^2 + x (T + V/T - g_b) + (V - n - g_b V/T) = 0`. [`Model::with_data`] makes such a dataset's model.

use std::f64::consts::{FRAC_2_SQRT_PI, LN_10, PI};
use std::ops::{Add, AddAssign, Deref, Div, Mul, Neg, Sub, SubAssign};
use std::sync::Arc;

use nalgebra::DMatrix;

use crate::datacard::{matches, AutoMcStats, Datacard};
use crate::error::{EngineError, EngineResult};
use crate::formula::{CmpOp, Expr, LogicOp};

/// The smoothstep of Combine's interpolation, h(x) = (3x^5 - 10x^3 + 15x) / 8: h(±1) = ±1, h'(±1) = h''(±1) = 0.
pub fn h(x: f64) -> f64 {
    0.125 * x * (x * x * (3.0 * x * x - 10.0) + 15.0)
}

/// The derivative of `h`.
pub fn dh(x: f64) -> f64 {
    0.125 * (15.0 * x.powi(4) - 30.0 * x * x + 15.0)
}

/// Second derivative of Combine's quintic smoothstep `h(x) = (3x^5 - 10x^3 + 15x) / 8`.
#[inline]
pub(crate) fn d2h(x: f64) -> f64 {
    7.5 * x * (x * x - 1.0)
}

/// Combine's smooth step `S(x; R)` and its derivative `S'(x; R)`.
#[inline]
pub(crate) fn smooth(x: f64, r: f64) -> (f64, f64) {
    if r <= 0.0 || x.abs() >= r {
        (x.signum(), 0.0)
    } else {
        let u = x / r;
        let u2 = u * u;
        (
            0.125 * u * (u2 * (3.0 * u2 - 10.0) + 15.0),
            1.875 * (1.0 - u2).powi(2) / r,
        )
    }
}

/// Combine's template smoothstep `S(x; R)` together with `S'(x; R)` and `S''(x; R)`.
#[inline]
pub(crate) fn smooth_012(x: f64, r: f64) -> (f64, f64, f64) {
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

// ============================================================================
// First-order Dual number arithmetic & Generic YieldScalar trait (ARCH-02)
// ============================================================================

/// First-order forward-mode dual number `v + eps * d` (`eps^2 = 0`) shared between
/// `model.rs` and `krylov.rs` so primal NLL/grad and forward-over-reverse HVP execute
/// the exact same generic yield & Barlow–Beeston-lite kernel (`ARCH-02`).
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub(crate) struct Dual {
    pub v: f64,
    pub d: f64,
}

impl Dual {
    pub const ZERO: Self = Self { v: 0.0, d: 0.0 };
    pub const ONE: Self = Self { v: 1.0, d: 0.0 };

    #[inline]
    pub fn new(v: f64, d: f64) -> Self {
        Self { v, d }
    }

    #[inline]
    pub fn constant(v: f64) -> Self {
        Self { v, d: 0.0 }
    }

    #[inline]
    pub fn exp(self) -> Self {
        let e = self.v.exp();
        Self {
            v: e,
            d: e * self.d,
        }
    }

    #[inline]
    pub fn ln(self) -> Self {
        Self {
            v: self.v.ln(),
            d: if self.d == 0.0 { 0.0 } else { self.d / self.v },
        }
    }

    #[inline]
    pub fn sqrt(self) -> Self {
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
    pub fn sq(self) -> Self {
        Self {
            v: self.v * self.v,
            d: 2.0 * self.v * self.d,
        }
    }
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

/// Cancellation-free Dual version of $\beta - \beta_g - \beta_g \ln(\beta / \beta_g)$
/// for $\beta > 0$, $\beta_g > 0$, given `delta = beta - beta_g`.
#[inline]
pub(crate) fn gamma_kl_dual(beta: Dual, beta_g: Dual, delta: Dual) -> Dual {
    let val = gamma_kl(beta.v, beta_g.v, delta.v);
    let ln_rat = safe_ln_ratio(beta.v, beta_g.v, delta.v);
    let d = (delta.v / beta.v) * beta.d - ln_rat * beta_g.d;
    Dual::new(val, d)
}

/// Cancellation-free Dual version of $\ln(\beta / \beta_g)$ given `delta = beta - beta_g`.
#[inline]
pub(crate) fn safe_ln_ratio_dual(beta: Dual, beta_g: Dual, delta: Dual) -> Dual {
    let val = safe_ln_ratio(beta.v, beta_g.v, delta.v);
    let d = (beta_g.v * delta.d - delta.v * beta_g.d) / (beta.v * beta_g.v);
    Dual::new(val, d)
}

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
    if b {
        1.0
    } else {
        0.0
    }
}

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
            return (x.sq(), Dual::new(2.0 * x.v, 2.0 * x.d), Dual::ZERO);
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
    let val_d =
        (if x.d == 0.0 { 0.0 } else { dx_v * x.d }) + (if y.d == 0.0 { 0.0 } else { dy_v * y.d });
    let val = Dual::new(val_v, val_d);

    let d2x = if x.d == 0.0 || y.v == 0.0 || y.v == 1.0 {
        0.0
    } else {
        y.v * (y.v - 1.0) * x.v.powf(y.v - 2.0) * x.d
    };
    let dxy = if y.d == 0.0 {
        0.0
    } else if y.v == 0.0 {
        if x.v == 0.0 {
            0.0
        } else {
            y.d / x.v
        }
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
                if x.v < y.v {
                    (ia, x)
                } else {
                    (ib, y)
                }
            }
            ("max", 2) => {
                let (ia, x) = expr_forward_dual(&list[0], args, primal_args, tape);
                let (ib, y) = expr_forward_dual(&list[1], args, primal_args, tape);
                if x.v > y.v {
                    (ia, x)
                } else {
                    (ib, y)
                }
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
pub(crate) fn eval_expr_grad_dual(expr: &Expr, args: &[Dual]) -> (Dual, Vec<Dual>) {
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

/// Generic Combine asymmetric log-normal interpolation coefficients in scalar `S`.
#[derive(Debug, Clone, Copy)]
pub(crate) struct LnnScalarCoeffs<S> {
    pub interior: bool,
    pub upper: bool,
    pub a: S,
    pub b: S,
    pub c: S,
    pub d: S,
    pub da: S,
    pub db: S,
    pub dc: S,
    pub dd: S,
}

/// Scalar trait powering the single shared yield & Barlow–Beeston-lite kernel (`ARCH-02`).
///
/// Implemented for `f64` (primal NLL, analytic gradient, sparse yield Jacobians, Gauss–Newton
/// diagonal) and [`Dual`] (exact forward-over-reverse Hessian-vector products & directional
/// decompositions in `krylov.rs`).
pub(crate) trait YieldScalar:
    Copy
    + Default
    + Add<Output = Self>
    + AddAssign
    + Sub<Output = Self>
    + SubAssign
    + Mul<Output = Self>
    + Div<Output = Self>
    + Neg<Output = Self>
{
    const ZERO: Self;
    const ONE: Self;

    fn from_f64(v: f64) -> Self;
    fn from_primal_tangent(v: f64, d: f64) -> Self;
    fn primal(self) -> f64;
    fn tangent(self) -> f64;
    fn scale_f64(self, c: f64) -> Self;
    fn exp(self) -> Self;
    fn sqrt(self) -> Self;
    fn sq(self) -> Self;
    fn is_zero(self) -> bool;
    fn lnn_coeffs(self) -> LnnScalarCoeffs<Self>;
    fn smooth_and_eff(self, region: f64) -> (Self, Self);
    fn gamma_kl(beta: Self, beta_g: Self, delta: Self) -> Self;
    fn safe_ln_ratio(beta: Self, beta_g: Self, delta: Self) -> Self;
    fn eval_expr_grad(expr: &Expr, args: &[Self]) -> (Self, Vec<Self>);
}

impl YieldScalar for f64 {
    const ZERO: Self = 0.0;
    const ONE: Self = 1.0;

    #[inline]
    fn from_f64(v: f64) -> Self {
        v
    }

    #[inline]
    fn from_primal_tangent(v: f64, _d: f64) -> Self {
        v
    }

    #[inline]
    fn primal(self) -> f64 {
        self
    }

    #[inline]
    fn tangent(self) -> f64 {
        0.0
    }

    #[inline]
    fn scale_f64(self, c: f64) -> Self {
        self * c
    }

    #[inline]
    fn exp(self) -> Self {
        f64::exp(self)
    }

    #[inline]
    fn sqrt(self) -> Self {
        f64::sqrt(self)
    }

    #[inline]
    fn sq(self) -> Self {
        self * self
    }

    #[inline]
    fn is_zero(self) -> bool {
        self == 0.0
    }

    #[inline]
    fn lnn_coeffs(self) -> LnnScalarCoeffs<Self> {
        if self.abs() < 0.5 {
            let x = 2.0 * self;
            let hx = h(x);
            LnnScalarCoeffs {
                interior: true,
                upper: false,
                a: self,
                b: self * hx,
                c: 0.0,
                d: 0.0,
                da: 1.0,
                db: hx + x * dh(x),
                dc: 0.0,
                dd: 0.0,
            }
        } else if self >= 0.0 {
            LnnScalarCoeffs {
                interior: false,
                upper: true,
                a: 0.0,
                b: 0.0,
                c: self,
                d: 0.0,
                da: 0.0,
                db: 0.0,
                dc: 1.0,
                dd: 0.0,
            }
        } else {
            LnnScalarCoeffs {
                interior: false,
                upper: false,
                a: 0.0,
                b: 0.0,
                c: 0.0,
                d: self,
                da: 0.0,
                db: 0.0,
                dc: 0.0,
                dd: 1.0,
            }
        }
    }

    #[inline]
    fn smooth_and_eff(self, region: f64) -> (Self, Self) {
        let (s, ds) = smooth(self, region);
        (s, if ds == 0.0 { s } else { s + self * ds })
    }

    #[inline]
    fn gamma_kl(beta: Self, beta_g: Self, delta: Self) -> Self {
        gamma_kl(beta, beta_g, delta)
    }

    #[inline]
    fn safe_ln_ratio(beta: Self, beta_g: Self, delta: Self) -> Self {
        safe_ln_ratio(beta, beta_g, delta)
    }

    #[inline]
    fn eval_expr_grad(expr: &Expr, args: &[Self]) -> (Self, Vec<Self>) {
        expr.eval_grad(args)
    }
}

impl YieldScalar for Dual {
    const ZERO: Self = Dual::ZERO;
    const ONE: Self = Dual::ONE;

    #[inline]
    fn from_f64(v: f64) -> Self {
        Dual::constant(v)
    }

    #[inline]
    fn from_primal_tangent(v: f64, d: f64) -> Self {
        Dual::new(v, d)
    }

    #[inline]
    fn primal(self) -> f64 {
        self.v
    }

    #[inline]
    fn tangent(self) -> f64 {
        self.d
    }

    #[inline]
    fn scale_f64(self, c: f64) -> Self {
        Dual::new(self.v * c, self.d * c)
    }

    #[inline]
    fn exp(self) -> Self {
        Dual::exp(self)
    }

    #[inline]
    fn sqrt(self) -> Self {
        Dual::sqrt(self)
    }

    #[inline]
    fn sq(self) -> Self {
        Dual::sq(self)
    }

    #[inline]
    fn is_zero(self) -> bool {
        self.v == 0.0 && self.d == 0.0
    }

    #[inline]
    fn lnn_coeffs(self) -> LnnScalarCoeffs<Self> {
        let zero = Dual::ZERO;
        if self.v.abs() < 0.5 {
            let x = 2.0 * self.v;
            let hx = h(x);
            let dhx = dh(x);
            let d2hx = d2h(x);
            let db_val = hx + x * dhx;
            let d2b_val = 4.0 * dhx + 2.0 * x * d2hx;
            LnnScalarCoeffs {
                interior: true,
                upper: false,
                a: self,
                b: Dual::new(self.v * hx, db_val * self.d),
                c: zero,
                d: zero,
                da: Dual::ONE,
                db: Dual::new(db_val, d2b_val * self.d),
                dc: zero,
                dd: zero,
            }
        } else if self.v >= 0.0 {
            LnnScalarCoeffs {
                interior: false,
                upper: true,
                a: zero,
                b: zero,
                c: self,
                d: zero,
                da: zero,
                db: zero,
                dc: Dual::ONE,
                dd: zero,
            }
        } else {
            LnnScalarCoeffs {
                interior: false,
                upper: false,
                a: zero,
                b: zero,
                c: zero,
                d: self,
                da: zero,
                db: zero,
                dc: zero,
                dd: Dual::ONE,
            }
        }
    }

    #[inline]
    fn smooth_and_eff(self, region: f64) -> (Self, Self) {
        let (s, ds, d2s) = smooth_012(self.v, region);
        (
            Dual::new(s, ds * self.d),
            Dual::new(s + self.v * ds, (2.0 * ds + self.v * d2s) * self.d),
        )
    }

    #[inline]
    fn gamma_kl(beta: Self, beta_g: Self, delta: Self) -> Self {
        gamma_kl_dual(beta, beta_g, delta)
    }

    #[inline]
    fn safe_ln_ratio(beta: Self, beta_g: Self, delta: Self) -> Self {
        safe_ln_ratio_dual(beta, beta_g, delta)
    }

    #[inline]
    fn eval_expr_grad(expr: &Expr, args: &[Self]) -> (Self, Vec<Self>) {
        eval_expr_grad_dual(expr, args)
    }
}

/// NumPy's `maximum`: NaN if either is NaN (`f64::max` would drop it).
fn np_maximum(a: f64, b: f64) -> f64 {
    if a.is_nan() || b.is_nan() {
        f64::NAN
    } else {
        a.max(b)
    }
}

/// Numerically stable computation of $\phi(u) = u - \ln(1 + u)$ for $u > -1$.
///
/// Uses a 12-term Horner Taylor series when $|u| < 0.05$ so small deviations $|u| \ll 1$
/// (large $m_b$ in Gamma Barlow–Beeston or $n_b \sim 10^8$ in saturated Poisson NLL) retain
/// full 53-bit precision with zero catastrophic cancellation.
pub(crate) fn phi_u(u: f64) -> f64 {
    if u.abs() < 0.05 {
        let p = 1.0 / 2.0
            + u * (-1.0 / 3.0
                + u * (1.0 / 4.0
                    + u * (-1.0 / 5.0
                        + u * (1.0 / 6.0
                            + u * (-1.0 / 7.0
                                + u * (1.0 / 8.0
                                    + u * (-1.0 / 9.0
                                        + u * (1.0 / 10.0
                                            + u * (-1.0 / 11.0
                                                + u * (1.0 / 12.0 - u / 13.0))))))))));
        u * u * p
    } else {
        u - u.ln_1p()
    }
}

/// Cancellation-free Gamma/Poisson KL term $\beta - \beta_g - \beta_g \ln(\beta / \beta_g)$
/// for $\beta > 0$, $\beta_g > 0$, given $\delta = \beta - \beta_g$.
#[inline]
pub(crate) fn gamma_kl(beta: f64, beta_g: f64, delta: f64) -> f64 {
    let u = delta / beta_g;
    if u.abs() < 0.05 {
        beta_g * phi_u(u)
    } else {
        delta - beta_g * (beta / beta_g).ln()
    }
}

/// Cancellation-free $\ln(\beta / \beta_g)$ for $\beta > 0$, $\beta_g > 0$, given $\delta = \beta - \beta_g$.
#[inline]
pub(crate) fn safe_ln_ratio(beta: f64, beta_g: f64, delta: f64) -> f64 {
    let u = delta / beta_g;
    if u.abs() < 0.05 {
        u.ln_1p()
    } else {
        (beta / beta_g).ln()
    }
}

/// Per-bin Poisson data NLL: raw $\mu - n \ln \mu$ when `saturated = false`, or exact
/// cancellation-free deviance $(\mu - n) - n \ln(\mu / n)$ when `saturated = true`.
#[inline]
fn data_bin_nll(mu: f64, n: f64, saturated: bool) -> f64 {
    if n == 0.0 {
        mu
    } else if saturated {
        let u = (mu - n) / n;
        if u.abs() < 0.05 {
            n * phi_u(u)
        } else {
            (mu - n) - n * (mu / n).ln()
        }
    } else {
        mu - n * mu.ln()
    }
}

/// One lnN nuisance's effects: the cells it touches and, for each, log kappa_up, -log kappa_down, and their mean
/// and half-difference (one array per quantity, so a pass over the cells reads only what it uses).
#[derive(Debug, Clone, PartialEq, Default)]
pub struct LnNColumn {
    /// Indices into `Model::cells`, ascending (u32 keeps the arrays the evaluation streams through small).
    pub cells: Vec<u32>,
    /// log kappa_up.
    pub log_hi: Vec<f64>,
    /// -log kappa_down.
    pub log_lo: Vec<f64>,
    /// (log_hi + log_lo) / 2.
    pub avg: Vec<f64>,
    /// (log_hi - log_lo) / 2.
    pub halfdiff: Vec<f64>,
}

/// Canonicalize IEEE-754 `-0.0` to `+0.0` before `.to_bits()` keying so signed
/// zeros never split identical `lnN` signatures (`PROP-02`).
#[inline]
fn canonical_f64(x: f64) -> f64 {
    if x == 0.0 {
        0.0
    } else {
        x
    }
}

/// Compressed signature-group cache for `ModelStructure::lnn` (`PROP-02`).
///
/// Collapses non-zero-rate cells sharing an identical `(col, log_hi, log_lo)` `lnN`
/// signature into one group `g`, evaluating the asymmetric `lnN` forward exponent and
/// `exp()` once per group and summing reverse adjoints in deterministic ascending cell
/// order into `w_group[g]`. Enabled iff `grouped_entries <= 0.7 * raw_entries`.
#[derive(Debug, Clone, PartialEq)]
pub struct LnnGroups {
    /// Number of distinct non-empty `lnN` signature groups among non-zero-rate cells.
    pub num_groups: usize,
    /// Compressed columns parallel to `ModelStructure::lnn`; `cols[k].cells` stores
    /// ascending group indices `g` in `0..num_groups`.
    pub cols: Vec<LnNColumn>,
    /// Group index `g` for each cell `c` in `0..cells.len()`, or `u32::MAX` when
    /// `rate[c] == 0.0` or the cell has no `lnN` effects.
    pub cell_group: Vec<u32>,
    /// Total compressed entries across `cols`.
    pub grouped_entries: usize,
    /// Total raw entries across `ModelStructure::lnn`.
    pub raw_entries: usize,
    /// Whether any `lnN` entry touches a zero-rate cell (`rate[c] == 0.0`), used by
    /// `eval_yield_forward_into` (`differentiable.rs`) so `fwd.f_log` remains exact
    /// even for zero-rate cells without impacting hot NLL/grad/HVP paths.
    pub(crate) has_zero_rate_lnn: bool,
}

impl LnnGroups {
    /// Build a compressed signature-group cache from `st` iff `raw_entries > 0` and
    /// `grouped_entries <= 0.7 * raw_entries`.
    pub fn build(st: &ModelStructure) -> Option<Self> {
        let raw_entries: usize = st.lnn.iter().map(|c| c.cells.len()).sum();
        if raw_entries == 0 {
            return None;
        }
        let n_cells = st.cells.len();
        let mut cell_sig: Vec<Vec<(u32, u64, u64)>> = vec![Vec::new(); n_cells];
        let mut cell_pos: Vec<Vec<(u32, u32)>> = vec![Vec::new(); n_cells];
        let mut has_zero_rate_lnn = false;

        for (k, col) in st.lnn.iter().enumerate() {
            let k_u32 = k as u32;
            for (j, &c_u32) in col.cells.iter().enumerate() {
                let c = c_u32 as usize;
                if c >= n_cells {
                    return None;
                }
                if st.rate[c] == 0.0 {
                    has_zero_rate_lnn = true;
                    continue;
                }
                let lh = col.log_hi[j];
                let ll = col.log_lo[j];
                if !lh.is_finite() || !ll.is_finite() {
                    return None;
                }
                cell_sig[c].push((
                    k_u32,
                    canonical_f64(lh).to_bits(),
                    canonical_f64(ll).to_bits(),
                ));
                cell_pos[c].push((k_u32, j as u32));
            }
        }

        let mut cell_group = vec![u32::MAX; n_cells];
        let mut sig_to_group: std::collections::HashMap<&[(u32, u64, u64)], u32> =
            std::collections::HashMap::new();
        let mut group_rep: Vec<usize> = Vec::new();
        let mut grouped_entries = 0usize;

        for c in 0..n_cells {
            if cell_sig[c].is_empty() {
                continue;
            }
            let sig = cell_sig[c].as_slice();
            if let Some(&g) = sig_to_group.get(sig) {
                cell_group[c] = g;
            } else {
                let g = group_rep.len() as u32;
                sig_to_group.insert(sig, g);
                group_rep.push(c);
                grouped_entries += sig.len();
                cell_group[c] = g;
            }
        }

        if (grouped_entries as f64) > 0.7 * (raw_entries as f64) {
            return None;
        }

        let num_groups = group_rep.len();
        let mut cols: Vec<LnNColumn> = (0..st.lnn.len()).map(|_| LnNColumn::default()).collect();
        for (g, &rep_c) in group_rep.iter().enumerate() {
            let g_u32 = g as u32;
            for &(k_u32, j_u32) in &cell_pos[rep_c] {
                let k = k_u32 as usize;
                let j = j_u32 as usize;
                let src = &st.lnn[k];
                let dst = &mut cols[k];
                dst.cells.push(g_u32);
                dst.log_hi.push(canonical_f64(src.log_hi[j]));
                dst.log_lo.push(canonical_f64(src.log_lo[j]));
                dst.avg.push(canonical_f64(src.avg[j]));
                dst.halfdiff.push(canonical_f64(src.halfdiff[j]));
            }
        }

        Some(Self {
            num_groups,
            cols,
            cell_group,
            grouped_entries,
            raw_entries,
            has_zero_rate_lnn,
        })
    }
}

/// How one nuisance's value enters the exponent of every cell it touches: f = avg a + halfdiff b + log_hi c +
/// log_lo d, and df/dtheta = avg da + halfdiff db + log_hi dc + log_lo dd. Within |theta| < 0.5 only (a, b) are
/// non-zero, beyond it only c (theta >= 0) or d (theta < 0).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Coefficients {
    /// Coefficient of avg in f: theta inside |theta| < 0.5.
    pub a: f64,
    /// Coefficient of halfdiff in f: theta h(2 theta) inside |theta| < 0.5.
    pub b: f64,
    /// Coefficient of log kappa_up in f: theta when theta >= 0.5.
    pub c: f64,
    /// Coefficient of -log kappa_down in f: theta when theta <= -0.5.
    pub d: f64,
    /// d a / d theta.
    pub da: f64,
    /// d b / d theta = h(2 theta) + 2 theta h'(2 theta).
    pub db: f64,
    /// d c / d theta.
    pub dc: f64,
    /// d d / d theta.
    pub dd: f64,
}

impl Coefficients {
    /// The coefficients at `theta`.
    pub fn at(theta: f64) -> Self {
        let zero = Coefficients {
            a: 0.0,
            b: 0.0,
            c: 0.0,
            d: 0.0,
            da: 0.0,
            db: 0.0,
            dc: 0.0,
            dd: 0.0,
        };
        if theta.abs() < 0.5 {
            let x = 2.0 * theta;
            Coefficients {
                a: theta,
                b: theta * h(x),
                da: 1.0,
                db: h(x) + x * dh(x),
                ..zero
            }
        } else if theta >= 0.0 {
            Coefficients {
                c: theta,
                dc: 1.0,
                ..zero
            }
        } else {
            Coefficients {
                d: theta,
                dd: 1.0,
                ..zero
            }
        }
    }
}

impl LnNColumn {
    /// Combine's `logKappaForX` at `theta` for the `i`-th cell of this nuisance: the exponent f(theta) it adds to
    /// the cell's yield, and df/dtheta.
    pub fn log_kappa(&self, i: usize, theta: f64) -> (f64, f64) {
        let k = Coefficients::at(theta);
        let f = self.avg[i] * k.a
            + self.halfdiff[i] * k.b
            + self.log_hi[i] * k.c
            + self.log_lo[i] * k.d;
        let df = self.avg[i] * k.da
            + self.halfdiff[i] * k.db
            + self.log_hi[i] * k.dc
            + self.log_lo[i] * k.dd;
        (f, df)
    }
}

/// Sample a bifurcated Gaussian with mode `mode`, left width `sigma_left` (`x < mode`),
/// and right width `sigma_right` (`x >= mode`).
///
/// Matches ROOT/Combine's `RooBifurGauss` density:
/// `p(x) ∝ exp(-(x - mode)^2 / (2 sigma_left^2))` for `x < mode`,
/// `p(x) ∝ exp(-(x - mode)^2 / (2 sigma_right^2))` for `x >= mode`,
/// which places probability mass `sigma_left / (sigma_left + sigma_right)` below `mode`
/// and `sigma_right / (sigma_left + sigma_right)` above `mode`.
pub fn sample_bifur_gauss(
    mode: f64,
    sigma_left: f64,
    sigma_right: f64,
    rng: &mut crate::fit::Rng,
) -> f64 {
    if (sigma_left - sigma_right).abs() <= 1e-12 * sigma_left.max(sigma_right).max(1.0) {
        return rng.normal(mode, sigma_right);
    }
    let p_left = sigma_left / (sigma_left + sigma_right);
    let z = rng.normal(0.0, 1.0).abs();
    if rng.uniform() < p_left {
        mode - sigma_left * z
    } else {
        mode + sigma_right * z
    }
}

/// A Gaussian (or asymmetric bifurcated Gaussian) constraint on parameter `index`:
/// mean, sigma below the mean, sigma above.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Constraint {
    /// The constrained parameter (index into `Model::names`).
    pub index: usize,
    /// Mean of the Gaussian.
    pub mean: f64,
    /// Its width below the mean.
    pub sigma_down: f64,
    /// Its width above the mean.
    pub sigma_up: f64,
}

impl Constraint {
    /// Whether this constraint has unequal downward and upward widths (asymmetric `param` / `RooBifurGauss`).
    pub fn is_asymmetric(&self) -> bool {
        (self.sigma_down - self.sigma_up).abs()
            > 1e-12 * self.sigma_down.max(self.sigma_up).max(1.0)
    }

    /// Constraint NLL contribution `0.5 * ((value - gobs) / sigma)^2` and derivative wrt `value`.
    pub fn nll_and_grad(&self, value: f64, gobs: f64) -> (f64, f64) {
        let d = value - gobs;
        let s = if d >= 0.0 {
            self.sigma_up
        } else {
            self.sigma_down
        };
        (0.5 * (d / s).powi(2), d / (s * s))
    }

    /// Draw a parameter value from this constraint PDF centered at global observable `centre`
    /// (left width `sigma_down`, right width `sigma_up`).
    pub fn sample_param(&self, centre: f64, rng: &mut crate::fit::Rng) -> f64 {
        sample_bifur_gauss(centre, self.sigma_down, self.sigma_up, rng)
    }

    /// Draw a frequentist toy global observable given fixed parameter value `param_val`.
    ///
    /// Matches Combine's `RooBifurGauss(n, n_In, sigma_down, sigma_up)` (`ModelTools.py:688-702`):
    /// because the kernel uses `sigma_down` when `n < n_In` (`n_In > n`) and `sigma_up` when
    /// `n >= n_In` (`n_In <= n`), fluctuating `n_In` at fixed `n = param_val` swaps left/right widths!
    pub fn sample_gobs(&self, param_val: f64, rng: &mut crate::fit::Rng) -> f64 {
        sample_bifur_gauss(param_val, self.sigma_up, self.sigma_down, rng)
    }
}

/// How a cell's expected yield is scaled by the physics model (POIs or derived expressions).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum YieldScale {
    /// Unscaled (multiplier `1.0`, e.g. backgrounds in `defaultModel`).
    One,
    /// Multiplied directly by parameter `Model::names[k]` (e.g. `r` for signal in `defaultModel`).
    Param(usize),
    /// Multiplied by `Model::yield_exprs[e]` (arbitrary differentiable formula of model parameters).
    Expr(usize),
}

/// A differentiable expression referenced by [`YieldScale::Expr`].
#[derive(Debug, Clone)]
pub struct YieldExpr {
    pub name: String,
    pub expr: crate::formula::Expr,
    /// Parameter indices into `Model::names` for `@0`, `@1`, ...
    pub args: Vec<usize>,
}

/// A formula-based Gaussian constraint (`<name> constr <formula> <args> <sigma>`),
/// contributing `0.5 * (f(args) / sigma)^2` to the NLL with exact analytic gradient.
#[derive(Debug, Clone)]
pub struct FormulaConstraint {
    pub name: String,
    pub expr: crate::formula::Expr,
    /// Parameter indices into `Model::names` for `@0`, `@1`, ...
    pub args: Vec<usize>,
    /// Gaussian width `sigma > 0`.
    pub sigma: f64,
}

/// Classification of a non-smooth (first- or second-derivative discontinuity) boundary
/// detected near a parameter vector (`PROP-03`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[non_exhaustive]
pub enum KinkKind {
    /// Asymmetric (bifurcated) Gaussian `param` constraint (`sigma_up != sigma_down`) at
    /// `|theta - g_obs| <= tol`, where the curvature jumps between `1/sigma_down^2` and
    /// `1/sigma_up^2`.
    BifurcatedConstraint,
    /// Profiled Barlow–Beeston-lite bin parameter (`GaussianBbLite` or `GammaBbLite`) clamped
    /// at or within `tol` of a finite `bb_bounds` / `bb_range` limit.
    BbClamp,
    /// Zero-count (`n_obs == 0`) `GaussianBbLite` bin pinned at `mu_b == 0` or within `tol`
    /// of the pinning transition `x_pin == x_int`, or `GammaBbLite` `beta_g <= 0` / zero-yield
    /// boundary.
    BbZeroPin,
    /// Clamped sum / floor or piecewise switching boundary (`max`/`min`/`abs`/ternary floor
    /// in yield/formula expressions, `SumClamped` floor, or negative bin-sum clamp at `0.0`).
    SumClampedFloor,
    /// Exotic auxiliary constraint (`trG`, `unif`, `dFD`, `dFD2`, `gmM`) at or within `tol`
    /// of its support boundary or Fermi–Dirac edge.
    ExoticConstraintBoundary,
    /// Non-log vertical-morphing template bin evaluated at or within `tol` of Combine's
    /// `1e-9` positivity clamp floor.
    TemplateClampFloor,
    /// Free (non-constant) model parameter at or within `tol` of a finite lower or upper box bound.
    ActiveBound,
}

/// A single non-smooth kink or active boundary site reported by [`Model::kink_report`] (`PROP-03`).
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct KinkSite {
    /// Classification of the kink or boundary.
    pub kind: KinkKind,
    /// Human-readable identifier of the parameter, bin, constraint, expression, or template cell.
    pub name: String,
    /// Parameter index into `Model::names`, when the kink is tied to a specific model parameter.
    pub param_index: Option<usize>,
    /// Bin index into `Model::bins`, when the kink is tied to a specific bin or template cell.
    pub bin_index: Option<usize>,
    /// Non-negative distance to the kink/boundary (`0.0` when actively clamped, pinned, or exact).
    pub distance: f64,
    /// Human-readable diagnostic explanation of the kink site.
    pub detail: String,
}

/// Merged per-bin MC statistical uncertainty model for `autoMCStats` (`REV-STAT-08`).
///
/// - [`McStatModel::GaussianBbLite`] (default): CMS Combine's exact Gaussian Barlow–Beeston-lite
///   (`CMSHistErrorPropagator`), with additive shift $\mu_b = V_b + T_b x_b$ and Gaussian
///   constraint $\tfrac{1}{2}(x_b - g_b)^2$.
/// - [`McStatModel::GammaBbLite`]: multiplicative Gamma/Poisson Barlow–Beeston-lite with
///   effective MC count $m_b = V_b^2 / T_b^2$, strictly positive expected yield
///   $\mu_b = V_b \beta_b$, and exact Poisson/Gamma constraint
///   $m_b(\beta_b - \beta_{g,b} - \beta_{g,b} \ln(\beta_b / \beta_{g,b}))$ (reducing to
///   $m_b(\beta_b - 1 - \ln \beta_b)$ at $g_b = 0$). Smooth everywhere (no kink at $n_b = 0$
///   or large $T_b / V_b$), converging asymptotically to `GaussianBbLite` as $m_b \to \infty$.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, serde::Serialize, serde::Deserialize)]
pub enum McStatModel {
    #[default]
    GaussianBbLite,
    GammaBbLite,
}

/// Immutable (copy-on-write via [`Arc::make_mut`]) structural core of a [`Model`] (`ARCH-01`).
///
/// Holds all heavy per-cell, per-template, systematic, and formula arrays so cloning a
/// [`Model`] for toys, Asimov datasets, bound changes, channel masks, or MC-stat mode
/// switches copies only lightweight overlay vectors and shares this structure via [`Arc`].
#[derive(Debug, Clone)]
pub struct ModelStructure {
    /// Channel names, as in the card.
    pub bins: Vec<String>,
    /// (bin, process) of each cell, in the order of the rate line.
    pub cells: Vec<(String, String)>,
    /// The bin of each cell (index into `bins`).
    pub cell_bin: Vec<usize>,
    /// The rate line.
    pub rate: Vec<f64>,
    /// Whether each cell is a signal process (scaled by r).
    pub is_signal: Vec<bool>,
    /// Names of the lnN nuisances (the first `n_lnn` parameters).
    pub lnn_names: Vec<String>,
    /// The effects of each lnN nuisance, in the order of `lnn_names`.
    pub lnn: Vec<LnNColumn>,
    /// Names of the rateParams (the next `n_rp` parameters).
    pub rp_names: Vec<String>,
    /// For each cell, the rateParams scaling it (indices into `rp_names`, ascending).
    pub cell_rate_params: Vec<Vec<usize>>,
    /// For each rateParam, the cells it scales (ascending).
    pub rate_param_cells: Vec<Vec<usize>>,
    /// Number of lnN nuisances.
    pub n_lnn: usize,
    /// Number of rateParams.
    pub n_rp: usize,
    /// Relative MC error of each cell (histogram error / content; 0 without one).
    pub rel_err: Vec<f64>,
    /// The card's nuisance groups (name and members, in the order first defined).
    pub groups: Vec<(String, Vec<String>)>,
    /// Templates of channels with histograms; a cell in none has unit shape 1.
    pub templates: Vec<Template>,
    /// Per-process MC-statistics parameters.
    pub cell_stats: Vec<CellStat>,
    /// rateParams defined by formulas.
    pub formulas: Vec<Formula>,
    /// The channel of each bin (differs from `bins` when a channel holds several histogram bins).
    pub channel_of: Vec<String>,
    /// Per-cell physics-model yield multiplier (default `Param(r_idx)` for signal cells and `One` for backgrounds).
    pub cell_yield_scale: Vec<YieldScale>,
    /// Differentiable yield expressions referenced by [`YieldScale::Expr`].
    pub yield_exprs: Vec<YieldExpr>,
    /// Combine's `CMSHistErrorPropagator` name for each bin's merged BB-lite parameter (`prop_bin<channel>_bin<idx>`).
    pub bb_names: Vec<String>,
    /// Formula-based Gaussian constraints (`constr` directives), evaluated as `0.5 * (f(args) / sigma)^2`.
    pub formula_constraints: Vec<FormulaConstraint>,
    /// Compiled exotic auxiliary constraints (`gmM`, `trG`, `unif`, `dFD`, `dFD2`) (`PDF-09`, `ARCH-06`).
    pub exotic_constraints: Vec<crate::exotic_pdfs::ExoticConstraint>,
    /// Optional custom RooFit-style attributes per parameter (parallel to `names`), queried by `--freezeWithAttributes`
    /// in addition to built-in attributes (`group_*`, `flatParam`, `optimizeBounds`, etc.).
    pub param_attributes: Vec<Vec<String>>,
}

/// Lightweight per-dataset and per-fit overlay paired with [`ModelStructure`] to construct a [`Model`].
#[derive(Debug, Clone)]
pub struct ModelOverlay {
    pub n_obs: Vec<f64>,
    pub poi: String,
    pub names: Vec<String>,
    pub initial: Vec<f64>,
    pub bounds: Vec<(f64, f64)>,
    pub constraints: Vec<Constraint>,
    pub poisson: Vec<usize>,
    pub gobs: Vec<f64>,
    pub gobs_bounds: Vec<(f64, f64)>,
    pub bb: Vec<bool>,
    pub bb_range: Option<f64>,
    pub bb_gobs: Vec<f64>,
    pub constant: Vec<usize>,
    pub r_max: Option<f64>,
    pub pois: Vec<usize>,
    pub channel_mask: Vec<bool>,
    pub bb_initial: Vec<f64>,
    pub bb_bounds: Vec<Option<(f64, f64)>>,
    pub bb_frozen: Vec<Option<f64>>,
    pub ignored_constraints: Vec<usize>,
    pub flat_param_prior: bool,
    pub mc_stat_model: McStatModel,
}

/// Lightweight observed-data & global-observable overlay for zero-clone toy/Asimov evaluation (`ARCH-01`).
#[derive(Debug, Clone, PartialEq)]
pub struct DataOverlay {
    /// Observed count of each bin (length `Model::bins.len()`).
    pub n_obs: Vec<f64>,
    /// Global observable of every parameter (length `Model::names.len()`).
    pub gobs: Vec<f64>,
    /// Global observable of each bin's Barlow–Beeston-lite parameter (length `Model::bins.len()`).
    pub bb_gobs: Vec<f64>,
}

/// Lightweight per-fit configuration overlay for a [`Model`] (`ARCH-01`).
#[derive(Debug, Clone, PartialEq)]
pub struct ConfigOverlay {
    /// Parameter `(min, max)` bounds (length `Model::names.len()`).
    pub bounds: Vec<(f64, f64)>,
    /// Constant/frozen parameter indices.
    pub constant: Vec<usize>,
    /// Frozen values for merged Barlow–Beeston-lite bin parameters (length `Model::bins.len()`).
    pub bb_frozen: Vec<Option<f64>>,
    /// Per-bin channel mask flags (length `Model::bins.len()`).
    pub channel_mask: Vec<bool>,
    /// Merged per-bin MC-statistics statistical model.
    pub mc_stat_model: McStatModel,
}

/// The likelihood of one datacard.
///
/// Heavy structural arrays live in `structure: Arc<ModelStructure>` and are accessible read-only
/// through `Deref` and [`Model::structure`] (and explicitly copy-on-write via
/// [`Model::structure_mut`]), while per-toy data and per-fit configuration overlays live directly
/// on `Model` (`ARCH-01`, `REV-42`).
#[derive(Debug, Clone)]
pub struct Model {
    /// Shared structural core (cells, templates, systematics, formulas).
    pub(crate) structure: Arc<ModelStructure>,
    /// Derived signature-group cache for `ModelStructure::lnn` (`PROP-02`), shared via `Arc`
    /// for O(1) model clones and invalidated automatically on [`Model::structure_mut`].
    pub(crate) lnn_groups: Option<Arc<LnnGroups>>,
    /// Observed count of each bin.
    pub n_obs: Vec<f64>,
    /// The parameter of interest's name (`r`), always the last parameter.
    pub poi: String,
    /// All parameter names: lnN nuisances, rateParams, then the POI.
    pub names: Vec<String>,
    /// Starting values: 0 for nuisances, each rateParam's initial value, r = 1.
    pub initial: Vec<f64>,
    /// (min, max) of each parameter; infinite where unbounded. r is kept >= 0, as in Combine.
    pub bounds: Vec<(f64, f64)>,
    /// Gaussian constraints: every lnN nuisance (0, 1), then the param lines (on any parameter).
    pub constraints: Vec<Constraint>,
    /// Parameters with a Poisson constraint (gmN, per-process MC statistics): In = gobs, as Combine's noRounding Poisson.
    pub poisson: Vec<usize>,
    /// The global observable of every parameter (the centre of its constraint; 0 for unconstrained ones).
    pub gobs: Vec<f64>,
    /// The range of every parameter's global observable: none as a model is built; `with_combine_ranges` sets
    /// Combine's. An observable moved to a fitted value stays in it, and one drawn for a toy is drawn within it.
    pub gobs_bounds: Vec<(f64, f64)>,
    /// Bins with a Barlow-Beeston-lite parameter.
    pub bb: Vec<bool>,
    /// The range of every bin's parameter, -top to top: `None` for no range, which is what the fits of
    /// FitDiagnostics and MultiDimFit have in Combine; `with_combine_ranges` sets Combine's 7.
    pub bb_range: Option<f64>,
    /// The global observable of each bin's Barlow-Beeston-lite parameter (0 for real data).
    pub bb_gobs: Vec<f64>,
    /// The parameters no fit moves: those the card holds constant (an `extArg` with `[const]`) and those nothing
    /// depends on (an `extArg` no formula uses, a `rateParam` none of whose bins has its process), which are no
    /// parameters of Combine's likelihood. Every fit holds them at their initial values, and no draw moves them.
    pub constant: Vec<usize>,
    /// The top of the range a `param` line on `r` gives the signal strength: `hep-combine combine` keeps r below it in
    /// its fits, as Combine does (limits and significance widen r's range, there as here). `None` without the line.
    pub r_max: Option<f64>,
    /// Indices of the parameters of interest into `names` (default `[r_idx]`; `poi` stays synced with `names[pois[0]]`).
    pub pois: Vec<usize>,
    /// Channel mask per expanded bin: when `true`, skips the bin's data Poisson NLL/gradient contribution while
    /// keeping constraints and yields active (`--channel-masks` / `mask_<ch>=1`).
    pub channel_mask: Vec<bool>,
    /// Initial / post-fit value for each bin's merged BB-lite parameter (default `0.0`; used when freezing a BB bin).
    pub bb_initial: Vec<f64>,
    /// Optional per-bin range override for merged BB-lite parameters (from `--setParameterRanges`); falls back to `bb_range`.
    pub bb_bounds: Vec<Option<(f64, f64)>>,
    /// Frozen value for each bin's merged BB-lite parameter: when `Some(val)`, bypasses analytic quadratic profiling
    /// and holds the BB shift at `val` (`CMSHistErrorPropagator.cc:234`).
    pub bb_frozen: Vec<Option<f64>>,
    /// Parameter indices whose Gaussian or Poisson constraint is ignored (e.g. when promoted to a POI via
    /// `--redefineSignalPOIs`, matching Combine's `ignoreConstraint` attribute).
    pub ignored_constraints: Vec<usize>,
    /// Whether unconstrained bounded parameters (`rateParam`/`extArg`/`flatParam`) receive a uniform prior over their
    /// bounds (`--X-assign-flatParam-prior`).
    pub flat_param_prior: bool,
    /// Merged per-bin `autoMCStats` statistical model (`GaussianBbLite` by default for Combine parity;
    /// `GammaBbLite` for exact multiplicative Gamma/Poisson Barlow–Beeston, `REV-STAT-08`).
    pub mc_stat_model: McStatModel,
}

impl Deref for Model {
    type Target = ModelStructure;

    #[inline]
    fn deref(&self) -> &Self::Target {
        &self.structure
    }
}

/// How a template's bins relate to its rate: Combine's binned evaluation paths.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TemplateMode {
    /// Plain channels (`FastVerticalInterpHistPdf2`): morph the unit-normalised density, crop at 1e-9, renormalise.
    Density,
    /// Channels with autoMCStats `hist-mode=1` (`CMSHistFunc`): morph in events (Up/Down scaled to nominal integral,
    /// norm factored into `AsymPow`), crop at 1e-9, no renormalisation for additive morphing.
    Events,
    /// Channels with autoMCStats `hist-mode=2` (`CMSHistFunc` unnormalized): Up/Down templates carry their own
    /// normalization directly (no `AsymPow` extra norm), cropped at 1e-9, never renormalised.
    Unnormalized,
}

/// One shape systematic of a template.
#[derive(Debug, Clone)]
pub struct Morph {
    pub name: String,
    /// Index of its nuisance (resolved by `Model::build`).
    pub param: usize,
    pub scale: f64,
    /// The range of the smooth interpolation.
    pub region: f64,
    /// hi - lo and hi + lo per bin.
    pub diff: Vec<f64>,
    pub sum: Vec<f64>,
}

/// The bins of one (channel, process), with its shape systematics.
#[derive(Debug, Clone)]
pub struct Template {
    pub cells: Vec<usize>,
    pub h0: Vec<f64>,
    pub morphs: Vec<Morph>,
    pub mode: TemplateMode,
    /// `shapeN`: morph in log space.
    pub log: bool,
    /// The nominal integral.
    pub integral: f64,
    /// MC error per bin in the units of the coefficient.
    pub err: Vec<f64>,
}

/// Compact forward state of a [`Template`] in generic scalar `S` (`f64` or [`Dual`]),
/// cached so all `M` shape-morph gradients/HVPs run in a single $O(M B)$ reverse pass (`ARCH-02`).
#[derive(Debug, Clone)]
pub(crate) struct TemplateForwardState<S> {
    /// Unit shape per bin `f_b` (length `B`).
    pub f: Vec<S>,
    /// Local derivative `dv_b / d(h_raw_b)` per bin (length `B`).
    pub dh_dhraw: Vec<S>,
    /// Effective smooth weight `s_k + x_k * ds_k` per morph `k` (length `M`), evaluated in `S`.
    pub morph_s_eff: Vec<S>,
    /// Normalization denominator (`sum_b v_b` when `renormalise`, else `self.integral`).
    pub denom: S,
    /// Whether `f` is renormalized by `sum_b v_b`.
    pub renormalise: bool,
}

impl<S: YieldScalar> Default for TemplateForwardState<S> {
    fn default() -> Self {
        Self {
            f: Vec::new(),
            dh_dhraw: Vec::new(),
            morph_s_eff: Vec::new(),
            denom: S::ONE,
            renormalise: false,
        }
    }
}

impl Template {
    /// The unit shape f per bin (ν = coefficient x f) at `params`, and with `seed` = Some(morph) its derivative in
    /// that morph's nuisance.
    pub fn shape(&self, params: &[f64], seed: Option<usize>) -> (Vec<f64>, Vec<f64>) {
        let n = self.h0.len();
        let mut h = vec![0.0; n];
        let mut dh = vec![0.0; n];
        // the sum of the morphs' terms, in events (or log events)
        for (k, m) in self.morphs.iter().enumerate() {
            let x = m.scale * params[m.param];
            let (s, ds) = smooth(x, m.region);
            for b in 0..n {
                h[b] += 0.5 * x * (m.diff[b] + s * m.sum[b]);
                if seed == Some(k) {
                    dh[b] = m.scale * 0.5 * (m.diff[b] + s * m.sum[b] + x * ds * m.sum[b]);
                }
            }
        }
        for b in 0..n {
            if self.log {
                let v = if self.h0[b] > 0.0 {
                    self.h0[b] * h[b].exp()
                } else {
                    0.0
                };
                dh[b] *= v;
                h[b] = v;
            } else {
                h[b] += self.h0[b];
            }
            if !self.log && h[b] < 1e-9 {
                h[b] = 1e-9;
                dh[b] = 0.0;
            }
        }
        let renormalise = self.mode == TemplateMode::Density
            || (self.log && self.mode != TemplateMode::Unnormalized);
        if renormalise {
            let (total, dtotal): (f64, f64) = (h.iter().sum(), dh.iter().sum());
            let f: Vec<f64> = h.iter().map(|v| v / total).collect();
            let df = (0..n).map(|b| (dh[b] - f[b] * dtotal) / total).collect();
            (f, df)
        } else {
            let i = self.integral;
            (
                h.iter().map(|v| v / i).collect(),
                dh.iter().map(|v| v / i).collect(),
            )
        }
    }

    /// Evaluate the unit shape per bin in generic scalar `S` directly into `out[c]` using
    /// caller-provided scratch buffer `buf` (zero allocation on reuse).
    pub(crate) fn eval_shape_scalar_into<S: YieldScalar>(
        &self,
        params: &[S],
        out: &mut [S],
        buf: &mut Vec<S>,
    ) {
        let n = self.h0.len();
        buf.clear();
        buf.resize(n, S::ZERO);
        for m in &self.morphs {
            let x = params[m.param].scale_f64(m.scale);
            let (s, _) = x.smooth_and_eff(m.region);
            let half_x = x.scale_f64(0.5);
            let half_x_s = half_x * s;
            for ((hb, &d_b), &s_b) in buf.iter_mut().zip(&m.diff).zip(&m.sum) {
                *hb += half_x.scale_f64(d_b) + half_x_s.scale_f64(s_b);
            }
        }
        if self.log {
            for (hb, &h0b) in buf.iter_mut().zip(&self.h0) {
                *hb = if h0b > 0.0 {
                    hb.exp().scale_f64(h0b)
                } else {
                    S::ZERO
                };
            }
        } else {
            for (hb, &h0b) in buf.iter_mut().zip(&self.h0) {
                let v = *hb + S::from_f64(h0b);
                *hb = if v.primal() < 1e-9 {
                    S::from_f64(1e-9)
                } else {
                    v
                };
            }
        }
        let renormalise = self.mode == TemplateMode::Density
            || (self.log && self.mode != TemplateMode::Unnormalized);
        let denom = if renormalise {
            buf.iter().copied().fold(S::ZERO, |a, b| a + b)
        } else {
            S::from_f64(self.integral)
        };
        for (&c, &hb) in self.cells.iter().zip(buf.iter()) {
            out[c] = hb / denom;
        }
    }

    /// Single $O(M B)$ generic-scalar forward pass writing unit shapes into `out[c]` and
    /// populating `state` for either reverse-mode adjoints (`model.rs` / `krylov.rs`) or
    /// sparse forward Jacobians (`hessian_diag` / `global_impacts` / `diagnostics`).
    pub(crate) fn forward_scalar_into<S: YieldScalar>(
        &self,
        params: &[S],
        out: &mut [S],
        state: &mut TemplateForwardState<S>,
    ) {
        let n = self.h0.len();
        state.f.clear();
        state.f.resize(n, S::ZERO);
        state.morph_s_eff.clear();
        state.morph_s_eff.reserve(self.morphs.len());
        for m in &self.morphs {
            let x = params[m.param].scale_f64(m.scale);
            let (s, s_eff) = x.smooth_and_eff(m.region);
            state.morph_s_eff.push(s_eff);
            let half_x = x.scale_f64(0.5);
            let half_x_s = half_x * s;
            for ((hb, &d_b), &s_b) in state.f.iter_mut().zip(&m.diff).zip(&m.sum) {
                *hb += half_x.scale_f64(d_b) + half_x_s.scale_f64(s_b);
            }
        }
        state.dh_dhraw.clear();
        state.dh_dhraw.reserve(n);
        if self.log {
            for (hb, &h0b) in state.f.iter_mut().zip(&self.h0) {
                if h0b > 0.0 {
                    let v = hb.exp().scale_f64(h0b);
                    *hb = v;
                    state.dh_dhraw.push(v);
                } else {
                    *hb = S::ZERO;
                    state.dh_dhraw.push(S::ZERO);
                }
            }
        } else {
            for (hb, &h0b) in state.f.iter_mut().zip(&self.h0) {
                let v = *hb + S::from_f64(h0b);
                if v.primal() < 1e-9 {
                    *hb = S::from_f64(1e-9);
                    state.dh_dhraw.push(S::ZERO);
                } else {
                    *hb = v;
                    state.dh_dhraw.push(S::ONE);
                }
            }
        }
        let renormalise = self.mode == TemplateMode::Density
            || (self.log && self.mode != TemplateMode::Unnormalized);
        let denom = if renormalise {
            state.f.iter().copied().fold(S::ZERO, |a, b| a + b)
        } else {
            S::from_f64(self.integral)
        };
        for (&c, hb) in self.cells.iter().zip(state.f.iter_mut()) {
            let fb = *hb / denom;
            *hb = fb;
            out[c] = fb;
        }
        state.denom = denom;
        state.renormalise = renormalise;
    }
}

/// A per-process MC-statistics parameter (autoMCStats below its threshold).
#[derive(Debug, Clone, Copy)]
pub struct CellStat {
    pub param: usize,
    pub cell: usize,
    /// `Some(n)`: Poisson, the yield scales by param / n. `None`: Gaussian, shift param x error.
    pub poisson: Option<f64>,
}

/// A rateParam that is a formula.
#[derive(Debug, Clone)]
pub struct Formula {
    pub name: String,
    pub expr: crate::formula::Expr,
    pub args: Vec<usize>,
    pub cells: Vec<usize>,
}

/// MC statistical content and error of each cell, in the order of `Datacard::cells` (`(0, 0)` for cells without a
/// histogram), from `shapes::read_cells`.
pub type McErrors = Vec<(f64, f64)>;

impl Model {
    /// Whether parameter `k` is a flat nuisance: an `lnU` or `shapeU` line, a nuisance without a constraint, which
    /// Combine keeps in [-1, 1] with a uniform density.
    pub fn is_flat(&self, k: usize) -> bool {
        k < self.n_lnn && !self.constraints.iter().any(|c| c.index == k)
    }

    /// Whether parameter `k` is a nuisance with a Gaussian constraint that Combine makes in a range and frees from it
    /// in the fits of FitDiagnostics and MultiDimFit: an lnN or shape line, or a process's Gaussian MC-statistics
    /// parameter. (A `param` line's parameter keeps its range everywhere.)
    pub fn is_gaussian_nuisance(&self, k: usize) -> bool {
        (k < self.n_lnn && !self.is_flat(k))
            || self
                .cell_stats
                .iter()
                .any(|s| s.param == k && s.poisson.is_none())
    }

    /// The model with the ranges Combine makes the Gaussian nuisances in: -4 to 4 for a `shape` line, -7 to 7 for an
    /// lnN line, the other shape kinds and the Gaussian MC-statistics parameters, those of the bins included
    /// (`ModelTools.py`, `ShapeTools.py`, `CMSHistErrorPropagator`). Combine's limits, significance and goodness of
    /// fit keep them, and Combine makes its Asimov datasets and toys with them; the fits of FitDiagnostics and
    /// MultiDimFit take them away (`FitterAlgoBase::optimizeBounds`), and a model has none as it is built. A fit
    /// differs between the two only where it would pull a nuisance past its range. The global observables get
    /// Combine's ranges too: the nuisance's own for a Gaussian one and for a `param` line, and for a Poisson
    /// constraint the counts whose probability is above 1e-12 (a gmN line) or above that of 7 standard deviations (a
    /// process's MC statistics). `card` is the card the model was built from.
    pub fn with_combine_ranges(&self, card: &Datacard) -> Model {
        let mut m = self.clone();
        for k in 0..m.names.len() {
            if m.is_gaussian_nuisance(k) {
                // the first line of a name makes the variable: `shape` there is -4 to 4, anything else -7 to 7,
                // whatever a later line of the name is
                let first = card
                    .systematics
                    .iter()
                    .position(|s| *s == m.names[k])
                    .map(|i| card.first_kinds[i].as_str());
                let top = if first == Some("shape") { 4.0 } else { 7.0 };
                m.bounds[k] = (-top, top);
                m.gobs_bounds[k] = (-top, top);
            } else if m.constraints.iter().any(|c| c.index == k) {
                m.gobs_bounds[k] = m.bounds[k];
            }
        }
        for g in &card.gammas {
            if let Some(k) = m.names.iter().position(|n| *n == g.name) {
                m.gobs_bounds[k] =
                    crate::root_math::poisson_observable_range(g.n, crate::root_math::GMN_TAIL);
            }
        }
        for s in &m.structure.cell_stats {
            if let Some(n) = s.poisson {
                m.gobs_bounds[s.param] =
                    crate::root_math::poisson_observable_range(n, crate::root_math::MC_STAT_TAIL);
            }
        }
        m.bb_range = Some(7.0);
        m
    }

    /// Construct a [`Model`] directly from its immutable [`ModelStructure`] and lightweight
    /// [`ModelOverlay`] (`ARCH-01`).
    pub fn from_parts(structure: ModelStructure, overlay: ModelOverlay) -> Model {
        let lnn_groups = LnnGroups::build(&structure).map(Arc::new);
        Model {
            structure: Arc::new(structure),
            lnn_groups,
            n_obs: overlay.n_obs,
            poi: overlay.poi,
            names: overlay.names,
            initial: overlay.initial,
            bounds: overlay.bounds,
            constraints: overlay.constraints,
            poisson: overlay.poisson,
            gobs: overlay.gobs,
            gobs_bounds: overlay.gobs_bounds,
            bb: overlay.bb,
            bb_range: overlay.bb_range,
            bb_gobs: overlay.bb_gobs,
            constant: overlay.constant,
            r_max: overlay.r_max,
            pois: overlay.pois,
            channel_mask: overlay.channel_mask,
            bb_initial: overlay.bb_initial,
            bb_bounds: overlay.bb_bounds,
            bb_frozen: overlay.bb_frozen,
            ignored_constraints: overlay.ignored_constraints,
            flat_param_prior: overlay.flat_param_prior,
            mc_stat_model: overlay.mc_stat_model,
        }
    }

    /// Read-only view of this model's structural core (`ARCH-01`, `REV-42`).
    #[inline]
    pub fn structure(&self) -> &ModelStructure {
        &self.structure
    }

    /// Mutable access to this model's structural core via copy-on-write ([`Arc::make_mut`]).
    ///
    /// Detaches from any other [`Model`] clones sharing the same [`ModelStructure`] before mutating
    /// and automatically invalidates the derived `lnn_groups` cache (`PROP-02`) so stale caches are
    /// impossible. Call [`Model::rebuild_lnn_groups`] after finishing structural edits if desired.
    #[inline]
    pub fn structure_mut(&mut self) -> &mut ModelStructure {
        self.lnn_groups = None;
        Arc::make_mut(&mut self.structure)
    }

    /// Read-only view of the derived `lnN` signature-group compression cache, if enabled (`PROP-02`).
    #[inline]
    pub fn lnn_groups(&self) -> Option<&LnnGroups> {
        self.lnn_groups.as_deref()
    }

    /// Rebuild the derived `lnN` signature-group compression cache from `self.structure` (`PROP-02`).
    pub fn rebuild_lnn_groups(&mut self) {
        self.lnn_groups = LnnGroups::build(&self.structure).map(Arc::new);
    }

    /// Whether `self` and `other` share the exact same underlying `Arc<ModelStructure>` allocation.
    #[inline]
    pub fn shares_structure(&self, other: &Model) -> bool {
        Arc::ptr_eq(&self.structure, &other.structure)
    }

    /// Build the model of `card`. `mc_errors` is needed when the card has `autoMCStats`.
    pub fn new(card: &Datacard, mc_errors: Option<&McErrors>) -> EngineResult<Model> {
        Self::build(card, mc_errors, None)
    }

    /// `new`, for a card made by `shapes::expand`.
    pub fn build(
        card: &Datacard,
        mc_errors: Option<&McErrors>,
        expanded: Option<crate::shapes::Expanded>,
    ) -> EngineResult<Model> {
        let bins = card.bins.clone();
        let cells = card.cells.clone();
        let cell_bin: Vec<usize> = cells
            .iter()
            .map(|(b, _)| {
                bins.iter().position(|x| x == b).ok_or_else(|| {
                    EngineError::invalid_argument("", format!("cell references unknown bin '{b}'"))
                })
            })
            .collect::<EngineResult<Vec<_>>>()?;
        let mut rate = card.rates.clone();
        for g in &card.gammas {
            for &(c, alpha) in &g.alphas {
                rate[c] = alpha;
            }
        }
        let is_signal: Vec<bool> = cells
            .iter()
            .map(|(_, p)| card.signals.contains(p))
            .collect();
        let n_obs = card.observation.clone();

        // lnN effects as a list of (cell, nuisance, log kappa_up, -log kappa_down)
        let lnn_names: Vec<String> = card.lognormals.iter().map(|l| l.name.clone()).collect();
        let mut lnn = Vec::new();
        for ln in &card.lognormals {
            let mut column = LnNColumn::default();
            for e in &ln.effects {
                let (log_hi, log_lo) = (e.kappa_up.ln(), -e.kappa_down.ln());
                column.cells.push(e.cell as u32);
                column.log_hi.push(log_hi);
                column.log_lo.push(log_lo);
                column.avg.push(0.5 * (log_hi + log_lo));
                column.halfdiff.push(0.5 * (log_hi - log_lo));
            }
            lnn.push(column);
        }

        // One name is one variable in Combine, made by the first of its lines that Combine comes to: the systematics
        // and the param lines in the card's order (doNuisances), then the extArgs, then the rateParams with a number,
        // then the formulas (ModelTools.py), each leaving alone what is made already. What that gives for a
        // systematic of the rate table that is also a parameter depends on the order of the two lines, and is not
        // what either says: refused.
        let systematic =
            |name: &String| lnn_names.contains(name) || card.gammas.iter().any(|g| g.name == *name);
        let scaling = card
            .rate_params
            .iter()
            .map(|r| &r.name)
            .chain(card.ext_args.iter().map(|(n, ..)| n))
            .chain(card.formulas.iter().map(|f| &f.name));
        for name in scaling {
            if systematic(name) || name == "r" {
                let what = if name == "r" {
                    "the signal strength"
                } else {
                    "a systematic of the rate table"
                };
                return Err(EngineError::invalid_argument(
                    "",
                    format!("{name} is {what} and a rateParam or an extArg: one name is one variable in Combine"),
                ));
            }
        }
        if let Some(p) = card.params.iter().find(|p| systematic(&p.name)) {
            return Err(EngineError::invalid_argument(
                "",
                format!(
                    "{} is a systematic of the rate table and a param line: Combine keeps the constraint of whichever line comes first",
                    p.name
                ),
            ));
        }

        // rateParams: which cells each one scales
        // an extArg or gmN is a rateParam-like factor; gmN starts at N + 1 with a Poisson constraint
        let mut rate_params = card.rate_params.clone();
        for g in &card.gammas {
            rate_params.push(crate::datacard::RateParam {
                name: g.name.clone(),
                targets: Vec::new(),
                initial: g.n + 1.0,
                bounds: Some(crate::root_math::gamma_parameter_range(g.n)),
            });
        }
        // An extArg is made before the rateParam lines are read: its value and range are the parameter's, and a
        // rateParam line of its name only tells what it scales. A value outside the range is moved to its nearer end
        // (RooFit does that to the variable Combine makes, without a word).
        for (name, value, range) in &card.ext_args {
            let value = range.map_or(*value, |(lo, hi)| value.clamp(lo, hi));
            match rate_params.iter_mut().find(|r| r.name == *name) {
                Some(r) => (r.initial, r.bounds) = (value, *range),
                None => rate_params.push(crate::datacard::RateParam {
                    name: name.clone(),
                    targets: Vec::new(),
                    initial: value,
                    bounds: *range,
                }),
            }
        }
        // A param line makes its parameter before either: it starts at the mean, in the line's own range or 4 sigma
        // either side of the mean, whatever an extArg or a rateParam line of its name says. A parameter named by a
        // param line alone can be the argument of a formula. On the signal strength a param line is its constraint
        // and nothing else here (Combine also starts r at the mean and gives it the line's range).
        for p in card.params.iter().filter(|p| p.name != "r") {
            match rate_params.iter_mut().find(|r| r.name == p.name) {
                Some(r) => (r.initial, r.bounds) = (p.mean, Some(p.bounds())),
                None => rate_params.push(crate::datacard::RateParam {
                    name: p.name.clone(),
                    targets: Vec::new(),
                    initial: p.mean,
                    bounds: Some(p.bounds()),
                }),
            }
        }
        // A formula of the name of a parameter is not made: the parameter scales the cells the formula's lines name.
        for f in &card.formulas {
            if let Some(r) = rate_params.iter_mut().find(|r| r.name == f.name) {
                r.targets.extend(f.targets.iter().cloned());
            }
        }
        let rp_names: Vec<String> = rate_params.iter().map(|rp| rp.name.clone()).collect();
        let mut cell_rate_params = vec![Vec::new(); cells.len()];
        let mut rate_param_cells = vec![Vec::new(); rp_names.len()];
        let channel_of: Vec<String> = expanded
            .as_ref()
            .map(|e| e.channel_of.clone())
            .unwrap_or_else(|| bins.clone());
        let bin_index: std::collections::HashMap<&str, usize> = bins
            .iter()
            .enumerate()
            .map(|(j, b)| (b.as_str(), j))
            .collect();
        let channel = |b: &String| -> String {
            bin_index
                .get(b.as_str())
                .map_or(b.clone(), |&j| channel_of[j].clone())
        };
        for g in &card.gammas {
            let j = rp_names.iter().position(|n| *n == g.name).ok_or_else(|| {
                EngineError::internal(format!("gmN {}: internal parameter lookup failed", g.name))
            })?;
            for &(c, _) in &g.alphas {
                cell_rate_params[c].push(j);
                rate_param_cells[j].push(c);
            }
        }
        // exact (channel, process) targets through a table: large cards have thousands of them
        let mut by_cell: std::collections::HashMap<(String, &str), Vec<usize>> =
            std::collections::HashMap::new();
        for (i, (b, p)) in cells.iter().enumerate() {
            by_cell.entry((channel(b), p.as_str())).or_default().push(i);
        }
        // Combine multiplies a rate by a parameter once for every line of the parameter that names the cell: a cell
        // named twice would be scaled by the square, which no card means. Refused.
        let twice = |name: &str, cell: usize| {
            format!(
                "rateParam {name}: two of its lines name {}/{}; Combine multiplies the rate by it once for each",
                channel(&cells[cell].0),
                cells[cell].1
            )
        };
        for (j, rp) in rate_params.iter().enumerate() {
            let mut hit: Vec<usize> = Vec::new();
            for (bpat, ppat) in &rp.targets {
                // patterns only with a `*` in one of the two, as the card is read
                if bpat.contains('*') || ppat.contains('*') {
                    for (i, (b, p)) in cells.iter().enumerate() {
                        if matches(bpat, &channel(b)) && matches(ppat, p) {
                            hit.push(i);
                        }
                    }
                } else if let Some(list) = by_cell.get(&(bpat.clone(), ppat.as_str())) {
                    hit.extend(list);
                }
            }
            hit.sort_unstable();
            if let Some(pair) = hit.windows(2).find(|pair| pair[0] == pair[1]) {
                return Err(EngineError::invalid_argument("", twice(&rp.name, pair[0])));
            }
            for i in hit {
                cell_rate_params[i].push(j);
                rate_param_cells[j].push(i);
            }
        }

        let poi = "r".to_string();
        let n_lnn = lnn_names.len();
        let n_rp = rp_names.len();
        let mut names = lnn_names.clone();
        names.extend(rp_names.iter().cloned());
        names.push(poi.clone());
        if let Some((_, name)) = names
            .iter()
            .enumerate()
            .find(|(k, name)| names[..*k].contains(name))
        {
            return Err(EngineError::invalid_argument(
                "",
                format!("{name}: two parameters of the model have this name"),
            ));
        }
        // an extArg with [const] is constant, unless a param line made the parameter: Combine does not look at the
        // extArg line then
        let made_by_param = |name: &String| card.params.iter().any(|p| p.name == *name);
        let mut constant: Vec<usize> = card
            .constants
            .iter()
            .filter(|name| !made_by_param(name))
            .filter_map(|name| names.iter().position(|n| n == name))
            .collect();
        let mut initial = vec![0.0; n_lnn];
        initial.extend(rate_params.iter().map(|rp| rp.initial));
        initial.push(1.0);
        let unbounded = (f64::NEG_INFINITY, f64::INFINITY);
        let mut bounds: Vec<(f64, f64)> = card
            .lognormals
            .iter()
            .map(|l| if l.flat { (-1.0, 1.0) } else { unbounded })
            .collect();
        bounds.extend(rate_params.iter().map(|rp| rp.bounds.unwrap_or(unbounded)));
        bounds.push((0.0, f64::INFINITY)); // r >= 0, as in Combine (its default range is [0, 20], widened as needed)

        // Gaussian constraints: every lnN nuisance (0, 1), plus param lines (on any parameter)
        let mut constraints: Vec<Constraint> = (0..n_lnn)
            .filter(|&k| !card.lognormals[k].flat)
            .map(|k| Constraint {
                index: k,
                mean: 0.0,
                sigma_down: 1.0,
                sigma_up: 1.0,
            })
            .collect();
        for p in &card.params {
            let Some(index) = names.iter().position(|n| *n == p.name) else {
                return Err(EngineError::invalid_argument(
                    "",
                    format!("param {}: no such parameter in the model", p.name),
                ));
            };
            let c = Constraint {
                index,
                mean: p.mean,
                sigma_down: p.sigma_down,
                sigma_up: p.sigma_up,
            };
            match constraints.iter_mut().find(|c| c.index == index) {
                Some(existing) => *existing = c,
                None => constraints.push(c),
            }
        }

        // global observables: the centre of each constraint; an Asimov dataset made after a fit moves them
        let mut gobs = vec![0.0; names.len()];
        for c in &constraints {
            gobs[c.index] = c.mean;
        }

        let mut poisson = Vec::new();
        for g in &card.gammas {
            let j = names.iter().position(|n| *n == g.name).ok_or_else(|| {
                EngineError::internal(format!("gmN {}: internal parameter lookup failed", g.name))
            })?;
            gobs[j] = g.n;
            poisson.push(j);
        }
        let mut formulas = Vec::new();
        for f in card.formulas.iter().filter(|f| !rp_names.contains(&f.name)) {
            let mut args = Vec::new();
            for a in &f.args {
                let Some(k) = names.iter().position(|n| n == a) else {
                    return Err(EngineError::invalid_argument(
                        "",
                        format!("rateParam {}: {a} is not a parameter of the model", f.name),
                    ));
                };
                args.push(k);
            }
            let mut cells_of = Vec::new();
            for (i, (b, p)) in cells.iter().enumerate() {
                let b = channel(b);
                match f
                    .targets
                    .iter()
                    .filter(|(bp, pp)| matches(bp, &b) && matches(pp, p))
                    .count()
                {
                    0 => {}
                    1 => cells_of.push(i),
                    _ => return Err(EngineError::invalid_argument("", twice(&f.name, i))),
                }
            }
            formulas.push(Formula {
                name: f.name.clone(),
                expr: f.expr.clone(),
                args,
                cells: cells_of,
            });
        }
        let exotic_systs = card.exotic_systematics();
        // A parameter nothing depends on (an extArg no formula uses, a rateParam none of whose bins has its process)
        // is not a parameter of Combine's likelihood, and no fit of it moves it. Here it would be a flat direction of
        // every fit: it is held as a constant is.
        for (j, cells) in rate_param_cells.iter().enumerate().take(n_rp) {
            let k = n_lnn + j;
            let used = !cells.is_empty()
                || formulas
                    .iter()
                    .any(|f: &Formula| !f.cells.is_empty() && f.args.contains(&k))
                || constraints.iter().any(|c| c.index == k)
                || poisson.contains(&k)
                || exotic_systs.iter().any(|e| e.name == names[k]);
            if !used && !constant.contains(&k) {
                constant.push(k);
            }
        }
        // the top of the range a param line gives r (the reader lets none through that does not start at 0)
        let r_max = card
            .params
            .iter()
            .find(|p| p.name == "r")
            .map(|p| p.bounds().1);
        let mut templates = expanded.map(|e| e.templates).unwrap_or_default();
        for t in &mut templates {
            for m in &mut t.morphs {
                m.param = names.iter().position(|n| *n == m.name).ok_or_else(|| {
                    EngineError::invalid_argument("", "a shape systematic has no parameter")
                })?;
            }
        }

        let n_bins = bins.len();
        let n_cells = cells.len();
        let n_params = names.len();
        let r_idx = n_params - 1;
        let pois = vec![r_idx];
        let cell_yield_scale: Vec<YieldScale> = is_signal
            .iter()
            .map(|&sig| {
                if sig {
                    YieldScale::Param(r_idx)
                } else {
                    YieldScale::One
                }
            })
            .collect();
        let bb_names: Vec<String> = bins
            .iter()
            .zip(&channel_of)
            .map(|(b, ch)| {
                let k = if b == ch {
                    0
                } else {
                    b.rsplit("__b")
                        .next()
                        .and_then(|s| s.parse::<usize>().ok())
                        .unwrap_or(1)
                        .saturating_sub(1)
                };
                format!("prop_bin{ch}_bin{k}")
            })
            .collect();
        let mut model = Model::from_parts(
            ModelStructure {
                templates,
                cell_stats: Vec::new(),
                formulas,
                channel_of,
                bins,
                cells,
                cell_bin,
                rate,
                is_signal,
                lnn_names,
                lnn,
                rp_names,
                cell_rate_params,
                rate_param_cells,
                n_lnn,
                n_rp,
                rel_err: vec![0.0; n_cells],
                groups: card.groups.clone(),
                cell_yield_scale,
                yield_exprs: Vec::new(),
                bb_names,
                formula_constraints: Vec::new(),
                exotic_constraints: Vec::new(),
                param_attributes: vec![Vec::new(); n_params],
            },
            ModelOverlay {
                n_obs,
                poi,
                names,
                initial,
                bounds,
                constraints,
                poisson,
                gobs_bounds: vec![(f64::NEG_INFINITY, f64::INFINITY); gobs.len()],
                gobs,
                bb: vec![false; n_bins],
                bb_gobs: vec![0.0; n_bins],
                bb_range: None,
                constant,
                r_max,
                pois,
                channel_mask: vec![false; n_bins],
                bb_initial: vec![0.0; n_bins],
                bb_bounds: vec![None; n_bins],
                bb_frozen: vec![None; n_bins],
                ignored_constraints: Vec::new(),
                flat_param_prior: false,
                mc_stat_model: McStatModel::GaussianBbLite,
            },
        );
        model.setup_mc_stats(card, mc_errors)?;
        if !card.discretes.is_empty() {
            return Err(EngineError::unsupported(
                "discrete",
                format!(
                    "discrete parameter {:?}: discrete profiling (RooMultiPdf) is not supported yet",
                    card.discretes[0].name
                ),
            ));
        }
        for name in &card.frozen_nuisances {
            if let Some(idx) = model.names.iter().position(|n| n == name) {
                if !model.constant.contains(&idx) {
                    model.constant.push(idx);
                }
            }
        }
        for c in &card.constrs {
            let rewritten = rewrite_named_formula(&c.formula, &c.args);
            let expr = crate::formula::parse(&rewritten).map_err(|e| {
                EngineError::invalid_argument("", format!("constr {}: {e}", c.name))
            })?;
            let mut arg_indices = Vec::with_capacity(c.args.len());
            for a in &c.args {
                let idx = model.names.iter().position(|n| n == a).ok_or_else(|| {
                    EngineError::invalid_argument(
                        "",
                        format!("constr {}: unknown parameter {a}", c.name),
                    )
                })?;
                arg_indices.push(idx);
            }
            model
                .add_formula_constraint(&c.name, expr, arg_indices, c.delta)
                .map_err(|e| EngineError::invalid_argument("", e))?;
        }
        for ex_s in exotic_systs {
            let param_idx = model
                .names
                .iter()
                .position(|n| n == &ex_s.name)
                .ok_or_else(|| {
                    EngineError::internal(format!(
                        "exotic systematic '{}': internal parameter lookup failed",
                        ex_s.name
                    ))
                })?;
            let constraint = match ex_s.kind {
                crate::datacard::ExoticSystKind::GammaMult { delta } => {
                    crate::exotic_pdfs::ExoticConstraint::from_gmm_delta(
                        &ex_s.name, param_idx, delta,
                    )
                    .map_err(|e| EngineError::invalid_argument("", e))?
                }
                crate::datacard::ExoticSystKind::TruncatedGauss { lo, hi } => {
                    crate::exotic_pdfs::ExoticConstraint::TruncatedGauss {
                        name: ex_s.name.clone(),
                        param_idx,
                        mean: 0.0,
                        sigma: 1.0,
                        lo,
                        hi,
                    }
                }
                crate::datacard::ExoticSystKind::Uniform { lo, hi } => {
                    crate::exotic_pdfs::ExoticConstraint::Uniform {
                        name: ex_s.name.clone(),
                        param_idx,
                        lo,
                        hi,
                    }
                }
                crate::datacard::ExoticSystKind::FermiDirac { steepness_k } => {
                    crate::exotic_pdfs::ExoticConstraint::from_combine_dfd(
                        &ex_s.name,
                        param_idx,
                        0.0,
                        steepness_k,
                    )
                    .map_err(|e| EngineError::invalid_argument("", e))?
                }
                crate::datacard::ExoticSystKind::DoubleFermiDirac { steepness_k } => {
                    crate::exotic_pdfs::ExoticConstraint::from_combine_dfd2(
                        &ex_s.name,
                        param_idx,
                        steepness_k,
                    )
                    .map_err(|e| EngineError::invalid_argument("", e))?
                }
            };
            model
                .add_exotic_constraint(constraint)
                .map_err(|e| EngineError::invalid_argument("", e))?;
        }
        Ok(model)
    }

    /// Decide which bins get a Barlow-Beeston-lite parameter, as Combine does at text2workspace time.
    fn setup_mc_stats(
        &mut self,
        card: &Datacard,
        mc_errors: Option<&McErrors>,
    ) -> EngineResult<()> {
        // a card without a shapes line is a counting experiment to Combine, which then makes no MC-statistics
        // parameters whatever the card's autoMCStats lines say
        if card.auto_mc_stats.is_empty() || card.shapes.is_empty() {
            return Ok(());
        }
        // Combine stops at an autoMCStats line on a channel without histograms (`shapes ... FAKE`), whatever its
        // threshold: ShapeTools.py asks the channel's pdf for its observable, and that of such a channel has none
        for (bin, process) in &card.cells {
            let fake = crate::shapes::rule(card, process, bin).is_some_and(|l| l.file == "FAKE");
            if fake && card.auto_mc_stats.iter().any(|a| matches(&a.channel, bin)) {
                return Err(EngineError::invalid_argument(
                    "",
                    format!(
                        "autoMCStats on channel {bin}, which has no histograms (shapes FAKE): Combine stops there. Name the channels that have histograms, one autoMCStats line each"
                    ),
                ));
            }
        }
        let Some(mc_errors) = mc_errors else {
            return Err(EngineError::invalid_argument(
                "",
                "the card has autoMCStats: pass the MC errors (shapes::read_cells)",
            ));
        };
        // The last autoMCStats line matching a bin's channel decides for it (the pattern names the card's channel, not
        // the `<channel>__b<k>` bins a multi-bin template is split into).
        let mut flags: Vec<Option<&AutoMcStats>> = vec![None; self.bins.len()];
        for a in &card.auto_mc_stats {
            for (j, channel) in self.channel_of.iter().enumerate() {
                if matches(&a.channel, channel) {
                    flags[j] = Some(a);
                }
            }
        }
        // Support `hist-mode=2` unnormalized morphing (`ShapeTools.py:969-980, 1103-1106`):
        // Up/Down templates carry their own normalization directly inside the template (linear extrapolation
        // for QuadLinear) instead of splitting out an `AsymPow` lnN factor.
        let mut lnn_mutated = false;
        {
            let st = Arc::make_mut(&mut self.structure);
            for t in &mut st.templates {
                let Some(&first_cell) = t.cells.first() else {
                    continue;
                };
                let bin_j = st.cell_bin[first_cell];
                if flags[bin_j].is_some_and(|a| a.hist_mode == 2) && t.mode == TemplateMode::Events
                {
                    for m in &mut t.morphs {
                        if m.param < st.lnn.len() {
                            let col = &mut st.lnn[m.param];
                            let mut ku = 1.0_f64;
                            let mut kd = 1.0_f64;
                            if let Some(pos) =
                                col.cells.iter().position(|&c| c as usize == first_cell)
                            {
                                lnn_mutated = true;
                                if m.scale != 0.0 {
                                    ku = (col.log_hi[pos] / m.scale).exp();
                                    kd = (-col.log_lo[pos] / m.scale).exp();
                                }
                                // Remove the shape-normalization lnN entries for this template's cells
                                let mut keep = Vec::with_capacity(col.cells.len());
                                for idx in 0..col.cells.len() {
                                    if !t.cells.contains(&(col.cells[idx] as usize)) {
                                        keep.push(idx);
                                    }
                                }
                                col.cells = keep.iter().map(|&idx| col.cells[idx]).collect();
                                col.log_hi = keep.iter().map(|&idx| col.log_hi[idx]).collect();
                                col.log_lo = keep.iter().map(|&idx| col.log_lo[idx]).collect();
                                col.avg = keep.iter().map(|&idx| col.avg[idx]).collect();
                                col.halfdiff = keep.iter().map(|&idx| col.halfdiff[idx]).collect();
                            }
                            if (ku - 1.0).abs() > 1e-12 || (kd - 1.0).abs() > 1e-12 {
                                for b in 0..t.h0.len() {
                                    if t.log {
                                        let hi = 0.5 * (m.sum[b] + m.diff[b]);
                                        let lo = 0.5 * (m.sum[b] - m.diff[b]);
                                        let hi_raw = if t.h0[b] > 0.0 { hi + ku.ln() } else { 0.0 };
                                        let lo_raw = if t.h0[b] > 0.0 { lo + kd.ln() } else { 0.0 };
                                        m.diff[b] = hi_raw - lo_raw;
                                        m.sum[b] = hi_raw + lo_raw;
                                    } else {
                                        let u_norm = t.h0[b] + 0.5 * (m.sum[b] + m.diff[b]);
                                        let d_norm = t.h0[b] + 0.5 * (m.sum[b] - m.diff[b]);
                                        let hi_raw = u_norm * ku - t.h0[b];
                                        let lo_raw = d_norm * kd - t.h0[b];
                                        m.diff[b] = hi_raw - lo_raw;
                                        m.sum[b] = hi_raw + lo_raw;
                                    }
                                }
                            }
                        }
                    }
                    t.mode = TemplateMode::Unnormalized;
                }
            }
            for (i, &(content, error)) in mc_errors.iter().enumerate() {
                st.rel_err[i] = if content > 0.0 { error / content } else { 0.0 };
            }
            // rel_err x coefficient is the bin's error, also for cells of a template (their coefficient is the integral)
            for t in &st.templates {
                for (b, &c) in t.cells.iter().enumerate() {
                    st.rel_err[c] = t.err[b];
                    if matches!(t.mode, TemplateMode::Events | TemplateMode::Unnormalized)
                        && t.integral > 0.0
                    {
                        st.rel_err[c] = mc_errors[c].1 / t.integral;
                    }
                }
            }
        }
        if lnn_mutated {
            self.rebuild_lnn_groups();
        }
        let nu = self.cell_yields(&self.initial); // pre-fit, r = 1, as at text2workspace time
        let coeff = self.cell_coeffs(&self.initial);
        let mut stats: Vec<(usize, Option<f64>)> = Vec::new();
        for (j, flag) in flags.iter().enumerate().take(self.bins.len()) {
            let Some(a) = *flag else { continue };
            // a threshold below 0 turns the channel's parameters off (ShapeTools.py makes them from 0 up)
            if a.threshold < 0.0 {
                continue;
            }
            let (mut sub_sum, mut sub_err2) = (0.0, 0.0);
            for (i, &val) in nu.iter().enumerate() {
                if self.cell_bin[i] == j && (a.include_signal || !self.is_signal[i]) {
                    sub_sum += val;
                    sub_err2 += (self.rel_err[i] * coeff[i]).powi(2);
                }
            }
            let sub_err = sub_err2.sqrt();
            if sub_err <= 0.0 {
                continue;
            }
            if (0.5 + sub_sum * sub_sum / (sub_err * sub_err)).floor() <= a.threshold {
                // per process, for every process including signal; from the template's own content and error
                for (i, &(v, e)) in mc_errors.iter().enumerate().take(nu.len()) {
                    if self.cell_bin[i] != j {
                        continue;
                    }
                    if e <= 0.0 || v < 0.0 || self.rate[i] == 0.0 {
                        continue;
                    }
                    if v > 0.0 && v >= 0.999 * e {
                        let n = (0.5 + v * v / (e * e)).floor();
                        stats.push((i, if n <= a.threshold { Some(n) } else { None }));
                    } else {
                        stats.push((i, None));
                    }
                }
                continue;
            }
            self.bb[j] = true;
        }
        // the new parameters go before the POI, which stays last
        for (i, kind) in stats {
            let st = Arc::make_mut(&mut self.structure);
            let (b, p) = &st.cells[i];
            let param = self.names.len() - 1;
            let channel = st.channel_of[st.cell_bin[i]].clone();
            let k = if b == &channel {
                0
            } else {
                b.rsplit("__b")
                    .next()
                    .and_then(|s| s.parse::<usize>().ok())
                    .unwrap_or(1)
                    .saturating_sub(1)
            };
            self.names
                .insert(param, format!("prop_bin{channel}_bin{k}_{p}"));
            self.initial.insert(param, kind.unwrap_or(0.0));
            self.bounds.insert(
                param,
                kind.map_or(
                    (f64::NEG_INFINITY, f64::INFINITY),
                    crate::root_math::poisson_parameter_range,
                ),
            );
            self.gobs.insert(param, kind.unwrap_or(0.0));
            self.gobs_bounds
                .insert(param, (f64::NEG_INFINITY, f64::INFINITY));
            st.param_attributes.insert(param, Vec::new());
            // Shift all existing parameter indices >= param (specifically the POI and any refs to it)
            for p_idx in &mut self.pois {
                if *p_idx >= param {
                    *p_idx += 1;
                }
            }
            for ys in &mut st.cell_yield_scale {
                if let YieldScale::Param(k_idx) = ys {
                    if *k_idx >= param {
                        *k_idx += 1;
                    }
                }
            }
            for ye in &mut st.yield_exprs {
                for a in &mut ye.args {
                    if *a >= param {
                        *a += 1;
                    }
                }
            }
            for fc in &mut st.formula_constraints {
                for a in &mut fc.args {
                    if *a >= param {
                        *a += 1;
                    }
                }
            }
            for ex in &mut st.exotic_constraints {
                let idx = ex.param_idx_mut();
                if *idx >= param {
                    *idx += 1;
                }
            }
            for ic in &mut self.ignored_constraints {
                if *ic >= param {
                    *ic += 1;
                }
            }
            for c_idx in &mut self.constant {
                if *c_idx >= param {
                    *c_idx += 1;
                }
            }
            for c in &mut self.constraints {
                if c.index >= param {
                    c.index += 1;
                }
            }
            for p_idx in &mut self.poisson {
                if *p_idx >= param {
                    *p_idx += 1;
                }
            }
            for f in &mut st.formulas {
                for a in &mut f.args {
                    if *a >= param {
                        *a += 1;
                    }
                }
            }
            for t in &mut st.templates {
                for m in &mut t.morphs {
                    if m.param >= param {
                        m.param += 1;
                    }
                }
            }
            match kind {
                Some(_) => self.poisson.push(param),
                None => self.constraints.push(Constraint {
                    index: param,
                    mean: 0.0,
                    sigma_down: 1.0,
                    sigma_up: 1.0,
                }),
            }
            st.cell_stats.push(CellStat {
                param,
                cell: i,
                poisson: kind,
            });
        }
        Ok(())
    }

    /// The same model with other observed counts and/or global observables (e.g. an Asimov dataset).
    /// Shares `Arc<ModelStructure>` with `self` (`ARCH-01`).
    pub fn with_data(
        &self,
        n_obs: Option<Vec<f64>>,
        gobs: Option<Vec<f64>>,
        bb_gobs: Option<Vec<f64>>,
    ) -> Model {
        let mut m = self.clone();
        if let Some(n) = n_obs {
            m.n_obs = n;
        }
        if let Some(g) = gobs {
            m.gobs = g;
        }
        if let Some(g) = bb_gobs {
            m.bb_gobs = g;
        }
        m
    }

    /// Snapshot this model's observed counts and global observables into a lightweight [`DataOverlay`].
    pub fn data_overlay(&self) -> DataOverlay {
        DataOverlay {
            n_obs: self.n_obs.clone(),
            gobs: self.gobs.clone(),
            bb_gobs: self.bb_gobs.clone(),
        }
    }

    /// Cheaply clone this model with a new [`DataOverlay`], sharing `Arc<ModelStructure>`.
    pub fn with_data_overlay(&self, data: DataOverlay) -> Model {
        let mut m = self.clone();
        m.n_obs = data.n_obs;
        m.gobs = data.gobs;
        m.bb_gobs = data.bb_gobs;
        m
    }

    /// Snapshot this model's fit configuration into a lightweight [`ConfigOverlay`].
    pub fn config_overlay(&self) -> ConfigOverlay {
        ConfigOverlay {
            bounds: self.bounds.clone(),
            constant: self.constant.clone(),
            bb_frozen: self.bb_frozen.clone(),
            channel_mask: self.channel_mask.clone(),
            mc_stat_model: self.mc_stat_model,
        }
    }

    /// Cheaply clone this model with a new [`ConfigOverlay`], sharing `Arc<ModelStructure>`.
    pub fn with_config_overlay(&self, config: ConfigOverlay) -> Model {
        let mut m = self.clone();
        m.bounds = config.bounds;
        m.constant = config.constant;
        m.bb_frozen = config.bb_frozen;
        m.channel_mask = config.channel_mask;
        m.mc_stat_model = config.mc_stat_model;
        m
    }

    /// Cheaply clone this model with updated per-bin channel masks, sharing `Arc<ModelStructure>`.
    pub fn with_channel_mask(&self, channel_mask: Vec<bool>) -> Model {
        let mut m = self.clone();
        m.channel_mask = channel_mask;
        m
    }

    /// Cheaply clone this model with updated frozen Barlow–Beeston-lite bin values, sharing `Arc<ModelStructure>`.
    pub fn with_bb_frozen(&self, bb_frozen: Vec<Option<f64>>) -> Model {
        let mut m = self.clone();
        m.bb_frozen = bb_frozen;
        m
    }

    /// The expected count of every bin at `params`, with each MC-stat parameter at its best value for the current
    /// data (counts below 0 raised to 0), and those values: (counts, x).
    pub fn expected(&self, params: &[f64]) -> (Vec<f64>, Vec<f64>) {
        let nu_c = self.cell_coeffs(params);
        let nu_b = self.sum_by_bin(self.cell_yields(params).into_iter());
        let (x, t) = self.bb_profile(&nu_c, &nu_b);
        let counts = (0..self.bins.len())
            .map(|j| np_maximum(nu_b[j] + t[j] * x[j], 0.0))
            .collect();
        (counts, x)
    }

    /// The parameter vector with `name` set to `value`.
    pub fn with_value(&self, params: &[f64], name: &str, value: f64) -> EngineResult<Vec<f64>> {
        if params.len() != self.names.len() {
            return Err(EngineError::invalid_argument(
                "",
                format!(
                    "with_value: parameter slice length ({}) does not match model ({})",
                    params.len(),
                    self.names.len()
                ),
            ));
        }
        let idx = self.index(name).ok_or_else(|| {
            EngineError::invalid_argument("", format!("unknown parameter '{name}'"))
        })?;
        let mut p = params.to_vec();
        p[idx] = value;
        Ok(p)
    }

    /// The index of parameter `name`, or `None` if no parameter has that name.
    pub fn index(&self, name: &str) -> Option<usize> {
        self.names.iter().position(|n| n == name)
    }

    /// Index of the primary parameter of interest (`pois[0]`, synced with `self.poi`).
    pub fn primary_poi(&self) -> usize {
        self.pois
            .first()
            .copied()
            .or_else(|| self.index(&self.poi))
            .unwrap_or_else(|| self.names.len().saturating_sub(1))
    }

    /// Clone this model with the primary POI's bounds set to `(lo, hi)`, returning
    /// [`EngineError::InvalidArgument`] on `NaN` or inverted bounds (`lo > hi`).
    /// Shares `Arc<ModelStructure>` with `self`.
    pub fn try_with_poi_bounds(&self, lo: f64, hi: f64) -> EngineResult<Model> {
        if lo.is_nan() || hi.is_nan() || lo > hi {
            return Err(EngineError::invalid_argument(
                "try_with_poi_bounds",
                format!("invalid bounds [{lo}, {hi}]"),
            ));
        }
        let mut m = self.clone();
        let poi_idx = m.primary_poi();
        m.bounds[poi_idx] = (lo, hi);
        Ok(m)
    }

    /// Clone this model with the primary POI's lower bound opened to `-infinity`
    /// (preserving its upper bound), enabling negative best-fit signal strengths.
    pub fn allow_negative_poi(&self) -> Model {
        let mut m = self.clone();
        let poi_idx = m.primary_poi();
        m.bounds[poi_idx].0 = f64::NEG_INFINITY;
        m
    }

    /// Clone this model with its merged MC-statistics likelihood model set to `mode` (`REV-STAT-08`).
    pub fn with_mc_stat_model(&self, mode: McStatModel) -> Self {
        let mut m = self.clone();
        m.mc_stat_model = mode;
        m
    }

    /// Set the `(lo, hi)` bounds of a named POI in `self.pois`.
    pub fn set_poi_bounds(&mut self, name: &str, lo: f64, hi: f64) -> Result<(), String> {
        if lo.is_nan() || hi.is_nan() || lo > hi {
            return Err(format!(
                "set_poi_bounds: invalid bounds [{lo}, {hi}] for '{name}'"
            ));
        }
        let idx = self
            .names
            .iter()
            .position(|n| n == name)
            .ok_or_else(|| format!("set_poi_bounds: unknown parameter '{name}'"))?;
        if !self.pois.contains(&idx) {
            return Err(format!("set_poi_bounds: '{name}' is not a POI"));
        }
        self.bounds[idx] = (lo, hi);
        Ok(())
    }

    /// Add a new unconstrained parameter (e.g. an additional POI for multi-POI physics models) to the model,
    /// returning its index in `Model::names`. Existing parameter indices are not shifted.
    pub fn add_parameter(
        &mut self,
        name: impl Into<String>,
        initial: f64,
        bounds: (f64, f64),
    ) -> Result<usize, String> {
        let name = name.into();
        if self.names.iter().any(|n| n == &name) {
            return Err(format!("add_parameter: parameter '{name}' already exists"));
        }
        if bounds.0.is_nan() || bounds.1.is_nan() || bounds.0 > bounds.1 {
            return Err(format!(
                "add_parameter: invalid bounds [{}, {}] for '{name}'",
                bounds.0, bounds.1
            ));
        }
        let idx = self.names.len();
        self.names.push(name);
        self.initial.push(initial);
        self.bounds.push(bounds);
        self.gobs.push(0.0);
        self.gobs_bounds.push((f64::NEG_INFINITY, f64::INFINITY));
        // Only `param_attributes` changes (`lnn`/`rate` untouched), so preserve `lnn_groups`.
        Arc::make_mut(&mut self.structure)
            .param_attributes
            .push(Vec::new());
        Ok(idx)
    }

    /// Redefine the signal POIs (`--redefineSignalPOIs`): promotes `poi_indices` to POIs, keeps `poi` synced
    /// with `names[pois[0]]`, unfreezes them from `constant`, and marks any Gaussian/Poisson constraints on them
    /// as ignored (`Combine.cc:602-620`, `ignoreConstraint`).
    pub fn redefine_pois(&mut self, poi_indices: Vec<usize>) -> Result<(), String> {
        if poi_indices.is_empty() {
            return Err("redefine_pois: at least one POI is required".into());
        }
        let mut deduped = Vec::with_capacity(poi_indices.len());
        for idx in poi_indices {
            if idx >= self.names.len() {
                return Err(format!(
                    "redefine_pois: parameter index {idx} out of range (model has {} parameters)",
                    self.names.len()
                ));
            }
            if !deduped.contains(&idx) {
                deduped.push(idx);
            }
        }
        for &idx in &deduped {
            self.constant.retain(|&c| c != idx);
            if !self.ignored_constraints.contains(&idx) {
                self.ignored_constraints.push(idx);
            }
        }
        self.poi = self.names[deduped[0]].clone();
        self.pois = deduped;
        Ok(())
    }

    /// Add a differentiable yield-scaling expression (for [`YieldScale::Expr`]) and return its index.
    pub fn add_yield_expr(
        &mut self,
        name: impl Into<String>,
        expr: crate::formula::Expr,
        args: Vec<usize>,
    ) -> Result<usize, String> {
        expr.check()?;
        if let Some(max_arg) = expr.max_arg() {
            if max_arg >= args.len() {
                return Err(format!(
                    "yield expression references @{max_arg}, but only {} arguments were supplied",
                    args.len()
                ));
            }
        }
        for &k in &args {
            if k >= self.names.len() {
                return Err(format!(
                    "yield expression argument index {k} out of range (model has {} parameters)",
                    self.names.len()
                ));
            }
        }
        let idx = self.yield_exprs.len();
        // Only `yield_exprs` changes (`lnn`/`rate` untouched), so preserve `lnn_groups`.
        Arc::make_mut(&mut self.structure)
            .yield_exprs
            .push(YieldExpr {
                name: name.into(),
                expr,
                args,
            });
        Ok(idx)
    }

    /// Add a formula-based Gaussian constraint (`constr`: `0.5 * (f(args) / sigma)^2`) and return its index.
    pub fn add_formula_constraint(
        &mut self,
        name: impl Into<String>,
        expr: crate::formula::Expr,
        args: Vec<usize>,
        sigma: f64,
    ) -> Result<usize, String> {
        if !(sigma > 0.0 && sigma.is_finite()) {
            return Err(format!(
                "formula constraint sigma must be finite and > 0, got {sigma}"
            ));
        }
        expr.check()?;
        if let Some(max_arg) = expr.max_arg() {
            if max_arg >= args.len() {
                return Err(format!(
                    "formula constraint references @{max_arg}, but only {} arguments were supplied",
                    args.len()
                ));
            }
        }
        for &k in &args {
            if k >= self.names.len() {
                return Err(format!(
                    "formula constraint argument index {k} out of range (model has {} parameters)",
                    self.names.len()
                ));
            }
        }
        let idx = self.formula_constraints.len();
        // Only `formula_constraints` changes (`lnn`/`rate` untouched), so preserve `lnn_groups`.
        Arc::make_mut(&mut self.structure)
            .formula_constraints
            .push(FormulaConstraint {
                name: name.into(),
                expr,
                args,
                sigma,
            });
        Ok(idx)
    }

    /// Register a compiled exotic auxiliary constraint (`gmM`, `trG`, `unif`, `dFD`, `dFD2`)
    /// directly on [`ModelStructure::exotic_constraints`] (`PDF-09`, `ARCH-06`), returning its index.
    pub fn add_exotic_constraint(
        &mut self,
        constraint: crate::exotic_pdfs::ExoticConstraint,
    ) -> Result<usize, String> {
        constraint.validate()?;
        let param_idx = constraint.param_idx();
        if param_idx >= self.names.len() {
            return Err(format!(
                "exotic constraint '{}' targets param_idx {}, but model has {} parameters",
                constraint.name(),
                param_idx,
                self.names.len()
            ));
        }
        if constraint.has_global_observable() {
            let gobs_nom = constraint.nominal_gobs();
            let gobs_b = constraint.default_gobs_bounds(self.bounds[param_idx]);
            self.gobs[param_idx] = gobs_nom;
            self.gobs_bounds[param_idx] = gobs_b;
        }
        let idx = self.exotic_constraints.len();
        // Only `exotic_constraints` changes (`lnn`/`rate` untouched), so preserve `lnn_groups`.
        Arc::make_mut(&mut self.structure)
            .exotic_constraints
            .push(constraint);
        Ok(idx)
    }

    /// Mask or unmask all expanded bins belonging to `channel` (matches `channel_of[j] == channel` or `bins[j] == channel`).
    /// Masked bins skip their data Poisson NLL/gradient contribution while keeping constraints and yields active.
    pub fn set_channel_masked(&mut self, channel: &str, masked: bool) {
        for j in 0..self.structure.bins.len() {
            if self.structure.channel_of[j] == channel || self.structure.bins[j] == channel {
                self.channel_mask[j] = masked;
            }
        }
    }

    /// Whether every bin matching `channel` is currently masked (returns `false` if no bin matches).
    pub fn is_channel_masked(&self, channel: &str) -> bool {
        let mut matched = false;
        for j in 0..self.bins.len() {
            if self.channel_of[j] == channel || self.bins[j] == channel {
                matched = true;
                if !self.channel_mask[j] {
                    return false;
                }
            }
        }
        matched
    }

    /// Whether parameter `k`'s auxiliary constraint is ignored (Combine `ignoreConstraint` attribute).
    pub fn is_constraint_ignored(&self, k: usize) -> bool {
        self.ignored_constraints.contains(&k)
    }

    /// Whether parameter `k` has an active (non-ignored) Gaussian, Poisson, or curved exotic constraint.
    pub fn is_constrained(&self, k: usize) -> bool {
        !self.is_constraint_ignored(k)
            && (self.constraints.iter().any(|c| c.index == k)
                || self.poisson.contains(&k)
                || self.exotic_constraints.iter().any(|ex| {
                    ex.param_idx() == k
                        && !matches!(ex, crate::exotic_pdfs::ExoticConstraint::Uniform { .. })
                }))
    }

    /// Whether parameter `k` is an unconstrained `rateParam` / `extArg` / `flatParam` (not a POI, not constrained).
    pub fn is_flat_param(&self, k: usize) -> bool {
        k >= self.n_lnn
            && k < self.n_lnn + self.n_rp
            && !self.pois.contains(&k)
            && !self.constraints.iter().any(|c| c.index == k)
            && !self.poisson.contains(&k)
            && !self.exotic_constraints.iter().any(|ex| ex.param_idx() == k)
    }

    /// Whether parameter `k` has a uniform prior over its bounds: an `lnU`/`shapeU` flat nuisance,
    /// an exotic `unif` constraint, or (when `flat_param_prior` is enabled) a bounded `flatParam`/`rateParam`/`extArg`.
    pub fn has_uniform_prior(&self, k: usize) -> bool {
        if self.is_flat(k) {
            return true;
        }
        if !self.is_constraint_ignored(k)
            && self.exotic_constraints.iter().any(|ex| {
                ex.param_idx() == k
                    && matches!(ex, crate::exotic_pdfs::ExoticConstraint::Uniform { .. })
            })
        {
            return true;
        }
        if self.flat_param_prior && self.is_flat_param(k) {
            let (lo, hi) = self.bounds[k];
            return lo.is_finite() && hi.is_finite() && hi >= lo;
        }
        false
    }

    /// Validate that when `flat_param_prior` (`--X-assign-flatParam-prior`) is enabled, every active
    /// unconstrained `flatParam`/`rateParam`/`extArg` has finite bounds `[lo, hi]` (matching `ModelTools.py:322`).
    pub fn validate_flat_param_prior(&self) -> Result<(), String> {
        if !self.flat_param_prior {
            return Ok(());
        }
        for k in 0..self.names.len() {
            if self.is_flat_param(k) && !self.constant.contains(&k) {
                let (lo, hi) = self.bounds[k];
                if !lo.is_finite() || !hi.is_finite() || hi < lo {
                    return Err(format!(
                        "cannot assign flatParam prior to '{}': parameter must have finite range [lo,hi]",
                        self.names[k]
                    ));
                }
            }
        }
        Ok(())
    }

    /// Draw a prior-predictive sample of parameter `k` (for pre-fit / Hybrid-Bayesian toys):
    /// - Gaussian / asymmetric `param`: exact `Constraint::sample_param` around `gobs[k]`, rejection-sampled within `bounds[k]`.
    /// - Poisson (`gmN` / per-process MC stat): `Gamma(gobs[k] + 1)`, rejection-sampled within `bounds[k]`.
    /// - Flat (`lnU`/`shapeU`, or bounded `flatParam` when `flat_param_prior` is true): uniform on `bounds[k]`.
    ///
    /// Returns `None` for unconstrained parameters without a prior (or POIs / ignored constraints).
    pub fn sample_prior_param(&self, k: usize, rng: &mut crate::fit::Rng) -> Option<f64> {
        if self.constant.contains(&k) {
            return None;
        }
        let (lo, hi) = self.bounds[k];
        if !self.is_constraint_ignored(k) {
            if let Some(c) = self.constraints.iter().find(|c| c.index == k) {
                return Some(sample_within(lo, hi, || c.sample_param(self.gobs[k], rng)));
            }
            if self.poisson.contains(&k) {
                return Some(sample_within(lo, hi, || rng.gamma(self.gobs[k] + 1.0)));
            }
            if let Some(ex) = self
                .exotic_constraints
                .iter()
                .find(|ex| ex.param_idx() == k)
            {
                return Some(sample_within(lo, hi, || {
                    ex.sample_with_gobs(self.gobs[k], rng)
                }));
            }
        }
        if self.has_uniform_prior(k) {
            return Some(lo + (hi - lo) * rng.uniform());
        }
        None
    }

    /// Draw frequentist toy global observables `(gobs, bb_gobs)` around parameter vector `params`:
    /// - Gaussian / asymmetric `param` constraints: exact `Constraint::sample_gobs` (handling Combine's
    ///   `RooBifurGauss` `sigma_down`/`sigma_up` swap when fluctuating `n_In` at fixed `n`), rejection-sampled within `gobs_bounds`.
    /// - Poisson (`gmN` / per-process MC stat): `Poisson(params[k])`, rejection-sampled within `gobs_bounds`.
    /// - Active unfrozen merged BB-lite bins: `Normal(x_hat[j], 1.0)` around profiled `x_hat[j]` (rejection-sampled within `bb_bounds`/`bb_range`).
    pub fn sample_gobs_for_toy(
        &self,
        params: &[f64],
        rng: &mut crate::fit::Rng,
    ) -> (Vec<f64>, Vec<f64>) {
        let mut gobs = self.gobs.clone();
        for c in &self.constraints {
            if self.is_constraint_ignored(c.index) || self.constant.contains(&c.index) {
                continue;
            }
            let (lo, hi) = self.gobs_bounds[c.index];
            gobs[c.index] = sample_within(lo, hi, || c.sample_gobs(params[c.index], rng));
        }
        for &k in &self.poisson {
            if self.is_constraint_ignored(k) || self.constant.contains(&k) {
                continue;
            }
            let (lo, hi) = self.gobs_bounds[k];
            let mu = params[k].max(0.0);
            gobs[k] = if mu <= 0.0 {
                0.0_f64.clamp(lo, hi)
            } else {
                sample_within(lo, hi, || rng.poisson(mu))
            };
        }
        for ex in &self.exotic_constraints {
            let k = ex.param_idx();
            if self.is_constraint_ignored(k) || self.constant.contains(&k) {
                continue;
            }
            if let Some(drawn) = ex.sample_gobs(params[k], self.gobs_bounds[k], rng) {
                gobs[k] = drawn;
            }
        }
        let nu_c = self.cell_coeffs(params);
        let nu_b = self.sum_by_bin(self.cell_yields(params).into_iter());
        let (x_hat, _) = self.bb_profile(&nu_c, &nu_b);
        let mut bb_gobs = self.bb_gobs.clone();
        for j in 0..self.bins.len() {
            if self.bb[j] && self.bb_frozen[j].is_none() {
                let (lo, hi) = self.bb_effective_bounds(j);
                bb_gobs[j] = sample_within(lo, hi, || rng.normal(x_hat[j], 1.0));
            }
        }
        (gobs, bb_gobs)
    }

    /// Bin index for an active merged BB-lite parameter name (`prop_bin<channel>_bin<k>`), if present and active.
    pub fn bb_index(&self, name: &str) -> Option<usize> {
        self.bb_names
            .iter()
            .enumerate()
            .find(|&(j, n)| self.bb[j] && n == name)
            .map(|(j, _)| j)
    }

    /// Effective `(min, max)` bounds for merged BB-lite bin `bin`: per-bin override if set, else `(-bb_range, +bb_range)`,
    /// else `(-inf, +inf)`.
    pub fn bb_effective_bounds(&self, bin: usize) -> (f64, f64) {
        self.bb_bounds[bin]
            .or_else(|| self.bb_range.map(|top| (-top, top)))
            .unwrap_or((f64::NEG_INFINITY, f64::INFINITY))
    }

    /// All active merged BB-lite parameters `(bin_index, param_name)`.
    pub fn active_bb_params(&self) -> Vec<(usize, &str)> {
        self.bb_names
            .iter()
            .enumerate()
            .filter(|&(j, _)| self.bb[j])
            .map(|(j, name)| (j, name.as_str()))
            .collect()
    }

    /// The nominal point with the primary POI at `r`: lnN nuisances at their global observables, rateParams at
    /// their initial values (the parameters of a pre-fit Asimov dataset, Combine's `-t -1 --expectSignal r`).
    pub fn nominal(&self, r: f64) -> Vec<f64> {
        let mut p = self.initial.clone();
        p[..self.n_lnn].copy_from_slice(&self.gobs[..self.n_lnn]);
        let poi_idx = self.primary_poi();
        p[poi_idx] = r;
        p
    }

    // ---- expected yields ----

    /// sum_k f(theta_k) for every cell, and each nuisance's interpolation coefficients.
    fn log_factor(&self, params: &[f64]) -> (Vec<f64>, Vec<Coefficients>) {
        let mut f = vec![0.0; self.cells.len()];
        let coefficients: Vec<Coefficients> = params[..self.n_lnn]
            .iter()
            .map(|&t| Coefficients::at(t))
            .collect();
        for (column, c) in self.lnn.iter().zip(&coefficients) {
            // one regime per nuisance: only its non-zero coefficients contribute
            if c.da != 0.0 {
                for ((&cell, avg), halfdiff) in
                    column.cells.iter().zip(&column.avg).zip(&column.halfdiff)
                {
                    f[cell as usize] += avg * c.a + halfdiff * c.b;
                }
            } else {
                let (log_kappa, theta) = if c.dc != 0.0 {
                    (&column.log_hi, c.c)
                } else {
                    (&column.log_lo, c.d)
                };
                for (&cell, lk) in column.cells.iter().zip(log_kappa) {
                    f[cell as usize] += lk * theta;
                }
            }
        }
        (f, coefficients)
    }

    /// The product of the rateParams (and formula rateParams) on each cell (1 without any).
    fn rate_param_factor_with_formulas(&self, params: &[f64], formula_vals: &[f64]) -> Vec<f64> {
        let rp = &params[self.n_lnn..self.n_lnn + self.n_rp];
        let mut out: Vec<f64> = self
            .cell_rate_params
            .iter()
            .map(|js| js.iter().fold(1.0, |product, &j| product * rp[j]))
            .collect();
        for (fi, f) in self.formulas.iter().enumerate() {
            let fv = formula_vals[fi];
            for &i in &f.cells {
                out[i] *= fv;
            }
        }
        out
    }

    fn rate_param_factor(&self, params: &[f64]) -> Vec<f64> {
        let formula_vals: Vec<f64> = self
            .formulas
            .iter()
            .map(|f| {
                let args: Vec<f64> = f.args.iter().map(|&k| params[k]).collect();
                f.expr.eval_value(&args)
            })
            .collect();
        self.rate_param_factor_with_formulas(params, &formula_vals)
    }

    /// Evaluate all `yield_exprs` values once.
    fn yield_expr_values(&self, params: &[f64]) -> Vec<f64> {
        self.yield_exprs
            .iter()
            .map(|ye| {
                let args: Vec<f64> = ye.args.iter().map(|&k| params[k]).collect();
                ye.expr.eval_value(&args)
            })
            .collect()
    }

    /// The unit shape of every cell at `params`: 1 unless the cell is in a template or has a per-process MC parameter.
    fn cell_shapes(&self, params: &[f64]) -> Vec<f64> {
        let mut f = vec![1.0; self.cells.len()];
        let mut buf = Vec::new();
        for t in &self.templates {
            t.eval_shape_scalar_into(params, &mut f, &mut buf);
        }
        for s in &self.cell_stats {
            match s.poisson {
                Some(n) => {
                    if n > 0.0 {
                        f[s.cell] *= params[s.param] / n;
                    } else {
                        f[s.cell] = 0.0;
                    }
                }
                None => f[s.cell] += params[s.param] * self.rel_err[s.cell],
            }
        }
        f
    }

    /// Each cell's coefficient (its yield without the unit shape): what its MC error scales with.
    pub fn cell_coeffs(&self, params: &[f64]) -> Vec<f64> {
        let rp_factor = self.rate_param_factor(params);
        let ye_vals = self.yield_expr_values(params);
        if let Some(groups) = self.lnn_groups.as_deref() {
            let mut exp_group = vec![0.0; groups.num_groups];
            for (column, &theta) in groups.cols.iter().zip(&params[..self.n_lnn]) {
                if theta.abs() < 0.5 {
                    let b = theta * h(2.0 * theta);
                    for ((&g, &avg), &halfdiff) in
                        column.cells.iter().zip(&column.avg).zip(&column.halfdiff)
                    {
                        exp_group[g as usize] += avg * theta + halfdiff * b;
                    }
                } else if theta >= 0.0 {
                    for (&g, &lk) in column.cells.iter().zip(&column.log_hi) {
                        exp_group[g as usize] += lk * theta;
                    }
                } else {
                    for (&g, &lk) in column.cells.iter().zip(&column.log_lo) {
                        exp_group[g as usize] += lk * theta;
                    }
                }
            }
            for v in &mut exp_group {
                *v = v.exp();
            }
            (0..self.cells.len())
                .map(|i| {
                    let r = self.rate[i];
                    if r == 0.0 {
                        return 0.0;
                    }
                    let scale = match self.cell_yield_scale[i] {
                        YieldScale::One => 1.0,
                        YieldScale::Param(k) => params[k],
                        YieldScale::Expr(e) => ye_vals[e],
                    };
                    let g = groups.cell_group[i];
                    let base = if g == u32::MAX {
                        r
                    } else {
                        r * exp_group[g as usize]
                    };
                    base * rp_factor[i] * scale
                })
                .collect()
        } else {
            let (f, _) = self.log_factor(params);
            (0..self.cells.len())
                .map(|i| {
                    let r = self.rate[i];
                    if r == 0.0 {
                        return 0.0;
                    }
                    let scale = match self.cell_yield_scale[i] {
                        YieldScale::One => 1.0,
                        YieldScale::Param(k) => params[k],
                        YieldScale::Expr(e) => ye_vals[e],
                    };
                    r * f[i].exp() * rp_factor[i] * scale
                })
                .collect()
        }
    }

    /// Apply template shape morphing and per-process MC-stat factors (`cell_shapes`) to already
    /// computed `coeffs` (`cell_coeffs(params)`). Returns `None` when the model has neither shape
    /// templates nor per-process `cell_stats`, meaning `coeffs` are already the exact cell yields.
    pub(crate) fn cell_yields_from_coeffs(
        &self,
        params: &[f64],
        coeffs: &[f64],
    ) -> Option<Vec<f64>> {
        if self.templates.is_empty() && self.cell_stats.is_empty() {
            return None;
        }
        let shapes = self.cell_shapes(params);
        Some(coeffs.iter().zip(shapes).map(|(c, f)| c * f).collect())
    }

    /// The expected yield of every cell at `params`.
    pub fn cell_yields(&self, params: &[f64]) -> Vec<f64> {
        let coeffs = self.cell_coeffs(params);
        self.cell_yields_from_coeffs(params, &coeffs)
            .unwrap_or(coeffs)
    }

    /// The expected yield of every bin at `params` (without signal if `signal` is false).
    pub fn bin_yields(&self, params: &[f64], signal: bool) -> Vec<f64> {
        let nu = self.cell_yields(params);
        let mut out = vec![0.0; self.bins.len()];
        for (i, v) in nu.iter().enumerate() {
            if signal || !self.is_signal[i] {
                out[self.cell_bin[i]] += v;
            }
        }
        out
    }

    /// Per-cell values summed into their bins.
    pub fn sum_by_bin(&self, per_cell: impl Iterator<Item = f64>) -> Vec<f64> {
        let mut out = vec![0.0; self.bins.len()];
        for (i, v) in per_cell.enumerate() {
            out[self.cell_bin[i]] += v;
        }
        out
    }

    /// T_b of every bin (0 for bins without a Barlow-Beeston-lite parameter), for cell yields `nu_c`.
    pub fn mc_error(&self, nu_c: &[f64]) -> Vec<f64> {
        let t2 = self.sum_by_bin(
            nu_c.iter()
                .zip(&self.rel_err)
                .map(|(nu, rel)| (rel * nu).powi(2)),
        );
        t2.iter()
            .zip(&self.bb)
            .map(|(t2, &bb)| if bb { t2.sqrt() } else { 0.0 })
            .collect()
    }

    /// The best x_b of each Barlow-Beeston-lite bin (0 elsewhere), and T_b, for cell yields `nu_c` and bin yields
    /// `nu_b`. Frozen BB bins (`bb_frozen[j] == Some(val)`) bypass analytic profiling and hold `val`; masked bins
    /// minimize only their constraint (`bb_gobs[j]` clamped to bounds).
    ///
    /// Under [`McStatModel::GammaBbLite`], returns the equivalent standardized pull
    /// $x_b = \sqrt{m_b}(\hat\beta_b - 1) = (V_b / T_b)(\hat\beta_b - 1)$ so
    /// $V_b + T_b x_b = V_b \hat\beta_b = \mu_b$ identically.
    pub fn bb_profile(&self, nu_c: &[f64], nu_b: &[f64]) -> (Vec<f64>, Vec<f64>) {
        let t = self.mc_error(nu_c);
        let x: Vec<f64> = (0..self.bins.len())
            .map(|j| {
                self.bb_bin_sensitivity_with_data(
                    j,
                    nu_b[j],
                    t[j],
                    self.n_obs[j],
                    self.bb_gobs[j],
                    false,
                )
                .x
            })
            .collect();
        (x, t)
    }

    /// Single-source-of-truth per-bin Barlow–Beeston-lite profile value, implicit derivatives
    /// $(\partial \hat x_b / \partial V_b, \partial \hat x_b / \partial T_b)$, conditional variance
    /// $\mathrm{Var}(x_b \mid \theta) = (\partial^2 L / \partial x_b^2)^{-1}$, and activity flags
    /// for both [`McStatModel::GaussianBbLite`] and [`McStatModel::GammaBbLite`] (`ARCH-02`, `INF-08`).
    pub(crate) fn bb_bin_sensitivity_with_data(
        &self,
        j: usize,
        v: f64,
        tj: f64,
        n: f64,
        g: f64,
        prefit: bool,
    ) -> BbBinSens {
        if !self.bb[j] {
            return BbBinSens::ZERO;
        }
        if let Some(val) = self.bb_frozen[j] {
            return BbBinSens {
                x: val,
                dx_dv: 0.0,
                dx_dt: 0.0,
                cond_var: 0.0,
                active: false,
                pinned_zero: false,
            };
        }
        if prefit {
            let cond_var = match self.mc_stat_model {
                McStatModel::GaussianBbLite => 1.0,
                McStatModel::GammaBbLite => {
                    if v > 0.0 && tj > 0.0 {
                        let beta_g = 1.0 + g / (v / tj);
                        if beta_g > 0.0 {
                            beta_g
                        } else {
                            0.0
                        }
                    } else {
                        0.0
                    }
                }
            };
            return BbBinSens {
                x: 0.0,
                dx_dv: 0.0,
                dx_dt: 0.0,
                cond_var,
                active: false,
                pinned_zero: false,
            };
        }
        if self.channel_mask[j] {
            // STRICT BLINDING: masked bins never inspect `n`!
            let (lo, hi) = self.bb_effective_bounds(j);
            let x = g.clamp(lo, hi);
            let cond_var = match self.mc_stat_model {
                McStatModel::GaussianBbLite => {
                    if (hi - lo) <= 0.0 {
                        0.0
                    } else {
                        1.0
                    }
                }
                McStatModel::GammaBbLite => {
                    if v <= 0.0 || tj <= 0.0 {
                        0.0
                    } else {
                        let s = v / tj;
                        let beta_g = 1.0 + g / s;
                        let beta = 1.0 + x / s;
                        let clamped = (lo.is_finite() && g < lo)
                            || (hi.is_finite() && g > hi)
                            || (hi - lo) <= 0.0;
                        if clamped || beta_g <= 0.0 || beta <= 0.0 {
                            0.0
                        } else {
                            (beta * beta) / beta_g
                        }
                    }
                }
            };
            return BbBinSens {
                x,
                dx_dv: 0.0,
                dx_dt: 0.0,
                cond_var,
                active: false,
                pinned_zero: false,
            };
        }
        if tj <= 0.0 {
            return match self.mc_stat_model {
                McStatModel::GaussianBbLite => {
                    let (lo, hi) = self.bb_effective_bounds(j);
                    let x = if lo <= hi { g.clamp(lo, hi) } else { g };
                    let cond_var = if (hi - lo) <= 0.0 { 0.0 } else { 1.0 };
                    BbBinSens {
                        x,
                        dx_dv: 0.0,
                        dx_dt: 0.0,
                        cond_var,
                        active: false,
                        pinned_zero: false,
                    }
                }
                McStatModel::GammaBbLite => BbBinSens::ZERO,
            };
        }
        let (lo, hi) = self.bb_effective_bounds(j);
        match self.mc_stat_model {
            McStatModel::GaussianBbLite => {
                let bq = tj + v / tj - g;
                let cq = v - n - (v / tj) * g;
                let disc = (bq * bq - 4.0 * cq).max(0.0);
                let tmp = -0.5 * (bq + 1.0_f64.copysign(bq) * disc.sqrt());
                let x_free = if tmp == 0.0 {
                    0.0
                } else {
                    np_maximum(tmp, cq / tmp)
                };
                let clamped = (lo.is_finite() && x_free < lo) || (hi.is_finite() && x_free > hi);
                let xv = if lo.is_finite() || hi.is_finite() {
                    x_free.clamp(lo, hi)
                } else {
                    x_free
                };
                if clamped || !xv.is_finite() {
                    BbBinSens {
                        x: xv,
                        dx_dv: 0.0,
                        dx_dt: 0.0,
                        cond_var: 0.0,
                        active: false,
                        pinned_zero: false,
                    }
                } else if n == 0.0 {
                    let x_pin = -v / tj;
                    let x_int = g - tj;
                    if x_pin > x_int {
                        BbBinSens {
                            x: xv,
                            dx_dv: -1.0 / tj,
                            dx_dt: -xv / tj,
                            cond_var: 0.0,
                            active: false,
                            pinned_zero: true,
                        }
                    } else {
                        BbBinSens {
                            x: xv,
                            dx_dv: 0.0,
                            dx_dt: -1.0,
                            cond_var: 1.0,
                            active: true,
                            pinned_zero: false,
                        }
                    }
                } else {
                    let mu = v + tj * xv;
                    if mu > 0.0 {
                        let w = n / (mu * mu);
                        let h_xx = 1.0 + w * tj * tj;
                        BbBinSens {
                            x: xv,
                            dx_dv: -(w * tj) / h_xx,
                            dx_dt: -(1.0 - n / mu + w * tj * xv) / h_xx,
                            cond_var: 1.0 / h_xx,
                            active: true,
                            pinned_zero: false,
                        }
                    } else {
                        BbBinSens {
                            x: xv,
                            dx_dv: 0.0,
                            dx_dt: 0.0,
                            cond_var: 0.0,
                            active: false,
                            pinned_zero: false,
                        }
                    }
                }
            }
            McStatModel::GammaBbLite => {
                if v <= 0.0 {
                    return BbBinSens::ZERO;
                }
                let s = v / tj;
                let m = s * s;
                let beta_g = 1.0 + g / s;
                if beta_g > 0.0 {
                    let delta_free = (n - v * beta_g) / (v + m);
                    let x_free = s * delta_free + g;
                    let clamped =
                        (lo.is_finite() && x_free < lo) || (hi.is_finite() && x_free > hi);
                    let xv = if lo.is_finite() || hi.is_finite() {
                        x_free.clamp(lo, hi)
                    } else {
                        x_free
                    };
                    let beta = if clamped {
                        1.0 + xv / s
                    } else {
                        beta_g + delta_free
                    };
                    if clamped || !beta.is_finite() || beta <= 0.0 {
                        BbBinSens {
                            x: xv,
                            dx_dv: 0.0,
                            dx_dt: 0.0,
                            cond_var: 0.0,
                            active: false,
                            pinned_zero: false,
                        }
                    } else {
                        // Exact cancellation-free implicit derivatives of x = s(beta - 1) = s*delta_free + g
                        let a_coeff = ((v - m) * delta_free + tj * g) / (v + m);
                        let dx_dv = a_coeff / tj - (s * beta) / (v + m);
                        let dx_dt = -(s * a_coeff) / tj;
                        let total_obs = n + m * beta_g;
                        let cond_var = if total_obs > 0.0 {
                            m * beta * beta / total_obs
                        } else {
                            0.0
                        };
                        BbBinSens {
                            x: xv,
                            dx_dv,
                            dx_dt,
                            cond_var,
                            active: true,
                            pinned_zero: false,
                        }
                    }
                } else {
                    let beta_free = n / (v + m);
                    let x_free = s * (beta_free - 1.0);
                    let clamped =
                        (lo.is_finite() && x_free < lo) || (hi.is_finite() && x_free > hi);
                    let xv = if lo.is_finite() || hi.is_finite() {
                        x_free.clamp(lo, hi)
                    } else {
                        x_free
                    };
                    let beta = if clamped { 1.0 + xv / s } else { beta_free };
                    if clamped || !beta.is_finite() || beta <= 0.0 {
                        BbBinSens {
                            x: xv,
                            dx_dv: 0.0,
                            dx_dt: 0.0,
                            cond_var: 0.0,
                            active: false,
                            pinned_zero: false,
                        }
                    } else {
                        let a_coeff = (beta - 1.0) - (2.0 * m * beta) / (v + m);
                        let dx_dv = a_coeff / tj - (s * beta) / (v + m);
                        let dx_dt = -(s * a_coeff) / tj;
                        let cond_var = if n > 0.0 { m * beta * beta / n } else { 0.0 };
                        BbBinSens {
                            x: xv,
                            dx_dv,
                            dx_dt,
                            cond_var,
                            active: n > 0.0,
                            pinned_zero: false,
                        }
                    }
                }
            }
        }
    }

    /// Per-bin Barlow–Beeston-lite sensitivity using `self.n_obs` and `self.bb_gobs`.
    #[inline]
    pub(crate) fn bb_bin_sensitivity(&self, j: usize, v: f64, tj: f64, prefit: bool) -> BbBinSens {
        self.bb_bin_sensitivity_with_data(j, v, tj, self.n_obs[j], self.bb_gobs[j], prefit)
    }

    /// Conditions at a point that make Hessian-based errors unreliable, as readable sentences.
    pub fn warnings(&self, params: &[f64]) -> Vec<String> {
        let mut out = Vec::new();
        if self.mc_stat_model == McStatModel::GaussianBbLite {
            let has_zero_obs_bb = (0..self.bins.len()).any(|j| {
                self.bb[j]
                    && self.bb_frozen[j].is_none()
                    && !self.channel_mask[j]
                    && self.n_obs[j] == 0.0
            });
            if !has_zero_obs_bb {
                return out;
            }
            let nu_c = self.cell_coeffs(params);
            let shapes = self.cell_shapes(params);
            let nu_b = self.sum_by_bin(nu_c.iter().zip(&shapes).map(|(c, f)| c * f));
            let t = self.mc_error(&nu_c);
            for j in 0..self.bins.len() {
                if self.bb[j]
                    && self.bb_frozen[j].is_none()
                    && !self.channel_mask[j]
                    && self.n_obs[j] == 0.0
                    && t[j] > 0.0
                {
                    let (lo, hi) = self.bb_effective_bounds(j);
                    let x_pin = -nu_b[j] / t[j];
                    let x_int = self.bb_gobs[j] - t[j];
                    if x_pin > x_int && x_pin >= lo && x_pin <= hi {
                        let sqrt_v = crate::pyfmt::g(nu_b[j].max(0.0).sqrt(), 3);
                        if self.bb_gobs[j] == 0.0 {
                            out.push(format!(
                                "bin {} observes 0 and its MC error ({}) exceeds sqrt(yield) ({}): its expectation is pinned at 0, a kink in the likelihood",
                                self.bins[j],
                                crate::pyfmt::g(t[j], 3),
                                sqrt_v
                            ));
                        } else {
                            out.push(format!(
                                "bin {} observes 0 and its MC error ({}) with g_obs={} pins its expectation at 0 (sqrt(yield) ({}), x_pin={} > x_int={}): a kink in the likelihood",
                                self.bins[j],
                                crate::pyfmt::g(t[j], 3),
                                crate::pyfmt::g(self.bb_gobs[j], 3),
                                sqrt_v,
                                crate::pyfmt::g(x_pin, 3),
                                crate::pyfmt::g(x_int, 3)
                            ));
                        }
                    }
                }
            }
        }
        out
    }

    /// Detect non-smooth kink sites (bifurcated constraints, Barlow–Beeston clamps/zero-pins,
    /// clamped sum/expression floors, exotic constraint boundaries, template `1e-9` floors, and
    /// active finite parameter bounds) within `tol` of `params` using this model's own observed
    /// counts and global observables (`PROP-03`).
    pub fn kink_report(&self, params: &[f64], tol: f64) -> Vec<KinkSite> {
        self.kink_report_with_data(params, &self.n_obs, &self.gobs, &self.bb_gobs, tol)
    }

    /// Detect non-smooth kink sites within `tol` of `params` against explicit `(n_obs, gobs, bb_gobs)`
    /// data slices (e.g. a [`DataOverlay`] or toy dataset) (`PROP-03`).
    pub fn kink_report_with_data(
        &self,
        params: &[f64],
        n_obs: &[f64],
        gobs: &[f64],
        bb_gobs: &[f64],
        tol: f64,
    ) -> Vec<KinkSite> {
        let st = &self.structure;
        let n_params = self.names.len();
        let n_bins = st.bins.len();
        let n_cells = st.cells.len();
        if params.len() != n_params
            || n_obs.len() != n_bins
            || gobs.len() != n_params
            || bb_gobs.len() != n_bins
            || !tol.is_finite()
            || tol < 0.0
        {
            return Vec::new();
        }

        let mut sites = Vec::new();

        // 1. Bifurcated Gaussian constraints (sigma_up != sigma_down) at |theta - g_obs| <= tol
        for c in &self.constraints {
            if self.is_constraint_ignored(c.index) || !c.is_asymmetric() {
                continue;
            }
            let dist = (params[c.index] - gobs[c.index]).abs();
            if dist <= tol {
                sites.push(KinkSite {
                    kind: KinkKind::BifurcatedConstraint,
                    name: self.names[c.index].clone(),
                    param_index: Some(c.index),
                    bin_index: None,
                    distance: dist,
                    detail: format!(
                        "bifurcated Gaussian constraint on '{}' at |theta - g_obs| = {dist:.3e} (sigma_down={}, sigma_up={})",
                        self.names[c.index], c.sigma_down, c.sigma_up
                    ),
                });
            }
        }

        // Shared primal forward pass for BB-lite, bin-sum clamp, and template checks
        let mut fwd = YieldForward::<f64>::default();
        self.eval_yield_forward_fast_into(params, &mut fwd);

        let mut bin_has_neg_cell = vec![false; n_bins];
        for i in 0..n_cells {
            if fwd.nu_c[i] * fwd.shape[i] < 0.0 {
                bin_has_neg_cell[st.cell_bin[i]] = true;
            }
        }

        // 2. Barlow–Beeston-lite clamps & zero-count pin boundaries (GaussianBbLite & GammaBbLite)
        for j in 0..n_bins {
            let v = fwd.nu_b[j];
            let tj = fwd.t_b[j];
            let n = n_obs[j];
            let g = bb_gobs[j];
            let masked = self.channel_mask[j];

            if self.bb[j] && self.bb_frozen[j].is_none() {
                let (lo, hi) = self.bb_effective_bounds(j);
                let bb_name = st
                    .bb_names
                    .get(j)
                    .cloned()
                    .unwrap_or_else(|| st.bins[j].clone());

                let push_bb_clamp = |sites: &mut Vec<KinkSite>,
                                     x_free: f64,
                                     lo: f64,
                                     hi: f64|
                 -> bool {
                    let lo_d = if lo.is_finite() && x_free <= lo + tol {
                        Some((x_free - lo).max(0.0))
                    } else {
                        None
                    };
                    let hi_d = if hi.is_finite() && x_free >= hi - tol {
                        Some((hi - x_free).max(0.0))
                    } else {
                        None
                    };
                    match (lo_d, hi_d) {
                        (Some(dl), Some(dh)) if dl <= dh => {
                            sites.push(KinkSite {
                                    kind: KinkKind::BbClamp,
                                    name: bb_name.clone(),
                                    param_index: None,
                                    bin_index: Some(j),
                                    distance: dl,
                                    detail: format!(
                                        "BB-lite bin '{}' ('{}') x_free={x_free:.6} at/near lower clamp {lo}",
                                        st.bins[j], bb_name
                                    ),
                                });
                            true
                        }
                        (Some(_), Some(dh)) | (None, Some(dh)) => {
                            sites.push(KinkSite {
                                    kind: KinkKind::BbClamp,
                                    name: bb_name.clone(),
                                    param_index: None,
                                    bin_index: Some(j),
                                    distance: dh,
                                    detail: format!(
                                        "BB-lite bin '{}' ('{}') x_free={x_free:.6} at/near upper clamp {hi}",
                                        st.bins[j], bb_name
                                    ),
                                });
                            true
                        }
                        (Some(dl), None) => {
                            sites.push(KinkSite {
                                    kind: KinkKind::BbClamp,
                                    name: bb_name.clone(),
                                    param_index: None,
                                    bin_index: Some(j),
                                    distance: dl,
                                    detail: format!(
                                        "BB-lite bin '{}' ('{}') x_free={x_free:.6} at/near lower clamp {lo}",
                                        st.bins[j], bb_name
                                    ),
                                });
                            true
                        }
                        (None, None) => false,
                    }
                };

                match self.mc_stat_model {
                    McStatModel::GaussianBbLite => {
                        if masked {
                            push_bb_clamp(&mut sites, g, lo, hi);
                        } else if tj > 0.0 && v.is_finite() && tj.is_finite() {
                            let bq = tj + v / tj - g;
                            let cq = v - n - (v / tj) * g;
                            let disc = (bq * bq - 4.0 * cq).max(0.0);
                            let tmp = -0.5 * (bq + 1.0_f64.copysign(bq) * disc.sqrt());
                            let x_free = if tmp == 0.0 {
                                0.0
                            } else {
                                np_maximum(tmp, cq / tmp)
                            };
                            push_bb_clamp(&mut sites, x_free, lo, hi);

                            if n == 0.0 {
                                let x_pin = -v / tj;
                                let x_int = g - tj;
                                let within_bounds = (!lo.is_finite() || x_pin >= lo - tol)
                                    && (!hi.is_finite() || x_pin <= hi + tol);
                                if x_pin >= x_int - tol && within_bounds {
                                    let dist = (x_int - x_pin).max(0.0);
                                    let status = if x_pin > x_int {
                                        "pinned at mu=0"
                                    } else {
                                        "near zero-pin transition"
                                    };
                                    sites.push(KinkSite {
                                        kind: KinkKind::BbZeroPin,
                                        name: bb_name.clone(),
                                        param_index: None,
                                        bin_index: Some(j),
                                        distance: dist,
                                        detail: format!(
                                            "Gaussian BB-lite bin '{}' ('{}') with n_obs=0 is {status} (x_pin={x_pin:.6}, x_int={x_int:.6})",
                                            st.bins[j], bb_name
                                        ),
                                    });
                                }
                            }
                        }
                    }
                    McStatModel::GammaBbLite => {
                        if masked {
                            push_bb_clamp(&mut sites, g, lo, hi);
                        } else if tj > 0.0 && v > 0.0 && v.is_finite() && tj.is_finite() {
                            let s = v / tj;
                            let m = s * s;
                            let beta_g = 1.0 + g / s;
                            let x_free = if beta_g > 0.0 {
                                let delta_free = (n - v * beta_g) / (v + m);
                                s * delta_free + g
                            } else {
                                let beta_free = n / (v + m);
                                s * (beta_free - 1.0)
                            };
                            push_bb_clamp(&mut sites, x_free, lo, hi);
                            if beta_g <= tol {
                                let dist = beta_g.max(0.0);
                                sites.push(KinkSite {
                                    kind: KinkKind::BbZeroPin,
                                    name: bb_name.clone(),
                                    param_index: None,
                                    bin_index: Some(j),
                                    distance: dist,
                                    detail: format!(
                                        "Gamma BB-lite bin '{}' ('{}') at/near beta_g=0 zero-pin boundary (beta_g={beta_g:.6}, n_obs={n})",
                                        st.bins[j], bb_name
                                    ),
                                });
                            }
                        } else if tj > 0.0 && v <= 0.0 && n == 0.0 {
                            sites.push(KinkSite {
                                kind: KinkKind::BbZeroPin,
                                name: bb_name.clone(),
                                param_index: None,
                                bin_index: Some(j),
                                distance: 0.0,
                                detail: format!(
                                    "Gamma BB-lite bin '{}' ('{}') has non-positive raw yield V={v:.3e} with n_obs=0",
                                    st.bins[j], bb_name
                                ),
                            });
                        }
                    }
                }
            }

            // Bin-sum zero-floor clamp (e.g. negative rate/frozen-BB sum clamped to mu=0 when n_obs=0)
            if !masked && n == 0.0 {
                let mu = if self.bb[j] {
                    if let Some(xf) = self.bb_frozen[j] {
                        v + tj * xf
                    } else {
                        v
                    }
                } else {
                    v
                };
                if (!self.bb[j] || self.bb_frozen[j].is_some())
                    && (mu < 0.0 || (bin_has_neg_cell[j] && mu <= tol))
                {
                    sites.push(KinkSite {
                        kind: KinkKind::SumClampedFloor,
                        name: st.bins[j].clone(),
                        param_index: None,
                        bin_index: Some(j),
                        distance: mu.max(0.0),
                        detail: format!(
                            "bin '{}' sum mu={mu:.3e} at/below 0.0 clamp floor (n_obs=0)",
                            st.bins[j]
                        ),
                    });
                }
            }
        }

        // 3. SumClamped / piecewise floor kinks in formula rateParams, YieldExprs, and FormulaConstraints
        let mut arg_buf = Vec::new();
        for fm in &st.formulas {
            if fm.cells.is_empty() {
                continue;
            }
            arg_buf.clear();
            arg_buf.extend(fm.args.iter().map(|&k| params[k]));
            collect_expr_kinks(&fm.expr, &arg_buf, &fm.name, tol, &mut sites);
        }
        for ye in &st.yield_exprs {
            arg_buf.clear();
            arg_buf.extend(ye.args.iter().map(|&k| params[k]));
            collect_expr_kinks(&ye.expr, &arg_buf, &ye.name, tol, &mut sites);
        }
        for fc in &st.formula_constraints {
            arg_buf.clear();
            arg_buf.extend(fc.args.iter().map(|&k| params[k]));
            collect_expr_kinks(&fc.expr, &arg_buf, &fc.name, tol, &mut sites);
        }

        // 4. ExoticConstraint boundaries (trG, unif, dFD, dFD2, gmM; skip ignored_constraints)
        for ex in &st.exotic_constraints {
            let idx = ex.param_idx();
            if self.is_constraint_ignored(idx) {
                continue;
            }
            let x = params[idx];
            let g = gobs[idx];
            match *ex {
                crate::exotic_pdfs::ExoticConstraint::TruncatedGauss {
                    ref name, lo, hi, ..
                } => {
                    if lo.is_finite() && x <= lo + tol {
                        sites.push(KinkSite {
                            kind: KinkKind::ExoticConstraintBoundary,
                            name: name.clone(),
                            param_index: Some(idx),
                            bin_index: None,
                            distance: (x - lo).max(0.0),
                            detail: format!(
                                "trG constraint '{name}' at/near lower support boundary {lo} (val={x})"
                            ),
                        });
                    }
                    if hi.is_finite() && x >= hi - tol {
                        sites.push(KinkSite {
                            kind: KinkKind::ExoticConstraintBoundary,
                            name: name.clone(),
                            param_index: Some(idx),
                            bin_index: None,
                            distance: (hi - x).max(0.0),
                            detail: format!(
                                "trG constraint '{name}' at/near upper support boundary {hi} (val={x})"
                            ),
                        });
                    }
                }
                crate::exotic_pdfs::ExoticConstraint::Uniform {
                    ref name, lo, hi, ..
                } => {
                    if lo.is_finite() && x <= lo + tol {
                        sites.push(KinkSite {
                            kind: KinkKind::ExoticConstraintBoundary,
                            name: name.clone(),
                            param_index: Some(idx),
                            bin_index: None,
                            distance: (x - lo).max(0.0),
                            detail: format!(
                                "unif constraint '{name}' at/near lower support boundary {lo} (val={x})"
                            ),
                        });
                    }
                    if hi.is_finite() && x >= hi - tol {
                        sites.push(KinkSite {
                            kind: KinkKind::ExoticConstraintBoundary,
                            name: name.clone(),
                            param_index: Some(idx),
                            bin_index: None,
                            distance: (hi - x).max(0.0),
                            detail: format!(
                                "unif constraint '{name}' at/near upper support boundary {hi} (val={x})"
                            ),
                        });
                    }
                }
                crate::exotic_pdfs::ExoticConstraint::FermiDirac { ref name, .. } => {
                    let lo = g - 1.0;
                    let hi = g + 1.0;
                    let dl = (x - lo).abs();
                    if dl <= tol {
                        sites.push(KinkSite {
                            kind: KinkKind::ExoticConstraintBoundary,
                            name: name.clone(),
                            param_index: Some(idx),
                            bin_index: None,
                            distance: dl,
                            detail: format!(
                                "dFD constraint '{name}' near lower window edge {lo} (val={x}, dist={dl:.3e})"
                            ),
                        });
                    }
                    let dh = (x - hi).abs();
                    if dh <= tol {
                        sites.push(KinkSite {
                            kind: KinkKind::ExoticConstraintBoundary,
                            name: name.clone(),
                            param_index: Some(idx),
                            bin_index: None,
                            distance: dh,
                            detail: format!(
                                "dFD constraint '{name}' near upper window edge {hi} (val={x}, dist={dh:.3e})"
                            ),
                        });
                    }
                }
                crate::exotic_pdfs::ExoticConstraint::DoubleFermiDirac {
                    ref name, lo, hi, ..
                } => {
                    let dl = (x - lo).abs();
                    if dl <= tol {
                        sites.push(KinkSite {
                            kind: KinkKind::ExoticConstraintBoundary,
                            name: name.clone(),
                            param_index: Some(idx),
                            bin_index: None,
                            distance: dl,
                            detail: format!(
                                "dFD2 constraint '{name}' near lower window edge {lo} (val={x}, dist={dl:.3e})"
                            ),
                        });
                    }
                    if hi > lo {
                        let dh = (x - hi).abs();
                        if dh <= tol {
                            sites.push(KinkSite {
                                kind: KinkKind::ExoticConstraintBoundary,
                                name: name.clone(),
                                param_index: Some(idx),
                                bin_index: None,
                                distance: dh,
                                detail: format!(
                                    "dFD2 constraint '{name}' near upper window edge {hi} (val={x}, dist={dh:.3e})"
                                ),
                            });
                        }
                    }
                }
                crate::exotic_pdfs::ExoticConstraint::GammaMult { ref name, .. } => {
                    if x <= tol {
                        sites.push(KinkSite {
                            kind: KinkKind::ExoticConstraintBoundary,
                            name: name.clone(),
                            param_index: Some(idx),
                            bin_index: None,
                            distance: x.max(0.0),
                            detail: format!(
                                "gmM constraint '{name}' at/near lower support boundary 0.0 (val={x})"
                            ),
                        });
                    }
                }
            }
        }

        // 5. Template 1e-9 positivity clamp floor (non-log vertical-morphing templates)
        for t in &st.templates {
            if t.log || t.morphs.is_empty() {
                continue;
            }
            let morph_xs: Vec<(f64, f64)> = t
                .morphs
                .iter()
                .map(|m| {
                    let x = m.scale * params[m.param];
                    let (s, _) = smooth(x, m.region);
                    (x, s)
                })
                .collect();
            for b in 0..t.h0.len() {
                let has_active_morph = t
                    .morphs
                    .iter()
                    .any(|m| m.scale != 0.0 && (m.diff[b] != 0.0 || m.sum[b] != 0.0));
                if !has_active_morph {
                    continue;
                }
                let mut h_raw = t.h0[b];
                for (m, &(x, s)) in t.morphs.iter().zip(&morph_xs) {
                    h_raw += 0.5 * x * (m.diff[b] + s * m.sum[b]);
                }
                if h_raw <= 1e-9 + tol {
                    let cell_idx = t.cells[b];
                    let bin_idx = st.cell_bin[cell_idx];
                    let (ref bname, ref pname) = st.cells[cell_idx];
                    sites.push(KinkSite {
                        kind: KinkKind::TemplateClampFloor,
                        name: format!("{bname}/{pname}"),
                        param_index: None,
                        bin_index: Some(bin_idx),
                        distance: (h_raw - 1e-9).max(0.0),
                        detail: format!(
                            "template ({bname}, {pname}) raw bin value {h_raw:.3e} at/near 1e-9 clamp floor"
                        ),
                    });
                }
            }
        }

        // 6. Active parameter bounds (|x - lo| <= tol or |hi - x| <= tol for free non-const params)
        for (k, &x) in params.iter().enumerate() {
            if self.constant.contains(&k) {
                continue;
            }
            let (lo, hi) = self.bounds[k];
            let lo_d = if lo.is_finite() && x <= lo + tol {
                Some((x - lo).max(0.0))
            } else {
                None
            };
            let hi_d = if hi.is_finite() && x >= hi - tol {
                Some((hi - x).max(0.0))
            } else {
                None
            };
            match (lo_d, hi_d) {
                (Some(dl), Some(dh)) if dl <= dh => {
                    sites.push(KinkSite {
                        kind: KinkKind::ActiveBound,
                        name: self.names[k].clone(),
                        param_index: Some(k),
                        bin_index: None,
                        distance: dl,
                        detail: format!(
                            "parameter '{}' at/near lower bound {lo} (val={x}, dist={dl:.3e})",
                            self.names[k]
                        ),
                    });
                }
                (Some(_), Some(dh)) | (None, Some(dh)) => {
                    sites.push(KinkSite {
                        kind: KinkKind::ActiveBound,
                        name: self.names[k].clone(),
                        param_index: Some(k),
                        bin_index: None,
                        distance: dh,
                        detail: format!(
                            "parameter '{}' at/near upper bound {hi} (val={x}, dist={dh:.3e})",
                            self.names[k]
                        ),
                    });
                }
                (Some(dl), None) => {
                    sites.push(KinkSite {
                        kind: KinkKind::ActiveBound,
                        name: self.names[k].clone(),
                        param_index: Some(k),
                        bin_index: None,
                        distance: dl,
                        detail: format!(
                            "parameter '{}' at/near lower bound {lo} (val={x}, dist={dl:.3e})",
                            self.names[k]
                        ),
                    });
                }
                (None, None) => {}
            }
        }

        sites
    }

    // ---- NLL and gradient ----

    /// The NLL at `params` with every unfrozen merged MC-stat parameter at its global observable rather than profiled:
    /// the state a pre-fit point has in Combine, which its `nll_min` is measured from.
    pub fn nll_prefit(&self, params: &[f64]) -> f64 {
        let nu = self.bin_yields(params, true);
        let t = self.mc_error(&self.cell_coeffs(params));
        let mut mu_nll = 0.0;
        for j in 0..self.bins.len() {
            let x_j = self.bb_frozen[j].unwrap_or(self.bb_gobs[j]);
            if !self.channel_mask[j] {
                let mu = nu[j] + t[j] * x_j;
                let n = self.n_obs[j];
                mu_nll += if n > 0.0 {
                    mu - n * mu.max(1e-9).ln()
                } else {
                    mu.max(0.0)
                };
            }
            if self.bb[j] {
                match self.mc_stat_model {
                    McStatModel::GaussianBbLite => {
                        mu_nll += 0.5 * (x_j - self.bb_gobs[j]).powi(2);
                    }
                    McStatModel::GammaBbLite => {
                        if t[j] > 0.0 && nu[j] > 0.0 {
                            let s = nu[j] / t[j];
                            let m = s * s;
                            let g = self.bb_gobs[j];
                            let beta_g = 1.0 + g / s;
                            let beta = 1.0 + x_j / s;
                            if beta > 0.0 {
                                mu_nll += if beta_g > 0.0 {
                                    m * gamma_kl(beta, beta_g, (x_j - g) / s)
                                } else {
                                    m * beta
                                };
                            } else if !(beta == 0.0 && beta_g <= 0.0) {
                                mu_nll = f64::INFINITY;
                            }
                        }
                    }
                }
            }
        }
        let saved = self.with_mc_stats_off();
        let (with_constraints, no_constraints) =
            (saved.nll(params), saved.nll_without_constraints(params));
        mu_nll + with_constraints - no_constraints
    }

    fn with_mc_stats_off(&self) -> Model {
        let mut m = self.clone();
        m.bb = vec![false; self.bins.len()];
        m
    }

    fn nll_without_constraints(&self, params: &[f64]) -> f64 {
        let nu = self.bin_yields(params, true);
        (0..self.bins.len())
            .filter(|&j| !self.channel_mask[j])
            .map(|j| {
                nu[j]
                    - if self.n_obs[j] > 0.0 {
                        self.n_obs[j] * nu[j].max(1e-300).ln()
                    } else {
                        0.0
                    }
            })
            .sum()
    }

    /// Sum of per-bin saturated Poisson offsets $\sum_{b \text{ unmasked},\, n_b > 0} (n_b - n_b \ln n_b)$
    /// (`REV-NUM-01`).
    ///
    /// Subtracting this constant from raw Poisson NLL yields the exact Poisson deviance (minimum `0.0`
    /// at $\mu_b = n_b$). Use [`Model::nll_saturated`] to compute the deviance per bin directly without
    /// catastrophic floating-point cancellation at $n_b \sim 10^8$.
    pub fn saturated_nll_offset(&self) -> f64 {
        (0..self.bins.len())
            .filter(|&j| !self.channel_mask[j] && self.n_obs[j] > 0.0)
            .map(|j| {
                let n = self.n_obs[j];
                n - n * n.ln()
            })
            .sum()
    }

    /// Allocate a reusable [`NllScratch`] buffer sized for this model (`ARCH-01`).
    ///
    /// Pass it to [`Self::nll_with_scratch`], [`Self::nll_and_grad_with_scratch`],
    /// [`Self::nll_with_data_and_scratch`], or [`Self::nll_and_grad_with_data_and_scratch`]
    /// to eliminate repeated intermediate heap allocations inside tight optimization or scan loops.
    pub fn new_scratch(&self) -> NllScratch {
        NllScratch::for_model(self)
    }

    /// Allocate a reusable [`DualScratch`] buffer sized for this model (`PROP-07`).
    ///
    /// Pass it to [`Self::eval_dual_with_scratch`] or [`Self::eval_dual_with_data_and_scratch`]
    /// (e.g. inside `rayon::map_init` for parallel exact Hessians or serial PCG loops) to
    /// eliminate repeated intermediate `Dual` heap allocations.
    pub fn new_dual_scratch(&self) -> DualScratch {
        DualScratch::for_model(self)
    }

    /// Saturated Poisson NLL at `params` (`REV-NUM-01`): mathematically equal to
    /// `self.nll(params) - self.saturated_nll_offset()`, evaluated per bin via the cancellation-free
    /// deviance $n_b\,\phi((\mu_b - n_b)/n_b)$ so high-count bins ($n_b \sim 10^8$) retain full precision.
    pub fn nll_saturated(&self, params: &[f64]) -> f64 {
        let mut scratch = NllScratch::for_model(self);
        self.eval_nll_only_with_data(
            params,
            &self.n_obs,
            &self.gobs,
            &self.bb_gobs,
            true,
            &mut scratch,
        )
    }

    /// Saturated Poisson NLL at `params` reusing `scratch` (`ARCH-01`, `REV-NUM-01`).
    pub fn nll_saturated_with_scratch(&self, params: &[f64], scratch: &mut NllScratch) -> f64 {
        self.eval_nll_only_with_data(
            params,
            &self.n_obs,
            &self.gobs,
            &self.bb_gobs,
            true,
            scratch,
        )
    }

    /// Saturated Poisson NLL and exact analytic gradient at `params` (`REV-NUM-01`).
    pub fn nll_and_grad_saturated(&self, params: &[f64]) -> (f64, Vec<f64>) {
        let mut scratch = NllScratch::for_model(self);
        self.eval_nll_and_grad_with_data(
            params,
            &self.n_obs,
            &self.gobs,
            &self.bb_gobs,
            true,
            &mut scratch,
        )
    }

    /// Saturated Poisson NLL and exact analytic gradient at `params` reusing `scratch` (`ARCH-01`, `REV-NUM-01`).
    pub fn nll_and_grad_saturated_with_scratch(
        &self,
        params: &[f64],
        scratch: &mut NllScratch,
    ) -> (f64, Vec<f64>) {
        self.eval_nll_and_grad_with_data(
            params,
            &self.n_obs,
            &self.gobs,
            &self.bb_gobs,
            true,
            scratch,
        )
    }

    /// The negative log-likelihood at `params`.
    pub fn nll(&self, params: &[f64]) -> f64 {
        let mut scratch = NllScratch::for_model(self);
        self.eval_nll_only_with_data(
            params,
            &self.n_obs,
            &self.gobs,
            &self.bb_gobs,
            false,
            &mut scratch,
        )
    }

    /// The negative log-likelihood at `params` reusing `scratch` (`ARCH-01`).
    pub fn nll_with_scratch(&self, params: &[f64], scratch: &mut NllScratch) -> f64 {
        self.eval_nll_only_with_data(
            params,
            &self.n_obs,
            &self.gobs,
            &self.bb_gobs,
            false,
            scratch,
        )
    }

    /// Evaluate the negative log-likelihood at `params` against an external [`DataOverlay`]
    /// with **zero `Model` clone** (`ARCH-01`).
    pub fn nll_with_data(&self, params: &[f64], data: &DataOverlay) -> f64 {
        let mut scratch = NllScratch::for_model(self);
        self.nll_with_data_and_scratch(params, data, &mut scratch)
    }

    /// Evaluate the negative log-likelihood at `params` against an external [`DataOverlay`]
    /// reusing `scratch` with **zero `Model` clone** (`ARCH-01`).
    pub fn nll_with_data_and_scratch(
        &self,
        params: &[f64],
        data: &DataOverlay,
        scratch: &mut NllScratch,
    ) -> f64 {
        if data.n_obs.len() != self.structure.bins.len()
            || data.gobs.len() != self.names.len()
            || data.bb_gobs.len() != self.structure.bins.len()
        {
            return f64::NAN;
        }
        self.eval_nll_only_with_data(
            params,
            &data.n_obs,
            &data.gobs,
            &data.bb_gobs,
            false,
            scratch,
        )
    }

    /// The negative log-likelihood at `params` and its gradient. A point where an unmasked bin that observes events
    /// expects none (or fewer) gives an infinite NLL and a zero gradient.
    pub fn nll_and_grad(&self, params: &[f64]) -> (f64, Vec<f64>) {
        let mut scratch = NllScratch::for_model(self);
        self.eval_nll_and_grad_with_data(
            params,
            &self.n_obs,
            &self.gobs,
            &self.bb_gobs,
            false,
            &mut scratch,
        )
    }

    /// The negative log-likelihood and exact analytic gradient at `params` reusing `scratch` (`ARCH-01`).
    pub fn nll_and_grad_with_scratch(
        &self,
        params: &[f64],
        scratch: &mut NllScratch,
    ) -> (f64, Vec<f64>) {
        self.eval_nll_and_grad_with_data(
            params,
            &self.n_obs,
            &self.gobs,
            &self.bb_gobs,
            false,
            scratch,
        )
    }

    /// Evaluate the negative log-likelihood and exact analytic gradient at `params` against an external
    /// [`DataOverlay`] with **zero `Model` clone** (`ARCH-01`).
    pub fn nll_and_grad_with_data(&self, params: &[f64], data: &DataOverlay) -> (f64, Vec<f64>) {
        let mut scratch = NllScratch::for_model(self);
        self.nll_and_grad_with_data_and_scratch(params, data, &mut scratch)
    }

    /// Evaluate the negative log-likelihood and exact analytic gradient at `params` against an external
    /// [`DataOverlay`] reusing `scratch` with **zero `Model` clone** (`ARCH-01`).
    pub fn nll_and_grad_with_data_and_scratch(
        &self,
        params: &[f64],
        data: &DataOverlay,
        scratch: &mut NllScratch,
    ) -> (f64, Vec<f64>) {
        if data.n_obs.len() != self.structure.bins.len()
            || data.gobs.len() != self.names.len()
            || data.bb_gobs.len() != self.structure.bins.len()
        {
            return (f64::NAN, vec![0.0; params.len()]);
        }
        self.eval_nll_and_grad_with_data(
            params,
            &data.n_obs,
            &data.gobs,
            &data.bb_gobs,
            false,
            scratch,
        )
    }

    // ---- Shared Generic-Scalar Yield & BB-Lite Kernel (ARCH-02) ----

    /// Single shared forward yield pass in generic scalar `S` (`f64` or [`Dual`]), populating `fwd`
    /// (including `fwd.f_log` for callers such as `differentiable.rs`) with zero per-call heap
    /// allocations once `fwd` has capacity.
    pub(crate) fn eval_yield_forward_into<S: YieldScalar>(
        &self,
        params: &[S],
        fwd: &mut YieldForward<S>,
    ) {
        self.eval_yield_forward_inner(params, fwd, true);
    }

    /// Hot-path variant of [`Self::eval_yield_forward_into`] that skips materializing `fwd.f_log`
    /// when `LnnGroups` compression is active (`PROP-02`).
    pub(crate) fn eval_yield_forward_fast_into<S: YieldScalar>(
        &self,
        params: &[S],
        fwd: &mut YieldForward<S>,
    ) {
        self.eval_yield_forward_inner(params, fwd, false);
    }

    fn eval_yield_forward_inner<S: YieldScalar>(
        &self,
        params: &[S],
        fwd: &mut YieldForward<S>,
        populate_f_log: bool,
    ) {
        let st = &self.structure;
        let n_cells = st.cells.len();
        let n_bins = st.bins.len();

        // 1. Asymmetric lnN log-factors & interpolation coefficients
        fwd.coeffs.clear();
        fwd.coeffs.reserve(st.n_lnn);
        for &theta in &params[..st.n_lnn] {
            fwd.coeffs.push(theta.lnn_coeffs());
        }
        if let Some(groups) = self.lnn_groups.as_deref() {
            fwd.group_buf.clear();
            fwd.group_buf.resize(groups.num_groups, S::ZERO);
            for (col, c) in groups.cols.iter().zip(&fwd.coeffs) {
                if c.interior {
                    for ((&g, &avg), &hd) in col.cells.iter().zip(&col.avg).zip(&col.halfdiff) {
                        fwd.group_buf[g as usize] += c.a.scale_f64(avg) + c.b.scale_f64(hd);
                    }
                } else if c.upper {
                    for (&g, &lk) in col.cells.iter().zip(&col.log_hi) {
                        fwd.group_buf[g as usize] += c.c.scale_f64(lk);
                    }
                } else {
                    for (&g, &lk) in col.cells.iter().zip(&col.log_lo) {
                        fwd.group_buf[g as usize] += c.d.scale_f64(lk);
                    }
                }
            }
            if populate_f_log {
                fwd.f_log.clear();
                fwd.f_log.resize(n_cells, S::ZERO);
                for (i, &g) in groups.cell_group.iter().enumerate() {
                    if g != u32::MAX {
                        fwd.f_log[i] = fwd.group_buf[g as usize];
                    }
                }
                if groups.has_zero_rate_lnn {
                    for (col, c) in st.lnn.iter().zip(&fwd.coeffs) {
                        if c.interior {
                            for ((&cell, &avg), &hd) in
                                col.cells.iter().zip(&col.avg).zip(&col.halfdiff)
                            {
                                let ci = cell as usize;
                                if st.rate[ci] == 0.0 {
                                    fwd.f_log[ci] += c.a.scale_f64(avg) + c.b.scale_f64(hd);
                                }
                            }
                        } else if c.upper {
                            for (&cell, &lk) in col.cells.iter().zip(&col.log_hi) {
                                let ci = cell as usize;
                                if st.rate[ci] == 0.0 {
                                    fwd.f_log[ci] += c.c.scale_f64(lk);
                                }
                            }
                        } else {
                            for (&cell, &lk) in col.cells.iter().zip(&col.log_lo) {
                                let ci = cell as usize;
                                if st.rate[ci] == 0.0 {
                                    fwd.f_log[ci] += c.d.scale_f64(lk);
                                }
                            }
                        }
                    }
                }
            }
            for fg in &mut fwd.group_buf {
                *fg = fg.exp();
            }
            fwd.base.clear();
            fwd.base.reserve(n_cells);
            for i in 0..n_cells {
                let r = st.rate[i];
                if r == 0.0 {
                    fwd.base.push(S::ZERO);
                } else {
                    let g = groups.cell_group[i];
                    if g == u32::MAX {
                        fwd.base.push(S::from_f64(r));
                    } else {
                        fwd.base.push(fwd.group_buf[g as usize].scale_f64(r));
                    }
                }
            }
        } else {
            fwd.f_log.clear();
            fwd.f_log.resize(n_cells, S::ZERO);
            for (col, c) in st.lnn.iter().zip(&fwd.coeffs) {
                if c.interior {
                    for ((&cell, &avg), &hd) in col.cells.iter().zip(&col.avg).zip(&col.halfdiff) {
                        fwd.f_log[cell as usize] += c.a.scale_f64(avg) + c.b.scale_f64(hd);
                    }
                } else if c.upper {
                    for (&cell, &lk) in col.cells.iter().zip(&col.log_hi) {
                        fwd.f_log[cell as usize] += c.c.scale_f64(lk);
                    }
                } else {
                    for (&cell, &lk) in col.cells.iter().zip(&col.log_lo) {
                        fwd.f_log[cell as usize] += c.d.scale_f64(lk);
                    }
                }
            }

            fwd.base.clear();
            fwd.base.reserve(n_cells);
            for i in 0..n_cells {
                let r = st.rate[i];
                fwd.base.push(if r == 0.0 {
                    S::ZERO
                } else {
                    fwd.f_log[i].exp().scale_f64(r)
                });
            }
        }

        // 2. Formula rateParams & plain rateParams
        fwd.formula_evals.clear();
        fwd.formula_evals.reserve(st.formulas.len());
        for fm in &st.formulas {
            fwd.arg_buf.clear();
            fwd.arg_buf.extend(fm.args.iter().map(|&k| params[k]));
            fwd.formula_evals
                .push(S::eval_expr_grad(&fm.expr, &fwd.arg_buf));
        }

        if st.formulas.is_empty() {
            fwd.cell_formulas.clear();
        } else {
            if fwd.cell_formulas.len() != n_cells {
                fwd.cell_formulas.resize_with(n_cells, Vec::new);
            }
            for cf in &mut fwd.cell_formulas {
                cf.clear();
            }
            for (fi, fm) in st.formulas.iter().enumerate() {
                for &cell in &fm.cells {
                    fwd.cell_formulas[cell].push(fi);
                }
            }
        }

        let rp = &params[st.n_lnn..st.n_lnn + st.n_rp];
        fwd.rp_factor.clear();
        fwd.rp_factor.reserve(n_cells);
        for js in &st.cell_rate_params {
            fwd.rp_factor
                .push(js.iter().fold(S::ONE, |acc, &j| acc * rp[j]));
        }
        for (fi, fm) in st.formulas.iter().enumerate() {
            let fv = fwd.formula_evals[fi].0;
            for &i in &fm.cells {
                fwd.rp_factor[i] = fwd.rp_factor[i] * fv;
            }
        }

        // 3. Yield expressions & physics-model yield scales
        fwd.ye_evals.clear();
        fwd.ye_evals.reserve(st.yield_exprs.len());
        for ye in &st.yield_exprs {
            fwd.arg_buf.clear();
            fwd.arg_buf.extend(ye.args.iter().map(|&k| params[k]));
            fwd.ye_evals.push(S::eval_expr_grad(&ye.expr, &fwd.arg_buf));
        }
        fwd.scale_vec.clear();
        fwd.scale_vec.reserve(n_cells);
        for &ys in &st.cell_yield_scale {
            let sc = match ys {
                YieldScale::One => S::ONE,
                YieldScale::Param(k) => params[k],
                YieldScale::Expr(e) => fwd.ye_evals[e].0,
            };
            fwd.scale_vec.push(sc);
        }

        fwd.nu_c.clear();
        fwd.nu_c.reserve(n_cells);
        for i in 0..n_cells {
            fwd.nu_c
                .push(fwd.base[i] * fwd.rp_factor[i] * fwd.scale_vec[i]);
        }

        // 4. Templates (vertical / shapeN morphing) & per-process cell_stats
        fwd.shape_tmpl.clear();
        fwd.shape_tmpl.resize(n_cells, S::ONE);
        if fwd.tmpl_states.len() != st.templates.len() {
            fwd.tmpl_states
                .resize_with(st.templates.len(), TemplateForwardState::default);
        }
        fwd.tmpl_has_morphs.clear();
        fwd.tmpl_has_morphs.reserve(st.templates.len());
        for (ti, t) in st.templates.iter().enumerate() {
            if t.morphs.is_empty() {
                t.eval_shape_scalar_into(params, &mut fwd.shape_tmpl, &mut fwd.tmpl_buf);
                fwd.tmpl_has_morphs.push(false);
            } else {
                t.forward_scalar_into(params, &mut fwd.shape_tmpl, &mut fwd.tmpl_states[ti]);
                fwd.tmpl_has_morphs.push(true);
            }
        }

        fwd.shape.clear();
        fwd.shape.extend_from_slice(&fwd.shape_tmpl);
        if st.cell_stats.is_empty() {
            fwd.stat_factor.clear();
        } else {
            fwd.stat_factor.clear();
            fwd.stat_factor.resize(n_cells, S::ONE);
            for s in &st.cell_stats {
                match s.poisson {
                    Some(n) => {
                        if n > 0.0 {
                            let fac = params[s.param].scale_f64(1.0 / n);
                            fwd.shape[s.cell] = fwd.shape[s.cell] * fac;
                            fwd.stat_factor[s.cell] = fwd.stat_factor[s.cell] * fac;
                        } else {
                            fwd.shape[s.cell] = S::ZERO;
                            fwd.stat_factor[s.cell] = S::ZERO;
                        }
                    }
                    None => {
                        fwd.shape[s.cell] += params[s.param].scale_f64(st.rel_err[s.cell]);
                    }
                }
            }
        }

        // 5. Bin raw yields V_b and MC errors T_b
        fwd.nu_b.clear();
        fwd.nu_b.resize(n_bins, S::ZERO);
        let any_bb = self.bb.iter().any(|&b| b);
        fwd.t2_b.clear();
        if any_bb {
            fwd.t2_b.resize(n_bins, S::ZERO);
        }
        for i in 0..n_cells {
            let b = st.cell_bin[i];
            fwd.nu_b[b] += fwd.nu_c[i] * fwd.shape[i];
            if any_bb && self.bb[b] && st.rel_err[i] != 0.0 {
                let scaled = fwd.nu_c[i].scale_f64(st.rel_err[i]);
                fwd.t2_b[b] += scaled.sq();
            }
        }
        fwd.t_b.clear();
        fwd.t_b.resize(n_bins, S::ZERO);
        if any_bb {
            for j in 0..n_bins {
                if self.bb[j] && fwd.t2_b[j].primal() > 0.0 {
                    fwd.t_b[j] = fwd.t2_b[j].sqrt();
                }
            }
        }
    }

    /// Single shared per-bin Barlow–Beeston-lite & Poisson data NLL + adjoint evaluation in
    /// generic scalar `S` (`f64` for `model.rs`, [`Dual`] for `krylov.rs`) (`ARCH-02`, `INF-08`).
    pub(crate) fn eval_bb_bins_scalar_into<S: YieldScalar>(
        &self,
        nu_b: &[S],
        t_b: &[S],
        n_obs: &[f64],
        bb_gobs: &[f64],
        saturated: bool,
        out: &mut BbBinEval<S>,
    ) -> Result<(), ()> {
        let n_bins = self.structure.bins.len();
        out.nll = 0.0;
        out.data_fisher_var = 0.0;
        out.gamma_mc_quad = 0.0;
        out.x_b.clear();
        out.x_b.resize(n_bins, S::ZERO);
        out.d_nll_dv.clear();
        out.d_nll_dv.resize(n_bins, S::ZERO);
        out.d_nll_dt.clear();
        out.d_nll_dt.resize(n_bins, S::ZERO);
        out.bb_active.clear();
        out.bb_active.resize(n_bins, false);
        out.bb_pinned_zero.clear();
        out.bb_pinned_zero.resize(n_bins, false);
        out.bb_impact.clear();
        out.bb_impact.resize(n_bins, 0.0);
        out.bb_gobs_sigma.clear();
        out.bb_gobs_sigma.resize(n_bins, 1.0);

        match self.mc_stat_model {
            McStatModel::GaussianBbLite => {
                for j in 0..n_bins {
                    let n = n_obs[j];
                    let g_val = bb_gobs[j];
                    let masked = self.channel_mask[j];
                    if self.bb[j] {
                        let sens = self.bb_bin_sensitivity_with_data(
                            j,
                            nu_b[j].primal(),
                            t_b[j].primal(),
                            n,
                            g_val,
                            false,
                        );
                        let x_tan = sens.dx_dv * nu_b[j].tangent() + sens.dx_dt * t_b[j].tangent();
                        out.x_b[j] = S::from_primal_tangent(sens.x, x_tan);
                        out.bb_active[j] = sens.active;
                        out.bb_pinned_zero[j] = sens.pinned_zero;
                        if sens.active || sens.pinned_zero {
                            out.bb_impact[j] = out.x_b[j].tangent();
                        }
                    }

                    let mut mu = nu_b[j] + t_b[j] * out.x_b[j];
                    let mut clamped_zero = false;
                    if !masked {
                        if !mu.primal().is_finite() {
                            return Err(());
                        }
                        if n == 0.0 {
                            if out.bb_pinned_zero[j] {
                                mu = S::ZERO;
                            } else {
                                let bb_unfrozen_roundoff = self.bb[j]
                                    && self.bb_frozen[j].is_none()
                                    && nu_b[j].primal() >= 0.0
                                    && mu.primal()
                                        >= -1e-12
                                            * (nu_b[j].primal().abs()
                                                + t_b[j].primal() * out.x_b[j].primal().abs())
                                            .max(1.0);
                                if mu.primal() < 0.0 && !bb_unfrozen_roundoff {
                                    clamped_zero = true;
                                }
                                if mu.primal() < 0.0 {
                                    mu = S::ZERO;
                                }
                            }
                        } else if mu.primal() <= 0.0 {
                            return Err(());
                        }

                        out.nll += data_bin_nll(mu.primal(), n, saturated);
                        if !clamped_zero && !out.bb_pinned_zero[j] && mu.primal() > 0.0 {
                            let md = mu.tangent();
                            if md != 0.0 {
                                out.data_fisher_var += (md * md) / mu.primal();
                            }
                        }
                    }
                    if self.bb[j] {
                        out.nll += 0.5 * (out.x_b[j].primal() - g_val).powi(2);
                    }

                    let p = if masked || clamped_zero {
                        S::ZERO
                    } else if out.bb_pinned_zero[j] {
                        -(out.x_b[j] - S::from_f64(g_val)) / t_b[j]
                    } else if n == 0.0 {
                        S::ONE
                    } else {
                        S::ONE - S::from_f64(n) / mu
                    };
                    out.d_nll_dv[j] = p;
                    out.d_nll_dt[j] = p * out.x_b[j];
                }
            }
            McStatModel::GammaBbLite => {
                for j in 0..n_bins {
                    let v_d = nu_b[j];
                    let t_d = t_b[j];
                    let n = n_obs[j];
                    let masked = self.channel_mask[j];

                    if !self.bb[j] || t_d.primal() <= 0.0 {
                        if masked {
                            continue;
                        }
                        if !v_d.primal().is_finite() {
                            return Err(());
                        }
                        if n == 0.0 {
                            if v_d.primal() > 0.0 {
                                out.nll += v_d.primal();
                                let vd = v_d.tangent();
                                if vd != 0.0 {
                                    out.data_fisher_var += (vd * vd) / v_d.primal();
                                }
                                out.d_nll_dv[j] = S::ONE;
                            }
                        } else if v_d.primal() <= 0.0 {
                            return Err(());
                        } else {
                            out.nll += data_bin_nll(v_d.primal(), n, saturated);
                            let vd = v_d.tangent();
                            if vd != 0.0 {
                                out.data_fisher_var += (vd * vd) / v_d.primal();
                            }
                            out.d_nll_dv[j] = S::ONE - S::from_f64(n) / v_d;
                        }
                        continue;
                    }

                    if !v_d.primal().is_finite() || !t_d.primal().is_finite() {
                        return Err(());
                    }
                    if v_d.primal() <= 0.0 {
                        if !masked && n > 0.0 {
                            return Err(());
                        }
                        continue;
                    }

                    let s = v_d / t_d;
                    let m = s.sq();
                    let g_val = bb_gobs[j];
                    let g_d = S::from_f64(g_val);
                    let beta_g = S::ONE + g_d / s;

                    let (beta, delta, fixed_x_opt) = if let Some(x_f) = self.bb_frozen[j] {
                        let xf = S::from_f64(x_f);
                        out.x_b[j] = xf;
                        (S::ONE + xf / s, S::from_f64(x_f - g_val) / s, Some(x_f))
                    } else if masked {
                        let (lo, hi) = self.bb_effective_bounds(j);
                        let clamped =
                            (lo.is_finite() && g_val < lo) || (hi.is_finite() && g_val > hi);
                        if clamped {
                            let x_c = g_val.clamp(lo, hi);
                            let xc = S::from_f64(x_c);
                            out.x_b[j] = xc;
                            (S::ONE + xc / s, S::from_f64(x_c - g_val) / s, Some(x_c))
                        } else {
                            out.x_b[j] = g_d;
                            if beta_g.primal() > 0.0 {
                                out.bb_gobs_sigma[j] = (m.primal() * beta_g.primal()).sqrt();
                            } else {
                                out.bb_gobs_sigma[j] = 0.0;
                            }
                            continue;
                        }
                    } else {
                        let (lo, hi) = self.bb_effective_bounds(j);
                        if beta_g.primal() > 0.0 {
                            let delta_free = (S::from_f64(n) - v_d * beta_g) / (v_d + m);
                            let x_free = s * delta_free + g_d;
                            let clamped = (lo.is_finite() && x_free.primal() < lo)
                                || (hi.is_finite() && x_free.primal() > hi);
                            if clamped {
                                let x_c = x_free.primal().clamp(lo, hi);
                                let xc = S::from_f64(x_c);
                                out.x_b[j] = xc;
                                (S::ONE + xc / s, S::from_f64(x_c - g_val) / s, Some(x_c))
                            } else {
                                out.x_b[j] = x_free;
                                out.bb_active[j] = true;
                                (beta_g + delta_free, delta_free, None)
                            }
                        } else {
                            let beta_free = S::from_f64(n) / (v_d + m);
                            let x_free = s * (beta_free - S::ONE);
                            let clamped = (lo.is_finite() && x_free.primal() < lo)
                                || (hi.is_finite() && x_free.primal() > hi);
                            if clamped {
                                let x_c = x_free.primal().clamp(lo, hi);
                                let xc = S::from_f64(x_c);
                                out.x_b[j] = xc;
                                (S::ONE + xc / s, S::from_f64(x_c - g_val) / s, Some(x_c))
                            } else {
                                out.x_b[j] = x_free;
                                out.bb_active[j] = n > 0.0;
                                (beta_free, S::ZERO, None)
                            }
                        }
                    };

                    if !beta.primal().is_finite() {
                        return Err(());
                    }
                    if beta.primal() <= 0.0 {
                        if (!masked && n > 0.0) || beta_g.primal() > 0.0 || beta.primal() < 0.0 {
                            return Err(());
                        }
                        continue;
                    }

                    let d_data_dv = if masked {
                        S::ZERO
                    } else {
                        let mu = v_d * beta;
                        out.nll += data_bin_nll(mu.primal(), n, saturated);
                        if mu.primal() > 0.0 {
                            let md = mu.tangent();
                            if md != 0.0 {
                                out.data_fisher_var += (md * md) / mu.primal();
                            }
                        }
                        if n > 0.0 {
                            beta - S::from_f64(n) / v_d
                        } else {
                            beta
                        }
                    };

                    let ds_mc = if beta_g.primal() > 0.0 {
                        let kl = S::gamma_kl(beta, beta_g, delta);
                        out.nll += m.primal() * kl.primal();
                        let sigma_obs = (m.primal() * beta_g.primal()).sqrt();
                        out.bb_gobs_sigma[j] = sigma_obs;
                        if out.bb_active[j] {
                            let d_log_ratio =
                                beta.tangent() / beta.primal() - beta_g.tangent() / beta_g.primal();
                            let imp = sigma_obs * d_log_ratio;
                            out.bb_impact[j] = imp;
                            out.gamma_mc_quad += imp * imp;
                        }
                        (s * kl).scale_f64(2.0)
                            + S::safe_ln_ratio(beta, beta_g, delta).scale_f64(g_val)
                    } else {
                        out.nll += m.primal() * beta.primal();
                        out.bb_gobs_sigma[j] = 0.0;
                        (s * beta).scale_f64(2.0)
                    };

                    let ds_tot = if let Some(x_fix) = fixed_x_opt {
                        let m_obs = if beta_g.primal() > 0.0 {
                            m * beta_g
                        } else {
                            S::ZERO
                        };
                        let dl_dbeta = if masked {
                            m - m_obs / beta
                        } else {
                            (v_d + m) - (S::from_f64(n) + m_obs) / beta
                        };
                        ds_mc - dl_dbeta * (S::from_f64(x_fix) / m)
                    } else {
                        ds_mc
                    };

                    out.d_nll_dv[j] = d_data_dv + ds_tot / t_d;
                    out.d_nll_dt[j] = -(s * ds_tot) / t_d;
                }
            }
        }
        Ok(())
    }

    /// Single shared reverse-mode adjoint pass in generic scalar `S` (`f64` for `model.rs`,
    /// [`Dual`] for `krylov.rs`) accumulating per-parameter gradients/HVPs into `grad_out` (`ARCH-02`).
    pub(crate) fn yield_reverse_pass_into<S: YieldScalar>(
        &self,
        fwd: &YieldForward<S>,
        params: &[S],
        dv_bins: &[S],
        dt_bins: &[S],
        rev: &mut YieldReverseScratch<S>,
        grad_out: &mut [S],
    ) {
        let st = &self.structure;
        let n_cells = st.cells.len();

        rev.g_nu.clear();
        rev.g_nu.reserve(n_cells);
        rev.w_cell.clear();
        rev.w_cell.reserve(n_cells);
        for i in 0..n_cells {
            let b = st.cell_bin[i];
            let dv = dv_bins[b];
            let dt = dt_bins[b];
            let g_i = if dv.is_zero() && dt.is_zero() {
                S::ZERO
            } else {
                let d_t = if !dt.is_zero()
                    && self.bb[b]
                    && fwd.t_b[b].primal() > 0.0
                    && st.rel_err[i] != 0.0
                {
                    fwd.nu_c[i].scale_f64(st.rel_err[i] * st.rel_err[i]) / fwd.t_b[b]
                } else {
                    S::ZERO
                };
                dv * fwd.shape[i] + dt * d_t
            };
            rev.g_nu.push(g_i);
            rev.w_cell.push(g_i * fwd.nu_c[i]);
        }

        // lnN gradients / HVPs (using signature-group compression when active, PROP-02)
        if let Some(groups) = self.lnn_groups.as_deref() {
            rev.w_group.clear();
            rev.w_group.resize(groups.num_groups, S::ZERO);
            // Deterministic ascending-cell summation into w_group[g]
            for (i, &g) in groups.cell_group.iter().enumerate() {
                if g != u32::MAX {
                    rev.w_group[g as usize] += rev.w_cell[i];
                }
            }
            for (k, (col, c)) in groups.cols.iter().zip(&fwd.coeffs).enumerate() {
                if c.interior {
                    let mut avg_w = S::ZERO;
                    let mut hd_w = S::ZERO;
                    for ((&g, &avg), &hd) in col.cells.iter().zip(&col.avg).zip(&col.halfdiff) {
                        let wg = rev.w_group[g as usize];
                        avg_w += wg.scale_f64(avg);
                        hd_w += wg.scale_f64(hd);
                    }
                    grad_out[k] += avg_w * c.da + hd_w * c.db;
                } else if c.upper {
                    let mut acc = S::ZERO;
                    for (&g, &lk) in col.cells.iter().zip(&col.log_hi) {
                        acc += rev.w_group[g as usize].scale_f64(lk);
                    }
                    grad_out[k] += acc * c.dc;
                } else {
                    let mut acc = S::ZERO;
                    for (&g, &lk) in col.cells.iter().zip(&col.log_lo) {
                        acc += rev.w_group[g as usize].scale_f64(lk);
                    }
                    grad_out[k] += acc * c.dd;
                }
            }
        } else {
            for (k, (col, c)) in st.lnn.iter().zip(&fwd.coeffs).enumerate() {
                if c.interior {
                    let mut avg_w = S::ZERO;
                    let mut hd_w = S::ZERO;
                    for ((&cell, &avg), &hd) in col.cells.iter().zip(&col.avg).zip(&col.halfdiff) {
                        let wc = rev.w_cell[cell as usize];
                        avg_w += wc.scale_f64(avg);
                        hd_w += wc.scale_f64(hd);
                    }
                    grad_out[k] += avg_w * c.da + hd_w * c.db;
                } else if c.upper {
                    let mut acc = S::ZERO;
                    for (&cell, &lk) in col.cells.iter().zip(&col.log_hi) {
                        acc += rev.w_cell[cell as usize].scale_f64(lk);
                    }
                    grad_out[k] += acc * c.dc;
                } else {
                    let mut acc = S::ZERO;
                    for (&cell, &lk) in col.cells.iter().zip(&col.log_lo) {
                        acc += rev.w_cell[cell as usize].scale_f64(lk);
                    }
                    grad_out[k] += acc * c.dd;
                }
            }
        }

        // rateParam gradients / HVPs (zero-safe when rp[j] == 0)
        let rp = &params[st.n_lnn..st.n_lnn + st.n_rp];
        for (j, cells) in st.rate_param_cells.iter().enumerate() {
            let mut sum = S::ZERO;
            for &i in cells {
                let others = st.cell_rate_params[i]
                    .iter()
                    .filter(|&&k| k != j)
                    .fold(S::ONE, |acc, &k| acc * rp[k]);
                let f_prod = if fwd.cell_formulas.is_empty() {
                    S::ONE
                } else {
                    fwd.cell_formulas[i]
                        .iter()
                        .fold(S::ONE, |acc, &fi| acc * fwd.formula_evals[fi].0)
                };
                sum += rev.g_nu[i] * fwd.base[i] * fwd.scale_vec[i] * others * f_prod;
            }
            grad_out[st.n_lnn + j] += sum;
        }

        // Physics-model yield scales (POIs and yield_exprs)
        rev.ye_adjoint.clear();
        rev.ye_adjoint.resize(st.yield_exprs.len(), S::ZERO);
        for i in 0..n_cells {
            match st.cell_yield_scale[i] {
                YieldScale::One => {}
                YieldScale::Param(k) => {
                    grad_out[k] += rev.g_nu[i] * fwd.base[i] * fwd.rp_factor[i];
                }
                YieldScale::Expr(e) => {
                    rev.ye_adjoint[e] += rev.g_nu[i] * fwd.base[i] * fwd.rp_factor[i];
                }
            }
        }
        for (e, &adj) in rev.ye_adjoint.iter().enumerate() {
            if adj.is_zero() {
                continue;
            }
            for (&k, &d) in st.yield_exprs[e].args.iter().zip(&fwd.ye_evals[e].1) {
                grad_out[k] += adj * d;
            }
        }

        // Formula rateParam chain rule
        for (fi, fm) in st.formulas.iter().enumerate() {
            let (fval, ref df) = fwd.formula_evals[fi];
            let mut d_f = S::ZERO;
            for &i in &fm.cells {
                let others = if fval.primal() != 0.0 {
                    fwd.rp_factor[i] / fval
                } else {
                    let rp_prod = st.cell_rate_params[i]
                        .iter()
                        .fold(S::ONE, |acc, &k| acc * rp[k]);
                    let other_f = fwd.cell_formulas[i]
                        .iter()
                        .filter(|&&oj| oj != fi)
                        .fold(S::ONE, |acc, &oj| acc * fwd.formula_evals[oj].0);
                    rp_prod * other_f
                };
                d_f += rev.g_nu[i] * fwd.base[i] * fwd.scale_vec[i] * others;
            }
            for (&k, &d) in fm.args.iter().zip(df) {
                grad_out[k] += d_f * d;
            }
        }

        // Shape systematics: single O(M B) reverse-mode adjoint pass
        for (ti, t) in st.templates.iter().enumerate() {
            if !fwd.tmpl_has_morphs[ti] {
                continue;
            }
            let state = &fwd.tmpl_states[ti];
            rev.hbar.clear();
            rev.hbar.reserve(t.h0.len());
            let mut any_nonzero = false;
            for &c in &t.cells {
                let sf = if fwd.stat_factor.is_empty() {
                    S::ONE
                } else {
                    fwd.stat_factor[c]
                };
                let wb = dv_bins[st.cell_bin[c]] * fwd.nu_c[c] * sf;
                if !wb.is_zero() {
                    any_nonzero = true;
                }
                rev.hbar.push(wb);
            }
            if !any_nonzero {
                continue;
            }
            if state.renormalise {
                let wf = rev
                    .hbar
                    .iter()
                    .zip(&state.f)
                    .fold(S::ZERO, |acc, (&w, &f)| acc + w * f);
                for (ah, &dv) in rev.hbar.iter_mut().zip(&state.dh_dhraw) {
                    *ah = ((*ah - wf) / state.denom) * dv;
                }
            } else {
                for (ah, &dv) in rev.hbar.iter_mut().zip(&state.dh_dhraw) {
                    *ah = (*ah / state.denom) * dv;
                }
            }
            for (m, &s_eff) in t.morphs.iter().zip(&state.morph_s_eff) {
                let mut acc = S::ZERO;
                for ((&ah, &d_b), &s_b) in rev.hbar.iter().zip(&m.diff).zip(&m.sum) {
                    acc += ah * (S::from_f64(d_b) + s_eff.scale_f64(s_b));
                }
                grad_out[m.param] += acc.scale_f64(0.5 * m.scale);
            }
        }

        // Per-process cell_stats reverse pass
        for s in &st.cell_stats {
            let pb = dv_bins[st.cell_bin[s.cell]];
            let nc = fwd.nu_c[s.cell];
            match s.poisson {
                Some(n) => {
                    if n > 0.0 && params[s.param].primal() > 0.0 {
                        grad_out[s.param] += pb * nc * fwd.shape_tmpl[s.cell].scale_f64(1.0 / n);
                    }
                }
                None => {
                    grad_out[s.param] += pb * nc.scale_f64(st.rel_err[s.cell]);
                }
            }
        }
    }

    /// Build the shared sparse analytic yield Jacobian (`cell_dnuc`, `cell_dshape`, `bin_dv`, `bin_dt`)
    /// directly from the generic forward yield kernel (`ARCH-02`, `INF-08`, `INF-15`).
    pub(crate) fn sparse_yield_jacobian(&self, params: &[f64]) -> SparseYieldJacobian {
        let st = &self.structure;
        let n_cells = st.cells.len();
        let n_bins = st.bins.len();
        let mut fwd = YieldForward::<f64>::default();
        self.eval_yield_forward_fast_into(params, &mut fwd);

        let mut cell_dnuc: Vec<Vec<(usize, f64)>> = vec![Vec::new(); n_cells];
        for (k, (col, c)) in st.lnn.iter().zip(&fwd.coeffs).enumerate() {
            if c.interior {
                for ((&cell, &avg), &hd) in col.cells.iter().zip(&col.avg).zip(&col.halfdiff) {
                    let ci = cell as usize;
                    cell_dnuc[ci].push((k, fwd.nu_c[ci] * (avg * c.da + hd * c.db)));
                }
            } else {
                let (lks, slope) = if c.upper {
                    (&col.log_hi, c.dc)
                } else {
                    (&col.log_lo, c.dd)
                };
                for (&cell, &lk) in col.cells.iter().zip(lks) {
                    let ci = cell as usize;
                    cell_dnuc[ci].push((k, fwd.nu_c[ci] * lk * slope));
                }
            }
        }

        let rp = &params[st.n_lnn..st.n_lnn + st.n_rp];
        for (j, cells) in st.rate_param_cells.iter().enumerate() {
            let param = st.n_lnn + j;
            for &i in cells {
                let others: f64 = st.cell_rate_params[i]
                    .iter()
                    .filter(|&&k| k != j)
                    .map(|&k| rp[k])
                    .product();
                let f_prod: f64 = if fwd.cell_formulas.is_empty() {
                    1.0
                } else {
                    fwd.cell_formulas[i]
                        .iter()
                        .map(|&fi| fwd.formula_evals[fi].0)
                        .product()
                };
                cell_dnuc[i].push((param, fwd.base[i] * fwd.scale_vec[i] * others * f_prod));
            }
        }

        for (i, dnuc_i) in cell_dnuc.iter_mut().enumerate().take(n_cells) {
            match st.cell_yield_scale[i] {
                YieldScale::One => {}
                YieldScale::Param(k) => {
                    dnuc_i.push((k, fwd.base[i] * fwd.rp_factor[i]));
                }
                YieldScale::Expr(e) => {
                    let coeff = fwd.base[i] * fwd.rp_factor[i];
                    for (&k, &d) in st.yield_exprs[e].args.iter().zip(&fwd.ye_evals[e].1) {
                        if d != 0.0 {
                            dnuc_i.push((k, coeff * d));
                        }
                    }
                }
            }
        }

        for (fi, fm) in st.formulas.iter().enumerate() {
            let (fval, ref df) = fwd.formula_evals[fi];
            for &i in &fm.cells {
                let others = if fval != 0.0 {
                    fwd.rp_factor[i] / fval
                } else {
                    let rp_prod: f64 = st.cell_rate_params[i].iter().map(|&k| rp[k]).product();
                    let other_f: f64 = fwd.cell_formulas[i]
                        .iter()
                        .filter(|&&oj| oj != fi)
                        .map(|&oj| fwd.formula_evals[oj].0)
                        .product();
                    rp_prod * other_f
                };
                let coeff = fwd.base[i] * fwd.scale_vec[i] * others;
                for (&k, &d) in fm.args.iter().zip(df) {
                    if d != 0.0 {
                        cell_dnuc[i].push((k, coeff * d));
                    }
                }
            }
        }

        let mut cell_dshape: Vec<Vec<(usize, f64)>> = vec![Vec::new(); n_cells];
        for (ti, t) in st.templates.iter().enumerate() {
            if !fwd.tmpl_has_morphs[ti] {
                continue;
            }
            let state = &fwd.tmpl_states[ti];
            let nb_t = t.h0.len();
            let mut dh_h = vec![0.0; nb_t];
            for (m, &s_eff) in t.morphs.iter().zip(&state.morph_s_eff) {
                let half_scale = 0.5 * m.scale;
                let mut dtotal = 0.0;
                for (b, dh_b) in dh_h.iter_mut().enumerate().take(nb_t) {
                    let v = half_scale * (m.diff[b] + s_eff * m.sum[b]) * state.dh_dhraw[b];
                    *dh_b = v;
                    if state.renormalise {
                        dtotal += v;
                    }
                }
                for (b, &c) in t.cells.iter().enumerate() {
                    let df_b = if state.renormalise {
                        (dh_h[b] - state.f[b] * dtotal) / state.denom
                    } else {
                        dh_h[b] / state.denom
                    };
                    if df_b != 0.0 {
                        let sf = if fwd.stat_factor.is_empty() {
                            1.0
                        } else {
                            fwd.stat_factor[c]
                        };
                        cell_dshape[c].push((m.param, df_b * sf));
                    }
                }
            }
        }

        for s in &st.cell_stats {
            match s.poisson {
                Some(n) => {
                    if n > 0.0 && params[s.param] > 0.0 {
                        cell_dshape[s.cell].push((s.param, fwd.shape_tmpl[s.cell] / n));
                    }
                }
                None => {
                    cell_dshape[s.cell].push((s.param, st.rel_err[s.cell]));
                }
            }
        }

        let y_raw: Vec<f64> = (0..n_cells).map(|i| fwd.nu_c[i] * fwd.shape[i]).collect();
        let share: Vec<f64> = (0..n_cells)
            .map(|i| {
                let b = st.cell_bin[i];
                if self.bb[b] && fwd.t_b[b] > 0.0 {
                    (st.rel_err[i] * fwd.nu_c[i] / fwd.t_b[b]).powi(2)
                } else {
                    0.0
                }
            })
            .collect();

        let mut bin_dv: Vec<Vec<(usize, f64)>> = vec![Vec::new(); n_bins];
        let mut bin_dt: Vec<Vec<(usize, f64)>> = vec![Vec::new(); n_bins];
        for i in 0..n_cells {
            let b = st.cell_bin[i];
            if !self.bb[b] || fwd.t_b[b] <= 0.0 {
                continue;
            }
            let dt_coeff = st.rel_err[i] * st.rel_err[i] * fwd.nu_c[i] / fwd.t_b[b];
            for &(k, dn) in &cell_dnuc[i] {
                bin_dv[b].push((k, dn * fwd.shape[i]));
                if dt_coeff != 0.0 {
                    bin_dt[b].push((k, dt_coeff * dn));
                }
            }
            for &(k, ds) in &cell_dshape[i] {
                bin_dv[b].push((k, fwd.nu_c[i] * ds));
            }
        }

        SparseYieldJacobian {
            nu_c: fwd.nu_c,
            shape: fwd.shape,
            y_raw,
            nu_b: fwd.nu_b,
            t_b: fwd.t_b,
            share,
            cell_dnuc,
            cell_dshape,
            bin_dv,
            bin_dt,
        }
    }

    /// Value-only NLL path (`PERF-06`, `ARCH-01`, `ARCH-02`): reuses all buffers in `scratch` and
    /// shares the exact forward yield, BB-lite, and constraint math while skipping gradient passes.
    fn eval_nll_only_with_data(
        &self,
        params: &[f64],
        n_obs: &[f64],
        gobs: &[f64],
        bb_gobs: &[f64],
        saturated: bool,
        scratch: &mut NllScratch,
    ) -> f64 {
        let st = &self.structure;
        let n_cells = st.cells.len();
        let n_bins = st.bins.len();

        let lnn_groups = self.lnn_groups.as_deref();
        if let Some(groups) = lnn_groups {
            scratch.fwd.group_buf.clear();
            scratch.fwd.group_buf.resize(groups.num_groups, 0.0);
            for (column, &theta) in groups.cols.iter().zip(&params[..st.n_lnn]) {
                if theta.abs() < 0.5 {
                    let b = theta * h(2.0 * theta);
                    for ((&g, &avg), &halfdiff) in
                        column.cells.iter().zip(&column.avg).zip(&column.halfdiff)
                    {
                        scratch.fwd.group_buf[g as usize] += avg * theta + halfdiff * b;
                    }
                } else if theta >= 0.0 {
                    for (&g, &lk) in column.cells.iter().zip(&column.log_hi) {
                        scratch.fwd.group_buf[g as usize] += lk * theta;
                    }
                } else {
                    for (&g, &lk) in column.cells.iter().zip(&column.log_lo) {
                        scratch.fwd.group_buf[g as usize] += lk * theta;
                    }
                }
            }
            for v in &mut scratch.fwd.group_buf {
                *v = v.exp();
            }
        } else {
            scratch.fwd.nu_c.clear();
            scratch.fwd.nu_c.resize(n_cells, 0.0);
            for (column, &theta) in st.lnn.iter().zip(&params[..st.n_lnn]) {
                if theta.abs() < 0.5 {
                    let b = theta * h(2.0 * theta);
                    for ((&cell, &avg), &halfdiff) in
                        column.cells.iter().zip(&column.avg).zip(&column.halfdiff)
                    {
                        scratch.fwd.nu_c[cell as usize] += avg * theta + halfdiff * b;
                    }
                } else if theta >= 0.0 {
                    for (&cell, &lk) in column.cells.iter().zip(&column.log_hi) {
                        scratch.fwd.nu_c[cell as usize] += lk * theta;
                    }
                } else {
                    for (&cell, &lk) in column.cells.iter().zip(&column.log_lo) {
                        scratch.fwd.nu_c[cell as usize] += lk * theta;
                    }
                }
            }
        }

        let has_rp = st.n_rp > 0 || !st.formulas.is_empty();
        if has_rp {
            let rp = &params[st.n_lnn..st.n_lnn + st.n_rp];
            scratch.fwd.rp_factor.clear();
            scratch.fwd.rp_factor.reserve(n_cells);
            for js in &st.cell_rate_params {
                scratch
                    .fwd
                    .rp_factor
                    .push(js.iter().fold(1.0, |prod, &j| prod * rp[j]));
            }
            for fm in &st.formulas {
                scratch.fwd.arg_buf.clear();
                scratch
                    .fwd
                    .arg_buf
                    .extend(fm.args.iter().map(|&k| params[k]));
                let fv = fm.expr.eval_value(&scratch.fwd.arg_buf);
                for &i in &fm.cells {
                    scratch.fwd.rp_factor[i] *= fv;
                }
            }
        }

        if !st.yield_exprs.is_empty() {
            scratch.ye_vals.clear();
            scratch.ye_vals.reserve(st.yield_exprs.len());
            for ye in &st.yield_exprs {
                scratch.fwd.arg_buf.clear();
                scratch
                    .fwd
                    .arg_buf
                    .extend(ye.args.iter().map(|&k| params[k]));
                scratch
                    .ye_vals
                    .push(ye.expr.eval_value(&scratch.fwd.arg_buf));
            }
        }

        if let Some(groups) = lnn_groups {
            scratch.fwd.nu_c.clear();
            scratch.fwd.nu_c.reserve(n_cells);
            for i in 0..n_cells {
                let r = st.rate[i];
                let base = if r == 0.0 {
                    0.0
                } else {
                    let g = groups.cell_group[i];
                    if g == u32::MAX {
                        r
                    } else {
                        r * scratch.fwd.group_buf[g as usize]
                    }
                };
                let rp_i = if has_rp {
                    scratch.fwd.rp_factor[i]
                } else {
                    1.0
                };
                let scale_i = match st.cell_yield_scale[i] {
                    YieldScale::One => 1.0,
                    YieldScale::Param(k) => params[k],
                    YieldScale::Expr(e) => scratch.ye_vals[e],
                };
                scratch.fwd.nu_c.push(base * rp_i * scale_i);
            }
        } else {
            for i in 0..n_cells {
                let base = if st.rate[i] == 0.0 {
                    0.0
                } else {
                    st.rate[i] * scratch.fwd.nu_c[i].exp()
                };
                let rp_i = if has_rp {
                    scratch.fwd.rp_factor[i]
                } else {
                    1.0
                };
                let scale_i = match st.cell_yield_scale[i] {
                    YieldScale::One => 1.0,
                    YieldScale::Param(k) => params[k],
                    YieldScale::Expr(e) => scratch.ye_vals[e],
                };
                scratch.fwd.nu_c[i] = base * rp_i * scale_i;
            }
        }

        let has_shapes = !st.templates.is_empty() || !st.cell_stats.is_empty();
        if has_shapes {
            scratch.fwd.shape.clear();
            scratch.fwd.shape.resize(n_cells, 1.0);
            for t in &st.templates {
                t.eval_shape_scalar_into(params, &mut scratch.fwd.shape, &mut scratch.fwd.tmpl_buf);
            }
            for s in &st.cell_stats {
                match s.poisson {
                    Some(n) => {
                        if n > 0.0 {
                            scratch.fwd.shape[s.cell] *= params[s.param] / n;
                        } else {
                            scratch.fwd.shape[s.cell] = 0.0;
                        }
                    }
                    None => scratch.fwd.shape[s.cell] += params[s.param] * st.rel_err[s.cell],
                }
            }
        }

        let any_bb = self.bb.iter().any(|&b| b);
        scratch.fwd.nu_b.clear();
        scratch.fwd.nu_b.resize(n_bins, 0.0);
        scratch.fwd.t2_b.clear();
        if any_bb {
            scratch.fwd.t2_b.resize(n_bins, 0.0);
        }
        for i in 0..n_cells {
            let b = st.cell_bin[i];
            let c = scratch.fwd.nu_c[i];
            scratch.fwd.nu_b[b] += if has_shapes {
                c * scratch.fwd.shape[i]
            } else {
                c
            };
            if any_bb && self.bb[b] {
                let r = st.rel_err[i] * c;
                scratch.fwd.t2_b[b] += r * r;
            }
        }
        scratch.fwd.t_b.clear();
        scratch.fwd.t_b.resize(n_bins, 0.0);
        if any_bb {
            for j in 0..n_bins {
                if self.bb[j] && scratch.fwd.t2_b[j] > 0.0 {
                    scratch.fwd.t_b[j] = scratch.fwd.t2_b[j].sqrt();
                }
            }
        }

        if self
            .eval_bb_bins_scalar_into(
                &scratch.fwd.nu_b,
                &scratch.fwd.t_b,
                n_obs,
                bb_gobs,
                saturated,
                &mut scratch.bb_eval,
            )
            .is_err()
        {
            return f64::INFINITY;
        }
        let mut nll = scratch.bb_eval.nll;

        for &k in &self.poisson {
            if self.ignored_constraints.contains(&k) {
                continue;
            }
            let (v, g) = (params[k], gobs[k]);
            if v <= 0.0 {
                if g > 0.0 {
                    return f64::INFINITY;
                }
                nll += v;
            } else {
                nll += v - g * v.ln();
            }
        }
        for c in &self.constraints {
            if self.ignored_constraints.contains(&c.index) {
                continue;
            }
            let d = params[c.index] - gobs[c.index];
            let s = if d >= 0.0 { c.sigma_up } else { c.sigma_down };
            nll += 0.5 * (d / s).powi(2);
        }
        for fc in &st.formula_constraints {
            scratch.fwd.arg_buf.clear();
            scratch
                .fwd
                .arg_buf
                .extend(fc.args.iter().map(|&k| params[k]));
            let val = fc.expr.eval_value(&scratch.fwd.arg_buf);
            nll += 0.5 * (val / fc.sigma).powi(2);
        }
        for ex in &st.exotic_constraints {
            let idx = ex.param_idx();
            if self.ignored_constraints.contains(&idx) {
                continue;
            }
            let (enll, _) = ex.nll_and_grad_with_gobs(params[idx], gobs[idx]);
            if !enll.is_finite() {
                return f64::INFINITY;
            }
            nll += enll;
        }
        if !nll.is_finite() {
            return f64::INFINITY;
        }
        nll
    }

    fn eval_nll_and_grad_with_data(
        &self,
        params: &[f64],
        n_obs: &[f64],
        gobs: &[f64],
        bb_gobs: &[f64],
        saturated: bool,
        scratch: &mut NllScratch,
    ) -> (f64, Vec<f64>) {
        self.eval_yield_forward_fast_into(params, &mut scratch.fwd);
        if self
            .eval_bb_bins_scalar_into(
                &scratch.fwd.nu_b,
                &scratch.fwd.t_b,
                n_obs,
                bb_gobs,
                saturated,
                &mut scratch.bb_eval,
            )
            .is_err()
        {
            return (f64::INFINITY, vec![0.0; params.len()]);
        }

        let mut nll = scratch.bb_eval.nll;
        let mut grad = vec![0.0; params.len()];
        self.yield_reverse_pass_into(
            &scratch.fwd,
            params,
            &scratch.bb_eval.d_nll_dv,
            &scratch.bb_eval.d_nll_dt,
            &mut scratch.rev,
            &mut grad,
        );

        let st = &self.structure;
        for &k in &self.poisson {
            if self.ignored_constraints.contains(&k) {
                continue;
            }
            let (v, g) = (params[k], gobs[k]);
            if v <= 0.0 {
                if g > 0.0 {
                    return (f64::INFINITY, vec![0.0; params.len()]);
                }
                nll += v;
                grad[k] += 1.0;
            } else {
                nll += v - g * v.ln();
                grad[k] += 1.0 - g / v;
            }
        }
        for c in &self.constraints {
            if self.ignored_constraints.contains(&c.index) {
                continue;
            }
            let (cnll, cgrad) = c.nll_and_grad(params[c.index], gobs[c.index]);
            nll += cnll;
            grad[c.index] += cgrad;
        }
        for fc in &st.formula_constraints {
            scratch.fwd.arg_buf.clear();
            scratch
                .fwd
                .arg_buf
                .extend(fc.args.iter().map(|&k| params[k]));
            let (val, df) = fc.expr.eval_grad(&scratch.fwd.arg_buf);
            nll += 0.5 * (val / fc.sigma).powi(2);
            let scale = val / (fc.sigma * fc.sigma);
            for (&k, &d) in fc.args.iter().zip(&df) {
                grad[k] += scale * d;
            }
        }
        for ex in &st.exotic_constraints {
            let idx = ex.param_idx();
            if self.ignored_constraints.contains(&idx) {
                continue;
            }
            let (enll, egrad) = ex.nll_and_grad_with_gobs(params[idx], gobs[idx]);
            if !enll.is_finite() || !egrad.is_finite() {
                return (f64::INFINITY, vec![0.0; params.len()]);
            }
            nll += enll;
            grad[idx] += egrad;
        }
        if !nll.is_finite() {
            return (f64::INFINITY, vec![0.0; params.len()]);
        }
        (nll, grad)
    }

    /// Exact single-pass forward-over-reverse `Dual` evaluation returning `(nll, grad, hvp)`
    /// (`H(params) * v`) through the shared `YieldScalar` kernel, covering all binned yields,
    /// templates, BB-lite Schur terms, Gaussian/Poisson/formula constraints, and exotic auxiliary
    /// constraints (`gmM`, `trG`, `unif`, `dFD`, `dFD2`) (`PDF-09`, `ARCH-06`).
    pub fn eval_dual(&self, params: &[f64], v: &[f64]) -> (f64, Vec<f64>, Vec<f64>) {
        let mut scratch = self.new_dual_scratch();
        self.eval_dual_with_data_and_scratch(
            params,
            v,
            &self.n_obs,
            &self.gobs,
            &self.bb_gobs,
            &mut scratch,
        )
    }

    /// Exact single-pass forward-over-reverse `Dual` evaluation reusing `scratch` (`PROP-07`).
    pub fn eval_dual_with_scratch(
        &self,
        params: &[f64],
        v: &[f64],
        scratch: &mut DualScratch,
    ) -> (f64, Vec<f64>, Vec<f64>) {
        self.eval_dual_with_data_and_scratch(
            params,
            v,
            &self.n_obs,
            &self.gobs,
            &self.bb_gobs,
            scratch,
        )
    }

    /// Exact single-pass forward-over-reverse `Dual` evaluation against explicit
    /// `(n_obs, gobs, bb_gobs)` data slices (e.g. a [`DataOverlay`] or toy dataset) (`PROP-07`).
    pub fn eval_dual_with_data(
        &self,
        params: &[f64],
        v: &[f64],
        n_obs: &[f64],
        gobs: &[f64],
        bb_gobs: &[f64],
    ) -> (f64, Vec<f64>, Vec<f64>) {
        let mut scratch = self.new_dual_scratch();
        self.eval_dual_with_data_and_scratch(params, v, n_obs, gobs, bb_gobs, &mut scratch)
    }

    /// Exact single-pass forward-over-reverse `Dual` evaluation against explicit
    /// `(n_obs, gobs, bb_gobs)` data slices reusing `scratch` (`PROP-07`).
    ///
    /// Bitwise identical to [`Self::eval_dual`] when passed `&self.n_obs`, `&self.gobs`,
    /// and `&self.bb_gobs`.
    pub fn eval_dual_with_data_and_scratch(
        &self,
        params: &[f64],
        v: &[f64],
        n_obs: &[f64],
        gobs: &[f64],
        bb_gobs: &[f64],
        scratch: &mut DualScratch,
    ) -> (f64, Vec<f64>, Vec<f64>) {
        let n_params = self.names.len();
        let n_bins = self.structure.bins.len();
        if params.len() != n_params
            || v.len() != n_params
            || n_obs.len() != n_bins
            || gobs.len() != n_params
            || bb_gobs.len() != n_bins
        {
            return (f64::NAN, vec![0.0; n_params], vec![0.0; n_params]);
        }

        scratch.p_dual.clear();
        scratch.p_dual.reserve(n_params);
        for k in 0..n_params {
            scratch.p_dual.push(Dual::new(params[k], v[k]));
        }

        self.eval_yield_forward_fast_into(&scratch.p_dual, &mut scratch.fwd);

        if self
            .eval_bb_bins_scalar_into(
                &scratch.fwd.nu_b,
                &scratch.fwd.t_b,
                n_obs,
                bb_gobs,
                false,
                &mut scratch.bb_eval,
            )
            .is_err()
        {
            return (f64::INFINITY, vec![0.0; n_params], vec![0.0; n_params]);
        }
        let mut nll = scratch.bb_eval.nll;

        scratch.grad_dual.clear();
        scratch.grad_dual.resize(n_params, Dual::ZERO);
        self.yield_reverse_pass_into(
            &scratch.fwd,
            &scratch.p_dual,
            &scratch.bb_eval.d_nll_dv,
            &scratch.bb_eval.d_nll_dt,
            &mut scratch.rev,
            &mut scratch.grad_dual,
        );

        let st = &self.structure;
        for &k in &self.poisson {
            if self.ignored_constraints.contains(&k) {
                continue;
            }
            let (val, g_obs) = (params[k], gobs[k]);
            if val <= 0.0 {
                if g_obs > 0.0 {
                    return (f64::INFINITY, vec![0.0; n_params], vec![0.0; n_params]);
                }
                nll += val;
                scratch.grad_dual[k] += Dual::ONE;
            } else {
                nll += val - g_obs * val.ln();
                scratch.grad_dual[k] += Dual::ONE - Dual::constant(g_obs) / scratch.p_dual[k];
            }
        }
        for c in &self.constraints {
            if self.ignored_constraints.contains(&c.index) {
                continue;
            }
            let g_obs = gobs[c.index];
            let diff = scratch.p_dual[c.index] - Dual::constant(g_obs);
            let sigma = if diff.v >= 0.0 {
                c.sigma_up
            } else {
                c.sigma_down
            };
            let inv_s2 = 1.0 / (sigma * sigma);
            nll += 0.5 * (diff.v / sigma).powi(2);
            scratch.grad_dual[c.index] += Dual::new(diff.v * inv_s2, diff.d * inv_s2);
        }
        for fc in &st.formula_constraints {
            scratch.fwd.arg_buf.clear();
            scratch
                .fwd
                .arg_buf
                .extend(fc.args.iter().map(|&k| scratch.p_dual[k]));
            let (val, df) = eval_expr_grad_dual(&fc.expr, &scratch.fwd.arg_buf);
            let inv_s2 = 1.0 / (fc.sigma * fc.sigma);
            nll += 0.5 * (val.v / fc.sigma).powi(2);
            let scale = Dual::new(val.v * inv_s2, val.d * inv_s2);
            for (&k, &d) in fc.args.iter().zip(&df) {
                scratch.grad_dual[k] += scale * d;
            }
        }
        for ex in &st.exotic_constraints {
            let idx = ex.param_idx();
            if self.ignored_constraints.contains(&idx) {
                continue;
            }
            let (enll, egrad, ehess) = ex.nll_grad_hess_with_gobs(params[idx], gobs[idx]);
            if !enll.is_finite() || !egrad.is_finite() || !ehess.is_finite() {
                return (f64::INFINITY, vec![0.0; n_params], vec![0.0; n_params]);
            }
            nll += enll;
            scratch.grad_dual[idx] += Dual::new(egrad, ehess * v[idx]);
        }
        if !nll.is_finite() {
            return (f64::INFINITY, vec![0.0; n_params], vec![0.0; n_params]);
        }
        let grad: Vec<f64> = scratch.grad_dual.iter().map(|g| g.v).collect();
        let hvp: Vec<f64> = scratch.grad_dual.iter().map(|g| g.d).collect();
        (nll, grad, hvp)
    }
}

/// Per-bin Barlow–Beeston-lite sensitivity record returned by [`Model::bb_bin_sensitivity`]
/// (`ARCH-02`, `INF-08`, `INF-15`).
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct BbBinSens {
    /// Profiled standardized pull $x_b$ (for `GammaBbLite`: $s(\hat\beta_b - 1)$ so $V_b + T_b x_b = \mu_b$).
    pub x: f64,
    /// Exact implicit derivative $\partial \hat x_b / \partial V_b$.
    pub dx_dv: f64,
    /// Exact implicit derivative $\partial \hat x_b / \partial T_b$.
    pub dx_dt: f64,
    /// Conditional variance $\mathrm{Var}(x_b \mid \theta) = (\partial^2 L / \partial x_b^2)^{-1}$ (unscaled).
    pub cond_var: f64,
    /// Whether this bin is an active interior unfrozen unmasked BB-lite bin.
    pub active: bool,
    /// Whether this bin is a zero-count Gaussian BB-lite bin pinned at $\mu_b = 0$.
    pub pinned_zero: bool,
}

impl BbBinSens {
    pub const ZERO: Self = Self {
        x: 0.0,
        dx_dv: 0.0,
        dx_dt: 0.0,
        cond_var: 0.0,
        active: false,
        pinned_zero: false,
    };
}

/// Reusable forward-pass workspace in generic scalar `S` (`f64` or [`Dual`]).
#[derive(Debug, Clone)]
pub(crate) struct YieldForward<S> {
    pub f_log: Vec<S>,
    pub group_buf: Vec<S>,
    pub coeffs: Vec<LnnScalarCoeffs<S>>,
    pub base: Vec<S>,
    pub formula_evals: Vec<(S, Vec<S>)>,
    pub cell_formulas: Vec<Vec<usize>>,
    pub rp_factor: Vec<S>,
    pub ye_evals: Vec<(S, Vec<S>)>,
    pub scale_vec: Vec<S>,
    pub nu_c: Vec<S>,
    pub shape_tmpl: Vec<S>,
    pub shape: Vec<S>,
    pub stat_factor: Vec<S>,
    pub tmpl_states: Vec<TemplateForwardState<S>>,
    pub tmpl_has_morphs: Vec<bool>,
    pub tmpl_buf: Vec<S>,
    pub arg_buf: Vec<S>,
    pub nu_b: Vec<S>,
    pub t2_b: Vec<S>,
    pub t_b: Vec<S>,
}

impl<S: YieldScalar> Default for YieldForward<S> {
    fn default() -> Self {
        Self {
            f_log: Vec::new(),
            group_buf: Vec::new(),
            coeffs: Vec::new(),
            base: Vec::new(),
            formula_evals: Vec::new(),
            cell_formulas: Vec::new(),
            rp_factor: Vec::new(),
            ye_evals: Vec::new(),
            scale_vec: Vec::new(),
            nu_c: Vec::new(),
            shape_tmpl: Vec::new(),
            shape: Vec::new(),
            stat_factor: Vec::new(),
            tmpl_states: Vec::new(),
            tmpl_has_morphs: Vec::new(),
            tmpl_buf: Vec::new(),
            arg_buf: Vec::new(),
            nu_b: Vec::new(),
            t2_b: Vec::new(),
            t_b: Vec::new(),
        }
    }
}

/// Reusable reverse-mode workspace in generic scalar `S`.
#[derive(Debug, Clone)]
pub(crate) struct YieldReverseScratch<S> {
    pub g_nu: Vec<S>,
    pub w_cell: Vec<S>,
    pub w_group: Vec<S>,
    pub ye_adjoint: Vec<S>,
    pub hbar: Vec<S>,
}

impl<S: YieldScalar> Default for YieldReverseScratch<S> {
    fn default() -> Self {
        Self {
            g_nu: Vec::new(),
            w_cell: Vec::new(),
            w_group: Vec::new(),
            ye_adjoint: Vec::new(),
            hbar: Vec::new(),
        }
    }
}

/// Per-bin Barlow–Beeston-lite evaluation output in generic scalar `S` (`ARCH-02`, `INF-08`).
#[derive(Debug, Clone)]
pub(crate) struct BbBinEval<S> {
    pub nll: f64,
    pub data_fisher_var: f64,
    pub gamma_mc_quad: f64,
    pub x_b: Vec<S>,
    pub d_nll_dv: Vec<S>,
    pub d_nll_dt: Vec<S>,
    pub bb_active: Vec<bool>,
    pub bb_pinned_zero: Vec<bool>,
    pub bb_impact: Vec<f64>,
    pub bb_gobs_sigma: Vec<f64>,
}

impl<S: YieldScalar> Default for BbBinEval<S> {
    fn default() -> Self {
        Self {
            nll: 0.0,
            data_fisher_var: 0.0,
            gamma_mc_quad: 0.0,
            x_b: Vec::new(),
            d_nll_dv: Vec::new(),
            d_nll_dt: Vec::new(),
            bb_active: Vec::new(),
            bb_pinned_zero: Vec::new(),
            bb_impact: Vec::new(),
            bb_gobs_sigma: Vec::new(),
        }
    }
}

/// Reusable scratch buffers for allocation-free repeated [`Model::nll_with_scratch`] and
/// [`Model::nll_and_grad_with_scratch`] evaluations (`ARCH-01`).
#[derive(Debug, Clone, Default)]
pub struct NllScratch {
    fwd: YieldForward<f64>,
    rev: YieldReverseScratch<f64>,
    bb_eval: BbBinEval<f64>,
    ye_vals: Vec<f64>,
}

impl NllScratch {
    /// Pre-allocate scratch buffers sized for `model`.
    pub fn for_model(model: &Model) -> Self {
        let n_cells = model.structure.cells.len();
        let n_bins = model.structure.bins.len();
        let n_lnn = model.structure.n_lnn;
        let n_groups = model.lnn_groups.as_deref().map_or(0, |g| g.num_groups);
        let mut s = Self::default();
        if n_groups > 0 {
            s.fwd.group_buf.reserve(n_groups);
            s.rev.w_group.reserve(n_groups);
        } else {
            s.fwd.f_log.reserve(n_cells);
        }
        s.fwd.coeffs.reserve(n_lnn);
        s.fwd.base.reserve(n_cells);
        s.fwd.rp_factor.reserve(n_cells);
        s.fwd.scale_vec.reserve(n_cells);
        s.fwd.nu_c.reserve(n_cells);
        s.fwd.shape_tmpl.reserve(n_cells);
        s.fwd.shape.reserve(n_cells);
        s.fwd.nu_b.reserve(n_bins);
        s.fwd.t2_b.reserve(n_bins);
        s.fwd.t_b.reserve(n_bins);
        s.rev.g_nu.reserve(n_cells);
        s.rev.w_cell.reserve(n_cells);
        s.bb_eval.x_b.reserve(n_bins);
        s.bb_eval.d_nll_dv.reserve(n_bins);
        s.bb_eval.d_nll_dt.reserve(n_bins);
        s.bb_eval.bb_active.reserve(n_bins);
        s.bb_eval.bb_pinned_zero.reserve(n_bins);
        s.bb_eval.bb_impact.reserve(n_bins);
        s.bb_eval.bb_gobs_sigma.reserve(n_bins);
        s.ye_vals.reserve(model.structure.yield_exprs.len());
        s
    }

    /// Per-bin expected yields `(nu_b, t_b)` populated by the most recent [`Model::nll_with_scratch`] call.
    pub(crate) fn last_bin_yields(&self) -> (&[f64], &[f64]) {
        (&self.fwd.nu_b, &self.fwd.t_b)
    }
}

/// Reusable scratch buffers for allocation-free repeated forward-over-reverse `Dual`
/// HVP evaluations ([`Model::eval_dual_with_scratch`] and
/// [`Model::eval_dual_with_data_and_scratch`]) (`PROP-07`).
#[derive(Debug, Clone, Default)]
pub struct DualScratch {
    p_dual: Vec<Dual>,
    fwd: YieldForward<Dual>,
    rev: YieldReverseScratch<Dual>,
    bb_eval: BbBinEval<Dual>,
    grad_dual: Vec<Dual>,
}

impl DualScratch {
    /// Pre-allocate `Dual` scratch buffers sized for `model`.
    pub fn for_model(model: &Model) -> Self {
        let n_params = model.names.len();
        let n_cells = model.structure.cells.len();
        let n_bins = model.structure.bins.len();
        let n_lnn = model.structure.n_lnn;
        let n_groups = model.lnn_groups.as_deref().map_or(0, |g| g.num_groups);
        let mut s = Self::default();
        s.p_dual.reserve(n_params);
        s.grad_dual.reserve(n_params);
        if n_groups > 0 {
            s.fwd.group_buf.reserve(n_groups);
            s.rev.w_group.reserve(n_groups);
        } else {
            s.fwd.f_log.reserve(n_cells);
        }
        s.fwd.coeffs.reserve(n_lnn);
        s.fwd.base.reserve(n_cells);
        s.fwd.rp_factor.reserve(n_cells);
        s.fwd.scale_vec.reserve(n_cells);
        s.fwd.nu_c.reserve(n_cells);
        s.fwd.shape_tmpl.reserve(n_cells);
        s.fwd.shape.reserve(n_cells);
        s.fwd.nu_b.reserve(n_bins);
        s.fwd.t2_b.reserve(n_bins);
        s.fwd.t_b.reserve(n_bins);
        s.rev.g_nu.reserve(n_cells);
        s.rev.w_cell.reserve(n_cells);
        s.bb_eval.x_b.reserve(n_bins);
        s.bb_eval.d_nll_dv.reserve(n_bins);
        s.bb_eval.d_nll_dt.reserve(n_bins);
        s.bb_eval.bb_active.reserve(n_bins);
        s.bb_eval.bb_pinned_zero.reserve(n_bins);
        s.bb_eval.bb_impact.reserve(n_bins);
        s.bb_eval.bb_gobs_sigma.reserve(n_bins);
        s
    }
}

/// Shared sparse analytic yield Jacobian built from the single yield kernel (`ARCH-02`, `INF-08`, `INF-15`).
///
/// Consumed by `krylov::hessian_diag`, `global_impacts::YieldSensitivity`, and
/// `diagnostics::{jacobian, effective_jacobian}` so all four copies of the yield model share
/// one exact analytic implementation for both `GaussianBbLite` and `GammaBbLite`.
#[derive(Debug, Clone)]
pub(crate) struct SparseYieldJacobian {
    pub nu_c: Vec<f64>,
    pub shape: Vec<f64>,
    pub y_raw: Vec<f64>,
    pub nu_b: Vec<f64>,
    pub t_b: Vec<f64>,
    pub share: Vec<f64>,
    pub cell_dnuc: Vec<Vec<(usize, f64)>>,
    pub cell_dshape: Vec<Vec<(usize, f64)>>,
    pub bin_dv: Vec<Vec<(usize, f64)>>,
    pub bin_dt: Vec<Vec<(usize, f64)>>,
}

impl SparseYieldJacobian {
    /// Accumulate one cell's effective post-fit yield (including its BB-lite share & exact
    /// $\theta$–$x_b$ Schur derivative for both `GaussianBbLite` and `GammaBbLite`) into
    /// `(val, grad_theta, grad_eps_bb)`.
    pub(crate) fn accumulate_cell_postfit(
        &self,
        model: &Model,
        bb_sens: &[BbBinSens],
        cell: usize,
        val: &mut f64,
        grad_theta: &mut [f64],
        grad_eps_bb: &mut [f64],
    ) {
        let b = model.structure.cell_bin[cell];
        let tb = self.t_b[b];
        let bs = bb_sens[b];
        let xb = bs.x;
        let sh = self.share[cell];
        *val += self.y_raw[cell] + sh * tb * xb;

        for &(k, dn) in &self.cell_dnuc[cell] {
            grad_theta[k] += dn * self.shape[cell];
        }
        for &(k, ds) in &self.cell_dshape[cell] {
            grad_theta[k] += self.nu_c[cell] * ds;
        }

        if model.bb[b] && tb > 0.0 && sh > 0.0 {
            if xb != 0.0 {
                let re = model.structure.rel_err[cell];
                let d_share_t_dnuc = 2.0 * re * re * self.nu_c[cell] * xb / tb;
                for &(k, dn) in &self.cell_dnuc[cell] {
                    grad_theta[k] += d_share_t_dnuc * dn;
                }
                let coeff_dt = -sh * xb;
                for &(k, dt) in &self.bin_dt[b] {
                    grad_theta[k] += coeff_dt * dt;
                }
            }
            let coeff_dx = sh * tb;
            if bs.dx_dv != 0.0 {
                let wv = coeff_dx * bs.dx_dv;
                for &(k, dv) in &self.bin_dv[b] {
                    grad_theta[k] += wv * dv;
                }
            }
            if bs.dx_dt != 0.0 {
                let wt = coeff_dx * bs.dx_dt;
                for &(k, dt) in &self.bin_dt[b] {
                    grad_theta[k] += wt * dt;
                }
            }
            grad_eps_bb[b] += coeff_dx;
        }
    }

    /// Assemble the dense `(n_cells x n_params)` exact analytic Jacobian for `diagnostics::jacobian`
    /// (`prefit = true`) or `diagnostics::effective_jacobian` (`prefit = false`, including exact
    /// profiled BB-lite Schur derivatives for both `GaussianBbLite` and `GammaBbLite`).
    pub(crate) fn effective_cell_jacobian(
        &self,
        model: &Model,
        bb_sens: &[BbBinSens],
        active_col: Option<&[bool]>,
        prefit: bool,
    ) -> DMatrix<f64> {
        let n_cells = model.structure.cells.len();
        let n_params = model.names.len();
        let mut j = DMatrix::zeros(n_cells, n_params);
        let col_ok = |k: usize| active_col.is_none_or(|mask| mask[k]);

        for i in 0..n_cells {
            for &(k, dn) in &self.cell_dnuc[i] {
                if col_ok(k) {
                    j[(i, k)] += dn * self.shape[i];
                }
            }
            for &(k, ds) in &self.cell_dshape[i] {
                if col_ok(k) {
                    j[(i, k)] += self.nu_c[i] * ds;
                }
            }
            if !prefit {
                let b = model.structure.cell_bin[i];
                let tb = self.t_b[b];
                let sh = self.share[i];
                if model.bb[b] && tb > 0.0 && sh > 0.0 {
                    let bs = bb_sens[b];
                    let xb = bs.x;
                    if xb != 0.0 {
                        let re = model.structure.rel_err[i];
                        let d_share_t_dnuc = 2.0 * re * re * self.nu_c[i] * xb / tb;
                        for &(k, dn) in &self.cell_dnuc[i] {
                            if col_ok(k) {
                                j[(i, k)] += d_share_t_dnuc * dn;
                            }
                        }
                        let coeff_dt = -sh * xb;
                        for &(k, dt) in &self.bin_dt[b] {
                            if col_ok(k) {
                                j[(i, k)] += coeff_dt * dt;
                            }
                        }
                    }
                    let coeff_dx = sh * tb;
                    if bs.dx_dv != 0.0 {
                        let wv = coeff_dx * bs.dx_dv;
                        for &(k, dv) in &self.bin_dv[b] {
                            if col_ok(k) {
                                j[(i, k)] += wv * dv;
                            }
                        }
                    }
                    if bs.dx_dt != 0.0 {
                        let wt = coeff_dx * bs.dx_dt;
                        for &(k, dt) in &self.bin_dt[b] {
                            if col_ok(k) {
                                j[(i, k)] += wt * dt;
                            }
                        }
                    }
                }
            }
        }
        j
    }
}

/// Return the numeric value if `expr` is a literal constant (including negated literals).
fn const_expr_val(expr: &Expr) -> Option<f64> {
    match expr {
        Expr::Number(v) => Some(*v),
        Expr::Neg(inner) => const_expr_val(inner).map(|v| -v),
        _ => None,
    }
}

/// Walk a `formula::Expr` AST and report any clamped floor / switching kinks
/// (`max`/`min`/`abs`/ternary comparison boundaries) within `tol` as [`KinkKind::SumClampedFloor`].
fn collect_expr_kinks(
    expr: &Expr,
    args: &[f64],
    source_name: &str,
    tol: f64,
    out: &mut Vec<KinkSite>,
) {
    match expr {
        Expr::Number(_) | Expr::Arg(_) => {}
        Expr::Neg(e) | Expr::Not(e) => collect_expr_kinks(e, args, source_name, tol, out),
        Expr::Binary(_, a, b) | Expr::Compare(_, a, b) | Expr::Logic(_, a, b) => {
            collect_expr_kinks(a, args, source_name, tol, out);
            collect_expr_kinks(b, args, source_name, tol, out);
        }
        Expr::Ternary(cond, then_e, else_e) => {
            collect_cmp_kinks(cond, args, source_name, tol, out);
            if cond.eval_value(args) != 0.0 {
                collect_expr_kinks(then_e, args, source_name, tol, out);
            } else {
                collect_expr_kinks(else_e, args, source_name, tol, out);
            }
        }
        Expr::Call(name, list) => match (name.as_str(), list.len()) {
            ("max", 2) => {
                collect_expr_kinks(&list[0], args, source_name, tol, out);
                collect_expr_kinks(&list[1], args, source_name, tol, out);
                let va = list[0].eval_value(args);
                let vb = list[1].eval_value(args);
                match (const_expr_val(&list[0]), const_expr_val(&list[1])) {
                    (Some(_), Some(_)) => {}
                    (Some(floor), None) => {
                        if vb <= floor + tol {
                            let dist = (vb - floor).max(0.0);
                            out.push(KinkSite {
                                kind: KinkKind::SumClampedFloor,
                                name: source_name.to_string(),
                                param_index: None,
                                bin_index: None,
                                distance: dist,
                                detail: format!(
                                    "expression '{source_name}' max({floor}, expr={vb:.3e}) at/below clamp floor"
                                ),
                            });
                        }
                    }
                    (None, Some(floor)) => {
                        if va <= floor + tol {
                            let dist = (va - floor).max(0.0);
                            out.push(KinkSite {
                                kind: KinkKind::SumClampedFloor,
                                name: source_name.to_string(),
                                param_index: None,
                                bin_index: None,
                                distance: dist,
                                detail: format!(
                                    "expression '{source_name}' max(expr={va:.3e}, {floor}) at/below clamp floor"
                                ),
                            });
                        }
                    }
                    (None, None) => {
                        let dist = (va - vb).abs();
                        if dist <= tol {
                            out.push(KinkSite {
                                kind: KinkKind::SumClampedFloor,
                                name: source_name.to_string(),
                                param_index: None,
                                bin_index: None,
                                distance: dist,
                                detail: format!(
                                    "expression '{source_name}' max(a={va:.3e}, b={vb:.3e}) at switching boundary"
                                ),
                            });
                        }
                    }
                }
            }
            ("min", 2) => {
                collect_expr_kinks(&list[0], args, source_name, tol, out);
                collect_expr_kinks(&list[1], args, source_name, tol, out);
                let va = list[0].eval_value(args);
                let vb = list[1].eval_value(args);
                match (const_expr_val(&list[0]), const_expr_val(&list[1])) {
                    (Some(_), Some(_)) => {}
                    (Some(ceil), None) => {
                        if vb >= ceil - tol {
                            let dist = (ceil - vb).max(0.0);
                            out.push(KinkSite {
                                kind: KinkKind::SumClampedFloor,
                                name: source_name.to_string(),
                                param_index: None,
                                bin_index: None,
                                distance: dist,
                                detail: format!(
                                    "expression '{source_name}' min({ceil}, expr={vb:.3e}) at/above clamp ceiling"
                                ),
                            });
                        }
                    }
                    (None, Some(ceil)) => {
                        if va >= ceil - tol {
                            let dist = (ceil - va).max(0.0);
                            out.push(KinkSite {
                                kind: KinkKind::SumClampedFloor,
                                name: source_name.to_string(),
                                param_index: None,
                                bin_index: None,
                                distance: dist,
                                detail: format!(
                                    "expression '{source_name}' min(expr={va:.3e}, {ceil}) at/above clamp ceiling"
                                ),
                            });
                        }
                    }
                    (None, None) => {
                        let dist = (va - vb).abs();
                        if dist <= tol {
                            out.push(KinkSite {
                                kind: KinkKind::SumClampedFloor,
                                name: source_name.to_string(),
                                param_index: None,
                                bin_index: None,
                                distance: dist,
                                detail: format!(
                                    "expression '{source_name}' min(a={va:.3e}, b={vb:.3e}) at switching boundary"
                                ),
                            });
                        }
                    }
                }
            }
            ("abs", 1) => {
                collect_expr_kinks(&list[0], args, source_name, tol, out);
                if const_expr_val(&list[0]).is_none() {
                    let va = list[0].eval_value(args);
                    let dist = va.abs();
                    if dist <= tol {
                        out.push(KinkSite {
                            kind: KinkKind::SumClampedFloor,
                            name: source_name.to_string(),
                            param_index: None,
                            bin_index: None,
                            distance: dist,
                            detail: format!("expression '{source_name}' abs({va:.3e}) at 0.0 kink"),
                        });
                    }
                }
            }
            _ => {
                for arg in list {
                    collect_expr_kinks(arg, args, source_name, tol, out);
                }
            }
        },
    }
}

/// Detect comparison switching boundaries inside a ternary condition.
fn collect_cmp_kinks(
    cond: &Expr,
    args: &[f64],
    source_name: &str,
    tol: f64,
    out: &mut Vec<KinkSite>,
) {
    match cond {
        Expr::Compare(_, a, b) => {
            if !matches!((a.as_ref(), b.as_ref()), (Expr::Number(_), Expr::Number(_))) {
                let va = a.eval_value(args);
                let vb = b.eval_value(args);
                let dist = (va - vb).abs();
                if dist <= tol {
                    out.push(KinkSite {
                        kind: KinkKind::SumClampedFloor,
                        name: source_name.to_string(),
                        param_index: None,
                        bin_index: None,
                        distance: dist,
                        detail: format!(
                            "expression '{source_name}' ternary branch comparison near equality ({va:.3e} vs {vb:.3e})"
                        ),
                    });
                }
            }
        }
        Expr::Not(e) => collect_cmp_kinks(e, args, source_name, tol, out),
        Expr::Logic(_, a, b) => {
            collect_cmp_kinks(a, args, source_name, tol, out);
            collect_cmp_kinks(b, args, source_name, tol, out);
        }
        _ => {}
    }
}

/// Rejection-sample from `draw` until the sample falls inside `[lo, hi]`, avoiding a Dirac spike
/// from boundary clamping (matching RooFit's truncated sampling). Falls back to clamping after
/// 10,000 attempts (or immediately on degenerate bounds `lo >= hi`).
pub(crate) fn sample_within(lo: f64, hi: f64, mut draw: impl FnMut() -> f64) -> f64 {
    if lo >= hi || lo.is_nan() || hi.is_nan() {
        return draw().clamp(lo, hi);
    }
    let mut v = draw();
    for _ in 0..10_000 {
        if v >= lo && v <= hi {
            return v;
        }
        v = draw();
    }
    v.clamp(lo, hi)
}

/// Rewrite named parameter identifiers in a `constr` formula (e.g. `nu0-2*nu1+nu2` with
/// `args = ["nu0", "nu1", "nu2"]`) into `@0`, `@1`, `@2` for `formula::parse`, leaving
/// function calls (`exp(...)`, `TMath::Sqrt(...)`) and existing `@i` tokens untouched.
fn rewrite_named_formula(formula: &str, args: &[String]) -> String {
    if args.is_empty() || formula.contains('@') {
        return formula.to_string();
    }
    let bytes = formula.as_bytes();
    let mut out = String::with_capacity(formula.len());
    let mut i = 0;
    while i < bytes.len() {
        let c = bytes[i];
        if c.is_ascii_alphabetic() || c == b'_' {
            let start = i;
            i += 1;
            while i < bytes.len()
                && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_' || bytes[i] == b':')
            {
                i += 1;
            }
            let ident = &formula[start..i];
            // Check whether next non-whitespace byte is '(' (a function call)
            let mut j = i;
            while j < bytes.len() && bytes[j].is_ascii_whitespace() {
                j += 1;
            }
            let is_call = j < bytes.len() && bytes[j] == b'(';
            if !is_call {
                if let Some(pos) = args.iter().position(|a| a == ident) {
                    out.push('@');
                    out.push_str(&pos.to_string());
                    continue;
                }
            }
            out.push_str(ident);
        } else {
            out.push(c as char);
            i += 1;
        }
    }
    out
}
