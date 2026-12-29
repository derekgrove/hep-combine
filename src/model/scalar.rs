//! The numbers the likelihood is evaluated in: `f64`, and dual numbers that carry a derivative along; with Combine's
//! interpolation functions and formulas in both.

use std::f64::consts::{FRAC_2_SQRT_PI, LN_10, PI};
use std::ops::{Add, AddAssign, Div, Mul, Neg, Sub, SubAssign};

use crate::formula::Expr;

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
    const NAN: Self = Self {
        v: f64::NAN,
        d: f64::NAN,
    };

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

/// Put a node on the tape: its index and value.
fn record(tape: &mut Vec<DualTapeOp>, op: DualTapeOp, value: Dual) -> (usize, Dual) {
    tape.push(op);
    (tape.len() - 1, value)
}

fn expr_forward_dual(
    expr: &Expr,
    args: &[Dual],
    primal_args: &[f64],
    tape: &mut Vec<DualTapeOp>,
) -> (usize, Dual) {
    let forward =
        |e: &Expr, tape: &mut Vec<DualTapeOp>| expr_forward_dual(e, args, primal_args, tape);
    match expr {
        Expr::Arg(i) => {
            let value = args.get(*i).copied().unwrap_or(Dual::ZERO);
            record(tape, DualTapeOp::Arg(*i), value)
        }
        Expr::Neg(e) => {
            let (ia, a) = forward(e, tape);
            record(tape, DualTapeOp::Unary(ia, Dual::constant(-1.0)), -a)
        }
        // piecewise constant
        Expr::Number(_) | Expr::Not(_) | Expr::Compare(..) | Expr::Logic(..) => {
            let value = Dual::constant(expr.eval_value(primal_args));
            record(tape, DualTapeOp::Const, value)
        }
        Expr::Ternary(cond, then_e, else_e) => {
            let is_true = cond.eval_value(primal_args) != 0.0;
            forward(if is_true { then_e } else { else_e }, tape)
        }
        Expr::Binary(op, a, b) => {
            let (ia, x) = forward(a, tape);
            let (ib, y) = forward(b, tape);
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
            record(tape, DualTapeOp::Binary(ia, dx, ib, dy), val)
        }
        Expr::Call(name, list) => match (name.as_str(), list.as_slice()) {
            ("pi", []) => record(tape, DualTapeOp::Const, Dual::constant(PI)),
            (f, [arg]) => {
                let (ix, x) = forward(arg, tape);
                let along_x = |slope: f64| if x.d == 0.0 { 0.0 } else { slope * x.d };
                let (val, dv) = match unary_math_012(f, x.v) {
                    Some((v, d1, d2)) => (Dual::new(v, along_x(d1)), Dual::new(d1, along_x(d2))),
                    None => (Dual::NAN, Dual::NAN),
                };
                record(tape, DualTapeOp::Unary(ix, dv), val)
            }
            ("pow" | "power", [base, exponent]) => {
                let (ix, x) = forward(base, tape);
                let (iy, y) = forward(exponent, tape);
                let (val, dx, dy) = pow_partials_dual(x, y, matches!(exponent, Expr::Number(_)));
                record(tape, DualTapeOp::Binary(ix, dx, iy, dy), val)
            }
            ("atan2", [y, x]) => {
                let (iy, y) = forward(y, tape);
                let (ix, x) = forward(x, tape);
                let r2 = x.sq() + y.sq();
                let val = Dual::new(y.v.atan2(x.v), (x.v * y.d - y.v * x.d) / r2.v);
                record(tape, DualTapeOp::Binary(iy, x / r2, ix, -y / r2), val)
            }
            ("min" | "max", [a, b]) => {
                let a = forward(a, tape);
                let b = forward(b, tape);
                let takes_a = if name == "min" {
                    a.1.v < b.1.v
                } else {
                    a.1.v > b.1.v
                };
                if takes_a {
                    a
                } else {
                    b
                }
            }
            _ => record(tape, DualTapeOp::Const, Dual::NAN),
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

/// How one nuisance's value enters the exponent of every cell it touches: f = avg a + halfdiff b + log_hi c +
/// log_lo d, and df/dtheta = avg da + halfdiff db + log_hi dc + log_lo dd. Within |theta| < 0.5 only (a, b) are
/// non-zero, beyond it only c (theta >= 0) or d (theta < 0).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Coefficients<S = f64> {
    /// Whether |theta| < 0.5.
    pub interior: bool,
    /// Whether theta >= 0.5.
    pub upper: bool,
    /// Coefficient of avg in f: theta inside |theta| < 0.5.
    pub a: S,
    /// Coefficient of halfdiff in f: theta h(2 theta) inside |theta| < 0.5.
    pub b: S,
    /// Coefficient of log kappa_up in f: theta when theta >= 0.5.
    pub c: S,
    /// Coefficient of -log kappa_down in f: theta when theta <= -0.5.
    pub d: S,
    /// d a / d theta.
    pub da: S,
    /// d b / d theta = h(2 theta) + 2 theta h'(2 theta).
    pub db: S,
    /// d c / d theta.
    pub dc: S,
    /// d d / d theta.
    pub dd: S,
}

impl Coefficients {
    /// The coefficients at `theta`.
    pub fn at(theta: f64) -> Self {
        theta.lnn_coeffs()
    }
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
    /// `theta h(2 theta)`, how an asymmetric log-normal enters for |theta| < 0.5, and its derivative.
    fn smooth_half_difference(self) -> (Self, Self);
    /// `S(x)` and `S(x) + x S'(x)` of the smooth step over `region`.
    fn smooth_and_eff(self, region: f64) -> (Self, Self);
    fn gamma_kl(beta: Self, beta_g: Self, delta: Self) -> Self;
    fn safe_ln_ratio(beta: Self, beta_g: Self, delta: Self) -> Self;
    fn eval_expr_grad(expr: &Expr, args: &[Self]) -> (Self, Vec<Self>);

    /// Combine's asymmetric log-normal interpolation at this value of its nuisance.
    #[inline]
    fn lnn_coeffs(self) -> Coefficients<Self> {
        let zero = Coefficients {
            interior: false,
            upper: false,
            a: Self::ZERO,
            b: Self::ZERO,
            c: Self::ZERO,
            d: Self::ZERO,
            da: Self::ZERO,
            db: Self::ZERO,
            dc: Self::ZERO,
            dd: Self::ZERO,
        };
        if self.primal().abs() < 0.5 {
            let (b, db) = self.smooth_half_difference();
            Coefficients {
                interior: true,
                a: self,
                b,
                da: Self::ONE,
                db,
                ..zero
            }
        } else if self.primal() >= 0.0 {
            Coefficients {
                upper: true,
                c: self,
                dc: Self::ONE,
                ..zero
            }
        } else {
            Coefficients {
                d: self,
                dd: Self::ONE,
                ..zero
            }
        }
    }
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
    fn smooth_half_difference(self) -> (Self, Self) {
        let x = 2.0 * self;
        let hx = h(x);
        (self * hx, hx + x * dh(x))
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
    fn smooth_half_difference(self) -> (Self, Self) {
        let x = 2.0 * self.v;
        let (hx, dhx) = (h(x), dh(x));
        let db = hx + x * dhx;
        let d2b = 4.0 * dhx + 2.0 * x * d2h(x);
        (
            Dual::new(self.v * hx, db * self.d),
            Dual::new(db, d2b * self.d),
        )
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

/// Numerically stable computation of $\phi(u) = u - \ln(1 + u)$ for $u > -1$.
///
/// Uses a 12-term Horner Taylor series when $|u| < 0.05$ so small deviations $|u| \ll 1$
/// (large $m_b$ in Gamma Barlow–Beeston or $n_b \sim 10^8$ in saturated Poisson NLL) retain
/// full 53-bit precision with zero catastrophic cancellation.
pub(crate) fn phi_u(u: f64) -> f64 {
    if u.abs() < 0.05 {
        // 1/2 - u/3 + u^2/4 - ... - u^11/13
        const COEFFICIENTS: [f64; 10] = [
            -1.0 / 11.0,
            1.0 / 10.0,
            -1.0 / 9.0,
            1.0 / 8.0,
            -1.0 / 7.0,
            1.0 / 6.0,
            -1.0 / 5.0,
            1.0 / 4.0,
            -1.0 / 3.0,
            1.0 / 2.0,
        ];
        let highest = 1.0 / 12.0 - u / 13.0;
        let p = COEFFICIENTS.iter().fold(highest, |sum, c| c + u * sum);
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
