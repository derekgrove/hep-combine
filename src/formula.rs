//! Differentiable arithmetic expression engine for `rateParam` formulas, `YieldScale` physics-model expressions,
//! and `constr` formula constraints.
//!
//! Supports:
//! - Numbers (including scientific notation), positional arguments `@0`, `@1`, ..., parentheses `(...)`
//! - Arithmetic: unary `+`, `-`, `!`, binary `+`, `-`, `*`, `/`, power `^` (and `**`)
//! - Comparisons: `<`, `<=`, `>`, `>=`, `==`, `!=` and logical `&&`, `||`
//! - Ternary conditional: `cond ? a : b` (lazy branch evaluation with exact piecewise derivative)
//! - Math functions (with case-insensitive `TMath::` prefix stripping):
//!   `sin`, `cos`, `tan`, `asin`, `acos`, `atan`, `atan2`, `sinh`, `cosh`, `tanh`,
//!   `erf`, `erfc`, `exp`, `log`/`ln`, `log10`, `sqrt`, `abs`, `pow`/`power`, `min`, `max`, `pi`
//! - Single-variable forward differentiation (`Expr::eval`) and single-pass reverse-mode gradient (`Expr::eval_grad`).

use std::f64::consts::{FRAC_2_SQRT_PI, LN_10, PI};

/// Comparison operator producing `1.0` (true) or `0.0` (false).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CmpOp {
    Lt,
    Le,
    Gt,
    Ge,
    Eq,
    Ne,
}

/// Logical binary operator producing `1.0` (true) or `0.0` (false).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LogicOp {
    And,
    Or,
}

/// A parsed differentiable formula AST.
#[derive(Debug, Clone, PartialEq)]
pub enum Expr {
    Number(f64),
    Arg(usize),
    Neg(Box<Expr>),
    Not(Box<Expr>),
    Binary(char, Box<Expr>, Box<Expr>),
    Compare(CmpOp, Box<Expr>, Box<Expr>),
    Logic(LogicOp, Box<Expr>, Box<Expr>),
    Ternary(Box<Expr>, Box<Expr>, Box<Expr>),
    Call(String, Vec<Expr>),
}

/// Maximum allowed syntactic nesting depth in [`parse`] (`REV-ARCH-05`).
pub const MAX_PARSE_DEPTH: usize = 256;

/// Maximum allowed total AST nodes in [`parse`] (`CARD-13`).
///
/// Caps flat binary operator chains (`+`, `-`, `*`, `/`, `&&`, `||`, comparisons) as well as
/// nested expressions so huge formulas return an error instead of overflowing the call stack
/// during parsing, validation, evaluation, or recursive `Drop`.
pub const MAX_FORMULA_NODES: usize = 4096;

/// Builds the node of a binary operator from its two operands.
type Join = fn(Box<Expr>, Box<Expr>) -> Expr;

/// Left-associative binary operators, loosest level first. Within a level an operator comes
/// before its own prefixes (`<=` before `<`).
const BINARY_LEVELS: [&[(&str, Join)]; 6] = [
    &[("||", |a, b| Expr::Logic(LogicOp::Or, a, b))],
    &[("&&", |a, b| Expr::Logic(LogicOp::And, a, b))],
    &[
        ("==", |a, b| Expr::Compare(CmpOp::Eq, a, b)),
        ("!=", |a, b| Expr::Compare(CmpOp::Ne, a, b)),
    ],
    &[
        ("<=", |a, b| Expr::Compare(CmpOp::Le, a, b)),
        (">=", |a, b| Expr::Compare(CmpOp::Ge, a, b)),
        ("<", |a, b| Expr::Compare(CmpOp::Lt, a, b)),
        (">", |a, b| Expr::Compare(CmpOp::Gt, a, b)),
    ],
    &[
        ("+", |a, b| Expr::Binary('+', a, b)),
        ("-", |a, b| Expr::Binary('-', a, b)),
    ],
    // `**` never gets here: it is the power operator, taken by `Parser::unary`.
    &[
        ("*", |a, b| Expr::Binary('*', a, b)),
        ("/", |a, b| Expr::Binary('/', a, b)),
    ],
];

struct Parser<'a> {
    text: &'a [u8],
    at: usize,
    depth: usize,
    nodes: usize,
}

impl Parser<'_> {
    fn bump_node(&mut self) -> Result<(), String> {
        if self.nodes >= MAX_FORMULA_NODES {
            return Err(format!(
                "formula AST node count exceeded maximum limit ({MAX_FORMULA_NODES})"
            ));
        }
        self.nodes += 1;
        Ok(())
    }
    fn with_depth<T>(
        &mut self,
        f: impl FnOnce(&mut Self) -> Result<T, String>,
    ) -> Result<T, String> {
        if self.depth >= MAX_PARSE_DEPTH {
            return Err(format!(
                "formula nesting depth exceeded maximum limit ({MAX_PARSE_DEPTH})"
            ));
        }
        self.depth += 1;
        let res = f(self);
        self.depth -= 1;
        res
    }

    fn skip(&mut self) {
        while self.at < self.text.len() && self.text[self.at].is_ascii_whitespace() {
            self.at += 1;
        }
    }

    fn peek(&mut self) -> Option<u8> {
        self.skip();
        self.text.get(self.at).copied()
    }

    fn starts_with(&mut self, lit: &[u8]) -> bool {
        self.skip();
        self.text[self.at..].starts_with(lit)
    }

    /// Consume the byte `c`, or fail with `error`.
    fn expect(&mut self, c: u8, error: &str) -> Result<(), String> {
        if self.peek() != Some(c) {
            return Err(error.into());
        }
        self.at += 1;
        Ok(())
    }

    /// Consume the longest run of ASCII bytes for which `accept(byte, previous byte)` holds.
    fn take_while(&mut self, accept: impl Fn(u8, Option<u8>) -> bool) -> &str {
        let start = self.at;
        let mut previous = None;
        while let Some(&c) = self.text.get(self.at) {
            if !accept(c, previous) {
                break;
            }
            previous = Some(c);
            self.at += 1;
        }
        // never the default: these are ASCII bytes
        std::str::from_utf8(&self.text[start..self.at]).unwrap_or_default()
    }

    fn ternary(&mut self) -> Result<Expr, String> {
        let cond = self.binary(0)?;
        if self.peek() == Some(b'?') {
            self.at += 1;
            let then_branch = self.with_depth(Self::ternary)?;
            self.expect(b':', "missing : in ternary expression")?;
            let else_branch = self.with_depth(Self::ternary)?;
            self.bump_node()?;
            return Ok(Expr::Ternary(
                Box::new(cond),
                Box::new(then_branch),
                Box::new(else_branch),
            ));
        }
        Ok(cond)
    }

    /// Left-associative chain of the operators of [`BINARY_LEVELS`]`[level]` and tighter ones.
    fn binary(&mut self, level: usize) -> Result<Expr, String> {
        let Some(operators) = BINARY_LEVELS.get(level) else {
            return self.unary();
        };
        let mut left = self.binary(level + 1)?;
        while let Some(&(text, join)) = operators
            .iter()
            .find(|(text, _)| self.starts_with(text.as_bytes()))
        {
            self.at += text.len();
            let right = self.binary(level + 1)?;
            self.bump_node()?;
            left = join(Box::new(left), Box::new(right));
        }
        Ok(left)
    }

    fn unary(&mut self) -> Result<Expr, String> {
        match self.peek() {
            Some(b'-') => {
                self.at += 1;
                let inner = self.with_depth(Self::unary)?;
                self.bump_node()?;
                return Ok(Expr::Neg(Box::new(inner)));
            }
            Some(b'+') => {
                self.at += 1;
                return self.with_depth(Self::unary);
            }
            Some(b'!') if !self.starts_with(b"!=") => {
                self.at += 1;
                let inner = self.with_depth(Self::unary)?;
                self.bump_node()?;
                return Ok(Expr::Not(Box::new(inner)));
            }
            _ => {}
        }
        let base = self.atom()?;
        let power_len = if self.starts_with(b"^") {
            1
        } else if self.starts_with(b"**") {
            2
        } else {
            return Ok(base);
        };
        self.at += power_len;
        let exp = self.with_depth(Self::unary)?;
        self.bump_node()?;
        Ok(Expr::Binary('^', Box::new(base), Box::new(exp)))
    }

    fn atom(&mut self) -> Result<Expr, String> {
        match self.peek() {
            Some(b'(') => {
                self.at += 1;
                let e = self.with_depth(Self::ternary)?;
                self.expect(b')', "missing )")?;
                Ok(e)
            }
            Some(b'@') => {
                self.at += 1;
                let digits = self.take_while(|c, _| c.is_ascii_digit());
                let idx = digits.parse().map_err(|_| "@ needs a number".to_string())?;
                self.bump_node()?;
                Ok(Expr::Arg(idx))
            }
            Some(c) if c.is_ascii_digit() || c == b'.' => {
                let s = self.take_while(|c, previous| {
                    let exponent_sign =
                        matches!(c, b'-' | b'+') && matches!(previous, Some(b'e' | b'E'));
                    c.is_ascii_digit() || matches!(c, b'.' | b'e' | b'E') || exponent_sign
                });
                let val = s.parse().map_err(|_| format!("bad number {s}"))?;
                self.bump_node()?;
                Ok(Expr::Number(val))
            }
            Some(c) if c.is_ascii_alphabetic() || c == b'_' => {
                let name = self
                    .take_while(|c, _| c.is_ascii_alphanumeric() || matches!(c, b':' | b'_'))
                    .to_ascii_lowercase()
                    .replace("tmath::", "");
                if self.peek() != Some(b'(') {
                    return Err(format!(
                        "{name}: only functions are known here, use @i for variables"
                    ));
                }
                self.at += 1;
                let mut args = Vec::new();
                if self.peek() != Some(b')') {
                    args.push(self.with_depth(Self::ternary)?);
                    while self.peek() == Some(b',') {
                        self.at += 1;
                        args.push(self.with_depth(Self::ternary)?);
                    }
                }
                self.expect(b')', "missing )")?;
                self.bump_node()?;
                Ok(Expr::Call(name, args))
            }
            Some(other) => Err(format!("unexpected {:?}", other as char)),
            None => Err("the formula ends too early".into()),
        }
    }
}

/// Parse a formula's text.
pub fn parse(text: &str) -> Result<Expr, String> {
    let mut p = Parser {
        text: text.as_bytes(),
        at: 0,
        depth: 0,
        nodes: 0,
    };
    let e = p.ternary()?;
    if p.peek().is_some() {
        return Err(format!("{text}: trailing text"));
    }
    Ok(e)
}

/// Reverse-mode tape operation.
#[derive(Debug, Clone, Copy)]
enum TapeOp {
    Const,
    Arg(usize),
    Unary(usize, f64),
    Binary(usize, f64, usize, f64),
}

/// Reusable internal tape and adjoint buffers for zero-allocation reverse-mode differentiation
/// via [`Expr::eval_grad_into`].
#[derive(Debug, Default, Clone)]
pub struct ExprScratch {
    tape: Vec<TapeOp>,
    adj: Vec<f64>,
}

impl ExprScratch {
    /// Create an empty reusable scratch workspace.
    pub fn new() -> Self {
        Self::default()
    }
}

/// Append `op` to the tape; returns its index and the node's `value`.
fn record(tape: &mut Vec<TapeOp>, op: TapeOp, value: f64) -> (usize, f64) {
    tape.push(op);
    (tape.len() - 1, value)
}

fn compare(op: CmpOp, x: f64, y: f64) -> bool {
    match op {
        CmpOp::Lt => x < y,
        CmpOp::Le => x <= y,
        CmpOp::Gt => x > y,
        CmpOp::Ge => x >= y,
        CmpOp::Eq => x == y,
        CmpOp::Ne => x != y,
    }
}

/// Value and derivative `df/dx` for all supported 1-argument math functions.
fn unary_math(name: &str, x: f64) -> Option<(f64, f64)> {
    let out = match name {
        "sin" => (x.sin(), x.cos()),
        "cos" => (x.cos(), -x.sin()),
        "tan" => {
            let c = x.cos();
            (x.tan(), 1.0 / (c * c))
        }
        "asin" => (x.asin(), 1.0 / (1.0 - x * x).sqrt()),
        "acos" => (x.acos(), -1.0 / (1.0 - x * x).sqrt()),
        "atan" => (x.atan(), 1.0 / (1.0 + x * x)),
        "sinh" => (x.sinh(), x.cosh()),
        "cosh" => (x.cosh(), x.sinh()),
        "tanh" => {
            let t = x.tanh();
            (t, 1.0 - t * t)
        }
        "erf" => (
            statrs::function::erf::erf(x),
            FRAC_2_SQRT_PI * (-x * x).exp(),
        ),
        "erfc" => (
            statrs::function::erf::erfc(x),
            -FRAC_2_SQRT_PI * (-x * x).exp(),
        ),
        "exp" => {
            let e = x.exp();
            (e, e)
        }
        "log" | "ln" => (x.ln(), 1.0 / x),
        "log10" => (x.log10(), 1.0 / (x * LN_10)),
        "sqrt" => {
            if x == 0.0 {
                // Guard the x = 0 boundary (`REV-NUM-05.1`): avoid an `+inf` derivative
                // that poisons `nll_and_grad` when a `sqrt(r)` parameter is fixed at `r = 0`.
                (0.0, 0.0)
            } else {
                let s = x.sqrt();
                (s, 0.5 / s)
            }
        }
        "abs" => {
            let d = if x > 0.0 {
                1.0
            } else if x < 0.0 {
                -1.0
            } else {
                0.0
            };
            (x.abs(), d)
        }
        _ => return None,
    };
    Some(out)
}

/// Value and partial derivatives `(f, df/dx, df/dy)` for all supported 2-argument math functions.
fn binary_math(name: &str, x: f64, y: f64, y_is_const: bool) -> Option<(f64, f64, f64)> {
    let out = match name {
        "pow" | "power" => pow_partials(x, y, y_is_const),
        "atan2" => {
            let r2 = y * y + x * x;
            (x.atan2(y), y / r2, -x / r2)
        }
        "min" if x < y => (x, 1.0, 0.0),
        "max" if x > y => (x, 1.0, 0.0),
        "min" | "max" => (y, 0.0, 1.0),
        _ => return None,
    };
    Some(out)
}

/// Value and partial derivatives `(val, d/dx, d/dy)` of `x^y`.
fn pow_partials(x: f64, y: f64, y_is_const: bool) -> (f64, f64, f64) {
    let v = x.powf(y);
    let dx = if y == 0.0 {
        0.0
    } else if y == 1.0 {
        1.0
    } else if x == 0.0 && y > 0.0 && y < 1.0 {
        // Match `sqrt(0)` boundary guard (`REV-NUM-05.1`): finite one-sided guarded derivative.
        0.0
    } else {
        y * x.powf(y - 1.0)
    };
    // Guard `d/dy` when `x <= 0.0` and `y` is an exact integer (`REV-NUM-05.2`): avoids
    // `ln(x) = NaN` poisoning NLL when the exponent parameter is fixed to an integer value.
    let y_is_int = y.is_finite() && y.fract() == 0.0;
    let dy = if y_is_const || (x == 0.0 && y > 0.0) || (x <= 0.0 && y_is_int) {
        0.0
    } else {
        v * x.ln()
    };
    (v, dx, dy)
}

impl Expr {
    /// Evaluate only the value (zero allocations).
    pub fn eval_value(&self, args: &[f64]) -> f64 {
        let is_true = |e: &Expr| e.eval_value(args) != 0.0;
        match self {
            Expr::Number(v) => *v,
            Expr::Arg(i) => args.get(*i).copied().unwrap_or(f64::NAN),
            Expr::Neg(e) => -e.eval_value(args),
            Expr::Binary(op, a, b) => {
                let (x, y) = (a.eval_value(args), b.eval_value(args));
                match op {
                    '+' => x + y,
                    '-' => x - y,
                    '*' => x * y,
                    '/' => x / y,
                    _ => x.powf(y),
                }
            }
            Expr::Not(e) => f64::from(!is_true(e)),
            Expr::Compare(op, a, b) => {
                f64::from(compare(*op, a.eval_value(args), b.eval_value(args)))
            }
            Expr::Logic(LogicOp::And, a, b) => f64::from(is_true(a) && is_true(b)),
            Expr::Logic(LogicOp::Or, a, b) => f64::from(is_true(a) || is_true(b)),
            Expr::Ternary(cond, then_e, else_e) => {
                let branch = if is_true(cond) { then_e } else { else_e };
                branch.eval_value(args)
            }
            Expr::Call(name, list) => Self::eval_call(name, list, args),
        }
    }

    /// Value of a function call. Out of line to keep the recursion through the arithmetic
    /// operators light.
    #[inline(never)]
    fn eval_call(name: &str, list: &[Expr], args: &[f64]) -> f64 {
        match (name, list) {
            ("pi", []) => PI,
            (f, [x]) => unary_math(f, x.eval_value(args)).map_or(f64::NAN, |(v, _)| v),
            (f, [x, y]) => {
                let (x, y) = (x.eval_value(args), y.eval_value(args));
                match f {
                    "pow" | "power" => x.powf(y),
                    "atan2" => x.atan2(y),
                    "min" if x < y => x,
                    "max" if x > y => x,
                    "min" | "max" => y,
                    _ => f64::NAN,
                }
            }
            _ => f64::NAN,
        }
    }

    /// The value and its derivative in argument `wrt` (`0.0` for `None`).
    pub fn eval(&self, args: &[f64], wrt: Option<usize>) -> (f64, f64) {
        let Some(wrt) = wrt else {
            return (self.eval_value(args), 0.0);
        };
        let (value, gradient) = self.eval_grad(args);
        (value, gradient.get(wrt).copied().unwrap_or(0.0))
    }

    /// Forward pass populating the reverse-mode tape, returning `(tape_index, value)`.
    fn forward(&self, args: &[f64], tape: &mut Vec<TapeOp>, oob: &mut bool) -> (usize, f64) {
        match self {
            Expr::Number(v) => record(tape, TapeOp::Const, *v),
            Expr::Arg(i) => match args.get(*i) {
                Some(&v) => record(tape, TapeOp::Arg(*i), v),
                None => {
                    *oob = true;
                    record(tape, TapeOp::Const, f64::NAN)
                }
            },
            Expr::Neg(e) => {
                let (ia, a) = e.forward(args, tape, oob);
                record(tape, TapeOp::Unary(ia, -1.0), -a)
            }
            Expr::Not(_) | Expr::Compare(..) | Expr::Logic(..) => {
                record(tape, TapeOp::Const, self.eval_value(args))
            }
            Expr::Ternary(cond, then_e, else_e) => {
                let is_true = cond.eval_value(args) != 0.0;
                let branch = if is_true { then_e } else { else_e };
                branch.forward(args, tape, oob)
            }
            Expr::Binary(op, a, b) => {
                let (ia, x) = a.forward(args, tape, oob);
                let (ib, y) = b.forward(args, tape, oob);
                let (v, dx, dy) = match op {
                    '+' => (x + y, 1.0, 1.0),
                    '-' => (x - y, 1.0, -1.0),
                    '*' => (x * y, y, x),
                    '/' => (x / y, 1.0 / y, -x / (y * y)),
                    _ => pow_partials(x, y, matches!(b.as_ref(), Expr::Number(_))),
                };
                record(tape, TapeOp::Binary(ia, dx, ib, dy), v)
            }
            Expr::Call(name, list) => match (name.as_str(), list.as_slice()) {
                ("pi", []) => record(tape, TapeOp::Const, PI),
                (f, [x]) => {
                    let (ix, x) = x.forward(args, tape, oob);
                    let (v, dv) = unary_math(f, x).unwrap_or((f64::NAN, f64::NAN));
                    record(tape, TapeOp::Unary(ix, dv), v)
                }
                (f, [x, y]) => {
                    let y_is_const = matches!(y, Expr::Number(_));
                    let (ix, x) = x.forward(args, tape, oob);
                    let (iy, y) = y.forward(args, tape, oob);
                    match binary_math(f, x, y, y_is_const) {
                        Some((v, dx, dy)) => record(tape, TapeOp::Binary(ix, dx, iy, dy), v),
                        None => record(tape, TapeOp::Const, f64::NAN),
                    }
                }
                _ => record(tape, TapeOp::Const, f64::NAN),
            },
        }
    }

    /// Single-pass reverse-mode AD writing the gradient with respect to `args` into `out` using
    /// reusable `scratch` buffers (zero heap allocations in steady state).
    ///
    /// `out` is zeroed before accumulation (or filled with `NaN` when an out-of-bounds `@k`
    /// argument is encountered, matching [`Self::eval_grad`]). Any `@k` with `k >= out.len()` is
    /// ignored for gradient output while still contributing to the returned value.
    pub fn eval_grad_into(&self, args: &[f64], scratch: &mut ExprScratch, out: &mut [f64]) -> f64 {
        scratch.tape.clear();
        let mut oob = false;
        let (root, val) = self.forward(args, &mut scratch.tape, &mut oob);
        if oob {
            out.fill(f64::NAN);
            return f64::NAN;
        }
        let tape_len = scratch.tape.len();
        scratch.adj.clear();
        scratch.adj.resize(tape_len, 0.0);
        scratch.adj[root] = 1.0;
        out.fill(0.0);
        for i in (0..tape_len).rev() {
            let a = scratch.adj[i];
            if a == 0.0 {
                continue;
            }
            match scratch.tape[i] {
                TapeOp::Const => {}
                TapeOp::Arg(k) => {
                    if let Some(slot) = out.get_mut(k) {
                        *slot += a;
                    }
                }
                TapeOp::Unary(c, dc) => {
                    if dc != 0.0 {
                        scratch.adj[c] += a * dc;
                    }
                }
                TapeOp::Binary(c1, dc1, c2, dc2) => {
                    if dc1 != 0.0 {
                        scratch.adj[c1] += a * dc1;
                    }
                    if dc2 != 0.0 {
                        scratch.adj[c2] += a * dc2;
                    }
                }
            }
        }
        val
    }

    /// Single-pass evaluation returning `(value, gradient)` with respect to all `args` via reverse-mode AD.
    pub fn eval_grad(&self, args: &[f64]) -> (f64, Vec<f64>) {
        let mut scratch = ExprScratch::new();
        let mut grad = vec![0.0; args.len()];
        let val = self.eval_grad_into(args, &mut scratch, &mut grad);
        (val, grad)
    }

    /// Validate that every `@i` argument index referenced by this expression is `< n_args` (`CARD-08`).
    pub fn check_args(&self, n_args: usize) -> Result<(), String> {
        if let Some(max_idx) = self.max_arg() {
            if max_idx >= n_args {
                return Err(format!(
                    "formula references @{max_idx}, but only {n_args} argument(s) were provided"
                ));
            }
        }
        Ok(())
    }

    /// Checked value evaluation returning `Err` if any `@i` is out of bounds (`CARD-08`).
    pub fn try_eval_value(&self, args: &[f64]) -> Result<f64, String> {
        self.check_args(args.len())?;
        Ok(self.eval_value(args))
    }

    /// Checked value-and-derivative evaluation returning `Err` if any `@i` is out of bounds (`CARD-08`).
    pub fn try_eval(&self, args: &[f64], wrt: Option<usize>) -> Result<(f64, f64), String> {
        self.check_args(args.len())?;
        Ok(self.eval(args, wrt))
    }

    /// Checked reverse-mode AD evaluation returning `Err` if any `@i` is out of bounds (`CARD-08`).
    pub fn try_eval_grad(&self, args: &[f64]) -> Result<(f64, Vec<f64>), String> {
        self.check_args(args.len())?;
        Ok(self.eval_grad(args))
    }

    /// Visit the direct subexpressions in order until `visit` returns `true`; tells whether it did.
    pub(crate) fn any_child<'a>(&'a self, visit: &mut dyn FnMut(&'a Expr) -> bool) -> bool {
        match self {
            Expr::Number(_) | Expr::Arg(_) => false,
            Expr::Neg(a) | Expr::Not(a) => visit(a),
            Expr::Binary(_, a, b) | Expr::Compare(_, a, b) | Expr::Logic(_, a, b) => {
                visit(a) || visit(b)
            }
            Expr::Ternary(c, a, b) => visit(c) || visit(a) || visit(b),
            Expr::Call(_, args) => args.iter().any(visit),
        }
    }

    /// Highest argument index `@i` referenced by this expression, or `None` if constant.
    pub fn max_arg(&self) -> Option<usize> {
        if let Expr::Arg(i) = self {
            return Some(*i);
        }
        let mut highest = None;
        self.any_child(&mut |child| {
            highest = highest.max(child.max_arg());
            false
        });
        highest
    }

    /// Function names the evaluator does not know, for an early error.
    pub fn check(&self) -> Result<(), String> {
        if let Expr::Call(name, list) = self {
            let known = match list.len() {
                0 => name == "pi",
                1 => unary_math(name, 0.0).is_some(),
                2 => binary_math(name, 0.0, 0.0, true).is_some(),
                _ => false,
            };
            if !known {
                return Err(format!(
                    "function {name} with {} arguments is not known",
                    list.len()
                ));
            }
        }
        let mut result = Ok(());
        self.any_child(&mut |child| {
            result = child.check();
            result.is_err()
        });
        result
    }
}

#[cfg(test)]
mod tests {
    use super::parse;

    #[test]
    fn values_and_derivatives() {
        let e = parse("(@0*@1)/(1+exp(@0))").unwrap();
        let args = [0.3, 2.0];
        let (_, d) = e.eval(&args, Some(0));
        let h = 1e-6;
        let (up, _) = e.eval(&[args[0] + h, args[1]], None);
        let (dn, _) = e.eval(&[args[0] - h, args[1]], None);
        assert!((d - (up - dn) / (2.0 * h)).abs() < 1e-8);
        assert_eq!(parse("2^3").unwrap().eval(&[], None).0, 8.0);
        assert!(parse("1 +").is_err());

        let (v, grad) = e.eval_grad(&args);
        assert!((v - e.eval(&args, None).0).abs() < 1e-14);
        assert!((grad[0] - d).abs() < 1e-14);
        assert!((grad[1] - e.eval(&args, Some(1)).1).abs() < 1e-14);
    }

    #[test]
    fn extended_math_and_ternary_grad() {
        let exprs = [
            "sin(@0) + cos(@1) + tan(@0 * 0.5)",
            "asin(@0 * 0.5) + acos(@1 * 0.25) + atan(@0)",
            "TMath::ATan2(@0, @1) + tmath::sinh(@0) + TMATH::cosh(@1) + tanh(@0 - @1)",
            "TMath::Erf(@0) + TMath::Erfc(@1) + log(@1 + 2.0) + log10(@1 + 3.0) + sqrt(@1 + 2.0)",
            "abs(@0 - 0.1) + pow(@1 + 1.0, @0 + 2.0) + min(@0, @1) + max(@0, @1)",
            "@0 > 0 ? (@0 * @0 + @1) : (-@0 * 3.0 + @1)",
            "@0 <= 0.5 && @1 >= 0.5 ? exp(@0) : exp(@1)",
        ];
        let args = [0.4, 1.3];
        let h = 1e-6;
        for src in exprs {
            let e = parse(src).unwrap();
            e.check().unwrap();
            let (v, g) = e.eval_grad(&args);
            for k in 0..args.len() {
                let mut up = args;
                let mut dn = args;
                up[k] += h;
                dn[k] -= h;
                let fd = (e.eval_value(&up) - e.eval_value(&dn)) / (2.0 * h);
                let (ev, ed) = e.eval(&args, Some(k));
                assert!((ev - v).abs() < 1e-12, "{src}: value mismatch");
                assert!(
                    (ed - g[k]).abs() < 1e-12,
                    "{src}: eval vs eval_grad mismatch on arg {k}"
                );
                assert!(
                    (g[k] - fd).abs() < 1e-7,
                    "{src}: arg {k} grad {} vs fd {fd}",
                    g[k]
                );
            }
        }
    }

    #[test]
    fn eval_grad_into_matches_eval_grad_and_reuses_scratch() {
        use super::ExprScratch;
        let mut scratch = ExprScratch::new();
        let exprs = [
            "(@0 * @1) / (1.0 + exp(@0)) + sin(@2)",
            "pow(@0 + 2.0, @1) + atan2(@2, @0 + 1.0)",
            "@0 > 0.5 ? exp(-@0 * @1) : sqrt(@1 + 1.0) + @2",
        ];
        let args = [0.7, 1.4, -0.3];
        let mut out = [99.0_f64; 3];
        for src in exprs {
            let e = parse(src).unwrap();
            let (v_ref, g_ref) = e.eval_grad(&args);
            let v_into = e.eval_grad_into(&args, &mut scratch, &mut out);
            assert_eq!(v_into.to_bits(), v_ref.to_bits());
            for k in 0..3 {
                assert_eq!(out[k].to_bits(), g_ref[k].to_bits());
            }
        }
        // Out-of-bounds arg produces NaN across value and out slice.
        let oob_expr = parse("@0 + @5").unwrap();
        let mut oob_out = [1.0_f64; 2];
        let v_oob = oob_expr.eval_grad_into(&[1.0, 2.0], &mut scratch, &mut oob_out);
        assert!(v_oob.is_nan());
        assert!(oob_out.iter().all(|x| x.is_nan()));
    }
}
