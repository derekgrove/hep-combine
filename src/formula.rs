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

struct Parser<'a> {
    text: &'a [u8],
    at: usize,
    depth: usize,
}

impl Parser<'_> {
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

    fn expr(&mut self) -> Result<Expr, String> {
        self.ternary()
    }

    fn ternary(&mut self) -> Result<Expr, String> {
        let cond = self.logical_or()?;
        if self.peek() == Some(b'?') {
            self.at += 1;
            let then_branch = self.with_depth(Self::expr)?;
            if self.peek() != Some(b':') {
                return Err("missing : in ternary expression".into());
            }
            self.at += 1;
            let else_branch = self.with_depth(Self::ternary)?;
            return Ok(Expr::Ternary(
                Box::new(cond),
                Box::new(then_branch),
                Box::new(else_branch),
            ));
        }
        Ok(cond)
    }

    fn logical_or(&mut self) -> Result<Expr, String> {
        let mut left = self.logical_and()?;
        while self.starts_with(b"||") {
            self.at += 2;
            let right = self.logical_and()?;
            left = Expr::Logic(LogicOp::Or, Box::new(left), Box::new(right));
        }
        Ok(left)
    }

    fn logical_and(&mut self) -> Result<Expr, String> {
        let mut left = self.equality()?;
        while self.starts_with(b"&&") {
            self.at += 2;
            let right = self.equality()?;
            left = Expr::Logic(LogicOp::And, Box::new(left), Box::new(right));
        }
        Ok(left)
    }

    fn equality(&mut self) -> Result<Expr, String> {
        let mut left = self.relational()?;
        loop {
            let op = if self.starts_with(b"==") {
                self.at += 2;
                CmpOp::Eq
            } else if self.starts_with(b"!=") {
                self.at += 2;
                CmpOp::Ne
            } else {
                break;
            };
            let right = self.relational()?;
            left = Expr::Compare(op, Box::new(left), Box::new(right));
        }
        Ok(left)
    }

    fn relational(&mut self) -> Result<Expr, String> {
        let mut left = self.sum()?;
        loop {
            let op = if self.starts_with(b"<=") {
                self.at += 2;
                CmpOp::Le
            } else if self.starts_with(b">=") {
                self.at += 2;
                CmpOp::Ge
            } else if self.peek() == Some(b'<') {
                self.at += 1;
                CmpOp::Lt
            } else if self.peek() == Some(b'>') {
                self.at += 1;
                CmpOp::Gt
            } else {
                break;
            };
            let right = self.sum()?;
            left = Expr::Compare(op, Box::new(left), Box::new(right));
        }
        Ok(left)
    }

    fn sum(&mut self) -> Result<Expr, String> {
        let mut left = self.product()?;
        while let Some(c @ (b'+' | b'-')) = self.peek() {
            self.at += 1;
            left = Expr::Binary(c as char, Box::new(left), Box::new(self.product()?));
        }
        Ok(left)
    }

    fn product(&mut self) -> Result<Expr, String> {
        let mut left = self.unary()?;
        loop {
            if self.starts_with(b"**") {
                // `**` binds tighter as power inside unary; never consumed as `*`
                break;
            }
            match self.peek() {
                Some(c @ (b'*' | b'/')) => {
                    self.at += 1;
                    left = Expr::Binary(c as char, Box::new(left), Box::new(self.unary()?));
                }
                _ => break,
            }
        }
        Ok(left)
    }

    fn unary(&mut self) -> Result<Expr, String> {
        match self.peek() {
            Some(b'-') => {
                self.at += 1;
                return Ok(Expr::Neg(Box::new(self.with_depth(Self::unary)?)));
            }
            Some(b'+') => {
                self.at += 1;
                return self.with_depth(Self::unary);
            }
            Some(b'!') if !self.starts_with(b"!=") => {
                self.at += 1;
                return Ok(Expr::Not(Box::new(self.with_depth(Self::unary)?)));
            }
            _ => {}
        }
        let base = self.atom()?;
        if self.peek() == Some(b'^') {
            self.at += 1;
            return Ok(Expr::Binary(
                '^',
                Box::new(base),
                Box::new(self.with_depth(Self::unary)?),
            ));
        }
        if self.starts_with(b"**") {
            self.at += 2;
            return Ok(Expr::Binary(
                '^',
                Box::new(base),
                Box::new(self.with_depth(Self::unary)?),
            ));
        }
        Ok(base)
    }

    fn atom(&mut self) -> Result<Expr, String> {
        match self.peek() {
            Some(b'(') => {
                self.at += 1;
                let e = self.with_depth(Self::expr)?;
                if self.peek() != Some(b')') {
                    return Err("missing )".into());
                }
                self.at += 1;
                Ok(e)
            }
            Some(b'@') => {
                self.at += 1;
                let start = self.at;
                while self.at < self.text.len() && self.text[self.at].is_ascii_digit() {
                    self.at += 1;
                }
                let digits = std::str::from_utf8(&self.text[start..self.at]).unwrap();
                digits
                    .parse()
                    .map(Expr::Arg)
                    .map_err(|_| "@ needs a number".to_string())
            }
            Some(c) if c.is_ascii_digit() || c == b'.' => {
                let start = self.at;
                while self.at < self.text.len() {
                    let d = self.text[self.at];
                    let exponent_sign = (d == b'-' || d == b'+')
                        && self.at > start
                        && matches!(self.text[self.at - 1], b'e' | b'E');
                    if d.is_ascii_digit() || d == b'.' || d == b'e' || d == b'E' || exponent_sign {
                        self.at += 1;
                    } else {
                        break;
                    }
                }
                let s = std::str::from_utf8(&self.text[start..self.at]).unwrap();
                s.parse()
                    .map(Expr::Number)
                    .map_err(|_| format!("bad number {s}"))
            }
            Some(c) if c.is_ascii_alphabetic() || c == b'_' => {
                let start = self.at;
                while self.at < self.text.len()
                    && (self.text[self.at].is_ascii_alphanumeric()
                        || self.text[self.at] == b':'
                        || self.text[self.at] == b'_')
                {
                    self.at += 1;
                }
                let raw = std::str::from_utf8(&self.text[start..self.at]).unwrap();
                let lowered = raw.to_ascii_lowercase();
                let name = lowered.replace("tmath::", "");
                if self.peek() != Some(b'(') {
                    return Err(format!(
                        "{name}: only functions are known here, use @i for variables"
                    ));
                }
                self.at += 1;
                let mut args = Vec::new();
                if self.peek() != Some(b')') {
                    args.push(self.with_depth(Self::expr)?);
                    while self.peek() == Some(b',') {
                        self.at += 1;
                        args.push(self.with_depth(Self::expr)?);
                    }
                }
                if self.peek() != Some(b')') {
                    return Err("missing )".into());
                }
                self.at += 1;
                Ok(Expr::Call(name, args))
            }
            other => Err(format!("unexpected {:?}", other.map(|c| c as char))),
        }
    }
}

/// Parse a formula's text.
pub fn parse(text: &str) -> Result<Expr, String> {
    let mut p = Parser {
        text: text.as_bytes(),
        at: 0,
        depth: 0,
    };
    let e = p.expr()?;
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

fn eval_cmp(op: CmpOp, x: f64, y: f64) -> f64 {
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
        match self {
            Expr::Number(v) => *v,
            Expr::Arg(i) => args[*i],
            Expr::Neg(e) => -e.eval_value(args),
            Expr::Not(e) => {
                if e.eval_value(args) == 0.0 {
                    1.0
                } else {
                    0.0
                }
            }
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
            Expr::Compare(op, a, b) => eval_cmp(*op, a.eval_value(args), b.eval_value(args)),
            Expr::Logic(LogicOp::And, a, b) => {
                if a.eval_value(args) != 0.0 && b.eval_value(args) != 0.0 {
                    1.0
                } else {
                    0.0
                }
            }
            Expr::Logic(LogicOp::Or, a, b) => {
                if a.eval_value(args) != 0.0 || b.eval_value(args) != 0.0 {
                    1.0
                } else {
                    0.0
                }
            }
            Expr::Ternary(cond, then_e, else_e) => {
                if cond.eval_value(args) != 0.0 {
                    then_e.eval_value(args)
                } else {
                    else_e.eval_value(args)
                }
            }
            Expr::Call(name, list) => match (name.as_str(), list.len()) {
                ("pi", 0) => PI,
                (f, 1) => unary_math(f, list[0].eval_value(args))
                    .map(|(v, _)| v)
                    .unwrap_or(f64::NAN),
                ("pow" | "power", 2) => list[0].eval_value(args).powf(list[1].eval_value(args)),
                ("atan2", 2) => list[0].eval_value(args).atan2(list[1].eval_value(args)),
                ("min", 2) => {
                    let (x, y) = (list[0].eval_value(args), list[1].eval_value(args));
                    if x < y { x } else { y }
                }
                ("max", 2) => {
                    let (x, y) = (list[0].eval_value(args), list[1].eval_value(args));
                    if x > y { x } else { y }
                }
                _ => f64::NAN,
            },
        }
    }

    /// The value and its derivative in argument `wrt`.
    pub fn eval(&self, args: &[f64], wrt: Option<usize>) -> (f64, f64) {
        if wrt.is_none() {
            return (self.eval_value(args), 0.0);
        }
        match self {
            Expr::Number(v) => (*v, 0.0),
            Expr::Arg(i) => (args[*i], if wrt == Some(*i) { 1.0 } else { 0.0 }),
            Expr::Neg(e) => {
                let (v, d) = e.eval(args, wrt);
                (-v, -d)
            }
            Expr::Not(e) => (
                if e.eval_value(args) == 0.0 { 1.0 } else { 0.0 },
                0.0,
            ),
            Expr::Compare(op, a, b) => (eval_cmp(*op, a.eval_value(args), b.eval_value(args)), 0.0),
            Expr::Logic(LogicOp::And, a, b) => {
                let v = if a.eval_value(args) != 0.0 && b.eval_value(args) != 0.0 {
                    1.0
                } else {
                    0.0
                };
                (v, 0.0)
            }
            Expr::Logic(LogicOp::Or, a, b) => {
                let v = if a.eval_value(args) != 0.0 || b.eval_value(args) != 0.0 {
                    1.0
                } else {
                    0.0
                };
                (v, 0.0)
            }
            Expr::Ternary(cond, then_e, else_e) => {
                if cond.eval_value(args) != 0.0 {
                    then_e.eval(args, wrt)
                } else {
                    else_e.eval(args, wrt)
                }
            }
            Expr::Binary(op, a, b) => {
                let ((x, dx), (y, dy)) = (a.eval(args, wrt), b.eval(args, wrt));
                match op {
                    '+' => (x + y, dx + dy),
                    '-' => (x - y, dx - dy),
                    '*' => (x * y, dx * y + x * dy),
                    '/' => (x / y, (dx * y - x * dy) / (y * y)),
                    _ => pow(x, dx, y, dy),
                }
            }
            Expr::Call(name, list) => match (name.as_str(), list.len()) {
                ("pi", 0) => (PI, 0.0),
                (f, 1) => {
                    let (x, dx) = list[0].eval(args, wrt);
                    match unary_math(f, x) {
                        Some((v, dv)) => (v, if dx == 0.0 { 0.0 } else { dv * dx }),
                        None => (f64::NAN, f64::NAN),
                    }
                }
                ("pow" | "power", 2) => {
                    let ((x, dx), (y, dy)) = (list[0].eval(args, wrt), list[1].eval(args, wrt));
                    pow(x, dx, y, dy)
                }
                ("atan2", 2) => {
                    let ((y, dy), (x, dx)) = (list[0].eval(args, wrt), list[1].eval(args, wrt));
                    let r2 = x * x + y * y;
                    let d = (x * dy - y * dx) / r2;
                    (y.atan2(x), d)
                }
                ("min", 2) => {
                    let (a, b) = (list[0].eval(args, wrt), list[1].eval(args, wrt));
                    if a.0 < b.0 { a } else { b }
                }
                ("max", 2) => {
                    let (a, b) = (list[0].eval(args, wrt), list[1].eval(args, wrt));
                    if a.0 > b.0 { a } else { b }
                }
                _ => (f64::NAN, f64::NAN),
            },
        }
    }

    /// Forward pass populating the reverse-mode tape, returning `(tape_index, value)`.
    fn forward(&self, args: &[f64], tape: &mut Vec<TapeOp>) -> (usize, f64) {
        match self {
            Expr::Number(v) => {
                let idx = tape.len();
                tape.push(TapeOp::Const);
                (idx, *v)
            }
            Expr::Arg(i) => {
                let idx = tape.len();
                tape.push(TapeOp::Arg(*i));
                (idx, args[*i])
            }
            Expr::Neg(e) => {
                let (ia, a) = e.forward(args, tape);
                let idx = tape.len();
                tape.push(TapeOp::Unary(ia, -1.0));
                (idx, -a)
            }
            Expr::Not(e) => {
                let v = if e.eval_value(args) == 0.0 { 1.0 } else { 0.0 };
                let idx = tape.len();
                tape.push(TapeOp::Const);
                (idx, v)
            }
            Expr::Compare(op, a, b) => {
                let v = eval_cmp(*op, a.eval_value(args), b.eval_value(args));
                let idx = tape.len();
                tape.push(TapeOp::Const);
                (idx, v)
            }
            Expr::Logic(LogicOp::And, a, b) => {
                let v = if a.eval_value(args) != 0.0 && b.eval_value(args) != 0.0 {
                    1.0
                } else {
                    0.0
                };
                let idx = tape.len();
                tape.push(TapeOp::Const);
                (idx, v)
            }
            Expr::Logic(LogicOp::Or, a, b) => {
                let v = if a.eval_value(args) != 0.0 || b.eval_value(args) != 0.0 {
                    1.0
                } else {
                    0.0
                };
                let idx = tape.len();
                tape.push(TapeOp::Const);
                (idx, v)
            }
            Expr::Ternary(cond, then_e, else_e) => {
                if cond.eval_value(args) != 0.0 {
                    then_e.forward(args, tape)
                } else {
                    else_e.forward(args, tape)
                }
            }
            Expr::Binary(op, a, b) => {
                let (ia, x) = a.forward(args, tape);
                let (ib, y) = b.forward(args, tape);
                let (v, dx, dy) = match op {
                    '+' => (x + y, 1.0, 1.0),
                    '-' => (x - y, 1.0, -1.0),
                    '*' => (x * y, y, x),
                    '/' => (x / y, 1.0 / y, -x / (y * y)),
                    _ => pow_partials(x, y, matches!(b.as_ref(), Expr::Number(_))),
                };
                let idx = tape.len();
                tape.push(TapeOp::Binary(ia, dx, ib, dy));
                (idx, v)
            }
            Expr::Call(name, list) => match (name.as_str(), list.len()) {
                ("pi", 0) => {
                    let idx = tape.len();
                    tape.push(TapeOp::Const);
                    (idx, PI)
                }
                (f, 1) => {
                    let (ix, x) = list[0].forward(args, tape);
                    let (v, dv) = unary_math(f, x).unwrap_or((f64::NAN, f64::NAN));
                    let idx = tape.len();
                    tape.push(TapeOp::Unary(ix, dv));
                    (idx, v)
                }
                ("pow" | "power", 2) => {
                    let (ix, x) = list[0].forward(args, tape);
                    let (iy, y) = list[1].forward(args, tape);
                    let (v, dx, dy) = pow_partials(x, y, matches!(&list[1], Expr::Number(_)));
                    let idx = tape.len();
                    tape.push(TapeOp::Binary(ix, dx, iy, dy));
                    (idx, v)
                }
                ("atan2", 2) => {
                    let (iy, y) = list[0].forward(args, tape);
                    let (ix, x) = list[1].forward(args, tape);
                    let r2 = x * x + y * y;
                    let idx = tape.len();
                    tape.push(TapeOp::Binary(iy, x / r2, ix, -y / r2));
                    (idx, y.atan2(x))
                }
                ("min", 2) => {
                    let (ia, x) = list[0].forward(args, tape);
                    let (ib, y) = list[1].forward(args, tape);
                    if x < y { (ia, x) } else { (ib, y) }
                }
                ("max", 2) => {
                    let (ia, x) = list[0].forward(args, tape);
                    let (ib, y) = list[1].forward(args, tape);
                    if x > y { (ia, x) } else { (ib, y) }
                }
                _ => {
                    let idx = tape.len();
                    tape.push(TapeOp::Const);
                    (idx, f64::NAN)
                }
            },
        }
    }

    /// Single-pass evaluation returning `(value, gradient)` with respect to all `args` via reverse-mode AD.
    pub fn eval_grad(&self, args: &[f64]) -> (f64, Vec<f64>) {
        let mut tape = Vec::new();
        let (root, val) = self.forward(args, &mut tape);
        let mut adj = vec![0.0; tape.len()];
        adj[root] = 1.0;
        let mut grad = vec![0.0; args.len()];
        for i in (0..tape.len()).rev() {
            let a = adj[i];
            if a == 0.0 {
                continue;
            }
            match tape[i] {
                TapeOp::Const => {}
                TapeOp::Arg(k) => {
                    if k < grad.len() {
                        grad[k] += a;
                    }
                }
                TapeOp::Unary(c, dc) => {
                    if dc != 0.0 {
                        adj[c] += a * dc;
                    }
                }
                TapeOp::Binary(c1, dc1, c2, dc2) => {
                    if dc1 != 0.0 {
                        adj[c1] += a * dc1;
                    }
                    if dc2 != 0.0 {
                        adj[c2] += a * dc2;
                    }
                }
            }
        }
        (val, grad)
    }

    /// Highest argument index `@i` referenced by this expression, or `None` if constant.
    pub fn max_arg(&self) -> Option<usize> {
        match self {
            Expr::Number(_) => None,
            Expr::Arg(i) => Some(*i),
            Expr::Neg(e) | Expr::Not(e) => e.max_arg(),
            Expr::Binary(_, a, b) | Expr::Compare(_, a, b) | Expr::Logic(_, a, b) => {
                match (a.max_arg(), b.max_arg()) {
                    (Some(x), Some(y)) => Some(x.max(y)),
                    (x, y) => x.or(y),
                }
            }
            Expr::Ternary(c, t, f) => [c.max_arg(), t.max_arg(), f.max_arg()]
                .into_iter()
                .flatten()
                .max(),
            Expr::Call(_, list) => list.iter().filter_map(Expr::max_arg).max(),
        }
    }

    /// Function names the evaluator does not know, for an early error.
    pub fn check(&self) -> Result<(), String> {
        match self {
            Expr::Neg(e) | Expr::Not(e) => e.check(),
            Expr::Binary(_, a, b) | Expr::Compare(_, a, b) | Expr::Logic(_, a, b) => {
                a.check()?;
                b.check()
            }
            Expr::Ternary(c, t, f) => {
                c.check()?;
                t.check()?;
                f.check()
            }
            Expr::Call(name, list) => {
                let known = matches!(
                    (name.as_str(), list.len()),
                    ("pi", 0)
                        | (
                            "sin"
                                | "cos"
                                | "tan"
                                | "asin"
                                | "acos"
                                | "atan"
                                | "sinh"
                                | "cosh"
                                | "tanh"
                                | "erf"
                                | "erfc"
                                | "exp"
                                | "log"
                                | "ln"
                                | "log10"
                                | "sqrt"
                                | "abs",
                            1
                        )
                        | ("atan2" | "pow" | "power" | "min" | "max", 2)
                );
                if !known {
                    return Err(format!(
                        "function {name} with {} arguments is not known",
                        list.len()
                    ));
                }
                list.iter().try_for_each(Expr::check)
            }
            _ => Ok(()),
        }
    }
}

fn pow(x: f64, dx: f64, y: f64, dy: f64) -> (f64, f64) {
    let (v, px, py) = pow_partials(x, y, dy == 0.0);
    let by_x = if dx != 0.0 { px * dx } else { 0.0 };
    let by_y = if dy != 0.0 { py * dy } else { 0.0 };
    (v, by_x + by_y)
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
                assert!((ed - g[k]).abs() < 1e-12, "{src}: eval vs eval_grad mismatch on arg {k}");
                assert!((g[k] - fd).abs() < 1e-7, "{src}: arg {k} grad {} vs fd {fd}", g[k]);
            }
        }
    }
}
