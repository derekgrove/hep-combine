//! The arithmetic of a rateParam formula (`(@0*@1)` with `a,b`): numbers, `@i`, + - * / ^, parentheses, and
//! exp, log, log10, sqrt, abs, pow, min, max. Evaluated with its derivative in one chosen dependency.

/// A parsed formula.
#[derive(Debug, Clone, PartialEq)]
pub enum Expr {
    Number(f64),
    Arg(usize),
    Neg(Box<Expr>),
    Binary(char, Box<Expr>, Box<Expr>),
    Call(String, Vec<Expr>),
}

struct Parser<'a> {
    text: &'a [u8],
    at: usize,
}

impl Parser<'_> {
    fn skip(&mut self) {
        while self.at < self.text.len() && self.text[self.at].is_ascii_whitespace() {
            self.at += 1;
        }
    }
    fn peek(&mut self) -> Option<u8> {
        self.skip();
        self.text.get(self.at).copied()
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
        while let Some(c @ (b'*' | b'/')) = self.peek() {
            self.at += 1;
            left = Expr::Binary(c as char, Box::new(left), Box::new(self.unary()?));
        }
        Ok(left)
    }
    fn unary(&mut self) -> Result<Expr, String> {
        if self.peek() == Some(b'-') {
            self.at += 1;
            return Ok(Expr::Neg(Box::new(self.unary()?)));
        }
        let base = self.atom()?;
        if self.peek() == Some(b'^') {
            self.at += 1;
            return Ok(Expr::Binary('^', Box::new(base), Box::new(self.unary()?)));
        }
        Ok(base)
    }
    fn atom(&mut self) -> Result<Expr, String> {
        match self.peek() {
            Some(b'(') => {
                self.at += 1;
                let e = self.sum()?;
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
                digits.parse().map(Expr::Arg).map_err(|_| "@ needs a number".to_string())
            }
            Some(c) if c.is_ascii_digit() || c == b'.' => {
                let start = self.at;
                while self.at < self.text.len() {
                    let d = self.text[self.at];
                    let exponent_sign = (d == b'-' || d == b'+') && matches!(self.text[self.at - 1], b'e' | b'E');
                    if d.is_ascii_digit() || d == b'.' || d == b'e' || d == b'E' || exponent_sign {
                        self.at += 1;
                    } else {
                        break;
                    }
                }
                let s = std::str::from_utf8(&self.text[start..self.at]).unwrap();
                s.parse().map(Expr::Number).map_err(|_| format!("bad number {s}"))
            }
            Some(c) if c.is_ascii_alphabetic() => {
                let start = self.at;
                while self.at < self.text.len() && (self.text[self.at].is_ascii_alphanumeric() || self.text[self.at] == b':') {
                    self.at += 1;
                }
                let name = std::str::from_utf8(&self.text[start..self.at]).unwrap().replace("TMath::", "").to_lowercase();
                if self.peek() != Some(b'(') {
                    return Err(format!("{name}: only functions are known here, use @i for variables"));
                }
                self.at += 1;
                let mut args = vec![self.sum()?];
                while self.peek() == Some(b',') {
                    self.at += 1;
                    args.push(self.sum()?);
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
    let mut p = Parser { text: text.as_bytes(), at: 0 };
    let e = p.sum()?;
    if p.peek().is_some() {
        return Err(format!("{text}: trailing text"));
    }
    Ok(e)
}

impl Expr {
    /// The value and its derivative in argument `wrt`.
    pub fn eval(&self, args: &[f64], wrt: Option<usize>) -> (f64, f64) {
        match self {
            Expr::Number(v) => (*v, 0.0),
            Expr::Arg(i) => (args[*i], if wrt == Some(*i) { 1.0 } else { 0.0 }),
            Expr::Neg(e) => {
                let (v, d) = e.eval(args, wrt);
                (-v, -d)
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
            Expr::Call(name, list) => {
                let e: Vec<(f64, f64)> = list.iter().map(|a| a.eval(args, wrt)).collect();
                let (x, dx) = e[0];
                match (name.as_str(), e.len()) {
                    ("exp", 1) => (x.exp(), x.exp() * dx),
                    ("log" | "ln", 1) => (x.ln(), dx / x),
                    ("log10", 1) => (x.log10(), dx / (x * std::f64::consts::LN_10)),
                    ("sqrt", 1) => (x.sqrt(), 0.5 * dx / x.sqrt()),
                    ("abs", 1) => (x.abs(), x.signum() * dx),
                    ("pow" | "power", 2) => pow(x, dx, e[1].0, e[1].1),
                    ("min", 2) => if x < e[1].0 { e[0] } else { e[1] },
                    ("max", 2) => if x > e[1].0 { e[0] } else { e[1] },
                    _ => (f64::NAN, f64::NAN),
                }
            }
        }
    }

    /// Function names the evaluator does not know, for an early error.
    pub fn check(&self) -> Result<(), String> {
        match self {
            Expr::Neg(e) => e.check(),
            Expr::Binary(_, a, b) => a.check().and(b.check()),
            Expr::Call(name, list) => {
                let known = matches!(
                    (name.as_str(), list.len()),
                    ("exp" | "log" | "ln" | "log10" | "sqrt" | "abs", 1) | ("pow" | "power" | "min" | "max", 2)
                );
                if !known {
                    return Err(format!("function {name} with {} arguments is not known", list.len()));
                }
                list.iter().try_for_each(Expr::check)
            }
            _ => Ok(()),
        }
    }
}

fn pow(x: f64, dx: f64, y: f64, dy: f64) -> (f64, f64) {
    let v = x.powf(y);
    let by_x = if dx != 0.0 { y * x.powf(y - 1.0) * dx } else { 0.0 };
    let by_y = if dy != 0.0 { v * x.ln() * dy } else { 0.0 };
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
    }
}
