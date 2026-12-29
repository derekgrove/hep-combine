//! Expressions under construction, and RooFit's formula syntax in terms of [`crate::formula`].

use std::ops::{Add, Div, Mul, Neg, Sub};

use crate::formula::{CmpOp, Expr};
use crate::pdfs::{GenericArg, GenericPdf, ParamRef, VarBinding};

/// Largest formula that is written out. Functions that use each other more than once double it at
/// every step; beyond this their arguments stay functions of their own.
const MAX_FORMULA_NODES: usize = 200_000;

/// A formula and what its arguments stand for.
#[derive(Debug, Clone)]
pub(super) struct LoweredExpr {
    pub(super) expr: Expr,
    /// `@k` is `bindings[k]`, each one there once. Constants and formulas are never in this
    /// list: they are part of `expr`.
    bindings: Vec<ParamRef>,
}

impl From<ParamRef> for LoweredExpr {
    fn from(value: ParamRef) -> Self {
        match value {
            ParamRef::Const(v) => Self::constant(v),
            ParamRef::Expr(expr, indices) => Self {
                expr,
                bindings: indices.into_iter().map(ParamRef::Param).collect(),
            },
            ParamRef::MixedExpr(expr, slots) => Self {
                expr,
                bindings: slots
                    .into_iter()
                    .map(|slot| match slot {
                        VarBinding::Param(i) => ParamRef::Param(i),
                        VarBinding::Obs(i) => ParamRef::Obs(i),
                    })
                    .collect(),
            },
            other => Self {
                expr: Expr::Arg(0),
                bindings: vec![other],
            },
        }
    }
}

impl LoweredExpr {
    pub(super) fn constant(v: f64) -> Self {
        Self {
            expr: Expr::Number(v),
            bindings: Vec::new(),
        }
    }

    pub(super) fn param(index: usize) -> Self {
        ParamRef::Param(index).into()
    }

    fn binary(op: char, left: Self, right: Self) -> Self {
        let outer = Expr::Binary(op, Box::new(Expr::Arg(0)), Box::new(Expr::Arg(1)));
        Self::compose(outer, [left, right])
    }

    pub(super) fn exp(self) -> Self {
        Self::compose(Expr::Call("exp".into(), vec![Expr::Arg(0)]), [self])
    }

    pub(super) fn ln(self) -> Self {
        Self::compose(Expr::Call("log".into(), vec![Expr::Arg(0)]), [self])
    }

    /// The formula, but not less than `limit`.
    pub(super) fn at_least(self, limit: f64) -> Self {
        let args = vec![Expr::Number(limit), Expr::Arg(0)];
        Self::compose(Expr::Call("max".into(), args), [self])
    }

    /// Put the `children` into the arguments of `outer`; what they have in common is bound once.
    pub(super) fn compose(
        outer: Expr,
        children: impl IntoIterator<Item = LoweredExpr>,
    ) -> LoweredExpr {
        let mut children: Vec<LoweredExpr> = children.into_iter().collect();
        let sizes: Vec<usize> = children.iter().map(|child| n_nodes(&child.expr)).collect();
        let mut used = Vec::new();
        collect_args(&outer, &mut used);
        let size = used.iter().filter_map(|k| sizes.get(*k)).sum::<usize>();
        if size > MAX_FORMULA_NODES {
            children = children.into_iter().map(Self::into_argument).collect();
        }

        let mut bindings: Vec<ParamRef> = Vec::new();
        let mut parts = Vec::new();
        for mut child in children {
            let mut slots = Vec::with_capacity(child.bindings.len());
            for binding in child.bindings {
                let known = bindings.iter().position(|b| *b == binding);
                slots.push(known.unwrap_or(bindings.len()));
                if known.is_none() {
                    bindings.push(binding);
                }
            }
            replace_args(&mut child.expr, &|k| Expr::Arg(*slots.get(k).unwrap_or(&k)));
            parts.push(child.expr);
        }
        let mut expr = outer;
        replace_args(&mut expr, &|k| {
            parts.get(k).cloned().unwrap_or(Expr::Arg(k))
        });
        fold(&mut expr);
        LoweredExpr { expr, bindings }
    }

    /// The formula as a single argument.
    fn into_argument(self) -> Self {
        match self.into_param_ref() {
            ParamRef::Const(v) => Self::constant(v),
            value => Self {
                expr: Expr::Arg(0),
                bindings: vec![value],
            },
        }
    }

    /// `items[0] * items[1] * ...`; 1 without items.
    pub(super) fn product(items: Vec<LoweredExpr>) -> Self {
        Self::chain('*', 1.0, items)
    }

    /// `items[0] + items[1] + ...`; 0 without items.
    pub(super) fn sum(items: Vec<LoweredExpr>) -> Self {
        Self::chain('+', 0.0, items)
    }

    fn chain(op: char, empty: f64, mut items: Vec<LoweredExpr>) -> Self {
        if items.len() < 2 {
            return items.pop().unwrap_or(Self::constant(empty));
        }
        let outer = (1..items.len()).fold(Expr::Arg(0), |left, k| {
            Expr::Binary(op, Box::new(left), Box::new(Expr::Arg(k)))
        });
        Self::compose(outer, items)
    }

    /// CMS Combine's exponent of an asymmetric log-normal (`CombineMathFuncs.h::logKappaForX`, as
    /// in [`crate::model::LnNColumn::log_kappa`]), where `log_lo = -ln(kappa_down)` and
    /// `log_hi = ln(kappa_up)`:
    ///
    /// - `theta * log_hi` for `theta >= 0.5`, `theta * log_lo` for `theta <= -0.5`
    /// - in between `theta * (avg + halfdiff * h(2 * theta))`, `h(x) = (3 x^5 - 10 x^3 + 15 x) / 8`
    pub(super) fn asym_log_kappa(theta: Self, log_lo: Self, log_hi: Self) -> Self {
        if let (Expr::Number(lo), Expr::Number(hi)) = (&log_lo.expr, &log_hi.expr) {
            if (lo - hi).abs() <= 1e-14 * lo.abs().max(hi.abs()).max(1.0) {
                return theta * log_hi;
            }
        }
        let number = Self::constant;
        let x = || number(2.0) * theta.clone();
        let x2 = || x() * x();
        let h = number(0.125) * (x() * (x2() * (number(3.0) * x2() - number(10.0)) + number(15.0)));
        let average = number(0.5) * (log_hi.clone() + log_lo.clone());
        let halfdiff = number(0.5) * (log_hi.clone() - log_lo.clone());
        let in_between = theta.clone() * (average + halfdiff * h);

        let theta_is = |op, limit| {
            let limit = Box::new(Expr::Number(limit));
            Box::new(Expr::Compare(op, Box::new(Expr::Arg(0)), limit))
        };
        let below = Expr::Ternary(
            theta_is(CmpOp::Le, -0.5),
            Box::new(Expr::Arg(1)),
            Box::new(Expr::Arg(2)),
        );
        let outer = Expr::Ternary(
            theta_is(CmpOp::Ge, 0.5),
            Box::new(Expr::Arg(3)),
            Box::new(below),
        );
        let (low, high) = (theta.clone() * log_lo, theta.clone() * log_hi);
        Self::compose(outer, [theta, low, in_between, high])
    }

    /// In its simplest form, with only the bindings that the formula still uses.
    pub(super) fn into_param_ref(self) -> ParamRef {
        let Self {
            mut expr,
            mut bindings,
        } = self;
        fold(&mut expr);
        if let Expr::Number(v) = expr {
            return ParamRef::Const(v);
        }
        let mut used = Vec::new();
        collect_args(&expr, &mut used);
        used.sort_unstable();
        used.dedup();
        if used.is_empty() {
            return ParamRef::Const(expr.eval_value(&[]));
        }
        replace_args(&mut expr, &|k| {
            Expr::Arg(used.binary_search(&k).unwrap_or(k))
        });
        let mut slot = 0..;
        bindings.retain(|_| slot.next().is_some_and(|k| used.binary_search(&k).is_ok()));

        if matches!(expr, Expr::Arg(0)) && bindings.len() == 1 {
            return bindings.remove(0);
        }
        let params = bindings.iter().map(|binding| match binding {
            ParamRef::Param(i) => Some(*i),
            _ => None,
        });
        if let Some(indices) = params.collect() {
            return ParamRef::Expr(expr, indices);
        }
        let plain = bindings.iter().map(|binding| match binding {
            ParamRef::Param(i) => Some(VarBinding::Param(*i)),
            ParamRef::Obs(i) => Some(VarBinding::Obs(*i)),
            _ => None,
        });
        match plain.collect() {
            Some(slots) => ParamRef::MixedExpr(expr, slots),
            None => ParamRef::CompositeExpr(expr, bindings),
        }
    }

    /// As a density over the observables that it depends on.
    pub(super) fn into_generic_pdf(self) -> Result<GenericPdf, String> {
        self.expr.check()?;
        let bindings = self.bindings.into_iter().map(|binding| match binding {
            ParamRef::Obs(i) => GenericArg::Obs(i),
            other => GenericArg::Param(other),
        });
        Ok(GenericPdf {
            expr: self.expr,
            bindings: bindings.collect(),
        })
    }
}

impl Add for LoweredExpr {
    type Output = Self;

    fn add(self, other: Self) -> Self {
        Self::binary('+', self, other)
    }
}

impl Sub for LoweredExpr {
    type Output = Self;

    fn sub(self, other: Self) -> Self {
        Self::binary('-', self, other)
    }
}

impl Mul for LoweredExpr {
    type Output = Self;

    fn mul(self, other: Self) -> Self {
        Self::binary('*', self, other)
    }
}

impl Div for LoweredExpr {
    type Output = Self;

    fn div(self, other: Self) -> Self {
        Self::binary('/', self, other)
    }
}

impl Neg for LoweredExpr {
    type Output = Self;

    fn neg(self) -> Self {
        Self::compose(Expr::Neg(Box::new(Expr::Arg(0))), [self])
    }
}

pub(super) fn is_exact_zero(value: &ParamRef) -> bool {
    matches!(value, ParamRef::Const(v) if *v == 0.0)
}

pub(super) fn product_of<const N: usize>(factors: [&ParamRef; N]) -> ParamRef {
    let factors = factors.into_iter().cloned().map(LoweredExpr::from);
    LoweredExpr::product(factors.collect()).into_param_ref()
}

/// `scale * value`.
pub(super) fn scaled(value: ParamRef, scale: f64) -> ParamRef {
    if scale == 1.0 {
        return value;
    }
    if scale == 0.0 {
        return ParamRef::Const(0.0);
    }
    match value {
        ParamRef::Const(v) => ParamRef::Const(v * scale),
        ParamRef::VerticalMorph(mut morph) => {
            morph.scale *= scale;
            ParamRef::VerticalMorph(morph)
        }
        other => (LoweredExpr::constant(scale) * other.into()).into_param_ref(),
    }
}

/// `a * b * scale`, exactly zero when a factor is.
pub(super) fn scaled_product(a: &ParamRef, b: &ParamRef, scale: f64) -> ParamRef {
    if scale == 0.0 || is_exact_zero(a) || is_exact_zero(b) {
        return ParamRef::Const(0.0);
    }
    match (a, b) {
        (ParamRef::Const(v), other) | (other, ParamRef::Const(v)) => {
            scaled(other.clone(), v * scale)
        }
        _ => product_of([a, b, &ParamRef::Const(scale)]),
    }
}

fn for_each_child(e: &mut Expr, visit: &mut dyn FnMut(&mut Expr)) {
    match e {
        Expr::Number(_) | Expr::Arg(_) => {}
        Expr::Neg(a) | Expr::Not(a) => visit(a),
        Expr::Binary(_, a, b) | Expr::Compare(_, a, b) | Expr::Logic(_, a, b) => {
            visit(a);
            visit(b);
        }
        Expr::Ternary(condition, a, b) => {
            visit(condition);
            visit(a);
            visit(b);
        }
        Expr::Call(_, args) => args.iter_mut().for_each(visit),
    }
}

fn collect_args(e: &Expr, out: &mut Vec<usize>) {
    if let Expr::Arg(k) = e {
        out.push(*k);
    }
    e.any_child(&mut |child| {
        collect_args(child, out);
        false
    });
}

fn n_nodes(e: &Expr) -> usize {
    let mut n = 1;
    e.any_child(&mut |child| {
        n += n_nodes(child);
        false
    });
    n
}

/// Put `value(k)` in the place of every argument `@k`.
fn replace_args(e: &mut Expr, value: &dyn Fn(usize) -> Expr) {
    if let Expr::Arg(k) = e {
        *e = value(*k);
    } else {
        for_each_child(e, &mut |child| replace_args(child, value));
    }
}

/// Evaluate constant parts and drop `0 + x`, `x - 0`, `1 * x`, `x / 1` and `x ^ 1`.
fn fold(e: &mut Expr) {
    let mut constant = true;
    for_each_child(e, &mut |child| {
        fold(child);
        constant &= matches!(child, Expr::Number(_));
    });
    let number = |e: &Expr| match e {
        Expr::Number(v) => Some(*v),
        _ => None,
    };
    let take = |e: &mut Expr| Some(std::mem::replace(e, Expr::Number(0.0)));
    let simpler = match e {
        Expr::Number(_) | Expr::Arg(_) => None,
        Expr::Neg(a) => match a.as_mut() {
            Expr::Number(v) => Some(Expr::Number(-*v)),
            Expr::Neg(inner) => take(inner),
            _ => None,
        },
        _ if constant && e.eval_value(&[]).is_finite() => Some(Expr::Number(e.eval_value(&[]))),
        Expr::Ternary(condition, a, b) => match number(condition) {
            Some(0.0) => take(b),
            Some(_) => take(a),
            None => None,
        },
        Expr::Binary(op, a, b) => match (op, number(a), number(b)) {
            ('+', Some(0.0), _) | ('*', Some(1.0), _) => take(b),
            ('+' | '-', _, Some(0.0)) | ('*' | '/' | '^', _, Some(1.0)) => take(a),
            _ => None,
        },
        _ => None,
    };
    if let Some(simpler) = simpler {
        *e = simpler;
    }
}

/// Rewrite a RooFit / `TFormula` expression (`x[0]`, `@0`, names, `TMath::Pi`, `std::exp`, `fabs`)
/// into the `@k` syntax of [`crate::formula`].
///
/// A name that is not in `dependents` is appended to them if it `is_known` in the workspace.
pub(super) fn rewrite_roofit_formula(
    raw: &str,
    dependents: &mut Vec<String>,
    is_known: impl Fn(&str) -> bool,
) -> Result<String, String> {
    let mut out = String::with_capacity(raw.len() + 16);
    let mut rest = raw;
    while let Some(c) = rest.chars().next() {
        if !c.is_ascii_alphabetic() && c != '_' {
            // Skip numeric literals (avoiding `e`/`E` exponents), `@k` placeholders, operators, and whitespace.
            let length = match number_length(rest) {
                0 if c == '@' => 1 + digits(&rest[1..]),
                0 => c.len_utf8(),
                length => length,
            };
            out.push_str(&rest[..length]);
            rest = &rest[length..];
            continue;
        }

        let (name, after) = rest.split_at(name_length(rest));
        rest = after;
        if name == "x" {
            if let Some((index, after)) = bracketed_index(rest) {
                out.push('@');
                out.push_str(index);
                rest = after;
                continue;
            }
        }
        let lowered = name.to_ascii_lowercase();
        if rest.trim_ascii_start().starts_with('(') {
            let function = ["std::", "tmath::"]
                .iter()
                .find_map(|prefix| lowered.strip_prefix(prefix))
                .unwrap_or(&lowered);
            out.push_str(if function == "fabs" { "abs" } else { function });
            continue;
        }
        // The dependents come first, so that a variable can have the name `pi`.
        let known = dependents.iter().position(|d| d == name);
        if known.is_none() && matches!(lowered.as_str(), "tmath::pi" | "m_pi" | "pi") {
            out.push_str("pi()");
            continue;
        }
        if known.is_none() && !is_known(name) {
            return Err(format!(
                "formula '{raw}' references unknown identifier '{name}' (not in dependents {dependents:?})"
            ));
        }
        out.push_str(&format!("@{}", known.unwrap_or(dependents.len())));
        if known.is_none() {
            dependents.push(name.to_string());
        }
    }
    Ok(out)
}

/// How many ASCII digits `text` starts with.
fn digits(text: &str) -> usize {
    text.bytes().take_while(u8::is_ascii_digit).count()
}

/// Length of the number at the start of `text` (`2`, `.5`, `1.5e-3`), 0 if there is none.
fn number_length(text: &str) -> usize {
    let unsigned = text.strip_prefix('.').unwrap_or(text);
    if digits(unsigned) == 0 {
        return 0;
    }
    let is_mantissa = |c: &u8| c.is_ascii_digit() || *c == b'.';
    let mantissa = text.bytes().take_while(is_mantissa).count();
    let Some(exponent) = text[mantissa..].strip_prefix(['e', 'E']) else {
        return mantissa;
    };
    let sign = usize::from(exponent.starts_with(['+', '-']));
    match digits(&exponent[sign..]) {
        0 => mantissa,
        exponent_digits => mantissa + 1 + sign + exponent_digits,
    }
}

/// Length of the name at the start of `text`, with its namespaces (`TMath::Power`).
fn name_length(text: &str) -> usize {
    let bytes = text.as_bytes();
    let belongs = |i: usize| match bytes[i] {
        b':' => bytes.get(i + 1) == Some(&b':') || (i > 0 && bytes[i - 1] == b':'),
        c => c.is_ascii_alphanumeric() || c == b'_',
    };
    (0..bytes.len())
        .find(|&i| !belongs(i))
        .unwrap_or(bytes.len())
}

/// For `text` that starts with `[ 3 ]`: the digits, and what comes after the bracket.
fn bracketed_index(text: &str) -> Option<(&str, &str)> {
    let inside = text.trim_ascii_start().strip_prefix('[')?;
    let (index, after) = inside.split_once(']')?;
    let index = index.trim_ascii();
    (!index.is_empty() && digits(index) == index.len()).then_some((index, after))
}
