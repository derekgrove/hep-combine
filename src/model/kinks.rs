//! Where a model's likelihood is not smooth near a point (`PROP-03`).

use super::{
    gaussian_bb_free_x, scalar::smooth, KinkKind, KinkSite, McStatModel, Model, Template,
    YieldForward,
};
use crate::exotic_pdfs::ExoticConstraint;
use crate::formula::Expr;

/// The kinks found so far, those within `tol` of the point.
struct Kinks {
    tol: f64,
    sites: Vec<KinkSite>,
}

/// What a kink belongs to.
enum Of {
    Param(usize),
    Bin(usize),
    Expression,
}

impl Kinks {
    fn push(&mut self, kind: KinkKind, name: &str, of: Of, distance: f64, detail: String) {
        let (param_index, bin_index) = match of {
            Of::Param(k) => (Some(k), None),
            Of::Bin(j) => (None, Some(j)),
            Of::Expression => (None, None),
        };
        self.sites.push(KinkSite {
            kind,
            name: name.to_string(),
            param_index,
            bin_index,
            distance,
            detail,
        });
    }

    /// The finite ends of a range that `x` is at (or beyond): their names, values and the distance left to them.
    fn ends_at(&self, x: f64, (lo, hi): (f64, f64)) -> Vec<(&'static str, f64, f64)> {
        let mut ends = Vec::new();
        if lo.is_finite() && x <= lo + self.tol {
            ends.push(("lower", lo, (x - lo).max(0.0)));
        }
        if hi.is_finite() && x >= hi - self.tol {
            ends.push(("upper", hi, (hi - x).max(0.0)));
        }
        ends
    }

    /// The nearer one of the ends that `x` is at.
    fn nearer_end_at(&self, x: f64, range: (f64, f64)) -> Option<(&'static str, f64, f64)> {
        let ends = self.ends_at(x, range);
        ends.into_iter()
            .reduce(|lower, upper| if lower.2 <= upper.2 { lower } else { upper })
    }
}

/// See [`Model::kink_report_with_data`], which checks the lengths.
pub(super) fn find(
    model: &Model,
    params: &[f64],
    n_obs: &[f64],
    gobs: &[f64],
    bb_gobs: &[f64],
    tol: f64,
) -> Vec<KinkSite> {
    let st = model.structure();
    let mut kinks = Kinks {
        tol,
        sites: Vec::new(),
    };

    // 1. Bifurcated Gaussian constraints (sigma_up != sigma_down) at |theta - g_obs| <= tol
    for c in &model.constraints {
        if model.is_constraint_ignored(c.index) || !c.is_asymmetric() {
            continue;
        }
        let dist = (params[c.index] - gobs[c.index]).abs();
        if dist <= tol {
            let name = &model.names[c.index];
            let detail = format!(
                "bifurcated Gaussian constraint on '{name}' at |theta - g_obs| = {dist:.3e} (sigma_down={}, sigma_up={})",
                c.sigma_down, c.sigma_up
            );
            kinks.push(
                KinkKind::BifurcatedConstraint,
                name,
                Of::Param(c.index),
                dist,
                detail,
            );
        }
    }

    // Shared primal forward pass for BB-lite, bin-sum clamp, and template checks
    let mut fwd = YieldForward::<f64>::default();
    model.eval_yield_forward_fast_into(params, &mut fwd);

    let mut bin_has_neg_cell = vec![false; st.bins.len()];
    for (i, &b) in st.cell_bin.iter().enumerate() {
        if fwd.nu_c[i] * fwd.shape[i] < 0.0 {
            bin_has_neg_cell[b] = true;
        }
    }

    // 2. Barlow–Beeston-lite clamps & zero-count pin boundaries (GaussianBbLite & GammaBbLite)
    for j in 0..st.bins.len() {
        let (v, t, n) = (fwd.nu_b[j], fwd.t_b[j], n_obs[j]);
        if model.bb[j] && model.bb_frozen[j].is_none() {
            find_in_bb_bin(model, j, (v, t), n, bb_gobs[j], &mut kinks);
        } else if !model.channel_mask[j] && n == 0.0 {
            // Bin-sum zero-floor clamp (e.g. negative rate/frozen-BB sum clamped to mu=0 when n_obs=0)
            let mu = match model.bb_frozen[j] {
                Some(x) if model.bb[j] => v + t * x,
                _ => v,
            };
            if mu < 0.0 || (bin_has_neg_cell[j] && mu <= tol) {
                let bin = &st.bins[j];
                let detail =
                    format!("bin '{bin}' sum mu={mu:.3e} at/below 0.0 clamp floor (n_obs=0)");
                kinks.push(
                    KinkKind::SumClampedFloor,
                    bin,
                    Of::Bin(j),
                    mu.max(0.0),
                    detail,
                );
            }
        }
    }

    // 3. SumClamped / piecewise floor kinks in formula rateParams, YieldExprs, and FormulaConstraints
    let formulas = st.formulas.iter().filter(|f| !f.cells.is_empty());
    let formulas = formulas.map(|f| (&f.name, &f.expr, &f.args));
    let yield_exprs = st.yield_exprs.iter().map(|e| (&e.name, &e.expr, &e.args));
    let constraints = st.formula_constraints.iter();
    let constraints = constraints.map(|c| (&c.name, &c.expr, &c.args));
    for (name, expr, args) in formulas.chain(yield_exprs).chain(constraints) {
        let args: Vec<f64> = args.iter().map(|&k| params[k]).collect();
        ExpressionKinks {
            name,
            args: &args,
            kinks: &mut kinks,
        }
        .visit(expr);
    }

    // 4. ExoticConstraint boundaries (trG, unif, dFD, dFD2, gmM; skip ignored_constraints)
    for constraint in &st.exotic_constraints {
        let k = constraint.param_idx();
        if !model.is_constraint_ignored(k) {
            find_in_exotic_constraint(constraint, params[k], gobs[k], &mut kinks);
        }
    }

    // 5. Template 1e-9 positivity clamp floor (non-log vertical-morphing templates)
    for t in st.templates.iter().filter(|t| !t.log) {
        find_in_template(model, t, params, &mut kinks);
    }

    // 6. Active parameter bounds (|x - lo| <= tol or |hi - x| <= tol for free non-const params)
    for (k, &x) in params.iter().enumerate() {
        if model.constant.contains(&k) {
            continue;
        }
        if let Some((end, bound, dist)) = kinks.nearer_end_at(x, model.bounds[k]) {
            let name = &model.names[k];
            let detail = format!(
                "parameter '{name}' at/near {end} bound {bound} (val={x}, dist={dist:.3e})"
            );
            kinks.push(KinkKind::ActiveBound, name, Of::Param(k), dist, detail);
        }
    }

    kinks.sites
}

/// The kinks of an unfrozen Barlow-Beeston-lite bin of yield `v`, MC error `t`, observation `n` and global observable `g`.
fn find_in_bb_bin(model: &Model, j: usize, (v, t): (f64, f64), n: f64, g: f64, kinks: &mut Kinks) {
    let tol = kinks.tol;
    let bin = &model.bins[j];
    let name = model.bb_names.get(j).unwrap_or(bin);
    let (lo, hi) = model.bb_effective_bounds(j);
    let is_gamma = model.mc_stat_model == McStatModel::GammaBbLite;
    let x_free = if model.channel_mask[j] {
        g
    } else if !(t > 0.0 && t.is_finite() && v.is_finite()) || (is_gamma && v <= 0.0) {
        if is_gamma && t > 0.0 && v <= 0.0 && n == 0.0 {
            let detail = format!(
                "Gamma BB-lite bin '{bin}' ('{name}') has non-positive raw yield V={v:.3e} with n_obs=0"
            );
            kinks.push(KinkKind::BbZeroPin, name, Of::Bin(j), 0.0, detail);
        }
        return;
    } else if is_gamma {
        let s = v / t;
        let m = s * s;
        let beta_g = 1.0 + g / s;
        if beta_g > 0.0 {
            s * ((n - v * beta_g) / (v + m)) + g
        } else {
            s * (n / (v + m) - 1.0)
        }
    } else {
        gaussian_bb_free_x(v, t, n, g)
    };
    if let Some((end, limit, dist)) = kinks.nearer_end_at(x_free, (lo, hi)) {
        let detail = format!(
            "BB-lite bin '{bin}' ('{name}') x_free={x_free:.6} at/near {end} clamp {limit}"
        );
        kinks.push(KinkKind::BbClamp, name, Of::Bin(j), dist, detail);
    }
    if model.channel_mask[j] {
        return;
    }
    if is_gamma {
        let beta_g = 1.0 + g / (v / t);
        if beta_g <= tol {
            let detail = format!(
                "Gamma BB-lite bin '{bin}' ('{name}') at/near beta_g=0 zero-pin boundary (beta_g={beta_g:.6}, n_obs={n})"
            );
            kinks.push(
                KinkKind::BbZeroPin,
                name,
                Of::Bin(j),
                beta_g.max(0.0),
                detail,
            );
        }
    } else if n == 0.0 {
        let x_pin = -v / t;
        let x_int = g - t;
        let within_bounds =
            (!lo.is_finite() || x_pin >= lo - tol) && (!hi.is_finite() || x_pin <= hi + tol);
        if x_pin >= x_int - tol && within_bounds {
            let status = if x_pin > x_int {
                "pinned at mu=0"
            } else {
                "near zero-pin transition"
            };
            let detail = format!(
                "Gaussian BB-lite bin '{bin}' ('{name}') with n_obs=0 is {status} (x_pin={x_pin:.6}, x_int={x_int:.6})"
            );
            let dist = (x_int - x_pin).max(0.0);
            kinks.push(KinkKind::BbZeroPin, name, Of::Bin(j), dist, detail);
        }
    }
}

/// The ends of the support, and the edges of the Fermi-Dirac windows.
fn find_in_exotic_constraint(constraint: &ExoticConstraint, x: f64, g: f64, kinks: &mut Kinks) {
    let tol = kinks.tol;
    let push = |kinks: &mut Kinks, distance: f64, place: String| {
        let name = constraint.name();
        let detail = format!("{} constraint '{name}' {place}", constraint.kind_str());
        let of = Of::Param(constraint.param_idx());
        kinks.push(
            KinkKind::ExoticConstraintBoundary,
            name,
            of,
            distance,
            detail,
        );
    };
    let edges = match *constraint {
        ExoticConstraint::TruncatedGauss { lo, hi, .. }
        | ExoticConstraint::Uniform { lo, hi, .. } => {
            for (end, limit, dist) in kinks.ends_at(x, (lo, hi)) {
                let place = format!("at/near {end} support boundary {limit} (val={x})");
                push(kinks, dist, place);
            }
            return;
        }
        ExoticConstraint::GammaMult { .. } => {
            if x <= tol {
                let place = format!("at/near lower support boundary 0.0 (val={x})");
                push(kinks, x.max(0.0), place);
            }
            return;
        }
        ExoticConstraint::FermiDirac { .. } => [("lower", g - 1.0), ("upper", g + 1.0)],
        ExoticConstraint::DoubleFermiDirac { lo, hi, .. } => [
            ("lower", lo),
            ("upper", if hi > lo { hi } else { f64::NAN }),
        ],
    };
    for (end, edge) in edges {
        let dist = (x - edge).abs();
        if dist <= tol {
            let place = format!("near {end} window edge {edge} (val={x}, dist={dist:.3e})");
            push(kinks, dist, place);
        }
    }
}

/// The bins of a template that morphing has brought to Combine's floor.
fn find_in_template(model: &Model, t: &Template, params: &[f64], kinks: &mut Kinks) {
    let morph_xs: Vec<(f64, f64)> = t
        .morphs
        .iter()
        .map(|m| {
            let x = m.scale * params[m.param];
            (x, smooth(x, m.region).0)
        })
        .collect();
    for (b, &cell) in t.cells.iter().enumerate() {
        let mut morphs = t.morphs.iter();
        if !morphs.any(|m| m.scale != 0.0 && (m.diff[b] != 0.0 || m.sum[b] != 0.0)) {
            continue;
        }
        let mut h_raw = t.h0[b];
        for (m, &(x, s)) in t.morphs.iter().zip(&morph_xs) {
            h_raw += 0.5 * x * (m.diff[b] + s * m.sum[b]);
        }
        if h_raw <= 1e-9 + kinks.tol {
            let (bin, process) = &model.cells[cell];
            let detail = format!(
                "template ({bin}, {process}) raw bin value {h_raw:.3e} at/near 1e-9 clamp floor"
            );
            kinks.push(
                KinkKind::TemplateClampFloor,
                &format!("{bin}/{process}"),
                Of::Bin(model.cell_bin[cell]),
                (h_raw - 1e-9).max(0.0),
                detail,
            );
        }
    }
}

/// Finds clamped floors and switching boundaries (`max`/`min`/`abs`/ternary comparisons) of a formula, all of them
/// [`KinkKind::SumClampedFloor`].
struct ExpressionKinks<'a> {
    name: &'a str,
    args: &'a [f64],
    kinks: &'a mut Kinks,
}

impl ExpressionKinks<'_> {
    fn push(&mut self, distance: f64, what: String) {
        let detail = format!("expression '{}' {what}", self.name);
        let kind = KinkKind::SumClampedFloor;
        self.kinks
            .push(kind, self.name, Of::Expression, distance, detail);
    }

    fn visit(&mut self, expr: &Expr) {
        match expr {
            Expr::Number(_) | Expr::Arg(_) => {}
            Expr::Neg(e) | Expr::Not(e) => self.visit(e),
            Expr::Binary(_, a, b) | Expr::Compare(_, a, b) | Expr::Logic(_, a, b) => {
                self.visit(a);
                self.visit(b);
            }
            Expr::Ternary(cond, then_e, else_e) => {
                self.visit_condition(cond);
                let is_true = cond.eval_value(self.args) != 0.0;
                self.visit(if is_true { then_e } else { else_e });
            }
            Expr::Call(name, list) => {
                for arg in list {
                    self.visit(arg);
                }
                match (name.as_str(), list.as_slice()) {
                    ("max" | "min", [a, b]) => self.visit_choice(name == "max", a, b),
                    ("abs", [arg]) if constant_value(arg).is_none() => {
                        let value = arg.eval_value(self.args);
                        if value.abs() <= self.kinks.tol {
                            self.push(value.abs(), format!("abs({value:.3e}) at 0.0 kink"));
                        }
                    }
                    _ => {}
                }
            }
        }
    }

    /// `max(a, b)` or `min(a, b)`: a clamp if one of them is a constant.
    fn visit_choice(&mut self, is_max: bool, a: &Expr, b: &Expr) {
        let tol = self.kinks.tol;
        let (value_a, value_b) = (a.eval_value(self.args), b.eval_value(self.args));
        let (name, clamp) = if is_max {
            ("max", "at/below clamp floor")
        } else {
            ("min", "at/above clamp ceiling")
        };
        let (value, limit, arguments) = match (constant_value(a), constant_value(b)) {
            (Some(_), Some(_)) => return,
            (Some(limit), None) => (value_b, limit, format!("{limit}, expr={value_b:.3e}")),
            (None, Some(limit)) => (value_a, limit, format!("expr={value_a:.3e}, {limit}")),
            (None, None) => {
                let dist = (value_a - value_b).abs();
                if dist <= tol {
                    let what =
                        format!("{name}(a={value_a:.3e}, b={value_b:.3e}) at switching boundary");
                    self.push(dist, what);
                }
                return;
            }
        };
        let (is_clamped, distance) = if is_max {
            (value <= limit + tol, value - limit)
        } else {
            (value >= limit - tol, limit - value)
        };
        if is_clamped {
            self.push(distance.max(0.0), format!("{name}({arguments}) {clamp}"));
        }
    }

    /// Detect comparison switching boundaries inside a ternary condition.
    fn visit_condition(&mut self, cond: &Expr) {
        match cond {
            Expr::Compare(_, a, b) => {
                if matches!((a.as_ref(), b.as_ref()), (Expr::Number(_), Expr::Number(_))) {
                    return;
                }
                let (a, b) = (a.eval_value(self.args), b.eval_value(self.args));
                let dist = (a - b).abs();
                if dist <= self.kinks.tol {
                    let what =
                        format!("ternary branch comparison near equality ({a:.3e} vs {b:.3e})");
                    self.push(dist, what);
                }
            }
            Expr::Not(e) => self.visit_condition(e),
            Expr::Logic(_, a, b) => {
                self.visit_condition(a);
                self.visit_condition(b);
            }
            _ => {}
        }
    }
}

/// The value of a literal constant (including negated literals).
fn constant_value(expr: &Expr) -> Option<f64> {
    match expr {
        Expr::Number(v) => Some(*v),
        Expr::Neg(inner) => constant_value(inner).map(|v| -v),
        _ => None,
    }
}
