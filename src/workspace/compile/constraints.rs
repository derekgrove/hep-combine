//! Telling constraint terms from densities of the data, and adding them to the model.

use super::context::{check_acyclic, LowerCtx, MAX_NESTED_SHAPES};
use super::expr::LoweredExpr;
use super::references::ObservableSearch;
use crate::formula::Expr;
use crate::parametric::{CountConstraint, MultiVarGaussianConstraint};
use crate::pdfs::ParamRef;
use crate::workspace::graph::{RooFuncDef, RooPdfDef};

impl LowerCtx<'_> {
    /// Return the non-constraint physics factors of PDF `name`, extracting constraint terms into
    /// the model.
    pub(super) fn strip_top_constraints(
        &mut self,
        name: &str,
        observables: &[String],
    ) -> Result<Vec<String>, String> {
        let mut factors = Vec::new();
        self.collect_factors(name, observables, &mut factors, &mut Vec::new())?;
        Ok(factors)
    }

    fn collect_factors(
        &mut self,
        name: &str,
        observables: &[String],
        factors: &mut Vec<String>,
        open: &mut Vec<String>,
    ) -> Result<(), String> {
        check_acyclic(open, name, "PDF reference", MAX_NESTED_SHAPES)?;
        match self.find_pdf(name)? {
            // Combine's empty `pdfbins_bin<ch>` is an identity factor.
            RooPdfDef::ProdPdf { pdfs, .. } if pdfs.is_empty() => {}
            // the constraints of a conditional product go when it is lowered
            RooPdfDef::ProdPdf {
                conditional_obs, ..
            } if !conditional_obs.is_empty() => factors.push(name.to_string()),
            RooPdfDef::ProdPdf { pdfs, .. } => {
                open.push(name.to_string());
                for child in pdfs {
                    self.collect_factors(child, observables, factors, open)?;
                }
                open.pop();
            }
            _ if self.is_constraint_pdf(name, observables) => self.extract_constraint_pdf(name)?,
            _ => factors.push(name.to_string()),
        }
        Ok(())
    }

    /// Whether the PDF `name` is a term about parameters, not about any of `observables`.
    pub(super) fn is_constraint_pdf(&self, name: &str, observables: &[String]) -> bool {
        let is_observable = |name: &str| observables.iter().any(|o| o == name);
        let mut search = ObservableSearch::new(self.graph, is_observable);
        search.visit_pdf(name);
        search.found.is_empty() && self.is_auxiliary_term(name, &mut Vec::new())
    }

    /// Whether the PDF `name`, which depends on no observable, can be a constraint.
    fn is_auxiliary_term<'n>(&'n self, name: &'n str, open: &mut Vec<&'n str>) -> bool {
        let is_declared =
            |name: &String| self.is_fixed(name) || self.declared.nuisances.contains(name.as_str());
        match self.graph.pdf(name) {
            Some(RooPdfDef::ProdPdf { pdfs, .. }) => {
                if open.contains(&name) || open.len() >= MAX_NESTED_SHAPES {
                    return false;
                }
                open.push(name);
                let all_are = pdfs.iter().all(|child| self.is_auxiliary_term(child, open));
                open.pop();
                all_are
            }
            Some(
                RooPdfDef::Gaussian { x, mean, .. }
                | RooPdfDef::BifurGauss { x, mean, .. }
                | RooPdfDef::Poisson { x, mean, .. },
            ) => is_declared(x) || is_declared(mean),
            Some(RooPdfDef::Gamma { x, gamma, beta, mu }) => {
                [x, gamma, beta, mu].into_iter().any(is_declared)
            }
            Some(RooPdfDef::Uniform { observables }) => {
                !observables.is_empty() && observables.iter().all(|o| self.vars.contains_key(o))
            }
            Some(RooPdfDef::MultiVarGaussian { x, mu, .. }) => {
                let is_known = |name| is_declared(name) || self.vars.contains_key(name);
                !x.is_empty() && x.len() == mu.len() && x.iter().chain(mu).any(is_known)
            }
            Some(def) => undecoded_poisson(def).is_some_and(|servers| {
                let global = &self.declared.global_observables;
                servers.iter().any(|name| global.contains(name))
            }),
            None => false,
        }
    }

    /// Whether `name` is a global observable or a constant.
    fn is_fixed(&self, name: &str) -> bool {
        self.declared.global_observables.contains(name) || self.is_constant_symbol(name)
    }

    fn is_constant_symbol(&self, name: &str) -> bool {
        match self.vars.get(name) {
            Some(var) => var.constant,
            None => matches!(self.graph.func(name), Some(RooFuncDef::Const(_))),
        }
    }

    /// Add the constraint `name` to the model, once.
    pub(super) fn extract_constraint_pdf(&mut self, name: &str) -> Result<(), String> {
        if !self.extracted_constraints.insert(name.to_string()) {
            return Ok(());
        }
        let graph = self.graph;
        let Some(def) = graph.pdf(name) else {
            return Ok(());
        };
        // Constraints are channel-independent; temporarily clear channel observables while lowering.
        let channel = std::mem::take(&mut self.obs);
        self.add_constraint(name, def)?;
        self.obs = channel;
        Ok(())
    }

    fn add_constraint(&mut self, name: &str, def: &RooPdfDef) -> Result<(), String> {
        match def {
            RooPdfDef::ProdPdf { pdfs, .. } => pdfs
                .iter()
                .try_for_each(|child| self.extract_constraint_pdf(child)),
            RooPdfDef::Gaussian { x, mean, sigma } => {
                let width = self.const_value(sigma)?;
                if !width.is_finite() || width <= 0.0 {
                    return Err(format!(
                        "Gaussian constraint '{name}' has invalid sigma {width}"
                    ));
                }
                let (parameter, center) = if self.is_center(x, mean) {
                    (mean, x)
                } else {
                    (x, mean)
                };
                let center = self.const_value(center)?;
                if self.vars.contains_key(parameter) {
                    return match self.floating_param(parameter)? {
                        Some(index) => self
                            .build
                            .model
                            .add_gaussian_constraint(index, center, width),
                        None => Ok(()),
                    };
                }
                // A function of parameters (Combine's `constr`): 0.5 * ((f - center) / sigma)^2.
                let difference = self.expr(parameter)? - LoweredExpr::constant(center);
                match difference.into_param_ref() {
                    ParamRef::Const(_) => Ok(()),
                    ParamRef::Param(index) => {
                        self.build.model.add_gaussian_constraint(index, 0.0, width)
                    }
                    ParamRef::Expr(expr, args) => self
                        .build
                        .model
                        .add_formula_constraint(name, expr, args, width)
                        .map(drop),
                    _ => Err(format!(
                        "Gaussian constraint '{name}' with composite non-formula expression is not supported"
                    )),
                }
            }
            RooPdfDef::BifurGauss {
                x,
                mean,
                sigma_l,
                sigma_r,
            } => {
                let (left, right) = (self.const_value(sigma_l)?, self.const_value(sigma_r)?);
                if !left.is_finite() || left <= 0.0 || !right.is_finite() || right <= 0.0 {
                    return Err(format!(
                        "BifurGauss constraint '{name}' has invalid widths ({left}, {right})"
                    ));
                }
                // The left width is for x < mean: the parameter being low if it is `x`, being
                // high if it is `mean`.
                let (parameter, center, sigma_down, sigma_up) = if self.is_center(x, mean) {
                    (mean, x, right, left)
                } else {
                    (x, mean, left, right)
                };
                let center = self.const_value(center)?;
                if !self.vars.contains_key(parameter) {
                    return Err(format!(
                        "BifurGauss constraint '{name}' expects parameter variable '{parameter}'"
                    ));
                }
                match self.floating_param(parameter)? {
                    Some(index) => self
                        .build
                        .model
                        .add_asym_gaussian_constraint(index, center, sigma_down, sigma_up),
                    None => Ok(()),
                }
            }
            RooPdfDef::Uniform { observables } => {
                // a flat prior only makes the parameters known
                for parameter in observables {
                    if self.vars.contains_key(parameter) {
                        self.floating_param(parameter)?;
                    }
                }
                Ok(())
            }
            RooPdfDef::Poisson { x, mean, .. } => {
                let (count, mean) = if !self.is_fixed(x) && self.is_fixed(mean) {
                    (mean, x)
                } else {
                    (x, mean)
                };
                let count = self.const_value(count)?;
                if !count.is_finite() || count < 0.0 {
                    return Err(format!(
                        "Poisson constraint '{name}' has invalid observed count {count}"
                    ));
                }
                match self.real(mean)? {
                    ParamRef::Const(_) => Ok(()),
                    mean => self.add_poisson(name, mean, count),
                }
            }
            RooPdfDef::Gamma { x, gamma, beta, mu } => {
                let x = self.expr(x)?;
                let (gamma, beta, mu) = (self.expr(gamma)?, self.expr(beta)?, self.expr(mu)?);
                self.add_gamma_constraint(name, x, gamma, beta, mu)
            }
            RooPdfDef::MultiVarGaussian {
                x,
                mu,
                cov,
                precision,
            } => self.add_multivar_constraint(name, x, mu, cov, precision),
            def => {
                let Some([first, second]) = undecoded_poisson(def) else {
                    return Err(format!(
                        "cannot extract auxiliary constraint from PDF '{name}'"
                    ));
                };
                let is_first = self.declared.global_observables.contains(first);
                let (count, mean) = if is_first {
                    (first, second)
                } else {
                    (second, first)
                };
                let count = self.const_value(count)?;
                let mean = self.real(mean)?;
                self.add_poisson(name, mean, count)
            }
        }
    }

    /// Whether `x`, not `mean`, is the measured value of a constraint.
    fn is_center(&self, x: &str, mean: &str) -> bool {
        self.declared.global_observables.contains(x)
            || (self.is_constant_symbol(x) && !self.is_constant_symbol(mean))
    }

    /// The parameter `name`, or nothing if it is constant: then its constraint is a constant too.
    fn floating_param(&mut self, name: &str) -> Result<Option<usize>, String> {
        if self.vars.get(name).is_some_and(|var| var.constant) && !self.is_poi_name(name) {
            return Ok(None);
        }
        self.ensure_param(name).map(Some)
    }

    fn add_poisson(&mut self, name: &str, mean: ParamRef, count: f64) -> Result<(), String> {
        let constraint = CountConstraint::poisson(name, mean, count);
        self.add_count_constraint(constraint)
    }

    fn add_count_constraint(&mut self, constraint: CountConstraint) -> Result<(), String> {
        self.build.model.add_count_constraint(constraint).map(drop)
    }

    fn add_gamma_constraint(
        &mut self,
        name: &str,
        x: LoweredExpr,
        gamma: LoweredExpr,
        beta: LoweredExpr,
        mu: LoweredExpr,
    ) -> Result<(), String> {
        let number = |e: &LoweredExpr| match e.expr {
            Expr::Number(v) => Some(v),
            _ => None,
        };
        match (number(&x), number(&gamma), number(&beta), number(&mu)) {
            (Some(_), Some(_), Some(_), Some(_)) => Ok(()),
            // Combine's `gmN`, in x: a Poisson term of (x - mu) / beta with gamma - 1 events
            (None, Some(g), Some(b), Some(_)) if g >= 1.0 && b > 0.0 => {
                self.add_poisson(name, ((x - mu) / beta).into_param_ref(), g - 1.0)
            }
            // in beta: a Poisson term of (x - mu) / beta with gamma events
            (Some(at), Some(g), None, Some(m)) if at > m && g > 0.0 => {
                self.add_poisson(name, ((x - mu) / beta).into_param_ref(), g)
            }
            (Some(at), ..) => {
                let constraint = CountConstraint::gamma(
                    name,
                    at,
                    gamma.into_param_ref(),
                    beta.into_param_ref(),
                    mu.into_param_ref(),
                );
                self.add_count_constraint(constraint)
            }
            _ => Err(format!(
                "Gamma constraint '{name}' with variable x and gamma < 1 or non-constant shape is unsupported"
            )),
        }
    }

    fn add_multivar_constraint(
        &mut self,
        name: &str,
        x: &[String],
        mu: &[String],
        cov: &[f64],
        precision: &[f64],
    ) -> Result<(), String> {
        if x.is_empty() || mu.len() != x.len() {
            return Err(format!(
                "MultiVarGaussian constraint '{name}' has invalid dimensions ({} vs {})",
                x.len(),
                mu.len()
            ));
        }
        let x_is_fixed = x.iter().all(|name| self.is_fixed(name));
        let mu_is_fixed = mu.iter().all(|name| self.is_fixed(name));
        if x_is_fixed && mu_is_fixed {
            return Ok(());
        }
        let mut values = Vec::with_capacity(x.len());
        let mut centers = Vec::with_capacity(x.len());
        for (x, mu) in x.iter().zip(mu) {
            if x_is_fixed {
                centers.push(self.const_value(x)?);
                values.push(self.real(mu)?);
            } else if mu_is_fixed {
                values.push(self.real(x)?);
                centers.push(self.const_value(mu)?);
            } else {
                let difference = self.expr(x)? - self.expr(mu)?;
                values.push(difference.into_param_ref());
                centers.push(0.0);
            }
        }
        let constraint = if precision.is_empty() {
            MultiVarGaussianConstraint::from_covariance(name, values, centers, cov)?
        } else {
            MultiVarGaussianConstraint::from_precision(name, values, centers, precision)?
        };
        self.build
            .model
            .add_multivar_gaussian_constraint(constraint)
            .map(drop)
    }
}

/// The two arguments of a `RooPoisson` that was read without its details.
fn undecoded_poisson(def: &RooPdfDef) -> Option<&[String; 2]> {
    match def {
        RooPdfDef::Unsupported {
            class_name,
            servers,
        } if class_name == "RooPoisson" => servers.as_slice().try_into().ok(),
        _ => None,
    }
}
