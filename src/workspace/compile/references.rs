//! What the PDFs and functions of a workspace refer to.

use std::collections::HashSet;

use crate::workspace::graph::{RooFuncDef, RooPdfDef, RooWorkspaceGraph};

/// How a PDF uses a name that it refers to.
#[derive(Clone, Copy, PartialEq)]
enum Role {
    /// The PDF is a density in this variable.
    Observable,
    /// The same for a PDF with bins: the variable itself, never a function of one.
    BinnedObservable,
    /// Variable or function that gives the value of a parameter.
    Parameter,
    /// A PDF that is a part of this one.
    Part,
    /// A histogram to interpolate between, on the observables of the PDF itself.
    Template,
    /// A summand of `RooRealSumPdf`: a PDF or a function.
    Summand,
    /// Counts only if the name is one of an observable.
    Label,
}

type Reference<'a> = (Role, &'a str);

/// A density in `x` with the parameters `parameters`.
fn density<'a>(x: &'a str, parameters: impl IntoIterator<Item = &'a String>) -> Vec<Reference<'a>> {
    let mut references = vec![(Role::Observable, x)];
    references.extend(all(Role::Parameter, parameters));
    references
}

fn all<'a>(
    role: Role,
    names: impl IntoIterator<Item = &'a String>,
) -> impl Iterator<Item = Reference<'a>> {
    names.into_iter().map(move |name| (role, name.as_str()))
}

fn pdf_references(def: &RooPdfDef) -> Vec<Reference<'_>> {
    use RooPdfDef as P;
    match def {
        P::Gaussian { x, mean, sigma } | P::Landau { x, mean, sigma } => density(x, [mean, sigma]),
        P::CrystalBall {
            x,
            mean,
            sigma,
            alpha,
            n,
        } => density(x, [mean, sigma, alpha, n]),
        P::DoubleCrystalBall {
            x,
            mean,
            sigma,
            sigma_r,
            alpha_l,
            n_l,
            alpha_r,
            n_r,
        } => {
            let shape = [mean, sigma, alpha_l, n_l, alpha_r, n_r];
            density(x, shape.into_iter().chain(sigma_r))
        }
        P::Voigtian {
            x,
            mean,
            width,
            sigma,
        } => density(x, [mean, width, sigma]),
        P::BreitWigner { x, mean, width } => density(x, [mean, width]),
        P::Argus { x, m0, c, p } => density(x, [m0, c, p]),
        P::Exponential { x, lambda, .. } => density(x, [lambda]),
        P::SumExp { x, terms } => density(x, terms.iter().flat_map(|(c, l)| [c, l])),
        P::PowerLaw { x, exponent } => density(x, [exponent]),
        P::Laurent { x, terms } => density(x, terms.iter().map(|(c, _)| c)),
        P::Dijet { x, params, .. } => density(x, params),
        P::Bernstein { x, coeffs, .. }
        | P::Chebychev { x, coeffs }
        | P::Polynomial { x, coeffs, .. } => density(x, coeffs),
        P::BifurGauss {
            x,
            mean,
            sigma_l,
            sigma_r,
        } => density(x, [mean, sigma_l, sigma_r]),
        P::Gamma { x, gamma, beta, mu } => density(x, [gamma, beta, mu]),
        P::Poisson { x, mean, .. } => density(x, [mean]),
        P::ParametricHist {
            x,
            pars,
            morph_coeffs,
            ..
        } => density(x, pars.iter().chain(morph_coeffs)),
        P::ModZ {
            x,
            a,
            b,
            c,
            m,
            w,
            bern_coeffs,
            ..
        } => {
            let optional = [b, c, m, w].into_iter().flatten();
            density(x, [a].into_iter().chain(optional).chain(bern_coeffs))
        }
        P::SumTwoExp {
            x, a1, a2, f, m, ..
        } => density(x, [a1, a2, f].into_iter().chain(m)),
        P::Lognormal { x, m0, k, .. } => density(x, [m0, k]),
        P::Novosibirsk {
            x,
            peak,
            width,
            tail,
        } => density(x, [peak, width, tail]),
        P::Johnson {
            x,
            mu,
            lambda,
            gamma,
            delta,
            ..
        } => density(x, [mu, lambda, gamma, delta]),
        P::ExpPdf { x, a1, m, .. } => density(x, [a1].into_iter().chain(m)),
        P::PowerLawPdf { x, exponent, m, .. } => density(x, [exponent].into_iter().chain(m)),
        P::GenericPdf { dependents, .. } => all(Role::Parameter, dependents).collect(),
        P::HistPdf { observables, .. } => all(Role::BinnedObservable, observables).collect(),
        P::Uniform { observables } => all(Role::Observable, observables).collect(),
        P::MultiVarGaussian { x, mu, .. } => all(Role::Observable, x)
            .chain(all(Role::Parameter, mu))
            .collect(),
        P::ParametricShapeBinPdf {
            pdf, observable, ..
        } => vec![
            (Role::BinnedObservable, observable.as_str()),
            (Role::Part, pdf.as_str()),
        ],
        P::ExtendPdf { pdf, norm, .. } => {
            vec![(Role::Parameter, norm.as_str()), (Role::Part, pdf.as_str())]
        }
        P::AddPdf { pdfs, coeffs, .. } => all(Role::Parameter, coeffs)
            .chain(all(Role::Part, pdfs))
            .collect(),
        P::ProdPdf {
            pdfs,
            conditional_obs,
        } => all(Role::Label, conditional_obs.iter().flat_map(|(_, obs)| obs))
            .chain(all(Role::Part, pdfs))
            .collect(),
        P::MultiPdf { pdfs, .. } => all(Role::Part, pdfs).collect(),
        P::Simultaneous { channel_pdfs, .. } => {
            all(Role::Part, channel_pdfs.iter().map(|(_, pdf)| pdf)).collect()
        }
        P::RealSumPdf { funcs, coeffs, .. } => all(Role::Parameter, coeffs)
            .chain(all(Role::Summand, funcs))
            .collect(),
        P::FftConv {
            x,
            pdf1,
            pdf2,
            cache_obs,
            ..
        } => all(Role::Observable, [x].into_iter().chain(cache_obs))
            .chain(all(Role::Part, [pdf1, pdf2]))
            .collect(),
        P::VerticalInterpPdf { funcs, coefs, .. } => all(Role::Parameter, coefs)
            .chain(all(Role::Part, funcs))
            .collect(),
        P::FastVerticalInterpHistPdf {
            x, coefs, funcs, ..
        } => all(Role::Observable, [x])
            .chain(all(Role::Parameter, coefs))
            .chain(all(Role::Template, funcs))
            .collect(),
        P::FastVerticalInterpHistPdf2D {
            x, y, coefs, funcs, ..
        } => all(Role::Observable, [x, y])
            .chain(all(Role::Parameter, coefs))
            .chain(all(Role::Template, funcs))
            .collect(),
        P::Unsupported { servers, .. } => all(Role::Label, servers).collect(),
    }
}

/// The variables and functions that `def` is a function of.
fn function_references(def: &RooFuncDef) -> Vec<&String> {
    use RooFuncDef as F;
    match def {
        F::Const(_) | F::Unsupported { .. } => Vec::new(),
        F::Formula { dependents, .. } => dependents.iter().collect(),
        F::Product(items) | F::Addition(items) | F::RecursiveFraction(items) => {
            items.iter().collect()
        }
        F::LinearVar { var, slope, offset } => vec![var, slope, offset],
        F::ProcessNormalization {
            sym_log_kappas,
            asym_log_kappas,
            other_factors,
            ..
        } => {
            let symmetric = sym_log_kappas.iter().map(|(theta, _)| theta);
            let asymmetric = asym_log_kappas.iter().map(|(theta, _, _)| theta);
            symmetric.chain(asymmetric).chain(other_factors).collect()
        }
        F::AsymPow {
            kappa_low,
            kappa_high,
            theta,
        } => vec![kappa_low, kappa_high, theta],
        F::Spline1D { x, .. } => vec![x],
        F::HistFunc { observables, .. } => observables.iter().collect(),
        F::CmsHistFunc { x, vmorphs, .. } => [x].into_iter().chain(vmorphs).collect(),
        F::CmsHistFuncWrapper { x, func, err, .. } => vec![x, func, err],
        F::CmsHistErrorPropagator {
            x,
            funcs,
            coeffs,
            binpars,
            ..
        } => {
            let parameters = coeffs.iter().chain(binpars);
            [x].into_iter().chain(funcs).chain(parameters).collect()
        }
        F::CmsHistSum {
            x,
            morphpars,
            coeffpars,
            binpars,
            ..
        } => {
            let parameters = morphpars.iter().chain(coeffpars).chain(binpars);
            [x].into_iter().chain(parameters).collect()
        }
        F::CmsHistHorizontalMorph {
            x, hmorph, vmorphs, ..
        } => [x, hmorph].into_iter().chain(vmorphs).collect(),
    }
}

/// Names of the child PDFs and summands contained in `def`.
pub(super) fn child_pdf_names(def: &RooPdfDef) -> impl Iterator<Item = &str> {
    let is_child = |role| matches!(role, Role::Part | Role::Template | Role::Summand);
    pdf_references(def)
        .into_iter()
        .filter_map(move |(role, name)| is_child(role).then_some(name))
}

/// Search for observables below the PDFs and functions of a workspace; every node is visited once.
pub(super) struct ObservableSearch<'a, F> {
    graph: &'a RooWorkspaceGraph,
    is_observable: F,
    visited_pdfs: HashSet<&'a str>,
    visited_functions: HashSet<&'a str>,
    /// What was found so far.
    pub(super) found: HashSet<&'a str>,
}

impl<'a, F: Fn(&str) -> bool> ObservableSearch<'a, F> {
    pub(super) fn new(graph: &'a RooWorkspaceGraph, is_observable: F) -> Self {
        Self {
            graph,
            is_observable,
            visited_pdfs: HashSet::new(),
            visited_functions: HashSet::new(),
            found: HashSet::new(),
        }
    }

    /// Everything that the PDF `name` depends on, through its parameters and parts.
    pub(super) fn visit_pdf(&mut self, name: &'a str) {
        let mut open = vec![name];
        while let Some(name) = open.pop() {
            let Some(def) = self.graph.pdf(name) else {
                continue;
            };
            if !self.visited_pdfs.insert(name) {
                continue;
            }
            for (role, name) in pdf_references(def) {
                match role {
                    Role::Observable | Role::Parameter => self.visit_real(name),
                    Role::Part | Role::Template => open.push(name),
                    Role::Summand if self.graph.pdfs.contains_key(name) => open.push(name),
                    Role::Summand => self.visit_real(name),
                    Role::BinnedObservable | Role::Label => self.visit_name(name),
                }
            }
        }
    }

    /// Everything that the variable or function `name` depends on.
    pub(super) fn visit_real(&mut self, name: &'a str) {
        let mut open = vec![name];
        while let Some(name) = open.pop() {
            if (self.is_observable)(name) {
                self.found.insert(name);
                continue;
            }
            if !self.visited_functions.insert(name) {
                continue;
            }
            if let Some(def) = self.graph.func(name) {
                open.extend(function_references(def).into_iter().map(String::as_str));
                if let RooFuncDef::Unsupported { servers, .. } = def {
                    for name in servers {
                        self.visit_name(name);
                    }
                }
            } else if let Some(formula) = self.graph.formula(name) {
                open.extend(formula.dependents.iter().map(String::as_str));
            }
        }
    }

    fn visit_name(&mut self, name: &'a str) {
        if (self.is_observable)(name) {
            self.found.insert(name);
        }
    }
}

/// The variables that the PDF `top` is a density in and the category of its first
/// `RooSimultaneous`, to find the data that belong to it.
pub(super) fn density_observables<'a>(
    graph: &'a RooWorkspaceGraph,
    top: &'a str,
) -> (HashSet<&'a str>, Option<&'a str>) {
    let is_variable = |name: &str| graph.variables.contains_key(name);
    let mut observables = HashSet::new();
    let mut category = None;
    let mut visited = HashSet::new();
    let mut open = vec![top];
    while let Some(name) = open.pop() {
        let Some(def) = graph.pdf(name) else {
            continue;
        };
        if !visited.insert(name) {
            continue;
        }
        let first_child = open.len();
        for (role, name) in pdf_references(def) {
            match role {
                Role::Observable | Role::BinnedObservable => {
                    observables.insert(name);
                }
                Role::Parameter => {
                    if matches!(def, RooPdfDef::GenericPdf { .. }) && is_variable(name) {
                        observables.insert(name);
                    }
                }
                Role::Part => open.push(name),
                Role::Summand if graph.pdfs.contains_key(name) => open.push(name),
                Role::Summand => {
                    let mut search = ObservableSearch::new(graph, &is_variable);
                    search.visit_real(name);
                    observables.extend(search.found);
                }
                Role::Template | Role::Label => {}
            }
        }
        // the parts in their order
        open[first_child..].reverse();
        if let RooPdfDef::Simultaneous { index_cat, .. } = def {
            category = category.or(Some(index_cat.as_str()));
        }
    }
    (observables, category)
}
