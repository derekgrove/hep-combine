//! The names a PDF or function node refers to: one list per node kind, used by the validator, the
//! acyclicity check, `inspect-workspace` and the HS3 importer.

use crate::workspace::graph::{RooFuncDef, RooPdfDef};

/// What the name in a [`NodeArg`] may refer to.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum ArgKind {
    /// A variable, function, formula or PDF.
    Real,
    /// The same, or a category.
    RealOrCategory,
    /// A PDF only.
    Pdf,
}

/// One reference of a node to another object of the workspace.
#[derive(Debug, Clone, Copy)]
pub(super) struct NodeArg<'a> {
    /// The field that holds the name. For a function: the words an error text has before the name
    /// when no such object exists.
    pub label: &'static str,
    pub name: &'a str,
    pub kind: ArgKind,
}

#[derive(Default)]
struct ArgList<'a>(Vec<NodeArg<'a>>);

impl<'a> ArgList<'a> {
    fn fields<const N: usize>(&mut self, args: [(&'static str, &'a String); N]) -> &mut Self {
        for (label, name) in args {
            self.each(label, [name]);
        }
        self
    }

    /// All names of a list (or optional) field.
    fn each(
        &mut self,
        label: &'static str,
        names: impl IntoIterator<Item = &'a String>,
    ) -> &mut Self {
        self.of_kind(ArgKind::Real, label, names)
    }

    fn of_kind(
        &mut self,
        kind: ArgKind,
        label: &'static str,
        names: impl IntoIterator<Item = &'a String>,
    ) -> &mut Self {
        self.0
            .extend(names.into_iter().map(|name| NodeArg { label, name, kind }));
        self
    }
}

/// The references of a PDF node. Not listed: categories, histograms and the channels of a
/// `Simultaneous`.
#[deny(clippy::wildcard_enum_match_arm)]
pub(super) fn pdf_args(pdef: &RooPdfDef) -> Vec<NodeArg<'_>> {
    let mut args = ArgList::default();
    match pdef {
        RooPdfDef::Gaussian { x, mean, sigma } | RooPdfDef::Landau { x, mean, sigma } => {
            args.fields([("x", x), ("mean", mean), ("sigma", sigma)])
        }
        RooPdfDef::CrystalBall {
            x,
            mean,
            sigma,
            alpha,
            n,
        } => args.fields([
            ("x", x),
            ("mean", mean),
            ("sigma", sigma),
            ("alpha", alpha),
            ("n", n),
        ]),
        RooPdfDef::DoubleCrystalBall {
            x,
            mean,
            sigma,
            sigma_r,
            alpha_l,
            n_l,
            alpha_r,
            n_r,
        } => args
            .fields([("x", x), ("mean", mean), ("sigma", sigma)])
            .each("sigma_r", sigma_r)
            .fields([
                ("alpha_l", alpha_l),
                ("n_l", n_l),
                ("alpha_r", alpha_r),
                ("n_r", n_r),
            ]),
        RooPdfDef::Voigtian {
            x,
            mean,
            width,
            sigma,
        } => args.fields([("x", x), ("mean", mean), ("width", width), ("sigma", sigma)]),
        RooPdfDef::BreitWigner { x, mean, width } => {
            args.fields([("x", x), ("mean", mean), ("width", width)])
        }
        RooPdfDef::Argus { x, m0, c, p } => args.fields([("x", x), ("m0", m0), ("c", c), ("p", p)]),
        RooPdfDef::Exponential { x, lambda, .. } => args.fields([("x", x), ("lambda", lambda)]),
        RooPdfDef::SumExp { x, terms } => {
            args.fields([("x", x)]);
            for (coeff, lambda) in terms {
                args.fields([("terms.coeff", coeff), ("terms.lambda", lambda)]);
            }
            &mut args
        }
        RooPdfDef::PowerLaw { x, exponent } => args.fields([("x", x), ("exponent", exponent)]),
        RooPdfDef::Laurent { x, terms } => args
            .fields([("x", x)])
            .each("terms.coeff", terms.iter().map(|(coeff, _)| coeff)),
        RooPdfDef::Dijet { x, params, .. } => args.fields([("x", x)]).each("params", params),
        RooPdfDef::Bernstein { x, coeffs, .. }
        | RooPdfDef::Chebychev { x, coeffs }
        | RooPdfDef::Polynomial { x, coeffs, .. } => args.fields([("x", x)]).each("coeffs", coeffs),
        RooPdfDef::GenericPdf { dependents, .. } => {
            args.of_kind(ArgKind::RealOrCategory, "dependents", dependents)
        }
        RooPdfDef::HistPdf { observables, .. } => {
            args.of_kind(ArgKind::RealOrCategory, "observables", observables)
        }
        RooPdfDef::ParametricShapeBinPdf {
            pdf, observable, ..
        } => args
            .of_kind(ArgKind::Pdf, "pdf", [pdf])
            .fields([("observable", observable)]),
        RooPdfDef::AddPdf { pdfs, coeffs, .. } => args
            .of_kind(ArgKind::Pdf, "pdfs", pdfs)
            .each("coeffs", coeffs),
        RooPdfDef::ExtendPdf { pdf, norm, .. } => args
            .of_kind(ArgKind::Pdf, "pdf", [pdf])
            .fields([("norm", norm)]),
        RooPdfDef::ProdPdf { pdfs, .. } | RooPdfDef::MultiPdf { pdfs, .. } => {
            args.of_kind(ArgKind::Pdf, "pdfs", pdfs)
        }
        RooPdfDef::BifurGauss {
            x,
            mean,
            sigma_l,
            sigma_r,
        } => args.fields([
            ("x", x),
            ("mean", mean),
            ("sigma_l", sigma_l),
            ("sigma_r", sigma_r),
        ]),
        RooPdfDef::Uniform { observables } => args.each("observables", observables),
        RooPdfDef::Gamma { x, gamma, beta, mu } => {
            args.fields([("x", x), ("gamma", gamma), ("beta", beta), ("mu", mu)])
        }
        RooPdfDef::Poisson { x, mean, .. } => args.fields([("x", x), ("mean", mean)]),
        RooPdfDef::ParametricHist {
            x,
            pars,
            morph_coeffs,
            ..
        } => args
            .fields([("x", x)])
            .each("pars", pars)
            .each("morph_coeffs", morph_coeffs),
        RooPdfDef::RealSumPdf { funcs, coeffs, .. } => {
            args.each("funcs", funcs).each("coeffs", coeffs)
        }
        RooPdfDef::FftConv {
            x,
            pdf1,
            pdf2,
            cache_obs,
            ..
        } => args
            .fields([("x", x)])
            .of_kind(ArgKind::Pdf, "pdf1", [pdf1])
            .of_kind(ArgKind::Pdf, "pdf2", [pdf2])
            .each("cache_obs", cache_obs),
        RooPdfDef::FastVerticalInterpHistPdf2D {
            x, y, coefs, funcs, ..
        } => args
            .fields([("x", x), ("y", y)])
            .each("coefs", coefs)
            .of_kind(ArgKind::Pdf, "funcs", funcs),
        RooPdfDef::ModZ {
            x,
            a,
            b,
            c,
            m,
            w,
            bern_coeffs,
            ..
        } => args
            .fields([("x", x), ("a", a)])
            .each("b", b)
            .each("c", c)
            .each("m", m)
            .each("w", w)
            .each("bern_coeffs", bern_coeffs),
        RooPdfDef::SumTwoExp {
            x, a1, a2, f, m, ..
        } => args
            .fields([("x", x), ("a1", a1), ("a2", a2), ("f", f)])
            .each("m", m),
        RooPdfDef::Lognormal { x, m0, k, .. } => args.fields([("x", x), ("m0", m0), ("k", k)]),
        RooPdfDef::Novosibirsk {
            x,
            peak,
            width,
            tail,
        } => args.fields([("x", x), ("peak", peak), ("width", width), ("tail", tail)]),
        RooPdfDef::Johnson {
            x,
            mu,
            lambda,
            gamma,
            delta,
            ..
        } => args.fields([
            ("x", x),
            ("mu", mu),
            ("lambda", lambda),
            ("gamma", gamma),
            ("delta", delta),
        ]),
        RooPdfDef::ExpPdf { x, a1, m, .. } => args.fields([("x", x), ("a1", a1)]).each("m", m),
        RooPdfDef::PowerLawPdf { x, exponent, m, .. } => {
            args.fields([("x", x), ("exponent", exponent)]).each("m", m)
        }
        RooPdfDef::FastVerticalInterpHistPdf {
            x, coefs, funcs, ..
        } => args
            .fields([("x", x)])
            .each("coefs", coefs)
            .of_kind(ArgKind::Pdf, "funcs", funcs),
        RooPdfDef::VerticalInterpPdf { funcs, coefs, .. } => {
            args.each("coefs", coefs)
                .of_kind(ArgKind::Pdf, "funcs", funcs)
        }
        RooPdfDef::MultiVarGaussian { x, mu, .. } => args.each("x", x).each("mu", mu),
        RooPdfDef::Simultaneous { .. } | RooPdfDef::Unsupported { .. } => &mut args,
    };
    args.0
}

/// The PDFs below a PDF node. The terms of a `RealSumPdf` may be functions or PDFs.
pub(super) fn pdf_children(pdef: &RooPdfDef) -> Vec<&str> {
    match pdef {
        RooPdfDef::RealSumPdf { funcs, .. } => funcs.iter().map(String::as_str).collect(),
        RooPdfDef::Simultaneous { channel_pdfs, .. } => {
            channel_pdfs.iter().map(|(_, pdf)| pdf.as_str()).collect()
        }
        _ => pdf_args(pdef)
            .into_iter()
            .filter(|arg| arg.kind == ArgKind::Pdf)
            .map(|arg| arg.name)
            .collect(),
    }
}

/// The references of a function node, except the histogram of a `HistFunc`.
#[deny(clippy::wildcard_enum_match_arm)]
pub(super) fn func_args(fdef: &RooFuncDef) -> Vec<NodeArg<'_>> {
    let mut args = ArgList::default();
    match fdef {
        RooFuncDef::Const(_) | RooFuncDef::Unsupported { .. } => &mut args,
        RooFuncDef::Formula { dependents, .. } => args.of_kind(
            ArgKind::RealOrCategory,
            "references unknown dependent",
            dependents,
        ),
        RooFuncDef::Product(names)
        | RooFuncDef::Addition(names)
        | RooFuncDef::RecursiveFraction(names) => {
            args.each("references unknown variable/function", names)
        }
        RooFuncDef::LinearVar { var, slope, offset } => args.fields([
            ("var references unknown variable/function", var),
            ("slope references unknown variable/function", slope),
            ("offset references unknown variable/function", offset),
        ]),
        RooFuncDef::ProcessNormalization {
            sym_log_kappas,
            asym_log_kappas,
            other_factors,
            ..
        } => args
            .each(
                "sym_log_kappas references unknown parameter",
                sym_log_kappas.iter().map(|(theta, _)| theta),
            )
            .each(
                "asym_log_kappas references unknown parameter",
                asym_log_kappas.iter().map(|(theta, _, _)| theta),
            )
            .each(
                "other_factors references unknown variable/function",
                other_factors,
            ),
        RooFuncDef::AsymPow {
            kappa_low,
            kappa_high,
            theta,
        } => args.fields([
            ("kappa_low references unknown variable/function", kappa_low),
            (
                "kappa_high references unknown variable/function",
                kappa_high,
            ),
            ("theta references unknown variable/function", theta),
        ]),
        RooFuncDef::Spline1D { x, .. } => {
            args.fields([("x references unknown variable/function", x)])
        }
        RooFuncDef::HistFunc { observables, .. } => {
            args.of_kind(ArgKind::RealOrCategory, "unknown observable", observables)
        }
        RooFuncDef::CmsHistFunc { x, vmorphs, .. } => args
            .fields([("unknown observable", x)])
            .each("unknown vmorph parameter", vmorphs),
        RooFuncDef::CmsHistFuncWrapper { x, func, err, .. } => args.fields([
            ("unknown x", x),
            ("unknown func", func),
            ("unknown err", err),
        ]),
        RooFuncDef::CmsHistErrorPropagator {
            x,
            funcs,
            coeffs,
            binpars,
            ..
        } => args
            .fields([("unknown observable", x)])
            .each("unknown func", funcs)
            .each("unknown coeff", coeffs)
            .each("unknown binpar", binpars),
        RooFuncDef::CmsHistSum {
            x,
            morphpars,
            coeffpars,
            binpars,
            ..
        } => args
            .fields([("unknown observable", x)])
            .each("unknown morphpar", morphpars)
            .each("unknown coeffpar", coeffpars)
            .each("unknown binpar", binpars),
        RooFuncDef::CmsHistHorizontalMorph {
            x, hmorph, vmorphs, ..
        } => args
            .fields([
                ("unknown observable", x),
                ("unknown hmorph parameter", hmorph),
            ])
            .each("unknown vmorph parameter", vmorphs),
    };
    args.0
}
