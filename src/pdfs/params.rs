//! Which parameters and observables each PDF kind refers to, written down once per kind.
//!
//! [`ParamFields`] lists the [`ParamRef`] fields of a PDF struct; the tree walks of [`Pdf`]
//! (active parameters, observables, constant norm, conditioning observables, hoisting) are all
//! built on it.

use super::leaf::{self, domain_1d, Draws, LeafPdf, ShapePdf};
use super::{
    Argus, Bernstein, BifurGauss, BreitWigner, Chebychev, CrystalBall, Dijet, DoubleCrystalBall,
    ExpPdf, Exponential, Gamma, Gaussian, Johnson, Landau, Laurent, Lognormal, ModZPdf,
    Novosibirsk, ParamRef, ParametricHistPdf, Pdf, Poisson, PowerLaw, PowerLawPdf, SumExp,
    SumTwoExpPdf, Voigtian,
};
use crate::fit::Rng;

/// The parameter references held by a value, in declaration order.
pub(crate) trait ParamFields: Sized {
    /// Whether `pred` holds for any parameter reference. Stops at the first match and does not
    /// allocate.
    fn any_param<'a>(&'a self, pred: &mut impl FnMut(&'a ParamRef) -> bool) -> bool;

    /// Copy of `self` with every parameter reference replaced by `map(reference)`.
    fn map_params<'a>(&'a self, map: &mut impl FnMut(&'a ParamRef) -> ParamRef) -> Self;

    /// Whether any parameter reference reads an observable.
    fn params_use_obs(&self) -> bool {
        self.any_param(&mut ParamRef::uses_obs)
    }

    /// Push every observable index read by the parameter references.
    fn collect_param_obs(&self, out: &mut Vec<usize>) {
        self.any_param(&mut |r| {
            r.collect_obs(out);
            false
        });
    }
}

impl ParamFields for ParamRef {
    fn any_param<'a>(&'a self, pred: &mut impl FnMut(&'a ParamRef) -> bool) -> bool {
        pred(self)
    }

    fn map_params<'a>(&'a self, map: &mut impl FnMut(&'a ParamRef) -> ParamRef) -> Self {
        map(self)
    }
}

impl<T: ParamFields> ParamFields for Vec<T> {
    fn any_param<'a>(&'a self, pred: &mut impl FnMut(&'a ParamRef) -> bool) -> bool {
        self.iter().any(|item| item.any_param(pred))
    }

    fn map_params<'a>(&'a self, map: &mut impl FnMut(&'a ParamRef) -> ParamRef) -> Self {
        self.iter().map(|item| item.map_params(map)).collect()
    }
}

impl<A: ParamFields, B: ParamFields> ParamFields for (A, B) {
    fn any_param<'a>(&'a self, pred: &mut impl FnMut(&'a ParamRef) -> bool) -> bool {
        self.0.any_param(pred) || self.1.any_param(pred)
    }

    fn map_params<'a>(&'a self, map: &mut impl FnMut(&'a ParamRef) -> ParamRef) -> Self {
        (self.0.map_params(map), self.1.map_params(map))
    }
}

/// Implements [`ParamFields`] for PDF structs from `Struct { parameter fields; other fields }`.
/// The field `obs_idx`, common to all of them, is implied.
macro_rules! param_fields {
    ($($pdf:ident { $($param:ident),+ $(; $($other:ident),+)? })+) => {$(
        impl ParamFields for $pdf {
            fn any_param<'a>(&'a self, pred: &mut impl FnMut(&'a ParamRef) -> bool) -> bool {
                $(self.$param.any_param(pred))||+
            }

            fn map_params<'a>(&'a self, map: &mut impl FnMut(&'a ParamRef) -> ParamRef) -> Self {
                Self {
                    obs_idx: self.obs_idx,
                    $($param: self.$param.map_params(map),)+
                    $($($other: self.$other.clone(),)+)?
                }
            }
        }
    )+};
}

/// For PDFs whose parameters are single [`ParamRef`]s: [`ParamFields`], and with the functions of
/// [`ShapePdf`] the value, integral and [`LeafPdf`] in terms of the global parameters.
macro_rules! shape_pdfs {
    ($($pdf:ident { $($param:ident),+ $(; $($other:ident),+)? })+) => {
        param_fields! { $($pdf { $($param),+ $(; $($other),+)? })+ }
        $(
            impl $pdf {
                /// Unnormalized density at `x[obs_idx]`, accumulating its gradient into `grad_out`
                /// unless that is empty.
                #[inline]
                pub fn eval_unnorm_and_grad(
                    &self,
                    x: &[f64],
                    params: &[f64],
                    grad_out: &mut [f64],
                ) -> f64 {
                    let refs = [$(&self.$param),+];
                    leaf::shape_value(self, self.obs_idx, refs, x, params, grad_out)
                }

                /// Integral over `domain[obs_idx]` with the parameters conditioned on `cond_x`,
                /// accumulating its gradient into `grad_out` unless that is empty.
                pub fn integral_and_grad_at(
                    &self,
                    cond_x: &[f64],
                    domain: &[(f64, f64)],
                    params: &[f64],
                    grad_out: &mut [f64],
                ) -> Result<f64, String> {
                    let range = domain_1d(domain, self.obs_idx)?;
                    let refs = [$(&self.$param),+];
                    leaf::shape_integral(self, range, refs, cond_x, params, grad_out)
                }
            }

            impl LeafPdf for $pdf {
                fn obs_idx(&self) -> usize {
                    self.obs_idx
                }

                fn hints(&self, cond_x: &[f64], params: &[f64]) -> Vec<f64> {
                    self.hints_for([$(self.$param.eval_at(cond_x, params)),+])
                }

                fn features(
                    &self,
                    cond_x: &[f64],
                    domain: &[(f64, f64)],
                    params: &[f64],
                ) -> Vec<(f64, f64)> {
                    let p = [$(self.$param.eval_at(cond_x, params)),+];
                    leaf::shape_features(self, p, domain_1d(domain, self.obs_idx).ok())
                }

                fn breakpoints(
                    &self,
                    cond_x: &[f64],
                    domain: &[(f64, f64)],
                    params: &[f64],
                ) -> Vec<f64> {
                    let p = [$(self.$param.eval_at(cond_x, params)),+];
                    self.breakpoints_for(p, domain_1d(domain, self.obs_idx).ok())
                }

                fn sample_1d(
                    &self,
                    cond_x: &[f64],
                    (lo, hi): (f64, f64),
                    params: &[f64],
                    n: usize,
                    rng: &mut Rng,
                ) -> Draws {
                    self.draws(lo, hi, [$(self.$param.eval_at(cond_x, params)),+], n, rng)
                }
            }
        )+
    };
}

shape_pdfs! {
    Gaussian { mean, sigma }
    CrystalBall { mean, sigma, alpha, n }
    DoubleCrystalBall { mean, sigma, alpha_l, n_l, alpha_r, n_r }
    Voigtian { mean, width, sigma }
    BreitWigner { mean, width }
    Landau { mpv, sigma }
    Argus { m0, c, p }
    Exponential { lambda }
    PowerLaw { alpha }
    BifurGauss { mean, sigma_l, sigma_r }
    Gamma { gamma, beta, mu }
    Poisson { mean; no_rounding, protect_negative }
    Lognormal { m0, k; use_standard_parametrization }
    Novosibirsk { peak, width, tail }
    Johnson { mu, lambda, gamma, delta; mass_threshold }
    ExpPdf { a1, offset }
    PowerLawPdf { exponent, offset }
    SumTwoExpPdf { a1, a2, f; norm_domain }
}

param_fields! {
    SumExp { terms }
    Bernstein { coeffs; x_min, x_max, squared_coeffs }
    Chebychev { coeffs; x_min, x_max }
    Laurent { coeffs; powers }
    Dijet { params; sqrt_s }
    ModZPdf { a, b, c, m, w, bern_coeffs; xmin, xmax }
    ParametricHistPdf { bin_yields; bin_edges, min_bin_yield }
}

/// `match` on a [`Pdf`] with one arm for all pure analytic leaves: the kinds that read one
/// observable `obs_idx`, whose integral takes every parameter at the fixed `cond_x`, and whose
/// normalized density is value over integral. The remaining kinds follow in braces.
macro_rules! match_analytic_leaf {
    ($pdf:expr, $leaf:pat => $body:expr, { $($rest:tt)* }) => {
        match $pdf {
            Pdf::Gaussian($leaf) => $body,
            Pdf::CrystalBall($leaf) => $body,
            Pdf::DoubleCrystalBall($leaf) => $body,
            Pdf::Voigtian($leaf) => $body,
            Pdf::BreitWigner($leaf) => $body,
            Pdf::Landau($leaf) => $body,
            Pdf::Argus($leaf) => $body,
            Pdf::Exponential($leaf) => $body,
            Pdf::SumExp($leaf) => $body,
            Pdf::PowerLaw($leaf) => $body,
            Pdf::Bernstein($leaf) => $body,
            Pdf::Chebychev($leaf) => $body,
            Pdf::Laurent($leaf) => $body,
            Pdf::Dijet($leaf) => $body,
            Pdf::BifurGauss($leaf) => $body,
            Pdf::Gamma($leaf) => $body,
            Pdf::Poisson($leaf) => $body,
            Pdf::Lognormal($leaf) => $body,
            Pdf::Novosibirsk($leaf) => $body,
            Pdf::Johnson($leaf) => $body,
            Pdf::ExpPdf($leaf) => $body,
            Pdf::PowerLawPdf($leaf) => $body,
            $($rest)*
        }
    };
}
pub(crate) use match_analytic_leaf;

macro_rules! pdf_from_leaf {
    ($($leaf:ident)+) => {$(
        impl From<$leaf> for Pdf {
            fn from(leaf: $leaf) -> Self {
                Self::$leaf(leaf)
            }
        }
    )+};
}

pdf_from_leaf! {
    Gaussian CrystalBall DoubleCrystalBall Voigtian BreitWigner Landau Argus Exponential SumExp
    PowerLaw Bernstein Chebychev Laurent Dijet BifurGauss Gamma Poisson Lognormal Novosibirsk
    Johnson ExpPdf PowerLawPdf
}

/// Something a [`Pdf`] tree refers to directly.
pub(crate) enum PdfInput<'a> {
    /// Observable column read by a PDF of the tree.
    Obs(usize),
    /// Observable listed in the `conditional_obs` of a product factor.
    ConditionalObs(usize),
    /// Parameter expression, which may itself read observables.
    Param(&'a ParamRef),
}
