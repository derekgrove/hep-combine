//! The PDFs of a workspace as [`Pdf`]s of the channel's observables and the model's parameters.

use super::context::{check_acyclic, hist_interpolation, LowerCtx, MAX_NESTED_SHAPES};
use super::expr::LoweredExpr;
use super::templates::remaining_fraction;
use crate::formula::Expr;
use crate::pdfs::{
    normalize_fft_bins, AddMode, AddPdf, Argus, Bernstein, BifurGauss, BreitWigner, BufferStrategy,
    Chebychev, CrystalBall, Dijet, DoubleCrystalBall, ExpPdf, Exponential, FftConvPdf, Gamma,
    Gaussian, GenericArg, GenericPdf, HistPdf, Johnson, Landau, Laurent, Lognormal, ModZPdf,
    Novosibirsk, ParamRef, ParametricShapeBinPdf, Pdf, Poisson, PowerLaw, PowerLawPdf, ProdFactor,
    ProdPdf, SumExp, SumTwoExpPdf, Uniform, VerticalInterpPdf, Voigtian, DEFAULT_FFT_BINS,
};
use crate::workspace::graph::{RooFuncDef, RooPdfDef};

/// Mass and width of the Z boson where a PDF of Combine does not take them from the workspace.
const Z_MASS: f64 = 91.2;
const Z_WIDTH: f64 = 2.5;

/// `RooCrystalBall` with different widths on both sides of the mean: `@0` is the observable, then
/// follow mean, left and right width, left alpha and n, right alpha and n.
const ASYMMETRIC_CRYSTAL_BALL: &str = "@0 < @1 ? \
    (((@0 - @1) / @2) >= -abs(@4) ? \
        exp(-0.5 * ((@0 - @1) / @2)^2) : \
        exp(-0.5 * abs(@4)^2) * (1.0 - (abs(@4) / @5) * (abs(@4) + (@0 - @1) / @2))^(-@5)) : \
    (((@0 - @1) / @3) <= abs(@6) ? \
        exp(-0.5 * ((@0 - @1) / @3)^2) : \
        exp(-0.5 * abs(@6)^2) * (1.0 - (abs(@6) / @7) * (abs(@6) - (@0 - @1) / @3))^(-@7))";

/// How a `RooAddPdf` weights its parts.
pub(super) struct SumWeights<'n> {
    coeffs: Vec<ParamRef>,
    /// The coefficients are numbers of events, not fractions.
    extended: bool,
    recursive: bool,
    /// The coefficients of a recursive sum are `RooRecursiveFraction`s: they are multiplied out.
    is_multiplied_out: bool,
    /// The coefficients refer to this range of the observable (`WS-08`).
    range: Option<&'n str>,
}

/// The name of a range if there is one.
pub(super) fn non_empty(name: &Option<String>) -> Option<&str> {
    name.as_deref().filter(|name| !name.is_empty())
}

/// `pdf` without the bins around it if `unwrap`.
pub(super) fn unwrap_shape_bin(pdf: Pdf, unwrap: bool) -> Pdf {
    match pdf {
        Pdf::ParametricShapeBin(binned) if unwrap => *binned.pdf,
        pdf => pdf,
    }
}

/// The product of `factors`, or the factor itself if there is only one.
pub(super) fn product_pdf(mut factors: Vec<ProdFactor>) -> Pdf {
    match factors.as_slice() {
        [factor] if factor.conditional_obs.is_none() => factors.remove(0).pdf,
        _ => Pdf::Prod(ProdPdf::new(factors)),
    }
}

impl<'a> LowerCtx<'a> {
    pub(super) fn find_pdf(&self, name: &str) -> Result<&'a RooPdfDef, String> {
        self.graph
            .pdf(name)
            .ok_or_else(|| format!("PDF '{name}' not found in workspace '{}'", self.graph.name))
    }

    pub(super) fn lower_pdf(&mut self, name: &str) -> Result<Pdf, String> {
        check_acyclic(&self.open_pdfs, name, "PDF reference", MAX_NESTED_SHAPES)?;
        let def = self.find_pdf(name)?;
        self.open_pdfs.push(name.to_string());
        let pdf = self.lower_pdf_def(name, def)?;
        self.open_pdfs.pop();
        Ok(pdf)
    }

    /// The value of `name`, or `default` without a name.
    fn real_or(&mut self, name: &Option<String>, default: f64) -> Result<ParamRef, String> {
        match name {
            Some(name) => self.real(name),
            None => Ok(ParamRef::Const(default)),
        }
    }

    fn lower_pdf_def(&mut self, name: &str, def: &RooPdfDef) -> Result<Pdf, String> {
        Ok(match def {
            RooPdfDef::Gaussian { x, mean, sigma } => Pdf::Gaussian(Gaussian {
                obs_idx: self.observable(name, x)?,
                mean: self.real(mean)?,
                sigma: self.real(sigma)?,
            }),
            RooPdfDef::CrystalBall {
                x,
                mean,
                sigma,
                alpha,
                n,
            } => Pdf::CrystalBall(CrystalBall {
                obs_idx: self.observable(name, x)?,
                mean: self.real(mean)?,
                sigma: self.real(sigma)?,
                alpha: self.real(alpha)?,
                n: self.real(n)?,
            }),
            RooPdfDef::DoubleCrystalBall {
                x,
                mean,
                sigma,
                sigma_r,
                alpha_l,
                n_l,
                alpha_r,
                n_r,
            } => {
                let symmetric = DoubleCrystalBall {
                    obs_idx: self.observable(name, x)?,
                    mean: self.real(mean)?,
                    sigma: self.real(sigma)?,
                    alpha_l: self.real(alpha_l)?,
                    n_l: self.real(n_l)?,
                    alpha_r: self.real(alpha_r)?,
                    n_r: self.real(n_r)?,
                };
                let other_width = match sigma_r {
                    Some(sigma_r) if sigma_r != sigma => Some(self.real(sigma_r)?),
                    _ => None,
                };
                match other_width.filter(|width| *width != symmetric.sigma) {
                    Some(sigma_r) => asymmetric_crystal_ball(symmetric, sigma_r)?,
                    None => Pdf::DoubleCrystalBall(symmetric),
                }
            }
            RooPdfDef::Voigtian {
                x,
                mean,
                width,
                sigma,
            } => Pdf::Voigtian(Voigtian {
                obs_idx: self.observable(name, x)?,
                mean: self.real(mean)?,
                width: self.real(width)?,
                sigma: self.real(sigma)?,
            }),
            RooPdfDef::BreitWigner { x, mean, width } => Pdf::BreitWigner(BreitWigner {
                obs_idx: self.observable(name, x)?,
                mean: self.real(mean)?,
                width: self.real(width)?,
            }),
            RooPdfDef::Landau { x, mean, sigma } => Pdf::Landau(Landau {
                obs_idx: self.observable(name, x)?,
                mpv: self.real(mean)?,
                sigma: self.real(sigma)?,
            }),
            RooPdfDef::Argus { x, m0, c, p } => Pdf::Argus(Argus {
                obs_idx: self.observable(name, x)?,
                m0: self.real(m0)?,
                c: self.real(c)?,
                p: self.real(p)?,
            }),
            RooPdfDef::Exponential { x, lambda, negate } => {
                let obs_idx = self.observable(name, x)?;
                let mut lambda = self.real(lambda)?;
                if *negate {
                    lambda = (-LoweredExpr::from(lambda)).into_param_ref();
                }
                Pdf::Exponential(Exponential { obs_idx, lambda })
            }
            RooPdfDef::SumExp { x, terms } => {
                let obs_idx = self.observable(name, x)?;
                let terms: Result<_, String> = terms
                    .iter()
                    .map(|(c, lambda)| Ok((self.real(c)?, self.real(lambda)?)))
                    .collect();
                Pdf::SumExp(SumExp {
                    obs_idx,
                    terms: terms?,
                })
            }
            RooPdfDef::PowerLaw { x, exponent } => Pdf::PowerLaw(PowerLaw {
                obs_idx: self.observable(name, x)?,
                alpha: self.real(exponent)?,
            }),
            RooPdfDef::Laurent { x, terms } => {
                let obs_idx = self.observable(name, x)?;
                let coeffs: Result<_, String> = terms.iter().map(|(c, _)| self.real(c)).collect();
                Pdf::Laurent(Laurent {
                    obs_idx,
                    coeffs: coeffs?,
                    powers: terms.iter().map(|(_, power)| *power).collect(),
                })
            }
            RooPdfDef::Dijet { x, sqrt_s, params } => Pdf::Dijet(Dijet {
                obs_idx: self.observable(name, x)?,
                sqrt_s: *sqrt_s,
                params: self.reals(params)?,
            }),
            RooPdfDef::Bernstein {
                x,
                coeffs,
                xmin,
                xmax,
                squared,
                implicit_c0,
            } => {
                let obs_idx = self.observable(name, x)?;
                let (lo, hi) = self.obs.bounds[obs_idx];
                let mut all_coeffs = Vec::with_capacity(coeffs.len() + 1);
                if *implicit_c0 {
                    all_coeffs.push(ParamRef::Const(1.0));
                }
                all_coeffs.extend(self.reals(coeffs)?);
                Pdf::Bernstein(Bernstein {
                    obs_idx,
                    x_min: xmin.unwrap_or(lo),
                    x_max: xmax.unwrap_or(hi),
                    coeffs: all_coeffs,
                    squared_coeffs: *squared,
                })
            }
            RooPdfDef::Chebychev { x, coeffs } => {
                let obs_idx = self.observable(name, x)?;
                let (x_min, x_max) = self.obs.bounds[obs_idx];
                Pdf::Chebychev(Chebychev {
                    obs_idx,
                    x_min,
                    x_max,
                    coeffs: self.reals(coeffs)?,
                })
            }
            RooPdfDef::Polynomial {
                x,
                coeffs,
                lowest_order,
            } => {
                let obs_idx = self.observable(name, x)?;
                polynomial(obs_idx, self.reals(coeffs)?, *lowest_order)?
            }
            RooPdfDef::GenericPdf {
                formula,
                dependents,
            } => {
                let mut dependents = dependents.clone();
                let rewritten = self
                    .rewrite_formula(formula, &mut dependents)
                    .map_err(|e| format!("GenericPdf '{name}': {e}"))?;
                let mut bindings = Vec::with_capacity(dependents.len());
                for dependent in &dependents {
                    bindings.push(match self.obs.index(dependent) {
                        Some(index) => GenericArg::Obs(index),
                        None => GenericArg::Param(self.real(dependent)?),
                    });
                }
                let pdf = GenericPdf::from_str(&rewritten, bindings);
                Pdf::Generic(pdf.map_err(|e| {
                    format!("GenericPdf '{name}' ('{formula}' -> '{rewritten}'): {e}")
                })?)
            }
            RooPdfDef::HistPdf {
                observables,
                data_hist,
                interpolation_order,
            } => {
                let [x] = observables.as_slice() else {
                    return Err(format!(
                        "HistPdf '{name}' has {} observables; only 1D HistPdf is supported",
                        observables.len()
                    ));
                };
                let obs_idx = self.observable(name, x)?;
                let hist = self.graph.datahist(data_hist).ok_or_else(|| {
                    format!("HistPdf '{name}' references missing RooDataHist '{data_hist}'")
                })?;
                let bin_edges = hist.bin_edges.first().ok_or_else(|| {
                    format!("HistPdf '{name}' RooDataHist '{data_hist}' has no bin edges")
                })?;
                let order = usize::try_from(*interpolation_order).map_err(|_| {
                    format!(
                        "HistPdf '{name}' has invalid negative interpolation_order={interpolation_order}"
                    )
                })?;
                let pdf = HistPdf {
                    obs_idx,
                    bin_edges: bin_edges.clone(),
                    bin_contents: hist.weights.clone(),
                    interpolation: hist_interpolation(order),
                };
                pdf.validate()?;
                Pdf::Hist(pdf)
            }
            RooPdfDef::ParametricShapeBinPdf {
                pdf,
                observable,
                bin_edges,
            } => {
                let pdf = self.lower_pdf(pdf)?;
                self.shape_bin(pdf, observable, bin_edges)?
            }
            RooPdfDef::ExtendPdf {
                pdf, range_name, ..
            } => {
                self.check_named_range(name, non_empty(range_name))?;
                self.lower_pdf(pdf)?
            }
            RooPdfDef::AddPdf {
                pdfs,
                coeffs,
                recursive,
                extended,
                ref_coef_range_name,
            } => {
                let range = non_empty(ref_coef_range_name);
                self.check_named_range(name, range)?;
                if pdfs.is_empty() {
                    return Err(format!("RooAddPdf '{name}' has no component PDFs"));
                }
                let mut parts = Vec::with_capacity(pdfs.len());
                for pdf in pdfs {
                    parts.push(self.lower_part(pdf, false)?);
                }
                let weights = self.sum_weights(coeffs, *extended, *recursive, range)?;
                self.sum_pdf(name, &weights, parts)?
            }
            RooPdfDef::ProdPdf {
                pdfs,
                conditional_obs,
            } => {
                let mut factors = Vec::with_capacity(pdfs.len());
                for factor in pdfs {
                    if self.is_physics_factor(factor, conditional_obs)? {
                        factors.push(ProdFactor {
                            pdf: self.lower_pdf(factor)?,
                            conditional_obs: self.condition(name, factor, conditional_obs)?,
                        });
                    }
                }
                if factors.is_empty() {
                    return Err(format!(
                        "ProdPdf '{name}' has no physics PDF factors after constraint extraction"
                    ));
                }
                product_pdf(factors)
            }
            RooPdfDef::BifurGauss {
                x,
                mean,
                sigma_l,
                sigma_r,
            } => Pdf::BifurGauss(BifurGauss {
                obs_idx: self.observable(name, x)?,
                mean: self.real(mean)?,
                sigma_l: self.real(sigma_l)?,
                sigma_r: self.real(sigma_r)?,
            }),
            RooPdfDef::Uniform { observables } => {
                if observables.is_empty() {
                    return Err(format!("RooUniform '{name}' has no observables"));
                }
                let indices: Result<_, String> = observables
                    .iter()
                    .map(|x| self.observable(name, x))
                    .collect();
                Pdf::Uniform(Uniform {
                    obs_indices: indices?,
                })
            }
            RooPdfDef::Gamma { x, gamma, beta, mu } => Pdf::Gamma(Gamma {
                obs_idx: self.observable(name, x)?,
                gamma: self.real(gamma)?,
                beta: self.real(beta)?,
                mu: self.real(mu)?,
            }),
            RooPdfDef::Poisson {
                x,
                mean,
                no_rounding,
                protect_negative,
            } => Pdf::Poisson(Poisson {
                obs_idx: self.observable(name, x)?,
                mean: self.real(mean)?,
                no_rounding: *no_rounding,
                protect_negative: *protect_negative,
            }),
            RooPdfDef::ParametricHist { .. } => {
                self.lower_parametric_hist(name, def)?.into_pdf()?
            }
            RooPdfDef::RealSumPdf { .. } => self.lower_real_sum(name, def)?.0,
            RooPdfDef::FftConv { x, pdf1, pdf2, .. } => {
                self.observable(name, x)?;
                let (physics, resolution) = (self.lower_pdf(pdf1)?, self.lower_pdf(pdf2)?);
                self.convolution(name, def, physics, resolution)?
            }
            RooPdfDef::FastVerticalInterpHistPdf { .. } => {
                self.lower_vertical_interp_hist(name, def)?
            }
            RooPdfDef::FastVerticalInterpHistPdf2D { .. } => {
                self.lower_vertical_interp_hist_2d(name, def)?
            }
            RooPdfDef::VerticalInterpPdf {
                funcs,
                coefs,
                quadratic_region,
                quadratic_algo,
                pdf_floor,
                ..
            } => {
                let expected = 1 + 2 * coefs.len();
                if funcs.len() != expected {
                    return Err(format!(
                        "VerticalInterpPdf '{name}': funcs length ({}) != 1 + 2 * coefs ({expected})",
                        funcs.len()
                    ));
                }
                let nominal = self.lower_pdf(&funcs[0])?;
                let observables = nominal.observables();
                let [obs_idx] = observables.as_slice() else {
                    return Err(format!(
                        "VerticalInterpPdf '{name}': nominal PDF '{}' must be 1D (got {} observables)",
                        funcs[0],
                        observables.len()
                    ));
                };
                let mut morphs = Vec::with_capacity(coefs.len());
                for (theta, pair) in coefs.iter().zip(funcs[1..].chunks_exact(2)) {
                    let theta = self.real(theta)?;
                    morphs.push((theta, self.lower_pdf(&pair[0])?, self.lower_pdf(&pair[1])?));
                }
                let pdf = VerticalInterpPdf {
                    obs_idx: *obs_idx,
                    nominal: Box::new(nominal),
                    morphs,
                    quadratic_region: *quadratic_region,
                    quadratic_algo: *quadratic_algo,
                    pdf_floor: *pdf_floor,
                };
                pdf.validate()?;
                Pdf::VerticalInterp(pdf)
            }
            RooPdfDef::ModZ {
                x,
                a,
                b,
                c,
                m,
                w,
                bern_coeffs,
                xmin,
                xmax,
            } => {
                let obs_idx = self.observable(name, x)?;
                let (lo, hi) = self.obs.bounds[obs_idx];
                Pdf::ModZ(ModZPdf {
                    obs_idx,
                    a: self.real(a)?,
                    b: self.real_or(b, 0.0)?,
                    c: self.real_or(c, 2.0)?,
                    m: self.real_or(m, Z_MASS)?,
                    w: self.real_or(w, Z_WIDTH)?,
                    bern_coeffs: self.reals(bern_coeffs)?,
                    xmin: xmin.or(Some(lo)),
                    xmax: xmax.or(Some(hi)),
                })
            }
            RooPdfDef::SumTwoExp { x, a1, a2, f, .. } => {
                let obs_idx = self.observable(name, x)?;
                Pdf::SumTwoExp(SumTwoExpPdf {
                    obs_idx,
                    a1: self.real(a1)?,
                    a2: self.real(a2)?,
                    f: self.real(f)?,
                    norm_domain: Some(self.obs.bounds[obs_idx]),
                })
            }
            RooPdfDef::Lognormal {
                x,
                m0,
                k,
                use_standard_parametrization,
            } => Pdf::Lognormal(Lognormal {
                obs_idx: self.observable(name, x)?,
                m0: self.real(m0)?,
                k: self.real(k)?,
                use_standard_parametrization: *use_standard_parametrization,
            }),
            RooPdfDef::Novosibirsk {
                x,
                peak,
                width,
                tail,
            } => Pdf::Novosibirsk(Novosibirsk {
                obs_idx: self.observable(name, x)?,
                peak: self.real(peak)?,
                width: self.real(width)?,
                tail: self.real(tail)?,
            }),
            RooPdfDef::Johnson {
                x,
                mu,
                lambda,
                gamma,
                delta,
                mass_threshold,
            } => Pdf::Johnson(Johnson {
                obs_idx: self.observable(name, x)?,
                mu: self.real(mu)?,
                lambda: self.real(lambda)?,
                gamma: self.real(gamma)?,
                delta: self.real(delta)?,
                mass_threshold: mass_threshold.unwrap_or(f64::NEG_INFINITY),
            }),
            RooPdfDef::ExpPdf { x, a1, m, offset } => Pdf::ExpPdf(ExpPdf {
                obs_idx: self.observable(name, x)?,
                a1: self.real(a1)?,
                offset: self.real_or(m, if *offset { Z_MASS } else { 0.0 })?,
            }),
            RooPdfDef::PowerLawPdf {
                x,
                exponent,
                m,
                offset,
            } => Pdf::PowerLawPdf(PowerLawPdf {
                obs_idx: self.observable(name, x)?,
                exponent: self.real(exponent)?,
                offset: self.real_or(m, if *offset { Z_MASS } else { 0.0 })?,
            }),
            RooPdfDef::MultiPdf { cat, .. } => {
                return Err(format!(
                    "nested RooMultiPdf '{name}' (category '{cat}') below channel component level is not supported (discrete profiling cannot be preserved inside a shape combinator)"
                ));
            }
            RooPdfDef::MultiVarGaussian { .. } => {
                return Err(format!(
                    "RooMultiVarGaussian '{name}' is supported as an auxiliary constraint PDF; non-constraint multivariate density over channel observables is not supported"
                ));
            }
            RooPdfDef::Simultaneous { .. } => {
                return Err(format!(
                    "nested RooSimultaneous '{name}' inside a channel PDF is not supported"
                ));
            }
            RooPdfDef::Unsupported {
                class_name,
                servers,
            } => {
                return Err(format!(
                    "unsupported RooFit PDF '{name}' of C++ class '{class_name}' (servers: {servers:?})"
                ));
            }
        })
    }

    /// The PDF `name` as a part of a sum: a `RooExtendPdf` is its PDF with its yield.
    pub(super) fn lower_part(
        &mut self,
        name: &str,
        unwrap: bool,
    ) -> Result<(Pdf, Option<ParamRef>), String> {
        let graph = self.graph;
        let Some(RooPdfDef::ExtendPdf {
            pdf,
            norm,
            range_name,
        }) = graph.pdf(name)
        else {
            return Ok((unwrap_shape_bin(self.lower_pdf(name)?, unwrap), None));
        };
        let pdf = unwrap_shape_bin(self.lower_pdf(pdf)?, unwrap);
        let norm = self.real(norm)?;
        let yield_ref = self.full_range_yield(name, &pdf, norm, non_empty(range_name))?;
        Ok((pdf, Some(yield_ref)))
    }

    /// `pdf`, constant in every one of `edges` or of the bins of `observable`.
    pub(super) fn shape_bin(
        &self,
        pdf: Pdf,
        observable: &str,
        edges: &[f64],
    ) -> Result<Pdf, String> {
        let bin_edges = if edges.len() >= 2 {
            edges.to_vec()
        } else {
            self.variable_edges(observable)?
        };
        let pdf = ParametricShapeBinPdf {
            pdf: Box::new(pdf),
            bin_edges,
        };
        pdf.validate()?;
        Ok(Pdf::ParametricShapeBin(pdf))
    }

    pub(super) fn convolution(
        &self,
        name: &str,
        def: &RooPdfDef,
        physics: Pdf,
        resolution: Pdf,
    ) -> Result<Pdf, String> {
        let RooPdfDef::FftConv {
            x,
            buffer_fraction,
            buffer_strategy,
            n_bins,
            shift1,
            shift2,
            ..
        } = def
        else {
            return Err(format!("PDF '{name}' is not a RooFFTConvPdf"));
        };
        let obs_idx = self.observable(name, x)?;
        let (lo, hi) = self.obs.bounds[obs_idx];
        let n_bins = match n_bins {
            Some(n_bins) => normalize_fft_bins(*n_bins)?,
            None => DEFAULT_FFT_BINS,
        };
        let pdf = FftConvPdf::new(obs_idx, physics, resolution)
            .with_buffer_fraction(*buffer_fraction)
            .with_n_bins(n_bins)
            .with_buffer_strategy(BufferStrategy::from_i32(*buffer_strategy))
            .with_shifts(*shift1, *shift2)
            .with_norm_domain(lo, hi);
        pdf.validate()?;
        Ok(Pdf::FftConv(Box::new(pdf)))
    }

    /// Whether `factor` of a product is a density of the data. Constraints go into the model.
    pub(super) fn is_physics_factor(
        &mut self,
        factor: &str,
        conditional_obs: &[(String, Vec<String>)],
    ) -> Result<bool, String> {
        let is_conditional = conditional_obs.iter().any(|(name, _)| name == factor);
        if !is_conditional && self.is_constraint_pdf(factor, &self.obs.names) {
            self.extract_constraint_pdf(factor)?;
            return Ok(false);
        }
        // Combine's empty `pdfbins_bin<ch>` is an identity factor.
        let def = self.graph.pdf(factor);
        Ok(!matches!(def, Some(RooPdfDef::ProdPdf { pdfs, .. }) if pdfs.is_empty()))
    }

    /// The observables that `factor` of the product `name` is conditional on.
    pub(super) fn condition(
        &self,
        name: &str,
        factor: &str,
        conditional_obs: &[(String, Vec<String>)],
    ) -> Result<Option<Vec<usize>>, String> {
        let condition = conditional_obs.iter().rfind(|(name, _)| name == factor);
        let indices = condition.map(|(_, observables)| {
            let indices = observables.iter().map(|x| self.observable(name, x));
            indices.collect::<Result<Vec<_>, _>>()
        });
        indices.transpose()
    }

    pub(super) fn sum_weights<'n>(
        &mut self,
        coeffs: &[String],
        extended: bool,
        recursive: bool,
        range: Option<&'n str>,
    ) -> Result<SumWeights<'n>, String> {
        let is_recursive_fraction = |name: &String| {
            matches!(
                self.graph.func(name),
                Some(RooFuncDef::RecursiveFraction(_))
            )
        };
        Ok(SumWeights {
            is_multiplied_out: coeffs.iter().any(is_recursive_fraction),
            coeffs: self.reals(coeffs)?,
            extended,
            recursive,
            range,
        })
    }

    /// The `RooAddPdf` `name` of `parts`, which are given with their own yields.
    pub(super) fn sum_pdf(
        &self,
        name: &str,
        weights: &SumWeights<'_>,
        parts: Vec<(Pdf, Option<ParamRef>)>,
    ) -> Result<Pdf, String> {
        let n_parts = parts.len();
        let (pdfs, yields): (Vec<Pdf>, Vec<Option<ParamRef>>) = parts.into_iter().unzip();
        if weights.extended && weights.coeffs.is_empty() {
            let mut coeffs = Vec::with_capacity(n_parts);
            for (k, yield_ref) in yields.into_iter().enumerate() {
                coeffs.push(yield_ref.ok_or_else(|| {
                    format!("extended AddPdf '{name}' component #{k} has no yield")
                })?);
            }
            return Ok(Pdf::Add(AddPdf {
                pdfs,
                coeffs,
                mode: AddMode::Extended,
            }));
        }

        let is_complete = weights.coeffs.len() == n_parts;
        if !is_complete && (weights.extended || weights.coeffs.len() + 1 != n_parts) {
            return Err(format!(
                "{}AddPdf '{name}' has {n_parts} PDFs and {} coefficients",
                if weights.extended { "extended " } else { "" },
                weights.coeffs.len()
            ));
        }
        let fractions = &weights.coeffs[..n_parts - 1];
        let recursive = weights.recursive && !(is_complete && weights.is_multiplied_out);
        let is_plain = is_complete && (weights.extended || !weights.recursive);
        if weights.range.is_none() && !is_plain {
            return Ok(Pdf::Add(AddPdf {
                pdfs,
                coeffs: fractions.to_vec(),
                mode: AddMode::Fractions { recursive },
            }));
        }
        let coeffs = if is_plain || (is_complete && !recursive) {
            weights.coeffs.clone()
        } else {
            all_fractions(fractions, recursive)
        };
        let scaled = coeffs.into_iter().zip(&pdfs);
        let coeffs: Result<_, String> = scaled
            .map(|(coeff, pdf)| self.full_range_yield(name, pdf, coeff, weights.range))
            .collect();
        Ok(Pdf::Add(AddPdf {
            coeffs: coeffs?,
            pdfs,
            mode: AddMode::Extended,
        }))
    }
}

/// Expand component fractions into explicit weights for all components, including the last.
/// For recursive fractions, component `k` takes fraction `f_k` of the remaining probability mass.
fn all_fractions(fractions: &[ParamRef], recursive: bool) -> Vec<ParamRef> {
    let exprs = fractions.iter().cloned().map(LoweredExpr::from);
    if !recursive {
        let last = remaining_fraction(exprs.collect());
        return [fractions, &[last.into_param_ref()]].concat();
    }
    let mut all = Vec::with_capacity(fractions.len() + 1);
    let mut rest = LoweredExpr::constant(1.0);
    for fraction in exprs {
        all.push((rest.clone() * fraction.clone()).into_param_ref());
        rest = rest * (LoweredExpr::constant(1.0) - fraction);
    }
    all.push(rest.into_param_ref());
    all
}

fn asymmetric_crystal_ball(left: DoubleCrystalBall, sigma_r: ParamRef) -> Result<Pdf, String> {
    let parameters = [
        left.mean,
        left.sigma,
        sigma_r,
        left.alpha_l,
        left.n_l,
        left.alpha_r,
        left.n_r,
    ];
    let mut bindings = vec![GenericArg::Obs(left.obs_idx)];
    bindings.extend(parameters.map(GenericArg::Param));
    GenericPdf::from_str(ASYMMETRIC_CRYSTAL_BALL, bindings).map(Pdf::Generic)
}

/// `RooPolynomial`: the sum of `coeffs[k] * x^(lowest_order + k)`, plus 1 for a `lowest_order` above
/// 0 or without coefficients.
fn polynomial(obs_idx: usize, coeffs: Vec<ParamRef>, lowest_order: i32) -> Result<Pdf, String> {
    let lowest_order = lowest_order.max(0) as usize;
    let binary = |op, a: Expr, b: Expr| Expr::Binary(op, Box::new(a), Box::new(b));
    let term = |k: usize| {
        let coeff = Expr::Arg(k + 1);
        match lowest_order + k {
            0 => coeff,
            1 => binary('*', coeff, Expr::Arg(0)),
            power => {
                let power = binary('^', Expr::Arg(0), Expr::Number(power as f64));
                binary('*', coeff, power)
            }
        }
    };
    let one = (lowest_order > 0 || coeffs.is_empty()).then_some(Expr::Number(1.0));
    let terms = one.into_iter().chain((0..coeffs.len()).map(term));
    let expr = terms
        .reduce(|sum, term| binary('+', sum, term))
        .unwrap_or(Expr::Number(1.0));
    expr.check()?;
    let mut bindings = vec![GenericArg::Obs(obs_idx)];
    bindings.extend(coeffs.into_iter().map(GenericArg::Param));
    Ok(Pdf::Generic(GenericPdf { expr, bindings }))
}
