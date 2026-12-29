//! The PDF nodes of a decoded `RooWorkspace`.

use super::extract::{
    checked_count, collection_objects, extract_named_bin_count, extract_named_range, obj_name,
    req_str, variable_edges, variable_range, Node,
};
use super::templates::{
    extract_f64_rows, extract_f64_vec, extract_fast_histo, extract_fast_histo_2d,
    extract_fast_morphs, MorphTemplates,
};
use super::{
    check_count, RooPdfDef, MAX_2D_TEMPLATE_BINS, MAX_BINNING_BINS, MAX_FFT_BINS, MAX_MORPH_PARAMS,
};
use crate::workspace::streamer::{DecodeResult, Object, Value};

pub(super) fn extract_pdf(node: &mut Node) -> DecodeResult<RooPdfDef> {
    let object = node.object;
    // Classes with subclasses (e.g. RooSimultaneousOpt, SimpleGaussianConstraint and SimplePoissonConstraint of
    // Combine) or template arguments first.
    if node.class().starts_with("RooBernsteinFast<") {
        let x_object = node.arg_object("_x")?;
        let x = node.name_of(x_object);
        let coeffs = node.args("_coefList")?;
        let range = variable_range(node.r, x_object)?;
        return Ok(RooPdfDef::Bernstein {
            x,
            coeffs,
            xmin: range.map(|(lo, _)| lo),
            xmax: range.map(|(_, hi)| hi),
            squared: false,
            implicit_c0: true,
        });
    }
    if object.is("RooSimultaneous") {
        return extract_simultaneous(node);
    }
    if object.is("RooGaussian") {
        return Ok(RooPdfDef::Gaussian {
            x: node.arg("x")?,
            mean: node.arg("mean")?,
            sigma: node.arg("sigma")?,
        });
    }
    if object.is("RooPoisson") {
        return Ok(RooPdfDef::Poisson {
            x: node.arg("x")?,
            mean: node.arg("mean")?,
            no_rounding: node.flag("_noRounding"),
            protect_negative: node.flag("_protectNegative"),
        });
    }
    if object.is("RooRealSumPdf") {
        return Ok(RooPdfDef::RealSumPdf {
            funcs: node.args_up_to(MAX_MORPH_PARAMS, "_funcList")?,
            coeffs: node.args_up_to(MAX_MORPH_PARAMS, "_coefList")?,
            extended: node.flag("_extended"),
            do_floor: node.flag("_doFloor"),
        });
    }

    Ok(match node.class() {
        "RooCBShape" => RooPdfDef::CrystalBall {
            x: node.arg("m")?,
            mean: node.arg("m0")?,
            sigma: node.arg("sigma")?,
            alpha: node.arg("alpha")?,
            n: node.arg("n")?,
        },
        "RooDoubleCBFast" | "RooDoubleCB" => RooPdfDef::DoubleCrystalBall {
            x: node.arg("x")?,
            mean: node.arg("mean")?,
            sigma: node.arg("width")?,
            sigma_r: None,
            alpha_l: node.arg("alpha1")?,
            n_l: node.arg("n1")?,
            alpha_r: node.arg("alpha2")?,
            n_r: node.arg("n2")?,
        },
        "RooCrystalBall" => extract_crystal_ball(node)?,
        "RooVoigtian" => RooPdfDef::Voigtian {
            x: node.arg("x")?,
            mean: node.arg("mean")?,
            width: node.arg("width")?,
            sigma: node.arg("sigma")?,
        },
        "RooBreitWigner" => RooPdfDef::BreitWigner {
            x: node.arg("x")?,
            mean: node.arg("mean")?,
            width: node.arg("width")?,
        },
        "RooLandau" => RooPdfDef::Landau {
            x: node.arg("x")?,
            mean: node.arg("mean")?,
            sigma: node.arg("sigma")?,
        },
        "RooArgusBG" => RooPdfDef::Argus {
            x: node.arg("m")?,
            m0: node.arg("m0")?,
            c: node.arg("c")?,
            p: node.arg("p")?,
        },
        "RooExponential" => RooPdfDef::Exponential {
            x: node.arg("x")?,
            lambda: node.arg("c")?,
            negate: node.flag("_negateCoefficient"),
        },
        "RooPower" | "RooPowerLaw" => RooPdfDef::PowerLaw {
            x: node.arg("x")?,
            exponent: node.arg("c")?,
        },
        "RooBernstein" => {
            let x_object = node.arg_object("_x")?;
            let x = node.name_of(x_object);
            let coeffs = node.args("_coefList")?;
            let range = extract_reference_range(node, x_object, &x)?;
            RooPdfDef::Bernstein {
                x,
                coeffs,
                xmin: range.map(|(lo, _)| lo),
                xmax: range.map(|(_, hi)| hi),
                squared: false,
                implicit_c0: false,
            }
        }
        "RooChebychev" => {
            let x_object = node.arg_object("_x")?;
            let x = node.name_of(x_object);
            // Range-restricted Chebyshev polynomial scaling is not yet supported (`WS-13`).
            if extract_reference_range(node, x_object, &x)?.is_some() {
                return Err(format!(
                    "RooChebychev '{}': non-empty _refRangeName '{}' is not supported yet",
                    node.name(),
                    node.opt_name("_refRangeName")?.unwrap_or_default()
                ));
            }
            RooPdfDef::Chebychev {
                x,
                coeffs: node.args("_coefList")?,
            }
        }
        "RooPolynomial" => RooPdfDef::Polynomial {
            x: node.arg("_x")?,
            coeffs: node.args("_coefList")?,
            lowest_order: node.int("_lowestOrder", 1),
        },
        "RooGenericPdf" => RooPdfDef::GenericPdf {
            formula: node.text("_formExpr"),
            dependents: node.args("_actualVars")?,
        },
        "RooHistPdf" => RooPdfDef::HistPdf {
            observables: node.args("_pdfObsList")?,
            data_hist: node.data_hist()?,
            interpolation_order: node.int("_intOrder", 0),
        },
        "RooParametricShapeBinPdf" => {
            let pdf = node.arg("mypdf")?;
            let x_object = node.arg_object("x")?;
            let observable = node.name_of(x_object);
            let n_bins = object.get_i64("xBins").unwrap_or(0).max(0);
            let n_bins = checked_count(n_bins, MAX_BINNING_BINS, &node.field("xBins"))?;
            let bin_edges = match object.get_doubles("xArray") {
                Some(edges) if n_bins > 0 && edges.len() > n_bins => edges[..=n_bins].to_vec(),
                _ => variable_edges(node.r, x_object)?,
            };
            RooPdfDef::ParametricShapeBinPdf {
                pdf,
                observable,
                bin_edges,
            }
        }
        "RooAddPdf" => extract_add_pdf(node)?,
        "RooExtendPdf" => {
            let range_name = node.opt_name("_rangeName")?;
            RooPdfDef::ExtendPdf {
                pdf: node.arg("_pdf")?,
                norm: node.arg("_n")?,
                range_name,
            }
        }
        "RooProdPdf" => extract_prod_pdf(node)?,
        "RooMultiPdf" => {
            let cat = node.arg("x")?;
            let pdfs = node.args("c")?;
            let mut per_pdf_corrections = Vec::new();
            if let Some(Value::Object(corrections)) = object.get("corr") {
                let corrections = collection_objects(node.r, corrections)?;
                per_pdf_corrections.extend(corrections.iter().filter_map(|c| c.get_f64("_value")));
            }
            RooPdfDef::MultiPdf {
                cat,
                pdfs,
                correction: node.float("cFactor", 0.5),
                per_pdf_corrections,
            }
        }
        "RooBifurGauss" => RooPdfDef::BifurGauss {
            x: node.arg("x")?,
            mean: node.arg("mean")?,
            sigma_l: node.arg("sigmaL")?,
            sigma_r: node.arg("sigmaR")?,
        },
        "RooUniform" => RooPdfDef::Uniform {
            observables: node.args_up_to(MAX_MORPH_PARAMS, "x")?,
        },
        "RooGamma" => RooPdfDef::Gamma {
            x: node.arg("x")?,
            gamma: node.arg("gamma")?,
            beta: node.arg("beta")?,
            mu: node.arg("mu")?,
        },
        "RooParametricHist" => extract_parametric_hist(node)?,
        "RooFFTConvPdf" => extract_fft_convolution(node)?,
        "FastVerticalInterpHistPdf2D" => {
            let x = node.arg("_x")?;
            let y = node.arg("_y")?;
            let (coefs, funcs) = extract_morph_pdfs(node)?;
            RooPdfDef::FastVerticalInterpHistPdf2D {
                x,
                y,
                coefs,
                funcs,
                smooth_region: extract_smooth_region(node)?,
                smooth_algo: node.int("_smoothAlgo", 1),
                conditional: node.flag("_conditional"),
                inline_x_edges: Vec::new(),
                inline_y_edges: Vec::new(),
                inline_nominal: Vec::new(),
                inline_morph_diffs: Vec::new(),
                inline_morph_sums: Vec::new(),
            }
        }
        "FastVerticalInterpHistPdf2D2" => {
            let x = node.arg("_x")?;
            let y = node.arg("_y")?;
            let coefs = node.args_up_to(MAX_MORPH_PARAMS, "_coefList")?;
            let smooth_region = extract_smooth_region(node)?;
            let (inline_x_edges, inline_y_edges, inline_nominal) = extract_fast_histo_2d(
                node.r,
                object.get("_cacheNominal"),
                &node.field("_cacheNominal"),
            )?;
            let morphs = extract_inline_morphs(node, coefs.len())?;
            RooPdfDef::FastVerticalInterpHistPdf2D {
                x,
                y,
                coefs,
                funcs: Vec::new(),
                smooth_region,
                smooth_algo: node.int("_smoothAlgo", 1),
                conditional: node.flag("_conditional"),
                inline_x_edges,
                inline_y_edges,
                inline_nominal,
                inline_morph_diffs: morphs.diffs,
                inline_morph_sums: morphs.sums,
            }
        }
        "RooModZPdf" => {
            let x_object = node.arg_object("x")?;
            let range = variable_range(node.r, x_object)?;
            RooPdfDef::ModZ {
                x: node.name_of(x_object),
                a: node.arg("a")?,
                b: node.opt_arg("b")?,
                c: node.opt_arg("c")?,
                m: node.opt_arg("m")?,
                w: node.opt_arg("w")?,
                bern_coeffs: node.args_up_to(MAX_MORPH_PARAMS, "bernCoef")?,
                xmin: range.map(|(lo, _)| lo),
                xmax: range.map(|(_, hi)| hi),
            }
        }
        "RooSumTwoExpPdf" => RooPdfDef::SumTwoExp {
            x: node.arg("x")?,
            a1: node.arg("a1")?,
            a2: node.arg("a2")?,
            f: node.arg("f")?,
            m: node.opt_arg("m")?,
            offset: object.get_bool("offset").unwrap_or(true),
        },
        "RooLognormal" => RooPdfDef::Lognormal {
            x: node.arg("x")?,
            m0: node.arg("m0")?,
            k: node.arg("k")?,
            use_standard_parametrization: node.flag("_useStandardParametrization"),
        },
        "RooNovosibirsk" => RooPdfDef::Novosibirsk {
            x: node.arg("x")?,
            peak: node.arg("peak")?,
            width: node.arg("width")?,
            tail: node.arg("tail")?,
        },
        "RooJohnson" => RooPdfDef::Johnson {
            x: node.arg("_mass")?,
            mu: node.arg("_mu")?,
            lambda: node.arg("_lambda")?,
            gamma: node.arg("_gamma")?,
            delta: node.arg("_delta")?,
            mass_threshold: object
                .get_f64("_massThreshold")
                .filter(|v| v.is_finite() && *v > -1e200),
        },
        "RooExpPdf" => RooPdfDef::ExpPdf {
            x: node.arg("x")?,
            a1: node.arg("a1")?,
            m: node.opt_arg("m")?,
            offset: object.get_bool("offset").unwrap_or(true),
        },
        "RooPowerLawPdf" => RooPdfDef::PowerLawPdf {
            x: node.arg("x")?,
            exponent: node.arg("a1")?,
            m: node.opt_arg("m")?,
            offset: object.get_bool("offset").unwrap_or(true),
        },
        "FastVerticalInterpHistPdf2" => {
            let x = node.arg("_x")?;
            let coefs = node.args_up_to(MAX_MORPH_PARAMS, "_coefList")?;
            let smooth_region = extract_smooth_region(node)?;
            let nominal = extract_fast_histo(
                node.r,
                object.get("_cacheNominal"),
                &node.field("_cacheNominal"),
            )?;
            if nominal.values.is_empty() {
                return Err(format!(
                    "FastVerticalInterpHistPdf2 {}: empty _cacheNominal",
                    node.name()
                ));
            }
            let morphs = extract_inline_morphs(node, coefs.len())?;
            node.active_bins = nominal.active_bins;
            RooPdfDef::FastVerticalInterpHistPdf {
                x,
                coefs,
                funcs: Vec::new(),
                smooth_region,
                smooth_algo: node.int("_smoothAlgo", 1),
                inline_edges: nominal.bin_edges,
                inline_nominal: nominal.values,
                inline_morph_diffs: morphs.diffs,
                inline_morph_sums: morphs.sums,
            }
        }
        "FastVerticalInterpHistPdf" | "VerticalInterpHistPdf" => {
            let x = node.arg("_x")?;
            let (coefs, funcs) = extract_morph_pdfs(node)?;
            RooPdfDef::FastVerticalInterpHistPdf {
                x,
                coefs,
                funcs,
                smooth_region: extract_smooth_region(node)?,
                smooth_algo: node.int("_smoothAlgo", 1),
                inline_edges: Vec::new(),
                inline_nominal: Vec::new(),
                inline_morph_diffs: Vec::new(),
                inline_morph_sums: Vec::new(),
            }
        }
        "VerticalInterpPdf" => {
            let (coefs, funcs) = extract_morph_pdfs(node)?;
            RooPdfDef::VerticalInterpPdf {
                funcs,
                coefs,
                quadratic_region: node.float("_quadraticRegion", 0.0),
                quadratic_algo: node.int("_quadraticAlgo", 0),
                pdf_floor: node.float("_pdfFloorVal", 1e-15),
                integral_floor: node.float("_integralFloorVal", 1e-10),
            }
        }
        "RooMultiVarGaussian" => {
            let x = node.args("_x")?;
            let mu = node.args("_mu")?;
            if x.is_empty() || mu.len() != x.len() {
                return Err(format!(
                    "RooMultiVarGaussian {}: _x len ({}) != _mu len ({}) or empty",
                    node.name(),
                    x.len(),
                    mu.len()
                ));
            }
            let cov = extract_matrix(node, "_cov", x.len())?;
            let precision = extract_matrix(node, "_covI", x.len())?;
            if cov.is_empty() && precision.is_empty() {
                return Err(format!(
                    "RooMultiVarGaussian {}: missing both _cov and _covI matrices",
                    node.name()
                ));
            }
            RooPdfDef::MultiVarGaussian {
                x,
                mu,
                cov,
                precision,
            }
        }
        class => RooPdfDef::Unsupported {
            class_name: class.to_string(),
            servers: node.servers()?,
        },
    })
}

fn extract_simultaneous(node: &mut Node) -> DecodeResult<RooPdfDef> {
    let index_cat = node.arg("_indexCat")?;
    let mut channel_pdfs = Vec::new();
    if let Some(Value::Object(list)) = node.object.get("_pdfProxyList") {
        for item in list.get_array("objects").unwrap_or_default() {
            let Some(proxy) = node.r.pointee(item, "RooSimultaneous::_pdfProxyList")? else {
                continue;
            };
            let label = req_str(proxy, "fName")?;
            let pdf = node
                .r
                .member(proxy, "_arg", "RooSimultaneous proxy::_arg")?;
            if let Some(pdf) = pdf {
                channel_pdfs.push((label, node.name_of(pdf)));
            }
        }
    }
    Ok(RooPdfDef::Simultaneous {
        index_cat,
        channel_pdfs,
    })
}

fn extract_crystal_ball(node: &mut Node) -> DecodeResult<RooPdfDef> {
    let x = node.arg("x_")?;
    let mean = node.arg("x0_")?;
    let sigma = node.arg("sigmaL_")?;
    let sigma_r = node.opt_arg("sigmaR_")?;
    let alpha = node.arg("alphaL_")?;
    let n = node.arg("nL_")?;
    let alpha_r = node.opt_arg("alphaR_")?;
    let n_r = node.opt_arg("nR_")?;
    Ok(match (alpha_r, n_r) {
        (Some(alpha_r), Some(n_r)) => RooPdfDef::DoubleCrystalBall {
            x,
            mean,
            sigma_r: sigma_r.filter(|sigma_r| *sigma_r != sigma),
            sigma,
            alpha_l: alpha,
            n_l: n,
            alpha_r,
            n_r,
        },
        _ => RooPdfDef::CrystalBall {
            x,
            mean,
            sigma,
            alpha,
            n,
        },
    })
}

/// The range that `_refRangeName` names, if there is one.
fn extract_reference_range(
    node: &Node,
    x_object: &Object,
    x: &str,
) -> DecodeResult<Option<(f64, f64)>> {
    let Some(name) = node.opt_name("_refRangeName")? else {
        return Ok(None);
    };
    let is_variable = x_object.class == "RooRealVar";
    let range = if is_variable {
        extract_named_range(node.r, x_object, &name)?
    } else {
        None
    };
    if range.is_some() {
        return Ok(range);
    }
    let problem = if is_variable || node.class() == "RooChebychev" {
        "not found on observable"
    } else {
        "cannot be resolved on non-RooRealVar observable"
    };
    Err(format!(
        "{} '{}': requested reference range '{name}' {problem} '{x}'",
        node.class(),
        node.name()
    ))
}

fn extract_add_pdf(node: &mut Node) -> DecodeResult<RooPdfDef> {
    let pdfs = node.args("_pdfList")?;
    let coeffs = node.args("_coefList")?;
    // ROOT 6 also represents recursive fractions by synthesizing RooRecursiveFraction
    // objects in `_coefList` even when `_recursive` is false on disk.
    let mut recursive = node.flag("_recursive");
    if let Some(Value::Object(list)) = node.object.get("_coefList") {
        let coeffs = collection_objects(node.r, list)?;
        recursive |= coeffs.iter().any(|c| c.class == "RooRecursiveFraction");
    }
    let has_all_yields =
        !recursive && !pdfs.is_empty() && coeffs.len() == pdfs.len() && node.flag("_haveLastCoef");
    Ok(RooPdfDef::AddPdf {
        pdfs,
        coeffs,
        recursive,
        extended: node.flag("_allExtendable") || has_all_yields,
        ref_coef_range_name: node.opt_name("_refCoefRangeName")?,
    })
}

fn extract_prod_pdf(node: &mut Node) -> DecodeResult<RooPdfDef> {
    let pdfs = node.args("_pdfList")?;
    let sets = match node.object.get("_pdfNSetList") {
        Some(Value::Array(sets)) => sets.as_slice(),
        Some(Value::Object(list)) if list.class == "RooLinkedList" => {
            list.get_array("objects").unwrap_or_default()
        }
        _ => &[],
    };
    let mut conditional_obs = Vec::new();
    for (pdf, set) in pdfs.iter().zip(sets) {
        let Some(set) = node.r.pointee(set, "RooProdPdf::_pdfNSetList")? else {
            continue;
        };
        let observables = node.names_in(set)?;
        if observables.is_empty() {
            continue;
        }
        // RooProdPdf stores normalization sets under name "nset" and conditioning
        // sets (`Conditional(pdf, obs, depsAreCond=true)`) under "cset" (`WS-07`).
        let set_name = obj_name(set);
        if set_name.starts_with("cset") {
            return Err(format!(
                "RooProdPdf '{}': factor '{pdf}' uses conditional 'cset' ({observables:?}, depsAreCond=true), which is not supported yet (specify normalization set 'nset' / depsAreCond=false instead)",
                node.name()
            ));
        }
        if !set_name.is_empty() && !set_name.starts_with("nset") {
            return Err(format!(
                "RooProdPdf '{}': factor '{pdf}' has unrecognized _pdfNSetList set name '{set_name}' (expected 'nset')",
                node.name()
            ));
        }
        conditional_obs.push((pdf.clone(), observables));
    }
    Ok(RooPdfDef::ProdPdf {
        pdfs,
        conditional_obs,
    })
}

fn extract_parametric_hist(node: &mut Node) -> DecodeResult<RooPdfDef> {
    let object = node.object;
    let x_object = node.arg_object("x")?;
    let x = node.name_of(x_object);
    let pars = node.args("pars")?;
    if let Some(n) = object.get_i64("N_bins").filter(|&n| n < 0) {
        return Err(format!(
            "RooParametricHist {} has negative N_bins {n}",
            node.name()
        ));
    }
    let n_bins = node.count("N_bins", MAX_BINNING_BINS)?;
    check_count(pars.len(), MAX_BINNING_BINS, "RooParametricHist::pars")?;

    let mut bin_edges = extract_f64_vec(
        object.get("bins"),
        MAX_BINNING_BINS + 1,
        "RooParametricHist::bins",
    )?;
    if bin_edges.len() < 2 {
        let widths = extract_f64_vec(
            object.get("widths"),
            MAX_BINNING_BINS,
            "RooParametricHist::widths",
        )?;
        if widths.is_empty() {
            if x_object.class == "RooRealVar" {
                bin_edges = variable_edges(node.r, x_object)?;
            }
        } else {
            let range = variable_range(node.r, x_object).unwrap_or(None);
            let mut edge = range.map_or(0.0, |(lo, _)| lo);
            bin_edges = vec![edge];
            for width in widths {
                edge += width;
                bin_edges.push(edge);
            }
        }
    }
    if let Some(n) = n_bins.filter(|&n| n > 0) {
        bin_edges.truncate(n + 1);
    }

    let morphs_per_bin = |field: &str| {
        let context = format!("RooParametricHist::{field}");
        extract_f64_rows(
            object.get(field),
            MAX_BINNING_BINS,
            MAX_MORPH_PARAMS,
            &context,
        )
    };
    let (morph_coeffs, morph_diffs, morph_sums) = if node.flag("_hasMorphs") {
        (
            node.args_up_to(MAX_MORPH_PARAMS, "_coeffList")?,
            morphs_per_bin("_diffs")?,
            morphs_per_bin("_sums")?,
        )
    } else {
        (Vec::new(), Vec::new(), Vec::new())
    };
    Ok(RooPdfDef::ParametricHist {
        x,
        pars,
        bin_edges,
        morph_coeffs,
        smooth_region: node.float("_smoothRegion", 1.0),
        morph_diffs,
        morph_sums,
    })
}

fn extract_fft_convolution(node: &mut Node) -> DecodeResult<RooPdfDef> {
    let x_object = match node.opt_arg_object("_x")? {
        Some(x) => x,
        None => node.arg_object("_xprime")?,
    };
    let x = node.name_of(x_object);
    let pdf1 = node.arg("_pdf1")?;
    let pdf2 = node.arg("_pdf2")?;
    let buffer_fraction = node.float("_bufFrac", crate::pdfs::DEFAULT_BUFFER_FRACTION);
    if !(0.0..=crate::pdfs::MAX_BUFFER_FRACTION).contains(&buffer_fraction) {
        return Err(format!(
            "RooFFTConvPdf {}: invalid _bufFrac {buffer_fraction}",
            node.name()
        ));
    }
    let shift1 = node.float("_shift1", 0.0);
    let shift2 = match node.object.get_f64("_shift2") {
        Some(stored) => {
            let range = variable_range(node.r, x_object).unwrap_or(None);
            range.map_or(stored, |range| fft_shift_from_zero(stored, range))
        }
        None => 0.0,
    };
    if !shift1.is_finite() || !shift2.is_finite() {
        return Err(format!(
            "RooFFTConvPdf {}: non-finite shifts ({shift1}, {shift2})",
            node.name()
        ));
    }
    let cache_obs = node.args_up_to(MAX_MORPH_PARAMS, "_cacheObs")?;
    let mut n_bins = node.count("_nBins", MAX_FFT_BINS)?;
    if n_bins.is_none() && x_object.class == "RooRealVar" {
        let context = "RooFFTConvPdf::cache_binning";
        n_bins = extract_named_bin_count(node.r, x_object, "cache", MAX_FFT_BINS, context)?;
    }
    Ok(RooPdfDef::FftConv {
        x,
        pdf1,
        pdf2,
        buffer_fraction,
        buffer_strategy: node.int("_bufStrat", 0),
        n_bins,
        shift1,
        shift2,
        cache_obs,
    })
}

/// RooFit's RooFFTConvPdf constructor initializes `_shift2 = 0.5 * (x.min + x.max)`
/// to compensate for scanning `pdf2` on `[a_buf, b_buf]` centered at `x_mid` instead of
/// around 0. Convert ROOT's stored `_shift2` to a pure shift relative to zero:
///   effective_shift2 = 2 * (_shift2_root - x_mid),
/// which is identically 0.0 for default RooFFTConvPdf instances and matches
/// `RooFFTConvPdf::setShift(s1, s2)` when overridden.
fn fft_shift_from_zero(stored: f64, (lo, hi): (f64, f64)) -> f64 {
    let is_bounded = lo.is_finite() && hi.is_finite() && lo > -1e29 && hi < 1e29;
    if !stored.is_finite() || !is_bounded {
        return stored;
    }
    let x_mid = 0.5 * (lo + hi);
    let shift = 2.0 * (stored - x_mid);
    if shift.abs() < 1e-12 * x_mid.abs().max(1.0) {
        0.0
    } else {
        shift
    }
}

/// Names of the morphing parameters and of the `1 + 2 * M` templates `[nom, up_0, dn_0, ...]`.
fn extract_morph_pdfs(node: &mut Node) -> DecodeResult<(Vec<String>, Vec<String>)> {
    let coefs = node.args_up_to(MAX_MORPH_PARAMS, "_coefList")?;
    let funcs = node.args_up_to(2 * MAX_MORPH_PARAMS + 1, "_funcList")?;
    let expected = 2 * coefs.len() + 1;
    if funcs.len() != expected {
        return Err(format!(
            "{} {}: _funcList length ({}) != 1 + 2 * _coefList length ({expected})",
            node.class(),
            node.name(),
            funcs.len()
        ));
    }
    Ok((coefs, funcs))
}

fn extract_smooth_region(node: &Node) -> DecodeResult<f64> {
    let smooth_region = node.float("_smoothRegion", 1.0);
    if !smooth_region.is_finite() {
        return Err(format!(
            "{} {}: non-finite _smoothRegion {smooth_region}",
            node.class(),
            node.name()
        ));
    }
    Ok(smooth_region)
}

/// The templates of `n_coefs` morphing parameters stored in the PDF itself.
fn extract_inline_morphs(node: &Node, n_coefs: usize) -> DecodeResult<MorphTemplates> {
    let morphs = extract_fast_morphs(node.r, node.object.get("_morphs"), &node.field("_morphs"))?;
    if morphs.diffs.len() != n_coefs {
        return Err(format!(
            "{} {}: _morphs length ({}) != _coefList length ({n_coefs})",
            node.class(),
            node.name(),
            morphs.diffs.len()
        ));
    }
    Ok(morphs)
}

/// A symmetric matrix of `dim` rows; empty if the member is missing or empty.
fn extract_matrix(node: &Node, field: &str, dim: usize) -> DecodeResult<Vec<f64>> {
    let context = node.field(field);
    let Some(matrix) = node.r.member(node.object, field, &context)? else {
        return Ok(Vec::new());
    };
    let elements = extract_f64_vec(matrix.get("fElements"), MAX_2D_TEMPLATE_BINS, &context)?;
    let expected = dim
        .checked_mul(dim)
        .ok_or_else(|| format!("{context}: matrix dimension overflow ({dim})"))?;
    if !elements.is_empty() && elements.len() != expected {
        return Err(format!(
            "{context}: matrix elements length ({}) != {dim}*{dim} ({expected})",
            elements.len()
        ));
    }
    Ok(elements)
}
