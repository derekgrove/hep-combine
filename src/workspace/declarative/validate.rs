//! Reference, domain, and DAG acyclicity validation for [`RooWorkspaceGraph`].
//!
//! Broken into focused per-concern validators with `#[deny(clippy::wildcard_enum_match_arm)]`
//! on every `RooPdfDef` and `RooFuncDef` match (`ARCH-08`, `PAR-14`).

use std::collections::{BTreeMap, HashMap, HashSet};

use crate::workspace::graph::{RooBinning, RooFuncDef, RooPdfDef, RooWorkspaceGraph};

use super::schema::pdf_children;
use super::{validate_strictly_increasing, UNBOUNDED_MAX, UNBOUNDED_MIN};

/// Validate all internal variable, category, function, PDF, dataset, `RooDataHist`,
/// `ModelConfig`, and DAG acyclicity invariants of a [`RooWorkspaceGraph`].
pub fn validate_workspace(graph: &RooWorkspaceGraph) -> Result<(), String> {
    validate_variables(graph)?;
    validate_categories(graph)?;
    validate_functions_and_formulas(graph)?;
    validate_pdfs(graph)?;
    check_pdf_dag_acyclic(&graph.pdfs)?;
    validate_datasets(graph)?;
    validate_data_hists(graph)?;
    validate_model_configs_and_discrete(graph)?;
    Ok(())
}

fn is_real_arg(graph: &RooWorkspaceGraph, name: &str) -> bool {
    graph.variables.contains_key(name)
        || graph.functions.contains_key(name)
        || graph.formulas.contains_key(name)
        || graph.pdfs.contains_key(name)
}

fn is_any_arg(graph: &RooWorkspaceGraph, name: &str) -> bool {
    is_real_arg(graph, name) || graph.categories.contains_key(name)
}

// =============================================================================
// 1. Variables & Categories
// =============================================================================

fn validate_variables(graph: &RooWorkspaceGraph) -> Result<(), String> {
    for (vname, v) in &graph.variables {
        if !v.value.is_finite() {
            return Err(format!("variable '{vname}': non-finite value {}", v.value));
        }
        if v.min > v.max {
            return Err(format!(
                "variable '{vname}': min ({}) > max ({})",
                v.min, v.max
            ));
        }
        if v.error < 0.0 || !v.error.is_finite() {
            return Err(format!("variable '{vname}': invalid error {}", v.error));
        }
        if let Some(ref b) = v.bins {
            match b {
                RooBinning::Uniform { nbins, lo, hi } => {
                    // ROOT attaches a default RooUniformBinning(100, -inf, +inf) to unbounded
                    // RooRealVars, so allow infinite bounds while rejecting NaN or lo >= hi.
                    if *nbins == 0 || lo.is_nan() || hi.is_nan() || lo >= hi {
                        return Err(format!(
                            "variable '{vname}': invalid uniform binning (nbins={nbins}, [{lo}, {hi}])"
                        ));
                    }
                }
                RooBinning::Variable { edges } => {
                    validate_strictly_increasing(edges, &format!("variable '{vname}'.bins"))?;
                }
                RooBinning::Unsupported(_) => {
                    // Lazy WS-17 semantics: only error when binning edges are actually requested.
                }
            }
        }
    }
    Ok(())
}

fn validate_categories(graph: &RooWorkspaceGraph) -> Result<(), String> {
    for (cname, cat) in &graph.categories {
        let mut seen_labels = HashSet::new();
        for (lbl, _) in &cat.states {
            if !seen_labels.insert(lbl.as_str()) {
                return Err(format!("category '{cname}': duplicate state label '{lbl}'"));
            }
        }
    }
    Ok(())
}

// =============================================================================
// 2. Functions & Formulas (`#[deny(clippy::wildcard_enum_match_arm)]`)
// =============================================================================

#[deny(clippy::wildcard_enum_match_arm)]
fn validate_functions_and_formulas(graph: &RooWorkspaceGraph) -> Result<(), String> {
    for (fname, fdef) in &graph.functions {
        match fdef {
            RooFuncDef::Const(v) => {
                if !v.is_finite() {
                    return Err(format!("function '{fname}': non-finite Const({v})"));
                }
            }
            RooFuncDef::Formula {
                expression,
                dependents,
            } => {
                if expression.trim().is_empty() {
                    return Err(format!("formula '{fname}': empty expression"));
                }
                for dep in dependents {
                    if !is_any_arg(graph, dep) {
                        return Err(format!(
                            "formula '{fname}': references unknown dependent '{dep}'"
                        ));
                    }
                }
            }
            RooFuncDef::Product(args)
            | RooFuncDef::Addition(args)
            | RooFuncDef::RecursiveFraction(args) => {
                for a in args {
                    if !is_real_arg(graph, a) {
                        return Err(format!(
                            "function '{fname}': references unknown variable/function '{a}'"
                        ));
                    }
                }
            }
            RooFuncDef::LinearVar { var, slope, offset } => {
                for (lbl, a) in [("var", var), ("slope", slope), ("offset", offset)] {
                    if !is_real_arg(graph, a) {
                        return Err(format!(
                            "linear function '{fname}': {lbl} references unknown variable/function '{a}'"
                        ));
                    }
                }
            }
            RooFuncDef::ProcessNormalization {
                nominal,
                sym_log_kappas,
                asym_log_kappas,
                other_factors,
            } => {
                if !nominal.is_finite() {
                    return Err(format!("process_norm '{fname}': non-finite nominal"));
                }
                for (theta, lk) in sym_log_kappas {
                    if !is_real_arg(graph, theta) {
                        return Err(format!(
                            "process_norm '{fname}': sym_log_kappas references unknown parameter '{theta}'"
                        ));
                    }
                    if !lk.is_finite() {
                        return Err(format!("process_norm '{fname}': non-finite log_kappa"));
                    }
                }
                for (theta, lo, hi) in asym_log_kappas {
                    if !is_real_arg(graph, theta) {
                        return Err(format!(
                            "process_norm '{fname}': asym_log_kappas references unknown parameter '{theta}'"
                        ));
                    }
                    if !lo.is_finite() || !hi.is_finite() {
                        return Err(format!(
                            "process_norm '{fname}': non-finite asym log_kappa"
                        ));
                    }
                }
                for fac in other_factors {
                    if !is_real_arg(graph, fac) {
                        return Err(format!(
                            "process_norm '{fname}': other_factors references unknown variable/function '{fac}'"
                        ));
                    }
                }
            }
            RooFuncDef::AsymPow {
                kappa_low,
                kappa_high,
                theta,
            } => {
                for (lbl, a) in [
                    ("kappa_low", kappa_low),
                    ("kappa_high", kappa_high),
                    ("theta", theta),
                ] {
                    if !is_real_arg(graph, a) {
                        return Err(format!(
                            "asym_pow '{fname}': {lbl} references unknown variable/function '{a}'"
                        ));
                    }
                }
            }
            RooFuncDef::Spline1D { x, xs, ys, .. } => {
                if !is_real_arg(graph, x) {
                    return Err(format!(
                        "spline_1d '{fname}': x references unknown variable/function '{x}'"
                    ));
                }
                if xs.len() != ys.len() || xs.len() < 2 {
                    return Err(format!(
                        "spline_1d '{fname}': need matching knot arrays with >= 2 points (got {} and {})",
                        xs.len(),
                        ys.len()
                    ));
                }
                if xs.iter().any(|v| !v.is_finite()) || ys.iter().any(|v| !v.is_finite()) {
                    return Err(format!("spline_1d '{fname}': non-finite knot value"));
                }
            }
            RooFuncDef::HistFunc {
                observables,
                data_hist,
                ..
            } => {
                for obs in observables {
                    if !is_any_arg(graph, obs) {
                        return Err(format!(
                            "hist_func '{fname}': unknown observable '{obs}'"
                        ));
                    }
                }
                if !data_hist.is_empty() && !graph.data_hists.contains_key(data_hist) {
                    return Err(format!(
                        "hist_func '{fname}': unknown data_hist '{data_hist}'"
                    ));
                }
            }
            RooFuncDef::CmsHistFunc { x, vmorphs, .. } => {
                if !is_real_arg(graph, x) {
                    return Err(format!(
                        "cms_hist_func '{fname}': unknown observable '{x}'"
                    ));
                }
                for m in vmorphs {
                    if !is_real_arg(graph, m) {
                        return Err(format!(
                            "cms_hist_func '{fname}': unknown vmorph parameter '{m}'"
                        ));
                    }
                }
            }
            RooFuncDef::CmsHistFuncWrapper { x, func, err, .. } => {
                for (lbl, a) in [("x", x), ("func", func), ("err", err)] {
                    if !is_real_arg(graph, a) {
                        return Err(format!(
                            "cms_hist_func_wrapper '{fname}': unknown {lbl} '{a}'"
                        ));
                    }
                }
            }
            RooFuncDef::CmsHistErrorPropagator {
                x,
                funcs,
                coeffs,
                binpars,
                ..
            } => {
                if !is_real_arg(graph, x) {
                    return Err(format!(
                        "cms_hist_error_propagator '{fname}': unknown observable '{x}'"
                    ));
                }
                for f in funcs {
                    if !is_real_arg(graph, f) {
                        return Err(format!(
                            "cms_hist_error_propagator '{fname}': unknown func '{f}'"
                        ));
                    }
                }
                for c in coeffs {
                    if !is_real_arg(graph, c) {
                        return Err(format!(
                            "cms_hist_error_propagator '{fname}': unknown coeff '{c}'"
                        ));
                    }
                }
                for bp in binpars {
                    if !is_real_arg(graph, bp) {
                        return Err(format!(
                            "cms_hist_error_propagator '{fname}': unknown binpar '{bp}'"
                        ));
                    }
                }
            }
            RooFuncDef::CmsHistSum {
                x,
                bin_edges,
                morphpars,
                coeffpars,
                binpars,
                n_procs,
                n_morphs,
                process_fields,
                vmorph_fields,
                ..
            } => {
                if !is_real_arg(graph, x) {
                    return Err(format!("cms_hist_sum '{fname}': unknown observable '{x}'"));
                }
                if !bin_edges.is_empty() {
                    validate_strictly_increasing(
                        bin_edges,
                        &format!("cms_hist_sum '{fname}'.bin_edges"),
                    )?;
                }
                for mp in morphpars {
                    if !is_real_arg(graph, mp) {
                        return Err(format!(
                            "cms_hist_sum '{fname}': unknown morphpar '{mp}'"
                        ));
                    }
                }
                for cp in coeffpars {
                    if !is_real_arg(graph, cp) {
                        return Err(format!(
                            "cms_hist_sum '{fname}': unknown coeffpar '{cp}'"
                        ));
                    }
                }
                for bp in binpars {
                    if !is_real_arg(graph, bp) {
                        return Err(format!("cms_hist_sum '{fname}': unknown binpar '{bp}'"));
                    }
                }
                if !process_fields.is_empty() && process_fields.len() != *n_procs {
                    return Err(format!(
                        "cms_hist_sum '{fname}': process_fields length {} != n_procs {}",
                        process_fields.len(),
                        n_procs
                    ));
                }
                if !vmorph_fields.is_empty() && vmorph_fields.len() != n_procs * n_morphs {
                    return Err(format!(
                        "cms_hist_sum '{fname}': vmorph_fields length {} != n_procs * n_morphs ({})",
                        vmorph_fields.len(),
                        n_procs * n_morphs
                    ));
                }
            }
            RooFuncDef::CmsHistHorizontalMorph {
                x,
                bin_edges,
                hmorph,
                hpoints,
                templates,
                vmorphs,
                ..
            } => {
                if !is_real_arg(graph, x) {
                    return Err(format!(
                        "cms_hist_horizontal_morph '{fname}': unknown observable '{x}'"
                    ));
                }
                if !is_real_arg(graph, hmorph) {
                    return Err(format!(
                        "cms_hist_horizontal_morph '{fname}': unknown hmorph parameter '{hmorph}'"
                    ));
                }
                for m in vmorphs {
                    if !is_real_arg(graph, m) {
                        return Err(format!(
                            "cms_hist_horizontal_morph '{fname}': unknown vmorph parameter '{m}'"
                        ));
                    }
                }
                if !bin_edges.is_empty() {
                    validate_strictly_increasing(
                        bin_edges,
                        &format!("cms_hist_horizontal_morph '{fname}'.bin_edges"),
                    )?;
                }
                if hpoints.len() < 2 {
                    return Err(format!(
                        "cms_hist_horizontal_morph '{fname}': requires >= 2 hpoints (got {})",
                        hpoints.len()
                    ));
                }
                validate_strictly_increasing(
                    hpoints,
                    &format!("cms_hist_horizontal_morph '{fname}'.hpoints"),
                )?;
                if templates.len() != hpoints.len() {
                    return Err(format!(
                        "cms_hist_horizontal_morph '{fname}': templates length {} != hpoints length {}",
                        templates.len(),
                        hpoints.len()
                    ));
                }
            }
            RooFuncDef::Unsupported { .. } => {}
        }
    }
    for (fname, form) in &graph.formulas {
        for dep in &form.dependents {
            if !is_any_arg(graph, dep) {
                return Err(format!(
                    "formula '{fname}': references unknown dependent '{dep}'"
                ));
            }
        }
    }
    Ok(())
}

// =============================================================================
// 3. PDFs (`#[deny(clippy::wildcard_enum_match_arm)]`)
// =============================================================================

fn validate_pdfs(graph: &RooWorkspaceGraph) -> Result<(), String> {
    for (pname, pdef) in &graph.pdfs {
        validate_single_pdf(pname, pdef, graph)?;
    }
    Ok(())
}

#[deny(clippy::wildcard_enum_match_arm)]
fn validate_single_pdf(
    pname: &str,
    pdef: &RooPdfDef,
    graph: &RooWorkspaceGraph,
) -> Result<(), String> {
    let check_real = |field: &str, target: &str| -> Result<(), String> {
        if !is_real_arg(graph, target) {
            return Err(format!(
                "pdf '{pname}': field '{field}' references unknown variable/function '{target}'"
            ));
        }
        Ok(())
    };
    let check_pdf = |field: &str, target: &str| -> Result<(), String> {
        if !graph.pdfs.contains_key(target) {
            return Err(format!(
                "pdf '{pname}': field '{field}' references unknown pdf '{target}'"
            ));
        }
        Ok(())
    };

    match pdef {
        RooPdfDef::Gaussian { x, mean, sigma } | RooPdfDef::Landau { x, mean, sigma } => {
            check_real("x", x)?;
            check_real("mean", mean)?;
            check_real("sigma", sigma)?;
        }
        RooPdfDef::CrystalBall {
            x,
            mean,
            sigma,
            alpha,
            n,
        } => {
            check_real("x", x)?;
            check_real("mean", mean)?;
            check_real("sigma", sigma)?;
            check_real("alpha", alpha)?;
            check_real("n", n)?;
        }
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
            check_real("x", x)?;
            check_real("mean", mean)?;
            check_real("sigma", sigma)?;
            if let Some(sr) = sigma_r {
                check_real("sigma_r", sr)?;
            }
            check_real("alpha_l", alpha_l)?;
            check_real("n_l", n_l)?;
            check_real("alpha_r", alpha_r)?;
            check_real("n_r", n_r)?;
        }
        RooPdfDef::Voigtian {
            x,
            mean,
            width,
            sigma,
        } => {
            check_real("x", x)?;
            check_real("mean", mean)?;
            check_real("width", width)?;
            check_real("sigma", sigma)?;
        }
        RooPdfDef::BreitWigner { x, mean, width } => {
            check_real("x", x)?;
            check_real("mean", mean)?;
            check_real("width", width)?;
        }
        RooPdfDef::Argus { x, m0, c, p } => {
            check_real("x", x)?;
            check_real("m0", m0)?;
            check_real("c", c)?;
            check_real("p", p)?;
        }
        RooPdfDef::Exponential { x, lambda, .. } => {
            check_real("x", x)?;
            check_real("lambda", lambda)?;
        }
        RooPdfDef::SumExp { x, terms } => {
            check_real("x", x)?;
            if terms.is_empty() {
                return Err(format!("sum_exp pdf '{pname}': empty terms"));
            }
            for (c, l) in terms {
                check_real("terms.coeff", c)?;
                check_real("terms.lambda", l)?;
            }
        }
        RooPdfDef::PowerLaw { x, exponent } => {
            check_real("x", x)?;
            check_real("exponent", exponent)?;
        }
        RooPdfDef::Laurent { x, terms } => {
            check_real("x", x)?;
            if terms.is_empty() {
                return Err(format!("laurent pdf '{pname}': empty terms"));
            }
            for (c, p) in terms {
                check_real("terms.coeff", c)?;
                if !p.is_finite() {
                    return Err(format!("laurent pdf '{pname}': non-finite power {p}"));
                }
            }
        }
        RooPdfDef::Dijet { x, sqrt_s, params } => {
            check_real("x", x)?;
            if !sqrt_s.is_finite() || *sqrt_s <= 0.0 {
                return Err(format!("dijet pdf '{pname}': invalid sqrt_s {sqrt_s}"));
            }
            if params.is_empty() {
                return Err(format!("dijet pdf '{pname}': empty params"));
            }
            for p in params {
                check_real("params", p)?;
            }
        }
        RooPdfDef::Bernstein {
            x,
            coeffs,
            xmin,
            xmax,
            ..
        } => {
            check_real("x", x)?;
            if coeffs.is_empty() {
                return Err(format!("bernstein pdf '{pname}': empty coeffs"));
            }
            for c in coeffs {
                check_real("coeffs", c)?;
            }
            if let (Some(lo), Some(hi)) = (xmin, xmax) {
                if !lo.is_finite() || !hi.is_finite() || lo >= hi {
                    return Err(format!(
                        "bernstein pdf '{pname}': invalid [xmin, xmax] = [{lo}, {hi}]"
                    ));
                }
            }
        }
        RooPdfDef::Chebychev { x, coeffs } | RooPdfDef::Polynomial { x, coeffs, .. } => {
            check_real("x", x)?;
            for c in coeffs {
                check_real("coeffs", c)?;
            }
        }
        RooPdfDef::GenericPdf {
            formula,
            dependents,
        } => {
            if formula.trim().is_empty() {
                return Err(format!("generic pdf '{pname}': empty formula"));
            }
            for dep in dependents {
                if !is_any_arg(graph, dep) {
                    return Err(format!(
                        "generic pdf '{pname}': references unknown dependent '{dep}'"
                    ));
                }
            }
        }
        RooPdfDef::HistPdf {
            observables,
            data_hist,
            ..
        } => {
            for o in observables {
                if !is_any_arg(graph, o) {
                    return Err(format!(
                        "hist pdf '{pname}': references unknown observable '{o}'"
                    ));
                }
            }
            if !graph.data_hists.contains_key(data_hist) {
                return Err(format!(
                    "hist pdf '{pname}': references unknown data_hist '{data_hist}'"
                ));
            }
        }
        RooPdfDef::ParametricShapeBinPdf {
            pdf,
            observable,
            bin_edges,
        } => {
            check_pdf("pdf", pdf)?;
            check_real("observable", observable)?;
            validate_strictly_increasing(
                bin_edges,
                &format!("parametric_shape_bin pdf '{pname}'.bin_edges"),
            )?;
        }
        RooPdfDef::AddPdf {
            pdfs,
            coeffs,
            extended,
            ..
        } => {
            if pdfs.is_empty() {
                return Err(format!("add pdf '{pname}': empty pdf list"));
            }
            for p in pdfs {
                check_pdf("pdfs", p)?;
            }
            for c in coeffs {
                check_real("coeffs", c)?;
            }
            if *extended {
                if !coeffs.is_empty() && coeffs.len() != pdfs.len() {
                    return Err(format!(
                        "add pdf '{pname}': extended mode requires 0 or {} coeffs, got {}",
                        pdfs.len(),
                        coeffs.len()
                    ));
                }
            } else if pdfs.len() > 1
                && coeffs.len() + 1 != pdfs.len()
                && coeffs.len() != pdfs.len()
            {
                return Err(format!(
                    "add pdf '{pname}': fractional mode with {} pdfs requires {} (or {}) coeffs, got {}",
                    pdfs.len(),
                    pdfs.len() - 1,
                    pdfs.len(),
                    coeffs.len()
                ));
            }
        }
        RooPdfDef::ExtendPdf { pdf, norm, .. } => {
            check_pdf("pdf", pdf)?;
            check_real("norm", norm)?;
        }
        RooPdfDef::ProdPdf {
            pdfs,
            conditional_obs,
        } => {
            for p in pdfs {
                check_pdf("pdfs", p)?;
            }
            for (p, obs) in conditional_obs {
                if !pdfs.iter().any(|x| x == p) {
                    return Err(format!(
                        "prod pdf '{pname}': conditional_obs references factor '{p}' not in pdfs"
                    ));
                }
                for o in obs {
                    if !is_any_arg(graph, o) {
                        return Err(format!(
                            "prod pdf '{pname}': conditional_obs({p}) references unknown observable '{o}'"
                        ));
                    }
                }
            }
        }
        RooPdfDef::Simultaneous {
            index_cat,
            channel_pdfs,
        } => {
            if !graph.categories.contains_key(index_cat) {
                return Err(format!(
                    "simultaneous pdf '{pname}': references unknown index category '{index_cat}'"
                ));
            }
            let mut seen_ch = HashSet::with_capacity(channel_pdfs.len());
            for (ch, p) in channel_pdfs {
                if !seen_ch.insert(ch.as_str()) {
                    return Err(format!(
                        "simultaneous pdf '{pname}': duplicate channel '{ch}'"
                    ));
                }
                check_pdf(&format!("channels.{ch}"), p)?;
            }
        }
        RooPdfDef::MultiPdf {
            cat,
            pdfs,
            correction,
            per_pdf_corrections,
        } => {
            if !graph.categories.contains_key(cat) {
                return Err(format!(
                    "multi_pdf '{pname}': references unknown category '{cat}'"
                ));
            }
            if pdfs.is_empty() {
                return Err(format!("multi_pdf '{pname}': empty pdf list"));
            }
            if !correction.is_finite() {
                return Err(format!("multi_pdf '{pname}': non-finite correction"));
            }
            if !per_pdf_corrections.is_empty() && per_pdf_corrections.len() != pdfs.len() {
                return Err(format!(
                    "multi_pdf '{pname}': per_pdf_corrections length {} != pdfs length {}",
                    per_pdf_corrections.len(),
                    pdfs.len()
                ));
            }
            for p in pdfs {
                check_pdf("pdfs", p)?;
            }
        }
        RooPdfDef::BifurGauss {
            x,
            mean,
            sigma_l,
            sigma_r,
        } => {
            check_real("x", x)?;
            check_real("mean", mean)?;
            check_real("sigma_l", sigma_l)?;
            check_real("sigma_r", sigma_r)?;
        }
        RooPdfDef::Uniform { observables } => {
            if observables.is_empty() {
                return Err(format!("uniform pdf '{pname}': empty observables list"));
            }
            for obs in observables {
                check_real("observables", obs)?;
            }
        }
        RooPdfDef::Gamma { x, gamma, beta, mu } => {
            check_real("x", x)?;
            check_real("gamma", gamma)?;
            check_real("beta", beta)?;
            check_real("mu", mu)?;
        }
        RooPdfDef::Poisson { x, mean, .. } => {
            check_real("x", x)?;
            check_real("mean", mean)?;
        }
        RooPdfDef::ParametricHist {
            x,
            pars,
            bin_edges,
            morph_coeffs,
            ..
        } => {
            check_real("x", x)?;
            for p in pars {
                check_real("pars", p)?;
            }
            for m in morph_coeffs {
                check_real("morph_coeffs", m)?;
            }
            if !bin_edges.is_empty() {
                validate_strictly_increasing(
                    bin_edges,
                    &format!("parametric_hist '{pname}'.bin_edges"),
                )?;
            }
        }
        RooPdfDef::RealSumPdf { funcs, coeffs, .. } => {
            if funcs.is_empty() {
                return Err(format!("real_sum pdf '{pname}': empty funcs list"));
            }
            for f in funcs {
                check_real("funcs", f)?;
            }
            for c in coeffs {
                check_real("coeffs", c)?;
            }
        }
        RooPdfDef::FftConv {
            x,
            pdf1,
            pdf2,
            buffer_fraction,
            n_bins,
            shift1,
            shift2,
            cache_obs,
            ..
        } => {
            check_real("x", x)?;
            check_pdf("pdf1", pdf1)?;
            check_pdf("pdf2", pdf2)?;
            for co in cache_obs {
                check_real("cache_obs", co)?;
            }
            if !buffer_fraction.is_finite()
                || *buffer_fraction < 0.0
                || *buffer_fraction > crate::pdfs::MAX_BUFFER_FRACTION
            {
                return Err(format!(
                    "fft_conv pdf '{pname}': invalid buffer_fraction {buffer_fraction}"
                ));
            }
            if !shift1.is_finite() || !shift2.is_finite() {
                return Err(format!(
                    "fft_conv pdf '{pname}': non-finite shifts ({shift1}, {shift2})"
                ));
            }
            if let Some(nb) = n_bins {
                let _ = crate::pdfs::normalize_fft_bins(*nb)?;
            }
        }
        RooPdfDef::FastVerticalInterpHistPdf2D {
            x,
            y,
            coefs,
            funcs,
            smooth_region,
            inline_x_edges,
            inline_y_edges,
            inline_nominal,
            ..
        } => {
            check_real("x", x)?;
            check_real("y", y)?;
            for c in coefs {
                check_real("coefs", c)?;
            }
            if !smooth_region.is_finite() {
                return Err(format!(
                    "fast_vertical_interp_hist_2d '{pname}': non-finite smooth_region"
                ));
            }
            if !inline_nominal.is_empty() {
                validate_strictly_increasing(
                    inline_x_edges,
                    &format!("fast_vertical_interp_hist_2d '{pname}'.x_edges"),
                )?;
                validate_strictly_increasing(
                    inline_y_edges,
                    &format!("fast_vertical_interp_hist_2d '{pname}'.y_edges"),
                )?;
            } else {
                if funcs.len() != 2 * coefs.len() + 1 {
                    return Err(format!(
                        "fast_vertical_interp_hist_2d '{pname}': funcs length ({}) != 1 + 2 * coefs ({})",
                        funcs.len(),
                        2 * coefs.len() + 1
                    ));
                }
                for f in funcs {
                    check_pdf("funcs", f)?;
                }
            }
        }
        RooPdfDef::ModZ {
            x,
            a,
            b,
            c,
            m,
            w,
            bern_coeffs,
            ..
        } => {
            check_real("x", x)?;
            check_real("a", a)?;
            if let Some(bv) = b {
                check_real("b", bv)?;
            }
            if let Some(cv) = c {
                check_real("c", cv)?;
            }
            if let Some(mv) = m {
                check_real("m", mv)?;
            }
            if let Some(wv) = w {
                check_real("w", wv)?;
            }
            for bc in bern_coeffs {
                check_real("bern_coeffs", bc)?;
            }
        }
        RooPdfDef::SumTwoExp {
            x, a1, a2, f, m, ..
        } => {
            check_real("x", x)?;
            check_real("a1", a1)?;
            check_real("a2", a2)?;
            check_real("f", f)?;
            if let Some(mv) = m {
                check_real("m", mv)?;
            }
        }
        RooPdfDef::Lognormal { x, m0, k, .. } => {
            check_real("x", x)?;
            check_real("m0", m0)?;
            check_real("k", k)?;
        }
        RooPdfDef::Novosibirsk {
            x,
            peak,
            width,
            tail,
        } => {
            check_real("x", x)?;
            check_real("peak", peak)?;
            check_real("width", width)?;
            check_real("tail", tail)?;
        }
        RooPdfDef::Johnson {
            x,
            mu,
            lambda,
            gamma,
            delta,
            mass_threshold,
        } => {
            check_real("x", x)?;
            check_real("mu", mu)?;
            check_real("lambda", lambda)?;
            check_real("gamma", gamma)?;
            check_real("delta", delta)?;
            if let Some(thr) = mass_threshold {
                if !thr.is_finite() {
                    return Err(format!(
                        "johnson pdf '{pname}': non-finite mass_threshold {thr}"
                    ));
                }
            }
        }
        RooPdfDef::ExpPdf { x, a1, m, .. } => {
            check_real("x", x)?;
            check_real("a1", a1)?;
            if let Some(mv) = m {
                check_real("m", mv)?;
            }
        }
        RooPdfDef::PowerLawPdf {
            x, exponent, m, ..
        } => {
            check_real("x", x)?;
            check_real("exponent", exponent)?;
            if let Some(mv) = m {
                check_real("m", mv)?;
            }
        }
        RooPdfDef::FastVerticalInterpHistPdf {
            x,
            coefs,
            funcs,
            smooth_region,
            inline_edges,
            inline_nominal,
            ..
        } => {
            check_real("x", x)?;
            for c in coefs {
                check_real("coefs", c)?;
            }
            if !smooth_region.is_finite() {
                return Err(format!(
                    "fast_vertical_interp_hist '{pname}': non-finite smooth_region"
                ));
            }
            if !inline_nominal.is_empty() {
                validate_strictly_increasing(
                    inline_edges,
                    &format!("fast_vertical_interp_hist '{pname}'.edges"),
                )?;
                if inline_nominal.len() + 1 != inline_edges.len() {
                    return Err(format!(
                        "fast_vertical_interp_hist '{pname}': nominal length {} != n_bins {}",
                        inline_nominal.len(),
                        inline_edges.len().saturating_sub(1)
                    ));
                }
            } else {
                if funcs.len() != 2 * coefs.len() + 1 {
                    return Err(format!(
                        "fast_vertical_interp_hist '{pname}': funcs length ({}) != 1 + 2 * coefs ({})",
                        funcs.len(),
                        2 * coefs.len() + 1
                    ));
                }
                for f in funcs {
                    check_pdf("funcs", f)?;
                }
            }
        }
        RooPdfDef::VerticalInterpPdf {
            funcs,
            coefs,
            quadratic_region,
            pdf_floor,
            integral_floor,
            ..
        } => {
            for c in coefs {
                check_real("coefs", c)?;
            }
            if funcs.len() != 2 * coefs.len() + 1 {
                return Err(format!(
                    "vertical_interp '{pname}': funcs length ({}) != 1 + 2 * coefs ({})",
                    funcs.len(),
                    2 * coefs.len() + 1
                ));
            }
            for f in funcs {
                check_pdf("funcs", f)?;
            }
            if !quadratic_region.is_finite()
                || !pdf_floor.is_finite()
                || !integral_floor.is_finite()
            {
                return Err(format!(
                    "vertical_interp '{pname}': non-finite quadratic_region/floor"
                ));
            }
        }
        RooPdfDef::MultiVarGaussian {
            x,
            mu,
            cov,
            precision,
        } => {
            if x.is_empty() {
                return Err(format!("multivar_gaussian '{pname}': empty x vector"));
            }
            if x.len() != mu.len() {
                return Err(format!(
                    "multivar_gaussian '{pname}': x length {} != mu length {}",
                    x.len(),
                    mu.len()
                ));
            }
            for xi in x {
                check_real("x", xi)?;
            }
            for mi in mu {
                check_real("mu", mi)?;
            }
            let d2 = x.len() * x.len();
            if cov.is_empty() && precision.is_empty() {
                return Err(format!(
                    "multivar_gaussian '{pname}': requires non-empty 'cov' or 'precision' matrix"
                ));
            }
            if !cov.is_empty() && (cov.len() != d2 || cov.iter().any(|v| !v.is_finite())) {
                return Err(format!(
                    "multivar_gaussian '{pname}': cov must have {} finite entries (got {})",
                    d2,
                    cov.len()
                ));
            }
            if !precision.is_empty()
                && (precision.len() != d2 || precision.iter().any(|v| !v.is_finite()))
            {
                return Err(format!(
                    "multivar_gaussian '{pname}': precision must have {} finite entries (got {})",
                    d2,
                    precision.len()
                ));
            }
        }
        RooPdfDef::Unsupported { .. } => {}
    }
    Ok(())
}

// =============================================================================
// 4. Datasets, DataHists, ModelConfigs & DAG Acyclicity
// =============================================================================

fn validate_datasets(graph: &RooWorkspaceGraph) -> Result<(), String> {
    for (dname, ds) in &graph.datasets {
        if ds.observables.len() != ds.columns.len() {
            return Err(format!(
                "dataset '{dname}': observables count {} != columns count {}",
                ds.observables.len(),
                ds.columns.len()
            ));
        }
        for (obs, col) in ds.observables.iter().zip(ds.columns.iter()) {
            if !graph.variables.contains_key(obs) {
                return Err(format!(
                    "dataset '{dname}': references unknown observable variable '{obs}'"
                ));
            }
            if col.len() != ds.num_entries {
                return Err(format!(
                    "dataset '{dname}': column '{obs}' length {} != num_entries {}",
                    col.len(),
                    ds.num_entries
                ));
            }
        }
        for (cat, col) in &ds.cat_columns {
            let Some(cdef) = graph.categories.get(cat) else {
                return Err(format!(
                    "dataset '{dname}': references unknown category '{cat}'"
                ));
            };
            if col.len() != ds.num_entries {
                return Err(format!(
                    "dataset '{dname}': category column '{cat}' length {} != num_entries {}",
                    col.len(),
                    ds.num_entries
                ));
            }
            for (row_idx, &idx) in col.iter().enumerate() {
                if !cdef.states.iter().any(|(_, s_idx)| *s_idx == idx) {
                    return Err(format!(
                        "dataset '{dname}': category column '{cat}' entry {row_idx} has index {idx} not declared in category '{cat}'"
                    ));
                }
            }
        }
        if let Some(ref w) = ds.weights {
            if w.len() != ds.num_entries {
                return Err(format!(
                    "dataset '{dname}': weights length {} != num_entries {}",
                    w.len(),
                    ds.num_entries
                ));
            }
        }
    }
    Ok(())
}

fn validate_data_hists(graph: &RooWorkspaceGraph) -> Result<(), String> {
    for (hname, dh) in &graph.data_hists {
        if dh.observables.len() != dh.bin_edges.len() {
            return Err(format!(
                "data_hist '{hname}': observables count {} != bin_edges count {}",
                dh.observables.len(),
                dh.bin_edges.len()
            ));
        }
        let mut expected_bins: usize = 1;
        for (obs, edges) in dh.observables.iter().zip(dh.bin_edges.iter()) {
            if !graph.variables.contains_key(obs) && !graph.categories.contains_key(obs) {
                return Err(format!(
                    "data_hist '{hname}': references unknown observable '{obs}'"
                ));
            }
            validate_strictly_increasing(edges, &format!("data_hist '{hname}' edges({obs})"))?;
            if let Some(v) = graph.variables.get(obs) {
                if v.min.is_finite()
                    && v.max.is_finite()
                    && v.min > UNBOUNDED_MIN * 0.5
                    && v.max < UNBOUNDED_MAX * 0.5
                {
                    let tol = 1e-9 * (v.max - v.min).abs().max(1.0);
                    let lo = edges[0];
                    let hi = *edges.last().unwrap_or(&lo);
                    if lo < v.min - tol || hi > v.max + tol {
                        return Err(format!(
                            "data_hist '{hname}': bin edges [{lo}, {hi}] for observable '{obs}' fall outside declared range [{}, {}]",
                            v.min, v.max
                        ));
                    }
                }
            }
            expected_bins = expected_bins
                .checked_mul(edges.len().saturating_sub(1))
                .ok_or_else(|| format!("data_hist '{hname}': bin count overflow"))?;
        }
        if dh.weights.len() != expected_bins {
            return Err(format!(
                "data_hist '{hname}': weights length {} != expected bin count {expected_bins}",
                dh.weights.len()
            ));
        }
        if dh.sumw2.len() != expected_bins {
            return Err(format!(
                "data_hist '{hname}': sumw2 length {} != expected bin count {expected_bins}",
                dh.sumw2.len()
            ));
        }
    }
    Ok(())
}

fn validate_model_configs_and_discrete(graph: &RooWorkspaceGraph) -> Result<(), String> {
    for mc in &graph.model_configs {
        if let Some(ref p) = mc.pdf {
            if !graph.pdfs.contains_key(p) {
                return Err(format!(
                    "ModelConfig '{}': references unknown pdf '{p}'",
                    mc.name
                ));
            }
        }
        for obs in &mc.observables {
            if !is_any_arg(graph, obs) {
                return Err(format!(
                    "ModelConfig '{}': references unknown observable '{obs}'",
                    mc.name
                ));
            }
        }
        for poi in &mc.pois {
            if !is_any_arg(graph, poi) {
                return Err(format!(
                    "ModelConfig '{}': references unknown POI '{poi}'",
                    mc.name
                ));
            }
        }
        for nuis in &mc.nuisances {
            if !is_any_arg(graph, nuis) {
                return Err(format!(
                    "ModelConfig '{}': references unknown nuisance '{nuis}'",
                    mc.name
                ));
            }
        }
        for gobs in &mc.global_observables {
            if !is_any_arg(graph, gobs) {
                return Err(format!(
                    "ModelConfig '{}': references unknown global observable '{gobs}'",
                    mc.name
                ));
            }
        }
    }
    for dp in &graph.discrete_params {
        if !graph.categories.contains_key(dp) && !graph.variables.contains_key(dp) {
            return Err(format!(
                "discrete_params references unknown category/variable '{dp}'"
            ));
        }
    }
    Ok(())
}

pub(super) fn reachable_pdfs(
    root: &str,
    pdfs: &BTreeMap<String, RooPdfDef>,
) -> HashSet<String> {
    let mut visited = HashSet::new();
    let mut stack = vec![root.to_string()];
    while let Some(cur) = stack.pop() {
        if !visited.insert(cur.clone()) {
            continue;
        }
        if let Some(pdef) = pdfs.get(&cur) {
            for child in pdf_children(pdef) {
                stack.push(child.to_string());
            }
        }
    }
    visited
}

fn check_pdf_dag_acyclic(pdfs: &BTreeMap<String, RooPdfDef>) -> Result<(), String> {
    // 0 = unvisited, 1 = visiting (on stack), 2 = done
    let mut state: HashMap<&str, u8> = HashMap::with_capacity(pdfs.len());
    fn dfs<'a>(
        node: &'a str,
        pdfs: &'a BTreeMap<String, RooPdfDef>,
        state: &mut HashMap<&'a str, u8>,
        path: &mut Vec<&'a str>,
    ) -> Result<(), String> {
        state.insert(node, 1);
        path.push(node);
        if let Some(pdef) = pdfs.get(node) {
            for child in pdf_children(pdef) {
                match state.get(child).copied().unwrap_or(0) {
                    1 => {
                        return Err(format!(
                            "cycle detected in PDF DAG: {} -> {child}",
                            path.join(" -> ")
                        ));
                    }
                    0 => dfs(child, pdfs, state, path)?,
                    _ => {}
                }
            }
        }
        path.pop();
        state.insert(node, 2);
        Ok(())
    }

    let mut path = Vec::new();
    for name in pdfs.keys() {
        if state.get(name.as_str()).copied().unwrap_or(0) == 0 {
            dfs(name.as_str(), pdfs, &mut state, &mut path)?;
        }
    }
    Ok(())
}
