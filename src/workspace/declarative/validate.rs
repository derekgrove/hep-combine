//! Reference, domain, and DAG acyclicity validation for [`RooWorkspaceGraph`].
//!
//! Broken into focused per-concern validators with `#[deny(clippy::wildcard_enum_match_arm)]`
//! on every `RooPdfDef` and `RooFuncDef` match (`ARCH-08`, `PAR-14`).

use std::collections::{BTreeMap, HashMap, HashSet};
use std::fmt;

use crate::workspace::graph::{RooBinning, RooFuncDef, RooPdfDef, RooWorkspaceGraph};

use super::node_args::{func_args, pdf_args, pdf_children, ArgKind, NodeArg};
use super::schema::FuncKind;
use super::{has_state_index, is_bounded, validate_strictly_increasing};

/// Validate all internal variable, category, function, PDF, dataset, `RooDataHist`,
/// `ModelConfig`, and DAG acyclicity invariants of a [`RooWorkspaceGraph`].
pub fn validate_workspace(graph: &RooWorkspaceGraph) -> Result<(), String> {
    validate_variables(graph)?;
    validate_categories(graph)?;
    validate_functions_and_formulas(graph)?;
    validate_pdfs(graph)?;
    check_nesting(graph)?;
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
                    validate_strictly_increasing(edges, format_args!("variable '{vname}'.bins"))?;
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

fn is_known(graph: &RooWorkspaceGraph, arg: &NodeArg) -> bool {
    match arg.kind {
        ArgKind::Real => is_real_arg(graph, arg.name),
        ArgKind::RealOrCategory => is_any_arg(graph, arg.name),
        ArgKind::Pdf => graph.pdfs.contains_key(arg.name),
    }
}

/// Bin edges of a node that may also take its binning from elsewhere (empty list).
fn validate_optional_edges(edges: &[f64], field: fmt::Arguments<'_>) -> Result<(), String> {
    if edges.is_empty() {
        return Ok(());
    }
    validate_strictly_increasing(edges, field)
}

fn validate_functions_and_formulas(graph: &RooWorkspaceGraph) -> Result<(), String> {
    for (fname, fdef) in &graph.functions {
        let node = match fdef {
            RooFuncDef::Const(_)
            | RooFuncDef::Product(_)
            | RooFuncDef::Addition(_)
            | RooFuncDef::RecursiveFraction(_) => "function",
            RooFuncDef::LinearVar { .. } => "linear function",
            _ => FuncKind::of_def(fdef).spec().toml_kind,
        };
        if let Some(arg) = func_args(fdef).iter().find(|arg| !is_known(graph, arg)) {
            return Err(format!("{node} '{fname}': {} '{}'", arg.label, arg.name));
        }
        validate_function_values(node, fname, fdef, graph)?;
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

/// Everything but the references to variables and functions; `node` is how error texts name the kind.
#[deny(clippy::wildcard_enum_match_arm)]
fn validate_function_values(
    node: &str,
    fname: &str,
    fdef: &RooFuncDef,
    graph: &RooWorkspaceGraph,
) -> Result<(), String> {
    match fdef {
        RooFuncDef::Const(v) => {
            if !v.is_finite() {
                return Err(format!("{node} '{fname}': non-finite Const({v})"));
            }
        }
        RooFuncDef::Formula { expression, .. } => {
            if expression.trim().is_empty() {
                return Err(format!("{node} '{fname}': empty expression"));
            }
        }
        RooFuncDef::ProcessNormalization {
            nominal,
            sym_log_kappas,
            asym_log_kappas,
            ..
        } => {
            if !nominal.is_finite() {
                return Err(format!("{node} '{fname}': non-finite nominal"));
            }
            if sym_log_kappas.iter().any(|(_, lk)| !lk.is_finite()) {
                return Err(format!("{node} '{fname}': non-finite log_kappa"));
            }
            if asym_log_kappas
                .iter()
                .any(|(_, lo, hi)| !lo.is_finite() || !hi.is_finite())
            {
                return Err(format!("{node} '{fname}': non-finite asym log_kappa"));
            }
        }
        RooFuncDef::Spline1D { xs, ys, .. } => {
            if xs.len() != ys.len() || xs.len() < 2 {
                return Err(format!(
                    "{node} '{fname}': need matching knot arrays with >= 2 points (got {} and {})",
                    xs.len(),
                    ys.len()
                ));
            }
            if xs.iter().chain(ys).any(|v| !v.is_finite()) {
                return Err(format!("{node} '{fname}': non-finite knot value"));
            }
        }
        RooFuncDef::HistFunc { data_hist, .. } => {
            if !data_hist.is_empty() && !graph.data_hists.contains_key(data_hist) {
                return Err(format!("{node} '{fname}': unknown data_hist '{data_hist}'"));
            }
        }
        RooFuncDef::CmsHistSum {
            bin_edges,
            n_procs,
            n_morphs,
            process_fields,
            vmorph_fields,
            ..
        } => {
            validate_optional_edges(bin_edges, format_args!("{node} '{fname}'.bin_edges"))?;
            if !process_fields.is_empty() && process_fields.len() != *n_procs {
                return Err(format!(
                    "{node} '{fname}': process_fields length {} != n_procs {}",
                    process_fields.len(),
                    n_procs
                ));
            }
            if !vmorph_fields.is_empty() && vmorph_fields.len() != n_procs * n_morphs {
                return Err(format!(
                    "{node} '{fname}': vmorph_fields length {} != n_procs * n_morphs ({})",
                    vmorph_fields.len(),
                    n_procs * n_morphs
                ));
            }
        }
        RooFuncDef::CmsHistHorizontalMorph {
            bin_edges,
            hpoints,
            templates,
            ..
        } => {
            validate_optional_edges(bin_edges, format_args!("{node} '{fname}'.bin_edges"))?;
            if hpoints.len() < 2 {
                return Err(format!(
                    "{node} '{fname}': requires >= 2 hpoints (got {})",
                    hpoints.len()
                ));
            }
            validate_strictly_increasing(hpoints, format_args!("{node} '{fname}'.hpoints"))?;
            if templates.len() != hpoints.len() {
                return Err(format!(
                    "{node} '{fname}': templates length {} != hpoints length {}",
                    templates.len(),
                    hpoints.len()
                ));
            }
        }
        RooFuncDef::Product(_)
        | RooFuncDef::Addition(_)
        | RooFuncDef::RecursiveFraction(_)
        | RooFuncDef::LinearVar { .. }
        | RooFuncDef::AsymPow { .. }
        | RooFuncDef::CmsHistFunc { .. }
        | RooFuncDef::CmsHistFuncWrapper { .. }
        | RooFuncDef::CmsHistErrorPropagator { .. }
        | RooFuncDef::Unsupported { .. } => {}
    }
    Ok(())
}

// =============================================================================
// 3. PDFs (`#[deny(clippy::wildcard_enum_match_arm)]`)
// =============================================================================

fn validate_pdfs(graph: &RooWorkspaceGraph) -> Result<(), String> {
    for (pname, pdef) in &graph.pdfs {
        validate_pdf_args(pname, pdef, graph)?;
        validate_pdf_values(pname, pdef, graph)?;
    }
    Ok(())
}

fn validate_pdf_args(
    pname: &str,
    pdef: &RooPdfDef,
    graph: &RooWorkspaceGraph,
) -> Result<(), String> {
    // Templates given in the node itself are used instead of the PDFs in `funcs`.
    let has_inline_templates = matches!(
        pdef,
        RooPdfDef::FastVerticalInterpHistPdf { inline_nominal, .. }
        | RooPdfDef::FastVerticalInterpHistPdf2D { inline_nominal, .. }
            if !inline_nominal.is_empty()
    );
    for arg in pdf_args(pdef) {
        let is_unused = has_inline_templates && arg.kind == ArgKind::Pdf;
        if is_unused || is_known(graph, &arg) {
            continue;
        }
        let NodeArg { label, name, kind } = arg;
        return Err(match kind {
            ArgKind::Real => format!(
                "pdf '{pname}': field '{label}' references unknown variable/function '{name}'"
            ),
            ArgKind::Pdf => {
                format!("pdf '{pname}': field '{label}' references unknown pdf '{name}'")
            }
            ArgKind::RealOrCategory if matches!(pdef, RooPdfDef::HistPdf { .. }) => {
                format!("hist pdf '{pname}': references unknown observable '{name}'")
            }
            ArgKind::RealOrCategory => {
                format!("generic pdf '{pname}': references unknown dependent '{name}'")
            }
        });
    }
    Ok(())
}

/// Vertical morphing takes the nominal template and an up/down pair per coefficient.
fn check_template_count(
    node: &str,
    pname: &str,
    funcs: &[String],
    coefs: &[String],
) -> Result<(), String> {
    let expected = 2 * coefs.len() + 1;
    if funcs.len() != expected {
        return Err(format!(
            "{node} '{pname}': funcs length ({}) != 1 + 2 * coefs ({expected})",
            funcs.len()
        ));
    }
    Ok(())
}

/// Everything but the references checked by [`validate_pdf_args`].
#[deny(clippy::wildcard_enum_match_arm)]
fn validate_pdf_values(
    pname: &str,
    pdef: &RooPdfDef,
    graph: &RooWorkspaceGraph,
) -> Result<(), String> {
    match pdef {
        RooPdfDef::SumExp { terms, .. } => {
            if terms.is_empty() {
                return Err(format!("sum_exp pdf '{pname}': empty terms"));
            }
        }
        RooPdfDef::Laurent { terms, .. } => {
            if terms.is_empty() {
                return Err(format!("laurent pdf '{pname}': empty terms"));
            }
            if let Some((_, p)) = terms.iter().find(|(_, p)| !p.is_finite()) {
                return Err(format!("laurent pdf '{pname}': non-finite power {p}"));
            }
        }
        RooPdfDef::Dijet { sqrt_s, params, .. } => {
            if !sqrt_s.is_finite() || *sqrt_s <= 0.0 {
                return Err(format!("dijet pdf '{pname}': invalid sqrt_s {sqrt_s}"));
            }
            if params.is_empty() {
                return Err(format!("dijet pdf '{pname}': empty params"));
            }
        }
        RooPdfDef::Bernstein {
            coeffs, xmin, xmax, ..
        } => {
            if coeffs.is_empty() {
                return Err(format!("bernstein pdf '{pname}': empty coeffs"));
            }
            if let (Some(lo), Some(hi)) = (xmin, xmax) {
                if !lo.is_finite() || !hi.is_finite() || lo >= hi {
                    return Err(format!(
                        "bernstein pdf '{pname}': invalid [xmin, xmax] = [{lo}, {hi}]"
                    ));
                }
            }
        }
        RooPdfDef::GenericPdf { formula, .. } => {
            if formula.trim().is_empty() {
                return Err(format!("generic pdf '{pname}': empty formula"));
            }
        }
        RooPdfDef::HistPdf { data_hist, .. } => {
            if !graph.data_hists.contains_key(data_hist) {
                return Err(format!(
                    "hist pdf '{pname}': references unknown data_hist '{data_hist}'"
                ));
            }
        }
        RooPdfDef::ParametricShapeBinPdf { bin_edges, .. } => {
            validate_strictly_increasing(
                bin_edges,
                format_args!("parametric_shape_bin pdf '{pname}'.bin_edges"),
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
            if *extended {
                if !coeffs.is_empty() && coeffs.len() != pdfs.len() {
                    return Err(format!(
                        "add pdf '{pname}': extended mode requires 0 or {} coeffs, got {}",
                        pdfs.len(),
                        coeffs.len()
                    ));
                }
            } else if pdfs.len() > 1 && coeffs.len() + 1 != pdfs.len() && coeffs.len() != pdfs.len()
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
        RooPdfDef::ProdPdf {
            pdfs,
            conditional_obs,
        } => {
            for (p, obs) in conditional_obs {
                if !pdfs.contains(p) {
                    return Err(format!(
                        "prod pdf '{pname}': conditional_obs references factor '{p}' not in pdfs"
                    ));
                }
                if let Some(o) = obs.iter().find(|o| !is_any_arg(graph, o)) {
                    return Err(format!(
                        "prod pdf '{pname}': conditional_obs({p}) references unknown observable '{o}'"
                    ));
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
                if !graph.pdfs.contains_key(p) {
                    return Err(format!(
                        "pdf '{pname}': field 'channels.{ch}' references unknown pdf '{p}'"
                    ));
                }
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
        }
        RooPdfDef::Uniform { observables } => {
            if observables.is_empty() {
                return Err(format!("uniform pdf '{pname}': empty observables list"));
            }
        }
        RooPdfDef::ParametricHist { bin_edges, .. } => {
            validate_optional_edges(
                bin_edges,
                format_args!("parametric_hist '{pname}'.bin_edges"),
            )?;
        }
        RooPdfDef::RealSumPdf { funcs, .. } => {
            if funcs.is_empty() {
                return Err(format!("real_sum pdf '{pname}': empty funcs list"));
            }
        }
        RooPdfDef::FftConv {
            buffer_fraction,
            n_bins,
            shift1,
            shift2,
            ..
        } => {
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
            coefs,
            funcs,
            smooth_region,
            inline_x_edges,
            inline_y_edges,
            inline_nominal,
            ..
        } => {
            let node = "fast_vertical_interp_hist_2d";
            if !smooth_region.is_finite() {
                return Err(format!("{node} '{pname}': non-finite smooth_region"));
            }
            if inline_nominal.is_empty() {
                check_template_count(node, pname, funcs, coefs)?;
            } else {
                validate_strictly_increasing(
                    inline_x_edges,
                    format_args!("{node} '{pname}'.x_edges"),
                )?;
                validate_strictly_increasing(
                    inline_y_edges,
                    format_args!("{node} '{pname}'.y_edges"),
                )?;
            }
        }
        RooPdfDef::FastVerticalInterpHistPdf {
            coefs,
            funcs,
            smooth_region,
            inline_edges,
            inline_nominal,
            ..
        } => {
            let node = "fast_vertical_interp_hist";
            if !smooth_region.is_finite() {
                return Err(format!("{node} '{pname}': non-finite smooth_region"));
            }
            if inline_nominal.is_empty() {
                check_template_count(node, pname, funcs, coefs)?;
            } else {
                validate_strictly_increasing(inline_edges, format_args!("{node} '{pname}'.edges"))?;
                if inline_nominal.len() + 1 != inline_edges.len() {
                    return Err(format!(
                        "{node} '{pname}': nominal length {} != n_bins {}",
                        inline_nominal.len(),
                        inline_edges.len().saturating_sub(1)
                    ));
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
            check_template_count("vertical_interp", pname, funcs, coefs)?;
            if !quadratic_region.is_finite()
                || !pdf_floor.is_finite()
                || !integral_floor.is_finite()
            {
                return Err(format!(
                    "vertical_interp '{pname}': non-finite quadratic_region/floor"
                ));
            }
        }
        RooPdfDef::Johnson { mass_threshold, .. } => {
            if let Some(thr) = mass_threshold.filter(|thr| !thr.is_finite()) {
                return Err(format!(
                    "johnson pdf '{pname}': non-finite mass_threshold {thr}"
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
            if cov.is_empty() && precision.is_empty() {
                return Err(format!(
                    "multivar_gaussian '{pname}': requires non-empty 'cov' or 'precision' matrix"
                ));
            }
            let d2 = x.len() * x.len();
            for (label, matrix) in [("cov", cov), ("precision", precision)] {
                if !matrix.is_empty()
                    && (matrix.len() != d2 || matrix.iter().any(|v| !v.is_finite()))
                {
                    return Err(format!(
                        "multivar_gaussian '{pname}': {label} must have {d2} finite entries (got {})",
                        matrix.len()
                    ));
                }
            }
        }
        RooPdfDef::Gaussian { .. }
        | RooPdfDef::Landau { .. }
        | RooPdfDef::CrystalBall { .. }
        | RooPdfDef::DoubleCrystalBall { .. }
        | RooPdfDef::Voigtian { .. }
        | RooPdfDef::BreitWigner { .. }
        | RooPdfDef::Argus { .. }
        | RooPdfDef::Exponential { .. }
        | RooPdfDef::PowerLaw { .. }
        | RooPdfDef::Chebychev { .. }
        | RooPdfDef::Polynomial { .. }
        | RooPdfDef::ExtendPdf { .. }
        | RooPdfDef::BifurGauss { .. }
        | RooPdfDef::Gamma { .. }
        | RooPdfDef::Poisson { .. }
        | RooPdfDef::ModZ { .. }
        | RooPdfDef::SumTwoExp { .. }
        | RooPdfDef::Lognormal { .. }
        | RooPdfDef::Novosibirsk { .. }
        | RooPdfDef::ExpPdf { .. }
        | RooPdfDef::PowerLawPdf { .. }
        | RooPdfDef::Unsupported { .. } => {}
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
                if !has_state_index(&cdef.states, idx) {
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
        let unknown = dh.observables.iter().find(|obs| {
            !graph.variables.contains_key(*obs) && !graph.categories.contains_key(*obs)
        });
        if let Some(obs) = unknown {
            return Err(format!(
                "data_hist '{hname}': references unknown observable '{obs}'"
            ));
        }
        let expected_bins = checked_bin_count(hname, &dh.observables, &dh.bin_edges, graph)?;
        for (field, values) in [("weights", &dh.weights), ("sumw2", &dh.sumw2)] {
            if values.len() != expected_bins {
                return Err(format!(
                    "data_hist '{hname}': {field} length {} != expected bin count {expected_bins}",
                    values.len()
                ));
            }
        }
    }
    Ok(())
}

/// The number of bins of a histogram, after a check that its edges increase and stay inside the
/// declared ranges of the observables.
pub(super) fn checked_bin_count(
    hname: &str,
    observables: &[String],
    bin_edges: &[Vec<f64>],
    graph: &RooWorkspaceGraph,
) -> Result<usize, String> {
    let mut n_bins: usize = 1;
    for (obs, edges) in observables.iter().zip(bin_edges) {
        validate_strictly_increasing(edges, format_args!("data_hist '{hname}' edges({obs})"))?;
        let declared = graph.variables.get(obs);
        if let Some(v) =
            declared.filter(|v| v.min.is_finite() && v.max.is_finite() && is_bounded(v.min, v.max))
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
        n_bins = n_bins
            .checked_mul(edges.len().saturating_sub(1))
            .ok_or_else(|| format!("data_hist '{hname}': bin count overflow"))?;
    }
    Ok(n_bins)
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
        for (role, names) in [
            ("observable", &mc.observables),
            ("POI", &mc.pois),
            ("nuisance", &mc.nuisances),
            ("global observable", &mc.global_observables),
        ] {
            if let Some(name) = names.iter().find(|name| !is_any_arg(graph, name)) {
                return Err(format!(
                    "ModelConfig '{}': references unknown {role} '{name}'",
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

pub(super) fn reachable_pdfs(root: &str, pdfs: &BTreeMap<String, RooPdfDef>) -> HashSet<String> {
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

/// How deeply PDFs and functions may be nested. The code that compiles them follows them by recursion.
const MAX_NESTING: usize = 1000;

fn check_nesting(graph: &RooWorkspaceGraph) -> Result<(), String> {
    let children = |name: &'_ str| graph.pdfs.get(name).map(pdf_children).unwrap_or_default();
    let mut pdfs = NestingCheck::new(true, &children);
    for name in graph.pdfs.keys() {
        pdfs.depth_of(name)?;
    }
    let children = |name: &'_ str| match (graph.functions.get(name), graph.formulas.get(name)) {
        (Some(function), _) => func_args(function).iter().map(|arg| arg.name).collect(),
        (None, Some(formula)) => formula.dependents.iter().map(String::as_str).collect(),
        (None, None) => Vec::new(),
    };
    let mut functions = NestingCheck::new(false, &children);
    for name in graph.functions.keys().chain(graph.formulas.keys()) {
        functions.depth_of(name)?;
    }
    Ok(())
}

/// Follows the references of PDFs or functions depth first.
struct NestingCheck<'a> {
    /// Cycles of functions are left to the compiler, which ignores those that nothing uses.
    is_pdf: bool,
    children: &'a dyn Fn(&'a str) -> Vec<&'a str>,
    /// The number of nodes in the longest chain that starts at each node.
    depths: HashMap<&'a str, usize>,
    /// The chain of nodes that led to the current one.
    path: Vec<&'a str>,
}

impl<'a> NestingCheck<'a> {
    fn new(is_pdf: bool, children: &'a dyn Fn(&'a str) -> Vec<&'a str>) -> Self {
        Self {
            is_pdf,
            children,
            depths: HashMap::new(),
            path: Vec::new(),
        }
    }

    fn depth_of(&mut self, node: &'a str) -> Result<usize, String> {
        if let Some(&depth) = self.depths.get(node) {
            return Ok(depth);
        }
        if self.path.contains(&node) {
            if self.is_pdf {
                let path = self.path.join(" -> ");
                return Err(format!("cycle detected in PDF DAG: {path} -> {node}"));
            }
            return Ok(0);
        }
        let mut depth = 1;
        self.path.push(node);
        if self.path.len() <= MAX_NESTING {
            for child in (self.children)(node) {
                depth = depth.max(1 + self.depth_of(child)?);
            }
        }
        self.path.pop();
        if self.path.len() + depth > MAX_NESTING {
            let kind = if self.is_pdf { "pdf" } else { "function" };
            return Err(format!(
                "{kind} '{node}' is nested too deeply (more than {MAX_NESTING} levels)"
            ));
        }
        self.depths.insert(node, depth);
        Ok(depth)
    }
}
