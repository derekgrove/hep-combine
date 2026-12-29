//! Human-readable terminal inspector (`summarize_workspace`) driven by [`super::schema`].
//!
//! Preserves `WS-21` (rendering both PDFs and functions inside the DAG tree) and enforces
//! `#[deny(clippy::wildcard_enum_match_arm)]` on both `RooPdfDef` and `RooFuncDef` descriptions.

use std::collections::{BTreeMap, HashSet};
use std::fmt::Write as _;

use crate::workspace::graph::{RooBinning, RooFuncDef, RooPdfDef, RooWorkspaceGraph};

use super::schema::{pdf_children, FuncKind, PdfKind};
use super::{UNBOUNDED_MAX, UNBOUNDED_MIN};

/// Render a clean, multi-section terminal summary of a [`RooWorkspaceGraph`]:
/// workspace header, `ModelConfig` metadata, formatted variable table, categories,
/// functions/formulas, PDF DAG overview, `RooMultiPdf` families & penalties,
/// datasets / `RooDataHist` event counts, and prominently flagged `Unsupported` C++ classes.
pub fn summarize_workspace(graph: &RooWorkspaceGraph) -> String {
    let mut out = String::new();

    write_header(graph, &mut out);
    write_model_configs(graph, &mut out);
    write_variables(graph, &mut out);
    write_categories(graph, &mut out);
    write_functions(graph, &mut out);
    write_pdf_dag(graph, &mut out);
    write_multipdf_families(graph, &mut out);
    write_datasets(graph, &mut out);
    write_unsupported_warnings(graph, &mut out);

    out
}

fn write_header(graph: &RooWorkspaceGraph, out: &mut String) {
    if graph.title.is_empty() {
        let _ = writeln!(out, "=== RooWorkspace '{}' ===", graph.name);
    } else {
        let _ = writeln!(
            out,
            "=== RooWorkspace '{}' ({}) ===",
            graph.name, graph.title
        );
    }
    let _ = writeln!(
        out,
        "Counts: {} variables | {} categories | {} functions | {} PDFs | {} datasets | {} data_hists | {} model_configs",
        graph.variables.len(),
        graph.categories.len(),
        graph.functions.len(),
        graph.pdfs.len(),
        graph.datasets.len(),
        graph.data_hists.len(),
        graph.model_configs.len()
    );
}

fn write_model_configs(graph: &RooWorkspaceGraph, out: &mut String) {
    if graph.model_configs.is_empty() && graph.discrete_params.is_empty() {
        return;
    }
    let _ = writeln!(out, "\n[ModelConfig]");
    for mc in &graph.model_configs {
        let _ = writeln!(
            out,
            "  {} (pdf: {})",
            mc.name,
            mc.pdf.as_deref().unwrap_or("<none>")
        );
        let _ = writeln!(out, "    POIs               : {}", fmt_list(&mc.pois));
        let _ = writeln!(
            out,
            "    Observables        : {}",
            fmt_list(&mc.observables)
        );
        let _ = writeln!(out, "    Nuisances          : {}", fmt_list(&mc.nuisances));
        let _ = writeln!(
            out,
            "    Global observables : {}",
            fmt_list(&mc.global_observables)
        );
    }
    if !graph.discrete_params.is_empty() {
        let _ = writeln!(
            out,
            "  Discrete parameters  : {}",
            fmt_list(&graph.discrete_params)
        );
    }
}

fn write_variables(graph: &RooWorkspaceGraph, out: &mut String) {
    if graph.variables.is_empty() {
        return;
    }
    let _ = writeln!(out, "\n[Variables] ({})", graph.variables.len());
    let name_w = graph
        .variables
        .keys()
        .map(String::len)
        .max()
        .unwrap_or(4)
        .clamp(4, 36);
    let _ = writeln!(
        out,
        "  {:<name_w$}  {:>12}  {:>25}  {:>6}  Binning",
        "Name", "Value", "Range", "State"
    );
    let _ = writeln!(
        out,
        "  {:-<name_w$}  {:-<12}  {:-<25}  {:-<6}  {:-<16}",
        "", "", "", "", ""
    );
    for v in graph.variables.values() {
        let range = if v.min <= UNBOUNDED_MIN * 0.5 && v.max >= UNBOUNDED_MAX * 0.5 {
            "(-inf, +inf)".to_string()
        } else {
            format!("[{}, {}]", fmt_compact(v.min), fmt_compact(v.max))
        };
        let state = if v.constant { "const" } else { "float" };
        let binning = match &v.bins {
            Some(RooBinning::Uniform { nbins, lo, hi }) => {
                format!(
                    "uniform({nbins}, [{}, {}])",
                    fmt_compact(*lo),
                    fmt_compact(*hi)
                )
            }
            Some(RooBinning::Variable { edges }) => {
                format!("variable({} bins)", edges.len().saturating_sub(1))
            }
            Some(RooBinning::Unsupported(cls)) => {
                format!("unsupported({cls})")
            }
            None => "-".to_string(),
        };
        let _ = writeln!(
            out,
            "  {:<name_w$}  {:>12}  {:>25}  {:>6}  {}",
            v.name,
            fmt_compact(v.value),
            range,
            state,
            binning
        );
    }
}

fn write_categories(graph: &RooWorkspaceGraph, out: &mut String) {
    if graph.categories.is_empty() {
        return;
    }
    let _ = writeln!(out, "\n[Categories] ({})", graph.categories.len());
    for c in graph.categories.values() {
        let states: Vec<String> = c
            .states
            .iter()
            .map(|(lbl, idx)| format!("{lbl}={idx}"))
            .collect();
        let _ = writeln!(
            out,
            "  {} (active={}): [{}]",
            c.name,
            c.index,
            states.join(", ")
        );
    }
}

fn write_functions(graph: &RooWorkspaceGraph, out: &mut String) {
    if graph.functions.is_empty() {
        return;
    }
    let _ = writeln!(out, "\n[Functions] ({})", graph.functions.len());
    for (fname, fdef) in &graph.functions {
        let _ = writeln!(out, "  {fname}: {}", describe_func(fdef));
    }
}

fn write_pdf_dag(graph: &RooWorkspaceGraph, out: &mut String) {
    if graph.pdfs.is_empty() {
        return;
    }
    let _ = writeln!(out, "\n[PDF DAG] ({})", graph.pdfs.len());
    let mut rendered = HashSet::new();
    for mc in &graph.model_configs {
        if let Some(ref root_pdf) = mc.pdf {
            if graph.pdfs.contains_key(root_pdf) {
                let _ = writeln!(out, "  Root ({}):", mc.name);
                write_pdf_tree(
                    root_pdf,
                    &graph.pdfs,
                    &graph.functions,
                    2,
                    &mut rendered,
                    out,
                );
            }
        }
    }
    let unrendered: Vec<&String> = graph
        .pdfs
        .keys()
        .filter(|k| !rendered.contains(k.as_str()))
        .collect();
    if !unrendered.is_empty() {
        if !rendered.is_empty() {
            let _ = writeln!(out, "  Other PDFs:");
        }
        for pname in unrendered {
            if let Some(pdef) = graph.pdfs.get(pname) {
                let _ = writeln!(out, "  - {pname}: {}", describe_pdf(pdef));
            }
        }
    }
}

fn write_multipdf_families(graph: &RooWorkspaceGraph, out: &mut String) {
    let multipdfs: Vec<(&String, &RooPdfDef)> = graph
        .pdfs
        .iter()
        .filter(|(_, p)| matches!(p, RooPdfDef::MultiPdf { .. }))
        .collect();
    if multipdfs.is_empty() {
        return;
    }
    let _ = writeln!(out, "\n[RooMultiPdf Families] ({})", multipdfs.len());
    for (mname, pdef) in multipdfs {
        if let RooPdfDef::MultiPdf {
            cat,
            pdfs,
            correction,
            per_pdf_corrections,
        } = pdef
        {
            let _ = writeln!(
                out,
                "  {mname} (cat={cat}, cFactor={correction}, {} PDFs):",
                pdfs.len()
            );
            for (i, sub) in pdfs.iter().enumerate() {
                if let Some(&corr) = per_pdf_corrections.get(i) {
                    let _ = writeln!(
                        out,
                        "    [{i}] {sub} (corr={corr:.3}, penalty={:.3})",
                        correction * corr
                    );
                } else {
                    let _ = writeln!(out, "    [{i}] {sub}");
                }
            }
        }
    }
}

fn write_datasets(graph: &RooWorkspaceGraph, out: &mut String) {
    if graph.datasets.is_empty() && graph.data_hists.is_empty() {
        return;
    }
    let _ = writeln!(
        out,
        "\n[Datasets & DataHists] ({} unbinned, {} binned)",
        graph.datasets.len(),
        graph.data_hists.len()
    );
    for ds in graph.datasets.values() {
        let cat_names: Vec<String> = ds.cat_columns.iter().map(|(c, _)| c.clone()).collect();
        let weighted = if ds.weights.is_some() { "yes" } else { "no" };
        let _ = writeln!(
            out,
            "  [unbinned] {}: {} entries, sum_w={}, weighted={}, obs=[{}], cats=[{}]",
            ds.name,
            ds.num_entries,
            fmt_compact(ds.sum_weights),
            weighted,
            ds.observables.join(", "),
            cat_names.join(", ")
        );
    }
    for dh in graph.data_hists.values() {
        let _ = writeln!(
            out,
            "  [binned]   {}: {} bins, sum_entries={}, obs=[{}]",
            dh.name,
            dh.weights.len(),
            fmt_compact(dh.sum_entries),
            dh.observables.join(", ")
        );
    }
}

fn write_unsupported_warnings(graph: &RooWorkspaceGraph, out: &mut String) {
    let mut unsupported: Vec<(&str, &str, &str, &[String])> = Vec::new();
    for (name, pdef) in &graph.pdfs {
        if let RooPdfDef::Unsupported {
            class_name,
            servers,
        } = pdef
        {
            unsupported.push((
                "PDF",
                name.as_str(),
                class_name.as_str(),
                servers.as_slice(),
            ));
        }
    }
    for (name, fdef) in &graph.functions {
        if let RooFuncDef::Unsupported {
            class_name,
            servers,
        } = fdef
        {
            unsupported.push((
                "Function",
                name.as_str(),
                class_name.as_str(),
                servers.as_slice(),
            ));
        }
    }
    if unsupported.is_empty() {
        return;
    }
    let _ = writeln!(
        out,
        "\n[WARNING: Unsupported Custom C++ Classes] ({})",
        unsupported.len()
    );
    for (kind, name, cls, servers) in unsupported {
        let _ = writeln!(
            out,
            "  ! [{kind}] {name}: C++ class '{cls}' (servers: [{}])",
            servers.join(", ")
        );
    }
}

fn fmt_compact(x: f64) -> String {
    if !x.is_finite() {
        return format!("{x}");
    }
    let ax = x.abs();
    if ax == 0.0 {
        return "0".to_string();
    }
    if !(1e-3..1e6).contains(&ax) {
        return format!("{x:.4e}");
    }
    let s = format!("{x:.5}");
    let trimmed = s.trim_end_matches('0').trim_end_matches('.');
    trimmed.to_string()
}

fn fmt_list(items: &[String]) -> String {
    if items.is_empty() {
        "<none>".to_string()
    } else {
        items.join(", ")
    }
}

fn write_pdf_tree(
    name: &str,
    pdfs: &BTreeMap<String, RooPdfDef>,
    functions: &BTreeMap<String, RooFuncDef>,
    depth: usize,
    rendered: &mut HashSet<String>,
    out: &mut String,
) {
    let indent = "  ".repeat(depth);
    if let Some(pdef) = pdfs.get(name) {
        let already = !rendered.insert(name.to_string());
        if already {
            let _ = writeln!(out, "{indent}- {name} (see above)");
            return;
        }
        let _ = writeln!(out, "{indent}- {name}: {}", describe_pdf(pdef));
        if depth < 16 {
            for child in pdf_children(pdef) {
                write_pdf_tree(child, pdfs, functions, depth + 1, rendered, out);
            }
        }
    } else if let Some(fdef) = functions.get(name) {
        // WS-21: RealSumPdf and CMS template trees reference RooAbsReal functions.
        let _ = writeln!(out, "{indent}- {name}: [func] {}", describe_func(fdef));
    } else {
        let _ = writeln!(out, "{indent}- {name}: <missing>");
    }
}

#[deny(clippy::wildcard_enum_match_arm)]
pub(super) fn describe_pdf(pdef: &RooPdfDef) -> String {
    let tag = PdfKind::of_def(pdef).spec().display_name;
    match pdef {
        RooPdfDef::Gaussian { x, mean, sigma } | RooPdfDef::Landau { x, mean, sigma } => {
            format!("{tag}(x={x}, mean={mean}, sigma={sigma})")
        }
        RooPdfDef::CrystalBall {
            x,
            mean,
            sigma,
            alpha,
            n,
        } => format!("{tag}(x={x}, mean={mean}, sigma={sigma}, alpha={alpha}, n={n})"),
        RooPdfDef::DoubleCrystalBall {
            x,
            mean,
            sigma,
            sigma_r,
            alpha_l,
            n_l,
            alpha_r,
            n_r,
        } => match sigma_r {
            Some(sr) => format!(
                "{tag}(x={x}, mean={mean}, sigmaL={sigma}, sigmaR={sr}, aL={alpha_l}, nL={n_l}, aR={alpha_r}, nR={n_r})"
            ),
            None => format!(
                "{tag}(x={x}, mean={mean}, sigma={sigma}, aL={alpha_l}, nL={n_l}, aR={alpha_r}, nR={n_r})"
            ),
        },
        RooPdfDef::Voigtian {
            x,
            mean,
            width,
            sigma,
        } => format!("{tag}(x={x}, mean={mean}, width={width}, sigma={sigma})"),
        RooPdfDef::BreitWigner { x, mean, width } => {
            format!("{tag}(x={x}, mean={mean}, width={width})")
        }
        RooPdfDef::Argus { x, m0, c, p } => format!("{tag}(x={x}, m0={m0}, c={c}, p={p})"),
        RooPdfDef::Exponential { x, lambda, negate } => {
            if *negate {
                format!("{tag}(x={x}, lambda=-{lambda})")
            } else {
                format!("{tag}(x={x}, lambda={lambda})")
            }
        }
        RooPdfDef::SumExp { x, terms } => format!("{tag}(x={x}, {} terms)", terms.len()),
        RooPdfDef::PowerLaw { x, exponent } => format!("{tag}(x={x}, exponent={exponent})"),
        RooPdfDef::Laurent { x, terms } => format!("{tag}(x={x}, {} terms)", terms.len()),
        RooPdfDef::Dijet { x, sqrt_s, params } => {
            format!("{tag}(x={x}, sqrt_s={sqrt_s}, params=[{}])", params.join(", "))
        }
        RooPdfDef::Bernstein {
            x,
            coeffs,
            squared,
            implicit_c0,
            ..
        } => format!(
            "{tag}(x={x}, deg={}, squared={squared}, implicit_c0={implicit_c0})",
            if *implicit_c0 {
                coeffs.len()
            } else {
                coeffs.len().saturating_sub(1)
            }
        ),
        RooPdfDef::Chebychev { x, coeffs } => {
            format!("{tag}(x={x}, order={})", coeffs.len())
        }
        RooPdfDef::Polynomial {
            x,
            coeffs,
            lowest_order,
        } => format!(
            "{tag}(x={x}, {} coeffs, lowest_order={lowest_order})",
            coeffs.len()
        ),
        RooPdfDef::GenericPdf {
            formula,
            dependents,
        } => format!("{tag}(\"{formula}\", deps=[{}])", dependents.join(", ")),
        RooPdfDef::HistPdf {
            observables,
            data_hist,
            interpolation_order,
        } => format!(
            "{tag}(obs=[{}], hist={data_hist}, order={interpolation_order})",
            observables.join(", ")
        ),
        RooPdfDef::ParametricShapeBinPdf {
            pdf,
            observable,
            bin_edges,
        } => format!(
            "{tag}(pdf={pdf}, obs={observable}, {} bins)",
            bin_edges.len().saturating_sub(1)
        ),
        RooPdfDef::AddPdf {
            pdfs,
            coeffs,
            recursive,
            extended,
            ref_coef_range_name,
        } => match ref_coef_range_name {
            Some(rn) => format!(
                "{tag}(pdfs=[{}], coeffs=[{}], extended={extended}, recursive={recursive}, refRange={rn})",
                pdfs.join(", "),
                coeffs.join(", ")
            ),
            None => format!(
                "{tag}(pdfs=[{}], coeffs=[{}], extended={extended}, recursive={recursive})",
                pdfs.join(", "),
                coeffs.join(", ")
            ),
        },
        RooPdfDef::ExtendPdf {
            pdf,
            norm,
            range_name,
        } => match range_name {
            Some(rn) => format!("{tag}(pdf={pdf}, norm={norm}, range={rn})"),
            None => format!("{tag}(pdf={pdf}, norm={norm})"),
        },
        RooPdfDef::ProdPdf {
            pdfs,
            conditional_obs,
        } => {
            if conditional_obs.is_empty() {
                format!("{tag}([{}])", pdfs.join(", "))
            } else {
                format!(
                    "{tag}([{}], {} conditional)",
                    pdfs.join(", "),
                    conditional_obs.len()
                )
            }
        }
        RooPdfDef::Simultaneous {
            index_cat,
            channel_pdfs,
        } => {
            let pairs: Vec<String> = channel_pdfs
                .iter()
                .map(|(ch, p)| format!("{ch}=>{p}"))
                .collect();
            format!("{tag}(cat={index_cat}, [{}])", pairs.join(", "))
        }
        RooPdfDef::MultiPdf {
            cat,
            pdfs,
            correction,
            ..
        } => format!(
            "{tag}(cat={cat}, cFactor={correction}, pdfs=[{}])",
            pdfs.join(", ")
        ),
        RooPdfDef::BifurGauss {
            x,
            mean,
            sigma_l,
            sigma_r,
        } => format!("{tag}(x={x}, mean={mean}, sigmaL={sigma_l}, sigmaR={sigma_r})"),
        RooPdfDef::Uniform { observables } => {
            format!("{tag}(x=[{}])", observables.join(", "))
        }
        RooPdfDef::Gamma { x, gamma, beta, mu } => {
            format!("{tag}(x={x}, gamma={gamma}, beta={beta}, mu={mu})")
        }
        RooPdfDef::Poisson {
            x,
            mean,
            no_rounding,
            ..
        } => format!("{tag}(x={x}, mean={mean}, no_rounding={no_rounding})"),
        RooPdfDef::ParametricHist {
            x,
            pars,
            morph_coeffs,
            ..
        } => format!(
            "{tag}(x={x}, bins={}, morphs={})",
            pars.len(),
            morph_coeffs.len()
        ),
        RooPdfDef::RealSumPdf {
            funcs,
            coeffs,
            extended,
            ..
        } => format!(
            "{tag}(funcs=[{}], coeffs=[{}], extended={extended})",
            funcs.join(", "),
            coeffs.join(", ")
        ),
        RooPdfDef::FftConv {
            x,
            pdf1,
            pdf2,
            buffer_fraction,
            n_bins,
            ..
        } => format!(
            "{tag}(x={x}, pdf1={pdf1}, pdf2={pdf2}, bufFrac={buffer_fraction}, nBins={:?})",
            n_bins
        ),
        RooPdfDef::FastVerticalInterpHistPdf2D {
            x,
            y,
            coefs,
            funcs,
            smooth_region,
            smooth_algo,
            conditional,
            ..
        } => format!(
            "{tag}(x={x}, y={y}, morphs={}, funcs={}, smooth={smooth_region}, algo={smooth_algo}, cond={conditional})",
            coefs.len(),
            funcs.len()
        ),
        RooPdfDef::ModZ {
            x,
            a,
            b,
            c,
            bern_coeffs,
            ..
        } => format!(
            "{tag}(x={x}, a={a}, b={:?}, c={:?}, bern={})",
            b,
            c,
            bern_coeffs.len()
        ),
        RooPdfDef::SumTwoExp {
            x,
            a1,
            a2,
            f,
            offset,
            ..
        } => format!("{tag}(x={x}, a1={a1}, a2={a2}, f={f}, offset={offset})"),
        RooPdfDef::Lognormal {
            x,
            m0,
            k,
            use_standard_parametrization,
        } => format!("{tag}(x={x}, m0={m0}, k={k}, std={use_standard_parametrization})"),
        RooPdfDef::Novosibirsk {
            x,
            peak,
            width,
            tail,
        } => format!("{tag}(x={x}, peak={peak}, width={width}, tail={tail})"),
        RooPdfDef::Johnson {
            x,
            mu,
            lambda,
            gamma,
            delta,
            ..
        } => format!("{tag}(x={x}, mu={mu}, lambda={lambda}, gamma={gamma}, delta={delta})"),
        RooPdfDef::ExpPdf {
            x, a1, m, offset, ..
        } => format!("{tag}(x={x}, a1={a1}, m={m:?}, offset={offset})"),
        RooPdfDef::PowerLawPdf {
            x,
            exponent,
            m,
            offset,
        } => format!("{tag}(x={x}, exp={exponent}, m={m:?}, offset={offset})"),
        RooPdfDef::FastVerticalInterpHistPdf {
            x,
            coefs,
            funcs,
            smooth_region,
            smooth_algo,
            inline_nominal,
            ..
        } => format!(
            "{tag}(x={x}, morphs={}, funcs={}, inline_bins={}, smooth={smooth_region}, algo={smooth_algo})",
            coefs.len(),
            funcs.len(),
            inline_nominal.len()
        ),
        RooPdfDef::VerticalInterpPdf {
            funcs,
            coefs,
            quadratic_region,
            quadratic_algo,
            ..
        } => format!(
            "{tag}(funcs={}, morphs={}, region={quadratic_region}, algo={quadratic_algo})",
            funcs.len(),
            coefs.len()
        ),
        RooPdfDef::MultiVarGaussian { x, mu, .. } => {
            format!("{tag}(dim={}, x=[{}], mu=[{}])", x.len(), x.join(", "), mu.join(", "))
        }
        RooPdfDef::Unsupported {
            class_name,
            servers,
        } => format!(
            "UNSUPPORTED C++ '{class_name}' (servers=[{}])",
            servers.join(", ")
        ),
    }
}

#[deny(clippy::wildcard_enum_match_arm)]
pub(super) fn describe_func(fdef: &RooFuncDef) -> String {
    let tag = FuncKind::of_def(fdef).spec().display_name;
    match fdef {
        RooFuncDef::Const(v) => format!("{tag}({v})"),
        RooFuncDef::Formula {
            expression,
            dependents,
        } => format!("{tag}(\"{expression}\", deps=[{}])", dependents.join(", ")),
        RooFuncDef::Product(args)
        | RooFuncDef::Addition(args)
        | RooFuncDef::RecursiveFraction(args) => format!("{tag}([{}])", args.join(", ")),
        RooFuncDef::LinearVar { var, slope, offset } => {
            format!("{tag}({slope} * {var} + {offset})")
        }
        RooFuncDef::ProcessNormalization {
            nominal,
            sym_log_kappas,
            asym_log_kappas,
            other_factors,
        } => format!(
            "{tag}(nom={nominal}, sym={}, asym={}, other=[{}])",
            sym_log_kappas.len(),
            asym_log_kappas.len(),
            other_factors.join(", ")
        ),
        RooFuncDef::AsymPow {
            kappa_low,
            kappa_high,
            theta,
        } => format!("{tag}(lo={kappa_low}, hi={kappa_high}, theta={theta})"),
        RooFuncDef::Spline1D {
            x, xs, interp_type, ..
        } => format!("{tag}(x={x}, knots={}, type={interp_type})", xs.len()),
        RooFuncDef::HistFunc {
            observables,
            data_hist,
            interpolation_order,
            ..
        } => format!(
            "{tag}(obs=[{}], hist={data_hist}, order={interpolation_order})",
            observables.join(", ")
        ),
        RooFuncDef::CmsHistFunc {
            x,
            nominal,
            vmorphs,
            vtype,
            ..
        } => format!(
            "{tag}(x={x}, bins={}, vmorphs={}, vtype={vtype})",
            nominal.len(),
            vmorphs.len()
        ),
        RooFuncDef::CmsHistFuncWrapper { x, func, err, idx } => {
            format!("{tag}(x={x}, func={func}, err={err}, idx={idx})")
        }
        RooFuncDef::CmsHistErrorPropagator {
            x, funcs, binpars, ..
        } => format!(
            "{tag}(x={x}, funcs={}, binpars={})",
            funcs.len(),
            binpars.len()
        ),
        RooFuncDef::CmsHistSum {
            x,
            n_procs,
            n_morphs,
            binpars,
            ..
        } => format!(
            "{tag}(x={x}, procs={n_procs}, morphs={n_morphs}, binpars={})",
            binpars.len()
        ),
        RooFuncDef::CmsHistHorizontalMorph {
            x,
            hmorph,
            hpoints,
            vmorphs,
            htype,
            ..
        } => format!(
            "{tag}(x={x}, hmorph={hmorph}, hpoints={}, vmorphs={}, htype={htype})",
            hpoints.len(),
            vmorphs.len()
        ),
        RooFuncDef::Unsupported {
            class_name,
            servers,
        } => format!(
            "UNSUPPORTED C++ '{class_name}' (servers=[{}])",
            servers.join(", ")
        ),
    }
}
