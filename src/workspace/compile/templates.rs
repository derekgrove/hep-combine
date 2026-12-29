//! Binned templates: `RooParametricHist`, `RooHistFunc` and the `CMSHist*` functions of Combine as
//! expected events per bin.

use std::sync::Arc;

use super::context::{
    bin_contents, check_acyclic, hist_func_axis, hist_interpolation, LowerCtx, MAX_NESTED_SHAPES,
};
use super::expr::{is_exact_zero, product_of, scaled, scaled_product, LoweredExpr};
use crate::pdfs::{
    HistPdf, HorizontalMorphTable, ParamRef, ParametricHistPdf, Pdf, VerticalMorphBin,
};
use crate::workspace::graph::{RooFuncDef, RooPdfDef};

/// Smallest density of `CMSHistFunc` and `CMSHistSum` (`CropUnderflows`).
const MIN_DENSITY: f64 = 1e-9;

/// Events per bin of a histogram in one observable.
pub(super) struct BinnedTemplate {
    pub(super) obs_idx: usize,
    pub(super) bin_edges: Vec<f64>,
    pub(super) bin_yields: Vec<ParamRef>,
}

impl BinnedTemplate {
    pub(super) fn into_pdf(self) -> Result<Pdf, String> {
        let pdf = ParametricHistPdf {
            obs_idx: self.obs_idx,
            bin_edges: self.bin_edges,
            bin_yields: self.bin_yields,
            min_bin_yield: 0.0,
        };
        pdf.validate()?;
        Ok(Pdf::ParametricHist(pdf))
    }
}

/// Bins of a `CMSHist*` function; the ones from `active` on are empty.
struct TemplateAxis {
    obs_idx: usize,
    edges: Vec<f64>,
    widths: Vec<f64>,
    active: usize,
}

impl TemplateAxis {
    /// The statistical errors in all bins, 0 where nothing is known.
    fn errors(&self, stored: &[f64]) -> Vec<f64> {
        let error = |bin| match stored.get(bin) {
            Some(&error) if bin < self.active => f64::max(error, 0.0),
            _ => 0.0,
        };
        (0..self.widths.len()).map(error).collect()
    }

    fn into_template(self, bin_yields: Vec<ParamRef>) -> BinnedTemplate {
        BinnedTemplate {
            obs_idx: self.obs_idx,
            bin_edges: self.edges,
            bin_yields,
        }
    }
}

/// A template as density per bin, the unit of `CMSHistFunc`.
struct DensityTemplate {
    axis: TemplateAxis,
    densities: Vec<ParamRef>,
    errors: Vec<f64>,
}

/// One summand of `CMSHistErrorPropagator` or `CMSHistSum`.
struct Process {
    coeff: ParamRef,
    densities: Vec<ParamRef>,
    errors: Vec<f64>,
}

/// The function that adds up processes with the statistical uncertainties of their templates.
#[derive(Clone, Copy, PartialEq)]
enum SumClass {
    ErrorPropagator,
    HistSum,
}

impl<'a> LowerCtx<'a> {
    /// The binning of the variable `x` in the workspace, empty if it has none.
    pub(super) fn variable_edges(&self, x: &str) -> Result<Vec<f64>, String> {
        let binning = self.vars.get(x).and_then(|var| var.bins.as_ref());
        let edges = binning.map(|binning| binning.checked_edges()).transpose()?;
        Ok(edges.unwrap_or_default())
    }

    /// The `stored` bin edges, or bins of the same width in the range of the observable.
    fn template_edges(
        &self,
        owner: &str,
        obs_idx: usize,
        (n_bins, count_name): (usize, &str),
        stored: &[f64],
    ) -> Result<Vec<f64>, String> {
        if stored.is_empty() {
            let (lo, hi) = self.obs.bounds[obs_idx];
            let step = (hi - lo) / n_bins as f64;
            let lower_edges = (0..n_bins).map(|bin| lo + bin as f64 * step);
            return Ok(lower_edges.chain([hi]).collect());
        }
        if stored.len() != n_bins + 1 {
            return Err(format!(
                "{owner}: decoded bin_edges length ({}) != {count_name} + 1 ({})",
                stored.len(),
                n_bins + 1
            ));
        }
        Ok(stored.to_vec())
    }

    fn template_axis(
        &self,
        (class, name): (&str, &str),
        obs_idx: usize,
        count: (usize, &str),
        edges: &[f64],
        widths: &[f64],
    ) -> Result<TemplateAxis, String> {
        let n_bins = count.0;
        let edges = self.template_edges(&format!("{class} '{name}'"), obs_idx, count, edges)?;
        let widths = if widths.len() == n_bins {
            widths.to_vec()
        } else {
            bin_widths(&edges)
        };
        Ok(TemplateAxis {
            obs_idx,
            edges,
            widths,
            active: self.graph.active_bins(name).unwrap_or(n_bins).min(n_bins),
        })
    }

    /// The PDF or function `name` as a template, `None` if it is not binned.
    fn binned_template(
        &mut self,
        name: &str,
        open: &mut Vec<String>,
    ) -> Result<Option<BinnedTemplate>, String> {
        check_acyclic(open, name, "binned template reference", MAX_NESTED_SHAPES)?;
        let graph = self.graph;
        if let Some(def @ RooPdfDef::ParametricHist { .. }) = graph.pdf(name) {
            return self.lower_parametric_hist(name, def).map(Some);
        }
        let Some(def) = graph.func(name).filter(|_| !self.not_binned.contains(name)) else {
            return Ok(None);
        };
        open.push(name.to_string());
        let template = match def {
            RooFuncDef::CmsHistErrorPropagator { .. } => {
                Some(self.lower_error_propagator(name, def, open)?)
            }
            RooFuncDef::CmsHistFuncWrapper { .. } => {
                Some(self.lower_hist_func_wrapper(name, def, open)?)
            }
            RooFuncDef::CmsHistSum { .. } => Some(self.lower_hist_sum(name, def)?),
            RooFuncDef::HistFunc {
                observables,
                data_hist,
                interpolation_order,
                ..
            } => {
                let (x, order) = hist_func_axis(name, observables, *interpolation_order, "binned")?;
                Some(self.lower_hist_func(name, x, data_hist, order)?)
            }
            RooFuncDef::Product(factors) => self.lower_scaled_template(factors, open)?,
            _ => self.density_template(name)?.map(|template| {
                let events = template.densities.into_iter().zip(&template.axis.widths);
                let bin_yields = events.map(|(density, &w)| scaled(density, w)).collect();
                template.axis.into_template(bin_yields)
            }),
        };
        open.pop();
        if template.is_none() {
            self.not_binned.insert(name.to_string());
        }
        Ok(template)
    }

    /// A product of one template and factors that do not depend on the bin.
    fn lower_scaled_template(
        &mut self,
        factors: &[String],
        open: &mut Vec<String>,
    ) -> Result<Option<BinnedTemplate>, String> {
        let mut template = None;
        let mut scalars = Vec::new();
        for factor in factors {
            if template.is_none() {
                template = self.binned_template(factor, open)?;
                if template.is_some() {
                    continue;
                }
            }
            scalars.push(factor);
        }
        let Some(mut template) = template else {
            return Ok(None);
        };
        if !scalars.is_empty() {
            let scalars: Result<Vec<_>, _> = scalars.iter().map(|name| self.expr(name)).collect();
            let scale = LoweredExpr::product(scalars?).into_param_ref();
            for events in &mut template.bin_yields {
                *events = scaled_product(&scale, events, 1.0);
            }
        }
        Ok(Some(template))
    }

    fn lower_hist_func(
        &mut self,
        name: &str,
        x: &str,
        data_hist: &str,
        order: usize,
    ) -> Result<BinnedTemplate, String> {
        let obs_idx = self.observable(name, x)?;
        let (edges, weights) = self.hist_func_bins(name, data_hist)?;
        if edges.len() != weights.len() + 1 {
            return Err(format!(
                "RooHistFunc '{name}' bin_edges ({}) / weights ({}) length mismatch",
                edges.len(),
                weights.len()
            ));
        }
        // The value of a RooHistFunc is the content of the bin, which is a density here.
        let mut events = bin_contents(weights, edges);
        if order > 0 {
            // the integral of the interpolated curve over each bin (`WS-11`)
            let curve = HistPdf {
                obs_idx,
                bin_edges: edges.to_vec(),
                bin_contents: events,
                interpolation: hist_interpolation(order),
            };
            curve.validate()?;
            events = Vec::with_capacity(weights.len());
            for bin in edges.windows(2) {
                events.push(curve.integral(&[(bin[0], bin[1])])?.max(0.0));
            }
        }
        Ok(BinnedTemplate {
            obs_idx,
            bin_edges: edges.to_vec(),
            bin_yields: events.into_iter().map(ParamRef::Const).collect(),
        })
    }

    /// `RooParametricHist`: a parameter for every bin, with optional morphing.
    pub(super) fn lower_parametric_hist(
        &mut self,
        name: &str,
        def: &RooPdfDef,
    ) -> Result<BinnedTemplate, String> {
        let RooPdfDef::ParametricHist {
            x,
            pars,
            bin_edges,
            morph_coeffs,
            smooth_region,
            morph_diffs,
            morph_sums,
        } = def
        else {
            return Err(format!("PDF '{name}' is not a RooParametricHist"));
        };
        let obs_idx = self.observable(name, x)?;
        let n_bins = pars.len();
        if n_bins == 0 {
            return Err(format!("RooParametricHist '{name}' has no bin parameters"));
        }
        let mut stored = bin_edges.clone();
        if stored.is_empty() {
            stored = self.variable_edges(x)?;
            if stored.len() != n_bins + 1 {
                stored.clear();
            }
        }
        let owner = format!("RooParametricHist '{name}'");
        let bin_edges = self.template_edges(&owner, obs_idx, (n_bins, "pars.len()"), &stored)?;
        let mut contents = self.exprs(pars)?;
        if !morph_coeffs.is_empty() && morph_diffs.len() == n_bins && morph_sums.len() == n_bins {
            let thetas = self.reals(morph_coeffs)?;
            for ((content, diffs), sums) in contents.iter_mut().zip(morph_diffs).zip(morph_sums) {
                let shifts = thetas.iter().enumerate();
                let shifts = shifts.map(|(m, t)| (t, value_at(diffs, m), value_at(sums, m)));
                *content = morphed_content(content.clone(), active_morphs(shifts), *smooth_region);
            }
        }
        Ok(BinnedTemplate {
            obs_idx,
            bin_edges,
            bin_yields: contents
                .into_iter()
                .map(LoweredExpr::into_param_ref)
                .collect(),
        })
    }

    /// `CMSHistFunc` or `CMSHistHorizontalMorph`, `None` for any other function.
    fn density_template(&mut self, name: &str) -> Result<Option<DensityTemplate>, String> {
        let graph = self.graph;
        match graph.func(name) {
            Some(def @ RooFuncDef::CmsHistFunc { .. }) => self.lower_cms_hist_func(name, def),
            Some(def @ RooFuncDef::CmsHistHorizontalMorph { .. }) => {
                self.lower_horizontal_morph(name, def)
            }
            _ => Ok(None),
        }
    }

    fn lower_cms_hist_func(
        &mut self,
        name: &str,
        def: &RooFuncDef,
    ) -> Result<Option<DensityTemplate>, String> {
        let RooFuncDef::CmsHistFunc {
            x,
            bin_edges,
            bin_widths,
            nominal,
            bin_errors,
            vmorphs,
            vmorph_templates,
            vtype,
            vsmooth_par,
            ..
        } = def
        else {
            return Ok(None);
        };
        let obs_idx = self.observable(name, x)?;
        let n_bins = nominal.len();
        if n_bins == 0 {
            return Err(format!("CMSHistFunc '{name}' has 0 bins"));
        }
        let count = (n_bins, "nominal.len()");
        let axis =
            self.template_axis(("CMSHistFunc", name), obs_idx, count, bin_edges, bin_widths)?;
        if vmorph_templates.len() != vmorphs.len() {
            return Err(format!(
                "CMSHistFunc '{name}': vmorph_templates length ({}) != vmorphs length ({})",
                vmorph_templates.len(),
                vmorphs.len()
            ));
        }
        for (vmorph, (down, up)) in vmorphs.iter().zip(vmorph_templates) {
            if down.len() != n_bins || up.len() != n_bins {
                return Err(format!(
                    "CMSHistFunc '{name}': vmorph '{vmorph}' template lengths ({}, {}) != nominal n_bins ({n_bins})",
                    down.len(),
                    up.len()
                ));
            }
        }
        let thetas = self.reals(vmorphs)?;
        let logarithmic = *vtype == 1 && !thetas.is_empty();
        let densities = morphed_densities(nominal, axis.active, logarithmic, *vsmooth_par, |bin| {
            active_morphs(
                thetas
                    .iter()
                    .zip(vmorph_templates)
                    .map(|(theta, (down, up))| {
                        let (diff, sum) =
                            shift_of_bin(nominal[bin], up[bin], down[bin], logarithmic);
                        (theta, diff, sum)
                    }),
            )
        });
        Ok(Some(DensityTemplate {
            errors: axis.errors(bin_errors),
            axis,
            densities,
        }))
    }

    fn lower_horizontal_morph(
        &mut self,
        name: &str,
        def: &RooFuncDef,
    ) -> Result<Option<DensityTemplate>, String> {
        let RooFuncDef::CmsHistHorizontalMorph {
            x,
            bin_edges,
            bin_widths,
            bin_errors,
            hmorph,
            hpoints,
            templates,
            vmorphs,
            vmorph_templates,
            htype,
            mtype,
            vtype,
            vsmooth_par,
            divide_by_width,
        } = def
        else {
            return Ok(None);
        };
        let class = "CMSHistHorizontalMorph";
        let obs_idx = self.observable(name, x)?;
        let n_bins = templates.first().map_or(0, Vec::len);
        if n_bins == 0 {
            return Err(format!("{class} '{name}' has 0 bins"));
        }
        let count = (n_bins, "template bin count");
        let axis = self.template_axis((class, name), obs_idx, count, bin_edges, bin_widths)?;
        let has_all_bins =
            |(down, up): &(Vec<f64>, Vec<f64>)| [down, up].map(Vec::len) == [n_bins; 2];
        let is_complete = |point: &Vec<(Vec<f64>, Vec<f64>)>| {
            point.len() == vmorphs.len() && point.iter().all(has_all_bins)
        };
        if templates.len() != hpoints.len()
            || templates.iter().any(|template| template.len() != n_bins)
            || !(vmorphs.is_empty() || vmorph_templates.len() == hpoints.len())
            || !vmorph_templates.iter().all(is_complete)
        {
            return Err(format!(
                "{class} '{name}': expected templates with {n_bins} bins for {} hpoints and {} vmorphs",
                hpoints.len(),
                vmorphs.len()
            ));
        }
        // The morphing conserves the number of events, so it needs events and not densities.
        let events = |stored: &Vec<f64>| -> Vec<f64> {
            if !*divide_by_width {
                return stored.clone();
            }
            stored
                .iter()
                .zip(&axis.widths)
                .map(|(v, w)| v * w)
                .collect()
        };
        let vertical = vmorph_templates.iter().map(|point| {
            let pairs = point.iter().map(|(down, up)| (events(down), events(up)));
            pairs.collect()
        });
        let bin_scale = |&w: &f64| {
            if *divide_by_width && w > 0.0 {
                1.0 / w
            } else {
                1.0
            }
        };
        let table = Arc::new(HorizontalMorphTable {
            bin_edges: axis.edges.clone(),
            hmorph: self.real(hmorph)?,
            hpoints: hpoints.clone(),
            templates: templates.iter().map(events).collect(),
            vmorphs: self.reals(vmorphs)?,
            vmorph_templates: vertical.collect(),
            htype: *htype,
            mtype: *mtype,
            vtype: *vtype,
            vsmooth_par: *vsmooth_par,
            floor: MIN_DENSITY,
            bin_scales: axis.widths.iter().map(bin_scale).collect(),
        });
        let mut densities: Vec<ParamRef> = (0..axis.active)
            .map(|bin| ParamRef::HorizontalMorph(Arc::clone(&table), bin))
            .collect();
        densities.resize(n_bins, ParamRef::Const(0.0));
        Ok(Some(DensityTemplate {
            errors: axis.errors(bin_errors),
            axis,
            densities,
        }))
    }

    fn lower_error_propagator(
        &mut self,
        name: &str,
        def: &RooFuncDef,
        open: &mut Vec<String>,
    ) -> Result<BinnedTemplate, String> {
        let RooFuncDef::CmsHistErrorPropagator {
            x,
            funcs,
            coeffs,
            binpars,
            bintypes,
        } = def
        else {
            return Err(format!("function '{name}' is not a CMSHistErrorPropagator"));
        };
        let owner = format!("CMSHistErrorPropagator '{name}'");
        let obs_idx = self.observable(name, x)?;
        if funcs.is_empty() || funcs.len() != coeffs.len() {
            return Err(format!(
                "{owner} has {} funcs and {} coeffs",
                funcs.len(),
                coeffs.len()
            ));
        }
        let mut templates = Vec::with_capacity(funcs.len());
        for func in funcs {
            let template = match self.density_template(func)? {
                Some(template) => template,
                None => self
                    .binned_template(func, open)?
                    .map(DensityTemplate::from)
                    .ok_or_else(|| {
                        format!("{owner}: component '{func}' is not a binned template")
                    })?,
            };
            templates.push(template);
        }
        let n_bins = templates[0].axis.widths.len();
        if n_bins == 0 {
            return Err(format!("{owner}: resolved 0 bins"));
        }
        // before anything uses the bins (`WS-14`)
        for (func, template) in funcs.iter().zip(&templates) {
            if template.densities.len() != n_bins || template.errors.len() != n_bins {
                return Err(format!(
                    "{owner}: component '{func}' has {} densities / {} errors, expected {n_bins} bins",
                    template.densities.len(),
                    template.errors.len()
                ));
            }
        }
        let coeffs = self.reals(coeffs)?;
        let binpars = self.reals(binpars)?;

        let axis = TemplateAxis {
            obs_idx,
            edges: templates[0].axis.edges.clone(),
            widths: templates[0].axis.widths.clone(),
            active: templates
                .iter()
                .fold(0, |active, t| active.max(t.axis.active)),
        };
        let processes = templates
            .into_iter()
            .zip(coeffs)
            .map(|(template, coeff)| Process {
                coeff,
                densities: template.densities,
                errors: template.errors,
            });
        let processes: Vec<Process> = processes.collect();
        let class = SumClass::ErrorPropagator;
        let bin_yields = sum_processes(&owner, class, &axis, &processes, bintypes, &binpars)?;
        Ok(axis.into_template(bin_yields))
    }

    /// `CMSHistFuncWrapper`: one process of a `CMSHistErrorPropagator` with its share of the
    /// statistical uncertainties.
    fn lower_hist_func_wrapper(
        &mut self,
        name: &str,
        def: &RooFuncDef,
        open: &mut Vec<String>,
    ) -> Result<BinnedTemplate, String> {
        let RooFuncDef::CmsHistFuncWrapper { x, func, err, idx } = def else {
            return Err(format!("function '{name}' is not a CMSHistFuncWrapper"));
        };
        let owner = format!("CMSHistFuncWrapper '{name}'");
        let obs_idx = self.observable(name, x)?;
        let graph = self.graph;
        let (funcs, coeffs, binpars, bintypes) = match graph.func(err) {
            Some(RooFuncDef::CmsHistErrorPropagator {
                funcs,
                coeffs,
                binpars,
                bintypes,
                ..
            }) if !bintypes.is_empty() && *idx < funcs.len() => (funcs, coeffs, binpars, bintypes),
            _ => {
                let inner = self.binned_template(func, open)?;
                return inner.ok_or_else(|| {
                    format!("{owner}: inner func '{func}' is not a binned template")
                });
            }
        };
        if funcs.len() != coeffs.len() {
            return Err(format!(
                "{owner}: referenced CMSHistErrorPropagator '{err}' has {} funcs and {} coeffs",
                funcs.len(),
                coeffs.len()
            ));
        }
        let own = self
            .density_template(func)?
            .ok_or_else(|| format!("expected CMSHistFunc at '{func}'"))?;
        let n_bins = own.axis.widths.len();
        let mut errors = Vec::with_capacity(funcs.len());
        for sibling in funcs {
            let template = self.density_template(sibling)?;
            let sibling_errors = template.map_or_else(|| vec![0.0; n_bins], |t| t.errors);
            if sibling_errors.len() != n_bins {
                return Err(format!(
                    "{owner}: sibling func '{sibling}' has {} bins, expected {n_bins}",
                    sibling_errors.len()
                ));
            }
            errors.push(sibling_errors);
        }
        let coeffs = self.reals(coeffs)?;
        let binpars = self.reals(binpars)?;

        let axis = TemplateAxis {
            obs_idx,
            ..own.axis
        };
        let mut bin_yields = Vec::with_capacity(n_bins);
        let mut next_binpar = binpars.iter();
        for (bin, &w) in axis.widths.iter().enumerate().take(axis.active) {
            let codes = bintypes.get(bin).map_or(&[][..], Vec::as_slice);
            let binpars = binpars_of_row(codes, &mut next_binpar);
            let (density, error) = (own.densities[bin].clone(), own.errors[bin]);
            // one parameter for the whole bin, one for each process or none
            let (whole_bin, column) = match codes.first() {
                Some(1) => (true, 0),
                Some(0) | None => (false, usize::MAX),
                Some(_) => (false, *idx),
            };
            let binpar = binpars.get(column).copied().flatten();
            let terms = match (codes.get(column), binpar) {
                (Some(2), Some(x)) => {
                    vec![product_of([x, &density, &ParamRef::Const(w)])]
                }
                (Some(3), Some(x)) if error > 0.0 => {
                    vec![scaled(density, w), scaled(x.clone(), error * w)]
                }
                (Some(1), Some(x)) if whole_bin && error > 0.0 => {
                    // the part error^2 / total^2 of the shift of the whole bin
                    let of_process = |(c, errors): (&ParamRef, &Vec<f64>)| {
                        (errors[bin] > 0.0).then(|| (c.clone(), errors[bin]))
                    };
                    let total = coeffs.iter().zip(&errors).filter_map(of_process).collect();
                    let total = LoweredExpr::from(ParamRef::QuadSum(total)).at_least(1e-300);
                    let own = LoweredExpr::constant(error * error * w)
                        * (LoweredExpr::from(coeffs[*idx].clone()) * x.clone().into());
                    vec![scaled(density, w), (own / total).into_param_ref()]
                }
                _ => vec![scaled(density, w)],
            };
            bin_yields.push(ParamRef::SumClamped {
                terms,
                min_val: MIN_DENSITY * w,
            });
        }
        bin_yields.resize(n_bins, ParamRef::Const(0.0));
        Ok(axis.into_template(bin_yields))
    }

    fn lower_hist_sum(&mut self, name: &str, def: &RooFuncDef) -> Result<BinnedTemplate, String> {
        let RooFuncDef::CmsHistSum {
            x,
            bin_edges,
            bin_widths,
            morphpars,
            coeffpars,
            binpars,
            n_procs,
            n_morphs,
            storage,
            process_fields,
            vmorph_fields,
            bin_errors,
            vtype,
            vsmooth_par,
            bintypes,
        } = def
        else {
            return Err(format!("function '{name}' is not a CMSHistSum"));
        };
        let owner = format!("CMSHistSum '{name}'");
        let obs_idx = self.observable(name, x)?;
        let n_bins = storage
            .first()
            .map_or(bin_edges.len().saturating_sub(1), Vec::len);
        if n_bins == 0 || *n_procs == 0 {
            return Err(format!("{owner} has 0 bins or 0 processes"));
        }
        let count = (n_bins, "storage bin count");
        let axis =
            self.template_axis(("CMSHistSum", name), obs_idx, count, bin_edges, bin_widths)?;
        let thetas = self.reals(morphpars)?;
        let coeffs = self.reals(coeffpars)?;
        let binpars = self.reals(binpars)?;

        let mut processes = Vec::new();
        for p in 0..*n_procs {
            let field = process_fields.get(p).copied().unwrap_or(p as i32);
            let nominal = usize::try_from(field)
                .ok()
                .and_then(|field| storage.get(field));
            let nominal = nominal.ok_or_else(|| {
                format!(
                    "{owner}: process {p} storage index {field} out of range ({})",
                    storage.len()
                )
            })?;
            if nominal.len() != n_bins {
                return Err(format!(
                    "{owner}: process {p} nominal len {} != {n_bins}",
                    nominal.len()
                ));
            }
            // The templates of a morph are its sum and, after that, its difference (checked with
            // Combine's own CMSHistSum).
            let sum_and_diff = |m: usize| {
                let field = vmorph_fields.get(p.checked_mul(*n_morphs)?.checked_add(m)?)?;
                let sum = usize::try_from(*field).ok()?;
                Some((storage.get(sum)?, storage.get(sum + 1)?))
            };
            let mut morphs = Vec::new();
            for (m, theta) in thetas.iter().enumerate().take(*n_morphs) {
                if let Some((sum, diff)) = sum_and_diff(m) {
                    morphs.push((theta, diff, sum));
                }
            }
            let logarithmic = !morphs.is_empty() && vtype.get(p) == Some(&1);
            let smooth_region = vsmooth_par.get(p).copied().unwrap_or(1.0);
            let densities =
                morphed_densities(nominal, axis.active, logarithmic, smooth_region, |bin| {
                    let shifts = morphs.iter();
                    active_morphs(shifts.map(|&(theta, diff, sum)| {
                        (theta, value_at(diff, bin), value_at(sum, bin))
                    }))
                });
            processes.push(Process {
                coeff: coeffs.get(p).cloned().unwrap_or(ParamRef::Const(1.0)),
                densities,
                errors: axis.errors(bin_errors.get(p).map_or(&[], Vec::as_slice)),
            });
        }
        let class = SumClass::HistSum;
        let bin_yields = sum_processes(&owner, class, &axis, &processes, bintypes, &binpars)?;
        Ok(axis.into_template(bin_yields))
    }

    /// `RooRealSumPdf`, with its number of events if it is `extended`.
    pub(super) fn lower_real_sum(
        &mut self,
        name: &str,
        def: &RooPdfDef,
    ) -> Result<(Pdf, Option<ParamRef>), String> {
        let RooPdfDef::RealSumPdf {
            funcs,
            coeffs,
            extended,
            do_floor,
        } = def
        else {
            return Err(format!("PDF '{name}' is not a RooRealSumPdf"));
        };
        if funcs.is_empty() {
            return Err(format!("RooRealSumPdf '{name}' has no functions"));
        }
        if coeffs.len() != funcs.len() && coeffs.len() + 1 != funcs.len() {
            return Err(format!(
                "RooRealSumPdf '{name}' has {} funcs and {} coeffs",
                funcs.len(),
                coeffs.len()
            ));
        }
        let mut coeffs = self.exprs(coeffs)?;
        if coeffs.len() < funcs.len() {
            coeffs.push(remaining_fraction(coeffs.clone()));
        }

        let mut templates = Vec::with_capacity(funcs.len());
        for func in funcs {
            match self.binned_template(func, &mut Vec::new())? {
                Some(template) => templates.push(template),
                None => break,
            }
        }
        if templates.len() == funcs.len() {
            let coeffs = coeffs
                .into_iter()
                .map(LoweredExpr::into_param_ref)
                .collect();
            let sum = sum_templates(name, funcs, templates, coeffs)?;
            let total = extended.then(|| ParamRef::SumClamped {
                terms: sum.bin_yields.clone(),
                min_val: 1e-300,
            });
            return Ok((sum.into_pdf()?, total));
        }

        let mut terms = Vec::with_capacity(funcs.len());
        for (func, coeff) in funcs.iter().zip(coeffs) {
            terms.push(LoweredExpr::product(vec![coeff, self.expr(func)?]));
        }
        let mut sum = LoweredExpr::sum(terms);
        if *do_floor {
            sum = sum.at_least(0.0);
        }
        let pdf = sum.into_generic_pdf()?;
        if *extended {
            return Err(format!(
                "analytic RooRealSumPdf '{name}' with extended=true is not supported (only binned template RooRealSumPdf supports extended normalization)"
            ));
        }
        Ok((Pdf::Generic(pdf), None))
    }
}

impl From<BinnedTemplate> for DensityTemplate {
    fn from(template: BinnedTemplate) -> Self {
        let widths = bin_widths(&template.bin_edges);
        let events = template.bin_yields.into_iter().zip(&widths);
        let densities: Vec<ParamRef> = events
            .map(|(events, &w)| scaled(events, if w > 0.0 { 1.0 / w } else { 1.0 }))
            .collect();
        Self {
            errors: vec![0.0; densities.len()],
            axis: TemplateAxis {
                obs_idx: template.obs_idx,
                edges: template.bin_edges,
                active: densities.len(),
                widths,
            },
            densities,
        }
    }
}

pub(super) fn bin_widths(edges: &[f64]) -> Vec<f64> {
    edges.windows(2).map(|bin| bin[1] - bin[0]).collect()
}

pub(super) fn value_at(values: &[f64], index: usize) -> f64 {
    values.get(index).copied().unwrap_or(0.0)
}

/// `1 - (fractions[0] + fractions[1] + ...)`.
pub(super) fn remaining_fraction(fractions: Vec<LoweredExpr>) -> LoweredExpr {
    LoweredExpr::constant(1.0) - LoweredExpr::sum(fractions)
}

/// `funcs[0] * coeffs[0] + funcs[1] * coeffs[1] + ...` in every bin.
fn sum_templates(
    name: &str,
    funcs: &[String],
    mut templates: Vec<BinnedTemplate>,
    coeffs: Vec<ParamRef>,
) -> Result<BinnedTemplate, String> {
    let (obs_idx, n_bins) = (templates[0].obs_idx, templates[0].bin_yields.len());
    for (func, template) in funcs.iter().zip(&templates) {
        if template.obs_idx != obs_idx || template.bin_yields.len() != n_bins {
            return Err(format!(
                "RooRealSumPdf '{name}' component '{func}' has incompatible binning ({} bins vs {n_bins})",
                template.bin_yields.len()
            ));
        }
    }
    if matches!(coeffs.as_slice(), [ParamRef::Const(c)] if *c == 1.0) {
        return Ok(templates.remove(0));
    }
    let events_in = |bin: usize| {
        let mut terms = Vec::with_capacity(templates.len());
        for (template, coeff) in templates.iter().zip(&coeffs) {
            push_nonzero(
                &mut terms,
                scaled_product(coeff, &template.bin_yields[bin], 1.0),
            );
        }
        match terms.len() {
            0 => ParamRef::Const(0.0),
            1 => terms.remove(0),
            _ => ParamRef::SumClamped {
                terms,
                min_val: 0.0,
            },
        }
    };
    let bin_yields = (0..n_bins).map(events_in).collect();
    Ok(BinnedTemplate {
        bin_yields,
        ..templates.remove(0)
    })
}

fn push_nonzero(terms: &mut Vec<ParamRef>, term: ParamRef) {
    if !is_exact_zero(&term) {
        terms.push(term);
    }
}

/// The parameters of one row of `bintypes`: the types 1 (all processes of the bin), 2 (Poisson)
/// and 3 (Gaussian) use up one each.
fn binpars_of_row<'p>(
    codes: &[u32],
    next: &mut impl Iterator<Item = &'p ParamRef>,
) -> Vec<Option<&'p ParamRef>> {
    let has_binpar = |code: &u32| (1..4).contains(code);
    codes
        .iter()
        .map(|code| if has_binpar(code) { next.next() } else { None })
        .collect()
}

/// Expected events per bin of all processes, with the statistical uncertainties of their
/// templates (`CMSHistErrorPropagator::applyErrorShifts`).
fn sum_processes(
    owner: &str,
    class: SumClass,
    axis: &TemplateAxis,
    processes: &[Process],
    bintypes: &[Vec<u32>],
    binpars: &[ParamRef],
) -> Result<Vec<ParamRef>, String> {
    let n_bins = axis.widths.len();
    let active = axis.active.min(n_bins);
    let codes = bintypes.iter().take(active).flatten();
    if codes.filter(|code| (1..4).contains(*code)).count() > binpars.len() {
        return Err(format!(
            "{owner}: bintypes references binpar #{0} but only {0} exist",
            binpars.len()
        ));
    }
    // The order of the factors differs between the classes, and with it the last digit.
    let in_order = class == SumClass::ErrorPropagator;
    let mut next_binpar = binpars.iter();
    let mut bin_yields = Vec::with_capacity(n_bins);
    for (bin, &w) in axis.widths.iter().enumerate().take(active) {
        let codes = bintypes.get(bin).map_or(&[][..], Vec::as_slice);
        let binpars = binpars_of_row(codes, &mut next_binpar);
        let first = codes.first().copied().unwrap_or(0);
        let mut terms = Vec::with_capacity(processes.len() + 1);
        for (p, process) in processes.iter().enumerate() {
            let (coeff, density) = (&process.coeff, &process.densities[bin]);
            let events = scaled_product(coeff, density, w);
            let error = process.errors[bin] * w;
            // one parameter for the whole bin, or one for each process
            let code = if first > 1 { codes.get(p) } else { None };
            match (code, binpars.get(p).copied().flatten()) {
                (Some(2), Some(x)) if in_order => {
                    let factors = [x, coeff, density, &ParamRef::Const(w)];
                    push_nonzero(&mut terms, product_of(factors));
                }
                (Some(2), Some(x)) => push_nonzero(&mut terms, scaled_product(x, &events, 1.0)),
                (Some(3), Some(x)) if process.errors[bin] > 0.0 => {
                    push_nonzero(&mut terms, events);
                    let shift = if in_order {
                        product_of([x, coeff, &ParamRef::Const(error)])
                    } else {
                        scaled_product(x, coeff, error)
                    };
                    push_nonzero(&mut terms, shift);
                }
                _ => push_nonzero(&mut terms, events),
            }
        }
        if let (1, Some(Some(x))) = (first, binpars.first()) {
            // Barlow-Beeston-lite: x times the errors of all processes in quadrature
            let errors: Vec<(ParamRef, f64)> = processes
                .iter()
                .filter(|process| process.errors[bin] > 0.0)
                .map(|process| (process.coeff.clone(), process.errors[bin] * w))
                .collect();
            if !errors.is_empty() {
                let total = ParamRef::QuadSum(errors);
                let shift = if in_order {
                    product_of([&total, x])
                } else {
                    scaled_product(x, &total, 1.0)
                };
                push_nonzero(&mut terms, shift);
            }
        }
        let min_val = MIN_DENSITY * w;
        bin_yields.push(if terms.is_empty() {
            ParamRef::Const(min_val)
        } else {
            ParamRef::SumClamped { terms, min_val }
        });
    }
    bin_yields.resize(n_bins, ParamRef::Const(0.0));
    Ok(bin_yields)
}

/// Difference and sum of the shifts of one bin in the templates `up` and `down`; of its logarithm
/// if `logarithmic`.
pub(super) fn shift_of_bin(nominal: f64, up: f64, down: f64, logarithmic: bool) -> (f64, f64) {
    let shift = |varied: f64| {
        if !logarithmic {
            varied - nominal
        } else if varied > 0.0 && nominal > 0.0 {
            (varied / nominal).ln()
        } else {
            0.0
        }
    };
    (shift(up) - shift(down), shift(up) + shift(down))
}

/// The parameters that shift anything, with the difference and the sum of their shifts.
pub(super) fn active_morphs<'p>(
    shifts: impl Iterator<Item = (&'p ParamRef, f64, f64)>,
) -> Vec<(ParamRef, f64, f64)> {
    shifts
        .filter(|(_, diff, sum)| *diff != 0.0 || *sum != 0.0)
        .map(|(theta, diff, sum)| (theta.clone(), diff, sum))
        .collect()
}

/// `exp(ln(nominal) + shifts)`.
pub(super) fn exp_morph(
    nominal: f64,
    morphs: Vec<(ParamRef, f64, f64)>,
    smooth_region: f64,
    scale: f64,
) -> ParamRef {
    let logarithm = ParamRef::VerticalMorph(Box::new(VerticalMorphBin {
        nominal: nominal.ln(),
        morphs,
        smooth_region,
        floor: -700.0,
        scale: 1.0,
    }));
    let value = LoweredExpr::constant(scale) * LoweredExpr::from(logarithm).exp();
    value.into_param_ref()
}

/// Densities of `CMSHistFunc` and `CMSHistSum` with the vertical morphs `morphs_in(bin)`
/// (`CMSHistFunc::updateCache`).
///
/// The `logarithmic` morphing keeps the sum of the densities. Only active bins take part.
fn morphed_densities(
    nominal: &[f64],
    active: usize,
    logarithmic: bool,
    smooth_region: f64,
    morphs_in: impl Fn(usize) -> Vec<(ParamRef, f64, f64)>,
) -> Vec<ParamRef> {
    let mut densities = Vec::with_capacity(nominal.len());
    for (bin, &content) in nominal.iter().enumerate().take(active) {
        let morphs = morphs_in(bin);
        densities.push(if logarithmic && content <= 0.0 {
            ParamRef::Const(0.0)
        } else if morphs.is_empty() {
            ParamRef::Const(if logarithmic {
                content
            } else {
                content.max(MIN_DENSITY)
            })
        } else if logarithmic {
            exp_morph(content, morphs, smooth_region, 1.0)
        } else {
            ParamRef::VerticalMorph(Box::new(VerticalMorphBin {
                nominal: content,
                morphs,
                smooth_region,
                floor: MIN_DENSITY,
                scale: 1.0,
            }))
        });
    }
    if logarithmic {
        let sum = LoweredExpr::constant(nominal.iter().take(active).sum());
        let morphed_sum = LoweredExpr::from(ParamRef::SumClamped {
            terms: densities.clone(),
            min_val: 1e-300,
        });
        for density in &mut densities {
            let scale = sum.clone() / morphed_sum.clone();
            let scaled = LoweredExpr::from(density.clone()) * scale;
            *density = scaled.at_least(MIN_DENSITY).into_param_ref();
        }
    }
    densities.resize(nominal.len(), ParamRef::Const(0.0));
    densities
}

/// `content * product_m (1 + shift_m / content)` as in `RooParametricHist::evaluateMorphFunction`.
fn morphed_content(
    content: LoweredExpr,
    morphs: Vec<(ParamRef, f64, f64)>,
    smooth_region: f64,
) -> LoweredExpr {
    let is_single = morphs.len() == 1;
    let mut factors = vec![content.clone()];
    for morph in morphs {
        let shift = LoweredExpr::from(ParamRef::VerticalMorph(Box::new(VerticalMorphBin {
            nominal: 0.0,
            morphs: vec![morph],
            smooth_region,
            floor: f64::NEG_INFINITY,
            scale: 1.0,
        })));
        if is_single {
            // the same without the division
            return content + shift;
        }
        factors.push(LoweredExpr::constant(1.0) + shift / content.clone());
    }
    LoweredExpr::product(factors)
}
