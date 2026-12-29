//! Channels: from the PDFs of a workspace and their data to the channels of the model.

use super::context::{check_acyclic, LowerCtx, MAX_NESTED_SHAPES, UNBOUNDED_SENTINEL};
use super::data::{category_column, events_in_state, ChannelData};
use super::expr::{scaled_product, LoweredExpr};
use super::pdfs::{non_empty, unwrap_shape_bin};
use super::references::{child_pdf_names, ObservableSearch};
use super::selection::SelectedData;
use crate::parametric::{BinnedParametricData, ParamComponent, ParametricChannel, UnbinnedDataset};
use crate::pdfs::{Exponential, ParamRef, Pdf, ProdFactor, ProdPdf};
use crate::workspace::graph::{RooDataSetDef, RooPdfDef};

/// Below this the events beyond the end of an observable do not matter (`PDF-12`).
const MAX_TRUNCATED_PROBABILITY: f64 = 1e-10;

impl<'a> LowerCtx<'a> {
    pub(super) fn compile_simultaneous(
        &mut self,
        index_cat: &str,
        channel_pdfs: &[(String, String)],
        data: SelectedData<'a>,
    ) -> Result<(), String> {
        if channel_pdfs.is_empty() {
            return Err(format!(
                "RooSimultaneous with index category '{index_cat}' has no channels"
            ));
        }
        let category = self.cats.get(index_cat).ok_or_else(|| {
            format!(
                "RooSimultaneous index category '{index_cat}' not found in workspace '{}'",
                self.graph.name
            )
        })?;
        let mut states = Vec::with_capacity(channel_pdfs.len());
        for (label, _) in channel_pdfs {
            let state = category.states.iter().find(|(name, _)| name == label);
            let (_, state) = state.ok_or_else(|| {
                format!(
                    "RooSimultaneous channel label '{label}' not found in index category '{index_cat}' (states: {:?})",
                    category.states
                )
            })?;
            states.push(*state);
        }

        let events = match data {
            SelectedData::Unbinned(ds) => category_column(ds, index_cat)?.map(|c| (ds, c)),
            SelectedData::Binned(_) => None,
        };
        if let Some((ds, column)) = events {
            for (row, state) in column.iter().enumerate() {
                // an error, not dropped (`PAR-01`)
                if !states.contains(state) {
                    return Err(format!(
                        "dataset '{}' row {row}: category '{index_cat}' has unmatched state index {state} (valid channel indices: {states:?})",
                        ds.name
                    ));
                }
            }
        }

        for ((label, pdf), state) in channel_pdfs.iter().zip(states) {
            let factors = self.strip_top_constraints(pdf, data.observables())?;
            if factors.is_empty() {
                return Err(format!(
                    "simultaneous channel '{label}' PDF '{pdf}' has no physics factors"
                ));
            }
            let data = match events {
                Some((ds, column)) => self.channel_events(ds, column, state, &factors)?,
                None => self.data_of_channel(data, label, channel_pdfs.len(), index_cat)?,
            };
            self.compile_channel(label, &factors, data)?;
        }
        Ok(())
    }

    /// The events of `ds` in one state of its category, without the observables that the channel
    /// does not use.
    fn channel_events(
        &self,
        ds: &RooDataSetDef,
        column: &[i32],
        state: i32,
        factors: &[String],
    ) -> Result<ChannelData, String> {
        let is_observable = |name: &str| ds.observables.iter().any(|o| o == name);
        let mut search = ObservableSearch::new(self.graph, is_observable);
        for factor in factors {
            search.visit_pdf(factor);
        }
        let used = search.found;
        events_in_state(ds, column, state, |name| used.contains(name)).map(ChannelData::Unbinned)
    }

    /// The data of one channel if `data` does not tell the channels apart: an object of its own,
    /// or all of `data` if there is only one channel.
    fn data_of_channel(
        &self,
        data: SelectedData<'_>,
        channel: &str,
        n_channels: usize,
        index_cat: &str,
    ) -> Result<ChannelData, String> {
        let name = data.name();
        for candidate in [
            format!("{name}_{channel}"),
            format!("data_obs_{channel}"),
            format!("data_{channel}"),
            channel.to_string(),
        ] {
            if let Some(found) = ChannelData::find(self.graph, &candidate)? {
                return Ok(found);
            }
        }
        if n_channels == 1 {
            return ChannelData::new(data);
        }
        Err(match data {
            SelectedData::Unbinned(_) => format!(
                "simultaneous dataset '{name}' does not contain index category column '{index_cat}' and no per-channel dataset found for '{channel}'"
            ),
            SelectedData::Binned(_) => format!(
                "cannot split single RooDataHist '{name}' across {n_channels} simultaneous channels (missing per-channel data for '{channel}')"
            ),
        })
    }

    pub(super) fn compile_channel(
        &mut self,
        name: &str,
        factors: &[String],
        data: ChannelData,
    ) -> Result<(), String> {
        if let (ChannelData::Unbinned(events), [factor]) = (&data, factors) {
            if let Some(channel) = self.counting_channel(name, factor, events)? {
                return self.build.model.add_channel(channel).map(drop);
            }
        }
        self.obs = data.observables(self.vars, &self.graph.name, UNBOUNDED_SENTINEL)?;
        self.is_binned = matches!(data, ChannelData::Binned(_));
        let (mut components, extended) = self.lower_channel_components(factors)?;
        if let (ChannelData::Binned(counts), false, [component]) =
            (&data, extended, components.as_mut_slice())
        {
            // a fit of the shape only
            component.yield_ref = ParamRef::Const(counts.total_count().max(1.0));
        }
        let obs = std::mem::take(&mut self.obs);
        let model = &mut self.build.model;
        data.into_channel(name, components, extended, obs, model)
    }

    /// A single event `n` of a `RooPoisson` in `n` whose mean does not depend on `n` is a counting
    /// experiment, unless the range of `n` cuts off a relevant part of the distribution (`PDF-12`).
    fn counting_channel(
        &mut self,
        channel: &str,
        factor: &str,
        events: &UnbinnedDataset,
    ) -> Result<Option<ParametricChannel>, String> {
        let graph = self.graph;
        let Some(RooPdfDef::Poisson {
            x,
            mean,
            no_rounding,
            ..
        }) = graph.pdf(factor)
        else {
            return Ok(None);
        };
        let has_weight = |w: &Vec<f64>| (w[0] - 1.0).abs() > 1e-12;
        if events.num_events() != 1 || events.weights.as_ref().is_some_and(has_weight) {
            return Ok(None);
        }
        let Some(column) = events.observable_names.iter().position(|name| name == x) else {
            return Ok(None);
        };
        let mut search = ObservableSearch::new(graph, |name: &str| name == x);
        search.visit_real(mean);
        let mut count = events.columns[column][0];
        if !search.found.is_empty() || !count.is_finite() || count < 0.0 {
            return Ok(None);
        }
        if !no_rounding {
            count = count.floor();
        }
        if let Some(var) = self.vars.get(x) {
            let estimate = self.const_value(mean).unwrap_or(count);
            let estimate = if estimate.is_finite() && estimate > 0.0 {
                estimate
            } else {
                count
            };
            let expected = estimate.max(count).max(1.0);
            let is_unbounded = !var.max.is_finite() || var.max >= UNBOUNDED_SENTINEL;
            let is_complete =
                is_unbounded || poisson_tail(expected, var.max) < MAX_TRUNCATED_PROBABILITY;
            // written so that a lower end that is not a number does not pass
            if !(var.min <= 0.0 && is_complete) {
                return Ok(None);
            }
        }
        let yield_ref = self.real(mean)?;
        let unit = Pdf::Exponential(Exponential {
            obs_idx: 0,
            lambda: ParamRef::Const(0.0),
        });
        Ok(Some(ParametricChannel::BinnedParametric {
            name: channel.to_string(),
            observable: x.clone(),
            bin_edges: vec![0.0, 1.0],
            components: vec![self.component(factor, unit, yield_ref)],
            data: BinnedParametricData::new(x.clone(), vec![0.0, 1.0], vec![count])?,
            masked: false,
        }))
    }

    pub(super) fn component(&self, name: &str, pdf: Pdf, yield_ref: ParamRef) -> ParamComponent {
        ParamComponent {
            name: name.to_string(),
            is_signal: self.is_signal(name, &yield_ref),
            pdf,
            yield_ref,
        }
    }

    /// Whether the yield of the process `name` depends on a POI, or its name says that it is signal.
    fn is_signal(&self, name: &str, yield_ref: &ParamRef) -> bool {
        let mut params = Vec::new();
        yield_ref.collect_params(&mut params);
        let names = &self.build.model.names;
        let mut names = params.into_iter().filter_map(|index| names.get(index));
        let lower = name.to_ascii_lowercase();
        names.any(|name| self.is_poi_name(name))
            || lower.starts_with("shapesig_")
            || lower.starts_with("sig_")
            || lower == "sig"
            || lower == "signal"
    }

    /// The processes of a channel with the density `factors[0] * factors[1] * ...`, and whether
    /// their yields are expected event counts.
    fn lower_channel_components(
        &mut self,
        factors: &[String],
    ) -> Result<(Vec<ParamComponent>, bool), String> {
        let [root] = factors else {
            return self.lower_channel_product(factors);
        };
        let graph = self.graph;
        let def = graph
            .pdf(root)
            .ok_or_else(|| format!("channel PDF '{root}' not found in workspace"))?;
        match def {
            RooPdfDef::AddPdf {
                pdfs,
                coeffs,
                extended: true,
                ref_coef_range_name,
                ..
            } => {
                let range = non_empty(ref_coef_range_name);
                self.check_extended_sum(root, pdfs, coeffs, range)?;
                let mut components = Vec::with_capacity(pdfs.len());
                for (k, pdf) in pdfs.iter().enumerate() {
                    components.push(self.lower_component(k, pdf, coeffs.get(k), range)?);
                }
                Ok((components, true))
            }
            RooPdfDef::ExtendPdf {
                pdf,
                norm,
                range_name,
            } => {
                let range = non_empty(range_name);
                self.check_named_range(root, range)?;
                Ok((vec![self.lower_component(0, pdf, Some(norm), range)?], true))
            }
            RooPdfDef::RealSumPdf { .. } => {
                let (pdf, yield_ref) = self.lower_real_sum(root, def)?;
                let extended = yield_ref.is_some();
                let yield_ref = yield_ref.unwrap_or(ParamRef::Const(1.0));
                Ok((vec![self.component(root, pdf, yield_ref)], extended))
            }
            _ => {
                let yield_ref = self.extended_yield(root, &mut Vec::new())?;
                let extended = yield_ref.is_some();
                let yield_ref = yield_ref.unwrap_or(ParamRef::Const(1.0));
                let component = if self.contains_multipdf(root) {
                    self.lower_multipdf_component(0, root, yield_ref, None)?
                } else {
                    let pdf = self.lower_shape(root)?;
                    self.component(root, pdf, yield_ref)
                };
                Ok((vec![component], extended))
            }
        }
    }

    /// A channel whose density is a product of several PDFs, of which one may have a yield (`WS-09`).
    fn lower_channel_product(
        &mut self,
        factors: &[String],
    ) -> Result<(Vec<ParamComponent>, bool), String> {
        let what = || format!("channel RooProdPdf ({})", factors.join(" * "));
        let yield_ref = self.yield_of_product(factors, what, &mut Vec::new())?;
        let extended = yield_ref.is_some();
        let yield_ref = yield_ref.unwrap_or(ParamRef::Const(1.0));
        if factors.iter().any(|factor| self.contains_multipdf(factor)) {
            let component = self.lower_multipdf_product(factors, yield_ref)?;
            return Ok((vec![component], extended));
        }
        let mut parts = Vec::with_capacity(factors.len());
        for factor in factors {
            parts.push(ProdFactor {
                pdf: self.lower_pdf(factor)?,
                conditional_obs: None,
            });
        }
        let product = Pdf::Prod(ProdPdf::new(parts));
        let component = self.component(&factors.join("_x_"), product, yield_ref);
        Ok((vec![component], extended))
    }

    /// The PDF `name` as the shape of a process: in a binned channel the bins of the channel take
    /// the place of its own.
    pub(super) fn lower_shape(&mut self, name: &str) -> Result<Pdf, String> {
        let pdf = self.lower_pdf(name)?;
        Ok(unwrap_shape_bin(pdf, self.is_binned))
    }

    /// The process `name` of a sum of PDFs with the yield `norm`, or its own if it has one.
    fn lower_component(
        &mut self,
        index: usize,
        name: &str,
        norm: Option<&String>,
        range: Option<&str>,
    ) -> Result<ParamComponent, String> {
        let graph = self.graph;
        let def = graph
            .pdf(name)
            .ok_or_else(|| format!("component PDF '{name}' not found in workspace"))?;
        let (shape, base_yield, range) = match (def, norm) {
            (
                RooPdfDef::ExtendPdf {
                    pdf,
                    norm: own_norm,
                    range_name,
                },
                _,
            ) => {
                let own_range = non_empty(range_name);
                self.check_named_range(name, own_range)?;
                // As in RooFit the coefficient of the sum replaces the yield of the RooExtendPdf (`WS-03`).
                match norm {
                    Some(norm) => (pdf.as_str(), self.real(norm)?, range),
                    None => (pdf.as_str(), self.real(own_norm)?, own_range.or(range)),
                }
            }
            (_, Some(norm)) => (name, self.real(norm)?, range),
            (_, None) if self.contains_multipdf(name) => {
                return Err(format!(
                    "RooMultiPdf '{name}' used inside extended AddPdf without yield"
                ));
            }
            (_, None) => {
                return Err(format!(
                    "PDF '{name}' inside extended AddPdf is not a RooExtendPdf and has no explicit yield"
                ));
            }
        };
        if self.contains_multipdf(shape) {
            return self.lower_multipdf_component(index, shape, base_yield, range);
        }
        let pdf = self.lower_shape(shape)?;
        let yield_ref = self.full_range_yield(name, &pdf, base_yield, range)?;
        let mut component = self.component(name, pdf, yield_ref);
        component.is_signal |= self.is_signal(shape, &component.yield_ref);
        Ok(component)
    }

    /// Whether the PDF `name` is or contains a `RooMultiPdf`.
    pub(super) fn contains_multipdf(&self, name: &str) -> bool {
        let mut open = vec![name];
        let mut seen = std::collections::HashSet::new();
        while let Some(name) = open.pop() {
            match self.graph.pdf(name) {
                Some(RooPdfDef::MultiPdf { .. }) => return true,
                Some(def) if seen.insert(name) => open.extend(child_pdf_names(def)),
                _ => {}
            }
        }
        false
    }

    /// Checks of a `RooAddPdf` with yields, before anything goes into the model.
    fn check_extended_sum(
        &self,
        name: &str,
        pdfs: &[String],
        coeffs: &[String],
        range: Option<&str>,
    ) -> Result<(), String> {
        self.check_named_range(name, range)?;
        if pdfs.is_empty() {
            return Err(format!("extended RooAddPdf '{name}' has no components"));
        }
        if !coeffs.is_empty() && coeffs.len() != pdfs.len() {
            return Err(format!(
                "extended RooAddPdf '{name}' has {} PDFs and {} coefficients",
                pdfs.len(),
                coeffs.len()
            ));
        }
        Ok(())
    }

    /// The expected number of events of the PDF `name` if it has one: from a `RooExtendPdf`, a sum
    /// with yields, or the only factor of a product with a yield (as
    /// `RooProdPdf::expectedEvents`, `WS-09`).
    fn extended_yield(
        &mut self,
        name: &str,
        open: &mut Vec<String>,
    ) -> Result<Option<ParamRef>, String> {
        check_acyclic(open, name, "PDF reference", MAX_NESTED_SHAPES)?;
        let graph = self.graph;
        let def = graph
            .pdf(name)
            .ok_or_else(|| format!("PDF '{name}' not found in workspace"))?;
        open.push(name.to_string());
        let yield_ref = match def {
            RooPdfDef::ExtendPdf {
                pdf,
                norm,
                range_name,
            } => {
                let norm = self.real(norm)?;
                Some(self.yield_of_part(name, pdf, norm, non_empty(range_name))?)
            }
            RooPdfDef::AddPdf {
                pdfs,
                coeffs,
                extended: true,
                ref_coef_range_name,
                ..
            } => {
                let range = non_empty(ref_coef_range_name);
                self.check_extended_sum(name, pdfs, coeffs, range)?;
                let mut terms = Vec::with_capacity(pdfs.len());
                for (k, pdf) in pdfs.iter().enumerate() {
                    let term = match coeffs.get(k) {
                        Some(norm) => {
                            let norm = self.real(norm)?;
                            self.yield_of_part(name, pdf, norm, range)?
                        }
                        None => self.extended_yield(pdf, open)?.ok_or_else(|| {
                            format!(
                                "extended RooAddPdf '{name}' component '{pdf}' is not extendable and has no explicit yield"
                            )
                        })?,
                    };
                    terms.push(LoweredExpr::from(term));
                }
                Some(LoweredExpr::sum(terms).into_param_ref())
            }
            RooPdfDef::RealSumPdf { extended: true, .. } => self.lower_real_sum(name, def)?.1,
            RooPdfDef::ProdPdf {
                pdfs,
                conditional_obs,
            } => {
                let is_factor = |child: &&String| {
                    conditional_obs.iter().any(|(name, _)| name == *child)
                        || !self.is_constraint_pdf(child, &self.obs.names)
                };
                let factors: Vec<String> = pdfs.iter().filter(is_factor).cloned().collect();
                let what = || format!("RooProdPdf '{name}'");
                self.yield_of_product(&factors, what, open)?
            }
            _ => None,
        };
        open.pop();
        Ok(yield_ref)
    }

    fn yield_of_product(
        &mut self,
        factors: &[String],
        what: impl Fn() -> String,
        open: &mut Vec<String>,
    ) -> Result<Option<ParamRef>, String> {
        let mut found: Option<(&String, ParamRef)> = None;
        for factor in factors {
            let Some(yield_ref) = self.extended_yield(factor, open)? else {
                continue;
            };
            if let Some((other, _)) = found {
                return Err(format!(
                    "{} has multiple extendable factors ('{other}' and '{factor}'); at most one extendable factor is supported",
                    what()
                ));
            }
            found = Some((factor, yield_ref));
        }
        Ok(found.map(|(_, yield_ref)| yield_ref))
    }

    /// The yield of the PDF `part` of `owner` in the full range, `norm` being the one in `range`.
    fn yield_of_part(
        &mut self,
        owner: &str,
        part: &str,
        norm: ParamRef,
        range: Option<&str>,
    ) -> Result<ParamRef, String> {
        if range.is_none() {
            return Ok(norm);
        }
        let pdf = self.lower_pdf(part)?;
        self.full_range_yield(owner, &pdf, norm, range)
    }

    /// `norm` events of `pdf` in the named range as the number in the full range (`WS-08`).
    pub(super) fn full_range_yield(
        &self,
        owner: &str,
        pdf: &Pdf,
        norm: ParamRef,
        range: Option<&str>,
    ) -> Result<ParamRef, String> {
        let Some(range) = range else {
            return Ok(norm);
        };
        let ratio = ParamRef::PdfIntegralRatio {
            pdf: Box::new(pdf.clone()),
            num_ranges: vec![self.obs.bounds.clone()],
            den_ranges: self.named_ranges(owner, range)?,
        };
        Ok(scaled_product(&norm, &ratio, 1.0))
    }

    /// Fails if `range` is given and not there.
    pub(super) fn check_named_range(&self, owner: &str, range: Option<&str>) -> Result<(), String> {
        range.map_or(Ok(()), |range| self.named_ranges(owner, range).map(drop))
    }

    /// The parts of the space of observables in the ranges `ranges` ("sig_win", "low,high") of the
    /// first one (`WS-08`).
    pub(super) fn named_ranges(
        &self,
        owner: &str,
        ranges: &str,
    ) -> Result<Vec<Vec<(f64, f64)>>, String> {
        let (Some(observable), Some(&(lo, hi))) = (self.obs.names.first(), self.obs.bounds.first())
        else {
            return Err(format!(
                "PDF '{owner}' specifies named range '{ranges}' but channel has no primary observable"
            ));
        };
        let mut domains = Vec::new();
        for name in ranges.split(',').map(str::trim).filter(|s| !s.is_empty()) {
            let (from, to) = self.graph.named_range(observable, name).ok_or_else(|| {
                format!(
                    "PDF '{owner}' references undefined named range '{name}' on observable '{observable}'"
                )
            })?;
            let inside = (from.max(lo), to.min(hi));
            if !inside.0.is_finite() || !inside.1.is_finite() || inside.1 <= inside.0 {
                return Err(format!(
                    "PDF '{owner}' named range '{name}' ([{from}, {to}]) does not overlap observable '{observable}' domain [{lo}, {hi}]"
                ));
            }
            let mut domain = self.obs.bounds.clone();
            domain[0] = inside;
            domains.push(domain);
        }
        if domains.is_empty() {
            return Err(format!("PDF '{owner}' specifies an empty range name"));
        }
        Ok(domains)
    }
}

/// `P(X > floor(x_max) | mu)` of a Poisson distribution.
fn poisson_tail(mu: f64, x_max: f64) -> f64 {
    if x_max < 0.0 {
        return 1.0;
    }
    if x_max > mu + 12.0 * mu.sqrt() + 40.0 {
        return 0.0;
    }
    let k_max = x_max.floor().min(100_000.0) as usize;
    let log_mu = mu.ln();
    let mut log_factorial = 0.0_f64;
    let mut cdf = 0.0_f64;
    for k in 0..=k_max {
        if k > 0 {
            log_factorial += (k as f64).ln();
        }
        cdf += (-mu + (k as f64) * log_mu - log_factorial).exp();
    }
    (1.0 - cdf).max(0.0)
}
