//! `RooMultiPdf`: components with a choice of PDFs, which the category of the `RooMultiPdf` makes.

use std::collections::{BTreeSet, HashMap, HashSet};

use super::context::{check_acyclic, Build, LowerCtx, MAX_NESTED_SHAPES};
use super::pdfs::{non_empty, product_pdf, unwrap_shape_bin};
use super::{CompiledCandidate, CompiledDiscreteSlot};
use crate::parametric::{ParamComponent, ParametricChannel};
use crate::pdfs::{ParamRef, Pdf, ProdFactor, ProdPdf};
use crate::workspace::graph::RooPdfDef;

/// Most combinations of candidates that one component can have.
const MAX_BRANCHES: usize = 4096;

/// A PDF with one candidate chosen for every `RooMultiPdf` below it.
struct Branch {
    name: String,
    pdf: Pdf,
    yield_ref: Option<ParamRef>,
    /// Sum of the penalties of the candidates.
    penalty: f64,
    /// All candidates are the active ones of the workspace.
    is_default: bool,
}

impl Branch {
    fn into_candidate(self) -> CompiledCandidate {
        CompiledCandidate {
            name: self.name,
            pdf: self.pdf,
            yield_ref: self.yield_ref,
            n_params: Some(self.penalty),
            own_params: Vec::new(),
        }
    }
}

/// One branch of every part of a PDF.
struct Combination<'b> {
    parts: Vec<&'b Branch>,
    /// Names of the branches of the parts that have a choice.
    names: Vec<&'b str>,
    penalty: f64,
    is_default: bool,
}

impl Combination<'_> {
    /// `pdf` as the branch of the PDF `name` that belongs to this combination.
    fn into_branch(self, name: &str, separator: &str, pdf: Pdf) -> Branch {
        Branch {
            name: if self.names.is_empty() {
                name.to_string()
            } else {
                format!("{name}[{}]", self.names.join(separator))
            },
            pdf,
            yield_ref: None,
            penalty: self.penalty,
            is_default: self.is_default,
        }
    }
}

/// All combinations of the branches of `parts`, the last part changing fastest.
fn combinations<'b>(parts: &'b [Vec<Branch>], owner: &str) -> Result<Vec<Combination<'b>>, String> {
    let mut all = vec![Combination {
        parts: Vec::new(),
        names: Vec::new(),
        penalty: 0.0,
        is_default: true,
    }];
    for branches in parts {
        if all.len().saturating_mul(branches.len()) > MAX_BRANCHES {
            return Err(format!(
                "nested {owner} exceeds {MAX_BRANCHES} expanded combinations"
            ));
        }
        let has_choice = branches.len() > 1;
        let extend = |chosen: &Combination<'b>, branch: &'b Branch| Combination {
            parts: [chosen.parts.as_slice(), &[branch]].concat(),
            names: if has_choice {
                [chosen.names.as_slice(), &[&branch.name]].concat()
            } else {
                chosen.names.clone()
            },
            penalty: chosen.penalty + branch.penalty,
            is_default: chosen.is_default && branch.is_default,
        };
        all = all
            .iter()
            .flat_map(|chosen| branches.iter().map(|branch| extend(chosen, branch)))
            .collect();
    }
    Ok(all)
}

fn add_category(categories: &mut Vec<String>, category: &str) {
    if !categories.iter().any(|known| known == category) {
        categories.push(category.to_string());
    }
}

impl LowerCtx<'_> {
    /// The component `name`, a PDF with a `RooMultiPdf` in it, with `norm` events in `range`.
    pub(super) fn lower_multipdf_component(
        &mut self,
        component_idx: usize,
        name: &str,
        norm: ParamRef,
        range: Option<&str>,
    ) -> Result<ParamComponent, String> {
        let graph = self.graph;
        let mut slot = CompiledDiscreteSlot {
            index_name: String::new(),
            channel_idx: self.build.model.channels.len(),
            component_idx,
            correction: 1.0,
            candidates: Vec::new(),
            default_index: 0,
        };
        match graph.pdf(name) {
            Some(RooPdfDef::MultiPdf {
                cat,
                pdfs,
                correction,
                per_pdf_corrections,
            }) if !pdfs.iter().any(|pdf| self.contains_multipdf(pdf)) => {
                slot.index_name = cat.clone();
                slot.correction = *correction;
                slot.default_index = self.active_candidate(name, cat, pdfs)?;
                for (k, candidate) in pdfs.iter().enumerate() {
                    let (pdf, yield_ref) = self.lower_part(candidate, self.is_binned)?;
                    slot.candidates.push(CompiledCandidate {
                        name: candidate.clone(),
                        pdf,
                        yield_ref,
                        n_params: per_pdf_corrections.get(k).copied(),
                        own_params: Vec::new(),
                    });
                }
            }
            _ => {
                let mut categories = Vec::new();
                let branches = self.branches(name, self.is_binned, &mut categories)?;
                slot.index_name = categories.join("__");
                slot.default_index = branches.iter().position(|b| b.is_default).unwrap_or(0);
                slot.candidates = branches.into_iter().map(Branch::into_candidate).collect();
            }
        }
        if range.is_some() {
            for candidate in &mut slot.candidates {
                if candidate.yield_ref.is_none() {
                    let norm = norm.clone();
                    let yield_ref = self.full_range_yield(name, &candidate.pdf, norm, range)?;
                    candidate.yield_ref = Some(yield_ref);
                }
            }
        }
        self.add_discrete_slot(name, slot, norm)
    }

    /// The component of a channel with the density `factors[0] * factors[1] * ...`.
    pub(super) fn lower_multipdf_product(
        &mut self,
        factors: &[String],
        norm: ParamRef,
    ) -> Result<ParamComponent, String> {
        let mut categories = Vec::new();
        let mut parts = Vec::with_capacity(factors.len());
        for factor in factors {
            parts.push(self.branches(factor, false, &mut categories)?);
        }
        let mut candidates = Vec::new();
        let mut default_index = 0;
        for (k, chosen) in combinations(&parts, "channel RooProdPdf")?
            .into_iter()
            .enumerate()
        {
            if chosen.is_default {
                default_index = k;
            }
            let factors = chosen.parts.iter().map(|branch| ProdFactor {
                pdf: branch.pdf.clone(),
                conditional_obs: None,
            });
            candidates.push(CompiledCandidate {
                name: chosen.names.join("*"),
                pdf: Pdf::Prod(ProdPdf::new(factors.collect())),
                yield_ref: None,
                n_params: Some(chosen.penalty),
                own_params: Vec::new(),
            });
        }
        let slot = CompiledDiscreteSlot {
            index_name: categories.join("__"),
            channel_idx: self.build.model.channels.len(),
            component_idx: 0,
            correction: 1.0,
            candidates,
            default_index,
        };
        self.add_discrete_slot(&factors.join("_x_"), slot, norm)
    }

    /// Add `slot`; returns its component with the default candidate.
    fn add_discrete_slot(
        &mut self,
        name: &str,
        slot: CompiledDiscreteSlot,
        norm: ParamRef,
    ) -> Result<ParamComponent, String> {
        let active = &slot.candidates[slot.default_index];
        let yield_ref = active.yield_ref.clone().unwrap_or(norm);
        let component = self.component(name, active.pdf.clone(), yield_ref);
        let choice = (slot.index_name.clone(), slot.default_index);
        self.build.model.discrete_indices.push(choice);
        self.build.discrete_slots.push(slot);
        Ok(component)
    }

    /// Position of the candidate that the category `cat` of the `RooMultiPdf` `name` selects.
    fn active_candidate(&self, name: &str, cat: &str, pdfs: &[String]) -> Result<usize, String> {
        if pdfs.is_empty() {
            return Err(format!("RooMultiPdf '{name}' has no candidate PDFs"));
        }
        let Some(category) = self.cats.get(cat) else {
            return Ok(0);
        };
        let state = category
            .states
            .iter()
            .position(|(_, index)| *index == category.index);
        state
            .or_else(|| usize::try_from(category.index).ok())
            .filter(|position| *position < pdfs.len())
            .ok_or_else(|| {
                format!(
                    "RooMultiPdf '{name}' category '{cat}' active index {} is out of range for {} candidates",
                    category.index,
                    pdfs.len()
                )
            })
    }

    /// All branches of the PDF `name` (`WS-05`); `categories` collects what they depend on.
    ///
    /// `unwrap` takes the bins away that a `ParametricShapeBinPdf` puts around the PDF.
    fn branches(
        &mut self,
        name: &str,
        unwrap: bool,
        categories: &mut Vec<String>,
    ) -> Result<Vec<Branch>, String> {
        if !self.contains_multipdf(name) {
            return Ok(vec![Branch {
                name: name.to_string(),
                pdf: unwrap_shape_bin(self.lower_pdf(name)?, unwrap),
                yield_ref: None,
                penalty: 0.0,
                is_default: true,
            }]);
        }
        check_acyclic(&self.open_pdfs, name, "PDF reference", MAX_NESTED_SHAPES)?;
        let def = self.find_pdf(name)?;
        self.open_pdfs.push(name.to_string());
        let mut branches = Vec::new();
        match def {
            RooPdfDef::MultiPdf {
                cat,
                pdfs,
                correction,
                per_pdf_corrections,
            } => {
                let active = self.active_candidate(name, cat, pdfs)?;
                add_category(categories, cat);
                for (k, candidate) in pdfs.iter().enumerate() {
                    let first = branches.len();
                    if self.contains_multipdf(candidate) {
                        for mut branch in self.branches(candidate, unwrap, categories)? {
                            branch.name = format!("{candidate}/{}", branch.name);
                            branches.push(branch);
                        }
                    } else {
                        let (pdf, yield_ref) = self.lower_part(candidate, unwrap)?;
                        let n_params = per_pdf_corrections.get(k).copied();
                        let n_params = n_params.unwrap_or_else(|| self.free_shape_params(&pdf));
                        branches.push(Branch {
                            name: candidate.clone(),
                            pdf,
                            yield_ref,
                            penalty: *correction * n_params,
                            is_default: true,
                        });
                    }
                    for branch in &mut branches[first..] {
                        branch.is_default &= k == active;
                    }
                    if branches.len() > MAX_BRANCHES {
                        return Err(format!(
                            "nested RooMultiPdf '{name}' exceeds {MAX_BRANCHES} expanded candidate combinations"
                        ));
                    }
                }
            }
            RooPdfDef::ExtendPdf {
                pdf,
                norm,
                range_name,
            } => {
                let norm = self.real(norm)?;
                branches = self.branches(pdf, unwrap, categories)?;
                for branch in &mut branches {
                    let (norm, range) = (norm.clone(), non_empty(range_name));
                    let yield_ref = self.full_range_yield(name, &branch.pdf, norm, range)?;
                    branch.yield_ref = Some(yield_ref);
                }
            }
            RooPdfDef::ParametricShapeBinPdf {
                pdf,
                observable,
                bin_edges,
            } => {
                for branch in self.branches(pdf, false, categories)? {
                    let pdf = self.shape_bin(branch.pdf, observable, bin_edges)?;
                    branches.push(Branch {
                        pdf: unwrap_shape_bin(pdf, unwrap),
                        ..branch
                    });
                }
            }
            RooPdfDef::FftConv { pdf1, pdf2, .. } => {
                let parts = [
                    self.branches(pdf1, false, categories)?,
                    self.branches(pdf2, false, categories)?,
                ];
                for chosen in combinations(&parts, &format!("RooFFTConvPdf '{name}'"))? {
                    let (left, right) = (chosen.parts[0], chosen.parts[1]);
                    let pdf = self.convolution(name, def, left.pdf.clone(), right.pdf.clone())?;
                    branches.push(Branch {
                        name: format!("{}*{}", left.name, right.name),
                        ..chosen.into_branch(name, "*", pdf)
                    });
                }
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
                let mut parts = Vec::with_capacity(pdfs.len());
                for pdf in pdfs {
                    parts.push(self.branches(pdf, false, categories)?);
                }
                let weights = self.sum_weights(coeffs, *extended, *recursive, range)?;
                for chosen in combinations(&parts, &format!("RooAddPdf '{name}'"))? {
                    let parts = chosen.parts.iter();
                    let parts = parts.map(|b| (b.pdf.clone(), b.yield_ref.clone()));
                    let pdf = self.sum_pdf(name, &weights, parts.collect())?;
                    branches.push(chosen.into_branch(name, "+", pdf));
                }
            }
            RooPdfDef::ProdPdf {
                pdfs,
                conditional_obs,
            } => {
                let mut parts = Vec::with_capacity(pdfs.len());
                let mut conditions = Vec::with_capacity(pdfs.len());
                for factor in pdfs {
                    if self.is_physics_factor(factor, conditional_obs)? {
                        conditions.push(self.condition(name, factor, conditional_obs)?);
                        parts.push(self.branches(factor, false, categories)?);
                    }
                }
                for chosen in combinations(&parts, &format!("RooProdPdf '{name}'"))? {
                    let factors = chosen.parts.iter().zip(&conditions);
                    let factors = factors.map(|(branch, condition)| ProdFactor {
                        pdf: branch.pdf.clone(),
                        conditional_obs: condition.clone(),
                    });
                    let pdf = unwrap_shape_bin(product_pdf(factors.collect()), unwrap);
                    branches.push(chosen.into_branch(name, "*", pdf));
                }
            }
            _ => {
                return Err(format!(
                    "nested RooMultiPdf inside '{name}' is not supported by this node type"
                ));
            }
        }
        self.open_pdfs.pop();
        Ok(branches)
    }

    /// Number of parameters of `pdf` that are not constant.
    fn free_shape_params(&self, pdf: &Pdf) -> f64 {
        let model = &self.build.model;
        let mut is_constant = vec![false; model.names.len()];
        for &index in &model.constant {
            is_constant[index] = true;
        }
        pdf.n_free_shape_params(Some(&is_constant)) as f64
    }
}

impl Build {
    /// Find the parameters that belong to one candidate only and make those of the candidates
    /// that are not active constant: then the Hessian of the model is not singular.
    pub(super) fn freeze_inactive_candidates(&mut self) {
        if self.discrete_slots.is_empty() {
            return;
        }
        let mut shared = self.params_outside_candidates();
        shared.extend(&self.originally_constant);

        let params_of = |candidate: &CompiledCandidate| {
            let mut params = Vec::new();
            candidate.pdf.collect_params(&mut params);
            if let Some(yield_ref) = &candidate.yield_ref {
                yield_ref.collect_params(&mut params);
            }
            BTreeSet::from_iter(params)
        };
        let mut n_users: HashMap<usize, usize> = HashMap::new();
        for slot in &mut self.discrete_slots {
            for candidate in &mut slot.candidates {
                candidate.own_params = params_of(candidate).into_iter().collect();
                for &param in &candidate.own_params {
                    *n_users.entry(param).or_default() += 1;
                }
            }
        }
        let is_own = |param: &usize| !shared.contains(param) && n_users[param] == 1;
        for slot in &mut self.discrete_slots {
            for candidate in &mut slot.candidates {
                candidate.own_params.retain(is_own);
            }
            slot.freeze_all_but(slot.default_index, &mut self.model.constant);
        }
    }

    /// Parameters of anything but the candidates of the discrete slots.
    fn params_outside_candidates(&self) -> HashSet<usize> {
        let model = &self.model;
        let mut params = model.pois.clone();
        params.extend(model.constraints.iter().map(|c| c.index));
        params.extend(model.formula_constraints.iter().flat_map(|c| &c.args));
        for constraint in &model.count_constraints {
            constraint.collect_params(&mut params);
        }
        for constraint in &model.multivar_constraints {
            constraint.collect_params(&mut params);
        }
        let slots = self.discrete_slots.iter();
        let slots: HashSet<_> = slots.map(|s| (s.channel_idx, s.component_idx)).collect();
        for (c, channel) in model.channels.iter().enumerate() {
            match channel {
                ParametricChannel::Unbinned { components, .. }
                | ParametricChannel::BinnedParametric { components, .. } => {
                    for (k, component) in components.iter().enumerate() {
                        component.yield_ref.collect_params(&mut params);
                        if !slots.contains(&(c, k)) {
                            component.pdf.collect_params(&mut params);
                        }
                    }
                }
                ParametricChannel::BinnedTemplate { param_map, .. } => params.extend(param_map),
            }
        }
        params.into_iter().collect()
    }
}
