//! Combine's vertical interpolation between histogram PDFs (`FastVerticalInterpHistPdf2`).

use super::context::LowerCtx;
use super::templates::{
    active_morphs, bin_widths, exp_morph, shift_of_bin, value_at, BinnedTemplate,
};
use crate::pdfs::{FastVerticalInterpHist2DPdf, ParamRef, Pdf, VerticalMorphBin};
use crate::workspace::graph::{RooDataHistDef, RooPdfDef, MAX_2D_TEMPLATE_BINS};

/// Bin edges and densities.
type Histogram = (Vec<f64>, Vec<f64>);

/// Densities on a grid, bin `(ix, iy)` at `ix * ny + iy`.
struct Histogram2D {
    x_edges: Vec<f64>,
    y_edges: Vec<f64>,
    densities: Vec<f64>,
}

impl Histogram2D {
    fn shape(&self) -> (usize, usize) {
        (self.x_edges.len() - 1, self.y_edges.len() - 1)
    }
}

impl LowerCtx<'_> {
    pub(super) fn lower_vertical_interp_hist(
        &mut self,
        name: &str,
        def: &RooPdfDef,
    ) -> Result<Pdf, String> {
        let RooPdfDef::FastVerticalInterpHistPdf {
            x,
            coefs,
            funcs,
            smooth_region,
            smooth_algo,
            inline_edges,
            inline_nominal,
            inline_morph_diffs,
            inline_morph_sums,
        } = def
        else {
            return Err(format!("PDF '{name}' is no FastVerticalInterpHistPdf"));
        };
        let owner = format!("FastVerticalInterpHistPdf '{name}'");
        let obs_idx = self.observable(name, x)?;
        let thetas = self.reals(coefs)?;
        let logarithmic = *smooth_algo < 0;

        // for every parameter the difference and the sum of its shifts in all bins
        let mut shifts: Vec<Vec<(f64, f64)>> = Vec::with_capacity(coefs.len());
        let (bin_edges, nominal);
        if inline_nominal.is_empty() {
            check_template_count(&owner, "_coefList", funcs, coefs)?;
            (bin_edges, nominal) = self.template_densities(&owner, &funcs[0], x)?;
            for (k, pair) in funcs[1..].chunks_exact(2).enumerate() {
                let (_, up) = self.template_densities(&owner, &pair[0], x)?;
                let (_, down) = self.template_densities(&owner, &pair[1], x)?;
                if up.len() != nominal.len() || down.len() != nominal.len() {
                    return Err(format!(
                        "{owner} morph {k} template bin count ({} / {}) != nominal ({})",
                        up.len(),
                        down.len(),
                        nominal.len()
                    ));
                }
                let bins = nominal.iter().zip(up.iter().zip(&down));
                let shift = |(&n, (&up, &down))| shift_of_bin(n, up, down, logarithmic);
                shifts.push(bins.map(shift).collect());
            }
        } else {
            (bin_edges, nominal) = (inline_edges.clone(), inline_nominal.clone());
            if bin_edges.len() != nominal.len() + 1 {
                return Err(format!(
                    "{owner}: edges length ({}) != nominal.len() + 1 ({})",
                    bin_edges.len(),
                    nominal.len() + 1
                ));
            }
            let (diffs, sums) = (inline_morph_diffs, inline_morph_sums);
            if diffs.len() != coefs.len() || sums.len() != coefs.len() {
                return Err(format!(
                    "{owner}: morph arrays ({}, {}) do not match coefs ({})",
                    diffs.len(),
                    sums.len(),
                    coefs.len()
                ));
            }
            for (diffs, sums) in diffs.iter().zip(sums) {
                let bins = 0..nominal.len();
                let shift = |bin| (value_at(diffs, bin), value_at(sums, bin));
                shifts.push(bins.map(shift).collect());
            }
        }

        let active = self.graph.active_bins(name).unwrap_or(nominal.len());
        let widths = bin_widths(&bin_edges);
        let mut bin_yields = Vec::with_capacity(nominal.len());
        for (bin, (&content, &width)) in nominal.iter().zip(&widths).enumerate().take(active) {
            let shifts = thetas.iter().zip(&shifts);
            let morphs = active_morphs(shifts.map(|(t, shifts)| (t, shifts[bin].0, shifts[bin].1)));
            bin_yields.push(if logarithmic && content <= 0.0 {
                ParamRef::Const(0.0)
            } else if morphs.is_empty() {
                ParamRef::Const(content.max(0.0) * width)
            } else if logarithmic {
                exp_morph(content, morphs, *smooth_region, width)
            } else {
                ParamRef::VerticalMorph(Box::new(VerticalMorphBin {
                    nominal: content,
                    morphs,
                    smooth_region: *smooth_region,
                    floor: if content > 0.0 { 1e-9 } else { 0.0 },
                    scale: width,
                }))
            });
        }
        bin_yields.resize(nominal.len(), ParamRef::Const(0.0));
        BinnedTemplate {
            obs_idx,
            bin_edges,
            bin_yields,
        }
        .into_pdf()
    }

    /// The histogram PDF `template` as densities, or any other PDF integrated over the bins of `x`.
    fn template_densities(
        &mut self,
        owner: &str,
        template: &str,
        x: &str,
    ) -> Result<Histogram, String> {
        if let Some((data_hist, hist)) = self.hist_pdf_data(owner, template)? {
            let edges = hist
                .bin_edges
                .first()
                .ok_or_else(|| format!("{owner}: RooDataHist '{data_hist}' has no bin edges"))?;
            let n_bins = edges.len().saturating_sub(1);
            if n_bins == 0 || hist.weights.len() != n_bins {
                return Err(format!(
                    "{owner}: RooDataHist '{data_hist}' weights ({}) != n_bins ({n_bins})",
                    hist.weights.len()
                ));
            }
            let total: f64 = hist.weights.iter().map(|&w| w.max(0.0)).sum();
            let norm = if total > 0.0 { total } else { 1.0 };
            let bins = hist.weights.iter().zip(edges.windows(2));
            let densities = bins.map(|(&w, bin)| w.max(0.0) / (norm * (bin[1] - bin[0])));
            return Ok((edges.clone(), densities.collect()));
        }

        let edges = self.variable_edges(x)?;
        if edges.len() < 2 {
            return Err(format!(
                "{owner}: template '{template}' requires valid 1D binning on '{x}'"
            ));
        }
        let pdf = self.lower_pdf(template)?;
        let initial = &self.build.model.initial;
        let (events, _) = pdf.bin_integrals_opt_grad(&edges, initial, false)?;
        let bins = events.iter().zip(edges.windows(2));
        let densities = bins
            .map(|(&p, bin)| p.max(0.0) / (bin[1] - bin[0]))
            .collect();
        Ok((edges, densities))
    }

    /// Name and content of the histogram behind `template` if that is a `RooHistPdf`.
    fn hist_pdf_data(
        &self,
        owner: &str,
        template: &str,
    ) -> Result<Option<(&str, &RooDataHistDef)>, String> {
        let Some(RooPdfDef::HistPdf { data_hist, .. }) = self.graph.pdf(template) else {
            return Ok(None);
        };
        let hist = self.graph.datahist(data_hist).ok_or_else(|| {
            format!("{owner}: template '{template}' references missing RooDataHist '{data_hist}'")
        })?;
        Ok(Some((data_hist, hist)))
    }

    pub(super) fn lower_vertical_interp_hist_2d(
        &mut self,
        name: &str,
        def: &RooPdfDef,
    ) -> Result<Pdf, String> {
        let RooPdfDef::FastVerticalInterpHistPdf2D {
            x,
            y,
            coefs,
            funcs,
            smooth_region,
            smooth_algo,
            conditional,
            inline_x_edges,
            inline_y_edges,
            inline_nominal,
            inline_morph_diffs,
            inline_morph_sums,
        } = def
        else {
            return Err(format!("PDF '{name}' is no FastVerticalInterpHistPdf2D"));
        };
        let owner = format!("FastVerticalInterpHistPdf2D '{name}'");
        let (obs_x, obs_y) = (self.observable(name, x)?, self.observable(name, y)?);
        let morph_params = self.reals(coefs)?;

        if !inline_nominal.is_empty() {
            if inline_x_edges.len() < 2 || inline_y_edges.len() < 2 {
                return Err(format!(
                    "{owner} inline template requires >= 2 x_edges and y_edges"
                ));
            }
            let n_bins = (inline_x_edges.len() - 1).saturating_mul(inline_y_edges.len() - 1);
            if n_bins > MAX_2D_TEMPLATE_BINS {
                return Err(format!(
                    "{owner} 2D bin count {n_bins} exceeds limit {MAX_2D_TEMPLATE_BINS}"
                ));
            }
            let pdf = FastVerticalInterpHist2DPdf {
                obs_x,
                obs_y,
                x_edges: inline_x_edges.clone(),
                y_edges: inline_y_edges.clone(),
                nominal: inline_nominal.clone(),
                morph_params,
                morph_diffs: inline_morph_diffs.clone(),
                morph_sums: inline_morph_sums.clone(),
                smooth_region: *smooth_region,
                smooth_algo: *smooth_algo,
                conditional: *conditional,
                min_bin_density: 1e-9,
            };
            pdf.validate()?;
            return Ok(Pdf::FastVerticalInterpHist2D(pdf));
        }

        check_template_count(&owner, "_coefList length", funcs, coefs)?;
        let nominal = self.template_densities_2d(&owner, &funcs[0], (x, obs_x), (y, obs_y))?;
        let (nx, ny) = nominal.shape();
        let mut up_and_down = Vec::with_capacity(coefs.len());
        for (k, pair) in funcs[1..].chunks_exact(2).enumerate() {
            let up = self.template_densities_2d(&owner, &pair[0], (x, obs_x), (y, obs_y))?;
            let down = self.template_densities_2d(&owner, &pair[1], (x, obs_x), (y, obs_y))?;
            if up.shape() != (nx, ny) || down.shape() != (nx, ny) {
                let ((up_x, up_y), (down_x, down_y)) = (up.shape(), down.shape());
                return Err(format!(
                    "{owner} morph {k} template binning ({up_x}x{up_y} / {down_x}x{down_y}) does not match nominal ({nx}x{ny})"
                ));
            }
            up_and_down.push((up.densities, down.densities));
        }
        FastVerticalInterpHist2DPdf::from_densities(
            obs_x,
            obs_y,
            nominal.x_edges,
            nominal.y_edges,
            nominal.densities,
            morph_params,
            up_and_down,
            *smooth_region,
            *smooth_algo,
            *conditional,
        )
        .map(Pdf::FastVerticalInterpHist2D)
    }

    /// The same as [`Self::template_densities`] in two observables, which are given with their
    /// indices. A PDF that is no histogram is evaluated in the centers of the bins.
    fn template_densities_2d(
        &mut self,
        owner: &str,
        template: &str,
        (x, obs_x): (&str, usize),
        (y, obs_y): (&str, usize),
    ) -> Result<Histogram2D, String> {
        if let Some((data_hist, hist)) = self.hist_pdf_data(owner, template)? {
            let ([first, second], [first_edges, second_edges]) =
                (hist.observables.as_slice(), hist.bin_edges.as_slice())
            else {
                return Err(format!(
                    "{owner}: template '{template}' RooDataHist '{data_hist}' has {} observables (expected 2)",
                    hist.observables.len()
                ));
            };
            let transposed = first != x || second != y;
            if transposed && (first != y || second != x) {
                return Err(format!(
                    "{owner}: template '{template}' RooDataHist '{data_hist}' observables {:?} do not match ({x}, {y})",
                    hist.observables
                ));
            }
            let (x_edges, y_edges) = if transposed {
                (second_edges, first_edges)
            } else {
                (first_edges, second_edges)
            };
            let nx = x_edges.len().saturating_sub(1);
            let ny = y_edges.len().saturating_sub(1);
            let n_bins = nx.saturating_mul(ny);
            if n_bins == 0 || n_bins > MAX_2D_TEMPLATE_BINS {
                return Err(format!("{owner}: invalid 2D template bin count {n_bins}"));
            }
            if hist.weights.len() != n_bins {
                return Err(format!(
                    "{owner}: RooDataHist '{data_hist}' weight length {} != {nx}*{ny}",
                    hist.weights.len()
                ));
            }
            let mut densities = Vec::with_capacity(n_bins);
            for (ix, x_bin) in x_edges.windows(2).enumerate() {
                for (iy, y_bin) in y_edges.windows(2).enumerate() {
                    let stored = if transposed {
                        iy * nx + ix
                    } else {
                        ix * ny + iy
                    };
                    let area = (x_bin[1] - x_bin[0]) * (y_bin[1] - y_bin[0]);
                    densities.push(hist.weights[stored].max(0.0) / area);
                }
            }
            return Ok(Histogram2D {
                x_edges: x_edges.clone(),
                y_edges: y_edges.clone(),
                densities,
            });
        }

        let (x_edges, y_edges) = (self.variable_edges(x)?, self.variable_edges(y)?);
        let nx = x_edges.len().saturating_sub(1);
        let ny = y_edges.len().saturating_sub(1);
        let n_bins = nx.saturating_mul(ny);
        if n_bins == 0 || n_bins > MAX_2D_TEMPLATE_BINS {
            return Err(format!(
                "{owner}: template '{template}' requires valid 2D binning on ({x}, {y}) (got {nx}x{ny})"
            ));
        }
        let pdf = self.lower_pdf(template)?;
        let (bounds, initial) = (&self.obs.bounds, &self.build.model.initial);
        let mut event = vec![0.0; bounds.len()];
        let mut densities = Vec::with_capacity(n_bins);
        for x_bin in x_edges.windows(2) {
            event[obs_x] = 0.5 * (x_bin[0] + x_bin[1]);
            for y_bin in y_edges.windows(2) {
                event[obs_y] = 0.5 * (y_bin[0] + y_bin[1]);
                let density = pdf.eval_norm(&event, bounds, initial).unwrap_or(0.0);
                densities.push(if density.is_finite() && density > 0.0 {
                    density
                } else {
                    0.0
                });
            }
        }
        Ok(Histogram2D {
            x_edges,
            y_edges,
            densities,
        })
    }
}

/// Fails unless there is a nominal template and two for every coefficient.
fn check_template_count(
    owner: &str,
    coefs_name: &str,
    funcs: &[String],
    coefs: &[String],
) -> Result<(), String> {
    let expected = 1 + 2 * coefs.len();
    if funcs.len() != expected {
        return Err(format!(
            "{owner}: _funcList length ({}) != 1 + 2 * {coefs_name} ({expected})",
            funcs.len()
        ));
    }
    Ok(())
}
