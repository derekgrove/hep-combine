//! Data of parametric channels: unbinned events and binned counts.

use std::fmt;

/// Columnar (Structure-of-Arrays) unbinned event dataset supporting 1D, 2D, 3D, and arbitrary
/// multi-dimensional observables (including per-event conditional observables) with optional weights.
#[derive(Debug, Clone, PartialEq)]
pub struct UnbinnedDataset {
    /// Names of each observable column, in column index order (`0..columns.len()`).
    pub observable_names: Vec<String>,
    /// Columnar event coordinates: `columns[d].len() == num_events` for every observable `d`.
    pub columns: Vec<Vec<f64>>,
    /// Optional per-event weights (`weights.len() == num_events`); `None` means unit weight `1.0`.
    pub weights: Option<Vec<f64>>,
    /// Sum of event weights (`num_events as f64` when `weights` is `None`).
    pub sum_weights: f64,
}

impl UnbinnedDataset {
    /// Construct an unweighted 1D unbinned dataset from a single observable column.
    pub fn from_1d(observable_name: impl Into<String>, values: Vec<f64>) -> Result<Self, String> {
        Self::from_columns(vec![observable_name.into()], vec![values])
    }

    /// Construct an unweighted multi-dimensional dataset from named observable columns.
    pub fn from_columns(
        observable_names: Vec<String>,
        columns: Vec<Vec<f64>>,
    ) -> Result<Self, String> {
        let events = Self {
            sum_weights: columns.first().map_or(0, Vec::len) as f64,
            observable_names,
            columns,
            weights: None,
        };
        events.validate()?;
        Ok(events)
    }

    /// Attach per-event weights to this dataset and update `sum_weights`.
    pub fn with_weights(mut self, weights: Vec<f64>) -> Result<Self, String> {
        self.sum_weights = weights.iter().sum();
        self.weights = Some(weights);
        self.validate()?;
        Ok(self)
    }

    /// Number of events in this dataset.
    #[inline]
    pub fn num_events(&self) -> usize {
        self.columns.first().map_or(0, Vec::len)
    }

    /// Number of observable columns in this dataset.
    #[inline]
    pub fn num_observables(&self) -> usize {
        self.columns.len()
    }

    /// Sum of squared weights $\sum_e w_e^2$ (equals `num_events as f64` when unweighted).
    pub fn sum_weights_sq(&self) -> f64 {
        match &self.weights {
            Some(weights) => weights.iter().map(|w| w * w).sum(),
            None => self.num_events() as f64,
        }
    }

    /// Borrow columns as slice references suitable for
    /// [`Pdf::eval_log_norm_batch`](crate::pdfs::Pdf::eval_log_norm_batch).
    pub fn column_slices(&self) -> Vec<&[f64]> {
        self.columns.iter().map(Vec::as_slice).collect()
    }

    /// The numbers of the events within `domain`, inclusive as RooFit's `CutRange`.
    pub(super) fn events_within(&self, domain: &[(f64, f64)]) -> Vec<usize> {
        let is_inside = |&e: &usize| {
            let mut observables = self.columns.iter().zip(domain);
            observables.all(|(column, &(lo, hi))| column[e] >= lo && column[e] <= hi)
        };
        (0..self.num_events()).filter(is_inside).collect()
    }

    /// The events within `domain` and the number of the others.
    pub(super) fn within(&self, domain: &[(f64, f64)]) -> Result<(Self, usize), String> {
        let kept = self.events_within(domain);
        let n_dropped = self.num_events() - kept.len();
        if n_dropped == 0 {
            return Ok((self.clone(), 0));
        }
        let of_kept = |values: &Vec<f64>| kept.iter().map(|&e| values[e]).collect();
        let columns = self.columns.iter().map(of_kept).collect();
        let mut events = Self::from_columns(self.observable_names.clone(), columns)?;
        if let Some(weights) = &self.weights {
            events = events.with_weights(of_kept(weights))?;
        }
        Ok((events, n_dropped))
    }

    /// Validate structural invariants, finite coordinates, finite weights, and `sum_weights` consistency.
    pub fn validate(&self) -> Result<(), String> {
        let Self {
            observable_names: names,
            columns,
            weights,
            sum_weights,
        } = self;
        if names.is_empty() {
            return Err("UnbinnedDataset requires at least one observable".into());
        }
        if names.len() != columns.len() {
            return Err(format!(
                "UnbinnedDataset observable_names length ({}) does not match columns length ({})",
                names.len(),
                columns.len()
            ));
        }
        let n = self.num_events();
        for (d, (name, column)) in names.iter().zip(columns).enumerate() {
            if column.len() != n {
                return Err(format!(
                    "UnbinnedDataset column {d} ('{name}') length ({}) does not match column 0 length ({n})",
                    column.len()
                ));
            }
            if let Some(e) = column.iter().position(|x| !x.is_finite()) {
                return Err(format!(
                    "UnbinnedDataset column {d} ('{name}') has non-finite value {} at event {e}",
                    column[e]
                ));
            }
        }
        let mut sum = n as f64;
        if let Some(weights) = weights {
            if weights.len() != n {
                return Err(format!(
                    "UnbinnedDataset weights length ({}) does not match event count ({n})",
                    weights.len()
                ));
            }
            if let Some(e) = weights.iter().position(|w| !w.is_finite()) {
                return Err(format!(
                    "UnbinnedDataset has non-finite weight {} at event {e}",
                    weights[e]
                ));
            }
            sum = weights.iter().sum();
        }
        let tolerance = 1e-9 * (1.0 + sum.abs().max(sum_weights.abs()));
        if !sum_weights.is_finite() || (sum - sum_weights).abs() > tolerance {
            return Err(format!(
                "UnbinnedDataset sum_weights ({sum_weights}) does not match sum of weights ({sum})"
            ));
        }
        Ok(())
    }
}

/// Checks that bin edges are finite and strictly increasing, and that there is a bin.
pub(super) fn check_bin_edges(owner: fmt::Arguments, edges: &[f64]) -> Result<(), String> {
    if edges.len() < 2 {
        return Err(format!("{owner} requires at least 2 bin edges"));
    }
    let is_bin = |pair: &[f64]| pair[0].is_finite() && pair[1].is_finite() && pair[1] > pair[0];
    match edges.windows(2).find(|pair| !is_bin(pair)) {
        Some(pair) => Err(format!(
            "{owner} bin_edges must be finite and strictly increasing, got {}..{}",
            pair[0], pair[1]
        )),
        None => Ok(()),
    }
}

/// Binned 1D dataset for [`BinnedParametric`](super::ParametricChannel::BinnedParametric)
/// (`RooParametricShapeBinPdf` / `RooDataHist`), supporting arbitrary variable bin edges and optional per-bin `sumw2`.
#[derive(Debug, Clone, PartialEq)]
pub struct BinnedParametricData {
    /// Observable name along the binned axis.
    pub observable_name: String,
    /// Strictly increasing bin edges (length `n_bins + 1`).
    pub bin_edges: Vec<f64>,
    /// Observed (possibly weighted) bin counts (length `n_bins`).
    pub counts: Vec<f64>,
    /// Optional per-bin sum of squared weights (length `n_bins`).
    pub sumw2: Option<Vec<f64>>,
}

impl BinnedParametricData {
    /// Construct and validate a binned parametric dataset with unweighted counts.
    pub fn new(
        observable_name: impl Into<String>,
        bin_edges: Vec<f64>,
        counts: Vec<f64>,
    ) -> Result<Self, String> {
        let data = Self {
            observable_name: observable_name.into(),
            bin_edges,
            counts,
            sumw2: None,
        };
        data.validate()?;
        Ok(data)
    }

    /// Attach per-bin sum-of-squared-weights to this binned dataset.
    pub fn with_sumw2(mut self, sumw2: Vec<f64>) -> Result<Self, String> {
        self.sumw2 = Some(sumw2);
        self.validate()?;
        Ok(self)
    }

    /// Number of bins.
    #[inline]
    pub fn num_bins(&self) -> usize {
        self.counts.len()
    }

    /// Total observed count across all bins.
    pub fn total_count(&self) -> f64 {
        self.counts.iter().sum()
    }

    /// Validate bin edges, counts, and optional `sumw2`.
    pub fn validate(&self) -> Result<(), String> {
        check_bin_edges(format_args!("BinnedParametricData"), &self.bin_edges)?;
        let n_bins = self.bin_edges.len() - 1;
        let per_bin = [
            ("counts", Some(&self.counts)),
            ("sumw2", self.sumw2.as_ref()),
        ];
        for (what, values) in per_bin {
            let Some(values) = values else {
                continue;
            };
            if values.len() != n_bins {
                return Err(format!(
                    "BinnedParametricData {what} length ({}) does not match bin count ({n_bins})",
                    values.len()
                ));
            }
            if let Some(b) = values.iter().position(|v| !v.is_finite() || *v < 0.0) {
                return Err(format!(
                    "BinnedParametricData bin {b} {what} must be finite >= 0, got {}",
                    values[b]
                ));
            }
        }
        Ok(())
    }
}

/// Replacement dataset payload for
/// [`ParametricModel::with_fixed_channel_data`](super::ParametricModel::with_fixed_channel_data).
#[derive(Debug, Clone)]
pub enum ChannelData {
    /// Replacement dataset for an [`Unbinned`](super::ParametricChannel::Unbinned) channel.
    Unbinned(UnbinnedDataset),
    /// Replacement binned counts for a [`BinnedParametric`](super::ParametricChannel::BinnedParametric) channel.
    BinnedParametric(BinnedParametricData),
    /// Replacement bin counts and optional global observables for a
    /// [`BinnedTemplate`](super::ParametricChannel::BinnedTemplate) channel.
    BinnedTemplate {
        n_obs: Vec<f64>,
        gobs: Option<Vec<f64>>,
        bb_gobs: Option<Vec<f64>>,
    },
}
