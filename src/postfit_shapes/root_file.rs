//! Post-fit shapes as an uncompressed ROOT file, laid out as `PostFitShapesFromWorkspace` does.

use std::path::Path;

use hep_root::histogram::BinErrorOption;
use hep_root::write::{Axis, Directory, Histogram, HistogramClass, Options, WriteError};

use super::{ChannelShapes, HistogramData, PostFitShapesSummary};
use crate::diagnostics::ChannelProcessCovariance;
use crate::shapes::BinEdges;

pub(super) fn write(summary: &PostFitShapesSummary, path: &Path) -> Result<(), String> {
    let file = file_of(summary).and_then(|top| top.write_file(path, &Options::default()));
    file.map_err(|e| match e {
        WriteError::Io(io) => format!("{}: {io}", path.display()),
        other => format!("{}: {other}", path.display()),
    })
}

fn file_of(summary: &PostFitShapesSummary) -> Result<Directory, WriteError> {
    let mut top = Directory::new();
    for channel in summary.stages.iter().flat_map(|stage| &stage.channels) {
        top.add_directory(&channel.directory, channel_directory(channel)?)?;
    }
    // once per channel, without the duplicate cycles of `PostFitShapesFromWorkspace`
    let stage = summary
        .stage("postfit")
        .or_else(|| summary.stage("prefit"))
        .filter(|_| summary.covariance);
    for channel in stage.iter().flat_map(|stage| &stage.channels) {
        let name = &channel.channel;
        let names = [format!("{name}_cov"), format!("{name}_cor")];
        for matrix in process_matrices(channel, names, name) {
            top.add_histogram(matrix)?;
        }
    }
    Ok(top)
}

fn channel_directory(channel: &ChannelShapes) -> Result<Directory, WriteError> {
    let directory = &channel.directory;
    let edges = &channel.bin_edges;
    let mut out = Directory::new();
    let mut data = histogram("data_obs", "Observed data", edges, &channel.data_obs);
    data.bin_error_option = BinErrorOption::Poisson;
    out.add_histogram(data)?;
    for process in &channel.processes {
        out.add_histogram(shape(process, &process.name, directory, edges))?;
    }
    for (total, title) in [
        (&channel.total_bkg, "Total background"),
        (&channel.total_sig, "Total signal"),
        (&channel.total_procs, "Total signal+background"),
    ] {
        out.add_histogram(shape(total, title, directory, edges))?;
    }
    if let Some(covariance) = &channel.total_covar {
        let title = format!("Bin-by-bin total covariance in {directory}");
        let mut matrix = matrix_histogram("total_covar", &title, covariance);
        matrix.x_title = "Bin number".into();
        matrix.y_title = "Bin number".into();
        out.add_histogram(matrix)?;
    }
    let names = ["covar".to_string(), "correl".to_string()];
    for matrix in process_matrices(channel, names, directory) {
        out.add_histogram(matrix)?;
    }
    Ok(out)
}

/// A predicted shape with physical bin edges and its errors as variances.
fn shape(data: &HistogramData, title: &str, directory: &str, edges: &BinEdges) -> Histogram {
    let variances: Vec<f64> = data.errors.iter().map(|e| e * e).collect();
    let title = format!("{title} in {directory}");
    histogram(&data.name, &title, edges, &data.values)
        .with_variances(&in_root_order(edges, &variances))
}

/// A `TH1D` or `TH2D` with physical bin edges.
fn histogram(name: &str, title: &str, edges: &BinEdges, values: &[f64]) -> Histogram {
    let empty = match edges {
        BinEdges::OneD(x) => {
            Histogram::new(HistogramClass::TH1D, name, title, BinEdges::to_hep_axis(x))
        }
        BinEdges::TwoD { x, y } => Histogram::new_2d(
            HistogramClass::TH2D,
            name,
            title,
            BinEdges::to_hep_axis(x),
            BinEdges::to_hep_axis(y),
        ),
    };
    empty.with_values(&in_root_order(edges, values))
}

/// From Combine's order of the bins of a 2D histogram (y fastest) to ROOT's (x fastest).
fn in_root_order(edges: &BinEdges, values: &[f64]) -> Vec<f64> {
    match edges {
        BinEdges::OneD(_) => values.to_vec(),
        BinEdges::TwoD { x, y } => {
            let (nx, ny) = (x.len() - 1, y.len() - 1);
            let row = |iy: usize| (0..nx).map(move |ix| values[ix * ny + iy]);
            (0..ny).flat_map(row).collect()
        }
    }
}

/// The covariance and the correlation of the yields of a channel's processes, if there are any, with the names
/// `names`; `place` is where they are, for their titles.
fn process_matrices(channel: &ChannelShapes, names: [String; 2], place: &str) -> Vec<Histogram> {
    let of_processes = channel.process_covariance.as_ref();
    let Some(of_processes) = of_processes.filter(|c| !c.processes.is_empty()) else {
        return Vec::new();
    };
    let ChannelProcessCovariance {
        processes,
        covariance,
        correlation,
        ..
    } = of_processes;
    let labels: Vec<(usize, String)> = (1..).zip(processes.iter().cloned()).collect();
    let of_kind = |(name, (kind, matrix)): (String, (&str, &Vec<Vec<f64>>))| {
        let title = format!("Process yield {kind} in {place}");
        let mut out = matrix_histogram(&name, &title, matrix);
        out.labels = [labels.clone(), labels.clone(), Vec::new()];
        out
    };
    let kinds = [("covariance", covariance), ("correlation", correlation)];
    names.into_iter().zip(kinds).map(of_kind).collect()
}

/// A square matrix as a `TH2D` on `[0, n] x [0, n]`.
fn matrix_histogram(name: &str, title: &str, matrix: &[Vec<f64>]) -> Histogram {
    let n = matrix.len().max(1);
    let mut values = vec![0.0; n * n];
    for (x, row) in matrix.iter().enumerate() {
        for (y, &value) in row.iter().enumerate() {
            values[y * n + x] = value;
        }
    }
    let axis = Axis::Fixed {
        bins: n,
        min: 0.0,
        max: n as f64,
    };
    Histogram::new_2d(HistogramClass::TH2D, name, title, axis.clone(), axis).with_values(&values)
}
