//! Toys from ROOT files, those of CMS Combine and our own.

use std::collections::HashMap;
use std::io::Read;
use std::path::Path;

use hep_root::columns::Kind;
use hep_root::file::{latest_cycles, Key};
use hep_root::roofit::{DataColumn, DataHist, DataHistAxis, DataSetData, Variable};
use hep_root::{LocalFile, RootFile, Tree};

use super::ToyDataset;
use crate::model::Model;

/// Detect whether `path` begins with ROOT's 4-byte file header (`b"root"`).
fn is_root_file(path: &Path) -> bool {
    let mut magic = [0u8; 4];
    std::fs::File::open(path)
        .and_then(|mut file| file.read_exact(&mut magic))
        .is_ok_and(|()| &magic == b"root")
}

/// Whether `path` is a ROOT file by its name or its content.
pub(super) fn has_root_format(path: &Path) -> bool {
    let extension = path.extension();
    extension.is_some_and(|e| e.eq_ignore_ascii_case("root")) || is_root_file(path)
}

/// Load toy datasets directly from a ROOT file (`toys/toy_N` + optional `toys/toy_N_snapshot`),
/// supporting BOTH CMS Combine's `RooDataSet` / `RooDataHist` + `RooArgSet` layout and
/// `hep-combine`'s native ROOT `TTree` layout (`CLI-14`, `CLI-22`, `hep-root 0.8.0`).
pub fn load_toys_from_root(path: &Path, model: &Model) -> Result<Vec<ToyDataset>, String> {
    let local = LocalFile::open(path)
        .map_err(|e| format!("load_toys_from_root: cannot open {}: {e}", path.display()))?;
    let file = RootFile::open(local).map_err(|e| {
        format!(
            "load_toys_from_root: cannot read ROOT {}: {e}",
            path.display()
        )
    })?;
    let in_folder = file.directory_keys_at("toys").unwrap_or_default();
    let (folder, keys) = if in_folder.is_empty() {
        ("", latest_cycles(file.keys()))
    } else {
        ("toys/", latest_cycles(&in_folder))
    };

    let mut toys: Vec<(usize, &Key)> = Vec::new();
    let mut asimov = None;
    for key in &keys {
        if !["RooDataSet", "RooDataHist", "TTree"].contains(&key.class_name.as_str()) {
            continue;
        }
        if key.name == "toy_asimov" {
            asimov = Some((0, *key));
        } else if let Some(Ok(number)) = key.name.strip_prefix("toy_").map(str::parse) {
            toys.push((number, key));
        }
    }
    toys.sort_by_key(|(number, _)| *number);
    if toys.is_empty() {
        toys.extend(asimov);
    }
    if toys.is_empty() {
        return Err(format!(
            "load_toys_from_root: {} contains no toys/toy_N or toys/toy_asimov datasets",
            path.display()
        ));
    }

    let load = |(position, (number, key)): (usize, (usize, &Key))| {
        let mut toy = ToyDataset {
            seed: 0,
            index: number.checked_sub(1).unwrap_or(position),
            n_obs: Vec::new(),
            gobs: model.gobs.clone(),
            bb_gobs: model.bb_gobs.clone(),
            signal_strength: 0.0,
        };
        let at = format!("{folder}{}", key.name);
        let error = |what: &str, e| format!("{}: cannot read {what} '{at}': {e}", path.display());
        match key.class_name.as_str() {
            "RooDataSet" => {
                let data = file.data_set_at(&at).map_err(|e| error("RooDataSet", e))?;
                toy.n_obs = dataset_counts(&data, model)?;
            }
            "RooDataHist" => {
                let data = file
                    .data_hist_at(&at)
                    .map_err(|e| error("RooDataHist", e))?;
                toy.n_obs = datahist_counts(&data, model)?;
            }
            _ => {
                let tree = file.tree_at(&at).map_err(|e| error("tree", e))?;
                read_counts(&Columns { file: &file, tree }, model, &mut toy)?;
            }
        }
        // the global observables of a frequentist toy
        let snapshot = format!("{}_snapshot", key.name);
        if let Some(key) = keys.iter().find(|key| key.name == snapshot) {
            let at = format!("{folder}{snapshot}");
            match key.class_name.as_str() {
                "RooArgSet" | "RooArgList" => {
                    if let Ok(variables) = file.variables_at(&at) {
                        apply_variables(&variables, model, &mut toy);
                    }
                }
                "TTree" => {
                    if let Ok(tree) = file.tree_at(&at) {
                        read_observables(&Columns { file: &file, tree }, model, &mut toy);
                    }
                }
                _ => {}
            }
        }
        Ok(toy)
    };
    toys.into_iter().enumerate().map(load).collect()
}

/// The columns of a tree.
struct Columns<'a> {
    file: &'a RootFile<LocalFile>,
    tree: Tree,
}

impl Columns<'_> {
    /// The type and the little-endian bytes of a column.
    fn raw(&self, name: &str) -> Result<(Kind, Vec<u8>), String> {
        let tree = &self.tree;
        let branch = tree
            .branch(name)
            .ok_or_else(|| format!("tree '{}' missing branch '{name}'", tree.name))?;
        let values = (self.file)
            .read_range(branch, 0, tree.entries)
            .map_err(|e| format!("reading branch '{name}' in '{}': {e}", tree.name))?;
        Ok((values.kind, values.bytes))
    }

    fn numbers(&self, name: &str) -> Result<Vec<f64>, String> {
        let (kind, bytes) = self.raw(name)?;
        match kind {
            Kind::F64 => Ok(decode(&bytes, f64::from_le_bytes)),
            Kind::F32 => Ok(decode(&bytes, |b| f32::from_le_bytes(b) as f64)),
            Kind::I32 => Ok(decode(&bytes, |b| i32::from_le_bytes(b) as f64)),
            Kind::I64 => Ok(decode(&bytes, |b| i64::from_le_bytes(b) as f64)),
            other => Err(format!(
                "branch '{name}' in '{}' has unsupported numeric kind {other:?}",
                self.tree.name
            )),
        }
    }

    /// An integer column; one that is unsigned in the file keeps its bits.
    fn integers(&self, name: &str) -> Option<Vec<i64>> {
        let (kind, bytes) = self.raw(name).ok()?;
        match kind {
            Kind::I32 => Some(decode(&bytes, |b| i32::from_le_bytes(b).into())),
            Kind::I64 | Kind::U64 => Some(decode(&bytes, i64::from_le_bytes)),
            _ => None,
        }
    }

    fn strings(&self, name: &str) -> Option<Vec<String>> {
        let branch = self.tree.branch(name)?;
        self.file.read_strings(branch, 0, self.tree.entries).ok()
    }
}

fn decode<const N: usize, T>(bytes: &[u8], value: impl Fn([u8; N]) -> T) -> Vec<T> {
    let items = bytes
        .chunks_exact(N)
        .filter_map(|item| item.try_into().ok());
    items.map(value).collect()
}

/// Entry `row` of a column of indices below `size`.
fn index_at(column: Option<&Vec<i64>>, row: usize, size: usize) -> Option<usize> {
    let index = usize::try_from(*column?.get(row)?).ok()?;
    (index < size).then_some(index)
}

/// The counts, the seed and the signal strength of a toy of ours.
fn read_counts(columns: &Columns, model: &Model, toy: &mut ToyDataset) -> Result<(), String> {
    let counts = columns.numbers("n_obs")?;
    let names = columns.strings("bin");
    let indices = columns.integers("bin_index");
    let seeds = columns.integers("seed").unwrap_or_default();
    toy.seed = seeds.first().map_or(0, |&seed| seed as u64);
    let strengths = columns.numbers("signal_strength").unwrap_or_default();
    toy.signal_strength = strengths.first().copied().unwrap_or(0.0);
    let bins = model.bins.len();
    toy.n_obs = vec![0.0; bins];
    for (row, count) in counts.into_iter().enumerate() {
        let by_name = || {
            let name = names.as_ref()?.get(row)?;
            model.bins.iter().position(|bin| bin == name)
        };
        let bin = by_name()
            .or_else(|| index_at(indices.as_ref(), row, bins))
            .or((row < bins).then_some(row));
        if let Some(bin) = bin {
            toy.n_obs[bin] = count;
        }
    }
    Ok(())
}

/// The global observables of a toy of ours: of bin `index` in the rows of `kind` 1, else of parameter `name`.
fn read_observables(columns: &Columns, model: &Model, toy: &mut ToyDataset) {
    let names = columns.strings("name").unwrap_or_default();
    let values = columns.numbers("value").unwrap_or_default();
    let kinds = columns.integers("kind").unwrap_or_default();
    let indices = columns.integers("index");
    for (row, value) in values.into_iter().enumerate() {
        if kinds.get(row) == Some(&1) {
            if let Some(bin) = index_at(indices.as_ref(), row, toy.bb_gobs.len()) {
                toy.bb_gobs[bin] = value;
            }
        } else {
            let by_name = names.get(row).and_then(|name| observable_of(model, name));
            let index = by_name.or_else(|| index_at(indices.as_ref(), row, toy.gobs.len()));
            if let Some(k) = index {
                toy.gobs[k] = value;
            }
        }
    }
}

/// The parameter whose global observable has the name `name`: `<parameter>_In`.
fn observable_of(model: &Model, name: &str) -> Option<usize> {
    model.index(name.strip_suffix("_In").unwrap_or(name))
}

/// The global observables in a snapshot of Combine.
fn apply_variables(variables: &[Variable], model: &Model, toy: &mut ToyDataset) {
    let mut bin_of: HashMap<String, usize> = HashMap::new();
    let mut bins_before: HashMap<&str, usize> = HashMap::new();
    for (j, channel) in model.channel_of.iter().enumerate() {
        let local = bins_before.entry(channel).or_insert(0);
        bin_of.insert(format!("prop_bin{channel}_bin{local}"), j);
        *local += 1;
        if let Some(name) = model.bb_names.get(j).filter(|name| !name.is_empty()) {
            bin_of.insert(name.clone(), j);
        }
    }
    for variable in variables.iter().filter(|v| v.value.is_finite()) {
        let name = &variable.name;
        let parameter = name.strip_suffix("_In").unwrap_or(name);
        if let Some(k) = observable_of(model, name) {
            toy.gobs[k] = variable.value;
        } else if let Some(&j) = bin_of.get(parameter) {
            toy.bb_gobs[j] = variable.value;
        }
    }
}

/// The bins of a model, as RooFit datasets name them.
struct Bins<'a> {
    of_channel: HashMap<&'a str, Vec<usize>>,
    by_name: HashMap<&'a str, usize>,
}

impl<'a> Bins<'a> {
    fn new(model: &'a Model) -> Self {
        let mut of_channel: HashMap<&str, Vec<usize>> = HashMap::new();
        for (j, channel) in model.channel_of.iter().enumerate() {
            of_channel.entry(channel).or_default().push(j);
        }
        let by_name = model.bins.iter().enumerate();
        Bins {
            of_channel,
            by_name: by_name.map(|(j, bin)| (bin.as_str(), j)).collect(),
        }
    }

    /// The channel of a dataset that does not say which: the only one.
    fn only_channel(&self) -> Option<&'a str> {
        let mut channels = self.of_channel.keys();
        channels.next().copied().filter(|_| channels.len() == 0)
    }

    /// Bin `local(number of bins)` of `channel`, which can also be the name of a bin.
    fn find(&self, channel: &str, local: impl FnOnce(usize) -> usize) -> Option<usize> {
        let one_bin = || self.by_name.get(channel).map(std::slice::from_ref);
        let of_channel = self.of_channel.get(channel).map(Vec::as_slice);
        let bins = of_channel.or_else(one_bin)?;
        bins.get(local(bins.len())).copied()
    }
}

/// The counts in a RooDataSet.
fn dataset_counts(data: &DataSetData, model: &Model) -> Result<Vec<f64>, String> {
    let bins = Bins::new(model);
    let mut n_obs = vec![0.0; model.bins.len()];
    let real_columns = || {
        data.columns.iter().filter_map(|column| match column {
            DataColumn::Real { name, values, .. } => Some((name.as_str(), values.as_slice())),
            _ => None,
        })
    };

    // of a counting card: a column `n_obs_bin<channel>` per channel
    let mut is_counting = false;
    for (name, values) in real_columns() {
        if let Some(channel) = name.strip_prefix("n_obs_bin") {
            is_counting = true;
            let bin = (bins.by_name.get(channel).copied()).or_else(|| bins.find(channel, |_| 0));
            if let Some(j) = bin {
                n_obs[j] = values.iter().copied().sum();
            }
        }
    }
    if is_counting {
        return Ok(n_obs);
    }

    // of a card with shapes: weighted entries at `CMS_th1x`, the index of the bin in the channel
    let named = |wanted: &str| real_columns().find(|(name, _)| *name == wanted);
    let observable = named("CMS_th1x")
        .or_else(|| named("CMS_fakeObs"))
        .or_else(|| real_columns().next());
    let category = data.category_column("CMS_channel").or_else(|| {
        data.columns.iter().find_map(|column| match column {
            DataColumn::Category {
                states, indices, ..
            } => Some((states.as_slice(), indices.as_slice())),
            _ => None,
        })
    });
    let (states, codes) = category.unwrap_or_default();
    let label_of: HashMap<i32, &str> = states.iter().map(|(s, code)| (*code, s.as_str())).collect();
    let entries = data.entries as usize;
    let mut matches_any = entries == 0;
    for entry in 0..entries {
        let weights = data.weights.as_ref();
        let weight = weights.and_then(|w| w.get(entry).copied()).unwrap_or(1.0);
        let label = codes
            .get(entry)
            .and_then(|code| label_of.get(code).copied());
        let Some(channel) = label.or(bins.only_channel()) else {
            continue;
        };
        let bin = bins.find(channel, |size| match observable {
            Some(("CMS_fakeObs", _)) => 0,
            Some((_, values)) if entry < values.len() => {
                let x = values[entry];
                if x.is_finite() {
                    (x.floor() as usize).min(size - 1)
                } else {
                    0
                }
            }
            _ => entry.min(size - 1),
        });
        if let Some(j) = bin {
            n_obs[j] += weight;
            matches_any = true;
        }
    }
    if !matches_any {
        return Err(format!(
            "RooDataSet '{}' ({entries} entries) did not match any channels/bins of the model",
            data.name
        ));
    }
    Ok(n_obs)
}

/// The counts in a RooDataHist of the channels and the index of the bin in the channel.
fn datahist_counts(data: &DataHist, model: &Model) -> Result<Vec<f64>, String> {
    let mut n_obs = vec![0.0; model.bins.len()];
    if data.weights.is_empty() {
        return Ok(n_obs);
    }
    let sizes: Vec<usize> = data.axes.iter().map(DataHistAxis::len).collect();
    if sizes.is_empty() || sizes.contains(&0) {
        return Err(format!(
            "RooDataHist '{}' has empty axis definitions",
            data.name
        ));
    }
    // the last axis runs fastest
    let index_on = |axis: usize, cell: usize| {
        let stride = sizes[axis + 1..]
            .iter()
            .fold(1usize, |a, b| a.saturating_mul(*b));
        (cell / stride) % sizes[axis]
    };
    let channels = data
        .axes
        .iter()
        .enumerate()
        .find_map(|(i, axis)| match axis {
            DataHistAxis::Category { states, .. } => Some((i, states)),
            _ => None,
        });
    let is_real = |axis: &DataHistAxis| matches!(axis, DataHistAxis::Real { .. });
    let real_axis = data.axes.iter().position(is_real);
    let bins = Bins::new(model);
    let mut matches_any = false;
    for (cell, weight) in data.weights.iter().enumerate() {
        let channel = match channels {
            Some((axis, states)) => (states.get(index_on(axis, cell))).map(|(s, _)| s.as_str()),
            None => bins.only_channel(),
        };
        let local = real_axis.map_or(0, |axis| index_on(axis, cell));
        let bin = channel.and_then(|channel| bins.find(channel, |_| local));
        if let Some(j) = bin {
            n_obs[j] += weight;
            matches_any = true;
        }
    }
    if !matches_any {
        return Err(format!(
            "RooDataHist '{}' ({} bins) did not match any channels/bins of the model",
            data.name,
            data.weights.len()
        ));
    }
    Ok(n_obs)
}
