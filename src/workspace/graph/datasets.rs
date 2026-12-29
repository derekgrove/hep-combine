//! `RooDataSet` (`RooVectorDataStore`, `RooTreeDataStore`, `RooCompositeDataStore`) and `RooDataHist` of a
//! decoded `RooWorkspace`.

use std::collections::{HashMap, HashSet};
use std::fmt;

use hep_root::bulk::Values;
use hep_root::columns::Kind;
use hep_root::file::RootFile;
use hep_root::source::ByteSource;

use super::extract::{
    checked_count, collection_objects, extract_cat, extract_var, is_category, obj_name, req_i64,
    req_str, resolve_all,
};
use super::{check_count, RooDataHistDef, RooDataSetDef, RooWorkspaceGraph, MAX_DATASET_ENTRIES};
use crate::workspace::streamer::{DecodeResult, Object, Reader, Value};

/// Maximum nesting of `RooCompositeDataStore`s.
const MAX_STORE_DEPTH: usize = 8;

pub(super) fn extract_dataset_or_hist<S: ByteSource>(
    r: &Reader,
    data: &Object,
    file: Option<&RootFile<S>>,
    dir: &str,
    graph: &mut RooWorkspaceGraph,
) -> DecodeResult<()> {
    if data.is("RooDataHist") {
        let hist = extract_data_hist(r, data)?;
        graph.data_hists.entry(hist.name.clone()).or_insert(hist);
    } else if data.is("RooDataSet") {
        let set = extract_data_set(r, data, file, dir)?;
        graph.datasets.entry(set.name.clone()).or_insert(set);
    }
    Ok(())
}

fn extract_data_set<S: ByteSource>(
    r: &Reader,
    data: &Object,
    file: Option<&RootFile<S>>,
    dir: &str,
) -> DecodeResult<RooDataSetDef> {
    let name = obj_name(data);
    if data.get("_dstore").is_none() {
        return Err(format!("RooDataSet {name}: missing _dstore"));
    }
    let store = r.member(data, "_dstore", "RooAbsData::_dstore")?;

    // Determine desired observable order from RooAbsData::_vars (or _varsNoWgt).
    let vars = match data.get("_varsNoWgt").or_else(|| data.get("_vars")) {
        Some(Value::Object(set)) => collection_objects(r, set)?,
        _ => Vec::new(),
    };
    let weight_var = r.member(data, "_wgtVar", "RooDataSet::_wgtVar")?;
    let context = StoreContext {
        r,
        name,
        vars,
        file,
        dir,
    };
    match store {
        Some(store) => context.read_store(store, weight_var.map(obj_name), 0),
        None => Ok(context.data_set(Columns::default(), 0, 0.0)),
    }
}

/// The columns of a data store, by name.
#[derive(Default)]
struct Columns {
    reals: Vec<(String, Vec<f64>)>,
    cats: Vec<(String, Vec<i32>)>,
    weights: Option<Vec<f64>>,
}

impl Columns {
    /// The sum of the weights, or the number of entries if there are none.
    fn sum_weights(&self, n_entries: usize) -> f64 {
        match &self.weights {
            Some(weights) => kahan_sum(weights),
            None => n_entries as f64,
        }
    }
}

/// Adds a column, or replaces the one of the same name.
fn insert_column<T>(columns: &mut Vec<(String, T)>, name: String, values: T) {
    match columns.iter_mut().find(|(known, _)| *known == name) {
        Some((_, old)) => *old = values,
        None => columns.push((name, values)),
    }
}

fn take_column<T>(columns: &mut Vec<(String, T)>, name: &str) -> Option<(String, T)> {
    let index = columns.iter().position(|(known, _)| known == name)?;
    Some(columns.remove(index))
}

/// What the data stores of one `RooDataSet` have in common.
struct StoreContext<'r, S: ByteSource> {
    r: &'r Reader<'r>,
    /// Name of the dataset.
    name: String,
    /// The observables in the wanted order.
    vars: Vec<&'r Object>,
    file: Option<&'r RootFile<S>>,
    dir: &'r str,
}

impl<'r, S: ByteSource> StoreContext<'r, S> {
    fn data_set(&self, columns: Columns, num_entries: usize, sum_weights: f64) -> RooDataSetDef {
        let (observables, reals) = columns.reals.into_iter().unzip();
        RooDataSetDef {
            name: self.name.clone(),
            observables,
            columns: reals,
            cat_columns: columns.cats,
            weights: columns.weights,
            sum_weights,
            num_entries,
        }
    }

    /// Fails if a column does not have one value per entry (`WS-14`). `kinds` names real, category and weight
    /// columns in the error text, `entries` the number of entries.
    fn check_lengths(
        &self,
        columns: &Columns,
        n: usize,
        kinds: [&str; 3],
        entries: &str,
    ) -> DecodeResult<()> {
        let reals = columns.reals.iter().map(|(name, col)| (name, col.len()));
        let cats = columns.cats.iter().map(|(name, col)| (name, col.len()));
        let reals = reals.map(|(name, len)| (format!("{} '{name}'", kinds[0]), len));
        let cats = cats.map(|(name, len)| (format!("{} '{name}'", kinds[1]), len));
        let weights = columns.weights.iter();
        let weights = weights.map(|weights| (kinds[2].to_string(), weights.len()));
        match reals.chain(cats).chain(weights).find(|(_, len)| *len != n) {
            Some((column, len)) => Err(format!(
                "RooDataSet {}: {column} length ({len}) != {entries} ({n})",
                self.name
            )),
            None => Ok(()),
        }
    }

    /// `weight_var` is the weight variable of the dataset, for stores that do not name their own.
    fn read_store(
        &self,
        store: &'r Object,
        weight_var: Option<String>,
        depth: usize,
    ) -> DecodeResult<RooDataSetDef> {
        let own_weight_var = self.r.member(store, "_wgtVar", "_wgtVar")?;
        let weight_var = own_weight_var.map(obj_name).or(weight_var);
        match store.class.as_str() {
            "RooVectorDataStore" => self.read_vector_store(store, weight_var.as_deref()),
            "RooTreeDataStore" => self.read_tree_store(store, weight_var.as_deref()),
            "RooCompositeDataStore" if depth < MAX_STORE_DEPTH => {
                self.read_composite_store(store, weight_var, depth)
            }
            other => Err(format!(
                "RooDataSet {}: unsupported data store class {other}",
                self.name
            )),
        }
    }

    fn read_vector_store(
        &self,
        store: &'r Object,
        weight_var: Option<&str>,
    ) -> DecodeResult<RooDataSetDef> {
        let (r, name) = (self.r, &self.name);
        let mut reals = Vec::new();
        for list in ["_realStoreList", "_realfStoreList"] {
            let vectors = store.get_array(list).unwrap_or_default();
            for vector in resolve_all(r, vectors, list)? {
                let field = if vector.get("_nativeReal").is_some() {
                    "_nativeReal"
                } else {
                    "_real"
                };
                let var = r
                    .member(vector, field, "RealVector::_nativeReal")?
                    .map(obj_name)
                    .ok_or_else(|| {
                        format!("RooDataSet {name}: RealVector missing variable reference")
                    })?;
                let Some(Value::Doubles(values)) = vector.get("_vec") else {
                    return Err(format!(
                        "RooDataSet {name}: RealVector({var})::_vec expected doubles, got {:?}",
                        vector.get("_vec").map(Value::kind_name)
                    ));
                };
                insert_column(&mut reals, var, values.clone());
            }
        }
        let mut cats = Vec::new();
        let vectors = store.get_array("_catStoreList").unwrap_or_default();
        for vector in resolve_all(r, vectors, "_catStoreList")? {
            let cat = r
                .member(vector, "_cat", "CatVector::_cat")?
                .map(obj_name)
                .ok_or_else(|| {
                    format!("RooDataSet {name}: CatVector missing category reference")
                })?;
            let Some(Value::Array(states)) = vector.get("_vec") else {
                return Err(format!(
                    "RooDataSet {name}: CatVector({cat})::_vec expected array, got {:?}",
                    vector.get("_vec").map(Value::kind_name)
                ));
            };
            let states = states.iter().map(|state| self.category_state(state, &cat));
            let states = states.collect::<DecodeResult<Vec<i32>>>()?;
            insert_column(&mut cats, cat, states);
        }

        // Follow the order of the dataset's variables first, then that of the store.
        let weights = weight_var.and_then(|var| take_column(&mut reals, var));
        let mut columns = Columns {
            weights: weights.map(|(_, weights)| weights),
            ..Columns::default()
        };
        for var in &self.vars {
            let var = obj_name(var);
            columns.reals.extend(take_column(&mut reals, &var));
            columns.cats.extend(take_column(&mut cats, &var));
        }
        columns.reals.extend(reals);
        columns.cats.extend(cats);

        let first_length = None
            .or_else(|| columns.reals.first().map(|(_, col)| col.len()))
            .or_else(|| columns.cats.first().map(|(_, col)| col.len()))
            .or_else(|| columns.weights.as_ref().map(Vec::len));
        let num_entries = match first_length {
            Some(n) => {
                let context = format!("RooDataSet {name}: RooVectorDataStore entries");
                check_count(n, MAX_DATASET_ENTRIES, &context)?
            }
            None => {
                let n = store.get_i64("_nEntries").unwrap_or(0);
                let context = format!("RooDataSet {name}: RooVectorDataStore _nEntries");
                let n = checked_count(n, MAX_DATASET_ENTRIES, &context)?;
                check_capacity(n, 0, &context)?
            }
        };
        let kinds = ["real column", "category column", "weight column"];
        self.check_lengths(&columns, num_entries, kinds, "num_entries")?;
        let sum_weights = match store.get_f64("_sumWeight") {
            Some(sum) => sum + store.get_f64("_sumWeightCarry").unwrap_or(0.0),
            None => columns.sum_weights(num_entries),
        };
        Ok(self.data_set(columns, num_entries, sum_weights))
    }

    /// An index in a `CatVector`: a number, or a `RooCatType` in old files.
    fn category_state(&self, state: &Value, cat: &str) -> DecodeResult<i32> {
        match state {
            Value::Int(index) => Ok(*index as i32),
            Value::UInt(index) => Ok(*index as i32),
            Value::Object(state) if state.class == "RooCatType" => {
                let index = state.get_i64("_value").ok_or_else(|| {
                    format!(
                        "RooDataSet {}: CatVector({cat}) RooCatType missing _value",
                        self.name
                    )
                })?;
                Ok(index as i32)
            }
            other => Err(format!(
                "RooDataSet {}: CatVector({cat}) element is {}",
                self.name,
                other.kind_name()
            )),
        }
    }

    fn read_tree_store(
        &self,
        store: &'r Object,
        weight_var: Option<&str>,
    ) -> DecodeResult<RooDataSetDef> {
        // The variables of the dataset, then those only the store knows, without the weight.
        let mut vars = self.vars.clone();
        for field in ["_vars", "_varsww"] {
            if let Some(Value::Object(set)) = store.get(field) {
                vars.extend(collection_objects(self.r, set)?);
            }
        }
        let mut seen = HashSet::new();
        vars.retain(|var| {
            let var = obj_name(var);
            Some(var.as_str()) != weight_var && seen.insert(var)
        });

        // An inline TTree inside the RooWorkspace buffer (ROOT 5 / legacy Combine), or an out-of-line sibling
        // TTree key (ROOT 6 standard: `_tree` is null in the workspace buffer).
        match self.r.member(store, "_tree", "RooTreeDataStore::_tree")? {
            Some(tree) => self.read_inline_tree(tree, &vars, weight_var),
            None => self.read_sibling_tree(store, &vars, weight_var),
        }
    }

    fn read_sibling_tree(
        &self,
        store: &Object,
        vars: &[&Object],
        weight_var: Option<&str>,
    ) -> DecodeResult<RooDataSetDef> {
        let name = &self.name;
        let title = store.get_str("fTitle").unwrap_or_default();
        let mut tree_path = format!(
            "RooTreeDataStore_{}_{}",
            req_str(store, "fName")?,
            title.replace([' ', '-'], "_")
        );
        if !self.dir.is_empty() {
            tree_path = format!("{}/{tree_path}", self.dir);
        }
        let file = self.file.ok_or_else(|| {
            format!(
                "RooDataSet {name}: RooTreeDataStore requires RootFile handle to read tree {tree_path}"
            )
        })?;
        let tree = file
            .tree_at(&tree_path)
            .map_err(|e| format!("RooDataSet {name}: failed to read tree {tree_path}: {e}"))?;
        let context = format!("RooDataSet {name}: TTree entries");
        let n_entries = checked_count(tree.entries, MAX_DATASET_ENTRIES, &context)?;

        // `kind` and `label` describe the branch in the error texts.
        let read = |branch: Option<_>, kind: &str, label: &str| {
            let branch = branch.ok_or_else(|| {
                format!("RooDataSet {name}: missing {kind} {label} in tree {tree_path}")
            })?;
            let what = kind.strip_suffix("branch").unwrap_or(kind);
            file.read_range(branch, 0, tree.entries)
                .map_err(|e| format!("RooDataSet {name}: reading {what}{label}: {e}"))
        };
        let mut columns = Columns::default();
        for var in vars {
            let var_name = obj_name(var);
            if is_category(var) {
                let index_name = format!("{var_name}_idx");
                let branch = tree.branch(&index_name).or_else(|| tree.branch(&var_name));
                let values = read(branch, "category branch", &index_name)?;
                let context = format_args!("RooDataSet {name}: category branch {index_name}");
                let states = category_states(&values, context)?;
                columns.cats.push((var_name, states));
            } else {
                let values = read(tree.branch(&var_name), "branch", &var_name)?;
                columns.reals.push((var_name, values.to_f64_lossy()));
            }
        }
        if let Some(var) = weight_var {
            let values = read(tree.branch(var), "weight branch", var)?;
            columns.weights = Some(values.to_f64_lossy());
        }
        let kinds = [
            "TTree column",
            "TTree category column",
            "TTree weight column",
        ];
        self.check_lengths(&columns, n_entries, kinds, "fEntries")?;
        let sum_weights = columns.sum_weights(n_entries);
        Ok(self.data_set(columns, n_entries, sum_weights))
    }

    /// Decode an inline `TTree` stored inside `RooTreeDataStore::_tree` (common in ROOT 5 and
    /// legacy CMS Combine workspaces) directly from each `TBranch`'s inline `TBasket` buffers.
    fn read_inline_tree(
        &self,
        tree: &'r Object,
        vars: &[&Object],
        weight_var: Option<&str>,
    ) -> DecodeResult<RooDataSetDef> {
        let context = format!("RooDataSet {}: inline TTree fEntries", self.name);
        let n_entries = tree.get_i64("fEntries").unwrap_or(0);
        let n_entries = checked_count(n_entries, MAX_DATASET_ENTRIES, &context)?;
        let mut branches: HashMap<String, &Object> = HashMap::new();
        for branch in object_array(self.r, tree, "fBranches", "TTree::fBranches")? {
            branches.insert(obj_name(branch), branch);
        }

        let mut columns = Columns::default();
        for var in vars {
            let name = obj_name(var);
            if is_category(var) {
                let index_name = format!("{name}_idx");
                if let Some(branch) = branches.get(&index_name).or_else(|| branches.get(&name)) {
                    let states = self.read_inline_branch(
                        branch,
                        &index_name,
                        n_entries,
                        "TLeafI",
                        category_leaf,
                    )?;
                    columns.cats.push((name, states));
                }
            } else if let Some(branch) = branches.get(&name) {
                let values =
                    self.read_inline_branch(branch, &name, n_entries, "TLeafD", real_leaf)?;
                columns.reals.push((name, values));
            }
        }
        if let Some((var, branch)) = weight_var.and_then(|var| Some((var, branches.get(var)?))) {
            let weights = self.read_inline_branch(branch, var, n_entries, "TLeafD", real_leaf)?;
            columns.weights = Some(weights);
        }
        // Cross-check declared `fEntries` against the decoded columns (`EXT-06`).
        let has_columns =
            !columns.reals.is_empty() || !columns.cats.is_empty() || columns.weights.is_some();
        if n_entries > 0 && !has_columns {
            return Err(format!(
                "RooDataSet {}: inline TTree declares fEntries = {n_entries} but decoded no columns",
                self.name
            ));
        }
        let sum_weights = columns.sum_weights(n_entries);
        Ok(self.data_set(columns, n_entries, sum_weights))
    }

    /// The first `n_entries` values of a branch. `leaf` gives the format of a leaf class.
    fn read_inline_branch<T>(
        &self,
        branch: &'r Object,
        branch_name: &str,
        n_entries: usize,
        default_leaf: &str,
        leaf: impl Fn(&str) -> Result<LeafFormat<T>, &'static str>,
    ) -> DecodeResult<Vec<T>> {
        let leaves = object_array(self.r, branch, "fLeaves", "TBranch::fLeaves").ok();
        let leaves = leaves.unwrap_or_default();
        let class = leaves.first().map_or(default_leaf, |leaf| &leaf.class);
        let leaf = leaf(class).map_err(|kind| {
            format!("inline branch {branch_name}: unsupported TLeaf class {class} for {kind} observable")
        })?;

        let mut baskets: Vec<(usize, &[u8])> = Vec::new();
        for basket in object_array(self.r, branch, "fBaskets", "TBranch::fBaskets")? {
            let entries = basket.get_i64("fNevBuf").unwrap_or(0);
            if let (true, Some(Value::Bytes(bytes))) = (entries != 0, basket.get("fBuffer")) {
                let context = "TBasket::fNevBuf";
                let entries = checked_count(entries, MAX_DATASET_ENTRIES, context)?;
                baskets.push((check_capacity(entries, bytes.len(), context)?, bytes));
            }
        }
        let context = format!("RooDataSet {}: inline branch {branch_name}", self.name);
        let stored = |&(entries, bytes): &(usize, &[u8])| entries.min(bytes.len() / leaf.width);
        check_capacity(n_entries, baskets.iter().map(stored).sum(), &context)?;

        let mut values = Vec::with_capacity(n_entries);
        for (entries, bytes) in baskets {
            let Some(bytes) = bytes.get(..entries * leaf.width) else {
                return Err(format!(
                    "inline branch {branch_name}: basket shorter than {entries} {}",
                    leaf.plural
                ));
            };
            values.extend(bytes.chunks_exact(leaf.width).map(leaf.decode));
        }
        values.truncate(n_entries);
        Ok(values)
    }

    fn read_composite_store(
        &self,
        store: &'r Object,
        weight_var: Option<String>,
        depth: usize,
    ) -> DecodeResult<RooDataSetDef> {
        let (r, name) = (self.r, &self.name);
        let index_cat = r.member(store, "_indexCat", "RooCompositeDataStore::_indexCat")?;
        let pairs = store
            .get_array("_dataMap")
            .ok_or_else(|| format!("RooDataSet {name}: RooCompositeDataStore missing _dataMap"))?;

        let mut merged = Columns::default();
        let mut index_column: Vec<i32> = Vec::new();
        let mut n_entries = 0usize;
        let mut sum_weights = 0.0f64;
        for (i, pair) in pairs.iter().enumerate() {
            let item = format!("RooDataSet {name}: RooCompositeDataStore::_dataMap[{i}]");
            let Value::Object(pair) = pair else {
                return Err(format!(
                    "{item} expected pair object, got {}",
                    pair.kind_name()
                ));
            };
            let index = req_i64(pair, "first")?;
            let index = i32::try_from(index)
                .map_err(|_| format!("{item}.first ({index}) out of i32 range"))?;
            if pair.get("second").is_none() {
                return Err(format!("{item} missing second"));
            }
            let part = r
                .member(pair, "second", "RooCompositeDataStore::_dataMap")?
                .ok_or_else(|| format!("{item} has null sub-store"))?;
            let part = self.read_store(part, weight_var.clone(), depth + 1)?;

            // Cap the total number of entries before merging (`EXT-06` site 3).
            let context = format!("RooDataSet {name}: RooCompositeDataStore merged entries");
            let total = check_count(n_entries + part.num_entries, MAX_DATASET_ENTRIES, &context)?;
            self.append_reals(&mut merged.reals, part.observables, part.columns)?;
            for (cat, states) in part.cat_columns {
                match merged.cats.iter_mut().find(|(known, _)| *known == cat) {
                    Some((_, column)) => column.extend(states),
                    None => merged.cats.push((cat, states)),
                }
            }
            // Entries of parts without weights have weight one.
            if merged.weights.is_some() || part.weights.is_some() {
                let weights = merged.weights.get_or_insert_with(|| vec![1.0; n_entries]);
                match part.weights {
                    Some(part_weights) => weights.extend(part_weights),
                    None => weights.resize(total, 1.0),
                }
            }
            index_column.resize(total, index);
            n_entries = total;
            sum_weights += part.sum_weights;
        }
        if let Some(cat) = index_cat.map(obj_name) {
            if !merged.cats.iter().any(|(known, _)| *known == cat) {
                merged.cats.push((cat, index_column));
            }
        }
        let kinds = [
            "RooCompositeDataStore merged column",
            "RooCompositeDataStore merged category",
            "RooCompositeDataStore merged weights",
        ];
        self.check_lengths(&merged, n_entries, kinds, "total_entries")?;
        Ok(self.data_set(merged, n_entries, sum_weights))
    }

    /// Appends the columns of one part, by name: the parts may have them in different orders.
    fn append_reals(
        &self,
        merged: &mut Vec<(String, Vec<f64>)>,
        observables: Vec<String>,
        columns: Vec<Vec<f64>>,
    ) -> DecodeResult<()> {
        if merged.is_empty() {
            merged.extend(observables.into_iter().zip(columns));
            return Ok(());
        }
        if observables.is_empty() {
            return Ok(());
        }
        if observables.len() != merged.len() {
            let merged: Vec<&String> = merged.iter().map(|(name, _)| name).collect();
            return Err(format!(
                "RooDataSet {}: RooCompositeDataStore observable mismatch ({observables:?} vs {merged:?})",
                self.name
            ));
        }
        let mut part: Vec<_> = observables.into_iter().zip(columns).collect();
        for (name, column) in merged {
            let (_, values) = take_column(&mut part, name).ok_or_else(|| {
                format!(
                    "RooDataSet {}: RooCompositeDataStore sub-store missing observable '{name}'",
                    self.name
                )
            })?;
            column.extend(values);
        }
        Ok(())
    }
}

/// The objects in the `TObjArray` in member `field`; empty if there is no such member.
fn object_array<'r>(
    r: &'r Reader,
    o: &'r Object,
    field: &str,
    what: &str,
) -> DecodeResult<Vec<&'r Object>> {
    match o.get(field) {
        Some(Value::Object(array)) => {
            resolve_all(r, array.get_array("objects").unwrap_or_default(), what)
        }
        _ => Ok(Vec::new()),
    }
}

/// Fails if `n` items cannot come from what is stored (`EXT-06`).
fn check_capacity(n: usize, stored: usize, context: &str) -> DecodeResult<usize> {
    if n > stored {
        return Err(format!(
            "{context}: count {n} exceeds decoded payload capacity {stored}"
        ));
    }
    Ok(n)
}

/// The big-endian values of a leaf in a basket.
struct LeafFormat<T> {
    width: usize,
    /// What the values are called in error texts.
    plural: &'static str,
    decode: fn(&[u8]) -> T,
}

fn be_bytes<const N: usize>(bytes: &[u8]) -> [u8; N] {
    bytes.try_into().unwrap_or([0; N])
}

fn real_leaf(class: &str) -> Result<LeafFormat<f64>, &'static str> {
    let (width, plural, decode): (_, _, fn(&[u8]) -> f64) = match class {
        "TLeafD" => (8, "doubles", |b| f64::from_be_bytes(be_bytes(b))),
        "TLeafF" => (4, "floats", |b| f32::from_be_bytes(be_bytes(b)) as f64),
        "TLeafI" => (4, "i32s", |b| i32::from_be_bytes(be_bytes(b)) as f64),
        _ => return Err("real"),
    };
    Ok(LeafFormat {
        width,
        plural,
        decode,
    })
}

fn category_leaf(class: &str) -> Result<LeafFormat<i32>, &'static str> {
    let (width, plural, decode): (_, _, fn(&[u8]) -> i32) = match class {
        "TLeafI" => (4, "i32s", |b| i32::from_be_bytes(be_bytes(b))),
        "TLeafS" => (2, "i16s", |b| i16::from_be_bytes(be_bytes(b)) as i32),
        "TLeafB" | "TLeafO" => (1, "bytes", |b| i8::from_be_bytes(be_bytes(b)) as i32),
        _ => return Err("category"),
    };
    Ok(LeafFormat {
        width,
        plural,
        decode,
    })
}

pub(super) fn extract_data_hist(r: &Reader, hist: &Object) -> DecodeResult<RooDataHistDef> {
    let name = obj_name(hist);
    let vars = match hist.get("_vars") {
        Some(Value::Object(set)) => collection_objects(r, set)?,
        _ => return Err(format!("RooDataHist {name}: missing _vars")),
    };
    let weights = hist
        .get_doubles("_wgt")
        .ok_or_else(|| format!("RooDataHist {name}: missing _wgt array"))?;

    let mut observables = Vec::with_capacity(vars.len());
    let mut bin_edges = Vec::with_capacity(vars.len());
    let mut expected_bins: usize = 1;
    for var in vars {
        let var_name = obj_name(var);
        let edges: Vec<f64> = if var.class == "RooRealVar" {
            let bins = extract_var(r, var)?.bins.ok_or_else(|| {
                format!("RooDataHist {name}: observable {var_name} has no binning")
            })?;
            if !weights.is_empty() && bins.nbins() > weights.len() {
                return Err(format!(
                    "RooDataHist {name}: observable {var_name} bin count {} exceeds _wgt length {}",
                    bins.nbins(),
                    weights.len()
                ));
            }
            bins.checked_edges()?
        } else if is_category(var) {
            let n_states = extract_cat(r, var)?.states.len();
            (0..=n_states).map(|i| i as f64).collect()
        } else {
            return Err(format!(
                "RooDataHist {name}: unsupported observable class {} for {var_name}",
                var.class
            ));
        };
        expected_bins = expected_bins
            .checked_mul(edges.len().saturating_sub(1))
            .ok_or_else(|| format!("RooDataHist {name}: bin count overflow"))?;
        observables.push(var_name);
        bin_edges.push(edges);
    }
    if weights.len() != expected_bins {
        return Err(format!(
            "RooDataHist {name}: _wgt length {} does not match product of bin counts {expected_bins}",
            weights.len()
        ));
    }
    let sumw2 = hist
        .get_doubles("_sumw2")
        .filter(|sumw2| sumw2.len() == weights.len());
    Ok(RooDataHistDef {
        name,
        observables,
        bin_edges,
        weights: weights.to_vec(),
        sumw2: sumw2.unwrap_or(weights).to_vec(),
        sum_entries: kahan_sum(weights),
    })
}

/// Compensated (Kahan) sum matching `ROOT::Math::KahanSum<double, 1>`.
fn kahan_sum(xs: &[f64]) -> f64 {
    let (mut sum, mut carry) = (0.0f64, 0.0f64);
    for &x in xs {
        let y = x - carry;
        let t = sum + y;
        carry = (t - sum) - y;
        sum = t;
    }
    0.0 + sum
}

/// The state indices in a category branch.
pub(crate) fn category_states(
    values: &Values,
    ctx: fmt::Arguments<'_>,
) -> Result<Vec<i32>, String> {
    if matches!(values.kind, Kind::F32 | Kind::F64) {
        return Err(format!(
            "unsupported TTree branch numeric kind {:?} for category observable",
            values.kind
        ));
    }
    let state = |&value: &f64| {
        let state = value as i32;
        let is_exact = f64::from(state) == value;
        is_exact
            .then_some(state)
            .ok_or_else(|| format!("{ctx}: state index {value} is out of range"))
    };
    values.to_f64_lossy().iter().map(state).collect()
}
