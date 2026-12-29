//! Reads the [`RooWorkspaceGraph`] out of the decoded objects of a `RooWorkspace`: named sets, variables,
//! categories, snapshots and `ModelConfig`s here, the PDFs, functions and data in the sibling modules.

use std::collections::btree_map::Entry;
use std::collections::{HashMap, HashSet};

use hep_root::file::RootFile;
use hep_root::source::{ByteSource, LocalFile};

use super::datasets::{extract_data_hist, extract_dataset_or_hist};
use super::functions::extract_func;
use super::pdfs::extract_pdf;
use super::{
    check_count, RooBinning, RooCatDef, RooFormulaDef, RooFuncDef, RooModelConfigDef, RooVarDef,
    RooWorkspaceGraph, MAX_BINNING_BINS,
};
use crate::workspace::streamer::{DecodeResult, Object, Reader, Value};

/// Maximum nesting of `RooLinTransBinning`s; a damaged file may have one that transforms itself.
const MAX_NESTED_BINNINGS: usize = 64;

/// Extract a [`RooWorkspaceGraph`] from a decoded top-level `RooWorkspace` object without a
/// backing `RootFile` (internal test helper; avoids exposing `hep_root` types publicly).
#[doc(hidden)]
pub fn extract_workspace_objects(
    r: &Reader,
    ws: &Object,
    dir: &str,
) -> DecodeResult<RooWorkspaceGraph> {
    extract_workspace::<LocalFile>(r, ws, None, dir)
}

/// Extract a [`RooWorkspaceGraph`] from a decoded top-level `RooWorkspace` object.
///
/// `file` and `dir` are used only when a `RooDataSet` uses an out-of-line `RooTreeDataStore`
/// stored as a sibling `TTree` key in the same ROOT directory.
pub(crate) fn extract_workspace<S: ByteSource>(
    r: &Reader,
    ws: &Object,
    file: Option<&RootFile<S>>,
    dir: &str,
) -> DecodeResult<RooWorkspaceGraph> {
    let title = ws.get_str("fTitle").unwrap_or_default();
    let mut graph = RooWorkspaceGraph::empty(req_str(ws, "fName")?, title.to_string());

    // 1. Named sets (extracted first so ModelConfig can resolve named set references).
    extract_named_sets(r, ws, &mut graph)?;

    // 2. All owned RooAbsArg nodes (variables, categories, PDFs, functions, formulas).
    let owned = match ws.get("_allOwnedNodes") {
        Some(Value::Object(set)) => collection_objects(r, set)?,
        other => {
            return Err(format!(
                "RooWorkspace missing _allOwnedNodes: {:?}",
                other.map(Value::kind_name)
            ))
        }
    };
    // Traverse _allOwnedNodes plus any RooAbsArg::_ownedComponents (e.g. RooProduct
    // Poisson multipliers owned by autoMCStats bin parameters in CMSHistErrorPropagator).
    let mut refs = References::default();
    let mut seen: HashSet<*const Object> = HashSet::with_capacity(owned.len());
    let mut queue = owned;
    queue.retain(|node| seen.insert(std::ptr::from_ref(*node)));
    let mut next = 0;
    while let Some(&node) = queue.get(next) {
        next += 1;
        extract_node(r, node, &mut graph, &mut refs)?;
        if let Some(components) =
            r.member(node, "_ownedComponents", "RooAbsArg::_ownedComponents")?
        {
            let mut components = collection_objects(r, components)?;
            components.retain(|node| seen.insert(std::ptr::from_ref(*node)));
            queue.extend(components);
        }
    }

    // 3. RooConstVars that proxies refer to but the workspace does not own (e.g. sigma="1" in
    //    SimpleGaussianConstraint or c_const in RooProduct).
    for (name, value) in refs.consts {
        if !graph.variables.contains_key(&name) && !graph.functions.contains_key(&name) {
            graph.functions.insert(name, RooFuncDef::Const(value));
        }
    }

    // 4. Datasets & embedded datasets (`_dataList`, `_embeddedDataList`, plus inline `RooHistPdf::_dataHist`).
    for list in ["_dataList", "_embeddedDataList"] {
        for data in linked_list_objects(r, ws, list)? {
            extract_dataset_or_hist(r, data, file, dir, &mut graph)?;
        }
    }
    for hist in refs.hists {
        if let Entry::Vacant(entry) = graph.data_hists.entry(obj_name(hist)) {
            entry.insert(extract_data_hist(r, hist)?);
        }
    }

    // 5. Parameter & category snapshots (`_snapshots`, WS-06).
    for snapshot in linked_list_objects(r, ws, "_snapshots")? {
        let name = obj_name(snapshot);
        let mut vars = Vec::new();
        let mut cats = Vec::new();
        for item in collection_objects(r, snapshot)? {
            if item.class == "RooRealVar" {
                vars.push(extract_var(r, item)?);
            } else if is_category(item) {
                cats.push(extract_cat(r, item)?);
            }
        }
        graph.snapshots.insert(name.clone(), vars);
        if !cats.is_empty() {
            graph.snapshot_categories.insert(name, cats);
        }
    }

    // 6. Generic objects (`_genObjects`: ModelConfig, discreteParams RooArgSet, etc.).
    for wrapper in linked_list_objects(r, ws, "_genObjects")? {
        let payload = unwrap_generic(r, wrapper)?;
        let mut name = obj_name(payload);
        if name.is_empty() {
            name = obj_name(wrapper);
        }
        if payload.is("RooStats::ModelConfig") {
            let config = extract_model_config(payload, name, &graph);
            graph.model_configs.push(config);
        } else if payload.is("RooAbsCollection") && name == "discreteParams" {
            for item in collection_objects(r, payload)? {
                let name = obj_name(item);
                if !graph.discrete_params.contains(&name) {
                    graph.discrete_params.push(name);
                }
            }
        }
    }

    Ok(graph)
}

fn extract_named_sets(r: &Reader, ws: &Object, graph: &mut RooWorkspaceGraph) -> DecodeResult<()> {
    let pairs = match ws.get("_namedSets") {
        None => return Ok(()),
        Some(Value::Array(pairs)) => pairs,
        Some(other) => {
            return Err(format!(
                "RooWorkspace::_namedSets expected array, got {}",
                other.kind_name()
            ))
        }
    };
    for pair in pairs {
        let Value::Object(pair) = pair else {
            return Err(format!(
                "RooWorkspace::_namedSets entry expected pair object, got {}",
                pair.kind_name()
            ));
        };
        let name = req_str(pair, "first")?;
        let set = match pair.get("second") {
            Some(Value::Object(set)) => set,
            other => {
                return Err(format!(
                    "RooWorkspace::_namedSets[{name}] missing RooArgSet: {:?}",
                    other.map(Value::kind_name)
                ))
            }
        };
        let members = collection_objects(r, set)?;
        graph
            .named_sets
            .insert(name, members.into_iter().map(obj_name).collect());
    }
    Ok(())
}

/// Constants and histograms that nodes refer to; the workspace may not own them.
#[derive(Default)]
struct References<'r> {
    consts: Vec<(String, f64)>,
    hists: Vec<&'r Object>,
}

fn extract_node<'r>(
    r: &'r Reader,
    object: &'r Object,
    graph: &mut RooWorkspaceGraph,
    refs: &mut References<'r>,
) -> DecodeResult<()> {
    if object.class == "RooRealVar" {
        let var = extract_var(r, object)?;
        for (range, binning) in alternative_binnings(r, object)? {
            // `cache` is the binning of a RooFFTConvPdf. Ranges that cannot be read count only where they are used.
            if range != "cache" {
                if let Ok((lo, hi, bins)) = extract_binning(r, binning) {
                    if !matches!(bins, Some(RooBinning::Unsupported(_))) {
                        graph.add_named_range(&var.name, &range, lo, hi);
                    }
                }
            }
        }
        graph.variables.insert(var.name.clone(), var);
        return Ok(());
    }
    if is_category(object) {
        let cat = extract_cat(r, object)?;
        graph.categories.insert(cat.name.clone(), cat);
        return Ok(());
    }

    let mut node = Node {
        r,
        object,
        refs,
        active_bins: None,
    };
    let name = node.name();
    if object.is("RooAbsPdf") {
        let pdf = extract_pdf(&mut node)?;
        graph.pdfs.insert(name.clone(), pdf);
    } else if object.is("RooAbsReal") {
        let func = extract_func(&mut node)?;
        if let RooFuncDef::Formula {
            expression,
            dependents,
        } = &func
        {
            let formula = RooFormulaDef {
                name: name.clone(),
                expression: expression.clone(),
                dependents: dependents.clone(),
            };
            graph.formulas.insert(name.clone(), formula);
        }
        graph.functions.insert(name.clone(), func);
    }
    if let Some(active_bins) = node.active_bins {
        graph.set_active_bins(&name, active_bins);
    }
    Ok(())
}

/// A PDF or function object with typed access to its members.
pub(super) struct Node<'r, 'a> {
    pub(super) r: &'r Reader<'r>,
    pub(super) object: &'r Object,
    refs: &'a mut References<'r>,
    /// Set by a node whose template is padded: the number of bins that count.
    pub(super) active_bins: Option<usize>,
}

impl<'r> Node<'r, '_> {
    pub(super) fn class(&self) -> &'r str {
        self.object.class.as_str()
    }

    pub(super) fn name(&self) -> String {
        obj_name(self.object)
    }

    /// `Class::field`, for error texts.
    pub(super) fn field(&self, field: &str) -> String {
        format!("{}::{field}", self.class())
    }

    /// The name of an argument. The value of a constant is recorded.
    pub(super) fn name_of(&mut self, arg: &Object) -> String {
        let name = obj_name(arg);
        if arg.class == "RooConstVar" {
            if let Some(value) = arg.get_f64("_value") {
                self.refs.consts.push((name.clone(), value));
            }
        }
        name
    }

    pub(super) fn opt_arg_object(&self, field: &str) -> DecodeResult<Option<&'r Object>> {
        match self.r.member(self.object, field, field)? {
            Some(proxy) => self.r.member(proxy, "_arg", field),
            None => Ok(None),
        }
    }

    pub(super) fn arg_object(&self, field: &str) -> DecodeResult<&'r Object> {
        self.opt_arg_object(field)?
            .ok_or_else(|| format!("{} {} missing proxy {field}", self.class(), self.name()))
    }

    /// The name of the argument that proxy `field` refers to.
    pub(super) fn arg(&mut self, field: &str) -> DecodeResult<String> {
        let arg = self.arg_object(field)?;
        Ok(self.name_of(arg))
    }

    pub(super) fn opt_arg(&mut self, field: &str) -> DecodeResult<Option<String>> {
        let arg = self.opt_arg_object(field)?;
        Ok(arg.map(|arg| self.name_of(arg)))
    }

    /// The names in list proxy `field`; empty if there is no such member.
    pub(super) fn args(&mut self, field: &str) -> DecodeResult<Vec<String>> {
        let Some(list) = self.r.member(self.object, field, field)? else {
            return Ok(Vec::new());
        };
        self.names_in(list)
    }

    pub(super) fn names_in(&mut self, collection: &'r Object) -> DecodeResult<Vec<String>> {
        let args = collection_objects(self.r, collection)?;
        Ok(args.into_iter().map(|arg| self.name_of(arg)).collect())
    }

    /// Like [`Self::args`], with a limit on the number of names (`EXT-06`).
    pub(super) fn args_up_to(&mut self, max: usize, field: &str) -> DecodeResult<Vec<String>> {
        let args = self.args(field)?;
        check_count(args.len(), max, &self.field(field))?;
        Ok(args)
    }

    /// The name of the histogram behind the node, which is extracted later.
    pub(super) fn data_hist(&mut self) -> DecodeResult<String> {
        let what = self.field("_dataHist");
        let Some(hist) = self.r.member(self.object, "_dataHist", &what)? else {
            return Ok(String::new());
        };
        self.refs.hists.push(hist);
        Ok(obj_name(hist))
    }

    pub(super) fn flag(&self, field: &str) -> bool {
        self.object.get_bool(field).unwrap_or(false)
    }

    pub(super) fn float(&self, field: &str, default: f64) -> f64 {
        self.object.get_f64(field).unwrap_or(default)
    }

    pub(super) fn int(&self, field: &str, default: i32) -> i32 {
        self.object.get_i64(field).map_or(default, |v| v as i32)
    }

    pub(super) fn text(&self, field: &str) -> String {
        self.object.get_str(field).unwrap_or_default().to_string()
    }

    /// A count in member `field` that is at most `max`.
    pub(super) fn count(&self, field: &str, max: usize) -> DecodeResult<Option<usize>> {
        self.object
            .get_i64(field)
            .map(|raw| checked_count(raw, max, &self.field(field)))
            .transpose()
    }

    /// A name that some ROOT versions store as a string and others as a (pointer to a) `TNamed`.
    pub(super) fn opt_name(&self, field: &str) -> DecodeResult<Option<String>> {
        let name = match self.object.get(field) {
            None | Some(Value::Null) => return Ok(None),
            Some(Value::Str(name)) => name.clone(),
            Some(value @ (Value::Pointer(_) | Value::Object(_))) => {
                match self.r.pointee(value, field)? {
                    Some(named) => obj_name(named),
                    None => return Ok(None),
                }
            }
            Some(other) => {
                return Err(format!(
                    "{} '{}': unexpected {} for '{field}'",
                    self.class(),
                    self.name(),
                    other.kind_name()
                ))
            }
        };
        Ok((!name.is_empty()).then_some(name))
    }

    /// The names of all arguments of a node of an unknown class.
    pub(super) fn servers(&mut self) -> DecodeResult<Vec<String>> {
        let (list, items, what) = match self.object.get("_serverList") {
            Some(Value::Object(list)) if list.class.starts_with("RooSTLRefCountList<") => {
                (list, "_storage", "_serverList::_storage")
            }
            Some(Value::Object(list)) if list.class == "RooLinkedList" => {
                (list, "objects", "_serverList")
            }
            _ => return Ok(Vec::new()),
        };
        let items = list.get_array(items).unwrap_or_default();
        let servers = resolve_all(self.r, items, what)?;
        Ok(servers.into_iter().map(|arg| self.name_of(arg)).collect())
    }
}

// =============================================================================
// Variables, Binnings & Categories
// =============================================================================

pub(super) fn is_category(o: &Object) -> bool {
    o.class == "RooCategory" || o.is("RooAbsCategory")
}

pub(super) fn extract_var(r: &Reader, v: &Object) -> DecodeResult<RooVarDef> {
    let name = req_str(v, "fName")?;
    let value = req_f64(v, "_value")?;
    let error = v.get_f64("_error").unwrap_or(-1.0);
    let attributes = v.get_array("_boolAttrib").unwrap_or_default();
    let constant = attributes
        .iter()
        .any(|a| matches!(a, Value::Str(s) if s == "Constant"));

    let (min, max, bins) = if v.get("_binning").is_none() {
        let lo = v.get_f64("fitMin").unwrap_or(-1e30);
        let hi = v.get_f64("fitMax").unwrap_or(1e30);
        let bins = match v.get_i64("fitBins").filter(|&n| n >= 0) {
            Some(n) => {
                let nbins = checked_count(n, MAX_BINNING_BINS, "RooRealVar::fitBins")?;
                Some(RooBinning::Uniform { nbins, lo, hi })
            }
            None => None,
        };
        (lo, hi, bins)
    } else {
        match r.member(v, "_binning", "RooRealVar::_binning")? {
            Some(binning) => extract_binning(r, binning)?,
            None => (-1e30, 1e30, None),
        }
    };

    Ok(RooVarDef {
        name,
        title: v.get_str("fTitle").unwrap_or_default().to_string(),
        value,
        min,
        max,
        error: if error >= 0.0 { error } else { 0.0 },
        constant,
        bins,
    })
}

/// The range of `x`, if it is a variable.
pub(super) fn variable_range(r: &Reader, x: &Object) -> DecodeResult<Option<(f64, f64)>> {
    if x.class != "RooRealVar" {
        return Ok(None);
    }
    let var = extract_var(r, x)?;
    Ok(Some((var.min, var.max)))
}

/// The bin edges of `x`, if it is a variable with a binning.
pub(super) fn variable_edges(r: &Reader, x: &Object) -> DecodeResult<Vec<f64>> {
    if x.class != "RooRealVar" {
        return Ok(Vec::new());
    }
    match extract_var(r, x)?.bins {
        Some(bins) => bins.checked_edges(),
        None => Ok(Vec::new()),
    }
}

/// Lower and upper end and the bins of a `RooAbsBinning`.
type Binning = (f64, f64, Option<RooBinning>);

fn extract_binning<'r>(r: &'r Reader, mut b: &'r Object) -> DecodeResult<Binning> {
    // Slope and offset of nested `RooLinTransBinning`s, the outermost first.
    let mut transformations = Vec::new();
    let mut binning = loop {
        if b.class != "RooLinTransBinning" {
            break extract_plain_binning(r, b)?;
        }
        let slope = b.get_f64("_slope").unwrap_or(1.0);
        let offset = b.get_f64("_offset").unwrap_or(0.0);
        let Some(input) = r.member(b, "_input", "RooLinTransBinning::_input")? else {
            break (-1e30, 1e30, None);
        };
        transformations.push((slope, offset));
        if transformations.len() > MAX_NESTED_BINNINGS {
            return Err(format!(
                "RooLinTransBinning: more than {MAX_NESTED_BINNINGS} nested binnings"
            ));
        }
        b = input;
    };
    for (slope, offset) in transformations.into_iter().rev() {
        binning = transform_binning(binning, slope, offset);
    }
    Ok(binning)
}

fn transform_binning((lo, hi, bins): Binning, slope: f64, offset: f64) -> Binning {
    let (lo, hi) = (slope * lo + offset, slope * hi + offset);
    let (lo, hi) = if lo <= hi { (lo, hi) } else { (hi, lo) };
    let bins = bins.map(|bins| match bins {
        RooBinning::Uniform { nbins, .. } => RooBinning::Uniform { nbins, lo, hi },
        RooBinning::Variable { mut edges } => {
            for edge in &mut edges {
                *edge = slope * *edge + offset;
            }
            edges.sort_by(f64::total_cmp);
            RooBinning::Variable { edges }
        }
        unsupported => unsupported,
    });
    (lo, hi, bins)
}

fn extract_plain_binning(r: &Reader, b: &Object) -> DecodeResult<Binning> {
    match b.class.as_str() {
        class @ ("RooUniformBinning" | "RooBinning") => {
            let lo = req_f64(b, "_xlo")?;
            let hi = req_f64(b, "_xhi")?;
            let nbins = req_i64(b, "_nbins")?;
            let nbins = checked_count(nbins, MAX_BINNING_BINS, &format!("{class}::_nbins"))?;
            let mut edges = Vec::new();
            if class == "RooBinning" {
                edges = extract_boundaries(r, b)?;
            }
            if edges.is_empty() && (nbins > 0 || class == "RooUniformBinning") {
                return Ok((lo, hi, Some(RooBinning::Uniform { nbins, lo, hi })));
            }
            // ROOT's RooBinning stores all boundary points (including _xlo and _xhi when owned),
            // even those outside a narrowed range; drop non-finite and out-of-range boundaries,
            // and ensure _xlo and _xhi bracket the edges cleanly.
            edges.retain(|&edge| edge.is_finite() && !(edge < lo - 1e-12 || edge > hi + 1e-12));
            edges.sort_by(f64::total_cmp);
            edges.dedup();
            if lo.is_finite() && edges.first().is_none_or(|&e| (e - lo).abs() > 1e-12) {
                edges.insert(0, lo);
            }
            if hi.is_finite() && edges.last().is_none_or(|&e| (e - hi).abs() > 1e-12) {
                edges.push(hi);
            }
            Ok((lo, hi, Some(RooBinning::Variable { edges })))
        }
        "RooRangeBinning" => match b.get_doubles("_range") {
            Some(&[lo, hi]) => Ok((lo, hi, None)),
            _ => Err("RooRangeBinning missing 2-element _range".into()),
        },
        other => {
            let lo = b.get_f64("_xlo").unwrap_or(-1e30);
            let hi = b.get_f64("_xhi").unwrap_or(1e30);
            Ok((lo, hi, Some(RooBinning::Unsupported(other.to_string()))))
        }
    }
}

/// `RooBinning::_boundaries`: numbers, or a `TList` of objects with a `_value` in old files.
fn extract_boundaries(r: &Reader, binning: &Object) -> DecodeResult<Vec<f64>> {
    match binning.get("_boundaries") {
        Some(Value::Doubles(edges)) => Ok(edges.clone()),
        Some(Value::Object(list)) if list.class == "TList" => {
            let items = list.get_array("objects").unwrap_or_default();
            let items = resolve_all(r, items, "RooBinning::_boundaries")?;
            Ok(items.iter().filter_map(|o| o.get_f64("_value")).collect())
        }
        _ => Ok(Vec::new()),
    }
}

/// The named alternative binnings in `RooRealVar::_sharedProp::_altBinning`,
/// supporting both ROOT >= 6.22 (`unordered_map<string, RooAbsBinning*>`, decoded as `Value::Array`
/// of `{first, second}` pairs) and legacy ROOT < 6.22 (`RooLinkedList` of named `RooAbsBinning`
/// objects) (`WS-13`).
fn alternative_binnings<'r>(
    r: &'r Reader,
    var: &'r Object,
) -> DecodeResult<Vec<(String, &'r Object)>> {
    let mut out = Vec::new();
    let Some(shared) = r.member(var, "_sharedProp", "RooRealVar::_sharedProp")? else {
        return Ok(out);
    };
    if let Some(pairs) = shared.get_array("_altBinning") {
        for pair in pairs {
            let Value::Object(pair) = pair else {
                continue;
            };
            if let Some(name) = pair.get_str("first") {
                if let Some(binning) = r.member(pair, "second", "_altBinning")? {
                    out.push((name.to_string(), binning));
                }
            }
        }
    } else if let Some(list) = r.member(shared, "_altBinning", "RooRealVar::_altBinning")? {
        if list.class == "RooLinkedList" || list.class == "TList" {
            let items = list.get_array("objects").unwrap_or_default();
            let binnings = resolve_all(r, items, "_altBinning")?;
            out.extend(binnings.into_iter().map(|b| (obj_name(b), b)));
        }
    }
    Ok(out)
}

fn find_alternative_binning<'r>(
    r: &'r Reader,
    var: &'r Object,
    name: &str,
) -> DecodeResult<Option<&'r Object>> {
    let binnings = alternative_binnings(r, var)?;
    let found = binnings.into_iter().find(|(range, _)| range == name);
    Ok(found.map(|(_, binning)| binning))
}

pub(super) fn extract_named_range(
    r: &Reader,
    var: &Object,
    name: &str,
) -> DecodeResult<Option<(f64, f64)>> {
    let Some(binning) = find_alternative_binning(r, var, name)? else {
        return Ok(None);
    };
    match extract_binning(r, binning)? {
        (_, _, Some(RooBinning::Unsupported(class))) => Err(format!(
            "unsupported RooAbsBinning subclass {class} for named range '{name}'"
        )),
        (lo, hi, _) => Ok(Some((lo, hi))),
    }
}

/// The number of bins of the alternative binning `name` of `var`.
pub(super) fn extract_named_bin_count(
    r: &Reader,
    var: &Object,
    name: &str,
    max: usize,
    context: &str,
) -> DecodeResult<Option<usize>> {
    let Some(binning) = find_alternative_binning(r, var, name)? else {
        return Ok(None);
    };
    if let Some(raw) = binning.get_i64("_nbins") {
        return checked_count(raw, max, context).map(Some);
    }
    match extract_binning(r, binning)?.2 {
        Some(RooBinning::Unsupported(class)) => Err(format!(
            "unsupported RooAbsBinning subclass {class} for named binning '{name}'"
        )),
        Some(bins) => check_count(bins.nbins(), max, context).map(Some),
        None => Ok(None),
    }
}

pub(super) fn extract_cat(r: &Reader, o: &Object) -> DecodeResult<RooCatDef> {
    let name = req_str(o, "fName")?;
    let Some(pairs) = o.get_array("_stateNames") else {
        return extract_legacy_cat(r, o, name);
    };
    let mut states = Vec::with_capacity(pairs.len());
    for pair in pairs {
        let Value::Object(pair) = pair else {
            return Err(format!("RooAbsCategory {name}: non-pair state entry"));
        };
        states.push((req_str(pair, "first")?, req_i64(pair, "second")? as i32));
    }
    if let Some(order) = o.get_array("_insertionOrder") {
        let labels = order.iter().filter_map(|label| match label {
            Value::Str(label) => Some(label.as_str()),
            _ => None,
        });
        let labels: Vec<&str> = labels.collect();
        let known: HashSet<&str> = states.iter().map(|(label, _)| label.as_str()).collect();
        if labels.len() == states.len() && labels.iter().all(|label| known.contains(label)) {
            let mut place = HashMap::with_capacity(labels.len());
            for (i, label) in labels.into_iter().enumerate() {
                place.entry(label).or_insert(i);
            }
            states
                .sort_by_key(|(label, _)| place.get(label.as_str()).copied().unwrap_or(usize::MAX));
        }
    }
    Ok(RooCatDef {
        name,
        states,
        index: req_i64(o, "_currentIndex")? as i32,
    })
}

/// `RooAbsCategory` v1 / v2: `_types` holds `RooCatType`s and `_value` is the active `RooCatType`.
fn extract_legacy_cat(r: &Reader, o: &Object, name: String) -> DecodeResult<RooCatDef> {
    let parse_type = |state: &Object| -> DecodeResult<(String, i32)> {
        let Some(chars) = state.get_array("_label") else {
            return Err(format!("RooCatType in {name} missing _label"));
        };
        let label = chars.iter().map_while(|c| match c {
            Value::Int(byte) if *byte != 0 => Some(*byte as u8),
            _ => None,
        });
        let label: Vec<u8> = label.collect();
        let label = String::from_utf8_lossy(&label).into_owned();
        Ok((label, req_i64(state, "_value")? as i32))
    };

    let types = match o.get("_types") {
        Some(Value::Object(list)) => list
            .get_array("objects")
            .ok_or_else(|| format!("RooAbsCategory {name}: _types missing objects"))?,
        Some(Value::Array(items)) => items,
        _ => return Err(format!("RooAbsCategory {name}: missing _types")),
    };
    let types = resolve_all(r, types, "RooAbsCategory::_types")?;
    let states = types
        .into_iter()
        .map(parse_type)
        .collect::<DecodeResult<_>>()?;
    let index = match o.get("_value") {
        Some(Value::Object(active)) => parse_type(active)?.1,
        _ => 0,
    };
    Ok(RooCatDef {
        name,
        states,
        index,
    })
}

// =============================================================================
// ModelConfig
// =============================================================================

fn extract_model_config(
    config: &Object,
    name: String,
    graph: &RooWorkspaceGraph,
) -> RooModelConfigDef {
    let text = |field: &str| config.get_str(field).filter(|text| !text.is_empty());
    // The name of a named set, or else the names of the members.
    let members = |field: &str| -> Vec<String> {
        let Some(set) = text(field) else {
            return Vec::new();
        };
        if let Some(members) = graph.named_set(set) {
            return members.to_vec();
        }
        let names = set.split(',').map(str::trim);
        names
            .filter(|name| !name.is_empty())
            .map(ToString::to_string)
            .collect()
    };
    RooModelConfigDef {
        name,
        pdf: text("fPdfName").map(ToString::to_string),
        observables: members("fObservablesName"),
        pois: members("fPOIName"),
        nuisances: members("fNuisParamsName"),
        global_observables: members("fGlobalObsName"),
    }
}

// =============================================================================
// Members and collections
// =============================================================================

pub(super) fn obj_name(o: &Object) -> String {
    o.get_str("fName")
        .or_else(|| o.get_str("_name"))
        .unwrap_or_default()
        .to_string()
}

pub(super) fn req_str(o: &Object, field: &str) -> DecodeResult<String> {
    o.get_str(field)
        .map(ToString::to_string)
        .ok_or_else(|| format!("{} missing string member {field}", o.class))
}

pub(super) fn req_f64(o: &Object, field: &str) -> DecodeResult<f64> {
    o.get_f64(field)
        .ok_or_else(|| format!("{} missing float member {field}", o.class))
}

pub(super) fn req_i64(o: &Object, field: &str) -> DecodeResult<i64> {
    o.get_i64(field)
        .ok_or_else(|| format!("{} missing integer member {field}", o.class))
}

/// Validate a raw signed count read from a binary ROOT workspace before sizing any allocation or loop (`EXT-06`).
pub(super) fn checked_count(raw: i64, max: usize, context: &str) -> DecodeResult<usize> {
    let n = usize::try_from(raw)
        .map_err(|_| format!("{context}: negative or out-of-range count {raw}"))?;
    check_count(n, max, context)
}

/// The members of a `RooAbsCollection`.
pub(super) fn collection_objects<'r>(
    r: &'r Reader,
    set: &'r Object,
) -> DecodeResult<Vec<&'r Object>> {
    let items = match set.get("_list") {
        Some(Value::Array(items)) => items,
        Some(Value::Object(list)) if list.class == "RooLinkedList" => list
            .get_array("objects")
            .ok_or("RooLinkedList missing objects")?,
        other => {
            return Err(format!(
                "{} missing _list collection ({:?})",
                set.class,
                other.map(Value::kind_name)
            ))
        }
    };
    resolve_all(r, items, &set.class)
}

/// The members of the `RooLinkedList` in member `field`; empty if there is no such member.
fn linked_list_objects<'r>(
    r: &'r Reader,
    o: &'r Object,
    field: &str,
) -> DecodeResult<Vec<&'r Object>> {
    match o.get(field) {
        None => Ok(Vec::new()),
        Some(Value::Object(list)) if list.class == "RooLinkedList" => {
            let items = list
                .get_array("objects")
                .ok_or_else(|| format!("{field}: RooLinkedList missing objects"))?;
            resolve_all(r, items, field)
        }
        Some(other) => Err(format!(
            "{}::{field}: expected RooLinkedList, got {:?}",
            o.class,
            Some(other.kind_name())
        )),
    }
}

/// The objects behind a list of pointers, without the null pointers.
pub(super) fn resolve_all<'r>(
    r: &'r Reader,
    items: &'r [Value],
    what: &str,
) -> DecodeResult<Vec<&'r Object>> {
    items
        .iter()
        .filter_map(|item| r.pointee(item, what).transpose())
        .collect()
}

fn unwrap_generic<'r>(r: &'r Reader, o: &'r Object) -> DecodeResult<&'r Object> {
    if o.class != "RooTObjWrap" {
        return Ok(o);
    }
    linked_list_objects(r, o, "_list")?
        .into_iter()
        .next()
        .ok_or_else(|| format!("RooTObjWrap {} wraps no object", obj_name(o)))
}
