//! Histogram templates of Combine in a decoded `RooWorkspace`: numeric arrays, `FastTemplate`, `FastHisto`,
//! `CMSHistFunc` and `CMSHistSum`.

use super::extract::{checked_count, variable_edges, Node};
use super::{check_count, RooFuncDef, MAX_2D_TEMPLATE_BINS, MAX_BINNING_BINS, MAX_MORPH_PARAMS};
use crate::workspace::streamer::{DecodeResult, Object, Reader, Value};

/// The items of an array member, each read by `read`; empty if the member is missing or null.
fn extract_items<T>(
    val: Option<&Value>,
    max: usize,
    context: &str,
    expected: &str,
    read: impl FnMut(&Value) -> DecodeResult<T>,
) -> DecodeResult<Vec<T>> {
    match val {
        None | Some(Value::Null) => Ok(Vec::new()),
        Some(Value::Array(items)) => {
            check_count(items.len(), max, context)?;
            items.iter().map(read).collect()
        }
        Some(other) => Err(format!(
            "{context}: expected {expected} array, got {}",
            other.kind_name()
        )),
    }
}

pub(super) fn extract_f64_vec(
    val: Option<&Value>,
    max: usize,
    context: &str,
) -> DecodeResult<Vec<f64>> {
    if let Some(Value::Doubles(values)) = val {
        check_count(values.len(), max, context)?;
        return Ok(values.clone());
    }
    extract_items(val, max, context, "numeric", |item| match item {
        Value::Float(x) => Ok(*x),
        Value::Int(x) => Ok(*x as f64),
        Value::UInt(x) => Ok(*x as f64),
        other => Err(format!(
            "{context}: expected numeric element, got {}",
            other.kind_name()
        )),
    })
}

fn extract_int_vec<T: TryFrom<i64> + TryFrom<u64>>(
    val: Option<&Value>,
    max: usize,
    context: &str,
) -> DecodeResult<Vec<T>> {
    extract_items(val, max, context, "integer", |item| {
        let (value, text) = match item {
            Value::Int(x) => (T::try_from(*x).ok(), x.to_string()),
            Value::UInt(x) => (T::try_from(*x).ok(), x.to_string()),
            other => {
                return Err(format!(
                    "{context}: expected integer element, got {}",
                    other.kind_name()
                ))
            }
        };
        let type_name = std::any::type_name::<T>();
        value.ok_or_else(|| format!("{context}: {type_name} value {text} out of range"))
    })
}

pub(super) fn extract_f64_rows(
    val: Option<&Value>,
    max_rows: usize,
    max_columns: usize,
    context: &str,
) -> DecodeResult<Vec<Vec<f64>>> {
    extract_items(val, max_rows, context, "nested float", |row| {
        extract_f64_vec(Some(row), max_columns, context)
    })
}

pub(super) fn extract_u32_rows(
    val: Option<&Value>,
    max_rows: usize,
    max_columns: usize,
    context: &str,
) -> DecodeResult<Vec<Vec<u32>>> {
    extract_items(val, max_rows, context, "nested integer", |row| {
        extract_int_vec(Some(row), max_columns, context)
    })
}

/// Decoded CMS Combine `FastTemplate`, or `FastHisto` with its bins.
#[derive(Default)]
pub(super) struct FastHisto {
    /// All bins; the inactive ones are zero.
    pub(super) values: Vec<f64>,
    /// The number of active bins if there are inactive ones.
    pub(super) active_bins: Option<usize>,
    pub(super) bin_edges: Vec<f64>,
    bin_widths: Vec<f64>,
}

/// The object that a member holds or points to, if there is one.
fn optional_object<'r>(
    r: &'r Reader,
    val: Option<&'r Value>,
    context: &str,
) -> DecodeResult<Option<&'r Object>> {
    val.map_or(Ok(None), |val| r.pointee(val, context))
}

/// The bin contents of a `FastTemplate`.
fn read_fast_template(object: &Object, context: &str) -> DecodeResult<FastHisto> {
    let mut template = FastHisto {
        values: extract_f64_vec(object.get("values_"), MAX_BINNING_BINS, context)?,
        ..FastHisto::default()
    };
    if let Some(size) = object.get_i64("size_") {
        let size = checked_count(size, MAX_BINNING_BINS, context)?;
        if size < template.values.len() {
            // Preserve the full bin vector length matching `binEdges_.len() - 1` so padded
            // `text2workspace.py` channels (`setActiveBins(n)`) keep their true edges, while
            // zeroing inactive trailing bins (`idx >= size_`) to match Combine's `activebinsonly`.
            template.values[size..].fill(0.0);
            template.active_bins = Some(size);
        }
    }
    Ok(template)
}

fn extract_fast_template(
    r: &Reader,
    val: Option<&Value>,
    context: &str,
) -> DecodeResult<FastHisto> {
    match optional_object(r, val, context)? {
        Some(object) => read_fast_template(object, context),
        None => Ok(FastHisto::default()),
    }
}

pub(super) fn extract_fast_histo(
    r: &Reader,
    val: Option<&Value>,
    context: &str,
) -> DecodeResult<FastHisto> {
    let Some(object) = optional_object(r, val, context)? else {
        return Ok(FastHisto::default());
    };
    let mut histo = read_fast_template(object, context)?;
    histo.bin_edges = extract_f64_vec(object.get("binEdges_"), MAX_BINNING_BINS + 1, context)?;
    histo.bin_widths = extract_f64_vec(object.get("binWidths_"), MAX_BINNING_BINS, context)?;
    if histo.bin_widths.is_empty() {
        histo.bin_widths = widths(&histo.bin_edges);
    }
    Ok(histo)
}

fn widths(edges: &[f64]) -> Vec<f64> {
    edges.windows(2).map(|w| w[1] - w[0]).collect()
}

/// The x edges, y edges and values of a `FastHisto2D`.
pub(super) fn extract_fast_histo_2d(
    r: &Reader,
    val: Option<&Value>,
    context: &str,
) -> DecodeResult<(Vec<f64>, Vec<f64>, Vec<f64>)> {
    let val = val.ok_or_else(|| format!("{context}: missing FastHisto2D"))?;
    let object = r.pointee(val, context)?;
    let object = object.ok_or_else(|| format!("{context}: null FastHisto2D"))?;
    let x_edges = extract_f64_vec(object.get("binEdgesX_"), MAX_BINNING_BINS + 1, context)?;
    let y_edges = extract_f64_vec(object.get("binEdgesY_"), MAX_BINNING_BINS + 1, context)?;
    let bin_count = |field: &str, edges: &[f64]| match object.get_i64(field) {
        Some(n) => checked_count(n, MAX_BINNING_BINS, context),
        None => Ok(edges.len().saturating_sub(1)),
    };
    let nx = bin_count("binX_", &x_edges)?;
    let ny = bin_count("binY_", &y_edges)?;
    let n_bins = check_count(nx.saturating_mul(ny), MAX_2D_TEMPLATE_BINS, context)?;
    let values = read_fast_template(object, context)?.values;
    check_count(values.len(), MAX_2D_TEMPLATE_BINS, context)?;
    if n_bins > 0 && values.len() != n_bins {
        return Err(format!(
            "{context}: values length ({}) != binX*binY ({nx}*{ny} = {n_bins})",
            values.len()
        ));
    }
    Ok((x_edges, y_edges, values))
}

/// `up - down` and `up + down - 2 * nominal` of each morphing parameter.
#[derive(Default)]
pub(super) struct MorphTemplates {
    pub(super) diffs: Vec<Vec<f64>>,
    pub(super) sums: Vec<Vec<f64>>,
}

pub(super) fn extract_fast_morphs(
    r: &Reader,
    val: Option<&Value>,
    context: &str,
) -> DecodeResult<MorphTemplates> {
    let mut morphs = MorphTemplates::default();
    let Some(Value::Array(items)) = val else {
        return Ok(morphs);
    };
    check_count(items.len(), MAX_MORPH_PARAMS, context)?;
    for item in items {
        let morph = r
            .pointee(item, context)?
            .ok_or_else(|| format!("{context}: null Morph element"))?;
        let diff = extract_fast_template(r, morph.get("diff"), context)?.values;
        let sum = extract_fast_template(r, morph.get("sum"), context)?.values;
        check_count(diff.len(), MAX_2D_TEMPLATE_BINS, context)?;
        check_count(sum.len(), MAX_2D_TEMPLATE_BINS, context)?;
        morphs.diffs.push(diff);
        morphs.sums.push(sum);
    }
    Ok(morphs)
}

/// The templates in member `field` and the lowest number of active bins among the padded ones.
fn extract_storage(
    node: &Node,
    field: &str,
    max: usize,
) -> DecodeResult<(Vec<Vec<f64>>, Option<usize>)> {
    let context = node.field(field);
    let items = node.object.get_array(field).unwrap_or_default();
    check_count(items.len(), max, &context)?;
    let item_context = format!("{context}[i]");
    let mut templates = Vec::with_capacity(items.len());
    let mut active_bins: Option<usize> = None;
    for item in items {
        let template = extract_fast_template(node.r, Some(item), &item_context)?;
        active_bins = match (active_bins, template.active_bins) {
            (Some(a), Some(b)) => Some(a.min(b)),
            (a, b) => a.or(b),
        };
        templates.push(template.values);
    }
    Ok((templates, active_bins))
}

fn zero_inactive(values: &mut [f64], active_bins: Option<usize>) {
    if let Some(inactive) = active_bins.and_then(|n| values.get_mut(n..)) {
        inactive.fill(0.0);
    }
}

/// Edges and widths of the bins of `cache`, or else of the variable `x`.
fn template_bins(r: &Reader, x: &Object, cache: FastHisto) -> DecodeResult<(Vec<f64>, Vec<f64>)> {
    if cache.bin_edges.len() >= 2 {
        return Ok((cache.bin_edges, cache.bin_widths));
    }
    let edges = variable_edges(r, x)?;
    let widths = widths(&edges);
    Ok((edges, widths))
}

/// Combine's rebinning of a density: the contents of bin `i` go to bin `scheme[i]`.
fn rebin(
    raw: &[f64],
    raw_widths: &[f64],
    scheme: &[u32],
    widths: &[f64],
) -> DecodeResult<Vec<f64>> {
    let mut out = vec![0.0_f64; widths.len()];
    for (i, &bin) in scheme.iter().enumerate() {
        let content = out.get_mut(bin as usize).ok_or_else(|| {
            format!(
                "CMSHistFunc::rebin_scheme_ index {bin} out of range (rebinned bins = {})",
                widths.len()
            )
        })?;
        let value = raw.get(i).copied().unwrap_or(0.0);
        let width = raw_widths.get(i).copied().unwrap_or(1.0);
        *content += value * width;
    }
    for (content, &width) in out.iter_mut().zip(widths) {
        if width > 0.0 {
            *content /= width;
        }
    }
    Ok(out)
}

/// `CMSHistFunc::hpoints_`: the grid points of each horizontal morphing parameter that has any.
fn extract_grid_points(node: &Node) -> DecodeResult<Vec<Vec<f64>>> {
    let context = "CMSHistFunc::hpoints_";
    let val = node.object.get("hpoints_");
    let is_flat = match val {
        None | Some(Value::Null) => return Ok(Vec::new()),
        Some(Value::Doubles(points)) if !points.is_empty() => true,
        Some(Value::Array(items)) => matches!(
            items.first(),
            Some(Value::Float(_) | Value::Int(_) | Value::UInt(_))
        ),
        Some(other) => {
            return Err(format!(
                "CMSHistFunc '{}': unexpected hpoints_ type {}",
                node.name(),
                other.kind_name()
            ));
        }
    };
    let mut points = if is_flat {
        vec![extract_f64_vec(val, MAX_MORPH_PARAMS, context)?]
    } else {
        extract_f64_rows(val, MAX_MORPH_PARAMS, MAX_MORPH_PARAMS, context)?
    };
    points.retain(|row| !row.is_empty());
    Ok(points)
}

pub(super) fn extract_cms_hist_func(node: &mut Node) -> DecodeResult<RooFuncDef> {
    let (r, object, name) = (node.r, node.object, node.name());
    let x_object = node.arg_object("x_")?;
    let x = node.name_of(x_object);

    let hmorphs = node.args("hmorphs_")?;
    let grid = extract_grid_points(node)?;
    let is_horizontal = !hmorphs.is_empty() || grid.iter().any(|points| points.len() > 1);
    let horizontal = match (hmorphs.as_slice(), grid.as_slice()) {
        _ if !is_horizontal => None,
        ([hmorph], [points]) if points.len() >= 2 => Some((hmorph.clone(), points.clone())),
        _ => {
            return Err(format!(
                "CMSHistFunc '{name}': only 1D horizontal morphing (1 hmorph parameter, >= 2 hpoints) is supported (got hmorphs_={hmorphs:?}, hpoints_={grid:?})"
            ));
        }
    };

    let vmorphs = node.args_up_to(MAX_MORPH_PARAMS, "vmorphs_")?;
    let cache = extract_fast_histo(r, object.get("cache_"), "CMSHistFunc::cache_")?;
    let rebin_cache =
        extract_fast_histo(r, object.get("rebin_cache_"), "CMSHistFunc::rebin_cache_")?;
    let bin_errors = object.get("binerrors_");
    let mut bin_errors = extract_fast_template(r, bin_errors, "CMSHistFunc::binerrors_")?.values;
    let (mut storage, storage_active_bins) =
        extract_storage(node, "storage_", 4 * MAX_MORPH_PARAMS + 1)?;
    let rebin_scheme: Vec<u32> = extract_int_vec(
        object.get("rebin_scheme_"),
        MAX_BINNING_BINS,
        "CMSHistFunc::rebin_scheme_",
    )?;
    let use_rebin = node.flag("rebin_")
        && !rebin_scheme.is_empty()
        && rebin_cache.bin_edges.len() >= 2
        && !rebin_cache.bin_widths.is_empty();
    let active_bins = if use_rebin {
        rebin_cache.active_bins
    } else {
        storage_active_bins.or(cache.active_bins)
    };
    zero_inactive(&mut bin_errors, active_bins);

    // `2 * V + 1` templates per grid point: nominal, then down and up of each vertical morph (`WS-04`).
    // A function without morphs may have its nominal template in `cache_` only.
    let stride = 2 * vmorphs.len() + 1;
    if let Some((_, points)) = &horizontal {
        let expected = points.len() * stride;
        if storage.len() != expected {
            return Err(format!(
                "CMSHistFunc '{name}': horizontal-morph storage_ length ({}) != hpoints ({}) * (2 * vmorphs + 1) ({expected})",
                storage.len(),
                points.len()
            ));
        }
    } else if storage.is_empty() && vmorphs.is_empty() {
        storage.push(cache.values.clone());
    } else if storage.len() != stride {
        return Err(format!(
            "CMSHistFunc '{name}': storage_ length ({}) != expected 2 * vmorphs_.len() + 1 ({stride})",
            storage.len()
        ));
    }
    let raw_bins = storage[0].len();
    if let Some((i, template)) = (storage.iter().enumerate()).find(|(_, t)| t.len() != raw_bins) {
        let whose = if horizontal.is_some() {
            ""
        } else {
            " to match nominal"
        };
        return Err(format!(
            "CMSHistFunc '{name}': storage_[{i}] has {} bins, expected {raw_bins}{whose}",
            template.len()
        ));
    }

    let raw_widths = cache.bin_widths.clone();
    let (bin_edges, bin_widths) = if use_rebin {
        (rebin_cache.bin_edges, rebin_cache.bin_widths)
    } else {
        template_bins(r, x_object, cache)?
    };
    if use_rebin {
        for template in &mut storage {
            *template = rebin(template, &raw_widths, &rebin_scheme, &bin_widths)?;
        }
    }
    let mut storage = storage.into_iter();
    let mut templates = Vec::new();
    let mut vmorph_templates = Vec::new();
    while let Some(nominal) = storage.next() {
        templates.push(nominal);
        let mut pairs = Vec::with_capacity(vmorphs.len());
        for _ in &vmorphs {
            pairs.extend(storage.next().zip(storage.next()));
        }
        vmorph_templates.push(pairs);
    }

    node.active_bins = active_bins;
    let vtype = node.int("vtype_", 0);
    let vsmooth_par = node.float("vsmooth_par_", 1.0);
    let divide_by_width = object.get_bool("divide_by_width_").unwrap_or(true);
    Ok(match horizontal {
        Some((hmorph, hpoints)) => RooFuncDef::CmsHistHorizontalMorph {
            x,
            bin_edges,
            bin_widths,
            bin_errors,
            hmorph,
            hpoints,
            templates,
            vmorphs,
            vmorph_templates,
            htype: node.int("htype_", 1),
            mtype: node.int("mtype_", 0),
            vtype,
            vsmooth_par,
            divide_by_width,
        },
        None => RooFuncDef::CmsHistFunc {
            x,
            bin_edges,
            bin_widths,
            nominal: templates.swap_remove(0),
            bin_errors,
            vmorphs,
            vmorph_templates: vmorph_templates.swap_remove(0),
            vtype,
            vsmooth_par,
            divide_by_width,
        },
    })
}

pub(super) fn extract_cms_hist_sum(node: &mut Node) -> DecodeResult<RooFuncDef> {
    let (r, object) = (node.r, node.object);
    let x_object = node.arg_object("x_")?;
    let x = node.name_of(x_object);

    let morphpars = node.args_up_to(MAX_MORPH_PARAMS, "morphpars_")?;
    let coeffpars = node.args_up_to(MAX_MORPH_PARAMS, "coeffpars_")?;
    let binpars = node.args_up_to(MAX_BINNING_BINS, "binpars_")?;
    let n_procs = node.count("n_procs_", MAX_MORPH_PARAMS)?;
    let n_procs = n_procs.unwrap_or(coeffpars.len());
    let n_morphs = node.count("n_morphs_", MAX_MORPH_PARAMS)?;
    let n_morphs = n_morphs.unwrap_or(morphpars.len());

    let cache = extract_fast_histo(r, object.get("cache_"), "CMSHistSum::cache_")?;
    let cache_active_bins = cache.active_bins;
    let (bin_edges, bin_widths) = template_bins(r, x_object, cache)?;
    let (storage, storage_active_bins) = extract_storage(node, "storage_", 4 * MAX_MORPH_PARAMS)?;
    let active_bins = storage_active_bins.or(cache_active_bins);
    node.active_bins = active_bins;

    let process_fields: Vec<i32> = extract_int_vec(
        object.get("process_fields_"),
        MAX_MORPH_PARAMS,
        "CMSHistSum::process_fields_",
    )?;
    let vmorph_fields = extract_int_vec(
        object.get("vmorph_fields_"),
        16 * MAX_MORPH_PARAMS,
        "CMSHistSum::vmorph_fields_",
    )?;
    let (mut bin_errors, _) = extract_storage(node, "binerrors_", MAX_MORPH_PARAMS)?;
    for errors in &mut bin_errors {
        zero_inactive(errors, active_bins);
    }
    let vtype = object.get("vtype_");
    let vtype = extract_int_vec(vtype, MAX_MORPH_PARAMS, "CMSHistSum::vtype_")?;
    let vsmooth_par = object.get("vsmooth_par_");
    let vsmooth_par = extract_f64_vec(vsmooth_par, MAX_MORPH_PARAMS, "CMSHistSum::vsmooth_par_")?;
    let bintypes = extract_u32_rows(
        object.get("bintypes_"),
        MAX_BINNING_BINS,
        MAX_MORPH_PARAMS,
        "CMSHistSum::bintypes_",
    )?;
    if process_fields.len() != n_procs {
        return Err(format!(
            "CMSHistSum '{}': process_fields_ length ({}) != n_procs_ ({n_procs})",
            node.name(),
            process_fields.len()
        ));
    }
    Ok(RooFuncDef::CmsHistSum {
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
    })
}
