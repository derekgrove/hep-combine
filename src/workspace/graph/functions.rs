//! The function nodes of a decoded `RooWorkspace`.

use super::extract::{req_f64, Node};
use super::templates::{
    extract_cms_hist_func, extract_cms_hist_sum, extract_f64_vec, extract_u32_rows,
};
use super::{RooFuncDef, MAX_BINNING_BINS, MAX_MORPH_PARAMS, MAX_SPLINE_KNOTS};
use crate::workspace::streamer::{DecodeResult, Value};

pub(super) fn extract_func(node: &mut Node) -> DecodeResult<RooFuncDef> {
    let object = node.object;
    Ok(match node.class() {
        "RooConstVar" => RooFuncDef::Const(req_f64(object, "_value")?),
        "RooFormulaVar" => RooFuncDef::Formula {
            expression: node.text("_formExpr"),
            dependents: node.args("_actualVars")?,
        },
        "RooProduct" => {
            let mut factors = node.args("_compRSet")?;
            factors.extend(node.args("_compCSet")?);
            RooFuncDef::Product(factors)
        }
        "RooAddition" => RooFuncDef::Addition(node.args("_set")?),
        "RooLinearVar" => RooFuncDef::LinearVar {
            var: node.arg("_var")?,
            slope: node.arg("_slope")?,
            offset: node.arg("_offset")?,
        },
        "RooRecursiveFraction" => RooFuncDef::RecursiveFraction(node.args("_list")?),
        "ProcessNormalization" => extract_process_normalization(node)?,
        "AsymPow" => RooFuncDef::AsymPow {
            kappa_low: node.arg("kappaLow_")?,
            kappa_high: node.arg("kappaHigh_")?,
            theta: node.arg("theta_")?,
        },
        "RooSpline1D" => {
            let x = node.arg("xvar_")?;
            let xs = extract_f64_vec(object.get("x_"), MAX_SPLINE_KNOTS, "RooSpline1D::x_")?;
            let ys = extract_f64_vec(object.get("y_"), MAX_SPLINE_KNOTS, "RooSpline1D::y_")?;
            if xs.len() != ys.len() {
                return Err(format!(
                    "RooSpline1D {}: x_ length ({}) != y_ length ({})",
                    node.name(),
                    xs.len(),
                    ys.len()
                ));
            }
            let interp_type = object.get_str("type_").filter(|s| !s.is_empty());
            RooFuncDef::Spline1D {
                x,
                xs,
                ys,
                interp_type: interp_type.unwrap_or("CSPLINE").to_string(),
            }
        }
        "RooHistFunc" => {
            let mut observables = node.args("_depList")?;
            if observables.is_empty() {
                observables = node.args("_histObsList")?;
            }
            RooFuncDef::HistFunc {
                observables,
                data_hist: node.data_hist()?,
                interpolation_order: node.int("_intOrder", 0),
                cdf_boundaries: node.flag("_cdfBoundaries"),
            }
        }
        "CMSHistFunc" => extract_cms_hist_func(node)?,
        "CMSHistSum" => extract_cms_hist_sum(node)?,
        "CMSHistFuncWrapper" => RooFuncDef::CmsHistFuncWrapper {
            x: node.arg("x_")?,
            func: node.arg("func_")?,
            err: node.arg("err_")?,
            idx: node.count("idx_", MAX_MORPH_PARAMS)?.unwrap_or(0),
        },
        "CMSHistErrorPropagator" => RooFuncDef::CmsHistErrorPropagator {
            x: node.arg("x_")?,
            funcs: node.args_up_to(MAX_MORPH_PARAMS, "funcs_")?,
            coeffs: node.args_up_to(MAX_MORPH_PARAMS, "coeffs_")?,
            binpars: node.args_up_to(MAX_BINNING_BINS, "binpars_")?,
            bintypes: extract_u32_rows(
                object.get("bintypes_"),
                MAX_BINNING_BINS,
                MAX_MORPH_PARAMS,
                "CMSHistErrorPropagator::bintypes_",
            )?,
        },
        class => RooFuncDef::Unsupported {
            class_name: class.to_string(),
            servers: node.servers()?,
        },
    })
}

fn extract_process_normalization(node: &mut Node) -> DecodeResult<RooFuncDef> {
    let object = node.object;
    let name = node.name();
    let nominal = req_f64(object, "nominalValue_")?;

    let thetas = node.args("thetaList_")?;
    let log_kappas = match object.get("logKappa_") {
        Some(Value::Doubles(log_kappas)) => log_kappas.clone(),
        None | Some(Value::Null) => Vec::new(),
        Some(other) => {
            return Err(format!(
                "ProcessNormalization '{name}': logKappa_ expected doubles, got {}",
                other.kind_name()
            ))
        }
    };
    if thetas.len() != log_kappas.len() {
        return Err(format!(
            "ProcessNormalization '{name}': thetaList_ length ({}) != logKappa_ length ({})",
            thetas.len(),
            log_kappas.len()
        ));
    }

    let asym_thetas = node.args("asymmThetaList_")?;
    let pairs = match object.get("logAsymmKappa_") {
        Some(Value::Array(pairs)) => pairs.as_slice(),
        None | Some(Value::Null) => &[],
        Some(other) => {
            return Err(format!(
                "ProcessNormalization '{name}': logAsymmKappa_ expected array, got {}",
                other.kind_name()
            ));
        }
    };
    let mut asym_kappas = Vec::with_capacity(pairs.len());
    for (i, pair) in pairs.iter().enumerate() {
        let Value::Object(pair) = pair else {
            return Err(format!(
                "ProcessNormalization '{name}': logAsymmKappa_[{i}] expected pair object, got {}",
                pair.kind_name()
            ));
        };
        asym_kappas.push((req_f64(pair, "first")?, req_f64(pair, "second")?));
    }
    if asym_thetas.len() != pairs.len() {
        return Err(format!(
            "ProcessNormalization '{name}': asymmThetaList_ length ({}) != logAsymmKappa_ length ({})",
            asym_thetas.len(),
            pairs.len()
        ));
    }

    let asym_log_kappas = asym_thetas.into_iter().zip(asym_kappas);
    Ok(RooFuncDef::ProcessNormalization {
        nominal,
        sym_log_kappas: thetas.into_iter().zip(log_kappas).collect(),
        asym_log_kappas: asym_log_kappas
            .map(|(theta, (down, up))| (theta, down, up))
            .collect(),
        other_factors: node.args("otherFactorList_")?,
    })
}
