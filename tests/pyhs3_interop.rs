//! Live `pyhs3` (JAX `x64`) interoperability, portable-exact HS3 `v0.2` export hygiene,
//! P0 import correctness, `CMS::` alias coverage, SHA-256 self-round-trip & tampered-hash
//! normative fallback, and `api` facade tests (`PROP-05`).

use std::path::Path;
use std::process::Command;

use hep_combine::api::{
    self, export_hs3, export_hs3_with_profile, load_binned, load_binned_hs3, load_binned_hs3_json,
    BinnedModel, FitOptions,
};
use hep_combine::datacard::parse as parse_datacard;
use hep_combine::formula;
use hep_combine::hs3::{
    export_model_to_hs3_json, export_model_to_hs3_json_with_profile,
    export_workspace_to_hs3_json_with_profile, import_model_from_hs3_json,
    import_model_from_hs3_json_with_poi, Hs3ExportProfile,
};
use hep_combine::model::{Model, Morph, Template, TemplateMode};
use hep_combine::workspace::declarative::schema::{FuncKind, PdfKind};
use hep_combine::workspace::{
    compile_workspace, parse_hs3_json, validate_workspace, CompileOptions, RooCatDef, RooPdfDef,
    RooVarDef, RooWorkspaceGraph,
};
use serde_json::{json, Value};

fn assert_close(got: f64, want: f64, tol: f64, label: &str) {
    let diff = (got - want).abs();
    assert!(
        diff <= tol,
        "{label}: got {got:.12}, want {want:.12} (diff {diff:.3e} > tol {tol:.3e})"
    );
}

/// Discover a Python interpreter with `pyhs3`, `jax`, and `scipy` installed.
/// Checks `PYHS3_PYTHON` first, then `python3` and `python` on `PATH`.
/// Never hardcodes machine-local scratchpad paths; returns `None` to skip cleanly.
fn find_pyhs3_python() -> Option<String> {
    let mut candidates: Vec<String> = Vec::new();
    if let Ok(env_py) = std::env::var("PYHS3_PYTHON") {
        let trimmed = env_py.trim();
        if !trimmed.is_empty() {
            candidates.push(trimmed.to_string());
        }
    }
    candidates.push("python3".to_string());
    candidates.push("python".to_string());

    for py in candidates {
        if py.starts_with('/') && !Path::new(&py).exists() {
            continue;
        }
        let ok = Command::new(&py)
            .args([
                "-c",
                "import pyhs3, jax, scipy; assert hasattr(pyhs3, 'Workspace') and hasattr(pyhs3, 'jaxify')",
            ])
            .output()
            .map(|o| o.status.success())
            .unwrap_or(false);
        if ok {
            return Some(py);
        }
    }
    None
}

/// Run a live `pyhs3` (JAX `x64`) evaluation script over stdin JSON and return parsed JSON output.
fn run_pyhs3_eval(py: &str, payload: &Value) -> Value {
    let script = r#"
import json, sys, math
import numpy as np
import jax, jax.numpy as jnp
jax.config.update("jax_enable_x64", True)
import pyhs3
from scipy.optimize import minimize

req = json.loads(sys.stdin.read())
doc = json.loads(req["hs3_json"])
points = req["points"]
profile_gammas = bool(req.get("profile_gammas", False))
grad_check = req.get("grad_check", [])
hess_check = req.get("hess_check", [])

ws = pyhs3.Workspace(**doc)
model = ws.model(ws.analyses[0], progress=False)
jg = pyhs3.jaxify(-model.log_prob)
free = dict(model.free_params)
data = model.data
gam = sorted(k for k in free if k.startswith("gamma_"))

# Extract relative uncertainty sigma_i = unc_i / content_i per gamma from the HS3 document so
# profiling operates in standardized coordinates u_i = (gamma_i - 1) / sigma_i (O(1) Hessian;
# prevents linear-space constraint underflow on large initial trial steps in pyhs3 0.4.2).
gam_sigma_map = {}
for dist in doc.get("distributions", []):
    if dist.get("type") != "histfactory_dist":
        continue
    for s in dist.get("samples", []):
        contents = s.get("data", {}).get("contents", [])
        for m in s.get("modifiers", []):
            if m.get("type") == "staterror" and m.get("parameters") and m.get("data"):
                uncs = m["data"].get("uncertainties", [])
                for pname, c, u in zip(m["parameters"], contents, uncs):
                    if c > 0.0 and u > 0.0:
                        gam_sigma_map[pname] = float(u) / float(c)
gam_scales = np.asarray([gam_sigma_map.get(k, 0.05) for k in gam], dtype=np.float64)

def scalar_eval(kw_free):
    out = jg(**data, **kw_free)
    if isinstance(out, (tuple, list)):
        out = out[0]
    return jnp.ravel(out)[0]

def make_gamma_fn(overrides):
    p = dict(free)
    for k, v in overrides.items():
        if k in p:
            p[k] = np.asarray(v, dtype=np.float64)
    fixed = {k: v for k, v in p.items() if k not in gam}
    shapes = [np.shape(p[k]) for k in gam]
    scales_j = jnp.asarray(gam_scales, dtype=jnp.float64)
    def f(u):
        g = 1.0 + scales_j * u
        kw = {k: jnp.reshape(g[i], shapes[i]) for i, k in enumerate(gam)}
        return scalar_eval({**fixed, **kw})
    return f

def eval_nll(overrides):
    if not profile_gammas or not gam:
        p = dict(free)
        for k, v in overrides.items():
            if k in p:
                p[k] = np.asarray(v, dtype=np.float64)
        return float(scalar_eval(p))
    f = make_gamma_fn(overrides)
    u0 = np.zeros(len(gam), dtype=np.float64)
    bounds = [((1e-3 - 1.0) / s, (10.0 - 1.0) / s) for s in gam_scales]
    vg = jax.jit(jax.value_and_grad(f))
    r = minimize(
        lambda u: tuple(np.asarray(x, dtype=float) for x in vg(jnp.asarray(u))),
        u0,
        jac=True,
        method="L-BFGS-B",
        bounds=bounds,
        options=dict(ftol=1e-15, gtol=1e-11, maxiter=2000),
    )
    if not r.success and r.nit == 0:
        raise RuntimeError(f"gamma profiling failed: {r.message}")
    return float(r.fun)

f0 = eval_nll(req.get("ref_point", {}))
dnlls = []
for pt in points:
    dnlls.append(eval_nll(pt) - f0)

# Direct JAX grad & hessian checks at specified (param, value, base_overrides)
autodiff_results = []
for item in grad_check:
    pname = item["param"]
    val = float(item["value"])
    base = dict(free)
    for k, v in item.get("overrides", {}).items():
        if k in base:
            base[k] = np.asarray(v, dtype=np.float64)
    p_shape = np.shape(base[pname])
    def fn_1d(x):
        kw = dict(base)
        kw[pname] = jnp.reshape(x, p_shape)
        return scalar_eval(kw)
    x_arr = jnp.asarray(val, dtype=jnp.float64)
    v_val = float(fn_1d(x_arr))
    g_val = float(jax.grad(fn_1d)(x_arr))
    h_val = float(jax.hessian(fn_1d)(x_arr))
    autodiff_results.append({
        "param": pname,
        "value": val,
        "nll": v_val,
        "grad": g_val,
        "hess": h_val,
        "finite": bool(math.isfinite(v_val) and math.isfinite(g_val) and math.isfinite(h_val)),
    })

print(json.dumps({
    "pyhs3_version": pyhs3.__version__,
    "jax_version": jax.__version__,
    "n_free": len(free),
    "n_gammas": len(gam),
    "dnlls": dnlls,
    "autodiff": autodiff_results,
}))
"#;

    let mut child = Command::new(py)
        .args(["-c", script])
        .stdin(std::process::Stdio::piped())
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped())
        .spawn()
        .expect("spawn pyhs3 python");
    {
        use std::io::Write as _;
        let stdin = child.stdin.as_mut().expect("child stdin");
        stdin
            .write_all(payload.to_string().as_bytes())
            .expect("write stdin");
    }
    let output = child.wait_with_output().expect("wait pyhs3 python");
    assert!(
        output.status.success(),
        "live pyhs3 script failed:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    let stdout = String::from_utf8_lossy(&output.stdout);
    let json_line = stdout
        .lines()
        .rev()
        .find(|l| l.trim_start().starts_with('{'))
        .unwrap_or_else(|| panic!("no JSON line in pyhs3 output:\n{stdout}"));
    serde_json::from_str(json_line).expect("parse pyhs3 output JSON")
}

fn build_lnn_only_asym_model() -> Model {
    let card_txt = r#"
imax 2
jmax 1
kmax *
------------
bin          sr1     sr2
observation  128     94
------------
bin          sr1     sr1     sr2     sr2
process      sig     bkg     sig     bkg
process      0       1       0       1
rate         22.0    100.0   14.0    82.0
------------
lumi         lnN     1.025       1.025       1.025       1.025
jes_asym     lnN     0.90/1.15   0.94/1.08   0.90/1.15   0.96/1.05
theory_sig   lnN     0.85/1.20   -           0.85/1.20   -
"#;
    let card = parse_datacard("lnn_only_asym.txt", card_txt).expect("parse lnn_only card");
    Model::new(&card, None).expect("build lnn_only model")
}

/// Build a synthetic 3-bin shape + autoMCStats + asymmetric lnN model where `jes_shape` has both
/// positive and negative shifts per bin (exercising negative twin-sample yields at `-1.0, -2.0`).
fn build_shape_bb_model() -> Model {
    let card_txt = r#"
imax 3
jmax 1
kmax *
------------
bin          b1      b2      b3
observation  46      78      39
------------
bin          b1      b1      b2      b2      b3      b3
process      sig     bkg     sig     bkg     sig     bkg
process      0       1       0       1       0       1
rate         12.0    32.0    18.0    58.0    9.0     31.0
------------
lumi         lnN     1.025      1.025      1.025      1.025      1.025      1.025
btag         lnN     0.91/1.12  0.95/1.07  0.91/1.12  0.95/1.07  0.91/1.12  0.95/1.07
jes_shape    lnN     1.0        1.0        1.0        1.0        1.0        1.0
"#;
    let card = parse_datacard("shape_bb.txt", card_txt).expect("parse shape_bb card");
    let mut model = Model::new(&card, None).expect("build shape_bb model");
    model.structure_mut().channel_of = vec!["sr".into(), "sr".into(), "sr".into()];

    let jes_idx = model.index("jes_shape").expect("jes_shape idx");
    // Attach vertical shape morphing to BOTH sig (cells 0,2,4) and bkg (cells 1,3,5)
    type ShapeSpec = (Vec<usize>, [f64; 3], [f64; 3], [f64; 3], [f64; 3]);
    let specs: &[ShapeSpec] = &[
        (
            vec![0, 2, 4],
            [12.0, 18.0, 9.0],
            [13.8, 16.5, 10.2],
            [10.4, 19.6, 7.9],
            [0.9, 1.3, 0.8],
        ),
        (
            vec![1, 3, 5],
            [32.0, 58.0, 31.0],
            [35.5, 53.0, 33.8],
            [28.8, 62.5, 28.4],
            [2.4, 3.6, 2.2],
        ),
    ];
    for (cells, h0, up, dn, err_abs) in specs {
        let integral: f64 = h0.iter().sum();
        for (loc, &c) in cells.iter().enumerate() {
            model.structure_mut().rate[c] = integral;
            model.structure_mut().rel_err[c] = err_abs[loc] / integral;
        }
        let mut diff = vec![0.0; 3];
        let mut sum = vec![0.0; 3];
        for b in 0..3 {
            let hd = up[b] - h0[b];
            let ld = dn[b] - h0[b];
            diff[b] = hd - ld;
            sum[b] = hd + ld;
        }
        model.structure_mut().templates.push(Template {
            cells: cells.clone(),
            h0: h0.to_vec(),
            morphs: vec![Morph {
                name: "jes_shape".into(),
                param: jes_idx,
                scale: 1.0,
                region: 1.0,
                diff,
                sum,
            }],
            mode: TemplateMode::Events,
            log: false,
            integral,
            err: err_abs.iter().map(|e| e / integral).collect(),
        });
    }
    model.bb = vec![true, true, true];
    model
}

fn eval_hc_point(model: &Model, overrides: &[(&str, f64)]) -> Vec<f64> {
    let mut p = model.initial.clone();
    for &(name, val) in overrides {
        let idx = model
            .index(name)
            .unwrap_or_else(|| panic!("unknown model param '{name}'"));
        p[idx] = val;
    }
    p
}

fn overrides_to_json(overrides: &[(&str, f64)]) -> Value {
    let mut m = serde_json::Map::new();
    for &(k, v) in overrides {
        m.insert(k.to_string(), json!(v));
    }
    Value::Object(m)
}

// ============================================================================
// 1. Live `pyhs3` (JAX `x64`) Interop Tests (Auto-Skip if `pyhs3` Absent)
// ============================================================================

#[test]
fn live_pyhs3_lnn_only_asymmetric_parity_and_autodiff() {
    let Some(py) = find_pyhs3_python() else {
        eprintln!(
            "[pyhs3_interop] SKIP live_pyhs3_lnn_only_asymmetric_parity_and_autodiff: \
             no Python with pyhs3+jax+scipy found (set PYHS3_PYTHON to enable)"
        );
        return;
    };

    let model = build_lnn_only_asym_model();
    let hs3_json = export_model_to_hs3_json(&model, "lnn_only_asym").expect("export HS3");

    let test_points: Vec<Vec<(&str, f64)>> = vec![
        vec![("r", 0.5)],
        vec![("r", 1.8)],
        vec![("jes_asym", -1.2)],
        vec![("jes_asym", -0.5)],
        vec![("jes_asym", -0.25)],
        vec![("jes_asym", 0.25)],
        vec![("jes_asym", 0.5)],
        vec![("jes_asym", 1.3)],
        vec![("theory_sig", -0.5), ("jes_asym", 0.35), ("lumi", -0.4)],
        vec![("theory_sig", 0.5), ("jes_asym", -0.3), ("r", 1.4)],
    ];

    let ref_p = eval_hc_point(&model, &[]);
    let nll0 = model.nll(&ref_p);
    let hc_dnlls: Vec<f64> = test_points
        .iter()
        .map(|ov| model.nll(&eval_hc_point(&model, ov)) - nll0)
        .collect();

    let mut grad_checks = Vec::new();
    for pname in ["jes_asym", "theory_sig"] {
        for &knot in &[-0.5, 0.0, 0.5] {
            grad_checks.push(json!({
                "param": pname,
                "value": knot,
                "overrides": { "r": 1.2 },
            }));
        }
    }

    let payload = json!({
        "hs3_json": hs3_json,
        "profile_gammas": false,
        "ref_point": {},
        "points": test_points.iter().map(|ov| overrides_to_json(ov)).collect::<Vec<_>>(),
        "grad_check": grad_checks,
    });

    let res = run_pyhs3_eval(&py, &payload);
    let py_dnlls = res["dnlls"].as_array().expect("dnlls array");
    let mut max_diff = 0.0_f64;
    for (i, (py_v, &hc_v)) in py_dnlls.iter().zip(&hc_dnlls).enumerate() {
        let got = py_v.as_f64().expect("dnll f64");
        let diff = (got - hc_v).abs();
        max_diff = max_diff.max(diff);
        assert_close(got, hc_v, 1e-9, &format!("lnn_only point[{i}] ΔNLL"));
    }

    // Verify finite jax.grad & jax.hessian at θ = -0.5, 0.0, +0.5 AND exact gradient parity!
    let autodiff = res["autodiff"].as_array().expect("autodiff array");
    assert_eq!(autodiff.len(), 6);
    let mut max_grad_diff = 0.0_f64;
    for item in autodiff {
        let pname = item["param"].as_str().unwrap();
        let val = item["value"].as_f64().unwrap();
        assert!(
            item["finite"].as_bool().unwrap_or(false),
            "non-finite JAX autodiff for {pname}={val}: {item}"
        );
        let py_grad = item["grad"].as_f64().unwrap();
        let py_hess = item["hess"].as_f64().unwrap();
        assert!(py_grad.is_finite() && py_hess.is_finite());
        let p_vec = eval_hc_point(&model, &[("r", 1.2), (pname, val)]);
        let (_, hc_grad) = model.nll_and_grad(&p_vec);
        let g_hc = hc_grad[model.index(pname).unwrap()];
        let gdiff = (py_grad - g_hc).abs();
        max_grad_diff = max_grad_diff.max(gdiff);
        assert_close(
            py_grad,
            g_hc,
            1e-9,
            &format!("jax.grad parity for {pname}={val}"),
        );
    }

    eprintln!(
        "[pyhs3_interop] PASS lnN-only (pyhs3 {} / jax {}): max |ΔNLL|={max_diff:.2e}, max |Δgrad|={max_grad_diff:.2e}, 6/6 finite grad+hess at ±0.5,0",
        res["pyhs3_version"].as_str().unwrap_or("?"),
        res["jax_version"].as_str().unwrap_or("?"),
    );
}

#[test]
fn live_pyhs3_quick_demo_bb_and_negative_shape_pulls() {
    let Some(py) = find_pyhs3_python() else {
        eprintln!(
            "[pyhs3_interop] SKIP live_pyhs3_quick_demo_bb_and_negative_shape_pulls: \
             no Python with pyhs3+jax+scipy found (set PYHS3_PYTHON to enable)"
        );
        return;
    };

    let card_path = Path::new(env!("CARGO_MANIFEST_DIR")).join("examples/quick_demo/card.txt");
    let bm = load_binned(&card_path, "125").expect("load quick_demo");
    let model = bm.inner();
    let hs3_json = export_model_to_hs3_json(model, "quick_demo").expect("export quick_demo HS3");

    let test_points: Vec<Vec<(&str, f64)>> = vec![
        vec![("r", 0.0)],
        vec![("r", 2.0)],
        vec![("btag_sf", 0.3)],
        vec![("btag_sf", -0.4)],
        vec![("btag_sf", 1.2)],
        vec![("sf_bkg1", 1.15), ("sf_bkg2", 0.90)],
        vec![("jes_shape", 0.5)],
        vec![("jes_shape", 1.0)],
        // Explicit negative shape pulls on zero-nominal twin samples:
        vec![("jes_shape", -1.0)],
        vec![("jes_shape", -2.0)],
        vec![("r", 0.5), ("btag_sf", -0.5), ("jes_shape", -1.5)],
    ];

    let ref_p = eval_hc_point(model, &[]);
    let nll0 = model.nll(&ref_p);
    let hc_dnlls: Vec<f64> = test_points
        .iter()
        .map(|ov| model.nll(&eval_hc_point(model, ov)) - nll0)
        .collect();

    let mut grad_checks = Vec::new();
    for pname in ["btag_sf", "sig_theory"] {
        for &knot in &[-0.5, 0.0, 0.5] {
            grad_checks.push(json!({
                "param": pname,
                "value": knot,
                "overrides": { "jes_shape": -1.0 },
            }));
        }
    }

    let payload = json!({
        "hs3_json": hs3_json,
        "profile_gammas": true,
        "ref_point": {},
        "points": test_points.iter().map(|ov| overrides_to_json(ov)).collect::<Vec<_>>(),
        "grad_check": grad_checks,
    });

    let res = run_pyhs3_eval(&py, &payload);
    let py_dnlls = res["dnlls"].as_array().expect("dnlls array");
    let mut max_diff = 0.0_f64;
    let mut neg_pull_max_diff = 0.0_f64;
    for (i, (py_v, &hc_v)) in py_dnlls.iter().zip(&hc_dnlls).enumerate() {
        let got = py_v.as_f64().expect("dnll f64");
        let diff = (got - hc_v).abs();
        max_diff = max_diff.max(diff);
        if i >= 8 {
            neg_pull_max_diff = neg_pull_max_diff.max(diff);
        }
        assert_close(
            got,
            hc_v,
            1e-8,
            &format!("quick_demo point[{i}] ({:?}) ΔNLL", test_points[i]),
        );
    }

    let autodiff = res["autodiff"].as_array().expect("autodiff array");
    assert_eq!(autodiff.len(), 6);
    for item in autodiff {
        assert!(
            item["finite"].as_bool().unwrap_or(false),
            "non-finite JAX autodiff on quick_demo: {item}"
        );
    }

    eprintln!(
        "[pyhs3_interop] PASS quick_demo (pyhs3 {} / jax {}, gammas={}): max |ΔNLL|={max_diff:.2e}, neg-pull (jes=-1,-2,-1.5) max |ΔNLL|={neg_pull_max_diff:.2e}, 6/6 finite grad+hess at ±0.5,0",
        res["pyhs3_version"].as_str().unwrap_or("?"),
        res["jax_version"].as_str().unwrap_or("?"),
        res["n_gammas"],
    );
}

#[test]
fn live_pyhs3_shape_and_bb_model_parity_and_negative_pulls() {
    let Some(py) = find_pyhs3_python() else {
        eprintln!(
            "[pyhs3_interop] SKIP live_pyhs3_shape_and_bb_model_parity_and_negative_pulls: \
             no Python with pyhs3+jax+scipy found (set PYHS3_PYTHON to enable)"
        );
        return;
    };

    let model = build_shape_bb_model();
    let hs3_json = export_model_to_hs3_json(&model, "shape_bb_model").expect("export shape+BB HS3");

    let test_points: Vec<Vec<(&str, f64)>> = vec![
        vec![("r", 0.25)],
        vec![("r", 2.0)],
        vec![("btag", -0.5)],
        vec![("btag", 0.3)],
        vec![("btag", 0.5)],
        vec![("jes_shape", 1.0)],
        vec![("jes_shape", -1.0)],
        vec![("jes_shape", -2.0)],
        vec![("jes_shape", -2.0), ("btag", -0.35), ("r", 1.5)],
    ];

    let ref_p = eval_hc_point(&model, &[]);
    let nll0 = model.nll(&ref_p);
    let hc_dnlls: Vec<f64> = test_points
        .iter()
        .map(|ov| model.nll(&eval_hc_point(&model, ov)) - nll0)
        .collect();

    let mut grad_checks = Vec::new();
    for &knot in &[-0.5, 0.0, 0.5] {
        grad_checks.push(json!({
            "param": "btag",
            "value": knot,
            "overrides": { "jes_shape": -2.0 },
        }));
    }

    let payload = json!({
        "hs3_json": hs3_json,
        "profile_gammas": true,
        "ref_point": {},
        "points": test_points.iter().map(|ov| overrides_to_json(ov)).collect::<Vec<_>>(),
        "grad_check": grad_checks,
    });

    let res = run_pyhs3_eval(&py, &payload);
    let py_dnlls = res["dnlls"].as_array().expect("dnlls array");
    let mut max_diff = 0.0_f64;
    for (i, (py_v, &hc_v)) in py_dnlls.iter().zip(&hc_dnlls).enumerate() {
        let got = py_v.as_f64().expect("dnll f64");
        max_diff = max_diff.max((got - hc_v).abs());
        assert_close(
            got,
            hc_v,
            1e-8,
            &format!("shape_bb point[{i}] ({:?}) ΔNLL", test_points[i]),
        );
    }

    let autodiff = res["autodiff"].as_array().expect("autodiff array");
    assert_eq!(autodiff.len(), 3);
    for item in autodiff {
        assert!(
            item["finite"].as_bool().unwrap_or(false),
            "non-finite JAX autodiff on shape_bb: {item}"
        );
    }

    eprintln!(
        "[pyhs3_interop] PASS shape+BB (pyhs3 {} / jax {}): max |ΔNLL|={max_diff:.2e}, 3/3 finite grad+hess at ±0.5,0",
        res["pyhs3_version"].as_str().unwrap_or("?"),
        res["jax_version"].as_str().unwrap_or("?"),
    );
}

// ============================================================================
// 2. Self-Round-Trip SHA-256 & Tampered-Hash Normative Fallback Tests
// ============================================================================

#[test]
fn self_roundtrip_sha256_and_tampered_hash_normative_fallback() {
    let card_path = Path::new(env!("CARGO_MANIFEST_DIR")).join("examples/quick_demo/card.txt");
    let bm = load_binned(&card_path, "125").expect("load quick_demo");
    let model = bm.inner();

    let hs3_json = export_model_to_hs3_json(model, "quick_demo_rt").expect("export HS3");
    let doc: Value = serde_json::from_str(&hs3_json).expect("valid JSON");

    // Verify SHA-256 hash is stamped in misc.hep_combine
    let sha = doc["misc"]["hep_combine"]["normative_sha256"]
        .as_str()
        .expect("misc.hep_combine.normative_sha256 present");
    assert_eq!(sha.len(), 64, "SHA-256 hex digest must be 64 chars");
    assert!(sha.chars().all(|c| c.is_ascii_hexdigit()));

    // 1. Self-round-trip with matching hash: < 1e-11 NLL and analytic gradient parity
    let rt = import_model_from_hs3_json(&hs3_json).expect("self round-trip");
    let check_points: Vec<Vec<(&str, f64)>> = vec![
        vec![],
        vec![("r", 1.5), ("btag_sf", -0.35), ("jes_shape", -1.0)],
        vec![("r", 0.4), ("sig_theory", 0.48), ("jes_shape", -2.0)],
    ];
    for (idx, ov) in check_points.iter().enumerate() {
        let p = eval_hc_point(model, ov);
        let (na, ga) = model.nll_and_grad(&p);
        let (nb, gb) = rt.nll_and_grad(&p);
        assert_close(nb, na, 1e-11, &format!("self-RT point[{idx}] NLL"));
        for (k, (&a, &b)) in ga.iter().zip(&gb).enumerate() {
            assert_close(
                b,
                a,
                1e-11,
                &format!("self-RT point[{idx}] grad[{}] ({})", k, model.names[k]),
            );
        }
    }

    // 2. Tamper with `normative_sha256` AND inject a poison `r_max` into `misc.hep_combine`:
    //    importer MUST reject `misc.hep_combine` and fall back strictly to normative HS3 nodes!
    let mut tampered = doc.clone();
    let flipped = if let Some(rest) = sha.strip_prefix('0') {
        format!("1{rest}")
    } else {
        format!("0{}", &sha[1..])
    };
    tampered["misc"]["hep_combine"]["normative_sha256"] = json!(flipped);
    tampered["misc"]["hep_combine"]["r_max"] = json!(999999.0);
    let rt_norm =
        import_model_from_hs3_json(&tampered.to_string()).expect("normative-only fallback import");
    assert_ne!(
        rt_norm.r_max,
        Some(999999.0),
        "tampered misc.hep_combine must be ignored"
    );

    // Compare ΔNLL between original model and normative-only fallback across all check points!
    let map_point = |target: &Model, ov: &[(&str, f64)]| -> Vec<f64> {
        let mut p = target.initial.clone();
        for &(k, v) in ov {
            let idx = target
                .index(k)
                .unwrap_or_else(|| panic!("normative fallback missing param '{k}'"));
            p[idx] = v;
        }
        p
    };
    let na0 = model.nll(&map_point(model, &[]));
    let nb0 = rt_norm.nll(&map_point(&rt_norm, &[]));
    for (idx, ov) in check_points.iter().enumerate() {
        let da = model.nll(&map_point(model, ov)) - na0;
        let db = rt_norm.nll(&map_point(&rt_norm, ov)) - nb0;
        assert_close(
            db,
            da,
            1e-9,
            &format!("tampered-hash normative fallback point[{idx}] ΔNLL"),
        );
    }

    // 3. Mutate a normative observed bin count while leaving `misc.hep_combine` untouched
    //    (stale hash): importer MUST detect hash mismatch and honor the edited normative data!
    let mut edited = doc.clone();
    let orig_obs0 = edited["data"][0]["contents"][0].as_f64().unwrap();
    edited["data"][0]["contents"][0] = json!(orig_obs0 + 25.0);
    let rt_edited =
        import_model_from_hs3_json(&edited.to_string()).expect("edited normative import");
    assert_close(
        rt_edited.n_obs[0],
        orig_obs0 + 25.0,
        1e-12,
        "edited normative data must take effect when misc hash is stale",
    );
}

// ============================================================================
// 3. Portable Hygiene, Profiles, Warnings & Version Gate Tests
// ============================================================================

#[test]
fn portable_exact_hygiene_profiles_warnings_and_version_gate() {
    let model = build_shape_bb_model();
    let exp_exact =
        export_model_to_hs3_json_with_profile(&model, "hygiene", Hs3ExportProfile::PortableExact)
            .expect("PortableExact export");
    let doc: Value = serde_json::from_str(&exp_exact.json).expect("valid JSON");

    // Normative sections (excluding `misc`) must contain ZERO Combine-specific inline keys
    let mut normative = doc.clone();
    normative.as_object_mut().unwrap().remove("misc");
    let norm_str = normative.to_string();
    for forbidden in [
        "combine_sample",
        "combine_morph",
        "combine_role",
        "combine_gmn",
        "combine_cell_stat",
        "combine_formula_name",
        "combine_yield_expr_name",
        "combine_formula_constraint",
        "\"channel\"",
        "\"nominal_mean\"",
        "\"ignored\"",
        "\"hi_bins\"",
        "\"lo_bins\"",
        "\"log_hi_bins\"",
        "\"log_lo_bins\"",
        "\"AsymPow\"",
        "CMS::asympow",
        "CMS::process_normalization",
    ] {
        assert!(
            !norm_str.contains(forbidden),
            "normative HS3 must not contain forbidden token {forbidden}"
        );
    }
    // Check portable expression hygiene on every function
    for f in doc["functions"].as_array().expect("functions array") {
        let expr = f["expression"]
            .as_str()
            .expect("generic_function expression");
        for bad in ['@', '^', '?', ':'] {
            assert!(
                !expr.contains(bad),
                "portable generic_function '{}' contains forbidden char '{bad}': {expr}",
                f["name"]
            );
        }
        assert!(!expr.contains("&&") && !expr.contains('!'));
    }
    // Must use barlow_beeston_method: "full" in PortableExact
    assert_eq!(
        doc["distributions"][0]["barlow_beeston_method"].as_str(),
        Some("full")
    );

    // CompactApprox profile emits explicit approximation warning + lite BB
    let exp_compact =
        export_model_to_hs3_json_with_profile(&model, "hygiene", Hs3ExportProfile::CompactApprox)
            .expect("CompactApprox export");
    assert!(
        exp_compact
            .warnings
            .iter()
            .any(|w| w.to_lowercase().contains("approx") || w.to_lowercase().contains("staterror")),
        "CompactApprox must emit approximation warning: {:?}",
        exp_compact.warnings
    );
    let cdoc: Value = serde_json::from_str(&exp_compact.json).expect("valid CompactApprox JSON");
    assert_eq!(
        cdoc["distributions"][0]["barlow_beeston_method"].as_str(),
        Some("lite")
    );

    // LegacyInline profile works for 1-release transition and round-trips < 1e-11
    let exp_legacy =
        export_model_to_hs3_json_with_profile(&model, "hygiene", Hs3ExportProfile::LegacyInline)
            .expect("LegacyInline export");
    let rt_legacy = import_model_from_hs3_json(&exp_legacy.json).expect("LegacyInline import");
    assert_close(
        rt_legacy.nll(&model.initial),
        model.nll(&model.initial),
        1e-11,
        "LegacyInline round-trip NLL",
    );

    // Warning emitted when per-sample γ count exceeds 2,000
    let mut big_card = String::from("imax 700\njmax 3\nkmax 0\nbin");
    for i in 0..700 {
        big_card.push_str(&format!(" b{i}"));
    }
    big_card.push_str("\nobservation");
    for _ in 0..700 {
        big_card.push_str(" 10");
    }
    big_card.push_str("\nbin");
    for i in 0..700 {
        for _ in 0..4 {
            big_card.push_str(&format!(" b{i}"));
        }
    }
    big_card.push_str("\nprocess");
    for _ in 0..700 {
        big_card.push_str(" sig p1 p2 p3");
    }
    big_card.push_str("\nprocess");
    for _ in 0..700 {
        big_card.push_str(" 0 1 2 3");
    }
    big_card.push_str("\nrate");
    for _ in 0..700 {
        big_card.push_str(" 2 3 3 2");
    }
    big_card.push('\n');
    let parsed_big = parse_datacard("big_bb.txt", &big_card).expect("parse big card");
    let mut big_model = Model::new(&parsed_big, None).expect("build big model");
    big_model.bb = vec![true; 700];
    big_model.structure_mut().rel_err = vec![0.1; 2800];
    let exp_big =
        export_model_to_hs3_json_with_profile(&big_model, "big", Hs3ExportProfile::PortableExact)
            .expect("export big BB model");
    assert!(
        exp_big
            .warnings
            .iter()
            .any(|w| w.contains("2000") || w.contains("2,000") || w.contains("2800")),
        "expected >2,000 gamma warning, got: {:?}",
        exp_big.warnings
    );

    // hs3_version: "0.3" MUST STILL BE REJECTED!
    let mut v03 = doc.clone();
    v03["metadata"]["hs3_version"] = json!("0.3");
    let err_v03 = import_model_from_hs3_json(&v03.to_string())
        .expect_err("hs3_version 0.3 must remain rejected");
    assert!(err_v03.contains("0.3"), "got: {err_v03}");
}

// ============================================================================
// 4. P0 Import Fixes, `lognormal_dist`, Optional `analyses`, `CMS::` Aliases,
//    `RooMultiPdf` Refusal, and `api` Facade Tests
// ============================================================================

#[test]
fn p0_import_fixes_functions_lognormal_optional_analyses_and_cms_aliases() {
    let base_hs3 = json!({
        "metadata": { "hs3_version": "0.2" },
        "distributions": [{
            "name": "model_sr",
            "type": "histfactory_dist",
            "axes": [{ "name": "obs_sr", "min": 0.0, "max": 1.0, "nbins": 1 }],
            "samples": [
                {
                    "name": "sig",
                    "data": { "contents": [10.0] },
                    "modifiers": [
                        { "name": "mu", "type": "normfactor", "parameter": "mu" },
                        { "name": "f_scale", "type": "normfactor", "parameter": "f_scale" }
                    ]
                },
                {
                    "name": "bkg",
                    "data": { "contents": [50.0] },
                    "modifiers": []
                }
            ]
        }],
        "functions": [],
        "data": [{ "name": "data_sr", "type": "binned", "contents": [62.0] }],
        "likelihoods": [{ "name": "lh", "distributions": ["model_sr"], "data": ["data_sr"] }],
        "domains": [{
            "name": "dom",
            "type": "product_domain",
            "axes": [
                { "name": "mu", "min": 0.0, "max": 10.0 },
                { "name": "a", "min": 0.1, "max": 5.0 },
                { "name": "b", "min": 0.1, "max": 5.0 }
            ]
        }],
        "parameter_points": [{
            "name": "default_values",
            "parameters": [
                { "name": "mu", "value": 1.0 },
                { "name": "a", "value": 1.5 },
                { "name": "b", "value": 2.0 }
            ]
        }],
        "analyses": [{ "name": "ana", "likelihood": "lh", "domains": ["dom"], "parameters_of_interest": ["mu"], "init": "default_values" }]
    });

    // P0.1: generic_function missing `expression` MUST error (never silently evaluate to "1"!)
    let mut missing_expr = base_hs3.clone();
    missing_expr["functions"] = json!([{ "name": "f_scale", "type": "generic_function" }]);
    let err_me = import_model_from_hs3_json(&missing_expr.to_string())
        .expect_err("generic_function missing expression must error");
    assert!(
        err_me.contains("expression") || err_me.contains("f_scale"),
        "got: {err_me}"
    );

    // P0.2: Unknown function type MUST error (never silently evaluate to "1"!)
    let mut unknown_fn = base_hs3.clone();
    unknown_fn["functions"] = json!([{ "name": "f_scale", "type": "custom_unknown_fn_xyz" }]);
    let err_uf = import_model_from_hs3_json(&unknown_fn.to_string())
        .expect_err("unknown function type must error");
    assert!(err_uf.contains("custom_unknown_fn_xyz"), "got: {err_uf}");

    // P0.3: `product`, `sum`, and `interpolation` functions evaluate accurately
    let mut prod_doc = base_hs3.clone();
    prod_doc["functions"] =
        json!([{ "name": "f_scale", "type": "product", "factors": ["a", "b", 0.5] }]);
    let m_prod =
        import_model_from_hs3_json(&prod_doc.to_string()).expect("import product function");
    assert_close(
        m_prod.cell_yields(&m_prod.initial)[0],
        10.0 * 1.5 * 2.0 * 0.5,
        1e-12,
        "product fn",
    );

    let mut sum_doc = base_hs3.clone();
    sum_doc["functions"] =
        json!([{ "name": "f_scale", "type": "sum", "summands": ["a", "b", 0.25] }]);
    let m_sum = import_model_from_hs3_json(&sum_doc.to_string()).expect("import sum function");
    assert_close(
        m_sum.cell_yields(&m_sum.initial)[0],
        10.0 * (1.5 + 2.0 + 0.25),
        1e-12,
        "sum fn",
    );

    let mut interp_doc = base_hs3.clone();
    interp_doc["functions"] = json!([{
        "name": "f_scale",
        "type": "interpolation",
        "nom": 1.0,
        "high": [1.2],
        "low": [0.85],
        "vars": ["a"],
        "interpolationCodes": [0],
        "positiveDefinite": false
    }]);
    interp_doc["parameter_points"][0]["parameters"][1]["value"] = json!(0.5);
    let m_interp =
        import_model_from_hs3_json(&interp_doc.to_string()).expect("import interpolation function");
    assert_close(
        m_interp.cell_yields(&m_interp.initial)[0],
        10.0 * (1.0 + 0.5 * 0.2),
        1e-12,
        "interpolation code0",
    );

    // P0.4: `CMS::process_normalization` and `CMS::asympow` in binned HS3
    let mut pn_doc = base_hs3.clone();
    pn_doc["functions"] = json!([{
        "name": "f_scale",
        "type": "CMS::process_normalization",
        "nominalValue": 2.0,
        "thetaList": ["a"],
        "logKappa": [0.1],
        "asymmThetaList": [],
        "logAsymmKappa": [],
        "otherFactorList": ["b"]
    }]);
    let m_pn =
        import_model_from_hs3_json(&pn_doc.to_string()).expect("import CMS::process_normalization");
    assert_close(
        m_pn.cell_yields(&m_pn.initial)[0],
        10.0 * 2.0 * (0.1_f64 * 1.5).exp() * 2.0,
        1e-11,
        "CMS::process_normalization",
    );

    // P0.5: `lognormal_dist` auxiliary constraint
    let mut ln_doc = base_hs3.clone();
    ln_doc["functions"] = json!([{ "name": "f_scale", "type": "product", "factors": ["a"] }]);
    ln_doc["distributions"].as_array_mut().unwrap().push(json!({
        "name": "constr_a_ln",
        "type": "lognormal_dist",
        "x": "a_obs",
        "mu": "a",
        "sigma": 0.2
    }));
    ln_doc["likelihoods"][0]["aux_distributions"] = json!(["constr_a_ln"]);
    ln_doc["parameter_points"][0]["parameters"]
        .as_array_mut()
        .unwrap()
        .push(json!({ "name": "a_obs", "value": 1.0, "const": true }));
    let m_ln = import_model_from_hs3_json(&ln_doc.to_string()).expect("import lognormal_dist aux");
    let p_a0 = eval_hc_point(&m_ln, &[("a", 0.0)]);
    let p_a1 = eval_hc_point(&m_ln, &[("a", 0.4)]);
    // When x = a_obs = 1.0 -> ln(1.0) = 0.0; constraint is 0.5 * ((0.0 - a)/0.2)^2 = 2.0 at a=0.4!
    let dnll_ln = m_ln.nll(&p_a1) - m_ln.nll(&p_a0);
    // Expected yield term difference at a=0.4 vs a=0.0 plus 0.5*(0.4/0.2)^2 = 2.0
    let y0: f64 = 50.0;
    let y1: f64 = 50.0 + 10.0 * 0.4;
    let expected_dnll =
        (y1 - 62.0 * y1.ln()) - (y0 - 62.0 * y0.ln()) + 0.5 * (0.4 / 0.2_f64).powi(2);
    assert_close(dnll_ln, expected_dnll, 1e-10, "lognormal_dist aux ΔNLL");

    // P0.6: Optional `analyses` fallback to first scalar `normfactor` & explicit POI override
    let mut no_analyses = base_hs3.clone();
    no_analyses["functions"] = json!([{ "name": "f_scale", "type": "product", "factors": ["a"] }]);
    no_analyses.as_object_mut().unwrap().remove("analyses");
    let m_no_ana =
        import_model_from_hs3_json(&no_analyses.to_string()).expect("optional analyses fallback");
    assert_eq!(m_no_ana.poi, "mu");
    let m_override = import_model_from_hs3_json_with_poi(&no_analyses.to_string(), Some("a"))
        .expect("explicit poi override");
    assert_eq!(m_override.poi, "a");

    // P0.7: Exact `pyhs3` CMS:: type aliases in schema.rs & declarative hs3_io.rs
    assert_eq!(
        FuncKind::from_hs3_type("CMS::process_normalization"),
        Some(FuncKind::ProcessNormalization)
    );
    assert_eq!(
        FuncKind::from_hs3_type("CMS::asympow"),
        Some(FuncKind::AsymPow)
    );
    assert_eq!(
        PdfKind::from_hs3_type("CMS::fastverticalinterphistpdf2"),
        Some(PdfKind::FastVerticalInterpHistPdf)
    );
    assert_eq!(
        PdfKind::from_hs3_type("CMS::FastVerticalInterpHistPdf2D2"),
        Some(PdfKind::FastVerticalInterpHistPdf2D)
    );
    assert_eq!(
        PdfKind::from_hs3_type("CMS::ggZZ_background_dist"),
        Some(PdfKind::GenericPdf)
    );
    assert_eq!(
        PdfKind::from_hs3_type("CMS::qqZZ_background_dist"),
        Some(PdfKind::GenericPdf)
    );
    assert_eq!(
        PdfKind::from_hs3_type("crystalball_doublesided_dist"),
        Some(PdfKind::DoubleCrystalBall)
    );

    // Parse & compile a parametric HS3 workspace using CMS::ggZZ_background_dist, CMS::qqZZ_background_dist,
    // CMS::process_normalization, and CMS::asympow!
    let cms_param_hs3 = json!({
        "metadata": { "hs3_version": "0.2", "name": "cms_aliases_ws" },
        "domains": [{
            "name": "default_domain",
            "type": "product_domain",
            "axes": [
                { "name": "m4l", "min": 100.0, "max": 180.0 },
                { "name": "a1", "min": 0.1, "max": 10.0 },
                { "name": "a2", "min": 0.1, "max": 5.0 },
                { "name": "a3", "min": 0.001, "max": 0.2 },
                { "name": "a4", "min": 0.001, "max": 0.2 },
                { "name": "theta", "min": -5.0, "max": 5.0 }
            ]
        }],
        "parameter_points": [{
            "name": "default_values",
            "parameters": [
                { "name": "m4l", "value": 125.0 },
                { "name": "a1", "value": 1.0 },
                { "name": "a2", "value": 1.5 },
                { "name": "a3", "value": 0.02 },
                { "name": "a4", "value": 0.03 },
                { "name": "theta", "value": 0.2 }
            ]
        }],
        "functions": [
            {
                "name": "pn_fn",
                "type": "CMS::process_normalization",
                "nominalValue": 1.0,
                "thetaList": ["theta"],
                "logKappa": [0.05]
            },
            {
                "name": "ap_fn",
                "type": "CMS::asympow",
                "kappaLow": 0.9,
                "kappaHigh": 1.1,
                "theta": "theta"
            }
        ],
        "distributions": [
            {
                "name": "ggzz",
                "type": "CMS::ggZZ_background_dist",
                "m4l": "m4l",
                "a1": "a1",
                "a2": "a2",
                "a3": "a3"
            },
            {
                "name": "qqzz",
                "type": "CMS::qqZZ_background_dist",
                "m4l": "m4l",
                "a1": "a1",
                "a2": "a2",
                "a3": "a3",
                "a4": "a4"
            }
        ],
        "data": [{
            "name": "obs",
            "type": "unbinned",
            "axes": [{ "name": "m4l", "min": 100.0, "max": 180.0 }],
            "entries": [[115.0], [125.0], [140.0]]
        }],
        "likelihoods": [{ "name": "lh", "distributions": ["ggzz"], "data": ["obs"] }],
        "analyses": [{
            "name": "ModelConfig",
            "likelihood": "lh",
            "domains": ["default_domain"],
            "init": "default_values",
            "parameters_of_interest": ["a3"],
            "observables": ["m4l"]
        }]
    });
    let g = parse_hs3_json(&cms_param_hs3.to_string(), None).expect("parse CMS:: aliases HS3");
    validate_workspace(&g).expect("validate CMS:: aliases workspace");
    let compiled = compile_workspace(&g, &CompileOptions::default()).expect("compile ggzz");
    assert!(compiled.model.nll(&compiled.model.initial).is_finite());

    // P0.8: RooMultiPdf refused in portable mode with clear diagnostic
    let mut mp_ws = RooWorkspaceGraph {
        name: "mp_test".into(),
        title: "mp_test".into(),
        variables: [(
            "x".to_string(),
            RooVarDef {
                name: "x".into(),
                title: "x".into(),
                value: 125.0,
                min: 100.0,
                max: 160.0,
                error: 0.0,
                constant: false,
                bins: None,
            },
        )]
        .into_iter()
        .collect(),
        categories: [(
            "pdf_idx".to_string(),
            RooCatDef {
                name: "pdf_idx".into(),
                states: vec![("p0".into(), 0), ("p1".into(), 1)],
                index: 0,
            },
        )]
        .into_iter()
        .collect(),
        formulas: Default::default(),
        pdfs: [
            (
                "p0".to_string(),
                RooPdfDef::Uniform {
                    observables: vec!["x".into()],
                },
            ),
            (
                "p1".to_string(),
                RooPdfDef::Uniform {
                    observables: vec!["x".into()],
                },
            ),
            (
                "env".to_string(),
                RooPdfDef::MultiPdf {
                    cat: "pdf_idx".into(),
                    pdfs: vec!["p0".into(), "p1".into()],
                    correction: 0.5,
                    per_pdf_corrections: vec![0.0, 0.0],
                },
            ),
        ]
        .into_iter()
        .collect(),
        functions: Default::default(),
        datasets: Default::default(),
        data_hists: Default::default(),
        model_configs: Vec::new(),
        snapshots: Default::default(),
        snapshot_categories: Default::default(),
        named_sets: Default::default(),
        discrete_params: vec!["pdf_idx".into()],
    };
    let err_mp = export_workspace_to_hs3_json_with_profile(&mp_ws, Hs3ExportProfile::PortableExact)
        .expect_err("RooMultiPdf must be refused in PortableExact mode");
    assert!(
        err_mp.contains("RooMultiPdf") && err_mp.contains("env"),
        "expected RooMultiPdf diagnostic, got: {err_mp}"
    );
    // LegacyInline allows lossless hep-combine round-trip
    let legacy_mp =
        export_workspace_to_hs3_json_with_profile(&mp_ws, Hs3ExportProfile::LegacyInline)
            .expect("LegacyInline allows RooMultiPdf");
    assert!(legacy_mp.contains("multi_pdf_dist"));
    mp_ws.pdfs.remove("env");
    mp_ws.discrete_params.clear();
    assert!(
        export_workspace_to_hs3_json_with_profile(&mp_ws, Hs3ExportProfile::PortableExact).is_ok()
    );

    // P0.9: Check that portable formula serialization rewrites `^` to `pow(x, y)` cleanly
    let mut pow_model = build_lnn_only_asym_model();
    let r_idx = pow_model.index("r").unwrap();
    let expr = formula::parse("@0^2 + 1.0").unwrap();
    pow_model
        .structure_mut()
        .formulas
        .push(hep_combine::model::Formula {
            name: "pow_rp".into(),
            expr,
            args: vec![r_idx],
            cells: vec![0],
        });
    let pow_hs3 = export_model_to_hs3_json(&pow_model, "pow_test").expect("export pow formula");
    let pow_doc: Value = serde_json::from_str(&pow_hs3).unwrap();
    let f_pow = pow_doc["functions"]
        .as_array()
        .unwrap()
        .iter()
        .find(|f| f["name"].as_str().is_some_and(|n| n.contains("pow_rp")))
        .expect("pow_rp function exported");
    let pow_expr = f_pow["expression"].as_str().unwrap();
    assert!(pow_expr.contains("pow("), "expected pow() in {pow_expr}");
    assert!(
        !pow_expr.contains('^') && !pow_expr.contains('@'),
        "got: {pow_expr}"
    );
}

#[test]
fn api_facade_export_hs3_and_load_binned_hs3() {
    let bm = BinnedModel::from_text(
        "facade_hs3.txt",
        r#"
imax 1
jmax 1
kmax *
bin sr
observation 125
bin     sr    sr
process sig   bkg
process 0     1
rate    20    100
lumi    lnN   1.025   1.025
jes     lnN   0.92/1.11  0.96/1.05
"#,
    )
    .expect("from_text");

    let hs3_str = export_hs3(&bm, "facade_model").expect("api::export_hs3");
    let exp_prof = export_hs3_with_profile(&bm, "facade_model", Hs3ExportProfile::PortableExact)
        .expect("api::export_hs3_with_profile");
    assert_eq!(hs3_str, exp_prof.json);

    let loaded_str = load_binned_hs3_json(&hs3_str).expect("api::load_binned_hs3_json");
    let fit_orig = api::fit(&bm, &FitOptions::default()).expect("fit orig");
    let fit_rt = api::fit(&loaded_str, &FitOptions::default()).expect("fit rt");
    assert_close(
        fit_rt.nll,
        fit_orig.nll,
        1e-10,
        "api::load_binned_hs3_json fit NLL",
    );

    // Also test file-backed load_binned_hs3
    let tmp = std::env::temp_dir().join(format!("hep_combine_api_hs3_{}.json", std::process::id()));
    std::fs::write(&tmp, &hs3_str).expect("write temp HS3");
    let loaded_file = load_binned_hs3(&tmp).expect("api::load_binned_hs3");
    let _ = std::fs::remove_file(&tmp);
    let fit_file = api::fit(&loaded_file, &FitOptions::default()).expect("fit file");
    assert_close(
        fit_file.nll,
        fit_orig.nll,
        1e-10,
        "api::load_binned_hs3 fit NLL",
    );
}
