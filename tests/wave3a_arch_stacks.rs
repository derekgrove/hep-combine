//! Wave 3A regression & verification suite (`arch-stacks`):
//! - `WS-18`: Dedicated `ParametricModel::count_constraints` replacing `__constraint_*` pseudo-channels
//!   (Poisson, Gamma patterns 1/2/3, datacard `gmN`, analytic gradients, wildcard channel masking,
//!   Asimov & frequentist toy generation, and `DiscreteModel` BnB / `allConstrainedNuisances` parity).
//! - `ARCH-03`: Unified `CombineOptionTarget` option application across binned `Model` and workspace
//!   `DiscreteModel` (`--setParameters`, `--setParameterRanges`, `--freezeParameters`,
//!   `--freezeNuisanceGroups` + `^grp` complement, `--floatParameters`, `--redefineSignalPOIs`,
//!   `mask_*=1`), unified `MultiDimFit` engine (bare 1D grid == `-P r` grid, `--continuation` /
//!   `--no-continuation`), and unified native `limits`/`significance` preparation.
//! - `ARCH-07` / `ARCH-08` / `CLI-24`: Generated `main.rs` usage consistency & library/CLI cleanliness.
//! - `WS-20`: Extensionless 4-byte ROOT magic sniff in `load_and_compile` and cross-channel node-name
//!   memoization in `resolve_to_expr`.

use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::sync::atomic::{AtomicU64, Ordering};

use hep_combine::combine_cli::{
    ensure_primary_poi, has_floating_discrete, hybrid_new_expected_search, materialize_locked,
    runaway_scan, saturated_gof,
};
use hep_combine::discrete::{fit_discrete, DiscreteModel, EnvelopeStrategy};
use hep_combine::fit::{fit, Rng};
use hep_combine::model::Model;
use hep_combine::parametric::{
    fit_parametric, generate_asimov_parametric_at, generate_toy_parametric, CountConstraintKind,
    ParametricModel,
};
use hep_combine::quiet;
use hep_combine::toys::HybridNewOptions;
use hep_combine::workspace::{
    compile_parametric_datacard, compile_workspace, load_and_compile, parse_declarative_toml,
    CompileOptions,
};
use hep_root::columns::Kind;
use hep_root::{LocalFile, RootFile};

const BIN: &str = env!("CARGO_BIN_EXE_hep-combine");
static SEQ: AtomicU64 = AtomicU64::new(1);

struct Scratch(PathBuf);

impl Scratch {
    fn new(tag: &str) -> Self {
        let id = SEQ.fetch_add(1, Ordering::Relaxed);
        let dir = PathBuf::from(env!("CARGO_TARGET_TMPDIR"))
            .join(format!("wave3a-arch-{tag}-{}-{id}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("create scratch dir");
        Self(dir)
    }

    fn path(&self, rel: &str) -> PathBuf {
        self.0.join(rel)
    }

    fn write(&self, rel: &str, body: &str) -> PathBuf {
        let p = self.path(rel);
        if let Some(parent) = p.parent() {
            std::fs::create_dir_all(parent).expect("create parent dir");
        }
        std::fs::write(&p, body).expect("write fixture");
        p
    }

    fn open(&self, rel: &str) -> RootFile<LocalFile> {
        let p = self.path(rel);
        RootFile::open(LocalFile::open(&p).unwrap_or_else(|e| panic!("open {}: {e}", p.display())))
            .unwrap_or_else(|e| panic!("open root {}: {e}", p.display()))
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn run_bin(dir: &Scratch, args: &[&str]) -> Output {
    Command::new(BIN)
        .current_dir(&dir.0)
        .args(args)
        .output()
        .expect("run hep-combine binary")
}

fn run_ok(dir: &Scratch, args: &[&str]) -> (String, String) {
    let out = run_bin(dir, args);
    let stdout = String::from_utf8_lossy(&out.stdout).into_owned();
    let stderr = String::from_utf8_lossy(&out.stderr).into_owned();
    assert!(
        out.status.success(),
        "expected success for {args:?}, got {:?}\nstdout:\n{stdout}\nstderr:\n{stderr}",
        out.status.code()
    );
    (stdout, stderr)
}

fn run_err(dir: &Scratch, args: &[&str]) -> (String, String) {
    let out = run_bin(dir, args);
    let stdout = String::from_utf8_lossy(&out.stdout).into_owned();
    let stderr = String::from_utf8_lossy(&out.stderr).into_owned();
    assert!(
        !out.status.success(),
        "expected non-zero exit for {args:?}, got 0\nstdout:\n{stdout}\nstderr:\n{stderr}"
    );
    (stdout, stderr)
}

fn column_f64(file: &RootFile<LocalFile>, tree: &str, branch: &str) -> Vec<f64> {
    let t = file
        .tree(tree)
        .unwrap_or_else(|e| panic!("tree {tree}: {e}"));
    let b = t
        .branch(branch)
        .unwrap_or_else(|| panic!("{tree} has no branch {branch}"));
    let v = file
        .read_range(b, 0, t.entries)
        .unwrap_or_else(|e| panic!("read {tree}.{branch}: {e}"));
    match v.kind {
        Kind::F64 => v
            .bytes
            .chunks_exact(8)
            .map(|c| f64::from_le_bytes(c.try_into().expect("f64 chunk")))
            .collect(),
        Kind::F32 => v
            .bytes
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes(c.try_into().expect("f32 chunk")) as f64)
            .collect(),
        Kind::I32 => v
            .bytes
            .chunks_exact(4)
            .map(|c| i32::from_le_bytes(c.try_into().expect("i32 chunk")) as f64)
            .collect(),
        other => panic!("unexpected column kind {other:?} for {tree}.{branch}"),
    }
}

fn wave3_fixture(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/vectors/wave3")
        .join(name)
}

fn assert_grad_matches_fd(label: &str, model: &ParametricModel, pt: &[f64]) {
    let (nll0, grad) = model.nll_and_grad(pt);
    assert!(nll0.is_finite(), "{label}: non-finite NLL {nll0}");
    let h = 1e-6;
    for i in 0..pt.len() {
        if model.constant.contains(&i) {
            continue;
        }
        let mut p_plus = pt.to_vec();
        let mut p_minus = pt.to_vec();
        p_plus[i] += h;
        p_minus[i] -= h;
        let fd = (model.nll(&p_plus) - model.nll(&p_minus)) / (2.0 * h);
        let diff = (grad[i] - fd).abs();
        let tol = 1e-7 * (1.0 + grad[i].abs().max(fd.abs()));
        assert!(
            diff <= tol,
            "{label}: analytic grad[{}] ('{}') = {:.12} != FD {:.12} (diff={diff:.3e}, tol={tol:.3e})",
            i,
            model.names[i],
            grad[i],
            fd
        );
    }
}

// =============================================================================
// 1. WS-18: Dedicated CountConstraint Off ParametricModel::channels
// =============================================================================

#[test]
fn ws18_poisson_gamma_all_patterns_and_gmn_live_in_count_constraints() {
    // Workspace combining:
    //  - 1 real binned parametric channel
    //  - 1 RooPoisson auxiliary constraint (`pois_aux`)
    //  - 1 RooGamma Pattern 1 (`gamma_p1`: variable x, const gamma/beta/mu)
    //  - 1 RooGamma Pattern 2 (`gamma_p2`: const x_gobs, const gamma/mu, variable beta)
    //  - 1 RooGamma Pattern 3 (`gamma_p3`: const x_gobs, variable gamma AND variable beta!)
    let toml_src = r#"
[workspace]
name = "ws18_all_count_constraints"

[[observable]]
name = "x"
min = 100.0
max = 160.0
bins = 6

[[parameter]]
name = "r"
initial = 1.0
bounds = [0.0, 10.0]
poi = true

[[parameter]]
name = "mu_s"
initial = 125.0
bounds = [120.0, 130.0]
const = true

[[parameter]]
name = "sigma_s"
initial = 3.0
bounds = [0.5, 10.0]
const = true

[[parameter]]
name = "lam"
initial = -0.02
bounds = [-0.2, -0.001]

[[parameter]]
name = "pois_nuis"
initial = 18.0
bounds = [1.0, 100.0]

[[parameter]]
name = "pois_gobs"
initial = 20.0
bounds = [0.0, 500.0]
const = true

[[parameter]]
name = "g1_theta"
initial = 12.0
bounds = [1.0, 100.0]

[[parameter]]
name = "g1_shape"
initial = 15.0
bounds = [1.0, 200.0]
const = true

[[parameter]]
name = "g1_beta"
initial = 1.0
bounds = [0.1, 10.0]
const = true

[[parameter]]
name = "g1_mu"
initial = 0.0
bounds = [0.0, 10.0]
const = true

[[parameter]]
name = "g2_xobs"
initial = 16.0
bounds = [0.0, 200.0]
const = true

[[parameter]]
name = "g2_shape"
initial = 8.0
bounds = [1.0, 200.0]
const = true

[[parameter]]
name = "g2_beta"
initial = 2.2
bounds = [0.2, 20.0]

[[parameter]]
name = "g2_mu"
initial = 0.0
bounds = [0.0, 10.0]
const = true

[[parameter]]
name = "g3_xobs"
initial = 25.0
bounds = [0.0, 200.0]
const = true

[[parameter]]
name = "g3_shape"
initial = 10.0
bounds = [1.0, 50.0]

[[parameter]]
name = "g3_beta"
initial = 2.3
bounds = [0.2, 20.0]

[[parameter]]
name = "g3_mu"
initial = 1.0
bounds = [-5.0, 10.0]
const = true

[[formula]]
name = "nsig"
expr = "20.0 * r * (g2_beta / 2.0)"

[[formula]]
name = "nbkg"
expr = "5.0 * pois_nuis + 3.0 * g1_theta + 2.0 * g3_shape * g3_beta"

[[pdf]]
name = "sig_gaus"
kind = "gaussian"
x = "x"
mean = "mu_s"
sigma = "sigma_s"

[[pdf]]
name = "bkg_exp"
kind = "exponential"
x = "x"
lambda = "lam"

[[pdf]]
name = "sig_ext"
kind = "extend"
pdf = "sig_gaus"
norm = "nsig"

[[pdf]]
name = "bkg_ext"
kind = "extend"
pdf = "bkg_exp"
norm = "nbkg"

[[pdf]]
name = "phys_pdf"
kind = "add"
pdfs = ["sig_ext", "bkg_ext"]

[[pdf]]
name = "pois_aux"
kind = "poisson"
x = "pois_gobs"
mean = "pois_nuis"

[[pdf]]
name = "gamma_p1"
kind = "gamma"
x = "g1_theta"
gamma = "g1_shape"
beta = "g1_beta"
mu = "g1_mu"

[[pdf]]
name = "gamma_p2"
kind = "gamma"
x = "g2_xobs"
gamma = "g2_shape"
beta = "g2_beta"
mu = "g2_mu"

[[pdf]]
name = "gamma_p3"
kind = "gamma"
x = "g3_xobs"
gamma = "g3_shape"
beta = "g3_beta"
mu = "g3_mu"

[[pdf]]
name = "model_s"
kind = "prod"
pdfs = ["phys_pdf", "pois_aux", "gamma_p1", "gamma_p2", "gamma_p3"]

[[data_hist]]
name = "data_obs"
observables = ["x"]
edges = [100.0, 110.0, 120.0, 130.0, 140.0, 150.0, 160.0]
counts = [45.0, 38.0, 44.0, 31.0, 22.0, 16.0]

[model]
pdf = "model_s"
data = "data_obs"
pois = ["r"]
nuisances = ["lam", "pois_nuis", "g1_theta", "g2_beta", "g3_shape", "g3_beta"]
global_observables = ["pois_gobs", "g2_xobs", "g3_xobs"]
"#;

    let graph = parse_declarative_toml(toml_src, None).expect("parse ws18 toml");
    let cw = compile_workspace(&graph, &CompileOptions::default()).expect("compile ws18");
    let model = &cw.model;

    // 1. ZERO `__constraint_*` pseudo-channels in `model.channels`!
    assert_eq!(
        model.channels.len(),
        1,
        "expected only 1 physics channel, got: {:?}",
        model.channels.iter().map(|c| c.name()).collect::<Vec<_>>()
    );
    assert!(
        model
            .channels
            .iter()
            .all(|c| !c.name().starts_with("__constraint_")),
        "model.channels must never contain __constraint_* pseudo-channels"
    );

    // 2. All 4 auxiliary count constraints live in `model.count_constraints`:
    //    3 Poisson (pois_aux, gamma_p1, gamma_p2) + 1 general Gamma (gamma_p3).
    assert_eq!(model.count_constraints.len(), 4);
    let n_pois = model
        .count_constraints
        .iter()
        .filter(|c| matches!(c.kind, CountConstraintKind::Poisson { .. }))
        .count();
    let n_gamma = model
        .count_constraints
        .iter()
        .filter(|c| matches!(c.kind, CountConstraintKind::Gamma { .. }))
        .count();
    assert_eq!((n_pois, n_gamma), (3, 1));

    // 3. Analytic gradient matches central finite difference to < 1e-7 across ALL free parameters!
    let mut pt = model.initial.clone();
    pt[model.index("r").unwrap()] = 1.4;
    pt[model.index("pois_nuis").unwrap()] = 21.5;
    pt[model.index("g1_theta").unwrap()] = 13.2;
    pt[model.index("g2_beta").unwrap()] = 1.85;
    pt[model.index("g3_shape").unwrap()] = 9.4;
    pt[model.index("g3_beta").unwrap()] = 2.6;
    assert_grad_matches_fd("ws18_all_count_constraints", model, &pt);

    // 4. Masking ALL channels (like wildcard `mask_*=1`) leaves every count constraint active!
    let mut masked = model.clone();
    for ch in &mut masked.channels {
        ch.set_masked(true);
    }
    let (nll_masked, grad_masked) = masked.nll_and_grad(&pt);
    assert!(nll_masked.is_finite());
    assert_grad_matches_fd("ws18_masked_only_constraints", &masked, &pt);
    // Verify exact closed-form constraint NLL at `pt`:
    // - pois_aux: mu = 21.5, n = 20
    let dev = |mu: f64, n: f64| mu - n - n * (mu / n).ln();
    let expected_pois = dev(21.5, 20.0);
    // - gamma_p1: mu = (13.2 - 0)/1 = 13.2, n = 15 - 1 = 14
    let expected_g1 = dev(13.2, 14.0);
    // - gamma_p2: mu = (16 - 0)/1.85, n = 8
    let expected_g2 = dev(16.0 / 1.85, 8.0);
    // - gamma_p3: obs = 25, gamma = 9.4, beta = 2.6, mu = 1.0 => y = 24, u = 24/2.6
    let u3: f64 = 24.0 / 2.6;
    let expected_g3 =
        u3 - (9.4 - 1.0) * u3.ln() + statrs::function::gamma::ln_gamma(9.4) + 2.6_f64.ln();
    let expected_total = expected_pois + expected_g1 + expected_g2 + expected_g3;
    assert!(
        (nll_masked - expected_total).abs() < 1e-12,
        "masked NLL {nll_masked:.15} != closed-form count constraints {expected_total:.15}"
    );
    // Non-zero gradient on every count-constrained parameter even when all physics channels are masked!
    for pname in ["pois_nuis", "g1_theta", "g2_beta", "g3_shape", "g3_beta"] {
        let idx = masked.index(pname).unwrap();
        assert!(
            grad_masked[idx].abs() > 1e-4,
            "expected non-zero gradient on '{pname}' when physics channels masked, got {}",
            grad_masked[idx]
        );
    }

    // 5. Asimov generation sets Poisson obs = mean(pt) and Gamma obs = mu + gamma * beta!
    let asimov = generate_asimov_parametric_at(model, &pt).expect("generate_asimov_parametric_at");
    assert_eq!(asimov.channels.len(), 1);
    assert_eq!(asimov.count_constraints.len(), 4);
    for cc in &asimov.count_constraints {
        match &cc.kind {
            CountConstraintKind::Poisson { mean, obs } => {
                let expected_obs = mean.eval(&pt);
                assert!(
                    (*obs - expected_obs).abs() < 1e-12,
                    "Asimov Poisson '{}' obs={obs} != expected {expected_obs}",
                    cc.name
                );
            }
            CountConstraintKind::Gamma {
                obs,
                gamma,
                beta,
                mu,
            } => {
                let expected_obs = mu.eval(&pt) + gamma.eval(&pt) * beta.eval(&pt);
                assert!(
                    (*obs - expected_obs).abs() < 1e-12,
                    "Asimov Gamma '{}' obs={obs} != expected {expected_obs}",
                    cc.name
                );
            }
        }
    }

    // 6. Frequentist toy generation fluctuates count_constraints global observables accurately!
    let mut rng = Rng::new(20261209);
    let n_toys = 400;
    let mut pois_samples = Vec::with_capacity(n_toys);
    let mut gamma_samples = Vec::with_capacity(n_toys);
    for _ in 0..n_toys {
        let toy = generate_toy_parametric(model, &pt, &mut rng).expect("generate_toy_parametric");
        assert_eq!(toy.channels.len(), 1);
        for cc in &toy.count_constraints {
            if cc.name == "pois_aux" {
                if let CountConstraintKind::Poisson { obs, .. } = cc.kind {
                    pois_samples.push(obs);
                }
            } else if cc.name == "gamma_p3" {
                if let CountConstraintKind::Gamma { obs, .. } = cc.kind {
                    gamma_samples.push(obs);
                }
            }
        }
    }
    let pois_mean = pois_samples.iter().sum::<f64>() / n_toys as f64;
    let gamma_mean = gamma_samples.iter().sum::<f64>() / n_toys as f64;
    let expected_gamma_mean = 1.0 + 9.4 * 2.6; // 25.44
    assert!(
        (pois_mean - 21.5).abs() < 1.2,
        "frequentist Poisson toy mean {pois_mean} far from 21.5"
    );
    assert!(
        (gamma_mean - expected_gamma_mean).abs() < 1.8,
        "frequentist Gamma toy mean {gamma_mean} far from {expected_gamma_mean}"
    );

    // 7. Parametric datacard `gmN` nuisance also lives in `count_constraints`, NOT `channels`!
    let dir = Scratch::new("ws18-gmn");
    let ws_path = wave3_fixture("hgg_multipdf_ws.root");
    let card_path = dir.write(
        "param_gmn.txt",
        &format!(
            "\
imax 1
jmax 1
kmax *
---------------
shapes data_obs ch1 {} w:data_unw
shapes sig      ch1 {} w:sig_dcb
shapes bkg      ch1 {} w:bkg_multipdf
---------------
bin          ch1
observation  -1
---------------
bin          ch1  ch1
process      sig  bkg
process      0    1
rate         1.0  50.0
---------------
cr_mc gmN 25  -   2.0
pdf_index discrete
",
            ws_path.display(),
            ws_path.display(),
            ws_path.display()
        ),
    );
    let cw_gmn = compile_parametric_datacard(&card_path, "125", &CompileOptions::default(), &quiet)
        .expect("compile parametric gmN card");
    assert_eq!(cw_gmn.model.channels.len(), 1);
    assert_eq!(cw_gmn.model.channels[0].name(), "ch1");
    assert_eq!(cw_gmn.model.count_constraints.len(), 1);
    assert_eq!(cw_gmn.model.count_constraints[0].name, "cr_mc");
    assert!(matches!(
        cw_gmn.model.count_constraints[0].kind,
        CountConstraintKind::Poisson { obs, .. } if (obs - 25.0).abs() < 1e-12
    ));
    let dm_gmn = DiscreteModel::from_compiled(&cw_gmn).expect("DiscreteModel from gmN card");
    let frozen_all_c = dm_gmn.freeze_constrained_nuisances_keeping_discrete();
    assert!(
        frozen_all_c.iter().any(|(n, _)| n == "cr_mc"),
        "allConstrainedNuisances must include gmN count constraint 'cr_mc': {frozen_all_c:?}"
    );
}

#[test]
fn ws18_discrete_bnb_with_count_constraints_matches_exhaustive() {
    // 2-category RooMultiPdf workspace with BOTH a shared Poisson constraint and a general Gamma constraint.
    let toml_src = r#"
[workspace]
name = "ws18_bnb_count"

[[observable]]
name = "x"
min = 100.0
max = 160.0
bins = 6

[[category]]
name = "channel"
states = ["ch1", "ch2"]

[[category]]
name = "pdf_idx1"
states = ["exp1", "pow1"]

[[category]]
name = "pdf_idx2"
states = ["exp2", "pow2"]

[[parameter]]
name = "r"
initial = 1.0
bounds = [0.0, 10.0]
poi = true

[[parameter]]
name = "mu"
initial = 125.0
bounds = [120.0, 130.0]
const = true

[[parameter]]
name = "sigma"
initial = 4.0
bounds = [1.0, 10.0]
const = true

[[parameter]]
name = "lam1"
initial = -0.025
bounds = [-0.2, -0.001]

[[parameter]]
name = "pow_a1"
initial = -3.0
bounds = [-10.0, -0.5]

[[parameter]]
name = "lam2"
initial = -0.03
bounds = [-0.2, -0.001]

[[parameter]]
name = "pow_a2"
initial = -3.5
bounds = [-10.0, -0.5]

[[parameter]]
name = "nbkg1"
initial = 100.0
bounds = [10.0, 500.0]

[[parameter]]
name = "nbkg2"
initial = 80.0
bounds = [10.0, 500.0]

[[parameter]]
name = "mc_scale"
initial = 20.0
bounds = [5.0, 60.0]

[[parameter]]
name = "mc_gobs"
initial = 20.0
bounds = [0.0, 200.0]
const = true

[[parameter]]
name = "g_xobs"
initial = 18.0
bounds = [0.0, 200.0]
const = true

[[parameter]]
name = "g_shape"
initial = 9.0
bounds = [2.0, 30.0]

[[parameter]]
name = "g_beta"
initial = 2.0
bounds = [0.5, 10.0]

[[parameter]]
name = "g_mu"
initial = 0.0
bounds = [0.0, 10.0]
const = true

[[formula]]
name = "nsig1"
expr = "15.0 * r * (mc_scale / 20.0)"

[[formula]]
name = "nsig2"
expr = "12.0 * r * (g_shape * g_beta / 18.0)"

[[pdf]]
name = "sig"
kind = "gaussian"
x = "x"
mean = "mu"
sigma = "sigma"

[[pdf]]
name = "bkg_exp1"
kind = "exponential"
x = "x"
lambda = "lam1"

[[pdf]]
name = "bkg_pow1"
kind = "power_law"
x = "x"
alpha = "pow_a1"

[[pdf]]
name = "bkg_mp1"
kind = "multi_pdf"
cat = "pdf_idx1"
pdfs = ["bkg_exp1", "bkg_pow1"]

[[pdf]]
name = "bkg_exp2"
kind = "exponential"
x = "x"
lambda = "lam2"

[[pdf]]
name = "bkg_pow2"
kind = "power_law"
x = "x"
alpha = "pow_a2"

[[pdf]]
name = "bkg_mp2"
kind = "multi_pdf"
cat = "pdf_idx2"
pdfs = ["bkg_exp2", "bkg_pow2"]

[[pdf]]
name = "sig1_ext"
kind = "extend"
pdf = "sig"
norm = "nsig1"

[[pdf]]
name = "bkg1_ext"
kind = "extend"
pdf = "bkg_mp1"
norm = "nbkg1"

[[pdf]]
name = "ch1_pdf"
kind = "add"
pdfs = ["sig1_ext", "bkg1_ext"]

[[pdf]]
name = "sig2_ext"
kind = "extend"
pdf = "sig"
norm = "nsig2"

[[pdf]]
name = "bkg2_ext"
kind = "extend"
pdf = "bkg_mp2"
norm = "nbkg2"

[[pdf]]
name = "ch2_pdf"
kind = "add"
pdfs = ["sig2_ext", "bkg2_ext"]

[[pdf]]
name = "sim_pdf"
kind = "simultaneous"
index_cat = "channel"
channels = { ch1 = "ch1_pdf", ch2 = "ch2_pdf" }

[[pdf]]
name = "pois_aux"
kind = "poisson"
x = "mc_gobs"
mean = "mc_scale"

[[pdf]]
name = "gamma_aux"
kind = "gamma"
x = "g_xobs"
gamma = "g_shape"
beta = "g_beta"
mu = "g_mu"

[[pdf]]
name = "model_s"
kind = "prod"
pdfs = ["sim_pdf", "pois_aux", "gamma_aux"]

[[dataset]]
name = "data_obs"
observables = ["x"]
rows = [
  [104.0], [112.0], [122.0], [125.0], [126.0], [135.0], [148.0], [155.0],
  [105.0], [114.0], [124.0], [125.5], [127.0], [138.0], [149.0], [156.0]
]
category_columns = { channel = [0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1] }

[model]
pdf = "model_s"
data = "data_obs"
pois = ["r"]
global_observables = ["mc_gobs", "g_xobs"]
"#;

    let graph = parse_declarative_toml(toml_src, None).expect("parse bnb unbinned toml");
    let cw = compile_workspace(&graph, &CompileOptions::default()).expect("compile bnb ws");
    assert_eq!(cw.model.channels.len(), 2);
    assert_eq!(cw.model.count_constraints.len(), 2);

    let dm = DiscreteModel::from_compiled(&cw).expect("build DiscreteModel");
    let exh = fit_discrete(&dm, &[], EnvelopeStrategy::Exhaustive, &quiet).expect("Exhaustive");
    let bnb =
        fit_discrete(&dm, &[], EnvelopeStrategy::BranchAndBound, &quiet).expect("BranchAndBound");
    assert_eq!(exh.best_combo, bnb.best_combo);
    assert!(
        (exh.penalized_nll - bnb.penalized_nll).abs() < 1e-7,
        "BnB penalized NLL {} != Exhaustive {}",
        bnb.penalized_nll,
        exh.penalized_nll
    );
}

// =============================================================================
// 2. ARCH-03: Unified CombineOptionTarget & Unified MultiDimFit Engine
// =============================================================================

#[test]
fn arch03_unified_options_workspace_groups_masks_and_redefine_pois() {
    let dir = Scratch::new("arch03-opts");

    // Multi-channel workspace WITH named nuisance groups (`group_theory`, `group_exp`) + 2 channels (`sr`, `cr`).
    let ws_toml = r#"
[workspace]
name = "arch03_ws"

[named_sets]
group_theory = ["th_sys"]
group_exp = ["exp_sys"]

[[observable]]
name = "x"
min = 100.0
max = 160.0
bins = 6

[[category]]
name = "channel"
states = ["sr", "cr"]

[[parameter]]
name = "r"
initial = 1.0
bounds = [0.0, 10.0]
poi = true

[[parameter]]
name = "mu"
initial = 125.0
bounds = [120.0, 130.0]
const = true

[[parameter]]
name = "sigma"
initial = 4.0
bounds = [1.0, 10.0]
const = true

[[parameter]]
name = "lam"
initial = -0.02
bounds = [-0.2, -0.001]

[[parameter]]
name = "th_sys"
initial = 0.0
bounds = [-5.0, 5.0]

[[parameter]]
name = "th_gobs"
initial = 0.0
bounds = [-5.0, 5.0]
const = true

[[parameter]]
name = "exp_sys"
initial = 0.0
bounds = [-5.0, 5.0]

[[parameter]]
name = "exp_gobs"
initial = 0.0
bounds = [-5.0, 5.0]
const = true

[[parameter]]
name = "one"
initial = 1.0
bounds = [0.0, 10.0]
const = true

[[parameter]]
name = "nbkg"
initial = 10.0
bounds = [1.0, 500.0]

[[formula]]
name = "nsig_sr"
expr = "12.0 * r * exp(0.25 * th_sys + 0.20 * exp_sys)"

[[formula]]
name = "nsig_cr"
expr = "4.0 * r * exp(0.25 * th_sys)"

[[formula]]
name = "nbkg_sr_eff"
expr = "nbkg * exp(0.15 * exp_sys)"

[[formula]]
name = "nbkg_cr_eff"
expr = "1.2 * nbkg * exp(0.15 * exp_sys)"

[[pdf]]
name = "sig_gaus"
kind = "gaussian"
x = "x"
mean = "mu"
sigma = "sigma"

[[pdf]]
name = "bkg_exp"
kind = "exponential"
x = "x"
lambda = "lam"

[[pdf]]
name = "sig_sr"
kind = "extend"
pdf = "sig_gaus"
norm = "nsig_sr"

[[pdf]]
name = "bkg_sr"
kind = "extend"
pdf = "bkg_exp"
norm = "nbkg_sr_eff"

[[pdf]]
name = "ch_sr"
kind = "add"
pdfs = ["sig_sr", "bkg_sr"]

[[pdf]]
name = "sig_cr"
kind = "extend"
pdf = "sig_gaus"
norm = "nsig_cr"

[[pdf]]
name = "bkg_cr"
kind = "extend"
pdf = "bkg_exp"
norm = "nbkg_cr_eff"

[[pdf]]
name = "ch_cr"
kind = "add"
pdfs = ["sig_cr", "bkg_cr"]

[[pdf]]
name = "sim_pdf"
kind = "simultaneous"
index_cat = "channel"
channels = { sr = "ch_sr", cr = "ch_cr" }

[[pdf]]
name = "th_constr"
kind = "gaussian"
x = "th_gobs"
mean = "th_sys"
sigma = "one"

[[pdf]]
name = "exp_constr"
kind = "gaussian"
x = "exp_gobs"
mean = "exp_sys"
sigma = "one"

[[pdf]]
name = "model_s"
kind = "prod"
pdfs = ["sim_pdf", "th_constr", "exp_constr"]

[[dataset]]
name = "data_obs"
observables = ["x"]
rows = [
  [104.0], [112.0], [122.0], [123.5], [124.0], [124.5], [125.0], [125.2], [125.5], [125.8],
  [126.0], [126.5], [127.0], [135.0], [148.0],
  [105.0], [110.0], [115.0], [120.0], [123.0], [125.0], [126.0], [132.0], [140.0], [144.0], [154.0]
]
category_columns = { channel = [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1] }

[model]
pdf = "model_s"
data = "data_obs"
pois = ["r"]
nuisances = ["lam", "th_sys", "exp_sys", "nbkg"]
global_observables = ["th_gobs", "exp_gobs"]
"#;

    let ws_path = dir.write("arch03_ws.toml", ws_toml);
    let ws_s = ws_path.to_str().expect("utf8 path");

    // 1. Full fit vs `--freezeNuisanceGroups theory` vs `--freezeNuisanceGroups ^theory` on workspace!
    run_ok(
        &dir,
        &[
            "combine",
            "-M",
            "MultiDimFit",
            ws_s,
            "--algo",
            "singles",
            "-n",
            "WsFull",
        ],
    );
    run_ok(
        &dir,
        &[
            "combine",
            "-M",
            "MultiDimFit",
            ws_s,
            "--algo",
            "singles",
            "--freezeNuisanceGroups",
            "theory",
            "-n",
            "WsFreezeTh",
        ],
    );
    run_ok(
        &dir,
        &[
            "combine",
            "-M",
            "MultiDimFit",
            ws_s,
            "--algo",
            "singles",
            "--freezeNuisanceGroups",
            "^theory",
            "-n",
            "WsFreezeCompTh",
        ],
    );

    let r_full = column_f64(
        &dir.open("hepCombineWsFull.MultiDimFit.mH120.root"),
        "limit",
        "r",
    );
    let r_fth = column_f64(
        &dir.open("hepCombineWsFreezeTh.MultiDimFit.mH120.root"),
        "limit",
        "r",
    );
    let r_comp = column_f64(
        &dir.open("hepCombineWsFreezeCompTh.MultiDimFit.mH120.root"),
        "limit",
        "r",
    );
    let w_full = r_full[2] - r_full[1];
    let w_fth = r_fth[2] - r_fth[1];
    let w_comp = r_comp[2] - r_comp[1];
    assert!(
        w_fth < w_full - 1e-4,
        "freezing workspace group 'theory' must strictly shrink 68% interval ({w_fth} vs {w_full})"
    );
    assert!(
        w_comp < w_full - 1e-4,
        "freezing workspace complement '^theory' must strictly shrink 68% interval ({w_comp} vs {w_full})"
    );

    // 2. Unknown nuisance group fails closed identically on BOTH workspace and datacard!
    let (_, err_ws) = run_err(
        &dir,
        &[
            "combine",
            "-M",
            "MultiDimFit",
            ws_s,
            "--freezeNuisanceGroups",
            "NOSUCHGROUP",
        ],
    );
    assert!(
        err_ws.contains("--freezeNuisanceGroups") && err_ws.contains("NOSUCHGROUP"),
        "expected unknown nuisance group error on workspace, got:\n{err_ws}"
    );

    // 3. `mask_sr=1` works on workspace AND unknown `mask_NOSUCH=1` fails closed!
    run_ok(
        &dir,
        &[
            "combine",
            "-M",
            "MultiDimFit",
            ws_s,
            "--setParameters",
            "mask_sr=1",
            "-n",
            "WsMaskSr",
        ],
    );
    let r_masked = column_f64(
        &dir.open("hepCombineWsMaskSr.MultiDimFit.mH120.root"),
        "limit",
        "r",
    );
    assert!(
        (r_masked[0] - r_full[0]).abs() > 1e-2,
        "masking SR on workspace must change best-fit r ({} vs {})",
        r_masked[0],
        r_full[0]
    );
    let (_, err_mask) = run_err(
        &dir,
        &[
            "combine",
            "-M",
            "MultiDimFit",
            ws_s,
            "--setParameters",
            "mask_NOSUCH=1",
        ],
    );
    assert!(
        err_mask.contains("unknown channel") && err_mask.contains("NOSUCH"),
        "expected unknown channel mask error on workspace, got:\n{err_mask}"
    );

    // 4. `--redefineSignalPOIs`, `--setParameterRanges`, `--floatParameters` work on workspace!
    run_ok(
        &dir,
        &[
            "combine",
            "-M",
            "MultiDimFit",
            ws_s,
            "--redefineSignalPOIs",
            "nbkg",
            "--setParameterRanges",
            "nbkg=1,100",
            "--floatParameters",
            "th_sys",
            "-n",
            "WsRedef",
        ],
    );
    let nbkg_col = column_f64(
        &dir.open("hepCombineWsRedef.MultiDimFit.mH120.root"),
        "limit",
        "nbkg",
    );
    assert_eq!(nbkg_col.len(), 1);
    assert!(nbkg_col[0] >= 1.0 && nbkg_col[0] <= 100.0);
}

#[test]
fn arch03_bare_1d_multidimfit_grid_matches_explicit_poi_and_supports_continuation_flag() {
    let dir = Scratch::new("arch03-mdf");
    let card_path = dir.write(
        "card.txt",
        "\
imax 2
jmax 1
kmax 2
------------
bin          ch1   ch2
observation  24    18
------------
bin          ch1   ch1   ch2   ch2
process      sig   bkg   sig   bkg
process      0     1     0     1
rate         6.0   12.0  4.0   12.0
------------
lumi    lnN  1.05  1.05  1.05  1.05
bkgsys  lnN  -     1.12  -     1.10
",
    );
    let card_s = card_path.to_str().expect("utf8 path");

    // 1. Bare `MultiDimFit --algo grid --points 50` (NO `-P`!) vs explicit `-P r`:
    //    Both MUST go through `src/multidim.rs` + `mdf_tree_multi` and produce identical trees!
    run_ok(
        &dir,
        &[
            "combine",
            "-M",
            "MultiDimFit",
            card_s,
            "--algo",
            "grid",
            "--points",
            "50",
            "--rMin",
            "0",
            "--rMax",
            "4",
            "--saveNLL",
            "-n",
            "Bare",
        ],
    );
    run_ok(
        &dir,
        &[
            "combine",
            "-M",
            "MultiDimFit",
            card_s,
            "--algo",
            "grid",
            "--points",
            "50",
            "-P",
            "r",
            "--rMin",
            "0",
            "--rMax",
            "4",
            "--saveNLL",
            "-n",
            "ExplicitP",
        ],
    );
    run_ok(
        &dir,
        &[
            "combine",
            "-M",
            "MultiDimFit",
            card_s,
            "--algo",
            "grid",
            "--points",
            "50",
            "--rMin",
            "0",
            "--rMax",
            "4",
            "--no-continuation",
            "--saveNLL",
            "-n",
            "NoCont",
        ],
    );

    let f_bare = dir.open("hepCombineBare.MultiDimFit.mH120.root");
    let f_exp = dir.open("hepCombineExplicitP.MultiDimFit.mH120.root");
    let f_nc = dir.open("hepCombineNoCont.MultiDimFit.mH120.root");

    for branch in ["r", "deltaNLL", "quantileExpected", "nll", "nll0"] {
        let a = column_f64(&f_bare, "limit", branch);
        let b = column_f64(&f_exp, "limit", branch);
        let c = column_f64(&f_nc, "limit", branch);
        assert_eq!(a.len(), 51, "branch {branch} row count");
        assert_eq!(a.len(), b.len(), "branch {branch} bare vs -P r length");
        assert_eq!(
            a.len(),
            c.len(),
            "branch {branch} bare vs --no-continuation length"
        );
        for i in 0..a.len() {
            assert!(
                (a[i] - b[i]).abs() < 1e-5,
                "branch {branch}[{i}]: bare={} vs -P r={}",
                a[i],
                b[i]
            );
            assert!(
                (a[i] - c[i]).abs() < 1e-5,
                "branch {branch}[{i}]: bare={} vs --no-continuation={}",
                a[i],
                c[i]
            );
        }
    }
    // Constant `nll` branch across all 51 rows (CLI-09).
    let nll_col = column_f64(&f_bare, "limit", "nll");
    assert!(
        nll_col.iter().all(|&v| (v - nll_col[0]).abs() < 1e-6),
        "nll branch must be constant across all rows: {nll_col:?}"
    );
}

// =============================================================================
// 3. ARCH-07 / ARCH-08 / CLI-24: Library Cleanliness & Unified main.rs Usage
// =============================================================================

#[test]
fn arch07_arch08_library_helpers_quiet_and_usage_generated() {
    let dir = Scratch::new("arch07-08");
    let (help_out, _) = run_ok(&dir, &["--help"]);
    for cmd in [
        "summary",
        "fit",
        "limits",
        "significance",
        "diagnostics",
        "impacts",
        "combine",
        "parametric-fit",
        "envelope-scan",
        "bias-study",
        "quirks",
        "migrate",
    ] {
        assert!(
            help_out.contains(&format!("hep-combine {cmd}")),
            "generated usage missing command '{cmd}'"
        );
    }

    // Exercise public library-called `combine_cli` helpers with quiet logger.
    let card = hep_combine::datacard::parse(
        "inline.txt",
        "imax 1\njmax 1\nkmax 1\nbin ch1\nobservation 14\nbin ch1 ch1\nprocess sig bkg\nprocess 0 1\nrate 3 5\nlumi lnN 1.05 1.05\n",
    )
    .expect("parse card");
    let model = Model::new(&card, None).expect("build model");
    let fr = fit(&model, &[], None, &quiet).expect("fit");
    assert!(runaway_scan(&model, &[], &fr).is_none());
    let gof = saturated_gof(&model, 5, 7, 125.0).expect("saturated_gof");
    assert!(gof.obs.is_finite());
    let hn_opts = HybridNewOptions::default()
        .with_toys_per_point(20)
        .with_r_min(0.0)
        .with_r_max(15.0)
        .with_max_iters(4);
    let expected = hybrid_new_expected_search(&model, &hn_opts, &[0.5], &quiet)
        .expect("hybrid_new_expected_search");
    assert_eq!(expected.expected.len(), 1);

    let ws_disc = load_and_compile(
        &wave3_fixture("hgg_multipdf_ws.root"),
        None,
        &CompileOptions::default(),
        &quiet,
    )
    .expect("load_and_compile");
    let mut pm = ws_disc.model.clone();
    ensure_primary_poi(&mut pm);
    let dm = DiscreteModel::from_compiled(&ws_disc).expect("DiscreteModel");
    assert!(has_floating_discrete(&dm));
    let mat = materialize_locked(&dm).expect("materialize_locked");
    assert!(!mat.names.is_empty());
}

// =============================================================================
// 4. WS-20: 4-Byte ROOT Magic Sniff & Cross-Channel resolve_to_expr Memoization
// =============================================================================

#[test]
fn ws20_extensionless_root_magic_sniff_and_multichannel_memoization() {
    let dir = Scratch::new("ws20");

    // 1. Copy binary `.root` workspace to a path WITHOUT `.root` extension; verify 4-byte magic dispatch!
    let orig_root = wave3_fixture("t2w_parametric_ws.root");
    let no_ext = dir.path("workspace_binary_blob");
    std::fs::copy(&orig_root, &no_ext).expect("copy root workspace");

    let cw_orig = load_and_compile(&orig_root, None, &CompileOptions::default(), &quiet)
        .expect("compile .root");
    let cw_noext = load_and_compile(&no_ext, None, &CompileOptions::default(), &quiet)
        .expect("compile extensionless ROOT via 4-byte magic sniff");
    assert_eq!(cw_orig.model.names, cw_noext.model.names);
    assert_eq!(cw_orig.model.channels.len(), cw_noext.model.channels.len());
    assert!(
        (cw_orig.model.nll(&cw_orig.model.initial) - cw_noext.model.nll(&cw_noext.model.initial))
            .abs()
            < 1e-12
    );

    // 2. 12-channel simultaneous workspace sharing a multi-layer DAG of formulas & ProcessNormalization
    //    across all 12 channels (exercising `resolve_to_expr` cross-channel node memoization!).
    let n_ch = 12usize;
    let mut toml = String::from(
        r#"
[workspace]
name = "ws20_shared_dag_12ch"

[[observable]]
name = "x"
min = 100.0
max = 160.0
bins = 6

[[parameter]]
name = "r"
initial = 1.0
bounds = [0.0, 10.0]
poi = true

[[parameter]]
name = "mu"
initial = 125.0
bounds = [120.0, 130.0]
const = true

[[parameter]]
name = "sigma"
initial = 4.0
bounds = [1.0, 10.0]
const = true

[[parameter]]
name = "lam"
initial = -0.025
bounds = [-0.2, -0.001]

[[parameter]]
name = "nuis_a"
initial = 0.2
bounds = [-5.0, 5.0]

[[parameter]]
name = "nuis_b"
initial = -0.15
bounds = [-5.0, 5.0]

[[parameter]]
name = "gobs_a"
initial = 0.0
bounds = [-5.0, 5.0]
const = true

[[parameter]]
name = "gobs_b"
initial = 0.0
bounds = [-5.0, 5.0]
const = true

[[parameter]]
name = "one"
initial = 1.0
bounds = [0.0, 10.0]
const = true

[[formula]]
name = "shared_f1"
expr = "exp(0.05 * nuis_a) * exp(0.04 * nuis_b)"

[[formula]]
name = "shared_f2"
expr = "shared_f1 * (1.0 + 0.02 * nuis_a)"

[[formula]]
name = "shared_sig_scale"
expr = "r * shared_f2"

[[pdf]]
name = "sig_gaus"
kind = "gaussian"
x = "x"
mean = "mu"
sigma = "sigma"

[[pdf]]
name = "bkg_exp"
kind = "exponential"
x = "x"
lambda = "lam"

[[pdf]]
name = "constr_a"
kind = "gaussian"
x = "gobs_a"
mean = "nuis_a"
sigma = "one"

[[pdf]]
name = "constr_b"
kind = "gaussian"
x = "gobs_b"
mean = "nuis_b"
sigma = "one"
"#,
    );
    let states: Vec<String> = (0..n_ch).map(|c| format!("\"ch{c}\"")).collect();
    toml.push_str(&format!(
        "\n[[category]]\nname = \"channel\"\nstates = [{}]\n",
        states.join(", ")
    ));
    let mut ch_map = Vec::new();
    let mut rows = Vec::new();
    let mut cats = Vec::new();
    for c in 0..n_ch {
        let base_sig = 5.0 + c as f64;
        let base_bkg = 20.0 + 2.0 * c as f64;
        toml.push_str(&format!(
            r#"
[[parameter]]
name = "nbkg_{c}"
initial = {base_bkg}
bounds = [1.0, 500.0]

[[formula]]
name = "nsig_{c}"
expr = "{base_sig} * shared_sig_scale"

[[pdf]]
name = "sig_ext_{c}"
kind = "extend"
pdf = "sig_gaus"
norm = "nsig_{c}"

[[pdf]]
name = "bkg_ext_{c}"
kind = "extend"
pdf = "bkg_exp"
norm = "nbkg_{c}"

[[pdf]]
name = "ch_pdf_{c}"
kind = "add"
pdfs = ["sig_ext_{c}", "bkg_ext_{c}"]
"#
        ));
        ch_map.push(format!("ch{c} = \"ch_pdf_{c}\""));
        for &xv in &[105.0, 118.0, 125.0, 134.0, 148.0] {
            rows.push(format!("  [{xv}]"));
            cats.push(c.to_string());
        }
    }
    toml.push_str(&format!(
        r#"
[[pdf]]
name = "sim_pdf"
kind = "simultaneous"
index_cat = "channel"
channels = {{ {} }}

[[pdf]]
name = "model_s"
kind = "prod"
pdfs = ["sim_pdf", "constr_a", "constr_b"]

[[dataset]]
name = "data_obs"
observables = ["x"]
rows = [
{}
]
category_columns = {{ channel = [{}] }}

[model]
pdf = "model_s"
data = "data_obs"
pois = ["r"]
global_observables = ["gobs_a", "gobs_b"]
"#,
        ch_map.join(", "),
        rows.join(",\n"),
        cats.join(", ")
    ));

    let graph = parse_declarative_toml(&toml, None).expect("parse 12ch toml");
    let cw = compile_workspace(&graph, &CompileOptions::default()).expect("compile 12ch");
    assert_eq!(cw.model.channels.len(), n_ch);
    assert_grad_matches_fd("ws20_12ch_memoized", &cw.model, &cw.model.initial);
    let fit = fit_parametric(&cw.model, &[], None, &quiet).expect("fit 12ch");
    assert!(fit.converged, "12ch fit failed: {}", fit.message);
}
