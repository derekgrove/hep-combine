// Unbinned Gaussian+exponential mixture, N events: direct parameters vs formula-derived parameters.
use hep_combine::api::{WorkspaceLoadOptions, WorkspaceModel};
use std::time::Instant;
fn toml(n: usize, derived: bool) -> String {
    // deterministic pseudo-data: LCG uniform -> Box-Muller for signal, inverse-CDF exponential for background
    let mut s: u64 = 0x9E3779B97F4A7C15;
    let mut u = || { s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407); ((s >> 11) as f64 + 0.5) / (1u64 << 53) as f64 };
    let mut rows = String::with_capacity(n * 12);
    let lam = 0.025f64;
    for i in 0..n {
        let x = if i % 10 == 0 {
            125.0 + 1.5 * (-2.0 * u().ln()).sqrt() * (2.0 * std::f64::consts::PI * u()).cos()
        } else {
            let (a, b) = ((-lam * 100.0f64).exp(), (-lam * 180.0f64).exp());
            -((a - u() * (a - b)).ln()) / lam
        };
        let x = x.clamp(100.001, 179.999);
        rows.push_str(&format!("[{x:.5}],"));
    }
    let (mean, sigma, extra) = if derived {
        ("mean_f", "sigma_f", r#"
[[parameter]]
name = "dm"
initial = 0.0
bounds = [-2.0, 2.0]

[[parameter]]
name = "unc"
initial = 0.0
bounds = [-5.0, 5.0]
constraint = { kind = "gauss", mean = 0.0, sigma = 1.0 }

[[formula]]
name = "mean_f"
expr = "MH + dm"

[[formula]]
name = "sigma_f"
expr = "s0 * (1 + 0.1 * unc)"
"#)
    } else { ("MH", "s0", "") };
    format!(r#"
[workspace]
name = "w"

[[observable]]
name = "mgg"
min = 100.0
max = 180.0
bins = 160

[[parameter]]
name = "MH"
initial = 125.0
bounds = [120.0, 130.0]

[[parameter]]
name = "s0"
initial = 1.5
bounds = [0.5, 4.0]

[[parameter]]
name = "lam"
initial = -0.025
bounds = [-0.2, 0.0]

[[parameter]]
name = "nsig"
initial = {ns}
bounds = [0.0, {n2}]
poi = true

[[parameter]]
name = "nbkg"
initial = {nb}
bounds = [0.0, {n2}]
{extra}
[[pdf]]
name = "sig"
kind = "gaussian"
x = "mgg"
mean = "{mean}"
sigma = "{sigma}"

[[pdf]]
name = "bkg"
kind = "exponential"
x = "mgg"
lambda = "lam"

[[pdf]]
name = "sig_ext"
kind = "extend"
pdf = "sig"
norm = "nsig"

[[pdf]]
name = "bkg_ext"
kind = "extend"
pdf = "bkg"
norm = "nbkg"

[[pdf]]
name = "model"
kind = "add"
pdfs = ["sig_ext", "bkg_ext"]

[[dataset]]
name = "data"
observables = ["mgg"]
rows = [{rows}]

[model]
pdf = "model"
data = "data"
"#, ns = n as f64 * 0.1, nb = n as f64 * 0.9, n2 = n as f64 * 2.0)
}
fn med(mut v: Vec<f64>) -> f64 { v.sort_by(|a, b| a.total_cmp(b)); v[v.len() / 2] }
fn main() {
    let n: usize = std::env::args().nth(1).and_then(|s| s.parse().ok()).unwrap_or(100_000);
    println!("events {n}, threads {}", rayon::current_num_threads());
    for derived in [false, true] {
        let wm = WorkspaceModel::from_toml(&toml(n, derived), &WorkspaceLoadOptions::default()).expect("compile");
        let m = &wm.compiled().model;
        let p = m.initial.clone();
        let (f, g) = m.nll_and_grad(&p);
        let reps = if n >= 500_000 { 7 } else { 21 };
        let t_v = med((0..reps).map(|_| { let t = Instant::now(); std::hint::black_box(m.nll(&p)); t.elapsed().as_secs_f64() * 1e3 }).collect());
        let t_g = med((0..reps).map(|_| { let t = Instant::now(); std::hint::black_box(m.nll_and_grad(&p)); t.elapsed().as_secs_f64() * 1e3 }).collect());
        println!("  {:<34} params {:>2}  nll {:.6}  |g|max {:.3e}   nll {:>8.3} ms ({:>6.1} ns/evt)   nll+grad {:>8.3} ms ({:>6.1} ns/evt)",
            if derived { "formula-derived mean/sigma" } else { "direct mean/sigma" }, p.len(), f,
            g.iter().fold(0.0f64, |a, x| a.max(x.abs())), t_v, t_v * 1e6 / n as f64, t_g, t_g * 1e6 / n as f64);
    }
}
