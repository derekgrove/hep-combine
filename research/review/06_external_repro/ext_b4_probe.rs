//! External review probe (Part B4): special functions and analytic PDFs at edge cases, printed as TSV
//! for comparison against arbitrary-precision references (work/b4/ref.py).
use combine_fit::pdfs::special::faddeeva;
use combine_fit::pdfs::{Argus, Bernstein, CrystalBall, ParamRef, Pdf, Voigtian};

fn fmt(r: Result<f64, String>) -> String {
    match r {
        Ok(v) => format!("{v:e}"),
        Err(e) => format!("ERR:{}", e.replace(['\t', '\n'], " ")),
    }
}

fn main() {
    let c = ParamRef::Const;
    for &x in &[0.0, 0.5, 1.0, 3.0, 5.0, 5.5, 6.0, 6.5, 8.0, 10.0, 26.0, 27.0, 30.0, 100.0, 1e3, 1e5] {
        for &y in &[0.0, 1e-300, 1e-20, 1e-15, 1e-10, 1e-6, 1e-3, 0.1, 1.0, 10.0] {
            let (re, im) = faddeeva(x, y);
            println!("W\t{x:e}\t{y:e}\t{re:e}\t{im:e}");
        }
    }
    for &n in &[1.0, 1.0 + 1e-12, 1.0 + 1e-8, 1.0001, 1.5, 3.0, 50.0, 150.0] {
        for &a in &[1e-6, 0.05, 1.0, 3.0, 8.0, 40.0, -1.0, -3.0] {
            let pdf = Pdf::CrystalBall(CrystalBall { obs_idx: 0, mean: c(125.0), sigma: c(1.5), alpha: c(a), n: c(n) });
            let i = pdf.integral(&[(100.0, 180.0)], &[]);
            println!("CB\t{n:e}\t{a:e}\t{}\t{:e}\t{:e}\t{:e}", fmt(i), pdf.eval_unnorm(&[110.0], &[]), pdf.eval_unnorm(&[124.0], &[]), pdf.eval_unnorm(&[140.0], &[]));
        }
    }
    for &(w, s) in &[(0.004, 1.5), (1e-6, 1.5), (2.5, 2.0), (2.5, 1e-3), (0.0, 1.5), (4.0, 0.0)] {
        let pdf = Pdf::Voigtian(Voigtian { obs_idx: 0, mean: c(125.0), width: c(w), sigma: c(s) });
        let i = pdf.integral(&[(100.0, 180.0)], &[]);
        println!("VO\t{w:e}\t{s:e}\t{}\t{:e}\t{:e}\t{:e}", fmt(i), pdf.eval_unnorm(&[105.0], &[]), pdf.eval_unnorm(&[125.0], &[]), pdf.eval_unnorm(&[131.0], &[]));
    }
    for &deg in &[2usize, 8, 12, 20, 40, 80] {
        for variant in 0..2 {
            let coeffs: Vec<f64> = (0..=deg)
                .map(|k| if variant == 0 { 1.0 + 0.9 * ((k as f64) * 1.7).sin() } else if k % 2 == 0 { 1.0 } else { 1e-9 })
                .collect();
            let pdf = Pdf::Bernstein(Bernstein { obs_idx: 0, x_min: 100.0, x_max: 180.0, coeffs: coeffs.iter().map(|&v| c(v)).collect(), squared_coeffs: false });
            let i = pdf.integral(&[(100.0, 180.0)], &[]);
            let vals: Vec<String> = [100.0, 100.0001, 113.7, 140.0, 179.9999, 180.0].iter().map(|&x| format!("{:e}", pdf.eval_unnorm(&[x], &[]))).collect();
            println!("BE\t{deg}\t{variant}\t{}\t{}", fmt(i), vals.join("\t"));
        }
    }
    for &(cc, p) in &[(-20.0, 0.5), (-1e-6, 0.5), (-200.0, 0.5), (-20.0, 1.5), (-20.0, 0.1), (5.0, 0.5)] {
        let pdf = Pdf::Argus(Argus { obs_idx: 0, m0: c(5.29), c: c(cc), p: c(p) });
        let ms = [5.0, 5.28, 5.29 * (1.0 - 1e-9), 5.29 * (1.0 - 1e-15), 5.29, 5.2900001, 5.3];
        let vals: Vec<String> = ms.iter().map(|&m| format!("{:e}", pdf.eval_unnorm(&[m], &[]))).collect();
        println!("AR\t{cc:e}\t{p:e}\t{}\t{}\t{}", fmt(pdf.integral(&[(5.0, 5.29)], &[])), fmt(pdf.integral(&[(5.0, 5.3)], &[])), vals.join("\t"));
    }
}
