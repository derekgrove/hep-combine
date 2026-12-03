//! External review repro for REV-NUM-07(b): cost of the post-Newton dense linear algebra in fit_with
//! (src/fit.rs:770 symmetric_eigen, :781-783 second symmetric_eigen of the (identical when nothing is held)
//! submatrix, :810 try_inverse) versus a Cholesky inverse, on random SPD matrices.
use nalgebra::DMatrix;
use std::time::Instant;
fn best<F: FnMut()>(reps: usize, mut f: F) -> f64 {
    (0..reps).map(|_| { let t = Instant::now(); f(); t.elapsed().as_secs_f64() }).fold(f64::INFINITY, f64::min)
}
fn main() {
    for n in [50usize, 100, 200, 400, 800] {
        let mut s = 12345u64;
        let a = DMatrix::from_fn(n, n, |_, _| { s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407); ((s >> 11) as f64 / (1u64 << 53) as f64) - 0.5 });
        let h = &a * a.transpose() + DMatrix::identity(n, n) * (n as f64);
        let te = best(5, || { std::hint::black_box(h.clone().symmetric_eigen()); });
        let ti = best(5, || { std::hint::black_box(h.clone().try_inverse()); });
        let tc = best(5, || { std::hint::black_box(h.clone().cholesky().map(|c| c.inverse())); });
        println!("N={n:4} eigen_s={te:.3e} lu_inverse_s={ti:.3e} chol_inverse_s={tc:.3e} current(2eig+inv)={:.3e} minimal(1eig+chol)={:.3e} ratio={:.2}",
            2.0 * te + ti, te + tc, (2.0 * te + ti) / (te + tc));
    }
}
