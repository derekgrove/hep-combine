//! External review repro for REV-NUM-03(d): is the Hessian behind the reported covariance the one at the reported
//! point? Runs fit_with with several max_newton and recomputes hessian_fg (same step 1e-5) at res.point.
fn main() {
    let path = std::env::args().nth(1).expect("card");
    let (_c, model) = combine_fit::load(&path, "125", &combine_fit::quiet).expect("load");
    let fg = |x: &[f64]| model.nll_and_grad(x);
    for mn in [1usize, 2, 5, 20, 50] {
        let steps = std::cell::RefCell::new(String::new());
        let res = combine_fit::fit::fit_with(&model, &[], None, 1e-6, mn, &|s: &str| {
            if s.contains("Newton") { steps.borrow_mut().push_str(s.trim()); steps.borrow_mut().push(' '); }
        }).expect("fit");
        let b: Vec<(f64, f64)> = model.bounds.clone();
        let h = combine_fit::fit::hessian_fg(&fg, &res.point, 1e-5, Some(&b));
        let cov = h.try_inverse().unwrap();
        let k = res.names.iter().position(|n| n == "R").unwrap();
        println!("max_newton={mn:2} converged={} edm={:.3e} R={:.6e} err_reported={:.4e} err_fresh_H_at_point={:.4e} ratio={:.4} [{}]",
            res.converged, res.edm, res.values[k], res.errors[k], cov[(k, k)].max(0.0).sqrt(), res.errors[k] / cov[(k, k)].max(0.0).sqrt(), steps.borrow().trim());
    }
}
