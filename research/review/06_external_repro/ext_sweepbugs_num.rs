//! External review probes for REV-NUM-05 / REV-STAT-07(zscore) corner cases.
use std::sync::mpsc;
use std::time::Duration;
fn with_timeout<F: FnOnce() -> String + Send + 'static>(label: &str, f: F) {
    let (tx, rx) = mpsc::channel();
    std::thread::spawn(move || { let _ = tx.send(f()); });
    match rx.recv_timeout(Duration::from_secs(5)) {
        Ok(s) => println!("{label}: {s}"),
        Err(_) => println!("{label}: TIMEOUT (>5 s, still running)"),
    }
}
fn main() {
    // 1. sqrt at 0 and pow with non-literal negative exponent
    for (txt, args) in [("sqrt(@0)", vec![0.0]), ("@0^-2", vec![-2.0]), ("@0^(1+1)", vec![-2.0]), ("@0^@1", vec![-2.0, 2.0])] {
        let e = combine_fit::formula::parse(txt).unwrap();
        let (v, g) = e.eval_grad(&args);
        println!("eval_grad {txt} at {args:?}: value = {v}, grad = {g:?}");
    }
    // 2. rateParam sqrt(r) card: NLL at r = 0
    let path = std::env::args().nth(1).expect("card");
    let (_c, m) = combine_fit::load(&path, "125", &combine_fit::quiet).expect("load");
    let ri = m.names.iter().position(|n| n == "r").unwrap();
    for r in [0.0, 1e-12, 0.5] {
        let mut p = m.initial.clone(); p[ri] = r;
        let (f, g) = m.nll_and_grad(&p);
        println!("sqrt(r) card: r = {r}: nll_and_grad -> nll = {f}, grad = {g:?}; nll() = {}", m.nll(&p));
    }
    match combine_fit::fit::fit(&m, &[("r".to_string(), 0.0)], None, &combine_fit::quiet) {
        Ok(f) => println!("fit with r fixed at 0: nll = {}, converged = {}", f.nll, f.converged),
        Err(e) => println!("fit with r fixed at 0: Err({e})"),
    }
    // 3. brentq with NaN mid-search
    let mut calls = 0;
    let mut f = |x: f64| { calls += 1; if calls > 2 { f64::NAN } else { x - 0.3 } };
    println!("brentq(NaN after 2 calls) on [0,1] -> {:?}", combine_fit::roots::brentq(&mut f, 0.0, 1.0, 1e-12, 1e-12, 100));
    // 4. NaN into public incomplete-gamma users
    with_timeout("poisson_errors(&[NaN])", || format!("{:?}", combine_fit::root_math::poisson_errors(&[f64::NAN])));
    with_timeout("poisson_observable_range(NaN, 1e-12)", || format!("{:?}", combine_fit::root_math::poisson_observable_range(f64::NAN, 1e-12)));
    with_timeout("gamma_parameter_range(NaN)", || format!("{:?}", combine_fit::root_math::gamma_parameter_range(f64::NAN)));
    // 5. zscore::bin_z degenerate and step behaviour
    println!("bin_z(5, 0, 0) = {:?}", combine_fit::zscore::bin_z(5.0, 0.0, 0.0));
    for b in [0.9, 0.95, 1.0, 1.05, 1.1] {
        println!("bin_z(3, {b}, 1.0) = {:?}", combine_fit::zscore::bin_z(3.0, b, 1.0));
    }
    // 6. norm_sf underflow near 38 sigma
    for z in [37.0, 38.0, 38.5, 39.0] { println!("norm_sf({z}) = {:e}", combine_fit::stats::norm_sf(z)); }
}
