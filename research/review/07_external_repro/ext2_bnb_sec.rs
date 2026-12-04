//! bnb track secondary: zscore::bin_z NaN / monotonicity (Round 1 STAT-07.6a values).
fn main() {
    println!("bin_z(5,0,0) = {:?}", combine_fit::zscore::bin_z(5.0, 0.0, 0.0));
    for b in [0.90, 0.95, 1.00, 1.05, 1.10] {
        println!("n=3 s=1 b={b:.2}: z = {:.4}", combine_fit::zscore::bin_z(3.0, b, 1.0).0);
    }
    let mut prev = f64::INFINITY; let mut viol = 0; let mut nan = 0;
    for i in 0..2000 { let b = 0.05 + i as f64 * 0.005; let z = combine_fit::zscore::bin_z(3.0, b, 1.0).0; if z.is_nan() { nan += 1 } if z > prev + 1e-9 { viol += 1 } prev = z; }
    println!("fine scan b in [0.05,10.05], n=3, s=1: monotonicity violations {viol}, NaN {nan}");
}
