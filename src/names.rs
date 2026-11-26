//! What a signal's name says: its masses.
//!
//! Not part of the plots: the command line names a card's signal by them with or without the `plots` feature.

/// One mass of a signal name: digits, with `p` for the decimal point (`292p5` = 292.5).
fn mass(s: &str) -> Option<f64> {
    let (int, frac) = s.split_once('p').unwrap_or((s, "0"));
    let digits = |t: &str| !t.is_empty() && t.chars().all(|c| c.is_ascii_digit());
    (digits(int) && digits(frac)).then(|| format!("{int}.{frac}").parse().ok())?
}

/// (parent mass, LSP mass) from a signal name: `..._<mP>_<mLSP>` with `p` for a decimal point (`TChiWZ_300_292p5`),
/// `..._SMS_<mP x 100>_<mLSP x 100>` (the framework's SMS names, read as hundredths when the first is at least
/// 10000), or a Combine CollectLimits key mP x 10000 + mLSP.
pub fn masses(name: &str) -> Result<(f64, f64), String> {
    let mut parts = name.rsplitn(3, '_');
    if let (Some(b), Some(a)) = (parts.next(), parts.next()) {
        if let (Some(a), Some(b)) = (mass(a), mass(b)) {
            return Ok(if a >= 10000.0 {
                (a / 100.0, b / 100.0)
            } else {
                (a, b)
            });
        }
    }
    let k = name
        .parse::<f64>()
        .map_err(|_| format!("{name}: no masses in the name"))? as i64;
    Ok(((k / 10000) as f64, (k % 10000) as f64))
}
