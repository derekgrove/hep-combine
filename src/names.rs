//! What a signal's name says: its masses.
//!
//! Not part of the plots: the command line names a card's signal by them with or without the `plots` feature.

/// Parse a single non-negative mass token: digits with optional `p` or `.` decimal separator
/// (`292p5` = 292.5, `0.5` = 0.5, `125` = 125.0). Rejects leading/trailing separators and
/// multiple separators (`p5`, `29p`, `2p9p5`, `.5`, `29.`).
pub fn parse_mass_token(s: &str) -> Option<f64> {
    if s.is_empty() {
        return None;
    }
    let digits = |t: &str| !t.is_empty() && t.chars().all(|c| c.is_ascii_digit());
    if let Some((int, frac)) = s.split_once('p') {
        return (digits(int) && digits(frac)).then(|| {
            format!("{int}.{frac}")
                .parse::<f64>()
                .ok()
                .filter(|v| v.is_finite())
        })?;
    }
    if let Some((int, frac)) = s.split_once('.') {
        return (digits(int) && digits(frac))
            .then(|| s.parse::<f64>().ok().filter(|v| v.is_finite()))?;
    }
    digits(s).then(|| s.parse::<f64>().ok().filter(|v| v.is_finite()))?
}

/// (parent mass, LSP mass) from a signal name: `..._<mP>_<mLSP>` with `p` or `.` for a decimal
/// point (`TChiWZ_300_292p5`, `S_0.5_0.0`), `..._SMS_<mP x 100>_<mLSP x 100>` (masses in
/// hundredths, read so when the first is at least 10000), or a Combine CollectLimits key
/// mP x 10000 + mLSP.
pub fn masses(name: &str) -> Result<(f64, f64), String> {
    let mut parts = name.rsplitn(3, '_');
    if let (Some(b), Some(a)) = (parts.next(), parts.next()) {
        if let (Some(a), Some(b)) = (parse_mass_token(a), parse_mass_token(b)) {
            return Ok(if a >= 10000.0 {
                (a / 100.0, b / 100.0)
            } else {
                (a, b)
            });
        }
    }
    // Rust reads the names "nan" and "inf" as numbers.
    let key = name.parse::<f64>().ok().filter(|key| key.is_finite());
    let k = key.ok_or_else(|| format!("{name}: no masses in the name"))? as i64;
    Ok(((k / 10000) as f64, (k % 10000) as f64))
}
