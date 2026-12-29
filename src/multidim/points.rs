//! Scans of points that are not on a grid: random ones, and given ones.

use rayon::prelude::*;

use super::evaluate::{invalid, Conditional, Findings, Scan};
use crate::error::EngineResult;
use crate::fit::Rng;

/// Parse a CSV table of POI coordinates (`--fromfile pts.csv`, `G2.09`).
///
/// The first non-empty, non-comment (`#`) line supplies comma-separated parameter names (e.g. `r_ggH,r_VBF`).
/// Each subsequent non-empty, non-comment line supplies comma-separated finite floating-point values for those
/// parameters.
pub fn parse_points_csv(text: &str) -> Result<Vec<Vec<(String, f64)>>, String> {
    let error = |line: usize, what: String| Err(format!("parse_points_csv: line {line}: {what}"));
    let mut lines = text
        .lines()
        .enumerate()
        .map(|(i, line)| (i + 1, line.trim()))
        .filter(|(_, line)| !line.is_empty() && !line.starts_with('#'))
        .map(|(number, line)| (number, line, line.split(',').map(str::trim)));

    let Some((number, line, names)) = lines.next() else {
        return Err("parse_points_csv: empty CSV (no header line found)".into());
    };
    let names: Vec<&str> = names.collect();
    if names.contains(&"") {
        return error(number, format!("invalid header '{line}'"));
    }
    if let Some((_, name)) = (names.iter().enumerate()).find(|&(i, name)| names[..i].contains(name))
    {
        return error(number, format!("duplicate column '{name}'"));
    }

    let mut points = Vec::new();
    for (number, _, fields) in lines {
        let fields: Vec<&str> = fields.collect();
        if fields.len() != names.len() {
            let (expected, got) = (names.len(), fields.len());
            return error(
                number,
                format!("expected {expected} columns ({names:?}), got {got}"),
            );
        }
        let mut point = Vec::with_capacity(names.len());
        for (name, field) in names.iter().zip(fields) {
            match field.parse::<f64>() {
                Ok(value) if value.is_finite() => point.push((name.to_string(), value)),
                Ok(_) => return error(number, format!("column '{name}' is not finite: '{field}'")),
                Err(_) => {
                    return error(
                        number,
                        format!("column '{name}' is not a number: '{field}'"),
                    )
                }
            }
        }
        points.push(point);
    }
    Ok(points)
}

/// `--algo random`: `points` random points in the ranges of the scanned parameters, uniform or as a Latin hypercube
/// (one point in each of `points` slices of every parameter). The same `seed` gives the same points.
pub(super) fn run_random(scan: &Scan, log: &dyn Fn(&str)) -> EngineResult<Findings> {
    let ranges = scan.finite_ranges("random")?;
    let (n, seed) = (scan.opts.points, scan.opts.seed);
    let mut rng = Rng::new(seed);
    let kind = if scan.opts.latin_hypercube {
        "Latin-hypercube"
    } else {
        "uniform"
    };
    // the slice of every point, for each parameter
    let slices: Option<Vec<Vec<usize>>> = scan
        .opts
        .latin_hypercube
        .then(|| ranges.iter().map(|_| shuffled(n, &mut rng)).collect());
    let mut fraction = |parameter: usize, point: usize| match &slices {
        Some(slices) => (slices[parameter][point] as f64 + rng.uniform()) / n as f64,
        None => rng.uniform(),
    };
    let points: Vec<Vec<f64>> = (0..n)
        .map(|point| {
            let value = |(k, &(lo, hi)): (usize, &(f64, f64))| lo + fraction(k, point) * (hi - lo);
            ranges.iter().enumerate().map(value).collect()
        })
        .collect();
    log(&format!(
        "MultiDimFit random: {n} {kind} points in {}D (seed={seed})",
        ranges.len()
    ));
    let fits: Vec<Conditional> = points
        .par_iter()
        .map(|point| scan.fit_at(point, &scan.best.point))
        .collect::<EngineResult<_>>()?;
    let mut found = Findings::default();
    for (point, fit) in points.into_iter().zip(fits) {
        found.add(scan, point, fit);
    }
    Ok(found)
}

/// The numbers below `n` in random order (Fisher-Yates).
fn shuffled(n: usize, rng: &mut Rng) -> Vec<usize> {
    let mut order: Vec<usize> = (0..n).collect();
    for i in (1..n).rev() {
        let j = (rng.uniform() * (i + 1) as f64).floor() as usize;
        order.swap(i, j.min(i));
    }
    order
}

/// `--algo fixed` and `--fromfile`: fits at given values of parameters. A parameter of interest that a point does not
/// name is held at its initial value, as in Combine.
pub(super) fn run_given(scan: &Scan, points: &[Vec<(String, f64)>]) -> EngineResult<Findings> {
    for (name, value) in points.iter().flatten() {
        if !scan.model.names.contains(name) {
            return Err(invalid(format!(
                "MultiDimFit fixed point: unknown parameter '{name}'"
            )));
        }
        if !value.is_finite() {
            return Err(invalid(format!(
                "MultiDimFit fixed point: non-finite value {value} for '{name}'"
            )));
        }
    }
    let fits: Vec<Conditional> = points
        .par_iter()
        .map(|point| {
            let mut held = point.clone();
            let initial = scan.at(&scan.poi_values(&scan.model.initial));
            held.extend(
                initial
                    .into_iter()
                    .filter(|(name, _)| !point.iter().any(|(given, _)| given == name)),
            );
            scan.fit(&held, &scan.best.point)
        })
        .collect::<EngineResult<_>>()?;
    let mut found = Findings::default();
    for fit in fits {
        found.add(scan, scan.poi_values(&fit.point), fit);
    }
    Ok(found)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_points_csv_handles_comments_whitespace_and_errors() {
        let csv = "\
# 2-POI test scan points
r_ggH, r_VBF

1.0, 1.0
0.5, 1.5
# another comment
0.0, 2.0
";
        let pts = parse_points_csv(csv).unwrap();
        assert_eq!(pts.len(), 3);
        assert_eq!(pts[0], vec![("r_ggH".into(), 1.0), ("r_VBF".into(), 1.0)]);
        assert_eq!(pts[1], vec![("r_ggH".into(), 0.5), ("r_VBF".into(), 1.5)]);
        assert_eq!(pts[2], vec![("r_ggH".into(), 0.0), ("r_VBF".into(), 2.0)]);

        assert!(parse_points_csv("").is_err());
        assert!(parse_points_csv("r1,r2\n1.0\n").is_err());
        assert!(parse_points_csv("r1,r2\n1.0,nan\n").is_err());
        assert!(parse_points_csv("r1,r1\n1.0,2.0\n").is_err());
    }
}
