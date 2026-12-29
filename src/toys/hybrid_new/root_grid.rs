//! Grids of hypothesis tests from the ROOT files of CMS Combine and RooStats.

use std::fmt::Display;
use std::path::Path;

use hep_root::file::{latest_cycles, Key};
use hep_root::roofit::{HypoTestInverterResult, HypoTestResult, SamplingDistribution};
use hep_root::{LocalFile, RootFile};

use super::{cls_ratio, HybridNewGrid, HypoTestPoint};
use crate::toys::test_stats::TestStatKind;
use crate::toys::ToyMode;

/// Load a [`HybridNewGrid`] directly from a CMS Combine / RooStats ROOT file containing
/// `toys/HypoTestResult_*` keys, a `RooStats::HypoTestInverterResult`, or a `RooWorkspace`
/// embedding RooStats hypothesis-test objects (`CLI-14`, `hep-root 0.8.0`).
pub fn load_grid_from_root(path: &Path, poi_name: Option<&str>) -> Result<HybridNewGrid, String> {
    let shown = path.display();
    let local = LocalFile::open(path)
        .map_err(|e| format!("load_grid_from_root: cannot open {shown}: {e}"))?;
    let file = RootFile::open(local)
        .map_err(|e| format!("load_grid_from_root: cannot read ROOT {shown}: {e}"))?;

    let mut found = FoundPoints {
        poi_name,
        points: Vec::new(),
    };
    let toys = file.directory_keys_at("toys").unwrap_or_default();
    for (folder, keys) in [("toys/", toys.as_slice()), ("", file.keys())] {
        for key in latest_cycles(keys) {
            let at = format!("{folder}{}", key.name);
            let error = |e: &dyn Display| format!("load_grid_from_root: {shown} '{at}': {e}");
            match key.class_name.as_str() {
                "RooStats::HypoTestInverterResult" => {
                    let scan = file.hypo_test_inverter_result_at(&at);
                    found.add_scan(&scan.map_err(|e| error(&e))?);
                }
                "RooStats::HypoTestResult" => {
                    let test = file.hypo_test_result_at(&at).map_err(|e| error(&e))?;
                    if !found.add_test(&test, Some(key)) {
                        return Err(format!(
                            "load_grid_from_root: cannot determine POI value from key '{}' in {shown}",
                            key.name
                        ));
                    }
                }
                _ => {}
            }
        }
    }
    if found.points.is_empty() {
        for key in latest_cycles(file.keys()) {
            if key.class_name != "RooWorkspace" {
                continue;
            }
            if let Ok(workspace) = file.workspace(key) {
                for scan in &workspace.hypo_test_inverter_results {
                    found.add_scan(scan);
                }
                for test in &workspace.hypo_test_results {
                    found.add_test(test, None);
                }
            }
        }
    }

    let Some(&(test_stat, _)) = found.points.first() else {
        return Err(format!(
            "load_grid_from_root: {shown} contains no RooStats::HypoTestResult or HypoTestInverterResult objects"
        ));
    };
    let mut grid = HybridNewGrid::new(test_stat, ToyMode::Frequentist);
    for (_, point) in found.points {
        grid.insert(point);
    }
    Ok(grid)
}

/// The hypothesis tests of a file, each with its test statistic.
struct FoundPoints<'a> {
    poi_name: Option<&'a str>,
    points: Vec<(TestStatKind, HypoTestPoint)>,
}

impl FoundPoints<'_> {
    fn add_scan(&mut self, scan: &HypoTestInverterResult) {
        let points = scan.points.iter().filter(|point| point.x.is_finite());
        self.points
            .extend(points.map(|point| point_from_root(point.x, &point.result)));
    }

    /// Add a test at the POI value in the name of its key, its own name or its title; `false` if none of them has one.
    fn add_test(&mut self, test: &HypoTestResult, key: Option<&Key>) -> bool {
        let key = key.map(|key| &key.name);
        let r = (key.into_iter().chain([&test.name, &test.title]))
            .find_map(|name| r_from_key_name(name, self.poi_name));
        self.points.extend(r.map(|r| point_from_root(r, test)));
        r.is_some()
    }
}

/// Extract the tested signal-strength `r` from a CMS Combine `HybridNew` key name such as
/// `HypoTestResult_mh120_r1.5_4170655849` or `HypoTestResult_mh125_mu0.25_12345`.
fn r_from_key_name(key_name: &str, poi_name: Option<&str>) -> Option<f64> {
    let tokens = || {
        let name = key_name.strip_prefix("HypoTestResult_");
        name.unwrap_or(key_name).split('_')
    };
    let finite = |number: &str| number.parse().ok().filter(|value: &f64| value.is_finite());
    let after = |poi: &str| {
        tokens().find_map(|token| {
            let number = token.strip_prefix(poi)?;
            // not the "inf" and "nan" of a name
            let is_number = number.starts_with(|c: char| c.is_ascii_digit() || "-+.".contains(c));
            is_number.then(|| finite(number)).flatten()
        })
    };
    // Without the name of the POI: letters and a number, but not the mass, nor the seed, which has no letters.
    let after_letters = || {
        let not_mass = |token: &&str| !token.starts_with("mh") && !token.starts_with("MH");
        tokens().filter(not_mass).find_map(|token| {
            let start = token.find(|c: char| c.is_ascii_digit() || c == '-' || c == '+')?;
            (start > 0).then(|| finite(&token[start..])).flatten()
        })
    };
    poi_name
        .and_then(after)
        .or_else(|| after("r"))
        .or_else(after_letters)
}

fn point_from_root(r: f64, test: &HypoTestResult) -> (TestStatKind, HypoTestPoint) {
    let test_stat = if test.pvalue_is_right_tail {
        TestStatKind::Lhc
    } else {
        TestStatKind::Lep
    };
    // By default the null hypothesis of Combine is B-only and the alternative S+B.
    let null = (&test.null_distribution, test.null_pvalue_error);
    let alternate = (&test.alt_distribution, test.alternate_pvalue_error);
    let ((sb, clsb_err), (b, clb_err)) = if test.background_is_alt {
        (null, alternate)
    } else {
        (alternate, null)
    };
    // CMS Combine stores DeltaNLL = q / 2 in RooStats::HypoTestResult; scale by 2 to match
    // hep-combine's 2*DeltaNLL convention (all tail probabilities CLsb/CLb/CLs are invariant).
    let q_obs = 2.0 * test.test_statistic_data;
    let (q_sb, w_sb) = toys_from_root(sb.as_ref());
    let (q_b, w_b) = toys_from_root(b.as_ref());
    if !q_sb.is_empty() && !q_b.is_empty() {
        let tail = test_stat.tail_direction();
        let point = HypoTestPoint::from_toys(r, q_obs, (q_sb, w_sb), (q_b, w_b), tail);
        return (test_stat, point);
    }
    // a file without toys still has their p-values
    let (clsb, clb) = (test.cls_b(), test.cl_b());
    let (cls, cls_err) = cls_ratio((clsb, clsb_err), (clb, clb_err));
    let point = HypoTestPoint {
        r,
        q_obs,
        q_sb,
        q_b,
        w_sb: None,
        w_b: None,
        clsb,
        clsb_err,
        clb,
        clb_err,
        cls,
        cls_err,
    };
    (test_stat, point)
}

/// The test statistics of toys, and their weights if they are not all 1.
fn toys_from_root(toys: Option<&SamplingDistribution>) -> (Vec<f64>, Option<Vec<f64>>) {
    let Some(toys) = toys else {
        return (Vec::new(), None);
    };
    let q = toys.values.iter().map(|&delta_nll| 2.0 * delta_nll);
    let weights = &toys.weights;
    let weighted = weights.len() == toys.values.len()
        && weights.iter().all(|&w| w.is_finite() && w >= 0.0)
        && weights.iter().any(|&w| (w - 1.0).abs() > 1e-12);
    (q.collect(), weighted.then(|| weights.clone()))
}
