//! Regression tests for cardfit's core, on the synthetic histograms of tests/vectors/validate/hists.root
//! (written by tests/vectors/validate/make_validate_fixture.C).

use std::path::PathBuf;

/// Write `text` as `<tmp>/core/<name>/card.txt` next to a copy of hists.root.
fn card(name: &str, text: &str) -> String {
    let dir = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("core").join(name);
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::copy(format!("{}/tests/vectors/validate/hists.root", env!("CARGO_MANIFEST_DIR")), dir.join("hists.root")).unwrap();
    let path = dir.join("card.txt");
    std::fs::write(&path, text).unwrap();
    path.to_string_lossy().into_owned()
}

/// Combine's `getShape` tries (process, channel), then (*, channel), then (process, *), then (*, *): with both
/// `shapes * sr` and `shapes bkg *`, bkg in sr comes from the first. sr/bkg is 6, 4, 0; sr/qcd (the other rule's
/// histogram) is 1, 1, 0.
#[test]
fn shapes_rule_precedence_is_combines() {
    let p = card(
        "precedence",
        "imax 1\njmax 1\nkmax *\nshapes * sr hists.root sr/$PROCESS\nshapes bkg * hists.root sr/qcd\nbin sr\nobservation -1\nbin sr sr\nprocess sig bkg\nprocess 0 1\nrate -1 -1\n",
    );
    let (_, m) = cardfit::load(&p, "120", &cardfit::quiet).unwrap();
    let b = m.bin_yields(&m.nominal(1.0), false);
    assert!((b[0] - 6.0).abs() < 1e-6 && (b[1] - 4.0).abs() < 1e-6, "{b:?}");
}
