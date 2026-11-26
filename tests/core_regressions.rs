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

/// `ch autoMCStats` names the card's channel; a multi-bin template's bins are `ch__b1`, `ch__b2`, ... inside the model,
/// and the pattern must apply to them as `*` does: the same parameters, the same NLL at the nominal point.
#[test]
fn auto_mc_stats_by_channel_name() {
    let text = |pattern: &str| format!("imax 1\njmax 1\nkmax *\nshapes * * hists.root $CHANNEL/$PROCESS\nbin sr\nobservation -1\nbin sr sr\nprocess sig bkg\nprocess 0 1\nrate -1 -1\nlumi lnN 1.025 1.025\n{pattern} autoMCStats 200\n");
    let (_, named) = cardfit::load(&card("auto_named", &text("sr")), "120", &cardfit::quiet).unwrap();
    let (_, star) = cardfit::load(&card("auto_star", &text("*")), "120", &cardfit::quiet).unwrap();
    // bin 1 (6 +- 0.5, 144 effective events) is below 200: per-process parameters; bin 2 (256) is above it
    assert!(named.names.iter().any(|n| n.starts_with("prop_binsr_bin0")), "{:?}", named.names);
    assert_eq!(named.names, star.names);
    assert_eq!(named.bb, star.bb);
    assert!(named.bb.iter().any(|&b| b));
    let (p, q) = (named.nominal(1.0), star.nominal(1.0));
    assert_eq!(named.nll_and_grad(&p).0, star.nll_and_grad(&q).0);
}

/// data_obs with fewer bins than the channel's templates is an error naming both counts, not an index panic.
/// odd/short has 2 bins; odd/sig has 3.
#[test]
fn data_obs_bin_count() {
    let p = card(
        "data_bins",
        "imax 1\njmax 0\nkmax *\nshapes * * hists.root $CHANNEL/$PROCESS\nshapes data_obs * hists.root odd/short\nbin odd\nobservation -1\nbin odd\nprocess sig\nprocess 0\nrate -1\n",
    );
    let e = cardfit::load(&p, "120", &cardfit::quiet).unwrap_err();
    assert!(e.contains("channel odd") && e.contains("2 bins") && e.contains("3"), "{e}");
}

/// The toy errors of FitDiagnostics do not depend on the threads: the draws are seeded one by one and added up in a
/// fixed order, so one thread, three and eight give the same bits (2000 draws on a card with shapes and autoMCStats;
/// 130 draws too, a number that is not a whole number of runs).
#[test]
fn toy_errors_are_the_same_on_any_number_of_threads() {
    let path = format!("{}/tests/vectors/inputs/shape_auto.txt", env!("CARGO_MANIFEST_DIR"));
    let (_, m) = cardfit::load(&path, "120", &cardfit::quiet).unwrap();
    for toys in [2000, 130] {
        let on = |threads: usize| {
            let pool = rayon::ThreadPoolBuilder::new().num_threads(threads).build().unwrap();
            pool.install(|| cardfit::diagnostics::fit_diagnostics_with(&m, toys, 123456, false, false, &cardfit::quiet).unwrap())
        };
        let one = on(1);
        for threads in [3, 8] {
            let many = on(threads);
            assert_eq!(one.prefit, many.prefit, "{toys} toys, {threads} threads: prefit");
            assert_eq!(one.fit_b.yields, many.fit_b.yields, "{toys} toys, {threads} threads: fit_b");
            assert_eq!(one.fit_s.as_ref().unwrap().yields, many.fit_s.as_ref().unwrap().yields, "{toys} toys, {threads} threads: fit_s");
        }
        assert!(one.fit_b.yields.bins.iter().all(|b| b.total[1] > 0.0));
    }
}
