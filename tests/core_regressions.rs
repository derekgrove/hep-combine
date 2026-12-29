//! Regression tests for hep-combine's core, on the synthetic histograms of tests/vectors/validate/hists.root
//! (written by tests/vectors/validate/make_validate_fixture.C).

use std::path::PathBuf;

/// Write `text` as `<tmp>/core/<name>/card.txt` next to a copy of hists.root.
fn card(name: &str, text: &str) -> String {
    let dir = PathBuf::from(env!("CARGO_TARGET_TMPDIR"))
        .join("core")
        .join(name);
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::copy(
        format!(
            "{}/tests/vectors/validate/hists.root",
            env!("CARGO_MANIFEST_DIR")
        ),
        dir.join("hists.root"),
    )
    .unwrap();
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
    let (_, m) = hep_combine::load(&p, "120", &hep_combine::quiet).unwrap();
    let b = m.bin_yields(&m.nominal(1.0), false);
    assert!(
        (b[0] - 6.0).abs() < 1e-6 && (b[1] - 4.0).abs() < 1e-6,
        "{b:?}"
    );
}

/// `ch autoMCStats` names the card's channel; a multi-bin template's bins are `ch__b1`, `ch__b2`, ... inside the model,
/// and the pattern must apply to them as `*` does: the same parameters, the same NLL at the nominal point.
#[test]
fn auto_mc_stats_by_channel_name() {
    let text = |pattern: &str| {
        format!("imax 1\njmax 1\nkmax *\nshapes * * hists.root $CHANNEL/$PROCESS\nbin sr\nobservation -1\nbin sr sr\nprocess sig bkg\nprocess 0 1\nrate -1 -1\nlumi lnN 1.025 1.025\n{pattern} autoMCStats 200\n")
    };
    let (_, named) =
        hep_combine::load(&card("auto_named", &text("sr")), "120", &hep_combine::quiet).unwrap();
    let (_, star) =
        hep_combine::load(&card("auto_star", &text("*")), "120", &hep_combine::quiet).unwrap();
    // bin 1 (6 +- 0.5, 144 effective events) is below 200: per-process parameters; bin 2 (256) is above it
    assert!(
        named.names.iter().any(|n| n.starts_with("prop_binsr_bin0")),
        "{:?}",
        named.names
    );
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
        "imax 1\njmax 1\nkmax *\nshapes * * hists.root $CHANNEL/$PROCESS\nshapes bkg * hists.root ok/bkg\nshapes data_obs * hists.root odd/short\nbin odd\nobservation -1\nbin odd odd\nprocess sig bkg\nprocess 0 1\nrate -1 -1\n",
    );
    let e = hep_combine::load(&p, "120", &hep_combine::quiet).unwrap_err();
    assert!(
        e.to_string().contains("channel odd")
            && e.to_string().contains("2 bins")
            && e.to_string().contains("3"),
        "{e}"
    );
}

/// The toy errors of FitDiagnostics do not depend on the threads: the draws are seeded one by one and added up in a
/// fixed order, so one thread, three and eight give the same bits (2000 draws on a card with shapes and autoMCStats;
/// 130 draws too, a number that is not a whole number of runs).
#[test]
fn toy_errors_are_the_same_on_any_number_of_threads() {
    let path = format!(
        "{}/tests/vectors/inputs/shape_auto.txt",
        env!("CARGO_MANIFEST_DIR")
    );
    let (_, m) = hep_combine::load(&path, "120", &hep_combine::quiet).unwrap();
    for toys in [2000, 130] {
        let on = |threads: usize| {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap();
            pool.install(|| {
                hep_combine::diagnostics::fit_diagnostics_with(
                    &m,
                    toys,
                    123456,
                    false,
                    false,
                    &hep_combine::quiet,
                )
                .unwrap()
            })
        };
        let one = on(1);
        for threads in [3, 8] {
            let many = on(threads);
            assert_eq!(
                one.prefit, many.prefit,
                "{toys} toys, {threads} threads: prefit"
            );
            assert_eq!(
                one.fit_b.yields, many.fit_b.yields,
                "{toys} toys, {threads} threads: fit_b"
            );
            assert_eq!(
                one.fit_s.as_ref().unwrap().yields,
                many.fit_s.as_ref().unwrap().yields,
                "{toys} toys, {threads} threads: fit_s"
            );
        }
        assert!(one.fit_b.yields.bins.iter().all(|b| b.total[1] > 0.0));
    }
}

/// `Rng::gamma` has the moments of a gamma density of scale 1: mean and variance the shape, third central moment
/// twice the shape. 400,000 draws of each shape, from below 1 to the size of a control region.
#[test]
fn gamma_draws_have_the_moments_of_a_gamma() {
    for shape in [0.5, 1.0, 2.0, 8.0, 41.0] {
        let mut rng = hep_combine::fit::Rng::new(20261126);
        let n = 400_000;
        let draws: Vec<f64> = (0..n).map(|_| rng.gamma(shape)).collect();
        assert!(draws.iter().all(|&x| x > 0.0 && x.is_finite()));
        let mean = draws.iter().sum::<f64>() / n as f64;
        let central = |k: i32| draws.iter().map(|x| (x - mean).powi(k)).sum::<f64>() / n as f64;
        assert!(
            (mean / shape - 1.0).abs() < 0.01,
            "shape {shape}: mean {mean}"
        );
        assert!(
            (central(2) / shape - 1.0).abs() < 0.02,
            "shape {shape}: variance {}",
            central(2)
        );
        assert!(
            (central(3) / (2.0 * shape) - 1.0).abs() < 0.1,
            "shape {shape}: third moment {}",
            central(3)
        );
    }
}

/// Pre-fit toys draw a Poisson-constrained parameter as Combine's sampler does (`FitDiagnostics::ToySampler`), from
/// the gamma density its constraint gives: shape n + 1 for n effective events. The yield v it scales then has an
/// RMS about its nominal value of v sqrt(n + 2) / n, not the v / sqrt(n) of a normal draw. On the low-statistics
/// histograms with no other nuisance, bkg has n = 7, 4, 1 and other n = 3, 2: errors of 2.571, 1.837, 1.732, 1.491
/// and 0.900. 20,000 draws give each to about 1%; a normal draw is 12% to 49% short of them.
#[test]
fn prefit_toys_draw_poisson_parameters_from_their_gamma() {
    let dir = PathBuf::from(env!("CARGO_TARGET_TMPDIR"))
        .join("core")
        .join("prefit_gamma");
    std::fs::create_dir_all(&dir).unwrap();
    let shapes = format!(
        "{}/tests/vectors/inputs/shapes.root",
        env!("CARGO_MANIFEST_DIR")
    );
    let path = dir.join("card.txt");
    let text = format!(
        "imax 1\njmax 2\nkmax *\nshapes * * {shapes} $CHANNEL/$PROCESS\nbin C\nobservation -1\nbin C C C\nprocess sig bkg other\nprocess 0 1 2\nrate 2.8 10.4 3.25\n* autoMCStats 10\n"
    );
    std::fs::write(&path, text).unwrap();
    let (_, m) = hep_combine::load(path.to_str().unwrap(), "120", &hep_combine::quiet).unwrap();
    let prefit = hep_combine::diagnostics::fit_diagnostics_with(
        &m,
        20_000,
        123456,
        true,
        false,
        &hep_combine::quiet,
    )
    .unwrap()
    .prefit;
    let mut checked = Vec::new();
    for s in &m.cell_stats {
        let Some(n) = s.poisson else { continue };
        let [v, e] = prefit.cells[s.cell];
        let want = v * (n + 2.0).sqrt() / n;
        assert!(
            (e / want - 1.0).abs() < 0.03,
            "cell {:?} with n = {n}: error {e}, expected {want}",
            m.cells[s.cell]
        );
        assert!(
            e > 1.1 * v / n.sqrt(),
            "cell {:?}: {e} is what a normal draw gives",
            m.cells[s.cell]
        );
        checked.push(n);
    }
    checked.sort_by(f64::total_cmp);
    assert_eq!(checked, [1.0, 2.0, 3.0, 4.0, 7.0]);
    // a parameter with a Gaussian constraint is drawn as before: the last bin of bkg (0.4 +- 0.5) keeps its error
    let gaussian = m
        .cell_stats
        .iter()
        .find(|s| s.poisson.is_none() && m.cells[s.cell].1 == "bkg")
        .unwrap();
    let [_, e] = prefit.cells[gaussian.cell];
    assert!((e / 0.5 - 1.0).abs() < 0.03, "{e}");
}
