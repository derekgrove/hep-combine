//! The parser, Combine's interpolation, the gradient, a fit with a known answer (the Python reference's tests,
//! ported), and a small autoMCStats card read through its ROOT shapes file, against the Python reference's numbers
//! (`references/small_card_oracle.py` printed them).

use hep_combine::model::{h, Coefficients};
use hep_combine::{fit, Model};

const CARD: &str = "\
imax 2 number of bins
jmax 1
kmax *
---
bin          A     B
observation  12    30
---
bin          A     A     B     B
process      sig   bkg   sig   bkg
process      0     1     0     1
rate         2.0   10.0  1.0   25.0
---
lumi    lnN  1.025 1.025 1.025 1.025
jes     lnN  0.9/1.2  0.95/1.04  1.1  -
norm    rateParam B bkg 1 [0,5]
norm    param 1.0 0.2
";

fn card() -> hep_combine::Datacard {
    hep_combine::datacard::parse("card.txt", CARD).unwrap()
}

fn r0() -> Vec<(String, f64)> {
    vec![("r".to_string(), 0.0)]
}

fn close(a: f64, b: f64, rel: f64) -> bool {
    (a - b).abs() <= rel * b.abs()
}

#[test]
fn parse() {
    let card = card();
    assert_eq!(card.bins, ["A", "B"]);
    assert_eq!(card.observation, [12.0, 30.0]);
    assert_eq!(card.signals.iter().collect::<Vec<_>>(), ["sig"]);
    let jes = &card.lognormals[1];
    let cell = |b: &str, p: &str| {
        card.cells
            .iter()
            .position(|c| c.0 == b && c.1 == p)
            .unwrap()
    };
    assert_eq!(jes.effect(cell("A", "sig")), Some((0.9, 1.2)));
    let (down, up) = jes.effect(cell("B", "sig")).unwrap();
    assert!(close(down, 1.0 / 1.1, 1e-12) && up == 1.1);
    assert_eq!(jes.effect(cell("B", "bkg")), None);
    assert_eq!(card.rate_params[0].bounds, Some((0.0, 5.0)));
    assert_eq!(
        card.summary(),
        "card.txt\n  2 bins, 2 processes (1 signal), 4 (bin, process) cells\n  2 lnN nuisances (7 entries), 1 rateParams, 1 param constraints, autoMCStats: no"
    );
}

#[test]
fn unsupported_line_is_an_error() {
    let err = hep_combine::datacard::parse("bad.txt", &format!("{CARD}x  bogusDist  1.5 - - -\n"))
        .unwrap_err();
    assert_eq!(
        err.to_string(),
        "bad.txt:17: 'bogusDist' (x) is not supported yet"
    );
    let err = hep_combine::datacard::parse(
        "bad.txt",
        &format!("{CARD}y  rateParam A sig (@0*foo(2)) r\n"),
    )
    .unwrap_err();
    assert!(err.to_string().contains("foo"), "{err}");
    let err = hep_combine::datacard::parse("bad.txt", &format!("{CARD}z  rateParam C bkg 1\n"))
        .unwrap_err();
    assert!(
        err.to_string().contains("no such channel/process 'C/bkg'"),
        "{err}"
    );
}

#[test]
fn interpolation_matches_combine_endpoints() {
    // At theta = +-1 the factor is exactly kappa_up / kappa_down; h is C2 at the joins.
    assert_eq!((h(1.0), h(-1.0)), (1.0, -1.0));
    let eps = 1e-6;
    assert!(((h(1.0) - h(1.0 - eps)) / eps).abs() < 1e-5);
    // f is continuous at |theta| = 0.5, where the polynomial hands over to the straight lines.
    let (log_hi, log_lo) = (1.2f64.ln(), -0.9f64.ln());
    let k = |t: f64| {
        let c = Coefficients::at(t);
        0.5 * (log_hi + log_lo) * c.a + 0.5 * (log_hi - log_lo) * c.b + log_hi * c.c + log_lo * c.d
    };
    assert!((k(0.5 - 1e-12) - k(0.5)).abs() < 1e-11 && (k(-0.5 + 1e-12) - k(-0.5)).abs() < 1e-11);
}

#[test]
fn gradient_against_finite_differences() {
    let m = Model::new(&card(), None).unwrap();
    let p: Vec<f64> = m
        .initial
        .iter()
        .zip([0.3, -0.7, 0.2, 0.4])
        .map(|(a, b)| a + b)
        .collect();
    let (_, grad) = m.nll_and_grad(&p);
    for i in 0..p.len() {
        let (mut up, mut down) = (p.clone(), p.clone());
        up[i] += 1e-6;
        down[i] -= 1e-6;
        let numeric = (m.nll(&up) - m.nll(&down)) / 2e-6;
        assert!(
            (grad[i] - numeric).abs() < 1e-4,
            "{}: {} vs {numeric}",
            m.names[i],
            grad[i]
        );
    }
}

#[test]
fn factors_at_plus_minus_one() {
    let m = Model::new(&card(), None).unwrap();
    let mut p = m.initial.clone();
    p[1] = 1.0;
    assert!(close(m.cell_yields(&p)[0], 2.0 * 1.2, 1e-12));
    p[1] = -1.0;
    assert!(close(m.cell_yields(&p)[0], 2.0 * 0.9, 1e-12));
}

#[test]
fn fit_one_bin_known_answer() {
    // One bin, one free normalisation, no constraint: the best fit makes the expectation equal the count.
    let card = hep_combine::datacard::parse_with_options(
        "one.txt",
        "bin a\nobservation 37\nbin a\nprocess b\nprocess 1\nrate 20\nmu rateParam a b 1\n",
        hep_combine::datacard::ParseOptions {
            allow_no_signal: true,
            ..Default::default()
        },
    )
    .unwrap();
    let m = Model::new(&card, None).unwrap();
    let r = fit(&m, &r0(), None, &hep_combine::quiet).unwrap();
    assert!(r.converged, "{}", r.message);
    assert!(close(r.values[0], 37.0 / 20.0, 1e-6), "{}", r.values[0]);
    assert!(
        close(r.errors[0], 37f64.sqrt() / 20.0, 1e-4),
        "{}",
        r.errors[0]
    );
}

#[test]
fn fixing_an_unknown_parameter_is_an_error() {
    let m = Model::new(&card(), None).unwrap();
    assert_eq!(
        fit(&m, &[("x".into(), 0.0)], None, &hep_combine::quiet)
            .unwrap_err()
            .to_string(),
        "cannot fix x: no such parameter"
    );
}

// ---- a small autoMCStats card with its histograms in tests/vectors/shapes.root ----

const SMALL: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/vectors/mcstats.txt");

/// (params, NLL, gradient) from the Python reference.
const POINTS: [([f64; 4], f64, [f64; 4]); 4] = [
    (
        [0.0, 0.0, 1.0, 1.0],
        -16.543879797456004,
        [
            0.025927243219889987,
            -0.0588286442956529,
            0.14000000000000007,
            0.91,
        ],
    ),
    (
        [0.3, -0.7, 1.4, 0.5],
        -16.801032572081372,
        [
            0.3482000465215094,
            0.0914990050236476,
            0.9716045940582381,
            1.1835125427157043,
        ],
    ),
    (
        [-1.2, 0.8, 0.6, 2.0],
        -14.649247479417214,
        [
            -1.185853896284585,
            0.7473253297040725,
            -0.9761787600461677,
            0.5792976740547888,
        ],
    ),
    (
        [0.0, 2.5, 1.0, 0.0],
        -14.578031614044527,
        [
            -0.017345613985393384,
            2.4159553029757035,
            -0.702461674393948,
            1.0498556450795808,
        ],
    ),
];

#[test]
fn mc_errors_come_from_the_shapes_file() {
    let (card, m) = hep_combine::load(SMALL, "120", &hep_combine::quiet).unwrap();
    assert_eq!(card.auto_mc_stats.len(), 1);
    assert_eq!(m.bb, [true, true]);
    let expected = [0.25, 0.15, 0.3, 1.2];
    for (got, want) in m.rel_err.iter().zip(expected) {
        assert!(close(*got, want, 1e-7), "{got} vs {want}"); // TH1F contents are float32
    }
    let without = Model::new(&card, None).unwrap_err();
    assert!(without.to_string().contains("autoMCStats"));
}

/// Combine's `getShape` looks for (process, channel), then (*, channel), then (process, *), then (*, *). With a
/// rule for every process of A and a rule for bkg everywhere (which names B's histograms), bkg in A is A/bkg
/// (10.0 ± 1.5, as Combine takes it) and bkg in B is B/bkg (0.5 ± 0.6).
#[test]
fn a_channel_rule_comes_before_a_process_rule() {
    let dir = std::path::PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("precedence");
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::copy(
        concat!(env!("CARGO_MANIFEST_DIR"), "/tests/vectors/shapes.root"),
        dir.join("shapes.root"),
    )
    .unwrap();
    let rules = "shapes * A shapes.root A/$PROCESS\nshapes bkg * shapes.root B/$PROCESS\nshapes * * shapes.root $CHANNEL/$PROCESS\n";
    let text = std::fs::read_to_string(SMALL).unwrap().replace(
        "shapes * * shapes.root $CHANNEL/$PROCESS $CHANNEL/$PROCESS_$SYSTEMATIC\n",
        rules,
    );
    assert!(text.contains(rules));
    let path = dir.join("card.txt");
    std::fs::write(&path, text).unwrap();
    let (card, m) = hep_combine::load(path.to_str().unwrap(), "120", &hep_combine::quiet).unwrap();
    assert_eq!(
        hep_combine::shapes::rule(&card, "bkg", "A")
            .unwrap()
            .histogram,
        "A/$PROCESS"
    );
    assert_eq!(
        hep_combine::shapes::rule(&card, "bkg", "B")
            .unwrap()
            .histogram,
        "B/$PROCESS"
    );
    assert_eq!(
        hep_combine::shapes::rule(&card, "sig", "B")
            .unwrap()
            .histogram,
        "$CHANNEL/$PROCESS"
    );
    for (got, want) in m.rel_err.iter().zip([0.25, 0.15, 0.3, 1.2]) {
        assert!(close(*got, want, 1e-7), "{got} vs {want}");
    }
}

#[test]
fn small_card_nll_and_gradient_equal_python() {
    let (_, m) = hep_combine::load(SMALL, "120", &hep_combine::quiet).unwrap();
    assert_eq!(m.names, ["lumi", "jes", "norm", "r"]);
    let h = 1e-6;
    for (idx, (params, nll, grad)) in POINTS.iter().enumerate() {
        let (v, g) = m.nll_and_grad(params);
        assert!(close(v, *nll, 1e-12), "{params:?}: {v} vs {nll}");
        // Verify every analytic gradient component against central finite differences
        // (POINT[1] hits a pinned zero-count BB-lite bin where the old Python reference
        // dropped the exact -(x - g_obs)/T pull fixed by REV-STAT-01).
        for i in 0..4 {
            let mut p_plus = *params;
            let mut p_minus = *params;
            p_plus[i] += h;
            p_minus[i] -= h;
            let fd = (m.nll_and_grad(&p_plus).0 - m.nll_and_grad(&p_minus).0) / (2.0 * h);
            let scale = fd.abs().max(g[i].abs()).max(1.0);
            assert!(
                (g[i] - fd).abs() < 1e-7 * scale,
                "FD mismatch at {params:?} [{i}]: analytic {} vs fd {fd}",
                g[i]
            );
            if idx != 1 {
                assert!(
                    (g[i] - grad[i]).abs()
                        < 1e-12 * grad.iter().fold(0.0f64, |a, b| a.max(b.abs())),
                    "{params:?} {i}: {} vs {}",
                    g[i],
                    grad[i]
                );
            }
        }
    }
}

#[test]
fn small_card_fit_and_lint_equal_python() {
    let (_, m) = hep_combine::load(SMALL, "120", &hep_combine::quiet).unwrap();
    let r = fit(&m, &r0(), None, &hep_combine::quiet).unwrap();
    assert!(r.converged);
    assert!((r.nll - -17.483429045033958).abs() < 1e-9, "{}", r.nll);
    for (got, want) in r.values.iter().zip([
        -9.351727370328531e-11,
        0.10092459331083442,
        1.1795168284583064,
    ]) {
        assert!((got - want).abs() < 1e-6, "{got} vs {want}");
    }
    for (got, want) in
        r.errors
            .iter()
            .zip([1.0000000000023497, 0.9718600337467398, 0.3998775891046973])
    {
        assert!(close(*got, want, 1e-5), "{got} vs {want}");
    }
    assert_eq!(
        hep_combine::lint::lint(&m, 3.0, 5),
        [
            "1 lnN entries beyond x3: jes 1. Largest: jes on ('B', 'bkg'), kappa down/up 4/0.5, cell yield 0.5",
            "1 cells with MC error above their yield: bkg 1",
            "bin B observes 0; its MC error can reach 2.48 against a pre-fit yield of 1.5: the fit may pin its expectation at 0",
        ]
    );
}

#[test]
fn find_minima_lists_the_minima_best_first() {
    let (_, m) = hep_combine::load(SMALL, "120", &hep_combine::quiet).unwrap();
    let found = hep_combine::find_minima(&m, &r0(), 5, 1, 1.0, &hep_combine::quiet).unwrap();
    assert_eq!(found.iter().map(|f| f.starts).sum::<usize>(), 6);
    assert!(found.windows(2).all(|w| w[0].result.nll <= w[1].result.nll));
    assert!((found[0].result.nll - -17.483429045033958).abs() < 1e-6);
}

/// The analytic gradient against central differences, on a model with every input type.
#[test]
fn gradient_on_every_input_type() {
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/vectors/inputs");
    for name in [
        "counting",
        "rate_formula",
        "shape_plain",
        "shapeN",
        "shape_auto",
        "lowstat",
    ] {
        let path = dir.join(format!("{name}.txt"));
        if !path.exists() {
            continue;
        }
        let (_, m) = hep_combine::load(path.to_str().unwrap(), "120", &hep_combine::quiet).unwrap();
        let mut p = m.initial.clone();
        for (k, v) in p.iter_mut().enumerate() {
            *v += 0.11 + 0.017 * k as f64; // off every kink of the interpolation
        }
        let (_, g) = m.nll_and_grad(&p);
        for k in 0..p.len() {
            let h = 1e-6;
            let (mut u, mut d) = (p.clone(), p.clone());
            u[k] += h;
            d[k] -= h;
            let fd = (m.nll(&u) - m.nll(&d)) / (2.0 * h);
            assert!(
                (fd - g[k]).abs() < 2e-5 * (1.0 + fd.abs()),
                "{name} {}: analytic {} numeric {fd}",
                m.names[k],
                g[k]
            );
        }
    }
}
