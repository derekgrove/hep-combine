//! Cards that are wrong, cut short or at the edge of what is allowed; edits that undo each other; combinations and
//! pruning of unusual cards.

use hep_combine::cards::tools::{
    apply_rebin_map, auto_rebin_histogram, prune_uncertainties, AutoRebinOptions, MergeDirection,
    PruneOptions,
};
use hep_combine::cards::{combine_datacards, format_datacard, CombineCardsOptions};
use hep_combine::datacard::{parse, parse_raw, Datacard};
use hep_combine::validate::validate;
use hep_combine::Model;

const CARD: &str = "\
imax 1
jmax 1
kmax *
---
bin a
observation 10
---
bin a a
process s b
process 0 1
rate 3 9
---
lumi lnN 1.02 1.02
";

/// `CARD` with one piece of text replaced.
fn with(old: &str, new: &str) -> String {
    assert!(CARD.contains(old), "the card has no {old:?}");
    CARD.replace(old, new)
}

/// `CARD` with more lines at the end.
fn and(lines: &str) -> String {
    format!("{CARD}{lines}\n")
}

fn model_of(text: &str) -> Result<Model, String> {
    let card = parse("hostile.txt", text).map_err(|e| e.to_string())?;
    Model::new(&card, None).map_err(|e| e.to_string())
}

fn refusal(text: &str) -> String {
    match model_of(text) {
        Err(e) => e,
        Ok(_) => panic!("accepted:\n{text}"),
    }
}

fn nll(card: &Datacard) -> f64 {
    let model = Model::new(card, None).unwrap();
    // Away from the starting point, so that every nuisance parameter matters.
    let x: Vec<f64> = model
        .initial
        .iter()
        .enumerate()
        .map(|(i, x0)| x0 + 0.1 * (i % 5) as f64)
        .collect();
    model.nll_and_grad(&x).0
}

fn assert_same_nll(a: &Datacard, b: &Datacard, what: &str) {
    let (a, b) = (nll(a), nll(b));
    assert!(a.is_finite(), "{what}: {a}");
    assert!((a - b).abs() <= 1e-10, "{what}: {a} and {b}");
}

#[test]
fn counts_that_disagree_with_the_card_are_refused() {
    for (text, message) in [
        (with("imax 1", "imax 2"), "imax 2, but datacard has 1 bin"),
        (with("imax 1", "imax 0"), "imax 0, but datacard has 1 bin"),
        (with("imax 1", "imax -1"), "non-negative integer"),
        (with("imax 1", "imax nan"), "non-negative integer"),
        (with("imax 1", "imax 1.0"), "non-negative integer"),
        (
            with("imax 1", "imax 99999999999999999999"),
            "non-negative integer",
        ),
        (
            with("imax 1", "imax 1\nimax 2"),
            "imax 2, but datacard has 1 bin",
        ),
        (
            with("jmax 1", "jmax 0"),
            "expects 1 process(es), but datacard has 2",
        ),
        (
            with("jmax 1", "jmax 7"),
            "expects 8 process(es), but datacard has 2",
        ),
        (
            with("kmax *", "kmax 0"),
            "kmax 0, but datacard has 1 systematic",
        ),
        (
            with("kmax *", "kmax 2"),
            "kmax 2, but datacard has 1 systematic",
        ),
    ] {
        let error = refusal(&text);
        assert!(error.contains(message), "{error:?} lacks {message:?}");
        assert!(error.contains("hostile.txt:"), "{error:?} names no line");
    }
    // Without the counts there is nothing to disagree with.
    let counted = parse("a.txt", CARD).unwrap();
    let uncounted = parse("a.txt", &with("imax 1\njmax 1\nkmax *\n", "")).unwrap();
    assert_same_nll(&counted, &uncounted, "no counts");
}

#[test]
fn names_that_are_used_twice_are_refused() {
    let two_channels =
        with("imax 1", "imax 2").replace("bin a\nobservation 10", "bin a a\nobservation 10 11");
    assert!(refusal(&two_channels).contains(":5: channel 'a' appears twice in the bin line"));

    let twice = with("bin a a", "bin a a a")
        .replace("process s b", "process s b b")
        .replace("process 0 1", "process 0 1 1")
        .replace("rate 3 9", "rate 3 9 9")
        .replace("1.02 1.02", "1.02 1.02 1.02");
    assert!(refusal(&twice).contains("pair appears twice"));

    let both_kinds = "\
imax 2
jmax 1
kmax 0
bin a c
observation 1 1
bin a a c c
process s b s b
process 0 1 1 0
rate 1 1 1 1
";
    assert!(refusal(both_kinds).contains("both signal (id <= 0) and background"));

    for line in ["lumi lnN 1.05 1.05", "lumi gmN 3 - 3"] {
        assert!(refusal(&and(line)).contains("two parameters of the model have this name"));
    }
    assert!(refusal(&and("r rateParam a b 1")).contains("one name is one variable"));
}

#[test]
fn numbers_outside_their_domain_are_refused_with_the_line() {
    let changes = [
        ("rate 3 9", "rate nan 9", ":11: expected a number"),
        ("rate 3 9", "rate inf 9", ":11: expected a number"),
        ("rate 3 9", "rate 1e400 9", ":11: expected a number"),
        ("rate 3 9", "rate 3 x", ":11: expected a number"),
        ("observation 10", "observation nan", ":6: expected a number"),
        (
            "observation 10",
            "observation -3",
            ":6: observation for bin 'a' cannot be negative",
        ),
        (
            "1.02 1.02",
            "-1.02 1.02",
            ":13: (lumi, a, s): lnN kappa must be > 0",
        ),
        (
            "1.02 1.02",
            "0/1.1 1.02",
            ":13: (lumi, a, s): lnN kappas must be > 0",
        ),
        (
            "1.02 1.02",
            "nan 1.02",
            ":13: (lumi, a, s): expected a number",
        ),
        (
            "1.02 1.02",
            "inf 1.02",
            ":13: (lumi, a, s): expected a number",
        ),
        (
            "1.02 1.02",
            "0.9/1/1.1 1.02",
            ":13: (lumi, a, s): expected a number",
        ),
    ];
    for (old, new, message) in changes {
        let error = refusal(&with(old, new));
        assert!(error.contains(message), "{new:?}: {error:?}");
    }
    for (line, message) in [
        ("g gmN -3 - 1", "whole number, 0 or more"),
        ("g gmN 2.5 - 3.6", "whole number, 0 or more"),
        ("g gmN 4 - 9", "alpha x N = 36 but the rate is 9"),
        ("g gmN 0 - 1", "alpha x N = 0 but the rate is 9"),
        ("x param 0 0", "sigma above 0"),
        ("x param 0 -1", "sigma above 0"),
        ("x param nan 1", "expected a number"),
        ("x rateParam a b nan", "expected a number"),
        ("x rateParam a b 1 [2,0]", "range should be [min,max]"),
        ("x rateParam a b 5 [0,2]", "outside its range"),
    ] {
        let error = refusal(&and(line));
        assert!(error.contains(message), "{line:?}: {error:?}");
        assert!(error.contains("hostile.txt:14"), "{line:?}: {error:?}");
    }
}

#[test]
fn tables_with_missing_or_extra_columns_are_refused() {
    for (old, new) in [
        ("rate 3 9", "rate 3"),
        ("rate 3 9", "rate 3 9 1"),
        ("rate 3 9\n", ""),
        ("process s b", "process s"),
        ("observation 10", "observation"),
        ("observation 10", "observation 10 11"),
        ("1.02 1.02", "1.02"),
        ("1.02 1.02", "1.02 1.02 1.02"),
    ] {
        refusal(&with(old, new));
    }
    // A card cut off at any byte is refused, or is a card in itself: never a panic.
    for end in 0..CARD.len() {
        let _ = model_of(&CARD[..end]);
    }
}

#[test]
fn formulas_that_cannot_be_evaluated_are_refused() {
    for (lines, message) in [
        // Each needs the other first.
        (
            "x rateParam a b (@0+1) y\ny rateParam a b (@0+1) x",
            "not a parameter",
        ),
        ("x rateParam a b (@0+1) x", "x is not a parameter"),
        ("x rateParam a b (@0+1) nope", "nope is not a parameter"),
        (
            "q rateParam a b 1\nx rateParam a b (@0+@1) q",
            "only 1 argument",
        ),
    ] {
        let error = refusal(&and(lines));
        assert!(error.contains(message), "{lines:?}: {error:?}");
    }
    refusal(&and("q rateParam a b 1\nx rateParam a b (@0+ q"));

    // A formula of a parameter that is defined later in the card is fine.
    let card = and("x rateParam a b (2*@0) y\ny rateParam a s 0.5 [0,4]");
    let model = model_of(&card).unwrap();
    assert!(model.nll_and_grad(&model.initial).0.is_finite());
}

#[test]
fn unusual_but_valid_cards_describe_the_same_model() {
    let card = parse("a.txt", CARD).unwrap();
    for (what, text) in [
        ("Windows line ends", CARD.replace('\n', "\r\n")),
        ("tabs", CARD.replace(' ', "\t")),
        ("no newline at the end", CARD.trim_end().to_string()),
        ("a comment on every line", CARD.replace('\n', " # x\n")),
        (
            "process lines before the bin line",
            with(
                "bin a a\nprocess s b\nprocess 0 1",
                "process s b\nprocess 0 1\nbin a a",
            ),
        ),
        (
            "a second minus sign",
            with("1.02 1.02", "1.02 0.98039215686274509804/1.02"),
        ),
    ] {
        assert_same_nll(&card, &parse("b.txt", &text).unwrap(), what);
    }
    // Entries of 0, 1, or `-` represent a no-op systematic.
    let free = parse("a.txt", &with("1.02 1.02", "1.02 -")).unwrap();
    for none in ["0", "1", "1.0", "--"] {
        let text = with("1.02 1.02", &format!("1.02 {none}"));
        assert_same_nll(&free, &parse("b.txt", &text).unwrap(), none);
    }
}

#[test]
fn the_validator_reports_what_the_parser_refuses() {
    let dir = std::path::Path::new(env!("CARGO_TARGET_TMPDIR")).join("hostile_cards");
    std::fs::create_dir_all(&dir).unwrap();
    for (i, (old, new)) in [
        ("imax 1", "imax 2"),
        ("jmax 1", "jmax 7"),
        ("kmax *", "kmax 9"),
        ("rate 3 9", "rate nan 9"),
        ("rate 3 9", "rate 3"),
        ("observation 10", "observation 10 11"),
        ("1.02 1.02", "-1.02 1.02"),
        ("1.02 1.02", "1.02"),
        ("process 0 1", "process 1 2"),
        ("process s b", "process s s"),
    ]
    .into_iter()
    .enumerate()
    {
        let text = with(old, new);
        refusal(&text);
        let path = dir.join(format!("card{i}.txt"));
        std::fs::write(&path, &text).unwrap();
        let report = validate(path.to_str().unwrap(), &Default::default());
        assert!(report.has_errors(), "no error for {new:?}");
    }
}

const EDITED: &str = "\
imax 2
jmax 2
kmax *
---
bin sr cr
observation 12 40
---
bin sr sr sr cr cr
process s b t b t
process 0 1 2 1 2
rate 4 8 2 39 5
---
lumi lnN 1.02 1.02 1.03 1.02 -
jec lnN 0.9/1.2 1.05 - 1.1 0.95
flat lnU 1.3 - - - 1.5
ctl gmN 4 - 2 - - -
eff group = lumi jec
";

fn edited(edits: &[&str]) -> Result<Datacard, String> {
    let lines: String = edits
        .iter()
        .map(|e| format!("nuisance edit {e}\n"))
        .collect();
    parse("edited.txt", &format!("{EDITED}{lines}")).map_err(|e| e.to_string())
}

#[test]
fn edits_that_undo_each_other_leave_the_likelihood_alone() {
    let original = edited(&[]).unwrap();
    for edits in [
        &["rename lumi x", "rename x lumi"][..],
        &["rename b sr lumi x", "rename b sr x lumi"],
        &["flip * * jec", "flip * * jec"],
        &["flip * cr jec p2n", "flip b cr jec n2p"],
        &["changepdf lumi lnU", "changepdf lumi lnN"],
        &["drop b sr lumi", "add b sr lumi lnN 1.02"],
        &[
            "add b sr lumi lnN 1.5 overwrite",
            "add b sr lumi lnN 1.02 overwrite",
        ],
        &["add * * nothing lnN 1.0", "drop * * noth.* ifexists"],
        &["drop z zz lumi ifexists"],
        &["add t sr ctl gmN 4 0.5", "drop t sr ctl"],
    ] {
        let card = edited(edits).unwrap_or_else(|e| panic!("{edits:?}: {e}"));
        assert_same_nll(&original, &card, &format!("{edits:?}"));
    }
}

#[test]
fn split_and_merge_conserve_the_size_of_an_effect() {
    let effect = |card: &Datacard, name: &str, cell: usize| {
        let row = card.lognormals.iter().find(|row| row.name == name).unwrap();
        *row.effects.iter().find(|e| e.cell == cell).unwrap()
    };
    for fraction in ["1e-9", "0.3", "0.7071067811865476", "0.999999999"] {
        let split = edited(&[&format!("split * * jec one two {fraction}")]).unwrap();
        let merged = edited(&[
            &format!("split * * jec one two {fraction}"),
            "merge * * one two",
        ])
        .unwrap();
        assert!(!split.lognormals.iter().any(|row| row.name == "jec"));
        for cell in [0, 1, 3, 4] {
            let whole = effect(&edited(&[]).unwrap(), "jec", cell);
            let (one, two) = (effect(&split, "one", cell), effect(&split, "two", cell));
            let size = one.kappa_up.ln().hypot(two.kappa_up.ln());
            assert!(
                (size - whole.kappa_up.ln().abs()).abs() < 1e-12,
                "{fraction} {cell}"
            );
            let back = effect(&merged, "one", cell);
            assert!((back.kappa_up / whole.kappa_up - 1.0).abs() < 1e-12);
            assert!((back.kappa_down / whole.kappa_down - 1.0).abs() < 1e-12);
        }
        // Both parts stay in the group of the original.
        let (_, members) = &split.groups[0];
        assert_eq!(members, &["lumi", "one", "two"]);
    }
}

#[test]
fn invalid_nuisance_edits_are_rejected() {
    for (edit, message) in [
        ("explode s sr lumi", "unknown nuisance edit command"),
        ("drop ( * lumi", "invalid regex"),
        ("drop s zz lumi", "found nothing"),
        ("add s sr lumi lnN 1.1", "neither 'addq' nor 'overwrite'"),
        ("add s sr lumi lnN 0.5 addq", "opposite directions"),
        ("add s sr lumi lnU 1.1", "already exists as 'lnN'"),
        ("add s sr lumi gmN 4 1", "different pdf"),
        ("add s sr new gmN 1", "requires count N"),
        ("add s sr new gmN -2 1", "N must be >= 0"),
        ("add s sr new lnN -1", "must be > 0"),
        ("add s sr ctl gmN 5 0.8", "conflicts with existing N=4"),
        ("rename ctl x", "not supported for rename"),
        ("rename nope x", "no nuisance parameter found"),
        ("rename lumi flat", "lnN vs lnU"),
        ("rename s zz lumi x", "no channel matching"),
        (
            "rename s * lumi x",
            "no process matching 's' in channel 'cr'",
        ),
        ("merge * * lumi ctl", "not implemented for gmN"),
        ("merge * * lumi flat", "different pdf"),
        ("split * * lumi a b 1.5", "fraction in (0, 1)"),
        ("split * * lumi a b nan", "fraction in (0, 1)"),
        ("changepdf lumi gmN", "unsupported target pdf"),
        ("freeze nope", "found nothing"),
        ("flip * * lumi sideways", "unknown option"),
        ("split * * lumi a", "requires"),
    ] {
        let error = edited(&[edit]).expect_err(edit);
        assert!(error.contains(message), "{edit:?}: {error:?}");
    }
}

fn combined(a: &str, b: &str, opts: &CombineCardsOptions) -> Result<Datacard, String> {
    let read = |name: &str, text: &str| (Some(name.to_string()), parse_raw(name, text).unwrap());
    combine_datacards(&[read("x", a), read("y", b)], opts)
}

#[test]
fn a_combination_has_the_likelihood_of_its_cards_together() {
    // Without common nuisance parameters the two likelihoods add up.
    let other = EDITED
        .replace("lumi", "lumi2")
        .replace("jec", "jec2")
        .replace("flat", "flat2")
        .replace("ctl", "ctl2");
    let both = combined(EDITED, &other, &CombineCardsOptions::default()).unwrap();
    let at = |card: &Datacard, r: f64, theta: f64| {
        let model = Model::new(card, None).unwrap();
        let mut x = model.initial.clone();
        for (value, name) in x.iter_mut().zip(&model.names) {
            if name == "r" {
                *value = r;
            } else if !name.starts_with("ctl") {
                *value += theta;
            }
        }
        let nll = |x: &[f64]| model.nll_and_grad(x).0;
        nll(&x) - nll(&model.initial)
    };
    let one = parse("one.txt", EDITED).unwrap();
    for (r, theta) in [(0.0, 0.0), (0.3, 0.7), (2.0, -1.3), (5.0, 0.2)] {
        let (single, pair) = (at(&one, r, theta), at(&both, r, theta));
        assert!((2.0 * single - pair).abs() < 1e-9, "r={r}: {single} {pair}");
    }

    // Written out and read again it is the same card.
    let again = parse("again.txt", &format_datacard(&both)).unwrap();
    assert_same_nll(&both, &again, "written and read");
}

#[test]
fn cards_that_disagree_cannot_be_combined() {
    let default = CombineCardsOptions::default();
    for (line_a, line_b, message) in [
        ("p param 0 1", "p param 0.1 1", "conflicting param"),
        ("p param 0 1", "p param 0 1 [-1,1]", "conflicting param"),
        ("e extArg 1", "e extArg 2", "conflicting extArg"),
        ("e extArg 1", "e extArg 1 [const]", "conflicting extArg"),
        (
            "c constr @0-1 r 0.1",
            "c constr @0-1 r 0.2",
            "conflicting constr",
        ),
        ("g gmN 3 - 3", "g gmN 9 - 1", "conflicting with N=3"),
        ("g gmN 3 - 3", "g lnN 1.1 -", "conflicting with 'gmN'"),
        ("u lnU 1.1 1.1", "u lnN 1.1 1.1", "conflicting with 'lnU'"),
        ("d discrete", "d discrete", "cannot correlate discrete"),
    ] {
        let error = combined(&and(line_a), &and(line_b), &default).expect_err(line_b);
        assert!(error.contains(message), "{line_b:?}: {error:?}");
    }
    let swapped = with("process 0 1", "process 1 0");
    let error = combined(CARD, &swapped, &default).unwrap_err();
    assert!(
        error.contains("is signal in channel 'y' and background in channel 'x'"),
        "{error}"
    );

    let filter = |xc: &str, ic: &str| CombineCardsOptions {
        xc: vec![xc.to_string()],
        ic: vec![ic.to_string()],
        ..Default::default()
    };
    assert!(combined(CARD, CARD, &filter(".*", ""))
        .unwrap_err()
        .contains("no channels"));
    assert!(combined(CARD, CARD, &filter("(", ""))
        .unwrap_err()
        .contains("invalid --xc regex"));
    assert_eq!(combined(CARD, CARD, &filter("x", "")).unwrap().bins, ["y"]);
    assert_eq!(combined(CARD, CARD, &filter("", "x")).unwrap().bins, ["x"]);
}

#[test]
fn pruning_everything_leaves_a_card_that_still_works() {
    let card = parse("a.txt", EDITED).unwrap();
    let all = PruneOptions::default()
        .with_min_lnn_effect(f64::MAX)
        .with_prune_flat_lnu(true)
        .with_drop_zero_rate_backgrounds(true)
        .with_min_rate(1e9);
    let (pruned, report) = prune_uncertainties(&card, &all);
    assert!(pruned.lognormals.is_empty());
    assert_eq!(report.dropped_entries.len(), 7);
    // The signal, the cell with a `gmN` and one cell per channel are never dropped.
    let cells: Vec<&str> = pruned.cells.iter().map(|(_, p)| p.as_str()).collect();
    assert_eq!(cells, ["s", "b", "t"]);
    assert_eq!(pruned.gammas[0].alphas, [(1, 2.0)]);
    assert!(pruned.groups.is_empty());
    assert!(nll(&pruned).is_finite());
    let again = parse("again.txt", &format_datacard(&pruned)).unwrap();
    assert_same_nll(&pruned, &again, "pruned card");

    // Thresholds that mean nothing prune nothing.
    for threshold in [0.0, -1.0, f64::NAN, f64::INFINITY] {
        let opts = PruneOptions::default().with_min_lnn_effect(threshold);
        let (same, report) = prune_uncertainties(&card, &opts);
        assert_eq!(same, card, "threshold {threshold}");
        assert!(report.dropped_entries.is_empty());
    }
}

#[test]
fn rebinning_conserves_the_content_of_any_histogram() {
    let edges: Vec<f64> = (0..=6).map(f64::from).collect();
    let empty = [0.0; 6];
    let spiky = [0.0, 1e12, 0.0, 1e-12, -3.0, 5.0];
    for direction in [
        MergeDirection::HighToLow,
        MergeDirection::LowToHigh,
        MergeDirection::LowestContentFirst,
    ] {
        let opts = AutoRebinOptions::default().with_direction(direction);
        // Nothing can pass, so everything ends up in one bin.
        let one = auto_rebin_histogram(&edges, &empty, &empty, &opts).unwrap();
        assert_eq!((one.n_bins(), &one.edges[..]), (1, &[0.0, 6.0][..]));
        let at_least_4 = opts.with_min_bins(4);
        let four = auto_rebin_histogram(&edges, &empty, &empty, &at_least_4).unwrap();
        assert_eq!(four.n_bins(), 4);

        let h = auto_rebin_histogram(&edges, &spiky, &[1.0; 6], &opts).unwrap();
        assert!(h.all_pass(&opts), "{direction:?}: {h:?}");
        assert!((h.total_count() / spiky.iter().sum::<f64>() - 1.0).abs() < 1e-12);
        assert_eq!(h.total_sumw2(), 6.0);
        let again = apply_rebin_map(&edges, &spiky, &[1.0; 6], &h.merge_map).unwrap();
        assert_eq!((&again.edges, &again.groups), (&h.edges, &h.groups));
    }
    let rebin = |edges: &[f64], counts: &[f64], sumw2: &[f64]| {
        auto_rebin_histogram(edges, counts, sumw2, &AutoRebinOptions::default())
    };
    assert!(rebin(&[0.0], &[], &[]).is_err());
    assert!(rebin(&[0.0, 0.0], &[1.0], &[1.0]).is_err());
    assert!(rebin(&[0.0, f64::NAN], &[1.0], &[1.0]).is_err());
    assert!(rebin(&[0.0, 1.0], &[f64::NAN], &[1.0]).is_err());
    assert!(rebin(&[0.0, 1.0], &[1.0], &[-1.0]).is_err());
    for map in [
        &[1, 1, 1, 1, 1, 1][..],
        &[0, 2, 2, 2, 2, 2],
        &[0, 1, 0, 1, 1, 1],
        &[0, 1],
    ] {
        assert!(
            apply_rebin_map(&edges, &empty, &empty, map).is_err(),
            "{map:?}"
        );
    }
}

/// Cards with random damage: whatever happens, no panic, and what is accepted can be written and read again.
#[test]
fn damaged_cards_never_panic() {
    let junk = [
        "nan",
        "-1",
        "0",
        "1e400",
        "*",
        "-",
        "#",
        "1/0",
        "shape?",
        "gmN",
        "param",
        "[1,0]",
        "(@0",
        "é",
        "nuisance edit",
        "group =",
        "autoMCStats",
        "",
        "imax",
        "FAKE",
    ];
    let mut state = 12345_u64;
    let mut below = |n: usize| {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (state >> 33) as usize % n
    };
    let full = format!(
        "{EDITED}p param 1 -0.1/+0.2 [0,3]\nq rateParam sr b 1 [0,5]\nw rateParam cr b (2*@0) q\n\
         * autoMCStats 10\nnuisance edit split * sr jec j1 j2 0.6\nnuisance edit freeze p\n"
    );
    let mut accepted = 0;
    for _ in 0..20_000 {
        let mut words: Vec<&str> = full.split_inclusive([' ', '\n']).collect();
        for _ in 0..=below(3) {
            let at = below(words.len());
            let next = (at + 1) % words.len();
            match below(4) {
                0 => drop(words.remove(at)),
                1 => words[at] = junk[below(junk.len())],
                2 => words.insert(at, junk[below(junk.len())]),
                _ => words.swap(at, next),
            }
        }
        let text = words.concat();
        let Ok(card) = parse("damaged.txt", &text) else {
            continue;
        };
        if Model::new(&card, None).is_err() {
            continue;
        }
        accepted += 1;
        let written = format_datacard(&card);
        let again = parse("written.txt", &written);
        let again = again.unwrap_or_else(|e| panic!("{e}\n{text}\nwritten as\n{written}"));
        let (a, b) = (nll(&card), nll(&again));
        let same = (a - b).abs() <= 1e-9 * a.abs().max(1.0) || (!a.is_finite() && !b.is_finite());
        assert!(same, "{a} and {b} for\n{text}\nwritten as\n{written}");
    }
    assert!(
        accepted > 1000,
        "only {accepted} damaged cards were still valid"
    );
}
