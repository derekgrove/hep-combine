//! `hep_combine::validate` on synthetic cards. The histograms are in tests/vectors/validate/hists.root, written by
//! tests/vectors/validate/make_validate_fixture.C; every content and error there is exact in float, so the expected
//! numbers below are worked out by hand from what CombineHarvester's C++ does with them.

use hep_combine::validate::{validate, Options, Report, Severity, Value};
use serde_json::json;
use std::path::PathBuf;

fn vectors(name: &str) -> String {
    format!(
        "{}/tests/vectors/validate/{name}",
        env!("CARGO_MANIFEST_DIR")
    )
}

/// Write `text` as `<tmp>/validate/<name>/card.txt`, next to a copy of hists.root, and return its path.
fn card(name: &str, text: &str) -> String {
    let dir = PathBuf::from(env!("CARGO_TARGET_TMPDIR"))
        .join("validate")
        .join(name);
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::copy(vectors("hists.root"), dir.join("hists.root")).unwrap();
    let path = dir.join("card.txt");
    std::fs::write(&path, text).unwrap();
    path.to_string_lossy().into_owned()
}

fn run(path: &str) -> Report {
    validate(path, &Options::default())
}

fn with(path: &str, o: Options) -> Report {
    validate(path, &o)
}

fn count(r: &Report, rule: &str) -> usize {
    r.of(rule).count()
}

/// The (channel, process, nuisance) of each finding of `rule`.
fn at(r: &Report, rule: &str) -> Vec<(String, String, String)> {
    r.of(rule)
        .map(|f| {
            (
                f.at.channel.clone().unwrap_or_default(),
                f.at.process.clone().unwrap_or_default(),
                f.at.nuisance.clone().unwrap_or_default(),
            )
        })
        .collect()
}

fn t(c: &str, p: &str, n: &str) -> (String, String, String) {
    (c.into(), p.into(), n.into())
}

fn number(r: &Report, rule: &str, i: usize, name: &str) -> f64 {
    match r.of(rule).nth(i).and_then(|f| f.value(name)) {
        Some(Value::Number(x)) => *x,
        other => panic!("{rule} #{i} {name}: {other:?}"),
    }
}

// ---------------------------------------------------------------------------------------------------------------
// Layer 1: the eleven checks of ValidateDatacards.py, on official.txt

/// The whole validation.json of official.txt, byte for byte, as nlohmann::json's `dump(4)` writes it.
///
/// How each entry comes about (CombineTools/src/ValidationTools.cc; values are CombineHarvester's, not the card's):
/// - `uncertVarySameDirect` (ValidateShapeUncertaintyDirection): `res` on sr/bkg has Up integral 11 and Down 12 over a
///   nominal of 10, so value_u = 1.1 and value_d = 1.2, both > 1; `same` has 11/10 twice. `jes` (1.25 / 0.75) and
///   `emptyup` (0 / 1) do not vary the same way.
/// - `uncertTemplSame` (ValidateShapeTemplates): `same`'s Up and Down are the same histogram and |u - d| < 1e-7.
/// - `emptySystematicShape` (CheckEmptyShapes): `emptyup`'s Up on sr/sig is all zeros, value_u = 0. `jes` on the
///   empty process `empty` has value_d = 0 too (its nominal integral is 0, so value_u keeps the card's 1 and
///   value_d stays 0) but is skipped because its process is empty.
/// - `largeNormEff` (CheckNormEff, threshold 0.1): shapes on both sides, lnN on value_u only. `big` 1.2 and `asym`
///   0.95/1.15 fire; `edge` 1.1 fires too because 1.1 - 1 is 0.10000000000000009 in double, as in the C++;
///   `asymlow` 0.8/1.05 does not (only value_u = 1.05 is looked at); lnN entries have value_d = 0; `lumi` 1.025 and
///   `jes` on one/bkg (1.0625 / 0.9375) are below.
/// - `smallShapeEff` (CheckSizeOfShapeEffect): `jes` on sr/bkg is the nominal times 1.25 and 0.75, so the normalised
///   templates are equal and both summed differences are 0. On `empty`, the nominal's integral is 0 and
///   `Scale(1/0)` makes it NaN: every `fabs(u) + fabs(nom) > 0` is false and both sums stay 0, so it is reported too.
/// - `smallShapeEff1bin`: `jes` on the one-bin channel `one` is always reported (the json variant of the C++), here
///   with differences 0 (2.125 and 1.875 normalise to 1, as does 2).
/// - `emptyProcessShape`: `empty` has integral 0, so rate 0.
/// - `emptyBkgBin` (CheckEmptyBins): bin 3 of sr has bkg 0 and qcd 0 (sig 1 is signal).
/// - `binErrorIsNotSumw2` (CheckBinErrors, autoMCStats on `*`): `qcd` has no Sumw2 but fEntries > 0, so the
///   `Scale(1/integral)` of LoadShapes creates Sumw2 from |content| and its errors are sqrt(N): BinErrorIsSqrtN.
///   `empty` has integral 0, is never scaled and keeps no Sumw2 (5 cells >= 3): NoSumw2Defined.
/// - `largeBinError`: bin 2 of cr has background 0.125 +- 0.3125, relative error 2.5 > 2.
/// - `smallSignalProc` (CheckSmallSignals, 0.001): sigtiny is 3 x 0.001f = 0.003000000142492354 (the float
///   0.001000000047497451 summed in double), below 0.001 x (4 + that).
#[test]
fn official_json_byte_for_byte() {
    let r = run(&vectors("official.txt"));
    let expected = std::fs::read_to_string(vectors("official.json")).unwrap();
    assert_eq!(r.to_official_json(), expected);
    assert!(r.shape_card);
    // the same, as a value, for the cases the text compare would hide
    let v = r.official_value();
    assert_eq!(
        v["smallSignalProc"]["sr"]["sigtiny"],
        json!({"procrate": 0.003000000142492354, "sigrate_tot": 4.003000000142492})
    );
    assert_eq!(
        v["binErrorIsNotSumw2"],
        json!({"sr": {"empty": "NoSumw2Defined", "qcd": "BinErrorIsSqrtN"}})
    );
    assert_eq!(v["largeBinError"], json!({"cr": [2]}));
    assert_eq!(v["emptyBkgBin"], json!({"sr": [3]}));
    assert_eq!(v["emptyProcessShape"], json!({"sr": ["empty"]}));
    assert_eq!(
        v["largeNormEff"]["edge"]["cr"]["bkg"],
        json!({"value_u": 1.1, "value_d": 0.0})
    );
    assert_eq!(
        v["largeNormEff"]["asym"]["sr"]["qcd"],
        json!({"value_u": 1.15, "value_d": 0.95})
    );
    assert!(v["largeNormEff"].get("asymlow").is_none());
    assert!(v["largeNormEff"].get("lumi").is_none());
    assert!(v["largeNormEff"]["jes"].get("one").is_none());
    assert!(
        v["largeNormEff"]["jes"]["sr"].get("empty").is_none(),
        "an empty process's systematics are skipped"
    );
    assert!(v["emptySystematicShape"]["emptyup"]["sr"]
        .get("sig")
        .is_some());
    assert!(
        v["emptySystematicShape"].get("jes").is_none(),
        "jes on the empty process is skipped"
    );
    assert_eq!(
        v["smallShapeEff"]["jes"]["sr"]["empty"],
        json!({"diff_u": 0.0, "diff_d": 0.0})
    );
    assert!(v["smallShapeEff"].get("res").is_none());
    assert!(
        v["smallShapeEff"]["jes"].get("one").is_none(),
        "one-bin shapes go to smallShapeEff1bin"
    );
    assert_eq!(
        v["smallShapeEff1bin"]["jes"]["one"]["bkg"],
        json!({"diff_u": 0.0, "diff_d": 0.0})
    );
    assert_eq!(
        v["uncertVarySameDirect"]["res"]["sr"]["bkg"],
        json!({"value_u": 1.1, "value_d": 1.2})
    );
    assert!(v["uncertVarySameDirect"].get("jes").is_none());
    assert!(v["uncertVarySameDirect"].get("emptyup").is_none());
    assert_eq!(
        v["uncertTemplSame"],
        json!({"same": {"sr": {"bkg": {"value_u": 1.1, "value_d": 1.1}}}})
    );
    // official rules are warnings (and the two "alerts" infos)
    assert!(r
        .of("smallSignalProc")
        .all(|f| f.severity == Severity::Info));
    assert!(r
        .of("largeNormEff")
        .all(|f| f.severity == Severity::Warning));
}

/// None of the eleven fires on clean.txt, and validation.json is then `null`, as nlohmann prints an empty object
/// that was never assigned.
#[test]
fn official_clean_card() {
    let r = run(&vectors("clean.txt"));
    assert_eq!(r.to_official_json(), "null\n");
    assert!(!r.has_errors(), "{:#?}", r.findings);
    assert!(
        r.findings.iter().all(|f| f.severity == Severity::Info),
        "{:#?}",
        r.findings
    );
}

/// The thresholds at their edges.
#[test]
fn official_thresholds() {
    let path = vectors("official.txt");
    // largeBinError: the relative error of bin 2 of cr is exactly 2.5 (0.3125 / 0.125, the float scalings cancel);
    // the C++ fires on `>`
    let r = run(&path);
    assert_eq!(number(&r, "largeBinError", 0, "relative_error"), 2.5);
    assert_eq!(
        count(
            &with(
                &path,
                Options {
                    report_bin_err_over: 2.5,
                    ..Options::default()
                }
            ),
            "largeBinError"
        ),
        0
    );
    assert_eq!(
        count(
            &with(
                &path,
                Options {
                    report_bin_err_over: 2.4999,
                    ..Options::default()
                }
            ),
            "largeBinError"
        ),
        1
    );
    // smallSignalProc: procrate / sigrate_tot = 0.000749438...
    assert_eq!(
        count(
            &with(
                &path,
                Options {
                    report_sig_under: 0.000749,
                    ..Options::default()
                }
            ),
            "smallSignalProc"
        ),
        0
    );
    assert_eq!(
        count(
            &with(
                &path,
                Options {
                    report_sig_under: 0.00075,
                    ..Options::default()
                }
            ),
            "smallSignalProc"
        ),
        1
    );
    // largeNormEff: `edge` (1.1) is 0.10000000000000009 away from 1
    let at_edge = |t: f64| {
        at(
            &with(
                &path,
                Options {
                    check_uncert_over: t,
                    ..Options::default()
                },
            ),
            "largeNormEff",
        )
        .contains(&t_("cr", "bkg", "edge"))
    };
    assert!(at_edge(0.1));
    assert!(!at_edge(0.10000000000000009));
    // and jes on sr/bkg (1.25 / 0.75) is gone at 0.25 (|0.75 - 1| = 0.25 is not > 0.25)
    let r = with(
        &path,
        Options {
            check_uncert_over: 0.25,
            ..Options::default()
        },
    );
    assert!(!at(&r, "largeNormEff").contains(&t_("sr", "bkg", "jes")));
    assert!(at(&r, "largeNormEff").contains(&t_("sr", "sig", "emptyup")));
}

fn t_(c: &str, p: &str, n: &str) -> (String, String, String) {
    t(c, p, n)
}

/// What ValidateDatacards.py prints for official.txt at --printLevel 1, as `print()` writes it (with its double
/// spaces between arguments).
#[test]
fn official_print_block() {
    let text = run(&vectors("official.txt")).summary(1);
    assert!(text.contains(">>>There were  2 warnings of type  'up/down templates vary the yield in the same direction'\n"), "{text}");
    assert!(text.contains(">>>There were  7 warnings of type  'Uncertainty has normalisation effect of more than 10.0%'\n"), "{text}");
    assert!(
        text.contains(">>>INFO: there were  1  alerts of type  'Small signal process'\n"),
        "{text}"
    );
    let clean = run(&vectors("clean.txt")).summary(1);
    assert!(clean.contains(">>>There were no warnings\n"), "{clean}");
    assert_eq!(run(&vectors("clean.txt")).summary(0), "");
}

/// kinds.txt: histograms of integer classes and histograms set to give Poisson bin errors. Combine builds its
/// workspace from the card (text2workspace.py v10.3.1 does), so nothing here is an error.
///
/// The official numbers, from what CombineHarvester does with each histogram:
/// - ints/bkg (a TH1I of 6, 4, 2) and ints/sigint (a TH1S of 2, 1, 1) are normalised in whole numbers, which
///   leaves 0 in every bin. `HistErrorsAreSqrtN` then meets no bin with content: `BinErrorIsSqrtN`.
/// - ints/bkg is a background, so CheckEmptyBins comes to add it to ints/qcd and `ShapeAsTH1F` throws: one
///   `officialToolStops` (CheckSizeOfShapeEffect of `res` and CheckBinErrors come to it as well). Without it the
///   background of ints is qcd: no empty bin, relative errors 0.25, 0.25 and 0.5.
/// - ints/sigint is a signal without a shape systematic: no check adds it to anything, and nothing stops.
/// - pois/bkg and pois/raw are set to kPoisson and pois/mc to kPoisson2, which is looked at first (raw has no
///   Sumw2 either).
/// - `res` on ints/bkg: 13/12 and 11/12 of the nominal, opposite ways and below 10%.
#[test]
fn integer_classes_and_poisson_bin_errors() {
    let r = run(&vectors("kinds.txt"));
    assert!(!r.has_errors(), "{}", r.summary(3));
    assert!(r.shape_card);
    assert_eq!(
        r.official_value(),
        json!({"binErrorIsNotSumw2": {
            "ints": {"bkg": "BinErrorIsSqrtN", "sigint": "BinErrorIsSqrtN"},
            "pois": {"bkg": "BinErrorOption=TH1::kPoisson", "mc": "BinErrorOption=TH1::kPoisson2", "raw": "BinErrorOption=TH1::kPoisson"}
        }})
    );
    assert_eq!(at(&r, "officialToolStops"), [t("ints", "bkg", "")]);
    let stop = r.of("officialToolStops").next().unwrap();
    assert_eq!((stop.at.line, stop.at.columns), (Some(15), Some((21, 22))));
    assert!(
        stop.message.contains("is a TH1I")
            && stop
                .message
                .contains("\"TH1 shape is not a TH1F or a TH1D\""),
        "{}",
        stop.message
    );
    assert_eq!(
        count(&r, "missingHistogram") + count(&r, "shapeTypeMismatch"),
        0
    );
    // the model is made of them as of any histogram: autoMCStats adds what Combine adds to its workspace, a
    // parameter per process and bin in ints (every bin at or below the threshold) and one per bin in pois
    let previews: Vec<_> = r
        .of("mcStatsPreview")
        .map(|f| {
            (
                f.at.channel.clone().unwrap_or_default(),
                f.value("per_process_parameters").cloned(),
                f.value("parameters").cloned(),
            )
        })
        .collect();
    assert_eq!(
        previews,
        [
            (
                "ints".to_string(),
                Some(Value::Integer(12)),
                Some(Value::Integer(12))
            ),
            (
                "pois".to_string(),
                Some(Value::Integer(0)),
                Some(Value::Integer(3))
            ),
            (String::new(), None, Some(Value::Integer(15)))
        ]
    );
}

/// A shapes file CombineHarvester cannot read stops it: no official results, a distinct finding.
#[test]
fn official_tool_stops() {
    let p = card(
        "stops",
        "imax 1\njmax 1\nkmax *\nshapes * * hists.root $CHANNEL/$PROCESS\nbin ok\nobservation 24\nbin ok ok\nprocess sig nobody\nprocess 0 1\nrate 3 19\n",
    );
    let r = run(&p);
    assert_eq!(count(&r, "officialToolStops"), 1);
    assert_eq!(count(&r, "missingHistogram"), 1);
    let f = r.of("officialToolStops").next().unwrap();
    assert_eq!(f.at.line, Some(10));
    assert!(
        f.message.contains("TH1 ok/nobody not found"),
        "{}",
        f.message
    );
}

// ---------------------------------------------------------------------------------------------------------------
// Layer 2: everything Combine stops on, with line and columns

const TEXT: &str = "imax 2
jmax 1
kmax 9
---
bin 1abc b2 # two channels
observation 3 x
---
bin 1abc 1abc b2 b2 b2
process s bkg s bkg bkg
process 0 1 1 1 1
rate 1 2 1 nan
---
lumi lnN 1.02 1.02 1.02 1.02 1.02
lumi lnN 1.02 1.02 1.02 1.02 1.02
mix lnN 1.1 - - - -
mix lnU - 1.1 - - -
short lnN 1.1
weird lnX 1.1 - - - -
unif unif 1 - - - -
r2 rateParam b2 nobody 1
ghost param 0 1
grp group ghost2
grp2 group
foo bar baz
zz autoMCStats
";

#[test]
fn structure_errors_on_the_text() {
    let r = run(&card("text", TEXT));
    assert!(r.has_errors());
    let lines = |rule: &str| {
        r.of(rule)
            .map(|f| f.at.line.unwrap_or(0))
            .collect::<Vec<_>>()
    };
    assert_eq!(lines("headerCount"), [3]);
    assert_eq!(lines("columnCount"), [11]);
    assert_eq!(lines("inlineComment"), [5]);
    assert_eq!(lines("badBinName"), [5, 8, 8]);
    assert_eq!(r.of("badBinName").next().unwrap().at.columns, Some((5, 8)));
    assert_eq!(lines("signalBackgroundConflict"), [10]);
    assert_eq!(lines("duplicateNuisance"), [14]);
    assert_eq!(lines("mixedNuisanceTypes"), [16]);
    assert_eq!(
        r.of("mixedNuisanceTypes").next().unwrap().at.columns,
        Some((5, 7))
    );
    assert_eq!(lines("unknownDirective"), [18, 24]);
    // Line 19 (`unif`) is supported by hep-combine (`REV-44`), so no `notSupportedByHepCombine`
    // finding is emitted on exotic constraint types.
    assert_eq!(lines("notSupportedByHepCombine"), Vec::<usize>::new());
    assert_eq!(lines("unknownName"), [20, 25, 22, 21]);
    assert_eq!(lines("badSyntax"), [22, 23]);
    assert_eq!(lines("badNumber"), [6, 25]);
    assert_eq!(r.of("badNumber").next().unwrap().at.columns, Some((15, 15)));
    assert_eq!(lines("nonFinite"), [11]);
    assert_eq!(r.of("nonFinite").next().unwrap().at.columns, Some((12, 14)));
    assert!(lines("nuisanceColumnCount").contains(&17));
    // the malformed `short` line is not compared with others
    assert_eq!(count(&r, "identicalNuisances"), 0);
    // `read` itself stays strict: the model checks do not run
    assert_eq!(count(&r, "modelNotBuilt"), 1);
}

const COUNTING: &str = "imax 1
jmax 1
kmax 1
---
bin a
observation 10
---
bin a a
process s b
process 0 1
rate 2 8
---
lumi lnN 1.02 1.02
";

#[test]
fn structure_clean_counting_card() {
    let r = run(&card("counting", COUNTING));
    assert!(r.findings.is_empty(), "{:#?}", r.findings);
    assert!(!r.shape_card);
}

#[test]
fn structure_channels() {
    let r = run(&card(
        "channels",
        "imax 2\njmax 1\nkmax 0\nbin a b\nobservation 1 1\nbin a a b b b\nprocess s b s b b\nprocess 0 1 0 1 1\nrate 1 1 1 0 1\n",
    ));
    assert_eq!(count(&r, "duplicateCell"), 1);
    assert_eq!(count(&r, "emptyChannel"), 0);
    let r = run(&card(
        "nosignal",
        "imax 1\njmax 0\nkmax 0\nbin a\nobservation 1\nbin a\nprocess b\nprocess 1\nrate 1\n",
    ));
    assert_eq!(count(&r, "noSignal"), 1);
    let r = run(&card("nobkg", "imax 1\njmax 1\nkmax 0\nbin a\nobservation 1\nbin a a\nprocess s b\nprocess 0 1\nrate 1 0\n"));
    assert_eq!(count(&r, "emptyChannel"), 1);
    let r = run(&card(
        "noobs",
        "imax 1\njmax 1\nkmax 0\nbin a a\nprocess s b\nprocess 0 1\nrate 1 1\n",
    ));
    // no observation line: valid for Combine (toys and Asimov only), not for hep-combine
    assert_eq!(count(&r, "notSupportedByHepCombine"), 1);
    assert_eq!(count(&r, "missingLine"), 0);
    let r = run(&card(
        "norate",
        "imax 1\njmax 1\nkmax 0\nbin a\nobservation 1\nbin a a\nprocess s b\nprocess 0 1\n",
    ));
    assert_eq!(count(&r, "missingLine"), 1);
}

const BROKEN: &str = "imax 1
jmax 5
kmax *
shapes * * hists.root $CHANNEL/$PROCESS $CHANNEL/$PROCESS_$SYSTEMATIC
shapes short * hists.root odd/short
shapes gone * missing.root $CHANNEL/$PROCESS
bin odd
observation 9
bin odd odd odd odd odd odd
process sig bkg nan zero short gone
process 0 1 2 3 4 5
rate -1 7 -1 1 -1 -1
jes shape - 1 - - - -
";

#[test]
fn structure_shapes() {
    let r = run(&card("broken", BROKEN));
    let lines = |rule: &str| {
        r.of(rule)
            .map(|f| f.at.line.unwrap_or(0))
            .collect::<Vec<_>>()
    };
    // missing.root: absent; the finding points at the file name on its shapes line
    assert_eq!(lines("missingFile"), [6]);
    assert_eq!(
        r.of("missingFile").next().unwrap().at.columns,
        Some((15, 26))
    );
    assert_eq!(count(&r, "binCountMismatch"), 1);
    assert!(r
        .of("binCountMismatch")
        .next()
        .unwrap()
        .message
        .contains("short 2"));
    // bkg: 3 - 0.5 + 1 = 3.5 against 7; Combine's tolerance is 1% of max(1, rate)
    assert_eq!(at(&r, "rateMismatch"), [t("odd", "bkg", "")]);
    // data_obs is 4 + 2.5 + 1 = 7.5 against 9
    assert_eq!(lines("observationMismatch"), [8]);
    assert_eq!(at(&r, "nullNorm"), [t("odd", "zero", "")]);
    // jes Down of bkg integrates to -4.5: Combine's "Bogus norm"
    assert_eq!(at(&r, "badVariationNorm"), [t("odd", "bkg", "jes")]);
    // and layer 3 on the histograms still runs
    assert_eq!(
        at(&r, "negativeBin"),
        [t("odd", "bkg", ""), t("odd", "bkg", "jes")]
    );
    assert_eq!(at(&r, "nonFinite"), [t("odd", "nan", "")]);
    assert_eq!(r.of("nonFinite").next().unwrap().at.bin, Some(2));
    assert_eq!(count(&r, "nonIntegerObservation"), 1);
    assert_eq!(count(&r, "officialToolStops"), 1);
}

/// rate and observation against the integrals, at Combine's tolerances (DatacardParser.py / ShapeTools.py).
#[test]
fn structure_tolerances() {
    // channel ok: sig integrates to 3, bkg to 19, data_obs to 24
    let make = |rate: &str, obs: &str| {
        format!("imax 1\njmax 1\nkmax *\nshapes * * hists.root $CHANNEL/$PROCESS\nbin ok\nobservation {obs}\nbin ok ok\nprocess sig bkg\nprocess 0 1\nrate {rate} 19\n")
    };
    let rates = |rate: &str| {
        count(
            &run(&card(&format!("rate{rate}"), &make(rate, "24"))),
            "rateMismatch",
        )
    };
    assert_eq!(rates("3.029"), 0); // |3 - 3.029| = 0.029 <= 0.03029
    assert_eq!(rates("3.031"), 1);
    assert_eq!(rates("2.971"), 0);
    assert_eq!(rates("2.969"), 1); // 0.031 > 0.02969
    let obs = |o: &str| {
        count(
            &run(&card(&format!("obs{o}"), &make("-1", o))),
            "observationMismatch",
        )
    };
    assert_eq!(obs("24.11"), 0); // |24 / 24.11 - 1| = 0.0046
    assert_eq!(obs("24.13"), 1); // 0.0054 > 0.005
    assert_eq!(obs("-1"), 0); // -1: the integral
}

#[test]
fn structure_missing_files_and_rules() {
    let r = run(&card(
        "absolute",
        "imax 1\njmax 1\nkmax *\nshapes * * /no/such/dir/h.root $CHANNEL/$PROCESS\nbin ok\nobservation 24\nbin ok ok\nprocess sig bkg\nprocess 0 1\nrate 3 19\n",
    ));
    assert_eq!(count(&r, "missingFile"), 1);
    assert!(
        r.of("missingFile")
            .next()
            .unwrap()
            .message
            .contains("absolute"),
        "{}",
        r.of("missingFile").next().unwrap().message
    );
    let prec = "imax 1\njmax 1\nkmax *\nshapes * sr hists.root sr/$PROCESS\nbin sr\nobservation -1\nbin sr sr\nprocess sig bkg\nprocess 0 1\nrate -1 -1\n";
    let r = run(&card(
        "norule",
        &prec.replace(
            "shapes * sr hists.root sr/$PROCESS\n",
            "shapes sig sr hists.root sr/sig\n",
        ),
    ));
    assert!(count(&r, "noShapesRule") >= 1);
}

// ---------------------------------------------------------------------------------------------------------------
// Layer 3: the model

const MODEL: &str = "imax 4
jmax 3
kmax *
---
bin a b c d
observation 3 2.5 0 0
---
bin a a a a b b b b c c c c d
process sig bkg tiny other sig bkg tiny other sig bkg tiny other tiny
process 0 1 2 3 0 1 2 3 0 1 2 3 2
rate 0 0 0 0 1 0 0 0 1 5 0 1 TINY
---
lumi lnN 1.025 1.025 1.025 1.025 1.025 1.025 1.025 1.025 1.025 1.025 1.025 1.025 -
dead lnN - - - - - - - - - 1 - - -
idA lnN - - - - - - - - - - - 1.05 -
idB lnN - - - - - - - - - - - 1.05 -
idC lnN - - - - - - - - - 1.06 - 1.05 -
huge lnN - - - - - - - - - 5.0 - - -
same lnN - - - - - - - - - 1.1/1.2 - - -
CMS_btag_heavy lnN - - - - - - - - - 1.01 - - -
CMS_btag_haevy lnN - - - - - - - - - - - 1.02 -
CMS_Lumi_2016 lnN - - - - - - - - - 1.03 - - -
CMS_lumi_2016 lnN - - - - - - - - - - - 1.04 -
CMS_lumi_2017 lnN - - - - - - - - - - - 1.06 -
CMS_eff_e lnN - - - - - - - - - 1.07 - - -
CMS_eff_m lnN - - - - - - - - - - - 1.08 -
rp1 rateParam c other 1
rp2 rateParam c other 1
rt rateParam d tiny 1
";

/// MODEL with the yield of `tiny` in d set, in a directory of its own for each `test` (tests run in parallel).
fn model(test: &str, tiny: &str) -> Report {
    run(&card(
        &format!("{test}_{tiny}"),
        &MODEL.replace("TINY", tiny),
    ))
}

#[test]
fn model_directions() {
    let r = model("model_directions", "0.0009");
    // rp1 and rp2 scale the same process: their difference is flat
    assert_eq!(count(&r, "flatDirection"), 1);
    let flat = r.of("flatDirection").next().unwrap();
    assert!(
        flat.message.contains("rp1") && flat.message.contains("rp2"),
        "{}",
        flat.message
    );
    // rt scales a process of 0.0009 events alone in its channel: on Asimov data its Hessian is the yield, 0.0009
    assert_eq!(count(&r, "weakDirection"), 1);
    let weak = r.of("weakDirection").next().unwrap();
    assert_eq!(weak.at.nuisance.as_deref(), Some("rt"));
    assert!((number(&r, "weakDirection", 0, "eigenvalue") - 0.0009).abs() < 1e-6);
    // 0.0011 is above the weak threshold of 1e-3
    assert_eq!(
        count(&model("model_directions", "0.0011"), "weakDirection"),
        0
    );
}

#[test]
fn model_background() {
    let r = model("model_background", "0.0009");
    // a: 3 observed, nothing expected at all -> error; b: 2.5 observed, signal 1 and no background -> warning
    let found: Vec<(String, Severity)> = r
        .of("dataWithoutBackground")
        .map(|f| (f.at.channel.clone().unwrap(), f.severity))
        .collect();
    assert_eq!(
        found,
        [
            ("a".to_string(), Severity::Error),
            ("b".to_string(), Severity::Warning)
        ]
    );
    assert_eq!(at(&r, "signalWithoutBackground"), [t("b", "", "")]);
    // c has background; d observes 0
}

#[test]
fn model_card_checks() {
    let r = model("model_card_checks", "0.0009");
    assert_eq!(
        r.of("nonIntegerObservation")
            .map(|f| f.at.channel.clone().unwrap())
            .collect::<Vec<_>>(),
        ["b"]
    );
    // dead: its one entry is lnN 1
    assert_eq!(at(&r, "nuisanceNoEffect"), [t("", "", "dead")]);
    // idA and idB: lnN 1.05 on c/other and nothing else; idC differs on c/bkg
    assert_eq!(count(&r, "identicalNuisances"), 1);
    assert!(r
        .of("identicalNuisances")
        .next()
        .unwrap()
        .message
        .starts_with("idA, idB have"));
    // names: btag_heavy / btag_haevy (two edits, info), Lumi_2016 / lumi_2016 (case, warning); not lumi_2016 /
    // lumi_2017 (a numbered family) nor eff_e / eff_m (one short token)
    let pairs: Vec<(String, String, Severity)> = r
        .of("nearMissName")
        .map(|f| {
            (
                f.at.nuisance.clone().unwrap(),
                match f.value("other") {
                    Some(Value::Text(s)) => s.clone(),
                    _ => String::new(),
                },
                f.severity,
            )
        })
        .collect();
    assert_eq!(
        pairs,
        [
            (
                "CMS_btag_heavy".to_string(),
                "CMS_btag_haevy".to_string(),
                Severity::Info
            ),
            (
                "CMS_Lumi_2016".to_string(),
                "CMS_lumi_2016".to_string(),
                Severity::Warning
            ),
        ]
    );
    // lint's findings, with their own codes and lint's text
    assert_eq!(count(&r, "lintLargeKappa"), 1);
    assert_eq!(count(&r, "lintSameSidedKappa"), 1);
    let large = r.of("lintLargeKappa").next().unwrap();
    assert!(
        large
            .message
            .starts_with("1 lnN entries beyond x3: huge 1."),
        "{}",
        large.message
    );
    let clean = run(&card("counting2", COUNTING));
    for rule in [
        "nonIntegerObservation",
        "nuisanceNoEffect",
        "identicalNuisances",
        "nearMissName",
        "lintLargeKappa",
        "flatDirection",
        "weakDirection",
        "dataWithoutBackground",
    ] {
        assert_eq!(count(&clean, rule), 0, "{rule}");
    }
}

#[test]
fn model_digit_placement() {
    let text = COUNTING.replace("kmax 1", "kmax 2").replace(
        "lumi lnN 1.02 1.02\n",
        "lumi2016_x lnN 1.02 1.02\nlumi_x2016 lnN 1.01 1.03\n",
    );
    let r = run(&card("digits", &text));
    assert_eq!(count(&r, "nearMissName"), 1);
    assert_eq!(
        r.of("nearMissName").next().unwrap().severity,
        Severity::Warning
    );
}

const MC: &str = "imax 1
jmax 1
kmax *
shapes * * hists.root $CHANNEL/$PROCESS $CHANNEL/$PROCESS_$SYSTEMATIC
bin sr
observation -1
bin sr sr
process sig bkg
process 0 1
rate -1 -1
lumi lnN 1.025 1.025
PATTERN autoMCStats THRESHOLD
";

/// sr: background 6 +- 0.5, 4 +- 0.25, 0 +- 0, so round(sum^2 / err^2) is 144 and 256 in bins 1 and 2, and bin 3 has
/// no MC error at all (the signal, 1 +- 0.125 there, is not included).
#[test]
fn model_mc_stats() {
    let r = run(&card(
        "mc144",
        &MC.replace("PATTERN", "*").replace("THRESHOLD", "144"),
    ));
    assert_eq!(at(&r, "mcStatsEmptyBin"), [t("sr", "", "")]);
    assert_eq!(r.of("mcStatsEmptyBin").next().unwrap().at.bin, Some(3));
    let preview = r.of("mcStatsPreview").next().unwrap();
    // bin 1 at the threshold: one parameter each for sig and bkg; bin 2 above: one Barlow-Beeston-lite parameter
    assert_eq!(preview.value("bins_at_or_below"), Some(&Value::Integer(1)));
    assert_eq!(
        preview.value("per_process_parameters"),
        Some(&Value::Integer(2))
    );
    assert_eq!(preview.value("bins_above"), Some(&Value::Integer(1)));
    assert_eq!(
        preview.value("bins_without_error"),
        Some(&Value::Integer(1))
    );
    assert_eq!(preview.value("parameters"), Some(&Value::Integer(3)));
    let r = run(&card(
        "mc143",
        &MC.replace("PATTERN", "*").replace("THRESHOLD", "143"),
    ));
    let preview = r.of("mcStatsPreview").next().unwrap();
    assert_eq!(preview.value("bins_at_or_below"), Some(&Value::Integer(0)));
    assert_eq!(preview.value("parameters"), Some(&Value::Integer(2)));
    assert_eq!(count(&r, "notSupportedByHepCombine"), 0);
    // a named channel: the same as `*`
    let r = run(&card(
        "mcnamed",
        &MC.replace("PATTERN", "sr").replace("THRESHOLD", "143"),
    ));
    assert_eq!(count(&r, "notSupportedByHepCombine"), 0);
    assert_eq!(count(&r, "mcStatsPreview"), 2);
    assert_eq!(
        r.of("mcStatsPreview").next().unwrap().value("parameters"),
        Some(&Value::Integer(2))
    );
    // without autoMCStats: no preview
    let r = run(&card(
        "nomc",
        &MC.replace("PATTERN autoMCStats THRESHOLD\n", ""),
    ));
    assert_eq!(
        count(&r, "mcStatsPreview") + count(&r, "mcStatsEmptyBin"),
        0
    );
}

/// lint's text is the text of `lint_coded`, finding for finding.
#[test]
fn lint_unchanged() {
    let path = format!("{}/tests/vectors/mcstats.txt", env!("CARGO_MANIFEST_DIR"));
    let (_, m) = hep_combine::load(&path, "120", &hep_combine::quiet).unwrap();
    let plain = hep_combine::lint::lint(&m, 3.0, 5);
    let coded = hep_combine::lint::lint_coded(&m, 3.0, 5);
    assert_eq!(
        plain,
        coded.iter().map(|(_, s)| s.clone()).collect::<Vec<_>>()
    );
    assert_eq!(
        plain,
        [
            "1 lnN entries beyond x3: jes 1. Largest: jes on ('B', 'bkg'), kappa down/up 4/0.5, cell yield 0.5",
            "1 cells with MC error above their yield: bkg 1",
            "bin B observes 0; its MC error can reach 2.48 against a pre-fit yield of 1.5: the fit may pin its expectation at 0",
        ]
    );
    assert_eq!(
        coded.iter().map(|(c, _)| *c).collect::<Vec<_>>(),
        [
            "lintLargeKappa",
            "lintMcErrorAboveYield",
            "lintEmptyBinMcStat"
        ]
    );
}

#[test]
fn reports() {
    let r = run(&vectors("official.txt"));
    let j = r.to_json();
    assert_eq!(j["counts"]["largeNormEff"], json!(7));
    assert_eq!(j["shape_card"], json!(true));
    let f = j["findings"]
        .as_array()
        .unwrap()
        .iter()
        .find(|f| f["rule"] == "binErrorIsNotSumw2")
        .unwrap();
    assert_eq!(f["location"]["line"], json!(14));
    assert_eq!(f["values"]["error"], json!("BinErrorIsSqrtN"));
    let missing = validate("/no/such/card.txt", &Options::default());
    assert_eq!(missing.findings.len(), 1);
    assert_eq!(missing.findings[0].rule, "unreadableCard");
    assert!(missing.has_errors());
}

// ---------------------------------------------------------------------------------------------------------------
// Review round 1: each case checked against text2workspace.py (Combine v10.3.1)

/// COUNTING with `kmax` and the nuisance block replaced.
fn counting(name: &str, kmax: &str, nuisances: &str) -> Report {
    run(&card(
        name,
        &COUNTING
            .replace("kmax 1", &format!("kmax {kmax}"))
            .replace("lumi lnN 1.02 1.02\n", nuisances),
    ))
}

/// kmax counts every line of entries, with an effect or not, and param and constr lines (parseCard appends them
/// all; its cleanup lowers the declared count with each line it drops).
#[test]
fn kmax_counts_every_line() {
    let lines = "lumi lnN 1.02 1.02\ndead lnN - -\n";
    assert_eq!(count(&counting("kmax_dead1", "1", lines), "headerCount"), 1); // "Found 1 systematics, expected 0"
    assert_eq!(count(&counting("kmax_dead2", "2", lines), "headerCount"), 0);
    let constr = "lumi lnN 1.02 1.02\ncc constr lumi-1 0.1\n";
    assert_eq!(
        count(&counting("kmax_constr2", "2", constr), "headerCount"),
        0
    );
    assert_eq!(
        count(&counting("kmax_constr1", "1", constr), "headerCount"),
        1
    ); // "Found 2 systematics, expected 1"
       // rateParam, flatParam, extArg, group and autoMCStats are not counted; param is
    let others =
        "lumi lnN 1.02 1.02\nrp rateParam a b 1\nfp flatParam\ng group = lumi\npp param 0 1\n";
    assert_eq!(
        count(&counting("kmax_others", "2", others), "headerCount"),
        0
    );
    // a gmN on a zero-rate cell is counted
    let r = run(&card(
        "kmax_gmn",
        &COUNTING
            .replace("rate 2 8", "rate 2 0")
            .replace("lumi lnN 1.02 1.02\n", "lumi lnN 1.02 -\ncr gmN 4 - 1\n"),
    ));
    assert_eq!(count(&r, "headerCount"), 1, "kmax 1 for 2 lines");
    assert!(count(&counting("kmax_star", "*", lines), "headerCount") == 0);
}

#[test]
fn inline_comments_by_line() {
    let r = run(&card(
        "hc_imax",
        &COUNTING
            .replace("imax 1\n", "imax 1 # one bin\n")
            .replace("kmax 1\n", "kmax 1#x\n"),
    ));
    assert_eq!(
        count(&r, "inlineComment"),
        0,
        "Combine reads only the value of imax/jmax/kmax"
    );
    let shapes = |line: &str| {
        let text = format!("imax 1\njmax 1\nkmax *\n{line}\nbin ok\nobservation 24\nbin ok ok\nprocess sig bkg\nprocess 0 1\nrate 3 19\n");
        run(&card(&format!("hc_shapes{}", line.len()), &text))
    };
    let r = shapes("shapes * * hists.root $CHANNEL/$PROCESS # nominal only");
    let f = r.of("inlineComment").next().unwrap();
    assert_eq!(f.severity, Severity::Warning);
    assert!(f.message.contains("systematic pattern"), "{}", f.message);
    let r = shapes("shapes * * hists.root $CHANNEL/$PROCESS $CHANNEL/$PROCESS_$SYSTEMATIC # all");
    assert_eq!(
        r.of("inlineComment").next().unwrap().severity,
        Severity::Warning
    );
    let r = run(&card(
        "hc_rate",
        &COUNTING.replace("rate 2 8\n", "rate 2 8 # yields\n"),
    ));
    assert_eq!(
        r.of("inlineComment").next().unwrap().severity,
        Severity::Error
    );
}

/// The ok channel's shape card (sig 3, bkg 19) with extra nuisance lines.
fn ok_card(name: &str, nuisances: &str) -> Report {
    run(&card(name, &format!("imax 1\njmax 1\nkmax *\nshapes * * hists.root $CHANNEL/$PROCESS $CHANNEL/$PROCESS_$SYSTEMATIC\nbin ok\nobservation 24\nbin ok ok\nprocess sig bkg\nprocess 0 1\nrate 3 19\n{nuisances}")))
}

#[test]
fn shape_types_and_morphing() {
    // ok/bkg is a TH1F, ok/bkg_classUp and Down TH1Ds: "Mismatched shape types"
    let r = ok_card("class", "class shape - 1\n");
    assert_eq!(count(&r, "shapeTypeMismatch"), 2);
    assert!(r.has_errors());
    assert_eq!(
        count(
            &ok_card("class_same", "jes shape - 1\n"),
            "shapeTypeMismatch"
        ),
        0
    );
    // classes are compared by name, as Combine compares them: the TH1I variations of the TH1D ints/qcd stop it
    // too (text2workspace.py v10.3.1 does stop there), the TH1I variations of the TH1I ints/bkg do not
    let ints = |name: &str, nuisances: &str| {
        let head = "imax 1\njmax 2\nkmax *\nshapes * * hists.root $CHANNEL/$PROCESS $CHANNEL/$PROCESS_$SYSTEMATIC\nbin ints\nobservation 15\n";
        run(&card(name, &format!("{head}bin ints ints ints\nprocess sig bkg qcd\nprocess 0 1 2\nrate 3 12 1.75\n{nuisances}")))
    };
    let r = ints("class_int", "jes shape - - 1\n");
    assert_eq!(
        r.of("shapeTypeMismatch").map(|f| f.message.as_str()).collect::<Vec<_>>(),
        [
            "jes Up for qcd in ints is a TH1I, the nominal a TH1D (Combine stops: 'Mismatched shape types')",
            "jes Down for qcd in ints is a TH1I, the nominal a TH1D (Combine stops: 'Mismatched shape types')"
        ]
    );
    let r = ints("class_int_same", "res shape - 1 -\n");
    assert!(!r.has_errors(), "{}", r.summary(3));
    // shape with shapeN2 on one process: one morphing algorithm only; a shape? without templates takes part
    assert_eq!(
        count(
            &ok_card("morph_n2", "jes shape - 1\nnosuch shapeN2? - 1\n"),
            "mixedMorphing"
        ),
        1
    );
    assert_eq!(
        count(
            &ok_card("morph_opt", "jes shape - 1\nnosuch shape? - 1\n"),
            "mixedMorphing"
        ),
        0
    );
    assert_eq!(
        count(
            &ok_card("morph_u", "jes shape - 1\njes2 shapeU - 1\n"),
            "mixedMorphing"
        ),
        0
    );
    // a nuisance Combine drops (no effective entry) does not take part
    assert_eq!(
        count(
            &ok_card("morph_dead", "jes shape - 1\nnosuch shapeN2 - 0\n"),
            "mixedMorphing"
        ),
        0
    );
}

/// shape?: Combine looks at the Up template only. No Up: an lnN. Up but no Down: "Failed to find ..._onlyupDown".
#[test]
fn optional_shape_templates() {
    let r = ok_card("opt_up", "onlyup shape? - 1\n");
    assert_eq!(count(&r, "missingHistogram"), 1);
    assert!(r
        .of("missingHistogram")
        .next()
        .unwrap()
        .message
        .contains("onlyup Down"));
    assert!(!ok_card("opt_down", "onlydown shape? - 1\n").has_errors());
    assert!(!ok_card("opt_none", "nosuch shape? - 1\n").has_errors());
}

/// ModelTools.doNuisancesGroups: a group member must exist, and a nuisance with no effect does not.
#[test]
fn group_members_must_exist() {
    let unknown = counting(
        "group_unknown",
        "1",
        "lumi lnN 1.02 1.02\ng group = lumi nobody\n",
    );
    assert_eq!(
        unknown
            .of("unknownName")
            .map(|f| f.severity)
            .collect::<Vec<_>>(),
        [Severity::Error]
    );
    let dead = counting(
        "group_dead",
        "2",
        "lumi lnN 1.02 1.02\ndead lnN - -\ng group = dead\n",
    );
    assert_eq!(count(&dead, "unknownName"), 1);
    assert!(dead
        .of("unknownName")
        .next()
        .unwrap()
        .message
        .contains("no effect"));
    let fine = counting(
        "group_fine",
        "2",
        "lumi lnN 1.02 1.02\nrp rateParam a b 1\npp param 0 1\ng group = lumi rp pp\n",
    );
    // (only the warning that nothing uses pp)
    assert!(
        fine.of("unknownName")
            .all(|f| f.severity == Severity::Warning && f.message.starts_with("param pp")),
        "{:#?}",
        fine.findings
    );
}

#[test]
fn messages_say_combine_goes_on() {
    let r = run(&card("dup_msg", "imax 1\njmax 1\nkmax 0\nbin a\nobservation 1\nbin a a a\nprocess s b b\nprocess 0 1 1\nrate 1 1 1\n"));
    assert!(r
        .of("duplicateCell")
        .next()
        .unwrap()
        .message
        .contains("Combine keeps the last"));
    let r = run(&card("bins_msg", BROKEN));
    assert!(r
        .of("binCountMismatch")
        .next()
        .unwrap()
        .message
        .contains("Combine builds a workspace anyway"));
}

#[test]
fn negative_rates() {
    let r = run(&card(
        "neg_counting",
        &COUNTING.replace("rate 2 8", "rate 2 -8"),
    ));
    assert_eq!(at(&r, "negativeRate"), [t("a", "b", "")]);
    assert_eq!(
        r.of("negativeRate").next().unwrap().at.columns,
        Some((8, 9))
    );
    let shape = |rate: &str| {
        count(&run(&card(&format!("neg_shape_{rate}"), &format!("imax 1\njmax 1\nkmax *\nshapes * * hists.root $CHANNEL/$PROCESS\nbin ok\nobservation 24\nbin ok ok\nprocess sig bkg\nprocess 0 1\nrate -1 {rate}\n"))), "negativeRate")
    };
    assert_eq!(shape("-5"), 1);
    assert_eq!(shape("-1"), 0, "-1 is the histogram's integral");
    assert_eq!(count(&run(&card("neg_none", COUNTING)), "negativeRate"), 0);
}

/// CombineHarvester's boost::lexical_cast throws on a param's mean or sigma and an autoMCStats threshold.
#[test]
fn official_stops_on_casts() {
    let r = counting("param_text", "2", "lumi lnN 1.02 1.02\nlumi param zero 1\n");
    assert_eq!(count(&r, "officialToolStops"), 1);
    assert_eq!(
        r.of("officialToolStops").next().unwrap().at.columns,
        Some((12, 15))
    );
    let r = counting(
        "param_sigma",
        "2",
        "lumi lnN 1.02 1.02\nlumi param 0 -1/x\n",
    );
    assert_eq!(count(&r, "officialToolStops"), 1);
    assert_eq!(
        count(
            &counting("param_ok", "2", "lumi lnN 1.02 1.02\nlumi param 0 -1/2\n"),
            "officialToolStops"
        ),
        0
    );
    let r = counting("auto_text", "1", "lumi lnN 1.02 1.02\na autoMCStats ten\n");
    assert_eq!(count(&r, "officialToolStops"), 1);
}

#[test]
fn one_word_line_is_ignored() {
    let r = counting("orphan", "1", "lumi lnN 1.02 1.02\norphan\n");
    let f = r.of("ignoredLine").next().unwrap();
    assert_eq!((f.severity, f.at.line), (Severity::Warning, Some(14)));
}

// ---------------------------------------------------------------------------------------------------------------
// Review round 2: from running the validator and text2workspace.py on Combine's own benchmark and tutorial cards

/// A NaN error on a finite content. Combine reads the errors of templates only for autoMCStats and never those of
/// data_obs: the input file of its shapes tutorial (simple-shapes-TH1_input.root) has a NaN in data_obs's fSumw2
/// and builds. nanerr/data_obs has one in bin 1, nanerr/bkg in bin 2.
#[test]
fn nan_errors_matter_only_where_combine_reads_them() {
    let text = |auto: &str| {
        format!("imax 1\njmax 1\nkmax *\nshapes * * hists.root $CHANNEL/$PROCESS\nbin nanerr\nobservation -1\nbin nanerr nanerr\nprocess sig bkg\nprocess 0 1\nrate -1 -1\n{auto}")
    };
    let found = |r: &Report| {
        r.of("nonFinite")
            .map(|f| (f.at.process.clone().unwrap(), f.severity, f.at.bin.unwrap()))
            .collect::<Vec<_>>()
    };
    let plain = run(&card("nanerr_plain", &text("")));
    assert_eq!(
        found(&plain),
        [
            ("data_obs".to_string(), Severity::Info, 1),
            ("bkg".to_string(), Severity::Warning, 2)
        ]
    );
    assert!(!plain.has_errors(), "{:#?}", plain.findings);
    let auto = run(&card("nanerr_auto", &text("nanerr autoMCStats 10\n")));
    assert_eq!(
        found(&auto),
        [
            ("data_obs".to_string(), Severity::Info, 1),
            ("bkg".to_string(), Severity::Error, 2)
        ]
    );
    // a NaN content stays an error everywhere (odd/nan, in structure_shapes)
    let broken = run(&card("nanerr_content", BROKEN));
    assert!(broken
        .of("nonFinite")
        .any(|f| f.severity == Severity::Error && f.message.contains("content")));
}

/// Combine opens a shapes file whatever it holds, so a RooWorkspace file that is not there stops it ("Failed to
/// open file"), though what a workspace holds is not checked here.
#[test]
fn a_missing_workspace_file_is_an_error() {
    let text = "imax 1\njmax 1\nkmax *\nshapes * * WSFILE w:$PROCESS_$CHANNEL\nbin ok\nobservation -1\nbin ok ok\nprocess sig bkg\nprocess 0 1\nrate 1 1\n";
    let missing = run(&card(
        "ws_missing",
        &text.replace("WSFILE", "no_such_workspace.root"),
    ));
    assert_eq!(
        missing
            .of("missingFile")
            .map(|f| (f.severity, f.at.line, f.at.columns))
            .collect::<Vec<_>>(),
        [(Severity::Error, Some(4), Some((12, 33)))]
    );
    assert_eq!(count(&missing, "notSupportedByHepCombine"), 1);
    // a file that is there: only the note that workspaces are not read (hists.root stands in for one)
    let present = run(&card("ws_present", &text.replace("WSFILE", "hists.root")));
    assert_eq!(count(&present, "missingFile"), 0);
    assert_eq!(count(&present, "notSupportedByHepCombine"), 1);
}

/// Combine's `FileCache` (ShapeTools.py) takes a shapes file's name as given when that exists (so relative to the
/// working directory) and only otherwise relative to the card. cargo runs the tests from the package root, where
/// tests/vectors/validate/hists.root is; next to this card there is no such path. hep-combine's own reader looks next to
/// the card only, which the report says.
#[test]
fn a_shapes_file_is_looked_for_as_given_before_next_to_the_card() {
    let text = "imax 1\njmax 1\nkmax *\nshapes * * tests/vectors/validate/hists.root $CHANNEL/$PROCESS\nbin ok\nobservation -1\nbin ok ok\nprocess sig bkg\nprocess 0 1\nrate -1 -1\n";
    let r = run(&card("as_given", text));
    assert_eq!(
        count(&r, "missingFile") + count(&r, "missingHistogram"),
        0,
        "{:#?}",
        r.findings
    );
    assert!(!r.has_errors(), "{:#?}", r.findings);
    assert_eq!(
        r.of("modelNotBuilt")
            .map(|f| f.severity)
            .collect::<Vec<_>>(),
        [Severity::Info]
    );
    // a name found neither way is reported relative to the card
    let r = run(&card(
        "as_given_missing",
        &text.replace("tests/vectors", "tests/no_such_dir"),
    ));
    let missing: Vec<_> = r.of("missingFile").collect();
    assert_eq!(missing.len(), 1);
    assert!(
        missing[0]
            .message
            .contains("as_given_missing/tests/no_such_dir/validate/hists.root: it does not exist."),
        "{}",
        missing[0].message
    );
}

// ---------------------------------------------------------------------------------------------------------------
// Review round 3: the official layer against ValidateDatacards.py itself (CombineHarvester built for Combine
// v10.3.1 on ROOT 6.34.10). Every card this file writes was run through both; these are the cases that differed.

/// `card`, with ws.root (tests/vectors/validate/make_workspace_fixture.C) next to it as well.
fn card_ws(name: &str, text: &str) -> String {
    let path = card(name, text);
    std::fs::copy(
        vectors("ws.root"),
        PathBuf::from(&path).with_file_name("ws.root"),
    )
    .unwrap();
    path
}

/// `GetShape()` over no process at all is a default `TH1F`: one bin, with nothing in it. CheckEmptyBins goes over
/// the bins of the observations as well as those of the processes, so a channel without a background process is
/// reported with its bin 1 empty: `sr` has an observation and no process in the first card, and only signals in
/// the second.
#[test]
fn a_channel_without_a_background_process_is_one_empty_bin() {
    let shapes = "imax *\njmax *\nkmax *\nshapes * * hists.root $CHANNEL/$PROCESS $CHANNEL/$PROCESS_$SYSTEMATIC\n";
    let r = run(&card("no_bkg_observed_only", &format!("{shapes}bin ok sr\nobservation -1 -1\nbin ok ok\nprocess sig bkg\nprocess 0 1\nrate -1 -1\n")));
    assert_eq!(r.official_value(), json!({"emptyBkgBin": {"sr": [1]}}));
    assert_eq!(
        r.of("emptyBkgBin").map(|f| f.severity).collect::<Vec<_>>(),
        [Severity::Warning]
    );
    let r = run(&card("no_bkg_signals_only", &format!("{shapes}bin sr\nobservation -1\nbin sr sr\nprocess sig sigtiny\nprocess 0 -1\nrate -1 -1\n")));
    let small = json!({"sr": {"sigtiny": {"procrate": 0.003000000142492354, "sigrate_tot": 4.003000000142492}}});
    assert_eq!(
        r.official_value(),
        json!({"emptyBkgBin": {"sr": [1]}, "smallSignalProc": small})
    );
    // with autoMCStats too: the empty histogram has no bin error to be large
    let r = run(&card("no_bkg_auto", &format!("{shapes}bin ok\nobservation -1\nbin ok\nprocess sig\nprocess 0\nrate -1\n* autoMCStats 10\n")));
    assert_eq!(r.official_value(), json!({"emptyBkgBin": {"ok": [1]}}));
}

/// CombineHarvester takes the bin, process, process and rate lines for the process block only when all four have
/// the same number of words. A comment after the rates makes the rate line longer: it then reads no process and no
/// nuisance, says nothing, and a card without a process passes for a shape card, whose channel `a` (known from the
/// observation) has no background.
#[test]
fn an_unrecognised_process_block_leaves_the_official_tool_nothing() {
    let r = run(&card(
        "block_rate_comment",
        &COUNTING.replace("rate 2 8\n", "rate 2 8 # yields\n"),
    ));
    assert_eq!(r.official_value(), json!({"emptyBkgBin": {"a": [1]}}));
    assert!(r.shape_card);
    let f: Vec<_> = r.of("officialToolReadsDifferently").collect();
    assert_eq!(f.len(), 1, "{:#?}", r.findings);
    assert_eq!((f[0].severity, f[0].at.line), (Severity::Warning, Some(11)));
    assert!(
        f[0].message.contains("(here 3, 3, 3, 5)"),
        "{}",
        f[0].message
    );
    assert_eq!(count(&r, "officialToolStops"), 0);
    // the card as it is: a block, and nothing to say
    let r = run(&card("block_plain", COUNTING));
    assert_eq!(
        (
            count(&r, "officialToolReadsDifferently"),
            r.to_official_json().as_str(),
            r.shape_card
        ),
        (0, "null\n", false)
    );
}

/// A `param` line is a `Systematic` without a bin for CombineHarvester, so the bins of a shape card include one with
/// an empty name, which has no process: ValidateDatacards.py reports its bin 1 as empty of background. That is in
/// validation.json as the tool writes it, and an info here.
#[test]
fn a_param_line_adds_a_bin_without_a_name() {
    let r = ok_card("param_bin", "p1 param 1 0.1\n");
    assert_eq!(r.official_value(), json!({"emptyBkgBin": {"": [1]}}));
    let f: Vec<_> = r.of("emptyBkgBin").collect();
    assert_eq!((f.len(), f[0].severity), (1, Severity::Info));
    assert!(f[0].message.contains("artefact"), "{}", f[0].message);
    // not for a rateParam or an extArg, and a counting card has no such check
    assert_eq!(
        ok_card(
            "rate_param_bin",
            "alpha rateParam ok bkg 1\ne1 extArg 1.5\n"
        )
        .to_official_json(),
        "null\n"
    );
    assert_eq!(
        counting(
            "param_counting",
            "2",
            "lumi lnN 1.02 1.02\np1 param 1 0.1\n"
        )
        .to_official_json(),
        "null\n"
    );
    // a param line the tool stops on is no systematic
    let r = ok_card("param_bin_text", "p1 param 1 x\n");
    assert_eq!(
        (count(&r, "officialToolStops"), count(&r, "emptyBkgBin")),
        (1, 0)
    );
}

/// The first place the official tool stops on COUNTING followed by `tail`: (line, message).
fn tool_stops(name: &str, tail: &str) -> Vec<(Option<usize>, String)> {
    let r = run(&card(name, &format!("{COUNTING}{tail}")));
    r.of("officialToolStops")
        .map(|f| (f.at.line, f.message.clone()))
        .collect()
}

/// rateParam, extArg and param lines, which CombineHarvester keeps in a workspace of its own (`_rateParams`). It
/// holds the names of those lines only, each from the line that defines it on (an extArg from the start), and:
/// - a formula's arguments must all be in it already (`RooWorkspace::argSet` throws on any other name with ROOT
///   6.34, and nothing catches that), each counting once, with every `@k` among them and no parameter used by name
///   without being an argument;
/// - a formula under a name it holds already is not looked at; a number under the name of a formula crashes;
/// - an object of a workspace file is imported from `file:workspace`, the file looked for from the working
///   directory (cargo runs the tests from the package root); when that fails, the null pointer is used, unless
///   the name was there before;
/// - a `[lo,hi]` range is cast to numbers when splitting it at `[`, `]` and `,` gives four pieces.
///
/// Every row is a card ValidateDatacards.py was run on: the first list aborts or crashes there and writes no
/// validation.json, the second runs through.
#[test]
fn official_stops_on_rate_parameters() {
    let ws = "tests/vectors/validate/ws.root";
    let hists = "tests/vectors/validate/hists.root";
    // the name of the card, the lines after the lumi line (line 13), the line it stops on, a piece of the reason
    let stops: Vec<(&str, String, usize, &str)> = vec![
        (
            "rp_args_after",
            "alpha rateParam a b (@0*@1) beta,gamma\nbeta rateParam a s 1\ngamma rateParam a s 2\n"
                .into(),
            14,
            "no RooAbsArg named \"beta\"",
        ),
        (
            "rp_ghost_unused",
            "beta rateParam a s 1\nalpha rateParam a b @0*2 beta,ghost\n".into(),
            15,
            "no RooAbsArg named \"ghost\"",
        ),
        (
            "rp_number_and_ghost",
            "alpha rateParam a b 2.0 ghost\n".into(),
            14,
            "no RooAbsArg named \"ghost\"",
        ),
        (
            "rp_index_beyond",
            "beta rateParam a s 1\nalpha rateParam a b @0*@1 beta\n".into(),
            15,
            "@1 in a formula with 1 argument",
        ),
        (
            "rp_nuisance_arg",
            "alpha rateParam a b @0*2 lumi\n".into(),
            14,
            "no RooAbsArg named \"lumi\"",
        ),
        (
            "rp_range_text",
            "alpha rateParam a b 1 [x,y]\n".into(),
            14,
            "\"x\" is not a number",
        ),
        (
            "rp_ws_no_file",
            "alpha rateParam a b nofile.root:w\n".into(),
            14,
            "ERROR opening file nofile.root",
        ),
        (
            "rp_ws_no_workspace",
            format!("alpha rateParam a b {ws}:nope\n"),
            14,
            "No object named nope in file",
        ),
        (
            "rp_ws_three_names",
            format!("alpha rateParam a b {ws}:w:alpha\n"),
            14,
            "ERROR in file specification",
        ),
        (
            "rp_ws_not_a_workspace",
            format!("alpha rateParam a b {hists}:ok\n"),
            14,
            "or object is not a RooWorkspace",
        ),
        (
            "rp_param_after",
            "alpha rateParam a b @0*2 p1\np1 param 1 0.1\n".into(),
            14,
            "no RooAbsArg named \"p1\"",
        ),
        (
            "rp_named_not_listed",
            "beta rateParam a s 1\ngamma rateParam a s 2\nalpha rateParam a b beta*2 gamma\n"
                .into(),
            16,
            "beta is used in the formula by name",
        ),
        (
            "rp_trailing_comma",
            "beta rateParam a s 1\nalpha rateParam a b @0*2 beta,\n".into(),
            15,
            "no RooAbsArg named \"\"",
        ),
        (
            "rp_formula_then_value",
            "beta rateParam a s 1\nalpha rateParam a b (@0) beta\nalpha rateParam a s 1\n".into(),
            16,
            "alpha is a formula rateParam already",
        ),
        (
            "rp_formula_then_param",
            "beta rateParam a s 1\nalpha rateParam a b (@0) beta\nalpha param 1 0.1\n".into(),
            16,
            "alpha is a formula rateParam already",
        ),
        (
            "rp_repeated_argument",
            "beta rateParam a s 1\nalpha rateParam a b @0*@1 beta,beta\n".into(),
            15,
            "@1 in a formula with 1 argument",
        ),
        (
            "rp_open_bracket",
            "beta rateParam a s 1\nalpha rateParam a b (@0 beta\n".into(),
            15,
            "brackets of the formula do not close",
        ),
        (
            "rp_param_three_words",
            "p1 param 1\nalpha rateParam a b @0*2 p1\n".into(),
            15,
            "no RooAbsArg named \"p1\"",
        ),
        (
            "rp_ext_range_text",
            "e1 extArg 1.5 [x,y]\n".into(),
            14,
            "\"x\" is not a number",
        ),
        (
            "rp_ext_no_colon",
            "e1 extArg abc\n".into(),
            14,
            "not file:workspace",
        ),
        (
            "rp_ext_ws_no_file",
            "e1 extArg nofile.root:w\n".into(),
            14,
            "ERROR opening file nofile.root",
        ),
        (
            "rp_ext_four_words",
            "alpha rateParam a b @0*2 e1\ne1 extArg 1.5 [0,3]\n".into(),
            15,
            "Systematic type extArg not supported",
        ),
        (
            "rp_four_words",
            "alpha rateParam a b\n".into(),
            14,
            "Systematic type rateParam not supported",
        ),
    ];
    for (name, tail, line, why) in &stops {
        let found = tool_stops(name, tail);
        assert!(!found.is_empty(), "{name}: no stop");
        assert_eq!(found[0].0, Some(*line), "{name}: {}", found[0].1);
        assert!(found[0].1.contains(why), "{name}: {}", found[0].1);
    }
    let fine: Vec<(&str, String)> = vec![
        ("rp_args_before", "beta rateParam a s 1\ngamma rateParam a s 2\nalpha rateParam a b (@0*@1) beta,gamma\n".into()),
        ("rp_named", "beta rateParam a s 1\nalpha rateParam a b beta*2 beta\n".into()),
        ("rp_param_arg", "p1 param 1 0.1\nalpha rateParam a b @0*2 p1\n".into()),
        ("rp_ext_after", "alpha rateParam a b @0*2 e1\ne1 extArg 1.5\n".into()),
        ("rp_range_three", "alpha rateParam a b 1 [0,2,3]\n".into()),
        ("rp_ws", format!("alpha rateParam a b {ws}:w\n")),
        ("rp_seven_words", "alpha rateParam a b 1.0 extra1 extra2\n".into()),
        ("rp_text_and_range", "alpha rateParam a b one [0,2]\n".into()),
        ("rp_value_then_formula", "beta rateParam a s 1\nalpha rateParam a b 1\nalpha rateParam a s (@0) beta\n".into()),
        ("rp_formula_twice", "beta rateParam a s 1\nalpha rateParam a b (@0) beta\nalpha rateParam a s (@0*@1) ghost\n".into()),
        ("rp_value_then_ws_no_file", "alpha rateParam a s 1\nalpha rateParam a b nofile.root:w\n".into()),
        ("rp_repeated_argument_once", "beta rateParam a s 1\nalpha rateParam a b @0*2 beta,beta\n".into()),
        ("rp_functions", "beta rateParam a s 1\nalpha rateParam a b TMath::Sqrt(@0)+exp(0)+max(1.,@0) beta\n".into()),
        ("rp_ws_then_formula", format!("alpha rateParam a b {ws}:w\nalpha rateParam a s (@0) ghost\n")),
        ("rp_ws_then_value", format!("alpha rateParam a b {ws}:w\nalpha rateParam a s 3\n")),
        ("rp_name_and_index", "beta rateParam a s 1\ngamma rateParam a s 2\nalpha rateParam a b beta*@1 beta,gamma\n".into()),
        ("rp_ext_then_value", "e1 extArg 1.5\ne1 rateParam a b 2\n".into()),
        ("rp_no_match", "alpha rateParam zz b 1\n".into()),
        ("rp_exponents", "e rateParam a s 1\nalpha rateParam a b 1e-3*@0+2.5E2 e\n".into()),
        ("rp_ext_ws_formula", format!("alpha extArg {ws}:w\nq rateParam a b @0*2 alpha\n")),
    ];
    for (name, tail) in &fine {
        assert_eq!(tool_stops(name, tail), [], "{name}");
    }
    // a param line above the process block is not read at all
    let r = run(&card(
        "rp_param_above",
        &format!(
            "{}alpha rateParam a b @0*2 p1\n",
            COUNTING.replace("bin a a\n", "p1 param 1 0.1\nbin a a\n")
        ),
    ));
    let f: Vec<_> = r.of("officialToolStops").collect();
    assert_eq!((f.len(), f[0].at.line), (1, Some(15)));
    assert!(
        f[0].message.contains("no RooAbsArg named \"p1\""),
        "{}",
        f[0].message
    );
    // both failures of a line that has two are said, in the order the tool comes to them
    let found = tool_stops("rp_ext_range_text_twice", "e1 extArg 1.5 [x,y]\n");
    assert_eq!(found.len(), 2);
    assert!(
        found[1].1.contains("Systematic type extArg not supported"),
        "{}",
        found[1].1
    );
}

/// Processes whose shapes are in a RooWorkspace, read with hep-root. CombineHarvester takes the rate of a RooDataHist
/// from its sum of entries, not from the rate line (its -1 included): in ws.root 6.5 for sig and 0.001f summed in
/// double for sigtiny, so ValidateDatacards.py reports sigtiny as a small signal. An extArg of that workspace is taken
/// from the copy the shapes line loaded, wherever the tool is run from.
#[test]
fn processes_in_a_workspace_take_its_rates() {
    let text = "imax *\njmax *\nkmax *\nshapes * * ws.root w:$PROCESS\nbin ok\nobservation -1\nbin ok ok ok\nprocess sig sigtiny bkg\nprocess 0 -1 1\nrate -1 -1 -1\n";
    let small = json!({"smallSignalProc": {"ok": {"sigtiny": {"procrate": 0.0010000000474974513, "sigrate_tot": 6.5010000000474975}}}});
    for (name, tail) in [
        ("ws_processes", ""),
        ("ws_ext_arg", "alpha extArg ws.root:w\n"),
    ] {
        let r = run(&card_ws(name, &format!("{text}{tail}")));
        assert_eq!(r.official_value(), small, "{name}");
        assert_eq!(
            (
                count(&r, "workspaceNotEvaluated"),
                count(&r, "officialToolStops"),
                r.shape_card
            ),
            (0, 0, false),
            "{name}: {:#?}",
            r.findings
        );
    }
    // a name that is no RooWorkspace in the file stops the tool at the shapes line
    let r = run(&card_ws(
        "ws_other_name",
        &text.replace("w:$PROCESS", "v:$PROCESS"),
    ));
    let f: Vec<_> = r.of("officialToolStops").collect();
    assert_eq!((f.len(), f[0].at.line), (1, Some(4)));
    assert!(
        f[0].message.contains("Workspace not found in file"),
        "{}",
        f[0].message
    );
}

/// `card`, with ws_pdf.root and ws_unread.root (tests/vectors/validate/make_pdf_workspace_fixture.C) next to it.
fn card_pdf(name: &str, text: &str) -> String {
    let path = card(name, text);
    for f in ["ws_pdf.root", "ws_unread.root"] {
        std::fs::copy(vectors(f), PathBuf::from(&path).with_file_name(f)).unwrap();
    }
    path
}

const WS_HEAD: &str = "imax *\njmax *\nkmax *\n";

/// A card of ws_pdf.root: the shapes lines, then one channel `ok` with these processes (the first a signal of id 0,
/// the last a background, those between signals of ids -1, -2, ...) and rates.
fn pdf_card(name: &str, shapes: &str, procs: &[&str], rates: &[&str], tail: &str) -> Report {
    let n = procs.len();
    let ids: Vec<String> = (0..n)
        .map(|i| {
            if i + 1 == n {
                "1".to_string()
            } else {
                format!("-{i}")
            }
        })
        .collect();
    let ids: Vec<String> = ids
        .into_iter()
        .map(|i| if i == "-0" { "0".into() } else { i })
        .collect();
    let text = format!(
        "{WS_HEAD}{shapes}bin ok\nobservation -1\nbin {}\nprocess {}\nprocess {}\nrate {}\n{tail}",
        vec!["ok"; n].join(" "),
        procs.join(" "),
        ids.join(" "),
        rates.join(" ")
    );
    run(&card_pdf(name, &text))
}

fn small(process: &str, procrate: f64, total: f64) -> serde_json::Value {
    json!({"smallSignalProc": {"ok": {process: {"procrate": procrate, "sigrate_tot": total}}}})
}

/// The rate CombineHarvester gives a process of a workspace (`LoadShapes(Process*)`, `Process::rate()`), each case
/// a card ValidateDatacards.py was run on with these results:
/// - a pdf keeps the rate line's value (-1 too), times the value of a RooRealVar `<pdf>_norm` (looked up even when
///   the pdf itself is not there, which is allowed); a RooDataHist's sum of entries, a RooDataSet's (its entries
///   without weights) is multiplied by its `_norm` the same way;
/// - a `param` or `rateParam` line named after that variable sets it (`Parameter::set_val`), clipped to its range,
///   an `extArg` line, read before the processes, does not;
/// - with a systematics pattern on its shapes line a pdf's normalisation is looked for under that pattern instead,
///   `$SYSTEMATIC` left in it, so not found;
/// - a RooRealVar of the name is a "pdf" too, a RooCategory is nothing, and `$MASS` in the name is the mass.
#[test]
fn rates_of_workspace_processes() {
    let w = "shapes * * ws_pdf.root w:$PROCESS\n";
    let pdfs = ["sig2pdf", "sigpdf", "bkgpdf"];
    let one = ["1", "1", "1"];
    assert_eq!(
        pdf_card("wp_norm", w, &pdfs, &one, "").official_value(),
        small("sigpdf", 0.0001, 6.0001)
    );
    assert_eq!(
        pdf_card(
            "wp_norm_param",
            w,
            &pdfs,
            &one,
            "sigpdf_norm param 0.3 0.1\n"
        )
        .to_official_json(),
        "null\n"
    );
    assert_eq!(
        pdf_card(
            "wp_norm_rate_param",
            w,
            &pdfs,
            &one,
            "sigpdf_norm rateParam ok bkgpdf 0.3\n"
        )
        .to_official_json(),
        "null\n"
    );
    assert_eq!(
        pdf_card(
            "wp_norm_ext_arg",
            w,
            &pdfs,
            &one,
            "sigpdf_norm extArg 0.3\n"
        )
        .official_value(),
        small("sigpdf", 0.0001, 6.0001)
    );
    let clip = pdf_card(
        "wp_norm_clipped",
        w,
        &["sig2pdf", "sigclip", "bkgpdf"],
        &one,
        "sigclip_norm param 0.5 0.1\n",
    );
    assert_eq!(clip.official_value(), small("sigclip", 0.0003, 6.0003));
    assert_eq!(
        pdf_card("wp_rate_minus", w, &pdfs, &["-1", "-1", "-1"], "").official_value(),
        small("sig2pdf", -6.0, -6.0001)
    );
    let patterned = "shapes * * ws_pdf.root w:$PROCESS w:$PROCESS_$SYSTEMATIC\n";
    assert_eq!(
        pdf_card("wp_norm_pattern", patterned, &pdfs, &one, "").to_official_json(),
        "null\n"
    );
    assert_eq!(
        pdf_card(
            "wp_missing_norm",
            w,
            &["sig", "ghost", "bkg"],
            &["1", "1", "1"],
            ""
        )
        .to_official_json(),
        "null\n"
    );
    assert_eq!(
        pdf_card("wp_datahist_norm", w, &["sig", "sigx", "bkg"], &one, "").official_value(),
        small("sigx", 0.002, 6.502)
    );
    let ds = pdf_card(
        "wp_dataset",
        w,
        &["sig", "sigds", "sigx", "bkg"],
        &["1", "1", "1", "1"],
        "",
    );
    assert_eq!(ds.official_value(), small("sigx", 0.002, 9.502));
    let r = pdf_card(
        "wp_variable_category",
        w,
        &["sig", "sigvar", "cat", "bkg"],
        &["1", "0.001", "0.002", "1"],
        "",
    );
    let both = json!({"smallSignalProc": {"ok": {"cat": {"procrate": 0.002, "sigrate_tot": 6.503}, "sigvar": {"procrate": 0.001, "sigrate_tot": 6.503}}}});
    assert_eq!(r.official_value(), both);
    let mass = "shapes sigm * ws_pdf.root w:sig$MASS\nshapes * * ws_pdf.root w:$PROCESS\n";
    let r = pdf_card(
        "wp_mass",
        mass,
        &["sig2pdf", "sigm", "bkg"],
        &["1", "0.001", "1"],
        "",
    );
    // there is no sig120: the card's rate stays
    assert_eq!(r.official_value(), small("sigm", 0.001, 6.001));
    for r in [&clip, &ds] {
        assert_eq!(
            (
                count(r, "workspaceNotEvaluated"),
                count(r, "officialToolStops")
            ),
            (0, 0),
            "{:#?}",
            r.findings
        );
    }
}

/// The `value_u` and `value_d` of a shape systematic on a process of a workspace (`LoadShapes(Systematic*)`,
/// `Systematic::set_data`): the nominal and the Up and Down RooDataHists are taken from the workspace of the
/// systematics pattern, the ratios of their sums of entries set both; without a pattern nothing is found (allowed) and
/// the card's 1 and 0 stay, so the Down side is empty; `shape?` becomes an lnN with the ratios.
#[test]
fn shape_systematics_of_workspace_processes() {
    let patterned = "shapes * * ws_pdf.root w:$PROCESS w:$PROCESS_$SYSTEMATIC\n";
    let r = pdf_card(
        "wp_shape_ratios",
        patterned,
        &["sig", "bkg"],
        &["1", "1"],
        "big shape - 1\n",
    );
    assert_eq!(
        r.official_value(),
        json!({"largeNormEff": {"big": {"ok": {"bkg": {"value_d": 0.5, "value_u": 1.5}}}}})
    );
    let r = pdf_card(
        "wp_shapeq_ratios",
        patterned,
        &["sig", "bkg"],
        &["1", "1"],
        "big shape? - 1\n",
    );
    assert_eq!(
        r.official_value(),
        json!({"largeNormEff": {"big": {"ok": {"bkg": {"value_d": 0.5, "value_u": 1.5}}}}})
    );
    let r = pdf_card(
        "wp_shape_zero_up",
        patterned,
        &["sig", "bkg"],
        &["1", "1"],
        "zero shape - 1\n",
    );
    let zero = json!({"bkg": {"value_d": 0.5, "value_u": 0.0}});
    assert_eq!(
        r.official_value(),
        json!({"emptySystematicShape": {"zero": {"ok": zero}}, "largeNormEff": {"zero": {"ok": zero}}})
    );
    let r = pdf_card(
        "wp_shape_no_pattern",
        "shapes * * ws_pdf.root w:$PROCESS\n",
        &["sig", "bkg"],
        &["1", "1"],
        "big shape - 1\n",
    );
    let card_numbers = json!({"bkg": {"value_d": 0.0, "value_u": 1.0}});
    assert_eq!(
        r.official_value(),
        json!({"emptySystematicShape": {"big": {"ok": card_numbers}}, "largeNormEff": {"big": {"ok": card_numbers}}})
    );
    // the nominal comes from the systematics' workspace too: 57 and 19 over wsys's 76
    let r = pdf_card(
        "wp_shape_other_workspace",
        "shapes * * ws_pdf.root w:$PROCESS wsys:$PROCESS_$SYSTEMATIC\n",
        &["sig", "bkg"],
        &["1", "1"],
        "big shape - 1\n",
    );
    assert_eq!(
        r.official_value(),
        json!({"largeNormEff": {"big": {"ok": {"bkg": {"value_d": 0.25, "value_u": 0.75}}}}})
    );
}

/// Where CombineHarvester stops on a workspace: a data_obs that is not a dataset of it (an embedded one is not seen,
/// a pdf is no data), a systematics pattern whose workspace is not in the file (or that has no `:`, which names the
/// workspace ""), and a `rateParam` or `extArg` whose object the workspace does not own as a RooAbsArg (a dataset is
/// imported as data and leaves none). Each is a card ValidateDatacards.py stopped or crashed on.
#[test]
fn official_stops_on_workspaces() {
    let w = "shapes * * ws_pdf.root w:$PROCESS\n";
    let cases: Vec<(&str, String, &str, usize, &str)> = vec![
        (
            "wp_data_missing",
            format!("shapes data_obs * ws_pdf.root w:nodata\n{w}"),
            "",
            7,
            "RooAbsData not found in workspace",
        ),
        (
            "wp_data_embedded",
            format!("shapes data_obs * ws_pdf.root w:data_emb\n{w}"),
            "",
            7,
            "RooAbsData not found in workspace",
        ),
        (
            "wp_data_pdf",
            format!("shapes data_obs * ws_pdf.root w:sigpdf\n{w}"),
            "",
            7,
            "RooAbsData not found in workspace",
        ),
        (
            "wp_syst_no_colon",
            "shapes * * ws_pdf.root w:$PROCESS $PROCESS_$SYSTEMATIC\n".into(),
            "",
            4,
            "Workspace not found in file",
        ),
        (
            "wp_syst_missing",
            "shapes * * ws_pdf.root w:$PROCESS nows:$PROCESS_$SYSTEMATIC\n".into(),
            "",
            4,
            "Workspace not found in file",
        ),
        (
            "wp_rate_param_missing",
            w.into(),
            "beta rateParam ok bkg tests/vectors/validate/ws_pdf.root:w\n",
            11,
            "No RooAbsArg or RooAbsData object named beta",
        ),
        (
            "wp_rate_param_dataset",
            w.into(),
            "sig rateParam ok bkg tests/vectors/validate/ws_pdf.root:w\n",
            11,
            "is a RooDataHist",
        ),
        (
            "wp_ext_arg_missing",
            w.into(),
            "e2 extArg tests/vectors/validate/ws_pdf.root:w\n",
            11,
            "No RooAbsArg or RooAbsData object named e2",
        ),
        // the workspace the shapes line loaded does not have it: imported from the file as written after all, which
        // is looked for from the working directory (the package root, for cargo)
        (
            "wp_ext_arg_missing_store",
            w.into(),
            "e2 extArg ws_pdf.root:w\n",
            11,
            "ERROR opening file ws_pdf.root",
        ),
    ];
    for (name, shapes, tail, line, why) in &cases {
        let r = pdf_card(name, shapes, &["sig", "bkg"], &["1", "1"], tail);
        let f: Vec<_> = r.of("officialToolStops").collect();
        assert!(!f.is_empty(), "{name}: no stop");
        assert_eq!(f[0].at.line, Some(*line), "{name}: {}", f[0].message);
        assert!(f[0].message.contains(why), "{name}: {}", f[0].message);
    }
    // what the workspace does own: a variable, from the file or from the copy a shapes line loaded
    for (name, tail) in [
        (
            "wp_rate_param_var",
            "alpha rateParam ok bkg tests/vectors/validate/ws_pdf.root:w\n",
        ),
        ("wp_ext_arg_var", "alpha extArg ws_pdf.root:w\n"),
    ] {
        let r = pdf_card(name, w, &["sig", "bkg"], &["1", "1"], tail);
        assert_eq!(
            count(&r, "officialToolStops"),
            0,
            "{name}: {:#?}",
            r.findings
        );
    }
}

/// What is not worked out from a workspace is said, never guessed: a workspace hep-root does not read (ws_unread.root,
/// a RooRealVar with a RooParamBinning), a normalisation that is a function, a "pdf" that is a function of the
/// observable (CombineHarvester multiplies the rate by its integral). Each is a `workspaceNotEvaluated` info naming
/// the reason, and the checks that need the number are skipped: ValidateDatacards.py writes nothing on the first two
/// cards below, and on the third reports sigfun (rate 1 times the integral 0.001) as a small signal, which is not
/// reported here.
#[test]
fn what_is_not_read_in_a_workspace_is_said() {
    let r = pdf_card(
        "wp_unread",
        "shapes * * ws_unread.root w:$PROCESS\n",
        &["sig", "bkg"],
        &["1", "1"],
        "alpha extArg ws_unread.root:w\n",
    );
    assert_eq!(
        (
            r.to_official_json().as_str(),
            count(&r, "officialToolStops")
        ),
        ("null\n", 0)
    );
    let notes: Vec<_> = r.of("workspaceNotEvaluated").collect();
    // data_obs, the extArg, both processes
    assert_eq!(notes.len(), 4, "{notes:#?}");
    assert!(
        notes
            .iter()
            .all(|f| f.severity == Severity::Info && f.message.contains("RooParamBinning")),
        "{notes:#?}"
    );
    assert_eq!(
        at(&r, "workspaceNotEvaluated")[2..],
        [t("ok", "sig", ""), t("ok", "bkg", "")]
    );
    let r = pdf_card(
        "wp_norm_formula",
        "shapes * * ws_pdf.root w:$PROCESS\n",
        &["sig2pdf", "sigform", "bkgpdf"],
        &["1", "1", "1"],
        "",
    );
    assert_eq!(r.to_official_json(), "null\n");
    let notes: Vec<_> = r.of("workspaceNotEvaluated").collect();
    assert_eq!(notes.len(), 1);
    assert!(
        notes[0].message.contains("sigform_norm is a RooFormulaVar"),
        "{}",
        notes[0].message
    );
    let r = pdf_card(
        "wp_function",
        "shapes * * ws_pdf.root w:$PROCESS\n",
        &["sig", "sigfun", "bkg"],
        &["1", "1", "1"],
        "",
    );
    assert_eq!(r.to_official_json(), "null\n");
    assert_eq!(at(&r, "workspaceNotEvaluated"), [t("ok", "sigfun", "")]);
}

/// A rateParam formula comes with its arguments: Combine takes the value of a line of five words, and of a line that
/// ends in a range, for a number, and stops where it is none.
#[test]
fn a_rate_param_formula_without_arguments_is_an_error() {
    for line in ["f rateParam a b (2.0)", "f rateParam a b (@0*2) [0,5]"] {
        let r = counting(
            "formula_alone",
            "*",
            &format!("lumi lnN 1.02 1.02\n{line}\n"),
        );
        assert!(
            r.of("badSyntax").any(|f| f
                .message
                .contains("is not a number, and a formula needs its arguments after it")),
            "{line}"
        );
        assert!(r.has_errors(), "{line}");
    }
    let fine = counting(
        "formula_args",
        "*",
        "lumi lnN 1.02 1.02\nk extArg 3\nf rateParam a b (@0*2.0) k\n",
    );
    assert_eq!(count(&fine, "badSyntax"), 0);
}

/// What stops Combine's reader on a gmN or an autoMCStats line is an error at the line: a count that Python's
/// `int()` does not read or that is below 0, a channel the card does not have, a fourth number; and an autoMCStats
/// line that covers a channel whose shapes line says FAKE, where Combine has no observable for the parameters.
#[test]
fn gmn_and_automcstats_lines_that_stop_combine() {
    let lines = [
        (
            "gmn_fraction",
            "cr gmN 2.5 - 4",
            "badNumber",
            "gmN cr: N must be a whole number, 0 or more",
        ),
        (
            "gmn_point",
            "cr gmN 2.0 - 4",
            "badNumber",
            "gmN cr: N must be a whole number, 0 or more",
        ),
        (
            "gmn_negative",
            "cr gmN -1 - 2",
            "badNumber",
            "gmN cr: N must be a whole number, 0 or more",
        ),
        (
            "auto_channel",
            "zz autoMCStats 25",
            "unknownName",
            "autoMCStats: no such channel 'zz'",
        ),
        (
            "auto_words",
            "* autoMCStats 0 1 1 7",
            "badSyntax",
            "autoMCStats takes: channel autoMCStats threshold",
        ),
    ];
    for (name, line, rule, message) in lines {
        let r = counting(name, "*", &format!("lumi lnN 1.02 1.02\n{line}\n"));
        assert!(
            r.of(rule).any(|f| f.message.contains(message)),
            "{line}: {:#?}",
            r.findings
        );
        assert!(r.has_errors(), "{line}");
    }
    assert_eq!(
        count(
            &counting("gmn_whole", "*", "lumi lnN 1.02 1.02\ncr gmN 4 - 2\n"),
            "badNumber"
        ),
        0
    );

    let fake = COUNTING
        .replace("---\nbin a\n", "---\nshapes * * FAKE\n---\nbin a\n")
        .replace("kmax 1", "kmax *");
    let r = run(&card("auto_fake", &format!("{fake}* autoMCStats 0\n")));
    let found: Vec<_> = r.of("autoMcStatsWithoutHistograms").collect();
    assert_eq!(found.len(), 1, "{:#?}", r.findings);
    assert!(
        found[0].message.contains(
            "autoMCStats on channel a, which has no histograms (shapes FAKE): Combine stops there"
        ) && r.has_errors()
    );
    assert_eq!(
        (found[0].at.channel.as_deref(), found[0].at.line),
        (Some("a"), Some(16))
    );
    assert_eq!(
        count(
            &run(&card("auto_fake_none", &fake)),
            "autoMcStatsWithoutHistograms"
        ),
        0
    );
    // without a shapes line the card is a counting experiment, and Combine passes the line over
    let r = run(&card(
        "auto_counting",
        &format!("{}* autoMCStats 0\n", COUNTING.replace("kmax 1", "kmax *")),
    ));
    assert_eq!(count(&r, "autoMcStatsWithoutHistograms"), 0);
    assert!(!r.has_errors(), "{:#?}", r.findings);
}
