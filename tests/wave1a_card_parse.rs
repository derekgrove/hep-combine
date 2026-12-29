//! Wave 1A `card-parse` regression suite covering:
//! - `CARD-03`: Signal/background consistency across bins and no-signal rejection (`ParseOptions`)
//! - `CARD-05`: File-order execution of `nuisance edit` directives
//! - `CARD-06`: `combine-cards --xc` / `--ic` matching `b_in` only (never output prefixed name)
//! - `CARD-07`: Asymmetric `lnN` `nuisance edit flip` (`kappaLow < 1` / `kappaLow > 1`) + extensions
//! - `CARD-08`: Formula `@N` bounds validation in datacard parser and defensive `formula::Expr` eval
//! - `CARD-09`: `imax`, `jmax`, `kmax` validation (with `nuisance edit` bypass and zero-rate decrement)
//! - `CARD-10`: Zero-background bin rejection (`allow_no_background`) and zero-rate systematic pruning
//! - `CARD-11`: Duplicate `shapes` line rejection (`Duplicate definition`)
//! - `CARD-12`: Strict `rateParam` `[lo,hi]` brackets, asymmetric `param` `-x/+y` prefixes, negative rates kept
//! - `CARD-13`: Formula AST node cap (`MAX_FORMULA_NODES`) preventing stack overflow on flat chains
//! - `CARD-15`: Multi-dash placeholders (`--`, `---`) in `lnN` / `lnU`
//! - `CARD-16`: Snapshot rejection of non-finite parameter values while preserving `±inf` bounds
//! - `CARD-17`: `card_to_csv` full round-trip precision for small rates and kappas `< 5e-7`
//! - `CARD-18`: O(S) `format_datacard` scaling with large systematic counts
//! - `INF-02`: Negative observation rejection (`obs < 0 && obs != -1`)

use std::path::PathBuf;

use hep_combine::cards::combine_cards::{combine_datacards, format_datacard, CombineCardsOptions};
use hep_combine::cards::tools::{card_to_csv, card_to_records_json};
use hep_combine::datacard::{self, ParseOptions};
use hep_combine::formula::{self, MAX_FORMULA_NODES};
use hep_combine::model::Model;
use hep_combine::snapshot::Snapshot;

fn close(a: f64, b: f64, tol: f64) -> bool {
    (a - b).abs() <= tol * a.abs().max(b.abs()).max(1.0)
}

fn temp_path(name: &str) -> PathBuf {
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    std::env::temp_dir().join(format!(
        "hep_combine_wave1a_{name}_{}_{nanos}.json",
        std::process::id()
    ))
}

// ============================================================================
// CARD-08: Formula @N out-of-bounds validation (no panic)
// ============================================================================

#[test]
fn card08_formula_arg_oob_returns_err_in_datacard_and_formula() {
    // Exact repro/lead/abcd.txt
    let abcd = "\
imax 4
jmax 1
kmax *
---------------
bin A B C D
observation 40 100 200 52
---------------
bin A A B B C C D D
process sig qcd sig qcd sig qcd sig qcd
process 0 1 0 1 0 1 0 1
rate 5 1 0.1 1 0.1 1 0.1 1
---------------
nB rateParam B qcd 100 [0,1000]
nC rateParam C qcd 200 [0,1000]
nA rateParam A qcd 40 [0,1000]
nD rateParam D qcd (@0*@1/@2) nB,nC
";
    let err = datacard::parse("abcd.txt", abcd).unwrap_err();
    assert!(
        err.0.contains("@2") && err.0.contains("2 argument"),
        "expected @2 out-of-bounds error, got: {err}"
    );

    // Exact repro/datacard-frontend/t1/argidx.txt
    let argidx = "\
imax 1
jmax 1
kmax *
---
bin b1
observation 10
---
bin b1 b1
process sig bkg
process 0 1
rate 2 8
---
lumi lnN 1.02 1.02
f rateParam b1 bkg (@0*@3) lumi
";
    let err2 = datacard::parse("argidx.txt", argidx).unwrap_err();
    assert!(
        err2.0.contains("@3") && err2.0.contains("1 argument"),
        "expected @3 out-of-bounds error, got: {err2}"
    );

    // Defensive checks directly on `formula::Expr`: never panic on short `args`
    let expr = formula::parse("(@0*@1/@2)").unwrap();
    expr.check().unwrap();
    assert!(expr.check_args(2).is_err());
    assert!(expr.check_args(3).is_ok());
    assert!(expr.try_eval_value(&[1.0, 2.0]).is_err());
    assert!(expr.try_eval(&[1.0, 2.0], Some(0)).is_err());
    assert!(expr.try_eval_grad(&[1.0, 2.0]).is_err());

    assert!(expr.eval_value(&[1.0, 2.0]).is_nan());
    let (v_e, d_e) = expr.eval(&[1.0, 2.0], Some(0));
    assert!(v_e.is_nan() && d_e.is_nan());
    let (v_g, g_g) = expr.eval_grad(&[1.0, 2.0]);
    assert!(v_g.is_nan() && g_g.iter().all(|x| x.is_nan()));
}

// ============================================================================
// CARD-13: Formula AST node cap across all binary operator chains
// ============================================================================

#[test]
fn card13_formula_node_cap_prevents_stack_overflow_on_huge_flat_chains() {
    // 400,000-term flat sum (exact CARD-13 repro) must return Err without stack overflow
    let huge_sum = vec!["@0"; 400_000].join("+");
    let err = formula::parse(&huge_sum).unwrap_err();
    assert!(
        err.contains("node count"),
        "expected node count limit error, got: {err}"
    );

    // All flat binary operator families are bounded by MAX_FORMULA_NODES
    for op in [
        "+", "-", "*", "/", "&&", "||", "==", "!=", "<", "<=", ">", ">=",
    ] {
        let chain = vec!["@0"; MAX_FORMULA_NODES / 2 + 10].join(op);
        let e = formula::parse(&chain).unwrap_err();
        assert!(
            e.contains("node count"),
            "operator '{op}' bypassed node cap: {e}"
        );
    }

    // A large but legal formula just below MAX_FORMULA_NODES parses, evaluates, and drops safely
    // even on a constrained 2 MiB worker thread stack.
    let handle = std::thread::Builder::new()
        .stack_size(2 * 1024 * 1024)
        .spawn(|| {
            let n_terms = 1500; // 2*1500 - 1 = 2999 AST nodes < MAX_FORMULA_NODES
            let ok_sum = vec!["@0"; n_terms].join("+");
            let e = formula::parse(&ok_sum).expect("below MAX_FORMULA_NODES parses");
            e.check().unwrap();
            assert_eq!(e.max_arg(), Some(0));
            assert!(close(e.eval_value(&[1.5]), 1.5 * n_terms as f64, 1e-12));
            let (v, g) = e.eval_grad(&[1.5]);
            assert!(close(v, 1.5 * n_terms as f64, 1e-12));
            assert!(close(g[0], n_terms as f64, 1e-12));
        })
        .unwrap();
    handle.join().unwrap();
}

// ============================================================================
// CARD-03: Signal/background consistency and no-signal rejection
// ============================================================================

#[test]
fn card03_sig_bkg_consistency_and_no_signal_check() {
    // Exact repro/datacard-frontend/t1/sigbkg.txt
    let sigbkg = "\
imax 2
jmax *
kmax *
---
bin b1 b2
observation 10 12
---
bin b1 b1 b2 b2
process sig X X bkg
process 0 1 0 1
rate 2 8 3 9
---
lumi lnN 1.02 1.02 1.02 1.02
";
    let err_sb = datacard::parse("sigbkg.txt", sigbkg).unwrap_err();
    assert!(
        err_sb.0.contains("X") && err_sb.0.contains("signal") && err_sb.0.contains("background"),
        "expected sig/bkg conflict error, got: {err_sb}"
    );
    // Conflict is also rejected in `parse_raw`
    assert!(datacard::parse_raw("sigbkg.txt", sigbkg).is_err());

    // Exact repro/datacard-frontend/t1/nosig.txt
    let nosig = "\
imax 1
jmax 1
kmax *
---
bin b1
observation 10
---
bin b1 b1
process bkgA bkgB
process 1 2
rate 2 8
---
lumi lnN 1.02 1.02
";
    let err_ns = datacard::parse("nosig.txt", nosig).unwrap_err();
    assert!(
        err_ns.0.contains("no signal"),
        "expected no-signal error, got: {err_ns}"
    );
    // Allowed with `allow_no_signal: true` and in `parse_raw`
    let ok_ns = datacard::parse_with_options(
        "nosig.txt",
        nosig,
        ParseOptions {
            allow_no_signal: true,
            ..Default::default()
        },
    )
    .unwrap();
    assert!(ok_ns.signals.is_empty());
    assert!(datacard::parse_raw("nosig.txt", nosig).is_ok());
}

// ============================================================================
// CARD-09: imax, jmax, kmax validation
// ============================================================================

#[test]
fn card09_header_count_validation_and_combine_exceptions() {
    let imax_bad = "\
imax 3
jmax 1
kmax *
---
bin b1
observation 10
---
bin b1 b1
process sig bkg
process 0 1
rate 2 8
---
lumi lnN 1.02 1.02
bkgn lnN - 1.10
";
    assert!(datacard::parse("imax.txt", imax_bad)
        .unwrap_err()
        .0
        .contains("imax"));

    let jmax_bad = imax_bad.replace("imax 3\njmax 1", "imax 1\njmax 4");
    assert!(datacard::parse("jmax.txt", &jmax_bad)
        .unwrap_err()
        .0
        .contains("jmax"));

    let kmax_bad = imax_bad.replace("imax 3\njmax 1\nkmax *", "imax 1\njmax 1\nkmax 5");
    assert!(datacard::parse("kmax.txt", &kmax_bad)
        .unwrap_err()
        .0
        .contains("kmax"));

    // `check_counts: false` skips header count checks
    assert!(datacard::parse_with_options(
        "kmax.txt",
        &kmax_bad,
        ParseOptions {
            check_counts: false,
            ..Default::default()
        }
    )
    .is_ok());

    // `kmax` counts ONLY lnN/lnU/gmN/shape*/param/constr (NOT rateParam/flatParam/extArg/discrete/group/autoMCStats)
    let mixed_kmax = "\
imax 1
jmax 1
kmax 3
---
bin b1
observation 10
---
bin b1 b1
process sig bkg
process 0 1
rate 2 8
---
lumi lnN 1.02 1.02
sf rateParam b1 bkg 1.0 [0.2,3.0]
sf param 1.0 0.1
aux extArg 0.5 [0,2]
ghost flatParam
cat discrete
reg constr (@0-1.0) sf 0.5
g_all group = lumi sf
b1 autoMCStats 10 0 1
";
    assert!(datacard::parse("mixed_kmax.txt", mixed_kmax).is_ok());

    // `nuisance edit` disables the kmax check (`DatacardParser.py:566-567`)
    let with_edit = "\
imax 1
jmax 1
kmax 99
---
bin b1
observation 10
---
bin b1 b1
process sig bkg
process 0 1
rate 2 8
---
lumi lnN 1.02 1.02
nuisance edit add bkg b1 extra lnN 1.05
";
    assert!(datacard::parse("edit_kmax.txt", with_edit).is_ok());

    // Zero-rate pruned systs decrement kmax (`DatacardParser.py:694`), so kmax 2 with
    // 1 active lnN + 1 pruned zero-rate lnN passes!
    let zero_kmax = "\
imax 1
jmax 2
kmax 2
---
bin b1
observation 10
---
bin b1 b1 b1
process sig bkg zed
process 0 1 2
rate 2 8 0
---
lumi lnN 1.02 1.02 -
zsyst lnN - - 1.5
";
    let card = datacard::parse("zero_kmax.txt", zero_kmax).unwrap();
    assert_eq!(card.lognormals.len(), 1);
    assert_eq!(card.lognormals[0].name, "lumi");
}

// ============================================================================
// CARD-10: Zero-background bin rejection & zero-rate systematic pruning
// ============================================================================

#[test]
fn card10_no_background_rejection_and_zero_rate_syst_pruning() {
    // Exact repro/datacard-frontend/t1/nobkg.txt
    let nobkg = "\
imax 2
jmax 1
kmax *
---
bin b1 b2
observation 10 3
---
bin b1 b1 b2 b2
process sig bkg sig bkg
process 0 1 0 1
rate 2 8 3 0
---
lumi lnN 1.02 1.02 1.02 -
";
    let err = datacard::parse("nobkg.txt", nobkg).unwrap_err();
    assert!(
        err.0.contains("b2") && err.0.contains("no background"),
        "expected no-background error for b2, got: {err}"
    );
    assert!(datacard::parse_with_options(
        "nobkg.txt",
        nobkg,
        ParseOptions {
            allow_no_background: true,
            ..Default::default()
        }
    )
    .is_ok());
    assert!(datacard::parse_raw("nobkg.txt", nobkg).is_ok());

    // `gmN 0` with non-zero alpha on rate-0 background counts as active background and is NOT pruned
    let gmn0 = "\
imax 1
jmax 1
kmax 2
---
bin b1
observation 5
---
bin b1 b1
process sig bkg
process 0 1
rate 2 0
---
cr gmN 0 - 0.5
tf lnN - 1.20
";
    let gmn0_card = datacard::parse("gmn0.txt", gmn0).unwrap();
    assert_eq!(gmn0_card.gammas.len(), 1);
    assert_eq!(gmn0_card.lognormals.len(), 1);
    assert_eq!(gmn0_card.lognormals[0].name, "tf");

    // Exact repro/datacard-frontend/t1/zero.txt: zsyst acts only on rate-0 process -> pruned
    let zero = "\
imax 1
jmax 2
kmax *
---
bin b1
observation 10
---
bin b1 b1 b1
process sig bkg zed
process 0 1 2
rate 2 8 0
---
lumi lnN 1.02 1.02 -
zsyst lnN - - 1.5
g group = lumi zsyst
";
    let parsed = datacard::parse("zero.txt", zero).unwrap();
    assert!(!parsed.lognormals.iter().any(|l| l.name == "zsyst"));
    assert!(!parsed.systematics.iter().any(|s| s == "zsyst"));
    assert_eq!(parsed.groups, vec![("g".into(), vec!["lumi".into()])]);
    let model = Model::new(&parsed, None).unwrap();
    assert!(!model.names.iter().any(|n| n == "zsyst"));

    // Opt-out via `prune_zero_rate_systematics: false` (and `parse_raw`) retains `zsyst`
    let raw = datacard::parse_raw("zero.txt", zero).unwrap();
    assert!(raw.lognormals.iter().any(|l| l.name == "zsyst"));
}

// ============================================================================
// CARD-05: File-order `nuisance edit` execution
// ============================================================================

#[test]
fn card05_nuisance_edit_executes_in_file_order() {
    // Exact repro/datacard-frontend/t1/editorder.txt:
    // `nuisance edit drop * * bkgn` BEFORE `bkgn lnN - 1.10` must NOT drop `bkgn`!
    let edit_before = "\
imax 1
jmax 1
kmax *
---
bin b1
observation 10
---
bin b1 b1
process sig bkg
process 0 1
rate 2 8
---
lumi lnN 1.02 1.02
nuisance edit drop * * bkgn
bkgn lnN - 1.10
";
    let card_before = datacard::parse("editorder.txt", edit_before).unwrap();
    assert!(
        card_before.lognormals.iter().any(|l| l.name == "bkgn"),
        "drop before definition must keep bkgn"
    );

    // Placing the same drop AFTER `bkgn` DOES drop `bkgn`
    let edit_after = "\
imax 1
jmax 1
kmax *
---
bin b1
observation 10
---
bin b1 b1
process sig bkg
process 0 1
rate 2 8
---
lumi lnN 1.02 1.02
bkgn lnN - 1.10
nuisance edit drop * * bkgn
";
    let card_after = datacard::parse("editorder_after.txt", edit_after).unwrap();
    assert!(!card_after.lognormals.iter().any(|l| l.name == "bkgn"));

    // changepdf, rename (ifexists), and freeze (ifexists) before definition do not affect later lines
    let other_before = "\
imax 1
jmax 1
kmax *
---
bin b1
observation 10
---
bin b1 b1
process sig bkg
process 0 1
rate 2 8
---
nuisance edit changepdf bkgn lnU
nuisance edit rename bkgn bkgn_ren ifexists
nuisance edit freeze bkgn ifexists
bkgn lnN - 1.10
";
    let c_other = datacard::parse("other_before.txt", other_before).unwrap();
    let bkgn = c_other
        .lognormals
        .iter()
        .find(|l| l.name == "bkgn")
        .expect("bkgn kept with original name");
    assert!(
        !bkgn.flat,
        "changepdf before definition must leave bkgn as lnN"
    );
    assert!(
        !c_other.frozen_nuisances.contains(&"bkgn".to_string()),
        "freeze before definition must leave bkgn unfrozen"
    );

    // `parse_raw` keeps edits unapplied for `combine-cards`
    let raw = datacard::parse_raw("editorder_after.txt", edit_after).unwrap();
    assert!(!raw.edits_applied);
    assert_eq!(raw.nuisance_edits.len(), 1);
    assert!(raw.lognormals.iter().any(|l| l.name == "bkgn"));
}

// ============================================================================
// CARD-06 & CARD-18: combine-cards --xc/--ic matches b_in only + O(S) formatting
// ============================================================================

#[test]
fn card06_combine_cards_xc_ic_match_input_bin_only() {
    let multi = "\
imax 5
jmax 1
kmax *
---
bin sr_low sr_high cr1 cr2 cr3
observation 10 12 20 25 30
---
bin sr_low sr_low sr_high sr_high cr1 cr1 cr2 cr2 cr3 cr3
process sig bkg sig bkg sig bkg sig bkg sig bkg
process 0 1 0 1 0 1 0 1 0 1
rate 2 8 3 9 1 19 1 24 1 29
---
lumi lnN 1.02 1.02 1.02 1.02 1.02 1.02 1.02 1.02 1.02 1.02
";
    let d = datacard::parse_raw("card.txt", multi).unwrap();

    // Labelled `A=card.txt` with `--xc 'A_sr.*'`: must NOT match output `A_sr_low`, so all 5 bins stay
    let comb_no_match = combine_datacards(
        &[(Some("A".into()), d.clone())],
        &CombineCardsOptions {
            xc: vec!["A_sr.*".into()],
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(comb_no_match.bins.len(), 5);

    // `--xc 'sr.*'` matches input bin names `sr_low` / `sr_high` -> 3 bins remain
    let comb_xc = combine_datacards(
        &[(Some("A".into()), d.clone())],
        &CombineCardsOptions {
            xc: vec!["sr.*".into()],
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(comb_xc.bins, vec!["A_cr1", "A_cr2", "A_cr3"]);

    // `--ic 'sr.*'` matches input bin names -> 2 bins remain
    let comb_ic = combine_datacards(
        &[(Some("A".into()), d.clone())],
        &CombineCardsOptions {
            ic: vec!["sr.*".into()],
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(comb_ic.bins, vec!["A_sr_low", "A_sr_high"]);

    // `--ic 'A_sr.*'` matches NO input bin names -> 0 bins retained (error)
    assert!(combine_datacards(
        &[(Some("A".into()), d)],
        &CombineCardsOptions {
            ic: vec!["A_sr.*".into()],
            ..Default::default()
        },
    )
    .is_err());

    // Single-bin card labelled `A=one.txt`: `b_in` is label `A` (matching combineCards.py)
    let single = "\
imax 1
jmax 1
kmax *
---
bin b1
observation 10
---
bin b1 b1
process sig bkg
process 0 1
rate 2 8
---
lumi lnN 1.02 1.02
";
    let s1 = datacard::parse_raw("one.txt", single).unwrap();
    let s2 = datacard::parse_raw("two.txt", single).unwrap();
    let comb_single = combine_datacards(
        &[(Some("A".into()), s1), (Some("B".into()), s2)],
        &CombineCardsOptions {
            xc: vec!["^A$".into()],
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(comb_single.bins, vec!["B"]);
}

#[test]
fn card18_format_datacard_linear_systematic_emission_roundtrips() {
    let mut text = String::from(
        "imax 1\njmax 1\nkmax *\n---\nbin b1\nobservation 100\n---\nbin b1 b1\nprocess sig bkg\nprocess 0 1\nrate 10 90\n---\n",
    );
    for i in 0..800 {
        text.push_str(&format!("syst_{i:04} lnN 1.01 1.02\n"));
    }
    let card = datacard::parse("many.txt", &text).unwrap();
    let formatted = format_datacard(&card);
    let reparsed = datacard::parse("many_rt.txt", &formatted).unwrap();
    assert_eq!(reparsed.lognormals.len(), 800);
    assert_eq!(reparsed.systematics, card.systematics);
}

// ============================================================================
// CARD-07: `nuisance edit flip` asymmetric lnN `kappaLow` rule + extensions
// ============================================================================

#[test]
fn card07_flip_asymmetric_lnn_uses_kappalow_rule_and_preserves_extensions() {
    // Exact repro/datacard-frontend/t1/flipasym.txt:
    // `0.90/0.95` has `kappaLow = 0.90 < 1.0` -> `p2n` flips to `1/0.90 / 1/0.95`!
    let flip_p2n = "\
imax 1
jmax 1
kmax *
---
bin b1
observation 10
---
bin b1 b1
process sig bkg
process 0 1
rate 2 8
---
lumi lnN 1.02 1.02
bkgn lnN - 0.90/0.95
nuisance edit flip bkg b1 bkgn p2n
";
    let c_p2n = datacard::parse("flipasym.txt", flip_p2n).unwrap();
    let eff = c_p2n
        .lognormals
        .iter()
        .find(|l| l.name == "bkgn")
        .unwrap()
        .effect(1)
        .unwrap();
    assert!(close(eff.0, 1.0 / 0.90, 1e-12));
    assert!(close(eff.1, 1.0 / 0.95, 1e-12));

    // Same `0.90/0.95` with `n2p`: `kappaLow = 0.90 < 1.0`, so `n2p` leaves it unchanged
    let flip_n2p = flip_p2n.replace(" p2n", " n2p");
    let c_n2p = datacard::parse("flipasym_n2p.txt", &flip_n2p).unwrap();
    let eff_n2p = c_n2p
        .lognormals
        .iter()
        .find(|l| l.name == "bkgn")
        .unwrap()
        .effect(1)
        .unwrap();
    assert!(close(eff_n2p.0, 0.90, 1e-12));
    assert!(close(eff_n2p.1, 0.95, 1e-12));

    // Same-sided > 1 asymmetric `1.10/1.05`: `kappaLow = 1.10 > 1.0` -> `n2p` flips, `p2n` skips
    let high_n2p = flip_n2p.replace("0.90/0.95", "1.10/1.05");
    let c_hi_n2p = datacard::parse("fliphigh_n2p.txt", &high_n2p).unwrap();
    let eff_hi = c_hi_n2p
        .lognormals
        .iter()
        .find(|l| l.name == "bkgn")
        .unwrap()
        .effect(1)
        .unwrap();
    assert!(close(eff_hi.0, 1.0 / 1.10, 1e-12));
    assert!(close(eff_hi.1, 1.0 / 1.05, 1e-12));

    let high_p2n = flip_p2n.replace("0.90/0.95", "1.10/1.05");
    let c_hi_p2n = datacard::parse("fliphigh_p2n.txt", &high_p2n).unwrap();
    let eff_hi_no = c_hi_p2n
        .lognormals
        .iter()
        .find(|l| l.name == "bkgn")
        .unwrap()
        .effect(1)
        .unwrap();
    assert!(close(eff_hi_no.0, 1.10, 1e-12));
    assert!(close(eff_hi_no.1, 1.05, 1e-12));

    // Documented extensions preserved (Owner Decision D2): unconditional flip & shape flip
    let ext_card = "\
imax 1
jmax 1
kmax *
---
bin b1
observation 10
---
bin b1 b1
process sig bkg
process 0 1
rate 2 8
---
bkgn lnN - 1.10
sh shape - 1.0
nuisance edit flip bkg b1 bkgn
nuisance edit flip bkg b1 sh
";
    let c_ext = datacard::parse("ext_flip.txt", ext_card).unwrap();
    let eff_ext = c_ext
        .lognormals
        .iter()
        .find(|l| l.name == "bkgn")
        .unwrap()
        .effect(1)
        .unwrap();
    assert!(close(eff_ext.1, 1.0 / 1.10, 1e-12));
    assert!(c_ext
        .flipped_shapes
        .contains(&("sh".into(), "b1".into(), "bkg".into())));
}

// ============================================================================
// CARD-11: Duplicate `shapes` lines rejected
// ============================================================================

#[test]
fn card11_duplicate_shapes_definition_rejected() {
    let dup = "\
imax 1
jmax 1
kmax *
---
shapes * * shapes.root $CHANNEL/$PROCESS
shapes * * other.root $CHANNEL/$PROCESS
---
bin b1
observation 10
---
bin b1 b1
process sig bkg
process 0 1
rate 2 8
";
    let err = datacard::parse("dupshapes.txt", dup).unwrap_err();
    assert!(
        err.0.contains("Duplicate definition"),
        "expected Duplicate definition error, got: {err}"
    );
    assert!(datacard::parse_raw("dupshapes.txt", dup).is_err());

    // Distinct `(process, channel)` rules remain valid
    let distinct = dup.replace("shapes * * other.root", "shapes sig * other.root");
    assert!(datacard::parse("okshapes.txt", &distinct).is_ok());
}

// ============================================================================
// CARD-12: Strict rateParam [lo,hi] brackets & asymmetric param -x/+y prefixes
// ============================================================================

#[test]
fn card12_strict_rateparam_brackets_and_asym_param_signs() {
    // Exact repro/datacard-frontend/t1/rprange.txt
    let rprange = "\
imax 1
jmax 1
kmax *
---
bin b1
observation 10
---
bin b1 b1
process sig bkg
process 0 1
rate 2 8
---
lumi lnN 1.02 1.02
alpha rateParam b1 bkg 1.0 0.5,2
";
    assert!(datacard::parse("rprange.txt", rprange).is_err());
    let rprange_ok = rprange.replace("0.5,2", "[0.5,2]");
    assert_eq!(
        datacard::parse("rprange_ok.txt", &rprange_ok)
            .unwrap()
            .rate_params[0]
            .bounds,
        Some((0.5, 2.0))
    );

    // Exact repro/datacard-frontend/t1/asymparam.txt
    let asym_unsigned = "\
imax 1
jmax 1
kmax *
---
bin b1
observation 10
---
bin b1 b1
process sig bkg
process 0 1
rate 2 8
---
lumi lnN 1.02 1.02
alpha rateParam b1 bkg 1.0
alpha param 1.0 0.1/0.2
";
    assert!(datacard::parse("asymparam.txt", asym_unsigned).is_err());
    let asym_swapped = asym_unsigned.replace("0.1/0.2", "+0.1/-0.2");
    assert!(datacard::parse("asym_swapped.txt", &asym_swapped).is_err());
    let asym_ok = asym_unsigned.replace("0.1/0.2", "-0.1/+0.2");
    let p = &datacard::parse("asym_ok.txt", &asym_ok).unwrap().params[0];
    assert!(close(p.sigma_down, 0.1, 1e-12) && close(p.sigma_up, 0.2, 1e-12));

    // Negative interference rates != -1 remain allowed in datacard.rs
    let interference = "\
imax 1
jmax 2
kmax 0
---
bin cat1
observation 100
---
bin cat1 cat1 cat1
process sig_box sig_int bkg
process -1 0 1
rate 70 -50 100
";
    let ic = datacard::parse("interf.txt", interference).unwrap();
    assert_eq!(ic.rates, vec![70.0, -50.0, 100.0]);
}

// ============================================================================
// CARD-15: Multi-dash placeholders (`--`, `---`)
// ============================================================================

#[test]
fn card15_multi_dash_placeholders_accepted() {
    let dashes = "\
imax 1
jmax 1
kmax *
---
bin b1
observation 10
---
bin b1 b1
process sig bkg
process 0 1
rate 2 8
---
lumi lnN 1.02 1.02
bkgn lnN -- 1.10
bkgn2 lnN --- 1.05
";
    let card = datacard::parse("dashes.txt", dashes).unwrap();
    let bkgn = card.lognormals.iter().find(|l| l.name == "bkgn").unwrap();
    assert!(bkgn.effect(0).is_none());
    assert!(close(bkgn.effect(1).unwrap().1, 1.10, 1e-12));
    let bkgn2 = card.lognormals.iter().find(|l| l.name == "bkgn2").unwrap();
    assert!(bkgn2.effect(0).is_none());
    assert!(close(bkgn2.effect(1).unwrap().1, 1.05, 1e-12));
}

// ============================================================================
// CARD-16: Snapshot rejects non-finite parameter values, preserves ±inf bounds
// ============================================================================

#[test]
fn card16_snapshot_rejects_nonfinite_values_and_preserves_infinite_bounds() {
    let txt = "\
imax 1
jmax 1
kmax 1
---
bin b1
observation 12
---
bin b1 b1
process sig bkg
process 0 1
rate 3 9
---
lumi lnN 1.05 1.05
";
    let card = datacard::parse("snap.txt", txt).unwrap();
    let mut model = Model::new(&card, None).unwrap();
    model.bounds[0] = (f64::NEG_INFINITY, f64::INFINITY);

    // Valid snapshot with ±inf bounds and NaN nll round-trips cleanly
    let mut ok_snap = Snapshot::try_capture_state(&model, "clean", Some(125.0)).unwrap();
    ok_snap.nll = f64::NAN;
    let path = temp_path("ok_inf_bounds");
    ok_snap.save(&path).unwrap();
    let reloaded = Snapshot::load(&path).unwrap();
    assert_eq!(reloaded.bounds[0], (f64::NEG_INFINITY, f64::INFINITY));
    assert!(reloaded.nll.is_nan());
    let _ = std::fs::remove_file(&path);

    // Non-finite values in values / gobs / bb_values / bb_gobs / bb_frozen / mass must be rejected
    type Mutator = fn(&mut Snapshot);
    let bad_cases: [(&str, Mutator); 7] = [
        ("values_nan", |s| s.values[0] = f64::NAN),
        ("values_inf", |s| s.values[0] = f64::INFINITY),
        ("gobs_nan", |s| s.gobs[0] = f64::NAN),
        ("bb_values_nan", |s| s.bb_values[0] = f64::NAN),
        ("bb_gobs_inf", |s| s.bb_gobs[0] = f64::NEG_INFINITY),
        ("bb_frozen_nan", |s| s.bb_frozen[0] = Some(f64::NAN)),
        ("mass_nan", |s| s.mass = Some(f64::NAN)),
    ];
    for (tag, mutate) in bad_cases {
        let mut bad = ok_snap.clone();
        mutate(&mut bad);
        assert!(bad.validate().is_err(), "{tag}: validate should fail");
        assert!(bad.try_to_json().is_err(), "{tag}: try_to_json should fail");
        assert!(
            serde_json::to_string(&bad).is_err(),
            "{tag}: serde Serialize should fail"
        );
        let bad_path = temp_path(tag);
        assert!(bad.save(&bad_path).is_err(), "{tag}: save should fail");
        assert!(
            !bad_path.exists(),
            "{tag}: failed save must not create file"
        );
        let mut m_copy = model.clone();
        assert!(
            bad.apply(&mut m_copy, false).is_err(),
            "{tag}: apply should fail"
        );
    }
}

// ============================================================================
// CARD-17: `card_to_csv` preserves full precision for small values < 5e-7
// ============================================================================

#[test]
fn card17_card_to_csv_preserves_small_value_precision() {
    let card_txt = "\
imax 1
jmax 1
kmax 1
---
bin b1
observation 10
---
bin b1 b1
process sig bkg
process 0 1
rate 2.5e-7 0.000123456
---
tiny lnN 1.0000005 0.999999/1.0000008
";
    let card = datacard::parse("tiny.txt", card_txt).unwrap();
    let csv = card_to_csv(&card);
    let json_val: serde_json::Value = serde_json::from_str(&card_to_records_json(&card)).unwrap();
    let lines: Vec<&str> = csv.lines().collect();
    assert_eq!(lines.len(), 3);

    let sig_cols: Vec<&str> = lines[1].split(',').collect();
    let bkg_cols: Vec<&str> = lines[2].split(',').collect();
    let sig_rate: f64 = sig_cols[4].parse().expect("parse sig rate from CSV");
    let bkg_rate: f64 = bkg_cols[4].parse().expect("parse bkg rate from CSV");
    assert_eq!(sig_rate, json_val[0]["rate"].as_f64().unwrap());
    assert_eq!(bkg_rate, json_val[1]["rate"].as_f64().unwrap());
    assert!(sig_rate > 0.0 && close(sig_rate, 2.5e-7, 1e-15));
    assert!(close(bkg_rate, 0.000123456, 1e-15));

    let sig_kappa: f64 = sig_cols[6].parse().expect("parse sig kappa from CSV");
    assert!(close(sig_kappa, 1.0000005, 1e-12));
    let (kd_s, ku_s) = bkg_cols[6].split_once('/').unwrap();
    assert!(close(kd_s.parse::<f64>().unwrap(), 0.999999, 1e-12));
    assert!(close(ku_s.parse::<f64>().unwrap(), 1.0000008, 1e-12));
}

// ============================================================================
// INF-02: Negative observation guard (preserving -1 shape sentinel)
// ============================================================================

#[test]
fn inf02_negative_observations_rejected_while_minus_one_sentinel_allowed() {
    // Exact repro/inference-aux/negobs.txt
    let negobs = "\
imax 2
jmax 1
kmax *
---------------
bin         a    b
observation -2   210
---------------
bin         a    a    b    b
process     sig  bkg  sig  bkg
process     0    1    0    1
rate        10   90   5    200
---------------
lumi  lnN   1.02 1.02 1.02 1.02
bnorm lnN   -    1.10 -    1.10
";
    let err = datacard::parse("negobs.txt", negobs).unwrap_err();
    assert!(
        err.0.contains("observation") && err.0.contains("'a'") && err.0.contains("-2"),
        "expected negative observation error naming bin a, got: {err}"
    );

    let frac_neg = negobs.replace("-2", "-0.5");
    assert!(datacard::parse("frac_neg.txt", &frac_neg).is_err());

    // `-1` sentinel for shape cards remains allowed
    let shape_ok = "\
imax 1
jmax 1
kmax *
shapes * * shapes.root $PROCESS
bin a
observation -1
bin a a
process sig bkg
process 0 1
rate -1 -1
";
    let c = datacard::parse("shape_ok.txt", shape_ok).unwrap();
    assert_eq!(c.observation, vec![-1.0]);
}
