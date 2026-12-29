//! Wave 1 (`v0.4.0`) tests for Datacard Extensions (`constr`, `discrete`, `nuisance edit`)
//! and Multi-Card Combination (`combine_cards` + `format_datacard`).

use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};

use hep_combine::cards::{
    apply_edits, combine_cards, combine_datacards, format_datacard, CombineCardsOptions,
    NuisanceEdit,
};
use hep_combine::datacard::{self, Datacard};
use hep_combine::model::Model;
use hep_combine::validate::{self, Options as ValidateOptions};

static COUNTER: AtomicUsize = AtomicUsize::new(0);

fn temp_dir(tag: &str) -> PathBuf {
    let id = COUNTER.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!(
        "hep_combine_wave1_cards_{}_{}_{}",
        std::process::id(),
        tag,
        id
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn write_card(dir: &std::path::Path, rel: &str, text: &str) -> PathBuf {
    let p = dir.join(rel);
    if let Some(parent) = p.parent() {
        std::fs::create_dir_all(parent).unwrap();
    }
    std::fs::write(&p, text).unwrap();
    p
}

fn close(a: f64, b: f64, tol: f64) -> bool {
    (a - b).abs() <= tol * a.abs().max(b.abs()).max(1.0)
}

// =================================================================================================
// 1. Datacard AST Extensions: `constr`, `discrete`, `flatParam`, `[nofloat]`, and `validate`
// =================================================================================================

#[test]
fn parse_constr_and_discrete_variants() {
    let text = "\
imax 1
jmax 1
kmax *
---
bin sr
observation 12
---
bin      sr   sr
process  sig  bkg
process  0    1
rate     4    8
---
lumi[nofloat] lnN 1.02 1.02
reg_alpha flatParam
c_explicit constr @0-2*@1+@2 r_0,r_1,r_2 0.1
c_braces   constr r_0+r_2-2*r_1 {r_0,r_1,r_2} 0.005
c_factory  constr @3*(@0-2*@1+@2) r_0,r_1,r_2,regularize[0.] delta[10.]
c_auto     constr lumi-1+1e-3*reg_alpha 0.25
pdf_index  discrete
";
    let card = datacard::parse("ext.txt", text).expect("card parses cleanly");
    assert!(card.nofloat.contains("lumi"));
    assert_eq!(card.flat_params, vec!["reg_alpha"]);
    assert_eq!(card.discretes.len(), 1);
    assert_eq!(card.discretes[0].name, "pdf_index");

    assert_eq!(card.constrs.len(), 4);
    assert_eq!(card.constrs[0].name, "c_explicit");
    assert_eq!(card.constrs[0].formula, "@0-2*@1+@2");
    assert_eq!(card.constrs[0].args, vec!["r_0", "r_1", "r_2"]);
    assert!(close(card.constrs[0].delta, 0.1, 1e-12));

    assert_eq!(card.constrs[1].name, "c_braces");
    assert_eq!(card.constrs[1].args, vec!["r_0", "r_1", "r_2"]);
    assert!(close(card.constrs[1].delta, 0.005, 1e-12));

    assert_eq!(card.constrs[2].name, "c_factory");
    assert_eq!(
        card.constrs[2].args,
        vec!["r_0", "r_1", "r_2", "regularize[0.]"]
    );
    assert!(close(card.constrs[2].delta, 10.0, 1e-12));

    assert_eq!(card.constrs[3].name, "c_auto");
    assert_eq!(card.constrs[3].args, vec!["lumi", "reg_alpha"]);
    assert!(close(card.constrs[3].delta, 0.25, 1e-12));

    // Reject malformed constr / discrete
    let bad_constr = text.replace("0.25", "-0.5");
    assert!(datacard::parse("bad.txt", &bad_constr).is_err());
    let bad_discrete = text.replace("pdf_index  discrete", "pdf_index discrete extra");
    assert!(datacard::parse("bad_d.txt", &bad_discrete).is_err());
}

#[test]
fn validate_recognizes_constr_discrete_and_nuisance_edit_cleanly() {
    let dir = temp_dir("val_ext");
    // 3 cells (rate line has 4 words) so 5-word `constr` & `nuisance edit` have n-1 == rate_line.words.len():
    // tests that official.rs does NOT misclassify them as systematic table lines!
    let valid_text = "\
imax 1
jmax 2
kmax *
---
bin sr
observation 20
---
bin      sr   sr    sr
process  sig  bkg1  bkg2
process  0    1     2
rate     4    10    6
---
lumi lnN 1.02 1.02 1.02
c1 constr @0-1 lumi 0.1
pdf_idx discrete
nuisance edit add bkg1 sr extra lnN 1.05
nuisance edit rename * * lumi lumi_2018
g1 group = lumi_2018 extra
";
    let p_valid = write_card(&dir, "valid.txt", valid_text);
    let rep = validate::validate(p_valid.to_str().unwrap(), &ValidateOptions::default());
    assert_eq!(rep.of("unknownDirective").count(), 0, "{:#?}", rep.findings);
    assert_eq!(
        rep.of("notSupportedByHepCombine").count(),
        0,
        "{:#?}",
        rep.findings
    );
    assert_eq!(
        rep.of("officialToolStops").count(),
        0,
        "{:#?}",
        rep.findings
    );
    assert_eq!(rep.of("unknownName").count(), 0, "{:#?}", rep.findings);
    assert!(!rep.has_errors(), "{:#?}", rep.findings);

    // Malformed directives produce clear `badSyntax` / `badNumber` findings, never `unknownDirective`
    let bad_text = "\
imax 1
jmax 1
kmax *
---
bin sr
observation 12
---
bin      sr   sr
process  sig  bkg
process  0    1
rate     4    8
---
lumi lnN 1.02 1.02
c_bad constr only_formula
c_neg constr lumi-1 -0.1
d_bad discrete extra_arg
nuisance edit bogus_cmd * * lumi
";
    let p_bad = write_card(&dir, "bad.txt", bad_text);
    let rep_bad = validate::validate(p_bad.to_str().unwrap(), &ValidateOptions::default());
    assert_eq!(
        rep_bad.of("unknownDirective").count(),
        0,
        "{:#?}",
        rep_bad.findings
    );
    assert!(
        rep_bad.of("badSyntax").count() >= 3,
        "{:#?}",
        rep_bad.findings
    );
    assert_eq!(
        rep_bad.of("badNumber").count(),
        1,
        "{:#?}",
        rep_bad.findings
    );

    let _ = std::fs::remove_dir_all(&dir);
}

// =================================================================================================
// 2. Complete `nuisance edit` Engine (All 8 Commands + Full-String Regex + Group/RateParam Sync)
// =================================================================================================

#[test]
fn nuisance_edit_fullstring_regex_and_plus_channel() {
    // Combine v7.0.13+ full-string match: `procA` must NOT match `procAB`, `ch1` must NOT match `ch10`,
    // and channel names containing literal `+` (e.g. `e+mu`) match cleanly.
    let text = "\
imax 3
jmax 1
kmax *
---
bin ch1 ch10 e+mu
observation 10 10 10
---
bin      ch1    ch1     ch10   ch10    e+mu   e+mu
process  procA  procAB  procA  procAB  procA  procAB
process  0      1       0      1       0      1
rate     2      8       2      8       2      8
---
lumi lnN 1.05 1.05 1.05 1.05 1.05 1.05
nuisance edit drop procA ch1 lumi
nuisance edit add procA e+mu special lnN 1.12
nuisance edit add procAB ch[0-9]+ regex_ch lnN 1.07
";
    let card = datacard::parse("regex.txt", text).unwrap();
    let lumi = card.lognormals.iter().find(|l| l.name == "lumi").unwrap();
    // Only cell 0 (ch1, procA) was dropped; (ch1, procAB), (ch10, procA), etc. remain untouched!
    assert!(lumi.effect(0).is_none());
    assert!(lumi.effect(1).is_some());
    assert!(lumi.effect(2).is_some());
    assert!(lumi.effect(3).is_some());

    let special = card
        .lognormals
        .iter()
        .find(|l| l.name == "special")
        .unwrap();
    // Only cell 4 (e+mu, procA) matched
    assert_eq!(special.effects.len(), 1);
    assert_eq!(special.effects[0].cell, 4);
    assert!(close(special.effects[0].kappa_up, 1.12, 1e-12));

    let regex_ch = card
        .lognormals
        .iter()
        .find(|l| l.name == "regex_ch")
        .unwrap();
    // Cells 1 (ch1, procAB) and 3 (ch10, procAB) matched `ch[0-9]+`
    let cells: Vec<usize> = regex_ch.effects.iter().map(|e| e.cell).collect();
    assert_eq!(cells, vec![1, 3]);
}

#[test]
fn nuisance_edit_add_all_pdfs_and_options() {
    let base = "\
imax 1
jmax 1
kmax *
---
bin sr
observation 15
---
bin      sr   sr
process  sig  bkg
process  0    1
rate     5    10
---
s_base lnN 1.03 0.95/1.06
cr_stat gmN 10 - 1.0
";
    let text = format!(
        "{base}\
nuisance edit add sig sr s_base lnN 1.04 addq
nuisance edit add bkg sr s_base lnN 1.04 addq
nuisance edit add sig sr s_ovw lnN 1.10
nuisance edit add sig sr s_ovw lnN 1.25 overwrite
nuisance edit add bkg sr s_flat lnN 1.20 unif
nuisance edit add bkg sr s_lnu lnU 1.30
nuisance edit add sig sr s_shape shape 1.0
nuisance edit add sig sr cr_stat gmN 0.5
nuisance edit add bkg sr cr_new gmN 5 2.0
"
    );
    let card = datacard::parse("add.txt", &text).unwrap();
    assert_eq!(card.nuisance_edits.len(), 9);

    // Quadrature add: sym 1.03 + 1.04
    let s_base = card.lognormals.iter().find(|l| l.name == "s_base").unwrap();
    let (kd0, ku0) = s_base.effect(0).unwrap();
    let exp_sym = (1.03_f64.ln().hypot(1.04_f64.ln())).exp();
    assert!(close(ku0, exp_sym, 1e-12));
    assert!(close(kd0, 1.0 / exp_sym, 1e-12));

    // Quadrature add: asym 0.95/1.06 + sym 1.04 (1/1.04 on down, 1.04 on up)
    let (kd1, ku1) = s_base.effect(1).unwrap();
    let exp_dn = 1.0 / (0.95_f64.ln().abs().hypot((1.0 / 1.04_f64).ln().abs())).exp();
    let exp_up = (1.06_f64.ln().hypot(1.04_f64.ln())).exp();
    assert!(close(kd1, exp_dn, 1e-12));
    assert!(close(ku1, exp_up, 1e-12));

    // Overwrite
    let s_ovw = card.lognormals.iter().find(|l| l.name == "s_ovw").unwrap();
    assert!(close(s_ovw.effect(0).unwrap().1, 1.25, 1e-12));

    // unif option makes flat = true, lnU sets flat = true
    assert!(
        card.lognormals
            .iter()
            .find(|l| l.name == "s_flat")
            .unwrap()
            .flat
    );
    assert!(
        card.lognormals
            .iter()
            .find(|l| l.name == "s_lnu")
            .unwrap()
            .flat
    );

    // shape & gmN
    let s_shape = card
        .shape_systs
        .iter()
        .find(|s| s.name == "s_shape")
        .unwrap();
    assert_eq!(s_shape.kind, "shape");
    assert_eq!(s_shape.scales, vec![(0, 1.0)]);

    let cr_stat = card.gammas.iter().find(|g| g.name == "cr_stat").unwrap();
    assert_eq!(cr_stat.alphas, vec![(0, 0.5), (1, 1.0)]);

    let cr_new = card.gammas.iter().find(|g| g.name == "cr_new").unwrap();
    assert!(close(cr_new.n, 5.0, 1e-12));
    assert_eq!(cr_new.alphas, vec![(1, 2.0)]);

    // Conflict without overwrite/addq must error
    let conflict = format!("{base}nuisance edit add sig sr s_base lnN 1.05\n");
    assert!(datacard::parse("conflict.txt", &conflict).is_err());

    // Opposite-sign quadrature add must error
    let opp = format!("{base}nuisance edit add sig sr s_base lnN 0.95 addq\n");
    assert!(datacard::parse("opp.txt", &opp).is_err());
}

#[test]
fn nuisance_edit_drop_and_group_cleanup() {
    let text = "\
imax 2
jmax 1
kmax *
---
bin ch1 ch2
observation 10 10
---
bin      ch1  ch1  ch2  ch2
process  sig  bkg  sig  bkg
process  0    1    0    1
rate     3    7    3    7
---
lumi  lnN 1.02 1.02 1.02 1.02
only1 lnN 1.05 -    -    -
g1 group = lumi only1
nuisance edit drop sig ch1 lumi
nuisance edit drop * * only1
nuisance edit drop sig ch1 nonexistent ifexists
";
    let card = datacard::parse("drop.txt", text).unwrap();
    let lumi = card.lognormals.iter().find(|l| l.name == "lumi").unwrap();
    assert_eq!(lumi.effects.len(), 3);
    assert!(lumi.effect(0).is_none());
    // `only1` completely dropped and removed from `g1`
    assert!(!card.lognormals.iter().any(|l| l.name == "only1"));
    assert_eq!(
        card.groups,
        vec![("g1".to_string(), vec!["lumi".to_string()])]
    );

    // Missing drop without `ifexists` must error
    let bad = text.replace("ifexists", "");
    assert!(datacard::parse("drop_bad.txt", &bad).is_err());
}

#[test]
fn nuisance_edit_rename_local_split_merge_and_global_with_rateparam() {
    let text = "\
imax 2
jmax 1
kmax *
---
bin ch1 ch2
observation 10 10
---
bin      ch1  ch1  ch2  ch2
process  sig  bkg  sig  bkg
process  0    1    0    1
rate     3    7    3    7
---
jec     lnN   1.05 1.05 1.08 1.08
merge_a lnN   1.03 -    -    -
merge_b lnN   -    -    1.04 -
sh_sys  shape 1    -    1    -
alpha   rateParam ch1 bkg 1.0 [0,5]
alpha   param 1.0 0.2
scale   rateParam ch2 bkg @0*2 alpha
exp     group = jec merge_a alpha
nuisance edit rename * ch2 jec jec_ch2
nuisance edit rename * ch2 merge_b merge_a
nuisance edit rename * ch2 sh_sys sh_sys_ch2
nuisance edit rename sh_sys_ch2 sh_sys_final
nuisance edit rename alpha alpha_2018
";
    let card = datacard::parse("rename.txt", text).unwrap();

    // `jec` was split: ch1 stays `jec`, ch2 moved to `jec_ch2`
    let jec = card.lognormals.iter().find(|l| l.name == "jec").unwrap();
    let jec_ch2 = card
        .lognormals
        .iter()
        .find(|l| l.name == "jec_ch2")
        .unwrap();
    assert_eq!(
        jec.effects.iter().map(|e| e.cell).collect::<Vec<_>>(),
        vec![0, 1]
    );
    assert_eq!(
        jec_ch2.effects.iter().map(|e| e.cell).collect::<Vec<_>>(),
        vec![2, 3]
    );

    // `merge_b` merged into existing `merge_a` (and `merge_b` removed)
    assert!(!card.lognormals.iter().any(|l| l.name == "merge_b"));
    let merge_a = card
        .lognormals
        .iter()
        .find(|l| l.name == "merge_a")
        .unwrap();
    assert_eq!(
        merge_a.effects.iter().map(|e| e.cell).collect::<Vec<_>>(),
        vec![0, 2]
    );

    // Chained shape rename records original template name `"sh_sys"` in `shape_rename_map`
    assert_eq!(
        card.shape_rename_map
            .get(&("sh_sys_final".into(), "ch2".into(), "sig".into()))
            .map(String::as_str),
        Some("sh_sys")
    );

    // Global `alpha -> alpha_2018` updated param, rateParam, formula args, param_rename_map, and group!
    assert_eq!(
        card.param_rename_map.get("alpha").map(String::as_str),
        Some("alpha_2018")
    );
    assert!(card.params.iter().any(|p| p.name == "alpha_2018"));
    assert!(card.rate_params.iter().any(|r| r.name == "alpha_2018"));
    assert_eq!(card.formulas[0].args, vec!["alpha_2018"]);

    let exp = &card.groups[0].1;
    assert!(exp.contains(&"jec".to_string()));
    assert!(exp.contains(&"jec_ch2".to_string()));
    assert!(exp.contains(&"merge_a".to_string()));
    assert!(exp.contains(&"alpha_2018".to_string()));
    assert!(!exp.contains(&"alpha".to_string()));
}

#[test]
fn nuisance_edit_changepdf_merge_split_freeze_flip() {
    let text = "\
imax 2
jmax 1
kmax *
---
bin ch1 ch2
observation 10 10
---
bin      ch1  ch1  ch2  ch2
process  sig  bkg  sig  bkg
process  0    1    0    1
rate     3    7    3    7
---
to_flat   lnN   1.05 1.05 1.05 1.05
sh_to_lnn shape 1.10 -    -    -
m1        lnN   1.03 -    1.03 -
m2        lnN   1.04 -    1.04 -
sp_expl   lnN   1.10 1.10 -    -
sp_frac   lnN   -    -    1.10 1.10
fl_asym   lnN   0.90/1.15 1.20/0.85 - -
fl_shape  shape -    1    -    -
bkg_sf    rateParam ch1 bkg 1.0 [0,5]
bkg_lnn   lnN   -    1.08 -    1.08
g_all     group = m1 m2 sp_expl sp_frac
nuisance edit changepdf to_flat lnU
nuisance edit changepdf sh_to_lnn lnN
nuisance edit merge sig ch1 m1 m2
nuisance edit split * ch1 sp_expl sp_a sp_b 1.06 1.08
nuisance edit split * ch2 sp_frac sp_c sp_d 0.6
nuisance edit freeze bkg_.*
nuisance edit flip sig ch1 fl_asym p2n
nuisance edit flip bkg ch1 fl_asym n2p
nuisance edit flip bkg ch1 fl_shape
";
    let card = datacard::parse("ops.txt", text).unwrap();

    // 1. changepdf
    let to_flat = card
        .lognormals
        .iter()
        .find(|l| l.name == "to_flat")
        .unwrap();
    assert!(to_flat.flat);
    assert!(!card.shape_systs.iter().any(|s| s.name == "sh_to_lnn"));
    let sh_lnn = card
        .lognormals
        .iter()
        .find(|l| l.name == "sh_to_lnn")
        .unwrap();
    assert!(!sh_lnn.flat);
    assert!(close(sh_lnn.effect(0).unwrap().1, 1.10, 1e-12));

    // 2. merge (ch1 merged in quadrature; ch2 still has m2!)
    let m1 = card.lognormals.iter().find(|l| l.name == "m1").unwrap();
    let expected_m = (1.03_f64.ln().hypot(1.04_f64.ln())).exp();
    assert!(close(m1.effect(0).unwrap().1, expected_m, 1e-12));
    assert!(close(m1.effect(2).unwrap().1, 1.03, 1e-12));
    let m2 = card.lognormals.iter().find(|l| l.name == "m2").unwrap();
    assert_eq!(m2.effects.len(), 1);
    assert_eq!(m2.effects[0].cell, 2);

    // 3. split (7-arg explicit values)
    assert!(!card.lognormals.iter().any(|l| l.name == "sp_expl"));
    let sp_a = card.lognormals.iter().find(|l| l.name == "sp_a").unwrap();
    let sp_b = card.lognormals.iter().find(|l| l.name == "sp_b").unwrap();
    assert!(close(sp_a.effect(0).unwrap().1, 1.06, 1e-12));
    assert!(close(sp_b.effect(1).unwrap().1, 1.08, 1e-12));

    // 4. split (6-arg quadrature fraction: 0.6 and 0.8)
    assert!(!card.lognormals.iter().any(|l| l.name == "sp_frac"));
    let sp_c = card.lognormals.iter().find(|l| l.name == "sp_c").unwrap();
    let sp_d = card.lognormals.iter().find(|l| l.name == "sp_d").unwrap();
    let ku_c = sp_c.effect(2).unwrap().1;
    let ku_d = sp_d.effect(2).unwrap().1;
    assert!(close(ku_c, 1.10_f64.powf(0.6), 1e-12));
    assert!(close(ku_d, 1.10_f64.powf(0.8), 1e-12));
    assert!(close(ku_c.ln().hypot(ku_d.ln()), 1.10_f64.ln(), 1e-12));

    // Group updated cleanly with split children and removed empty parents
    let g_all = &card.groups[0].1;
    assert!(!g_all.contains(&"sp_expl".to_string()));
    assert!(!g_all.contains(&"sp_frac".to_string()));
    assert!(g_all.contains(&"sp_a".to_string()));
    assert!(g_all.contains(&"sp_b".to_string()));
    assert!(g_all.contains(&"sp_c".to_string()));
    assert!(g_all.contains(&"sp_d".to_string()));

    // 5. freeze: BOTH `bkg_sf` (rateParam) AND `bkg_lnn` (lnN) frozen (no short-circuit bug!)
    assert!(card.frozen_nuisances.contains(&"bkg_sf".to_string()));
    assert!(card.frozen_nuisances.contains(&"bkg_lnn".to_string()));
    assert!(card.constants.contains(&"bkg_sf".to_string()));
    assert!(card.constants.contains(&"bkg_lnn".to_string()));

    // 6. flip: inverts kappa_down & kappa_up (matching Combine NuisanceModifier.py::doFlipNuisance) and flags shape flip
    let fl = card
        .lognormals
        .iter()
        .find(|l| l.name == "fl_asym")
        .unwrap();
    let (d0, u0) = fl.effect(0).unwrap();
    assert!(close(d0, 1.0 / 0.90, 1e-12) && close(u0, 1.0 / 1.15, 1e-12));
    let (d1, u1) = fl.effect(1).unwrap();
    assert!(close(d1, 1.0 / 1.20, 1e-12) && close(u1, 1.0 / 0.85, 1e-12));
    assert!(card
        .flipped_shapes
        .contains(&("fl_shape".into(), "ch1".into(), "bkg".into())));

    // Model builds cleanly and holds both frozen parameters constant
    let mut counting_card = card.clone();
    counting_card.shape_systs.clear();
    let model = Model::new(&counting_card, None).expect("model builds after edits");
    let idx_sf = model.names.iter().position(|n| n == "bkg_sf").unwrap();
    let idx_lnn = model.names.iter().position(|n| n == "bkg_lnn").unwrap();
    assert!(model.constant.contains(&idx_sf));
    assert!(model.constant.contains(&idx_lnn));
}

// =================================================================================================
// 3. Multi-Card Combiner (`combine_cards`) & Datacard Serializer (`format_datacard`)
// =================================================================================================

#[test]
fn combine_cards_mixed_counting_and_shape_with_path_rebasing_and_roundtrip() {
    let dir = temp_dir("mixed_combine");
    let card1 = "\
imax 2
jmax 2
kmax *
shapes * * hists_a.root $CHANNEL/$PROCESS $CHANNEL/$PROCESS_$SYSTEMATIC
shapes * cr_ws ws.root w:$CHANNEL_$PROCESS
---
bin sr cr_ws
observation 25 40
---
bin      sr    sr    sr    cr_ws cr_ws
process  sigA  bkg1  bkg2  sigA  bkg1
process  0     1     2     0     1
rate     5     12    8     1     38
---
lumi     lnN   1.02  1.02  1.02  1.02  1.02
jes      shape 1     1     -     -     -
asym_s   lnN   0.92/1.09 - -     -     -
cr_gmn   gmN 10 -    -     0.8   -     -
sf_bkg   rateParam * bkg1 1.0 [0,5]
alpha    extArg 1.5 [0,4]
fixed_c  extArg 2.0 [const]
alpha    param 1.5 -0.2/+0.3 [0,4]
r_form   rateParam sr bkg2 @0*@1 alpha,fixed_c
exp_grp  group = lumi jes
sr autoMCStats 10 0 1
c_reg constr @0-1 alpha 0.5
pdf_a discrete
";
    let card2 = "\
imax 1
jmax 2
kmax *
---
bin sr_cnt
observation 18
---
bin      sr_cnt sr_cnt sr_cnt
process  sigB   sigA   bkg1
process  -1     0      1
rate     3      2      13
---
lumi     lnN   1.02  1.02  1.02
jes      lnN   1.05  -     1.04
sf_bkg   rateParam sr_cnt bkg1 1.0 [0,5]
alpha    extArg 1.5 [0,4]
fixed_c  extArg 2.0 [const]
alpha    param 1.5 -0.2/+0.3 [0,4]
exp_grp  group = lumi
pdf_b discrete
";
    let p1 = write_card(&dir, "era1/card1.txt", card1);
    let p2 = write_card(&dir, "era2/card2.txt", card2);
    let out_dir = dir.join("combined_out");

    let opts = CombineCardsOptions {
        prune_unused_systematics: true,
        out_dir: Some(out_dir.clone()),
        xc: Vec::new(),
        ic: Vec::new(),
    };
    let combined = combine_cards(
        &[(Some("y2017".into()), p1), (Some("y2018".into()), p2)],
        &opts,
    )
    .expect("combine_cards succeeds");

    // Channel naming: multi-bin gets y2017_sr, y2017_cr_ws; single-bin gets y2018
    assert_eq!(combined.bins, vec!["y2017_sr", "y2017_cr_ws", "y2018"]);
    assert_eq!(combined.observation, vec![25.0, 40.0, 18.0]);

    // Shapes: counting card gets synthesized `shapes * y2018 FAKE`; shape card paths rebased to ../era1/...
    let fake_line = combined
        .shapes
        .iter()
        .find(|s| s.channel == "y2018")
        .expect("FAKE shape synthesized for counting card");
    assert_eq!(fake_line.process, "*");
    assert_eq!(fake_line.file, "FAKE");

    let sr_shape = combined
        .shapes
        .iter()
        .find(|s| s.channel == "y2017_sr")
        .unwrap();
    assert_eq!(sr_shape.file, "../era1/hists_a.root");
    assert_eq!(sr_shape.histogram, "sr/$PROCESS");
    assert_eq!(
        sr_shape.systematic.as_deref(),
        Some("sr/$PROCESS_$SYSTEMATIC")
    );

    let ws_shape = combined
        .shapes
        .iter()
        .find(|s| s.channel == "y2017_cr_ws")
        .unwrap();
    assert_eq!(ws_shape.file, "../era1/ws.root");
    assert_eq!(ws_shape.histogram, "w:cr_ws_$PROCESS");

    // Process IDs: signals <= 0 (sigA, sigB -> -1, 0), backgrounds >= 1 (bkg1, bkg2 -> 1, 2)
    assert_eq!(combined.process_ids.len(), combined.cells.len());
    for ((_, proc_name), &pid) in combined.cells.iter().zip(&combined.process_ids) {
        if combined.signals.contains(proc_name) {
            assert!(pid <= 0, "signal {proc_name} got pid {pid}");
        } else {
            assert!(pid > 0, "background {proc_name} got pid {pid}");
        }
    }
    // Matching process name (`sigA`, `bkg1`) has identical process ID across all bins
    let sig_a_ids: Vec<i64> = combined
        .cells
        .iter()
        .zip(&combined.process_ids)
        .filter(|((_, p), _)| p == "sigA")
        .map(|(_, &id)| id)
        .collect();
    assert!(sig_a_ids.windows(2).all(|w| w[0] == w[1]));

    // `jes` promoted from shape (card1) + lnN (card2) to `shape?`!
    let jes = combined
        .shape_systs
        .iter()
        .find(|s| s.name == "jes")
        .unwrap();
    assert_eq!(jes.kind, "shape?");
    assert_eq!(jes.scales.len(), 4);

    // `autoMCStats` rewritten strictly to `y2017_sr` (NOT leaking onto `y2018`!)
    assert_eq!(combined.auto_mc_stats.len(), 1);
    assert_eq!(combined.auto_mc_stats[0].channel, "y2017_sr");

    // `rateParam` targets expanded & rewritten cleanly
    let sf = combined
        .rate_params
        .iter()
        .find(|r| r.name == "sf_bkg")
        .unwrap();
    assert_eq!(
        sf.targets,
        vec![
            ("y2017_sr".into(), "bkg1".into()),
            ("y2017_cr_ws".into(), "bkg1".into()),
            ("y2018".into(), "bkg1".into()),
        ]
    );
    assert_eq!(
        combined.formulas[0].targets,
        vec![("y2017_sr".into(), "bkg2".into())]
    );

    // Deduplicated `param`, `extArg`, `constr`, merged `group`, both `discrete`s kept
    assert_eq!(combined.params.len(), 1);
    assert_eq!(combined.ext_args.len(), 2);
    assert_eq!(combined.constants, vec!["fixed_c"]);
    assert_eq!(combined.constrs.len(), 1);
    assert_eq!(combined.discretes.len(), 2);
    assert_eq!(combined.groups[0].0, "exp_grp");
    assert_eq!(combined.groups[0].1, vec!["lumi", "jes"]);

    // Round-trip: format_datacard -> datacard::parse produces identical AST!
    let formatted = format_datacard(&combined);
    let reparsed =
        datacard::parse(&combined.path, &formatted).expect("formatted card parses cleanly");
    assert_eq!(reparsed.bins, combined.bins);
    assert_eq!(reparsed.observation, combined.observation);
    assert_eq!(reparsed.cells, combined.cells);
    assert_eq!(reparsed.rates, combined.rates);
    assert_eq!(reparsed.signals, combined.signals);
    assert_eq!(reparsed.process_ids, combined.process_ids);
    assert_eq!(reparsed.shapes, combined.shapes);
    assert_eq!(reparsed.lognormals, combined.lognormals);
    assert_eq!(reparsed.gammas, combined.gammas);
    assert_eq!(reparsed.shape_systs, combined.shape_systs);
    assert_eq!(reparsed.params, combined.params);
    assert_eq!(reparsed.rate_params, combined.rate_params);
    assert_eq!(reparsed.formulas, combined.formulas);
    assert_eq!(reparsed.ext_args, combined.ext_args);
    assert_eq!(reparsed.constants, combined.constants);
    assert_eq!(reparsed.auto_mc_stats, combined.auto_mc_stats);
    assert_eq!(reparsed.groups, combined.groups);
    assert_eq!(reparsed.constrs, combined.constrs);
    assert_eq!(reparsed.discretes, combined.discretes);

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn combine_cards_xc_ic_and_pr1238_pruning() {
    let dir = temp_dir("pr1238");
    let card_text = "\
imax 2
jmax 1
kmax *
---
bin sr cr
observation 12 50
---
bin      sr   sr   cr   cr
process  sig  bkg  sig  bkg
process  0    1    0    1
rate     4    8    1    49
---
lumi     lnN 1.02 1.02 1.02 1.02
cr_only  lnN -    -    -    1.15
all_dead lnN -    -    -    -
g_mix    group = lumi cr_only all_dead
g_dead   group = cr_only all_dead
";
    let p1 = write_card(&dir, "c1.txt", card_text);

    // Exclude `cr` via `--xc cr` with PR #1238 pruning ON
    let opts_prune = CombineCardsOptions {
        prune_unused_systematics: true,
        out_dir: None,
        xc: vec!["cr".into()],
        ic: Vec::new(),
    };
    let pruned = combine_cards(&[(Some(".".into()), p1.clone())], &opts_prune).unwrap();
    assert_eq!(pruned.bins, vec!["sr"]);
    let names: Vec<&str> = pruned.lognormals.iter().map(|l| l.name.as_str()).collect();
    assert_eq!(names, vec!["lumi"]);
    // `cr_only` and `all_dead` stripped from `g_mix`, and empty `g_dead` removed!
    assert_eq!(pruned.groups, vec![("g_mix".into(), vec!["lumi".into()])]);

    // Same with PR #1238 pruning OFF keeps empty systematic rows
    let opts_keep = CombineCardsOptions {
        prune_unused_systematics: false,
        out_dir: None,
        xc: vec!["cr".into()],
        ic: Vec::new(),
    };
    let kept = combine_cards(&[(Some(".".into()), p1.clone())], &opts_keep).unwrap();
    assert_eq!(kept.lognormals.len(), 3);

    // `--ic` retains only matching channels
    let opts_ic = CombineCardsOptions {
        prune_unused_systematics: true,
        out_dir: None,
        xc: Vec::new(),
        ic: vec!["cr".into()],
    };
    let only_cr = combine_cards(&[(Some(".".into()), p1)], &opts_ic).unwrap();
    assert_eq!(only_cr.bins, vec!["cr"]);
    let cr_names: Vec<&str> = only_cr.lognormals.iter().map(|l| l.name.as_str()).collect();
    assert_eq!(cr_names, vec!["lumi", "cr_only"]);

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn combine_cards_conflicts_and_nuisance_edit_rewriting() {
    let dir = temp_dir("conflicts_edits");
    let c1 = "\
imax 1
jmax 1
kmax *
---
bin sr
observation 10
---
bin      sr   sr
process  sig  bkg
process  0    1
rate     3    7
---
lumi lnN 1.02 1.02
p1 param 1.0 0.2
nuisance edit drop bkg sr lumi
";
    let c2_same = "\
imax 1
jmax 1
kmax *
---
bin sr
observation 15
---
bin      sr   sr
process  sig  bkg
process  0    1
rate     4    11
---
lumi lnN 1.02 1.02
p1 param 1.0 0.2
";
    let p1 = write_card(&dir, "c1.txt", c1);
    let p2 = write_card(&dir, "c2.txt", c2_same);

    // Unlabeled inputs get automatic `ch1`, `ch2`; card1's `nuisance edit drop bkg sr lumi`
    // is rewritten to `ch1` ONLY (so ch2's bkg keeps `lumi`!).
    let mut combined = combine_cards(
        &[(None, p1.clone()), (None, p2)],
        &CombineCardsOptions::default(),
    )
    .unwrap();
    assert_eq!(combined.bins, vec!["ch1", "ch2"]);
    assert!(!combined.edits_applied);
    assert_eq!(combined.nuisance_edits.len(), 1);
    assert_eq!(
        combined.nuisance_edits[0],
        NuisanceEdit::Drop {
            process: "bkg".into(),
            channel: "ch1".into(),
            name: "lumi".into(),
            options: Vec::new(),
        }
    );

    // Round-trip through `format_datacard` -> `datacard::parse` applies the rewritten edit!
    let text = format_datacard(&combined);
    let parsed = datacard::parse("combined.txt", &text).unwrap();
    let lumi_parsed = parsed.lognormals.iter().find(|l| l.name == "lumi").unwrap();
    // Cells: 0=(ch1,sig), 1=(ch1,bkg), 2=(ch2,sig), 3=(ch2,bkg); only cell 1 dropped!
    assert_eq!(
        lumi_parsed
            .effects
            .iter()
            .map(|e| e.cell)
            .collect::<Vec<_>>(),
        vec![0, 2, 3]
    );
    // In-memory `apply_edits` gives exact same result
    apply_edits(&mut combined).unwrap();
    assert_eq!(combined.lognormals[0].effects, parsed.lognormals[0].effects);

    // Conflicting symmetric `param` sigma MUST error (fixes combineCards.py's a[1] != a[1] bug!)
    let c2_bad_param = c2_same.replace("p1 param 1.0 0.2", "p1 param 1.0 0.5");
    let p2_bad = write_card(&dir, "c2_bad_param.txt", &c2_bad_param);
    let err = combine_cards(
        &[(None, p1.clone()), (None, p2_bad)],
        &CombineCardsOptions::default(),
    )
    .unwrap_err();
    assert!(err.contains("conflicting param"), "{err}");

    // Conflicting `extArg` MUST error
    let c1_ext = format!("{c1}k extArg 1.0 [0,5]\n");
    let c2_ext = format!("{c2_same}k extArg 2.0 [0,5]\n");
    let d1 = datacard::parse_raw("c1_ext.txt", &c1_ext).unwrap();
    let d2 = datacard::parse_raw("c2_ext.txt", &c2_ext).unwrap();
    let err_ext =
        combine_datacards(&[(None, d1), (None, d2)], &CombineCardsOptions::default()).unwrap_err();
    assert!(err_ext.contains("conflicting extArg"), "{err_ext}");

    // Duplicate `discrete` across cards MUST error
    let c1_disc = format!("{c1}cat_idx discrete\n");
    let c2_disc = format!("{c2_same}cat_idx discrete\n");
    let d1 = datacard::parse_raw("c1_d.txt", &c1_disc).unwrap();
    let d2 = datacard::parse_raw("c2_d.txt", &c2_disc).unwrap();
    let err_disc =
        combine_datacards(&[(None, d1), (None, d2)], &CombineCardsOptions::default()).unwrap_err();
    assert!(err_disc.contains("discrete"), "{err_disc}");

    // Signal/background process conflict MUST error
    let c2_sb = c2_same.replace("process  0    1", "process  1    0");
    let d1 = datacard::parse_raw("c1_sb.txt", c1).unwrap();
    let d2 = datacard::parse_raw("c2_sb.txt", &c2_sb).unwrap();
    let err_sb =
        combine_datacards(&[(None, d1), (None, d2)], &CombineCardsOptions::default()).unwrap_err();
    assert!(
        err_sb.contains("signal") && err_sb.contains("background"),
        "{err_sb}"
    );

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn format_datacard_roundtrip_preserves_model_likelihood() {
    let text = "\
imax 2
jmax 2
kmax *
---
bin sr cr
observation 22 45
---
bin      sr   sr    sr    cr   cr
process  sig  bkg1  bkg2  sig  bkg1
process  0    1     2     0    1
rate     5    10    6     1    42
---
lumi     lnN  1.02  1.02  1.02  1.02  1.02
asym_unc lnN  0.90/1.12 - 1.05  -     0.95/1.08
flat_u   lnU  -     1.5   -     -     1.5
cr_gmn   gmN 12 -   -     0.5   -     -
sf       rateParam * bkg1 1.0 [0,5]
alpha    extArg 1.0 [0,4]
c0       extArg 0.5 [const]
alpha    param 1.0 -0.15/+0.25 [0,4]
f_bkg2   rateParam sr bkg2 @0+@1 alpha,c0
g_exp    group = lumi asym_unc
nuisance edit freeze lumi
";
    let orig: Datacard = datacard::parse("orig.txt", text).unwrap();
    let serialized = format_datacard(&orig);
    let rt: Datacard = datacard::parse("rt.txt", &serialized).unwrap();

    let m_orig = Model::new(&orig, None).unwrap();
    let m_rt = Model::new(&rt, None).unwrap();
    assert_eq!(m_orig.names, m_rt.names);
    assert_eq!(m_orig.constant, m_rt.constant);
    assert_eq!(m_orig.bounds, m_rt.bounds);
    let (nll1, g1) = m_orig.nll_and_grad(&m_orig.initial);
    let (nll2, g2) = m_rt.nll_and_grad(&m_rt.initial);
    assert!(close(nll1, nll2, 1e-12), "nll {nll1} vs {nll2}");
    for (a, b) in g1.iter().zip(&g2) {
        assert!(close(*a, *b, 1e-12), "grad {a} vs {b}");
    }
}

#[test]
fn combine_cards_multibin_nuisance_edit_rewriting_and_local_global_order() {
    let c1 = "\
imax 2
jmax 1
kmax *
---
bin sr cr
observation 12 40
---
bin      sr   sr   cr   cr
process  sig  bkg  sig  bkg
process  0    1    0    1
rate     4    8    1    39
---
lumi  lnN 1.02 1.02 1.02 1.02
jec   lnN 1.05 1.05 1.05 1.05
nuisance edit rename jec jec_global
nuisance edit drop * cr lumi
nuisance edit rename bkg * lumi lumi_bkg
";
    let c2 = "\
imax 1
jmax 1
kmax *
---
bin sr
observation 15
---
bin      sr   sr
process  sig  bkg
process  0    1
rate     5    10
---
lumi  lnN 1.02 1.02
jec   lnN 1.05 1.05
";
    let d1 = datacard::parse_raw("era1/c1.txt", c1).unwrap();
    let d2 = datacard::parse_raw("era2/c2.txt", c2).unwrap();
    let combined = combine_datacards(
        &[(Some("e1".into()), d1), (Some("e2".into()), d2)],
        &CombineCardsOptions::default(),
    )
    .unwrap();
    // Global rename is ordered AFTER local edits
    assert!(!combined.nuisance_edits.first().unwrap().is_global_rename());
    assert!(combined.nuisance_edits.last().unwrap().is_global_rename());

    let text = format_datacard(&combined);
    let parsed = datacard::parse("comb.txt", &text).unwrap();
    // Global rename renamed jec -> jec_global across ALL channels (e1_sr, e1_cr, e2)
    assert!(!parsed.lognormals.iter().any(|l| l.name == "jec"));
    let jec_g = parsed
        .lognormals
        .iter()
        .find(|l| l.name == "jec_global")
        .unwrap();
    assert_eq!(jec_g.effects.len(), 6);
    // `drop * cr lumi` applied ONLY to `e1_cr`, NOT `e1_sr` or `e2`
    // `rename bkg * lumi lumi_bkg` applied ONLY to `e1`'s bkg (`e1_sr` since `e1_cr` was dropped)
    let lumi = parsed.lognormals.iter().find(|l| l.name == "lumi").unwrap();
    let lumi_cells: Vec<(&str, &str)> = lumi
        .effects
        .iter()
        .map(|e| {
            (
                parsed.cells[e.cell].0.as_str(),
                parsed.cells[e.cell].1.as_str(),
            )
        })
        .collect();
    assert_eq!(
        lumi_cells,
        vec![("e1_sr", "sig"), ("e2", "sig"), ("e2", "bkg")]
    );
    let lumi_bkg = parsed
        .lognormals
        .iter()
        .find(|l| l.name == "lumi_bkg")
        .unwrap();
    let bkg_cells: Vec<(&str, &str)> = lumi_bkg
        .effects
        .iter()
        .map(|e| {
            (
                parsed.cells[e.cell].0.as_str(),
                parsed.cells[e.cell].1.as_str(),
            )
        })
        .collect();
    assert_eq!(bkg_cells, vec![("e1_sr", "bkg")]);
}

#[test]
fn nuisance_edit_local_rateparam_rename_drop_and_unconditional_flip() {
    let text = "\
imax 2
jmax 1
kmax *
---
bin ch1 ch2
observation 10 20
---
bin      ch1  ch1  ch2  ch2
process  sig  bkg  sig  bkg
process  0    1    0    1
rate     3    7    5    15
---
sym_lnn  lnN 1.10 0.90 1.20 0.80
sh_sys   shape 1 1 1 1
sf_bkg   rateParam * bkg 1.0 [0,5]
g_rp     group = sf_bkg
nuisance edit flip * ch1 sym_lnn
nuisance edit changepdf sh_sys shapeN
nuisance edit rename bkg ch2 sf_bkg sf_bkg_ch2
nuisance edit drop bkg ch1 sf_bkg
";
    let card = datacard::parse("rp_ops.txt", text).unwrap();
    // Unconditional flip swapped both positive and negative on ch1, left ch2 intact
    let sym = card
        .lognormals
        .iter()
        .find(|l| l.name == "sym_lnn")
        .unwrap();
    assert!(close(sym.effect(0).unwrap().1, 1.0 / 1.10, 1e-12));
    assert!(close(sym.effect(1).unwrap().1, 1.0 / 0.90, 1e-12));
    assert!(close(sym.effect(2).unwrap().1, 1.20, 1e-12));
    assert!(close(sym.effect(3).unwrap().1, 0.80, 1e-12));

    // shape -> shapeN
    let sh = card
        .shape_systs
        .iter()
        .find(|s| s.name == "sh_sys")
        .unwrap();
    assert_eq!(sh.kind, "shapeN");
    let idx = card.systematics.iter().position(|s| s == "sh_sys").unwrap();
    assert_eq!(card.first_kinds[idx], "shapeN");

    // sf_bkg moved ch2 to sf_bkg_ch2, then ch1 dropped -> only sf_bkg_ch2 remains, group updated!
    assert!(!card.rate_params.iter().any(|r| r.name == "sf_bkg"));
    let sf2 = card
        .rate_params
        .iter()
        .find(|r| r.name == "sf_bkg_ch2")
        .unwrap();
    assert_eq!(sf2.targets, vec![("ch2".into(), "bkg".into())]);
    assert_eq!(
        card.groups,
        vec![("g_rp".into(), vec!["sf_bkg_ch2".into()])]
    );
}
