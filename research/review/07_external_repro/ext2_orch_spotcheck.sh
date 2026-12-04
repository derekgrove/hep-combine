#!/bin/bash
# ext2_orch_spotcheck.sh -- one CLI command per headline verdict / finding of
# research/review/07_EXTERNAL_WAVE4_AND_V101_AUDIT.md, so the audit numbers can be re-checked against any build.
#
#   usage: ext2_orch_spotcheck.sh /path/to/combine-fit [python-with-uproot]
#
# Every block prints "audit:" = what b58cd41 printed and the reference it should equal, then what the given
# binary prints now. Inputs come from this directory and ../06_external_repro; all outputs go to a temporary
# directory that is removed at the end. Nothing in the repository is modified. Harness-based checks (library
# API, fuzz replay) are listed at the bottom as comments; their sources are the ext2_<key>_*.rs files here.
set -u
CF=$(cd "$(dirname "$1")" && pwd)/$(basename "$1"); PY=${2:-}
B=$(cd "$(dirname "$0")" && pwd); R1=$B/../06_external_repro; REPO=$B/../../..
T=$(mktemp -d); trap 'rm -rf "$T"' EXIT; cd "$T" || exit 1
export RAYON_NUM_THREADS=${RAYON_NUM_THREADS:-2}
h(){ printf '\n### %s\n    audit: %s\n' "$1" "$2"; }
"$CF" --version

echo; echo "================ Part A: fixes that hold (regression guards) ================"
h "REV-STAT-01 card A, MultiDimFit singles" "r : -1.646 -0.354/+2.637   [Combine -1.645 -0.355/+2.636; 8c8e2ba gave -2.000]"
cp -R "$R1/live/inputs/stat01" a && (cd a && "$CF" combine -M MultiDimFit card.txt --algo singles -m 125 --rMin -2 --rMax 2 2>&1 | grep -E '^ +r :')
h "REV-STAT-02(a) post-fit band, free and with frozen autoMCStats" "bpostfit_err 8.16497 [exact 8.1650; was 10.8012] and 7.07107 [exact 7.0711]"
(cd "$R1/p0diag_inputs/a" && "$CF" diagnostics bb.txt --out "$T/da" --no-plots >/dev/null 2>&1; tail -1 "$T/da/fitDiagnosticsCSV.csv"
 "$CF" diagnostics bb.txt --out "$T/daf" --no-plots --freeze-groups autoMCStats >/dev/null 2>&1; tail -1 "$T/daf/fitDiagnosticsCSV.csv")
h "EXT-13 masked-channel band, two different hidden SR count files" "8.038 and 5.533 in both [exact 8.038 / 5.533; was 6.16/4.24 vs 4.68/2.94]"
for v in 347_263 61_37; do mkdir -p c_$v && cp "$R1/p0diag_inputs/c/card.txt" c_$v/ && cp "$R1/p0diag_inputs/c/shapes_sr$v.root" c_$v/shapes.root &&
  (cd c_$v && "$CF" diagnostics card.txt --mask mask_SR=1 --out o --no-plots 2>&1 | grep MASKED | awk -v v=$v '{printf "    hidden %s: %s %s\n", v, $2, $6}'); done

echo; echo "================ Part A: remnants ================"
h "REV-STAT-03 front end, --rule Pmu --cl 0.9" "Expected 16.0%: r < 0.2277   [Combine 0.5662]"
"$CF" combine -M AsymptoticLimits "$R1/live/inputs/count.txt" --run blind --rule Pmu --cl 0.9 2>&1 | grep -E 'Expected 16'
h "EXT-23 (EXT-03/04 remnant) floating signal mass +-50, blind median" "Expected 50.0%: r < 26.2883   [Combine 2.1797]"
"$CF" combine "$B/live/pdf/inputs/card_F1.txt" -M AsymptoticLimits --run blind -m 125 2>&1 | grep -E 'Expected 50'
h "EXT-26 (EXT-16 remnant) sigma_r with a bound-held parameter: B1, then B1 plus an unrelated empty bin" "0.7558 then 0.4078   [Combine 0.4054 on both]"
for c in B1_boundcorr B1b_boundcorr_plus_empty; do "$CF" fit "$B/eng_inputs/cov/$c.txt" 2>&1 | grep -E '^ *r ' | head -1; done
h "EXT-28 (EXT-15 remnant) 1-POI grid scan on a two-minimum card" "deltaNLL 0.0 at r=3.3333 and r=4.2857, no warning   [Combine -0.72320 / -0.94619]"
"$CF" combine -M MultiDimFit --algo grid --points 21 "$B/front_inputs/F7_twomin.txt" -n Grid >g.out 2>g.err; echo "    rc=$? warnings=$(cat g.out g.err | grep -ci warn)"
[ -n "$PY" ] && "$PY" -I -c "
import uproot
a=uproot.open('higgsCombineGrid.MultiDimFit.mH120.root')['limit'].arrays(['r','deltaNLL'],library='np')
print('   ',[(round(float(r),4),round(float(d),5)) for r,d in zip(a['r'],a['deltaNLL'])][4:6])"
h "EXT-29 (EXT-15 remnant) HybridNew on a card whose fit fails (native fit: Hessian not positive definite)" "Limit: r < 13.939 +/- 3.0341e-08, rc 0, nothing on stderr"
"$CF" combine -M HybridNew -T 50 --rRelAcc 0.2 "$B/front_inputs/F2_cliff.txt" >h.out 2>h.err; echo "    rc=$? stderr_lines=$(wc -l <h.err | tr -d ' ')"; grep '^Limit' h.out
h "EXT-33 / EXT-35: library harnesses only" "see the comments at the end of this script"

echo; echo "================ Part B: Wave 4 ================"
h "EXT-21 pyhf export of a card with a rateParam formula: observed limit on the card, then on its own re-imported export" "1.4283 then 1.6788, no warning   [Combine 1.4262; real pyhf on the export 1.6788]"
"$CF" limits "$B/interop_inputs/cards/s5_rateformula.txt" 2>&1 | grep -E 'observed'
"$CF" hs3 "$B/interop_inputs/cards/s5_rateformula.txt" --to-pyhf s5.json 2>&1 | grep -ci -E 'warn|rateParam|dropp' | sed 's/^/    warning lines on export: /'
"$CF" hs3 s5.json --limits 2>&1 | grep -i -E 'observed'
h "EXT-22 simplified likelihood: full-model observed limit, then SLv2 from the same data" "3.6822 then 3.4428   [pre-fit moments give 3.6951]"
"$CF" limits "$B/interop_inputs/cards/sl_gauss.txt" 2>&1 | grep -E 'observed'
"$CF" simplified "$B/interop_inputs/cards/sl_gauss.txt" --toys 20000 --seed 7 --limits 2>&1 | grep -E 'Observed'
h "EXT-24 global-impacts on the 1,786-bin card with the default r range (needs cms_combine_showcase/)" "Global-Observable Impacts on r: 0 +- 0 (...), rc 0; fit gives r +0.0000 +- 0.4398"
C=$REPO/cms_combine_showcase/card1_cms_susy_1786bin_88lnN/TChiWZ_1786bin_88lnN_autoMCStats.txt
if [ -f "$C" ]; then "$CF" global-impacts "$C" --mass 120 2>/dev/null | grep -E 'Global-Observable'; "$CF" fit "$C" --mass 120 2>&1 | grep -E '^r '; else echo "    (card not present: skipped)"; fi
h "EXT-27 krylov-fit error on a card with parameter scales 1e-3 and 1e6" "r +0.001000 +/- 0.000044, converged   [exact 0.0002247]"
"$CF" krylov-fit "$B/eng_inputs/cov/N6_3_6.txt" 2>&1 | grep -E '^ *r .*\+/-'
h "EXT-30 HybridNew limit uncertainty (-T 50)" "Limit: r < 2.72816 +/- 1.7731e-07   [Combine 2.78811 +/- 0.125; seed-to-seed sd 0.047]"
"$CF" combine -M HybridNew -T 50 --rRelAcc 0.2 -s 1 "$B/front_inputs/F5_count.txt" 2>&1 | grep '^Limit'
h "EXT-31a BayesianSimple, n=100 b=80, default range" "Limit: r < 19.4223   [Combine 38.1509 after extending rMax to 80]"
"$CF" combine -M BayesianSimple "$B/front_inputs/c100_80.txt" 2>&1 | grep '^Limit'
h "EXT-31b BayesianToyMC -i 500 vs -i 50000" "identical: r < 12.1707 +/- 0.023165 twice (-i ignored)"
for i in 500 50000; do "$CF" combine -M BayesianToyMC -i $i -s 1 "$B/front_inputs/c10_5_lnN.txt" 2>&1 | grep '^Limit'; done
h "EXT-29b MarkovChainMC where the posterior is zero everywhere" "Limit: r < -5.5 ... split-Rhat = 1, ESS = 4000, accept = 0.000, rc 0"
"$CF" combine -M MarkovChainMC -i 2000 --tries 2 "$B/front_inputs/F5_count.txt" --rMin -10 --rMax -1 2>&1 | grep -A1 '^Limit'
h "EXT-32a ChannelCompatibilityCheck, default command" "chB -0.5000, Chi2 9.8652   [Combine: chB 0.0000, 9.11151]"
"$CF" combine -M ChannelCompatibilityCheck "$B/live/diag/inputs/ccc/ccc1f.txt" -n .s1 2>&1 | grep -E '^chB|Chi2'
h "EXT-32b ChannelCompatibilityCheck --group ee=0,5 --group mm" "groups ee_1, ee_2, mm; Chi2 0.1038   [Combine: groups ee, mm; 0.0644448]"
"$CF" combine -M ChannelCompatibilityCheck "$B/live/diag/inputs/ccc/ccc5f.txt" --group ee=0,5 --group mm -n .s2 2>&1 | grep -E '^(ee|mm)|Chi2' | cut -c1-70
h "EXT-34 prune-card --drop-zero-bkg on a gmN 0 background: median limit before, after" "exp0 4.5445 then 3.404   [Combine 4.5469 then 3.4062]"
"$CF" limits "$B/bnb_inputs/prune_gmn0.txt" 2>&1 | grep expected | cut -c1-70
(cd "$B/bnb_inputs" && "$CF" prune-card prune_gmn0.txt --drop-zero-bkg --out "$T/p.txt" >/dev/null 2>&1); "$CF" limits p.txt 2>&1 | grep expected | cut -c1-70
h "EXT-37 inverted bounds: pyhf JSON, and --rMax < 0" "two panics (exit 101): min > max, or either was NaN"
"$CF" hs3 "$B/interop_inputs/json_adv/bounds_inverted.json" --fit >/dev/null 2>p1.err; echo "    rc=$? $(grep -c panicked p1.err) panic line(s)"
"$CF" combine -M AsymptoticLimits "$B/front_inputs/F5_count.txt" --rMin -10 --rMax -1 >/dev/null 2>p2.err; echo "    rc=$? $(grep -c panicked p2.err) panic line(s)"
h "EXT-39 narrow-peak binning warning on a workspace declared with 3600 bins" "native limits: warns about RooFit's default 100-bin width; front end: prints nothing on the 100-bin card either"
echo "    (cards live in the audit scratch; see findings/pdf.md, pdf-1)"
echo
# ---- harness-based checks (build the ext2_<key>_*.rs sources as examples/ of the audited tree) ----
# EXT-23  LO=100 HI=180 LAM=-0.03 MHLO=100 MHHI=180 pdf_attack mhfree <sigma> 125 1e4   (scope of the mesh defect)
#         -> sigma 1.5: median 2.69410253 (reference 2.69410246); 0.3: 2.70623725 (2.82445551); 0.2: 11.05833524 (2.83738498)
# EXT-25  eng_gimpacts <rc/c39/card.txt> -10 20          -> prop_binch1_bin4 reported 0, brute force -1.7245
#         (cards: python -I ext2_eng_mk_random_cards.py <dir> 60 2026)
# EXT-33  bnb_main two mh_float=1 mh_init=115.23 siga=0.3 sigb=8 a_bumps=122.44:189,134.81:46,116.70:87 \
#           b_bumps=141.81:743,121.07:731 sa=168 sb=993 fa=0.13 fb=0.75 mh_con=10 mh_con_mean=129.74 n_a=2
#         -> Exhaustive [0,0,1] 98.462501; BranchAndBound [1,1,0] 118.723461 after 4/8, no warning
# EXT-35  interop fuzz replay: L1 hgg_multipdf_ws.root, mutant index 483 -> allocation request 4,278,202,393 bytes
# EXT-36  ext2_interop_sl.rs: SLv2 with m3 = 2x the representable bound -> reproduced m3 = 22.627 (input 45.255), no error
# EXT-38  pdf_generic2 asimov -> hidden narrow peak: Z 50.13 instead of 100.27, median 4.9602 vs 0.19994
