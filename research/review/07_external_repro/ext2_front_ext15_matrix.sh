#!/bin/bash
# usage: ext2_front_ext15_matrix.sh <card> <tag> [extra args...]
# Runs every combine-fit front-end method on <card>, records rc, warning lines (stderr/stdout), printed result line, output files.
CF=/private/tmp/claude-501/s/838206675021/scratchpad/r2/cf/target/release/combine-fit
PY=/private/tmp/claude-501/s/838206675021/scratchpad/r2/venv/bin/python
CARD=$(cd $(dirname $1); pwd)/$(basename $1); TAG=$2; shift 2; EXTRA="$@"
OUT=/private/tmp/claude-501/s/838206675021/scratchpad/r2/tracks/front/ext15/$TAG; rm -rf $OUT; mkdir -p $OUT
i=0
while IFS= read -r M; do
  [ -z "$M" ] && continue; i=$((i+1)); d=$OUT/m$i; mkdir -p $d; cd $d
  perl -e 'alarm 120; exec @ARGV' $CF combine $M $CARD $EXTRA > out.txt 2> err.txt; rc=$?
  w_err=$(grep -ciE "warn|converg|not finite|abnormal|EDM" err.txt); w_out=$(grep -ciE "warn|converg|not finite|abnormal|EDM" out.txt)
  res=$(grep -E "^(Observed|Expected 50|Significance|r :|Limit:|Best fit|p-value| *r *[:=]|.*Chi2|.*GoF|Toy|MCMC|Generated)" out.txt | head -2 | tr '\n' '|')
  files=$(ls *.root 2>/dev/null | tr '\n' ' ')
  rows=""; for f in $(ls higgsCombine*.root 2>/dev/null); do rows=$($PY -c "
import uproot,sys
try:
  t=uproot.open('$f')['limit']; a=t.arrays(['limit','quantileExpected'],library='np'); print('rows=%d lim=%s q=%s'%(len(a['limit']),list(a['limit'][:3]),list(a['quantileExpected'][:3])))
except Exception as e: print('nolimit:',e)" 2>&1 | tail -1); done
  printf "%-60s | rc=%3s | warn(err/out)=%s/%s | %s | %s | %s\n" "$M" "$rc" "$w_err" "$w_out" "$res" "$files" "$rows"
done <<'METHODS'
-M AsymptoticLimits --run both
-M AsymptoticLimits --run observed
-M AsymptoticLimits --run expected
-M AsymptoticLimits --run blind
-M Significance
-M FitDiagnostics
-M MultiDimFit --algo none
-M MultiDimFit --algo singles
-M MultiDimFit --algo grid --points 11
-M MultiDimFit --algo cross
-M MultiDimFit --algo random --points 5
-M MultiDimFit --algo fixed --fixedPointPOIs r=1
-M MultiDimFit --algo impact -P lumi
-M GoodnessOfFit --algo saturated
-M GoodnessOfFit --algo KS
-M GoodnessOfFit --algo AD
-M HybridNew -T 50 --rRelAcc 0.2
-M HybridNew -T 50 --singlePoint 1
-M FeldmanCousins -T 50 --points 5
-M GenerateOnly -t 3
-M BayesianSimple
-M BayesianToyMC --tries 2 -t 20
-M MarkovChainMC -i 2000 --tries 2
-M MarkovChainMC -i 1000 --tries 2 --proposal hmc
-M ChannelCompatibilityCheck
METHODS
