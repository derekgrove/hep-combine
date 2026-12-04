# EXT-16 semantics (eng-3): Combine's Hesse sigma_r on B1 (bound R held at 0, correlated with r) and B1b
# (= B1 + an independent empty bin with its own rateParam RE). Inside the container, /tmp/extreview2_eng/cov.
cd cov
for c in B1_boundcorr B1b_boundcorr_plus_empty; do
  echo "=================== $c"
  text2workspace.py $c.txt -m 120 -o $c.root > t2w_$c.log 2>&1; echo "t2w exit=$?"
  combine -M MultiDimFit -m 120 -d $c.root --rMin 0 --rMax 20 --saveFitResult -n .$c.hesse 2>&1 | grep -v "^$" | tail -4
  python3 -c "
import ROOT
f=ROOT.TFile('multidimfit.$c.hesse.root'); fr=f.Get('fit_mdf')
print('status',fr.status(),'covQual',fr.covQual(),'edm',fr.edm(),'minNll',fr.minNll())
for p in fr.floatParsFinal(): print('  %-6s %.8g +- %.8g  (lo %.6g hi %.6g)'%(p.GetName(),p.getVal(),p.getError(),p.getMin(),p.getMax()))
"
  combine -M MultiDimFit -m 120 -d $c.root --rMin 0 --rMax 20 --algo singles -n .$c.singles 2>&1 | grep -E "^ *r :|error|Error" | head -4
done
