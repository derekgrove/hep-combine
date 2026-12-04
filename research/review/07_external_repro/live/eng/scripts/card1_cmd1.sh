# Combine command 1 on the real 1,786-bin card (inside container, /tmp/extreview2_eng/card1)
cd card1
s=$(date +%s)
text2workspace.py TChiWZ_1786bin_88lnN_autoMCStats.txt -m 120 -o ws_card1_opt.root --use-histsum --no-wrappers --no-b-only --optimize-simpdf-constraints=cms > t2w.log 2>&1
echo "t2w exit=$? elapsed=$(( $(date +%s)-s ))s"; ls -la ws_card1_opt.root
s=$(date +%s)
combine -M MultiDimFit -m 120 -d ws_card1_opt.root --algo singles -P r --rMin -1 --rMax 20 --saveNLL --saveFitResult -n .eng_singles
echo "multidimfit singles exit=$? elapsed=$(( $(date +%s)-s ))s"
python3 -c "
import ROOT
f=ROOT.TFile('higgsCombine.eng_singles.MultiDimFit.mH120.root'); t=f.Get('limit')
for e in t: print('quantileExpected=%g r=%.8f deltaNLL=%.8g nll0=%.10g nll=%.10g'%(e.quantileExpected,e.r,e.deltaNLL,e.nll0,e.nll))
"
