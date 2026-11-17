"""Validation cards covering every input type, with their shapes file. Run with the ROOT environment."""
import array, ROOT
f = ROOT.TFile("shapes.root", "RECREATE")
def hist(name, vals, errs=None):
    h = ROOT.TH1F(name, "", len(vals), 0, len(vals))
    for i, v in enumerate(vals):
        h.SetBinContent(i + 1, v)
        h.SetBinError(i + 1, errs[i] if errs else (abs(v) ** 0.5))
    h.Write()
d = f.mkdir("A"); d.cd()
hist("data_obs", [54, 42, 33, 17, 8])
hist("sig", [1.0, 2.0, 3.0, 2.5, 1.5], [.2] * 5)
hist("bkg", [50, 38, 26, 12, 5], [3, 2.5, 2, 1.5, .9])
hist("bkg_jesUp", [55, 40, 26, 11, 4], [3, 2.5, 2, 1.5, .9])
hist("bkg_jesDown", [45, 36, 26, 13, 6.5], [3, 2.5, 2, 1.5, .9])
hist("sig_jesUp", [1.1, 2.1, 3.0, 2.4, 1.4], [.2] * 5)
hist("sig_jesDown", [.9, 1.9, 3.0, 2.6, 1.6], [.2] * 5)
hist("bkg_resUp", [51, 39, 25, 12, 5], [3, 2.5, 2, 1.5, .9])
hist("bkg_resDown", [49, 37, 27, 12, 5], [3, 2.5, 2, 1.5, .9])
hist("other", [3, 2, .5, .1, .02], [1.5, 1.1, .4, .1, .03])
d = f.mkdir("C"); d.cd()
hist("data_obs", [9, 5, 2, 1])
hist("sig", [.4, .8, 1.0, .6], [.1, .1, .1, .1])
hist("bkg", [6, 3, 1, .4], [2.2, 1.6, .9, .5])
hist("other", [2, .9, .3, 0.05], [1.2, .7, .5, .1])
hist("bkg_jesUp", [6.6, 3.1, .9, .3], [2.2, 1.6, .9, .5])
hist("bkg_jesDown", [5.4, 2.9, 1.1, .5], [2.2, 1.6, .9, .5])
d = f.mkdir("B"); d.cd()
hist("data_obs", [19, 11, 4])
hist("sig", [.5, 1, 1.5], [.1] * 3)
hist("bkg", [18, 8, 1.5], [1, .7, .4])
hist("bkg_jesUp", [20, 8, 1.2], [1, .7, .4])
hist("bkg_jesDown", [16, 8, 1.9], [1, .7, .4])
f.Close()
open("shape_plain.txt", "w").write("""imax 2
jmax 2
kmax *
---
shapes * * shapes.root $CHANNEL/$PROCESS $CHANNEL/$PROCESS_$SYSTEMATIC
---
bin A B
observation -1 -1
---
bin A A A B B B
process sig bkg other sig bkg other
process 0 1 2 0 1 2
rate 10 131 5.62 3 27.5 0
---
lumi lnN 1.025 1.025 1.025 1.025 1.025 -
bnorm lnN - 1.1 - - 1.1 -
jes shape 1 1 - - 1 -
res shape - 0.5 - - - -
""")
open("shape_auto.txt", "w").write(open("shape_plain.txt").read() + "* autoMCStats 10\n")
open("shape_auto_high.txt", "w").write(open("shape_plain.txt").read() + "* autoMCStats 0\n")
open("shapeN.txt", "w").write(open("shape_plain.txt").read().replace("jes shape", "jes shapeN").replace("res shape", "res shapeN"))
open("lowstat.txt", "w").write("""imax 1
jmax 2
kmax *
---
shapes * * shapes.root $CHANNEL/$PROCESS $CHANNEL/$PROCESS_$SYSTEMATIC
---
bin C
observation -1
---
bin C C C
process sig bkg other
process 0 1 2
rate 2.8 10.4 3.25
---
lumi lnN 1.025 1.025 1.025
jes shape - 1 -
* autoMCStats 10
""")
open("counting.txt", "w").write("""imax 3
jmax 2
kmax *
---
bin a b c
observation 25 7 2
---
bin a a a b b c c
process sig bg1 bg2 sig bg1 sig bg1
process 0 1 2 0 1 0 1
rate 3 15.2 6 2 4 1 1.6
---
lumi lnN 1.025 1.025 - 1.025 1.025 1.025 1.025
asym lnN 0.9/1.2 - 0.8/1.15 - 1.3/0.8 - -
cr gmN 40 - 0.38 - - 0.1 - 0.04
sc lnU - - 1.5 - - - -
""")
open("rate_formula.txt", "w").write("""imax 2
jmax 1
kmax *
---
bin sr cr
observation 30 200
---
bin sr sr cr cr
process sig bkg sig bkg
process 0 1 0 1
rate 5 25 0.5 190
---
lumi lnN 1.02 1.02 1.02 1.02
tf param 1 0.1
norm rateParam cr bkg 1 [0,10]
tf rateParam sr bkg 1 [0,5]
srnorm rateParam sr bkg (@0) norm
""")
