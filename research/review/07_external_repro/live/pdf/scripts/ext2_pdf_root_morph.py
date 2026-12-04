# Runs in the Combine container (PyROOT, ROOT 6.30.07, Combine v10.3.1): Combine's th1fmorph (TH1D) and
# RooFit's RooMomentMorph on the same templates as examples/pdf_morph.rs. Prints JSON lines.
import json, ROOT
ROOT.gROOT.SetBatch(True)
ROOT.RooMsgService.instance().setGlobalKillBelow(ROOT.RooFit.ERROR)
ROOT.gSystem.Load("libHiggsAnalysisCombinedLimit")
ROOT.gInterpreter.Declare('#include "HiggsAnalysis/CombinedLimit/interface/th1fmorph.h"')
t = json.load(open("tpl.json"))
e = t["edges"]; n = len(e) - 1
def th1(name, c):
    h = ROOT.TH1D(name, name, n, e[0], e[-1])
    for i, v in enumerate(c): h.SetBinContent(i + 1, v)
    return h
g1, g2, g3 = th1("g1", t["g1"]), th1("g2", t["g2"]), th1("g3", t["g3"])
for p in (0.0, 0.3, 0.5, 0.77, 1.0, -0.5, 1.5):
    w = min(max(p, 0), 1)
    norm = (1 - w) * g1.Integral() + w * g2.Integral()
    h = ROOT.th1fmorph("m%s" % p, "m", g1, g2, 0.0, 1.0, p, norm, 0)
    print(json.dumps({"t": "th1fmorph", "p": p, "norm": norm, "c": [h.GetBinContent(i + 1) for i in range(n)]}))
x = ROOT.RooRealVar("x", "x", e[0], e[-1]); x.setBins(n)
m = ROOT.RooRealVar("m", "m", 0, -10, 10)
dhs, pdfs = [], ROOT.RooArgList()
for nm, h in (("g1", g1), ("g2", g2), ("g3", g3)):
    dh = ROOT.RooDataHist("dh" + nm, "", ROOT.RooArgList(x), h); dhs.append(dh)
    pdf = ROOT.RooHistPdf("p" + nm, "", ROOT.RooArgSet(x), dh, 0); dhs.append(pdf); pdfs.add(pdf)
for k in range(n):
    x.setRange("b%d" % k, e[k], e[k + 1])
modes = {"Linear": ROOT.RooMomentMorph.Linear, "NonLinear": ROOT.RooMomentMorph.NonLinear,
         "NonLinearPosFractions": ROOT.RooMomentMorph.NonLinearPosFractions,
         "NonLinearLinFractions": ROOT.RooMomentMorph.NonLinearLinFractions, "SineLinear": ROOT.RooMomentMorph.SineLinear}
for nt in (2, 3):
    pl = ROOT.RooArgList()
    for i in range(nt): pl.add(pdfs.at(i))
    mref = ROOT.TVectorD(nt)
    for i in range(nt): mref[i] = float(i)
    for mn, mode in modes.items():
        mm = ROOT.RooMomentMorph("mm_%s_%d" % (mn, nt), "", m, ROOT.RooArgList(x), pl, mref, mode)
        mm.useHorizontalMorphing(True)
        for p in (-0.5, 0.25, 0.5, 1.4, 2.5):
            m.setVal(p)
            try:
                ints = [mm.createIntegral(ROOT.RooArgSet(x), ROOT.RooFit.NormSet(ROOT.RooArgSet(x)), ROOT.RooFit.Range("b%d" % k)).getVal() for k in range(n)]
                print(json.dumps({"t": "rmm", "mode": mn, "nt": nt, "p": p, "probs": ints}))
            except Exception as ex:
                print(json.dumps({"t": "rmm", "mode": mn, "nt": nt, "p": p, "err": str(ex)}))
