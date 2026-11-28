"""Turn a Combine fitDiagnostics ROOT file into plain JSON, so combine-fit's results can be compared with it.

Run with an environment that has PyROOT (here: dwg_analysis):
    python references/extract_fitdiagnostics.py <fitDiagnostics.root> <out.json>

Written: for each fit present (fit_b, fit_s): status, covQual, minNll, edm, and every floating parameter's
post-fit value and error (with asymmetric errors when Minos ran); the pre-fit nuisances; and for each shapes
directory, each channel's total_background, total_signal and data contents and errors.
"""
import json
import sys

import ROOT

path, out = sys.argv[1], sys.argv[2]
f = ROOT.TFile.Open(path)
result = {"source": path}

for name in ("fit_b", "fit_s"):
    fr = f.Get(name)
    if not fr:
        continue
    pars = {}
    for p in fr.floatParsFinal():
        pars[p.GetName()] = {"value": p.getVal(), "error": p.getError(), "lo": p.getErrorLo(), "hi": p.getErrorHi()}
    const = {p.GetName(): p.getVal() for p in fr.constPars()}
    result[name] = {"status": fr.status(), "covQual": fr.covQual(), "minNll": fr.minNll(), "edm": fr.edm(),
                    "parameters": pars, "constant": const}

pre = f.Get("nuisances_prefit")
if pre:
    result["nuisances_prefit"] = {p.GetName(): {"value": p.getVal(), "error": p.getError()} for p in pre}

for shapes in ("shapes_prefit", "shapes_fit_b", "shapes_fit_s"):
    d = f.Get(shapes)
    if not d:
        continue
    chans = {}
    for key in d.GetListOfKeys():
        if key.GetClassName() != "TDirectoryFile":
            continue
        ch = key.ReadObj()
        entry = {}
        for what in ("total_background", "total_signal", "total"):
            h = ch.Get(what)
            if h:
                entry[what] = [[h.GetBinContent(i), h.GetBinError(i)] for i in range(1, h.GetNbinsX() + 1)]
        g = ch.Get("data")
        if g:
            entry["data"] = [g.GetPointY(i) for i in range(g.GetN())]
        chans[key.GetName()] = entry
    result[shapes] = chans

with open(out, "w") as fh:
    json.dump(result, fh, indent=1)
print(f"wrote {out}: " + ", ".join(k for k in result if k != "source"))
