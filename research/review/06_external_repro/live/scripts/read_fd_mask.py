# Runs inside the Combine container. For a FitDiagnostics file: per-channel post-fit totals with errors,
# and whether a data graph is stored for each channel (with its y values).
import sys, ROOT
f = ROOT.TFile.Open(sys.argv[1])
for d in ("shapes_prefit", "shapes_fit_b", "shapes_fit_s"):
    dd = f.Get(d)
    if not dd:
        print(d, "missing"); continue
    for k in dd.GetListOfKeys():
        ch = dd.Get(k.GetName())
        if not ch.InheritsFrom("TDirectory"):
            continue
        h = ch.Get("total_background")
        if h:
            print("%-14s %-4s total_background %s" % (d, k.GetName(), " ".join("%.4f+-%.4f" % (h.GetBinContent(i), h.GetBinError(i)) for i in range(1, h.GetNbinsX() + 1))))
        g = ch.Get("data")
        if g:
            print("%-14s %-4s data graph: %s" % (d, k.GetName(), " ".join("%.1f" % g.GetY()[i] for i in range(g.GetN()))))
        else:
            print("%-14s %-4s data graph: none" % (d, k.GetName()))
fr = f.Get("fit_b")
if fr:
    for n in ("bnorm", "lumi"):
        v = fr.floatParsFinal().find(n)
        if v: print("fit_b %s = %.4f +- %.4f" % (n, v.getVal(), v.getError()))
