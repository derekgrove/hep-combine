# prints post-fit total errors from a Combine fitDiagnostics file (run inside the container with PyROOT)
import sys, ROOT
f = ROOT.TFile.Open(sys.argv[1])
for d in ("shapes_prefit", "shapes_fit_b", "shapes_fit_s"):
    dd = f.Get(d)
    if not dd: print(d, "missing"); continue
    for k in dd.GetListOfKeys():
        ch = dd.Get(k.GetName())
        if not ch.InheritsFrom("TDirectory"): continue
        for hn in ("total", "total_background", "total_signal"):
            h = ch.Get(hn)
            if h: print("%-14s %-6s %-17s %s" % (d, k.GetName(), hn, " ".join("%.4f+-%.4f" % (h.GetBinContent(i), h.GetBinError(i)) for i in range(1, h.GetNbinsX() + 1))))
