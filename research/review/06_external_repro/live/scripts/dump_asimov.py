# Runs inside the Combine container. Prints the Asimov dataset saved by `combine -M GenerateOnly -t -1 --saveToys`.
import sys
import ROOT
ROOT.gROOT.SetBatch(True)
ROOT.gSystem.Load("libHiggsAnalysisCombinedLimit")
f = ROOT.TFile.Open(sys.argv[1])
d = f.Get("toys/toy_asimov")
n = d.numEntries()
print("%s: class=%s entries=%d sumw=%.6f weighted=%s" % (sys.argv[1], d.ClassName(), n, d.sumEntries(), d.isWeighted()))
xs = []
for i in range(n):
    a = d.get(i)
    xs.append((a.getRealValue("x"), d.weight()))
print("first 3:", ["%.6f w=%.4f" % t for t in xs[:3]])
print("last  2:", ["%.6f w=%.4f" % t for t in xs[-2:]])
print("spacing: %.6f" % (xs[1][0] - xs[0][0]))
