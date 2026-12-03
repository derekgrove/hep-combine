# Writes a RooWorkspace whose dataset uses a RooCompositeDataStore (RooFit::Link), with the two
# sub-datasets listing their observables in different orders.  Run with PyROOT (ROOT 6.30).
import ROOT
ROOT.gROOT.SetBatch(True)
x = ROOT.RooRealVar("x", "x", 0, 10)
y = ROOT.RooRealVar("y", "y", 100, 200)
cat = ROOT.RooCategory("cat", "cat")
cat.defineType("a"); cat.defineType("b")
dsA = ROOT.RooDataSet("dsA", "dsA", ROOT.RooArgSet(x, y))
dsB = ROOT.RooDataSet("dsB", "dsB", ROOT.RooArgSet(y, x))
for i in range(5):
    x.setVal(1 + i); y.setVal(101 + i); dsA.add(ROOT.RooArgSet(x, y))
for i in range(3):
    x.setVal(7 + 0.5 * i); y.setVal(170 + i); dsB.add(ROOT.RooArgSet(y, x))
comb = ROOT.RooDataSet("comb", "comb", ROOT.RooArgSet(x, y), ROOT.RooFit.Index(cat), ROOT.RooFit.Link("a", dsA), ROOT.RooFit.Link("b", dsB))
print("store class before import:", comb.store().ClassName())
print("sub-store variable order: A =", [v.GetName() for v in dsA.get()], " B =", [v.GetName() for v in dsB.get()])
w = ROOT.RooWorkspace("w", "w")
getattr(w, "import")(comb)
d = w.data("comb")
print("store class in workspace:", d.store().ClassName())
w.writeToFile("composite.root")
print("TRUTH entries (index, cat, x, y):")
for i in range(d.numEntries()):
    s = d.get(i)
    print("  %d %s %.3f %.3f" % (i, s.getCatLabel("cat"), s.getRealValue("x"), s.getRealValue("y")))
f = ROOT.TFile.Open("composite.root")
print("streamer infos with 'Store':", [si.GetName() for si in f.GetStreamerInfoList() if "Store" in si.GetName()])
