# Runs in the Combine container (PyROOT): Round-1 card N1 (Gaussian sigma 0.5 at 493.890625 on [100,1000],
# 3600 bins, B_eff 1e4, Z = 1) but with the signal mean FLOATING: F1 free in [443.890625, 543.890625];
# F2: free in [483.890625, 503.890625] (+-10, control).
import math, ROOT
ROOT.gROOT.SetBatch(True)
ROOT.RooMsgService.instance().setGlobalKillBelow(ROOT.RooFit.WARNING)
ROOT.RooRandom.randomGenerator().SetSeed(12345)
def make(tag, half, lo=100., hi=1000., nbins=3600, mean=493.890625, sigma=0.5, slope=-0.004, beff=1e4):
    w = ROOT.RooWorkspace("w")
    x = ROOT.RooRealVar("x", "x", lo, hi); x.setBins(nbins)
    m = ROOT.RooRealVar("MHs", "MHs", mean, mean - half, mean + half)
    s = ROOT.RooRealVar("sigma", "sigma", sigma); s.setConstant(True)
    k = ROOT.RooRealVar("slope", "slope", slope); k.setConstant(True)
    sig = ROOT.RooGaussian("sig", "sig", x, m, s)
    bkg = ROOT.RooExponential("bkg", "bkg", x, k)
    pb = abs(slope) * math.exp(slope * mean) / (math.exp(slope * lo) - math.exp(slope * hi))
    nb = beff / (2.0 * math.sqrt(math.pi) * sigma * pb); ns = math.sqrt(beff)
    data = bkg.generate(ROOT.RooArgSet(x), 1000); data.SetName("data_obs")
    for o in (sig, bkg, data): getattr(w, "import")(o)
    w.writeToFile("ws_%s.root" % tag)
    with open("card_%s.txt" % tag, "w") as f:
        f.write("imax 1\njmax 1\nkmax 0\n----------\n")
        for p in ("sig", "bkg", "data_obs"): f.write("shapes %-8s ch ws_%s.root w:%s\n" % (p, tag, p))
        f.write("----------\nbin ch\nobservation -1\n----------\n")
        f.write("bin      ch   ch\nprocess  sig  bkg\nprocess  0    1\n")
        f.write("rate     %.10g  %.10g\n----------\n" % (ns, nb))
    print("made", tag, "half", half, "S", ns, "NB", nb)
make("F1", 50.0)
make("F2", 10.0)
