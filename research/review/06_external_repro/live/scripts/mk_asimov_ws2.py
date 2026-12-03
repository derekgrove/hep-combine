# Runs inside the Combine container (PyROOT). Two-Gaussian (RooAddPdf) signal on an exponential background.
# Background yields are the ones the audit harness printed for B_eff = 1e4 (B_eff = S^2 / int s^2/b).
import ROOT
ROOT.gROOT.SetBatch(True)
ROOT.RooMsgService.instance().setGlobalKillBelow(ROOT.RooFit.WARNING)
ROOT.RooRandom.randomGenerator().SetSeed(12345)

def make(tag, mean, sigma, nb, ns=100.0, lo=100., hi=1000., nbins=3600, slope=-0.004, frac=0.7):
    w = ROOT.RooWorkspace("w")
    x = ROOT.RooRealVar("x", "x", lo, hi); x.setBins(nbins)
    m = ROOT.RooRealVar("mean", "mean", mean); m.setConstant(True)
    s1 = ROOT.RooRealVar("sigma1", "sigma1", sigma); s1.setConstant(True)
    s2 = ROOT.RooRealVar("sigma2", "sigma2", 3.0 * sigma); s2.setConstant(True)
    f = ROOT.RooRealVar("frac", "frac", frac); f.setConstant(True)
    k = ROOT.RooRealVar("slope", "slope", slope); k.setConstant(True)
    g1 = ROOT.RooGaussian("g1", "g1", x, m, s1)
    g2 = ROOT.RooGaussian("g2", "g2", x, m, s2)
    sig = ROOT.RooAddPdf("sig", "sig", ROOT.RooArgList(g1, g2), ROOT.RooArgList(f))
    bkg = ROOT.RooExponential("bkg", "bkg", x, k)
    data = bkg.generate(ROOT.RooArgSet(x), 1000); data.SetName("data_obs")
    for o in (sig, bkg, data):
        getattr(w, "import")(o)
    w.writeToFile("ws_%s.root" % tag)
    with open("card_%s.txt" % tag, "w") as fh:
        fh.write("imax 1\njmax 1\nkmax 0\n----------\n")
        for p in ("sig", "bkg", "data_obs"):
            fh.write("shapes %-8s ch ws_%s.root w:%s\n" % (p, tag, p))
        fh.write("----------\nbin ch\nobservation -1\n----------\n")
        fh.write("bin      ch   ch\nprocess  sig  bkg\nprocess  0    1\n")
        fh.write("rate     %.10g  %.10g\n----------\n" % (ns, nb))
    print("made %s: mean=%.5f sigma=%g (0.7 G(sigma) + 0.3 G(3 sigma)) S=%g NB=%.7g bins=%d" % (tag, mean, sigma, ns, nb, nbins))

make("C1", 508.16406, 3.0, 8.283022e5)
make("C2", 504.64844, 3.0, 8.167357e5)
make("C3", 505.35156, 2.0, 1.228516e6)
