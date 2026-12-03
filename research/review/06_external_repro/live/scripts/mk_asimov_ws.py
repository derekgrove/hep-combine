# Runs inside the Combine container (PyROOT). Writes unbinned workspaces + datacards for the
# narrow-peak Asimov comparison: signal Gaussian on an exponential background, no nuisances.
# B_eff = 2*sqrt(pi)*sigma*b(M) (background events "under the peak"), S = z*sqrt(B_eff).
import math, sys
import ROOT
ROOT.gROOT.SetBatch(True)
ROOT.RooMsgService.instance().setGlobalKillBelow(ROOT.RooFit.WARNING)
ROOT.RooRandom.randomGenerator().SetSeed(12345)

def make(tag, lo, hi, nbins, mean, sigma, slope, beff, z=1.0):
    w = ROOT.RooWorkspace("w")
    x = ROOT.RooRealVar("x", "x", lo, hi)
    if nbins:
        x.setBins(nbins)
    m = ROOT.RooRealVar("mean", "mean", mean); m.setConstant(True)
    s = ROOT.RooRealVar("sigma", "sigma", sigma); s.setConstant(True)
    k = ROOT.RooRealVar("slope", "slope", slope); k.setConstant(True)
    sig = ROOT.RooGaussian("sig", "sig", x, m, s)
    bkg = ROOT.RooExponential("bkg", "bkg", x, k)
    pb = abs(slope) * math.exp(slope * mean) / (math.exp(slope * lo) - math.exp(slope * hi))
    nb = beff / (2.0 * math.sqrt(math.pi) * sigma * pb)
    ns = z * math.sqrt(beff)
    data = bkg.generate(ROOT.RooArgSet(x), 1000)
    data.SetName("data_obs")
    getattr(w, "import")(sig)
    getattr(w, "import")(bkg)
    getattr(w, "import")(data)
    w.writeToFile("ws_%s.root" % tag)
    with open("card_%s.txt" % tag, "w") as f:
        f.write("imax 1\njmax 1\nkmax 0\n----------\n")
        f.write("shapes sig      ch ws_%s.root w:sig\n" % tag)
        f.write("shapes bkg      ch ws_%s.root w:bkg\n" % tag)
        f.write("shapes data_obs ch ws_%s.root w:data_obs\n" % tag)
        f.write("----------\nbin ch\nobservation -1\n----------\n")
        f.write("bin      ch   ch\nprocess  sig  bkg\nprocess  0    1\n")
        f.write("rate     %.10g  %.10g\n----------\n" % (ns, nb))
    print("made %s: x in [%g,%g] bins=%d mean=%.6f sigma=%g slope=%g Beff=%g S=%.6g NB=%.10g"
          % (tag, lo, hi, x.getBins(), mean, sigma, slope, beff, ns, nb))

# tag, lo, hi, nbins (0 = RooFit default 100), mean, sigma, slope, B_eff
make("N1", 100., 1000., 3600, 493.890625, 0.5, -0.004, 1e4)   # worst peak position found by the audit
make("N2", 100., 1000., 3600, 507.8125,   0.5, -0.004, 1e4)   # best peak position
make("N3", 100., 1000., 0,    493.890625, 0.5, -0.004, 1e4)   # same as N1, default 100 bins
make("N4", 100., 1000., 3600, 493.890625, 0.5, -0.004, 1e6)   # same as N1, 100x more background
make("H1", 100., 180.,  320,  125.0,      1.5, -0.03,  1e4)   # H->gamma gamma-like control
