# Runs inside the Combine container. Prints the floating parameters of fit_s and fit_b from a fitDiagnostics file.
import sys, ROOT
f = ROOT.TFile.Open(sys.argv[1])
for name in ("fit_s", "fit_b"):
    fr = f.Get(name)
    if not fr:
        print(name, "missing"); continue
    pars = fr.floatParsFinal()
    print(name, "status", fr.status(), " ".join("%s=%+.4f+-%.4f" % (pars[i].GetName(), pars[i].getVal(), pars[i].getError()) for i in range(pars.getSize())))
    c = fr.constPars()
    print(name, "constant:", " ".join(c[i].GetName() for i in range(c.getSize()))[:300])
