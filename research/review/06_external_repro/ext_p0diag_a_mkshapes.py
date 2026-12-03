import sys, numpy as np, uproot
from uproot.writing.identify import to_TH1x, to_TAxis
def th1(name, vals, errs, lo=0.0, hi=1.0):
    n = len(vals)
    data = np.array([0.0] + list(vals) + [0.0], dtype=">f8")
    sumw2 = np.array([0.0] + [e * e for e in errs] + [0.0], dtype=">f8")
    ax = to_TAxis(fName="xaxis", fTitle="", fNbins=n, fXmin=lo, fXmax=hi)
    return to_TH1x(fName=name, fTitle="", data=data, fEntries=float(n), fTsumw=float(sum(vals)), fTsumw2=float(sumw2.sum()),
                   fTsumwx=0.0, fTsumwx2=0.0, fSumw2=sumw2, fXaxis=ax)
out = sys.argv[1]
with uproot.recreate(out) as f:
    f["data_obs"] = th1("data_obs", [100.0], [10.0])
    f["sig"] = th1("sig", [1.0], [0.0])
    f["bkg"] = th1("bkg", [100.0], [10.0])          # T = 10 for autoMCStats
    f["bkg_mcUp"] = th1("bkg_mcUp", [110.0], [0.0])  # explicit equivalent: +-1 sigma = +-10
    f["bkg_mcDown"] = th1("bkg_mcDown", [90.0], [0.0])
    f["bkg0"] = th1("bkg0", [100.0], [0.0])          # same template, no MC errors (explicit card)
