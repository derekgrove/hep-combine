import sys, numpy as np, uproot
from uproot.writing.identify import to_TH1x, to_TAxis
def th1(name, vals, errs, lo=0.0, hi=5.0):
    n = len(vals)
    data = np.array([0.0] + list(vals) + [0.0], dtype=">f8")
    sumw2 = np.array([0.0] + [e * e for e in errs] + [0.0], dtype=">f8")
    ax = to_TAxis(fName="xaxis", fTitle="", fNbins=n, fXmin=lo, fXmax=hi)
    return to_TH1x(fName=name, fTitle="", data=data, fEntries=float(n), fTsumw=float(sum(vals)), fTsumw2=float(sumw2.sum()),
                   fTsumwx=0.0, fTsumwx2=0.0, fSumw2=sumw2, fXaxis=ax)
with uproot.recreate(sys.argv[1]) as f:
    f["data_obs"] = th1("data_obs", [2, 3, 3, 5, 12], [1]*5)
    f["sig"] = th1("sig", [0.2, 0.4, 0.6, 0.4, 0.4], [0.05]*5)          # integral 2
    f["bkg"] = th1("bkg", [1.0, 2.0, 3.0, 4.0, 10.0], [0.3]*5)         # integral 20, non-uniform
    f["bkg_jesUp"] = th1("bkg_jesUp", [1.2, 2.2, 3.0, 3.8, 9.8], [0.3]*5)
    f["bkg_jesDown"] = th1("bkg_jesDown", [0.8, 1.8, 3.0, 4.2, 10.2], [0.3]*5)
print("wrote", sys.argv[1])
