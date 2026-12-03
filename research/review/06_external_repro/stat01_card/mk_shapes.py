import sys, numpy as np, uproot
from uproot.writing.identify import to_TH1x, to_TAxis
def th1(name, vals, errs, lo=0.0, hi=2.0):
    n = len(vals)
    data = np.array([0.0] + list(vals) + [0.0], dtype=">f8")
    sumw2 = np.array([0.0] + [e * e for e in errs] + [0.0], dtype=">f8")
    ax = to_TAxis(fName="xaxis", fTitle="", fNbins=n, fXmin=lo, fXmax=hi)
    return to_TH1x(fName=name, fTitle="", data=data, fEntries=float(n), fTsumw=float(sum(vals)), fTsumw2=float(sumw2.sum()),
                   fTsumwx=0.0, fTsumwx2=0.0, fSumw2=sumw2, fXaxis=ax)
out = sys.argv[1]
with uproot.recreate(out) as f:
    f["data_obs"] = th1("data_obs", [0.0, 5.0], [0.0, 5.0 ** 0.5])
    f["sig"] = th1("sig", [0.3, 0.5], [0.05, 0.05])
    f["bkg"] = th1("bkg", [0.8, 5.0], [1.0, 0.5])     # bin 1: V = 0.5 + 0.3 r, T^2 ~ 1.0 > V  -> pinned zero-count bin
print("wrote", out)
