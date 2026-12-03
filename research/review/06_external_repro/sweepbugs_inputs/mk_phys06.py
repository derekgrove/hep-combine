import sys, numpy as np, uproot
from uproot.writing.identify import to_TH1x, to_TAxis
def th1(name, vals, errs, lo=0.0, hi=2.0):
    n = len(vals)
    data = np.array([0.0] + list(vals) + [0.0], dtype=">f8")
    sumw2 = np.array([0.0] + [e * e for e in errs] + [0.0], dtype=">f8")
    ax = to_TAxis(fName="xaxis", fTitle="", fNbins=n, fXmin=lo, fXmax=hi)
    return to_TH1x(fName=name, fTitle="", data=data, fEntries=float(n), fTsumw=float(sum(vals)), fTsumw2=float(sumw2.sum()),
                   fTsumwx=0.0, fTsumwx2=0.0, fSumw2=sumw2, fXaxis=ax)
with uproot.recreate(sys.argv[1]) as f:
    f["data_obs"] = th1("data_obs", [3.0, 5.0], [3**.5, 5**.5])
    f["sig"] = th1("sig", [1.0, 0.5], [0.1, 0.1])
    f["bkg"] = th1("bkg", [3.0, 5.0], [0.3, 0.5])
    f["sig_jesUp"] = th1("sig_jesUp", [1.0, 1.0], [0.1, 0.1])
    f["sig_jesDown"] = th1("sig_jesDown", [0.0, 0.0], [0.0, 0.0])   # all events migrate out
    f["bkg_jesUp"] = th1("bkg_jesUp", [3.2, 5.1], [0.3, 0.5])
    f["bkg_jesDown"] = th1("bkg_jesDown", [2.8, 4.9], [0.3, 0.5])
