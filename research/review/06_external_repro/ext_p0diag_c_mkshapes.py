import sys, numpy as np, uproot
from uproot.writing.identify import to_TH1x, to_TAxis
def th1(name, vals, errs, lo=0.0, hi=1.0):
    n = len(vals)
    data = np.array([0.0] + list(vals) + [0.0], dtype=">f8")
    sumw2 = np.array([0.0] + [e * e for e in errs] + [0.0], dtype=">f8")
    ax = to_TAxis(fName="xaxis", fTitle="", fNbins=n, fXmin=lo, fXmax=hi)
    return to_TH1x(fName=name, fTitle="", data=data, fEntries=float(n), fTsumw=float(sum(vals)), fTsumw2=float(sumw2.sum()),
                   fTsumwx=0.0, fTsumwx2=0.0, fSumw2=sumw2, fXaxis=ax)
out, srdata = sys.argv[1], [float(x) for x in sys.argv[2].split(",")]
with uproot.recreate(out) as f:
    f["CR/data_obs"] = th1("data_obs", [100.0, 80.0], [10.0, 9.0])
    f["CR/sig"] = th1("sig", [0.5, 0.5], [0.1, 0.1])
    f["CR/bkg"] = th1("bkg", [100.0, 80.0], [8.0, 7.0])
    f["SR/data_obs"] = th1("data_obs", srdata, [1.0, 1.0])
    f["SR/sig"] = th1("sig", [10.0, 6.0], [1.0, 1.0])
    f["SR/bkg"] = th1("bkg", [50.0, 30.0], [7.0, 5.0])
