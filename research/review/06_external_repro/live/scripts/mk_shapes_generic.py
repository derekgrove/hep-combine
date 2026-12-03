# usage: mk_shapes_generic.py out.root name=v1,v2,...:e1,e2,... [name=...]
import sys, numpy as np, uproot
from uproot.writing.identify import to_TH1x, to_TAxis
def th1(name, vals, errs):
    n = len(vals)
    data = np.array([0.0] + list(vals) + [0.0], dtype=">f8")
    sumw2 = np.array([0.0] + [e * e for e in errs] + [0.0], dtype=">f8")
    ax = to_TAxis(fName="xaxis", fTitle="", fNbins=n, fXmin=0.0, fXmax=float(n))
    return to_TH1x(fName=name, fTitle="", data=data, fEntries=float(n), fTsumw=float(sum(vals)), fTsumw2=float(sumw2.sum()),
                   fTsumwx=0.0, fTsumwx2=0.0, fSumw2=sumw2, fXaxis=ax)
with uproot.recreate(sys.argv[1]) as f:
    for spec in sys.argv[2:]:
        name, rest = spec.split("=")
        v, e = rest.split(":")
        f[name] = th1(name, [float(x) for x in v.split(",")], [float(x) for x in e.split(",")])
print("wrote", sys.argv[1])
