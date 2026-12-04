"""Write the TH1 shape file for the T5 interop shape cards.  usage: python mk_shapes.py out.root
Channel SR (4 bins) and CR (3 bins). Errors (sumw2) chosen so that autoMCStats threshold 5 puts some bins in the
Poisson (per-process) regime and others in the Gaussian (merged) regime; bkg2 has an empty bin; one bin has tiny n_eff."""
import sys
import numpy as np
import uproot
from uproot.writing.identify import to_TH1x, to_TAxis
from uproot.models.TH import Model_TH1D  # noqa


def th1(name, vals, errs, edges):
    vals = np.asarray(vals, float); errs = np.asarray(errs, float)
    n = len(vals)
    data = np.zeros(n + 2); data[1:-1] = vals
    sumw2 = np.zeros(n + 2); sumw2[1:-1] = errs ** 2
    ax = to_TAxis("xaxis", "", n, edges[0], edges[-1], fXbins=np.asarray(edges, float))
    return to_TH1x(fName=name, fTitle=name, data=data, fEntries=float(vals.sum()), fTsumw=float(vals.sum()),
                   fTsumw2=float((errs ** 2).sum()), fTsumwx=0.0, fTsumwx2=0.0, fSumw2=sumw2, fXaxis=ax)


H = {
    "SR": dict(edges=[0, 1, 2, 3, 4],
               data_obs=([14, 9, 5, 2], None),
               sig=([1.0, 2.5, 3.5, 2.0], [0.10, 0.20, 0.30, 0.25]),
               bkg=([12.0, 7.0, 3.0, 0.8], [0.6, 0.9, 1.1, 0.6]),
               bkg_shpUp=([13.5, 7.4, 2.8, 0.6], None),
               bkg_shpDown=([10.8, 6.5, 3.3, 1.1], None),
               bkg2=([1.5, 0.7, 0.3, 0.0], [0.5, 0.4, 0.3, 0.0])),
    "CR": dict(edges=[0, 1, 2, 3],
               data_obs=([40, 31, 22], None),
               sig=([0.2, 0.3, 0.2], [0.05, 0.05, 0.05]),
               bkg=([38.0, 29.0, 21.0], [2.0, 1.8, 1.5]),
               bkg_shpUp=([40.0, 29.5, 20.0], None),
               bkg_shpDown=([36.5, 28.8, 22.2], None),
               bkg2=([2.0, 1.0, 0.5], [0.3, 0.2, 0.2])),
}
with uproot.recreate(sys.argv[1]) as f:
    for ch, d in H.items():
        edges = d.pop("edges")
        for name, (vals, errs) in d.items():
            if errs is None:
                errs = np.sqrt(np.maximum(vals, 0)) if name == "data_obs" else np.zeros(len(vals))
            f[f"{ch}/{name}"] = th1(name, vals, errs, edges)
