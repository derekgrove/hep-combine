#!/usr/bin/env python3
"""ext2_diag_gofref.py — independent KS / AD reference transcribing Combine's GoodnessOfFit::EvaluateADDistance
(Combine v10.3.1 src/GoodnessOfFit.cc:325-427): per channel, loop over ALL bins (RooDataHist entries, zero-weight
included), CDF at the bin's upper edge, EDF = cumulative data / sum(data); KS = max |EDF-CDF|;
AD = sum s_data*(EDF-CDF)^2/(CDF(1-CDF))*(CDF-CDF_prev), term 0 when CDF>=1; empty channel -> -1; total = sum over channels.

usage: ext2_diag_gofref.py SHAPES.root r CH1,CH2,...   (expected = r*sig + bkg nominal templates: valid only when every
nuisance and the BB parameters are frozen at 0 and r is fixed)
"""
import sys
import numpy as np
import uproot

f = uproot.open(sys.argv[1])
r = float(sys.argv[2])
chans = sys.argv[3].split(",")
for kolmo in (True, False):
    tot = 0.0
    per = []
    for c in chans:
        d = f[f"{c}/data_obs"].values()
        e = r * f[f"{c}/sig"].values() + f[f"{c}/bkg"].values()
        s = d.sum()
        cdf = np.cumsum(e) / e.sum()
        stat, edf, last = 0.0, 0.0, 0.0
        for i in range(len(d)):
            edf = -1.0 if (d[i] == 0 and s == 0) else edf + d[i] / s
            if kolmo:
                stat = max(stat, abs(edf - cdf[i]))
                if edf < 0:
                    stat = edf
            else:
                dist = 0.0 if cdf[i] >= 1.0 else s * (edf - cdf[i]) ** 2 / cdf[i] / (1 - cdf[i]) * (cdf[i] - last)
                stat += dist
                if edf < 0:
                    stat = edf
            last = cdf[i]
        per.append((c, stat))
        tot += stat
    print(("KS" if kolmo else "AD"), f"total={tot:.6g}", " ".join(f"{c}={v:.6g}" for c, v in per))
