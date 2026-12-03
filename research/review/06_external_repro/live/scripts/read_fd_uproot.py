# Reads a fitDiagnostics file written by `combine-fit combine -M FitDiagnostics --saveShapes --saveWithUncertainties`.
import sys, uproot
f = uproot.open(sys.argv[1])
for d in ("shapes_prefit", "shapes_fit_b", "shapes_fit_s"):
    for ch in ("CR", "SR"):
        key = "%s/%s/total_background" % (d, ch)
        try:
            h = f[key]
        except Exception as e:
            print(key, "missing"); continue
        v = h.values(); e = h.errors()
        print("%-14s %-3s total_background %s" % (d, ch, " ".join("%.4f+-%.4f" % (a, b) for a, b in zip(v, e))))
