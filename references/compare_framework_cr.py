import json, os, sys, statistics as st, ROOT
ROOT.gErrorIgnoreLevel = ROOT.kFatal
rows = [r for r in json.load(open(os.path.dirname(os.path.abspath(__file__)) + "/results.json")) if "CR_data" in r["run"]]
for r in rows:
    print("===", r["run"][:44], r["card"][:36], "t", round(r["t_fd"], 2))
    a, b = ROOT.TFile.Open(r["combine"]), ROOT.TFile.Open(r["ours"])
    ta, tb = a.Get("tree_fit_b"), b.Get("tree_fit_b"); ta.GetEntry(0); tb.GetEntry(0)
    names = [x.GetName() for x in ta.GetListOfBranches()]
    miss = [n for n in names if not tb.GetBranch(n)]
    print("  branches", len(names), "missing", len(miss), miss[:4], "| combine fit_status", ta.fit_status, "nll_min", round(ta.nll_min, 4), "ours status", tb.fit_status, "nll_min", round(tb.nll_min, 4))
    skip = ("fit_status", "numbadnll", "nll_min", "r", "rErr", "rLoErr", "rHiErr")
    d = sorted(((abs(getattr(ta, n) - getattr(tb, n)), n, round(getattr(ta, n), 4), round(getattr(tb, n), 4)) for n in names if tb.GetBranch(n) and n not in skip and not n.endswith("_In")), reverse=True)
    print("  worst parameter differences:", d[:4])
    fr = a.Get("fit_b")
    print("  n float", fr.floatParsFinal().getSize() if fr else None, "covQual", fr.covQual() if fr else None)
    dt, de = [], []; rows_bad = []
    for k in a.Get("shapes_fit_b").GetListOfKeys():
        h = a.Get(f"shapes_fit_b/{k.GetName()}/total_background"); i = b.Get(f"shapes_fit_b/{k.GetName()}/total_background")
        if not i: continue
        x, y = h.GetBinContent(1), i.GetBinContent(1)
        dt.append(abs(x - y) / max(abs(x), 1e-3)); de.append(abs(h.GetBinError(1) - i.GetBinError(1)) / max(h.GetBinError(1), 1e-3))
    print("  bins", len(dt), "total: median", round(st.median(dt), 6), "max", round(max(dt), 5), "| err: median", round(st.median(de), 3), "p90", round(sorted(de)[int(.9 * len(de))], 3), "max", round(max(de), 3))
