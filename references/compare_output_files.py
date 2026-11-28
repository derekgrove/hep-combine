#!/usr/bin/env python3
"""Read both tools' output files with ROOT and compare: limit trees row by row, fit trees, shapes histograms."""
import os, sys, ROOT
ROOT.gErrorIgnoreLevel = ROOT.kFatal
V = os.path.dirname(os.path.abspath(__file__))
A, B = V + "/out_combine", V + "/out_combine_fit"
def rows(path, extra=()):
    f = ROOT.TFile.Open(path)
    if not f or f.IsZombie(): return None
    t = f.Get("limit")
    if not t: return None
    out = []
    for e in t:
        out.append((e.limit, e.quantileExpected, e.iToy, e.mh, e.syst) + tuple(getattr(e, x) for x in extra))
    return out
def time_of(path):
    try: return float(open(path).readline().split()[1])
    except Exception: return None
tot = {"combine": 0.0, "combine-fit": 0.0}
for c in "rate_formula shape_plain shapeN shape_auto lowstat".split():
    print(f"=== {c}")
    for tag, name, extra in [("sig", "Significance", ()), ("sigexp", "Significance", ()), ("lim", "AsymptoticLimits", ()), ("blind", "AsymptoticLimits", ()), ("gof", "GoodnessOfFit", ()), ("mdf", "MultiDimFit", ("r",)), ("grid", "MultiDimFit", ("r", "deltaNLL")), ("fd", "FitDiagnostics", ())]:
        ta, tb = time_of(f"{A}/{c}/t_{tag}.txt"), time_of(f"{B}/{c}/t_{tag}.txt")
        if ta is not None: tot["combine"] += ta
        if tb is not None: tot["combine-fit"] += tb
        ra = rows(f"{A}/{c}/higgsCombine.{tag}.{name}.mH120.root", extra); rb = rows(f"{B}/{c}/higgsCombine.{tag}.{name}.mH120.root", extra)
        if ra is None or rb is None:
            print(f"  {tag:7s} combine rows {None if ra is None else len(ra)}  combine-fit rows {None if rb is None else len(rb)}"); continue
        if len(ra) != len(rb):
            print(f"  {tag:7s} ROW COUNT combine {len(ra)} combine-fit {len(rb)}: {ra[:3]} | {rb[:3]}")
            continue
        worst = 0.0; note = ""
        for x, y in zip(ra, rb):
            cols = [0] + list(range(5, len(x)))
            for k in cols:
                d = abs(x[k] - y[k]) / max(abs(x[k]), 1e-3)
                if d > worst: worst, note = d, f"{x[k]:.5g} vs {y[k]:.5g}"
            if abs(x[1] - y[1]) > 1e-5 and tag != "grid" or x[2] != y[2] or x[3] != y[3] or x[4] != y[4]:
                note += f" META {x[1:5]} {y[1:5]}"
        print(f"  {tag:7s} {len(ra):3d} rows, worst rel diff {worst:.2e} {note}  ({ta}s vs {tb}s)")
    fa = ROOT.TFile.Open(f"{A}/{c}/fitDiagnostics.fd.root"); fb = ROOT.TFile.Open(f"{B}/{c}/fitDiagnostics.fd.root")
    if not (fa and fb): print("  no FD files"); continue
    for tree in ("tree_fit_b", "tree_fit_sb"):
        a, b = fa.Get(tree), fb.Get(tree)
        if not hasattr(a, "GetEntry"): print(f"  {tree}: Combine wrote none (it refuses pure counting cards)"); continue
        a.GetEntry(0); b.GetEntry(0)
        names = [x.GetName() for x in a.GetListOfBranches()]; miss = [n for n in names if not b.GetBranch(n)]
        worst = (0, "")
        for n in names:
            if b.GetBranch(n) and n not in ("fit_status", "numbadnll", "nll_min", "nll_nll0"):
                d = abs(getattr(a, n) - getattr(b, n))
                if d > worst[0]: worst = (d, f"{n}: {getattr(a, n):.5g} vs {getattr(b, n):.5g}")
        print(f"  {tree}: {len(names)} branches; missing here {len(miss)} {miss[:4]}; worst abs diff {worst[0]:.2e} {worst[1]}; nll_nll0 {a.nll_nll0 if tree.endswith('sb') else '-'} vs {b.nll_nll0 if tree.endswith('sb') else '-'}")
    for d in ("shapes_prefit", "shapes_fit_b", "shapes_fit_s"):
        da = fa.Get(d)
        if not hasattr(da, "GetListOfKeys"): continue
        worst = (0, ""); we = (0, ""); n = 0; miss = []
        for ch in da.GetListOfKeys():
            for k in ch.ReadObj().GetListOfKeys():
                if k.GetClassName() not in ("TH1F", "TH1D"): continue
                p = f"{d}/{ch.GetName()}/{k.GetName()}"; ha = fa.Get(p); hb = fb.Get(p)
                if not hb: miss.append(p); continue
                for i in range(1, ha.GetNbinsX() + 1):
                    n += 1
                    x, y = ha.GetBinContent(i), hb.GetBinContent(i)
                    r = abs(x - y) / max(abs(x), 1e-3)
                    if r > worst[0]: worst = (r, f"{k.GetName()} b{i} {x:.5g} vs {y:.5g}")
                    x, y = ha.GetBinError(i), hb.GetBinError(i)
                    r = abs(x - y) / max(abs(x), 1e-3)
                    if r > we[0]: we = (r, f"{k.GetName()} b{i} {x:.4g} vs {y:.4g}")
        print(f"  {d}: {n} bins; missing {len(miss)} {miss[:2]}; content worst {worst[0]:.1e} {worst[1]}; error worst {we[0]:.2f} {we[1]}")
print("total wall time on these cards:", tot)
