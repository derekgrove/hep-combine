#!/usr/bin/env python3
"""ext2_diag_linprop.py — property check (i) for REV-STAT-02: on random LINEAR, high-statistics cards
(several channels and processes, symmetric lnN + pure-shape `shape` nuisances + autoMCStats 0, one or two POIs,
optionally one masked channel and optionally frozen BB) the post-fit band of `combine-fit diagnostics` must equal
(1) an independent closed-form Gaussian (Fisher) band computed here, and (2) its own `--toys` band within toy error.

Data are Asimov (fit_s: r=1 / rA=rB=1; fit_b: r=0), so the best fit is the generating point, x_hat=0, and the observed
information equals the Fisher information I = G^T diag(1/mu) G + P (P = 1 for every constrained parameter, incl. the
Barlow-Beeston-lite x_b, 0 for POIs). Masked bins contribute no Poisson term. Frozen BB: x_b columns dropped.
Band of a bin sum y: g^T I^-1 g with g = dy/dparams; dmu_b/dx_b = T_b; process p's share of x_b is (e_p)^2/T_b.

usage: ext2_diag_linprop.py COMBINE_FIT OUTDIR NCARDS SEED [TOYS]
"""
import json, os, subprocess, sys
import numpy as np
import uproot
from uproot.writing.identify import to_TH1x, to_TAxis

CF, OUT, NC, SEED = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
TOYS = int(sys.argv[5]) if len(sys.argv) > 5 else 4000


def th1(name, vals, errs):
    n = len(vals)
    data = np.array([0.0] + list(vals) + [0.0], dtype=">f8")
    sumw2 = np.array([0.0] + [e * e for e in errs] + [0.0], dtype=">f8")
    ax = to_TAxis(fName="xaxis", fTitle="", fNbins=n, fXmin=0.0, fXmax=float(n))
    return to_TH1x(fName=name, fTitle="", data=data, fEntries=float(n), fTsumw=float(sum(vals)),
                   fTsumw2=float(sumw2.sum()), fTsumwx=0.0, fTsumwx2=0.0, fSumw2=sumw2, fXaxis=ax)


def make(rng, idx):
    two_poi = idx % 2 == 1
    nch = int(rng.integers(2, 4))
    chans = [f"ch{c}" for c in range(nch)]
    nbins = {c: int(rng.integers(1, 4)) for c in chans}
    sigs = ["sigA", "sigB"] if two_poi else ["sig"]
    bkgs = [f"bkg{k}" for k in range(int(rng.integers(1, 3)))]
    procs = sigs + bkgs
    nom, err = {}, {}
    for c in chans:
        for p in procs:
            base = rng.uniform(200, 800) if p.startswith("bkg") else rng.uniform(60, 200)
            v = base * rng.uniform(0.6, 1.4, nbins[c])
            nom[(c, p)] = v
            # MC stat error; signal kept small so that T_b(r) is ~constant over the POI's spread (BB-lite is
            # nonlinear in r through T_b(r): with large signal MC errors the toy and linear bands differ for real)
            err[(c, p)] = v * (rng.uniform(0.02, 0.12, nbins[c]) if p.startswith("bkg") else rng.uniform(0.002, 0.01, nbins[c]))
    # nuisances
    lnn = {}
    for k in range(int(rng.integers(1, 4))):
        kap = {}
        for c in chans:
            for p in procs:
                if rng.uniform() < 0.6:
                    kap[(c, p)] = round(float(1 + rng.uniform(0.02, 0.08)), 4)
        lnn[f"lnn{k}"] = kap
    shp = {}
    for k in range(int(rng.integers(1, 3))):
        d = {}
        for c in chans:
            if nbins[c] < 2:
                continue
            for p in bkgs:
                if rng.uniform() < 0.7:
                    raw = rng.normal(0, 1, nbins[c])
                    raw -= raw.mean()  # pure shape: zero net change
                    d[(c, p)] = raw / np.abs(raw).max() * 0.04 * nom[(c, p)].min()
        if d:
            shp[f"shp{k}"] = d
    mask = chans[-1] if idx % 3 == 2 else None
    freeze_bb = idx % 4 == 3
    return dict(two_poi=two_poi, chans=chans, nbins=nbins, sigs=sigs, bkgs=bkgs, procs=procs, nom=nom, err=err,
                lnn=lnn, shp=shp, mask=mask, freeze_bb=freeze_bb)


def yields(m, poi):
    """per (c,p) yields at the generating point with POI values poi = dict(sig->value)"""
    return {(c, p): m["nom"][(c, p)] * (poi.get(p, 1.0) if p in m["sigs"] else 1.0) for c in m["chans"] for p in m["procs"]}


def write_card(m, d, data):
    os.makedirs(d, exist_ok=True)
    with uproot.recreate(os.path.join(d, "shapes.root")) as f:
        for c in m["chans"]:
            f[f"{c}/data_obs"] = th1("data_obs", data[c], np.sqrt(data[c]))
            for p in m["procs"]:
                f[f"{c}/{p}"] = th1(p, m["nom"][(c, p)], m["err"][(c, p)])
                for s, dd in m["shp"].items():
                    if (c, p) in dd:
                        f[f"{c}/{p}_{s}Up"] = th1(p, m["nom"][(c, p)] + dd[(c, p)], m["err"][(c, p)])
                        f[f"{c}/{p}_{s}Down"] = th1(p, m["nom"][(c, p)] - dd[(c, p)], m["err"][(c, p)])
    cols = [(c, p) for c in m["chans"] for p in m["procs"]]
    L = [f"imax {len(m['chans'])}", f"jmax {len(m['procs']) - 1}", "kmax *",
         "shapes * * shapes.root $CHANNEL/$PROCESS $CHANNEL/$PROCESS_$SYSTEMATIC",
         "bin " + " ".join(m["chans"]), "observation " + " ".join(["-1"] * len(m["chans"])),
         "bin " + " ".join(c for c, _ in cols), "process " + " ".join(p for _, p in cols)]
    pid = {p: (-i if p in m["sigs"] else i + 1) for i, p in enumerate(m["sigs"])} | {p: i + 1 for i, p in enumerate(m["bkgs"])}
    L.append("process " + " ".join(str(pid[p]) for _, p in cols))
    L.append("rate " + " ".join(["-1"] * len(cols)))
    for n, kap in m["lnn"].items():
        L.append(f"{n} lnN " + " ".join(str(kap.get(cp, "-")) for cp in cols))
    for n, dd in m["shp"].items():
        L.append(f"{n} shape " + " ".join("1" if cp in dd else "-" for cp in cols))
    L.append("* autoMCStats 0")
    open(os.path.join(d, "card.txt"), "w").write("\n".join(L) + "\n")


def reference(m, poi_vals, fit_pois):
    """closed-form Fisher bands. poi_vals: generating POI values; fit_pois: POIs floating (empty for fit_b).
    Returns dict bin_label -> dict(total=, total_background=, per process...) for post-fit, and prefit bkg bands."""
    y = yields(m, poi_vals)
    bins = [(c, i) for c in m["chans"] for i in range(m["nbins"][c])]
    params = list(fit_pois) + list(m["lnn"]) + list(m["shp"])
    nth = len(params)
    bbcols = [] if m["freeze_bb"] else bins
    npar = nth + len(bbcols)
    # derivative of each (c,p,i) yield wrt params
    def dcell(c, p, i):
        g = np.zeros(npar)
        for k, n in enumerate(params):
            if n in fit_pois:
                if p == {"r": "sig", "rA": "sigA", "rB": "sigB"}[n]:
                    g[k] = m["nom"][(c, p)][i]
            elif n in m["lnn"]:
                if (c, p) in m["lnn"][n]:
                    g[k] = y[(c, p)][i] * np.log(m["lnn"][n][(c, p)])
            else:
                if (c, p) in m["shp"][n]:
                    g[k] = m["shp"][n][(c, p)][i] * (poi_vals.get(p, 1.0) if p in m["sigs"] else 1.0)
        if not m["freeze_bb"]:
            T2 = sum((m["err"][(c, q)][i] * (poi_vals.get(q, 1.0) if q in m["sigs"] else 1.0)) ** 2 for q in m["procs"])
            e = m["err"][(c, p)][i] * (poi_vals.get(p, 1.0) if p in m["sigs"] else 1.0)
            g[nth + bbcols.index((c, i))] = e * e / np.sqrt(T2)
        return g
    I = np.zeros((npar, npar))
    for (c, i) in bins:
        if c == m["mask"]:
            continue
        mu = sum(y[(c, p)][i] for p in m["procs"])
        g = sum(dcell(c, p, i) for p in m["procs"])
        I += np.outer(g, g) / mu
    for k in range(len(fit_pois), npar):
        I[k, k] += 1.0
    C = np.linalg.inv(I)
    out = {}
    for (c, i) in bins:
        lab = f"{c}__b{i + 1}" if m["nbins"][c] > 1 else c
        gs = {p: dcell(c, p, i) for p in m["procs"]}
        e = {p: float(np.sqrt(g @ C @ g)) for p, g in gs.items()}
        gt = sum(gs.values()); gb = sum(gs[p] for p in m["bkgs"])
        e["total"] = float(np.sqrt(gt @ C @ gt)); e["total_background"] = float(np.sqrt(gb @ C @ gb))
        out[lab] = e
    return out


def run(args, cwd):
    r = subprocess.run(args, cwd=cwd, capture_output=True, text=True, env=dict(os.environ, RAYON_NUM_THREADS="4"))
    return r.returncode, r.stdout + r.stderr


def main():
    rng = np.random.default_rng(SEED)
    worst = {"lin_ref": 0.0, "toy_lin_pull": 0.0}
    nfail = 0
    for idx in range(NC):
        m = make(rng, idx)
        for which in ["fit_s", "fit_b"]:
            poi_vals = ({"sigA": 1.0, "sigB": 1.0} if m["two_poi"] else {"sig": 1.0}) if which == "fit_s" else \
                       ({"sigA": 0.0, "sigB": 0.0} if m["two_poi"] else {"sig": 0.0})
            y = yields(m, poi_vals)
            data = {c: sum(y[(c, p)] for p in m["procs"]) for c in m["chans"]}
            d = os.path.join(OUT, f"card{idx:02d}_{which}")
            write_card(m, d, data)
            extra = []
            if m["two_poi"]:
                extra += ["--model", "multiSignalModel", "--po", "map=.*/sigA:rA[1,-5,10]", "--po", "map=.*/sigB:rB[1,-5,10]"]
            else:
                extra += ["--r-min", "-5"]
            if m["mask"]:
                extra += ["--mask", f"mask_{m['mask']}=1"]
            if m["freeze_bb"]:
                extra += ["--freeze-groups", "autoMCStats"]
            rc1, log1 = run([CF, "diagnostics", "card.txt", "--out", "lin", "--no-plots"] + extra, d)
            rc2, log2 = run([CF, "diagnostics", "card.txt", "--out", "toy", "--no-plots", "--toys", str(TOYS)] + extra, d)
            open(os.path.join(d, "run.log"), "w").write(" ".join(extra) + "\n" + log1 + log2)
            if rc1 or rc2:
                print(f"card{idx:02d} {which}: combine-fit failed rc={rc1},{rc2}"); nfail += 1; continue
            # fit_b: Combine's FitDiagnostics fixes only the FIRST POI (FitDiagnostics.cc:159,266-268); others float
            fit_pois = (["rA", "rB"] if m["two_poi"] else ["r"]) if which == "fit_s" else (["rB"] if m["two_poi"] else [])
            ref = reference(m, poi_vals, fit_pois)
            jl = json.load(open(os.path.join(d, "lin", "diagnostics.json")))
            jt = json.load(open(os.path.join(d, "toy", "diagnostics.json")))
            desc = f"card{idx:02d} {which} pois={'2' if m['two_poi'] else '1'} ch={len(m['chans'])} procs={len(m['procs'])} lnN={len(m['lnn'])} shape={len(m['shp'])} mask={m['mask']} frozenBB={m['freeze_bb']}"
            mx_ref, mx_pull, rows = 0.0, 0.0, []
            for lab, e in ref.items():
                bl, bt = jl[which]["bins"][lab], jt[which]["bins"][lab]
                for key in ["total", "total_background"] + m["procs"]:
                    if which == "fit_b" and key in m["sigs"]:
                        continue
                    lin = bl[key][1] if key.startswith("total") else bl["processes"][key][1]
                    toy = bt[key][1] if key.startswith("total") else bt["processes"][key][1]
                    rel = abs(lin / e[key] - 1) if e[key] > 0 else abs(lin)
                    pull = (toy - lin) / (lin / np.sqrt(2 * TOYS)) if lin > 0 else 0.0
                    if rel > mx_ref:
                        mx_ref = rel
                    if abs(pull) > abs(mx_pull):
                        mx_pull = pull
                    rows.append(f"    {lab:10s} {key:17s} ref {e[key]:10.4f} lin {lin:10.4f} ({rel:+.2e}) toy {toy:10.4f} (pull {pull:+.2f})")
            flag = "OK" if mx_ref < 2e-3 and abs(mx_pull) < 4 else "MISMATCH"
            print(f"{desc}: max|lin/ref-1| = {mx_ref:.2e}  max toy-vs-lin pull = {mx_pull:+.2f}  -> {flag}")
            if flag != "OK" or idx < 1:
                print("\n".join(rows))
            worst["lin_ref"] = max(worst["lin_ref"], mx_ref)
            worst["toy_lin_pull"] = max(worst["toy_lin_pull"], abs(mx_pull))
    print(f"SUMMARY: worst |lin/ref-1| = {worst['lin_ref']:.2e}; worst |toy-lin| pull (sigma of {TOYS}-toy estimate) = {worst['toy_lin_pull']:.2f}; failures {nfail}")


main()
