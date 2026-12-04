# T1/eng: random small datacards for the gradient / HVP checks (ext2_eng_gradcheck.rs).
# usage: python ext2_eng_mk_random_cards.py <outdir> <n_cards> <seed>
# Writes <outdir>/c<k>/card.txt (+ shapes.root for shape cards) and <outdir>/index.txt ("<dir> <tags>").
# Feature mix per card (random): 1-2 channels x 1-8 bins; zero-count bins whose MC error is above and below
# sqrt(yield); asymmetric lnN; rateParam with and without a formula; shape morphs; autoMCStats with threshold 0
# (BB-lite) or > 0 (per-process Gaussian / Poisson parameters), with and without signal; gmN counting cards.
import os, sys, numpy as np, uproot
from uproot.writing.identify import to_TH1x, to_TAxis

def th1(name, vals, errs):
    n = len(vals)
    data = np.array([0.0] + list(vals) + [0.0], dtype=">f8")
    sumw2 = np.array([0.0] + [e * e for e in errs] + [0.0], dtype=">f8")
    ax = to_TAxis(fName="xaxis", fTitle="", fNbins=n, fXmin=0.0, fXmax=float(n))
    return to_TH1x(fName=name, fTitle="", data=data, fEntries=float(n), fTsumw=float(sum(vals)),
                   fTsumw2=float(sumw2.sum()), fTsumwx=0.0, fTsumwx2=0.0, fSumw2=sumw2, fXaxis=ax)

out, ncards, seed = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
rng = np.random.default_rng(seed)
os.makedirs(out, exist_ok=True)
index = []
for k in range(ncards):
    d = os.path.join(out, f"c{k}")
    os.makedirs(d, exist_ok=True)
    tags = []
    if rng.random() < 0.15:
        # gmN counting card
        nb = int(rng.integers(1, 4))
        bins = [f"b{i}" for i in range(nb)]
        N = int(rng.integers(0, 30))
        alpha = float(rng.uniform(0.02, 0.5))
        L = [f"imax {nb}", "jmax 1", "kmax *", "bin " + " ".join(bins),
             "observation " + " ".join(str(int(rng.poisson(3.0)) if rng.random() > 0.3 else 0) for _ in bins),
             "bin " + " ".join(b for b in bins for _ in range(2)),
             "process " + " ".join(["sig", "bkg"] * nb), "process " + " ".join(["0", "1"] * nb)]
        rates = []
        for i in range(nb):
            rates += [f"{rng.uniform(0.1, 3):.4f}", f"{N*alpha:.6f}" if i == 0 else f"{rng.uniform(0.2, 5):.4f}"]
        L.append("rate " + " ".join(rates))
        L.append(f"cr gmN {N} " + " ".join(["-", f"{alpha:.6f}"] + ["-", "-"] * (nb - 1)))
        L.append("lumi lnN " + " ".join(["1.05", "1.05"] * nb))
        if rng.random() < 0.5:
            L.append("asym lnN " + " ".join(["-", "0.8/1.3"] * nb))
            tags.append("asymlnN")
        tags += ["gmN", f"gmN_N{N}"]
        open(os.path.join(d, "card.txt"), "w").write("\n".join(L) + "\n")
        index.append(f"{d} {','.join(tags)}")
        continue
    nch = int(rng.integers(1, 3))
    procs = ["sig", "bkg1"] + (["bkg2"] if rng.random() < 0.6 else [])
    morph = rng.random() < 0.5
    asym = rng.random() < 0.6
    rp = rng.random() < 0.6
    formula = rp and "bkg2" in procs and rng.random() < 0.6
    thr = 0 if rng.random() < 0.5 else float(rng.choice([5, 50, 1000]))
    incl_sig = int(rng.random() < 0.5)
    hist = {}
    chans = []
    obs_line = []
    for c in range(nch):
        ch = f"ch{c}"
        nb = int(rng.integers(1, 9))
        chans.append((ch, nb))
        tot = np.zeros(nb)
        for p in procs:
            if p == "sig":
                v = rng.uniform(0.05, 3.0, nb)
            else:
                v = np.exp(rng.normal(0.5, 1.2, nb))
                # some tiny bins, so that T^2 > V is possible
                tiny = rng.random(nb) < 0.3
                v[tiny] = rng.uniform(0.01, 0.6, tiny.sum())
            rel = rng.uniform(0.05, 1.5, nb)
            e = v * rel
            hist[f"{ch}_{p}"] = (v, e)
            tot += v if p != "sig" else 0
            if morph and p == "bkg1":
                up = v * np.exp(rng.normal(0, 0.3, nb)); dn = v * np.exp(rng.normal(0, 0.3, nb))
                hist[f"{ch}_{p}_jesUp"] = (up, e); hist[f"{ch}_{p}_jesDown"] = (dn, e)
        n = rng.poisson(tot).astype(float)
        zero = rng.random(nb) < 0.35
        n[zero] = 0
        hist[f"{ch}_data_obs"] = (n, np.sqrt(n))
        if zero.any():
            tags.append("zerobins")
    with uproot.recreate(os.path.join(d, "shapes.root")) as f:
        for name, (v, e) in hist.items():
            f[name] = th1(name, v, e)
    L = [f"imax {nch}", f"jmax {len(procs)-1}", "kmax *",
         "shapes * * shapes.root $CHANNEL_$PROCESS $CHANNEL_$PROCESS_$SYSTEMATIC",
         "bin " + " ".join(ch for ch, _ in chans), "observation " + " ".join("-1" for _ in chans)]
    L.append("bin " + " ".join(ch for ch, _ in chans for _ in procs))
    L.append("process " + " ".join(p for _ in chans for p in procs))
    L.append("process " + " ".join(str(i) for _ in chans for i in range(len(procs))))
    L.append("rate " + " ".join("-1" for _ in chans for _ in procs))
    L.append("lumi lnN " + " ".join("1.025" for _ in chans for _ in procs))
    if asym:
        L.append("asym lnN " + " ".join(("0.85/1.25" if p == "bkg1" else "-") for _ in chans for p in procs))
        L.append("asym2 lnN " + " ".join(("1.1/1.3" if p != "sig" else "-") for _ in chans for p in procs))
        tags.append("asymlnN")
    if morph:
        L.append("jes shape " + " ".join(("1" if p == "bkg1" else "-") for _ in chans for p in procs))
        tags.append("morph")
    if rp:
        L.append("R1 rateParam * bkg1 1 [0,5]")
        tags.append("rateParam")
    if formula:
        L.append("R2 rateParam ch0 sig 1 [0.5,2]")
        L.append("F rateParam * bkg2 (0.5+@0*@1) R1,R2")
        tags.append("formula")
    L.append(f"* autoMCStats {thr:g} {incl_sig} 1")
    tags.append("bblite" if thr == 0 else f"perproc_thr{thr:g}")
    if incl_sig:
        tags.append("inclsig")
    open(os.path.join(d, "card.txt"), "w").write("\n".join(L) + "\n")
    index.append(f"{d} {','.join(tags)}")
open(os.path.join(out, "index.txt"), "w").write("\n".join(index) + "\n")
print(f"wrote {ncards} cards to {out}")
