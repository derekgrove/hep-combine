# Synthetic shape cards: B bins, M `shape` nuisances on each of 2 processes (sig, bkg); variant "lnN" replaces
# the M shape nuisances by M lnN nuisances (same parameter count, no template morphing) for attribution.
import sys, os, numpy as np, uproot
from uproot.writing.identify import to_TH1x, to_TAxis
def th1(name, vals):
    n = len(vals)
    data = np.concatenate([[0.0], vals, [0.0]]).astype(">f8")
    sumw2 = np.concatenate([[0.0], vals * 0.01, [0.0]]).astype(">f8")
    ax = to_TAxis(fName="xaxis", fTitle="", fNbins=n, fXmin=0.0, fXmax=1.0)
    return to_TH1x(fName=name, fTitle="", data=data, fEntries=float(n), fTsumw=float(vals.sum()), fTsumw2=float(sumw2.sum()),
                   fTsumwx=0.0, fTsumwx2=0.0, fSumw2=sumw2, fXaxis=ax)
root = sys.argv[1]
for B in (10, 100, 1000):
    for M in (1, 4, 16, 64):
        for variant in ("shape", "lnN"):
            rng = np.random.default_rng(1000 * B + M)
            xb = (np.arange(B) + 0.5) / B
            bkg = 2000.0 / B * 10 * np.exp(-2 * xb) + 1.0
            sig = 300.0 / B * 10 * np.exp(-0.5 * ((xb - 0.5) / 0.1) ** 2) + 0.01
            data = rng.poisson(bkg + sig).astype(float)
            d = f"{root}/B{B}_M{M}_{variant}"
            os.makedirs(d, exist_ok=True)
            with uproot.recreate(f"{d}/shapes.root") as f:
                f["data_obs"] = th1("data_obs", data); f["sig"] = th1("sig", sig); f["bkg"] = th1("bkg", bkg)
                if variant == "shape":
                    for k in range(M):
                        pat = np.cos(np.pi * (k + 1) * xb) * 0.05 + 0.01 * rng.standard_normal(B)
                        for p, nom in (("sig", sig), ("bkg", bkg)):
                            f[f"{p}_s{k}Up"] = th1(f"{p}_s{k}Up", nom * (1 + pat))
                            f[f"{p}_s{k}Down"] = th1(f"{p}_s{k}Down", nom * (1 - 0.8 * pat))
            lines = ["imax 1", "jmax 1", "kmax *", "shapes * * shapes.root $PROCESS $PROCESS_$SYSTEMATIC",
                     "bin ch", "observation -1", "bin ch ch", "process sig bkg", "process 0 1", "rate -1 -1",
                     "lumi lnN 1.02 1.02"]
            for k in range(M):
                lines.append(f"s{k} shape 1 1" if variant == "shape" else f"s{k} lnN 1.03 1.01")
            open(f"{d}/card.txt", "w").write("\n".join(lines) + "\n")
print("ok")
