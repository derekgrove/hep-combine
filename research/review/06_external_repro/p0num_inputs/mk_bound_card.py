# REV-NUM-04 end-to-end probe: one high-count signal bin (r_hat = 10, start r = 1) and K empty control bins, each
# with its own unconstrained rateParam R_k started a distance d_k above its lower bound 0 (optimum: R_k = 0).
# usage: mk_bound_card.py <out.txt> <K> <d0> [stagger] | mk_bound_card.py <out.txt> <K> list:<d_0>,<d_1>,... [n_sig_obs]
# (sig rate 1e5 with 1e6 observed by default: r_hat = 10; the list form allows n_sig_obs, with sig rate 1e6.)
import sys
out, K = sys.argv[1], int(sys.argv[2])
dl = [float(v) for v in sys.argv[3][5:].split(",")] if sys.argv[3].startswith("list:") else None
d0 = 0.0 if dl else float(sys.argv[3])
stagger = len(sys.argv) > 4 and not dl
nsig, rsig = (sys.argv[4] if len(sys.argv) > 4 else "1000010", "1000000") if dl else ("1000000", "100000")
bins = ["a"] + [f"z{k}" for k in range(K)]
obs = [nsig] + ["0"] * K
L = [f"imax {K+1}", f"jmax {K}", "kmax 0", "bin " + " ".join(bins), "observation " + " ".join(obs)]
bb, pp, pi, rr = ["a"], ["sig"], ["0"], [rsig]
for k in range(K):
    bb.append(f"z{k}"); pp.append(f"p{k}"); pi.append(str(k + 1)); rr.append("1")
L += ["bin " + " ".join(bb), "process " + " ".join(pp), "process " + " ".join(pi), "rate " + " ".join(rr)]
for k in range(K):
    d = dl[k] if dl else (d0 * (k + 1) if stagger else d0)
    L.append(f"R{k} rateParam z{k} p{k} {d:.6e} [0,10]")
open(out, "w").write("\n".join(L) + "\n")
