"""mpmath reference for BinnedParametric Asimov bin counts: S * P_sig(bin) + NB * P_bkg(bin), truncated to [100,1000]."""
import sys, mpmath as mp
mp.mp.dps = 40
LO, HI, LAM, S, NB = mp.mpf(100), mp.mpf(1000), mp.mpf('-0.004'), mp.mpf(1000), mp.mpf(10)**6
def gcdf(x, m, s): return mp.ncdf((x - m) / s)
def cb_unnorm(x, m, s, a=mp.mpf('1.2'), n=mp.mpf(3)):
    t = (x - m) / s
    if t > -a: return mp.exp(-t*t/2)
    A = (n/a)**n * mp.exp(-a*a/2); B = n/a - a
    return A * (B - t)**(-n)
blocks, cur = [], None
for line in open(sys.argv[1]):
    if line.startswith('BINNED'):
        kv = dict(p.split('=') for p in line.split() if '=' in p and p.count('=') == 1)
        cur = (kv['kind'], mp.mpf(kv['binw']), mp.mpf(kv['mean']), mp.mpf(kv['sigma']), []); blocks.append(cur)
    elif line.startswith('BIN '):
        _, a, b, c = line.split(); cur[4].append((mp.mpf(a), mp.mpf(b), mp.mpf(c)))
bn = (mp.exp(LAM*HI) - mp.exp(LAM*LO)) / LAM
for kind, bw, m, s, rows in blocks:
    worst = 0; worst_sig = 0
    if kind == 'cb':
        pts = [LO] + [m + k*s for k in (-200, -50, -10, -3, -1.2, 0, 3, 10, 40)] + [HI]
        Zs = mp.quad(lambda x: cb_unnorm(x, m, s), sorted(p for p in pts if LO <= p <= HI))
    for a, b, c in rows:
        pb = NB * (mp.exp(LAM*b) - mp.exp(LAM*a)) / LAM / bn
        if kind == 'cb':
            inner = sorted(set([a, b] + [p for p in (m - 10*s, m - 3*s, m - mp.mpf('1.2')*s, m, m + 3*s, m + 10*s) if a < p < b]))
            ps = S * mp.quad(lambda x: cb_unnorm(x, m, s), inner) / Zs
        else:
            ps = S * (gcdf(b, m, s) - gcdf(a, m, s)) / (gcdf(HI, m, s) - gcdf(LO, m, s))
        ex = pb + ps
        r = c / ex - 1
        sig_err = (c - ex) / S
        if abs(r) > abs(worst): worst = r
        if abs(sig_err) > abs(worst_sig): worst_sig = sig_err
    print(f"{kind:8s} binw={mp.nstr(bw,3):>4s} mean={mp.nstr(m,6)} sigma={mp.nstr(s,3)}: bins checked={len(rows)} max|count/exact-1|={mp.nstr(abs(worst),3)}  max|count-exact|/S={mp.nstr(abs(worst_sig),3)}")
