# EXT-12: ARGUS eval_unnorm near the endpoint vs mpmath (50 digits) on the exact double inputs; integrals vs mpmath quad.
import sys, mpmath as mp
mp.mp.dps = 50
m0 = 5.29
def f(m, c, p):
    m = mp.mpf(m); t = 1 - (m/mp.mpf(m0))**2
    return m * t**p * mp.e**(c*t) if t > 0 else mp.mpf(0)
ms = [5.0, 5.28, 5.29*(1.0-1e-9), 5.29*(1.0-1e-15)]
for line in open(sys.argv[1]):
    if not line.startswith("AR\t"): continue
    a = line.split("\t"); c, p = float(a[1]), float(a[2])
    I = mp.quad(lambda x: f(x, c, p), [5.0, 5.28, 5.29])
    out = ["AR c=%g p=%g int_rel=%.2e" % (c, p, abs(float(a[3])/I - 1))]
    for k, m in enumerate(ms):
        v = float(a[5+k]); r = f(m, c, p)
        out.append("m=%s rel=%.2e" % (["5.0","5.28","m0(1-1e-9)","m0(1-1e-15)"][k], abs(v/r-1) if r else abs(v)))
    print("  ".join(out))
