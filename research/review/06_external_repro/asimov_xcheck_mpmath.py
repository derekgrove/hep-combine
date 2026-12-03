"""Independent mpmath cross-check of the exact continuous-Asimov expected limits and significance
for the no-nuisance model: Gaussian signal (truncated to the window) on an exponential background.

 q_A(mu) = 2 [ mu*S - int b(x) ln(1 + mu s(x)/b(x)) dx ]   (b-only Asimov, mu_hat = 0)
 q_0     = 2 [ int (s+b) ln(1 + s/b) dx - S ]              (Asimov at mu = 1, mu_hat = 1)
 expected limit at quantile p: q_A(mu) = (Phi^-1(p) + Phi^-1(1 - 0.05 p))^2   (CLs, qtilde, mu_hat=0)
"""
import sys
import mpmath as mp
mp.mp.dps = 30

def run(M, sigma, nb, S, lo=100.0, hi=1000.0, lam=-0.004):
    M, sigma, nb, S, lo, hi, lam = map(mp.mpf, (M, sigma, nb, S, lo, hi, lam))
    bnorm = (mp.exp(lam*hi) - mp.exp(lam*lo)) / lam
    snorm = sigma*mp.sqrt(2*mp.pi) * (mp.ncdf((hi-M)/sigma) - mp.ncdf((lo-M)/sigma))
    b = lambda x: nb*mp.exp(lam*x)/bnorm
    s = lambda x: S*mp.exp(-((x-M)/sigma)**2/2)/snorm
    # integrand support: +-45 sigma (beyond, s/b < exp(-1000))
    pts = [M + k*sigma for k in (-45, -30, -20, -12, -8, -6, -4, -3, -2, -1, 0, 1, 2, 3, 4, 6, 8, 12, 20, 30, 45)]
    pts = [p for p in pts if lo < p < hi]
    pts = [max(lo, M-45*sigma)] + pts[1:-1] + [min(hi, M+45*sigma)] if len(pts) > 2 else [lo, hi]
    def qA(mu):
        I = mp.quad(lambda x: b(x)*mp.log1p(mu*s(x)/b(x)), pts)
        return 2*(mu*S - I)
    out = []
    for p in (0.025, 0.16, 0.5, 0.84, 0.975):
        p = mp.mpf(p)
        t = mp.sqrt(2)*mp.erfinv(2*p-1) + mp.sqrt(2)*mp.erfinv(2*(1-mp.mpf('0.05')*p)-1)
        # initial guess from the Gaussian approximation mu ~ t / sqrt(I), I = S^2/(2 sqrt(pi) sigma b(M))
        I0 = S**2/(2*mp.sqrt(mp.pi)*sigma*b(M))
        mu = mp.findroot(lambda m: qA(m) - t*t, t/mp.sqrt(I0), tol=1e-22)
        out.append(mu)
    q0 = 2*(mp.quad(lambda x: (s(x)+b(x))*mp.log1p(s(x)/b(x)), pts) - S)
    # signal yield check: int s = S
    chk = mp.quad(s, pts)/S - 1
    return out, mp.sqrt(q0), chk

if __name__ == '__main__':
    cases = [
        # (label, M, sigma, nb, S)  values copied from the Rust rows (nb, S printed with 16 digits)
        ('sigma=1   M=494.1015625 Beff=1e4 zs=1', 494.1015625, 1.0, 3.318393899744026e6, 100.0,
         [1.0677297055, 1.4221602677, 1.9747585135, 2.7509471966, 3.6674893424], 0.9980873503,
         [1.0211274138, 1.3751099127, 1.9271947992, 2.7028106996, 3.6187634508], 0.9508917198),
        ('sigma=0.1 M=507.8125    Beff=1e6 zs=5', 507.8125, 0.1, 3.505470158065153e9, 4999.999999999999,
         [0.2127629422, 0.2830458797, 0.3922882930, 0.5450487317, 0.7244192684], 4.9952018604,
         [0.0403780129, 0.0696266038, 0.1273056067, 0.2269142142, 0.3628840922], 2.2959347831),
    ]
    for label, M, sigma, nb, S, rust_ref, rust_zref, lib, zlib in cases:
        lims, Z, chk = run(M, sigma, nb, S)
        print(label, ' (int s / S - 1 = %s)' % mp.nstr(chk, 3))
        print('  mpmath exact limits :', [mp.nstr(x, 12) for x in lims], ' Z =', mp.nstr(Z, 12))
        print('  Rust REF (6400 pan.):', rust_ref, ' Z =', rust_zref)
        print('  REF/mpmath - 1      :', [mp.nstr(mp.mpf(r)/x - 1, 3) for r, x in zip(rust_ref, lims)], ' Z:', mp.nstr(mp.mpf(rust_zref)/Z - 1, 3))
        print('  LIB default GL8     :', lib, ' Z =', zlib)
        print('  LIB/mpmath - 1      :', [mp.nstr(mp.mpf(r)/x - 1, 4) for r, x in zip(lib, lims)], ' Z:', mp.nstr(mp.mpf(zlib)/Z - 1, 4))
