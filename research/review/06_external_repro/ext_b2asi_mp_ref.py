"""Independent mpmath reference for the exact continuous-Asimov expected limits used by ext_b2asi_lab:
signal s (Gaussian or Breit-Wigner, truncated to [100,1000]) over NB*exp(-0.004 x).
B_eff := S^2 / int s^2/b ; NB is chosen so that B_eff hits the target with Z = S/sqrt(B_eff) = 1.
q_A(mu) = 2 [mu S - int b ln(1 + mu s/b)] (b-only Asimov, mu_hat = 0); limit: q_A = (Phi^-1(p) + Phi^-1(1-0.05p))^2."""
import sys, mpmath as mp
mp.mp.dps = 30
LO, HI, LAM = mp.mpf(100), mp.mpf(1000), mp.mpf('-0.004')
def run(kind, M, w, beff):
    M, w, beff = mp.mpf(M), mp.mpf(w), mp.mpf(beff)
    bn = (mp.exp(LAM*HI) - mp.exp(LAM*LO)) / LAM
    pb = lambda x: mp.exp(LAM*x) / bn
    if kind == 'gauss':
        zn = w*mp.sqrt(2*mp.pi)*(mp.ncdf((HI-M)/w) - mp.ncdf((LO-M)/w))
        ps = lambda x: mp.exp(-((x-M)/w)**2/2) / zn
        ks = (-40, -20, -10, -6, -4, -3, -2, -1, 0, 1, 2, 3, 4, 6, 10, 20, 40)
    else:  # BW, FWHM w: 1/((x-M)^2 + w^2/4)
        g = w/2
        zn = (mp.atan((HI-M)/g) - mp.atan((LO-M)/g)) / g
        ps = lambda x: 1/((x-M)**2 + g*g) / zn
        ks = (-400, -100, -30, -10, -4, -2, -1, 0, 1, 2, 4, 10, 30, 100, 400)
    pts = sorted(set([LO, HI] + [M + k*w for k in ks if LO < M + k*w < HI]))
    I2 = mp.quad(lambda x: ps(x)**2/pb(x), pts)
    NB = beff*I2; S = mp.sqrt(beff)
    def qA(mu): return 2*(mu*S - NB*mp.quad(lambda x: pb(x)*mp.log1p(mu*S*ps(x)/(NB*pb(x))), pts))
    out = []
    for p in ('0.025', '0.5'):
        p = mp.mpf(p)
        t = (mp.sqrt(2)*mp.erfinv(2*p-1) + mp.sqrt(2)*mp.erfinv(2*(1-p/20)-1))**2
        out.append(mp.findroot(lambda m: qA(m) - t, mp.sqrt(t)))
    return NB, out
for kind, M, w, beff in [('gauss', '494.1015625', '0.5', '1e4'), ('gauss', '494.1015625', '0.5', '1e6'), ('bw', sys.argv[1] if len(sys.argv) > 1 else '494.1015625', '0.5', '1e4')]:
    NB, lims = run(kind, M, w, beff)
    print(f"MP kind={kind} M={M} width={w} Beff={beff} NB={mp.nstr(NB, 12)} limit[2.5%]={mp.nstr(lims[0], 12)} limit[median]={mp.nstr(lims[1], 12)}")
