import mpmath as mp
mp.mp.dps = 40
M = mp.mpf(1000)
def bw(G, A=1):
    return lambda x: A/((x*x-M*M)**2 + M*M*G*G)
pts = lambda G: [200] + [M + k*G for k in (-1000,-100,-30,-10,-3,-1,0,1,3,10,30,100,1000)] + [2000]
for G in ("1", "0.1", "0.01"):
    G = mp.mpf(G); print("relBW G=%s exact=%s" % (G, mp.nstr(mp.quad(bw(G), pts(G)), 17)))
for G, A in (("1", 1e6), ("0.1", 1e5), ("0.01", 1e4)):
    G = mp.mpf(G); f = lambda x: mp.e**(-mp.mpf("0.004")*x) + bw(G, mp.mpf(A))(x)
    print("expo+relBW G=%s exact=%s" % (G, mp.nstr(mp.quad(f, pts(G)), 17)))
for s in ("1e-3","1e-4","1e-5"):
    s = mp.mpf(s); print("lognorm s=%s exact=%s" % (s, mp.nstr(s*mp.sqrt(2*mp.pi)*(mp.ncdf((0-mp.log(mp.mpf('0.618')))/s)-mp.ncdf((mp.log(mp.mpf('0.01'))-mp.log(mp.mpf('0.618')))/s)), 17)))
for s in ("1e-4","1e-5"):
    s = mp.mpf(s); c = mp.mpf("0.7861")
    f = lambda u: 2*u*mp.e**(-0.5*((u-c)/s)**2)
    print("sqrtgauss s=%s exact=%s" % (s, mp.nstr(mp.quad(f, [0, c-40*s, c, c+40*s, 1]), 17)))
print("expo10+lognorm1e-4 exact=%s" % mp.nstr((mp.e**-mp.mpf('0.1')-mp.e**-10)/10 + mp.mpf('0.1'), 17))
