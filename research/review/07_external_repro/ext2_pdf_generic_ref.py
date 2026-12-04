# Exact integrals (mpmath, 40 digits) for the cases printed by examples/pdf_generic.rs; prints rel error.
import sys, re, mpmath as mp
mp.mp.dps = 40
def gint(mu, s, lo=0, hi=1):
    mu, s = mp.mpf(mu), mp.mpf(s)
    return s*mp.sqrt(2*mp.pi)*(mp.ncdf((hi-mu)/s) - mp.ncdf((lo-mu)/s))
def kv(line, k):
    m = re.search(r"\b%s=(\S+)" % k, line); return m.group(1) if m else None
worst = {}
for line in open(sys.argv[1]):
    if not line.startswith("CASE"): continue
    tag = line.split()[1]; z = kv(line, "Z")
    if tag in ("gaussA", "gaussB"):
        ex = gint(kv(line,"mu"), kv(line,"s"))
    elif tag == "scale":
        ex = mp.mpf(kv(line,"k"))*gint("0.5519462","3e-3")
    elif tag.startswith("twopeak"):
        sw, sn, an = (mp.mpf(kv(line,k)) for k in ("sw","sn","an"))
        ex = gint(mp.mpf("0.3"), sw) + an*gint(mp.mpf("0.7071"), sn)
    elif tag.startswith("expo"):
        sn, an, mu = (mp.mpf(kv(line,k)) for k in ("sn","an","mu"))
        ex = (1-mp.e**-10)/10 + an*gint(mu, sn)
    elif tag in ("step","stepT","stepHid"):
        ex = mp.mpf("0.37") + 3*(1-mp.mpf("0.37"))
    elif tag == "box":
        ex = 1 + mp.mpf(1e4)*mp.mpf("0.0001")
    elif tag == "boxHid":
        ex = 1 + mp.mpf(1e4)*(mp.sqrt(mp.mpf("0.3820846969"))-mp.sqrt(mp.mpf("0.3819610809")))
    elif tag == "kink":
        ex = mp.mpf("0.4")**2/2 + mp.mpf("0.6")**2/2
    elif tag == "g2d":
        s = kv(line,"s"); ex = gint(kv(line,"mx"), s)*gint(kv(line,"my"), s)
    elif tag == "ridge2d":
        s = mp.mpf(kv(line,"s"))
        # int_0^1 dy int_0^1 dx exp(-0.5((x-y-0.1)/s)^2) = int_0^1 dy gint(y+0.1, s)
        ex = mp.quad(lambda y: gint(y+mp.mpf("0.1"), s), [0, mp.mpf("0.9")-20*s, mp.mpf("0.9"), mp.mpf("0.9")+20*s, 1])
    else:
        continue
    if z == "ERR":
        print("%-10s %-70s ERR (exact %.6e)  %s" % (tag, line.split(" Z=")[0][5+len(tag):][:70], float(ex), line.split("msg=")[1].strip()[:140])); continue
    rel = (mp.mpf(z)-ex)/ex if ex != 0 else mp.mpf(z)
    print("%-10s %-70s rel=%+.3e  Z=%s exact=%s" % (tag, line.split(" Z=")[0][5+len(tag):][:70], float(rel), z, mp.nstr(ex, 17)))
