# Independent linear propagation for count2poi.txt (multiSignalModel rA->sigA, rB->sigB) using the tool's own
# fit_s covariance (errors x correlation from diagnostics.json) and a hand-written Jacobian.
import json, numpy as np
d = json.load(open('out_t0/diagnostics.json'))['fit_s']
names = d['correlation']['names']; R = np.array(d['correlation']['matrix'])
err = np.array([d['parameters'][n]['error'] for n in names]); C = R * np.outer(err, err)
v = {n: d['parameters'][n]['value'] for n in names}
rates = {('A','sigA'):5,('A','sigB'):3,('A','bkg'):20,('B','sigA'):2,('B','sigB'):6,('B','bkg'):15}
kap = {'lumi': {k: np.log(1.05) for k in rates}, 'bnorm': {('A','bkg'): np.log(1.2), ('B','bkg'): np.log(1.1)}}
def y(c, p):
    s = rates[c] * np.exp(sum(kap[k].get(c, 0) * p[k] for k in kap))
    return s * (p['rA'] if c[1]=='sigA' else p['rB'] if c[1]=='sigB' else 1)
def J(c):
    out = []
    for n in names:
        h = 1e-6; up = dict(v); dn = dict(v); up[n] += h; dn[n] -= h
        out.append((y(c, up) - y(c, dn)) / (2*h))
    return np.array(out)
print("names", names)
for b in 'AB':
    for p in ['sigA','sigB','bkg']:
        j = J((b,p)); print(f"{b} {p}: yield {y((b,p),v):.4f}  correct linear err {np.sqrt(j@C@j):.4f}  tool linear {d['bins'][b]['processes'][p][1]:.4f}")
    jt = sum(J((b,p)) for p in ['sigA','sigB','bkg'])
    print(f"{b} total: correct linear err {np.sqrt(jt@C@jt):.4f}  tool linear {d['bins'][b]['total'][1]:.4f}  sqrt(n_obs) {np.sqrt({'A':30,'B':25}[b]):.4f}")
