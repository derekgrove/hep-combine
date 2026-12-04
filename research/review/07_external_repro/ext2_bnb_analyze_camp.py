"""Analyse bnb_main camp output (Round 1 generator, same seeds) against the patched library."""
import sys, collections
rows = []
for fn in sys.argv[1:]:
    for ln in open(fn):
        if ln.startswith('#') or not ln.strip():
            continue
        t = ln.split()
        if 'ERROR' in t[:3] or 'BUILD_ERROR' in t[:3]:
            rows.append(dict(label=t[0], err=ln.strip())); continue
        lab = t[0]; fam = lab.split(':')[0]
        r = dict(label=lab, fam=fam, total=int(t[1]), auto=t[2], exh=float(t[3]), bnb=float(t[4]), autop=float(t[5]), cd=float(t[6]),
                 dbnb=float(t[7]), dauto=float(t[8]), dcd=float(t[9]))
        i = t.index('|')
        r['bnb_eval'] = int(t[i+1]); r['cd_eval'] = int(t[i+2])
        r['bnb_res'] = t[i+4]; r['fb'] = int(t[i+5])
        r['unsound'] = int(t[i+7]); r['tex'], r['tbnb'], r['tauto'], r['tcd'] = map(float, t[i+10:i+14])
        r['count'] = 'count=None' not in ln
        rows.append(r)
ok = [r for r in rows if 'err' in r and False] 
errs = [r for r in rows if 'err' in r]
rs = [r for r in rows if 'err' not in r]
tol = 1e-5
print(f"models: {len(rs)} ok, {len(errs)} errors")
for e in errs: print('  ', e['err'][:200])
print("Auto resolves:", collections.Counter((r['auto']) for r in rs))
print("Auto == Exhaustive value in", sum(abs(r['dauto'])<=1e-9 for r in rs), "/", len(rs))
def tab(sel, name):
    w = [r for r in sel if r['dbnb'] > tol]; b = [r for r in sel if r['dbnb'] < -tol]
    cw = [r for r in sel if r['dcd'] > tol]; cb = [r for r in sel if r['dcd'] < -tol]
    fb = sum(r['fb'] for r in sel); us = sum(r['unsound']>0 for r in sel)
    print(f"{name:10} n={len(sel):3d} BnB worse {len(w)} better {len(b)} | maxgap {max([r['dbnb'] for r in w], default=0):+.4f} | fallback fired {fb} | models with unsound prune {us} | CD worse {len(cw)} better {len(cb)} max {max([r['dcd'] for r in cw], default=0):+.3f}")
    for r in w: print(f"      BnB worse: {r['label']} total={r['total']} d={r['dbnb']:+.6f} eval={r['bnb_eval']} res={r['bnb_res']} fb={r['fb']} unsound={r['unsound']}")
fams = sorted(set(r['fam'] for r in rs))
tab(rs, 'ALL')
for f in fams: tab([r for r in rs if r['fam']==f], f)
tab([r for r in rs if r['count']], 'with-count')
# cost
print("\ncost (models where BnB did not fall back):")
for lo, hi in [(1,16),(17,64),(65,256)]:
    sel = [r for r in rs if lo <= r['total'] <= hi]
    nf = [r for r in sel if not r['fb']]
    if not sel: continue
    te = sum(r['tex'] for r in sel); tb = sum(r['tbnb'] for r in sel)
    ev = sum(r['bnb_eval'] for r in sel); tot = sum(r['total'] for r in sel)
    import statistics
    med = statistics.median([r['tbnb']/max(r['tex'],1e-9) for r in sel])
    print(f"  {lo}-{hi}: n={len(sel)} fallback={len(sel)-len(nf)} evaluated {ev}/{tot} = {ev/tot:.2f} | wall exh {te:.1f}s bnb {tb:.1f}s ratio {tb/te:.2f} | median per-model ratio {med:.2f} | CD wall {sum(r['tcd'] for r in sel):.1f}s")
