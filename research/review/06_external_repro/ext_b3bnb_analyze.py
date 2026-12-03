import sys, collections
import numpy as np

TOL = 1e-5
rows = []
for fn in sys.argv[1:]:
    for line in open(fn):
        if line.startswith('#') or ' | ' not in line:
            if 'ERROR' in line:
                print('ERRLINE', line.strip()[:200])
            continue
        head, g, fits, t, tail = line.split(' | ')
        h = head.split()
        gs = g.split()
        f = fits.split()[1:]
        tt = [float(x) for x in t.split()[1:]]
        r = dict(label=h[0], fam=h[0].split(':')[0], total=int(h[1]), A=int(h[2]), B=int(h[3]),
                 exh=float(h[4]), bnb=float(h[5]), cd=float(h[6]), d_bnb=float(h[7]), d_cd=float(h[8]),
                 bnb_eval=int(h[9]), cd_eval=int(h[10]), ninval=int(h[11]), mxexc=float(h[12]), fid=int(h[13]))
        a = gs[0].split(','); b = gs[1].split(','); c = gs[2].split(','); abc = gs[3].split(',')
        r.update(a_pen=float(a[0]), a_fired=int(a[1]), b_pen=float(b[0]), b_inval=int(b[1]),
                 c_pen=float(c[0]), c_inval=int(c[1]), abc_pen=float(abc[0]), abc_fired=int(abc[1]), abc_inval=int(abc[2]))
        r['fits_lib'] = int(f[0]) + r['bnb_eval']
        for k, s in zip(['a', 'b', 'c', 'abc'], f[1:]):
            x, y = s.split('+'); r['fits_' + k] = int(x) + int(y)
        r.update(t_exh=tt[0], t_bnb=tt[1], t_cd=tt[2], t_a=tt[3], t_b=tt[4], t_c=tt[5], t_abc=tt[6])
        r['det_gap'] = float(tail.split()[0])
        rows.append(r)

print(f"models parsed: {len(rows)}; replica fidelity failures: {sum(1 for r in rows if not r['fid'])}")
print("family counts:", dict(collections.Counter(r['fam'] for r in rows)))

def q(v):
    v = np.array(v)
    if len(v) == 0:
        return 'n/a'
    return 'min %.2e p50 %.2e p90 %.2e p99 %.2e max %.2e' % (v.min(), np.median(v), np.quantile(v, .9), np.quantile(v, .99), v.max())

print("\n== Step 3: winners vs Exhaustive, split by trigger (A = counting channel w/ private constraint present; B = 8-start relaxation found a lower sub-fit minimum)")
for key in [(0, 0), (1, 0), (0, 1), (1, 1), 'all']:
    sel = rows if key == 'all' else [r for r in rows if (r['A'], r['B']) == key]
    if not sel:
        continue
    n = len(sel)
    bw = sum(r['d_bnb'] > TOL for r in sel); bb = sum(r['d_bnb'] < -TOL for r in sel)
    cw = sum(r['d_cd'] > TOL for r in sel); cb = sum(r['d_cd'] < -TOL for r in sel)
    inv = sum(r['ninval'] > 0 for r in sel)
    print(f"A,B={key}: n={n} | BnB worse {bw} better {bb} | CD worse {cw} better {cb} | models with >=1 invalid bound {inv}")
    print("   BnB-Exh gap where !=0 :", q([r['d_bnb'] for r in sel if abs(r['d_bnb']) > TOL]))
    print("   CD-Exh  gap where !=0 :", q([r['d_cd'] for r in sel if abs(r['d_cd']) > TOL]))
print("\nper-family (step 2):")
for fam in sorted(set(r['fam'] for r in rows)):
    sel = [r for r in rows if r['fam'] == fam]
    print(f"  {fam:8s} n={len(sel):3d} invalid-bound models={sum(r['ninval']>0 for r in sel):3d} B={sum(r['B'] for r in sel):3d} "
          f"BnB worse={sum(r['d_bnb']>TOL for r in sel):3d} max gap={max(r['d_bnb'] for r in sel):+.3e} "
          f"inval & !B & !A = {sum(r['ninval']>0 and not r['B'] and not r['A'] for r in sel)}")

print("\n== Step 4: guards. failing = BnB(lib) penalised NLL > Exhaustive + 1e-5")
fail = [r for r in rows if r['d_bnb'] > TOL]
print(f"failing cases: {len(fail)} (A-only {sum(r['A'] and not r['B'] for r in fail)}, B-only {sum(r['B'] and not r['A'] for r in fail)}, A&B {sum(r['A'] and r['B'] for r in fail)}, neither {sum(not r['A'] and not r['B'] for r in fail)})")
inval_models = [r for r in rows if r['ninval'] > 0]
for k in ['a', 'b', 'c', 'abc']:
    pen = k + '_pen'
    caught = sum(r[pen] - r['exh'] <= TOL for r in fail)
    newfail = sum(r[pen] - r['exh'] > TOL for r in rows if r['d_bnb'] <= TOL)
    extra_fits = sum(r['fits_' + k] for r in rows) / max(1, sum(r['fits_lib'] for r in rows))
    tr = sum(r['t_' + k] for r in rows) / sum(r['t_bnb'] for r in rows)
    ext = ''
    if k in ('b', 'c'):
        ext = f" | models still with invalid bounds: {sum(r[k+'_inval']>0 for r in rows)} (lib {len(inval_models)})"
    if k == 'abc':
        ext = f" | models still with invalid bounds (before guard a): {sum(r['abc_inval']>0 for r in rows)}"
    if k in ('a', 'abc'):
        ext += f" | guard a fired on {sum(r[k+'_fired'] for r in rows)} models"
    print(f"guard {k:3s}: catches {caught}/{len(fail)} failing; new failures {newfail}; fits x{extra_fits:.2f} vs lib BnB; wall x{tr:.2f} vs lib BnB{ext}")
print("  (fits = relaxation sub-fits + leaf evaluations; guard-a fallback counts all combinations again)")

print("\n== Step 6: models where the library bound was valid at every combination (ninval==0)")
ok = [r for r in rows if r['ninval'] == 0 and r['fid']]
for lo, hi in [(1, 16), (17, 64), (65, 256)]:
    sel = [r for r in ok if lo <= r['total'] <= hi]
    if not sel:
        continue
    tot = sum(r['total'] for r in sel); ev = sum(r['bnb_eval'] for r in sel); fl = sum(r['fits_lib'] for r in sel)
    te = sum(r['t_exh'] for r in sel); tb = sum(r['t_bnb'] for r in sel); tc = sum(r['t_cd'] for r in sel)
    faster = sum(r['t_bnb'] < r['t_exh'] for r in sel)
    print(f"combos {lo}-{hi}: n={len(sel)} full fits: exh {tot} bnb {ev} ({100*(1-ev/tot):.1f}% saved) + {fl-ev} single-channel sub-fits | "
          f"wall exh {te:.1f}s bnb {tb:.1f}s (ratio {tb/te:.2f}) CD {tc:.1f}s | bnb faster on {faster}/{len(sel)} | "
          f"median per-model t_bnb/t_exh {np.median([r['t_bnb']/r['t_exh'] for r in sel]):.2f}")
