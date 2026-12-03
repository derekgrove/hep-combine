import sys
exec(open(sys.argv[1]).read().split('print(f"models parsed')[0].replace('for fn in sys.argv[1:]','for fn in sys.argv[2:]'))
import re
for fn in sys.argv[2:]:
    pass
# combos
comb = {}
for fn in sys.argv[2:]:
    for line in open(fn):
        m = re.search(r' e(\[[0-9,]*\]) b(\[[0-9,]*\]) c(\[[0-9,]*\])', line)
        if m: comb[line.split()[0]] = m.groups()
for r in rows:
    r['ce'], r['cb'], r['cc'] = comb[r['label']]
print("argmin differs: BnB vs Exh", sum(r['cb'] != r['ce'] for r in rows), " CD vs Exh", sum(r['cc'] != r['ce'] for r in rows))
print("invalid-bound models at threshold 1e-4 (the prune margin):", sum(r['mxexc'] > 1e-4 for r in rows), " at 1e-6:", sum(r['ninval'] > 0 for r in rows))
print("models with invalid bound (>1e-4) but no failure:", sum(r['mxexc'] > 1e-4 and r['d_bnb'] <= 1e-5 for r in rows))
f = [r for r in rows if r['d_bnb'] > 1e-5]
print("failing BnB cases:")
for r in f:
    print("  ", r['label'], 'total', r['total'], 'A', r['A'], 'B', r['B'], 'gap %+.4f' % r['d_bnb'], 'evals', r['bnb_eval'], 'exh', r['ce'], 'bnb', r['cb'],
          'a %+.3g b %+.3g c %+.3g abc %+.3g' % tuple(r[k+'_pen'] - r['exh'] for k in ['a','b','c','abc']))
print("failing with total>64 (where Auto would pick BnB):", sum(r['total'] > 64 for r in f), "of models with total>64:", sum(r['total'] > 64 for r in rows))
better = [r for r in rows if r['d_bnb'] < -1e-5]
for r in better: print("  BnB better:", r['label'], '%+.4f' % r['d_bnb'], 'B', r['B'])
cdw = [r for r in rows if r['d_cd'] > 1e-5]
print("CD worse cases:", [(r['label'], round(r['d_cd'], 3), r['total']) for r in cdw])
