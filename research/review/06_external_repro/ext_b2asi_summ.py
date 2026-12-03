import sys, re
rows = {}
for line in open(sys.argv[1]):
    if line.startswith('SUMMARY'):
        kv = dict(re.findall(r'(\w+)=([^ |]+)', line))
        m = re.search(r'eps_def\[min,max\]=\[([^,]+),([^\]]+)\]', line)
        mp = re.search(r'max\|eps\| prop=(\S+)', line); mc = re.search(r'max\|closure\| prop=(\S+)', line)
        nd = re.search(r'nodes def=(\d+) prop<=(\d+)', line); t = re.search(r't def<=(\S+)s prop<=(\S+)s', line)
        rows.setdefault((kv['kind'], kv['sigma']), {}).update(dict(emin=float(m.group(1)), emax=float(m.group(2)), prop=mp.group(1), clos=mc.group(1), nd=nd.group(1), np=nd.group(2), td=t.group(1), tp=t.group(2)))
    elif line.startswith('LIM '):
        kv = dict(re.findall(r'(\w+)=([^ |]+)', line))
        rel = re.search(r'rel\(lib/ref-1\)\[[^\]]+\]%=\[([^\]]+)\]', line).group(1).split(',')
        pr = re.search(r'rel\(prop/ref-1\)max=(\S+)', line).group(1)
        rh = re.search(r'unclamped\)-1=(\S+) pred\(-eps\*sqrtBeff/Z\)=(\S+)', line)
        d = rows.setdefault((kv['kind'], kv['sigma']), {}).setdefault('lim', [])
        d.append((kv['f'], kv['Beff'], kv['eps'], rh.group(1), rh.group(2), rel[0], rel[2], rel[4], pr))
print("| kind | sigma | Asimov signal-yield error -eps: [min, max] over 40 positions | prop max|eps| | closure | nodes def/prop | t_gen def/prop (s) |")
print("|---|---|---|---|---|---|---|")
for (k, s), r in rows.items():
    if 'emin' not in r: continue
    print(f"| {k} | {s} | [{-r['emax']*100:+.3g} %, {-r['emin']*100:+.3g} %] | {r['prop']} | {r['clos']} | {r['nd']}/{r['np']} | {r['td']}/{r['tp']} |")
print()
print("| kind | sigma | pos f | B_eff | eps | rhat(r=1)-1 | pred -eps*sqrt(Beff)/Z | lib/ref-1 at 2.5% | median | 97.5% | prop/ref-1 max |")
print("|---|---|---|---|---|---|---|---|---|---|---|")
for (k, s), r in rows.items():
    for l in r.get('lim', []):
        print(f"| {k} | {s} | {l[0]} | {l[1]} | {l[2]} | {l[3]} | {l[4]} | {l[5]} % | {l[6]} % | {l[7]} % | {l[8]} |")
