import json, re, collections, sys
W = sys.argv[1]
rows = json.load(open(f'{W}/probe_rows.json'))
st = json.load(open(f'{W}/streamers_all.json'))
SP = W.rsplit('/work/', 1)[0]
txts = {r['i']: open(f'{W}/probe/{r["i"]:04d}.txt').read() for r in rows}
out = []
P = out.append
def short(s, n=110):
    s = re.sub(r'\s+', ' ', s); return s if len(s) <= n else s[:n] + '...'
P('# (i) per file: one row per file x workspace (files with no RooWorkspace key: one row, ws "-")')
P('# idx | source | ROOT | md5[:8] | ws | decode | compile | error / unsupported classes')
for r in rows:
    ver = st[r['path'].replace('<scratch>', SP)]['root_version']
    if r['list_err']:
        P(f"{r['i']} | {r['src']} | {ver} | {r['md5'][:8]} | - | LIST-ERROR | - | {short(r['list_err'])}"); continue
    if not r['ws']:
        P(f"{r['i']} | {r['src']} | {ver} | {r['md5'][:8]} | - | no-ws | - |"); continue
    for w in r['ws']:
        un = ','.join(f'{k}x{v}' for k, v in sorted(w['unsup'].items()))
        P(f"{r['i']} | {r['src']} | {ver} | {r['md5'][:8]} | {w['name']} | {w['decode']} | {w['compile']} | {short(w['cerr'] or w['derr'])}{' | unsup: ' + un if un else ''}")
# (ii) per unsupported class
P('')
P('# (ii) per unsupported C++ class (graph-level RooPdfDef/RooFuncDef::Unsupported); files = distinct paths, uniq = distinct md5, ws = workspaces, objects = graph nodes')
cls = collections.defaultdict(lambda: dict(files=set(), md5=set(), ws=0, objs=0, blocks=0))
for r in rows:
    for w in r['ws']:
        for k, v in w['unsup'].items():
            c = cls[k]; c['files'].add(r['path']); c['md5'].add(r['md5']); c['ws'] += 1; c['objs'] += v
            if k in w['cerr']: c['blocks'] += 1
for k, c in sorted(cls.items(), key=lambda x: -x[1]['objs']):
    P(f"{k}: files={len(c['files'])} uniq_files={len(c['md5'])} workspaces={c['ws']} objects={c['objs']} named_in_compile_error={c['blocks']}")
# (iii) totals
P('')
P('# (iii) totals')
allw = [(r, w) for r in rows for w in r['ws']]
uniq = {}
for r, w in allw: uniq[(r['md5'], w['name'])] = (r, w)
vers = sorted({st[r['path'].replace('<scratch>', SP)]['root_version'] for r, w in allw}, key=lambda v: [int(x) for x in re.findall(r'\d+', v)])
def tot(label, pairs):
    files = {r['path'] for r, w in pairs}; md5 = {r['md5'] for r, w in pairs}
    dec = collections.Counter(w['decode'] for r, w in pairs); com = collections.Counter(w['compile'] for r, w in pairs)
    P(f"{label}: files={len(files)} (unique content {len(md5)}) workspaces={len(pairs)} decode={dict(dec)} compile={dict(com)}")
P(f"inputs: {len(rows)} .root files ({len({r['md5'] for r in rows})} unique by md5); with >=1 RooWorkspace: {sum(1 for r in rows if r['ws'])}; without: {sum(1 for r in rows if not r['ws'] and not r['list_err'])}; hep-root cannot open: {sum(1 for r in rows if r['list_err'])}")
P(f"ROOT versions among workspace files: {vers[0]} .. {vers[-1]} ({len(vers)} distinct)")
tot('all (file, ws) pairs', allw)
tot('deduplicated by (md5, ws)', list(uniq.values()))
big = collections.Counter(r['src'].split('/')[1] if r['src'].startswith('dl_cern') else r['src'].split('/')[0] for r, w in allw)
tot('excluding the 456 workspace_signal files', [(r, w) for r, w in allw if w['name'] != 'workspace_signal'])
tot('deduplicated, excluding workspace_signal', [(r, w) for r, w in uniq.values() if w['name'] != 'workspace_signal'])
ce = collections.Counter(re.sub(r'(workspace|PDF|function|RooDataHist) .[^ ]*. ', r'\1 * ', re.sub(r' \(servers.*| -?[0-9][0-9.e-]*$|bin [0-9]+ ', ' ', w['cerr']))[:110] for r, w in uniq.values() if w['compile'] == 'ERROR')
P('compile error classes (deduplicated, names masked):')
for k, v in ce.most_common(): P(f'  {v:4d}  {k}')
open(f'{W}/tables.txt', 'w').write('\n'.join(out) + '\n')
