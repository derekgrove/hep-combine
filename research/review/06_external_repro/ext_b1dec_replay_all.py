# Replay every GIANT-ALLOC / contained-panic event of a sweep dir with --trace and record the first
# combine_fit / hep_root frames of the refused allocation's stack.
import sys, os, re, glob, subprocess, json, collections
SP = sys.argv[1]; sweepdir = sys.argv[2]; out = sys.argv[3]
X = f'{SP}/snap/target/release/examples/ext_b1a_fuzz'
FIX = f'{SP}/work/b1a/fixtures'
fixtures = sorted((os.path.basename(p)[:-5] for p in glob.glob(f'{FIX}/*.root')), key=len, reverse=True)
tmp = f'{SP}/work/b1dec/replay'; os.makedirs(tmp, exist_ok=True)
res = []
for log in sorted(glob.glob(f'{sweepdir}/L*.log')):
    tag = os.path.basename(log)[:-4]
    layer, rest = tag.split('_', 1)
    fx = next(f for f in fixtures if rest.startswith(f + '_'))
    ws = rest[len(fx) + 1:]
    ws = '-' if ws == 'auto' else ws
    for line in open(log, errors='replace'):
        m = re.match(r'X (\d+) GIANT-ALLOC request=(\d+)', line)
        kind = None
        if m: kind = 'GIANT'
        else:
            m = re.match(r'E (\d+) c .*\|\| (\S+\.rs:\d+:\d+) \|\|', line)
            if m: kind = 'PANIC'
        if not kind: continue
        idx = m.group(1)
        p = subprocess.run([X, 'replay', layer, f'{FIX}/{fx}.root', ws, '2842', idx, tmp, '--random', '0', '--trace'],
                           capture_output=True, text=True, errors='replace', timeout=60)
        txt = p.stdout + p.stderr
        mut = re.search(r'mutation: (\S+)', txt)
        frames = re.findall(r'\d+: ((?:combine_fit|hep_root)::\S+)\s+at (\S+)', txt)
        frames = [(f, re.sub(r'.*/(src/\S+|hep-root-[^/]+/src/\S+)', r'\1', loc)) for f, loc in frames]
        panic = re.search(r'panic: (.*)', txt)
        sz = re.search(r'refused allocation of (\d+)', txt)
        res.append(dict(layer=layer, tag=tag, fixture=fx, ws=ws, idx=int(idx), kind=kind, mutation=mut.group(1) if mut else None,
                        size=int(sz.group(1)) if sz else None, frames=frames[:6], panic=panic.group(1)[:200] if panic else None,
                        outcome=(re.search(r'outcome: (.*)', txt) or [None, None])[1] if re.search(r'outcome', txt) else None))
json.dump(res, open(out, 'w'), indent=1)
sig = collections.Counter()
ex = {}
for r in res:
    s = (r['kind'], r['frames'][0][1] if r['frames'] else (r['panic'] or '?'))
    sig[s] += 1; ex.setdefault(s, r)
for s, n in sig.most_common():
    r = ex[s]
    print(n, s, '| first:', r['tag'], r['idx'], r['mutation'], r['size'], '| stack:', ' <- '.join(f"{f.split('::')[-1]}@{l}" for f, l in r['frames'][:4]))
