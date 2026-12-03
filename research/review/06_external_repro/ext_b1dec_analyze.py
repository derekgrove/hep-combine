import sys, json, re, os, hashlib, collections
W = sys.argv[1]; SP = W.rsplit('/work/', 1)[0]
files = [l.strip() for l in open(f'{W}/allroot.txt')]
hdr = json.load(open(f'{W}/hdr.json'))
rows = []
for i, p in enumerate(files, 1):
    txt = open(f'{W}/probe/{i:04d}.txt').read()
    md5 = hashlib.md5(open(p, 'rb').read()).hexdigest()
    if '/b1b/real/' in p:
        sp = os.path.join(os.path.dirname(p), 'SOURCE_PATH.txt')
        src = 'combine-repo:' + (open(sp).read().strip() if os.path.exists(sp) else '?')
    else:
        src = p.split('/work/b1c/')[1]
    h = hdr.get(p)
    rec = dict(i=i, path=p.replace(SP, '<scratch>'), src=src, md5=md5, ver=h['ver'] if h else '?', size=os.path.getsize(p), ws=[], list_err=None)
    m = re.search(r'LIST (ERROR: .*|PANICKED)', txt)
    if m: rec['list_err'] = m.group(1)[:200].replace(SP, '<scratch>')
    cur = None
    for line in txt.splitlines():
        m = re.match(r"  WS '(.*)': DECODE (OK|ERROR|PANICKED)(?: in [0-9.]+s)?(?:: (.*))?", line)
        if m:
            cur = dict(name=m.group(1), decode=m.group(2), derr=(m.group(3) or '')[:300], unsup=collections.Counter(), compile=None, cerr='')
            rec['ws'].append(cur); continue
        if cur is None: continue
        if line.startswith('    pdf kinds') or line.startswith('    func kinds'):
            for cls, n in re.findall(r'UNSUPPORTED:(\S+) x(\d+)', line):
                cur['unsup'][cls] += int(n)
        m = re.match(r'    COMPILE\[workspace\] (OK|ERROR|PANICKED)(?: in [0-9.]+s)?:? ?(.*)', line)
        if m:
            cur['compile'] = m.group(1); cur['cerr'] = m.group(2)[:300]
    rows.append(rec)
json.dump(rows, open(f'{W}/probe_rows.json', 'w'), indent=0, default=dict)
