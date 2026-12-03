import sys, json, uproot
out = {}
for p in open(sys.argv[1]).read().split('\n'):
    if not p: continue
    r = {}
    try:
        f = uproot.open(p)
        r['root_version'] = f.file.root_version
        r['streamers'] = sorted(f.file.streamers.keys())
        r['keys'] = sorted(set(f.classnames(recursive=True).values()))
    except Exception as e:
        r['error'] = repr(e)[:300]
    out[p] = r
json.dump(out, open(sys.argv[2], 'w'))
