import sys, struct, json
out = {}
for line in open(sys.argv[1]):
    p = line.strip()
    with open(p, 'rb') as f:
        h = f.read(64)
    if h[:4] != b'root':
        out[p] = None; continue
    v = struct.unpack('>i', h[4:8])[0]
    big = v > 1000000
    if big: v -= 1000000
    out[p] = {"fVersion": v, "ver": f"{v//10000}.{(v//100)%100:02d}/{v%100:02d}", "big": big}
json.dump(out, open(sys.argv[2], 'w'), indent=0)
