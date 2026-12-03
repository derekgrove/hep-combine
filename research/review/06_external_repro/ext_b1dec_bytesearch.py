# Independent check: uproot decompresses the RooWorkspace key; every Rust-decoded dataset column / RooDataHist
# weight array must appear in the payload as one contiguous big-endian run (f64, else f32), and the int32 just
# before it (when present) is reported, to compare with the element count.
import sys, json, struct, uproot, numpy as np
path, wsname, dump = sys.argv[1], sys.argv[2], sys.argv[3]
f = uproot.open(path); key = f.key(wsname)
chunk, cursor = key.get_uncompressed_chunk_cursor()
b = bytes(chunk.raw_data.tobytes())
if len(b) != key.fObjlen: b = b[cursor.index:cursor.index + key.fObjlen]
d = json.load(open(dump))
def find(arr):
    for fmt, w in (('>d', 8), ('>f', 4)):
        a = np.array(arr, dtype=fmt)
        if w == 4 and not np.array_equal(a.astype(float), np.array(arr)): continue
        pat = a.tobytes(); hits = []; s = 0
        while True:
            i = b.find(pat, s)
            if i < 0: break
            hits.append(i); s = i + 1
        if hits:
            pre = [struct.unpack('>i', b[h-4:h])[0] for h in hits if h >= 4]
            return fmt, len(hits), pre[:3]
    return None, 0, []
tot = ok = 0
for kind in ('datasets', 'data_hists'):
    for n, r in d[kind].items():
        arrs = list(r['columns'].items()) + ([('weights', r['weights'])] if kind == 'datasets' and r['weights'] else []) if kind == 'datasets' else [('weights', r['weights'])]
        for cn, arr in arrs:
            if len(arr) < 2: continue
            fmt, nh, pre = find(arr); tot += 1; ok += nh > 0
            print(f"{kind[:-1]} {n}.{cn}: n={len(arr)} found={'yes' if nh else 'NO'} as {fmt} hits={nh} int32_before={pre}")
print(f"TOTAL arrays={tot} found_contiguous={ok}")
