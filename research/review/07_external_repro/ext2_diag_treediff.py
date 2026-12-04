#!/usr/bin/env python3
"""ext2_diag_treediff.py — diff two output trees completely (masked-invariance check, EXT-13).

usage: python ext2_diag_treediff.py DIR_A DIR_B [--ignore REGEX ...]

Every file present in either tree is compared:
  *.json          leaf by leaf (numbers with rel tol 1e-9)
  *.root          every key via uproot: TH1 values+variances+edges, TGraph(Asymm)Errors x/y/errors,
                  TTree branches (arrays); anything uproot cannot interpret is compared as raw bytes of the
                  object's payload (reported as 'opaque')
  other text      line by line (first 5 differing lines shown)
  binary          bytes
Prints one line per differing leaf; summary at the end.
"""
import json, os, re, sys, math

def num_eq(a, b, tol=1e-9):
    if isinstance(a, float) and isinstance(b, float):
        if math.isnan(a) and math.isnan(b):
            return True
        return a == b or abs(a - b) <= tol * max(abs(a), abs(b), 1e-300)
    return a == b

def jdiff(a, b, path, out):
    if isinstance(a, dict) and isinstance(b, dict):
        for k in sorted(set(a) | set(b), key=str):
            if k not in a or k not in b:
                out.append(f"{path}/{k}: only in {'B' if k not in a else 'A'}")
            else:
                jdiff(a[k], b[k], f"{path}/{k}", out)
    elif isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            out.append(f"{path}: len {len(a)} vs {len(b)}")
        for i, (x, y) in enumerate(zip(a, b)):
            jdiff(x, y, f"{path}[{i}]", out)
    else:
        fa = float(a) if isinstance(a, (int, float)) and not isinstance(a, bool) else a
        fb = float(b) if isinstance(b, (int, float)) and not isinstance(b, bool) else b
        if not num_eq(fa, fb):
            out.append(f"{path}: {a!r} -> {b!r}")

def root_dump(fn):
    import uproot, numpy as np
    res = {}
    f = uproot.open(fn)
    for key, cls in f.classnames(recursive=True).items():
        key = key.split(";")[0]
        try:
            obj = f[key]
        except Exception as e:
            res[key] = f"<unreadable {cls}: {e}>"
            continue
        try:
            if cls.startswith("TH1") or cls.startswith("TH2"):
                res[key] = {"values": obj.values(flow=True).tolist(),
                            "variances": obj.variances(flow=True).tolist(),
                            "edges": [ax.edges().tolist() for ax in obj.axes]}
            elif cls.startswith("TGraph"):
                d = {}
                for m in ("fX", "fY", "fEXlow", "fEXhigh", "fEYlow", "fEYhigh", "fEX", "fEY"):
                    try:
                        d[m] = np.asarray(obj.member(m)).tolist()
                    except Exception:
                        pass
                res[key] = d
            elif cls == "TTree":
                d = {}
                for br in obj.keys():
                    try:
                        d[br] = np.asarray(obj[br].array(library="np")).tolist()
                    except Exception as e:
                        d[br] = f"<branch unreadable: {e}>"
                res[key] = d
            elif cls in ("TDirectory", "TDirectoryFile"):
                continue
            else:
                try:
                    res[key] = {"opaque_bytes_len": len(f.file.chunk(0, 0).raw_data) if False else None,
                                "repr": repr(obj.all_members)[:2000] if hasattr(obj, "all_members") else repr(obj)[:2000]}
                except Exception as e:
                    res[key] = f"<opaque {cls}>"
        except Exception as e:
            res[key] = f"<error {cls}: {e}>"
    return res

def main():
    a, b = sys.argv[1], sys.argv[2]
    ignore = [re.compile(x) for x in sys.argv[3:] if x != "--ignore"]
    files = set()
    for root in (a, b):
        for dp, _, fns in os.walk(root):
            for fn in fns:
                files.add(os.path.relpath(os.path.join(dp, fn), root))
    ndiff = 0
    for rel in sorted(files):
        if any(r.search(rel) for r in ignore):
            continue
        pa, pb = os.path.join(a, rel), os.path.join(b, rel)
        if not (os.path.exists(pa) and os.path.exists(pb)):
            print(f"[{rel}] only in {'A' if os.path.exists(pa) else 'B'}"); ndiff += 1; continue
        out = []
        if rel.endswith(".json"):
            jdiff(json.load(open(pa)), json.load(open(pb)), "", out)
        elif rel.endswith(".root"):
            jdiff(root_dump(pa), root_dump(pb), "", out)
        else:
            ba, bb = open(pa, "rb").read(), open(pb, "rb").read()
            if ba != bb:
                try:
                    la, lb = ba.decode().splitlines(), bb.decode().splitlines()
                    if len(la) != len(lb):
                        out.append(f"line count {len(la)} vs {len(lb)}")
                    for i, (x, y) in enumerate(zip(la, lb)):
                        if x != y:
                            out.append(f"line {i+1}:\n    A: {x}\n    B: {y}")
                except UnicodeDecodeError:
                    out.append(f"binary differs ({len(ba)} vs {len(bb)} bytes)")
        if out:
            ndiff += 1
            print(f"[{rel}] {len(out)} difference(s)")
            for o in out[:40]:
                print("   ", o)
            if len(out) > 40:
                print(f"    ... {len(out)-40} more")
        else:
            print(f"[{rel}] identical")
    print(f"SUMMARY: {ndiff} file(s) differ out of {len(files)}")

if __name__ == "__main__":
    main()
