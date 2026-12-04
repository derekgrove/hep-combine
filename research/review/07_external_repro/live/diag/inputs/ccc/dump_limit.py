import sys, uproot, numpy as np
for fn in sys.argv[1:]:
    f = uproot.open(fn)
    print("##", fn, "keys:", [k for k in f.keys()])
    t = f["limit"]
    print("   branches:", [(b, t[b].typename) for b in t.keys()])
    for b in t.keys():
        print(f"   {b:20s} {t[b].array(library='np').tolist()}")
