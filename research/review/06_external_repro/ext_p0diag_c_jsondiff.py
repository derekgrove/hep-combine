import json, sys
a, b = (json.load(open(p)) for p in sys.argv[1:3])
def walk(x, y, path):
    if isinstance(x, dict):
        for k in x: walk(x[k], y.get(k), path + "/" + str(k))
    elif isinstance(x, list):
        for i, (u, v) in enumerate(zip(x, y)): walk(u, v, f"{path}[{i}]")
    elif x != y:
        print(f"{path}: {x} -> {y}")
walk(a, b, "")
