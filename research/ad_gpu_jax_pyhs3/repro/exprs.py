import sys, json, copy
import pyhs3
from pyhs3 import generic_parse as gp
print("pyhs3", pyhs3.__version__)
for e in ["x^2", "x**2", "pow(x,2)", "ifelse(x>0, x, 0-x)", "max(x,0)", "x>0 && y>0", "!(x>0)", "(x>0)?x:y", "TMath::Max(x,0)", "@0+1", "1.2e-3*x", "abs(2*x+1)"]:
    try:
        s = gp.parse_expression(e)
        print(f"  {e:<24} -> sympy {str(s):<28} free={sorted(map(str, s.free_symbols))} funcs={sorted(str(f.func) for f in s.atoms(gp.sp.Function))}")
    except Exception as ex:
        print(f"  {e:<24} -> {type(ex).__name__}: {str(ex)[:90]}")
d = json.load(open(sys.argv[1]))
for f in d.get("functions", []):
    f["expression"] = "1 + 0.05*alpha"
try:
    ws = pyhs3.Workspace(**d); ws.model(ws.analyses[0], progress=False); print("asym_param with named expression: builds")
except Exception as ex:
    print("asym_param with named expression ->", type(ex).__name__, " | ".join(str(ex).splitlines()[:4])[:420])
