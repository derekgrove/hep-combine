import math, sys
import numpy as np
import pytensor.tensor as pt
import pyhs3
from pyhs3.functions import standard as st
print("pyhs3", pyhs3.__version__)
def combine_logkappa_x(theta, log_lo, log_hi):          # Combine main: interface/CombineMathFuncs.h logKappaForX
    if abs(theta) >= 0.5: return log_hi if theta >= 0 else -log_lo
    khi, klo = log_hi, -log_lo
    avg, hd = 0.5*(khi+klo), 0.5*(khi-klo)
    t = 2*theta
    return avg + 0.125*t*(t*t*(3*t*t-10)+15)*hd
klo, khi = 0.9, 1.2
llo, lhi = math.log(klo), math.log(khi)
th = pt.dscalar("th")
import inspect
src = inspect.getsource(st.ProcessNormalizationFunction)
i = src.find("_asym_interpolation(")
print("call site:", " ".join(src[max(0, i-420):i+140].split())[-520:])
for name, args in (("kappa_sum=lhi+llo, kappa_diff=lhi-llo", (lhi+llo, lhi-llo)), ("kappa_sum=lhi-llo, kappa_diff=lhi+llo", (lhi-llo, lhi+llo))):
    expr = st._asym_interpolation(th, pt.constant(args[0]), pt.constant(args[1]))
    print(name)
    for t in (-1.5, -0.7, -0.3, 0.0, 0.2, 0.3, 0.49, 0.7, 1.0, 1.5):
        got = float(expr.eval({th: t})); ref = t*combine_logkappa_x(t, llo, lhi)
        print(f"   theta {t:+.2f}: pyhs3 log-shift {got:+.9f}   Combine {ref:+.9f}   diff {got-ref:+.2e}")
