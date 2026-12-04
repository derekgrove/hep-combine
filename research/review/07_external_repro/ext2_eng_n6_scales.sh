#!/bin/bash
# T1/eng: krylov-fit / fit POI error with a small-scale POI (r ~ 1e-a) anti-correlated (rho = -0.98) with a
# large-scale rateParam R (~1e+b). Exact sigma_r = 0.224711 * 10^-a (closed form of the linear Poisson model).
# usage: ext2_eng_n6_scales.sh <combine-fit> <workdir>
CF=$1; W=$2; mkdir -p $W; cd $W
for ab in "0 0" "3 0" "3 3" "6 0" "3 6" "6 3" "6 6" "9 3"; do
  set -- $ab; a=$1; b=$2
  s=$(python3 -c "print(f'{1e3*10**$a:.6g}')"); y=$(python3 -c "print(f'{1e1*10**$a:.6g}')")
  bb=$(python3 -c "print(f'{1e3*10**-$b:.6g}')"); z=$(python3 -c "print(f'{1e1*10**-$b:.6g}')")
  R0=$(python3 -c "print(f'{10**$b:.6g}')"); Rh=$(python3 -c "print(f'{10*10**$b:.6g}')")
  printf "imax 3\njmax 1\nkmax 0\nbin x y z\nobservation 2000 10 10\nbin x x y z\nprocess sig bkg sig bkg\nprocess 0 1 0 1\nrate $s $bb $y $z\nR rateParam x bkg $R0 [0,$Rh]\nR rateParam z bkg $R0 [0,$Rh]\n" > N6_$a_$b.txt
  $CF krylov-fit N6_$a_$b.txt --json k.json > k.log 2>&1; kx=$?
  $CF fit N6_$a_$b.txt --json f.json > f.log 2>&1; fx=$?
  python3 - $a $b <<'EOF'
import json, sys
a, b = int(sys.argv[1]), int(sys.argv[2])
ex = 0.22471103556556915 * 10**-a
k = json.load(open("k.json")); f = json.load(open("f.json"))
fe = None
for key in ("errors",):
    pass
txt = json.dumps(f)
# find r error in fit json
def find(d):
    if isinstance(d, dict):
        if d.get("name") == "r" and "error" in d: return d["error"]
        for v in d.values():
            r = find(v)
            if r is not None: return r
    if isinstance(d, list):
        for v in d:
            r = find(v)
            if r is not None: return r
    return None
fr = find(f)
if fr is None and isinstance(f.get("parameters"), dict): fr = f["parameters"].get("r", {}).get("error")
kr = k["pois"]["r"]["error"]
print(f"r~1e-{a} R~1e{b}: exact sigma_r {ex:.6e} | krylov-fit conv={k['converged']} sigma_r {kr:.6e} (ratio {kr/ex:.4f}) | fit conv={f.get('converged')} sigma_r {fr} (ratio {fr/ex if fr else float('nan'):.4f})")
EOF
done
