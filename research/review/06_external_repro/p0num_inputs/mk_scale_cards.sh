#!/bin/sh
# Counting cards for REV-NUM-03(e): bin b carries one process with rate s scaled by rateParam R (init R0, range),
# observing n. Exact MLE R = n/s, exact sigma_R = R/sqrt(n). Bin a pins the POI r (independent of R).
# usage: mk_scale_cards.sh <outdir>
out=$1; mkdir -p $out
mk() { # name s n R0 lo hi
cat > $out/$1.txt <<CARD
imax 2
jmax 1
kmax 0
bin a b
observation 10 $3
bin a b
process sig bkg
process 0 1
rate 10 $2
R rateParam b bkg $4 [$5,$6]
CARD
}
mk big1e6   1     1e6  9e5   0 1e8
mk big1e9   1     1e9  9e8   0 1e11
mk big1e10  1     1e10 9e9   0 1e12
mk big1e11  1     1e11 9e10  0 1e13
mk big1e12  1     1e12 9e11  0 1e14
mk ctrl1    1e6   1e6  0.9   0 10
mk small1e4 1e10  1e6  0.9e-4 0 1
mk small1e5 1e11  1e6  0.9e-5 0 1
mk small1e6 1e12  1e6  0.9e-6 0 1
mk small1e6sym 1e12 1e6 0.9e-6 -1 1
mk small1e9  1e15  1e6  0.9e-9 0 1
mk far      1     1e6  1e-3  0 1e8
mk small1e71e13  1e6  0.9e-7 0 1
