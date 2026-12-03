import sys
d=int(sys.argv[1]); kind=sys.argv[2]
head="imax 1\njmax 1\nkmax *\nbin ch\nobservation 12\nbin ch ch\nprocess sig bkg\nprocess 0 1\nrate 3.0 5.0\nbkgsys lnN - 1.10\n"
if kind=="paren": body="scale rateParam ch bkg "+"("*d+"@0"+")"*d+" bkgsys\n"
elif kind=="neg": body="scale rateParam ch bkg "+"-"*d+"@0 bkgsys\n"
elif kind=="func": body="scale rateParam ch bkg "+"exp("*d+"@0"+")"*d+" bkgsys\n"
elif kind=="pow": body="scale rateParam ch bkg @0"+"^1"*d+" bkgsys\n"
open(sys.argv[3],"w").write(head+body)
