# Hand computation of Combine LHCHCGModels K2 (c7) yields for a counting card at kappa_b=1.5,
# all other kappas=1, using Combine's data/lhc-hxswg/sm/br/BR4.txt node values (CSPLINE is exact at nodes).
import sys
cols="mH hbb htt hmm hcc hss htoptop hgluglu hgg hzg hww hzz W".split()
rows={}
for line in open(sys.argv[1]):
    t=line.split()
    try: m=float(t[0])
    except: continue
    rows[m]=dict(zip(cols,map(float,t)))
kb=1.5
for m in (120.0,125.0,125.09,130.0):
    r=rows[m]; smbrs=sum(r[k] for k in "hzz hww htt hmm hcc hbb hss hgluglu hgg hzg".split())
    gtot=(smbrs-r['hbb']-r['hss']+kb**2*(r['hbb']+r['hss']))/smbrs
    print(f"MH={m:7.2f}  BRbb+BRss={r['hbb']+r['hss']:.4e}  SMBRs={smbrs:.5f}  Gscal_tot={gtot:.6f}  yield(ggH_hgg, qqH_hzz)=10/Gscal_tot={10/gtot:.6f}")
