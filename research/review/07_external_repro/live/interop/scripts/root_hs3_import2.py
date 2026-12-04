# Same as root_hs3_import.py, but first replaces every JSON null by +-50 (bounds) so ROOT's parser gets past it,
# then evaluates the NLL at a few points (r, lumi, bsys) for comparison with combine-fit's Model::nll.
import sys, json, ROOT
d = json.load(open(sys.argv[1]))
def fix(o):
    if isinstance(o, dict):
        o = {k: v for k, v in o.items() if not (k == "misc")}
        return {k: (-50.0 if (v is None and k == "min") else 50.0 if (v is None and k == "max") else fix(v)) for k, v in o.items()}
    if isinstance(o, list):
        return [(-50.0 if (x is None and i == 0) else 50.0 if x is None else fix(x)) for i, x in enumerate(o)]
    return o
json.dump(fix(d), open("fixed.json", "w"))
ws = ROOT.RooWorkspace("w")
tool = ROOT.RooJSONFactoryWSTool(ws)
print("importJSON returned", tool.importJSON("fixed.json"))
ws.Print()
mc = [o for o in ws.allGenericObjects() if o.InheritsFrom("RooStats::ModelConfig")]
print("ModelConfigs:", [m.GetName() for m in mc])
datas = list(ws.allData()); print("data:", [x.GetName() for x in datas])
pdfs = [p for p in ws.allPdfs() if p.InheritsFrom("RooSimultaneous") or "model" in p.GetName()]
print("pdfs:", [p.GetName() for p in ws.allPdfs()])
if mc:
    pdf = mc[0].GetPdf(); data = datas[0]
    nll = pdf.createNLL(data, ROOT.RooFit.Constrain(mc[0].GetNuisanceParameters()), ROOT.RooFit.GlobalObservables(mc[0].GetGlobalObservables()) if mc[0].GetGlobalObservables() else ROOT.RooFit.Offset(False))
    pars = pdf.getParameters(data)
    pars.Print("v")
    for pt in [dict(r=1, lumi=0, bsys=0), dict(r=0, lumi=0, bsys=0), dict(r=2, lumi=0.5, bsys=-1), dict(r=1.5, lumi=-1.2, bsys=0.7)]:
        for k, v in pt.items():
            var = pars.find(k)
            if var: var.setVal(v)
            else: print("missing", k)
        print("POINT", pt, "NLL", nll.getVal())
