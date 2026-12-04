# Try to import a combine-fit HS3 v0.2 export with ROOT's RooJSONFactoryWSTool (ROOT 6.30.07 in the Combine container).
import sys, ROOT
ws = ROOT.RooWorkspace("w")
tool = ROOT.RooJSONFactoryWSTool(ws)
ok = tool.importJSON(sys.argv[1])
print("importJSON returned", ok)
ws.Print()
for m in ws.allGenericObjects():
    print("generic:", m.GetName(), m.ClassName())
