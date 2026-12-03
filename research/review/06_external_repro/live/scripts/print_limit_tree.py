# usage: print_limit_tree.py <label> <higgsCombine*.root> ...   -- prints the `limit` tree (quantileExpected, limit)
import sys, uproot
for p in sys.argv[1:]:
    t = uproot.open(p)["limit"].arrays(["quantileExpected", "limit"], library="np")
    name = p.split("/")[-1]
    print("%-52s %s" % (name, "  ".join("q%.3f=%.4f" % (q, l) for q, l in zip(t["quantileExpected"], t["limit"]))))
