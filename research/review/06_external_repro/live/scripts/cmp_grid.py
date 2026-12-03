import sys, numpy as np, uproot
def load(p):
    t = uproot.open(p)["limit"]
    a = t.arrays(["r", "deltaNLL", "quantileExpected"], library="np")
    return a
c, f = load(sys.argv[1]), load(sys.argv[2])
print("first entry (best fit): combine r=%.4f   combine-fit r=%.4f" % (c["r"][0], f["r"][0]))
cr, cd = c["r"][1:], c["deltaNLL"][1:]
fr, fd = f["r"][1:], f["deltaNLL"][1:]
print("n grid points:", len(cr), len(fr))
# align to a common reference point (r closest to 1.0) so that different best-fit references cancel
k = int(np.argmin(np.abs(cr - 1.0)))
print("%9s %14s %14s %12s %14s" % ("r", "dNLL combine", "dNLL cfit", "raw diff", "diff re r~1"))
off = (fd[k] - cd[k])
for i in range(0, len(cr), 2):
    print("%9.4f %14.6f %14.6f %12.2e %14.2e" % (cr[i], cd[i], fd[i], fd[i] - cd[i], (fd[i] - cd[i]) - off))
print("max |shape difference| after aligning at r~1: %.3e" % np.max(np.abs((fd - cd) - off)))
print("argmin on grid: combine r=%.4f, combine-fit r=%.4f" % (cr[np.argmin(cd)], fr[np.argmin(fd)]))
