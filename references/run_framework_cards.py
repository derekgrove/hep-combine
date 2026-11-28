#!/usr/bin/env python3
"""Every completed framework run: combine-fit on the same card and the same command, against Combine's stored output."""
import glob, json, os, re, subprocess, sys, time
C = os.path.expanduser("~/Downloads/cc_completed_fits_2026_11_02"); here = os.path.dirname(os.path.abspath(__file__))
X = os.path.join(here, "..", "validate", "bin", "combine")
def run(args, cwd):
    t = time.time()
    out = subprocess.run([X, *args], capture_output=True, text=True, cwd=cwd)
    return out.stdout + out.stderr, out.returncode, time.time() - t
rows = []
for run_dir in sorted(glob.glob(C + "/run_*")):
    tag = os.path.basename(run_dir).replace("run_", "")
    for p in sorted(glob.glob(run_dir + "/datacards/*/")):
        name = os.path.basename(p.rstrip("/"))
        card = p + name + ".txt"
        if not os.path.exists(card): continue
        w = f"{here}/out/{tag}/{name}"; os.makedirs(w, exist_ok=True)
        row = {"run": tag, "card": name}
        if "CR_data" in tag:
            o, rc, t = run(["-M", "FitDiagnostics", "--skipSBFit", "--saveShapes", "--saveWithUncertainties", "--robustHesse", "1", "--numToysForShapes", "200", "-m", "120", "-d", card, "-n", ".Test"], w)
            row.update(rc=rc, t_fd=t, log=o[-300:] if rc else "", combine=p + "fitDiagnostics.Test.root", ours=w + "/fitDiagnostics.Test.root")
        else:
            so = open(glob.glob(p + "*_Significance.out")[0]).read(); lo = open(glob.glob(p + "*_AsymptoticLimits.out")[0]).read()
            o, rc, t = run(["--expectSignal=1", "-t", "-1", "-M", "Significance", "-m", "120", "-d", card, "-n", ".Test"], w)
            row.update(rc=rc, t_sig=t, z_ours=(re.findall(r"Significance: (\S+)", o) or [None])[-1], z_cc=(re.findall(r"Significance: (\S+)", so) or [None])[-1], log=o[-300:] if rc else "")
            o, rc2, t = run(["-M", "AsymptoticLimits", "-m", "120", "-d", card, "-n", ".limit"], w)
            grab = lambda s: [float(x) for x in re.findall(r"Expected\s+\S+: r < (\S+)", s)] + [float(x) for x in re.findall(r"Observed Limit: r < (\S+)", s)]
            row.update(rc2=rc2, t_lim=t, lim_ours=grab(o), lim_cc=grab(lo), log2=o[-300:] if rc2 else "")
        rows.append(row); print(tag[:34], name[:34], row.get("z_ours"), row.get("z_cc"), row["rc"], flush=True)
json.dump(rows, open(here + "/results.json", "w"), indent=1)
