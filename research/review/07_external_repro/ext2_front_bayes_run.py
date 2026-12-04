"""Run `combine-fit bayesian` over cards x priors x intervals x methods (sampling methods over 5 seeds).
Writes one JSON line per run to argv[1]."""
import json, subprocess, sys, os, tempfile, itertools

CF = "/private/tmp/claude-501/s/838206675021/scratchpad/r2/cf/target/release/combine-fit"
CARDS = "/private/tmp/claude-501/s/838206675021/scratchpad/r2/tracks/front/bay/cards"
out = open(sys.argv[1], "w")
only = sys.argv[2].split(",") if len(sys.argv) > 2 else None

jobs = []
for card in ["c0_3", "c3_3", "c10_5", "c100_80", "c10_5_lnN", "c10_5_gmN"]:
    priors = [("flat", 0.0, 20.0), ("jeffreys", 0.0, 20.0), ("log-uniform", 0.01, 20.0)]
    if card.endswith("gmN"):
        priors = [("flat", 0.0, 20.0), ("log-uniform", 0.01, 20.0)]
    if card == "c3_3":
        priors.append(("flat", 0.0, 5.0))
    if card == "c100_80":
        priors.append(("flat", 0.0, 60.0))
    if card == "c0_3":
        priors.append(("flat", 0.0, 100.0))
    for (prior, rmin, rmax) in priors:
        for interval in ["upper", "central", "hpd"]:
            for method in ["simple", "toymc", "mcmc", "hmc"]:
                seeds = [1] if method == "simple" else [1, 2, 3, 4, 5]
                for s in seeds:
                    jobs.append((card, prior, rmin, rmax, interval, method, s))

for (card, prior, rmin, rmax, interval, method, s) in jobs:
    if only and card not in only:
        continue
    with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as tf:
        jpath = tf.name
    cmd = [CF, "bayesian", f"{CARDS}/{card}.txt", "--method", method, "--prior", prior, "--interval", interval,
           "--r-min", str(rmin), "--r-max", str(rmax), "--seed", str(s), "--json", jpath]
    p = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
    rec = {"card": card, "prior": prior, "rmin": rmin, "rmax": rmax, "interval": interval, "method": method, "seed": s,
           "rc": p.returncode}
    if p.returncode == 0:
        try:
            j = json.load(open(jpath))
            for k in ["lower", "upper", "limit_err", "split_rhat", "ess", "acceptance_rate", "n_divergences", "posterior_mean"]:
                if k in j:
                    rec[k] = j[k]
        except Exception as e:
            rec["parse_error"] = str(e)
    else:
        rec["stderr"] = p.stderr[-300:]
    os.unlink(jpath)
    out.write(json.dumps(rec) + "\n"); out.flush()
