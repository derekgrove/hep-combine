"""Run CombineHarvester's ValidateDatacards.py (the real one) and `hep-combine validate --official-json` on datacards
and compare validation.json, the printed summary, and where the real tool stops.

    python3 run_vd.py <hep-combine> <env python> <run_validate.py> <ch build dir> <ch package dir> <ValidateDatacards.py> \
        <work dir> <cards root> [mass]

A card is any .txt under the root with imax/bin, process and rate lines. Both tools run in the card's directory.
The mass is the given one, else taken from the directory name when it ends in digits, else 120.
"""
import concurrent.futures, json, os, re, subprocess, sys

def is_card(path):
    try:
        text = open(path, errors="replace").read()
    except OSError:
        return False
    keys = {l.split()[0] for l in text.splitlines() if l.strip() and not l.lstrip().startswith("#")}
    return ("imax" in keys or "bin" in keys) and "process" in keys and "rate" in keys

def block(text, start="=======Validation results=======", stop="=======hep-combine checks==========="):
    # the C++ side's "[SetFlag] ..." lines can land after the Python summary (two buffers on one pipe)
    lines = [l for l in text.splitlines() if not l.startswith("[SetFlag]")]
    try:
        i = next(k for k, l in enumerate(lines) if l.strip() == start)
    except StopIteration:
        return None
    out = []
    for l in lines[i + 2:]:
        if l.strip() == stop:
            if out and set(out[-1].strip()) == {"="}:
                out.pop()
            break
        out.append(l)
    return "\n".join(out).rstrip()

def diff_json(a, b, path, out, stats):
    if isinstance(a, dict) and isinstance(b, dict):
        for k in sorted(a.keys() | b.keys()):
            if k not in a: out.append(f"only hep-combine: {path}/{k} = {json.dumps(b[k])[:100]}")
            elif k not in b: out.append(f"only real: {path}/{k} = {json.dumps(a[k])[:100]}")
            else: diff_json(a[k], b[k], f"{path}/{k}", out, stats)
    elif isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b): out.append(f"list {path}: real {json.dumps(a)[:80]} hep-combine {json.dumps(b)[:80]}")
        else:
            for i, (x, y) in enumerate(zip(a, b)): diff_json(x, y, f"{path}[{i}]", out, stats)
    elif isinstance(a, (int, float)) and isinstance(b, (int, float)) and not isinstance(a, bool) and not isinstance(b, bool):
        stats["numbers"] += 1
        if a != b:
            rel = abs(a - b) / max(abs(a), abs(b), 1e-300)
            stats["maxrel"] = max(stats["maxrel"], rel)
            if rel > 1e-9: out.append(f"number {path}: real {a!r} hep-combine {b!r}")
    elif a != b:
        out.append(f"value {path}: real {a!r} hep-combine {b!r}")

def run_one(a):
    card, hep_combine_bin, py, runner, build, pkg, script, work, root, mass_arg = a
    rel = os.path.relpath(card, root)
    tag = rel.replace("/", "__")
    d = os.path.dirname(card)
    m = re.search(r"(?:^|[/._a-zA-Z])(\d{2,4})$", d)
    mass = mass_arg or (m.group(1) if m else "120")
    rj, cj, cr = (os.path.join(work, tag + s) for s in (".real.json", ".cf.json", ".cf.report.json"))
    try:
        r = subprocess.run([py, runner, build, pkg, script, os.path.basename(card), "--jsonFile", rj, "-p", "3", "--mass", mass], cwd=d, capture_output=True, text=True, timeout=1200)
        r_rc, r_out, r_err = r.returncode, r.stdout, r.stderr
    except subprocess.TimeoutExpired:
        r_rc, r_out, r_err = "timeout", "", "timeout"
    c = subprocess.run([hep_combine_bin, "validate", os.path.basename(card), "--official-json", cj, "--json", cr, "--print-level", "3", "--mass", mass], cwd=d, capture_output=True, text=True, timeout=1200)
    open(os.path.join(work, tag + ".real.out"), "w").write(r_out + "\n--- stderr\n" + r_err)
    open(os.path.join(work, tag + ".cf.out"), "w").write(c.stdout + "\n--- stderr\n" + c.stderr)
    real_ok = r_rc == 0 and os.path.exists(rj)
    try:
        findings = json.load(open(cr))["findings"]
    except Exception as e:
        findings = [{"rule": "NO-REPORT", "severity": "error", "message": (c.stderr or str(e))[-300:]}]
    stops = [f for f in findings if f["rule"] == "officialToolStops" and f["severity"] != "info"]
    res = {"card": rel, "mass": mass, "real_rc": r_rc, "real_ok": real_ok, "hep_combine_rc": c.returncode, "stops": [f["message"][:300] for f in stops], "diffs": [], "numbers": 0, "maxrel": 0.0}
    if not real_ok:
        lines = [l for l in (r_err + "\n" + r_out).splitlines() if l.strip()]
        picked = [l for l in lines if l.startswith("Problem:")] or [l for l in lines if "ERROR" in l or "terminating" in l or "bad_lexical_cast" in l and "what" in l] or [l for l in lines if "rror" in l or "xception" in l or "what()" in l or "terminate" in l]
        res["real_error"] = (picked[0] if picked else (lines[-1] if lines else "?")).strip()[:400]
    if real_ok and os.path.exists(cj):
        stats = {"numbers": 0, "maxrel": 0.0}
        try:
            diff_json(json.load(open(rj)), json.load(open(cj)), "", res["diffs"], stats)
        except Exception as e:
            res["diffs"].append(f"unreadable json: {e}")
        res.update(stats)
        res["bytes_equal"] = open(rj).read() == open(cj).read()
        rb, cb = block(r_out), block(c.stdout)
        res["print_equal"] = rb is not None and rb == cb
    if real_ok and not stops:
        res["verdict"] = "identical" if res.get("bytes_equal") and res.get("print_equal") else ("equal" if not res["diffs"] and res.get("print_equal") else ("PRINT" if not res["diffs"] else "DIFF"))
    elif real_ok and stops:
        res["verdict"] = "FALSESTOP"
    elif stops:
        res["verdict"] = "stop"
    else:
        res["verdict"] = "MISSEDSTOP"
    return res

def main():
    hep_combine_bin, py, runner, build, pkg, script, work, root = sys.argv[1:9]
    mass = sys.argv[9] if len(sys.argv) > 9 else None
    os.makedirs(work, exist_ok=True)
    cards = sorted(os.path.join(dp, f) for dp, _, fs in os.walk(root) for f in fs if f.endswith(".txt") and is_card(os.path.join(dp, f)))
    with concurrent.futures.ThreadPoolExecutor(max_workers=5) as pool:
        results = list(pool.map(run_one, [(c, hep_combine_bin, py, runner, build, pkg, script, work, root, mass) for c in cards]))
    count = {}
    for r in results:
        count[r["verdict"]] = count.get(r["verdict"], 0) + 1
        print(f"{r['verdict']:10} {r['card']:70} m={r['mass']:4} real={'ok' if r['real_ok'] else 'STOP(' + str(r['real_rc']) + ')'} numbers={r['numbers']} maxrel={r['maxrel']:.2g}")
        if not r["real_ok"]:
            print(f"           real: {r.get('real_error', '')[:300]}")
        for s in r["stops"][:3]:
            print(f"           hep-combine stop: {s[:260]}")
        for dline in r["diffs"][:6]:
            print(f"           {dline[:260]}")
        if r["real_ok"] and not r.get("print_equal", True) and not r["stops"]:
            print("           printed summaries differ")
    print("TOTAL", len(results), " ".join(f"{k}={v}" for k, v in sorted(count.items())), "numbers compared", sum(r["numbers"] for r in results))
    json.dump(results, open(os.path.join(work, "results.json"), "w"), indent=1)

if __name__ == "__main__":
    main()
