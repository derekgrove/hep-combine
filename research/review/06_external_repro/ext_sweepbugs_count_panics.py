import os, re, sys
pat = {"unwrap()": re.compile(r"\.unwrap\(\)"), "expect(": re.compile(r"\.expect\("), "panic!": re.compile(r"\bpanic!\("),
       "unreachable!": re.compile(r"\bunreachable!\("), "index[..]": re.compile(r"[A-Za-z0-9_\)\]]\[[^\]\[;]+\]")}
def strip(src):
    out=[]; skip=False; depth=0
    lines=src.split("\n"); i=0
    while i < len(lines):
        l=lines[i]
        if l.strip().startswith("#[cfg(test)]"):
            # skip the following item (mod or fn) by brace counting
            j=i+1; d=0; started=False
            while j < len(lines):
                d+=lines[j].count("{")-lines[j].count("}")
                if "{" in lines[j]: started=True
                j+=1
                if started and d<=0: break
            i=j; continue
        s=l.split("//")[0]
        if not s.strip().startswith(("///","//!")): out.append(s)
        i+=1
    return out
for root in sys.argv[1:]:
    tot={k:0 for k in pat}; per={}
    for dp,_,fs in os.walk(os.path.join(root,"src")):
        for f in fs:
            if not f.endswith(".rs"): continue
            p=os.path.join(dp,f); rel=os.path.relpath(p,root)
            ls=strip(open(p,encoding="utf8").read())
            c={k:sum(len(r.findall(l)) for l in ls) for k,r in pat.items()}
            per[rel]=c
            for k in c: tot[k]+=c[k]
    print(root.split("/")[-1], "non-test totals:", tot, "explicit (unwrap+expect+panic+unreachable) =", sum(tot[k] for k in list(pat)[:4]))
    top=sorted(per.items(), key=lambda kv:-sum(kv[1][k] for k in list(pat)[:4]))[:8]
    for f,c in top: print("   ", f, {k:v for k,v in c.items()})
