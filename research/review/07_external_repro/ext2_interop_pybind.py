"""T5 interop: exercise every exported function of the combine-fit PyO3 bindings on good and bad input.
usage: python ext2_interop_pybind.py <dir containing combine_fit.so> <cards dir> <mutant .root> [big card]"""
import sys, math, threading, time, json, os, signal
sys.path.insert(0, sys.argv[1])
import combine_fit as cf

CARDS, MUT = sys.argv[2], sys.argv[3]
BIG = sys.argv[4] if len(sys.argv) > 4 else None


def t(label, fn):
    try:
        r = fn()
        s = repr(r)
        print(f"[OK]   {label}: {s[:260]}")
        return r
    except BaseException as e:  # PanicException derives from BaseException
        print(f"[{type(e).__name__}] {label}: {str(e)[:260]}")


print("version", cf.__version__, "exports", sorted(x for x in dir(cf) if not x.startswith("_")))
m = t("Model.load(c1_count)", lambda: cf.Model.load(f"{CARDS}/c1_count.txt"))
t("fit()", lambda: m.fit().to_dict())
t("limits()", lambda: m.limits())
t("significance()", lambda: m.significance())
t("significance(expected=True)", lambda: m.significance(expected=True))
t("impacts()", lambda: m.impacts())
t("multidim_singles()", lambda: m.multidim_singles())
t("summary()", lambda: m.summary())
t("names/pois/bins", lambda: (m.names, m.pois, m.bins))
t("to_csv()", lambda: m.to_csv())
t("prune()", lambda: m.prune(min_lnn_effect=0.03))
s1 = t("Model.load(s1_shape)", lambda: cf.Model.load(f"{CARDS}/s1_shape.txt"))
t("s1 limits()", lambda: s1.limits())
print("---- bad input")
t("load(missing)", lambda: cf.Model.load("/nonexistent/card.txt"))
t("load(123)", lambda: cf.Model.load(123))
t("from_text(garbage)", lambda: cf.Model.from_text("imax 1\njmax 1\nkmax 0\nbin a\nobservation x\n"))
t("from_text('')", lambda: cf.Model.from_text(""))
t("fit(fixed={'nope': 1})", lambda: m.fit(fixed={"nope": 1.0}).to_dict()["params"])
t("fit(fixed={'r': nan})", lambda: m.fit(fixed={"r": float("nan")}).to_dict())
t("fit(fixed={'r': -5})", lambda: m.fit(fixed={"r": -5.0}).to_dict())
t("fit(fixed={'r': inf})", lambda: m.fit(fixed={"r": float("inf")}).to_dict())
t("fit(fixed={'r': 'a'})", lambda: m.fit(fixed={"r": "a"}))
t("limits(cl=nan)", lambda: m.limits(cl=float("nan")))
t("limits(cl=1.5)", lambda: m.limits(cl=1.5))
t("limits(cl=0)", lambda: m.limits(cl=0.0))
t("limits(rule='foo')", lambda: m.limits(rule="foo"))
t("significance(expect_signal=nan, expected=True)", lambda: m.significance(expected=True, expect_signal=float("nan")))
t("significance(signal_for_significance=nan)", lambda: m.significance(signal_for_significance=float("nan")))
t("impacts(poi='nope')", lambda: m.impacts(poi="nope"))
t("impacts(nuisances=['nope'])", lambda: m.impacts(nuisances=["nope"]))
t("impacts(r_min=nan)", lambda: m.impacts(r_min=float("nan")))
t("multidim_singles(pois=['nope'])", lambda: m.multidim_singles(pois=["nope"]))
t("prune(min_lnn_effect=nan)", lambda: m.prune(min_lnn_effect=float("nan")))
t("auto_rebin ok", lambda: cf.auto_rebin([0, 1, 2, 3], [5, 1, 4], [5, 1, 4], min_yield=3))
t("auto_rebin len mismatch", lambda: cf.auto_rebin([0, 1, 2], [5, 1, 4], [5, 1, 4]))
t("auto_rebin nan", lambda: cf.auto_rebin([0, 1, 2, 3], [5, float("nan"), 4], [5, 1, 4], min_yield=3))
t("auto_rebin min_bins=0", lambda: cf.auto_rebin([0, 1, 2, 3], [5, 1, 4], [5, 1, 4], min_bins=0))
t("auto_rebin empty", lambda: cf.auto_rebin([], [], []))
t("apply_rebin_map out-of-range", lambda: cf.apply_rebin_map([0, 1, 2, 3], [5, 1, 4], [5, 1, 4], [0, 7, 1]))
t("apply_rebin_map short map", lambda: cf.apply_rebin_map([0, 1, 2, 3], [5, 1, 4], [5, 1, 4], [0]))
t("apply_rebin_map decreasing", lambda: cf.apply_rebin_map([0, 1, 2, 3], [5, 1, 4], [5, 1, 4], [1, 0, 0]))
t("apply_rebin_map negative", lambda: cf.apply_rebin_map([0, 1, 2, 3], [5, 1, 4], [5, 1, 4], [-1, 0, 0]))
t("load_workspace(missing)", lambda: cf.load_workspace("/nonexistent.root"))
t("load_workspace(panic mutant)", lambda: cf.load_workspace(MUT))
t("load_workspace(datacard as ws)", lambda: cf.load_workspace(f"{CARDS}/c1_count.txt"))
print("---- workspace")
w = t("load_workspace(t2w_parametric_ws)", lambda: cf.load_workspace(sys.argv[5]) if len(sys.argv) > 5 else None)
if w:
    t("summarize", lambda: w.summarize()[:120])
    t("export_hs3_json", lambda: len(w.export_hs3_json()))
    t("parametric_fit", lambda: w.parametric_fit().to_dict()["params"])
    t("parametric_fit(fixed={'nope':1})", lambda: w.parametric_fit(fixed={"nope": 1.0}).to_dict()["params"])
    t("parametric_fit(pdf_name='nope')", lambda: w.parametric_fit(pdf_name="nope"))
    t("envelope_scan (no multipdf)", lambda: w.envelope_scan())
    t("bias_study(strategy='x')", lambda: w.bias_study(strategy="x"))

if BIG:
    print("---- GIL release / interrupt on", BIG)
    t0 = time.time(); big = cf.Model.load(BIG); print(f"load {time.time()-t0:.1f}s")
    ticks = [0]; done = threading.Event(); res = {}
    def work():
        t1 = time.process_time(); res["fit"] = big.fit(); res["cpu"] = time.process_time() - t1; done.set()
    th = threading.Thread(target=work); th.start(); w0 = time.time()
    while not done.is_set():
        ticks[0] += 1; time.sleep(0.01)
    th.join()
    print(f"main thread ticks while fit ran: {ticks[0]} over {time.time()-w0:.1f}s wall; fit converged={res['fit'].converged} nll={res['fit'].nll:.6f}")
    # interrupt: SIGINT to self after 1 s during a fit in the main thread
    threading.Timer(1.0, lambda: os.kill(os.getpid(), signal.SIGINT)).start()
    w1 = time.time()
    try:
        big.fit(); print(f"SIGINT during main-thread fit: no KeyboardInterrupt raised by the call ({time.time()-w1:.1f}s)")
    except KeyboardInterrupt:
        print(f"KeyboardInterrupt raised after {time.time()-w1:.1f}s (fit itself not interrupted early if this ~= fit time)")
