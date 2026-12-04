"""Write adversarial pyhf / HS3 / patch JSON inputs for the T5 front-door test.  usage: python mk_json_adv.py <outdir>"""
import json, sys, os
out = sys.argv[1]; os.makedirs(out, exist_ok=True)
base = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "pyhf", "p1_plain.json")))
def w(name, obj=None, text=None):
    with open(os.path.join(out, name), "w") as f:
        f.write(text if text is not None else json.dumps(obj))
def mod(fn):
    d = json.loads(json.dumps(base)); fn(d); return d
# deep nesting (serde_json default recursion limit 128)
w("deep_nest.json", text='{"channels":' + "[" * 100000 + "]" * 100000 + "}")
# huge declared/real arrays: 1e7-bin sample
N = 10_000_000
w("big_1e7.json", text=json.dumps({"channels":[{"name":"c","samples":[{"name":"b","data":[1.0]*N,"modifiers":[{"name":"mu","type":"normfactor","data":None}]}]}],
   "observations":[{"name":"c","data":[1.0]*N}],"measurements":[{"name":"m","config":{"poi":"mu","parameters":[]}}],"version":"1.0.0"}))
def setdata(v):
    def f(d): d["channels"][0]["samples"][1]["data"][0] = v
    return f
w("nan_yield.json", text=json.dumps(mod(setdata(float("nan")))).replace("NaN", "NaN"))
w("inf_yield.json", text=json.dumps(mod(setdata(float("inf")))))
w("neg_yield.json", mod(setdata(-5.0)))
w("huge_yield.json", mod(setdata(1e308)))
w("neg_obs.json", mod(lambda d: d["observations"][0]["data"].__setitem__(0, -3)))
w("frac_obs.json", mod(lambda d: d["observations"][0]["data"].__setitem__(0, 2.5)))
w("dup_channel.json", mod(lambda d: d["channels"].append(json.loads(json.dumps(d["channels"][0])))))
w("dup_sample.json", mod(lambda d: d["channels"][0]["samples"].append(json.loads(json.dumps(d["channels"][0]["samples"][1])))))
w("dup_obs.json", mod(lambda d: d["observations"].append({"name":"SR","data":[1,1,1]})))
w("type_conf_data_str.json", mod(lambda d: d["channels"][0]["samples"][1].__setitem__("data", "20,12,6")))
w("type_conf_mod_obj.json", mod(lambda d: d["channels"][0]["samples"][1].__setitem__("modifiers", {"a": 1})))
w("type_conf_poi_num.json", mod(lambda d: d["measurements"][0]["config"].__setitem__("poi", 3)))
w("normsys_neg.json", mod(lambda d: d["channels"][0]["samples"][1]["modifiers"][0]["data"].__setitem__("lo", -1.0)))
w("histosys_neg.json", mod(lambda d: d["channels"][0]["samples"][1]["modifiers"][1]["data"].__setitem__("lo_data", [-30.0, 1.0, 1.0])))
w("bounds_inverted.json", mod(lambda d: d["measurements"][0]["config"]["parameters"][0].__setitem__("bounds", [[5, 1]])))
w("poi_missing_in_model.json", mod(lambda d: d["measurements"][0]["config"].__setitem__("poi", "nonexistent")))
w("unknown_param_cfg.json", mod(lambda d: d["measurements"][0]["config"]["parameters"].append({"name":"ghost","inits":[3.0],"fixed":True})))
w("two_measurements.json", mod(lambda d: d["measurements"].insert(0, {"name":"other","config":{"poi":"kb","parameters":[]}})))
w("bad_name.json", mod(lambda d: d["channels"][0]["samples"][1]["modifiers"][0].__setitem__("name", "je s/(1)*@0")))
# patches
w("patch_outside.json", [{"op":"add","path":"/channels/7/samples/-","value":{}}])
w("patch_replace_root.json", [{"op":"replace","path":"","value":{"x":1}}])
w("patch_remove_obs.json", [{"op":"remove","path":"/observations"}])
w("patch_badptr.json", [{"op":"add","path":"channels/0","value":{}}])
w("patch_test_op.json", [{"op":"test","path":"/version","value":"0.0.0"}, {"op":"remove","path":"/channels/1"}])
w("patch_huge_index.json", [{"op":"add","path":"/channels/0/samples/99999999999999999999","value":{}}])
w("patch_move.json", [{"op":"move","from":"/channels/0","path":"/channels/0/samples/0"}])
w("patchset_noname.json", {"metadata":{}, "patches":[{"metadata":{"name":"a"},"patch":[{"op":"remove","path":"/channels/1"}]},
                                                      {"metadata":{"name":"b"},"patch":[]}], "version":"1.0.0"})
