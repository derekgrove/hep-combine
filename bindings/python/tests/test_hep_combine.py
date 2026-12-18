"""End-to-end test suite for the native Rust/PyO3 ``hep_combine`` package.

Uses only the Python standard library (``unittest``, ``concurrent.futures``, ``json``,
``hashlib``, ``tempfile``) so CI can validate every built wheel with zero external packages.
"""

from __future__ import annotations

import concurrent.futures
import hashlib
import json
import os
import tempfile
import unittest

import hep_combine


CLEAN_CARD = """\
imax 2
jmax 1
kmax *
---
bin          sr1   sr2
observation  42    18
---
bin          sr1   sr1   sr2   sr2
process      sig   bkg   sig   bkg
process      0     1     0     1
rate         12.0  25.0  6.0   11.0
---
lumi         lnN   1.025     1.025     1.025     1.025
jes          lnN   0.95/1.06 0.96/1.05 0.94/1.07 0.97/1.04
bkg_norm     lnN   -         1.12      -         1.10
tiny_syst    lnN   1.001     1.001     1.001     1.001
syst group = lumi jes bkg_norm tiny_syst
"""

MULTIPDF_WS_TOML = """\
[workspace]
name = "hgg_py_test"
title = "Minimal Diphoton RooMultiPdf Test"

[[observable]]
name = "mgg"
min = 105.0
max = 160.0
bins = 13

[[parameter]]
name = "r"
initial = 1.0
bounds = [-2.0, 6.0]
poi = true

[[parameter]]
name = "mu_h"
initial = 125.0
bounds = [120.0, 130.0]
const = true

[[parameter]]
name = "sigma_h"
initial = 2.0
bounds = [0.5, 5.0]
const = true

[[parameter]]
name = "nsig_unit"
initial = 25.0
bounds = [0.0, 1000.0]
const = true

[[parameter]]
name = "nbkg"
initial = 400.0
bounds = [10.0, 5000.0]

[[parameter]]
name = "lam_exp"
initial = -0.03
bounds = [-0.2, -0.001]

[[parameter]]
name = "alpha_pow"
initial = -3.5
bounds = [-12.0, -0.1]

[[formula]]
name = "nsig"
expr = "r * nsig_unit"

[[category]]
name = "pdf_index"
states = ["exp", "pow"]
index = 0

[[pdf]]
name = "sig_gaus"
kind = "gaussian"
x = "mgg"
mean = "mu_h"
sigma = "sigma_h"

[[pdf]]
name = "bkg_exp"
kind = "exponential"
x = "mgg"
lambda = "lam_exp"

[[pdf]]
name = "bkg_pow"
kind = "power_law"
x = "mgg"
alpha = "alpha_pow"

[[pdf]]
name = "bkg_multipdf"
kind = "multi_pdf"
cat = "pdf_index"
pdfs = ["bkg_exp", "bkg_pow"]
correction = 0.5

[[pdf]]
name = "sig_ext"
kind = "extend"
pdf = "sig_gaus"
norm = "nsig"

[[pdf]]
name = "bkg_ext"
kind = "extend"
pdf = "bkg_multipdf"
norm = "nbkg"

[[pdf]]
name = "model_s"
kind = "add"
pdfs = ["sig_ext", "bkg_ext"]

[[data_hist]]
name = "data_obs"
observables = ["mgg"]
edges = [105.0, 110.0, 115.0, 120.0, 122.5, 125.0, 127.5, 130.0, 135.0, 140.0, 145.0, 150.0, 155.0, 160.0]
counts = [58.0, 49.0, 42.0, 21.0, 26.0, 29.0, 22.0, 27.0, 24.0, 20.0, 17.0, 14.0, 12.0]
"""

SIMPLE_WS_TOML = """\
[workspace]
name = "simple_py_test"

[[observable]]
name = "x"
min = 100.0
max = 160.0
bins = 12

[[parameter]]
name = "r"
initial = 1.0
bounds = [0.0, 10.0]
poi = true

[[parameter]]
name = "mu"
initial = 125.0
bounds = [120.0, 130.0]
const = true

[[parameter]]
name = "sigma"
initial = 2.0
bounds = [0.5, 5.0]
const = true

[[parameter]]
name = "lam"
initial = -0.03
bounds = [-0.2, -0.001]

[[parameter]]
name = "nsig_unit"
initial = 20.0
bounds = [0.0, 1000.0]
const = true

[[parameter]]
name = "nbkg"
initial = 200.0
bounds = [10.0, 2000.0]

[[formula]]
name = "nsig"
expr = "r * nsig_unit"

[[pdf]]
name = "sig_gaus"
kind = "gaussian"
x = "x"
mean = "mu"
sigma = "sigma"

[[pdf]]
name = "bkg_exp"
kind = "exponential"
x = "x"
lambda = "lam"

[[pdf]]
name = "sig_ext"
kind = "extend"
pdf = "sig_gaus"
norm = "nsig"

[[pdf]]
name = "bkg_ext"
kind = "extend"
pdf = "bkg_exp"
norm = "nbkg"

[[pdf]]
name = "model_s"
kind = "add"
pdfs = ["sig_ext", "bkg_ext"]

[[data_hist]]
name = "data_obs"
observables = ["x"]
edges = [100.0, 105.0, 110.0, 115.0, 120.0, 125.0, 130.0, 135.0, 140.0, 145.0, 150.0, 155.0, 160.0]
counts = [30.0, 26.0, 23.0, 20.0, 24.0, 26.0, 18.0, 15.0, 13.0, 11.0, 10.0, 9.0]
"""


class TestModuleMetadata(unittest.TestCase):
    def test_version_and_exports(self) -> None:
        self.assertIsInstance(hep_combine.__version__, str)
        self.assertRegex(hep_combine.__version__, r"^\d+\.\d+\.\d+")
        self.assertIs(hep_combine.PyModel, hep_combine.Model)
        self.assertIs(hep_combine.PyFitResult, hep_combine.FitResult)
        self.assertIs(hep_combine.PyWorkspace, hep_combine.Workspace)
        self.assertNotIn("PyModel", hep_combine.__all__)
        self.assertNotIn("PyFitResult", hep_combine.__all__)
        self.assertNotIn("PyWorkspace", hep_combine.__all__)
        self.assertIn("Model", hep_combine.__all__)
        self.assertIn("FitResult", hep_combine.__all__)
        self.assertIn("Workspace", hep_combine.__all__)
        self.assertIn("load_binned_hs3", hep_combine.__all__)
        self.assertIn("load_binned_hs3_json", hep_combine.__all__)
        self.assertEqual(hep_combine.Model.__module__, "hep_combine")
        self.assertEqual(hep_combine.FitResult.__module__, "hep_combine")
        self.assertEqual(hep_combine.Workspace.__module__, "hep_combine")


class TestBinnedModel(unittest.TestCase):
    def setUp(self) -> None:
        self.model = hep_combine.Model.from_text(CLEAN_CARD, name="clean.txt")

    def test_metadata_exports_and_html(self) -> None:
        self.assertEqual(self.model.pois, ["r"])
        self.assertEqual(self.model.bins, ["sr1", "sr2"])
        self.assertIn("r", self.model.names)
        self.assertIn("lumi", self.model.names)
        expected_sha = hashlib.sha256(CLEAN_CARD.encode("utf-8")).hexdigest()
        self.assertEqual(self.model.sha256, expected_sha)
        self.assertIn("clean.txt", self.model.summary())
        self.assertIn("2 bins", self.model.summary())
        self.assertIn("Model(", repr(self.model))

        csv_text = self.model.to_csv()
        self.assertIn("sr1", csv_text)
        records = json.loads(self.model.to_records_json())
        self.assertEqual(len(records), 4)

        html = self.model.datacard_html(title="Unit Test Card")
        self.assertIn("<!DOCTYPE html>", html)
        self.assertIn("Unit Test Card", html)

    def test_fit_limits_significance_impacts_scan_and_singles(self) -> None:
        fit = self.model.fit()
        self.assertTrue(fit.converged)
        self.assertGreaterEqual(fit.seconds, 0.0)
        self.assertEqual(len(fit.names), len(fit.values))
        self.assertEqual(len(fit.names), len(fit.errors))
        self.assertEqual(len(fit.covariance), len(fit.names))
        self.assertIn("FitResult(", repr(fit))
        self.assertIn("r", fit.table())
        self.assertIn("<!DOCTYPE html>", fit.covariance_html(title="Cov"))

        fit_dict = fit.to_dict()
        self.assertTrue(fit_dict["converged"])
        self.assertIn("provenance", fit_dict)
        by_name = {p["name"]: p for p in fit_dict["parameters"]}
        self.assertIn("r", by_name)
        self.assertGreater(by_name["r"]["value"], 0.5)

        b_only = self.model.fit(fixed={"r": 0.0})
        self.assertTrue(b_only.converged)
        self.assertNotIn("r", b_only.names)
        self.assertGreater(b_only.nll, fit.nll)

        lim = self.model.limits(cl=0.95, qtilde=True, rule="CLs", blind=False)
        self.assertGreater(lim["observed"], 0.0)
        self.assertIn("provenance", lim)
        exp = lim["expected"]
        self.assertLess(exp["minus_2sigma"], exp["minus_1sigma"])
        self.assertLess(exp["minus_1sigma"], exp["median"])
        self.assertLess(exp["median"], exp["plus_1sigma"])
        self.assertLess(exp["plus_1sigma"], exp["plus_2sigma"])

        lim_blind = self.model.limits(rule="Pmu", blind=True)
        self.assertIsNone(lim_blind["observed"])
        self.assertGreater(lim_blind["expected"]["median"], 0.0)

        sig_obs = self.model.significance()
        self.assertGreater(sig_obs["significance"], 1.5)
        self.assertGreater(sig_obs["q0"], 0.0)
        self.assertLess(sig_obs["pvalue"], 0.1)
        self.assertIn("provenance", sig_obs)

        sig_exp = self.model.significance(expected=True, expect_signal=1.0, uncapped=True)
        self.assertGreater(sig_exp["significance"], 1.0)

        diag = self.model.diagnostics(do95=True)
        self.assertTrue(diag["fit_b"]["converged"])
        self.assertIsNotNone(diag["fit_s"])
        self.assertIn("provenance", diag)

        imp = self.model.impacts()
        self.assertEqual(imp["poi"], "r")
        self.assertEqual(len(imp["poi_fit"]), 3)
        self.assertGreaterEqual(len(imp["params"]), 3)
        self.assertIn("provenance", imp)

        scan = self.model.profile_scan(points=9, r_min=0.0, r_max=3.0)
        self.assertEqual(scan["poi"], "r")
        self.assertEqual(len(scan["points"]), 9)
        self.assertIn("provenance", scan)

        gof = self.model.goodness_of_fit(algorithm="saturated", toys=8, seed=7)
        self.assertEqual(gof["n_toys"], 8)
        self.assertIn("provenance", gof)

        hyb = self.model.hybrid_limits(toys_per_point=20, seed=42, max_iters=10)
        self.assertIn("observed", hyb)
        self.assertIn("provenance", hyb)

        pyhf_doc = json.loads(self.model.export_pyhf())
        self.assertEqual(pyhf_doc["version"], "1.0.0")

        singles = self.model.multidim_singles(do_95=True)
        self.assertTrue(singles["converged"])
        self.assertEqual(len(singles["intervals"]), 1)
        self.assertIsNotNone(singles["intervals"][0]["interval_95"])
        self.assertIn("provenance", singles)

    def test_prune(self) -> None:
        pruned, summary = self.model.prune(min_lnn_effect=0.005)
        self.assertNotIn("tiny_syst", pruned.names)
        self.assertIn("lumi", pruned.names)
        self.assertIsInstance(summary, str)
        self.assertIsNotNone(pruned.sha256)
        self.assertNotEqual(pruned.sha256, self.model.sha256)

    def test_gil_released_parallel_fits(self) -> None:
        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
            results = list(pool.map(lambda _: self.model.fit().nll, range(8)))
        self.assertEqual(len(results), 8)
        for val in results:
            self.assertAlmostEqual(val, results[0], places=12)

    def test_error_mapping(self) -> None:
        with self.assertRaises(OSError):
            hep_combine.Model.load("/nonexistent/path/to/card.txt")
        with self.assertRaises(ValueError):
            self.model.fit(fixed={"does_not_exist": 1.0})
        with self.assertRaises(ValueError):
            self.model.fit(fixed={"r": float("nan")})
        with self.assertRaises(ValueError):
            self.model.limits(rule="invalid_rule")
        # Keyword-only optional arguments reject positional calls (`REV-43`).
        with self.assertRaises(TypeError):
            self.model.limits(0.95)  # type: ignore[misc]
        with self.assertRaises(TypeError):
            self.model.significance(True)  # type: ignore[misc]
        with self.assertRaises(TypeError):
            self.model.datacard_html("Positional Title")  # type: ignore[misc]
        # Nuisance names containing error keywords must NEVER misclassify (`REV-41`).
        for bad_name in ("lumi", "unsupported", "nan", "rooworkspace"):
            dup_card = (
                "imax 1\njmax 1\nkmax 2\n---\n"
                "bin sr\nobservation 10\n---\n"
                "bin sr sr\nprocess sig bkg\nprocess 0 1\nrate 5 10\n---\n"
                f"{bad_name} lnN 1.1 1.1\n"
                f"{bad_name} lnN 1.2 1.2\n"
            )
            with self.assertRaises(ValueError, msg=f"bad_name={bad_name}"):
                hep_combine.Model.from_text(dup_card, name=f"dup_{bad_name}.txt")
        # Invalid HybridNew search range must raise ValueError, not RuntimeError (`REV-41`).
        with self.assertRaises(ValueError):
            self.model.hybrid_limits(r_min=9.0, r_max=1.0, toys_per_point=4)
        # pyhf refusal (gmN) must raise NotImplementedError (`REV-41`).
        gmn_card = (
            "imax 1\njmax 1\nkmax 1\n---\n"
            "bin sr\nobservation 12\n---\n"
            "bin sr sr\nprocess sig bkg\nprocess 0 1\nrate 4 10\n---\n"
            "mc_stat gmN 10 - 1.0\n"
        )
        gmn_model = hep_combine.Model.from_text(gmn_card, name="gmn.txt")
        with self.assertRaises(NotImplementedError):
            gmn_model.export_pyhf()

    def test_wave5_methods(self) -> None:
        pts = [
            {"label": "m300", "signal_rates": [12.0, 6.0]},
            {"label": "m400", "signal_rates": [8.0, 4.0]},
        ]
        sg = self.model.signal_grid(pts, blind=True, parallel=False)
        self.assertEqual(sg["n_points"], 2)
        self.assertEqual(len(sg["points"]), 2)
        self.assertIn("provenance", sg)

        z_grad = self.model.expected_significance_gradient(expect_signal=1.0)
        self.assertIn("z0", z_grad)
        self.assertIn("d_z0_d_signal_bin", z_grad)
        self.assertIn("d_z0_d_background_bin", z_grad)
        self.assertEqual(len(z_grad["d_z0_d_signal_bin"]), 2)

        poi_grad = self.model.fit_poi_gradient(poi_name="r")
        self.assertEqual(poi_grad["poi_name"], "r")
        self.assertIn("d_poi_d_n_obs", poi_grad)
        self.assertIn("d_poi_d_rate", poi_grad)
        self.assertEqual(len(poi_grad["d_poi_d_n_obs"]), 2)

        av = self.model.asymptotic_validity(toy_check_count=None, always_run_toy_check=False, seed=42)
        self.assertIn("regime", av)
        self.assertIn("score", av)
        self.assertIn("sensitive_bin_min_expected_b", av)


class TestApiFacadeAndProvenance(unittest.TestCase):
    def test_disk_card_api_helpers(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            card_path = os.path.join(tmp, "card.txt")
            with open(card_path, "w", encoding="utf-8") as fh:
                fh.write(CLEAN_CARD)

            sha = hep_combine.provenance_sha256(card_path)
            self.assertEqual(sha, hashlib.sha256(CLEAN_CARD.encode("utf-8")).hexdigest())

            loaded = hep_combine.Model.load(card_path, mass="125")
            self.assertEqual(loaded.sha256, sha)

            fit_res = hep_combine.api_fit(card_path, mass="125")
            self.assertTrue(fit_res["converged"])
            self.assertEqual(fit_res["provenance"]["input_sha256"], sha)
            self.assertEqual(fit_res["provenance"]["crate_version"], hep_combine.__version__)

            lim_res = hep_combine.api_limits(card_path, mass="125", blind=True)
            self.assertIsNone(lim_res["observed"])
            self.assertGreater(lim_res["expected"]["median"], 0.0)
            self.assertEqual(lim_res["provenance"]["input_sha256"], sha)

            sig_res = hep_combine.api_significance(card_path, mass="125", expected=True)
            self.assertGreater(sig_res["significance"], 1.0)
            self.assertEqual(sig_res["provenance"]["input_sha256"], sha)

            pts = [{"label": "m300", "signal_rates": [12.0, 6.0]}]
            sg_res = hep_combine.signal_grid(card_path, pts, mass="125", blind=True)
            self.assertEqual(sg_res["n_points"], 1)
            self.assertEqual(sg_res["provenance"]["input_sha256"], sha)

            grad_res = hep_combine.expected_significance_gradient(
                card_path, expect_signal=1.0, mass="125"
            )
            self.assertIn("z0", grad_res)
            self.assertIn("d_z0_d_signal_bin", grad_res)

            av_res = hep_combine.asymptotic_validity(card_path, seed=7, mass="125")
            self.assertIn("regime", av_res)
            self.assertIn("score", av_res)


class TestWorkspacesAndAutoRebin(unittest.TestCase):
    def test_multipdf_workspace_workflows(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ws_path = os.path.join(tmp, "hgg_multipdf.toml")
            with open(ws_path, "w", encoding="utf-8") as fh:
                fh.write(MULTIPDF_WS_TOML)

            ws = hep_combine.load_workspace(ws_path)
            self.assertIn("Workspace(", repr(ws))
            self.assertIn("hgg_py_test", ws.summarize())
            self.assertEqual(
                ws.sha256, hashlib.sha256(MULTIPDF_WS_TOML.encode("utf-8")).hexdigest()
            )
            self.assertTrue(ws.has_multipdf)

            hs3 = json.loads(ws.export_hs3_json())
            self.assertIn("metadata", hs3)

            fit = ws.parametric_fit(r_min=-1.5, r_max=5.0)
            self.assertTrue(fit.converged)
            self.assertEqual(fit.provenance["input_sha256"], ws.sha256)

            ws_lim = ws.limits(blind=True)
            self.assertIsNone(ws_lim["observed"])
            self.assertGreater(ws_lim["expected"]["median"], 0.0)

            ws_sig = ws.significance()
            self.assertIn("provenance", ws_sig)

            ws_scan = ws.profile_scan(points=7, r_min=-1.0, r_max=4.0)
            self.assertEqual(len(ws_scan["points"]), 7)
            self.assertEqual(ws_scan["provenance"]["extra"]["discrete_profiling"], "envelope")

            env = ws.envelope_scan(n_points=7, min_val=-1.0, max_val=4.0, strategy="bnb")
            self.assertEqual(env["poi"], "r")
            self.assertEqual(len(env["points"]), 7)
            self.assertIsNotNone(env["interval_68"])
            self.assertEqual(env["provenance"]["input_sha256"], ws.sha256)

            bias = ws.bias_study(n_toys=4, injected_signals=[0.0], fit_fixed_combos=False, seed=7)
            self.assertEqual(bias["poi"], "r")
            self.assertIn(bias["overall_verdict"], ("pass", "inconclusive", "fail"))
            self.assertGreaterEqual(len(bias["cells"]), 2)
            for cell in bias["cells"]:
                self.assertIn(cell["verdict"], ("pass", "inconclusive", "fail"))
                self.assertIn("n_at_poi_bound", cell)
                self.assertIn("n_no_crossing", cell)
            self.assertIsInstance(bias["summary_table"], str)
            self.assertIn("provenance", bias)

    def test_non_multipdf_envelope_raises_not_implemented(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ws_path = os.path.join(tmp, "simple.toml")
            with open(ws_path, "w", encoding="utf-8") as fh:
                fh.write(SIMPLE_WS_TOML)

            ws = hep_combine.Workspace.load_workspace(ws_path)
            fit = ws.parametric_fit()
            self.assertTrue(fit.converged)

            with self.assertRaises(NotImplementedError):
                ws.envelope_scan(n_points=5)

            hs3_portable = json.loads(ws.export_hs3_json(profile="portable_exact"))
            self.assertEqual(hs3_portable["metadata"]["hs3_version"], "0.2")

    def test_v21_hs3_interop_and_kink_diagnostics(self) -> None:
        # 1. Binned portable exact HS3 v0.2 export, warnings, and file/string round-trip
        model = hep_combine.Model.from_text(CLEAN_CARD, name="clean.txt")
        fit_ref = model.fit()
        self.assertEqual(fit_ref.hessian_method, "FdStraddle")
        self.assertEqual(fit_ref.hessian_method, fit_ref.to_dict()["hessian_method"])
        self.assertIsInstance(fit_ref.kink_sites, list)

        hs3_json, warnings = model.export_hs3_with_warnings(
            name="clean_hs3", profile="portable_exact"
        )
        self.assertIsInstance(warnings, list)
        doc = json.loads(hs3_json)
        self.assertEqual(doc["metadata"]["hs3_version"], "0.2")
        self.assertIn("hep_combine", doc.get("misc", {}))
        self.assertEqual(hs3_json, model.export_hs3(name="clean_hs3"))

        # Compact-approx and legacy-inline profiles also succeed; unknown profile raises ValueError
        compact_json, compact_warn = model.export_hs3_with_warnings(profile="compact_approx")
        self.assertEqual(json.loads(compact_json)["metadata"]["hs3_version"], "0.2")
        self.assertIsInstance(compact_warn, list)
        legacy_json = model.export_hs3(profile="legacy_inline")
        self.assertEqual(json.loads(legacy_json)["metadata"]["hs3_version"], "0.2")
        with self.assertRaises(ValueError):
            model.export_hs3(profile="nonexistent_profile")

        # Round-trip via from_hs3_json, load_binned_hs3_json, Model.load_hs3, and load_binned_hs3
        rt_mem = hep_combine.Model.from_hs3_json(hs3_json)
        rt_fn = hep_combine.load_binned_hs3_json(hs3_json)
        self.assertAlmostEqual(rt_mem.fit().nll, fit_ref.nll, places=9)
        self.assertAlmostEqual(rt_fn.fit().nll, fit_ref.nll, places=9)

        with tempfile.TemporaryDirectory() as tmp:
            hs3_path = os.path.join(tmp, "clean.hs3.json")
            with open(hs3_path, "w", encoding="utf-8") as fh:
                fh.write(hs3_json)
            rt_disk = hep_combine.load_binned_hs3(hs3_path)
            rt_cls = hep_combine.Model.load_hs3(hs3_path)
            self.assertAlmostEqual(rt_disk.fit().nll, fit_ref.nll, places=9)
            self.assertAlmostEqual(rt_cls.fit().nll, fit_ref.nll, places=9)

        # Workspace portable profile rejects RooMultiPdf with NotImplementedError
        with tempfile.TemporaryDirectory() as tmp:
            ws_path = os.path.join(tmp, "multipdf.toml")
            with open(ws_path, "w", encoding="utf-8") as fh:
                fh.write(MULTIPDF_WS_TOML)
            ws = hep_combine.load_workspace(ws_path)
            with self.assertRaises(NotImplementedError):
                ws.export_hs3_json(profile="portable_exact")
            self.assertIn("metadata", json.loads(ws.export_hs3_json(profile="legacy_inline")))

        # 2. Bifurcated-constraint kink reproducer (`alpha param 0.0 -0.5/+1.5`)
        asym_card = (
            "imax 1\njmax 1\nkmax *\n---\n"
            "bin b1\nobservation 100\n---\n"
            "bin b1 b1\nprocess sig bkg\nprocess 0 1\nrate 10 90\n---\n"
            "lumi lnN 1.02 1.02\n"
            "alpha param 0.0 -0.5/+1.5\n"
            "bkgscale rateParam b1 bkg (1+0.05*@0) alpha\n"
        )
        km = hep_combine.Model.from_text(asym_card, name="asym_param.txt")
        kf = km.fit()
        self.assertTrue(kf.converged)
        self.assertEqual(kf.hessian_method, "FdStraddle")
        i_alpha = kf.names.index("alpha")
        self.assertAlmostEqual(kf.values[i_alpha], 0.0, places=6)
        self.assertAlmostEqual(kf.errors[i_alpha], 0.6708, places=3)
        self.assertTrue(
            any(s["kind"] == "BifurcatedConstraint" and s["name"] == "alpha" for s in kf.kink_sites),
            f"Expected BifurcatedConstraint in kink_sites, got {kf.kink_sites}",
        )
        self.assertTrue(
            any("kink" in w and "alpha" in w for w in kf.warnings),
            f"Expected kink warning in fit.warnings, got {kf.warnings}",
        )

        # Direct Model.kink_report accepts None, dict mapping, or full sequence
        sites_default = km.kink_report(tol=1e-5)
        sites_map = km.kink_report(dict(zip(kf.names, kf.values)), tol=1e-5)
        sites_away = km.kink_report({"alpha": 0.25}, tol=1e-5)
        self.assertTrue(any(s["kind"] == "BifurcatedConstraint" for s in sites_default))
        self.assertTrue(any(s["kind"] == "BifurcatedConstraint" for s in sites_map))
        self.assertFalse(any(s["kind"] == "BifurcatedConstraint" for s in sites_away))
        with self.assertRaises(ValueError):
            km.kink_report({"nonexistent_param": 0.0})
        with self.assertRaises(ValueError):
            km.kink_report(tol=-1.0)

    def test_auto_rebin_and_apply_map(self) -> None:
        edges = [0.0, 10.0, 20.0, 30.0, 40.0, 50.0]
        bkg = [50.0, 40.0, 20.0, 4.0, 1.0]
        bkg_w2 = [50.0, 40.0, 20.0, 4.0, 1.0]

        res = hep_combine.auto_rebin(edges, bkg, bkg_w2, min_yield=5.0, max_rel_err=0.25)
        self.assertLess(res["n_bins"], len(bkg))
        self.assertAlmostEqual(sum(res["counts"]), sum(bkg), places=12)

        sig = [2.0, 3.0, 5.0, 6.0, 4.0]
        sig_w2 = [0.4, 0.6, 1.0, 1.2, 0.8]
        sig_res = hep_combine.apply_rebin_map(edges, sig, sig_w2, res["merge_map"])
        self.assertEqual(sig_res["n_bins"], res["n_bins"])
        self.assertAlmostEqual(sum(sig_res["counts"]), sum(sig), places=12)


if __name__ == "__main__":
    unittest.main()
