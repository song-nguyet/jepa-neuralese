"""Tests runnable with `python3 -m unittest discover -s tests` (no pytest needed)."""
import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from jepa_neuralese import claim_checks, load_telemetry, task_metrics  # noqa: E402


class TestTelemetry(unittest.TestCase):
    def setUp(self):
        self.d = load_telemetry(ROOT / "artifacts" / "telemetry.json")

    def test_docs_use_portable_paths(self):
        paths = list((ROOT / "docs").rglob("*.md")) + [ROOT / "README.md", ROOT / "REPRO.md"]
        for path in paths:
            self.assertNotIn(
                "/data/user/",
                path.read_text(encoding="utf-8"),
                f"absolute workspace path leaked in {path.relative_to(ROOT)}",
            )

    def test_schema(self):
        self.assertEqual(self.d["schema_version"], "29.0.0")
        self.assertEqual(set(self.d["tasks"]), {"T1", "T2", "T3", "T4", "T4b", "T5", "T6", "T7", "T8", "T9", "T10", "T11", "T12", "T13", "T14", "T15", "T16", "T17", "T18", "T19", "T20", "T21", "T22", "T23", "T24", "T25", "T26", "T27", "T28", "T29", "T30", "T31", "T32", "T33", "T34", "T35", "T36", "T37", "T38"})

    def test_all_finite(self):
        for name, task in self.d["tasks"].items():
            for k, v in task["metrics"].items():
                self.assertTrue(-1e12 < v < 1e12, f"{name}.{k}={v}")

    def test_claims(self):
        checks = claim_checks(ROOT / "artifacts" / "telemetry.json")
        self.assertTrue(all(checks.values()), checks)
        self.assertGreater(task_metrics("T2", ROOT / "artifacts" / "telemetry.json")["linear_probe_mean"], 0.25)

    @staticmethod
    def _has_number(text, value, tol=0.01):
        import re
        return any(abs(float(x) - value) <= tol for x in re.findall(r"-?\d+\.\d+", text))

    def test_claims_ledger_numbers_match(self):
        text = (ROOT / "CLAIMS.md").read_text(encoding="utf-8")
        t = load_telemetry(ROOT / "artifacts" / "telemetry.json")["tasks"]
        self.assertTrue(self._has_number(text, t["T3"]["metrics"]["future_latent_mse_mean"]))
        self.assertTrue(self._has_number(text, t["T1"]["metrics"]["vit_probe_mean"]))
        self.assertTrue(self._has_number(text, t["T2"]["metrics"]["effective_rank_mean"]))
        for stale in ["6.873", "0.488", "5.16", "0.885 / 0.885 / 0.885", "0.787"]:
            self.assertNotIn(stale, text, f"stale number {stale} still in CLAIMS.md")

    def test_paper_tables_match_telemetry(self):
        tables = (ROOT / "paper" / "tables.tex").read_text(encoding="utf-8")
        def fmt(v):
            a = abs(v)
            if a == 0: return "0.0000"
            if a < 1e-3 or a >= 1e5: return f"{v:.2e}"
            return f"{v:.4f}"
        for name, task in load_telemetry(ROOT / "artifacts" / "telemetry.json")["tasks"].items():
            self.assertIn(f"\\label{{tab:{name.lower()}}}", tables)
            for key, value in task["metrics"].items():
                self.assertIn(f"{key.replace('_', chr(92) + '_')} &", tables, f"missing {name}.{key}")
                self.assertIn(fmt(value), tables, f"stale value {name}.{key}")

    def test_negative_results_numbers_match(self):
        text = (ROOT / "NEGATIVE_RESULTS.md").read_text(encoding="utf-8")
        t = load_telemetry(ROOT / "artifacts" / "telemetry.json")["tasks"]
        self.assertTrue(self._has_number(text, t["T4b"]["metrics"]["lowrho_angle_mean"], 0.02))
        self.assertTrue(self._has_number(text, t["T1"]["metrics"]["vit_probe_mean"]))
        self.assertTrue(self._has_number(text, t["T6"]["metrics"]["spectral_gap_mean"]))

    def test_version_metadata_consistent(self):
        import re
        root = ROOT
        py = re.search(r'^version = "([^"]+)"', (root / "pyproject.toml").read_text(), re.M).group(1)
        init = re.search(r'__version__ = "([^"]+)"', (root / "src" / "jepa_neuralese" / "__init__.py").read_text()).group(1)
        cff = re.search(r'^version: ([^\n]+)', (root / "CITATION.cff").read_text(), re.M).group(1).strip()
        codemeta = json.loads((root / "codemeta.json").read_text())["version"]
        repro = re.search(r'^# REPRO — jepa-neuralese v([^\n]+)', (root / "REPRO.md").read_text(), re.M).group(1).strip()
        crates = {
            re.search(r'^version = "([^"]+)"', (root / "crates" / c / "Cargo.toml").read_text(), re.M).group(1)
            for c in ["jepa-core", "jepa-world", "jepa-bench", "jepa-cli"]
        }
        self.assertEqual({py, init, cff, codemeta, repro} | crates, {"30.0.0"})

    def test_t4b_metadata_matches_eb_config(self):
        meta = self.d["tasks"]["T4b"]["metadata"]
        self.assertEqual(meta["z_inference"], "16 GD steps on E(s_x,s_y,z)")

    def test_evidence_date_consistent(self):
        root = ROOT
        for rel in ["README.md", "CLAIMS.md", "NEGATIVE_RESULTS.md"]:
            text = (root / rel).read_text(encoding="utf-8")
            self.assertIn("2026-12-21", text, f"{rel} should use the unified evidence date 2026-12-21")
            self.assertNotIn("2026-12-19", text, f"{rel} still has the stale 2026-12-19 date")

    def test_json_metadata_clean_and_current(self):
        import json
        root = ROOT
        # codemeta: valid JSON, no duplicate keys from manual conflict resolution.
        raw = (root / "codemeta.json").read_text(encoding="utf-8")
        self.assertEqual(raw.count('"version"'), 1, "duplicate version key in codemeta.json")
        self.assertEqual(raw.count('"description"'), 1, "duplicate description key in codemeta.json")
        cm = json.loads(raw)
        self.assertEqual(cm["version"], "30.0.0")
        self.assertEqual(cm.get("dateModified"), "2027-01-02")
        self.assertNotIn("1.0 oracle at 192x10", cm["description"])
        # zenodo: version and description must track the release.
        z = json.loads((root / ".zenodo.json").read_text(encoding="utf-8"))
        self.assertEqual(z["version"], "30.0.0")
        self.assertIn("reproduction kit", z["description"])
        self.assertIn("Dockerfile.repro", z["description"])
        self.assertNotIn("1.0 oracle at 192x10", z["description"])

    def test_docs_telemetry_matches_artifacts(self):
        def canonical(d):
            return {
                "schema_version": d["schema_version"],
                "tasks": {
                    name: {"metrics": t["metrics"], "metadata": t.get("metadata", {})}
                    for name, t in d["tasks"].items()
                },
            }
        import math
        artifacts = canonical(load_telemetry(ROOT / "artifacts" / "telemetry.json"))
        docs = canonical(load_telemetry(ROOT / "docs" / "telemetry.json"))

        def check(a, b, path=""):
            if isinstance(a, dict) and isinstance(b, dict):
                self.assertEqual(set(a), set(b), f"key mismatch at {path}")
                for k in a:
                    check(a[k], b[k], f"{path}/{k}")
            elif isinstance(a, list) and isinstance(b, list):
                self.assertEqual(len(a), len(b), f"length mismatch at {path}")
                for i, (x, y) in enumerate(zip(a, b)):
                    check(x, y, f"{path}[{i}]")
            elif isinstance(a, (int, float)) and not isinstance(a, bool) and isinstance(b, (int, float)) and not isinstance(b, bool):
                self.assertTrue(
                    math.isclose(float(a), float(b), rel_tol=2e-3, abs_tol=1e-3),
                    f"value drift at {path}: docs={a!r} artifacts={b!r}",
                )
            else:
                self.assertEqual(a, b, f"value drift at {path}")

        check(docs, artifacts)

    def test_cli_verify_uses_given_path_for_claims(self):
        import os
        import subprocess
        import tempfile
        d = load_telemetry(ROOT / "artifacts" / "telemetry.json")
        d["schema_version"] = "29.0.0"
        d["tasks"]["T2"]["metrics"]["linear_probe_mean"] = 0.0
        with tempfile.TemporaryDirectory() as tmp:
            bad = Path(tmp) / "bad_telemetry.json"
            bad.write_text(json.dumps(d), encoding="utf-8")
            env = dict(os.environ, PYTHONPATH=str(ROOT / "src"))
            proc = subprocess.run(
                [sys.executable, "-m", "jepa_neuralese.cli", "verify", str(bad)],
                capture_output=True, text=True, env=env,
            )
        self.assertEqual(proc.returncode, 2, proc.stdout + proc.stderr)
        self.assertIn("FAILED", proc.stdout)

    def test_studio_static(self):
        import re
        html = (ROOT / "docs" / "index.html").read_text(encoding="utf-8")
        tabs = set(re.findall(r'data-v="([^"]+)"', html))
        self.assertEqual(tabs, {"mask", "train", "spectrum", "planner", "video", "claims", "curve"})
        for tab in tabs:
            self.assertIn(f'id="v-{tab}"', html)
        self.assertIn("studio_data.json", html)
        self.assertNotIn("cdn.", html.lower())
        self.assertNotIn("https://", html.lower())
        self.assertNotIn("http://", html.lower())
        wasm = ROOT / "docs" / "jepa_studio.wasm"
        self.assertGreater(wasm.stat().st_size, 1000)

    def test_studio_data_deterministic(self):
        import hashlib
        import subprocess
        import tempfile
        script = ROOT / "scripts" / "generate_studio_data.py"
        loader = (
            "import importlib.util, pathlib, sys; "
            "spec = importlib.util.spec_from_file_location('gen', sys.argv[1]); "
            "mod = importlib.util.module_from_spec(spec); "
            "spec.loader.exec_module(mod); "
            "mod.OUT = pathlib.Path(sys.argv[2]); "
            "mod.main()"
        )
        with tempfile.TemporaryDirectory() as tmp:
            shas = []
            for i in range(2):
                out = Path(tmp) / f"studio_data_{i}.json"
                subprocess.run(
                    [sys.executable, "-c", loader, str(script), str(out)],
                    check=True, capture_output=True, text=True,
                )
                shas.append(hashlib.sha256(out.read_bytes()).hexdigest())
        self.assertEqual(shas[0], shas[1], "generate_studio_data.py is not deterministic")

    def test_studio_data_keys_and_values(self):
        import hashlib
        d = json.loads((ROOT / "docs" / "studio_data.json").read_text(encoding="utf-8"))
        required = {
            "schema_version", "source_schema_version", "telemetry_sha256", "seeds", "task_ids",
            "evidence_status", "claim_ledger_checks",
            "SJ-1", "SJ-1b", "SJ-2", "SJ-3", "SJ-4", "SJ-5", "SJ-6",
            "sj4_bootstrap_ci", "sj6_gate", "sj7_gate", "sj8_gate", "sj9_gate", "sj10_gate", "t31", "t32", "t33", "t34", "t35", "t36", "t37", "t38", "sj1b_cca", "metric_isolation", "true_evaluation",
            "budget_ablation", "planning_curve", "tasks",
        }
        self.assertTrue(required <= set(d), f"missing keys: {sorted(required - set(d))}")
        raw = json.loads((ROOT / "artifacts" / "telemetry.json").read_text(encoding="utf-8"))
        self.assertEqual(d["source_schema_version"], raw["schema_version"])
        self.assertEqual(d["task_ids"], list(raw["tasks"]))
        self.assertEqual(d["seeds"], list(range(100)))
        canonical = json.dumps({k: v["metrics"] for k, v in raw["tasks"].items()},
                               sort_keys=True, separators=(",", ":"), ensure_ascii=False)
        self.assertEqual(d["telemetry_sha256"], hashlib.sha256(canonical.encode("utf-8")).hexdigest())
        self.assertEqual(len(d["claim_ledger_checks"]), 11)
        self.assertTrue(all(d["claim_ledger_checks"].values()))
        self.assertEqual(d["SJ-4"]["verdict"], "refuted")
        self.assertEqual(d["SJ-1"]["verdict"], d["SJ-2"]["verdict"])
        self.assertEqual(d["SJ-3"]["verdict"], "verified")
        ci = d["sj4_bootstrap_ci"]
        self.assertTrue(ci["null_in_ci"])
        self.assertEqual(ci["n_bootstrap_resamples"], 2000)
        self.assertLess(ci["beat_null_fraction"], ci["beat_null_threshold"])
        curve = d["planning_curve"]
        self.assertEqual([p["budget"] for p in curve["points"]], ["24×3", "96×6", "192×10"])
        self.assertEqual([p["open"] for p in curve["points"]], [0.41, 0.39, 0.38])
        self.assertEqual([p["mpc"] for p in curve["points"]], [0.52, 0.54, 0.55])
        self.assertEqual(curve["oracle_success_mean"], 1.0)


    def test_sj6_telemetry_studio_and_wasm(self):
        raw = load_telemetry(ROOT / "artifacts" / "telemetry.json")["tasks"]
        self.assertIn("T31", raw)
        self.assertIn("T32", raw)
        t31, t32 = raw["T31"]["metrics"], raw["T32"]["metrics"]
        for key in ["sj6_gate_pass", "sj6_best_delta_Hle8", "td_bellman_residual", "n_seeds"]:
            self.assertIn(key, t31)
        for key in ["L2_success_mean", "SpectralRho_success_mean", "TD_success_mean", "Oracle_success_mean",
                    "TD_minus_L2", "TD_welch_p", "TD_ci_nonoverlap", "td_bellman_residual", "sj6_gate_pass"]:
            self.assertIn(key, t32)
        # Honest pre-registered gate: TD helps on T32 but does not meet all three criteria.
        self.assertGreater(t32["TD_success_mean"], t32["L2_success_mean"])
        self.assertIn("TDEnsemble_success_mean", t32)
        self.assertGreater(t32["TDEnsemble_success_mean"], t32["TD_success_mean"])
        self.assertLess(t32["TDEnsemble_minus_L2"], 0.15)
        self.assertEqual(t32["TDEnsemble_ci_nonoverlap"], 0.0)
        self.assertLess(t32["TDEnsemble_welch_p"], 0.05)
        self.assertLessEqual(t32["TDEnsemble_ci95_lo"], t32["L2_ci95_hi"])
        self.assertEqual(t32["sj6_gate_pass"], 0.0)
        self.assertLess(t32["TD_minus_L2"], 0.15)
        self.assertEqual(t32["TD_ci_nonoverlap"], 0.0)
        self.assertGreater(t32["TD_welch_p"], 0.05)
        studio = json.loads((ROOT / "docs" / "studio_data.json").read_text(encoding="utf-8"))
        self.assertEqual(studio["SJ-6"]["verdict"], "not_supported")
        self.assertFalse(studio["sj6_gate"]["t32_torque_gate"])
        html = (ROOT / "docs" / "index.html").read_text(encoding="utf-8")
        self.assertIn('id="plan-cost"', html)
        self.assertIn("TD (SJ-6)", html)
        self.assertIn("td_energy_scratch", html)
        self.assertIn("td_energy_ensemble_scratch", html)
        wasm = (ROOT / "docs" / "jepa_studio.wasm").read_bytes()
        self.assertIn(b"td_energy_scratch", wasm)
        self.assertIn(b"td_energy_ensemble_scratch", wasm)
        self.assertIn(b"td_input_ptr", wasm)


    def test_sj7_fsa_and_wall_clock_clean(self):
        d = load_telemetry(ROOT / "artifacts" / "telemetry.json")
        self.assertEqual(d["schema_version"], "29.0.0")
        self.assertIn("T33", d["tasks"])
        self.assertIn("T34", d["tasks"])
        def walk(x, path="root"):
            if isinstance(x, dict):
                for k, v in x.items():
                    self.assertNotIn("wall_clock", k, f"wall_clock leaked at {path}.{k}")
                    walk(v, f"{path}.{k}")
            elif isinstance(x, list):
                for i, v in enumerate(x): walk(v, f"{path}[{i}]")
        walk(d)
        studio = json.loads((ROOT / "docs" / "studio_data.json").read_text(encoding="utf-8"))
        walk(studio)
        self.assertEqual(studio["source_schema_version"], "29.0.0")
        self.assertEqual(studio["SJ-7"]["verdict"], "not_supported")
        self.assertEqual(d["tasks"]["T34"]["metrics"]["sj7_gate_pass"], 0.0)
        html = (ROOT / "docs" / "index.html").read_text(encoding="utf-8")
        for marker in ["fsa-panel", "fsa-seed", "fsa-run", "FSA symbolic"]:
            self.assertIn(marker, html)


if __name__ == "__main__":
    unittest.main()
