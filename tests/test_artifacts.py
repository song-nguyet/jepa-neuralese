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

    def test_schema(self):
        self.assertEqual(self.d["schema_version"], "6.0.0")
        self.assertEqual(set(self.d["tasks"]), {"T1", "T2", "T3", "T4", "T4b", "T5", "T6", "T7", "T8", "T9", "T10", "T11", "T12", "T13"})

    def test_all_finite(self):
        for name, task in self.d["tasks"].items():
            for k, v in task["metrics"].items():
                self.assertTrue(-1e12 < v < 1e12, f"{name}.{k}={v}")

    def test_claims(self):
        checks = claim_checks(ROOT / "artifacts" / "telemetry.json")
        self.assertTrue(all(checks.values()), checks)
        self.assertGreater(task_metrics("T2", ROOT / "artifacts" / "telemetry.json")["linear_probe_mean"], 0.25)

    def test_claims_ledger_numbers_match(self):
        text = (ROOT / "CLAIMS.md").read_text(encoding="utf-8")
        t3 = task_metrics("T3", ROOT / "artifacts" / "telemetry.json")
        t1 = task_metrics("T1", ROOT / "artifacts" / "telemetry.json")
        t2 = task_metrics("T2", ROOT / "artifacts" / "telemetry.json")
        self.assertIn(f"{t3['future_latent_mse_mean']:.3f}", text)
        self.assertIn(f"{t1['vit_probe_mean']:.3f}", text)
        self.assertIn(f"{t2['effective_rank_mean']:.2f}", text)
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
        self.assertIn(f"{t['T4b']['metrics']['lowrho_angle_mean']:.3f}", text)
        self.assertIn(f"{t['T1']['metrics']['vit_probe_mean']:.3f}", text)
        self.assertIn(f"{t['T6']['metrics']['spectral_gap_mean']:.3f}", text)

    def test_studio_static(self):
        html = (ROOT / "docs" / "index.html").read_text(encoding="utf-8")
        for tab in ["v-mask", "v-train", "v-spectrum", "v-planner", "v-video"]:
            self.assertIn(tab, html)
        self.assertIn("telemetry.json", html)
        self.assertNotIn("cdn.", html.lower())
        wasm = ROOT / "docs" / "jepa_studio.wasm"
        self.assertGreater(wasm.stat().st_size, 1000)


if __name__ == "__main__":
    unittest.main()
