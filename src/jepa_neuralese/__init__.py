"""Thin Python/numpy wrapper over committed telemetry. Never re-trains."""
import json
from pathlib import Path

__version__ = "16.0.0"
ARTIFACTS = Path(__file__).resolve().parents[2] / "artifacts" / "telemetry.json"


def load_telemetry(path=None):
    p = Path(path) if path else ARTIFACTS
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def task_metrics(name, path=None):
    return load_telemetry(path)["tasks"][name]["metrics"]


def claim_checks(path=None):
    """Recompute the claim ledger gates from telemetry (no thresholds hidden here)."""
    d = load_telemetry(path)
    t = d["tasks"]
    m2 = t["T2"]["metrics"]
    m4 = t["T4"]["metrics"]
    return {
        "T2.probe_above_chance": m2["linear_probe_mean"] > 0.25,
        "T2.er_gt_1": m2["effective_rank_mean"] > 1.0,
        "T2.no_divergence": m2["diverged_count"] < 1.0,
        "T4.sj3_gate": m4["sj3_gate_pass"] > 0.5,
    }
