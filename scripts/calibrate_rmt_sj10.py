"""Fit an empirical clean-null RMT baseline for SJ-10.

Optional NumPy path reads an empirical SJ-9 trace if present; otherwise runs a
deterministic synthetic fallback so the script is usable offline. Core defense
math remains in zero-dependency Rust (`crates/jepa-core/src/spectral.rs`).
"""
import argparse
import json
import math
import random
import statistics
from pathlib import Path


def scores_from_trace(path):
    d = json.loads(Path(path).read_text(encoding="utf-8"))
    z = d.get("z", [])
    rows = []
    for i in range(0, len(z)):  # z is N x d list
        row = z[i]
        if isinstance(row, list) and len(row) >= 8:
            # trailing-band clean-null statistic
            rows.append(sum(float(x) * float(x) for x in row[-8:]))
    return rows, d.get("model", "unknown"), True


def synthetic_scores(seed=2027, n=512):
    rng = random.Random(seed)
    return [sum(rng.gauss(0.0, 1.0) ** 2 for _ in range(8)) / 8.0 for _ in range(n)]


def fit_null(clean_scores, resamples=2000, seed=2027):
    clean = sorted(clean_scores)
    n = len(clean)
    median = statistics.median(clean)
    mad = statistics.median([abs(x - median) for x in clean])
    def q99(vals):
        vals = sorted(vals)
        return vals[min(len(vals) - 1, int(round(0.99 * (len(vals) - 1))))]
    rng = random.Random(seed)
    boot = [q99([rng.choice(clean) for _ in range(n)]) for _ in range(resamples)]
    q99_boot = statistics.median(boot)
    return median, mad, max(q99(clean), q99_boot), q99(clean)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trace", default="artifacts/empirical_sj9_trace.json")
    ap.add_argument("--out", default="artifacts/rmt_calibration_sj10.json")
    args = ap.parse_args()
    if Path(args.trace).exists():
        scores, model, trace_available = scores_from_trace(args.trace)
    else:
        scores, model, trace_available = synthetic_scores(), "synthetic-fallback", False
    # Use first half as calibration, second half held-out FPR check.
    cut = len(scores) // 2
    median, mad, q99, q99_emp = fit_null(scores[:cut], 2000, 2027)
    heldout = scores[cut:]
    mp_edge = median * (1.0 + math.sqrt(len(heldout) / max(1, len(heldout)))) ** 2 if heldout else 0.0
    fpr = sum(1 for x in heldout if x > q99) / max(1, len(heldout))
    out = {
        "synthetic_or_trace": "empirical_trace" if trace_available else "synthetic_fallback",
        "trace_available": bool(trace_available),
        "model": model,
        "n_calibration": cut,
        "n_heldout": len(heldout),
        "median": median,
        "mad": mad,
        "empirical_q99": q99_emp,
        "bootstrap_q99": q99,
        "theoretical_mp_edge": mp_edge,
        "fpr_at_q99": fpr,
        "bootstrap_resamples": 2000,
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(out, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
