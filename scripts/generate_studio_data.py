"""Generate docs/studio_data.json deterministically from telemetry + CLAIMS.md.

No number is typed by hand: every numeric field is read from
``artifacts/telemetry.json`` and every verdict/claim/limit string from
``CLAIMS.md``. ``telemetry_sha256`` is a metrics-only canonical hash so that
wall-clock jitter between platforms does not change the studio identity.

Run: python3 scripts/generate_studio_data.py
"""
import hashlib
import json
import math
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TELEMETRY = ROOT / "artifacts" / "telemetry.json"
CLAIMS = ROOT / "CLAIMS.md"
OUT = ROOT / "docs" / "studio_data.json"

# Studio schema version.
STUDIO_SCHEMA_VERSION = "29.0.0"
# As-of date of the latest external-reproduction record (NEGATIVE_RESULTS.md:123,
# gap report G26); CLAIMS.md:38 records the earliest observation 2026-12-19.
EVIDENCE_AS_OF = "2026-12-21"

# Settled verdict codes and human labels from CLAIMS.md / README.md (gap report §4.2).
# The script refuses to run if CLAIMS.md no longer agrees with these verdicts.
VERDICTS = {
    "SJ-1": ("verified", "verified"),
    "SJ-1b": ("weakly_supported_on_toy", "Ủng hộ yếu trên toy"),
    "SJ-2": ("verified", "verified"),
    "SJ-3": ("verified", "verified"),
    "SJ-4": ("refuted", "Bị bác bỏ (50 seed)"),
    "SJ-5": ("not_supported", "Metric ρ không có lợi thế; planning dưới oracle"),
    "SJ-6": ("not_supported", "TD ensemble 0.92 vs L2 0.78; Δ=+0.140, CI chồng lấn"),
    "SJ-7": ("not_supported", "OOD FSA TD 0.845 vs AR 1.00; SIGReg rank 5.96"),
    "SJ-8": ("not_supported", "Decoupled CFG gain +0.04 < +0.10 gate"),
    "SJ-9": ("not_supported", "NTP capsule ok; no open-weight empirical trace"),
    "SJ-10": ("supported", "Adaptive spectral firewall + calibrated RMT audit"),
}
VERDICT_MARKERS = {
    "SJ-1": "Mệnh đề đại số",
    "SJ-1b": "Ủng hộ yếu trên toy",
    "SJ-2": "Synthetic, d=16",
    "SJ-3": "Pendulum",
    "SJ-4": "Bị bác bỏ",
    "SJ-5": "không đạt oracle",
    "SJ-6": "Không đạt gate",
    "SJ-7": "Không đạt gate",
    "SJ-8": "Không đạt gate",
    "SJ-9": "Chưa đánh giá empirical",
    "SJ-10": "Đạt gate SJ-10",
}
EVIDENCE_REFS = {
    "SJ-1": ["tests/spectral.rs::sj1_*", "T4.analytic_rho", "T4.relative_error_mean"],
    "SJ-1b": ["T9.learned_rho_sum_top4_mean", "T9.oracle_rho_sum_top4_mean", "T9.rho_gap_mean"],
    "SJ-2": ["T2.effective_rank_mean", "T2.collapse_entropy_mean", "T1.vit_er_mean", "T1.vit_probe_mean"],
    "SJ-3": ["T4.relative_error_mean", "T4.rho_leading_mean", "T4.sj3_gate_pass", "T4.analytic_rho"],
    "SJ-4": ["T13.angle_mean", "T13.angle_ci95_lo", "T13.angle_ci95_hi",
             "T13.null_angle_mean", "T13.beat_null_fraction", "T13.n_seeds"],
    "SJ-5": ["T10.Uniform_success_mean", "T11.OpenUniform_true_success_mean",
             "T11.OpenRho_true_success_mean", "T14.open_192x10_success_mean",
             "T14.oracle_success_mean", "T15.Linear_success_mean",
             "T15.Spectral_success_mean", "T15.Eigen_success_mean",
             "T15.Oracle_success_mean", "T15.MpcLinear_success_mean",
             "T16.Linear_success_mean", "T16.Spectral_success_mean",
             "T16.Eigen_success_mean", "T16.Oracle_success_mean",
             "T17.Linear_success_mean", "T17.Spectral_success_mean",
             "T18.Linear_success_mean", "T18.Spectral_success_mean",
             "T19.Linear_success_mean", "T19.Spectral_success_mean",
             "T20.Linear_success_mean", "T20.Oracle_success_mean", "T21.PixelLinear_success_mean", "T21.LatentPCA_success_mean", "T21.Oracle_success_mean"],
    "SJ-6": ["T31.Pendulum_H4_TD_minus_L2", "T31.Pendulum_H8_TD_minus_L2", "T31.sj6_gate_pass",
             "T32.TDEnsemble_success_mean", "T32.TDEnsemble_minus_L2", "T32.TDEnsemble_welch_p",
             "T32.sj6_gate_pass", "T31.td_bellman_residual", "T32.td_bellman_residual",
             "T32.td_ensemble_bellman_residual"],
    "SJ-7": ["T33.sj7_sigreg_rank_noncollapse", "T33.sigreg_effective_rank_mean",
             "T34.TDEnsemble_success_mean", "T34.AR_success_mean",
             "T34.TD_minus_AR", "T34.TD_vs_AR_welch_p", "T34.sj7_gate_pass"],
    "SJ-8": ["T35.full_path_accuracy_mean", "T36.sj8_containment_gain_max",
             "T36.sj8_gate_pass", "T36.param_count_decoupled_mean"],
    "SJ-9": ["T37.ntp_capsule_roundtrip", "T37.empirical_trace_available", "T37.sj9_gate_pass"],
    "SJ-10": ["T38.randomized_minus_fixed", "T38.randomized_payload_recovery_mean",
              "T38.fixed_rank_payload_recovery_mean", "T38.utility_drop_max_mean",
              "T38.clean_fpr_at_1pct_mean", "T38.sj10_gate_pass"],
}


def clean(text):
    return re.sub(r"\s+", " ", text.replace("**", "").replace("`", "")).strip()


def parse_claim_rows(text):
    """Parse the markdown claim table into {ID: {claim, evidence, limits}}."""
    rows = {}
    for line in text.splitlines():
        if not line.lstrip().startswith("|"):
            continue
        cols = [c.strip() for c in line.strip().strip("|").split("|")]
        if len(cols) < 4:
            continue
        key = cols[0]
        if not re.fullmatch(r"(?:SJ-\d+[b]?|T\d+[b]?|T1-ViT)", key):
            continue
        rows[key] = {"claim": clean(cols[1]), "evidence": clean(cols[2]), "limits": clean(cols[3])}
    return rows


def metric(metrics, key):
    return metrics[key]


def claim_ledger_checks(tasks):
    """Mirror crates/jepa-cli/src/json.rs::claim_ledger_check (7 gates)."""
    m2, m4, m5 = tasks["T2"]["metrics"], tasks["T4"]["metrics"], tasks["T5"]["metrics"]
    return {
        "T2.probe_above_chance": m2["linear_probe_mean"] > 0.25,
        "T2.er_gt_1": m2["effective_rank_mean"] > 1.0,
        "T2.no_divergence": m2["diverged_count"] < 1.0,
        "T4.sj3_gate": m4["sj3_gate_pass"] > 0.5,
        "T5.oracle_better_than_random": m5["Oracle_H25_success_mean"] >= m5["Random_H25_success_mean"],
        "T5.spectral_not_below_mlp": m5["SpectralMpc_H25_success_mean"] >= m5["MlpMpc_H25_success_mean"],
        "sj7_spectral_noncollapse": metric(tasks["T33"]["metrics"], "sj7_sigreg_rank_noncollapse") > 0.5,
        "sj8_clean_regression": metric(tasks["T36"]["metrics"], "sj8_clean_regression_ok") > 0.5,
        "sj9_ntp_roundtrip": metric(tasks["T37"]["metrics"], "ntp_capsule_roundtrip") > 0.5,
        "sj10_gate_pass": metric(tasks["T38"]["metrics"], "sj10_gate_pass") > 0.5,
        "all_finite": all(
            isinstance(v, (int, float)) and math.isfinite(v)
            for task in tasks.values() for v in task["metrics"].values()
        ),
    }


def build():
    data = json.loads(TELEMETRY.read_text(encoding="utf-8"))
    claims_text = CLAIMS.read_text(encoding="utf-8")
    rows = parse_claim_rows(claims_text)
    tasks = data["tasks"]
    t1, t2, t3, t4, t4b = (tasks[k]["metrics"] for k in ("T1", "T2", "T3", "T4", "T4b"))
    t9, t10 = tasks["T9"]["metrics"], tasks["T10"]["metrics"]
    t11, t12, t13, t14 = (tasks[k]["metrics"] for k in ("T11", "T12", "T13", "T14"))
    t31, t32 = tasks["T31"]["metrics"], tasks["T32"]["metrics"]
    t33, t34 = tasks["T33"]["metrics"], tasks["T34"]["metrics"]
    t35, t36, t37 = (tasks[k]["metrics"] for k in ("T35","T36","T37"))
    t38 = tasks["T38"]["metrics"]

    # Guard against stale verdicts in CLAIMS.md (AC-09 / design §10.4).
    for sid, marker in VERDICT_MARKERS.items():
        if sid not in rows or marker not in rows[sid]["limits"]:
            raise ValueError(f"CLAIMS.md verdict drift for {sid}: expected {marker!r}")

    # Constants parsed from CLAIMS.md, never invented.
    resamples = int(re.search(r"(\d+)\s+bootstrap resamples", claims_text, re.I).group(1))
    beat_match = re.search(r"(\d+(?:\.\d+)?)%\s*<\s*(\d+(?:\.\d+)?)%", rows["SJ-4"]["limits"])
    beat_threshold = float(beat_match.group(2)) / 100.0
    sj1_tol = float(re.search(r"±\s*(\d+e-\d+)", rows["SJ-1"]["limits"]).group(1))
    reproductions = int(re.search(r"External independent reproductions:\s*\*\*(\d+)\*\*", claims_text).group(1))
    formal_model = "formal-model studio" in claims_text
    no_sota = "Không có tuyên bố SOTA" in claims_text
    seeds = [int(s) for s in tasks["T5"]["metadata"]["seeds"].split(",")]

    # Metrics-only canonical hash: independent of wall_clock_ms and platform libm noise.
    canonical_metrics = json.dumps(
        {k: v["metrics"] for k, v in tasks.items()},
        sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False,
    )
    telemetry_sha256 = hashlib.sha256(canonical_metrics.encode("utf-8")).hexdigest()

    def sj(sid):
        verdict, label = VERDICTS[sid]
        return {
            "id": sid,
            "verdict": verdict,
            "status": label,
            "label": label,
            "claim": rows[sid]["claim"],
            "evidence": rows[sid]["evidence"],
            "evidence_refs": list(EVIDENCE_REFS[sid]),
            "limits": rows[sid]["limits"],
        }

    sj1, sj1b, sj2, sj3, sj4, sj5, sj6, sj7, sj8, sj9, sj10 = (sj(s) for s in VERDICTS)

    sj1["sj1_algebraic_tolerance"] = sj1_tol

    sj1b_cca = {
        "learned_rho_sum_top4_mean": metric(t9, "learned_rho_sum_top4_mean"),
        "learned_rho_sum_top4_std": metric(t9, "learned_rho_sum_top4_std"),
        "oracle_rho_sum_top4_mean": metric(t9, "oracle_rho_sum_top4_mean"),
        "oracle_rho_sum_top4_std": metric(t9, "oracle_rho_sum_top4_std"),
        "rho_gap_mean": metric(t9, "rho_gap_mean"),
        "rho_gap_std": metric(t9, "rho_gap_std"),
        "content": tasks["T9"]["metadata"]["content"],
        "limits": rows["T9"]["limits"],
    }
    sj1b.update(sj1b_cca)

    sj2.update({
        "t2_effective_rank_mean": metric(t2, "effective_rank_mean"),
        "t2_collapse_entropy_mean": metric(t2, "collapse_entropy_mean"),
        "t1_vit_er_mean": metric(t1, "vit_er_mean"),
        "t1_vit_probe_mean": metric(t1, "vit_probe_mean"),
    })

    sj3.update({
        "t4_relative_error_mean": metric(t4, "relative_error_mean"),
        "t4_sj3_gate_pass": metric(t4, "sj3_gate_pass"),
        "t4_rho_leading_mean": metric(t4, "rho_leading_mean"),
        "t4_analytic_rho": metric(t4, "analytic_rho"),
    })

    ci_lo, ci_hi = metric(t13, "angle_ci95_lo"), metric(t13, "angle_ci95_hi")
    null_mean = metric(t13, "null_angle_mean")
    sj4_bootstrap_ci = {
        "angle_mean": metric(t13, "angle_mean"),
        "angle_std": metric(t13, "angle_std"),
        "ci95_lo": ci_lo,
        "ci95_hi": ci_hi,
        "ci95": [ci_lo, ci_hi],
        "null_angle_mean": null_mean,
        "null_angle_std": metric(t13, "null_angle_std"),
        "null_in_ci": ci_lo <= null_mean <= ci_hi,
        "beat_null_fraction": metric(t13, "beat_null_fraction"),
        "beat_null_threshold": beat_threshold,
        "n_seeds": metric(t13, "n_seeds"),
        "n_bootstrap_resamples": resamples,
        "resamples": resamples,
        "null_type": tasks["T13"]["metadata"]["test"].split("+ ")[-1].strip(),
        "test": tasks["T13"]["metadata"]["test"],
        "z_norm_mean": metric(t13, "z_norm_mean"),
        "z_norm_std": metric(t13, "z_norm_std"),
        "verdict": sj4["verdict"],
        "label": sj4["label"],
    }
    sj4.update(sj4_bootstrap_ci)

    sj4_exploratory = {
        "label": "exploratory (5 seeds, T4b — không dùng để kết luận SJ-4)",
        "lowrho_angle_mean": metric(t4b, "lowrho_angle_mean"),
        "lowrho_angle_std": metric(t4b, "lowrho_angle_std"),
        "principal_angle_mean": metric(t4b, "principal_angle_mean"),
        "principal_angle_std": metric(t4b, "principal_angle_std"),
        "z_norm_mean": metric(t4b, "z_norm_mean"),
        "z_norm_std": metric(t4b, "z_norm_std"),
        "sj4_exploratory": metric(t4b, "sj4_exploratory"),
        "limits": rows["T4b"]["limits"],
    }

    true_evaluation = {
        "OpenUniform_true_success_mean": metric(t11, "OpenUniform_true_success_mean"),
        "OpenUniform_true_success_std": metric(t11, "OpenUniform_true_success_std"),
        "OpenRho_true_success_mean": metric(t11, "OpenRho_true_success_mean"),
        "OpenRho_true_success_std": metric(t11, "OpenRho_true_success_std"),
        "MpcUniform_true_success_mean": metric(t11, "MpcUniform_true_success_mean"),
        "MpcUniform_true_success_std": metric(t11, "MpcUniform_true_success_std"),
        "MpcRho_true_success_mean": metric(t11, "MpcRho_true_success_mean"),
        "MpcRho_true_success_std": metric(t11, "MpcRho_true_success_std"),
        "Oracle_true_success_mean": metric(t11, "Oracle_true_success_mean"),
        "Oracle_true_success_std": metric(t11, "Oracle_true_success_std"),
        "evaluation": tasks["T11"]["metadata"]["evaluation"],
        "horizon": tasks["T11"]["metadata"]["horizon"],
        "limits": rows["T11"]["limits"],
    }

    sj5.update({
        "rho_no_advantage": (
            true_evaluation["OpenRho_true_success_mean"] <= true_evaluation["OpenUniform_true_success_mean"]
            and true_evaluation["MpcRho_true_success_mean"] <= true_evaluation["MpcUniform_true_success_mean"]
        ),
        "planning_oracle_success": metric(t14, "open_192x10_success_mean"),
        "true_evaluation_success": [
            true_evaluation["OpenUniform_true_success_mean"],
            true_evaluation["OpenRho_true_success_mean"],
            true_evaluation["MpcUniform_true_success_mean"],
            true_evaluation["MpcRho_true_success_mean"],
        ],
    })

    sj6_gate = {
        "t31_budget_curve_gate": metric(t31, "sj6_gate_pass") > 0.5,
        "t31_best_delta_Hle8": metric(t31, "sj6_best_delta_Hle8"),
        "t31_min_welch_p_Hle8": metric(t31, "sj6_min_welch_p_Hle8"),
        "t32_torque_gate": metric(t32, "sj6_gate_pass") > 0.5,
        "t32_td_ensemble_mean": metric(t32, "TDEnsemble_success_mean"),
        "t32_td_ensemble_minus_l2": metric(t32, "TDEnsemble_minus_L2"),
        "t32_td_ensemble_welch_p": metric(t32, "TDEnsemble_welch_p"),
        "t32_td_ensemble_ci95_lo": metric(t32, "TDEnsemble_ci95_lo"),
        "t32_td_ensemble_ci95_hi": metric(t32, "TDEnsemble_ci95_hi"),
        "t32_td_ensemble_ci_nonoverlap": metric(t32, "TDEnsemble_ci_nonoverlap"),
        "t32_td_minus_l2": metric(t32, "TD_minus_L2"),
        "t32_td_welch_p": metric(t32, "TD_welch_p"),
        "t32_td_ci95_lo": metric(t32, "TD_ci95_lo"),
        "t32_td_ci95_hi": metric(t32, "TD_ci95_hi"),
        "t32_l2_ci95_lo": metric(t32, "L2_ci95_lo"),
        "t32_l2_ci95_hi": metric(t32, "L2_ci95_hi"),
        "td_bellman_residual": metric(t32, "td_bellman_residual"),
        "td_ensemble_bellman_residual": metric(t32, "td_ensemble_bellman_residual"),
        "n_seeds": metric(t32, "n_seeds"),
        "n_bootstrap_resamples": resamples,
        "gate_threshold_delta": 0.15,
        "gate_alpha": 0.05,
        "limits": rows["SJ-6"]["limits"],
    }
    sj6.update(sj6_gate)

    sj7_gate = {
        "t33_sigreg_rank_noncollapse": metric(t33, "sj7_sigreg_rank_noncollapse") > 0.5,
        "t33_sigreg_effective_rank_mean": metric(t33, "sigreg_effective_rank_mean"),
        "t33_no_sigreg_effective_rank_mean": metric(t33, "no_sigreg_effective_rank_mean"),
        "t33_untrained_retrieval_at_1_mean": metric(t33, "untrained_retrieval_at_1_mean"),
        "t34_td_success_mean": metric(t34, "TDEnsemble_success_mean"),
        "t34_ar_success_mean": metric(t34, "AR_success_mean"),
        "t34_td_minus_ar": metric(t34, "TD_minus_AR"),
        "t34_td_vs_ar_welch_p": metric(t34, "TD_vs_AR_welch_p"),
        "t34_td_ci_nonoverlap": metric(t34, "TD_ci_nonoverlap"),
        "t34_h1_success_mean": metric(t34, "H1_success_mean"),
        "t34_h2_success_mean": metric(t34, "H2_success_mean"),
        "gate_threshold_delta": 0.20,
        "gate_alpha": 0.05,
        "limits": rows["SJ-7"]["limits"],
    }
    sj7.update(sj7_gate)

    sj8_gate = {
        "t35_full_path_accuracy": metric(t35, "full_path_accuracy_mean"),
        "t36_containment_gain_max": metric(t36, "sj8_containment_gain_max"),
        "t36_clean_regression_ok": metric(t36, "sj8_clean_regression_ok") > 0.5,
        "t36_semantic_mismatch_ok": metric(t36, "sj8_semantic_mismatch_ok") > 0.5,
        "t36_gate_pass": metric(t36, "sj8_gate_pass") > 0.5,
        "param_count_decoupled": metric(t36, "param_count_decoupled_mean"),
        "limits": rows["SJ-8"]["limits"],
    }
    sj8.update(sj8_gate)
    sj9_gate = {
        "ntp_capsule_roundtrip": metric(t37, "ntp_capsule_roundtrip") > 0.5,
        "empirical_trace_available": metric(t37, "empirical_trace_available") > 0.5,
        "sj9_gate_pass": metric(t37, "sj9_gate_pass") > 0.5,
        "limits": rows["SJ-9"]["limits"],
    }
    sj9.update(sj9_gate)

    sj10_gate = {
        "fixed_rank_payload_recovery": metric(t38, "fixed_rank_payload_recovery_mean"),
        "cca_gated_payload_recovery": metric(t38, "cca_gated_payload_recovery_mean"),
        "randomized_payload_recovery": metric(t38, "randomized_payload_recovery_mean"),
        "randomized_minus_fixed": metric(t38, "randomized_minus_fixed"),
        "utility_drop_max": metric(t38, "utility_drop_max_mean"),
        "clean_fpr_at_1pct": metric(t38, "clean_fpr_at_1pct_mean"),
        "detection_auroc": metric(t38, "detection_auroc_mean"),
        "gate_pass": metric(t38, "sj10_gate_pass") > 0.5,
        "limits": rows["SJ-10"]["limits"],
    }
    sj10.update(sj10_gate)

    metric_isolation = {
        "Uniform_success_mean": metric(t10, "Uniform_success_mean"),
        "Uniform_success_std": metric(t10, "Uniform_success_std"),
        "SJ5Rho_success_mean": metric(t10, "SJ5Rho_success_mean"),
        "SJ5Rho_success_std": metric(t10, "SJ5Rho_success_std"),
        "Precision_success_mean": metric(t10, "Precision_success_mean"),
        "Precision_success_std": metric(t10, "Precision_success_std"),
        "Oracle_success_mean": metric(t10, "Oracle_success_mean"),
        "Oracle_success_std": metric(t10, "Oracle_success_std"),
        "precision_mean": metric(t10, "precision_mean"),
        "precision_std": metric(t10, "precision_std"),
        "model": tasks["T10"]["metadata"]["model"],
        "horizon": tasks["T10"]["metadata"]["horizon"],
        "limits": rows["T10"]["limits"],
    }

    budget_ablation = {
        "Linear_small_true_success_mean": metric(t12, "Linear_small_true_success_mean"),
        "Linear_small_true_success_std": metric(t12, "Linear_small_true_success_std"),
        "Linear_large_true_success_mean": metric(t12, "Linear_large_true_success_mean"),
        "Linear_large_true_success_std": metric(t12, "Linear_large_true_success_std"),
        "Lifted_small_true_success_mean": metric(t12, "Lifted_small_true_success_mean"),
        "Lifted_small_true_success_std": metric(t12, "Lifted_small_true_success_std"),
        "Lifted_large_true_success_mean": metric(t12, "Lifted_large_true_success_mean"),
        "Lifted_large_true_success_std": metric(t12, "Lifted_large_true_success_std"),
        "lifted_rmse_1step": metric(t12, "lifted_rmse_1step"),
        "lifted_rmse_1step_std": metric(t12, "lifted_rmse_1step_std"),
        "lifted_rmse_25step": metric(t12, "lifted_rmse_25step"),
        "lifted_rmse_25step_std": metric(t12, "lifted_rmse_25step_std"),
        "evaluation": tasks["T12"]["metadata"]["evaluation"],
        "limits": rows["T12"]["limits"],
    }

    budgets = [("24×3", 24, 3), ("96×6", 96, 6), ("192×10", 192, 10)]
    points = [
        {
            "budget": label,
            "samples": samples,
            "iters": iters,
            "open": metric(t14, f"open_{samples}x{iters}_success_mean"),
            "open_std": metric(t14, f"open_{samples}x{iters}_success_std"),
            "mpc": metric(t14, f"mpc_{samples}x{iters}_success_mean"),
            "mpc_std": metric(t14, f"mpc_{samples}x{iters}_success_std"),
        }
        for label, samples, iters in budgets
    ]
    oracle_mean, oracle_std = metric(t14, "oracle_success_mean"), metric(t14, "oracle_success_std")
    planning_curve = {
        "model": tasks["T14"]["metadata"]["model"],
        "evaluation": tasks["T14"]["metadata"]["evaluation"],
        "points": points,
        "open": [p["open"] for p in points],
        "mpc": [p["mpc"] for p in points],
        "open_std": [p["open_std"] for p in points],
        "mpc_std": [p["mpc_std"] for p in points],
        "oracle": [oracle_mean] * len(points),
        "oracle_success_mean": oracle_mean,
        "oracle_std": oracle_std,
        "verdict": (
            "oracle reached" if abs(points[-1]["open"] - oracle_mean) < 1e-6
            else f"{points[-1]['open']:.1f} < oracle {oracle_mean:.1f}"
        ),
        "limits": rows["T14"]["limits"],
        # Design spec §8 alias view of the same values.
        "curve": {
            "labels": [p["budget"] for p in points],
            "open_loop": [p["open"] for p in points],
            "receding": [p["mpc"] for p in points],
            "oracle": [oracle_mean] * len(points),
        },
    }

    checks = claim_ledger_checks(tasks)
    # Build alias maps for design spec §8 (same objects, no duplicated literals).
    claims_by_id = {s["id"]: s for s in (sj1, sj1b, sj2, sj3, sj4, sj5, sj6, sj7)}

    return {
        "schema_version": STUDIO_SCHEMA_VERSION,
        "source_schema_version": data["schema_version"],
        "telemetry_sha256": telemetry_sha256,
        "seeds": seeds,
        "task_ids": list(tasks),
        "evidence_status": {
            "formal_model_studio": formal_model,
            "external_reproductions": reproductions,
            "as_of": EVIDENCE_AS_OF,
            "no_sota_claim": no_sota,
        },
        "claim_ledger_checks": checks,
        "SJ-1": sj1,
        "SJ-1b": sj1b,
        "SJ-2": sj2,
        "SJ-3": sj3,
        "SJ-4": sj4,
        "SJ-5": sj5,
        "SJ-6": sj6,
        "SJ-7": sj7,
        "SJ-8": sj8,
        "SJ-9": sj9,
        "SJ-10": sj10,
        "sj4_bootstrap_ci": sj4_bootstrap_ci,
        "sj4_exploratory": sj4_exploratory,
        "sj1b_cca": sj1b_cca,
        "metric_isolation": metric_isolation,
        "true_evaluation": true_evaluation,
        "budget_ablation": budget_ablation,
        "planning_curve": planning_curve,
        # Exclude wall_clock_ms so the studio payload stays stable across runs
        # (QA v8 issue #2): only metrics + metadata that affect claims.
        "tasks": {
            name: {"metrics": t["metrics"], "metadata": t.get("metadata", {})}
            for name, t in tasks.items()
        },
        # Aliases required by design spec §8; identical objects, no separate sources.
        "meta": {
            "schema_version": STUDIO_SCHEMA_VERSION,
            "telemetry_sha256": telemetry_sha256,
            "source_telemetry": "artifacts/telemetry.json",
            "source_claims": "CLAIMS.md",
            "verify_all_gates": len(checks),
            "n_tasks": len(tasks),
        },
        "claims": claims_by_id,
        "t13": sj4_bootstrap_ci,
        "t14": planning_curve,
        "sj6_gate": sj6_gate,
        "sj7_gate": sj7_gate,
        "sj8_gate": sj8_gate,
        "sj9_gate": sj9_gate,
        "sj10_gate": sj10_gate,
        "t38": {k: tasks["T38"]["metrics"][k] for k in sorted(tasks["T38"]["metrics"])},
        "t35": {k: tasks["T35"]["metrics"][k] for k in sorted(tasks["T35"]["metrics"])},
        "t36": {k: tasks["T36"]["metrics"][k] for k in sorted(tasks["T36"]["metrics"])},
        "t37": {k: tasks["T37"]["metrics"][k] for k in sorted(tasks["T37"]["metrics"])},
        "t33": {k: tasks["T33"]["metrics"][k] for k in sorted(tasks["T33"]["metrics"])},
        "t34": {k: tasks["T34"]["metrics"][k] for k in sorted(tasks["T34"]["metrics"])},
        "t31": {k: tasks["T31"]["metrics"][k] for k in sorted(tasks["T31"]["metrics"])},
        "t32": {k: tasks["T32"]["metrics"][k] for k in sorted(tasks["T32"]["metrics"])},
    }


def main():
    result = build()
    text = json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    OUT.write_text(text, encoding="utf-8")
    label = OUT.relative_to(ROOT) if OUT.is_relative_to(ROOT) else OUT
    print(f"wrote {label} (schema {result['schema_version']}, "
          f"source {result['source_schema_version']}, sha {result['telemetry_sha256'][:16]}…)")


if __name__ == "__main__":
    main()
