use jepa_bench::run_all;

#[test]
fn smoke_tasks_produce_finite_telemetry() {
    // Smoke mode is fast (<1s) and exercises every v1.0.0 task.
    let results = run_all(true);
    assert_eq!(results.len(), 39);
    assert_eq!(results.iter().map(|r| r.name.as_str()).collect::<Vec<_>>(),
               vec!["T1", "T2", "T3", "T4", "T4b", "T5", "T6", "T7", "T8", "T9", "T10", "T11", "T12", "T13", "T14", "T15", "T16", "T17", "T18", "T19", "T20", "T21", "T22", "T23", "T24", "T25", "T26", "T27", "T28", "T29", "T30", "T31", "T32", "T33", "T34", "T35", "T36", "T37", "T38"]);
    for r in &results {
        assert!(!r.metrics.is_empty(), "{} has no metrics", r.name);
        for (k, v) in &r.metrics {
            assert!(v.is_finite(), "{}.{} = {}", r.name, k, v);
        }
    }
    let t4 = results.iter().find(|r| r.name == "T4").unwrap();
    assert_eq!(t4.metrics["sj3_gate_pass"], 1.0, "SJ-3 gate must pass on pendulum");
    for name in ["T5", "T6", "T7", "T8", "T10"] {
        let task = results.iter().find(|r| r.name == name).unwrap();
        assert_eq!(
            task.metadata["success_metric"],
            "CEM: predicted model cost (<0.3); Oracle: true-environment rollout"
        );
    }
    for name in ["T11", "T12", "T14", "T15", "T16", "T17", "T18", "T19", "T20", "T21", "T22", "T23", "T24", "T26"] {
        let task = results.iter().find(|r| r.name == name).unwrap();
        assert!(
            task.metadata.contains_key("success_metric"),
            "{name} is missing success_metric metadata"
        );
    }
    let t31 = results.iter().find(|r| r.name == "T31").unwrap();
    assert!(t31.metrics.contains_key("sj6_gate_pass"));
    let t32 = results.iter().find(|r| r.name == "T32").unwrap();
    for key in ["TDEnsemble_success_mean", "TDEnsemble_minus_L2", "TDEnsemble_welch_p", "TDEnsemble_ci_nonoverlap"] {
        assert!(t32.metrics.contains_key(key), "T32 missing {key}");
    }
    assert_eq!(t32.metadata.get("ensemble_mode").map(String::as_str), Some("terminal"));
    for name in ["T33", "T34", "T35", "T36", "T37", "T38"] {
        let task = results.iter().find(|r| r.name == name).unwrap();
        assert!(!task.metrics.is_empty(), "{name} has no metrics");
        assert!(task.metrics.values().all(|v| v.is_finite()), "{name} has non-finite metrics");
    }
    let t34 = results.iter().find(|r| r.name == "T34").unwrap();
    assert_eq!(t34.metadata.get("bootstrap_resamples").map(String::as_str), Some("2000"));
    let t4b = results.iter().find(|r| r.name == "T4b").unwrap();
    assert_eq!(t4b.metadata["z_inference"], "16 GD steps on E(s_x,s_y,z)");
    let t9 = results.iter().find(|r| r.name == "T9").unwrap();
    assert!(t9.metadata.get("evaluation").map(|v| v.contains("held-out")).unwrap_or(false));
    let t12 = results.iter().find(|r| r.name == "T12").unwrap();
    assert!(t12.metadata.get("rmse_evaluation").map(|v| v.contains("held-out")).unwrap_or(false));
    for name in ["T4b", "T13"] {
        let task = results.iter().find(|r| r.name == name).unwrap();
        assert!(task.metadata.get("evaluation").map(|v| v.contains("held-out")).unwrap_or(false), "{name} should use held-out evaluation");
    }
}

#[test]
fn full_run_is_deterministic() {
    let a = run_all(true);
    let b = run_all(true);
    for (ra, rb) in a.iter().zip(&b) {
        assert_eq!(ra.name, rb.name);
        for (k, v) in &ra.metrics {
            let w = rb.metrics[k];
            assert!((v - w).abs() < 1e-5, "{}.{} differs: {} vs {}", ra.name, k, v, w);
        }
    }
}
