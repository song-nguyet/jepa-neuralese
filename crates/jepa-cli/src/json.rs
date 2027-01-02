//! Minimal JSON writer for telemetry (no external crates).

use std::collections::BTreeMap;
use jepa_bench::TaskResult;

fn escape(s: &str) -> String {
    s.chars().flat_map(|c| match c {
        '"' => vec!['\\', '"'].into_iter(),
        '\\' => vec!['\\', '\\'].into_iter(),
        '\n' => vec!['\\', 'n'].into_iter(),
        _ => vec![c].into_iter(),
    }).collect()
}

pub fn telemetry_json(schema: &str, results: &[TaskResult]) -> String {
    let mut out = String::new();
    out.push_str("{\n");
    out.push_str(&format!("  \"schema_version\": \"{}\",\n", escape(schema)));
    out.push_str("  \"tasks\": {\n");
    for (ti, r) in results.iter().enumerate() {
        out.push_str(&format!("    \"{}\": {{\n", escape(&r.name)));
        out.push_str("      \"metrics\": {\n");
        let metrics: Vec<_> = r.metrics.iter().collect();
        for (i, (k, v)) in metrics.iter().enumerate() {
            out.push_str(&format!("        \"{}\": {}", escape(k), v));
            if i + 1 < metrics.len() { out.push(','); }
            out.push('\n');
        }
        out.push_str("      },\n");
        out.push_str("      \"metadata\": {\n");
        let meta: Vec<_> = r.metadata.iter().collect();
        for (i, (k, v)) in meta.iter().enumerate() {
            out.push_str(&format!("        \"{}\": \"{}\"", escape(k), escape(v)));
            if i + 1 < meta.len() { out.push(','); }
            out.push('\n');
        }
        out.push_str("      }\n");
        out.push_str("    }");
        if ti + 1 < results.len() { out.push(','); }
        out.push('\n');
    }
    out.push_str("  }\n}\n");
    out
}

pub fn summary_lines(results: &[TaskResult]) -> Vec<String> {
    let mut lines = Vec::new();
    for r in results {
        lines.push(format!("[{}] {:.1}ms", r.name, r.wall_clock_ms));
        for (k, v) in &r.metrics {
            lines.push(format!("  {:<34} {:>12.6}", k, v));
        }
    }
    lines
}

pub fn claim_ledger_check(results: &[TaskResult]) -> BTreeMap<String, bool> {
    let mut checks = BTreeMap::new();
    let get = |task: &str, key: &str| -> Option<f32> {
        results.iter().find(|r| r.name == task).and_then(|r| r.metrics.get(key).copied())
    };
    checks.insert("T2.probe_above_chance".into(), get("T2", "linear_probe_mean").unwrap_or(0.0) > 0.25);
    checks.insert("T2.er_gt_1".into(), get("T2", "effective_rank_mean").unwrap_or(0.0) > 1.0);
    checks.insert("T2.no_divergence".into(), get("T2", "diverged_count").unwrap_or(1.0) < 1.0);
    checks.insert("T4.sj3_gate".into(), get("T4", "sj3_gate_pass").unwrap_or(0.0) > 0.5);
    checks.insert("T5.oracle_better_than_random".into(), {
        let o = get("T5", "Oracle_H25_success_mean").unwrap_or(0.0);
        let r = get("T5", "Random_H25_success_mean").unwrap_or(1.0);
        o >= r
    });
    checks.insert("T5.spectral_not_below_mlp".into(), {
        let s = get("T5", "SpectralMpc_H25_success_mean").unwrap_or(0.0);
        let m = get("T5", "MlpMpc_H25_success_mean").unwrap_or(1.0);
        s >= m
    });
    checks.insert("sj7_spectral_noncollapse".into(), get("T33", "sj7_sigreg_rank_noncollapse").unwrap_or(0.0) > 0.5);
    checks.insert("sj8_clean_regression".into(), get("T36", "sj8_clean_regression_ok").unwrap_or(0.0) > 0.5);
    checks.insert("sj9_ntp_roundtrip".into(), get("T37", "ntp_capsule_roundtrip").unwrap_or(0.0) > 0.5);
    checks.insert("sj10_gate_pass".into(), get("T38", "sj10_gate_pass").unwrap_or(0.0) > 0.5);
    checks.insert("all_finite".into(), results.iter().all(|r| r.metrics.values().all(|v| v.is_finite())));
    checks
}
