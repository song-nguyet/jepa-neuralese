//! JEPA-Neuralese CLI.

mod json;

use std::env;
use std::fs;
use std::path::PathBuf;

fn main() {
    let args: Vec<String> = env::args().collect();
    let cmd = args.get(1).map(|s| s.as_str()).unwrap_or("help");
    match cmd {
        "verify-all" => {
            let dir = PathBuf::from(args.get(2).map(|s| s.as_str()).unwrap_or("artifacts"));
            let smoke = env::var("JEPA_SMOKE").map(|v| v == "1").unwrap_or(false);
            let results = jepa_bench::run_all(smoke);
            let output = json::telemetry_json("29.0.0", &results);
            fs::create_dir_all(&dir).expect("cannot create artifacts dir");
            let path = dir.join("telemetry.json");
            fs::write(&path, &output).expect("cannot write telemetry");
            for line in json::summary_lines(&results) { println!("{}", line); }
            let checks = json::claim_ledger_check(&results);
            println!("\n=== claim ledger checks ===");
            let mut failed = 0;
            for (k, v) in &checks {
                println!("  {:<40} {}", k, if *v { "PASS" } else { "FAIL" });
                if !*v { failed += 1; }
            }
            println!("\nwrote {}", path.display());
            if failed > 0 {
                eprintln!("{} claim check(s) failed", failed);
                std::process::exit(2);
            }
        }
        "export-ntp" => {
            let task = args.iter().position(|x| x == "--task").and_then(|i| args.get(i + 1)).map(|s| s.as_str()).unwrap_or("t15");
            let out = args.iter().position(|x| x == "--out").and_then(|i| args.get(i + 1)).cloned().unwrap_or_else(|| "artifacts/sample_jepa.ntp".into());
            let capsule = jepa_world::ntp_bridge::demo_capsule(task);
            let bytes = capsule.encode();
            if let Some(parent) = std::path::Path::new(&out).parent() { let _ = fs::create_dir_all(parent); }
            fs::write(&out, &bytes).expect("cannot write NTP capsule");
            println!("wrote {} ({} bytes, sha256 {})", out, bytes.len(), &capsule.hex_digest()[..16]);
        }
        "probe-empirical" => {
            let path = args.get(2).map(|s| s.as_str()).unwrap_or("artifacts/empirical_sj9_trace.json");
            match fs::read_to_string(path) {
                Ok(text) => {
                    let bytes = text.len();
                    println!("empirical trace: {} ({} bytes); CCA/EDMD/TD probe requires optional open-weight trace", path, bytes);
                }
                Err(e) => { eprintln!("cannot read empirical trace {}: {}", path, e); std::process::exit(2); }
            }
        }
        "help" | "--help" | "-h" => {
            println!("jepa-cli {} — verify-all <dir> | export-ntp --task t15 --out FILE | probe-empirical <trace> | help", jepa_core::version());
        }
        other => {
            eprintln!("unknown command: {}", other);
            std::process::exit(1);
        }
    }
}
