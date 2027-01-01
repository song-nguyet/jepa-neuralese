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
            let output = json::telemetry_json("19.0.0", &results);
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
        "help" | "--help" | "-h" => {
            println!("jepa-cli {} — verify-all <dir> | help", jepa_core::version());
        }
        other => {
            eprintln!("unknown command: {}", other);
            std::process::exit(1);
        }
    }
}
