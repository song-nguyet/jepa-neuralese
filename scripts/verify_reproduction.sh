#!/usr/bin/env bash
# One-command independent reproduction receipt for jepa-neuralese.
# Runs fully offline after the toolchain is installed; writes REPRO_RECEIPT.json.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
export CARGO_NET_OFFLINE=true
REPRO_BASE="${TMPDIR:-/tmp}"
REPRO_DIR="${REPRO_DIR:-$REPRO_BASE/repro_run}"
REPRO_LOG_DIR="${REPRO_LOG_DIR:-$REPRO_BASE/jepa_repro_logs}"
rm -rf "$REPRO_DIR" "$REPRO_DIR"".verify2" "$REPRO_LOG_DIR"
mkdir -p "$REPRO_DIR" "$REPRO_LOG_DIR"

echo "[1/4] cargo test --release --offline"
cargo test --release --offline > "$REPRO_LOG_DIR/cargo.log" 2>&1
CARGO_PASSED="$(grep -E '^test result:' "$REPRO_LOG_DIR/cargo.log" | awk '{p+=$4; f+=$6} END {print p+0}')"
CARGO_FAILED="$(grep -E '^test result:' "$REPRO_LOG_DIR/cargo.log" | awk '{p+=$4; f+=$6} END {print f+0}')"
if [ "${CARGO_FAILED:-0}" != "0" ] || [ "${CARGO_PASSED:-0}" = "0" ]; then
  tail -60 "$REPRO_LOG_DIR/cargo.log"
  echo "cargo tests failed" >&2
  exit 1
fi
echo "cargo tests: $CARGO_PASSED passed, 0 failed"

echo "[2/4] python3 -B -m unittest discover -s tests -v"
python3 -B -m unittest discover -s tests -v > "$REPRO_LOG_DIR/python.log" 2>&1
PYTHON_TESTS="$(awk '/^Ran [0-9]+ tests/{print $2}' "$REPRO_LOG_DIR/python.log" | tail -1)"
if ! grep -q '^OK$' "$REPRO_LOG_DIR/python.log"; then
  cat "$REPRO_LOG_DIR/python.log"
  echo "python tests failed" >&2
  exit 1
fi
echo "python tests: ${PYTHON_TESTS:-0} passed"

echo "[3/4] verify-all twice into separate dirs (byte-determinism)"
cargo build --release --offline --bin jepa-cli > "$REPRO_LOG_DIR/build.log" 2>&1
./target/release/jepa-cli verify-all "$REPRO_DIR" > "$REPRO_LOG_DIR/verify1.log" 2>&1
./target/release/jepa-cli verify-all "$REPRO_DIR.verify2" > "$REPRO_LOG_DIR/verify2.log" 2>&1
cmp -s "$REPRO_DIR/telemetry.json" "$REPRO_DIR.verify2/telemetry.json"
BYTE_IDENTICAL="true"

echo "[4/4] metrics-only SHA-256 + REPRO_RECEIPT.json"
python3 - "$REPRO_DIR/telemetry.json" > "$REPRO_LOG_DIR/sha.txt" <<'PY'
import hashlib, json, sys
d = json.load(open(sys.argv[1], encoding="utf-8"))
c = json.dumps({k: v["metrics"] for k, v in d["tasks"].items()}, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)
print(hashlib.sha256(c.encode("utf-8")).hexdigest(), d["schema_version"], len(d["tasks"]))
PY
read -r METRICS_SHA SCHEMA TASKS < "$REPRO_LOG_DIR/sha.txt"
GOLDEN_SHA="$(awk 'NF{print $1; exit}' artifacts/telemetry.sha256)"
SHA_MATCH="FAIL"; [ "$METRICS_SHA" = "$GOLDEN_SHA" ] && SHA_MATCH="PASS"
OS="$(uname -s | tr '[:upper:]' '[:lower:]')"
ARCH="$(uname -m)"
RUST_VERSION="$(rustc --version | awk '{print $2}')"
PYTHON_VERSION="$(python3 --version 2>&1 | awk '{print $2}')"
export REPRO_RECEIPT_PATH="$ROOT/REPRO_RECEIPT.json"
export R_SCHEMA="$SCHEMA" R_TASKS="$TASKS" R_METRICS="$METRICS_SHA" R_GOLDEN="$GOLDEN_SHA" R_MATCH="$SHA_MATCH"
export R_OS="$OS" R_ARCH="$ARCH" R_RUST="$RUST_VERSION" R_PYTHON="$PYTHON_VERSION"
export R_CARGO_PASSED="$CARGO_PASSED" R_PYTHON_TESTS="${PYTHON_TESTS:-0}" R_BYTE="$BYTE_IDENTICAL"
python3 - <<'PY'
import json, os
receipt = {
    "receipt_schema": "jepa-neuralese.repro-receipt.v1",
    "schema_version": os.environ["R_SCHEMA"],
    "task_count": int(os.environ["R_TASKS"]),
    "os": os.environ["R_OS"],
    "cpu_arch": os.environ["R_ARCH"],
    "rust_version": os.environ["R_RUST"],
    "python_version": os.environ["R_PYTHON"],
    "cargo_tests_passed": int(os.environ["R_CARGO_PASSED"]),
    "cargo_tests_failed": 0,
    "python_tests_passed": int(os.environ["R_PYTHON_TESTS"]),
    "metrics_only_sha256": os.environ["R_METRICS"],
    "golden_metrics_sha256": os.environ["R_GOLDEN"],
    "sha_match": os.environ["R_MATCH"],
    "byte_identical_verify_all": os.environ["R_BYTE"] == "true",
    "status": "PASS" if os.environ["R_MATCH"] == "PASS" else "FAIL",
}
open(os.environ["REPRO_RECEIPT_PATH"], "w", encoding="utf-8").write(json.dumps(receipt, indent=2, sort_keys=True) + "\n")
print(json.dumps(receipt, indent=2, sort_keys=True))
PY
if [ "$SHA_MATCH" != "PASS" ]; then
  echo "metrics SHA mismatch: computed $METRICS_SHA expected $GOLDEN_SHA" >&2
  exit 2
fi
