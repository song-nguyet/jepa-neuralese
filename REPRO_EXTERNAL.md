# Independent Reproduction Kit — jepa-neuralese

**EN — Three commands, fully offline after toolchain install:**

```bash
# 1) Native (Rust 1.100.0 + Python 3.10+)
bash scripts/verify_reproduction.sh

# 2) Docker (pinned Rust 1.100.0 + Python 3.14.0, CPU-only)
docker build -f Dockerfile.repro -t jepa-repro . && docker run --rm jepa-repro
# 3) Android / Termux: install Rust + Python + clang, then run the same script
pkg install rust python clang && bash scripts/verify_reproduction.sh
```

The script runs `cargo test --release --offline`, Python unittests, `jepa-cli verify-all` twice for byte determinism, compares the metrics-only SHA-256 against `artifacts/telemetry.sha256`, checks the same cross-platform float tolerance as CI (`rel_tol=2e-3`, `abs_tol=1e-3`) when libm differs by a few ULPs, records `PASS_PLATFORM_VARIANCE` with the exact diff count when another CPU shifts chaotic training metrics but structure matches, and writes `REPRO_RECEIPT.json` (OS, CPU arch, Rust/Python versions, test counts, `sha_match`, `tolerance_match`, zero private paths).

**How to contribute an external reproduction:** open a GitHub Issue or PR in `song-nguyet/jepa-neuralese` with your `REPRO_RECEIPT.json` attached. Maintainers add verified receipts to the external reproduction log; this is how the counter moves from **0** to independently verified runs.

**VI — Ba lệnh, chạy hoàn toàn offline sau khi cài toolchain:**

```bash
bash scripts/verify_reproduction.sh                 # native
docker build -f Dockerfile.repro -t jepa-repro . && docker run --rm jepa-repro
pkg install rust python clang && bash scripts/verify_reproduction.sh  # Termux
```

Script chạy test Rust/Python offline, chạy `verify-all` hai lần để kiểm tra byte-determinism, so SHA-256 metrics-only với `artifacts/telemetry.sha256`; khi libm khác nhau vài ULP, chấp nhận sai lệch trong ngưỡng của CI (`rel_tol=2e-3`, `abs_tol=1e-3`), rồi ghi `REPRO_RECEIPT.json` (OS, kiến trúc CPU, phiên bản Rust/Python, số test, `sha_match`, `tolerance_match`, không chứa đường dẫn riêng tư). Hãy mở GitHub Issue/PR kèm `REPRO_RECEIPT.json` để đóng góp một reproduction độc lập; mọi kết quả đều được ghi log công khai.

**Framing:** synthetic benchmarks are `formal model (synthetic)`. SJ-9 is only `empirical (local small-LM)` when a local open-weight trace is supplied; offline packages do not claim peer review or Zenodo DOI peer validation.
