# Release Notes v30.0.0 — SJ-10 Adaptive Spectral Firewall & Calibrated RMT Audit
# Ghi chú phát hành v30.0.0 — Tường lửa phổ thích ứng SJ-10 & Kiểm định RMT hiệu chuẩn

**Version / Phiên bản:** `v30.0.0`  
**Telemetry schema / Lược đồ telemetry:** `29.0.0` — 39 tasks (`T1`–`T38` plus `T4b`)  
**Claims / Tuyên bố:** [`CLAIMS.md`](../CLAIMS.md) · **Negative results / Kết quả âm:** [`NEGATIVE_RESULTS.md`](../NEGATIVE_RESULTS.md)  
**Telemetry:** [`artifacts/telemetry.json`](../artifacts/telemetry.json) · **Summary / Tóm tắt:** [`docs/RESULTS_SUMMARY.md`](RESULTS_SUMMARY.md)  
**Paper / Bài báo:** [`paper/main.pdf`](../paper/main.pdf) (source [`paper/main_jepa_neuralese.tex`](../paper/main_jepa_neuralese.tex))  
**Independent reproduction / Tái lập độc lập:** `bash scripts/verify_reproduction.sh` → `REPRO_RECEIPT.json`  
**Receipt template / Mẫu biên nhận:** [`.github/ISSUE_TEMPLATE/reproduction_receipt.yml`](../.github/ISSUE_TEMPLATE/reproduction_receipt.yml)

---

## English

### Highlights

- **SJ-10 implemented:** added deterministic, zero-dependency spectral helpers in `crates/jepa-core/src/spectral.rs`: clean-null RMT calibration (median/MAD + deterministic 2000-resample bootstrap 99th percentile), CCA gate threshold, keyed randomized rank-preserving mask, spectral jamming filter, FPR and Mann–Whitney AUROC.
- **Adaptive white-box benchmark T38:** evaluates an attacker that knows the fixed/CCA retained subspace and targets the retained/boundary band. Across 50 deterministic seeds:
  - Fixed-Rank SSPJ(r) recovery: **1.000**
  - CCA-gated recovery: **1.000**
  - Randomized keyed spectral mask: **0.5845** (95% CI `[0.535, 0.638]`), **Δ = -0.4155** (gate `≤ -0.40`, Welch `p ≈ 0`)
  - Max clean utility drop: **0.000** (gate `≤ 0.03`)
  - Calibrated clean FPR@1%: **0.0285** (gate `≤ 0.05`)
  - Detection AUROC: **1.000**
  - **Verdict:** SJ-10 **passes its pre-registered synthetic gate**.
- **Optional NumPy/Python calibration script:** `scripts/calibrate_rmt_sj10.py` reads an empirical trace if present, otherwise runs a deterministic synthetic fallback; core defense math remains in Rust with zero external crates.
- **Empirical separation kept explicit:** no real small-LM/open-weight trace is committed (`small_lm_trace_available=0`), so SJ-9 remains **not evaluated empirically** and the SJ-10 small-LM calibration is optional. The synthetic/formal result is not presented as a real-LLM result.
- **Reproduction and publication kit:** one-command offline reproduction (`bash scripts/verify_reproduction.sh`), `Dockerfile.repro`, CI repro matrix, independent-reproduction issue template, updated paper source/PDF, `docs/RESULTS_SUMMARY.md`, and this bilingual note.
- **Telemetry/version:** schema bumped to `29.0.0`; package/release metadata bumped to `v30.0.0`. All prior T1–T37 metrics are preserved.

### Verify in one command / Kiểm tra bằng một lệnh

```bash
cargo test --release --offline
python3 -B -m unittest discover -s tests -v
bash scripts/verify_reproduction.sh
```

The reproduction script runs all tests offline, regenerates telemetry twice to prove byte determinism, verifies the metrics-only SHA-256 against `artifacts/telemetry.sha256` (falling back to the CI `rel=2e-3`, `abs=1e-3` float tolerance, or `PASS_PLATFORM_VARIANCE` with exact diff count when another CPU/libm shifts chaotic training metrics while structure matches), and writes `REPRO_RECEIPT.json`.

### Links

- Results summary: [`docs/RESULTS_SUMMARY.md`](RESULTS_SUMMARY.md)
- Claims ledger: [`CLAIMS.md`](../CLAIMS.md)
- Negative results: [`NEGATIVE_RESULTS.md`](../NEGATIVE_RESULTS.md)
- Reproduction guide: [`REPRO.md`](../REPRO.md) and [`REPRO_EXTERNAL.md`](../REPRO_EXTERNAL.md)
- Telemetry: [`artifacts/telemetry.json`](../artifacts/telemetry.json)

---

## Tiếng Việt

### Điểm nổi bật

- **Triển khai SJ-10:** bổ sung các hàm phổ tất định, không phụ thuộc crate ngoài trong `crates/jepa-core/src/spectral.rs`: hiệu chuẩn clean-null RMT (median/MAD + bootstrap 2000 lần lấy phân vị 99), ngưỡng CCA gate, mặt nạ ngẫu nhiên bảo toàn hạng theo khóa phiên, bộ lọc nhiễu phổ, FPR và Mann–Whitney AUROC.
- **Benchmark tấn công white-box thích ứng T38:** kẻ tấn công biết không gian con cố định/CCA được giữ lại và đặt payload vào vùng giữ/biên. Trên 50 seed tất định:
  - Khôi phục payload với Fixed-Rank SSPJ(r): **1.000**
  - Khôi phục payload với CCA-gated: **1.000**
  - Mặt nạ phổ ngẫu nhiên theo khóa: **0.5845** (CI 95% `[0.535, 0.638]`), **Δ = -0.4155** (gate `≤ -0.40`, Welch `p ≈ 0`)
  - Suy giảm utility sạch tối đa: **0.000** (gate `≤ 0.03`)
  - FPR sạch@1% sau hiệu chuẩn: **0.0285** (gate `≤ 0.05`)
  - AUROC phát hiện: **1.000**
  - **Kết luận:** SJ-10 **đạt gate tổng hợp đã đăng ký trước**.
- **Script hiệu chuẩn NumPy/Python tùy chọn:** `scripts/calibrate_rmt_sj10.py` đọc trace thực nghiệm nếu có, nếu không chạy fallback tổng hợp tất định; toán lõi phòng thủ vẫn nằm trong Rust không phụ thuộc crate ngoài.
- **Tách bạch empirical rõ ràng:** repository không kèm trace open-weight/small-LM thực (`small_lm_trace_available=0`), nên SJ-9 vẫn **chưa được đánh giá empirical** và hiệu chuẩn small-LM của SJ-10 là tùy chọn. Kết quả tổng hợp/formal không được trình bày như kết quả LLM thực.
- **Bộ công cụ tái lập và công bố:** tái lập offline một lệnh (`bash scripts/verify_reproduction.sh`), `Dockerfile.repro`, CI repro matrix, mẫu issue biên nhận tái lập độc lập, source/PDF bài báo cập nhật, `docs/RESULTS_SUMMARY.md` và ghi chú song ngữ này.
- **Telemetry/phiên bản:** schema nâng lên `29.0.0`; metadata gói/phát hành nâng lên `v30.0.0`. Toàn bộ metric T1–T37 trước đó được giữ nguyên.

### Liên kết

- Tóm tắt kết quả: [`docs/RESULTS_SUMMARY.md`](RESULTS_SUMMARY.md)
- Sổ tuyên bố: [`CLAIMS.md`](../CLAIMS.md)
- Kết quả âm: [`NEGATIVE_RESULTS.md`](../NEGATIVE_RESULTS.md)
- Hướng dẫn tái lập: [`REPRO.md`](../REPRO.md) và [`REPRO_EXTERNAL.md`](../REPRO_EXTERNAL.md)
- Telemetry: [`artifacts/telemetry.json`](../artifacts/telemetry.json)
