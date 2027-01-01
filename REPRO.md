# REPRO — jepa-neuralese v24.0.0

Chạy trên Android/Termux và Ubuntu CI. Không tải mạng, không GPU, không crate ngoài.

## 1. Yêu cầu
- Rust 1.100+ (`cargo 1.100.0`), Python ≥3.10, clang (cho wasm32 target).
- Không cần `rustup`; wasm build dùng `clang --target=wasm32 -nostdlib`.

## 2. Test
```bash
cd jepa-neuralese
cargo test --release --offline               # 39 tests (AD, spectral, world, bench)
python3 -B -m unittest discover -s tests -v  # 16 tests (telemetry + studio + CLI + version/docs)
```

## 3. Sinh lại telemetry (quyết định mọi con số)
```bash
cargo run --release --bin jepa-cli -- verify-all artifacts
# hoặc viết tắt: ./target/release/jepa-cli verify-all artifacts
```
Seeds `0..4`, 200 ảnh/seed, d=16, 12 epochs, 400 transitions, CEM 24×3.
v1.1 bổ sung T3 (64 clips × 3 khung, 10 epochs) và T4b dùng `z` inference
16 bước GD thật (xem `crates/jepa-core/src/eb.rs`).

Chế độ nhanh: `JEPA_SMOKE=1 ...` (2 seed, 80 ảnh, 4 epochs) — chỉ smoke, không dùng cho paper.

- **Correction v1.3.0:** versions ≤1.2 had a no-op optimizer (`Var` replacement through a params vector); all learning-derived numbers before v1.3 are withdrawn. Regression test: `cargo test --release -p jepa-core --test layers adamw_updates_through_rc_clone`.
- v1.3 thêm SimCLR InfoNCE thật; schema `1.3.0`.
- v1.4 huấn luyện `VitLite` + multi-block mask I-JEPA (negative result); schema `1.4.0`.
- v1.5 thêm T6 `NoisyPendulum` (ρ gap 0.149); schema `1.5.0`.
- v1.6 thêm T7 `ObservablePendulum` [sin,cos,omega]; schema `1.6.0`.
- v1.7 SJ-4 đo với `canonical_directions`; schema `1.7.0`.
- v1.8 thêm T8 (EDMD lifted-space) và T10 (metric isolation); schema `1.8.0`.
- v1.9 thêm T9 đo SJ-1b bằng CCA content; schema `1.9.0`.
- v8.0.3 sửa lỗi `collect_transitions` ghi đè reset env của planner → metric T5–T10/T12/T14 được sinh lại (T14 open-loop 0.6→0.8→0.8, dưới oracle 1.0).
- v8.0.4 đồng bộ REPRO, metadata T4b (16 GD steps), ngày bằng chứng 2026-12-21 và test doc-drift.
- v8.1.0 sửa dynamics `Pendulum`/`ObservablePendulum` thành `ω' = a − 0.5·sin(θ)` (gravity thật), khớp tuyến tính hoá T4; metric dynamics được sinh lại (T14 open 0.6→0.4→0.2, T13 angle 0.894 vẫn bị bác bỏ).
- v8.1.1 T9 CCA held-out (gap 0.032), T12 RMSE held-out (0.0082→0.0990), bỏ `SpectralModel.whitener`.
- v8.1.2 `EigenModel` ghép ρ theo đúng covariance eigenvector/mode correlation
- v8.1.3 T4b/T13 held-out suffix (SJ-4 vẫn bị bác bỏ: góc 0.921, thắng null 46%)
- v8.1.4 oracle CEM trên true dynamics (T10 oracle 1.0)
- v8.2.0 tăng planning seeds 5→20 (T5–T12, T14); T14 open 0.45/0.45/0.40, MPC 0.65/0.70/0.70, T11 open 0.3/MPC 0.5
- v8.3.0 tăng toàn bộ task lên 20 seeds; T1 SimCLR thắng cả invariance (0.710) và probe (0.854 vs JEPA 0.791)
- v9.0.0 thêm env `CartPole` + task T15 (schema 9.0.0, 16 tasks)
- v10.0.0 thêm env `SpringMass` + T16, mở rộng T15 budget/MPC, Studio CartPole toggle, banner lịch sử (schema 10.0.0, 17 tasks)
- v11.0.0 thêm DoublePendulum T17, Acrobot T18, MountainCar T19, PixelCartPole T20 (schema 11.0.0, 21 tasks)
- v1.2 thêm T5 planner thứ 6 `EigenModel` (ρ-weighted Koopman eigenbasis) và đổi metric T1 sang paired/inter-sample distance ratio.

Kết quả: `artifacts/telemetry.json` (schema 24.0.0, 31 task T1..T30 + T4b, 100 seeds/task). Bảng paper sinh bằng `python3 scripts/generate_paper_tables.py` và dữ liệu studio sinh bằng `python3 scripts/generate_studio_data.py` (tất định từ `artifacts/telemetry.json` + `CLAIMS.md`).
Mọi mệnh đề trong `CLAIMS.md` trỏ vào field trong file này.

## 4. Studio
```bash
clang --target=wasm32 -nostdlib -O3 -Wl,--no-entry -Wl,--export-all \
  -o docs/jepa_studio.wasm wasm/jepa_studio.c
cp artifacts/telemetry.json docs/telemetry.json
python3 scripts/generate_studio_data.py
# mở docs/index.html (GitHub Pages root = docs/, hoặc file://)
```
Kiểm tra wasm nhanh bằng node:
```bash
node -e "const fs=require('fs');WebAssembly.instantiate(fs.readFileSync('docs/jepa_studio.wasm')).then(({instance})=>{const e=instance.exports;e.seed(123n);const p=e.mask_sample(6,4),b=e.mem_base(),m=new Uint8Array(e.memory.buffer);let t=0,c=0;for(let i=0;i<36;i++){t+=m[b+p+i];c+=m[b+p+36+i]}console.log('target',t,'context',c,'cem',e.cem_step(-2,.5,25,64))})"
```

## 5. Paper
```bash
tectonic -X compile paper/main_jepa_neuralese.tex   # hoặc CI dùng Tectonic
```

## 6. Dùng Python wrapper
```bash
PYTHONPATH=src python3 -m jepa_neuralese.cli verify
```

## 7. Băm artifact (đối chiếu)
```bash
sha256sum artifacts/telemetry.json
```
