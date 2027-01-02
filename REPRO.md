# REPRO — jepa-neuralese v30.0.0

Chạy trên Android/Termux và Ubuntu CI. Không tải mạng, không GPU, không crate ngoài.

## 0. One-command independent reproduction kit
```bash
bash scripts/verify_reproduction.sh   # Rust + Python + verify-all x2 + metrics SHA + REPRO_RECEIPT.json
docker build -f Dockerfile.repro -t jepa-repro . && docker run --rm jepa-repro
```
See `REPRO_EXTERNAL.md` for the 3-command native/Docker/Termux guide and how to submit your receipt. `artifacts/telemetry.sha256` is the golden metrics-only SHA-256.

## 1. Yêu cầu
- Rust 1.100+ (`cargo 1.100.0`), Python ≥3.10, clang (cho wasm32 target).
- Không cần `rustup`; wasm build dùng `clang --target=wasm32 -nostdlib`.

## 2. Test
```bash
cd jepa-neuralese
cargo test --release --offline               # 55 tests (AD, spectral, world, bench)
python3 -B -m unittest discover -s tests -v  # 18 tests (telemetry + studio + CLI + version/docs)
```

## 3. Sinh lại telemetry (quyết định mọi con số)
```bash
cargo run --release --bin jepa-cli -- verify-all artifacts
# hoặc viết tắt: ./target/release/jepa-cli verify-all artifacts
cargo run --release --offline --bin jepa-cli -- export-ntp --task t15 --out artifacts/sample_jepa.ntp
```
Seeds hiện tại: `0..99` cho các task học/planning; **T31/T32 dùng 50 seed đầu** theo protocol SJ-6; 400 transitions, CEM 24×3 cho T31/T32.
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
- v25.0.0 thêm SJ-6 TD energy head + T31/T32 (50 seed, bootstrap 2000, Welch), goal-centred `F(z,z_g)` zero tại đích, gate +0.15 không đạt nên báo cáo `not_supported`; WASM export trọng số TD và toggle L2/TD (schema 25.0.0, 33 tasks).
- v26.0.0 thêm `EnsembleTdEnergyCost` + terminal planner cho T32 (3 head, 0.92 vs L2 0.78, p=0.0478 nhưng CI chồng lấn/Δ=+0.140 nên gate vẫn không đạt), export 3-head terminal ensemble sang WASM và Studio toggle (schema 26.0.0, 33 tasks).
- v27.0.0 thêm `FsaEnv` 16-bit deterministic deduction rules, action-conditioned FSA JEPA/SIGReg, TD beam planner, T33/T34 OOD depth 6–9; SIGReg rank 5.96 không collapse nhưng TD OOD 0.845 < AR 1.000 nên SJ-7 not supported (schema 27.0.0, 35 tasks, wall_clock_ms removed from JSON).
- v30.0.0 thêm SJ-10 adaptive spectral firewall (fixed/CCA/randomized keyed mask) + calibrated clean-null RMT detector, benchmark T38, optional `scripts/calibrate_rmt_sj10.py`, reproduction issue template, results summary và release notes EN/VI; schema 29.0.0, 39 tasks.
- v29.0.0 thêm SJ-8 decoupled reasoner/talker + CFG/tree tasks T35/T36 (containment gain +0.04 < +0.10 → not supported), SJ-9 NTP capsule exporter + optional empirical probe T37 (no open-weight trace → not evaluated); schema 28.0.0, 38 tasks.
- v1.2 thêm T5 planner thứ 6 `EigenModel` (ρ-weighted Koopman eigenbasis) và đổi metric T1 sang paired/inter-sample distance ratio.

Kết quả: `artifacts/telemetry.json` (schema 29.0.0, 39 task T1..T38 + T4b, 50 seeds T31/T32/T34/T36, 100 seeds others). Bảng paper sinh bằng `python3 scripts/generate_paper_tables.py` và dữ liệu studio sinh bằng `python3 scripts/generate_studio_data.py` (tất định từ `artifacts/telemetry.json` + `CLAIMS.md`).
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

Trọng số TD trong `wasm/jepa_studio.c` là head đã huấn luyện tất định từ `ObservablePendulum` seed 0 (100 bước, EDMD lift 10-D). Có thể in lại ma trận C bằng:
```bash
cargo run --release --offline -p jepa-world --example dump_td_weights
```
Kiểm tra nhanh kernel TD: gọi `td_input_ptr()`, ghi 10 giá trị `z` rồi 10 giá trị `z_g` vào scratch, sau đó `td_energy_scratch()` phải trả về 0 khi `z == z_g`.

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
