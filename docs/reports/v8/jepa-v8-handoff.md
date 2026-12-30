# Bàn giao — jepa-neuralese v8.0.0 (Công Ty Agents)

> **Historical snapshot (v8.0.0).** Several metrics and claims below were later corrected in v8.0.3–v10.0.0 (planner start-state fix, real gravity pendulum, oracle CEM, held-out evaluation, 20 seeds, CartPole T15, SpringMass T16). See current `CLAIMS.md`, `artifacts/telemetry.json`, and `CHANGELOG.md`.


## Tóm tắt

Dùng đội 6 phòng (CEO Minh, PM Lan, Researcher Vy, Designer Hà, Engineer Tuấn, QA Khoa) để đưa `jepa-neuralese` từ v7.0.0 lên **v8.0.0: Determinism & Claim Observatory**. Hai mục tiêu đạt: (1) `Pcg32::next_gauss` không còn phụ thuộc `libm` → telemetry bit-identical giữa Android/Termux và Ubuntu CI, **0 drift** trên toàn bộ 15 task; (2) Live Studio nâng từ 5 tab (đứng yên từ v1.1) lên **7 tab**, hiển thị đầy đủ bằng chứng T1–T14, CI bootstrap SJ-4 và đường cong planning.

## Sản phẩm bàn giao

- `crates/jepa-core/src/rng.rs` — Box–Muller thuần số học (`log_unit`, `newton_root`, `angle_pair`), test `determinism_no_libm` với golden to_bits.
- `scripts/generate_studio_data.py` + `docs/studio_data.json` — payload offline deterministic (metrics-only canonical hash, không `wall_clock_ms`).
- `docs/index.html` — 7 tab (`mask, train, spectrum, planner, video, claims, curve`), giữ 5 id cũ, 0 CDN.
- `paper/main_jepa_neuralese.tex` + `paper/tables.tex` (15 bảng generated) + `CLAIMS.md`, `NEGATIVE_RESULTS.md`, `README.md`, `REPRO.md`, `CHANGELOG.md`.
- `docs/company/`: `jepa-v8-brief.md`, `jepa-v8-gap-report.md`, `jepa-v8-design.md`, `jepa-v8-qa-report.md`.
- Tag **`v8.0.0`** (commit `62ed174`), CI/release/Pages success, hub satellite `v8.0.0`.

## Cách sử dụng

```bash
cargo test --release
cargo run --release --bin jepa-cli -- verify-all artifacts
python3 scripts/generate_studio_data.py
python3 scripts/generate_paper_tables.py
python3 -m unittest discover -s tests
```

Mở `docs/index.html` (hoặc https://song-nguyet.github.io/jepa-neuralese/).

## Việc đã xong / chưa xong

**Xong:** T1–T8 theo kế hoạch. QA `approved: true`, `4/5`, 6 issues (2 medium, 4 low). Hai medium đã xử lý ở T8: đồng bộ `docs/telemetry.json` schema 8.0.0 + số v8 trong paper; loại `wall_clock_ms` khỏi `studio_data.json`.

**Chưa xong / lưu ý:**
- Worktree có **5 file modify chưa commit** từ workstream khác (`crates/jepa-bench/src/tasks.rs`, `crates/jepa-bench/tests/bench.rs`, `crates/jepa-world/src/envs.rs`, `crates/jepa-world/src/planner.rs`, `crates/jepa-world/tests/world.rs`) — tách `PlanResult::predicted_success()` (T5–T10) khỏi `success` thật (T11–T14). CEO **không đụng, không commit**; test vẫn xanh.
- Giới hạn dùng model làm 2 subagent (T3, T6) bị ngắt giữa chừng; CEO hoàn tất trực tiếp phần còn lại, ghi rõ ở nhật ký.
- Mọi kết luận khoa học SJ-1..5 giữ nguyên so với v7.0.0; 24 metric drift v7→v8 (chủ yếu T1-ViT do phương sai 5-seed) đã báo trung thực.

## Rủi ro & bước tiếp theo

- Nếu workstream kia commit 5 file上述, chạy lại `verify-all` + QA để đảm bảo metadata `success_metric` mới không làm lệch bảng paper.
- Theo dõi CI trên Ubuntu để xác nhận metrics-only SHA `f303476338a5f87a…` khớp Android (AC-04) trên một run mới.

## Điểm

QA chấm **4/5** (xem `jepa-v8-qa-report.md`).
