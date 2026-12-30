# QA Report — jepa-neuralese v8.0.0 (T7, độc lập)

> **Historical snapshot (v8.0.0).** Several metrics and claims below were later corrected in v8.0.3–v10.0.0 (planner start-state fix, real gravity pendulum, oracle CEM, held-out evaluation, 20 seeds, CartPole T15, SpringMass T16). See current `CLAIMS.md`, `artifacts/telemetry.json`, and `CHANGELOG.md`.


- Ngày review: 2026-12-26 · QA: Khoa · Baseline đối chiếu: tag `v7.0.0` (`23bb4d4`) · Đối tượng: `v8.0.0` (`62ed174`)
- Phạm vi: AC-02/AC-03, AC-05/AC-06/AC-07, AC-08/AC-09, AC-10 + CI/release. Không sửa code, không commit/tag, không xoá file của workstream khác.

```yaml
approved: true
score: 4            # thang 1-5
issues: 6           # 2 medium, 4 low; không issue nào đổi verdict SJ-1..5
feedback: >
  Lõi determinism, Studio 7 tab, telemetry/paper-generated tables, 7/7 verify-all gate
  và CI/release v8.0.0 đều đạt; mọi drift v7→v8 (đặc biệt T1-ViT) đã được báo cáo
  trung thực và không làm đổi SJ-1..5. Còn 2 điểm cần xử lý trước/khi T8 phát hành:
  (1) đồng bộ số T1-ViT trong paper/main_jepa_neuralese.tex:447-448 và docs/telemetry.json
  (còn schema 7.0.0) với artifacts/telemetry.json 8.0.0; (2) dọn 5 file đang modify của
  workstream khác để `git status --porcelain` sạch trước khi commit/tag phát hành.
```

---

## 1. AC-02 / AC-03 · `next_gauss` không libm, test xanh, SHA ổn định

**No-libm:** `crates/jepa-core/src/rng.rs:41-53` (`next_gauss`) cùng 3 helper `log_unit`, `newton_root`, `angle_pair` (`:71-108`) chỉ dùng `+,-,*,/`, int/bit ops và hằng số; không gọi `.ln()`, `.sqrt()`, `.sin()`, `.cos()`, `.exp()`, `.powf()`. Test `determinism_no_libm` (`:172-214`) khoá bằng independent arithmetic reference + golden `to_bits()` 8 phần tử và lặp 4096 mẫu.

```bash
$ cargo test --release determinism_no_libm
test rng::tests::determinism_no_libm ... ok
$ cargo test --release -p jepa-core rng::tests
test rng::tests::deterministic_and_gauss_moments ... ok   # 20000 mẫu: |mean|<0.05, |var-1|<0.05
test rng::tests::determinism_no_libm ... ok
$ cargo test --release | grep -E '^(test result:|running [0-9]+ tests)'
# 27 passed; 0 failed (26 test của tag v8.0.0 + 1 test mới từ 5 file chưa commit, xem §5)
```

> **Ghi chú AC-02 (issue #3):** lệnh static `sed -n '/pub fn next_gauss/,/^    }/p' crates/jepa-core/src/rng.rs | grep -E '\.(ln|sqrt|sin|cos|exp|powf)\('` trả **1 dòng** (`forbidden in [".ln(", ".sqrt(", ...]`) vì `sed` kéo cả khối test `include_str!("rng.rs")` có chứa danh sách chuỗi cấm. Đây là false-positive của lệnh grep, không phải lệnh libm; bản thân test `determinism_no_libm` kiểm đúng 4 hàm và chặn tái diễn.

**3× verify-all + metrics-only SHA** (bỏ `wall_clock_ms`, đúng chuẩn hoá canonical của `scripts/generate_studio_data.py:124-128`):

```bash
$ for i in 1 2 3; do ./target/release/jepa-cli verify-all ./artifacts; sha256sum artifacts/telemetry.json; done
# Mỗi lần: PASS=7, FAIL=0
# SHA file thô (đổi do wall_clock_ms):
e32b339341b27cf286bbf3053161dd70d207767f92af242d3b03d3f96db0b543
a5cd090f1a17503a2e8cc5c0af838c8b4c9de772f758b44624c64613c0321073
50553f5858920914f79dbdfb6a1c19c28f230d3f3ea06bed9849d3e5dd868d10
# SHA metrics-only (canonical, 3 lần đều bằng nhau):
42907... (kể cả schema_version) → chuẩn canonical dùng cho CLAIMS.md:
f303476338a5f87ad1fa5effa8f009c7cdf62e065ae7feedd491e08a9075ebd0
f303476338a5f87ad1fa5effa8f009c7cdf62e065ae7feedd491e08a9075ebd0
f303476338a5f87ad1fa5effa8f009c7cdf62e065ae7feedd491e08a9075ebd0
```

Khớp `f303476338a5f87a…` đã ghi trong `CLAIMS.md:59`, `README.md:28` và hub `CLAIMS.md:740`. File SHA `38831b33f41e01d1…` = `git show HEAD:artifacts/telemetry.json | sha256sum` cũng khớp satellite. (Đã hoàn nguyên 2 file `artifacts/telemetry.json`, `docs/studio_data.json` sau khi chạy lệnh sinh lại để không làm bẩn worktree.)

**AC-04 liên nền tảng:** máy QA chỉ có Linux, không có Android/Termux để chạy `sha256sum` trực tiếp → **không tự xác nhận trực tiếp** (issue #5). Bằng chứng gián tiếp: RNG thuần số học không libm + golden bit test + release matrix ubuntu/macos/windows thành công (§6). Không cần fallback integer fixed-point.

---

## 2. AC-05 / AC-06 / AC-07 · Studio v8

```bash
$ grep -o 'data-v="[^"]*"' docs/index.html | sort -u
data-v="claims"
data-v="curve"
data-v="mask"
data-v="planner"
data-v="spectrum"
data-v="train"
data-v="video"                      # đúng 7
$ grep -c 'role="tabpanel"' docs/index.html    # 7
# 5 id cũ v-mask, v-train, v-spectrum, v-planner, v-video giữ nguyên (aria-controls/id)
# data-v của 5 tab cũ cũng giống hệt v7.0.0
$ grep -icE 'cdn|unpkg|jsdelivr|https?://' docs/index.html   # 0
$ grep -c '^## ' docs/company/jepa-v8-design.md              # 10 (>=7)
$ grep -icE 'cdn|unpkg|jsdelivr' docs/company/jepa-v8-design.md  # 0
```

`data-v` dùng tên ngắn (`mask`, …), còn tiền tố `v-` nằm ở `id`/`aria-controls` của panel — đúng tương thích v7.0.0, chỉ khác cách diễn đạt của AC-07.

```bash
$ python3 scripts/generate_studio_data.py && sha256sum docs/studio_data.json
wrote docs/studio_data.json (schema 8.0.0, source 8.0.0, sha f303476338a5f87a…)
7d6e4df016a72c5a5bb3a41d5de3ae744bcfb135c3b79800d49c5384cd001689  docs/studio_data.json
$ python3 scripts/generate_studio_data.py && sha256sum docs/studio_data.json
7d6e4df016a72c5a5bb3a41d5de3ae744bcfb135c3b79800d49c5384cd001689  docs/studio_data.json
$ python3 -c "import json; d=json.load(open('docs/studio_data.json')); print(sorted(d))"
['SJ-1','SJ-1b','SJ-2','SJ-3','SJ-4','SJ-5','budget_ablation','claim_ledger_checks',
 'claims','evidence_status','meta','metric_isolation','planning_curve','schema_version',
 'seeds','sj1b_cca','sj4_bootstrap_ci','sj4_exploratory','source_schema_version',
 't13','t14','task_ids','tasks','telemetry_sha256','true_evaluation']
# sj4_bootstrap_ci: angle_mean=0.8286345, ci95=[0.7168023,0.94229144],
#   null_in_ci=true, beat_null_fraction=0.44 (50 seed, 2000 resamples)
# planning_curve: open=[0.6,0.8,1.0], mpc=[0.8,0.8,0.8], oracle=[1,1,1]
```

> **Issue #2 (medium-thấp):** `docs/studio_data.json` nhúng nguyên `tasks` kèm `wall_clock_ms` (dòng 374–667), nên SHA **file** của studio_data chỉ lặp lại khi `artifacts/telemetry.json` cố định. CI (`ci.yml:18-24`) sinh lại telemetry trước rồi mới sinh studio_data → file studio_data sẽ khác committed dù `telemetry_sha256` (metrics-only) không đổi. Nên bỏ `wall_clock_ms` khỏi `tasks` trong studio_data để AC-06 đúng cả sau khi regenerate telemetry.

```bash
$ python3 -m unittest discover -s tests -v
Ran 9 tests in 0.575s — OK  # gồm test_studio_data_deterministic, test_studio_data_keys_and_values, test_studio_static

$ clang --target=wasm32 -nostdlib -O3 -Wl,--no-entry -Wl,--export-all \
    -o jepa_studio_qa.wasm wasm/jepa_studio.c
# build thành công; SHA khác committed (cc144c46… vs a4e2e724…) do môi trường clang,
# nhưng node smoke trên CẢ HAI file cho output giống hệt:
$ node -e "const fs=require('fs');WebAssembly.instantiate(fs.readFileSync('docs/jepa_studio.wasm')).then(({instance})=>{const e=instance.exports;e.seed(123n);const p=e.mask_sample(6,4),b=e.mem_base(),m=new Uint8Array(e.memory.buffer);let t=0,c=0;for(let i=0;i<36;i++){t+=m[b+p+i];c+=m[b+p+36+i]}console.log('target',t,'context',c,'cem',e.cem_step(-2,.5,25,64))})"
target 16 context 20 cem 0.45151519775390625
```

---

## 3. AC-08 / AC-09 · Schema, 7/7 gate, paper, verdict & drift

```bash
$ python3 -c "import json; print(json.load(open('artifacts/telemetry.json'))['schema_version'])"
8.0.0
$ head -1 CLAIMS.md            # # Claims Ledger — jepa-neuralese v8.0.0
$ head -1 REPRO.md             # # REPRO — jepa-neuralese v8.0.0
$ grep -m1 '^## \[' CHANGELOG.md  # ## [v8.0.0] — 2026-12-25
$ ./target/release/jepa-cli verify-all ./artifacts | grep -c ' PASS'   # 7
$ ./target/release/jepa-cli verify-all ./artifacts | grep -c ' FAIL'   # 0
$ python3 scripts/generate_paper_tables.py && python3 -m unittest discover -s tests
wrote paper/tables.tex with 15 tasks ; Ran 9 tests ... OK  # test_paper_tables_match_telemetry PASS
```

CI `.github/workflows/ci.yml:23-26` sinh `studio_data.json` rồi chạy unittest có `test_studio_data_keys_and_values` đối chiếu `telemetry_sha256` + `task_ids` + `source_schema_version` với `artifacts/telemetry.json` → tương đương kiểm khớp, dù không có bước diff trực tiếp (chấp nhận được).

**Verdict SJ-1..5 so với `git show v7.0.0:CLAIMS.md`:** y hệt, không đảo/xoá.
- SJ-1/SJ-2/SJ-3 `verified`; SJ-1b **Ủng hộ yếu trên toy** (`3.954` vs `3.988`, gap `0.035`); SJ-4 **Bị bác bỏ (50 seed)** (`angle_mean=0.829`, `CI95=[0.717,0.942]` chứa null `0.795`, `beat_null_fraction=0.44`); SJ-5 metric ρ không có lợi thế nhưng EDMD lifted + CEM `192×10` đạt **1.0 = oracle** (`0.6→0.8→1.0`).

**Bảng drift v7.0.0 → v8.0.0** (so sánh toàn bộ 15 task / mọi metric; 24 metric đổi):

| Nhóm | Số metric | Trước → Sau | Đã báo cáo | Đổi verdict? |
|------|-----------|-------------|------------|--------------|
| `T1.vit_*` (T1-ViT) | 6 | `vit_er_mean 1.0674344 → 1.3514278`; `vit_er_std 0.0307122 → 0.3875386`; `vit_probe_mean 0.296 → 0.33900002`; `vit_probe_std 0.0520961 → 0.0611882`; `vit_invariance_mean 0.4096634 → 0.3829003`; `vit_invariance_std 0.1162936 → 0.0881282` | **Có, đầy đủ**: `CLAIMS.md:10,29,59`, `NEGATIVE_RESULTS.md:66-70`, `CHANGELOG.md:22`, `README.md:28,65,99`, studio_data `limits`, hub `CLAIMS.md:740`. Giải thích: phương sai hỗn loạn 5-seed của `VitLite`, escape rate 3/25 = 12% ở cả v7 và v8, Welch `p≈0.76` — không phải cải tiến kiến trúc | **Không.** T1-ViT vẫn là negative result (probe ≈ chance, ER thấp / phương sai lớn); SJ-1..5 giữ nguyên |
| Các metric còn lại (T1 JEPA/MAE/SimCLR, T2, T3, T5, T9) | 18 | sai số nhỏ nhất ~1e-9, lớn nhất `1.79e-5` (`T9.rho_gap_std`, `T9.learned_rho_sum_top4_std`), `T2.effective_rank_mean 4.989968 → 4.9899716` | Ngầm định trong disclosure ULP/drift v8; không làm đổi chữ số làm tròn trong CLAIMS (`4.99`, `3.954` vs `3.988`, `0.035`) | **Không** |

> **Issue #1 (medium):** dù drift T1-ViT được báo đúng và đầy đủ ở CLAIMS/NEGATIVE_RESULTS/CHANGELOG/README/hub, **văn bản rời rạc vẫn giữ số v7**: `paper/main_jepa_neuralese.tex:447-448` viết `probe 0.296` và `effective rank 1.067` (mâu thuẫn với `paper/tables.tex:25,29` = `1.3514` / `0.3390` sinh từ telemetry 8.0.0), và `docs/telemetry.json` vẫn là **schema `7.0.0`** với metric v7 (brief §2 liệt kê cả hai là sản phẩm bàn giao v8). Ngoài ra `docs/company/jepa-v8-gap-report.md:66,121` và `docs/company/jepa-v8-design.md:120` trích số v7 không gắn nhãn baseline. Không đổi verdict nhưng vi phạm AC-08 "mọi số trong docs khớp artifact" → cần đồng bộ ở T8.

---

## 4. AC-10 · Audit phạm vi & 5 file của workstream khác

```bash
$ git status --porcelain          # tại lúc bắt đầu & kết thúc review (KHÔNG sửa/commit/xoá):
 M crates/jepa-bench/src/tasks.rs
 M crates/jepa-bench/tests/bench.rs
 M crates/jepa-world/src/envs.rs
 M crates/jepa-world/src/planner.rs
 M crates/jepa-world/tests/world.rs
```

**Đánh giá:** đây là workstream tách `predicted_success()` (tiêu chí lịch sử `final_cost < 0.3`, được `task_t5..T10` dùng để giữ nguyên metric v8) khỏi `success` thật (`env.simulate(&best_actions) < 0.2`), kèm metadata `success_metric` và test mới `cem_success_requires_reaching_the_simulated_goal`. `cargo test --release` vẫn xanh (27/27, thêm đúng 1 test mới); `predicted_success()` tương đương bitwise với biểu thức `success` cũ nên **metrics-only SHA v8 không đổi** (`f3034763…` như §1), không đụng `rng.rs`, `studio_data`, `paper`, `CLAIMS`. Tuy nhiên worktree không sạch → AC-11 (`git status --porcelain` trống) sẽ fail nếu T8 commit/tag ngay; cần phối hợp với workstream kia (issue #4).

```bash
$ git diff --name-only v7.0.0..HEAD | wc -l     # 16
$ git diff --name-only v7.0.0..HEAD | grep -E 'current\.md|PHASE0\.md|bench/'   # 0 dòng
# Hub song-nguyet.github.io: git diff --name-only → trống (0 tracked diff),
#   grep -c 'v8.0.0' CLAIMS.md = 1 (dòng 740, satellite mang SHA mới);
#   có 3 path untracked của Phase 0: bench/causal_relay_16_artifacts/,
#   bench/causal_relay_17_artifacts/, docs/company/brief-2026-12-26.md — không phải v8 tạo.
```

---

## 5. CI / Release v8.0.0

```bash
$ gh run list --repo song-nguyet/jepa-neuralese --limit 5
completed success  release(v8.0.0): ...  JEPA-Neuralese Release — PDF & multi-OS binaries  v8.0.0  51724626444
completed success  release(v8.0.0): ...  JEPA-Neuralese CI                                  main    51723744108
completed success  pages build and deployment                                                main    51723743170
completed success  release(v8.0.0): ...  JEPA-Neuralese CI (PR)                             release/v8.0.0 51723410370
completed failure  release(v8.0.0): ...  JEPA-Neuralese CI (PR)                             release/v8.0.0 51723157947
$ gh run view 51724626444 --json jobs
# paper success; binaries (ubuntu-latest) success; binaries (macos-latest) success;
# binaries (windows-latest) success; release success
$ gh release view v8.0.0 --json assets
# JEPA_Neuralese_Paper.pdf, jepa-cli, jepa-cli.exe, jepa-cli.d — đã uploaded
```

---

## 6. Danh sách issues & kết luận

| # | Mức | Mô tả | Khuyến nghị (T8, QA không tự sửa) |
|---|-----|-------|-----------------------------------|
| 1 | medium | `paper/main_jepa_neuralese.tex:447-448` và `docs/telemetry.json` (schema 7.0.0) lệch với telemetry 8.0.0 / drift T1-ViT; vài số v7 trong v8 gap/design docs không gắn nhãn baseline | Cập nhật prose paper + `cp artifacts/telemetry.json docs/telemetry.json`, gắn nhãn "v7 baseline" cho gap/design |
| 2 | medium | `docs/studio_data.json` nhúng `wall_clock_ms` → SHA file không ổn định qua regenerate telemetry của CI | Loại `wall_clock_ms` khỏi `tasks` trong generator trước khi ghi studio_data |
| 3 | low | Lệnh grep tĩnh AC-02 cho 1 dòng false-positive do chuỗi cấm nằm trong test `determinism_no_libm` | Giữ test (đã chặn đúng); sửa công thức lệnh AC-02 nếu dùng làm gate |
| 4 | low | 5 file modify chưa commit của workstream khác làm worktree bẩn, dù không đổi v8 metrics | Chờ/điều phối workstream trước khi commit/tag (`AC-11`) |
| 5 | low | AC-04 chưa xác nhận trực tiếp `sha256sum` trên Android/Termux (môi trường QA chỉ Linux) | Ghi nhận bằng chứng gián tiếp: RNG không libm + golden bit + matrix ubuntu/macos/windows; nếu có thiết bị Termux, chạy thêm 1 lần đối chiếu |
| 6 | low | `README.md:28` ghi "26 Rust tests" trong khi worktree hiện chạy 27 (do 1 test mới của workstream kia) | Cập nhật số test sau khi worktree sạch |

**Kết luận:** `approved: true`, `score: 4/5`, `issues: 6`. Mọi tiêu chí lõi của T3–T6 đạt; SJ-1..5 không đổi; drift T1-ViT đã được công khai đầy đủ với giải thích thống kê hợp lý. Hai issue medium (đồng bộ docs/paper + embedded `wall_clock_ms`) và dọn worktree phải được xử lý ở T8 trước phát hành cuối.
