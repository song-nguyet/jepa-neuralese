# Đặc tả Live Studio v8.0.0 — Determinism & Claim Observatory

> **Historical snapshot (v8.0.0).** Several metrics and claims below were later corrected in v8.0.3–v10.0.0 (planner start-state fix, real gravity pendulum, oracle CEM, held-out evaluation, 20 seeds, CartPole T15, SpringMass T16). See current `CLAIMS.md`, `artifacts/telemetry.json`, and `CHANGELOG.md`.


- Ngày: 2026-12-24 · Designer: Hà · Nhiệm vụ: T4 (phụ thuộc T1, T2)
- Nguồn: `docs/company/jepa-v8-brief.md`, `evolution/pending/jepa-neuralese-v8.md`
- Baseline: `docs/index.html` (5 tab), `artifacts/telemetry.json` (schema `7.0.0`, 15 task `T1..T14`), `CLAIMS.md` (SJ-1..5)
- Đối tượng triển khai: T5 (`scripts/generate_studio_data.py`, `docs/studio_data.json`, `docs/index.html`, `wasm/jepa_studio.c` nếu cần)

---

## 1. Nguyên tắc thiết kế & ranh giới

1. **Tương thích ngược tuyệt đối:** giữ nguyên 5 nút/id cũ `v-mask`, `v-train`, `v-spectrum`, `v-planner`, `v-video` cùng nhãn và hành vi; chỉ **bổ sung** 2 tab mới `v-claims` và `v-curve`. Cơ chế chuyển tab hiện tại `document.getElementById('v-' + btn.dataset.v)` được giữ nguyên.
2. **Mọi số có nguồn:** Studio v8 không tự tính số khoa học mới và không hiển thị số nháp. Mọi giá trị hiển thị đi qua một trong ba nguồn: `docs/studio_data.json` (sinh tất định từ `artifacts/telemetry.json` + `CLAIMS.md`), output trực tiếp của `docs/jepa_studio.wasm` (mask/tube/CEM tương tác), hoặc hằng thiết kế giao diện (kích thước lưới, breakpoint, tỉ lệ tương phản). Không dùng số không truy được tới artifact.
3. **Không đổi kết luận khoa học:** nhãn verdict lấy nguyên văn từ `CLAIMS.md` — SJ-1/SJ-2/SJ-3 `verified`, SJ-1b `Ủng hộ yếu trên toy`, SJ-4 `Bị bác bỏ (50 seed)`, SJ-5 `metric ρ không có lợi thế; planning 1.0 = oracle`. Tab 6 là nơi **quan sát** các verdict này, không phải nơi "sửa" hay diễn giải lại. Không chọn xấp xỉ Gauss hay ngưỡng hiển thị để làm SJ-4 vượt null (anti-p-hacking).
4. **Hoạt động hoàn toàn offline:** mở được bằng `file://`, không tải script, stylesheet, font hay hình từ miền ngoài, không dùng thư viện dựng biểu đồ. Font là `system-ui, -apple-system, sans-serif`; mọi biểu đồ tự vẽ bằng `<canvas>` 2D hoặc HTML/CSS thuần thường, dữ liệu đọc từ tệp tương đối `studio_data.json` (và `telemetry.json` cho tương thích título v1.1). Không có URL tuyệt đối trong mã Studio.
5. **Không phụ thuộc mới:** không crate Rust, không gói Python, không GPU, không mạng trong benchmark.

---

## 2. Hệ màu, typography & token

Giữ nguyên bảng màu hiện hữu của `docs/index.html`; không thêm màu mới cho dữ liệu khoa học.

| Token | Giá trị | Vai trò trong v8 |
|-------|---------|------------------|
| `--bg` | `#070b14` | Nền trang |
| `--panel` / `--panel2` | `#0f1628` / `#151f38` | Khung tab / ô stats, toolbar |
| `--border` | `#25355c` | Viền card, trục, lưới |
| `--text` | `#eef4ff` | Chữ chính, nhãn giá trị |
| `--muted` | `#8ea4d2` | Tiêu đề card, chú thích |
| `--emerald` | `#34d399` | `verified`, open-loop đạt 1.0, context mask |
| `--cyan` | `#38bdf8` | Đường oracle / tham chiếu, khung active, kNN |
| `--amber` | `#fbbf24` | Cảnh báo, CI chứa null, mục tiêu planner |
| `--coral` | `#f87171` | `rejected`, target mask, vùng CI bác bỏ |
| `--violet` | `#a78bfa` | `Ủng hộ yếu trên toy`, receding-horizon MPC |

**Tương phản (tính trên nền card `#0a0f1d`, mọi giá trị ≥ 4.5:1, đạt WCAG AA cho chữ thường):** `--text` 17.31, `--amber` 11.45, `--emerald` 9.94, `--cyan` 8.92, `--muted` 7.64, `--violet` 7.02, `--coral` 6.91.

**Typography:** `system-ui`; h1 `15.5px/800`; tiêu đề card `11.5px/700`; nhãn trục và số trên canvas `10–11px/600` (vẽ `system-ui`, không dùng font tải ngoài); chú thích `11px/1.5`. Không dùng màu làm tín hiệu duy nhất (xem §9).

---

## 3. Bố cục responsive (mobile / desktop)

```
DESKTOP  ≥ 900px                         MOBILE  ≤ 640px
┌─────────────────────────────────────┐  ┌───────────────────────┐
│ .top: title + pill v8.0.0 + status  │  │ .top (wrap 2 dòng)    │
├──────┬────┬────┬────┬────┬────┬────┤  ├─────────┬─────────────┤
│ 1    │ 2  │ 3  │ 4  │ 5  │ 6  │ 7  │  │ 1 · Mask│ 2 · Train   │
│ nav 7 cột (repeat(7,1fr))           │  ├─────────┼─────────────┤
├──────────────────┬──────────────────┤  │ 3 · Spec│ 4 · Planner │
│ .split 1fr 1fr   │ .split 1fr 1fr   │  ├─────────┼─────────────┤
│ canvas / card    │ canvas / card    │  │ 5 · Video│ 6 · Claims  │
├──────────────────┴──────────────────┤  ├───────────────────────┤
│ .stats 4 cột · .note · .toolbar     │  │ 7 · Planning Curve    │
└─────────────────────────────────────┘  ├───────────────────────┤
                                         │ .split 1 cột          │
                                         │ canvas 100% chiều rộng│
                                         │ .stats 2 cột (≤520px) │
                                         └───────────────────────┘
```

- **Nav:** desktop `grid-template-columns:repeat(7,1fr)` với nhãn rút gọn (`1 · Mask`, `2 · Train`, `3 · Spectrum`, `4 · Planner`, `5 · Video`, `6 · Claims`, `7 · Curve`) và `title`/`aria-label` mang tên đầy đủ; ≤ 900px chuyển `repeat(2,1fr)` + nút 7 chiếm `grid-column:1 / -1`; ≤ 420px vẫn 2 cột, nút tối thiểu `44px` chiều cao để chạm ngón tay.
- **Canvas:** giữ `width`/`height` nội tại (ví dụ `300×220`, `300×240`, `320×160`), CSS `width:100%; height:auto`, không vượt khung; vẽ lại theo `devicePixelRatio` khi cần sắc nét chữ. Vùng biểu đồ tab 6/7 dùng `width=640 height=320` để đủ chỗ nhãn trên desktop, co đều trên mobile (chữ ≥ 10px sau khi co → với mobile hạ `font` xuống tối thiểu 10px bằng cách vẽ lại theo chiều rộng thực thay vì chỉ scale CSS).
- **Toolbar:** `flex-wrap:wrap`, nhãn và `pill` tự xuống dòng; không thanh ngang cuộn bắt buộc.
- **Stats:** `repeat(4,1fr)` desktop → `repeat(2,1fr)` ≤ 520px; mỗi ô có `.v` (giá trị) + `.k` (nhãn đầy đủ kèm đơn vị/task).
- **Bảng (`<table>`):** bọc trong `div` có `overflow-x:auto`, `<th scope="col">`, không cắt cột số.
- **Trạng thái tải:** `#status` báo `telemetry v8.0.0 · studio_data v8.0.0 ready · wasm ready`; nếu `fetch` tệp tương đối lỗi (một số trình duyệt chặn `file://`), hiện banner giải thích kèm lệnh khởi chạy local trong `REPRO.md`, không hiển thị số 0 giả.
- **Chuyển động:** không hiệu ứng nặng; tôn trọng `@media (prefers-reduced-motion: reduce)`.

---

## 4. Điều hướng 7 tab & ánh xạ id

| # | `data-v` | `id` | Nhãn desktop / mobile | Nội dung chính | Nguồn |
|---|----------|------|-----------------------|----------------|-------|
| 1 | `mask` | `v-mask` | `1 · Mask Painter` / `1 · Mask` | I-JEPA multi-block mask tương tác | WASM `mask_sample` |
| 2 | `train` | `v-train` | `2 · Train Replay` / `2 · Train` | T1, T2 biểu diễn học được | `studio_data.t1`, `t2` |
| 3 | `spectrum` | `v-spectrum` | `3 · Canonical Spectrum` / `3 · Spectrum` | SJ-1/SJ-2/SJ-3 (T4), SJ-1b (T9), phổ ρ | `studio_data.t4`, `t9`, `t6`, `t7` |
| 4 | `planner` | `v-planner` | `4 · Planner` / `4 · Planner` | Pendulum CEM trực tiếp + T5 so sánh 5 planner | WASM `cem_step`; `studio_data.t5` |
| 5 | `video` | `v-video` | `5 · Video Tube` / `5 · Video` | Tube mask V-JEPA-lite (T3) | WASM `tube_sample`; `studio_data.t3` |
| 6 | `claims` | `v-claims` | `6 · Claims & Statistics` / `6 · Claims` | **MỚI** · vòng tròn verdict SJ-1..5 + CI bootstrap SJ-4/T13 | `studio_data.claims`, `t13` |
| 7 | `curve` | `v-curve` | `7 · Planning Curve` / `7 · Curve` | **MỚI** · đường cong T14 `0.6 → 0.8 → 1.0 = oracle`, open-loop vs receding | `studio_data.t14`, `t12`, `t11`, `t10` |

Giữ nguyên `.nav button` + `.view` và thuộc tính `data-v`; thêm `role="tablist"` trên `.nav`, `role="tab"` / `aria-selected` trên nút, `role="tabpanel"` / `aria-labelledby` trên `.view`; chuyển tab bằng Enter/Space và mũi tên trái/phải (xem §9).

---

## 5. Text sketch — 5 tab hiện hữu (giữ nguyên id)

### Tab 1 · `data-v="mask"` · `id="v-mask"`

```
┌ Toolbar: [Ngẫu nhiên (seed)] [Xoá]  Grid [6]  Blocks [4]  pill: target 0 · context 0 ┐
├─ .split ────────────────────────────────┬────────────────────────────────────────────┤
│ CARD "Multi-block mask"                 │ CARD "Chú thích"                           │
│ ┌─────────────────────────────────────┐ │ I-JEPA: 4 target 15–20%, 1 context 85–100% │
│ │ ░░░░▒▒▒▒░░░░  ▒ = context (emerald) │ │ chồng lấn bị loại; predictor đoán latent  │
│ │ ░░▒▒▓▓▓▓▒▒░░  ▓ = target  (coral)   │ │ patch, không tái tạo pixel.                │
│ │ ░░▒▒▓▓▓▓▒▒░░  ░ = bỏ qua            │ │ Nguồn seed: PCG32 trong WASM.              │
│ └─────────────────────────────────────┘ │                                            │
└─────────────────────────────────────────┴────────────────────────────────────────────┘
```
- `mask-canvas` + `mask-count`: nguồn **runtime** `wasm/jepa_studio.c` → `docs/jepa_studio.wasm` (`mask_sample`, `mem_base`); JS fallback giữ nguyên quy tắc hiện tại; **không** đọc `studio_data.json` (không có số telemetry trong tab này). Chú thích giữ nguyên văn bản `docs/index.html` hiện tại.

### Tab 2 · `data-v="train"` · `id="v-train"`

```
┌ Toolbar: pill "Đường cong phát lại từ artifacts/telemetry.json" · pill "seed = 0..4" ┐
├─ .split ────────────────────────────────┬────────────────────────────────────────────┤
│ CARD "Chất lượng biểu diễn (T2)"        │ CARD "Bảng chỉ số collapse"                │
│  bar  linear probe 0.698  (emerald)     │  chỉ số            mean      std           │
│  bar  kNN          1.000  (cyan)        │  linear probe     0.6980  ±0.1648         │
│  bar  eff. rank/16 0.312  (violet)       │  kNN              1.0000  ±0.0000         │
│  bar  spec entropy 0.578  (amber)       │  effective rank   4.9900  ±0.5197         │
│                                         │  collapse entropy 1.6015  ±0.1108         │
├─────────────────────────────────────────┴────────────────────────────────────────────┤
│ CARD (bổ sung) "T1 · invariance & probe theo phương pháp"                            │
│  JEPA 0.713 / probe 0.890 · MAE 0.717 / 0.821 · SimCLR 0.725 / 0.885 · ViT 0.410/0.296│
└──────────────────────────────────────────────────────────────────────────────────────┘
```
- `train-canvas`: `studio_data.t2.linear_probe_mean`, `knn_mean`, `effective_rank_mean`, `collapse_entropy_mean` (hai giá trị cuối chia cho `16` và `ln(16)` như mã hiện tại).
- `train-table`: `studio_data.t2.table.linear_probe`, `knn`, `effective_rank`, `collapse_entropy` (mỗi phần `{mean, std}`) + `t2.diverged_count`.
- `t1-compare` (mới): `studio_data.t1.methods[].invariance_mean`, `probe_mean`, `vit_er_mean`.
- Ghi chú cuối tab giữ nguyên, bổ sung dòng "mọi số đối chiếu tại `docs/studio_data.json` ← `artifacts/telemetry.json`".

### Tab 3 · `data-v="spectrum"` · `id="v-spectrum"`

```
┌ Toolbar: pill "ρₖ = canonical correlations (SJ-1)" ┐
├─ .split ────────────────────────────┬───────────────────────────────────────────────┤
│ CARD "Phổ canonical · T4"           │ CARD "Giải thích SJ-1 / SJ-2 / SJ-3"          │
│  ρ₁ 0.9991 (emerald)                │ (giữ nguyên văn bản hiện tại)                 │
│  analytic 0.9950 (cyan)             │ + SJ-1b: learned 3.9537 vs oracle 3.9883      │
│  1−err 0.9958 (amber)               │   gap 0.0346 → Ủng hộ yếu trên toy (T9)       │
├─────────────────────────────────────┴───────────────────────────────────────────────┤
│ .stats (4 ô): ρ leading 0.9991 · lỗi 0.42% · SJ-3 gate PASS · effective rank 4.99   │
│ CARD (bổ sung) "ρ phân hoá nhưng planner không thắng (T6/T7/T8/T10)"                │
│  T6 gap 0.1489 (ρ₁ 0.9988 / ρ₂ 0.8498) · T7 ρ₁ 0.9996 / ρ_last 0.9493 · success 0.2 │
└─────────────────────────────────────────────────────────────────────────────────────┘
```
- `spec-canvas`: `studio_data.t4.rho_leading_mean`, `analytic_rho`, `relative_error_mean` (vẽ `1 - relative_error_mean`).
- `spec-stats`: `studio_data.t4.rho_leading_mean`, `t4.relative_error_mean`, `t4.sj3_gate_pass`, `t2.effective_rank_mean`.
- `sj1b-strip`: `studio_data.t9.learned_rho_sum_top4_mean`, `oracle_rho_sum_top4_mean`, `rho_gap_mean`.
- `rho-ablation`: `studio_data.t6.rho_leading_mean`, `t6.rho_second_mean`, `t6.spectral_gap_mean`, `t7.rho_leading_mean`, `t7.rho_last_mean`, `t8.spectral_lifted_success_mean`, `t10.uniform_success_mean`, `t10.sj5_rho_success_mean`.

### Tab 4 · `data-v="planner"` · `id="v-planner"`

```
┌ Toolbar: [Chạy CEM]  Horizon [25]  pill: chưa chạy / final cost … ┐
├─ .split ────────────────────────────────┬────────────────────────────────────────────┤
│ CARD "Pendulum · kéo để đổi mục tiêu"  │ CARD "Bản đồ năng lượng latent (heatmap)"   │
│   ○ trục · ● mục tiêu (amber)          │   ▒▒▓▓██ gradient năng lượng               │
│   ● trạng thái (cyan) —─ rollout (emerald)│ kéo chuột trên canvas trái để đổi goal   │
├─────────────────────────────────────────┴────────────────────────────────────────────┤
│ CARD "T5 · 5 planner cùng ngân sách CEM 24 mẫu × 3 vòng"                             │
│  H5  ▌▌▌▌ Random/Pixel/Mlp/Spectral/Eigen 0.4 · Oracle 0.4                            │
│  H25 ▌▌▌▌ Random/Pixel/Mlp/Spectral/Eigen 0.2 · Oracle 1.0 (cyan)                     │
└──────────────────────────────────────────────────────────────────────────────────────┘
```
- `plan-canvas`, `heat-canvas`, `plan-out`: **runtime** `wasm/jepa_studio.c` (`cem_step`) + tương tác chuột; giữ nguyên logic v1.1.
- `plan-compare` (mới): `studio_data.t5.planners[].h5_success_mean`, `h25_success_mean`, `h5_cost_mean`, `h25_cost_mean` (kèm `_std` khi hover/bảng phụ); nguồn `artifacts/telemetry.json` `T5.<Planner>_H{5,25}_{success,cost}_{mean,std}`.
- Chú thích SJ-5 giữ nguyên: spectral ≈ MLP, không ủng hộ giả thuyết metric ρ trên task đồ chơi này.

### Tab 5 · `data-v="video"` · `id="v-video"`

```
┌ Toolbar: [Tube masking (WASM)]  Frames [4]  pill: target … · context … · 4 frames ┐
├─ .split ────────────────────────────────┬────────────────────────────────────────────┤
│ CARD "Tube mask · mỗi khung 4×4"        │ CARD "T3 (v1.1) + số telemetry"            │
│  [f0][f1][f2][f3]  ▓ target / ▒ context │ future latent MSE 2.250 ± 0.555           │
│  ▓ cố định một vùng không gian mọi khung │ linear probe 0.391                         │
└─────────────────────────────────────────┴────────────────────────────────────────────┘
```
- `tube-canvas`, `tube-count`: **runtime** `wasm/jepa_studio.c` (`tube_sample`).
- `tube-note`: `studio_data.t3.future_latent_mse_mean`, `future_latent_mse_std`, `linear_probe_mean`, `linear_probe_std` (thay việc đọc trực tiếp `telemetry` để mọi tab dùng chung một nguồn).

---

## 6. Text sketch — Tab 6 `Claims & Statistics` (`data-v="claims"`, `id="v-claims"`)

Mục tiêu: một màn hình duy nhất cho phép người tái lập thấy **verdict đã settle** và **lý do thống kê SJ-4 bị bác bỏ**, không thêm diễn giải mới.

```
┌ Toolbar: pill "CLAIMS.md · SJ-1..5"  pill "T13 · 50 seed · 2000 bootstrap resamples" ┐
├─ HÀNG 1: .claims-grid (desktop 6 cột / mobile 2 cột) ───────────────────────────────┤
│  ┌───────┐ ┌───────┐ ┌───────┐ ┌───────┐ ┌───────┐ ┌───────┐                       │
│  │  ✓    │ │  ≈    │ │  ✓    │ │  ✓    │ │  ✗    │ │  ◆    │                       │
│  │SJ-1   │ │SJ-1b  │ │SJ-2   │ │SJ-3   │ │SJ-4   │ │SJ-5   │                       │
│  │verified││yếu toy││verified││verified││bị bác ││không ρ│                       │
│  │đại số │ │gap .035││ER 4.99│ │err .42%││44%    │ │plan 1.0│                       │
│  └───────┘ └───────┘ └───────┘ └───────┘ └───────┘ └───────┘                       │
│  vòng tròn = canvas tự vẽ: vòng ngoài theo verdict + biểu tượng ✓/≈/✗/◆ ở tâm      │
│  (màu + ký tự + nhãn chữ: không phụ thuộc màu, xem §9)                              │
├─────────────────────────────────────────────────────────────────────────────────────┤
│ HÀNG 2: .split — CARD "T13 · Bootstrap CI 95% của góc SJ-4" | CARD "Beat-null"        │
│                                                                                     │
│  trục góc [0.0 … 1.2]                          0.44 (44%) ███████████░░░░░ 50%     │
│       ├──────────[══════════●══════════]────────┤  ─── ngưỡng 0.50 (coral đứt nét)  │
│               0.717   ▲0.795  ●0.829   0.942     │  "44% < 50% → không vượt null"    │
│               └── CI95 = [0.717, 0.942] ──┘      │  n_seeds = 50                     │
│       ▲ null = 0.795 nằm TRONG CI (amber)        │  z_norm = 0.103 (có tín hiệu,     │
│       ● angle_mean = 0.829 (coral)               │            sai hướng)              │
│       vạch đứng = CI lo/hi (coral nét đậm)       │  verdict: Bị bác bỏ (50 seed)     │
│       dải nền = 2000 bootstrap resamples          │                                   │
├─────────────────────────────────────────────────────────────────────────────────────┤
│ HÀNG 3: CARD "Sổ tuyên bố (trích CLAIMS.md)" — bảng                                 │
│  ID    | Verdict                    | Bằng chứng (artifact field)      | Giới hạn     │
│  SJ-1  | verified                   | tests/spectral.rs::sj1_*         | f32 ±5e-3    │
│  SJ-1b | Ủng hộ yếu trên toy        | T9.rho_gap_mean = 0.035          | toy only     │
│  SJ-2  | verified                   | T2.effective_rank_mean = 4.99    | synthetic d16│
│  SJ-3  | verified                   | T4.relative_error_mean = 0.00416 | pendulum     │
│  SJ-4  | Bị bác bỏ (50 seed)        | T13.angle_mean = 0.829, CI95 …   | synthetic    │
│  SJ-5  | ρ không lợi thế / plan 1.0 | T11.*=0.6, T14.open_192x10=1.0   | đồ chơi      │
└─────────────────────────────────────────────────────────────────────────────────────┘
```

**Quy ước vẽ:**
- `claims-rings` (6 vòng: SJ-1, SJ-1b, SJ-2, SJ-3, SJ-4, SJ-5): vòng tròn màu `--emerald` + `✓` cho `verified`; `--violet` + `≈` cho `Ủng hộ yếu trên toy`; `--coral` + `✗` cho `Bị bác bỏ`; `--cyan` + `◆` cho `no_rho_advantage_oracle_planning`. Mỗi vòng có **nhãn chữ verdict bên dưới** và **số bằng chứng** lấy từ khóa tương ứng; không dùng blob màu không nhãn.
- `t13-ci` (canvas, trục tuyến tính `0..1.2` có tick `0.0, 0.2, …, 1.2`): vẽ dải CI nét đậm từ `ci95_lo` tới `ci95_hi`, chấm `angle_mean`, vạch tam giác `null_angle_mean`, nhãn số đầy đủ; thêm thanh ghi chú "null nằm trong CI = không loại bỏ được giả thuyết ngẫu nhiên". Không vẽ `±1σ` lên cùng trục nếu làm rối (để trong bảng phụ `angle_std`, `null_angle_std`).
- `t13-beat` (canvas thanh ngang): cột `beat_null_fraction = 0.44` so với đường ngưỡng đứt nét `beat_null_threshold = 0.50`; ghi chú rõ đây là tỉ lệ 50 seed thắng hướng ngẫu nhiên, **không** là p-value.
- **Không** thêm nút "chọn lại" / "lọc seed" / "tính lại CI" trên tab này: tránh biến nó thành công cụ p-hacking. Chỉ đọc và hiển thị.

**Nguồn từng biểu đồ tab 6:** xem bảng §8 (nhóm `claims` + `t13`).

---

## 7. Text sketch — Tab 7 `Planning Curve` (`data-v="curve"`, `id="v-curve"`)

Mục tiêu: Show rõ **đường cong ngân sách T14 `0.6 → 0.8 → 1.0 = oracle`** và **khác biệt open-loop vs receding-horizon (MPC ngắn hạn)**

```
┌ Toolbar: pill "T14 · LiftedModel (EDMD) · true environment"  pill "seeds 0..4" ┐
├─ CARD "Đường cong ngân sách CEM" (canvas 640×320, legend có đường nét + ký hiệu) ──┤
│  success_mean (true env)                                                        │
│  1.0 ┤ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─  ══ ORACLE 1.0 (cyan)│
│      │                                                 ●─── open-loop 1.0      │
│  0.8 ┤                         ●──────●───────────────┘  (emerald, nét liền, ○) │
│      │        ▲────────▲───────▲       ▲  receding / MPC 0.8 (violet, đứt nét, △)│
│  0.6 ┤  ●──────┘                                                               │
│      │  open-loop 0.6                                                          │
│  0.4 ┤                                                                         │
│  0.2 ┤                                                                         │
│  0.0 ┼────────────────────┬────────────────────┬────────────────────┬──────────│
│        24×3              96×6                192×10                            │
│        (samples×iters)                                                         │
│  thanh sai số ±std theo từng điểm (0.4899 / 0.4000 / 0.0000 open-loop)         │
├────────────────────── .split ────────────────────┬───────────────────────────────┤
│ CARD "Bảng T14 · open-loop vs receding"         │ CARD "Phân rã nguồn gap"      │
│  budget | open-loop | MPC(receding) | oracle     │  T12 Linear small/large 0.6   │
│  24×3   | 0.6±0.49  | 0.8±0.40      | 1.0        │  T12 Lifted small 0.6         │
│  96×6   | 0.8±0.40  | 0.8±0.40      | 1.0        │  T12 Lifted large 0.8         │
│  192×10 | 1.0±0.00  | 0.8±0.40      | 1.0        │  RMSE 1→25 bước 0.0058→0.0424 │
│                                                 │  T11 mọi planner 0.6 / 1.0    │
│                                                 │  T10 Uniform 0.2, ρ 0.4       │
└─────────────────────────────────────────────────┴───────────────────────────────┘
┌ CARD "Diễn giải (nguyên văn CLAIMS.md, không đổi)" ────────────────────────────────┐
│ Oracle-level planning đạt được: world model EDMD đủ chính xác; 192×10 CEM khép    │
│ khoảng cách. MPC ngắn hạn 0.8 ở mọi budget. Metric ρ không có lợi thế (SJ-5).     │
└────────────────────────────────────────────────────────────────────────────────────┘
```

**Quy ước vẽ:**
- Trục hoành là **thứ tự ba mức ngân sách** `24×3`, `96×6`, `192×10` (không phải tuyến tính theo số mẫu; ghi rõ nhãn `samples×iters` để tránh hiểu nhầm khoảng cách).
- Ba chuỗi có **màu + kiểu nét + ký hiệu riêng**: open-loop `--emerald` nét liền `○`; receding/MPC `--violet` nét đứt `△`; oracle `--cyan` nét chấm `◇` (đường ngang 1.0). Nhờ vậy đọc được ngay cả khi in đen trắng.
- OHLC/whisker từ `*_success_std`; giá trị `1.0` và `0.8` được gắn nhãn số trực tiếp tại điểm.
- Không vẽ đường "nội suy xuống 0.0" hay đường xu hướng ngoài ba điểm đo được; không thêm điểm T15.

**Nguồn từng biểu đồ tab 7:** xem bảng §8 (nhóm `t14`, `t12`, `t11`, `t10`).

---

## 8. Nguồn dữ liệu: khóa `docs/studio_data.json` đề xuất cho TỪNG biểu đồ

Tệp do `scripts/generate_studio_data.py` sinh tất định từ `artifacts/telemetry.json` + `CLAIMS.md`. **Quy tắc sinh:** mọi số lấy từ telemetry (không hardcode), mọi chuỗi verdict/giới hạn lấy từ `CLAIMS.md`; khóa dẫn xuất chỉ được tính từ các trường telemetry tương ứng. Cấu trúc顶层: `meta`, `claims`, `t13`, `t14`, `t1`..`t12`.

| Tab | Biểu đồ / thành phần | Khóa `docs/studio_data.json` | Nguồn thượng nguồn |
|-----|----------------------|------------------------------|--------------------|
| 1 | `mask-canvas`, `mask-count` | *(không dùng; runtime)* | `wasm/jepa_studio.c` → `mask_sample` |
| 2 | `train-canvas` | `t2.linear_probe_mean`, `t2.knn_mean`, `t2.effective_rank_mean`, `t2.collapse_entropy_mean` | `artifacts/telemetry.json` → `tasks.T2.metrics.*` |
| 2 | `train-table` | `t2.table.linear_probe.{mean,std}`, `knn.{mean,std}`, `effective_rank.{mean,std}`, `collapse_entropy.{mean,std}`, `t2.diverged_count` | `tasks.T2.metrics.{linear_probe,knn,effective_rank,collapse_entropy}_{mean,std}`, `diverged_count` |
| 2 | `t1-compare` | `t1.methods[].{name,invariance_mean,invariance_std,probe_mean,probe_std}`, `t1.vit_er_mean` | `tasks.T1.metrics.{jepa,mae,simclr,vit}_{invariance,probe}_{mean,std}`, `vit_er_mean` |
| 3 | `spec-canvas` | `t4.rho_leading_mean`, `t4.analytic_rho`, `t4.relative_error_mean` | `tasks.T4.metrics.rho_leading_mean`, `analytic_rho`, `relative_error_mean` |
| 3 | `spec-stats` | `t4.rho_leading_mean`, `t4.relative_error_mean`, `t4.sj3_gate_pass`, `t2.effective_rank_mean` | `tasks.T4.metrics.*`, `tasks.T2.metrics.effective_rank_mean` |
| 3 | `sj1b-strip` | `t9.learned_rho_sum_top4_mean`, `t9.oracle_rho_sum_top4_mean`, `t9.rho_gap_mean`, `claims["SJ-1b"].verdict` | `tasks.T9.metrics.*`; `CLAIMS.md` dòng SJ-1b |
| 3 | `rho-ablation` | `t6.{rho_leading_mean,rho_second_mean,spectral_gap_mean}`, `t7.{rho_leading_mean,rho_last_mean}`, `t8.spectral_lifted_success_mean`, `t10.{uniform_success_mean,sj5_rho_success_mean}` | `tasks.T6/T7/T8/T10.metrics.*` |
| 4 | `plan-canvas`, `heat-canvas`, `plan-out` | *(không dùng; runtime)* | `wasm/jepa_studio.c` → `cem_step` |
| 4 | `plan-compare` | `t5.planners[].{name,h5_success_mean,h25_success_mean,h5_cost_mean,h25_cost_mean,h5_success_std,h25_success_std}` | `tasks.T5.metrics.<Planner>_H{5,25}_{success,cost}_{mean,std}` (`Planner` ∈ `Random, PixelMpc, MlpMpc, SpectralMpc, EigenMpc, Oracle`) |
| 5 | `tube-canvas`, `tube-count` | *(không dùng; runtime)* | `wasm/jepa_studio.c` → `tube_sample` |
| 5 | `tube-note` | `t3.future_latent_mse_mean`, `t3.future_latent_mse_std`, `t3.linear_probe_mean`, `t3.linear_probe_std` | `tasks.T3.metrics.*` |
| **6** | `claims-rings` (SJ-1..5 + SJ-1b) | `claims["SJ-1"].{verdict,label,evidence,source}`, `claims["SJ-1b"].{verdict,label,learned_rho_sum_top4_mean,oracle_rho_sum_top4_mean,rho_gap_mean}`, `claims["SJ-2"].{verdict,label,effective_rank_mean,collapse_entropy_mean}`, `claims["SJ-3"].{verdict,label,relative_error_mean,sj3_gate_pass}`, `claims["SJ-4"].{verdict,label,angle_mean,ci95,beat_null_fraction}`, `claims["SJ-5"].{verdict,label,rho_no_advantage,planning_oracle_success}` | `CLAIMS.md` bảng `SJ-*` (verdict/giới hạn); `tasks.T2/T4/T9/T11/T13/T14.metrics.*` (số) |
| **6** | `t13-ci` (CI 95% bootstrap) | `t13.angle_mean`, `t13.angle_std`, `t13.ci95`, `t13.ci95_lo`, `t13.ci95_hi`, `t13.null_angle_mean`, `t13.null_angle_std`, `t13.null_in_ci`, `t13.n_seeds`, `t13.resamples`, `t13.verdict` | `tasks.T13.metrics.{angle_mean,angle_std,angle_ci95_lo,angle_ci95_hi,null_angle_mean,null_angle_std,n_seeds}`; `ci95=[lo,hi]`, `null_in_ci=lo≤null≤hi`; `resamples=2000` từ `CLAIMS.md` dòng T13 |
| **6** | `t13-beat` (tỉ lệ thắng null) | `t13.beat_null_fraction`, `t13.beat_null_threshold`, `t13.z_norm_mean`, `t13.z_norm_std`, `t13.verdict` | `tasks.T13.metrics.{beat_null_fraction,z_norm_mean,z_norm_std}`; ngưỡng `0.50` là định nghĩa "không tốt hơn ngẫu nhiên" trong `CLAIMS.md` SJ-4 |
| **6** | `claims-table` | `claims` (toàn bộ 6 phần tử, có `source`, `evidence`, `limitation`) | `CLAIMS.md` cột `Tuyên bố / Artifact field / Giới hạn / verdict` |
| **7** | `curve-open` (đường 0.6→0.8→1.0) | `t14.curve.labels`, `t14.curve.open_loop`, `t14.open_loop[].{budget,samples,iters,success_mean,success_std}` | `tasks.T14.metrics.open_{24x3,96x6,192x10}_success_{mean,std}` |
| **7** | `curve-receding` (MPC 0.8) | `t14.curve.receding`, `t14.receding[].{budget,samples,iters,success_mean,success_std}` | `tasks.T14.metrics.mpc_{24x3,96x6,192x10}_success_{mean,std}` |
| **7** | `curve-oracle` (đường 1.0) | `t14.curve.oracle`, `t14.oracle.{success_mean,success_std}` | `tasks.T14.metrics.oracle_success_{mean,std}` |
| **7** | `curve-table` | `t14.open_loop`, `t14.receding`, `t14.oracle` | như ba dòng trên |
| **7** | `curve-decomposition` | `t12.{linear_small_true_success_mean,linear_large_true_success_mean,lifted_small_true_success_mean,lifted_large_true_success_mean,lifted_rmse_1step,lifted_rmse_25step}`, `t11.{open_uniform_true_success_mean,open_rho_true_success_mean,mpc_uniform_true_success_mean,mpc_rho_true_success_mean,oracle_true_success_mean}`, `t10.{uniform_success_mean,sj5_rho_success_mean,precision_success_mean,oracle_success_mean}` | `tasks.T12.metrics.*`, `tasks.T11.metrics.*`, `tasks.T10.metrics.*` |

**Khóa cấp cao bắt buộc (để AC-06 kiểm được):** `claims` (có `SJ-1`, `SJ-1b`, `SJ-2`, `SJ-3`, `SJ-4`, `SJ-5`), `t13` (có `ci95`, `null_in_ci`, `beat_null_fraction`, `resamples`), `t14` (có `curve.labels=["24×3","96×6","192×10"]`, `curve.open_loop=[0.6,0.8,1.0]`, `curve.receding=[0.8,0.8,0.8]`, `curve.oracle=[1.0,1.0,1.0]`), `meta` (`schema_version="8.0.0"`, `telemetry_sha256`, `source_telemetry`, `source_claims`, `verify_all_gates=7`, `n_tasks=15`). Tất cả khóa `meta` cũng phải có nguồn (SHA đọc từ tệp telemetry phát hành / lệnh `sha256sum`, không tự bịa).

---

## 9. Khả năng truy cập tối thiểu

- **Nhãn rõ:** mọi canvas có `role="img"` + `aria-label` mô tả bằng chữ (ví dụ "CI 95% của góc SJ-4: [0.717, 0.942], chứa null 0.795, 44% seed thắng null"), kèm bảng HTML tương đương ngay bên cạnh hoặc bên dưới để đọc được bằng trình đọc màn hình và khi in.
- **Không chỉ dùng màu:** mỗi chuỗi trong tab 7 có màu + kiểu nét (liền/đứt/chấm) + ký hiệu (`○/△/◇`) + chú giải chữ; mỗi verdict trong tab 6 có màu + biểu tượng (`✓/≈/✗/◆`) + nhãn chữ; mask có chú giải `xanh = context · đỏ = target` giữ nguyên.
- **Tương phản:** mọi cặp chữ/nền dùng token §2 (đã kiểm ≥ 4.5:1 trên card); không đặt chữ màu lên nền có họa tiết dày.
- **Điều khiển bàn phím:** `.nav` là tablist; `Tab` đi vào nút active, `ArrowLeft`/`ArrowRight` (và `Home`/`End`) đổi tab, `Enter`/`Space` kích hoạt; phần tử active có `aria-selected="true"` và viền `--cyan` + nền `#1a2849`. Nút/champ nhập có focus ring rõ (`:focus-visible`).
- **Kích thước chạm:** nút nav và `.btn` ≥ `44px` chiều cao trên ≤ 640px; input số có `inputmode="numeric"`, `min`/`max` giữ nguyên.
- **Giảm chuyển động & co giãn:** tôn trọng `prefers-reduced-motion`; không dùng hiệu ứng nhấp nháy; nếu người dùng phóng to 200% vẫn không mất nhãn (vì .split gập 1 cột và bảng có `overflow-x:auto`).

---

## 10. Ràng buộc triển khai & kiểm tra chéo cho T5

1. **Không tài nguyên từ mạng:** chỉ dùng tệp tương đối trong `docs/` và mã nội bộ; không thẻ `<link>`/`<script src>` tới miền ngoài, không `fetch` URL tuyệt đối, không `@import` font. Toàn bộ kiểm tra tĩnh theo AC-07 phải sạch.
2. **Giữ 5 id cũ:** `grep -o 'data-v="[^"]*"' docs/index.html | sort -u` phải trả đúng 7 giá trị gồm `mask, train, spectrum, planner, video, claims, curve`; mỗi `data-v` có đúng một `.view` tương ứng `id="v-<data-v>"`.
3. **Đồng bộ dữ liệu:** `docs/studio_data.json` phải sinh tất định (chạy 2 lần cho cùng SHA256) và khớp `artifacts/telemetry.json` theo bảng §8; CI kiểm tra trước khi merge. Nếu thiếu khóa, tab hiển thị "chưa có dữ liệu" kèm khóa thiếu, **không** thay bằng 0.
4. **Không đổi kết luận:** sau v8, bảng verdict tab 6 phải khớp `CLAIMS.md` và `git diff v7.0.0..HEAD -- CLAIMS.md` không đảo/xoá verdict (AC-09). Nếu RNG mới làm đổi số liệu, báo cáo QA ghi rõ trước/sau; tab 6 vẫn hiển thị verdict đã settle.
5. **Không số vô nguồn:** mọi số trong sketch trên đây trích từ `artifacts/telemetry.json` (schema `7.0.0` tại thời điểm thiết kế) hoặc `CLAIMS.md`; các hằng giao diện (`640px`, `44px`, tỉ lệ tương phản) là thông số trình bày, không phải kết quả khoa học. Khi telemetry lên schema `8.0.0`, T5/T6 cập nhật `studio_data.json` từ artifact mới và đối chiếu lại từng giá trị hiển thị.
6. **Danh mục kiểm tra nhanh:** 7 tab mở được offline · 5 id cũ nguyên vẹn · tab 6 hiện `CI95=[0.717,0.942]` chứa `null=0.795` và `44%` · tab 7 hiện `0.6 → 0.8 → 1.0` cùng `MPC 0.8` và `oracle 1.0` · mỗi biểu đồ có nhãn/đơn vị/nguồn · bảng tương đương cho từng canvas · không phụ thuộc ngoài.
