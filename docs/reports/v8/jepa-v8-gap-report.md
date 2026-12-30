# Gap Report — jepa-neuralese v8.0.0 (T2: Researcher)

> **Historical snapshot (v8.0.0).** Several metrics and claims below were later corrected in v8.0.3–v10.0.0 (planner start-state fix, real gravity pendulum, oracle CEM, held-out evaluation, 20 seeds, CartPole T15, SpringMass T16). See current `CLAIMS.md`, `artifacts/telemetry.json`, and `CHANGELOG.md`.


- Ngày: 2026-12-24 · Tác giả: Vy (Researcher) · Nguồn kế hoạch: `evolution/pending/jepa-neuralese-v8.md:18`; brief: `docs/company/jepa-v8-brief.md:46-49`.
- Baseline rà soát: tag `v7.0.0`, commit `23bb4d4`, telemetry schema `7.0.0` (`artifacts/telemetry.json:2`), 15 task `T1..T14` (`REPRO.md:37`, `tests/test_artifacts.py:19`), 5 tab Studio (`docs/index.html:52-58`).
- Quy ước: mọi phát hiện mang `path:line` tương đối theo thư mục gốc repo; không đưa số liệu không có nguồn. Ký hiệu `Gxx` = phát hiện.

---

## 1. Live Studio hiện tại: đúng 5 tab, cần giữ nguyên 5 id

Bảng 5 nút điều hướng và 5 khung view tương ứng (`docs/index.html:52-58`, `docs/index.html:60-128`); cơ chế chuyển tab ghép `'v-' + btn.dataset.v` (`docs/index.html:145-150`); test static hiện tại cũng khóa đúng 5 id này (`tests/test_artifacts.py:65-70`).

| STT | Nút (`data-v`, `docs/index.html`) | Khung view (`id`, `docs/index.html`) | Dữ liệu telemetry đang đọc |
|----|-----------------------------------|--------------------------------------|----------------------------|
| 1 | `v-mask` (`docs/index.html:53`) | `id="v-mask"` (`docs/index.html:60`) | Không đọc telemetry; vẽ mask bằng WASM/JS (`docs/index.html:164-192`) |
| 2 | `v-train` (`docs/index.html:54`) | `id="v-train"` (`docs/index.html:79`) | `telemetry.tasks.T2.metrics` (`docs/index.html:197`) |
| 3 | `v-spectrum` (`docs/index.html:55`) | `id="v-spectrum"` (`docs/index.html:88`) | `telemetry.tasks.T4.metrics` + `T2.effective_rank_mean` (`docs/index.html:217`, `docs/index.html:231`) |
| 4 | `v-planner` (`docs/index.html:56`) | `id="v-planner"` (`docs/index.html:101`) | Không đọc telemetry; gọi `wasm.cem_step(...,64)` (`docs/index.html:263`) |
| 5 | `v-video` (`docs/index.html:57`) | `id="v-video"` (`docs/index.html:114`) | `telemetry.tasks.T3.metrics` (`docs/index.html:293-294`) |

**Danh sách đúng 5 id phải giữ nguyên (không đổi, không xoá):** `v-mask`, `v-train`, `v-spectrum`, `v-planner`, `v-video` (`docs/index.html:53-57`, `docs/index.html:60`, `docs/index.html:79`, `docs/index.html:88`, `docs/index.html:101`, `docs/index.html:114`; khóa bởi `docs/company/jepa-v8-brief.md:31` và `docs/company/jepa-v8-brief.md:73`).

### 1.2 Khoảng trống cấu trúc của `docs/index.html`

- **G01 · Lỗi thời phiên bản hiển thị:** tiêu đề và pill vẫn ghi `v1.4.0` (`docs/index.html:6`, `docs/index.html:50`) trong khi paper ghi `v7.0.0` (`paper/main_jepa_neuralese.tex:11`), CLAIMS ghi `v7.0.0` (`CLAIMS.md:1`), README nêu v7.0 planning closed (`README.md:28`). Tab 5 còn nhãn `T3 (v1.1)` (`docs/index.html:122`).
- **G02 · Lưới điều hướng cố định 5 cột:** `.nav{display:grid;grid-template-columns:repeat(5,1fr)}` (`docs/index.html:19`) phải đổi cho 7 nút mà không làm mất 5 id cũ (`docs/company/jepa-v8-brief.md:73`).
- **G03 · Chưa có `docs/studio_data.json`:** Studio nạp trực tiếp `fetch('telemetry.json')` (`docs/index.html:134`), chỉ gọi `renderTrain(); renderSpectrum();` sau khi nạp (`docs/index.html:136`); test static cũng chỉ kiểm `"telemetry.json"` (`tests/test_artifacts.py:69`). Không có đường nạp dữ liệu claims/CI/curve.
- **G04 · Chỉ 3 task được render:** `renderTrain` đọc mỗi `T2` (`docs/index.html:197`, `docs/index.html:209-211`), `renderSpectrum` đọc mỗi `T4` + 1 trường `T2` (`docs/index.html:217`, `docs/index.html:227-231`), tube-note đọc mỗi `T3` (`docs/index.html:292-295`). Không có bất kỳ tham chiếu nào tới `T6`..`T14` trong toàn bộ `docs/index.html:1-299`.
- **G05 · Tab planner lạc hậu so với T12/T14:** ghi chú vẫn mô tả "CEM 24 mẫu × 3 vòng", "Kết quả T5 ... oracle thắng, spectral ≈ MLP — SJ-5 không được ủng hộ" (`docs/index.html:111`); nút chạy gọi `wasm.cem_step(th,om,H,64)` (`docs/index.html:263`) với 64 mẫu, không phản ánh ba mức ngân sách `24×3`, `96×6`, `192×10` (`CLAIMS.md:13`, `README.md:28`).
- **G06 · Tab spectrum thiếu vòng tròn verdict SJ-1..5:** phần giải thích chỉ liệt kê SJ-1, SJ-2, SJ-3 (`docs/index.html:93-95`), không có SJ-1b (`CLAIMS.md:8`), SJ-4 bị bác bỏ (`CLAIMS.md:12`), SJ-5 không được ủng hộ / 1.0 = oracle (`CLAIMS.md:17`) hay bootstrap CI T13 (`CLAIMS.md:15`).
- **G07 · URL ngoài trong HTML:** thẻ `og:image` chứa `https://raw.githubusercontent.com/...` (`docs/index.html:45`), vi phạm tiêu chí không `https?://` của Studio v8 (`docs/company/jepa-v8-brief.md:76`).

---

## 2. Khoảng trống kết quả T10–T14 cần hiển thị (tab 6 & tab 7)

### T10 — Cô lập metric planning (cần vào tab 7 làm điểm xuất phát của đường cong)
- **G08 · Không có biểu diễn T10 trên Studio** (`docs/index.html:52-128`, `docs/index.html:194-296`); telemetry lại có đủ `T10` tại `artifacts/telemetry.json:224-242`, bảng sinh `paper/tables.tex:269-290`, đề mục `CLAIMS.md:22`.
- **G09 · Số liệu T10 cần trích:** `Uniform_success_mean=0.2` (`artifacts/telemetry.json:232`, `CLAIMS.md:22`, `paper/tables.tex:284`), `SJ5Rho_success_mean=0.4` (`artifacts/telemetry.json:230`, `CLAIMS.md:22`, `paper/tables.tex:282`), `Precision_success_mean=0.4` (`artifacts/telemetry.json:228`, `CLAIMS.md:22`, `paper/tables.tex:280`), `Oracle_success_mean=1` (`artifacts/telemetry.json:226`, `paper/tables.tex:278`), `precision_mean=4359.5947` ± `148.82465` (`artifacts/telemetry.json:234-235`, `paper/tables.tex:286-287`). Ngữ cảnh: cùng `LiftedModel`, horizon `25` (`artifacts/telemetry.json:237-240`); diễn giải "lợi thế 0.4 vs 0.2 là artifact phép đo" (`paper/main_jepa_neuralese.tex:394-397`, `README.md:34`, `NEGATIVE_RESULTS.md:32`).

### T11 — Đánh giá bằng môi trường thật (cần vào tab 7)
- **G10 · Không có T11 trên Studio** (`docs/index.html:1-299`); dữ liệu nằm ở `artifacts/telemetry.json:243-261`, `paper/tables.tex:292-313`, `CLAIMS.md:20`.
- **G11 · Số liệu T11 cần trích:** bốn planner học được đều `0.6` — `MpcRho_true_success_mean` (`artifacts/telemetry.json:245`), `MpcUniform_true_success_mean` (`artifacts/telemetry.json:247`), `OpenRho_true_success_mean` (`artifacts/telemetry.json:249`), `OpenUniform_true_success_mean` (`artifacts/telemetry.json:251`) — và `Oracle_true_success_mean=1` (`artifacts/telemetry.json:253`); độ lệch `±0.48989794` cho bốn planner (`artifacts/telemetry.json:246`, `artifacts/telemetry.json:248`, `artifacts/telemetry.json:250`, `artifacts/telemetry.json:252`), oracle `std=0` (`artifacts/telemetry.json:254`). Metadata phương pháp: `"actions executed on true env (not model-predicted cost)"`, horizon `25` (`artifacts/telemetry.json:256-258`). Diễn giải: `README.md:34`, `NEGATIVE_RESULTS.md:24-34`, `paper/main_jepa_neuralese.tex:388-397`, `docs/theory.md:47-48`.

### T12 — Phân rã ngân sách + RMSE (cần vào tab 7)
- **G12 · Không có T12 trên Studio** (`docs/index.html:1-299`); dữ liệu `artifacts/telemetry.json:262-281`, bảng `paper/tables.tex:315-338`, `CLAIMS.md:18`.
- **G13 · Số liệu T12 cần trích:** `Lifted_large_true_success_mean=0.8` (`artifacts/telemetry.json:264`, `paper/tables.tex:324`), `Lifted_small_true_success_mean=0.6` (`artifacts/telemetry.json:266`), `Linear_large_true_success_mean=0.6` (`artifacts/telemetry.json:268`), `Linear_small_true_success_mean=0.6` (`artifacts/telemetry.json:270`), `lifted_rmse_1step=0.005823411` (`artifacts/telemetry.json:272`, `paper/tables.tex:332`), `lifted_rmse_25step=0.042436928` (`artifacts/telemetry.json:274`, `paper/tables.tex:334`), std tương ứng (`artifacts/telemetry.json:265`, `artifacts/telemetry.json:267`, `artifacts/telemetry.json:269`, `artifacts/telemetry.json:271`, `artifacts/telemetry.json:273`, `artifacts/telemetry.json:275`). Kết luận "nút thắt là ngân sách tối ưu, không phải model": `NEGATIVE_RESULTS.md:50-57`, `README.md:32`, `paper/main_jepa_neuralese.tex:399-407`, `docs/theory.md:44-45`.

### T13 — Bootstrap CI của SJ-4 (cần vào tab 6: vòng tròn SJ-1..5 + CI)
- **G14 · Không có T13 / CI / null trên Studio** (`docs/index.html:1-299`); tab 3 chỉ nêu SJ-1..SJ-3 (`docs/index.html:93-95`); nguồn `artifacts/telemetry.json:282-299`, `paper/tables.tex:340-361`, `CLAIMS.md:12`, `CLAIMS.md:15`.
- **G15 · Số liệu bootstrap CI T13 cần trích (vẽ khoảng tin cậy + null):** `angle_mean=0.8286345` (`artifacts/telemetry.json:286`, `CLAIMS.md:12`, `paper/tables.tex:351`), `angle_ci95_lo=0.7168023` (`artifacts/telemetry.json:285`, `CLAIMS.md:12`, `paper/tables.tex:350`), `angle_ci95_hi=0.94229144` (`artifacts/telemetry.json:284`, `CLAIMS.md:12`, `paper/tables.tex:349`), `angle_std=0.42826942` (`artifacts/telemetry.json:287`, `paper/tables.tex:352`), `null_angle_mean=0.7952707` (`artifacts/telemetry.json:290`, `CLAIMS.md:12`, `paper/tables.tex:355`), `null_angle_std=0.46273136` (`artifacts/telemetry.json:291`, `paper/tables.tex:356`), `beat_null_fraction=0.44` (`artifacts/telemetry.json:288`, `CLAIMS.md:12`, `paper/tables.tex:353`), `n_seeds=50` (`artifacts/telemetry.json:289`, `CLAIMS.md:12`, `paper/tables.tex:354`), `z_norm_mean=0.10343767` (`artifacts/telemetry.json:292`, `CLAIMS.md:15`, `paper/tables.tex:357`), `z_norm_std=0.018134102` (`artifacts/telemetry.json:293`, `paper/tables.tex:358`). Metadata `"50-seed bootstrap + random-direction null"` (`artifacts/telemetry.json:295-297`); `2000` bootstrap resamples (`CLAIMS.md:15`, `paper/main_jepa_neuralese.tex:303-305`, `README.md:30`, `NEGATIVE_RESULTS.md:82`).
- **G16 · Verdict SJ-4 và mâu thuẫn cần tránh khi sinh dữ liệu:** SJ-4 **bị bác bỏ** (`CLAIMS.md:12`, `paper/main_jepa_neuralese.tex:41`, `paper/main_jepa_neuralese.tex:309-310`, `NEGATIVE_RESULTS.md:92`, `README.md:62`, `docs/theory.md:42`), nhưng kết luận paper vẫn còn câu cũ "leaves SJ-4 inconclusive" (`paper/main_jepa_neuralese.tex:484`); `studio_data.json` phải lấy verdict `refuted`, không copy câu kết luận lỗi thời. Giá trị thăm dò 5 seed T4b `lowrho_angle_mean=0.5255612` (`artifacts/telemetry.json:75`, `NEGATIVE_RESULTS.md:80`, `CLAIMS.md:33`) và `principal_angle_mean=0.57072854` (`artifacts/telemetry.json:77`, `README.md:100`, `NEGATIVE_RESULTS.md:80`) chỉ được gắn nhãn exploratory.

### T14 — Đường cong ngân sách 0.6 → 0.8 → 1.0 (tab 7)
- **G17 · Không có đường cong T14 trên Studio** (`docs/index.html:1-299`, đặc biệt `docs/index.html:111` và `docs/index.html:263`); nguồn `artifacts/telemetry.json:300-322`, `paper/tables.tex:363-388`, `CLAIMS.md:13`, `README.md:28`.
- **G18 · Ba điểm open-loop của đường cong:** `open_24x3_success_mean=0.6` (`artifacts/telemetry.json:310`, `CLAIMS.md:13`, `paper/tables.tex:380`), `open_96x6_success_mean=0.8` (`artifacts/telemetry.json:312`, `CLAIMS.md:13`, `paper/tables.tex:382`), `open_192x10_success_mean=1` (`artifacts/telemetry.json:308`, `CLAIMS.md:13`, `paper/tables.tex:378`), đối chiếu `oracle_success_mean=1` (`artifacts/telemetry.json:314`, `CLAIMS.md:13`, `paper/tables.tex:384`); std: `0.48989794` / `0.40000004` / `0` / `0` (`artifacts/telemetry.json:311`, `artifacts/telemetry.json:313`, `artifacts/telemetry.json:309`, `artifacts/telemetry.json:315`). Mô hình: `LiftedModel (EDMD)`, đánh giá `true environment` (`artifacts/telemetry.json:317-320`).
- **G19 · Ba điểm MPC receding-horizon cần vẽ cùng đường cong:** `mpc_24x3_success_mean=0.8`, `mpc_96x6_success_mean=0.8`, `mpc_192x10_success_mean=0.8` (`artifacts/telemetry.json:304`, `artifacts/telemetry.json:306`, `artifacts/telemetry.json:302`; `paper/tables.tex:374`, `paper/tables.tex:376`, `paper/tables.tex:372`), std `0.4` ở cả ba (`artifacts/telemetry.json:305`, `artifacts/telemetry.json:307`, `artifacts/telemetry.json:303`). Diễn giải "1.0 = oracle, budget là nút thắt": `CLAIMS.md:13`, `CLAIMS.md:17`, `README.md:28`, `NEGATIVE_RESULTS.md:51-57`, `paper/main_jepa_neuralese.tex:408-412`, `docs/theory.md:38-39`.

---

## 3. Số liệu & tuyên bố từ paper / CLAIMS / NEGATIVE_RESULTS / README cho tab 6 & tab 7

### 3.1 Vòng tròn trạng thái SJ-1..SJ-5 + SJ-1b (tab 6)
- **G20 · SJ-1 = verified (đại số, không phải telemetry):** `CLAIMS.md:7` (kiểm chứng f32 ±5e-3 qua `tests/spectral.rs`), `paper/main_jepa_neuralese.tex:184-194`, `paper/main_jepa_neuralese.tex:267-270`, `README.md:58`; số `5e-3` (`paper/main_jepa_neuralese.tex:269-271`), `analytic_rho=0.995`, `relative_error_mean=0.0041625006`, `sj3_gate_pass=1` (`artifacts/telemetry.json:60-65`, `paper/tables.tex:83-88`) thuộc SJ-3/T4.
- **G21 · SJ-1b = ủng hộ yếu trên toy (CCA nội dung T9):** `CLAIMS.md:8-9`, `README.md:38`, `README.md:59`, `paper/main_jepa_neuralese.tex:414-425`, `docs/theory.md:53-54`, `paper/tables.tex:250-267`; `learned_rho_sum_top4_mean=3.9537277` (`artifacts/telemetry.json:212`, `paper/tables.tex:259`), `oracle_rho_sum_top4_mean=3.9883473` (`artifacts/telemetry.json:214`, `paper/tables.tex:261`), `rho_gap_mean=0.03461957` (`artifacts/telemetry.json:216`, `CLAIMS.md:8`, `paper/main_jepa_neuralese.tex:423`), std `0.020540213` / `0.00034826974` / `0.020751426` (`artifacts/telemetry.json:213`, `artifacts/telemetry.json:215`, `artifacts/telemetry.json:217`). Giới hạn: không mở rộng sang dữ liệu thực (`CLAIMS.md:8`, `docs/company/jepa-v8-brief.md:26`).
- **G22 · SJ-2 = supported on synthetic (collapse ⇔ ρ dồn về 0):** `CLAIMS.md:10`, `README.md:60`, `paper/main_jepa_neuralese.tex:216-234`; `T2.effective_rank_mean=4.989968` (`artifacts/telemetry.json:34`, `CLAIMS.md:10`, `paper/tables.tex:47`), `T2.collapse_entropy_mean=1.6015437` (`artifacts/telemetry.json:31`, `CLAIMS.md:10`, `paper/tables.tex:44`), phản ví dụ tiêu cực T1-ViT `vit_probe_mean=0.296`, `vit_er_mean=1.0674344` (`CLAIMS.md:29`, `NEGATIVE_RESULTS.md:64-68`, `README.md:63`, `paper/main_jepa_neuralese.tex:446-449`, `artifacts/telemetry.json:18`, `artifacts/telemetry.json:22`).
- **G23 · SJ-3 = verified (EDMD/Koopman, 5% gate):** `CLAIMS.md:11`, `README.md:61`, `paper/main_jepa_neuralese.tex:251-272`; `T4.relative_error_mean=0.0041625006` (`artifacts/telemetry.json:61`, `CLAIMS.md:11`), `T4.rho_leading_mean=0.9991417` (`artifacts/telemetry.json:63`, `CLAIMS.md:32`), `T4.sj3_gate_pass=1` (`artifacts/telemetry.json:65`, `CLAIMS.md:11`); Studio tab 3 đã có phần này (`docs/index.html:93-95`, `docs/index.html:230`) nhưng chưa nối vào vòng tròn SJ.
- **G24 · SJ-4 = refuted (50 seed):** `CLAIMS.md:12`, `README.md:62`, `NEGATIVE_RESULTS.md:82-92`, `paper/main_jepa_neuralese.tex:303-310`, `docs/theory.md:41-42`; chi tiết số ở G15/G16.
- **G25 · SJ-5 = not supported (metric ρ không có lợi thế) nhưng planning đạt 1.0 = oracle:** `CLAIMS.md:17`, `README.md:64`, `README.md:28`, `NEGATIVE_RESULTS.md:10-34`, `paper/main_jepa_neuralese.tex:325-350`, `paper/main_jepa_neuralese.tex:388-412`; bốn lần bác bỏ T5/T6/T7/T8 với learned `0.2`, `0.0`, `0.2`, `0.2` và oracle `1.0` (`NEGATIVE_RESULTS.md:17-22`, `CLAIMS.md:24-27`, `paper/tables.tex:124`, `paper/tables.tex:183`, `paper/tables.tex:209`, `paper/tables.tex:236`); phục hồi một phần T10 bị rút lại (`paper/main_jepa_neuralese.tex:386-397`, `NEGATIVE_RESULTS.md:32`).
- **G26 · Trạng thái bằng chứng / trích dẫn cho tab 6:** formal-model studio trên hệ tổng hợp, external independent reproductions `0` (`CLAIMS.md:37-38`, `README.md:12`, `NEGATIVE_RESULTS.md:122-123`, `paper/main_jepa_neuralese.tex:467-468`; ngày ghi nhận sớm nhất `2026-12-19` ở `CLAIMS.md:38`, `README.md:12`, muộn nhất `2026-12-21` ở `NEGATIVE_RESULTS.md:123`, `paper/main_jepa_neuralese.tex:468`). Không có tuyên bố SOTA (`CLAIMS.md:66`, `README.md:52`).
- **G27 · 7 gate `verify-all` làm nền cho vòng tròn claims:** `T2.probe_above_chance`, `T2.er_gt_1`, `T2.no_divergence`, `T4.sj3_gate`, `T5.oracle_better_than_random`, `T5.spectral_not_below_mlp`, `all_finite` (`crates/jepa-cli/src/json.rs:58-78`, in ra `PASS`/`FAIL` tại `crates/jepa-cli/src/main.rs:22-27`, kiểm tra trong Python tại `src/jepa_neuralese/__init__.py:19-30` và `tests/test_artifacts.py:26-28`).

### 3.2 Dữ liệu nền cho tab 7 (Planning Curve)
- **G28 · Đường cong chính T14 + các mốc giải thích T10/T11/T12** đã liệt kê tại G08–G19; nhãn trục nên dùng `24×3`, `96×6`, `192×10` (`CLAIMS.md:13`, `README.md:28`, `NEGATIVE_RESULTS.md:57`) và hai chuỗi `open_*` / `mpc_*` cộng đường `oracle_success_mean` (`artifacts/telemetry.json:300-316`, `paper/tables.tex:363-388`).
- **G29 · Số task và schema để hiển thị header/metadata:** schema `7.0.0` (`artifacts/telemetry.json:2`), 15 task (`REPRO.md:37`, `tests/test_artifacts.py:19`), 5 seed `0..4` (`artifacts/telemetry.json:142`, `paper/main_jepa_neuralese.tex:430`, `README.md:30`), d=16 (`docs/company/jepa-v8-brief.md:29`, `docs/index.html:198`), 2000 bootstrap resamples (`CLAIMS.md:15`), SHA v7.0.0 `e5b1cc15de32e6a6…` (`CLAIMS.md:59`, `CHANGELOG.md:15`).
- **G30 · Tài liệu lỗi thời cần T6 đồng bộ, không copy vào `studio_data.json`:** `paper/main_jepa_neuralese.tex:433` ghi "The full benchmark has ten tasks" (mâu thuẫn `REPRO.md:37`, `tests/test_artifacts.py:19`); `paper/main_jepa_neuralese.tex:484` ghi SJ-4 "inconclusive" (mâu thuẫn `CLAIMS.md:12`); `NEGATIVE_RESULTS.md:5-6` ghi schema `2.0.0` và SHA `7eadcdadecf3a11c…` (mâu thuẫn `artifacts/telemetry.json:2`, `CLAIMS.md:59`); `README.md:83` ghi `schema 1.4.0`, `README.md:85` ghi `Live Studio (5 tabs)`, `README.md:7` badge `v2.0.0`, `REPRO.md:1` ghi `v2.0.0`.

---

## 4. Danh sách khóa đề xuất sinh vào `docs/studio_data.json` (cho T5, không phải đoán)

Nguyên tắc: `scripts/generate_studio_data.py` đọc `artifacts/telemetry.json` + `CLAIMS.md` (`docs/company/jepa-v8-brief.md:21`, `evolution/pending/jepa-neuralese-v8.md:21`), sinh JSON tất định (AC-06 `docs/company/jepa-v8-brief.md:68-70`), mọi giá trị số truy nguyên tới `artifacts/telemetry.json:<line>` hoặc `CLAIMS.md:<line>` như bảng dưới. Để `sorted(d)` ở AC-06 thấy khóa SJ-1..5, **flatten 6 khóa `SJ-*` lên top-level** (không lồng trong một object `claims`).

### 4.1 Khóa top-level

| Khóa (`docs/studio_data.json`) | Kiểu | Nguồn / giá trị | Tiêu thụ |
|---|---|---|---|
| `schema_version` | string | `8.0.0` sau T6 (`docs/company/jepa-v8-brief.md:79`); baseline `7.0.0` tại `artifacts/telemetry.json:2` | header 7 tab (`docs/company/jepa-v8-brief.md:21`) |
| `source_schema_version` | string | copy `artifacts/telemetry.json:2` | header / audit |
| `telemetry_sha256` | string | `sha256sum artifacts/telemetry.json` (`REPRO.md:64`, `CLAIMS.md:59`) | tab 6, audit |
| `seeds` | array[int] | `[0,1,2,3,4]` (`artifacts/telemetry.json:142`, `paper/main_jepa_neuralese.tex:430`) | tab 6, 7 |
| `task_ids` | array[string] | 15 id `T1..T14` (`REPRO.md:37`, `tests/test_artifacts.py:19`) | tab 6 |
| `evidence_status` | object | x mục 4.3 | tab 6 |
| `claim_ledger_checks` | object | 7 gate `crates/jepa-cli/src/json.rs:58-78` | tab 6 |
| `SJ-1`, `SJ-1b`, `SJ-2`, `SJ-3`, `SJ-4`, `SJ-5` | object | x mục 4.2 | vòng tròn tab 6 |
| `sj4_bootstrap_ci` | object | x mục 4.2 (T13) | CI + null tab 6 |
| `sj4_exploratory` | object | x mục 4.2 (T4b) | tab 6 (phụ) |
| `sj1b_cca` | object | x mục 4.2 (T9) | tab 6 (phụ) |
| `metric_isolation` | object | x mục 4.3 (T10) | tab 7 |
| `true_evaluation` | object | x mục 4.3 (T11) | tab 7 |
| `budget_ablation` | object | x mục 4.3 (T12) | tab 7 |
| `planning_curve` | object | x mục 4.2 (T14) | tab 7 |
| `tasks` | object | passthrough `artifacts/telemetry.json:3-322` (`metrics`, `metadata`, `wall_clock_ms`) để 5 tab cũ không đổi nguồn (`docs/index.html:197`, `docs/index.html:217`, `docs/index.html:293`) | tab 1–5 |

### 4.2 Khóa cho vòng tròn SJ-1..5 + CI T13 (tab 6)

Mỗi `SJ-*` có cấu trúc `{id, verdict, status, claim, evidence_refs, limits}`; `verdict` lấy nguyên văn từ `CLAIMS.md` / `README.md` (không đổi ở T6 theo `docs/company/jepa-v8-brief.md:85-86`).

| Khóa / field | Giá trị & nguồn |
|---|---|
| `SJ-1.verdict`, `.claim`, `.evidence_refs`, `.limits` | `verified` (`README.md:58`), mệnh đề đại số whitened hai phía (`CLAIMS.md:7`, `paper/main_jepa_neuralese.tex:184-194`), `tests/spectral.rs` + f32 ±5e-3 (`CLAIMS.md:7`, `paper/main_jepa_neuralese.tex:269-271`), "không phải encoder phi tuyến" (`paper/main_jepa_neuralese.tex:211-214`) |
| `SJ-1b.verdict`, `.claim`, `.limits` | `weakly_supported_on_toy` / "Ủng hộ yếu trên toy" (`CLAIMS.md:8`, `README.md:59`, `docs/company/jepa-v8-brief.md:26`), "không khẳng định trên dữ liệu thực" (`CLAIMS.md:8`, `paper/main_jepa_neuralese.tex:424-425`) |
| `sj1b_cca.learned_rho_sum_top4_mean` | `3.9537277` ← `artifacts/telemetry.json:212` (`CLAIMS.md:8`, `paper/tables.tex:259`) |
| `sj1b_cca.learned_rho_sum_top4_std` | `0.020540213` ← `artifacts/telemetry.json:213` |
| `sj1b_cca.oracle_rho_sum_top4_mean` | `3.9883473` ← `artifacts/telemetry.json:214` (`CLAIMS.md:8`, `paper/tables.tex:261`) |
| `sj1b_cca.oracle_rho_sum_top4_std` | `0.00034826974` ← `artifacts/telemetry.json:215` |
| `sj1b_cca.rho_gap_mean`, `.rho_gap_std` | `0.03461957`, `0.020751426` ← `artifacts/telemetry.json:216-217` (`CLAIMS.md:8-9`, `paper/tables.tex:263-264`) |
| `sj1b_cca.content` | `"one-hot class(4) + normalized position(2)"` ← `artifacts/telemetry.json:220` (`CLAIMS.md:9`) |
| `SJ-2.verdict`, `.claim`, `.limits` | `verified` / "supported on synthetic" (`README.md:60`, `CLAIMS.md:10`), collapse ⇔ ρ→0 đo bằng entropy phổ (`CLAIMS.md:10`, `paper/main_jepa_neuralese.tex:218-225`), "Synthetic, d=16" (`CLAIMS.md:10`) |
| `SJ-2.t2_effective_rank_mean`, `.t2_collapse_entropy_mean` | `4.989968` ← `artifacts/telemetry.json:34`; `1.6015437` ← `artifacts/telemetry.json:31` (`CLAIMS.md:10`, `paper/tables.tex:44`, `paper/tables.tex:47`) |
| `SJ-2.t1_vit_er_mean`, `.t1_vit_probe_mean` | `1.0674344` ← `artifacts/telemetry.json:18`; `0.296` ← `artifacts/telemetry.json:22` (`CLAIMS.md:29`, `NEGATIVE_RESULTS.md:64-68`, `README.md:63`) |
| `SJ-3.verdict`, `.claim`, `.limits` | `verified` (`README.md:61`), predictor = EDMD/Koopman (`CLAIMS.md:11`, `paper/main_jepa_neuralese.tex:251-265`), "Pendulum, 5% gate; Lorenz chỉ định tính" (`CLAIMS.md:11`) |
| `SJ-3.t4_relative_error_mean`, `.t4_sj3_gate_pass`, `.t4_rho_leading_mean`, `.t4_analytic_rho` | `0.0041625006`, `1`, `0.9991417`, `0.995` ← `artifacts/telemetry.json:61`, `artifacts/telemetry.json:65`, `artifacts/telemetry.json:63`, `artifacts/telemetry.json:60` (`CLAIMS.md:11`, `CLAIMS.md:32`, `paper/tables.tex:83-88`) |
| `SJ-4.verdict`, `.claim`, `.limits` | `refuted` / "Bị bác bỏ (50 seed)" (`CLAIMS.md:12`, `README.md:62`, `NEGATIVE_RESULTS.md:92`, `paper/main_jepa_neuralese.tex:309-310`), "z có tín hiệu nhưng không căn chỉnh tốt hơn ngẫu nhiên" (`CLAIMS.md:12`, `NEGATIVE_RESULTS.md:92`); **không** dùng câu "inconclusive" ở `paper/main_jepa_neuralese.tex:484` |
| `SJ-5.verdict`, `.claim`, `.limits` | `not_supported` / "Metric ρ không có lợi thế" + "1.0 = oracle" (`CLAIMS.md:17`, `README.md:64`), "không cần metric đặc biệt" (`CLAIMS.md:17`, `paper/main_jepa_neuralese.tex:410-412`), bốn lần bác bỏ T5–T8 (`NEGATIVE_RESULTS.md:17-22`) |
| `sj4_bootstrap_ci.angle_mean` | `0.8286345` ← `artifacts/telemetry.json:286` (`CLAIMS.md:12`, `paper/tables.tex:351`) |
| `sj4_bootstrap_ci.angle_std` | `0.42826942` ← `artifacts/telemetry.json:287` |
| `sj4_bootstrap_ci.ci95_lo`, `.ci95_hi` | `0.7168023`, `0.94229144` ← `artifacts/telemetry.json:285`, `artifacts/telemetry.json:284` (`CLAIMS.md:12`, `paper/tables.tex:349-350`) |
| `sj4_bootstrap_ci.null_angle_mean`, `.null_angle_std` | `0.7952707`, `0.46273136` ← `artifacts/telemetry.json:290`, `artifacts/telemetry.json:291` (`CLAIMS.md:12`, `paper/tables.tex:355-356`) |
| `sj4_bootstrap_ci.beat_null_fraction` | `0.44` ← `artifacts/telemetry.json:288` (`CLAIMS.md:12`, `paper/tables.tex:353`) |
| `sj4_bootstrap_ci.n_seeds`, `.n_bootstrap_resamples`, `.null_type`, `.test` | `50` ← `artifacts/telemetry.json:289`; `2000` ← `CLAIMS.md:15`, `paper/main_jepa_neuralese.tex:304`; `"random-direction null"` / `"50-seed bootstrap + random-direction null"` ← `artifacts/telemetry.json:296`, `CLAIMS.md:15` |
| `sj4_bootstrap_ci.z_norm_mean`, `.z_norm_std` | `0.10343767`, `0.018134102` ← `artifacts/telemetry.json:292-293` (`CLAIMS.md:15`, `paper/tables.tex:357-358`) |
| `sj4_exploratory.lowrho_angle_mean`, `.principal_angle_mean`, `.z_norm_mean`, `.sj4_exploratory` | `0.5255612`, `0.57072854`, `0.10191487`, `1` ← `artifacts/telemetry.json:75`, `artifacts/telemetry.json:77`, `artifacts/telemetry.json:80`, `artifacts/telemetry.json:79` (`CLAIMS.md:33`, `NEGATIVE_RESULTS.md:80`, `README.md:100`) |

### 4.3 Khóa cho tab 7 (Planning Curve) + metadata

| Khóa / field | Giá trị & nguồn |
|---|---|
| `planning_curve.model`, `.evaluation` | `"LiftedModel (EDMD)"` ← `artifacts/telemetry.json:319`; `"true environment"` ← `artifacts/telemetry.json:318` (`CLAIMS.md:13`, `README.md:28`) |
| `planning_curve.points` | mảng 3 điểm theo thứ tự budget: `{budget:"24×3", open:0.6, mpc:0.8}`, `{budget:"96×6", open:0.8, mpc:0.8}`, `{budget:"192×10", open:1.0, mpc:0.8}` ← `artifacts/telemetry.json:310`, `artifacts/telemetry.json:304`, `artifacts/telemetry.json:312`, `artifacts/telemetry.json:306`, `artifacts/telemetry.json:308`, `artifacts/telemetry.json:302` (`CLAIMS.md:13`, `paper/tables.tex:372-383`, `README.md:28`, `NEGATIVE_RESULTS.md:57`) |
| `planning_curve.open_std`, `.mpc_std`, `.oracle` | `[0.48989794, 0.40000004, 0]` ← `artifacts/telemetry.json:311`, `artifacts/telemetry.json:313`, `artifacts/telemetry.json:309`; `[0.4, 0.4, 0.4]` ← `artifacts/telemetry.json:305`, `artifacts/telemetry.json:307`, `artifacts/telemetry.json:303`; `oracle_success_mean=1`, `oracle_std=0` ← `artifacts/telemetry.json:314-315` (`paper/tables.tex:372-385`) |
| `planning_curve.verdict` | `"1.0 = oracle"` (`CLAIMS.md:17`, `README.md:28`, `NEGATIVE_RESULTS.md:52-57`, `paper/main_jepa_neuralese.tex:408-412`) |
| `metric_isolation.Uniform_success_mean`, `.SJ5Rho_success_mean`, `.Precision_success_mean`, `.Oracle_success_mean`, `.precision_mean`, `.precision_std` | `0.2`, `0.4`, `0.4`, `1`, `4359.5947`, `148.82465` ← `artifacts/telemetry.json:232`, `artifacts/telemetry.json:230`, `artifacts/telemetry.json:228`, `artifacts/telemetry.json:226`, `artifacts/telemetry.json:234-235` (`CLAIMS.md:22`, `paper/tables.tex:278-287`, `README.md:36`); kèm diễn giải "measurement artifact" (`NEGATIVE_RESULTS.md:32`, `paper/main_jepa_neuralese.tex:394-397`) |
| `true_evaluation.{OpenUniform,OpenRho,MpcUniform,MpcRho}_true_success_mean`, `.Oracle_true_success_mean` | `0.6`, `0.6`, `0.6`, `0.6`, `1` ← `artifacts/telemetry.json:251`, `artifacts/telemetry.json:249`, `artifacts/telemetry.json:247`, `artifacts/telemetry.json:245`, `artifacts/telemetry.json:253` (`CLAIMS.md:20`, `paper/tables.tex:301-310`, `NEGATIVE_RESULTS.md:26-32`, `README.md:34`); `.evaluation` ← `artifacts/telemetry.json:257`, `.horizon` `25` ← `artifacts/telemetry.json:258` |
| `budget_ablation.{Linear,Lifted}_{small,large}_true_success_mean`, `.lifted_rmse_1step`, `.lifted_rmse_25step` | `0.6`, `0.6`, `0.6`, `0.8` ← `artifacts/telemetry.json:270`, `artifacts/telemetry.json:268`, `artifacts/telemetry.json:266`, `artifacts/telemetry.json:264` (`CLAIMS.md:18`, `paper/tables.tex:324-331`, `NEGATIVE_RESULTS.md:44-48`); `0.005823411`, `0.042436928` ← `artifacts/telemetry.json:272`, `artifacts/telemetry.json:274` (`CLAIMS.md:18`, `NEGATIVE_RESULTS.md:50`, `README.md:32`) |
| `evidence_status.formal_model_studio`, `.external_reproductions`, `.as_of`, `.no_sota_claim` | `true` (`CLAIMS.md:37`, `README.md:12`, `paper/main_jepa_neuralese.tex:49-50`), `0` (`NEGATIVE_RESULTS.md:123`, `paper/main_jepa_neuralese.tex:468`, `CLAIMS.md:38`, `README.md:12`), `"2026-12-21"` (`NEGATIVE_RESULTS.md:123`, `paper/main_jepa_neuralese.tex:468`; ngày sớm hơn `"2026-12-19"` tại `CLAIMS.md:38`, `README.md:12`), `true` (`CLAIMS.md:66`, `README.md:52`) |
| `claim_ledger_checks` | 7 khóa đúng tên từ `crates/jepa-cli/src/json.rs:63-77`: `T2.probe_above_chance`, `T2.er_gt_1`, `T2.no_divergence`, `T4.sj3_gate`, `T5.oracle_better_than_random`, `T5.spectral_not_below_mlp`, `all_finite` |

---

## 5. Đối chiếu AC-01

- Số phát hiện có `path:line`: `G01`–`G30` (30 phát hiện), vượt ngưỡng `≥ 10` tại `docs/company/jepa-v8-brief.md:48`.
- Phủ đủ `T10` (G08–G09), `T11` (G10–G11), `T12` (G12–G13), `T13` (G14–G16), `T14` (G17–G19), cộng SJ-1..5 / SJ-1b (G20–G27) và 5 tab/id cũ (mục 1).
- Không có số liệu nào không kèm `path:line`; mọi giá trị đề xuất cho `docs/studio_data.json` đều có nguồn cụ thể tại mục 4.
