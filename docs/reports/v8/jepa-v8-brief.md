# Brief — jepa-neuralese v8.0.0: Determinism & Claim Observatory

> **Historical snapshot (v8.0.0).** Several metrics and claims below were later corrected in v8.0.3–v10.0.0 (planner start-state fix, real gravity pendulum, oracle CEM, held-out evaluation, 20 seeds, CartPole T15, SpringMass T16). See current `CLAIMS.md`, `artifacts/telemetry.json`, and `CHANGELOG.md`.


- Ngày: 2026-12-24 · PM: Lan · Duyệt bởi: CEO Minh
- Nguồn: `evolution/pending/jepa-neuralese-v8.md` (kế hoạch đã được người dùng duyệt)
- Baseline: tag `v7.0.0`, commit `23bb4d4`, schema telemetry `7.0.0`, 15 task `T1..T14` (`T1,T2,T3,T4,T4b,T5,T6,T7,T8,T9,T10,T11,T12,T13,T14`), 23 Rust test + 7 Python test.

## 1. Mục tiêu & lý do

Chuyển `jepa-neuralese` từ "tái lập được trên từng nền tảng" sang "bit-identical trên mọi nền tảng" bằng cách loại bỏ hoàn toàn `libm` khỏi `Pcg32::next_gauss` (Box–Muller dùng `ln/sqrt/sin/cos` đang làm telemetry lệch 1 ULP giữa Android/Termux và Ubuntu CI, từng gây fail CI v6.0), đồng thời nâng Live Studio từ 5 tab thời v1.1 lên 7 tab để trở thành nơi quan sát đầy đủ mọi bằng chứng `T1..T14`, kiểm định thống kê SJ-4 (T13) và đường cong ngân sách planning (T14); mọi thay đổi phải giữ nguyên kết luận khoa học đã settle SJ-1..5 và không làm suy giảm tính zero-dependency / forward-only của dự án.

## 2. Sản phẩm bàn giao

| Nhóm | Đường dẫn |
|------|-----------|
| Lõi tất định | `crates/jepa-core/src/rng.rs` (xấp xỉ đa thức f32 chỉ dùng `+,-,*,/` + test `determinism_no_libm`); `crates/jepa-cli/src/main.rs` (schema `8.0.0`) |
| Telemetry | `artifacts/telemetry.json`, `docs/telemetry.json` (schema `8.0.0`, 15 task, SHA mới, ổn định 3 lần lặp) |
| Tài liệu công ty | `docs/company/jepa-v8-gap-report.md` (T2), `docs/company/jepa-v8-design.md` (T4), `docs/company/jepa-v8-qa-report.md` (T7) |
| Studio v8 | `scripts/generate_studio_data.py`, `docs/studio_data.json`, `docs/index.html` (7 tab), `wasm/jepa_studio.c`, `docs/jepa_studio.wasm` |
| Paper & docs | `paper/main_jepa_neuralese.tex`, `paper/tables.tex`, `assets/*.png`, `CLAIMS.md`, `README.md`, `REPRO.md`, `CHANGELOG.md`, `NEGATIVE_RESULTS.md`, `docs/theory.md` (design addendum), `tests/test_artifacts.py` (+ test `studio_data`) |
| CI & phát hành | `.github/workflows/ci.yml` (kiểm `studio_data.json` khớp telemetry), `.github/workflows/release_matrix_and_pdf.yml`, tag `v8.0.0`, release PDF/binary, dòng satellite trong `song-nguyet.github.io/CLAIMS.md`, `evolution/log.md`, `lessons/<role>.md`, `metrics.md` |

## 3. Non-goals / Anti-goals

- **KHÔNG đổi kết luận khoa học SJ-1..5 đã settle:**
  - SJ-1 / SJ-2 / SJ-3: **verified** (đại số phổ, collapse ⇔ ρ dồn về 0, predictor = EDMD/Koopman).
  - SJ-1b: **ủng hộ yếu trên toy** (`T9.learned_rho_sum_top4_mean=3.954` vs oracle `3.988`, gap `0.035`), không mở rộng sang dữ liệu thực.
  - SJ-4: **bị bác bỏ (50 seed)** — `T13.angle_mean=0.829`, `CI95=[0.717,0.942]` chứa null `0.795`, `beat_null_fraction=0.44`; không được "sửa" bằng cách chọn xấp xỉ Gauss làm angle vượt null (anti-p-hacking).
  - SJ-5: **metric ρ không có lợi thế** (artifact đo), nhưng **planning đạt `1.0 = oracle`** với EDMD lifted + CEM `192×10` (T14); không đổi diễn giải này.
- **Không đổi thiết kế thí nghiệm:** giữ nguyên seeds `0..4`, 15 task `T1..T14`, d=16, bộ planner, không thêm task T15, không rút task, không dùng `JEPA_SMOKE=1` cho telemetry/paper.
- **Không tối ưu xấp xỉ để khớp số cũ một cách giấu diếm:** nếu RNG mới làm lệch metric, phải báo cáo chênh lệch trước/sau rõ ràng trong báo cáo QA, đồng thời verdict SJ-1..5 vẫn giữ nguyên; nếu verdict đổi thì dừng và báo CEO.
- **Không phá tương thích Studio v1.1:** giữ nguyên 5 tab/id `v-mask`, `v-train`, `v-spectrum`, `v-planner`, `v-video`; chỉ bổ sung 2 tab mới (`Claims & Statistics`, `Planning Curve`) với id riêng.
- **Không thêm phụ thuộc / hạ tầng:** zero-dependency Rust, forward-only WASM, không CDN, không GPU, không mạng trong benchmark, không thêm crate hay package Python.
- **Không đụng workstream Phase 0 của hub** (`evolution/pending/current.md`, `PHASE0.md`, `bench/`).

## 4. User stories

- **Maintainer (Tuấn / Khoa / Minh):** "Với tư cách maintainer, tôi muốn sinh lại telemetry bằng một lệnh và nhận cùng một SHA256 trên Android/Termux lẫn Ubuntu CI để không còn điều tra lệch 1 ULP hay test fail giả."
- **Maintainer:** "Với tư cách maintainer, tôi muốn CI tự chặn nếu ai đó đưa hàm libm trở lại `Pcg32::next_gauss` hoặc làm mất 5 tab/id cũ của Studio, để tương thích không bị phá vỡ im lặng."
- **Người tái lập (reproducer):** "Với tư cách người tái lập, tôi muốn mở `docs/index.html` offline (`file://`) và xem đủ bằng chứng `T1..T14`, vòng tròn SJ-1..5 + bootstrap CI T13, đường cong T14 `0.6 → 0.8 → 1.0`, rồi đối chiếu từng con số tới `docs/studio_data.json` và `artifacts/telemetry.json` mà không cần mạng."
- **Người tái lập:** "Với tư cách người tái lập, tôi muốn chạy lần lượt `cargo test --release`, `verify-all`, `unittest`, build WASM bằng clang và `sha256sum` theo `REPRO.md` rồi khớp toàn bộ số liệu với `CLAIMS.md`, `paper/tables.tex` và tag `v8.0.0`."

## 5. Tiêu chí nghiệm thu đo được (T2–T8)

Mọi lệnh chạy tại thư mục gốc repo `jepa-neuralese` trừ khi ghi rõ đường dẫn khác. Đậu = mọi mệnh đề/ngưỡng của tiêu chí đều đúng.

### AC-01 · T2 · Gap report có nguồn cho mọi khoảng trống
- `test -s docs/company/jepa-v8-gap-report.md`
- `grep -cE '(docs/index\.html|docs/studio_data\.json|CLAIMS\.md|artifacts/telemetry\.json|paper/tables\.tex):[0-9]+' docs/company/jepa-v8-gap-report.md` ≥ 10
- `grep -oE 'T1[0-4]' docs/company/jepa-v8-gap-report.md | sort -u` đủ `T10,T11,T12,T13,T14`; không có số liệu nào thiếu đường dẫn/dòng nguồn.

### AC-02 · T3 · `next_gauss` không dùng libm + test chống tái diễn
- `sed -n '/pub fn next_gauss/,/^    }/p' crates/jepa-core/src/rng.rs | grep -E '\.(ln|sqrt|sin|cos|exp|powf)\('` → **0 dòng** (exit 1)
- `cargo test --release determinism_no_libm` → PASS

### AC-03 · T3 · Phân phối Gauss giữ nguyên + SHA lặp 3 lần
- `cargo test --release -p jepa-core rng::tests` → PASS, kèm kiểm `|mean| < 0.05` và `|var - 1.0| < 0.05` trên ≥ 20 000 mẫu
- `for i in 1 2 3; do cargo run --release --bin jepa-cli -- verify-all ./artifacts; sha256sum artifacts/telemetry.json; done | awk '{print $1}' | sort -u | wc -l` = **1**

### AC-04 · T3, T7 · Bit-identical Android/Termux ↔ Ubuntu CI
- Chạy `sha256sum artifacts/telemetry.json` trên cả hai nền tảng: **2 SHA bằng nhau**, kèm output lệnh ghi trong `docs/company/jepa-v8-qa-report.md`
- Nếu vẫn lệch ULP: áp fallback integer fixed-point cho RNG và ghi rõ trong báo cáo QA (không bỏ qua / không giấu)

### AC-05 · T4 · Đặc tả 7 tab, nguồn dữ liệu từng biểu đồ, không CDN
- `grep -c '^## ' docs/company/jepa-v8-design.md` ≥ 7
- Text sketch liệt kê đủ 5 tab cũ + `Claims & Statistics` + `Planning Curve`, mỗi biểu đồ có path nguồn dữ liệu
- `grep -icE 'cdn|unpkg|jsdelivr' docs/company/jepa-v8-design.md` = **0**

### AC-06 · T5 · `studio_data.json` sinh tất định và đủ dữ liệu mới
- Chạy `python3 scripts/generate_studio_data.py` 2 lần liên tiếp → `sha256sum docs/studio_data.json` cho **1 giá trị**
- `python3 -c "import json; d=json.load(open('docs/studio_data.json')); print(sorted(d))"` có khóa cho SJ-1..5, bootstrap CI T13 và chuỗi budget curve T14 (`0.6→0.8→1.0`); mọi trường khớp danh sách T2

### AC-07 · T5 · 7 tab, giữ 5 id cũ, Python/WASM xanh, không CDN
- `grep -o 'data-v="[^"]*"' docs/index.html | sort -u` đúng **7** và chứa `v-mask`, `v-train`, `v-spectrum`, `v-planner`, `v-video`
- `python3 -m unittest discover -s tests -v` xanh (có test `studio_data` mới)
- `clang --target=wasm32 -nostdlib -O3 -Wl,--no-entry -Wl,--export-all -o docs/jepa_studio.wasm wasm/jepa_studio.c` rồi chạy lệnh node smoke trong `REPRO.md` §4 → xanh
- `grep -icE 'cdn|unpkg|jsdelivr|https?://' docs/index.html` = **0**

### AC-08 · T6 · Schema/docs `8.0.0`, 7/7 gate PASS, bảng paper khớp artifact
- `python3 -c "import json; assert json.load(open('artifacts/telemetry.json'))['schema_version']=='8.0.0'"`
- `head -1 CLAIMS.md`, `README.md`, `REPRO.md` và mục đầu `CHANGELOG.md` ghi `v8.0.0`
- `./target/release/jepa-cli verify-all ./artifacts | grep -c ' PASS'` = **7** và `./target/release/jepa-cli verify-all ./artifacts | grep -c ' FAIL'` = **0**
- `python3 scripts/generate_paper_tables.py && python3 -m unittest discover -s tests` xanh; `.github/workflows/ci.yml` có bước kiểm `docs/studio_data.json` khớp `artifacts/telemetry.json`

### AC-09 · T6, T7 · Không đổi kết luận khoa học SJ-1..5, mọi drift được báo cáo
- `grep -E 'Bị bác bỏ|Ủng hộ yếu|1\.0 = oracle|SJ-1/SJ-2/SJ-3 verified' CLAIMS.md` giữ nguyên verdict so với `git show v7.0.0:CLAIMS.md`
- `git diff v7.0.0..HEAD -- CLAIMS.md` không đảo hay xoá verdict
- Nếu metric thay đổi do RNG mới: `docs/company/jepa-v8-qa-report.md` có bảng giá trị trước/sau và giải thích rõ (không giấu)

### AC-10 · T7 · QA độc lập có kết luận, bằng chứng lệnh, audit phạm vi
- `docs/company/jepa-v8-qa-report.md` có `approved`, `score`, `issues`, `feedback` + output của `cargo test --release`, `unittest`, 3× `sha256sum`, node wasm smoke và `sha256sum` liên nền tảng
- `git diff --name-only v7.0.0..HEAD` (cả `jepa-neuralese` và `song-nguyet.github.io`) → **0** dòng thuộc `evolution/pending/current.md`, `PHASE0.md`, `bench/`
- Nếu reject: số vòng sửa lại ≤ 2 và vòng cuối `approved: true`

### AC-11 · T8 · Commit sạch, tag `v8.0.0`, release PDF/binary
- `git status --porcelain` trống; `git tag -l v8.0.0` = `v8.0.0`
- `git show --stat v8.0.0` liệt kê đủ nhóm sản phẩm bàn giao
- Workflow `release_matrix_and_pdf.yml` phát hành thành công `JEPA_Neuralese_Paper.pdf` + binary/wasm

### AC-12 · T8 · Hub satellite đúng 1 dòng, nhật ký công ty đầy đủ
- `grep -c 'v8.0.0' ../song-nguyet.github.io/CLAIMS.md` = **1** (dòng satellite mang SHA telemetry mới)
- `git -C ../song-nguyet.github.io diff --stat` chỉ đổi `CLAIMS.md`
- `evolution/log.md`, `lessons/<role>.md`, `metrics.md` có mục `v8.0.0`

## 6. Ranh giới phạm vi

- **Được phép sửa:** toàn bộ repo `jepa-neuralese` (code, test, telemetry, docs, paper, assets, CI).
- **Được phép ở T8 duy nhất:** đúng **1 dòng satellite** trong `../song-nguyet.github.io/CLAIMS.md` (cập nhật `v7.0.0 → v8.0.0`, SHA mới, không sửa phần Decalogy), cộng các file nhật ký tự tiến hoá được kế hoạch giao cho T8 (`evolution/log.md`, `lessons/<role>.md`, `metrics.md`).
- **TUYỆT ĐỐI KHÔNG ĐỤNG:** `evolution/pending/current.md` (đang bị workstream Phase 0 chiếm dụng), `PHASE0.md`, `bench/` của `song-nguyet.github.io`, và mọi file khác của hub. `git diff --name-only` của hub tại T8 phải chỉ trả `CLAIMS.md`.
- **Kiểm tra phạm vi bắt buộc ở T7:** đối chiếu `git diff --name-only` của cả hai repo trước khi QA `approved`.
