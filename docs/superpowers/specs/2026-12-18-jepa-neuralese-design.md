# JEPA-NEURALESE — Design Document

**Ngày:** 2026-12-18
**Trạng thái:** Draft, chờ duyệt
**Vị trí repo đề xuất:** `~/projects/jepa-neuralese`
**Tên đầy đủ:** JEPA-Neuralese — Spectral Latent-Predictive Architectures, Collapse Spectra & Pocket-Scale World Models
**Phiên bản mục tiêu:** `v1.0.0`
**Giấy phép:** MIT

---

## 1. Bối cảnh & Ý định

Người dùng muốn một repo về **JEPA (Joint Embedding Predictive Architecture)** đạt chuẩn "vũ trụ" của chuỗi **Post-Language Scientific AI** (`@song-nguyet`): vừa **khoa học** (toán hình thức, tái lập), vừa **sáng tạo** (góc riêng, không lặp lại I-JEPA/V-JEPA), vừa **ứng dụng** (có thứ chạy thật), phục vụ đồng thời ba mục đích:

1. **Học**: hiểu JEPA tới tận cùng.
2. **Nghiên cứu**: tạo một đóng góp mới trong hệ Neuralese.
3. **Ứng dụng**: có một world model / planner chạy được.

Repo được thiết kế theo đúng khuôn nhà đã kiểm chứng ở `koopman-neuralese` và `holoneuralese`: lõi Rust không phụ thuộc crate ngoài, studio WASM chạy trên GitHub Pages, paper LaTeX biên dịch thành PDF qua CI, `CLAIMS.md` + `REPRO.md`, README song ngữ, và dòng *evidence status* trung thực.

---

## 2. Mục tiêu / Phi mục tiêu / Phản mục tiêu

### 2.1 Mục tiêu (Goals)

- **G1 — Học:** 10 chương "field guide" có thể chạy từng bước, từ ý tưởng dự đoán trong không gian ẩn tới planning.
- **G2 — Khoa học:** 3 mệnh đề (proposition) + 2 phỏng đoán (conjecture) về hợp nhất **CCA × Koopman × JEPA**, mỗi cái có kiểm chứng số học trong test suite.
- **G3 — Ứng dụng:** studio WASM tương tác thật: vẽ mặt nạ, huấn luyện mô hình tí hon, xem phổ canonical, và planner trong môi trường đồ chơi.
- **G4 — Kỷ luật:** mọi con số xuất hiện trong paper/README đều có artifact JSON, seed, và lệnh tái lập trong `REPRO.md`.
- **G5 — Hình thức:** paper PDF biên dịch trong CI, release đa nền tảng, `CITATION.cff`, `.zenodo.json`, `codemeta.json`.

### 2.2 Phi mục tiêu (Non-goals)

- Không huấn luyện V-JEPA thật trên video/dataset lớn.
- Không nhắm SOTA trên ImageNet, Kinetics hay bất kỳ leaderboard nào.
- Không phải thư viện production cho người dùng cuối.
- Không dùng GPU, không dùng PyTorch làm phụ thuộc bắt buộc.
- Không đụng tới robot thật / phần cứng.

### 2.3 Phản mục tiêu (Anti-goals) — thứ khiến dự án thất bại dù "chạy được"

- Một bản sao I-JEPA khoác README đẹp, không có tuyên bố khoa học riêng.
- Số liệu không tái lập được, hoặc không có claims ledger.
- Tuyên bố vượt quá bằng chứng (overclaim) — đi ngược kỷ luật của cả chuỗi.
- Studio chỉ là ảnh tĩnh giả vờ tương tác.
- Lõi phụ thuộc torch/GPU, không chạy được trên chính chiếc máy này.

---

## 3. Ràng buộc

- **Phần cứng:** Android/Termux, CPU, một thiết bị; Rust host target + (nếu có) wasm32; Python có numpy.
- **Bundle nhà:** Rust core zero external crates; Python chỉ numpy; giao diện là HTML/JS thuần.
- **Bằng chứng:** "formal-model studio on synthetic systems" — không phải bằng chứng thực nghiệm về neuralese; external independent reproductions: 0.
- **Thời gian:** làm từng buổi, tổng dự kiến 16–20 buổi.

---

## 4. Các hướng đã cân nhắc (Approaches)

| # | Hướng | Lõi là gì | Ưu | Nhược |
|---|-------|-----------|----|-------|
| A | **Spectral JEPA** (lý thuyết) | Predictor tối ưu ≈ toán tử phổ / Koopman / CCA; collapse như một đặc trưng phổ; planning bằng eigenfunction | Đóng góp khoa học mạnh nhất; nối trực tiếp `koopman-neuralese`; dạy lý thuyết sâu | Toán có thể "ra kết quả đã biết"; khó hơn, rủi ro chệch hướng |
| B | **Pocket-JEPA Field Guide** (tái lập) | Cài tí hon I-JEPA → V-JEPA → LeJEPA → EB-JEPA, cùng bộ thước đo collapse, benchmark CPU-scale | Chắc chắn xong; học nhiều nhất; làm nền cho A và C | Ít mới; dễ thành "tutorial repo" |
| C | **Latent World Model Studio** (ứng dụng) | JEPA học world model của môi trường 2D, planner trong không gian ẩn, studio WASM | Ấn tượng khi demo; trực giác động lực học | Dễ thành đồ chơi nếu thiếu thước đo sắc |

**Đã chọn: hợp nhất có chủ đích** — B làm xương, A làm cơ quan khoa học, C làm mặt tiền. Lý do: người dùng trả lời "all" cho câu mục đích, và ba hướng này cộng sinh thật sự chứ không phải ghép cho đủ: benchmark của B là nơi kiểm chứng A, còn C là bằng chứng sống rằng biểu diễn của A dùng được.

**Đã loại:** các hướng không chọn (một repo V-JEPA thật, một repo ứng dụng web thuần) vì vượt ràng buộc tính toán hoặc thiếu chiều sâu khoa học.

---

## 5. Lựa chọn đã chốt (người dùng quyết)

- Chủ đề: JEPA.
- Ba mục đích cùng lúc: học, nghiên cứu, ứng dụng ("all").
- Tổ hợp ba hướng như trên ("theo đề xuất").

## 6. Tôi tự quyết (người dùng có thể sửa)

| Quyết định | Giá trị | Lý do |
|---|---|---|
| Vị trí repo | `~/projects/jepa-neuralese` | Cùng chỗ với các repo anh em |
| Ngôn ngữ lõi | Rust (zero-dep) + Python wrapper (numpy) + JS thuần | Khuôn nhà |
| Tên | `jepa-neuralese` | Nối tiếp `*-neuralese` |
| Paper | Tiếng Anh, LaTeX, biên dịch bằng Tectonic trong CI | Khuôn nhà |
| Mô hình tí hon | Encoder MLP `d=64`; ViT-lite patch 4×4 trên ảnh 16×16, 2 layer, 4 head | Chạy được trên CPU điện thoại |
| Dataset | Sinh bằng PRNG tất định trong Rust (không tải mạng) | Tái lập tuyệt đối |
| Seeds | `0..4` (5 seed cho mỗi thí nghiệm) | Thống kê tối thiểu mà đủ trung thực |
| Cắt scope | Video toy (T3) và EB-JEPA đầy đủ → `v1.1` | Giữ `v1.0.0` xong được |

---

## 7. Kiến trúc tổng thể

```
jepa-neuralese/
├── Cargo.toml                      # workspace, 4 crate
├── crates/
│   ├── jepa-core/                  # "vi mô" của mọi thứ: tensor, AD, layers, objective, diagnostics, spectral
│   │   └── src/
│   │       ├── lib.rs
│   │       ├── tensor.rs           # Tensor 2D + phép toán cơ bản
│   │       ├── autodiff.rs         # reverse-mode AD (tape) + gradient check
│   │       ├── layers.rs          # Linear, LayerNorm, GELU, softmax, attention
│   │       ├── optim.rs           # SGD, AdamW
│   │       ├── encoders.rs        # MLP encoder, ViT-lite
│   │       ├── masks.rs           # multi-block (I-JEPA), tube (video), temporal
│   │       ├── objectives.rs      # L2 latent, cosine, VICReg, SIGReg, energy + latent z
│   │       ├── diagnostics.rs     # ER, PR, κ, alignment/uniformity, covariance spectrum
│   │       ├── spectral.rs        # CCA solver (Jacobi), canonical spectrum, Koopman/EDMD
│   │       └── rng.rs             # PCG32 tất định
│   ├── jepa-world/                # môi trường đồ chơi + planner
│   │   └── src/{lib,env_pendulum,env_grid,env_particles,planner}.rs
│   ├── jepa-bench/                # T1–T5, metrics, report
│   │   └── src/{lib,tasks,metrics,report}.rs
│   └── jepa-cli/                  # `verify-all`, `bench`, `export`
│       └── src/main.rs
├── wasm/
│   └── jepa_studio.c              # C kernels → wasm (đường đã chứng minh ở koopman-neuralese)
├── docs/
│   ├── index.html                 # Live Studio 4 tab
│   ├── theory.md                  # 10 chương field guide
│   └── superpowers/specs/…        # tài liệu này
├── src/jepa_neuralese/            # wrapper Python: __init__.py, bench.py, plot.py, cli.py
├── tests/                         # pytest
├── paper/main_jepa_neuralese.tex
├── artifacts/                     # telemetry JSON (sinh ra, được commit)
├── assets/                        # PNG, social preview
├── scripts/
├── .github/workflows/{ci.yml,release_matrix_and_pdf.yml}
├── CLAIMS.md
├── REPRO.md
├── CITATION.cff
├── codemeta.json
├── .zenodo.json
├── LICENSE
└── README.md                      # song ngữ EN + VI, evidence status
```

---

## 8. Ba tầng khoa học

### 8.1 Tầng nền — Pocket-JEPA (Hướng B)

Cài đặt tí hon, cùng một giao diện, đủ để so sánh công bằng:

- **I-JEPA:** masking đa khối 4 target (15–20% diện tích, AR 0.75–1.5), context 85–100%.
- **V-JEPA-lite:** tube masking theo thời gian; ở `v1.0.0` chỉ có giao diện + unit test trên chuỗi tổng hợp cực nhỏ, bản đầy đủ đi cùng T3 ở `v1.1`.
- **LeJEPA:** SIGReg thay VICReg.
- **EB-JEPA:** có biến tiềm ẩn `z`; ở `v1.0.0` là stub dùng cho thí nghiệm T4b (xem §9.1), bản đầy đủ ở `v1.1`.

Ma trận so sánh ở `v1.0.0`: **MAE và SimCLR chỉ xuất hiện trong T1** (đây là task so sánh biểu diễn); T2 và T4 chỉ chạy các biến thể JEPA. Mỗi cấu hình chạy cùng tasks, cùng seeds, cùng ngân sách bước.

### 8.2 Tầng lõi khoa học — Spectral JEPA (Hướng A)

Đây là đóng góp gốc. Ký hiệu: `s_x = E_x(x)`, `s_y = E_y(y)`, predictor `P`, mục tiêu `L = E‖P(s_x) − sg(s_y)‖² + λ R(Z)`.

- **SJ-1 (Mệnh đề).** Với predictor tuyến tính `P(s) = A s` và **hai phía** đã được chuẩn hoá đẳng hướng (`Σ_xx = Σ_yy = I`), predictor tối ưu là `A = Σ_yx`, và SVD của nó cho đúng các **canonical correlations** `ρ_1 ≥ … ≥ ρ_d ∈ [0,1]`. Nếu chỉ chuẩn hoá target, giá trị kỳ dị của `A` **không** phải canonical correlations; khi đó phải dùng SVD của predictor đã chuẩn hoá `Σ_yy^{1/2} A Σ_xx^{1/2}`. Đây là phát biểu được kiểm chứng số học, không phải "JEPA = CCA" nói chung.
- **SJ-1b (Phỏng đoán).** Khi encoder phi tuyến được huấn luyện đồng thời, phổ canonical đo được tiến về phổ CCA trên các biến nội dung thật. Kiểm chứng: so `ρ_k` của mô hình đã huấn luyện với CCA oracle trên T1.
- **SJ-2 (Mệnh đề).** Hạng hiệu dụng của phân bố target bằng số `ρ_k` dương; do đó **collapse ⇔ phổ canonical tập trung ở 0** và có thể đo bằng entropy phổ. SIGReg ép `Σ_yy` đẳng hướng ⇒ `ρ_k` là toàn bộ thông tin dự đoán được.
- **SJ-3 (Mệnh đề).** Khi context/target là hai mốc thời gian `h_t`, `h_{t+1}`, predictor tuyến tính tối ưu chính là toán tử **EDMD/Koopman** giới hạn trên span của embedding; eigenfunction của nó là các mode chậm, và `ρ_k` khớp với |eigenvalue| trên các mode bất biến.
- **SJ-4 (Phỏng đoán).** Biến tiềm ẩn `z` của EB-JEPA có thể chọn chính là các **mode dư** (canonical correlation `ρ_k` thấp) — tức phần không dự đoán được từ ngữ cảnh. Kiểm chứng: so sánh `z` học được với không gian dư phổ.
- **SJ-5 (Phỏng đoán).** Planner dùng khoảng cách có trọng số phổ `Σ_k (1−ρ_k)‖φ_k(s) − φ_k(s*)‖²` (eigenfunction) thắng planner MLP-MPC ở horizon dài trên T5. Kiểm chứng bằng benchmark.

Ba mệnh đề được viết với proof sketch trong `paper/` và `docs/theory.md`; hai phỏng đoán được kiểm bằng số liệu, ghi trung thực là phỏng đoán.

### 8.3 Tầng ứng dụng — Latent World Model Studio (Hướng C)

Môi trường đồ chơi viết bằng Rust, tất định, không phụ thuộc:

- **E1 Pendulum swing-up** (động lực học phi tuyến, có mặt bằng ổn định để so sánh).
- **E2 Grid maze** (rời rạc, planner rõ ràng).
- **E3 Particle goal** (liên tục 2D, đủ nhanh cho CEM).

Planner: **CEM** trong không gian ẩn trên năng lượng JEPA. Năm planner được so sánh:

- (a) **oracle** — biết động lực học thật (cận trên lý thuyết);
- (b) **random shooting** (cận dưới);
- (c) **pixel-MPC** — CEM trên quan sát thô;
- (d) **MLP-MPC** — predictor MLP trong không gian ẩn;
- (e) **spectral-MPC** — eigenfunction với trọng số phổ `(1−ρ_k)`.

Điều kiện công bằng: cùng ngân sách mẫu CEM, cùng số vòng lặp, cùng dữ liệu huấn luyện world model. Hai horizon: ngắn `H=5`, dài `H=25`. **SJ-5 chỉ được coi là được ủng hộ** nếu spectral-MPC có success rate cao hơn MLP-MPC ở `H=25` với khoảng tin cậy 95% không chồng lấp trên 5 seed, và không tệ hơn ở `H=5`; steps-to-goal báo cáo kèm nhưng không phải tiêu chí thắng. Studio hiển thị quỹ đạo, đám mây ẩn, và bản đồ năng lượng khi kéo mục tiêu.

---

## 9. Benchmark & Bằng chứng

### 9.1 Tasks

| Mã | Task | Đo gì | v1.0.0 |
|----|------|-------|--------|
| T1 | Nuisance Images | Biểu diễn giữ nội dung, bỏ nhiễu không dự đoán được (so MAE / SimCLR / JEPA) | ✔ |
| T2 | Sprite Classification | Linear probe + kNN trên ảnh 16×16 sinh tất định | ✔ |
| T3 | Video Sprites | Dự đoán khung hình tương lai | v1.1 |
| T4 | Dynamics | Dự đoán `k`-bước trên pendulum/Lorenz ẩn. **Pendulum:** chuẩn = tuyến tính hoá giải tích quanh điểm cân bằng → kiểm chứng SJ-3 với dung sai 5% tương đối trên |μ| dẫn đầu. **Lorenz:** chỉ minh hoạ định tính (thứ tự mode dẫn đầu, Jacobian tại điểm bất động), không tuyên bố số. | ✔ |
| T4b | Residual Alignment | So khớp `z` học được (EB-JEPA stub) với không gian con canonical `ρ_k` thấp bằng principal angles; nếu không tách được thì báo cáo là kết quả âm. | ✔ |
| T5 | Planning | Thành công, số bước, thời gian trên E1–E3 | ✔ |

### 9.2 Metrics

- Chất lượng: linear probe top-1, kNN top-1, `k`-step MSE.
- Biểu diễn: **ER** (effective rank), **PR** (participation ratio), **κ** (SIGReg statistic), phổ canonical `ρ`, spectral gap `Δρ`, spectral efficiency `Σρ_k²/d`.
- Bất biến: khoảng cách biểu diễn dưới phép biến đổi nhiễu.
- Ứng dụng: planning success rate, steps-to-goal, wall-clock.
- Mọi metric ghi kèm mean ± std trên 5 seed.

### 9.3 Bằng chứng

- `artifacts/telemetry.json` — toàn bộ số liệu thô, sinh bởi `jepa-cli verify-all`.
- `CLAIMS.md` — mã tuyên bố (`SJ-1`…`SJ-5`, `T1`…) → artifact field → giới hạn.
- `REPRO.md` — lệnh chính xác trên máy này và trên CI.
- Dòng evidence status trong README: *formal-model studio on synthetic systems; external independent reproductions: 0 (2026-12-18).*

---

## 10. Paper

`paper/main_jepa_neuralese.tex` (tiếng Anh), cấu trúc:

1. Introduction & motivation
2. Background: JEPA, energy-based view, collapse regularizers (VICReg, SIGReg)
3. **Spectral JEPA**: từ CCA tới Koopman (SJ-1, SJ-1b, SJ-3)
4. **Collapse Spectrum** & residual latents (SJ-2; SJ-4 là thí nghiệm thăm dò T4b, báo cáo cả kết quả âm nếu có)
5. Pocket-JEPA benchmark (T1, T2, T4)
6. Spectral planning (SJ-5, T5)
7. Discussion & limitations (synthetic, no external reproductions)
8. Reproducibility appendix (seeds, commands, artifact hashes)

Biên dịch: Tectonic trong `release_matrix_and_pdf.yml`; PDF đính kèm release.

---

## 11. Studio WASM (`docs/index.html`)

Bốn tab, mọi thứ tất định theo seed:

1. **Mask Painter** — vẽ/ngẫu nhiên hoá multi-block mask I-JEPA, hiện context vs target.
2. **Train** — phát lại đường loss + ER + κ từ artifact; đổi mask để chạy forward pass tương tác.
3. **Canonical Spectrum** — biểu đồ `ρ_k`, spectral gap, chỉ số collapse.
4. **Planner Playground** — kéo mục tiêu trong E1–E3, xem rollout CEM và bản đồ năng lượng ẩn.

Mức tương thích: **không cam kết bit-parity** với telemetry của Rust. WASM chỉ cần **forward pass** (encoder, predictor, CEM) — không port autodiff. Tab Spectrum hiển thị số liệu thật đọc từ `artifacts/telemetry.json`; tab Train phát lại đường cong từ artifact và cho phép đổi mask để xem forward; tab Planner dùng trọng số đã huấn luyện xuất sang JSON. Nếu sau này cần parity chính xác, đó là hạng mục `v1.1`.

Đường build: C kernels → `wasm32` như `koopman-neuralese` (đã chứng minh trên máy này). Nếu `rustup target add wasm32-unknown-unknown` khả dụng thì ưu tiên Rust→wasm với export `#[no_mangle] extern "C"`; quyết định cuối thuộc builder.

---

## 12. CI/CD & Phát hành

- `ci.yml`: `cargo test --release` → `cargo run --release --bin jepa-cli -- verify-all artifacts` → `python -m pytest` → build wasm.
- `release_matrix_and_pdf.yml`: cross-build (Linux/macOS/Windows), Tectonic PDF, GitHub Release khi tag `v*`.
- Release `v1.0.0` kèm PDF, binary, wheel/sdist.
- `.zenodo.json`, `CITATION.cff`, `codemeta.json` ngay từ P0.

---

## 13. Lộ trình (Roadmap)

| Pha | Nội dung | Đầu ra kiểm tra được | Dự kiến |
|-----|----------|----------------------|---------|
| **P0** | Khung repo: workspace, LICENSE, CITATION, pyproject, CI rỗng, README stub, CLAIMS/REPRO rỗng | `cargo test` xanh với 1 test; CI chạy | 0.5 buổi |
| **P1** | `jepa-core` vi mô: tensor, reverse-mode AD, Linear/LayerNorm/GELU/attention, AdamW | Gradient check sai số < 1e-6 cho mọi op | 2–3 buổi |
| **P2** | JEPA machinery: MLP/ViT-lite encoder, multi-block masks, EMA target, objectives L2/cosine/VICReg/SIGReg, diagnostics ER/PR/κ/CCA | Test giải tích: SIGReg trên Gauss ≈ 0; VICReg trên hằng ≈ 0; CCA trên cặp tuyến tính = giá trị lý thuyết | 2 buổi |
| **P3** | Tasks T1, T2 + artifacts + biểu đồ | `verify-all` sinh JSON khớp cam kết ± dung sai | 2 buổi |
| **P4** | Spectral JEPA: CCA solver Jacobi, predictor phổ, kiểm chứng số SJ-1/SJ-1b/SJ-2/SJ-3, `docs/theory.md` 10 chương | Test số khớp mệnh đề; 10 chương chạy được | 2 buổi |
| **P5** | `jepa-world`: E1–E3, CEM, 5 planner (§8.3); T4, T4b, T5 | Bảng planning success §9.1 | 2–3 buổi |
| **P6** | Studio WASM 4 tab (forward-only) | Mỗi tab tương tác thật, tất định theo seed; Spectrum khớp artifact | 2 buổi |
| **P7** | Paper LaTeX + PDF trong CI | PDF build xanh; số trong paper truy vết được về artifact | 2 buổi |
| **P8** | Đóng gói `v1.0.0`: README song ngữ, CLAIMS, REPRO, release, Zenodo | Tag `v1.0.0`, CI xanh, mọi tuyên bố có ledger | 1 buổi |

Tổng: **16–20 buổi**. `v1.1` (sau đó): T3 video, EB-JEPA đầy đủ với SJ-4.

---

## 14. Rủi ro & Giảm thiểu

| # | Rủi ro | Giảm thiểu |
|---|--------|------------|
| R1 | AD vi mô có bug, kết quả âm thầm sai | Gradient check bắt buộc; kiến trúc cố định nhỏ; test giải tích độc lập |
| R2 | SJ-1 trùng kết quả đã biết (CCA/spectral SSL) | Định vị là *hợp nhất* + *đặc trưng collapse* + *planning*; trích dẫn đầy đủ; đóng góp nằm ở SJ-2…SJ-5 |
| R3 | Huấn luyện CPU quá chậm | d=64, ảnh 16×16, batch 64, giới hạn bước; ngân sách wall-clock ghi trong bench |
| R4 | WASM target không có trên máy | Fallback C kernels như `koopman-neuralese` |
| R5 | Scope phình | T3 + EB-JEPA đầy đủ chốt sang `v1.1`; mọi thêm mới phải vào CLAIMS |
| R6 | Overclaim | Evidence status + giới hạn ghi ngay trong CLAIMS từ P0 |

---

## 15. Còn để builder tự quyết

- Kích thước chính xác của MLP/ViT-lite và số bước huấn luyện trong ngân sách CPU.
- Đường wasm (C hay Rust) sau khi thử trên máy.
- Chi tiết style biểu đồ và bố cục studio.
- Thứ tự test trong mỗi crate, đặt tên file cụ thể.
- Có thêm T2 bằng MNIST tải về hay chỉ sprite sinh tất định (mặc định: sprite).

## 16. Định nghĩa hoàn thành (`v1.0.0`)

- CI xanh trên `main`; `jepa-cli verify-all` sinh telemetry khớp cam kết trong paper.
- Paper PDF build trong release.
- Studio chạy trên GitHub Pages, cả 4 tab hoạt động.
- `CLAIMS.md` đầy đủ, mỗi tuyên bố có artifact field + giới hạn.
- `REPRO.md` chạy lại được trên máy này từ đầu.
- README song ngữ + evidence status.
- Tag `v1.0.0` với PDF, binary, wheel.

---

## 18. Addendum v1.1.0 (2026-12-19)

Sau khi v1.0.0 được tag, các hạng mục đã dời lại ở §6/§13 được triển khai:

- **T3 Video Sprites**: `data::gen_video` (sprite di chuyển tất định), `masks::sample_tube` (che một vùng không gian qua mọi khung), `training::train_video_jepa` (dự đoán biểu diễn khung tương lai). Kết quả ban đầu `6.873 ± 1.199` / probe `0.488` **đã bị thu hồi** do lỗi optimizer v1.3; số hiện tại `T3.future_latent_mse_mean=2.250`, `T3.linear_probe_mean=0.391`.
- **EB-JEPA đầy đủ cho SJ-4**: `eb::infer_z` inference `z` bằng 16 bước reverse-mode GD trên `E = Σ‖P([s_x|z]) − s_y‖² + λ‖z‖²`; predictor được fit ridge với cột `z` khởi tạo tất định (nếu không, gradient bằng 0). `T4b.z_norm_mean = 0.102`, góc principal `0.571 ± 0.475` rad → **exploratory/inconclusive**, không nâng thành mệnh đề.
- **Studio tab 5**: tube masking từ kernel WASM `tube_sample`.
- Schema telemetry nâng lên `1.1.0`; 6 task; 23 test Rust + 4 test Python.

Không thay đổi các mệnh đề SJ-1/SJ-2/SJ-3 hay kết quả SJ-5 (vẫn không được ủng hộ). PDF paper vẫn do Tectonic trong CI biên dịch.

## 32. Addendum v7.0.0 (2026-12-24)

T14 khép vòng planning: EDMD lifted + CEM 24×3 → 0.6, 96×6 → 0.8, **192×10 → 1.0 = oracle**. World model SJ-3 là đủ; không cần metric ρ đặc biệt. Cũng sửa CI (sinh bảng trước test) và tolerance test để tránh lệch 1 ULP giữa Android/Ubuntu (v6.0 CI từng fail vì `T9.rho_gap_std` 0.0207 vs 0.0208). Schema `7.0.0`, SHA `e5b1cc15de32e6a6…`.

## 31. Addendum v6.0.0 (2026-12-23)

T13 settle SJ-4 bằng thống kê: 50 seed, 2000 bootstrap, null ngẫu nhiên → góc 0.829, CI95 [0.717, 0.942], null 0.795, z thắng null 44%. `z_norm=0.103` có tín hiệu nhưng sai hướng → **SJ-4 bị bác bỏ** có sức mạnh thống kê; rút lại "inconclusive". Đây là tuyên bố cuối cùng được settle: SJ-1/2/3 verified, SJ-1b weak support, SJ-4 refuted, SJ-5 not supported. Schema `6.0.0`, SHA `aca31f3fb3aa4f08…`.

## 30. Addendum v5.0.0 (2026-12-23)

T12 phân rã gap planning 0.6→1.0: Lifted + CEM 96×6 đạt **0.8** true success (Linear 0.6 cả hai ngân sách; Lifted 24×3 = 0.6); RMSE 0.0058→0.0424 qua 25 bước. Kết luận: nút thắt còn lại là **ngân sách tối ưu CEM**, không phải world model SJ-3. Nhiều negative result trước bị giới hạn bởi 24×3 CEM. Schema `5.0.0`, SHA `c14edf9c879b6747…`.

## 29. Addendum v4.0.0 (2026-12-22)

Hiệu chỉnh phương pháp luận: T5–T10 chấm success bằng cost dự báo của model, oracle dùng `simulate()` thật. T11 execute action thật + receding horizon: mọi planner học được **0.6**, oracle **1.0**; lợi thế metric ρ của T10 biến mất → artifact phép đo. SJ-5 trở lại **not supported** dưới đánh giá công bằng. Schema `4.0.0`, SHA `ab803525540b94c9…`.

## 28. Addendum v3.0.0 (2026-12-22)

T10 cô lập metric planning: EDMD lifted model cố định, chỉ đổi weights — Euclid **0.2**, `1−ρₖ` **0.4**, precision `1/σₖ²` **0.4**, oracle **1.0**. Proposition "Metric sensitivity" trong paper: `ρₖ = 1 − c·σₖ² + o(σₖ²)` → SJ-5 là inverse-uncertainty reweighting. SJ-5 được **phục hồi một phần**; bốn lần bác bỏ trước bị confound bởi đổi model. Schema `3.0.0`, SHA `a25015cf6fef492b…`.

## 27. Addendum v2.0.0 (2026-12-22)

Paper monograph đầy đủ: proof SJ-1/2/3, phân tích SJ-1b/4/5, related work, negative results, 10 bảng sinh tự động từ telemetry (`scripts/generate_paper_tables.py`). CI sinh bảng trước khi biên dịch PDF. Schema `2.0.0`, SHA `7eadcdadecf3a11c…`; metric không đổi so với v1.9.0.

## 26. Addendum v1.9.0 (2026-12-21)

`gen_content_batch` exposes true content variables (one-hot class + position); T9 trains JEPA on that exact batch and compares CCA with raw-pixel oracle. Learned top-4 ρ sum **3.9537** vs oracle **3.9883**, gap **0.0346** — SJ-1b weakly supported on this synthetic toy. Refactor preserved RNG continuity so all pre-v1.9 telemetry (e.g. T2 ER 4.99) is unchanged. Schema `1.9.0`, SHA `141b0b64989c9828…`.

## 25. Addendum v1.8.0 (2026-12-21)

Future work từ `NEGATIVE_RESULTS.md` đã được thực hiện: `LiftedModel` (EDMD trên 10 observables) và `SpectralLiftedModel` (ρ-weighted), task T8. Kết quả H=25: LinearMpc = LiftedMpc = SpectralLiftedMpc = **0.2**, Oracle = **1.0**. SJ-5 bị bác bỏ lần thứ tư, kể cả với world model mà SJ-3 dự đoán là đúng. Schema `1.8.0`, SHA `d09ca1a4459f64b3…`.

## 24. Addendum v1.7.0 (2026-12-21)

`canonical_directions` trả về hướng canonical trong target space theo thứ tự ρ giảm. SJ-4 được đo với reference đúng: góc giữa `z` và hướng low-ρ là **0.526 ± 0.343** rad (~30°), tốt hơn nhưng vẫn inconclusive. Schema `1.7.0`, SHA `1412ea4fb9929443…`.

## 23. Addendum v1.6.0 (2026-12-21)

`ObservablePendulum` bổ sung ω vào observation `[sin θ, cos θ, ω]` — loại confound "thiếu vận tốc" của T5/T6. SJ-5 được thử lần thứ ba: learned planner nhích 0.0 → 0.2 nhưng spectral/eigen vẫn **bằng MLP-MPC**, oracle 1.0. Kết luận: SJ-5 không được ủng hộ, và không phải do quan sát thiếu. Schema `1.6.0`, SHA `3eed29674b4fd967…`.

## 22. Addendum v1.5.0 (2026-12-20)

`NoisyPendulum` (nhiễu tất định ở kênh 2) cho ρ₁=0.999, ρ₂=0.850, gap 0.149 — SJ-5 được thử lại trong điều kiện trọng số phổ thực sự khác nhau. Kết quả: spectral-MPC / EigenMpc / MLP-MPC đều **0.0** success ở H=25; oracle 1.0. SJ-5 **vẫn không được ủng hộ**, và lần này không phải do ρ bằng nhau. Schema `1.5.0`, SHA `ce65852380eb9ea7…`.

## 21. Addendum v1.4.0 (2026-12-20)

Lấp khoảng trống `VitLite`: giờ được huấn luyện thật với multi-block mask thay vì chỉ có trong studio. Trên sprite 4×4, I-JEPA-ViT **underperforms**: probe 0.296 ≈ chance, ER 1.067 ≈ collapse, invariance 0.410.negative result được báo cáo trung thực. Schema `1.4.0`, artifact SHA `9c5a7bef57b53e7b…`.

## 20. Addendum v1.3.0 (2026-12-20) — correction

**Lỗi thật được phát hiện:** `AdamW::step` thay thế `Var` trong params `Vec`, trong khi layer vẫn giữ Rc node cũ → encoder **không hề cập nhật**. Mọi số học tập của v1.0.0–v1.2.0 bị thu hồi (SJ-1/SJ-2/SJ-3 và env/planner không ảnh hưởng). Sửa: leaf value nằm trong `RefCell`, optimizer gọi `Var::set_value` qua Rc; regression `layers.rs::adamw_updates_through_rc_clone`.

SimCLR chuyển từ stub sang **InfoNCE thật** (negative trong batch, τ=0.5). Sau sửa, T1 phân biệt được: invariance SimCLR 0.725 > MAE 0.717 > JEPA 0.713, nhưng probe JEPA 0.890 > SimCLR 0.885 > MAE 0.821 — JEPA thắng probe, thua invariance. Schema `1.3.0`, artifact SHA `f9b64d307642e93c…`.

## 19. Addendum v1.2.0 (2026-12-20)

- **T1 không còn bão hoà**: thay kNN (=1.0) bằng `invariance_score = 1 − dist(E(x),E(x'))/dist(E(x_i),E(x_{i+1}))`. Kết quả **0.725 ± 0.016** — nhưng MAE, SimCLR, JEPA **bằng nhau**, nên vẫn không có bằng chứng JEPA vượt baseline.
- **SJ-5 thử lại công bằng hơn**: `EigenModel` dùng eigenbasis Koopman với trọng số ρ_k; planner thứ 6 trong T5. Vẫn **0.2** success ở H=25 = MLP-MPC; oracle = 1.0. SJ-5 **không được ủng hộ**.
- Schema telemetry `1.2.0`; 23 test Rust + 4 test Python xanh.

## 17. Các quyết định đã chốt sau builder check (2026-12-18)

| Câu hỏi của reviewer | Quyết định |
|---|---|
| SJ-1 phát biểu gì? | Tách đôi: **SJ-1** = mệnh đề đại số với **hai phía** đã whitened (nếu không thì dùng SVD của predictor đã chuẩn hoá); **SJ-1b** = phỏng đoán hội tụ CCA khi encoder học, kiểm trên T1. Không phát biểu "JEPA = CCA" chung chung. |
| V-JEPA-lite và ma trận baseline? | V-JEPA-lite ở `v1.0.0` chỉ là giao diện + unit test chuỗi cực nhỏ; đầy đủ cùng T3 ở `v1.1`. MAE/SimCLR chỉ có trong T1; T2/T4 chỉ so các biến thể JEPA. |
| Chuẩn Koopman cho T4? | Pendulum: tuyến tính hoá giải tích (kiểm chứng, dung sai 5% tương đối trên |μ| dẫn đầu). Lorenz: chỉ minh hoạ định tính, không tuyên bố số. Tránh vòng tròn EDMD-từ-chính-dữ-liệu-đó. |
| SJ-4 ở `v1.0.0`? | Giữ, nhưng chỉ là thí nghiệm thăm dò **T4b** (principal angles giữa `z` và không gian con `ρ` thấp); kết quả âm được báo cáo trung thực trong paper. |
| Planner và tiêu chí thắng của T5? | 5 planner (oracle, random, pixel-MPC, MLP-MPC, spectral-MPC); cùng ngân sách CEM và dữ liệu; `H=5` và `H=25`; SJ-5 chỉ được ủng hộ nếu success rate ở `H=25` thắng MLP-MPC với CI 95% không chồng lấp trên 5 seed và không tệ hơn ở `H=5`. |
| Parity của Studio? | Không cam kết bit-parity. WASM **forward-only** (không port AD). Spectrum đọc artifact thật; Train phát lại đường cong + forward tương tác; Planner dùng trọng số xuất JSON. |
