# Negative Results — jepa-neuralese

> Mục đích: ghi lại những gì **không** hoạt động, để người đọc không tốn công lặp lại
> và để các tuyên bố tiêu cực được trích dẫn như kết quả thật, không phải lỗi ẩn.
> Mọi số ở đây truy về `artifacts/telemetry.json` (schema 29.0.0, 39 tasks, metrics-only SHA
> `7444d2b6759e1c94…`) qua `CLAIMS.md`. Paper tables cũng sinh tự động từ artifact.

---

## 1. SJ-5 — planner phổ không thắng MLP-MPC

**Tuyên bố bị bác bỏ:** dùng khoảng cách có trọng số phổ
`Σ_k (1−ρ_k)‖φ_k(s)−φ_k(s*)‖²` sẽ lập kế hoạch tốt hơn predictor MLP ở horizon dài.

Bốn lần thử, bốn lần thất bại:

| Task | Điều kiện | MLP / learned | Spectral / Eigen | Oracle |
|---|---|---|---|---|
| T5 | pendulum, ρ₁≈ρ₂≈1 | 0.0 | 0.0 | **1.0** |
| T6 | `NoisyPendulum`, ρ gap 0.116 | 0.0 | 0.0 | **1.0** |
| T7 | `ObservablePendulum` `[sin,cos,ω]` | 0.0 | 0.0 | **1.0** |
| T8 | EDMD lifted-space (10 observables) | 0.0 | 0.0 | **1.0** |

**Hiệu chỉnh phương pháp luận (v4.0):** các bảng trên đo success bằng *chi phí dự báo của chính model*, trong khi oracle dùng `simulate()` thật — so sánh không công bằng. T11 chạy action thật trên môi trường:

| Planner (cùng EDMD model) | True success H=25 |
|---|---|
| Open-loop uniform / ρ | 0.3 / 0.3 |
| Receding-horizon uniform / ρ | 0.5 / 0.5 |
| Oracle | 1.0 |

Sau khi sửa dynamics pendulum thành gravity thật `ω' = a − 0.5·sin(θ)` (v8.1.0) và mở rộng lên 20 planning seeds (v8.2.0), planner receding-horizon đạt **50%**, open-loop **30%**. **Lợi thế metric ρ vẫn biến mất** dưới đánh giá thật: mọi metric bằng nhau. Vậy "metric sensitivity" của T10 là artifact của phép đo; SJ-5 không có lợi thế thật về success cuối cùng.

**Bài học thiết kế:** luôn đánh giá planner bằng kết quả môi trường thật, không bằng cost nội bộ của world model. Khoảng cách còn lại tới oracle (0.6 → 1.0 cho MPC) là bài toán mở.

---

## 2. Planning stays below oracle on the real pendulum (v8.1.0 corrected)

> **Corrections:** v8.0.3 fixed `collect_transitions` mutating the caller env
> (it silently overrode the planner's `reset(seed + offset)`); v8.1.0 fixed the
> pendulum dynamics to include gravity (`ω' = a − 0.5·sin(θ)` instead of the
> gravity-free `sin(ω)` term). All dynamics-dependent numbers below are from
> the corrected environment. Earlier 1.0 = oracle claims are withdrawn.

T12 varies CEM budget and model class, always grading on true rollout (**20 planning seeds**, v8.2.0):

| Model | Budget 24×3 | Budget 96×6 |
|---|---|---|
| Linear | 0.10 | 0.25 |
| EDMD Lifted | 0.20 | 0.30 |
| Oracle | 1.0 | 1.0 |

Lifted held-out 1-step RMSE is $0.0094$, growing to $1.0558$ over 25 open-loop steps
($\approx112\times$ error accumulation; model fit on prefix, scored on the final unseen horizon; some seeds blow up). With 20 planning seeds the counts remain noisy and low: neither budget nor model class closes the gap. T14 extends the curve
to $192\times10$ CEM: open-loop 0.45 (24×3) → 0.45 (96×6) → 0.40 (192×10),
receding MPC 0.65/0.70/0.70, oracle 1.0. More CEM budget does not help
open-loop planning on this harder pendulum; the gap to oracle remains open.

**Bài học:** sau khi sửa cả reset trạng thái và gravity, luận điểm "ngân sách đủ
để đạt oracle" không còn đứng vững: T14 open-loop chỉ 0.40–0.45 khi tăng ngân sách
(20 planning seed, nhiễu), MPC 0.65–0.70 dưới oracle 1.0; cần nhiều seed hơn và một
planner/objective tốt hơn.

## 2b. Transfer sang CartPole: SJ-5 vẫn không có lợi thế (v9.0.0)

T15 lặp đánh giá trên môi trường thứ hai — CartPole lực liên tục (obs 5-D,
gravity thật, horizon 15, 20 seeds, chấm trên môi trường thật):

| Planner (24×3) | True success |
|---|---|
| Random | 0.05 |
| Eigen (ρ-mode) | 0.10 |
| Linear (MLP-MPC) | 0.15 |
| Spectral | 0.15 |
| Oracle (true-dynamics CEM) | 1.00 |

Mở rộng v10.0.0 (cùng 20 seeds, horizon 15): budget lớn 96×6 cho Linear/Spectral/Eigen = `0.05/0.05/0.00`; MPC short_h=5 cho Linear/Spectral/Eigen/Oracle = `0.10/0.10/0.05/0.90`. Spectral **không vượt** Linear ở mọi chế độ; oracle mở đầu vẫn cách xa.

Môi trường thứ ba **T16 SpringMass** (dao động phi tuyến `x''=-2x-0.2v-0.5x³+a`, goal x=0.5, horizon 25, 20 seeds): Random `0.20`, Linear = Spectral = Eigen `0.30`, Oracle `1.00` — không có lợi thế phổ. Đây là các lần bác bỏ thứ năm/sáu của SJ-5 trên các họ động lực khác.

---

## 2c. Transfer suite T17–T20 (v11.0.0)

Bốn môi trường/task mới, 20 seeds, true environment rollout:

| Task | Env | Linear | Spectral | Eigen | Random | Oracle |
|---|---|---|---|---|---|---|
| T17 | DoublePendulum (4-D) | 0.80 | 0.80 | 0.80 | 0.70 | 0.85 |
| T18 | Acrobot (6-D trig) | 0.95 | 0.95 | 0.95 | 0.65 | 1.00 |
| T19 | MountainCar (2-D) | 0.25 | 0.25 | 0.20 | 0.10 | 1.00 |
| T20 | PixelCartPole 4×4 (16-D) | 0.00 | 0.00 | 0.00 | 0.00 | 0.95 |

Spectral **không vượt** Linear ở bất kỳ môi trường nào. T20 là negative result rõ
cho pixel-space planning với linear model trên ảnh thô: oracle 0.95 nhưng mọi
planner học đều 0.0.

---

## 2d. T21 — latent PCA encoder vẫn thất bại trên pixel CartPole (v12.0.0)

T21 học PCA basis không giám sát từ pixel transitions của `PixelCartPole` (16-D → latent 6-D), fit `LinearModel` trong latent, rồi CEM trên latent (20 seeds, horizon 15):

| Planner | True success |
|---|---|
| PixelLinear (raw pixels) | 0.00 |
| LatentPCA (PCA encoder + linear latent dynamics) | 0.00 |
| Oracle (true-dynamics CEM) | 0.95 |

PCA tuyến tính không đủ để tách trạng thái CartPole từ ảnh 4×4; cả planning trực tiếp trên pixel lẫn trong latent PCA đều thất bại trong khi oracle đạt 0.95. Cần encoder phi tuyến/JEPA thật sự.

---

## 2e. T22 — fixed quadratic features cũng thất bại trên pixel CartPole (v14.0.0)

T22 dùng feature map thủ công `[p, p²]` (32-D) + LinearModel trong feature space: QuadraticFeatures **0.0** vs Oracle **1.0** (50 seeds, horizon 15). Pixel planning vẫn là negative result ở tầng feature tuyến tính/thủ công; cần encoder phi tuyến học được.

---

## 2f. T26 — TriplePendulum hỗn loạn (v19.0.0)

T26 (50 seeds, horizon 25): Random 0.22, Linear = Spectral = Eigen 0.34, Oracle 0.38. Ngay cả oracle CEM mở chỉ đạt 0.38 trên hệ hỗn loạn 3 mắt; mọi planner học đều bằng nhau và gần oracle — không có lợi thế phổ.

---

## 2g. T27 — dữ liệu thật (digits) hoạt động tốt (v20.0.0)

Trên subset digits thật đã commit (`assets/digits_subset.csv`, 240 mẫu, BSD), held-out nửa sau: learned CCA top-4 **3.719** vs oracle pixel **3.912** (gap **0.194**), eval probe **0.958** (50 seeds). Trái với ComplexSprite tổng hợp (gap 1.258, probe 0.408), encoder học giữ tốt nội dung digit thật.

---

## 2h. T28 — scaling full digits chưa cải thiện với cùng ngân sách epoch (v22.0.0)

Full digits 1796 mẫu (80/20 stratified), MLP hidden 48, latent 16, chỉ 4 epochs (100 seeds): learned **3.226** vs oracle **3.735** (gap **0.509**), eval probe **0.756**. Kém hơn T27 subset 240 (gap 0.197, probe 0.948) — thêm data + encoder rộng hơn nhưng ít epoch hơn nên chưa scale thành công; cần tuning ngân sách train.

---

## 2i. T29 — controlled scaling vẫn không vượt T27 subset (v23.0.0)

Full digits 1796 (80/20), encoder/budget giống T27 (hidden32, d16, 12 epochs, 100 seeds): learned **3.251** vs oracle **3.735** (gap **0.484**), eval probe **0.710** — gần ngang T28 (gap 0.509) và vẫn kém xa T27 subset 240 (gap 0.197, probe 0.948). Thêm dữ liệu đơn thuần không cải thiện representation với objective/encoder hiện tại.

---

## 2j. T30 — scaling hiệu quả khi tăng capacity/depth (v24.0.0)

Full digits 1796 (80/20), MLP hidden64 depth2 latent32, 8 epochs (100 seeds): learned **3.565** vs oracle **3.735** (gap **0.170**), eval probe **0.836**. Đây là gap tốt nhất trên full digits — vượt T27 subset 240 (gap 0.197), T28 (0.509) và T29 (0.484). Kết luận: scaling dữ liệu cần đi cùng capacity/depth phù hợp.

---

## 2k. SJ-6 TD energy head chưa đạt gate (v25.0.0)

T32 dùng `TorqueLimitedPendulum` (max torque 0.3, goal upright, horizon 30), 50 seed tất định, CEM 24×3 trên frozen EDMD lift, chấm bằng môi trường thật:

| Planner | True success |
|---|---:|
| L2 | 0.780 |
| SpectralRho | 0.820 |
| TD energy | **0.900** |
| Oracle | 1.000 |

TD tốt hơn L2 **+0.120**, nhưng gate pre-registered yêu cầu **≥ +0.15**, 95% bootstrap CI không chồng lấn (L2 [0.660,0.900], TD [0.820,0.980] vẫn chồng nhau) và Welch `p=0.1005 < 0.05` nên **SJ-6 không được ủng hộ**. Bellman residual trung bình của head T32 là 0.339; T31 trên (Noisy)Pendulum chỉ đạt delta tốt nhất H≤8 là +0.080.

**v26.0.0 follow-up — terminal 3-head ensemble:** `TDEnsemble` đạt **0.920** so với L2 **0.780** (`Δ=+0.140`), Welch `p=0.0478` nhưng bootstrap CI ensemble `[0.840,0.980]` vẫn chồng với L2 `[0.660,0.900]` và `Δ` dưới ngưỡng +0.15 → **gate vẫn không đạt**. Đây là cải thiện theo hướng đúng nhưng chưa đủ để nâng verdict; Bellman residual ensemble 0.373. Không được dùng p<0.05 đơn lẻ để bỏ qua tiêu chí CI/delta.

**Bài học:** TD/HER có tín hiệu đúng hướng trên swing-up khó, và terminal checkpoint ensemble tốt hơn cumulative single-head, nhưng chưa đủ mạnh để vượt gate thống kê với 50 seed; không được lờ đi hai điều kiện CI/delta khi chỉ nhìn mean hoặc p.

## 2l. SJ-7 — FSA symbolic transfer: SIGReg preserves rank, but TD energy loses to matched AR policy (v27.0.0)

T33 trains an action-conditioned FSA JEPA on train proofs of depth 3–5. SIGReg and No-SIGReg both reach effective-rank 5.962 ± 0.598 (no collapse), while one-step retrieval is only 0.065 vs 0.059 (untrained 0.073) — representation training is weak on this small symbolic pool.

T34 evaluates held-out depths 6–9 with the exact FSA verifier (50 deterministic seeds, 2,000 bootstrap resamples):

| Method | OOD solve rate |
|---|---:|
| FSA-JEPA + TD energy, H=1 | 0.415 |
| FSA-JEPA + TD energy, H=2 | 0.540 |
| FSA-JEPA + TD energy, H=4 | 0.845 |
| FSA-JEPA + Goal Distance L2 | 0.860 |
| Matched AR policy | **1.000** |
| Random valid policy | 0.000 |

TD energy is 0.845 vs AR 1.000 (Δ = -0.155, Welch p = 5.8e-9); CIs are non-overlapping in the wrong direction and the gate’s +0.20 advantage fails. H=2 improves over H=1 (0.540 vs 0.415), but this does not rescue the claim against the matched baseline. **SJ-7 is refuted/not supported** on this FSA task; the SIGReg anti-collapse diagnostic survives, the length-generalization claim does not.

## 2m. SJ-8 — Decoupled reasoner/talker does not clear the matched-parameter containment gate (v28.0.0)

T35 mixed-latent tree search: full path accuracy **0.503**, sibling-span projection residual 0.244. T36 CFG exact-grammar accuracy at matched total parameters (decoupled 1520 params; clean decoupled 0.040 vs coupled latent loop 0.030): best containment gain under 20–30% corruption / sigma 0.15 is **+0.040 < +0.10** required, so **SJ-8 is not supported**. Semantic mismatch probe adherence is 1.00.

---

## 3. I-JEPA với ViT-lite thua MLP-JEPA trên sprite 4×4

`train_vit_jepa` dùng patch 2×2 của ảnh 8×8, `sample_multiblock` (1 block trên lưới
4×4), target encoder EMA, 24 epoch/seed:

| | ViT-I-JEPA (20 seeds) | MLP-JEPA (20 seeds) |
|---|---|---|
| linear probe | 0.322 ± 0.060 (~chance 0.25) | 0.791 ± 0.155 |
| effective rank | 1.172 ± 0.224 (gần collapse; v7 5-seed: 1.067 ± 0.031) | > 1 |
| invariance | 0.314 ± 0.122 (v7 5-seed: 0.410 ± 0.116) | 0.703 ± 0.035 |

ViT-lite vẫn học kém hơn MLP-JEPA; phương sai `VitLite` cao (các run 5-seed ở v7/v8 lệch mạnh), nên số 20-seed ở v8.3.0 đáng tin hơn.

**Bài học:** multi-block masking với ViT là ý tưởng hay ở quy mô ImageNet, nhưng trên
lưới 4×4 nó loại bỏ quá nhiều tín hiệu; capacity và số patch quá nhỏ để học biểu diễn
có ích. Đây là negative result có giá trị cho SJ-2: collapse xảy ra thật, đo bằng ER.

---

## 4. SJ-4 bị bác bỏ có thống kê (v6.0)

`z` được inference thật bằng 16 bước reverse-mode GD trên
`E = Σ‖P([s_x|z])−s_y‖² + λ‖z‖²`, với predictor Ridge và cột `z` khởi tạo tất định.
Trên 20 seed (held-out suffix, v8.1.3/v8.3.0), góc tới hướng canonical ρ thấp là 0.821 ± 0.389 rad — gợi ý yếu nhưng không kết luận.

T13 lặp với **50 seed**, 2000 bootstrap resamples và null = hướng ngẫu nhiên:

| Thước đo | Giá trị |
|---|---|
| Góc trung bình | 0.921 rad |
| CI 95% | [0.805, 1.037] |
| Null (ngẫu nhiên) | 0.904 rad |
| Tỉ lệ z thắng null | 46% (< 50%) |
| `z_norm` | 0.344 |

`z` có tín hiệu nhưng **không căn chỉnh tốt hơn ngẫu nhiên** → SJ-4 bị bác bỏ trên pendulum tổng hợp.

---

## 5. T1 — JEPA không thắng baseline nào (20 seeds)

Sau khi sửa lỗi optimizer (mục 5), T1 phân biệt được ba phương pháp (20 seeds, v8.3.0):

| | JEPA | SimCLR (InfoNCE) | MAE |
|---|---|---|---|
| invariance | 0.703 | **0.710** | 0.703 |
| linear probe | 0.791 | **0.854** | 0.779 |

**SimCLR cao nhất cả invariance lẫn linear probe**; JEPA không vượt baseline nào.

---

## 6. Số liệu v1.0.0–v1.2.0 bị thu hồi (lỗi thật)

`AdamW::step` thay thế phần tử trong `Vec<Var>` params trong khi layer vẫn giữ Rc node
cũ → **encoder không hề cập nhật**. Mọi số "huấn luyện" trước v1.3 đến từ encoder khởi
tạo ngẫu nhiên. Đã sửa bằng `RefCell`-backed leaf value + `Var::set_value`, regression
test `adamw_updates_through_rc_clone`. Các kết quả toán học (SJ-1/2/3) và env/planner
không bị ảnh hưởng vì không phụ thuộc encoder đã huấn luyện.

## 2o. SJ-10 — calibrated RMT and adaptive boundary-band firewall (v30.0.0)

On 50 deterministic synthetic 64-D lifted trajectories, Fixed-Rank SSPJ(r=12) and CCA-gated projection allow **1.000** adaptive white-box payload recovery (attacker places the payload inside the known retained subspace). The randomized keyed spectral mask reduces recovery to **0.5845** (Δ **-0.4155**, Welch p≈0; CIs non-overlapping), with clean utility drop **0.000** and calibrated clean-null FPR@1% **0.0285** (AUROC **1.000**). Gate passes on this synthetic trace. **Limitation:** no real SJ-9 small-LM trace is committed (`small_lm_trace_available=0`), so the real-weight calibration claim remains synthetic/optional; calibration on real small-LM traces requires the optional local-weight script.

---

## Cách trích dẫn

Repo này là **formal-model studio trên hệ tổng hợp**, không phải bằng chứng thực nghiệm
về neuralese. External independent reproductions: **0** (2026-12-21). Khi trích dẫn
một negative result ở trên, kèm artifact SHA và lệnh trong `REPRO.md`.
