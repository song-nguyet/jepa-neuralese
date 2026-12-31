# Field Guide — JEPA từ A tới Spectral

Mười ba chương, mỗi chương nối trực tiếp tới một module trong `crates/jepa-core`.

## Chương 1 — Tại sao không dự đoán pixel?
Encoder dự đoán embedding của phần bị che. Lõi: `objectives::jepa_l2`. Chạy: `cargo test --release -p jepa-core`.

## Chương 2 — Năng lượng và biến tiềm ẩn
`E(x,y,z) = ‖P(E_x(x),z) − sg(E_y(y))‖²`. `objectives::energy_with_latent`. `z` hấp thụ phần không dự đoán được.

## Chương 3 — Mặt nạ I-JEPA
4 target block 15–20%, AR 0.75–1.5; context 85–100% trừ target. `masks::sample_multiblock`. Test 200 lần disjoint/non-empty trong `tests/objectives.rs`.

## Chương 4 — Bất đối xứng và EMA
Target encoder = EMA của online (`m=0.996`), stop-gradient; predictor chỉ ở nhánh ngữ cảnh. `optim::ema_update`.

## Chương 5 — VICReg & SIGReg
VICReg = invariance + variance + covariance. SIGReg kéo ECF về Gauss đẳng hướng. `objectives::{vicreg,sigreg}`. Test: Gauss < collapsed.

## Chương 6 — Chống collapse về mặt kỹ thuật
ER, PR, entropy phổ, alignment/uniformity. `diagnostics::diagnostics`. Constant batch → ER=1, degenerate=true.

## Chương 7 — SJ-1: Predictor tuyến tính = CCA
Khi `Σxx=Σyy=I`, singular values của predictor = `ρ_k`. `spectral::canonical_correlations`. Test `spectral.rs::sj1_...`.

## Chương 8 — SJ-2 & SJ-3: Collapse spectrum và Koopman
Collapse ⇔ phổ dồn về 0. Predictor trên `(h_t,h_{t+1})` = EDMD. `spectral::{jacobi_eigh,whitening}`, `jepa-bench::task_t4`.

## Chương 9 — SJ-4 & SJ-5: Residual latent và planning
`eb::infer_z` inference z bằng 16 bước reverse-mode trên E(s_x,s_y,z); `principal_angles` đo sự căn chỉnh của z với không gian con ρ thấp — kết quả 0.571 ± 0.475 rad (không kết luận). CEM planner trong `jepa-world`. SJ-5 không được ủng hộ.

## Chương 10 — T3 video (v1.1)
`masks::sample_tube` che cùng một vùng không gian qua mọi khung; `data::gen_video` sinh sprite di chuyển tất định; `training::train_video_jepa` dự đoán biểu diễn khung tương lai. Studio tab 5 hiển thị tube mask từ WASM.

## Chương 11 — v1.2: đo lại T1 và eigenfunction planner
`training::invariance_score` thay kNN bão hoà bằng tỉ lệ `dist(E(x),E(x_nuisance)) / dist(E(x_i),E(x_{i+1}))`; 20 seeds (v8.3.0): SimCLR **0.710** > JEPA 0.703 ≈ MAE 0.703; probe SimCLR 0.854 > JEPA 0.791 > MAE 0.779. `EigenModel` dùng mode Koopman ρ-weighted; trong T5 vẫn bằng MLP-MPC (0.0 ở H=25).

## Chương 24 — T14: đường cong ngân sách dưới oracle (sửa v8.0.3 + v8.1.0, 20 seeds v8.2.0)
Đường cong ngân sách với EDMD lifted model trên pendulum gravity thật (20 planning seeds): open-loop CEM 24×3 → 0.45, 96×6 → 0.45, **192×10 → 0.40**; receding MPC 0.65/0.70/0.70; oracle 1.0. Claim cũ "192×10 = 1.0 = oracle" bị rút lại — world model SJ-3 khả dụng nhưng ngân sách này **chưa đủ** khép khoảng cách tới oracle; không cần metric ρ đặc biệt.

## Chương 23 — T13: SJ-4 bị bác bỏ có thống kê (v6.0)
5 seed là không đủ. T13 chạy 50 seed + 2000 bootstrap resamples + null hướng ngẫu nhiên (pendulum gravity thật v8.1.0, held-out suffix v8.1.3): góc **0.921**, CI95 **[0.805, 1.037]**, null **0.904**, z thắng null **46%** (< 50%). `z_norm=0.344` → z mang tín hiệu nhưng **không căn chỉnh** với low-ρ. SJ-4 bị bác bỏ, không còn "inconclusive".

## Chương 22 — T12: ngân sách CEM và model (sửa v8.0.3 + v8.1.0, 20 seeds v8.2.0)
T12 đổi ngân sách CEM (24×3 → 96×6) và model (Linear vs EDMD Lifted), luôn chấm bằng môi trường thật: Linear 0.10 → 0.25; Lifted 0.20 → 0.30; oracle 1.0. RMSE lifted held-out 1 bước 0.0094 → 25 bước 1.0558 (~112×, vài seed bùng nổ). Với 20 seed, không kết luận đơn giản budget hay model là nút thắt duy nhất.

## Chương 21 — T11: đánh giá thật, không chấm bằng cost nội bộ (v4.0)
Các planner trước báo success từ *cost dự báo của chính model*, oracle dùng `simulate()` thật — không công bằng. T11 execute action thật và thêm MPC tái lập kế hoạch (20 seeds v8.2.0): open-loop **0.3**, MPC **0.5**, oracle **1.0**; ρ không hơn uniform. Lợi thế metric ở T10 là artifact phép đo. Bài học: luôn đánh giá planner bằng môi trường thật.

## Chương 20 — T10: cô lập metric planning (v3.0, số sửa v8.0.3)
Bốn lần bác bỏ SJ-5 trước đổi **cả world model lẫn metric**. T10 giữ cố định EDMD lifted model, chỉ đổi trọng số: Euclid `1` → 0.0, SJ-5 `1−ρₖ` → **0.1**, precision `1/σₖ²` → **0.05**, oracle 1.0 (20 seeds v8.2.0). Proposition: `ρₖ = 1 − c·σₖ² + o(σₖ²)` nên `1−ρₖ` xấp xỉ inverse-variance; lợi thế metric ở T10 từng bị xác định là artifact phép đo khi đánh giá bằng môi trường thật (T11).

## Chương 19 — T9: SJ-1b đo trực tiếp (v1.9)
`gen_content_batch` trả biến nội dung thật (one-hot class + vị trí). Encoder huấn luyện trên batch train, CCA chấm trên batch held-out rời (v8.1.1, 20 seeds v8.3.0): tổng 4 ρ₁₋₄ học được **3.956** vs oracle **3.988** — cách **0.032**. SJ-1b có bằng chứng ủng hộ yếu trên toy này, không khẳng định trên dữ liệu thực.

## Chương 18 — T8: EDMD lifted-space, future work đã làm (v1.8)
`LiftedModel` nâng observation lên 10 observables rồi fit dynamics tuyến tính (đúng SJ-3); `SpectralLiftedModel` thêm trọng số ρ. Kết quả H=25: LinearMpc = LiftedMpc = SpectralLiftedMpc = 0.0, Oracle = 1.0. SJ-5 bị bác bỏ lần thứ tư — ngay cả với world model mà lý thuyết dự đoán là đúng.

## Chương 17 — SJ-4 đo lại đúng cách (v1.7)
`canonical_directions` trả về hướng trong không gian **target** ứng với ρ_k thấp nhất. Góc giữa `z` và hướng này là 0.526 ± 0.343 rad (~30°) — tốt hơn một chút so với 0.571 ± 0.475 khi so với hướng phương sai nhỏ của context, nhưng độ lệch vẫn lớn → SJ-4 vẫn inconclusive.

## Chương 16 — T7: loại confound thiếu vận tốc (v1.6)
Pendulum ban đầu chỉ quan sát `[sin θ, cos θ]` — thiếu ω nên dự báo 1 bước không xác định. `ObservablePendulum` trả `[sin θ, cos θ, ω]`. Kết quả: learned planner 0.0, spectral/eigen vẫn bằng MLP và oracle 1.0. SJ-5 không được ủng hộ dù đã loại confound.

## Chương 15 — T6: ρ phân hoá vẫn không cứu SJ-5 (v1.5)
`NoisyPendulum` thêm nhiễu tất định vào kênh quan sát thứ hai → ρ₁=0.994, ρ₂=0.878, gap 0.116. Dù trọng số phổ giờ có ý nghĩa, spectral-MPC và EigenMpc vẫn **0.0 success** ở H=25, bằng MLP-MPC; oracle 1.0. SJ-5 bị bác bỏ thêm một lần, không phải do ρ bằng nhau.

## Chương 14 — I-JEPA với ViT thật (v1.4)
`train_vit_jepa` dùng `VitLite` trên patch 2×2 của ảnh 8×8, `sample_multiblock` 4→1 block, EMA target và stochastic updates. Trên lưới 4×4 này ViT **thua MLP-JEPA** (20 seeds, v8.3.0): probe 0.322 (~chance), ER 1.172, invariance 0.314 vs MLP-JEPA probe 0.791. Đây là negative result thật, liên quan trực tiếp SJ-2.

## Chương 13 — Sửa lỗi optimizer và SimCLR thật (v1.3)
**Bài học quan trọng:** `Var` là Rc handle. Nếu optimizer thay thế phần tử trong `Vec<Var>` params, layer vẫn giữ Rc cũ → **mô hình không học**. v1.3 đưa giá trị leaf vào `RefCell` và dùng `Var::set_value`; regression test `adamw_updates_through_rc_clone`. SimCLR giờ là InfoNCE thật với negative in-batch. Mọi số v1.0–v1.2 về học bị thu hồi.

## Chương 25 — T15: transfer SJ-5 sang CartPole (v9.0.0, mở rộng v10.0.0)
Môi trường thứ hai `CartPole` (lực liên tục, gravity thật, obs 5-D `[x, x_dot, sinθ, cosθ, θ_dot]`, horizon 15, 20 seeds) kiểm tra SJ-5 ngoài họ con lắc: Random 0.05, Eigen 0.10, Linear 0.15, Spectral 0.15, Oracle 1.0 — spectral **không vượt** linear; SJ-5 tiếp tục không được ủng hộ. v10.0.0 bổ sung budget 96×6 (Linear/Spectral/Eigen 0.05/0.05/0.00) và MPC short_h=5 (Linear/Spectral/Eigen/Oracle 0.10/0.10/0.05/0.90); Studio có toggle CartPole + CEM JS.

## Chương 26 — T16: SpringMass phi tuyến (v10.0.0)
Môi trường thứ ba `SpringMass` (`x''=-2x-0.2v-0.5x³+a`, goal x=0.5, obs 2-D, horizon 25, 20 seeds): Random 0.20, Linear = Spectral = Eigen 0.30, Oracle 1.00 — lại không có lợi thế phổ.

## Chương 27 — Transfer suite T17–T20 (v11.0.0)
- **T17 DoublePendulum** (4-D, hỗn loạn): Linear = Spectral = Eigen 0.80, Random 0.70, Oracle 0.85.
- **T18 Acrobot** (6-D trig): Linear = Spectral = Eigen 0.95, Random 0.65, Oracle 1.00.
- **T19 MountainCar** (2-D, horizon 80): Linear = Spectral 0.25, Eigen 0.20, Random 0.10, Oracle 1.00.
- **T20 PixelCartPole** (ảnh 4×4 = 16-D): mọi planner học 0.0, Oracle 0.95 — negative result cho pixel-space planning.
Spectral không vượt Linear ở bất kỳ môi trường nào.

## Chương 28 — T21: latent PCA encoder cho pixel CartPole (v12.0.0)
T21 học PCA basis không giám sát từ pixel `PixelCartPole` (16-D → latent 6-D), fit `LinearModel` trong latent và chạy CEM latent: PixelLinear 0.0, LatentPCA 0.0, Oracle 0.95 — cần encoder phi tuyến/JEPA thật sự.

## Chương 12 — Tự tay kiểm chứng
```bash
cargo test --release
cargo run --release --bin jepa-cli -- verify-all artifacts
python3 -m unittest discover -s tests
```
Mọi số trong paper truy về `artifacts/telemetry.json` qua `CLAIMS.md`.
