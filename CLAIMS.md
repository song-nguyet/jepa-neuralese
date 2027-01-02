# Claims Ledger — jepa-neuralese v26.0.0

Mọi tuyên bố có: mã, artifact field, giới hạn. `verify-all` thoát ≠0 nếu gate schema fail.

| ID | Tuyên bố | Artifact field | Giới hạn / verdict |
|----|----------|----------------|--------------------|
| SJ-1 | Với whitened hai phía, singular values của predictor = canonical correlations | `tests/spectral.rs::sj1_*` (test, không phải telemetry) | Mệnh đề đại số, kiểm chứng số học f32 ±5e-3 |
| SJ-1b | Encoder phi tuyến hội tụ về CCA nội dung | `T9.learned_rho_sum_top4_mean=3.956`, `T9.oracle_rho_sum_top4_mean=3.988`, `T9.rho_gap_mean=0.032` | **Ủng hộ yếu trên toy**: encoder học được tiến gần CCA của biến nội dung thật (one-hot class + vị trí), cách oracle 0.032/4 (~0.8%), chấm trên batch held-out (v8.1.1). Không khẳng định trên dữ liệu thực |
| T9 | SJ-1b đo trực tiếp bằng CCA trên content variables | `T9.{learned,oracle}_rho_sum_top4_mean`, `T9.rho_gap_mean=0.032` | `gen_content_batch` sinh nhãn + vị trí thật; encoder huấn luyện trên batch train, CCA chấm trên batch held-out rời (v8.1.1) |
| SJ-2 | Collapse ⇔ ρ dồn về 0; đo bằng entropy phổ | `T2.effective_rank_mean=4.88`, `T2.collapse_entropy_mean=1.58` | Synthetic, d=16, 20 seeds; T1-ViT (20 seeds ER≈1.172±0.224; v7.0 5-seed ER≈1.067±0.031) |
| SJ-3 | Predictor (h_t,h_{t+1}) = EDMD/Koopman | `T4.relative_error_mean=0.0027`, `T4.sj3_gate_pass=1` | Pendulum (v8.1.0: gravity thật `a - 0.5·sin(θ)`), chuẩn = tuyến tính hoá giải tích; Lorenz chỉ định tính |
| SJ-4 | z của EB-JEPA căn chỉnh với không gian con ρ thấp | `T13.angle_mean=0.921`, `CI95=[0.805,1.037]`, `T13.null_angle_mean=0.904`, `T13.beat_null_fraction=0.46` | **Bị bác bỏ (50 seed)** trên pendulum tổng hợp: z không tốt hơn hướng ngẫu nhiên (46% < 50%), CI chứa null. Đánh giá held-out suffix từ v8.1.3 |
| T14 | Đường cong ngân sách CEM + receding horizon (EDMD lifted) | `T14.open_{24x3,96x6,192x10}_success_mean = 0.45/0.45/0.40`, `T14.oracle_success_mean=1.0` | **Chưa đạt oracle** (20 planning seeds): open-loop 0.45 → 0.45 → 0.40 (192×10 = 0.40, **không đạt oracle 1.0**); MPC 0.65/0.70/0.70; ngân sách không cải thiện trên pendulum có trọng lực |

| T15 | Transfer SJ-5 sang CartPole lực liên tục (obs 5-D) + budget/MPC | `T15.{Linear,Spectral,Eigen,Random,Oracle}_success_mean=0.15/0.15/0.10/0.05/1.0`; `T15.{Linear,Spectral,Eigen}_Large_success_mean=0.05/0.05/0.0`; `T15.Mpc{Linear,Spectral,Eigen,Oracle}_success_mean=0.10/0.10/0.05/0.90` | 20 seeds, horizon 15, true environment; spectral không vượt linear ở mọi chế độ (open, budget lớn, MPC); oracle mở 1.0/MPC 0.9 |
| T16 | Transfer SJ-5 sang SpringMass phi tuyến (obs 2-D) | `T16.{Linear,Spectral,Eigen,Random,Oracle}_success_mean = 0.30/0.30/0.30/0.20/1.0` | 20 seeds, horizon 25, true environment; linear = spectral = eigen = 0.30 → SJ-5 không có lợi thế |
| T17 | Transfer sang DoublePendulum hỗn loạn (obs 4-D) | `T17.{Linear,Spectral,Eigen,Random,Oracle}_success_mean = 0.80/0.80/0.80/0.70/0.85` | 20 seeds, horizon 25; spectral = linear = eigen 0.80 → không có lợi thế phổ; oracle chỉ 0.85 do CEM hữu hạn |
| T18 | Transfer sang Acrobot (obs trig 6-D) | `T18.{Linear,Spectral,Eigen,Random,Oracle}_success_mean = 0.95/0.95/0.95/0.65/1.0` | 20 seeds, horizon 25; spectral = linear = eigen 0.95 |
| T19 | Transfer sang MountainCar (goal x≥0.5) | `T19.{Linear,Spectral,Eigen,Random,Oracle}_success_mean = 0.25/0.25/0.20/0.10/1.0` | 20 seeds, horizon 80; linear = spectral 0.25 > eigen 0.20 > random 0.10 |
| T20 | Planning từ ảnh pixel 4×4 của CartPole (obs 16-D) | `T20.{Linear,Spectral,Eigen,Random,Oracle}_success_mean = 0.0/0.0/0.0/0.0/0.95` | 20 seeds, horizon 15; linear model trên pixel thô thất bại hoàn toàn dù oracle 0.95 → negative result cho pixel-space planning |
| T22 | Pixel CartPole với nonlinear quadratic feature encoder (32-D) | `T22.{QuadraticFeatures,Oracle}_success_mean = 0.0/1.0` | 50 seeds, horizon 15; fixed feature map `[p,p²]` + linear dynamics cũng 0.0 vs oracle 1.0 → negative result cho pixel planning với feature thủ công |
| T30 | Scaling với encoder sâu/rộng hơn: full digits 1796, hidden64 depth2 latent32, 8 epochs | `T30.learned_rho_sum_top4_mean=3.565`, `T30.oracle_rho_sum_top4_mean=3.735`, `T30.rho_gap_mean=0.170`, `T30.eval_probe_mean=0.836` | 100 seeds held-out 20%; gap 0.170 < T27 subset 0.197 → capacity/depth cải thiện scaling thực sự |
| T31 | SJ-6 budget/horizon trên Pendulum/NoisyPendulum, CEM 24×3, H∈{4,8,12} | `T31.Pendulum_H{4,8,12}_{L2,TD,TDRank,Oracle}_success_mean`, `T31.sj6_best_delta_Hle8=0.080`, `T31.td_bellman_residual=0.756` | 50 seed; TD/TD+rank không vượt L2 đủ điều kiện ở H≤8; gate không đạt và vẫn báo cáo trung thực |
| T32 | SJ-6b torque-limited swing-up, max torque 0.3, horizon 30, 3-head terminal TD ensemble | `T32.{L2,SpectralRho,TD,TDEnsemble,Oracle}_success_mean=0.78/0.82/0.90/0.92/1.00`, `T32.TDEnsemble_minus_L2=0.140`, `T32.TDEnsemble_welch_p=0.0478`, `T32.TDEnsemble_ci_nonoverlap=0`, `T32.td_ensemble_bellman_residual=0.373` | 50 seed; ensemble tăng lên 0.92 (p=0.0478) nhưng Δ=+0.140 < +0.15 và CI vẫn chồng lấn → **vẫn không đạt gate**; giữ kết quả single-head cũ để so sánh |
| T29 | Controlled scaling: full digits với encoder/budget T27 (hidden32, 12 epochs) | `T29.learned_rho_sum_top4_mean=3.251`, `T29.oracle_rho_sum_top4_mean=3.735`, `T29.rho_gap_mean=0.484`, `T29.eval_probe_mean=0.710` | 100 seeds; so với T28 (gap 0.509) gần như ngang, vẫn kém xa T27 subset 240 (gap 0.197): thêm data không đủ nếu không thiết kế encoder/objective tốt hơn |
| T28 | Scaling full digits 1796 mẫu (80/20, MLP hidden48, latent16, 4 epochs) | `T28.learned_rho_sum_top4_mean=3.226`, `T28.oracle_rho_sum_top4_mean=3.735`, `T28.rho_gap_mean=0.509`, `T28.eval_probe_mean=0.756` | 100 seeds held-out 20%; so với T27 subset 240 (gap 0.197): model rộng hơn + data nhiều hơn nhưng ít epoch hơn cho gap lớn hơn → scaling chưa cải thiện với ngân sách huấn luyện hiện tại |
| T27 | Real handwritten digits (sklearn subset 240 mẫu, BSD) | `T27.learned_rho_sum_top4_mean=3.719`, `T27.oracle_rho_sum_top4_mean=3.912`, `T27.rho_gap_mean=0.194`, `T27.eval_probe_mean=0.958` | 50 seeds, held-out nửa sau mỗi class; MLP-JEPA tiến gần oracle pixel (gap 0.194/4), probe 0.958 — positive result trên dữ liệu thật |
| T26 | Transfer sang TriplePendulum hỗn loạn 3 mắt (6-D) | `T26.{Linear,Spectral,Eigen,Random,Oracle}_success_mean = 0.34/0.34/0.34/0.22/0.38` | 50 seeds, horizon 25; linear = spectral = eigen 0.34 ≈ oracle 0.38 → không có lợi thế SJ-5 trên dynamics hỗn loạn |
| T25 | ComplexSprite 8×8 (chồng shape + distractor + ánh sáng + nhiễu) | `T25.learned_rho_sum_top4_mean=2.416`, `T25.oracle_rho_sum_top4_mean=3.674`, `T25.rho_gap_mean=1.258`, `T25.eval_probe_mean=0.408` | 50 seeds, held-out nửa sau, MLP-JEPA kém oracle pixel xa (gap 1.26/4), probe 0.408 (~chance 0.25) — negative result cho toy ảnh phức tạp |
| T24 | Transfer sang DoubleCartPole (2 pole trên cart, 6-D) | `T24.{Linear,Spectral,Eigen,Random,Oracle}_success_mean = 0.42/0.42/0.42/0.30/0.50` | 50 seeds, horizon 25; linear = spectral = eigen 0.42 < oracle 0.50 → không có lợi thế SJ-5 |
| T23 | Pixel CartPole với MLP encoder + action-conditioned predictor (JEPA-style) | `T23.{JEPALatent,JEPALatentMpc,Oracle}_success_mean = 0.06/0.14/1.0` | 50 seeds, horizon 15, latent 4-D, 2000 transitions/150 epochs; MPC receding-horizon cải thiện 0.02→0.14 nhưng vẫn xa oracle |
| T21 | Pixel CartPole với encoder PCA không giám sát (latent 6-D) | `T21.{PixelLinear,LatentPCA,Oracle}_success_mean = 0.0/0.0/0.95` | 20 seeds, horizon 15; encoder PCA không giám sát + LinearModel trong latent cũng 0.0 → cần encoder phi tuyến/JEPA thật sự để plan từ pixel |
| T13 | Kiểm định thống kê SJ-4 (50 seed + bootstrap + null) | `T13.*` ở trên | 2000 bootstrap resamples, null = hướng ngẫu nhiên cùng không gian; `z_norm=0.344` (z có tín hiệu nhưng sai hướng); predictor/canonical directions fit train prefix, z chấm held-out suffix (v8.1.3) |

| SJ-5 | Planner phổ thắng MLP-MPC ở horizon dài | `T11.*_true_success_mean`, `T14.open_192x10_success_mean=0.4`, `T15..T20.*_success_mean` | Metric ρ không vượt uniform dưới đánh giá thật; T14 open 192×10 = 0.40, **không đạt oracle 1.0**; T15–T19 spectral = linear trên CartPole/SpringMass/DoublePendulum/Acrobot/MountainCar, T20 pixel-space 0.0 → SJ-5 không có lợi thế |
| SJ-6 | TD energy head (và ensemble terminal 3-head) trên frozen EDMD lift tốt hơn L2 ở torque-limit | `T31.sj6_gate_pass=0`, `T31.sj6_best_delta_Hle8=0.080`, `T32.TDEnsemble_success_mean=0.92`, `T32.TDEnsemble_minus_L2=0.140`, `T32.TDEnsemble_welch_p=0.0478`, `T32.TDEnsemble_ci_nonoverlap=0` | **Không đạt gate** (+0.15 true success, CI không chồng lấn, p<0.05) trên 50 seed; ensemble cải thiện so với single-head nhưng chưa đủ hai điều kiện delta/CI nên chưa được tuyên bố supported |
| T12 | Phân rã khoảng cách planning theo ngân sách CEM | `T12.{Linear,Lifted}_{small,large}_true_success_mean`, `T12.lifted_rmse_{1step,25step}` | 20 planning seeds: Lifted 0.20→0.30 (24×3→96×6); Linear 0.10→0.25; RMSE held-out 0.0094→1.0558 qua 25 bước (model fit trên prefix, chấm suffix cuối; vài seed bùng nổ 25-step). Không kết luận đơn giản budget hay model là nút thắt duy nhất |

| T11 | Đánh giá planner bằng môi trường thật + receding horizon | `T11.{Open,Mpc}{Uniform,Rho}_true_success_mean = 0.3/0.5`, `T11.Oracle_true_success_mean=1.0` | Hiệu chỉnh phương pháp luận: action được execute thật thay vì chấm bằng cost nội bộ; pendulum gravity thật từ v8.1.0; 20 planning seeds |

| T10 | Cô lập metric planning (cùng EDMD lifted model) | `T10.Uniform_success_mean=0.0`, `T10.SJ5Rho_success_mean=0.1`, `T10.Precision_success_mean=0.05`, `T10.Oracle_success_mean=1.0` | `ρ_k = 1 − c·σ_k² + o(σ_k²)` nên `1−ρ_k ∝ precision` khi nhiễu nhỏ; 20 planning seeds |

| T8 | SJ-5 với world model EDMD lifted-space | `T8.{LinearMpc,LiftedMpc,SpectralLiftedMpc,Oracle}_success_mean = 0.0/0.0/0.0/1.0` | Đúng future work đã hứa: basis `[sin,cos,ω,sin·cos,sin²,cos²,ω²,sin·ω,cos·ω,1]`; spectral-EDMD vẫn bằng lifted thường |
| T7 | SJ-5 với trạng thái quan sát đầy đủ [sin,cos,ω] | `T7.rho_leading_mean=0.9974`, `T7.rho_last_mean=0.9881`, `T7.{MlpMpc,SpectralMpc,EigenMpc}_success_mean=0.0`, `T7.Oracle_success_mean=1.0` | Hidden velocity là confound thật nhưng **không phải nguyên nhân chính**; spectral vẫn = MLP (0.0 trong run này) |

| T6 | Thử SJ-5 công bằng hơn với observation nhiễu | `T6.spectral_gap_mean=0.116`, `T6.{MlpMpc,SpectralMpc,EigenMpc}_success_mean=0.0`, `T6.Oracle_success_mean=1.0` | `NoisyPendulum` (nhiễu tất định kênh 2): ρ₁=0.994, ρ₂=0.878 — khác nhau thật nhưng planner phổ **vẫn không thắng** |
| T3 | V-JEPA-lite dự đoán khung tương lai dưới tube mask | `T3.future_latent_mse_mean=1.939`, `T3.linear_probe_mean=0.429` | Sprite 4×4 chuyển động tất định, 3 khung; 20 seeds |
| T1-ViT | I-JEPA-lite với ViT + multi-block mask | `T1.vit_invariance_mean=0.309`, `T1.vit_probe_mean=0.330`, `T1.vit_er_mean=1.154`, `T1.vit_er_std=0.171` | **Kết quả tiêu cực thật** (20 seeds): ViT-lite trên lưới 4×4 học kém hơn MLP-JEPA, probe ~chance và effective rank thấp (`1.172±0.224`, v7 5-seed 1.067±0.031) — không giấu |
| T1 | JEPA giữ nội dung dưới nhiễu | `T1.jepa_invariance_mean=0.703`, `T1.mae_invariance_mean=0.701`, `T1.simclr_invariance_mean=0.718` | 100 seeds: SimCLR cao nhất cả invariance lẫn probe (0.821 > JEPA 0.807 > MAE 0.749); **JEPA không thắng baseline nào** |
| T2 | Biểu diễn học được dùng cho probe/kNN | `T2.linear_probe_mean=0.812`, `T2.knn_mean=1.0` | 4 lớp sprite 4×4, sinh tất định; 20 seeds |
| T4 | Dự báo k-step trên pendulum | `T4.rho_leading_mean=0.9950±0.0029` | 1-step CCA proxy; không phải rollout 25 bước; pendulum có gravity thật (v8.1.0); 20 seeds |
| T4b | Residual alignment đo bằng principal angles | `T4b.principal_angle_mean`, `T4b.z_norm_mean` | **v1.1**: z inference thật (16 bước GD), không còn stub |
| T5 | so sánh 5 planner cùng ngân sách | `T5.*_H{5,25}_*` | CEM 24 mẫu × 3 vòng; Pendulum E1; 20 planning seeds |

## Trạng thái bằng chứng
- Hệ thống tổng hợp, kiểm chứng nội bộ, **formal-model studio** — không phải bằng chứng thực nghiệm về neuralese.
- External independent reproductions: **0** (2026-12-21).
## ⚠️ Correction applying to v1.0.0–v1.2.0

Versions `v1.0.0`–`v1.2.0` contained a **real bug**: `AdamW::step` replaced the
`Var` entries of a params `Vec`, but each layer still held a clone of the old
`Rc` node. The encoder never changed during training, so the reported T1/T2/T3
numbers came from *randomly initialised* encoders. T1 methods tied because none
of them had learned. This is fixed in `v1.3.0` by storing leaf values in a
`RefCell` and updating through `Var::set_value`; the regression is pinned by
`crates/jepa-core/tests/layers.rs::adamw_updates_through_rc_clone`. **All
pre-v1.3.0 learning-curve claims are withdrawn**; the algebraic SJ-1/SJ-2/SJ-3
tests and the deterministic env/planner results are unaffected because none of
them depended on trained encoder weights.

- **v1.1.0** bổ sung T3 (video tube) và EB-JEPA đầy đủ cho SJ-4; schema telemetry `1.1.0`.
- **v1.2.0** sửa metric T1 và thêm EigenMpc — số liệu cũ bị ảnh hưởng bởi lỗi optimizer (xem cảnh báo).
- **v1.4.0** huấn luyện thật `VitLite` + multi-block mask I-JEPA; schema `1.4.0`.
- **v1.5.0** thêm T6 (`NoisyPendulum`) thử SJ-5 khi ρ phân hoá; schema `1.5.0`.
- **v1.6.0** thêm T7 (`ObservablePendulum` [sin,cos,ω]) loại confound thiếu vận tốc; schema `1.6.0`.
- **v1.7.0** SJ-4 đo lại với `canonical_directions` đúng; schema `1.7.0`.
- **v1.8.0** thêm T8 (EDMD lifted-space) — SJ-5 bác bỏ lần 4; schema `1.8.0`.
- **v8.0.0** Box-Muller không dùng `libm` trong `rng.rs` (PCG32 tất định giữa các nền tảng), studio claim/curve observatory 7 tab (`docs/studio_data.json`); schema `8.0.0`, file SHA `38831b33f41e01d1…` (metrics-only SHA `f303476338a5f87a…`). Dịch chuyển `T1-ViT` từ v7→v8 (`vit_probe_mean 0.296→0.339`, `vit_er_mean 1.067→1.351`, `vit_er_std 0.031→0.388`) phản ánh phương sai hỗn loạn 5-seed của `VitLite` (escape rate 3/25 = 12% ở cả v7 và v8, Welch p≈0.76).
- **v7.0.0** T14 đường cong ngân sách: EDMD lifted + 192×10 đạt **1.0 = oracle**; CI sinh bảng trước test; schema `7.0.0`, SHA `e5b1cc15de32e6a6…`.
- **v6.0.0** T13 kiểm định SJ-4 với 50 seed + bootstrap CI + null: không vượt ngẫu nhiên → SJ-4 bị bác bỏ; schema `6.0.0`, SHA `aca31f3fb3aa4f08…`.
- **v5.0.0** T12 phân rã gap planning: Lifted + CEM lớn đạt 0.8; schema `5.0.0`, SHA `c14edf9c879b6747…`.
- **v4.0.0** hiệu chỉnh đánh giá planner: execute thật → mọi planner 0.6, oracle 1.0; metric ρ không còn lợi thế. Schema `4.0.0`, SHA `ab803525540b94c9…`.
- **v3.0.0** thêm T10 cô lập metric: ρ/precision 0.4 > Euclid 0.2 (sau bị xác định là artifact đo); schema `3.0.0`.
- **v2.0.0** paper monograph + bảng sinh tự động; schema `2.0.0`.
- **v1.3.0** sửa lỗi optimizer; schema `1.3.0`.
- **v26.0.0** thêm `EnsembleTdEnergyCost` + terminal planner mode; T32 bổ sung 3-head terminal ensemble (`TDEnsemble 0.92`, `Δ=+0.140`, `p=0.0478`, CI chồng lấn) → gate vẫn không đạt; WASM/Studio export 3 head, schema `26.0.0` (33 tasks).
- **v25.0.0** thêm TD energy head SJ-6 (`energy_head.rs`, `td_trainer.rs`, `cost.rs`), task T31/T32 với 50 seed + bootstrap 2000 + Welch; TD T32 +0.120, p=0.1005, CI chồng lấn nên **không đạt gate** và giữ kết luận không được ủng hộ; schema `25.0.0` (33 tasks).
- Không có tuyên bố SOTA; mọi con số có thể tái tạo bằng lệnh trong `REPRO.md`.
- **v11.0.0** thêm 4 môi trường/task transfer: **T17** DoublePendulum hỗn loạn (Linear=Spectral=Eigen 0.80, Random 0.70, Oracle 0.85), **T18** Acrobot (0.95/0.95/0.95, Random 0.65, Oracle 1.0), **T19** MountainCar (Linear=Spectral 0.25, Eigen 0.20, Random 0.10, Oracle 1.0), **T20** PixelCartPole 4×4 (learned 0.0, Oracle 0.95 — pixel-space negative result); schema **11.0.0** (21 tasks), file SHA `0995d51731a6817c…`, metrics-only SHA `ac377c92608167b1…`.
- **v10.0.0** mở rộng T15 với budget 96×6 (`Linear/Spectral/Eigen_Large` 0.05/0.05/0.0) và MPC short_h=5 (`MpcLinear/Spectral/Eigen/Oracle` 0.10/0.10/0.05/0.90); thêm env `SpringMass` (dao động phi tuyến, obs 2-D) và task **T16** (Linear=Spectral=Eigen 0.30, Random 0.20, Oracle 1.0); Studio planner tab có toggle CartPole + CEM JS; banner historical cho docs/reports/v8; schema **10.0.0** (17 tasks), file SHA `f965c81153f78208…`, metrics-only SHA `283409deed569a8b…`.
- **v9.0.0** thêm môi trường `CartPole` (lực liên tục, gravity thật, obs 5-D) và task **T15** transfer SJ-5: Linear 0.15, Spectral 0.15, Eigen 0.10, Random 0.05, oracle 1.0 (20 seeds, horizon 15); schema **9.0.0** (16 tasks), file SHA `587eeff128ceeaf0…`, metrics-only SHA `43b0264d32196d36…`.
- **v8.3.0** mở rộng **toàn bộ** task lên 20 seeds (0..19; T13 giữ 50): T1 SimCLR thắng cả invariance (0.710) lẫn probe (0.854 vs JEPA 0.791, MAE 0.779); T2 probe 0.819, ER 4.94; T3 MSE 2.009/probe 0.405; T4 error 0.00237, rho 0.9950; T4b low-ρ angle 0.821±0.389; T9 3.956 vs 3.988 gap 0.032; schema `8.0.0`, file SHA `38163e3539d0ee9d…`, metrics-only SHA `1c70683248ef5f9b…`.
- **v8.2.0** mở rộng planning seeds 5→20 (T5–T12, T14) để giảm nhiễu mẫu nhỏ; T10 SJ5Rho 0.2→0.1, Precision 0.0→0.05, Oracle 1.0; T11 open 0.2→0.3 / MPC 0.6→0.5; T12 Lifted 0.2→0.3, Linear 0.1→0.25, held-out RMSE 0.0094→1.0558 (25 bước, vài seed bùng nổ); T14 open 0.45/0.45/0.40, MPC 0.65/0.70/0.70; schema `8.0.0`, file SHA `239aa5b26ff4f5ac…`, metrics-only SHA `1f522b74471bb6d9…`.
- **v8.1.4** `oracle_plan` dùng CEM trên true dynamics (5 vòng refine thay vì 64 random-shooting), thêm test `oracle_rejects_zero_samples`; T10 Oracle success 0.8→1.0, T5 oracle costs giảm; schema `8.0.0`, file SHA `57a789d09a7907ba…`, metrics-only SHA `d000703f5fe59251…`.
- **v8.1.3** chuyển T4b/T13 sang held-out suffix: fit predictor + canonical directions trên 75% đầu, suy luận z/chấm góc trên 25% cuối; T13 angle 0.921, CI [0.805,1.037], null 0.904, beat null 46% (< 50%, vẫn bị bác bỏ); T4b lowrho angle 0.628±0.390; schema `8.0.0`, file SHA `76c25019ddb4e934…`, metrics-only SHA `476bfa4bfab59ae3…`.
- **v8.1.2** sửa `EigenModel` ghép ρ theo từng covariance eigenvector với correlation riêng của mode đó (trước ghép nhầm CCA ρ sorted theo index); chỉ cost EigenMpc T5 thay đổi nhẹ, success không đổi; thêm test `eigen_model_pairs_rho_with_its_covariance_eigenvector`; schema `8.0.0`, file SHA `f214747826b7c25d…`, metrics-only SHA `5f3d583b8235f7e7…`.
- **v8.1.1** chuyển T9 sang CCA held-out (batch test rời), T12 RMSE sang held-out suffix (fit prefix), bỏ field chết `SpectralModel.whitener`; T9 3.956/3.988 gap 0.032, T12 RMSE 0.0082→0.0990; schema vẫn `8.0.0`, file SHA `9ae9700ee71fa7e5…`, metrics-only SHA `e195fd3302ea0ee3…`.
- **v8.1.0** sửa dynamics `Pendulum`/`ObservablePendulum` thành gravity thật `ω' = a − 0.5·sin(θ)` (trước là `sin(ω)`, không có gravity), khớp tuyến tính hoá T4; sinh lại toàn bộ metric dynamics (T4/T4b/T6/T7/T10–T14: T14 open 0.6→0.4→0.2, T11 open 0.2/MPC 0.6, T13 angle 0.894 vẫn bị bác bỏ); schema vẫn `8.0.0`, file SHA `78c8ecfc9a2e4569…`, metrics-only SHA `1b967f49d80dcf8c…`.
- **v8.0.4** đồng bộ `REPRO.md` (v8.0.4, 32 Rust/15 Python tests), lấy T4b `z_inference` từ `cfg.steps` (16 GD steps), thống nhất ngày bằng chứng `2026-12-21`, thêm test chống doc-drift; schema vẫn `8.0.0`, file SHA `1973635ab015e4dd…`, metrics-only SHA `d068b2a577530b78…`.
- **v8.0.3** sửa lỗi `collect_transitions` mutate env (giờ clone trước khi reset, nên `reset(seed+offset)` của planner không bị ghi đè) và các lỗi robustness/CLI/version; **metric planning thay đổi** (T5–T10, T12, T14: T14 open 192×10 1.0→0.8, không còn đạt oracle), schema vẫn `8.0.0`, file SHA `8d5c1428c6668f9e…`, metrics-only SHA `d068b2a577530b78…`.
- **v8.0.2** tách `PlanResult::predicted_success()` (T5–T10 historical) khỏi `success` thật (T11–T14) + test regression `cem_success_requires_reaching_the_simulated_goal`; thêm `success_metric` vào metadata T5/T6/T7/T8/T10; schema vẫn `8.0.0`, SHA `d146b00ca1952499…`.

| SJ-7 | Action-conditioned FSA JEPA + SIGReg + TD energy generalizes to longer deduction chains | `T33.sigreg_effective_rank_mean=5.962`, `T33.no_sigreg_effective_rank_mean=5.962`, `T33.untrained_retrieval_at_1_mean=0.073`, `T34.TDEnsemble_success_mean=0.845`, `T34.AR_success_mean=1.000`, `T34.TD_minus_AR=-0.155`, `T34.TD_vs_AR_welch_p=0.0000`, `T34.sj7_gate_pass=0` | **Không đạt gate**: SIGReg giữ effective rank 5.96 (không collapse) nhưng retrieval chỉ 0.065–0.073, và TD-energy 0.845 < AR 1.000 (Δ=-0.155, p<1e-8); H2 0.540 > H1 0.415 nhưng không có lợi thế AR; SJ-7 not supported trên OOD depths 6..9, 50 seed |
