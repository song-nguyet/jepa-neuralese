# Claims Ledger — jepa-neuralese v1.0.0

Mọi tuyên bố có: mã, artifact field, giới hạn. `verify-all` thoát ≠0 nếu gate schema fail.

| ID | Tuyên bố | Artifact field | Giới hạn / verdict |
|----|----------|----------------|--------------------|
| SJ-1 | Với whitened hai phía, singular values của predictor = canonical correlations | `tests/spectral.rs::sj1_*` (test, không phải telemetry) | Mệnh đề đại số, kiểm chứng số học f32 ±5e-3 |
| SJ-1b | Encoder phi tuyến hội tụ về CCA nội dung | `T1.jepa_probe_mean`, `T1.mae_probe_mean`, `T1.simclr_probe_mean` | **Inconclusive**: 0.885 / 0.885 / 0.885 — task quá dễ, bão hoà |
| SJ-2 | Collapse ⇔ ρ dồn về 0; đo bằng entropy phổ | `T2.effective_rank_mean=5.16`, `T2.collapse_entropy_mean=1.64` | Synthetic, d=16; không phải bằng chứng trên mô hình lớn |
| SJ-3 | Predictor (h_t,h_{t+1}) = EDMD/Koopman | `T4.relative_error_mean=0.00416`, `T4.sj3_gate_pass=1` | Pendulum, chuẩn = tuyến tính hoá giải tích; Lorenz chỉ định tính |
| SJ-4 | z của EB-JEPA căn chỉnh với không gian con ρ thấp | `T4b.principal_angle_mean=0.0` | **Exploratory**: stub z, góc 0 do token subspace trùng — không kết luận |
| SJ-5 | Planner phổ thắng MLP-MPC ở horizon dài | `T5.{MlpMpc,SpectralMpc,Oracle}_H25_success_mean` | **Không được ủng hộ**: spectral=MLP=0.2, oracle=1.0 |
| T1 | JEPA giữ nội dung dưới nhiễu | `T1.jepa_invariance_mean=1.0` | Mọi phương pháp bão hoà; không có kết luận so sánh |
| T2 | Biểu diễn học được dùng cho probe/kNN | `T2.linear_probe_mean=0.787±0.149`, `T2.knn_mean=1.0` | 4 lớp sprite 4×4, sinh tất định |
| T4 | Dự báo k-step trên pendulum | `T4.rho_leading_mean=0.999±0.0004` | 1-step CCA proxy; không phải rollout 25 bước |
| T4b | Residual alignment đo bằng principal angles | `T4b.principal_angle_mean` | Stub, exploratory |
| T5 | so sánh 5 planner cùng ngân sách | `T5.*_H{5,25}_*` | CEM 24 mẫu × 3 vòng; Pendulum E1 |

## Trạng thái bằng chứng
- Hệ thống tổng hợp, kiểm chứng nội bộ, **formal-model studio** — không phải bằng chứng thực nghiệm về neuralese.
- External independent reproductions: **0** (2026-12-19).
- Không có tuyên bố SOTA; mọi con số có thể tái tạo bằng lệnh trong `REPRO.md`.
