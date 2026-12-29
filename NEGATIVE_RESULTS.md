# Negative Results — jepa-neuralese

> Mục đích: ghi lại những gì **không** hoạt động, để người đọc không tốn công lặp lại
> và để các tuyên bố tiêu cực được trích dẫn như kết quả thật, không phải lỗi ẩn.
> Mọi số ở đây truy về `artifacts/telemetry.json` (schema 8.0.0, file SHA
> `8d5c1428c6668f9e…`, metrics-only SHA `d068b2a577530b78…`) qua `CLAIMS.md`. Paper tables cũng sinh tự động từ artifact.

---

## 1. SJ-5 — planner phổ không thắng MLP-MPC

**Tuyên bố bị bác bỏ:** dùng khoảng cách có trọng số phổ
`Σ_k (1−ρ_k)‖φ_k(s)−φ_k(s*)‖²` sẽ lập kế hoạch tốt hơn predictor MLP ở horizon dài.

Bốn lần thử, bốn lần thất bại:

| Task | Điều kiện | MLP / learned | Spectral / Eigen | Oracle |
|---|---|---|---|---|
| T5 | pendulum, ρ₁≈ρ₂≈1 | 0.0 | 0.0 | **1.0** |
| T6 | `NoisyPendulum`, ρ gap 0.149 | 0.0 | 0.0 | **1.0** |
| T7 | `ObservablePendulum` `[sin,cos,ω]` | 0.0 | 0.0 | **1.0** |
| T8 | EDMD lifted-space (10 observables) | 0.0 | 0.0 | **1.0** |

**Hiệu chỉnh phương pháp luận (v4.0):** các bảng trên đo success bằng *chi phí dự báo của chính model*, trong khi oracle dùng `simulate()` thật — so sánh không công bằng. T11 chạy action thật trên môi trường:

| Planner (cùng EDMD model) | True success H=25 |
|---|---|
| Open-loop uniform / ρ | 0.6 / 0.6 |
| Receding-horizon uniform / ρ | 0.6 / 0.6 |
| Oracle | 1.0 |

Planner học được thực ra giải được task **60%**, cao hơn nhiều con số 0.2/0.4 đã báo. Nhưng **lợi thế metric ρ biến mất** dưới đánh giá thật: mọi metric bằng nhau. Vậy "metric sensitivity" của T10 là artifact của phép đo; SJ-5 không có lợi thế thật về success cuối cùng.

**Bài học thiết kế:** luôn đánh giá planner bằng kết quả môi trường thật, không bằng cost nội bộ của world model. Khoảng cách còn lại tới oracle (0.6 → 1.0) là bài toán mở.

---

## 2. Planning plateaus at 0.8, below oracle 1.0 (v8.0.3)

T11 showed learned planners reach 0.6 true success (oracle 1.0). T12 varies the
CEM budget ($24\times3$ vs $96\times6$) and the model class, always grading on
true rollout. After the v8.0.3 state-reset fix (planners now start from a
freshly reset env at `seed+offset`, not the terminal state of data collection):

| Model | Budget 24×3 | Budget 96×6 |
|---|---|---|
| Linear | 1.0 | 0.8 |
| EDMD Lifted | 0.6 | 0.8 |
| Oracle | 1.0 | 1.0 |

Lifted 1-step RMSE is $0.0058$, growing to $0.0424$ over 25 open-loop steps
($\approx7\times$ error accumulation). T14 extends the curve to $192\times10$
CEM: open-loop $0.6 \to 0.8 \to 0.8$, receding MPC $0.8$ at every budget,
oracle $1.0$. With five fixed seeds these differences are discrete and noisy;
the earlier v7.0 claim that $192\times10$ reaches $1.0$ = oracle was a
consequence of the env-state bug and is withdrawn. The remaining planning gap
to oracle is open.

**Bài học:** sửa lỗi trạng thái khởi đầu env làm thay đổi kết luận; luôn kiểm
tra rằng planner và oracle thực sự bắt đầu từ cùng một reset state.

## 3. I-JEPA với ViT-lite thua MLP-JEPA trên sprite 4×4

`train_vit_jepa` dùng patch 2×2 của ảnh 8×8, `sample_multiblock` (1 block trên lưới
4×4), target encoder EMA, 24 epoch/seed:

| | ViT-I-JEPA (v8.0) | MLP-JEPA |
|---|---|---|
| linear probe | 0.339 ± 0.061 (~chance 0.25; v7: 0.296 ± 0.052) | 0.890 ± 0.136 |
| effective rank | 1.351 ± 0.388 (gần collapse / phương sai lớn; v7: 1.067 ± 0.031) | > 1 |
| invariance | 0.383 ± 0.088 (v7: 0.410 ± 0.116) | 0.713 ± 0.016 |

Dịch chuyển `v7→v8` của `vit_er` / `vit_probe` phản ánh phương sai hỗn loạn 5-seed của `VitLite` (escape rate 3/25 = 12% ở cả `v7` và `v8`, Welch `p≈0.76`), không phải cải thiện thực chất của ViT-lite.

**Bài học:** multi-block masking với ViT là ý tưởng hay ở quy mô ImageNet, nhưng trên
lưới 4×4 nó loại bỏ quá nhiều tín hiệu; capacity và số patch quá nhỏ để học biểu diễn
có ích. Đây là negative result có giá trị cho SJ-2: collapse xảy ra thật, đo bằng ER.

---

## 4. SJ-4 bị bác bỏ có thống kê (v6.0)

`z` được inference thật bằng 16 bước reverse-mode GD trên
`E = Σ‖P([s_x|z])−s_y‖² + λ‖z‖²`, với predictor Ridge và cột `z` khởi tạo tất định.
Trên 5 seed, góc tới hướng canonical ρ thấp là 0.526 ± 0.343 rad — gợi ý nhưng không kết luận.

T13 lặp với **50 seed**, 2000 bootstrap resamples và null = hướng ngẫu nhiên:

| Thước đo | Giá trị |
|---|---|
| Góc trung bình | 0.829 rad |
| CI 95% | [0.717, 0.942] |
| Null (ngẫu nhiên) | 0.795 rad |
| Tỉ lệ z thắng null | 44% (< 50%) |
| `z_norm` | 0.103 |

`z` có tín hiệu nhưng **không căn chỉnh tốt hơn ngẫu nhiên** → SJ-4 bị bác bỏ trên pendulum tổng hợp.

---

## 5. T1 — JEPA không thắng về invariance

Sau khi sửa lỗi optimizer (mục 5), T1 phân biệt được ba phương pháp:

| | JEPA | SimCLR (InfoNCE) | MAE |
|---|---|---|---|
| invariance | 0.713 | **0.725** | 0.717 |
| linear probe | **0.890** | 0.885 | 0.821 |

JEPA có probe cao nhất nhưng **SimCLR bất biến nhất**. Không có bằng chứng JEPA vượt
hai baseline trên task này.

---

## 6. Số liệu v1.0.0–v1.2.0 bị thu hồi (lỗi thật)

`AdamW::step` thay thế phần tử trong `Vec<Var>` params trong khi layer vẫn giữ Rc node
cũ → **encoder không hề cập nhật**. Mọi số "huấn luyện" trước v1.3 đến từ encoder khởi
tạo ngẫu nhiên. Đã sửa bằng `RefCell`-backed leaf value + `Var::set_value`, regression
test `adamw_updates_through_rc_clone`. Các kết quả toán học (SJ-1/2/3) và env/planner
không bị ảnh hưởng vì không phụ thuộc encoder đã huấn luyện.

---

## Cách trích dẫn

Repo này là **formal-model studio trên hệ tổng hợp**, không phải bằng chứng thực nghiệm
về neuralese. External independent reproductions: **0** (2026-12-21). Khi trích dẫn
một negative result ở trên, kèm artifact SHA và lệnh trong `REPRO.md`.
