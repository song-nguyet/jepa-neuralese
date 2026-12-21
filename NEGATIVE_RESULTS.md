# Negative Results — jepa-neuralese

> Mục đích: ghi lại những gì **không** hoạt động, để người đọc không tốn công lặp lại
> và để các tuyên bố tiêu cực được trích dẫn như kết quả thật, không phải lỗi ẩn.
> Mọi số ở đây truy về `artifacts/telemetry.json` (schema 1.7.0, SHA
> `1412ea4fb9929443…`) qua `CLAIMS.md`.

---

## 1. SJ-5 — planner phổ không thắng MLP-MPC

**Tuyên bố bị bác bỏ:** dùng khoảng cách có trọng số phổ
`Σ_k (1−ρ_k)‖φ_k(s)−φ_k(s*)‖²` sẽ lập kế hoạch tốt hơn predictor MLP ở horizon dài.

Ba lần thử, ba lần thất bại:

| Task | Điều kiện | MLP-MPC | Spectral-MPC | EigenMpc | Oracle |
|---|---|---|---|---|---|
| T5 | pendulum, ρ₁≈ρ₂≈1 | 0.2 | 0.2 | 0.2 | **1.0** |
| T6 | `NoisyPendulum`, ρ₁=0.999, ρ₂=0.850, gap 0.149 | 0.0 | 0.0 | 0.0 | **1.0** |
| T7 | `ObservablePendulum` `[sin,cos,ω]` — quan sát đầy đủ | 0.2 | 0.2 | 0.2 | **1.0** |

**Kết luận:** không có bằng chứng ủng hộ SJ-5. Việc ρ bằng nhau không phải là lý do
(T6 đã phân hoá ρ), và việc thiếu vận tốc trong quan sát chỉ là confound làm kết quả
tệ hơn (T6→T7: 0.0→0.2), không giải thích được khoảng cách tới oracle.

**Bài học thiết kế:** world model tuyến tính được fit trên quỹ đạo ngắn không đủ để
đóng vai trò planner cho động lực học quay ở H=25. Oracle dùng đúng `simulate()`
của môi trường, nên cạnh tranh ở mức công bằng hơn so với learned model là rất khó.
Một thử nghiệm tương lai nên dùng Koopman lifted-space với basis chứa `sin/cos/ω`
và huấn luyện trên rollout dài, thay vì CEM trên one-step linear model.

---

## 2. I-JEPA với ViT-lite thua MLP-JEPA trên sprite 4×4

`train_vit_jepa` dùng patch 2×2 của ảnh 8×8, `sample_multiblock` (1 block trên lưới
4×4), target encoder EMA, 24 epoch/seed:

| | ViT-I-JEPA | MLP-JEPA |
|---|---|---|
| linear probe | 0.296 ± 0.052 (~chance 0.25) | 0.890 ± 0.136 |
| effective rank | 1.067 ± 0.031 (gần collapse) | > 1 |
| invariance | 0.410 ± 0.116 | 0.713 ± 0.016 |

**Bài học:** multi-block masking với ViT là ý tưởng hay ở quy mô ImageNet, nhưng trên
lưới 4×4 nó loại bỏ quá nhiều tín hiệu; capacity và số patch quá nhỏ để học biểu diễn
có ích. Đây là negative result có giá trị cho SJ-2: collapse xảy ra thật, đo bằng ER.

---

## 3. SJ-4 — không khẳng định được residual latent căn chỉnh với low-ρ

`z` được inference thật bằng 16 bước reverse-mode GD trên
`E = Σ‖P([s_x|z])−s_y‖² + λ‖z‖²`, với predictor Ridge và cột `z` khởi tạo tất định.

| Reference | Góc (mean ± std) |
|---|---|
| Hướng phương sai nhỏ của context | 0.571 ± 0.475 rad |
| **Hướng canonical ρ thấp trong target space** (`canonical_directions`) | **0.526 ± 0.343 rad** |

~30° là gợi ý căn chỉnh một phần, nhưng độ lệch quá lớn trên 5 seed. **Inconclusive**,
không được viết thành mệnh đề.

---

## 4. T1 — JEPA không thắng về invariance

Sau khi sửa lỗi optimizer (mục 5), T1 phân biệt được ba phương pháp:

| | JEPA | SimCLR (InfoNCE) | MAE |
|---|---|---|---|
| invariance | 0.713 | **0.725** | 0.717 |
| linear probe | **0.890** | 0.885 | 0.821 |

JEPA có probe cao nhất nhưng **SimCLR bất biến nhất**. Không có bằng chứng JEPA vượt
hai baseline trên task này.

---

## 5. Số liệu v1.0.0–v1.2.0 bị thu hồi (lỗi thật)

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
