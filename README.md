# JEPA-NEURALESE

**Spectral Latent-Predictive Architectures, Collapse Spectra & Pocket-Scale World Models**

[![CI](https://github.com/song-nguyet/jepa-neuralese/actions/workflows/ci.yml/badge.svg)](https://github.com/song-nguyet/jepa-neuralese/actions)
[![Live Studio](https://img.shields.io/badge/Live%20Studio-GitHub%20Pages-38bdf8)](https://song-nguyet.github.io/jepa-neuralese/)
[![Release](https://img.shields.io/badge/Release-v2.0.0-10b981)](https://github.com/song-nguyet/jepa-neuralese/releases)
[![License](https://img.shields.io/badge/License-MIT-a78bfa)](LICENSE)

> **Part of the Post-Language Scientific AI series (`@song-nguyet`).**
> Siblings: `holoneuralese`, `sheaf-neuralese`, `jko-neuralese`, `koopman-neuralese`.
> **📋 Evidence status (Baseline 2026):** formal-model studio on synthetic systems — not empirical neuralese evidence. External independent reproductions: **0** (2026-12-19). All claim IDs, seeds, artifacts and limits live in [CLAIMS.md](CLAIMS.md); rerun instructions in [REPRO.md](REPRO.md).

**[🇻🇳 Bản giải thích tiếng Việt](#giải-thích-chi-tiết-bằng-tiếng-việt) · [Field guide 23 chương](docs/theory.md) · [Negative Results](NEGATIVE_RESULTS.md) · [Changelog](CHANGELOG.md) · [Paper](paper/main_jepa_neuralese.tex) · [Live Studio](https://song-nguyet.github.io/jepa-neuralese/)**

---

## What this is

A **pocket, reproducible JEPA lab** with three layers:

1. **Pocket-JEPA field guide** — tiny I-JEPA / V-JEPA-lite / LeJEPA / EB-JEPA implementations on deterministic sprite and dynamics tasks.
2. **Spectral JEPA** — the main idea: the linearised JEPA predictor *is* CCA under two-sided whitening (SJ-1), collapse is a canonical spectrum concentrated at zero (SJ-2), and on time-adjacent states the predictor is the EDMD/Koopman operator (SJ-3).
3. **Latent World Model Studio** — a forward-only WebAssembly playground with five tabs: mask painter, training replay, canonical spectrum, planner playground, and **video tube masking** (new in v1.1).

> **⚠️ Correction (2026-12-20):** `v1.0.0`–`v1.2.0` had an optimizer bug — `AdamW` replaced `Var` handles in a params vector while layers kept the old `Rc`, so **encoders never updated**. All learning-based numbers from those tags are withdrawn. Fixed in `v1.3.0` (`RefCell`-backed leaf values + `Var::set_value`), pinned by `adamw_updates_through_rc_clone`.

**v7.0 planning closed:** the budget-scaling curve (T14) shows the EDMD lifted world model reaching **1.0 true success at 192×10 CEM** — matching the oracle — along 0.6 (24×3) → 0.8 (96×6) → 1.0 (192×10). The world model predicted by SJ-3 is sufficient; SJ-5's special metric was never necessary. Schema `7.0.0`.

**v6.0 statistical test of SJ-4:** with 50 seeds, 2000 bootstrap resamples and a random-direction null, the inferred residual latent is *no better than chance* at aligning with the low-ρ canonical direction (angle 0.829, 95% CI [0.717, 0.942], null 0.795, beats null in 44% of seeds). SJ-4 is refuted on this synthetic system. Schema `6.0.0`.

**v5.0 budget ablation:** with true-environment grading, the EDMD lifted world model plus a larger CEM budget (96×6 vs 24×3) reaches **0.8** success versus 0.6 for small budget and 0.6 for the linear model at either budget. Lifted 1-step RMSE 0.0058 grows to 0.0424 over 25 steps — the remaining gap to oracle 1.0 is mainly CEM optimisation budget, not model accuracy. Schema `5.0.0`.

**v4.0 methodological correction:** all earlier planner numbers graded success on the model's own predicted cost, whereas the oracle used true dynamics. T11 executes every planner's actions on the real environment (and adds receding-horizon replanning): all learned planners reach **0.6** true success, oracle **1.0**, and the ρ-metric advantage from T10 disappears. Learned planning works far better than previously reported, but SJ-5's metric gives no final-success benefit. Schema `4.0.0`.

**v3.0 scientific result:** T10 isolates the planning metric while holding the EDMD world model fixed. Uniform weights succeed in 0.2 of seeds; both SJ-5's `1−ρₖ` and precision `1/σₖ²` succeed in 0.4. A new proposition shows `ρₖ = 1 − c·σₖ² + o(σₖ²)`, so ρ-weighting is an inverse-uncertainty reweighting. SJ-5 is therefore **partially rehabilitated** as a metric principle, but still insufficient for full long-horizon planning (oracle 1.0). Earlier refutations were confounded by changing the model together with the metric. Schema `3.0.0`.

**v1.9 addition:** SJ-1b is now tested directly (T9). Sprite batches carry known content variables (one-hot class + position); the trained encoder's canonical correlations with content sum to 3.954 vs oracle 3.988 (gap 0.035/4, ≈0.9%) — weak support on this synthetic toy, not a claim about real data. Schema hiện tại `2.0.0` (paper monograph, không đổi metric so với v1.9.0).

**v1.8 addition:** the promised future-work test — EDMD lifted-space world models (`φ=[sin,cos,ω,sin·cos,sin²,cos²,ω²,sin·ω,cos·ω,1]`) instead of one-step linear models. Spectral-EDMD still ties plain lifted and MLP planners (0.2 vs oracle 1.0). SJ-5 is now refuted four ways. Schema `1.8.0`.

**v1.7 addition:** SJ-4 is now measured against the **proper** reference — the target canonical direction with the lowest ρ (`spectral::canonical_directions`), not the context's lowest-variance eigenvector. The inferred residual latent is ~30° from that direction (0.526 ± 0.343 rad): slightly better aligned but still inconclusive due to large variance. Schema `1.7.0`.

**v1.6 addition:** T7 removes a real confound — the earlier pendulum only observed `[sin θ, cos θ]`, hiding velocity ω, so one-step prediction was underdetermined. With full state `[sin θ, cos θ, ω]`, learned planners improve from 0.0 to 0.2 but spectral/eigen still **tie** MLP-MPC and remain far below oracle 1.0. SJ-5 stays unsupported. Schema `1.6.0`.

**v1.5 addition:** T6 gives SJ-5 its fairest test yet — `NoisyPendulum` makes the canonical correlations genuinely different (ρ₁ 0.999 vs ρ₂ 0.850, gap 0.149). The ρ-weighted spectral/eigen planners **still fail** (0.0 success at H=25, same as MLP-MPC), while oracle = 1.0. SJ-5 remains unsupported. Schema `1.5.0`.

**v1.4 addition:** genuine I-JEPA-lite training with `VitLite` + multi-block masking (the architecture that previously existed only in the studio). It **underperforms** the MLP-JEPA on this tiny toy: probe 0.296 (≈chance) and effective rank 1.067 (near collapse) — a honest negative result, not hidden. Schema `1.4.0`.

**v1.3 additions:** real learning (encoder weights actually change), a genuine SimCLR InfoNCE baseline, and corrected telemetry. T1 differentiates methods: probe `0.890` (JEPA) vs `0.885` (SimCLR) vs `0.821` (MAE), while invariance is highest for SimCLR `0.725` — **JEPA does not win on invariance**.

Everything is **zero-dependency Rust** in the core, **Python/numpy** for a thin telemetry wrapper, and plain HTML/JS + C→wasm for the studio. No GPU, no downloaded datasets, no SOTA claims.

## Claims, honestly graded

| ID | Claim | Status |
|----|-------|--------|
| SJ-1 | Linear predictor (two-sided whitened) = CCA | ✅ verified numerically |
| SJ-1b | Nonlinear encoder converges to content CCA | 🟢 weakly supported on toy (ρ gap 0.035 / 4) |
| SJ-2 | Collapse = canonical spectrum at zero | ✅ supported on synthetic |
| SJ-3 | Predictor on (h_t, h_{t+1}) = Koopman/EDMD | ✅ supported (5% gate, pendulum) |
| SJ-4 | Residual latent z aligns with low-ρ subspace | ❌ **refuted** on 50 seeds (angle 0.829, CI [0.717,0.942] vs null 0.795, beats null 44%) |
| T1-ViT | I-JEPA patch-mask ViT | ❌ underperforms (probe 0.296 ≈ chance, ER 1.067 near-collapse) |
| SJ-5 | Spectral planner beats MLP-MPC at long horizon | ❌ **not supported** with true evaluation (all learned 0.6, oracle 1.0); earlier 0.4 metric win was a measurement artifact |

## Quick start

```bash
cargo test --release                          # 23 tests
python3 -m unittest discover -s tests -v      # 4 tests
cargo run --release --bin jepa-cli -- verify-all artifacts
```

## Repository layout

```
crates/jepa-core/      tensor, reverse-mode AD, layers, AdamW, masks,
                       objectives (L2/VICReg/SIGReg), diagnostics,
                       spectral (Jacobi/CCA/Koopman), eb (z inference),
                       encoders, data (sprite + video)
crates/jepa-world/     pendulum env, linear/spectral models, CEM planners
crates/jepa-bench/     T1/T2/T3/T4/T4b/T5 + telemetry tasks
crates/jepa-cli/       verify-all -> artifacts/telemetry.json (schema 1.4.0)
wasm/jepa_studio.c     forward-only kernels (PCG mask, tube, MLP, CEM)
docs/index.html        Live Studio (5 tabs)
docs/theory.md         10-chapter field guide
paper/                 LaTeX paper (Tectonic in CI)
```

---

## Giải thích chi tiết bằng tiếng Việt

**JEPA-NEURALESE (`v2.0.0`)** là mảnh ghép JEPA cho chuỗi trí tuệ nhân tạo hậu-ngôn-ngữ của `@song-nguyet`, tiếp nối `koopman-neuralese` (toán tử Koopman) bằng cách đưa bài toán **dự đoán trong không gian biểu diễn** về cùng một khung toán học:

- **Học:** field guide 23 chương (xem `docs/theory.md`), từ mặt nạ I-JEPA tới CCA/Koopman, mỗi chương có module và test tương ứng.
- **Khoa học:** phát biểu và kiểm chứng số SJ-1…SJ-3, thăm dò SJ-4, và trung thực báo cáo SJ-5 **không được ủng hộ**. v1.3 sửa lỗi optimizer: giờ encoder học thật, T1 phân biệt được ba phương pháp — **JEPA thắng về probe (0.890) nhưng thua SimCLR về invariance (0.713 vs 0.725)**.
- **Ứng dụng:** studio WASM 5 tab chạy trên điện thoại: vẽ mặt nạ, xem lại đường huấn luyện, phổ canonical, kéo mục tiêu cho planner CEM, và tube masking video (mới ở v1.1).

**v1.1:** thêm T3 (video 3 khung, tube mask) và EB-JEPA đầy đủ — `z` được **inference** bằng 16 bước gradient descent thật trên năng lượng, không còn là stub. SJ-4 đo trên `z` thật và báo cáo là không kết luận được (góc 0.571 ± 0.475 rad, phương sai lớn).

**Kỷ luật bằng chứng:** mọi con số trong paper và README đều truy về `artifacts/telemetry.json` qua `CLAIMS.md`; chạy lại bằng một lệnh trong `REPRO.md`. Đây là **formal-model studio trên hệ tổng hợp**, không phải bằng chứng thực nghiệm về neuralese, và không có tái lập độc lập bên ngoài (0 tính đến 2026-12-19).

## License
MIT — see [LICENSE](LICENSE).
