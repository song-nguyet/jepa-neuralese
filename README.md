# JEPA-NEURALESE

**Spectral Latent-Predictive Architectures, Collapse Spectra & Pocket-Scale World Models**

[![CI](https://github.com/song-nguyet/jepa-neuralese/actions/workflows/ci.yml/badge.svg)](https://github.com/song-nguyet/jepa-neuralese/actions)
[![Live Studio](https://img.shields.io/badge/Live%20Studio-GitHub%20Pages-38bdf8)](https://song-nguyet.github.io/jepa-neuralese/)
[![Release](https://img.shields.io/badge/Release-v1.2.0-10b981)](https://github.com/song-nguyet/jepa-neuralese/releases)
[![License](https://img.shields.io/badge/License-MIT-a78bfa)](LICENSE)

> **Part of the Post-Language Scientific AI series (`@song-nguyet`).**
> Siblings: `holoneuralese`, `sheaf-neuralese`, `jko-neuralese`, `koopman-neuralese`.
> **📋 Evidence status (Baseline 2026):** formal-model studio on synthetic systems — not empirical neuralese evidence. External independent reproductions: **0** (2026-12-19). All claim IDs, seeds, artifacts and limits live in [CLAIMS.md](CLAIMS.md); rerun instructions in [REPRO.md](REPRO.md).

**[🇻🇳 Bản giải thích tiếng Việt](#giải-thích-chi-tiết-bằng-tiếng-việt) · [Field guide 11 chương](docs/theory.md) · [Paper](paper/main_jepa_neuralese.tex) · [Live Studio](https://song-nguyet.github.io/jepa-neuralese/)**

---

## What this is

A **pocket, reproducible JEPA lab** with three layers:

1. **Pocket-JEPA field guide** — tiny I-JEPA / V-JEPA-lite / LeJEPA / EB-JEPA implementations on deterministic sprite and dynamics tasks.
2. **Spectral JEPA** — the main idea: the linearised JEPA predictor *is* CCA under two-sided whitening (SJ-1), collapse is a canonical spectrum concentrated at zero (SJ-2), and on time-adjacent states the predictor is the EDMD/Koopman operator (SJ-3).
3. **Latent World Model Studio** — a forward-only WebAssembly playground with five tabs: mask painter, training replay, canonical spectrum, planner playground, and **video tube masking** (new in v1.1).

**v1.2 additions:** the T1 invariance metric is now a paired/inter-sample distance ratio (no longer saturated at 1.0), and a genuine **eigenfunction planner** (`EigenMpc`, ρ-weighted Koopman modes) joins T5. Both experiments remain honest negative/inconclusive results: all three methods tie at 0.725 invariance, and no learned planner beats MLP-MPC at H=25. Schema `1.2.0`.

Everything is **zero-dependency Rust** in the core, **Python/numpy** for a thin telemetry wrapper, and plain HTML/JS + C→wasm for the studio. No GPU, no downloaded datasets, no SOTA claims.

## Claims, honestly graded

| ID | Claim | Status |
|----|-------|--------|
| SJ-1 | Linear predictor (two-sided whitened) = CCA | ✅ verified numerically |
| SJ-1b | Nonlinear encoder converges to content CCA | ⚪ inconclusive (toy saturates) |
| SJ-2 | Collapse = canonical spectrum at zero | ✅ supported on synthetic |
| SJ-3 | Predictor on (h_t, h_{t+1}) = Koopman/EDMD | ✅ supported (5% gate, pendulum) |
| SJ-4 | Residual latent z aligns with low-ρ subspace | 🔬 exploratory/inconclusive (real inferred z, 0.571 ± 0.475 rad) |
| SJ-5 | Spectral planner beats MLP-MPC at long horizon | ❌ **not supported** (MLP = spectral = eigen = 0.2, oracle 1.0) |

## Quick start

```bash
cargo test --release                          # 24 tests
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
crates/jepa-cli/       verify-all -> artifacts/telemetry.json (schema 1.1.0)
wasm/jepa_studio.c     forward-only kernels (PCG mask, tube, MLP, CEM)
docs/index.html        Live Studio (5 tabs)
docs/theory.md         10-chapter field guide
paper/                 LaTeX paper (Tectonic in CI)
```

---

## Giải thích chi tiết bằng tiếng Việt

**JEPA-NEURALESE (`v1.2.0`)** là mảnh ghép JEPA cho chuỗi trí tuệ nhân tạo hậu-ngôn-ngữ của `@song-nguyet`, tiếp nối `koopman-neuralese` (toán tử Koopman) bằng cách đưa bài toán **dự đoán trong không gian biểu diễn** về cùng một khung toán học:

- **Học:** field guide 10 chương (xem `docs/theory.md`), từ mặt nạ I-JEPA tới CCA/Koopman, mỗi chương có module và test tương ứng.
- **Khoa học:** phát biểu và kiểm chứng số SJ-1…SJ-3, thăm dò SJ-4, và trung thực báo cáo SJ-5 **không được ủng hộ** — cả planner phổ không gian, planner shrinkage, lẫn planner eigenfunction ρ-weighted đều bằng MLP-MPC (0.2), oracle 1.0 ở H=25. Không có bằng chứng JEPA vượt MAE/SimCLR trên T1 (cả ba 0.725 invariance).
- **Ứng dụng:** studio WASM 5 tab chạy trên điện thoại: vẽ mặt nạ, xem lại đường huấn luyện, phổ canonical, kéo mục tiêu cho planner CEM, và tube masking video (mới ở v1.1).

**v1.1:** thêm T3 (video 3 khung, tube mask) và EB-JEPA đầy đủ — `z` được **inference** bằng 16 bước gradient descent thật trên năng lượng, không còn là stub. SJ-4 đo trên `z` thật và báo cáo là không kết luận được (góc 0.571 ± 0.475 rad, phương sai lớn).

**Kỷ luật bằng chứng:** mọi con số trong paper và README đều truy về `artifacts/telemetry.json` qua `CLAIMS.md`; chạy lại bằng một lệnh trong `REPRO.md`. Đây là **formal-model studio trên hệ tổng hợp**, không phải bằng chứng thực nghiệm về neuralese, và không có tái lập độc lập bên ngoài (0 tính đến 2026-12-19).

## License
MIT — see [LICENSE](LICENSE).
