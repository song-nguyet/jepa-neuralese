# JEPA-NEURALESE

> 📖 **[JEPA-Neuralese Explained — full scientific explainer (EN/VI) / Giải thích khoa học đầy đủ song ngữ Anh–Việt](https://song-nguyet.github.io/jepa-neuralese-explained.html)** ([mirror in this repo's Pages](https://song-nguyet.github.io/jepa-neuralese/explained.html))


**Spectral Latent-Predictive Architectures, Collapse Spectra & Pocket-Scale World Models**

[![CI](https://github.com/song-nguyet/jepa-neuralese/actions/workflows/ci.yml/badge.svg)](https://github.com/song-nguyet/jepa-neuralese/actions)
[![Live Studio](https://img.shields.io/badge/Live%20Studio-GitHub%20Pages-38bdf8)](https://song-nguyet.github.io/jepa-neuralese/)
[![Release](https://img.shields.io/badge/Release-v30.0.0-10b981)](https://github.com/song-nguyet/jepa-neuralese/releases/tag/v30.0.0)
[![License](https://img.shields.io/badge/License-MIT-a78bfa)](LICENSE)

> **Part of the Post-Language Scientific AI series (`@song-nguyet`).**
> Siblings: `holoneuralese`, `sheaf-neuralese`, `jko-neuralese`, `koopman-neuralese`.
> **📋 Evidence status (Baseline 2026):** formal-model studio on synthetic systems — not empirical neuralese evidence. External independent reproductions: **0** (2026-12-21). All claim IDs, seeds, artifacts and limits live in [CLAIMS.md](CLAIMS.md); rerun instructions in [REPRO.md](REPRO.md).

**[🇻🇳 Bản giải thích tiếng Việt](#giải-thích-chi-tiết-bằng-tiếng-việt) · [Results summary](docs/RESULTS_SUMMARY.md) · [Release notes EN/VI](docs/RELEASE_NOTES_EN_VI.md) · [Field guide 24 chương](docs/theory.md) · [Negative Results](NEGATIVE_RESULTS.md) · [Changelog](CHANGELOG.md) · [Paper (PDF)](paper/main.pdf) · [Paper source](paper/main_jepa_neuralese.tex) · [Live Studio](https://song-nguyet.github.io/jepa-neuralese/)**

---

## What this is

A **pocket, reproducible JEPA lab** with three layers:

1. **Pocket-JEPA field guide** — tiny I-JEPA / V-JEPA-lite / LeJEPA / EB-JEPA implementations on deterministic sprite and dynamics tasks.
2. **Spectral JEPA** — the main idea: the linearised JEPA predictor *is* CCA under two-sided whitening (SJ-1), collapse is a canonical spectrum concentrated at zero (SJ-2), and on time-adjacent states the predictor is the EDMD/Koopman operator (SJ-3).
3. **Latent World Model Studio** — a forward-only WebAssembly playground with seven tabs: mask painter, training replay, canonical spectrum, planner playground, **video tube masking**, **claims & statistics**, and **planning curve**.

> **⚠️ Correction (2026-12-20):** `v1.0.0`–`v1.2.0` had an optimizer bug — `AdamW` replaced `Var` handles in a params vector while layers kept the old `Rc`, so **encoders never updated**. All learning-based numbers from those tags are withdrawn. Fixed in `v1.3.0` (`RefCell`-backed leaf values + `Var::set_value`), pinned by `adamw_updates_through_rc_clone`.

**v30.0.0 SJ-10 adaptive spectral firewall:** adds `crates/jepa-core/src/spectral.rs` calibrated clean-null median/MAD + 2000-bootstrap RMT detector, keyed randomized spectral firewall, CCA gate, adaptive white-box boundary-band benchmark T38, `scripts/calibrate_rmt_sj10.py`, reproduction issue template, results summary and EN/VI release notes. Schema **29.0.0** (39 tasks).

**v29.0.0 SJ-8/SJ-9 bridge:** adds decoupled latent reasoner/talker (`LatentReasoner`, `Talker`) with strict parameter matching, deterministic tree/CFG tasks T35/T36, and NTP capsule exporter T37. SJ-8 CFG containment gain is `+0.040 < +0.10`, so **SJ-8 is not supported**; SJ-9 NTP roundtrip is bit-exact but no open-weight empirical trace is committed, so SJ-9 is **not evaluated**. Telemetry schema **28.0.0** with 38 tasks; wall-clock fields removed from JSON.

**v27.0.0 SJ-7 symbolic FSA:** adds a deterministic 16-bit FSA deduction world, action-conditioned JEPA/SIGReg trainer, TD-energy beam planner, and OOD depth 6–9 benchmarks T33/T34. SIGReg preserves spectrum rank (`5.96`) but TD-energy OOD solve rate `0.845` loses to matched AR policy `1.000` (`Δ=-0.155`, `p=5.8e-9`), so **SJ-7 is not supported**. Historical schema **27.0.0** (35 tasks).

**v26.0.0 terminal TD ensemble (SJ-6b):** adds `EnsembleTdEnergyCost`, terminal-only CEM scoring and three exported head weights in WASM/Studio. T32 `TDEnsemble` reaches 0.92 vs L2 0.78 (`Δ=+0.140`, Welch p=0.0478) but bootstrap CIs overlap and delta is below +0.15, so the pre-registered gate remains unmet and SJ-6 remains **not supported**. Historical schema **26.0.0** (33 tasks); current schema **29.0.0** (39 tasks).

**v25.0.0 TD energy head (SJ-6):** frozen EDMD lift feeds a 3d→64→64→1 goal-centred energy head (`F=-V≥0`, `F(z_g,z_g)=0`) trained with expectile TD, HER replay and Polyak EMA. T31/T32 use 50 deterministic seeds, 2000 bootstrap resamples and Welch tests. TD beats L2 on torque-limited swing-up (0.90 vs 0.78, Δ=+0.120) but fails the pre-registered gate because Δ<+0.15, CIs overlap and p=0.1005; the result is reported as **not supported**, not hidden. Studio exports the trained weights to WASM and adds an L2/TD toggle. Historical schema **25.0.0** (33 tasks); current schema **29.0.0** (39 tasks).

**v11.0.0 transfer suite T17–T20:** four new transfer tasks: DoublePendulum T17 (Linear = Spectral = Eigen 0.80, Oracle 0.85), Acrobot T18 (0.95, Oracle 1.0), MountainCar T19 (Linear/Spectral 0.25, Eigen 0.20, Random 0.10, Oracle 1.0), and PixelCartPole T20 planning from 4×4 images (learned 0.0, Oracle 0.95 — pixel-space negative result). Spectral never beats Linear. Telemetry schema **11.0.0** (21 tasks), file SHA `c76776d6daab96d9…`, metrics-only SHA `129ddc8084c36ce8…`.

**v10.0.0 SpringMass + deeper CartPole + Studio:** new nonlinear `SpringMass` environment and **T16** (Random 0.20, Linear = Spectral = Eigen 0.30, Oracle 1.00); T15 gains a 96×6 budget ablation (Linear/Spectral/Eigen 0.05/0.05/0.00) and receding-horizon MPC (Linear/Spectral/Eigen/Oracle 0.10/0.10/0.05/0.90); Live Studio planner tab now has a Pendulum/CartPole toggle with in-browser CartPole CEM; v8 reports get historical correction banners. Telemetry schema **10.0.0** (17 tasks), file SHA `c76776d6daab96d9…`, metrics-only SHA `129ddc8084c36ce8…`.

**v9.0.0 CartPole transfer task (T15):** new continuous-force `CartPole` environment (5-D observation, gravity, horizon 15, 20 seeds) tests whether SJ-5 transfers beyond the pendulum. Results: Random 0.05, Eigen 0.10, Linear 0.15, Spectral 0.15, Oracle 1.00 — spectral does not beat linear; SJ-5 remains unsupported. Telemetry schema bumps to **9.0.0** (16 tasks), file SHA `c76776d6daab96d9…`, metrics-only SHA `129ddc8084c36ce8…`.

**v8.3.0 all tasks use 20 seeds:** every task now runs **20 seeds (0..19)** (T13 stays 50). With more seeds T1 changes ranking: SimCLR wins both invariance (0.710 vs JEPA 0.703/MAE 0.703) and linear probe (0.854 vs JEPA 0.791/MAE 0.779); JEPA beats no baseline. T2 probe 0.819 / ER 4.94, T3 MSE 2.009/probe 0.405, T4 error 0.00237/rho 0.9950, T4b held-out angle 0.821±0.389, T9 3.956 vs 3.988 gap 0.032. Schema stays `8.0.0`, metrics-only SHA `129ddc8084c36ce8…`.

**v8.2.0 planning sample size:** planning tasks T5–T12/T14 now use **20 seeds** (0..19) instead of 5 for less small-sample noise (training tasks stay at 5; T13 stays 50). Results: T10 SJ5Rho 0.10 / precision 0.05 / oracle 1.0; T11 open 0.3 / MPC 0.5; T12 Lifted 0.20→0.30, Linear 0.10→0.25, held-out RMSE 0.0094→1.0558; T14 open 0.45→0.45→0.40 with MPC 0.65/0.70/0.70 and oracle 1.0. Schema stays `8.0.0`, metrics-only SHA `129ddc8084c36ce8…`.

**v8.1.4 oracle is a real optimiser:** `oracle_plan` now runs CEM directly on the true-dynamics cost (5 refinement iterations) instead of 64 random-shooting samples; T10 oracle success is 1.0 and T5 oracle costs drop. Schema stays `8.0.0`, metrics-only SHA `129ddc8084c36ce8…`.

**v8.1.3 held-out SJ-4 tests:** T4b and T13 now fit the predictor and canonical directions on the first 75% of transitions and infer/score z on the held-out final 25%. T13 remains refuted (angle 0.921, CI [0.805,1.037], null 0.904, beats null 46%); T4b low-ρ angle 0.628±0.390. Schema stays `8.0.0`, metrics-only SHA `129ddc8084c36ce8…`.

**v8.1.2 EigenModel basis fix:** `EigenModel` now pairs each covariance eigenvector with the x→y correlation measured along that same mode (canonical ρ values are in a different basis and were previously paired by index). Only T5 EigenMpc diagnostic costs change slightly; planning success is unchanged. Schema stays `8.0.0`, metrics-only SHA `129ddc8084c36ce8…`.

**v8.1.1 held-out evaluation:** T9 now scores CCA on a disjoint held-out content batch (learned 3.956 vs oracle 3.988, gap 0.032); T12 RMSE diagnostic fits the model on the prefix and scores the final unseen horizon (1-step 0.0082 → 25-step 0.0990). Removed the unused `SpectralModel.whitener`. Schema stays `8.0.0`, metrics-only SHA `129ddc8084c36ce8…`.

**v8.1.0 real pendulum dynamics:** `Pendulum::step` and `ObservablePendulum::step` now use the gravity torque `ω' = a − 0.5·sin(θ)` instead of the gravity-free `−0.5·sin(ω)`, matching the T4 analytic linearisation. Dynamics-dependent metrics were regenerated: T4 error 0.0028, T13 angle 0.894 (still refuted), T11 open 0.2/MPC 0.6, T12 Lifted 0.2/0.2 & Linear 0.0/0.2, T14 open-loop 0.6→0.4→0.2 with MPC 0.8 and oracle 1.0. Schema stays `8.0.0`, metrics-only SHA `1b967f49d80dcf8c…`.

**v8.0.4 maintenance:** synced `REPRO.md` with the current version/test counts, derived T4b `z_inference` metadata from the configured 16 GD steps, unified external-reproduction dates to `2026-12-21`, and added doc-drift regression tests. Schema stays `8.0.0`.

**v8.0.3 state-reset fix:** `collect_transitions` now clones the env before resetting, so planner start states (`seed + offset`) are no longer overwritten by data collection. Planner metrics were regenerated (T5–T10, T12, T14: T14 open-loop is 0.6→0.8→0.8, no longer matching oracle 1.0). Also fixes non-finite predicted-cost handling, singular linear solves, CLI telemetry path, and package/version metadata. Schema stays `8.0.0`, metrics-only SHA `d068b2a577530b78…`.

**v8.0.1–v8.0.2 maintenance:** QA sync of schema `8.0.0` telemetry/paper tables, `wall_clock` removed from `docs/studio_data.json`, company reports shipped under `docs/reports/v8/`, and a true-success planner regression (`cem_success_requires_reaching_the_simulated_goal`, `success_metric` metadata on T5/T6/T7/T8/T10).

**v8.0 determinism & claim observatory:** `Pcg32::next_gauss` replaces `libm` calls with arithmetic-only Box-Muller helpers (`log_unit`, `newton_root`, `angle_pair`) locked by a golden-bit regression test; the Live Studio expands to 7 tabs driven by deterministic `docs/studio_data.json` (metrics-only SHA `1b967f49d80dcf8c…`). Schema `11.0.0` (39 Rust tests, 16 Python tests). Note on `T1-ViT`: the `v7→v8` shift (`vit_probe_mean 0.296 → 0.339`, `vit_er_mean 1.067 → 1.351`, `vit_er_std 0.031 → 0.388`, `vit_invariance_mean 0.410 → 0.383`) reflects chaotic 5-seed `VitLite` variance — 3/25 = 12% escape rate in both `v7` and `v8`, Welch `p≈0.76` — not an architectural improvement.

**v7.0 planning curve (corrected in v8.0.3):** the historical v7.0 curve reported 192×10 CEM reaching 1.0 = oracle. After the v8.0.3 env-state fix the same five seeds give open-loop **0.6 → 0.8 → 0.8** (MPC 0.8, oracle 1.0), so the 1.0 = oracle claim is withdrawn. Schema `7.0.0`.

**v6.0 statistical test of SJ-4:** with 50 seeds, 2000 bootstrap resamples and a random-direction null, the inferred residual latent is *no better than chance* at aligning with the low-ρ canonical direction (angle 0.921, 95% CI [0.805, 1.037], null 0.904, beats null in 46% of seeds). SJ-4 is refuted on this synthetic system. Schema `6.0.0`.

**v5.0 budget ablation:** with true-environment grading, the EDMD lifted world model plus a larger CEM budget (96×6 vs 24×3) reaches **0.8** success versus 0.6 for small budget and 0.6 for the linear model at either budget. Lifted 1-step RMSE 0.0058 grows to 0.0424 over 25 steps — the remaining gap to oracle 1.0 is mainly CEM optimisation budget, not model accuracy. Schema `5.0.0`.

**v4.0 methodological correction:** all earlier planner numbers graded success on the model's own predicted cost, whereas the oracle used true dynamics. T11 executes every planner's actions on the real environment (and adds receding-horizon replanning): all learned planners reach **0.6** true success, oracle **1.0**, and the ρ-metric advantage from T10 disappears. Learned planning works far better than previously reported, but SJ-5's metric gives no final-success benefit. Schema `4.0.0`.

**v3.0 scientific result:** T10 isolates the planning metric while holding the EDMD world model fixed. Uniform weights succeed in 0.2 of seeds; both SJ-5's `1−ρₖ` and precision `1/σₖ²` succeed in 0.4. A new proposition shows `ρₖ = 1 − c·σₖ² + o(σₖ²)`, so ρ-weighting is an inverse-uncertainty reweighting. SJ-5 is therefore **partially rehabilitated** as a metric principle, but still insufficient for full long-horizon planning (oracle 1.0). Earlier refutations were confounded by changing the model together with the metric. Schema `3.0.0`.

**v1.9 addition:** SJ-1b is now tested directly (T9). Sprite batches carry known content variables (one-hot class + position); the trained encoder's canonical correlations with content sum to 3.954 vs oracle 3.988 (gap 0.035/4, ≈0.9%) — weak support on this synthetic toy, not a claim about real data. Historical `v2.0.0` note: schema `2.0.0` added the paper monograph with no metric changes relative to `v1.9.0`; the current release is `v30.0.0` (schema `29.0.0`).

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
| SJ-1b | Nonlinear encoder converges to content CCA | 🟢 weakly supported on toy (ρ gap 0.032 / 4, held-out) |
| SJ-2 | Collapse = canonical spectrum at zero | ✅ supported on synthetic |
| SJ-3 | Predictor on (h_t, h_{t+1}) = Koopman/EDMD | ✅ supported (5% gate, pendulum) |
| SJ-4 | Residual latent z aligns with low-ρ subspace | ❌ **refuted** on 50 seeds (angle 0.921, CI [0.805,1.037] vs null 0.904, beats null 46%) |
| T1-ViT | I-JEPA patch-mask ViT | ❌ underperforms (20 seeds: probe 0.322 ± 0.060 ≈ chance, ER 1.172 ± 0.224; v7.0 5-seed: probe 0.296, ER 1.067 ± 0.031) |
| SJ-5 | Spectral planner beats MLP-MPC at long horizon | ❌ **not supported** with true evaluation (20 seeds; T11–T20 across pendulum, CartPole, SpringMass, DoublePendulum, Acrobot, MountainCar, pixel CartPole — spectral never beats linear; pixel T20 learned 0.0 vs oracle 0.95); earlier metric wins were measurement artifacts |
| SJ-6 | TD energy head / terminal ensemble beats L2 on long-horizon/torque-limited planning | ❌ **not supported by the gate** (50 seeds; T32 single Δ=+0.120 p=0.1005; terminal ensemble 0.92 vs 0.78, Δ=+0.140 p=0.0478, overlapping CIs; T31 best H≤8 Δ=+0.080). Delta and CI criteria remain unmet |
| SJ-7 | FSA JEPA/SIGReg/TD energy generalizes to longer symbolic deduction chains | ❌ **not supported** (T33 SIGReg rank 5.96 no collapse; T34 OOD TD 0.845 vs matched AR 1.000, Δ=-0.155, p=5.8e-9) |
| SJ-8 | Decoupled reasoner/talker contains CFG errors at matched parameters | ❌ **not supported** (containment gain +0.040 < +0.10; semantic mismatch 1.00) |
| SJ-9 | NTP bridge + real-model empirical probe | ⚪ **not evaluated** (NTP roundtrip bit-exact; no open-weight trace committed) |
| SJ-10 | Adaptive spectral firewall vs Fixed-Rank SSPJ + calibrated RMT | ✅ **supported on synthetic gate** (adaptive recovery 1.000 → 0.5845, Δ=-0.4155; utility drop 0.00; clean FPR 0.0285; detection AUROC 1.000; CCA-gated 1.000, oblivious 0.5023; small-LM trace optional) |

## Independent reproduction kit
```bash
bash scripts/verify_reproduction.sh   # native offline: tests + verify-all x2 + SHA receipt
docker build -f Dockerfile.repro -t jepa-repro . && docker run --rm jepa-repro
```
The script writes `REPRO_RECEIPT.json` and checks `artifacts/telemetry.sha256`. See [REPRO_EXTERNAL.md](REPRO_EXTERNAL.md) and `REPRO.md`.

## Quick start

```bash
cargo test --release --offline                # 55 tests
python3 -B -m unittest discover -s tests -v   # 18 tests
cargo run --release --bin jepa-cli -- verify-all artifacts
```

## Repository layout

```
crates/jepa-core/      tensor, reverse-mode AD, layers, AdamW, masks,
                       objectives (L2/VICReg/SIGReg), diagnostics,
                       spectral (Jacobi/CCA/Koopman), eb (z inference),
                       encoders, data (sprite + video)
crates/jepa-world/     pendulum/CartPole envs, linear/spectral/lifted models,
                       CEM planners, TD energy head + rollout-cost trait
crates/jepa-bench/     T1–T38 (39 tasks incl. T4b/T31..T38) + telemetry tasks
crates/jepa-cli/       verify-all -> artifacts/telemetry.json (schema 29.0.0)
wasm/jepa_studio.c     forward-only kernels (PCG mask, tube, MLP, CEM, TD ensemble)
docs/index.html        Live Studio (7 tabs, L2/TD planner toggle)
docs/theory.md         24-chapter field guide
paper/                 LaTeX paper (Tectonic in CI)
```

---

## Giải thích chi tiết bằng tiếng Việt

**JEPA-NEURALESE (`v30.0.0`, schema `29.0.0`)** là mảnh ghép JEPA cho chuỗi trí tuệ nhân tạo hậu-ngôn-ngữ của `@song-nguyet`, tiếp nối `koopman-neuralese` (toán tử Koopman) bằng cách đưa bài toán **dự đoán trong không gian biểu diễn** về cùng một khung toán học:

- **Học:** field guide 24 chương (xem `docs/theory.md`), từ mặt nạ I-JEPA tới CCA/Koopman và các kiểm chứng T1–T14, mỗi chương có module và test tương ứng.
- **Khoa học:** phát biểu và kiểm chứng số SJ-1…SJ-3, **bác bỏ SJ-4** trên 50 seed ở `v8.1.3`/T13 (góc 0.921, CI [0.805, 1.037] vs null 0.904, thắng null 46%) và ở `v8.2.0`/T14 (pendulum gravity thật, 20 planning seeds) world model EDMD lifted + CEM open-loop đạt **0.45 → 0.45 → 0.40** ở `24×3 → 96×6 → 192×10`, MPC 0.65–0.70, oracle 1.0 — **chưa đạt oracle**; claim 1.0 cũ đã rút lại, trong khi metric riêng của **SJ-5 vẫn không được ủng hộ**. Ở `v25.0.0`, SJ-6 thêm TD energy head trên frozen EDMD lift: T32 đạt 0.90 so với L2 0.78 nhưng Δ=+0.120, CI chồng lấn và `p=0.1005`, nên gate +0.15 **không đạt** và tuyên bố vẫn trung thực là chưa được ủng hộ. Ở `v8.0.0`, `Pcg32::next_gauss` bỏ phụ thuộc `libm`; dịch chuyển `T1-ViT` (`vit_probe_mean 0.296→0.339`, `vit_er_mean 1.067→1.351`, `vit_er_std 0.031→0.388`) phản ánh phương sai hỗn loạn 5-seed của `VitLite` (escape rate 3/25 = 12% ở cả `v7` và `v8`, Welch `p≈0.76`). Lịch sử `v1.3`: sửa lỗi optimizer để encoder học thật; T1 (20 seeds) — **SimCLR thắng cả probe (0.854 vs JEPA 0.791, MAE 0.779) lẫn invariance (0.710 vs 0.703)**.
- **Ứng dụng:** studio WASM 7 tab chạy trên điện thoại: vẽ mặt nạ, xem lại đường huấn luyện, phổ canonical, kéo mục tiêu cho planner CEM, tube masking video, bảng tuyên bố/thống kê (Claims), và đường cong ngân sách lập kế hoạch (Curve).

**Lịch sử `v1.1`:** thêm T3 (video 3 khung, tube mask) và EB-JEPA đầy đủ — `z` được **inference** bằng 16 bước gradient descent thật trên năng lượng, không còn là stub. Khi đó SJ-4 báo cáo không kết luận được (góc 0.571 ± 0.475 rad, phương sai lớn); kết luận này đã được rút lại ở `v6.0.0`/T13 sau kiểm định 50 seed (SJ-4 **bị bác bỏ**).

**Kỷ luật bằng chứng:** mọi con số trong paper và README đều truy về `artifacts/telemetry.json` qua `CLAIMS.md`; chạy lại bằng một lệnh trong `REPRO.md`. Đây là **formal-model studio trên hệ tổng hợp**, không phải bằng chứng thực nghiệm về neuralese, và không có tái lập độc lập bên ngoài (0 tính đến 2026-12-21).

## License
MIT — see [LICENSE](LICENSE).
