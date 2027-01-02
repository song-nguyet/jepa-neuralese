# Changelog — jepa-neuralese

All notable changes. Format: [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
versions follow semantic-ish tagging (`vX.Y.Z`).

## [v30.0.0] — 2027-01-02

### Added
- SJ-10 empirical clean-null RMT calibration (`median/MAD + 2000-bootstrap 99th percentile`), CCA-gated and keyed randomized spectral firewalls, adaptive white-box boundary-band benchmark T38, optional `scripts/calibrate_rmt_sj10.py`.
- Reproduction issue template and publication launch docs: `docs/RESULTS_SUMMARY.md`, `docs/RELEASE_NOTES_EN_VI.md`, updated preprint source and `paper/main.pdf`.

### Results
- T38: Fixed-Rank 1.000 vs Randomized 0.5845 adaptive payload recovery (Δ -0.4155), utility drop 0.000, clean FPR@1% 0.0285, detection AUROC 1.000; CCA-gated 1.000, oblivious tail 0.5023 → **SJ-10 supported on synthetic gate**; small-LM real trace remains optional/uncommitted.

### Changed
- Telemetry schema **29.0.0** with 39 tasks; package/release metadata **30.0.0**.

## [v29.0.0] — 2027-01-02

### Added
- One-command independent reproduction kit: `Dockerfile.repro`, `scripts/verify_reproduction.sh`, `artifacts/telemetry.sha256`, `.github/workflows/repro-matrix.yml`, `REPRO_EXTERNAL.md`.
- Cross-repo integration in `neuralese-sdk` (NTPJ1 -> NTP v0.5 header/commitment/AEAD -> SSPJ proxy adapter) and `neuralese-pocket-lab` (offline JEPA World Model WASM mode, L2/TD Energy toggle, SJ-6–SJ-8 telemetry viewer).

### Changed
- Zenodo/CITATION/codemeta metadata now bundle the reproduction kit and paper PDF; telemetry/studio schema remains 28.0.0.

## [v28.0.0] — 2027-01-02

### Added
- `cfg_tree_env.rs` tree-search/CFG tasks and `decoupled_reasoner.rs` decoupled latent reasoner/talker with strict parameter matching.
- T35/T36 SJ-8 mixed-latent and CFG error-containment benchmarks; T37 NTP capsule exporter status.
- `ntp_bridge.rs` pure-Rust SHA-256 capsule roundtrip; CLI `export-ntp` and `probe-empirical`; optional `scripts/empirical_probe_sj9.py`.

### Results
- SJ-8 best CFG containment gain +0.040 < +0.10 → **not supported**; semantic mismatch adherence 1.00. SJ-9 NTP roundtrip bit-exact; no open-weight trace committed → empirical bridge **not evaluated**.

### Changed
- Telemetry schema **28.0.0** with 38 tasks; docs/paper/studio synchronized; wall-clock fields remain absent from JSON.

## [v27.0.0] — 2027-01-02

### Added
- Deterministic 16-bit FSA deduction environment, exact shortest-proof verifier, action-conditioned JEPA/SIGReg trainer and TD-energy beam planner.
- T33 spectral ablation and T34 OOD length generalization (depths 6–9, 50 seeds, 2,000 bootstrap resamples).

### Results
- SIGReg effective rank 5.96 vs no-SIGReg 5.96 (non-collapsed), but retrieval 0.065 vs 0.059; T34 TD energy 0.845 vs matched AR 1.000 (`Δ=-0.155`, `p=5.8e-9`) → **SJ-7 not supported**.

### Changed
- Telemetry schema **27.0.0** with 35 tasks; `wall_clock_ms` removed from JSON artifacts; paper tables, studio data, claims, negative results, REPRO and README synchronized.

## [v26.0.0] — 2027-01-02

### Added
- `jepa-world`: terminal-only CEM scoring (`CostMode::Terminal`) and `EnsembleTdEnergyCost` averaging deterministic TD checkpoints.
- `jepa-bench`: T32 reports the 3-head terminal `TDEnsemble` alongside the preserved v25 single-head `TD` metrics; gate remains evaluated on the pre-registered delta/CI/p criteria.
- Studio/WASM: three exported terminal TD heads (`td_e0..2_*`) and `td_energy_ensemble_scratch`; planner toggle uses the terminal ensemble.

### Results
- T32 `TDEnsemble` success `0.92` vs L2 `0.78` (`Δ=+0.140`, Welch `p=0.0478`), but bootstrap CIs overlap (`[0.840,0.980]` vs `[0.660,0.900]`) and delta is below `+0.15`; `sj6_gate_pass=0`, so SJ-6 remains **not supported**. T31 unchanged (best H≤8 delta `+0.080`).

### Changed
- Telemetry schema **26.0.0** with 33 tasks; paper tables, studio data, docs/claims/negative results/README/REPRO synchronized; version metadata bumped to `26.0.0`.

## [v25.0.0] — 2027-01-02

### Added
- `jepa-world`: `energy_head.rs` implements a deterministic 2-hidden-layer goal-centred TD energy head (`3d -> 64 -> 64 -> 1`, ReLU, Polyak EMA or hard sync); `td_trainer.rs` adds frozen EDMD replay, HER goal relabeling, expectile TD loss (`kappa=0.75`, `gamma=0.98`) and optional ranking margin; `cost.rs` adds the `RolloutCost` trait with `L2GoalCost`, `SpectralRhoCost` and `TdEnergyCost`, plus `cem_plan_cost`.
- `jepa-bench`: new falsifiable SJ-6 tasks **T31** (clean/noisy pendulum horizon budget curve, H=4/8/12, CEM 24x3) and **T32** (torque-limited swing-up, max torque 0.3, horizon 30), each with 50 deterministic seeds, 2000 bootstrap resamples and Welch tests.
- Four regression tests: `td_energy_head_adamw_updates_leaves`, `td_energy_head_golden_bit_determinism`, `td_energy_zero_at_goal_sanity`, and `td_cem_success_requires_reaching_the_simulated_goal`.

### Changed
- Telemetry schema **25.0.0** with 33 tasks (T1-T32 + T4b); T31/T32 expose the TD budget curve, Bellman residual and gate metrics. The pre-registered gate is honestly unmet: T32 TD 0.90 vs L2 0.78 (+0.120), overlapping bootstrap CIs and Welch p=0.1005, so SJ-6 remains **not supported**.
- `wasm/jepa_studio.c` exports the trained seed-0 TD weights and `td_energy_scratch`; `docs/index.html` adds the L2/TD planner toggle. Version metadata, paper tables, studio data, README, REPRO, CLAIMS and NEGATIVE_RESULTS are synchronized.

## [v18.0.0] — 2027-01-01

### Changed
- T23 JEPA-style latent planner: train on 2000 transitions for 150 epochs (was 400x60) and add receding-horizon latent MPC (`JEPALatentMpc`). Results (50 seeds): open-loop 0.02 -> 0.06, MPC **0.14**, Oracle 1.0. Schema **18.0.0**; file SHA `c76776d6daab96d9…`, metrics-only SHA `129ddc8084c36ce8…`.

## [v17.0.0] — 2026-12-31

### Added
- `jepa-core::data::gen_complex_batch`: 8x8 complex sprites (shape + distractor + lighting + noise); task T25 held-out representation learning (50 seeds): learned 2.416 vs oracle 3.674, gap 1.258, eval probe 0.408. Schema 17.0.0 (26 tasks), file SHA `7e9d75e406ccf36c…`, metrics-only SHA `093a2b43e6b3c195…`.

## [v16.0.0] — 2026-12-31

### Added
- `jepa-world`/`jepa-bench`: DoubleCartPole two-pole cart (6-D) + T24 transfer (50 seeds, horizon 25): Linear=Spectral=Eigen 0.42, Random 0.30, Oracle 0.50. Schema 16.0.0 (25 tasks), file SHA `59b591ea88e1e4f4…`, metrics-only SHA `ed673c6c504aa805…`.

## [v15.0.0] — 2026-12-31

### Added
- T23 PixelCartPole with learned MLP encoder + action-conditioned linear predictor (JEPA-style next-latent loss, 4-D latent, 60 epochs, 50 seeds): JEPALatent 0.02 vs Oracle 1.0. Schema 15.0.0 (24 tasks), file SHA `f2b4f688ec112163…`, metrics-only SHA `e07bf7c4127cd9ca…`.

## [v14.0.0] — 2026-12-30

### Added
- T22 pixel planning with fixed quadratic feature map `[p, p^2]` (32-D) + linear dynamics; QuadraticFeatures 0.0 vs Oracle 1.0 (50 seeds, horizon 15). Schema 14.0.0 (23 tasks), file SHA `34db6eab1ba855c8…`, metrics-only SHA `0ed392e95311c34b…`.

## [v13.0.0] — 2026-12-31

### Changed
- All 22 tasks now use **50 seeds/task** (T13 already 50). T1 SimCLR 0.828 probe / 0.714 invariance > JEPA 0.770/0.704 > MAE 0.733/0.702; T14 open 0.44/0.38/0.38, MPC 0.52/0.54/0.56. Schema **13.0.0**; file SHA `0606a3f500ead7ed…`, metrics-only SHA `245109852c020ad5…`.

## [v12.0.0] — 2026-12-30

### Added
- `jepa-bench`: new **T21** pixel-space planning task — unsupervised PCA encoder (16-D PixelCartPole pixels → 6-D latent), linear latent dynamics, latent CEM; 20 seeds, horizon 15: PixelLinear 0.00, LatentPCA 0.00, Oracle 0.95.

### Changed
- Telemetry schema **12.0.0** with 22 tasks; paper tables 22; studio_data schema 12.0.0; docs/paper/claims/NEGATIVE/README/theory/explained synced; file SHA `0a2c134225e9b57b…`, metrics-only SHA `9f0aaf4f5b44b832…`.
- Version metadata `12.0.0` across Python/Rust crates/Cargo.lock/CITATION/codemeta/zenodo/REPRO/README.

## [v11.0.1] — 2026-12-30

### Fixed
- `jepa-core`: `version()` now uses `env!("CARGO_PKG_VERSION")` instead of the hardcoded `"1.4.0"`, so `jepa-cli help` reports the real release version. Regression test `version_matches_cargo_pkg`.

### Changed
- Version metadata synced to `11.0.1` (Python, four crates, Cargo.lock, CITATION, codemeta, zenodo, REPRO, README); schema stays `11.0.0`; telemetry unchanged.

## [v11.0.0] — 2026-12-30

### Added
- `jepa-world`: four new environments — `DoublePendulum` (coupled chaotic 4-D), `Acrobot` (6-D trig observation wrapper), `MountainCar` (goal x>=0.5), `PixelCartPole` (4x4 rendered image observation, 16-D); deterministic/bounded test `transfer_envs_are_deterministic_and_bounded`.
- `jepa-bench`: transfer tasks **T17** (DoublePendulum), **T18** (Acrobot), **T19** (MountainCar), **T20** (PixelCartPole), 20 seeds each, true-env success: T17 Linear=Spectral=Eigen 0.80/Oracle 0.85; T18 0.95/Oracle 1.0; T19 Linear=Spectral 0.25, Eigen 0.20, Random 0.10, Oracle 1.0; T20 learned 0.0/Oracle 0.95 (pixel-space negative result).

### Changed
- Telemetry schema **11.0.0** with 21 tasks; `paper/tables.tex` 21 tables; studio_data schema 11.0.0; docs/paper/claims/NEGATIVE/README/theory/explained synced; file SHA `0995d51731a6817c…`, metrics-only SHA `ac377c92608167b1…`.
- Version metadata `11.0.0` across Python/Rust crates/Cargo.lock/CITATION/codemeta/zenodo/REPRO/README.

## [v10.0.0] — 2026-12-30

### Added
- `jepa-world`: new nonlinear `SpringMass` environment (obs `[x, v]`, goal rest at `x=0.5`, force in `[-2,2]`, gravity-like cubic restoring `-2x-0.2v-0.5x³`, test `spring_mass_is_deterministic_and_bounded`).
- `jepa-bench`: new **T16** transfer task on SpringMass (20 seeds, horizon 25, true env): Random 0.20, Linear = Spectral = Eigen 0.30, Oracle 1.00.
- T15 expanded: 96×6 budget ablation (`Linear_Large`/`Spectral_Large`/`Eigen_Large` 0.05/0.05/0.00) and receding-horizon MPC (`MpcLinear`/`MpcSpectral`/`MpcEigen`/`MpcOracle` 0.10/0.10/0.05/0.90).
- Studio: planner tab now has a Pendulum/CartPole selector and an in-browser Cartesian CartPole CEM rollout.
- Historical correction banners on `docs/reports/v8/*.md`.

### Changed
- Telemetry schema bumped **10.0.0** with 17 tasks; `paper/tables.tex` now 17 tables; studio_data schema 10.0.0; docs/paper/claims/NEGATIVE/README/theory/explained synced; file SHA `f965c81153f78208…`, metrics-only SHA `283409deed569a8b…`.
- Version metadata synced to `10.0.0` (Python, Rust crates, Cargo.lock, CITATION, codemeta, zenodo, REPRO, README).

## [v9.0.0] — 2026-12-30

### Added
- `jepa-world`: new `CartPole` environment (continuous force, gravity, 5-D observation `[x, x_dot, sinθ, cosθ, θ_dot]`, Clone/Default); deterministic reset, bounded dynamics, regression test `cartpole_is_deterministic_and_bounded`.
- `jepa-bench`: new **T15** transfer task evaluating Random / Linear / Spectral / Eigen / Oracle on CartPole (20 seeds, horizon 15, true environment rollout): Random 0.05, Eigen 0.10, Linear 0.15, Spectral 0.15, Oracle 1.00 — SJ-5 remains unsupported.

### Changed
- Telemetry schema bumped **9.0.0** with 16 tasks; `paper/tables.tex`, `docs/studio_data.json` (schema 9.0.0), docs/paper/claims/studio synced; file SHA `587eeff128ceeaf0…`, metrics-only SHA `43b0264d32196d36…`.
- Version metadata synced to `9.0.0` (Python, four Rust crates, Cargo.lock, CITATION, codemeta, zenodo, REPRO, README).

## [v8.3.0] — 2026-12-30

### Changed
- All tasks now use **20 seeds (0..19)** (T13 stays 50); training/T1/T2/T3/T4/T4b/T9 metrics regenerated.
- T1 ranking changes with 20 seeds: SimCLR wins invariance 0.710 (JEPA 0.703, MAE 0.703) and linear probe 0.854 (JEPA 0.791, MAE 0.779); JEPA beats no baseline. T1-ViT probe 0.322, ER 1.172±0.224, invariance 0.314. T2 probe 0.819, ER 4.94; T3 MSE 2.009/probe 0.405; T4 error 0.00237/rho 0.9950; T4b held-out angle 0.821±0.389; T9 3.956 vs 3.988 gap 0.032. Schema stays `8.0.0`, file SHA `38163e3539d0ee9d…`, metrics-only SHA `1c70683248ef5f9b…`.

## [v8.2.0] — 2026-12-30

### Changed
- Planning tasks T5–T12 and T14 now use **20 seeds (0..19)** instead of 5 (training tasks stay at 5, T13 stays 50) to reduce small-sample noise.
- Regenerated telemetry: T10 SJ5Rho 0.2→0.1, Precision 0.0→0.05, Oracle 1.0; T11 open 0.3 / MPC 0.5; T12 Lifted 0.20→0.30, Linear 0.10→0.25, held-out RMSE 0.0094→1.0558 (some seeds blow up); T14 open 0.45/0.45/0.40, MPC 0.65/0.70/0.70, oracle 1.0; T6 gap 0.116, T7 rho leading 0.9974 / last 0.9881. Schema stays `8.0.0`, file SHA `239aa5b26ff4f5ac…`, metrics-only SHA `1f522b74471bb6d9…`.

## [v8.1.4] — 2026-12-30

### Fixed
- `jepa-world`: `oracle_plan` now runs CEM directly on the true-dynamics `env.simulate` cost (5 refinement iterations, `ORACLE_ITERATIONS`) instead of 64 random-shooting samples; rejects zero samples with a test (`oracle_rejects_zero_samples`).

### Changed
- Regenerated telemetry: T10 `Oracle_success_mean` 0.8 → 1.0; T5 oracle costs decrease (H25 0.0136 → 0.0029, H5 0.3424 → 0.3109); schema stays `8.0.0`, file SHA `57a789d09a7907ba…`, metrics-only SHA `d000703f5fe59251…`.

## [v8.1.3] — 2026-12-30

### Fixed
- `jepa-bench`: T4b and T13 now fit the EB predictor and canonical directions on the first 75% of transitions and infer/score z on the held-out final 25%, removing in-sample leakage. T13 remains refuted: angle 0.921, CI [0.805, 1.037], null 0.904, beats null 46% (< 50%); T4b low-ρ angle 0.628±0.390.

### Changed
- Regenerated telemetry/paper tables/studio/assets; schema stays `8.0.0`, file SHA `76c25019ddb4e934…`, metrics-only SHA `476bfa4bfab59ae3…`.

## [v8.1.2] — 2026-12-29

### Fixed
- `jepa-world`: `EigenModel` now pairs each covariance eigenvector with the correlation along that mode (computed from centered projections) instead of pairing sorted canonical-correlation ρ values with covariance eigenvectors by index. Regression test `eigen_model_pairs_rho_with_its_covariance_eigenvector`.

### Changed
- Regenerated telemetry (only T5 `EigenMpc_*_cost_*` diagnostics change slightly; planning success unchanged); schema stays `8.0.0`, file SHA `f214747826b7c25d…`, metrics-only SHA `5f3d583b8235f7e7…`.

## [v8.1.1] — 2026-12-29

### Fixed
- `jepa-bench`: T9 now evaluates SJ-1b CCA on a disjoint held-out content batch (`train_jepa_data_eval`) instead of in-sample embeddings; T12 RMSE diagnostic fits the lifted model on the transition prefix and scores the final unseen horizon (1-step 0.0082 → 25-step 0.0990) instead of in-sample errors.
- `jepa-world`: removed the dead `SpectralModel.whitener` field (computed but never used in prediction).

### Tests
- Extended `smoke_tasks_produce_finite_telemetry` to require held-out metadata for T9/T12.

### Changed
- Regenerated telemetry/docs/studio/assets: T9 learned 3.956 vs oracle 3.988, gap 0.032; T12 RMSE 0.0082/0.0990; schema stays `8.0.0` (file SHA `9ae9700ee71fa7e5…`, metrics-only SHA `e195fd3302ea0ee3…`).

## [v8.1.0] — 2026-12-29

### Fixed
- `jepa-world`: `Pendulum::step` and `ObservablePendulum::step` now use real gravity torque `ω' = a − 0.5·sin(θ)` instead of the gravity-free `−0.5·sin(ω)` term, matching the T4 analytic linearisation. Regression test `pendulum_has_gravity_restoring_torque`.

### Changed
- All dynamics-dependent telemetry regenerated (schema stays `8.0.0`): T4 relative error 0.0042 → 0.0028; T4b low-ρ angle 0.526 → 0.725; T6 spectral gap 0.149 → 0.117; T7 ρ_last 0.949 → 0.987; T13 angle 0.829 → 0.894, CI [0.780, 1.002], null 0.862, beat null 48% (still refuted); T11 open 0.6 → 0.2 / MPC 0.6; T12 Lifted 0.2/0.2, Linear 0.0/0.2, RMSE 0.0073 → 0.1204; T14 open 0.6→0.4→0.2 at 192×10, MPC 0.8, oracle 1.0. Docs/paper/claims/studio synced; file SHA `78c8ecfc9a2e4569…`, metrics-only SHA `1b967f49d80dcf8c…`.

## [v8.0.4] — 2026-12-29

### Fixed
- `crates/jepa-bench/src/tasks.rs`: T4b `z_inference` metadata now derives from `EbConfig.steps` (16 GD steps, matching code/docs) instead of the stale literal "12 GD steps".
- `REPRO.md`: title/version updated to v8.0.4, test counts synced (32 Rust / 15 Python), T8/T10 history typo fixed, v8.0.3/v8.0.4 notes added.
- External-reproduction date unified to `2026-12-21` across README, CLAIMS, NEGATIVE_RESULTS, assets and studio metadata.

### Tests
- Added assertions for T4b `z_inference` metadata, REPRO version header, and evidence-date consistency; version metadata synced to `8.0.4`.

### Changed
- Regenerated `artifacts/telemetry.json`, `docs/telemetry.json`, `paper/tables.tex`, `docs/studio_data.json`, assets; schema remains `8.0.0` (file SHA `1973635ab015e4dd…`, metrics-only SHA `d068b2a577530b78…`).

## [v8.0.3] — 2026-12-29

### Fixed
- `jepa-world`: `Env: Clone` and `collect_transitions` now clones the env before resetting, so caller environments keep their `reset(seed + offset)` planning start state instead of the terminal state of data collection. This corrected planner metrics across T5–T10, T12 and T14 (T14 open-loop 192×10 changes 1.0 → 0.8; the v7.0 "1.0 = oracle" claim is withdrawn).
- `planner.rs`: shared `PREDICTED_SUCCESS_COST` / `TRUE_SUCCESS_COST` constants, `actions_are_finite` / `reaches_goal` helpers, explicit finite-cost checks in `predicted_success()` and oracle/CEM `success`.
- `models.rs`: Gauss-Jordan solver uses a rank pointer with partial pivoting; singular/free columns are pinned to 0 instead of emitting garbage; removed dead ridge assignment in `LinearModel::fit`.
- `jepa-bench`: shared `SUCCESS_METRIC` metadata constant, `success_metric` added to T11/T12/T14; removed unused `_unused_rng_marker`.
- Python CLI `verify <path>` now passes the given path to `claim_checks()`.
- Version metadata synced to `8.0.3` across `pyproject.toml`, `CITATION.cff`, `codemeta.json`, `src/jepa_neuralese/__init__.py`, README badge and `scripts/render_telemetry.py`.

### Tests
- Added `collect_transitions_does_not_mutate_caller_env`, `predicted_success_rejects_non_finite_cost`, `cem_rejects_non_finite_model_predictions`, `cem_zero_horizon_and_single_sample_do_not_panic`, `solve_linear_handles_singular_systems_without_garbage`, CLI custom-path test, docs/artifacts telemetry sync test, version-consistency test, and extended `success_metric` metadata checks.

### Changed
- Regenerated `artifacts/telemetry.json`, `docs/telemetry.json`, `paper/tables.tex`, `docs/studio_data.json`; synced CLAIMS.md, NEGATIVE_RESULTS.md, README.md, docs/theory.md and paper prose to the corrected metrics. Schema stays `8.0.0` (file SHA `8d5c1428c6668f9e…`, metrics-only SHA `d068b2a577530b78…`).

## [v8.0.2] — 2026-12-26

### Added
- `PlanResult::predicted_success()` for historical predicted-cost benchmarks; `cem_plan`/`cem_plan_weighted` success now requires true simulated goal reach; regression test `cem_success_requires_reaching_the_simulated_goal`.
- `success_metric` metadata on T5/T6/T7/T8/T10. Zero metric drift vs v8.0.1; schema remains `8.0.0`.

## [v8.0.1] — 2026-12-26

### Fixed
- QA sync of schema `8.0.0` telemetry and paper tables; removed `wall_clock` from `docs/studio_data.json`.

### Changed
- Shipped company QA reports under tracked `docs/reports/v8/`.

## [v8.0.0] — 2026-12-25

### Added
- Arithmetic-only (no-`libm`) Box-Muller in `crates/jepa-core/src/rng.rs` (`log_unit`, `newton_root`, `angle_pair`) with `determinism_no_libm` golden-bit regression lock scanning `next_gauss` and all three helpers.
- 7-tab Live Studio (`docs/index.html`: adds Claims & Statistics and Planning Curve tabs) backed by deterministic `scripts/generate_studio_data.py` → `docs/studio_data.json` (metrics-only SHA `f303476338a5f87a…`).
- Copied `assets/social_preview_1280x640.png` → `docs/social_preview_1280x640.png` so relative `og:image` works when `docs/` is the GitHub Pages root.

### Fixed
- `docs/index.html`: `st.formal_model` → `st.formal_model_studio` and `og:image` set to `social_preview_1280x640.png`.
- `tests/test_artifacts.py`: schema check bumped to `8.0.0`; `test_studio_data_deterministic` writes to `tempfile.TemporaryDirectory()` instead of overwriting `docs/studio_data.json`.
- `crates/jepa-core/src/rng.rs`: corrected `log_unit` / `angle_pair` doc comments and removed unused final `state` assignment in `reference_pair`.
- `scripts/generate_studio_data.py`: stripped stale internal brief comment.
- `CLAIMS.md`: fixed `by-chứng` typo → `bằng chứng`.

### Changed
- Telemetry schema `8.0.0` (15 tasks, file SHA `38831b33f41e01d1…`, metrics-only SHA `f303476338a5f87a…`); `paper/tables.tex`, `CLAIMS.md`, `NEGATIVE_RESULTS.md`, `REPRO.md`, and `README.md` synced.
- `T1-ViT` variance disclosure: the `v7→v8` shift (`vit_probe_mean 0.296→0.339`, `vit_er_mean 1.067→1.351`, `vit_er_std 0.031→0.388`, `vit_invariance_mean 0.410→0.383`) reflects chaotic 5-seed `VitLite` variance (3/25 = 12% escape rate in both `v7` and `v8`, Welch `p≈0.76`), not an architectural improvement.

## [v7.0.0] — 2026-12-24

### Added
- T14 budget-scaling curve: EDMD lifted + open-loop CEM reaches 1.0 true success at 192×10 (0.6 at 24×3, 0.8 at 96×6), matching the oracle. Planning loop closed.

### Fixed
- CI regenerates `paper/tables.tex` before Python tests; doc-number tests use ±0.01 tolerance to survive cross-platform libm ULP differences.

### Changed
- Telemetry schema `7.0.0` (15 tasks, SHA `e5b1cc15de32e6a6…`).

## [v6.0.0] — 2026-12-23

### Added
- T13: 50-seed statistical test of SJ-4 with 2000 bootstrap resamples and random-direction null. Inferred residual latent does not beat chance (angle 0.829, CI [0.717, 0.942] vs null 0.795; beats null in 44% of seeds). SJ-4 refuted; earlier inconclusive wording retracted.

### Changed
- Telemetry schema `6.0.0` (14 tasks, SHA `aca31f3fb3aa4f08…`); paper + README + NEGATIVE_RESULTS updated.

## [v5.0.0] — 2026-12-23

### Added
- T12 budget ablation: EDMD lifted model with 96×6 CEM reaches 0.8 true success vs 0.6 (24×3) and 0.6 (linear at either budget); multi-step RMSE diagnostics. Identifies optimisation budget, not model accuracy, as the main remaining bottleneck.

### Changed
- Telemetry schema `5.0.0` (13 tasks, SHA `c14edf9c879b6747…`); paper abstract + new subsection.

## [v4.0.0] — 2026-12-22

### Added
- T11 evaluates planner actions on the true environment (and receding-horizon replanning), correcting a methodological artifact. All learned planners: 0.6 true success vs oracle 1.0; the ρ-metric advantage of T10 disappears.

### Changed
- Telemetry schema `4.0.0` (12 tasks, SHA `ab803525540b94c9…`); paper and CLAIMS retract the partial-rehabilitation claim.

## [v3.0.0] — 2026-12-22

### Added
- T10 isolates the planning metric with a fixed world model; `cem_plan_weighted`; metric-sensitivity proposition in the paper. ρ and precision weights double success over Euclidean (0.4 vs 0.2). SJ-5 revised to partial/qualified.

### Changed
- Telemetry schema `3.0.0` (11 tasks, SHA `a25015cf6fef492b…`); monograph date/abstract updated.

## [v2.0.0] — 2026-12-21

### Added
- Full monograph paper with complete SJ-1/SJ-2/SJ-3 proofs, SJ-1b/4/5 analysis, related work, negative results, and 10 generated tables from telemetry.
- `scripts/generate_paper_tables.py` + `test_paper_tables_match_telemetry`: paper numbers are generated, never hand-typed.
- CI regenerates tables before compiling the PDF.

### Changed
- Telemetry schema `2.0.0` (no metric changes; SHA `7eadcdadecf3a11c…`).

## [v1.9.0] — 2026-12-21

### Added
- `gen_content_batch` with true content variables and T9. SJ-1b weakly supported (learned CCA 3.954 vs oracle 3.988).

## [v1.8.0] — 2026-12-21

### Added
- EDMD lifted-space world models (`LiftedModel`, `SpectralLiftedModel`) and T8. SJ-5 refuted a fourth time (learned 0.2 vs oracle 1.0), now with the world model SJ-3 predicts.

## [v1.7.1] — 2026-12-21

### Added
- `NEGATIVE_RESULTS.md`, `CHANGELOG.md`, and a consistency test for their numbers.

## [v1.7.0] — 2026-12-21

### Added
- `spectral::canonical_directions` — target-space canonical directions ordered by ρ.
- T4b measures SJ-4 against the proper low-ρ direction: `T4b.lowrho_angle_mean=0.526±0.343` (inconclusive).

## [v1.6.0] — 2026-12-21

### Added
- `ObservablePendulum` with full state `[sin θ, cos θ, ω]`; T7 tests SJ-5 without hidden-velocity confound. Learned planners 0.2 vs oracle 1.0 — SJ-5 still unsupported.

## [v1.5.0] — 2026-12-20

### Added
- `NoisyPendulum` and T6: canonical correlations genuinely differ (ρ₁ 0.999, ρ₂ 0.850, gap 0.149); spectral/eigen planners still fail (0.0 vs oracle 1.0).

## [v1.4.1] — 2026-12-20

### Changed
- Zero build warnings; fixed stale numbers in docs; added `test_claims_ledger_numbers_match` to block stale figures.

## [v1.4.0] — 2026-12-20

### Added
- Real `train_vit_jepa` with `VitLite` + multi-block masking. Negative result: probe 0.296 ≈ chance, ER 1.067.

## [v1.3.0] — 2026-12-20

### Fixed
- **Critical optimizer bug**: `AdamW` replaced `Var` handles in a params vector while layers held old `Rc`, so encoders never updated. Leaf values now live in `RefCell`, optimizer calls `Var::set_value`; regression test `adamw_updates_through_rc_clone`.

### Changed
- SimCLR stub replaced by real in-batch InfoNCE (τ=0.5).

### Removed
- Withdrawn: all learning-derived numbers from v1.0.0–v1.2.0.

## [v1.2.0] — 2026-12-20

### Added
- Non-saturating T1 `invariance_score`; `EigenModel` (ρ-weighted Koopman eigenbasis) as 6th planner.

## [v1.1.0] — 2026-12-19

### Added
- T3 video sprites with tube masking; full EB-JEPA with inferred residual `z`; studio tab 5 (`tube_sample` WASM kernel).

## [v1.0.0] — 2026-12-19

### Added
- Initial release: zero-dep Rust core (tensor, reverse-mode AD, layers, AdamW, masks, VICReg/SIGReg, diagnostics, Jacobi/CCA/Koopman), world envs + CEM planners, T1/T2/T4/T4b/T5, CLI `verify-all`, forward-only WASM studio (4 tabs), LaTeX paper, bilingual README, CLAIMS/REPRO, CI/CD.

### Note
- Learning-derived numbers from this tag are withdrawn (see v1.3.0). Algebraic SJ-1/SJ-2/SJ-3 tests and env/planner results remain valid.
