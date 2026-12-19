# JEPA-Neuralese Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build `jepa-neuralese` v1.0.0 — a pocket, reproducible Spectral-JEPA studio (Rust zero-dep core + Python/numpy wrapper + forward-only WASM studio + LaTeX paper) that teaches JEPA, verifies SJ-1/SJ-1b/SJ-2/SJ-3 numerically, explores SJ-4, and fairly tests SJ-5 on synthetic planning tasks.

**Architecture:** Four Rust crates (`jepa-core` tensor/AD/objectives/diagnostics/spectral, `jepa-world` envs+planners, `jepa-bench` T1/T2/T4/T4b/T5, `jepa-cli` `verify-all`) with deterministic PCG32 data generation everywhere. Python is a thin plotting/verification wrapper over committed JSON artifacts, never a second training implementation. Studio is forward-only and reads committed telemetry.

**Tech Stack:** Rust 2021 (no external crates in core), Python ≥3.10 + numpy (tests via stdlib `unittest` on this device; CI may add `pytest`), HTML/JS + C→wasm kernels (fallback path proven in `koopman-neuralese`), LaTeX via Tectonic in CI.

**Spec:** `docs/superpowers/specs/2026-12-18-jepa-neuralese-design.md`

## Global Constraints

- Rust core: **zero external crates**; license MIT; version `1.0.0`.
- Deterministic data: PCG32, seeds fixed in code/ledger; no network downloads in benchmarks.
- Every number in paper/README must trace to `artifacts/telemetry.json` field via `CLAIMS.md`.
- Evidence wording verbatim in README: formal-model studio on synthetic systems; external independent reproductions: 0 (2026-12-18).
- Pocket sizes only: embedding `d=64`, images `16x16`, patch `4x4`, ViT-lite 2 layers/4 heads, batches fit CPU-in-Android; wall-clock recorded per task.
- SJ-1 is two-sided-whitened alpha only; SJ-1b/SJ-4/SJ-5 are conjectures and must be reported all three ways (supported / inconclusive / refuted).

## Review Focus

1. **Collapsed / near-constant batch (all-equal embeddings):** diagnostics must report ER≈1, κ large, canonical ρ≈0 and VICReg variance term >0 — never NaN or a silent 0 loss.
2. **Singular covariance (d ≥ N or collinear whitening input):** CCA/whitening must add ridge ε, clamp ρ∈[0,1], and flag `rank_deficient` instead of dividing by zero.
3. **Context mask covering target or empty context:** mask sampling must guarantee context non-empty and disjoint from targets; empty-context input is an explicit error, not an all-zero embedding.
4. **OOD / out-of-range planner goal and horizon drift (H=25):** planner must return best-effort rollout + `success=false`, never panic or claim success from latent distance alone.
5. **NaN/Inf propagation from aggressive LR:** training loop must detect non-finite loss, stop, and record `diverged=true` in artifact rather than emitting a plausible-looking metric.

---

### Task 1 (P0): Repo scaffold

**Files:**
- Create: `Cargo.toml`, `crates/{jepa-core,jepa-world,jepa-bench,jepa-cli}/Cargo.toml`, `crates/*/src/lib.rs` (or `main.rs` for cli), `LICENSE`, `CITATION.cff`, `codemeta.json`, `.zenodo.json`, `pyproject.toml`, `.github/workflows/{ci.yml,release_matrix_and_pdf.yml}`, `README.md` (stub with evidence line), `CLAIMS.md`, `REPRO.md`
- Test: `cargo test --release` (1 smoke test), `python3 -m unittest discover -s tests`

**Interfaces:**
- Produces: workspace members above; CLI subcommands stubbed `verify-all <dir>`, `bench`, `export`.

- [ ] Init workspace + manifests matching `koopman-neuralese` profile (`opt-level=3,lto,codegen-units=1`).
- [ ] Write smoke test `jepa_core::version() == "1.0.0"`; run, expect pass.
- [ ] Add CI workflows mirroring sibling repo (cargo test → cli verify-all → python unittest → wasm build-if-target).
- [ ] Commit.

### Task 2 (P1): Tensor + reverse-mode AD + layers + optim

**Files:**
- Create: `crates/jepa-core/src/{rng,tensor,autodiff,layers,optim}.rs`
- Test: `crates/jepa-core/tests/gradcheck.rs`, `crates/jepa-core/tests/layers.rs`

**Interfaces:**
- Consumes: `rng::Pcg32::new(seed: u64) -> Self`, `next_f32() -> f32`, `fill(&mut [f32], scale: f32)`.
- Produces: `Tensor { rows, cols, data: Vec<f32> }` with `zeros/new/from_vec`; AD tape API `Var::new(Tensor)`, ops `matmul/add/bias_add/mul_scalar/relu/gelu/layernorm_row/softmax_row/sum_all/sum_sq`, `backward()`; layers `Linear::new(rng,in,out)`, `forward(&Var)->Var`; `AdamW::new(lr,wd)`, `step(params, grads)`.

- [ ] Write finite-difference gradcheck test (central diff, ε=1e-3, tol 1e-3 rel for f32) covering matmul, layernorm, gelu, softmax, loss=sum_sq.
- [ ] Run; expect FAIL (missing API).
- [ ] Implement tape AD (topological order, accumulate grads), layers, AdamW.
- [ ] Run gradcheck + layer shape tests; expect PASS with max abs err < 1e-3 (f32) — tighter checks in release diagnostics JSON (Review Focus #1/#5).
- [ ] Commit.

### Task 3 (P2): JEPA machinery — encoders, masks, objectives, diagnostics

**Files:**
- Create: `crates/jepa-core/src/{encoders,masks,objectives,diagnostics}.rs`
- Test: `crates/jepa-core/tests/objectives.rs`, `crates/jepa-core/tests/masks.rs`, `crates/jepa-core/tests/diagnostics.rs`

**Interfaces:**
- Consumes: Task 2 `Linear`, `Var` ops, `Pcg32`.
- Produces: `MlpEncoder`, `VitLite` (`forward_patches(patches:&[f32], mask:&[bool])`), `sample_multiblock(rng,grid=4)->MaskSet{context,target_blocks}`, `sample_tube(rng)->MaskSet` (interface + tiny test only), `jepa_l2(pred,target)`, `cosine_loss`, `vicreg(z,zp,lambda,mu,nu)`, `sigreg(z,rng)->f32`, `effective_rank(&Tensor)`, `participation_ratio`, `covariance`, `alignment_uniformity`.

- [ ] Write analytic tests: SIGReg(Gauss-ish synthetic, N=512,d=64) < 0.05; VICReg(constant batch) variance-term >0 and total >0 (Focus #1); masks disjoint/non-empty over 200 draws (Focus #3); ER(constant)=1±1e-4, ER(orthogonal rows)≈min(N,d).
- [ ] Run; expect FAIL.
- [ ] Implement encoders (patch embed + 2-block attention), masks (4 targets 15–20%, AR 0.75–1.5; context 85–100%), EMA target update `ema_update(target,online,m=0.996)`, objectives, diagnostics (all finite-guarded, Focus #5: return `Result`/flag on non-finite).
- [ ] Run; expect PASS. Commit.

### Task 4 (P4a): Spectral core — Jacobi eigensolver, CCA, canonical spectrum

**Files:**
- Create: `crates/jepa-core/src/spectral.rs`
- Test: `crates/jepa-core/tests/spectral.rs`

**Interfaces:**
- Consumes: `Tensor`, `covariance`.
- Produces: `jacobi_eigh(&Tensor)->(eigvals:Vec<f32>,eigvecs:Tensor)`, `whiten(&Tensor,ridge)->(Tensor, Tensor)`, `canonical_correlations(x:&Tensor,y:&Tensor)->Vec<f32>` sorted desc, clamped [0,1], `spectral_predictor(x,y)->Tensor`, `principal_angles(a,b)->Vec<f32>`.

- [ ] Write tests: known 2x2 eig; CCA(lin-related pair)=analytic ρ±1e-4; CCA(x,x)=1s; CCA(independent Gaussians, N=512,d=16) all <0.3; rank-deficient input flagged + finite (Focus #2); predictor with Σxx=Σyy=I ⇒ singular values = ρ±1e-4 (SJ-1 numeric identity).
- [ ] Run; expect FAIL. Implement Jacobi rotations (symmetric), whitening via eigendecomp + ridge 1e-5, CCA via whitened cross-cov SVD (Jacobi SVD on whitened matrix).
- [ ] Run; expect PASS. Commit.

### Task 5 (P3): Pocket tasks T1/T2 + data generators

**Files:**
- Create: `crates/jepa-bench/src/{lib,tasks,metrics,report}.rs`, `crates/jepa-core/src/data.rs` (sprite/nuisance generators)
- Test: `crates/jepa-bench/tests/tasks.rs`, python `tests/test_artifacts.py` (loads JSON schema)

**Interfaces:**
- Consumes: Tasks 2–4 public APIs.
- Produces: `gen_sprites(rng,n)->(images,labels)`, `gen_nuisance(rng,n)->(images,content_id,nuisance)`, `train_jepa(cfg,seed)->TrainResult{weights,curves:Vec<CurvePoint>}`, `train_mae_stub`, `train_simclr_stub` (tiny, same step budget), `linear_probe`, `knn_accuracy`, `task_t1(seed)`, `task_t2(seed) -> TaskResult`.

- [ ] Tests: generators deterministic (same seed ⇒ identical bytes); probe on separable toy >90%; T1/T2 run end-to-end for seed 0 with finite metrics and wall-clock recorded.
- [ ] Implement generator + compact training loops reusing Task 2/3 (MAE/SimCLR only in T1, per spec §8.1).
- [ ] Run; expect PASS; commit artifacts seed-0 preview JSON.

### Task 6 (P5a): Dynamics T4 + residual alignment T4b

**Files:**
- Create: `crates/jepa-world/src/env_pendulum.rs`, `crates/jepa-core/src/dynamics.rs` (Lorenz integrator, EDMD)
- Test: `crates/jepa-bench/tests/dynamics.rs`

**Interfaces:**
- Produces: `pendulum_step(state,action,dt)`, `pendulum_analytic_jacobian(state)->Tensor`, `lorenz_step`, `edmd(trajs,obs)->(Tensor,Vec<f32>)`, `task_t4(seed)`, `task_t4b(seed)` (EB stub `z`: predictor = f(s_x,z), z trained to minimise residual; compare z-span² to low-ρ subspace via `principal_angles`).

- [ ] Tests: pendulum Jacobian vs finite diff <1e-5; EDMD on pendulum leading |μ| within 5% of analytic linearisation (SJ-3 gate); T4b returns angles in [0,π/2], finite even on constant input (Focus #1/#2).
- [ ] Implement; Lorenz qualitative only (no numeric claim). Run; PASS. Commit.

### Task 7 (P5b): World envs E1–E3 + five planners + T5

**Files:**
- Create: `crates/jepa-world/src/{lib,env_grid,env_particles,planner}.rs`, `crates/jepa-bench/src` T5 wiring
- Test: `crates/jepa-world/tests/planners.rs`, `crates/jepa-bench/tests/tasks.rs` (T5)

**Interfaces:**
- Produces: `Env` trait (`reset(seed)`, `step(action)`, `observe()->Tensor rows=1`, `goal_dist()`), `cem_plan(model,obs,goal,horizon,samples,iters,rng)->PlanResult{actions,success,pred_cost}`, planners `oracle/random_shooting/pixel_mpc/mlp_mpc/spectral_mpc` behind one enum, `task_t5(seed,h)`.

- [ ] Tests: oracle solves E3 tiny instance; random never exceeds oracle in wall-clock sanity bound; all planners return `success:bool` (never panic) on unreachable goal (Focus #4); fairness assertion — same sample budget passed to all CEM planners.
- [ ] Implement E1 pendulum swing-up, E2 grid maze, E3 particle goal; CEM; spectral distance `(1-ρ_k)` weighting from Task 4 spectrum.
- [ ] Run T5 at H=5/H=25 seeds 0..4 (CI-smoke reduced subset via env var, full in release job). Commit.

### Task 8 (P3/P4 completion): CLI verify-all + telemetry + plots

**Files:**
- Create: `crates/jepa-cli/src/main.rs`, `src/jepa_neuralese/{__init__,bench,plot,cli}.py`, `scripts/render_telemetry.py`, `assets/*` (generated), `tests/*.py`
- Modify: `CLAIMS.md`, `REPRO.md`

**Interfaces:**
- CLI: `jepa-cli verify-all artifacts/` runs all v1.0.0 tasks × seeds 0..4, writes `artifacts/telemetry.json` (`schema_version`, per-task `{mean,std,per_seed,wall_clock_s,config_hash}`), exit≠0 if any metric non-finite or SJ gate schema missing. `export-weights <path>` dumps planner weights JSON for studio.

- [ ] Python tests: telemetry schema keys present; every number cited in README/paper draft exists as field path (sync list in `CLAIMS.md`).
- [ ] Implement CLI + python wrapper; run `verify-all`; inspect magnitudes (probe accuracies well above chance, ρ∈[0,1], ER sane). Fix seeds/budgets if degenerate — record change. Commit JSON + PNGs.

### Task 9 (P6): Forward-only WASM studio (4 tabs)

**Files:**
- Create: `wasm/jepa_studio.c`, `docs/index.html`, `docs/telemetry.json` (copy/symlink of artifact subset)
- Test: `tests/test_studio.py` (static: 4 tab ids, no external CDN, telemetry fetch path)

**Interfaces:**
- C exports: `jepa_mask_sample(seed)`, `jepa_forward(weights_json_ptr,len,input_ptr,len)->out`, `jepa_cem_step(...)`. JS: Mask Painter (canvas rects), Train (replay curves from telemetry + live forward on mask change), Canonical Spectrum (bar chart of ρ from telemetry), Planner Playground (drag goal, run CEM in wasm, draw rollout + latent energy heatmap).

- [ ] Build wasm with clang `--target=wasm32` (fallback only if rust wasm target absent on device; decision recorded in README). Smoke: node/python wasm instantiation or browser manual check screenshot.
- [ ] No bit-parity claim anywhere in UI copy (spec §11). Commit.

### Task 10 (P7/P8): Paper, docs/theory.md, release

**Files:**
- Create: `docs/theory.md` (10 chapters with runnable snippets referencing crate APIs), `paper/main_jepa_neuralese.tex`
- Modify: `README.md` (bilingual, claims table), `CLAIMS.md` (SJ-1..5, T1..T5,T4b with limits), `REPRO.md`, `.github/workflows/release_matrix_and_pdf.yml`

**Interfaces:**
- Paper sections exactly as spec §10; every table value generated from telemetry (script-checked, Task 8 test extended to tex numbers).

- [ ] Write theory chapters mapping 1:1 to code modules; tex with SJ-1/SJ-2/SJ-3 proof sketches, SJ-1b/SJ-4/SJ-5 as conjectures with verdicts from data.
- [ ] CI: Tectonic builds PDF; release job cross-builds binaries on tag `v*`; attach PDF + wheel.
- [ ] `cargo test --release` + `verify-all` + python tests green; tag `v1.0.0`. Commit.

---

## Self-Review Mapping (spec → task)

- Goals G1 field guide → Task 10 theory.md; G2 SJ-1..5 → Tasks 4,6,7,8,10; G3 studio → Task 9; G4 ledger/REPRO → Tasks 1,8; G5 paper/release → Task 10.
- Non-goals enforced: V-JEPA-lite interface-only Task 3; MAE/SimCLR only T1 Task 5; no GPU/torch/downloaded data anywhere (Global Constraints).
- Review Focus 1–5: pinned in Tasks 3,4,6,7 tests as noted inline.
- Size note: plan is intentionally signature+test level; bodies are decided by tests above, not transcribed.
