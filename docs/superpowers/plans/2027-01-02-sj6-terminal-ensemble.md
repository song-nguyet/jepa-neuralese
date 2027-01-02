# SJ-6b Terminal TD Ensemble Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add a terminal-only 3-head TD energy ensemble for SJ-6b, verify it on T32, export all ensemble weights to WASM, and ship the next synchronized release.

**Architecture:** Keep the existing single-head cumulative TD benchmark unchanged for historical comparability. Add an `EnsembleTdEnergyCost` rollout objective and a terminal mode in the CEM cost planner; T32 reports both the old single TD and the new `TDEnsemble` method, with the SJ-6 gate evaluated on the ensemble. The Studio exports the same three deterministic heads and switches the TD planner toggle to terminal ensemble selection.

**Tech Stack:** zero-dependency Rust (`jepa-core`, `jepa-world`, `jepa-bench`, `jepa-cli`), Python telemetry/studio generators and unittest, C/WASM studio kernel, LaTeX paper tables.

**Spec:** Approved in conversation 2027-01-02: 3-head terminal ensemble is the next increment; keep v25 single-head result and pre-registered gate; add `TDEnsemble` and export three heads.

## Global Constraints

- No external crates or `libm` non-determinism; golden-bit tests must remain green.
- Keep T1–T30 and existing T31/T32 single-head `TD_*` metrics unchanged; add new `TDEnsemble_*` fields rather than renaming.
- T31/T32 use 50 deterministic seeds `0..49`, 2,000 bootstrap resamples, Welch `p<0.05`, non-overlapping CIs, and delta `>= +0.15` on T32.
- Schema goes from `25.0.0` to `26.0.0`; regenerate `artifacts/telemetry.json`, `docs/telemetry.json`, `paper/tables.tex`, `docs/studio_data.json`, WASM, README/CLAIMS/NEGATIVE_RESULTS/REPRO/CHANGELOG.
- Do not claim SJ-6 support unless the fresh full T32 telemetry satisfies the gate.

## Review Focus

1. A planner candidate with NaN/infinite model predictions must still be rejected in terminal mode; add a non-finite test.
2. Ensemble averaging must remain deterministic across repeated calls and seed ordering; add a bit-determinism/equality test.
3. Empty/zero-horizon rollout in terminal mode must return finite zero cost and never panic; add zero-horizon test.
4. Policy checkpointing/export must not silently overwrite the historical v25 single-head weights; keep v25 exports and add v26 exports explicitly.
5. T32 seed ordering and bootstrap resampling must not change old `TD_*` values; verify old metrics equal v25 in telemetry tests.

---

### Task 1: Terminal ensemble cost and planning mode

**Files:**
- Modify: `crates/jepa-world/src/cost.rs`
- Modify: `crates/jepa-world/src/lib.rs`
- Modify: `crates/jepa-world/tests/world.rs`

**Interfaces:**
- Consumes: `TdEnergyHead::energy_tensor(&Tensor,&Tensor)->f32`, `RolloutCost`, `cem_plan_cost`.
- Produces: `EnsembleTdEnergyCost::new(Vec<TdEnergyHead>, &[f32])`, `impl RolloutCost`, `cem_plan_cost_mode(..., CostMode)`, `CostMode::{Cumulative, Terminal}`.

- [ ] **Step 1: Write failing tests**

Add to `crates/jepa-world/tests/world.rs`:

```rust
#[test]
fn ensemble_td_energy_is_zero_at_goal_and_finite() { /* average of 2 heads; assert 0 at goal, >=0 elsewhere */ }

#[test]
fn terminal_cem_rejects_nan_and_handles_zero_horizon() { /* custom NaN Model + Terminal mode; assert !success and finite 0 cost at h=0 */ }
```

- [ ] **Step 2: Run test to verify it fails**

Run: `cargo test --release --offline -p jepa-world ensemble_td_energy_is_zero_at_goal_and_finite -- --nocapture`
Expected: compile error for missing ensemble API.

- [ ] **Step 3: Implement API**

In `cost.rs` add:

```rust
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CostMode { Cumulative, Terminal }

#[derive(Clone)]
pub struct EnsembleTdEnergyCost {
    pub heads: Vec<TdEnergyCost>,
}
```

`EnsembleTdEnergyCost::new(heads, goal_obs)` builds per-head `TdEnergyCost`; its `cost` returns the finite mean of head costs (or `1e6` when the mean is non-finite). Factor the CEM loop into `cem_plan_cost_mode(..., mode)`; `Cumulative` keeps existing behavior, `Terminal` evaluates `cost_fn` only after the final predicted observation. `cem_plan_cost` remains a wrapper returning `Cumulative`.

- [ ] **Step 4: Run world tests**

Run: `cargo test --release --offline -p jepa-world`
Expected: all tests pass.

- [ ] **Step 5: Commit**

```bash
git add crates/jepa-world/src/cost.rs crates/jepa-world/src/lib.rs crates/jepa-world/tests/world.rs
git commit -m "feat(world): add terminal ensemble TD rollout planner"
```

### Task 2: T32 TDEnsemble metrics and gate

**Files:**
- Modify: `crates/jepa-bench/src/tasks.rs`
- Test: `crates/jepa-bench/tests/bench.rs`

**Interfaces:**
- Consumes: `EnsembleTdEnergyCost`, `CostMode::Terminal`, `cem_plan_cost_mode`, `train_td_head`.
- Produces: T32 `TDEnsemble_*` metrics, T31/T32 metadata `ensemble_steps=200`, `ensemble_heads=3`, `ensemble_mode=terminal`; gate fields retain `sj6_gate_pass`.

- [ ] **Step 1: Extend smoke assertions**

In `bench.rs` smoke test assert T31 has `sj6_gate_pass`; T32 has `TDEnsemble_success_mean`, `TDEnsemble_minus_L2`, `TDEnsemble_welch_p`, `TDEnsemble_ci_nonoverlap`, and metadata `ensemble_mode=terminal`.

- [ ] **Step 2: Run the failing smoke test**

Run: `cargo test --release --offline -p jepa-bench smoke_tasks_produce_finite_telemetry -- --nocapture`
Expected: fail with missing metric.

- [ ] **Step 3: Implement T32 ensemble path**

In `t32_seed`, keep the existing single `TD` head at `steps=100, use_rank=false` and its `TD_*` output. In parallel collect `candidate_td_ensemble`: train 3 heads with seeds `seed + 10000*k`, `steps=200`, `batch=32`, `lr=0.01`, `use_rank=true`; average their `bellman_residual`; plan with `EnsembleTdEnergyCost::new(heads, &goal)` and `CostMode::Terminal`; emit `TDEnsemble_success_mean/std`, `TDEnsemble_ci95_lo/hi`, `TDEnsemble_minus_L2`, `TDEnsemble_welch_p`, `TDEnsemble_ci_nonoverlap`. Compute `sj6_gate_pass` from `TDEnsemble` applying the pre-registered criteria (`diff>=0.15`, non-overlap, `p<0.05`).

- [ ] **Step 4: Run bench tests and probe T32 full seeds**

Run: `cargo test --release --offline -p jepa-bench`
Expected: tests pass. Run a short example/full `cargo run --release --offline --bin jepa-cli -- verify-all artifacts` and verify `TDEnsemble_minus_L2`, CI and p satisfy or honestly fail the gate.

- [ ] **Step 5: Commit**

```bash
git add crates/jepa-bench/src/tasks.rs crates/jepa-bench/tests/bench.rs
git commit -m "feat(bench): add terminal TD ensemble metrics to T32"
```

### Task 3: WASM ensemble export and Studio toggle

**Files:**
- Modify: `crates/jepa-world/examples/dump_td_weights.rs`
- Modify: `wasm/jepa_studio.c`
- Modify: `docs/index.html`
- Test: `tests/test_artifacts.py`

**Interfaces:**
- Consumes: `train_td_head` for 3 heads on `TorqueLimitedPendulum` seed 0, `steps=200`, `batch=32`, `lr=0.01`, `use_rank=true`.
- Produces: three exported weight sets (`td_e{0,1,2}_w1...`) and `td_energy_ensemble_scratch()` returning terminal ensemble energy; Studio `plan-cost=td` uses `td_energy_ensemble_scratch` at the final rollout state.

- [ ] **Step 1: Add failing static test**

Add to `tests/test_artifacts.py` test `test_sj6_terminal_ensemble_studio`: assert `docs/index.html` contains `td_energy_ensemble_scratch`, WASM bytes contain that export and three weight prefixes, and T32 metadata has `ensemble_mode=terminal`.

- [ ] **Step 2: Run test to verify it fails**

Run: `python3 -B -m unittest tests.test_artifacts.TestTelemetry.test_sj6_terminal_ensemble_studio -v`
Expected: fail before new export.

- [ ] **Step 3: Export 3 heads and update JS**

Extend `dump_td_weights.rs` to print three TorqueLimitedPendulum seed-0 heads (`seed + 10000*k`) with `steps=200`, `batch=32`, `lr=0.01`, `use_rank=true`; preserve the old v25 `td_w1...` constants and add `td_e0_*`, `td_e1_*`, `td_e2_*`. Add `td_energy_ensemble_scratch()` in C using mean of the three head energies; make `tdEnergyAt` in Studio read the ensemble at the final rollout state and label it `TD ensemble`.

- [ ] **Step 4: Rebuild WASM and verify node smoke**

Run: `clang --target=wasm32 -nostdlib -O3 -Wl,--no-entry -Wl,--export-all -o docs/jepa_studio.wasm wasm/jepa_studio.c` and node smoke that `td_energy_ensemble_scratch()` is finite and zero when input equals goal.

- [ ] **Step 5: Commit**

```bash
git add crates/jepa-world/examples/dump_td_weights.rs wasm/jepa_studio.c docs/index.html tests/test_artifacts.py docs/jepa_studio.wasm
git commit -m "feat(studio): export and use terminal TD ensemble weights"
```

### Task 4: Release telemetry, docs, schema and full verification

**Files:**
- Modify: all version metadata (`.zenodo.json`, `CITATION.cff`, `Cargo.lock`, crates `Cargo.toml`, `pyproject.toml`, `CITATION.cff`, `codemeta.json`, `src/jepa_neuralese/__init__.py`)
- Modify: `scripts/generate_studio_data.py`, `scripts/generate_paper_tables.py`, `tests/test_artifacts.py`
- Modify: `CHANGELOG.md`, `CLAIMS.md`, `NEGATIVE_RESULTS.md`, `README.md`, `REPRO.md`, `docs/explained.html`
- Regenerate: `artifacts/telemetry.json`, `docs/telemetry.json`, `paper/tables.tex`, `docs/studio_data.json`, `assets/social_preview_1280x640.png`, `docs/social_preview_1280x640.png`

**Interfaces:**
- Consumes: Task 2 T32 metrics and gate.
- Produces: schema `26.0.0`, 33 tasks, synchronized claims/studio/paper, release tag `v26.0.0`.

- [ ] **Step 1: Bump versions and schema**

Change `"24.0.0"`/`25.0.0` current metadata to `26.0.0`; set `telemetry_json` schema to `"26.0.0"`; update `STUDIO_SCHEMA_VERSION`, version assertions, task sets unchanged (33 tasks), and test expectations.

- [ ] **Step 2: Regenerate artifacts from a fresh verify-all**

Run: `cargo run --release --offline --bin jepa-cli -- verify-all artifacts`, then `cp artifacts/telemetry.json docs/telemetry.json`, `python3 scripts/generate_paper_tables.py`, `python3 scripts/generate_studio_data.py`, `clang ...`, `python3 scripts/render_telemetry.py`, copy social preview to `docs/`.

- [ ] **Step 3: Update docs honestly**

Record v26.0.0 in CHANGELOG; CLAIMS gets T32 `TDEnsemble` numbers and gate verdict computed from artifact (if gate passes, mark SJ-6 supported on T32 and state conditions; if it fails, keep `not_supported`). NEGATIVE_RESULTS explains v25 single-head failure and v26 ensemble result; REPRO/README/studio schema updated.

- [ ] **Step 4: Verify full suite and drift**

Run: `cargo test --release --offline`, `python3 -B -m unittest discover -s tests -v`, `cargo run --release --offline --bin jepa-cli -- verify-all artifacts`, `cargo clippy --release --offline --all-targets -- -D warnings`, and `git diff --check`.
Expected: all pass and no untracked probe files.

- [ ] **Step 5: Commit, tag, push**

```bash
git add -A
git commit -m "release: v26.0.0 terminal TD ensemble SJ-6b"
git tag -a v26.0.0 -m "JEPA-Neuralese v26.0.0 — terminal TD ensemble SJ-6b"
git push origin main && git push origin v26.0.0
```
