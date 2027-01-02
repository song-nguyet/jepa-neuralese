# SJ-7 FSA Symbolic Reasoning Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add a deterministic finite-state deduction world, action-conditioned JEPA/SIGReg representation learning, TD-energy beam planning, and falsifiable OOD length-generalization benchmarks without disturbing existing T1–T32 results.

**Architecture:** The symbolic world is a pure Rust FSA generator/verifier with 16-bit fact states, rule preconditions/additions, an exact shortest-proof oracle, and train/OOD instance generation. The learned stack uses small `jepa-core` MLPs: an encoder for state/action, an action-conditioned predictor, optional SIGReg, and the existing TD energy head; all plans are executed and graded by the exact verifier. New benchmark IDs are T33/T34 because current T17/T18 already exist; schema becomes 27.0.0.

**Tech Stack:** zero-dependency Rust, `jepa-core` `Var`/`AdamW`/`sigreg`/CCA/Jacobi/Pcg32, existing `jepa-world`/`jepa-bench`/`jepa-cli`, deterministic Python unittest artifact checks, plain HTML/WASM studio.

**Spec:** User request “Discrete Symbolic Reasoning — Mini-FSA Deduction World Model (SJ-7, Schema 10.0.0)”, adapted to the current v26.0.0 repository by preserving existing T17/T18 and using T33/T34/schema 27.0.0.

## Global Constraints

- Zero external crates and no new `libm` dependence; all symbolic randomness uses `Pcg32`.
- Every planned action sequence is executed and judged step-by-step by `FsaEnv`’s exact rule verifier.
- Train proof depths are `[3,5]`; OOD proof depths are `[6,9]`, with no OOD-seed tuning.
- OOD evaluation uses 50 deterministic seeds and 2,000 deterministic bootstrap resamples.
- `wall_clock_ms` remains available for console summaries but is removed from telemetry JSON and studio JSON serialization.
- Existing T1–T32 metrics and tests remain unchanged.
- SJ-7 is marked supported only if all three pre-registered gate conditions pass; otherwise claims state `not_supported` or `refuted` with the measured failure.

## Review Focus

1. Rule validity: a planner must never execute a rule whose preconditions are absent; test exact verifier and invalid-action rejection in the FSA world task.
2. Proof termination: solved states must be recognized exactly and no proof may be accepted after the budget; test optimal proof length and budget boundaries.
3. OOD separation: training seeds/rules must not leak into OOD instances; assert disjoint deterministic instance hashes and depth ranges in T34 metadata.
4. Representation collapse: SIGReg and no-SIGReg runs must be compared on the same transitions; test effective-rank/spectrum outputs are finite and deterministic.
5. Telemetry portability: serialized JSON must contain no `wall_clock_ms` or absolute workspace path; add artifact regression checks.

---

### Task 1: Exact deterministic FSA deduction world

**Files:**
- Create: `crates/jepa-world/src/fsa_env.rs`
- Modify: `crates/jepa-world/src/lib.rs`
- Test: `crates/jepa-world/tests/world.rs`

**Interfaces:**
- Produces `FsaRule { pre: u16, add: u16 }`, `FsaInstance`, `FsaEnv`, `FsaStep`, `FsaProof`.
- Produces `FsaEnv::generate(seed, depth_range, rule_count)`, `reset_instance`, `valid_actions`, `apply_rule`, `is_solved`, `shortest_proof`, `verify_proof`, `state_bits`, `goal_bits`, and deterministic instance hashing.

- [ ] **Step 1: Write failing tests**

Add `fsa_env_solution_verifier_is_exact` and a focused invalid-rule test. Assert that the generated proof reaches the exact goal in `L_opt`, a truncated proof fails, an invalid precondition is rejected, and the same seed yields identical rules/start/goal/proof.

- [ ] **Step 2: Run the tests and observe the expected missing-module failure**

Run: `cargo test --release --offline -p jepa-world fsa_env_solution_verifier_is_exact -- --nocapture`

- [ ] **Step 3: Implement `fsa_env.rs`**

Use 16 facts (`u16` masks), deterministic rule pools of 20–32 rules, a guaranteed hidden proof chain of the requested depth, distractors/dead ends, exact forward chaining, BFS shortest-proof verification, and `Pcg32` instance generation. Keep the action set limited to currently valid rules.

- [ ] **Step 4: Run world tests**

Run: `cargo test --release --offline -p jepa-world`

- [ ] **Step 5: Commit**

```bash
git add crates/jepa-world/src/fsa_env.rs crates/jepa-world/src/lib.rs crates/jepa-world/tests/world.rs
git commit -m "feat(world): add deterministic FSA deduction environment"
```

### Task 2: Action-conditioned FSA JEPA and exact verifier planner

**Files:**
- Create: `crates/jepa-world/src/fsa_jepa.rs`
- Modify: `crates/jepa-world/src/lib.rs`
- Test: `crates/jepa-world/tests/world.rs`

**Interfaces:**
- Produces `FsaJepaConfig`, `FsaJepaModel`, `FsaTrainResult`, `FsaPlanResult`.
- Produces `train_fsa_jepa(instances, cfg, seed, use_sigreg)`, `fsa_beam_plan(env, model, head, horizon, beam_width)`, `execute_fsa_plan`, and latent retrieval/spectrum diagnostics.

- [ ] **Step 1: Write failing tests**

Add `fsa_jepa_sigreg_prevents_trivial_collapse` and `fsa_beam_planner_executes_valid_rules_only`. Assert finite/non-collapsed SIGReg output against a deliberately constant baseline, and assert every executed action is in `FsaEnv::valid_actions` while final success is verifier-based.

- [ ] **Step 2: Run tests to confirm missing interfaces**

Run: `cargo test --release --offline -p jepa-world fsa_jepa_sigreg_prevents_trivial_collapse -- --nocapture`

- [ ] **Step 3: Implement encoder/predictor/trainer**

Use `Linear` layers with deterministic Pcg32 initialization: state/action input from 16-bit fact bits, 16-D state latent and 16-D action embedding, concatenated action-conditioned predictor, `jepa_l2` successor loss plus optional `sigreg`. Keep target encoding detached by passing a cloned target `Var`; report retrieval accuracy at k=1/2/4, effective rank, top-rho gap, finite loss and collapse diagnostics.

- [ ] **Step 4: Implement exact receding-horizon beam planner**

Expand only valid rules, use predictor/TD energy or goal-distance scoring for beam ordering, execute only the first selected action in the real `FsaEnv`, replan, and stop only when `is_solved()` returns true. Never use predicted cost for final success.

- [ ] **Step 5: Run all world tests**

Run: `cargo test --release --offline -p jepa-world`

- [ ] **Step 6: Commit**

```bash
git add crates/jepa-world/src/fsa_jepa.rs crates/jepa-world/src/lib.rs crates/jepa-world/tests/world.rs
git commit -m "feat(world): add action-conditioned FSA JEPA planner"
```

### Task 3: T33/T34 symbolic benchmarks and exact statistics

**Files:**
- Modify: `crates/jepa-bench/src/tasks.rs`
- Modify: `crates/jepa-bench/tests/bench.rs`
- Modify: `crates/jepa-cli/src/json.rs`

**Interfaces:**
- Produces `task_t33(seeds, train_instances) -> TaskResult` for SIGReg/no-SIGReg/untrained retrieval and spectral ablation.
- Produces `task_t34(seeds, train_instances) -> TaskResult` for OOD depths 6–9 and H=1/2/4 TD-energy, L2, matched AR policy, and random valid policy.

- [ ] **Step 1: Write failing benchmark assertions**

Extend smoke tests to require T33/T34 names and metrics: `success_mean`, retrieval-at-k, `effective_rank`, `top_rho_gap`, 50-seed metadata for T34, bootstrap count 2000, and gate fields.

- [ ] **Step 2: Run smoke test and observe missing task failure**

Run: `cargo test --release --offline -p jepa-bench smoke_tasks_produce_finite_telemetry -- --nocapture`

- [ ] **Step 3: Implement T33**

Generate train-depth instances only, train matched SIGReg/no-SIGReg encoders on identical transitions, evaluate true successor retrieval at k={1,2,4}, compute `canonical_correlations` on `(z_t,z_{t+1})`, effective rank and top-rho gap, and include an untrained deterministic encoder baseline. Do not tune on OOD seeds.

- [ ] **Step 4: Implement T34**

Use OOD instances with depths 6–9 and budget 1.25×`L_opt`; compare TD-energy beam H=1/2/4, L2 beam, matched autoregressive MLP policy trained only on optimal train proofs, and random-valid policy. Grade all methods through exact verifier execution. Emit 2,000 bootstrap CIs and Welch p for TD-ensemble/TD-energy vs AR, plus H=2-vs-H=1 and SIGReg-ablation gate fields.

- [ ] **Step 5: Implement the pre-registered gate**

Set `sj7_gate_pass=1` only when OOD H≥2 TD-energy beats AR by ≥0.20 with non-overlapping CIs and Welch p<0.05, H≥2 improves over H=1 or reaches ≥0.90, and T33 SIGReg preserves effective rank/spectrum relative to no-SIGReg. Otherwise set it to 0 and preserve the measured verdict.

- [ ] **Step 6: Run benchmark tests**

Run: `cargo test --release --offline -p jepa-bench`

- [ ] **Step 7: Commit**

```bash
git add crates/jepa-bench/src/tasks.rs crates/jepa-bench/tests/bench.rs crates/jepa-cli/src/json.rs
git commit -m "feat(bench): add SJ-7 FSA representation and length generalization tasks"
```

### Task 4: Telemetry portability, schema 27, docs and Studio

**Files:**
- Modify: `crates/jepa-cli/src/json.rs`, `crates/jepa-cli/src/main.rs`
- Modify: `scripts/generate_studio_data.py`, `scripts/generate_paper_tables.py`, `scripts/render_telemetry.py`
- Modify: `tests/test_artifacts.py`
- Modify: `CLAIMS.md`, `NEGATIVE_RESULTS.md`, `REPRO.md`, `README.md`, `CHANGELOG.md`, `docs/index.html`
- Regenerate: `artifacts/telemetry.json`, `docs/telemetry.json`, `paper/tables.tex`, `docs/studio_data.json`, preview assets

**Interfaces:**
- Produces schema `27.0.0`, 35 tasks (`T1..T34 + T4b`), no `wall_clock_ms` in artifact/studio JSON, and a compact FSA Studio mode that displays symbolic facts/rules and exact solver status.

- [ ] **Step 1: Add artifact regression tests first**

Assert schema 27.0.0, T33/T34 task IDs, no `wall_clock_ms` recursively in telemetry/studio JSON, no absolute workspace paths, required SJ-7 gate fields, and `docs/index.html` contains the FSA mode identifiers.

- [ ] **Step 2: Run the tests and confirm expected failure**

Run: `python3 -B -m unittest tests.test_artifacts -v`

- [ ] **Step 3: Remove wall-clock serialization**

Keep `TaskResult.wall_clock_ms` for console summaries if useful, but omit it from `telemetry_json` and keep the studio generator’s canonical payload metrics/metadata-only.

- [ ] **Step 4: Bump schema/version metadata and regenerate artifacts**

Update current package/schema version to 27.0.0 without changing historical v26 entries. Run `verify-all`, copy telemetry to docs, regenerate paper/studio/preview files.

- [ ] **Step 5: Update claims honestly**

Read the generated T33/T34 gate fields. If any condition fails, write `SJ-7 not_supported`/`refuted` and include exact retrieval, spectrum, OOD solve rates, CIs and p-values. Only write supported if every gate condition is true.

- [ ] **Step 6: Add compact FSA Studio view**

Add a deterministic symbolic panel to the existing planner tab: 16 fact bits, goal mask, valid rule count, selected beam action, exact verifier result, and H=1/2/4 result summary. Keep all payload local and within the existing forward-only/WASM constraints; omit generated neural weights if they do not fit the 32 KB budget.

- [ ] **Step 7: Run the full verification suite**

```bash
cargo test --release --offline
python3 -B -m unittest discover -s tests -v
cargo clippy --release --offline --all-targets -- -D warnings
cargo run --release --offline --bin jepa-cli -- verify-all artifacts
git diff --check
```

Expected: all tests pass, all metrics finite, no wall-clock fields in JSON, and the SJ-7 verdict matches the computed gate.

- [ ] **Step 8: Commit/tag/push**

```bash
git add -A
git commit -m "release: v27.0.0 symbolic FSA SJ-7 benchmarks"
git tag -a v27.0.0 -m "JEPA-Neuralese v27.0.0 — SJ-7 symbolic FSA reasoning"
git push origin main && git push origin v27.0.0
```
