# Results Summary — jepa-neuralese v30.0.0

**Telemetry:** `artifacts/telemetry.json` · **Schema:** `29.0.0` · **Tasks:** 39 (`T1`–`T38` plus `T4b`)  
**Claims ledger:** [`CLAIMS.md`](../CLAIMS.md) · **Negative results:** [`NEGATIVE_RESULTS.md`](../NEGATIVE_RESULTS.md) · **Paper:** [`paper/main.pdf`](../paper/main.pdf)  
**One-command reproduction:** `bash scripts/verify_reproduction.sh`

This summary separates **algebraic/synthetic verification**, **refuted or unsupported claims**, and **empirical status**. Nothing below is a claim about real large-scale language agents.

## Status at a glance

| Claim | Verdict | Key evidence |
|---|---|---|
| SJ-1 | ✅ **verified** | Linear JEPA predictor singular values equal canonical correlations; numeric check within `5e-3` (`tests/spectral.rs::sj1_*`) |
| SJ-1b | 🟡 **weakly supported on toy** | Held-out learned CCA sum `3.954` vs oracle `3.988` (gap `0.035/4`), toy content only |
| SJ-2 | ✅ **verified** | Collapse detected via canonical spectral entropy/effective rank (T1/T2) |
| SJ-3 | ✅ **verified** | Predictor matches EDMD/Koopman analytic linearisation; T4 relative error `0.0027`, gate `1` |
| SJ-4 | ❌ **refuted** | 50-seed bootstrap/null test: angle `0.921`, CI `[0.805, 1.037]`, null `0.904`, beat-null fraction `0.46` |
| SJ-5 | ⚪ **not supported** | Under true-environment evaluation, spectral metric never beats linear/MLP baselines; T14 open `0.40` vs oracle `1.0` |
| SJ-6 | ⚪ **not supported** | T32 ensemble `0.92` vs L2 `0.78` (`Δ=+0.140 < +0.15`), CIs overlap, gate `0` |
| SJ-7 | ⚪ **not supported** | T34 TD `0.845` vs AR `1.000` (`Δ=-0.155`, `p=5.8e-9`), gate `0` |
| SJ-8 | ⚪ **not supported** | T36 containment gain `+0.04 < +0.10`, gate `0` |
| SJ-9 | ⚪ **not evaluated empirically** | T37 NTP capsule round-trip bit-exact (`141` bytes); no open-weight trace committed (`empirical_trace_available=0`) |
| SJ-10 | ✅ **supported on synthetic gate** | T38 adaptive white-box recovery: Fixed-Rank `1.000` → Randomized `0.5845` (`Δ=-0.4155`), utility drop `0.000`, clean FPR@1% `0.0285`, AUROC `1.000`, gate `1`; small-LM trace optional/uncommitted |

## SJ-10 adaptive spectral firewall (T38)

- **Attack model:** adaptive white-box attacker knows the fixed or CCA-derived retained subspace and places a payload in the retained/boundary band; randomized mask is keyed per session with deterministic PCG32.
- **Firewalls compared:** Fixed-Rank SSPJ (`r=12`), CCA-Spectrum Gated Projection, Randomized Spectral Subspace + calibrated RMT detector.
- **Calibration:** empirical clean-null median/MAD plus deterministic 2000-resample bootstrap 99th percentile; held-out FPR and Mann–Whitney AUROC.
- **Headline (50 seeds, 64-D synthetic lifted trajectories):**
  - Fixed-Rank adaptive recovery: `1.000` (CI `[1.000, 1.000]`)
  - CCA-gated adaptive recovery: `1.000`
  - Randomized adaptive recovery: `0.5845` (CI `[0.535, 0.638]`)
  - Randomized − Fixed: `-0.4155` (gate `≤ -0.40`; Welch `p ≈ 0`; CIs non-overlapping)
  - Oblivious tail recovery: `0.5023`
  - Max clean utility drop: `0.000` (gate `≤ 0.03`)
  - Clean FPR@1%: `0.0285` (gate `≤ 0.05`)
  - Detection AUROC: `1.000`
- **Honest limit:** no real SJ-9 small-LM trace is committed (`small_lm_trace_available=0`). Run `python3 scripts/calibrate_rmt_sj10.py --trace <path>` locally if you supply an open-weight trace. The published SJ-10 result is a formal synthetic-benchmark result, not a real-LLM empirical claim.

## Reproduction

```bash
bash scripts/verify_reproduction.sh
```

The script runs `cargo test --release --offline`, Python unit tests, two byte-identical `verify-all` runs, checks the metrics-only SHA-256 against `artifacts/telemetry.sha256` (with the same `rel=2e-3`, `abs=1e-3` cross-platform libm tolerance as CI when ULPs differ; structurally identical runs on other CPUs get `PASS_PLATFORM_VARIANCE` with exact diff count recorded), and writes `REPRO_RECEIPT.json`. It works natively, in Docker (`Dockerfile.repro`), or in Termux. Independent receipts can be filed with `.github/ISSUE_TEMPLATE/reproduction_receipt.yml`.
