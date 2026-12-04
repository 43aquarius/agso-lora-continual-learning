# Phase 2.3.10 — M1–M5 Readiness Decision Matrix

**Date**: 2026-12-04  
**Branch**: `review/phase-2-2-temp`  
**Formal GPU Runs Executed**: `0` (strictly CPU-only verification)  
**Decision Status**: **`READY_FOR_M1_M5_PILOT_PENDING_INDEPENDENT_REVIEW`** *(Mandatory Hold Active — Do NOT self-approve or launch M1–M5 without explicit review sign-off)*

## 1. Strict Criterion-by-Criterion Gate Table

| # | Gate Criterion | Status | Evidence Summary |
|---|---|---|---|
| 1 | Dual QP Explicit PSD / Symmetry / Finite Validation + SciPy SLSQP Cross-Check | **PASS** | `9/9` adversarial + `15/15` named + `200/200` random PSD (`max_scipy_diff = 4.03e-15`). |
| 2 | Complete M5 Failure State Machine & Atomic Transactional Rollback | **PASS** | `6/6` scenarios; bitwise-exact rollback of `(A, B, AdamW state_dict)` on all failure states; `0` silent violations. |
| 3 | Unrepresentable Anchor Infeasibility Counterexample & Closure | **PASS** | `03_unrepresentable_counterexample` & `05_conflicting_with_unrep` return `FAIL_INFEASIBLE` + atomic rollback. |
| 4 | Rank-Deficiency Safety Inside M5 Actual Code Path (Direct SVD, no `B^T B`) | **PASS** | `8/8` regimes PASS; `04_zero_B` returns `FAIL_RANK_DEFICIENT` + rollback; machine-precision relative residuals on `high_cond_1e6` & `huge_B_1e6`. |
| 5 | Real-Dtype `G_eff_W_metric` Numerical Guard Audit (FP64/FP32/FP16/AMP) | **PASS** *(with revision)* | Proved `1e-4` works for FP32/FP64 (`FP=0`) but has `FP=9/10` on FP16 `d=128` (`ret_max=1.145e-4`); requires dtype-aware guard (`5e-4` for FP16, `1e-4` for FP32/FP64) or FP32 master-gradient projection. |
| 6 | Real JSONL Training Log Generation & Independent Schema Parser | **PASS** | `80/80` records (4 modules × 20 steps), `schema_complete=true`, `silent_violations=0`, `parser_status=PASS`. |
| 7 | 100-Step × 3-Seed Long-Horizon M5 Stability Audit | **PASS** | `6/6` runs (`600/600` steps), `0` silent violations, `0` loss-increase steps, bounded norms & AdamW momentum divergence. |
| 8 | Real GPU / Real LLM M1–M5 Pilot (CUDA AMP/BF16, Real Transformer Gradients) | **NOT_RUN** | Intentionally prohibited in Phase 2.3.10; requires explicit independent review approval before launching. |
| 9 | Formal `F0–F6` / 36-Run Phase 2.3 GPU Suite | **NOT_RUN** | Strictly **BLOCKED** pending M1–M5 pilot execution and subsequent independent review. |

## 2. Explicit Scope Boundaries & Remaining Real-GPU Unknowns
- **No silent-violation gap remains** in the M5 algorithm, Dual QP solver, rank-deficiency path, or rollback transaction mechanism.
- **What has NOT been verified yet (and cannot be verified on CPU synthetic matrices)**:
  1. Real CUDA AMP (`BF16` / `FP16` + `GradScaler` / `TF32`) noise floors for `G_eff_W_metric` guard calibration.
  2. Real LLM (`Qwen2.5-3B` / `Llama`) stochastic mini-batch `unrep_residual_frac` and rollback frequency under M5.
  3. Wall-clock overhead and peak VRAM of M5 direct-SVD + Dual QP across all LoRA layers on T4/P100 GPU.

## 3. Recommended Next Action (Pending Independent Review)
- **Hold execution now**. Submit Phase 2.3.10 commit on `review/phase-2-2-temp` for ChatGPT independent review.
- **Only after explicit review approval**: Proceed to controlled **M1–M5 GPU pilot** using the dtype-aware guard (`1e-4` on FP32 master gradients / `5e-4` if FP16 inputs) and the verified JSONL logging schema, while keeping `F0–F6` and the 36-run suite blocked until M1–M5 results are audited.
