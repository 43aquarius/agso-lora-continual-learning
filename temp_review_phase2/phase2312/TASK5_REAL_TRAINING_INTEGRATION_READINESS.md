# Phase 2.3.12 — Task 5: Real Training Integration Pre-Audit

**Execution Kernel**: `merivirrat/agso-lora-phase2312-final-audit` (CPU-only; **GPU runs = 0**)  
**CPU Unit Test Evidence**: `temp_review_phase2/phase2312/output/task5_selective_opt_unittest.json`

## 1. Eight-Point Integration Readiness Matrix

| # | Integration Concern | Status | Verification Evidence & Required M1–M5 Pilot Action |
|---|---|---|---|
| 1 | Single optimizer managing multiple LoRA modules: per-parameter AdamW state save/restore | **VERIFIED** *(CPU PyTorch)* | CPU unit test (`task5_selective_opt_unittest.json`) verified keying `copy.deepcopy(opt.state[param])` directly by `Parameter` object restores Module 1's `exp_avg`/`exp_avg_sq`/`step` bit-for-bit (`step==1`) while leaving Modules 0, 2, 3 untouched (`step==2`). |
| 2 | Independent per-module optimizers: keeping LR scheduler, `GradScaler`, and optimizer steps synchronized | **UNVERIFIED** *(GPU/AMP not run)* | Requires synchronized scheduler stepping across optimizer list and `GradScaler.step(opt_i)` per module; **preferred approach for M1–M5 is single shared `AdamW` with selective per-param state rollback (Item 1)** to avoid multi-optimizer `GradScaler` complexity. |
| 3 | AMP dtype conversions across FP16/BF16 params, grads, FP32 AdamW state, and FP64 M5 solver | **UNVERIFIED** *(GPU/AMP not run)* | Design requires casting `(B_old, A_old, B_new, A_new)` to FP64 for M5 SVD/Dual QP and casting `A_final` back to master FP32 weights; real CUDA AMP `GradScaler` overflow/skip interaction must be verified in M1–M5 GPU pilot. |
| 4 | Clearing `.grad` after rollback | **VERIFIED** *(CPU PyTorch)* | `opt.zero_grad(set_to_none=True)` after selective rollback verified all `.grad is None` (`grads_cleared_after_rollback: true`), preventing stale gradient leakage into the next step. |
| 5 | Whether LR scheduler should roll back on partial vs full step rollback | **UNVERIFIED** *(design policy, not run in real LLM)* | Under selective per-module rollback, passing modules advance so the global LR scheduler should NOT roll back; under Scheme A global rollback (all modules aborted), scheduler step should be skipped. Must be validated in M1–M5 pilot. |
| 6 | Transaction boundary under gradient accumulation | **VERIFIED** *(CPU PyTorch)* | CPU unit test verified snapshot occurs once immediately before `opt.step()` (after all micro-batches finish `.backward()`), not per micro-batch; M5 runs once per optimizer step. |
| 7 | Whether partial-module rollback under a single shared optimizer corrupts other modules | **VERIFIED** *(CPU PyTorch)* | Verified `other_modules_untouched_step2: true` when restoring `opt.state[param]` selectively (fixing Phase 2.3.10's full `load_state_dict` bug). |
| 8 | Multi-GPU (DDP / FSDP) state consistency & gradient synchronization risk | **NOT_APPLICABLE** *(for single-GPU T4/P100 M1–M5)* / **UNVERIFIED** *(for multi-GPU)* | M1–M5 Kaggle pilot runs on single GPU (`T4`/`P100`); if ever scaled to DDP/FSDP, per-rank M5 decisions must be synchronized (`all_reduce` / broadcast) to prevent rank divergence. |

## 2. Summary
- **CPU-verified items**: `4 / 8` (`Items 1, 4, 6, 7`) — confirming single-optimizer selective per-param rollback is clean, low-overhead, and avoids multi-optimizer `GradScaler` synchronization complexity.
- **Unverified GPU/AMP items**: `4 / 8` (`Items 2, 3, 5, 8`) — explicitly kept `UNVERIFIED` because formal GPU runs = `0`.
