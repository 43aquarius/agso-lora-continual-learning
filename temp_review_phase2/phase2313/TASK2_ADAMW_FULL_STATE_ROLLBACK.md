# Phase 2.3.13 — Task 2: Complete Recursive Shared-AdamW State Rollback Verification

**Execution Kernel**: `merivirrat/agso-lora-phase2313-gate-reconcile` (CPU-only, PyTorch `2.11.0+cpu`)  
**Evidence Artifact**: `temp_review_phase2/phase2313/output/task2_adamw_full_state_rollback.csv`

## 1. Recursive Full-State Assertion Design
To close Phase 2.3.12's incomplete assertion (which only checked `A`'s `step==2` on committed modules), Phase 2.3.13 uses `recursive_state_equal(a, b)` comparing tensor dtype/shape/device/bit-exact values (`torch.equal`), dict key sets, sequences, and scalars across **every parameter (`A` AND `B`)** and **every optimizer state key** (`exp_avg`, `exp_avg_sq`, `step`, and `max_exp_avg_sq` when `amsgrad=True`):
- **Failing modules**: Both `A` and `B` parameters AND all keys in `opt.state[A]` and `opt.state[B]` must match pre-step snapshots bit-for-bit.
- **Committed modules**: Captured an exact post-`opt.step()` snapshot *before* selective rollback; verified both `A` and `B` parameters AND all keys in `opt.state[A]` and `opt.state[B]` remain bit-exact equal to their post-step values (and strictly different from pre-step snapshots).
- **Gradients**: Verified `m["A"].grad is None and m["B"].grad is None` across all 4 modules after `opt.zero_grad(set_to_none=True)`.

## 2. Complete 12-Case Verification Matrix (`amsgrad=False` & `amsgrad=True`, 12/12 PASS)

| `amsgrad` | Scenario | State Keys Verified (Both `A` & `B`) | Failed / Committed | Fail `A,B` Exact | Fail `opt[A,B]` All Keys Exact | Commit `A,B` Retained | Commit `opt[A,B]` All Keys Retained | `.grad` Cleared | Verdict |
|---|---|---|---:|---|---|---|---|---|---|
| `False` | `01_first_module_fails` | `exp_avg, exp_avg_sq, step` | `1 / 3` | `True` | `True` | `True` | `True` | `True` | **PASS** |
| `False` | `02_middle_module_fails` | `exp_avg, exp_avg_sq, step` | `1 / 3` | `True` | `True` | `True` | `True` | `True` | **PASS** |
| `False` | `03_last_module_fails` | `exp_avg, exp_avg_sq, step` | `1 / 3` | `True` | `True` | `True` | `True` | `True` | **PASS** |
| `False` | `04_multi_consecutive_fail` | `exp_avg, exp_avg_sq, step` | `2 / 2` | `True` | `True` | `True` | `True` | `True` | **PASS** |
| `False` | `05_m5_qp_fail` | `exp_avg, exp_avg_sq, step` | `1 / 3` | `True` | `True` | `True` | `True` | `True` | **PASS** |
| `False` | `06_postcheck_fail` | `exp_avg, exp_avg_sq, step` | `1 / 3` | `True` | `True` | `True` | `True` | `True` | **PASS** |
| `True` | `01_first_module_fails` | `exp_avg, exp_avg_sq, max_exp_avg_sq, step` | `1 / 3` | `True` | `True` | `True` | `True` | `True` | **PASS** |
| `True` | `02_middle_module_fails` | `exp_avg, exp_avg_sq, max_exp_avg_sq, step` | `1 / 3` | `True` | `True` | `True` | `True` | `True` | **PASS** |
| `True` | `03_last_module_fails` | `exp_avg, exp_avg_sq, max_exp_avg_sq, step` | `1 / 3` | `True` | `True` | `True` | `True` | `True` | **PASS** |
| `True` | `04_multi_consecutive_fail` | `exp_avg, exp_avg_sq, max_exp_avg_sq, step` | `2 / 2` | `True` | `True` | `True` | `True` | `True` | **PASS** |
| `True` | `05_m5_qp_fail` | `exp_avg, exp_avg_sq, max_exp_avg_sq, step` | `1 / 3` | `True` | `True` | `True` | `True` | `True` | **PASS** |
| `True` | `06_postcheck_fail` | `exp_avg, exp_avg_sq, max_exp_avg_sq, step` | `1 / 3` | `True` | `True` | `True` | `True` | `True` | **PASS** |

## 3. Verdict
**PASS (CPU PyTorch)** — Selective per-parameter `opt.state[param]` rollback under a single shared `AdamW` optimizer is recursively verified across all 6 failure scenarios for both `amsgrad=False` and `amsgrad=True` with `0` cross-module state corruption. (Real CUDA AMP / `GradScaler` interaction remains `UNVERIFIED`.)
