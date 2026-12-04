# Phase 2.3.18 — Rollback-Interruption Atomicity & Partial-Commit Semantics Audit Report

**Date**: 2026-12-04  
**Branch**: `review/phase-2-2-temp` (Parent SHA: `93e41a239479d97fdfa385b149b6dd3ea635cb57`)  
**Kaggle CPU Kernel**: `merivirrat/agso-lora-phase2318-rb-atomicity` (v2, `enable_gpu: false`, runtime `6.64s`)  
**Scope Clarification**: Standalone CPU transactional harness (`AtomicAuditM5Manager`, **NOT** production `train_loop4.py` integration)  
**Formal GPU Runs Executed**: **`0`**  
**Mandatory Pause Status**: **PAUSED — Awaiting ChatGPT Independent Review (No M1–M5 approval authority)**

## 1. Explicit 5-State Transaction State Machine
1. `CLEAN_PRE_STEP_ABORT`: Exception/interrupt occurred before `opt.step()`; 0 parameters mutated, `.grad` cleared, Step N+1 allowed.
2. `CLEAN_POST_STEP_ROLLBACK`: Exception/interrupt occurred after `opt.step()` with `committed_indices == []`; ALL modules rolled back bit-for-bit, `.grad` cleared, Step N+1 allowed.
3. `COMMITTED`: All modules passed M5 and committed cleanly; Step N+1 allowed.
4. `PARTIAL_COMMIT`: At least one module already committed (`committed_indices != []`) and at least one other module rolled back (via QP/postcheck failure, ordinary `RuntimeError` mid-M5, or mid-M5 interrupt). **Explicit Limitation**: Per-module isolated commits are **NOT globally atomic**; `PARTIAL_COMMIT` is never misreported as `CLEAN_POST_STEP_ROLLBACK` or `COMMITTED`.
5. `FATAL_ROLLBACK_FAILURE`: Any `Exception`, `KeyboardInterrupt`, or `SystemExit` interrupted or failed `restore_module()` / `restore_indices_best_effort()`. Permanently latches `corrupted_state = True`, records every unrecovered module & failed sub-stage (`RESTORE_B`, `RESTORE_A`, `RESTORE_OPT_B`, `RESTORE_OPT_A`, `RESTORE_PENDING_ABORTED`), clears LoRA `.grad` in `finally:` without resetting `corrupted_state`, propagates `KeyboardInterrupt`/`SystemExit` untouched (or raises `CriticalRollbackError` for `Exception`), and **blocks Step N+1** with `CorruptedTransactionStateError`.

## 2. Consolidated Verdict Summary (`PASS=6`, `FATAL=10`, `FAIL=0`, `NOT_RUN` for GPU/LLM)

| Task | Scope | Outcome |
|---|---|---|
| **Task 1**: `KeyboardInterrupt` during `restore_module()` (4 sub-stage/multi-mod points) | `T1_01`–`T1_04` | **4 `FATAL` (expected `FATAL_ROLLBACK_FAILURE`), 0 `FAIL`** — `corrupted_state=True` latched, exact sub-stage & pending modules recorded, `KeyboardInterrupt` propagated, LoRA `.grad` cleared, Step N+1 refused. |
| **Task 2**: `SystemExit` during global & local restore | `T2_01`–`T2_02` | **2 `FATAL`, 0 `FAIL`** — `SystemExit` propagated, `corrupted_modules=[1, 2, 3]` recorded (including unrecovered downstream modules), Step N+1 refused. |
| **Task 3**: Ordinary `RuntimeError` mid-M5 after mods 0, 1 commit | `T3_01`–`T3_02` | **2 `PASS`, 0 `FAIL`** — explicitly returned `tx_state = PARTIAL_COMMIT` (never masked as global rollback), recursive bit-exact verification of `A, B, step, exp_avg, exp_avg_sq, max_exp_avg_sq` on ALL 4 modules, Step N+1 advanced cleanly (`[3,3,2,2]` / `[3,3,3,2]`). |
| **Task 4**: Interrupt inside `restore_indices_best_effort()` itself | `T4_01`–`T4_03` | **3 `FATAL`, 0 `FAIL`** — impossible to exit incomplete best-effort restore with `corrupted_state == False`; all remaining pending modules marked corrupted and Step N+1 refused. |
| **Task 5**: Step N+1 state isolation across all 5 states | `T5_01`–`T5_05` | **4 `PASS` + 1 `FATAL`, 0 `FAIL`** — clean states & `PARTIAL_COMMIT` follow explicit Step N+1 policies; `FATAL_ROLLBACK_FAILURE` strictly refuses Step N+1. |
| **GPU / AMP / Production LLM (`M1–M5`, `F0–F6`, 36-run)** | — | **`NOT_RUN`** (`GPU runs = 0`, NOT counted as `PASS`). |

## 3. Complete 16-Scenario Audit Table (`phase2318_all_scenarios.csv`)

| Task | Case | `tx_state` | Exception Behavior | `corrupted_state` | `corrupted_modules` | `failed_stage` | `.grad` Cleared | Step N+1 | Verdict |
|---|---|---|---|---|---|---|---|---|---|
| `Task1` | `T1_01_kb_after_B_before_A` | `FATAL_ROLLBACK_FAILURE` | `KeyboardInterrupt` | `True` | `[0, 1, 2, 3]` | `RESTORE_A` | `True` | `REFUSED_CORRUPTED` | **`FATAL`** |
| `Task1` | `T1_02_kb_after_A_before_optB` | `FATAL_ROLLBACK_FAILURE` | `KeyboardInterrupt` | `True` | `[0, 1, 2, 3]` | `RESTORE_OPT_B` | `True` | `REFUSED_CORRUPTED` | **`FATAL`** |
| `Task1` | `T1_03_kb_after_optB_before_optA` | `FATAL_ROLLBACK_FAILURE` | `KeyboardInterrupt` | `True` | `[0, 1, 2, 3]` | `RESTORE_OPT_A` | `True` | `REFUSED_CORRUPTED` | **`FATAL`** |
| `Task1` | `T1_04_kb_multimod_mod0_ok_mod1_int` | `FATAL_ROLLBACK_FAILURE` | `KeyboardInterrupt` | `True` | `[1, 2, 3]` | `RESTORE_OPT_B` | `True` | `REFUSED_CORRUPTED` | **`FATAL`** |
| `Task2` | `T2_01_sysexit_post_opt_global_restore` | `FATAL_ROLLBACK_FAILURE` | `SystemExit` | `True` | `[1, 2, 3]` | `RESTORE_A` | `True` | `REFUSED_CORRUPTED` | **`FATAL`** |
| `Task2` | `T2_02_sysexit_m5_local_restore` | `FATAL_ROLLBACK_FAILURE` | `SystemExit` | `True` | `[1, 2, 3]` | `RESTORE_OPT_A` | `True` | `REFUSED_CORRUPTED` | **`FATAL`** |
| `Task3` | `T3_01_runtime_err_mod2_after_0_1_commit` | `PARTIAL_COMMIT` | `CAUGHT_RuntimeError(comm=[0,1],rb=[2,3])` | `False` | `[]` | `M5_MOD_2` | `True` | `ALLOWED_NEXT=[3,3,2,2]` | **`PASS`** |
| `Task3` | `T3_02_runtime_err_mod3_after_0_1_2_commit` | `PARTIAL_COMMIT` | `CAUGHT_RuntimeError(comm=[0,1,2],rb=[3])` | `False` | `[]` | `M5_MOD_3` | `True` | `ALLOWED_NEXT=[3,3,3,2]` | **`PASS`** |
| `Task4` | `T4_01_best_effort_int_first_mod` | `FATAL_ROLLBACK_FAILURE` | `KeyboardInterrupt` | `True` | `[0, 1, 2, 3]` | `BEST_EFFORT_LOOP` | `True` | `REFUSED_CORRUPTED` | **`FATAL`** |
| `Task4` | `T4_02_best_effort_mod0_ok_int_mod1` | `FATAL_ROLLBACK_FAILURE` | `KeyboardInterrupt` | `True` | `[1, 2, 3]` | `BEST_EFFORT_LOOP` | `True` | `REFUSED_CORRUPTED` | **`FATAL`** |
| `Task4` | `T4_03_best_effort_mod0_exc_then_int_mod1` | `FATAL_ROLLBACK_FAILURE` | `KeyboardInterrupt` | `True` | `[0, 1, 2, 3]` | `BEST_EFFORT_LOOP` | `True` | `REFUSED_CORRUPTED` | **`FATAL`** |
| `Task5` | `T5_01_CLEAN_PRE_STEP_ABORT` | `CLEAN_PRE_STEP_ABORT` | `NONE` | `False` | `[]` | `PRE_OPT` | `True` | `ALLOWED_[2,2,2,2]` | **`PASS`** |
| `Task5` | `T5_02_CLEAN_POST_STEP_ROLLBACK` | `CLEAN_POST_STEP_ROLLBACK` | `NONE` | `False` | `[]` | `POST_OPT_PRE_M5` | `True` | `ALLOWED_[2,2,2,2]` | **`PASS`** |
| `Task5` | `T5_03_COMMITTED` | `COMMITTED` | `NONE` | `False` | `[]` | `NONE` | `True` | `ALLOWED_[3,3,3,3]` | **`PASS`** |
| `Task5` | `T5_04_PARTIAL_COMMIT` | `PARTIAL_COMMIT` | `NONE` | `False` | `[]` | `M5_MOD_1_QP` | `True` | `ALLOWED_[3,2,3,3]` | **`PASS`** |
| `Task5` | `T5_05_FATAL_ROLLBACK_FAILURE` | `FATAL_ROLLBACK_FAILURE` | `CriticalRollbackError` | `True` | `[2]` | `RESTORE_OPT_A` | `True` | `REFUSED_CORRUPTED` | **`FATAL`** |

## 4. Protection Boundaries Confirmation
- `main` untouched (HEAD remains `58ffeba94d0aaae8f331a9e1c18ee2f022a5839f`).
- `train_loop4.py`, paper, formal registries, historical results, and Phase 2.3.1–2.3.17 files untouched.
- All new files strictly under `temp_review_phase2/phase2318/` on `review/phase-2-2-temp`.
- **Formal GPU runs = 0**; paused immediately awaiting ChatGPT independent review.
