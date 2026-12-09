# Phase 2.5.5-R3.1.1 Test Matrix

## 1. Test Category Summary

| Category | Test File(s) / Runner | Total | Passed | Failed | Status | Raw Log |
|---|---|---:|---:|---:|---|---|
| R3.1 Regression (Full) | `phase255_r3/tests/test_workspace_clear_cpu.py` (9), `phase255_r3_1/tests/test_*.py` (44), `phase255_r3_1/diagnostics/fault_injection_tests.py` (12 FI + 3 Mut), `tests/test_r31_regression.py` (4) | 72 | 72 | 0 | PASS | `logs/r31_original_regression.log`, `logs/test_execution.log` |
| Stream Concurrency (Defect A) | `tests/test_stream_registry_boundary.py` (5), `tests/test_stream_epoch_invalidation.py` (4) | 9 | 9 | 0 | PASS | `logs/test_execution.log` |
| TOCTOU & Atomic Critical Section (Defect B) | `tests/test_cleanup_atomic_critical_section.py` (5), `tests/test_cleanup_toctou_race.py` (3) | 8 | 8 | 0 | PASS | `logs/test_execution.log` |
| Worker Exception & Consistency (Defect C) | `tests/test_worker_exception_blocks_clear.py` (4), `tests/test_worker_registry_consistency.py` (5) | 9 | 9 | 0 | PASS | `logs/test_execution.log` |
| Deadlock & Lock Order (Defect D) | `tests/test_lock_order_invariants.py` (3), `tests/test_deadlock_worker_start.py` (1), `tests/test_deadlock_transaction_start.py` (1), `tests/test_deadlock_stream_registration.py` (1), `tests/test_concurrent_state_mutation.py` (1) | 7 | 7 | 0 | PASS | `logs/deadlock_tests.log`, `logs/test_execution.log` |
| Unified Cleanup State Machine | `tests/test_cleanup_state_machine.py` (4) | 4 | 4 | 0 | PASS | `logs/test_execution.log` |
| Fault Injection (18 Scenarios) | `tests/run_fault_injections.py` | 18 | 18 | 0 | PASS | `logs/fault_injection.log` |
| Concurrency Stress (1000 Iterations) | `tests/run_concurrency_stress.py` | 1000 iters | 1000 iters | 0 | PASS | `logs/concurrency_stress.log` |

## 2. Before-vs-After Differential Proofs (Section 9)

| Defect | Differential Test | Old R3.1 Observed Behavior | New R3.1.1 Observed Behavior |
|---|---|---|---|
| **A: Stream Registration Race** | `test_stream_registry_boundary.py::test_differential_before_r31_vs_after_r311_stream_race` | Default `unmanaged_external_streams_possible=False`; registering new stream after boundary succeeds and `validate_token()` remains `valid=True`. | Default `unmanaged_external_streams_possible=True`; registering stream during active boundary raises `StreamAdmissionError`; bypassed mutation advances epoch and invalidates token. |
| **B: Validation-to-Clear TOCTOU** | `test_cleanup_toctou_race.py::test_differential_before_r31_has_toctou_window_after_r311_blocks_it` | `validate_token()` releases `_lock` before `clear_fn()`; concurrent thread revokes boundary mid-flight while `clear_fn()` executes. | `cleanup_critical_section()` holds Level 1 `_coord_lock` continuously through `clear_fn()`; concurrent revocation times out and cannot penetrate the critical section. |
| **C: Errored Worker Misclassification** | `test_worker_exception_blocks_clear.py::test_differential_before_r31_vs_after_r311_errored_worker` | Worker exits with `RuntimeError` and joins -> R3.1 sets `all_joined=True`, authorizes cleanup, and calls `clear_fn()` (`clear_api_call_count == 1`). | Worker classified `WorkerExitState.JOINED_WITH_EXCEPTION` -> `all_workers_safe=False`, authorization refused, `clear_api_call_count == 0`. |
| **D: Lock Order Inversion / Deadlock** | `test_lock_order_invariants.py::test_differential_r31_ab_ba_cycle_detected_vs_r311_no_cycle` | Deterministic AB-BA circular wait observed by both threads (`BoundaryManager._lock -> Worker._lock` vs `Worker._lock -> BoundaryManager._lock`). | Callbacks under locks removed; `OrderedRLock` enforces strict Level 1 -> Level 2 order; zero deadlocks across deterministic and 1000-iteration stress runs. |

## 3. 18 Fault-Injection Scenarios (Section 8)

| ID | Scenario | Expected | `clear_api_call_count` | Threads Exited | Locks Released | Final SM State | Status |
|---|---|---|---:|---|---|---|---|
| FI-01 | Stream 注册 API 异常 | Refuse clear | 0 | True | True | IDLE | PASS |
| FI-02 | Stream 注册表状态未知 | Refuse authorization | 0 | True | True | IDLE | PASS |
| FI-03 | 外部 Stream 可能存在 | Refuse authorization | 0 | True | True | IDLE | PASS |
| FI-04 | token 在最终检查前撤销 | Refuse clear | 0 | True | True | IDLE | PASS |
| FI-05 | token 在最终检查后尝试撤销 | Blocked by `_coord_lock`, atomic clear once | 1 | True | True | IDLE | PASS |
| FI-06 | 清理临界区中启动新线程 | Serialized strictly after `cs_exit` | 1 | True | True | IDLE | PASS |
| FI-07 | 清理临界区中启动新事务 | Serialized strictly after `cs_exit` | 1 | True | True | IDLE | PASS |
| FI-08 | 清理临界区中注册新 Stream | Serialized strictly after `cs_exit` | 1 | True | True | IDLE | PASS |
| FI-09 | Worker 线程异常 | `JOINED_WITH_EXCEPTION` refuses clear | 0 | True | True | IDLE | PASS |
| FI-10 | Worker 线程 join 超时 | `ALIVE` refuses clear | 0 | True | True | IDLE | PASS |
| FI-11 | Worker Registry 状态损坏 | Refuse authorization | 0 | True | True | IDLE | PASS |
| FI-12 | Transaction Coordinator 状态未知 | Refuse authorization | 0 | True | True | IDLE | PASS |
| FI-13 | 锁获取超时 | Fail-closed refusal | 0 | True | True | IDLE | PASS |
| FI-14 | 回调抛出异常 | Abort cleanly & release boundary | 0 | True | True | IDLE | PASS |
| FI-15 | 清理 API 抛出异常 | Catch error, reset to IDLE | 0 (failed) | True | True | IDLE | PASS |
| FI-16 | 两个清理请求同时执行 | Req2 refused, Req1 clears once | 1 | True | True | IDLE | PASS |
| FI-17 | 清理授权重复使用 | Replay refused, single clear | 1 | True | True | IDLE | PASS |
| FI-18 | 清理过程中尝试重入 | Reentrant call refused, single clear | 1 | True | True | IDLE | PASS |
