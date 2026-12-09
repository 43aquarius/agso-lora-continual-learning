# Phase 2.5.5-R3.1.1 Implementation Design: Atomic Workspace Cleanup Boundary & Concurrency Hardening

## 1. Design Objectives

Phase 2.5.5-R3.1.1 hardens the CPU-side workspace cleanup safety-gate prototype against four concurrency and atomicity defects identified during independent re-audit of Phase 2.5.5-R3.1 (`R3_1_REAUDIT.md`):

1. **Defect A (Stream Registry Isolation & Permissive Default)**: Integrate `ManagedStreamRegistry` into boundary admission blocking and epoch invalidation, and flip the default to conservative `unmanaged_external_streams_possible=True`.
2. **Defect B (Validation-to-Clear TOCTOU Race)**: Replace the unlocked gap between `validate_token()` and `clear_fn()` with an atomic `cleanup_critical_section(...)` context manager that holds Level 1 `_coord_lock` continuously through final validation, quiescing, and `clear_fn()` execution.
3. **Defect C (Errored Worker Misclassification)**: Introduce an explicit 5-state `WorkerExitState` enum (`JOINED_SUCCESSFULLY`, `JOINED_WITH_EXCEPTION`, `ALIVE`, `JOIN_FAILED`, `UNKNOWN`) so that any worker that exits with an unhandled exception, missing exception metadata, or improper unregistration sets `all_workers_safe=False` and blocks clearing (`clear_api_call_count == 0`).
4. **Defect D (AB-BA Lock Order Inversion / Deadlock)**: Eliminate all callbacks executed under registry locks and enforce a strict global total lock order (`Level 1: BoundaryManager._coord_lock` -> `Level 2: tx / worker / stream / state_machine`) via runtime-checked `OrderedRLock` with explicit acquisition timeouts.

## 2. Module Architecture (`temp_review_phase2/phase255_r3_1_1/diagnostics/`)

- `cleanup_state_machine.py`:
  - `OrderedRLock(level, name)`: Thread-local lock-level stack that raises `LockOrderViolationError` on any attempt to acquire a lock at level `<=` the maximum currently held level (excluding same-lock reentrancy), and raises `LockAcquisitionTimeoutError` if acquisition exceeds `timeout`.
  - `CleanupState`: Explicit enum `IDLE`, `ACQUIRING`, `VALIDATING`, `QUIESCING`, `CRITICAL_SECTION`, `CLEARING`, `COMPLETED`, `ABORTED`.
  - `CleanupStateMachine`: Executable transition table where any illegal transition or unrecognized state object transitions fail-closed to `ABORTED`.
- `worker_registry.py`:
  - `WorkerExitState`: Explicit 5-state worker exit classification.
  - `ManagedWorkerRegistry`: Binds to `BoundaryManager` via `bind_coordinator(...)`; all mutating calls (`start_managed_worker`, worker exit completion, `join_worker`) coordinate through `BoundaryManager.run_coordinated_mutation(...)` so Level 1 `_coord_lock` is acquired *before* Level 2b `worker_registry._lock`. Zero callbacks are invoked while holding `_lock`.
  - `inspect_state()` sets `all_workers_safe=True` **only** when `state_trusted=True` and every registered worker has `exit_state == WorkerExitState.JOINED_SUCCESSFULLY`.
- `stream_registry.py`:
  - `ManagedStreamRegistry(unmanaged_external_streams_possible=True)`: Conservative default rejects authorization until the caller explicitly proves and certifies that no unmanaged external streams can exist.
  - Full lifecycle (`register_stream`, `replace_stream`, `unregister_stream`, `update_stream_capture_probe`, `set_unmanaged_external_streams_possible`) routes through `run_coordinated_mutation(...)` (Level 1 -> Level 2c), raises `StreamAdmissionError` during an active cleanup boundary, increments `version`, and advances boundary `epoch`.
  - `inspect_all_streams_graph_capture(...)` evaluates both the current stream probe and every registered stream probe fail-closed (`UNKNOWN` or `CAPTURING` or unavailable/untrusted registry all refuse clearing).
- `workspace_clear_authorization.py`:
  - `TransactionCoordinator`: Routes `begin_transaction()` and `end_transaction()` through `run_coordinated_mutation(...)` (Level 1 -> Level 2a) with zero callbacks under lock; raises `TransactionAdmissionError` during an active boundary.
  - `WorkspaceClearToken`: Immutable, single-use, coordinator-nonce-bound token tied to `(epoch, tx_version, worker_version, stream_version, device_str, ttl_seconds)`.
  - `WorkspaceClearBoundaryManager`:
    - `acquire_authorization(...)`: Acquires `_coord_lock`, drives `IDLE -> ACQUIRING -> VALIDATING`, checks all three registries (`tx`, `worker`, `stream`), blocks all three admission gates, and issues a bound `WorkspaceClearToken`. On any unsafe/unknown condition, transitions to `ABORTED -> IDLE` and releases all gates.
    - `cleanup_critical_section(token, device_str, current_stream_probe_fn=..., lock_timeout=...)`: Acquires `_coord_lock` and **holds it continuously** across final token/epoch/version validation, `VALIDATING -> QUIESCING -> CRITICAL_SECTION -> CLEARING`, stream/worker/tx re-checks, and `clear_fn()` execution. Releases `_coord_lock` and unblocks admission gates only in `finally` after transitioning to `COMPLETED -> IDLE` (or `ABORTED -> IDLE` on error).
- `workspace_clear_adapter.py`:
  - `safe_clear_cublas_workspaces_v3(...)`: Enforces capability check, enters `cleanup_critical_section(...)`, executes `clear_fn()` strictly inside the critical section, and separates `clear_cublas_workspaces()` from `empty_cache()`.
  - `run_guarded_worker_and_clear_v3(...)`: End-to-end helper that spawns a managed worker, joins with explicit timeout, and only attempts cleanup if the worker exited cleanly (`JOINED_SUCCESSFULLY`).
  - `evaluate_original_8mib_acceptance(...)`: Preserves the original `8.0 MiB` acceptance threshold unchanged.

## 3. State Machine & Token/Epoch Lifecycle

```text
IDLE -> ACQUIRING -> VALIDATING -> QUIESCING -> CRITICAL_SECTION -> CLEARING -> COMPLETED -> IDLE
Any unsafe, unknown, timeout, or exception path -> ABORTED -> IDLE (all admission gates unblocked, locks released)
```

- **Token Lifecycle**: Created in `acquire_authorization()` -> validated & consumed atomically inside `cleanup_critical_section()` -> recorded in `_consumed_tokens` (cannot be replayed) or `_revoked_tokens` (cannot be used after revocation).
- **Epoch Lifecycle**: Strictly monotonic integer incremented under `_coord_lock` on every coordinated transaction, worker, or stream mutation. Any epoch mismatch immediately invalidates the active token.
- **Reentrancy & Duplicate Clear Prevention**: Reentrant `cleanup_critical_section()` calls observe the token/state already in `CRITICAL_SECTION`/`CLEARING` or already consumed, immediately refusing without invoking `clear_fn()` (`clear_api_call_count == 1` max per authorization).
- **Post-Failure Recovery**: If `clear_fn()` or a hook raises an exception, `finally` revokes/consumes the token, transitions `ABORTED -> IDLE`, unblocks all admission gates, and releases `_coord_lock`, allowing a clean fresh authorization on subsequent cycles.
