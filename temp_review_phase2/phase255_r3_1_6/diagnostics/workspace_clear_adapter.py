"""Atomic Fail-Closed cuBLAS workspace clear adapter (Phase 2.5.5-R3.1.2).

Key R3.1.2 fixes:
- Uses `revoke_token_if_active(token, ...)` so an unauthorized caller cannot sabotage another thread's boundary.
- Uses `boundary_manager.transition_state_or_raise(CRITICAL_SECTION, CLEARING, ...)` and
  `boundary_manager.assert_state_is(CLEARING, ...)` strictly before invoking `clear_fn()`.
  Any transition failure or ABORTED/UNKNOWN state refuses with `clear_api_call_count == 0`.
- Distinguishes `clear_api_invoked` (`executed`) vs `clear_api_succeeded` (`succeeded`) cleanly
  (resolving the R3.1.1 FI-15 reporting discrepancy).
- Preserves the original `8.0 MiB` acceptance threshold unchanged.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import gc
import threading
import time
from typing import Any, Callable, Dict, Optional

from .cleanup_state_machine import CleanupState, InvalidStateTransitionError
from .stream_registry import ManagedStreamRegistry
from .worker_registry import ManagedWorkerRegistry, WorkerExitState
from .workspace_clear_authorization import (
    CriticalSectionRefusedError,
    TransactionCoordinator,
    WorkspaceClearBoundaryManager,
)

MIB = 1024.0 * 1024.0
ORIGINAL_ACCEPTANCE_THRESHOLD_MIB = 8.0


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


@dataclass
class CudaRuntimeBackend:
    cuda_available: Callable[[], bool]
    get_clear_api: Callable[[], Optional[Callable[[], None]]]
    is_current_stream_capturing: Optional[Callable[[], Any]]
    synchronize_device: Callable[[Any], None]
    check_cuda_health: Optional[Callable[[Any], Dict[str, Any]]]
    get_allocator_stats: Callable[[Any], Dict[str, int]]
    empty_cache: Callable[[], None]
    torch_version: str = "2.11.0+cpu"
    torch_cuda_version: str = "None"


def inspect_cublas_workspace_clear_capability(backend: CudaRuntimeBackend) -> Dict[str, Any]:
    api_exists = False
    api_callable = False
    inspect_error: Optional[str] = None
    try:
        fn = backend.get_clear_api()
        api_exists = fn is not None
        api_callable = callable(fn) if fn is not None else False
    except BaseException as exc:
        inspect_error = f"{type(exc).__name__}: {exc}"
    return {
        "torch_version": backend.torch_version,
        "torch_cuda_version": backend.torch_cuda_version,
        "cuda_available": bool(backend.cuda_available()),
        "api_name": "torch._C._cuda_clearCublasWorkspaces",
        "api_exists": api_exists,
        "api_callable": api_callable,
        "is_private_internal_api": True,
        "inspect_error": inspect_error,
    }


def safe_clear_cublas_workspaces_v3(
    *,
    boundary_manager: WorkspaceClearBoundaryManager,
    token: Any,
    device_str: str = "cuda:0",
    backend: CudaRuntimeBackend,
    run_empty_cache: bool = False,
    pre_critical_section_hook: Optional[Callable[[], None]] = None,
    inside_critical_section_hook: Optional[Callable[[], None]] = None,
    lock_timeout: Optional[float] = None,
) -> Dict[str, Any]:
    """Atomic Fail-Closed workspace clear executing inside `cleanup_critical_section`."""
    t0_utc = utc_now()
    step_audit: Dict[str, Any] = {}

    def _refuse(status: str, failed_step: str, reason: str, capability: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        sm_state = "UNKNOWN"
        if isinstance(boundary_manager, WorkspaceClearBoundaryManager):
            st = boundary_manager.state_machine.state
            sm_state = st.value if isinstance(st, CleanupState) else f"UNKNOWN({st!r})"
        return {
            "timestamp_utc": t0_utc,
            "executed": False,
            "clear_api_invoked": False,
            "succeeded": False,
            "real_workspace_released": False,
            "status": status,
            "failed_step": failed_step,
            "reason": reason,
            "capability": capability,
            "step_audit": step_audit,
            "state_machine_final": sm_state,
            "workspace_clear_result": None,
            "empty_cache_result": None,
            "error": reason,
        }

    # Step 1: API capability
    cap = inspect_cublas_workspace_clear_capability(backend)
    step_audit["step1_api_capability"] = cap
    if not (cap["api_exists"] and cap["api_callable"]) or cap["inspect_error"] is not None:
        if isinstance(boundary_manager, WorkspaceClearBoundaryManager):
            try:
                boundary_manager.revoke_token_if_active(token, "clear_api_unavailable", lock_timeout=lock_timeout)
            except BaseException:
                pass
        return _refuse(
            "BLOCKED_CUBLAS_WORKSPACE_CLEAR_API_UNAVAILABLE",
            "step1_api_capability",
            cap["inspect_error"] or f"{cap['api_name']} unavailable or not callable",
            cap,
        )

    if not isinstance(boundary_manager, WorkspaceClearBoundaryManager):
        return _refuse("REFUSED_INVALID_BOUNDARY_MANAGER", "step2_authorization", "missing_boundary_manager", cap)

    # Pre-critical-section hook (e.g. deterministic revocation before CS entry)
    if pre_critical_section_hook is not None:
        try:
            pre_critical_section_hook()
        except BaseException as exc:
            try:
                boundary_manager.revoke_token_if_active(
                    token, f"pre_critical_section_hook_exception:{type(exc).__name__}", lock_timeout=lock_timeout
                )
            except BaseException:
                pass
            return _refuse("REFUSED_PRE_HOOK_EXCEPTION", "pre_critical_section_hook", f"{type(exc).__name__}: {exc}", cap)

    # Step 2..11: Atomic cleanup critical section holding Level 1 `_coord_lock` continuously
    try:
        with boundary_manager.cleanup_critical_section(
            token,
            device_str,
            current_stream_probe_fn=backend.is_current_stream_capturing,
            lock_timeout=lock_timeout,
        ) as cs_audit:
            step_audit["critical_section_audit"] = cs_audit

            # CUDA health check inside critical section (fail-closed)
            if backend.check_cuda_health is None or not callable(backend.check_cuda_health):
                boundary_manager.abort_active_state("health_check_unavailable")
                return _refuse("REFUSED_CUDA_HEALTH_UNKNOWN", "cuda_health_check", "health_check_unavailable", cap)
            try:
                health = backend.check_cuda_health(device_str)
            except BaseException as exc:
                boundary_manager.abort_active_state(f"health_exc:{exc}")
                return _refuse("REFUSED_CUDA_UNHEALTHY", "cuda_health_check", f"{type(exc).__name__}: {exc}", cap)
            step_audit["cuda_health"] = health
            if not isinstance(health, dict) or health.get("healthy") is not True:
                boundary_manager.abort_active_state("cuda_unhealthy")
                return _refuse(
                    "REFUSED_CUDA_UNHEALTHY",
                    "cuda_health_check",
                    str(health.get("reason") if isinstance(health, dict) else "invalid_health_result"),
                    cap,
                )

            try:
                backend.synchronize_device(device_str)
            except BaseException as exc:
                boundary_manager.abort_active_state(f"sync_failed:{exc}")
                return _refuse("REFUSED_CUDA_SYNC_FAILED", "device_sync", f"{type(exc).__name__}: {exc}", cap)

            ms_sync = boundary_manager.stream_registry.synchronize_managed_streams(device_str=device_str)
            step_audit["managed_streams_sync"] = ms_sync
            if not ms_sync["ok"]:
                boundary_manager.abort_active_state(f"managed_stream_sync_failed:{ms_sync['error']}")
                return _refuse("REFUSED_MANAGED_STREAM_SYNC_FAILED", "managed_streams_sync", str(ms_sync["error"]), cap)

            # Optional deterministic hook INSIDE critical section (while `_coord_lock` is held)
            if inside_critical_section_hook is not None:
                inside_critical_section_hook()

            # R3.1.2 CRITICAL GUARD: Strictly verify CRITICAL_SECTION -> CLEARING before calling clear_fn()!
            try:
                new_state = boundary_manager.transition_state_or_raise(
                    CleanupState.CRITICAL_SECTION,
                    CleanupState.CLEARING,
                    "invoke_clear_api",
                )
                if new_state != CleanupState.CLEARING:
                    raise InvalidStateTransitionError(
                        f"Unexpected transition return value: {new_state!r}",
                        current_state=str(new_state),
                        expected_from=CleanupState.CRITICAL_SECTION.value,
                        target=CleanupState.CLEARING.value,
                    )
                boundary_manager.assert_state_is(CleanupState.CLEARING, "pre_clear_api_guard")
            except InvalidStateTransitionError as exc:
                return _refuse("REFUSED_INVALID_STATE_TRANSITION", "state_transition_to_clearing", str(exc), cap)

            stats_before = backend.get_allocator_stats(device_str)
            clear_fn = backend.get_clear_api()
            if clear_fn is None or not callable(clear_fn):
                boundary_manager.abort_active_state("clear_fn_disappeared_before_call")
                return _refuse("BLOCKED_CUBLAS_WORKSPACE_CLEAR_API_UNAVAILABLE", "pre_clear_api_fetch", "clear_fn_unavailable", cap)

            t_clr0 = time.perf_counter()
            clear_exc = None
            try:
                clear_fn()
            except BaseException as exc:
                clear_exc = f"{type(exc).__name__}: {exc}"
            clear_call_ms = round((time.perf_counter() - t_clr0) * 1000.0, 4)

            if clear_exc is not None:
                boundary_manager.abort_active_state(f"clear_api_failed:{clear_exc}")
                return {
                    "timestamp_utc": t0_utc,
                    "executed": True,
                    "clear_api_invoked": True,
                    "succeeded": False,
                    "real_workspace_released": False,
                    "status": "FAIL_WORKSPACE_CLEAR",
                    "failed_step": "workspace_clear_api",
                    "reason": clear_exc,
                    "capability": cap,
                    "step_audit": step_audit,
                    "state_machine_final": CleanupState.ABORTED.value,
                    "workspace_clear_result": {
                        "executed": True,
                        "clear_api_invoked": True,
                        "succeeded": False,
                        "clear_call_ms": clear_call_ms,
                        "stats_before_clear": stats_before,
                        "error": clear_exc,
                    },
                    "empty_cache_result": None,
                    "error": clear_exc,
                }

            stats_after_clear = backend.get_allocator_stats(device_str)
            freed_by_clear = int(stats_before["allocated_bytes"]) - int(stats_after_clear["allocated_bytes"])
            real_released = freed_by_clear > 0
            ws_result = {
                "executed": True,
                "clear_api_invoked": True,
                "succeeded": True,
                "clear_call_ms": clear_call_ms,
                "stats_before_clear": stats_before,
                "stats_after_clear_before_empty_cache": stats_after_clear,
                "allocated_freed_by_workspace_clear_bytes": freed_by_clear,
                "allocated_freed_by_workspace_clear_mib": round(freed_by_clear / MIB, 6),
                "was_noop": freed_by_clear == 0,
                "real_workspace_released": real_released,
                "error": None,
            }

            ec_result = None
            if run_empty_cache:
                t_ec0 = time.perf_counter()
                gc_collected = gc.collect()
                ec_exc = None
                try:
                    backend.empty_cache()
                    backend.synchronize_device(device_str)
                except BaseException as exc:
                    ec_exc = f"{type(exc).__name__}: {exc}"
                ec_ms = round((time.perf_counter() - t_ec0) * 1000.0, 4)
                stats_after_ec = backend.get_allocator_stats(device_str)
                res_freed = int(stats_after_clear["reserved_bytes"]) - int(stats_after_ec["reserved_bytes"])
                ec_result = {
                    "executed": True,
                    "succeeded": ec_exc is None,
                    "empty_cache_ms": ec_ms,
                    "gc_collected": gc_collected,
                    "stats_after_empty_cache": stats_after_ec,
                    "reserved_freed_by_empty_cache_bytes": res_freed,
                    "reserved_freed_by_empty_cache_mib": round(res_freed / MIB, 6),
                    "error": ec_exc,
                }
                if ec_exc is not None:
                    boundary_manager.abort_active_state(f"empty_cache_failed:{ec_exc}")
                    return {
                        "timestamp_utc": t0_utc,
                        "executed": True,
                        "clear_api_invoked": True,
                        "succeeded": False,
                        "real_workspace_released": real_released,
                        "status": "FAIL_EMPTY_CACHE_AFTER_CLEAR",
                        "failed_step": "empty_cache",
                        "reason": ec_exc,
                        "capability": cap,
                        "step_audit": step_audit,
                        "state_machine_final": CleanupState.ABORTED.value,
                        "workspace_clear_result": ws_result,
                        "empty_cache_result": ec_result,
                        "error": ec_exc,
                    }

            try:
                boundary_manager.transition_state_or_raise(CleanupState.CLEARING, CleanupState.COMPLETED, "clear_completed")
            except InvalidStateTransitionError as exc:
                return {
                    "timestamp_utc": t0_utc,
                    "executed": True,
                    "clear_api_invoked": True,
                    "succeeded": False,
                    "real_workspace_released": real_released,
                    "status": "FAIL_POST_CLEAR_STATE_TRANSITION",
                    "failed_step": "state_transition_to_completed",
                    "reason": str(exc),
                    "capability": cap,
                    "step_audit": step_audit,
                    "state_machine_final": CleanupState.ABORTED.value,
                    "workspace_clear_result": ws_result,
                    "empty_cache_result": ec_result,
                    "error": str(exc),
                }

            return {
                "timestamp_utc": t0_utc,
                "executed": True,
                "clear_api_invoked": True,
                "succeeded": True,
                "real_workspace_released": real_released,
                "status": "PASS_WORKSPACE_CLEARED" if real_released else "PASS_NOOP_ALREADY_EMPTY",
                "failed_step": None,
                "reason": None,
                "capability": cap,
                "step_audit": step_audit,
                "state_machine_final": CleanupState.COMPLETED.value,
                "workspace_clear_result": ws_result,
                "empty_cache_result": ec_result,
                "error": None,
            }
    except CriticalSectionRefusedError as exc:
        step_audit["critical_section_refusal"] = exc.audit
        return _refuse(exc.status, "cleanup_critical_section", exc.reason, cap)
    except BaseException as exc:
        return _refuse("REFUSED_CRITICAL_SECTION_EXCEPTION", "cleanup_critical_section", f"{type(exc).__name__}: {exc}", cap)


def run_guarded_worker_and_clear_v3(
    *,
    boundary_manager: WorkspaceClearBoundaryManager,
    worker_target: Callable[[], Any],
    join_timeout: float = 60.0,
    device_str: str = "cuda:0",
    backend: CudaRuntimeBackend,
    join_fn_override: Optional[Callable[[Any, float], None]] = None,
    run_empty_cache: bool = True,
) -> Dict[str, Any]:
    wid, _ = boundary_manager.worker_registry.start_managed_worker(worker_target, name="r3_1_2_guarded_worker")
    join_res = boundary_manager.worker_registry.join_worker(wid, timeout=join_timeout, join_fn_override=join_fn_override)

    if join_res.exit_state != WorkerExitState.JOINED_SUCCESSFULLY:
        return {
            "worker_id": wid,
            "worker_join_result": {
                "exit_state": join_res.exit_state.value,
                "status_code": join_res.status_code,
                "is_alive": join_res.is_alive,
                "worker_exception_type": join_res.worker_exception_type,
                "worker_exception_summary": join_res.worker_exception_summary,
                "may_have_unfinished_cuda_ops": join_res.may_have_unfinished_cuda_ops,
                "join_error": join_res.join_error,
            },
            "clear_attempted": False,
            "auth_info": None,
            "clear_result": None,
            "status": f"BLOCKED_{join_res.status_code}",
            "passed": False,
        }

    token, auth_info = boundary_manager.acquire_authorization(device_str=device_str)
    if token is None:
        return {
            "worker_id": wid,
            "worker_join_result": {"exit_state": join_res.exit_state.value, "status_code": join_res.status_code},
            "clear_attempted": False,
            "auth_info": auth_info,
            "clear_result": None,
            "status": "BLOCKED_AUTHORIZATION_REFUSED",
            "passed": False,
        }

    clear_res = safe_clear_cublas_workspaces_v3(
        boundary_manager=boundary_manager,
        token=token,
        device_str=device_str,
        backend=backend,
        run_empty_cache=run_empty_cache,
    )
    return {
        "worker_id": wid,
        "worker_join_result": {"exit_state": join_res.exit_state.value, "status_code": join_res.status_code},
        "clear_attempted": True,
        "auth_info": auth_info,
        "clear_result": clear_res,
        "status": clear_res["status"],
        "passed": bool(clear_res["succeeded"]),
    }


def evaluate_original_8mib_acceptance(
    final_allocated_bytes: int,
    cold_start_baseline_allocated_bytes: int,
    *,
    live_gpu_tensors: int = 0,
    orphan_cuda_storages: int = 0,
    weakref_all_released: bool = True,
    health_probe_ok: bool = True,
    unexplained_active_bytes: int = 0,
    workspace_clear_succeeded: bool = True,
) -> Dict[str, Any]:
    delta_bytes = int(final_allocated_bytes) - int(cold_start_baseline_allocated_bytes)
    delta_mib = delta_bytes / MIB
    passed = (
        delta_mib <= ORIGINAL_ACCEPTANCE_THRESHOLD_MIB
        and live_gpu_tensors == 0
        and orphan_cuda_storages == 0
        and bool(weakref_all_released)
        and bool(health_probe_ok)
        and unexplained_active_bytes == 0
        and bool(workspace_clear_succeeded)
    )
    return {
        "threshold_mib": ORIGINAL_ACCEPTANCE_THRESHOLD_MIB,
        "delta_bytes": delta_bytes,
        "delta_mib": round(delta_mib, 6),
        "passed": passed,
    }


class FakeCudaHarnessV3:
    """CPU-only deterministic CUDA runtime harness for R3.1.2 tests & concurrency stress."""

    def __init__(self, *, initial_allocated: int = 18743296, initial_reserved: int = 44040192) -> None:
        self.allocated = initial_allocated
        self.reserved = initial_reserved
        self.clear_api_call_count = 0
        self.clear_api_succeeded_count = 0
        self.empty_cache_call_count = 0
        self.sync_call_count = 0
        self.api_present = True
        self.api_callable = True
        self.api_exception: Any = None
        self.sync_exception: Any = None
        self.graph_capture_probe: Any = lambda: False
        self.health_probe: Any = lambda dev: {"healthy": True, "state": "HEALTHY", "reason": None}
        self.clear_sleep_sec = 0.0
        self.on_clear_enter: Optional[Callable[[], None]] = None
        self._lock = threading.Lock()
        self.active_clear_concurrency = 0
        self.max_observed_clear_concurrency = 0

    def _clear_impl(self) -> None:
        with self._lock:
            self.clear_api_call_count += 1
            self.active_clear_concurrency += 1
            if self.active_clear_concurrency > self.max_observed_clear_concurrency:
                self.max_observed_clear_concurrency = self.active_clear_concurrency
        try:
            if self.on_clear_enter is not None:
                self.on_clear_enter()
            if self.clear_sleep_sec > 0:
                time.sleep(self.clear_sleep_sec)
            if self.api_exception is not None:
                raise self.api_exception
            self.allocated = 0
            with self._lock:
                self.clear_api_succeeded_count += 1
        finally:
            with self._lock:
                self.active_clear_concurrency -= 1

    def _sync_impl(self, dev: Any) -> None:
        self.sync_call_count += 1
        if self.sync_exception is not None:
            raise self.sync_exception

    def _empty_cache_impl(self) -> None:
        self.empty_cache_call_count += 1
        self.reserved = self.allocated

    def build_backend(self) -> CudaRuntimeBackend:
        def _get_api():
            if not self.api_present:
                return None
            if not self.api_callable:
                return "not_a_callable"
            return self._clear_impl

        return CudaRuntimeBackend(
            cuda_available=lambda: True,
            get_clear_api=_get_api,
            is_current_stream_capturing=self.graph_capture_probe,
            synchronize_device=self._sync_impl,
            check_cuda_health=self.health_probe,
            get_allocator_stats=lambda dev: {"allocated_bytes": self.allocated, "reserved_bytes": self.reserved},
            empty_cache=self._empty_cache_impl,
            torch_version="2.11.0+cpu-fake",
            torch_cuda_version="13.0-fake",
        )


def make_v3_env(
    *,
    initial_allocated: int = 18743296,
    initial_reserved: int = 44040192,
    unmanaged_external_streams_possible: bool = False,
    lock_timeout_seconds: float = 5.0,
) -> Dict[str, Any]:
    wr = ManagedWorkerRegistry()
    sr = ManagedStreamRegistry(unmanaged_external_streams_possible=unmanaged_external_streams_possible)
    tx = TransactionCoordinator()
    bm = WorkspaceClearBoundaryManager(wr, sr, tx, lock_timeout_seconds=lock_timeout_seconds)
    h = FakeCudaHarnessV3(initial_allocated=initial_allocated, initial_reserved=initial_reserved)
    return {
        "worker_registry": wr,
        "stream_registry": sr,
        "tx_coordinator": tx,
        "boundary_manager": bm,
        "harness": h,
        "backend": h.build_backend(),
    }
