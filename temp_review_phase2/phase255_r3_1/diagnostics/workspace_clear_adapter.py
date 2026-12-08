"""Hardened 11-step Fail-Closed CUDA workspace clear adapter (Phase 2.5.5-R3.1).

EXPERIMENTAL CANDIDATE ONLY (Phase 2.5.5-R3.1).
- NOT integrated into production training scripts (train_loop4.py).
- Does NOT modify M5 math, optimizer behavior, or the original 8.0 MiB threshold.
- Strictly separates `_cuda_clearCublasWorkspaces()` from `torch.cuda.empty_cache()`.
- Rejects caller-supplied booleans; requires a valid single-use `WorkspaceClearToken`
  issued by `WorkspaceClearBoundaryManager`.
"""

from dataclasses import dataclass
from datetime import datetime, timezone
import gc
import time
from typing import Any, Callable, Dict, Optional

import torch

from .stream_registry import GraphCaptureState
from .worker_registry import WorkerExitState
from .workspace_clear_authorization import WorkspaceClearBoundaryManager

MIB = 1024.0 * 1024.0
CLEANUP_DELTA_THRESHOLD_MIB = 8.0


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


@dataclass
class CudaRuntimeBackend:
    """Injectable CUDA runtime interface for deterministic CPU testing and real CUDA execution."""

    cuda_available: Callable[[], bool]
    get_clear_api: Callable[[], Optional[Callable[[], None]]]
    is_current_stream_capturing: Optional[Callable[[], Any]]
    synchronize_device: Callable[[Any], None]
    check_cuda_health: Optional[Callable[[Any], Dict[str, Any]]]
    get_allocator_stats: Callable[[Any], Dict[str, int]]
    empty_cache: Callable[[], None]
    torch_version: str = str(torch.__version__)
    torch_cuda_version: str = str(getattr(torch.version, "cuda", None))


def build_default_torch_backend() -> CudaRuntimeBackend:
    """Constructs the default backend backed by real PyTorch runtime APIs."""

    def _get_clear_api() -> Optional[Callable[[], None]]:
        c_mod = getattr(torch, "_C", None)
        fn = getattr(c_mod, "_cuda_clearCublasWorkspaces", None) if c_mod is not None else None
        return fn

    def _sync(dev: Any) -> None:
        torch.cuda.synchronize(dev)

    def _health(dev: Any) -> Dict[str, Any]:
        # Real PyTorch has no non-destructive side-effect-free sticky error query beyond synchronize.
        # Synchronize itself is checked separately; here we confirm CUDA is initialized/available.
        if not torch.cuda.is_available():
            return {"healthy": False, "state": "UNKNOWN", "reason": "cuda_not_available"}
        return {"healthy": True, "state": "HEALTHY", "reason": None}

    def _stats(dev: Any) -> Dict[str, int]:
        if torch.cuda.is_available() and str(dev).startswith("cuda"):
            return {
                "allocated_bytes": int(torch.cuda.memory_allocated(dev)),
                "reserved_bytes": int(torch.cuda.memory_reserved(dev)),
            }
        return {"allocated_bytes": 0, "reserved_bytes": 0}

    def _empty_cache() -> None:
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    return CudaRuntimeBackend(
        cuda_available=lambda: bool(torch.cuda.is_available()),
        get_clear_api=_get_clear_api,
        is_current_stream_capturing=getattr(torch.cuda, "is_current_stream_capturing", None),
        synchronize_device=_sync,
        check_cuda_health=_health,
        get_allocator_stats=_stats,
        empty_cache=_empty_cache,
    )


def inspect_cublas_workspace_clear_capability(
    backend: Optional[CudaRuntimeBackend] = None,
) -> Dict[str, Any]:
    """Dynamically inspects whether the private workspace clear API exists and is callable."""
    be = backend or build_default_torch_backend()
    fn = None
    inspect_err = None
    try:
        fn = be.get_clear_api()
    except BaseException as exc:
        inspect_err = f"{type(exc).__name__}: {exc}"

    return {
        "torch_version": be.torch_version,
        "torch_cuda_version": be.torch_cuda_version,
        "cuda_available": bool(be.cuda_available()),
        "api_name": "torch._C._cuda_clearCublasWorkspaces",
        "api_exists": fn is not None,
        "api_callable": callable(fn),
        "is_private_internal_api": True,
        "inspect_error": inspect_err,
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
    """Evaluates unchanged original 8.0 MiB acceptance criterion (fail-closed)."""
    delta_bytes = int(final_allocated_bytes) - int(cold_start_baseline_allocated_bytes)
    delta_mib = round(delta_bytes / MIB, 6)
    within_8mib = abs(delta_mib) <= CLEANUP_DELTA_THRESHOLD_MIB
    passed = bool(
        workspace_clear_succeeded
        and within_8mib
        and live_gpu_tensors == 0
        and orphan_cuda_storages == 0
        and weakref_all_released
        and health_probe_ok
        and unexplained_active_bytes == 0
    )
    return {
        "threshold_mib": CLEANUP_DELTA_THRESHOLD_MIB,
        "threshold_modified": False,
        "cold_start_baseline_bytes": int(cold_start_baseline_allocated_bytes),
        "final_allocated_bytes": int(final_allocated_bytes),
        "cleanup_delta_bytes": delta_bytes,
        "cleanup_delta_mib": delta_mib,
        "within_8mib": within_8mib,
        "workspace_clear_succeeded": bool(workspace_clear_succeeded),
        "live_gpu_tensors_zero": live_gpu_tensors == 0,
        "orphan_storages_zero": orphan_cuda_storages == 0,
        "weakref_all_released": bool(weakref_all_released),
        "health_probe_ok": bool(health_probe_ok),
        "unexplained_active_zero": unexplained_active_bytes == 0,
        "passed": passed,
    }


def safe_clear_cublas_workspaces_v2(
    *,
    boundary_manager: WorkspaceClearBoundaryManager,
    token: Any,
    device_str: str = "cuda:0",
    backend: Optional[CudaRuntimeBackend] = None,
    run_empty_cache: bool = False,
    pre_clear_hook: Optional[Callable[[], None]] = None,
) -> Dict[str, Any]:
    """Hardened 11-step Fail-Closed workspace clear pipeline.

    Steps:
      1. Inspect workspace clear API existence & callability.
      2. Validate single-use WorkspaceClearToken against boundary manager.
      3. Verify live transaction state (must be IDLE).
      4. Verify live worker registry (must be trusted & ALL_WORKERS_JOINED).
      5. Verify managed stream registry & external stream constraint.
      6. Verify strict three-state Graph Capture (must be NOT_CAPTURING).
      7. Synchronize CUDA device + managed streams & verify CUDA health.
      8. Re-verify authorization token & runtime boundary (closes TOCTOU window).
      9. Execute `torch._C._cuda_clearCublasWorkspaces()` and measure its direct effect.
     10. Optionally execute separate `empty_cache()` action if `run_empty_cache=True`.
     11. Consume token and release exclusive authorization boundary in `finally`.
    """
    t0_utc = utc_now()
    be = backend or build_default_torch_backend()
    step_audit: Dict[str, Any] = {}

    def _refuse(status: str, failed_step: str, reason: str, capability: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        return {
            "timestamp_utc": t0_utc,
            "executed": False,
            "succeeded": False,
            "real_workspace_released": False,
            "status": status,
            "failed_step": failed_step,
            "reason": reason,
            "capability": capability,
            "step_audit": step_audit,
            "workspace_clear_result": None,
            "empty_cache_result": None,
            "error": reason,
        }

    try:
        # Step 1: API existence & callability
        cap = inspect_cublas_workspace_clear_capability(be)
        step_audit["step1_api_capability"] = cap
        if not (cap["api_exists"] and cap["api_callable"]) or cap["inspect_error"] is not None:
            return _refuse(
                "BLOCKED_CUBLAS_WORKSPACE_CLEAR_API_UNAVAILABLE",
                "step1_api_capability",
                cap["inspect_error"] or f"{cap['api_name']} unavailable or not callable",
                cap,
            )

        # Step 2: Validate single-use authorization token
        if not isinstance(boundary_manager, WorkspaceClearBoundaryManager):
            return _refuse("REFUSED_INVALID_BOUNDARY_MANAGER", "step2_authorization", "missing_boundary_manager", cap)
        tok_check = boundary_manager.validate_token(token, device_str)
        step_audit["step2_authorization"] = tok_check
        if not tok_check["valid"]:
            return _refuse("REFUSED_UNAUTHORIZED", "step2_authorization", str(tok_check["reason"]), cap)

        # Step 3: Verify live transaction state
        try:
            tx_state = boundary_manager.tx_coordinator.inspect_state()
        except BaseException as exc:
            tx_state = {"state": "UNKNOWN", "idle": False, "reason": f"{type(exc).__name__}: {exc}"}
        step_audit["step3_transaction_state"] = tx_state
        if not tx_state.get("idle", False):
            return _refuse(
                "REFUSED_TRANSACTION_NOT_IDLE",
                "step3_transaction_state",
                str(tx_state.get("reason") or tx_state.get("state")),
                cap,
            )

        # Step 4: Verify live worker registry
        w_state = boundary_manager.worker_registry.inspect_state()
        step_audit["step4_worker_registry"] = w_state
        if not (w_state.get("state_trusted", False) and w_state.get("all_joined", False)):
            return _refuse(
                f"REFUSED_{w_state.get('status', 'WORKER_UNSAFE')}",
                "step4_worker_registry",
                str(w_state.get("reason") or w_state.get("status")),
                cap,
            )

        # Step 5 & 6: Managed stream registry + strict three-state Graph Capture detection
        gc_res = boundary_manager.stream_registry.inspect_all_streams_graph_capture(
            current_stream_probe_fn=be.is_current_stream_capturing,
            device_str=device_str,
        )
        step_audit["step5_6_stream_and_graph_capture"] = gc_res
        if gc_res["overall_state"] != GraphCaptureState.NOT_CAPTURING.value or not gc_res["allowed"]:
            return _refuse(
                f"REFUSED_GRAPH_CAPTURE_{gc_res['overall_state']}",
                "step5_6_stream_and_graph_capture",
                str(gc_res["reason"]),
                cap,
            )

        # Step 7: Synchronize CUDA device + all managed streams & verify CUDA health
        if be.check_cuda_health is None or not callable(be.check_cuda_health):
            step_audit["step7_cuda_health"] = {"healthy": False, "state": "UNKNOWN", "reason": "health_check_unavailable"}
            return _refuse("REFUSED_CUDA_HEALTH_UNKNOWN", "step7_cuda_health", "health_check_unavailable", cap)

        try:
            health = be.check_cuda_health(device_str)
        except BaseException as exc:
            health = {"healthy": False, "state": "ERROR", "reason": f"{type(exc).__name__}: {exc}"}
        step_audit["step7_cuda_health"] = health
        if not isinstance(health, dict) or health.get("healthy") is not True:
            return _refuse(
                "REFUSED_CUDA_UNHEALTHY",
                "step7_cuda_health",
                str(health.get("reason") if isinstance(health, dict) else "invalid_health_result"),
                cap,
            )

        try:
            be.synchronize_device(device_str)
        except BaseException as exc:
            step_audit["step7_device_sync"] = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
            return _refuse("REFUSED_CUDA_SYNC_FAILED", "step7_device_sync", f"{type(exc).__name__}: {exc}", cap)
        step_audit["step7_device_sync"] = {"ok": True, "error": None}

        ms_sync = boundary_manager.stream_registry.synchronize_managed_streams(device_str=device_str)
        step_audit["step7_managed_streams_sync"] = ms_sync
        if not ms_sync["ok"]:
            return _refuse("REFUSED_MANAGED_STREAM_SYNC_FAILED", "step7_managed_streams_sync", str(ms_sync["error"]), cap)

        # Optional test hook to simulate mid-flight revocation / state drift right before Step 8
        if pre_clear_hook is not None:
            pre_clear_hook()

        # Step 8: Re-verify authorization token & boundary right before calling private API
        tok_recheck = boundary_manager.validate_token(token, device_str)
        step_audit["step8_reverify_authorization"] = tok_recheck
        if not tok_recheck["valid"]:
            return _refuse("REFUSED_BOUNDARY_INVALIDATED", "step8_reverify_authorization", str(tok_recheck["reason"]), cap)

        # Re-check transaction & worker state one last time
        try:
            tx_recheck = boundary_manager.tx_coordinator.inspect_state()
        except BaseException as exc:
            tx_recheck = {"idle": False, "reason": f"{type(exc).__name__}: {exc}"}
        w_recheck = boundary_manager.worker_registry.inspect_state()
        if not (tx_recheck.get("idle", False) and w_recheck.get("state_trusted", False) and w_recheck.get("all_joined", False)):
            return _refuse(
                "REFUSED_TOCTOU_STATE_CHANGED",
                "step8_reverify_authorization",
                "runtime_state_changed_before_clear",
                cap,
            )

        # Step 9: Execute private workspace clear API (strictly separated from empty_cache)
        stats_before = be.get_allocator_stats(device_str)
        clear_fn = be.get_clear_api()
        assert clear_fn is not None  # Already verified in Step 1
        t_clr0 = time.perf_counter()
        clear_exc = None
        try:
            clear_fn()
        except BaseException as exc:
            clear_exc = f"{type(exc).__name__}: {exc}"
        clear_call_ms = round((time.perf_counter() - t_clr0) * 1000.0, 4)

        if clear_exc is not None:
            return {
                "timestamp_utc": t0_utc,
                "executed": True,
                "succeeded": False,
                "real_workspace_released": False,
                "status": "FAIL_WORKSPACE_CLEAR",
                "failed_step": "step9_workspace_clear",
                "reason": clear_exc,
                "capability": cap,
                "step_audit": step_audit,
                "workspace_clear_result": {
                    "executed": True,
                    "succeeded": False,
                    "clear_call_ms": clear_call_ms,
                    "stats_before_clear": stats_before,
                    "error": clear_exc,
                },
                "empty_cache_result": None,
                "error": clear_exc,
            }

        stats_after_clear = be.get_allocator_stats(device_str)
        freed_by_clear = int(stats_before["allocated_bytes"]) - int(stats_after_clear["allocated_bytes"])
        real_released = freed_by_clear > 0
        ws_result = {
            "executed": True,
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

        # Step 10: Optional, strictly separated empty_cache() action
        ec_result = None
        if run_empty_cache:
            t_ec0 = time.perf_counter()
            gc_collected = gc.collect()
            ec_exc = None
            try:
                be.empty_cache()
                be.synchronize_device(device_str)
            except BaseException as exc:
                ec_exc = f"{type(exc).__name__}: {exc}"
            ec_ms = round((time.perf_counter() - t_ec0) * 1000.0, 4)
            stats_after_ec = be.get_allocator_stats(device_str)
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
                return {
                    "timestamp_utc": t0_utc,
                    "executed": True,
                    "succeeded": False,
                    "real_workspace_released": real_released,
                    "status": "FAIL_EMPTY_CACHE_AFTER_CLEAR",
                    "failed_step": "step10_empty_cache",
                    "reason": ec_exc,
                    "capability": cap,
                    "step_audit": step_audit,
                    "workspace_clear_result": ws_result,
                    "empty_cache_result": ec_result,
                    "error": ec_exc,
                }

        return {
            "timestamp_utc": t0_utc,
            "executed": True,
            "succeeded": True,
            "real_workspace_released": real_released,
            "status": "PASS_WORKSPACE_CLEARED" if real_released else "PASS_NOOP_ALREADY_EMPTY",
            "failed_step": None,
            "reason": None,
            "capability": cap,
            "step_audit": step_audit,
            "workspace_clear_result": ws_result,
            "empty_cache_result": ec_result,
            "error": None,
        }
    finally:
        # Step 11: Always consume token & release boundary if valid for this coordinator
        if isinstance(boundary_manager, WorkspaceClearBoundaryManager):
            boundary_manager.consume_and_release(token)


def run_guarded_worker_and_clear(
    *,
    boundary_manager: WorkspaceClearBoundaryManager,
    worker_target: Callable[[], Any],
    join_timeout: float = 60.0,
    device_str: str = "cuda:0",
    backend: Optional[CudaRuntimeBackend] = None,
    join_fn_override: Optional[Callable[[Any, float], None]] = None,
    run_empty_cache: bool = True,
) -> Dict[str, Any]:
    """Hardened replacement for R3 C4->C5 flow (fixes Problem B).

    Launches a managed worker via ManagedWorkerRegistry, joins with timeout,
    and REFUSES to acquire authorization or call workspace clear if the worker
    is ALIVE (WORKER_STILL_RUNNING), JOIN_FAILED, UNKNOWN, or exited with error.
    """
    wid, _ = boundary_manager.worker_registry.start_managed_worker(worker_target, name="r3_1_guarded_worker")
    join_res = boundary_manager.worker_registry.join_worker(wid, timeout=join_timeout, join_fn_override=join_fn_override)

    if join_res.exit_state != WorkerExitState.JOINED:
        return {
            "worker_id": wid,
            "worker_join_result": join_res.__dict__,
            "clear_attempted": False,
            "clear_result": None,
            "status": join_res.status_code,
            "passed": False,
        }

    if join_res.worker_error is not None:
        return {
            "worker_id": wid,
            "worker_join_result": join_res.__dict__,
            "clear_attempted": False,
            "clear_result": None,
            "status": "FAIL_WORKER_EXCEPTION",
            "passed": False,
        }

    token, auth_info = boundary_manager.acquire_authorization(device_str=device_str)
    if token is None:
        return {
            "worker_id": wid,
            "worker_join_result": join_res.__dict__,
            "clear_attempted": False,
            "auth_info": auth_info,
            "clear_result": None,
            "status": "REFUSED_AUTHORIZATION_FAILED",
            "passed": False,
        }

    clear_res = safe_clear_cublas_workspaces_v2(
        boundary_manager=boundary_manager,
        token=token,
        device_str=device_str,
        backend=backend,
        run_empty_cache=run_empty_cache,
    )
    return {
        "worker_id": wid,
        "worker_join_result": join_res.__dict__,
        "clear_attempted": True,
        "auth_info": auth_info,
        "clear_result": clear_res,
        "status": clear_res["status"],
        "passed": bool(clear_res["succeeded"]),
    }
