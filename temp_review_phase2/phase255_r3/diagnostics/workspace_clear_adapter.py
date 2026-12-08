"""Fail-closed candidate adapter for PyTorch internal cuBLAS/cuBLASLt workspace clearing.

EXPERIMENTAL CANDIDATE ONLY (Phase 2.5.5-R3).
NOT integrated into production training scripts (train_loop4.py).
Does NOT modify M5 math, optimizer behavior, or the original 8.0 MiB threshold.
"""

import gc
import time
from typing import Any, Callable, Dict, Optional

import torch

from .workspace_snapshot_audit import (
    MIB,
    capture_allocator_stats,
    capture_parsed_snapshot,
    utc_now,
)

CLEANUP_DELTA_THRESHOLD_MIB = 8.0


def inspect_cublas_workspace_clear_capability(
    *,
    clear_fn_override: Optional[Callable[[], None]] = None,
) -> Dict[str, Any]:
    """Dynamically checks whether torch._C._cuda_clearCublasWorkspaces exists and is callable."""
    if clear_fn_override is not None:
        return {
            "torch_version": str(torch.__version__),
            "torch_cuda_version": str(getattr(torch.version, "cuda", None)),
            "cuda_available": bool(torch.cuda.is_available()),
            "api_name": "override_callable",
            "api_exists": True,
            "api_callable": callable(clear_fn_override),
            "is_private_internal_api": True,
        }
    c_mod = getattr(torch, "_C", None)
    fn = getattr(c_mod, "_cuda_clearCublasWorkspaces", None) if c_mod is not None else None
    return {
        "torch_version": str(torch.__version__),
        "torch_cuda_version": str(getattr(torch.version, "cuda", None)),
        "cuda_available": bool(torch.cuda.is_available()),
        "api_name": "torch._C._cuda_clearCublasWorkspaces",
        "api_exists": fn is not None,
        "api_callable": callable(fn),
        "is_private_internal_api": True,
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
    """Evaluates unchanged Phase 2.5.5-R1/R2 8.0 MiB acceptance criterion (fail-closed)."""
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


def safe_clear_cublas_workspaces(
    device: Optional[torch.device] = None,
    *,
    authorized_boundary: bool = False,
    active_transaction: bool = False,
    active_worker_threads: int = 0,
    cuda_context_poisoned: bool = False,
    force_graph_capture_flag: bool = False,
    capture_snapshots: bool = True,
    clear_fn_override: Optional[Callable[[], None]] = None,
) -> Dict[str, Any]:
    """Fail-closed safe wrapper around torch._C._cuda_clearCublasWorkspaces().

    Separately records:
      1. stats_before_clear
      2. stats_after_clear_before_empty_cache
      3. stats_after_empty_cache (allocated + reserved + device_used)
    """
    t0_utc = utc_now()
    dev = device if device is not None else (torch.device("cuda:0") if torch.cuda.is_available() else torch.device("cpu"))
    cap = inspect_cublas_workspace_clear_capability(clear_fn_override=clear_fn_override)

    # Strict fail-closed precondition guards (Section 3.2 & Section 9)
    in_graph_capture = bool(force_graph_capture_flag)
    if not in_graph_capture and torch.cuda.is_available() and dev.type == "cuda":
        cap_fn = getattr(torch.cuda, "is_current_stream_capturing", None)
        if callable(cap_fn):
            try:
                in_graph_capture = bool(cap_fn())
            except Exception:
                in_graph_capture = False

    guards = {
        "authorized_boundary": bool(authorized_boundary),
        "no_sticky_cuda_error": not bool(cuda_context_poisoned),
        "no_active_transaction": not bool(active_transaction),
        "no_active_worker_threads": int(active_worker_threads) == 0,
        "not_in_cuda_graph_capture": not in_graph_capture,
    }
    failed_guards = [k for k, v in guards.items() if not v]
    if failed_guards:
        return {
            "timestamp_utc": t0_utc,
            "executed": False,
            "succeeded": False,
            "status": "REFUSED_PRECONDITION_FAILED",
            "failed_guards": failed_guards,
            "guards": guards,
            "capability": cap,
            "error": f"Refused to call workspace clear due to failed guards: {failed_guards}",
        }

    if not (cap["api_exists"] and cap["api_callable"]):
        return {
            "timestamp_utc": t0_utc,
            "executed": False,
            "succeeded": False,
            "status": "BLOCKED_CUBLAS_WORKSPACE_CLEAR_API_UNAVAILABLE",
            "failed_guards": [],
            "guards": guards,
            "capability": cap,
            "error": f"{cap['api_name']} is not available in PyTorch {cap['torch_version']}",
        }

    clear_fn = clear_fn_override if clear_fn_override is not None else torch._C._cuda_clearCublasWorkspaces

    # Step 4-6: synchronize & record BEFORE state + snapshot
    stats_before = capture_allocator_stats(dev, sync=True)
    snap_before, snap_before_err = capture_parsed_snapshot(dev) if capture_snapshots else (None, None)

    # Step 8-10: call _cuda_clearCublasWorkspaces() & immediately capture stats BEFORE empty_cache
    exc_str = None
    t_clr0 = time.perf_counter()
    try:
        clear_fn()
    except BaseException as e:
        exc_str = f"{type(e).__name__}: {e}"
    clear_call_ms = round((time.perf_counter() - t_clr0) * 1000.0, 4)

    if exc_str is not None:
        return {
            "timestamp_utc": t0_utc,
            "executed": True,
            "succeeded": False,
            "status": "FAIL_WORKSPACE_CLEAR",
            "guards": guards,
            "capability": cap,
            "clear_call_ms": clear_call_ms,
            "stats_before_clear": stats_before,
            "error": exc_str,
        }

    stats_after_clear = capture_allocator_stats(dev, sync=True)

    # Step 11-14: gc.collect() -> empty_cache() -> synchronize() -> snapshot AFTER
    t_ec0 = time.perf_counter()
    gc_count = gc.collect()
    if torch.cuda.is_available() and dev.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.synchronize(dev)
    empty_cache_ms = round((time.perf_counter() - t_ec0) * 1000.0, 4)

    stats_after_empty = capture_allocator_stats(dev, sync=True)
    snap_after, snap_after_err = capture_parsed_snapshot(dev) if capture_snapshots else (None, None)

    alloc_freed_by_clear = stats_before["allocated_bytes"] - stats_after_clear["allocated_bytes"]
    alloc_freed_total = stats_before["allocated_bytes"] - stats_after_empty["allocated_bytes"]
    res_freed_by_empty = stats_after_clear["reserved_bytes"] - stats_after_empty["reserved_bytes"]

    return {
        "timestamp_utc": t0_utc,
        "executed": True,
        "succeeded": True,
        "status": "PASS",
        "guards": guards,
        "capability": cap,
        "clear_call_ms": clear_call_ms,
        "empty_cache_ms": empty_cache_ms,
        "gc_collected": gc_count,
        "stats_before_clear": stats_before,
        "stats_after_clear_before_empty_cache": stats_after_clear,
        "stats_after_empty_cache": stats_after_empty,
        "deltas": {
            "allocated_freed_by_workspace_clear_bytes": alloc_freed_by_clear,
            "allocated_freed_by_workspace_clear_mib": round(alloc_freed_by_clear / MIB, 6),
            "allocated_freed_total_bytes": alloc_freed_total,
            "allocated_freed_total_mib": round(alloc_freed_total / MIB, 6),
            "reserved_freed_by_empty_cache_bytes": res_freed_by_empty,
            "reserved_freed_by_empty_cache_mib": round(res_freed_by_empty / MIB, 6),
        },
        "snapshot_before": snap_before,
        "snapshot_before_error": snap_before_err,
        "snapshot_after": snap_after,
        "snapshot_after_error": snap_after_err,
        "error": None,
    }
