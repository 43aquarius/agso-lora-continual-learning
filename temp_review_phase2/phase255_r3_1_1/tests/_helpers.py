"""Shared helpers for Phase 2.5.5-R3.1.1 deterministic concurrency & differential tests."""

from __future__ import annotations

import importlib.util
import os
import sys
import threading
import types
from pathlib import Path
from typing import Any, Dict, List

R311_ROOT = Path(__file__).resolve().parents[1]
R31_ROOT = R311_ROOT.parent / "phase255_r3_1"

if str(R311_ROOT) not in sys.path:
    sys.path.insert(0, str(R311_ROOT))


def load_r31_diagnostics() -> Dict[str, types.ModuleType]:
    """Load the original R3.1 diagnostics modules in an isolated namespace for before/after proof."""
    pkg_name = "_r31_orig_diagnostics"
    if pkg_name in sys.modules:
        return {
            "stream_registry": sys.modules[f"{pkg_name}.stream_registry"],
            "worker_registry": sys.modules[f"{pkg_name}.worker_registry"],
            "workspace_clear_authorization": sys.modules[f"{pkg_name}.workspace_clear_authorization"],
            "workspace_clear_adapter": sys.modules[f"{pkg_name}.workspace_clear_adapter"],
        }

    r31_diag_dir = R31_ROOT / "diagnostics"
    pkg = types.ModuleType(pkg_name)
    pkg.__path__ = [str(r31_diag_dir)]
    sys.modules[pkg_name] = pkg

    # Temporarily bind 'diagnostics' to R3.1 modules while loading so internal
    # relative/package imports inside R3.1 resolve cleanly without touching R3.1.1.
    saved = {k: sys.modules.pop(k) for k in list(sys.modules.keys()) if k == "diagnostics" or k.startswith("diagnostics.")}
    try:
        sys.path.insert(0, str(R31_ROOT))
        loaded = {}
        for mod_short in [
            "stream_registry",
            "worker_registry",
            "workspace_clear_authorization",
            "workspace_clear_adapter",
        ]:
            mod_path = r31_diag_dir / f"{mod_short}.py"
            spec = importlib.util.spec_from_file_location(f"diagnostics.{mod_short}", mod_path)
            assert spec is not None and spec.loader is not None
            mod = importlib.util.module_from_spec(spec)
            sys.modules[f"diagnostics.{mod_short}"] = mod
            sys.modules[f"{pkg_name}.{mod_short}"] = mod
            spec.loader.exec_module(mod)
            loaded[mod_short] = mod
        return loaded
    finally:
        if sys.path and sys.path[0] == str(R31_ROOT):
            sys.path.pop(0)
        for k in list(sys.modules.keys()):
            if k == "diagnostics" or k.startswith("diagnostics."):
                sys.modules.pop(k, None)
        sys.modules.update(saved)


def assert_all_threads_exited(threads: List[threading.Thread], timeout: float = 5.0) -> None:
    """Join all threads with explicit timeout and assert none remain alive."""
    for t in threads:
        t.join(timeout=timeout)
    alive = [t.name for t in threads if t.is_alive()]
    assert not alive, f"Threads failed to exit within {timeout}s: {alive}"


def assert_all_locks_released(bm: Any) -> None:
    """Verify no locks on boundary manager or registries are left held by any thread."""
    locks = [
        ("coord_lock", bm._coord_lock),
        ("tx_lock", bm.tx_coordinator._lock),
        ("worker_lock", bm.worker_registry._lock),
        ("stream_lock", bm.stream_registry._lock),
        ("sm_lock", bm.state_machine._lock),
    ]
    # Check from a fresh probe thread (since RLock is reentrant for the same thread).
    stuck: List[str] = []

    def _probe() -> None:
        for lname, lock in locks:
            ok = lock.acquire(timeout=0.5)
            if not ok:
                stuck.append(lname)
            else:
                lock.release()

    probe_thread = threading.Thread(target=_probe, name="lock_release_probe", daemon=True)
    probe_thread.start()
    probe_thread.join(timeout=3.0)
    assert not probe_thread.is_alive(), "Lock release probe thread hung!"
    assert not stuck, f"Locks still held after operation: {stuck}"


def make_r31_backend(r31_mods, clear_hook=None):
    """Build a minimal fake CudaRuntimeBackend for R3.1 before/after differential proofs."""
    calls = {"clear": 0}

    def _clear():
        if clear_hook is not None:
            clear_hook()
        calls["clear"] += 1

    backend = r31_mods["workspace_clear_adapter"].CudaRuntimeBackend(
        cuda_available=lambda: True,
        get_clear_api=lambda: _clear,
        is_current_stream_capturing=lambda: False,
        synchronize_device=lambda _dev: None,
        check_cuda_health=lambda _dev: {"healthy": True, "state": "HEALTHY", "reason": None},
        get_allocator_stats=lambda _dev: {"allocated_bytes": 0, "reserved_bytes": 0},
        empty_cache=lambda: None,
        torch_version="2.6.0+cpu-sim",
        torch_cuda_version="12.4-sim",
    )
    return backend, calls
