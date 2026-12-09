"""Shared helpers for Phase 2.5.5-R3.1.2 deterministic concurrency & R3.1.1-vs-R3.1.2 differential tests."""

from __future__ import annotations

import importlib.util
import sys
import threading
import types
from pathlib import Path
from typing import Any, Dict, List

R312_ROOT = Path(__file__).resolve().parents[1]
R311_ROOT = R312_ROOT.parent / "phase255_r3_1_1"

if str(R312_ROOT) not in sys.path:
    sys.path.insert(0, str(R312_ROOT))


def load_r311_diagnostics() -> Dict[str, types.ModuleType]:
    """Load original R3.1.1 diagnostics in an isolated namespace for before/after differential proof."""
    pkg_name = "_r311_orig_diagnostics"
    if pkg_name in sys.modules:
        return {
            "cleanup_state_machine": sys.modules[f"{pkg_name}.cleanup_state_machine"],
            "worker_registry": sys.modules[f"{pkg_name}.worker_registry"],
            "stream_registry": sys.modules[f"{pkg_name}.stream_registry"],
            "workspace_clear_authorization": sys.modules[f"{pkg_name}.workspace_clear_authorization"],
            "workspace_clear_adapter": sys.modules[f"{pkg_name}.workspace_clear_adapter"],
        }

    r311_diag_dir = R311_ROOT / "diagnostics"
    pkg = types.ModuleType(pkg_name)
    pkg.__path__ = [str(r311_diag_dir)]
    sys.modules[pkg_name] = pkg

    saved = {k: sys.modules.pop(k) for k in list(sys.modules.keys()) if k == "diagnostics" or k.startswith("diagnostics.")}
    try:
        sys.path.insert(0, str(R311_ROOT))
        loaded = {}
        for mod_short in [
            "cleanup_state_machine",
            "worker_registry",
            "stream_registry",
            "workspace_clear_authorization",
            "workspace_clear_adapter",
        ]:
            mod_path = r311_diag_dir / f"{mod_short}.py"
            spec = importlib.util.spec_from_file_location(f"diagnostics.{mod_short}", mod_path)
            assert spec is not None and spec.loader is not None
            mod = importlib.util.module_from_spec(spec)
            sys.modules[f"diagnostics.{mod_short}"] = mod
            sys.modules[f"{pkg_name}.{mod_short}"] = mod
            spec.loader.exec_module(mod)
            loaded[mod_short] = mod
        return loaded
    finally:
        if sys.path and sys.path[0] == str(R311_ROOT):
            sys.path.pop(0)
        for k in list(sys.modules.keys()):
            if k == "diagnostics" or k.startswith("diagnostics."):
                sys.modules.pop(k, None)
        sys.modules.update(saved)


def assert_all_threads_exited(threads: List[threading.Thread], timeout: float = 5.0) -> None:
    for t in threads:
        t.join(timeout=timeout)
    alive = [t.name for t in threads if t.is_alive()]
    assert not alive, f"Threads failed to exit within {timeout}s: {alive}"


def assert_all_locks_released(bm: Any) -> None:
    locks = [
        ("coord_lock", bm._coord_lock),
        ("tx_lock", bm.tx_coordinator._lock),
        ("worker_lock", bm.worker_registry._lock),
        ("stream_lock", bm.stream_registry._lock),
        ("sm_lock", bm.state_machine._lock),
    ]
    stuck: List[str] = []

    def _probe() -> None:
        for lname, lock in locks:
            ok = lock.acquire(timeout=0.5)
            if not ok:
                stuck.append(lname)
            else:
                lock.release()

    t = threading.Thread(target=_probe, name="r312_lock_probe", daemon=True)
    t.start()
    t.join(timeout=3.0)
    assert not t.is_alive(), "Lock release probe thread hung!"
    assert not stuck, f"Locks still held after operation: {stuck}"


def assert_all_gates_unblocked(bm: Any) -> None:
    snap = bm.admission_gates_snapshot()
    assert not snap["tx_blocked"], f"tx_blocked remained True: {snap}"
    assert not snap["worker_blocked"], f"worker_blocked remained True: {snap}"
    assert not snap["stream_blocked"], f"stream_blocked remained True: {snap}"
    assert not snap["boundary_active"], f"boundary_active remained True: {snap}"
    assert not snap["in_critical_section"], f"in_critical_section remained True: {snap}"
