"""Shared deterministic test helpers for Phase 2.5.5-R3.1.3."""

from __future__ import annotations

import threading
from typing import Any, List


FIXED_SEED = 20261208


def assert_all_threads_exited(threads: List[threading.Thread], timeout: float = 10.0) -> None:
    for t in threads:
        t.join(timeout=timeout)
        if t.is_alive():
            raise AssertionError(f"Thread {t.name} did not exit within {timeout}s (potential deadlock)")


def assert_all_locks_released(bm: Any) -> None:
    """Verify from a fresh probe thread that no Level 1 or Level 2 lock remains held."""
    failures: List[str] = []

    def _probe() -> None:
      try:
        for name, lock in [
            ("_coord_lock", bm._coord_lock),
            ("worker_registry._lock", bm.worker_registry._lock),
            ("stream_registry._lock", bm.stream_registry._lock),
            ("tx_coordinator._lock", bm.tx_coordinator._lock),
            ("state_machine._lock", bm.state_machine._lock),
        ]:
            ok = lock.acquire(timeout=0.5)
            if not ok:
                failures.append(f"Lock {name} still held!")
            else:
                lock.release()
      except Exception as exc:
        failures.append(f'probe_error: {type(exc).__name__}: {exc}')

    t = threading.Thread(target=_probe, name="lock_release_probe")
    t.start()
    t.join(timeout=5.0)
    if t.is_alive():
        raise AssertionError("Lock release probe thread hung")
    if failures:
        raise AssertionError("; ".join(failures))


def assert_all_gates_unblocked(bm: Any) -> None:
    gates = bm.admission_gates_snapshot()
    blocked = [k for k, v in gates.items() if v]
    if blocked:
        raise AssertionError(f"Admission gates still blocked after cleanup: {blocked}")
