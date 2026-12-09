"""Shared deterministic test helpers and isolated test-only state machine fixture (Phase 2.5.5-R3.1.5)."""

from __future__ import annotations

import threading
from typing import Any, Dict, List

FIXED_SEED = 20261208


class IsolatedTestStateMachine:
    """Explicitly isolated test-only state machine for fault-injection tests.

    NOT a subclass of CleanupStateMachine; CANNOT be installed onto a production
    WorkspaceClearBoundaryManager.
    """

    def __init__(self, initial_state: object = "IDLE") -> None:
        self._state = initial_state
        self._corrupted = False
        self._history: List[Dict[str, object]] = []

    @property
    def state(self) -> object:
        return self._state

    @property
    def is_corrupted(self) -> bool:
        return self._corrupted

    def inject_state(self, bogus_state: object, *, mark_corrupted: bool = False) -> None:
        self._state = bogus_state
        if mark_corrupted:
            self._corrupted = True
        self._history.append({"to": repr(bogus_state), "reason": "isolated_test_inject"})


def assert_all_threads_exited(threads: List[threading.Thread], timeout: float = 10.0) -> None:
    for t in threads:
        t.join(timeout=timeout)
        if t.is_alive():
            raise AssertionError(f"Thread {t.name} did not exit within {timeout}s (potential deadlock)")


def assert_all_locks_released(bm: Any) -> None:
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
            failures.append(f"probe_error: {type(exc).__name__}: {exc}")

    t = threading.Thread(target=_probe, name="r315_lock_release_probe")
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
