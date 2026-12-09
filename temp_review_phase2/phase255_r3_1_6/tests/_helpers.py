"""Shared deterministic helpers and isolated test-only fixtures (Phase 2.5.5-R3.1.6)."""

from __future__ import annotations

import threading
from typing import Any, List

FIXED_SEED = 20261208


class IsolatedTestWorkerRegistry:
    """Explicitly isolated test-only worker registry double; cannot enter production BoundaryManager."""
    def inspect_state(self):
        return {"state_trusted": False, "all_workers_safe": False, "status": "TEST_DOUBLE"}


class IsolatedTestStreamRegistry:
    """Explicitly isolated test-only stream registry double; cannot enter production BoundaryManager."""
    def inspect_trust_and_external_flags(self):
        return {"registry_available": False, "registry_trusted": False, "unmanaged_external_streams_possible": True}


class IsolatedTestTransactionCoordinator:
    """Explicitly isolated test-only transaction coordinator double; cannot enter production BoundaryManager."""
    def inspect_state(self):
        return {"state": "UNKNOWN", "idle": False, "active_count": 0, "reason": "test_double"}


class IsolatedTestStateMachine:
    """Explicitly isolated test-only state machine double; cannot enter production BoundaryManager."""
    def __init__(self) -> None:
        self.state = "MALICIOUS"
        self.is_corrupted = True


def assert_all_threads_exited(threads: List[threading.Thread], timeout: float = 10.0) -> None:
    for t in threads:
        t.join(timeout=timeout)
        if t.is_alive():
            raise AssertionError(f"Thread {t.name} did not exit within {timeout}s")


def assert_all_locks_released(bm: Any) -> None:
    failures: List[str] = []

    def _probe() -> None:
        for name, lock in [
            ("_coord_lock", bm._coord_lock),
            ("worker_registry._lock", bm.worker_registry._lock),
            ("stream_registry._lock", bm.stream_registry._lock),
            ("tx_coordinator._lock", bm.tx_coordinator._lock),
            ("state_machine._lock", bm.state_machine._lock),
        ]:
            ok = lock.acquire(timeout=0.5)
            if not ok:
                failures.append(f"Lock {name} still held")
            else:
                lock.release()

    t = threading.Thread(target=_probe, name="r316_lock_probe")
    t.start()
    t.join(timeout=5.0)
    if t.is_alive():
        raise AssertionError("Lock probe hung")
    if failures:
        raise AssertionError("; ".join(failures))


def assert_all_gates_unblocked(bm: Any) -> None:
    gates = bm.admission_gates_snapshot()
    blocked = [k for k, v in gates.items() if v]
    if blocked:
        raise AssertionError(f"Admission gates still blocked: {blocked}")
