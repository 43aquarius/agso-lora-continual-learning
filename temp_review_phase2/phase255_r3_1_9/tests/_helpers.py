"""Isolated R3.1.7 test helpers and non-production test doubles (seed=20261208).

All fault/synchronization helpers live strictly inside `tests/` and NEVER add hooks to production classes.
"""

from __future__ import annotations

import threading
from typing import Any, Callable, Iterable, Optional

from diagnostics.cleanup_state_machine import CleanupState
from diagnostics.workspace_clear_adapter import CudaRuntimeBackend

SEED = 20261208


class FaultyWorkerDouble:
    """Duck-typed worker registry test double (MUST be rejected by production BoundaryManager)."""

    def inspect_state(self) -> dict:
        return {"all_workers_safe": True}


class FaultyStreamDouble:
    """Duck-typed stream registry test double (MUST be rejected by production BoundaryManager)."""

    def inspect_trust_and_external_flags(self) -> dict:
        return {"registry_trusted": True, "registry_available": True}


class FaultyTxDouble:
    """Duck-typed transaction coordinator test double (MUST be rejected by production BoundaryManager)."""

    def inspect_state(self) -> dict:
        return {"idle": True}


class SynchronizedTestBackend:
    """Isolated test-side backend wrapper that coordinates deterministic midflight races via Event/Barrier
    WITHOUT any production hook parameters on `safe_clear_cublas_workspaces_v3`.
    """

    def __init__(
        self,
        base_backend: CudaRuntimeBackend,
        *,
        on_clear_enter: Optional[Callable[[], None]] = None,
        on_clear_raise: Optional[BaseException] = None,
        on_sync_enter: Optional[Callable[[], None]] = None,
        on_sync_raise: Optional[BaseException] = None,
    ) -> None:
        self._base = base_backend
        self._on_clear_enter = on_clear_enter
        self._on_clear_raise = on_clear_raise
        self._on_sync_enter = on_sync_enter
        self._on_sync_raise = on_sync_raise

    def __getattr__(self, name: str) -> Any:
        return getattr(self._base, name)

    def synchronize_device(self, device_str: str) -> Any:
        if self._on_sync_enter is not None:
            self._on_sync_enter()
        if self._on_sync_raise is not None:
            raise self._on_sync_raise
        return self._base.synchronize_device(device_str)

    def get_clear_api(self) -> Any:
        base_fn = self._base.get_clear_api()
        if base_fn is None:
            return None

        def _wrapped_clear() -> Any:
            if self._on_clear_enter is not None:
                self._on_clear_enter()
            if self._on_clear_raise is not None:
                raise self._on_clear_raise
            return base_fn()

        return _wrapped_clear


def assert_all_locks_released(bm: Any) -> None:
    assert not bm._coord_lock.is_held_by_current_thread(), "BoundaryManager._coord_lock leaked"
    assert not bm.worker_registry._lock.is_held_by_current_thread(), "WorkerRegistry._lock leaked"
    assert not bm.stream_registry._lock.is_held_by_current_thread(), "StreamRegistry._lock leaked"
    assert not bm.tx_coordinator._lock.is_held_by_current_thread(), "TransactionCoordinator._lock leaked"


def assert_all_gates_unblocked(bm: Any) -> None:
    assert not bm.worker_registry.admission_blocked, "WorkerRegistry admission gate stuck closed"
    assert not bm.stream_registry.admission_blocked, "StreamRegistry admission gate stuck closed"
    assert not bm.tx_coordinator.admission_blocked, "TransactionCoordinator admission gate stuck closed"


def assert_all_threads_exited(threads: Iterable[threading.Thread], timeout: float = 10.0) -> None:
    for t in threads:
        t.join(timeout=timeout)
        assert not t.is_alive(), f"Thread {t.name} failed to exit within {timeout}s"


def assert_full_clean_state(bm: Any) -> None:
    assert_all_locks_released(bm)
    assert_all_gates_unblocked(bm)
    assert bm.state_machine.state == CleanupState.IDLE, f"Expected IDLE, got {bm.state_machine.state}"
    assert not bm._boundary_active, "Boundary still active"
    assert not bm._in_critical_section, "Still marked in critical section"
    assert not bm._atomic_unregister_active, "Atomic unregister flag leaked"
    assert bm.tx_coordinator.inspect_state()["idle"], "TransactionCoordinator not idle"


def make_stub_backend(*, clear_fn: Optional[Callable[[], Any]] = None) -> CudaRuntimeBackend:
    _clear = clear_fn if clear_fn is not None else (lambda: None)
    return CudaRuntimeBackend(
        cuda_available=lambda: True,
        get_clear_api=lambda: _clear,
        is_current_stream_capturing=lambda: False,
        synchronize_device=lambda _dev: None,
        check_cuda_health=lambda _dev: {"healthy": True, "error": None},
        get_allocator_stats=lambda _dev: {"allocated_bytes": 0, "reserved_bytes": 0},
        empty_cache=lambda: None,
        torch_version="2.15.0+cpu",
        torch_cuda_version=None,
    )
