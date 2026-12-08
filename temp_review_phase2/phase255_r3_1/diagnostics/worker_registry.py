"""Thread-safe managed worker registry with explicit join states and boundary admission control.

Phase 2.5.5-R3.1 experimental module. Does NOT modify production training scripts.
"""

from dataclasses import dataclass, field
from enum import Enum
import threading
import time
from typing import Any, Callable, Dict, List, Optional, Tuple


class WorkerExitState(str, Enum):
    JOINED = "JOINED"
    ALIVE = "ALIVE"
    JOIN_FAILED = "JOIN_FAILED"
    UNKNOWN = "UNKNOWN"


class WorkerAdmissionError(RuntimeError):
    """Raised when a new worker attempts to start while a clear boundary is locked."""


@dataclass
class ManagedWorkerRecord:
    worker_id: str
    name: str
    thread: Optional[threading.Thread] = None
    thread_ident: Optional[int] = None
    registered_at: float = field(default_factory=time.monotonic)
    finished_at: Optional[float] = None
    active: bool = True
    exit_state: WorkerExitState = WorkerExitState.ALIVE
    worker_error: Optional[str] = None
    join_error: Optional[str] = None


@dataclass
class WorkerJoinResult:
    worker_id: str
    exit_state: WorkerExitState
    status_code: str
    is_alive: Optional[bool]
    worker_error: Optional[str] = None
    join_error: Optional[str] = None


class ManagedWorkerRegistry:
    """Tracks managed Python worker threads and enforces clear-boundary admission control.

    Scope & limitations:
    - Tracks only worker threads launched/registered through this registry.
    - Cannot observe unmanaged threads spawned directly by third-party C++/Python libraries.
    """

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._records: Dict[str, ManagedWorkerRecord] = {}
        self._counter = 0
        self._admission_blocked = False
        self._admission_block_reason = ""
        self._state_corrupted = False
        self._state_corrupted_reason = ""
        self._force_unknown_state = False
        self._mutation_listeners: List[Callable[[str], None]] = []

    def add_mutation_listener(self, cb: Callable[[str], None]) -> None:
        with self._lock:
            self._mutation_listeners.append(cb)

    def _notify_mutation(self, event: str) -> None:
        for cb in list(self._mutation_listeners):
            cb(event)

    def block_new_workers(self, reason: str = "clear_boundary_active") -> None:
        with self._lock:
            self._admission_blocked = True
            self._admission_block_reason = reason

    def unblock_new_workers(self) -> None:
        with self._lock:
            self._admission_blocked = False
            self._admission_block_reason = ""

    def inject_unknown_state(self, enabled: bool = True, reason: str = "injected_unknown_worker_state") -> None:
        with self._lock:
            self._force_unknown_state = bool(enabled)
            self._state_corrupted_reason = reason if enabled else ""

    def inject_inconsistent_state(self, worker_id: str = "ghost_worker") -> None:
        """Simulates a registry inconsistency (active flag False but thread still alive or missing)."""
        with self._lock:
            self._state_corrupted = True
            self._state_corrupted_reason = f"inconsistent_record:{worker_id}"

    def clear_fault_injections(self) -> None:
        with self._lock:
            self._force_unknown_state = False
            self._state_corrupted = False
            self._state_corrupted_reason = ""

    def start_managed_worker(
        self,
        target: Callable[[], Any],
        *,
        name: str = "managed_cuda_worker",
        daemon: bool = True,
    ) -> Tuple[str, threading.Thread]:
        """Registers and starts a worker thread with reliable finally unregistration."""
        with self._lock:
            if self._admission_blocked:
                self._notify_mutation("worker_admission_rejected_during_boundary")
                raise WorkerAdmissionError(
                    f"Cannot launch managed worker '{name}' while admission is blocked: {self._admission_block_reason}"
                )
            self._counter += 1
            worker_id = f"worker-{self._counter}"
            rec = ManagedWorkerRecord(worker_id=worker_id, name=name, active=True, exit_state=WorkerExitState.ALIVE)
            self._records[worker_id] = rec
            self._notify_mutation(f"worker_registered:{worker_id}")

        started_evt = threading.Event()

        def _wrapped() -> None:
            with self._lock:
                rec.thread_ident = threading.get_ident()
            started_evt.set()
            try:
                target()
            except BaseException as exc:
                with self._lock:
                    rec.worker_error = f"{type(exc).__name__}: {exc}"
            finally:
                with self._lock:
                    rec.active = False
                    rec.finished_at = time.monotonic()
                    self._notify_mutation(f"worker_exited:{worker_id}")

        t = threading.Thread(target=_wrapped, name=f"{name}_{worker_id}", daemon=daemon)
        with self._lock:
            rec.thread = t
        t.start()
        started_evt.wait(timeout=2.0)
        return worker_id, t

    def join_worker(
        self,
        worker_id: str,
        *,
        timeout: float = 60.0,
        join_fn_override: Optional[Callable[[threading.Thread, float], None]] = None,
    ) -> WorkerJoinResult:
        """Joins a registered worker and returns an explicit exit state.

        Never kills Python threads. If the thread is still alive after timeout,
        marks WORKER_STILL_RUNNING (ALIVE) and refuses clearance.
        """
        with self._lock:
            rec = self._records.get(worker_id)
        if rec is None or rec.thread is None:
            return WorkerJoinResult(
                worker_id=worker_id,
                exit_state=WorkerExitState.UNKNOWN,
                status_code="WORKER_STATE_UNKNOWN",
                is_alive=None,
                join_error="worker_not_found_in_registry",
            )

        try:
            if join_fn_override is not None:
                join_fn_override(rec.thread, timeout)
            else:
                rec.thread.join(timeout=timeout)
        except BaseException as exc:
            with self._lock:
                rec.exit_state = WorkerExitState.JOIN_FAILED
                rec.join_error = f"{type(exc).__name__}: {exc}"
            return WorkerJoinResult(
                worker_id=worker_id,
                exit_state=WorkerExitState.JOIN_FAILED,
                status_code="WORKER_JOIN_FAILED",
                is_alive=rec.thread.is_alive() if rec.thread is not None else None,
                worker_error=rec.worker_error,
                join_error=rec.join_error,
            )

        alive_now = bool(rec.thread.is_alive())
        with self._lock:
            if alive_now:
                rec.exit_state = WorkerExitState.ALIVE
                return WorkerJoinResult(
                    worker_id=worker_id,
                    exit_state=WorkerExitState.ALIVE,
                    status_code="WORKER_STILL_RUNNING",
                    is_alive=True,
                    worker_error=rec.worker_error,
                )
            rec.active = False
            rec.exit_state = WorkerExitState.JOINED
            return WorkerJoinResult(
                worker_id=worker_id,
                exit_state=WorkerExitState.JOINED,
                status_code="WORKER_EXITED_WITH_ERROR" if rec.worker_error else "WORKER_JOINED",
                is_alive=False,
                worker_error=rec.worker_error,
            )

    def inspect_state(self) -> Dict[str, Any]:
        """Returns a thread-safe, fail-closed snapshot of all managed workers."""
        with self._lock:
            if self._force_unknown_state:
                return {
                    "state_trusted": False,
                    "all_joined": False,
                    "status": "WORKER_STATE_UNKNOWN",
                    "reason": self._state_corrupted_reason or "unknown_worker_state",
                    "alive_workers": [],
                    "join_failed_workers": [],
                    "errored_workers": [],
                    "total_registered": len(self._records),
                }
            if self._state_corrupted:
                return {
                    "state_trusted": False,
                    "all_joined": False,
                    "status": "WORKER_REGISTRY_INCONSISTENT",
                    "reason": self._state_corrupted_reason,
                    "alive_workers": [],
                    "join_failed_workers": [],
                    "errored_workers": [],
                    "total_registered": len(self._records),
                }

            alive_workers: List[str] = []
            join_failed_workers: List[str] = []
            unjoined_workers: List[str] = []
            errored_workers: List[Dict[str, Any]] = []
            inconsistent_workers: List[str] = []

            for wid, rec in self._records.items():
                if rec.thread is None:
                    inconsistent_workers.append(wid)
                    continue
                is_alive = bool(rec.thread.is_alive())
                if is_alive and not rec.active:
                    # Thread still running despite active flag cleared -> inconsistent
                    inconsistent_workers.append(wid)
                if is_alive or rec.active:
                    alive_workers.append(wid)
                if rec.exit_state == WorkerExitState.JOIN_FAILED:
                    join_failed_workers.append(wid)
                elif rec.exit_state != WorkerExitState.JOINED and not is_alive:
                    # Exited without explicit join confirmation -> still requires join or considered unverified
                    unjoined_workers.append(wid)
                if rec.worker_error is not None:
                    errored_workers.append({"worker_id": wid, "error": rec.worker_error})

            if inconsistent_workers:
                return {
                    "state_trusted": False,
                    "all_joined": False,
                    "status": "WORKER_REGISTRY_INCONSISTENT",
                    "reason": f"inconsistent_workers:{inconsistent_workers}",
                    "alive_workers": alive_workers,
                    "join_failed_workers": join_failed_workers,
                    "unjoined_workers": unjoined_workers,
                    "errored_workers": errored_workers,
                    "total_registered": len(self._records),
                }

            if alive_workers:
                status = "WORKER_STILL_RUNNING"
            elif join_failed_workers:
                status = "WORKER_JOIN_FAILED"
            elif unjoined_workers:
                status = "WORKER_NOT_JOINED"
            else:
                status = "ALL_WORKERS_JOINED"

            all_joined = (
                len(alive_workers) == 0
                and len(join_failed_workers) == 0
                and len(unjoined_workers) == 0
            )
            return {
                "state_trusted": True,
                "all_joined": all_joined,
                "status": status,
                "reason": None if all_joined else status,
                "alive_workers": alive_workers,
                "join_failed_workers": join_failed_workers,
                "unjoined_workers": unjoined_workers,
                "errored_workers": errored_workers,
                "total_registered": len(self._records),
            }
