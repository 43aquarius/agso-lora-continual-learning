"""Deadlock-free ManagedWorkerRegistry with explicit 5-state worker safety semantics (Phase 2.5.5-R3.1.1).

Fixes Problem C (errored worker threads misclassified as safe) and Problem D (removes callbacks under lock).
Lock order invariant:
  - If bound to a coordinator, acquires Level 1 (_coord_lock) BEFORE Level 2b (WorkerRegistry._lock).
  - Never invokes any external callback while holding Level 2b (_lock).
"""

from dataclasses import dataclass, field
from enum import Enum
import threading
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

from .cleanup_state_machine import OrderedRLock


class WorkerExitState(str, Enum):
    JOINED_SUCCESSFULLY = "JOINED_SUCCESSFULLY"
    JOINED_WITH_EXCEPTION = "JOINED_WITH_EXCEPTION"
    ALIVE = "ALIVE"
    JOIN_FAILED = "JOIN_FAILED"
    UNKNOWN = "UNKNOWN"


class WorkerAdmissionError(RuntimeError):
    """Raised when a new worker tries to start while a cleanup boundary is active."""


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
    worker_exception_type: Optional[str] = None
    worker_exception_summary: Optional[str] = None
    may_have_unfinished_cuda_ops: bool = False
    join_error: Optional[str] = None


@dataclass
class WorkerJoinResult:
    worker_id: str
    exit_state: WorkerExitState
    status_code: str
    is_alive: Optional[bool]
    worker_exception_type: Optional[str] = None
    worker_exception_summary: Optional[str] = None
    may_have_unfinished_cuda_ops: bool = False
    join_error: Optional[str] = None


class ManagedWorkerRegistry:
    """Tracks managed Python worker threads with strict 5-state safety & zero callbacks under lock."""

    def __init__(self) -> None:
        self._lock = OrderedRLock(level=2, name="ManagedWorkerRegistry._lock")
        self._coordinator_hook: Optional[Any] = None  # Bound BoundaryManager (acquires Level 1 first)
        self._records: Dict[str, ManagedWorkerRecord] = {}
        self._counter = 0
        self._version = 0
        self._admission_blocked = False
        self._admission_block_reason = ""
        self._state_corrupted = False
        self._state_corrupted_reason = ""
        self._force_unknown_state = False
        self._improperly_unregistered: List[str] = []

    def bind_coordinator(self, coordinator: Any) -> None:
        with self._lock.hold():
            self._coordinator_hook = coordinator

    @property
    def version(self) -> int:
        with self._lock.hold():
            return self._version

    def _run_with_coord_lock(self, fn: Callable[[], Any], mutation_event: Optional[str] = None) -> Any:
        """Enforces strict Level 1 -> Level 2 lock order when bound to a coordinator."""
        coord = self._coordinator_hook
        if coord is not None:
            return coord.run_coordinated_mutation(fn, mutation_event)
        return fn()

    def block_new_workers(self, reason: str = "clear_boundary_active") -> None:
        with self._lock.hold():
            self._admission_blocked = True
            self._admission_block_reason = reason

    def unblock_new_workers(self) -> None:
        with self._lock.hold():
            self._admission_blocked = False
            self._admission_block_reason = ""

    def inject_unknown_state(self, enabled: bool = True, reason: str = "injected_unknown_worker_state") -> None:
        def _op() -> None:
            with self._lock.hold():
                self._force_unknown_state = bool(enabled)
                self._state_corrupted_reason = reason if enabled else ""
                self._version += 1
        self._run_with_coord_lock(_op, "worker_unknown_state_injected")

    def inject_inconsistent_state(self, worker_id: str = "ghost_worker") -> None:
        def _op() -> None:
            with self._lock.hold():
                self._state_corrupted = True
                self._state_corrupted_reason = f"inconsistent_record:{worker_id}"
                self._version += 1
        self._run_with_coord_lock(_op, f"worker_inconsistent:{worker_id}")

    def inject_missing_exception_info(self, worker_id: str) -> None:
        """Simulates a worker marked JOINED_WITH_EXCEPTION whose exception details were lost."""
        def _op() -> None:
            with self._lock.hold():
                rec = self._records.get(worker_id)
                if rec is not None:
                    rec.exit_state = WorkerExitState.JOINED_WITH_EXCEPTION
                    rec.worker_exception_type = None
                    rec.worker_exception_summary = None
                    rec.may_have_unfinished_cuda_ops = True
                    self._version += 1
        self._run_with_coord_lock(_op, f"worker_missing_exc_info:{worker_id}")

    def force_unregister_worker_unsafe(self, worker_id: str) -> None:
        """Simulates an errored or live worker being improperly removed from registry."""
        def _op() -> None:
            with self._lock.hold():
                rec = self._records.pop(worker_id, None)
                if rec is not None and (rec.exit_state != WorkerExitState.JOINED_SUCCESSFULLY or rec.active):
                    self._improperly_unregistered.append(worker_id)
                    self._state_corrupted = True
                    self._state_corrupted_reason = f"improperly_unregistered_worker:{worker_id}"
                self._version += 1
        self._run_with_coord_lock(_op, f"worker_improperly_unregistered:{worker_id}")

    def start_managed_worker(
        self,
        target: Callable[[], Any],
        *,
        name: str = "managed_cuda_worker",
        daemon: bool = True,
    ) -> Tuple[str, threading.Thread]:
        """Registers and starts a worker thread under strict Level 1 -> Level 2 lock order."""
        def _register() -> Tuple[str, ManagedWorkerRecord]:
            with self._lock.hold():
                if self._admission_blocked:
                    raise WorkerAdmissionError(
                        f"Cannot launch managed worker '{name}' while admission is blocked: {self._admission_block_reason}"
                    )
                self._counter += 1
                worker_id = f"worker-{self._counter}"
                rec = ManagedWorkerRecord(
                    worker_id=worker_id,
                    name=name,
                    active=True,
                    exit_state=WorkerExitState.ALIVE,
                )
                self._records[worker_id] = rec
                self._version += 1
                return worker_id, rec

        worker_id, rec = self._run_with_coord_lock(_register, "worker_registered")
        started_evt = threading.Event()

        def _wrapped() -> None:
            with self._lock.hold():
                rec.thread_ident = threading.get_ident()
            started_evt.set()
            exc_type: Optional[str] = None
            exc_summary: Optional[str] = None
            try:
                target()
            except BaseException as exc:
                exc_type = type(exc).__name__
                exc_summary = str(exc)
            finally:
                def _mark_exit() -> None:
                    with self._lock.hold():
                        rec.active = False
                        rec.finished_at = time.monotonic()
                        if exc_type is not None:
                            rec.worker_exception_type = exc_type
                            rec.worker_exception_summary = exc_summary
                            rec.may_have_unfinished_cuda_ops = True
                        self._version += 1
                # Acquires Level 1 -> Level 2 cleanly (never Level 2 -> Level 1!)
                self._run_with_coord_lock(_mark_exit, f"worker_exited:{worker_id}")

        t = threading.Thread(target=_wrapped, name=f"{name}_{worker_id}", daemon=daemon)
        with self._lock.hold():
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
        with self._lock.hold():
            rec = self._records.get(worker_id)
            thread_obj = rec.thread if rec is not None else None

        if rec is None or thread_obj is None:
            return WorkerJoinResult(
                worker_id=worker_id,
                exit_state=WorkerExitState.UNKNOWN,
                status_code="WORKER_STATE_UNKNOWN",
                is_alive=None,
                join_error="worker_not_found_in_registry",
            )

        try:
            if join_fn_override is not None:
                join_fn_override(thread_obj, timeout)
            else:
                thread_obj.join(timeout=timeout)
        except BaseException as exc:
            err_msg = f"{type(exc).__name__}: {exc}"
            def _mark_join_failed() -> WorkerJoinResult:
                with self._lock.hold():
                    rec.exit_state = WorkerExitState.JOIN_FAILED
                    rec.join_error = err_msg
                    rec.may_have_unfinished_cuda_ops = True
                    self._version += 1
                    return WorkerJoinResult(
                        worker_id=worker_id,
                        exit_state=WorkerExitState.JOIN_FAILED,
                        status_code="WORKER_JOIN_FAILED",
                        is_alive=bool(thread_obj.is_alive()),
                        worker_exception_type=rec.worker_exception_type,
                        worker_exception_summary=rec.worker_exception_summary,
                        may_have_unfinished_cuda_ops=True,
                        join_error=err_msg,
                    )
            return self._run_with_coord_lock(_mark_join_failed, f"worker_join_failed:{worker_id}")

        alive_now = bool(thread_obj.is_alive())
        def _finalize_join() -> WorkerJoinResult:
            with self._lock.hold():
                if alive_now:
                    rec.exit_state = WorkerExitState.ALIVE
                    rec.may_have_unfinished_cuda_ops = True
                    self._version += 1
                    return WorkerJoinResult(
                        worker_id=worker_id,
                        exit_state=WorkerExitState.ALIVE,
                        status_code="WORKER_STILL_RUNNING",
                        is_alive=True,
                        worker_exception_type=rec.worker_exception_type,
                        worker_exception_summary=rec.worker_exception_summary,
                        may_have_unfinished_cuda_ops=True,
                    )
                rec.active = False
                if rec.worker_exception_type is not None or rec.may_have_unfinished_cuda_ops:
                    rec.exit_state = WorkerExitState.JOINED_WITH_EXCEPTION
                    self._version += 1
                    return WorkerJoinResult(
                        worker_id=worker_id,
                        exit_state=WorkerExitState.JOINED_WITH_EXCEPTION,
                        status_code="WORKER_JOINED_WITH_EXCEPTION",
                        is_alive=False,
                        worker_exception_type=rec.worker_exception_type,
                        worker_exception_summary=rec.worker_exception_summary,
                        may_have_unfinished_cuda_ops=True,
                    )
                rec.exit_state = WorkerExitState.JOINED_SUCCESSFULLY
                self._version += 1
                return WorkerJoinResult(
                    worker_id=worker_id,
                    exit_state=WorkerExitState.JOINED_SUCCESSFULLY,
                    status_code="WORKER_JOINED_SUCCESSFULLY",
                    is_alive=False,
                    may_have_unfinished_cuda_ops=False,
                )

        return self._run_with_coord_lock(_finalize_join, f"worker_joined:{worker_id}")

    def inspect_state(self) -> Dict[str, Any]:
        """Strict fail-closed worker safety audit.

        Any ALIVE, JOIN_FAILED, JOINED_WITH_EXCEPTION, UNKNOWN, unjoined, or
        improperly unregistered worker forces `all_workers_safe = False`.
        """
        with self._lock.hold():
            if self._force_unknown_state:
                return {
                    "state_trusted": False,
                    "all_workers_safe": False,
                    "all_joined": False,
                    "status": "WORKER_STATE_UNKNOWN",
                    "reason": self._state_corrupted_reason or "unknown_worker_state",
                    "alive_workers": [],
                    "join_failed_workers": [],
                    "errored_workers": [],
                    "unjoined_workers": [],
                    "unknown_workers": [],
                    "version": self._version,
                    "total_registered": len(self._records),
                }
            if self._state_corrupted:
                return {
                    "state_trusted": False,
                    "all_workers_safe": False,
                    "all_joined": False,
                    "status": "WORKER_REGISTRY_INCONSISTENT",
                    "reason": self._state_corrupted_reason,
                    "alive_workers": [],
                    "join_failed_workers": [],
                    "errored_workers": [],
                    "unjoined_workers": [],
                    "unknown_workers": [],
                    "improperly_unregistered": list(self._improperly_unregistered),
                    "version": self._version,
                    "total_registered": len(self._records),
                }

            alive_workers: List[str] = []
            join_failed_workers: List[str] = []
            errored_workers: List[Dict[str, Any]] = []
            unjoined_workers: List[str] = []
            unknown_workers: List[str] = []
            inconsistent_workers: List[str] = []

            for wid, rec in self._records.items():
                if rec.thread is None:
                    inconsistent_workers.append(wid)
                    continue
                is_alive = bool(rec.thread.is_alive())
                if is_alive and not rec.active:
                    inconsistent_workers.append(wid)
                if is_alive or rec.active:
                    alive_workers.append(wid)
                if rec.exit_state == WorkerExitState.JOIN_FAILED:
                    join_failed_workers.append(wid)
                elif rec.exit_state == WorkerExitState.UNKNOWN:
                    unknown_workers.append(wid)
                elif (
                    rec.exit_state == WorkerExitState.JOINED_WITH_EXCEPTION
                    or rec.worker_exception_type is not None
                    or rec.may_have_unfinished_cuda_ops
                ):
                    errored_workers.append({
                        "worker_id": wid,
                        "exception_type": rec.worker_exception_type or "MISSING_EXCEPTION_INFO",
                        "exception_summary": rec.worker_exception_summary or "missing_exception_summary",
                        "may_have_unfinished_cuda_ops": True,
                    })
                elif rec.exit_state != WorkerExitState.JOINED_SUCCESSFULLY and not is_alive:
                    unjoined_workers.append(wid)

            if inconsistent_workers:
                return {
                    "state_trusted": False,
                    "all_workers_safe": False,
                    "all_joined": False,
                    "status": "WORKER_REGISTRY_INCONSISTENT",
                    "reason": f"inconsistent_workers:{inconsistent_workers}",
                    "alive_workers": alive_workers,
                    "join_failed_workers": join_failed_workers,
                    "errored_workers": errored_workers,
                    "unjoined_workers": unjoined_workers,
                    "unknown_workers": unknown_workers,
                    "version": self._version,
                    "total_registered": len(self._records),
                }

            if alive_workers:
                status = "WORKER_STILL_RUNNING"
            elif join_failed_workers:
                status = "WORKER_JOIN_FAILED"
            elif unknown_workers:
                status = "WORKER_STATE_UNKNOWN"
            elif errored_workers:
                status = "WORKER_JOINED_WITH_EXCEPTION"
            elif unjoined_workers:
                status = "WORKER_NOT_JOINED"
            else:
                status = "ALL_WORKERS_JOINED_SUCCESSFULLY"

            all_safe = (
                len(alive_workers) == 0
                and len(join_failed_workers) == 0
                and len(unknown_workers) == 0
                and len(errored_workers) == 0
                and len(unjoined_workers) == 0
            )
            return {
                "state_trusted": True,
                "all_workers_safe": all_safe,
                "all_joined": all_safe,
                "status": status,
                "reason": None if all_safe else status,
                "alive_workers": alive_workers,
                "join_failed_workers": join_failed_workers,
                "errored_workers": errored_workers,
                "unjoined_workers": unjoined_workers,
                "unknown_workers": unknown_workers,
                "version": self._version,
                "total_registered": len(self._records),
            }
