"""Managed worker registry with explicit 5-state exit classification & deadlock-free lock order (Phase 2.5.5-R3.1.2)."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import threading
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

from .cleanup_state_machine import OrderedRLock


class WorkerAdmissionError(RuntimeError):
    """Raised when a caller attempts to launch a managed worker while a cleanup boundary is active."""


class WorkerExitState(str, Enum):
    JOINED_SUCCESSFULLY = "JOINED_SUCCESSFULLY"
    JOINED_WITH_EXCEPTION = "JOINED_WITH_EXCEPTION"
    ALIVE = "ALIVE"
    JOIN_FAILED = "JOIN_FAILED"
    UNKNOWN = "UNKNOWN"


@dataclass
class ManagedWorkerRecord:
    worker_id: str
    name: str
    thread: threading.Thread
    started_at_monotonic: float
    exit_state: WorkerExitState = WorkerExitState.ALIVE
    completed_cleanly: bool = False
    exception_recorded: bool = False
    exception_type: Optional[str] = None
    exception_summary: Optional[str] = None
    missing_exception_info: bool = False
    join_error: Optional[str] = None
    joined: bool = False
    unregistered_improperly: bool = False


@dataclass(frozen=True)
class WorkerJoinResult:
    worker_id: str
    exit_state: WorkerExitState
    status_code: str
    is_alive: bool
    worker_exception_type: Optional[str]
    worker_exception_summary: Optional[str]
    may_have_unfinished_cuda_ops: bool
    join_error: Optional[str]


class ManagedWorkerRegistry:
    """Deadlock-free worker registry (Level 2b lock; zero test injection, sealed, protected attrs)."""

    _PROTECTED_ATTRS = frozenset(
        {
            "_lock",
            "_coordinator",
            "_workers",
            "_counter",
            "_admission_blocked",
            "_block_reason",
            "_version",
            "_state_trusted",
            "_untrusted_reason",
            "_initialized",
        }
    )

    def __init_subclass__(cls, **kwargs: Any) -> None:
        raise TypeError(f"ManagedWorkerRegistry is sealed and cannot be subclassed ({cls.__name__})")

    def __init__(self) -> None:
        object.__setattr__(self, "_initialized", False)
        object.__setattr__(self, "_lock", OrderedRLock(level=2, name="ManagedWorkerRegistry._lock"))
        object.__setattr__(self, "_coordinator", None)
        object.__setattr__(self, "_workers", {})
        object.__setattr__(self, "_counter", 0)
        object.__setattr__(self, "_admission_blocked", False)
        object.__setattr__(self, "_block_reason", None)
        object.__setattr__(self, "_version", 0)
        object.__setattr__(self, "_state_trusted", True)
        object.__setattr__(self, "_untrusted_reason", None)
        object.__setattr__(self, "_initialized", True)

    def __setattr__(self, name: str, value: Any) -> None:
        if name in self._PROTECTED_ATTRS:
            raise AttributeError(f"ManagedWorkerRegistry.{name} is protected and cannot be modified directly")
        object.__setattr__(self, name, value)

    def __delattr__(self, name: str) -> None:
        if name in self._PROTECTED_ATTRS:
            raise AttributeError(f"ManagedWorkerRegistry.{name} is protected and cannot be deleted")
        object.__delattr__(self, name)

    def bind_coordinator(self, coordinator: Any) -> None:
        object.__setattr__(self, "_coordinator", coordinator)

    @property
    def version(self) -> int:
        with self._lock.hold():
            return self._version

    @property
    def admission_blocked(self) -> bool:
        with self._lock.hold():
            return self._admission_blocked

    def block_new_workers(self, reason: str = "clear_boundary_active") -> None:
        with self._lock.hold():
            object.__setattr__(self, "_admission_blocked", True)
            object.__setattr__(self, "_block_reason", reason)

    def unblock_new_workers(self) -> None:
        with self._lock.hold():
            object.__setattr__(self, "_admission_blocked", False)
            object.__setattr__(self, "_block_reason", None)

    def _run_coordinated(self, fn: Callable[[], Any], mutation_event: Optional[str] = None) -> Any:
        if self._coordinator is not None:
            return self._coordinator.run_coordinated_mutation(fn, mutation_event=mutation_event)
        return fn()

    def start_managed_worker(
        self,
        target: Callable[[], Any],
        *,
        name: str = "managed_cuda_worker",
        daemon: bool = True,
    ) -> Tuple[str, threading.Thread]:
        worker_id_holder: List[str] = []
        rec_holder: List[ManagedWorkerRecord] = []

        def _wrapped() -> None:
            exc_caught: Optional[BaseException] = None
            try:
                target()
            except BaseException as exc:
                exc_caught = exc

            def _record_exit() -> None:
                with self._lock.hold():
                    wid = worker_id_holder[0]
                    rec = self._workers.get(wid)
                    if rec is None:
                        object.__setattr__(self, "_state_trusted", False)
                        object.__setattr__(self, "_untrusted_reason", f"worker_missing_on_exit:{wid}")
                        object.__setattr__(self, "_version", self._version + 1)
                        return
                    if exc_caught is not None:
                        rec.completed_cleanly = False
                        rec.exception_recorded = True
                        rec.exception_type = type(exc_caught).__name__
                        rec.exception_summary = str(exc_caught)[:200]
                        if rec.joined:
                            rec.exit_state = WorkerExitState.JOINED_WITH_EXCEPTION
                    else:
                        rec.completed_cleanly = True
                        rec.exception_recorded = False
                        if rec.joined:
                            rec.exit_state = WorkerExitState.JOINED_SUCCESSFULLY
                    object.__setattr__(self, "_version", self._version + 1)

            self._run_coordinated(_record_exit, mutation_event="worker_exited")

        def _register_and_start() -> Tuple[str, threading.Thread]:
            with self._lock.hold():
                if self._admission_blocked:
                    raise WorkerAdmissionError(
                        f"ManagedWorkerRegistry admission blocked ({self._block_reason}): cannot start '{name}'"
                    )
                object.__setattr__(self, "_counter", self._counter + 1)
                wid = f"worker-{self._counter}"
                worker_id_holder.append(wid)
                t = threading.Thread(target=_wrapped, name=f"{name}_{wid}", daemon=daemon)
                rec = ManagedWorkerRecord(
                    worker_id=wid,
                    name=name,
                    thread=t,
                    started_at_monotonic=time.monotonic(),
                    exit_state=WorkerExitState.ALIVE,
                )
                self._workers[wid] = rec
                rec_holder.append(rec)
                object.__setattr__(self, "_version", self._version + 1)
                t.start()
                return wid, t

        return self._run_coordinated(_register_and_start, mutation_event="worker_started")

    def join_worker(
        self,
        worker_id: str,
        *,
        timeout: float = 60.0,
        join_fn_override: Optional[Callable[[threading.Thread, float], None]] = None,
    ) -> WorkerJoinResult:
        with self._lock.hold():
            rec = self._workers.get(worker_id)
            if rec is None:
                return WorkerJoinResult(
                    worker_id=worker_id,
                    exit_state=WorkerExitState.UNKNOWN,
                    status_code="WORKER_UNKNOWN",
                    is_alive=True,
                    worker_exception_type=None,
                    worker_exception_summary=None,
                    may_have_unfinished_cuda_ops=True,
                    join_error=f"unknown_worker_id:{worker_id}",
                )
            thread_obj = rec.thread

        join_exc: Optional[BaseException] = None
        try:
            if join_fn_override is not None:
                join_fn_override(thread_obj, float(timeout))
            else:
                thread_obj.join(timeout=float(timeout))
        except BaseException as exc:
            join_exc = exc

        def _finalize_join() -> WorkerJoinResult:
            with self._lock.hold():
                r = self._workers.get(worker_id)
                if r is None:
                    object.__setattr__(self, "_state_trusted", False)
                    object.__setattr__(self, "_untrusted_reason", f"worker_removed_during_join:{worker_id}")
                    object.__setattr__(self, "_version", self._version + 1)
                    return WorkerJoinResult(
                        worker_id=worker_id,
                        exit_state=WorkerExitState.UNKNOWN,
                        status_code="WORKER_UNKNOWN",
                        is_alive=True,
                        worker_exception_type=None,
                        worker_exception_summary=None,
                        may_have_unfinished_cuda_ops=True,
                        join_error="worker_removed_during_join",
                    )

                still_alive = r.thread.is_alive()
                if join_exc is not None:
                    r.joined = False
                    r.join_error = f"{type(join_exc).__name__}: {join_exc}"
                    r.exit_state = WorkerExitState.JOIN_FAILED
                    object.__setattr__(self, "_version", self._version + 1)
                    return WorkerJoinResult(
                        worker_id=worker_id,
                        exit_state=WorkerExitState.JOIN_FAILED,
                        status_code="WORKER_JOIN_FAILED",
                        is_alive=still_alive,
                        worker_exception_type=r.exception_type,
                        worker_exception_summary=r.exception_summary,
                        may_have_unfinished_cuda_ops=True,
                        join_error=r.join_error,
                    )

                if still_alive:
                    r.joined = False
                    r.exit_state = WorkerExitState.ALIVE
                    object.__setattr__(self, "_version", self._version + 1)
                    return WorkerJoinResult(
                        worker_id=worker_id,
                        exit_state=WorkerExitState.ALIVE,
                        status_code="WORKER_STILL_ALIVE_TIMEOUT",
                        is_alive=True,
                        worker_exception_type=r.exception_type,
                        worker_exception_summary=r.exception_summary,
                        may_have_unfinished_cuda_ops=True,
                        join_error=f"join_timeout_after_{timeout}s",
                    )

                r.joined = True
                if r.missing_exception_info or r.unregistered_improperly:
                    r.exit_state = WorkerExitState.UNKNOWN
                    object.__setattr__(self, "_version", self._version + 1)
                    return WorkerJoinResult(
                        worker_id=worker_id,
                        exit_state=WorkerExitState.UNKNOWN,
                        status_code="WORKER_STATE_UNKNOWN",
                        is_alive=False,
                        worker_exception_type=r.exception_type,
                        worker_exception_summary=r.exception_summary,
                        may_have_unfinished_cuda_ops=True,
                        join_error="missing_exception_info_or_improper_unreg",
                    )
                if r.exception_recorded:
                    r.exit_state = WorkerExitState.JOINED_WITH_EXCEPTION
                    object.__setattr__(self, "_version", self._version + 1)
                    return WorkerJoinResult(
                        worker_id=worker_id,
                        exit_state=WorkerExitState.JOINED_WITH_EXCEPTION,
                        status_code="WORKER_JOINED_WITH_EXCEPTION",
                        is_alive=False,
                        worker_exception_type=r.exception_type,
                        worker_exception_summary=r.exception_summary,
                        may_have_unfinished_cuda_ops=True,
                        join_error=None,
                    )
                if r.completed_cleanly:
                    r.exit_state = WorkerExitState.JOINED_SUCCESSFULLY
                    object.__setattr__(self, "_version", self._version + 1)
                    return WorkerJoinResult(
                        worker_id=worker_id,
                        exit_state=WorkerExitState.JOINED_SUCCESSFULLY,
                        status_code="WORKER_JOINED_SUCCESSFULLY",
                        is_alive=False,
                        worker_exception_type=None,
                        worker_exception_summary=None,
                        may_have_unfinished_cuda_ops=False,
                        join_error=None,
                    )
                r.exit_state = WorkerExitState.UNKNOWN
                object.__setattr__(self, "_version", self._version + 1)
                return WorkerJoinResult(
                    worker_id=worker_id,
                    exit_state=WorkerExitState.UNKNOWN,
                    status_code="WORKER_EXIT_OUTCOME_UNKNOWN",
                    is_alive=False,
                    worker_exception_type=r.exception_type,
                    worker_exception_summary=r.exception_summary,
                    may_have_unfinished_cuda_ops=True,
                    join_error="exit_outcome_not_recorded",
                )

        return self._run_coordinated(_finalize_join, mutation_event="worker_joined")

    def inspect_state(self) -> Dict[str, Any]:
        with self._lock.hold():
            if not self._state_trusted:
                return {
                    "state_trusted": False,
                    "all_workers_safe": False,
                    "all_joined": False,
                    "status": "WORKER_REGISTRY_UNTRUSTED",
                    "reason": self._untrusted_reason or "worker_registry_untrusted",
                    "alive_workers": [],
                    "join_failed_workers": [],
                    "errored_workers": [],
                    "unjoined_workers": [],
                    "unknown_workers": [],
                    "version": self._version,
                    "total_registered": len(self._workers),
                }

            alive_workers: List[str] = []
            join_failed_workers: List[str] = []
            errored_workers: List[Dict[str, Any]] = []
            unjoined_workers: List[str] = []
            unknown_workers: List[str] = []

            for wid, rec in self._workers.items():
                if rec.unregistered_improperly or rec.missing_exception_info:
                    unknown_workers.append(wid)
                    continue
                if rec.thread.is_alive():
                    alive_workers.append(wid)
                    continue
                if rec.exit_state == WorkerExitState.JOIN_FAILED:
                    join_failed_workers.append(wid)
                elif rec.exit_state == WorkerExitState.JOINED_WITH_EXCEPTION or rec.exception_recorded:
                    errored_workers.append(
                        {
                            "worker_id": wid,
                            "exception_type": rec.exception_type,
                            "exception_summary": rec.exception_summary,
                            "may_have_unfinished_cuda_ops": True,
                        }
                    )
                elif not rec.joined:
                    unjoined_workers.append(wid)
                elif rec.exit_state != WorkerExitState.JOINED_SUCCESSFULLY or not rec.completed_cleanly:
                    unknown_workers.append(wid)

            all_safe = (
                len(alive_workers) == 0
                and len(join_failed_workers) == 0
                and len(errored_workers) == 0
                and len(unjoined_workers) == 0
                and len(unknown_workers) == 0
            )
            if alive_workers:
                status, reason = "WORKER_ALIVE", f"alive_workers={alive_workers}"
            elif join_failed_workers:
                status, reason = "WORKER_JOIN_FAILED", f"join_failed_workers={join_failed_workers}"
            elif errored_workers:
                status, reason = "WORKER_JOINED_WITH_EXCEPTION", f"errored_workers={[w['worker_id'] for w in errored_workers]}"
            elif unjoined_workers:
                status, reason = "WORKER_UNJOINED", f"unjoined_workers={unjoined_workers}"
            elif unknown_workers:
                status, reason = "WORKER_STATE_UNKNOWN", f"unknown_workers={unknown_workers}"
            else:
                status, reason = "ALL_WORKERS_SAFE", None

            return {
                "state_trusted": True,
                "all_workers_safe": all_safe,
                "all_joined": all_safe,
                "status": status,
                "reason": reason,
                "alive_workers": alive_workers,
                "join_failed_workers": join_failed_workers,
                "errored_workers": errored_workers,
                "unjoined_workers": unjoined_workers,
                "unknown_workers": unknown_workers,
                "version": self._version,
                "total_registered": len(self._workers),
            }
