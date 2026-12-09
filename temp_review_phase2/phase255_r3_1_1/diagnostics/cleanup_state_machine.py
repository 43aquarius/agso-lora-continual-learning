"""Explicit cleanup state machine and lock-order-enforcing OrderedLock (Phase 2.5.5-R3.1.1).

Strict global lock hierarchy:
  Level 1: BoundaryManager._coord_lock
  Level 2: Leaf locks (TransactionCoordinator, ManagedWorkerRegistry, ManagedStreamRegistry, CleanupStateMachine)
Any attempt to acquire a lock of level <= currently held non-reentrant level raises LockOrderViolationError.
"""

from contextlib import contextmanager
from dataclasses import dataclass
from enum import Enum
import threading
import time
from typing import Dict, Iterator, List, Optional, Set, Tuple


class LockOrderViolationError(RuntimeError):
    """Raised immediately if any thread violates the strict global lock hierarchy."""


class LockAcquisitionTimeoutError(TimeoutError):
    """Raised when acquiring the coordinator lock exceeds its configured timeout."""


_tls = threading.local()


def _held_stack() -> List[Tuple[int, str, int]]:
    stack = getattr(_tls, "held_locks", None)
    if stack is None:
        stack = []
        _tls.held_locks = stack
    return stack


class OrderedRLock:
    """Reentrant lock with strict global lock-level verification and optional timeout."""

    def __init__(self, level: int, name: str) -> None:
        self.level = int(level)
        self.name = str(name)
        self._lock = threading.RLock()

    def acquire(self, timeout: Optional[float] = None) -> bool:
        stack = _held_stack()
        # Allow re-entrant acquisition of the exact same lock instance (id(self)).
        # Reject acquiring any different lock with level <= highest currently held level.
        same_lock_held = any(lock_id == id(self) for _, _, lock_id in stack)
        if not same_lock_held and stack:
            max_level, max_name, _ = max(stack, key=lambda x: x[0])
            if self.level <= max_level:
                raise LockOrderViolationError(
                    f"Lock order violation: attempted to acquire {self.name} (level {self.level}) "
                    f"while holding {max_name} (level {max_level})"
                )

        if timeout is None:
            ok = self._lock.acquire()
        else:
            ok = self._lock.acquire(timeout=float(timeout))
        if ok:
            stack.append((self.level, self.name, id(self)))
        return ok

    def release(self) -> None:
        stack = _held_stack()
        # Remove the most recent entry for this lock
        for idx in range(len(stack) - 1, -1, -1):
            if stack[idx][2] == id(self):
                stack.pop(idx)
                break
        self._lock.release()

    @contextmanager
    def hold(self, timeout: Optional[float] = None) -> Iterator[None]:
        if not self.acquire(timeout=timeout):
            raise LockAcquisitionTimeoutError(f"Timed out acquiring lock {self.name} after {timeout}s")
        try:
            yield
        finally:
            self.release()

    def is_held_by_current_thread(self) -> bool:
        return any(lock_id == id(self) for _, _, lock_id in _held_stack())


class CleanupState(str, Enum):
    IDLE = "IDLE"
    ACQUIRING = "ACQUIRING"
    VALIDATING = "VALIDATING"
    QUIESCING = "QUIESCING"
    CRITICAL_SECTION = "CRITICAL_SECTION"
    CLEARING = "CLEARING"
    COMPLETED = "COMPLETED"
    ABORTED = "ABORTED"


ALLOWED_TRANSITIONS: Dict[CleanupState, Set[CleanupState]] = {
    CleanupState.IDLE: {CleanupState.ACQUIRING, CleanupState.ABORTED},
    CleanupState.ACQUIRING: {CleanupState.VALIDATING, CleanupState.ABORTED},
    CleanupState.VALIDATING: {CleanupState.QUIESCING, CleanupState.ABORTED},
    CleanupState.QUIESCING: {CleanupState.CRITICAL_SECTION, CleanupState.ABORTED},
    CleanupState.CRITICAL_SECTION: {CleanupState.CLEARING, CleanupState.ABORTED},
    CleanupState.CLEARING: {CleanupState.COMPLETED, CleanupState.ABORTED},
    CleanupState.COMPLETED: {CleanupState.IDLE},
    CleanupState.ABORTED: {CleanupState.IDLE},
}


@dataclass(frozen=True)
class StateTransitionRecord:
    timestamp_monotonic: float
    from_state: str
    to_state: str
    reason: str


class CleanupStateMachine:
    """Enforces legal cleanup lifecycle transitions; any unknown/illegal state aborts fail-closed."""

    def __init__(self) -> None:
        self._lock = OrderedRLock(level=2, name="CleanupStateMachine._lock")
        self._state: CleanupState = CleanupState.IDLE
        self._history: List[StateTransitionRecord] = []

    @property
    def state(self) -> CleanupState:
        with self._lock.hold():
            return self._state

    def history(self) -> List[Dict[str, object]]:
        with self._lock.hold():
            return [
                {
                    "timestamp_monotonic": r.timestamp_monotonic,
                    "from": r.from_state,
                    "to": r.to_state,
                    "reason": r.reason,
                }
                for r in self._history
            ]

    def transition(self, target: object, reason: str = "") -> CleanupState:
        with self._lock.hold():
            if not isinstance(target, CleanupState):
                prev = self._state.value
                self._state = CleanupState.ABORTED
                self._history.append(
                    StateTransitionRecord(time.monotonic(), prev, CleanupState.ABORTED.value, f"unknown_target:{target!r}")
                )
                return self._state

            if target not in ALLOWED_TRANSITIONS.get(self._state, set()):
                prev = self._state.value
                self._state = CleanupState.ABORTED
                self._history.append(
                    StateTransitionRecord(
                        time.monotonic(),
                        prev,
                        CleanupState.ABORTED.value,
                        f"illegal_transition:{prev}->{target.value}:{reason}",
                    )
                )
                return self._state

            prev = self._state.value
            self._state = target
            self._history.append(StateTransitionRecord(time.monotonic(), prev, target.value, reason))
            return self._state

    def abort(self, reason: str) -> CleanupState:
        with self._lock.hold():
            prev = self._state.value
            if self._state != CleanupState.ABORTED:
                self._state = CleanupState.ABORTED
                self._history.append(StateTransitionRecord(time.monotonic(), prev, CleanupState.ABORTED.value, reason))
            return self._state

    def reset_to_idle(self, reason: str = "boundary_released") -> CleanupState:
        with self._lock.hold():
            prev = self._state.value
            if self._state in (CleanupState.COMPLETED, CleanupState.ABORTED):
                self._state = CleanupState.IDLE
                self._history.append(StateTransitionRecord(time.monotonic(), prev, CleanupState.IDLE.value, reason))
            return self._state
