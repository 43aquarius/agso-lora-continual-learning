"""Coordinator-owned cleanup state machine and lock-order-enforcing OrderedRLock (Phase 2.5.5-R3.1.2).

Strict global lock hierarchy:
  Level 1: BoundaryManager._coord_lock
  Level 2: Leaf locks (TransactionCoordinator, ManagedWorkerRegistry, ManagedStreamRegistry, CleanupStateMachine)

Ownership invariant (R3.1.2):
  Every mutating operation on a coordinator-bound CleanupStateMachine MUST verify that
  the calling thread currently holds Level 1 `owner_lock` (`_coord_lock`) BEFORE acquiring
  Level 2 `CleanupStateMachine._lock`. Calling any mutator without holding `owner_lock`
  raises `StateMachineOwnershipError` without modifying shared state.
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from enum import Enum
import threading
import time
from typing import Dict, Iterator, List, Optional, Set, Tuple


class LockOrderViolationError(RuntimeError):
    """Raised immediately if any thread violates the strict global lock hierarchy."""


class LockAcquisitionTimeoutError(TimeoutError):
    """Raised when acquiring a lock exceeds its configured timeout."""


class StateMachineOwnershipError(RuntimeError):
    """Raised when a thread attempts to mutate CleanupStateMachine without holding Level 1 _coord_lock."""


class InvalidStateTransitionError(RuntimeError):
    """Raised when a state machine transition fails or state is not the required expected state."""

    def __init__(self, message: str, current_state: str, expected_from: Optional[str] = None, target: Optional[str] = None) -> None:
        super().__init__(message)
        self.current_state = current_state
        self.expected_from = expected_from
        self.target = target


_tls = threading.local()


def _held_stack() -> List[Tuple[int, str, int]]:
    stack = getattr(_tls, "held_locks", None)
    if stack is None:
        stack = []
        _tls.held_locks = stack
    return stack


class OrderedRLock:
    """Reentrant lock with strict global lock-level verification and explicit timeout."""

    def __init__(self, level: int, name: str) -> None:
        self.level = int(level)
        self.name = str(name)
        self._lock = threading.RLock()

    def acquire(self, timeout: Optional[float] = None) -> bool:
        stack = _held_stack()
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
            ok = self._lock.acquire(timeout=max(0.0, float(timeout)))
        if ok:
            stack.append((self.level, self.name, id(self)))
        return ok

    def release(self) -> None:
        stack = _held_stack()
        found_idx = -1
        for idx in range(len(stack) - 1, -1, -1):
            if stack[idx][2] == id(self):
                found_idx = idx
                break
        if found_idx == -1:
            raise RuntimeError(f"Attempted to release unheld lock {self.name}")
        # Release underlying RLock first; only pop stack if underlying release succeeds
        self._lock.release()
        stack.pop(found_idx)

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

    def recursion_depth_for_current_thread(self) -> int:
        return sum(1 for _, _, lock_id in _held_stack() if lock_id == id(self))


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
    thread_ident: int
    from_state: str
    to_state: str
    reason: str


class CleanupStateMachine:
    """Coordinator-owned cleanup lifecycle state machine with fail-closed transition enforcement.

    Production instances MUST bind an `owner_lock` (Level 1 `_coord_lock`).
    Standalone unit tests must opt in explicitly via `standalone_test_mode=True`.
    """

    def __init__(
        self,
        *,
        owner_lock: Optional[OrderedRLock] = None,
        standalone_test_mode: bool = False,
    ) -> None:
        self._owner_lock: Optional[OrderedRLock] = owner_lock
        self._standalone_test_mode: bool = bool(standalone_test_mode)
        self._lock = OrderedRLock(level=2, name="CleanupStateMachine._lock")
        self._state: object = CleanupState.IDLE
        self._history: List[StateTransitionRecord] = []
        self._corrupted: bool = False

    def bind_owner_lock(self, owner_lock: OrderedRLock) -> None:
        """Bind Level 1 coordinator lock; permanently disables standalone_test_mode."""
        if not isinstance(owner_lock, OrderedRLock) or owner_lock.level != 1:
            raise ValueError("owner_lock must be a Level 1 OrderedRLock")
        self._owner_lock = owner_lock
        self._standalone_test_mode = False

    def _require_owner_lock(self, op_name: str) -> None:
        if self._owner_lock is not None:
            if not self._owner_lock.is_held_by_current_thread():
                raise StateMachineOwnershipError(
                    f"Thread {threading.current_thread().name} attempted {op_name}() on CleanupStateMachine "
                    f"without holding Level 1 owner lock {self._owner_lock.name}"
                )
            return
        if not self._standalone_test_mode:
            raise StateMachineOwnershipError(
                f"CleanupStateMachine.{op_name}() refused: no Level 1 owner_lock bound and standalone_test_mode=False"
            )

    @property
    def state(self) -> object:
        """Read-only snapshot (Level 2 lock only; safe without inverting lock order)."""
        with self._lock.hold():
            return self._state

    @property
    def is_corrupted(self) -> bool:
        with self._lock.hold():
            return self._corrupted or not isinstance(self._state, CleanupState)

    def history(self) -> List[Dict[str, object]]:
        """Read-only copy of transition history (Level 2 lock only)."""
        with self._lock.hold():
            return [
                {
                    "timestamp_monotonic": r.timestamp_monotonic,
                    "thread_ident": r.thread_ident,
                    "from": r.from_state,
                    "to": r.to_state,
                    "reason": r.reason,
                }
                for r in self._history
            ]

    def _state_str(self, val: object) -> str:
        return val.value if isinstance(val, CleanupState) else f"UNKNOWN({val!r})"

    def transition(self, target: object, reason: str = "") -> CleanupState:
        """Attempt transition; requires Level 1 owner lock. Any illegal/unknown target moves to ABORTED."""
        self._require_owner_lock("transition")
        tid = threading.get_ident()
        with self._lock.hold():
            prev_str = self._state_str(self._state)
            if not isinstance(self._state, CleanupState):
                self._corrupted = True
                self._state = CleanupState.ABORTED
                self._history.append(
                    StateTransitionRecord(time.monotonic(), tid, prev_str, CleanupState.ABORTED.value, f"corrupted_current_state:{reason}")
                )
                return CleanupState.ABORTED

            if not isinstance(target, CleanupState):
                self._state = CleanupState.ABORTED
                self._history.append(
                    StateTransitionRecord(time.monotonic(), tid, prev_str, CleanupState.ABORTED.value, f"unknown_target:{target!r}")
                )
                return CleanupState.ABORTED

            if target not in ALLOWED_TRANSITIONS.get(self._state, set()):
                self._state = CleanupState.ABORTED
                self._history.append(
                    StateTransitionRecord(
                        time.monotonic(),
                        tid,
                        prev_str,
                        CleanupState.ABORTED.value,
                        f"illegal_transition:{prev_str}->{target.value}:{reason}",
                    )
                )
                return CleanupState.ABORTED

            self._state = target
            self._history.append(StateTransitionRecord(time.monotonic(), tid, prev_str, target.value, reason))
            return target

    def transition_or_raise(self, expected_from: CleanupState, target: CleanupState, reason: str = "") -> CleanupState:
        """Strict checked transition used by all critical cleanup paths.

        Verifies owner lock, exact `expected_from` state, non-corrupted state, legal target,
        and post-transition equality with `target`. On any mismatch, transitions fail-closed
        to ABORTED and raises `InvalidStateTransitionError`.
        """
        self._require_owner_lock("transition_or_raise")
        tid = threading.get_ident()
        with self._lock.hold():
            cur = self._state
            cur_str = self._state_str(cur)
            if not isinstance(cur, CleanupState) or self._corrupted:
                self._corrupted = True
                self._state = CleanupState.ABORTED
                self._history.append(
                    StateTransitionRecord(time.monotonic(), tid, cur_str, CleanupState.ABORTED.value, f"corrupted_before_transition:{reason}")
                )
                raise InvalidStateTransitionError(
                    f"State machine corrupted/unknown ({cur_str}) before transition to {target!r}",
                    current_state=cur_str,
                    expected_from=expected_from.value if isinstance(expected_from, CleanupState) else str(expected_from),
                    target=target.value if isinstance(target, CleanupState) else str(target),
                )

            if not isinstance(expected_from, CleanupState) or cur != expected_from:
                self._state = CleanupState.ABORTED
                self._history.append(
                    StateTransitionRecord(
                        time.monotonic(),
                        tid,
                        cur_str,
                        CleanupState.ABORTED.value,
                        f"unexpected_from_state:expected={expected_from!r},actual={cur_str}:{reason}",
                    )
                )
                raise InvalidStateTransitionError(
                    f"Expected state {expected_from!r}, found {cur_str} (attempted -> {target!r})",
                    current_state=cur_str,
                    expected_from=expected_from.value if isinstance(expected_from, CleanupState) else str(expected_from),
                    target=target.value if isinstance(target, CleanupState) else str(target),
                )

            if not isinstance(target, CleanupState) or target not in ALLOWED_TRANSITIONS.get(cur, set()):
                self._state = CleanupState.ABORTED
                self._history.append(
                    StateTransitionRecord(
                        time.monotonic(),
                        tid,
                        cur_str,
                        CleanupState.ABORTED.value,
                        f"illegal_transition:{cur_str}->{target!r}:{reason}",
                    )
                )
                raise InvalidStateTransitionError(
                    f"Illegal state transition {cur_str} -> {target!r} ({reason})",
                    current_state=cur_str,
                    expected_from=expected_from.value,
                    target=target.value if isinstance(target, CleanupState) else str(target),
                )

            self._state = target
            self._history.append(StateTransitionRecord(time.monotonic(), tid, cur_str, target.value, reason))
            if self._state != target or self._state == CleanupState.ABORTED:
                raise InvalidStateTransitionError(
                    f"Post-transition invariant failed: expected {target.value}, got {self._state!r}",
                    current_state=self._state_str(self._state),
                    expected_from=expected_from.value,
                    target=target.value,
                )
            return target

    def assert_state_is(self, expected: CleanupState, reason: str = "") -> None:
        """Verify current state is exactly `expected` (not ABORTED/UNKNOWN); else abort & raise."""
        self._require_owner_lock("assert_state_is")
        tid = threading.get_ident()
        with self._lock.hold():
            cur = self._state
            cur_str = self._state_str(cur)
            if self._corrupted or not isinstance(cur, CleanupState) or cur != expected:
                self._state = CleanupState.ABORTED
                self._history.append(
                    StateTransitionRecord(
                        time.monotonic(),
                        tid,
                        cur_str,
                        CleanupState.ABORTED.value,
                        f"state_assertion_failed:expected={expected.value},actual={cur_str}:{reason}",
                    )
                )
                raise InvalidStateTransitionError(
                    f"State assertion failed ({reason}): expected {expected.value}, got {cur_str}",
                    current_state=cur_str,
                    expected_from=expected.value,
                )

    def abort(self, reason: str) -> CleanupState:
        """Transition to ABORTED; requires Level 1 owner lock."""
        self._require_owner_lock("abort")
        tid = threading.get_ident()
        with self._lock.hold():
            prev_str = self._state_str(self._state)
            if self._state != CleanupState.ABORTED:
                self._state = CleanupState.ABORTED
                self._history.append(StateTransitionRecord(time.monotonic(), tid, prev_str, CleanupState.ABORTED.value, reason))
            return CleanupState.ABORTED

    def reset_to_idle(self, reason: str = "boundary_released", *, allow_corrupted_recovery: bool = False) -> CleanupState:
        """Reset from COMPLETED or ABORTED back to IDLE; requires Level 1 owner lock.

        If the state machine was marked corrupted (`UNKNOWN` injected), refuses silent reset
        unless `allow_corrupted_recovery=True` is explicitly requested by an operator/recovery path.
        """
        self._require_owner_lock("reset_to_idle")
        tid = threading.get_ident()
        with self._lock.hold():
            prev_str = self._state_str(self._state)
            if self._corrupted and not allow_corrupted_recovery:
                self._state = CleanupState.ABORTED
                self._history.append(
                    StateTransitionRecord(
                        time.monotonic(),
                        tid,
                        prev_str,
                        CleanupState.ABORTED.value,
                        f"refused_reset_while_corrupted:{reason}",
                    )
                )
                return CleanupState.ABORTED

            if self._state in (CleanupState.COMPLETED, CleanupState.ABORTED):
                self._corrupted = False
                self._state = CleanupState.IDLE
                self._history.append(StateTransitionRecord(time.monotonic(), tid, prev_str, CleanupState.IDLE.value, reason))
                return CleanupState.IDLE

            # Refuse resetting from an active in-progress state (e.g. CRITICAL_SECTION)
            return self._state if isinstance(self._state, CleanupState) else CleanupState.ABORTED

    def inject_state_for_test(self, bogus_state: object, *, mark_corrupted: bool = False) -> None:
        """Test-only fault-injection hook (still requires Level 1 owner lock or standalone_test_mode)."""
        self._require_owner_lock("inject_state_for_test")
        tid = threading.get_ident()
        with self._lock.hold():
            prev_str = self._state_str(self._state)
            self._state = bogus_state
            if mark_corrupted or not isinstance(bogus_state, CleanupState):
                self._corrupted = True
            self._history.append(
                StateTransitionRecord(time.monotonic(), tid, prev_str, self._state_str(bogus_state), "fault_injected_state")
            )
