"""Coordinator-owned cleanup state machine with single atomic transition commit, zero production test injection, and strict LIFO OrderedRLock (Phase 2.5.5-R3.1.5).

Strict global lock hierarchy:
  Level 1: BoundaryManager._coord_lock
  Level 2: Leaf locks (TransactionCoordinator, ManagedWorkerRegistry, ManagedStreamRegistry, CleanupStateMachine)

Hardened invariants (R3.1.5, preserving all R3.1.4 & R3.1.3 guarantees):
  1. Zero Production Test-Injection Entry Points:
     - `inject_state_for_test()` and bare boolean `allow_corrupted_recovery` have been permanently removed.
     - Even a caller holding the real Level 1 `coord_lock` CANNOT inject arbitrary states, bypass
       `ALLOWED_TRANSITIONS`, overwrite `_state`/`_history`/`_corrupted`, or clear `_corrupted`.
  2. Single Controlled Atomic State Write Entry Point (`_commit_transition`):
     - `_state` and `_history` (stored as an immutable tuple of frozen `StateTransitionRecord`)
       are mutated ONLY inside `_commit_transition()` after verifying owner lock, non-corrupted
       status, valid `CleanupState` enum membership, expected current state, and `ALLOWED_TRANSITIONS`.
     - Any illegal/unknown target or disallowed transition fails closed with `InvalidStateTransitionError`
       and leaves `_state`, `_history`, and `_corrupted` completely unchanged.
     - Any exception during record construction or state/history commit rolls back both `_state`
       and `_history` atomically so they can never diverge.
  3. Protected Core State Attributes:
     - `_state`, `state`, `_history`, `history`, `_corrupted`, `is_corrupted` (in addition to all
       R3.1.4 ownership/init fields) are blocked from normal attribute assignment and deletion.
  4. Preserved R3.1.4 & R3.1.3 Invariants:
     - Construction-time immutable Level 1 `owner_lock` binding (zero deferred binding).
     - Strict production vs. `standalone_test_mode` separation and `__init_subclass__` sealing.
     - Half-initialized instances fail closed with `UninitializedStateMachineError`.
     - Strict LIFO `OrderedRLock.release()` with underlying-release exception atomicity.
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from enum import Enum
import threading
import time
from typing import Any, Dict, Iterator, List, Optional, Set, Tuple


class LockOrderViolationError(RuntimeError):
    """Raised immediately if any thread violates the strict global lock hierarchy."""


class LockReleaseOrderError(LockOrderViolationError):
    """Raised immediately if a thread attempts to release a held lock that is not at stack top (non-LIFO)."""


class LockAcquisitionTimeoutError(TimeoutError):
    """Raised when acquiring a lock exceeds its configured timeout."""


class StateMachineOwnershipError(RuntimeError):
    """Raised when a thread attempts to mutate CleanupStateMachine without holding its bound Level 1 owner lock."""


class OwnerLockBindingError(StateMachineOwnershipError):
    """Raised when a production CleanupStateMachine is constructed without a valid Level 1 owner lock."""


class UninitializedStateMachineError(StateMachineOwnershipError):
    """Raised when a half-initialized CleanupStateMachine or BoundaryManager is used before __init__ completes."""


class InvalidStateTransitionError(RuntimeError):
    """Raised when a state machine transition fails or state is not the required expected state."""

    def __init__(
        self,
        message: str,
        current_state: str,
        expected_from: Optional[str] = None,
        target: Optional[str] = None,
    ) -> None:
        super().__init__(message)
        self.current_state = current_state
        self.expected_from = expected_from
        self.target = target


class CorruptedStateMachineError(InvalidStateTransitionError):
    """Raised when an operation is attempted on a corrupted state machine (terminal fail-closed)."""


_tls = threading.local()


def _held_stack() -> List[Tuple[int, str, int]]:
    stack = getattr(_tls, "held_locks", None)
    if stack is None:
        stack = []
        _tls.held_locks = stack
    return stack


def held_lock_stack_snapshot() -> List[Tuple[int, str, int]]:
    """Return a shallow copy of the current thread's lock stack for diagnostics and testing."""
    return list(_held_stack())


class OrderedRLock:
    """Reentrant lock with strict global lock-level ordering and strict LIFO release verification."""

    _IMMUTABLE_ATTRS = frozenset({"level", "name", "_lock", "_initialized"})

    def __init__(self, level: int, name: str) -> None:
        object.__setattr__(self, "_initialized", False)
        if not isinstance(level, int) or isinstance(level, bool) or level < 1:
            raise ValueError(f"OrderedRLock level must be a positive int, got {level!r}")
        if not isinstance(name, str) or not name:
            raise ValueError(f"OrderedRLock name must be a non-empty str, got {name!r}")
        object.__setattr__(self, "level", int(level))
        object.__setattr__(self, "name", str(name))
        object.__setattr__(self, "_lock", threading.RLock())
        object.__setattr__(self, "_initialized", True)

    def __setattr__(self, attr: str, value: Any) -> None:
        if attr in self._IMMUTABLE_ATTRS and getattr(self, "_initialized", False):
            raise AttributeError(f"OrderedRLock.{attr} is immutable after initialization")
        object.__setattr__(self, attr, value)

    def __delattr__(self, attr: str) -> None:
        if attr in self._IMMUTABLE_ATTRS:
            raise AttributeError(f"OrderedRLock.{attr} cannot be deleted")
        object.__delattr__(self, attr)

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
        """Release the lock strictly in LIFO order."""
        stack = _held_stack()
        my_id = id(self)

        if not stack or not any(lock_id == my_id for _, _, lock_id in stack):
            raise RuntimeError(
                f"Attempted to release unheld lock {self.name} "
                f"(not held by current thread {threading.current_thread().name})"
            )

        top_level, top_name, top_id = stack[-1]
        if top_id != my_id:
            raise LockReleaseOrderError(
                f"LIFO lock release violation: attempted to release {self.name} (level {self.level}) "
                f"while top of thread lock stack is {top_name} (level {top_level})"
            )

        self._lock.release()
        stack.pop()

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
    """Coordinator-owned cleanup lifecycle state machine with atomic verified transitions and zero test injection.

    Security invariants (explicit runtime checks; never relies on Python `assert`):
      - Sealed against subclassing via `__init_subclass__`.
      - Production mode MUST provide a valid Level 1 OrderedRLock at construction; deferred
        binding (`bind_owner_lock`, `_bind_owner_lock_once`, `_binding_lock`) does not exist.
      - Zero test-injection methods (`inject_state_for_test` permanently removed).
      - `_state`, `_history`, `_corrupted` and all ownership fields are protected against
        normal attribute writes and deletions.
      - `_history` is stored as an immutable tuple of frozen `StateTransitionRecord`.
      - All state changes pass through `_commit_transition()` with strict `ALLOWED_TRANSITIONS`
        enforcement and atomic state+history rollback on failure.
      - Corrupted state is terminal fail-closed; no boolean flag can clear `_corrupted`.
    """

    _PROTECTED_ATTRS = frozenset(
        {
            "_owner_lock",
            "owner_lock",
            "_owner_bound",
            "is_owner_bound",
            "_standalone_test_mode",
            "standalone_test_mode",
            "is_standalone_test_mode",
            "_initialized",
            "is_initialized",
            "_lock",
            "_state",
            "state",
            "_history",
            "history",
            "_corrupted",
            "is_corrupted",
        }
    )

    def __init_subclass__(cls, **kwargs: Any) -> None:
        raise TypeError(
            f"CleanupStateMachine is sealed and cannot be subclassed ({cls.__name__}) "
            "to prevent weakening ownership or transition invariants"
        )

    def __init__(
        self,
        *,
        owner_lock: Optional[OrderedRLock] = None,
        standalone_test_mode: bool = False,
    ) -> None:
        # 1. Mark uninitialized FIRST so any exception during construction leaves object unusable.
        object.__setattr__(self, "_initialized", False)
        object.__setattr__(self, "_owner_lock", None)
        object.__setattr__(self, "_owner_bound", False)
        object.__setattr__(self, "_standalone_test_mode", False)

        # 2. Strict type & mode validation (explicit runtime checks, never `assert`).
        if not isinstance(standalone_test_mode, bool):
            raise TypeError(f"standalone_test_mode must be a bool, got {type(standalone_test_mode).__name__}")

        if owner_lock is not None and standalone_test_mode:
            raise ValueError("Cannot enable standalone_test_mode=True when owner_lock is provided")

        if owner_lock is None and not standalone_test_mode:
            raise OwnerLockBindingError(
                "Production CleanupStateMachine requires a valid Level 1 OrderedRLock at construction; "
                "deferred binding is permanently prohibited"
            )

        # 3. Validate and bind owner_lock OR enable isolated standalone test mode.
        if not standalone_test_mode:
            if not isinstance(owner_lock, OrderedRLock) or owner_lock.level != 1:
                raise ValueError("owner_lock must be a Level 1 OrderedRLock")
            object.__setattr__(self, "_owner_lock", owner_lock)
            object.__setattr__(self, "_owner_bound", True)
            object.__setattr__(self, "_standalone_test_mode", False)
        else:
            object.__setattr__(self, "_owner_lock", None)
            object.__setattr__(self, "_owner_bound", False)
            object.__setattr__(self, "_standalone_test_mode", True)

        # 4. Initialize internal Level 2 lock, immutable history tuple, state, and corrupted flag.
        object.__setattr__(self, "_lock", OrderedRLock(level=2, name="CleanupStateMachine._lock"))
        object.__setattr__(self, "_state", CleanupState.IDLE)
        object.__setattr__(self, "_history", ())
        object.__setattr__(self, "_corrupted", False)

        # 5. Mark initialized ONLY at the very end after all invariants are established.
        object.__setattr__(self, "_initialized", True)

    def __setattr__(self, name: str, value: Any) -> None:
        if name in self._PROTECTED_ATTRS:
            raise AttributeError(f"CleanupStateMachine.{name} is immutable and cannot be modified")
        object.__setattr__(self, name, value)

    def __delattr__(self, name: str) -> None:
        if name in self._PROTECTED_ATTRS:
            raise AttributeError(f"CleanupStateMachine.{name} is immutable and cannot be deleted")
        object.__delattr__(self, name)

    def _require_initialized(self, op_name: str) -> None:
        if getattr(self, "_initialized", False) is not True:
            raise UninitializedStateMachineError(
                f"CleanupStateMachine.{op_name}() refused: instance is not fully initialized"
            )

    @property
    def owner_lock(self) -> Optional[OrderedRLock]:
        self._require_initialized("owner_lock")
        return getattr(self, "_owner_lock", None)

    @property
    def is_owner_bound(self) -> bool:
        return getattr(self, "_initialized", False) is True and getattr(self, "_owner_bound", False) is True

    @property
    def is_standalone_test_mode(self) -> bool:
        return getattr(self, "_initialized", False) is True and getattr(self, "_standalone_test_mode", False) is True

    @property
    def is_initialized(self) -> bool:
        return getattr(self, "_initialized", False) is True

    def _require_owner_lock(self, op_name: str) -> None:
        self._require_initialized(op_name)
        owner_bound = getattr(self, "_owner_bound", False) is True
        owner_lock = getattr(self, "_owner_lock", None)
        standalone = getattr(self, "_standalone_test_mode", False) is True

        if owner_bound:
            if not isinstance(owner_lock, OrderedRLock) or owner_lock.level != 1:
                raise StateMachineOwnershipError(
                    f"CleanupStateMachine.{op_name}() refused: bound owner_lock is invalid"
                )
            if not owner_lock.is_held_by_current_thread():
                raise StateMachineOwnershipError(
                    f"Thread {threading.current_thread().name} attempted {op_name}() on CleanupStateMachine "
                    f"without holding Level 1 owner lock {owner_lock.name}"
                )
            return

        if standalone:
            return

        raise StateMachineOwnershipError(
            f"CleanupStateMachine.{op_name}() refused: no Level 1 owner_lock bound and standalone_test_mode=False"
        )

    @property
    def state(self) -> object:
        """Read-only snapshot (Level 2 lock only; safe without inverting lock order)."""
        self._require_initialized("state")
        with self._lock.hold():
            return self._state

    @property
    def is_corrupted(self) -> bool:
        self._require_initialized("is_corrupted")
        with self._lock.hold():
            return bool(self._corrupted) or not isinstance(self._state, CleanupState)

    def history(self) -> List[Dict[str, object]]:
        """Read-only deep copy of transition history (Level 2 lock only)."""
        self._require_initialized("history")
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

    def _build_transition_record(
        self,
        thread_ident: int,
        from_state: CleanupState,
        to_state: CleanupState,
        reason: str,
    ) -> StateTransitionRecord:
        return StateTransitionRecord(
            timestamp_monotonic=time.monotonic(),
            thread_ident=thread_ident,
            from_state=from_state.value,
            to_state=to_state.value,
            reason=str(reason),
        )

    def _write_state_atomic(self, target: CleanupState) -> None:
        object.__setattr__(self, "_state", target)

    def _write_history_atomic(self, new_history: Tuple[StateTransitionRecord, ...]) -> None:
        object.__setattr__(self, "_history", new_history)

    def _mark_corrupted_internal(self) -> None:
        """Internal-only corruption latch triggered strictly when internal state integrity is violated."""
        object.__setattr__(self, "_corrupted", True)

    def _commit_transition(
        self,
        expected_from: Optional[CleanupState],
        target: object,
        reason: str,
        *,
        op_name: str,
    ) -> CleanupState:
        """Single controlled state+history commit point.

        Guarantees:
          - Requires valid Level 1 owner lock (or standalone_test_mode).
          - Rejects corrupted/non-enum current state with `CorruptedStateMachineError` (no mutation).
          - Rejects non-CleanupState targets, mismatched `expected_from`, or transitions absent from
            `ALLOWED_TRANSITIONS` with `InvalidStateTransitionError` leaving `_state`, `_history`,
            and `_corrupted` completely untouched.
          - Commits `_state` and `_history` atomically under Level 2 `_lock`; if either write
            raises an exception, rolls back both to `(prev_state, prev_history)` before re-raising.
        """
        self._require_owner_lock(op_name)
        tid = threading.get_ident()
        with self._lock.hold():
            cur = self._state
            cur_str = self._state_str(cur)

            if self._corrupted or not isinstance(cur, CleanupState):
                if not self._corrupted:
                    self._mark_corrupted_internal()
                raise CorruptedStateMachineError(
                    f"State machine is corrupted ({cur_str}); refusing {op_name} -> {target!r}",
                    current_state=cur_str,
                    expected_from=expected_from.value if isinstance(expected_from, CleanupState) else (
                        None if expected_from is None else str(expected_from)
                    ),
                    target=target.value if isinstance(target, CleanupState) else str(target),
                )

            if expected_from is not None:
                if not isinstance(expected_from, CleanupState) or cur != expected_from:
                    raise InvalidStateTransitionError(
                        f"Expected state {expected_from!r}, found {cur_str} (attempted -> {target!r})",
                        current_state=cur_str,
                        expected_from=expected_from.value if isinstance(expected_from, CleanupState) else str(expected_from),
                        target=target.value if isinstance(target, CleanupState) else str(target),
                    )

            if not isinstance(target, CleanupState):
                raise InvalidStateTransitionError(
                    f"Unknown/illegal target state {target!r} from {cur_str} ({reason})",
                    current_state=cur_str,
                    expected_from=cur_str,
                    target=str(target),
                )

            allowed = ALLOWED_TRANSITIONS.get(cur, set())
            if target not in allowed:
                raise InvalidStateTransitionError(
                    f"Illegal state transition {cur_str} -> {target.value} ({reason})",
                    current_state=cur_str,
                    expected_from=cur_str,
                    target=target.value,
                )

            prev_state = cur
            prev_history: Tuple[StateTransitionRecord, ...] = self._history
            record = self._build_transition_record(tid, cur, target, reason)
            new_history = prev_history + (record,)

            try:
                self._write_state_atomic(target)
                self._write_history_atomic(new_history)
            except BaseException:
                # Roll back both fields so _state and _history can never diverge.
                object.__setattr__(self, "_state", prev_state)
                object.__setattr__(self, "_history", prev_history)
                raise

            return target

    def transition(self, target: object, reason: str = "") -> CleanupState:
        """Verified transition from current state to `target`; fails closed with zero mutation on error."""
        return self._commit_transition(None, target, reason, op_name="transition")

    def transition_or_raise(self, expected_from: CleanupState, target: CleanupState, reason: str = "") -> CleanupState:
        """Strict checked transition used by all critical cleanup paths."""
        new_state = self._commit_transition(expected_from, target, reason, op_name="transition_or_raise")
        if new_state != target or new_state == CleanupState.ABORTED:
            raise InvalidStateTransitionError(
                f"Post-transition invariant failed: expected {target.value}, got {new_state!r}",
                current_state=self._state_str(new_state),
                expected_from=expected_from.value if isinstance(expected_from, CleanupState) else str(expected_from),
                target=target.value if isinstance(target, CleanupState) else str(target),
            )
        return new_state

    def assert_state_is(self, expected: CleanupState, reason: str = "") -> None:
        """Verify current state is exactly `expected` (not corrupted/other); fails closed without mutating state."""
        self._require_owner_lock("assert_state_is")
        with self._lock.hold():
            cur = self._state
            cur_str = self._state_str(cur)
            if self._corrupted or not isinstance(cur, CleanupState):
                if not self._corrupted:
                    self._mark_corrupted_internal()
                raise CorruptedStateMachineError(
                    f"State assertion failed ({reason}): state machine is corrupted ({cur_str})",
                    current_state=cur_str,
                    expected_from=expected.value if isinstance(expected, CleanupState) else str(expected),
                )
            if not isinstance(expected, CleanupState) or cur != expected:
                raise InvalidStateTransitionError(
                    f"State assertion failed ({reason}): expected {expected!r}, got {cur_str}",
                    current_state=cur_str,
                    expected_from=expected.value if isinstance(expected, CleanupState) else str(expected),
                )

    def abort(self, reason: str) -> CleanupState:
        """Transition from an active/idle state to ABORTED; idempotent if already ABORTED; fails closed if corrupted."""
        self._require_owner_lock("abort")
        with self._lock.hold():
            cur = self._state
            if self._corrupted or not isinstance(cur, CleanupState):
                if not self._corrupted:
                    self._mark_corrupted_internal()
                raise CorruptedStateMachineError(
                    f"Cannot abort corrupted state machine ({self._state_str(cur)})",
                    current_state=self._state_str(cur),
                    target=CleanupState.ABORTED.value,
                )
            if cur == CleanupState.ABORTED:
                return CleanupState.ABORTED
            return self._commit_transition(cur, CleanupState.ABORTED, reason, op_name="abort")

    def reset_to_idle(self, reason: str = "boundary_released") -> CleanupState:
        """Reset from COMPLETED or ABORTED back to IDLE.

        Corrupted state is terminal fail-closed and CANNOT be cleared by `reset_to_idle()`.
        """
        self._require_owner_lock("reset_to_idle")
        with self._lock.hold():
            cur = self._state
            if self._corrupted or not isinstance(cur, CleanupState):
                if not self._corrupted:
                    self._mark_corrupted_internal()
                raise CorruptedStateMachineError(
                    f"Refused reset_to_idle while state machine is corrupted ({self._state_str(cur)}): {reason}",
                    current_state=self._state_str(cur),
                    target=CleanupState.IDLE.value,
                )
            if cur == CleanupState.IDLE:
                return CleanupState.IDLE
            return self._commit_transition(cur, CleanupState.IDLE, reason, op_name="reset_to_idle")
