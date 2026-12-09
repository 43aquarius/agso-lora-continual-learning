"""Coordinator-owned cleanup state machine with immutable owner-lock binding and strict LIFO OrderedRLock (Phase 2.5.5-R3.1.3).

Strict global lock hierarchy:
  Level 1: BoundaryManager._coord_lock
  Level 2: Leaf locks (TransactionCoordinator, ManagedWorkerRegistry, ManagedStreamRegistry, CleanupStateMachine)

Hardened invariants (R3.1.3):
  1. Immutable One-Time Owner Binding:
     - Production CleanupStateMachine instances bind a Level 1 OrderedRLock at most once
       (either at construction or via a single atomic bind_owner_lock() call protected by
       a dedicated _binding_lock).
     - Once bound, bind_owner_lock() unconditionally raises OwnerLockBindingError (even for
       the same lock object) so single-assignment immutability has zero ambiguity.
     - Standalone test mode and production mode are strictly separated: a production instance
       cannot be downgraded to standalone_test_mode, and a standalone test instance cannot be
       rebound into a production instance.
     - Direct attribute mutation/deletion of ownership or initialization fields is blocked by
       __setattr__ / __delattr__, and subclassing CleanupStateMachine is sealed via
       __init_subclass__.
     - Half-initialized instances (e.g., exception during __init__ or __new__ bypass) are
       rejected fail-closed with UninitializedStateMachineError.
  2. Strict LIFO Lock Release on OrderedRLock:
     - OrderedRLock.release() distinguishes unheld/cross-thread release (RuntimeError) from
       held-but-non-top release (LockReleaseOrderError, subclass of LockOrderViolationError).
     - Non-LIFO release raises BEFORE invoking underlying RLock.release() and leaves both the
       underlying RLock and the thread-local lock stack completely unmodified.
     - Underlying RLock.release() is invoked BEFORE popping the thread-local lock stack so any
       underlying release failure never desynchronizes stack vs. lock state.
     - Reentrant acquisitions of the same lock push/pop individually in strict LIFO order,
       keeping recursion depth and thread-local stack exact.
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from enum import Enum
import threading
import time
from typing import Any, Callable, Dict, Iterator, List, Optional, Set, Tuple


class LockOrderViolationError(RuntimeError):
    """Raised immediately if any thread violates the strict global lock hierarchy."""


class LockReleaseOrderError(LockOrderViolationError):
    """Raised immediately if a thread attempts to release a held lock that is not at stack top (non-LIFO)."""


class LockAcquisitionTimeoutError(TimeoutError):
    """Raised when acquiring a lock exceeds its configured timeout."""


class StateMachineOwnershipError(RuntimeError):
    """Raised when a thread attempts to mutate CleanupStateMachine without holding its bound Level 1 owner lock."""


class OwnerLockBindingError(StateMachineOwnershipError):
    """Raised on any duplicate, unauthorized, or mode-violating owner-lock binding attempt."""


class UninitializedStateMachineError(StateMachineOwnershipError):
    """Raised when a half-initialized CleanupStateMachine is used before __init__ completes."""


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
        """Release the lock strictly in LIFO order.

        Distinguishes:
          1. Lock not held by current thread -> RuntimeError (no lock/stack mutation).
          2. Lock held by current thread, but not at top of stack -> LockReleaseOrderError
             BEFORE touching underlying RLock or stack (zero side effects).
          3. Top of stack matches this lock -> calls underlying RLock.release() first,
             then pops top of stack only if underlying release succeeded.
        """
        stack = _held_stack()
        my_id = id(self)

        # Case 1: Lock is not held by the current thread at all (empty stack or absent).
        if not stack or not any(lock_id == my_id for _, _, lock_id in stack):
            raise RuntimeError(
                f"Attempted to release unheld lock {self.name} "
                f"(not held by current thread {threading.current_thread().name})"
            )

        # Case 2: Lock is held by current thread, but another lock sits above it (non-LIFO).
        top_level, top_name, top_id = stack[-1]
        if top_id != my_id:
            raise LockReleaseOrderError(
                f"LIFO lock release violation: attempted to release {self.name} (level {self.level}) "
                f"while top of thread lock stack is {top_name} (level {top_level})"
            )

        # Case 3: Top of stack matches this lock (valid recursive or final release).
        # Release underlying RLock BEFORE popping stack so any underlying error leaves stack intact.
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
    """Coordinator-owned cleanup lifecycle state machine with immutable one-time owner binding.

    Security invariants (never relying on Python `assert`):
      - Sealed against subclassing via `__init_subclass__`.
      - Protected attributes cannot be overwritten or deleted via normal attribute access.
      - Production instances bind a Level 1 OrderedRLock at most once; rebinding is always
        rejected with `OwnerLockBindingError` (even with the identical lock object).
      - Production instances cannot be downgraded to `standalone_test_mode=True`, and
        standalone test instances cannot be promoted/rebound to production.
      - Half-initialized instances fail closed with `UninitializedStateMachineError`.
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
            "_binding_lock",
            "_lock",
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
        _init_hook: Optional[Callable[[CleanupStateMachine], None]] = None,
    ) -> None:
        # Mark uninitialized FIRST so any exception during construction leaves object unusable.
        object.__setattr__(self, "_initialized", False)
        object.__setattr__(self, "_binding_lock", threading.Lock())
        object.__setattr__(self, "_owner_lock", None)
        object.__setattr__(self, "_owner_bound", False)
        object.__setattr__(self, "_standalone_test_mode", False)
        object.__setattr__(self, "_lock", OrderedRLock(level=2, name="CleanupStateMachine._lock"))
        self._state: object = CleanupState.IDLE
        self._history: List[StateTransitionRecord] = []
        self._corrupted: bool = False

        if owner_lock is not None and bool(standalone_test_mode):
            raise ValueError("Cannot enable standalone_test_mode=True when owner_lock is provided")

        if _init_hook is not None:
            _init_hook(self)

        if owner_lock is not None:
            self._bind_owner_lock_once(owner_lock)
        elif bool(standalone_test_mode):
            object.__setattr__(self, "_standalone_test_mode", True)

        # Mark initialized ONLY after all validation and binding succeed completely.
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

    def _bind_owner_lock_once(
        self,
        owner_lock: OrderedRLock,
        *,
        _pre_commit_hook: Optional[Callable[[], None]] = None,
    ) -> None:
        """Atomically perform one-time binding of the Level 1 coordinator lock."""
        binding_lock = getattr(self, "_binding_lock", None)
        if binding_lock is None:
            raise UninitializedStateMachineError("CleanupStateMachine binding lock missing (uninitialized instance)")

        with binding_lock:
            if getattr(self, "_standalone_test_mode", False) is True:
                raise OwnerLockBindingError(
                    "Cannot bind owner_lock on a standalone_test_mode CleanupStateMachine; "
                    "construct a separate production instance"
                )
            if getattr(self, "_owner_bound", False) is True:
                existing = getattr(self, "_owner_lock", None)
                existing_name = existing.name if isinstance(existing, OrderedRLock) else "<unknown>"
                raise OwnerLockBindingError(
                    f"CleanupStateMachine owner_lock is already immutably bound to {existing_name}; "
                    "rebinding is permanently prohibited"
                )
            if not isinstance(owner_lock, OrderedRLock) or owner_lock.level != 1:
                raise ValueError("owner_lock must be a Level 1 OrderedRLock")
            if _pre_commit_hook is not None:
                _pre_commit_hook()
            object.__setattr__(self, "_owner_lock", owner_lock)
            object.__setattr__(self, "_owner_bound", True)
            object.__setattr__(self, "_standalone_test_mode", False)

    def bind_owner_lock(
        self,
        owner_lock: OrderedRLock,
        *,
        _pre_commit_hook: Optional[Callable[[], None]] = None,
    ) -> None:
        """One-time atomic binding for deferred-bind production instances.

        Once bound (at construction or via a single successful call), any subsequent
        call raises OwnerLockBindingError — even if passed the same lock object — so
        that ownership is strictly single-assignment and permanently immutable.
        """
        self._require_initialized("bind_owner_lock")
        self._bind_owner_lock_once(owner_lock, _pre_commit_hook=_pre_commit_hook)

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
            return self._corrupted or not isinstance(self._state, CleanupState)

    def history(self) -> List[Dict[str, object]]:
        """Read-only copy of transition history (Level 2 lock only)."""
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
                    StateTransitionRecord(
                        time.monotonic(), tid, prev_str, CleanupState.ABORTED.value, f"corrupted_current_state:{reason}"
                    )
                )
                return CleanupState.ABORTED

            if not isinstance(target, CleanupState):
                self._state = CleanupState.ABORTED
                self._history.append(
                    StateTransitionRecord(
                        time.monotonic(), tid, prev_str, CleanupState.ABORTED.value, f"unknown_target:{target!r}"
                    )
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
        """Strict checked transition used by all critical cleanup paths."""
        self._require_owner_lock("transition_or_raise")
        tid = threading.get_ident()
        with self._lock.hold():
            cur = self._state
            cur_str = self._state_str(cur)
            if not isinstance(cur, CleanupState) or self._corrupted:
                self._corrupted = True
                self._state = CleanupState.ABORTED
                self._history.append(
                    StateTransitionRecord(
                        time.monotonic(),
                        tid,
                        cur_str,
                        CleanupState.ABORTED.value,
                        f"corrupted_before_transition:{reason}",
                    )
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
                self._history.append(
                    StateTransitionRecord(time.monotonic(), tid, prev_str, CleanupState.ABORTED.value, reason)
                )
            return CleanupState.ABORTED

    def reset_to_idle(self, reason: str = "boundary_released", *, allow_corrupted_recovery: bool = False) -> CleanupState:
        """Reset from COMPLETED or ABORTED back to IDLE; requires Level 1 owner lock."""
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
                self._history.append(
                    StateTransitionRecord(time.monotonic(), tid, prev_str, CleanupState.IDLE.value, reason)
                )
                return CleanupState.IDLE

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
                StateTransitionRecord(
                    time.monotonic(), tid, prev_str, self._state_str(bogus_state), "fault_injected_state"
                )
            )
