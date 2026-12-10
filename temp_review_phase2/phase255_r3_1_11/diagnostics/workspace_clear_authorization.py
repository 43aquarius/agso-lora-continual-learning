"""Deadlock-free, state-machine-isolated atomic workspace clear authorization (Phase 2.5.5-R3.1.2).

Key R3.1.2 concurrency & ownership fixes:
1. CleanupStateMachine is strictly owned by WorkspaceClearBoundaryManager._coord_lock (Level 1).
   No thread can mutate the shared state machine without holding `_coord_lock`.
2. Lock acquisition failure (timeout) NEVER touches the shared state machine or active boundary;
   it returns/raises a local thread-isolated refusal.
3. Reentrant calls and unauthorized/foreign/stale token callers NEVER touch the outer/active
   thread's `_in_critical_section`, `_active_token_id`, state machine, or admission gates in `finally`.
4. All critical state transitions use `transition_or_raise(expected_from, target, reason)` so
   any illegal, corrupted, or ABORTED state immediately aborts before `clear_fn()` can run.
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from enum import Enum
import secrets
import threading
import time
from typing import Any, Callable, Dict, Iterator, Optional, Set, Tuple

from .cleanup_state_machine import (
    CleanupState,
    CleanupStateMachine,
    InvalidStateTransitionError,
    LockAcquisitionTimeoutError,
    OrderedRLock,
    UninitializedStateMachineError,
)
from .stream_registry import GraphCaptureState, InternalCleanupCapability, ManagedStreamRegistry, StreamAdmissionError
from .worker_registry import ManagedWorkerRegistry


class TransactionAdmissionError(RuntimeError):
    """Raised when a caller attempts to begin a CUDA transaction during an active cleanup boundary."""


class TransactionState(str, Enum):
    IDLE = "IDLE"
    ACTIVE = "ACTIVE"
    UNKNOWN = "UNKNOWN"


class CriticalSectionRefusedError(RuntimeError):
    """Raised when entering cleanup_critical_section is refused fail-closed."""

    def __init__(self, status: str, reason: str, audit: Optional[Dict[str, Any]] = None) -> None:
        super().__init__(f"{status}: {reason}")
        self.status = status
        self.reason = reason
        self.audit = audit or {}


class TransactionCoordinator:
    """Deadlock-free transaction coordinator (Level 2a lock; zero test injection, strict admission, immutable history)."""

    _PROTECTED_ATTRS = frozenset(
        {
            "_lock",
            "_coordinator",
            "_active_txs",
            "_counter",
            "_admission_blocked",
            "_block_reason",
            "_version",
            "_history",
            "_initialized",
        }
    )

    def __init_subclass__(cls, **kwargs: Any) -> None:
        raise TypeError(f"TransactionCoordinator is sealed and cannot be subclassed ({cls.__name__})")

    def __init__(self) -> None:
        object.__setattr__(self, "_initialized", False)
        object.__setattr__(self, "_lock", OrderedRLock(level=2, name="TransactionCoordinator._lock"))
        object.__setattr__(self, "_coordinator", None)
        object.__setattr__(self, "_active_txs", set())
        object.__setattr__(self, "_counter", 0)
        object.__setattr__(self, "_admission_blocked", False)
        object.__setattr__(self, "_block_reason", None)
        object.__setattr__(self, "_version", 0)
        object.__setattr__(self, "_history", ())
        object.__setattr__(self, "_initialized", True)

    def __setattr__(self, name: str, value: Any) -> None:
        if name in self._PROTECTED_ATTRS:
            raise AttributeError(f"TransactionCoordinator.{name} is protected and cannot be modified directly")
        object.__setattr__(self, name, value)

    def __delattr__(self, name: str) -> None:
        if name in self._PROTECTED_ATTRS:
            raise AttributeError(f"TransactionCoordinator.{name} is protected and cannot be deleted")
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

    def history(self) -> Tuple[Dict[str, Any], ...]:
        with self._lock.hold():
            return tuple(dict(item) for item in self._history)

    def block_new_transactions(self, reason: str = "clear_boundary_active") -> None:
        with self._lock.hold():
            object.__setattr__(self, "_admission_blocked", True)
            object.__setattr__(self, "_block_reason", reason)

    def unblock_new_transactions(self) -> None:
        with self._lock.hold():
            object.__setattr__(self, "_admission_blocked", False)
            object.__setattr__(self, "_block_reason", None)

    def _run_coordinated(self, fn: Callable[[], Any], mutation_event: Optional[str] = None) -> Any:
        if self._coordinator is not None:
            return self._coordinator.run_coordinated_mutation(fn, mutation_event=mutation_event)
        return fn()

    def begin_transaction(self) -> str:
        def _op() -> str:
            with self._lock.hold():
                if self._admission_blocked:
                    raise TransactionAdmissionError(
                        f"TransactionCoordinator admission blocked ({self._block_reason})"
                    )
                next_counter = self._counter + 1
                tx_id = f"tx-{next_counter}"
                prev_history = self._history
                rec = {"event": "tx_began", "tx_id": tx_id, "timestamp_monotonic": time.monotonic()}
                try:
                    object.__setattr__(self, "_counter", next_counter)
                    self._active_txs.add(tx_id)
                    object.__setattr__(self, "_version", self._version + 1)
                    object.__setattr__(self, "_history", prev_history + (rec,))
                except BaseException:
                    self._active_txs.discard(tx_id)
                    object.__setattr__(self, "_history", prev_history)
                    raise
                return tx_id

        return self._run_coordinated(_op, mutation_event="tx_began")

    def end_transaction(self, tx_id: str) -> None:
        def _op() -> None:
            with self._lock.hold():
                was_present = tx_id in self._active_txs
                prev_history = self._history
                rec = {"event": "tx_ended", "tx_id": tx_id, "timestamp_monotonic": time.monotonic()}
                try:
                    self._active_txs.discard(tx_id)
                    object.__setattr__(self, "_version", self._version + 1)
                    if was_present:
                        object.__setattr__(self, "_history", prev_history + (rec,))
                except BaseException:
                    if was_present:
                        self._active_txs.add(tx_id)
                    object.__setattr__(self, "_history", prev_history)
                    raise

        self._run_coordinated(_op, mutation_event="tx_ended")

    def inspect_state(self) -> Dict[str, Any]:
        with self._lock.hold():
            active_count = len(self._active_txs)
            if active_count > 0:
                return {
                    "state": TransactionState.ACTIVE.value,
                    "idle": False,
                    "active_count": active_count,
                    "reason": f"active_transactions={active_count}",
                    "version": self._version,
                }
            return {
                "state": TransactionState.IDLE.value,
                "idle": True,
                "active_count": 0,
                "reason": None,
                "version": self._version,
            }


@dataclass(frozen=True)
class WorkspaceClearToken:
    token_id: str
    coordinator_id: str
    device_str: str
    epoch: int
    tx_version: int
    worker_version: int
    stream_version: int
    issued_at_monotonic: float
    expires_at_monotonic: float
    _issuer_nonce: str
    cleanup_tx_id: str = ""



class WorkspaceClearBoundaryManager:
    """Single top-level Level 1 coordinator owning immutable _coord_lock and _state_machine references (R3.1.4)."""

    _PROTECTED_ATTRS = frozenset(
        {
            "_coord_lock",
            "coord_lock",
            "_state_machine",
            "state_machine",
            "_initialized",
            "is_initialized",
            "coordinator_id",
            "_secret_nonce",
            "worker_registry",
            "stream_registry",
            "tx_coordinator",
            "_atomic_unregister_active",
            "_active_owner_thread_id",
            "_in_critical_section",
            "_boundary_active",
            "_active_token_id",
            "_active_token_epoch",
            "_active_cleanup_tx_id",
            "_active_token_expires_at_monotonic",
            "_epoch",
            "_consumed_tokens",
            "_revoked_tokens",
        }
    )

    def __init_subclass__(cls, **kwargs: Any) -> None:
        raise TypeError(
            f"WorkspaceClearBoundaryManager is sealed and cannot be subclassed ({cls.__name__}) "
            "to prevent replacing _coord_lock or _state_machine references"
        )

    def __init__(
        self,
        worker_registry: ManagedWorkerRegistry,
        stream_registry: ManagedStreamRegistry,
        tx_coordinator: TransactionCoordinator,
        *,
        lock_timeout_seconds: float = 5.0,
    ) -> None:
        # 1. Mark uninitialized FIRST so any exception during __init__ leaves object fail-closed.
        object.__setattr__(self, "_initialized", False)

        # 2. Create immutable Level 1 coordinator lock and construction-bound production state machine.
        coord_lock = OrderedRLock(level=1, name="BoundaryManager._coord_lock")
        object.__setattr__(self, "_coord_lock", coord_lock)
        object.__setattr__(self, "lock_timeout_seconds", float(lock_timeout_seconds))
        object.__setattr__(self, "coordinator_id", f"coord-{secrets.token_hex(6)}")
        object.__setattr__(self, "_secret_nonce", secrets.token_hex(16))

        if type(worker_registry) is not ManagedWorkerRegistry:
            raise TypeError(
                f"WorkspaceClearBoundaryManager requires exact ManagedWorkerRegistry, got {type(worker_registry).__name__}"
            )
        if type(stream_registry) is not ManagedStreamRegistry:
            raise TypeError(
                f"WorkspaceClearBoundaryManager requires exact ManagedStreamRegistry, got {type(stream_registry).__name__}"
            )
        if type(tx_coordinator) is not TransactionCoordinator:
            raise TypeError(
                f"WorkspaceClearBoundaryManager requires exact TransactionCoordinator, got {type(tx_coordinator).__name__}"
            )
        object.__setattr__(self, "worker_registry", worker_registry)
        object.__setattr__(self, "stream_registry", stream_registry)
        object.__setattr__(self, "tx_coordinator", tx_coordinator)

        sm = CleanupStateMachine(owner_lock=coord_lock)
        if (
            not sm.is_initialized
            or not sm.is_owner_bound
            or sm.is_standalone_test_mode
            or sm.owner_lock is not coord_lock
        ):
            raise RuntimeError("Failed to bind production CleanupStateMachine to BoundaryManager._coord_lock")
        object.__setattr__(self, "_state_machine", sm)

        self.worker_registry.bind_coordinator(self)
        self.stream_registry.bind_coordinator(self)
        self.tx_coordinator.bind_coordinator(self)

        object.__setattr__(self, "_epoch", 0)
        object.__setattr__(self, "_boundary_active", False)
        object.__setattr__(self, "_in_critical_section", False)
        object.__setattr__(self, "_active_owner_thread_id", None)
        object.__setattr__(self, "_atomic_unregister_active", False)
        object.__setattr__(self, "_active_token_id", None)
        object.__setattr__(self, "_active_token_epoch", None)
        object.__setattr__(self, "_active_cleanup_tx_id", None)
        object.__setattr__(self, "_active_token_expires_at_monotonic", None)
        object.__setattr__(self, "_consumed_tokens", set())
        object.__setattr__(self, "_revoked_tokens", {})

        # 3. Mark initialized ONLY after all bindings and invariants succeed.
        object.__setattr__(self, "_initialized", True)

    def __setattr__(self, name: str, value: Any) -> None:
        if name in self._PROTECTED_ATTRS:
            raise AttributeError(f"WorkspaceClearBoundaryManager.{name} is immutable and cannot be modified")
        object.__setattr__(self, name, value)

    def __delattr__(self, name: str) -> None:
        if name in self._PROTECTED_ATTRS:
            raise AttributeError(f"WorkspaceClearBoundaryManager.{name} is immutable and cannot be deleted")
        object.__delattr__(self, name)

    def _require_initialized(self, op_name: str) -> None:
        if getattr(self, "_initialized", False) is not True:
            raise UninitializedStateMachineError(
                f"WorkspaceClearBoundaryManager.{op_name}() refused: instance is not fully initialized"
            )
        sm = getattr(self, "_state_machine", None)
        if not isinstance(sm, CleanupStateMachine) or sm.is_standalone_test_mode:
            raise UninitializedStateMachineError(
                f"WorkspaceClearBoundaryManager.{op_name}() refused: invalid or non-production state machine"
            )

    @property
    def is_initialized(self) -> bool:
        return getattr(self, "_initialized", False) is True

    @property
    def coord_lock(self) -> OrderedRLock:
        self._require_initialized("coord_lock")
        return self._coord_lock

    @property
    def state_machine(self) -> CleanupStateMachine:
        self._require_initialized("state_machine")
        return self._state_machine

    @property
    def epoch(self) -> int:
        with self._coord_lock.hold(timeout=self.lock_timeout_seconds):
            return self._epoch

    @property
    def consumed_token_count(self) -> int:
        with self._coord_lock.hold(timeout=self.lock_timeout_seconds):
            return len(self._consumed_tokens)

    @property
    def revoked_token_count(self) -> int:
        with self._coord_lock.hold(timeout=self.lock_timeout_seconds):
            return len(self._revoked_tokens)

    def admission_gates_snapshot(self) -> Dict[str, bool]:
        self._require_initialized("admission_gates_snapshot")
        with self._coord_lock.hold(timeout=self.lock_timeout_seconds):
            return {
                "tx_blocked": self.tx_coordinator.admission_blocked,
                "worker_blocked": self.worker_registry.admission_blocked,
                "stream_blocked": self.stream_registry.admission_blocked,
                "boundary_active": self._boundary_active,
                "in_critical_section": self._in_critical_section,
            }

    def run_coordinated_mutation(self, fn: Callable[[], Any], mutation_event: Optional[str] = None) -> Any:
        self._require_initialized("run_coordinated_mutation")
        """Executes a registry mutation under Level 1 `_coord_lock`, advancing epoch atomically."""
        with self._coord_lock.hold(timeout=self.lock_timeout_seconds):
            res = fn()
            object.__setattr__(self, "_epoch", self._epoch + 1)
            # If an unblocked/bypassed mutation occurred while a boundary was active (outside CS),
            # revoke the active token immediately so it can never pass validation.
            if self._boundary_active and not self._in_critical_section and self._active_token_id is not None:
                self._revoked_tokens[self._active_token_id] = f"runtime_mutation:{mutation_event or 'unknown'}"
            return res

    def _block_all_admissions(self, device_str: str) -> None:
        reason = f"clear_boundary_active:{device_str}"
        self.tx_coordinator.block_new_transactions(reason)
        self.worker_registry.block_new_workers(reason)
        self.stream_registry.block_stream_mutations(reason)

    def _unblock_all_admissions(self) -> None:
        self.tx_coordinator.unblock_new_transactions()
        self.worker_registry.unblock_new_workers()
        self.stream_registry.unblock_stream_mutations()

    # --- Coordinator-owned state machine wrappers (require holding _coord_lock) ---
    def transition_state_or_raise(self, expected_from: CleanupState, target: CleanupState, reason: str = "") -> CleanupState:
        self._require_initialized("transition_state_or_raise")
        return self.state_machine.transition_or_raise(expected_from, target, reason)

    def assert_state_is(self, expected: CleanupState, reason: str = "") -> None:
        self._require_initialized("assert_state_is")
        self.state_machine.assert_state_is(expected, reason)

    def abort_active_state(self, reason: str) -> CleanupState:
        self._require_initialized("abort_active_state")
        return self.state_machine.abort(reason)

    def acquire_authorization(
        self,
        device_str: str = "cuda:0",
        *,
        ttl_seconds: float = 5.0,
        lock_timeout: Optional[float] = None,
    ) -> Tuple[Optional[WorkspaceClearToken], Dict[str, Any]]:
        self._require_initialized("acquire_authorization")
        to = self.lock_timeout_seconds if lock_timeout is None else float(lock_timeout)
        if not self._coord_lock.acquire(timeout=to):
            # R3.1.2: NEVER mutate shared state machine on lock acquisition timeout!
            return None, {"granted": False, "reason": f"lock_timeout_after_{to}s", "local_only": True}

        entered_acquiring = False
        try:
            if self._boundary_active or self._in_critical_section:
                return None, {
                    "granted": False,
                    "reason": "clear_boundary_already_active",
                    "active_token_id": self._active_token_id,
                }
            if ttl_seconds <= 0:
                return None, {"granted": False, "reason": "invalid_ttl_seconds"}
            if self.state_machine.is_corrupted or self.state_machine.state != CleanupState.IDLE:
                return None, {
                    "granted": False,
                    "reason": f"state_machine_not_idle:{self.state_machine.state!r}",
                }

            self.state_machine.transition_or_raise(CleanupState.IDLE, CleanupState.ACQUIRING, f"acquire:{device_str}")
            entered_acquiring = True

            # 1. Transaction state
            try:
                tx_state = self.tx_coordinator.inspect_state()
            except BaseException as exc:
                self.state_machine.abort(f"tx_inspect_exc:{exc}")
                self.state_machine.reset_to_idle("acquire_failed")
                return None, {"granted": False, "reason": f"transaction_inspect_exception:{type(exc).__name__}: {exc}"}
            if not tx_state.get("idle", False):
                self.state_machine.abort(f"tx_not_idle:{tx_state.get('state')}")
                self.state_machine.reset_to_idle("acquire_failed")
                return None, {"granted": False, "reason": f"transaction_not_idle:{tx_state.get('state')}:{tx_state.get('reason')}"}

            # 2. Worker state
            w_state = self.worker_registry.inspect_state()
            if not (w_state.get("state_trusted", False) and w_state.get("all_workers_safe", False)):
                self.state_machine.abort(f"workers_unsafe:{w_state.get('status')}")
                self.state_machine.reset_to_idle("acquire_failed")
                return None, {"granted": False, "reason": f"workers_not_safe:{w_state.get('status')}:{w_state.get('reason')}"}

            # 3. Stream registry trust & external stream check (via public locked snapshot)
            s_flags = self.stream_registry.inspect_trust_and_external_flags()
            if not s_flags["registry_available"] or not s_flags["registry_trusted"]:
                self.state_machine.abort("stream_registry_unavailable_or_untrusted")
                self.state_machine.reset_to_idle("acquire_failed")
                return None, {"granted": False, "reason": "stream_registry_unavailable_or_untrusted"}
            if s_flags["unmanaged_external_streams_possible"]:
                self.state_machine.abort("unmanaged_external_streams_possible")
                self.state_machine.reset_to_idle("acquire_failed")
                return None, {"granted": False, "reason": "unmanaged_external_streams_cannot_be_proven_quiescent"}

            # 4. Block ALL admissions & transition ACQUIRING -> VALIDATING atomically
            self._block_all_admissions(device_str)
            now = time.monotonic()
            next_epoch = self._epoch + 1
            object.__setattr__(self, "_epoch", next_epoch)
            token_id = f"tok-{next_epoch}-{secrets.token_hex(6)}"
            cleanup_tx_id = f"ctx-{next_epoch}-{secrets.token_hex(8)}"
            expires_at = now + float(ttl_seconds)
            token = WorkspaceClearToken(
                token_id=token_id,
                coordinator_id=self.coordinator_id,
                device_str=str(device_str),
                epoch=next_epoch,
                tx_version=self.tx_coordinator.version,
                worker_version=self.worker_registry.version,
                stream_version=self.stream_registry.version,
                issued_at_monotonic=now,
                expires_at_monotonic=expires_at,
                _issuer_nonce=self._secret_nonce,
                cleanup_tx_id=cleanup_tx_id,
            )
            object.__setattr__(self, "_boundary_active", True)
            object.__setattr__(self, "_active_token_id", token_id)
            object.__setattr__(self, "_active_token_epoch", next_epoch)
            object.__setattr__(self, "_active_cleanup_tx_id", cleanup_tx_id)
            object.__setattr__(self, "_active_token_expires_at_monotonic", expires_at)
            self.state_machine.transition_or_raise(CleanupState.ACQUIRING, CleanupState.VALIDATING, f"token_issued:{token_id}")
            return token, {
                "granted": True,
                "token_id": token_id,
                "cleanup_tx_id": cleanup_tx_id,
                "device_str": str(device_str),
                "epoch": next_epoch,
                "ttl_seconds": float(ttl_seconds),
                "expires_at_monotonic": expires_at,
            }
        except InvalidStateTransitionError as exc:
            if entered_acquiring:
                object.__setattr__(self, "_boundary_active", False)
                object.__setattr__(self, "_active_token_id", None)
                object.__setattr__(self, "_active_token_epoch", None)
                object.__setattr__(self, "_active_cleanup_tx_id", None)
                object.__setattr__(self, "_active_token_expires_at_monotonic", None)
                self._unblock_all_admissions()
                if not self.state_machine.is_corrupted:
                    if self.state_machine.state not in (CleanupState.IDLE, CleanupState.COMPLETED, CleanupState.ABORTED):
                        self.state_machine.abort("acquire_transition_failed")
                    if self.state_machine.state in (CleanupState.COMPLETED, CleanupState.ABORTED):
                        self.state_machine.reset_to_idle("acquire_transition_failed")
            return None, {"granted": False, "reason": f"state_transition_failed:{exc}"}
        finally:
            self._coord_lock.release()

    def revoke_active_boundary(self, reason: str = "explicit_revocation", *, lock_timeout: Optional[float] = None) -> bool:
        """Revokes the active boundary. Waits for any active cleanup_critical_section to finish first."""
        to = self.lock_timeout_seconds if lock_timeout is None else float(lock_timeout)
        with self._coord_lock.hold(timeout=to):
            if self._in_critical_section:
                return False
            if self._active_token_id is not None:
                self._revoked_tokens[self._active_token_id] = reason
            object.__setattr__(self, "_boundary_active", False)
            object.__setattr__(self, "_active_token_id", None)
            object.__setattr__(self, "_active_token_epoch", None)
            object.__setattr__(self, "_active_cleanup_tx_id", None)
            object.__setattr__(self, "_active_token_expires_at_monotonic", None)
            self._unblock_all_admissions()
            if self.state_machine.state not in (CleanupState.IDLE, CleanupState.COMPLETED):
                self.state_machine.abort(f"revoked:{reason}")
                self.state_machine.reset_to_idle("revoked")
            return True

    def revoke_token_if_active(self, token: Any, reason: str = "caller_abort", *, lock_timeout: Optional[float] = None) -> bool:
        """Revokes ONLY if `token` is the currently active authentic token (prevents cross-thread sabotage)."""
        to = self.lock_timeout_seconds if lock_timeout is None else float(lock_timeout)
        with self._coord_lock.hold(timeout=to):
            if self._in_critical_section:
                return False
            if (
                isinstance(token, WorkspaceClearToken)
                and token.coordinator_id == self.coordinator_id
                and token._issuer_nonce == self._secret_nonce
                and self._boundary_active
                and self._active_token_id == token.token_id
            ):
                self._revoked_tokens[token.token_id] = reason
                object.__setattr__(self, "_boundary_active", False)
                object.__setattr__(self, "_active_token_id", None)
                object.__setattr__(self, "_active_token_epoch", None)
                object.__setattr__(self, "_active_cleanup_tx_id", None)
                object.__setattr__(self, "_active_token_expires_at_monotonic", None)
                self._unblock_all_admissions()
                if self.state_machine.state not in (CleanupState.IDLE, CleanupState.COMPLETED):
                    self.state_machine.abort(f"revoked:{reason}")
                    self.state_machine.reset_to_idle("revoked")
                return True
            return False

    def _is_active_authentic_token_unlocked(self, token: Any) -> bool:
        return (
            isinstance(token, WorkspaceClearToken)
            and token.coordinator_id == self.coordinator_id
            and token._issuer_nonce == self._secret_nonce
            and self._boundary_active
            and self._active_token_id == token.token_id
        )

    def _validate_token_unlocked(self, token: Any, device_str: str) -> Dict[str, Any]:
        if not isinstance(token, WorkspaceClearToken):
            return {"valid": False, "reason": f"invalid_token_type:{type(token).__name__}"}
        if token.coordinator_id != self.coordinator_id or token._issuer_nonce != self._secret_nonce:
            return {"valid": False, "reason": "forged_or_foreign_token"}
        if token.token_id in self._consumed_tokens:
            return {"valid": False, "reason": "token_already_consumed"}
        if token.token_id in self._revoked_tokens:
            return {"valid": False, "reason": f"token_revoked:{self._revoked_tokens[token.token_id]}"}
        if not self._boundary_active or self._active_token_id != token.token_id:
            return {"valid": False, "reason": "boundary_not_active_for_token"}
        if token.device_str != str(device_str):
            return {"valid": False, "reason": f"device_mismatch:token={token.device_str},requested={device_str}"}
        if token.epoch != self._epoch or token.epoch != self._active_token_epoch:
            return {"valid": False, "reason": f"runtime_epoch_mismatch:token={token.epoch},current={self._epoch}"}
        if token.tx_version != self.tx_coordinator.version:
            return {"valid": False, "reason": "tx_version_changed"}
        if token.worker_version != self.worker_registry.version:
            return {"valid": False, "reason": "worker_version_changed"}
        if token.stream_version != self.stream_registry.version:
            return {"valid": False, "reason": "stream_version_changed"}
        if not token.cleanup_tx_id or token.cleanup_tx_id != self._active_cleanup_tx_id:
            return {"valid": False, "reason": "cleanup_tx_id_mismatch"}
        if token.expires_at_monotonic != self._active_token_expires_at_monotonic:
            return {"valid": False, "reason": "token_expiry_mismatch"}
        # R3.1.8 Option 2 (Strict Fail-Closed): valid strictly when now < expires_at_monotonic;
        # at exact boundary (now == expires_at_monotonic) or later, token is EXPIRED.
        if time.monotonic() >= token.expires_at_monotonic:
            self._revoked_tokens[token.token_id] = "token_expired"
            return {"valid": False, "reason": "token_expired"}
        return {
            "valid": True,
            "reason": None,
            "token_id": token.token_id,
            "cleanup_tx_id": token.cleanup_tx_id,
            "epoch": token.epoch,
        }

    def validate_token(self, token: Any, device_str: str) -> Dict[str, Any]:
        with self._coord_lock.hold(timeout=self.lock_timeout_seconds):
            return self._validate_token_unlocked(token, device_str)

    def _consume_and_release_unlocked(self, token: Any) -> bool:
        """Consumes ONLY if `token` is authentic and releases boundary ONLY if it matches `_active_token_id`."""
        if (
            isinstance(token, WorkspaceClearToken)
            and token.coordinator_id == self.coordinator_id
            and token._issuer_nonce == self._secret_nonce
        ):
            self._consumed_tokens.add(token.token_id)
            if self._active_token_id == token.token_id:
                object.__setattr__(self, "_boundary_active", False)
                object.__setattr__(self, "_active_token_id", None)
                object.__setattr__(self, "_active_token_epoch", None)
                object.__setattr__(self, "_active_cleanup_tx_id", None)
                object.__setattr__(self, "_active_token_expires_at_monotonic", None)
                self._unblock_all_admissions()
                return True
        return False

    def issue_internal_cleanup_capability(self, token: Any) -> InternalCleanupCapability:
        """Mint an InternalCleanupCapability bound strictly to the currently active authentic cleanup transaction."""
        self._require_initialized("issue_internal_cleanup_capability")
        with self._coord_lock.hold(timeout=self.lock_timeout_seconds):
            if not self._is_active_authentic_token_unlocked(token):
                raise CriticalSectionRefusedError(
                    "REFUSED_UNAUTHORIZED",
                    "cannot_issue_cleanup_capability_for_inactive_or_forged_token",
                )
            if (
                token.token_id in self._revoked_tokens
                or token.token_id in self._consumed_tokens
                or not token.cleanup_tx_id
                or token.cleanup_tx_id != self._active_cleanup_tx_id
                or token.expires_at_monotonic != self._active_token_expires_at_monotonic
            ):
                raise CriticalSectionRefusedError(
                    "REFUSED_UNAUTHORIZED",
                    "cannot_issue_cleanup_capability_for_revoked_or_mismatched_transaction",
                )
            if time.monotonic() >= token.expires_at_monotonic:
                self._revoked_tokens[token.token_id] = "token_expired"
                raise CriticalSectionRefusedError(
                    "REFUSED_UNAUTHORIZED",
                    "token_expired",
                )
            return InternalCleanupCapability(
                token_id=token.token_id,
                coordinator_id=self.coordinator_id,
                epoch=token.epoch,
                cleanup_tx_id=token.cleanup_tx_id,
                expires_at_monotonic=token.expires_at_monotonic,
                _issuer_nonce=self._secret_nonce,
            )

    def _verify_internal_cleanup_capability_unlocked(
        self, cap: Any, *, require_critical_section: bool = True
    ) -> bool:
        """Caller MUST hold Level 1 `_coord_lock`.

        R3.1.8 Option 2 (Strict Fail-Closed End-to-End TTL):
        Atomically verifies live boundary, active critical section, owning thread, state machine,
        revocation/consumption status, coordinator, token, epoch, unique cleanup_tx_id, secret nonce,
        AND strict monotonic TTL (`time.monotonic() < expires_at_monotonic`) under continuous Level 1
        `_coord_lock` before any authorized stream mutation can execute.
        """
        if type(cap) is not InternalCleanupCapability:
            return False
        if (
            not self._boundary_active
            or self._active_token_id is None
            or self._active_cleanup_tx_id is None
            or self._active_token_expires_at_monotonic is None
        ):
            return False
        if require_critical_section:
            if not self._in_critical_section:
                return False
            if self._active_owner_thread_id != threading.get_ident():
                return False
            if self.state_machine.state not in (CleanupState.CRITICAL_SECTION, CleanupState.CLEARING):
                return False
        if cap.token_id in self._revoked_tokens or cap.token_id in self._consumed_tokens:
            return False
        if not (
            cap.coordinator_id == self.coordinator_id
            and cap.token_id == self._active_token_id
            and cap.epoch == self._active_token_epoch
            and cap.cleanup_tx_id == self._active_cleanup_tx_id
            and cap.expires_at_monotonic == self._active_token_expires_at_monotonic
            and secrets.compare_digest(cap._issuer_nonce, self._secret_nonce)
        ):
            return False
        # Strict Option 2 TTL enforcement under Level 1 _coord_lock:
        # Exact boundary (now == expires_at_monotonic) and past expiry are refused fail-closed.
        if time.monotonic() >= self._active_token_expires_at_monotonic:
            return False
        return True

    def _verify_internal_cleanup_capability_lockfree_under_l2(self, cap: Any) -> bool:
        """Lock-free post-Level-2-lock Capability & TTL re-verification (R3.1.9).

        Caller MUST already hold Level 1 `_coord_lock` AND Level 2 `ManagedStreamRegistry._lock`.
        Acquires ZERO locks (specifically does NOT touch `CleanupStateMachine._lock` which is Level 2,
        avoiding any Level 2 -> Level 2 OrderedRLock violation; state machine immutability is already
        guaranteed by continuous ownership of Level 1 `_coord_lock`).
        """
        if not self._coord_lock.is_held_by_current_thread():
            return False
        if type(cap) is not InternalCleanupCapability:
            return False
        if (
            not self._boundary_active
            or not self._in_critical_section
            or self._atomic_unregister_active is not True
            or self._active_owner_thread_id != threading.get_ident()
            or self._active_token_id is None
            or self._active_cleanup_tx_id is None
            or self._active_token_expires_at_monotonic is None
        ):
            return False
        if cap.token_id in self._revoked_tokens or cap.token_id in self._consumed_tokens:
            return False
        if not (
            cap.coordinator_id == self.coordinator_id
            and cap.token_id == self._active_token_id
            and cap.epoch == self._active_token_epoch
            and cap.cleanup_tx_id == self._active_cleanup_tx_id
            and cap.expires_at_monotonic == self._active_token_expires_at_monotonic
            and secrets.compare_digest(cap._issuer_nonce, self._secret_nonce)
        ):
            return False
        if time.monotonic() >= self._active_token_expires_at_monotonic:
            return False
        return True

    def _is_authorized_atomic_unregister_in_progress(self) -> bool:
        return (
            self._coord_lock.is_held_by_current_thread()
            and self._atomic_unregister_active is True
            and self._in_critical_section is True
            and self._active_owner_thread_id == threading.get_ident()
        )

    def verify_internal_cleanup_capability(self, cap: Any) -> bool:
        """Read-only check of whether an InternalCleanupCapability is currently valid inside an active critical section."""
        self._require_initialized("verify_internal_cleanup_capability")
        with self._coord_lock.hold(timeout=self.lock_timeout_seconds):
            return self._verify_internal_cleanup_capability_unlocked(cap, require_critical_section=True)

    def execute_authorized_stream_unregister(
        self,
        cap: Any,
        stream_id: str,
        *,
        lock_timeout: Optional[float] = None,
    ) -> bool:
        """Atomically verify capability AND unregister stream under continuous Level 1 `_coord_lock` -> Level 2 `StreamRegistry._lock`."""
        self._require_initialized("execute_authorized_stream_unregister")
        to = self.lock_timeout_seconds if lock_timeout is None else float(lock_timeout)
        with self._coord_lock.hold(timeout=to):
            if not self._verify_internal_cleanup_capability_unlocked(cap, require_critical_section=True):
                raise StreamAdmissionError(
                    "Invalid, revoked, expired, foreign, or outside-critical-section InternalCleanupCapability refused"
                )
            object.__setattr__(self, "_atomic_unregister_active", True)
            try:
                return self.stream_registry._atomic_unregister_under_coordinator_lock(
                    stream_id, cleanup_capability=cap
                )
            finally:
                object.__setattr__(self, "_atomic_unregister_active", False)

    def verify_final_clear_authorization_unlocked(self, token: Any, device_str: str) -> Dict[str, Any]:
        """R3.1.9/R3.1.10 Final Authorization & TTL Gate immediately before invoking irreversible `clear_fn()`.

        Lock & side-effect contract (Option 1 — verified in R3.1.10):
        - Caller MUST already hold Level 1 `BoundaryManager._coord_lock` inside an active `cleanup_critical_section()`.
        - Acquires Level 2 `CleanupStateMachine._lock` strictly in `L1 -> L2` order via `self.state_machine.is_corrupted`
          and `self.state_machine.state` (2 legal Level 2 lock acquisitions on the valid path, strictly BEFORE the final
          `time.monotonic()` check; 0 reverse locks, 0 L2->L2 locks).
        - Performs ZERO I/O and ZERO external callbacks across the entire gate, and performs ZERO lock acquisitions,
          ZERO I/O, and ZERO external callbacks AFTER `now = time.monotonic()` before returning to invoke `clear_fn()`.
        - Checks all 11 invariants including strict `time.monotonic() < expires_at_monotonic`.
        """
        self._require_initialized("verify_final_clear_authorization_unlocked")
        if not self._coord_lock.is_held_by_current_thread():
            return {"valid": False, "reason": "coord_lock_not_held_by_current_thread"}
        if not self._in_critical_section or self._active_owner_thread_id != threading.get_ident():
            return {"valid": False, "reason": "caller_not_critical_section_owner"}
        if (
            not self._boundary_active
            or self._active_token_id is None
            or self._active_cleanup_tx_id is None
            or self._active_token_expires_at_monotonic is None
        ):
            return {"valid": False, "reason": "cleanup_boundary_not_active"}
        if type(token) is not WorkspaceClearToken:
            return {"valid": False, "reason": f"invalid_token_type:{type(token).__name__}"}
        if token.coordinator_id != self.coordinator_id or not secrets.compare_digest(
            token._issuer_nonce, self._secret_nonce
        ):
            return {"valid": False, "reason": "forged_or_foreign_token"}
        if token.token_id != self._active_token_id:
            return {"valid": False, "reason": "active_token_id_mismatch"}
        if token.device_str != str(device_str):
            return {"valid": False, "reason": f"device_mismatch:token={token.device_str},requested={device_str}"}
        if token.epoch != self._active_token_epoch or token.epoch != self._epoch:
            return {"valid": False, "reason": "epoch_mismatch"}
        if not token.cleanup_tx_id or token.cleanup_tx_id != self._active_cleanup_tx_id:
            return {"valid": False, "reason": "cleanup_tx_id_mismatch"}
        if token.token_id in self._consumed_tokens:
            return {"valid": False, "reason": "token_already_consumed"}
        if token.token_id in self._revoked_tokens:
            return {"valid": False, "reason": f"token_revoked:{self._revoked_tokens[token.token_id]}"}
        if self.state_machine.is_corrupted or self.state_machine.state != CleanupState.CLEARING:
            return {"valid": False, "reason": f"invalid_state_for_clear_api:{self.state_machine.state!r}"}
        if token.expires_at_monotonic != self._active_token_expires_at_monotonic:
            return {"valid": False, "reason": "token_expiry_mismatch"}
        now = time.monotonic()
        if now >= self._active_token_expires_at_monotonic:
            return {
                "valid": False,
                "reason": "token_expired",
                "now_monotonic": now,
                "expires_at_monotonic": self._active_token_expires_at_monotonic,
            }
        return {
            "valid": True,
            "reason": None,
            "token_id": token.token_id,
            "cleanup_tx_id": token.cleanup_tx_id,
            "epoch": token.epoch,
            "now_monotonic": now,
            "expires_at_monotonic": self._active_token_expires_at_monotonic,
        }

    def consume_and_release(self, token: Any) -> bool:
        with self._coord_lock.hold(timeout=self.lock_timeout_seconds):
            if self._in_critical_section:
                return False
            released = self._consume_and_release_unlocked(token)
            if released and self.state_machine.state in (CleanupState.COMPLETED, CleanupState.ABORTED):
                self.state_machine.reset_to_idle("consume_and_release")
            return released

    @contextmanager
    def cleanup_critical_section(
        self,
        token: Any,
        device_str: str,
        *,
        current_stream_probe_fn: Optional[Callable[[], Any]],
        lock_timeout: Optional[float] = None,
    ) -> Iterator[Dict[str, Any]]:
        """Atomic critical section holding Level 1 `_coord_lock` continuously across final validation AND `clear_fn()`.

        R3.1.2 Isolation Guarantees:
        - Lock timeout: raises immediately WITHOUT mutating shared state machine or active boundary.
        - Reentrancy: raises immediately WITHOUT touching outer critical section, token, or state machine.
        - Foreign/forged/stale token: raises immediately WITHOUT touching another thread's active boundary/state machine.
        - All state transitions use `transition_or_raise(...)` so any illegal/corrupted state aborts before `yield`.
        """
        self._require_initialized("cleanup_critical_section")
        to = self.lock_timeout_seconds if lock_timeout is None else float(lock_timeout)
        if not self._coord_lock.acquire(timeout=to):
            # R3.1.2 CRITICAL FIX: Do NOT touch self.state_machine when we do NOT own _coord_lock!
            raise CriticalSectionRefusedError(
                "REFUSED_LOCK_TIMEOUT",
                f"lock_timeout_after_{to}s",
                {"lock_acquired": False, "shared_state_mutated": False},
            )

        owns_active_lifecycle = False
        entered_cs = False
        audit: Dict[str, Any] = {}
        try:
            # 0. Same-thread reentrancy guard (MUST NOT touch outer caller's state in finally!)
            if self._in_critical_section:
                raise CriticalSectionRefusedError(
                    "REFUSED_REENTRANT_CLEAR",
                    "cleanup_critical_section_already_active",
                    {"reentrant_blocked": True, "outer_state_preserved": True},
                )

            # Determine whether this caller owns the currently active boundary lifecycle BEFORE
            # mutating any shared state.
            owns_active_lifecycle = self._is_active_authentic_token_unlocked(token)

            # 1. Final token + epoch + version validation under lock
            tok_check = self._validate_token_unlocked(token, device_str)
            audit["token_validation"] = tok_check
            if not tok_check["valid"]:
                if owns_active_lifecycle:
                    self.state_machine.abort(f"token_invalid:{tok_check['reason']}")
                raise CriticalSectionRefusedError("REFUSED_UNAUTHORIZED", str(tok_check["reason"]), audit)

            # 2. Final transaction validation under lock
            try:
                tx_state = self.tx_coordinator.inspect_state()
            except BaseException as exc:
                self.state_machine.abort(f"tx_inspect_exc:{exc}")
                raise CriticalSectionRefusedError("REFUSED_TRANSACTION_NOT_IDLE", f"{type(exc).__name__}: {exc}", audit)
            audit["transaction_state"] = tx_state
            if not tx_state.get("idle", False):
                self.state_machine.abort(f"tx_not_idle:{tx_state.get('state')}")
                raise CriticalSectionRefusedError("REFUSED_TRANSACTION_NOT_IDLE", str(tx_state.get("reason")), audit)

            # 3. Final worker safety validation under lock
            w_state = self.worker_registry.inspect_state()
            audit["worker_state"] = w_state
            if not (w_state.get("state_trusted", False) and w_state.get("all_workers_safe", False)):
                self.state_machine.abort(f"workers_unsafe:{w_state.get('status')}")
                raise CriticalSectionRefusedError(
                    f"REFUSED_{w_state.get('status', 'WORKER_UNSAFE')}",
                    str(w_state.get("reason") or w_state.get("status")),
                    audit,
                )

            # 4. Final stream & three-state Graph Capture validation under lock
            gc_res = self.stream_registry.inspect_all_streams_graph_capture(
                current_stream_probe_fn=current_stream_probe_fn,
                device_str=device_str,
            )
            audit["stream_and_graph_capture"] = gc_res
            if gc_res["overall_state"] != GraphCaptureState.NOT_CAPTURING.value or not gc_res["allowed"]:
                self.state_machine.abort(f"graph_capture:{gc_res['overall_state']}")
                raise CriticalSectionRefusedError(
                    f"REFUSED_GRAPH_CAPTURE_{gc_res['overall_state']}",
                    str(gc_res["reason"]),
                    audit,
                )

            # 5. Checked transitions: VALIDATING -> QUIESCING -> CRITICAL_SECTION
            try:
                self.state_machine.transition_or_raise(CleanupState.VALIDATING, CleanupState.QUIESCING, "pre_critical_section")
                self.state_machine.transition_or_raise(
                    CleanupState.QUIESCING,
                    CleanupState.CRITICAL_SECTION,
                    f"entered_cs:{token.token_id}",
                )
            except InvalidStateTransitionError as exc:
                audit["state_transition_error"] = str(exc)
                raise CriticalSectionRefusedError("REFUSED_INVALID_STATE_TRANSITION", str(exc), audit) from exc

            object.__setattr__(self, "_in_critical_section", True)
            object.__setattr__(self, "_active_owner_thread_id", threading.get_ident())
            entered_cs = True
            yield audit
        except BaseException:
            if entered_cs and not self.state_machine.is_corrupted and self.state_machine.state not in (
                CleanupState.ABORTED,
                CleanupState.COMPLETED,
            ):
                self.state_machine.abort("exception_inside_critical_section")
            raise
        finally:
            if entered_cs:
                object.__setattr__(self, "_in_critical_section", False)
                object.__setattr__(self, "_active_owner_thread_id", None)
            if owns_active_lifecycle:
                self._consume_and_release_unlocked(token)
                if not self.state_machine.is_corrupted:
                    if self.state_machine.state not in (CleanupState.COMPLETED, CleanupState.ABORTED, CleanupState.IDLE):
                        self.state_machine.abort("exited_without_completion")
                    if self.state_machine.state in (CleanupState.COMPLETED, CleanupState.ABORTED):
                        self.state_machine.reset_to_idle("critical_section_exit")
            self._coord_lock.release()
