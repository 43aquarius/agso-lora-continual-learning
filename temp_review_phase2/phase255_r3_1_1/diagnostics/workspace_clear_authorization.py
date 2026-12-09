"""Atomic, deadlock-free WorkspaceClearBoundaryManager, TransactionCoordinator, and cleanup_critical_section.

Phase 2.5.5-R3.1.1 fixes:
- Problem A: Binds ManagedStreamRegistry into admission blocking & epoch invalidation.
- Problem B: Provides `cleanup_critical_section(token, device_str, ...)` holding Level 1 `_coord_lock`
  continuously from final validation through `clear_fn()` execution (eliminating TOCTOU).
- Problem C: Refuses authorization if any worker has `all_workers_safe == False` (including JOINED_WITH_EXCEPTION).
- Problem D: Strict global lock hierarchy Level 1 (_coord_lock) -> Level 2 (tx / worker / stream / state_machine),
  zero callbacks under Level 2 locks.
"""

from contextlib import contextmanager
from dataclasses import dataclass
from enum import Enum
import secrets
import time
from typing import Any, Callable, Dict, Iterator, List, Optional, Tuple

from .cleanup_state_machine import (
    CleanupState,
    CleanupStateMachine,
    LockAcquisitionTimeoutError,
    OrderedRLock,
)
from .stream_registry import GraphCaptureState, ManagedStreamRegistry
from .worker_registry import ManagedWorkerRegistry


class TransactionState(str, Enum):
    IDLE = "IDLE"
    ACTIVE = "ACTIVE"
    UNKNOWN = "UNKNOWN"


class TransactionAdmissionError(RuntimeError):
    """Raised when a new transaction tries to start while a clear boundary is active."""


class CriticalSectionRefusedError(RuntimeError):
    """Raised when entering cleanup_critical_section fails any safety invariant."""

    def __init__(self, status: str, reason: str, audit: Optional[Dict[str, Any]] = None) -> None:
        super().__init__(f"{status}: {reason}")
        self.status = status
        self.reason = reason
        self.audit = audit or {}


class TransactionCoordinator:
    """Deadlock-free transaction coordinator (Level 1 -> Level 2a, zero callbacks under lock)."""

    def __init__(self) -> None:
        self._lock = OrderedRLock(level=2, name="TransactionCoordinator._lock")
        self._coordinator_hook: Optional[Any] = None
        self._active_tx_ids: List[str] = []
        self._tx_counter = 0
        self._version = 0
        self._admission_blocked = False
        self._block_reason = ""
        self._force_unknown = False
        self._unknown_reason = ""
        self._inspect_exception: Optional[BaseException] = None

    def bind_coordinator(self, coordinator: Any) -> None:
        with self._lock.hold():
            self._coordinator_hook = coordinator

    @property
    def version(self) -> int:
        with self._lock.hold():
            return self._version

    def _run_with_coord_lock(self, fn: Callable[[], Any], mutation_event: Optional[str] = None) -> Any:
        coord = self._coordinator_hook
        if coord is not None:
            return coord.run_coordinated_mutation(fn, mutation_event)
        return fn()

    def block_new_transactions(self, reason: str = "clear_boundary_active") -> None:
        with self._lock.hold():
            self._admission_blocked = True
            self._block_reason = reason

    def unblock_new_transactions(self) -> None:
        with self._lock.hold():
            self._admission_blocked = False
            self._block_reason = ""

    def inject_unknown_state(self, enabled: bool = True, reason: str = "injected_tx_unknown") -> None:
        def _op() -> None:
            with self._lock.hold():
                self._force_unknown = bool(enabled)
                self._unknown_reason = reason if enabled else ""
                self._version += 1
        self._run_with_coord_lock(_op, f"tx_unknown:{enabled}")

    def inject_inspect_exception(self, exc: Optional[BaseException]) -> None:
        def _op() -> None:
            with self._lock.hold():
                self._inspect_exception = exc
                self._version += 1
        self._run_with_coord_lock(_op, "tx_inspect_exc_injected")

    def begin_transaction(self, *, bypass_admission_for_test: bool = False) -> str:
        def _op() -> str:
            with self._lock.hold():
                if self._admission_blocked and not bypass_admission_for_test:
                    raise TransactionAdmissionError(
                        f"Cannot begin transaction while admission is blocked: {self._block_reason}"
                    )
                self._tx_counter += 1
                tx_id = f"tx-{self._tx_counter}"
                self._active_tx_ids.append(tx_id)
                self._version += 1
                return tx_id
        return self._run_with_coord_lock(_op, "tx_started")

    def end_transaction(self, tx_id: str) -> None:
        def _op() -> None:
            with self._lock.hold():
                if tx_id in self._active_tx_ids:
                    self._active_tx_ids.remove(tx_id)
                    self._version += 1
        self._run_with_coord_lock(_op, f"tx_ended:{tx_id}")

    def inspect_state(self) -> Dict[str, Any]:
        with self._lock.hold():
            if self._inspect_exception is not None:
                raise self._inspect_exception
            if self._force_unknown:
                return {
                    "state": TransactionState.UNKNOWN.value,
                    "idle": False,
                    "active_tx_ids": list(self._active_tx_ids),
                    "version": self._version,
                    "reason": self._unknown_reason or "transaction_state_unknown",
                }
            if self._active_tx_ids:
                return {
                    "state": TransactionState.ACTIVE.value,
                    "idle": False,
                    "active_tx_ids": list(self._active_tx_ids),
                    "version": self._version,
                    "reason": f"active_transactions:{list(self._active_tx_ids)}",
                }
            return {
                "state": TransactionState.IDLE.value,
                "idle": True,
                "active_tx_ids": [],
                "version": self._version,
                "reason": None,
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


class WorkspaceClearBoundaryManager:
    """Single Level-1 coordinator owning `_coord_lock`, epoch, state machine, and atomic critical section."""

    def __init__(
        self,
        worker_registry: ManagedWorkerRegistry,
        stream_registry: ManagedStreamRegistry,
        tx_coordinator: TransactionCoordinator,
        *,
        lock_timeout_seconds: float = 5.0,
    ) -> None:
        self._coord_lock = OrderedRLock(level=1, name="BoundaryManager._coord_lock")
        self.lock_timeout_seconds = float(lock_timeout_seconds)
        self.coordinator_id = f"coord-{secrets.token_hex(6)}"
        self._secret_nonce = secrets.token_hex(16)
        self.worker_registry = worker_registry
        self.stream_registry = stream_registry
        self.tx_coordinator = tx_coordinator
        self.state_machine = CleanupStateMachine()

        # Bind registries so every state mutation acquires Level 1 -> Level 2 in strict order
        self.worker_registry.bind_coordinator(self)
        self.stream_registry.bind_coordinator(self)
        self.tx_coordinator.bind_coordinator(self)

        self._epoch = 0
        self._boundary_active = False
        self._in_critical_section = False
        self._active_token_id: Optional[str] = None
        self._active_token_epoch: Optional[int] = None
        self._consumed_tokens: set = set()
        self._revoked_tokens: Dict[str, str] = {}

    @property
    def epoch(self) -> int:
        with self._coord_lock.hold(timeout=self.lock_timeout_seconds):
            return self._epoch

    def run_coordinated_mutation(self, fn: Callable[[], Any], mutation_event: Optional[str] = None) -> Any:
        """Executes a registry state mutation under Level 1 -> Level 2 strict lock order.

        If `fn()` succeeds (mutated state), increments `_epoch` and revokes any active token.
        If `fn()` raises (e.g. admission rejected), runtime state did NOT mutate and active token remains intact.
        """
        with self._coord_lock.hold(timeout=self.lock_timeout_seconds):
            res = fn()
            self._epoch += 1
            if self._boundary_active and self._active_token_id is not None:
                self._revoked_tokens[self._active_token_id] = f"runtime_state_mutated:{mutation_event or 'unknown'}"
            return res

    def _unblock_all_admissions(self) -> None:
        self.worker_registry.unblock_new_workers()
        self.tx_coordinator.unblock_new_transactions()
        self.stream_registry.unblock_stream_mutations()

    def _block_all_admissions(self, device_str: str) -> None:
        reason = f"clear_boundary:{device_str}"
        self.worker_registry.block_new_workers(reason=reason)
        self.tx_coordinator.block_new_transactions(reason=reason)
        self.stream_registry.block_stream_mutations(reason=reason)

    def acquire_authorization(
        self,
        device_str: str = "cuda:0",
        *,
        ttl_seconds: float = 5.0,
        lock_timeout: Optional[float] = None,
    ) -> Tuple[Optional[WorkspaceClearToken], Dict[str, Any]]:
        """Atomically validates tx, workers, and stream registry, locks all admissions, and issues a single-use token."""
        to = self.lock_timeout_seconds if lock_timeout is None else float(lock_timeout)
        try:
            acquired = self._coord_lock.acquire(timeout=to)
        except LockAcquisitionTimeoutError as exc:
            return None, {"granted": False, "reason": f"lock_timeout:{exc}"}
        if not acquired:
            return None, {"granted": False, "reason": f"lock_timeout_after_{to}s"}

        try:
            if self._boundary_active or self._in_critical_section:
                return None, {
                    "granted": False,
                    "reason": "clear_boundary_already_active",
                    "active_token_id": self._active_token_id,
                }
            if ttl_seconds <= 0:
                return None, {"granted": False, "reason": "invalid_ttl_seconds"}

            self.state_machine.transition(CleanupState.ACQUIRING, f"acquire:{device_str}")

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

            # 2. Worker state (Problem C fix: must be all_workers_safe!)
            w_state = self.worker_registry.inspect_state()
            if not (w_state.get("state_trusted", False) and w_state.get("all_workers_safe", False)):
                self.state_machine.abort(f"workers_unsafe:{w_state.get('status')}")
                self.state_machine.reset_to_idle("acquire_failed")
                return None, {"granted": False, "reason": f"workers_not_safe:{w_state.get('status')}:{w_state.get('reason')}"}

            # 3. Stream registry trust & external stream check (Problem A fix)
            if not self.stream_registry._registry_available or not self.stream_registry._registry_trusted:
                self.state_machine.abort("stream_registry_unavailable_or_untrusted")
                self.state_machine.reset_to_idle("acquire_failed")
                return None, {"granted": False, "reason": "stream_registry_unavailable_or_untrusted"}
            if self.stream_registry._unmanaged_external_streams_possible:
                self.state_machine.abort("unmanaged_external_streams_possible")
                self.state_machine.reset_to_idle("acquire_failed")
                return None, {"granted": False, "reason": "unmanaged_external_streams_cannot_be_proven_quiescent"}

            # 4. Block ALL admissions (workers, transactions, streams) under Level 1 lock
            self._block_all_admissions(device_str)

            now = time.monotonic()
            self._epoch += 1
            token_id = f"tok-{self._epoch}-{secrets.token_hex(6)}"
            token = WorkspaceClearToken(
                token_id=token_id,
                coordinator_id=self.coordinator_id,
                device_str=str(device_str),
                epoch=self._epoch,
                tx_version=self.tx_coordinator.version,
                worker_version=self.worker_registry.version,
                stream_version=self.stream_registry.version,
                issued_at_monotonic=now,
                expires_at_monotonic=now + float(ttl_seconds),
                _issuer_nonce=self._secret_nonce,
            )
            self._boundary_active = True
            self._active_token_id = token_id
            self._active_token_epoch = self._epoch
            self.state_machine.transition(CleanupState.VALIDATING, f"token_issued:{token_id}")
            return token, {
                "granted": True,
                "token_id": token_id,
                "device_str": str(device_str),
                "epoch": self._epoch,
                "ttl_seconds": float(ttl_seconds),
            }
        finally:
            self._coord_lock.release()

    def revoke_active_boundary(self, reason: str = "explicit_revocation", *, lock_timeout: Optional[float] = None) -> bool:
        """Revokes the active boundary. Waits for any active cleanup_critical_section to finish first."""
        to = self.lock_timeout_seconds if lock_timeout is None else float(lock_timeout)
        with self._coord_lock.hold(timeout=to):
            if self._active_token_id is not None:
                self._revoked_tokens[self._active_token_id] = reason
            self._boundary_active = False
            self._active_token_id = None
            self._active_token_epoch = None
            self._unblock_all_admissions()
            if self.state_machine.state not in (CleanupState.IDLE, CleanupState.COMPLETED):
                self.state_machine.abort(f"revoked:{reason}")
                self.state_machine.reset_to_idle("revoked")
            return True

    def _validate_token_unlocked(self, token: Any, device_str: str) -> Dict[str, Any]:
        """Must be called while holding `_coord_lock`."""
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
        if time.monotonic() > token.expires_at_monotonic:
            self._revoked_tokens[token.token_id] = "token_expired"
            return {"valid": False, "reason": "token_expired"}
        return {"valid": True, "reason": None, "token_id": token.token_id, "epoch": token.epoch}

    def validate_token(self, token: Any, device_str: str) -> Dict[str, Any]:
        with self._coord_lock.hold(timeout=self.lock_timeout_seconds):
            return self._validate_token_unlocked(token, device_str)

    def _consume_and_release_unlocked(self, token: Any) -> None:
        if isinstance(token, WorkspaceClearToken) and token.coordinator_id == self.coordinator_id and token._issuer_nonce == self._secret_nonce:
            self._consumed_tokens.add(token.token_id)
            if self._active_token_id == token.token_id:
                self._boundary_active = False
                self._active_token_id = None
                self._active_token_epoch = None
                self._unblock_all_admissions()

    def consume_and_release(self, token: Any) -> None:
        with self._coord_lock.hold(timeout=self.lock_timeout_seconds):
            self._consume_and_release_unlocked(token)
            if self.state_machine.state in (CleanupState.COMPLETED, CleanupState.ABORTED):
                self.state_machine.reset_to_idle("consume_and_release")

    @contextmanager
    def cleanup_critical_section(
        self,
        token: Any,
        device_str: str,
        *,
        current_stream_probe_fn: Optional[Callable[[], Any]],
        lock_timeout: Optional[float] = None,
    ) -> Iterator[Dict[str, Any]]:
        """Atomic critical section holding `_coord_lock` continuously across final validation AND `clear_fn()`.

        Eliminates TOCTOU: no other thread can revoke the token, start a worker, start a transaction,
        or register/mutate a stream between final validation and `clear_fn()` completion.
        """
        to = self.lock_timeout_seconds if lock_timeout is None else float(lock_timeout)
        if not self._coord_lock.acquire(timeout=to):
            self.state_machine.abort(f"lock_timeout:{to}s")
            self.state_machine.reset_to_idle("lock_timeout")
            raise CriticalSectionRefusedError("REFUSED_LOCK_TIMEOUT", f"lock_timeout_after_{to}s")

        entered_cs = False
        audit: Dict[str, Any] = {}
        try:
            if self._in_critical_section:
                raise CriticalSectionRefusedError("REFUSED_REENTRANT_CLEAR", "cleanup_critical_section_already_active")

            # 1. Final token + epoch + version validation under lock
            tok_check = self._validate_token_unlocked(token, device_str)
            audit["token_validation"] = tok_check
            if not tok_check["valid"]:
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

            # 3. Final worker safety validation under lock (Problem C)
            w_state = self.worker_registry.inspect_state()
            audit["worker_state"] = w_state
            if not (w_state.get("state_trusted", False) and w_state.get("all_workers_safe", False)):
                self.state_machine.abort(f"workers_unsafe:{w_state.get('status')}")
                raise CriticalSectionRefusedError(
                    f"REFUSED_{w_state.get('status', 'WORKER_UNSAFE')}",
                    str(w_state.get("reason") or w_state.get("status")),
                    audit,
                )

            # 4. Final stream & three-state Graph Capture validation under lock (Problem A)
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

            # Transition to CRITICAL_SECTION while STILL holding `_coord_lock`!
            if self.state_machine.state == CleanupState.VALIDATING:
                self.state_machine.transition(CleanupState.QUIESCING, "pre_critical_section")
            self.state_machine.transition(CleanupState.CRITICAL_SECTION, f"entered_cs:{token.token_id}")
            self._in_critical_section = True
            entered_cs = True
            yield audit
        except BaseException:
            if entered_cs and self.state_machine.state != CleanupState.ABORTED:
                self.state_machine.abort("exception_inside_critical_section")
            raise
        finally:
            self._in_critical_section = False
            self._consume_and_release_unlocked(token)
            if self.state_machine.state not in (CleanupState.COMPLETED, CleanupState.ABORTED):
                self.state_machine.abort("exited_without_completion")
            self.state_machine.reset_to_idle("critical_section_exit")
            self._coord_lock.release()
