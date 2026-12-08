"""Boundary-scoped authorization manager, transaction coordinator, and single-use tokens.

Phase 2.5.5-R3.1 experimental module. Does NOT modify production training scripts.

Security guarantee scope:
- Provides reliable in-process state coordination and prevents accidental caller-supplied
  boolean bypasses (`authorized_boundary=True`).
- Does NOT claim cryptographic tamper resistance against malicious code inside the same
  Python interpreter process.
"""

from dataclasses import dataclass
from enum import Enum
import secrets
import threading
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

from .stream_registry import ManagedStreamRegistry
from .worker_registry import ManagedWorkerRegistry


class TransactionState(str, Enum):
    IDLE = "IDLE"
    ACTIVE = "ACTIVE"
    UNKNOWN = "UNKNOWN"


class TransactionAdmissionError(RuntimeError):
    """Raised when a new transaction tries to start while a clear boundary is held."""


class TransactionCoordinator:
    """Tracks training/M5 transaction lifecycle with boundary admission control."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._active_tx_ids: List[str] = []
        self._tx_counter = 0
        self._admission_blocked = False
        self._block_reason = ""
        self._force_unknown = False
        self._unknown_reason = ""
        self._inspect_exception: Optional[BaseException] = None
        self._mutation_listeners: List[Callable[[str], None]] = []

    def add_mutation_listener(self, cb: Callable[[str], None]) -> None:
        with self._lock:
            self._mutation_listeners.append(cb)

    def _notify_mutation(self, event: str) -> None:
        for cb in list(self._mutation_listeners):
            cb(event)

    def block_new_transactions(self, reason: str = "clear_boundary_active") -> None:
        with self._lock:
            self._admission_blocked = True
            self._block_reason = reason

    def unblock_new_transactions(self) -> None:
        with self._lock:
            self._admission_blocked = False
            self._block_reason = ""

    def inject_unknown_state(self, enabled: bool = True, reason: str = "injected_tx_unknown") -> None:
        with self._lock:
            self._force_unknown = bool(enabled)
            self._unknown_reason = reason if enabled else ""

    def inject_inspect_exception(self, exc: Optional[BaseException]) -> None:
        with self._lock:
            self._inspect_exception = exc

    def begin_transaction(self, *, bypass_admission_for_test: bool = False) -> str:
        with self._lock:
            if self._admission_blocked and not bypass_admission_for_test:
                self._notify_mutation("tx_admission_rejected_during_boundary")
                raise TransactionAdmissionError(
                    f"Cannot begin transaction while admission is blocked: {self._block_reason}"
                )
            self._tx_counter += 1
            tx_id = f"tx-{self._tx_counter}"
            self._active_tx_ids.append(tx_id)
            self._notify_mutation(f"tx_started:{tx_id}")
            return tx_id

    def end_transaction(self, tx_id: str) -> None:
        with self._lock:
            if tx_id in self._active_tx_ids:
                self._active_tx_ids.remove(tx_id)
                self._notify_mutation(f"tx_ended:{tx_id}")

    def inspect_state(self) -> Dict[str, Any]:
        with self._lock:
            if self._inspect_exception is not None:
                raise self._inspect_exception
            if self._force_unknown:
                return {
                    "state": TransactionState.UNKNOWN.value,
                    "idle": False,
                    "active_tx_ids": list(self._active_tx_ids),
                    "reason": self._unknown_reason or "transaction_state_unknown",
                }
            if self._active_tx_ids:
                return {
                    "state": TransactionState.ACTIVE.value,
                    "idle": False,
                    "active_tx_ids": list(self._active_tx_ids),
                    "reason": f"active_transactions:{list(self._active_tx_ids)}",
                }
            return {
                "state": TransactionState.IDLE.value,
                "idle": True,
                "active_tx_ids": [],
                "reason": None,
            }


@dataclass(frozen=True)
class WorkspaceClearToken:
    """Single-use capability token issued exclusively by WorkspaceClearBoundaryManager."""

    token_id: str
    coordinator_id: str
    device_str: str
    epoch: int
    issued_at_monotonic: float
    expires_at_monotonic: float
    _issuer_nonce: str


class WorkspaceClearBoundaryManager:
    """Exclusive runtime coordinator for issuing, validating, and consuming clear tokens.

    Prevents:
    - Caller-forged booleans (`authorized_boundary=True`).
    - Concurrent overlapping workspace clear requests.
    - New managed workers or transactions entering an active clear boundary.
    - Token reuse, expiration bypass, device mismatch, or post-issuance runtime drift.
    """

    def __init__(
        self,
        worker_registry: ManagedWorkerRegistry,
        stream_registry: ManagedStreamRegistry,
        tx_coordinator: TransactionCoordinator,
    ) -> None:
        self._lock = threading.RLock()
        self.coordinator_id = f"coord-{secrets.token_hex(6)}"
        self._secret_nonce = secrets.token_hex(16)
        self.worker_registry = worker_registry
        self.stream_registry = stream_registry
        self.tx_coordinator = tx_coordinator

        self._epoch = 0
        self._boundary_active = False
        self._active_token_id: Optional[str] = None
        self._active_token_device: Optional[str] = None
        self._active_token_epoch: Optional[int] = None
        self._active_token_expires: float = 0.0
        self._consumed_tokens: set = set()
        self._revoked_tokens: Dict[str, str] = {}

        # Any unexpected runtime mutation while a boundary is active revokes the active token
        self.worker_registry.add_mutation_listener(self._on_runtime_mutation)
        self.tx_coordinator.add_mutation_listener(self._on_runtime_mutation)

    def _on_runtime_mutation(self, event: str) -> None:
        with self._lock:
            # Rejections of new work do not mutate runtime state and keep the active boundary intact
            if event.endswith("_rejected_during_boundary"):
                return
            self._epoch += 1
            if self._boundary_active and self._active_token_id is not None:
                self._revoked_tokens[self._active_token_id] = f"runtime_state_changed:{event}"

    def acquire_authorization(
        self,
        device_str: str = "cuda:0",
        *,
        ttl_seconds: float = 5.0,
    ) -> Tuple[Optional[WorkspaceClearToken], Dict[str, Any]]:
        """Attempts to establish an exclusive clear boundary and issue a single-use token."""
        with self._lock:
            if self._boundary_active:
                return None, {
                    "granted": False,
                    "reason": "clear_boundary_already_active",
                    "active_token_id": self._active_token_id,
                }
            if ttl_seconds <= 0:
                return None, {
                    "granted": False,
                    "reason": "invalid_ttl_seconds",
                }

            # 1. Inspect transaction coordinator (fail-closed on exception or non-IDLE)
            try:
                tx_state = self.tx_coordinator.inspect_state()
            except BaseException as exc:
                return None, {
                    "granted": False,
                    "reason": f"transaction_inspect_exception:{type(exc).__name__}: {exc}",
                }
            if not tx_state.get("idle", False):
                return None, {
                    "granted": False,
                    "reason": f"transaction_not_idle:{tx_state.get('state')}:{tx_state.get('reason')}",
                }

            # 2. Inspect worker registry (fail-closed on untrusted or any non-joined worker)
            w_state = self.worker_registry.inspect_state()
            if not (w_state.get("state_trusted", False) and w_state.get("all_joined", False)):
                return None, {
                    "granted": False,
                    "reason": f"workers_not_quiescent:{w_state.get('status')}:{w_state.get('reason')}",
                }

            # 3. Lock admission for both workers and transactions before issuing token
            self.worker_registry.block_new_workers(reason=f"clear_boundary:{device_str}")
            self.tx_coordinator.block_new_transactions(reason=f"clear_boundary:{device_str}")

            # 4. Re-check after locking admission to close any race window
            try:
                tx_recheck = self.tx_coordinator.inspect_state()
            except BaseException as exc:
                self.worker_registry.unblock_new_workers()
                self.tx_coordinator.unblock_new_transactions()
                return None, {
                    "granted": False,
                    "reason": f"transaction_recheck_exception:{type(exc).__name__}: {exc}",
                }
            w_recheck = self.worker_registry.inspect_state()
            if not (tx_recheck.get("idle", False) and w_recheck.get("state_trusted", False) and w_recheck.get("all_joined", False)):
                self.worker_registry.unblock_new_workers()
                self.tx_coordinator.unblock_new_transactions()
                return None, {
                    "granted": False,
                    "reason": "runtime_state_changed_during_boundary_acquisition",
                }

            now = time.monotonic()
            self._epoch += 1
            token_id = f"tok-{self._epoch}-{secrets.token_hex(6)}"
            token = WorkspaceClearToken(
                token_id=token_id,
                coordinator_id=self.coordinator_id,
                device_str=str(device_str),
                epoch=self._epoch,
                issued_at_monotonic=now,
                expires_at_monotonic=now + float(ttl_seconds),
                _issuer_nonce=self._secret_nonce,
            )
            self._boundary_active = True
            self._active_token_id = token_id
            self._active_token_device = str(device_str)
            self._active_token_epoch = self._epoch
            self._active_token_expires = token.expires_at_monotonic
            return token, {
                "granted": True,
                "token_id": token_id,
                "device_str": str(device_str),
                "epoch": self._epoch,
                "ttl_seconds": float(ttl_seconds),
            }

    def revoke_active_boundary(self, reason: str = "explicit_revocation") -> None:
        with self._lock:
            if self._active_token_id is not None:
                self._revoked_tokens[self._active_token_id] = reason
            self._boundary_active = False
            self._active_token_id = None
            self._active_token_device = None
            self._active_token_epoch = None
            self.worker_registry.unblock_new_workers()
            self.tx_coordinator.unblock_new_transactions()

    def validate_token(self, token: Any, device_str: str) -> Dict[str, Any]:
        """Strictly validates a WorkspaceClearToken against issuer, device, epoch, TTL, and revocation."""
        with self._lock:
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
            if time.monotonic() > token.expires_at_monotonic:
                self._revoked_tokens[token.token_id] = "token_expired"
                return {"valid": False, "reason": "token_expired"}
            return {"valid": True, "reason": None, "token_id": token.token_id, "epoch": token.epoch}

    def consume_and_release(self, token: Any) -> None:
        """Consumes a token (preventing reuse) and releases the exclusive clear boundary."""
        with self._lock:
            if isinstance(token, WorkspaceClearToken) and token.coordinator_id == self.coordinator_id and token._issuer_nonce == self._secret_nonce:
                self._consumed_tokens.add(token.token_id)
                if self._active_token_id == token.token_id:
                    self._boundary_active = False
                    self._active_token_id = None
                    self._active_token_device = None
                    self._active_token_epoch = None
                    self.worker_registry.unblock_new_workers()
                    self.tx_coordinator.unblock_new_transactions()
