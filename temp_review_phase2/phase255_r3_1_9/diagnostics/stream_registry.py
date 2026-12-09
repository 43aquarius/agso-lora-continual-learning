"""Managed CUDA stream registry with conservative default, boundary coupling, and version-verified sync (Phase 2.5.5-R3.1.2)."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import time
from typing import Any, Callable, Dict, List, Optional

from .cleanup_state_machine import OrderedRLock


class StreamAdmissionError(RuntimeError):
    """Raised when a stream mutation is attempted while a cleanup boundary is active."""


class GraphCaptureState(str, Enum):
    NOT_CAPTURING = "NOT_CAPTURING"
    CAPTURING = "CAPTURING"
    UNKNOWN = "UNKNOWN"


@dataclass
class ManagedStreamRecord:
    stream_id: str
    stream_obj: Any
    device_str: str
    is_capturing_fn: Optional[Callable[[], Any]]
    synchronize_fn: Optional[Callable[[], Any]]
    registered_at_monotonic: float


def evaluate_single_graph_capture_probe(probe_fn: Optional[Callable[[], Any]]) -> Dict[str, Any]:
    if probe_fn is None or not callable(probe_fn):
        return {"state": GraphCaptureState.UNKNOWN.value, "allowed": False, "reason": "graph_capture_probe_missing"}
    try:
        raw = probe_fn()
    except BaseException as exc:
        return {
            "state": GraphCaptureState.UNKNOWN.value,
            "allowed": False,
            "reason": f"graph_capture_probe_exception:{type(exc).__name__}: {exc}",
        }
    if raw is False:
        return {"state": GraphCaptureState.NOT_CAPTURING.value, "allowed": True, "reason": None}
    if raw is True:
        return {"state": GraphCaptureState.CAPTURING.value, "allowed": False, "reason": "cuda_graph_capture_active"}
    return {
        "state": GraphCaptureState.UNKNOWN.value,
        "allowed": False,
        "reason": f"graph_capture_probe_non_bool:{type(raw).__name__}={raw!r}",
    }


@dataclass(frozen=True)
class InternalCleanupCapability:
    """Unforgeable capability minted exclusively by an active WorkspaceClearBoundaryManager cleanup transaction.

    R3.1.8 Option 2 (Strict Fail-Closed End-to-End TTL):
    Bound to coordinator_id, token_id, epoch, unique per-transaction cleanup_tx_id,
    expires_at_monotonic, and secret _issuer_nonce. Valid strictly while
    time.monotonic() < expires_at_monotonic inside the active critical section on the owning thread.
    """

    token_id: str
    coordinator_id: str
    epoch: int
    cleanup_tx_id: str
    expires_at_monotonic: float
    _issuer_nonce: str

    def __init_subclass__(cls, **kwargs: Any) -> None:
        raise TypeError("InternalCleanupCapability is sealed and cannot be subclassed")


class ManagedStreamRegistry:
    """Deadlock-free stream registry with strict admission enforcement, capability-gated cleanup, and protected attrs."""

    _PROTECTED_ATTRS = frozenset(
        {
            "_lock",
            "_coordinator",
            "_streams",
            "_unmanaged_external_streams_possible",
            "_registry_available",
            "_registry_trusted",
            "_untrusted_reason",
            "_admission_blocked",
            "_block_reason",
            "_version",
            "_initialized",
        }
    )

    def __init_subclass__(cls, **kwargs: Any) -> None:
        raise TypeError(f"ManagedStreamRegistry is sealed and cannot be subclassed ({cls.__name__})")

    def __init__(self, *, unmanaged_external_streams_possible: bool = True) -> None:
        object.__setattr__(self, "_initialized", False)
        object.__setattr__(self, "_lock", OrderedRLock(level=2, name="ManagedStreamRegistry._lock"))
        object.__setattr__(self, "_coordinator", None)
        object.__setattr__(self, "_streams", {})
        object.__setattr__(self, "_unmanaged_external_streams_possible", bool(unmanaged_external_streams_possible))
        object.__setattr__(self, "_registry_available", True)
        object.__setattr__(self, "_registry_trusted", True)
        object.__setattr__(self, "_untrusted_reason", None)
        object.__setattr__(self, "_admission_blocked", False)
        object.__setattr__(self, "_block_reason", None)
        object.__setattr__(self, "_version", 0)
        object.__setattr__(self, "_initialized", True)

    def __setattr__(self, name: str, value: Any) -> None:
        if name in self._PROTECTED_ATTRS:
            raise AttributeError(f"ManagedStreamRegistry.{name} is protected and cannot be modified directly")
        object.__setattr__(self, name, value)

    def __delattr__(self, name: str) -> None:
        if name in self._PROTECTED_ATTRS:
            raise AttributeError(f"ManagedStreamRegistry.{name} is protected and cannot be deleted")
        object.__delattr__(self, name)

    def bind_coordinator(self, coordinator: Any) -> None:
        object.__setattr__(self, "_coordinator", coordinator)

    @property
    def unmanaged_external_streams_possible(self) -> bool:
        with self._lock.hold():
            return self._unmanaged_external_streams_possible

    @property
    def stream_version(self) -> int:
        return self.version

    @property
    def version(self) -> int:
        with self._lock.hold():
            return self._version

    @property
    def admission_blocked(self) -> bool:
        with self._lock.hold():
            return self._admission_blocked

    def block_stream_mutations(self, reason: str = "clear_boundary_active") -> None:
        with self._lock.hold():
            object.__setattr__(self, "_admission_blocked", True)
            object.__setattr__(self, "_block_reason", reason)

    def unblock_stream_mutations(self) -> None:
        with self._lock.hold():
            object.__setattr__(self, "_admission_blocked", False)
            object.__setattr__(self, "_block_reason", None)

    def _run_coordinated(self, fn: Callable[[], Any], mutation_event: Optional[str] = None) -> Any:
        if self._coordinator is not None:
            return self._coordinator.run_coordinated_mutation(fn, mutation_event=mutation_event)
        return fn()

    def register_stream(
        self,
        stream_id: str,
        stream_obj: Any,
        *,
        device_str: str = "cuda:0",
        is_capturing_fn: Optional[Callable[[], Any]] = None,
        synchronize_fn: Optional[Callable[[], Any]] = None,
    ) -> None:
        def _op() -> None:
            with self._lock.hold():
                if self._admission_blocked:
                    raise StreamAdmissionError(
                        f"StreamRegistry mutations blocked ({self._block_reason}): cannot register '{stream_id}'"
                    )
                self._streams[stream_id] = ManagedStreamRecord(
                    stream_id=stream_id,
                    stream_obj=stream_obj,
                    device_str=str(device_str),
                    is_capturing_fn=is_capturing_fn,
                    synchronize_fn=synchronize_fn,
                    registered_at_monotonic=time.monotonic(),
                )
                object.__setattr__(self, "_version", self._version + 1)

        self._run_coordinated(_op, mutation_event=f"stream_registered:{stream_id}")

    def replace_stream(
        self,
        stream_id: str,
        stream_obj: Any,
        *,
        device_str: str = "cuda:0",
        is_capturing_fn: Optional[Callable[[], Any]] = None,
        synchronize_fn: Optional[Callable[[], Any]] = None,
    ) -> None:
        def _op() -> None:
            with self._lock.hold():
                if self._admission_blocked:
                    raise StreamAdmissionError(
                        f"StreamRegistry mutations blocked ({self._block_reason}): cannot replace '{stream_id}'"
                    )
                self._streams[stream_id] = ManagedStreamRecord(
                    stream_id=stream_id,
                    stream_obj=stream_obj,
                    device_str=str(device_str),
                    is_capturing_fn=is_capturing_fn,
                    synchronize_fn=synchronize_fn,
                    registered_at_monotonic=time.monotonic(),
                )
                object.__setattr__(self, "_version", self._version + 1)

        self._run_coordinated(_op, mutation_event=f"stream_replaced:{stream_id}")

    def unregister_stream(self, stream_id: str) -> None:
        def _op() -> None:
            with self._lock.hold():
                if self._admission_blocked:
                    raise StreamAdmissionError(
                        f"StreamRegistry mutations blocked ({self._block_reason}): cannot unregister '{stream_id}'"
                    )
                self._streams.pop(stream_id, None)
                object.__setattr__(self, "_version", self._version + 1)

        self._run_coordinated(_op, mutation_event=f"stream_unregistered:{stream_id}")

    def unregister_stream_authorized(self, stream_id: str, *, cleanup_capability: InternalCleanupCapability) -> bool:
        """Atomically verify InternalCleanupCapability inside active cleanup_critical_section and unregister stream.

        Lock order: delegates to WorkspaceClearBoundaryManager.execute_authorized_stream_unregister(),
        which holds Level 1 `_coord_lock` continuously across authorization verification and Level 2
        `StreamRegistry._lock` stream removal (eliminating TOCTOU between verify and mutate).
        """
        if type(cleanup_capability) is not InternalCleanupCapability:
            raise StreamAdmissionError("Internal stream cleanup requires an exact InternalCleanupCapability")
        if self._coordinator is None:
            raise StreamAdmissionError("StreamRegistry is not bound to a WorkspaceClearBoundaryManager")
        return self._coordinator.execute_authorized_stream_unregister(cleanup_capability, stream_id)

    def _atomic_unregister_under_coordinator_lock(
        self, stream_id: str, *, cleanup_capability: Any = None
    ) -> bool:
        """Internal helper invokable ONLY while coordinator holds Level 1 `_coord_lock` during authorized unregister.

        R3.1.9 Lock-Wait TTL Closure:
        Preserves strict `Level 1 _coord_lock -> Level 2 StreamRegistry._lock` order.
        AFTER acquiring Level 2 `self._lock` and strictly BEFORE popping `stream_id`, re-verifies the
        full `InternalCleanupCapability` binding and monotonic TTL (`now < expires_at_monotonic`) via
        `_verify_internal_cleanup_capability_unlocked` (which acquires ZERO additional locks).
        """
        if self._coordinator is None or not self._coordinator._is_authorized_atomic_unregister_in_progress():
            raise StreamAdmissionError("Direct invocation of internal atomic stream unregister is forbidden")
        with self._lock.hold():
            # Final post-Level-2-lock verification: closes TTL expiry window while waiting for Level 2 lock.
            if not self._coordinator._verify_internal_cleanup_capability_lockfree_under_l2(
                cleanup_capability
            ):
                raise StreamAdmissionError(
                    "InternalCleanupCapability expired or invalidated while waiting for Level 2 StreamRegistry._lock"
                )
            if stream_id not in self._streams:
                return False
            self._streams.pop(stream_id, None)
            object.__setattr__(self, "_version", self._version + 1)
            return True

    def update_stream_capture_probe(
        self,
        stream_id: str,
        is_capturing_fn: Optional[Callable[[], Any]],
    ) -> None:
        def _op() -> None:
            with self._lock.hold():
                if self._admission_blocked:
                    raise StreamAdmissionError(
                        f"StreamRegistry mutations blocked ({self._block_reason}): cannot mutate '{stream_id}'"
                    )
                rec = self._streams.get(stream_id)
                if rec is not None:
                    rec.is_capturing_fn = is_capturing_fn
                object.__setattr__(self, "_version", self._version + 1)

        self._run_coordinated(_op, mutation_event=f"stream_probe_updated:{stream_id}")

    def set_unmanaged_external_streams_possible(self, possible: bool) -> None:
        def _op() -> None:
            with self._lock.hold():
                if self._admission_blocked:
                    raise StreamAdmissionError("StreamRegistry mutations blocked during active boundary")
                object.__setattr__(self, "_unmanaged_external_streams_possible", bool(possible))
                object.__setattr__(self, "_version", self._version + 1)

        self._run_coordinated(_op, mutation_event=f"external_streams_flag:{possible}")

    def set_registry_available(self, available: bool, reason: str = "stream_registry_unavailable") -> None:
        def _op() -> None:
            with self._lock.hold():
                object.__setattr__(self, "_registry_available", bool(available))
                object.__setattr__(self, "_untrusted_reason", None if available else reason)
                object.__setattr__(self, "_version", self._version + 1)

        self._run_coordinated(_op, mutation_event=f"stream_registry_available:{available}")

    def set_registry_trusted(self, trusted: bool, reason: str = "") -> None:
        def _op() -> None:
            with self._lock.hold():
                object.__setattr__(self, "_registry_trusted", bool(trusted))
                object.__setattr__(self, "_untrusted_reason", None if trusted else (reason or "stream_registry_untrusted"))
                object.__setattr__(self, "_version", self._version + 1)

        self._run_coordinated(_op, mutation_event=f"stream_registry_trusted:{trusted}")

    def inspect_trust_and_external_flags(self) -> Dict[str, Any]:
        with self._lock.hold():
            return {
                "registry_available": self._registry_available,
                "registry_trusted": self._registry_trusted,
                "unmanaged_external_streams_possible": self._unmanaged_external_streams_possible,
                "untrusted_reason": self._untrusted_reason,
                "version": self._version,
            }

    def inspect_all_streams_graph_capture(
        self,
        *,
        current_stream_probe_fn: Optional[Callable[[], Any]],
        device_str: str = "cuda:0",
    ) -> Dict[str, Any]:
        with self._lock.hold():
            if not self._registry_available or not self._registry_trusted:
                return {
                    "overall_state": GraphCaptureState.UNKNOWN.value,
                    "allowed": False,
                    "reason": self._untrusted_reason or "stream_registry_unavailable_or_untrusted",
                    "unmanaged_external_streams_possible": self._unmanaged_external_streams_possible,
                    "version": self._version,
                    "current_stream": None,
                    "managed_streams": {},
                }
            if self._unmanaged_external_streams_possible:
                return {
                    "overall_state": GraphCaptureState.UNKNOWN.value,
                    "allowed": False,
                    "reason": "unmanaged_external_streams_cannot_be_proven_quiescent",
                    "unmanaged_external_streams_possible": True,
                    "version": self._version,
                    "current_stream": None,
                    "managed_streams": {},
                }
            streams_snapshot = list(self._streams.values())
            ver = self._version

        cur_res = evaluate_single_graph_capture_probe(current_stream_probe_fn)
        managed_results: Dict[str, Dict[str, Any]] = {}
        overall_state = GraphCaptureState(cur_res["state"])
        first_reason = cur_res["reason"]

        for rec in streams_snapshot:
            if rec.device_str != device_str:
                continue
            s_res = evaluate_single_graph_capture_probe(rec.is_capturing_fn)
            managed_results[rec.stream_id] = s_res
            s_state = GraphCaptureState(s_res["state"])
            if s_state == GraphCaptureState.CAPTURING:
                overall_state = GraphCaptureState.CAPTURING
                first_reason = first_reason or f"managed_stream_capturing:{rec.stream_id}"
            elif s_state == GraphCaptureState.UNKNOWN and overall_state != GraphCaptureState.CAPTURING:
                overall_state = GraphCaptureState.UNKNOWN
                first_reason = first_reason or f"managed_stream_unknown:{rec.stream_id}:{s_res['reason']}"

        # Post-snapshot version consistency check (Section 9 #6)
        with self._lock.hold():
            if self._version != ver:
                return {
                    "overall_state": GraphCaptureState.UNKNOWN.value,
                    "allowed": False,
                    "reason": f"stream_registry_mutated_during_capture_inspect:before={ver},after={self._version}",
                    "unmanaged_external_streams_possible": self._unmanaged_external_streams_possible,
                    "version": self._version,
                    "current_stream": cur_res,
                    "managed_streams": managed_results,
                }

        return {
            "overall_state": overall_state.value,
            "allowed": overall_state == GraphCaptureState.NOT_CAPTURING,
            "reason": None if overall_state == GraphCaptureState.NOT_CAPTURING else first_reason,
            "unmanaged_external_streams_possible": False,
            "version": ver,
            "current_stream": cur_res,
            "managed_streams": managed_results,
        }

    def synchronize_managed_streams(self, *, device_str: str = "cuda:0") -> Dict[str, Any]:
        with self._lock.hold():
            if not self._registry_available or not self._registry_trusted:
                return {
                    "ok": False,
                    "synced_streams": [],
                    "error": self._untrusted_reason or "stream_registry_unavailable_or_untrusted",
                }
            snap = [r for r in self._streams.values() if r.device_str == device_str]
            ver = self._version

        synced: List[str] = []
        for rec in snap:
            if rec.synchronize_fn is None:
                continue
            try:
                rec.synchronize_fn()
                synced.append(rec.stream_id)
            except BaseException as exc:
                return {
                    "ok": False,
                    "synced_streams": synced,
                    "error": f"stream_sync_failed:{rec.stream_id}:{type(exc).__name__}: {exc}",
                }

        # Verify version did not drift during sync (Section 9 #7)
        with self._lock.hold():
            if self._version != ver:
                return {
                    "ok": False,
                    "synced_streams": synced,
                    "error": f"stream_registry_mutated_during_sync:before={ver},after={self._version}",
                }
        return {"ok": True, "synced_streams": synced, "error": None}
