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


class ManagedStreamRegistry:
    """Deadlock-free stream registry with conservative default `unmanaged_external_streams_possible=True`."""

    def __init__(self, *, unmanaged_external_streams_possible: bool = True) -> None:
        self._lock = OrderedRLock(level=2, name="ManagedStreamRegistry._lock")
        self._coordinator: Any = None
        self._streams: Dict[str, ManagedStreamRecord] = {}
        self._unmanaged_external_streams_possible: bool = bool(unmanaged_external_streams_possible)
        self._registry_available: bool = True
        self._registry_trusted: bool = True
        self._untrusted_reason: Optional[str] = None
        self._admission_blocked: bool = False
        self._block_reason: Optional[str] = None
        self._version: int = 0

    def bind_coordinator(self, coordinator: Any) -> None:
        self._coordinator = coordinator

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
            self._admission_blocked = True
            self._block_reason = reason

    def unblock_stream_mutations(self) -> None:
        with self._lock.hold():
            self._admission_blocked = False
            self._block_reason = None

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
        bypass_admission_for_test: bool = False,
    ) -> None:
        def _op() -> None:
            with self._lock.hold():
                if self._admission_blocked and not bypass_admission_for_test:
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
                self._version += 1

        self._run_coordinated(_op, mutation_event=f"stream_registered:{stream_id}")

    def replace_stream(
        self,
        stream_id: str,
        stream_obj: Any,
        *,
        device_str: str = "cuda:0",
        is_capturing_fn: Optional[Callable[[], Any]] = None,
        synchronize_fn: Optional[Callable[[], Any]] = None,
        bypass_admission_for_test: bool = False,
    ) -> None:
        def _op() -> None:
            with self._lock.hold():
                if self._admission_blocked and not bypass_admission_for_test:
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
                self._version += 1

        self._run_coordinated(_op, mutation_event=f"stream_replaced:{stream_id}")

    def unregister_stream(self, stream_id: str, *, bypass_admission_for_test: bool = False) -> None:
        def _op() -> None:
            with self._lock.hold():
                if self._admission_blocked and not bypass_admission_for_test:
                    raise StreamAdmissionError(
                        f"StreamRegistry mutations blocked ({self._block_reason}): cannot unregister '{stream_id}'"
                    )
                self._streams.pop(stream_id, None)
                self._version += 1

        self._run_coordinated(_op, mutation_event=f"stream_unregistered:{stream_id}")

    def update_stream_capture_probe(
        self,
        stream_id: str,
        is_capturing_fn: Optional[Callable[[], Any]],
        *,
        bypass_admission_for_test: bool = False,
    ) -> None:
        def _op() -> None:
            with self._lock.hold():
                if self._admission_blocked and not bypass_admission_for_test:
                    raise StreamAdmissionError(
                        f"StreamRegistry mutations blocked ({self._block_reason}): cannot mutate '{stream_id}'"
                    )
                rec = self._streams.get(stream_id)
                if rec is not None:
                    rec.is_capturing_fn = is_capturing_fn
                self._version += 1

        self._run_coordinated(_op, mutation_event=f"stream_probe_updated:{stream_id}")

    def set_unmanaged_external_streams_possible(self, possible: bool, *, bypass_admission_for_test: bool = False) -> None:
        def _op() -> None:
            with self._lock.hold():
                if self._admission_blocked and not bypass_admission_for_test:
                    raise StreamAdmissionError("StreamRegistry mutations blocked during active boundary")
                self._unmanaged_external_streams_possible = bool(possible)
                self._version += 1

        self._run_coordinated(_op, mutation_event=f"external_streams_flag:{possible}")

    def set_registry_available(self, available: bool, reason: str = "stream_registry_unavailable") -> None:
        def _op() -> None:
            with self._lock.hold():
                self._registry_available = bool(available)
                self._untrusted_reason = None if available else reason
                self._version += 1

        self._run_coordinated(_op, mutation_event=f"stream_registry_available:{available}")

    def set_registry_trusted(self, trusted: bool, reason: str = "") -> None:
        def _op() -> None:
            with self._lock.hold():
                self._registry_trusted = bool(trusted)
                self._untrusted_reason = None if trusted else (reason or "stream_registry_untrusted")
                self._version += 1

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
