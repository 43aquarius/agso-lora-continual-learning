"""Deadlock-free ManagedStreamRegistry integrated into cleanup boundary & epoch management (Phase 2.5.5-R3.1.1).

Fixes Problem A:
- Conservative Fail-Closed default: `unmanaged_external_streams_possible=True`.
- Full lifecycle (register, unregister, replace, enter/leave capture, unknown, unavailable)
  is coordinated under Level 1 (_coord_lock) -> Level 2c (ManagedStreamRegistry._lock).
- Mutations during an active cleanup boundary are blocked (StreamAdmissionError) or, if
  bypassed in fault injection, increment version/epoch and invalidate active tokens.
"""

from dataclasses import dataclass
from enum import Enum
from typing import Any, Callable, Dict, List, Optional

from .cleanup_state_machine import OrderedRLock


class GraphCaptureState(str, Enum):
    NOT_CAPTURING = "NOT_CAPTURING"
    CAPTURING = "CAPTURING"
    UNKNOWN = "UNKNOWN"


class StreamAdmissionError(RuntimeError):
    """Raised when a stream mutation is attempted while a cleanup boundary is active."""


@dataclass
class ManagedStreamRecord:
    stream_id: str
    stream_obj: Any
    device_str: str
    is_capturing_fn: Optional[Callable[[], Any]] = None
    synchronize_fn: Optional[Callable[[], Any]] = None


def evaluate_single_graph_capture_probe(probe_fn: Optional[Callable[[], Any]]) -> Dict[str, Any]:
    """Strict Fail-Closed three-state graph capture evaluator."""
    if probe_fn is None or not callable(probe_fn):
        return {
            "state": GraphCaptureState.UNKNOWN.value,
            "allowed": False,
            "reason": "graph_capture_api_unavailable",
            "raw_type": type(probe_fn).__name__,
            "error": None,
        }

    try:
        raw = probe_fn()
    except BaseException as exc:
        return {
            "state": GraphCaptureState.UNKNOWN.value,
            "allowed": False,
            "reason": "graph_capture_probe_exception",
            "raw_type": None,
            "error": f"{type(exc).__name__}: {exc}",
        }

    if type(raw) is not bool:
        return {
            "state": GraphCaptureState.UNKNOWN.value,
            "allowed": False,
            "reason": f"graph_capture_invalid_return_type:{type(raw).__name__}",
            "raw_type": type(raw).__name__,
            "error": None,
        }

    if raw is True:
        return {
            "state": GraphCaptureState.CAPTURING.value,
            "allowed": False,
            "reason": "cuda_graph_capture_active",
            "raw_type": "bool",
            "error": None,
        }

    return {
        "state": GraphCaptureState.NOT_CAPTURING.value,
        "allowed": True,
        "reason": None,
        "raw_type": "bool",
        "error": None,
    }


class ManagedStreamRegistry:
    """Tracks managed CUDA streams under strict Level 1 -> Level 2c lock order."""

    def __init__(self, *, unmanaged_external_streams_possible: bool = True) -> None:
        self._lock = OrderedRLock(level=2, name="ManagedStreamRegistry._lock")
        self._coordinator_hook: Optional[Any] = None
        self._streams: Dict[str, ManagedStreamRecord] = {}
        self._unmanaged_external_streams_possible = bool(unmanaged_external_streams_possible)
        self._registry_trusted = True
        self._registry_available = True
        self._untrusted_reason = ""
        self._admission_blocked = False
        self._admission_block_reason = ""
        self._version = 0

    def bind_coordinator(self, coordinator: Any) -> None:
        with self._lock.hold():
            self._coordinator_hook = coordinator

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

    def _run_with_coord_lock(self, fn: Callable[[], Any], mutation_event: Optional[str] = None) -> Any:
        coord = self._coordinator_hook
        if coord is not None:
            return coord.run_coordinated_mutation(fn, mutation_event)
        return fn()

    def block_stream_mutations(self, reason: str = "clear_boundary_active") -> None:
        with self._lock.hold():
            self._admission_blocked = True
            self._admission_block_reason = reason

    def unblock_stream_mutations(self) -> None:
        with self._lock.hold():
            self._admission_blocked = False
            self._admission_block_reason = ""

    def set_unmanaged_external_streams_possible(self, possible: bool, *, bypass_admission_for_test: bool = False) -> None:
        def _op() -> None:
            with self._lock.hold():
                if self._admission_blocked and not bypass_admission_for_test:
                    raise StreamAdmissionError(f"Cannot modify external stream flag during boundary: {self._admission_block_reason}")
                self._unmanaged_external_streams_possible = bool(possible)
                self._version += 1
        self._run_with_coord_lock(_op, f"stream_external_flag:{possible}")

    def set_registry_trusted(self, trusted: bool, reason: str = "") -> None:
        def _op() -> None:
            with self._lock.hold():
                self._registry_trusted = bool(trusted)
                self._untrusted_reason = "" if trusted else (reason or "stream_registry_untrusted")
                self._version += 1
        self._run_with_coord_lock(_op, f"stream_registry_trusted:{trusted}")

    def set_registry_available(self, available: bool, reason: str = "stream_registry_unavailable") -> None:
        def _op() -> None:
            with self._lock.hold():
                self._registry_available = bool(available)
                if not available:
                    self._untrusted_reason = reason
                self._version += 1
        self._run_with_coord_lock(_op, f"stream_registry_available:{available}")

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
                if not self._registry_available:
                    raise RuntimeError(self._untrusted_reason or "stream_registry_unavailable")
                if self._admission_blocked and not bypass_admission_for_test:
                    raise StreamAdmissionError(
                        f"Cannot register stream '{stream_id}' while boundary is active: {self._admission_block_reason}"
                    )
                self._streams[stream_id] = ManagedStreamRecord(
                    stream_id=stream_id,
                    stream_obj=stream_obj,
                    device_str=device_str,
                    is_capturing_fn=is_capturing_fn,
                    synchronize_fn=synchronize_fn,
                )
                self._version += 1
        self._run_with_coord_lock(_op, f"stream_registered:{stream_id}")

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
                if not self._registry_available:
                    raise RuntimeError(self._untrusted_reason or "stream_registry_unavailable")
                if self._admission_blocked and not bypass_admission_for_test:
                    raise StreamAdmissionError(
                        f"Cannot replace stream '{stream_id}' while boundary is active: {self._admission_block_reason}"
                    )
                self._streams[stream_id] = ManagedStreamRecord(
                    stream_id=stream_id,
                    stream_obj=stream_obj,
                    device_str=device_str,
                    is_capturing_fn=is_capturing_fn,
                    synchronize_fn=synchronize_fn,
                )
                self._version += 1
        self._run_with_coord_lock(_op, f"stream_replaced:{stream_id}")

    def unregister_stream(self, stream_id: str, *, bypass_admission_for_test: bool = False) -> None:
        def _op() -> None:
            with self._lock.hold():
                if not self._registry_available:
                    raise RuntimeError(self._untrusted_reason or "stream_registry_unavailable")
                if self._admission_blocked and not bypass_admission_for_test:
                    raise StreamAdmissionError(
                        f"Cannot unregister stream '{stream_id}' while boundary is active: {self._admission_block_reason}"
                    )
                self._streams.pop(stream_id, None)
                self._version += 1
        self._run_with_coord_lock(_op, f"stream_unregistered:{stream_id}")

    def update_stream_capture_probe(
        self,
        stream_id: str,
        is_capturing_fn: Optional[Callable[[], Any]],
        *,
        bypass_admission_for_test: bool = False,
    ) -> None:
        def _op() -> None:
            with self._lock.hold():
                if not self._registry_available:
                    raise RuntimeError(self._untrusted_reason or "stream_registry_unavailable")
                if self._admission_blocked and not bypass_admission_for_test:
                    raise StreamAdmissionError(
                        f"Cannot mutate stream '{stream_id}' capture state during boundary: {self._admission_block_reason}"
                    )
                rec = self._streams.get(stream_id)
                if rec is None:
                    raise KeyError(f"stream_not_found:{stream_id}")
                rec.is_capturing_fn = is_capturing_fn
                self._version += 1
        self._run_with_coord_lock(_op, f"stream_capture_updated:{stream_id}")

    def inspect_all_streams_graph_capture(
        self,
        *,
        current_stream_probe_fn: Optional[Callable[[], Any]],
        device_str: str = "cuda:0",
    ) -> Dict[str, Any]:
        with self._lock.hold():
            if not self._registry_available:
                return {
                    "overall_state": GraphCaptureState.UNKNOWN.value,
                    "allowed": False,
                    "reason": self._untrusted_reason or "stream_registry_unavailable",
                    "unmanaged_external_streams_possible": self._unmanaged_external_streams_possible,
                    "version": self._version,
                    "current_stream": None,
                    "managed_streams": {},
                }
            if not self._registry_trusted:
                return {
                    "overall_state": GraphCaptureState.UNKNOWN.value,
                    "allowed": False,
                    "reason": self._untrusted_reason or "stream_registry_untrusted",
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
                    "error": self._untrusted_reason or "stream_registry_untrusted_or_unavailable",
                }
            streams_snapshot = [r for r in self._streams.values() if r.device_str == device_str]

        synced: List[str] = []
        for rec in streams_snapshot:
            fn = rec.synchronize_fn or getattr(rec.stream_obj, "synchronize", None)
            if not callable(fn):
                return {
                    "ok": False,
                    "synced_streams": synced,
                    "error": f"managed_stream_missing_synchronize:{rec.stream_id}",
                }
            try:
                fn()
                synced.append(rec.stream_id)
            except BaseException as exc:
                return {
                    "ok": False,
                    "synced_streams": synced,
                    "error": f"managed_stream_sync_failed:{rec.stream_id}:{type(exc).__name__}: {exc}",
                }
        return {"ok": True, "synced_streams": synced, "error": None}
