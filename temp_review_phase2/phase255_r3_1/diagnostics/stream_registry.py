"""Managed CUDA stream registry and strict three-state Graph Capture detector (Fail-Closed).

Phase 2.5.5-R3.1 experimental module. Does NOT modify production training scripts.
"""

from dataclasses import dataclass
from enum import Enum
import threading
from typing import Any, Callable, Dict, List, Optional


class GraphCaptureState(str, Enum):
    NOT_CAPTURING = "NOT_CAPTURING"
    CAPTURING = "CAPTURING"
    UNKNOWN = "UNKNOWN"


@dataclass
class ManagedStreamRecord:
    stream_id: str
    stream_obj: Any
    device_str: str
    is_capturing_fn: Optional[Callable[[], Any]] = None
    synchronize_fn: Optional[Callable[[], Any]] = None


def evaluate_single_graph_capture_probe(probe_fn: Optional[Callable[[], Any]]) -> Dict[str, Any]:
    """Evaluates a single graph capture probe with strict Fail-Closed three-state semantics.

    Rules:
    - probe_fn missing or not callable -> UNKNOWN (refuse)
    - probe_fn raises any exception -> UNKNOWN (refuse)
    - probe_fn returns anything other than exact Python bool (True/False) -> UNKNOWN (refuse)
    - True -> CAPTURING (refuse)
    - False -> NOT_CAPTURING (allow next gate)
    """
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

    # Exact bool check: reject int (0/1), None, str, etc.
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
    """Tracks managed CUDA streams and enforces Fail-Closed Graph Capture & external stream checks.

    Scope & limitations:
    - Can inspect the current stream and all explicitly registered managed streams.
    - Cannot automatically discover unmanaged streams created by third-party C++/Python libraries.
    - If `unmanaged_external_streams_possible` is True (or registry state is untrusted),
      clear requests are refused Fail-Closed.
    """

    def __init__(self, *, unmanaged_external_streams_possible: bool = False) -> None:
        self._lock = threading.RLock()
        self._streams: Dict[str, ManagedStreamRecord] = {}
        self._unmanaged_external_streams_possible = bool(unmanaged_external_streams_possible)
        self._registry_trusted = True
        self._untrusted_reason = ""

    def set_unmanaged_external_streams_possible(self, possible: bool) -> None:
        with self._lock:
            self._unmanaged_external_streams_possible = bool(possible)

    def set_registry_trusted(self, trusted: bool, reason: str = "") -> None:
        with self._lock:
            self._registry_trusted = bool(trusted)
            self._untrusted_reason = "" if trusted else (reason or "stream_registry_untrusted")

    def register_stream(
        self,
        stream_id: str,
        stream_obj: Any,
        *,
        device_str: str = "cuda:0",
        is_capturing_fn: Optional[Callable[[], Any]] = None,
        synchronize_fn: Optional[Callable[[], Any]] = None,
    ) -> None:
        with self._lock:
            self._streams[stream_id] = ManagedStreamRecord(
                stream_id=stream_id,
                stream_obj=stream_obj,
                device_str=device_str,
                is_capturing_fn=is_capturing_fn,
                synchronize_fn=synchronize_fn,
            )

    def unregister_stream(self, stream_id: str) -> None:
        with self._lock:
            self._streams.pop(stream_id, None)

    def inspect_all_streams_graph_capture(
        self,
        *,
        current_stream_probe_fn: Optional[Callable[[], Any]],
        device_str: str = "cuda:0",
    ) -> Dict[str, Any]:
        """Evaluates current stream + all managed streams for device_str (strictly Fail-Closed)."""
        with self._lock:
            if not self._registry_trusted:
                return {
                    "overall_state": GraphCaptureState.UNKNOWN.value,
                    "allowed": False,
                    "reason": self._untrusted_reason or "stream_registry_untrusted",
                    "unmanaged_external_streams_possible": self._unmanaged_external_streams_possible,
                    "current_stream": None,
                    "managed_streams": {},
                }
            if self._unmanaged_external_streams_possible:
                return {
                    "overall_state": GraphCaptureState.UNKNOWN.value,
                    "allowed": False,
                    "reason": "unmanaged_external_streams_cannot_be_proven_quiescent",
                    "unmanaged_external_streams_possible": True,
                    "current_stream": None,
                    "managed_streams": {},
                }
            streams_snapshot = list(self._streams.values())

        cur_res = evaluate_single_graph_capture_probe(current_stream_probe_fn)
        managed_results: Dict[str, Dict[str, Any]] = {}
        overall_state = GraphCaptureState(cur_res["state"])
        first_reason = cur_res["reason"]

        for rec in streams_snapshot:
            if rec.device_str != device_str:
                continue
            # Prefer stream's own probe; if missing, treat as UNKNOWN (fail-closed)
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
            "current_stream": cur_res,
            "managed_streams": managed_results,
        }

    def synchronize_managed_streams(self, *, device_str: str = "cuda:0") -> Dict[str, Any]:
        """Synchronizes all managed streams belonging to device_str (fail-closed on any error)."""
        with self._lock:
            if not self._registry_trusted:
                return {
                    "ok": False,
                    "synced_streams": [],
                    "error": self._untrusted_reason or "stream_registry_untrusted",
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
