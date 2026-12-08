"""Fault-injection suite (12 mandatory scenarios + mutation-style verification) for Phase 2.5.5-R3.1."""

import json
from pathlib import Path
import threading
import time
from typing import Any, Dict, List

from .stream_registry import ManagedStreamRegistry
from .worker_registry import ManagedWorkerRegistry, WorkerAdmissionError
from .workspace_clear_adapter import (
    CudaRuntimeBackend,
    run_guarded_worker_and_clear,
    safe_clear_cublas_workspaces_v2,
)
from .workspace_clear_authorization import (
    TransactionCoordinator,
    WorkspaceClearBoundaryManager,
)


class FakeCudaHarness:
    """Deterministic in-memory CUDA backend with exact call counters."""

    def __init__(self, *, initial_allocated: int = 18743296, initial_reserved: int = 44040192) -> None:
        self.allocated = initial_allocated
        self.reserved = initial_reserved
        self.clear_api_call_count = 0
        self.empty_cache_call_count = 0
        self.sync_call_count = 0
        self.api_present = True
        self.api_callable = True
        self.api_exception: Any = None
        self.sync_exception: Any = None
        self.graph_capture_probe: Any = lambda: False
        self.health_probe: Any = lambda dev: {"healthy": True, "state": "HEALTHY", "reason": None}
        self.clear_sleep_sec = 0.0
        self._lock = threading.Lock()
        self.active_clear_concurrency = 0
        self.max_observed_clear_concurrency = 0

    def _clear_impl(self) -> None:
        with self._lock:
            self.clear_api_call_count += 1
            self.active_clear_concurrency += 1
            if self.active_clear_concurrency > self.max_observed_clear_concurrency:
                self.max_observed_clear_concurrency = self.active_clear_concurrency
        try:
            if self.clear_sleep_sec > 0:
                time.sleep(self.clear_sleep_sec)
            if self.api_exception is not None:
                raise self.api_exception
            self.allocated = 0
        finally:
            with self._lock:
                self.active_clear_concurrency -= 1

    def _sync_impl(self, dev: Any) -> None:
        self.sync_call_count += 1
        if self.sync_exception is not None:
            raise self.sync_exception

    def _empty_cache_impl(self) -> None:
        self.empty_cache_call_count += 1
        self.reserved = self.allocated

    def build_backend(self) -> CudaRuntimeBackend:
        def _get_api():
            if not self.api_present:
                return None
            if not self.api_callable:
                return "not_a_callable"
            return self._clear_impl

        return CudaRuntimeBackend(
            cuda_available=lambda: True,
            get_clear_api=_get_api,
            is_current_stream_capturing=self.graph_capture_probe,
            synchronize_device=self._sync_impl,
            check_cuda_health=self.health_probe,
            get_allocator_stats=lambda dev: {"allocated_bytes": self.allocated, "reserved_bytes": self.reserved},
            empty_cache=self._empty_cache_impl,
            torch_version="2.11.0+cpu-fake",
            torch_cuda_version="13.0-fake",
        )


def make_env(*, initial_allocated: int = 18743296, initial_reserved: int = 44040192):
    wr = ManagedWorkerRegistry()
    sr = ManagedStreamRegistry(unmanaged_external_streams_possible=False)
    tx = TransactionCoordinator()
    bm = WorkspaceClearBoundaryManager(wr, sr, tx)
    harness = FakeCudaHarness(initial_allocated=initial_allocated, initial_reserved=initial_reserved)
    return wr, sr, tx, bm, harness


def run_all_fault_injections() -> Dict[str, Any]:
    """Executes all 12 mandatory Section 8 fault-injection scenarios + mutation checks."""
    scenarios: List[Dict[str, Any]] = []

    def record(sid: str, desc: str, expected: str, actual: str, call_count: int, blocked: bool, passed: bool, details: Any = None):
        scenarios.append({
            "scenario_id": sid,
            "injection": desc,
            "expected": expected,
            "actual": actual,
            "clear_api_call_count": call_count,
            "clear_blocked": blocked,
            "passed": passed,
            "details": details,
        })

    # FI-01: Graph Capture API deleted
    wr, sr, tx, bm, h = make_env()
    h.graph_capture_probe = None
    tok, _ = bm.acquire_authorization("cuda:0")
    res = safe_clear_cublas_workspaces_v2(boundary_manager=bm, token=tok, device_str="cuda:0", backend=h.build_backend())
    record("FI-01", "Graph Capture detection API removed (None)", "REFUSED_GRAPH_CAPTURE_UNKNOWN & call_count==0",
           res["status"], h.clear_api_call_count, not res["executed"],
           res["status"] == "REFUSED_GRAPH_CAPTURE_UNKNOWN" and h.clear_api_call_count == 0)

    # FI-02: Graph Capture API raises exception
    wr, sr, tx, bm, h = make_env()
    def _boom_gc():
        raise RuntimeError("injected_graph_capture_error")
    h.graph_capture_probe = _boom_gc
    tok, _ = bm.acquire_authorization("cuda:0")
    res = safe_clear_cublas_workspaces_v2(boundary_manager=bm, token=tok, device_str="cuda:0", backend=h.build_backend())
    record("FI-02", "Graph Capture detection API raises RuntimeError", "REFUSED_GRAPH_CAPTURE_UNKNOWN & call_count==0",
           res["status"], h.clear_api_call_count, not res["executed"],
           res["status"] == "REFUSED_GRAPH_CAPTURE_UNKNOWN" and h.clear_api_call_count == 0)

    # FI-03: Worker intentionally sleeps past join timeout
    wr, sr, tx, bm, h = make_env()
    stop_evt = threading.Event()
    res = run_guarded_worker_and_clear(
        boundary_manager=bm,
        worker_target=lambda: stop_evt.wait(timeout=2.0),
        join_timeout=0.05,
        device_str="cuda:0",
        backend=h.build_backend(),
    )
    stop_evt.set()
    record("FI-03", "Worker thread sleeps past join timeout", "WORKER_STILL_RUNNING & call_count==0",
           res["status"], h.clear_api_call_count, not res["clear_attempted"],
           res["status"] == "WORKER_STILL_RUNNING" and h.clear_api_call_count == 0)

    # FI-04: Worker registry returns unknown state
    wr, sr, tx, bm, h = make_env()
    tok, _ = bm.acquire_authorization("cuda:0")
    wr.inject_unknown_state(True, "fi04_unknown_workers")
    res = safe_clear_cublas_workspaces_v2(boundary_manager=bm, token=tok, device_str="cuda:0", backend=h.build_backend())
    record("FI-04", "Worker registry returns UNKNOWN state", "REFUSED_WORKER_STATE_UNKNOWN & call_count==0",
           res["status"], h.clear_api_call_count, not res["executed"],
           res["status"] == "REFUSED_WORKER_STATE_UNKNOWN" and h.clear_api_call_count == 0)

    # FI-05: Transaction state inspection raises exception
    wr, sr, tx, bm, h = make_env()
    tok, _ = bm.acquire_authorization("cuda:0")
    tx.inject_inspect_exception(RuntimeError("fi05_tx_inspect_crash"))
    res = safe_clear_cublas_workspaces_v2(boundary_manager=bm, token=tok, device_str="cuda:0", backend=h.build_backend())
    record("FI-05", "Transaction state inspection raises RuntimeError", "REFUSED_TRANSACTION_NOT_IDLE & call_count==0",
           res["status"], h.clear_api_call_count, not res["executed"],
           res["status"] == "REFUSED_TRANSACTION_NOT_IDLE" and h.clear_api_call_count == 0)

    # FI-06: CUDA synchronize simulated failure
    wr, sr, tx, bm, h = make_env()
    h.sync_exception = RuntimeError("CUDA error: an illegal memory access was encountered")
    tok, _ = bm.acquire_authorization("cuda:0")
    res = safe_clear_cublas_workspaces_v2(boundary_manager=bm, token=tok, device_str="cuda:0", backend=h.build_backend())
    record("FI-06", "CUDA synchronize fails with illegal memory access", "REFUSED_CUDA_SYNC_FAILED & call_count==0",
           res["status"], h.clear_api_call_count, not res["executed"],
           res["status"] == "REFUSED_CUDA_SYNC_FAILED" and h.clear_api_call_count == 0)

    # FI-07: Workspace API deleted
    wr, sr, tx, bm, h = make_env()
    h.api_present = False
    tok, _ = bm.acquire_authorization("cuda:0")
    res = safe_clear_cublas_workspaces_v2(boundary_manager=bm, token=tok, device_str="cuda:0", backend=h.build_backend())
    record("FI-07", "Workspace clear API deleted (None)", "BLOCKED_CUBLAS_WORKSPACE_CLEAR_API_UNAVAILABLE & call_count==0",
           res["status"], h.clear_api_call_count, not res["executed"],
           res["status"] == "BLOCKED_CUBLAS_WORKSPACE_CLEAR_API_UNAVAILABLE" and h.clear_api_call_count == 0)

    # FI-08: Workspace API raises exception
    wr, sr, tx, bm, h = make_env()
    h.api_exception = RuntimeError("fi08_cublas_clear_runtime_failure")
    tok, _ = bm.acquire_authorization("cuda:0")
    res = safe_clear_cublas_workspaces_v2(boundary_manager=bm, token=tok, device_str="cuda:0", backend=h.build_backend())
    record("FI-08", "Workspace clear API raises RuntimeError", "FAIL_WORKSPACE_CLEAR & succeeded==False",
           res["status"], h.clear_api_call_count, False,
           res["status"] == "FAIL_WORKSPACE_CLEAR" and not res["succeeded"] and h.clear_api_call_count == 1)

    # FI-09: Authorization revoked mid-flight right before clear
    wr, sr, tx, bm, h = make_env()
    tok, _ = bm.acquire_authorization("cuda:0")
    res = safe_clear_cublas_workspaces_v2(
        boundary_manager=bm, token=tok, device_str="cuda:0", backend=h.build_backend(),
        pre_clear_hook=lambda: bm.revoke_active_boundary("fi09_midflight_revocation"),
    )
    record("FI-09", "Authorization revoked mid-flight before Step 8", "REFUSED_BOUNDARY_INVALIDATED & call_count==0",
           res["status"], h.clear_api_call_count, not res["executed"],
           res["status"] == "REFUSED_BOUNDARY_INVALIDATED" and h.clear_api_call_count == 0)

    # FI-10: New worker launch attempted while clear boundary is active
    wr, sr, tx, bm, h = make_env()
    tok, _ = bm.acquire_authorization("cuda:0")
    admission_blocked_ok = False
    try:
        wr.start_managed_worker(lambda: None, name="fi10_intruder")
    except WorkerAdmissionError:
        admission_blocked_ok = True
    res = safe_clear_cublas_workspaces_v2(boundary_manager=bm, token=tok, device_str="cuda:0", backend=h.build_backend())
    record("FI-10", "New worker launch attempted during active clear boundary", "WorkerAdmissionError raised; clear succeeds cleanly",
           f"admission_blocked={admission_blocked_ok},clear={res['status']}", h.clear_api_call_count, False,
           admission_blocked_ok and res["succeeded"] and h.clear_api_call_count == 1)

    # FI-11: Reuse consumed token after clear completes
    wr, sr, tx, bm, h = make_env()
    tok, _ = bm.acquire_authorization("cuda:0")
    r1 = safe_clear_cublas_workspaces_v2(boundary_manager=bm, token=tok, device_str="cuda:0", backend=h.build_backend())
    r2 = safe_clear_cublas_workspaces_v2(boundary_manager=bm, token=tok, device_str="cuda:0", backend=h.build_backend())
    record("FI-11", "Attempt to reuse consumed token", "REFUSED_UNAUTHORIZED & call_count stays 1",
           f"r1={r1['status']},r2={r2['status']}:{r2['reason']}", h.clear_api_call_count, not r2["executed"],
           r1["succeeded"] and r2["status"] == "REFUSED_UNAUTHORIZED" and h.clear_api_call_count == 1)

    # FI-12: Multiple threads simultaneously request clear
    wr, sr, tx, bm, h = make_env()
    h.clear_sleep_sec = 0.05
    be = h.build_backend()
    barrier = threading.Barrier(6)
    results_12: List[Dict[str, Any]] = []
    res_lock = threading.Lock()

    def _contender():
        barrier.wait()
        t_tok, info = bm.acquire_authorization("cuda:0")
        if t_tok is None:
            with res_lock:
                results_12.append({"granted": False, "reason": info["reason"]})
            return
        r = safe_clear_cublas_workspaces_v2(boundary_manager=bm, token=t_tok, device_str="cuda:0", backend=be)
        with res_lock:
            results_12.append({"granted": True, "status": r["status"]})

    threads = [threading.Thread(target=_contender) for _ in range(6)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=5.0)

    granted_count = sum(1 for x in results_12 if x["granted"])
    record("FI-12", "6 threads simultaneously contend for clear boundary",
           "max_observed_clear_concurrency<=1 & >=1 granted & rest rejected",
           f"granted={granted_count},max_concurrency={h.max_observed_clear_concurrency}",
           h.clear_api_call_count, h.max_observed_clear_concurrency <= 1,
           granted_count >= 1 and h.max_observed_clear_concurrency == 1 and h.clear_api_call_count == granted_count)

    # Mutation-style verification: verify that mutating key states actually flips outcomes
    mutations: List[Dict[str, Any]] = []
    # M1: Mutate Graph Capture from False -> UNKNOWN
    wr, sr, tx, bm, h = make_env()
    h.graph_capture_probe = lambda: "not_bool"
    tok, _ = bm.acquire_authorization("cuda:0")
    rm1 = safe_clear_cublas_workspaces_v2(boundary_manager=bm, token=tok, device_str="cuda:0", backend=h.build_backend())
    mutations.append({
        "mutation_id": "MUT-01",
        "description": "Mutate Graph Capture probe return to non-bool -> must fail safe gate",
        "detected_and_blocked": (not rm1["succeeded"]) and h.clear_api_call_count == 0,
    })
    # M2: Mutate join result to ALIVE
    wr, sr, tx, bm, h = make_env()
    ev_m2 = threading.Event()
    rm2 = run_guarded_worker_and_clear(
        boundary_manager=bm, worker_target=lambda: ev_m2.wait(timeout=1.0),
        join_timeout=0.02, device_str="cuda:0", backend=h.build_backend(),
    )
    ev_m2.set()
    mutations.append({
        "mutation_id": "MUT-02",
        "description": "Mutate worker join to timeout (ALIVE) -> must fail safe gate",
        "detected_and_blocked": (not rm2["passed"]) and h.clear_api_call_count == 0,
    })
    # M3: Mutate valid token into raw boolean True
    wr, sr, tx, bm, h = make_env()
    rm3 = safe_clear_cublas_workspaces_v2(boundary_manager=bm, token=True, device_str="cuda:0", backend=h.build_backend())
    mutations.append({
        "mutation_id": "MUT-03",
        "description": "Mutate authorization token to raw bool True -> must fail safe gate",
        "detected_and_blocked": (not rm3["succeeded"]) and h.clear_api_call_count == 0,
    })

    all_passed = all(s["passed"] for s in scenarios) and all(m["detected_and_blocked"] for m in mutations)
    return {
        "total_scenarios": len(scenarios),
        "passed_scenarios": sum(1 for s in scenarios if s["passed"]),
        "total_mutations": len(mutations),
        "passed_mutations": sum(1 for m in mutations if m["detected_and_blocked"]),
        "all_passed": all_passed,
        "scenarios": scenarios,
        "mutations": mutations,
    }


if __name__ == "__main__":
    out = run_all_fault_injections()
    print(json.dumps(out, indent=2, ensure_ascii=False))
    if not out["all_passed"]:
        raise SystemExit(1)
