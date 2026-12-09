"""Section 6 #10 & Section 13: 1000-iteration concurrency & deadlock stress test."""

from __future__ import annotations

import json
import sys
import threading
import time
from pathlib import Path
from typing import Any, Dict, List

R311_ROOT = Path(__file__).resolve().parents[1]
if str(R311_ROOT) not in sys.path:
    sys.path.insert(0, str(R311_ROOT))

from diagnostics.cleanup_state_machine import CleanupState
from diagnostics.stream_registry import StreamAdmissionError
from diagnostics.worker_registry import WorkerAdmissionError
from diagnostics.workspace_clear_adapter import make_v3_env, safe_clear_cublas_workspaces_v3
from diagnostics.workspace_clear_authorization import TransactionAdmissionError
from tests._helpers import assert_all_locks_released, assert_all_threads_exited


def run_stress(iterations: int = 1000) -> Dict[str, Any]:
    t0 = time.monotonic()
    env = make_v3_env(unmanaged_external_streams_possible=False, lock_timeout_seconds=5.0)
    bm = env["boundary_manager"]
    tx = env["tx_coordinator"]
    wr = env["worker_registry"]
    sr = env["stream_registry"]
    harness = env["harness"]
    backend = env["backend"]

    stats_lock = threading.Lock()
    stats: Dict[str, int] = {
        "iterations_target": iterations,
        "auth_attempts": 0,
        "auth_granted": 0,
        "auth_refused": 0,
        "clear_executed": 0,
        "clear_refused": 0,
        "tx_completed": 0,
        "tx_blocked": 0,
        "worker_completed": 0,
        "worker_blocked": 0,
        "stream_ops": 0,
        "stream_blocked": 0,
        "revokes": 0,
    }
    errors: List[str] = []
    barrier = threading.Barrier(5)

    def _clear_worker() -> None:
        try:
            barrier.wait(timeout=5.0)
            for _ in range(iterations):
                tok, auth = bm.acquire_authorization("cuda:0", lock_timeout=3.0)
                with stats_lock:
                    stats["auth_attempts"] += 1
                    if tok is not None:
                        stats["auth_granted"] += 1
                    else:
                        stats["auth_refused"] += 1
                if tok is not None:
                    r = safe_clear_cublas_workspaces_v3(
                        boundary_manager=bm,
                        token=tok,
                        device_str="cuda:0",
                        backend=backend,
                        lock_timeout=3.0,
                    )
                    with stats_lock:
                        if r["executed"]:
                            stats["clear_executed"] += 1
                        else:
                            stats["clear_refused"] += 1
        except BaseException as exc:
            with stats_lock:
                errors.append(f"clear_worker:{type(exc).__name__}:{exc}")

    def _tx_worker() -> None:
        try:
            barrier.wait(timeout=5.0)
            for _ in range(iterations):
                try:
                    tid = tx.begin_transaction()
                    tx.end_transaction(tid)
                    with stats_lock:
                        stats["tx_completed"] += 1
                except TransactionAdmissionError:
                    with stats_lock:
                        stats["tx_blocked"] += 1
        except BaseException as exc:
            with stats_lock:
                errors.append(f"tx_worker:{type(exc).__name__}:{exc}")

    def _managed_worker_spawner() -> None:
        try:
            barrier.wait(timeout=5.0)
            # 250 real OS threads spawned & joined concurrently across the 1000-iteration window
            for i in range(max(1, iterations // 4)):
                try:
                    wid, _ = wr.start_managed_worker(lambda: None, name=f"stress_mw_{i}")
                    wr.join_worker(wid, timeout=3.0)
                    with stats_lock:
                        stats["worker_completed"] += 1
                except WorkerAdmissionError:
                    with stats_lock:
                        stats["worker_blocked"] += 1
        except BaseException as exc:
            with stats_lock:
                errors.append(f"managed_worker_spawner:{type(exc).__name__}:{exc}")

    def _stream_worker() -> None:
        try:
            barrier.wait(timeout=5.0)
            for i in range(iterations):
                sid = f"stress_s_{i % 5}"
                try:
                    sr.register_stream(sid, object(), device_str="cuda:0", is_capturing_fn=lambda: False)
                    sr.unregister_stream(sid)
                    with stats_lock:
                        stats["stream_ops"] += 1
                except StreamAdmissionError:
                    with stats_lock:
                        stats["stream_blocked"] += 1
        except BaseException as exc:
            with stats_lock:
                errors.append(f"stream_worker:{type(exc).__name__}:{exc}")

    def _revoke_worker() -> None:
        try:
            barrier.wait(timeout=5.0)
            for _ in range(iterations):
                if bm.revoke_active_boundary("stress_revoke", lock_timeout=3.0):
                    with stats_lock:
                        stats["revokes"] += 1
        except BaseException as exc:
            with stats_lock:
                errors.append(f"revoke_worker:{type(exc).__name__}:{exc}")

    threads = [
        threading.Thread(target=_clear_worker, name="stress_clear"),
        threading.Thread(target=_tx_worker, name="stress_tx"),
        threading.Thread(target=_managed_worker_spawner, name="stress_worker"),
        threading.Thread(target=_stream_worker, name="stress_stream"),
        threading.Thread(target=_revoke_worker, name="stress_revoke"),
    ]
    for t in threads:
        t.start()

    assert_all_threads_exited(threads, timeout=60.0)
    assert_all_locks_released(bm)

    elapsed = round(time.monotonic() - t0, 3)
    invariants_ok = (
        len(errors) == 0
        and harness.clear_api_call_count == stats["clear_executed"]
        and bm.state_machine.state == CleanupState.IDLE
        and stats["auth_attempts"] == iterations
    )
    return {
        "iterations": iterations,
        "elapsed_seconds": elapsed,
        "stats": stats,
        "harness_clear_calls": harness.clear_api_call_count,
        "final_state_machine_state": bm.state_machine.state.value,
        "all_threads_exited": True,
        "all_locks_released": True,
        "errors": errors,
        "passed": invariants_ok,
    }


def main() -> int:
    result = run_stress(iterations=1000)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
