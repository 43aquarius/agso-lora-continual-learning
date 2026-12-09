"""Section 8: Three 1000-iteration concurrency & state-machine stress test suites for Phase 2.5.5-R3.1.2.

Group 1: 1000-iteration Base Concurrency Stress (clear + tx + worker + stream + revoke)
Group 2: 1000-iteration State Machine Competition Stress (2 clear competitors + reader + unauthorized mutator + exception recovery)
Group 3: 1000-iteration Lock-Timeout vs Cleanup Competition Stress (Thread A cleanups vs Thread B aggressive short lock_timeout)
"""

from __future__ import annotations

import json
import random
import sys
import threading
import time
from pathlib import Path
from typing import Any, Dict, List

R312_ROOT = Path(__file__).resolve().parents[1]
if str(R312_ROOT) not in sys.path:
    sys.path.insert(0, str(R312_ROOT))

from diagnostics.cleanup_state_machine import CleanupState, StateMachineOwnershipError
from diagnostics.stream_registry import StreamAdmissionError
from diagnostics.worker_registry import WorkerAdmissionError
from diagnostics.workspace_clear_adapter import make_v3_env, safe_clear_cublas_workspaces_v3
from diagnostics.workspace_clear_authorization import TransactionAdmissionError
from tests._helpers import (
    assert_all_gates_unblocked,
    assert_all_locks_released,
    assert_all_threads_exited,
)


def run_group1_base_concurrency_stress(iterations: int = 1000) -> Dict[str, Any]:
    t0 = time.monotonic()
    env = make_v3_env(unmanaged_external_streams_possible=False, lock_timeout_seconds=5.0)
    bm, tx, wr, sr, h, backend = (
        env["boundary_manager"],
        env["tx_coordinator"],
        env["worker_registry"],
        env["stream_registry"],
        env["harness"],
        env["backend"],
    )
    slock = threading.Lock()
    stats = {
        "auth_attempts": 0,
        "auth_granted": 0,
        "clear_succeeded": 0,
        "clear_refused": 0,
        "tx_completed": 0,
        "worker_completed": 0,
        "stream_ops": 0,
        "revokes": 0,
    }
    errors: List[str] = []
    barrier = threading.Barrier(5)

    def _clear_actor() -> None:
        try:
            barrier.wait(timeout=5.0)
            for _ in range(iterations):
                tok, _ = bm.acquire_authorization("cuda:0", lock_timeout=3.0)
                with slock:
                    stats["auth_attempts"] += 1
                    if tok is not None:
                        stats["auth_granted"] += 1
                if tok is not None:
                    r = safe_clear_cublas_workspaces_v3(boundary_manager=bm, token=tok, device_str="cuda:0", backend=backend, lock_timeout=3.0)
                    with slock:
                        if r["succeeded"]:
                            stats["clear_succeeded"] += 1
                        else:
                            stats["clear_refused"] += 1
        except BaseException as exc:
            with slock:
                errors.append(f"clear:{type(exc).__name__}:{exc}")

    def _tx_actor() -> None:
        try:
            barrier.wait(timeout=5.0)
            for _ in range(iterations):
                try:
                    tid = tx.begin_transaction()
                    tx.end_transaction(tid)
                    with slock:
                        stats["tx_completed"] += 1
                except TransactionAdmissionError:
                    pass
        except BaseException as exc:
            with slock:
                errors.append(f"tx:{type(exc).__name__}:{exc}")

    def _worker_actor() -> None:
        try:
            barrier.wait(timeout=5.0)
            for i in range(max(1, iterations // 5)):
                try:
                    wid, _ = wr.start_managed_worker(lambda: None, name=f"g1_w_{i}")
                    wr.join_worker(wid, timeout=3.0)
                    with slock:
                        stats["worker_completed"] += 1
                except WorkerAdmissionError:
                    pass
        except BaseException as exc:
            with slock:
                errors.append(f"worker:{type(exc).__name__}:{exc}")

    def _stream_actor() -> None:
        try:
            barrier.wait(timeout=5.0)
            for i in range(iterations):
                sid = f"g1_s_{i % 4}"
                try:
                    sr.register_stream(sid, object(), is_capturing_fn=lambda: False)
                    sr.unregister_stream(sid)
                    with slock:
                        stats["stream_ops"] += 1
                except StreamAdmissionError:
                    pass
        except BaseException as exc:
            with slock:
                errors.append(f"stream:{type(exc).__name__}:{exc}")

    def _revoke_actor() -> None:
        try:
            barrier.wait(timeout=5.0)
            for _ in range(iterations):
                if bm.revoke_active_boundary("g1_revoke", lock_timeout=3.0):
                    with slock:
                        stats["revokes"] += 1
        except BaseException as exc:
            with slock:
                errors.append(f"revoke:{type(exc).__name__}:{exc}")

    threads = [
        threading.Thread(target=_clear_actor, name="g1_clear"),
        threading.Thread(target=_tx_actor, name="g1_tx"),
        threading.Thread(target=_worker_actor, name="g1_worker"),
        threading.Thread(target=_stream_actor, name="g1_stream"),
        threading.Thread(target=_revoke_actor, name="g1_revoke"),
    ]
    for t in threads:
        t.start()
    assert_all_threads_exited(threads, timeout=60.0)
    assert_all_locks_released(bm)
    assert_all_gates_unblocked(bm)

    hist = bm.state_machine.history()
    illegal = [x for x in hist if "illegal" in str(x["reason"])]
    passed = (
        len(errors) == 0
        and len(illegal) == 0
        and h.clear_api_call_count == stats["clear_succeeded"]
        and h.max_observed_clear_concurrency <= 1
        and bm.state_machine.state == CleanupState.IDLE
    )
    return {
        "group": "group1_base_concurrency_1000",
        "iterations": iterations,
        "elapsed_seconds": round(time.monotonic() - t0, 3),
        "stats": stats,
        "clear_api_call_count": h.clear_api_call_count,
        "max_observed_clear_concurrency": h.max_observed_clear_concurrency,
        "consumed_tokens": bm.consumed_token_count,
        "revoked_tokens": bm.revoked_token_count,
        "illegal_transitions": len(illegal),
        "final_state_machine_state": bm.state_machine.state.value,
        "all_threads_exited": True,
        "all_locks_released": True,
        "all_gates_unblocked": True,
        "errors": errors,
        "passed": passed,
    }


def run_group2_state_machine_competition_stress(iterations: int = 1000) -> Dict[str, Any]:
    t0 = time.monotonic()
    env = make_v3_env(unmanaged_external_streams_possible=False, lock_timeout_seconds=5.0)
    bm, h, backend = env["boundary_manager"], env["harness"], env["backend"]
    slock = threading.Lock()
    stats = {
        "clear_attempts": 0,
        "clear_succeeded": 0,
        "clear_api_exceptions": 0,
        "unauthorized_sm_blocked": 0,
        "state_reads": 0,
    }
    errors: List[str] = []
    barrier = threading.Barrier(4)
    rng = random.Random(20261208)

    def _clear_competitor(cid: int) -> None:
        try:
            barrier.wait(timeout=5.0)
            for i in range(iterations // 2):
                tok, _ = bm.acquire_authorization("cuda:0", lock_timeout=3.0)
                with slock:
                    stats["clear_attempts"] += 1
                if tok is not None:
                    # Periodically inject clear_api exception to stress recovery under contention
                    if cid == 0 and (i % 50 == 25):
                        h.api_exception = RuntimeError("stress_api_fault")
                    else:
                        h.api_exception = None
                    r = safe_clear_cublas_workspaces_v3(boundary_manager=bm, token=tok, device_str="cuda:0", backend=backend, lock_timeout=3.0)
                    h.api_exception = None
                    with slock:
                        if r["succeeded"]:
                            stats["clear_succeeded"] += 1
                        elif r["clear_api_invoked"]:
                            stats["clear_api_exceptions"] += 1
        except BaseException as exc:
            with slock:
                errors.append(f"comp_{cid}:{type(exc).__name__}:{exc}")

    def _unauthorized_sm_attacker() -> None:
        try:
            barrier.wait(timeout=5.0)
            for _ in range(iterations):
                try:
                    bm.state_machine.abort("unowned_stress_attack")
                    with slock:
                        errors.append("attacker_succeeded_without_coord_lock")
                except StateMachineOwnershipError:
                    with slock:
                        stats["unauthorized_sm_blocked"] += 1
        except BaseException as exc:
            with slock:
                errors.append(f"attacker:{type(exc).__name__}:{exc}")

    def _state_reader() -> None:
        try:
            barrier.wait(timeout=5.0)
            for _ in range(iterations):
                _ = bm.state_machine.state
                if rng.random() < 0.05:
                    _ = len(bm.state_machine.history())
                with slock:
                    stats["state_reads"] += 1
        except BaseException as exc:
            with slock:
                errors.append(f"reader:{type(exc).__name__}:{exc}")

    threads = [
        threading.Thread(target=_clear_competitor, args=(0,), name="g2_comp_0"),
        threading.Thread(target=_clear_competitor, args=(1,), name="g2_comp_1"),
        threading.Thread(target=_unauthorized_sm_attacker, name="g2_attacker"),
        threading.Thread(target=_state_reader, name="g2_reader"),
    ]
    for t in threads:
        t.start()
    assert_all_threads_exited(threads, timeout=60.0)
    assert_all_locks_released(bm)
    assert_all_gates_unblocked(bm)

    hist = bm.state_machine.history()
    illegal = [x for x in hist if "illegal" in str(x["reason"])]
    passed = (
        len(errors) == 0
        and len(illegal) == 0
        and stats["unauthorized_sm_blocked"] == iterations
        and h.clear_api_call_count == (stats["clear_succeeded"] + stats["clear_api_exceptions"])
        and h.max_observed_clear_concurrency <= 1
        and bm.state_machine.state == CleanupState.IDLE
    )
    return {
        "group": "group2_state_machine_competition_1000",
        "iterations": iterations,
        "elapsed_seconds": round(time.monotonic() - t0, 3),
        "stats": stats,
        "clear_api_call_count": h.clear_api_call_count,
        "clear_api_succeeded_count": h.clear_api_succeeded_count,
        "max_observed_clear_concurrency": h.max_observed_clear_concurrency,
        "consumed_tokens": bm.consumed_token_count,
        "revoked_tokens": bm.revoked_token_count,
        "illegal_transitions": len(illegal),
        "final_state_machine_state": bm.state_machine.state.value,
        "all_threads_exited": True,
        "all_locks_released": True,
        "all_gates_unblocked": True,
        "errors": errors,
        "passed": passed,
    }


def run_group3_lock_timeout_competition_stress(iterations: int = 1000) -> Dict[str, Any]:
    t0 = time.monotonic()
    env = make_v3_env(unmanaged_external_streams_possible=False, lock_timeout_seconds=5.0)
    bm, h, backend = env["boundary_manager"], env["harness"], env["backend"]
    slock = threading.Lock()
    stats = {
        "owner_clears_ok": 0,
        "competitor_lock_timeouts": 0,
        "competitor_other_refusals": 0,
    }
    errors: List[str] = []
    stop_b = threading.Event()
    latest_token: List[Any] = [None]
    barrier = threading.Barrier(2)

    h.clear_sleep_sec = 0.0004  # 0.4ms inside CS so Thread B (0.05ms timeout) genuinely hits REFUSED_LOCK_TIMEOUT

    def _owner_a() -> None:
        try:
            barrier.wait(timeout=5.0)
            for _ in range(iterations):
                tok, auth = bm.acquire_authorization("cuda:0", lock_timeout=3.0)
                if tok is None:
                    with slock:
                        errors.append(f"owner_acquire_failed:{auth}")
                    continue
                latest_token[0] = tok
                r = safe_clear_cublas_workspaces_v3(
                    boundary_manager=bm,
                    token=tok,
                    device_str="cuda:0",
                    backend=backend,
                    lock_timeout=3.0,
                )
                if not r["succeeded"]:
                    with slock:
                        errors.append(f"owner_clear_failed:{r['status']}:{r['reason']}")
                else:
                    with slock:
                        stats["owner_clears_ok"] += 1
        except BaseException as exc:
            with slock:
                errors.append(f"owner_a:{type(exc).__name__}:{exc}")
        finally:
            stop_b.set()

    def _timeout_hammer_b() -> None:
        try:
            barrier.wait(timeout=5.0)
            count = 0
            while not stop_b.is_set() and count < iterations * 5:
                count += 1
                r = safe_clear_cublas_workspaces_v3(
                    boundary_manager=bm,
                    token={"forged_b": count},
                    device_str="cuda:0",
                    backend=backend,
                    lock_timeout=0.00005,
                )
                with slock:
                    if r["status"] == "REFUSED_LOCK_TIMEOUT":
                        stats["competitor_lock_timeouts"] += 1
                    else:
                        stats["competitor_other_refusals"] += 1
                    if r["executed"] or r["clear_api_invoked"]:
                        errors.append(f"competitor_b_executed_clear:{r}")
        except BaseException as exc:
            with slock:
                errors.append(f"hammer_b:{type(exc).__name__}:{exc}")

    ta = threading.Thread(target=_owner_a, name="g3_owner_A")
    tb = threading.Thread(target=_timeout_hammer_b, name="g3_timeout_B")
    ta.start()
    tb.start()
    assert_all_threads_exited([ta, tb], timeout=60.0)
    assert_all_locks_released(bm)
    assert_all_gates_unblocked(bm)

    hist = bm.state_machine.history()
    illegal = [x for x in hist if "illegal" in str(x["reason"])]
    passed = (
        len(errors) == 0
        and len(illegal) == 0
        and stats["owner_clears_ok"] == iterations
        and stats["competitor_lock_timeouts"] >= 50
        and h.clear_api_call_count == iterations
        and h.clear_api_succeeded_count == iterations
        and h.max_observed_clear_concurrency == 1
        and bm.state_machine.state == CleanupState.IDLE
    )
    return {
        "group": "group3_lock_timeout_vs_cleanup_1000",
        "iterations": iterations,
        "elapsed_seconds": round(time.monotonic() - t0, 3),
        "stats": stats,
        "clear_api_call_count": h.clear_api_call_count,
        "clear_api_succeeded_count": h.clear_api_succeeded_count,
        "max_observed_clear_concurrency": h.max_observed_clear_concurrency,
        "consumed_tokens": bm.consumed_token_count,
        "revoked_tokens": bm.revoked_token_count,
        "illegal_transitions": len(illegal),
        "final_state_machine_state": bm.state_machine.state.value,
        "all_threads_exited": True,
        "all_locks_released": True,
        "all_gates_unblocked": True,
        "errors": errors,
        "passed": passed,
    }


def main() -> int:
    g1 = run_group1_base_concurrency_stress(1000)
    g2 = run_group2_state_machine_competition_stress(1000)
    g3 = run_group3_lock_timeout_competition_stress(1000)
    all_passed = g1["passed"] and g2["passed"] and g3["passed"]
    out = {
        "all_passed": all_passed,
        "groups": [g1, g2, g3],
    }
    print(json.dumps(out, ensure_ascii=False, indent=2))
    return 0 if all_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
