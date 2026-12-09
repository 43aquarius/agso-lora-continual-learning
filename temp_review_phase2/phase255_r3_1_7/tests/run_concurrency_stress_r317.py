"""R3.1.7 Deterministic Concurrency Stress Runner (8 suites, CPU-only, seed=20261208)."""

from __future__ import annotations

import json
import os
import random
import sys
import threading
import time
from typing import Any, Callable, Dict, List

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from diagnostics.cleanup_state_machine import CleanupState
from diagnostics.stream_registry import StreamAdmissionError
from diagnostics.worker_registry import WorkerAdmissionError
from diagnostics.workspace_clear_adapter import make_v3_env, safe_clear_cublas_workspaces_v3
from diagnostics.workspace_clear_authorization import TransactionAdmissionError
from tests._helpers import assert_all_threads_exited, assert_full_clean_state

SEED = 20261208
THREAD_TIMEOUT = 15.0


def _run_suite(name: str, fn: Callable[[], Dict[str, Any]]) -> Dict[str, Any]:
    t0 = time.monotonic()
    try:
        details = fn()
        return {"suite": name, "status": "PASS", "elapsed_sec": round(time.monotonic() - t0, 4), "details": details}
    except BaseException as exc:
        return {"suite": name, "status": "FAIL", "elapsed_sec": round(time.monotonic() - t0, 4), "error": f"{type(exc).__name__}: {exc}"}


def suite_1_toctou_revoke_vs_unregister_stress() -> Dict[str, Any]:
    """16 threads x 50 rounds racing revoke vs outside-CS capability unregister."""
    trials = 50
    refused = 0
    for i in range(trials):
        env = make_v3_env(unmanaged_external_streams_possible=False)
        bm = env["boundary_manager"]
        bm.stream_registry.register_stream("s_t", object(), device_str="cuda:0", is_capturing_fn=lambda: False)
        tok, _ = bm.acquire_authorization("cuda:0")
        cap = bm.issue_internal_cleanup_capability(tok)
        bar = threading.Barrier(4)
        errs: List[str] = []
        loc_ref = [0]
        mu = threading.Lock()

        def _rev() -> None:
            bar.wait(timeout=THREAD_TIMEOUT)
            bm.revoke_active_boundary(f"r_{i}")

        def _atk() -> None:
            bar.wait(timeout=THREAD_TIMEOUT)
            try:
                bm.stream_registry.unregister_stream_authorized("s_t", cleanup_capability=cap)
                with mu:
                    errs.append("outside-cs unregister succeeded")
            except StreamAdmissionError:
                with mu:
                    loc_ref[0] += 1

        ts = [threading.Thread(target=_rev, name=f"s1_rev_{i}")] + [
            threading.Thread(target=_atk, name=f"s1_atk_{i}_{k}") for k in range(3)
        ]
        for t in ts:
            t.start()
        assert_all_threads_exited(ts, timeout=THREAD_TIMEOUT)
        assert errs == [], errs
        assert "s_t" in bm.stream_registry._streams
        assert_full_clean_state(bm)
        refused += loc_ref[0]
    return {"trials": trials, "refused": refused}


def suite_2_double_unregister_contention() -> Dict[str, Any]:
    """25 rounds of owner inside CS unregistering stream while 8 contenders hammer same capability."""
    rounds = 25
    total_refused = 0
    for r in range(rounds):
        env = make_v3_env(unmanaged_external_streams_possible=False)
        bm = env["boundary_manager"]
        bm.stream_registry.register_stream("s_d", object(), device_str="cuda:0", is_capturing_fn=lambda: False)
        v0 = bm.stream_registry.version
        tok, _ = bm.acquire_authorization("cuda:0")
        cap = bm.issue_internal_cleanup_capability(tok)
        ev = threading.Event()
        ref = [0]
        mu = threading.Lock()

        def _contend() -> None:
            ev.wait(timeout=THREAD_TIMEOUT)
            try:
                bm.stream_registry.unregister_stream_authorized("s_d", cleanup_capability=cap)
            except StreamAdmissionError:
                with mu:
                    ref[0] += 1

        ts = [threading.Thread(target=_contend, name=f"s2_{r}_{k}") for k in range(8)]
        for t in ts:
            t.start()
        with bm.cleanup_critical_section(tok, "cuda:0", current_stream_probe_fn=lambda: False):
            ev.set()
            assert bm.stream_registry.unregister_stream_authorized("s_d", cleanup_capability=cap) is True
            bm.transition_state_or_raise(CleanupState.CRITICAL_SECTION, CleanupState.CLEARING, "c")
            bm.transition_state_or_raise(CleanupState.CLEARING, CleanupState.COMPLETED, "d")
        assert_all_threads_exited(ts, timeout=THREAD_TIMEOUT)
        assert ref[0] == 8
        assert bm.stream_registry.version == v0 + 1
        assert_full_clean_state(bm)
        total_refused += ref[0]
    return {"rounds": rounds, "contender_refused": total_refused}


def suite_3_worker_illegal_attacks_16x100() -> Dict[str, Any]:
    env = make_v3_env(unmanaged_external_streams_possible=False)
    bm = env["boundary_manager"]
    bar = threading.Barrier(16)
    rej = [0]
    mu = threading.Lock()

    def _w() -> None:
        bar.wait(timeout=THREAD_TIMEOUT)
        for r in range(100):
            try:
                if r % 2 == 0:
                    bm.worker_registry.join_worker("x", join_fn_override=lambda a, b: None)  # type: ignore[call-arg]
                else:
                    setattr(bm.worker_registry, "_workers", {})
            except (TypeError, AttributeError):
                with mu:
                    rej[0] += 1

    ts = [threading.Thread(target=_w, name=f"s3_{i}") for i in range(16)]
    for t in ts:
        t.start()
    assert_all_threads_exited(ts, timeout=THREAD_TIMEOUT)
    assert rej[0] == 1600
    assert_full_clean_state(bm)
    return {"rejected": rej[0]}


def suite_4_tx_admission_bypass_16x100() -> Dict[str, Any]:
    env = make_v3_env(unmanaged_external_streams_possible=False)
    bm = env["boundary_manager"]
    tok, _ = bm.acquire_authorization("cuda:0")
    bar = threading.Barrier(16)
    rej = [0]
    mu = threading.Lock()

    def _w() -> None:
        bar.wait(timeout=THREAD_TIMEOUT)
        for r in range(100):
            try:
                if r % 2 == 0:
                    bm.tx_coordinator.begin_transaction(bypass_admission_for_test=True)  # type: ignore[call-arg]
                else:
                    bm.tx_coordinator.begin_transaction()
            except (TypeError, TransactionAdmissionError):
                with mu:
                    rej[0] += 1

    ts = [threading.Thread(target=_w, name=f"s4_{i}") for i in range(16)]
    for t in ts:
        t.start()
    assert_all_threads_exited(ts, timeout=THREAD_TIMEOUT)
    bm.revoke_active_boundary("done")
    assert rej[0] == 1600
    assert_full_clean_state(bm)
    return {"rejected": rej[0]}


def suite_5_cross_component_attr_tamper_16x100() -> Dict[str, Any]:
    env = make_v3_env(unmanaged_external_streams_possible=False)
    bm = env["boundary_manager"]
    bar = threading.Barrier(16)
    rej = [0]
    mu = threading.Lock()

    def _w(tid: int) -> None:
        bar.wait(timeout=THREAD_TIMEOUT)
        for r in range(100):
            m = (tid + r) % 4
            try:
                if m == 0:
                    setattr(bm, "_atomic_unregister_active", True)
                elif m == 1:
                    setattr(bm, "_in_critical_section", True)
                elif m == 2:
                    setattr(bm, "stream_registry", object())
                else:
                    setattr(bm.state_machine, "_state", "POISON")
            except AttributeError:
                with mu:
                    rej[0] += 1

    ts = [threading.Thread(target=_w, args=(i,), name=f"s5_{i}") for i in range(16)]
    for t in ts:
        t.start()
    assert_all_threads_exited(ts, timeout=THREAD_TIMEOUT)
    assert rej[0] == 1600
    assert_full_clean_state(bm)
    return {"rejected": rej[0]}


def suite_6_legit_stream_lifecycle_8x1000() -> Dict[str, Any]:
    env = make_v3_env(unmanaged_external_streams_possible=False)
    bm = env["boundary_manager"]
    bar = threading.Barrier(8)
    ops = [0]
    mu = threading.Lock()

    def _w(tid: int) -> None:
        bar.wait(timeout=THREAD_TIMEOUT)
        for r in range(1000):
            sid = f"st_{tid}_{r}"
            bm.stream_registry.register_stream(sid, object(), device_str="cuda:0", is_capturing_fn=lambda: False)
            bm.stream_registry.unregister_stream(sid)
            with mu:
                ops[0] += 1

    ts = [threading.Thread(target=_w, args=(i,), name=f"s6_{i}") for i in range(8)]
    for t in ts:
        t.start()
    assert_all_threads_exited(ts, timeout=THREAD_TIMEOUT)
    assert ops[0] == 8000 and len(bm.stream_registry._streams) == 0
    assert_full_clean_state(bm)
    return {"completed": ops[0]}


def suite_7_legit_tx_lifecycle_8x1000() -> Dict[str, Any]:
    env = make_v3_env(unmanaged_external_streams_possible=False)
    bm = env["boundary_manager"]
    bar = threading.Barrier(8)
    ops = [0]
    mu = threading.Lock()

    def _w() -> None:
        bar.wait(timeout=THREAD_TIMEOUT)
        for _ in range(1000):
            tx = bm.tx_coordinator.begin_transaction()
            bm.tx_coordinator.end_transaction(tx)
            with mu:
                ops[0] += 1

    ts = [threading.Thread(target=_w, name=f"s7_{i}") for i in range(8)]
    for t in ts:
        t.start()
    assert_all_threads_exited(ts, timeout=THREAD_TIMEOUT)
    assert ops[0] == 8000 and len(bm.tx_coordinator.history()) == 16000
    assert_full_clean_state(bm)
    return {"completed": ops[0], "history_len": len(bm.tx_coordinator.history())}


def suite_8_cleanup_vs_admission_race() -> Dict[str, Any]:
    env = make_v3_env(unmanaged_external_streams_possible=False)
    bm = env["boundary_manager"]
    bar = threading.Barrier(5)
    stop = threading.Event()
    clean_ok = [0]
    blocked = [0]
    mu = threading.Lock()

    def _cleaner() -> None:
        bar.wait(timeout=THREAD_TIMEOUT)
        for _ in range(20):
            tok, _ = bm.acquire_authorization("cuda:0")
            if tok is not None:
                res = safe_clear_cublas_workspaces_v3(
                    boundary_manager=bm, token=tok, device_str="cuda:0", backend=env["backend"]
                )
                if res["succeeded"]:
                    with mu:
                        clean_ok[0] += 1
        stop.set()

    def _contender(cid: int) -> None:
        bar.wait(timeout=THREAD_TIMEOUT)
        i = 0
        while not stop.is_set() and i < 200:
            i += 1
            try:
                if cid % 2 == 0:
                    sid = f"r_{cid}_{i}"
                    bm.stream_registry.register_stream(sid, object(), device_str="cuda:0", is_capturing_fn=lambda: False)
                    try:
                        bm.stream_registry.unregister_stream(sid)
                    except StreamAdmissionError:
                        pass
                else:
                    tx = bm.tx_coordinator.begin_transaction()
                    bm.tx_coordinator.end_transaction(tx)
            except (StreamAdmissionError, TransactionAdmissionError, WorkerAdmissionError):
                with mu:
                    blocked[0] += 1

    ts = [threading.Thread(target=_cleaner, name="s8_clean")] + [
        threading.Thread(target=_contender, args=(i,), name=f"s8_c{i}") for i in range(4)
    ]
    for t in ts:
        t.start()
    assert_all_threads_exited(ts, timeout=THREAD_TIMEOUT)
    for sid in list(bm.stream_registry._streams.keys()):
        bm.stream_registry.unregister_stream(sid)
    assert clean_ok[0] >= 1
    assert_full_clean_state(bm)
    return {"cleanup_ok": clean_ok[0], "blocked_admissions": blocked[0]}


def main() -> int:
    random.seed(SEED)
    suites = [
        ("S1_toctou_revoke_vs_unregister_stress", suite_1_toctou_revoke_vs_unregister_stress),
        ("S2_double_unregister_contention", suite_2_double_unregister_contention),
        ("S3_worker_illegal_attacks_16x100", suite_3_worker_illegal_attacks_16x100),
        ("S4_tx_admission_bypass_16x100", suite_4_tx_admission_bypass_16x100),
        ("S5_cross_component_attr_tamper_16x100", suite_5_cross_component_attr_tamper_16x100),
        ("S6_legit_stream_lifecycle_8x1000", suite_6_legit_stream_lifecycle_8x1000),
        ("S7_legit_tx_lifecycle_8x1000", suite_7_legit_tx_lifecycle_8x1000),
        ("S8_cleanup_vs_admission_race", suite_8_cleanup_vs_admission_race),
    ]
    results = [_run_suite(n, fn) for n, fn in suites]
    passed = sum(1 for r in results if r["status"] == "PASS")
    failed = sum(1 for r in results if r["status"] != "PASS")
    print(json.dumps({"seed": SEED, "cpu_only": True, "total_suites": len(results), "passed": passed, "failed": failed, "results": results}, indent=2, ensure_ascii=False))
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
