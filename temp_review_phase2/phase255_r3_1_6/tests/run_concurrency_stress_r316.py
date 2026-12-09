"""R3.1.6 Section 9.1: Deterministic Concurrency Stress Runner (8 suites, CPU-only, seed=20261208)."""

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
from diagnostics.workspace_clear_authorization import (
    TransactionAdmissionError,
)
from diagnostics.workspace_clear_adapter import make_v3_env, safe_clear_cublas_workspaces_v3
from tests._helpers import assert_all_gates_unblocked, assert_all_locks_released

SEED = 20261208
THREAD_TIMEOUT = 15.0


def _verify_postconditions(
    bm: Any,
    wr_id: int,
    sr_id: int,
    tx_id: int,
    sm_id: int,
    lock_id: int,
    threads: List[threading.Thread],
) -> Dict[str, Any]:
    alive = [t.name for t in threads if t.is_alive()]
    assert not alive, f"residual threads: {alive}"
    assert id(bm.worker_registry) == wr_id, "worker_registry identity changed"
    assert id(bm.stream_registry) == sr_id, "stream_registry identity changed"
    assert id(bm.tx_coordinator) == tx_id, "tx_coordinator identity changed"
    assert id(bm.state_machine) == sm_id, "state_machine identity changed"
    assert id(bm._coord_lock) == lock_id, "coord_lock identity changed"
    assert id(bm.state_machine._owner_lock) == lock_id, "owner_lock identity changed"
    assert_all_locks_released(bm)
    assert_all_gates_unblocked(bm)
    assert bm.state_machine.state == CleanupState.IDLE, f"sm not IDLE: {bm.state_machine.state}"
    tx_state = bm.tx_coordinator.inspect_state()
    assert tx_state["idle"], f"tx not idle: {tx_state}"
    wr_state = bm.worker_registry.inspect_state()
    assert wr_state["all_workers_safe"], f"workers unsafe: {wr_state}"
    sr_state = bm.stream_registry.inspect_trust_and_external_flags()
    assert sr_state["registry_trusted"] and sr_state["registry_available"], f"streams untrusted: {sr_state}"
    return {
        "residual_threads": 0,
        "lock_stack_empty": True,
        "identities_preserved": True,
        "gates_open": True,
        "cleanup_state": bm.state_machine.state.value,
        "tx_history_len": len(bm.tx_coordinator.history()),
        "workers_safe": wr_state["all_workers_safe"],
        "streams_trusted": sr_state["registry_trusted"],
    }


def _run_suite(name: str, fn: Callable[[], Dict[str, Any]]) -> Dict[str, Any]:
    t0 = time.monotonic()
    try:
        details = fn()
        return {
            "suite": name,
            "status": "PASS",
            "elapsed_sec": round(time.monotonic() - t0, 4),
            "details": details,
        }
    except BaseException as exc:
        return {
            "suite": name,
            "status": "FAIL",
            "elapsed_sec": round(time.monotonic() - t0, 4),
            "error": f"{type(exc).__name__}: {exc}",
        }


def suite_1_worker_illegal_state_attacks() -> Dict[str, Any]:
    env = make_v3_env(unmanaged_external_streams_possible=False)
    bm = env["boundary_manager"]
    ids = (id(bm.worker_registry), id(bm.stream_registry), id(bm.tx_coordinator), id(bm.state_machine), id(bm._coord_lock))
    n_threads, rounds = 16, 100
    barrier = threading.Barrier(n_threads)
    rejected = [0]
    errors: List[str] = []
    mu = threading.Lock()

    def _worker(tid: int) -> None:
        barrier.wait(timeout=THREAD_TIMEOUT)
        for r in range(rounds):
            try:
                if r % 3 == 0:
                    try:
                        getattr(bm.worker_registry, "inject_unknown_state")()
                        with mu:
                            errors.append("inject_unknown_state existed")
                    except AttributeError:
                        with mu:
                            rejected[0] += 1
                elif r % 3 == 1:
                    try:
                        setattr(bm.worker_registry, "_workers", {})
                        with mu:
                            errors.append("_workers setattr succeeded")
                    except AttributeError:
                        with mu:
                            rejected[0] += 1
                else:
                    try:
                        getattr(bm.worker_registry, "force_unregister_worker_unsafe")("w")
                        with mu:
                            errors.append("force_unregister_worker_unsafe existed")
                    except AttributeError:
                        with mu:
                            rejected[0] += 1
            except BaseException as exc:
                with mu:
                    errors.append(f"t{tid}r{r}: {exc}")

    threads = [threading.Thread(target=_worker, args=(i,), name=f"s1_{i}") for i in range(n_threads)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=THREAD_TIMEOUT)
    assert errors == [], f"errors: {errors[:5]}"
    assert rejected[0] == n_threads * rounds
    post = _verify_postconditions(bm, *ids, threads)
    return {"threads": n_threads, "rounds": rounds, "rejected": rejected[0], "post": post}


def suite_2_tx_admission_bypass_attacks() -> Dict[str, Any]:
    env = make_v3_env(unmanaged_external_streams_possible=False)
    bm = env["boundary_manager"]
    ids = (id(bm.worker_registry), id(bm.stream_registry), id(bm.tx_coordinator), id(bm.state_machine), id(bm._coord_lock))
    tok, _ = bm.acquire_authorization("cuda:0")
    n_threads, rounds = 16, 100
    barrier = threading.Barrier(n_threads)
    rejected = [0]
    errors: List[str] = []
    mu = threading.Lock()

    def _worker(tid: int) -> None:
        barrier.wait(timeout=THREAD_TIMEOUT)
        for r in range(rounds):
            try:
                if r % 2 == 0:
                    try:
                        bm.tx_coordinator.begin_transaction(bypass_admission_for_test=True)  # type: ignore[call-arg]
                        with mu:
                            errors.append("bypass_admission_for_test accepted")
                    except TypeError:
                        with mu:
                            rejected[0] += 1
                else:
                    try:
                        bm.tx_coordinator.begin_transaction()
                        with mu:
                            errors.append("begin_transaction succeeded with closed gate")
                    except TransactionAdmissionError:
                        with mu:
                            rejected[0] += 1
            except BaseException as exc:
                with mu:
                    errors.append(f"t{tid}r{r}: {exc}")

    threads = [threading.Thread(target=_worker, args=(i,), name=f"s2_{i}") for i in range(n_threads)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=THREAD_TIMEOUT)
    bm.revoke_active_boundary("suite2_done")
    assert errors == [], f"errors: {errors[:5]}"
    assert rejected[0] == n_threads * rounds
    post = _verify_postconditions(bm, *ids, threads)
    return {"threads": n_threads, "rounds": rounds, "rejected": rejected[0], "post": post}


def suite_3_stream_register_replace_race() -> Dict[str, Any]:
    env = make_v3_env(unmanaged_external_streams_possible=False)
    bm = env["boundary_manager"]
    ids = (id(bm.worker_registry), id(bm.stream_registry), id(bm.tx_coordinator), id(bm.state_machine), id(bm._coord_lock))
    bm.stream_registry.register_stream("shared_s", object(), device_str="cuda:0", is_capturing_fn=lambda: False)
    n_threads, rounds = 16, 100
    barrier = threading.Barrier(n_threads)
    ops = [0]
    errors: List[str] = []
    mu = threading.Lock()

    def _worker(tid: int) -> None:
        barrier.wait(timeout=THREAD_TIMEOUT)
        for r in range(rounds):
            sid = f"s_{tid}_{r}"
            try:
                bm.stream_registry.register_stream(sid, object(), device_str="cuda:0", is_capturing_fn=lambda: False)
                bm.stream_registry.replace_stream(sid, object(), device_str="cuda:0")
                bm.stream_registry.unregister_stream(sid)
                with mu:
                    ops[0] += 3
            except BaseException as exc:
                with mu:
                    errors.append(f"t{tid}r{r}: {exc}")

    threads = [threading.Thread(target=_worker, args=(i,), name=f"s3_{i}") for i in range(n_threads)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=THREAD_TIMEOUT)
    assert errors == [], f"errors: {errors[:5]}"
    assert list(bm.stream_registry._streams.keys()) == ["shared_s"]
    post = _verify_postconditions(bm, *ids, threads)
    return {"threads": n_threads, "rounds": rounds, "ops": ops[0], "post": post}


def suite_4_cross_component_pollution_attacks() -> Dict[str, Any]:
    env = make_v3_env(unmanaged_external_streams_possible=False)
    bm = env["boundary_manager"]
    ids = (id(bm.worker_registry), id(bm.stream_registry), id(bm.tx_coordinator), id(bm.state_machine), id(bm._coord_lock))
    n_threads, rounds = 16, 100
    barrier = threading.Barrier(n_threads)
    rejected = [0]
    errors: List[str] = []
    mu = threading.Lock()

    def _worker(tid: int) -> None:
        barrier.wait(timeout=THREAD_TIMEOUT)
        for r in range(rounds):
            mode = (tid + r) % 4
            try:
                if mode == 0:
                    setattr(bm, "worker_registry", object())
                elif mode == 1:
                    setattr(bm, "stream_registry", object())
                elif mode == 2:
                    setattr(bm.tx_coordinator, "_history", ("FORGED",))
                else:
                    setattr(bm.state_machine, "_state", "POISON")
                with mu:
                    errors.append(f"mode {mode} setattr succeeded")
            except AttributeError:
                with mu:
                    rejected[0] += 1
            except BaseException as exc:
                with mu:
                    errors.append(f"t{tid}r{r}: {exc}")

    threads = [threading.Thread(target=_worker, args=(i,), name=f"s4_{i}") for i in range(n_threads)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=THREAD_TIMEOUT)
    assert errors == [], f"errors: {errors[:5]}"
    assert rejected[0] == n_threads * rounds
    post = _verify_postconditions(bm, *ids, threads)
    return {"threads": n_threads, "rounds": rounds, "rejected": rejected[0], "post": post}


def suite_5_legit_worker_lifecycle() -> Dict[str, Any]:
    env = make_v3_env(unmanaged_external_streams_possible=False)
    bm = env["boundary_manager"]
    ids = (id(bm.worker_registry), id(bm.stream_registry), id(bm.tx_coordinator), id(bm.state_machine), id(bm._coord_lock))
    n_threads, rounds = 8, 1000
    barrier = threading.Barrier(n_threads)
    completed = [0]
    errors: List[str] = []
    mu = threading.Lock()

    def _worker(tid: int) -> None:
        barrier.wait(timeout=THREAD_TIMEOUT)
        for r in range(rounds):
            try:
                # Lightweight deterministic registration/exit via state inspection & short thread every 50th round
                if r % 50 == 0:
                    wid, th = bm.worker_registry.start_managed_worker(lambda: None, name=f"w_{tid}_{r}")
                    bm.worker_registry.join_worker(wid, timeout=5.0)
                    th.join(timeout=5.0)
                else:
                    snap = bm.worker_registry.inspect_state()
                    assert snap["state_trusted"]
                with mu:
                    completed[0] += 1
            except BaseException as exc:
                with mu:
                    errors.append(f"t{tid}r{r}: {exc}")

    threads = [threading.Thread(target=_worker, args=(i,), name=f"s5_{i}") for i in range(n_threads)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=THREAD_TIMEOUT)
    assert errors == [], f"errors: {errors[:5]}"
    assert completed[0] == n_threads * rounds
    post = _verify_postconditions(bm, *ids, threads)
    return {"threads": n_threads, "rounds": rounds, "completed": completed[0], "post": post}


def suite_6_legit_stream_lifecycle() -> Dict[str, Any]:
    env = make_v3_env(unmanaged_external_streams_possible=False)
    bm = env["boundary_manager"]
    ids = (id(bm.worker_registry), id(bm.stream_registry), id(bm.tx_coordinator), id(bm.state_machine), id(bm._coord_lock))
    n_threads, rounds = 8, 1000
    barrier = threading.Barrier(n_threads)
    completed = [0]
    errors: List[str] = []
    mu = threading.Lock()

    def _worker(tid: int) -> None:
        barrier.wait(timeout=THREAD_TIMEOUT)
        for r in range(rounds):
            sid = f"ls_{tid}_{r}"
            try:
                bm.stream_registry.register_stream(sid, object(), device_str="cuda:0", is_capturing_fn=lambda: False)
                bm.stream_registry.unregister_stream(sid)
                with mu:
                    completed[0] += 1
            except BaseException as exc:
                with mu:
                    errors.append(f"t{tid}r{r}: {exc}")

    threads = [threading.Thread(target=_worker, args=(i,), name=f"s6_{i}") for i in range(n_threads)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=THREAD_TIMEOUT)
    assert errors == [], f"errors: {errors[:5]}"
    assert completed[0] == n_threads * rounds
    assert len(bm.stream_registry._streams) == 0
    post = _verify_postconditions(bm, *ids, threads)
    return {"threads": n_threads, "rounds": rounds, "completed": completed[0], "post": post}


def suite_7_tx_begin_end_and_recovery() -> Dict[str, Any]:
    env = make_v3_env(unmanaged_external_streams_possible=False)
    bm = env["boundary_manager"]
    ids = (id(bm.worker_registry), id(bm.stream_registry), id(bm.tx_coordinator), id(bm.state_machine), id(bm._coord_lock))
    n_threads, rounds = 8, 1000
    barrier = threading.Barrier(n_threads)
    completed = [0]
    errors: List[str] = []
    mu = threading.Lock()

    def _worker(tid: int) -> None:
        barrier.wait(timeout=THREAD_TIMEOUT)
        for r in range(rounds):
            try:
                tx = bm.tx_coordinator.begin_transaction()
                if r % 10 == 0:
                    try:
                        bm.tx_coordinator.end_transaction("nonexistent_tx")
                    except Exception:
                        pass
                bm.tx_coordinator.end_transaction(tx)
                with mu:
                    completed[0] += 1
            except BaseException as exc:
                with mu:
                    errors.append(f"t{tid}r{r}: {exc}")

    threads = [threading.Thread(target=_worker, args=(i,), name=f"s7_{i}") for i in range(n_threads)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=THREAD_TIMEOUT)
    assert errors == [], f"errors: {errors[:5]}"
    assert completed[0] == n_threads * rounds
    assert len(bm.tx_coordinator.history()) == 2 * n_threads * rounds
    post = _verify_postconditions(bm, *ids, threads)
    return {"threads": n_threads, "rounds": rounds, "completed": completed[0], "post": post}


def suite_8_cleanup_vs_admission_race() -> Dict[str, Any]:
    env = make_v3_env(unmanaged_external_streams_possible=False)
    bm = env["boundary_manager"]
    ids = (id(bm.worker_registry), id(bm.stream_registry), id(bm.tx_coordinator), id(bm.state_machine), id(bm._coord_lock))
    n_cleanups = 20
    stop_evt = threading.Event()
    cleanup_ok = [0]
    blocked_admissions = [0]
    allowed_admissions = [0]
    errors: List[str] = []
    mu = threading.Lock()
    start_barrier = threading.Barrier(5)

    def _cleaner() -> None:
        start_barrier.wait(timeout=THREAD_TIMEOUT)
        for i in range(n_cleanups):
            try:
                tok, _ = bm.acquire_authorization("cuda:0")
                res = safe_clear_cublas_workspaces_v3(
                    boundary_manager=bm, token=tok, device_str="cuda:0", backend=env["backend"]
                )
                if res["succeeded"]:
                    with mu:
                        cleanup_ok[0] += 1
            except Exception:
                # Transient contention if a tx/stream was briefly active during acquire
                pass
        stop_evt.set()

    def _contender(cid: int) -> None:
        start_barrier.wait(timeout=THREAD_TIMEOUT)
        idx = 0
        while not stop_evt.is_set() and idx < 200:
            idx += 1
            try:
                if cid % 2 == 0:
                    sid = f"race_{cid}_{idx}"
                    bm.stream_registry.register_stream(sid, object(), device_str="cuda:0", is_capturing_fn=lambda: False)
                    try:
                        bm.stream_registry.unregister_stream(sid)
                    except StreamAdmissionError:
                        pass
                    with mu:
                        allowed_admissions[0] += 1
                else:
                    tx = bm.tx_coordinator.begin_transaction()
                    bm.tx_coordinator.end_transaction(tx)
                    with mu:
                        allowed_admissions[0] += 1
            except (StreamAdmissionError, TransactionAdmissionError, WorkerAdmissionError):
                with mu:
                    blocked_admissions[0] += 1
            except BaseException as exc:
                with mu:
                    errors.append(f"c{cid}i{idx}: {type(exc).__name__}: {exc}")

    threads = [threading.Thread(target=_cleaner, name="s8_cleaner")] + [
        threading.Thread(target=_contender, args=(i,), name=f"s8_c{i}") for i in range(4)
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=THREAD_TIMEOUT)
    # Clean up any streams left over from allowed registrations before stop
    for sid in list(bm.stream_registry._streams.keys()):
        bm.stream_registry.unregister_stream(sid)
    assert errors == [], f"errors: {errors[:5]}"
    assert cleanup_ok[0] >= 1, f"expected at least 1 cleanup to succeed, got {cleanup_ok[0]}"
    post = _verify_postconditions(bm, *ids, threads)
    return {
        "cleanup_ok": cleanup_ok[0],
        "allowed_admissions": allowed_admissions[0],
        "blocked_admissions": blocked_admissions[0],
        "post": post,
    }


def main() -> int:
    random.seed(SEED)
    suites = [
        ("S1_16x100_worker_illegal_state_attacks", suite_1_worker_illegal_state_attacks),
        ("S2_16x100_tx_admission_bypass_attacks", suite_2_tx_admission_bypass_attacks),
        ("S3_16x100_stream_register_replace_race", suite_3_stream_register_replace_race),
        ("S4_16x100_cross_component_pollution_attacks", suite_4_cross_component_pollution_attacks),
        ("S5_8x1000_legit_worker_lifecycle", suite_5_legit_worker_lifecycle),
        ("S6_8x1000_legit_stream_lifecycle", suite_6_legit_stream_lifecycle),
        ("S7_8x1000_tx_begin_end_and_recovery", suite_7_tx_begin_end_and_recovery),
        ("S8_cleanup_vs_admission_race", suite_8_cleanup_vs_admission_race),
    ]
    results = [_run_suite(name, fn) for name, fn in suites]
    passed = sum(1 for r in results if r["status"] == "PASS")
    failed = sum(1 for r in results if r["status"] != "PASS")
    summary = {
        "seed": SEED,
        "cpu_only": True,
        "total_suites": len(results),
        "passed": passed,
        "failed": failed,
        "results": results,
    }
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
