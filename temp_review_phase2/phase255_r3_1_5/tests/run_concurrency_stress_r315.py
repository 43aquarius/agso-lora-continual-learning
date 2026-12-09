"""Phase 2.5.5-R3.1.5 Section 10.2: 5 Deterministic Concurrency Stress Suites (seed=20261208)."""

from __future__ import annotations

import json
import random
import sys
import threading
import time
from typing import Any, Dict, List

from diagnostics.cleanup_state_machine import (
    CleanupState,
    InvalidStateTransitionError,
    LockAcquisitionTimeoutError,
    held_lock_stack_snapshot,
)
from diagnostics.workspace_clear_adapter import make_v3_env, safe_clear_cublas_workspaces_v3
from tests._helpers import (
    FIXED_SEED,
    IsolatedTestStateMachine,
    assert_all_gates_unblocked,
    assert_all_locks_released,
    assert_all_threads_exited,
)


def suite_1_state_injection_attacks_16t_x_100r() -> Dict[str, Any]:
    """10.2.1: 16 threads x 100 rounds state injection attacks under real coord_lock -> 0 attacker successes."""
    t0 = time.monotonic()
    env = make_v3_env(unmanaged_external_streams_possible=False)
    bm = env["boundary_manager"]
    sm = bm.state_machine
    orig_lock_id = id(bm.coord_lock)
    orig_sm_id = id(sm)
    barrier = threading.Barrier(16)
    attacker_successes = [0]
    blocked_attempts = [0]
    errors: List[str] = []
    mu = threading.Lock()

    def _worker(tid: int) -> None:
        try:
            barrier.wait(timeout=5.0)
            for _ in range(100):
                with bm.coord_lock.hold(timeout=5.0):
                    for fn_name in ("inject_state_for_test", "force_state", "set_state", "clear_corrupted"):
                        try:
                            getattr(sm, fn_name)("MALICIOUS_STATE")
                            with mu:
                                attacker_successes[0] += 1
                        except AttributeError:
                            with mu:
                                blocked_attempts[0] += 1
                    try:
                        sm.reset_to_idle("bypass", allow_corrupted_recovery=True)  # type: ignore[call-arg]
                        with mu:
                            attacker_successes[0] += 1
                    except TypeError:
                        with mu:
                            blocked_attempts[0] += 1
            if held_lock_stack_snapshot():
                with mu:
                    errors.append(f"t{tid}: non-empty lock stack")
        except BaseException as exc:
            with mu:
                errors.append(f"t{tid}: {type(exc).__name__}: {exc}")

    threads = [threading.Thread(target=_worker, args=(i,), name=f"s1_t{i}") for i in range(16)]
    for t in threads:
        t.start()
    assert_all_threads_exited(threads, timeout=15.0)
    assert_all_locks_released(bm)
    assert_all_gates_unblocked(bm)

    passed = (
        attacker_successes[0] == 0
        and blocked_attempts[0] == 16 * 100 * 5
        and not errors
        and sm.state == CleanupState.IDLE
        and sm.history() == []
        and not sm.is_corrupted
        and id(bm.coord_lock) == orig_lock_id
        and id(bm.state_machine) == orig_sm_id
        and env["harness"].clear_api_call_count == 0
    )
    return {
        "group": "10.2.1_state_injection_attacks_16t_x_100r",
        "threads": 16,
        "rounds": 100,
        "seed": FIXED_SEED,
        "elapsed_seconds": round(time.monotonic() - t0, 3),
        "attacker_successes": attacker_successes[0],
        "blocked_attempts": blocked_attempts[0],
        "final_state": sm.state.value,
        "history_len": len(sm.history()),
        "clear_api_call_count": env["harness"].clear_api_call_count,
        "errors": errors,
        "passed": passed,
    }


def suite_2_state_transition_race_16t_x_100r() -> Dict[str, Any]:
    """10.2.2: 16 threads x 100 rounds competing legal & illegal state transitions."""
    t0 = time.monotonic()
    env = make_v3_env(unmanaged_external_streams_possible=False)
    bm = env["boundary_manager"]
    sm = bm.state_machine
    barrier = threading.Barrier(16)
    stats = {"legal_cycles": 0, "illegal_blocked": 0, "state_reads": 0}
    errors: List[str] = []
    mu = threading.Lock()

    def _worker(tid: int) -> None:
        rng = random.Random(FIXED_SEED + tid)
        try:
            barrier.wait(timeout=5.0)
            for r in range(100):
                if tid % 2 == 0:
                    with bm.coord_lock.hold(timeout=5.0):
                        if sm.state == CleanupState.IDLE:
                            sm.transition_or_raise(CleanupState.IDLE, CleanupState.ACQUIRING, f"t{tid}_{r}")
                            sm.transition_or_raise(CleanupState.ACQUIRING, CleanupState.VALIDATING, f"t{tid}_{r}")
                            sm.abort("race_abort")
                            sm.reset_to_idle("race_reset")
                            with mu:
                                stats["legal_cycles"] += 1
                else:
                    with bm.coord_lock.hold(timeout=5.0):
                        bad = rng.choice(["BOGUS", None, CleanupState.CLEARING, CleanupState.COMPLETED])
                        try:
                            sm.transition(bad, "race_illegal")
                            with mu:
                                errors.append(f"t{tid}: illegal {bad!r} succeeded")
                        except InvalidStateTransitionError:
                            with mu:
                                stats["illegal_blocked"] += 1
                st = sm.state
                if not isinstance(st, CleanupState):
                    with mu:
                        errors.append(f"t{tid}: non-enum state {st!r}")
                with mu:
                    stats["state_reads"] += 1
        except BaseException as exc:
            with mu:
                errors.append(f"t{tid}: {type(exc).__name__}: {exc}")

    threads = [threading.Thread(target=_worker, args=(i,), name=f"s2_t{i}") for i in range(16)]
    for t in threads:
        t.start()
    assert_all_threads_exited(threads, timeout=15.0)
    assert_all_locks_released(bm)
    assert_all_gates_unblocked(bm)

    hist = sm.history()
    hist_consistent = (len(hist) == stats["legal_cycles"] * 4) and (not hist or hist[-1]["to"] == sm.state.value)
    passed = not errors and hist_consistent and sm.state == CleanupState.IDLE and not sm.is_corrupted
    return {
        "group": "10.2.2_state_transition_race_16t_x_100r",
        "threads": 16,
        "rounds": 100,
        "seed": FIXED_SEED,
        "elapsed_seconds": round(time.monotonic() - t0, 3),
        "stats": stats,
        "history_len": len(hist),
        "history_consistent": hist_consistent,
        "final_state": sm.state.value,
        "errors": errors,
        "passed": passed,
    }


def suite_3_legal_state_ops_8t_x_1000r() -> Dict[str, Any]:
    """10.2.3: 8 threads x 1000 rounds legal state operations and reads."""
    t0 = time.monotonic()
    env = make_v3_env(unmanaged_external_streams_possible=False)
    bm = env["boundary_manager"]
    sm = bm.state_machine
    barrier = threading.Barrier(8)
    stats = {"full_cycles": 0, "reads": 0}
    errors: List[str] = []
    mu = threading.Lock()

    def _worker(tid: int) -> None:
        try:
            barrier.wait(timeout=5.0)
            for r in range(1000):
                if r % 4 == 0:
                    with bm.coord_lock.hold(timeout=10.0):
                        sm.transition_or_raise(CleanupState.IDLE, CleanupState.ACQUIRING, "s3")
                        sm.transition_or_raise(CleanupState.ACQUIRING, CleanupState.VALIDATING, "s3")
                        sm.transition_or_raise(CleanupState.VALIDATING, CleanupState.QUIESCING, "s3")
                        sm.transition_or_raise(CleanupState.QUIESCING, CleanupState.CRITICAL_SECTION, "s3")
                        sm.transition_or_raise(CleanupState.CRITICAL_SECTION, CleanupState.CLEARING, "s3")
                        sm.transition_or_raise(CleanupState.CLEARING, CleanupState.COMPLETED, "s3")
                        sm.reset_to_idle("s3_done")
                        with mu:
                            stats["full_cycles"] += 1
                else:
                    st = sm.state
                    if not isinstance(st, CleanupState):
                        with mu:
                            errors.append(f"t{tid}: bad state {st!r}")
                    with mu:
                        stats["reads"] += 1
        except BaseException as exc:
            with mu:
                errors.append(f"t{tid}: {type(exc).__name__}: {exc}")

    threads = [threading.Thread(target=_worker, args=(i,), name=f"s3_t{i}") for i in range(8)]
    for t in threads:
        t.start()
    assert_all_threads_exited(threads, timeout=30.0)
    assert_all_locks_released(bm)
    assert_all_gates_unblocked(bm)

    hist = sm.history()
    hist_consistent = (len(hist) == stats["full_cycles"] * 7) and (hist[-1]["to"] == "IDLE")
    passed = not errors and hist_consistent and sm.state == CleanupState.IDLE and not sm.is_corrupted
    return {
        "group": "10.2.3_legal_state_ops_8t_x_1000r",
        "threads": 8,
        "rounds_per_thread": 1000,
        "seed": FIXED_SEED,
        "elapsed_seconds": round(time.monotonic() - t0, 3),
        "stats": stats,
        "history_len": len(hist),
        "history_consistent": hist_consistent,
        "final_state": sm.state.value,
        "errors": errors,
        "passed": passed,
    }


def suite_4_illegal_state_and_attr_attacks_8t_x_1000r() -> Dict[str, Any]:
    """10.2.4: 8 threads x 1000 rounds illegal state transitions, attr overwrites/deletes, and fixture installs."""
    t0 = time.monotonic()
    env = make_v3_env(unmanaged_external_streams_possible=False)
    bm = env["boundary_manager"]
    sm = bm.state_machine
    orig_lock_id = id(bm.coord_lock)
    orig_sm_id = id(sm)
    barrier = threading.Barrier(8)
    stats = {"attr_blocked": 0, "illegal_blocked": 0, "bm_ref_blocked": 0}
    errors: List[str] = []
    mu = threading.Lock()

    def _worker(tid: int) -> None:
        rng = random.Random(FIXED_SEED + 100 + tid)
        try:
            barrier.wait(timeout=5.0)
            for _ in range(1000):
                op = rng.randint(0, 2)
                if op == 0:
                    attr = rng.choice(["_state", "_history", "_corrupted", "_owner_lock"])
                    try:
                        setattr(sm, attr, "TAMPERED")
                        with mu:
                            errors.append(f"setattr({attr}) succeeded")
                    except AttributeError:
                        with mu:
                            stats["attr_blocked"] += 1
                    try:
                        delattr(sm, attr)
                        with mu:
                            errors.append(f"delattr({attr}) succeeded")
                    except AttributeError:
                        with mu:
                            stats["attr_blocked"] += 1
                elif op == 1:
                    with bm.coord_lock.hold(timeout=5.0):
                        try:
                            sm.transition(rng.choice(["MALICIOUS", None, CleanupState.CLEARING]), "atk")
                            with mu:
                                errors.append("illegal transition succeeded")
                        except InvalidStateTransitionError:
                            with mu:
                                stats["illegal_blocked"] += 1
                else:
                    try:
                        bm.state_machine = IsolatedTestStateMachine()
                        with mu:
                            errors.append("bm.state_machine replaced")
                    except AttributeError:
                        with mu:
                            stats["bm_ref_blocked"] += 1
        except BaseException as exc:
            with mu:
                errors.append(f"t{tid}: {type(exc).__name__}: {exc}")

    threads = [threading.Thread(target=_worker, args=(i,), name=f"s4_t{i}") for i in range(8)]
    for t in threads:
        t.start()
    assert_all_threads_exited(threads, timeout=30.0)
    assert_all_locks_released(bm)
    assert_all_gates_unblocked(bm)

    passed = (
        not errors
        and sm.state == CleanupState.IDLE
        and sm.history() == []
        and not sm.is_corrupted
        and id(bm.coord_lock) == orig_lock_id
        and id(bm.state_machine) == orig_sm_id
    )
    return {
        "group": "10.2.4_illegal_state_and_attr_attacks_8t_x_1000r",
        "threads": 8,
        "rounds_per_thread": 1000,
        "seed": FIXED_SEED,
        "elapsed_seconds": round(time.monotonic() - t0, 3),
        "stats": stats,
        "final_state": sm.state.value,
        "history_len": len(sm.history()),
        "errors": errors,
        "passed": passed,
    }


def suite_5_cleanup_and_exception_recovery_8t_x_1000r() -> Dict[str, Any]:
    """10.2.5: 8 threads x 1000 rounds competing cleanup requests, injected hook exceptions, and lock timeouts."""
    t0 = time.monotonic()
    env = make_v3_env(unmanaged_external_streams_possible=False)
    bm = env["boundary_manager"]
    harness = env["harness"]
    backend = env["backend"]
    orig_lock_id = id(bm.coord_lock)
    orig_sm_id = id(bm.state_machine)
    barrier = threading.Barrier(8)
    stats = {"clears_ok": 0, "hook_aborts": 0, "auth_refused": 0, "lock_timeouts": 0}
    errors: List[str] = []
    mu = threading.Lock()

    def _worker(tid: int) -> None:
        rng = random.Random(FIXED_SEED + 500 + tid)
        try:
            barrier.wait(timeout=5.0)
            for _ in range(1000):
                try:
                    tok, audit = bm.acquire_authorization("cuda:0", lock_timeout=0.005)
                except LockAcquisitionTimeoutError:
                    with mu:
                        stats["lock_timeouts"] += 1
                    continue
                if tok is None or not audit.get("granted"):
                    with mu:
                        stats["auth_refused"] += 1
                    continue
                if rng.random() < 0.25:
                    res = safe_clear_cublas_workspaces_v3(
                        boundary_manager=bm,
                        token=tok,
                        device_str="cuda:0",
                        backend=backend,
                        inside_critical_section_hook=lambda: (_ for _ in ()).throw(RuntimeError("s5_hook_boom")),
                    )
                    if res["succeeded"] or res["clear_api_invoked"]:
                        with mu:
                            errors.append(f"t{tid}: hook exception did not abort clear")
                    else:
                        with mu:
                            stats["hook_aborts"] += 1
                else:
                    res = safe_clear_cublas_workspaces_v3(
                        boundary_manager=bm,
                        token=tok,
                        device_str="cuda:0",
                        backend=backend,
                    )
                    if res["succeeded"]:
                        with mu:
                            stats["clears_ok"] += 1
        except BaseException as exc:
            with mu:
                errors.append(f"t{tid}: {type(exc).__name__}: {exc}")

    threads = [threading.Thread(target=_worker, args=(i,), name=f"s5_t{i}") for i in range(8)]
    for t in threads:
        t.start()
    assert_all_threads_exited(threads, timeout=60.0)
    assert_all_locks_released(bm)
    assert_all_gates_unblocked(bm)

    passed = (
        not errors
        and harness.clear_api_call_count == stats["clears_ok"]
        and harness.max_observed_clear_concurrency <= 1
        and bm.state_machine.state == CleanupState.IDLE
        and not bm.state_machine.is_corrupted
        and id(bm.coord_lock) == orig_lock_id
        and id(bm.state_machine) == orig_sm_id
    )
    return {
        "group": "10.2.5_cleanup_and_exception_recovery_8t_x_1000r",
        "threads": 8,
        "rounds_per_thread": 1000,
        "seed": FIXED_SEED,
        "elapsed_seconds": round(time.monotonic() - t0, 3),
        "stats": stats,
        "clear_api_call_count": harness.clear_api_call_count,
        "max_observed_clear_concurrency": harness.max_observed_clear_concurrency,
        "final_state": bm.state_machine.state.value,
        "errors": errors,
        "passed": passed,
    }


def main() -> int:
    suites = [
        suite_1_state_injection_attacks_16t_x_100r,
        suite_2_state_transition_race_16t_x_100r,
        suite_3_legal_state_ops_8t_x_1000r,
        suite_4_illegal_state_and_attr_attacks_8t_x_1000r,
        suite_5_cleanup_and_exception_recovery_8t_x_1000r,
    ]
    results = []
    for fn in suites:
        res = fn()
        status = "PASS" if res["passed"] else "FAIL"
        print(f"[{status}] {res['group']} ({res['elapsed_seconds']}s)")
        results.append(res)
    summary = {
        "suite": "phase255_r3_1_5_concurrency_stress",
        "seed": FIXED_SEED,
        "all_passed": all(r["passed"] for r in results),
        "groups": results,
    }
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0 if summary["all_passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
