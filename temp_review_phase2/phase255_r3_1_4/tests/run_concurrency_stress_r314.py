"""Phase 2.5.5-R3.1.4 Section 11.3: Four Concurrency & Attack Stress Suites.

  11.3.1: 16 threads x 100 rounds construction & attack competition (0 attacker winners!)
  11.3.2: 8 threads x 1000 rounds BoundaryManager normal state machine operations
  11.3.3: 8 threads x 1000 rounds lock acquisition, recursion, and strict LIFO release
  11.3.4: 8 threads x 1000 rounds cleanup requests, illegal ref replacement, and lock timeout contention
"""

from __future__ import annotations

import json
import random
import sys
import threading
import time
from typing import Any, Dict, List

from diagnostics.cleanup_state_machine import (
    CleanupState,
    CleanupStateMachine,
    LockOrderViolationError,
    LockReleaseOrderError,
    OrderedRLock,
    OwnerLockBindingError,
    StateMachineOwnershipError,
    held_lock_stack_snapshot,
)
from diagnostics.workspace_clear_adapter import make_v3_env, safe_clear_cublas_workspaces_v3
from tests._helpers import (
    FIXED_SEED,
    assert_all_gates_unblocked,
    assert_all_locks_released,
    assert_all_threads_exited,
)


def run_11_3_1_construction_and_attack_16t_x_100r() -> Dict[str, Any]:
    """16 threads x 100 rounds: ALL 16 attackers must fail to hijack BoundaryManager / CleanupStateMachine."""
    num_threads = 16
    rounds = 100
    t0 = time.monotonic()
    errors: List[str] = []
    attacker_successes = 0
    blocked_attempts = 0
    cnt_lock = threading.Lock()

    for r in range(rounds):
        env = make_v3_env(unmanaged_external_streams_possible=False)
        bm = env["boundary_manager"]
        orig_sm = bm.state_machine
        orig_lock = bm._coord_lock
        barrier = threading.Barrier(num_threads)

        def attacker(tid: int) -> None:
            nonlocal attacker_successes, blocked_attempts
            fake_lock = OrderedRLock(level=1, name=f"s1_r{r}_t{tid}")
            fake_sm = CleanupStateMachine(owner_lock=fake_lock)
            local_blocked = 0
            barrier.wait(timeout=5.0)
            # 1) Try unbound production construction
            try:
                CleanupStateMachine()
                with cnt_lock:
                    attacker_successes += 1
                    errors.append(f"r{r} T{tid}: CleanupStateMachine() succeeded!")
            except OwnerLockBindingError:
                local_blocked += 1
            # 2) Try bind_owner_lock on real sm
            try:
                orig_sm.bind_owner_lock(fake_lock)  # type: ignore[attr-defined]
                with cnt_lock:
                    attacker_successes += 1
                    errors.append(f"r{r} T{tid}: bind_owner_lock succeeded!")
            except AttributeError:
                local_blocked += 1
            # 3) Try replacing bm.state_machine / bm._coord_lock / sm._owner_lock
            for obj, attr, val in [
                (bm, "state_machine", fake_sm),
                (bm, "_state_machine", fake_sm),
                (bm, "_coord_lock", fake_lock),
                (orig_sm, "_owner_lock", fake_lock),
                (orig_sm, "_standalone_test_mode", True),
            ]:
                try:
                    setattr(obj, attr, val)
                    with cnt_lock:
                        attacker_successes += 1
                        errors.append(f"r{r} T{tid}: setattr({attr}) succeeded!")
                except AttributeError:
                    local_blocked += 1
            with cnt_lock:
                blocked_attempts += local_blocked

        threads = [threading.Thread(target=attacker, args=(i,), name=f"s1_r{r}_t{i}") for i in range(num_threads)]
        for t in threads:
            t.start()
        assert_all_threads_exited(threads, timeout=10.0)

        if bm.state_machine is not orig_sm or bm._coord_lock is not orig_lock or bm.state_machine.owner_lock is not orig_lock:
            errors.append(f"r{r}: identity invariant broken!")

    elapsed = round(time.monotonic() - t0, 3)
    passed = errors == [] and attacker_successes == 0 and blocked_attempts == rounds * num_threads * 7
    return {
        "group": "11.3.1_construction_and_attack_16t_x_100r",
        "threads": num_threads,
        "rounds": rounds,
        "seed": FIXED_SEED,
        "timeout_seconds": 10.0,
        "elapsed_seconds": elapsed,
        "attacker_successes": attacker_successes,
        "blocked_attempts": blocked_attempts,
        "errors": errors,
        "passed": passed,
    }


def run_11_3_2_bm_normal_state_machine_8t_x_1000r() -> Dict[str, Any]:
    """8 threads x 1000 rounds: normal BoundaryManager state machine lifecycle & reads."""
    num_threads = 8
    rounds = 1000
    t0 = time.monotonic()
    env = make_v3_env(unmanaged_external_streams_possible=False)
    bm = env["boundary_manager"]
    harness = env["harness"]
    orig_sm = bm.state_machine
    orig_lock = bm._coord_lock
    barrier = threading.Barrier(num_threads)
    errors: List[str] = []
    stats_lock = threading.Lock()
    stats = {"clears_ok": 0, "auth_refused": 0, "state_reads": 0}

    def worker(tid: int) -> None:
        barrier.wait(timeout=5.0)
        l_ok = l_ref = l_rd = 0
        try:
            for _ in range(rounds):
                if bm.state_machine is not orig_sm or bm.state_machine.owner_lock is not orig_lock:
                    errors.append(f"T{tid}: identity mismatch!")
                _ = bm.state_machine.state
                l_rd += 1
                tok, _ = bm.acquire_authorization("cuda:0")
                if tok is not None:
                    r = safe_clear_cublas_workspaces_v3(
                        boundary_manager=bm,
                        token=tok,
                        device_str="cuda:0",
                        backend=env["backend"],
                        lock_timeout=0.5,
                    )
                    if r["succeeded"]:
                        l_ok += 1
                    else:
                        l_ref += 1
                else:
                    l_ref += 1
            if held_lock_stack_snapshot():
                errors.append(f"T{tid}: stack residue {held_lock_stack_snapshot()}")
        except Exception as exc:
            errors.append(f"T{tid}: {type(exc).__name__}: {exc}")
        finally:
            with stats_lock:
                stats["clears_ok"] += l_ok
                stats["auth_refused"] += l_ref
                stats["state_reads"] += l_rd

    threads = [threading.Thread(target=worker, args=(i,), name=f"s2_t{i}") for i in range(num_threads)]
    for t in threads:
        t.start()
    assert_all_threads_exited(threads, timeout=60.0)
    assert_all_locks_released(bm)
    assert_all_gates_unblocked(bm)

    elapsed = round(time.monotonic() - t0, 3)
    passed = (
        errors == []
        and bm.state_machine is orig_sm
        and bm._coord_lock is orig_lock
        and bm.state_machine.owner_lock is orig_lock
        and bm.state_machine.state == CleanupState.IDLE
        and harness.max_observed_clear_concurrency <= 1
        and harness.clear_api_call_count == stats["clears_ok"]
        and stats["clears_ok"] > 0
    )
    return {
        "group": "11.3.2_bm_normal_state_machine_8t_x_1000r",
        "threads": num_threads,
        "rounds_per_thread": rounds,
        "seed": FIXED_SEED,
        "timeout_seconds": 60.0,
        "elapsed_seconds": elapsed,
        "stats": stats,
        "clear_api_call_count": harness.clear_api_call_count,
        "max_observed_clear_concurrency": harness.max_observed_clear_concurrency,
        "final_state": bm.state_machine.state.value,
        "errors": errors,
        "passed": passed,
    }


def run_11_3_3_lock_lifo_recursion_8t_x_1000r() -> Dict[str, Any]:
    """8 threads x 1000 rounds: lock acquisition, recursion, strict LIFO release, and illegal order checks."""
    num_threads = 8
    rounds = 1000
    t0 = time.monotonic()
    l1 = OrderedRLock(level=1, name="s3_L1")
    l2 = OrderedRLock(level=2, name="s3_L2")
    l3 = OrderedRLock(level=3, name="s3_L3")
    barrier = threading.Barrier(num_threads)
    errors: List[str] = []
    stats_lock = threading.Lock()
    stats = {"valid_cycles": 0, "recursive_cycles": 0, "non_lifo_blocked": 0, "reverse_acquire_blocked": 0}

    def worker(tid: int) -> None:
        rng = random.Random(FIXED_SEED + 300 + tid)
        barrier.wait(timeout=5.0)
        v = rec = nl = rev = 0
        try:
            for _ in range(rounds):
                op = rng.randrange(4)
                if op == 0:
                    with l1.hold(timeout=5.0):
                        with l2.hold(timeout=5.0):
                            v += 1
                elif op == 1:
                    l1.acquire(timeout=5.0)
                    try:
                        l1.acquire(timeout=5.0)
                        try:
                            l2.acquire(timeout=5.0)
                            try:
                                try:
                                    l1.release()
                                    errors.append(f"T{tid}: non-LIFO L1.release succeeded!")
                                except LockReleaseOrderError:
                                    nl += 1
                            finally:
                                l2.release()
                        finally:
                            l1.release()
                    finally:
                        l1.release()
                    rec += 1
                elif op == 2:
                    with l2.hold(timeout=5.0):
                        try:
                            l1.acquire(timeout=0.05)
                            l1.release()
                            errors.append(f"T{tid}: reverse L2->L1 succeeded!")
                        except LockOrderViolationError:
                            rev += 1
                else:
                    with l1.hold(timeout=5.0):
                        with l3.hold(timeout=5.0):
                            try:
                                l1.release()
                                errors.append(f"T{tid}: non-LIFO under L3 succeeded!")
                            except LockReleaseOrderError:
                                nl += 1
                    v += 1
            if held_lock_stack_snapshot():
                errors.append(f"T{tid}: stack residue {held_lock_stack_snapshot()}")
        except Exception as exc:
            errors.append(f"T{tid}: {type(exc).__name__}: {exc}")
        finally:
            with stats_lock:
                stats["valid_cycles"] += v
                stats["recursive_cycles"] += rec
                stats["non_lifo_blocked"] += nl
                stats["reverse_acquire_blocked"] += rev

    threads = [threading.Thread(target=worker, args=(i,), name=f"s3_t{i}") for i in range(num_threads)]
    for t in threads:
        t.start()
    assert_all_threads_exited(threads, timeout=30.0)
    for lk in (l1, l2, l3):
        if not lk.acquire(timeout=0.5):
            errors.append(f"Lock {lk.name} leaked!")
        else:
            lk.release()

    elapsed = round(time.monotonic() - t0, 3)
    passed = errors == [] and stats["non_lifo_blocked"] > 0 and stats["reverse_acquire_blocked"] > 0
    return {
        "group": "11.3.3_lock_lifo_recursion_8t_x_1000r",
        "threads": num_threads,
        "rounds_per_thread": rounds,
        "seed": FIXED_SEED,
        "timeout_seconds": 30.0,
        "elapsed_seconds": elapsed,
        "stats": stats,
        "errors": errors,
        "passed": passed,
    }


def run_11_3_4_cleanup_ref_attacks_and_timeouts_8t_x_1000r() -> Dict[str, Any]:
    """8 threads x 1000 rounds: clears + illegal ref replacements + lock timeout contention."""
    num_threads = 8
    rounds = 1000
    t0 = time.monotonic()
    env = make_v3_env(unmanaged_external_streams_possible=False)
    bm = env["boundary_manager"]
    harness = env["harness"]
    orig_sm = bm.state_machine
    orig_lock = bm._coord_lock
    barrier = threading.Barrier(num_threads)
    errors: List[str] = []
    stats_lock = threading.Lock()
    stats = {
        "clears_succeeded": 0,
        "clears_refused": 0,
        "lock_timeouts": 0,
        "ref_replace_blocked": 0,
        "ownership_blocked": 0,
    }

    def worker(tid: int) -> None:
        rng = random.Random(FIXED_SEED + 400 + tid)
        fake_lock = OrderedRLock(level=1, name=f"s4_fake_{tid}")
        fake_sm = CleanupStateMachine(owner_lock=fake_lock)
        barrier.wait(timeout=5.0)
        ok = ref = to = rb = ob = 0
        try:
            for _ in range(rounds):
                op = rng.randrange(5)
                if op in (0, 1):
                    tok, _ = bm.acquire_authorization("cuda:0")
                    if tok is not None:
                        r = safe_clear_cublas_workspaces_v3(
                            boundary_manager=bm,
                            token=tok,
                            device_str="cuda:0",
                            backend=env["backend"],
                            lock_timeout=0.05,
                        )
                        if r["succeeded"]:
                            ok += 1
                        elif r["status"] == "REFUSED_LOCK_TIMEOUT":
                            to += 1
                        else:
                            ref += 1
                    else:
                        ref += 1
                elif op == 2:
                    for obj, attr, val in [
                        (bm, "state_machine", fake_sm),
                        (bm, "_state_machine", fake_sm),
                        (bm, "_coord_lock", fake_lock),
                        (orig_sm, "_owner_lock", fake_lock),
                    ]:
                        try:
                            setattr(obj, attr, val)
                            errors.append(f"T{tid}: setattr({attr}) succeeded!")
                        except AttributeError:
                            rb += 1
                elif op == 3:
                    with fake_lock.hold(timeout=1.0):
                        try:
                            bm.state_machine.abort("s4_forged")
                            errors.append(f"T{tid}: forged abort succeeded!")
                        except StateMachineOwnershipError:
                            ob += 1
                else:
                    r = safe_clear_cublas_workspaces_v3(
                        boundary_manager=bm,
                        token="forged_s4",
                        device_str="cuda:0",
                        backend=env["backend"],
                        lock_timeout=0.0005,
                    )
                    if r["status"] == "REFUSED_LOCK_TIMEOUT":
                        to += 1
                    else:
                        ref += 1
            if held_lock_stack_snapshot():
                errors.append(f"T{tid}: stack residue {held_lock_stack_snapshot()}")
        except Exception as exc:
            errors.append(f"T{tid}: {type(exc).__name__}: {exc}")
        finally:
            with stats_lock:
                stats["clears_succeeded"] += ok
                stats["clears_refused"] += ref
                stats["lock_timeouts"] += to
                stats["ref_replace_blocked"] += rb
                stats["ownership_blocked"] += ob

    threads = [threading.Thread(target=worker, args=(i,), name=f"s4_t{i}") for i in range(num_threads)]
    for t in threads:
        t.start()
    assert_all_threads_exited(threads, timeout=60.0)
    assert_all_locks_released(bm)
    assert_all_gates_unblocked(bm)

    illegal = [h for h in bm.state_machine.history() if "illegal_transition" in str(h.get("reason", ""))]
    elapsed = round(time.monotonic() - t0, 3)
    passed = (
        errors == []
        and bm.state_machine is orig_sm
        and bm._coord_lock is orig_lock
        and bm.state_machine.owner_lock is orig_lock
        and bm.state_machine.state == CleanupState.IDLE
        and len(illegal) == 0
        and harness.max_observed_clear_concurrency <= 1
        and harness.clear_api_call_count == stats["clears_succeeded"]
        and stats["ref_replace_blocked"] > 0
        and stats["ownership_blocked"] > 0
    )
    return {
        "group": "11.3.4_cleanup_ref_attacks_and_timeouts_8t_x_1000r",
        "threads": num_threads,
        "rounds_per_thread": rounds,
        "seed": FIXED_SEED,
        "timeout_seconds": 60.0,
        "elapsed_seconds": elapsed,
        "stats": stats,
        "owner_and_sm_identity_preserved": (bm.state_machine is orig_sm and bm._coord_lock is orig_lock and bm.state_machine.owner_lock is orig_lock),
        "clear_api_call_count": harness.clear_api_call_count,
        "clear_api_succeeded_count": harness.clear_api_succeeded_count,
        "max_observed_clear_concurrency": harness.max_observed_clear_concurrency,
        "illegal_transitions_recorded": len(illegal),
        "final_state": bm.state_machine.state.value,
        "errors": errors,
        "passed": passed,
    }


def main() -> int:
    groups = [
        run_11_3_1_construction_and_attack_16t_x_100r(),
        run_11_3_2_bm_normal_state_machine_8t_x_1000r(),
        run_11_3_3_lock_lifo_recursion_8t_x_1000r(),
        run_11_3_4_cleanup_ref_attacks_and_timeouts_8t_x_1000r(),
    ]
    for g in groups:
        tag = "PASS" if g["passed"] else "FAIL"
        print(f"[{tag}] {g['group']} ({g['elapsed_seconds']}s)")

    summary = {
        "suite": "phase255_r3_1_4_concurrency_stress",
        "seed": FIXED_SEED,
        "all_passed": all(g["passed"] for g in groups),
        "groups": groups,
    }
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0 if summary["all_passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
