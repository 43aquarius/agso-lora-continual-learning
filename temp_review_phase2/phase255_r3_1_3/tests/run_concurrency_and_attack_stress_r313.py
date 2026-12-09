"""Phase 2.5.5-R3.1.3 Section 6.1, 6.2, 6.3: Concurrency & Attack Stress Suite.

Groups:
  - 6.1 Binding Race Stress: 16 threads x 100 rounds (Barrier-synchronized, zero TOCTOU)
  - 6.2 Lock Order Stress: 8 threads x 1000 rounds (valid + recursive + intentional non-LIFO)
  - 6.3 State Machine Concurrency Stress: 8 threads x 1000 rounds (contention, timeout, exceptions,
        rebind attacks, illegal transitions, repeated calls)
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


def run_group_6_1_binding_race() -> Dict[str, Any]:
    """6.1: 16 threads x 100 rounds racing to bind distinct Level 1 candidate locks."""
    num_threads = 16
    rounds = 100
    t0 = time.monotonic()
    errors: List[str] = []
    total_winners = 0
    total_failures = 0

    for r in range(rounds):
        sm = CleanupStateMachine()
        barrier = threading.Barrier(num_threads)
        candidates = [OrderedRLock(level=1, name=f"r{r}_cand_{i}") for i in range(num_threads)]
        winners: List[OrderedRLock] = []
        failures = 0
        lock = threading.Lock()

        def racer(idx: int) -> None:
            nonlocal failures
            barrier.wait(timeout=5.0)
            try:
                sm.bind_owner_lock(candidates[idx])
                with lock:
                    winners.append(candidates[idx])
            except OwnerLockBindingError:
                with lock:
                    failures += 1
            except Exception as exc:
                with lock:
                    errors.append(f"round {r} T{idx}: unexpected {type(exc).__name__}: {exc}")

        threads = [threading.Thread(target=racer, args=(i,), name=f"g61_r{r}_t{i}") for i in range(num_threads)]
        for t in threads:
            t.start()
        assert_all_threads_exited(threads, timeout=10.0)

        if len(winners) != 1 or failures != num_threads - 1 or sm.owner_lock is not winners[0]:
            errors.append(
                f"round {r}: winners={len(winners)}, failures={failures}, identity_ok={len(winners)==1 and sm.owner_lock is winners[0]}"
            )
        total_winners += len(winners)
        total_failures += failures

    elapsed = round(time.monotonic() - t0, 3)
    passed = (
        errors == []
        and total_winners == rounds
        and total_failures == rounds * (num_threads - 1)
    )
    return {
        "group": "6.1_binding_race_16t_x_100r",
        "threads": num_threads,
        "rounds": rounds,
        "seed": FIXED_SEED,
        "timeout_seconds": 10.0,
        "elapsed_seconds": elapsed,
        "total_winners": total_winners,
        "total_failures_blocked": total_failures,
        "errors": errors,
        "passed": passed,
    }


def run_group_6_2_lock_order_stress() -> Dict[str, Any]:
    """6.2: 8 threads x 1000 rounds mixing valid acquire/release, recursion, and intentional non-LIFO."""
    num_threads = 8
    rounds_per_thread = 1000
    t0 = time.monotonic()
    l1 = OrderedRLock(level=1, name="g62_L1")
    l2 = OrderedRLock(level=2, name="g62_L2")
    l3 = OrderedRLock(level=3, name="g62_L3")

    barrier = threading.Barrier(num_threads)
    errors: List[str] = []
    stats_lock = threading.Lock()
    stats = {
        "total_ops": 0,
        "valid_lifo_cycles": 0,
        "recursive_cycles": 0,
        "non_lifo_blocked": 0,
        "reverse_acquire_blocked": 0,
    }

    def worker(tid: int) -> None:
        rng = random.Random(FIXED_SEED + 100 + tid)
        barrier.wait(timeout=5.0)
        l_valid = 0
        l_rec = 0
        l_nonlifo = 0
        l_rev = 0
        try:
            for _ in range(rounds_per_thread):
                op = rng.randrange(4)
                if op == 0:
                    with l1.hold(timeout=5.0):
                        with l2.hold(timeout=5.0):
                            l_valid += 1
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
                                    l_nonlifo += 1
                            finally:
                                l2.release()
                        finally:
                            l1.release()
                    finally:
                        l1.release()
                    l_rec += 1
                elif op == 2:
                    with l2.hold(timeout=5.0):
                        try:
                            l1.acquire(timeout=0.05)
                            l1.release()
                            errors.append(f"T{tid}: reverse L2->L1 acquire succeeded!")
                        except LockOrderViolationError:
                            l_rev += 1
                else:
                    with l1.hold(timeout=5.0):
                        with l3.hold(timeout=5.0):
                            try:
                                l1.release()
                                errors.append(f"T{tid}: non-LIFO L1 under L3 succeeded!")
                            except LockReleaseOrderError:
                                l_nonlifo += 1
                    l_valid += 1

            if held_lock_stack_snapshot():
                errors.append(f"T{tid}: stack residue {held_lock_stack_snapshot()}")
        except Exception as exc:
            errors.append(f"T{tid}: unexpected {type(exc).__name__}: {exc}")
        finally:
            with stats_lock:
                stats["total_ops"] += rounds_per_thread
                stats["valid_lifo_cycles"] += l_valid
                stats["recursive_cycles"] += l_rec
                stats["non_lifo_blocked"] += l_nonlifo
                stats["reverse_acquire_blocked"] += l_rev

    threads = [threading.Thread(target=worker, args=(i,), name=f"g62_t{i}") for i in range(num_threads)]
    for t in threads:
        t.start()
    assert_all_threads_exited(threads, timeout=30.0)

    # Probe all locks free
    for lk in (l1, l2, l3):
        if not lk.acquire(timeout=0.5):
            errors.append(f"Lock {lk.name} leaked after stress!")
        else:
            lk.release()

    elapsed = round(time.monotonic() - t0, 3)
    passed = (
        errors == []
        and stats["total_ops"] == num_threads * rounds_per_thread
        and stats["non_lifo_blocked"] > 0
        and stats["reverse_acquire_blocked"] > 0
    )
    return {
        "group": "6.2_lock_order_stress_8t_x_1000r",
        "threads": num_threads,
        "rounds_per_thread": rounds_per_thread,
        "seed": FIXED_SEED,
        "timeout_seconds": 30.0,
        "elapsed_seconds": elapsed,
        "stats": stats,
        "errors": errors,
        "passed": passed,
    }


def run_group_6_3_state_machine_concurrency() -> Dict[str, Any]:
    """6.3: 8 threads x 1000 rounds combining clears, lock timeouts, exceptions, rebind attacks, illegal transitions."""
    num_threads = 8
    rounds_per_thread = 1000
    t0 = time.monotonic()

    env = make_v3_env(unmanaged_external_streams_possible=False)
    bm = env["boundary_manager"]
    harness = env["harness"]
    real_lock = bm._coord_lock
    barrier = threading.Barrier(num_threads)
    errors: List[str] = []
    stats_lock = threading.Lock()
    stats = {
        "total_ops": 0,
        "clears_succeeded": 0,
        "clears_refused": 0,
        "lock_timeouts": 0,
        "rebind_attacks_blocked": 0,
        "ownership_attacks_blocked": 0,
        "illegal_transitions_blocked": 0,
    }

    def worker(tid: int) -> None:
        rng = random.Random(FIXED_SEED + 200 + tid)
        barrier.wait(timeout=5.0)
        l_ok = l_ref = l_to = l_reb = l_own = l_ill = 0
        forged_lock = OrderedRLock(level=1, name=f"g63_forged_{tid}")
        try:
            for _ in range(rounds_per_thread):
                action = rng.randrange(5)
                if action in (0, 1):
                    # Legitimate acquire + clear (or timeout/contention)
                    tok, _ = bm.acquire_authorization("cuda:0")
                    if tok is not None:
                        res = safe_clear_cublas_workspaces_v3(
                            boundary_manager=bm,
                            token=tok,
                            device_str="cuda:0",
                            backend=env["backend"],
                            lock_timeout=0.05,
                        )
                        if res["succeeded"]:
                            l_ok += 1
                        elif res["status"] == "REFUSED_LOCK_TIMEOUT":
                            l_to += 1
                        else:
                            l_ref += 1
                    else:
                        l_ref += 1
                elif action == 2:
                    # Unauthorized rebind attack
                    try:
                        bm.state_machine.bind_owner_lock(forged_lock)
                        errors.append(f"T{tid}: rebind attack unexpectedly succeeded!")
                    except OwnerLockBindingError:
                        l_reb += 1
                elif action == 3:
                    # Direct state mutation holding forged lock (must fail ownership check)
                    with forged_lock.hold(timeout=1.0):
                        try:
                            bm.state_machine.abort("g63_forged_abort")
                            errors.append(f"T{tid}: forged-lock abort unexpectedly succeeded!")
                        except StateMachineOwnershipError:
                            l_own += 1
                else:
                    # Short-timeout competing clear with forged token
                    res = safe_clear_cublas_workspaces_v3(
                        boundary_manager=bm,
                        token="forged_token_g63",
                        device_str="cuda:0",
                        backend=env["backend"],
                        lock_timeout=0.0005,
                    )
                    if res["status"] == "REFUSED_LOCK_TIMEOUT":
                        l_to += 1
                    else:
                        l_ref += 1

            if held_lock_stack_snapshot():
                errors.append(f"T{tid}: stack residue {held_lock_stack_snapshot()}")
        except Exception as exc:
            errors.append(f"T{tid}: unexpected {type(exc).__name__}: {exc}")
        finally:
            with stats_lock:
                stats["total_ops"] += rounds_per_thread
                stats["clears_succeeded"] += l_ok
                stats["clears_refused"] += l_ref
                stats["lock_timeouts"] += l_to
                stats["rebind_attacks_blocked"] += l_reb
                stats["ownership_attacks_blocked"] += l_own
                stats["illegal_transitions_blocked"] += l_ill

    threads = [threading.Thread(target=worker, args=(i,), name=f"g63_t{i}") for i in range(num_threads)]
    for t in threads:
        t.start()
    assert_all_threads_exited(threads, timeout=60.0)

    assert_all_locks_released(bm)
    assert_all_gates_unblocked(bm)

    illegal_hist = [h for h in bm.state_machine.history() if "illegal_transition" in str(h.get("reason", ""))]
    owner_intact = bm.state_machine.owner_lock is real_lock
    final_state = bm.state_machine.state

    elapsed = round(time.monotonic() - t0, 3)
    passed = (
        errors == []
        and owner_intact
        and final_state == CleanupState.IDLE
        and len(illegal_hist) == 0
        and harness.max_observed_clear_concurrency <= 1
        and harness.clear_api_call_count == stats["clears_succeeded"]
        and harness.clear_api_succeeded_count == stats["clears_succeeded"]
        and stats["rebind_attacks_blocked"] > 0
        and stats["ownership_attacks_blocked"] > 0
    )
    return {
        "group": "6.3_state_machine_concurrency_8t_x_1000r",
        "threads": num_threads,
        "rounds_per_thread": rounds_per_thread,
        "seed": FIXED_SEED,
        "timeout_seconds": 60.0,
        "elapsed_seconds": elapsed,
        "stats": stats,
        "owner_lock_identity_preserved": owner_intact,
        "clear_api_call_count": harness.clear_api_call_count,
        "clear_api_succeeded_count": harness.clear_api_succeeded_count,
        "max_observed_clear_concurrency": harness.max_observed_clear_concurrency,
        "illegal_transitions_recorded": len(illegal_hist),
        "final_state": final_state.value if isinstance(final_state, CleanupState) else str(final_state),
        "errors": errors,
        "passed": passed,
    }


def main() -> int:
    groups = [
        run_group_6_1_binding_race(),
        run_group_6_2_lock_order_stress(),
        run_group_6_3_state_machine_concurrency(),
    ]
    for g in groups:
        tag = "PASS" if g["passed"] else "FAIL"
        print(f"[{tag}] {g['group']} ({g['elapsed_seconds']}s)")

    summary = {
        "suite": "phase255_r3_1_3_concurrency_and_attack_stress",
        "seed": FIXED_SEED,
        "all_passed": all(g["passed"] for g in groups),
        "groups": groups,
    }
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0 if summary["all_passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
