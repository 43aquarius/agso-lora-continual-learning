"""Phase 2.5.5-R3.1.3 Section 6.4: Comprehensive Fault Injection Suite (10 scenarios)."""

from __future__ import annotations

import json
import sys
import threading
import time
from typing import Any, Callable, Dict, List

from diagnostics.cleanup_state_machine import (
    CleanupState,
    CleanupStateMachine,
    InvalidStateTransitionError,
    LockOrderViolationError,
    LockReleaseOrderError,
    OrderedRLock,
    OwnerLockBindingError,
    StateMachineOwnershipError,
    held_lock_stack_snapshot,
)
from diagnostics.workspace_clear_adapter import make_v3_env, safe_clear_cublas_workspaces_v3
from tests._helpers import (
    assert_all_gates_unblocked,
    assert_all_locks_released,
    assert_all_threads_exited,
)


class _UnderlyingFaultRLock:
    def __init__(self) -> None:
        self._inner = threading.RLock()
        self.fail_acquire = False
        self.fail_release = False

    def acquire(self, *args, **kwargs) -> bool:
        if self.fail_acquire:
            self.fail_acquire = False
            raise RuntimeError("injected_pre_acquire_error")
        return self._inner.acquire(*args, **kwargs)

    def release(self) -> None:
        if self.fail_release:
            self.fail_release = False
            raise OSError("injected_underlying_release_error")
        self._inner.release()


def _run_case(case_id: str, title: str, fn: Callable[[], Dict[str, Any]]) -> Dict[str, Any]:
    t0 = time.monotonic()
    try:
        detail = fn()
        passed = bool(detail.pop("passed", True))
        return {
            "id": case_id,
            "title": title,
            "passed": passed,
            "duration_ms": round((time.monotonic() - t0) * 1000.0, 2),
            "detail": detail,
        }
    except Exception as exc:
        return {
            "id": case_id,
            "title": title,
            "passed": False,
            "duration_ms": round((time.monotonic() - t0) * 1000.0, 2),
            "error": f"{type(exc).__name__}: {exc}",
        }


def fi_01_pre_acquire_exception() -> Dict[str, Any]:
    """Fault 1: Exception raised before/during underlying acquire() leaves stack clean & lock usable."""
    lk = OrderedRLock(level=1, name="fi01_L1")
    fault = _UnderlyingFaultRLock()
    object.__setattr__(lk, "_lock", fault)
    fault.fail_acquire = True
    caught = None
    try:
        lk.acquire()
    except RuntimeError as exc:
        caught = str(exc)
    stack_after_fail = held_lock_stack_snapshot()
    # Must still be acquirable cleanly after failure
    ok = lk.acquire(timeout=1.0)
    lk.release()
    return {
        "passed": caught == "injected_pre_acquire_error" and stack_after_fail == [] and ok and held_lock_stack_snapshot() == [],
        "caught": caught,
        "stack_after_fail": stack_after_fail,
        "recovery_acquire_ok": ok,
    }


def fi_02_post_acquire_exception() -> Dict[str, Any]:
    """Fault 2: Exception inside `with lock.hold():` guarantees clean LIFO release."""
    lk = OrderedRLock(level=1, name="fi02_L1")
    caught = None
    try:
        with lk.hold(timeout=1.0):
            raise ValueError("injected_post_acquire_body_error")
    except ValueError as exc:
        caught = str(exc)
    still_held = lk.is_held_by_current_thread()
    stack_after = held_lock_stack_snapshot()
    return {
        "passed": caught == "injected_post_acquire_body_error" and not still_held and stack_after == [],
        "caught": caught,
        "still_held": still_held,
        "stack_after": stack_after,
    }


def fi_03_state_transition_exception() -> Dict[str, Any]:
    """Fault 3: Illegal state transition aborts fail-closed, blocks clear_fn (0 calls), resets cleanly."""
    env = make_v3_env(unmanaged_external_streams_possible=False)
    bm = env["boundary_manager"]
    harness = env["harness"]
    tok, _ = bm.acquire_authorization("cuda:0")

    def inject_bad_state() -> None:
        bm.state_machine.inject_state_for_test("CORRUPTED_STATE", mark_corrupted=True)

    res = safe_clear_cublas_workspaces_v3(
        boundary_manager=bm,
        token=tok,
        device_str="cuda:0",
        backend=env["backend"],
        inside_critical_section_hook=inject_bad_state,
    )
    assert_all_locks_released(bm)
    assert_all_gates_unblocked(bm)
    return {
        "passed": (not res["executed"]) and harness.clear_api_call_count == 0 and bm.state_machine.is_corrupted,
        "status": res["status"],
        "clear_api_call_count": harness.clear_api_call_count,
        "final_state": str(bm.state_machine.state),
        "is_corrupted": bm.state_machine.is_corrupted,
    }


def fi_04_binding_process_exception() -> Dict[str, Any]:
    """Fault 4: Exception injected during bind_owner_lock() leaves object unbound & still safe."""
    sm = CleanupStateMachine()
    cand = OrderedRLock(level=1, name="fi04_cand")
    caught = None

    def fail_hook() -> None:
        raise RuntimeError("injected_binding_commit_crash")

    try:
        sm.bind_owner_lock(cand, _pre_commit_hook=fail_hook)
    except RuntimeError as exc:
        caught = str(exc)

    still_unbound = not sm.is_owner_bound and sm.owner_lock is None
    # Unbound production instance still refuses mutation
    refused_mutate = False
    try:
        sm.transition(CleanupState.ACQUIRING, "after_failed_bind")
    except StateMachineOwnershipError:
        refused_mutate = True

    # Subsequent clean binding succeeds once
    sm.bind_owner_lock(cand)
    bound_after = sm.is_owner_bound and sm.owner_lock is cand
    return {
        "passed": caught == "injected_binding_commit_crash" and still_unbound and refused_mutate and bound_after,
        "caught": caught,
        "still_unbound_after_error": still_unbound,
        "refused_mutate_while_unbound": refused_mutate,
        "bound_after_clean_retry": bound_after,
    }


def fi_05_pre_release_non_lifo_exception() -> Dict[str, Any]:
    """Fault 5: Non-LIFO release raises before underlying release; both locks & stack stay intact."""
    l1 = OrderedRLock(level=1, name="fi05_L1")
    l2 = OrderedRLock(level=2, name="fi05_L2")
    l1.acquire()
    l2.acquire()
    snap_before = held_lock_stack_snapshot()
    caught = False
    try:
        l1.release()
    except LockReleaseOrderError:
        caught = True
    snap_after = held_lock_stack_snapshot()
    both_held = l1.is_held_by_current_thread() and l2.is_held_by_current_thread()
    l2.release()
    l1.release()
    return {
        "passed": caught and snap_after == snap_before and both_held and held_lock_stack_snapshot() == [],
        "caught_lock_release_order_error": caught,
        "stack_preserved": snap_after == snap_before,
        "both_still_held": both_held,
    }


def fi_06_underlying_release_exception() -> Dict[str, Any]:
    """Fault 6: Underlying RLock.release() raises OSError; stack NOT popped; retry releases cleanly."""
    lk = OrderedRLock(level=1, name="fi06_L1")
    fault = _UnderlyingFaultRLock()
    object.__setattr__(lk, "_lock", fault)
    lk.acquire()
    snap_before = held_lock_stack_snapshot()
    fault.fail_release = True
    caught = None
    try:
        lk.release()
    except OSError as exc:
        caught = str(exc)
    snap_after_err = held_lock_stack_snapshot()
    lk.release()
    snap_final = held_lock_stack_snapshot()
    return {
        "passed": caught == "injected_underlying_release_error" and snap_after_err == snap_before and snap_final == [],
        "caught": caught,
        "stack_preserved_on_error": snap_after_err == snap_before,
        "stack_empty_after_retry": snap_final == [],
    }


def fi_07_worker_join_timeout() -> Dict[str, Any]:
    """Fault 7: Worker join timeout marks all_joined=False and blocks clear authorization."""
    env = make_v3_env(unmanaged_external_streams_possible=False)
    bm = env["boundary_manager"]
    wr = env["worker_registry"]
    started = threading.Event()
    gate = threading.Event()

    def slow() -> None:
        started.set()
        gate.wait(timeout=5.0)

    wid, _ = wr.start_managed_worker(target=slow, name="fi07_worker")
    started.wait(timeout=5.0)
    try:
        jr = wr.join_worker(wid, timeout=0.02)
        tok, audit = bm.acquire_authorization("cuda:0")
    finally:
        gate.set()
        wr.join_worker(wid, timeout=5.0)
    assert_all_locks_released(bm)
    assert_all_gates_unblocked(bm)
    return {
        "passed": jr.is_alive and jr.exit_state.value == "ALIVE" and tok is None and (not audit["granted"]),
        "worker_is_alive": jr.is_alive, "exit_state": jr.exit_state.value,
        "auth_granted": audit["granted"],
    }


def fi_08_clear_api_raises_fi15_accounting() -> Dict[str, Any]:
    """Fault 8: clear_fn raises RuntimeError -> call_count==1, succeeded_count==0, IDLE, locks released."""
    env = make_v3_env(unmanaged_external_streams_possible=False)
    bm = env["boundary_manager"]
    harness = env["harness"]
    harness.api_exception = RuntimeError("fi08_clear_api_boom")
    tok, _ = bm.acquire_authorization("cuda:0")
    res = safe_clear_cublas_workspaces_v3(
        boundary_manager=bm,
        token=tok,
        device_str="cuda:0",
        backend=env["backend"],
    )
    assert_all_locks_released(bm)
    assert_all_gates_unblocked(bm)
    return {
        "passed": (
            res["clear_api_invoked"] is True
            and res["succeeded"] is False
            and harness.clear_api_call_count == 1
            and harness.clear_api_succeeded_count == 0
            and bm.state_machine.state == CleanupState.IDLE
        ),
        "clear_api_invoked": res["clear_api_invoked"],
        "succeeded": res["succeeded"],
        "clear_api_call_count": harness.clear_api_call_count,
        "clear_api_succeeded_count": harness.clear_api_succeeded_count,
        "final_state": bm.state_machine.state.value,
    }


def fi_09_multithread_rebind_and_timeout_contention() -> Dict[str, Any]:
    """Fault 9: Multi-thread contention combining rebind attacks + lock timeout while owner clears."""
    env = make_v3_env(unmanaged_external_streams_possible=False)
    bm = env["boundary_manager"]
    harness = env["harness"]
    real_lock = bm._coord_lock
    in_cs = threading.Event()
    attackers_done = threading.Event()
    rebind_blocked = 0
    timeout_refused = 0
    cnt_lock = threading.Lock()
    tok, _ = bm.acquire_authorization("cuda:0")

    def hook() -> None:
        in_cs.set()
        attackers_done.wait(timeout=5.0)

    def attacker_rebind(idx: int) -> None:
        nonlocal rebind_blocked
        in_cs.wait(timeout=5.0)
        forged = OrderedRLock(level=1, name=f"fi09_forged_{idx}")
        try:
            bm.state_machine.bind_owner_lock(forged)
        except OwnerLockBindingError:
            with cnt_lock:
                rebind_blocked += 1

    def attacker_timeout() -> None:
        nonlocal timeout_refused
        in_cs.wait(timeout=5.0)
        r = safe_clear_cublas_workspaces_v3(
            boundary_manager=bm,
            token=tok,
            device_str="cuda:0",
            backend=env["backend"],
            lock_timeout=0.02,
        )
        if r["status"] == "REFUSED_LOCK_TIMEOUT":
            with cnt_lock:
                timeout_refused += 1

    ts = [threading.Thread(target=attacker_rebind, args=(i,)) for i in range(4)]
    ts.append(threading.Thread(target=attacker_timeout))

    def coordinator_wait() -> None:
        for t in ts:
            t.join(timeout=5.0)
        attackers_done.set()

    for t in ts:
        t.start()
    waiter = threading.Thread(target=coordinator_wait)
    waiter.start()

    res = safe_clear_cublas_workspaces_v3(
        boundary_manager=bm,
        token=tok,
        device_str="cuda:0",
        backend=env["backend"],
        inside_critical_section_hook=hook,
    )
    assert_all_threads_exited(ts + [waiter], timeout=5.0)
    assert_all_locks_released(bm)
    assert_all_gates_unblocked(bm)
    return {
        "passed": (
            res["succeeded"]
            and rebind_blocked == 4
            and timeout_refused == 1
            and bm.state_machine.owner_lock is real_lock
            and harness.clear_api_call_count == 1
        ),
        "rebind_blocked": rebind_blocked,
        "timeout_refused": timeout_refused,
        "owner_preserved": bm.state_machine.owner_lock is real_lock,
        "clear_api_call_count": harness.clear_api_call_count,
    }


def fi_10_illegal_lock_order_acquisition() -> Dict[str, Any]:
    """Fault 10: Acquiring Level 1 while holding Level 2 raises LockOrderViolationError without corrupting stack."""
    l1 = OrderedRLock(level=1, name="fi10_L1")
    l2 = OrderedRLock(level=2, name="fi10_L2")
    caught = False
    with l2.hold(timeout=1.0):
        snap_before = held_lock_stack_snapshot()
        try:
            l1.acquire(timeout=0.1)
        except LockOrderViolationError:
            caught = True
        snap_after = held_lock_stack_snapshot()
    return {
        "passed": caught and snap_after == snap_before and held_lock_stack_snapshot() == [],
        "caught_lock_order_violation": caught,
        "stack_preserved": snap_after == snap_before,
        "stack_clean_after_exit": held_lock_stack_snapshot() == [],
    }


def main() -> int:
    cases = [
        ("R313-FI-01", "获取锁前异常", fi_01_pre_acquire_exception),
        ("R313-FI-02", "获取锁后异常", fi_02_post_acquire_exception),
        ("R313-FI-03", "状态迁移异常与损坏阻断", fi_03_state_transition_exception),
        ("R313-FI-04", "绑定过程异常", fi_04_binding_process_exception),
        ("R313-FI-05", "释放锁前非 LIFO 异常", fi_05_pre_release_non_lifo_exception),
        ("R313-FI-06", "底层 RLock 释放异常", fi_06_underlying_release_exception),
        ("R313-FI-07", "Worker join 超时", fi_07_worker_join_timeout),
        ("R313-FI-08", "清理 API 抛异常（FI-15 分离记账）", fi_08_clear_api_raises_fi15_accounting),
        ("R313-FI-09", "多线程重绑定攻击 + 锁超时竞争", fi_09_multithread_rebind_and_timeout_contention),
        ("R313-FI-10", "非法锁顺序获取", fi_10_illegal_lock_order_acquisition),
    ]
    results = [_run_case(cid, title, fn) for cid, title, fn in cases]
    for r in results:
        tag = "PASS" if r["passed"] else "FAIL"
        print(f"[{tag}] {r['id']} ({r['title']}): {r.get('detail', r.get('error'))}")

    summary = {
        "suite": "phase255_r3_1_3_fault_injections",
        "total": len(results),
        "passed": sum(1 for r in results if r["passed"]),
        "failed": sum(1 for r in results if not r["passed"]),
        "all_passed": all(r["passed"] for r in results),
        "results": results,
    }
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0 if summary["all_passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
