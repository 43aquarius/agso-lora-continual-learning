"""Phase 2.5.5-R3.1.4 Section 11.4: Comprehensive 10-Scenario Fault Injection Suite."""

from __future__ import annotations

import json
import sys
import threading
import time
from typing import Any, Callable, Dict, List
from unittest import mock

from diagnostics import cleanup_state_machine as csm_mod
from diagnostics import workspace_clear_authorization as wca_mod
from diagnostics.cleanup_state_machine import (
    CleanupState,
    CleanupStateMachine,
    LockReleaseOrderError,
    OrderedRLock,
    OwnerLockBindingError,
    UninitializedStateMachineError,
    held_lock_stack_snapshot,
)
from diagnostics.stream_registry import ManagedStreamRegistry
from diagnostics.worker_registry import ManagedWorkerRegistry
from diagnostics.workspace_clear_adapter import make_v3_env, safe_clear_cublas_workspaces_v3
from diagnostics.workspace_clear_authorization import (
    TransactionCoordinator,
    WorkspaceClearBoundaryManager,
)
from tests._helpers import (
    assert_all_gates_unblocked,
    assert_all_locks_released,
    assert_all_threads_exited,
)


class _FaultyRLock:
    def __init__(self) -> None:
        self._inner = threading.RLock()
        self.fail_release = False

    def acquire(self, *args, **kwargs) -> bool:
        return self._inner.acquire(*args, **kwargs)

    def release(self) -> None:
        if self.fail_release:
            self.fail_release = False
            raise OSError("r314_fi_underlying_release_error")
        self._inner.release()


def _run_case(cid: str, title: str, fn: Callable[[], Dict[str, Any]]) -> Dict[str, Any]:
    t0 = time.monotonic()
    try:
        detail = fn()
        passed = bool(detail.pop("passed", True))
        return {
            "id": cid,
            "title": title,
            "passed": passed,
            "duration_ms": round((time.monotonic() - t0) * 1000.0, 2),
            "detail": detail,
        }
    except Exception as exc:
        return {
            "id": cid,
            "title": title,
            "passed": False,
            "duration_ms": round((time.monotonic() - t0) * 1000.0, 2),
            "error": f"{type(exc).__name__}: {exc}",
        }


def fi_01_constructor_param_validation_exception() -> Dict[str, Any]:
    """1) Constructor param validation failures fail closed with zero usable instances."""
    caught_unbound = caught_both = caught_l2 = False
    try:
        CleanupStateMachine()
    except OwnerLockBindingError:
        caught_unbound = True
    try:
        CleanupStateMachine(owner_lock=OrderedRLock(level=1, name="fi01"), standalone_test_mode=True)
    except ValueError:
        caught_both = True
    try:
        CleanupStateMachine(owner_lock=OrderedRLock(level=2, name="fi01_l2"))
    except ValueError:
        caught_l2 = True
    return {
        "passed": caught_unbound and caught_both and caught_l2,
        "caught_unbound": caught_unbound,
        "caught_both": caught_both,
        "caught_level2": caught_l2,
    }


def fi_02_owner_lock_init_exception() -> Dict[str, Any]:
    """2) Exception during BoundaryManager _coord_lock creation leaves half-init BM unusable."""
    captured: List[WorkspaceClearBoundaryManager] = []
    orig_init = WorkspaceClearBoundaryManager.__init__

    def _cap(self_obj, *a, **kw):
        captured.append(self_obj)
        orig_init(self_obj, *a, **kw)

    wr, sr, tx = ManagedWorkerRegistry(), ManagedStreamRegistry(unmanaged_external_streams_possible=False), TransactionCoordinator()
    with mock.patch.object(wca_mod, "OrderedRLock", side_effect=RuntimeError("fi02_coord_lock_boom")):
        with mock.patch.object(WorkspaceClearBoundaryManager, "__init__", _cap):
            try:
                WorkspaceClearBoundaryManager(wr, sr, tx)
            except RuntimeError:
                pass
    half_bm = captured[0]
    refused = False
    try:
        half_bm.acquire_authorization("cuda:0")
    except UninitializedStateMachineError:
        refused = True
    return {"passed": (not half_bm.is_initialized) and refused, "is_initialized": half_bm.is_initialized, "refused": refused}


def fi_03_internal_state_init_exception() -> Dict[str, Any]:
    """3) Exception during CleanupStateMachine internal Level 2 lock init leaves half-init SM unusable."""
    real_lock = OrderedRLock(level=1, name="fi03_real")
    captured: List[CleanupStateMachine] = []
    orig_init = CleanupStateMachine.__init__

    def _cap(self_obj, **kw):
        captured.append(self_obj)
        orig_init(self_obj, **kw)

    with mock.patch.object(OrderedRLock, "__init__", side_effect=RuntimeError("fi03_sm_lock_boom")):
        with mock.patch.object(CleanupStateMachine, "__init__", _cap):
            try:
                CleanupStateMachine(owner_lock=real_lock)
            except RuntimeError:
                pass
    half_sm = captured[0]
    refused = False
    with real_lock.hold():
        try:
            half_sm.transition(CleanupState.ACQUIRING, "fi03")
        except UninitializedStateMachineError:
            refused = True
    return {"passed": (not half_sm.is_initialized) and refused, "is_initialized": half_sm.is_initialized, "refused": refused}


def fi_04_pre_initialized_flag_exception() -> Dict[str, Any]:
    """4) Exception in BoundaryManager registry binding BEFORE _initialized=True leaves BM fail-closed."""
    captured: List[WorkspaceClearBoundaryManager] = []
    orig_init = WorkspaceClearBoundaryManager.__init__

    def _cap(self_obj, *a, **kw):
        captured.append(self_obj)
        orig_init(self_obj, *a, **kw)

    wr, sr, tx = ManagedWorkerRegistry(), ManagedStreamRegistry(unmanaged_external_streams_possible=False), TransactionCoordinator()
    with mock.patch.object(tx, "bind_coordinator", side_effect=RuntimeError("fi04_tx_bind_boom")):
        with mock.patch.object(WorkspaceClearBoundaryManager, "__init__", _cap):
            try:
                WorkspaceClearBoundaryManager(wr, sr, tx)
            except RuntimeError:
                pass
    half_bm = captured[0]
    refused = False
    try:
        _ = half_bm.state_machine
    except UninitializedStateMachineError:
        refused = True
    return {"passed": (not half_bm.is_initialized) and refused, "is_initialized": half_bm.is_initialized, "refused": refused}


def fi_05_exception_during_normal_cleanup() -> Dict[str, Any]:
    """5) Exception raised inside critical section hook aborts cleanly, releases locks & gates, 0 clear calls."""
    env = make_v3_env(unmanaged_external_streams_possible=False)
    bm = env["boundary_manager"]
    harness = env["harness"]
    tok, _ = bm.acquire_authorization("cuda:0")
    res = safe_clear_cublas_workspaces_v3(
        boundary_manager=bm,
        token=tok,
        device_str="cuda:0",
        backend=env["backend"],
        inside_critical_section_hook=lambda: (_ for _ in ()).throw(RuntimeError("fi05_cs_hook_boom")),
    )
    assert_all_locks_released(bm)
    assert_all_gates_unblocked(bm)
    succeeded = bool(res.get("succeeded", False))
    clear_api_invoked = bool(res.get("clear_api_invoked", False))
    err_str = repr(res)
    aborted_cleanly = (
        (not succeeded)
        and (not clear_api_invoked)
        and ("fi05_cs_hook_boom" in err_str)
        and harness.clear_api_call_count == 0
        and bm.state_machine.state == CleanupState.IDLE
    )
    return {
        "passed": aborted_cleanly,
        "succeeded": succeeded,
        "clear_api_invoked": clear_api_invoked,
        "clear_api_call_count": harness.clear_api_call_count,
        "final_state": bm.state_machine.state.value,
        "error_captured": "fi05_cs_hook_boom" in err_str,
    }


def fi_06_underlying_lock_release_exception() -> Dict[str, Any]:
    """6) Underlying RLock.release() raises OSError; stack preserved; retry succeeds."""
    lk = OrderedRLock(level=1, name="fi06_L1")
    fault = _FaultyRLock()
    object.__setattr__(lk, "_lock", fault)
    lk.acquire()
    snap = held_lock_stack_snapshot()
    fault.fail_release = True
    caught = False
    try:
        lk.release()
    except OSError:
        caught = True
    stack_after_err = held_lock_stack_snapshot()
    lk.release()
    return {
        "passed": caught and stack_after_err == snap and held_lock_stack_snapshot() == [],
        "caught": caught,
        "stack_preserved": stack_after_err == snap,
        "stack_clean_after_retry": held_lock_stack_snapshot() == [],
    }


def fi_07_multithread_construction_race() -> Dict[str, Any]:
    """7) 16 threads concurrently construct independent BoundaryManagers; each has distinct intact owner_lock."""
    num = 16
    barrier = threading.Barrier(num)
    bms: List[WorkspaceClearBoundaryManager] = []
    lk = threading.Lock()

    def build() -> None:
        barrier.wait(timeout=5.0)
        env = make_v3_env(unmanaged_external_streams_possible=False)
        with lk:
            bms.append(env["boundary_manager"])

    ts = [threading.Thread(target=build) for _ in range(num)]
    for t in ts:
        t.start()
    assert_all_threads_exited(ts, timeout=10.0)
    all_ok = all(bm.is_initialized and bm.state_machine.owner_lock is bm._coord_lock for bm in bms)
    unique_locks = len({id(bm._coord_lock) for bm in bms}) == num
    return {"passed": len(bms) == num and all_ok and unique_locks, "count": len(bms), "all_ok": all_ok, "unique_locks": unique_locks}


def fi_08_erroneous_state_machine_replacement() -> Dict[str, Any]:
    """8) Attempting to replace bm.state_machine or bm._state_machine fails; original intact."""
    env = make_v3_env(unmanaged_external_streams_possible=False)
    bm = env["boundary_manager"]
    orig_sm = bm.state_machine
    fake_sm = CleanupStateMachine(standalone_test_mode=True)
    b1 = b2 = False
    try:
        bm.state_machine = fake_sm  # type: ignore[misc]
    except AttributeError:
        b1 = True
    try:
        bm._state_machine = fake_sm  # type: ignore[misc]
    except AttributeError:
        b2 = True
    return {"passed": b1 and b2 and bm.state_machine is orig_sm, "public_blocked": b1, "private_blocked": b2, "identity_preserved": bm.state_machine is orig_sm}


def fi_09_erroneous_coord_lock_replacement() -> Dict[str, Any]:
    """9) Attempting to replace bm._coord_lock or bm.coord_lock fails; identity invariant holds."""
    env = make_v3_env(unmanaged_external_streams_possible=False)
    bm = env["boundary_manager"]
    orig_lock = bm._coord_lock
    fake_lock = OrderedRLock(level=1, name="fi09_fake")
    b1 = b2 = False
    try:
        bm._coord_lock = fake_lock  # type: ignore[misc]
    except AttributeError:
        b1 = True
    try:
        bm.coord_lock = fake_lock  # type: ignore[misc]
    except AttributeError:
        b2 = True
    inv = bm._coord_lock is orig_lock and bm.state_machine.owner_lock is bm._coord_lock
    return {"passed": b1 and b2 and inv, "private_blocked": b1, "public_blocked": b2, "invariant_preserved": inv}


def fi_10_clear_api_exception_fi15_split() -> Dict[str, Any]:
    """10) clear_fn raises RuntimeError -> call_count==1, succeeded_count==0, IDLE, locks & gates clean."""
    env = make_v3_env(unmanaged_external_streams_possible=False)
    bm = env["boundary_manager"]
    harness = env["harness"]
    harness.api_exception = RuntimeError("fi10_r314_clear_boom")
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


def main() -> int:
    cases = [
        ("R314-FI-01", "构造参数校验异常", fi_01_constructor_param_validation_exception),
        ("R314-FI-02", "owner lock 初始化异常", fi_02_owner_lock_init_exception),
        ("R314-FI-03", "内部状态机锁初始化异常", fi_03_internal_state_init_exception),
        ("R314-FI-04", "初始化完成前异常（半初始化 BM）", fi_04_pre_initialized_flag_exception),
        ("R314-FI-05", "正常清理临界区中异常", fi_05_exception_during_normal_cleanup),
        ("R314-FI-06", "底层锁释放异常", fi_06_underlying_lock_release_exception),
        ("R314-FI-07", "多线程构造竞争", fi_07_multithread_construction_race),
        ("R314-FI-08", "错误状态机引用替换", fi_08_erroneous_state_machine_replacement),
        ("R314-FI-09", "错误协调锁引用替换", fi_09_erroneous_coord_lock_replacement),
        ("R314-FI-10", "清理 API 异常（FI-15 口径）", fi_10_clear_api_exception_fi15_split),
    ]
    results = [_run_case(cid, title, fn) for cid, title, fn in cases]
    for r in results:
        tag = "PASS" if r["passed"] else "FAIL"
        print(f"[{tag}] {r['id']} ({r['title']}): {r.get('detail', r.get('error'))}")

    summary = {
        "suite": "phase255_r3_1_4_fault_injections",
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
