"""Phase 2.5.5-R3.1.5 Section 10.3: 8 Deterministic Fault Injection Scenarios (seed=20261208)."""

from __future__ import annotations

import json
import sys
import threading
import time
from typing import Any, Callable, Dict, List
from unittest import mock

from diagnostics.cleanup_state_machine import (
    CleanupState,
    CleanupStateMachine,
    CorruptedStateMachineError,
    InvalidStateTransitionError,
    OrderedRLock,
    UninitializedStateMachineError,
)
from diagnostics.workspace_clear_adapter import make_v3_env, safe_clear_cublas_workspaces_v3
from tests._helpers import (
    FIXED_SEED,
    assert_all_gates_unblocked,
    assert_all_locks_released,
    assert_all_threads_exited,
)


def _run(cid: str, title: str, fn: Callable[[], Dict[str, Any]]) -> Dict[str, Any]:
    t0 = time.monotonic()
    try:
        detail = fn()
        ok = bool(detail.pop("passed", False))
        return {
            "id": cid,
            "title": title,
            "passed": ok,
            "duration_ms": round((time.monotonic() - t0) * 1000.0, 2),
            "detail": detail,
        }
    except BaseException as exc:
        return {
            "id": cid,
            "title": title,
            "passed": False,
            "duration_ms": round((time.monotonic() - t0) * 1000.0, 2),
            "error": f"{type(exc).__name__}: {exc}",
        }


def fi_01_state_validation_exception() -> Dict[str, Any]:
    """1) Unknown/non-enum target rejected at validation with zero state/history change."""
    env = make_v3_env(unmanaged_external_streams_possible=False)
    bm = env["boundary_manager"]
    sm = bm.state_machine
    caught = False
    with bm.coord_lock.hold():
        try:
            sm.transition("UNKNOWN_STATE", "fi01")
        except InvalidStateTransitionError:
            caught = True
    return {
        "passed": caught and sm.state == CleanupState.IDLE and sm.history() == [] and not sm.is_corrupted,
        "caught": caught,
        "state": sm.state.value,
        "history_len": len(sm.history()),
    }


def fi_02_transition_matrix_exception() -> Dict[str, Any]:
    """2) Disallowed transition (IDLE -> CLEARING) rejected with zero mutation."""
    env = make_v3_env(unmanaged_external_streams_possible=False)
    bm = env["boundary_manager"]
    sm = bm.state_machine
    caught = False
    with bm.coord_lock.hold():
        try:
            sm.transition_or_raise(CleanupState.IDLE, CleanupState.CLEARING, "fi02")
        except InvalidStateTransitionError:
            caught = True
    return {
        "passed": caught and sm.state == CleanupState.IDLE and sm.history() == [],
        "caught": caught,
        "state": sm.state.value,
        "history_len": len(sm.history()),
    }


def fi_03_state_commit_write_exception() -> Dict[str, Any]:
    """3) Exception inside _write_state_atomic rolls back cleanly."""
    env = make_v3_env(unmanaged_external_streams_possible=False)
    bm = env["boundary_manager"]
    sm = bm.state_machine
    caught = False
    with bm.coord_lock.hold():
        with mock.patch.object(CleanupStateMachine, "_write_state_atomic", side_effect=RuntimeError("fi03_state_boom")):
            try:
                sm.transition_or_raise(CleanupState.IDLE, CleanupState.ACQUIRING, "fi03")
            except RuntimeError:
                caught = True
    return {
        "passed": caught and sm.state == CleanupState.IDLE and sm.history() == [],
        "caught": caught,
        "state": sm.state.value,
        "history_len": len(sm.history()),
    }


def fi_04_history_commit_write_exception() -> Dict[str, Any]:
    """4) Exception inside _write_history_atomic rolls back BOTH _state and _history atomically."""
    env = make_v3_env(unmanaged_external_streams_possible=False)
    bm = env["boundary_manager"]
    sm = bm.state_machine
    caught = False
    with bm.coord_lock.hold():
        with mock.patch.object(CleanupStateMachine, "_write_history_atomic", side_effect=RuntimeError("fi04_hist_boom")):
            try:
                sm.transition_or_raise(CleanupState.IDLE, CleanupState.ACQUIRING, "fi04")
            except RuntimeError:
                caught = True
    return {
        "passed": caught and sm.state == CleanupState.IDLE and sm.history() == [] and not sm.is_corrupted,
        "caught": caught,
        "state_rolled_back_to_idle": sm.state == CleanupState.IDLE,
        "history_len": len(sm.history()),
    }


def fi_05_corrupted_latch_terminal() -> Dict[str, Any]:
    """5) Corrupted state machine refuses all transitions and reset_to_idle; no bypass flag exists."""
    env = make_v3_env(unmanaged_external_streams_possible=False)
    bm = env["boundary_manager"]
    sm = bm.state_machine
    object.__setattr__(sm, "_corrupted", True)
    trans_refused = reset_refused = bypass_refused = False
    with bm.coord_lock.hold():
        try:
            sm.transition(CleanupState.ACQUIRING, "fi05")
        except CorruptedStateMachineError:
            trans_refused = True
        try:
            sm.reset_to_idle("fi05")
        except CorruptedStateMachineError:
            reset_refused = True
        try:
            sm.reset_to_idle("fi05", allow_corrupted_recovery=True)  # type: ignore[call-arg]
        except TypeError:
            bypass_refused = True
    tok, _ = bm.acquire_authorization("cuda:0")
    return {
        "passed": trans_refused and reset_refused and bypass_refused and tok is None and sm.is_corrupted,
        "trans_refused": trans_refused,
        "reset_refused": reset_refused,
        "bypass_refused": bypass_refused,
        "token_refused": tok is None,
    }


def fi_06_cleanup_callback_and_api_exceptions() -> Dict[str, Any]:
    """6) Pre-clear hook exception blocks clear_fn (0 calls); clear API exception follows FI-15 split."""
    env1 = make_v3_env(unmanaged_external_streams_possible=False)
    bm1, h1 = env1["boundary_manager"], env1["harness"]
    tok1, _ = bm1.acquire_authorization("cuda:0")
    r1 = safe_clear_cublas_workspaces_v3(
        boundary_manager=bm1, token=tok1, device_str="cuda:0", backend=env1["backend"],
        inside_critical_section_hook=lambda: (_ for _ in ()).throw(RuntimeError("fi06_hook_boom")),
    )
    assert_all_locks_released(bm1)
    assert_all_gates_unblocked(bm1)

    env2 = make_v3_env(unmanaged_external_streams_possible=False)
    bm2, h2 = env2["boundary_manager"], env2["harness"]
    h2.api_exception = RuntimeError("fi06_api_boom")
    tok2, _ = bm2.acquire_authorization("cuda:0")
    r2 = safe_clear_cublas_workspaces_v3(boundary_manager=bm2, token=tok2, device_str="cuda:0", backend=env2["backend"])
    assert_all_locks_released(bm2)
    assert_all_gates_unblocked(bm2)

    ok = (
        (not r1["succeeded"]) and (not r1["clear_api_invoked"]) and h1.clear_api_call_count == 0
        and bm1.state_machine.state == CleanupState.IDLE
        and r2["clear_api_invoked"] and (not r2["succeeded"])
        and h2.clear_api_call_count == 1 and h2.clear_api_succeeded_count == 0
        and bm2.state_machine.state == CleanupState.IDLE
    )
    return {
        "passed": ok,
        "hook_clear_calls": h1.clear_api_call_count,
        "api_clear_calls": h2.clear_api_call_count,
        "api_clear_succeeded": h2.clear_api_succeeded_count,
    }


def fi_07_thread_race_exception() -> Dict[str, Any]:
    """7) Concurrent 8-thread race mixing legal cycles and injected exceptions preserves state/history consistency."""
    env = make_v3_env(unmanaged_external_streams_possible=False)
    bm = env["boundary_manager"]
    sm = bm.state_machine
    barrier = threading.Barrier(8)
    errs: List[str] = []

    def _w(tid: int) -> None:
        barrier.wait(timeout=5.0)
        for _ in range(50):
            with bm.coord_lock.hold(timeout=5.0):
                if tid % 2 == 0:
                    sm.transition_or_raise(CleanupState.IDLE, CleanupState.ACQUIRING, "fi07")
                    sm.abort("fi07_abort")
                    sm.reset_to_idle("fi07_reset")
                else:
                    try:
                        sm.transition("INVALID_RACE", "fi07_bad")
                        errs.append("illegal_succeeded")
                    except InvalidStateTransitionError:
                        pass

    threads = [threading.Thread(target=_w, args=(i,)) for i in range(8)]
    for t in threads:
        t.start()
    assert_all_threads_exited(threads)
    hist = sm.history()
    ok = (not errs) and sm.state == CleanupState.IDLE and len(hist) == 4 * 50 * 3
    return {"passed": ok, "history_len": len(hist), "final_state": sm.state.value, "errors": errs}


def fi_08_object_initialization_exception() -> Dict[str, Any]:
    """8) Exception during CleanupStateMachine __init__ leaves half-initialized object fail-closed."""
    real_lock = OrderedRLock(level=1, name="fi08_real")
    captured: List[CleanupStateMachine] = []
    orig_init = CleanupStateMachine.__init__

    def _cap(self_obj: CleanupStateMachine, **kw) -> None:
        captured.append(self_obj)
        orig_init(self_obj, **kw)

    with mock.patch.object(OrderedRLock, "__init__", side_effect=RuntimeError("fi08_init_boom")):
        with mock.patch.object(CleanupStateMachine, "__init__", _cap):
            try:
                CleanupStateMachine(owner_lock=real_lock)
            except RuntimeError:
                pass
    half = captured[0]
    refused = False
    with real_lock.hold():
        try:
            half.transition(CleanupState.ACQUIRING, "fi08")
        except UninitializedStateMachineError:
            refused = True
    return {"passed": (not half.is_initialized) and refused, "is_initialized": half.is_initialized, "refused": refused}


def main() -> int:
    cases = [
        ("R315-FI-01", "状态验证异常（非法目标状态）", fi_01_state_validation_exception),
        ("R315-FI-02", "迁移矩阵异常（不允许的状态迁移）", fi_02_transition_matrix_exception),
        ("R315-FI-03", "状态提交写入异常（_write_state_atomic）", fi_03_state_commit_write_exception),
        ("R315-FI-04", "历史记录提交异常（_write_history_atomic 原子回滚）", fi_04_history_commit_write_exception),
        ("R315-FI-05", "corrupted 终态锁死与绕过拒绝", fi_05_corrupted_latch_terminal),
        ("R315-FI-06", "清理回调异常与清理 API 异常（FI-15 拆分口径）", fi_06_cleanup_callback_and_api_exceptions),
        ("R315-FI-07", "线程竞争异常与状态历史一致性", fi_07_thread_race_exception),
        ("R315-FI-08", "对象初始化异常（半初始化 fail-closed）", fi_08_object_initialization_exception),
    ]
    results = []
    for cid, title, fn in cases:
        r = _run(cid, title, fn)
        tag = "PASS" if r["passed"] else "FAIL"
        print(f"[{tag}] {cid} ({title}): {r.get('detail', r.get('error'))}")
        results.append(r)

    passed = sum(1 for r in results if r["passed"])
    summary = {
        "suite": "phase255_r3_1_5_fault_injections",
        "seed": FIXED_SEED,
        "total": len(results),
        "passed": passed,
        "failed": len(results) - passed,
        "all_passed": passed == len(results),
        "results": results,
    }
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0 if summary["all_passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
