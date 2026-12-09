"""Section 5.E & Section 6: 27-scenario fault-injection runner for Phase 2.5.5-R3.1.2.

Includes:
- FI-01..FI-18 (complete R3.1.1 baseline with FI-15 reporting FIXED: clear_api_call_count=1, clear_api_succeeded=False)
- FI-19..FI-27 (9 new Section 5.E state-machine concurrency & corruption fault-injection scenarios)
"""

from __future__ import annotations

import json
import sys
import threading
import time
from pathlib import Path
from typing import Any, Callable, Dict, List

R312_ROOT = Path(__file__).resolve().parents[1]
if str(R312_ROOT) not in sys.path:
    sys.path.insert(0, str(R312_ROOT))

from diagnostics.cleanup_state_machine import (
    CleanupState,
    LockAcquisitionTimeoutError,
    StateMachineOwnershipError,
)
from diagnostics.worker_registry import WorkerExitState
from diagnostics.workspace_clear_adapter import make_v3_env, safe_clear_cublas_workspaces_v3
from tests._helpers import (
    assert_all_gates_unblocked,
    assert_all_locks_released,
    assert_all_threads_exited,
)


def _locks_ok(bm: Any) -> bool:
    try:
        assert_all_locks_released(bm)
        return True
    except AssertionError:
        return False


def _gates_ok(bm: Any) -> bool:
    try:
        assert_all_gates_unblocked(bm)
        return True
    except AssertionError:
        return False


def _run(
    scenario_id: str,
    title: str,
    test_input: str,
    expected: str,
    fn: Callable[[], Dict[str, Any]],
) -> Dict[str, Any]:
    t0 = time.monotonic()
    try:
        r = fn()
        return {
            "scenario_id": scenario_id,
            "title": title,
            "test_input": test_input,
            "event_order": r["event_order"],
            "expected_result": expected,
            "actual_result": r["actual_result"],
            "clear_api_call_count": r["clear_api_call_count"],
            "clear_api_succeeded_count": r["clear_api_succeeded_count"],
            "all_threads_exited": r["all_threads_exited"],
            "all_locks_released": r["all_locks_released"],
            "all_gates_unblocked": r["all_gates_unblocked"],
            "final_state_machine_state": r["final_state_machine_state"],
            "duration_ms": round((time.monotonic() - t0) * 1000.0, 2),
            "passed": bool(r["passed"]),
        }
    except BaseException as exc:
        return {
            "scenario_id": scenario_id,
            "title": title,
            "test_input": test_input,
            "event_order": [f"unhandled_exception:{type(exc).__name__}:{exc}"],
            "expected_result": expected,
            "actual_result": f"ERROR:{type(exc).__name__}:{exc}",
            "clear_api_call_count": -1,
            "clear_api_succeeded_count": -1,
            "all_threads_exited": False,
            "all_locks_released": False,
            "all_gates_unblocked": False,
            "final_state_machine_state": "ERROR",
            "duration_ms": round((time.monotonic() - t0) * 1000.0, 2),
            "passed": False,
        }


def run_all_27_fault_injections() -> List[Dict[str, Any]]:
    results: List[Dict[str, Any]] = []

    def _pack(bm, harness, events, actual, passed, threads_ok=True):
        st = bm.state_machine.state
        return {
            "passed": passed,
            "event_order": events,
            "actual_result": actual,
            "clear_api_call_count": harness.clear_api_call_count,
            "clear_api_succeeded_count": harness.clear_api_succeeded_count,
            "all_threads_exited": threads_ok,
            "all_locks_released": _locks_ok(bm),
            "all_gates_unblocked": _gates_ok(bm),
            "final_state_machine_state": st.value if isinstance(st, CleanupState) else str(st),
        }

    # --- FI-01 .. FI-18 (R3.1.1 baseline with FI-15 reporting fixed) ---
    def fi01():
        env = make_v3_env(unmanaged_external_streams_possible=False)
        bm, sr, h = env["boundary_manager"], env["stream_registry"], env["harness"]
        sr.register_stream("s_err", object(), is_capturing_fn=lambda: (_ for _ in ()).throw(RuntimeError("stream_api_exc")))
        tok, _ = bm.acquire_authorization("cuda:0")
        r = safe_clear_cublas_workspaces_v3(boundary_manager=bm, token=tok, device_str="cuda:0", backend=env["backend"])
        return _pack(bm, h, ["reg_err_stream", "acquire", "clear_refused"], f"executed={r['executed']}", (not r["executed"]) and h.clear_api_call_count == 0 and _locks_ok(bm))

    results.append(_run("FI-01", "Stream 注册 API 异常", "stream capture probe raises RuntimeError", "refuse clear, clear_api_call_count==0", fi01))

    def fi02():
        env = make_v3_env(unmanaged_external_streams_possible=False)
        bm, sr, h = env["boundary_manager"], env["stream_registry"], env["harness"]
        sr.set_registry_available(False, "unknown_stream_registry")
        tok, auth = bm.acquire_authorization("cuda:0")
        return _pack(bm, h, ["stream_registry_unavailable", "acquire_refused"], f"granted={auth['granted']}", tok is None and h.clear_api_call_count == 0 and _locks_ok(bm))

    results.append(_run("FI-02", "Stream 注册表状态未知", "stream_registry.set_registry_available(False)", "refuse authorization, clear_api_call_count==0", fi02))

    def fi03():
        env = make_v3_env(unmanaged_external_streams_possible=True)
        bm, h = env["boundary_manager"], env["harness"]
        tok, auth = bm.acquire_authorization("cuda:0")
        return _pack(bm, h, ["external_streams_possible=True", "acquire_refused"], f"granted={auth['granted']}", tok is None and h.clear_api_call_count == 0 and _locks_ok(bm))

    results.append(_run("FI-03", "外部 Stream 可能存在", "unmanaged_external_streams_possible=True", "refuse authorization, clear_api_call_count==0", fi03))

    def fi04():
        env = make_v3_env(unmanaged_external_streams_possible=False)
        bm, h = env["boundary_manager"], env["harness"]
        tok, _ = bm.acquire_authorization("cuda:0")
        r = safe_clear_cublas_workspaces_v3(boundary_manager=bm, token=tok, device_str="cuda:0", backend=env["backend"], pre_critical_section_hook=lambda: bm.revoke_active_boundary("revoked_before"))
        return _pack(bm, h, ["acquire", "revoke_before_cs", "clear_refused"], f"status={r['status']}", (not r["executed"]) and h.clear_api_call_count == 0 and _locks_ok(bm))

    results.append(_run("FI-04", "token 在最终检查前撤销", "revoke_active_boundary before CS", "refuse clear, clear_api_call_count==0", fi04))

    def fi05():
        env = make_v3_env(unmanaged_external_streams_possible=False)
        bm, h = env["boundary_manager"], env["harness"]
        entered, done = threading.Event(), threading.Event()
        rev_res: List[bool] = []
        events: List[str] = []

        def _in():
            events.append("cs_enter")
            entered.set()
            done.wait(timeout=0.06)
            events.append("cs_exit")

        def _att():
            entered.wait(timeout=2.0)
            events.append("revoke_attempted")
            try:
                rev_res.append(bm.revoke_active_boundary("late_revoke", lock_timeout=0.02))
            except LockAcquisitionTimeoutError:
                rev_res.append(False)
            done.set()

        tok, _ = bm.acquire_authorization("cuda:0")
        t = threading.Thread(target=_att, name="fi05_att")
        t.start()
        r = safe_clear_cublas_workspaces_v3(boundary_manager=bm, token=tok, device_str="cuda:0", backend=env["backend"], inside_critical_section_hook=_in)
        assert_all_threads_exited([t], timeout=3.0)
        return _pack(bm, h, events, f"succeeded={r['succeeded']}, revoked_mid_cs={rev_res}", r["succeeded"] and h.clear_api_call_count == 1 and rev_res == [False] and _locks_ok(bm))

    results.append(_run("FI-05", "token 在最终检查后尝试撤销", "concurrent revoke during CS", "revoke blocked, atomic clear once (1/1)", fi05))

    def fi06():
        env = make_v3_env(unmanaged_external_streams_possible=False)
        bm, wr, h = env["boundary_manager"], env["worker_registry"], env["harness"]
        entered = threading.Event()
        events: List[str] = []

        def _in():
            events.append("cs_enter")
            entered.set()
            threading.Event().wait(0.03)
            events.append("cs_exit")

        def _sp():
            entered.wait(timeout=2.0)
            wid, _ = wr.start_managed_worker(lambda: None, name="fi06_w")
            events.append("worker_after_cs")
            wr.join_worker(wid, timeout=2.0)

        tok, _ = bm.acquire_authorization("cuda:0")
        t = threading.Thread(target=_sp, name="fi06_sp")
        t.start()
        r = safe_clear_cublas_workspaces_v3(boundary_manager=bm, token=tok, device_str="cuda:0", backend=env["backend"], inside_critical_section_hook=_in)
        assert_all_threads_exited([t], timeout=3.0)
        ok = r["succeeded"] and h.clear_api_call_count == 1 and events.index("worker_after_cs") > events.index("cs_exit") and _locks_ok(bm)
        return _pack(bm, h, events, f"serialized={ok}", ok)

    results.append(_run("FI-06", "清理临界区中启动新线程", "start_managed_worker concurrent with CS", "serialized after cs_exit, clear_api_call_count==1", fi06))

    def fi07():
        env = make_v3_env(unmanaged_external_streams_possible=False)
        bm, tx, h = env["boundary_manager"], env["tx_coordinator"], env["harness"]
        entered = threading.Event()
        events: List[str] = []

        def _in():
            events.append("cs_enter")
            entered.set()
            threading.Event().wait(0.03)
            events.append("cs_exit")

        def _tx():
            entered.wait(timeout=2.0)
            tid = tx.begin_transaction()
            events.append("tx_after_cs")
            tx.end_transaction(tid)

        tok, _ = bm.acquire_authorization("cuda:0")
        t = threading.Thread(target=_tx, name="fi07_tx")
        t.start()
        r = safe_clear_cublas_workspaces_v3(boundary_manager=bm, token=tok, device_str="cuda:0", backend=env["backend"], inside_critical_section_hook=_in)
        assert_all_threads_exited([t], timeout=3.0)
        ok = r["succeeded"] and h.clear_api_call_count == 1 and events.index("tx_after_cs") > events.index("cs_exit") and _locks_ok(bm)
        return _pack(bm, h, events, f"serialized={ok}", ok)

    results.append(_run("FI-07", "清理临界区中启动新事务", "begin_transaction concurrent with CS", "serialized after cs_exit, clear_api_call_count==1", fi07))

    def fi08():
        env = make_v3_env(unmanaged_external_streams_possible=False)
        bm, sr, h = env["boundary_manager"], env["stream_registry"], env["harness"]
        entered = threading.Event()
        events: List[str] = []

        def _in():
            events.append("cs_enter")
            entered.set()
            threading.Event().wait(0.03)
            events.append("cs_exit")

        def _sr():
            entered.wait(timeout=2.0)
            sr.register_stream("s_fi08", object(), is_capturing_fn=lambda: False)
            events.append("stream_after_cs")

        tok, _ = bm.acquire_authorization("cuda:0")
        t = threading.Thread(target=_sr, name="fi08_sr")
        t.start()
        r = safe_clear_cublas_workspaces_v3(boundary_manager=bm, token=tok, device_str="cuda:0", backend=env["backend"], inside_critical_section_hook=_in)
        assert_all_threads_exited([t], timeout=3.0)
        ok = r["succeeded"] and h.clear_api_call_count == 1 and events.index("stream_after_cs") > events.index("cs_exit") and _locks_ok(bm)
        return _pack(bm, h, events, f"serialized={ok}", ok)

    results.append(_run("FI-08", "清理临界区中注册新 Stream", "register_stream concurrent with CS", "serialized after cs_exit, clear_api_call_count==1", fi08))

    def fi09():
        env = make_v3_env(unmanaged_external_streams_possible=False)
        bm, wr, h = env["boundary_manager"], env["worker_registry"], env["harness"]
        wid, _ = wr.start_managed_worker(lambda: (_ for _ in ()).throw(RuntimeError("crash")), name="fi09_w")
        j = wr.join_worker(wid, timeout=3.0)
        tok, auth = bm.acquire_authorization("cuda:0")
        ok = j.exit_state == WorkerExitState.JOINED_WITH_EXCEPTION and tok is None and h.clear_api_call_count == 0 and _locks_ok(bm)
        return _pack(bm, h, ["worker_crash", "join", "acquire_refused"], f"exit_state={j.exit_state.value}", ok)

    results.append(_run("FI-09", "Worker 线程异常", "worker raises RuntimeError", "JOINED_WITH_EXCEPTION blocks clear, clear_api_call_count==0", fi09))

    def fi10():
        env = make_v3_env(unmanaged_external_streams_possible=False)
        bm, wr, h = env["boundary_manager"], env["worker_registry"], env["harness"]
        rel = threading.Event()
        wid, t = wr.start_managed_worker(lambda: rel.wait(timeout=3.0), name="fi10_w")
        try:
            j = wr.join_worker(wid, timeout=0.02)
            tok, _ = bm.acquire_authorization("cuda:0")
        finally:
            rel.set()
            assert_all_threads_exited([t], timeout=3.0)
        ok = j.exit_state == WorkerExitState.ALIVE and tok is None and h.clear_api_call_count == 0 and _locks_ok(bm)
        return _pack(bm, h, ["slow_worker", "join_timeout", "acquire_refused"], f"exit_state={j.exit_state.value}", ok)

    results.append(_run("FI-10", "Worker 线程 join 超时", "join_worker timeout=0.02s", "ALIVE blocks clear, clear_api_call_count==0", fi10))

    def fi11():
        env = make_v3_env(unmanaged_external_streams_possible=False)
        bm, wr, h = env["boundary_manager"], env["worker_registry"], env["harness"]
        wr.inject_inconsistent_state("corrupt_fi11")
        tok, auth = bm.acquire_authorization("cuda:0")
        return _pack(bm, h, ["corrupt_worker_registry", "acquire_refused"], f"granted={auth['granted']}", tok is None and h.clear_api_call_count == 0 and _locks_ok(bm))

    results.append(_run("FI-11", "Worker Registry 状态损坏", "inject_inconsistent_state", "refuse authorization, clear_api_call_count==0", fi11))

    def fi12():
        env = make_v3_env(unmanaged_external_streams_possible=False)
        bm, tx, h = env["boundary_manager"], env["tx_coordinator"], env["harness"]
        tx.inject_unknown_state(True, "tx_unknown")
        tok, auth = bm.acquire_authorization("cuda:0")
        return _pack(bm, h, ["tx_unknown", "acquire_refused"], f"granted={auth['granted']}", tok is None and h.clear_api_call_count == 0 and _locks_ok(bm))

    results.append(_run("FI-12", "Transaction Coordinator 状态未知", "tx.inject_unknown_state(True)", "refuse authorization, clear_api_call_count==0", fi12))

    def fi13():
        env = make_v3_env(unmanaged_external_streams_possible=False, lock_timeout_seconds=0.03)
        bm, h = env["boundary_manager"], env["harness"]
        held, rel = threading.Event(), threading.Event()

        def _hold():
            with bm._coord_lock.hold(timeout=2.0):
                held.set()
                rel.wait(timeout=2.0)

        t = threading.Thread(target=_hold, name="fi13_holder")
        t.start()
        held.wait(timeout=2.0)
        try:
            tok, auth = bm.acquire_authorization("cuda:0", lock_timeout=0.03)
        finally:
            rel.set()
            assert_all_threads_exited([t], timeout=3.0)
        ok = tok is None and (not auth["granted"]) and h.clear_api_call_count == 0 and _locks_ok(bm) and bm.state_machine.state == CleanupState.IDLE
        return _pack(bm, h, ["hold_coord_lock", "acquire_timeout_local_only", "release_lock"], f"reason={auth['reason']}", ok)

    results.append(_run("FI-13", "锁获取超时", "coord_lock held by another thread, timeout=0.03s", "local refusal without mutating shared SM, clear_api_call_count==0", fi13))

    def fi14():
        env = make_v3_env(unmanaged_external_streams_possible=False)
        bm, h = env["boundary_manager"], env["harness"]
        tok, _ = bm.acquire_authorization("cuda:0")
        r = safe_clear_cublas_workspaces_v3(boundary_manager=bm, token=tok, device_str="cuda:0", backend=env["backend"], pre_critical_section_hook=lambda: (_ for _ in ()).throw(RuntimeError("cb_exc")))
        ok = (not r["executed"]) and h.clear_api_call_count == 0 and _locks_ok(bm) and _gates_ok(bm) and bm.state_machine.state == CleanupState.IDLE
        return _pack(bm, h, ["acquire", "pre_hook_raises", "revoked_to_idle"], f"status={r['status']}", ok)

    results.append(_run("FI-14", "回调抛出异常", "pre_critical_section_hook raises RuntimeError", "abort cleanly & release boundary, clear_api_call_count==0", fi14))

    # FI-15 (Section 6 FIXED REPORTING: API called == 1, API succeeded == 0, clear succeeded == False, final state == IDLE)
    def fi15():
        env = make_v3_env(unmanaged_external_streams_possible=False)
        bm, h = env["boundary_manager"], env["harness"]
        h.api_exception = RuntimeError("cublas_internal_error")
        tok, _ = bm.acquire_authorization("cuda:0")
        r = safe_clear_cublas_workspaces_v3(boundary_manager=bm, token=tok, device_str="cuda:0", backend=env["backend"])
        ok = (
            r["clear_api_invoked"] is True
            and r["succeeded"] is False
            and h.clear_api_call_count == 1
            and h.clear_api_succeeded_count == 0
            and bm.state_machine.state == CleanupState.IDLE
            and _locks_ok(bm)
            and _gates_ok(bm)
        )
        return _pack(
            bm,
            h,
            ["acquire", "enter_cs", "clear_api_invoked_and_raised", "aborted_and_reset_to_idle"],
            f"api_invoked={r['clear_api_invoked']}, api_succeeded={r['succeeded']}, call_count={h.clear_api_call_count}",
            ok,
        )

    results.append(_run("FI-15", "清理 API 抛出异常（含口径修正）", "clear_fn raises RuntimeError", "api_call_count==1, api_succeeded==False, final_state==IDLE, locks_released==True", fi15))

    def fi16():
        env = make_v3_env(unmanaged_external_streams_possible=False)
        bm, h = env["boundary_manager"], env["harness"]
        held, rel = threading.Event(), threading.Event()
        second: List[Dict[str, Any]] = []

        def _r1():
            tok1, _ = bm.acquire_authorization("cuda:0")
            held.set()
            rel.wait(timeout=2.0)
            safe_clear_cublas_workspaces_v3(boundary_manager=bm, token=tok1, device_str="cuda:0", backend=env["backend"])

        def _r2():
            held.wait(timeout=2.0)
            tok2, auth2 = bm.acquire_authorization("cuda:0")
            second.append({"none": tok2 is None, "granted": auth2["granted"]})
            rel.set()

        t1, t2 = threading.Thread(target=_r1, name="fi16_1"), threading.Thread(target=_r2, name="fi16_2")
        t1.start()
        t2.start()
        assert_all_threads_exited([t1, t2], timeout=5.0)
        ok = second[0]["none"] and (not second[0]["granted"]) and h.clear_api_call_count == 1 and _locks_ok(bm)
        return _pack(bm, h, ["req1_auth", "req2_refused", "req1_clear_once"], f"second={second[0]}", ok)

    results.append(_run("FI-16", "两个清理请求同时执行", "req2 acquires while req1 holds boundary", "req2 refused, clear_api_call_count==1", fi16))

    def fi17():
        env = make_v3_env(unmanaged_external_streams_possible=False)
        bm, h = env["boundary_manager"], env["harness"]
        tok, _ = bm.acquire_authorization("cuda:0")
        r1 = safe_clear_cublas_workspaces_v3(boundary_manager=bm, token=tok, device_str="cuda:0", backend=env["backend"])
        r2 = safe_clear_cublas_workspaces_v3(boundary_manager=bm, token=tok, device_str="cuda:0", backend=env["backend"])
        ok = r1["succeeded"] and (not r2["executed"]) and h.clear_api_call_count == 1 and _locks_ok(bm)
        return _pack(bm, h, ["clear_1_ok", "replay_token_refused"], f"r1={r1['succeeded']}, r2_exec={r2['executed']}", ok)

    results.append(_run("FI-17", "清理授权重复使用", "replay consumed token", "replay refused, clear_api_call_count==1", fi17))

    def fi18():
        env = make_v3_env(unmanaged_external_streams_possible=False)
        bm, h = env["boundary_manager"], env["harness"]
        tok, _ = bm.acquire_authorization("cuda:0")
        inner: List[Dict[str, Any]] = []
        outer = safe_clear_cublas_workspaces_v3(
            boundary_manager=bm,
            token=tok,
            device_str="cuda:0",
            backend=env["backend"],
            inside_critical_section_hook=lambda: inner.append(safe_clear_cublas_workspaces_v3(boundary_manager=bm, token=tok, device_str="cuda:0", backend=env["backend"])),
        )
        ok = outer["succeeded"] and (not inner[0]["executed"]) and h.clear_api_call_count == 1 and _locks_ok(bm) and _gates_ok(bm)
        return _pack(bm, h, ["enter_cs", "reentrant_refused_preserving_outer", "outer_succeeded"], f"inner={inner[0]['status']}", ok)

    results.append(_run("FI-18", "清理过程中尝试重入", "reentrant safe_clear inside CS", "inner refused without corrupting outer, clear_api_call_count==1", fi18))

    # --- FI-19 .. FI-27 (9 NEW Section 5.E state-machine fault-injection scenarios) ---
    def fi19():
        env = make_v3_env(unmanaged_external_streams_possible=False)
        bm, h = env["boundary_manager"], env["harness"]
        tok, _ = bm.acquire_authorization("cuda:0")
        with bm._coord_lock.hold(timeout=2.0):
            bm.state_machine.abort("pre_transition_corruption")
        r = safe_clear_cublas_workspaces_v3(boundary_manager=bm, token=tok, device_str="cuda:0", backend=env["backend"])
        ok = (not r["executed"]) and h.clear_api_call_count == 0 and _locks_ok(bm) and _gates_ok(bm)
        return _pack(bm, h, ["acquire", "corrupt_state_before_transition", "refused"], f"status={r['status']}", ok)

    results.append(_run("FI-19", "状态机迁移前状态被破坏", "abort state while VALIDATING before CS", "REFUSED_INVALID_STATE_TRANSITION, clear_api_call_count==0", fi19))

    def fi20():
        env = make_v3_env(unmanaged_external_streams_possible=False)
        bm, h = env["boundary_manager"], env["harness"]
        tok, _ = bm.acquire_authorization("cuda:0")
        bm.transition_state_or_raise = lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("sm_transition_exc"))  # type: ignore[method-assign]
        r = safe_clear_cublas_workspaces_v3(boundary_manager=bm, token=tok, device_str="cuda:0", backend=env["backend"])
        ok = (not r["executed"]) and h.clear_api_call_count == 0 and _locks_ok(bm) and _gates_ok(bm)
        return _pack(bm, h, ["acquire", "transition_raises", "aborted_and_released"], f"status={r['status']}", ok)

    results.append(_run("FI-20", "状态机迁移时抛出异常", "transition_state_or_raise raises RuntimeError", "refused cleanly, clear_api_call_count==0", fi20))

    def fi21():
        env = make_v3_env(unmanaged_external_streams_possible=False)
        bm, h = env["boundary_manager"], env["harness"]
        tok, _ = bm.acquire_authorization("cuda:0")
        bm.transition_state_or_raise = lambda *a, **kw: CleanupState.ABORTED  # type: ignore[method-assign]
        r = safe_clear_cublas_workspaces_v3(boundary_manager=bm, token=tok, device_str="cuda:0", backend=env["backend"])
        ok = (not r["executed"]) and h.clear_api_call_count == 0 and _locks_ok(bm) and _gates_ok(bm)
        return _pack(bm, h, ["acquire", "transition_returns_bogus_ABORTED", "blocked_before_clear_fn"], f"status={r['status']}", ok)

    results.append(_run("FI-21", "状态机迁移成功但返回值异常", "transition_state_or_raise returns ABORTED", "blocked before clear_fn, clear_api_call_count==0", fi21))

    def fi22():
        env = make_v3_env(unmanaged_external_streams_possible=False)
        bm, h = env["boundary_manager"], env["harness"]
        tok, _ = bm.acquire_authorization("cuda:0")
        a_in, att_done = threading.Event(), threading.Event()
        caught: List[str] = []

        def _in():
            a_in.set()
            att_done.wait(timeout=3.0)

        def _att():
            a_in.wait(timeout=3.0)
            try:
                bm.state_machine.abort("external_thread_attack")
            except StateMachineOwnershipError as exc:
                caught.append(type(exc).__name__)
            att_done.set()

        t = threading.Thread(target=_att, name="fi22_att")
        t.start()
        r = safe_clear_cublas_workspaces_v3(boundary_manager=bm, token=tok, device_str="cuda:0", backend=env["backend"], inside_critical_section_hook=_in)
        assert_all_threads_exited([t], timeout=3.0)
        ok = caught == ["StateMachineOwnershipError"] and r["succeeded"] and h.clear_api_call_count == 1 and _locks_ok(bm)
        return _pack(bm, h, ["A_in_cs", "B_direct_sm_abort_rejected_OwnershipError", "A_completes"], f"caught={caught}", ok)

    results.append(_run("FI-22", "状态机在清理临界区中被其他线程尝试修改", "Thread B calls state_machine.abort() directly", "StateMachineOwnershipError raised; A completes cleanly (1/1)", fi22))

    def fi23():
        env = make_v3_env(unmanaged_external_streams_possible=False)
        bm, h = env["boundary_manager"], env["harness"]
        tok, _ = bm.acquire_authorization("cuda:0")
        a_in, b_done = threading.Event(), threading.Event()
        b_err: List[str] = []
        a_state_after: List[str] = []

        def _in():
            a_in.set()
            b_done.wait(timeout=3.0)
            a_state_after.append(bm.state_machine.state.value)

        def _b():
            a_in.wait(timeout=3.0)
            r_b = safe_clear_cublas_workspaces_v3(boundary_manager=bm, token=tok, device_str="cuda:0", backend=env["backend"], lock_timeout=0.02)
            b_err.append(r_b["status"])
            try:
                bm.state_machine.reset_to_idle("unauthorized_recovery_after_timeout")
            except StateMachineOwnershipError as exc:
                b_err.append(type(exc).__name__)
            b_done.set()

        t = threading.Thread(target=_b, name="fi23_b")
        t.start()
        r_a = safe_clear_cublas_workspaces_v3(boundary_manager=bm, token=tok, device_str="cuda:0", backend=env["backend"], inside_critical_section_hook=_in)
        assert_all_threads_exited([t], timeout=3.0)
        ok = b_err == ["REFUSED_LOCK_TIMEOUT", "StateMachineOwnershipError"] and a_state_after == ["CRITICAL_SECTION"] and r_a["succeeded"] and h.clear_api_call_count == 1 and _locks_ok(bm)
        return _pack(bm, h, ["A_in_cs", "B_timeout", "B_reset_rejected", "A_completes"], f"b_err={b_err}, a_state={a_state_after}", ok)

    results.append(_run("FI-23", "锁超时后试图恢复共享状态", "Thread B times out then tries reset_to_idle()", "REFUSED_LOCK_TIMEOUT + StateMachineOwnershipError; A unaffected", fi23))

    def fi24():
        env = make_v3_env(unmanaged_external_streams_possible=False)
        bm, h = env["boundary_manager"], env["harness"]
        tok, _ = bm.acquire_authorization("cuda:0")
        r = safe_clear_cublas_workspaces_v3(
            boundary_manager=bm,
            token=tok,
            device_str="cuda:0",
            backend=env["backend"],
            inside_critical_section_hook=lambda: bm.state_machine.inject_state_for_test("UNKNOWN_INJECTED", mark_corrupted=True),
        )
        ok = (not r["executed"]) and h.clear_api_call_count == 0 and bm.state_machine.state == CleanupState.ABORTED and bm.state_machine.is_corrupted and _locks_ok(bm) and _gates_ok(bm)
        return _pack(bm, h, ["enter_cs", "inject_UNKNOWN", "clear_blocked_stays_ABORTED"], f"status={r['status']}, final={bm.state_machine.state}", ok)

    results.append(_run("FI-24", "清理过程中状态机状态被注入 UNKNOWN", "inject_state_for_test('UNKNOWN_INJECTED') inside CS", "clear_api_call_count==0, corrupted state stays ABORTED (fail-closed)", fi24))

    def fi25():
        env = make_v3_env(unmanaged_external_streams_possible=False)
        bm, h = env["boundary_manager"], env["harness"]
        tok, _ = bm.acquire_authorization("cuda:0")
        r = safe_clear_cublas_workspaces_v3(
            boundary_manager=bm,
            token=tok,
            device_str="cuda:0",
            backend=env["backend"],
            inside_critical_section_hook=lambda: bm.abort_active_state("already_aborted_before_clear"),
        )
        ok = (not r["executed"]) and h.clear_api_call_count == 0 and bm.state_machine.state == CleanupState.IDLE and _locks_ok(bm) and _gates_ok(bm)
        return _pack(bm, h, ["enter_cs", "aborted_before_clear", "blocked_before_clear_fn"], f"status={r['status']}", ok)

    results.append(_run("FI-25", "清理 API 前检查发现状态已经 ABORTED", "abort_active_state() right before CLEARING transition", "REFUSED_INVALID_STATE_TRANSITION, clear_api_call_count==0", fi25))

    def fi26():
        env = make_v3_env(unmanaged_external_streams_possible=False)
        bm, h = env["boundary_manager"], env["harness"]
        h.api_exception = RuntimeError("fail_first_to_trigger_recovery")
        tok1, _ = bm.acquire_authorization("cuda:0")
        in_cs = threading.Event()
        req2_res: List[Dict[str, Any]] = []

        def _on_enter():
            in_cs.set()
            threading.Event().wait(0.03)

        h.on_clear_enter = _on_enter

        def _req2():
            in_cs.wait(timeout=2.0)
            # Blocks until req1 finishes recovery & releases _coord_lock, then acquires cleanly
            tok2, auth2 = bm.acquire_authorization("cuda:0", lock_timeout=2.0)
            if tok2 is not None:
                h.api_exception = None
                h.on_clear_enter = None
                r2 = safe_clear_cublas_workspaces_v3(boundary_manager=bm, token=tok2, device_str="cuda:0", backend=env["backend"])
                req2_res.append(r2)
            else:
                req2_res.append({"succeeded": False, "auth": auth2})

        t2 = threading.Thread(target=_req2, name="fi26_req2")
        t2.start()
        r1 = safe_clear_cublas_workspaces_v3(boundary_manager=bm, token=tok1, device_str="cuda:0", backend=env["backend"])
        assert_all_threads_exited([t2], timeout=5.0)
        ok = (not r1["succeeded"]) and req2_res[0]["succeeded"] and h.clear_api_call_count == 2 and h.clear_api_succeeded_count == 1 and h.max_observed_clear_concurrency == 1 and _locks_ok(bm) and _gates_ok(bm)
        return _pack(bm, h, ["req1_api_fail_recovery", "req2_waits_for_recovery", "req2_succeeds"], f"r1={r1['succeeded']}, r2={req2_res[0]['succeeded']}", ok)

    results.append(_run("FI-26", "状态机恢复过程中发生第二个清理请求", "req2 calls acquire_authorization while req1 fails & recovers", "req2 serialized cleanly after recovery; max_concurrency==1", fi26))

    def fi27():
        env = make_v3_env(unmanaged_external_streams_possible=False)
        bm, h = env["boundary_manager"], env["harness"]
        tok, _ = bm.acquire_authorization("cuda:0")
        h.sync_exception = RuntimeError("sync_fail")
        r = safe_clear_cublas_workspaces_v3(
            boundary_manager=bm,
            token=tok,
            device_str="cuda:0",
            backend=env["backend"],
            pre_critical_section_hook=lambda: (_ for _ in ()).throw(RuntimeError("double_exc_pre_hook")),
        )
        ok = (not r["executed"]) and h.clear_api_call_count == 0 and bm.state_machine.state == CleanupState.IDLE and _locks_ok(bm) and _gates_ok(bm)
        return _pack(bm, h, ["acquire", "pre_hook_and_sync_faults", "single_clean_release"], f"status={r['status']}", ok)

    results.append(_run("FI-27", "多个异常同时发生时不错误释放锁或 admission gate", "pre_hook exception + sync_exception configured simultaneously", "clean single release, no double-release, clear_api_call_count==0", fi27))

    return results


def main() -> int:
    results = run_all_27_fault_injections()
    passed = sum(1 for r in results if r["passed"])
    failed = len(results) - passed
    for r in results:
        st = "PASS" if r["passed"] else "FAIL"
        print(
            f"[{st}] {r['scenario_id']} ({r['title']}): "
            f"api_calls={r['clear_api_call_count']}, api_ok={r['clear_api_succeeded_count']}, "
            f"threads_exited={r['all_threads_exited']}, locks_released={r['all_locks_released']}, "
            f"gates_unblocked={r['all_gates_unblocked']}, final_sm={r['final_state_machine_state']} | "
            f"events={r['event_order']} | actual={r['actual_result']}"
        )
    print("SUMMARY_JSON_START")
    print(json.dumps({"total": len(results), "passed": passed, "failed": failed, "scenarios": results}, ensure_ascii=False, indent=2))
    print("SUMMARY_JSON_END")
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
