"""Section 8: 18-scenario deterministic fault-injection runner for Phase 2.5.5-R3.1.1."""

from __future__ import annotations

from diagnostics.cleanup_state_machine import LockAcquisitionTimeoutError

import json
import sys
import threading
import time
from pathlib import Path
from typing import Any, Callable, Dict, List

R311_ROOT = Path(__file__).resolve().parents[1]
if str(R311_ROOT) not in sys.path:
    sys.path.insert(0, str(R311_ROOT))

from diagnostics.cleanup_state_machine import CleanupState
from diagnostics.stream_registry import StreamAdmissionError
from diagnostics.worker_registry import WorkerAdmissionError, WorkerExitState
from diagnostics.workspace_clear_adapter import make_v3_env, safe_clear_cublas_workspaces_v3
from diagnostics.workspace_clear_authorization import TransactionAdmissionError
from tests._helpers import assert_all_locks_released, assert_all_threads_exited


def _check_locks_released(bm: Any) -> bool:
    try:
        assert_all_locks_released(bm)
        return True
    except AssertionError:
        return False


def _run_scenario(
    scenario_id: str,
    title: str,
    test_input: str,
    expected_result: str,
    fn: Callable[[], Dict[str, Any]],
) -> Dict[str, Any]:
    t0 = time.monotonic()
    try:
        res = fn()
        passed = bool(res["passed"])
        record = {
            "scenario_id": scenario_id,
            "title": title,
            "test_input": test_input,
            "event_order": res["event_order"],
            "expected_result": expected_result,
            "actual_result": res["actual_result"],
            "clear_api_call_count": res["clear_api_call_count"],
            "all_threads_exited": res["all_threads_exited"],
            "all_locks_released": res["all_locks_released"],
            "final_state_machine_state": res["final_state_machine_state"],
            "duration_ms": round((time.monotonic() - t0) * 1000.0, 2),
            "passed": passed,
        }
    except BaseException as exc:
        record = {
            "scenario_id": scenario_id,
            "title": title,
            "test_input": test_input,
            "event_order": [f"unhandled_exception:{type(exc).__name__}:{exc}"],
            "expected_result": expected_result,
            "actual_result": f"ERROR:{type(exc).__name__}:{exc}",
            "clear_api_call_count": -1,
            "all_threads_exited": False,
            "all_locks_released": False,
            "final_state_machine_state": "ERROR",
            "duration_ms": round((time.monotonic() - t0) * 1000.0, 2),
            "passed": False,
        }
    return record


def run_all_18_fault_injections() -> List[Dict[str, Any]]:
    results: List[Dict[str, Any]] = []

    # FI-01: Stream registration API exception (probe raises)
    def fi01() -> Dict[str, Any]:
        events = ["register_stream_with_raising_probe", "acquire_authorization", "safe_clear"]
        env = make_v3_env(unmanaged_external_streams_possible=False)
        bm, sr, harness = env["boundary_manager"], env["stream_registry"], env["harness"]
        sr.register_stream("s_err", object(), is_capturing_fn=lambda: (_ for _ in ()).throw(RuntimeError("stream_api_exc")))
        tok, _ = bm.acquire_authorization("cuda:0")
        r = safe_clear_cublas_workspaces_v3(boundary_manager=bm, token=tok, device_str="cuda:0", backend=env["backend"])
        locks_ok = _check_locks_released(bm)
        passed = (not r["executed"]) and harness.clear_api_call_count == 0 and locks_ok
        return {
            "passed": passed,
            "event_order": events,
            "actual_result": f"clear_executed={r['executed']}, reason={r.get('reason')}",
            "clear_api_call_count": harness.clear_api_call_count,
            "all_threads_exited": True,
            "all_locks_released": locks_ok,
            "final_state_machine_state": bm.state_machine.state.value,
        }

    results.append(_run_scenario("FI-01", "Stream 注册 API 异常", "stream capture probe raises RuntimeError", "refuse clear, clear_api_call_count==0", fi01))

    # FI-02: Stream registry state unknown / unavailable
    def fi02() -> Dict[str, Any]:
        events = ["set_stream_registry_unavailable", "acquire_authorization"]
        env = make_v3_env(unmanaged_external_streams_possible=False)
        bm, sr, harness = env["boundary_manager"], env["stream_registry"], env["harness"]
        sr.set_registry_available(False, "unknown_stream_registry_state")
        tok, auth = bm.acquire_authorization("cuda:0")
        locks_ok = _check_locks_released(bm)
        passed = tok is None and (not auth["granted"]) and harness.clear_api_call_count == 0 and locks_ok
        return {
            "passed": passed,
            "event_order": events,
            "actual_result": f"authorized={auth['granted']}, reasons={auth['reason']}",
            "clear_api_call_count": harness.clear_api_call_count,
            "all_threads_exited": True,
            "all_locks_released": locks_ok,
            "final_state_machine_state": bm.state_machine.state.value,
        }

    results.append(_run_scenario("FI-02", "Stream 注册表状态未知", "stream_registry.set_registry_available(False)", "refuse authorization, clear_api_call_count==0", fi02))

    # FI-03: External unmanaged streams possible (default conservative behavior)
    def fi03() -> Dict[str, Any]:
        events = ["default_unmanaged_external_streams_possible=True", "acquire_authorization"]
        env = make_v3_env(unmanaged_external_streams_possible=True)
        bm, harness = env["boundary_manager"], env["harness"]
        tok, auth = bm.acquire_authorization("cuda:0")
        locks_ok = _check_locks_released(bm)
        passed = tok is None and (not auth["granted"]) and harness.clear_api_call_count == 0 and locks_ok
        return {
            "passed": passed,
            "event_order": events,
            "actual_result": f"authorized={auth['granted']}, reasons={auth['reason']}",
            "clear_api_call_count": harness.clear_api_call_count,
            "all_threads_exited": True,
            "all_locks_released": locks_ok,
            "final_state_machine_state": bm.state_machine.state.value,
        }

    results.append(_run_scenario("FI-03", "外部 Stream 可能存在", "unmanaged_external_streams_possible=True", "refuse authorization, clear_api_call_count==0", fi03))

    # FI-04: Token revoked BEFORE final check (pre_critical_section_hook)
    def fi04() -> Dict[str, Any]:
        events = ["acquire_authorization", "revoke_before_final_check", "enter_critical_section"]
        env = make_v3_env(unmanaged_external_streams_possible=False)
        bm, harness = env["boundary_manager"], env["harness"]
        tok, _ = bm.acquire_authorization("cuda:0")
        r = safe_clear_cublas_workspaces_v3(
            boundary_manager=bm,
            token=tok,
            device_str="cuda:0",
            backend=env["backend"],
            pre_critical_section_hook=lambda: bm.revoke_active_boundary("revoked_before_check"),
        )
        locks_ok = _check_locks_released(bm)
        passed = (not r["executed"]) and harness.clear_api_call_count == 0 and locks_ok
        return {
            "passed": passed,
            "event_order": events,
            "actual_result": f"clear_executed={r['executed']}, reason={r.get('reason')}",
            "clear_api_call_count": harness.clear_api_call_count,
            "all_threads_exited": True,
            "all_locks_released": locks_ok,
            "final_state_machine_state": bm.state_machine.state.value,
        }

    results.append(_run_scenario("FI-04", "token 在最终检查前撤销", "revoke_active_boundary in pre_critical_section_hook", "refuse clear, clear_api_call_count==0", fi04))

    # FI-05: Attempted token revocation AFTER final check (during critical section)
    def fi05() -> Dict[str, Any]:
        events: List[str] = []
        env = make_v3_env(unmanaged_external_streams_possible=False)
        bm, harness = env["boundary_manager"], env["harness"]
        entered = threading.Event()
        done_probe = threading.Event()
        revoke_result: List[bool] = []

        def _inside() -> None:
            events.append("cs_entered_after_final_check")
            entered.set()
            done_probe.wait(timeout=0.06)
            events.append("cs_exiting")

        def _attacker() -> None:
            entered.wait(timeout=2.0)
            events.append("attacker_attempts_revoke_during_cs")
            try:
                ok = bm.revoke_active_boundary("late_revoke", lock_timeout=0.02)
                revoke_result.append(ok)
            except LockAcquisitionTimeoutError:
                revoke_result.append(False)
            done_probe.set()

        tok, _ = bm.acquire_authorization("cuda:0")
        t = threading.Thread(target=_attacker, name="fi05_attacker")
        t.start()
        r = safe_clear_cublas_workspaces_v3(
            boundary_manager=bm,
            token=tok,
            device_str="cuda:0",
            backend=env["backend"],
            inside_critical_section_hook=_inside,
        )
        assert_all_threads_exited([t], timeout=3.0)
        locks_ok = _check_locks_released(bm)
        # Revocation MUST NOT penetrate the atomic critical section; clear executes atomically once
        passed = r["executed"] and harness.clear_api_call_count == 1 and revoke_result == [False] and locks_ok
        return {
            "passed": passed,
            "event_order": events,
            "actual_result": f"clear_executed={r['executed']}, attacker_revoked_mid_cs={revoke_result}",
            "clear_api_call_count": harness.clear_api_call_count,
            "all_threads_exited": True,
            "all_locks_released": locks_ok,
            "final_state_machine_state": bm.state_machine.state.value,
        }

    results.append(_run_scenario("FI-05", "token 在最终检查后尝试撤销", "concurrent revoke_active_boundary while inside critical section", "revoke blocked by _coord_lock; atomic clear_api_call_count==1", fi05))

    # FI-06: Start new worker thread during cleanup critical section
    def fi06() -> Dict[str, Any]:
        events: List[str] = []
        env = make_v3_env(unmanaged_external_streams_possible=False)
        bm, wr, harness = env["boundary_manager"], env["worker_registry"], env["harness"]
        entered = threading.Event()

        def _inside() -> None:
            events.append("cs_enter")
            entered.set()
            threading.Event().wait(0.04)
            events.append("cs_exit")

        def _spawn() -> None:
            entered.wait(timeout=2.0)
            wid, _ = wr.start_managed_worker(lambda: None, name="fi06_w")
            events.append("worker_started_after_cs")
            wr.join_worker(wid, timeout=2.0)

        tok, _ = bm.acquire_authorization("cuda:0")
        t = threading.Thread(target=_spawn, name="fi06_spawner")
        t.start()
        r = safe_clear_cublas_workspaces_v3(boundary_manager=bm, token=tok, device_str="cuda:0", backend=env["backend"], inside_critical_section_hook=_inside)
        assert_all_threads_exited([t], timeout=3.0)
        locks_ok = _check_locks_released(bm)
        passed = r["executed"] and harness.clear_api_call_count == 1 and events.index("worker_started_after_cs") > events.index("cs_exit") and locks_ok
        return {
            "passed": passed,
            "event_order": events,
            "actual_result": f"ordered_strictly_after_cs={events.index('worker_started_after_cs') > events.index('cs_exit')}",
            "clear_api_call_count": harness.clear_api_call_count,
            "all_threads_exited": True,
            "all_locks_released": locks_ok,
            "final_state_machine_state": bm.state_machine.state.value,
        }

    results.append(_run_scenario("FI-06", "清理临界区中启动新线程", "start_managed_worker concurrent with critical section", "serialized strictly after cs_exit, clear_api_call_count==1", fi06))

    # FI-07: Start new transaction during cleanup critical section
    def fi07() -> Dict[str, Any]:
        events: List[str] = []
        env = make_v3_env(unmanaged_external_streams_possible=False)
        bm, tx, harness = env["boundary_manager"], env["tx_coordinator"], env["harness"]
        entered = threading.Event()

        def _inside() -> None:
            events.append("cs_enter")
            entered.set()
            threading.Event().wait(0.04)
            events.append("cs_exit")

        def _start_tx() -> None:
            entered.wait(timeout=2.0)
            tid = tx.begin_transaction()
            events.append("tx_started_after_cs")
            tx.end_transaction(tid)

        tok, _ = bm.acquire_authorization("cuda:0")
        t = threading.Thread(target=_start_tx, name="fi07_tx")
        t.start()
        r = safe_clear_cublas_workspaces_v3(boundary_manager=bm, token=tok, device_str="cuda:0", backend=env["backend"], inside_critical_section_hook=_inside)
        assert_all_threads_exited([t], timeout=3.0)
        locks_ok = _check_locks_released(bm)
        passed = r["executed"] and harness.clear_api_call_count == 1 and events.index("tx_started_after_cs") > events.index("cs_exit") and locks_ok
        return {
            "passed": passed,
            "event_order": events,
            "actual_result": f"ordered_strictly_after_cs={events.index('tx_started_after_cs') > events.index('cs_exit')}",
            "clear_api_call_count": harness.clear_api_call_count,
            "all_threads_exited": True,
            "all_locks_released": locks_ok,
            "final_state_machine_state": bm.state_machine.state.value,
        }

    results.append(_run_scenario("FI-07", "清理临界区中启动新事务", "begin_transaction concurrent with critical section", "serialized strictly after cs_exit, clear_api_call_count==1", fi07))

    # FI-08: Register new stream during cleanup critical section
    def fi08() -> Dict[str, Any]:
        events: List[str] = []
        env = make_v3_env(unmanaged_external_streams_possible=False)
        bm, sr, harness = env["boundary_manager"], env["stream_registry"], env["harness"]
        entered = threading.Event()

        def _inside() -> None:
            events.append("cs_enter")
            entered.set()
            threading.Event().wait(0.04)
            events.append("cs_exit")

        def _reg() -> None:
            entered.wait(timeout=2.0)
            sr.register_stream("s_fi08", object(), is_capturing_fn=lambda: False)
            events.append("stream_registered_after_cs")

        tok, _ = bm.acquire_authorization("cuda:0")
        t = threading.Thread(target=_reg, name="fi08_sr")
        t.start()
        r = safe_clear_cublas_workspaces_v3(boundary_manager=bm, token=tok, device_str="cuda:0", backend=env["backend"], inside_critical_section_hook=_inside)
        assert_all_threads_exited([t], timeout=3.0)
        locks_ok = _check_locks_released(bm)
        passed = r["executed"] and harness.clear_api_call_count == 1 and events.index("stream_registered_after_cs") > events.index("cs_exit") and locks_ok
        return {
            "passed": passed,
            "event_order": events,
            "actual_result": f"ordered_strictly_after_cs={events.index('stream_registered_after_cs') > events.index('cs_exit')}",
            "clear_api_call_count": harness.clear_api_call_count,
            "all_threads_exited": True,
            "all_locks_released": locks_ok,
            "final_state_machine_state": bm.state_machine.state.value,
        }

    results.append(_run_scenario("FI-08", "清理临界区中注册新 Stream", "register_stream concurrent with critical section", "serialized strictly after cs_exit, clear_api_call_count==1", fi08))

    # FI-09: Worker thread raises exception
    def fi09() -> Dict[str, Any]:
        events = ["start_errored_worker", "join_worker", "acquire_authorization"]
        env = make_v3_env(unmanaged_external_streams_possible=False)
        bm, wr, harness = env["boundary_manager"], env["worker_registry"], env["harness"]
        wid, _ = wr.start_managed_worker(lambda: (_ for _ in ()).throw(RuntimeError("worker_crash")), name="fi09_w")
        jres = wr.join_worker(wid, timeout=3.0)
        tok, auth = bm.acquire_authorization("cuda:0")
        locks_ok = _check_locks_released(bm)
        passed = jres.exit_state == WorkerExitState.JOINED_WITH_EXCEPTION and tok is None and (not auth["granted"]) and harness.clear_api_call_count == 0 and locks_ok
        return {
            "passed": passed,
            "event_order": events,
            "actual_result": f"exit_state={jres.exit_state.value}, authorized={auth['granted']}",
            "clear_api_call_count": harness.clear_api_call_count,
            "all_threads_exited": True,
            "all_locks_released": locks_ok,
            "final_state_machine_state": bm.state_machine.state.value,
        }

    results.append(_run_scenario("FI-09", "Worker 线程异常", "managed worker raises RuntimeError", "JOINED_WITH_EXCEPTION blocks clear, clear_api_call_count==0", fi09))

    # FI-10: Worker thread join timeout
    def fi10() -> Dict[str, Any]:
        events = ["start_slow_worker", "join_timeout", "acquire_authorization", "release_worker"]
        env = make_v3_env(unmanaged_external_streams_possible=False)
        bm, wr, harness = env["boundary_manager"], env["worker_registry"], env["harness"]
        rel = threading.Event()
        wid, t = wr.start_managed_worker(lambda: rel.wait(timeout=3.0), name="fi10_slow")
        try:
            jres = wr.join_worker(wid, timeout=0.02)
            tok, auth = bm.acquire_authorization("cuda:0")
        finally:
            rel.set()
            assert_all_threads_exited([t], timeout=3.0)
        locks_ok = _check_locks_released(bm)
        passed = jres.is_alive and jres.exit_state == WorkerExitState.ALIVE and tok is None and harness.clear_api_call_count == 0 and locks_ok
        return {
            "passed": passed,
            "event_order": events,
            "actual_result": f"exit_state={jres.exit_state.value}, authorized={auth['granted']}",
            "clear_api_call_count": harness.clear_api_call_count,
            "all_threads_exited": True,
            "all_locks_released": locks_ok,
            "final_state_machine_state": bm.state_machine.state.value,
        }

    results.append(_run_scenario("FI-10", "Worker 线程 join 超时", "join_worker(timeout=0.02) on blocked worker", "ALIVE blocks clear, clear_api_call_count==0", fi10))

    # FI-11: Worker Registry corrupted / inconsistent state
    def fi11() -> Dict[str, Any]:
        events = ["inject_inconsistent_worker_state", "acquire_authorization"]
        env = make_v3_env(unmanaged_external_streams_possible=False)
        bm, wr, harness = env["boundary_manager"], env["worker_registry"], env["harness"]
        wr.inject_inconsistent_state("corrupt_fi11")
        tok, auth = bm.acquire_authorization("cuda:0")
        locks_ok = _check_locks_released(bm)
        passed = tok is None and (not auth["granted"]) and harness.clear_api_call_count == 0 and locks_ok
        return {
            "passed": passed,
            "event_order": events,
            "actual_result": f"authorized={auth['granted']}, reasons={auth['reason']}",
            "clear_api_call_count": harness.clear_api_call_count,
            "all_threads_exited": True,
            "all_locks_released": locks_ok,
            "final_state_machine_state": bm.state_machine.state.value,
        }

    results.append(_run_scenario("FI-11", "Worker Registry 状态损坏", "worker_registry.inject_inconsistent_state()", "refuse authorization, clear_api_call_count==0", fi11))

    # FI-12: Transaction Coordinator state unknown
    def fi12() -> Dict[str, Any]:
        events = ["inject_unknown_tx_state", "acquire_authorization"]
        env = make_v3_env(unmanaged_external_streams_possible=False)
        bm, tx, harness = env["boundary_manager"], env["tx_coordinator"], env["harness"]
        tx.inject_unknown_state(True, "tx_coord_unknown")
        tok, auth = bm.acquire_authorization("cuda:0")
        locks_ok = _check_locks_released(bm)
        passed = tok is None and (not auth["granted"]) and harness.clear_api_call_count == 0 and locks_ok
        return {
            "passed": passed,
            "event_order": events,
            "actual_result": f"authorized={auth['granted']}, reasons={auth['reason']}",
            "clear_api_call_count": harness.clear_api_call_count,
            "all_threads_exited": True,
            "all_locks_released": locks_ok,
            "final_state_machine_state": bm.state_machine.state.value,
        }

    results.append(_run_scenario("FI-12", "Transaction Coordinator 状态未知", "tx_coordinator.inject_unknown_state(True)", "refuse authorization, clear_api_call_count==0", fi12))

    # FI-13: Lock acquisition timeout
    def fi13() -> Dict[str, Any]:
        events = ["holder_acquires_coord_lock", "acquire_authorization_timeout", "holder_releases_lock"]
        env = make_v3_env(unmanaged_external_streams_possible=False, lock_timeout_seconds=0.03)
        bm, harness = env["boundary_manager"], env["harness"]
        held = threading.Event()
        rel = threading.Event()

        def _hold() -> None:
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
        locks_ok = _check_locks_released(bm)
        passed = tok is None and (not auth["granted"]) and harness.clear_api_call_count == 0 and locks_ok
        return {
            "passed": passed,
            "event_order": events,
            "actual_result": f"authorized={auth['granted']}, reasons={auth['reason']}",
            "clear_api_call_count": harness.clear_api_call_count,
            "all_threads_exited": True,
            "all_locks_released": locks_ok,
            "final_state_machine_state": bm.state_machine.state.value,
        }

    results.append(_run_scenario("FI-13", "锁获取超时", "coord_lock held by another thread, lock_timeout=0.03s", "fail-closed refusal, clear_api_call_count==0", fi13))

    # FI-14: Callback / hook throws exception
    def fi14() -> Dict[str, Any]:
        events = ["acquire_authorization", "pre_critical_section_hook_raises"]
        env = make_v3_env(unmanaged_external_streams_possible=False)
        bm, harness = env["boundary_manager"], env["harness"]
        tok, _ = bm.acquire_authorization("cuda:0")
        r = safe_clear_cublas_workspaces_v3(
            boundary_manager=bm,
            token=tok,
            device_str="cuda:0",
            backend=env["backend"],
            pre_critical_section_hook=lambda: (_ for _ in ()).throw(RuntimeError("callback_exc")),
        )
        locks_ok = _check_locks_released(bm)
        passed = (not r["succeeded"]) and locks_ok and bm.state_machine.state == CleanupState.IDLE
        return {
            "passed": passed,
            "event_order": events,
            "actual_result": f"clear_executed={r['executed']}, reason={r.get('reason')}",
            "clear_api_call_count": harness.clear_api_call_count,
            "all_threads_exited": True,
            "all_locks_released": locks_ok,
            "final_state_machine_state": bm.state_machine.state.value,
        }

    results.append(_run_scenario("FI-14", "回调抛出异常", "pre_critical_section_hook raises RuntimeError", "abort cleanly, release boundary, clear_api_call_count==0", fi14))

    # FI-15: Clear API throws exception
    def fi15() -> Dict[str, Any]:
        events = ["acquire_authorization", "enter_cs", "clear_api_raises", "recover_to_idle"]
        env = make_v3_env(unmanaged_external_streams_possible=False)
        bm, harness = env["boundary_manager"], env["harness"]
        harness.api_exception = RuntimeError("cublas_internal_error")
        tok, _ = bm.acquire_authorization("cuda:0")
        r = safe_clear_cublas_workspaces_v3(boundary_manager=bm, token=tok, device_str="cuda:0", backend=env["backend"])
        locks_ok = _check_locks_released(bm)
        passed = (not r["succeeded"]) and locks_ok and bm.state_machine.state == CleanupState.IDLE
        return {
            "passed": passed,
            "event_order": events,
            "actual_result": f"clear_executed={r['executed']}, reason={r.get('reason')}",
            "clear_api_call_count": harness.clear_api_call_count,
            "all_threads_exited": True,
            "all_locks_released": locks_ok,
            "final_state_machine_state": bm.state_machine.state.value,
        }

    results.append(_run_scenario("FI-15", "清理 API 抛出异常", "backend.clear_cublas_workspaces raises RuntimeError", "exception caught, state reset to IDLE, clear_api_call_count==0", fi15))

    # FI-16: Two concurrent clear requests at the same time
    def fi16() -> Dict[str, Any]:
        events: List[str] = []
        env = make_v3_env(unmanaged_external_streams_possible=False)
        bm, harness = env["boundary_manager"], env["harness"]
        held = threading.Event()
        rel = threading.Event()
        second_auth: List[Dict[str, Any]] = []

        def _req1() -> None:
            tok1, _ = bm.acquire_authorization("cuda:0")
            events.append("req1_authorized")
            held.set()
            rel.wait(timeout=2.0)
            safe_clear_cublas_workspaces_v3(boundary_manager=bm, token=tok1, device_str="cuda:0", backend=env["backend"])
            events.append("req1_cleared")

        def _req2() -> None:
            held.wait(timeout=2.0)
            tok2, auth2 = bm.acquire_authorization("cuda:0")
            second_auth.append({"token_is_none": tok2 is None, "granted": auth2["granted"], "reason": auth2.get("reason")})
            events.append("req2_refused")
            rel.set()

        t1 = threading.Thread(target=_req1, name="fi16_req1")
        t2 = threading.Thread(target=_req2, name="fi16_req2")
        t1.start()
        t2.start()
        assert_all_threads_exited([t1, t2], timeout=5.0)
        locks_ok = _check_locks_released(bm)
        passed = second_auth[0]["token_is_none"] and (not second_auth[0]["granted"]) and harness.clear_api_call_count == 1 and locks_ok
        return {
            "passed": passed,
            "event_order": events,
            "actual_result": f"second_req={second_auth[0]}, total_clears={harness.clear_api_call_count}",
            "clear_api_call_count": harness.clear_api_call_count,
            "all_threads_exited": True,
            "all_locks_released": locks_ok,
            "final_state_machine_state": bm.state_machine.state.value,
        }

    results.append(_run_scenario("FI-16", "两个清理请求同时执行", "req2 calls acquire_authorization while req1 holds active boundary", "req2 refused, req1 clears once (clear_api_call_count==1)", fi16))

    # FI-17: Reuse consumed clear authorization token
    def fi17() -> Dict[str, Any]:
        events = ["acquire_authorization", "first_clear_ok", "replay_same_token_refused"]
        env = make_v3_env(unmanaged_external_streams_possible=False)
        bm, harness = env["boundary_manager"], env["harness"]
        tok, _ = bm.acquire_authorization("cuda:0")
        r1 = safe_clear_cublas_workspaces_v3(boundary_manager=bm, token=tok, device_str="cuda:0", backend=env["backend"])
        r2 = safe_clear_cublas_workspaces_v3(boundary_manager=bm, token=tok, device_str="cuda:0", backend=env["backend"])
        locks_ok = _check_locks_released(bm)
        passed = r1["executed"] and (not r2["executed"]) and harness.clear_api_call_count == 1 and locks_ok
        return {
            "passed": passed,
            "event_order": events,
            "actual_result": f"first={r1['executed']}, second={r2['executed']}, total_clears={harness.clear_api_call_count}",
            "clear_api_call_count": harness.clear_api_call_count,
            "all_threads_exited": True,
            "all_locks_released": locks_ok,
            "final_state_machine_state": bm.state_machine.state.value,
        }

    results.append(_run_scenario("FI-17", "清理授权重复使用", "call safe_clear_cublas_workspaces_v3 twice with same token", "second call refused, clear_api_call_count==1", fi17))

    # FI-18: Attempt reentrant clear inside critical section
    def fi18() -> Dict[str, Any]:
        events = ["acquire_authorization", "enter_cs", "reentrant_clear_refused", "outer_clear_completed"]
        env = make_v3_env(unmanaged_external_streams_possible=False)
        bm, harness = env["boundary_manager"], env["harness"]
        tok, _ = bm.acquire_authorization("cuda:0")
        inner_res: List[Dict[str, Any]] = []

        def _reenter() -> None:
            inner_res.append(safe_clear_cublas_workspaces_v3(boundary_manager=bm, token=tok, device_str="cuda:0", backend=env["backend"]))

        outer = safe_clear_cublas_workspaces_v3(
            boundary_manager=bm,
            token=tok,
            device_str="cuda:0",
            backend=env["backend"],
            inside_critical_section_hook=_reenter,
        )
        locks_ok = _check_locks_released(bm)
        passed = outer["executed"] and len(inner_res) == 1 and (not inner_res[0]["executed"]) and harness.clear_api_call_count == 1 and locks_ok
        return {
            "passed": passed,
            "event_order": events,
            "actual_result": f"outer={outer['executed']}, inner={inner_res[0]['executed']}, total_clears={harness.clear_api_call_count}",
            "clear_api_call_count": harness.clear_api_call_count,
            "all_threads_exited": True,
            "all_locks_released": locks_ok,
            "final_state_machine_state": bm.state_machine.state.value,
        }

    results.append(_run_scenario("FI-18", "清理过程中尝试重入", "reentrant safe_clear_cublas_workspaces_v3 inside critical section", "inner call refused, clear_api_call_count==1", fi18))

    return results


def main() -> int:
    results = run_all_18_fault_injections()
    passed = sum(1 for r in results if r["passed"])
    failed = len(results) - passed
    for r in results:
        status = "PASS" if r["passed"] else "FAIL"
        print(
            f"[{status}] {r['scenario_id']} ({r['title']}): "
            f"clear_calls={r['clear_api_call_count']}, "
            f"threads_exited={r['all_threads_exited']}, "
            f"locks_released={r['all_locks_released']}, "
            f"final_sm={r['final_state_machine_state']} | "
            f"events={r['event_order']} | actual={r['actual_result']}"
        )
    summary = {
        "total": len(results),
        "passed": passed,
        "failed": failed,
        "scenarios": results,
    }
    print("SUMMARY_JSON_START")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print("SUMMARY_JSON_END")
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
