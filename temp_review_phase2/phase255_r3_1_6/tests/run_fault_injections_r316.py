"""R3.1.6 Section 9.2: Fault Injection Runner (13 scenarios, CPU-only, seed=20261208)."""

from __future__ import annotations

import json
import os
import random
import sys
import threading
import time
from typing import Any, Callable, Dict

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from diagnostics.cleanup_state_machine import CleanupState
from diagnostics.stream_registry import (
    InternalCleanupCapability,
    StreamAdmissionError,
)
from diagnostics.worker_registry import WorkerAdmissionError, WorkerExitState
from diagnostics.workspace_clear_authorization import TransactionAdmissionError
from diagnostics.workspace_clear_adapter import make_v3_env, safe_clear_cublas_workspaces_v3
from tests._helpers import assert_all_gates_unblocked, assert_all_locks_released

SEED = 20261208


def _assert_clean_recovery(bm: Any) -> None:
    assert_all_locks_released(bm)
    assert_all_gates_unblocked(bm)
    assert bm.state_machine.state == CleanupState.IDLE, f"sm not IDLE: {bm.state_machine.state}"


def _run_fi(fi_id: str, title: str, fn: Callable[[], Dict[str, Any]]) -> Dict[str, Any]:
    t0 = time.monotonic()
    try:
        details = fn()
        return {
            "id": fi_id,
            "title": title,
            "status": "PASS",
            "elapsed_sec": round(time.monotonic() - t0, 4),
            "details": details,
        }
    except BaseException as exc:
        return {
            "id": fi_id,
            "title": title,
            "status": "FAIL",
            "elapsed_sec": round(time.monotonic() - t0, 4),
            "error": f"{type(exc).__name__}: {exc}",
        }


def fi01_worker_register_exception() -> Dict[str, Any]:
    env = make_v3_env(unmanaged_external_streams_possible=False)
    bm = env["boundary_manager"]
    tok, _ = bm.acquire_authorization("cuda:0")
    assert tok is not None
    try:
        try:
            bm.worker_registry.start_managed_worker(lambda: None, name="fi01")
        except WorkerAdmissionError as exc:
            msg = str(exc)
        else:
            raise AssertionError("expected WorkerAdmissionError")
    finally:
        bm.revoke_active_boundary("fi01_done")
    _assert_clean_recovery(bm)
    return {"error_captured": msg}


def fi02_worker_unregister_exception() -> Dict[str, Any]:
    env = make_v3_env(unmanaged_external_streams_possible=False)
    bm = env["boundary_manager"]
    gate = threading.Event()
    wid, th = bm.worker_registry.start_managed_worker(lambda: gate.wait(timeout=2.0), name="fi02")
    try:
        # Unsafe unregister hook must not exist and direct _workers mutation must raise AttributeError
        assert not hasattr(bm.worker_registry, "force_unregister_worker_unsafe")
        try:
            setattr(bm.worker_registry, "_workers", {})
        except AttributeError as exc:
            msg = str(exc)
        else:
            raise AssertionError("expected AttributeError on _workers tamper")
    finally:
        gate.set()
        bm.worker_registry.join_worker(wid, timeout=2.0)
        th.join(timeout=2.0)
    _assert_clean_recovery(bm)
    return {"error_captured": msg}


def fi03_worker_join_timeout() -> Dict[str, Any]:
    env = make_v3_env(unmanaged_external_streams_possible=False)
    bm = env["boundary_manager"]
    hold = threading.Event()
    wid, th = bm.worker_registry.start_managed_worker(lambda: hold.wait(timeout=2.0), name="fi03")
    try:
        jres = bm.worker_registry.join_worker(wid, timeout=0.05)
        assert jres.exit_state == WorkerExitState.ALIVE
        assert jres.is_alive
        tok, audit = bm.acquire_authorization("cuda:0")
        assert tok is None, f"expected authorization refusal while worker alive, got {tok}"
        reason = audit.get("reason")
    finally:
        hold.set()
        bm.worker_registry.join_worker(wid, timeout=2.0)
        th.join(timeout=2.0)
    _assert_clean_recovery(bm)
    return {"join_exit_state": jres.exit_state.value, "auth_refusal_reason": reason}


def fi04_stream_register_exception() -> Dict[str, Any]:
    env = make_v3_env(unmanaged_external_streams_possible=False)
    bm = env["boundary_manager"]
    tok, _ = bm.acquire_authorization("cuda:0")
    assert tok is not None
    try:
        try:
            bm.stream_registry.register_stream("fi04_s", object(), device_str="cuda:0")
        except StreamAdmissionError as exc:
            msg = str(exc)
        else:
            raise AssertionError("expected StreamAdmissionError")
    finally:
        bm.revoke_active_boundary("fi04_done")
    assert "fi04_s" not in bm.stream_registry._streams
    _assert_clean_recovery(bm)
    return {"error_captured": msg}


def fi05_stream_replace_exception() -> Dict[str, Any]:
    env = make_v3_env(unmanaged_external_streams_possible=False)
    bm = env["boundary_manager"]
    orig = object()
    bm.stream_registry.register_stream("fi05_s", orig, device_str="cuda:0", is_capturing_fn=lambda: False)
    tok, _ = bm.acquire_authorization("cuda:0")
    assert tok is not None
    try:
        try:
            bm.stream_registry.replace_stream("fi05_s", object(), device_str="cuda:0")
        except StreamAdmissionError as exc:
            msg = str(exc)
        else:
            raise AssertionError("expected StreamAdmissionError")
    finally:
        bm.revoke_active_boundary("fi05_done")
    assert bm.stream_registry._streams["fi05_s"].stream_obj is orig
    _assert_clean_recovery(bm)
    return {"error_captured": msg}


def fi06_stream_unregister_exception() -> Dict[str, Any]:
    env = make_v3_env(unmanaged_external_streams_possible=False)
    bm = env["boundary_manager"]
    bm.stream_registry.register_stream("fi06_s", object(), device_str="cuda:0", is_capturing_fn=lambda: False)
    tok, _ = bm.acquire_authorization("cuda:0")
    assert tok is not None
    forged = InternalCleanupCapability(
        token_id=tok.token_id,
        coordinator_id=id(bm),
        epoch=tok.epoch,
        _issuer_nonce="forged_nonce",
    )
    try:
        try:
            bm.stream_registry.unregister_stream_authorized("fi06_s", cleanup_capability=forged)
        except StreamAdmissionError as exc:
            msg = str(exc)
        else:
            raise AssertionError("expected StreamAdmissionError on forged capability")
    finally:
        bm.revoke_active_boundary("fi06_done")
    assert "fi06_s" in bm.stream_registry._streams
    _assert_clean_recovery(bm)
    return {"error_captured": msg}


def fi07_tx_begin_exception() -> Dict[str, Any]:
    env = make_v3_env(unmanaged_external_streams_possible=False)
    bm = env["boundary_manager"]
    tok, _ = bm.acquire_authorization("cuda:0")
    assert tok is not None
    try:
        try:
            bm.tx_coordinator.begin_transaction()
        except TransactionAdmissionError as exc:
            msg = str(exc)
        else:
            raise AssertionError("expected TransactionAdmissionError")
    finally:
        bm.revoke_active_boundary("fi07_done")
    assert bm.tx_coordinator.inspect_state()["idle"]
    _assert_clean_recovery(bm)
    return {"error_captured": msg}


def fi08_tx_commit_exception() -> Dict[str, Any]:
    env = make_v3_env(unmanaged_external_streams_possible=False)
    bm = env["boundary_manager"]
    hist_before = bm.tx_coordinator.history()
    # Ending an unknown tx_id must not corrupt state or fabricate history entries
    bm.tx_coordinator.end_transaction("tx_unknown_fi08")
    assert bm.tx_coordinator.inspect_state()["idle"]
    assert bm.tx_coordinator.history() == hist_before
    _assert_clean_recovery(bm)
    return {"unknown_tx_noop_preserved_idle": True, "history_len": len(hist_before)}


def fi09_tx_rollback_exception() -> Dict[str, Any]:
    env = make_v3_env(unmanaged_external_streams_possible=False)
    bm = env["boundary_manager"]
    tx_id = bm.tx_coordinator.begin_transaction()
    try:
        tok, audit = bm.acquire_authorization("cuda:0")
        assert tok is None, f"expected authorization refusal with active tx, got {tok}"
        reason = audit.get("reason")
    finally:
        bm.tx_coordinator.end_transaction(tx_id)
    assert bm.tx_coordinator.inspect_state()["idle"]
    _assert_clean_recovery(bm)
    return {"refusal_during_active_tx": reason}


def fi10_admission_gate_state_exception() -> Dict[str, Any]:
    env = make_v3_env(unmanaged_external_streams_possible=False)
    bm = env["boundary_manager"]
    try:
        bm.stream_registry._admission_blocked = True
    except AttributeError as exc:
        msg = str(exc)
    else:
        raise AssertionError("expected AttributeError on direct gate tamper")
    _assert_clean_recovery(bm)
    return {"error_captured": msg}


def fi11_cleanup_callback_exception() -> Dict[str, Any]:
    env = make_v3_env(unmanaged_external_streams_possible=False)
    bm = env["boundary_manager"]
    tok, _ = bm.acquire_authorization("cuda:0")
    assert tok is not None

    def _boom() -> None:
        raise RuntimeError("injected_cleanup_callback_boom")

    res = safe_clear_cublas_workspaces_v3(
        boundary_manager=bm,
        token=tok,
        device_str="cuda:0",
        backend=env["backend"],
        inside_critical_section_hook=_boom,
    )
    assert not res["succeeded"]
    assert env["harness"].clear_api_call_count == 0
    # Token replay must be rejected
    res2 = safe_clear_cublas_workspaces_v3(
        boundary_manager=bm, token=tok, device_str="cuda:0", backend=env["backend"]
    )
    assert not res2["succeeded"]
    _assert_clean_recovery(bm)
    return {"first_status": res["status"], "replay_status": res2["status"]}


def fi12_history_update_exception() -> Dict[str, Any]:
    env = make_v3_env(unmanaged_external_streams_possible=False)
    bm = env["boundary_manager"]
    tx_before = bm.tx_coordinator.history()
    sm_before = bm.state_machine.history()
    try:
        bm.tx_coordinator._history = ("POISON",)
    except AttributeError as exc1:
        e1 = str(exc1)
    else:
        raise AssertionError("expected AttributeError on tx _history")
    try:
        bm.state_machine._history = ("POISON",)
    except AttributeError as exc2:
        e2 = str(exc2)
    else:
        raise AssertionError("expected AttributeError on sm _history")
    assert bm.tx_coordinator.history() == tx_before
    assert bm.state_machine.history() == sm_before
    _assert_clean_recovery(bm)
    return {"tx_err": e1, "sm_err": e2}


def fi13_cross_component_recovery_exception() -> Dict[str, Any]:
    env = make_v3_env(unmanaged_external_streams_possible=False)
    bm = env["boundary_manager"]

    def _crash() -> None:
        raise ValueError("fi13_worker_crash")

    wid, th = bm.worker_registry.start_managed_worker(_crash, name="fi13_crash")
    jres = bm.worker_registry.join_worker(wid, timeout=2.0)
    th.join(timeout=2.0)
    assert jres.exit_state == WorkerExitState.JOINED_WITH_EXCEPTION
    assert jres.worker_exception_type == "ValueError"
    tok, audit = bm.acquire_authorization("cuda:0")
    assert tok is None, f"expected fail-closed refusal after worker exception, got {tok}"
    _assert_clean_recovery(bm)
    return {"worker_exit_state": jres.exit_state.value, "fail_closed_reason": audit.get("reason")}


def main() -> int:
    random.seed(SEED)
    scenarios = [
        ("FI-01", "Worker registration exception (closed gate)", fi01_worker_register_exception),
        ("FI-02", "Worker unregistration exception (unsafe hook removed & attr guarded)", fi02_worker_unregister_exception),
        ("FI-03", "Worker join timeout fail-closed", fi03_worker_join_timeout),
        ("FI-04", "Stream registration exception (closed gate)", fi04_stream_register_exception),
        ("FI-05", "Stream replacement exception (closed gate)", fi05_stream_replace_exception),
        ("FI-06", "Stream authorized unregistration exception (forged capability)", fi06_stream_unregister_exception),
        ("FI-07", "Transaction begin exception (closed gate)", fi07_tx_begin_exception),
        ("FI-08", "Transaction commit/end exception (unknown tx)", fi08_tx_commit_exception),
        ("FI-09", "Transaction rollback/active-tx boundary refusal", fi09_tx_rollback_exception),
        ("FI-10", "AdmissionGate direct state tamper exception", fi10_admission_gate_state_exception),
        ("FI-11", "Cleanup callback exception & token replay refusal", fi11_cleanup_callback_exception),
        ("FI-12", "History update tamper exception (TX & SM)", fi12_history_update_exception),
        ("FI-13", "Cross-component recovery exception (worker crash fail-closed)", fi13_cross_component_recovery_exception),
    ]
    results = [_run_fi(fid, title, fn) for fid, title, fn in scenarios]
    passed = sum(1 for r in results if r["status"] == "PASS")
    failed = sum(1 for r in results if r["status"] != "PASS")
    summary = {
        "seed": SEED,
        "cpu_only": True,
        "total_scenarios": len(results),
        "passed": passed,
        "failed": failed,
        "results": results,
    }
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
