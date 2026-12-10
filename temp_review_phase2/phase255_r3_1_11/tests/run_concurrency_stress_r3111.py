"""Phase 2.5.5-R3.1.10 Deterministic Concurrency Stress Runner (10 suites, fixed seed 20261208).

Preserves all 10 suites and upgrades `suite_10_level2_stream_lock_wait_ttl_expiry_stress`
to use the genuine underlying `threading.RLock` non-blocking probe contention proxy
(confirming `real_lock.acquire(blocking=False) == False` on every single trial BEFORE advancing clock).
"""

from __future__ import annotations

import json
import os
import random
import sys
import threading
import time
from typing import Any, Dict
from unittest.mock import patch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import diagnostics.workspace_clear_authorization as auth_mod
from diagnostics.cleanup_state_machine import CleanupState, held_lock_stack_snapshot
from diagnostics.stream_registry import StreamAdmissionError
from diagnostics.worker_registry import WorkerAdmissionError
from diagnostics.workspace_clear_adapter import (
    CudaRuntimeBackend,
    make_v3_env,
    safe_clear_cublas_workspaces_v3,
)
from diagnostics.workspace_clear_authorization import (
    CriticalSectionRefusedError,
    TransactionAdmissionError,
)
from tests._helpers import assert_all_threads_exited, assert_full_clean_state, make_stub_backend
from tests.test_stream_lock_ttl_race import _ContentionObservingRLockProxy, _EventRecorder

SEED = 20261208


def _suite_1_real_cs_vs_revocation_barrier(trials: int = 30) -> Dict[str, Any]:
    cleanup_wins = 0
    revoke_wins = 0
    for i in range(trials):
        env = make_v3_env(unmanaged_external_streams_possible=False)
        bm = env["boundary_manager"]
        bm.stream_registry.register_stream("s", object(), device_str="cuda:0", is_capturing_fn=lambda: False)
        tok, _ = bm.acquire_authorization("cuda:0", ttl_seconds=30.0)
        cap = bm.issue_internal_cleanup_capability(tok)
        b = threading.Barrier(2)
        st = {"deleted": False, "cs_refused": False}

        def _c() -> None:
            b.wait(timeout=5.0)
            try:
                with bm.cleanup_critical_section(tok, "cuda:0", current_stream_probe_fn=lambda: False):
                    st["deleted"] = bm.stream_registry.unregister_stream_authorized("s", cleanup_capability=cap)
                    bm.transition_state_or_raise(CleanupState.CRITICAL_SECTION, CleanupState.CLEARING, "c")
                    bm.transition_state_or_raise(CleanupState.CLEARING, CleanupState.COMPLETED, "d")
            except CriticalSectionRefusedError:
                st["cs_refused"] = True

        def _r() -> None:
            b.wait(timeout=5.0)
            bm.revoke_active_boundary(f"s1_{i}")

        t1, t2 = threading.Thread(target=_c), threading.Thread(target=_r)
        t1.start()
        t2.start()
        assert_all_threads_exited([t1, t2], timeout=5.0)
        if st["deleted"]:
            assert "s" not in bm.stream_registry._streams
            cleanup_wins += 1
        else:
            assert st["cs_refused"] and "s" in bm.stream_registry._streams
            revoke_wins += 1
        assert_full_clean_state(bm)
    return {"passed": True, "trials": trials, "cleanup_wins": cleanup_wins, "revoke_wins": revoke_wins}


def _suite_2_ttl_expiry_vs_unregister_concurrent(trials: int = 25) -> Dict[str, Any]:
    deleted_cnt = 0
    refused_cnt = 0
    for _ in range(trials):
        clock = [1000.0]
        clk_mu = threading.Lock()

        def _now() -> float:
            with clk_mu:
                return clock[0]

        with patch.object(auth_mod.time, "monotonic", side_effect=_now):
            env = make_v3_env(unmanaged_external_streams_possible=False)
            bm = env["boundary_manager"]
            bm.stream_registry.register_stream("s_ttl", object(), device_str="cuda:0", is_capturing_fn=lambda: False)
            tok, _ = bm.acquire_authorization("cuda:0", ttl_seconds=5.0)
            cap = bm.issue_internal_cleanup_capability(tok)
            b = threading.Barrier(2)

            def _expire() -> None:
                b.wait(timeout=5.0)
                with clk_mu:
                    clock[0] = 1005.0

            t_exp = threading.Thread(target=_expire)
            t_exp.start()
            with bm.cleanup_critical_section(tok, "cuda:0", current_stream_probe_fn=lambda: False):
                b.wait(timeout=5.0)
                try:
                    ok = bm.stream_registry.unregister_stream_authorized("s_ttl", cleanup_capability=cap)
                    assert ok
                    deleted_cnt += 1
                    bm.transition_state_or_raise(CleanupState.CRITICAL_SECTION, CleanupState.CLEARING, "c")
                    bm.transition_state_or_raise(CleanupState.CLEARING, CleanupState.COMPLETED, "d")
                except StreamAdmissionError:
                    refused_cnt += 1
                    assert "s_ttl" in bm.stream_registry._streams
                    bm.abort_active_state("expired_in_stress")
            assert_all_threads_exited([t_exp], timeout=5.0)
            assert_full_clean_state(bm)
    return {"passed": True, "trials": trials, "deleted_before_expiry": deleted_cnt, "refused_at_or_after_expiry": refused_cnt}


def _suite_3_concurrent_double_unregister(trials: int = 20) -> Dict[str, Any]:
    for _ in range(trials):
        env = make_v3_env(unmanaged_external_streams_possible=False)
        bm = env["boundary_manager"]
        bm.stream_registry.register_stream("s_d", object(), device_str="cuda:0", is_capturing_fn=lambda: False)
        v0 = bm.stream_registry.version
        tok, _ = bm.acquire_authorization("cuda:0", ttl_seconds=30.0)
        cap = bm.issue_internal_cleanup_capability(tok)
        ev = threading.Event()
        ref = [0]
        mu = threading.Lock()

        def _att() -> None:
            ev.wait(timeout=5.0)
            try:
                bm.stream_registry.unregister_stream_authorized("s_d", cleanup_capability=cap)
                raise AssertionError("Foreign thread must never succeed")
            except StreamAdmissionError:
                with mu:
                    ref[0] += 1

        ts = [threading.Thread(target=_att) for _ in range(4)]
        for t in ts:
            t.start()
        with bm.cleanup_critical_section(tok, "cuda:0", current_stream_probe_fn=lambda: False):
            ev.set()
            assert bm.stream_registry.unregister_stream_authorized("s_d", cleanup_capability=cap)
            bm.transition_state_or_raise(CleanupState.CRITICAL_SECTION, CleanupState.CLEARING, "c")
            bm.transition_state_or_raise(CleanupState.CLEARING, CleanupState.COMPLETED, "d")
        assert_all_threads_exited(ts, timeout=5.0)
        assert ref[0] == 4
        assert bm.stream_registry.version == v0 + 1
        assert_full_clean_state(bm)
    return {"passed": True, "trials": trials}


def _suite_4_admission_flood_during_clear(trials: int = 15) -> Dict[str, Any]:
    blocked_total = 0
    for _ in range(trials):
        env = make_v3_env(unmanaged_external_streams_possible=False)
        bm = env["boundary_manager"]
        tok, _ = bm.acquire_authorization("cuda:0", ttl_seconds=30.0)
        ev = threading.Event()
        done_ev = threading.Event()
        mu = threading.Lock()

        def _flood() -> None:
            ev.wait(timeout=5.0)
            for fn, exc_t in [
                (lambda: bm.tx_coordinator.begin_transaction(), TransactionAdmissionError),
                (lambda: bm.worker_registry.start_managed_worker(lambda: None), WorkerAdmissionError),
                (lambda: bm.stream_registry.register_stream("f", object()), StreamAdmissionError),
            ]:
                try:
                    fn()
                except exc_t:
                    with mu:
                        nonlocal blocked_total
                        blocked_total += 1
            done_ev.set()

        t = threading.Thread(target=_flood)
        t.start()
        ev.set()
        assert done_ev.wait(timeout=5.0)
        assert_all_threads_exited([t], timeout=5.0)
        with bm.cleanup_critical_section(tok, "cuda:0", current_stream_probe_fn=lambda: False):
            bm.transition_state_or_raise(CleanupState.CRITICAL_SECTION, CleanupState.CLEARING, "c")
            bm.transition_state_or_raise(CleanupState.CLEARING, CleanupState.COMPLETED, "d")
        assert_full_clean_state(bm)
    return {"passed": True, "trials": trials, "blocked_total": blocked_total}


def _suite_5_multi_acquire_contention(trials: int = 15) -> Dict[str, Any]:
    for _ in range(trials):
        env = make_v3_env(unmanaged_external_streams_possible=False)
        bm = env["boundary_manager"]
        b = threading.Barrier(4)
        granted = []
        mu = threading.Lock()

        def _acq() -> None:
            b.wait(timeout=5.0)
            tok, meta = bm.acquire_authorization("cuda:0", ttl_seconds=10.0)
            if meta["granted"]:
                with mu:
                    granted.append(tok)

        ts = [threading.Thread(target=_acq) for _ in range(4)]
        for t in ts:
            t.start()
        assert_all_threads_exited(ts, timeout=5.0)
        assert len(granted) == 1
        bm.revoke_active_boundary("s5_done")
        assert_full_clean_state(bm)
    return {"passed": True, "trials": trials}


def _suite_6_exception_exit_vs_revocation(trials: int = 20) -> Dict[str, Any]:
    for i in range(trials):
        env = make_v3_env(unmanaged_external_streams_possible=False)
        bm = env["boundary_manager"]
        bm.stream_registry.register_stream("s_ex", object(), device_str="cuda:0", is_capturing_fn=lambda: False)
        tok, _ = bm.acquire_authorization("cuda:0", ttl_seconds=30.0)
        cap = bm.issue_internal_cleanup_capability(tok)
        ev = threading.Event()

        def _rev() -> None:
            ev.wait(timeout=5.0)
            bm.revoke_active_boundary(f"s6_{i}")

        t = threading.Thread(target=_rev)
        t.start()
        try:
            with bm.cleanup_critical_section(tok, "cuda:0", current_stream_probe_fn=lambda: False):
                ev.set()
                raise RuntimeError("boom")
        except RuntimeError:
            pass
        assert_all_threads_exited([t], timeout=5.0)
        assert "s_ex" in bm.stream_registry._streams
        try:
            bm.stream_registry.unregister_stream_authorized("s_ex", cleanup_capability=cap)
            raise AssertionError("Post-exception capability must fail")
        except StreamAdmissionError:
            pass
        assert_full_clean_state(bm)
    return {"passed": True, "trials": trials}


def _suite_7_cross_tx_replay_stress(trials: int = 20) -> Dict[str, Any]:
    env = make_v3_env(unmanaged_external_streams_possible=False)
    bm = env["boundary_manager"]
    old_caps = []
    for i in range(trials):
        sid = f"s_tx_{i}"
        bm.stream_registry.register_stream(sid, object(), device_str="cuda:0", is_capturing_fn=lambda: False)
        tok, _ = bm.acquire_authorization("cuda:0", ttl_seconds=30.0)
        cap = bm.issue_internal_cleanup_capability(tok)
        with bm.cleanup_critical_section(tok, "cuda:0", current_stream_probe_fn=lambda: False):
            for oc in old_caps[-3:]:
                try:
                    bm.stream_registry.unregister_stream_authorized(sid, cleanup_capability=oc)
                    raise AssertionError("Old capability must fail in new tx")
                except StreamAdmissionError:
                    pass
            assert bm.stream_registry.unregister_stream_authorized(sid, cleanup_capability=cap)
            bm.transition_state_or_raise(CleanupState.CRITICAL_SECTION, CleanupState.CLEARING, "c")
            bm.transition_state_or_raise(CleanupState.CLEARING, CleanupState.COMPLETED, "d")
        old_caps.append(cap)
        assert_full_clean_state(bm)
    return {"passed": True, "trials": trials, "distinct_tx_caps": len(old_caps)}


def _suite_8_full_adapter_clear_cycles(trials: int = 20) -> Dict[str, Any]:
    env = make_v3_env(unmanaged_external_streams_possible=False)
    bm = env["boundary_manager"]
    cleared_n = 0
    backend = make_stub_backend(clear_fn=lambda: None)
    for _ in range(trials):
        tok, meta = bm.acquire_authorization("cuda:0", ttl_seconds=30.0)
        assert meta["granted"]
        res = safe_clear_cublas_workspaces_v3(boundary_manager=bm, token=tok, device_str="cuda:0", backend=backend)
        assert res["succeeded"]
        cleared_n += 1
        assert_full_clean_state(bm)
    return {"passed": True, "trials": trials, "cleared": cleared_n}


def _suite_9_clear_api_ttl_final_gate_stress(trials: int = 20) -> Dict[str, Any]:
    refused = 0
    allowed = 0
    for i in range(trials):
        clock = [1000.0]
        calls = [0]
        expire_this = (i % 2 == 0)

        def _sync(_dev) -> None:
            if expire_this:
                clock[0] = 1005.0

        with patch.object(auth_mod.time, "monotonic", side_effect=lambda: clock[0]):
            env = make_v3_env(unmanaged_external_streams_possible=False)
            bm = env["boundary_manager"]
            tok, _ = bm.acquire_authorization("cuda:0", ttl_seconds=5.0)
            backend = CudaRuntimeBackend(
                cuda_available=lambda: True,
                get_clear_api=lambda: (lambda: calls.__setitem__(0, calls[0] + 1)),
                is_current_stream_capturing=lambda: False,
                synchronize_device=_sync,
                check_cuda_health=lambda _d: {"healthy": True, "reason": None},
                get_allocator_stats=lambda _d: {"allocated_bytes": 1024, "reserved_bytes": 2048},
                empty_cache=lambda: None,
            )
            res = safe_clear_cublas_workspaces_v3(boundary_manager=bm, token=tok, device_str="cuda:0", backend=backend)
            if expire_this:
                assert calls[0] == 0 and not res["clear_api_invoked"]
                refused += 1
            else:
                assert calls[0] == 1 and res["succeeded"]
                allowed += 1
            assert_full_clean_state(bm)
    return {"passed": True, "trials": trials, "expired_refused": refused, "valid_allowed": allowed}


def _suite_10_level2_stream_lock_wait_ttl_expiry_stress(trials: int = 20) -> Dict[str, Any]:
    expired_refused = 0
    valid_deleted = 0
    true_contention_confirmed = 0
    for i in range(trials):
        clock = [5000.0]
        clk_mu = threading.Lock()
        expire_this = (i % 2 == 0)

        def _now() -> float:
            with clk_mu:
                return clock[0]

        with patch.object(auth_mod.time, "monotonic", side_effect=_now):
            env = make_v3_env(unmanaged_external_streams_possible=False)
            bm = env["boundary_manager"]
            sr = bm.stream_registry
            sid = f"s10_{i}"
            sr.register_stream(sid, object(), device_str="cuda:0", is_capturing_fn=lambda: False)
            v0 = sr.version
            tok, _ = bm.acquire_authorization("cuda:0", ttl_seconds=5.0)
            cap = bm.issue_internal_cleanup_capability(tok)

            l2_held = threading.Event()
            contended = threading.Event()
            rec = _EventRecorder()

            def _holder() -> None:
                with sr._lock.hold(timeout=5.0):
                    l2_held.set()
                    assert contended.wait(timeout=5.0)
                    with clk_mu:
                        clock[0] = 5005.0 if expire_this else 5004.0

            t_h = threading.Thread(target=_holder)
            real_rlock = sr._lock._lock
            proxy = _ContentionObservingRLockProxy(
                real_rlock,
                cleanup_thread_ident=threading.get_ident(),
                contended_lock_confirmed=contended,
                recorder=rec,
            )
            object.__setattr__(sr._lock, "_lock", proxy)
            try:
                with bm.cleanup_critical_section(tok, "cuda:0", current_stream_probe_fn=lambda: False):
                    t_h.start()
                    assert l2_held.wait(timeout=5.0)
                    if expire_this:
                        try:
                            sr.unregister_stream_authorized(sid, cleanup_capability=cap)
                            raise AssertionError("Must refuse after L2 lock wait expiry")
                        except StreamAdmissionError:
                            expired_refused += 1
                            bm.abort_active_state("s10_expired")
                    else:
                        assert sr.unregister_stream_authorized(sid, cleanup_capability=cap)
                        valid_deleted += 1
                        bm.transition_state_or_raise(CleanupState.CRITICAL_SECTION, CleanupState.CLEARING, "c")
                        bm.transition_state_or_raise(CleanupState.CLEARING, CleanupState.COMPLETED, "d")
            finally:
                object.__setattr__(sr._lock, "_lock", real_rlock)

            assert_all_threads_exited([t_h], timeout=5.0)
            assert proxy.nonblocking_probe_observed_false and proxy.blocking_acquire_succeeded
            true_contention_confirmed += 1
            if expire_this:
                assert sid in sr._streams and sr.version == v0
            else:
                assert sid not in sr._streams and sr.version == v0 + 1
            assert_full_clean_state(bm)
            assert held_lock_stack_snapshot() == []
    return {
        "passed": True,
        "trials": trials,
        "expired_refused": expired_refused,
        "valid_deleted": valid_deleted,
        "true_contention_confirmed": true_contention_confirmed,
    }


def main() -> int:
    random.seed(SEED)
    t0 = time.monotonic()
    suites = {
        "suite_1_real_cs_vs_revocation_barrier": _suite_1_real_cs_vs_revocation_barrier,
        "suite_2_ttl_expiry_vs_unregister_concurrent": _suite_2_ttl_expiry_vs_unregister_concurrent,
        "suite_3_concurrent_double_unregister": _suite_3_concurrent_double_unregister,
        "suite_4_admission_flood_during_clear": _suite_4_admission_flood_during_clear,
        "suite_5_multi_acquire_contention": _suite_5_multi_acquire_contention,
        "suite_6_exception_exit_vs_revocation": _suite_6_exception_exit_vs_revocation,
        "suite_7_cross_tx_replay_stress": _suite_7_cross_tx_replay_stress,
        "suite_8_full_adapter_clear_cycles": _suite_8_full_adapter_clear_cycles,
        "suite_9_clear_api_ttl_final_gate_stress": _suite_9_clear_api_ttl_final_gate_stress,
        "suite_10_level2_stream_lock_wait_ttl_expiry_stress": _suite_10_level2_stream_lock_wait_ttl_expiry_stress,
    }
    out: Dict[str, Any] = {
        "seed": SEED,
        "threads_before": threading.active_count(),
        "suites": {},
    }
    all_ok = True
    for name, fn in suites.items():
        res = fn()
        out["suites"][name] = res
        if not res.get("passed"):
            all_ok = False
    out["threads_after"] = threading.active_count()
    out["orphan_threads"] = max(0, out["threads_after"] - out["threads_before"])
    out["elapsed_seconds"] = round(time.monotonic() - t0, 4)
    out["all_passed"] = all_ok and out["orphan_threads"] == 0
    print(json.dumps(out, indent=2, ensure_ascii=False))
    return 0 if out["all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
