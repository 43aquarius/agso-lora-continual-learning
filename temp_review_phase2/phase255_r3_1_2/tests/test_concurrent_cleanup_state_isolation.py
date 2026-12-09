"""Section 5.D: Multi-thread cleanup competition, reentrancy isolation, and foreign-token non-sabotage."""

from __future__ import annotations

import threading
import unittest

from diagnostics.cleanup_state_machine import CleanupState, LockAcquisitionTimeoutError
from diagnostics.workspace_clear_adapter import make_v3_env, safe_clear_cublas_workspaces_v3
from tests._helpers import (
    assert_all_gates_unblocked,
    assert_all_locks_released,
    assert_all_threads_exited,
)


class TestConcurrentCleanupStateIsolation(unittest.TestCase):
    def test_reentrant_clear_inside_critical_section_preserves_outer_state(self) -> None:
        """Section 4 critical fix: reentrant clear_fn MUST NOT reset outer _in_critical_section or state machine!"""
        env = make_v3_env(unmanaged_external_streams_possible=False)
        bm = env["boundary_manager"]
        harness = env["harness"]

        tok, _ = bm.acquire_authorization("cuda:0")
        inner_results = []
        outer_state_after_reenter = []

        def _reenter() -> None:
            r_in = safe_clear_cublas_workspaces_v3(
                boundary_manager=bm,
                token=tok,
                device_str="cuda:0",
                backend=env["backend"],
            )
            inner_results.append(r_in)
            outer_state_after_reenter.append(bm.state_machine.state)

        res = safe_clear_cublas_workspaces_v3(
            boundary_manager=bm,
            token=tok,
            device_str="cuda:0",
            backend=env["backend"],
            inside_critical_section_hook=_reenter,
        )
        self.assertEqual(inner_results[0]["status"], "REFUSED_REENTRANT_CLEAR")
        self.assertFalse(inner_results[0]["executed"])
        # Outer caller's state MUST still be CRITICAL_SECTION right after inner refusal!
        self.assertEqual(outer_state_after_reenter, [CleanupState.CRITICAL_SECTION])
        self.assertTrue(res["executed"])
        self.assertTrue(res["succeeded"])
        self.assertEqual(harness.clear_api_call_count, 1)
        self.assertEqual(bm.state_machine.state, CleanupState.IDLE)
        assert_all_locks_released(bm)
        assert_all_gates_unblocked(bm)

    def test_forged_token_cannot_sabotage_other_threads_valid_boundary(self) -> None:
        """Thread B calling safe_clear with a forged token while Thread A holds a valid token
        in VALIDATING MUST NOT abort/reset Thread A's state machine or release admission gates!
        """
        env = make_v3_env(unmanaged_external_streams_possible=False)
        bm = env["boundary_manager"]
        harness = env["harness"]

        tok_a, auth_a = bm.acquire_authorization("cuda:0")
        self.assertTrue(auth_a["granted"])
        self.assertEqual(bm.state_machine.state, CleanupState.VALIDATING)

        # Thread B attacks with a forged token
        b_res = safe_clear_cublas_workspaces_v3(
            boundary_manager=bm,
            token={"forged": True},
            device_str="cuda:0",
            backend=env["backend"],
        )
        self.assertFalse(b_res["executed"])
        self.assertEqual(b_res["status"], "REFUSED_UNAUTHORIZED")
        # Thread A's boundary & VALIDATING state MUST remain completely intact!
        self.assertEqual(bm.state_machine.state, CleanupState.VALIDATING)
        self.assertTrue(bm.admission_gates_snapshot()["boundary_active"])

        # Now Thread A finishes normally
        a_res = safe_clear_cublas_workspaces_v3(
            boundary_manager=bm,
            token=tok_a,
            device_str="cuda:0",
            backend=env["backend"],
        )
        self.assertTrue(a_res["succeeded"])
        self.assertEqual(harness.clear_api_call_count, 1)
        self.assertEqual(bm.state_machine.state, CleanupState.IDLE)
        assert_all_locks_released(bm)
        assert_all_gates_unblocked(bm)

    def test_concurrent_clear_vs_revoke_vs_reader_vs_timeout(self) -> None:
        env = make_v3_env(unmanaged_external_streams_possible=False, lock_timeout_seconds=5.0)
        bm = env["boundary_manager"]
        harness = env["harness"]
        backend = env["backend"]

        tok_a, _ = bm.acquire_authorization("cuda:0")
        a_in = threading.Event()
        others_done = threading.Barrier(4)
        revoke_timed_out = []
        timeout_res = []
        reader_ok = []

        def _a_inside() -> None:
            a_in.set()
            others_done.wait(timeout=3.0)

        def _revoker() -> None:
            a_in.wait(timeout=3.0)
            try:
                ok = bm.revoke_active_boundary("mid_cs_revoke", lock_timeout=0.02)
                revoke_timed_out.append(not ok)
            except LockAcquisitionTimeoutError:
                revoke_timed_out.append(True)
            others_done.wait(timeout=3.0)

        def _timeout_competitor() -> None:
            a_in.wait(timeout=3.0)
            r = safe_clear_cublas_workspaces_v3(
                boundary_manager=bm,
                token=tok_a,
                device_str="cuda:0",
                backend=backend,
                lock_timeout=0.02,
            )
            timeout_res.append(r["status"])
            others_done.wait(timeout=3.0)

        def _reader() -> None:
            a_in.wait(timeout=3.0)
            for _ in range(20):
                _ = bm.state_machine.state
                _ = bm.state_machine.history()
            reader_ok.append(True)
            others_done.wait(timeout=3.0)

        threads = [
            threading.Thread(target=_revoker, name="iso_revoker"),
            threading.Thread(target=_timeout_competitor, name="iso_timeout"),
            threading.Thread(target=_reader, name="iso_reader"),
        ]
        for t in threads:
            t.start()

        res_a = safe_clear_cublas_workspaces_v3(
            boundary_manager=bm,
            token=tok_a,
            device_str="cuda:0",
            backend=backend,
            inside_critical_section_hook=_a_inside,
        )
        assert_all_threads_exited(threads, timeout=5.0)
        self.assertTrue(res_a["succeeded"])
        self.assertEqual(revoke_timed_out, [True])
        self.assertEqual(timeout_res, ["REFUSED_LOCK_TIMEOUT"])
        self.assertEqual(reader_ok, [True])
        self.assertEqual(harness.clear_api_call_count, 1)
        self.assertEqual(harness.max_observed_clear_concurrency, 1)
        self.assertEqual(bm.state_machine.state, CleanupState.IDLE)
        assert_all_locks_released(bm)
        assert_all_gates_unblocked(bm)

    def test_sequential_two_requests_and_recovery_after_api_exception(self) -> None:
        env = make_v3_env(unmanaged_external_streams_possible=False)
        bm = env["boundary_manager"]
        harness = env["harness"]
        backend = env["backend"]

        # Request 1: clear API raises -> executed=True (invoked), succeeded=False, recovers to IDLE
        harness.api_exception = RuntimeError("api_fault_1")
        tok1, _ = bm.acquire_authorization("cuda:0")
        r1 = safe_clear_cublas_workspaces_v3(boundary_manager=bm, token=tok1, device_str="cuda:0", backend=backend)
        self.assertTrue(r1["clear_api_invoked"])
        self.assertFalse(r1["succeeded"])
        self.assertEqual(harness.clear_api_call_count, 1)
        self.assertEqual(harness.clear_api_succeeded_count, 0)
        self.assertEqual(bm.state_machine.state, CleanupState.IDLE)

        # Request 2: recovers and succeeds cleanly
        harness.api_exception = None
        tok2, auth2 = bm.acquire_authorization("cuda:0")
        self.assertTrue(auth2["granted"])
        r2 = safe_clear_cublas_workspaces_v3(boundary_manager=bm, token=tok2, device_str="cuda:0", backend=backend)
        self.assertTrue(r2["clear_api_invoked"])
        self.assertTrue(r2["succeeded"])
        self.assertEqual(harness.clear_api_call_count, 2)
        self.assertEqual(harness.clear_api_succeeded_count, 1)
        self.assertEqual(harness.max_observed_clear_concurrency, 1)
        self.assertEqual(bm.state_machine.state, CleanupState.IDLE)
        assert_all_locks_released(bm)
        assert_all_gates_unblocked(bm)


if __name__ == "__main__":
    unittest.main()
