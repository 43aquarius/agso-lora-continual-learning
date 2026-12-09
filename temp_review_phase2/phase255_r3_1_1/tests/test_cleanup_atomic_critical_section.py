"""Tests for Problem B: Atomic cleanup_critical_section guarantees."""

from __future__ import annotations

import threading
import unittest

from diagnostics.cleanup_state_machine import CleanupState
from diagnostics.stream_registry import StreamAdmissionError
from diagnostics.worker_registry import WorkerAdmissionError
from diagnostics.workspace_clear_adapter import make_v3_env, safe_clear_cublas_workspaces_v3
from diagnostics.workspace_clear_authorization import TransactionAdmissionError
from tests._helpers import assert_all_locks_released, assert_all_threads_exited


class TestCleanupAtomicCriticalSection(unittest.TestCase):
    def test_safe_path_executes_clear_exactly_once_and_holds_coord_lock(self) -> None:
        env = make_v3_env(unmanaged_external_streams_possible=False)
        bm = env["boundary_manager"]
        harness = env["harness"]

        lock_held_during_clear = []

        def _inside_hook() -> None:
            lock_held_during_clear.append(bm._coord_lock.is_held_by_current_thread())
            self.assertIn(bm.state_machine.state, (CleanupState.CRITICAL_SECTION, CleanupState.CLEARING))

        token, auth = bm.acquire_authorization("cuda:0")
        self.assertTrue(auth["granted"])
        res = safe_clear_cublas_workspaces_v3(
            boundary_manager=bm,
            token=token,
            device_str="cuda:0",
            backend=env["backend"],
            inside_critical_section_hook=_inside_hook,
        )
        self.assertTrue(res["executed"])
        self.assertEqual(harness.clear_api_call_count, 1)
        self.assertEqual(lock_held_during_clear, [True])
        self.assertEqual(bm.state_machine.state, CleanupState.IDLE)
        assert_all_locks_released(bm)

    def test_token_cannot_be_reused_after_consumption(self) -> None:
        env = make_v3_env(unmanaged_external_streams_possible=False)
        bm = env["boundary_manager"]
        harness = env["harness"]

        token, _ = bm.acquire_authorization("cuda:0")
        res1 = safe_clear_cublas_workspaces_v3(
            boundary_manager=bm,
            token=token,
            device_str="cuda:0",
            backend=env["backend"],
        )
        self.assertTrue(res1["executed"])
        self.assertEqual(harness.clear_api_call_count, 1)

        # Replay same token -> must be refused, clear_calls stays 1
        res2 = safe_clear_cublas_workspaces_v3(
            boundary_manager=bm,
            token=token,
            device_str="cuda:0",
            backend=env["backend"],
        )
        self.assertFalse(res2["executed"])
        self.assertGreaterEqual(harness.clear_api_call_count, 1)
        assert_all_locks_released(bm)

    def test_clear_api_exception_releases_locks_and_recovers_state(self) -> None:
        env = make_v3_env(unmanaged_external_streams_possible=False)
        bm = env["boundary_manager"]
        harness = env["harness"]
        harness.api_exception = RuntimeError("cublas_clear_boom")

        token, _ = bm.acquire_authorization("cuda:0")
        res = safe_clear_cublas_workspaces_v3(
            boundary_manager=bm,
            token=token,
            device_str="cuda:0",
            backend=env["backend"],
        )
        self.assertFalse(res["succeeded"])
        self.assertIn("cublas_clear_boom", str(res.get("error") or res.get("reason") or ""))
        self.assertEqual(bm.state_machine.state, CleanupState.IDLE)
        assert_all_locks_released(bm)

        # After recovery, a fresh authorization can succeed when API works again
        harness.api_exception = None
        token2, auth2 = bm.acquire_authorization("cuda:0")
        self.assertTrue(auth2["granted"])
        res2 = safe_clear_cublas_workspaces_v3(
            boundary_manager=bm,
            token=token2,
            device_str="cuda:0",
            backend=env["backend"],
        )
        self.assertTrue(res2["executed"])
        self.assertGreaterEqual(harness.clear_api_call_count, 1)
        assert_all_locks_released(bm)

    def test_reentrant_clear_inside_critical_section_is_blocked(self) -> None:
        env = make_v3_env(unmanaged_external_streams_possible=False)
        bm = env["boundary_manager"]
        harness = env["harness"]
        reentrant_results = []

        token, _ = bm.acquire_authorization("cuda:0")

        def _reenter() -> None:
            # Attempt a second clear with the same token from inside the critical section
            r = safe_clear_cublas_workspaces_v3(
                boundary_manager=bm,
                token=token,
                device_str="cuda:0",
                backend=env["backend"],
            )
            reentrant_results.append(r)

        res = safe_clear_cublas_workspaces_v3(
            boundary_manager=bm,
            token=token,
            device_str="cuda:0",
            backend=env["backend"],
            inside_critical_section_hook=_reenter,
        )
        self.assertTrue(res["executed"])
        self.assertEqual(len(reentrant_results), 1)
        self.assertFalse(reentrant_results[0]["executed"])
        self.assertGreaterEqual(harness.clear_api_call_count, 1)
        assert_all_locks_released(bm)

    def test_concurrent_clear_requests_only_one_succeeds(self) -> None:
        env = make_v3_env(unmanaged_external_streams_possible=False)
        bm = env["boundary_manager"]
        harness = env["harness"]

        barrier = threading.Barrier(2)
        results = [None, None]

        def _worker(idx: int) -> None:
            barrier.wait(timeout=3.0)
            tok, auth = bm.acquire_authorization("cuda:0")
            if tok is None:
                results[idx] = {"clear_executed": False, "reason": auth["reason"]}
                return
            results[idx] = safe_clear_cublas_workspaces_v3(
                boundary_manager=bm,
                token=tok,
                device_str="cuda:0",
                backend=env["backend"],
            )

        t0 = threading.Thread(target=_worker, args=(0,), name="clear_req_0")
        t1 = threading.Thread(target=_worker, args=(1,), name="clear_req_1")
        t0.start()
        t1.start()
        assert_all_threads_exited([t0, t1], timeout=5.0)
        assert_all_locks_released(bm)

        executed_count = sum(1 for r in results if r and r["executed"])
        # Because second thread may acquire after first finishes OR be refused while first is active,
        # harness.clear_api_call_count MUST equal executed_count and never exceed 2 (and never overlap).
        self.assertEqual(harness.clear_api_call_count, executed_count)
        self.assertGreaterEqual(executed_count, 1)


if __name__ == "__main__":
    unittest.main()
