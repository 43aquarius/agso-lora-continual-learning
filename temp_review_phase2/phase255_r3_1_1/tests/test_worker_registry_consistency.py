"""Tests for Problem C: Worker registry consistency, join timeout, unknown, and corruption states."""

from __future__ import annotations

import threading
import unittest

from diagnostics.worker_registry import WorkerAdmissionError, WorkerExitState
from diagnostics.workspace_clear_adapter import make_v3_env
from tests._helpers import assert_all_locks_released, assert_all_threads_exited


class TestWorkerRegistryConsistency(unittest.TestCase):
    def test_join_timeout_marks_alive_and_blocks_clear(self) -> None:
        env = make_v3_env(unmanaged_external_streams_possible=False)
        bm = env["boundary_manager"]
        wr = env["worker_registry"]
        harness = env["harness"]

        release_evt = threading.Event()
        wid, t = wr.start_managed_worker(lambda: release_evt.wait(timeout=5.0), name="slow_worker")
        try:
            jres = wr.join_worker(wid, timeout=0.02)
            self.assertEqual(jres.exit_state, WorkerExitState.ALIVE) if jres.is_alive else self.assertEqual(jres.exit_state, WorkerExitState.JOIN_FAILED)
            self.assertEqual(jres.exit_state, WorkerExitState.ALIVE)

            tok, auth = bm.acquire_authorization("cuda:0")
            self.assertIsNone(tok)
            self.assertFalse(auth["granted"])
            self.assertEqual(harness.clear_api_call_count, 0)
        finally:
            release_evt.set()
            assert_all_threads_exited([t], timeout=3.0)
            wr.join_worker(wid, timeout=3.0)
        assert_all_locks_released(bm)

    def test_join_exception_marks_join_failed_and_blocks_clear(self) -> None:
        env = make_v3_env(unmanaged_external_streams_possible=False)
        bm = env["boundary_manager"]
        wr = env["worker_registry"]
        harness = env["harness"]

        wid, t = wr.start_managed_worker(lambda: None, name="join_fail_worker")
        assert_all_threads_exited([t], timeout=3.0)

        def _bad_join(_t, _to) -> None:
            raise RuntimeError("join_syscall_failed")

        jres = wr.join_worker(wid, timeout=1.0, join_fn_override=_bad_join)
        self.assertEqual(jres.exit_state, WorkerExitState.ALIVE) if jres.is_alive else self.assertEqual(jres.exit_state, WorkerExitState.JOIN_FAILED)
        self.assertEqual(jres.exit_state, WorkerExitState.JOIN_FAILED)

        tok, auth = bm.acquire_authorization("cuda:0")
        self.assertIsNone(tok)
        self.assertFalse(auth["granted"])
        self.assertEqual(harness.clear_api_call_count, 0)
        assert_all_locks_released(bm)

    def test_missing_exception_info_blocks_clear(self) -> None:
        env = make_v3_env(unmanaged_external_streams_possible=False)
        bm = env["boundary_manager"]
        wr = env["worker_registry"]

        wid, _ = wr.start_managed_worker(lambda: None, name="missing_exc_worker")
        wr.join_worker(wid, timeout=3.0)
        wr.inject_missing_exception_info(wid)

        state = wr.inspect_state()
        self.assertFalse(state["all_workers_safe"])
        self.assertGreaterEqual(len(state["unknown_workers"]) + len(state["errored_workers"]), 1)

        tok, auth = bm.acquire_authorization("cuda:0")
        self.assertIsNone(tok)
        self.assertFalse(auth["granted"])
        self.assertEqual(env["harness"].clear_api_call_count, 0)
        assert_all_locks_released(bm)

    def test_improper_unregistration_and_inconsistent_state_block_clear(self) -> None:
        env = make_v3_env(unmanaged_external_streams_possible=False)
        bm = env["boundary_manager"]
        wr = env["worker_registry"]

        release_evt = threading.Event()
        wid, t = wr.start_managed_worker(lambda: release_evt.wait(timeout=5.0), name="unreg_worker")
        try:
            wr.force_unregister_worker_unsafe(wid)
            state = wr.inspect_state()
            self.assertFalse(state["all_workers_safe"])
            self.assertFalse(state["state_trusted"])

            tok, auth = bm.acquire_authorization("cuda:0")
            self.assertIsNone(tok)
            self.assertFalse(auth["granted"])
            self.assertEqual(env["harness"].clear_api_call_count, 0)
        finally:
            release_evt.set()
            assert_all_threads_exited([t], timeout=3.0)
        assert_all_locks_released(bm)

        # Inconsistent / unknown state also blocks clear
        env2 = make_v3_env(unmanaged_external_streams_possible=False)
        env2["worker_registry"].inject_inconsistent_state("corrupt_w1")
        tok2, auth2 = env2["boundary_manager"].acquire_authorization("cuda:0")
        self.assertIsNone(tok2)
        self.assertFalse(auth2["granted"])
        self.assertEqual(env2["harness"].clear_api_call_count, 0)
        assert_all_locks_released(env2["boundary_manager"])

    def test_new_worker_blocked_during_active_boundary(self) -> None:
        env = make_v3_env(unmanaged_external_streams_possible=False)
        bm = env["boundary_manager"]
        wr = env["worker_registry"]

        tok, auth = bm.acquire_authorization("cuda:0")
        self.assertTrue(auth["granted"])
        with self.assertRaises(WorkerAdmissionError):
            wr.start_managed_worker(lambda: None, name="blocked_worker")
        bm.revoke_active_boundary("cleanup")
        assert_all_locks_released(bm)


if __name__ == "__main__":
    unittest.main()
