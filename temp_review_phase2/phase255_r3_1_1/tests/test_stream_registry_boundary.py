"""Tests for Problem A: ManagedStreamRegistry integration into boundary admission & safety gates."""

from __future__ import annotations

import threading
import unittest

from diagnostics.cleanup_state_machine import CleanupState
from diagnostics.stream_registry import ManagedStreamRegistry, StreamAdmissionError
from diagnostics.workspace_clear_adapter import make_v3_env, safe_clear_cublas_workspaces_v3
from tests._helpers import assert_all_locks_released, assert_all_threads_exited, load_r31_diagnostics


class TestStreamRegistryBoundary(unittest.TestCase):
    def test_conservative_default_blocks_clear_when_external_streams_possible(self) -> None:
        # Default ManagedStreamRegistry() MUST have unmanaged_external_streams_possible=True
        default_reg = ManagedStreamRegistry()
        self.assertTrue(default_reg.unmanaged_external_streams_possible)

        env = make_v3_env(unmanaged_external_streams_possible=True)
        bm = env["boundary_manager"]
        harness = env["harness"]
        backend = env["backend"]

        token, auth = bm.acquire_authorization("cuda:0")
        self.assertIsNone(token)
        self.assertFalse(auth["granted"])
        self.assertIn("unmanaged_external_streams", auth["reason"])
        self.assertEqual(harness.clear_api_call_count, 0)
        assert_all_locks_released(bm)

    def test_stream_registration_blocked_during_active_boundary(self) -> None:
        env = make_v3_env(unmanaged_external_streams_possible=False)
        bm = env["boundary_manager"]
        sr = env["stream_registry"]
        harness = env["harness"]

        token, auth = bm.acquire_authorization("cuda:0")
        self.assertIsNotNone(token)
        self.assertTrue(auth["granted"])

        with self.assertRaises(StreamAdmissionError):
            sr.register_stream("s_late", object(), device_str="cuda:0", is_capturing_fn=lambda: False)

        # Complete clear cleanly
        res = safe_clear_cublas_workspaces_v3(
            boundary_manager=bm,
            token=token,
            device_str="cuda:0",
            backend=env["backend"],
        )
        self.assertTrue(res["executed"])
        self.assertEqual(harness.clear_api_call_count, 1)
        assert_all_locks_released(bm)

    def test_stream_unknown_and_unavailable_block_clear(self) -> None:
        # 1. Registry unavailable -> refused
        env = make_v3_env(unmanaged_external_streams_possible=False)
        bm = env["boundary_manager"]
        sr = env["stream_registry"]
        sr.set_registry_available(False, "driver_query_failed")
        token, auth = bm.acquire_authorization("cuda:0")
        self.assertIsNone(token)
        self.assertFalse(auth["granted"])
        self.assertEqual(env["harness"].clear_api_call_count, 0)
        assert_all_locks_released(bm)

        # 2. Stream with unknown capture probe (raises or returns None) -> refused
        env2 = make_v3_env(unmanaged_external_streams_possible=False)
        bm2 = env2["boundary_manager"]
        sr2 = env2["stream_registry"]
        sr2.register_stream("s_bad", object(), device_str="cuda:0", is_capturing_fn=lambda: (_ for _ in ()).throw(RuntimeError("probe_err")))
        token2, auth2 = bm2.acquire_authorization("cuda:0")
        self.assertIsNotNone(token2)  # authorization acquires boundary; capture probe runs inside critical section
        res2 = safe_clear_cublas_workspaces_v3(
            boundary_manager=bm2,
            token=token2,
            device_str="cuda:0",
            backend=env2["backend"],
        )
        self.assertFalse(res2["executed"])
        self.assertEqual(env2["harness"].clear_api_call_count, 0)
        self.assertEqual(bm2.state_machine.state, CleanupState.IDLE)
        assert_all_locks_released(bm2)

    def test_stream_capturing_blocks_clear(self) -> None:
        env = make_v3_env(unmanaged_external_streams_possible=False)
        bm = env["boundary_manager"]
        sr = env["stream_registry"]
        sr.register_stream("s_cap", object(), device_str="cuda:0", is_capturing_fn=lambda: True)

        token, auth = bm.acquire_authorization("cuda:0")
        self.assertIsNotNone(token)
        res = safe_clear_cublas_workspaces_v3(
            boundary_manager=bm,
            token=token,
            device_str="cuda:0",
            backend=env["backend"],
        )
        self.assertFalse(res["executed"])
        self.assertEqual(env["harness"].clear_api_call_count, 0)
        assert_all_locks_released(bm)

    def test_differential_before_r31_vs_after_r311_stream_race(self) -> None:
        """Section 9.A differential proof:
        Old R3.1 allows registering a new stream AFTER authorization is acquired
        without blocking or invalidating the token.
        New R3.1.1 blocks the registration with StreamAdmissionError (and invalidates epoch
        if mutated via bypass).
        """
        r31 = load_r31_diagnostics()
        old_wr = r31["worker_registry"].ManagedWorkerRegistry()
        old_tx = r31["workspace_clear_authorization"].TransactionCoordinator()
        old_sr = r31["stream_registry"].ManagedStreamRegistry()  # default False in R3.1!
        old_bm = r31["workspace_clear_authorization"].WorkspaceClearBoundaryManager(old_wr, old_sr, old_tx)

        # In R3.1: default unmanaged_external_streams_possible was False
        self.assertFalse(old_sr._unmanaged_external_streams_possible)
        old_token, old_auth = old_bm.acquire_authorization("cuda:0")
        self.assertTrue(old_auth["granted"])
        # Defect A in R3.1: registering a new stream AFTER boundary is active succeeds silently
        # and does NOT invalidate old_token!
        old_sr.register_stream("s_new_after_boundary", object(), device_str="cuda:0", is_capturing_fn=lambda: False)
        old_val = old_bm.validate_token(old_token, "cuda:0")
        self.assertTrue(old_val["valid"], "Expected R3.1 defect: stream registration did not invalidate token")
        old_bm.consume_and_release(old_token)

        # In R3.1.1: registration after boundary is blocked with StreamAdmissionError
        env = make_v3_env(unmanaged_external_streams_possible=False)
        bm = env["boundary_manager"]
        sr = env["stream_registry"]
        token, auth = bm.acquire_authorization("cuda:0")
        self.assertTrue(auth["granted"])
        with self.assertRaises(StreamAdmissionError):
            sr.register_stream("s_new_after_boundary", object(), device_str="cuda:0", is_capturing_fn=lambda: False)
        bm.revoke_active_boundary("test_cleanup")
        assert_all_locks_released(bm)


if __name__ == "__main__":
    unittest.main()
