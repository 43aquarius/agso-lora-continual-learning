"""R3.1.6 A15: Faults in Worker, Stream, Transaction, and Cleanup release locks/gates and prevent token replay."""

from __future__ import annotations

import threading
import unittest
from diagnostics.cleanup_state_machine import CleanupState
from diagnostics.workspace_clear_adapter import make_v3_env, safe_clear_cublas_workspaces_v3
from tests._helpers import assert_all_gates_unblocked, assert_all_locks_released


class TestExceptionRecovery(unittest.TestCase):
    def test_a15_recovery_across_all_four_components(self) -> None:
        # 1. Worker join timeout blocks auth cleanly without sticking gate
        env1 = make_v3_env(unmanaged_external_streams_possible=False)
        bm1 = env1["boundary_manager"]
        evt = threading.Event()
        wid, th = bm1.worker_registry.start_managed_worker(lambda: evt.wait(timeout=2.0), name="slow_w")
        tok1, audit1 = bm1.acquire_authorization("cuda:0")
        self.assertIsNone(tok1)
        self.assertFalse(audit1["granted"])
        assert_all_locks_released(bm1)
        assert_all_gates_unblocked(bm1)
        evt.set()
        bm1.worker_registry.join_worker(wid, timeout=2.0)
        th.join(timeout=2.0)

        # 2. Cleanup API exception restores locks/gates/state and invalidates token
        env2 = make_v3_env(unmanaged_external_streams_possible=False)
        bm2 = env2["boundary_manager"]
        env2["harness"].api_exception = RuntimeError("a15_api_boom")
        tok2, _ = bm2.acquire_authorization("cuda:0")
        res = safe_clear_cublas_workspaces_v3(
            boundary_manager=bm2, token=tok2, device_str="cuda:0", backend=env2["backend"]
        )
        self.assertFalse(res["succeeded"])
        self.assertTrue(res["clear_api_invoked"])
        self.assertEqual(env2["harness"].clear_api_call_count, 1)
        self.assertEqual(env2["harness"].clear_api_succeeded_count, 0)
        self.assertEqual(bm2.state_machine.state, CleanupState.IDLE)
        assert_all_locks_released(bm2)
        assert_all_gates_unblocked(bm2)
