"""R3.1.6 A10: Combined cross-component attacks cannot break BoundaryManager invariants or trigger unauthorized clear."""

from __future__ import annotations

import unittest
from diagnostics.cleanup_state_machine import CleanupState
from diagnostics.stream_registry import StreamAdmissionError
from diagnostics.worker_registry import WorkerAdmissionError
from diagnostics.workspace_clear_authorization import TransactionAdmissionError
from diagnostics.workspace_clear_adapter import make_v3_env, safe_clear_cublas_workspaces_v3
from tests._helpers import assert_all_gates_unblocked, assert_all_locks_released


class TestCrossComponentInjectionAttacks(unittest.TestCase):
    def test_a10_combined_component_attacks_fail_and_legitimate_clear_succeeds(self) -> None:
        env = make_v3_env(unmanaged_external_streams_possible=False)
        bm = env["boundary_manager"]
        tok, audit = bm.acquire_authorization("cuda:0")
        self.assertTrue(audit["granted"])

        # Combined attacks across all 4 components while gate is closed
        with self.assertRaises(AttributeError):
            getattr(bm.worker_registry, "inject_unknown_state")(True)
        with self.assertRaises(AttributeError):
            getattr(bm.tx_coordinator, "inject_unknown_state")(True)
        with self.assertRaises(AttributeError):
            getattr(bm.state_machine, "inject_state_for_test")("BAD")
        with self.assertRaises(WorkerAdmissionError):
            bm.worker_registry.start_managed_worker(lambda: None, name="atk_w")
        with self.assertRaises(TransactionAdmissionError):
            bm.tx_coordinator.begin_transaction()
        with self.assertRaises(StreamAdmissionError):
            bm.stream_registry.register_stream("atk_s", object(), device_str="cuda:0")

        # Legitimate cleanup still succeeds cleanly
        res = safe_clear_cublas_workspaces_v3(
            boundary_manager=bm, token=tok, device_str="cuda:0", backend=env["backend"]
        )
        self.assertTrue(res["succeeded"])
        self.assertEqual(env["harness"].clear_api_call_count, 1)
        self.assertEqual(bm.state_machine.state, CleanupState.IDLE)
        assert_all_locks_released(bm)
        assert_all_gates_unblocked(bm)
