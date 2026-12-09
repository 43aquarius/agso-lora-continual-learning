"""R3.1.6 A13: Worker, Stream, Transaction, and CleanupStateMachine states remain consistent with registries & history."""

from __future__ import annotations

import threading
import unittest
from diagnostics.cleanup_state_machine import CleanupState
from diagnostics.workspace_clear_adapter import make_v3_env, safe_clear_cublas_workspaces_v3


class TestCrossComponentStateConsistency(unittest.TestCase):
    def test_a13_all_four_components_consistent_across_lifecycle(self) -> None:
        env = make_v3_env(unmanaged_external_streams_possible=False)
        bm = env["boundary_manager"]

        # 1. Worker lifecycle
        evt = threading.Event()
        wid, th = bm.worker_registry.start_managed_worker(lambda: evt.wait(timeout=1.0), name="c_w")
        evt.set()
        bm.worker_registry.join_worker(wid, timeout=2.0)
        th.join(timeout=2.0)
        self.assertTrue(bm.worker_registry.inspect_state()["all_workers_safe"])

        # 2. Stream lifecycle
        bm.stream_registry.register_stream("s_cons", object(), device_str="cuda:0", is_capturing_fn=lambda: False)
        self.assertIn("s_cons", bm.stream_registry._streams)

        # 3. Transaction lifecycle
        tx_id = bm.tx_coordinator.begin_transaction()
        bm.tx_coordinator.end_transaction(tx_id)
        self.assertTrue(bm.tx_coordinator.inspect_state()["idle"])
        self.assertEqual(len(bm.tx_coordinator.history()), 2)

        # 4. Authorized cleanup + capability stream unregister inside active critical section
        tok, _ = bm.acquire_authorization("cuda:0")
        cap = bm.issue_internal_cleanup_capability(tok)

        def _internal_unregister() -> None:
            bm.stream_registry.unregister_stream_authorized("s_cons", cleanup_capability=cap)

        res = safe_clear_cublas_workspaces_v3(
            boundary_manager=bm,
            token=tok,
            device_str="cuda:0",
            backend=env["backend"],
            inside_critical_section_hook=_internal_unregister,
        )
        self.assertTrue(res["succeeded"])
        self.assertNotIn("s_cons", bm.stream_registry._streams)
        self.assertEqual(bm.state_machine.state, CleanupState.IDLE)
        self.assertEqual(bm.state_machine.history()[-1]["to"], "IDLE")
