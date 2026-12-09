"""R3.1.6 A2: ManagedWorkerRegistry protects internal attrs and preserves legitimate worker lifecycle."""

from __future__ import annotations

import threading
import unittest
from diagnostics.worker_registry import WorkerAdmissionError, WorkerExitState
from diagnostics.workspace_clear_adapter import make_v3_env


class TestWorkerRegistryStateIntegrity(unittest.TestCase):
    def test_a2_protected_attrs_blocked_and_legitimate_lifecycle_works(self) -> None:
        env = make_v3_env(unmanaged_external_streams_possible=False)
        bm = env["boundary_manager"]
        wr = bm.worker_registry

        for attr in ("_workers", "_state_trusted", "_admission_blocked", "_coordinator", "_lock"):
            with self.assertRaises(AttributeError):
                setattr(wr, attr, "TAMPERED")
            with self.assertRaises(AttributeError):
                delattr(wr, attr)

        # Normal worker lifecycle works cleanly
        evt = threading.Event()
        wid, th = wr.start_managed_worker(lambda: evt.wait(timeout=1.0), name="legit_w")
        evt.set()
        res = wr.join_worker(wid, timeout=2.0)
        self.assertEqual(res.exit_state, WorkerExitState.JOINED_SUCCESSFULLY)
        self.assertFalse(res.is_alive)
        self.assertTrue(wr.inspect_state()["all_workers_safe"])

        # When gate is closed, new workers are blocked
        tok, _ = bm.acquire_authorization("cuda:0")
        with self.assertRaises(WorkerAdmissionError):
            wr.start_managed_worker(lambda: None, name="blocked_w")
        bm.revoke_active_boundary("done")
        th.join(timeout=2.0)
