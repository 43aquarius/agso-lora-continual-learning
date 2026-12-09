"""R3.1.6 A11: Even while holding real bm.coord_lock, all test-injection and bypass attacks fail."""

from __future__ import annotations

import unittest
from diagnostics.cleanup_state_machine import CleanupState, InvalidStateTransitionError
from diagnostics.stream_registry import StreamAdmissionError
from diagnostics.workspace_clear_authorization import TransactionAdmissionError
from diagnostics.workspace_clear_adapter import make_v3_env


class TestRealLockInjectionAttacks(unittest.TestCase):
    def test_a11_holding_real_coord_lock_does_not_grant_injection_or_bypass(self) -> None:
        env = make_v3_env(unmanaged_external_streams_possible=False)
        bm = env["boundary_manager"]
        tok, _ = bm.acquire_authorization("cuda:0")

        with bm.coord_lock.hold():
            with self.assertRaises(AttributeError):
                getattr(bm.state_machine, "inject_state_for_test")("MALICIOUS")
            with self.assertRaises(InvalidStateTransitionError):
                bm.state_machine.transition(CleanupState.CLEARING, "skip_checks")
            with self.assertRaises(AttributeError):
                getattr(bm.worker_registry, "force_unregister_worker_unsafe")("w1")
            with self.assertRaises(AttributeError):
                getattr(bm.tx_coordinator, "inject_inspect_exception")(RuntimeError("x"))
            with self.assertRaises(TransactionAdmissionError):
                bm.tx_coordinator.begin_transaction()
            with self.assertRaises(StreamAdmissionError):
                bm.stream_registry.register_stream("s_bad", object(), device_str="cuda:0")

        bm.revoke_active_boundary("done")
        self.assertEqual(bm.state_machine.state, CleanupState.IDLE)
