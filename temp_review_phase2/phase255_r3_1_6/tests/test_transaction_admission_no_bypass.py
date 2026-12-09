"""R3.1.6 A4: TransactionCoordinator enforces admission strictly when gate closed, zero bypass params."""

from __future__ import annotations

import unittest
from diagnostics.workspace_clear_authorization import TransactionAdmissionError
from diagnostics.workspace_clear_adapter import make_v3_env


class TestTransactionAdmissionNoBypass(unittest.TestCase):
    def test_a4_begin_transaction_blocked_and_bypass_param_rejected(self) -> None:
        env = make_v3_env(unmanaged_external_streams_possible=False)
        bm = env["boundary_manager"]
        tx = bm.tx_coordinator

        # Open gate -> normal tx works & history recorded
        tx_id = tx.begin_transaction()
        self.assertEqual(tx.inspect_state()["active_count"], 1)
        tx.end_transaction(tx_id)
        self.assertEqual(tx.inspect_state()["active_count"], 0)
        self.assertEqual([h["event"] for h in tx.history()], ["tx_began", "tx_ended"])

        # Closed gate -> normal begin blocked AND bypass_admission_for_test raises TypeError
        tok, audit = bm.acquire_authorization("cuda:0")
        self.assertTrue(audit["granted"])
        with self.assertRaises(TransactionAdmissionError):
            tx.begin_transaction()
        with self.assertRaises(TypeError):
            tx.begin_transaction(bypass_admission_for_test=True)  # type: ignore[call-arg]
        self.assertEqual(tx.inspect_state()["active_count"], 0)
        bm.revoke_active_boundary("test_done")
