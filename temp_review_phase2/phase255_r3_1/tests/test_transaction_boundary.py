"""Unit tests for TransactionCoordinator boundary checks, unknown state, and post-issuance restart."""

import sys
import unittest
from pathlib import Path

R3_1_ROOT = Path(__file__).resolve().parents[1]
if str(R3_1_ROOT) not in sys.path:
    sys.path.insert(0, str(R3_1_ROOT))

from diagnostics.fault_injection_tests import make_env
from diagnostics.workspace_clear_adapter import safe_clear_cublas_workspaces_v2
from diagnostics.workspace_clear_authorization import TransactionAdmissionError


class TestTransactionBoundary(unittest.TestCase):
    def test_01_active_transaction_blocks_authorization(self):
        wr, sr, tx, bm, h = make_env()
        tx_id = tx.begin_transaction()
        tok, info = bm.acquire_authorization("cuda:0")
        self.assertIsNone(tok)
        self.assertIn("ACTIVE", info["reason"])
        tx.end_transaction(tx_id)
        self.assertEqual(h.clear_api_call_count, 0)

    def test_02_idle_transaction_allows_clear(self):
        wr, sr, tx, bm, h = make_env()
        tx_id = tx.begin_transaction()
        tx.end_transaction(tx_id)
        tok, info = bm.acquire_authorization("cuda:0")
        self.assertIsNotNone(tok)
        res = safe_clear_cublas_workspaces_v2(boundary_manager=bm, token=tok, device_str="cuda:0", backend=h.build_backend())
        self.assertTrue(res["succeeded"])
        self.assertEqual(h.clear_api_call_count, 1)

    def test_03_unknown_transaction_state_blocks_clear(self):
        wr, sr, tx, bm, h = make_env()
        tok, _ = bm.acquire_authorization("cuda:0")
        tx.inject_unknown_state(True, "tx_state_corrupted")
        res = safe_clear_cublas_workspaces_v2(boundary_manager=bm, token=tok, device_str="cuda:0", backend=h.build_backend())
        self.assertFalse(res["executed"])
        self.assertEqual(res["status"], "REFUSED_TRANSACTION_NOT_IDLE")
        self.assertEqual(h.clear_api_call_count, 0)

    def test_04_transaction_inspect_exception_blocks_clear(self):
        wr, sr, tx, bm, h = make_env()
        tok, _ = bm.acquire_authorization("cuda:0")
        tx.inject_inspect_exception(RuntimeError("tx_manager_unavailable"))
        res = safe_clear_cublas_workspaces_v2(boundary_manager=bm, token=tok, device_str="cuda:0", backend=h.build_backend())
        self.assertFalse(res["executed"])
        self.assertEqual(res["status"], "REFUSED_TRANSACTION_NOT_IDLE")
        self.assertEqual(h.clear_api_call_count, 0)

    def test_05_new_transaction_blocked_while_boundary_active(self):
        wr, sr, tx, bm, h = make_env()
        tok, _ = bm.acquire_authorization("cuda:0")
        with self.assertRaises(TransactionAdmissionError):
            tx.begin_transaction()
        res = safe_clear_cublas_workspaces_v2(boundary_manager=bm, token=tok, device_str="cuda:0", backend=h.build_backend())
        self.assertTrue(res["succeeded"])

    def test_06_bypassed_tx_restart_after_issuance_revokes_token_and_blocks_clear(self):
        wr, sr, tx, bm, h = make_env()
        tok, _ = bm.acquire_authorization("cuda:0")
        tx.begin_transaction(bypass_admission_for_test=True)
        res = safe_clear_cublas_workspaces_v2(boundary_manager=bm, token=tok, device_str="cuda:0", backend=h.build_backend())
        self.assertFalse(res["executed"])
        self.assertEqual(res["status"], "REFUSED_UNAUTHORIZED")
        self.assertIn("token_revoked", res["reason"])
        self.assertEqual(h.clear_api_call_count, 0)


if __name__ == "__main__":
    unittest.main()
