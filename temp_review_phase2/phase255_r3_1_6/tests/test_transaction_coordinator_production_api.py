"""R3.1.6 A3: TransactionCoordinator exposes zero test-injection methods and protects attrs."""

from __future__ import annotations

import inspect
import unittest
from diagnostics.workspace_clear_authorization import TransactionCoordinator


class TestTransactionCoordinatorProductionApi(unittest.TestCase):
    def test_a3_no_inject_methods_no_bypass_param_and_sealed(self) -> None:
        tx = TransactionCoordinator()
        for name in ("inject_unknown_state", "inject_inspect_exception", "_inject_unknown_state"):
            self.assertFalse(hasattr(TransactionCoordinator, name))
            self.assertFalse(hasattr(tx, name))
        sig = inspect.signature(TransactionCoordinator.begin_transaction)
        self.assertEqual(list(sig.parameters.keys()), ["self"])
        with self.assertRaises(TypeError):
            class _SubTX(TransactionCoordinator):
                pass
        for attr in ("_active_txs", "_admission_blocked", "_history", "_lock"):
            with self.assertRaises(AttributeError):
                setattr(tx, attr, "TAMPERED")
            with self.assertRaises(AttributeError):
                delattr(tx, attr)
