"""Deterministic deadlock tests: concurrent transaction begin/end vs acquire_authorization."""

from __future__ import annotations

import threading
import unittest

from diagnostics.workspace_clear_adapter import make_v3_env, safe_clear_cublas_workspaces_v3
from diagnostics.workspace_clear_authorization import TransactionAdmissionError
from tests._helpers import assert_all_locks_released, assert_all_threads_exited


class TestDeadlockTransactionStart(unittest.TestCase):
    def test_concurrent_transaction_start_and_acquire_authorization_no_deadlock(self) -> None:
        env = make_v3_env(unmanaged_external_streams_possible=False)
        bm = env["boundary_manager"]
        tx = env["tx_coordinator"]
        backend = env["backend"]

        errors = []
        barrier = threading.Barrier(4)

        def _auth_loop() -> None:
            try:
                barrier.wait(timeout=3.0)
                for _ in range(60):
                    tok, _ = bm.acquire_authorization("cuda:0", lock_timeout=2.0)
                    if tok is not None:
                        safe_clear_cublas_workspaces_v3(
                            boundary_manager=bm,
                            token=tok,
                            device_str="cuda:0",
                            backend=backend,
                        )
            except BaseException as exc:
                errors.append(exc)

        def _tx_loop() -> None:
            try:
                barrier.wait(timeout=3.0)
                for _ in range(80):
                    try:
                        tid = tx.begin_transaction()
                        tx.end_transaction(tid)
                    except TransactionAdmissionError:
                        pass
            except BaseException as exc:
                errors.append(exc)

        threads = [
            threading.Thread(target=_auth_loop, name="tx_auth_0"),
            threading.Thread(target=_auth_loop, name="tx_auth_1"),
            threading.Thread(target=_tx_loop, name="tx_mut_0"),
            threading.Thread(target=_tx_loop, name="tx_mut_1"),
        ]
        for t in threads:
            t.start()
        assert_all_threads_exited(threads, timeout=15.0)
        self.assertEqual(errors, [])
        assert_all_locks_released(bm)


if __name__ == "__main__":
    unittest.main()
